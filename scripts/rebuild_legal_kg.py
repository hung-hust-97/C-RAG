#!/usr/bin/env python3
"""Back up, wipe, and rebuild the legal KG for one workspace at a time.

Sub-commands:
  plan     Read-only scope and current KG size summary for one legal workspace.
  backup   Read-only PG COPY backup of workspace KG tables (gzipped CSV + backup.json).
  wipe     Wipe one workspace KG (Milvus -> Neo4j -> PG); requires backup.json unless --dry-run.
  enqueue     Stage live legal chunks to S3 and enqueue entity_extraction events (kg_rebuild=True).
  status      Show per-stage run counts for a rebuild tag and current workspace KG size.
  bulk-build  Offline per-workspace bulk extract -> merge -> Milvus upsert builder.
  pg-resync     Re-sync Neo4j entities/relations back to PG for docs whose dual-write failed.
  neo4j-dedupe  Merge duplicate Neo4j entity nodes in a workspace and enforce uniqueness constraint.
  plan-all      Estimate docs/chunks/extraction modes and PG KG sizes across all legal workspaces.
  rollout       Orchestrate parallel backup -> wipe -> bulk-build across planned legal workspaces.
  cleanup-generic  Remove generic legal-structure KG entities and touching relations from built workspaces.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import math
import os
import re
import resource
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO_ROOT / ".env")

import asyncpg  # noqa: E402
from neo4j import AsyncGraphDatabase, exceptions as neo4j_exceptions  # noqa: E402

from kafka_worker.config import (  # noqa: E402
    KAFKA_BOOTSTRAP_SERVERS,
    PIPELINE_LEGAL_ENTITY_EXTRACTION_TOPIC,
)
from kafka_worker.partitioned_publish import publish_pipeline_event  # noqa: E402
from lightrag.kg.milvus_impl import (  # noqa: E402
    MilvusVectorDBStorage,
    _to_unix_timestamp,
    normalize_legal_document_status,
)
from lightrag.legal_document.partial_expiry_parser import (  # noqa: E402
    evaluate_chunk_partial_expiry,
    parse_partial_expiry_info,
)
from lightrag.pipeline.artifacts import (  # noqa: E402
    S3PipelineArtifactStore,
    _checksum,
    _json_dumps,
)
from lightrag.pipeline.coordinator import create_coordinator_from_env  # noqa: E402
from lightrag.pipeline.models import ArtifactRef, PipelineStageEvent, StageName  # noqa: E402
from lightrag.pipeline.partitioning import create_partition_allocator_from_env  # noqa: E402
from lightrag.constants import GRAPH_FIELD_SEP  # noqa: E402
from lightrag.legal_document.document_names import (  # noqa: E402
    canonicalize_legal_document_names,
)
from lightrag.legal_document.extraction_mode import (  # noqa: E402
    ExtractionMode,
    classify_chunk_extraction_mode,
)
from lightrag.legal_document.generic_names import (  # noqa: E402
    drop_generic_legal_structure_items,
    is_generic_legal_structure_name,
)
from lightrag.legal_document.rule_extractor import extract_legal_rule_kg  # noqa: E402
from lightrag.operate import (  # noqa: E402
    dual_write_kg_to_postgres,
    merge_nodes_and_edges,
    prepare_pg_dual_write_records,
)
from lightrag.pipeline.runner import StageExecutionContext  # noqa: E402
from lightrag.pipeline.stages.common import (  # noqa: E402
    chunks_to_rows,
    deserialize_extraction_results,
    get_rag_for_event,
    serialize_extraction_results,
)
from lightrag.pipeline.stages.entity_extraction import extract_chunk_batch  # noqa: E402
from lightrag.pipeline.stages.kg_embedding import upsert_kg_vector_rows  # noqa: E402
from lightrag.pipeline.stages.kg_merge import (  # noqa: E402
    _build_vector_payload,
    _merge_global_config,
)
from scripts.rebuild_legal_chunks import _milvus, _pg  # noqa: E402

DEFAULT_STATE_DIR = "/app/data/rag_storage/rechunk_state"
LEGAL_KG_COLLECTIONS = ("legal_entities", "legal_relationships")
EXPIRED_STATUS_CODES = {
    "EXPIRED",
    "EXPIRED_TOTALLY",
    "HET_HIEU_LUC",
    "CEASED_EFFECT",
    "NO_LONGER_SUITABLE",
}
WIPE_BATCH_SIZE = 5000
LOCK_WAIT_THRESHOLD = 20
LOCK_WAIT_SLEEP_SECONDS = 5.0
MILVUS_DELETE_SLEEP_SECONDS = 0.5
CLEANUP_MILVUS_NAME_BATCH = 200
NEO4J_REL_BATCH_SIZE = 20000
BULK_VECTOR_UPSERT_BATCH_SIZE = 512
BULK_MEMORY_RSS_RATIO_THRESHOLD = 0.75
BULK_RULE_CONCURRENCY = 16
NEO4J_DEDUPE_PAGE_SIZE = 500
NEO4J_DEDUPE_TX_GROUPS = 100
NEO4J_CONSTRAINT_WAIT_SECONDS = 300.0
PLAN_ALL_DOC_PAGE_SIZE = 500
PLAN_ALL_MAX_PROJECTED_SECONDS = 3600.0
PLAN_ALL_SAMPLE_MIN_CHUNKS = 2500
ROLLOUT_ALWAYS_EXCLUDE = frozenset(
    {
        "32eac424-30b0-4dde-8647-5dbf7f743efe",
        "31ce4fb5-8860-4b50-8f61-796c9e3dd09b",
    }
)

_BRACKET_PREFIX_RE = re.compile(r"^\s*((?:\[[^\]]+\]\s*)+)")
_BRACKET_ITEM_RE = re.compile(r"\[([^\]]+)\]")


# ---------------------------------------------------------------- helpers


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_workspace_uuid(workspace_id: str) -> str:
    return str(uuid.UUID(workspace_id.strip()))


def _sanitize_workspace_for_milvus(workspace_id: str) -> str:
    return MilvusVectorDBStorage._sanitize_workspace_for_collection(None, workspace_id)


def _state_dir(base_dir: str, tag: str, workspace_id: str) -> Path:
    return Path(base_dir) / "kg-rebuild" / tag / workspace_id


class _StepLogger:
    def __init__(self, log_path: Path | None) -> None:
        self._log_path = log_path
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str) -> None:
        line = f"[{_utc_now_iso()}] {msg}"
        print(line, flush=True)
        if self._log_path is not None:
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


def _extract_shard_size() -> int:
    try:
        return max(1, int(os.getenv("PIPELINE_EXTRACT_CHUNK_SHARD_SIZE", "64")))
    except (TypeError, ValueError):
        return 64


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


async def _connect_pg_readonly(timeout: str = "600s") -> asyncpg.Connection:
    conn = await _pg()
    await conn.execute("SET default_transaction_read_only = on")
    await conn.execute(f"SET statement_timeout = '{timeout}'")
    return conn


async def _open_neo4j():
    uri = os.environ["NEO4J_URI"]
    user = os.environ["NEO4J_USERNAME"]
    pwd = os.environ["NEO4J_PASSWORD"]
    configured_db = os.environ.get("NEO4J_DATABASE") or "neo4j"
    driver = AsyncGraphDatabase.driver(uri, auth=(user, pwd))
    # Match Neo4JStorage fallback: if configured DB does not exist, fall back to neo4j.
    db_name = configured_db
    try:
        async with driver.session(database=db_name, default_access_mode="READ") as session:
            result = await session.run("RETURN 1 AS ok")
            await result.consume()
    except neo4j_exceptions.ClientError as exc:
        if exc.code == "Neo.ClientError.Database.DatabaseNotFound" and db_name != "neo4j":
            db_name = "neo4j"
        else:
            await driver.close()
            raise
    return driver, db_name


def _escape_neo4j_label(workspace_id: str) -> str:
    return workspace_id.strip().replace("`", "``")


async def _count_pg_kg(conn: asyncpg.Connection, workspace_id: str) -> dict[str, int]:
    ws_uuid = uuid.UUID(workspace_id)
    entities = int(
        await conn.fetchval(
            "SELECT count(*) FROM tbl_lightrag_entity WHERE workspace_id = $1",
            ws_uuid,
        )
        or 0
    )
    relations = int(
        await conn.fetchval(
            "SELECT count(*) FROM tbl_lightrag_relation WHERE workspace_id = $1",
            ws_uuid,
        )
        or 0
    )
    chunk_entity = int(
        await conn.fetchval(
            """
            SELECT count(*)
            FROM tbl_chunk_entity ce
            JOIN tbl_lightrag_entity e ON e.id = ce.entity_id
            WHERE e.workspace_id = $1
            """,
            ws_uuid,
        )
        or 0
    )
    chunk_relation = int(
        await conn.fetchval(
            """
            SELECT count(*)
            FROM tbl_chunk_relation cr
            JOIN tbl_lightrag_relation r ON r.id = cr.relation_id
            WHERE r.workspace_id = $1
            """,
            ws_uuid,
        )
        or 0
    )
    return {
        "tbl_lightrag_entity": entities,
        "tbl_lightrag_relation": relations,
        "tbl_chunk_entity": chunk_entity,
        "tbl_chunk_relation": chunk_relation,
    }


async def _count_neo4j_kg(workspace_id: str) -> dict[str, int]:
    label = _escape_neo4j_label(workspace_id)
    driver, db_name = await _open_neo4j()
    try:
        async with driver.session(database=db_name, default_access_mode="READ") as session:
            node_rec = await (
                await session.run(f"MATCH (n:`{label}`) RETURN count(n) AS cnt")
            ).single()
            rel_rec = await (
                await session.run(f"MATCH (n:`{label}`)-[r]->() RETURN count(r) AS cnt")
            ).single()
            return {
                "database": db_name,
                "nodes": int(node_rec["cnt"]) if node_rec else 0,
                "relationships": int(rel_rec["cnt"]) if rel_rec else 0,
            }
    finally:
        await driver.close()


def _count_milvus_kg(workspace_id: str) -> dict[str, Any]:
    sanitized = _sanitize_workspace_for_milvus(workspace_id)
    client = _milvus()
    counts: dict[str, Any] = {"sanitized_workspace_id": sanitized}
    for coll in LEGAL_KG_COLLECTIONS:
        res = client.query(
            collection_name=coll,
            filter=f'workspace_id == "{sanitized}"',
            output_fields=["count(*)"],
        )
        counts[coll] = int(res[0]["count(*)"]) if res else 0
    return counts


async def _collect_kg_sizes(conn: asyncpg.Connection, workspace_id: str) -> dict[str, Any]:
    pg_counts = await _count_pg_kg(conn, workspace_id)
    neo4j_counts = await _count_neo4j_kg(workspace_id)
    milvus_counts = await asyncio.to_thread(_count_milvus_kg, workspace_id)
    return {"pg": pg_counts, "neo4j": neo4j_counts, "milvus": milvus_counts}


def _reconstruct_context(
    content: str,
    parent_section: str | None,
    lien_quan_dan_chieu: str | None = None,
) -> dict[str, Any]:
    """Reconstruct structural context fields (chapter/article/clauses/points) from stored chunk."""
    ctx: dict[str, Any] = {}
    parts: list[str] = []
    if parent_section and parent_section.strip():
        ctx["parent_section"] = parent_section.strip()
        parts.extend(p.strip() for p in parent_section.split(">") if p.strip())

    match = _BRACKET_PREFIX_RE.match(content or "")
    if match:
        for item in _BRACKET_ITEM_RE.findall(match.group(1)):
            cleaned = item.strip()
            if cleaned and cleaned not in parts:
                parts.append(cleaned)

    for seg in parts:
        lower = seg.casefold()
        if lower.startswith("phần ") and "part" not in ctx:
            ctx["part"] = seg
        elif lower.startswith("chương ") and "chapter" not in ctx:
            ctx["chapter"] = seg
        elif lower.startswith("mục ") and "section" not in ctx:
            ctx["section"] = seg
        elif lower.startswith("điều ") and "article" not in ctx:
            ctx["article"] = seg
        elif lower.startswith("khoản ") and "clauses" not in ctx:
            ctx["clauses"] = seg
        elif lower.startswith("điểm ") and "points" not in ctx:
            ctx["points"] = seg

    if lien_quan_dan_chieu:
        ctx["lien_quan_dan_chieu"] = lien_quan_dan_chieu
    return ctx


def build_chunk_dict_from_pg(
    doc_row: dict[str, Any],
    chunk_row: dict[str, Any],
    expiry_info: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build a (chunk_id, chunk_dict) pair matching chunking.py:510-551."""
    doc_id_int = int(doc_row["id"])
    doc_id_str = str(doc_id_int)
    raw_status = doc_row.get("status")
    norm_status = normalize_legal_document_status(raw_status)
    doc_status_code = norm_status.get("legal_status_code") or (
        str(raw_status).upper() if raw_status else "UNKNOWN"
    )
    legal_status_label = norm_status.get("legal_status") or raw_status or doc_status_code

    eff_date = doc_row.get("effective_date")
    iss_date = doc_row.get("issuance_date")
    stat_date = doc_row.get("status_date")
    effective_from = _to_unix_timestamp(eff_date or iss_date)
    effective_to = (
        _to_unix_timestamp(stat_date) if doc_status_code in EXPIRED_STATUS_CODES else 0
    )

    content = chunk_row.get("content") or ""
    parent_section = chunk_row.get("parent_section")
    if isinstance(parent_section, str):
        parent_section = parent_section.strip() or None

    context = _reconstruct_context(
        content=content,
        parent_section=parent_section,
        lien_quan_dan_chieu=doc_row.get("lien_quan_dan_chieu"),
    )

    clause_status: str | None = None
    is_expired = doc_status_code in EXPIRED_STATUS_CODES
    if doc_status_code == "EXPIRED_PARTIALLY":
        if expiry_info is None and doc_row.get("lien_quan_hieu_luc_tung_phan"):
            expiry_info = parse_partial_expiry_info(doc_row.get("lien_quan_hieu_luc_tung_phan"))
        if expiry_info and expiry_info.get("has_partial_expiry"):
            is_exp, c_status, _warn = evaluate_chunk_partial_expiry(
                context, expiry_info, doc_status_code=doc_status_code
            )
            clause_status = c_status
            is_expired = is_exp

    chunk_status = clause_status or doc_status_code or "UNKNOWN"
    norm_chunk = normalize_legal_document_status(chunk_status)
    chunk_status_code = norm_chunk.get("legal_status_code") or chunk_status

    file_path = doc_row.get("title") or f"legal-{doc_id_str}"
    raw_chunk_id = str(chunk_row["id"])
    chunk_id = raw_chunk_id if raw_chunk_id.startswith("chunk-") else f"chunk-{raw_chunk_id}"

    chunk_dict: dict[str, Any] = {
        "content": content,
        "tokens": int(chunk_row.get("tokens") or 0),
        "chunk_order_index": int(chunk_row.get("order_index") or 0),
        "context": context,
        "full_doc_id": doc_id_str,
        "file_path": file_path,
        "doc_type": "legal",
        "parent_section": parent_section,
        "llm_cache_list": [],
        "legal_document_id": doc_id_int,
        "document_type": doc_row.get("document_type") or "",
        "status": chunk_status_code,
        "legal_status_code": chunk_status_code,
        "legal_status": legal_status_label,
        "effective_from": _to_unix_timestamp(effective_from),
        "effective_to": _to_unix_timestamp(effective_to),
        "effective_date": str(eff_date or ""),
        "status_date": str(stat_date or ""),
        "issuance_date": str(iss_date or ""),
        "is_expired": is_expired,
    }
    if clause_status is not None:
        chunk_dict["clause_status"] = clause_status
    return chunk_id, chunk_dict


def build_ee_events_for_doc(
    *,
    workspace_id: str,
    doc_row: dict[str, Any],
    chunk_ids: list[str],
    artifact_uri: str,
    tag: str,
    shard_size: int,
) -> list[PipelineStageEvent]:
    """Build ENTITY_EXTRACTION shard events matching chunking.py:634-660."""
    doc_id_str = str(int(doc_row["id"]))
    title = doc_row.get("title") or f"legal-{doc_id_str}"
    run_id = f"{doc_id_str}-kgrebuild-{tag}"
    shard_size = max(1, shard_size)
    shard_count = math.ceil(len(chunk_ids) / shard_size)

    events: list[PipelineStageEvent] = []
    for shard_index in range(shard_count):
        start = shard_index * shard_size
        shard_chunk_ids = chunk_ids[start : start + shard_size]
        events.append(
            PipelineStageEvent(
                run_id=run_id,
                workspace_id=workspace_id,
                doc_id=doc_id_str,
                doc_type="legal",
                stage=StageName.ENTITY_EXTRACTION,
                artifact_uri=artifact_uri,
                shard_index=shard_index,
                shard_count=shard_count,
                counts={"chunks": len(shard_chunk_ids)},
                metadata={
                    "doc_type": "legal",
                    "legal_document_id": doc_id_str,
                    "document_name": title,
                    "file_path": title,
                    "chunks_artifact_uri": artifact_uri,
                    "chunk_ids": shard_chunk_ids,
                    "legal_single_shard": False,
                    "kg_rebuild": True,
                },
            )
        )
    return events


async def _write_chunks_artifact_s3(
    store: S3PipelineArtifactStore,
    tag: str,
    doc_id: str,
    rows: list[dict[str, Any]],
    workspace_id: str,
) -> ArtifactRef:
    payload = "".join(_json_dumps(row) + "\n" for row in rows).encode("utf-8")
    key = f"kgrebuild/{tag}/{doc_id}.chunks.jsonl"
    await store._put(key, payload)
    return ArtifactRef(
        uri=f"s3://{store.bucket}/{key}",
        kind="chunks",
        row_count=len(rows),
        checksum=_checksum(payload),
        metadata={"doc_id": doc_id, "workspace_id": workspace_id},
    )


async def _wait_for_low_lock_contention(
    conn: asyncpg.Connection,
    log: _StepLogger,
    threshold: int = LOCK_WAIT_THRESHOLD,
    sleep_seconds: float = LOCK_WAIT_SLEEP_SECONDS,
) -> None:
    while True:
        waiting = int(
            await conn.fetchval(
                """
                SELECT count(*)
                FROM pg_stat_activity
                WHERE wait_event_type = 'Lock' AND state = 'active'
                """
            )
            or 0
        )
        if waiting <= threshold:
            return
        log.log(
            f"PG lock-wait guard: {waiting} sessions waiting on locks (> {threshold}); "
            f"sleeping {sleep_seconds:.1f}s"
        )
        await asyncio.sleep(sleep_seconds)


# ---------------------------------------------------------------- sub-commands


async def cmd_plan(args: argparse.Namespace) -> None:
    workspace_id = _validate_workspace_uuid(args.workspace)
    shard_size = _extract_shard_size()
    log = _StepLogger(None)

    conn = await _connect_pg_readonly()
    try:
        ws_row = await conn.fetchrow(
            "SELECT id, name, is_legal_document_workspace FROM tbl_workspace WHERE id = $1",
            uuid.UUID(workspace_id),
        )
        ws_name = ws_row["name"] if ws_row else "<not found>"

        doc_chunk_rows = await conn.fetch(
            """
            SELECT d.id,
                   COALESCE(d.status, '<NULL>') AS status,
                   COALESCE(d.document_type, '<NULL>') AS document_type,
                   count(c.id)::bigint AS live_chunks
            FROM tbl_legal_document d
            JOIN tbl_lightrag_document_chunk c ON c.legal_document_id = d.id
            WHERE d.workspace_id = $1
              AND COALESCE(d.language, '') <> 'EN'
              AND COALESCE(d.process_status, '') <> 'DUPLICATED'
            GROUP BY d.id, d.status, d.document_type
            """,
            uuid.UUID(workspace_id),
        )

        by_status: dict[str, dict[str, int]] = {}
        by_doc_type: dict[str, dict[str, int]] = {}
        total_docs = len(doc_chunk_rows)
        total_chunks = 0
        expected_ee_shards = 0

        for r in doc_chunk_rows:
            cnt = int(r["live_chunks"])
            total_chunks += cnt
            expected_ee_shards += math.ceil(cnt / shard_size)

            st = r["status"]
            by_status.setdefault(st, {"docs": 0, "chunks": 0})
            by_status[st]["docs"] += 1
            by_status[st]["chunks"] += cnt

            dt = r["document_type"]
            by_doc_type.setdefault(dt, {"docs": 0, "chunks": 0})
            by_doc_type[dt]["docs"] += 1
            by_doc_type[dt]["chunks"] += cnt

        kg_sizes = await _collect_kg_sizes(conn, workspace_id)

        summary = {
            "workspace_id": workspace_id,
            "workspace_name": ws_name,
            "shard_size": shard_size,
            "live_docs": total_docs,
            "live_chunks": total_chunks,
            "expected_ee_shards": expected_ee_shards,
            "by_status": dict(sorted(by_status.items(), key=lambda x: -x[1]["chunks"])),
            "by_document_type": dict(
                sorted(by_doc_type.items(), key=lambda x: -x[1]["chunks"])
            ),
            "current_kg": kg_sizes,
        }
        log.log(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        await conn.close()


async def _copy_query_to_gzip_csv(
    conn: asyncpg.Connection, query: str, params: list[Any], dest: Path
) -> tuple[int, int]:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    newline_count = 0

    with gzip.open(tmp, "wb") as gz:

        async def _sink(chunk: bytes) -> None:
            nonlocal newline_count
            newline_count += chunk.count(b"\n")
            gz.write(chunk)

        await conn.copy_from_query(
            query,
            *params,
            output=_sink,
            format="csv",
            header=True,
        )

    os.replace(tmp, dest)
    # Subtract 1 header line; guard against empty result
    rows = max(0, newline_count - 1)
    return rows, dest.stat().st_size


async def cmd_backup(args: argparse.Namespace) -> None:
    workspace_id = _validate_workspace_uuid(args.workspace)
    sdir = _state_dir(args.state_dir, args.tag, workspace_id)
    sdir.mkdir(parents=True, exist_ok=True)
    log = _StepLogger(sdir / "backup.log")
    if (sdir / "backup.json").exists():
        log.log(f"backup.json already exists in {sdir}; keeping the original backup")
        return

    ws_uuid = uuid.UUID(workspace_id)
    queries = {
        "tbl_lightrag_entity": (
            "SELECT * FROM tbl_lightrag_entity WHERE workspace_id = $1",
            [ws_uuid],
        ),
        "tbl_lightrag_relation": (
            "SELECT * FROM tbl_lightrag_relation WHERE workspace_id = $1",
            [ws_uuid],
        ),
        "tbl_chunk_entity": (
            """
            SELECT ce.*
            FROM tbl_chunk_entity ce
            JOIN tbl_lightrag_entity e ON e.id = ce.entity_id
            WHERE e.workspace_id = $1
            """,
            [ws_uuid],
        ),
        "tbl_chunk_relation": (
            """
            SELECT cr.*
            FROM tbl_chunk_relation cr
            JOIN tbl_lightrag_relation r ON r.id = cr.relation_id
            WHERE r.workspace_id = $1
            """,
            [ws_uuid],
        ),
    }

    conn = await _connect_pg_readonly(timeout="300s")
    try:
        tables_meta: dict[str, dict[str, Any]] = {}
        for name, (sql, params) in queries.items():
            dest = sdir / f"{name}.csv.gz"
            t0 = time.perf_counter()
            row_count, byte_size = await _copy_query_to_gzip_csv(conn, sql, params, dest)
            elapsed = time.perf_counter() - t0
            tables_meta[name] = {
                "file": str(dest),
                "rows": row_count,
                "bytes": byte_size,
                "elapsed_seconds": round(elapsed, 3),
            }
            log.log(
                f"backup {name}: rows={row_count} bytes={byte_size} elapsed={elapsed:.2f}s file={dest}"
            )

        manifest = {
            "workspace_id": workspace_id,
            "tag": args.tag,
            "created_at": _utc_now_iso(),
            "tables": tables_meta,
        }
        backup_json = sdir / "backup.json"
        tmp_json = sdir / "backup.json.tmp"
        tmp_json.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(tmp_json, backup_json)
        log.log(f"wrote {backup_json}")
    finally:
        await conn.close()


async def _wipe_milvus_workspace(workspace_id: str, log: _StepLogger) -> dict[str, int]:
    sanitized = _sanitize_workspace_for_milvus(workspace_id)
    client = _milvus()
    deleted_totals: dict[str, int] = {}

    for coll in LEGAL_KG_COLLECTIONS:
        total = 0
        while True:
            rows = await asyncio.to_thread(
                client.query,
                collection_name=coll,
                filter=f'workspace_id == "{sanitized}"',
                output_fields=["id"],
                limit=WIPE_BATCH_SIZE,
            )
            if not rows:
                break
            ids = [str(r["id"]) for r in rows]
            id_expr = ", ".join(json.dumps(x) for x in ids)
            await asyncio.to_thread(
                client.delete,
                collection_name=coll,
                filter=f'workspace_id == "{sanitized}" and id in [{id_expr}]',
            )
            total += len(ids)
            log.log(f"wipe milvus {coll} ws={sanitized}: deleted_batch={len(ids)} total={total}")
            await asyncio.sleep(MILVUS_DELETE_SLEEP_SECONDS)
        deleted_totals[coll] = total
    return deleted_totals


async def _wipe_neo4j_workspace(workspace_id: str, log: _StepLogger) -> int:
    label = _escape_neo4j_label(workspace_id)
    driver, db_name = await _open_neo4j()
    total_deleted = 0
    try:
        async with driver.session(database=db_name) as session:
            # Delete relationships first in small batches: DETACH DELETE of hub nodes
            # with tens of thousands of edges exceeds dbms.memory.transaction.total.max.
            rel_total = 0
            while True:
                rec = await (
                    await session.run(
                        f"MATCH (n:`{label}`)-[r]->() WITH r LIMIT $limit DELETE r RETURN count(r) AS cnt",
                        limit=NEO4J_REL_BATCH_SIZE,
                    )
                ).single()
                deleted = int(rec["cnt"]) if rec else 0
                rel_total += deleted
                if deleted == 0:
                    break
                log.log(
                    f"wipe neo4j db={db_name} label={label}: deleted_rel_batch={deleted} rel_total={rel_total}"
                )
            while True:
                rec = await (
                    await session.run(
                        f"MATCH (n:`{label}`) WITH n LIMIT $limit DETACH DELETE n RETURN count(n) AS cnt",
                        limit=WIPE_BATCH_SIZE,
                    )
                ).single()
                deleted = int(rec["cnt"]) if rec else 0
                total_deleted += deleted
                if deleted == 0:
                    break
                log.log(
                    f"wipe neo4j db={db_name} label={label}: deleted_batch={deleted} total={total_deleted}"
                )
    finally:
        await driver.close()
    return total_deleted


async def _wipe_pg_workspace(
    conn: asyncpg.Connection, workspace_id: str, log: _StepLogger
) -> dict[str, int]:
    ws_uuid = uuid.UUID(workspace_id)
    deleted = {
        "tbl_chunk_relation": 0,
        "tbl_chunk_entity": 0,
        "tbl_lightrag_relation": 0,
        "tbl_lightrag_entity": 0,
    }

    # 1. Delete relations and their tbl_chunk_relation links in batches of 5000
    while True:
        await _wait_for_low_lock_contention(conn, log)
        async with conn.transaction():
            await conn.execute("SET LOCAL statement_timeout = '120s'")
            rel_rows = await conn.fetch(
                "SELECT id FROM tbl_lightrag_relation WHERE workspace_id = $1 LIMIT $2",
                ws_uuid,
                WIPE_BATCH_SIZE,
            )
            if not rel_rows:
                break
            rel_ids = [r["id"] for r in rel_rows]
            res_cr = await conn.execute(
                "DELETE FROM tbl_chunk_relation WHERE relation_id = ANY($1::uuid[])",
                rel_ids,
            )
            res_r = await conn.execute(
                "DELETE FROM tbl_lightrag_relation WHERE workspace_id = $1 AND id = ANY($2::uuid[])",
                ws_uuid,
                rel_ids,
            )
            cr_cnt = int(res_cr.split()[-1])
            r_cnt = int(res_r.split()[-1])
            deleted["tbl_chunk_relation"] += cr_cnt
            deleted["tbl_lightrag_relation"] += r_cnt
            log.log(
                f"wipe pg relations batch={len(rel_ids)} chunk_rel_del={cr_cnt} rel_del={r_cnt} "
                f"totals={deleted}"
            )

    # 2. Delete entities and their tbl_chunk_entity links in batches of 5000
    while True:
        await _wait_for_low_lock_contention(conn, log)
        async with conn.transaction():
            await conn.execute("SET LOCAL statement_timeout = '120s'")
            ent_rows = await conn.fetch(
                "SELECT id FROM tbl_lightrag_entity WHERE workspace_id = $1 LIMIT $2",
                ws_uuid,
                WIPE_BATCH_SIZE,
            )
            if not ent_rows:
                break
            ent_ids = [r["id"] for r in ent_rows]
            res_ce = await conn.execute(
                "DELETE FROM tbl_chunk_entity WHERE entity_id = ANY($1::uuid[])",
                ent_ids,
            )
            res_e = await conn.execute(
                "DELETE FROM tbl_lightrag_entity WHERE workspace_id = $1 AND id = ANY($2::uuid[])",
                ws_uuid,
                ent_ids,
            )
            ce_cnt = int(res_ce.split()[-1])
            e_cnt = int(res_e.split()[-1])
            deleted["tbl_chunk_entity"] += ce_cnt
            deleted["tbl_lightrag_entity"] += e_cnt
            log.log(
                f"wipe pg entities batch={len(ent_ids)} chunk_ent_del={ce_cnt} ent_del={e_cnt} "
                f"totals={deleted}"
            )

    return deleted


async def cmd_wipe(args: argparse.Namespace) -> None:
    workspace_id = _validate_workspace_uuid(args.workspace)
    sdir = _state_dir(args.state_dir, args.tag, workspace_id)
    backup_json = sdir / "backup.json"
    backup_exists = backup_json.is_file()

    if not args.dry_run and not backup_exists:
        raise SystemExit(
            f"REFUSING WIPE: required backup manifest not found at {backup_json}. "
            "Run `backup` for this workspace+tag first."
        )

    log = _StepLogger(None if args.dry_run else sdir / "wipe.log")
    conn = await (_connect_pg_readonly() if args.dry_run else _pg())
    try:
        before = await _collect_kg_sizes(conn, workspace_id)
        log.log(
            f"wipe workspace={workspace_id} tag={args.tag} dry_run={args.dry_run} "
            f"backup_exists={backup_exists} before={json.dumps(before, ensure_ascii=False)}"
        )
        if args.dry_run:
            return

        milvus_del = await _wipe_milvus_workspace(workspace_id, log)
        neo4j_del = await _wipe_neo4j_workspace(workspace_id, log)
        pg_del = await _wipe_pg_workspace(conn, workspace_id, log)
        after = await _collect_kg_sizes(conn, workspace_id)
        deleted_summary = {
            "milvus": milvus_del,
            "neo4j_nodes": neo4j_del,
            "pg": pg_del,
        }
        log.log(
            f"wipe COMPLETE deleted={json.dumps(deleted_summary)} "
            f"after={json.dumps(after, ensure_ascii=False)}"
        )
    finally:
        await conn.close()


async def _fetch_workspace_live_docs(
    conn: asyncpg.Connection, workspace_id: str, limit_docs: int = 0
) -> list[dict[str, Any]]:
    sql = """
        SELECT d.id,
               d.workspace_id::text AS workspace_id,
               d.title,
               d.document_code,
               d.document_type,
               d.status,
               d.effective_date,
               d.status_date,
               d.issuance_date,
               d.lien_quan_hieu_luc_tung_phan,
               d.lien_quan_dan_chieu
        FROM tbl_legal_document d
        WHERE d.workspace_id = $1
          AND COALESCE(d.language, '') <> 'EN'
          AND COALESCE(d.process_status, '') <> 'DUPLICATED'
          AND EXISTS (
              SELECT 1 FROM tbl_lightrag_document_chunk c WHERE c.legal_document_id = d.id
          )
        ORDER BY d.id ASC
    """
    params: list[Any] = [uuid.UUID(workspace_id)]
    if limit_docs > 0:
        sql += " LIMIT $2"
        params.append(limit_docs)
    rows = await conn.fetch(sql, *params)
    return [dict(r) for r in rows]


async def _fetch_doc_live_chunks(
    conn: asyncpg.Connection, doc_id: int
) -> list[dict[str, Any]]:
    rows = await conn.fetch(
        """
        SELECT id, content, tokens, order_index, parent_section
        FROM tbl_lightrag_document_chunk
        WHERE legal_document_id = $1
        ORDER BY order_index ASC, id ASC
        """,
        doc_id,
    )
    return [dict(r) for r in rows]


async def _count_inflight_ee_docs(
    conn: asyncpg.Connection, workspace_id: str, tag: str
) -> int:
    return int(
        await conn.fetchval(
            """
            SELECT COUNT(DISTINCT doc_id)
            FROM lightrag_pipeline_stage_runs
            WHERE workspace_id = $1
              AND stage = 'entity_extraction'
              AND status IN ('pending', 'running')
              AND run_id LIKE $2
            """,
            workspace_id,
            f"%-kgrebuild-{tag}",
        )
        or 0
    )


async def cmd_enqueue(args: argparse.Namespace) -> None:
    workspace_id = _validate_workspace_uuid(args.workspace)
    shard_size = _extract_shard_size()
    sdir = _state_dir(args.state_dir, args.tag, workspace_id)
    progress_file = sdir / "enqueued_docs.txt"

    log = _StepLogger(None if args.dry_run else sdir / "enqueue.log")
    done_doc_ids: set[str] = set()
    if progress_file.is_file():
        done_doc_ids = {
            line.strip()
            for line in progress_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    conn = await _connect_pg_readonly()
    try:
        fetch_limit = 3 if args.dry_run else (args.limit_docs or 0)
        docs = await _fetch_workspace_live_docs(
            conn, workspace_id, limit_docs=fetch_limit if args.dry_run else 0
        )
        pending_docs = [d for d in docs if str(d["id"]) not in done_doc_ids]
        if not args.dry_run and args.limit_docs and args.limit_docs > 0:
            pending_docs = pending_docs[: args.limit_docs]

        if args.dry_run:
            bucket = os.getenv("PIPELINE_ARTIFACT_BUCKET") or os.getenv("S3_BUCKET", "dev")
            sample_printed = False
            for doc in pending_docs[:3]:
                chunk_rows = await _fetch_doc_live_chunks(conn, int(doc["id"]))
                if not chunk_rows:
                    continue
                expiry_info = (
                    parse_partial_expiry_info(doc.get("lien_quan_hieu_luc_tung_phan"))
                    if doc.get("lien_quan_hieu_luc_tung_phan")
                    else None
                )
                chunks_map: dict[str, dict[str, Any]] = {}
                for crow in chunk_rows:
                    cid, cdict = build_chunk_dict_from_pg(doc, crow, expiry_info=expiry_info)
                    chunks_map[cid] = cdict
                rows = chunks_to_rows(chunks_map)
                artifact_uri = f"s3://{bucket}/kgrebuild/{args.tag}/{doc['id']}.chunks.jsonl"
                events = build_ee_events_for_doc(
                    workspace_id=workspace_id,
                    doc_row=doc,
                    chunk_ids=list(chunks_map.keys()),
                    artifact_uri=artifact_uri,
                    tag=args.tag,
                    shard_size=shard_size,
                )
                log.log(
                    f"DRY-RUN doc_id={doc['id']} type={doc.get('document_type')} "
                    f"status={doc.get('status')} chunks={len(rows)} ee_shards={len(events)} "
                    f"artifact_uri={artifact_uri}"
                )
                if not sample_printed and rows and events:
                    sample_printed = True
                    sample_chunk = rows[0]["chunk"]
                    log.log(f"SAMPLE CHUNK KEYS ({len(sample_chunk)}): {sorted(sample_chunk.keys())}")
                    log.log(f"SAMPLE EVENT JSON:\n{events[0].model_dump_json(indent=2)}")
            return

        # Real enqueue path (writes S3 artifact + coordinator outbox + Kafka publish)
        from aiokafka import AIOKafkaProducer

        if not KAFKA_BOOTSTRAP_SERVERS:
            raise ValueError("KAFKA_BOOTSTRAP_SERVERS must be set")

        sdir.mkdir(parents=True, exist_ok=True)
        artifact_store = S3PipelineArtifactStore()
        coordinator = create_coordinator_from_env()
        allocator = create_partition_allocator_from_env()
        producer = AIOKafkaProducer(bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS)
        await producer.start()

        async def _publish_one(ev: PipelineStageEvent) -> None:
            await publish_pipeline_event(
                producer, allocator, PIPELINE_LEGAL_ENTITY_EXTRACTION_TOPIC, ev
            )

        enqueued_docs = 0
        enqueued_shards = 0
        try:
            for doc in pending_docs:
                while args.max_inflight_docs > 0:
                    inflight = await _count_inflight_ee_docs(conn, workspace_id, args.tag)
                    if inflight < args.max_inflight_docs:
                        break
                    log.log(
                        f"Throttle: inflight_ee_docs={inflight} >= {args.max_inflight_docs}; "
                        "sleeping 10s"
                    )
                    await asyncio.sleep(10)

                doc_id_int = int(doc["id"])
                chunk_rows = await _fetch_doc_live_chunks(conn, doc_id_int)
                if not chunk_rows:
                    continue
                expiry_info = (
                    parse_partial_expiry_info(doc.get("lien_quan_hieu_luc_tung_phan"))
                    if doc.get("lien_quan_hieu_luc_tung_phan")
                    else None
                )
                chunks_map: dict[str, dict[str, Any]] = {}
                for crow in chunk_rows:
                    cid, cdict = build_chunk_dict_from_pg(doc, crow, expiry_info=expiry_info)
                    chunks_map[cid] = cdict

                rows = chunks_to_rows(chunks_map)
                artifact_ref = await _write_chunks_artifact_s3(
                    artifact_store, args.tag, str(doc_id_int), rows, workspace_id
                )
                events = build_ee_events_for_doc(
                    workspace_id=workspace_id,
                    doc_row=doc,
                    chunk_ids=list(chunks_map.keys()),
                    artifact_uri=artifact_ref.uri,
                    tag=args.tag,
                    shard_size=shard_size,
                )
                await coordinator.enqueue_events(events)
                await coordinator.publish_outbox(
                    _publish_one,
                    event_ids=[ev.event_id for ev in events],
                    limit=len(events),
                )
                with progress_file.open("a", encoding="utf-8") as fh:
                    fh.write(f"{doc_id_int}\n")
                enqueued_docs += 1
                enqueued_shards += len(events)
                if enqueued_docs % 50 == 0 or enqueued_docs == len(pending_docs):
                    log.log(
                        f"enqueued docs={enqueued_docs}/{len(pending_docs)} "
                        f"shards={enqueued_shards} last_doc_id={doc_id_int}"
                    )
        finally:
            await producer.stop()
            await allocator.finalize()
            await coordinator.finalize()
    finally:
        await conn.close()


async def cmd_status(args: argparse.Namespace) -> None:
    workspace_id = _validate_workspace_uuid(args.workspace)
    log = _StepLogger(None)

    conn = await _connect_pg_readonly()
    try:
        rows = await conn.fetch(
            """
            SELECT stage, status, count(*)::bigint AS cnt
            FROM lightrag_pipeline_stage_runs
            WHERE workspace_id = $1
              AND run_id LIKE $2
            GROUP BY stage, status
            ORDER BY stage, status
            """,
            workspace_id,
            f"%-kgrebuild-{args.tag}",
        )
        stages: dict[str, dict[str, int]] = {}
        for r in rows:
            stages.setdefault(r["stage"], {})[r["status"]] = int(r["cnt"])
        kg_sizes = await _collect_kg_sizes(conn, workspace_id)
        summary = {
            "workspace_id": workspace_id,
            "tag": args.tag,
            "stage_runs": stages,
            "current_kg": kg_sizes,
        }
        log.log(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        await conn.close()




# ---------------------------------------------------------------- bulk-build


def _read_rss_bytes() -> int:
    """Return current process RSS in bytes."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def _read_cgroup_memory_limit_bytes() -> int | None:
    """Return container memory limit in bytes from cgroup v2 or v1, or None if unlimited."""
    candidates = (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    )
    for path in candidates:
        try:
            raw = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not raw or raw == "max":
            continue
        try:
            val = int(raw)
        except ValueError:
            continue
        if 0 < val < (1 << 50):
            return val
    return None


def maybe_halve_batch_size(
    docs_per_batch: int,
    rss_bytes: int,
    limit_bytes: int | None,
    threshold: float = BULK_MEMORY_RSS_RATIO_THRESHOLD,
) -> int:
    """Halve docs_per_batch when process RSS exceeds threshold of the memory limit."""
    if (
        limit_bytes is not None
        and limit_bytes > 0
        and rss_bytes > limit_bytes * threshold
        and docs_per_batch > 1
    ):
        return max(1, docs_per_batch // 2)
    return docs_per_batch


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _write_extract_cache_gz(path: Path, results: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    rows = serialize_extraction_results(results)
    with gzip.open(tmp_path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(_json_dumps(row) + "\n")
    os.replace(tmp_path, path)


def _read_extract_cache_gz(path: Path) -> list[Any]:
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return deserialize_extraction_results(rows)


def _batch_doc_ids_sha1(doc_ids: list[int]) -> str:
    payload = ",".join(str(int(d)) for d in doc_ids).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def _extract_cache_meta_path(cache_path: Path) -> Path:
    name = cache_path.name
    if name.endswith(".jsonl.gz"):
        return cache_path.with_name(name[: -len(".jsonl.gz")] + ".meta.json")
    return cache_path.with_suffix(cache_path.suffix + ".meta.json")


def _write_extract_cache_with_meta(
    cache_path: Path,
    results: list[Any],
    *,
    doc_offset: int,
    doc_count: int,
    doc_ids_sha1: str,
    mode_counts: dict[str, int],
) -> None:
    _write_extract_cache_gz(cache_path, results)
    meta_path = _extract_cache_meta_path(cache_path)
    _write_json_atomic(
        meta_path,
        {
            "doc_offset": int(doc_offset),
            "doc_count": int(doc_count),
            "doc_ids_sha1": doc_ids_sha1,
            "mode_counts": dict(mode_counts),
        },
    )


def _read_matching_extract_cache(
    cache_path: Path,
    *,
    doc_offset: int,
    doc_count: int,
    doc_ids_sha1: str,
) -> tuple[list[Any] | None, dict[str, int] | None, str]:
    """Return (results, mode_counts, reason) if cache+sidecar exist and match batch metadata."""
    if not cache_path.exists():
        return None, None, "missing"
    meta_path = _extract_cache_meta_path(cache_path)
    if not meta_path.exists():
        return None, None, "missing_meta"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None, "corrupt_meta"
    if (
        meta.get("doc_offset") != int(doc_offset)
        or meta.get("doc_count") != int(doc_count)
        or meta.get("doc_ids_sha1") != doc_ids_sha1
    ):
        return None, None, "mismatch"
    try:
        results = _read_extract_cache_gz(cache_path)
    except (OSError, ValueError):
        return None, None, "corrupt_cache"
    saved_counts = meta.get("mode_counts")
    return results, (dict(saved_counts) if isinstance(saved_counts, dict) else None), "hit"


async def _fetch_docs_live_chunks_batch(
    conn: asyncpg.Connection, doc_ids: list[int]
) -> dict[int, list[dict[str, Any]]]:
    if not doc_ids:
        return {}
    rows = await conn.fetch(
        """
        SELECT legal_document_id, id, content, tokens, order_index, parent_section
        FROM tbl_lightrag_document_chunk
        WHERE legal_document_id = ANY($1::int[])
        ORDER BY legal_document_id ASC, order_index ASC, id ASC
        """,
        doc_ids,
    )
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        did = int(row["legal_document_id"])
        grouped.setdefault(did, []).append(dict(row))
    return grouped


def _build_batch_doc_chunks(
    docs: list[dict[str, Any]],
    chunks_by_doc_id: dict[int, list[dict[str, Any]]],
) -> list[tuple[int, dict[str, dict[str, Any]]]]:
    result: list[tuple[int, dict[str, dict[str, Any]]]] = []
    for doc in docs:
        doc_id_int = int(doc["id"])
        chunk_rows = chunks_by_doc_id.get(doc_id_int) or []
        if not chunk_rows:
            continue
        expiry_info = (
            parse_partial_expiry_info(doc.get("lien_quan_hieu_luc_tung_phan"))
            if doc.get("lien_quan_hieu_luc_tung_phan")
            else None
        )
        chunks_map: dict[str, dict[str, Any]] = {}
        for crow in chunk_rows:
            cid, cdict = build_chunk_dict_from_pg(doc, crow, expiry_info=expiry_info)
            chunks_map[cid] = cdict
        result.append((doc_id_int, chunks_map))
    return result


def _classify_doc_chunks(
    doc_chunks_list: list[tuple[int, dict[str, dict[str, Any]]]]
) -> tuple[
    list[tuple[int, int, dict[str, dict[str, Any]]]],
    list[tuple[int, int, dict[str, dict[str, Any]]]],
    dict[str, int],
]:
    """Partition docs into non-LLM and LLM-bearing groups and return chunk mode counts."""
    non_llm_items: list[tuple[int, int, dict[str, dict[str, Any]]]] = []
    llm_items: list[tuple[int, int, dict[str, dict[str, Any]]]] = []
    counts = {
        "chunks": 0,
        "llm_chunks": 0,
        "rule_chunks": 0,
        "vector_only_chunks": 0,
    }
    for order_idx, (doc_id_int, chunks_map) in enumerate(doc_chunks_list):
        doc_has_llm = False
        for chunk in chunks_map.values():
            counts["chunks"] += 1
            mode = classify_chunk_extraction_mode(chunk)
            if mode == ExtractionMode.KG_LLM:
                counts["llm_chunks"] += 1
                doc_has_llm = True
            elif mode == ExtractionMode.KG_RULE_ONLY:
                counts["rule_chunks"] += 1
            else:
                counts["vector_only_chunks"] += 1
        if doc_has_llm:
            llm_items.append((order_idx, doc_id_int, chunks_map))
        else:
            non_llm_items.append((order_idx, doc_id_int, chunks_map))
    return non_llm_items, llm_items, counts


async def extract_docs_batch(
    rag: Any,
    doc_chunks_list: list[tuple[int, dict[str, dict[str, Any]]]],
    *,
    llm_concurrency: int = 48,
    rule_concurrency: int = BULK_RULE_CONCURRENCY,
) -> tuple[list[Any], dict[str, int]]:
    """Run stage-identical entity extraction on a batch of docs.

    LLM-bearing docs share a bounded asyncio.Semaphore(llm_concurrency) around
    rag.llm_model_func, while rule/vector-only docs run independently without
    waiting on LLM calls.
    """
    non_llm_items, llm_items, counts = _classify_doc_chunks(doc_chunks_list)
    if not doc_chunks_list:
        return [], counts

    effective_llm_conc = max(1, int(llm_concurrency))
    effective_rule_conc = max(1, int(rule_concurrency))
    llm_sem = asyncio.Semaphore(effective_llm_conc)
    llm_task_sem = asyncio.Semaphore(effective_llm_conc)
    rule_sem = asyncio.Semaphore(effective_rule_conc)

    orig_llm_func = getattr(rag, "llm_model_func", None)
    orig_max_async = getattr(rag, "llm_model_max_async", effective_llm_conc)
    orig_addon_params = dict(getattr(rag, "addon_params", {}) or {})

    if callable(orig_llm_func):

        async def _bounded_llm_func(*args: Any, **kwargs: Any) -> Any:
            async with llm_sem:
                return await orig_llm_func(*args, **kwargs)

        rag.llm_model_func = _bounded_llm_func

    rag.llm_model_max_async = max(int(orig_max_async or 1), effective_llm_conc)
    rag.addon_params = dict(orig_addon_params)
    rag.addon_params["entity_extraction_skip_failed_chunks"] = False

    results_by_order: dict[int, list[Any]] = {}

    async def _run_non_llm_doc(
        order_idx: int, chunks_map: dict[str, dict[str, Any]]
    ) -> None:
        async with rule_sem:
            doc_res, _ = await extract_chunk_batch(rag, chunks_map)
            results_by_order[order_idx] = doc_res

    async def _run_llm_doc(
        order_idx: int, chunks_map: dict[str, dict[str, Any]]
    ) -> None:
        async with llm_task_sem:
            doc_res, _ = await extract_chunk_batch(rag, chunks_map)
            results_by_order[order_idx] = doc_res

    try:
        tasks = [
            asyncio.create_task(_run_non_llm_doc(idx, cmap))
            for idx, _did, cmap in non_llm_items
        ] + [
            asyncio.create_task(_run_llm_doc(idx, cmap))
            for idx, _did, cmap in llm_items
        ]
        if tasks:
            await asyncio.gather(*tasks)
    finally:
        if callable(orig_llm_func):
            rag.llm_model_func = orig_llm_func
        rag.llm_model_max_async = orig_max_async
        rag.addon_params = orig_addon_params

    merged_results: list[Any] = []
    for order_idx in range(len(doc_chunks_list)):
        merged_results.extend(results_by_order.get(order_idx, []))
    return merged_results, counts


def _build_bulk_stage_event(
    workspace_id: str,
    tag: str,
    batch_index: int,
    stage: StageName,
) -> PipelineStageEvent:
    return PipelineStageEvent(
        run_id=f"kgbulk-{tag}",
        workspace_id=workspace_id,
        doc_id=f"kgbulk-{tag}-{batch_index}",
        doc_type="legal",
        stage=stage,
        metadata={
            "doc_type": "legal",
            "kg_rebuild": True,
            "kg_bulk_batch": batch_index,
        },
    )


async def run_bulk_build(
    *,
    workspace_id: str,
    tag: str,
    state_dir: Path,
    docs: list[dict[str, Any]],
    fetch_chunks_fn: Any,
    count_pg_kg_fn: Any,
    rag_factory: Any,
    docs_per_batch: int = 1000,
    llm_concurrency: int = 48,
    merge_fn: Any = merge_nodes_and_edges,
    upsert_vectors_fn: Any = upsert_kg_vector_rows,
    extract_docs_fn: Any = extract_docs_batch,
    ensure_constraint_fn: Any = None,
    rss_reader: Any = _read_rss_bytes,
    memory_limit_reader: Any = _read_cgroup_memory_limit_bytes,
    log: _StepLogger | None = None,
) -> dict[str, Any]:
    """Execute resumable per-workspace bulk KG build across batches of live docs."""
    backup_manifest = state_dir / "backup.json"
    if not backup_manifest.exists():
        raise SystemExit(
            f"REFUSING BULK-BUILD: backup manifest not found at {backup_manifest}. "
            f"Run backup first."
        )

    progress_path = state_dir / "bulk-progress.json"
    is_resume = progress_path.exists()
    if not is_resume:
        pg_counts = await count_pg_kg_fn()
        if int(pg_counts.get("tbl_lightrag_entity", 0)) > 0:
            raise SystemExit(
                "REFUSING BULK-BUILD: workspace KG is not empty in PG: "
                f"{json.dumps(pg_counts, ensure_ascii=False)}"
            )
        if ensure_constraint_fn is not None:
            await ensure_constraint_fn()
        doc_offset = 0
        batch_index = 0
        current_docs_per_batch = max(1, int(docs_per_batch))
        cumulative = {
            "docs": 0,
            "chunks": 0,
            "llm_chunks": 0,
            "rule_chunks": 0,
            "vector_only_chunks": 0,
            "entities": 0,
            "relations": 0,
            "batches": 0,
        }
    else:
        saved = json.loads(progress_path.read_text(encoding="utf-8"))
        doc_offset = int(saved.get("next_doc_offset", 0))
        batch_index = int(saved.get("last_completed_batch", -1)) + 1
        saved_batch_size = int(saved.get("docs_per_batch") or docs_per_batch)
        current_docs_per_batch = max(1, min(int(docs_per_batch), saved_batch_size))
        cumulative = dict(
            saved.get(
                "cumulative",
                {
                    "docs": 0,
                    "chunks": 0,
                    "llm_chunks": 0,
                    "rule_chunks": 0,
                    "vector_only_chunks": 0,
                    "entities": 0,
                    "relations": 0,
                    "batches": 0,
                },
            )
        )

    logger_inst = log or _StepLogger(state_dir / "bulk-build.log")
    extract_dir = state_dir / "extract"
    context = StageExecutionContext(
        artifact_store=None,
        coordinator=None,
        rag_factory=rag_factory,
    )

    init_ee_event = _build_bulk_stage_event(
        workspace_id, tag, batch_index, StageName.ENTITY_EXTRACTION
    )
    init_merge_event = _build_bulk_stage_event(
        workspace_id, tag, batch_index, StageName.KG_MERGE
    )
    init_embed_event = _build_bulk_stage_event(
        workspace_id, tag, batch_index, StageName.KG_EMBEDDING
    )
    rag_ee = await get_rag_for_event(
        context, init_ee_event, profile=StageName.ENTITY_EXTRACTION
    )
    rag_merge = await get_rag_for_event(
        context, init_merge_event, profile=StageName.KG_MERGE
    )
    rag_embed = await get_rag_for_event(
        context, init_embed_event, profile=StageName.KG_EMBEDDING
    )

    mem_limit_bytes = memory_limit_reader()
    logger_inst.log(
        f"bulk-build start workspace={workspace_id} tag={tag} resume={is_resume} "
        f"total_docs={len(docs)} start_offset={doc_offset} start_batch={batch_index} "
        f"docs_per_batch={current_docs_per_batch} llm_concurrency={llm_concurrency} "
        f"mem_limit_mb={round(mem_limit_bytes / (1024 * 1024), 1) if mem_limit_bytes else 'unlimited'}"
    )

    next_extract_offset = doc_offset
    next_extract_batch_index = batch_index
    completed_doc_offset = doc_offset

    async def _prepare_and_extract(
        b_index: int,
        b_offset: int,
        b_docs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        extract_started = time.perf_counter()
        batch_doc_ids = [int(d["id"]) for d in b_docs]
        doc_ids_sha1 = _batch_doc_ids_sha1(batch_doc_ids)
        cache_path = extract_dir / f"batch-{b_index}.jsonl.gz"

        cached_results, cached_counts, cache_status = _read_matching_extract_cache(
            cache_path,
            doc_offset=b_offset,
            doc_count=len(b_docs),
            doc_ids_sha1=doc_ids_sha1,
        )
        if cached_results is not None:
            if cached_counts is None:
                chunks_by_doc_id = await fetch_chunks_fn(batch_doc_ids)
                doc_chunks_list = _build_batch_doc_chunks(b_docs, chunks_by_doc_id)
                _, _, cached_counts = _classify_doc_chunks(doc_chunks_list)
            logger_inst.log(
                f"batch={b_index} loaded cached extraction from {cache_path} "
                f"results={len(cached_results)} sha1={doc_ids_sha1[:10]}"
            )
            return {
                "batch_index": b_index,
                "doc_offset": b_offset,
                "doc_count": len(b_docs),
                "doc_ids_sha1": doc_ids_sha1,
                "results": cached_results,
                "mode_counts": cached_counts,
                "extract_s": time.perf_counter() - extract_started,
                "cache_hit": True,
            }

        if cache_status != "missing":
            logger_inst.log(
                f"batch={b_index} ignoring extraction cache ({cache_status}) "
                f"offset={b_offset} count={len(b_docs)} sha1={doc_ids_sha1[:10]}; re-extracting"
            )

        chunks_by_doc_id = await fetch_chunks_fn(batch_doc_ids)
        doc_chunks_list = _build_batch_doc_chunks(b_docs, chunks_by_doc_id)
        batch_results, mode_counts = await extract_docs_fn(
            rag_ee, doc_chunks_list, llm_concurrency=llm_concurrency
        )
        _write_extract_cache_with_meta(
            cache_path,
            batch_results,
            doc_offset=b_offset,
            doc_count=len(b_docs),
            doc_ids_sha1=doc_ids_sha1,
            mode_counts=mode_counts,
        )
        return {
            "batch_index": b_index,
            "doc_offset": b_offset,
            "doc_count": len(b_docs),
            "doc_ids_sha1": doc_ids_sha1,
            "results": batch_results,
            "mode_counts": mode_counts,
            "extract_s": time.perf_counter() - extract_started,
            "cache_hit": False,
        }

    def _schedule_next_extract(batch_size: int) -> asyncio.Task[dict[str, Any]] | None:
        nonlocal next_extract_offset, next_extract_batch_index
        if next_extract_offset >= len(docs):
            return None
        b_offset = next_extract_offset
        b_index = next_extract_batch_index
        b_docs = docs[b_offset : b_offset + max(1, int(batch_size))]
        next_extract_offset += len(b_docs)
        next_extract_batch_index += 1
        return asyncio.create_task(_prepare_and_extract(b_index, b_offset, b_docs))

    # Vector upserts of batch i run in the background while batch i+1 merges.
    # Progress for batch i is only recorded once its vectors are written.
    pending_vector: tuple[dict[str, Any], asyncio.Task[float]] | None = None

    async def _upsert_batch_vectors(rows: list[dict[str, Any]], label: str) -> float:
        started = time.perf_counter()
        for off in range(0, len(rows), BULK_VECTOR_UPSERT_BATCH_SIZE):
            await upsert_vectors_fn(
                rag_embed,
                rows[off : off + BULK_VECTOR_UPSERT_BATCH_SIZE],
                label_suffix=f"doc_id={label} offset={off}",
            )
        return time.perf_counter() - started

    async def _finish_pending_vector() -> None:
        nonlocal pending_vector, current_docs_per_batch, completed_doc_offset
        assert pending_vector is not None
        info, task = pending_vector
        wait_started = time.perf_counter()
        vector_s = await task
        vector_wait_s = time.perf_counter() - wait_started
        pending_vector = None
        b_idx = info["batch_index"]
        mode_counts = info["mode_counts"]

        rss_bytes = rss_reader()
        rss_mb = rss_bytes / (1024 * 1024)
        next_batch_size = maybe_halve_batch_size(
            current_docs_per_batch, rss_bytes, mem_limit_bytes
        )
        if next_batch_size < current_docs_per_batch:
            logger_inst.log(
                f"memory-guard batch={b_idx} rss_mb={rss_mb:.1f} "
                f"limit_mb={mem_limit_bytes / (1024 * 1024):.1f} "
                f"halving docs_per_batch {current_docs_per_batch} -> {next_batch_size} "
                f"(applies to batches not yet scheduled)"
            )

        completed_doc_offset = info["doc_offset"] + info["doc_count"]
        cumulative["docs"] += info["doc_count"]
        cumulative["chunks"] += mode_counts["chunks"]
        cumulative["llm_chunks"] += mode_counts["llm_chunks"]
        cumulative["rule_chunks"] += mode_counts["rule_chunks"]
        cumulative["vector_only_chunks"] += mode_counts["vector_only_chunks"]
        cumulative["entities"] += info["entities"]
        cumulative["relations"] += info["relations"]
        cumulative["batches"] += 1

        progress_payload = {
            "workspace_id": workspace_id,
            "tag": tag,
            "last_completed_batch": b_idx,
            "next_doc_offset": completed_doc_offset,
            "total_docs": len(docs),
            "docs_per_batch": next_batch_size,
            "cumulative": cumulative,
            "updated_at": _utc_now_iso(),
        }
        _write_json_atomic(progress_path, progress_payload)

        logger_inst.log(
            f"batch={b_idx} docs={info['doc_count']} chunks={mode_counts['chunks']} "
            f"llm_chunks={mode_counts['llm_chunks']} rule_chunks={mode_counts['rule_chunks']} "
            f"extract_s={info['extract_s']:.2f} merge_s={info['merge_s']:.2f} "
            f"vector_s={vector_s:.2f} vector_wait_s={vector_wait_s:.2f} "
            f"entities={info['entities']} relations={info['relations']} "
            f"generic_dropped_entities={info['generic_dropped_entities']} "
            f"generic_dropped_relations={info['generic_dropped_relations']} "
            f"rss_mb={rss_mb:.1f}"
        )
        current_docs_per_batch = next_batch_size

    current_task: asyncio.Task[dict[str, Any]] | None = _schedule_next_extract(
        current_docs_per_batch
    )
    next_task: asyncio.Task[dict[str, Any]] | None = None

    try:
        while current_task is not None:
            extracted = await current_task
            current_task = None

            # Start extracting batch i+1 immediately while merging + upserting vectors of batch i
            next_task = _schedule_next_extract(current_docs_per_batch)

            b_idx = int(extracted["batch_index"])
            b_doc_count = int(extracted["doc_count"])
            mode_counts = extracted["mode_counts"]
            batch_results = extracted["results"]
            generic_dropped_entities = 0
            generic_dropped_relations = 0
            batch_results = canonicalize_legal_document_names(batch_results)
            if _env_bool("LEGAL_KG_DROP_GENERIC_STRUCTURE", True):
                (
                    batch_results,
                    generic_dropped_entities,
                    generic_dropped_relations,
                ) = drop_generic_legal_structure_items(batch_results)
            extract_s = float(extracted["extract_s"])

            merge_started = time.perf_counter()
            batch_doc_label = f"kgbulk-{tag}-{b_idx}"
            if batch_results:
                merge_result = await merge_fn(
                    chunk_results=batch_results,
                    knowledge_graph_inst=rag_merge.chunk_entity_relation_graph,
                    entity_vdb=None,
                    relationships_vdb=None,
                    global_config=_merge_global_config(rag_merge),
                    full_entities_storage=rag_merge.full_entities,
                    full_relations_storage=rag_merge.full_relations,
                    doc_id=batch_doc_label,
                    pipeline_status={"latest_message": "", "history_messages": []},
                    pipeline_status_lock=asyncio.Lock(),
                    llm_response_cache=rag_merge.llm_response_cache,
                    entity_chunks_storage=rag_merge.entity_chunks,
                    relation_chunks_storage=rag_merge.relation_chunks,
                    current_file_number=1,
                    total_files=1,
                    file_path="kgbulk",
                )
            else:
                merge_result = {"entities": [], "added_entities": [], "relations": []}
            merge_s = time.perf_counter() - merge_started

            batch_event = _build_bulk_stage_event(
                workspace_id, tag, b_idx, StageName.KG_MERGE
            )
            vector_rows = _build_vector_payload(batch_event, merge_result)
            batch_entities = len(merge_result.get("entities", [])) + len(
                merge_result.get("added_entities", [])
            )
            batch_relations = len(merge_result.get("relations", []))

            # Batch i-1 vectors were written while this batch merged; finish them
            # (and record their progress) before queueing batch i, so upserts of
            # the same entity stay in batch order.
            if pending_vector is not None:
                await _finish_pending_vector()

            pending_vector = (
                {
                    "batch_index": b_idx,
                    "doc_offset": int(extracted["doc_offset"]),
                    "doc_count": b_doc_count,
                    "mode_counts": mode_counts,
                    "extract_s": extract_s,
                    "merge_s": merge_s,
                    "entities": batch_entities,
                    "relations": batch_relations,
                    "generic_dropped_entities": generic_dropped_entities,
                    "generic_dropped_relations": generic_dropped_relations,
                },
                asyncio.create_task(_upsert_batch_vectors(vector_rows, batch_doc_label)),
            )

            current_task = next_task
            next_task = None

        if pending_vector is not None:
            await _finish_pending_vector()
    except Exception:
        # Keep the progress of a batch whose vectors are (or will be) written,
        # so a resume does not redo it.
        if pending_vector is not None:
            failed_batch = pending_vector[0]["batch_index"]
            try:
                await _finish_pending_vector()
            except Exception as vector_exc:
                logger_inst.log(
                    f"batch={failed_batch} vector upsert failed during shutdown: {vector_exc}"
                )
        raise
    finally:
        if pending_vector is not None and not pending_vector[1].done():
            pending_vector[1].cancel()
            await asyncio.gather(pending_vector[1], return_exceptions=True)
        for pending in (current_task, next_task):
            if pending is not None and not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)

    return {
        "workspace_id": workspace_id,
        "tag": tag,
        "total_docs": len(docs),
        "next_doc_offset": completed_doc_offset,
        "docs_per_batch": current_docs_per_batch,
        "cumulative": cumulative,
    }


async def cmd_bulk_build(args: argparse.Namespace) -> None:
    workspace_id = _validate_workspace_uuid(args.workspace)
    os.environ.setdefault("LEGAL_KG_INCLUDE_INACTIVE_STATUS", "true")
    sdir = _state_dir(args.state_dir, args.tag, workspace_id)

    if args.dry_run:
        log = _StepLogger(None)
        effective_limit = args.limit_docs if args.limit_docs > 0 else 20
        batch_limit = min(effective_limit, max(1, int(args.docs_per_batch)))
        conn = await _connect_pg_readonly()
        try:
            docs = await _fetch_workspace_live_docs(
                conn, workspace_id, limit_docs=batch_limit
            )
            doc_ids = [int(d["id"]) for d in docs]
            chunks_by_doc_id = await _fetch_docs_live_chunks_batch(conn, doc_ids)
            doc_chunks_list = _build_batch_doc_chunks(docs, chunks_by_doc_id)
            _, _, mode_counts = _classify_doc_chunks(doc_chunks_list)

            rule_entities = 0
            rule_relations = 0
            rule_chunks_run = 0
            for _did, chunks_map in doc_chunks_list:
                for cid, cdict in chunks_map.items():
                    mode = classify_chunk_extraction_mode(cdict)
                    if mode == ExtractionMode.KG_RULE_ONLY:
                        rule_chunks_run += 1
                        maybe_nodes, maybe_edges = extract_legal_rule_kg(cid, cdict)
                        rule_entities += len(maybe_nodes)
                        rule_relations += len(maybe_edges)

            pg_counts = await _count_pg_kg(conn, workspace_id)
            summary = {
                "dry_run": True,
                "workspace_id": workspace_id,
                "tag": args.tag,
                "backup_present": (sdir / "backup.json").exists(),
                "current_pg_kg": pg_counts,
                "docs_sampled": len(docs),
                "docs_with_chunks": len(doc_chunks_list),
                "chunks": mode_counts["chunks"],
                "vector_only_chunks": mode_counts["vector_only_chunks"],
                "rule_only_chunks": mode_counts["rule_chunks"],
                "llm_chunks": mode_counts["llm_chunks"],
                "rule_only_chunks_extracted": rule_chunks_run,
                "rule_only_entities": rule_entities,
                "rule_only_relations": rule_relations,
                "llm_calls": 0,
            }
            log.log(json.dumps(summary, ensure_ascii=False, indent=2))
        finally:
            await conn.close()
        return

    from kafka_worker.helper.helpers import (
        close_cached_rag_instances,
        get_initialized_rag_instance,
    )

    conn = await _connect_pg_readonly()
    try:
        docs = await _fetch_workspace_live_docs(
            conn, workspace_id, limit_docs=args.limit_docs
        )

        async def _fetch_chunks(doc_ids: list[int]) -> dict[int, list[dict[str, Any]]]:
            return await _fetch_docs_live_chunks_batch(conn, doc_ids)

        async def _count_pg() -> dict[str, int]:
            return await _count_pg_kg(conn, workspace_id)

        async def _ensure_constraint() -> dict[str, Any]:
            driver, db_name = await _open_neo4j()
            try:
                return await ensure_entity_id_constraint(
                    driver,
                    workspace_id,
                    database=db_name,
                    log=_StepLogger(sdir / "bulk-build.log"),
                )
            finally:
                await driver.close()

        try:
            summary = await run_bulk_build(
                workspace_id=workspace_id,
                tag=args.tag,
                state_dir=sdir,
                docs=docs,
                fetch_chunks_fn=_fetch_chunks,
                count_pg_kg_fn=_count_pg,
                rag_factory=get_initialized_rag_instance,
                docs_per_batch=args.docs_per_batch,
                llm_concurrency=args.llm_concurrency,
                ensure_constraint_fn=_ensure_constraint,
            )
            _StepLogger(sdir / "bulk-build.log").log(
                "BULK-BUILD COMPLETE: " + json.dumps(summary, ensure_ascii=False)
            )
        finally:
            await close_cached_rag_instances()
    finally:
        await conn.close()


# ---------------------------------------------------------------- pg-resync


def parse_doc_ids_file(path: str | Path) -> list[int]:
    """Parse first whitespace-separated token of each non-empty, non-comment line as doc id."""
    doc_ids: set[int] = set()
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        token = line.split()[0]
        doc_ids.add(int(token))
    return sorted(doc_ids)


def _as_bool_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes"}
    return bool(val)


async def _fetch_neo4j_kg_for_chunks(
    workspace_id: str,
    chunk_id_tokens: list[str],
    doc_node_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read the KG of the given chunks from Neo4j.

    Document-to-document edges (hierarchy.py) carry an empty source_id, so they are
    matched by their document endpoint (doc_node_ids) instead of by chunk id.
    """
    if not chunk_id_tokens:
        return [], []
    doc_node_ids = list(doc_node_ids or [])
    label = _escape_neo4j_label(workspace_id)
    driver, db_name = await _open_neo4j()
    entities: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    try:
        async with driver.session(
            database=db_name, default_access_mode="READ"
        ) as session:
            node_res = await session.run(
                f"""
                MATCH (n:`{label}`)
                WHERE ANY(cid IN split(coalesce(n.source_id, ''), $sep) WHERE cid IN $chunk_ids)
                RETURN n.entity_id AS entity_name,
                       coalesce(n.source_id, '') AS source_id
                """,
                sep=GRAPH_FIELD_SEP,
                chunk_ids=chunk_id_tokens,
            )
            async for rec in node_res:
                name = rec["entity_name"]
                if name:
                    entities.append(
                        {
                            "entity_name": str(name),
                            "source_id": str(rec["source_id"] or ""),
                        }
                    )

            edge_res = await session.run(
                f"""
                MATCH (s:`{label}`)-[r:DIRECTED]->(t:`{label}`)
                WHERE ANY(cid IN split(coalesce(r.source_id, ''), $sep) WHERE cid IN $chunk_ids)
                   OR (coalesce(r.source_id, '') = ''
                       AND (s.entity_id IN $doc_node_ids OR t.entity_id IN $doc_node_ids))
                RETURN s.entity_id AS src_id,
                       t.entity_id AS tgt_id,
                       coalesce(r.keywords, 'UNKNOWN') AS keywords,
                       coalesce(r.source_id, '') AS source_id,
                       coalesce(r.directed, false) AS directed
                """,
                sep=GRAPH_FIELD_SEP,
                chunk_ids=chunk_id_tokens,
                doc_node_ids=doc_node_ids,
            )
            async for rec in edge_res:
                src_id = rec["src_id"]
                tgt_id = rec["tgt_id"]
                if src_id and tgt_id:
                    relations.append(
                        {
                            "src_id": str(src_id),
                            "tgt_id": str(tgt_id),
                            "keywords": str(rec["keywords"] or "UNKNOWN"),
                            "source_id": str(rec["source_id"] or ""),
                            "directed": _as_bool_flag(rec["directed"]),
                        }
                    )
    finally:
        await driver.close()
    return entities, relations


async def cmd_pg_resync(args: argparse.Namespace) -> None:
    workspace_id = _validate_workspace_uuid(args.workspace)
    log = _StepLogger(None)
    doc_ids = parse_doc_ids_file(args.doc_ids_file)
    if not doc_ids:
        log.log(
            json.dumps(
                {
                    "dry_run": bool(args.dry_run),
                    "workspace_id": workspace_id,
                    "doc_ids_file": str(args.doc_ids_file),
                    "docs": 0,
                    "live_chunks_for_docs": 0,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    conn = await _connect_pg_readonly()
    try:
        chunk_rows = await conn.fetch(
            """
            SELECT c.id::text AS chunk_id
            FROM tbl_lightrag_document_chunk c
            JOIN tbl_legal_document d ON d.id = c.legal_document_id
            WHERE d.workspace_id = $1
              AND d.id = ANY($2::int[])
            """,
            uuid.UUID(workspace_id),
            doc_ids,
        )
        raw_chunk_ids = [str(r["chunk_id"]) for r in chunk_rows]
        chunk_id_tokens: list[str] = []
        for cid in raw_chunk_ids:
            chunk_id_tokens.append(cid)
            if not cid.startswith("chunk-"):
                chunk_id_tokens.append(f"chunk-{cid}")

        doc_rows = await conn.fetch(
            "SELECT id, tvpl_key FROM tbl_legal_document WHERE id = ANY($1::int[])",
            doc_ids,
        )
        # Same node naming as hierarchy.append_legal_hierarchy_results.
        doc_node_ids = [r["tvpl_key"] or f"doc_{r['id']}" for r in doc_rows]

        entities, relations = await _fetch_neo4j_kg_for_chunks(
            workspace_id, chunk_id_tokens, doc_node_ids
        )
        (
            entity_insert_data,
            relation_insert_data,
            chunk_entity_insert_data,
            chunk_relation_insert_data,
        ) = prepare_pg_dual_write_records(workspace_id, entities, relations)

        referenced_chunk_uuids = sorted(
            {cid for cid, _ in chunk_entity_insert_data}
            | {cid for cid, _ in chunk_relation_insert_data}
        )
        existing_chunk_uuids: set[uuid.UUID] = set()
        if referenced_chunk_uuids:
            exist_rows = await conn.fetch(
                "SELECT id FROM tbl_lightrag_document_chunk WHERE id = ANY($1::uuid[])",
                referenced_chunk_uuids,
            )
            existing_chunk_uuids = {r["id"] for r in exist_rows}
    finally:
        await conn.close()

    live_chunk_entities = {
        (cid, eid)
        for cid, eid in chunk_entity_insert_data
        if cid in existing_chunk_uuids
    }
    live_chunk_relations = {
        (cid, rid)
        for cid, rid in chunk_relation_insert_data
        if cid in existing_chunk_uuids
    }

    summary: dict[str, Any] = {
        "dry_run": bool(args.dry_run),
        "workspace_id": workspace_id,
        "doc_ids_file": str(args.doc_ids_file),
        "docs": len(doc_ids),
        "live_chunks_for_docs": len(raw_chunk_ids),
        "neo4j_entities": len(entities),
        "neo4j_relations": len(relations),
        "pg_entities": len(entity_insert_data),
        "pg_relations": len(relation_insert_data),
        "pg_chunk_entities_live": len(live_chunk_entities),
        "pg_chunk_relations_live": len(live_chunk_relations),
        "pg_chunk_entities_raw": len(chunk_entity_insert_data),
        "pg_chunk_relations_raw": len(chunk_relation_insert_data),
        "referenced_chunks_missing_in_pg": len(referenced_chunk_uuids)
        - len(existing_chunk_uuids),
    }

    if args.dry_run:
        log.log(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    from lightrag.kg.postgres_impl import ClientManager

    db = await ClientManager.get_client()
    try:
        written = await dual_write_kg_to_postgres(
            workspace_id,
            entities,
            relations,
            doc_id=f"pg-resync-{len(doc_ids)}",
            db=db,
        )
        summary["written"] = written
        log.log(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        await ClientManager.release_client(db)




# ---------------------------------------------------------------- neo4j-dedupe


def _entity_id_constraint_name(workspace_id: str) -> str:
    return f"uniq_entity_id_{_sanitize_workspace_for_milvus(workspace_id)}"


def choose_dedupe_keeper(
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Select the keeper node for a duplicate entity_id group.

    Priority:
      1. Most <SEP>-separated parts in source_id
      2. Highest relationship degree
      3. Lowest element_id (deterministic tie-breaker)
    """
    if not candidates:
        raise ValueError("choose_dedupe_keeper requires at least one candidate")

    def _sort_key(node: dict[str, Any]) -> tuple[int, int, str]:
        src = str(node.get("source_id") or "")
        parts = sum(1 for p in src.split(GRAPH_FIELD_SEP) if p.strip())
        degree = int(node.get("degree") or 0)
        eid = str(node.get("element_id") or "")
        return (-parts, -degree, eid)

    ordered = sorted(candidates, key=_sort_key)
    return ordered[0], ordered[1:]


async def ensure_entity_id_constraint(
    driver: Any,
    workspace_id: str,
    *,
    database: str = "neo4j",
    log: _StepLogger | None = None,
    wait_timeout_seconds: float = NEO4J_CONSTRAINT_WAIT_SECONDS,
    poll_interval_seconds: float = 0.5,
) -> dict[str, Any]:
    """Drop any plain RANGE index on (<ws>, entity_id) and ensure a UNIQUENESS constraint."""
    label = _escape_neo4j_label(workspace_id)
    constraint_name = _entity_id_constraint_name(workspace_id)
    dropped_indexes: list[str] = []

    async with driver.session(database=database) as session:
        idx_res = await session.run(
            "SHOW INDEXES YIELD name, type, labelsOrTypes, properties, owningConstraint "
            "RETURN name, type, labelsOrTypes, properties, owningConstraint"
        )
        idx_rows = [dict(r) async for r in idx_res]

        plain_range_names = [
            str(r["name"])
            for r in idx_rows
            if str(r.get("type") or "").upper() == "RANGE"
            and list(r.get("labelsOrTypes") or []) == [workspace_id]
            and list(r.get("properties") or []) == ["entity_id"]
            and r.get("owningConstraint") is None
        ]

        # Drop non-constraint-owned RANGE index(es) and create UNIQUENESS constraint back-to-back
        for idx_name in plain_range_names:
            escaped_idx = idx_name.replace("`", "``")
            await (await session.run(f"DROP INDEX `{escaped_idx}` IF EXISTS")).consume()
            dropped_indexes.append(idx_name)
            if log is not None:
                log.log(f"dropped plain RANGE index {idx_name} on label {workspace_id}")

        await (
            await session.run(
                f"CREATE CONSTRAINT `{constraint_name}` IF NOT EXISTS "
                f"FOR (n:`{label}`) REQUIRE n.entity_id IS UNIQUE"
            )
        ).consume()
        if log is not None:
            log.log(f"ensured UNIQUENESS constraint {constraint_name} on label {workspace_id}")

        # Wait until the constraint's backing index is ONLINE
        deadline = time.monotonic() + max(1.0, float(wait_timeout_seconds))
        backing_state = "UNKNOWN"
        backing_index_name = constraint_name
        while True:
            check_res = await session.run(
                "SHOW INDEXES YIELD name, type, state, labelsOrTypes, properties, owningConstraint "
                "RETURN name, type, state, labelsOrTypes, properties, owningConstraint"
            )
            check_rows = [dict(r) async for r in check_res]
            matched = [
                r
                for r in check_rows
                if list(r.get("labelsOrTypes") or []) == [workspace_id]
                and list(r.get("properties") or []) == ["entity_id"]
                and r.get("owningConstraint") is not None
            ]
            if matched:
                backing_index_name = str(matched[0]["name"])
                backing_state = str(matched[0].get("state") or "UNKNOWN")
                if backing_state.upper() == "ONLINE":
                    break
                if backing_state.upper() == "FAILED":
                    raise RuntimeError(
                        f"Constraint backing index {backing_index_name} entered FAILED state"
                    )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for constraint {constraint_name} backing index to become ONLINE "
                    f"(last state={backing_state})"
                )
            await asyncio.sleep(poll_interval_seconds)

    return {
        "workspace_id": workspace_id,
        "constraint_name": constraint_name,
        "backing_index": backing_index_name,
        "state": backing_state,
        "dropped_plain_indexes": dropped_indexes,
    }


async def _neo4j_workspace_dedupe_stats(
    driver: Any, database: str, workspace_id: str
) -> dict[str, int]:
    label = _escape_neo4j_label(workspace_id)
    async with driver.session(database=database, default_access_mode="READ") as session:
        n_rec = await (
            await session.run(f"MATCH (n:`{label}`) RETURN count(n) AS cnt")
        ).single()
        r_rec = await (
            await session.run(f"MATCH (n:`{label}`)-[r]->() RETURN count(r) AS cnt")
        ).single()
        d_rec = await (
            await session.run(
                f"MATCH (n:`{label}`) "
                "WITH n.entity_id AS id, count(*) AS c "
                "WHERE c > 1 "
                "RETURN count(*) AS groups, coalesce(sum(c - 1), 0) AS extra"
            )
        ).single()
        distinct_rec = await (
            await session.run(
                f"MATCH (n:`{label}`) RETURN count(DISTINCT n.entity_id) AS cnt"
            )
        ).single()
    return {
        "nodes": int(n_rec["cnt"]) if n_rec else 0,
        "distinct_entity_ids": int(distinct_rec["cnt"]) if distinct_rec else 0,
        "relationships": int(r_rec["cnt"]) if r_rec else 0,
        "duplicate_groups": int(d_rec["groups"]) if d_rec else 0,
        "extra_nodes": int(d_rec["extra"]) if d_rec else 0,
    }


async def cmd_neo4j_dedupe(args: argparse.Namespace) -> None:
    workspace_id = _validate_workspace_uuid(args.workspace)
    label = _escape_neo4j_label(workspace_id)
    log = _StepLogger(None)

    driver, db_name = await _open_neo4j()
    try:
        before = await _neo4j_workspace_dedupe_stats(driver, db_name, workspace_id)
        log.log(
            f"neo4j-dedupe before workspace={workspace_id} db={db_name} "
            f"stats={json.dumps(before, ensure_ascii=False)}"
        )

        if args.dry_run:
            log.log(
                json.dumps(
                    {
                        "dry_run": True,
                        "workspace_id": workspace_id,
                        "database": db_name,
                        "before": before,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return

        total_merged_groups = 0
        total_merged_extra_nodes = 0
        total_self_loops_deleted = 0

        while True:
            async with driver.session(
                database=db_name, default_access_mode="READ"
            ) as read_session:
                page_res = await read_session.run(
                    f"""
                    MATCH (n:`{label}`)
                    WITH n.entity_id AS id, collect(n) AS ns
                    WHERE size(ns) > 1
                    RETURN id, [x IN ns | {{
                        element_id: elementId(x),
                        source_id: coalesce(x.source_id, ''),
                        degree: COUNT {{ (x)--() }}
                    }}] AS nodes
                    LIMIT $limit
                    """,
                    limit=NEO4J_DEDUPE_PAGE_SIZE,
                )
                groups = [dict(r) async for r in page_res]

            if not groups:
                break

            merge_specs: list[dict[str, Any]] = []
            for grp in groups:
                keeper, others = choose_dedupe_keeper(grp["nodes"])
                merge_specs.append(
                    {
                        "entity_id": grp["id"],
                        "keeper_eid": keeper["element_id"],
                        "other_eids": [o["element_id"] for o in others],
                    }
                )

            async with driver.session(database=db_name) as write_session:
                for off in range(0, len(merge_specs), NEO4J_DEDUPE_TX_GROUPS):
                    chunk = merge_specs[off : off + NEO4J_DEDUPE_TX_GROUPS]

                    async def _merge_tx(tx: Any, batch: list[dict[str, Any]]) -> tuple[int, int]:
                        res1 = await tx.run(
                            """
                            UNWIND $merges AS m
                            MATCH (k) WHERE elementId(k) = m.keeper_eid
                            MATCH (o) WHERE elementId(o) IN m.other_eids
                            WITH k, collect(o) AS others
                            WHERE size(others) > 0
                            CALL apoc.refactor.mergeNodes([k] + others, {properties: 'discard', mergeRels: true})
                            YIELD node
                            RETURN elementId(node) AS merged_eid
                            """,
                            merges=batch,
                        )
                        merged_eids = [r["merged_eid"] async for r in res1]
                        if not merged_eids:
                            return 0, 0
                        res2 = await tx.run(
                            """
                            UNWIND $eids AS eid
                            MATCH (n)-[r]->(n)
                            WHERE elementId(n) = eid
                            DELETE r
                            RETURN count(r) AS deleted_self_loops
                            """,
                            eids=merged_eids,
                        )
                        rec2 = await res2.single()
                        deleted_loops = int(rec2["deleted_self_loops"]) if rec2 else 0
                        return len(merged_eids), deleted_loops

                    merged_cnt, loops_cnt = await write_session.execute_write(
                        _merge_tx, chunk
                    )
                    total_merged_groups += merged_cnt
                    total_merged_extra_nodes += sum(
                        len(item["other_eids"]) for item in chunk
                    )
                    total_self_loops_deleted += loops_cnt

            log.log(
                f"neo4j-dedupe progress workspace={workspace_id} "
                f"merged_groups={total_merged_groups} merged_extra_nodes={total_merged_extra_nodes} "
                f"self_loops_deleted={total_self_loops_deleted}"
            )

        after = await _neo4j_workspace_dedupe_stats(driver, db_name, workspace_id)
        constraint_info: dict[str, Any] | None = None
        if args.create_constraint:
            if after["duplicate_groups"] > 0:
                raise SystemExit(
                    f"REFUSING CREATE CONSTRAINT: {after['duplicate_groups']} duplicate groups "
                    f"still remain in workspace {workspace_id}"
                )
            constraint_info = await ensure_entity_id_constraint(
                driver, workspace_id, database=db_name, log=log
            )

        summary = {
            "dry_run": False,
            "workspace_id": workspace_id,
            "database": db_name,
            "before": before,
            "after": after,
            "merged_groups": total_merged_groups,
            "merged_extra_nodes": total_merged_extra_nodes,
            "self_loops_deleted": total_self_loops_deleted,
            "constraint": constraint_info,
        }
        log.log(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        await driver.close()




# ---------------------------------------------------------------- plan-all


def _parse_uuid_list(values: list[str] | None) -> set[str]:
    result: set[str] = set()
    for raw in values or []:
        for part in raw.split(","):
            part = part.strip()
            if part:
                result.add(_validate_workspace_uuid(part))
    return result


async def _fetch_all_legal_workspaces(
    conn: asyncpg.Connection,
) -> list[dict[str, str]]:
    """Return all active legal workspaces (matching KMS tbl_workspace.is_legal_document_workspace)."""
    rows = await conn.fetch(
        """
        SELECT w.id::text AS workspace_id, COALESCE(w.name, '') AS name
        FROM tbl_workspace w
        WHERE w.is_legal_document_workspace = true
          AND w.deleted_at IS NULL
        ORDER BY w.id ASC
        """
    )
    return [
        {"workspace_id": str(r["workspace_id"]), "name": str(r["name"] or "")}
        for r in rows
    ]


async def _fetch_workspace_live_doc_ids_and_chunk_count(
    conn: asyncpg.Connection, workspace_id: str
) -> tuple[list[int], int]:
    ws_uuid = uuid.UUID(workspace_id)
    doc_rows = await conn.fetch(
        """
        SELECT d.id
        FROM tbl_legal_document d
        WHERE d.workspace_id = $1
          AND COALESCE(d.language, '') <> 'EN'
          AND COALESCE(d.process_status, '') <> 'DUPLICATED'
          AND EXISTS (
              SELECT 1 FROM tbl_lightrag_document_chunk c WHERE c.legal_document_id = d.id
          )
        ORDER BY d.id ASC
        """,
        ws_uuid,
    )
    doc_ids = [int(r["id"]) for r in doc_rows]
    if not doc_ids:
        return [], 0
    total_chunks = int(
        await conn.fetchval(
            """
            SELECT count(*)::bigint
            FROM tbl_lightrag_document_chunk c
            JOIN tbl_legal_document d ON d.id = c.legal_document_id
            WHERE d.workspace_id = $1
              AND COALESCE(d.language, '') <> 'EN'
              AND COALESCE(d.process_status, '') <> 'DUPLICATED'
            """,
            ws_uuid,
        )
        or 0
    )
    return doc_ids, total_chunks


async def _fetch_docs_by_ids(
    conn: asyncpg.Connection, doc_ids: list[int]
) -> list[dict[str, Any]]:
    if not doc_ids:
        return []
    rows = await conn.fetch(
        """
        SELECT d.id,
               d.workspace_id::text AS workspace_id,
               d.title,
               d.document_code,
               d.document_type,
               d.status,
               d.effective_date,
               d.status_date,
               d.issuance_date,
               d.lien_quan_hieu_luc_tung_phan,
               d.lien_quan_dan_chieu
        FROM tbl_legal_document d
        WHERE d.id = ANY($1::int[])
        ORDER BY d.id ASC
        """,
        doc_ids,
    )
    return [dict(r) for r in rows]


async def _classify_doc_ids_paged(
    conn: asyncpg.Connection,
    doc_ids: list[int],
    *,
    page_size: int = PLAN_ALL_DOC_PAGE_SIZE,
) -> dict[str, int]:
    totals = {
        "chunks": 0,
        "llm_chunks": 0,
        "rule_chunks": 0,
        "vector_only_chunks": 0,
    }
    for off in range(0, len(doc_ids), max(1, page_size)):
        page_ids = doc_ids[off : off + max(1, page_size)]
        docs = await _fetch_docs_by_ids(conn, page_ids)
        chunks_by_doc_id = await _fetch_docs_live_chunks_batch(conn, page_ids)
        doc_chunks_list = _build_batch_doc_chunks(docs, chunks_by_doc_id)
        _, _, counts = _classify_doc_chunks(doc_chunks_list)
        for k in totals:
            totals[k] += counts[k]
    return totals


def _select_deterministic_sample_doc_ids(
    doc_ids: list[int], total_chunks: int, min_chunks: int = PLAN_ALL_SAMPLE_MIN_CHUNKS
) -> tuple[list[int], int]:
    """Select every k-th doc id deterministically so expected chunks >= min_chunks."""
    n_docs = len(doc_ids)
    if n_docs == 0 or total_chunks <= min_chunks:
        return list(doc_ids), 1
    avg_chunks_per_doc = max(1.0, total_chunks / n_docs)
    target_docs = max(1, math.ceil(min_chunks / avg_chunks_per_doc))
    step_k = max(1, n_docs // target_docs)
    sampled = doc_ids[::step_k]
    return sampled, step_k


def _format_plan_all_table(entries: list[dict[str, Any]], totals: dict[str, int]) -> str:
    header = (
        f"{'workspace_id':36s}  {'name':26s}  {'docs':>7s}  {'chunks':>9s}  "
        f"{'llm':>8s}  {'rule':>8s}  {'vec_only':>9s}  {'pg_ent':>8s}  {'pg_rel':>9s}  {'mode':7s}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for e in entries:
        name = str(e.get("name") or "")
        if len(name) > 26:
            name = name[:25] + "…"
        lines.append(
            f"{e['workspace_id']:36s}  {name:26s}  "
            f"{int(e['docs']):7,d}  {int(e['chunks']):9,d}  "
            f"{int(e['llm_chunks']):8,d}  {int(e['rule_chunks']):8,d}  "
            f"{int(e['vector_only_chunks']):9,d}  {int(e['pg_entities']):8,d}  "
            f"{int(e['pg_relations']):9,d}  {str(e.get('classification_mode', 'exact')):7s}"
        )
    lines.append(sep)
    lines.append(
        f"{'TOTAL':36s}  {f'({len(entries)} workspaces)':26s}  "
        f"{int(totals['docs']):7,d}  {int(totals['chunks']):9,d}  "
        f"{int(totals['llm_chunks']):8,d}  {int(totals['rule_chunks']):8,d}  "
        f"{int(totals['vector_only_chunks']):9,d}  {int(totals['pg_entities']):8,d}  "
        f"{int(totals['pg_relations']):9,d}  {'':7s}"
    )
    return "\n".join(lines)


async def cmd_plan_all(args: argparse.Namespace) -> None:
    os.environ.setdefault("LEGAL_KG_INCLUDE_INACTIVE_STATUS", "true")
    tag = args.tag or f"plan-{datetime.now(timezone.utc).strftime('%Y%m%d')}"
    exclude_ids = _parse_uuid_list(args.exclude)
    out_path = Path(args.state_dir) / "kg-rebuild" / tag / "plan-all.json"
    log = _StepLogger(None)
    started = time.perf_counter()

    conn = await _connect_pg_readonly(timeout="300s")
    try:
        all_ws = await _fetch_all_legal_workspaces(conn)
        target_ws = [w for w in all_ws if w["workspace_id"] not in exclude_ids]

        # Pass 1: exact doc IDs, chunk counts, and PG KG sizes per workspace
        ws_meta: list[dict[str, Any]] = []
        grand_total_chunks = 0
        for w in target_ws:
            ws_id = w["workspace_id"]
            doc_ids, chunk_cnt = await _fetch_workspace_live_doc_ids_and_chunk_count(
                conn, ws_id
            )
            ws_uuid = uuid.UUID(ws_id)
            pg_ent = int(
                await conn.fetchval(
                    "SELECT count(*) FROM tbl_lightrag_entity WHERE workspace_id = $1",
                    ws_uuid,
                )
                or 0
            )
            pg_rel = int(
                await conn.fetchval(
                    "SELECT count(*) FROM tbl_lightrag_relation WHERE workspace_id = $1",
                    ws_uuid,
                )
                or 0
            )
            grand_total_chunks += chunk_cnt
            ws_meta.append(
                {
                    "workspace_id": ws_id,
                    "name": w["name"],
                    "doc_ids": doc_ids,
                    "docs": len(doc_ids),
                    "chunks": chunk_cnt,
                    "pg_entities": pg_ent,
                    "pg_relations": pg_rel,
                }
            )

        # Pass 2: classify smallest-first so we measure throughput early;
        # switch to deterministic sampling if projected full classification > 60 min.
        ws_meta_by_size = sorted(ws_meta, key=lambda item: item["chunks"])
        classified_chunks_so_far = 0
        classify_elapsed_so_far = 0.0
        use_sampling = False
        projected_full_seconds: float | None = None

        entries: list[dict[str, Any]] = []
        for item in ws_meta_by_size:
            ws_id = item["workspace_id"]
            doc_ids = item["doc_ids"]
            total_chunks = int(item["chunks"])

            if not doc_ids or total_chunks == 0:
                entries.append(
                    {
                        "workspace_id": ws_id,
                        "name": item["name"],
                        "docs": 0,
                        "chunks": 0,
                        "llm_chunks": 0,
                        "rule_chunks": 0,
                        "vector_only_chunks": 0,
                        "pg_entities": item["pg_entities"],
                        "pg_relations": item["pg_relations"],
                        "classification_mode": "exact",
                        "sampled_docs": 0,
                        "sampled_chunks": 0,
                        "sample_step_k": 1,
                    }
                )
                continue

            if (
                not use_sampling
                and classified_chunks_so_far >= 5000
                and classify_elapsed_so_far > 0
            ):
                rate = classified_chunks_so_far / classify_elapsed_so_far
                projected_full_seconds = grand_total_chunks / max(rate, 1e-6)
                if projected_full_seconds > PLAN_ALL_MAX_PROJECTED_SECONDS:
                    use_sampling = True
                    log.log(
                        f"plan-all switching to deterministic sampling: "
                        f"rate={rate:.1f} chunks/s projected_full={projected_full_seconds:.0f}s "
                        f"> {PLAN_ALL_MAX_PROJECTED_SECONDS:.0f}s"
                    )

            t0 = time.perf_counter()
            if use_sampling and total_chunks > PLAN_ALL_SAMPLE_MIN_CHUNKS:
                sampled_doc_ids, step_k = _select_deterministic_sample_doc_ids(
                    doc_ids, total_chunks, PLAN_ALL_SAMPLE_MIN_CHUNKS
                )
                sample_counts = await _classify_doc_ids_paged(conn, sampled_doc_ids)
                dt = time.perf_counter() - t0
                s_chunks = max(1, sample_counts["chunks"])
                scale = total_chunks / s_chunks
                llm_est = int(round(sample_counts["llm_chunks"] * scale))
                rule_est = int(round(sample_counts["rule_chunks"] * scale))
                vec_est = max(0, total_chunks - llm_est - rule_est)
                mode_label = "sampled"
                sampled_docs_cnt = len(sampled_doc_ids)
                sampled_chunks_cnt = sample_counts["chunks"]
            else:
                exact_counts = await _classify_doc_ids_paged(conn, doc_ids)
                dt = time.perf_counter() - t0
                classified_chunks_so_far += exact_counts["chunks"]
                classify_elapsed_so_far += dt
                llm_est = exact_counts["llm_chunks"]
                rule_est = exact_counts["rule_chunks"]
                vec_est = exact_counts["vector_only_chunks"]
                total_chunks = exact_counts["chunks"]
                mode_label = "exact"
                sampled_docs_cnt = len(doc_ids)
                sampled_chunks_cnt = exact_counts["chunks"]
                step_k = 1

            entries.append(
                {
                    "workspace_id": ws_id,
                    "name": item["name"],
                    "docs": len(doc_ids),
                    "chunks": total_chunks,
                    "llm_chunks": llm_est,
                    "rule_chunks": rule_est,
                    "vector_only_chunks": vec_est,
                    "pg_entities": item["pg_entities"],
                    "pg_relations": item["pg_relations"],
                    "classification_mode": mode_label,
                    "sampled_docs": sampled_docs_cnt,
                    "sampled_chunks": sampled_chunks_cnt,
                    "sample_step_k": step_k,
                }
            )
    finally:
        await conn.close()

    entries.sort(
        key=lambda e: (-int(e["llm_chunks"]), -int(e["chunks"]), e["workspace_id"])
    )
    totals = {
        "docs": sum(int(e["docs"]) for e in entries),
        "chunks": sum(int(e["chunks"]) for e in entries),
        "llm_chunks": sum(int(e["llm_chunks"]) for e in entries),
        "rule_chunks": sum(int(e["rule_chunks"]) for e in entries),
        "vector_only_chunks": sum(int(e["vector_only_chunks"]) for e in entries),
        "pg_entities": sum(int(e["pg_entities"]) for e in entries),
        "pg_relations": sum(int(e["pg_relations"]) for e in entries),
    }
    runtime_s = time.perf_counter() - started
    modes_used = sorted({e["classification_mode"] for e in entries})
    strategy = "sampled_after_projection" if "sampled" in modes_used else "exact"

    payload = {
        "generated_at": _utc_now_iso(),
        "tag": tag,
        "excluded": sorted(exclude_ids),
        "classification_strategy": strategy,
        "projected_full_seconds": (
            round(projected_full_seconds, 1)
            if projected_full_seconds is not None
            else None
        ),
        "runtime_seconds": round(runtime_s, 2),
        "workspace_count": len(entries),
        "totals": totals,
        "workspaces": entries,
    }
    _write_json_atomic(out_path, payload)

    print(_format_plan_all_table(entries, totals), flush=True)
    log.log(
        f"plan-all wrote {out_path} workspaces={len(entries)} strategy={strategy} "
        f"runtime_s={runtime_s:.2f}"
    )


# ---------------------------------------------------------------- rollout


def is_workspace_bulk_complete(ws_state_dir: Path) -> bool:
    progress_path = ws_state_dir / "bulk-progress.json"
    if not progress_path.exists():
        return False
    try:
        data = json.loads(progress_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if "total_docs" not in data or "next_doc_offset" not in data:
        return False
    return int(data["next_doc_offset"]) >= int(data["total_docs"])


def determine_workspace_rollout_steps(ws_state_dir: Path) -> list[str]:
    if is_workspace_bulk_complete(ws_state_dir):
        return []
    if (ws_state_dir / "backup.json").exists():
        if (ws_state_dir / "bulk-progress.json").exists():
            return ["bulk-build"]
        # Interrupted during wipe or before the first batch finished: never redo the backup
        # (it would overwrite the original KG backup with a partially wiped one).
        return ["wipe", "bulk-build"]
    return ["backup", "wipe", "bulk-build"]


def build_rollout_schedule(
    plan_workspaces: list[dict[str, Any]],
    *,
    state_dir_base: str | Path,
    tag: str,
    exclude: set[str] | None = None,
    only: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build LPT-ordered rollout schedule and skipped-workspace list."""
    excluded_all = set(ROLLOUT_ALWAYS_EXCLUDE) | set(exclude or set())
    only_set = set(only or set())

    runnable: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for entry in plan_workspaces:
        ws_id = _validate_workspace_uuid(str(entry["workspace_id"]))
        if ws_id in excluded_all:
            skipped.append(
                {
                    "workspace_id": ws_id,
                    "name": entry.get("name", ""),
                    "llm_chunks": int(entry.get("llm_chunks", 0)),
                    "reason": (
                        "always_excluded"
                        if ws_id in ROLLOUT_ALWAYS_EXCLUDE
                        else "excluded"
                    ),
                }
            )
            continue
        if only_set and ws_id not in only_set:
            continue

        ws_sdir = _state_dir(str(state_dir_base), tag, ws_id)
        steps = determine_workspace_rollout_steps(ws_sdir)
        if not steps:
            skipped.append(
                {
                    "workspace_id": ws_id,
                    "name": entry.get("name", ""),
                    "llm_chunks": int(entry.get("llm_chunks", 0)),
                    "reason": "already_complete",
                }
            )
            continue

        runnable.append(
            {
                "workspace_id": ws_id,
                "name": entry.get("name", ""),
                "docs": int(entry.get("docs", 0)),
                "chunks": int(entry.get("chunks", 0)),
                "llm_chunks": int(entry.get("llm_chunks", 0)),
                "steps": steps,
            }
        )

    # Longest Processing Time first (by planned LLM chunks, then chunks, then workspace_id)
    runnable.sort(
        key=lambda e: (-int(e["llm_chunks"]), -int(e["chunks"]), e["workspace_id"])
    )
    return runnable, skipped


async def _run_rollout_subprocess(
    cmd: list[str], log_path: Path
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log_fh:
        header = f"\n[{_utc_now_iso()}] EXEC: {' '.join(cmd)}\n".encode("utf-8")
        log_fh.write(header)
        log_fh.flush()
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=log_fh,
            stderr=asyncio.subprocess.STDOUT,
        )
        return int(await proc.wait())


async def run_rollout(
    *,
    tag: str,
    state_dir_base: str | Path,
    plan_workspaces: list[dict[str, Any]],
    parallel: int = 3,
    docs_per_batch: int = 1000,
    llm_concurrency: int = 32,
    exclude: set[str] | None = None,
    only: set[str] | None = None,
    step_runner: Any = None,
    log: _StepLogger | None = None,
) -> dict[str, Any]:
    """Run parallel backup -> wipe -> bulk-build across planned workspaces (LPT)."""
    runnable, skipped = build_rollout_schedule(
        plan_workspaces,
        state_dir_base=state_dir_base,
        tag=tag,
        exclude=exclude,
        only=only,
    )
    rollout_dir = Path(state_dir_base) / "kg-rebuild" / tag
    status_path = rollout_dir / "rollout-status.json"
    logger_inst = log or _StepLogger(rollout_dir / "rollout.log")
    script_file = str(Path(__file__).resolve())

    status_lock = asyncio.Lock()
    status_by_ws: dict[str, dict[str, Any]] = {}
    for sk in skipped:
        if sk["reason"] == "already_complete":
            status_by_ws[sk["workspace_id"]] = {
                "workspace_id": sk["workspace_id"],
                "name": sk.get("name", ""),
                "llm_chunks": sk["llm_chunks"],
                "state": "done",
                "steps": [],
                "started_at": None,
                "ended_at": None,
                "exit_code": 0,
                "skipped_reason": "already_complete",
            }
    for entry in runnable:
        ws_id = entry["workspace_id"]
        status_by_ws[ws_id] = {
            "workspace_id": ws_id,
            "name": entry["name"],
            "docs": entry["docs"],
            "chunks": entry["chunks"],
            "llm_chunks": entry["llm_chunks"],
            "state": "pending",
            "steps": list(entry["steps"]),
            "current_step": None,
            "started_at": None,
            "ended_at": None,
            "exit_code": None,
            "log_file": str(rollout_dir / f"{ws_id}.log"),
        }

    async def _flush_status() -> None:
        async with status_lock:
            _write_json_atomic(
                status_path,
                {
                    "tag": tag,
                    "parallel": max(1, int(parallel)),
                    "docs_per_batch": int(docs_per_batch),
                    "llm_concurrency": int(llm_concurrency),
                    "updated_at": _utc_now_iso(),
                    "workspaces": status_by_ws,
                },
            )

    await _flush_status()
    sem = asyncio.Semaphore(max(1, int(parallel)))

    def _build_step_cmd(ws_id: str, step: str) -> list[str]:
        base = [
            sys.executable,
            script_file,
            "--state-dir",
            str(state_dir_base),
            step,
            "--workspace",
            ws_id,
            "--tag",
            tag,
        ]
        if step == "bulk-build":
            base.extend(
                [
                    "--docs-per-batch",
                    str(int(docs_per_batch)),
                    "--llm-concurrency",
                    str(int(llm_concurrency)),
                ]
            )
        return base

    async def _run_one_workspace(entry: dict[str, Any]) -> None:
        ws_id = entry["workspace_id"]
        ws_log_path = rollout_dir / f"{ws_id}.log"
        async with sem:
            status_by_ws[ws_id]["state"] = "running"
            status_by_ws[ws_id]["started_at"] = _utc_now_iso()
            await _flush_status()
            logger_inst.log(
                f"ROLLOUT-START {ws_id} steps={entry['steps']} "
                f"llm_chunks={entry['llm_chunks']} docs={entry['docs']}"
            )

            exit_code = 0
            failed_step: str | None = None
            error_msg: str | None = None

            for step in entry["steps"]:
                status_by_ws[ws_id]["current_step"] = step
                await _flush_status()
                cmd = _build_step_cmd(ws_id, step)
                try:
                    if step_runner is not None:
                        rc = int(await step_runner(ws_id, step, cmd, ws_log_path))
                    else:
                        rc = await _run_rollout_subprocess(cmd, ws_log_path)
                except Exception as exc:
                    rc = 1
                    error_msg = str(exc)
                exit_code = rc
                if rc != 0:
                    failed_step = step
                    break

            status_by_ws[ws_id]["current_step"] = None
            status_by_ws[ws_id]["ended_at"] = _utc_now_iso()
            status_by_ws[ws_id]["exit_code"] = exit_code
            if exit_code == 0:
                status_by_ws[ws_id]["state"] = "done"
                await _flush_status()
                logger_inst.log(f"ROLLOUT-DONE {ws_id}")
            else:
                status_by_ws[ws_id]["state"] = "failed"
                status_by_ws[ws_id]["failed_step"] = failed_step
                if error_msg:
                    status_by_ws[ws_id]["error"] = error_msg
                await _flush_status()
                logger_inst.log(
                    f"ROLLOUT-FAILED {ws_id} step={failed_step} exit_code={exit_code}"
                )

    tasks = [asyncio.create_task(_run_one_workspace(e)) for e in runnable]
    if tasks:
        await asyncio.gather(*tasks)

    return {
        "tag": tag,
        "status_path": str(status_path),
        "scheduled": [e["workspace_id"] for e in runnable],
        "skipped": skipped,
        "workspaces": status_by_ws,
    }


async def cmd_rollout(args: argparse.Namespace) -> None:
    plan_data = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    plan_workspaces = list(plan_data.get("workspaces") or [])
    exclude_ids = _parse_uuid_list(args.exclude)
    only_ids = _parse_uuid_list(args.only)

    if args.dry_run:
        runnable, skipped = build_rollout_schedule(
            plan_workspaces,
            state_dir_base=args.state_dir,
            tag=args.tag,
            exclude=exclude_ids,
            only=only_ids,
        )
        print(
            f"Rollout dry-run schedule tag={args.tag} parallel={args.parallel} "
            f"docs_per_batch={args.docs_per_batch} llm_concurrency={args.llm_concurrency} "
            f"runnable={len(runnable)} skipped={len(skipped)}",
            flush=True,
        )
        header = (
            f"{'#':>3s}  {'workspace_id':36s}  {'name':26s}  "
            f"{'llm_chunks':>10s}  {'docs':>7s}  {'chunks':>9s}  {'steps'}"
        )
        print(header, flush=True)
        print("-" * len(header), flush=True)
        for rank, e in enumerate(runnable, 1):
            name = str(e.get("name") or "")
            if len(name) > 26:
                name = name[:25] + "…"
            print(
                f"{rank:3d}  {e['workspace_id']:36s}  {name:26s}  "
                f"{int(e['llm_chunks']):10,d}  {int(e['docs']):7,d}  "
                f"{int(e['chunks']):9,d}  {' -> '.join(e['steps'])}",
                flush=True,
            )
        if skipped:
            print("\nSkipped / Excluded:", flush=True)
            for sk in skipped:
                print(
                    f"  {sk['workspace_id']} ({sk.get('name', '')}) reason={sk['reason']} "
                    f"llm_chunks={sk['llm_chunks']:,d}",
                    flush=True,
                )
        return

    summary = await run_rollout(
        tag=args.tag,
        state_dir_base=args.state_dir,
        plan_workspaces=plan_workspaces,
        parallel=args.parallel,
        docs_per_batch=args.docs_per_batch,
        llm_concurrency=args.llm_concurrency,
        exclude=exclude_ids,
        only=only_ids,
    )
    done_cnt = sum(
        1 for w in summary["workspaces"].values() if w.get("state") == "done"
    )
    failed_cnt = sum(
        1 for w in summary["workspaces"].values() if w.get("state") == "failed"
    )
    print(
        f"ROLLOUT COMPLETE tag={args.tag} done={done_cnt} failed={failed_cnt} "
        f"status={summary['status_path']}",
        flush=True,
    )


# ---------------------------------------------------------------- cleanup-generic


async def _cleanup_generic_milvus(
    workspace_id: str,
    entity_names: list[str],
    log: _StepLogger,
) -> dict[str, int]:
    """Delete by primary key in bounded batches.

    A delete by expression on src_id/tgt_id can match hundreds of thousands of rows at
    once and produce a WAL message above the Kafka max.message.bytes limit.
    """
    deleted_totals = {"legal_relationships": 0, "legal_entities": 0}
    if not entity_names:
        return deleted_totals

    sanitized = _sanitize_workspace_for_milvus(workspace_id)
    client = _milvus()
    targets = (
        ("legal_relationships", "(src_id in [{names}] or tgt_id in [{names}])"),
        ("legal_entities", "entity_name in [{names}]"),
    )
    for coll, name_filter in targets:
        for off in range(0, len(entity_names), CLEANUP_MILVUS_NAME_BATCH):
            batch = entity_names[off : off + CLEANUP_MILVUS_NAME_BATCH]
            names_expr = ", ".join(json.dumps(x, ensure_ascii=False) for x in batch)
            expr = f'workspace_id == "{sanitized}" and ' + name_filter.format(names=names_expr)
            while True:
                rows = await asyncio.to_thread(
                    client.query,
                    collection_name=coll,
                    filter=expr,
                    output_fields=["id"],
                    limit=WIPE_BATCH_SIZE,
                )
                if not rows:
                    break
                ids = [str(r["id"]) for r in rows]
                id_expr = ", ".join(json.dumps(x) for x in ids)
                await asyncio.to_thread(
                    client.delete,
                    collection_name=coll,
                    filter=f'workspace_id == "{sanitized}" and id in [{id_expr}]',
                )
                deleted_totals[coll] += len(ids)
                log.log(
                    f"cleanup-generic milvus {coll} ws={sanitized}: "
                    f"deleted_batch={len(ids)} total={deleted_totals[coll]}"
                )
                await asyncio.sleep(MILVUS_DELETE_SLEEP_SECONDS)
    return deleted_totals


async def _cleanup_generic_neo4j(
    workspace_id: str,
    entity_names: list[str],
    log: _StepLogger,
) -> dict[str, int]:
    deleted = {"relationships": 0, "nodes": 0}
    if not entity_names:
        return deleted

    label = _escape_neo4j_label(workspace_id)
    driver, db_name = await _open_neo4j()
    try:
        async with driver.session(database=db_name) as session:
            for off in range(0, len(entity_names), WIPE_BATCH_SIZE):
                batch_names = entity_names[off : off + WIPE_BATCH_SIZE]
                while True:
                    rec = await (
                        await session.run(
                            f"MATCH (n:`{label}`) WHERE n.entity_id IN $names "
                            "MATCH (n)-[r]-() WITH DISTINCT r LIMIT $limit "
                            "DELETE r RETURN count(r) AS cnt",
                            names=batch_names,
                            limit=NEO4J_REL_BATCH_SIZE,
                        )
                    ).single()
                    rel_cnt = int(rec["cnt"]) if rec else 0
                    deleted["relationships"] += rel_cnt
                    if rel_cnt == 0:
                        break
                    log.log(
                        f"cleanup-generic neo4j db={db_name} label={label}: "
                        f"deleted_rel_batch={rel_cnt} rel_total={deleted['relationships']}"
                    )

                node_rec = await (
                    await session.run(
                        f"MATCH (n:`{label}`) WHERE n.entity_id IN $names "
                        "DETACH DELETE n RETURN count(n) AS cnt",
                        names=batch_names,
                    )
                ).single()
                node_cnt = int(node_rec["cnt"]) if node_rec else 0
                deleted["nodes"] += node_cnt
                log.log(
                    f"cleanup-generic neo4j db={db_name} label={label}: "
                    f"names_batch={len(batch_names)} deleted_nodes={node_cnt} "
                    f"node_total={deleted['nodes']}"
                )
    finally:
        await driver.close()
    return deleted


async def _cleanup_generic_pg(
    conn: asyncpg.Connection,
    workspace_id: str,
    entity_ids: list[uuid.UUID],
    log: _StepLogger,
) -> dict[str, int]:
    ws_uuid = uuid.UUID(workspace_id)
    deleted = {
        "tbl_chunk_relation": 0,
        "tbl_lightrag_relation": 0,
        "tbl_chunk_entity": 0,
        "tbl_lightrag_entity": 0,
    }
    if not entity_ids:
        return deleted

    for off in range(0, len(entity_ids), WIPE_BATCH_SIZE):
        ent_batch = entity_ids[off : off + WIPE_BATCH_SIZE]
        while True:
            await _wait_for_low_lock_contention(conn, log)
            async with conn.transaction():
                await conn.execute("SET LOCAL statement_timeout = '120s'")
                rel_rows = await conn.fetch(
                    """
                    SELECT id
                    FROM tbl_lightrag_relation
                    WHERE workspace_id = $1
                      AND (
                          source_entity_id = ANY($2::uuid[])
                          OR target_entity_id = ANY($2::uuid[])
                      )
                    LIMIT $3
                    """,
                    ws_uuid,
                    ent_batch,
                    WIPE_BATCH_SIZE,
                )
                if not rel_rows:
                    break
                rel_ids = [r["id"] for r in rel_rows]
                res_cr = await conn.execute(
                    "DELETE FROM tbl_chunk_relation WHERE relation_id = ANY($1::uuid[])",
                    rel_ids,
                )
                res_r = await conn.execute(
                    "DELETE FROM tbl_lightrag_relation WHERE workspace_id = $1 AND id = ANY($2::uuid[])",
                    ws_uuid,
                    rel_ids,
                )
                cr_cnt = int(res_cr.split()[-1])
                r_cnt = int(res_r.split()[-1])
                deleted["tbl_chunk_relation"] += cr_cnt
                deleted["tbl_lightrag_relation"] += r_cnt
                log.log(
                    f"cleanup-generic pg relations ws={workspace_id} batch={len(rel_ids)} "
                    f"chunk_rel_del={cr_cnt} rel_del={r_cnt} totals={deleted}"
                )

    for off in range(0, len(entity_ids), WIPE_BATCH_SIZE):
        ent_batch = entity_ids[off : off + WIPE_BATCH_SIZE]
        await _wait_for_low_lock_contention(conn, log)
        async with conn.transaction():
            await conn.execute("SET LOCAL statement_timeout = '120s'")
            res_ce = await conn.execute(
                "DELETE FROM tbl_chunk_entity WHERE entity_id = ANY($1::uuid[])",
                ent_batch,
            )
            res_e = await conn.execute(
                "DELETE FROM tbl_lightrag_entity WHERE workspace_id = $1 AND id = ANY($2::uuid[])",
                ws_uuid,
                ent_batch,
            )
            ce_cnt = int(res_ce.split()[-1])
            e_cnt = int(res_e.split()[-1])
            deleted["tbl_chunk_entity"] += ce_cnt
            deleted["tbl_lightrag_entity"] += e_cnt
            log.log(
                f"cleanup-generic pg entities ws={workspace_id} batch={len(ent_batch)} "
                f"chunk_ent_del={ce_cnt} ent_del={e_cnt} totals={deleted}"
            )

    return deleted


async def _cleanup_generic_workspace(
    workspace_id: str,
    *,
    apply: bool,
    log: _StepLogger,
) -> dict[str, Any]:
    ws_uuid = uuid.UUID(workspace_id)
    ro_conn = await _connect_pg_readonly()
    try:
        rows = await ro_conn.fetch(
            """
            SELECT id, name
            FROM tbl_lightrag_entity
            WHERE workspace_id = $1
              AND (
                  name ILIKE 'Điều %'
                  OR name ILIKE 'Khoản %'
                  OR name ILIKE 'Điểm %'
                  OR name ILIKE 'Viện dẫn %'
                  OR name ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}$'
              )
            """,
            ws_uuid,
        )
        matched = [
            (r["id"], str(r["name"]))
            for r in rows
            if is_generic_legal_structure_name(r["name"])
        ]
        entity_ids = [eid for eid, _ in matched]
        entity_names = list(dict.fromkeys(name for _, name in matched))
        rel_count = 0
        for off in range(0, len(entity_ids), WIPE_BATCH_SIZE):
            ent_batch = entity_ids[off : off + WIPE_BATCH_SIZE]
            rel_count += int(
                await ro_conn.fetchval(
                    """
                    SELECT count(*)
                    FROM (
                        SELECT id FROM tbl_lightrag_relation
                        WHERE workspace_id = $1 AND source_entity_id = ANY($2::uuid[])
                        UNION
                        SELECT id FROM tbl_lightrag_relation
                        WHERE workspace_id = $1 AND target_entity_id = ANY($2::uuid[])
                    ) touching
                    """,
                    ws_uuid,
                    ent_batch,
                )
                or 0
            )
    finally:
        await ro_conn.close()

    sample_names = entity_names[:20]
    log.log(
        f"cleanup-generic workspace={workspace_id} apply={apply} "
        f"generic_entities={len(entity_ids)} touching_relations={rel_count} "
        f"sample_names={json.dumps(sample_names, ensure_ascii=False)}"
    )
    if not apply:
        return {
            "workspace_id": workspace_id,
            "apply": False,
            "generic_entities": len(entity_ids),
            "touching_relations": rel_count,
            "sample_names": sample_names,
        }

    if entity_ids:
        milvus_del = await _cleanup_generic_milvus(workspace_id, entity_names, log)
        neo4j_del = await _cleanup_generic_neo4j(workspace_id, entity_names, log)
        rw_conn = await _pg()
        try:
            pg_del = await _cleanup_generic_pg(rw_conn, workspace_id, entity_ids, log)
        finally:
            await rw_conn.close()
    else:
        milvus_del = {"legal_relationships": 0, "legal_entities": 0}
        neo4j_del = {"relationships": 0, "nodes": 0}
        pg_del = {
            "tbl_chunk_relation": 0,
            "tbl_lightrag_relation": 0,
            "tbl_chunk_entity": 0,
            "tbl_lightrag_entity": 0,
        }

    summary = {
        "workspace_id": workspace_id,
        "apply": True,
        "discovered_entities": len(entity_ids),
        "discovered_relations": rel_count,
        "deleted": {
            "milvus": milvus_del,
            "neo4j": neo4j_del,
            "pg": pg_del,
        },
    }
    log.log("cleanup-generic COMPLETE: " + json.dumps(summary, ensure_ascii=False))
    return summary


async def cmd_cleanup_generic(args: argparse.Namespace) -> None:
    log = _StepLogger(None)
    workspace_ids = list(
        dict.fromkeys(_validate_workspace_uuid(ws) for ws in args.workspace)
    )
    for workspace_id in workspace_ids:
        await _cleanup_generic_workspace(
            workspace_id,
            apply=bool(args.apply),
            log=log,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Read-only scope and KG size summary")
    p_plan.add_argument("--workspace", required=True)

    p_backup = sub.add_parser("backup", help="Read-only PG COPY backup of workspace KG")
    p_backup.add_argument("--workspace", required=True)
    p_backup.add_argument("--tag", required=True)

    p_wipe = sub.add_parser("wipe", help="Wipe one workspace KG (Milvus -> Neo4j -> PG)")
    p_wipe.add_argument("--workspace", required=True)
    p_wipe.add_argument("--tag", required=True)
    p_wipe.add_argument("--dry-run", action="store_true")

    p_enq = sub.add_parser("enqueue", help="Stage chunks to S3 and enqueue EE events")
    p_enq.add_argument("--workspace", required=True)
    p_enq.add_argument("--tag", required=True)
    p_enq.add_argument("--limit-docs", type=int, default=0)
    p_enq.add_argument("--max-inflight-docs", type=int, default=200)
    p_enq.add_argument("--dry-run", action="store_true")

    p_status = sub.add_parser("status", help="Show stage run counts and current KG size")
    p_status.add_argument("--workspace", required=True)
    p_status.add_argument("--tag", required=True)

    p_bulk = sub.add_parser(
        "bulk-build",
        help="Offline per-workspace bulk extract -> merge -> Milvus upsert builder",
    )
    p_bulk.add_argument("--workspace", required=True)
    p_bulk.add_argument("--tag", required=True)
    p_bulk.add_argument("--docs-per-batch", type=int, default=1000)
    p_bulk.add_argument("--llm-concurrency", type=int, default=48)
    p_bulk.add_argument("--limit-docs", type=int, default=0)
    p_bulk.add_argument("--dry-run", action="store_true")

    p_resync = sub.add_parser(
        "pg-resync",
        help="Re-sync Neo4j entities/relations back to PG for failed dual-write docs",
    )
    p_resync.add_argument("--workspace", required=True)
    p_resync.add_argument("--doc-ids-file", required=True)
    p_resync.add_argument("--dry-run", action="store_true")

    p_dedupe = sub.add_parser(
        "neo4j-dedupe",
        help="Merge duplicate Neo4j entity nodes in a workspace and optionally add uniqueness constraint",
    )
    p_dedupe.add_argument("--workspace", required=True)
    p_dedupe.add_argument("--dry-run", action="store_true")
    p_dedupe.add_argument("--create-constraint", action="store_true")

    p_plan_all = sub.add_parser(
        "plan-all",
        help="Estimate docs/chunks/extraction modes and PG KG sizes across all legal workspaces",
    )
    p_plan_all.add_argument("--tag", default="")
    p_plan_all.add_argument("--exclude", action="append", default=[])

    p_rollout = sub.add_parser(
        "rollout",
        help="Run parallel backup -> wipe -> bulk-build across planned legal workspaces",
    )
    p_rollout.add_argument("--tag", required=True)
    p_rollout.add_argument("--plan", required=True)
    p_rollout.add_argument("--parallel", type=int, default=3)
    p_rollout.add_argument("--docs-per-batch", type=int, default=1000)
    p_rollout.add_argument("--llm-concurrency", type=int, default=32)
    p_rollout.add_argument("--exclude", action="append", default=[])
    p_rollout.add_argument("--only", action="append", default=[])
    p_rollout.add_argument("--dry-run", action="store_true")

    p_cleanup = sub.add_parser(
        "cleanup-generic",
        help="Remove generic legal-structure KG entities and touching relations from built workspaces",
    )
    p_cleanup.add_argument("--workspace", action="append", required=True)
    p_cleanup.add_argument("--apply", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "plan": cmd_plan,
        "backup": cmd_backup,
        "wipe": cmd_wipe,
        "enqueue": cmd_enqueue,
        "status": cmd_status,
        "bulk-build": cmd_bulk_build,
        "pg-resync": cmd_pg_resync,
        "neo4j-dedupe": cmd_neo4j_dedupe,
        "plan-all": cmd_plan_all,
        "rollout": cmd_rollout,
        "cleanup-generic": cmd_cleanup_generic,
    }
    asyncio.run(handlers[args.command](args))


if __name__ == "__main__":
    main()
