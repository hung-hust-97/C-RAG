#!/usr/bin/env python3
"""Additive, resumable KG extraction for post-rechunk new chunks and no-KG legal docs.

Does NOT wipe existing workspace KG. Reuses the exact extraction, hierarchy, merge
(Neo4j + PG dual-write), and Milvus vector upsert pipeline from rebuild_legal_kg.py.

Subcommands:
  plan               Read-only scope summary (deduplicated) for wave 1, structural pass, and stale link cleanup.
  clean-stale-links  Unlink detached legal chunks and delete the graph only they supported.
  llm-wave1          Extract KG (LLM + rule + hierarchy) for active LLM-eligible rechunked chunks + no-KG LLM docs.
  structural-pass    Zero-LLM KG extraction (rule + hierarchy only) for non-LLM rechunked chunks.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO_ROOT / ".env")

import asyncpg  # noqa: E402

from lightrag.legal_document.document_names import (  # noqa: E402
    canonicalize_legal_document_names,
)
from lightrag.legal_document.extraction_mode import (  # noqa: E402
    ExtractionMode,
    classify_chunk_extraction_mode,
    get_llm_legal_doc_types,
    normalize_legal_document_type,
)
from lightrag.legal_document.generic_names import (  # noqa: E402
    drop_generic_legal_structure_items,
)
from lightrag.legal_document.rule_extractor import extract_legal_rule_kg  # noqa: E402
from lightrag.operate import merge_nodes_and_edges  # noqa: E402
from lightrag.pipeline.models import StageName  # noqa: E402
from lightrag.pipeline.runner import StageExecutionContext  # noqa: E402
from lightrag.pipeline.stages.common import get_rag_for_event  # noqa: E402
from lightrag.pipeline.stages.kg_embedding import upsert_kg_vector_rows  # noqa: E402
from lightrag.pipeline.stages.kg_merge import (  # noqa: E402
    _build_vector_payload,
    _merge_global_config,
)
from scripts.rebuild_legal_chunks import _pg  # noqa: E402
from scripts.rebuild_legal_kg import (  # noqa: E402
    BULK_VECTOR_UPSERT_BATCH_SIZE,
    _StepLogger,
    _build_batch_doc_chunks,
    _build_bulk_stage_event,
    _classify_doc_chunks,
    _env_bool,
    _open_neo4j,
    ensure_entity_id_constraint,
    extract_docs_batch,
)

DEFAULT_RECHUNK_ROOT = Path("/app/data/rag_storage/rechunk_state")
DEFAULT_SHARDS = ("appx-full-shard_bmhc", "appx-full-shard1", "appx-full-shard2", "appx-full-shard3")
DEFAULT_STATE_DIR = Path("/app/data/rag_storage/rechunk_state/kg-wave1")
BMHC_WORKSPACE_ID = "876268a8-0a3e-404a-b202-cbe0d76d3b57"
ACTIVE_STATUSES = ("VALID", "EXPIRED_PARTIALLY")

DOC_COLUMNS_SQL = """
    d.id,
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
"""


def _load_added_chunks_by_doc(
    rechunk_root: Path, shards: list[str]
) -> dict[int, tuple[str, set[uuid.UUID]]]:
    """Read added_chunks.jsonl across shards -> {doc_id: (workspace_id, {chunk_uuid, ...})}."""
    by_doc: dict[int, tuple[str, set[uuid.UUID]]] = {}
    for shard in shards:
        path = rechunk_root / shard / "added_chunks.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Missing added_chunks.jsonl at {path}")
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                doc_id = int(rec["doc_id"])
                ws_id = str(rec["workspace_id"])
                cid = uuid.UUID(str(rec["chunk_id"]).removeprefix("chunk-"))
                if doc_id not in by_doc:
                    by_doc[doc_id] = (ws_id, {cid})
                else:
                    by_doc[doc_id][1].add(cid)
    return by_doc


def _matches_workspace_filter(
    ws_id: str, filters: list[str] | None, exclude_bmhc: bool
) -> bool:
    if exclude_bmhc and ws_id == BMHC_WORKSPACE_ID:
        return False
    if not filters:
        return True
    low = ws_id.lower()
    return any(low.startswith(f.strip().lower()) for f in filters if f.strip())


async def _fetch_docs_by_ids(
    conn: asyncpg.Connection, doc_ids: list[int]
) -> dict[int, dict[str, Any]]:
    docs: dict[int, dict[str, Any]] = {}
    for off in range(0, len(doc_ids), 20_000):
        batch = doc_ids[off : off + 20_000]
        rows = await conn.fetch(
            f"""
            SELECT {DOC_COLUMNS_SQL}
            FROM tbl_legal_document d
            WHERE d.id = ANY($1::bigint[])
              AND d.workspace_id IS NOT NULL
              AND COALESCE(d.language, '') <> 'EN'
              AND COALESCE(d.process_status, '') <> 'DUPLICATED'
            """,
            batch,
        )
        for r in rows:
            docs[int(r["id"])] = dict(r)
    return docs


async def _fetch_nokg_llm_docs(
    conn: asyncpg.Connection,
    *,
    active_only: bool,
    workspace_filters: list[str] | None,
    exclude_bmhc: bool,
) -> list[dict[str, Any]]:
    llm_types = get_llm_legal_doc_types()
    raw_type_rows = await conn.fetch(
        "SELECT DISTINCT document_type FROM tbl_legal_document WHERE document_type IS NOT NULL"
    )
    matching_raw_types = [
        r["document_type"]
        for r in raw_type_rows
        if normalize_legal_document_type(r["document_type"]) in llm_types
    ]
    if not matching_raw_types:
        return []
    ws_rows = await conn.fetch(
        "SELECT DISTINCT workspace_id::text AS ws FROM tbl_legal_document WHERE workspace_id IS NOT NULL"
    )
    target_ws = [
        uuid.UUID(r["ws"])
        for r in ws_rows
        if _matches_workspace_filter(r["ws"], workspace_filters, exclude_bmhc)
    ]
    if not target_ws:
        return []
    status_clause = "AND d.status IN ('VALID', 'EXPIRED_PARTIALLY')" if active_only else ""
    rows = await conn.fetch(
        f"""
        SELECT {DOC_COLUMNS_SQL}
        FROM tbl_legal_document d
        WHERE d.workspace_id = ANY($1::uuid[])
          AND d.document_type = ANY($2::text[])
          AND COALESCE(d.process_status, '') = 'PROCESSED'
          AND COALESCE(d.language, '') <> 'EN'
          {status_clause}
          AND EXISTS (
              SELECT 1 FROM tbl_lightrag_document_chunk c
              WHERE c.legal_document_id = d.id
          )
          AND NOT EXISTS (
              SELECT 1
              FROM tbl_lightrag_document_chunk c
              JOIN tbl_chunk_entity ce ON ce.chunk_id = c.id
              WHERE c.legal_document_id = d.id
          )
        ORDER BY d.workspace_id ASC, d.id ASC
        """,
        target_ws,
        matching_raw_types,
    )
    return [dict(r) for r in rows]


async def _fetch_chunks_for_targets(
    conn: asyncpg.Connection,
    targets: list[tuple[dict[str, Any], set[uuid.UUID] | None]],
) -> dict[int, list[dict[str, Any]]]:
    """Fetch live PG chunks for each target doc; filter to specific chunk UUIDs when provided."""
    doc_ids = [int(doc["id"]) for doc, _ in targets]
    if not doc_ids:
        return {}
    allowed_by_doc = {int(doc["id"]): cids for doc, cids in targets}
    rows = await conn.fetch(
        """
        SELECT legal_document_id, id, content, tokens, order_index, parent_section
        FROM tbl_lightrag_document_chunk
        WHERE legal_document_id = ANY($1::bigint[])
        ORDER BY legal_document_id ASC, order_index ASC, id ASC
        """,
        doc_ids,
    )
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        did = int(r["legal_document_id"])
        allowed = allowed_by_doc.get(did)
        if allowed is not None and r["id"] not in allowed:
            continue
        grouped[did].append(dict(r))
    return dict(grouped)


def _read_done_docs(path: Path) -> set[int]:
    if not path.is_file():
        return set()
    return {
        int(line.strip())
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip().isdigit()
    }


def _append_done_docs(path: Path, doc_ids: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for did in doc_ids:
            fh.write(f"{did}\n")


async def _run_incremental_workspace(
    *,
    conn: asyncpg.Connection,
    workspace_id: str,
    mode_name: str,
    tag: str,
    state_dir: Path,
    targets: list[tuple[dict[str, Any], set[uuid.UUID] | None]],
    docs_per_batch: int,
    llm_concurrency: int,
    rule_concurrency: int,
    dry_run: bool,
) -> dict[str, int]:
    ws_dir = state_dir / tag / mode_name / workspace_id
    done_path = ws_dir / "done_docs.txt"
    done_ids = _read_done_docs(done_path)
    pending = [(d, cids) for d, cids in targets if int(d["id"]) not in done_ids]

    totals = {
        "docs_total": len(targets),
        "docs_skipped_done": len(targets) - len(pending),
        "docs_processed": 0,
        "chunks": 0,
        "llm_chunks": 0,
        "rule_chunks": 0,
        "vector_only_chunks": 0,
        "entities": 0,
        "relations": 0,
    }
    if not pending:
        return totals

    if dry_run:
        sample = pending[: max(1, min(docs_per_batch, 25))]
        chunks_by_doc = await _fetch_chunks_for_targets(conn, sample)
        doc_chunks_list = _build_batch_doc_chunks([d for d, _ in sample], chunks_by_doc)
        _, _, mode_counts = _classify_doc_chunks(doc_chunks_list)
        rule_ents = rule_rels = 0
        for _did, cmap in doc_chunks_list:
            for cid, cdict in cmap.items():
                if classify_chunk_extraction_mode(cdict) == ExtractionMode.KG_RULE_ONLY:
                    nodes, edges = extract_legal_rule_kg(cid, cdict)
                    rule_ents += len(nodes)
                    rule_rels += len(edges)
        totals["docs_processed"] = len(sample)
        totals["chunks"] = mode_counts["chunks"]
        totals["llm_chunks"] = mode_counts["llm_chunks"]
        totals["rule_chunks"] = mode_counts["rule_chunks"]
        totals["vector_only_chunks"] = mode_counts["vector_only_chunks"]
        totals["entities"] = rule_ents
        totals["relations"] = rule_rels
        print(
            f"[DRY-RUN {mode_name}] ws={workspace_id[:8]} pending_docs={len(pending)} "
            f"sampled={len(sample)} chunks={mode_counts['chunks']} "
            f"llm={mode_counts['llm_chunks']} rule={mode_counts['rule_chunks']} "
            f"vec_only={mode_counts['vector_only_chunks']} rule_ents={rule_ents} rule_rels={rule_rels}",
            flush=True,
        )
        return totals

    from kafka_worker.helper.helpers import (
        close_cached_rag_instances,
        get_initialized_rag_instance,
    )

    ws_dir.mkdir(parents=True, exist_ok=True)
    log = _StepLogger(ws_dir / f"{mode_name}.log")

    driver, db_name = await _open_neo4j()
    try:
        await ensure_entity_id_constraint(driver, workspace_id, database=db_name, log=log)
    finally:
        await driver.close()

    context = StageExecutionContext(
        artifact_store=None,
        coordinator=None,
        rag_factory=get_initialized_rag_instance,
    )
    run_tag = f"{tag}-{mode_name}"
    rag_ee = await get_rag_for_event(
        context, _build_bulk_stage_event(workspace_id, run_tag, 0, StageName.ENTITY_EXTRACTION),
        profile=StageName.ENTITY_EXTRACTION,
    )
    rag_merge = await get_rag_for_event(
        context, _build_bulk_stage_event(workspace_id, run_tag, 0, StageName.KG_MERGE),
        profile=StageName.KG_MERGE,
    )
    rag_embed = await get_rag_for_event(
        context, _build_bulk_stage_event(workspace_id, run_tag, 0, StageName.KG_EMBEDDING),
        profile=StageName.KG_EMBEDDING,
    )

    try:
        for batch_idx, off in enumerate(range(0, len(pending), max(1, docs_per_batch))):
            batch = pending[off : off + max(1, docs_per_batch)]
            t0 = time.perf_counter()
            chunks_by_doc = await _fetch_chunks_for_targets(conn, batch)
            doc_chunks_list = _build_batch_doc_chunks([d for d, _ in batch], chunks_by_doc)
            batch_doc_ids = [int(d["id"]) for d, _ in batch]

            if not doc_chunks_list:
                _append_done_docs(done_path, batch_doc_ids)
                totals["docs_processed"] += len(batch_doc_ids)
                continue

            batch_results, mode_counts = await extract_docs_batch(
                rag_ee,
                doc_chunks_list,
                llm_concurrency=llm_concurrency,
                rule_concurrency=rule_concurrency,
            )
            batch_results = canonicalize_legal_document_names(batch_results)
            if _env_bool("LEGAL_KG_DROP_GENERIC_STRUCTURE", True):
                batch_results, _, _ = drop_generic_legal_structure_items(batch_results)

            extract_s = time.perf_counter() - t0
            t_merge = time.perf_counter()
            batch_label = f"kginc-{run_tag}-{batch_idx}"
            if batch_results:
                merge_result = await merge_nodes_and_edges(
                    chunk_results=batch_results,
                    knowledge_graph_inst=rag_merge.chunk_entity_relation_graph,
                    entity_vdb=None,
                    relationships_vdb=None,
                    global_config=_merge_global_config(rag_merge),
                    full_entities_storage=rag_merge.full_entities,
                    full_relations_storage=rag_merge.full_relations,
                    doc_id=batch_label,
                    pipeline_status={"latest_message": "", "history_messages": []},
                    pipeline_status_lock=asyncio.Lock(),
                    llm_response_cache=rag_merge.llm_response_cache,
                    entity_chunks_storage=rag_merge.entity_chunks,
                    relation_chunks_storage=rag_merge.relation_chunks,
                    current_file_number=1,
                    total_files=1,
                    file_path="kginc",
                )
            else:
                merge_result = {"entities": [], "added_entities": [], "relations": []}
            merge_s = time.perf_counter() - t_merge

            t_vec = time.perf_counter()
            batch_event = _build_bulk_stage_event(
                workspace_id, run_tag, batch_idx, StageName.KG_MERGE
            )
            vector_rows = _build_vector_payload(batch_event, merge_result)
            for voff in range(0, len(vector_rows), BULK_VECTOR_UPSERT_BATCH_SIZE):
                await upsert_kg_vector_rows(
                    rag_embed,
                    vector_rows[voff : voff + BULK_VECTOR_UPSERT_BATCH_SIZE],
                    label_suffix=f"doc_id={batch_label} offset={voff}",
                )
            vec_s = time.perf_counter() - t_vec

            _append_done_docs(done_path, batch_doc_ids)

            b_ents = len(merge_result.get("entities", [])) + len(merge_result.get("added_entities", []))
            b_rels = len(merge_result.get("relations", []))
            totals["docs_processed"] += len(batch_doc_ids)
            totals["chunks"] += mode_counts["chunks"]
            totals["llm_chunks"] += mode_counts["llm_chunks"]
            totals["rule_chunks"] += mode_counts["rule_chunks"]
            totals["vector_only_chunks"] += mode_counts["vector_only_chunks"]
            totals["entities"] += b_ents
            totals["relations"] += b_rels
            log.log(
                f"[{mode_name}] ws={workspace_id[:8]} batch={batch_idx} "
                f"docs={len(batch_doc_ids)} chunks={mode_counts['chunks']} "
                f"llm={mode_counts['llm_chunks']} rule={mode_counts['rule_chunks']} "
                f"ents={b_ents} rels={b_rels} "
                f"extract_s={extract_s:.1f} merge_s={merge_s:.1f} vec_s={vec_s:.1f}"
            )
    finally:
        await close_cached_rag_instances()

    return totals


async def cmd_plan(args: argparse.Namespace) -> None:
    added_by_doc = _load_added_chunks_by_doc(Path(args.rechunk_root), list(args.shards))
    llm_types = get_llm_legal_doc_types()

    conn = await _pg()
    await conn.execute("SET statement_timeout = '600s'")
    try:
        docs_meta = await _fetch_docs_by_ids(conn, list(added_by_doc.keys()))
        nokg_active = await _fetch_nokg_llm_docs(
            conn, active_only=True, workspace_filters=args.workspace, exclude_bmhc=args.exclude_bmhc
        )
        nokg_all = await _fetch_nokg_llm_docs(
            conn, active_only=False, workspace_filters=args.workspace, exclude_bmhc=args.exclude_bmhc
        )
        stale_ce = await conn.fetchrow(
            """
            SELECT count(*) AS stale_rows, count(DISTINCT ce.chunk_id) AS stale_chunks
            FROM tbl_chunk_entity ce
            JOIN tbl_lightrag_document_chunk dc ON dc.id = ce.chunk_id
            WHERE dc.legal_document_id IS NULL AND dc.document_id IS NULL
            """
        )

        w1_docs: dict[int, set[uuid.UUID] | None] = {}
        struct_nonllm_docs: dict[int, set[uuid.UUID]] = {}
        struct_inactive_llm_docs: dict[int, set[uuid.UUID]] = {}

        for did, (ws_id, cids) in added_by_doc.items():
            doc = docs_meta.get(did)
            if not doc:
                continue
            if not _matches_workspace_filter(doc["workspace_id"], args.workspace, args.exclude_bmhc):
                continue
            is_llm = normalize_legal_document_type(doc.get("document_type")) in llm_types
            is_active = doc.get("status") in ACTIVE_STATUSES
            if is_llm and is_active:
                w1_docs[did] = set(cids)
            elif is_llm:
                struct_inactive_llm_docs[did] = set(cids)
            else:
                struct_nonllm_docs[did] = set(cids)

        overlap_active = 0
        for d in nokg_active:
            did = int(d["id"])
            if did in w1_docs:
                overlap_active += 1
            w1_docs[did] = None  # full doc live chunks (superset of added chunks)

        nokg_active_chunks = 0
        if nokg_active:
            nokg_active_chunks = int(
                await conn.fetchval(
                    "SELECT count(*) FROM tbl_lightrag_document_chunk WHERE legal_document_id = ANY($1::bigint[])",
                    [int(d["id"]) for d in nokg_active],
                )
                or 0
            )

        summary = {
            "clean_stale_links": {
                "stale_tbl_chunk_entity_rows": int(stale_ce["stale_rows"]),
                "stale_detached_chunks": int(stale_ce["stale_chunks"]),
            },
            "llm_wave1_active": {
                "rechunk_active_llm_docs": sum(1 for v in w1_docs.values() if v is not None) + overlap_active,
                "rechunk_active_llm_chunks": sum(
                    len(cids) for did, (_, cids) in added_by_doc.items()
                    if did in docs_meta
                    and _matches_workspace_filter(docs_meta[did]["workspace_id"], args.workspace, args.exclude_bmhc)
                    and normalize_legal_document_type(docs_meta[did].get("document_type")) in llm_types
                    and docs_meta[did].get("status") in ACTIVE_STATUSES
                ),
                "nokg_active_llm_docs": len(nokg_active),
                "nokg_active_llm_chunks": nokg_active_chunks,
                "overlap_docs_deduped": overlap_active,
                "total_unique_docs": len(w1_docs),
            },
            "nokg_all_llm_docs_including_inactive": len(nokg_all),
            "structural_pass": {
                "non_llm_added_docs": len(struct_nonllm_docs),
                "non_llm_added_chunks": sum(len(v) for v in struct_nonllm_docs.values()),
                "inactive_llm_added_docs": len(struct_inactive_llm_docs),
                "inactive_llm_added_chunks": sum(len(v) for v in struct_inactive_llm_docs.values()),
            },
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        await conn.close()


async def cmd_clean_stale_links(args: argparse.Namespace) -> None:
    """Unlink detached legal chunks and delete the graph only they supported.

    Same cleanup as the pipeline's legal finalize (lightrag.legal_document.stale_kg), for
    chunks detached by scripts or by runs whose finalize cleanup failed. Idempotent: a
    pruned chunk has no links left, so a rerun skips it.
    """
    from kafka_worker.helper.helpers import (
        close_cached_rag_instances,
        get_initialized_rag_instance,
    )
    from lightrag.legal_document.stale_kg import prune_detached_legal_chunk_kg

    conn = await _pg()
    await conn.execute("SET statement_timeout = '3600s'")
    # Parallel hash joins over the link tables exhausted the server's /dev/shm.
    await conn.execute("SET max_parallel_workers_per_gather = 0")
    try:
        rows = await conn.fetch(
            """
            SELECT DISTINCT x.workspace_id::text AS workspace_id, x.chunk_id::text AS chunk_id
            FROM (
                SELECT r.workspace_id, cr.chunk_id
                FROM tbl_chunk_relation cr
                JOIN tbl_lightrag_relation r ON r.id = cr.relation_id
                UNION ALL
                SELECT e.workspace_id, ce.chunk_id
                FROM tbl_chunk_entity ce
                JOIN tbl_lightrag_entity e ON e.id = ce.entity_id
            ) x
            JOIN tbl_lightrag_document_chunk dc ON dc.id = x.chunk_id
            JOIN tbl_workspace w ON w.id = x.workspace_id AND w.is_legal_document_workspace
            WHERE dc.legal_document_id IS NULL AND dc.document_id IS NULL
            """
        )
    finally:
        await conn.close()

    chunks_by_ws: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        chunks_by_ws[row["workspace_id"]].append(row["chunk_id"])
    if args.workspace:
        chunks_by_ws = {
            ws: ids for ws, ids in chunks_by_ws.items() if ws.startswith(args.workspace)
        }
    for ws in chunks_by_ws:
        chunks_by_ws[ws].sort()
        if args.limit_chunks > 0:
            chunks_by_ws[ws] = chunks_by_ws[ws][: args.limit_chunks]
    print(
        f"[clean-stale-links] workspaces={len(chunks_by_ws)} "
        f"detached_chunks_with_links={sum(len(v) for v in chunks_by_ws.values())}",
        flush=True,
    )
    if args.dry_run:
        for ws, ids in sorted(chunks_by_ws.items()):
            print(f"[DRY-RUN clean-stale-links] ws={ws[:8]} chunks={len(ids)}", flush=True)
        return

    context = StageExecutionContext(
        artifact_store=None,
        coordinator=None,
        rag_factory=get_initialized_rag_instance,
    )
    totals: dict[str, int] = defaultdict(int)
    t0 = time.perf_counter()
    try:
        for ws, ids in sorted(chunks_by_ws.items()):
            rag = await get_rag_for_event(
                context,
                _build_bulk_stage_event(ws, "clean-stale-links", 0, StageName.KG_EMBEDDING),
                profile=StageName.KG_EMBEDDING,
            )
            bsize = max(1, int(args.batch_size))
            for off in range(0, len(ids), bsize):
                stats = await prune_detached_legal_chunk_kg(
                    rag.text_chunks.db,
                    ws,
                    ids[off : off + bsize],
                    rag.chunk_entity_relation_graph,
                    rag.relationships_vdb,
                    rag.entities_vdb,
                )
                for key, value in stats.items():
                    totals[key] += value
                print(
                    f"[clean-stale-links] ws={ws[:8]} chunks={min(off + bsize, len(ids))}/{len(ids)} "
                    f"totals={dict(totals)} elapsed_s={time.perf_counter() - t0:.1f}",
                    flush=True,
                )
    finally:
        await close_cached_rag_instances()
    print(f"DONE clean-stale-links {dict(totals)}", flush=True)


async def cmd_llm_wave1(args: argparse.Namespace) -> None:
    if args.include_inactive_nokg:
        os.environ["LEGAL_KG_INCLUDE_INACTIVE_STATUS"] = "true"
    else:
        os.environ.setdefault("LEGAL_KG_INCLUDE_INACTIVE_STATUS", "false")

    added_by_doc = _load_added_chunks_by_doc(Path(args.rechunk_root), list(args.shards))
    llm_types = get_llm_legal_doc_types()

    conn = await _pg()
    await conn.execute("SET statement_timeout = '600s'")
    try:
        docs_meta = await _fetch_docs_by_ids(conn, list(added_by_doc.keys()))
        by_ws: dict[str, dict[int, tuple[dict[str, Any], set[uuid.UUID] | None]]] = defaultdict(dict)

        for did, (_ws_id, cids) in added_by_doc.items():
            doc = docs_meta.get(did)
            if not doc:
                continue
            ws_id = doc["workspace_id"]
            if not _matches_workspace_filter(ws_id, args.workspace, args.exclude_bmhc):
                continue
            if normalize_legal_document_type(doc.get("document_type")) not in llm_types:
                continue
            if doc.get("status") not in ACTIVE_STATUSES:
                continue
            by_ws[ws_id][did] = (doc, set(cids))

        if not args.no_nokg:
            nokg_docs = await _fetch_nokg_llm_docs(
                conn,
                active_only=not args.include_inactive_nokg,
                workspace_filters=args.workspace,
                exclude_bmhc=args.exclude_bmhc,
            )
            for doc in nokg_docs:
                did = int(doc["id"])
                ws_id = doc["workspace_id"]
                by_ws[ws_id][did] = (doc, None)

        grand = defaultdict(int)
        for ws_id in sorted(by_ws):
            targets = [by_ws[ws_id][did] for did in sorted(by_ws[ws_id])]
            if args.limit_docs > 0:
                targets = targets[: args.limit_docs]
            res = await _run_incremental_workspace(
                conn=conn,
                workspace_id=ws_id,
                mode_name="llm-wave1",
                tag=args.tag,
                state_dir=Path(args.state_dir),
                targets=targets,
                docs_per_batch=args.docs_per_batch,
                llm_concurrency=args.llm_concurrency,
                rule_concurrency=args.rule_concurrency,
                dry_run=args.dry_run,
            )
            for k, v in res.items():
                grand[k] += v
        print("TOTAL llm-wave1:", json.dumps(dict(grand), ensure_ascii=False), flush=True)
    finally:
        await conn.close()


async def cmd_structural_pass(args: argparse.Namespace) -> None:
    os.environ["LEGAL_LLM_DOC_TYPES"] = "__NONE__"
    os.environ["LEGAL_KG_INCLUDE_INACTIVE_STATUS"] = "true"

    added_by_doc = _load_added_chunks_by_doc(Path(args.rechunk_root), list(args.shards))
    llm_types = {
        "LUAT", "BO_LUAT", "HIEN_PHAP", "NGHI_DINH", "THONG_TU",
        "THONG_TU_LIEN_TICH", "PHAP_LENH", "VAN_BAN_HOP_NHAT",
        "SAC_LENH", "SAC_LUAT", "LENH",
    }

    conn = await _pg()
    await conn.execute("SET statement_timeout = '600s'")
    try:
        docs_meta = await _fetch_docs_by_ids(conn, list(added_by_doc.keys()))
        by_ws: dict[str, list[tuple[dict[str, Any], set[uuid.UUID] | None]]] = defaultdict(list)

        for did in sorted(added_by_doc):
            doc = docs_meta.get(did)
            if not doc:
                continue
            ws_id = doc["workspace_id"]
            if not _matches_workspace_filter(ws_id, args.workspace, args.exclude_bmhc):
                continue
            is_llm = normalize_legal_document_type(doc.get("document_type")) in llm_types
            is_active = doc.get("status") in ACTIVE_STATUSES
            if is_llm and is_active:
                continue  # covered by llm-wave1
            if is_llm and not args.include_inactive_llm:
                continue
            by_ws[ws_id].append((doc, set(added_by_doc[did][1])))

        grand = defaultdict(int)
        for ws_id in sorted(by_ws):
            targets = by_ws[ws_id]
            if args.limit_docs > 0:
                targets = targets[: args.limit_docs]
            res = await _run_incremental_workspace(
                conn=conn,
                workspace_id=ws_id,
                mode_name="structural",
                tag=args.tag,
                state_dir=Path(args.state_dir),
                targets=targets,
                docs_per_batch=args.docs_per_batch,
                llm_concurrency=1,
                rule_concurrency=args.rule_concurrency,
                dry_run=args.dry_run,
            )
            for k, v in res.items():
                grand[k] += v
        print("TOTAL structural-pass:", json.dumps(dict(grand), ensure_ascii=False), flush=True)
    finally:
        await conn.close()


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--rechunk-root", default=str(DEFAULT_RECHUNK_ROOT))
    p.add_argument("--shards", nargs="+", default=list(DEFAULT_SHARDS))
    p.add_argument("--workspace", action="append", default=[])
    p.add_argument("--exclude-bmhc", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Incremental KG extraction after rechunk")
    sub = p.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Read-only scope summary")
    _add_common_args(p_plan)

    p_clean = sub.add_parser(
        "clean-stale-links",
        help="Unlink detached legal chunks and delete the graph only they supported",
    )
    p_clean.add_argument("--batch-size", type=int, default=500, help="chunks per transaction")
    p_clean.add_argument("--workspace", default="", help="workspace id prefix")
    p_clean.add_argument("--limit-chunks", type=int, default=0)
    p_clean.add_argument("--dry-run", action="store_true")

    p_w1 = sub.add_parser("llm-wave1", help="Wave 1 LLM KG extraction (active added + no-KG LLM docs)")
    _add_common_args(p_w1)
    p_w1.add_argument("--tag", default="20261207")
    p_w1.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    p_w1.add_argument("--docs-per-batch", type=int, default=100)
    p_w1.add_argument("--llm-concurrency", type=int, default=32)
    p_w1.add_argument("--rule-concurrency", type=int, default=16)
    p_w1.add_argument("--limit-docs", type=int, default=0)
    p_w1.add_argument("--no-nokg", action="store_true")
    p_w1.add_argument("--include-inactive-nokg", action="store_true")
    p_w1.add_argument("--dry-run", action="store_true")

    p_st = sub.add_parser("structural-pass", help="Zero-LLM rule+hierarchy pass for non-LLM added chunks")
    _add_common_args(p_st)
    p_st.add_argument("--tag", default="20261207")
    p_st.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    p_st.add_argument("--docs-per-batch", type=int, default=400)
    p_st.add_argument("--rule-concurrency", type=int, default=16)
    p_st.add_argument("--limit-docs", type=int, default=0)
    p_st.add_argument("--include-inactive-llm", action="store_true")
    p_st.add_argument("--dry-run", action="store_true")

    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    handlers = {
        "plan": cmd_plan,
        "clean-stale-links": cmd_clean_stale_links,
        "llm-wave1": cmd_llm_wave1,
        "structural-pass": cmd_structural_pass,
    }
    asyncio.run(handlers[args.command](args))


if __name__ == "__main__":
    main()
