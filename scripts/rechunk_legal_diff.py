#!/usr/bin/env python3
"""Offline resumable diff-only re-chunker for legal documents.

Re-chunks selected legal documents with the current HTML chunker and writes ONLY
the differences (new/changed chunks embedded and upserted to PG and Milvus,
vanished chunks detached via _detach_stale_legal_chunks), without re-embedding
unchanged chunks and without touching KG tables, Neo4j, or process_status.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from kafka_worker.helper.helpers import close_cached_rag_instances  # noqa: E402
from lightrag.pipeline.models import StageName  # noqa: E402
from lightrag.pipeline.legal_db_sync import mirror_legal_document  # noqa: E402
from lightrag.pipeline.models import PipelineStageEvent  # noqa: E402
from lightrag.pipeline.stages.chunking import (  # noqa: E402
    SHARED_LEGAL_CHUNKS_SQL,
    _detach_stale_legal_chunks,
    scope_shared_legal_chunks,
)
from scripts.rebuild_legal_chunks import (  # noqa: E402
    SOURCE_COLLECTION,
    _CaptureContext,
    _milvus,
    _pg,
    build_milvus_row,
    capture_chunks,
    clean_for_embedding,
)

logger = logging.getLogger("rechunk_legal_diff")

STATE_BASE_DIR = Path("/app/data/rag_storage/rechunk_state")
SELECT_RANGE_STEP = 20_000
MAX_MILVUS_UPSERT_BYTES = 512 * 1024

DOC_SELECT_SQL = """
SELECT ld.id, ld.workspace_id::text AS workspace_id, ld.title, ld.content_path, ld.status,
       s.event_json->'metadata' AS meta
FROM tbl_legal_document ld
LEFT JOIN lightrag_pipeline_stage_runs s
  ON s.run_id = ld.id::text AND s.stage = 'chunking' AND s.shard_index = 0
WHERE ld.id = $1
"""

SELECT_CANDIDATES_RANGE_SQL = """
SELECT c.legal_document_id AS doc_id,
       bool_or(c.content LIKE '%chuong_pl_%') AS hit_chuong_pl,
       bool_or(c.content ~ '(^|\\n|>)\\s*PHỤ LỤC') AS hit_phu_luc_text,
       bool_or(
           c.parent_section IS NOT NULL
           AND c.parent_section ~* '(^| > )Phần (?!thứ |[IVXLCDM]+([.:\\s]|$)|\\d)'
       ) AS hit_bad_part,
       bool_or(
           c.parent_section IS NOT NULL
           AND length(c.parent_section) > 200
           AND EXISTS (
               SELECT 1
               FROM unnest(string_to_array(c.parent_section, ' > ')) AS seg
               WHERE length(seg) > 200
                 AND NOT (seg LIKE 'Điều%')
           )
       ) AS hit_long_segment
FROM tbl_lightrag_document_chunk c
JOIN tbl_legal_document ld ON ld.id = c.legal_document_id
WHERE c.legal_document_id >= $1
  AND c.legal_document_id < $2
  AND ld.process_status = 'PROCESSED'
  AND COALESCE(ld.language, '') <> 'EN'
  AND ld.content_path IS NOT NULL
  AND ld.workspace_id IS NOT NULL
GROUP BY c.legal_document_id
HAVING bool_or(c.content LIKE '%chuong_pl_%')
    OR bool_or(c.content ~ '(^|\\n|>)\\s*PHỤ LỤC')
    OR bool_or(
        c.parent_section IS NOT NULL
        AND c.parent_section ~* '(^| > )Phần (?!thứ |[IVXLCDM]+([.:\\s]|$)|\\d)'
    )
    OR bool_or(
        c.parent_section IS NOT NULL
        AND length(c.parent_section) > 200
        AND EXISTS (
            SELECT 1
            FROM unnest(string_to_array(c.parent_section, ' > ')) AS seg
            WHERE length(seg) > 200
              AND NOT (seg LIKE 'Điều%')
        )
    )
ORDER BY c.legal_document_id
"""


@dataclass(frozen=True)
class ChunkDiff:
    added: list[str]
    stale: list[str]
    kept_changed: list[str]
    unchanged: list[str]

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.stale or self.kept_changed)


def _normalize_chunk_id(raw_id: Any) -> str:
    cid = str(raw_id)
    return cid if cid.startswith("chunk-") else f"chunk-{cid}"


def _normalize_parent_section(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def split_shared_owned(
    added: Iterable[str],
    owners: Mapping[str, int | None],
    doc_id: int,
) -> tuple[list[str], list[str]]:
    """Partition newly-produced chunk ids into (to_write, shared_owned).

    Rows owned by another legal document (non-NULL owner != doc_id) are excluded
    from writes so one document never overwrites another owner's Milvus metadata.
    Detached rows (owner is None) and absent rows are returned in to_write.
    """
    normalized_owners = {_normalize_chunk_id(k): v for k, v in owners.items()}
    to_write: list[str] = []
    shared_owned: list[str] = []
    for cid in added:
        owner = normalized_owners.get(_normalize_chunk_id(cid))
        if owner is not None and int(owner) != int(doc_id):
            shared_owned.append(cid)
        else:
            to_write.append(cid)
    return to_write, shared_owned


def classify_chunk_diff(
    old_rows: Iterable[Mapping[str, Any]],
    new_chunks: Mapping[str, Mapping[str, Any]],
) -> ChunkDiff:
    """Classify new vs. stored chunks into added, stale, kept_changed, and unchanged."""
    old_map: dict[str, tuple[Any, str | None]] = {}
    for row in old_rows:
        cid = _normalize_chunk_id(row["id"])
        old_map[cid] = (
            row.get("order_index"),
            _normalize_parent_section(row.get("parent_section")),
        )

    added: list[str] = []
    kept_changed: list[str] = []
    unchanged: list[str] = []
    for cid, chunk in new_chunks.items():
        if cid not in old_map:
            added.append(cid)
            continue
        old_order, old_ps = old_map[cid]
        new_order = (
            chunk.get("chunk_order_index")
            if "chunk_order_index" in chunk
            else chunk.get("order_index")
        )
        new_ps = _normalize_parent_section(chunk.get("parent_section"))
        if old_order != new_order or old_ps != new_ps:
            kept_changed.append(cid)
        else:
            unchanged.append(cid)

    stale = [cid for cid in old_map if cid not in new_chunks]
    return ChunkDiff(
        added=added,
        stale=stale,
        kept_changed=kept_changed,
        unchanged=unchanged,
    )


def slice_rows_by_json_bytes(
    rows: list[dict[str, Any]],
    max_bytes: int = MAX_MILVUS_UPSERT_BYTES,
) -> list[list[dict[str, Any]]]:
    """Split Milvus rows into slices whose UTF-8 JSON array size stays <= max_bytes."""
    if not rows:
        return []
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_bytes = 2  # JSON array brackets "[]"

    for row in rows:
        row_bytes = len(json.dumps(row, ensure_ascii=False).encode("utf-8"))
        extra = row_bytes + (1 if current else 0)  # comma separator when appending
        if current and current_bytes + extra > max_bytes:
            batches.append(current)
            current = [row]
            current_bytes = 2 + row_bytes
        else:
            current.append(row)
            current_bytes += extra

    if current:
        batches.append(current)
    return batches


async def _embed_texts_throttled(
    rag: Any,
    texts: list[str],
    batch_size: int,
    pause_ms: int,
) -> np.ndarray:
    """Embed texts in throttled batches using the same call and retries as rebuild_legal_chunks."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    parts: list[np.ndarray] = []
    pause_secs = max(0, pause_ms) / 1000.0
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        batch_texts = texts[start : start + batch_size]
        vec_batch: np.ndarray | None = None
        for attempt in range(5):
            try:
                vec_batch = np.asarray(
                    await rag.embedding_func(batch_texts), dtype=np.float32
                )
                break
            except Exception as exc:
                if attempt == 4:
                    raise
                logger.warning(
                    "Embedding batch retry attempt=%s error=%s", attempt + 1, exc
                )
                await asyncio.sleep(10 * (attempt + 1))
        assert vec_batch is not None
        parts.append(vec_batch)
        if pause_secs > 0 and batch_idx + 1 < total_batches:
            await asyncio.sleep(pause_secs)

    return np.concatenate(parts)


async def select_candidates(args: argparse.Namespace) -> None:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    conn = await _pg()
    try:
        await conn.execute("SET statement_timeout = '1800s'")
        bounds = await conn.fetchrow(
            """
            SELECT MIN(id) AS min_id, MAX(id) AS max_id
            FROM tbl_legal_document
            WHERE process_status = 'PROCESSED'
              AND COALESCE(language, '') <> 'EN'
              AND content_path IS NOT NULL
              AND workspace_id IS NOT NULL
            """
        )
        if not bounds or bounds["min_id"] is None or bounds["max_id"] is None:
            out_path.write_text("", encoding="utf-8")
            print("No eligible PROCESSED non-EN legal documents found.", flush=True)
            return

        min_id, max_id = int(bounds["min_id"]), int(bounds["max_id"])
        counts = {
            "chuong_pl": 0,
            "phu_luc_text": 0,
            "bad_part": 0,
            "long_segment": 0,
        }
        candidate_ids: list[int] = []
        t0 = time.time()

        for lo in range(min_id, max_id + 1, SELECT_RANGE_STEP):
            hi = lo + SELECT_RANGE_STEP
            rows = await conn.fetch(SELECT_CANDIDATES_RANGE_SQL, lo, hi)
            for r in rows:
                candidate_ids.append(int(r["doc_id"]))
                if r["hit_chuong_pl"]:
                    counts["chuong_pl"] += 1
                if r["hit_phu_luc_text"]:
                    counts["phu_luc_text"] += 1
                if r["hit_bad_part"]:
                    counts["bad_part"] += 1
                if r["hit_long_segment"]:
                    counts["long_segment"] += 1
            print(
                f"scanned range=[{lo}, {hi}) cumulative_candidates={len(candidate_ids)} "
                f"secs={time.time() - t0:.1f}",
                flush=True,
            )
    finally:
        await conn.close()

    candidate_ids.sort()
    out_path.write_text(
        "".join(f"{doc_id}\n" for doc_id in candidate_ids), encoding="utf-8"
    )
    print(
        f"SELECT DONE total={len(candidate_ids)} "
        f"chuong_pl={counts['chuong_pl']} "
        f"phu_luc_text={counts['phu_luc_text']} "
        f"bad_part={counts['bad_part']} "
        f"long_segment={counts['long_segment']} "
        f"out={out_path}",
        flush=True,
    )


def _load_doc_ids(path: Path) -> list[int]:
    ids: list[int] = []
    seen: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#"):
            continue
        doc_id = int(raw.split()[0])
        if doc_id not in seen:
            seen.add(doc_id)
            ids.append(doc_id)
    return ids


async def run_diff(args: argparse.Namespace) -> None:
    state_dir = STATE_BASE_DIR / f"appx-{args.tag}"
    state_dir.mkdir(parents=True, exist_ok=True)
    done_file = state_dir / "done.txt"
    changes_file = state_dir / "changes.jsonl"
    added_file = state_dir / "added_chunks.jsonl"
    failed_file = state_dir / "failed.tsv"

    done_ids = (
        {int(line.strip()) for line in done_file.read_text(encoding="utf-8").splitlines() if line.strip()}
        if done_file.exists()
        else set()
    )
    all_ids = _load_doc_ids(Path(args.doc_ids_file))
    todo = [doc_id for doc_id in all_ids if doc_id not in done_ids]
    if args.limit is not None and args.limit > 0:
        todo = todo[: args.limit]

    print(
        f"RUN START tag={args.tag} dry_run={args.dry_run} total_file={len(all_ids)} "
        f"already_done={len(done_ids)} todo={len(todo)} state_dir={state_dir}",
        flush=True,
    )

    context = _CaptureContext()
    conn = await _pg()
    milvus_client = None if args.dry_run else _milvus()

    processed = 0
    changed_docs = 0
    unchanged_docs = 0
    failed_docs = 0
    total_added = 0
    total_shared_owned = 0
    total_stale = 0
    total_kept_changed = 0
    run_start = time.time()

    try:
        for doc_id in todo:
            t0 = time.time()
            try:
                doc_row = await conn.fetchrow(DOC_SELECT_SQL, doc_id)
                if doc_row is None:
                    raise ValueError(f"Legal document not found: {doc_id}")
                doc = dict(doc_row)
                if not doc.get("content_path") or not doc.get("workspace_id"):
                    raise ValueError(
                        f"Missing content_path or workspace_id for doc_id={doc_id}"
                    )

                new_chunks = await capture_chunks(context, doc, args.tag)
                shared_ids = await _shared_ids(conn, doc_id, new_chunks)
                new_chunks = scope_shared_legal_chunks(
                    new_chunks, shared_ids, _scoping_event(doc)
                )
                old_rows = await conn.fetch(
                    "SELECT id, order_index, parent_section "
                    "FROM tbl_lightrag_document_chunk "
                    "WHERE legal_document_id = $1",
                    doc_id,
                )
                diff = classify_chunk_diff(old_rows, new_chunks)

                if diff.added:
                    owner_rows = await conn.fetch(
                        "SELECT id::text, legal_document_id "
                        "FROM tbl_lightrag_document_chunk "
                        "WHERE id = ANY($1::uuid[])",
                        [cid.removeprefix("chunk-") for cid in diff.added],
                    )
                    owners = {
                        row["id"]: row["legal_document_id"] for row in owner_rows
                    }
                    added_to_write, shared_owned = split_shared_owned(
                        diff.added, owners, doc_id
                    )
                else:
                    added_to_write, shared_owned = [], []

                total_shared_owned += len(shared_owned)
                has_writes = bool(added_to_write or diff.kept_changed or diff.stale)

                if has_writes:
                    changed_docs += 1
                    total_added += len(added_to_write)
                    total_stale += len(diff.stale)
                    total_kept_changed += len(diff.kept_changed)

                    if not args.dry_run:
                        real_rag = context._rags[doc["workspace_id"]]
                        await real_rag.initialize_storages(
                            profile=StageName.CHUNK_EMBEDDING
                        )
                        upsert_ids = added_to_write + diff.kept_changed
                        if upsert_ids:
                            await real_rag.text_chunks.upsert(
                                {cid: new_chunks[cid] for cid in upsert_ids}
                            )
                            await conn.execute(
                                "UPDATE tbl_lightrag_document_chunk "
                                "SET legal_document_id = $1, update_time = NOW() "
                                "WHERE id = ANY($2::uuid[]) AND legal_document_id IS NULL",
                                doc_id,
                                [cid.removeprefix("chunk-") for cid in upsert_ids],
                            )
                            texts = [
                                clean_for_embedding(new_chunks[cid]["content"])
                                for cid in upsert_ids
                            ]
                            vectors = await _embed_texts_throttled(
                                real_rag,
                                texts,
                                batch_size=args.embed_batch,
                                pause_ms=args.pause_ms,
                            )
                            vdb = real_rag.chunks_vdb
                            milvus_workspace = vdb.workspace
                            meta_fields = set(vdb.meta_fields)
                            now = int(time.time())
                            rows = [
                                build_milvus_row(
                                    cid,
                                    new_chunks[cid],
                                    milvus_workspace,
                                    meta_fields,
                                    vectors[i].tolist(),
                                    now,
                                )
                                for i, cid in enumerate(upsert_ids)
                            ]
                            assert milvus_client is not None
                            for row_batch in slice_rows_by_json_bytes(
                                rows, MAX_MILVUS_UPSERT_BYTES
                            ):
                                await asyncio.to_thread(
                                    milvus_client.upsert,
                                    collection_name=SOURCE_COLLECTION,
                                    data=row_batch,
                                )
                        await _detach_stale_legal_chunks(
                            real_rag, doc["id"], list(new_chunks)
                        )
                else:
                    unchanged_docs += 1

                record = {
                    "doc_id": doc_id,
                    "workspace_id": doc["workspace_id"],
                    "old": len(old_rows),
                    "new": len(new_chunks),
                    "added": len(added_to_write),
                    "shared_owned": len(shared_owned),
                    "stale": len(diff.stale),
                    "kept_changed": len(diff.kept_changed),
                    "unchanged": len(diff.unchanged),
                    "secs": round(time.time() - t0, 2),
                }
                with changes_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                if added_to_write:
                    with added_file.open("a", encoding="utf-8") as fh:
                        for cid in added_to_write:
                            fh.write(
                                json.dumps(
                                    {
                                        "doc_id": doc_id,
                                        "workspace_id": doc["workspace_id"],
                                        "chunk_id": cid,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                with done_file.open("a", encoding="utf-8") as fh:
                    fh.write(f"{doc_id}\n")

                processed += 1
                if args.dry_run:
                    print(json.dumps(record, ensure_ascii=False), flush=True)
                if processed % 50 == 0:
                    elapsed = max(time.time() - run_start, 1e-6)
                    print(
                        f"progress={processed}/{len(todo)} docs_per_s={processed / elapsed:.2f} "
                        f"changed={changed_docs} unchanged={unchanged_docs} failed={failed_docs} "
                        f"added={total_added} shared_owned={total_shared_owned} "
                        f"stale={total_stale} kept_changed={total_kept_changed}",
                        flush=True,
                    )
            except Exception as exc:
                failed_docs += 1
                logger.exception("Failed to re-chunk doc_id=%s", doc_id)
                with failed_file.open("a", encoding="utf-8") as fh:
                    fh.write(f"{doc_id}\t{type(exc).__name__}: {str(exc)[:200]}\n")
    finally:
        await conn.close()
        await close_cached_rag_instances()

    elapsed = max(time.time() - run_start, 1e-6)
    print(
        f"RUN DONE tag={args.tag} dry_run={args.dry_run} processed={processed} "
        f"changed={changed_docs} unchanged={unchanged_docs} failed={failed_docs} "
        f"added={total_added} shared_owned={total_shared_owned} "
        f"stale={total_stale} kept_changed={total_kept_changed} "
        f"secs={elapsed:.1f} docs_per_s={processed / elapsed:.2f}",
        flush=True,
    )


def _scoping_event(doc: Mapping[str, Any]) -> PipelineStageEvent:
    return PipelineStageEvent(
        run_id=str(doc["id"]), workspace_id=doc["workspace_id"], doc_id=str(doc["id"]),
        doc_type="legal", stage=StageName.CHUNKING,
    )


async def _shared_ids(conn: Any, doc_id: int, chunks: Iterable[str]) -> set[str]:
    rows = await conn.fetch(
        SHARED_LEGAL_CHUNKS_SQL, [cid.removeprefix("chunk-") for cid in chunks], doc_id
    )
    return {str(row["id"]) for row in rows}


def _plain_text(content: str) -> str:
    return " ".join(clean_for_embedding(content).split()).lower()


def plan_shared_backfill(
    new_chunks: Mapping[str, Mapping[str, Any]],
    shared_ids: set[str],
    old_rows: Iterable[Mapping[str, Any]],
    event: PipelineStageEvent,
) -> tuple[dict[str, tuple[str, dict[str, Any]]], dict[str, int], int]:
    """Decide what a document lost to documents that repeat its text.

    Returns (missing, reorder, covered): ``missing`` maps the document's own chunk id to
    (twin chunk id, chunk) for shared chunks it has no copy of; ``reorder`` holds the
    positions another document overwrote; ``covered`` counts shared chunks whose text the
    document already stores, split differently by an earlier chunker.
    """
    old = {_normalize_chunk_id(row["id"]): row for row in old_rows}
    stored_text = " ".join(
        _plain_text(row["content"])
        for row in sorted(old.values(), key=lambda row: row["order_index"] or 0)
    )
    scoped = scope_shared_legal_chunks(dict(new_chunks), shared_ids, event)
    taken = {row["order_index"] for row in old.values()}
    free = [i for i in range(max(taken, default=-1) + 1) if i not in taken]

    missing: dict[str, tuple[str, dict[str, Any]]] = {}
    covered = 0
    for twin, own in zip(new_chunks, scoped):
        if own == twin or own in old:
            continue
        chunk = dict(new_chunks[twin])
        if _plain_text(chunk["content"]) in stored_text:
            covered += 1
            continue
        order = chunk["chunk_order_index"]
        if order in taken and free:
            order = min(free, key=lambda i: abs(i - order))
        if order in free:
            free.remove(order)
        taken.add(order)
        missing[own] = (twin, {**chunk, "chunk_order_index": order})

    reorder: dict[str, int] = {}
    # Positions are comparable only when the current chunker still cuts the document the same way
    if set(old) <= set(scoped) and set(scoped) - set(old) <= set(missing):
        reorder = {
            cid: chunk["chunk_order_index"]
            for cid, chunk in scoped.items()
            if cid in old and old[cid]["order_index"] != chunk["chunk_order_index"]
        }
        if reorder:
            missing = {
                own: (twin, {**chunk, "chunk_order_index": new_chunks[twin]["chunk_order_index"]})
                for own, (twin, chunk) in missing.items()
            }
    return missing, reorder, covered


async def _write_shared_backfill(
    rag: Any,
    conn: Any,
    milvus_client: Any,
    vector_field: str,
    missing: Mapping[str, tuple[str, dict[str, Any]]],
    reorder: Mapping[str, int],
) -> None:
    if missing:
        twins = [twin for twin, _ in missing.values()]
        found = await asyncio.to_thread(
            milvus_client.get, SOURCE_COLLECTION, ids=twins, output_fields=["id", vector_field]
        )
        # Same text, same vector: nothing has to be embedded again
        vectors = {row["id"]: row[vector_field] for row in found}
        without = sorted({twin for twin in twins if twin not in vectors})
        if without:
            raise ValueError(f"No vector for shared chunks {without[:3]} ({len(without)})")
        await rag.text_chunks.upsert({own: chunk for own, (_, chunk) in missing.items()})
        pairs = (
            [own.removeprefix("chunk-") for own in missing],
            [twin.removeprefix("chunk-") for twin in twins],
        )
        for table, column in (("tbl_chunk_entity", "entity_id"), ("tbl_chunk_relation", "relation_id")):
            await conn.execute(
                f"INSERT INTO {table} (chunk_id, {column}) SELECT p.own, t.{column} "
                f"FROM unnest($1::uuid[], $2::uuid[]) AS p(own, twin) JOIN {table} t ON t.chunk_id = p.twin "
                "ON CONFLICT DO NOTHING",
                *pairs,
            )
        vdb = rag.chunks_vdb
        now = int(time.time())
        rows = [
            build_milvus_row(
                own, chunk, vdb.workspace, set(vdb.meta_fields), list(vectors[twin]), now
            )
            for own, (twin, chunk) in missing.items()
        ]
        for batch in slice_rows_by_json_bytes(rows, MAX_MILVUS_UPSERT_BYTES):
            await asyncio.to_thread(
                milvus_client.upsert, collection_name=SOURCE_COLLECTION, data=batch
            )
    if reorder:
        await conn.executemany(
            "UPDATE tbl_lightrag_document_chunk SET order_index = $2, update_time = NOW() WHERE id = $1::uuid",
            [(cid.removeprefix("chunk-"), order) for cid, order in reorder.items()],
        )


async def backfill_shared(args: argparse.Namespace) -> None:
    """Add only the chunks a document lost to another one with the same text."""
    state_dir = STATE_BASE_DIR / f"shared-{args.tag}"
    state_dir.mkdir(parents=True, exist_ok=True)
    done_file, changes_file = state_dir / "done.txt", state_dir / "changes.jsonl"
    done = set(_load_doc_ids(done_file)) if done_file.exists() else set()
    todo = [doc_id for doc_id in _load_doc_ids(Path(args.doc_ids_file)) if doc_id not in done]
    context, conn, milvus_client = _CaptureContext(), await _pg(), _milvus()
    vector_field = _detect_vector_field(milvus_client, SOURCE_COLLECTION)
    totals: dict[str, int] = defaultdict(int)
    started = time.time()
    try:
        for doc_id in todo:
            try:
                doc = dict(await conn.fetchrow(DOC_SELECT_SQL, doc_id))
                new_chunks = await capture_chunks(context, doc, args.tag)
                old_rows = await conn.fetch(
                    "SELECT id, order_index, content FROM tbl_lightrag_document_chunk "
                    "WHERE legal_document_id = $1",
                    doc_id,
                )
                shared_ids = await _shared_ids(conn, doc_id, new_chunks)
                missing, reorder, covered = plan_shared_backfill(
                    new_chunks, shared_ids, old_rows, _scoping_event(doc)
                )
                if (missing or reorder) and not args.dry_run:
                    rag = context._rags[doc["workspace_id"]]
                    await rag.initialize_storages(profile=StageName.CHUNK_EMBEDDING)
                    await _write_shared_backfill(
                        rag, conn, milvus_client, vector_field, missing, reorder
                    )
                    await mirror_legal_document(doc_id)
                record = {
                    "doc_id": doc_id, "stored": len(old_rows), "missing": len(missing),
                    "reorder": len(reorder), "covered": covered,
                    "added": {own: twin for own, (twin, _) in missing.items()},
                    "order_before": {
                        cid: row["order_index"] for row in old_rows
                        if (cid := _normalize_chunk_id(row["id"])) in reorder
                    },
                }
                with changes_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record) + "\n")
                with done_file.open("a", encoding="utf-8") as fh:
                    fh.write(f"{doc_id}\n")
                totals["docs"] += 1
                totals["changed"] += bool(missing or reorder)
                for key in ("missing", "reorder", "covered"):
                    totals[key] += record[key]
            except Exception as exc:
                totals["failed"] += 1
                logger.exception("Failed to backfill doc_id=%s", doc_id)
                with (state_dir / "failed.tsv").open("a", encoding="utf-8") as fh:
                    fh.write(f"{doc_id}\t{type(exc).__name__}: {str(exc)[:200]}\n")
    finally:
        await conn.close()
        await close_cached_rag_instances()
    print(
        f"BACKFILL DONE tag={args.tag} dry_run={args.dry_run} {dict(totals)} "
        f"secs={time.time() - started:.0f}",
        flush=True,
    )


def _detect_vector_field(milvus_client: Any, collection_name: str) -> str:
    desc = milvus_client.describe_collection(collection_name)
    for field in desc.get("fields", []):
        ftype = str(field.get("type", "")).upper()
        fname = str(field.get("name", ""))
        if "VECTOR" in ftype or fname in ("vector", "embedding"):
            return fname
    return "vector"


async def repair_shared(args: argparse.Namespace) -> None:
    state_dir = Path(args.state_dir)
    added_file = state_dir / "added_chunks.jsonl"
    if not added_file.exists():
        raise FileNotFoundError(f"Missing added_chunks.jsonl in {state_dir}")

    entries: list[dict[str, Any]] = []
    for line in added_file.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if raw:
            entries.append(json.loads(raw))

    if not entries:
        print(f"REPAIR DONE dry_run={args.dry_run} entries=0 mismatched=0", flush=True)
        return

    conn = await _pg()
    context = _CaptureContext()
    milvus_client = _milvus()

    try:
        unique_bare_ids = sorted(
            {_normalize_chunk_id(e["chunk_id"]).removeprefix("chunk-") for e in entries}
        )
        pg_owners: dict[str, int | None] = {}
        for start in range(0, len(unique_bare_ids), 5000):
            batch_ids = unique_bare_ids[start : start + 5000]
            rows = await conn.fetch(
                "SELECT id::text, legal_document_id "
                "FROM tbl_lightrag_document_chunk "
                "WHERE id = ANY($1::uuid[])",
                batch_ids,
            )
            for r in rows:
                pg_owners[_normalize_chunk_id(r["id"])] = r["legal_document_id"]

        # Map each mismatched chunk id to (rechunked_doc_id, pg_owner_doc_id).
        mismatched_by_owner: dict[int, list[tuple[str, int]]] = defaultdict(list)
        mismatched_keys: set[tuple[int, str]] = set()
        seen_cids: set[str] = set()
        for e in entries:
            cid = _normalize_chunk_id(e["chunk_id"])
            rec_doc_id = int(e["doc_id"])
            owner_doc_id = pg_owners.get(cid)
            if owner_doc_id is not None and int(owner_doc_id) != rec_doc_id:
                mismatched_keys.add((rec_doc_id, cid))
                if cid not in seen_cids:
                    seen_cids.add(cid)
                    mismatched_by_owner[int(owner_doc_id)].append((cid, rec_doc_id))

        total_mismatched = len(seen_cids)
        print(
            f"REPAIR START state_dir={state_dir} dry_run={args.dry_run} "
            f"entries={len(entries)} mismatched={total_mismatched} "
            f"owner_docs={len(mismatched_by_owner)}",
            flush=True,
        )
        if total_mismatched == 0:
            print(
                f"REPAIR DONE dry_run={args.dry_run} mismatched=0 repaired=0 "
                f"skipped=0 removed_from_added=0",
                flush=True,
            )
            return

        vector_field = _detect_vector_field(milvus_client, SOURCE_COLLECTION)
        all_mismatched_cids = sorted(seen_cids)
        milvus_by_id: dict[str, dict[str, Any]] = {}
        for start in range(0, len(all_mismatched_cids), 200):
            batch_cids = all_mismatched_cids[start : start + 200]
            expr = "id in [" + ", ".join(f'"{c}"' for c in batch_cids) + "]"
            mrows = await asyncio.to_thread(
                milvus_client.query,
                collection_name=SOURCE_COLLECTION,
                filter=expr,
                output_fields=["id", "workspace_id", vector_field],
            )
            for mr in mrows:
                milvus_by_id[str(mr["id"])] = mr

        rows_to_upsert: list[dict[str, Any]] = []
        repaired = 0
        skipped = 0
        now = int(time.time())

        for owner_doc_id, items in sorted(mismatched_by_owner.items()):
            owner_row = await conn.fetchrow(DOC_SELECT_SQL, owner_doc_id)
            if owner_row is None:
                logger.warning(
                    "Owner doc not found in PG owner_doc=%s chunks=%s; skipping",
                    owner_doc_id,
                    len(items),
                )
                skipped += len(items)
                continue
            owner_doc = dict(owner_row)
            if not owner_doc.get("content_path") or not owner_doc.get("workspace_id"):
                logger.warning(
                    "Owner doc missing content_path or workspace_id owner_doc=%s; skipping",
                    owner_doc_id,
                )
                skipped += len(items)
                continue

            owner_chunks = await capture_chunks(context, owner_doc, "repair-shared")
            real_rag = context._rags[owner_doc["workspace_id"]]
            vdb = real_rag.chunks_vdb
            owner_milvus_workspace = vdb.workspace
            meta_fields = set(vdb.meta_fields)

            for cid, rechunked_doc_id in items:
                owner_chunk = owner_chunks.get(cid)
                if owner_chunk is None:
                    logger.warning(
                        "Owner doc no longer produces chunk=%s owner_doc=%s rechunked_doc=%s; skipping",
                        cid,
                        owner_doc_id,
                        rechunked_doc_id,
                    )
                    skipped += 1
                    continue
                existing = milvus_by_id.get(cid)
                if not existing or existing.get(vector_field) is None:
                    logger.warning(
                        "Existing Milvus vector missing for chunk=%s owner_doc=%s; skipping",
                        cid,
                        owner_doc_id,
                    )
                    skipped += 1
                    continue

                ws_before = existing.get("workspace_id")
                ws_after = owner_milvus_workspace
                print(
                    f"chunk={cid} rechunked_doc={rechunked_doc_id} "
                    f"owner_doc={owner_doc_id} workspace={ws_before} -> {ws_after}",
                    flush=True,
                )
                rows_to_upsert.append(
                    build_milvus_row(
                        cid,
                        owner_chunk,
                        owner_milvus_workspace,
                        meta_fields,
                        list(existing[vector_field]),
                        now,
                    )
                )
                repaired += 1

        if not args.dry_run:
            for row_batch in slice_rows_by_json_bytes(
                rows_to_upsert, MAX_MILVUS_UPSERT_BYTES
            ):
                await asyncio.to_thread(
                    milvus_client.upsert,
                    collection_name=SOURCE_COLLECTION,
                    data=row_batch,
                )
            kept_entries = [
                e
                for e in entries
                if (int(e["doc_id"]), _normalize_chunk_id(e["chunk_id"]))
                not in mismatched_keys
            ]
            tmp_file = added_file.with_suffix(".jsonl.tmp")
            tmp_file.write_text(
                "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in kept_entries),
                encoding="utf-8",
            )
            os.replace(tmp_file, added_file)
            removed_count = len(entries) - len(kept_entries)
        else:
            removed_count = sum(
                1
                for e in entries
                if (int(e["doc_id"]), _normalize_chunk_id(e["chunk_id"]))
                in mismatched_keys
            )

        print(
            f"REPAIR DONE dry_run={args.dry_run} mismatched={total_mismatched} "
            f"repaired={repaired} skipped={skipped} removed_from_added={removed_count}",
            flush=True,
        )
    finally:
        await conn.close()
        await close_cached_rag_instances()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline diff-only legal document re-chunker"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_select = sub.add_parser(
        "select", help="Select candidate legal document IDs needing re-chunking"
    )
    p_select.add_argument(
        "--out",
        required=True,
        help="Output path for candidate doc IDs (one per line, ascending)",
    )

    p_run = sub.add_parser(
        "run", help="Re-chunk candidate documents writing only chunk diffs"
    )
    p_run.add_argument("--tag", required=True, help="Run tag (state dir appx-<tag>)")
    p_run.add_argument(
        "--doc-ids-file",
        required=True,
        help="File containing legal document IDs (one per line)",
    )
    p_run.add_argument(
        "--limit", type=int, default=None, help="Maximum pending documents to process"
    )
    p_run.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute diffs and log changes without writing PG or Milvus",
    )
    p_run.add_argument(
        "--embed-batch",
        type=int,
        default=64,
        help="Texts per embedding API call (default: 64)",
    )
    p_run.add_argument(
        "--pause-ms",
        type=int,
        default=200,
        help="Milliseconds to sleep between embedding batches (default: 200)",
    )

    p_shared = sub.add_parser(
        "backfill-shared",
        help="Add only the chunks documents lost to others repeating their text",
    )
    p_shared.add_argument("--tag", required=True, help="Run tag (state dir shared-<tag>)")
    p_shared.add_argument("--doc-ids-file", required=True, help="Legal document IDs, one per line")
    p_shared.add_argument("--dry-run", action="store_true", help="Record the plan without writing")

    p_repair = sub.add_parser(
        "repair-shared",
        help="Restore Milvus metadata for shared chunks owned by another PG doc",
    )
    p_repair.add_argument(
        "--state-dir",
        required=True,
        help="State directory containing added_chunks.jsonl",
    )
    p_repair.add_argument(
        "--dry-run",
        action="store_true",
        help="Show planned Milvus repairs without writing Milvus or rewriting added_chunks.jsonl",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args()
    if args.command == "select":
        asyncio.run(select_candidates(args))
    elif args.command == "run":
        asyncio.run(run_diff(args))
    elif args.command == "backfill-shared":
        asyncio.run(backfill_shared(args))
    elif args.command == "repair-shared":
        asyncio.run(repair_shared(args))


if __name__ == "__main__":
    main()
