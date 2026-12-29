"""A legal document keeps the chunks whose text another legal document already has."""

from __future__ import annotations

import asyncio
import os
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest

from lightrag.kg.postgres_impl import PGKVStorage
from lightrag.namespace import NameSpace
from lightrag.pipeline.models import PipelineStageEvent, StageName
from lightrag.pipeline.stages import chunking
from lightrag.pipeline.stages.chunking import _compute_chunk_id, _scope_shared_legal_chunks
from scripts.rechunk_legal_diff import plan_shared_backfill

DSN = os.environ.get("LEGAL_SYNC_TEST_DSN")
WS = str(uuid.uuid4())


def event(doc_id=2):
    return PipelineStageEvent(run_id=str(doc_id), workspace_id=WS, doc_id=str(doc_id), doc_type="legal",
                              stage=StageName.CHUNKING, metadata={"legal_document_id": doc_id})


def ids(text, doc_id=2):
    """(content-only id, id scoped to the document)"""
    return tuple(_compute_chunk_id(text, event(doc_id), is_legal=legal) for legal in (True, False))


def bare(chunk_id):
    return chunk_id.removeprefix("chunk-")


def produced(*texts):
    return {ids(text)[0]: {"content": text, "chunk_order_index": i} for i, text in enumerate(texts)}


def stored(*rows):
    return [{"id": bare(chunk_id), "order_index": order, "content": text} for chunk_id, order, text in rows]


A, B, C = "Điều 1. Phạm vi", "Điều 2. Hiệu lực thi hành", "Điều 3. Tổ chức thực hiện"


def test_only_the_chunk_another_document_owns_gets_its_own_id():
    db = SimpleNamespace(query=AsyncMock(return_value=[{"id": uuid.UUID(bare(ids(B)[0]))}]))
    rag = SimpleNamespace(text_chunks=SimpleNamespace(db=db))
    scoped = asyncio.run(_scope_shared_legal_chunks(rag, 2, produced(A, B, C), event()))
    assert list(scoped) == [ids(A)[0], ids(B)[1], ids(C)[0]]
    assert scoped[ids(B)[1]]["content"] == B
    assert db.query.await_args.args[1] == [[bare(ids(t)[0]) for t in (A, B, C)], 2]
    assert ids(B, 2)[1] != ids(B, 3)[1]


def test_backfill_fills_the_hole_once():
    old = stored((ids(A)[0], 0, A), (ids(C)[0], 2, C))
    missing, reorder, covered = plan_shared_backfill(produced(A, B, C), {bare(ids(B)[0])}, old, event())
    assert {own: (twin, chunk["chunk_order_index"]) for own, (twin, chunk) in missing.items()} == {
        ids(B)[1]: (ids(B)[0], 1)}
    assert (reorder, covered) == ({}, 0)
    again = plan_shared_backfill(
        produced(A, B, C), {bare(ids(B)[0])}, old + stored((ids(B)[1], 1, B)), event())
    assert again == ({}, {}, 0)


def test_backfill_skips_text_an_older_chunker_stored_in_another_split():
    old = stored((ids("x")[0], 0, f"<p>{A}</p>"), (ids("y")[0], 2, f"<p>Khoản 5</p>  <p>{B.upper()}</p>"))
    missing, reorder, covered = plan_shared_backfill(produced(A, B), {bare(ids(B)[0])}, old, event())
    assert (missing, reorder, covered) == ({}, {}, 1)


def test_backfill_uses_the_free_position_when_the_document_was_cut_differently():
    old = stored((ids("x")[0], 0, "cũ 1"), (ids("y")[0], 1, "cũ 2"), (ids("z")[0], 3, "cũ 3"))
    missing, reorder, _ = plan_shared_backfill(produced(A, B, C), {bare(ids(B)[0])}, old, event())
    assert [chunk["chunk_order_index"] for _, chunk in missing.values()] == [2]
    assert reorder == {}


def test_position_overwritten_by_another_document_is_restored():
    old = stored((ids(A)[0], 0, A), (ids(B)[0], 40, B), (ids(C)[0], 2, C))
    assert plan_shared_backfill(produced(A, B, C), set(), old, event()) == ({}, {ids(B)[0]: 1}, 0)


def test_stage_stores_the_shared_chunk_and_recovers_one_taken_meanwhile(monkeypatch):
    owners = [[{"id": bare(ids(B)[0])}], [{"id": bare(ids(C)[0])}]]
    db = SimpleNamespace(query=AsyncMock(side_effect=owners), pool=None)
    text_chunks = SimpleNamespace(db=db, upsert=AsyncMock())
    status = SimpleNamespace(get_by_id=AsyncMock(return_value=None), upsert=AsyncMock(), db=None)
    rag = SimpleNamespace(text_chunks=text_chunks, doc_status=status, chunks_vdb=MagicMock())
    detach = AsyncMock(return_value=[])
    monkeypatch.setattr(chunking, "_detach_stale_legal_chunks", detach)
    monkeypatch.setattr(chunking, "_select_chunking_func", lambda *_a, **_k: None)
    monkeypatch.setattr(chunking, "_run_chunking_func", AsyncMock(return_value=[
        {"content": t, "tokens": 1, "chunk_order_index": i} for i, t in enumerate((A, B, C))]))
    monkeypatch.setattr(chunking, "_read_s3_text", AsyncMock(return_value="<p>x</p>"))
    artifacts = SimpleNamespace(
        write_jsonl=AsyncMock(return_value=chunking_artifact()), write_manifest=AsyncMock(return_value=chunking_artifact()))
    context = SimpleNamespace(artifact_store=artifacts, debug_sync=False, get_rag=AsyncMock(return_value=rag),
                              get_rag_for_event=AsyncMock(return_value=rag))
    e = event()
    e.metadata["content_path"] = "legal_docs/x/2/2.html"
    asyncio.run(chunking.run_chunking_stage(e, context))
    first, second = (call.args[0] for call in text_chunks.upsert.await_args_list)
    assert list(first) == [ids(A)[0], ids(B)[1], ids(C)[0]]
    assert list(second) == [ids(C)[1]]
    final = [ids(A)[0], ids(B)[1], ids(C)[1]]
    assert detach.await_args.args[2] == final
    assert next(iter(status.upsert.await_args.args[0].values()))["chunks_list"] == final


def chunking_artifact():
    from lightrag.pipeline.models import ArtifactRef
    return ArtifactRef(uri="memory://x", kind="chunks")


@pytest.mark.skipif(not DSN, reason="LEGAL_SYNC_TEST_DSN is not set")
def test_upsert_never_touches_a_row_another_document_owns():
    async def main():
        conn = await asyncpg.connect(DSN)
        try:
            await conn.execute("CREATE TEMP TABLE tbl_lightrag_document_chunk (id uuid PRIMARY KEY, tokens int, "
                               "order_index int, content text, parent_section text, create_time timestamp, "
                               "update_time timestamp, legal_document_id int)")
            storage = PGKVStorage.__new__(PGKVStorage)
            storage.namespace, storage.workspace, storage._max_batch_size = NameSpace.KV_STORE_TEXT_CHUNKS, WS, 100
            storage.db = SimpleNamespace(_run_with_retry=lambda operation: operation(conn))

            async def upsert(doc_id, order):
                await storage.upsert({ids(A)[0]: {"content": A, "tokens": 1, "chunk_order_index": order,
                                                  "legal_document_id": doc_id}})
                return tuple(await conn.fetchrow("SELECT legal_document_id, order_index FROM tbl_lightrag_document_chunk"))
            assert await upsert(1, 5) == (1, 5)
            assert await upsert(2, 9) == (1, 5)
            assert await upsert(1, 6) == (1, 6)
            await conn.execute("UPDATE tbl_lightrag_document_chunk SET legal_document_id = NULL")
            assert await upsert(2, 9) == (2, 9)
        finally:
            await conn.close()
    asyncio.run(main())
