from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from lightrag.pipeline.stages.chunking import _delete_stale_general_chunks

DOC = "41b66b5a-316d-4de6-931a-b3ec098e0a5c"
OLD_A = "11111111-1111-1111-1111-111111111111"
OLD_B = "22222222-2222-2222-2222-222222222222"
ENTITY = "33333333-3333-3333-3333-333333333333"


def _rag(existing_ids, linked_entity_ids=()):
    rag = MagicMock()
    rag.text_chunks.db.query = AsyncMock(
        side_effect=[
            [{"id": uuid.UUID(i)} for i in existing_ids],
            [{"entity_id": uuid.UUID(i)} for i in linked_entity_ids],
        ]
    )
    rag.text_chunks.db.execute = AsyncMock()
    rag.chunks_vdb.delete = AsyncMock()
    return rag


@pytest.mark.asyncio
async def test_stale_general_chunks_are_deleted_links_first():
    rag = _rag([OLD_A, OLD_B], [ENTITY])

    stale_entity_ids = await _delete_stale_general_chunks(
        rag, DOC, [f"chunk-{OLD_B}", "chunk-new"]
    )

    assert stale_entity_ids == [ENTITY]
    entity_query = rag.text_chunks.db.query.await_args_list[1]
    assert "FROM tbl_chunk_entity" in entity_query.args[0]
    assert entity_query.args[1] == [[OLD_A]]
    sqls = [call.args[0] for call in rag.text_chunks.db.execute.await_args_list]
    assert "tbl_chunk_entity" in sqls[0] and "tbl_chunk_relation" in sqls[1]
    assert sqls[2].startswith("DELETE FROM tbl_lightrag_document_chunk")
    assert all(call.args[1][-1] == [OLD_A] for call in rag.text_chunks.db.execute.await_args_list)
    assert rag.text_chunks.db.execute.await_args_list[2].args[1][0] == uuid.UUID(DOC)
    rag.chunks_vdb.delete.assert_awaited_once_with([f"chunk-{OLD_A}"])


@pytest.mark.asyncio
async def test_first_chunking_of_a_general_document_deletes_nothing():
    rag = _rag([])

    assert await _delete_stale_general_chunks(rag, DOC, ["chunk-new"]) == []
    rag.text_chunks.db.execute.assert_not_awaited()
    rag.chunks_vdb.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_unchanged_general_document_keeps_its_chunks():
    rag = _rag([OLD_A])

    assert await _delete_stale_general_chunks(rag, DOC, [f"chunk-{OLD_A}"]) == []
    rag.text_chunks.db.execute.assert_not_awaited()
