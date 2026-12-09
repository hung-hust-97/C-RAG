from __future__ import annotations

import re
from unittest.mock import AsyncMock, MagicMock

import pytest

from lightrag.kg.postgres_impl import PGKVStorage
from lightrag.namespace import NameSpace


@pytest.mark.asyncio
async def test_legal_chunk_upsert_reattaches_detached_rows_only():
    mock_conn = AsyncMock()
    mock_db = MagicMock()

    async def fake_run_with_retry(fn):
        return await fn(mock_conn)

    mock_db._run_with_retry = AsyncMock(side_effect=fake_run_with_retry)
    storage = PGKVStorage(
        namespace=NameSpace.KV_STORE_TEXT_CHUNKS,
        workspace="00000000-0000-0000-0000-000000000001",
        global_config={},
        embedding_func=None,
        db=mock_db,
    )

    await storage.upsert(
        {
            "chunk-legal-1": {
                "legal_document_id": 42,
                "tokens": 10,
                "chunk_order_index": 0,
                "content": "<p>Điều 1. Phạm vi điều chỉnh</p>",
                "parent_section": "Điều 1. Phạm vi điều chỉnh",
            }
        }
    )

    sql, values = mock_conn.executemany.call_args_list[0].args
    update_clause = " ".join(sql.split("ON CONFLICT (id) DO UPDATE SET", 1)[1].split())
    # A detached row (legal_document_id NULL) is re-attached; an owned row keeps its owner.
    assert re.search(
        r"legal_document_id = COALESCE\( tbl_lightrag_document_chunk\.legal_document_id, EXCLUDED\.legal_document_id \)",
        update_clause,
    )
    assert "legal_document_id = EXCLUDED.legal_document_id" not in update_clause
    assert values[0][0] == 42
