from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag.kg.milvus_impl import MilvusVectorDBStorage, is_structural_legal_relation


@pytest.mark.parametrize(
    "keywords, expected",
    [
        ("MENTIONED_IN", True),
        ("HAS_ARTICLE", True),
        ("VAN_BAN_DUOC_CAN_CU", False),
        ("VAN_BAN_BI_THAY_THE,VAN_BAN_LIEN_QUAN_CUNG_NOI_DUNG", False),
        ("HAS_ARTICLE,VAN_BAN_DUOC_CAN_CU", False),
        ("#|HAS_CLAUSE", True),
        ("REGULATED_BY", False),
        ("#|REGULATED_BY", False),
        ("MENTIONED_IN,REGULATED_BY", False),
        ("CITES", False),
        ("", False),
        (None, False),
    ],
)
def test_is_structural_legal_relation(keywords, expected):
    assert is_structural_legal_relation(keywords) is expected


def _storage(final_namespace):
    storage = SimpleNamespace(
        workspace="ws_test",
        final_namespace=final_namespace,
        delete=AsyncMock(),
        _upsert_grpc=AsyncMock(return_value="ok"),
        _bulk_upsert_impl=AsyncMock(return_value="ok"),
    )
    storage._drop_structural_legal_relations = (
        lambda data: MilvusVectorDBStorage._drop_structural_legal_relations(storage, data)
    )
    return storage


def _rows():
    return {
        "rel-a": {"keywords": "MENTIONED_IN", "content": "a"},
        "rel-b": {"keywords": "REGULATED_BY", "content": "b"},
        "rel-c": {"keywords": "#|HAS_CLAUSE", "content": "c"},
        "rel-d": {"keywords": "VAN_BAN_DUOC_CAN_CU", "content": "d"},
    }


@pytest.mark.asyncio
async def test_upsert_skips_and_deletes_structural_legal_relations(monkeypatch):
    monkeypatch.setenv("MILVUS_BULK_INSERT_THRESHOLD", "0")
    storage = _storage("legal_relationships")
    await MilvusVectorDBStorage.upsert(storage, _rows())
    storage.delete.assert_awaited_once_with(["rel-a", "rel-c"])
    assert list(storage._upsert_grpc.await_args.args[0]) == ["rel-b", "rel-d"]


@pytest.mark.asyncio
async def test_bulk_upsert_with_only_structural_relations_writes_nothing():
    storage = _storage("legal_relationships")
    rows = {k: v for k, v in _rows().items() if k in ("rel-a", "rel-c")}
    assert await MilvusVectorDBStorage.bulk_upsert(storage, rows) is None
    storage._bulk_upsert_impl.assert_not_awaited()


@pytest.mark.asyncio
async def test_general_relationships_are_untouched(monkeypatch):
    monkeypatch.setenv("MILVUS_BULK_INSERT_THRESHOLD", "0")
    storage = _storage("general_relationships")
    await MilvusVectorDBStorage.upsert(storage, _rows())
    storage.delete.assert_not_awaited()
    assert len(storage._upsert_grpc.await_args.args[0]) == 4
