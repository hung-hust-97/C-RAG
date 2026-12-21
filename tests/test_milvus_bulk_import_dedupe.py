from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from lightrag.kg.milvus_impl import MilvusBulkImportPendingError, MilvusVectorDBStorage


class _FakeS3Client:
    def __init__(self, calls):
        self.calls = calls
        self.put_object = AsyncMock(side_effect=lambda **kw: calls.append(("put", kw["Key"])))
        self.delete_object = AsyncMock()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeSession:
    def __init__(self, s3_client):
        self._s3_client = s3_client

    def client(self, *args, **kwargs):
        return self._s3_client


class _FakeMilvusClient:
    def __init__(self, calls):
        self.calls = calls

    def delete(self, collection_name, filter):
        self.calls.append(("delete", collection_name, filter))
        return {"delete_count": 0}


def _fake_storage(calls):
    async def _embed(batch):
        return np.zeros((len(batch), 4), dtype=np.float32)

    client = _FakeMilvusClient(calls)
    return SimpleNamespace(
        workspace="ws_test",
        namespace="chunks",
        meta_fields={"content", "full_doc_id", "file_path"},
        _max_batch_size=32,
        embedding_func=_embed,
        _cleanup_expired_bulk_insert_objects=AsyncMock(),
        _connect_bulk_insert_alias=lambda alias: None,
        _milvus_call=lambda name, fn: fn(client),
        _do_bulk_insert=lambda **kwargs: calls.append(("import",)) or 123,
    )


def _rows(n=2):
    return {
        f"chunk-{i}": {"content": f"c{i}", "full_doc_id": "d", "file_path": "f", "doc_type": "general"}
        for i in range(n)
    }


@pytest.fixture
def s3_env(monkeypatch):
    monkeypatch.delenv("PIPELINE_DOC_TYPE", raising=False)
    # .env may raise the threshold above the 150 test rows; pin the default.
    monkeypatch.setenv("MILVUS_BULK_INSERT_THRESHOLD", "100")
    monkeypatch.setenv("S3_ENDPOINT_URL", "http://minio.local:9000")
    monkeypatch.setenv("S3_ACCESS_KEY", "test-key")
    monkeypatch.setenv("S3_SECRET_KEY", "test-secret")


async def _run_impl(storage, calls, state):
    with (
        patch("aioboto3.Session", return_value=_FakeSession(_FakeS3Client(calls))),
        patch("pymilvus.utility.get_bulk_insert_state", return_value=SimpleNamespace(state=state)),
        patch("pymilvus.connections.disconnect"),
    ):
        return await MilvusVectorDBStorage._bulk_upsert_impl(storage, _rows())


@pytest.mark.asyncio
async def test_existing_ids_are_deleted_before_the_import_is_started(s3_env):
    calls = []
    assert await _run_impl(_fake_storage(calls), calls, state=6) == 123

    kinds = [c[0] for c in calls]
    assert kinds.index("delete") < kinds.index("put") < kinds.index("import")
    _, collection, delete_filter = calls[kinds.index("delete")]
    assert collection == "general_chunks"
    assert delete_filter == 'id in ["chunk-0", "chunk-1"] and workspace_id == "ws_test"'


@pytest.mark.asyncio
async def test_unfinished_import_is_not_reported_as_a_plain_failure(s3_env, monkeypatch):
    monkeypatch.setenv("MILVUS_BULK_INSERT_WAIT_SECONDS", "1")
    calls = []
    with pytest.raises(MilvusBulkImportPendingError):
        await _run_impl(_fake_storage(calls), calls, state=1)


@pytest.mark.asyncio
async def test_failed_import_is_a_plain_failure(s3_env):
    calls = []
    with pytest.raises(RuntimeError) as exc:
        await _run_impl(_fake_storage(calls), calls, state=7)
    assert not isinstance(exc.value, MilvusBulkImportPendingError)


def _upsert_storage(error):
    return SimpleNamespace(
        workspace="ws_test",
        final_namespace="general_chunks",
        _bulk_upsert_impl=AsyncMock(side_effect=error),
        _upsert_grpc=AsyncMock(return_value="grpc"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["upsert", "bulk_upsert"])
async def test_pending_import_is_not_written_again_over_grpc(s3_env, method):
    storage = _upsert_storage(MilvusBulkImportPendingError("still running"))
    with pytest.raises(MilvusBulkImportPendingError):
        await getattr(MilvusVectorDBStorage, method)(storage, _rows(150))
    storage._upsert_grpc.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["upsert", "bulk_upsert"])
async def test_failed_import_still_falls_back_to_grpc(s3_env, method):
    storage = _upsert_storage(RuntimeError("import failed"))
    assert await getattr(MilvusVectorDBStorage, method)(storage, _rows(150)) == "grpc"
