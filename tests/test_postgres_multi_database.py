from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from kafka_worker import ingress
from lightrag.kg import postgres_impl
from lightrag.kg.postgres_impl import ClientManager, UnknownWorkspaceError

PROD_WS, DEV_WS, LEGAL_WS = (str(uuid.uuid4()) for _ in range(3))
ROWS = {"product": {PROD_WS, LEGAL_WS}, "dev": {DEV_WS, LEGAL_WS}}


class FakeDB:
    created: list[str] = []

    def __init__(self, config):
        self.database = config["database"]
        self.pool = MagicMock(close=AsyncMock())
        self.queries = 0
        FakeDB.created.append(self.database)

    async def initdb(self):
        pass

    async def query(self, _sql, params):
        self.queries += 1
        return {"found": 1} if str(params[0]) in ROWS[self.database] else None


@pytest.fixture(autouse=True)
def databases(monkeypatch):
    FakeDB.created = []
    monkeypatch.setattr(postgres_impl, "PostgreSQLDB", FakeDB)
    monkeypatch.setattr(ClientManager, "get_config", staticmethod(
        lambda: {"host": "h", "port": 1, "user": "u", "database": "product", "max_connections": 1}))
    monkeypatch.setattr(ClientManager, "_shared_instance", {"db": None, "ref_count": 0, "lock": asyncio.Lock()})
    monkeypatch.setattr(ClientManager, "_secondary_dbs", {})
    monkeypatch.setattr(ClientManager, "_secondary_lock", asyncio.Lock())
    monkeypatch.setattr(ClientManager, "_workspace_databases", {})
    monkeypatch.setenv("POSTGRES_SECONDARY_DATABASES", "dev")


def _database_of(workspace_id):
    async def run():
        return (await ClientManager.get_client_for_workspace(workspace_id)).database
    return asyncio.run(run())


def test_each_workspace_uses_its_own_database_and_shared_ones_use_home():
    assert _database_of(PROD_WS) == "product"
    assert _database_of(DEV_WS) == "dev"
    assert _database_of(LEGAL_WS) == "product"


def test_default_workspace_stays_home():
    assert _database_of("default") == "product"


def test_unknown_workspace_is_refused_and_not_cached():
    missing = str(uuid.uuid4())
    with pytest.raises(UnknownWorkspaceError):
        _database_of(missing)
    ROWS["dev"].add(missing)
    assert _database_of(missing) == "dev"


def test_without_secondary_databases_nothing_changes(monkeypatch):
    monkeypatch.delenv("POSTGRES_SECONDARY_DATABASES")
    assert _database_of(str(uuid.uuid4())) == "product"
    assert FakeDB.created == ["product"]
    assert ClientManager._shared_instance["db"].queries == 0


def test_coordination_client_stays_home_and_release_keeps_secondary_open():
    async def run():
        dev = await ClientManager.get_client_for_workspace(DEV_WS)
        await ClientManager.release_client(dev)
        dev.pool.close.assert_not_awaited()
        assert (await ClientManager.get_client()).database == "product"
        assert ClientManager._shared_instance["ref_count"] == 1
        await ClientManager.force_close_shared_pool()
        dev.pool.close.assert_awaited_once()
    asyncio.run(run())


def test_concurrent_lookups_open_one_pool_per_database():
    async def run():
        await asyncio.gather(*(ClientManager.get_client_for_workspace(DEV_WS) for _ in range(20)))
    asyncio.run(run())
    assert sorted(FakeDB.created) == ["dev", "product"]


def test_ingress_skips_event_of_unknown_workspace(monkeypatch):
    monkeypatch.setattr(ingress, "create_partition_allocator_from_env", lambda: MagicMock())
    monkeypatch.setattr(ingress, "create_coordinator_from_env", lambda: MagicMock())
    publish = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish)
    event = ingress.KmsEvent.model_validate({
        "documentId": str(uuid.uuid4()), "workspaceId": str(uuid.uuid4()),
        "documentName": "a.pdf", "status": "EXTRACTING"})
    asyncio.run(ingress.IngressAdapter().process_message(ingress.KMS_EXTRACTING_TOPIC, event))
    publish.assert_not_awaited()


def test_unreachable_secondary_does_not_block_home(monkeypatch):
    async def run():
        connecting = asyncio.Event()

        async def never_connects(self):
            if self.database == "dev":
                connecting.set()
                await asyncio.Event().wait()

        monkeypatch.setattr(FakeDB, "initdb", never_connects)
        stuck = asyncio.create_task(ClientManager.get_client_for_workspace(DEV_WS))
        await connecting.wait()
        home = await asyncio.wait_for(ClientManager.get_client_for_workspace(PROD_WS), 1)
        assert home.database == "product"
        stuck.cancel()

    asyncio.run(run())
