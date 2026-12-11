from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import lightrag.legal_document.stale_kg as stale_kg
from lightrag.pipeline.models import PipelineStageEvent, StageName
from lightrag.pipeline.stages.finalize import run_finalize_stage

WS = "aaaaaaaa-0000-0000-0000-000000000000"
CHUNK = "c0000000-0000-0000-0000-000000000001"
REL_STALE = "r0000000-0000-0000-0000-000000000001"
ENT_A, ENT_B, ENT_LINKED = "e-a", "e-b", "e-linked"


class _FakeConn:
    """Answers the cleanup statements in order and records them."""

    def __init__(self, deleted_relations, surviving_pairs=(), deleted_entities=()):
        self.sql: list[tuple[str, tuple]] = []
        self.events: list[str] = []
        self._answers = {
            "SELECT DISTINCT relation_type": [{"relation_type": "VAN_BAN_DUOC_CAN_CU"}],
            "DELETE FROM tbl_chunk_relation": [{"relation_id": REL_STALE}],
            "DELETE FROM tbl_chunk_entity": [{"entity_id": ENT_LINKED}],
            "DELETE FROM tbl_lightrag_relation": list(deleted_relations),
            "SELECT DISTINCT r.source_entity_id": list(surviving_pairs),
            "DELETE FROM tbl_lightrag_entity": list(deleted_entities),
        }

    @asynccontextmanager
    async def transaction(self):
        self.events.append("begin")
        try:
            yield
        except Exception:
            self.events.append("rollback")
            raise
        self.events.append("commit")

    async def fetch(self, sql, *params):
        self.sql.append((sql, params))
        for prefix, answer in self._answers.items():
            if sql.startswith(prefix):
                return answer
        raise AssertionError(f"unexpected SQL {sql[:60]}")


def _db(conn):
    async def _run_with_retry(operation):
        return await operation(conn)

    return SimpleNamespace(_run_with_retry=_run_with_retry)


def _relation_row(rid, src, tgt, src_name, tgt_name):
    return {"id": rid, "source_entity_id": src, "target_entity_id": tgt, "src": src_name, "tgt": tgt_name}


@pytest.fixture(autouse=True)
def _reset_cache(monkeypatch):
    monkeypatch.setattr(stale_kg, "_metadata_relation_types", None)


@pytest.fixture
def sinks(monkeypatch):
    calls = []
    monkeypatch.setattr(
        stale_kg, "_delete_graph_edges", AsyncMock(side_effect=lambda g, p: calls.append(("edges", sorted(p))))
    )
    monkeypatch.setattr(
        stale_kg,
        "_delete_graph_nodes",
        AsyncMock(side_effect=lambda g, n: calls.append(("nodes", sorted(n))) or len(n)),
    )
    monkeypatch.setattr(
        stale_kg, "_delete_vectors", AsyncMock(side_effect=lambda v, ids: calls.append((v, sorted(ids))))
    )
    return calls


async def _prune(conn, chunk_ids=(f"chunk-{CHUNK}",)):
    return await stale_kg.prune_detached_legal_chunk_kg(
        _db(conn), WS, list(chunk_ids), "graph", "rel_vdb", "ent_vdb"
    )


@pytest.mark.asyncio
async def test_unlinks_detached_chunks_and_deletes_only_what_they_alone_supported(sinks):
    conn = _FakeConn(
        deleted_relations=[_relation_row(REL_STALE, ENT_A, ENT_B, "A", "B")],
        deleted_entities=[{"id": ENT_A, "name": "A"}],
    )

    stats = await _prune(conn)

    assert stats == {"links": 2, "relations": 1, "graph_edge_pairs": 1, "entities": 1, "graph_nodes": 1}
    # Links are removed only for chunks that are still detached, in this workspace.
    unlink_sql, unlink_params = conn.sql[1]
    assert "dc.legal_document_id IS NULL AND dc.document_id IS NULL" in unlink_sql
    assert unlink_params == ([CHUNK], WS)
    # Relations: only unlinked ones, never metadata relations.
    rel_sql, rel_params = next(s for s in conn.sql if s[0].startswith("DELETE FROM tbl_lightrag_relation"))
    assert "NOT EXISTS (SELECT 1 FROM tbl_chunk_relation" in rel_sql
    assert "&& $2::text[]" in rel_sql
    assert rel_params == ([REL_STALE], ["VAN_BAN_DUOC_CAN_CU"])
    # Entities: the linked one plus both endpoints, kept unless unlinked and relation-less.
    ent_sql, ent_params = next(s for s in conn.sql if s[0].startswith("DELETE FROM tbl_lightrag_entity"))
    assert "NOT EXISTS (SELECT 1 FROM tbl_chunk_entity" in ent_sql
    assert "r.source_entity_id = e.id OR r.target_entity_id = e.id" in ent_sql
    assert ent_params == (sorted([ENT_A, ENT_B, ENT_LINKED]), WS)
    assert conn.events == ["begin", "commit"]
    assert sinks == [
        ("edges", [("A", "B")]),
        ("nodes", ["A"]),
        ("rel_vdb", [f"rel-{REL_STALE}"]),
        ("ent_vdb", [f"ent-{ENT_A}"]),
    ]


@pytest.mark.asyncio
async def test_graph_edge_is_kept_while_another_relation_joins_the_same_pair(sinks):
    conn = _FakeConn(
        deleted_relations=[_relation_row(REL_STALE, ENT_A, ENT_B, "A", "B")],
        surviving_pairs=[{"source_entity_id": ENT_B, "target_entity_id": ENT_A}],
    )

    stats = await _prune(conn)

    assert stats["relations"] == 1 and stats["graph_edge_pairs"] == 0
    assert ("edges", [("A", "B")]) not in sinks
    assert ("rel_vdb", [f"rel-{REL_STALE}"]) in sinks


@pytest.mark.asyncio
async def test_failure_outside_postgres_rolls_postgres_back(sinks, monkeypatch):
    monkeypatch.setattr(stale_kg, "_delete_vectors", AsyncMock(side_effect=RuntimeError("milvus down")))
    conn = _FakeConn(deleted_relations=[_relation_row(REL_STALE, ENT_A, ENT_B, "A", "B")])

    with pytest.raises(RuntimeError):
        await _prune(conn)

    assert conn.events == ["begin", "rollback"]


@pytest.mark.asyncio
async def test_nothing_to_do_without_chunks(sinks):
    conn = _FakeConn(deleted_relations=[])
    assert (await _prune(conn, chunk_ids=()))["links"] == 0
    assert conn.sql == []


def _finalize_event(doc_type, **metadata):
    return PipelineStageEvent(
        workspace_id=WS,
        doc_id="doc-1",
        run_id="run-1",
        stage=StageName.FINALIZE,
        metadata={"doc_type": doc_type, **metadata},
    )


def _finalize_context():
    context = MagicMock()
    context.producer = None
    context.artifact_store = AsyncMock()
    context.artifact_store.read_jsonl = AsyncMock(return_value=[{"chunk_id": CHUNK}])
    context.artifact_store.cleanup_run_artifacts = AsyncMock(return_value=0)
    return context


@pytest.mark.asyncio
async def test_legal_finalize_prunes_detached_chunks_before_cleaning_artifacts():
    context = _finalize_context()
    calls = []
    context.artifact_store.cleanup_run_artifacts.side_effect = lambda run_id: calls.append("cleanup") or 0
    rag = MagicMock()
    prune = AsyncMock(side_effect=lambda *a: calls.append(("prune", a[1], a[2])) or {})
    get_rag = AsyncMock(return_value=rag)

    with (
        patch("lightrag.pipeline.stages.finalize.get_rag_for_event", get_rag),
        patch("lightrag.pipeline.stages.finalize.prune_detached_legal_chunk_kg", prune),
    ):
        await run_finalize_stage(_finalize_event("legal", detached_chunks_artifact_uri="s3://x"), context)

    assert calls == [("prune", WS, [CHUNK]), "cleanup"]
    assert StageName.KG_EMBEDDING.value in [c.kwargs.get("profile") for c in get_rag.await_args_list]


@pytest.mark.asyncio
async def test_legal_finalize_skips_generations_runs_without_detached_chunks_and_survives_errors():
    context = _finalize_context()
    prune = AsyncMock(side_effect=RuntimeError("neo4j down"))
    generation = _finalize_event("legal", detached_chunks_artifact_uri="s3://x").model_copy(
        update={"generation_id": "gen-1", "storage_workspace_id": "ws-gen"}
    )

    with (
        patch("lightrag.pipeline.stages.finalize.get_rag_for_event", AsyncMock(return_value=MagicMock())),
        patch("lightrag.pipeline.stages.finalize.prune_detached_legal_chunk_kg", prune),
    ):
        await run_finalize_stage(_finalize_event("legal"), context)
        await run_finalize_stage(generation, context)
        prune.assert_not_awaited()
        result = await run_finalize_stage(
            _finalize_event("legal", detached_chunks_artifact_uri="s3://x"), context
        )

    assert result.message == "finalized doc_id=doc-1"
    context.artifact_store.cleanup_run_artifacts.assert_awaited_with("run-1")
