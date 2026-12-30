from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from lightrag.pipeline.lanes import graph_wrap_up_event
from lightrag.pipeline.models import PipelineStageEvent, StageName
from lightrag.pipeline.stages.finalize import (
    _delete_orphaned_stale_entities,
    run_finalize_stage,
)

KEPT = "11111111-1111-1111-1111-111111111111"
ORPHAN = "22222222-2222-2222-2222-222222222222"
URI = "s3://pipeline_tmp/run-1/chunking/doc-1.stale-entities.jsonl"


def _graph_wrap_up(**metadata):
    return graph_wrap_up_event(_event(**metadata))


def _event(doc_type="general", **metadata):
    return PipelineStageEvent(
        workspace_id="ws-1",
        doc_id="doc-1",
        run_id="run-1",
        stage=StageName.FINALIZE,
        metadata={"doc_type": doc_type, **metadata},
    )


def _context_and_rag(deleted_rows):
    context = MagicMock()
    context.producer = None
    context.artifact_store = AsyncMock()
    context.artifact_store.read_jsonl = AsyncMock(
        return_value=[{"entity_id": ORPHAN}, {"entity_id": KEPT}, {"entity_id": ORPHAN}]
    )
    context.artifact_store.cleanup_run_artifacts = AsyncMock(return_value=0)
    context.coordinator.get_stage_outputs = AsyncMock(return_value=[])
    rag = MagicMock()
    rag.doc_status.get_by_id = AsyncMock(return_value={"status": "PROCESSED"})
    rag.text_chunks.db.query = AsyncMock(return_value=deleted_rows)
    rag.text_chunks.db.execute = AsyncMock()
    rag.chunk_entity_relation_graph.remove_nodes = AsyncMock()
    rag.entities_vdb.delete = AsyncMock()
    rag.relationships_vdb.delete = AsyncMock()
    return context, rag


def _row(name, relation_ids=()):
    return {"id": ORPHAN, "name": name, "relation_ids": list(relation_ids)}


@pytest.mark.asyncio
async def test_orphaned_candidates_are_deleted_in_postgres_then_neo4j_and_milvus():
    deleted_row = _row("Phòng Nhân sự", ["rel-a", "rel-b"])
    context, rag = _context_and_rag([deleted_row])
    order = []
    rag.text_chunks.db.query.side_effect = lambda *a, **k: order.append("pg") or [deleted_row]
    rag.chunk_entity_relation_graph.remove_nodes.side_effect = (
        lambda names: order.append("neo4j")
    )
    rag.entities_vdb.delete.side_effect = lambda ids: order.append("milvus")

    with patch(
        "lightrag.pipeline.stages.finalize.get_rag_for_event",
        AsyncMock(return_value=rag),
    ):
        deleted = await _delete_orphaned_stale_entities(
            _event(stale_entities_artifact_uri=URI), context
        )

    assert deleted == 1
    context.artifact_store.read_jsonl.assert_awaited_once_with(URI)
    assert order == ["pg", "neo4j", "milvus"]
    delete_sql, delete_params = rag.text_chunks.db.query.await_args.args
    assert delete_sql.startswith("WITH gone AS (DELETE FROM tbl_lightrag_entity e")
    assert "RETURNING e.id, e.name" in delete_sql
    assert "tbl_chunk_entity" in delete_sql and "tbl_chunk_relation" in delete_sql
    assert delete_params == [[KEPT, ORPHAN]]
    rag.chunk_entity_relation_graph.remove_nodes.assert_awaited_once_with(["Phòng Nhân sự"])
    rag.entities_vdb.delete.assert_awaited_once_with([f"ent-{ORPHAN}"])
    rag.relationships_vdb.delete.assert_awaited_once_with(["rel-rel-a", "rel-rel-b"])


@pytest.mark.asyncio
async def test_relinked_candidates_and_relation_endpoints_are_kept():
    # Postgres deletes nothing when every candidate (or one of its relations) is linked.
    context, rag = _context_and_rag([])

    with patch(
        "lightrag.pipeline.stages.finalize.get_rag_for_event",
        AsyncMock(return_value=rag),
    ):
        assert await _delete_orphaned_stale_entities(
            _event(stale_entities_artifact_uri=URI), context
        ) == 0

    rag.chunk_entity_relation_graph.remove_nodes.assert_not_awaited()
    rag.entities_vdb.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_neo4j_is_untouched_when_postgres_refuses_the_delete():
    context, rag = _context_and_rag([])
    rag.text_chunks.db.query.side_effect = RuntimeError("violates foreign key constraint")

    with patch(
        "lightrag.pipeline.stages.finalize.get_rag_for_event",
        AsyncMock(return_value=rag),
    ):
        with pytest.raises(RuntimeError):
            await _delete_orphaned_stale_entities(
                _event(stale_entities_artifact_uri=URI), context
            )

    rag.chunk_entity_relation_graph.remove_nodes.assert_not_awaited()
    rag.entities_vdb.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_run_without_stale_chunks_or_in_a_generation_checks_nothing():
    context, _ = _context_and_rag([])
    generation_event = _event(stale_entities_artifact_uri=URI).model_copy(
        update={"generation_id": "gen-1", "storage_workspace_id": "ws-1-gen-1"}
    )

    assert await _delete_orphaned_stale_entities(_event(), context) == 0
    assert await _delete_orphaned_stale_entities(generation_event, context) == 0
    context.artifact_store.read_jsonl.assert_not_awaited()


@pytest.mark.asyncio
async def test_graph_wrap_up_sweeps_general_orphans_before_cleaning_artifacts():
    context, rag = _context_and_rag([_row("X")])
    rag.text_chunks.db.query.return_value = [_row("X")]
    calls = []
    context.artifact_store.read_jsonl.side_effect = (
        lambda uri: calls.append("read") or [{"entity_id": ORPHAN}]
    )
    context.artifact_store.cleanup_run_artifacts.side_effect = (
        lambda run_id: calls.append("cleanup") or 0
    )

    with patch(
        "lightrag.pipeline.stages.finalize.get_rag_for_event",
        AsyncMock(return_value=rag),
    ):
        await run_finalize_stage(_graph_wrap_up(stale_entities_artifact_uri=URI), context)

    assert calls == ["read", "cleanup"]
    rag.chunk_entity_relation_graph.remove_nodes.assert_awaited_once_with(["X"])


@pytest.mark.asyncio
async def test_finalize_skips_legal_docs_and_survives_cleanup_errors():
    context, rag = _context_and_rag([])

    with patch(
        "lightrag.pipeline.stages.finalize.get_rag_for_event",
        AsyncMock(return_value=rag),
    ):
        await run_finalize_stage(_event("legal", stale_entities_artifact_uri=URI), context)
        context.artifact_store.read_jsonl.assert_not_awaited()

        context.artifact_store.read_jsonl.side_effect = RuntimeError("s3 down")
        result = await run_finalize_stage(_graph_wrap_up(stale_entities_artifact_uri=URI), context)

    assert result.message == "graph lane finished doc_id=doc-1"
    context.artifact_store.cleanup_run_artifacts.assert_awaited_with("run-1")
