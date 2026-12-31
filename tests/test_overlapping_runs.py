"""A late retry of an older run must not take a document's stage rows from a newer run."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kafka_worker import pipeline_main, pipeline_sweeper
from lightrag.pipeline.models import PipelineStageEvent, StageName

START = "2026-12-31T03:24:35+00:00"


def _event(**fields) -> PipelineStageEvent:
    return PipelineStageEvent(
        run_id="old", workspace_id="ws", doc_id="1", stage=StageName.CHUNKING, created_at=START, **fields
    )


def test_downstream_events_keep_the_start_of_their_run():
    embedding = _event().next_event(StageName.CHUNK_EMBEDDING)
    assert embedding.created_at != START
    assert embedding.run_started_at == START
    assert embedding.next_event(StageName.FINALIZE).run_started_at == START


@pytest.mark.parametrize(
    "rebuild", [pipeline_sweeper._event_from_stale_row, pipeline_sweeper._event_from_paused_row]
)
def test_a_retry_keeps_the_start_of_its_run(rebuild):
    row = {
        "run_id": "old", "workspace_id": "ws", "doc_id": "1", "stage": "chunking",
        "attempt": 1, "event_json": _event().model_dump(mode="json"),
    }
    first = rebuild(row)
    again = rebuild({**row, "event_json": first.model_dump(mode="json")})
    assert first.created_at != START
    assert first.run_started_at == again.run_started_at == START


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sweep",
    [pipeline_sweeper.sweep_orphaned_documents, pipeline_sweeper.sweep_orphaned_kg_embedding_documents],
)
async def test_a_recovered_orphan_keeps_the_start_of_its_run(sweep):
    row = {
        "run_id": "old", "workspace_id": "ws", "doc_id": "1", "run_started_at": START,
        "artifacts_json": [{"kind": "kg_vector_payload", "uri": "u"}],
    }
    db = MagicMock(execute=AsyncMock(), query=AsyncMock(return_value=[row]))
    publish = AsyncMock(return_value=1)
    with (
        patch.object(pipeline_sweeper, "_get_db", AsyncMock(return_value=db)),
        patch.object(pipeline_sweeper, "_publish_stage_events", publish),
    ):
        await sweep()

    assert [event.run_started_at for event in publish.await_args.args[0]] == [START]


@pytest.mark.asyncio
async def test_a_superseded_message_is_not_delivered_again():
    event = _event()
    runner = SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(status="superseded")))
    msg = SimpleNamespace(value=event.model_dump_json().encode(), topic="t", offset=0)
    assert await pipeline_main._handle_message(msg, StageName.CHUNKING, runner, AsyncMock())
