from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag.pipeline.models import PipelineStageEvent, StageName
from lightrag.pipeline.runner import StageExecutionContext, StageRunner


def _make_runner(finalize_done: bool) -> StageRunner:
    coordinator = SimpleNamespace(are_stages_complete=AsyncMock(return_value=finalize_done))
    rag = SimpleNamespace(
        doc_status=SimpleNamespace(get_by_id=AsyncMock(return_value={"status": "PROCESSED"}))
    )

    async def _get_rag(_ws, profile=None, *, storage_workspace_id=None):
        return rag

    context = StageExecutionContext(
        coordinator=coordinator, artifact_store=SimpleNamespace(), rag_factory=_get_rag
    )
    return StageRunner(handlers={}, context=context)


def _event(stage: StageName, force: bool, run_id: str = "42-rechunk-1") -> PipelineStageEvent:
    return PipelineStageEvent(
        run_id=run_id,
        workspace_id="31ce4fb5-8860-4b50-8f61-796c9e3dd09b",
        doc_id="42",
        doc_type="legal",
        stage=stage,
        metadata={"doc_type": "legal", "force_rechunk": force},
    )


@pytest.mark.parametrize("stage", [StageName.EXTRACTION, StageName.CHUNKING])
def test_forced_fresh_run_passes_on_processed_doc(stage: StageName):
    runner = _make_runner(finalize_done=False)
    assert asyncio.run(runner._document_already_terminal(_event(stage, force=True))) is False


@pytest.mark.parametrize("stage", [StageName.EXTRACTION, StageName.CHUNKING, StageName.CHUNK_EMBEDDING])
def test_unforced_stage_on_processed_doc_is_skipped(stage: StageName):
    runner = _make_runner(finalize_done=False)
    assert asyncio.run(runner._document_already_terminal(_event(stage, force=False, run_id="42"))) is True


def test_forced_flag_does_not_bypass_later_stages():
    runner = _make_runner(finalize_done=False)
    assert asyncio.run(runner._document_already_terminal(_event(StageName.CHUNK_EMBEDDING, force=True))) is True
