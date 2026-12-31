"""A failed graph stage is retried by sweep_failed_stage_records only, which has an attempt limit."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kafka_worker import pipeline_sweeper


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sweep",
    [
        pipeline_sweeper.sweep_orphaned_documents,
        pipeline_sweeper.sweep_orphaned_kg_embedding_documents,
    ],
)
async def test_a_failed_stage_is_not_an_orphan(sweep):
    db = MagicMock()
    db.query = AsyncMock(return_value=[])
    with patch.object(pipeline_sweeper, "_get_db", AsyncMock(return_value=db)):
        await sweep()

    assert "status IN ('running', 'done', 'failed')" in db.query.await_args.args[0]
