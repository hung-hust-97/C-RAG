import asyncio
import pytest
from aiokafka import TopicPartition

from kafka_worker import pipeline_main
from kafka_worker.pipeline_main import STAGE_TOPICS, _IdleSleepController
from lightrag.pipeline.models import StageName


@pytest.mark.asyncio
async def test_idle_sleep_controller_transitions_and_wakes() -> None:
    ctrl = _IdleSleepController(
        stage_name="chunking",
        sleep_after_seconds=60.0,
        sleep_interval_seconds=0.0,
        idle_poll_timeout_ms=10000,
        release_cache_after_seconds=300.0,
    )
    shutdown = asyncio.Event()
    released = False

    async def fake_release() -> None:
        nonlocal released
        released = True

    assert ctrl.poll_timeout_ms(1000) == 1000

    # First idle observation starts the timer
    await ctrl.observe_idle(shutdown, release_cache_fn=fake_release, now=100.0)
    assert not ctrl.sleeping
    assert not released

    # After 65s idle -> enters sleep mode, switches to long poll
    await ctrl.observe_idle(shutdown, release_cache_fn=fake_release, now=165.0)
    assert ctrl.sleeping
    assert ctrl.poll_timeout_ms(1000) == 10000
    assert not released

    # After 305s idle -> releases cached RAG instances once
    await ctrl.observe_idle(shutdown, release_cache_fn=fake_release, now=405.0)
    assert released
    assert ctrl.cache_released

    # Message arrives -> wakes up immediately
    ctrl.observe_active(now=410.0)
    assert not ctrl.sleeping
    assert not ctrl.cache_released
    assert ctrl.poll_timeout_ms(1000) == 1000



class _FakeConsumer:
    """getmany returns as soon as a record arrives, like AIOKafkaConsumer."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue = asyncio.Queue()
        self.polls = 0

    async def getmany(self, *, timeout_ms, max_records):
        self.polls += 1
        try:
            # Short empty polls, so that the worker goes idle within the test
            record = await asyncio.wait_for(self.queue.get(), timeout=0.02)
        except asyncio.TimeoutError:
            return {}
        return {TopicPartition(STAGE_TOPICS[StageName.CHUNKING]["general"], 0): [record]}


@pytest.mark.asyncio
async def test_idle_worker_picks_up_a_new_record_at_once(monkeypatch) -> None:
    monkeypatch.delenv("PIPELINE_IDLE_SLEEP_SECONDS", raising=False)
    monkeypatch.setenv("PIPELINE_IDLE_SLEEP_AFTER_SECONDS", "0.05")
    monkeypatch.setenv("PIPELINE_DOC_TYPE", "general")
    handled = asyncio.Event()

    async def fake_process(*args) -> None:
        handled.set()

    monkeypatch.setattr(pipeline_main, "_process_partition_in_parallel", fake_process)
    monkeypatch.setattr(pipeline_main, "_process_partition_sequentially", fake_process)
    consumer, shutdown = _FakeConsumer(), asyncio.Event()
    loop_task = asyncio.create_task(
        pipeline_main._consume_loop(consumer, StageName.CHUNKING, None, None, shutdown)
    )
    try:
        await asyncio.sleep(0.3)  # long enough to be in idle sleep mode
        consumer.queue.put_nowait(object())
        await asyncio.wait_for(handled.wait(), timeout=1)
    finally:
        shutdown.set()
        await asyncio.wait_for(loop_task, timeout=2)
