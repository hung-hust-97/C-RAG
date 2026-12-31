from __future__ import annotations

import asyncio
import re
from unittest.mock import AsyncMock, MagicMock

from kafka_worker import ingress
from kafka_worker.models import KmsEvent


def _make_adapter(
    monkeypatch, run_finalized: bool = False, completed_stages: tuple = (), recorded_stages: tuple = ()
) -> ingress.IngressAdapter:
    monkeypatch.setattr(
        ingress, "create_partition_allocator_from_env", lambda: MagicMock()
    )
    coordinator = MagicMock()
    done = set(completed_stages) | ({"finalize"} if run_finalized else set())
    coordinator.are_stages_complete = AsyncMock(
        side_effect=lambda run_id, stages: all(str(getattr(s, "value", s)) in done for s in stages)
    )
    coordinator.has_any_stage_records = AsyncMock(
        side_effect=lambda run_id, stages: any(s.value in recorded_stages for s in stages)
    )
    monkeypatch.setattr(ingress, "create_coordinator_from_env", lambda: coordinator)
    monkeypatch.setattr(ingress, "pull_legal_document", AsyncMock())
    monkeypatch.delenv("PIPELINE_PAUSED_STAGES", raising=False)
    adapter = ingress.IngressAdapter()
    adapter.producer = MagicMock()
    return adapter


def test_terminal_without_force_rechunk_is_skipped(monkeypatch):
    adapter = _make_adapter(monkeypatch)
    monkeypatch.setattr(ingress, "is_terminal_status", AsyncMock(return_value=True))
    publish_mock = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish_mock)

    event = KmsEvent.model_validate(
        {
            "legalDocumentId": 42,
            "workspaceId": "ws-1",
            "documentName": "42.html",
            "status": "CHUNKING",
            "docType": "legal",
        }
    )
    asyncio.run(adapter.process_message("kms.doc.legal.chunking", event))
    publish_mock.assert_not_awaited()


def test_terminal_legal_chunking_with_force_rechunk_creates_fresh_run(monkeypatch):
    adapter = _make_adapter(monkeypatch)
    monkeypatch.setattr(ingress, "is_terminal_status", AsyncMock(return_value=True))
    publish_mock = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish_mock)

    event = KmsEvent.model_validate(
        {
            "legalDocumentId": 42,
            "workspaceId": "ws-1",
            "documentName": "42.html",
            "status": "CHUNKING",
            "docType": "legal",
            "forceRechunk": True,
        }
    )
    asyncio.run(adapter.process_message("kms.doc.legal.chunking", event))

    publish_mock.assert_awaited_once()
    pipeline_event = publish_mock.await_args.args[3]
    assert pipeline_event.doc_id == "42"
    assert re.match(r"^42-rechunk-\d+$", pipeline_event.run_id)
    assert pipeline_event.metadata["force_rechunk"] is True


def test_non_terminal_legal_chunking_with_force_rechunk_uses_doc_id(monkeypatch):
    adapter = _make_adapter(monkeypatch)
    monkeypatch.setattr(ingress, "is_terminal_status", AsyncMock(return_value=False))
    publish_mock = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish_mock)

    event = KmsEvent.model_validate(
        {
            "legalDocumentId": 42,
            "workspaceId": "ws-1",
            "documentName": "42.html",
            "status": "CHUNKING",
            "docType": "legal",
            "forceRechunk": True,
        }
    )
    asyncio.run(adapter.process_message("kms.doc.legal.chunking", event))

    publish_mock.assert_awaited_once()
    pipeline_event = publish_mock.await_args.args[3]
    assert pipeline_event.run_id == "42"
    assert pipeline_event.metadata["force_rechunk"] is False


def test_terminal_general_doc_with_force_rechunk_is_skipped(monkeypatch):
    adapter = _make_adapter(monkeypatch)
    monkeypatch.setattr(ingress, "is_terminal_status", AsyncMock(return_value=True))
    publish_mock = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish_mock)

    event = KmsEvent.model_validate(
        {
            "documentId": "doc-uuid-1",
            "workspaceId": "ws-1",
            "documentName": "report.pdf",
            "status": "CHUNKING",
            "docType": "general",
            "forceRechunk": True,
        }
    )
    asyncio.run(adapter.process_message("kms.doc.chunking", event))
    publish_mock.assert_not_awaited()


def _legal_event(**extra) -> KmsEvent:
    return KmsEvent.model_validate(
        {
            "legalDocumentId": 42,
            "workspaceId": "ws-1",
            "documentName": "42.html",
            "docType": "legal",
            **extra,
        }
    )


def test_redispatched_legal_chunking_after_finalized_run_creates_fresh_run(monkeypatch):
    # KMS commits CHUNKING before publishing, so the document is not terminal at ingress time.
    adapter = _make_adapter(monkeypatch, run_finalized=True)
    monkeypatch.setattr(ingress, "is_terminal_status", AsyncMock(return_value=False))
    publish_mock = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish_mock)

    event = _legal_event(status="CHUNKING", forceRechunk=True)
    asyncio.run(adapter.process_message("kms.doc.legal.chunking", event))

    publish_mock.assert_awaited_once()
    pipeline_event = publish_mock.await_args.args[3]
    assert re.match(r"^42-rechunk-\d+$", pipeline_event.run_id)
    assert pipeline_event.metadata["force_rechunk"] is True
    assert adapter.coordinator.are_stages_complete.await_args_list[0].args[0] == "42"


def test_redispatched_legal_extraction_after_finalized_run_creates_fresh_run(monkeypatch):
    adapter = _make_adapter(monkeypatch, run_finalized=True)
    monkeypatch.setattr(ingress, "is_terminal_status", AsyncMock(return_value=False))
    publish_mock = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish_mock)

    event = _legal_event(status="EXTRACTING")
    asyncio.run(adapter.process_message("kms.doc.legal.extracting", event))

    publish_mock.assert_awaited_once()
    pipeline_event = publish_mock.await_args.args[3]
    assert re.match(r"^42-rechunk-\d+$", pipeline_event.run_id)
    assert pipeline_event.metadata["force_rechunk"] is True


def test_redelivered_event_after_kms_processed_is_still_skipped(monkeypatch):
    # Once KMS has recorded the result, a Kafka redelivery of the old event must not start a new run.
    adapter = _make_adapter(monkeypatch, run_finalized=True)
    monkeypatch.setattr(ingress, "is_terminal_status", AsyncMock(return_value=True))
    publish_mock = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish_mock)

    asyncio.run(adapter.process_message("kms.doc.legal.extracting", _legal_event(status="EXTRACTING")))
    publish_mock.assert_not_awaited()


def _general_event(**extra) -> KmsEvent:
    return KmsEvent.model_validate(
        {
            "documentId": "doc-uuid-1",
            "workspaceId": "ws-1",
            "documentName": "report.pdf",
            "status": "CHUNKING",
            "docType": "general",
            **extra,
        }
    )


def test_redispatched_general_doc_after_finalized_run_creates_fresh_run(monkeypatch):
    adapter = _make_adapter(monkeypatch, run_finalized=True)
    monkeypatch.setattr(ingress, "is_terminal_status", AsyncMock(return_value=False))
    publish_mock = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish_mock)

    asyncio.run(adapter.process_message("kms.doc.chunking", _general_event()))

    publish_mock.assert_awaited_once()
    pipeline_event = publish_mock.await_args.args[3]
    assert pipeline_event.run_id.startswith("doc-uuid-1-rechunk-")
    assert pipeline_event.metadata["force_rechunk"] is True


def test_first_general_chunking_keeps_doc_id_run(monkeypatch):
    adapter = _make_adapter(monkeypatch, completed_stages=("extraction",))
    monkeypatch.setattr(ingress, "is_terminal_status", AsyncMock(return_value=False))
    publish_mock = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish_mock)

    asyncio.run(adapter.process_message("kms.doc.chunking", _general_event()))

    pipeline_event = publish_mock.await_args.args[3]
    assert pipeline_event.run_id == "doc-uuid-1"
    assert pipeline_event.metadata["force_rechunk"] is False


def test_finalized_check_failure_falls_back_to_doc_id_run(monkeypatch):
    adapter = _make_adapter(monkeypatch)
    adapter.coordinator.are_stages_complete = AsyncMock(side_effect=RuntimeError("db down"))
    monkeypatch.setattr(ingress, "is_terminal_status", AsyncMock(return_value=False))
    publish_mock = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish_mock)

    asyncio.run(adapter.process_message("kms.doc.legal.chunking", _legal_event(status="CHUNKING")))

    pipeline_event = publish_mock.await_args.args[3]
    assert pipeline_event.run_id == "42"
    assert pipeline_event.metadata["force_rechunk"] is False


def test_redispatched_legal_chunking_after_partial_run_creates_fresh_run(monkeypatch):
    # An older run stopped after chunking (never finalized): replaying chunking under run_id == doc_id
    # would be skipped as an already completed stage.
    adapter = _make_adapter(monkeypatch, completed_stages=("chunking", "chunk_embedding"))
    monkeypatch.setattr(ingress, "is_terminal_status", AsyncMock(return_value=False))
    publish_mock = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish_mock)

    asyncio.run(adapter.process_message("kms.doc.legal.chunking", _legal_event(status="CHUNKING", forceRechunk=True)))

    pipeline_event = publish_mock.await_args.args[3]
    assert re.match(r"^42-rechunk-\d+$", pipeline_event.run_id)
    assert pipeline_event.metadata["force_rechunk"] is True


def test_first_extraction_of_partially_run_doc_keeps_doc_id_run(monkeypatch):
    # Chunking ran earlier but extraction never did and nothing finalized: extraction can use run_id == doc_id.
    adapter = _make_adapter(monkeypatch, completed_stages=("chunking",))
    monkeypatch.setattr(ingress, "is_terminal_status", AsyncMock(return_value=False))
    publish_mock = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish_mock)

    asyncio.run(adapter.process_message("kms.doc.legal.extracting", _legal_event(status="EXTRACTING")))

    pipeline_event = publish_mock.await_args.args[3]
    assert pipeline_event.run_id == "42"
    assert pipeline_event.metadata["force_rechunk"] is False


def test_duplicate_kms_dispatch_reuses_fresh_run(monkeypatch):
    # KMS may publish the same dispatch twice a few seconds apart; both copies must share one run_id
    # so the coordinator processes the document once.
    adapter = _make_adapter(monkeypatch, run_finalized=True)
    monkeypatch.setattr(ingress, "is_terminal_status", AsyncMock(return_value=False))
    publish_mock = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish_mock)
    clock = iter([1000.0, 1004.0, 1000.0 + ingress.FRESH_RUN_REUSE_SECONDS + 5])
    monkeypatch.setattr(ingress.time, "time", lambda: next(clock))

    for _ in range(3):
        asyncio.run(adapter.process_message("kms.doc.legal.chunking", _legal_event(status="CHUNKING", forceRechunk=True)))

    run_ids = [call.args[3].run_id for call in publish_mock.await_args_list]
    assert run_ids[0] == run_ids[1] == "42-rechunk-1000"
    assert run_ids[2] == f"42-rechunk-{int(1000.0 + ingress.FRESH_RUN_REUSE_SECONDS + 5)}"


def test_leftover_embedding_rows_of_an_unfinished_run_create_fresh_run(monkeypatch):
    adapter = _make_adapter(monkeypatch, recorded_stages=("chunk_embedding",))
    monkeypatch.setattr(ingress, "is_terminal_status", AsyncMock(return_value=False))
    publish_mock = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish_mock)

    asyncio.run(adapter.process_message("kms.doc.legal.chunking", _legal_event(status="CHUNKING")))

    pipeline_event = publish_mock.await_args.args[3]
    assert re.match(r"^42-rechunk-\d+$", pipeline_event.run_id)
    assert pipeline_event.metadata["force_rechunk"] is True
