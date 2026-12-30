"""Ingress pulls a dispatched legal document home; finalize mirrors it before KMS hears PROCESSED."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from kafka_worker import ingress
from kafka_worker.models import KmsEvent
from lightrag.pipeline.models import PipelineStageEvent, StageName
from lightrag.pipeline.stages import finalize


@pytest.mark.parametrize("topic, doc_type, extraction", [
    ("kms.doc.legal.chunking", "legal", False),
    ("kms.doc.legal.extracting", "legal", True),
    ("kms.doc.chunking", "general", None),
])
@pytest.mark.parametrize("pull_error", [None, RuntimeError("dev is down")])
def test_ingress_pulls_legal_documents_and_always_goes_on(monkeypatch, topic, doc_type, extraction, pull_error):
    calls = []

    async def pull(doc_id, *, extraction):
        calls.append(("pull", doc_id, extraction))
        if pull_error:
            raise pull_error

    async def terminal(*_args):
        calls.append(("terminal",))
        return False

    monkeypatch.setattr(ingress, "create_partition_allocator_from_env", lambda: MagicMock())
    monkeypatch.setattr(ingress, "create_coordinator_from_env",
                        lambda: MagicMock(are_stages_complete=AsyncMock(return_value=False)))
    monkeypatch.setattr(ingress, "pull_legal_document", pull)
    monkeypatch.setattr(ingress, "is_terminal_status", terminal)
    publish = AsyncMock()
    monkeypatch.setattr(ingress, "publish_pipeline_event", publish)
    monkeypatch.delenv("PIPELINE_PAUSED_STAGES", raising=False)
    document = {"legalDocumentId": 42} if doc_type == "legal" else {"documentId": "d-1"}
    event = KmsEvent.model_validate({**document, "workspaceId": "w", "documentName": "n",
                                     "status": "CHUNKING", "docType": doc_type})
    adapter = ingress.IngressAdapter()
    assert topic in adapter.mapping
    asyncio.run(adapter.process_message(topic, event))
    expected = [("pull", 42, extraction)] if doc_type == "legal" else []
    assert calls == expected + [("terminal",)]
    publish.assert_awaited_once()


@pytest.mark.parametrize("doc_id, doc_type, metadata, mirrored", [
    ("42", "legal", {}, True),
    ("legal-42", "legal", {}, True),
    ("42", "legal", {"error": {"message": "x"}}, False),
    ("not-a-number", "legal", {}, False),
    ("42", "general", {}, False),
])
def test_finalize_mirrors_only_processed_legal_documents(monkeypatch, doc_id, doc_type, metadata, mirrored):
    order = []

    async def mirror(legal_document_id):
        order.append(("mirror", legal_document_id))

    async def publish(**_kwargs):
        order.append("publish")

    monkeypatch.setattr(finalize, "mirror_legal_document", mirror)
    monkeypatch.setattr(finalize, "_publish_finalize_events", publish)
    monkeypatch.setattr(finalize, "get_rag_for_event", AsyncMock(side_effect=RuntimeError("no storage")))
    event = PipelineStageEvent(run_id="r", workspace_id="w", doc_id=doc_id, doc_type=doc_type,
                               stage=StageName.FINALIZE, metadata=metadata)
    coordinator = SimpleNamespace(are_stages_complete=AsyncMock(return_value=False))
    asyncio.run(finalize.run_finalize_stage(event, SimpleNamespace(artifact_store=None, coordinator=coordinator)))
    assert order == ([("mirror", 42)] if mirrored else []) + ["publish"]
