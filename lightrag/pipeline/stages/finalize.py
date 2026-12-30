from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Literal

from lightrag.base import DocStatus
from lightrag.pipeline.models import PipelineStageEvent, StageName, StageResult
from lightrag.utils import logger

from kafka_worker.config import (
    KMS_FAILED_LEGAL_TOPIC,
    KMS_FAILED_TOPIC,
    KMS_PROCESSED_LEGAL_TOPIC,
    KMS_PROCESSED_TOPIC,
    PIPELINE_FAILED_TOPIC,
)
from kafka_worker.models import KmsEvent
from kafka_worker.partitioned_publish import publish_pipeline_event

from lightrag.legal_document.stale_kg import prune_detached_legal_chunk_kg
from lightrag.pipeline.lanes import (
    graph_wrap_up_event,
    has_separate_lanes,
    is_graph_wrap_up,
)
from lightrag.pipeline.legal_db_sync import mirror_legal_document

from .common import get_rag_for_event


DocType = Literal["general", "legal"]


def _status_get(status_doc: Any, field: str, default: Any = None) -> Any:
    value = getattr(status_doc, field, None)
    if value is not None:
        return value

    if isinstance(status_doc, dict):
        return status_doc.get(field, default)

    return default


def _get_metadata_value(
    metadata: dict[str, Any], *keys: str, default: Any = None
) -> Any:
    for key in keys:
        value = metadata.get(key)
        if value is not None:
            return value
    return default


def _detect_doc_type(event: PipelineStageEvent) -> DocType:
    raw_doc_type = str(getattr(event, "doc_type", "general") or "general").lower()
    metadata_doc_type = str(event.metadata.get("doc_type", "") or "").lower()

    if (
        raw_doc_type == "legal"
        or metadata_doc_type == "legal"
        or event.metadata.get("legal_document_id") is not None
        or event.metadata.get("legalDocumentId") is not None
    ):
        return "legal"

    return "general"


def _get_kms_topic(doc_type: DocType, has_error: bool) -> str:
    if doc_type == "legal":
        return KMS_FAILED_LEGAL_TOPIC if has_error else KMS_PROCESSED_LEGAL_TOPIC

    return KMS_FAILED_TOPIC if has_error else KMS_PROCESSED_TOPIC


def _safe_int(value: Any) -> int | None:
    if value is None:
        return None

    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _build_base_kms_event(
    event: PipelineStageEvent,
    doc_type: DocType,
    error_info: dict[str, Any] | None,
) -> KmsEvent:
    try:
        kms_event = KmsEvent.model_validate(event.metadata)
    except Exception:
        kms_event = KmsEvent(
            workspace_id=event.workspace_id,
            workspace_name=_get_metadata_value(
                event.metadata,
                "workspaceName",
                "workspace_name",
                default="",
            ),
            document_name=_get_metadata_value(
                event.metadata,
                "documentName",
                "document_name",
                default="",
            ),
            doc_type=doc_type,
            status=DocStatus.FAILED if error_info else DocStatus.PROCESSED,
        )

    kms_event.doc_type = doc_type

    if error_info:
        kms_event.status = DocStatus.FAILED
        kms_event.message = error_info.get("message") or "Pipeline failed"
    elif str(getattr(event, "status", "")).upper() == "DUPLICATED":
        kms_event.status = DocStatus.DUPLICATED
        kms_event.message = "Tài liệu trùng lặp về nội dung"
    else:
        kms_event.status = DocStatus.PROCESSED
        kms_event.message = ""

    return kms_event


def _prepare_general_kms_event(
    kms_event: KmsEvent,
    event: PipelineStageEvent,
) -> KmsEvent:
    document_id = (
        kms_event.document_id
        or event.doc_id
        or _get_metadata_value(event.metadata, "document_id", "documentId")
    )

    kms_event.document_id = document_id
    kms_event.legal_document_id = None

    return kms_event


def _prepare_legal_kms_event(
    kms_event: KmsEvent,
    event: PipelineStageEvent,
) -> KmsEvent:
    legal_document_id = kms_event.legal_document_id or _get_metadata_value(
        event.metadata,
        "legal_document_id",
        "legalDocumentId",
    )

    parsed_legal_id = _safe_int(legal_document_id)
    if parsed_legal_id is None and event.doc_id:
        clean_doc_id = event.doc_id.removeprefix("legal-")
        parsed_legal_id = _safe_int(clean_doc_id)

    if parsed_legal_id is not None:
        kms_event.legal_document_id = parsed_legal_id

    kms_event.document_id = None

    return kms_event


def _prepare_kms_event(
    event: PipelineStageEvent,
    doc_type: DocType,
    error_info: dict[str, Any] | None,
) -> KmsEvent:
    kms_event = _build_base_kms_event(event, doc_type, error_info)

    if doc_type == "legal":
        return _prepare_legal_kms_event(kms_event, event)

    return _prepare_general_kms_event(kms_event, event)


def _get_doc_id_for_log(kms_event: KmsEvent, event: PipelineStageEvent) -> Any:
    return kms_event.document_id or kms_event.legal_document_id or event.doc_id


def _write_failed_document_log(
    event: PipelineStageEvent,
    topic: str,
    doc_id: Any,
    error_message: str,
) -> None:
    log_dir = os.environ.get("LIGHTRAG_LOG_DIR", "/app/data/logs")
    os.makedirs(log_dir, exist_ok=True)

    failed_log_path = os.path.join(log_dir, "failed_documents.log")

    try:
        timestamp = datetime.now(timezone.utc).isoformat()
        stage_name = event.stage_name.value if event.stage_name else "unknown"

        with open(failed_log_path, "a", encoding="utf-8") as file:
            file.write(
                f"[{timestamp}] "
                f"DOC_ID: {doc_id} | "
                f"TOPIC: {topic} | "
                f"STAGE: {stage_name} | "
                f"ERROR: {error_message}\n"
            )
    except Exception as log_err:
        logger.error(f"[Egress] Failed to write to {failed_log_path}: {log_err}")


def _log_kms_publish_result(
    event: PipelineStageEvent,
    kms_event: KmsEvent,
    topic: str,
    has_error: bool,
) -> None:
    doc_id = _get_doc_id_for_log(kms_event, event)

    if has_error:
        logger.error(
            f"[Egress] Published {kms_event.status.value} to {topic} "
            f"for doc {doc_id} | Reason: {kms_event.message}"
        )
        _write_failed_document_log(event, topic, doc_id, kms_event.message)
        return

    logger.info(
        f"[Egress] Published {kms_event.status.value} to {topic} for doc {doc_id}"
    )


async def _publish_kms_event(
    event: PipelineStageEvent,
    context: Any,
    doc_type: DocType,
    error_info: dict[str, Any] | None,
) -> None:
    kms_event = _prepare_kms_event(event, doc_type, error_info)
    topic = _get_kms_topic(doc_type, has_error=error_info is not None)

    payload = kms_event.model_dump_json(
        by_alias=True,
        exclude_none=True,
    ).encode("utf-8")

    doc_id = _get_doc_id_for_log(kms_event, event)
    key = str(doc_id).encode("utf-8") if doc_id else None
    await context.producer.send_and_wait(topic, payload, key=key)

    _log_kms_publish_result(
        event=event,
        kms_event=kms_event,
        topic=topic,
        has_error=error_info is not None,
    )


async def _publish_pipeline_failed_event(
    event: PipelineStageEvent,
    context: Any,
    doc_type: DocType,
    error_info: dict[str, Any],
) -> None:
    if not getattr(context, "partition_allocator", None):
        return

    failure_event = event.model_copy(deep=True)
    failure_event.status = "failed"
    failure_event.doc_type = doc_type
    failure_event.metadata = {
        **failure_event.metadata,
        "doc_type": doc_type,
        "error": error_info,
    }

    await publish_pipeline_event(
        context.producer,
        context.partition_allocator,
        PIPELINE_FAILED_TOPIC,
        failure_event,
    )


async def _publish_finalize_events(
    event: PipelineStageEvent,
    context: Any,
    doc_type: DocType,
    error_info: dict[str, Any] | None,
) -> None:
    if not getattr(context, "producer", None):
        return

    try:
        await _publish_kms_event(
            event=event,
            context=context,
            doc_type=doc_type,
            error_info=error_info,
        )

        if error_info:
            await _publish_pipeline_failed_event(
                event=event,
                context=context,
                doc_type=doc_type,
                error_info=error_info,
            )

    except Exception as exc:
        logger.error(
            f"[Egress] Failed to publish event to Kafka in finalize stage: {exc}"
        )


async def _get_chunks_count(event: PipelineStageEvent, context: Any) -> int:
    try:
        rag = await get_rag_for_event(context, event, profile=event.stage)
        status_doc = await rag.doc_status.get_by_id(event.doc_id)
    except Exception:
        return 0

    if status_doc is None:
        return 0

    chunks_list = _status_get(status_doc, "chunks_list", [])
    chunks_count = _status_get(status_doc, "chunks_count", len(chunks_list))

    return int(chunks_count or 0)


# An entity is orphaned only when neither it nor any of its relations is linked to a chunk:
# an entity the LLM named only as a relation endpoint has no tbl_chunk_entity row, yet its
# relation is still linked (tbl_chunk_relation), and deleting it would drop that relation.
_ORPHANED_CANDIDATES_WHERE = (
    "WHERE e.id = ANY($1::uuid[]) "
    "AND NOT EXISTS (SELECT 1 FROM tbl_chunk_entity c WHERE c.entity_id = e.id) "
    "AND NOT EXISTS (SELECT 1 FROM tbl_lightrag_relation r "
    "JOIN tbl_chunk_relation cr ON cr.relation_id = r.id "
    "WHERE r.source_entity_id = e.id OR r.target_entity_id = e.id)"
)


async def _delete_orphaned_stale_entities(
    event: PipelineStageEvent, context: Any
) -> int:
    """Delete the entities a general re-chunk unlinked and this run did not link again.

    Chunking records the entities its deleted chunks were linked to. By now this run's
    KG links are written, so the candidates that are now orphaned are removed from
    tbl_lightrag_entity (their relations cascade), then from Neo4j and Milvus. Postgres
    goes first in one statement: if it refuses (a link appeared meanwhile), Neo4j and
    Milvus are left untouched. Only these candidates are checked, not the whole workspace, so entities
    another document is still writing are left alone.
    """
    artifact_uri = event.metadata.get("stale_entities_artifact_uri")
    if not artifact_uri or event.generation_id is not None:
        return 0
    rows = await context.artifact_store.read_jsonl(artifact_uri)
    candidate_ids = sorted({str(row["entity_id"]) for row in rows if row.get("entity_id")})
    if not candidate_ids:
        return 0

    # kg_embedding is the profile that opens the entity and relationship vector stores.
    rag = await get_rag_for_event(context, event, profile=StageName.KG_EMBEDDING.value)
    db = rag.text_chunks.db
    # The outer SELECT still sees the relations the delete cascades into.
    deleted = await db.query(
        f"WITH gone AS (DELETE FROM tbl_lightrag_entity e {_ORPHANED_CANDIDATES_WHERE} "
        "RETURNING e.id, e.name) "
        "SELECT g.id, g.name, ARRAY(SELECT r.id::text FROM tbl_lightrag_relation r "
        "WHERE r.source_entity_id = g.id OR r.target_entity_id = g.id) AS relation_ids "
        "FROM gone g",
        [candidate_ids],
        multirows=True,
    )
    if not deleted:
        return 0
    await rag.chunk_entity_relation_graph.remove_nodes([row["name"] for row in deleted])
    await rag.entities_vdb.delete([f"ent-{row['id']}" for row in deleted])
    relation_ids = sorted({rid for row in deleted for rid in row["relation_ids"] or []})
    if relation_ids:
        await rag.relationships_vdb.delete([f"rel-{rid}" for rid in relation_ids])
    logger.info(
        "[Pipeline] Deleted orphaned entities doc_id=%s run_id=%s candidates=%s deleted=%s",
        event.doc_id,
        event.run_id,
        len(candidate_ids),
        len(deleted),
    )
    return len(deleted)


async def _prune_detached_legal_chunk_kg(
    event: PipelineStageEvent, context: Any
) -> dict[str, int] | None:
    """Delete the graph only the chunks a legal re-chunk detached supported.

    Runs after this run's graph is merged, so relations and entities the new chunks
    produce again are linked to them by now and stay. On failure Postgres rolls back
    and the links remain for scripts/extract_rechunk_kg.py clean-stale-links.
    """
    artifact_uri = event.metadata.get("detached_chunks_artifact_uri")
    if not artifact_uri or event.generation_id is not None:
        return None
    rows = await context.artifact_store.read_jsonl(artifact_uri)
    chunk_ids = sorted({str(row["chunk_id"]) for row in rows if row.get("chunk_id")})
    if not chunk_ids:
        return None
    rag = await get_rag_for_event(context, event, profile=StageName.KG_EMBEDDING.value)
    return await prune_detached_legal_chunk_kg(
        rag.text_chunks.db,
        str(event.workspace_id),
        chunk_ids,
        rag.chunk_entity_relation_graph,
        rag.relationships_vdb,
        rag.entities_vdb,
    )


def _build_failed_result(
    event: PipelineStageEvent, error_info: dict[str, Any]
) -> StageResult:
    error_msg = error_info.get("message") or "Pipeline failed"
    error_stage = error_info.get("stage") or "unknown"

    return StageResult(
        counts={},
        message=(
            f"finalized failed doc_id={event.doc_id} "
            f"from stage={error_stage} error={error_msg}"
        ),
    )


def _build_success_result(event: PipelineStageEvent, chunks_count: int) -> StageResult:
    return StageResult(
        counts={"chunks": chunks_count},
        message=f"finalized doc_id={event.doc_id}",
    )


async def _delete_orphaned_stale_entities_safely(
    event: PipelineStageEvent, context: Any
) -> None:
    if getattr(context, "artifact_store", None):
        try:
            await _delete_orphaned_stale_entities(event, context)
        except Exception as exc:
            logger.warning(
                "[Pipeline] Failed to delete orphaned entities for run_id=%s doc_id=%s: %s",
                event.run_id,
                event.doc_id,
                exc,
            )


async def _cleanup_artifacts(event: PipelineStageEvent, context: Any) -> None:
    if getattr(context, "artifact_store", None):
        cleanup_enabled = os.getenv("PIPELINE_CLEANUP_ARTIFACTS_ON_FINALIZE", "true").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if cleanup_enabled:
            try:
                cleaned_count = await context.artifact_store.cleanup_run_artifacts(
                    event.run_id
                )
                if cleaned_count > 0:
                    logger.info(
                        "[Pipeline] Cleaned up %d intermediate artifacts for run_id=%s doc_id=%s",
                        cleaned_count,
                        event.run_id,
                        event.doc_id,
                    )
            except Exception as exc:
                logger.warning(
                    "[Pipeline] Failed to cleanup intermediate artifacts for run_id=%s doc_id=%s: %s",
                    event.run_id,
                    event.doc_id,
                    exc,
                )


async def _run_graph_wrap_up(event: PipelineStageEvent, context: Any) -> StageResult:
    """End the graph lane: both lanes are done, only leftovers are handled here."""
    await _delete_orphaned_stale_entities_safely(event, context)

    extractions = await context.coordinator.get_stage_outputs(
        event.run_id, StageName.ENTITY_EXTRACTION
    )
    if not any(artifact.metadata.get("failed_chunk_ids") for artifact in extractions):
        # Otherwise scripts/graph_failures.py needs them to run the missing chunks again
        await _cleanup_artifacts(event, context)

    rag = await get_rag_for_event(context, event, profile=StageName.FINALIZE.value)
    status_doc = await rag.doc_status.get_by_id(event.doc_id)
    status = _status_get(status_doc, "status")
    if str(getattr(status, "value", status)).upper() == DocStatus.PROCESSED.value.upper():
        # Sent again so KMS drops the answers it cached without this graph. If KMS has not
        # handled the first PROCESSED yet, that one drops them.
        await _publish_finalize_events(
            event=event, context=context, doc_type="general", error_info=None
        )
    return StageResult(message=f"graph lane finished doc_id={event.doc_id}")


async def run_finalize_stage(event: PipelineStageEvent, context: Any) -> StageResult:
    if is_graph_wrap_up(event):
        return await _run_graph_wrap_up(event, context)

    doc_type = _detect_doc_type(event)
    error_info = event.metadata.get("error")

    legal_document_id = _safe_int(str(event.doc_id).removeprefix("legal-"))
    if (
        doc_type == "legal"
        and legal_document_id is not None
        and not error_info
        and event.generation_id is None
        and str(getattr(event, "status", "")).upper() != "DUPLICATED"
    ):
        # Before KMS hears PROCESSED, so the chunks are there when it starts answering from them
        await mirror_legal_document(legal_document_id)

    await _publish_finalize_events(
        event=event,
        context=context,
        doc_type=doc_type,
        error_info=error_info,
    )

    if error_info:
        try:
            rag = await get_rag_for_event(
                context, event, profile=StageName.FINALIZE.value
            )
            await rag.doc_status.upsert(
                {
                    event.doc_id: {
                        "status": DocStatus.FAILED,
                        "error_msg": error_info.get("message", "Pipeline failed"),
                        "error_stage": error_info.get("stage", "unknown"),
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                }
            )
        except Exception as exc:
            logger.warning("[Pipeline] Finalize failed to update doc_status: %s", exc)
        return _build_failed_result(event, error_info)

    if (
        has_separate_lanes(event)
        and str(getattr(event, "status", "")).upper() != "DUPLICATED"
    ):
        # The graph lane still reads the artifacts, so its wrap-up cleans them. kg_embedding
        # starts the wrap-up, unless it finished before the chunks were embedded.
        graph_done = await context.coordinator.are_stages_complete(
            event.run_id, [StageName.KG_EMBEDDING]
        )
        result = _build_success_result(event, await _get_chunks_count(event, context))
        if graph_done:
            result.next_events = [graph_wrap_up_event(event)]
        return result

    if doc_type == "general":
        await _delete_orphaned_stale_entities_safely(event, context)
    if doc_type == "legal" and getattr(context, "artifact_store", None):
        try:
            await _prune_detached_legal_chunk_kg(event, context)
        except Exception as exc:
            logger.warning(
                "[Pipeline] Failed to prune the graph of detached legal chunks for "
                "run_id=%s doc_id=%s: %s",
                event.run_id,
                event.doc_id,
                exc,
            )

    await _cleanup_artifacts(event, context)

    chunks_count = await _get_chunks_count(event, context)

    return _build_success_result(event, chunks_count)
