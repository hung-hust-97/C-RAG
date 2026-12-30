from __future__ import annotations

import asyncio
from collections import Counter
import os
from typing import Any

from lightrag.legal_document.extraction_mode import ExtractionMode
from lightrag.legal_document.extraction_mode import classify_chunk_extraction_mode
from lightrag.pipeline.lanes import GRAPH_ACCEPT_PARTIAL_ATTEMPT, is_graph_lane
from lightrag.pipeline.models import PipelineStageEvent, StageName, StageResult
from lightrag.utils import logger

from .common import (
    filter_chunks,
    get_rag_for_event,
    rows_to_chunks,
    serialize_extraction_results,
)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


async def extract_chunk_batch(
    rag: Any,
    chunks: dict[str, dict[str, Any]],
    *,
    max_async_override: int | None = None,
    debug_sync: bool = False,
    failed_chunk_ids: list[str] | None = None,
) -> tuple[list[Any], Counter[str]]:
    """Run entity extraction on a chunk dict with the same settings as the pipeline stage.

    With ``failed_chunk_ids``, a failing chunk is added to that list and the other chunks
    still run; without it, the first failing chunk raises.
    """
    doc_types = {chunk.get("doc_type", "general") for chunk in chunks.values()}
    doc_type = "legal" if doc_types == {"legal"} else "general"
    mode_counts: Counter[str] = Counter()
    if doc_type == "legal":
        mode_counts.update(
            classify_chunk_extraction_mode(chunk).value for chunk in chunks.values()
        )

    original_llm_max_async = rag.llm_model_max_async
    target_llm_max_async = original_llm_max_async
    if max_async_override is not None and max_async_override > 0:
        target_llm_max_async = min(target_llm_max_async, max_async_override)
    if debug_sync:
        target_llm_max_async = 1
    mutated_max_async = target_llm_max_async != original_llm_max_async
    if mutated_max_async:
        rag.llm_model_max_async = target_llm_max_async

    # A new dict, not an in-place change: shards running at the same time share this rag, and
    # _process_extract_entities copies the settings before its first await.
    original_addon_params = rag.addon_params
    rag.addon_params = {
        **original_addon_params,
        "entity_extraction_skip_failed_chunks": failed_chunk_ids is not None,
        "entity_extraction_caller_handles_failures": failed_chunk_ids is not None,
    }
    pipeline_status: dict[str, Any] = {"latest_message": "", "history_messages": []}
    try:
        extraction_results = await rag._process_extract_entities(
            chunks,
            pipeline_status=pipeline_status,
            pipeline_status_lock=asyncio.Lock(),
            doc_type=doc_type,
        )
    finally:
        if mutated_max_async:
            rag.llm_model_max_async = original_llm_max_async
        rag.addon_params = original_addon_params
    if failed_chunk_ids is not None:
        failed_chunk_ids.extend(pipeline_status.get("failed_chunk_ids", []))
    return extraction_results, mode_counts


async def run_entity_extraction_stage(
    event: PipelineStageEvent, context: Any
) -> StageResult:
    if not event.artifact_uri:
        raise ValueError("entity_extraction stage requires artifact_uri")

    rag = await get_rag_for_event(context, event, profile=event.stage)
    rows = await context.artifact_store.read_jsonl(event.artifact_uri)
    chunks = rows_to_chunks(rows)
    target_chunk_ids = event.metadata.get("chunk_ids")
    filtered = filter_chunks(chunks, target_chunk_ids)
    if not filtered:
        if rows and target_chunk_ids:
            logger.warning(
                "[Pipeline] Skipping obsolete entity_extraction shard: none of the %d chunk_ids match current artifact %s %s",
                len(target_chunk_ids),
                event.artifact_uri,
                event.log_context(),
            )
            return StageResult(
                counts={"chunks": 0},
                message="Skipped obsolete shard: chunk_ids not found in current artifact",
            )
        raise ValueError("entity_extraction stage received no chunks")
    chunks = filtered

    failed_chunk_ids: list[str] | None = [] if is_graph_lane(event) else None
    extraction_results, mode_counts = await extract_chunk_batch(
        rag,
        chunks,
        max_async_override=_env_int("PIPELINE_ENTITY_EXTRACTION_MAX_ASYNC", 54),
        debug_sync=bool(event.debug_sync or context.debug_sync),
        failed_chunk_ids=failed_chunk_ids,
    )
    if failed_chunk_ids:
        # The chunks that worked are in the LLM cache, so a retry only calls the LLM for the rest
        if (
            len(failed_chunk_ids) == len(chunks)
            or event.attempt < GRAPH_ACCEPT_PARTIAL_ATTEMPT
        ):
            raise RuntimeError(
                f"Entity extraction failed for {len(failed_chunk_ids)}/{len(chunks)} chunks: "
                f"{', '.join(failed_chunk_ids[:5])}"
            )
        logger.warning(
            "[Pipeline] Graph kept without %s/%s chunks that keep failing %s chunk_ids=%s",
            len(failed_chunk_ids),
            len(chunks),
            event.log_context(),
            failed_chunk_ids,
        )

    artifact = await context.artifact_store.write_jsonl(
        run_id=event.run_id,
        stage=event.stage_name,
        name=f"{event.doc_id}.extraction.{event.shard_index}.jsonl",
        rows=serialize_extraction_results(extraction_results),
        kind="extraction",
        metadata={
            "doc_id": event.doc_id,
            "workspace_id": event.workspace_id,
            "shard_index": event.shard_index,
            **({"failed_chunk_ids": failed_chunk_ids} if failed_chunk_ids else {}),
        },
    )
    manifest = await context.artifact_store.write_manifest(
        run_id=event.run_id,
        stage=event.stage_name,
        name=f"{event.doc_id}.extraction.{event.shard_index}.manifest.json",
        manifest={
            "stage": event.stage_name.value,
            "doc_id": event.doc_id,
            "workspace_id": event.workspace_id,
            "shard_index": event.shard_index,
            "shard_count": event.shard_count,
            "input_artifact": event.artifact_uri,
            "output_artifact": artifact.model_dump(mode="json"),
            "counts": {
                "chunks": len(chunks),
                "result_batches": len(extraction_results),
                "vector_only_chunks": mode_counts.get(
                    ExtractionMode.VECTOR_ONLY.value, 0
                ),
                "rule_only_chunks": mode_counts.get(
                    ExtractionMode.KG_RULE_ONLY.value, 0
                ),
                "llm_chunks": mode_counts.get(ExtractionMode.KG_LLM.value, 0),
            },
        },
    )

    join_event = event.next_event(
        StageName.KG_MERGE,
        metadata={
            "chunks_artifact_uri": event.metadata.get("chunks_artifact_uri")
            or event.artifact_uri,
        },
    )
    return StageResult(
        output_artifacts=[artifact],
        manifest=manifest,
        counts={
            "chunks": len(chunks),
            "result_batches": len(extraction_results),
            "vector_only_chunks": mode_counts.get(
                ExtractionMode.VECTOR_ONLY.value, 0
            ),
            "rule_only_chunks": mode_counts.get(ExtractionMode.KG_RULE_ONLY.value, 0),
            "llm_chunks": mode_counts.get(ExtractionMode.KG_LLM.value, 0),
        },
        join_next_event=join_event,
        message=f"extracted {len(extraction_results)} chunk result batches",
    )
