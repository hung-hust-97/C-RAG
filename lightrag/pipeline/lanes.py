"""The two lanes of a general document.

Content lane: extraction, chunking, chunk_embedding, finalize. It alone decides the status KMS
shows: a document is PROCESSED once its chunks are searchable.

Graph lane: entity_extraction, kg_merge, kg_embedding, then a wrap-up. It runs in the background
and never changes the status of the document, whatever happens to it.

Legal documents and workspace generations keep the single joined pipeline.
"""

from __future__ import annotations

import os
from typing import Any

from lightrag.pipeline.legal_kg import event_doc_type
from lightrag.pipeline.models import PipelineStageEvent, StageName

GRAPH_STAGES = frozenset(
    {StageName.ENTITY_EXTRACTION, StageName.KG_MERGE, StageName.KG_EMBEDDING}
)
# The wrap-up is finalize shard 1 of 1. Being outside the shard range, it does not count when
# the coordinator checks whether the document itself is finalized (shard 0).
GRAPH_WRAP_UP_SHARD = 1

# Failures of a separated document wait 5, 10, 20... minutes (at most 6 hours) between attempts,
# so 10 attempts outlast an outage of about 20 hours.
GRAPH_MAX_ATTEMPTS_DEFAULT = 10
# From this attempt on, a shard keeps the chunks that worked and records the ones that did not.
GRAPH_ACCEPT_PARTIAL_ATTEMPT = 3

# The same rules on a stage_runs row
SEPARATE_LANES_SQL = (
    "(COALESCE(event_json->'metadata'->>'doc_type', event_json->>'doc_type', 'general') <> 'legal'"
    " AND event_json->'metadata'->>'legal_document_id' IS NULL"
    " AND event_json->>'generation_id' IS NULL"
    " AND COALESCE(event_json->'metadata'->>'kg_rebuild', 'false') <> 'true')"
)
GRAPH_LANE_SQL = (
    f"({SEPARATE_LANES_SQL} AND (stage IN ('kg_merge', 'kg_embedding', 'entity_extraction')"
    f" OR (stage = 'finalize' AND shard_index = {GRAPH_WRAP_UP_SHARD})))"
)

_OUTAGE_TYPE_MARKERS = ("connection", "connect", "timeout", "serviceunavailable", "ratelimit")
_OUTAGE_MESSAGE_MARKERS = (
    "fail connecting to server",
    "server unavailable",
    "service unavailable",
    "service not ready",
    "quota exceeded",
    "force deny",
    "connection refused",
    "connection reset",
    "couldn't connect",
)


def has_separate_lanes(event: PipelineStageEvent) -> bool:
    return (
        event_doc_type(event) != "legal"
        and event.metadata.get("legal_document_id") is None
        and event.generation_id is None
        and not event.metadata.get("kg_rebuild")
    )


def is_graph_wrap_up(event: PipelineStageEvent) -> bool:
    return (
        event.stage_name == StageName.FINALIZE
        and event.shard_index == GRAPH_WRAP_UP_SHARD
        and has_separate_lanes(event)
    )


def is_graph_lane(event: PipelineStageEvent) -> bool:
    return has_separate_lanes(event) and (
        event.stage_name in GRAPH_STAGES or is_graph_wrap_up(event)
    )


def graph_wrap_up_event(event: PipelineStageEvent) -> PipelineStageEvent:
    return event.next_event(StageName.FINALIZE, shard_index=GRAPH_WRAP_UP_SHARD)


def graph_max_attempts() -> int:
    try:
        return max(
            1,
            int(os.getenv("PIPELINE_GRAPH_MAX_ATTEMPTS", str(GRAPH_MAX_ATTEMPTS_DEFAULT))),
        )
    except ValueError:
        return GRAPH_MAX_ATTEMPTS_DEFAULT


def is_outage(exc: BaseException | None) -> bool:
    """True when a dependency was unreachable, so the same work can succeed later.

    A missing or unreadable file is not an outage: the user should hear about it at once.
    """
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, FileNotFoundError):
            return False
        if isinstance(exc, (TimeoutError, ConnectionError)):
            return True
        type_name = type(exc).__name__.lower()
        message = str(exc).lower()
        if any(marker in type_name for marker in _OUTAGE_TYPE_MARKERS) or any(
            marker in message for marker in _OUTAGE_MESSAGE_MARKERS
        ):
            return True
        last_attempt: Any = getattr(exc, "last_attempt", None)  # tenacity.RetryError
        exc = (last_attempt.exception() if last_attempt else None) or exc.__cause__
    return False
