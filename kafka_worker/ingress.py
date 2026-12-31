import asyncio
import logging
import signal
import time
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from pydantic import ValidationError
from kafka_worker.config import (
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_GROUP_ID,
    KMS_EXTRACTING_TOPIC,
    KMS_CHUNKING_TOPIC,
    KMS_EXTRACTING_LEGAL_TOPIC,
    KMS_CHUNKING_LEGAL_TOPIC,
    PIPELINE_GENERAL_EXTRACTION_TOPIC,
    PIPELINE_LEGAL_EXTRACTION_TOPIC,
    PIPELINE_GENERAL_CHUNKING_TOPIC,
    PIPELINE_LEGAL_CHUNKING_TOPIC,
)
import os
from kafka_worker.models import KmsEvent
from lightrag.pipeline.models import PipelineStageEvent, StageName
from lightrag.pipeline.partitioning import create_partition_allocator_from_env
from lightrag.pipeline.coordinator import create_coordinator_from_env
from lightrag.pipeline.legal_db_sync import pull_legal_document
from lightrag.kg.postgres_impl import ClientManager, UnknownWorkspaceError
from lightrag.kg.postgres_impl import to_uuid
from kafka_worker.partitioned_publish import publish_pipeline_event

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

TERMINAL_STATUSES = {"PROCESSED", "COMPLETED", "FAILED", "DUPLICATED"}
# KMS can publish the same dispatch more than once a few seconds apart; reusing the fresh run_id for that
# window lets the coordinator drop the copy instead of running the document twice.
FRESH_RUN_REUSE_SECONDS = 600
POST_CHUNKING_STAGES = [
    StageName.CHUNK_EMBEDDING,
    StageName.ENTITY_EXTRACTION,
    StageName.KG_MERGE,
    StageName.KG_EMBEDDING,
]


def _deserialize_kms_event(raw: bytes) -> KmsEvent | None:
    """Return None for malformed events so one bad message cannot stop the consumer."""
    try:
        return KmsEvent.model_validate_json(raw.decode("utf-8"))
    except (ValidationError, UnicodeDecodeError) as e:
        logger.error(f"Skipping malformed KMS event: {e}; payload={raw[:500]!r}")
        return None


def _normalize_status(status) -> str:
    if hasattr(status, "value"):
        status = status.value
    return str(status or "").strip().upper()


def _is_terminal_status_value(status) -> bool:
    return _normalize_status(status) in TERMINAL_STATUSES


async def is_terminal_status(doc_id: str, workspace_id: str, is_legal: bool) -> bool:
    try:
        ws_uuid = to_uuid(workspace_id)
        db = await ClientManager.get_client_for_workspace(workspace_id)
        async with db.pool.acquire() as conn:
            if is_legal:
                clean_id = (
                    doc_id.removeprefix("legal-")
                    if isinstance(doc_id, str)
                    else doc_id
                )
                row = None
                if ws_uuid:
                    row = await conn.fetchrow(
                        'SELECT process_status as status FROM tbl_legal_document WHERE id = $1 AND workspace_id = $2',
                        int(clean_id), ws_uuid
                    )
                if not row:
                    row = await conn.fetchrow(
                        'SELECT process_status as status FROM tbl_legal_document WHERE id = $1',
                        int(clean_id)
                    )
            else:
                doc_uuid = to_uuid(doc_id)
                row = await conn.fetchrow(
                    'SELECT status FROM tbl_document WHERE document_id = $1 AND workspace_id = $2',
                    doc_uuid, ws_uuid
                )
            if row and _is_terminal_status_value(row["status"]):
                logger.info(
                    "Skipping terminal document doc_id=%s workspace_id=%s status=%s",
                    doc_id,
                    workspace_id,
                    row["status"],
                )
                return True
    except UnknownWorkspaceError:
        raise
    except Exception as e:
        logger.error(f"Failed to check terminal status for doc {doc_id}: {e}")
    return False


class IngressAdapter:
    def __init__(self):
        self.consumer = None
        self.producer = None
        self.partition_allocator = create_partition_allocator_from_env()
        self.coordinator = create_coordinator_from_env()
        self.running = False
        self._recent_fresh_runs: dict[tuple[str, str], tuple[str, float]] = {}
        self.mapping = {
            KMS_EXTRACTING_TOPIC: (StageName.EXTRACTION, "general", PIPELINE_GENERAL_EXTRACTION_TOPIC),
            KMS_EXTRACTING_LEGAL_TOPIC: (StageName.EXTRACTION, "legal", PIPELINE_LEGAL_EXTRACTION_TOPIC),
            KMS_CHUNKING_TOPIC: (StageName.CHUNKING, "general", PIPELINE_GENERAL_CHUNKING_TOPIC),
            KMS_CHUNKING_LEGAL_TOPIC: (StageName.CHUNKING, "legal", PIPELINE_LEGAL_CHUNKING_TOPIC),
        }
        self.stage_topics = {
            StageName.EXTRACTION: {
                "general": PIPELINE_GENERAL_EXTRACTION_TOPIC,
                "legal": PIPELINE_LEGAL_EXTRACTION_TOPIC,
            },
            StageName.CHUNKING: {
                "general": PIPELINE_GENERAL_CHUNKING_TOPIC,
                "legal": PIPELINE_LEGAL_CHUNKING_TOPIC,
            },
        }

    def _fresh_run_id(self, doc_id: str, stage_name: StageName) -> str:
        now = time.time()
        key = (doc_id, stage_name.value)
        recent = self._recent_fresh_runs.get(key)
        if recent and now - recent[1] < FRESH_RUN_REUSE_SECONDS:
            return recent[0]
        self._recent_fresh_runs = {
            k: v for k, v in self._recent_fresh_runs.items() if now - v[1] < FRESH_RUN_REUSE_SECONDS
        }
        run_id = f"{doc_id}-rechunk-{int(now)}"
        self._recent_fresh_runs[key] = (run_id, now)
        return run_id

    async def _run_already_did(self, run_id: str, stage_name: StageName) -> bool:
        """True when run_id already finalized or already completed the stage KMS is dispatching."""
        try:
            for stages in ([StageName.FINALIZE], [stage_name]):
                if await self.coordinator.are_stages_complete(run_id, stages):
                    return True
            # Rows left by an unfinished run would mark the first shards of the new content as done
            if stage_name == StageName.CHUNKING:
                return await self.coordinator.has_any_stage_records(run_id, POST_CHUNKING_STAGES)
        except Exception as e:
            logger.warning(f"Failed to check completed stages for run {run_id}: {e}")
        return False

    @staticmethod
    def _canonical_doc_type(mapped_doc_type: str, kms_event: KmsEvent) -> str:
        payload_doc_type = str(kms_event.doc_type or "").lower()
        if (
            mapped_doc_type == "legal"
            or payload_doc_type == "legal"
            or kms_event.legal_document_id is not None
        ):
            return "legal"
        return "general"
        
    async def start(self):
        self.producer = AIOKafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        )
        await self.producer.start()
        
        topics = list(self.mapping.keys())
        self.consumer = AIOKafkaConsumer(
            *topics,
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            group_id=f"{KAFKA_GROUP_ID}_ingress",
            auto_offset_reset="earliest",
            value_deserializer=_deserialize_kms_event
        )
        await self.consumer.start()
        
        self.running = True
        logger.info(f"Ingress adapter started. Listening on: {topics}")
        
        try:
            async for msg in self.consumer:
                if not self.running:
                    break
                if msg.value is None:
                    continue
                await self.process_message(msg.topic, msg.value)
        except Exception as e:
            logger.error(f"Error in ingress consumer loop: {e}")
            raise
        finally:
            await self.stop()
            
    async def process_message(self, topic: str, kms_event: KmsEvent):
        if topic not in self.mapping:
            logger.warning(f"Unknown topic: {topic}")
            return
            
        stage_name, mapped_doc_type, _out_topic = self.mapping[topic]
        doc_type = self._canonical_doc_type(mapped_doc_type, kms_event)
        out_topic = self.stage_topics[stage_name][doc_type]
        doc_id = kms_event.document_id
        if doc_type == "legal" and kms_event.legal_document_id is not None:
            doc_id = str(kms_event.legal_document_id)
        elif not doc_id and kms_event.legal_document_id is not None:
            doc_id = str(kms_event.legal_document_id)
            
        if not doc_id:
            logger.error(f"Missing doc_id for event: {kms_event}")
            return
            
        is_legal = (doc_type == "legal")
        if is_legal:
            # The KMS of a secondary database may have imported it: chunks are written to home
            try:
                await pull_legal_document(
                    int(doc_id.removeprefix("legal-")), extraction=stage_name == StageName.EXTRACTION
                )
            except Exception as e:
                logger.error(f"Failed to pull legal document {doc_id} from a secondary database: {e}")
        try:
            terminal = await is_terminal_status(doc_id, kms_event.workspace_id, is_legal)
        except UnknownWorkspaceError as e:
            logger.warning(f"Skipping event for {doc_id}: {e}")
            return
        force_rechunk = bool(kms_event.force_rechunk) and is_legal and stage_name == StageName.CHUNKING
        if terminal and not force_rechunk:
            logger.info(f"Skipping event for {doc_id} as it is already terminal")
            return
        # KMS commits the new EXTRACTING/CHUNKING status before publishing, so a document it dispatches
        # again is not terminal here even though C-RAG already ran run_id == doc_id; the runner would then
        # drop the event as a finalized run or a completed-stage replay.
        redispatched = not terminal and await self._run_already_did(doc_id, stage_name)
        fresh_run = terminal or redispatched
        # A changed document that C-RAG already finished needs a fresh run: run_id == doc_id would hit the
        # completed stage rows; scripts/rechunk_legal_documents.py uses the same convention.
        run_id = self._fresh_run_id(doc_id, stage_name) if fresh_run else doc_id

        logger.info(f"Ingress mapping: {topic} -> {out_topic} (doc_id={doc_id} run_id={run_id})")

        metadata = kms_event.model_dump(by_alias=False)
        metadata["doc_type"] = doc_type
        metadata["force_rechunk"] = fresh_run
        # Create pipeline event
        pipeline_event = PipelineStageEvent(
            run_id=run_id,
            workspace_id=kms_event.workspace_id,
            doc_id=doc_id,
            doc_type=doc_type,
            stage=stage_name,
            metadata=metadata
        )
        
        paused_stages_env = os.getenv("PIPELINE_PAUSED_STAGES", "")
        paused_stages = {s.strip().lower() for s in paused_stages_env.split(",") if s.strip()}
        
        if stage_name.value in paused_stages:
            logger.info(
                f"[Ingress] Stage {stage_name.value} is in PIPELINE_PAUSED_STAGES. Pausing document {doc_id}"
            )
            await self.coordinator.register_paused(pipeline_event)
            return

        await publish_pipeline_event(
            self.producer,
            self.partition_allocator,
            out_topic,
            pipeline_event,
        )
        
    async def stop(self):
        self.running = False
        if self.consumer:
            await self.consumer.stop()
        if self.producer:
            await self.producer.stop()
        await self.partition_allocator.finalize()
        await self.coordinator.finalize()
        logger.info("Ingress adapter stopped.")


async def main():
    if not KAFKA_BOOTSTRAP_SERVERS:
        raise ValueError("KAFKA_BOOTSTRAP_SERVERS must be set")
        
    adapter = IngressAdapter()
    
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: asyncio.create_task(adapter.stop()))
        
    await adapter.start()

if __name__ == "__main__":
    asyncio.run(main())
