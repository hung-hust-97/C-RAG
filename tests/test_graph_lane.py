"""A graph problem never changes the status of a general document (lightrag/pipeline/lanes.py)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from lightrag.kg.postgres_impl import UnknownWorkspaceError
from lightrag.lightrag import LightRAG, StoragesStatus
from lightrag.pipeline.artifacts import LocalPipelineArtifactStore
from lightrag.pipeline.coordinator import InMemoryPipelineCoordinator
from lightrag.pipeline.lanes import graph_max_attempts, is_outage
from lightrag.pipeline.models import PipelineStageEvent, StageName, StageResult
from lightrag.pipeline.runner import StageExecutionContext, StageRunner
from lightrag.pipeline.stages.chunk_embedding import run_chunk_embedding_stage
from lightrag.pipeline.stages.entity_extraction import run_entity_extraction_stage
from lightrag.pipeline.stages.finalize import run_finalize_stage
from lightrag.pipeline.stages.kg_embedding import run_kg_embedding_stage

DOC = "11111111-1111-1111-1111-111111111111"
CHUNKS = [f"chunk-0000000{i}-0000-0000-0000-000000000000" for i in range(4)]


class World:
    """The real runner, coordinator and stages around fake storages, LLM and KMS."""

    def __init__(self, tmp_path, doc_type="general"):
        self.doc_type = doc_type
        self.doc = {"status": "CHUNKING"}
        self.kms: list[tuple[str, str]] = []
        self.failing_chunks: set[str] = set()
        self.neo4j_up = True
        self.milvus_error: Exception | None = None
        self.delete_during_extraction = False
        self.pending: list[PipelineStageEvent] = []
        self.failed_events: dict[tuple, PipelineStageEvent] = {}
        self.merged: list[str] = []
        self.coordinator = InMemoryPipelineCoordinator()
        self.store = LocalPipelineArtifactStore(root_dir=tmp_path)

        self.rag = MagicMock()
        self.rag.llm_model_max_async = 4
        self.rag.addon_params = {}
        self.rag.doc_status.get_by_id = AsyncMock(side_effect=lambda _id: self.doc)
        self.rag.doc_status.upsert = AsyncMock(side_effect=self._write_status)
        self.rag.text_chunks.db.query = AsyncMock(side_effect=lambda *a, **k: {"found": 1})
        self.rag.chunks_vdb.upsert = AsyncMock(side_effect=self._embed)
        self.rag._process_extract_entities = AsyncMock(side_effect=self._extract)
        for storage in ("chunks_vdb", "entities_vdb", "relationships_vdb"):
            getattr(self.rag, storage).index_done_callback = AsyncMock()

        self.runner = StageRunner(
            handlers={
                StageName.CHUNK_EMBEDDING: run_chunk_embedding_stage,
                StageName.ENTITY_EXTRACTION: run_entity_extraction_stage,
                StageName.KG_MERGE: self._merge,
                StageName.KG_EMBEDDING: run_kg_embedding_stage,
                StageName.FINALIZE: run_finalize_stage,
            },
            context=StageExecutionContext(
                artifact_store=self.store,
                coordinator=self.coordinator,
                rag_factory=self._rag_factory,
                producer=SimpleNamespace(send_and_wait=AsyncMock(side_effect=self._to_kms)),
            ),
            event_publisher=self._publish,
        )

    async def _rag_factory(self, _workspace, profile=None, *, storage_workspace_id=None):
        if getattr(profile, "value", profile) == "kg_merge" and not self.neo4j_up:
            raise ConnectionError("Couldn't connect to neo4j")
        return self.rag

    async def _write_status(self, docs):
        self.doc = {**(self.doc or {}), **docs[DOC]}

    async def _to_kms(self, topic, payload, key=None):
        status = json.loads(payload)["status"]
        self.kms.append((topic, status))
        if self.doc is not None and status == "PROCESSED":
            self.doc = {"status": "PROCESSED"}

    async def _embed(self, _payload):
        if self.milvus_error:
            raise self.milvus_error

    async def _extract(self, chunks, *, pipeline_status, pipeline_status_lock, doc_type):
        if self.delete_during_extraction:
            self.doc = None
            raise RuntimeError("violates foreign key constraint")
        failing = [chunk_id for chunk_id in chunks if chunk_id in self.failing_chunks]
        if failing and not self.rag.addon_params["entity_extraction_skip_failed_chunks"]:
            raise RuntimeError("LLM error")
        pipeline_status["failed_chunk_ids"] = failing
        return [({chunk_id: []}, {}) for chunk_id in chunks if chunk_id not in failing]

    async def _merge(self, event, context):
        await context.get_rag_for_event(event, profile="kg_merge")
        for uri in event.metadata["input_artifact_uris"]:
            for row in await self.store.read_jsonl(uri):
                self.merged.extend(row["nodes"])
        payload = await self.store.write_jsonl(
            run_id=event.run_id, stage=event.stage_name, name="payload.jsonl", rows=[], kind="kg_vector_payload"
        )
        return StageResult(
            output_artifacts=[payload],
            next_events=[event.next_event(StageName.KG_EMBEDDING, artifact_uri=payload.uri)],
        )

    async def _publish(self, event):
        self.pending.append(event)

    async def start(self, *stages):
        artifact = await self.store.write_jsonl(
            run_id=DOC,
            stage=StageName.CHUNKING,
            name="chunks.jsonl",
            rows=[{"chunk_id": c, "chunk": {"content": c, "doc_type": self.doc_type}} for c in CHUNKS],
            kind="chunks",
        )
        for stage in stages or (StageName.CHUNK_EMBEDDING, StageName.ENTITY_EXTRACTION):
            self.pending.append(
                PipelineStageEvent(
                    run_id=DOC,
                    workspace_id="ws",
                    doc_id=DOC,
                    doc_type=self.doc_type,
                    stage=stage,
                    artifact_uri=artifact.uri,
                    metadata={
                        "doc_type": self.doc_type,
                        "document_id": DOC,
                        "workspace_id": "ws",
                        "chunk_ids": CHUNKS,
                    },
                )
            )
        await self.drain()

    async def drain(self):
        while self.pending:
            event = self.pending.pop(0)
            outcome = await self.runner.run(event)
            if outcome.status == "failed":
                self.failed_events[(event.stage, event.shard_index)] = event

    async def sweep(self):
        """What the sweeper does once the wait is over."""
        for event in self.failed_events.values():
            self.pending.append(
                event.model_copy(update={"attempt": event.attempt + 1, "event_id": f"retry-{event.attempt}"})
            )
        self.failed_events = {}
        await self.drain()

    def assert_file_ok(self):
        assert ("finalize", 0) not in self.failed_events
        assert self.doc["status"] == "PROCESSED"
        assert {status for _topic, status in self.kms} == {"PROCESSED"}

    def artifacts_left(self):
        return (self.store.root_dir / DOC).exists()


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("PIPELINE_MAX_STAGE_RETRY_ATTEMPTS", "5")
    monkeypatch.setenv("PIPELINE_VECTOR_UPSERT_RETRY_ATTEMPTS", "1")
    monkeypatch.delenv("PIPELINE_GRAPH_MAX_ATTEMPTS", raising=False)
    monkeypatch.delenv("PIPELINE_CLEANUP_ARTIFACTS_ON_FINALIZE", raising=False)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


@pytest.mark.asyncio
async def test_file_is_processed_before_the_graph_and_kms_hears_again_after_it(world):
    await world.start(StageName.CHUNK_EMBEDDING)
    world.assert_file_ok()
    assert len(world.kms) == 1
    assert world.artifacts_left()

    await world.start(StageName.ENTITY_EXTRACTION)
    world.assert_file_ok()
    assert len(world.kms) == 2
    assert sorted(world.merged) == CHUNKS
    assert not world.artifacts_left()


@pytest.mark.asyncio
async def test_graph_that_finishes_first_waits_for_the_chunks(world):
    await world.start(StageName.ENTITY_EXTRACTION)
    assert world.kms == []
    assert world.artifacts_left()

    await world.start(StageName.CHUNK_EMBEDDING)
    world.assert_file_ok()
    assert not world.artifacts_left()


@pytest.mark.asyncio
async def test_llm_outage_leaves_the_file_processed_and_the_graph_recovers(world):
    world.failing_chunks = set(CHUNKS)
    await world.start()
    world.assert_file_ok()
    for _ in range(4):  # longer than the limit of the other stages
        await world.sweep()
    world.assert_file_ok()
    assert world.merged == []
    assert world.failed_events

    world.failing_chunks = set()
    await world.sweep()
    world.assert_file_ok()
    assert sorted(world.merged) == CHUNKS
    assert not world.failed_events


@pytest.mark.asyncio
async def test_graph_gives_up_without_touching_the_file(world):
    world.failing_chunks = set(CHUNKS)
    await world.start()
    for _ in range(graph_max_attempts() + 2):
        await world.sweep()
    world.assert_file_ok()
    assert world.rag._process_extract_entities.await_count == graph_max_attempts()


@pytest.mark.asyncio
async def test_neo4j_outage_leaves_the_file_processed_and_the_graph_recovers(world):
    world.neo4j_up = False
    await world.start()
    world.assert_file_ok()
    assert world.merged == []

    world.neo4j_up = True
    await world.sweep()
    world.assert_file_ok()
    assert sorted(world.merged) == CHUNKS


@pytest.mark.asyncio
async def test_a_chunk_that_keeps_failing_does_not_cost_the_others(world):
    world.failing_chunks = {CHUNKS[1]}
    await world.start()
    await world.sweep()
    assert world.merged == []
    await world.sweep()

    world.assert_file_ok()
    assert sorted(world.merged) == [CHUNKS[0], CHUNKS[2], CHUNKS[3]]
    outputs = await world.coordinator.get_stage_outputs(DOC, StageName.ENTITY_EXTRACTION)
    assert [a.metadata.get("failed_chunk_ids") for a in outputs if a.kind == "extraction"] == [[CHUNKS[1]]]
    assert world.artifacts_left()  # needed to run the missing chunk again


@pytest.mark.asyncio
async def test_deleted_document_stops_the_graph_quietly(world):
    world.delete_during_extraction = True
    await world.start()
    assert not world.failed_events
    assert {status for _topic, status in world.kms} == {"PROCESSED"}
    assert await world.coordinator.are_stages_complete(DOC, [StageName.ENTITY_EXTRACTION])
    assert world.merged == []


@pytest.mark.asyncio
async def test_graph_of_replaced_chunks_does_not_run(world):
    world.rag.text_chunks.db.query = AsyncMock(return_value=None)
    await world.start(StageName.ENTITY_EXTRACTION)
    world.rag._process_extract_entities.assert_not_awaited()
    assert not world.failed_events


@pytest.mark.asyncio
async def test_milvus_outage_fails_the_file_only_after_the_last_attempt(world):
    world.milvus_error = RuntimeError("Fail connecting to server on 10.0.0.1:19531")
    await world.start(StageName.CHUNK_EMBEDDING)
    for _ in range(3):
        await world.sweep()
        assert world.doc["status"] == "CHUNKING" and world.kms == []
    await world.sweep()
    assert world.doc["status"] == "FAILED"
    assert [status for _topic, status in world.kms] == ["FAILED"]


@pytest.mark.asyncio
async def test_milvus_outage_that_ends_is_invisible(world):
    world.milvus_error = RuntimeError("Fail connecting to server on 10.0.0.1:19531")
    await world.start()
    world.milvus_error = None
    await world.sweep()
    world.assert_file_ok()


@pytest.mark.asyncio
async def test_content_error_that_is_not_an_outage_fails_the_file_at_once(world):
    world.milvus_error = ValueError("bad vector")
    await world.start(StageName.CHUNK_EMBEDDING)
    assert world.doc["status"] == "FAILED"


@pytest.mark.asyncio
async def test_legal_documents_keep_the_joined_pipeline(tmp_path):
    legal = World(tmp_path, doc_type="legal")
    legal.failing_chunks = {CHUNKS[0]}
    await legal.start()
    assert legal.doc["status"] == "FAILED"
    assert [status for _topic, status in legal.kms] == ["FAILED"]


def test_outage_detection():
    def wrapped(cause):
        try:
            raise RuntimeError(f"Error reading original file: {cause}") from cause
        except RuntimeError as exc:
            return exc

    assert is_outage(wrapped(ConnectionError("refused")))
    assert is_outage(wrapped(TimeoutError()))
    assert not is_outage(wrapped(FileNotFoundError("File not found in MinIO")))
    assert not is_outage(RuntimeError("Text extraction failed for file api-500-embedding.pdf"))


@pytest.mark.parametrize(
    "profile, uses_graph",
    [
        ("extraction", False),
        ("chunking", False),
        ("chunk_embedding", False),
        ("finalize", False),
        ("entity_extraction", True),
        ("kg_merge", True),
        ("kg_embedding", True),
        (None, True),
    ],
)
@pytest.mark.asyncio
async def test_only_graph_stages_and_the_api_connect_to_neo4j(profile, uses_graph):
    rag = MagicMock(_storages_status=StoragesStatus.INITIALIZED, _initialized_storage_names=set())
    for name in (
        "full_docs text_chunks full_entities full_relations entity_chunks relation_chunks entities_vdb "
        "relationships_vdb chunks_vdb chunk_entity_relation_graph llm_response_cache doc_status"
    ).split():
        getattr(rag, name).initialize = AsyncMock()
    await LightRAG.initialize_storages(rag, profile=profile)
    assert rag.chunk_entity_relation_graph.initialize.await_count == int(uses_graph)
    rag.doc_status.initialize.assert_awaited_once()


@pytest.mark.asyncio
async def test_extract_entities_reports_the_failed_chunks(monkeypatch):
    import asyncio

    from lightrag import operate
    from lightrag.utils import Tokenizer

    class Characters:
        def encode(self, text):
            return [ord(c) for c in text]

        def decode(self, tokens):
            return "".join(map(chr, tokens))

    async def llm(prompt, *args, **kwargs):
        if "POISON" in prompt:
            raise RuntimeError("bad request")
        return "entity<|#|>An<|#|>person<|#|>An is a person\n<|COMPLETE|>"

    monkeypatch.setenv("ENTITY_EXTRACTION_FAIL_ON_ALL_CHUNKS_FAILED", "true")
    monkeypatch.setenv("LLM_EXTRACT_MODEL_CONTEXT_TOKENS", "1000000")
    status = {"latest_message": "", "history_messages": []}
    results = await operate.extract_entities(
        {
            CHUNKS[0]: {"content": "An", "tokens": 1, "file_path": "a"},
            CHUNKS[1]: {"content": "POISON", "tokens": 1, "file_path": "a"},
        },
        {
            "llm_model_func": llm,
            "entity_extract_max_gleaning": 0,
            "addon_params": {
                "entity_extraction_skip_failed_chunks": True,
                "entity_extraction_caller_handles_failures": True,
            },
            "tokenizer": Tokenizer("chars", Characters()),
            "llm_model_max_async": 2,
        },
        pipeline_status=status,
        pipeline_status_lock=asyncio.Lock(),
    )
    assert status["failed_chunk_ids"] == [CHUNKS[1]]
    assert [set(nodes) for nodes, _edges in results if nodes] == [{"An"}]


@pytest.mark.asyncio
async def test_deleted_workspace_stops_the_graph_quietly(world):
    async def workspace_gone(*_args, **_kwargs):
        raise UnknownWorkspaceError("Workspace ws not found in the configured databases")

    await world.start(StageName.CHUNK_EMBEDDING)
    world.runner.context.rag_factory = workspace_gone
    await world.start(StageName.ENTITY_EXTRACTION)

    assert not world.failed_events
    assert await world.coordinator.are_stages_complete(DOC, [StageName.ENTITY_EXTRACTION])


@pytest.mark.asyncio
async def test_a_database_error_is_not_a_deleted_workspace(world):
    async def database_down(*_args, **_kwargs):
        raise ConnectionError("connection refused")

    await world.start(StageName.CHUNK_EMBEDDING)
    world.runner.context.rag_factory = database_down
    await world.start(StageName.ENTITY_EXTRACTION)

    assert (StageName.ENTITY_EXTRACTION, 0) in world.failed_events
