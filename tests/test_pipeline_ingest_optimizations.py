from __future__ import annotations

import re
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kafka_worker import partitioned_publish, pipeline_sweeper
from lightrag.legal_document.chunking import (
    legal_chunking_html,
    legal_chunking_markdown,
    looks_like_html,
)
from lightrag.operate import general_semantic_chunking_markdown
from lightrag.pipeline.coordinator import ClaimStatus, PostgresPipelineCoordinator
from lightrag.pipeline.models import PipelineStageEvent, StageName
from lightrag.pipeline.stages.chunking import (
    _detach_stale_legal_chunks,
    _select_chunking_func,
)


class WordTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


# Same patterns the KMS Java LexicalChunkSearchClient runs against chunk content.
JAVA_ANCHOR_RE = re.compile(r"(id|name)=[\"'](dieu|khoan_[0-9]+_dieu)_(5)[\"']", re.I)
JAVA_HEADING_RE = re.compile(r"(^|[>\r\n])\s*[Đđ]iều\s+(5)([^0-9]|$)")

WORD_HTML = """<html><head><meta http-equiv="Content-Type" content="text/html">
<style><!-- @font-face {font-family:Helvetica;} p.MsoNormal {margin:0in;} --></style></head>
<body><!--VABWAFAATABfADIAMAAyADIAMAA2ADAAOQA=-->
<p class="MsoNormal" style="margin-top:6.0pt;text-align:justify"><a name="dieu_5"><b><span lang="VI" style="font-size:12.0pt">Điều 5. Phạm vi điều chỉnh</span></b></a></p>
<p class="MsoNormal" style="margin-top:6.0pt"><span lang="VI" style="font-size:12.0pt">1.&nbsp;Thông tư này quy định    về khai thuế.<o:p></o:p></span></p>
<table border="0" cellspacing="0" style="border-collapse:collapse"><tr><td width="223" valign="top" colspan="2" style="width:167.4pt">Bảng</td></tr></table>
</body></html>"""


def test_looks_like_html():
    assert looks_like_html(WORD_HTML)
    assert not looks_like_html("# Điều 1. Phạm vi\n1. Nội dung")
    assert not looks_like_html("")


def test_looks_like_html_skips_a_long_leading_style_block():
    css = "p.MsoNormal {margin:0in; font-family:Helvetica;}\n" * 1000
    word_export = f'<meta name="Generator" content="Microsoft Word 15"><style><!--{css}--></style>' + WORD_HTML
    assert len(css) > 20000
    assert looks_like_html(word_export)
    assert not looks_like_html(f"<!--{css}-->\n# Điều 1. Phạm vi")


def test_html_chunking_strips_styling_but_keeps_anchors_for_java_lookup():
    chunks = legal_chunking_html(WordTokenizer(), WORD_HTML, None, False, 0, 500)

    content = "\n".join(chunk["content"] for chunk in chunks)
    for noise in ("style=", "class=", "lang=", "font-face", "<meta", "<!--", "o:p", "<span"):
        assert noise not in content
    assert 'colspan="2"' in content
    assert JAVA_ANCHOR_RE.search(content)
    assert JAVA_HEADING_RE.search(content)
    assert chunks[0]["context"]["article"].startswith("Điều 5")
    assert chunks[0]["parent_section"] == "Điều 5. Phạm vi điều chỉnh"


def test_html_chunking_detects_articles_in_heading_tags():
    html = """<div>
    <h2><a name="dieu_1">Điều 1. Phạm vi điều chỉnh</a></h2>
    <p>Thông tư này hướng dẫn Điều 7, Điều 28 của Luật Quản lý thuế.</p>
    <h2><a name="dieu_2">Điều 2. Đối tượng áp dụng</a></h2>
    <p>1. Người nộp thuế.</p>
    </div>"""
    chunks = legal_chunking_html(WordTokenizer(), html, None, False, 0, 500)

    assert [c["context"]["article"] for c in chunks] == [
        "Điều 1. Phạm vi điều chỉnh",
        "Điều 2. Đối tượng áp dụng",
    ]


def _event(doc_type: str) -> PipelineStageEvent:
    return PipelineStageEvent(
        run_id="1",
        stage=StageName.CHUNKING,
        workspace_id="ws",
        doc_id="1",
        doc_type=doc_type,
        metadata={"doc_type": doc_type},
    )


def test_select_chunking_routes_legal_html_without_extension_to_html_chunker():
    title_without_extension = "Circular No. 39/2018/TT-BTC amendments"
    assert (
        _select_chunking_func(_event("legal"), None, title_without_extension, WORD_HTML)
        is legal_chunking_html
    )
    assert (
        _select_chunking_func(_event("legal"), None, title_without_extension, "# Điều 1")
        is legal_chunking_markdown
    )
    assert (
        _select_chunking_func(_event("general"), None, "notes", WORD_HTML)
        is general_semantic_chunking_markdown
    )


@pytest.mark.asyncio
async def test_rechunk_detaches_only_chunks_the_new_chunking_no_longer_produces():
    kept = "11111111-1111-5111-8111-111111111111"
    stale = "22222222-2222-5222-8222-222222222222"
    rag = MagicMock()
    rag.text_chunks.db.query = AsyncMock(return_value=[{"id": kept}, {"id": stale}])
    rag.text_chunks.db.execute = AsyncMock()
    rag.text_chunks.delete = AsyncMock()
    rag.chunks_vdb.delete = AsyncMock()

    detached = await _detach_stale_legal_chunks(rag, 42, [f"chunk-{kept}"])

    assert detached == [stale]
    assert rag.text_chunks.db.query.await_args.args[1] == [42]
    rag.text_chunks.db.execute.assert_awaited_once()
    exec_sql, exec_params = rag.text_chunks.db.execute.await_args.args
    assert "UPDATE tbl_lightrag_document_chunk SET legal_document_id = NULL" in exec_sql
    assert exec_params == [42, [stale]]
    rag.chunks_vdb.delete.assert_awaited_once_with([f"chunk-{stale}"])
    rag.text_chunks.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_rechunk_detach_is_noop_on_first_ingest():
    kept = "11111111-1111-5111-8111-111111111111"
    rag = MagicMock()
    rag.text_chunks.db.query = AsyncMock(return_value=[{"id": kept}])
    rag.text_chunks.db.execute = AsyncMock()
    rag.text_chunks.delete = AsyncMock()
    rag.chunks_vdb.delete = AsyncMock()

    assert await _detach_stale_legal_chunks(rag, 42, [f"chunk-{kept}"]) == []
    rag.text_chunks.db.execute.assert_not_awaited()
    rag.chunks_vdb.delete.assert_not_awaited()
    rag.text_chunks.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_rechunk_detach_is_noop_without_db_attribute():
    rag = SimpleNamespace(
        text_chunks=SimpleNamespace(upsert=AsyncMock()),
        chunks_vdb=SimpleNamespace(delete=AsyncMock()),
    )

    assert await _detach_stale_legal_chunks(rag, 42, ["chunk-1"]) == []
    rag.chunks_vdb.delete.assert_not_awaited()


def _stage_event(stage: StageName, workspace_id: str) -> PipelineStageEvent:
    return PipelineStageEvent(
        run_id="9", stage=stage, workspace_id=workspace_id, doc_id="9", doc_type="legal"
    )


@pytest.mark.asyncio
async def test_kg_merge_events_are_pinned_to_workspace_partition():
    producer = MagicMock()
    producer.partitions_for = AsyncMock(return_value={0, 1, 2, 3, 4, 5})
    producer.send_and_wait = AsyncMock()
    allocator = MagicMock()
    allocator.allocate = AsyncMock(return_value=4)

    workspace = "876268a8-0a3e-404a-b202-cbe0d76d3b57"
    expected = partitioned_publish.workspace_partition(workspace, 6)
    for _ in range(3):
        partition = await partitioned_publish.publish_pipeline_event(
            producer, allocator, "t", _stage_event(StageName.KG_MERGE, workspace)
        )
        assert partition == expected
    allocator.allocate.assert_not_awaited()

    partition = await partitioned_publish.publish_pipeline_event(
        producer, allocator, "t", _stage_event(StageName.KG_EMBEDDING, workspace)
    )
    assert partition == 4


@pytest.mark.asyncio
async def test_orphaned_kg_embedding_recovery_publishes_every_shard():
    artifacts = [
        {
            "uri": f"s3://dev/pipeline_tmp/7/kg_merge/7.kg-vector-payload.0000{i + 1}-of-00003.jsonl",
            "kind": "kg_vector_payload",
            "metadata": {"shard_index": i, "shard_count": 3},
        }
        for i in range(3)
    ] + [{"uri": "s3://dev/m.json", "kind": "manifest"}]
    db = MagicMock()
    db.query = AsyncMock(
        return_value=[
            {
                "run_id": "7",
                "workspace_id": "ws",
                "doc_id": "7",
                "artifacts_json": artifacts,
                "doc_type": "legal",
                "meta_doc_type": None,
                "legal_doc_id": "42",
                "document_name": "Thông tư",
                "file_path": None,
            }
        ]
    )
    db.execute = AsyncMock()
    publish = AsyncMock(return_value=3)

    with patch.object(pipeline_sweeper, "_get_db", AsyncMock(return_value=db)), patch.object(
        pipeline_sweeper, "_publish_stage_events", publish
    ):
        await pipeline_sweeper.sweep_orphaned_kg_embedding_documents()

    events = publish.await_args.args[0]
    assert [(e.shard_index, e.shard_count) for e in events] == [(0, 3), (1, 3), (2, 3)]
    assert [e.artifact_uri for e in events] == [a["uri"] for a in artifacts[:3]]
    inserted_shards = [call.args[1][3] for call in db.execute.await_args_list]
    assert inserted_shards == [0, 1, 2]
    pending_threshold = db.query.await_args.args[1][1]
    assert pending_threshold >= 3600


def _coordinator_with_stage_row(row: dict) -> tuple[PostgresPipelineCoordinator, MagicMock]:
    conn = MagicMock()
    conn.execute = AsyncMock()
    conn.fetchrow = AsyncMock(side_effect=[{"write_lock_generation_id": None}, row])

    @asynccontextmanager
    async def transaction():
        yield

    @asynccontextmanager
    async def acquire():
        yield conn

    conn.transaction = transaction
    db = MagicMock()
    db.pool.acquire = acquire

    coordinator = PostgresPipelineCoordinator(auto_create=False)
    coordinator._ensure_schema = AsyncMock()
    coordinator._db = AsyncMock(return_value=db)
    return coordinator, conn


@pytest.mark.asyncio
async def test_stale_running_stage_is_failed_once_retry_budget_is_exhausted(monkeypatch):
    monkeypatch.setenv("PIPELINE_MAX_STAGE_RETRY_ATTEMPTS", "5")
    coordinator, conn = _coordinator_with_stage_row(
        {"status": "running", "attempt": 5, "age_seconds": 999999}
    )

    claim = await coordinator._claim_once(_stage_event(StageName.CHUNK_EMBEDDING, "ws"))

    assert claim.status == ClaimStatus.FAILED_ATTEMPT_RECORDED
    sql = conn.execute.await_args.args[0]
    assert "status='failed'" in sql
    assert "StaleRunningRetryExhausted" in conn.execute.await_args.args[4]


@pytest.mark.asyncio
async def test_stale_running_stage_is_reclaimed_while_retry_budget_remains(monkeypatch):
    monkeypatch.setenv("PIPELINE_MAX_STAGE_RETRY_ATTEMPTS", "5")
    coordinator, conn = _coordinator_with_stage_row(
        {"status": "running", "attempt": 2, "age_seconds": 999999}
    )

    claim = await coordinator._claim_once(_stage_event(StageName.CHUNK_EMBEDDING, "ws"))

    assert claim.status == ClaimStatus.ACQUIRED
    assert "status='running'" in conn.execute.await_args.args[0]


def test_rechunk_event_uses_fresh_run_and_forces_processed_documents_through():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "rechunk_legal_documents",
        Path(__file__).resolve().parent.parent / "scripts" / "rechunk_legal_documents.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    template = {
        "workspace_id": "6b58a739-a0da-409e-beff-23bf2ae26272",
        "metadata": {
            "status": "CHUNKING",
            "content_path": "legal_docs/Xuất nhập khẩu/393779/393779.html",
            "input_artifact_uris": ["s3://old"],
        },
    }
    event = module.build_rechunk_event("393779", "other-ws", template, "20261123")

    assert event.run_id == "393779-rechunk-20261123"
    assert event.doc_id == "393779"
    assert event.stage == StageName.CHUNKING
    assert event.workspace_id == template["workspace_id"]
    assert event.metadata["force_rechunk"] is True
    assert event.metadata["legal_document_id"] == "393779"
    assert event.metadata["content_path"].endswith("393779.html")
    assert "input_artifact_uris" not in event.metadata and "status" not in event.metadata

    fallback = module.build_rechunk_event("7", "ws-7", None, "t")
    assert fallback.workspace_id == "ws-7" and fallback.metadata["doc_type"] == "legal"


def _general_sections(markdown: str, chunk_token_size: int = 500) -> list[str | None]:
    chunks = general_semantic_chunking_markdown(
        WordTokenizer(),
        markdown,
        chunk_token_size=chunk_token_size,
        chunk_overlap_token_size=0,
    )
    for chunk in chunks:
        section = chunk["parent_section"]
        assert chunk["content"].startswith(f"[{section}]") == (section is not None)
        assert " > ".join(chunk["context"]["breadcrumb"]) == (section or "")
    return [chunk["parent_section"] for chunk in chunks]


def test_general_chunk_spanning_sections_is_labelled_with_their_common_parent():
    markdown = """---
title: "01-Quy-che"
created_at: "2026-12-22T08:37:37+00:00"
---

# 01-Quy-che

CÔNG TY MẪU

# QUY CHẾ CÔNG TÁC PHÍ

## Điều 1. Phạm vi

Nội dung một.

## Điều 2. Phụ cấp

Nội dung hai.
"""
    assert _general_sections(markdown) == ["QUY CHẾ CÔNG TÁC PHÍ"]


def test_general_chunk_keeps_the_document_title_when_it_is_the_common_parent():
    markdown = """---
title: "Báo cáo"
created_at: "2026-12-22T08:37:37+00:00"
---

# Báo cáo

Mở đầu.

## Phần I

Nội dung.
"""
    assert _general_sections(markdown) == ["Báo cáo"]


def test_general_chunk_is_not_labelled_with_the_heading_that_starts_the_next_chunk():
    markdown = """# Quy chế

## Điều 1. Phạm vi

a b c d e f

## Điều 2. Phụ cấp

g h i j k l
"""
    assert _general_sections(markdown, chunk_token_size=14) == [
        "Quy chế > Điều 1. Phạm vi",
        "Quy chế > Điều 2. Phụ cấp",
    ]


def test_general_chunk_without_common_heading_has_no_label():
    assert _general_sections("# A\n\nmột\n\n# B\n\nhai\n") == [None]
    assert _general_sections("chỉ có văn bản\n") == [None]

