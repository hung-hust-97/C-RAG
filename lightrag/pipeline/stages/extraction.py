import asyncio
import hashlib
import os
import re
import traceback
from datetime import datetime, timezone
from typing import Any

import fitz

try:
    import pymupdf4llm

    if hasattr(pymupdf4llm, "use_layout"):
        pymupdf4llm.use_layout(False)
except ImportError:
    pymupdf4llm = None

from lightrag.pipeline.models import PipelineStageEvent, StageName, StageResult
from lightrag.pipeline.stages.common import (
    check_duplicate_by_content_hash,
    get_rag_for_event,
    mark_document_as_duplicated,
    read_file_from_storage,
    read_legal_pdf_from_storage,
    update_document_metadata,
    update_legal_document_metadata,
    write_text_to_storage,
)
from lightrag.pipeline.stages.extractors import extract_content
from lightrag.utils import logger
from lightrag.utils_convert import convert_document
from lightrag.utils_pdf import iter_pdf_grayscale_batches

_OCR_PAGES_PER_BATCH = 10
# The OCR server runs two jobs at once (one per GPU); more would only queue there.
_OCR_PARALLEL_BATCHES = 2


def _create_markdown_content(content: str, title: str, add_title: bool) -> str:
    """Tạo nội dung Markdown với Frontmatter."""
    current_time = datetime.now(timezone.utc).isoformat()
    frontmatter = f'---\ntitle: "{title}"\ncreated_at: "{current_time}"\n---\n\n'

    cleaned_content = content
    if cleaned_content.startswith("---"):
        end_idx = cleaned_content.find("---", 3)
        if end_idx != -1:
            cleaned_content = cleaned_content[end_idx + 3 :].lstrip()

    if add_title and not cleaned_content.startswith("# "):
        cleaned_content = f"# {title}\n\n{cleaned_content}"

    return frontmatter + cleaned_content


async def run_extraction_stage(event: PipelineStageEvent, context: Any) -> StageResult:
    rag = await get_rag_for_event(context, event, profile=event.stage)
    document_id = event.doc_id
    workspace_id = event.workspace_id
    document_name = (
        event.metadata.get("document_name")
        or event.metadata.get("file_path")
        or document_id
    )
    doc_type = event.metadata.get("doc_type") or getattr(event, "doc_type", "general")

    logger.info(
        f"[Extract Stage] Processing document: {document_id} | "
        f"Workspace: {workspace_id} | Filename: {document_name} | Type: {doc_type}"
    )

    if doc_type == "legal":
        return await _run_legal_extraction_stage(event, document_id, workspace_id, rag)

    return await _run_general_extraction_stage(
        event, document_id, workspace_id, document_name, doc_type, rag
    )


def _legal_source_doc_id(event: PipelineStageEvent, document_id: str) -> str:
    legal_document_id = event.metadata.get("legal_document_id")
    if legal_document_id is not None:
        return str(legal_document_id)
    if document_id.startswith("legal-"):
        return document_id.removeprefix("legal-")
    return document_id


async def _run_general_extraction_stage(
    event: PipelineStageEvent,
    document_id: str,
    workspace_id: str,
    document_name: str,
    doc_type: str,
    rag: Any,
) -> StageResult:
    try:
        # Step 1: Read from MinIO
        file_bytes = await read_file_from_storage(
            workspace_id, doc_type, document_id, document_name
        )
    except Exception as e:
        error_msg = f"Error reading original file from MinIO: {e}"
        logger.error(error_msg)
        raise RuntimeError(error_msg) from e

    try:
        # Step 2: OCR / Extract
        if document_name.lower().endswith(".pdf"):
            content = await _extract_pdf_content(file_bytes, document_name)
        else:
            content, _ = await extract_content(file_bytes, document_name)
    except Exception as e:
        error_msg = f"Text extraction failed for file {document_name}: {e}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        raise RuntimeError(error_msg) from e

    # Step 3: Check duplicates
    content_hash = hashlib.md5(content.encode("utf-8")).hexdigest()
    duplicate_id = await check_duplicate_by_content_hash(content_hash, workspace_id)

    if duplicate_id and duplicate_id != document_id:
        logger.warning(
            f"[Extract Stage] Content duplicate found! This matches document_id: {duplicate_id}"
        )
        await mark_document_as_duplicated(document_id, workspace_id)
        # Finalize since it's duplicate
        next_event = event.next_event(StageName.FINALIZE)
        next_event.status = "DUPLICATED"
        return StageResult(
            message=f"Duplicate of {duplicate_id}", next_events=[next_event]
        )

    # Step 4: Write to full_docs
    title = document_name.rsplit(".", 1)[0]
    md_content = _create_markdown_content(content, title, add_title=True)
    await rag.full_docs.upsert(
        {document_id: {"content": md_content, "doc_type": doc_type}}
    )

    # Step 5: Inject extraction metadata into event for KMS callback
    content_path = f"full_docs/{workspace_id}/{document_id}/{document_id}.md"
    content_summary = (
        content[:200].replace("\n", " ") + "..."
        if len(content) > 200
        else content.replace("\n", " ")
    )
    event.metadata["content_path"] = content_path
    event.metadata["content_hash"] = content_hash
    event.metadata["content_length"] = len(content)
    event.metadata["content_summary"] = content_summary

    await write_text_to_storage(
        content_path,
        md_content,
        content_type="text/markdown; charset=utf-8",
    )

    await update_document_metadata(
        document_id=document_id,
        workspace_id=workspace_id,
        content_path=content_path,
        content_hash=content_hash,
        content_length=len(content),
        content_summary=content_summary,
    )

    next_events = []
    if str(event.metadata.get("status", "")).upper() == "FAILED":
        next_events.append(event.next_event(StageName.CHUNKING))

    logger.info(
        "[Extract Stage] Document extracted; waiting for KMS chunking approval doc_id=%s content_path=%s",
        document_id,
        content_path,
    )
    return StageResult(
        next_events=next_events,
        message="Extraction completed successfully; reported EXTRACTED to KMS",
    )


async def _run_legal_extraction_stage(
    event: PipelineStageEvent,
    document_id: str,
    workspace_id: str,
    rag: Any,
) -> StageResult:
    legal_source_id = _legal_source_doc_id(event, document_id)
    try:
        legal_document_id = int(legal_source_id)
    except (TypeError, ValueError):
        error_msg = (
            "Legal extraction requires numeric legal_document_id "
            f"for tbl_legal_document lookup, got {legal_source_id!r}"
        )
        logger.error(error_msg)
        raise ValueError(error_msg)
    pdf_name = f"law_{legal_source_id}.pdf"

    try:
        file_bytes = await read_legal_pdf_from_storage(legal_source_id)
    except Exception as e:
        error_msg = f"Error reading legal PDF from MinIO: {e}"
        logger.error(error_msg)
        raise RuntimeError(error_msg) from e

    try:
        if pdf_name.lower().endswith(".pdf"):
            markdown_content = await _extract_pdf_content(file_bytes, pdf_name)
        else:
            markdown_content, _ = await extract_content(file_bytes, pdf_name)
    except Exception as e:
        error_msg = f"Legal OCR extraction failed for {pdf_name}: {e}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        raise RuntimeError(error_msg) from e

    html_content = convert_document(markdown_content)

    # Save to MinIO at legal_docs/{workspace_name}/{doc_id}/{doc_id}.html
    workspace_name = event.metadata.get("workspace_name")
    if not workspace_name:
        try:
            import uuid

            clean_id = str(workspace_id).split(":")[-1]
            if len(clean_id.replace("-", "")) == 32:
                workspace_uuid = uuid.UUID(clean_id)
            else:
                workspace_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, str(workspace_id))

            db = getattr(getattr(rag, "doc_status", None), "db", None) or getattr(
                getattr(rag, "full_docs", None), "db", None
            )
            if db is not None:
                row = await db.query(
                    "SELECT name FROM tbl_workspace WHERE id = $1", [workspace_uuid]
                )
                if row and isinstance(row, dict):
                    workspace_name = row.get("name")
        except Exception as e:
            logger.warning(f"Failed to query workspace name from DB: {e}")

    if not workspace_name:
        workspace_name = "unknown"

    content_path = (
        f"legal_docs/{workspace_name}/{legal_source_id}/{legal_source_id}.html"
    )

    await write_text_to_storage(
        content_path,
        html_content,
        content_type="text/html; charset=utf-8",
    )

    # Inject path for KMS Kafka consumer callback synchronization
    event.metadata["content_path"] = content_path

    await update_legal_document_metadata(
        legal_document_id,
        workspace_id,
        content_path,
    )

    next_events = []
    if str(event.metadata.get("status", "")).upper() == "FAILED":
        next_events.append(event.next_event(StageName.CHUNKING))

    logger.info(
        "[Extract Stage] Legal document extracted to HTML; waiting for KMS chunking approval doc_id=%s legal_document_id=%s content_path=%s",
        document_id,
        legal_document_id,
        content_path,
    )
    return StageResult(
        next_events=next_events,
        message="Legal extraction completed successfully; reported EXTRACTED to KMS",
    )


_TEXT_LAYER_MIN_PAGE_CHARS = 100
_TEXT_LAYER_MIN_PAGE_SHARE = 0.9
# Characters that legacy Vietnamese font encodings (TCVN3/VNI) leave in a text layer.
_LEGACY_FONT_MARKERS = set("¸µ¶·¹¨®©ª«¬¯°±²³´½¾¿ÆÇÐÑØÞßæçðñøþ")
# Letters carrying Vietnamese diacritics. Well-formed Vietnamese text has >= ~0.22 of its
# letters in this set; a text layer with a broken font mapping ("CQNG HoA xA H(H CHU NGHiA")
# keeps the letters but loses the marks, which the legacy-marker check above does not catch.
_VI_MARKED_LETTERS = set(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
)
_MIN_VI_MARKED_RATIO = 0.20
_OCR_MIN_RATIO_GAIN = 0.05
_ENGLISH_STOPWORDS = frozenset(
    "the of and is for with by that this are shall from which be or not any as".split()
)
_ENGLISH_MIN_STOPWORD_SHARE = 0.06


def _text_layer_is_usable(page_texts: list[str]) -> tuple[bool, str]:
    """Return (usable, reason) for a PDF text layer."""
    if not page_texts:
        return False, "no pages"
    pages_with_text = sum(
        1 for t in page_texts if len(t.strip()) >= _TEXT_LAYER_MIN_PAGE_CHARS
    )
    if pages_with_text < _TEXT_LAYER_MIN_PAGE_SHARE * len(page_texts):
        return False, f"only {pages_with_text}/{len(page_texts)} pages have text"
    full = "".join(page_texts)
    letters = sum(1 for ch in full if ch.isalpha()) or 1
    legacy = sum(1 for ch in full if ch in _LEGACY_FONT_MARKERS)
    if legacy / letters > 0.01:
        return False, f"legacy font encoding suspected ({legacy} marker chars)"
    broken = sum(1 for ch in full if ch == "\ufffd" or "\ue000" <= ch <= "\uf8ff")
    if broken / max(len(full), 1) > 0.005:
        return False, f"unmapped glyphs ({broken})"
    return True, f"{pages_with_text}/{len(page_texts)} pages have text"


def _extract_pdf_text_layer(file_bytes: bytes, pdf_name: str) -> str | None:
    """Markdown from the PDF's own text layer, or None when OCR is needed."""
    with fitz.open("pdf", file_bytes) as doc:
        page_texts = [page.get_text("text") for page in doc]
        usable, reason = _text_layer_is_usable(page_texts)
        if not usable:
            logger.info(
                "[Extract Stage] PDF text layer not usable for %s: %s",
                pdf_name,
                reason,
            )
            return None
        markdown = ""
        if pymupdf4llm is not None:
            try:
                markdown = pymupdf4llm.to_markdown(doc)
            except Exception as exc:
                logger.warning(
                    "[Extract Stage] pymupdf4llm failed for %s, using plain text: %s",
                    pdf_name,
                    exc,
                )
                markdown = ""
        content = (
            markdown
            if markdown and markdown.strip()
            else "\n\n".join(t.strip() for t in page_texts)
        )
        logger.info(
            "[Extract Stage] Using PDF text layer for %s: %s, chars=%s",
            pdf_name,
            reason,
            len(content),
        )
        return content


def _vi_marked_ratio(text: str) -> float:
    letters = [ch for ch in text.lower() if ch.isalpha()]
    return sum(ch in _VI_MARKED_LETTERS for ch in letters) / max(len(letters), 1)


def _looks_english(text: str) -> bool:
    words = re.findall(r"[a-z]+", text.lower())
    if len(words) < 50:
        return False
    return sum(w in _ENGLISH_STOPWORDS for w in words) / len(words) >= _ENGLISH_MIN_STOPWORD_SHARE


def _text_layer_lacks_diacritics(text: str) -> bool:
    """True when a text layer reads like Vietnamese stripped of its diacritics."""
    return _vi_marked_ratio(text) < _MIN_VI_MARKED_RATIO and not _looks_english(text)


async def _extract_pdf_content(file_bytes: bytes, pdf_name: str) -> str:
    if os.getenv("PIPELINE_PDF_TEXT_LAYER", "true").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }:
        try:
            content = await asyncio.to_thread(
                _extract_pdf_text_layer, file_bytes, pdf_name
            )
        except Exception as exc:
            logger.warning(
                "[Extract Stage] PDF text layer check failed for %s: %s",
                pdf_name,
                exc,
            )
            content = None
        if content and content.strip():
            if not _text_layer_lacks_diacritics(content):
                return content
            text_ratio = _vi_marked_ratio(content)
            logger.info(
                "[Extract Stage] PDF text layer of %s lacks Vietnamese diacritics (ratio=%.3f); trying OCR",
                pdf_name,
                text_ratio,
            )
            ocr_content = await _extract_pdf_content_by_batches(
                file_bytes,
                pdf_name,
                pages_per_batch=_OCR_PAGES_PER_BATCH,
                dpi=200,
                jpeg_quality=75,
                max_page_width_px=1400,
            )
            ocr_ratio = _vi_marked_ratio(ocr_content)
            # Other languages OCR to about the same ratio, so they keep their text layer.
            if ocr_ratio >= text_ratio + _OCR_MIN_RATIO_GAIN:
                logger.info(
                    "[Extract Stage] Using OCR for %s (diacritic ratio %.3f -> %.3f)",
                    pdf_name,
                    text_ratio,
                    ocr_ratio,
                )
                return ocr_content
            logger.info(
                "[Extract Stage] Keeping PDF text layer for %s (OCR diacritic ratio %.3f)",
                pdf_name,
                ocr_ratio,
            )
            return content
    return await _extract_pdf_content_by_batches(
        file_bytes,
        pdf_name,
        pages_per_batch=_OCR_PAGES_PER_BATCH,
        dpi=200,
        jpeg_quality=75,
        max_page_width_px=1400,
    )


async def _extract_pdf_content_by_batches(
    file_bytes: bytes,
    pdf_name: str,
    *,
    pages_per_batch: int = _OCR_PAGES_PER_BATCH,
    dpi: int = 130,
    jpeg_quality: int = 30,
    max_page_width_px: int = 1400,
) -> str:
    """
    Chuyển toàn bộ PDF sang grayscale, chia batch nhỏ,
    OCR song song tối đa _OCR_PARALLEL_BATCHES batch rồi nối markdown lại theo thứ tự trang.
    """
    contents: dict[int, str] = {}
    batches = iter_pdf_grayscale_batches(
        file_bytes,
        source_filename=pdf_name,
        pages_per_batch=pages_per_batch,
        dpi=dpi,
        jpeg_quality=jpeg_quality,
        max_page_width_px=max_page_width_px,
    )

    async def ocr_batches() -> None:
        # Workers share one iterator, so a batch is rendered only when a worker is free.
        for batch in batches:
            logger.info(
                "[Extract Stage] OCR PDF batch: "
                f"file={batch.filename}, pages={batch.start_page}-{batch.end_page}, "
                f"size={len(batch.content)} bytes"
            )

            batch_content, _ = await extract_content(
                batch.content,
                batch.filename,
            )

            if batch_content and batch_content.strip():
                contents[batch.index] = "\n\n".join(
                    [
                        f"<!-- OCR batch {batch.index}, pages {batch.start_page}-{batch.end_page} -->",
                        batch_content.strip(),
                    ]
                )

    workers = [asyncio.create_task(ocr_batches()) for _ in range(_OCR_PARALLEL_BATCHES)]
    try:
        await asyncio.gather(*workers)
    finally:
        # After a failure, stop the other batch before the file is reported or retried.
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)

    return "\n\n".join(contents[index] for index in sorted(contents)).strip()
