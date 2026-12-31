import asyncio

import fitz
import pytest

from lightrag.pipeline.stages import extraction


def _pdf(pages: int) -> bytes:
    with fitz.open() as doc:
        for _ in range(pages):
            doc.new_page(width=200, height=200)
        return doc.tobytes()


def _batch_number(file_name: str) -> int:
    return int(file_name.rsplit("_", 1)[1].split(".")[0])


@pytest.mark.asyncio
async def test_two_batches_run_at_once_and_pages_stay_in_order(monkeypatch):
    running, most_running, pages = 0, 0, []

    async def fake_extract(content, file_name):
        nonlocal running, most_running
        running += 1
        most_running = max(most_running, running)
        with fitz.open("pdf", content) as doc:
            pages.append(doc.page_count)
        number = _batch_number(file_name)
        # Odd batches are slower, so later batches finish before earlier ones
        await asyncio.sleep(0.05 if number % 2 else 0.01)
        running -= 1
        return f"text {number}", "markdown"

    monkeypatch.setattr(extraction, "extract_content", fake_extract)
    monkeypatch.setattr(extraction, "_extract_pdf_text_layer", lambda data, name: None)

    text = await extraction._extract_pdf_content(_pdf(43), "scan.pdf")

    assert most_running == 2
    assert sorted(pages) == [3, 10, 10, 10, 10]
    assert text == "\n\n".join(
        f"<!-- OCR batch {n}, pages {start}-{end} -->\n\ntext {n}"
        for n, (start, end) in enumerate(
            [(1, 10), (11, 20), (21, 30), (31, 40), (41, 43)], start=1
        )
    )


@pytest.mark.asyncio
async def test_failed_batch_fails_the_file_and_stops_the_other_batches(monkeypatch):
    started, cancelled = [], []

    async def fake_extract(content, file_name):
        number = _batch_number(file_name)
        started.append(number)
        if number == 2:
            await asyncio.sleep(0.01)
            raise ValueError("ocr failed")
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.append(number)
            raise
        return "text", "markdown"

    monkeypatch.setattr(extraction, "extract_content", fake_extract)

    with pytest.raises(ValueError, match="ocr failed"):
        await extraction._extract_pdf_content_by_batches(
            _pdf(6), "scan.pdf", pages_per_batch=1
        )

    assert started == [1, 2]
    assert cancelled == [1]


@pytest.mark.asyncio
async def test_single_batch_file(monkeypatch):
    async def fake_extract(content, file_name):
        return "only page", "markdown"

    monkeypatch.setattr(extraction, "extract_content", fake_extract)

    text = await extraction._extract_pdf_content_by_batches(_pdf(1), "scan.pdf")

    assert text == "<!-- OCR batch 1, pages 1-1 -->\n\nonly page"
