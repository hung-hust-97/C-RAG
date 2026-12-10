import pytest

from lightrag.pipeline.stages import extraction

GOOD_VI = (
    "Điều 1. Phạm vi điều chỉnh. Quyết định này quy định về quản lý, sử dụng ngân sách "
    "của ngành Tòa án nhân dân tối cao tại Hà Nội và Đà Nẵng trong năm tài chính. " * 20
)
GARBLED_VI = (
    "BQ NaNG NGHI P CQNG HoA xA H(H CHU NGHiA VI T NAM Doc lap Tu do Hanh phuc "
    "QUYET DJNH Phe duyet ke hoach cong bo nam 2012 cua Bo truong Bo Nong nghiep va "
    "Phat trien nong thon ve viec quan ly rui ro thien tai tai Viet Nam " * 20
)
ENGLISH = (
    "This Decree provides for the management of the state budget and the use of funds "
    "by the courts, which shall be applied from the date of signing and is binding on "
    "any agency that is responsible for the implementation of this Decree. " * 20
)


def _patch(monkeypatch, text_layer, ocr_text):
    calls = []
    monkeypatch.setattr(extraction, "_extract_pdf_text_layer", lambda data, name: text_layer)

    async def fake_ocr(data, name, **kwargs):
        calls.append(name)
        return ocr_text

    monkeypatch.setattr(extraction, "_extract_pdf_content_by_batches", fake_ocr)
    return calls


@pytest.mark.asyncio
async def test_text_layer_without_diacritics_is_replaced_by_ocr(monkeypatch):
    calls = _patch(monkeypatch, GARBLED_VI, GOOD_VI)
    assert await extraction._extract_pdf_content(b"%PDF", "law_1.pdf") == GOOD_VI
    assert calls == ["law_1.pdf"]


@pytest.mark.asyncio
async def test_good_vietnamese_text_layer_skips_ocr(monkeypatch):
    calls = _patch(monkeypatch, GOOD_VI, "unused")
    assert await extraction._extract_pdf_content(b"%PDF", "law_2.pdf") == GOOD_VI
    assert calls == []


@pytest.mark.asyncio
async def test_english_text_layer_skips_ocr(monkeypatch):
    calls = _patch(monkeypatch, ENGLISH, "unused")
    assert await extraction._extract_pdf_content(b"%PDF", "report.pdf") == ENGLISH
    assert calls == []


@pytest.mark.asyncio
async def test_text_layer_is_kept_when_ocr_is_not_better(monkeypatch):
    calls = _patch(monkeypatch, GARBLED_VI, GARBLED_VI + " ocr")
    assert await extraction._extract_pdf_content(b"%PDF", "law_3.pdf") == GARBLED_VI
    assert calls == ["law_3.pdf"]


@pytest.mark.asyncio
async def test_partially_recovered_ocr_still_beats_a_text_layer_with_no_diacritics(monkeypatch):
    partial = GARBLED_VI.replace("Doc lap Tu do Hanh phuc", "Độc lập Tự do Hạnh phúc").replace(
        "ve viec quan ly rui ro thien tai tai Viet Nam", "về việc quản lý rủi ro thiên tai tại Việt Nam"
    )
    calls = _patch(monkeypatch, GARBLED_VI, partial)
    assert 0.05 < extraction._vi_marked_ratio(partial) < extraction._MIN_VI_MARKED_RATIO
    assert await extraction._extract_pdf_content(b"%PDF", "law_4.pdf") == partial
    assert calls == ["law_4.pdf"]


def test_diacritic_ratio_separates_real_and_stripped_vietnamese():
    assert extraction._vi_marked_ratio(GOOD_VI) >= extraction._MIN_VI_MARKED_RATIO
    assert extraction._text_layer_lacks_diacritics(GARBLED_VI)
    assert not extraction._text_layer_lacks_diacritics(ENGLISH)
