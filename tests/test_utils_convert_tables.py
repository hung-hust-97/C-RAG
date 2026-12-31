"""Tables the OCR returns as HTML must stay tables, not become visible markup in the chunks."""

import pytest
from bs4 import BeautifulSoup

from lightrag.utils_convert import convert_document

TABLE = (
    '<table><tr><td rowspan="2">STT</td><td colspan="2">Giá < 5 & > 2</td></tr>'
    "<tr><td>Bùi Công Trùng<br>đoạn 1</td><td>3.100.000</td></tr></table>"
)


def _tables(markdown: str) -> list:
    page = convert_document(markdown)
    assert "&lt;t" not in page and "&lt;/t" not in page
    return [t for t in BeautifulSoup(page, "html.parser").find_all("table") if "STT" in t.text]


@pytest.mark.parametrize("before", ["", "Số: 1/QĐ\n", "QUYẾT ĐỊNH\nĐiều 1. Giá đất\n", "Kính gửi: Bộ A\n", "Nơi nhận:\n- Lưu: VT\n"])
@pytest.mark.parametrize("table", [TABLE, TABLE.replace("><", ">\n<"), TABLE.replace("<table>", '<table class="x" onclick="y">')])
def test_table_is_kept_wherever_it_appears(before, table):
    (parsed,) = _tables(f"{before}{table}\nĐiều 2. Hiệu lực")
    cells = parsed.find_all("td")
    assert [c.get_text(" ") for c in cells] == ["STT", "Giá < 5 & > 2", "Bùi Công Trùng đoạn 1", "3.100.000"]
    assert (cells[0]["rowspan"], cells[1]["colspan"]) == ("2", "2")
    assert parsed.attrs == {}


def test_text_around_a_table_on_the_same_line_is_kept():
    page = convert_document(f"QUYẾT ĐỊNH\nĐơn vị: đồng {TABLE} Ghi chú: tạm tính")
    text = BeautifulSoup(page, "html.parser").get_text(" ")
    assert text.index("Đơn vị: đồng") < text.index("STT") < text.index("Ghi chú: tạm tính")


def test_other_markup_in_a_cell_is_still_escaped():
    page = convert_document("QUYẾT ĐỊNH\n<table><tr><td>STT<script>x</script></td></tr></table>")
    assert "<script" not in page


def test_footnote_and_seal_wrappers_are_dropped_but_not_their_text():
    page = convert_document(
        'QUYẾT ĐỊNH\n<small><span class="docvortex-page-footnote" data-block-type="page_footnote">1 Bãi bỏ</span></small>'
        "\n<details>\n<summary>seal</summary>\nBỘ TÀI CHÍNH\n</details>"
    )
    assert "1 Bãi bỏ" in page and "BỘ TÀI CHÍNH" in page and "&lt;" not in page


def test_ocr_batch_markers_are_not_content():
    page = convert_document(
        "<!-- OCR batch 1, pages 1-10 -->\n\nBỘ TÀI CHÍNH\n\n<!-- OCR batch 2, pages 11-16 -->\n\nĐiều 1. Phạm vi"
    )
    assert "OCR batch" not in page
    assert "BỘ TÀI CHÍNH" in page and "Điều 1. Phạm vi" in page
