import html
import re

from lightrag.utils_convert import convert_document


def _text(doc_html: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", doc_html)))


def test_markdown_wrapped_number_line_does_not_swallow_the_body():
    md = "\n".join(
        [
            "##### **BỘ Y TẾ**",
            "##### Số: 12/QĐ-BYT",
            "**CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM**",
            "**Độc lập - Tự do - Hạnh phúc**",
            "_Hà Nội, ngày 25 tháng 3 năm 2016_",
            "**QUYẾT ĐỊNH**",
            "Điều 1. Ban hành quy chế khám bệnh.",
            "Điều 2. Quyết định có hiệu lực từ ngày ký.",
        ]
    )
    text = _text(convert_document(md))
    assert "Điều 1. Ban hành quy chế khám bệnh." in text
    assert "Điều 2. Quyết định có hiệu lực từ ngày ký." in text


def test_header_without_number_line_still_keeps_the_body():
    md = "\n".join(
        ["ỦY BAN NHÂN DÂN", "TỈNH LÀO CAI", "Chương I QUY ĐỊNH CHUNG", "Điều 1. Phạm vi điều chỉnh"]
    )
    text = _text(convert_document(md))
    assert "Chương I QUY ĐỊNH CHUNG" in text
    assert "Điều 1. Phạm vi điều chỉnh" in text


def test_content_after_signature_and_repeated_recipient_blocks_is_kept():
    md = "\n".join(
        [
            "BỘ NỘI VỤ",
            "Số: 1/QĐ-BNV",
            "Điều 1. Nội dung chính.",
            "Nơi nhận: - Như Điều 3;",
            "- Lưu: VT.",
            "BỘ TRƯỞNG",
            "Nguyễn Văn A",
            "PHỤ LỤC I",
            "Mẫu đơn đề nghị theo Cộng hòa xã hội chủ nghĩa Việt Nam.",
            "Nơi nhận:",
            "- Lưu: VP.",
            "KT. BỘ TRƯỞNG",
            "THỨ TRƯỞNG",
            "Trần Thị B",
            "PHỤ LỤC II",
        ]
    )
    out = convert_document(md)
    text = _text(out)
    for expected in [
        "Như Điều 3;",
        "PHỤ LỤC I",
        "Mẫu đơn đề nghị theo Cộng hòa xã hội chủ nghĩa Việt Nam.",
        "KT. BỘ TRƯỞNG",
        "THỨ TRƯỞNG",
        "Trần Thị B",
        "PHỤ LỤC II",
    ]:
        assert expected in text
    assert text.index("PHỤ LỤC I") < text.index("Trần Thị B") < text.index("PHỤ LỤC II")


def test_recipient_block_is_kept_when_document_ends_inside_it():
    text = _text(convert_document("BỘ TÀI CHÍNH\nSố: 2/BTC\nKính gửi: Sở Tài chính\n- các tỉnh"))
    assert "Sở Tài chính" in text
    assert "- các tỉnh" in text


class _WordTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


def test_converted_pdf_markdown_is_chunked_by_the_legal_html_chunker():
    from lightrag.legal_document.chunking import legal_chunking_html

    md = "\n".join(
        [
            "## **ỦY BAN NHÂN DÂN**",
            "## **TỈNH LÀO CAI**",
            "Số: 5/2026/QĐ-UBND",
            "**CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM**",
            "Lào Cai, ngày 2 tháng 3 năm 2026",
            "**QUYẾT ĐỊNH**",
            "**Điều 1.** Phạm vi điều chỉnh",
            "1. Quyết định này quy định về quản lý chợ trên địa bàn tỉnh.",
            "**Điều 2.** Hiệu lực thi hành",
            "Quyết định có hiệu lực kể từ ngày 15 tháng 3 năm 2026.",
        ]
    )
    chunks = legal_chunking_html(
        _WordTokenizer(), convert_document(md), chunk_token_size=500, chunk_overlap_token_size=50
    )
    text = " ".join(chunk["content"] for chunk in chunks)
    assert "quản lý chợ trên địa bàn tỉnh" in text
    assert "có hiệu lực kể từ ngày 15 tháng 3 năm 2026" in text
    assert any("Điều 2" in (chunk.get("parent_section") or chunk["content"]) for chunk in chunks)


def test_stray_angle_bracket_is_escaped_and_ocr_inline_tags_are_kept():
    out = convert_document("BỘ GIAO THÔNG\nSố: 3/BGTVT\nGiá trị <vịịịị ghi sai\n|268<br>832|<mark>Điều 5</mark>|")
    assert "Giá trị &lt;vịịịị ghi sai" in out
    assert "268<br>832" in out
    assert "<mark>Điều 5</mark>" in out
