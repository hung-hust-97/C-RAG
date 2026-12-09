from __future__ import annotations

from lightrag.legal_document.chunking import (
    build_html_structure_index,
    legal_chunking_html,
)


class WordTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


def _chunk(html: str) -> list[dict]:
    return legal_chunking_html(
        WordTokenizer(), html, chunk_token_size=500, chunk_overlap_token_size=50
    )


# Only some Tiểu mục carry an id (as in Bộ luật Dân sự 2015 on TVPL); the Mục
# headings around them have none.
PARTIAL_SECTION_IDS_HTML = """
<p id="chuong_xv">Chương XV</p>
<p id="chuong_15_name">QUY ĐỊNH CHUNG</p>
<p>Mục 3. BẢO ĐẢM THỰC HIỆN NGHĨA VỤ</p>
<p>Tiểu mục 1. QUY ĐỊNH CHUNG</p>
<p id="dieu_292">Điều 292. Biện pháp bảo đảm thực hiện nghĩa vụ</p>
<p>1. Cầm cố tài sản.</p>
<p id="muc_8">Tiểu mục 8. CẦM GIỮ TÀI SẢN</p>
<p id="dieu_346">Điều 346. Cầm giữ tài sản</p>
<p>1. Cầm giữ tài sản là việc bên có quyền đang nắm giữ hợp pháp tài sản.</p>
<p>Mục 4. TRÁCH NHIỆM DÂN SỰ</p>
<p id="dieu_351">Điều 351. Trách nhiệm dân sự do vi phạm nghĩa vụ</p>
<p>1. Bên có nghĩa vụ mà vi phạm nghĩa vụ thì phải chịu trách nhiệm dân sự.</p>
<p>Mục 7. HỢP ĐỒNG</p>
<p>Tiểu mục 1. GIAO KẾT HỢP ĐỒNG</p>
<p id="dieu_385">Điều 385. Khái niệm hợp đồng</p>
<p>1. Hợp đồng là sự thỏa thuận giữa các bên.</p>
<p id="chuong_xvi">Chương XVI</p>
<p id="dieu_430">Điều 430. Hợp đồng mua bán tài sản</p>
<p>1. Hợp đồng mua bán tài sản là sự thỏa thuận.</p>
"""


def test_section_headings_without_ids_open_their_unit_when_others_have_ids():
    chunks = _chunk(PARTIAL_SECTION_IDS_HTML)
    paths = {c["context"]["article"].split(".")[0]: c["parent_section"] for c in chunks}

    assert paths["Điều 292"] == (
        "Chương XV. QUY ĐỊNH CHUNG > Mục 3. BẢO ĐẢM THỰC HIỆN NGHĨA VỤ"
        " > Tiểu mục 1. QUY ĐỊNH CHUNG > Điều 292. Biện pháp bảo đảm thực hiện nghĩa vụ"
    )
    assert paths["Điều 346"] == (
        "Chương XV. QUY ĐỊNH CHUNG > Mục 3. BẢO ĐẢM THỰC HIỆN NGHĨA VỤ"
        " > Tiểu mục 8. CẦM GIỮ TÀI SẢN > Điều 346. Cầm giữ tài sản"
    )
    # A new Mục closes the previous Tiểu mục.
    assert paths["Điều 351"] == (
        "Chương XV. QUY ĐỊNH CHUNG > Mục 4. TRÁCH NHIỆM DÂN SỰ"
        " > Điều 351. Trách nhiệm dân sự do vi phạm nghĩa vụ"
    )
    assert paths["Điều 385"] == (
        "Chương XV. QUY ĐỊNH CHUNG > Mục 7. HỢP ĐỒNG > Tiểu mục 1. GIAO KẾT HỢP ĐỒNG"
        " > Điều 385. Khái niệm hợp đồng"
    )
    # A new Chương closes both Mục and Tiểu mục.
    assert paths["Điều 430"] == "Chương XVI > Điều 430. Hợp đồng mua bán tài sản"

    by_article = {c["context"]["article"].split(".")[0]: c for c in chunks}
    assert "Mục 4" not in by_article["Điều 346"]["content"]
    assert by_article["Điều 346"]["context"]["section"] == "Mục 3. BẢO ĐẢM THỰC HIỆN NGHĨA VỤ"
    assert by_article["Điều 346"]["context"]["subsection"] == "Tiểu mục 8. CẦM GIỮ TÀI SẢN"
    assert "subsection" not in by_article["Điều 351"]["context"]

    idx = build_html_structure_index(PARTIAL_SECTION_IDS_HTML)
    for num in ("292", "346", "351", "385", "430"):
        assert idx["article_num_to_parent_section"][num] == paths[f"Điều {num}"]


def test_prose_starting_with_muc_does_not_open_a_section_when_sections_have_ids():
    html = """
    <p id="chuong_1">Chương I. QUY ĐỊNH CHUNG</p>
    <p id="muc_1">Mục 1. PHẠM VI</p>
    <p id="dieu_1">Điều 1. Phạm vi điều chỉnh</p>
    <p>Mục 2 Chương này quy định chi tiết về hồ sơ.</p>
    <p>Mục tiêu của chính sách là bảo đảm quyền lợi.</p>
    """
    chunks = _chunk(html)

    assert len(chunks) == 1
    assert chunks[0]["parent_section"] == (
        "Chương I. QUY ĐỊNH CHUNG > Mục 1. PHẠM VI > Điều 1. Phạm vi điều chỉnh"
    )
    assert "Mục 2 Chương này" in chunks[0]["content"]


def test_section_name_block_merges_into_the_open_subsection():
    html = """
    <p id="chuong_1">Chương I</p>
    <p id="muc_1">Mục 1</p>
    <p id="muc_1_name">QUY ĐỊNH CHUNG VỀ BẢO ĐẢM</p>
    <p id="tieu_muc_2">Tiểu mục 2</p>
    <p id="tieu_muc_2_name">CẦM CỐ TÀI SẢN</p>
    <p id="dieu_309">Điều 309. Cầm cố tài sản</p>
    <p>1. Cầm cố tài sản là việc giao tài sản.</p>
    """
    chunks = _chunk(html)

    assert chunks[0]["parent_section"] == (
        "Chương I > Mục 1. QUY ĐỊNH CHUNG VỀ BẢO ĐẢM > Tiểu mục 2. CẦM CỐ TÀI SẢN"
        " > Điều 309. Cầm cố tài sản"
    )


def test_chapter_line_without_id_inside_an_appendix_keeps_the_appendix_unit():
    html = """
    <p id="chuong_1">Chương I. QUY ĐỊNH CHUNG</p>
    <p id="dieu_1">Điều 1. Phạm vi điều chỉnh</p>
    <p>1. Nội dung điều một.</p>
    <p id="chuong_pl_2">PHỤ LỤC 02: HƯỚNG DẪN GHI GIẤY BÁO TỬ</p>
    <p>CHƯƠNG I. HƯỚNG DẪN CẤP GIẤY BÁO TỬ</p>
    <p>1. Bản hiển thị dữ liệu điện tử.</p>
    """
    chunks = _chunk(html)

    assert chunks[-1]["parent_section"].startswith("PHỤ LỤC 02")
    assert "CHƯƠNG I. HƯỚNG DẪN CẤP GIẤY BÁO TỬ" in chunks[-1]["content"]


def test_bare_heading_lines_without_ids_stay_content_when_the_level_has_ids():
    # Table-of-contents entries and form labels: label and number with no title.
    html = """
    <p>CHƯƠNG I</p>
    <p>CHƯƠNG II</p>
    <p id="chuong_1">Chương I. QUY ĐỊNH CHUNG</p>
    <p id="muc_1">Mục 1. HỒ SƠ</p>
    <p id="dieu_21">Điều 21. Hiệu lực thi hành</p>
    <p>1. Thông tư này có hiệu lực kể từ ngày ký.</p>
    <p>Mục II.</p>
    <p>Mục V.</p>
    """
    chunks = _chunk(html)

    assert chunks[-1]["parent_section"] == (
        "Chương I. QUY ĐỊNH CHUNG > Mục 1. HỒ SƠ > Điều 21. Hiệu lực thi hành"
    )
    assert "Mục II." in chunks[-1]["content"]
    assert all("CHƯƠNG II" not in (c["parent_section"] or "") for c in chunks)


# TVPL labels roman-numbered headings muc_N, and the document's own "Mục I",
# "Mục II" (some with ids, some without) sit below them.
ROMAN_DIVISION_HTML = """
<p id="muc_1">I- NHỮNG QUY ĐỊNH CHUNG</p>
<p id="dieu_1">Điều 1. Phạm vi</p>
<p>1. Nội dung điều một.</p>
<p id="muc_2">II- TUYỂN DỤNG VÀ SỬ DỤNG CÔNG CHỨC</p>
<p>Mục I. ĐIỀU KIỆN THI TUYỂN, TUYỂN DỤNG</p>
<p id="dieu_2">Điều 2. Điều kiện</p>
<p>1. Nội dung điều hai.</p>
<p id="muc_3">Mục III. VỀ TUYỂN DỤNG, NHẬN VIỆC</p>
<p id="dieu_3">Điều 3. Nhận việc</p>
<p>1. Nội dung điều ba.</p>
<p id="muc_4">IV. ĐIỀU KHOẢN THI HÀNH</p>
<p id="dieu_4">Điều 4. Hiệu lực</p>
<p>1. Nội dung điều bốn.</p>
"""


def test_mục_nests_under_an_unlabelled_roman_numbered_heading():
    chunks = _chunk(ROMAN_DIVISION_HTML)
    paths = [c["parent_section"] for c in chunks]

    assert paths == [
        "I- NHỮNG QUY ĐỊNH CHUNG > Điều 1. Phạm vi",
        "II- TUYỂN DỤNG VÀ SỬ DỤNG CÔNG CHỨC > Mục I. ĐIỀU KIỆN THI TUYỂN, TUYỂN DỤNG"
        " > Điều 2. Điều kiện",
        "II- TUYỂN DỤNG VÀ SỬ DỤNG CÔNG CHỨC > Mục III. VỀ TUYỂN DỤNG, NHẬN VIỆC"
        " > Điều 3. Nhận việc",
        # A new roman-numbered heading closes the open Mục.
        "IV. ĐIỀU KHOẢN THI HÀNH > Điều 4. Hiệu lực",
    ]
    assert chunks[1]["context"]["division"] == "II- TUYỂN DỤNG VÀ SỬ DỤNG CÔNG CHỨC"
    assert chunks[1]["context"]["section"] == "Mục I. ĐIỀU KIỆN THI TUYỂN, TUYỂN DỤNG"

    idx = build_html_structure_index(ROMAN_DIVISION_HTML)
    for i, num in enumerate(("1", "2", "3", "4")):
        assert idx["article_num_to_parent_section"][num] == paths[i]


def test_roman_numbered_headings_alone_keep_their_path():
    html = """
    <p id="chuong_1">Chương I. QUY ĐỊNH CHUNG</p>
    <p id="muc_1">I. PHẠM VI</p>
    <p id="dieu_1">Điều 1. Phạm vi điều chỉnh</p>
    <p>1. Nội dung điều một.</p>
    <p id="muc_2">II. ĐỐI TƯỢNG</p>
    <p id="dieu_2">Điều 2. Đối tượng áp dụng</p>
    <p>1. Nội dung điều hai.</p>
    """
    paths = [c["parent_section"] for c in _chunk(html)]

    assert paths == [
        "Chương I. QUY ĐỊNH CHUNG > I. PHẠM VI > Điều 1. Phạm vi điều chỉnh",
        "Chương I. QUY ĐỊNH CHUNG > II. ĐỐI TƯỢNG > Điều 2. Đối tượng áp dụng",
    ]
