import pytest

from lightrag.legal_document.rule_extractor import (
    extract_legal_rule_entities,
    find_legal_authorities,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "Theo đề nghị của Bộ trưởng Bộ Tài chính hướng dẫn việc thu phí",
            ["Bộ Tài chính"],
        ),
        ("ỦY BAN NHÂN DÂN\nTỈNH ĐỒNG THÁP\n-------", ["Ủy ban nhân dân tỉnh Đồng Tháp"]),
        ("Uỷ ban nhân dân tỉnh Khánh Hoà ban hành", ["Ủy ban nhân dân tỉnh Khánh Hòa"]),
        ("Bộ Lao động – Thương binh và Xã hội", ["Bộ Lao động - Thương binh và Xã hội"]),
        ("BỘ VĂN HÓA, THỂ THAO VÀ DU LỊCH", ["Bộ Văn hóa, Thể thao và Du lịch"]),
        (
            "Bộ Khoa học - Công nghệ và Môi trường ban hành",
            ["Bộ Khoa học, Công nghệ và Môi trường"],
        ),
        ("Bộ GTVT và Bộ LĐ-TB&XH", ["Bộ Giao thông vận tải", "Bộ Lao động - Thương binh và Xã hội"]),
        (
            "Thủ tướng Chính phủ giao Văn phòng Chính phủ và Ngân hàng Nhà nước Việt Nam",
            ["Thủ tướng Chính phủ", "Văn phòng Chính phủ", "Ngân hàng Nhà nước Việt Nam"],
        ),
        ("Nghị định của Chính phủ; Chính phủ ban hành", ["Chính phủ"]),
    ],
)
def test_authorities_are_returned_under_their_canonical_name(text, expected):
    assert find_legal_authorities(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "toàn bộ tài chính của doanh nghiệp được công khai",
        "bộ phận của động cơ điện phòng nổ được thực hiện theo",
        "các cơ quan chính phủ và ủy ban nhân dân cấp xã",
        "Bộ đã tích cực triển khai",
    ],
)
def test_sentence_fragments_are_not_authorities(text):
    assert find_legal_authorities(text) == []


def test_rule_extraction_records_authorities_without_inventing_issues_relations():
    text = (
        "Căn cứ Nghị định số 15/2020/NĐ-CP; Bộ Y tế tiến hành cấp số lưu hành theo "
        "Thông tư số 12/2021/TT-BYT; Ủy ban nhân dân tỉnh Đồng Tháp phối hợp."
    )

    result = extract_legal_rule_entities(text, {})

    authorities = [e["name"] for e in result["entities"] if e["type"] == "LEGAL_AUTHORITY"]
    assert authorities == ["Bộ Y tế", "Ủy ban nhân dân tỉnh Đồng Tháp"]
    assert not [r for r in result["relations"] if r["type"] == "ISSUES"]
