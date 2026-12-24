"""One numbered legal document must be one entity, however its name is written."""

import pytest

from lightrag.legal_document.document_names import (
    canonical_legal_document_name,
    canonicalize_legal_document_names,
)
from lightrag.legal_document.rule_extractor import extract_legal_rule_kg


@pytest.mark.parametrize(
    "name",
    [
        "Thông tư 52/2016/TT-BTC",
        "Thông Tư 52/2016/TT-BTC",
        "Thông Tư Số 52/2016/TT-BTC",
        "thông tư số: 52/2016/tt-btc",
        "THÔNG  TƯ 52/2016/TT-BTC",
        "Tho\u0302ng tư 52/2016/TT-BTC",
    ],
)
def test_spellings_of_one_document_share_a_name(name):
    assert canonical_legal_document_name(name) == "Thông tư 52/2016/TT-BTC"


@pytest.mark.parametrize(
    "name",
    [
        "Nghị định 01/2020/NĐ-CP của Chính phủ",
        "Khoản 2 Nghị định 01/2020/NĐ-CP",
        "Luật Bảo hiểm xã hội",
        "Quyết Định Hành Chính",
        "52/2016/TT-BTC",
        "Bộ Tài chính",
        "",
        None,
    ],
)
def test_other_names_are_unchanged(name):
    assert canonical_legal_document_name(name) == name


def test_different_document_types_stay_apart():
    joint = canonical_legal_document_name("Thông Tư Liên Tịch 05/2015/TTLT-BTC")
    assert joint == "Thông tư liên tịch 05/2015/TTLT-BTC"
    assert joint != canonical_legal_document_name("Thông tư 05/2015/TTLT-BTC")


def _node(name, chunk):
    return {"entity_name": name, "source_id": chunk, "description": chunk}


def _edge(src, tgt):
    return {"src_id": src, "tgt_id": tgt, "source_id": "c1", "description": "d"}


def test_results_are_joined_under_the_shared_name():
    a, b, same = "Luật Số 76/2025/QH15", "Luật 76/2025/QH15", "Luật 76/2025/QH15"
    results = [
        (
            {a: [_node(a, "c1")], b: [_node(b, "c2")]},
            {
                (a, "Chính phủ"): [_edge(a, "Chính phủ")],
                (b, "Chính phủ"): [_edge(b, "Chính phủ")],
                (a, b): [_edge(a, b)],
            },
        ),
        ([_node(a, "c3")], [_edge(a, "Chính phủ"), _edge(a, b)]),
    ]

    (nodes, edges), (node_list, edge_list) = canonicalize_legal_document_names(results)

    assert list(nodes) == [same]
    assert [n["source_id"] for n in nodes[same]] == ["c1", "c2"]
    assert {n["entity_name"] for n in nodes[same]} == {same}
    assert list(edges) == [(same, "Chính phủ")]
    assert [e["src_id"] for e in edges[(same, "Chính phủ")]] == [same, same]
    assert node_list[0]["entity_name"] == same
    assert [(e["src_id"], e["tgt_id"]) for e in edge_list] == [(same, "Chính phủ")]
    assert results[0][0][a][0]["entity_name"] == a


def test_rule_extractor_makes_one_entity_per_cited_document():
    text = "Căn cứ THÔNG TƯ số 52/2016/TT-BTC và Thông tư 52/2016/TT-BTC."

    nodes, edges = extract_legal_rule_kg("chunk-1", {"content": text})

    names = [n for n in nodes if "52/2016" in n and not n.startswith("Viện dẫn")]
    assert names == ["Thông tư 52/2016/TT-BTC"]
    assert all(e["keywords"] != "HAS_CODE" for v in edges.values() for e in v)
