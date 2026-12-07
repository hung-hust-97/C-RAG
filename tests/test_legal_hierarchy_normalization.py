import asyncio

from lightrag.legal_document import hierarchy


def test_normal_vietnamese_headings_remain_unchanged():
    tvpl = "bộ luật#2019-11-20#45/2019/qh14"
    ch = "Chương III. HỢP ĐỒNG LAO ĐỘNG"
    art = "Điều 35. Quyền đơn phương chấm dứt hợp đồng lao động của người lao động"
    n_ch = hierarchy._build_structural_node_name(tvpl, ch)
    n_art = hierarchy._build_structural_node_name(n_ch, art)
    assert n_ch == f"{tvpl}#{ch}"
    assert n_art == f"{tvpl}#{ch}#{art}"
    assert len(n_art.encode("utf-8")) <= hierarchy.MAX_STRUCTURE_NODE_BYTES


def test_overlong_headings_are_capped_within_milvus_limit_and_collision_free():
    tvpl = "nghị định#2004-12-14#208/2004/nđ-cp"
    long_base = "Điều 3. Mức bình quân tiền lương tháng đóng bảo hiểm xã hội làm căn cứ tính lương hưu " * 12
    n1 = hierarchy._build_structural_node_name(tvpl, long_base + " phần A")
    n2 = hierarchy._build_structural_node_name(tvpl, long_base + " phần B")
    assert len(n1.encode("utf-8")) <= hierarchy.MAX_STRUCTURE_NODE_BYTES
    assert len(n2.encode("utf-8")) <= hierarchy.MAX_STRUCTURE_NODE_BYTES
    assert n1 != n2


def test_append_legal_hierarchy_results_caps_all_deep_nodes_under_512_bytes(monkeypatch):
    async def _fake_meta(_doc_id):
        return ("quyết định#2003-06-13#82/2003/qđ-btc", "VALID", [])

    monkeypatch.setattr(hierarchy, "_load_legal_document_metadata", _fake_meta)
    long_ch = "CHƯƠNG 85 MÁY ĐIỆN VÀ THIẾT BỊ ĐIỆN " * 20
    long_art = "Điều 1. Nội dung điều quá dài do dính thân điều vào tiêu đề " * 20
    long_cl = "Khoản 1. Mô tả chi tiết danh mục hàng hóa biểu thuế " * 20
    long_pt = "Điểm a. Quy tắc cụ thể mặt hàng " * 20
    chunks = {
        "chunk-1": {
            "legal_document_id": 123,
            "context": {
                "chapter": long_ch,
                "article": long_art,
                "clauses": long_cl,
                "points": long_pt,
            },
        }
    }
    llm_results = [({"Người lao động": [{"entity_name": "Người lao động", "source_id": "chunk-1"}]}, {})]
    out = asyncio.run(hierarchy.append_legal_hierarchy_results(chunks, llm_results))
    h_nodes, h_edges = out[-1]
    assert len(h_nodes) == 5
    for node in h_nodes:
        assert len(node["entity_name"].encode("utf-8")) <= hierarchy.MAX_STRUCTURE_NODE_BYTES
    for edge in h_edges:
        assert len(edge["src_id"].encode("utf-8")) <= hierarchy.MAX_STRUCTURE_NODE_BYTES
        assert len(edge["tgt_id"].encode("utf-8")) <= hierarchy.MAX_STRUCTURE_NODE_BYTES
