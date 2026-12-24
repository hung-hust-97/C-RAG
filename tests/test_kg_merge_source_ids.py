"""Merging must keep every source chunk, even when descriptions repeat."""

from __future__ import annotations

import asyncio

import pytest

import lightrag.operate as operate
from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data

DECREE = "Nghị định 01/2026/NĐ-CP"
MINISTRY = "Bộ Xây dựng"


class _FakeGraph:
    def __init__(self, nodes=None):
        self.nodes = dict(nodes or {})
        self.edges = {}

    async def get_nodes_batch(self, names):
        return {name: self.nodes[name] for name in names if name in self.nodes}

    async def get_node(self, name):
        return self.nodes.get(name)

    async def upsert_node(self, name, node_data):
        self.nodes[name] = node_data

    async def upsert_nodes(self, nodes):
        self.nodes.update(nodes)

    async def get_edges_batch(self, pairs):
        keys = [(pair["src"], pair["tgt"]) for pair in pairs]
        return {key: self.edges[key] for key in keys if key in self.edges}

    async def upsert_edges(self, edges):
        for src, tgt, data in edges:
            self.edges[(src, tgt)] = data


class _CharTokenizer:
    def encode(self, text):
        return list(text)


@pytest.fixture(autouse=True)
def _shared_storage():
    initialize_share_data(1)
    yield
    finalize_share_data()


def _node(name, chunk_id, description, file_path="a.html"):
    return {
        "entity_name": name,
        "entity_type": "ORG",
        "description": description,
        "source_id": chunk_id,
        "file_path": file_path,
        "timestamp": 1,
    }


def _edge(chunk_id, description, directed):
    return {
        "src_id": DECREE,
        "tgt_id": MINISTRY,
        "weight": 1.0,
        "description": description,
        "keywords": "ban hành",
        "source_id": chunk_id,
        "file_path": "a.html",
        "directed": directed,
        "timestamp": 1,
    }


async def _merge(chunk_results, graph, limit=50):
    config = {
        "source_ids_limit_method": "FIFO",
        "max_source_ids_per_entity": limit,
        "max_source_ids_per_relation": limit,
        "tokenizer": _CharTokenizer(),
        "summary_context_size": 100_000,
        "summary_max_tokens": 100_000,
        "force_llm_summary_on_merge": 8,
        "workspace": "ws",
    }
    await operate.merge_nodes_and_edges(
        chunk_results=chunk_results,
        knowledge_graph_inst=graph,
        entity_vdb=None,
        relationships_vdb=None,
        global_config=config,
        doc_id="doc",
        pipeline_status={"latest_message": "", "history_messages": []},
        pipeline_status_lock=asyncio.Lock(),
    )


def _sources(record):
    return record["source_id"].split(GRAPH_FIELD_SEP)


async def test_entity_keeps_all_chunks_when_descriptions_repeat():
    graph = _FakeGraph()
    chunks = [f"c{i}" for i in range(10)]

    await _merge(
        [({MINISTRY: [_node(MINISTRY, c, "Cơ quan ban hành")]}, {}) for c in chunks],
        graph,
    )

    assert _sources(graph.nodes[MINISTRY]) == chunks
    assert graph.nodes[MINISTRY]["description"] == "Cơ quan ban hành"


@pytest.mark.parametrize("directed", [False, True])
async def test_relation_keeps_all_chunks_when_descriptions_repeat(directed):
    graph = _FakeGraph()
    chunks = [f"c{i}" for i in range(10)]

    await _merge(
        [
            ({}, {(DECREE, MINISTRY): [_edge(c, "Do Bộ ban hành", directed)]})
            for c in chunks
        ],
        graph,
    )

    (edge,) = graph.edges.values()
    assert _sources(edge) == chunks
    assert edge["description"] == "Do Bộ ban hành"


async def test_distinct_descriptions_are_each_kept_once():
    graph = _FakeGraph()
    descriptions = ["mô tả A", "mô tả B", "mô tả A", "mô tả B"]

    await _merge(
        [
            ({MINISTRY: [_node(MINISTRY, f"c{i}", d)]}, {})
            for i, d in enumerate(descriptions)
        ],
        graph,
    )

    node = graph.nodes[MINISTRY]
    assert _sources(node) == ["c0", "c1", "c2", "c3"]
    assert node["description"].split(GRAPH_FIELD_SEP) == ["mô tả A", "mô tả B"]


async def test_padded_descriptions_do_not_count_as_different():
    graph = _FakeGraph()

    await _merge(
        [
            ({MINISTRY: [_node(MINISTRY, "c0", "Cơ quan")]}, {}),
            ({MINISTRY: [_node(MINISTRY, "c1", " Cơ quan\n")]}, {}),
        ],
        graph,
    )

    node = graph.nodes[MINISTRY]
    assert _sources(node) == ["c0", "c1"]
    assert node["description"] == "Cơ quan"


async def test_new_chunks_are_added_to_an_existing_entity():
    graph = _FakeGraph(
        {
            MINISTRY: {
                "entity_id": MINISTRY,
                "entity_type": "ORG",
                "description": "Cơ quan ban hành",
                "source_id": GRAPH_FIELD_SEP.join(["old0", "old1"]),
                "file_path": "old.html",
            }
        }
    )

    await _merge(
        [
            ({MINISTRY: [_node(MINISTRY, c, "Cơ quan ban hành")]}, {})
            for c in ("c0", "c1")
        ],
        graph,
    )

    assert _sources(graph.nodes[MINISTRY]) == ["old0", "old1", "c0", "c1"]


async def test_source_limit_still_applies():
    graph = _FakeGraph()

    await _merge(
        [
            ({MINISTRY: [_node(MINISTRY, f"c{i}", "Cơ quan ban hành")]}, {})
            for i in range(10)
        ],
        graph,
        limit=3,
    )

    assert _sources(graph.nodes[MINISTRY]) == ["c7", "c8", "c9"]


async def test_merging_the_same_chunks_again_does_not_repeat_descriptions():
    graph = _FakeGraph()
    results = [
        (
            {MINISTRY: [_node(MINISTRY, c, d)]},
            {(DECREE, MINISTRY): [_edge(c, d, True)]},
        )
        for c, d in (("c0", "mô tả A"), ("c1", "mô tả B"))
    ]

    await _merge(results, graph)
    await _merge(results, graph)

    (edge,) = graph.edges.values()
    for record in (graph.nodes[MINISTRY], edge):
        assert _sources(record) == ["c0", "c1"]
        assert record["description"].split(GRAPH_FIELD_SEP) == ["mô tả A", "mô tả B"]


async def test_descriptions_already_repeated_in_the_graph_are_collapsed():
    graph = _FakeGraph(
        {
            MINISTRY: {
                "entity_id": MINISTRY,
                "entity_type": "ORG",
                "description": GRAPH_FIELD_SEP.join(["mô tả A", "mô tả A"]),
                "source_id": "old0",
                "file_path": "old.html",
            }
        }
    )

    await _merge([({MINISTRY: [_node(MINISTRY, "c0", "mô tả B")]}, {})], graph)

    assert graph.nodes[MINISTRY]["description"].split(GRAPH_FIELD_SEP) == [
        "mô tả A",
        "mô tả B",
    ]
