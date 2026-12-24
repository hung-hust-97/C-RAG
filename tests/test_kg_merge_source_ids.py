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
        return {
            key: self.edges.get(key) or self.edges[key[::-1]]
            for key in keys
            if key in self.edges or key[::-1] in self.edges
        }

    async def upsert_edges(self, edges):
        # Like Neo4j: one edge per pair, whatever its direction
        for src, tgt, data in edges:
            key = (tgt, src) if (tgt, src) in self.edges else (src, tgt)
            self.edges[key] = {**self.edges.get(key, {}), **data}


class _FakeChunkStorage:
    def __init__(self, chunk_ids=None):
        self.data = {k: {"chunk_ids": v} for k, v in (chunk_ids or {}).items()}

    async def get_by_id(self, key):
        return self.data.get(key)

    async def get_by_ids(self, keys):
        return [self.data.get(key) for key in keys]

    async def upsert(self, data):
        self.data.update(data)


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


async def _merge(
    chunk_results, graph, limit=50, method="FIFO", entity_chunks=None, relation_chunks=None
):
    config = {
        "source_ids_limit_method": method,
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
        entity_chunks_storage=entity_chunks,
        relation_chunks_storage=relation_chunks,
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


def _stored_node(*sources):
    return {
        "entity_id": MINISTRY,
        "entity_type": "ORG",
        "description": "Cơ quan ban hành",
        "source_id": GRAPH_FIELD_SEP.join(sources),
        "file_path": "old.html",
    }


@pytest.mark.parametrize("method", ["KEEP", "FIFO"])
@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ([], ["g0", "g1", "c0"]),
        (["g0"], ["g0", "g1", "c0"]),
        (["s0"], ["s0", "g0", "g1", "c0"]),
    ],
)
async def test_entity_keeps_sources_only_one_store_knows(method, stored, expected):
    graph = _FakeGraph({MINISTRY: _stored_node("g0", "g1")})
    chunks = _FakeChunkStorage({MINISTRY: stored} if stored else None)

    await _merge(
        [({MINISTRY: [_node(MINISTRY, "c0", "Mô tả mới")]}, {})],
        graph,
        method=method,
        entity_chunks=chunks,
    )

    assert _sources(graph.nodes[MINISTRY]) == expected
    assert chunks.data[MINISTRY]["chunk_ids"] == expected


@pytest.mark.parametrize("stored", [[], ["s0"]])
async def test_relation_keeps_sources_only_the_graph_knows(stored):
    graph = _FakeGraph()
    graph.edges[(DECREE, MINISTRY)] = {**_edge("g0", "Do Bộ ban hành", True)}
    key = operate.make_relation_chunk_key(DECREE, MINISTRY, directed=True)
    chunks = _FakeChunkStorage({key: stored} if stored else None)

    await _merge(
        [({}, {(DECREE, MINISTRY): [_edge("c0", "Mô tả mới", True)]})],
        graph,
        method="KEEP",
        relation_chunks=chunks,
    )

    assert _sources(graph.edges[(DECREE, MINISTRY)]) == [*stored, "g0", "c0"]


@pytest.mark.parametrize("stored", [[], ["s0"]])
async def test_endpoint_of_a_new_relation_keeps_its_graph_sources(stored):
    graph = _FakeGraph({MINISTRY: _stored_node("g0")})
    chunks = _FakeChunkStorage({MINISTRY: stored} if stored else None)

    await _merge(
        [({}, {(DECREE, MINISTRY): [_edge("c0", "Do Bộ ban hành", True)]})],
        graph,
        method="KEEP",
        entity_chunks=chunks,
    )

    assert _sources(graph.nodes[MINISTRY]) == [*stored, "g0", "c0"]


async def test_both_spellings_of_a_chunk_id_are_one_source():
    graph = _FakeGraph({MINISTRY: _stored_node("chunk-a", "chunk-b")})
    chunks = _FakeChunkStorage({MINISTRY: ["a", "b"]})

    await _merge(
        [({MINISTRY: [_node(MINISTRY, "chunk-a", "Mô tả mới")]}, {})],
        graph,
        limit=2,
        method="KEEP",
        entity_chunks=chunks,
    )

    node = graph.nodes[MINISTRY]
    assert _sources(node) == ["a", "b"]
    assert "Mô tả mới" in node["description"]


async def test_opposite_relations_of_one_pair_do_not_overwrite_each_other():
    graph = _FakeGraph()
    back = {**_edge("c1", "Bộ chịu sự điều chỉnh", True)}
    back.update(src_id=MINISTRY, tgt_id=DECREE, keywords="điều chỉnh")

    await _merge(
        [
            (
                {},
                {
                    (DECREE, MINISTRY): [_edge("c0", "Do Bộ ban hành", True)],
                    (MINISTRY, DECREE): [back],
                },
            )
        ],
        graph,
    )

    (edge,) = graph.edges.values()
    assert _sources(edge) == ["c0", "c1"]
    assert set(edge["description"].split(GRAPH_FIELD_SEP)) == {
        "Do Bộ ban hành",
        "Bộ chịu sự điều chỉnh",
    }
    assert set(edge["keywords"].split(",")) == {"ban hành", "điều chỉnh"}


async def test_full_chunk_list_does_not_block_what_the_graph_lacks():
    graph = _FakeGraph()
    key = operate.make_relation_chunk_key(DECREE, MINISTRY, directed=True)

    await _merge(
        [
            (
                {MINISTRY: [_node(MINISTRY, "c0", "Cơ quan ban hành")]},
                {(DECREE, MINISTRY): [_edge("c0", "Do Bộ ban hành", True)]},
            )
        ],
        graph,
        limit=2,
        method="KEEP",
        entity_chunks=_FakeChunkStorage({MINISTRY: ["s0", "s1"]}),
        relation_chunks=_FakeChunkStorage({key: ["s0", "s1"]}),
    )

    (edge,) = graph.edges.values()
    assert _sources(graph.nodes[MINISTRY]) == _sources(edge) == ["s0", "s1"]
    assert graph.nodes[MINISTRY]["description"] == "Cơ quan ban hành"
    assert edge["description"] == "Do Bộ ban hành"
