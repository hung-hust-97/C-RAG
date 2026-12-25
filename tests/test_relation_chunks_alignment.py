"""Chunk list lookups must line up with the requested keys and never mix two names."""

import re

import pytest

from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.kg.postgres_impl import PGKVStorage, to_uuid
from lightrag.namespace import NameSpace
from lightrag.operate import prepare_pg_dual_write_records

WORKSPACE = "12bf1307-8455-4e6b-b0cf-e6dc16d7781f"
DECREE = "Nghị định 28/2012/NĐ-CP"
# Postgres keeps 1000 characters of a name, so these two look the same there
LONG_A = "quyết định#Điều 3. " + "x" * 1200 + " thay thế Quyết định A"
LONG_B = "quyết định#Điều 3. " + "x" * 1200 + " thay thế Quyết định B"


def _chunk(number):
    return str(to_uuid(f"chunk-{number}"))


class _Db:
    """Holds the link rows that the merge itself writes; answers and deletes by row id."""

    def __init__(self, entities=(), relations=()):
        _, _, entity_links, relation_links = prepare_pg_dual_write_records(
            WORKSPACE,
            [{"entity_name": n, "source_id": GRAPH_FIELD_SEP.join(c)} for n, c in entities],
            [
                {"src_id": s, "tgt_id": t, "directed": d, "source_id": GRAPH_FIELD_SEP.join(c)}
                for s, t, d, c in relations
            ],
        )
        self.links = {"tbl_chunk_entity": entity_links, "tbl_chunk_relation": relation_links}

    def _table(self, sql):
        return re.search(r"tbl_chunk_(?:entity|relation)", sql).group(0)

    async def query(self, sql, params, multirows=False, **kwargs):
        assert multirows
        rows = {}
        for chunk_id, row_id in self.links[self._table(sql)]:
            if row_id in params[0]:
                rows.setdefault(str(row_id), []).append(str(chunk_id))
        return [{"id": row_id, "chunk_ids": chunks} for row_id, chunks in rows.items()]

    async def execute(self, sql, params, **kwargs):
        table = self._table(sql)
        self.links[table] = [link for link in self.links[table] if link[1] not in params[0]]


def _storage(namespace, db):
    storage = object.__new__(PGKVStorage)
    storage.namespace = namespace
    storage.workspace = WORKSPACE
    storage.db = db
    return storage


def _key(*names):
    return GRAPH_FIELD_SEP.join(names)


def _chunks(results):
    return [r and sorted(r["chunk_ids"]) for r in results]


async def test_missing_relations_keep_their_place():
    db = _Db(relations=[("A", "B", False, [_chunk(1)]), ("E", "F", False, [_chunk(2)])])
    storage = _storage(NameSpace.KV_STORE_RELATION_CHUNKS, db)

    results = await storage.get_by_ids([_key("C", "D"), _key("A", "B"), _key("X", "Y"), _key("E", "F")])

    assert _chunks(results) == [None, [_chunk(1)], None, [_chunk(2)]]


async def test_missing_entities_keep_their_place():
    storage = _storage(NameSpace.KV_STORE_ENTITY_CHUNKS, _Db(entities=[("B", [_chunk(1)])]))

    results = await storage.get_by_ids(["A", "B", "C"])

    assert _chunks(results) == [None, [_chunk(1)], None]
    assert results[1]["id"] == "B"


async def test_long_entity_names_that_start_alike_are_kept_apart():
    db = _Db(entities=[(LONG_A, [_chunk(1)]), (LONG_B, [_chunk(2)])])
    storage = _storage(NameSpace.KV_STORE_ENTITY_CHUNKS, db)

    assert _chunks(await storage.get_by_ids([LONG_A, LONG_B])) == [[_chunk(1)], [_chunk(2)]]
    # A name of exactly 1000 characters equals what is stored for both of them
    assert await storage.get_by_id(LONG_A[:1000]) is None


async def test_relations_of_long_names_that_start_alike_are_kept_apart():
    short = LONG_A[:1000]
    db = _Db(
        relations=[
            (DECREE, short, False, [_chunk(1)]),
            (DECREE, LONG_A, False, [_chunk(2)]),
            (DECREE, LONG_B, False, [_chunk(3)]),
        ]
    )
    storage = _storage(NameSpace.KV_STORE_RELATION_CHUNKS, db)

    results = await storage.get_by_ids([_key(DECREE, name) for name in (short, LONG_A, LONG_B)])

    assert _chunks(results) == [[_chunk(1)], [_chunk(2)], [_chunk(3)]]


async def test_relation_is_found_in_both_directions():
    db = _Db(relations=[("B", "A", True, [_chunk(1)]), ("A", "B", True, [_chunk(1), _chunk(2)])])
    storage = _storage(NameSpace.KV_STORE_RELATION_CHUNKS, db)

    found = await storage.get_by_id(_key("A", "B"))

    assert sorted(found["chunk_ids"]) == sorted([_chunk(1), _chunk(2)])
    assert await storage.get_by_id("not a relation key") is None


@pytest.mark.parametrize("namespace", [NameSpace.KV_STORE_ENTITY_CHUNKS, NameSpace.KV_STORE_RELATION_CHUNKS])
async def test_delete_leaves_the_other_long_name_alone(namespace):
    db = _Db(
        entities=[(LONG_A, [_chunk(1)]), (LONG_B, [_chunk(2)])],
        relations=[(DECREE, LONG_A, False, [_chunk(1)]), (DECREE, LONG_B, False, [_chunk(2)])],
    )
    storage = _storage(namespace, db)
    key_a, key_b = (
        (LONG_A, LONG_B)
        if namespace == NameSpace.KV_STORE_ENTITY_CHUNKS
        else (_key(DECREE, LONG_A), _key(DECREE, LONG_B))
    )

    await storage.delete([key_a])

    assert _chunks(await storage.get_by_ids([key_a, key_b])) == [None, [_chunk(2)]]
