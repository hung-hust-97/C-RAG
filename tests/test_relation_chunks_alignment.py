"""Relation chunk lookups must line up with the requested keys."""

from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.kg.postgres_impl import PGKVStorage
from lightrag.namespace import NameSpace


async def test_missing_relations_keep_their_place():
    stored = {("A", "B"): ["c1"], ("E", "F"): ["c2"]}

    class _Db:
        async def query(self, sql, params, **kwargs):
            chunk_ids = stored.get((params[1], params[2]))
            return {"id": "x", "chunk_ids": chunk_ids}

    storage = object.__new__(PGKVStorage)
    storage.namespace = NameSpace.KV_STORE_RELATION_CHUNKS
    storage.workspace = "12bf1307-8455-4e6b-b0cf-e6dc16d7781f"
    storage.db = _Db()
    keys = [GRAPH_FIELD_SEP.join(k) for k in (("C", "D"), ("A", "B"), ("X", "Y"), ("E", "F"))]

    results = await storage.get_by_ids(keys)

    assert [r and r["chunk_ids"] for r in results] == [None, ["c1"], None, ["c2"]]
