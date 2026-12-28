"""Legal documents imported on either database end up complete in both.

Needs a disposable Postgres: LEGAL_SYNC_TEST_DSN=postgresql://postgres:test@127.0.0.1:55439/postgres
"""

from __future__ import annotations

import asyncio
import os
import uuid
from types import SimpleNamespace

import asyncpg
import pytest

from lightrag.pipeline import legal_db_sync
from lightrag.pipeline.legal_db_sync import mirror_legal_document, pull_legal_document

DSN = os.environ.get("LEGAL_SYNC_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="LEGAL_SYNC_TEST_DSN is not set")

SCHEMA = """
CREATE TABLE tbl_legal_document (id int PRIMARY KEY, title text, process_status text, clause_effects jsonb,
    status text, status_date date, updated_at timestamp{extra});
CREATE TABLE tbl_relate_legal_document (id uuid PRIMARY KEY, main_doc_id int, related_doc_id int, relation_type text);
CREATE TABLE tbl_lightrag_document_chunk (id uuid PRIMARY KEY, content text, order_index int, update_time timestamp,
    legal_document_id int REFERENCES tbl_legal_document(id));
CREATE TABLE tbl_lightrag_entity (id uuid PRIMARY KEY, name text);
CREATE TABLE tbl_chunk_entity (chunk_id uuid REFERENCES tbl_lightrag_document_chunk(id),
    entity_id uuid REFERENCES tbl_lightrag_entity(id), PRIMARY KEY (chunk_id, entity_id));
"""
U = [uuid.UUID(int=i) for i in range(20)]


def run(monkeypatch, scenario):
    async def main():
        admin = await asyncpg.connect(DSN)
        names = [f"sync_{uuid.uuid4().hex[:8]}" for _ in range(2)]
        pools = []
        try:
            for name, extra in zip(names, ("", ", only_on_dev int")):
                await admin.execute(f"CREATE DATABASE {name}")
                pools.append(await asyncpg.create_pool(DSN.rsplit("/", 1)[0] + "/" + name, min_size=1, max_size=4))
                await pools[-1].execute(SCHEMA.format(extra=extra))
            home, dev = (SimpleNamespace(pool=pool) for pool in pools)

            async def value(result):
                return result

            monkeypatch.setattr(legal_db_sync, "ClientManager", SimpleNamespace(
                secondary_databases=lambda: ["dev"],
                get_client=lambda: value(home),
                release_client=lambda _db: value(None),
                _get_secondary=lambda _name: value(dev),
            ))
            await scenario(*pools)
        finally:
            for pool in pools:
                await pool.close()
            for name in names:
                await admin.execute(f"DROP DATABASE IF EXISTS {name}")
            await admin.close()
    asyncio.run(main())


async def add_document(pool, doc_id, status, title="t"):
    await pool.execute(
        "INSERT INTO tbl_legal_document (id, title, process_status, clause_effects) VALUES ($1, $2, $3, '{\"a\": 1}')",
        doc_id, title, status)


async def add_chunk(pool, chunk, doc_id, entities=(), content="c", order=0):
    await pool.execute("INSERT INTO tbl_lightrag_document_chunk (id, content, order_index, legal_document_id) "
                       "VALUES ($1, $2, $3, $4)", chunk, content, order, doc_id)
    for entity in entities:
        await pool.execute("INSERT INTO tbl_lightrag_entity VALUES ($1, 'e') ON CONFLICT DO NOTHING", entity)
        await pool.execute("INSERT INTO tbl_chunk_entity VALUES ($1, $2)", chunk, entity)


async def status(pool, doc_id=1):
    return await pool.fetchval("SELECT process_status FROM tbl_legal_document WHERE id = $1", doc_id)


async def links(pool):
    return {(r[0], r[1]) for r in await pool.fetch("SELECT chunk_id, entity_id FROM tbl_chunk_entity")}


def test_document_imported_on_dev_is_pulled_with_its_relations(monkeypatch):
    async def scenario(home, dev):
        await add_document(dev, 1, "CHUNKING", "from dev")
        await dev.execute("INSERT INTO tbl_relate_legal_document VALUES ($1, 1, 9, 'A'), ($2, 1, 8, 'B')", U[1], U[2])
        await home.execute("INSERT INTO tbl_relate_legal_document VALUES ($1, 1, 9, 'A')", U[3])
        assert await pull_legal_document(1) == "dev"
        row = await home.fetchrow("SELECT * FROM tbl_legal_document WHERE id = 1")
        assert (row["title"], row["process_status"], row["clause_effects"]) == ("from dev", "CHUNKING", '{"a": 1}')
        related = await home.fetch("SELECT related_doc_id FROM tbl_relate_legal_document ORDER BY 1")
        assert [r[0] for r in related] == [8, 9]
        assert await status(dev) == "CHUNKING"
    run(monkeypatch, scenario)


@pytest.mark.parametrize("mirror", [False, True])
def test_validity_the_import_changed_on_related_documents_comes_along(monkeypatch, mirror):
    async def scenario(home, dev):
        source, target = (home, dev) if mirror else (dev, home)
        await add_document(source, 1, "CHUNKING")

        async def related(pool, doc_id, validity, day, process="PROCESSED"):
            await pool.execute(
                "INSERT INTO tbl_legal_document (id, process_status, status, status_date, updated_at) "
                "VALUES ($1, $2, $3, '2026-12-18', make_timestamp(2026, 12, $4, 0, 0, 0))",
                doc_id, process, validity, day)

        for doc_id, before, after, before_day, after_day in (
            (2, "VALID", "EXPIRED", 1, 23),        # replaced by the new document
            (3, "EXPIRED", "VALID", 23, 1),        # the target knows better
            (4, "VALID", "VALID", 1, 23),
        ):
            await related(target, doc_id, before, before_day)
            await related(source, doc_id, after, after_day)
        await related(source, 5, "VALID", 23, "FAILED")     # new, without content
        await related(source, 6, "VALID", 23, "UPLOADING")  # new, dispatched by itself
        await related(source, 9, "EXPIRED", 23)             # not referred to
        await related(target, 9, "VALID", 1)
        for i, doc_id in enumerate((2, 3, 4, 5, 6)):
            await source.execute("INSERT INTO tbl_relate_legal_document VALUES ($1, 1, $2, 'A')", U[i + 1], doc_id)
        await (mirror_legal_document(1) if mirror else pull_legal_document(1))
        rows = await target.fetch("SELECT id, status, process_status FROM tbl_legal_document WHERE id > 1 ORDER BY id")
        assert [tuple(r) for r in rows] == [
            (2, "EXPIRED", "PROCESSED"), (3, "EXPIRED", "PROCESSED"), (4, "VALID", "PROCESSED"),
            (5, "VALID", "FAILED"), (9, "VALID", "PROCESSED")]
    run(monkeypatch, scenario)


def test_extraction_first_then_chunking_pulls_again(monkeypatch):
    async def scenario(home, dev):
        await add_document(dev, 1, "EXTRACTING", "before")
        assert await pull_legal_document(1, extraction=True) == "dev"
        assert await status(home) == "PROCESSING"
        await dev.execute("UPDATE tbl_legal_document SET process_status = 'CHUNKING', title = 'after'")
        assert await pull_legal_document(1) == "dev"
        assert await home.fetchval("SELECT title FROM tbl_legal_document") == "after"
        assert await status(home) == "CHUNKING"
    run(monkeypatch, scenario)


@pytest.mark.parametrize("home_status, dev_status, pulled", [
    ("CHUNKING", "PROCESSED", False),  # imported on production
    ("CHUNKING", "CHUNKING", False),   # imported on both
    ("PROCESSED", "PROCESSED", False),
    ("PROCESSED", "CHUNKING", True),   # a newer version imported on dev
    ("FAILED", "CHUNKING", True),
])
def test_only_a_document_dev_is_processing_replaces_home(monkeypatch, home_status, dev_status, pulled):
    async def scenario(home, dev):
        await add_document(home, 1, home_status, "home")
        await add_document(dev, 1, dev_status, "dev")
        assert (await pull_legal_document(1) == "dev") is pulled
        assert await home.fetchval("SELECT title FROM tbl_legal_document") == ("dev" if pulled else "home")
    run(monkeypatch, scenario)


def test_document_missing_everywhere_is_left_alone(monkeypatch):
    async def scenario(home, _dev):
        assert await pull_legal_document(1) is None
        assert await home.fetchval("SELECT count(*) FROM tbl_legal_document") == 0
    run(monkeypatch, scenario)


@pytest.mark.parametrize("before, after", [
    (None, "PROCESSED"), ("PROCESSED", "PROCESSED"), ("FAILED", "PROCESSED"), ("CHUNKING", "CHUNKING")])
def test_mirror_copies_the_result_and_drops_what_is_stale(monkeypatch, before, after):
    async def scenario(home, dev):
        await add_document(home, 1, "CHUNKING", "new")
        await add_chunk(home, U[1], 1, [U[11], U[12]], "new text", 0)
        await add_chunk(home, U[2], 1, [U[12]], "second", 1)
        await add_document(dev, 7, "PROCESSED", "other")
        await add_chunk(dev, U[5], 7, [U[13]])
        if before:
            await add_document(dev, 1, before, "old")
            await add_chunk(dev, U[1], 1, [U[13]], "old text", 5)
            await add_chunk(dev, U[3], 1, [U[13]], "gone", 1)
        await mirror_legal_document(1)
        assert await status(dev) == after
        rows = await dev.fetch("SELECT id, content, order_index FROM tbl_lightrag_document_chunk "
                               "WHERE legal_document_id = 1 ORDER BY order_index")
        assert [tuple(r) for r in rows] == [(U[1], "new text", 0), (U[2], "second", 1)]
        assert await links(dev) == {(U[1], U[11]), (U[1], U[12]), (U[2], U[12]), (U[5], U[13])}
        assert await status(dev, 7) == "PROCESSED" and await status(home) == "CHUNKING"
        await mirror_legal_document(1)
        assert len(await links(dev)) == 4
    run(monkeypatch, scenario)


def test_documents_sharing_entities_can_be_mirrored_at_the_same_time(monkeypatch):
    async def scenario(home, dev):
        for doc in range(1, 9):
            await add_document(home, doc, "CHUNKING")
            await add_chunk(home, uuid.UUID(int=100 + doc), doc, U[1:19] if doc % 2 else U[18:0:-1])
        await asyncio.gather(*(mirror_legal_document(doc) for doc in range(1, 9)))
        assert len(await links(dev)) == 8 * 18
    run(monkeypatch, scenario)


def test_unreachable_database_does_not_stop_the_document(monkeypatch):
    async def scenario(home, dev):
        await add_document(home, 1, "CHUNKING")
        await dev.execute("DROP TABLE tbl_chunk_entity")
        await add_chunk(home, U[1], 1, [U[11]])
        await mirror_legal_document(1)
        assert await dev.fetchval("SELECT count(*) FROM tbl_legal_document") == 0
    run(monkeypatch, scenario)


def test_without_secondary_databases_nothing_is_read(monkeypatch):
    monkeypatch.setattr(legal_db_sync, "ClientManager", SimpleNamespace(secondary_databases=lambda: []))
    assert asyncio.run(pull_legal_document(1)) is None
    asyncio.run(mirror_legal_document(1))
