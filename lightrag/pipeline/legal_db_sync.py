"""Keep the legal documents of POSTGRES_DATABASE and POSTGRES_SECONDARY_DATABASES in step.

Legal chunks, vectors and graph exist once, written through POSTGRES_DATABASE (home), but
every KMS reads documents and chunk text from its own database. A document may be imported
by the KMS of any of them: ``pull_legal_document`` brings it home before the pipeline runs,
``mirror_legal_document`` copies the result to the other databases afterwards.
"""

from __future__ import annotations

from typing import Any

from lightrag.kg.postgres_impl import ClientManager
from lightrag.utils import logger

DOCUMENT = "tbl_legal_document"
RELATION = "tbl_relate_legal_document"
CHUNK = "tbl_lightrag_document_chunk"
ENTITY = "tbl_lightrag_entity"
CHUNK_ENTITY = "tbl_chunk_entity"

# KMS commits one of these before it dispatches a document
IN_FLIGHT = {"UPLOADING", "EXTRACTING", "EXTRACTED", "CHUNKING"}
# While only extraction was requested, home must not react to the EXTRACTED event as well:
# KMS accepts EXTRACTED from every in-flight status and would dispatch the chunking twice.
EXTRACTION_STATUS = "PROCESSING"


async def _columns(source: Any, target: Any, table: str) -> list[str]:
    sql = (
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = $1 AND is_generated = 'NEVER'"
    )
    present = {row["column_name"] for row in await target.fetch(sql, table)}
    return [
        row["column_name"]
        for row in await source.fetch(sql, table)
        if row["column_name"] in present
    ]


async def _copy(
    source: Any, target: Any, table: str, where: str, args: list[Any],
    key: str = "id", update: bool = False,
) -> None:
    """Copy the matching rows; rows the target already has are updated or left alone."""
    columns = await _columns(source, target, table)
    names = ", ".join(f'"{column}"' for column in columns)
    # Ordered by key, so documents mirrored at the same time lock shared rows in one order
    rows = await source.fetch(f"SELECT {names} FROM {table} WHERE {where} ORDER BY {key}", *args)
    if not rows:
        return
    action = "DO NOTHING"
    if update:
        action = "DO UPDATE SET " + ", ".join(f'"{column}" = EXCLUDED."{column}"' for column in columns)
    marks = ", ".join(f"${i}" for i in range(1, len(columns) + 1))
    await target.executemany(
        f"INSERT INTO {table} ({names}) VALUES ({marks}) ON CONFLICT ({key}) {action}",
        [tuple(row) for row in rows],
    )


async def _copy_document(source: Any, target: Any, legal_document_id: int) -> None:
    await _copy(source, target, DOCUMENT, "id = $1", [legal_document_id], update=True)
    # Both sides generate their own relation ids, so a relation is known by its content
    known = {
        (row["related_doc_id"], row["relation_type"])
        for row in await target.fetch(
            f"SELECT related_doc_id, relation_type FROM {RELATION} WHERE main_doc_id = $1",
            legal_document_id,
        )
    }
    missing = [
        row["id"]
        for row in await source.fetch(
            f"SELECT id, related_doc_id, relation_type FROM {RELATION} WHERE main_doc_id = $1",
            legal_document_id,
        )
        if (row["related_doc_id"], row["relation_type"]) not in known
    ]
    if missing:
        await _copy(source, target, RELATION, "id = ANY($1::uuid[])", [missing])
    await _copy_related_documents(source, target, legal_document_id)


async def _copy_related_documents(source: Any, target: Any, legal_document_id: int) -> None:
    """Bring over what the import of a document changed on the documents it refers to.

    KMS adds the ones it did not know and updates the validity of the others, for example a
    decision the new one replaces, without dispatching them to C-RAG.
    """
    related = {
        row["id"]: row
        for row in await source.fetch(
            f"SELECT id, status, status_date, updated_at FROM {DOCUMENT} "
            "WHERE process_status <> ALL($2::text[]) AND id IN "
            f"(SELECT related_doc_id FROM {RELATION} WHERE main_doc_id = $1) ORDER BY id",
            legal_document_id, sorted(IN_FLIGHT),
        )
    }
    known = {
        row["id"]: row
        for row in await target.fetch(
            f"SELECT id, status, updated_at FROM {DOCUMENT} WHERE id = ANY($1::int[])",
            list(related),
        )
    }
    # A document with content is dispatched by itself, so only the ones KMS lists as FAILED are new
    missing = [doc_id for doc_id in related if doc_id not in known]
    if missing:
        await _copy(
            source, target, DOCUMENT, "id = ANY($1::int[]) AND process_status = 'FAILED'", [missing]
        )
    changed = [
        (doc_id, row["status"], row["status_date"], row["updated_at"])
        for doc_id, row in related.items()
        if doc_id in known
        and row["status"] is not None
        and row["status"] != known[doc_id]["status"]
        and row["updated_at"] is not None
        and (known[doc_id]["updated_at"] is None or row["updated_at"] > known[doc_id]["updated_at"])
    ]
    if changed:
        await target.executemany(
            f"UPDATE {DOCUMENT} SET status = $2, status_date = $3, updated_at = $4 WHERE id = $1",
            changed,
        )


async def _process_status(conn: Any, legal_document_id: int) -> str | None:
    return await conn.fetchval(
        f"SELECT process_status FROM {DOCUMENT} WHERE id = $1", legal_document_id
    )


async def pull_legal_document(legal_document_id: int, *, extraction: bool = False) -> str | None:
    """Bring home a document that the KMS of a secondary database dispatched.

    Home keeps its own row when it is processing the document itself. Returns the database
    the document was taken from, or None when home is already right.
    """
    databases = ClientManager.secondary_databases()
    if not databases:
        return None
    home = await ClientManager.get_client()
    try:
        async with home.pool.acquire() as target:
            home_status = await _process_status(target, legal_document_id)
            if home_status in IN_FLIGHT:
                return None
            for database in databases:
                secondary = await ClientManager._get_secondary(database)
                async with secondary.pool.acquire() as source:
                    status = await _process_status(source, legal_document_id)
                    if status is None or (home_status is not None and status not in IN_FLIGHT):
                        continue
                    async with target.transaction():
                        await _copy_document(source, target, legal_document_id)
                        # CHUNKING lets the KMS of home accept the PROCESSED or FAILED event
                        await target.execute(
                            f"UPDATE {DOCUMENT} SET process_status = $2 WHERE id = $1",
                            legal_document_id,
                            EXTRACTION_STATUS if extraction else "CHUNKING",
                        )
                logger.info(
                    "[LegalSync] Pulled legal document %s from database %s",
                    legal_document_id, database,
                )
                return database
    finally:
        await ClientManager.release_client(home)
    return None


async def _mirror_to(source: Any, target: Any, legal_document_id: int) -> int:
    before = await _process_status(target, legal_document_id)
    await _copy_document(source, target, legal_document_id)
    # An in-flight document moves on with the PROCESSED event, which also refreshes its KMS
    await target.execute(
        f"UPDATE {DOCUMENT} SET process_status = $2 WHERE id = $1",
        legal_document_id, before if before in IN_FLIGHT else "PROCESSED",
    )

    chunk_ids = [
        row["id"]
        for row in await source.fetch(
            f"SELECT id FROM {CHUNK} WHERE legal_document_id = $1", legal_document_id
        )
    ]
    stale = [
        row["id"]
        for row in await target.fetch(
            f"UPDATE {CHUNK} SET legal_document_id = NULL, update_time = NOW() "
            "WHERE legal_document_id = $1 AND id <> ALL($2::uuid[]) RETURNING id",
            legal_document_id, chunk_ids,
        )
    ]
    await _copy(source, target, CHUNK, "id = ANY($1::uuid[])", [chunk_ids], update=True)

    links = f"SELECT entity_id FROM {CHUNK_ENTITY} WHERE chunk_id = ANY($1::uuid[])"
    await _copy(source, target, ENTITY, f"id IN ({links})", [chunk_ids])
    await target.execute(
        f"DELETE FROM {CHUNK_ENTITY} WHERE chunk_id = ANY($1::uuid[])", chunk_ids + stale
    )
    await _copy(
        source, target, CHUNK_ENTITY, "chunk_id = ANY($1::uuid[])", [chunk_ids],
        key="chunk_id, entity_id",
    )
    return len(chunk_ids)


async def mirror_legal_document(legal_document_id: int) -> None:
    """Copy a processed document from home to every secondary database.

    A database that cannot be written is logged and skipped: it must not keep the document
    from becoming PROCESSED where it was imported.
    """
    databases = ClientManager.secondary_databases()
    if not databases:
        return
    home = await ClientManager.get_client()
    try:
        for database in databases:
            try:
                secondary = await ClientManager._get_secondary(database)
                async with home.pool.acquire() as source, secondary.pool.acquire() as target:
                    async with target.transaction():
                        chunks = await _mirror_to(source, target, legal_document_id)
                logger.info(
                    "[LegalSync] Mirrored legal document %s to database %s chunks=%s",
                    legal_document_id, database, chunks,
                )
            except Exception as exc:
                logger.error(
                    "[LegalSync] Failed to mirror legal document %s to database %s: %s",
                    legal_document_id, database, exc,
                )
    finally:
        await ClientManager.release_client(home)
