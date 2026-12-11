"""Remove the knowledge graph that only detached legal chunks still supported.

Re-chunking a legal document detaches the chunks it no longer produces (their rows stay
with legal_document_id = NULL). Their tbl_chunk_entity / tbl_chunk_relation links kept
the old relations and entities alive in Postgres, Neo4j and Milvus forever, so every
re-chunk left the previous graph behind.

``prune_detached_legal_chunk_kg`` drops those links, then deletes:
- relations left without any chunk link, except metadata relations
  (tbl_relate_legal_document types, e.g. VAN_BAN_DUOC_CAN_CU), which never come from
  chunks;
- entities left without any chunk link and without any relation.

Postgres decides what goes. The Neo4j and Milvus deletes run inside the same Postgres
transaction, so a failure rolls Postgres back and a retry finds the same rows again;
both deletes are idempotent.
"""

from __future__ import annotations

import asyncio
from typing import Any

from lightrag.utils import logger

_BATCH = 1000
_metadata_relation_types: list[str] | None = None


async def _load_metadata_relation_types(conn: Any) -> list[str]:
    global _metadata_relation_types
    if _metadata_relation_types is None:
        rows = await conn.fetch(
            "SELECT DISTINCT relation_type FROM tbl_relate_legal_document "
            "WHERE relation_type IS NOT NULL"
        )
        _metadata_relation_types = sorted(str(row["relation_type"]) for row in rows)
    return _metadata_relation_types


def _batches(items: list[Any], size: int = _BATCH):
    for i in range(0, len(items), size):
        yield items[i : i + size]


async def _delete_graph_edges(graph: Any, pairs: list[tuple[str, str]]) -> None:
    label = graph._get_workspace_label()
    query = (
        f"UNWIND $pairs AS p "
        f"MATCH (a:`{label}` {{entity_id: p[0]}})-[r]-(b:`{label}` {{entity_id: p[1]}}) "
        f"DELETE r"
    )
    async with graph._driver.session(database=graph._DATABASE) as session:
        for batch in _batches([list(p) for p in pairs]):
            await session.execute_write(lambda tx, b=batch: _consume(tx.run(query, pairs=b)))


async def _delete_graph_nodes(graph: Any, names: list[str]) -> int:
    """Delete nodes that have no edge left; returns how many were deleted."""
    label = graph._get_workspace_label()
    query = (
        f"UNWIND $names AS name "
        f"MATCH (n:`{label}` {{entity_id: name}}) WHERE NOT (n)--() "
        f"DELETE n RETURN count(n) AS deleted"
    )
    deleted = 0
    async with graph._driver.session(database=graph._DATABASE) as session:
        for batch in _batches(names):
            async def _run(tx, b=batch):
                result = await tx.run(query, names=b)
                record = await result.single()
                return int(record["deleted"]) if record else 0

            deleted += await session.execute_write(_run)
    return deleted


async def _consume(result_coro: Any) -> None:
    result = await result_coro
    await result.consume()


async def _delete_vectors(vdb: Any, ids: list[str]) -> None:
    """Delete by id in the workspace; unlike ``vdb.delete`` this raises on failure."""
    for batch in _batches(ids):
        id_list = ", ".join(f'"{x}"' for x in batch)
        delete_filter = f'id in [{id_list}] and workspace_id == "{vdb.workspace}"'
        await asyncio.to_thread(
            vdb._milvus_call,
            "delete",
            lambda client, f=delete_filter: client.delete(
                collection_name=vdb.final_namespace, filter=f
            ),
        )


async def prune_detached_legal_chunk_kg(
    db: Any,
    workspace_uuid: str,
    chunk_ids: list[str],
    graph: Any,
    relationships_vdb: Any,
    entities_vdb: Any,
) -> dict[str, int]:
    """Unlink still-detached chunks of one workspace and delete what they alone supported."""
    chunk_uuids = sorted({str(c).removeprefix("chunk-") for c in chunk_ids if c})
    stats = {
        "links": 0,
        "relations": 0,
        "graph_edge_pairs": 0,
        "entities": 0,
        "graph_nodes": 0,
    }
    if not chunk_uuids:
        return stats

    async def _operation(conn: Any) -> dict[str, int]:
        result = dict.fromkeys(stats, 0)
        async with conn.transaction():
            metadata_types = await _load_metadata_relation_types(conn)
            relation_ids = await conn.fetch(
                "DELETE FROM tbl_chunk_relation cr "
                "USING tbl_lightrag_document_chunk dc, tbl_lightrag_relation r "
                "WHERE cr.chunk_id = ANY($1::uuid[]) AND dc.id = cr.chunk_id "
                "AND dc.legal_document_id IS NULL AND dc.document_id IS NULL "
                "AND r.id = cr.relation_id AND r.workspace_id = $2::uuid "
                "RETURNING cr.relation_id",
                chunk_uuids,
                workspace_uuid,
            )
            entity_ids = await conn.fetch(
                "DELETE FROM tbl_chunk_entity ce "
                "USING tbl_lightrag_document_chunk dc, tbl_lightrag_entity e "
                "WHERE ce.chunk_id = ANY($1::uuid[]) AND dc.id = ce.chunk_id "
                "AND dc.legal_document_id IS NULL AND dc.document_id IS NULL "
                "AND e.id = ce.entity_id AND e.workspace_id = $2::uuid "
                "RETURNING ce.entity_id",
                chunk_uuids,
                workspace_uuid,
            )
            result["links"] = len(relation_ids) + len(entity_ids)

            candidate_relations = sorted({str(r["relation_id"]) for r in relation_ids})
            deleted_relations = (
                await conn.fetch(
                    "DELETE FROM tbl_lightrag_relation r "
                    "USING tbl_lightrag_entity s, tbl_lightrag_entity t "
                    "WHERE r.id = ANY($1::uuid[]) "
                    "AND s.id = r.source_entity_id AND t.id = r.target_entity_id "
                    "AND NOT EXISTS (SELECT 1 FROM tbl_chunk_relation cr WHERE cr.relation_id = r.id) "
                    "AND NOT (string_to_array(r.relation_type, ',') && $2::text[]) "
                    "RETURNING r.id, r.source_entity_id, r.target_entity_id, s.name AS src, t.name AS tgt",
                    candidate_relations,
                    metadata_types,
                )
                if candidate_relations
                else []
            )
            result["relations"] = len(deleted_relations)

            edge_pairs: dict[frozenset, tuple[str, str]] = {}
            for row in deleted_relations:
                key = frozenset((str(row["source_entity_id"]), str(row["target_entity_id"])))
                edge_pairs[key] = (row["src"], row["tgt"])
            if edge_pairs:
                sources = [str(row["source_entity_id"]) for row in deleted_relations]
                targets = [str(row["target_entity_id"]) for row in deleted_relations]
                surviving = await conn.fetch(
                    "SELECT DISTINCT r.source_entity_id, r.target_entity_id "
                    "FROM tbl_lightrag_relation r "
                    "JOIN unnest($1::uuid[], $2::uuid[]) AS p(a, b) "
                    "ON (r.source_entity_id = p.a AND r.target_entity_id = p.b) "
                    "OR (r.source_entity_id = p.b AND r.target_entity_id = p.a)",
                    sources,
                    targets,
                )
                for row in surviving:
                    edge_pairs.pop(
                        frozenset((str(row["source_entity_id"]), str(row["target_entity_id"]))),
                        None,
                    )

            candidate_entities = {str(r["entity_id"]) for r in entity_ids}
            for row in deleted_relations:
                candidate_entities.add(str(row["source_entity_id"]))
                candidate_entities.add(str(row["target_entity_id"]))
            deleted_entities = (
                await conn.fetch(
                    "DELETE FROM tbl_lightrag_entity e "
                    "WHERE e.id = ANY($1::uuid[]) AND e.workspace_id = $2::uuid "
                    "AND NOT EXISTS (SELECT 1 FROM tbl_chunk_entity ce WHERE ce.entity_id = e.id) "
                    "AND NOT EXISTS (SELECT 1 FROM tbl_lightrag_relation r "
                    "WHERE r.source_entity_id = e.id OR r.target_entity_id = e.id) "
                    "RETURNING e.id, e.name",
                    sorted(candidate_entities),
                    workspace_uuid,
                )
                if candidate_entities
                else []
            )
            result["entities"] = len(deleted_entities)

            if edge_pairs:
                await _delete_graph_edges(graph, list(edge_pairs.values()))
                result["graph_edge_pairs"] = len(edge_pairs)
            if deleted_entities:
                result["graph_nodes"] = await _delete_graph_nodes(
                    graph, [row["name"] for row in deleted_entities]
                )
            if deleted_relations:
                await _delete_vectors(
                    relationships_vdb, [f"rel-{row['id']}" for row in deleted_relations]
                )
            if deleted_entities:
                await _delete_vectors(entities_vdb, [f"ent-{row['id']}" for row in deleted_entities])
        return result

    stats = await db._run_with_retry(_operation)
    if stats["entities"] != stats["graph_nodes"]:
        logger.warning(
            "[LegalStaleKG] workspace=%s kept %s graph nodes that still have edges Postgres "
            "does not know about",
            workspace_uuid,
            stats["entities"] - stats["graph_nodes"],
        )
    logger.info("[LegalStaleKG] workspace=%s chunks=%s %s", workspace_uuid, len(chunk_uuids), stats)
    return stats
