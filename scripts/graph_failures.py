"""General documents whose graph is incomplete: list them, or run the missing part again.

The status of these documents is not affected (see lightrag/pipeline/lanes.py): they are
searchable by content, only their entities and relations are missing.

    python -m scripts.graph_failures                       # list
    python -m scripts.graph_failures --retry --doc <id>    # run one document again
    python -m scripts.graph_failures --retry --all

--retry only resets the stage rows; the pipeline sweeper publishes them on its next cycles.
"""

from __future__ import annotations

import argparse
import asyncio
import os

import asyncpg

from lightrag.pipeline.lanes import GRAPH_LANE_SQL, GRAPH_WRAP_UP_SHARD, graph_max_attempts

TABLE = os.getenv("PIPELINE_COORDINATOR_TABLE", "lightrag_pipeline_stage_runs")
_MISSING_CHUNKS_SQL = (
    "(stage = 'entity_extraction' AND status = 'done' "
    "AND jsonb_path_exists(artifacts_json, '$[*].metadata.failed_chunk_ids[*]'))"
)
# The sweeper skips a row whose error_type is NULL, as it is on a done row
_RESET_ATTEMPT_SQL = (
    "attempt = 0, event_json = jsonb_set(event_json, '{attempt}', '0'), "
    "error_json = COALESCE(error_json, jsonb_build_object("
    "'error_type', 'RetryRequested', 'message', 'reset by graph_failures.py'))"
)


async def list_failures(conn: asyncpg.Connection, doc_id: str | None) -> list[asyncpg.Record]:
    return await conn.fetch(
        f"""
        SELECT run_id, doc_id, workspace_id, stage, shard_index, status, attempt, updated_at,
               jsonb_path_query_array(artifacts_json, '$[*].metadata.failed_chunk_ids[*]')
                   AS missing_chunks,
               LEFT(error_json->>'message', 160) AS error
        FROM {TABLE}
        WHERE {GRAPH_LANE_SQL} AND (status = 'failed' OR {_MISSING_CHUNKS_SQL})
          AND ($1::text IS NULL OR doc_id = $1)
        ORDER BY updated_at DESC
        """,
        doc_id,
    )


async def retry(conn: asyncpg.Connection, rows: list[asyncpg.Record]) -> None:
    async with conn.transaction():
        for row in rows:
            key = (row["run_id"], row["stage"], row["shard_index"])
            if row["status"] == "done":
                # The shard feeds the later graph stages, so they have to run again as well
                await conn.execute(
                    f"DELETE FROM {TABLE} WHERE run_id = $1 AND (stage IN ('kg_merge', 'kg_embedding') "
                    f"OR (stage = 'finalize' AND shard_index = {GRAPH_WRAP_UP_SHARD}))",
                    row["run_id"],
                )
            await conn.execute(
                f"UPDATE {TABLE} SET status = 'failed', {_RESET_ATTEMPT_SQL}, updated_at = NOW() "
                "WHERE run_id = $1 AND stage = $2 AND shard_index = $3",
                *key,
            )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--doc", help="document id")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.retry and bool(args.doc) == args.all:
        parser.error("--retry needs either --doc or --all")

    conn = await asyncpg.connect(
        host=os.environ["POSTGRES_HOST"],
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        database=os.environ["POSTGRES_DATABASE"],
    )
    try:
        rows = await list_failures(conn, args.doc)
        for row in rows:
            state = (
                "missing chunks"
                if row["status"] == "done"
                else "gave up"
                if row["attempt"] >= graph_max_attempts()
                else "will retry"
            )
            print(
                f"{row['updated_at']:%Y-%m-%d %H:%M} doc={row['doc_id']} {row['stage']}"
                f"#{row['shard_index']} attempt={row['attempt']} {state}: "
                f"{row['missing_chunks'] if row['status'] == 'done' else row['error']}"
            )
        print(f"{len(rows)} graph stage(s)")
        if args.retry and rows:
            await retry(conn, rows)
            print("Reset; the sweeper will publish them.")
    finally:
        await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
