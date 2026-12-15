# Junyi ETL: events + area/topic/exercise graph + prereq edges.

from __future__ import annotations

import polars as pl

from . import common as C

LOG = C.get_logger("etl.junyi")


def _drop_cycles(
    edges: pl.DataFrame, edge_type: str
) -> tuple[pl.DataFrame, int, int]:
    # Drop self-loops, then greedily keep edges that do not form cycles.
    keep = edges.filter(pl.col("edge_type") != edge_type)
    cand = edges.filter(pl.col("edge_type") == edge_type).sort(
        ["src_node_id", "dst_node_id"]
    )

    adj: dict[str, list[str]] = {}
    kept: list[tuple[str, str]] = []
    self_loops = 0
    cycle_dropped = 0

    def reachable(start: str, goal: str) -> bool:
        seen = {start}
        stack = [start]
        while stack:
            node = stack.pop()
            if node == goal:
                return True
            for nxt in adj.get(node, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    for src, dst in cand.select(["src_node_id", "dst_node_id"]).iter_rows():
        if src == dst:
            self_loops += 1
            continue
        if reachable(dst, src):
            cycle_dropped += 1
            continue
        adj.setdefault(src, []).append(dst)
        kept.append((src, dst))

    ds = edges["dataset"][0] if edges.height else None
    keep_rows = pl.DataFrame(
        {
            "dataset": [ds] * len(kept),
            "src_node_id": [s for s, _ in kept],
            "dst_node_id": [d for _, d in kept],
            "edge_type": [edge_type] * len(kept),
        },
        schema=edges.schema,
    )
    return pl.concat([keep, keep_rows], how="vertical"), self_loops, cycle_dropped


_ITEM_SQL = """
WITH src AS (
    SELECT * FROM read_csv(?, header = true, all_varchar = true)
),
base AS (
    SELECT
        'junyi'                                             AS dataset,
        trim(user_id)                                       AS user_id,
        trim(exercise)                                      AS item_id,
        CAST(TRY_CAST(trim(time_done) AS BIGINT) / 1000 AS BIGINT) AS ts_ms,
        TRY_CAST(trim(time_done) AS BIGINT)                 AS ts_us,
        CASE lower(trim(correct))
            WHEN 'true'  THEN TRUE
            WHEN 'false' THEN FALSE
        END                                                 AS correct,
        TRY_CAST(trim(time_taken) AS BIGINT) * 1000         AS elapsed_ms,
        TRY_CAST(trim(count_attempts) AS INTEGER)           AS n_attempts,
        TRY_CAST(trim(count_hints) AS INTEGER)              AS hint_count,
        NULLIF(trim(problem_type), '')                      AS source,
        CAST(NULL AS VARCHAR)                               AS platform,
        CASE lower(trim(earned_proficiency))
            WHEN 'true'  THEN TRUE
            WHEN 'false' THEN FALSE
        END                                                 AS mastery_label,
        CAST(NULL AS VARCHAR)                               AS bundle_id
    FROM src
    WHERE TRY_CAST(trim(time_done) AS BIGINT) IS NOT NULL
      AND trim(exercise) <> ''
),
numbered AS (
    -- problem_number: 1-based occurrence index of item within a student.
    SELECT *,
        CAST(row_number() OVER (PARTITION BY user_id, item_id ORDER BY ts_us)
             AS INTEGER) AS problem_number
    FROM base
)
SELECT
    dataset, user_id, item_id, ts_ms, correct, elapsed_ms, n_attempts, hint_count,
    source, platform, mastery_label, bundle_id, problem_number
FROM numbered
"""


def build_events() -> dict:
    C.require_file(C.RAW_JUNYI_LOG, " junyi 日志文件")
    con = C.duckdb_connect()
    with C.Timer("junyi 事件表", LOG):
        df = C.fetch_pl(con, _ITEM_SQL, [str(C.RAW_JUNYI_LOG)])
    con.close()
    df = C.conform_event_frame(df)

    dropped = df.filter(pl.col("correct").is_null()).height
    if dropped:
        LOG.warning("correct 无法解析的行: %d（已剔除，不计入事件数）", dropped)
    df = df.filter(pl.col("correct").is_not_null())

    C.ensure_dirs(C.EVENTS_DIR / f"dataset={C.DATASET_JUNYI}")
    C.write_parquet(df, C.event_part_path(C.DATASET_JUNYI), LOG)

    info = C.summarize_events(df)
    LOG.info(
        "junyi: %d 事件 / %d 学生 / %d 题目",
        info["n_events"], info["n_users"], info["n_items"],
    )
    return info


def build_graph() -> dict:
    C.require_file(C.RAW_JUNYI_EXERCISE, " junyi 题目表")
    con = C.duckdb_connect()
    ex_path = str(C.RAW_JUNYI_EXERCISE)

    nodes_sql = """
    WITH ex AS (
        SELECT
            trim(name)                                 AS name,
            NULLIF(trim(area), '')                     AS area,
            NULLIF(trim(topic), '')                    AS topic,
            NULLIF(trim(prerequisites), '')            AS prereq,
            COALESCE(NULLIF(trim(pretty_display_name), ''),
                     NULLIF(trim(short_display_name), ''),
                     trim(name))                       AS display_name,
            TRY_CAST(trim(seconds_per_fast_problem) AS DOUBLE) AS fast_sec
        FROM read_csv(?, header = true, all_varchar = true)
    )
    SELECT 'junyi' AS dataset, 'area:' || area AS node_id, area AS name,
           'area' AS node_type, CAST(NULL AS VARCHAR) AS parent_id,
           CAST(NULL AS DOUBLE) AS difficulty_prior
    FROM ex WHERE area IS NOT NULL GROUP BY area
    UNION ALL
    SELECT 'junyi', 'topic:' || topic, topic, 'topic', 'area:' || area, NULL
    FROM (SELECT DISTINCT topic, area FROM ex WHERE topic IS NOT NULL AND area IS NOT NULL)
    UNION ALL
    SELECT 'junyi', 'exercise:' || name, display_name, 'exercise', 'topic:' || topic, fast_sec
    FROM ex WHERE name <> ''
    """

    edges_sql = """
    WITH ex AS (
        SELECT
            trim(name)                       AS name,
            NULLIF(trim(area), '')           AS area,
            NULLIF(trim(topic), '')          AS topic,
            NULLIF(trim(prerequisites), '')  AS prereq
        FROM read_csv(?, header = true, all_varchar = true)
    )
    SELECT 'junyi' AS dataset, 'topic:' || topic AS src_node_id,
           'area:' || area AS dst_node_id, 'belongs_to' AS edge_type
    FROM (SELECT DISTINCT topic, area FROM ex WHERE topic IS NOT NULL AND area IS NOT NULL)
    UNION ALL
    SELECT 'junyi', 'exercise:' || name, 'topic:' || topic, 'belongs_to'
    FROM (SELECT DISTINCT name, topic FROM ex WHERE name <> '' AND topic IS NOT NULL)
    UNION ALL
    -- Split comma-separated prerequisites into individual edges.
    SELECT 'junyi', 'exercise:' || trim(p), 'exercise:' || name, 'prereq'
    FROM (SELECT DISTINCT name, prereq FROM ex WHERE name <> '' AND prereq IS NOT NULL),
         unnest(string_split(prereq, ',')) AS u(p)
    WHERE trim(p) <> ''
    """

    item_kc_sql = """
    SELECT 'junyi' AS dataset, trim(name) AS item_id,
           'exercise:' || trim(name) AS node_id, CAST(1.0 AS FLOAT) AS weight
    FROM read_csv(?, header = true, all_varchar = true)
    WHERE trim(name) <> ''
    """

    with C.Timer("junyi 图谱", LOG):
        nodes = C.fetch_pl(con, nodes_sql, [ex_path]).unique(subset=["node_id"], keep="first")
        edges = C.fetch_pl(con, edges_sql, [ex_path]).unique()
        item_kc = C.fetch_pl(con, item_kc_sql, [ex_path]).unique(subset=["item_id"])
    con.close()

    # Drop prereq edges pointing to missing exercises.
    node_ids = nodes["node_id"]
    n_raw_edges = edges.height
    edges = edges.filter(
        pl.col("src_node_id").is_in(node_ids) & pl.col("dst_node_id").is_in(node_ids)
    )
    dangling = n_raw_edges - edges.height

    # Remove self-loops and cycles from prereq edges.
    edges, self_loops, cycle_dropped = _drop_cycles(edges, "prereq")

    C.ensure_dirs(C.GRAPH_DIR)
    C.write_parquet(nodes.cast(C.NODE_SCHEMA), C.GRAPH_DIR / "junyi_nodes.parquet", LOG)
    C.write_parquet(edges.cast(C.EDGE_SCHEMA), C.GRAPH_DIR / "junyi_edges.parquet", LOG)
    C.write_parquet(item_kc.cast(C.ITEM_KC_SCHEMA), C.GRAPH_DIR / "junyi_item_kc.parquet", LOG)

    if dangling:
        LOG.warning("剔除悬空前置边: %d（指向图谱中不存在的 exercise）", dangling)
    if self_loops:
        LOG.warning("剔除自环前置边: %d（练习把自己列为先修）", self_loops)
    if cycle_dropped:
        LOG.warning("剔除成环前置边: %d（会破坏 DAG）", cycle_dropped)

    return {
        "n_nodes": nodes.height,
        "n_edges": edges.height,
        "n_dangling_edges_dropped": int(dangling),
        "n_prereq_edges": edges.filter(pl.col("edge_type") == "prereq").height,
        "n_prereq_self_loops_dropped": int(self_loops),
        "n_prereq_cycle_edges_dropped": int(cycle_dropped),
    }


def run() -> dict:
    events = build_events()
    graph = build_graph()
    manifest = {
        "source": {
            "log": C.rel(C.RAW_JUNYI_LOG),
            "exercise_table": C.rel(C.RAW_JUNYI_EXERCISE),
            "ts_unit_original": "microsecond",
        },
        "events": events,
        "graph": graph,
        "notes": "correct = 首次作答正确且未使用提示；mastery_label = earned_proficiency",
    }
    path = C.write_manifest(C.DATASET_JUNYI, manifest)
    LOG.info("manifest -> %s", C.rel(path))
    return manifest
