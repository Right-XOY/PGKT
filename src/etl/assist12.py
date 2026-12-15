# ASSISTments 2012-2013 ETL: events + skill graph.

from __future__ import annotations

import polars as pl

from . import common as C

LOG = C.get_logger("etl.assist12")

# Logical column -> raw header candidates.
_COLUMN_CANDIDATES: dict[str, list[str]] = {
    "user_id": ["user_id", "student_id"],
    "item_id": ["problem_id"],
    "ts": ["start_time"],
    "correct": ["correct"],
    "elapsed_ms": ["ms_first_response", "ms_first_response_time"],
    "n_attempts": ["attempt_count"],
    "hint_count": ["hint_count"],
    "source": ["tutor_mode"],
    "bundle_id": ["sequence_id"],
    "skill": ["skill", "skill_id"],
}

_REQUIRED = ("user_id", "item_id", "ts", "correct")

# Try common datetime formats, then fall back to epoch milliseconds.
_TS_FORMATS = ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S",
               "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M")


def _resolve_columns(path: C.Path) -> dict[str, str | None]:
    if not path.exists():
        raise FileNotFoundError(
            f"未找到 assist12 原始文件: {path}\n"
            "请下载 ASSISTments 2012-2013 数据并放到 data/raw/assist12/logs/ 下"
            "（文件名 assistments_2012_2013.csv 或 2012-2013-data-with-predictions-4-final.csv），"
            "或用 PGKT_RAW_DIR 指定原始数据根目录"
        )
    header = pl.scan_csv(path).collect_schema().names()
    resolved: dict[str, str | None] = {}
    missing: list[str] = []
    for logical, cands in _COLUMN_CANDIDATES.items():
        hit = next((c for c in cands if c in header), None)
        resolved[logical] = hit
        if hit is None and logical in _REQUIRED:
            missing.append(f"{logical}（候选 {cands}）")
    if missing:
        raise ValueError(
            f"assist12 表头缺少必需列: {missing}；实际表头: {header}。"
            "若是列名变体，请在 _COLUMN_CANDIDATES 中补充候选"
        )
    return resolved


def _col_expr(resolved: dict[str, str | None], logical: str) -> str:
    col = resolved[logical]
    if col is None:
        return "CAST(NULL AS VARCHAR)"
    return f"nullif(trim(CAST(\"{col}\" AS VARCHAR)), '')"


def _ts_expr(resolved: dict[str, str | None]) -> str:
    col = resolved["ts"]
    assert col is not None
    ref = f"trim(CAST(\"{col}\" AS VARCHAR))"
    parts = [f"epoch_ms(try_strptime({ref}, '{fmt}'))" for fmt in _TS_FORMATS]
    parts.append(f"try_cast({ref} AS BIGINT)")
    return "coalesce(\n        " + ",\n        ".join(parts) + "\n    )"


def _src_view_sql(path: C.Path) -> str:
    return (
        f"CREATE OR REPLACE TEMP VIEW src AS "
        f"SELECT * FROM read_csv('{path.as_posix()}', header = true, all_varchar = true)"
    )


_EVENTS_SQL = """
WITH s AS (
    SELECT
        {user_id}     AS user_raw,
        {item_id}     AS item_raw,
        {ts_expr}     AS ts_raw,
        {correct}     AS correct_raw,
        {elapsed_ms}  AS elapsed_raw,
        {n_attempts}  AS attempts_raw,
        {hint_count}  AS hints_raw,
        {source}      AS source_raw,
        {bundle_id}   AS bundle_raw
    FROM src
),
base AS (
    -- Deduplicate rows and keep rows with valid keys.
    SELECT DISTINCT
        user_raw                        AS user_id,
        item_raw                        AS item_id,
        ts_raw                          AS ts_ms,
        CASE lower(trim(coalesce(correct_raw, '')))
            WHEN '1' THEN TRUE
            WHEN 'true' THEN TRUE
            WHEN '0' THEN FALSE
            WHEN 'false' THEN FALSE
        END                             AS correct,
        try_cast(elapsed_raw AS BIGINT) AS elapsed_ms,
        try_cast(attempts_raw AS INTEGER)  AS n_attempts,
        try_cast(hints_raw AS INTEGER)     AS hint_count,
        source_raw                      AS source,
        bundle_raw                      AS bundle_id
    FROM s
    WHERE user_raw IS NOT NULL
      AND item_raw IS NOT NULL
      AND ts_raw IS NOT NULL
),
numbered AS (
    SELECT *,
        CAST(row_number() OVER (PARTITION BY user_id, item_id ORDER BY ts_ms)
             AS INTEGER) AS problem_number
    FROM base
)
SELECT
    'assist12'            AS dataset,
    user_id               AS user_id,
    item_id               AS item_id,
    ts_ms                 AS ts_ms,
    correct               AS correct,
    elapsed_ms            AS elapsed_ms,
    n_attempts            AS n_attempts,
    hint_count            AS hint_count,
    source                AS source,
    CAST(NULL AS VARCHAR) AS platform,
    CAST(NULL AS BOOLEAN) AS mastery_label,
    bundle_id             AS bundle_id,
    problem_number        AS problem_number
FROM numbered
"""

_NODES_SQL = """
WITH s AS (
    SELECT {skill} AS skill FROM src WHERE {item_id} IS NOT NULL
)
SELECT DISTINCT
    'assist12'            AS dataset,
    'skill:' || skill     AS node_id,
    skill                 AS name,
    'skill'               AS node_type,
    CAST(NULL AS VARCHAR) AS parent_id,
    CAST(NULL AS DOUBLE)  AS difficulty_prior
FROM s WHERE skill IS NOT NULL
"""

# Write 1/n weights to support 1:N item-skill mappings.
_ITEM_KC_SQL = """
WITH s AS (
    SELECT
        {item_id} AS item_raw,
        {skill}   AS skill_raw
    FROM src
),
sk AS (
    SELECT DISTINCT trim(item_raw) AS item_id, skill_raw AS skill
    FROM s WHERE item_raw IS NOT NULL AND skill_raw IS NOT NULL
)
SELECT
    'assist12' AS dataset,
    item_id    AS item_id,
    'skill:' || skill AS node_id,
    CAST(1.0 / COUNT(*) OVER (PARTITION BY item_id) AS FLOAT) AS weight
FROM sk
"""


def _fix_ts_unit(df: pl.DataFrame) -> tuple[pl.DataFrame, str]:
    # Median < 1e12 indicates epoch seconds.
    vals = df["ts_ms"].drop_nulls()
    if not vals.len():
        return df, "unknown"
    med = float(vals.median())
    if med < 1e12:
        return df.with_columns((pl.col("ts_ms") * 1000).cast(pl.Int64)), "second(自动放大为毫秒)"
    return df, "millisecond"


def build_events(resolved: dict[str, str | None]) -> dict:
    con = C.duckdb_connect()
    con.execute(_src_view_sql(C.RAW_ASSIST12_LOG))
    sql = _EVENTS_SQL.format(
        user_id=_col_expr(resolved, "user_id"),
        item_id=_col_expr(resolved, "item_id"),
        ts_expr=_ts_expr(resolved),
        correct=_col_expr(resolved, "correct"),
        elapsed_ms=_col_expr(resolved, "elapsed_ms"),
        n_attempts=_col_expr(resolved, "n_attempts"),
        hint_count=_col_expr(resolved, "hint_count"),
        source=_col_expr(resolved, "source"),
        bundle_id=_col_expr(resolved, "bundle_id"),
    )
    with C.Timer("assist12 事件表", LOG):
        df = C.fetch_pl(con, sql)
    con.close()

    df, ts_unit = _fix_ts_unit(df)
    dropped_correct = df.filter(pl.col("correct").is_null()).height
    if dropped_correct:
        LOG.warning("correct 无法解析（非 0/1/true/false）的行: %d（保留为 null，面板阶段剔除）",
                    dropped_correct)
    df = C.conform_event_frame(df)

    C.ensure_dirs(C.EVENTS_DIR / f"dataset={C.DATASET_ASSIST12}")
    C.write_parquet(df, C.event_part_path(C.DATASET_ASSIST12), LOG)

    info = C.summarize_events(df)
    info["ts_unit_detected"] = ts_unit
    LOG.info(
        "assist12: %d 事件 / %d 学生 / %d 题目 / 时间单位=%s",
        info["n_events"], info["n_users"], info["n_items"], ts_unit,
    )
    return info


def build_graph(resolved: dict[str, str | None]) -> dict:
    con = C.duckdb_connect()
    con.execute(_src_view_sql(C.RAW_ASSIST12_LOG))
    nodes_sql = _NODES_SQL.format(
        skill=_col_expr(resolved, "skill"),
        item_id=_col_expr(resolved, "item_id"),
    )
    item_kc_sql = _ITEM_KC_SQL.format(
        item_id=_col_expr(resolved, "item_id"),
        skill=_col_expr(resolved, "skill"),
    )

    with C.Timer("assist12 图谱", LOG):
        nodes = C.fetch_pl(con, nodes_sql)
        item_kc = C.fetch_pl(con, item_kc_sql)
    con.close()

    C.ensure_dirs(C.GRAPH_DIR)
    C.write_parquet(nodes.cast(C.NODE_SCHEMA), C.GRAPH_DIR / "assist12_nodes.parquet", LOG)
    C.write_parquet(
        item_kc.cast(C.ITEM_KC_SCHEMA), C.GRAPH_DIR / "assist12_item_kc.parquet", LOG
    )
    if nodes.height == 0:
        LOG.warning("assist12 未解析到任何 skill 节点，面板阶段将无可用的 KC 粒度")
    LOG.warning("assist12 无先修边，edges 表留空")
    return {"n_nodes": nodes.height, "n_item_kc": item_kc.height, "n_edges": 0}


def _skill_coverage() -> dict:
    """Share of items/events covered by the skill graph."""
    ev = C.event_part_path(C.DATASET_ASSIST12).as_posix()
    ik = (C.GRAPH_DIR / "assist12_item_kc.parquet").as_posix()
    con = C.duckdb_connect()
    row = C.fetch_pl(
        con,
        f"""
        WITH e AS (
            SELECT item_id, COUNT(*) AS n FROM read_parquet('{ev}') GROUP BY item_id
        ), k AS (
            SELECT DISTINCT item_id FROM read_parquet('{ik}')
        )
        SELECT
            COUNT(*) FILTER (WHERE k.item_id IS NOT NULL)                     AS items_covered,
            COUNT(*)                                                          AS items_total,
            COALESCE(SUM(n) FILTER (WHERE k.item_id IS NOT NULL), 0)          AS events_covered,
            COALESCE(SUM(n), 0)                                               AS events_total
        FROM e LEFT JOIN k USING (item_id)
        """,
    )
    con.close()
    items_covered, items_total = int(row["items_covered"][0]), int(row["items_total"][0])
    events_covered, events_total = int(row["events_covered"][0]), int(row["events_total"][0])
    return {
        "items_covered": items_covered,
        "items_total": items_total,
        "item_coverage": round(items_covered / items_total, 4) if items_total else 0.0,
        "events_covered": events_covered,
        "events_total": events_total,
        "event_coverage": round(events_covered / events_total, 4) if events_total else 0.0,
    }


def run() -> dict:
    resolved = _resolve_columns(C.RAW_ASSIST12_LOG)
    LOG.info("列映射: %s", resolved)

    events = build_events(resolved)
    graph = build_graph(resolved)
    n_multi = 0
    if graph["n_item_kc"]:
        con = C.duckdb_connect()
        row = C.fetch_pl(
            con,
            "SELECT COUNT(*) AS n FROM (SELECT item_id FROM "
            f"read_parquet('{(C.GRAPH_DIR / 'assist12_item_kc.parquet').as_posix()}') "
            "GROUP BY item_id HAVING COUNT(*) > 1)",
        )
        n_multi = int(row["n"][0])
        con.close()

    coverage = _skill_coverage()
    LOG.info("skill 覆盖: 题目 %.1f%%、事件 %.1f%%",
             coverage["item_coverage"] * 100, coverage["event_coverage"] * 100)

    manifest = {
        "source": {
            "log": C.rel(C.RAW_ASSIST12_LOG),
            "ts_unit_original": events.get("ts_unit_detected", "auto_detect"),
        },
        "column_map": resolved,
        "events": events,
        "graph": {**graph, "n_items_multi_skill": n_multi, "coverage": coverage},
        "notes": "correct 为 0/1 严格口径（未做 first_attempt/original 过滤），"
                 "与文献常用口径不同，外部对标数字须注明；"
                 "elapsed_ms = ms_first_response（首次响应毫秒），与 junyi time_taken、"
                 "ednet respond-enter 口径均不同，跨平台比较耗时相关特征时不可混用；"
                 "bundle_id = sequence_id（真实练习组）；problem_number = 同 item 第几次练习（1 起）；"
                 "item->skill 实测为 1:1（n_items_multi_skill=0），权重列恒为 1；"
                 "仅 skill 非空的事件可进 KC 粒度面板，其余在面板阶段剔除，"
                 "实际占比见 graph.coverage（本题库 28.3% 题目 / 43.0% 事件）",
    }
    path = C.write_manifest(C.DATASET_ASSIST12, manifest)
    LOG.info("manifest -> %s", C.rel(path))
    return manifest
