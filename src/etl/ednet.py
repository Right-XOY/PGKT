# EdNet KT3 ETL: respond events only; correct by answer match; elapsed_ms from prior enter.

from __future__ import annotations

import polars as pl

from . import common as C

LOG = C.get_logger("etl.ednet")

# elapsed_ms must be filled per user in time order, not paired by item.
_BATCH_SQL = """
WITH raw AS (
    SELECT * FROM read_csv(?, header = true, all_varchar = true, filename = true)
),
seq AS (
    SELECT
        regexp_extract(filename, 'u([0-9]+)\\.csv$', 1) AS user_id,
        CAST(TRY_CAST(trim(timestamp) AS BIGINT) AS BIGINT) AS ts_ms,
        lower(trim(action_type))                        AS action_type,
        trim(item_id)                                   AS item_id,
        NULLIF(trim(source), '')                        AS source,
        NULLIF(lower(trim(user_answer)), '')            AS user_answer,
        NULLIF(trim(platform), '')                      AS platform,
        CASE WHEN lower(trim(action_type)) = 'enter'
             THEN CAST(TRY_CAST(trim(timestamp) AS BIGINT) AS BIGINT) END AS enter_ts
    FROM raw
),
filled AS (
    SELECT *,
        last_value(enter_ts IGNORE NULLS) OVER (
            PARTITION BY user_id
            ORDER BY ts_ms
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS cur_enter
    FROM seq
)
SELECT
    'ednet_kt3'                                 AS dataset,
    f.user_id                                   AS user_id,
    f.item_id                                   AS item_id,
    f.ts_ms                                     AS ts_ms,
    CASE
        WHEN q.correct_answer IS NULL THEN NULL
        WHEN f.user_answer IS NULL THEN NULL
        ELSE (f.user_answer = lower(trim(q.correct_answer)))
    END                                         AS correct,
    CASE
        WHEN f.cur_enter IS NULL OR f.ts_ms < f.cur_enter THEN NULL
        ELSE f.ts_ms - f.cur_enter
    END                                         AS elapsed_ms,
    CAST(NULL AS INTEGER)                       AS n_attempts,
    CAST(NULL AS INTEGER)                       AS hint_count,
    f.source                                    AS source,
    f.platform                                 AS platform,
    CAST(NULL AS BOOLEAN)                       AS mastery_label,
    q.bundle_id                                 AS bundle_id,
    q.part                                      AS problem_number
FROM filled f
LEFT JOIN questions q ON f.item_id = q.question_id
WHERE f.action_type = 'respond'
  AND f.item_id IS NOT NULL
  AND f.ts_ms IS NOT NULL
"""

_QUESTIONS_SQL = """
CREATE OR REPLACE TEMP TABLE questions AS
SELECT
    trim(question_id)                     AS question_id,
    trim(correct_answer)                  AS correct_answer,
    NULLIF(trim(tags), '')                AS tags,
    NULLIF(trim(bundle_id), '')           AS bundle_id,
    TRY_CAST(NULLIF(trim(part), '') AS INTEGER) AS part
FROM read_csv(?, header = true, all_varchar = true)
"""


def _kt3_files(max_files: int | None) -> list[str]:
    C.require_dir(C.RAW_EDNET_KT3, " ednet kt3 目录")
    files = sorted(C.RAW_EDNET_KT3.rglob("*.csv"))
    if max_files is not None:
        files = files[:max_files]
    return [f.as_posix() for f in files]


def _read_batch(con, batch: list[str], bad: list[tuple[str, str]]) -> pl.DataFrame:
    # Fall back to per-file reads if a batch fails.
    try:
        return C.fetch_pl(con, _BATCH_SQL, [batch])
    except Exception as exc:  # noqa: BLE001
        LOG.warning("批次读取失败，降级逐文件：%s", str(exc).splitlines()[0][:160])

    frames: list[pl.DataFrame] = []
    for path in batch:
        try:
            frames.append(C.fetch_pl(con, _BATCH_SQL, [[path]]))
        except Exception as exc:  # noqa: BLE001
            bad.append((path, str(exc).splitlines()[0][:200]))
    if not frames:
        return C.fetch_pl(con, _BATCH_SQL, [batch[:0]])  # empty frame, keep schema
    return pl.concat(frames, how="vertical_relaxed")


def build_events(max_files: int | None = None, batch_files: int = 2000) -> dict:
    files = _kt3_files(max_files)
    if not files:
        raise FileNotFoundError(f"未找到 kt3 文件: {C.RAW_EDNET_KT3}")
    LOG.info("kt3 文件数 %d（batch=%d）", len(files), batch_files)

    con = C.duckdb_connect()
    con.execute(_QUESTIONS_SQL, [str(C.RAW_EDNET_QUESTIONS)])

    C.ensure_dirs(C.EVENTS_DIR / f"dataset={C.DATASET_EDNET}")
    # Remove stale parts before rewriting.
    for stale in (C.EVENTS_DIR / f"dataset={C.DATASET_EDNET}").rglob("*.parquet"):
        stale.unlink()
    stats = {"n_events": 0, "n_users": 0, "n_items": 0}
    user_set: set[str] = set()
    item_set: set[str] = set()
    bad: list[tuple[str, str]] = []
    n_parts = 0

    with C.Timer("ednet_kt3 事件表", LOG):
        for bucket, batch in enumerate(C.chunked(files, batch_files)):
            df = C.conform_event_frame(_read_batch(con, batch, bad))
            C.write_parquet(
                df, C.event_part_path(C.DATASET_EDNET, part=0, bucket=bucket)
            )
            stats["n_events"] += df.height
            user_set.update(df["user_id"].unique().to_list())
            item_set.update(df["item_id"].unique().to_list())
            n_parts += 1
            LOG.info(
                "bucket %03d: %d 文件 -> %d 事件（累计 %d）",
                bucket, len(batch), df.height, stats["n_events"],
            )
    con.close()

    if bad:
        C.ensure_dirs(C.INTERIM)
        report = C.INTERIM / "ednet_kt3_bad_files.csv"
        pl.DataFrame(bad, schema=["path", "error"], orient="row").write_csv(report)
        LOG.warning("坏文件 %d 个，清单 -> %s", len(bad), C.rel(report))

    stats["n_users"] = len(user_set)
    stats["n_items"] = len(item_set)
    stats["n_parts"] = n_parts
    stats["n_files_read"] = len(files)
    stats["n_bad_files"] = len(bad)
    LOG.info(
        "ednet_kt3: %d 事件 / %d 学生 / %d 题目 / %d 分桶 / %d 坏文件",
        stats["n_events"], stats["n_users"], stats["n_items"], n_parts, len(bad),
    )
    return stats


def build_graph(max_files: int | None = None) -> dict:
    C.require_file(C.RAW_EDNET_QUESTIONS, " ednet questions.csv")
    con = C.duckdb_connect()

    nodes_sql = """
    WITH q AS (SELECT * FROM read_csv(?, header = true, all_varchar = true))
    SELECT DISTINCT
        'ednet_kt3' AS dataset,
        'tag:' || trim(t) AS node_id,
        trim(t)           AS name,
        'tag'             AS node_type,
        CAST(NULL AS VARCHAR) AS parent_id,
        CAST(NULL AS DOUBLE)  AS difficulty_prior
    FROM q, unnest(string_split(trim(tags), ';')) AS u(t)
    WHERE trim(t) <> '' AND trim(tags) <> ''
    """

    item_kc_sql = """
    WITH q AS (SELECT * FROM read_csv(?, header = true, all_varchar = true)),
    e AS (
        SELECT DISTINCT trim(question_id) AS question_id, trim(t) AS tag
        FROM q, unnest(string_split(trim(tags), ';')) AS u(t)
        WHERE trim(t) <> '' AND trim(tags) <> ''
    )
    SELECT
        'ednet_kt3' AS dataset,
        question_id AS item_id,
        'tag:' || tag AS node_id,
        CAST(1.0 / COUNT(*) OVER (PARTITION BY question_id) AS FLOAT) AS weight
    FROM e
    """

    with C.Timer("ednet_kt3 图谱", LOG):
        nodes = C.fetch_pl(con, nodes_sql, [str(C.RAW_EDNET_QUESTIONS)])
        item_kc = C.fetch_pl(con, item_kc_sql, [str(C.RAW_EDNET_QUESTIONS)])
    con.close()

    C.ensure_dirs(C.GRAPH_DIR)
    C.write_parquet(nodes.cast(C.NODE_SCHEMA), C.GRAPH_DIR / "ednet_kt3_nodes.parquet", LOG)
    C.write_parquet(
        item_kc.cast(C.ITEM_KC_SCHEMA), C.GRAPH_DIR / "ednet_kt3_item_kc.parquet", LOG
    )
    LOG.warning("ednet_kt3 无前置关系，edges 表留空（仅 tags 共现可后续推理）")
    return {"n_nodes": nodes.height, "n_item_kc": item_kc.height, "n_edges": 0}


def run(max_files: int | None = None, batch_files: int = 2000) -> dict:
    events = build_events(max_files=max_files, batch_files=batch_files)
    graph = build_graph(max_files=max_files)
    manifest = {
        "source": {
            "kt3_dir": C.rel(C.RAW_EDNET_KT3),
            "questions": C.rel(C.RAW_EDNET_QUESTIONS),
            "ts_unit_original": "millisecond",
            "sampled": max_files is not None,
        },
        "events": events,
        "graph": graph,
        "notes": "仅保留 respond；correct 由 user_answer 与 correct_answer 大小写不敏感比对；"
                 "elapsed_ms = respond - 此前最近一次 enter，包含中途离开的闲置时间，"
                 "极端值（p99 约 5 分钟，最大数小时）不做截断，建模阶段自行 log1p 或截尾",
    }
    C.write_manifest(C.DATASET_EDNET, manifest)
    return manifest
