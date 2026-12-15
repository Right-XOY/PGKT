# Shared ETL helpers: paths, event schema, parquet IO, manifests.

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Iterable

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
# Share env vars with src/common.py so PGKT reads ETL output directly.
DATA_DIR = Path(os.environ.get("PGKT_DATA_DIR", ROOT / "data"))
RAW = Path(os.environ.get("PGKT_RAW_DIR", DATA_DIR / "raw"))
INTERIM = DATA_DIR / "interim"
PROCESSED = Path(os.environ.get("PGKT_PROCESSED_DIR", DATA_DIR / "processed"))
EVENTS_DIR = PROCESSED / "events"
GRAPH_DIR = PROCESSED / "graph"
SEQ_DIR = PROCESSED / "sequences"
META_DIR = PROCESSED / "_meta"

RAW_JUNYI_LOG = RAW / "junyi" / "logs" / "junyi_ProblemLog_original.csv"
RAW_JUNYI_EXERCISE = RAW / "junyi" / "exercises" / "junyi_Exercise_table.csv"
RAW_EDNET_KT3 = RAW / "ednet" / "kt3"
RAW_EDNET_QUESTIONS = RAW / "ednet" / "contents" / "questions.csv"


def _prefer_existing(default: Path, *alternatives: Path) -> Path:
    if default.exists():
        return default
    for alt in alternatives:
        if alt.exists():
            return alt
    return default


RAW_ASSIST12_LOG = _prefer_existing(
    RAW / "assist12" / "logs" / "assistments_2012_2013.csv",
    RAW / "assist12" / "logs" / "2012-2013-data-with-predictions-4-final.csv",
)

DATASET_JUNYI = "junyi"
DATASET_EDNET = "ednet_kt3"
DATASET_ASSIST12 = "assist12"

# Platform alias -> event dataset name.
PLATFORM_DATASETS: dict[str, str] = {
    "junyi": DATASET_JUNYI,
    "ednet": DATASET_EDNET,
    "assist12": DATASET_ASSIST12,
}


def dataset_of(platform: str) -> str:
    ds = PLATFORM_DATASETS.get(platform)
    if ds is None:
        raise KeyError(f"未知 platform: {platform}（已注册: {sorted(PLATFORM_DATASETS)}）")
    return ds


# Missing values are null; -1 is only used as a sentinel in .npy arrays.
EVENT_SCHEMA: dict[str, pl.DataType] = {
    "dataset": pl.Utf8,
    "user_id": pl.Utf8,
    "item_id": pl.Utf8,
    "ts_ms": pl.Int64,
    "correct": pl.Boolean,
    "elapsed_ms": pl.Int64,
    "n_attempts": pl.Int32,
    "hint_count": pl.Int32,
    "source": pl.Utf8,
    "platform": pl.Utf8,
    "mastery_label": pl.Boolean,
    "bundle_id": pl.Utf8,
    "problem_number": pl.Int32,
}
EVENT_COLUMNS: list[str] = list(EVENT_SCHEMA)

NODE_SCHEMA: dict[str, pl.DataType] = {
    "dataset": pl.Utf8,
    "node_id": pl.Utf8,
    "name": pl.Utf8,
    "node_type": pl.Utf8,
    "parent_id": pl.Utf8,
    "difficulty_prior": pl.Float64,
}
EDGE_SCHEMA: dict[str, pl.DataType] = {
    "dataset": pl.Utf8,
    "src_node_id": pl.Utf8,
    "dst_node_id": pl.Utf8,
    "edge_type": pl.Utf8,
}
ITEM_KC_SCHEMA: dict[str, pl.DataType] = {
    "dataset": pl.Utf8,
    "item_id": pl.Utf8,
    "node_id": pl.Utf8,
    "weight": pl.Float32,
}


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)


def rel(path: Path) -> str:
    """Path relative to repo root, or absolute if outside it."""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def require_file(path: Path, desc: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"缺少{desc}: {path}")
    return path


def require_dir(path: Path, desc: str) -> Path:
    if not path.is_dir():
        raise FileNotFoundError(f"缺少{desc}: {path}")
    return path


def ensure_dirs(*dirs: Path) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def duckdb_connect():
    import duckdb

    con = duckdb.connect()
    con.execute(f"SET threads = {max(1, (os.cpu_count() or 4) - 1)}")
    con.execute("SET preserve_insertion_order = false")
    return con


def fetch_pl(con, sql: str, params: list | None = None) -> pl.DataFrame:
    import warnings

    with warnings.catch_warnings():
        # Ignore spurious duckdb Arrow warning on bound parameters.
        warnings.filterwarnings("ignore", message="Arrow output on a DB-API result")
        rel_res = con.execute(sql, params or [])
        return pl.from_arrow(rel_res.to_arrow_table())


def conform_event_frame(df: pl.DataFrame) -> pl.DataFrame:
    missing = [c for c in EVENT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"事件表缺少必需列: {missing}")
    return df.select(
        [pl.col(c).cast(EVENT_SCHEMA[c], strict=False) for c in EVENT_COLUMNS]
    ).sort(["user_id", "ts_ms", "item_id"])


def write_parquet(df: pl.DataFrame, path: Path, log: logging.Logger | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="zstd", statistics=True)
    if log:
        size = path.stat().st_size / 1024 / 1024
        log.info("写出 %s  rows=%d  %.1f MB", rel(path), df.height, size)


def event_part_path(dataset: str, part: int = 0, bucket: int | None = None) -> Path:
    d = EVENTS_DIR / f"dataset={dataset}"
    if bucket is not None:
        d = d / f"bucket={bucket:03d}"
    return d / f"part-{part:04d}.parquet"


def event_glob(dataset: str) -> str:
    return str(EVENTS_DIR / f"dataset={dataset}" / "**" / "*.parquet")


def write_manifest(dataset: str, payload: dict[str, Any]) -> Path:
    ensure_dirs(META_DIR)
    payload = {"dataset": dataset, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **payload}
    path = META_DIR / f"{dataset}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def summarize_events(df: pl.DataFrame) -> dict[str, Any]:
    n = df.height
    return {
        "n_events": n,
        "n_users": df["user_id"].n_unique(),
        "n_items": df["item_id"].n_unique(),
        "ts_ms_min": int(df["ts_ms"].min()) if n else None,
        "ts_ms_max": int(df["ts_ms"].max()) if n else None,
        "null_ratio": {
            c: round(float(df[c].null_count()) / n, 4) if n else None
            for c in EVENT_COLUMNS
        },
    }


class Timer:
    def __init__(self, label: str, log: logging.Logger):
        self.label = label
        self.log = log

    def __enter__(self):
        self.t0 = time.perf_counter()
        self.log.info("开始 %s", self.label)
        return self

    def __exit__(self, *exc):
        self.log.info("完成 %s，用时 %.1fs", self.label, time.perf_counter() - self.t0)
        return False


def chunked(items: Iterable, size: int):
    buf: list = []
    for x in items:
        buf.append(x)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf
