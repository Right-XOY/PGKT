# Events -> .npy memmaps + index.parquet, stored contiguously per user.

from __future__ import annotations

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from . import common as C

LOG = C.get_logger("etl.sequences")

_NULL_SENTINEL = -1  # missing-value sentinel in .npy arrays

_ARRAY_DTYPES: dict[str, np.dtype] = {
    "item_code": np.dtype(np.int32),
    "correct": np.dtype(np.int8),
    "dt_ms": np.dtype(np.int64),
    "elapsed_ms": np.dtype(np.int64),
    "n_attempts": np.dtype(np.int32),
    "hint_count": np.dtype(np.int32),
    "mastery_label": np.dtype(np.int8),
    "problem_number": np.dtype(np.int32),
    "bundle_code": np.dtype(np.int32),
}


def _split_expr(name: str) -> pl.Expr:
    if name == "none":
        return pl.lit("all").alias("split")
    # Stable 80/10/10 hash split per user.
    bucket = (pl.col("user_id").hash(seed=20261030) % 10).cast(pl.Int8)
    return (
        pl.when(bucket <= 7).then(pl.lit("train"))
        .when(bucket == 8).then(pl.lit("val"))
        .otherwise(pl.lit("test"))
        .alias("split")
    )


def _event_parts(dataset: str) -> list:
    parts = sorted((C.EVENTS_DIR / f"dataset={dataset}").rglob("*.parquet"))
    if not parts:
        raise FileNotFoundError(
            f"事件表不存在，请先跑事件 ETL: {C.EVENTS_DIR / f'dataset={dataset}'}"
        )
    return parts


def _build_vocab(parts: list) -> pl.DataFrame:
    con = C.duckdb_connect()
    files = [p.as_posix() for p in parts]
    vocab = C.fetch_pl(con, "SELECT DISTINCT item_id FROM read_parquet(?)", [files])
    vocab = (
        vocab.drop_nulls("item_id")
        .sort("item_id")
        .with_row_index("item_code")
        .with_columns(pl.col("item_code").cast(pl.Int32))
    )
    con.close()
    return vocab


def _build_bundle_vocab(parts: list) -> pl.DataFrame:
    # Empty bundle_vocab is expected for junyi.
    con = C.duckdb_connect()
    files = [p.as_posix() for p in parts]
    items = C.fetch_pl(con, "SELECT DISTINCT bundle_id FROM read_parquet(?)", [files])
    items = (
        items.drop_nulls("bundle_id")
        .sort("bundle_id")
        .with_row_index("bundle_code")
        .with_columns(pl.col("bundle_code").cast(pl.Int32))
    )
    con.close()
    return items


def build(dataset: str, split: str = "hash") -> dict:
    out_dir = C.SEQ_DIR / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    parts = _event_parts(dataset)
    total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in parts)
    LOG.info("%s: %d 个 part，共 %d 事件", dataset, len(parts), total_rows)

    with C.Timer(f"{dataset} 序列物化", LOG):
        vocab = _build_vocab(parts)
        bundle_vocab = _build_bundle_vocab(parts)
        LOG.info("词表 %d 个 item，%d 个 bundle", vocab.height, bundle_vocab.height)

        # Preallocate memmaps to bound peak memory.
        arrays = {
            name: np.lib.format.open_memmap(
                out_dir / f"{name}.npy", mode="w+", dtype=dt, shape=(total_rows,)
            )
            for name, dt in _ARRAY_DTYPES.items()
        }

        offsets = np.zeros(0, dtype=np.int64)
        index_frames: list[pl.DataFrame] = []
        cursor = 0

        for i, part in enumerate(parts):
            df = (
                pl.read_parquet(part, columns=list(C.EVENT_COLUMNS))
                .sort(["user_id", "ts_ms", "item_id"])
                # Keep row order across joins so arrays stay aligned with index.
                .with_row_index("_rid")
                .with_columns(
                    (
                        pl.col("ts_ms") - pl.col("ts_ms").shift(1).over("user_id")
                    ).alias("dt_ms")
                )
                .join(vocab, on="item_id", how="left")
                .join(bundle_vocab, on="bundle_id", how="left")
                .sort("_rid")
            )
            if df["item_code"].null_count():
                LOG.warning(
                    "%s 有 %d 条事件 item_id 不在词表内（应为 0）",
                    part.name, df["item_code"].null_count(),
                )

            n = df.height
            sl = slice(cursor, cursor + n)
            arrays["item_code"][sl] = df["item_code"].fill_null(_NULL_SENTINEL).to_numpy()
            arrays["correct"][sl] = (
                df["correct"].cast(pl.Int8).fill_null(_NULL_SENTINEL).to_numpy()
            )
            arrays["dt_ms"][sl] = df["dt_ms"].fill_null(_NULL_SENTINEL).to_numpy()
            arrays["elapsed_ms"][sl] = (
                df["elapsed_ms"].fill_null(_NULL_SENTINEL).to_numpy()
            )
            arrays["n_attempts"][sl] = (
                df["n_attempts"].cast(pl.Int32).fill_null(_NULL_SENTINEL).to_numpy()
            )
            arrays["hint_count"][sl] = (
                df["hint_count"].cast(pl.Int32).fill_null(_NULL_SENTINEL).to_numpy()
            )
            arrays["mastery_label"][sl] = (
                df["mastery_label"].cast(pl.Int8).fill_null(_NULL_SENTINEL).to_numpy()
            )
            arrays["problem_number"][sl] = (
                df["problem_number"].cast(pl.Int32).fill_null(_NULL_SENTINEL).to_numpy()
            )
            arrays["bundle_code"][sl] = (
                df["bundle_code"].cast(pl.Int32).fill_null(_NULL_SENTINEL).to_numpy()
            )

            counts = df.group_by("user_id", maintain_order=True).len()
            local_off = np.zeros(counts.height + 1, dtype=np.int64)
            np.cumsum(counts["len"].to_numpy(), out=local_off[1:])
            # Drop the duplicated boundary offset after the first part.
            offsets = np.concatenate(
                [offsets, cursor + (local_off if i == 0 else local_off[1:])]
            )
            index_frames.append(
                counts.select("user_id").with_columns(
                    pl.Series("offset", (cursor + local_off[:-1]).astype(np.int64)),
                    pl.Series("length", counts["len"].to_numpy().astype(np.int64)),
                )
            )
            cursor += n

        index = pl.concat(index_frames, how="vertical")
        if index["user_id"].n_unique() != index.height:
            raise RuntimeError(
                "有用户的事件跨越了多个 part，按 part 增量物化会把 dt_ms 算错。"
                "请先确认事件表的 part 划分是按 user 切的。"
            )

        for mm in arrays.values():
            mm.flush()
        del arrays
        # Keep index in storage order to match offsets and arrays.
        index = index.with_columns(_split_expr(split))

        # Validate offsets against index.
        if len(offsets) != index.height + 1:
            raise RuntimeError(
                f"offsets 长度 {len(offsets)} != users+1 {index.height + 1}"
            )
        if int(offsets[-1]) != cursor:
            raise RuntimeError(f"offsets 末值 {offsets[-1]} != 事件总数 {cursor}")
        if not np.array_equal(np.diff(offsets), index["length"].to_numpy()):
            raise RuntimeError("offsets 的步长与 index.length 不一致，分桶边界有重复")

        np.save(out_dir / "offsets.npy", offsets)
        C.write_parquet(index, out_dir / "index.parquet", LOG)
        C.write_parquet(vocab, out_dir / "vocab.parquet", LOG)
        C.write_parquet(bundle_vocab, out_dir / "bundle_vocab.parquet", LOG)

    split_counts = index.group_by("split").len().sort("split").rows()
    info = {
        "n_events": int(cursor),
        "n_users": int(index.height),
        "n_items": int(vocab.height),
        "split_users": {k: int(v) for k, v in split_counts},
        "arrays": {k: str(v) for k, v in _ARRAY_DTYPES.items()},
        "null_sentinel": _NULL_SENTINEL,
    }
    LOG.info("序列完成: %s", info)
    return info
