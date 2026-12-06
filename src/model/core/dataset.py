# Sequence access layer: read sequences/*.npy as per-student response sequences (read-only mmap).

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from ... import common as C

ARRAY_NAMES = (
    "item_code", "correct", "dt_ms", "elapsed_ms", "mastery_label",
    "problem_number", "bundle_code",
)

NULL_SENTINEL = -1


@dataclass
class SequenceBank:
    dataset: str
    index: pl.DataFrame
    offsets: np.ndarray
    arrays: dict[str, np.ndarray]
    vocab: pl.DataFrame

    @classmethod
    def open(cls, dataset: str) -> "SequenceBank":
        root = C.SEQ_DIR / dataset
        if not (root / "index.parquet").exists():
            raise FileNotFoundError(
                f"缺少序列产物: {root}。请先按 data/README.md 准备 processed/sequences。"
            )
        index = pl.read_parquet(root / "index.parquet")
        offsets = np.load(root / "offsets.npy")
        arrays = {
            name: np.load(root / f"{name}.npy", mmap_mode="r") for name in ARRAY_NAMES
        }
        vocab = pl.read_parquet(root / "vocab.parquet")

        if len(offsets) != index.height + 1:
            raise RuntimeError(
                f"offsets 长度 {len(offsets)} 与用户数 {index.height} 不匹配，"
                "请按 data/README.md 重新准备 processed/sequences"
            )
        return cls(dataset, index, offsets, arrays, vocab)

    @property
    def n_users(self) -> int:
        return self.index.height

    @property
    def n_events(self) -> int:
        return int(self.offsets[-1])

    @property
    def n_items(self) -> int:
        return int(self.vocab.height)

    def user_slice(self, row: int) -> tuple[int, int]:
        return int(self.offsets[row]), int(self.offsets[row + 1])

    def select_users(
        self,
        split: str | None = None,
        min_events: int | None = None,
        max_events: int | None = None,
        max_users: int | None = None,
        seed: int = 0,
    ) -> np.ndarray:
        expr = pl.lit(True)
        if split not in (None, "all"):
            expr = expr & (pl.col("split") == split)
        if min_events is not None:
            expr = expr & (pl.col("length") >= min_events)
        if max_events is not None:
            expr = expr & (pl.col("length") <= max_events)
        rows = (
            self.index.with_row_index("_row").filter(expr).select("_row")["_row"].to_numpy()
        )
        if max_users is not None and rows.size > max_users:
            rng = np.random.default_rng(seed)
            rows = np.sort(rng.choice(rows, max_users, replace=False))
        return rows

    PLACEHOLDER_NODES = ("tag:-1",)

    def load_kc_map(self) -> tuple[np.ndarray, list[str]]:
        path = C.GRAPH_DIR / f"{self.dataset}_item_kc.parquet"
        if not path.exists():
            raise FileNotFoundError(f"缺少图谱产物: {path}")

        ik = (
            pl.read_parquet(path)
            .filter(~pl.col("node_id").is_in(list(self.PLACEHOLDER_NODES)))
            .join(self.vocab, on="item_id", how="inner")
            .filter(pl.col("item_code").is_not_null())
            .sort(["item_code", "node_id"])
            .unique(subset=["item_code"], keep="first")
        )
        nodes = sorted(ik["node_id"].unique().to_list())
        node_pos = {n: i for i, n in enumerate(nodes)}

        kc_of_item = np.full(self.n_items, NULL_SENTINEL, dtype=np.int32)
        kc_of_item[ik["item_code"].to_numpy()] = np.array(
            [node_pos[n] for n in ik["node_id"].to_list()], dtype=np.int32
        )
        return kc_of_item, nodes

    def kc_sequences(
        self,
        rows: np.ndarray,
        kc_of_item: np.ndarray,
        max_len: int | None = None,
        keep: str = "tail",
    ) -> tuple[list[list[np.ndarray]], list[list[int]]]:
        n_kc = int(kc_of_item.max()) + 1 if kc_of_item.size else 0
        seqs: list[list[np.ndarray]] = [[] for _ in range(n_kc)]
        owners: list[list[int]] = [[] for _ in range(n_kc)]

        corr = self.arrays["correct"]
        items = self.arrays["item_code"]

        for row in rows:
            start, end = self.user_slice(int(row))
            if end <= start:
                continue
            obs_all = np.asarray(corr[start:end], dtype=np.int8)
            code_all = np.asarray(items[start:end], dtype=np.int64)
            valid = (obs_all != NULL_SENTINEL) & (code_all >= 0)
            if not valid.all():
                obs_all, code_all = obs_all[valid], code_all[valid]
            if obs_all.size == 0:
                continue
            kc_all = kc_of_item[code_all]
            for kc in np.unique(kc_all):
                if kc < 0:
                    continue
                obs = obs_all[kc_all == kc]
                if max_len is not None and obs.size > max_len:
                    obs = obs[-max_len:] if keep == "tail" else obs[:max_len]
                seqs[int(kc)].append(obs.astype(np.float32))
                owners[int(kc)].append(int(row))

        return seqs, owners


def pad_batch(seqs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.array([s.size for s in seqs], dtype=np.int64)
    T = int(lengths.max())
    B = len(seqs)
    obs = np.zeros((B, T), dtype=np.float32)
    mask = np.zeros((B, T), dtype=bool)
    for i, s in enumerate(seqs):
        obs[i, : s.size] = s
        mask[i, : s.size] = True
    return obs, mask
