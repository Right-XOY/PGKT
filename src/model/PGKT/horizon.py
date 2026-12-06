# Evaluation protocol: practice-count n buckets, few-shot/cold-start views, delta strata.

from __future__ import annotations

import numpy as np

N_BUCKET_NAMES = ["N1", "N2", "N3", "N4"]
N_BUCKET_RANGES = ["n=1", "n=2-3", "n=4-10", "n>=11"]

DELTA_BUCKET_NAMES = ["<=1d", "1-7d", "7-30d", ">30d"]


def bucket_of_n(n: np.ndarray) -> np.ndarray:
    n = np.asarray(n, dtype=np.float64)
    out = np.full(n.size, -1, dtype=np.int8)
    out[(n >= 1) & (n <= 1)] = 0
    out[(n >= 2) & (n <= 3)] = 1
    out[(n >= 4) & (n <= 10)] = 2
    out[n >= 11] = 3
    return out


def bucket_name(i: int) -> str:
    return N_BUCKET_NAMES[i] if 0 <= i < len(N_BUCKET_NAMES) else "na"


def bucket_range(i: int) -> str:
    return N_BUCKET_RANGES[i] if 0 <= i < len(N_BUCKET_RANGES) else "na"


def few_shot_mask(n: np.ndarray) -> np.ndarray:
    n = np.asarray(n, dtype=np.float64)
    return (n >= 1) & (n <= 3)


def cold_mask(n: np.ndarray) -> np.ndarray:
    return np.asarray(n, dtype=np.float64) <= 0


def group_spans(user: np.ndarray, kc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = int(np.size(user))
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    new = np.r_[True, (user[1:] != user[:-1]) | (kc[1:] != kc[:-1])]
    starts = np.flatnonzero(new)
    return starts.astype(np.int64), np.r_[starts[1:], n].astype(np.int64)


def delta_from_panel(panel) -> np.ndarray:
    d = np.asarray(panel.gap_min, dtype=np.float64).copy()
    d[np.asarray(panel.n_prior) <= 0] = np.nan
    d[~np.isfinite(d)] = np.nan
    d[d < 0] = 0.0
    return d


def delta_edges_from_train(
    delta_min: np.ndarray, row_mask: np.ndarray, quantiles: list[float] | tuple[float, ...],
) -> np.ndarray:
    d = np.asarray(delta_min, dtype=np.float64)[np.asarray(row_mask, dtype=bool)]
    d = d[np.isfinite(d)]
    if d.size == 0:
        return np.asarray(quantiles, dtype=np.float64) * 0.0
    return np.quantile(d, [float(q) for q in quantiles]) / 1440.0


def delta_bucket(delta_min: np.ndarray, edges_days: np.ndarray) -> np.ndarray:
    d = np.asarray(delta_min, dtype=np.float64)
    out = np.full(d.size, -1, dtype=np.int8)
    ok = np.isfinite(d)
    if not ok.any():
        return out
    edges = np.asarray(edges_days, dtype=np.float64) * 1440.0
    out[ok] = np.searchsorted(edges, d[ok], side="left").astype(np.int8)
    return out


def delta_bucket_name(i: int) -> str:
    return DELTA_BUCKET_NAMES[i] if 0 <= i < len(DELTA_BUCKET_NAMES) else "na"


def massed_mask(panel, delta_min: np.ndarray, thr_minutes: float) -> np.ndarray:
    rep = getattr(panel, "practice_repeat", None)
    if rep is not None and np.size(rep) == len(panel):
        return np.asarray(rep, dtype=bool)
    d = np.asarray(delta_min, dtype=np.float64)
    out = np.zeros(d.size, dtype=bool)
    ok = np.isfinite(d)
    out[ok] = d[ok] < float(thr_minutes)
    return out


def returner_rows(panel, delta_min: np.ndarray, thr_days: float = 1.0) -> np.ndarray:
    d = np.asarray(delta_min, dtype=np.float64)
    starts, ends = group_spans(panel.user, panel.kc)
    flag = np.zeros(d.size, dtype=bool)
    thr = float(thr_days) * 1440.0
    for s, e in zip(starts, ends):
        v = d[s:e]
        if np.isfinite(v).any() and np.nanmax(v) > thr:
            flag[s:e] = True
    return flag


def single_visit_rows(panel, delta_min: np.ndarray) -> np.ndarray:
    starts, ends = group_spans(panel.user, panel.kc)
    flag = np.zeros(len(panel), dtype=bool)
    for s, e in zip(starts, ends):
        if e - s <= 1:
            flag[s:e] = True
    return flag
