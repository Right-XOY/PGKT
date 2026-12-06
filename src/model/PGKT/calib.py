# Calibration layer: NLL / Brier / ECE / calibration slope / AUC, temperature scaling, block bootstrap.

from __future__ import annotations

import numpy as np

EPS = 1e-9


def clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)


def logit(p: np.ndarray) -> np.ndarray:
    p = clip(p)
    return np.log(p / (1.0 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)))


def row_nll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    y, p = np.asarray(y, dtype=np.float64), clip(p)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def row_brier(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (np.asarray(y, dtype=np.float64) - clip(p)) ** 2


def nll(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(row_nll(y, p))) if len(y) else float("nan")


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(row_brier(y, p))) if len(y) else float("nan")


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10, equal_freq: bool = True) -> float:
    y, p = np.asarray(y, dtype=np.float64), clip(p)
    n = y.size
    if n == 0:
        return float("nan")
    if equal_freq:
        order = np.argsort(p, kind="stable")
        idx = np.empty(n, dtype=np.int64)
        idx[order] = np.minimum((np.arange(n) * bins) // max(n, 1), bins - 1)
    else:
        idx = np.clip(np.digitize(p, np.linspace(0.0, 1.0, bins + 1)[1:-1]), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += float(m.mean()) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(tot)


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, clip(p)))


def slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    y = np.asarray(y, dtype=np.float64)
    if y.size < 20 or y.min() == y.max():
        return float("nan"), float("nan")
    x = logit(p).reshape(-1, 1)
    if float(np.std(x)) < 1e-12:
        return float("nan"), float("nan")
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    try:
        lr.fit(x, y)
    except Exception:
        return float("nan"), float("nan")
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def fit_temperature(y: np.ndarray, p: np.ndarray, bounds=(0.2, 5.0)) -> float:
    from scipy.optimize import minimize_scalar

    y = np.asarray(y, dtype=np.float64)
    if y.size < 20 or y.min() == y.max():
        return 1.0
    z = logit(p)
    lo, hi = float(np.log(bounds[0])), float(np.log(bounds[1]))

    def obj(a: float) -> float:
        return nll(y, sigmoid(z / np.exp(a)))

    res = minimize_scalar(obj, bounds=(lo, hi), method="bounded")
    return float(np.exp(res.x)) if res.success else 1.0


def apply_temperature(p: np.ndarray, T: float) -> np.ndarray:
    if T is None or not np.isfinite(T) or abs(float(T) - 1.0) < 1e-12:
        return clip(p)
    return clip(sigmoid(logit(p) / float(T)))


def isotonic_recal(y_fit: np.ndarray, p_fit: np.ndarray,
                   p_eval: np.ndarray) -> np.ndarray:
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1.0 - EPS)
    iso.fit(clip(p_fit), np.asarray(y_fit, dtype=np.float64))
    return clip(iso.predict(clip(p_eval)))


def block_ids(panel, rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        return np.zeros(0, dtype=np.int64)
    u = np.asarray(panel.user)[rows].astype(np.int64)
    k = np.asarray(panel.kc)[rows].astype(np.int64)
    _, inv = np.unique(np.stack([u, k], axis=1), axis=0, return_inverse=True)
    return inv.astype(np.int64)


def cluster_mean_ci(
    values: np.ndarray, blocks: np.ndarray, n_boot: int = 2000, seed: int = 0,
    level: float = 0.95, max_cells: int = 2_000_000,
) -> dict:
    values = np.asarray(values, dtype=np.float64)
    blocks = np.asarray(blocks, dtype=np.int64)
    if values.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    nb = int(blocks.max()) + 1
    sums = np.bincount(blocks, weights=values, minlength=nb)
    cnts = np.bincount(blocks, minlength=nb).astype(np.float64)
    rng = np.random.default_rng(seed)
    n_boot = int(n_boot)
    per = max(1, int(max_cells // max(nb, 1)))
    vals = np.empty(n_boot)
    done = 0
    while done < n_boot:
        m = min(per, n_boot - done)
        pick = rng.integers(0, nb, size=(m, nb))
        vals[done:done + m] = sums[pick].sum(axis=1) / np.maximum(cnts[pick].sum(axis=1), 1.0)
        done += m
    a = (1.0 - level) / 2.0
    return {
        "mean": float(values.mean()),
        "lo": float(np.quantile(vals, a)),
        "hi": float(np.quantile(vals, 1.0 - a)),
        "n": int(values.size),
        "n_blocks": int(nb),
    }


def paired_delta_ci(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, blocks: np.ndarray,
    metric: str = "nll", n_boot: int = 2000, seed: int = 0,
) -> dict:
    fn = row_nll if metric == "nll" else row_brier
    out = cluster_mean_ci(fn(y, p_a) - fn(y, p_b), blocks, n_boot=n_boot, seed=seed)
    out["metric"] = metric
    return out


def _block_groups(blocks: np.ndarray) -> list[np.ndarray]:
    nb = int(blocks.max()) + 1
    order = np.argsort(blocks, kind="stable")
    starts = np.searchsorted(blocks[order], np.arange(nb))
    ends = np.r_[starts[1:], order.size]
    return [order[s:e] for s, e in zip(starts, ends)]


def ece_delta_ci(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, blocks: np.ndarray,
    bins: int = 10, n_boot: int = 500, seed: int = 0,
) -> dict:
    y = np.asarray(y, dtype=np.float64)
    pa, pb = clip(p_a), clip(p_b)
    blocks = np.asarray(blocks, dtype=np.int64)
    if y.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    groups = _block_groups(blocks)
    nb = len(groups)
    rng = np.random.default_rng(seed)
    vals = np.empty(int(n_boot))
    for i in range(int(n_boot)):
        idx = np.concatenate([groups[j] for j in rng.integers(0, nb, nb)])
        vals[i] = ece(y[idx], pa[idx], bins=bins) - ece(y[idx], pb[idx], bins=bins)
    a = (1.0 - 0.95) / 2.0
    return {
        "mean": float(ece(y, pa, bins=bins) - ece(y, pb, bins=bins)),
        "lo": float(np.quantile(vals, a)),
        "hi": float(np.quantile(vals, 1.0 - a)),
        "metric": "ece",
    }


def metrics(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    out = {
        "n": int(y.size),
        "nll": nll(y, p),
        "brier": brier(y, p),
        "ece": ece(y, p, bins=bins),
        "auc": auc(y, p),
        "mean_p": float(np.mean(clip(p))) if y.size else float("nan"),
        "mean_y": float(y.mean()) if y.size else float("nan"),
    }
    s, b = slope_intercept(y, p)
    out["cal_slope"] = s
    out["cal_intercept"] = b
    return out


def bucket_table(
    y: np.ndarray, preds: dict[str, np.ndarray], bucket: np.ndarray,
    bins: int = 10, buckets: tuple[int, ...] = (0, 1, 2, 3),
) -> list[dict]:
    rows = []
    for b in buckets:
        m = bucket == b
        if m.sum() == 0:
            continue
        for name, p in preds.items():
            mm = m & np.isfinite(p)
            if mm.sum() == 0:
                continue
            rows.append({"bucket": int(b), "model": name, **metrics(y[mm], p[mm], bins=bins)})
    return rows


def paired_table(
    y: np.ndarray, preds: dict[str, np.ndarray], base: str, bucket: np.ndarray,
    panel, rows: np.ndarray, n_boot: int = 2000, seed: int = 0,
    buckets: tuple[int, ...] = (0, 1, 2, 3),
) -> list[dict]:
    out = []
    pb = preds[base]
    for b in buckets:
        m = (bucket == b) & np.isfinite(pb)
        if m.sum() < 200:
            continue
        for name, p in preds.items():
            if name == base:
                continue
            mm = m & np.isfinite(p)
            if mm.sum() < 200:
                continue
            bb = block_ids(panel, rows[mm])
            d_nll = paired_delta_ci(y[mm], pb[mm], p[mm], bb, "nll", n_boot, seed)
            d_ece = ece_delta_ci(y[mm], pb[mm], p[mm], bb, n_boot=max(200, n_boot // 4), seed=seed)
            out.append({
                "bucket": int(b), "model": name, "base": base,
                "d_nll": d_nll["mean"], "d_nll_lo": d_nll["lo"], "d_nll_hi": d_nll["hi"],
                "d_ece": d_ece["mean"], "d_ece_lo": d_ece["lo"], "d_ece_hi": d_ece["hi"],
                "n": int(mm.sum()), "n_blocks": int(len(np.unique(bb))),
            })
    return out
