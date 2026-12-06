# Temporal-attribution probes: incremental R2, partial correlation, drop-one dNLL, decomposition stability.

from __future__ import annotations

import numpy as np

from ... import common as C

LOG = C.get_logger("model.PGKT.probe")


def _standardize(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return (X - mu) / sd


def _ridge_r2(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> float:
    if X.size == 0 or y.size < 10:
        return float("nan")
    Xs = _standardize(X)
    yc = y - y.mean()
    try:
        w = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ yc)
    except np.linalg.LinAlgError:
        return float("nan")
    ss_res = float(np.sum((yc - Xs @ w) ** 2))
    return 1.0 - ss_res / max(float(np.sum(yc ** 2)), 1e-12)


def _group_bounds(panel) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(panel.user)
    k = np.asarray(panel.kc)
    new = np.r_[True, (u[1:] != u[:-1]) | (k[1:] != k[:-1])]
    starts = np.flatnonzero(new).astype(np.int64)
    lens = np.diff(np.r_[starts, u.size]).astype(np.int64)
    return starts, lens


def _prior_sf(panel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(panel.y, dtype=np.float64)
    n = y.size
    starts, lens = _group_bounds(panel)
    if n == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z
    cum = np.cumsum(y) - y
    s = cum - np.repeat(cum[starts], lens)
    pn = np.arange(n, dtype=np.float64) - np.repeat(starts, lens)
    return s, pn - s, pn


def _event_prev(panel) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(panel.user, dtype=np.int64)
    e = np.asarray(panel.event_pos, dtype=np.int64)
    y = np.asarray(panel.y, dtype=np.float64)
    n = u.size
    if n == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, np.zeros(0, dtype=bool)
    order = np.lexsort((e, u))
    us, es, ys = u[order], e[order], y[order]
    first = np.r_[True, (us[1:] != us[:-1]) | (es[1:] != es[:-1])]
    gid = np.cumsum(first) - 1
    ev_start = np.flatnonzero(first)
    ev_u = us[ev_start]
    ev_y = ys[ev_start]
    prev_ev = np.r_[0.0, ev_y[:-1]]
    has_ev = np.r_[False, ev_u[1:] == ev_u[:-1]]
    prev = np.empty(n, dtype=np.float64)
    has = np.empty(n, dtype=bool)
    prev[order] = prev_ev[gid]
    has[order] = has_ev[gid]
    return prev, has


def _item_prior(panel) -> np.ndarray:
    u = np.asarray(panel.user, dtype=np.int64)
    it = np.asarray(panel.item, dtype=np.int64)
    e = np.asarray(panel.event_pos, dtype=np.int64)
    n = u.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.lexsort((e, it, u))
    us, its, es = u[order], it[order], e[order]
    new_ui = np.r_[True, (us[1:] != us[:-1]) | (its[1:] != its[:-1])]
    new_ev = np.r_[True, new_ui[1:] | (es[1:] != es[:-1])]
    cum = np.cumsum(new_ev)
    gstart = np.flatnonzero(new_ui)
    glen = np.diff(np.r_[gstart, n])
    base = np.repeat(cum[gstart], glen)
    cnt = (cum - base).astype(np.float64)
    out = np.empty(n, dtype=np.float64)
    out[order] = cnt
    return out


def _seq_extra(panel) -> dict:
    s, f, _ = _prior_sf(panel)
    prev, has = _event_prev(panel)
    pn = _item_prior(panel)
    return {
        "prev": prev,
        "has_prev": has.astype(np.float64),
        "log_s": np.log1p(s),
        "log_f": np.log1p(f),
        "log_item_n": np.log1p(pn),
    }


def _features(bundle, mask: np.ndarray, with_n: bool, with_delta: bool,
              extra: dict | None = None) -> np.ndarray:
    from . import calib

    panel = bundle.panel
    cols = [
        calib.logit(np.asarray(panel.u_ability, dtype=np.float64))[mask],
        calib.logit(np.asarray(panel.i_diff, dtype=np.float64))[mask],
        np.log1p(np.asarray(panel.t_days, dtype=np.float64)[mask]),
    ]
    kc = np.asarray(panel.kc)[mask]
    kc_onehot = np.zeros((kc.size, int(len(bundle.names))))
    kc_onehot[np.arange(kc.size), kc] = 1.0
    cols.append(kc_onehot)
    if extra is None:
        extra = _seq_extra(panel)
    for key in ("prev", "has_prev", "log_s", "log_f", "log_item_n"):
        cols.append(np.asarray(extra[key], dtype=np.float64)[mask])
    if with_n:
        cols.append(np.log1p(np.asarray(panel.n_prior, dtype=np.float64)[mask]))
    if with_delta:
        d = np.asarray(bundle.delta, dtype=np.float64)[mask]
        cols.append(np.log1p(np.nan_to_num(d, nan=0.0)))
    return np.column_stack(cols)


def _sample_idx(bundle, r: np.ndarray, row_mask, max_rows: int, seed: int) -> np.ndarray:
    mask = bundle.test if row_mask is None else (bundle.test & np.asarray(row_mask, bool))
    mask = mask & np.isfinite(r)
    idx = np.flatnonzero(mask)
    if idx.size > int(max_rows):
        idx = np.sort(np.random.default_rng(seed).choice(idx, int(max_rows), replace=False))
    return idx


def incremental_r2(
    r: np.ndarray, bundle, cfg: dict, target: str = "delta",
    row_mask: np.ndarray | None = None, seed: int | None = None,
    extra: dict | None = None,
) -> dict:
    pc = cfg["probe"]
    seed = int(pc["seed"] if seed is None else seed)
    idx = _sample_idx(bundle, r, row_mask, int(pc["max_rows"]), seed)
    mask = np.zeros(len(bundle.panel), dtype=bool)
    mask[idx] = True
    y = r[mask]
    if extra is None:
        extra = _seq_extra(bundle.panel)
    if target == "delta":
        X0 = _features(bundle, mask, with_n=True, with_delta=False, extra=extra)
        X1 = _features(bundle, mask, with_n=True, with_delta=True, extra=extra)
        add = "log_delta"
    else:
        X0 = _features(bundle, mask, with_n=False, with_delta=False, extra=extra)
        X1 = _features(bundle, mask, with_n=True, with_delta=False, extra=extra)
        add = "log_n"
    r2_0 = _ridge_r2(X0, y, float(pc["ridge_alpha"]))
    r2_1 = _ridge_r2(X1, y, float(pc["ridge_alpha"]))
    return {"target": add, "r2_base": r2_0, "r2_full": r2_1, "delta_r2": r2_1 - r2_0,
            "n_cols": int(X0.shape[1]), "n_rows": int(mask.sum())}


def _kc_within(v: np.ndarray, kc: np.ndarray, n_kc: int) -> np.ndarray:
    cnt = np.bincount(kc, minlength=n_kc).astype(np.float64)
    s = np.bincount(kc, weights=np.asarray(v, dtype=np.float64), minlength=n_kc)
    mu = s / np.maximum(cnt, 1.0)
    return np.asarray(v, dtype=np.float64) - mu[kc]


def partial_corr(r: np.ndarray, bundle, target: str = "delta",
                 row_mask: np.ndarray | None = None, extra: dict | None = None) -> dict:
    from . import calib

    panel = bundle.panel
    mask = bundle.test if row_mask is None else (bundle.test & np.asarray(row_mask, bool))
    mask = mask & np.isfinite(r)
    idx = np.flatnonzero(mask)
    n_kc = int(len(bundle.names))
    kc = np.asarray(panel.kc)[idx].astype(np.int64)
    i = calib.logit(np.asarray(panel.i_diff, dtype=np.float64)[idx])
    if extra is None:
        extra = _seq_extra(panel)
    if target == "delta":
        var = np.log1p(np.nan_to_num(np.asarray(bundle.delta)[idx]))
    else:
        var = np.log1p(np.asarray(panel.n_prior)[idx].astype(np.float64))

    ctrl = np.column_stack([
        _kc_within(i, kc, n_kc),
        _kc_within(np.asarray(extra["prev"], dtype=np.float64)[idx], kc, n_kc),
        _kc_within(np.asarray(extra["has_prev"], dtype=np.float64)[idx], kc, n_kc),
    ])
    var_w = _kc_within(var, kc, n_kc)
    r_w = _kc_within(r[idx], kc, n_kc)

    blk = calib.block_ids(panel, idx)
    n_blocks = int(blk.max()) + 1 if blk.size else 0
    return {"target": target, **_partial(var_w, r_w, ctrl, n_blocks=n_blocks),
            "kc_control": "one_hot_within", "n_kc": n_kc,
            "n_rows": int(idx.size), "n_blocks": n_blocks}


def _partial(x: np.ndarray, y: np.ndarray, ctrl: np.ndarray,
             n_blocks: int | None = None) -> dict:
    def resid(v: np.ndarray) -> np.ndarray:
        Z = np.column_stack([np.ones(v.size), ctrl])
        beta, *_ = np.linalg.lstsq(Z, v, rcond=None)
        return v - Z @ beta

    rx, ry = resid(x), resid(y)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return {"rho": float("nan"), "p": float("nan"), "df": 0}
    rho = float(np.corrcoef(rx, ry)[0, 1])
    n_obs = int(n_blocks if n_blocks is not None else x.size)
    df = max(n_obs - 1 - int(ctrl.shape[1]) - 1, 1)
    if abs(rho) >= 1.0:
        return {"rho": rho, "p": 0.0, "df": df}
    from scipy import stats

    t = rho * np.sqrt(df / max(1e-12, 1 - rho ** 2))
    return {"rho": rho, "p": float(2 * (1 - stats.t.cdf(abs(t), df=df))), "df": df}


def drop_one(parts: dict, y: np.ndarray, bucket: np.ndarray,
             temperature: float | None = None) -> list[dict]:
    from . import calib

    T = float(temperature if temperature is not None
              else float(np.ravel(parts.get("T", 1.0))[0]))
    z_full = np.asarray(parts["logit"], dtype=np.float64) / T
    z_no_r = (parts["a"] + parts["b"] + parts["term"]) / T
    z_no_core = (parts["a"] + parts["b"] + parts["r"]) / T
    out = []
    for b in (0, 1, 2, 3):
        m = (bucket == b) & np.isfinite(z_full)
        if m.sum() < 200:
            continue
        base = calib.nll(y[m], calib.sigmoid(z_full[m]))
        out.append({
            "bucket": int(b), "n": int(m.sum()),
            "nll_full": base,
            "dnll_no_residual": calib.nll(y[m], calib.sigmoid(z_no_r[m])) - base,
            "dnll_no_core": calib.nll(y[m], calib.sigmoid(z_no_core[m])) - base,
        })
    return out


def shapley_selfcheck(parts: dict) -> dict:
    err = np.abs(parts["a"] + parts["b"] + parts["term"] + parts["r"] - parts["logit"])
    return {"max_abs_err": float(np.nanmax(err)), "p99_abs_err": float(np.nanquantile(err, 0.99))}


def _shares(parts: dict, rows: np.ndarray) -> np.ndarray:
    terms = np.column_stack([
        parts["a"][rows], parts["b"][rows], parts["g"][rows], parts["r"][rows],
    ])
    mag = np.abs(terms)
    return (mag / np.maximum(mag.sum(axis=1, keepdims=True), 1e-9)).mean(axis=0)


def decomposition_stability(parts: dict, bundle, cfg: dict, seed: int | None = None) -> dict:
    from . import calib

    pc = cfg["probe"]
    seed = int(pc["seed"] if seed is None else seed)
    rows = np.flatnonzero(bundle.test & np.isfinite(parts["logit"]))
    if rows.size > int(pc["max_rows"]):
        rows = np.sort(np.random.default_rng(seed).choice(rows, int(pc["max_rows"]), replace=False))
    blocks = calib.block_ids(bundle.panel, rows)
    nb = int(blocks.max()) + 1
    order = np.argsort(blocks, kind="stable")
    starts = np.searchsorted(blocks[order], np.arange(nb))
    ends = np.r_[starts[1:], order.size]
    groups = [rows[order[s:e]] for s, e in zip(starts, ends)]
    base_rank = np.argsort(-_shares(parts, rows))

    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(int(pc["n_boot"])):
        sel = np.concatenate([groups[p] for p in rng.integers(0, nb, nb)])
        if sel.size < 1000:
            continue
        vals.append(np.argsort(-_shares(parts, sel)))
    if not vals:
        return {"skipped": True}
    return {
        "share": {k: float(v) for k, v in zip(["a", "b", "g", "r"], _shares(parts, rows))},
        "rank_consistency": float(np.mean([np.array_equal(v, base_rank) for v in vals])),
        "n_boot": int(len(vals)),
    }
