# P0 diagnostics: gain-channel validity (P0c) and negative time-side readings.

from __future__ import annotations

import numpy as np


def p0c(state: dict, bundle, cfg: dict, parts: dict | None = None,
        a3_parts: dict | None = None, delta: float | None = None) -> dict:
    from . import calib, curves, horizon, pipeline

    rows = pipeline.eval_rows(bundle, cfg)
    panel = bundle.panel
    y = np.asarray(panel.y, dtype=np.float64)[rows]
    nb = horizon.bucket_of_n(np.asarray(panel.n_prior)[rows])

    if parts is None:
        parts = curves.predict_parts(state, bundle)
    n3 = nb == 2
    mag = np.column_stack([
        np.abs(parts["a"][rows]), np.abs(parts["b"][rows]),
        np.abs(parts["g"][rows]), np.abs(parts["r"][rows]),
    ])
    share = mag / np.maximum(mag.sum(axis=1, keepdims=True), 1e-9)
    t1 = float(np.mean(share[n3, 2])) if n3.any() else float("nan")

    npos = _positive_log_n_share(bundle, cfg)
    ginf_t2 = curves.gain_upper(state)
    g_floor = curves.G_BOUNDS[0] * 1.01
    gpos = float(np.mean(ginf_t2 > g_floor))

    a1 = parts["p"][rows]
    a3_s1 = pipeline.calibrate_parts(curves.predict_parts(state, bundle), bundle, cfg)
    dnll_s1 = float(calib.nll(y[n3], a3_s1["p"][rows][n3])
                    - calib.nll(y[n3], a1[n3])) if n3.any() else float("nan")
    if a3_parts is None:
        dnll = dnll_s1
        t3_mode = "s1_only_fallback"
    else:
        dnll = float(calib.nll(y[n3], a3_parts["p"][rows][n3])
                     - calib.nll(y[n3], a1[n3])) if n3.any() else float("nan")
        t3_mode = "s2_joint"

    alpha, _ = curves.shapes_of(state)
    ginf = curves.gain_upper(state)
    lo, hi = curves.alpha_bounds(cfg)
    t4 = float(np.mean((alpha <= lo * 1.01) | (alpha >= hi * 0.99)
                       | (ginf <= curves.G_BOUNDS[0] * 1.01)
                       | (ginf >= curves.G_BOUNDS[1] * 0.99)))

    t1_low = bool(np.isfinite(t1) and t1 < 0.05)
    if delta is None:
        t3_delta = float(cfg["eval"]["delta_bounds"][0])
        t3_delta_source = "clip_lower"
    else:
        t3_delta = float(delta)
        t3_delta_source = "pre_registered"
    t3_bad = bool(np.isfinite(dnll) and dnll < -t3_delta)
    t4_bad = bool(np.isfinite(t4) and t4 > 0.30)

    if not t1_low and not t3_bad and not t4_bad:
        outcome = "healthy"
    elif t1_low and npos >= 0.20:
        outcome = "fit_collapse"
    elif t1_low:
        outcome = "true_no_effect"
    else:
        outcome = "mixed"
    return {
        "T1_gain_share_n3": t1,
        "T2_share_g_above_floor": gpos,
        "T2_share_log_n_positive": npos,
        "T3_dnll_A3_minus_A1_n3": dnll,
        "T3_mode": t3_mode,
        "T3_s1_only_dnll_A3_minus_A1_n3": dnll_s1,
        "T3_delta": t3_delta,
        "T3_delta_source": t3_delta_source,
        "T4_at_bound_share": t4,
        "outcome": outcome,
        "note": ("fit_collapse：T1 低且真实 log n 方向为正，按实现问题处理；"
                 "true_no_effect：T1 低且真实方向也接近 0，该平台不进入 C1"),
    }


def _positive_log_n_share(bundle, cfg: dict) -> float:
    from sklearn.linear_model import LogisticRegression

    from . import calib

    panel = bundle.panel
    y = np.asarray(panel.y, dtype=np.float64)
    kc = np.asarray(panel.kc)
    n = np.asarray(panel.n_prior, dtype=np.float64)
    X = np.column_stack([
        np.log1p(n),
        calib.logit(np.asarray(panel.u_ability, dtype=np.float64)),
        calib.logit(np.asarray(panel.i_diff, dtype=np.float64)),
    ])
    min_rows = max(50, int(cfg["ident"]["min_rows"]) // 10)
    pos, total = 0, 0
    for k in np.unique(kc):
        tr = bundle.train & (kc == k) & (n > 0)
        if int(tr.sum()) < min_rows or y[tr].min() == y[tr].max():
            continue
        lr = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=500)
        lr.fit(X[tr], y[tr])
        pos += int(lr.coef_[0, 0] > 0)
        total += 1
    return float(pos / max(total, 1))


def negative_evidence(bundle, cfg: dict) -> dict:
    from . import baselines

    bkt = baselines.bkt_f(bundle, cfg)
    hlr = baselines.hlr(bundle, cfg)
    h = np.asarray(hlr["half_life"], dtype=np.float64)
    h = h[np.isfinite(h)]
    return {
        "bkt_tau_grid_top_days": bkt["tau_grid_top_days"],
        "bkt_share_tau_at_top": bkt["share_tau_at_top"],
        "bkt_n_kc_fitted": bkt["n_kc_fitted"],
        "hlr_half_life_median_days": float(np.median(h)) if h.size else float("nan"),
        "hlr_half_life_p90_days": float(np.quantile(h, 0.9)) if h.size else float("nan"),
        "hlr_share_half_life_ge_365d": float(np.mean(h >= 365.0)) if h.size else float("nan"),
    }
