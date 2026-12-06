# Gain-curve identifiability: profile-likelihood intervals, n90 support/extrapolation, concavity, half-split stability.

from __future__ import annotations

import numpy as np

from ... import common as C

LOG = C.get_logger("model.PGKT.ident")


def _kc_rows(bundle, k: int, state: dict) -> dict:
    from . import calib, curves

    panel = bundle.panel
    m = bundle.train & (np.asarray(panel.kc) == int(k))
    sub = panel.subset(m)
    n = np.asarray(sub.n_prior, dtype=np.float64)
    alpha, beta = curves.shapes_of(state)
    return {
        "n": n,
        "s": curves.s_of_n(n, np.full(n.size, alpha[int(k)]),
                           np.full(n.size, beta[int(k)])),
        "y": np.asarray(sub.y, dtype=np.float64),
        "u": calib.logit(np.asarray(sub.u_ability, dtype=np.float64)),
        "i": calib.logit(np.asarray(sub.i_diff, dtype=np.float64)),
        "w": np.ones(n.size, dtype=np.float64),
        "use": n > 0,
    }


def _rf_of(state: dict, k: int) -> float:
    rf = state.get("r_fixed")
    if rf is None:
        return 0.0
    rf = np.asarray(rf, dtype=np.float64).reshape(-1)
    return float(rf[int(k)]) if rf.size > int(k) else 0.0


def support_q(bundle, k: int, q: float, state: dict) -> float:
    d = _kc_rows(bundle, k, state)
    n = d["n"][d["use"]]
    return float(np.quantile(n, q)) if n.size else float("nan")


def profile_kc(state: dict, bundle, k: int, cfg: dict, seed: int = 0,
               beta_bounds: tuple[float, float] | None = None) -> dict:
    from . import curves

    ic = cfg["ident"]
    d = _kc_rows(bundle, k, state)
    n_support = support_q(bundle, k, float(ic["support_q"]), state)
    base = {"kc": int(k), "n_support": n_support}
    use = d["use"]
    n_used = int(use.sum())
    if n_used < int(ic["min_rows"]):
        return {**base, "n_rows": n_used, "status": "too_few_rows",
                "identifiable": False, "g_inf": None, "g_inf_lo": None, "g_inf_hi": None,
                "alpha": None, "alpha_lo": None, "alpha_hi": None, "beta": None,
                "n90": None, "n90_lower": n_support, "n90_raw": None,
                "n90_extrap": True, "at_edge": False}

    _, beta_all = curves.shapes_of(state)
    ginf_all = curves.gain_upper(state)
    beta = float(beta_all[k])
    b_lo, b_hi = (beta, beta) if beta_bounds is None else beta_bounds
    off = (float(np.ravel(state["wa"])[0]) * d["u"]
           + float(np.ravel(state["wb"])[0]) * d["i"]
           + _rf_of(state, k))
    a_lo, a_hi = curves.alpha_bounds(cfg)
    grid = np.geomspace(a_lo, a_hi, int(ic["alpha_grid"]))
    n_use = d["n"][use]

    def _run(bv: float) -> dict:
        def x_of_alpha(a: float) -> np.ndarray:
            return curves.s_of_n(n_use, np.full(n_use.size, float(a)),
                                 np.full(n_use.size, bv))

        return curves.profile_gain_kc(
            d["y"][use], d["w"][use], off[use], grid, x_of_alpha,
            g0=float(ginf_all[k]), free_g=bool(state.get("free_g", False)),
            level=float(ic["level"]),
        )

    res = _run(beta)
    runs = [res]
    for bv in (float(b_lo), float(b_hi)):
        if np.isfinite(bv) and abs(bv - beta) > 1e-4:
            runs.append(_run(bv))
    g_lo_env = min(float(r["g_lo"]) for r in runs)
    g_hi_env = max(float(r["g_hi"]) for r in runs)
    log_lo_env = min(float(r["log_alpha_lo"]) for r in runs)
    log_hi_env = max(float(r["log_alpha_hi"]) for r in runs)
    at_edge_any = any(bool(r["alpha_at_edge"]) for r in runs)
    flat_any = any(bool(r["alpha_flat"]) for r in runs)
    n90_hat = float(curves.n90(state, np.array([k]))[0])
    in_support = bool(np.isfinite(n90_hat) and np.isfinite(n_support) and n90_hat <= n_support)
    flat = flat_any
    at_edge = bool(at_edge_any) or flat
    g_hat = float(res["g"])
    g_lo, g_hi = g_lo_env, g_hi_env
    g_w = g_hi - g_lo
    g_rel = g_w / max(abs(g_hat), 1e-9)
    g_top, g_floor = curves.G_BOUNDS[1], curves.G_BOUNDS[0]
    g_at_bound = bool(g_hi >= g_top * 0.99 or g_lo <= g_floor * 1.01
                      or g_hat <= g_floor * 1.01 or g_hat >= g_top * 0.99)
    g_unreliable = bool(g_w <= 0.0 or g_rel > float(ic["g_width_rel_max"]))
    if at_edge or g_at_bound:
        status = "boundary"
    elif g_unreliable:
        status = "g_unreliable"
    elif in_support:
        status = "identifiable"
    else:
        status = "extrap"
    if status == "identifiable":
        n90_out, n90_lower = n90_hat, None
    elif status == "extrap":
        n90_out, n90_lower = None, n_support
    else:
        n90_out, n90_lower = (None if flat else n90_hat), None
    return {
        **base, "n_rows": n_used,
        "status": status,
        "identifiable": bool(status == "identifiable"),
        "g_inf": g_hat,
        "g_inf_lo": float(g_lo), "g_inf_hi": float(g_hi),
        "g_width_rel": float(g_rel),
        "g_at_bound": g_at_bound,
        "alpha": float(res["alpha"]),
        "alpha_lo": float(np.exp(log_lo_env)),
        "alpha_hi": float(np.exp(log_hi_env)),
        "beta": beta,
        "beta_lo": float(b_lo), "beta_hi": float(b_hi),
        "n90": n90_out,
        "n90_lower": n90_lower,
        "n90_raw": n90_hat,
        "n90_extrap": bool(status == "extrap"),
        "at_edge": at_edge,
        "alpha_at_edge": at_edge,
        "alpha_flat": flat,
        "bce": float(res["bce"]),
    }


def _group_beta_bounds(state: dict, bundle, cfg: dict) -> dict[int, tuple[float, float]]:
    from . import curves

    ic = cfg["ident"]
    _, beta_all = curves.shapes_of(state)
    beta_of = np.asarray(state["beta_of"], dtype=np.int64)
    ginf = curves.gain_upper(state)
    wa, wb = float(np.ravel(state["wa"])[0]), float(np.ravel(state["wb"])[0])
    a_lo, a_hi = curves.alpha_bounds(cfg)
    grid = np.geomspace(a_lo, a_hi, 9)
    level = float(ic["level"])
    out: dict[int, tuple[float, float]] = {}
    for gid in np.unique(beta_of):
        kcs = np.flatnonzero(beta_of == gid)
        b_hat = float(beta_all[kcs[0]])
        data = []
        for k in kcs:
            d = _kc_rows(bundle, int(k), state)
            use = d["use"]
            if int(use.sum()) < int(ic["min_rows"]):
                continue
            data.append((int(k), d["y"][use], d["w"][use],
                         (wa * d["u"] + wb * d["i"] + _rf_of(state, int(k)))[use],
                         d["n"][use]))
        if not data:
            out[int(gid)] = (b_hat, b_hat)
            continue

        def dev(bv: float) -> float:
            tot = 0.0
            for k, yv, wv, offv, nv in data:
                def x_of(a: float, nv=nv, bv=bv) -> np.ndarray:
                    return curves.s_of_n(nv, np.full(nv.size, float(a)),
                                         np.full(nv.size, float(bv)))

                r = curves.profile_gain_kc(yv, wv, offv, grid, x_of,
                                           g0=float(ginf[k]),
                                           free_g=bool(state.get("free_g", False)),
                                           level=level, refine=False)
                tot += float(r["bce"])
            return tot

        cands = np.unique(np.clip(b_hat + np.array([0.0, -0.04, 0.04, -0.10, 0.10]),
                                  *curves.BETA_BOUNDS))
        devs = np.array([dev(float(b)) for b in cands])
        j = int(np.argmin(devs))
        chi2 = {0.80: 1.6424, 0.90: 2.7055, 0.95: 3.8415}.get(level, 1.6424)
        thr = float(devs[j]) + chi2 / 2.0
        lo, _ = curves._lr_cross(cands, devs, j, thr, -1)
        hi, _ = curves._lr_cross(cands, devs, j, thr, +1)
        out[int(gid)] = (float(min(lo, b_hat)), float(max(hi, b_hat)))
    LOG.info("β 组区间：%s", {k: (round(v[0], 3), round(v[1], 3)) for k, v in out.items()})
    return out


def profile_all(state: dict, bundle, cfg: dict, seed: int | None = None) -> dict:
    seed = int(cfg["data"]["seed"] if seed is None else seed)
    beta_of = np.asarray(state["beta_of"], dtype=np.int64)
    gbounds = _group_beta_bounds(state, bundle, cfg)
    out = {}
    for k in range(len(bundle.names)):
        out[int(k)] = profile_kc(state, bundle, k, cfg, seed=seed,
                                 beta_bounds=gbounds.get(int(beta_of[k])))
    LOG.info("辨识：可识别 %d / %d，外推 %d，边界 %d，g 不可靠 %d",
             sum(1 for v in out.values() if v.get("status") == "identifiable"), len(out),
             sum(1 for v in out.values() if v.get("status") == "extrap"),
             sum(1 for v in out.values() if v.get("status") == "boundary"),
             sum(1 for v in out.values() if v.get("status") == "g_unreliable"))
    return out


def monotonic_flags(state: dict, k: int, n_support: float) -> dict:
    from . import curves

    alpha, beta = curves.shapes_of(state)
    a, b = float(alpha[k]), float(beta[k])
    hi = n_support if np.isfinite(n_support) and n_support > 1 else 30.0
    n_max = int(min(max(np.ceil(hi), 2), 500))
    nn = np.arange(1, n_max + 1, dtype=np.float64)
    y = curves.s_of_n(nn, np.full(nn.size, a), np.full(nn.size, b))
    G = np.diff(np.r_[0.0, y])
    dG = np.diff(G)
    tol = 1e-12
    return {
        "g_increasing": bool(np.all(G > -tol)),
        "g_concave": bool(np.all(dG <= tol)),
        "marginal_decreasing": bool(np.all(dG <= tol)),
        "bounded_by_g_inf": bool(np.all(y >= -tol) and np.all(y < 1.0 + tol)),
    }


def monotonic_share(state: dict, bundle, cfg: dict) -> dict:
    q = float(cfg["ident"]["support_q"])
    flags = []
    for k in range(len(bundle.names)):
        sup = support_q(bundle, k, q, state)
        flags.append(monotonic_flags(state, k, sup))
    keys = ["g_increasing", "g_concave", "marginal_decreasing", "bounded_by_g_inf"]
    return {
        "n_kc": len(flags),
        "share_each": {key: float(np.mean([f[key] for f in flags])) for key in keys},
        "share_all_four": float(np.mean([all(f[key] for key in keys) for f in flags])),
    }


def half_split(state_factory, bundle, cfg: dict, seed: int | None = None) -> dict:
    from dataclasses import replace

    from . import curves

    seed = int(cfg["data"]["seed"] if seed is None else seed)
    rng = np.random.default_rng(seed)
    users = np.unique(bundle.panel.user[bundle.train])
    rng.shuffle(users)
    half = users.size // 2
    if half < 20:
        return {"n": int(users.size), "skipped": True}
    masks = [bundle.train & np.isin(bundle.panel.user, part)
             for part in (users[:half], users[half:])]
    states = [state_factory(m) for m in masks]

    fns = (("g_inf", curves.gain_upper),
           ("alpha", lambda s: curves.shapes_of(s)[0]))

    out = {"n": int(users.size), "n_kc": int(len(bundle.names)),
           "n_train_rows": [int(m.sum()) for m in masks]}
    for name, fn in fns:
        out[f"rho_{name}"] = _spearman(fn(states[0]), fn(states[1]))

    sub_bundles = [replace(bundle, role=np.where(m, 0, 2)) for m in masks]
    profs = [profile_all(s, sb, cfg) for s, sb in zip(states, sub_bundles)]
    keep = sorted(k for k in profs[0]
                  if profs[0][k].get("status") == "identifiable"
                  and profs[1].get(k, {}).get("status") == "identifiable")
    out["n_identifiable_both"] = int(len(keep))
    if len(keep) >= 5:
        idx = np.asarray(keep, dtype=np.int64)
        for name, fn in fns:
            out[f"rho_{name}_identifiable"] = _spearman(
                fn(states[0])[idx], fn(states[1])[idx])
        out["identifiable_kcs"] = [int(k) for k in keep]
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 5:
        return float("nan")
    ra, rb = _rank(a), _rank(b)
    if np.std(ra) < 1e-12 or np.std(rb) < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    r = np.empty(x.size, dtype=np.float64)
    r[order] = np.arange(x.size, dtype=np.float64)
    return r
