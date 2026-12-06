# Audit outputs: GCE, gain-sign consistency, per-KC gain curves, coverage band, waterfall.

from __future__ import annotations

import math

import numpy as np

from ... import common as C

LOG = C.get_logger("model.PGKT.audit")


def _cell_gain(bundle, rows: np.ndarray, contrib: np.ndarray,
               offsets: tuple[np.ndarray, np.ndarray], min_cell: int) -> dict:
    from . import calib, horizon

    panel = bundle.panel
    y = np.asarray(panel.y, dtype=np.float64)
    n = np.asarray(panel.n_prior, dtype=np.float64)
    kc = np.asarray(panel.kc, dtype=np.int64)
    nb = horizon.bucket_of_n(n)
    a, b = offsets
    rows_arr = np.asarray(rows)
    if rows_arr.dtype == bool:
        mask = rows_arr
    else:
        mask = np.zeros(len(panel), dtype=bool)
        mask[rows_arr.astype(np.int64)] = True
    rows = np.flatnonzero(mask & (nb >= 0))
    if rows.size == 0:
        return {}

    key = kc[rows] * 4 + nb[rows]
    uniq, inv = np.unique(key, return_inverse=True)
    cnt = np.bincount(inv, minlength=uniq.size).astype(np.float64)
    sy = np.bincount(inv, weights=y[rows], minlength=uniq.size)
    sa = np.bincount(inv, weights=np.asarray(a)[rows], minlength=uniq.size)
    sb = np.bincount(inv, weights=np.asarray(b)[rows], minlength=uniq.size)
    sc = np.bincount(inv, weights=np.asarray(contrib, dtype=np.float64)[rows],
                     minlength=uniq.size)
    sn = np.bincount(inv, weights=n[rows], minlength=uniq.size)

    per_kc: dict[int, dict] = {}
    for j, cell in enumerate(uniq):
        if cnt[j] < min_cell:
            continue
        k, bi = int(cell) // 4, int(cell) % 4
        rate = (sy[j] + 0.5) / (cnt[j] + 1.0)
        lam_emp = float(calib.logit(np.array([rate]))[0]) - sa[j] / cnt[j] - sb[j] / cnt[j]
        per_kc.setdefault(k, {})[bi] = {
            "n": int(cnt[j]),
            "n_median": float(sn[j] / cnt[j]),
            "lam_emp": lam_emp,
            "lam_pred": float(sc[j] / cnt[j]),
            "base": float(sa[j] / cnt[j] + sb[j] / cnt[j]),
        }
    return per_kc


def _cell_pairs(a_cells: dict, b_cells: dict, min_cell: int,
                keep: dict[int, set[int]] | None = None) -> tuple[np.ndarray, np.ndarray]:
    d_a, d_b = [], []
    for k in sorted(set(a_cells) & set(b_cells)):
        ca, cb = a_cells[k], b_cells[k]
        common = sorted(set(ca) & set(cb))
        if keep is not None:
            js = [j for j in common if j in keep.get(k, ())]
        else:
            js = [j for j in common if ca[j]["n"] >= min_cell and cb[j]["n"] >= min_cell]
        for i in range(1, len(js)):
            d_a.append(ca[js[i]]["lam_emp"] - ca[js[i - 1]]["lam_emp"])
            d_b.append(cb[js[i]]["lam_emp"] - cb[js[i - 1]]["lam_emp"])
    return np.asarray(d_a, dtype=np.float64), np.asarray(d_b, dtype=np.float64)


def gce_noise_baseline(
    bundle, cfg: dict, contrib: np.ndarray, rows: np.ndarray,
    offsets: tuple[np.ndarray, np.ndarray] | None = None,
    keep_cells: dict[int, set[int]] | None = None, seed: int | None = None,
) -> dict:
    panel = bundle.panel
    a = np.zeros(len(panel)) if offsets is None else np.asarray(offsets[0], dtype=np.float64)
    b = np.zeros(len(panel)) if offsets is None else np.asarray(offsets[1], dtype=np.float64)
    min_cell = int(cfg["eval"]["min_cell_rows"])
    n_rep = max(1, int(cfg["eval"].get("gce_noise_reps", 4)))
    seed = int(cfg["data"]["seed"] if seed is None else seed)

    rows = np.asarray(rows)
    if rows.dtype == bool:
        rows = np.flatnonzero(rows)
    rows = rows.astype(np.int64)
    users = np.unique(np.asarray(panel.user)[rows])
    if users.size < 4 or rows.size < 2 * min_cell:
        return {"skipped": True, "reason": "too_few_users_or_rows"}

    u_all = np.asarray(panel.user)
    rng = np.random.default_rng(seed)
    abs_vals, sign_vals, pair_counts = [], [], []
    for _ in range(n_rep):
        perm = rng.permutation(users)
        half = perm.size // 2
        m1 = rows[np.isin(u_all[rows], perm[:half])]
        m2 = rows[np.isin(u_all[rows], perm[half:])]
        c1 = _cell_gain(bundle, m1, np.asarray(contrib, dtype=np.float64), (a, b), 1)
        c2 = _cell_gain(bundle, m2, np.asarray(contrib, dtype=np.float64), (a, b), 1)
        d1, d2 = _cell_pairs(c1, c2, 1, keep=keep_cells)
        if d1.size == 0:
            continue
        abs_vals.append(float(np.mean(np.abs(d1 - d2))))
        sign_vals.append(float(np.mean(np.sign(d1) == np.sign(d2))))
        pair_counts.append(int(d1.size))

    if not abs_vals:
        return {"skipped": True, "reason": "no_common_cells"}
    half_abs = float(np.mean(abs_vals))
    return {
        "skipped": False,
        "n_rep": int(len(abs_vals)),
        "n_pairs": int(np.mean(pair_counts)),
        "noise_abs": half_abs,
        "noise_abs_full": half_abs / math.sqrt(2.0),
        "noise_sign_consistency": float(np.mean(sign_vals)),
        "naming": ("noise_abs = 半样本实证差分之差的均值；noise_abs_full = 折算到全样本尺度"
                   "（÷√2）；格集合与主 GCE 相同（按全样本 min_cell_rows 判定）"),
    }


def _gce_from_cells(cells: dict[int, dict], min_cell: int) -> dict | None:
    js = [b for b in sorted(cells) if cells[b]["n"] >= min_cell]
    if len(js) < 2:
        return None
    d_emp, d_pred = [], []
    for j in range(1, len(js)):
        p0, p1 = cells[js[j - 1]], cells[js[j]]
        d_emp.append(p1["lam_emp"] - p0["lam_emp"])
        d_pred.append(p1["lam_pred"] - p0["lam_pred"])
    d_emp = np.asarray(d_emp, dtype=np.float64)
    d_pred = np.asarray(d_pred, dtype=np.float64)
    sign_ok = np.sign(d_emp) == np.sign(d_pred)
    if d_emp.size >= 2:
        dec_sign = np.sign(np.diff(d_emp)) == np.sign(np.diff(d_pred))
        dec_ok = float(np.mean(dec_sign))
    else:
        dec_ok = float("nan")
    return {
        "gce": float(np.mean(np.abs(d_emp - d_pred))),
        "sign_consistency": float(np.mean(sign_ok)),
        "decreasing_consistency": dec_ok,
        "n_cells": int(len(js)),
        "d_emp": d_emp.tolist(),
        "d_pred": d_pred.tolist(),
    }


def gce_by_kc(state: dict, bundle, cfg: dict, rows: np.ndarray | None = None) -> dict:
    from . import curves, pipeline

    if rows is None:
        rows = pipeline.eval_rows(bundle, cfg)
    parts = curves.predict_parts(state, bundle)
    return gce_generic(parts["g"], bundle, cfg, rows=rows,
                       offsets=(parts["a"], parts["b"]))


def budget_properties(state: dict, bundle, cfg: dict, kc_ok: np.ndarray | None = None,
                      budget: int = 5, n_probe: int = 3, max_kc: int = 8,
                      seed: int | None = None) -> dict:
    from . import curves, pipeline

    seed = int(cfg["data"]["seed"] if seed is None else seed)
    rng = np.random.default_rng(seed)
    rows = pipeline.eval_rows(bundle, cfg)
    panel = bundle.panel
    kc_all = np.asarray(panel.kc, dtype=np.int64)
    user_all = np.asarray(panel.user, dtype=np.int64)
    if kc_ok is None:
        kc_ok = np.unique(kc_all[rows])

    n_all = np.asarray(panel.n_prior, dtype=np.float64)
    kc_span = int(kc_all.max()) + 1
    key = user_all * kc_span + kc_all
    starts, lens = curves._runs(key)
    last = starts + lens - 1
    uid_of = key[last] // kc_span
    kid_of = key[last] % kc_span
    n_of = n_all[last]
    pairs: dict[int, dict[int, float]] = {}
    for j in range(last.size):
        pairs.setdefault(int(uid_of[j]), {})[int(kid_of[j])] = float(n_of[j])
    kc_ok_set = set(np.asarray(kc_ok).tolist())

    ties, tot, worse = 0, 0, 0
    idle = 0
    ginf_all = curves.gain_upper(state)
    alpha_all, beta_all = curves.shapes_of(state)
    shrunk = 0
    for _u, cur in pairs.items():
        ks = [k for k in cur if k in kc_ok_set]
        if len(ks) < 2:
            continue
        idx = np.asarray(ks, dtype=np.int64)
        n_next = np.asarray([cur[k] + 1.0 for k in ks], dtype=np.float64)
        a_k, b_k, g_k = alpha_all[idx], beta_all[idx], ginf_all[idx]
        m = g_k * (curves.s_of_n(n_next, a_k, b_k)
                   - curves.s_of_n(n_next - 1.0, a_k, b_k))
        if float(np.max(np.abs(m))) < 1e-9:
            idle += 1
            continue
        tot += 1
        keep = np.abs(m) >= 0.1 * float(np.max(np.abs(m)))
        if int(keep.sum()) < 2:
            idle += 1
            tot -= 1
            continue
        idx, m = idx[keep], m[keep]
        same = ((ginf_all[idx][:, None] == ginf_all[idx][None, :])
                & (alpha_all[idx][:, None] == alpha_all[idx][None, :])
                & (beta_all[idx][:, None] == beta_all[idx][None, :]))
        np.fill_diagonal(same, False)
        gap = np.abs(m[:, None] - m[None, :])
        np.fill_diagonal(gap, np.inf)
        thr = 1e-9 * max(float(np.max(np.abs(m))), 1e-12)
        if np.any(gap <= thr):
            if np.any(same & (gap <= thr)):
                shrunk += 1
            else:
                ties += 1

    nmax = max(int(n_probe), 30)
    nn = np.arange(1, nmax + 1, dtype=np.float64)
    strict = 0
    for k in np.asarray(kc_ok, dtype=np.int64):
        d = curves.marginal_gain(state, np.full(nn.size, int(k)), nn + 1.0)
        if np.all(np.diff(d) <= 1e-12):
            strict += 1
        else:
            worse += 1

    kc_pool = np.asarray(kc_ok, dtype=np.int64)[:max_kc]
    exact = {"n_probe": 0, "match": 0}
    if kc_pool.size >= 2:
        for _ in range(20):
            n0 = rng.integers(0, 4, kc_pool.size).astype(np.float64)
            B = int(rng.integers(1, min(6, 2 * kc_pool.size) + 1))
            g = _greedy_from(state, kc_pool, n0, B)
            e = _brute_from(state, kc_pool, n0, B)
            exact["n_probe"] += 1
            if abs(g - e) <= 1e-9:
                exact["match"] += 1

    kc_pool_all = np.asarray(kc_ok, dtype=np.int64)
    rank_rho = float("nan")
    if kc_pool_all.size >= 5 and rows.size > 0:
        kk = kc_all[rows]
        delta_row = curves.marginal_gain(state, kk,
                                         np.asarray(panel.n_prior)[rows] + 1.0)
        w0 = np.ones(rows.size, dtype=np.float64)
        base = _kc_weighted_mean(kk, delta_row, w0, kc_pool_all)
        base_rank = _ranks(base)
        users = np.unique(user_all)
        lut_size = int(users.max()) + 1
        reps = []
        for _ in range(min(50, max(10, users.size // 20))):
            pick = rng.choice(users, users.size, replace=True)
            cnt = np.bincount(np.searchsorted(users, pick),
                              minlength=users.size).astype(np.float64)
            lut = np.zeros(lut_size)
            lut[users] = cnt
            ww = lut[user_all[rows]]
            if ww.sum() <= 0:
                continue
            reps.append(_ranks(_kc_weighted_mean(kk, delta_row, ww, kc_pool_all)))
        if reps:
            rho = [x for x in (_spearman(base_rank, r) for r in reps) if np.isfinite(x)]
            if rho:
                rank_rho = float(np.mean(rho))

    return {
        "tie_share": float(ties / max(tot, 1)),
        "shrunk_tie_share": float(shrunk / max(tot, 1)),
        "n_users_checked": int(tot),
        "idle_share": float(idle / max(tot + idle, 1)),
        "strict_decreasing": float(strict / max(strict + worse, 1)),
        "n_kc_checked": int(strict + worse),
        "greedy_exact_match": float(exact["match"] / max(exact["n_probe"], 1)),
        "n_exact_probes": int(exact["n_probe"]),
        "budget_rank_rho": rank_rho,
        "budget": int(budget),
        "note": ("纯参数检查：tie_share≈0 且 strict_decreasing=1 且 "
                 "greedy_exact_match=1 时，3.3.3 的凹性最优性成立"),
    }


def _kc_weighted_mean(kk: np.ndarray, vals: np.ndarray, w: np.ndarray,
                      kc_pool: np.ndarray) -> np.ndarray:
    n_kc = int(kc_pool.max()) + 1
    num = np.bincount(kk, weights=w * vals, minlength=n_kc)[kc_pool]
    den = np.bincount(kk, weights=w, minlength=n_kc)[kc_pool]
    glob = float(np.sum(w * vals) / max(np.sum(w), 1e-9))
    return np.where(den > 0, num / np.maximum(den, 1e-9), glob)


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(np.asarray(x, dtype=np.float64), kind="stable")
    r = np.empty(order.size, dtype=np.float64)
    r[order] = np.arange(order.size, dtype=np.float64)
    return r


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _greedy_from(state: dict, kc: np.ndarray, n0: np.ndarray, budget: int) -> float:
    from . import curves

    n = n0.astype(np.float64).copy()
    tot = 0.0
    for _ in range(int(budget)):
        m = curves.marginal_gain(state, kc, n + 1.0)
        j = int(np.argmax(m))
        tot += float(m[j])
        n[j] += 1.0
    return tot


def _brute_from(state: dict, kc: np.ndarray, n0: np.ndarray, budget: int) -> float:
    from . import curves

    k = int(kc.size)
    cum = np.zeros((k, int(budget) + 1), dtype=np.float64)
    for i in range(k):
        base = float(curves.gain_curve(state, np.array([kc[i]]),
                                       np.array([n0[i]]))[0])
        for m in range(1, int(budget) + 1):
            g = float(curves.gain_curve(state, np.array([kc[i]]),
                                        np.array([n0[i] + m]))[0])
            cum[i, m] = g - base

    best = -np.inf

    def rec(i: int, left: int, acc: float) -> None:
        nonlocal best
        if i == k - 1:
            best = max(best, acc + float(cum[i, left]))
            return
        for add in range(left + 1):
            rec(i + 1, left - add, acc + float(cum[i, add]))

    rec(0, int(budget), 0.0)
    return float(best)


def gce_generic(contrib: np.ndarray, bundle, cfg: dict, rows: np.ndarray | None = None,
                offsets: tuple[np.ndarray, np.ndarray] | None = None,
                with_noise: bool = True) -> dict:
    from . import pipeline

    if rows is None:
        rows = pipeline.eval_rows(bundle, cfg)
    panel = bundle.panel
    a = np.zeros(len(panel)) if offsets is None else offsets[0]
    b = np.zeros(len(panel)) if offsets is None else offsets[1]
    min_cell = int(cfg["eval"]["min_cell_rows"])
    cells = _cell_gain(bundle, rows, np.asarray(contrib, dtype=np.float64), (a, b), min_cell)
    per_kc = {}
    for k, c in cells.items():
        rec = _gce_from_cells(c, min_cell)
        if rec is None:
            continue
        total = 4
        rec["cell_coverage"] = float(len(c) / total)
        rec["n_rows"] = int(sum(v["n"] for v in c.values()))
        per_kc[int(k)] = rec
    vals = [v["gce"] for v in per_kc.values()]
    signs = [v["sign_consistency"] for v in per_kc.values()]
    decs = [v["decreasing_consistency"] for v in per_kc.values()]
    out = {
        "per_kc": per_kc,
        "median_gce": float(np.median(vals)) if vals else float("nan"),
        "mean_gce": float(np.mean(vals)) if vals else float("nan"),
        "sign_consistency": float(np.mean(signs)) if signs else float("nan"),
        "decreasing_consistency": float(np.mean([x for x in decs if np.isfinite(x)]))
        if any(np.isfinite(decs)) else float("nan"),
        "n_kc": len(per_kc),
        "mean_cell_coverage": float(np.mean([v["cell_coverage"] for v in per_kc.values()]))
        if per_kc else float("nan"),
    }
    if with_noise and per_kc:
        keep_cells = {int(k): {int(b) for b, v in cells[k].items() if v["n"] >= min_cell}
                      for k in per_kc}
        noise = gce_noise_baseline(
            bundle, cfg, contrib, rows, offsets=offsets, keep_cells=keep_cells,
        )
        out["noise"] = noise
        if not noise.get("skipped"):
            floor = float(noise["noise_abs_full"])
            out["gce_noise"] = floor
            out["gce_excess"] = out["median_gce"] - floor
            out["gce_noise_ratio"] = (out["median_gce"] / floor) if floor > 0 else float("nan")
            out["verdict"] = _gce_verdict(out["gce_noise_ratio"])
            out["criterion"] = ("相对噪声基线的增量：gce_excess<=0 视为已达噪声下限，"
                                "ratio<=2 视为同量级，>2 视为超出噪声")
    return out


def gain_increment_deviation(bundle, cfg: dict, contrib: np.ndarray, rows: np.ndarray,
                             offsets: tuple[np.ndarray, np.ndarray] | None = None,
                             keep_cells: dict[int, set[int]] | None = None,
                             with_noise: bool = True, seed: int | None = None) -> dict:
    from . import calib

    panel = bundle.panel
    a = np.zeros(len(panel)) if offsets is None else np.asarray(offsets[0], dtype=np.float64)
    b = np.zeros(len(panel)) if offsets is None else np.asarray(offsets[1], dtype=np.float64)
    min_cell = int(cfg["eval"]["min_cell_rows"])
    rows = np.asarray(rows, dtype=np.int64)
    cells = _cell_gain(bundle, rows, np.asarray(contrib, dtype=np.float64), (a, b), min_cell)

    pairs, keep = [], {}
    for k in sorted(cells):
        c = cells[k]
        if keep_cells is not None:
            js = [j for j in sorted(c) if j in keep_cells.get(int(k), ())]
        else:
            js = [j for j in sorted(c) if c[j]["n"] >= min_cell]
        keep[int(k)] = set(js)
        for i in range(1, len(js)):
            p0, p1 = c[js[i - 1]], c[js[i]]
            d_emp = p1["lam_emp"] - p0["lam_emp"]
            d_pred = p1["lam_pred"] - p0["lam_pred"]
            base = 0.5 * (p0["base"] + p1["base"])
            dev = d_pred - d_emp
            pairs.append({
                "kc": int(k),
                "from_bucket": int(js[i - 1]),
                "to_bucket": int(js[i]),
                "n_from": int(p0["n"]), "n_to": int(p1["n"]),
                "d_emp_logit": float(d_emp), "d_pred_logit": float(d_pred),
                "dev_logit": float(dev),
                "dev_pp": float((calib.sigmoid(np.array([base + d_pred]))[0]
                                 - calib.sigmoid(np.array([base + d_emp]))[0]) * 100.0),
            })

    out = {
        "unit": "相邻 n 箱的 (kc, 箱对)",
        "min_cell_rows": min_cell,
        "n_pairs": len(pairs),
        "n_kc": len(keep),
        "pairs": pairs,
    }
    if not pairs:
        out["skipped"] = True
        return out
    dev = np.asarray([p["dev_logit"] for p in pairs], dtype=np.float64)
    de = np.asarray([p["d_emp_logit"] for p in pairs], dtype=np.float64)
    dp = np.asarray([p["d_pred_logit"] for p in pairs], dtype=np.float64)
    out.update({
        "mean_dev_logit": float(np.mean(dev)),
        "mean_abs_dev_logit": float(np.mean(np.abs(dev))),
        "mean_abs_dev_pp": float(np.mean([abs(p["dev_pp"]) for p in pairs])),
        "sign_consistency": float(np.mean(np.sign(dp) == np.sign(de))),
    })
    if with_noise:
        noise = gce_noise_baseline(bundle, cfg, contrib, rows, offsets=(a, b),
                                   keep_cells=keep, seed=seed)
        out["noise"] = noise
        if not noise.get("skipped"):
            floor = float(noise["noise_abs_full"])
            out["noise_abs_full"] = floor
            out["noise_ratio"] = (out["mean_abs_dev_logit"] / floor) if floor > 0 else float("nan")
            out["vs_noise"] = bool(np.isfinite(out["noise_ratio"]) and out["noise_ratio"] <= 1.0)
    return out


def _gce_verdict(ratio: float) -> str:
    if not np.isfinite(ratio):
        return "unknown"
    if ratio <= 1.0:
        return "at_noise_floor"
    if ratio <= 2.0:
        return "within_2x_noise"
    return "above_noise"


def gain_table(state: dict, cfg: dict, profile: dict | None = None) -> dict:
    from . import curves

    n_grid = np.array([0.0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 50], dtype=np.float64)
    ginf = curves.gain_upper(state)
    alpha, beta = curves.shapes_of(state)
    n90_all = curves.n90(state, np.arange(ginf.size))
    g1 = curves.gain_curve(state, np.arange(ginf.size), np.ones(ginf.size))
    per_kc = {}
    for k in range(ginf.size):
        rec = profile.get(int(k), {}) if profile else {}
        n90_val = rec.get("n90") if profile else float(n90_all[k])
        per_kc[int(k)] = {
            "g_inf": float(ginf[k]),
            "g_inf_lo": rec.get("g_inf_lo"),
            "g_inf_hi": rec.get("g_inf_hi"),
            "alpha": float(alpha[k]),
            "alpha_lo": rec.get("alpha_lo"),
            "alpha_hi": rec.get("alpha_hi"),
            "beta": float(beta[k]),
            "G1": float(g1[k]),
            "n90": None if n90_val is None else (float(n90_val) if np.isfinite(n90_val) else None),
            "n90_lower": rec.get("n90_lower"),
            "n90_extrap": bool(rec.get("n90_extrap", True)),
            "at_edge": bool(rec.get("at_edge", False)),
            "status": rec.get("status", "unfitted"),
            "n_grid": n_grid.tolist(),
            "g_curve": curves.gain_curve(state, np.full(n_grid.size, k), n_grid).tolist(),
        }
    return {"n_grid": n_grid.tolist(), "kc": per_kc}


def coverage_band(state: dict, bundle, cfg: dict, n_draw: int = 200,
                  seed: int | None = None) -> dict:
    from . import calib, curves

    seed = int(cfg["data"]["seed"] if seed is None else seed)
    rng = np.random.default_rng(seed)
    panel = bundle.panel
    y = np.asarray(panel.y, dtype=np.float64)
    kc_all = np.asarray(panel.kc)
    user_all = np.asarray(panel.user)
    mu_g = state.get("mu_g_tilde")
    sd_g = state.get("sd_g_tilde")
    mu_a = state.get("mu_log_alpha")
    sd_a = state.get("sd_log_alpha")
    if mu_g is None or mu_a is None:
        return {"skipped": True}

    course = np.asarray(state["course_of"], dtype=np.int64)
    _, beta_kc = curves.shapes_of(state)
    free_g = bool(state.get("free_g", False))
    inside, widths, units, n_rows = [], [], 0, 0
    by_kc = []
    cell_inside, cell_rows = [], 0
    min_cell_cell = 5
    a_all, b_all = curves.offset_terms(state, panel)
    n_all = np.asarray(panel.n_prior, dtype=np.float64)
    for k in range(len(bundle.names)):
        m = bundle.test & (kc_all == k) & (n_all > 0)
        if m.sum() < 30:
            continue
        units += 1
        z = mu_g[course[k]] + sd_g[course[k]] * rng.standard_normal(n_draw)
        g_draw = z if free_g else curves.softplus_np(z)
        log_a = mu_a[course[k]] + sd_a[course[k]] * rng.standard_normal(n_draw)
        n_med = float(np.median(n_all[m]))
        s_draw = curves.s_of_n(n_med, np.exp(log_a),
                               np.full(n_draw, float(beta_kc[k])))
        base = float(np.mean(a_all[m] + b_all[m]))
        band = np.quantile(calib.sigmoid(base + g_draw * s_draw), [0.1, 0.9])
        emp = float(y[m].mean())
        inside.append(bool(band[0] <= emp <= band[1]))
        widths.append(float(band[1] - band[0]))
        n_rows += int(m.sum())
        by_kc.append({
            "kc": int(k), "n_rows": int(m.sum()),
            "n_users": int(np.unique(user_all[m]).size),
            "n_median": n_med, "empirical": emp,
            "band_lo": float(band[0]), "band_hi": float(band[1]),
            "inside": bool(band[0] <= emp <= band[1]),
        })
        mk = np.flatnonzero(m)
        _, inv = np.unique(user_all[mk], return_inverse=True)
        cnt = np.bincount(inv).astype(np.float64)
        sy = np.bincount(inv, weights=y[mk])
        sab = np.bincount(inv, weights=(a_all + b_all)[mk])
        ok = cnt >= min_cell_cell
        if ok.any():
            c_int = cnt.astype(np.int64)
            order = np.lexsort((n_all[mk], inv))
            n_sorted = n_all[mk][order]
            n_cell = n_sorted[np.r_[0, np.cumsum(c_int)[:-1]] + (c_int - 1) // 2]
            base_c = sab[ok] / cnt[ok]
            n_rep = (n_draw, int(ok.sum()))
            s_cell = curves.s_of_n(
                np.broadcast_to(n_cell[None, ok], n_rep),
                np.broadcast_to(np.exp(log_a)[:, None], n_rep),
                np.full(n_rep, float(beta_kc[k])),
            )
            samples = calib.sigmoid(base_c[None, :] + g_draw[:, None] * s_cell)
            lo, hi = np.quantile(samples, [0.1, 0.9], axis=0)
            emp_c = sy[ok] / cnt[ok]
            cell_inside.append((emp_c >= lo) & (emp_c <= hi))
            cell_rows += int(cnt[ok].sum())
    if not inside:
        return {"skipped": True}
    out = {
        "coverage": float(np.mean(inside)), "mean_width": float(np.mean(widths)),
        "n_units": int(units), "n_rows": int(n_rows),
        "unit": "知识点", "level": 0.8, "by_kc": by_kc,
    }
    if cell_inside:
        c = np.concatenate(cell_inside)
        out["cells"] = {
            "unit": "(user, kc) 格", "coverage": float(np.mean(c)),
            "n_units": int(c.size), "n_rows": int(cell_rows),
            "min_cell_rows": int(min_cell_cell), "level": 0.8,
        }
    return out


def waterfall(state: dict, bundle, rows: np.ndarray, parts: dict | None = None) -> list[dict]:
    from . import curves

    parts = curves.predict_parts(state, bundle) if parts is None else parts
    out = []
    for r in np.asarray(rows, dtype=np.int64)[:50]:
        out.append({
            "row": int(r),
            "user": int(bundle.panel.user[r]),
            "kc": int(bundle.panel.kc[r]),
            "n_prior": int(bundle.panel.n_prior[r]),
            "y": int(bundle.panel.y[r]),
            "a_u": float(parts["a"][r]),
            "b_i": float(parts["b"][r]),
            "gain": float(parts["g"][r]),
            "residual": float(parts["r"][r]),
            "logit": float(parts["logit"][r]),
            "p": float(parts["p"][r]),
        })
    return out
