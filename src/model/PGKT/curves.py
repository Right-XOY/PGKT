# Structural core: per-KC concave gain curve g_k(n) = g_inf * (1 - exp(-alpha * n^beta)).

from __future__ import annotations

import math

import numpy as np

from ... import common as C

LOG = C.get_logger("model.PGKT.curves")

INT_STATE_KEYS = ("alpha_of", "beta_of", "course_of")
STATE_KEYS = ("g_tilde", "alpha_raw", "beta_raw",
              "alpha_of", "beta_of", "course_of")

BETA_BOUNDS = (0.2, 0.95)

G_BOUNDS = (1e-3, 10.0)

S_EPS = 1e-9


def softplus_np(x) -> np.ndarray:
    return np.logaddexp(0.0, np.asarray(x, dtype=np.float64))


def inv_softplus_np(g) -> np.ndarray:
    g = np.maximum(np.asarray(g, dtype=np.float64), 1e-12)
    return g + np.log(-np.expm1(-g))


def alpha_bounds(cfg: dict) -> list[float]:
    return [float(x) for x in cfg["curves"]["alpha_bounds"]]


def n_group_of(group_of: np.ndarray) -> int:
    return int(np.max(group_of)) + 1 if np.size(group_of) else 1


def _config_tag(cfg: dict) -> str:
    return str(cfg["curves"]["config"]).upper()


def _shape_groups(n_kc: int, course_of: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    tag = _config_tag(cfg)
    course = np.asarray(course_of, dtype=np.int32).copy()
    if tag == "A":
        idx = np.arange(int(n_kc), dtype=np.int32)
        return idx.copy(), idx.copy()
    if tag == "B":
        return np.arange(int(n_kc), dtype=np.int32), course
    return np.zeros(int(n_kc), dtype=np.int32), np.zeros(int(n_kc), dtype=np.int32)


def init_state(n_kc: int, course_of: np.ndarray, cfg: dict, seed: int = 0) -> dict:
    c = cfg["curves"]
    rng = np.random.default_rng(seed)
    course_of = np.asarray(course_of, dtype=np.int32).copy()
    if _config_tag(cfg) == "C":
        course_of[:] = 0
    alpha_of, beta_of = _shape_groups(n_kc, course_of, cfg)
    free_g = bool(c.get("free_g", False))
    g0 = np.full(n_kc, float(c["g_inf0"]), dtype=np.float64)
    gt = g0 if free_g else inv_softplus_np(g0)
    return {
        "g_tilde": gt + 0.01 * rng.standard_normal(n_kc),
        "alpha_raw": np.full(n_group_of(alpha_of), math.log(float(c["alpha0"])), dtype=np.float64),
        "beta_raw": np.full(n_group_of(beta_of),
                            math.log(float(c["beta0"]) / (1.0 - float(c["beta0"]))),
                            dtype=np.float64),
        "alpha_of": alpha_of,
        "beta_of": beta_of,
        "course_of": course_of,
        "wa": np.array(1.0),
        "wb": np.array(1.0),
        "config": str(c["config"]),
        "free_g": bool(c.get("free_g", False)),
    }


def shapes_of(state: dict) -> tuple[np.ndarray, np.ndarray]:
    alpha = np.exp(np.asarray(state["alpha_raw"], dtype=np.float64))[
        np.asarray(state["alpha_of"], dtype=np.int64)
    ]
    beta = _sigmoid_np(np.asarray(state["beta_raw"], dtype=np.float64))[
        np.asarray(state["beta_of"], dtype=np.int64)
    ]
    return alpha, np.clip(beta, *BETA_BOUNDS)


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


_np_sigmoid = _sigmoid_np


def gain_upper(state: dict) -> np.ndarray:
    raw = np.asarray(state["g_tilde"], dtype=np.float64)
    return raw if bool(state.get("free_g", False)) else softplus_np(raw)


def s_of_n(n: np.ndarray, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    n = np.maximum(np.asarray(n, dtype=np.float64), 0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        s = 1.0 - np.exp(-np.asarray(alpha, dtype=np.float64)
                         * np.power(n, np.asarray(beta, dtype=np.float64)))
    return np.clip(np.nan_to_num(s, nan=0.0), 0.0, 1.0 - S_EPS)


def _runs(key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = int(key.size)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    new = np.r_[True, key[1:] != key[:-1]]
    starts = np.flatnonzero(new).astype(np.int64)
    return starts, np.diff(np.r_[starts, n]).astype(np.int64)


def gain_curve(state: dict, kc_idx: np.ndarray, n: np.ndarray) -> np.ndarray:
    alpha, beta = shapes_of(state)
    kc_idx = np.asarray(kc_idx, dtype=np.int64)
    nn = np.maximum(np.asarray(n, dtype=np.float64), 0.0)
    return gain_upper(state)[kc_idx] * s_of_n(nn, alpha[kc_idx], beta[kc_idx])


def marginal_gain(state: dict, kc_idx: np.ndarray, n: np.ndarray) -> np.ndarray:
    n = np.asarray(n, dtype=np.float64)
    return gain_curve(state, kc_idx, n) - gain_curve(state, kc_idx, n - 1.0)


def forward_gain(state: dict, kc_idx: np.ndarray, n: np.ndarray) -> np.ndarray:
    return marginal_gain(state, kc_idx, np.asarray(n, dtype=np.float64) + 1.0)


def first_gain(state: dict, kc_idx: np.ndarray) -> np.ndarray:
    kc_idx = np.asarray(kc_idx, dtype=np.int64)
    return forward_gain(state, kc_idx, np.zeros(kc_idx.size))


def n90(state: dict, kc_idx: np.ndarray) -> np.ndarray:
    alpha, beta = shapes_of(state)
    kc_idx = np.asarray(kc_idx, dtype=np.int64)
    a, b = alpha[kc_idx], beta[kc_idx]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.power(np.log(10.0) / np.maximum(a, 1e-12), 1.0 / np.maximum(b, 1e-6))
    return np.where(np.isfinite(out) & (a > 0), out, np.nan)


def core_terms(state: dict, kc: np.ndarray, n: np.ndarray,
               valid: np.ndarray | None = None) -> dict:
    kc = np.asarray(kc, dtype=np.int64)
    n = np.asarray(n, dtype=np.float64)
    g = gain_curve(state, kc, n)
    ok = n > 0
    if valid is not None:
        ok = ok & np.asarray(valid, dtype=bool)
    return {"g": np.where(ok, g, 0.0), "term": np.where(ok, g, 0.0), "n": n}


def offset_terms(state: dict, panel) -> tuple[np.ndarray, np.ndarray]:
    from . import calib

    u = calib.logit(np.asarray(panel.u_ability, dtype=np.float64))
    i = calib.logit(np.asarray(panel.i_diff, dtype=np.float64))
    return float(np.ravel(state["wa"])[0]) * u, float(np.ravel(state["wb"])[0]) * i


def predict_parts(state: dict, bundle, with_residual: np.ndarray | None = None) -> dict:
    from . import calib

    panel = bundle.panel
    a, b = offset_terms(state, panel)
    n = np.asarray(panel.n_prior, dtype=np.float64)
    t = core_terms(state, panel.kc, n)
    r = np.zeros(len(panel)) if with_residual is None else np.asarray(with_residual, float)
    z = a + b + t["term"] + r
    return {"a": a, "b": b, "g": t["g"], "term": t["term"], "r": r,
            "n": n, "logit": z, "p": calib.sigmoid(z)}


def core_module(state: dict, cfg: dict, requires_grad: bool = True):

    import torch
    from torch import nn

    class StructuralCore(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.g_tilde = nn.Parameter(torch.tensor(state["g_tilde"], dtype=torch.float32))
            self.alpha_raw = nn.Parameter(torch.tensor(state["alpha_raw"], dtype=torch.float32))
            self.beta_raw = nn.Parameter(torch.tensor(state["beta_raw"], dtype=torch.float32))
            self.register_buffer("alpha_of", torch.tensor(state["alpha_of"], dtype=torch.long))
            self.register_buffer("beta_of", torch.tensor(state["beta_of"], dtype=torch.long))
            self.beta_lo_hi = BETA_BOUNDS
            self.free_g = bool(state.get("free_g", False))
            for p in self.parameters():
                p.requires_grad_(requires_grad)

        def forward(self, kc, n, valid):
            alpha = torch.exp(self.alpha_raw)[self.alpha_of[kc]]
            beta = torch.sigmoid(self.beta_raw)[self.beta_of[kc]].clamp(*self.beta_lo_hi)
            ne = torch.clamp(n, min=0.0)
            S = 1.0 - torch.exp(-alpha * torch.pow(ne, beta))
            S = torch.clamp(S, 0.0, 1.0 - S_EPS)
            ginf = self.g_tilde[kc] if self.free_g else torch.nn.functional.softplus(
                self.g_tilde[kc])
            g = ginf * S
            keep = torch.where(valid & (n > 0), g, torch.zeros_like(g))
            return keep, keep

    return StructuralCore()


def state_from_core(core, state: dict, wa: float, wb: float) -> dict:
    out = dict(state)
    for k in ("g_tilde", "alpha_raw", "beta_raw"):
        out[k] = getattr(core, k).detach().cpu().numpy().astype(np.float64)
    out["wa"] = np.array(float(wa))
    out["wb"] = np.array(float(wb))
    out["free_g"] = bool(getattr(core, "free_g", False))
    return out


def _init_wab(panel, mask: np.ndarray) -> tuple[float, float]:
    from . import calib

    y = np.asarray(panel.y, dtype=np.float64)[mask]
    if y.size < 100 or y.min() == y.max():
        return 1.0, 1.0
    X = np.column_stack([
        calib.logit(np.asarray(panel.u_ability, dtype=np.float64)[mask]),
        calib.logit(np.asarray(panel.i_diff, dtype=np.float64)[mask]),
    ])
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=500)
    try:
        lr.fit(X, y)
        return float(lr.coef_[0, 0]), float(lr.coef_[0, 1])
    except Exception:
        return 1.0, 1.0


def _hier_moments(v: np.ndarray, se: np.ndarray, group_of: np.ndarray, n_g: int,
                  floor: float, use: np.ndarray | None = None) -> dict:
    gid = np.asarray(group_of, dtype=np.int64)
    ok = (np.ones(v.size, dtype=bool) if use is None
          else np.asarray(use, dtype=bool)) & np.isfinite(np.asarray(v, dtype=np.float64))
    glob = float(np.mean(v[ok])) if ok.any() else float(np.mean(v))
    mu = np.zeros(n_g)
    sd = np.zeros(n_g)
    post = np.array(v, dtype=np.float64, copy=True)
    for c in range(n_g):
        in_c = gid == c
        sel = in_c & ok
        if not sel.any():
            mu[c], sd[c] = glob, floor
            post[in_c] = mu[c]
            continue
        vv = v[sel]
        ss = np.maximum(se[sel], 1e-6)
        mu[c] = float(np.mean(vv))
        if vv.size < 2:
            sd[c] = floor
        else:
            noise = float(np.median(ss ** 2))
            var = float(np.var(vv, ddof=1))
            sd[c] = max(math.sqrt(max(var - noise, 0.0)), 0.5 * math.sqrt(var), floor)
        post[in_c] = mu[c]
        post[sel] = (vv / ss ** 2 + mu[c] / sd[c] ** 2) / (1.0 / ss ** 2 + 1.0 / sd[c] ** 2)
    return {"mu": mu, "sd": sd, "post": post}


def _w_bce_sum(z: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * (np.logaddexp(0.0, z) - y * z)))


def _w_newton_a(x: np.ndarray, off: np.ndarray, y: np.ndarray, w: np.ndarray,
                a0: float, free_g: bool = False, iters: int = 50) -> tuple[float, float, float]:
    lo, hi = (-60.0, 60.0) if free_g else G_BOUNDS
    a = float(np.clip(a0, lo, hi))
    cur = _w_bce_sum(off + a * x, y, w)
    for _ in range(int(iters)):
        p = _np_sigmoid(off + a * x)
        gr = float(np.sum(w * (p - y) * x))
        info = float(np.sum(w * p * (1.0 - p) * x * x))
        if not np.isfinite(info) or info <= 1e-12:
            break
        step = gr / info
        moved, cand, val = False, a, cur
        for _ in range(30):
            cand = float(np.clip(a - step, lo, hi))
            val = _w_bce_sum(off + cand * x, y, w)
            if val <= cur + 1e-12:
                moved = True
                break
            step *= 0.5
        if not moved:
            break
        delta = abs(cand - a)
        a, cur = cand, val
        if delta < 1e-10:
            break
    p = _np_sigmoid(off + a * x)
    info = float(np.sum(w * p * (1.0 - p) * x * x))
    return a, _w_bce_sum(off + a * x, y, w), info


def profile_gain_kc(
    y: np.ndarray, w: np.ndarray, off: np.ndarray, alpha_grid: np.ndarray,
    x_of_alpha, g0: float = 1.0, free_g: bool = False, level: float = 0.80,
    refine: bool = True,
) -> dict:
    y = np.asarray(y, dtype=np.float64)
    bce = np.empty(alpha_grid.size)
    g_est = np.empty(alpha_grid.size)
    info = np.empty(alpha_grid.size)
    g = float(g0 if free_g else max(g0, 1e-3))
    for j, a in enumerate(alpha_grid):
        x = np.asarray(x_of_alpha(float(a)), dtype=np.float64)
        g, bce[j], info[j] = _w_newton_a(x, off, y, w, g, free_g=free_g)
        g_est[j] = g
    j = int(np.argmin(bce))
    log_grid = np.log(alpha_grid)
    if not refine:
        alpha_hat, g_hat, bce_hat, info_hat = (
            float(alpha_grid[j]), float(g_est[j]), float(bce[j]), float(info[j]))
        xg, bg, gg, jr = log_grid, bce, g_est, j
        chi2 = {0.80: 1.6424, 0.90: 2.7055, 0.95: 3.8415}.get(float(level), 1.6424)
        thr = bce_hat + chi2 / 2.0
        log_lo, edge_lo = _lr_cross(xg, bg, jr, thr, -1)
        log_hi, edge_hi = _lr_cross(xg, bg, jr, thr, +1)
        g_cands = [g_hat, _lr_interp(xg, gg, log_lo), _lr_interp(xg, gg, log_hi)]
        g_lo_c, g_hi_c = float(min(g_cands)), float(max(g_cands))
        span = float(log_grid[-1] - log_grid[0])
        return {
            "g": g_hat, "g_lo": g_lo_c, "g_hi": g_hi_c,
            "g_width_rel": float((g_hi_c - g_lo_c) / max(abs(g_hat), 1e-9)),
            "alpha": alpha_hat, "bce": bce_hat,
            "se_g": float(1.0 / math.sqrt(max(info_hat, 1e-12))),
            "se_log_alpha": max(0.5 * float(log_hi - log_lo), 1e-3),
            "log_alpha_lo": float(log_lo), "log_alpha_hi": float(log_hi),
            "alpha_at_edge": bool(edge_lo or edge_hi),
            "alpha_flat": bool(span > 0 and (log_hi - log_lo) >= 0.9 * span),
            "alpha_grid": alpha_grid, "bce_curve": bce,
        }
    xg, bg, gg, ig, jr = _fine_around(log_grid, bce, g_est, info, j,
                                      x_of_alpha, off, y, w, free_g)
    alpha_hat, g_hat, bce_hat, info_hat = _refine_alpha(
        xg, bg, gg, ig, jr, x_of_alpha, off, y, w, free_g)
    xg, bg, gg, jr = _augment(xg, bg, gg, float(np.log(alpha_hat)), bce_hat, g_hat)
    chi2 = {0.80: 1.6424, 0.90: 2.7055, 0.95: 3.8415}.get(float(level), 1.6424)
    thr = float(bce_hat) + chi2 / 2.0
    log_lo, edge_lo = _lr_cross(xg, bg, jr, thr, -1)
    log_hi, edge_hi = _lr_cross(xg, bg, jr, thr, +1)
    span = float(log_grid[-1] - log_grid[0])
    flat = bool(span > 0 and (log_hi - log_lo) >= 0.9 * span)
    g_at_lo = _lr_interp(xg, gg, log_lo)
    g_at_hi = _lr_interp(xg, gg, log_hi)
    g_lo = float(min(g_hat, g_at_lo, g_at_hi))
    g_hi = float(max(g_hat, g_at_lo, g_at_hi))
    bce_span = float(bce.max() - bce.min())
    at_gb = bool(min(g_lo, g_hat) <= G_BOUNDS[0] * 1.01
                 or max(g_hi, g_hat) >= G_BOUNDS[1] * 0.99)
    if bce_span > 1e-9 * max(1.0, abs(float(bce[j]))):
        assert g_lo <= g_hat <= g_hi, (
            f"g 区间未包住点估计：g_hat={g_hat:.6g} [{g_lo:.6g}, {g_hi:.6g}]")
        tol = 1e-12 * max(1.0, abs(g_hat))
        assert at_gb or (g_hi - g_lo) > tol, (
            f"g 区间退化：g_hat={g_hat:.6g} [{g_lo:.6g}, {g_hi:.6g}] "
            f"log_alpha=[{log_lo:.3f}, {log_hi:.3f}] bce_span={bce_span:.3g}")
    return {
        "g": g_hat,
        "g_lo": float(g_lo),
        "g_hi": float(g_hi),
        "g_width_rel": float((g_hi - g_lo) / max(abs(g_hat), 1e-9)),
        "alpha": float(alpha_hat),
        "bce": float(bce_hat),
        "se_g": float(1.0 / math.sqrt(max(info_hat, 1e-12))),
        "se_log_alpha": max(0.5 * float(log_hi - log_lo), 1e-3),
        "log_alpha_lo": float(log_lo),
        "log_alpha_hi": float(log_hi),
        "alpha_at_edge": bool(edge_lo or edge_hi),
        "alpha_flat": flat,
        "alpha_grid": alpha_grid,
        "bce_curve": bce,
    }


def _fine_around(log_grid, bce, g_est, info, j, x_of_alpha, off, y, w,
                 free_g: bool, per_cell: int = 8):
    n = log_grid.size
    lo_i, hi_i = max(j - 1, 0), min(j + 1, n - 1)
    if hi_i - lo_i < 1:
        return log_grid, bce, g_est, info, j
    x_fine = np.linspace(float(log_grid[lo_i]), float(log_grid[hi_i]),
                         (hi_i - lo_i) * int(per_cell) + 1)
    gf = np.empty(x_fine.size)
    bf = np.empty(x_fine.size)
    inf = np.empty(x_fine.size)
    g0 = float(g_est[j])
    for i, xv in enumerate(x_fine):
        g0, bf[i], inf[i] = _w_newton_a(
            np.asarray(x_of_alpha(float(np.exp(xv))), dtype=np.float64),
            off, y, w, g0, free_g=free_g)
        gf[i] = g0
    xg = np.concatenate([log_grid[:lo_i], x_fine, log_grid[hi_i + 1:]])
    bg = np.concatenate([bce[:lo_i], bf, bce[hi_i + 1:]])
    gg = np.concatenate([g_est[:lo_i], gf, g_est[hi_i + 1:]])
    ig = np.concatenate([info[:lo_i], inf, info[hi_i + 1:]])
    return xg, bg, gg, ig, int(np.argmin(bg))


def _parabola_vertex(x0: float, y0: float, x1: float, y1: float,
                     x2: float, y2: float) -> float | None:
    if not (x1 > x0 and x2 > x1):
        return None
    a = ((y2 - y1) / (x2 - x1) - (y1 - y0) / (x1 - x0)) / (x2 - x0)
    if not np.isfinite(a) or a <= 0:
        return None
    b = (y1 - y0) / (x1 - x0) - a * (x0 + x1)
    return float(np.clip(-b / (2.0 * a), x0, x2))


def _refine_alpha(log_grid, bce, g_est, info, j, x_of_alpha, off, y, w,
                  free_g: bool) -> tuple[float, float, float, float]:
    alpha_hat = float(np.exp(log_grid[j]))
    g_hat = float(g_est[j])
    bce_hat = float(bce[j])
    info_hat = float(info[j])
    if not (1 <= j <= log_grid.size - 2):
        return alpha_hat, g_hat, bce_hat, info_hat
    x_lo, x_hi = float(log_grid[j - 1]), float(log_grid[j + 1])
    v = _parabola_vertex(float(log_grid[j - 1]), float(bce[j - 1]),
                         float(log_grid[j]), float(bce[j]),
                         float(log_grid[j + 1]), float(bce[j + 1]))
    for _ in range(2):
        if v is None:
            break
        g_new, bce_new, info_new = _w_newton_a(
            np.asarray(x_of_alpha(float(np.exp(v))), dtype=np.float64),
            off, y, w, g_hat, free_g=free_g)
        if not (bce_new < bce_hat):
            break
        alpha_hat, g_hat, bce_hat, info_hat = float(np.exp(v)), g_new, bce_new, info_new
        v = _parabola_vertex(x_lo, float(bce[j - 1]), v, bce_hat, x_hi, float(bce[j + 1]))
    return alpha_hat, g_hat, bce_hat, info_hat


def _augment(log_grid, bce, g_est, x_star: float, bce_star: float, g_star: float):
    pos = int(np.searchsorted(log_grid, x_star))
    if pos < log_grid.size and abs(float(log_grid[pos]) - x_star) < 1e-12:
        return log_grid, bce, g_est, pos
    return (np.insert(log_grid, pos, x_star), np.insert(bce, pos, bce_star),
            np.insert(g_est, pos, g_star), pos)


def _lr_cross(log_grid: np.ndarray, bce: np.ndarray, j: int, thr: float,
              step: int) -> tuple[float, bool]:
    k = int(j)
    n = log_grid.size
    while 0 <= k + step < n and bce[k + step] <= thr:
        k += step
    edge = not (0 <= k + step < n)
    if edge:
        return float(log_grid[k]), True
    x0, x1 = float(log_grid[k]), float(log_grid[k + step])
    y0, y1 = float(bce[k]), float(bce[k + step])
    frac = (thr - y0) / max(y1 - y0, 1e-12)
    return float(x0 + np.clip(frac, 0.0, 1.0) * (x1 - x0)), False


def _lr_interp(log_grid: np.ndarray, values: np.ndarray, x: float) -> float:
    return float(np.interp(x, log_grid, values))


def _fit_beta(off: np.ndarray, y: np.ndarray, w: np.ndarray, g: np.ndarray,
              s_of_beta, beta0: float) -> float:
    from scipy.optimize import minimize_scalar

    lo = math.log(BETA_BOUNDS[0] / (1 - BETA_BOUNDS[0]))
    hi = math.log(BETA_BOUNDS[1] / (1 - BETA_BOUNDS[1]))

    def obj(p: float) -> float:
        beta = 1.0 / (1.0 + math.exp(-float(p)))
        S = np.asarray(s_of_beta(beta), dtype=np.float64)
        v = _w_bce_sum(off + g * S, y, w)
        return v if np.isfinite(v) else 1e12

    res = minimize_scalar(obj, bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-3})
    if res.success and np.isfinite(res.fun):
        return float(1.0 / (1.0 + math.exp(-float(res.x))))
    return float(beta0)


def _fit_wab(u, idf, z_core, y, w, init=(1.0, 1.0), iters: int = 30) -> tuple[float, float]:
    beta = np.asarray(list(init), dtype=np.float64)
    for _ in range(int(iters)):
        p = _np_sigmoid(z_core + beta[0] * u + beta[1] * idf)
        r = w * (p - y)
        grad = np.array([float(np.sum(r * u)), float(np.sum(r * idf))])
        q = w * p * (1.0 - p)
        hess = np.array([[float(np.sum(q * u * u)), float(np.sum(q * u * idf))],
                         [float(np.sum(q * u * idf)), float(np.sum(q * idf * idf))]])
        try:
            step = np.linalg.solve(hess + 1e-8 * np.eye(2), grad)
        except np.linalg.LinAlgError:
            break
        step = np.clip(step, -1.0, 1.0)
        beta = beta - step
        if float(np.max(np.abs(step))) < 1e-9:
            break
    return float(beta[0]), float(beta[1])


def _pack_group(values: np.ndarray, group_of: np.ndarray, n_g: int) -> np.ndarray:
    gid = np.asarray(group_of, dtype=np.int64)
    return np.array([float(np.mean(values[gid == g])) if np.any(gid == g) else 1.0
                     for g in range(n_g)], dtype=np.float64)


def _to_g_space(g: np.ndarray, se_g: np.ndarray,
                free_g: bool) -> tuple[np.ndarray, np.ndarray]:
    if free_g:
        return np.array(g, dtype=np.float64), np.array(se_g, dtype=np.float64)
    pos = np.maximum(np.asarray(g, dtype=np.float64), 1e-9)
    deriv = np.maximum(1.0 - np.exp(-pos), 1e-9)
    return inv_softplus_np(pos), np.asarray(se_g, dtype=np.float64) / deriv


def _select_rows(user: np.ndarray, kc: np.ndarray, mask: np.ndarray,
                 cap_total: int, cap_kc: int, rng) -> np.ndarray:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return idx
    users, cnt = np.unique(user[idx], return_counts=True)
    if int(cap_total) > 0 and idx.size > int(cap_total):
        perm = rng.permutation(users.size)
        cum = np.cumsum(cnt[perm])
        n_keep = int(np.searchsorted(cum, int(cap_total), side="right")) + 1
        users = np.sort(users[perm[:max(1, min(n_keep, users.size))]])
        idx = idx[np.isin(user[idx], users)]

    if int(cap_kc) > 0:
        keep = np.ones(idx.size, dtype=bool)
        for k in np.unique(kc[idx]):
            m = np.flatnonzero(kc[idx] == int(k))
            if m.size <= int(cap_kc):
                continue
            us, c = np.unique(user[idx[m]], return_counts=True)
            perm = rng.permutation(us.size)
            cum = np.cumsum(c[perm])
            n_keep = int(np.searchsorted(cum, int(cap_kc), side="right")) + 1
            ku = us[perm[:max(1, min(n_keep, us.size))]]
            drop = ~np.isin(user[idx[m]], ku)
            keep[m[drop]] = False
        idx = idx[keep]
    return idx


def fit_structure(
    bundle, cfg: dict, row_mask: np.ndarray | None = None,
    state0: dict | None = None, seed: int | None = None,
    r_fixed: np.ndarray | None = None,
) -> dict:
    from . import calib

    s1 = cfg["s1"]
    cur = cfg["curves"]
    seed = int(seed if seed is not None else s1["seed"])
    rng = np.random.default_rng(seed)

    panel = bundle.panel
    mask = bundle.train if row_mask is None else (bundle.train & np.asarray(row_mask, bool))

    user_all = np.asarray(panel.user, dtype=np.int64)
    kc_all = np.asarray(panel.kc, dtype=np.int64)
    n_all = np.asarray(panel.n_prior, dtype=np.float64)
    y_all = np.asarray(panel.y, dtype=np.float64)
    wt_all = np.where(n_all <= 0, float(cfg["horizon"]["n0_weight"]), 1.0)

    sel = _select_rows(user_all, kc_all, mask, int(s1["max_train_rows"]),
                       int(s1.get("max_rows_per_kc", 60_000) or 60_000), rng)
    if sel.size == 0:
        raise ValueError("S1 训练行为空")

    kc = kc_all[sel]
    n = n_all[sel]
    y = y_all[sel]
    wt = wt_all[sel]
    user = user_all[sel]
    valid = n > 0
    u = calib.logit(np.asarray(panel.u_ability, dtype=np.float64)[sel])
    idf = calib.logit(np.asarray(panel.i_diff, dtype=np.float64)[sel])

    n_kc = len(bundle.names)
    cc = np.asarray(bundle.course_of, dtype=np.int64)
    if _config_tag(cfg) == "C":
        cc = np.zeros(n_kc, dtype=np.int64)
    n_c = int(cc.max()) + 1 if n_kc else 1
    free_g = bool(cur.get("free_g", False))
    a_lo, a_hi = alpha_bounds(cfg)
    alpha_grid = np.geomspace(a_lo, a_hi, int(cfg["ident"]["alpha_grid"]))
    level = float(cfg["ident"]["level"])

    state = init_state(n_kc, bundle.course_of, cfg, seed) if state0 is None else dict(state0)
    if state0 is None:
        wa, wb = _init_wab(panel, mask)
    else:
        wa, wb = float(np.ravel(state["wa"])[0]), float(np.ravel(state["wb"])[0])

    alpha_of = np.asarray(state["alpha_of"], dtype=np.int64)
    beta_of = np.asarray(state["beta_of"], dtype=np.int64)
    n_alpha = n_group_of(alpha_of)
    n_beta = n_group_of(beta_of)

    g = np.array(gain_upper(state), dtype=np.float64)
    alpha_g = np.exp(np.asarray(state["alpha_raw"], dtype=np.float64))[alpha_of]
    beta_g = np.clip(_sigmoid_np(np.asarray(state["beta_raw"], dtype=np.float64))[beta_of],
                     *BETA_BOUNDS)

    order = np.argsort(kc, kind="stable")
    bounds = np.searchsorted(kc[order], np.arange(n_kc + 1))
    min_rows = max(50, int(cfg["ident"]["min_rows"]) // 10)
    total_w = max(float(wt.sum()), 1e-9)
    if r_fixed is None:
        rf = np.zeros(n_kc, dtype=np.float64)
    else:
        rf = np.asarray(r_fixed, dtype=np.float64).reshape(-1)
        if rf.size != n_kc:
            raise ValueError(f"r_fixed 长度 {rf.size} ≠ KC 数 {n_kc}")
        if not np.all(np.isfinite(rf)):
            raise ValueError("r_fixed 含非有限值")
    rf_rows = rf[kc]
    off = wa * u + wb * idf + rf_rows

    s_fixed = s_of_n(n, alpha_g[kc], beta_g[kc])

    def _term(gg, ss) -> np.ndarray:
        return np.where(valid, gg[kc] * ss, 0.0)

    def _loss_of(n_in, alpha_row, beta_row, ginf_row) -> float:
        s = s_of_n(n_in, alpha_row, beta_row)
        z = off + np.where(valid, ginf_row[kc] * s, 0.0)
        return _w_bce_sum(z, y, wt) / total_w

    def _profile_all(n_in) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                                    np.ndarray, float]:
        gg = np.array(g, copy=True)
        aa = np.array(alpha_g, copy=True)
        sg = np.full(n_kc, 1.0)
        sa = np.full(n_kc, 1.0)
        ok = np.zeros(n_kc, dtype=bool)
        for k_ in range(n_kc):
            iv = order[bounds[k_]:bounds[k_ + 1]]
            iv = iv[valid[iv]]
            if iv.size < min_rows:
                continue
            n_k = n_in[iv]
            b_k = float(beta_g[k_])

            def x_of_alpha(a: float, n_k=n_k, b_k=b_k) -> np.ndarray:
                return s_of_n(n_k, np.full(n_k.size, a), np.full(n_k.size, b_k))

            r_ = profile_gain_kc(
                y[iv], wt[iv], off[iv], alpha_grid, x_of_alpha,
                g0=float(gg[k_]) if free_g else max(float(gg[k_]), 1e-2),
                free_g=free_g, level=level,
            )
            gg[k_], aa[k_] = r_["g"], r_["alpha"]
            sg[k_], sa[k_] = r_["se_g"], r_["se_log_alpha"]
            ok[k_] = True
        s_new = s_of_n(n_in, aa[kc], beta_g[kc])
        z_ = off + np.where(valid, gg[kc] * s_new, 0.0)
        return gg, aa, sg, sa, ok, _w_bce_sum(z_, y, wt) / total_w

    def _fit_beta_all(n_in: np.ndarray, beta_cur: np.ndarray) -> np.ndarray:
        out = np.array(beta_cur, copy=True)
        for b in range(n_beta):
            in_group = np.flatnonzero(beta_of == b)
            iv = order[np.isin(kc[order], in_group)]
            iv = iv[valid[iv]]
            if iv.size < min_rows:
                continue
            n_iv = n_in[iv]

            def s_of_beta(beta: float, n_iv=n_iv, iv=iv) -> np.ndarray:
                return s_of_n(n_iv, alpha_g[kc[iv]], np.full(n_iv.size, float(beta)))

            out[in_group] = _fit_beta(
                off[iv], y[iv], wt[iv], g[kc[iv]], s_of_beta,
                float(np.mean(beta_cur[in_group])),
            )
        return out

    g, alpha_g, se_g, se_log_a, fitted, loss = _profile_all(n)
    s_fixed = s_of_n(n, alpha_g[kc], beta_g[kc])
    beta_g = _fit_beta_all(n, beta_g)
    s_fixed = s_of_n(n, alpha_g[kc], beta_g[kc])
    loss = _loss_of(n, alpha_g[kc], beta_g[kc], g)

    hist = []

    n_iter = int(s1["outer_iters"])
    for it in range(n_iter):
        term = _term(g, s_fixed)
        wa, wb = _fit_wab(u, idf, term + rf_rows, y, wt, init=(wa, wb))
        off = wa * u + wb * idf + rf_rows
        loss = _loss_of(n, alpha_g[kc], beta_g[kc], g)

        g2, a2, sg2, sa2, ok2, loss2 = _profile_all(n)
        if np.isfinite(loss2) and loss2 <= loss * (1.0 + 1e-6):
            g, alpha_g, se_g, se_log_a, fitted, loss = g2, a2, sg2, sa2, ok2, loss2
            s_fixed = s_of_n(n, alpha_g[kc], beta_g[kc])

        beta_new = _fit_beta_all(n, beta_g)
        if not np.allclose(beta_new, beta_g):
            beta_g = beta_new
            s_fixed = s_of_n(n, alpha_g[kc], beta_g[kc])
            loss = _loss_of(n, alpha_g[kc], beta_g[kc], g)

        hist.append({"outer": it + 1, "loss": float(loss), "n_fitted": int(fitted.sum()),
                     "alpha_median": float(np.median(alpha_g)),
                     "beta_median": float(np.median(beta_g))})
        LOG.info("S1 outer %d/%d 加权BCE=%.5f（已拟合 %d/%d 个 KC，α中位 %.3f，β中位 %.3f）",
                 it + 1, n_iter, loss, fitted.sum(), n_kc,
                 float(np.median(alpha_g)), float(np.median(beta_g)))
        if it > 0 and len(hist) > 1 and abs(hist[-1]["loss"] - hist[-2]["loss"]) < 1e-6:
            break

    floor = float(cur["hier_sd_floor"])
    hier = bool(cur["hier"])

    log_a = np.log(np.maximum(alpha_g, 1e-12))
    if hier:
        mom_a = _hier_moments(log_a, se_log_a, cc, n_c, floor, use=fitted)
        alpha_g = np.exp(mom_a["post"])
        s_fixed = s_of_n(n, alpha_g[kc], beta_g[kc])
        g, se_g, ok_g = _refit_g_at_alpha(
            order, bounds, valid, y, wt, off, s_fixed, g, free_g, min_rows, n_kc,
        )
        fitted = fitted | ok_g
    else:
        a_mu = float(np.mean(log_a[fitted])) if fitted.any() else float(np.mean(log_a))
        mom_a = {"mu": np.full(n_c, a_mu), "sd": np.full(n_c, floor)}

    g_free, se_g_log = _to_g_space(g, se_g, free_g)
    if hier:
        mom_g = _hier_moments(g_free, se_g_log, cc, n_c, floor, use=fitted)
        g_free = mom_g["post"]
    else:
        g_mu = float(np.mean(g_free[fitted])) if fitted.any() else float(np.mean(g_free))
        mom_g = {"mu": np.full(n_c, g_mu), "sd": np.full(n_c, floor)}

    alpha_packed = _pack_group(alpha_g, alpha_of, n_alpha)
    beta_packed = _pack_group(beta_g, beta_of, n_beta)

    state = dict(state)
    state["g_tilde"] = g_free
    state["alpha_raw"] = np.log(np.clip(alpha_packed, a_lo, a_hi))
    state["beta_raw"] = np.log(np.clip(beta_packed, BETA_BOUNDS[0], BETA_BOUNDS[1])
                               / (1.0 - np.clip(beta_packed, BETA_BOUNDS[0], BETA_BOUNDS[1])))
    state["alpha_of"] = alpha_of.copy()
    state["beta_of"] = beta_of.copy()
    state["course_of"] = cc.copy()
    state["mu_g_tilde"] = mom_g["mu"]
    state["sd_g_tilde"] = mom_g["sd"]
    state["mu_log_alpha"] = mom_a["mu"]
    state["sd_log_alpha"] = mom_a["sd"]
    state["wa"] = np.array(float(wa))
    state["wb"] = np.array(float(wb))
    state["r_fixed"] = rf.copy()
    state["free_g"] = free_g
    state["hier"] = bool(cur["hier"])
    state["history"] = hist
    state["n_rows"] = int(sel.size)
    state["n_train_users"] = int(np.unique(user).size)
    return state


def _refit_g_at_alpha(
    order, bounds, valid, y, wt, off, s, g0, free_g, min_rows, n_kc,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_kc = int(n_kc)
    g = np.array(g0, dtype=np.float64, copy=True)
    sg = np.ones(n_kc, dtype=np.float64)
    ok = np.zeros(n_kc, dtype=bool)
    for k in range(n_kc):
        iv = order[bounds[k]:bounds[k + 1]]
        iv = iv[valid[iv]]
        if iv.size < min_rows:
            continue
        gv, _, info = _w_newton_a(s[iv], off[iv], y[iv], wt[iv],
                                  float(g[k]) if free_g else max(float(g[k]), 1e-2),
                                  free_g=free_g)
        g[k] = gv
        sg[k] = 1.0 / math.sqrt(max(info, 1e-12))
        ok[k] = True
    return g, sg, ok


def save_state(state: dict, path) -> None:
    import json
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    bad = [k for k, v in state.items()
           if k not in ("model", "norm") and isinstance(v, np.ndarray)
           and np.issubdtype(v.dtype, np.floating) and not np.all(np.isfinite(v))]
    if bad:
        raise ValueError(f"state 含非有限值，拒绝写盘：{bad}")
    out = {}
    for k, v in state.items():
        if k in ("model", "norm"):
            continue
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.floating, np.integer, np.bool_)):
            out[k] = v.item()
        else:
            out[k] = v
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def load_state(path) -> dict:
    import json
    from pathlib import Path

    d = json.loads(Path(path).read_text(encoding="utf-8"))
    for k in STATE_KEYS:
        if k in d and d[k] is not None:
            dt = np.int64 if k in INT_STATE_KEYS else np.float64
            d[k] = np.asarray(d[k], dtype=dt)
    for k in ("mu_g_tilde", "sd_g_tilde", "mu_log_alpha", "sd_log_alpha", "r_fixed"):
        if k in d and d[k] is not None:
            d[k] = np.asarray(d[k], dtype=np.float64)
    d["wa"] = np.array(float(d.get("wa", 1.0)))
    d["wb"] = np.array(float(d.get("wb", 1.0)))
    return d
