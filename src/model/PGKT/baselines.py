# Baselines: B0 constant prior / BKT-f / PFA / DAS3H / KTM; HLR for negative results.

from __future__ import annotations

import numpy as np

from ... import common as C

LOG = C.get_logger("model.PGKT.baselines")


def constant_prior(bundle, cfg: dict) -> dict:
    p = float(np.mean(np.asarray(bundle.panel.y)[bundle.train]))
    return {"p": np.full(len(bundle.panel), np.clip(p, 1e-4, 1 - 1e-4)), "rate": p}


def _spans(panel) -> tuple[np.ndarray, np.ndarray]:
    n = len(panel)
    new = np.r_[True, (np.asarray(panel.user)[1:] != np.asarray(panel.user)[:-1])
                | (np.asarray(panel.kc)[1:] != np.asarray(panel.kc)[:-1])]
    starts = np.flatnonzero(new)
    return starts.astype(np.int64), np.r_[starts[1:], n].astype(np.int64)


def _prior_counts(panel) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(panel.y, dtype=np.float64)
    s = np.zeros(len(panel), dtype=np.float64)
    f = np.zeros(len(panel), dtype=np.float64)
    starts, ends = _spans(panel)
    for s0, e0 in zip(starts, ends):
        cs = np.cumsum(y[s0:e0]) - y[s0:e0]
        s[s0:e0] = cs
        f[s0:e0] = np.arange(e0 - s0, dtype=np.float64) - cs
    return s, f


def _posterior(m, y, guess, slip):
    m = np.clip(m, 1e-9, 1 - 1e-9)
    num = np.where(y >= 0.5, m * (1.0 - slip), m * slip)
    den = np.where(y >= 0.5, m * (1.0 - slip) + (1 - m) * guess,
                   m * slip + (1 - m) * (1 - guess))
    return np.clip(num / np.maximum(den, 1e-12), 1e-9, 1 - 1e-9)


def _forward_forget(obs: np.ndarray, mask: np.ndarray, gaps_days: np.ndarray,
                    l0: float, learn: float, guess: float, slip: float,
                    tau: float) -> np.ndarray:
    B, T = obs.shape
    m = np.full(B, float(l0))
    out = np.zeros((B, T))
    for t in range(T):
        if t > 0:
            m = _posterior(m, obs[:, t - 1], guess, slip)
            m = m + (1.0 - m) * min(learn, 0.999)
            if np.isfinite(tau) and tau > 0:
                k = 1.0 - np.exp(-np.maximum(gaps_days[:, t], 0.0) / tau)
                m = np.clip(m * (1.0 - k), 1e-9, 1 - 1e-9)
        p = m * (1.0 - slip) + (1.0 - m) * guess
        out[:, t] = np.where(mask[:, t], p, 0.0)
    return out


def _pad(seqs: list[dict]):
    T = max(s["y"].size for s in seqs)
    obs = np.zeros((len(seqs), T))
    mask = np.zeros((len(seqs), T), bool)
    gaps = np.zeros((len(seqs), T))
    for i, s in enumerate(seqs):
        L = s["y"].size
        obs[i, :L] = s["y"]
        mask[i, :L] = True
        gaps[i, :L] = s["gap_days"]
    return obs, mask, gaps


def _kc_spans(panel, max_len: int | None) -> dict[int, list[tuple[int, int]]]:
    out: dict[int, list[tuple[int, int]]] = {}
    starts, ends = _spans(panel)
    kc = np.asarray(panel.kc)
    for s, e in zip(starts, ends):
        s0 = int(s) if max_len is None else max(int(s), int(e) - int(max_len))
        out.setdefault(int(kc[s]), []).append((s0, int(e)))
    return out


def _slice_pack(panel, delta: np.ndarray, spans: list[tuple[int, int]]) -> list[dict]:
    y = np.asarray(panel.y, dtype=np.float64)
    d = np.asarray(delta, dtype=np.float64) / 1440.0
    return [{"s": s, "e": e, "y": y[s:e], "gap_days": np.nan_to_num(d[s:e], nan=0.0)}
            for s, e in spans]


def _fill_forward(packed: list[dict], params: dict, p: np.ndarray,
                  cell_budget: int = 2_000_000) -> None:
    lens = np.array([sq["e"] - sq["s"] for sq in packed], dtype=np.int64)
    order = np.argsort(lens, kind="stable")
    i = 0
    n = int(order.size)
    while i < n:
        j = i + 1
        while j < n and (j - i + 1) * int(lens[order[j]]) <= cell_budget:
            j += 1
        part = [packed[int(t)] for t in order[i:j]]
        obs, mask, gaps = _pad(part)
        pr = _forward_forget(obs, mask, gaps, params["l0"], params["learn"],
                             params["guess"], params["slip"], params["tau"])
        for k2, sq in enumerate(part):
            p[sq["s"]:sq["e"]] = pr[k2, : sq["e"] - sq["s"]]
        i = j


def bkt_f(bundle, cfg: dict, seed: int | None = None) -> dict:
    from ..core import bkt as SB

    b = cfg["baselines"]
    seed = int(cfg["data"]["seed"] if seed is None else seed)
    panel = bundle.panel
    max_len = int(b["bkt_max_len"])
    spans_by_kc = _kc_spans(panel, None)
    train = bundle.train
    y = np.asarray(panel.y, dtype=np.float64)
    kc_arr = np.asarray(panel.kc)
    p = np.zeros(len(panel))
    per_kc: dict[int, dict] = {}
    glob = float(y[train].mean())

    for k, all_spans in spans_by_kc.items():
        tr_spans = [(max(s, e - max_len), e) for s, e in all_spans if train[s]]
        m_tr = train & (kc_arr == k)
        rate = float(y[m_tr].mean()) if m_tr.any() else glob
        params = None
        if len(tr_spans) >= int(b["bkt_min_seqs"]):
            cap = int(b["bkt_max_seqs"])
            rng = np.random.default_rng(seed + int(k))
            pick = tr_spans if len(tr_spans) <= cap else [
                tr_spans[i] for i in np.sort(rng.choice(len(tr_spans), cap, replace=False))
            ]
            packed = _slice_pack(panel, bundle.delta, pick)
            res = SB.fit_bkt([sq["y"].astype(np.float32) for sq in packed],
                             max_seqs=cap, seed=seed, min_seq_len=2)
            if res["params"] is not None:
                l0, learn, guess, slip = [float(x) for x in res["params"]]
                obs, mask, gaps = _pad(packed)
                best_tau, best = None, np.inf
                for tau in [float(x) for x in b["bkt_tau_grid"]]:
                    pr = _forward_forget(obs, mask, gaps, l0, learn, guess, slip, tau)
                    ll = -np.mean(
                        np.where(obs > 0.5, np.log(np.clip(pr, 1e-9, 1)),
                                 np.log(np.clip(1 - pr, 1e-9, 1)))[mask]
                    )
                    if ll < best:
                        best_tau, best = tau, ll
                params = {"l0": l0, "learn": learn, "guess": guess, "slip": slip,
                          "tau": best_tau, "nll": float(best)}
                per_kc[k] = params

        if params is None:
            for s, e in all_spans:
                p[s:e] = rate
            continue
        chunk = 2048
        for i in range(0, len(all_spans), chunk):
            _fill_forward(_slice_pack(panel, bundle.delta, all_spans[i:i + chunk]), params, p)
    tau_top = float(max(b["bkt_tau_grid"]))
    taus = np.array([v["tau"] for v in per_kc.values()], dtype=np.float64)
    share_top = float(np.mean(taus >= tau_top * 0.999)) if taus.size else 0.0
    LOG.info("BKT-f：拟合 %d / %d 个 KC（τ 撞上界 %.0f 天的占 %.0f%%），其余回退全局率 %.3f",
             len(per_kc), len(spans_by_kc), tau_top, 100.0 * share_top, glob)
    return {
        "p": np.clip(p, 1e-6, 1 - 1e-6),
        "per_kc": per_kc,
        "n_kc_total": len(spans_by_kc),
        "n_kc_fitted": len(per_kc),
        "fit_coverage": len(per_kc) / max(len(spans_by_kc), 1),
        "share_tau_at_top": (float(np.mean(taus >= tau_top * 0.999)) if taus.size
                             else float("nan")),
        "tau_grid_top_days": tau_top,
        "fallback_rate": glob,
    }


def pfa(bundle, cfg: dict) -> dict:
    from sklearn.linear_model import LogisticRegression

    b = cfg["baselines"]
    panel = bundle.panel
    y = np.asarray(panel.y, dtype=np.float64)
    kc = np.asarray(panel.kc)
    s, f = _prior_counts(panel)
    X = np.column_stack([s, f])
    p = np.zeros(len(panel))
    glob = float(y[bundle.train].mean())
    fitted = 0
    min_rows = int(b.get("min_train_rows", 2_000))
    for k in np.unique(kc):
        tr = bundle.train & (kc == k)
        if int(tr.sum()) < min_rows or y[tr].min() == y[tr].max():
            p[kc == k] = glob
            continue
        lr = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000)
        lr.fit(X[tr], y[tr])
        p[kc == k] = lr.predict_proba(X[kc == k])[:, 1]
        fitted += 1
    LOG.info("PFA：拟合 %d / %d 个 KC（%.0f%%），其余回退全局率 %.3f",
             fitted, int(np.unique(kc).size), 100.0 * fitted / max(int(np.unique(kc).size), 1), glob)
    return {"p": np.clip(p, 1e-6, 1 - 1e-6), "n_kc_fitted": fitted,
            "n_kc_total": int(np.unique(kc).size),
            "fit_coverage": fitted / max(int(np.unique(kc).size), 1),
            "min_train_rows": min_rows, "fallback_rate": glob}


def ktm(bundle, cfg: dict, seed: int | None = None) -> dict:
    from sklearn.linear_model import LogisticRegression

    from . import calib

    b = cfg["baselines"]
    panel = bundle.panel
    y = np.asarray(panel.y, dtype=np.float64)
    kc = np.asarray(panel.kc, dtype=np.int64)
    X = np.column_stack([
        calib.logit(np.asarray(panel.u_ability, dtype=np.float64)),
        calib.logit(np.asarray(panel.i_diff, dtype=np.float64)),
        np.log1p(np.asarray(panel.n_prior, dtype=np.float64)),
        np.log1p(np.nan_to_num(np.asarray(panel.gap_min, dtype=np.float64), nan=0.0)),
    ])
    p = np.zeros(len(panel))
    glob = float(y[bundle.train].mean())
    fitted = 0
    min_rows = int(b.get("min_train_rows", 2_000))
    for k in np.unique(kc):
        tr = bundle.train & (kc == k)
        if int(tr.sum()) < min_rows or y[tr].min() == y[tr].max():
            p[kc == k] = glob
            continue
        lr = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000)
        lr.fit(X[tr], y[tr])
        p[kc == k] = lr.predict_proba(X[kc == k])[:, 1]
        fitted += 1
    LOG.info("KTM：拟合 %d / %d 个 KC（%.0f%%）", fitted, int(np.unique(kc).size),
             100.0 * fitted / max(int(np.unique(kc).size), 1))
    return {"p": np.clip(p, 1e-6, 1 - 1e-6), "n_rows_fit": int(bundle.train.sum()),
            "n_kc_fitted": fitted, "n_kc_total": int(np.unique(kc).size),
            "fit_coverage": fitted / max(int(np.unique(kc).size), 1),
            "min_train_rows": min_rows, "fallback_rate": glob}


def window_counts(panel, windows_days: list[list[float]]) -> np.ndarray:
    y = np.asarray(panel.y, dtype=np.float64)
    t = np.asarray(panel.t_days, dtype=np.float64)
    starts = _spans(panel)[0]
    gid = np.zeros(len(panel), dtype=np.int64)
    gid[starts] = 1
    gid = np.cumsum(gid) - 1
    g_start = starts[gid]

    cum_y = np.r_[0.0, np.cumsum(y)]
    cum_f = np.r_[0.0, np.cumsum(1.0 - y)]
    big = float(np.max(t) + 10.0) if t.size else 10.0
    key = gid.astype(np.float64) * big + t
    base = gid.astype(np.float64) * big

    out = np.zeros((len(panel), 2 * len(windows_days)), dtype=np.float32)
    for j, (lo, hi) in enumerate(windows_days):
        i_hi = np.clip(np.searchsorted(key, base + (t - float(hi)), side="left"),
                       g_start, len(panel))
        i_lo = np.clip(np.searchsorted(key, base + (t - float(lo)), side="left"),
                       g_start, len(panel))
        out[:, 2 * j] = cum_y[i_lo] - cum_y[i_hi]
        out[:, 2 * j + 1] = cum_f[i_lo] - cum_f[i_hi]
    return out


def das_success_score(coef: np.ndarray, cfg: dict) -> float:
    n_win = len(cfg["baselines"]["das_windows_days"])
    c = np.asarray(coef, dtype=np.float64)[: 2 * int(n_win)]
    if c.size < 2:
        return float("nan")
    return float(np.mean(c[0::2]))


def das3h(bundle, cfg: dict) -> dict:
    from sklearn.linear_model import LogisticRegression

    from . import calib

    b = cfg["baselines"]
    panel = bundle.panel
    X = np.column_stack([
        window_counts(panel, [list(w) for w in b["das_windows_days"]]),
        calib.logit(np.asarray(panel.u_ability, dtype=np.float64)),
        calib.logit(np.asarray(panel.i_diff, dtype=np.float64)),
    ])
    y = np.asarray(panel.y, dtype=np.float64)
    kc = np.asarray(panel.kc)
    n_kc = int(np.unique(kc).size)
    p = np.zeros(len(panel))
    glob = float(y[bundle.train].mean())
    fitted = 0
    per_kc: dict[int, np.ndarray] = {}
    for k in np.unique(kc):
        tr = bundle.train & (kc == k)
        if int(tr.sum()) < int(b["das_min_train_rows"]) or y[tr].min() == y[tr].max():
            p[kc == k] = glob
            continue
        lr = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000)
        lr.fit(X[tr], y[tr])
        p[kc == k] = lr.predict_proba(X[kc == k])[:, 1]
        per_kc[int(k)] = lr.coef_[0].astype(np.float64)
        fitted += 1
    LOG.info("DAS3H：拟合 %d / %d 个 KC（%.0f%%），其余回退全局率 %.3f",
             fitted, n_kc, 100.0 * fitted / max(n_kc, 1), glob)
    return {"p": np.clip(p, 1e-6, 1 - 1e-6), "n_kc_fitted": fitted,
            "n_kc_total": n_kc, "fit_coverage": fitted / max(n_kc, 1),
            "min_train_rows": int(b["das_min_train_rows"]), "fallback_rate": glob,
            "per_kc": per_kc}


def hlr(bundle, cfg: dict, seed: int | None = None) -> dict:
    import torch

    from . import backbone, calib

    b = cfg["baselines"]
    seed = int(cfg["data"]["seed"] if seed is None else seed)
    backbone.seed_torch(seed)
    np.random.seed(seed)

    panel = bundle.panel
    y = np.asarray(panel.y, dtype=np.float64)
    n = np.asarray(panel.n_prior, dtype=np.float64)
    kc = np.asarray(panel.kc).astype(np.int64)
    dd = np.asarray(bundle.delta, dtype=np.float64) / 1440.0
    valid = (n > 0) & np.isfinite(dd)
    X = np.column_stack([
        np.ones(len(panel)), np.log1p(n),
        np.log1p(np.asarray(panel.t_days, dtype=np.float64)),
        calib.logit(np.asarray(panel.u_ability, dtype=np.float64)),
        calib.logit(np.asarray(panel.i_diff, dtype=np.float64)),
    ])

    tr = np.flatnonzero(bundle.train)
    cap = int(b["hlr_max_train_rows"])
    if tr.size > cap:
        rng = np.random.default_rng(seed)
        tr = np.sort(rng.choice(tr, cap, replace=False))

    n_kc = int(len(bundle.names))
    dev = backbone.device()
    theta = torch.zeros(X.shape[1], requires_grad=True, device=dev)
    bkc = torch.zeros(n_kc, requires_grad=True, device=dev)
    a0 = torch.tensor(0.0, requires_grad=True, device=dev)
    logk = torch.tensor(np.log(1.0), requires_grad=True, device=dev)
    opt = torch.optim.Adam([theta, bkc, a0, logk], lr=float(b["hlr_lr"]))
    Xt = torch.from_numpy(X.astype(np.float32)).to(dev)
    kt = torch.from_numpy(kc).to(dev)
    dt = torch.from_numpy(np.nan_to_num(dd, nan=0.0).astype(np.float32)).to(dev)
    yt = torch.from_numpy(y.astype(np.float32)).to(dev)
    vt = torch.from_numpy(valid).to(dev)
    idx_all = torch.from_numpy(tr).to(dev)
    bs = int(b["hlr_batch"])
    for ep in range(int(b["hlr_epochs"])):
        perm = idx_all[torch.randperm(idx_all.numel(), device=dev)]
        for s in range(0, perm.numel(), bs):
            idx = perm[s:s + bs]
            logh = Xt[idx] @ theta + bkc[kt[idx]]
            logit = a0 - torch.exp(logk) * 0.6931472 * dt[idx] / torch.exp(logh).clamp_min(1e-3)
            z = torch.where(vt[idx], logit, a0 * torch.ones_like(logit))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yt[idx])
            loss = loss + 1e-3 * (theta ** 2).mean() + 1e-4 * (bkc ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (ep + 1) % 10 == 0:
            LOG.info("HLR epoch %d/%d loss=%.5f", ep + 1, int(b["hlr_epochs"]),
                     float(loss.detach()))

    with torch.no_grad():
        h_t = torch.exp(Xt @ theta + bkc[kt]).clamp_min(1e-3)
        logit_t = a0 - torch.exp(logk) * 0.6931472 * dt / h_t
        h = h_t.cpu().numpy()
        logit = logit_t.cpu().numpy()
        logit = np.where(valid, logit, float(a0))
    p = calib.sigmoid(logit)
    return {"p": np.clip(p, 1e-6, 1 - 1e-6), "half_life": h,
            "theta": theta.detach().cpu().numpy().tolist()}
