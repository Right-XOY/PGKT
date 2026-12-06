# Main pipeline: S1 structural core -> S2 additive head -> S3 temperature -> four-term decomposition.

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ... import common as C

LOG = C.get_logger("model.PGKT.pipeline")

CACHE_VERSION = 27


def _hash(cfg: dict, *extra) -> str:
    payload = json.dumps({"v": CACHE_VERSION, "cfg": cfg,
                          "extra": [str(x) for x in extra]},
                         sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()


def _bundle_sig(bundle) -> str:
    return (f"{bundle.platform}:{len(bundle.panel)}:"
            f"{int(np.unique(np.asarray(bundle.panel.user)).size)}")


def cache_dir(cfg: dict, tag: str, *extra) -> Path:
    d = C.results_dir() / "cache" / f"{tag}_{_hash(cfg, tag, *extra)}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _row_weights(bundle, cfg: dict) -> np.ndarray:
    return np.where(np.asarray(bundle.panel.n_prior) <= 0,
                    float(cfg["horizon"]["n0_weight"]), 1.0)


def _train_users(bundle, cfg: dict, cap_key: str) -> np.ndarray:
    users = bundle.users(0)
    cap = int(cfg["s2" if cap_key == "s2" else "backbone"]["max_train_users"])
    if users.size <= cap:
        return users
    rng = np.random.default_rng(int(cfg["data"]["seed"]))
    return np.sort(rng.choice(users, cap, replace=False))


def _window_users(bundle, cfg: dict, cap_key: str) -> np.ndarray:
    return np.union1d(_train_users(bundle, cfg, cap_key),
                      np.union1d(bundle.users(1), bundle.users(2)))


def _resid_offset(parts: dict, view, bundle, cfg: dict) -> np.ndarray:
    n_kc = len(bundle.names)
    lvl = str(cfg["s1"].get("resid_level", "kc")).lower()
    if lvl == "none":
        return np.zeros(n_kc, dtype=np.float64)
    r = np.asarray(parts["r"], dtype=np.float64)
    kc = np.asarray(view.panel.kc, dtype=np.int64)
    m = view.train & np.isfinite(r)
    if not m.any():
        LOG.warning("残差偏移：训练行无有效 r，回退为 0")
        return np.zeros(n_kc, dtype=np.float64)
    shrink = float(cfg["s1"].get("resid_shrink", 1.0))
    glob = float(np.mean(r[m]))
    if lvl == "global":
        return np.full(n_kc, shrink * glob, dtype=np.float64)
    s = np.bincount(kc[m], weights=r[m], minlength=n_kc)
    c = np.bincount(kc[m], minlength=n_kc).astype(np.float64)
    out = np.where(c > 0, s / np.maximum(c, 1.0), glob)
    return shrink * out


def fit_ra_kt(bundle, cfg: dict, seed: int | None = None, use_cache: bool = True) -> dict:
    from . import addhead, backbone, curves, data

    seed = int(cfg["data"]["seed"] if seed is None else seed)
    cdir = cache_dir(cfg, f"pgkt_{bundle.platform}", _bundle_sig(bundle))
    parts_path = cdir / "parts.npz"
    state_path = cdir / "state.json"
    if use_cache and parts_path.exists() and state_path.exists():
        LOG.info("命中缓存：%s", cdir)
        z = np.load(parts_path)
        return {"state": curves.load_state(state_path),
                "parts": {k: z[k] for k in z.files}, "windows": None, "view": None}

    LOG.info("[%s] S1 结构核拟合", bundle.platform)
    state = curves.fit_structure(bundle, cfg, seed=seed)

    view = bundle.event_view()
    windows = backbone.build_windows(
        view, cfg, mode="resid", users=_window_users(bundle, cfg, "s2"),
        max_windows_per_user=int(cfg["s2"]["max_windows_per_user"]),
        seed=seed,
    )
    LOG.info("[%s] S2 加性头联合训练（%d 个窗口）", bundle.platform, len(windows))
    state, _ = addhead.train_joint(bundle, view, windows, state, cfg,
                                   use_core=True, use_res=True, mode="resid",
                                   row_weight=_row_weights(view, cfg), seed=seed)
    parts_ev = addhead.predict_joint(state, view, windows, cfg)

    if bool(cfg["s1"].get("resid_refit", False)):
        r_fixed = _resid_offset(parts_ev, view, bundle, cfg)
        LOG.info("[%s] 残差偏移回灌 S1（%s）：中位 %.4f，q10 %.4f，q90 %.4f",
                 bundle.platform, cfg["s1"].get("resid_level", "kc"),
                 float(np.median(r_fixed)), float(np.quantile(r_fixed, 0.10)),
                 float(np.quantile(r_fixed, 0.90)))
        state = curves.fit_structure(bundle, cfg, seed=seed, r_fixed=r_fixed)
        LOG.info("[%s] S2 重训（残差偏移世界）", bundle.platform)
        state, _ = addhead.train_joint(bundle, view, windows, state, cfg,
                                       use_core=True, use_res=True, mode="resid",
                                       row_weight=_row_weights(view, cfg), seed=seed)
        parts_ev = addhead.predict_joint(state, view, windows, cfg)

    parts = {k: data.align_to_parent(v, view.ev_parent, len(bundle.panel))
             for k, v in parts_ev.items()}
    state.pop("model", None)
    if use_cache:
        curves.save_state(state, state_path)
        np.savez_compressed(parts_path, **parts)
    state["model"] = None
    return {"state": state, "parts": parts, "windows": windows, "view": view}


def joint_parts(
    bundle, cfg: dict, state: dict, *, use_core: bool = True, use_res: bool = True,
    mode: str = "resid", seed: int | None = None,
) -> dict:
    from . import addhead, backbone, data

    seed = int(cfg["data"]["seed"] if seed is None else seed)
    view = bundle.event_view()
    windows = backbone.build_windows(
        view, cfg, mode=mode, users=_window_users(bundle, cfg, "s2"),
        max_windows_per_user=int(cfg["s2"]["max_windows_per_user"]), seed=seed,
    )
    w = _row_weights(view, cfg)
    st, _ = addhead.train_joint(bundle, view, windows, state, cfg,
                                use_core=use_core, use_res=use_res, mode=mode,
                                row_weight=w, seed=seed)
    parts_ev = addhead.predict_joint(st, view, windows, cfg)
    parts = {k: data.align_to_parent(v, view.ev_parent, len(bundle.panel))
             for k, v in parts_ev.items()}
    return calibrate_parts(parts, bundle, cfg)


def calibrate_parts(parts: dict, bundle, cfg: dict) -> dict:
    from . import calib

    m = bundle.val & np.isfinite(parts["p"])
    T = calib.fit_temperature(np.asarray(bundle.panel.y)[m], parts["p"][m]) if m.any() else 1.0
    out = dict(parts)
    out["p_raw"] = parts["p"]
    out["p"] = calib.apply_temperature(parts["p"], T)
    out["T"] = float(T)
    return out


def baseline_preds(
    bundle, cfg: dict, which: tuple[str, ...] = ("B0", "BKT-f", "PFA", "DAS3H", "KTM"),
    use_cache: bool = True,
) -> dict[str, np.ndarray]:
    from . import baselines

    cdir = cache_dir(cfg, f"base_{bundle.platform}", _bundle_sig(bundle))
    path = cdir / "preds.npz"
    out: dict[str, np.ndarray] = {}
    if use_cache and path.exists():
        z = np.load(path)
        out = {k: z[k] for k in z.files}

    todo = [w for w in which if w not in out]
    info = {}
    if "BKT-f" in todo:
        r = baselines.bkt_f(bundle, cfg)
        out["BKT-f"] = r["p"]
        info["BKT-f"] = {k: r[k] for k in ("n_kc_total", "n_kc_fitted", "fit_coverage",
                                           "share_tau_at_top", "tau_grid_top_days",
                                           "fallback_rate")}
    if "DAS3H" in todo:
        r = baselines.das3h(bundle, cfg)
        out["DAS3H"] = r["p"]
        info["DAS3H"] = {k: r[k] for k in ("n_kc_total", "n_kc_fitted", "fit_coverage",
                                           "min_train_rows", "fallback_rate")}
    if "PFA" in todo:
        r = baselines.pfa(bundle, cfg)
        out["PFA"] = r["p"]
        info["PFA"] = {k: r[k] for k in ("n_kc_total", "n_kc_fitted", "fit_coverage",
                                         "min_train_rows", "fallback_rate")}
    if "KTM" in todo:
        r = baselines.ktm(bundle, cfg)
        out["KTM"] = r["p"]
        info["KTM"] = {k: r[k] for k in ("n_rows_fit", "fallback_rate")}
    if "B0" in todo:
        out["B0"] = baselines.constant_prior(bundle, cfg)["p"]
    if "HLR" in todo:
        out["HLR"] = baselines.hlr(bundle, cfg)["p"]
    if use_cache:
        np.savez_compressed(path, **out)
        if info:
            (cdir / "fit_info.json").write_text(
                json.dumps(jsonable(info), ensure_ascii=False, indent=2), encoding="utf-8")
    return {n: out[n] for n in which}


def baseline_fit_info(bundle, cfg: dict) -> dict:
    p = cache_dir(cfg, f"base_{bundle.platform}", _bundle_sig(bundle)) / "fit_info.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _state_digest(state: dict | None) -> str:
    if state is None:
        return "nostate"
    buf = b"".join(
        np.ascontiguousarray(np.asarray(state[k], dtype=np.float64)).tobytes()
        for k in ("g_tilde", "alpha_raw", "beta_raw") if k in state
    )
    return hashlib.blake2b(buf, digest_size=6).hexdigest()


def seq_preds(
    bundle, cfg: dict, which: tuple[str, ...],
    state: dict | None = None, use_cache: bool = True, seed: int | None = None,
) -> dict[str, np.ndarray]:
    from . import backbone, curves, data

    seed = int(cfg["data"]["seed"] if seed is None else seed)
    tag = (f"seqg_{bundle.platform}_{_state_digest(state)}"
           if "seq-cov-g" in which else f"seq_{bundle.platform}")
    cdir = cache_dir(cfg, tag, _bundle_sig(bundle))
    path = cdir / "preds.npz"
    cached = {}
    if use_cache and path.exists():
        z = np.load(path)
        cached = {k: z[k] for k in z.files}
    todo = [w for w in which if w not in cached]
    if not todo:
        return {k: cached[k] for k in which}

    view = bundle.event_view()
    users = _window_users(bundle, cfg, "backbone")
    core_term = None
    if "seq-cov-g" in todo:
        if state is None:
            raise ValueError("seq-cov-g 需要 PGKT 的 state（结构核逐行增益项）")
        core_term = curves.predict_parts(state, view)["g"]

    specs = {
        "DKT": ("none", "dkt"),
        "SAKT": ("none", "sakt"),
        "seq-cov": ("full", "transformer"),
        "seq-cov-g": ("full_core", "transformer"),
    }
    out = dict(cached)
    for name in todo:
        mode, arch = specs[name]
        windows = backbone.build_windows(
            view, cfg, mode=mode, users=users,
            max_windows_per_user=int(cfg["backbone"]["max_windows_per_user"]),
            seed=seed, core_term=core_term if mode == "full_core" else None,
        )
        model, mu, sd, _ = backbone.train_seq(
            windows, cfg, row_weight=None, arch=arch, seed=seed,
            n_items=int(np.max(np.asarray(view.panel.item))) + 2,
            n_kc=len(bundle.names),
        )
        z = backbone.predict_seq(model, windows, len(view.panel), mu, sd)
        out[name] = calib_safe(data.align_to_parent(z, view.ev_parent, len(bundle.panel)))
    if use_cache:
        np.savez_compressed(path, **out)
    return {k: out[k] for k in which}


def calib_safe(z: np.ndarray) -> np.ndarray:
    from . import calib

    return calib.clip(calib.sigmoid(np.nan_to_num(np.asarray(z, dtype=np.float64), nan=0.0)))


def temperature_for(preds: dict[str, np.ndarray], bundle, cfg: dict) -> tuple[dict, dict]:
    from . import calib

    y = np.asarray(bundle.panel.y, dtype=np.float64)
    out, temps = {}, {}
    for name, p in preds.items():
        m = bundle.val & np.isfinite(p)
        T = calib.fit_temperature(y[m], p[m]) if m.sum() > 20 else 1.0
        temps[name] = float(T)
        out[name] = calib.apply_temperature(p, T)
    return out, temps


def primary_mask(bundle) -> np.ndarray:
    from ..core import panel as SP

    if bundle.ev_parent is not None:
        keep = np.zeros(len(bundle.panel), dtype=bool)
        keep[bundle.ev_parent] = True
        return keep
    return SP.primary_event_rows(bundle.panel)


def eval_rows(bundle, cfg: dict, massed_exclude: bool = True) -> np.ndarray:
    return _rows_of(bundle, cfg, bundle.test, massed_exclude=massed_exclude)


def _rows_of(bundle, cfg: dict, split: np.ndarray,
             massed_exclude: bool = True) -> np.ndarray:
    from . import horizon

    m = split & (np.asarray(bundle.panel.n_prior) > 0) & primary_mask(bundle)
    if massed_exclude:
        m = m & ~horizon.massed_mask(bundle.panel, bundle.delta,
                                     float(cfg["horizon"]["massed_minutes"]))
    return np.flatnonzero(m)


def delta_bound(bundle, cfg: dict, split: str = "val", use_cache: bool = True) -> dict:
    from . import calib, horizon

    cdir = cache_dir(cfg, f"delta_{bundle.platform}", _bundle_sig(bundle), split)
    path = cdir / "delta.json"
    if use_cache and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    split_mask = bundle.val if split == "val" else bundle.test
    rows = _rows_of(bundle, cfg, split_mask)
    rows = rows[bundle.n_bucket[rows] == 2]
    y = np.asarray(bundle.panel.y, dtype=np.float64)
    out = {"platform": bundle.platform, "split": split,
           "bucket": horizon.bucket_name(2), "n_rows": int(rows.size)}
    if rows.size == 0:
        lo, hi = [float(x) for x in cfg["eval"]["delta_bounds"]]
        out.update({"delta": lo, "nll_bkt_f": None, "nll_seq_cov": None,
                    "gap": None, "raw_delta": None, "clip": [lo, hi],
                    "clipped": True, "note": "该切分无 N3 行，取夹取下界"})
    else:
        nll_b = calib.nll(y[rows], baseline_preds(bundle, cfg, ("BKT-f",),
                                                  use_cache=use_cache)["BKT-f"][rows])
        nll_s = calib.nll(y[rows], seq_preds(bundle, cfg, ("seq-cov",),
                                             use_cache=use_cache)["seq-cov"][rows])
        lo, hi = [float(x) for x in cfg["eval"]["delta_bounds"]]
        raw = 0.2 * (nll_b - nll_s)
        out.update({"delta": float(np.clip(raw, lo, hi)),
                    "nll_bkt_f": float(nll_b), "nll_seq_cov": float(nll_s),
                    "gap": float(nll_b - nll_s), "raw_delta": float(raw),
                    "clip": [lo, hi], "clipped": bool(raw < lo or raw > hi)})
    if use_cache:
        path.write_text(json.dumps(jsonable(out), ensure_ascii=False, indent=2),
                        encoding="utf-8")
    return out


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def all_preds(
    bundle, cfg: dict, include_base: bool = True, include_seq: bool = True,
    use_cache: bool = True,
) -> dict:
    ra = fit_ra_kt(bundle, cfg, use_cache=use_cache)
    parts = calibrate_parts(ra["parts"], bundle, cfg)
    preds = {"PGKT": parts["p"]}
    temps = {"PGKT": float(parts["T"])}
    if include_base:
        for k, v in baseline_preds(bundle, cfg, use_cache=use_cache).items():
            preds[k] = v
    if include_seq:
        names = ("DKT", "SAKT", "seq-cov", "seq-cov-g")
        for k, v in seq_preds(bundle, cfg, names, state=ra["state"],
                              use_cache=use_cache).items():
            preds[k] = v
    rest = {k: v for k, v in preds.items() if k != "PGKT"}
    if rest:
        cal, t = temperature_for(rest, bundle, cfg)
        preds.update(cal)
        temps.update(t)
    return {"bundle": bundle, "state": ra["state"], "parts": parts,
            "preds": preds, "temps": temps}


def save_json(name: str, payload: dict) -> Path:
    p = C.results_dir() / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(jsonable(payload), ensure_ascii=False, indent=2),
                 encoding="utf-8")
    LOG.info("结果 -> %s", p)
    return p
