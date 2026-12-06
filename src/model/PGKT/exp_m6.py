# M6 gain transfer: C3a adjacent-bucket gain, C3b cold-start groups, C3c interval coverage.

from __future__ import annotations

import argparse

import numpy as np

from . import audit, calib, config, curves, data, horizon, pipeline


def _bucket_gain(bundle, state: dict, cfg: dict, rows: np.ndarray) -> list[dict]:
    panel = bundle.panel
    y = np.asarray(panel.y, dtype=np.float64)
    n = np.asarray(panel.n_prior, dtype=np.float64)
    kc = np.asarray(panel.kc, dtype=np.int64)
    nb = horizon.bucket_of_n(n)
    a, b = curves.offset_terms(state, panel)
    g = curves.core_terms(state, kc, n)["g"]
    min_cell = int(cfg["eval"]["min_cell_rows"])
    out = []
    for bi in range(4):
        emp, pred, dev = [], [], []
        for k in np.unique(kc[rows]):
            m = rows & (kc == k) & (nb == bi)
            if m.sum() < min_cell:
                continue
            rate = (y[m].sum() + 0.5) / (m.sum() + 1.0)
            base = float(np.mean(a[m] + b[m]))
            k_emp = float(calib.logit(np.array([rate]))[0]) - base
            k_pred = float(np.mean(g[m]))
            emp.append(k_emp)
            pred.append(k_pred)
            dev.append((calib.sigmoid(np.array([base + k_pred]))[0]
                        - calib.sigmoid(np.array([base + k_emp]))[0]) * 100.0)
        rec = {"bucket": int(bi), "bucket_name": horizon.bucket_name(bi),
               "n_cells": len(emp), "n_rows": int((rows & (nb == bi)).sum())}
        if emp:
            emp_a, pred_a, dev_a = np.asarray(emp), np.asarray(pred), np.asarray(dev)
            rec.update({
                "mean_dev_pp": float(np.mean(dev_a)),
                "mean_abs_dev_pp": float(np.mean(np.abs(dev_a))),
                "cal_slope": _slope(emp_a, pred_a),
                "lam_emp_mean": float(np.mean(emp_a)),
                "lam_pred_mean": float(np.mean(pred_a)),
            })
        out.append(rec)
    return out


def _slope(y: np.ndarray, x: np.ndarray) -> float:
    if y.size < 5 or np.std(x) < 1e-9:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def _alpha_sensitivity(state: dict, bundle, cfg: dict, rows: np.ndarray) -> dict:
    base = pipeline.calibrate_parts(curves.predict_parts(state, bundle), bundle, cfg)["p"]
    n90_0 = curves.n90(state, np.arange(len(bundle.names)))
    out = {"n_rows": int(rows.size), "base_mean_p": float(np.mean(base[rows]))}
    for tag, mult in (("up20", 1.2), ("down20", 0.8)):
        st = dict(state)
        st["alpha_raw"] = np.asarray(state["alpha_raw"], dtype=np.float64) + np.log(mult)
        p = pipeline.calibrate_parts(curves.predict_parts(st, bundle), bundle, cfg)["p"]
        n90_1 = curves.n90(st, np.arange(len(bundle.names)))
        ratio = n90_1 / np.maximum(n90_0, 1e-12)
        out[tag] = {
            "mean_p": float(np.mean(p[rows])),
            "shift_pp": float((np.mean(p[rows]) - np.mean(base[rows])) * 100.0),
            "n90_median_ratio": float(np.nanmedian(ratio)),
        }
    return out


def _baseline_gain_dev(bundle, cfg: dict, state: dict, preds: dict[str, np.ndarray],
                       name: str, rows: np.ndarray,
                       keep_cells: dict[int, set[int]]) -> dict:
    panel = bundle.panel
    a, b = curves.offset_terms(state, panel)
    p = np.asarray(preds[name], dtype=np.float64)
    ok = np.isfinite(p)
    contrib = np.zeros(len(panel), dtype=np.float64)
    contrib[ok] = calib.logit(p[ok]) - (a + b)[ok]
    rec = audit.gain_increment_deviation(
        bundle, cfg, contrib, rows[ok[rows]], offsets=(a, b),
        keep_cells=keep_cells, with_noise=False,
    )
    return {k: rec.get(k) for k in ("n_pairs", "mean_dev_logit", "mean_abs_dev_logit",
                                    "mean_abs_dev_pp", "sign_consistency")}


def _cold_groups(bundle, state: dict, cfg: dict) -> dict:
    panel = bundle.panel
    n = np.asarray(panel.n_prior, dtype=np.float64)
    ev_pos = np.asarray(panel.event_pos)
    user = np.asarray(panel.user)
    y = np.asarray(panel.y, dtype=np.float64)
    p = pipeline.calibrate_parts(curves.predict_parts(state, bundle), bundle, cfg)["p"]
    cold = bundle.test & pipeline.primary_mask(bundle) & (n <= 0)
    groups = {
        "all": cold,
        "with_history": cold & (ev_pos > 0),
        "no_history": cold & (ev_pos == 0),
    }
    out = {"unit": "n=0 行", "judged": False,
           "split_rule": "with_history = 该用户在预测时刻之前已有作答；no_history = 用户首条事件"}
    for name, m in groups.items():
        rec = {"n_rows": int(m.sum()), "n_users": int(np.unique(user[m]).size)}
        if m.sum() >= 30:
            rec.update({
                "empirical": float(y[m].mean()),
                "predicted": float(p[m].mean()),
                "dev_pp": float((p[m].mean() - y[m].mean()) * 100.0),
            })
        out[name] = rec
    return out


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="ednet", choices=list(data.PLATFORMS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    cfg = config.load()
    if args.smoke:
        cfg = data.smoke_cfg(cfg)
    bundle = data.build_bundle(args.platform, cfg)
    state = pipeline.all_preds(bundle, cfg, include_base=False, include_seq=False,
                               use_cache=not args.no_cache)["state"]

    panel = bundle.panel
    rows = pipeline.eval_rows(bundle, cfg)
    rows_bool = np.zeros(len(panel), dtype=bool)
    rows_bool[rows] = True
    n = np.asarray(panel.n_prior, dtype=np.float64)
    few = rows_bool & horizon.few_shot_mask(n)

    a, b = curves.offset_terms(state, panel)
    c3a = audit.gain_increment_deviation(
        bundle, cfg, curves.core_terms(state, np.asarray(panel.kc), n)["g"], rows,
        offsets=(a, b), seed=int(cfg["data"]["seed"]),
    )
    judged = args.platform != "ednet"
    c3a["judged"] = judged
    if not c3a.get("skipped"):
        raw = pipeline.baseline_preds(bundle, cfg, ("BKT-f", "PFA"),
                                      use_cache=not args.no_cache)
        bet, _ = pipeline.temperature_for(raw, bundle, cfg)
        keep = {int(p["kc"]): set() for p in c3a["pairs"]}
        for p in c3a["pairs"]:
            keep[int(p["kc"])].add(int(p["from_bucket"]))
            keep[int(p["kc"])].add(int(p["to_bucket"]))
        c3a["benchmarks"] = {
            name: _baseline_gain_dev(bundle, cfg, state, bet, name, rows, keep)
            for name in bet
        }
        comp = [v["mean_abs_dev_logit"] for v in c3a["benchmarks"].values()
                if v.get("mean_abs_dev_logit") is not None]
        c3a["baseline_floor"] = float(min(comp)) if comp else None
        c3a["vs_baselines"] = bool(comp and c3a["mean_abs_dev_logit"] <= min(comp))
        c3a["c3a_pass"] = bool(c3a.get("vs_noise", False) or c3a["vs_baselines"])
        c3a["criterion"] = ("|d|/e≤1（同一格集合的噪声基线），或 |d| 不超过 BKT-f / PFA "
                            "同口径隐含增益的绝对偏差")

    c3b = _cold_groups(bundle, state, cfg)

    cov = audit.coverage_band(state, bundle, cfg, seed=int(cfg["data"]["seed"]))
    if not cov.get("skipped"):
        cov["judged"] = judged
        cov["verdict"] = bool(0.70 <= cov["coverage"] <= 0.90)

    full_tbl = _bucket_gain(bundle, state, cfg, rows_bool)
    few_tbl = _bucket_gain(bundle, state, cfg, few)
    sens = _alpha_sensitivity(state, bundle, cfg, rows)

    payload = {
        "platform": args.platform,
        "bundle": bundle.summary(),
        "c3a": c3a,
        "c3b": c3b,
        "c3c": cov,
        "level_reference": {"judged": False, "full_event": full_tbl, "few_shot": few_tbl},
        "alpha_sensitivity": sens,
    }
    pipeline.save_json(f"exp_m6_{args.platform}{'_smoke' if args.smoke else ''}.json", payload)

    def _mark(ok: bool) -> str:
        if not judged:
            return "读数"
        return "通过" if ok else "未通过"

    if c3a.get("skipped"):
        msg = "C3a 无可比箱对"
    else:
        msg = (f"C3a |d|={c3a['mean_abs_dev_logit']:.3f} logit"
               f"（噪声 {c3a.get('noise_abs_full', float('nan')):.3f}，"
               f"r={c3a.get('noise_ratio', float('nan')):.2f}；"
               f"BKT-f {c3a['benchmarks']['BKT-f']['mean_abs_dev_logit']:.3f}，"
               f"PFA {c3a['benchmarks']['PFA']['mean_abs_dev_logit']:.3f}）"
               f" → {_mark(c3a['c3a_pass'])}")
    wh, nh = c3b["with_history"], c3b["no_history"]
    print(f"[M6] {args.platform}: {msg}；"
          f"C3b 有历史 n={wh['n_rows']}（{wh.get('dev_pp', float('nan')):+.2f} pp）/ "
          f"完全无历史 n={nh['n_rows']}（{nh.get('dev_pp', float('nan')):+.2f} pp）；"
          f"C3c 覆盖 {cov.get('coverage', float('nan')):.2f}"
          f"（{cov.get('n_units', 0)} 个 KC / {cov.get('n_rows', 0)} 行，"
          f"{_mark(cov.get('verdict'))}）")
    return payload


if __name__ == "__main__":
    main()
