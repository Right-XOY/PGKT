# M1 main table: four practice-count buckets x baselines, NLL / ECE / Brier / AUC with paired verdicts.

from __future__ import annotations

import argparse

import numpy as np

from . import audit, calib, config, curves, data, horizon, pipeline

MODELS = ["BKT-f", "PFA", "DAS3H", "KTM", "DKT", "seq-cov", "seq-cov-g", "PGKT"]


def _verdicts(paired: list[dict], delta: float, bucket: int = 2) -> dict:
    out = {}
    for r in paired:
        if r["bucket"] != bucket:
            continue
        hi, lo, mean = r["d_nll_hi"], r["d_nll_lo"], r["d_nll"]
        if hi <= delta:
            state = "non_inferior"
        elif lo > delta:
            state = "inferior"
        else:
            state = "undetermined"
        out[r["model"]] = {
            "dnll": mean, "lo": lo, "hi": hi,
            "state_vs_ra": state,
            "significantly_better": bool(hi < 0 and abs(mean) >= delta),
            "d_ece": r["d_ece"], "d_ece_hi": r["d_ece_hi"],
        }
    return out


def _delta_strata(bundle, cfg: dict, rows: np.ndarray, sub: dict, y: np.ndarray) -> list[dict]:
    out = []
    for db in range(4):
        m = bundle.delta_bucket[rows] == db
        if m.sum() < 200:
            continue
        for name, p in sub.items():
            mm = m & np.isfinite(p)
            if mm.sum() < 200:
                continue
            out.append({"delta_bucket": horizon.delta_bucket_name(db),
                        "model": name,
                        **calib.metrics(y[mm], p[mm], bins=int(cfg["eval"]["ece_bins"]))})
    return out


def _sensitivity_views(bundle, cfg: dict, rows: np.ndarray, sub: dict,
                       y: np.ndarray) -> dict:
    bins = int(cfg["eval"]["ece_bins"])
    ret = horizon.returner_rows(bundle.panel, bundle.delta)[rows]
    single = horizon.single_visit_rows(bundle.panel, bundle.delta)[rows]
    views = {
        "returner": {"n": int(ret.sum()), "models": {}},
        "non_returner": {"n": int((~ret).sum()), "models": {}},
        "exclude_single_visit": {"n": int((~single).sum()), "models": {}},
    }
    for tag, sel in (("returner", ret), ("non_returner", ~ret),
                     ("exclude_single_visit", ~single)):
        if sel.sum() < 200:
            continue
        for name, p in sub.items():
            mm = sel & np.isfinite(p)
            if mm.sum() < 200:
                continue
            views[tag]["models"][name] = calib.metrics(y[mm], p[mm], bins=bins)
    return views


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
    got = pipeline.all_preds(bundle, cfg, use_cache=not args.no_cache)
    preds, state = got["preds"], got["state"]

    rows = pipeline.eval_rows(bundle, cfg, massed_exclude=True)
    y = np.asarray(bundle.panel.y, dtype=np.float64)[rows]
    bucket = bundle.n_bucket[rows]
    sub = {k: v[rows] for k, v in preds.items()}

    table = calib.bucket_table(y, sub, bucket, bins=int(cfg["eval"]["ece_bins"]))
    paired = calib.paired_table(
        y, sub, "PGKT", bucket, bundle.panel, rows,
        n_boot=int(cfg["eval"]["n_boot"]), seed=int(cfg["data"]["seed"]),
    )
    delta_info = pipeline.delta_bound(bundle, cfg, use_cache=not args.no_cache)
    delta = float(delta_info["delta"])
    verdict = _verdicts(paired, delta)

    cold_rows = np.flatnonzero(bundle.test & pipeline.primary_mask(bundle)
                               & (np.asarray(bundle.panel.n_prior) == 0))
    cold_tbl = {}
    if cold_rows.size > 50:
        cold_tbl = {
            name: calib.metrics(np.asarray(bundle.panel.y)[cold_rows],
                                p[cold_rows], bins=int(cfg["eval"]["ece_bins"]))
            for name, p in preds.items()
        }

    ginf = curves.gain_upper(state)
    gce = audit.gce_by_kc(state, bundle, cfg, rows=rows)
    extra = {
        "g_inf": {
            "median": float(np.median(ginf)),
            "q25": float(np.quantile(ginf, 0.25)),
            "q75": float(np.quantile(ginf, 0.75)),
            "share_at_lower": float(np.mean(ginf <= curves.G_BOUNDS[0] * 1.01)),
            "share_at_upper": float(np.mean(ginf >= curves.G_BOUNDS[1] * 0.99)),
        },
        "gce": {k: v for k, v in gce.items() if k != "per_kc"},
        "delta_strata": _delta_strata(bundle, cfg, rows, sub, y),
        "sensitivity": _sensitivity_views(bundle, cfg, rows, sub, y),
    }

    payload = {
        "platform": args.platform,
        "config": {"smoke": args.smoke, "massed_minutes": cfg["horizon"]["massed_minutes"]},
        "bundle": bundle.summary(),
        "temps": got["temps"],
        "delta_bound": delta,
        "delta_bound_detail": delta_info,
        "table": table,
        "paired": paired,
        "verdict": verdict,
        "cold_start": {"n": int(cold_rows.size), "metrics": cold_tbl},
        "baseline_fit": pipeline.baseline_fit_info(bundle, cfg),
        "extra": extra,
        "eval_rows": int(rows.size),
    }
    suffix = "_smoke" if args.smoke else ""
    pipeline.save_json(f"exp_m1_{args.platform}{suffix}.json", payload)

    print(f"\n[{args.platform}] M1 主表（评估行 {rows.size}，δ={delta:.4f}）")
    print("bucket".ljust(10) + "".join(m.rjust(11) for m in MODELS))
    for b in range(4):
        line = f"{horizon.bucket_name(b)}({horizon.bucket_range(b)})".ljust(10)
        for m in MODELS:
            v = next((r for r in table if r["bucket"] == b and r["model"] == m), None)
            line += (f"{v['nll']:.4f}".rjust(11) if v else "-".rjust(11))
        print(line)
    print("N3（4–10 次）判读：")
    for m, v in verdict.items():
        print(f"  {m:<10} ΔNLL={v['dnll']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}] "
              f"{v['state_vs_ra']}{' / 显著更优' if v['significantly_better'] else ''}")
    return payload


if __name__ == "__main__":
    main()
