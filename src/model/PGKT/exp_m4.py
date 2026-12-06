# M4 calibration: reliability diagram, calibration slope, per-bucket ECE paired comparison, isotonic recheck.

from __future__ import annotations

import argparse

import numpy as np

from . import calib, config, data, horizon, pipeline


def reliability_bins(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    y = np.asarray(y, dtype=np.float64)
    p = calib.clip(p)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.any():
            out.append({"bin": b, "n": int(m.sum()),
                        "mean_p": float(p[m].mean()), "mean_y": float(y[m].mean()),
                        "lo": float(edges[b]), "hi": float(edges[b + 1])})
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
    preds = pipeline.all_preds(bundle, cfg, use_cache=not args.no_cache)["preds"]

    rows = pipeline.eval_rows(bundle, cfg)
    y = np.asarray(bundle.panel.y, dtype=np.float64)[rows]
    bucket = bundle.n_bucket[rows]
    bins = int(cfg["eval"]["ece_bins"])

    curves_rows, c1b = [], []
    ra = preds["PGKT"]
    for b in range(4):
        m = bucket == b
        if m.sum() < 200:
            continue
        slope, intercept = calib.slope_intercept(y[m], ra[rows][m])
        curves_rows.append({"bucket": int(b), "model": "PGKT",
                            "reliability": reliability_bins(y[m], ra[rows][m], bins),
                            "slope": slope, "intercept": intercept})
        for name, p in preds.items():
            if name == "PGKT":
                continue
            mm = m & np.isfinite(p[rows])
            if mm.sum() < 200:
                continue
            d = calib.ece_delta_ci(y[mm], ra[rows][mm], p[rows][mm],
                                   calib.block_ids(bundle.panel, rows[mm]), bins=bins,
                                   n_boot=max(200, int(cfg["eval"]["n_boot"]) // 8),
                                   seed=int(cfg["data"]["seed"]))
            c1b.append({"bucket": int(b), "model": name, **d})

    iso = {}
    y_all = np.asarray(bundle.panel.y, dtype=np.float64)
    for name in ("PGKT", "seq-cov", "BKT-f"):
        if name not in preds:
            continue
        mv = bundle.val & np.isfinite(preds[name])
        if mv.sum() < 200:
            continue
        p_iso = calib.isotonic_recal(y_all[mv], preds[name][mv], preds[name][rows])
        iso[name] = calib.metrics(y, p_iso, bins=bins)

    n_pass = sum(1 for r in c1b if r["hi"] <= 0)
    summary = {
        "n_comparisons": len(c1b),
        "n_ra_not_worse": n_pass,
        "share_ra_not_worse": float(n_pass / max(len(c1b), 1)),
        "per_bucket_all_better": {
            horizon.bucket_name(b): bool(all(r["hi"] <= 0 for r in c1b if r["bucket"] == b))
            for b in range(4) if any(r["bucket"] == b for r in c1b)
        },
    }

    payload = {"platform": args.platform, "bundle": bundle.summary(),
               "reliability": curves_rows, "c1b_paired": c1b,
               "isotonic": iso, "summary": summary, "eval_rows": int(rows.size)}
    pipeline.save_json(f"exp_m4_{args.platform}{'_smoke' if args.smoke else ''}.json", payload)
    print(f"[M4] {args.platform}: ECE 不劣于对照的比例 {summary['share_ra_not_worse']:.2f}"
          f"（{n_pass}/{len(c1b)}）")
    return payload


if __name__ == "__main__":
    main()
