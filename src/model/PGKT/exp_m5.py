# M5 decomposition and practice attribution: Shapley self-check, stability, incremental R2, partial correlation, drop-one.

from __future__ import annotations

import argparse

import numpy as np

from . import audit, config, data, horizon, pipeline, probe


def occlusion_compare(parts: dict, bundle, rows: np.ndarray, state: dict | None = None,
                      n_sample: int = 400, seed: int = 0) -> dict:
    from . import calib, curves

    rows = np.asarray(rows)
    if rows.size > n_sample:
        rows = np.random.default_rng(seed).choice(rows, n_sample, replace=False)

    out: dict = {"n_sample": int(rows.size), "drop_mean_abs_dp": {}}
    T = float(np.ravel(parts.get("T", 1.0))[0]) if "T" in parts else 1.0
    z = np.asarray(parts["logit"], dtype=np.float64)[rows] / T
    ok = np.isfinite(z)
    p = calib.sigmoid(z)
    cols = {"a": parts["a"], "b": parts["b"], "g": parts["g"], "r": parts["r"]}
    for name, c in cols.items():
        c = np.asarray(c, dtype=np.float64)[rows] / T
        m = ok & np.isfinite(c)
        out["drop_mean_abs_dp"][name] = (
            float(np.mean(np.abs(calib.sigmoid(z[m] - c[m]) - p[m]))) if m.any() else float("nan")
        )

    if state is not None:
        ref = curves.predict_parts(state, bundle)
        for name in ("a", "b", "g", "term"):
            d = np.abs(np.asarray(parts[name], dtype=np.float64)[rows]
                       - np.asarray(ref[name], dtype=np.float64)[rows])
            out[f"max_abs_err_{name}"] = float(np.nanmax(d)) if d.size else float("nan")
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
    got = pipeline.all_preds(bundle, cfg, include_base=False, include_seq=False,
                             use_cache=not args.no_cache)
    parts = got["parts"]
    rows = pipeline.eval_rows(bundle, cfg)
    y = np.asarray(bundle.panel.y, dtype=np.float64)

    selfcheck = probe.shapley_selfcheck(parts)
    stab = probe.decomposition_stability(parts, bundle, cfg)
    extra = probe._seq_extra(bundle.panel)
    p1 = probe.incremental_r2(parts["r"], bundle, cfg, target="delta", extra=extra)
    p2 = probe.incremental_r2(parts["r"], bundle, cfg, target="n", extra=extra)
    pc1 = probe.partial_corr(parts["r"], bundle, target="delta",
                             row_mask=np.isfinite(parts["r"]), extra=extra)
    pc2 = probe.partial_corr(parts["r"], bundle, target="n",
                             row_mask=np.isfinite(parts["r"]), extra=extra)
    drop = probe.drop_one({k: v[rows] for k, v in parts.items()
                           if isinstance(v, np.ndarray) and v.ndim == 1},
                          y[rows], bundle.n_bucket[rows],
                          temperature=float(parts.get("T", 1.0)))
    occ = occlusion_compare(parts, bundle, rows, state=got["state"],
                            seed=int(cfg["data"]["seed"]))
    wf = audit.waterfall(got["state"], bundle, rows[:50], parts=parts)

    payload = {
        "platform": args.platform,
        "bundle": bundle.summary(),
        "selfcheck": selfcheck,
        "stability": stab,
        "probe_delta": p1,
        "probe_n": p2,
        "partial_delta": pc1,
        "partial_n": pc2,
        "drop_one": drop,
        "occlusion": occ,
        "waterfall": wf,
    }
    pipeline.save_json(f"exp_m5_{args.platform}{'_smoke' if args.smoke else ''}.json", payload)

    print(f"[M5] {args.platform}: 自检 max|Σφ−logit|={selfcheck['max_abs_err']:.2e}；"
          f"探测 ΔR²(logΔ)={p1['delta_r2']:+.4f}, ΔR²(n)={p2['delta_r2']:+.4f}；"
          f"排序一致率 {stab.get('rank_consistency', float('nan')):.2f}")
    n3 = [r for r in drop if r["bucket"] == 2]
    if n3:
        r = n3[0]
        print(f"  N3（4–10 次）：去掉残差 ΔNLL={r['dnll_no_residual']:+.4f}，"
              f"去掉结构核 ΔNLL={r['dnll_no_core']:+.4f}（{horizon.bucket_name(2)}）")
    return payload


if __name__ == "__main__":
    main()
