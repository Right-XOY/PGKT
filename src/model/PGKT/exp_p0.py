# P0: gain-boundary diagnostics (P0a), gain-channel validity (P0c), negative time-side readings.

from __future__ import annotations

import argparse

import numpy as np

from . import config, curves, data, diagnostics, pipeline


def p0a(bundle, cfg: dict, state: dict) -> dict:
    ginf = curves.gain_upper(state)
    alpha, beta = curves.shapes_of(state)
    a_lo, a_hi = curves.alpha_bounds(cfg)
    return {
        "history": state.get("history", []),
        "g_inf_median": float(np.median(ginf)),
        "g_inf_q25": float(np.quantile(ginf, 0.25)),
        "g_inf_q75": float(np.quantile(ginf, 0.75)),
        "share_g_at_lower": float(np.mean(ginf <= curves.G_BOUNDS[0] * 1.01)),
        "share_g_at_upper": float(np.mean(ginf >= curves.G_BOUNDS[1] * 0.99)),
        "alpha_median": float(np.median(alpha)),
        "share_alpha_at_lower": float(np.mean(alpha <= a_lo * 1.01)),
        "share_alpha_at_upper": float(np.mean(alpha >= a_hi * 0.99)),
        "beta_median": float(np.median(beta)),
        "n_train_users": int(state.get("n_train_users", 0)),
        "n_rows": int(state.get("n_rows", 0)),
    }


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

    ra = pipeline.fit_ra_kt(bundle, cfg, use_cache=not args.no_cache)
    state, parts = ra["state"], ra["parts"]
    a = p0a(bundle, cfg, state)
    a3 = pipeline.joint_parts(bundle, cfg, state, use_core=True, use_res=False)
    dinfo = pipeline.delta_bound(bundle, cfg, use_cache=not args.no_cache)
    c = diagnostics.p0c(state, bundle, cfg,
                        parts=pipeline.calibrate_parts(parts, bundle, cfg), a3_parts=a3,
                        delta=float(dinfo["delta"]))
    neg = diagnostics.negative_evidence(bundle, cfg)

    payload = {
        "platform": args.platform,
        "config": cfg,
        "bundle": bundle.summary(),
        "p0a_boundary": a,
        "p0c_channel": c,
        "delta_bound": dinfo,
        "negative": neg,
    }
    suffix = "_smoke" if args.smoke else ""
    pipeline.save_json(f"p0_{args.platform}{suffix}.json", payload)
    pipeline.save_json(f"negative_{args.platform}{suffix}.json", neg)
    print(f"[P0] {args.platform}: P0c {c['outcome']}（T1={c['T1_gain_share_n3']:.3f}, "
          f"T3 ΔNLL[S2]={c['T3_dnll_A3_minus_A1_n3']:+.4f} "
          f"[S1-only]={c['T3_s1_only_dnll_A3_minus_A1_n3']:+.4f}, "
          f"δ={c['T3_delta']:.4f}({c['T3_delta_source']}), "
          f"T4={c['T4_at_bound_share']:.2f}）")
    return payload


if __name__ == "__main__":
    main()
