# M3 gain-curve identifiability: profile intervals, n90 support/extrapolation, concavity, GCE, deployment records.

from __future__ import annotations

import argparse

import numpy as np

from . import audit, config, curves, data, ident, pipeline


def _n90_from_alpha(alpha: float, beta: float) -> float:
    return float(np.power(np.log(10.0) / max(float(alpha), 1e-12),
                          1.0 / max(float(beta), 1e-6)))


def _n90_for_deploy(rec: dict, alpha: float, beta: float
                    ) -> tuple[float | None, float | None]:
    status = rec.get("status")
    support = rec.get("n_support")
    lower = rec.get("n90_lower")
    if status == "too_few_rows" or alpha is None:
        return None, lower
    n90 = _n90_from_alpha(alpha, beta)
    if status == "extrap" or rec.get("alpha_flat"):
        return None, lower
    if support is not None and n90 > float(support):
        return None, float(support)
    return n90, None


def build_deploy(names: list[str], courses: list[str], prof: dict,
                 ginf_state: np.ndarray, alpha_state: np.ndarray,
                 beta_state: np.ndarray, gce_cells: dict) -> list[dict]:
    out = []
    for k in range(len(names)):
        rec = prof.get(k, {})
        cell = gce_cells.get(k, {})
        beta = float(rec["beta"]) if rec.get("beta") is not None else float(beta_state[k])
        if rec.get("g_inf") is not None and rec.get("alpha") is not None:
            g_inf, alpha = float(rec["g_inf"]), float(rec["alpha"])
            source = "profile_mle"
        else:
            g_inf, alpha = float(ginf_state[k]), float(alpha_state[k])
            source = "state_shrunk"
        n90, n90_lower = _n90_for_deploy(rec, alpha, beta)
        g1 = g_inf * float(curves.s_of_n(np.array([1.0]), np.array([alpha]),
                                         np.array([beta]))[0])
        out.append({
            "knowledge_node_id": names[k],
            "kc_index": k,
            "course": courses[k],
            "param_source": source,
            "g_inf": g_inf,
            "g_inf_lo": rec.get("g_inf_lo"),
            "g_inf_hi": rec.get("g_inf_hi"),
            "alpha": alpha,
            "alpha_lo": rec.get("alpha_lo"),
            "alpha_hi": rec.get("alpha_hi"),
            "beta": beta,
            "G1": g1,
            "n90": n90,
            "n90_lower": n90_lower,
            "gce": cell.get("gce"),
            "n_grids": int(cell.get("n_cells", 0)),
            "covered_ratio": cell.get("cell_coverage"),
        })
    return out


def _fixed_form_gce(bundle, cfg: dict, state: dict) -> dict:
    from ..core import forms as F

    panel = bundle.panel
    kc_all = np.asarray(panel.kc)
    out = {}
    rows = pipeline.eval_rows(bundle, cfg)
    for form in F.FORMS:
        contrib = np.zeros(len(panel))
        fitted_mask = np.zeros(len(panel), dtype=bool)
        fitted = 0
        for k in np.unique(kc_all):
            m = kc_all == k
            tr = m & bundle.train & (np.asarray(panel.n_prior) > 0)
            if int(tr.sum()) < int(cfg["baselines"]["min_train_rows"]):
                continue
            try:
                fit = F.fit(panel.subset(tr), form, max_rows=5000,
                            seed=int(cfg["data"]["seed"]))
            except Exception:
                continue
            beta = np.asarray(fit["law"], dtype=np.float64)
            if beta.size == 0:
                continue
            contrib[m] = F.design_law(panel.subset(m), form) @ beta
            fitted_mask[m] = True
            fitted += 1
        if fitted == 0:
            continue
        rr = rows[fitted_mask[rows]]
        rec = audit.gce_generic(contrib, bundle, cfg, rows=rr,
                                offsets=curves.offset_terms(state, panel),
                                with_noise=False)
        out[form.name] = {k: v for k, v in rec.items() if k != "per_kc"}
        out[form.name]["n_kc_fitted"] = int(fitted)
    return out


def _param_semantics(state: dict, bundle, cfg: dict) -> dict:
    from . import baselines

    n90 = curves.n90(state, np.arange(len(bundle.names)))
    kc = np.asarray(bundle.panel.kc)
    diff = np.array([float(np.mean(np.asarray(bundle.panel.i_diff)[kc == k])) if (kc == k).any()
                     else np.nan for k in range(len(bundle.names))])
    ok = np.isfinite(diff) & np.isfinite(n90)
    out = {
        "rho_n90_vs_difficulty": float(ident._spearman(n90[ok], diff[ok])),
        "n_kc": int(ok.sum()),
    }

    try:
        das = baselines.das3h(bundle, cfg)
    except Exception:
        return out
    per_kc = das.get("per_kc", {})
    recent = np.full(len(bundle.names), np.nan)
    for k, coef in per_kc.items():
        recent[int(k)] = baselines.das_success_score(coef, cfg)
    ok2 = np.isfinite(recent) & np.isfinite(n90)
    out["rho_n90_vs_das3h_recent_success"] = float(ident._spearman(n90[ok2], recent[ok2]))
    out["n_kc_das3h"] = int(ok2.sum())
    return out


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="ednet", choices=list(data.PLATFORMS))
    ap.add_argument("--half-split", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    cfg = config.load()
    if args.smoke:
        cfg = data.smoke_cfg(cfg)
    bundle = data.build_bundle(args.platform, cfg)
    got = pipeline.all_preds(bundle, cfg, include_base=False, include_seq=False,
                             use_cache=not args.no_cache)
    state = got["state"]

    prof = ident.profile_all(state, bundle, cfg)
    statuses = [v.get("status", "unfitted") for v in prof.values()]
    ident_rows = [v for v in prof.values() if v.get("status") == "identifiable"]
    stats = {
        "n_kc": len(prof),
        "share_identifiable": float(np.mean([s == "identifiable" for s in statuses])),
        "share_extrap": float(np.mean([s == "extrap" for s in statuses])),
        "share_boundary": float(np.mean([s == "boundary" for s in statuses])),
        "share_g_unreliable": float(np.mean([s == "g_unreliable" for s in statuses])),
        "share_too_few_rows": float(np.mean([s == "too_few_rows" for s in statuses])),
        "share_alpha_flat": float(np.mean([bool(v.get("alpha_flat", False))
                                           for v in prof.values()])),
        "g_inf_median": float(np.median([v["g_inf"] for v in ident_rows]))
        if ident_rows else float("nan"),
        "alpha_median": float(np.median([v["alpha"] for v in ident_rows]))
        if ident_rows else float("nan"),
        "n90_median": float(np.median([v["n90"] for v in ident_rows]))
        if ident_rows else float("nan"),
        "n90_extrap_share": float(np.mean([s == "extrap" for s in statuses])),
        "at_edge_share": float(np.mean([bool(v.get("alpha_at_edge", False))
                                       for v in prof.values()])),
    }

    mono = ident.monotonic_share(state, bundle, cfg)
    gce_ra = audit.gce_by_kc(state, bundle, cfg)
    gce_fixed = _fixed_form_gce(bundle, cfg, state)
    sem = _param_semantics(state, bundle, cfg)

    half = {"skipped": True}
    if args.half_split:
        rf = got["state"].get("r_fixed")
        half = ident.half_split(
            lambda m: curves.fit_structure(bundle, cfg, row_mask=m, r_fixed=rf), bundle, cfg
        )

    ginf = curves.gain_upper(state)
    a_all, b_all = curves.shapes_of(state)
    deploy = build_deploy(
        bundle.names,
        [bundle.course_names[int(bundle.course_of[k])] for k in range(len(bundle.names))],
        prof, ginf, a_all, b_all, gce_ra["per_kc"])

    payload = {
        "platform": args.platform,
        "bundle": bundle.summary(),
        "identifiability": stats,
        "monotonicity": mono,
        "gce": {"ra_kt": {k: v for k, v in gce_ra.items() if k != "per_kc"},
                "fixed_form": gce_fixed},
        "param_semantics": sem,
        "half_split": half,
        "profile": {int(k): v for k, v in prof.items()},
    }
    suffix = "_smoke" if args.smoke else ""
    pipeline.save_json(f"exp_m3_{args.platform}{suffix}.json", payload)
    pipeline.save_json(f"curves_{args.platform}{suffix}.json",
                       audit.gain_table(state, cfg, profile=prof))
    pipeline.save_json(f"deploy_{args.platform}{suffix}.json",
                       {"platform": args.platform, "param_caliber": "profile_mle",
                        "records": deploy})
    print(f"[M3] {args.platform}: 可辨识 {stats['share_identifiable']:.2f}，"
          f"外推 {stats['share_extrap']:.2f}，边界 {stats['share_boundary']:.2f}，"
          f"g不可靠 {stats['share_g_unreliable']:.2f}，"
          f"行数不足 {stats['share_too_few_rows']:.2f}，"
          f"单调四项同时成立 {mono['share_all_four']:.2f}")
    floor = gce_ra.get("gce_noise")
    if floor is not None:
        print(f"     GCE {gce_ra['median_gce']:.4f} vs 噪声基线 {floor:.4f}"
              f"（增量 {gce_ra['gce_excess']:+.4f}，比值 {gce_ra['gce_noise_ratio']:.2f}，"
              f"{gce_ra['verdict']}；符号一致 {gce_ra['sign_consistency']:.2f}）")
    else:
        print(f"     GCE(RA) {gce_ra['median_gce']:.4f}（噪声基线不可算，"
              f"{gce_ra.get('noise', {}).get('reason', 'n/a')}）")
    return payload


if __name__ == "__main__":
    main()
