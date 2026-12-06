# M2 ablations A1-A10: structural core / residual channel / shrinkage / shape / budget and brute-force checks.

from __future__ import annotations

import argparse

import numpy as np

from . import audit, calib, config, curves, data, exp_m7, horizon, pipeline


def variant_parts(bundle, cfg, tag: str, base_state: dict,
                  base_parts: dict, use_cache: bool = True) -> tuple[np.ndarray, dict]:
    if tag == "A1":
        return base_parts["p"], {"note": "完整模型（配置 B，纯凹核）"}
    if tag == "A2":
        return pipeline.joint_parts(bundle, cfg, base_state, use_core=False, use_res=True)["p"], \
            {"note": "去结构核，只留 a_u+b_i+r（S2 联合训练）"}
    if tag == "A3":
        return pipeline.joint_parts(bundle, cfg, base_state, use_core=True, use_res=False)["p"], \
            {"note": "去残差通道，只留 a_u+b_i+g（S2 联合训练，r≡0）"}
    if tag == "A4":
        c = {**cfg, "curves": {**cfg["curves"], "hier": False}}
        return pipeline.joint_parts(
            bundle, c, curves.fit_structure(bundle, c, r_fixed=base_state.get("r_fixed"))
        )["p"], {"note": "去分层收缩"}
    if tag == "A5":
        c = {**cfg, "curves": {**cfg["curves"], "config": "A"}}
        return pipeline.joint_parts(
            bundle, c, curves.fit_structure(bundle, c, r_fixed=base_state.get("r_fixed"))
        )["p"], {"note": "配置 A：形状参数逐 KC"}
    if tag == "A6":
        return pipeline.joint_parts(bundle, cfg, base_state, mode="resid_plus_time")["p"], \
            {"note": "残差通道也吃 Δ 与 n"}
    if tag == "A7":
        p = pipeline.seq_preds(bundle, cfg, ("seq-cov-g",), state=base_state,
                               use_cache=use_cache)["seq-cov-g"]
        cal, _ = pipeline.temperature_for({"seq-cov-g": p}, bundle, cfg)
        return cal["seq-cov-g"], {"note": "g 换成输入特征（seq-cov-g）"}
    if tag == "A8":
        c = {**cfg, "curves": {**cfg["curves"], "free_g": True}}
        p = pipeline.joint_parts(
            bundle, c, curves.fit_structure(bundle, c, r_fixed=base_state.get("r_fixed"))
        )["p"]
        return p, {"note": "放开 g∞ 下界"}
    raise ValueError(tag)


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="ednet", choices=list(data.PLATFORMS))
    ap.add_argument("--variants", default="A1,A2,A3,A4,A5,A6,A7,A8,A9,A10")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    cfg = config.load()
    if args.smoke:
        cfg = data.smoke_cfg(cfg)
    bundle = data.build_bundle(args.platform, cfg)
    got = pipeline.all_preds(bundle, cfg, include_base=False, include_seq=False,
                             use_cache=not args.no_cache)
    base_state, base_parts = got["state"], got["parts"]

    rows = pipeline.eval_rows(bundle, cfg)
    y = np.asarray(bundle.panel.y, dtype=np.float64)[rows]
    bucket = bundle.n_bucket[rows]
    out = {}
    for tag in [t.strip() for t in args.variants.split(",") if t.strip()]:
        if tag == "A9":
            rep = exp_m7.replay(bundle, cfg, base_state)
            out[tag] = {"note": "预算回放：凹核贪心 vs 均匀 / DAS3H 边际"
                                "（全部 KC 与仅可辨识 KC 两口径）", **rep}
            for cond, block in rep["conditions"].items():
                for B, v in block["budgets"].items():
                    msg = "，".join(
                        f"vs {name} {c['relative']:+.1%}" if np.isfinite(c["relative"])
                        else f"vs {name} n/a(Δ={c['diff']:+.4f})"
                        for name, c in (("均匀", v["state_vs_uniform"]),
                                        ("DAS3H", v["state_vs_das3h"])))
                    print(f"{tag} {'预算回放[' + cond + ']':<20} B={B} {msg}")
            continue
        if tag == "A10":
            prop = audit.budget_properties(base_state, bundle, cfg)
            out[tag] = {"note": "小规模穷举校验：贪心 vs 精确最优", **prop}
            print(f"{tag} {'穷举校验':<26} tie={prop['tie_share']:.3f} "
                  f"strict={prop['strict_decreasing']:.2f} "
                  f"exact={prop['greedy_exact_match']:.2f} "
                  f"rank_rho={prop['budget_rank_rho']:.2f}")
            continue
        p, meta = variant_parts(bundle, cfg, tag, base_state, base_parts,
                                use_cache=not args.no_cache)
        rec = {**meta, **calib.metrics(y, p[rows], bins=int(cfg["eval"]["ece_bins"]))}
        per_bucket = {}
        for b in range(4):
            m = bucket == b
            if m.sum() >= 200:
                per_bucket[horizon.bucket_name(b)] = calib.metrics(
                    y[m], p[rows][m], bins=int(cfg["eval"]["ece_bins"]))
        rec["by_bucket"] = per_bucket
        out[tag] = rec
        print(f"{tag} {meta['note']:<26} NLL={rec['nll']:.4f} ECE={rec['ece']:.4f} "
              f"AUC={rec['auc']:.4f}")

    payload = {"platform": args.platform, "bundle": bundle.summary(),
               "variants": out, "eval_rows": int(rows.size)}
    pipeline.save_json(f"exp_m2_{args.platform}{'_smoke' if args.smoke else ''}.json", payload)
    return payload


if __name__ == "__main__":
    main()
