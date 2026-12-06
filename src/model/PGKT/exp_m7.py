# M7 budget replay: concave-core greedy / uniform / DAS3H marginal total empirical gain.

from __future__ import annotations

import argparse

import numpy as np

from . import audit, baselines, calib, config, curves, data, horizon, pipeline

BUDGETS = (5, 10, 20)


def _empirical_gain(bundle, state: dict, cfg: dict, rows: np.ndarray) -> dict:
    parts = curves.predict_parts(state, bundle)
    cells = audit._cell_gain(bundle, rows, parts["g"],
                             (parts["a"], parts["b"]),
                             int(cfg["eval"]["min_cell_rows"]))
    return {int(k): {int(b): v["lam_emp"] for b, v in c.items()} for k, c in cells.items()}


_SPAN_CACHE: dict[int, tuple[int, int] | None] = {}


def _score_span(n_to: int) -> tuple[int, int] | None:
    n_to = int(n_to)
    if n_to in _SPAN_CACHE:
        return _SPAN_CACHE[n_to]
    b1 = int(horizon.bucket_of_n(np.array([n_to - 1]))[0])
    b2 = int(horizon.bucket_of_n(np.array([n_to]))[0])
    if b1 < 0 or b2 < 0 or b1 == b2:
        _SPAN_CACHE[n_to] = None
    else:
        _SPAN_CACHE[n_to] = (b1, b2)
    return _SPAN_CACHE[n_to]


def _gain_of(lam_cells: dict, kc: int, n_to: int) -> float:
    sp = _score_span(n_to)
    if sp is None:
        return 0.0
    b1, b2 = sp
    c = lam_cells.get(kc, {})
    if b1 not in c or b2 not in c:
        return 0.0
    return float(c[b2] - c[b1])


def _reachable(lam_cells: dict, kc: int, n_now: int, remaining: int) -> bool:
    c = lam_cells.get(kc, {})
    if not c:
        return False
    hi = int(n_now) + int(remaining)
    for n in _boundaries():
        if n <= int(n_now):
            continue
        if n > hi:
            break
        sp = _score_span(n)
        if sp is not None and sp[0] in c and sp[1] in c:
            return True
    return False


_BOUNDARY_N: list[int] | None = None


def _boundaries() -> list[int]:
    global _BOUNDARY_N
    if _BOUNDARY_N is None:
        grid = np.arange(0, 1001)
        b = horizon.bucket_of_n(grid)
        _BOUNDARY_N = [int(x) for x in grid[1:][b[1:] != b[:-1]]]
    return _BOUNDARY_N


def _candidates(lam_cells: dict, cur: dict[int, list], remaining: int,
                allowed: set[int] | None = None) -> list[int]:
    return [k for k in cur
            if (allowed is None or k in allowed)
            and _reachable(lam_cells, k, cur[k][0], remaining)]


def _current_state(bundle) -> dict[int, dict[int, list]]:
    panel = bundle.panel
    n_kc = len(bundle.names)
    n_raw = np.asarray(panel.n_prior, dtype=np.int64)
    key = (np.asarray(panel.user, dtype=np.int64) * (n_kc + 1)
           + np.asarray(panel.kc, dtype=np.int64))
    starts, lens = curves._runs(key)
    if starts.size == 0:
        return {}
    last = starts + lens - 1
    if starts.size > 1 and not np.all(np.diff(key[starts]) > 0):
        raise AssertionError("panel 未按 (user, kc, t) 排序：同一 (u,k) 分成多个不连续段")
    if not np.array_equal(n_raw[last], np.maximum.reduceat(n_raw, starts)):
        raise AssertionError("panel 未按 (user, kc, t) 排序：同一 (u,k) 的 n_prior 段末不是最大值")
    out: dict[int, dict[int, list]] = {}
    uid = key[last] // (n_kc + 1)
    kid = key[last] % (n_kc + 1)
    for j in range(last.size):
        out.setdefault(int(uid[j]), {})[int(kid[j])] = [int(n_raw[last[j]]) + 1]
    return out


def _fwd(state: dict, k: int, n: float) -> float:
    return float(curves.forward_gain(state, np.array([k]), np.array([n]))[0])


def _fwd_batch(state: dict):
    alpha, beta = curves.shapes_of(state)
    ginf = curves.gain_upper(state)

    def fwd(kcs, ns) -> np.ndarray:
        k = np.asarray(list(kcs), dtype=np.int64)
        n = np.asarray(list(ns), dtype=np.float64)
        a, b, g = alpha[k], beta[k], ginf[k]
        return g * (curves.s_of_n(n + 1.0, a, b) - curves.s_of_n(n, a, b))

    return fwd


def _step(cur: dict[int, list], state: dict, lam_cells: dict, k: int) -> float:
    gain = _gain_of(lam_cells, k, cur[k][0] + 1)
    cur[k] = [cur[k][0] + 1]
    return gain


def _greedy_model(counts: dict[int, list], state: dict, lam_cells: dict, budget: int,
                  fwd=None, allowed: set[int] | None = None) -> float:
    cur = {k: list(v) for k, v in counts.items()}
    total = 0.0
    for step in range(int(budget)):
        kcs = _candidates(lam_cells, cur, int(budget) - step, allowed)
        if not kcs:
            break
        if fwd is None:
            score = [_fwd(state, k, cur[k][0]) for k in kcs]
        else:
            score = fwd(kcs, [cur[k][0] for k in kcs])
        total += _step(cur, state, lam_cells, kcs[int(np.argmax(score))])
    return total


def _uniform(counts: dict[int, list], state: dict, lam_cells: dict, budget: int,
             seed: int = 0, allowed: set[int] | None = None) -> float:
    cur = {k: list(v) for k, v in counts.items()}
    total = 0.0
    rng = np.random.default_rng(seed)
    for step in range(int(budget)):
        kcs = _candidates(lam_cells, cur, int(budget) - step, allowed)
        if not kcs:
            break
        total += _step(cur, state, lam_cells, kcs[int(rng.integers(0, len(kcs)))])
    return total


def _greedy_static(counts: dict[int, list], scores: dict[int, float], lam_cells: dict,
                   state: dict, budget: int, allowed: set[int] | None = None) -> float:
    cur = {k: list(v) for k, v in counts.items()}
    total = 0.0
    order = sorted([k for k in cur
                    if (allowed is None or k in allowed)
                    and np.isfinite(scores.get(k, np.nan))],
                   key=lambda x: -scores[x])
    if not order:
        return 0.0
    for t in range(int(budget)):
        cand = [k for k in order
                if _reachable(lam_cells, k, cur[k][0], int(budget) - t)]
        if not cand:
            break
        total += _step(cur, state, lam_cells, cand[t % len(cand)])
    return total


def _paired(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    d = np.asarray(a) - np.asarray(b)
    ci = calib.cluster_mean_ci(d, np.arange(d.size), n_boot=2000, seed=seed)
    mb = float(np.mean(b))
    return {"mean_a": float(np.mean(a)), "mean_b": mb,
            "diff": ci["mean"], "lo": ci["lo"], "hi": ci["hi"],
            "relative": float(ci["mean"] / mb) if mb > 1e-6 else float("nan")}


def _identifiable_set(bundle, cfg: dict, state: dict) -> tuple[set[int], dict]:
    from . import ident

    prof = ident.profile_all(state, bundle, cfg)
    kcs = {int(k) for k, v in prof.items() if v.get("status") == "identifiable"}
    stats = {
        "n_kc": int(len(prof)),
        "n_identifiable": int(len(kcs)),
        "share_identifiable": float(len(kcs) / max(len(prof), 1)),
        "criterion": "ident.profile_all status == 'identifiable'",
        "kcs": sorted(kcs),
    }
    return kcs, stats


def _condition_counts(counts: dict[int, dict[int, list]],
                      allowed: set[int] | None = None,
                      min_kc: int = 2) -> dict[int, dict[int, list]]:
    out = {}
    for uid, cur in counts.items():
        sub = cur if allowed is None else {k: v for k, v in cur.items() if k in allowed}
        if len(sub) >= int(min_kc):
            out[uid] = sub
    return out


def _replay_condition(counts: dict[int, dict[int, list]], state: dict, lam_cells: dict,
                      das_score: dict, seed0: int, fwd, allowed: set[int] | None,
                      label: str) -> dict:
    out = {}
    for B in BUDGETS:
        model, uni, d3h = [], [], []
        for uid, cur in counts.items():
            model.append(_greedy_model(cur, state, lam_cells, B, fwd=fwd,
                                       allowed=allowed))
            uni.append(_uniform(cur, state, lam_cells, B,
                                seed=seed0 + int(uid) % 100_003, allowed=allowed))
            d3h.append(_greedy_static(cur, das_score, lam_cells, state, B,
                                      allowed=allowed))
        if not model:
            continue
        model = np.asarray(model)
        uni = np.asarray(uni)
        d3h = np.asarray(d3h)
        out[str(B)] = {
            "n_users": int(model.size),
            "n_users_gain_positive": int((model > 0).sum()),
            "state_greedy_mean": float(model.mean()),
            "uniform_mean": float(uni.mean()),
            "das3h_marginal_mean": float(d3h.mean()),
            "state_vs_uniform": _paired(model, uni, int(seed0)),
            "state_vs_das3h": _paired(model, d3h, int(seed0)),
        }
        print(f"[M7:{label}] B={B}: 凹核贪心 {model.mean():.4f} vs 均匀 {uni.mean():.4f} "
              f"(Δ={out[str(B)]['state_vs_uniform']['diff']:+.4f}) vs DAS3H {d3h.mean():.4f} "
              f"(Δ={out[str(B)]['state_vs_das3h']['diff']:+.4f})")
    return out


def replay(bundle, cfg: dict, state: dict,
           ident_kcs: set[int] | None = None) -> dict:
    rows = pipeline.eval_rows(bundle, cfg)
    lam_cells = _empirical_gain(bundle, state, cfg, rows)
    users = np.unique(bundle.panel.user[bundle.test])
    test_users = set(np.asarray(users, dtype=np.int64).tolist())
    counts = {u: c for u, c in _current_state(bundle).items() if int(u) in test_users}

    das = baselines.das3h(bundle, cfg)
    das_score = {}
    for k, coef in das.get("per_kc", {}).items():
        s = baselines.das_success_score(coef, cfg)
        if np.isfinite(s):
            das_score[int(k)] = s

    if ident_kcs is None:
        ident_kcs, ident_stats = _identifiable_set(bundle, cfg, state)
    else:
        ident_kcs = {int(k) for k in ident_kcs}
        ident_stats = {
            "n_kc": int(len(bundle.names)),
            "n_identifiable": int(len(ident_kcs)),
            "share_identifiable": float(len(ident_kcs) / max(len(bundle.names), 1)),
            "criterion": "provided",
            "kcs": sorted(ident_kcs),
        }

    seed0 = int(cfg["data"]["seed"])
    fwd = _fwd_batch(state)
    conditions = {}
    for name, allowed in (("all", None), ("identifiable", ident_kcs)):
        cc = _condition_counts(counts, allowed)
        conditions[name] = {
            "n_kc_allowed": int(len(bundle.names) if allowed is None else len(allowed)),
            "n_cells": int(len(lam_cells) if allowed is None
                           else sum(1 for k in lam_cells if k in allowed)),
            "n_users": int(len(cc)),
            "budgets": _replay_condition(cc, state, lam_cells, das_score, seed0,
                                         fwd, allowed, name),
        }
    return {"conditions": conditions, "identifiable": ident_stats,
            "n_cells": len(lam_cells), "n_test_users": int(len(counts))}


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="junyi", choices=list(data.PLATFORMS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    cfg = config.load()
    if args.smoke:
        cfg = data.smoke_cfg(cfg)
    bundle = data.build_bundle(args.platform, cfg)
    state = pipeline.all_preds(bundle, cfg, include_base=False, include_seq=False,
                               use_cache=not args.no_cache)["state"]

    payload = {"platform": args.platform, "bundle": bundle.summary(),
               **replay(bundle, cfg, state),
               "concavity": audit.budget_properties(state, bundle, cfg),
               "note": "回放衡量排序正确性，不做因果解读"}
    pipeline.save_json(f"exp_m7_{args.platform}{'_smoke' if args.smoke else ''}.json", payload)
    idt = payload["identifiable"]
    users = {k: v["n_users"] for k, v in payload["conditions"].items()}
    print(f"[M7] {args.platform}: 可辨识 {idt['n_identifiable']}/{idt['n_kc']} "
          f"({idt['share_identifiable']:.1%})；两口径用户数 {users}；"
          f"凹性检查 tie={payload['concavity']['tie_share']:.3f} "
          f"strict={payload['concavity']['strict_decreasing']:.2f} "
          f"exact={payload['concavity']['greedy_exact_match']:.2f} "
          f"rank_rho={payload['concavity']['budget_rank_rho']:.2f}")
    return payload


if __name__ == "__main__":
    main()
