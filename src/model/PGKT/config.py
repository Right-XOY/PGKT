# Config: model.yaml overrides DEFAULTS; missing keys fall back to DEFAULTS.

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ... import common as C

DEFAULTS: dict = {
    "data": {
        "max_users": 30_000,
        "seed": 20261101,
        "splits": [0.7, 0.1, 0.2],
    },
    "horizon": {
        "n0_weight": 0.3,
        "massed_minutes": 10.0,
        "delta_quantiles": [0.25, 0.50, 0.75],
    },
    "curves": {
        "config": "B",
        "alpha0": 0.5,
        "beta0": 0.7,
        "g_inf0": 1.0,
        "alpha_bounds": [1e-4, 10.0],
        "hier": True,
        "hier_sd_floor": 0.05,
        "free_g": False,
    },
    "s1": {
        "outer_iters": 3,
        "max_train_rows": 4_000_000,
        "max_rows_per_kc": 60_000,
        "seed": 20261101,
        "resid_refit": True,
        "resid_level": "global",
        "resid_shrink": 1.0,
    },
    "s2": {
        "epochs": 8,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "batch_windows": 24,
        "freeze_core_epochs": 2,
        "max_train_users": 10_000,
        "max_windows_per_user": 2,
        "grad_clip": 1.0,
        "seed": 20261101,
        "core_lr_mult": 1.0,
        "cosine": True,
        "lr_min": 0.0,
    },
    "backbone": {
        "d_model": 96,
        "nhead": 4,
        "layers": 2,
        "dropout": 0.1,
        "block": 256,
        "context": 64,
        "max_seq": 320,
        "n_epochs": 8,
        "lr": 1e-3,
        "batch_windows": 24,
        "max_train_users": 10_000,
        "max_windows_per_user": 2,
        "seed": 20261101,
        "cosine": True,
        "lr_min": 0.0,
    },
    "baselines": {
        "bkt_max_len": 100,
        "bkt_max_seqs": 2000,
        "bkt_tau_grid": [0.5, 1, 2, 3, 5, 7, 14, 30, 60, 90, 180, 365, 730, 1500, 2000],
        "bkt_min_seqs": 15,
        "das_windows_days": [
            [0.0, 1.0 / 24], [1.0 / 24, 5.0 / 24], [5.0 / 24, 0.5], [0.5, 1.0],
            [1.0, 2.0], [2.0, 4.0], [4.0, 7.0], [7.0, 14.0],
            [14.0, 30.0], [30.0, 60.0], [60.0, 120.0], [120.0, 3650.0],
        ],
        "das_min_train_rows": 2_000,
        "hlr_epochs": 30,
        "hlr_lr": 0.02,
        "hlr_batch": 65_536,
        "hlr_max_train_rows": 3_000_000,
        "min_train_rows": 2_000,
    },
    "ident": {
        "alpha_grid": 25,
        "level": 0.8,
        "min_rows": 500,
        "support_q": 0.95,
        "g_width_rel_max": 2.0,
    },
    "eval": {
        "ece_bins": 10,
        "n_boot": 2000,
        "delta_bounds": [0.002, 0.0117],
        "min_cell_rows": 30,
        "gce_noise_reps": 4,
    },
    "probe": {
        "ridge_alpha": 1.0,
        "max_rows": 300_000,
        "n_boot": 200,
        "seed": 20261101,
    },
}


def _merge(base: dict, over: dict) -> dict:
    out = deepcopy(base)
    for k, v in (over or {}).items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def path() -> Path:
    return C.config_dir() / "model.yaml"


def load(overrides: dict | None = None) -> dict:
    cfg = deepcopy(DEFAULTS)
    p = path()
    if p.exists():
        import yaml

        cfg = _merge(cfg, yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg
