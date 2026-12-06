# Data loading: practice panel, user-exclusive 3-way split, course map, n/delta strata.

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ... import common as C
from ..core import panel as SP

LOG = C.get_logger("model.PGKT.data")

PLATFORMS = ("ednet", "junyi", "assist12")


@dataclass
class Bundle:
    platform: str
    panel: object
    names: list[str]
    course_of: np.ndarray
    course_names: list[str]
    delta: np.ndarray
    n_bucket: np.ndarray
    delta_bucket: np.ndarray
    delta_edges: np.ndarray
    role: np.ndarray
    ev_parent: np.ndarray | None = None
    calib_info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.panel)

    def mask(self, role: int) -> np.ndarray:
        return self.role == int(role)

    @property
    def train(self) -> np.ndarray:
        return self.mask(0)

    @property
    def val(self) -> np.ndarray:
        return self.mask(1)

    @property
    def test(self) -> np.ndarray:
        return self.mask(2)

    def users(self, role: int) -> np.ndarray:
        return np.unique(self.panel.user[self.mask(role)])

    def event_view(self) -> "Bundle":
        if self.ev_parent is not None:
            return self
        keep = SP.primary_event_rows(self.panel)
        return Bundle(
            platform=self.platform,
            panel=self.panel.subset(keep),
            names=self.names,
            course_of=self.course_of,
            course_names=self.course_names,
            delta=self.delta[keep],
            n_bucket=self.n_bucket[keep],
            delta_bucket=self.delta_bucket[keep],
            delta_edges=self.delta_edges,
            role=self.role[keep],
            ev_parent=np.flatnonzero(keep),
            calib_info=self.calib_info,
        )

    def summary(self) -> dict:
        from . import horizon

        d = self.delta
        ok = np.isfinite(d)
        n = np.asarray(self.panel.n_prior)
        return {
            "n_rows": int(len(self.panel)),
            "n_users": int(np.unique(self.panel.user).size),
            "n_kc": int(len(self.names)),
            "n0_rows": int((n <= 0).sum()),
            "share_train": float(self.train.mean()),
            "n_bucket_share": {
                horizon.bucket_name(i): float((self.n_bucket == i).mean()) for i in range(4)
            },
            "delta_bucket_share_among_n_pos": {
                horizon.delta_bucket_name(i): float((self.delta_bucket[ok] == i).mean())
                for i in range(4)
            },
            "delta_edges_days": np.asarray(self.delta_edges, dtype=np.float64).tolist(),
            "median_gap_min": float(np.median(d[ok])) if ok.any() else float("nan"),
            "y_rate": float(np.mean(self.panel.y)),
            "calibration": dict(self.calib_info),
        }


def load_panel(platform: str, cfg: dict, max_users: int | None = None):
    from ..core.loaders import load_panel as _load

    mu = int(max_users if max_users is not None else cfg["data"]["max_users"])
    panel, names = _load(platform, mu, min_n_prior=0)
    LOG.info("%s：面板 %d 行 / %d 用户 / %d 个 KC",
             platform, len(panel), np.unique(panel.user).size, len(names))
    return panel, names


def course_map(platform: str, names: list[str]) -> tuple[np.ndarray, list[str]]:
    n = len(names)
    if platform != "junyi":
        return np.zeros(n, dtype=np.int32), ["all"]

    import polars as pl

    nodes = pl.read_parquet(C.GRAPH_DIR / "junyi_nodes.parquet")
    area_of: dict[str, str] = {}
    for name, parent, ntype in zip(
        nodes["name"].to_list(), nodes["parent_id"].to_list(), nodes["node_type"].to_list()
    ):
        if ntype == "topic" and parent and parent != "area:N/A":
            area_of[str(name)] = str(parent).replace("area:", "")

    courses = sorted({area_of.get(nm, "unknown") for nm in names})
    pos = {c: i for i, c in enumerate(courses)}
    out = np.array([pos[area_of.get(nm, "unknown")] for nm in names], dtype=np.int32)
    return out, courses


def role_of_rows(panel, cfg: dict) -> np.ndarray:
    users = np.unique(panel.user)
    rng = np.random.default_rng(int(cfg["data"]["seed"]))
    users = users.copy()
    rng.shuffle(users)
    fr = [float(x) for x in cfg["data"]["splits"]]
    s = sum(fr)
    fr = [x / s for x in fr]
    n_tr = max(1, int(round(len(users) * fr[0])))
    n_va = max(1, int(round(len(users) * fr[1]))) if len(users) > 3 else 0
    role_user = np.zeros(users.size, dtype=np.int8)
    role_user[n_tr:n_tr + n_va] = 1
    role_user[n_tr + n_va:] = 2
    lut = np.zeros(int(users.max()) + 1, dtype=np.int8)
    lut[users] = role_user
    return lut[panel.user]


def zero_practice_calibration(panel, train_mask: np.ndarray) -> tuple[object, dict]:
    cold = SP.cold_event_rows(panel)
    n = len(panel)
    info = {
        "rule": "zero_practice_events",
        "cold_rows": int(cold.sum()),
        "cold_row_share": float(cold.mean()) if n else 0.0,
        "applied": False,
    }
    if not cold.any():
        LOG.warning("零练习事件为空（面板可能以 min_n_prior>0 构造），回退全历史口径")
        return SP.with_train_i_diff(panel, train_mask), info

    out = SP.with_train_i_diff(panel, train_mask, row_mask=cold)
    out = replace(out, u_ability=SP.cold_ability(out))

    tr = np.asarray(train_mask, dtype=bool)
    pool_rows = tr & cold
    item = np.asarray(panel.item)
    items_all = np.unique(item)
    items_pool = np.unique(item[pool_rows]) if pool_rows.any() else np.zeros(0, dtype=item.dtype)
    info["train_pool_rows"] = int(pool_rows.sum())
    info["item_cold_cover_share"] = float(items_pool.size / max(items_all.size, 1))
    info["n_items"] = int(items_all.size)
    info["u_ability_mean"] = float(np.mean(out.u_ability[cold]))
    info["u_ability_old_mean"] = float(np.mean(panel.u_ability[cold]))
    info["applied"] = True
    LOG.info("零练习定标：%d 行（%.1f%%），题目零练习覆盖 %.1f%%，能力均值 %.3f -> %.3f",
             info["cold_rows"], 100.0 * info["cold_row_share"],
             100.0 * info["item_cold_cover_share"],
             info["u_ability_old_mean"], info["u_ability_mean"])
    return out, info


def build_bundle(
    platform: str,
    cfg: dict,
    view: str = "1n",
    max_users: int | None = None,
) -> Bundle:
    from . import horizon

    panel, names = load_panel(platform, cfg, max_users=max_users)
    role = role_of_rows(panel, cfg)
    panel, calib_info = zero_practice_calibration(panel, role == 0)

    delta = horizon.delta_from_panel(panel)
    delta_edges = horizon.delta_edges_from_train(
        delta, role == 0, cfg["horizon"]["delta_quantiles"]
    )
    course_of, course_names = course_map(platform, names)

    bundle = Bundle(
        platform=platform,
        panel=panel,
        names=names,
        course_of=course_of,
        course_names=course_names,
        delta=delta,
        n_bucket=horizon.bucket_of_n(panel.n_prior),
        delta_bucket=horizon.delta_bucket(delta, delta_edges),
        delta_edges=delta_edges,
        role=role,
        calib_info=calib_info,
    )
    if view == "1to1":
        bundle = bundle.event_view()
    return bundle


def align_to_parent(values_1to1: np.ndarray, parent: np.ndarray | None,
                    n_rows: int) -> np.ndarray:
    if parent is None:
        return values_1to1
    out = np.full(int(n_rows), np.nan, dtype=np.float64)
    out[parent] = values_1to1
    return out


def smoke_cfg(cfg: dict) -> dict:
    out = dict(cfg)
    out["data"] = {**cfg["data"], "max_users": 1_200}
    out["s1"] = {**cfg["s1"], "outer_iters": 1, "max_train_rows": 200_000}
    out["s2"] = {**cfg["s2"], "epochs": 1, "max_train_users": 300, "batch_windows": 8}
    out["backbone"] = {**cfg["backbone"], "n_epochs": 1, "max_train_users": 300,
                       "d_model": 32, "nhead": 2, "layers": 1, "batch_windows": 8}
    out["baselines"] = {**cfg["baselines"], "bkt_max_seqs": 500,
                        "hlr_epochs": 2, "hlr_max_train_rows": 100_000,
                        "das_min_train_rows": 200, "min_train_rows": 200}
    out["ident"] = {**cfg["ident"], "alpha_grid": 11}
    out["eval"] = {**cfg["eval"], "n_boot": 200}
    return out
