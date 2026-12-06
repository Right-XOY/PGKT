# Three-platform practice-panel loading: processed sequences -> (Panel, KC names).

from __future__ import annotations

from ... import common as C
from .dataset import SequenceBank
from .panel import assist12_skill_map, build_panel, ednet_tag_map, junyi_topic_map

COMMON = {"min_n_prior": 1, "seed": 20261101}


def _junyi_topics() -> list[str]:
    import polars as pl

    nodes = pl.read_parquet(C.GRAPH_DIR / "junyi_nodes.parquet")
    topic_rows = nodes.filter(pl.col("node_type") == "topic")
    areas: dict[str, str] = {}
    for name, parent in zip(topic_rows["name"].to_list(), topic_rows["parent_id"].to_list()):
        if parent and parent != "area:N/A":
            areas[name] = str(parent).replace("area:", "")
    return sorted(areas)


def load_panel(platform: str, max_users: int = 30_000,
               min_n_prior: int = COMMON["min_n_prior"]):
    if platform == "junyi":
        bank = SequenceBank.open(C.DATASET_JUNYI)
        kc_of_item, names = junyi_topic_map(bank, _junyi_topics())
    elif platform == "ednet":
        bank = SequenceBank.open(C.DATASET_EDNET)
        kc_of_item, names = ednet_tag_map(bank)
    elif platform == "assist12":
        bank = SequenceBank.open(C.DATASET_ASSIST12)
        kc_of_item, names = assist12_skill_map(bank)
    else:
        raise ValueError(f"未知 platform: {platform}")

    rows = bank.select_users(split="all", min_events=10, max_users=max_users,
                             seed=COMMON["seed"])
    panel = build_panel(bank, kc_of_item, rows, min_n_prior=min_n_prior)
    return panel, names
