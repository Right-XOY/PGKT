# Project-wide paths, dataset registry, and logging utilities for PGKT.

from __future__ import annotations

import logging
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get("PGKT_DATA_DIR", ROOT / "data"))
PROCESSED = Path(os.environ.get("PGKT_PROCESSED_DIR", DATA_DIR / "processed"))
GRAPH_DIR = PROCESSED / "graph"
SEQ_DIR = PROCESSED / "sequences"

CONFIG_DIR = ROOT / "config"
OUTPUTS_DIR = ROOT / "outputs"

DATASET_JUNYI = "junyi"
DATASET_EDNET = "ednet_kt3"
DATASET_ASSIST12 = "assist12"

PLATFORM_DATASETS: dict[str, str] = {
    "junyi": DATASET_JUNYI,
    "ednet": DATASET_EDNET,
    "assist12": DATASET_ASSIST12,
}


def dataset_of(platform: str) -> str:
    ds = PLATFORM_DATASETS.get(platform)
    if ds is None:
        raise KeyError(f"Unknown platform: {platform} (registered: {sorted(PLATFORM_DATASETS)})")
    return ds


def config_dir() -> Path:
    return CONFIG_DIR


def results_dir() -> Path:
    return OUTPUTS_DIR


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)
