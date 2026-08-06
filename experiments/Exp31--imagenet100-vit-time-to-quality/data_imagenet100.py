"""Pinned ImageNet-100 (clane9/imagenet-100) access shared by Exp31 scripts.

The dataset is native parquet on the Hub (17 train shards + 1 validation
shard), non-gated, canonical CMC/Tian 100-class split. Every consumer —
training, prewarm, and frozen evaluation — must load through this module so
the pinned revision, cache location, and cardinality checks stay identical.
"""
from __future__ import annotations

import os

IMAGENET100_REVISION = "0519dc2f402a3a18c6e57f7913db059215eee25b"
TRAIN_CARDINALITY = 126689
VAL_CARDINALITY = 5000
NUM_CLASSES = 100


def hf_cache_root() -> str:
    return os.environ.get("WHITEJEPA_HF_CACHE", os.environ.get("HF_HOME", "/workspace/hf"))


def imagenet100_cache_dir() -> str:
    return os.path.join(hf_cache_root(), "imagenet100")


def cifar100_cache_dir() -> str:
    return os.path.join(hf_cache_root(), "cifar100")


def imagenet100_data_files() -> dict[str, str]:
    base = f"hf://datasets/clane9/imagenet-100@{IMAGENET100_REVISION}/data"
    return {
        "train": f"{base}/train-*.parquet",
        "validation": f"{base}/validation-*.parquet",
    }


def assert_cardinality(train_n: int, val_n: int) -> None:
    if train_n != TRAIN_CARDINALITY or val_n != VAL_CARDINALITY:
        raise RuntimeError(
            f"ImageNet-100 cardinality drift: train={train_n} val={val_n} "
            f"(expected {TRAIN_CARDINALITY}/{VAL_CARDINALITY})"
        )
