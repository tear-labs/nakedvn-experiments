"""Prewarm the pinned ImageNet-100 and CIFAR-100 caches on the pod.

Run once (runpod_matrix.sh prewarm) before any GPU wave so parallel arms never
race the same download. Datasets are pulled straight from the Hub onto the pod
disk — never downloaded locally and pushed.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data_imagenet100 import (  # noqa: E402
    IMAGENET100_REVISION,
    assert_cardinality,
    cifar100_cache_dir,
    imagenet100_cache_dir,
    imagenet100_data_files,
)


def main() -> None:
    from datasets import load_dataset

    start = time.perf_counter()
    imagenet = load_dataset(
        "parquet", data_files=imagenet100_data_files(), cache_dir=imagenet100_cache_dir()
    )
    assert_cardinality(len(imagenet["train"]), len(imagenet["validation"]))
    print(
        f"[PREWARM] dataset=clane9/imagenet-100 revision={IMAGENET100_REVISION} "
        f"train={len(imagenet['train'])} val={len(imagenet['validation'])} "
        f"seconds={time.perf_counter() - start:.1f}",
        flush=True,
    )

    start = time.perf_counter()
    cifar = load_dataset("uoft-cs/cifar100", cache_dir=cifar100_cache_dir())
    if len(cifar["train"]) != 50000 or len(cifar["test"]) != 10000:
        raise RuntimeError(
            f"CIFAR-100 cardinality drift: train={len(cifar['train'])} test={len(cifar['test'])}"
        )
    print(
        f"[PREWARM] dataset=uoft-cs/cifar100 train={len(cifar['train'])} "
        f"test={len(cifar['test'])} seconds={time.perf_counter() - start:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
