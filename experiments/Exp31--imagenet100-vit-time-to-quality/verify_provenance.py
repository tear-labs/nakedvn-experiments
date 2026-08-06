"""Fail if Exp44's vendored LeJEPA source drifts from pinned upstream."""
from __future__ import annotations

import hashlib
from pathlib import Path


HERE = Path(__file__).resolve().parent
FILES = {
    "upstream/stable-pretraining/benchmarks/imagenet10/lejepa-vit-small.py":
        "6b4c9d4853c0e9a612a1652812f1d2e037c220d45d8075977f8e5ff688ee047e",
    "upstream/stable-pretraining/stable_pretraining/methods/lejepa.py":
        "54099fe163ae8d3d994af71192c25972f1eee16b80e32e5417f08b1817d66a86",
}


def main() -> None:
    for relative, expected in FILES.items():
        actual = hashlib.sha256((HERE / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"upstream drift: {relative}: {actual} != {expected}")
        print(f"OK {relative} {actual}")


if __name__ == "__main__":
    main()
