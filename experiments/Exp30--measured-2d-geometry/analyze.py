from __future__ import annotations

import csv
from pathlib import Path


BASE = Path(__file__).resolve().parent
with (BASE / "runs" / "summary_by_arm.csv").open(newline="") as handle:
    rows = {row["arm"]: row for row in csv.DictReader(handle)}

for arm in ("SIGReg", "VN"):
    row = rows[arm]
    print(
        f"{arm}: class separation={float(row['mean_class_separation']):.4f}, "
        f"held-out 1-NN={float(row['mean_heldout_knn1']):.4f}, "
        f"PCA-2 variance={float(row['mean_pca_explained_2d']):.4f}"
    )
