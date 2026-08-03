"""Print the compact cross-audit comparison from committed summaries."""
from __future__ import annotations

import csv
from pathlib import Path


path = Path(__file__).resolve().parent / "runs/summary_by_arm.csv"
with path.open(newline="") as handle:
    for row in csv.DictReader(handle):
        print(
            f"{row['arm']}: SIGReg={float(row['mean_sigreg']):.4f}, "
            f"VN entropy={float(row['mean_vn_entropy']):.4f}, "
            f"effective rank={float(row['mean_vn_effective_rank']):.1f}"
        )
