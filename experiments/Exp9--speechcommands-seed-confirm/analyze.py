"""Print the predeclared screen comparison from committed summaries."""

from __future__ import annotations

import csv
from pathlib import Path


BASE = Path(__file__).resolve().parent


def main() -> None:
    path = BASE / "runs" / "summary_by_arm.csv"
    if not path.exists():
        raise SystemExit("missing runs/summary_by_arm.csv; run collect_results.py")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {row["objective"]: row for row in csv.DictReader(handle)}
    for arm in ("sigreg", "alignonly", "vn"):
        row = rows.get(arm)
        if row:
            print(
                f"{arm:10s} val={float(row['mean_val_primary']):.4f} test={float(row['primary_value']):.4f}"
            )
    if "vn" in rows and "sigreg" in rows:
        print(
            f"VN-SIGReg={float(rows['vn']['primary_value']) - float(rows['sigreg']['primary_value']):+.4f}"
        )
    if "vn" in rows and "alignonly" in rows:
        print(
            f"VN-align={float(rows['vn']['primary_value']) - float(rows['alignonly']['primary_value']):+.4f}"
        )


if __name__ == "__main__":
    main()
