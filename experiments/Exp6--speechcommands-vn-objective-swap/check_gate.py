"""Refuse a paid screen until a fetched microbenchmark passes utilization."""

import argparse
import csv
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--batch-size", type=int)
parser.add_argument("--min-util", type=float, default=40.0)
args = parser.parse_args()
path = Path(__file__).resolve().parent / "runs" / "final_runs.csv"
if not path.exists():
    raise SystemExit(
        "missing fetched microbenchmark results; run run_microbench.sh then fetch_results.sh"
    )
rows = [row for row in csv.DictReader(path.open()) if row.get("stage") == "microbench"]
if args.batch_size is not None:
    rows = [
        row for row in rows if int(float(row.get("batch_size", -1))) == args.batch_size
    ]
passing = [
    row
    for row in rows
    if float(row.get("gpu_util_mean", "nan")) >= args.min_util
    and int(float(row.get("gpu_samples", 0))) >= 3
]
if not passing:
    raise SystemExit(
        f"no microbenchmark passed mean GPU utilization >= {args.min_util:.0f}% with >=3 samples"
    )
print(
    f"utilization gate passed: {max(float(row['gpu_util_mean']) for row in passing):.1f}% mean"
)
