"""Require both objective microbenches to be compute-bound and non-collapsed."""
import csv
from pathlib import Path
path = Path(__file__).resolve().parent / "runs" / "final_runs.csv"
if not path.exists(): raise SystemExit("fetch the microbenchmark before launching the screen")
rows = [r for r in csv.DictReader(path.open()) if r.get("profile", "").startswith("microbench")]
passed = {r.get("objective") for r in rows if float(r.get("gpu_util_mean", "nan")) >= 40 and int(float(r.get("gpu_samples", 0))) >= 3 and float(r.get("representation/per_dim_std", r.get("per_dim_std", 1))) > 0.01}
required = {"sigreg", "nakedvn_avgfree"}
if passed != required: raise SystemExit(f"microbench gate failed; passed={sorted(passed)} required={sorted(required)}")
print("Exp2 utilization/collapse gate passed")
