"""Select a common compute-bound Exp19 batch size for both objectives."""
import csv
from pathlib import Path

base = Path(__file__).resolve().parent
path = base / "runs" / "final_runs.csv"
if not path.exists(): raise SystemExit("fetch the microbenchmark before launching the screen")
rows = [r for r in csv.DictReader(path.open()) if r.get("profile", "").startswith("microbench-gpu-")]
required = {"sigreg", "nakedvn_avgfree"}
candidates = []
for batch in sorted({int(float(r["batch_size"])) for r in rows}):
    group = [r for r in rows if int(float(r["batch_size"])) == batch]
    passing = {
        r["objective"] for r in group
        if float(r.get("gpu_util_mean", "nan")) >= 40
        and int(float(r.get("gpu_samples", 0))) >= 3
        and float(r.get("repr/backbone_std", "nan")) > 0.01
    }
    if passing == required:
        candidates.append((min(float(r["gpu_util_mean"]) for r in group), batch))
if not candidates:
    raise SystemExit("Exp19 utilization/collapse gate failed for every common batch size")
minimum_util, selected = max(candidates)
(base / "runs" / "selected_batch.txt").write_text(f"{selected}\n", encoding="utf-8")
print(f"{selected}")
