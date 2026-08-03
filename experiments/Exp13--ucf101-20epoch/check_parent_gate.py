import csv
from pathlib import Path
path=Path(__file__).parents[1]/"Exp10--ucf101-three-split-confirm"/"runs"/"summary_by_arm.csv"
rows={r["objective"]:r for r in csv.DictReader(path.open())} if path.exists() else {}
if not {"vn","sigreg"}.issubset(rows): raise SystemExit("Exp10 incomplete")
vn,sig=rows["vn"],rows["sigreg"]
if int(float(vn.get("n",0)))<3 or int(float(vn.get("wins_vs_sigreg",0)))<2 or float(vn["mean_val_primary"])<float(sig["mean_val_primary"])+.02 or float(vn["mean_knn20"])<float(sig["mean_knn20"]) or int(float(vn.get("collapsed",1))): raise SystemExit("Exp10 did not pass")
print("Exp10 parent gate passed")
