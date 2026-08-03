"""Print the current Exp3 projector-removal ranking."""
from __future__ import annotations

import csv
from pathlib import Path


BASE = Path(__file__).resolve().parent
SUMMARY = BASE / "runs" / "summary_by_arm.csv"
PAIRED = BASE / "runs" / "paired_deltas.csv"


def _f(v: str) -> float:
    try:
        return float(v)
    except Exception:
        return float("nan")


def main() -> None:
    print("# Paper Exp3 analysis\n")
    if SUMMARY.exists():
        rows = list(csv.DictReader(SUMMARY.open(newline="", encoding="utf-8")))
        rows.sort(key=lambda r: _f(r.get("mean_p100", "")), reverse=True)
        print("## Final seed means")
        if rows:
            for row in rows:
                print(
                    f"- {row['arm_id']}: n={row['n']} seeds={row['seeds']} "
                    f"p100={_f(row['mean_p100']):.4f}+/-{_f(row['se_p100']):.4f} "
                    f"p100MLP={_f(row['mean_p100_mlp']):.4f}+/-{_f(row['se_p100_mlp']):.4f} "
                    f"kNN20={_f(row['mean_knn20']):.4f}+/-{_f(row['se_knn20']):.4f} "
                    f"C100probe={_f(row['mean_c100_probe']):.4f}+/-{_f(row['se_c100_probe']):.4f} "
                    f"C100MLP={_f(row['mean_c100_mlp_probe']):.4f}+/-{_f(row['se_c100_mlp_probe']):.4f} "
                    f"C100kNN={_f(row['mean_c100_knn']):.4f}+/-{_f(row['se_c100_knn']):.4f} "
                    f"normStd={_f(row.get('mean_feat_norm_std', 'nan')):.2f}"
                )
        else:
            print("- no completed final runs yet")
        print()
    else:
        print("No summary yet. Run collect_results.py after logs land.\n")

    if PAIRED.exists():
        rows = list(csv.DictReader(PAIRED.open(newline="", encoding="utf-8")))
        print("## Paired seed deltas")
        if rows:
            for row in rows:
                print(
                    f"- {row['comparison']} {row['metric']}: "
                    f"n={row['n']} delta={_f(row['mean_delta']):.4f} sd={_f(row['sd_delta']):.4f}"
                )
        else:
            print("- need overlapping seeds")


if __name__ == "__main__":
    main()
