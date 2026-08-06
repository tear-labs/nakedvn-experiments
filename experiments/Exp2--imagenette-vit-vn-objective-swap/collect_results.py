"""Collect upstream training, frozen Imagenette, C100 transfer, and timing logs."""
from __future__ import annotations

import csv
import json
import re
import subprocess
from pathlib import Path


BASE = Path(__file__).resolve().parent
LOGS = BASE / "logs"
RUNS = BASE / "runs"
PREFIXES = {
    "[METRICS] ": "learning_curves.csv",
    "[TIMING] ": "timing.csv",
    "[IMAGENETTE_RIDGE] ": "imagenette_ridge.csv",
    "[C100_TRANSFER] ": "c100_transfer.csv",
    "[CHUNK_FINAL] ": "final_runs.csv",
}


def _write(name: str, rows: list[dict]) -> None:
    keys = sorted({key for row in rows for key in row}) if rows else ["profile"]
    with (RUNS / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    RUNS.mkdir(exist_ok=True)
    tables = {name: [] for name in PREFIXES.values()}
    for path in sorted(LOGS.glob("*.log")):
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            for prefix, name in PREFIXES.items():
                if line.startswith(prefix):
                    tables[name].append({"source_log": path.name, **json.loads(line.removeprefix(prefix))})
                    break
    for name, rows in tables.items():
        unique = {}
        for row in rows:
            key = (
                row.get("profile", row.get("arm", "")),
                row.get("epoch", row.get("checkpoint_epoch", "")),
                row.get("checkpoint_sha256", ""),
            )
            unique[key] = row
        tables[name] = list(unique.values())
        _write(name, tables[name])

    ridge = sorted(tables["imagenette_ridge.csv"], key=lambda row: (row.get("arm", ""), row.get("checkpoint_epoch", 0)))
    lines = [
        "# Results", "", "Frozen milestone evaluations are pending until checkpoints exist.", "",
        "| arm | epoch | Imagenette ridge | C100 ridge | C100 cosine kNN |",
        "|---|---:|---:|---:|---:|",
    ]
    c100 = {(row.get("arm"), row.get("checkpoint_epoch")): row for row in tables["c100_transfer.csv"]}
    for row in ridge:
        transfer = c100.get((row.get("arm"), row.get("checkpoint_epoch")), {})
        fmt = lambda value: "-" if value in (None, "") else f"{float(value):.4f}"
        lines.append(
            f"| {row['arm']} | {row['checkpoint_epoch']} | {fmt(row.get('ridge_validation_top1'))} | "
            f"{fmt(transfer.get('ridge_test_top1'))} | {fmt(transfer.get('knn_test_top1'))} |"
        )
    (BASE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Paper-wide collector requires a stable summary file even before promotion completes.
    summary = []
    by_arm = {}
    for row in ridge:
        by_arm[row["arm"]] = row
    for arm, row in sorted(by_arm.items()):
        transfer = c100.get((arm, row.get("checkpoint_epoch")), {})
        summary.append({
            "arm_id": arm, "arm": arm, "n": 1, "epochs": row.get("checkpoint_epoch", ""),
            "p100": row.get("ridge_validation_top1", ""),
            "c100_probe": transfer.get("ridge_test_top1", ""),
            "c100_knn": transfer.get("knn_test_top1", ""),
            "eff_rank": row.get("rankme", ""),
        })
    _write("summary_by_arm.csv", summary)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE, text=True).strip()
    (BASE / "COMMIT.txt").write_text(commit + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
