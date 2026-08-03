"""Collect upstream training, frozen Imagenette, C100 transfer, and timing logs."""
from __future__ import annotations

import csv
import json
import re
import statistics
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
MAP_PREFIX = "[CHECKPOINT_MAP] "


def _write(name: str, rows: list[dict]) -> None:
    keys = sorted({key for row in rows for key in row}) if rows else ["profile"]
    with (RUNS / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    RUNS.mkdir(exist_ok=True)
    tables = {name: [] for name in PREFIXES.values()}
    decoder = json.JSONDecoder()
    checkpoint_map = {}
    for path in sorted(LOGS.glob("*.log")):
        text = path.read_text(encoding="utf-8", errors="replace")
        start = 0
        while (marker := text.find(MAP_PREFIX, start)) >= 0:
            payload_start = marker + len(MAP_PREFIX)
            try:
                payload, consumed = decoder.raw_decode(text[payload_start:])
            except json.JSONDecodeError:
                start = payload_start
                continue
            checkpoint_map[payload["checkpoint_sha256"]] = payload
            start = payload_start + consumed
        # Concurrent Modal map arms can concatenate two prefixed records onto
        # one physical line. Scan markers and raw-decode one JSON object from
        # each marker instead of assuming one record per line.
        for prefix, name in PREFIXES.items():
            start = 0
            while (marker := text.find(prefix, start)) >= 0:
                payload_start = marker + len(prefix)
                try:
                    payload, consumed = decoder.raw_decode(text[payload_start:])
                except json.JSONDecodeError:
                    start = payload_start
                    continue
                tables[name].append({"source_log": path.name, **payload})
                start = payload_start + consumed
    for name in ("imagenette_ridge.csv", "c100_transfer.csv"):
        for row in tables[name]:
            mapped = checkpoint_map.get(row.get("checkpoint_sha256"), {})
            for key in ("run", "lr"):
                if key in mapped:
                    row["run_tag" if key == "run" else key] = mapped[key]
    for name, rows in tables.items():
        unique = {}
        for row in rows:
            key = (
                row.get(
                    "run",
                    row.get("profile", row.get("run_tag", row.get("arm", ""))),
                ),
                row.get(
                    "epoch", row.get("checkpoint_epoch", row.get("target_epoch", ""))
                ),
                row.get("checkpoint_sha256", ""),
            )
            unique[key] = row
        tables[name] = list(unique.values())
        _write(name, tables[name])

    ridge = sorted(tables["imagenette_ridge.csv"], key=lambda row: (row.get("arm", ""), row.get("checkpoint_epoch", 0)))
    c100 = {
        (row.get("run_tag", row.get("arm")), row.get("checkpoint_epoch")): row
        for row in tables["c100_transfer.csv"]
    }
    final_epoch = max(row["checkpoint_epoch"] for row in ridge)
    final_by_arm = {}
    for row in ridge:
        if row["checkpoint_epoch"] == final_epoch:
            final_by_arm.setdefault(row["arm"], []).append(row)

    def aggregate(rows, key):
        values = [float(row[key]) for row in rows]
        return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0

    summary = []
    for arm, rows in sorted(final_by_arm.items()):
        transfers = [
            c100[(row["run_tag"], row["checkpoint_epoch"])]
            for row in rows
        ]
        p100, p100_std = aggregate(rows, "ridge_validation_top1")
        c100_probe, c100_probe_std = aggregate(transfers, "ridge_test_top1")
        c100_knn, c100_knn_std = aggregate(transfers, "knn_test_top1")
        eff_rank, eff_rank_std = aggregate(rows, "rankme")
        summary.append({
            "arm_id": arm, "arm": arm, "n": len(rows), "epochs": final_epoch + 1,
            "imagenette_frozen_ridge_top1": p100,
            "p100": p100, "p100_std": p100_std,
            "c100_probe": c100_probe, "c100_probe_std": c100_probe_std,
            "c100_knn": c100_knn, "c100_knn_std": c100_knn_std,
            "eff_rank": eff_rank, "eff_rank_std": eff_rank_std,
        })
    _write("summary_by_arm.csv", summary)

    lines = [
        "# Results", "",
        "## Final three-seed frozen results", "",
        "Values are mean ± sample standard deviation at epoch 120.", "",
        "| arm | n | Imagenette ridge | C100 ridge | C100 cosine kNN | RankMe |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        pm = lambda mean, std: f"{float(mean):.4f} ± {float(std):.4f}"
        lines.append(
            f"| {row['arm']} | {row['n']} | {pm(row['p100'], row['p100_std'])} | "
            f"{pm(row['c100_probe'], row['c100_probe_std'])} | "
            f"{pm(row['c100_knn'], row['c100_knn_std'])} | "
            f"{pm(row['eff_rank'], row['eff_rank_std'])} |"
        )
    lines.extend([
        "", "## Per-checkpoint audit", "",
        "| arm | run | LR | epoch | Imagenette ridge | C100 ridge | C100 cosine kNN |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in ridge:
        transfer = c100.get(
            (row.get("run_tag", row.get("arm")), row.get("checkpoint_epoch")), {}
        )
        fmt = lambda value: "-" if value in (None, "") else f"{float(value):.4f}"
        lines.append(
            f"| {row['arm']} | {row.get('run_tag', '-')} | {fmt(row.get('lr'))} | "
            f"{row['checkpoint_epoch']} | {fmt(row.get('ridge_validation_top1'))} | "
            f"{fmt(transfer.get('ridge_test_top1'))} | {fmt(transfer.get('knn_test_top1'))} |"
        )
    (BASE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE, text=True).strip()
    (BASE / "COMMIT.txt").write_text(commit + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
