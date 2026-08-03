"""Parse structured logs and regenerate committed result artifacts."""

from __future__ import annotations

import csv
import json
import math
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path


BASE = Path(__file__).resolve().parent
LOGS = BASE / "logs"
RUNS = BASE / "runs"


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys = sorted({key for row in rows for key in row}) if rows else ["run"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _number(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _mean(rows: list[dict], key: str) -> float:
    values = [_number(row.get(key)) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    return statistics.mean(values) if values else float("nan")

def _truth(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def collect() -> tuple[list[dict], list[dict], list[dict]]:
    specs: dict[str, dict] = {}
    epochs: dict[tuple[str, int], dict] = {}
    finals: dict[str, dict] = {}
    imported = BASE / "imports" / "final_runs.csv"
    if imported.exists():
        for row in csv.DictReader(imported.open()):
            if row.get("selected") == "1":
                row["source_log"] = "import:Exp7@a98fc9e6"
                finals[str(row["run"])] = row
    for path in sorted(LOGS.glob("*.log")):
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            for prefix, target in (
                ("RUN_SPEC_JSON ", specs),
                ("EPOCH_JSON ", epochs),
                ("FINAL_JSON ", finals),
            ):
                if not line.startswith(prefix):
                    continue
                payload = json.loads(line.removeprefix(prefix))
                payload["source_log"] = path.name
                run = str(payload["run"])
                if prefix == "EPOCH_JSON ":
                    target[(run, int(payload["epoch"]))] = payload
                else:
                    target[run] = payload
                break
    final_rows = [{**specs.get(run, {}), **row} for run, row in sorted(finals.items())]
    epoch_rows = [
        {**specs.get(run, {}), **row} for (run, _), row in sorted(epochs.items())
    ]

    selected_lrs: dict[str, str] = {}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in final_rows:
        if str(row.get("stage", "")) in {"screen", "long"}:
            grouped[str(row.get("objective", ""))].append(row)
    for objective, rows in grouped.items():
        by_lr: dict[str, list[dict]] = defaultdict(list)
        for row in rows: by_lr[str(row.get("lr"))].append(row)
        eligible = [(lr, cells) for lr, cells in by_lr.items() if math.isfinite(_mean(cells, "val_primary"))]
        if eligible: selected_lrs[objective] = max(eligible, key=lambda item: (_mean(item[1], "val_primary"), -_number(item[0])))[0]
    for row in final_rows:
        row["selected"] = int(
            selected_lrs.get(str(row.get("objective"))) == str(row.get("lr"))
        )

    summaries: list[dict] = []
    for objective, rows in sorted(grouped.items()):
        selected = [
            row for row in rows if selected_lrs.get(objective) == str(row.get("lr"))
        ]
        if not selected:
            continue
        metric_name = str(selected[0].get("primary_metric", "primary"))
        summaries.append(
            {
                "arm_id": objective,
                "arm": objective,
                "objective": objective,
                "n": len(selected),
                "seeds": ";".join(
                    sorted({str(row.get("seed", "")) for row in selected})
                ),
                "lr": selected[0].get("lr", ""),
                "epochs": selected[0].get("epochs", selected[0].get("steps", "")),
                "primary_metric": metric_name,
                "primary_value": _mean(selected, "test_primary"),
                f"mean_{metric_name}": _mean(selected, "test_primary"),
                "mean_val_primary": _mean(selected, "val_primary"),
                "mean_knn20": _mean(selected, "knn20"),
                "mean_probe1": _mean(selected, "probe1"),
                "mean_probe10": _mean(selected, "probe10"),
                "mean_probe100": _mean(selected, "probe100"),
                "mean_eff_rank": _mean(selected, "eff_rank"),
                "mean_norm_eff_rank": _mean(selected, "norm_eff_rank"),
                "mean_std": _mean(selected, "mean_std"),
                "mean_gpu_seconds": _mean(selected, "gpu_seconds"),
                "mean_wall_seconds": _mean(selected, "wall_seconds"),
                "mean_cost_usd": _mean(selected, "estimated_cost_usd"),
                "std_primary": statistics.stdev([_number(r.get("test_primary")) for r in selected]) if len(selected) > 1 else 0.0,
                "std_val_primary": statistics.stdev([_number(r.get("val_primary")) for r in selected]) if len(selected) > 1 else 0.0,
                "collapsed": int(any(_truth(row.get("collapsed")) for row in selected)),
                "source_runs": ";".join(str(row["run"]) for row in selected),
            }
        )
    return epoch_rows, final_rows, summaries


def _decision(summary: dict[str, dict]) -> str:
    if not {"vn", "sigreg"}.issubset(summary):
        return "incomplete"
    vn = _number(summary["vn"].get("mean_val_primary"))
    sigreg = _number(summary["sigreg"].get("mean_val_primary"))
    if int(summary["vn"].get("collapsed", 0)):
        return "fail"
    return "pass" if _number(summary["vn"].get("n")) >= 3 and vn > sigreg else "fail"


def render(summaries: list[dict]) -> str:
    by_arm = {str(row["objective"]): row for row in summaries}
    lines = [
        f"# {BASE.name} Results",
        "",
        f"Screen decision: **{_decision(by_arm)}**.",
        "",
        "| objective | selected LR | validation | test | kNN-20 | eff. rank | std | cost USD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:

        def fmt(key: str) -> str:
            value = _number(row.get(key))
            return "-" if not math.isfinite(value) else f"{value:.4f}"

        lines.append(
            f"| `{row['objective']}` | {row.get('lr', '-')} | {fmt('mean_val_primary')} | "
            f"{fmt('primary_value')} | {fmt('mean_knn20')} | {fmt('mean_eff_rank')} | "
            f"{fmt('mean_std')} | {fmt('mean_cost_usd')} |"
        )
    lines.extend([
        "",
        "Means cover the three official UCF101 splits; this capped endpoint is breadth evidence, not a competitive video benchmark.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    RUNS.mkdir(exist_ok=True)
    epochs, finals, summaries = collect()
    _write_csv(RUNS / "learning_curves.csv", epochs)
    _write_csv(RUNS / "final_runs.csv", finals)
    _write_csv(RUNS / "summary_by_arm.csv", summaries)
    (BASE / "RESULTS.md").write_text(render(summaries), encoding="utf-8")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=BASE,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    (BASE / "COMMIT.txt").write_text(commit + "\n", encoding="utf-8")
    print(f"collected {len(finals)} finals and {len(summaries)} selected arms")


if __name__ == "__main__":
    main()
