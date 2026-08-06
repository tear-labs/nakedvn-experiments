"""Aggregate paper experiment summaries.

This reads only committed per-experiment artifacts such as
`runs/summary_by_arm.csv`. It does not parse raw logs and does not launch jobs.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

try:
    import yaml
except Exception:  # pragma: no cover - fallback is for lean environments.
    yaml = None


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
REGISTRY = BASE / "registry.yaml"
SUMMARY_CSV = BASE / "summary.csv"
SUMMARY_MD = BASE / "summary.md"

FIELDS = [
    "experiment_id",
    "domain",
    "status",
    "priority",
    "arm_id",
    "arm",
    "n",
    "row_status",
    "primary_metric",
    "primary_value",
    "lr",
    "epochs",
    "p100",
    "knn20",
    "c100_knn",
    "c100_probe",
    "eff_rank",
    "h_content",
    "h_raw",
    "probe1",
    "probe10",
    "probe100",
    "norm_eff_rank",
    "hsic",
    "mean_std",
    "gpu_seconds",
    "wall_seconds",
    "cost_usd",
    "collapsed",
    "source",
]


def _float(value: str) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _fmt(value: str | float, digits: int = 4) -> str:
    v = _float(str(value))
    return "-" if math.isnan(v) else f"{v:.{digits}f}"


def _metric(row: dict[str, str], *names: str) -> str:
    for name in names:
        value = row.get(name, "")
        if value != "":
            return value
    return ""


def _load_registry() -> list[dict]:
    text = REGISTRY.read_text(encoding="utf-8")
    if yaml is not None:
        data = yaml.safe_load(text)
        return list(data.get("experiments", []))

    experiments: list[dict] = []
    current: dict[str, str] | None = None
    in_experiments = False
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "experiments:":
            in_experiments = True
            continue
        if not in_experiments:
            continue
        if stripped.startswith("- "):
            if current:
                experiments.append(current)
            current = {}
            rest = stripped[2:]
            if ":" in rest:
                key, value = rest.split(":", 1)
                current[key.strip()] = value.strip().strip("\"'")
            continue
        if current is not None and ":" in stripped:
            key, value = stripped.split(":", 1)
            value = value.strip()
            if value and not value.startswith("["):
                current[key.strip()] = value.strip("\"'")
    if current:
        experiments.append(current)
    return experiments


def _read_summary(exp: dict) -> list[dict[str, str]]:
    summary_path = exp.get("summary_csv")
    if not summary_path:
        return []
    path = ROOT / summary_path
    if not path.exists():
        return []

    out = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n = row.get("n", "0") or "0"
            dataset = row.get("dataset", "")
            if dataset and n == "0":
                continue
            arm_id = row.get("arm_id", "")
            batch_size = row.get("batch_size", "")
            setting = f"{dataset}/{arm_id}" if dataset else arm_id
            display_arm = f"{setting}/bs{batch_size}" if batch_size else setting
            out.append(
                {
                    "experiment_id": exp["id"],
                    "domain": exp.get("domain", "image"),
                    "status": exp.get("status", ""),
                    "priority": exp.get("priority", ""),
                    "arm_id": display_arm,
                    "arm": row.get("arm", "") or display_arm,
                    "n": n,
                    "row_status": "complete" if n != "0" else "missing",
                    "primary_metric": exp.get("primary_metric", ""),
                    "primary_value": row.get(exp.get("primary_metric", ""), "")
                    or row.get("primary_value", ""),
                    "lr": row.get("lr", ""),
                    "epochs": row.get("epochs", ""),
                    "p100": _metric(row, "mean_p100", "p100", "mean_probe100"),
                    "knn20": _metric(row, "mean_knn20", "mean_k20", "k20"),
                    "c100_knn": _metric(row, "mean_c100_knn", "c100_knn"),
                    "c100_probe": _metric(row, "mean_c100_probe", "c100_probe"),
                    "eff_rank": _metric(row, "mean_eff_rank", "eff_rank"),
                    "h_content": _metric(
                        row, "mean_vn_content", "mean_h_content", "h_content"
                    ),
                    "h_raw": _metric(row, "mean_vn_raw", "mean_h_raw", "h_raw"),
                    "probe1": _metric(row, "mean_probe1", "probe1"),
                    "probe10": _metric(row, "mean_probe10", "probe10"),
                    "probe100": _metric(row, "mean_probe100", "probe100", "mean_p100"),
                    "norm_eff_rank": _metric(
                        row, "mean_norm_eff_rank", "norm_eff_rank"
                    ),
                    "hsic": _metric(row, "mean_hsic", "hsic"),
                    "mean_std": _metric(row, "mean_std", "std"),
                    "gpu_seconds": _metric(row, "mean_gpu_seconds", "gpu_seconds"),
                    "wall_seconds": _metric(row, "mean_wall_seconds", "wall_seconds"),
                    "cost_usd": _metric(row, "mean_cost_usd", "estimated_cost_usd"),
                    "collapsed": row.get("collapsed", ""),
                    "source": exp.get("path", ""),
                }
            )
    return out


def _planned_row(exp: dict) -> dict[str, str]:
    return {
        "experiment_id": exp["id"],
        "domain": exp.get("domain", ""),
        "status": exp.get("status", ""),
        "priority": exp.get("priority", ""),
        "arm_id": "",
        "arm": exp.get("description", ""),
        "n": "0",
        "row_status": "missing_summary",
        "primary_metric": exp.get("primary_metric", ""),
        "primary_value": "",
        "lr": "",
        "epochs": "",
        "p100": "",
        "knn20": "",
        "c100_knn": "",
        "c100_probe": "",
        "eff_rank": "",
        "h_content": "",
        "h_raw": "",
        "probe1": "",
        "probe10": "",
        "probe100": "",
        "norm_eff_rank": "",
        "hsic": "",
        "mean_std": "",
        "gpu_seconds": "",
        "wall_seconds": "",
        "cost_usd": "",
        "collapsed": "",
        "source": exp.get("path", ""),
    }


def main() -> None:
    rows: list[dict[str, str]] = []
    planned: list[dict[str, str]] = []
    for exp in _load_registry():
        exp_rows = _read_summary(exp)
        if exp_rows:
            rows.extend(exp_rows)
        else:
            planned.append(_planned_row(exp))

    complete_rows = [row for row in rows if row["row_status"] == "complete"]
    missing_arms = [row for row in rows if row["row_status"] != "complete"]
    ranked = sorted(
        complete_rows,
        key=lambda r: (
            _float(r["primary_value"]),
            _float(r["c100_probe"]),
            _float(r["knn20"]),
            _float(r["p100"]),
        ),
        reverse=True,
    )

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ranked + missing_arms + planned)

    lines = [
        "# Paper Experiments Summary",
        "",
        "Generated from committed per-experiment `runs/summary_by_arm.csv` files.",
        "",
        "## Completed / Parsed Arms",
        "",
        "| experiment | domain | arm | n | primary | lr | ep/steps | p1 | p10 | p100 | kNN20 | C100 kNN | C100 probe | eff-rank | norm rank | HSIC | std | cost | source |",
        "|------------|--------|-----|--:|--------:|---:|---------:|---:|----:|-----:|------:|---------:|-----------:|---------:|----------:|-----:|----:|-----:|--------|",
    ]
    if ranked:
        for row in ranked:
            lines.append(
                f"| `{row['experiment_id']}` | {row['domain']} | `{row['arm_id']}` | {row['n']} | "
                f"{row['primary_metric']}={_fmt(row['primary_value'])} | {row['lr']} | {row['epochs']} | "
                f"{_fmt(row['probe1'])} | {_fmt(row['probe10'])} | {_fmt(row['probe100'])} | "
                f"{_fmt(row['knn20'])} | {_fmt(row['c100_knn'])} | {_fmt(row['c100_probe'])} | "
                f"{_fmt(row['eff_rank'], 1)} | {_fmt(row['norm_eff_rank'])} | {_fmt(row['hsic'])} | "
                f"{_fmt(row['mean_std'])} | {_fmt(row['cost_usd'], 2)} | {row['source']} |"
            )
    else:
        lines.append(
            "| _(none yet)_ | - | - | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |"
        )

    lines.extend(
        [
            "",
            "## Missing / Unrun Arms",
            "",
            "| experiment | arm | n | status | priority | source |",
            "|------------|-----|--:|--------|----------|--------|",
        ]
    )
    if missing_arms:
        for row in missing_arms:
            lines.append(
                f"| `{row['experiment_id']}` | `{row['arm_id']}` | {row['n']} | "
                f"{row['status']} | {row['priority']} | {row['source']} |"
            )
    else:
        lines.append("| _(none)_ | - | - | - | - | - |")

    lines.extend(
        [
            "",
            "## Missing Summaries",
            "",
            "| experiment | status | priority | source |",
            "|------------|--------|----------|--------|",
        ]
    )
    missing = [row for row in planned if row["status"] != "complete"]
    if missing:
        for row in missing:
            lines.append(
                f"| `{row['experiment_id']}` | {row['status']} | {row['priority']} | {row['source']} |"
            )
    else:
        lines.append("| _(none)_ | - | - | - |")

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {SUMMARY_CSV.relative_to(ROOT)} and {SUMMARY_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
