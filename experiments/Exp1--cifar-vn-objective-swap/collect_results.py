"""Collect Exp1 trajectories, timing, mechanism diagnostics, and threshold crossings."""
from __future__ import annotations

import ast
import csv
import json
import math
import re
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path


BASE = Path(__file__).resolve().parent
LOGS = BASE / "logs"
RUNS = BASE / "runs"
RIDGE_THRESHOLDS = (0.70, 0.75, 0.80, 0.85)
KNN_THRESHOLDS = (0.65, 0.70, 0.75, 0.80)


def _write(path: Path, rows: list[dict]) -> None:
    keys = sorted({key for row in rows for key in row}) if rows else ["run"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _kv(line: str) -> dict[str, str]:
    return dict(re.findall(r"\b([A-Za-z][A-Za-z0-9_]*)=([^ ]+)", line))


def _number(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _mean(rows: list[dict], key: str) -> float:
    values = [_number(row.get(key)) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    return statistics.mean(values) if values else float("nan")


def _std(rows: list[dict], key: str) -> float:
    values = [_number(row.get(key)) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    return statistics.stdev(values) if len(values) > 1 else float("nan")


def _deduplicate(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    """Keep the last copy, so per-arm recovery logs supersede fetched grid logs."""
    unique = {}
    for row in rows:
        unique[tuple(str(row.get(key, "")) for key in keys)] = row
    return list(unique.values())


def _reconstruct_timing(rows: list[dict]) -> list[dict]:
    """Make cumulative timers continuous when a checkpoint resumes in a new app."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["run"])].append(row)

    out = []
    for run_rows in grouped.values():
        cumulative_gpu = 0.0
        cumulative_train = 0.0
        cumulative_end_to_end = 0.0
        observed_epochs = 0
        previous_source = None
        previous_raw_end_to_end = 0.0
        for row in sorted(run_rows, key=lambda item: int(item["epoch"])):
            epoch = int(row["epoch"])
            observed_epochs += 1
            cumulative_gpu += _number(row.get("gpu_seconds"))
            cumulative_train += _number(row.get("train_seconds"))
            source = str(row.get("source_log", ""))
            raw_end_to_end = _number(row.get("end_to_end_seconds"))
            if source == previous_source or raw_end_to_end >= previous_raw_end_to_end:
                end_to_end_increment = raw_end_to_end - previous_raw_end_to_end
            else:
                end_to_end_increment = raw_end_to_end
            cumulative_end_to_end += max(0.0, end_to_end_increment)
            previous_source = source
            previous_raw_end_to_end = raw_end_to_end
            timing_complete = observed_epochs == epoch
            out.append({
                **row,
                "raw_cumulative_gpu_seconds": row.get("cumulative_gpu_seconds", ""),
                "raw_cumulative_train_seconds": row.get("cumulative_train_seconds", ""),
                "raw_end_to_end_seconds": row.get("end_to_end_seconds", ""),
                "observed_cumulative_gpu_seconds": cumulative_gpu,
                "observed_cumulative_train_seconds": cumulative_train,
                "observed_end_to_end_seconds": cumulative_end_to_end,
                "observed_epochs": observed_epochs,
                "missing_epoch_count": epoch - observed_epochs,
                "timing_complete": int(timing_complete),
                "cumulative_gpu_seconds": cumulative_gpu if timing_complete else float("nan"),
                "cumulative_train_seconds": cumulative_train if timing_complete else float("nan"),
                "end_to_end_seconds": cumulative_end_to_end if timing_complete else float("nan"),
            })
    return out


def collect() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    frozen, timing, mechanism, finals, arm_finals = [], [], [], [], []
    paths = sorted(LOGS.glob("*.log"))
    configs: dict[str, dict] = {}
    launches: dict[str, dict] = {}
    for path in paths:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for raw in lines:
            line = raw.strip()
            if line.startswith("[CONFIG] "):
                config = ast.literal_eval(line.removeprefix("[CONFIG] "))
                configs[str(config["run_tag"])] = config
            elif line.startswith("[LAUNCH] "):
                payload = _kv(line)
                run = str(payload.get("run", ""))
                launches[run] = {
                    "code_commit": payload.get("code_commit", ""),
                    "app_name": payload.get("app", ""),
                }
    for run, launch in launches.items():
        configs[run] = {**configs.get(run, {}), **launch}
    for path in paths:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for raw in lines:
            line = raw.strip()
            if line.startswith("[CONFIG] "):
                continue
            elif line.startswith("[TIMING] "):
                payload = json.loads(line.removeprefix("[TIMING] "))
                timing.append({
                    **configs.get(str(payload["run"]), {}), **payload,
                    "source_log": path.name,
                })
            elif line.startswith("[MECHANISM] "):
                payload = json.loads(line.removeprefix("[MECHANISM] "))
                mechanism.append({
                    **configs.get(str(payload["run"]), {}), **payload,
                    "source_log": path.name,
                })
            elif line.startswith("[FROZEN-EVAL] "):
                payload = _kv(line)
                run = str(payload.get("run", path.stem))
                frozen.append({
                    **configs.get(run, {}), **payload, "run": run,
                    "source_log": path.name,
                })
            elif line.startswith("[FINAL] "):
                payload = _kv(line)
                finals.append({
                    **configs.get(str(payload.get("run", "")), {}), **payload,
                    "source_log": path.name,
                })
            elif line.startswith("[ARM_FINAL] "):
                payload = json.loads(line.removeprefix("[ARM_FINAL] "))
                if math.isfinite(_number(payload.get("ridge"))):
                    arm_finals.append({
                        **configs.get(str(payload.get("run", "")), {}), **payload,
                        "source_log": path.name,
                    })
    frozen = _deduplicate(frozen, ("run", "epoch"))
    timing = _reconstruct_timing(_deduplicate(timing, ("run", "epoch")))
    mechanism = _deduplicate(mechanism, ("run", "epoch"))
    finals = _deduplicate(finals, ("run",))
    final_runs = {str(row.get("run", "")) for row in finals}
    finals += [
        row for row in _deduplicate(arm_finals, ("run",))
        if str(row.get("run", "")) not in final_runs
    ]
    frozen_keys = {(str(row["run"]), int(row["epoch"])) for row in frozen}
    for row in finals:
        run = str(row.get("run", ""))
        epoch = int(row.get("epochs", 0))
        if epoch > 0 and (run, epoch) not in frozen_keys:
            frozen.append({**row, "run": run, "epoch": epoch, "from_final": 1})
    frozen.sort(key=lambda row: (str(row["run"]), int(row["epoch"])))
    timing.sort(key=lambda row: (str(row["run"]), int(row["epoch"])))
    mechanism.sort(key=lambda row: (str(row["run"]), int(row["epoch"])))
    finals.sort(key=lambda row: str(row.get("run", "")))
    return frozen, timing, mechanism, finals


def threshold_rows(frozen: list[dict], timing: list[dict]) -> list[dict]:
    timing_by_run_epoch = {
        (str(row["run"]), int(row["epoch"])): row for row in timing
    }
    rows = []
    for run in sorted({str(row["run"]) for row in frozen}):
        trajectory = sorted(
            (row for row in frozen if row["run"] == run), key=lambda row: int(row["epoch"])
        )
        config = trajectory[0]
        for metric, thresholds in (("ridge", RIDGE_THRESHOLDS), ("knn20", KNN_THRESHOLDS)):
            for threshold in thresholds:
                crossing = next(
                    (row for row in trajectory if _number(row.get(metric)) >= threshold), None
                )
                epoch = int(crossing["epoch"]) if crossing else int(trajectory[-1]["epoch"])
                timing_row = timing_by_run_epoch.get((run, epoch), {})
                rows.append({
                    "run": run, "objective": config.get("objective", ""),
                    "seed": config.get("seed", ""), "lr": config.get("lr", ""),
                    "warmup_epochs": config.get("warmup_epochs", ""),
                    "metric": metric, "threshold": threshold,
                    "crossed": int(crossing is not None), "epoch": epoch if crossing else "",
                    "right_censor_epoch": "" if crossing else epoch,
                    "steps": int(timing_row.get("steps", 0)) * epoch if crossing else "",
                    "images": timing_row.get("images", "") if crossing else "",
                    "gpu_seconds": timing_row.get("cumulative_gpu_seconds", "") if crossing else "",
                    "train_seconds": timing_row.get("cumulative_train_seconds", "") if crossing else "",
                    "end_to_end_seconds": timing_row.get("end_to_end_seconds", "") if crossing else "",
                })
    return rows


def speed_rows(thresholds: list[dict], sigreg_prefix: str = "promote_") -> list[dict]:
    grouped: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in thresholds:
        objective = str(row["objective"])
        prefix = "promote_" if objective == "nakedvn_avgfree" else sigreg_prefix
        if not str(row["run"]).startswith(prefix):
            continue
        grouped[(row["seed"], row["metric"], row["threshold"])][objective] = row
    out = []
    for (seed, metric, threshold), arms in sorted(grouped.items()):
        vn = arms.get("nakedvn_avgfree")
        sig = arms.get("sigreg")
        if not vn or not sig:
            continue
        row = {"seed": seed, "metric": metric, "threshold": threshold}
        row["vn_crossed"] = vn["crossed"]
        row["sigreg_crossed"] = sig["crossed"]
        for unit in ("epoch", "steps", "images", "gpu_seconds", "train_seconds", "end_to_end_seconds"):
            numerator, denominator = _number(sig.get(unit)), _number(vn.get(unit))
            row[f"speedup_{unit}"] = numerator / denominator if denominator > 0 and math.isfinite(numerator) else ""
        out.append(row)
    return out


def summary_rows(finals: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in finals:
        grouped[str(row.get("run", ""))[:-3] if re.search(r"_s\d+$", str(row.get("run", ""))) else str(row.get("run", ""))].append(row)
    return [{
        "arm_id": arm, "n": len(rows),
        "objective": rows[0].get("objective", ""), "lr": rows[0].get("lr", ""),
        "bstat_lambda": rows[0].get("bstat_lambda", ""),
        "warmup_epochs": rows[0].get("warmup_epochs", ""),
        "epochs": rows[0].get("epochs", ""), "mean_p100": _mean(rows, "p100"),
        "mean_knn20": _mean(rows, "knn20"), "mean_c100_knn": _mean(rows, "c100_knn"),
        "mean_c100_probe": _mean(rows, "c100_probe"), "mean_eff_rank": _mean(rows, "eff_rank"),
        "mean_ridge": _mean(rows, "ridge"), "mean_std": _mean(rows, "std"),
        "mean_hsic": _mean(rows, "hsic"),
        "mean_norm_eff_rank": _mean(rows, "norm_eff_rank"),
        "mean_feat_norm_mean": _mean(rows, "feat_norm_mean"),
        "mean_feat_norm_std": _mean(rows, "feat_norm_std"),
    } for arm, rows in sorted(grouped.items())]


def promotion_milestone_rows(
    frozen: list[dict], run_prefix: str = "promote_"
) -> list[dict]:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in frozen:
        if str(row.get("run", "")).startswith(run_prefix):
            grouped[(str(row.get("objective", "")), int(row["epoch"]))].append(row)
    metrics = (
        "ridge", "knn20", "c100_knn", "c100_probe", "eff_rank", "std", "hsic",
        "norm_eff_rank", "feat_norm_mean", "feat_norm_std",
    )
    out = []
    for (objective, epoch), rows in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][0])):
        summary = {"objective": objective, "epoch": epoch, "n": len(rows)}
        for metric in metrics:
            summary[f"mean_{metric}"] = _mean(rows, metric)
            summary[f"std_{metric}"] = _std(rows, metric)
        out.append(summary)
    return out


def main() -> None:
    RUNS.mkdir(exist_ok=True)
    frozen, timing, mechanism, finals = collect()
    thresholds = threshold_rows(frozen, timing)
    speeds = speed_rows(thresholds)
    backup_speeds = speed_rows(thresholds, sigreg_prefix="backup_")
    summaries = summary_rows(finals)
    milestones = promotion_milestone_rows(frozen)
    backup_milestones = promotion_milestone_rows(frozen, run_prefix="backup_")
    for name, rows in (
        ("frozen_trajectories.csv", frozen), ("timing.csv", timing),
        ("mechanism.csv", mechanism), ("final_runs.csv", finals),
        ("threshold_crossings.csv", thresholds), ("paired_speedups.csv", speeds),
        ("paired_speedups_backup.csv", backup_speeds),
        ("summary_by_arm.csv", summaries),
        ("promotion_milestones.csv", milestones),
        ("backup_milestones.csv", backup_milestones),
    ):
        _write(RUNS / name, rows)

    def fmt(value: object, digits: int = 3) -> str:
        number = _number(value)
        return f"{number:.{digits}f}" if math.isfinite(number) else "-"

    lines = ["# Results", "", "## Final metrics", "",
        "| arm | objective | LR / lambda / warmup | n | ridge | p100 | kNN-20 | C100 kNN / probe | rank / norm-rank | std / HSIC | norm mean / std |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['arm_id']} | {row['objective']} | {fmt(row['lr'], 4)} / "
            f"{fmt(row['bstat_lambda'], 3)} / {row['warmup_epochs']} | {row['n']} | "
            f"{fmt(row['mean_ridge'])} | {fmt(row['mean_p100'])} | {fmt(row['mean_knn20'])} | "
            f"{fmt(row['mean_c100_knn'])} / {fmt(row['mean_c100_probe'])} | "
            f"{fmt(row['mean_eff_rank'], 1)} / {fmt(row['mean_norm_eff_rank'], 1)} | "
            f"{fmt(row['mean_std'])} / {fmt(row['mean_hsic'])} | "
            f"{fmt(row['mean_feat_norm_mean'], 2)} / {fmt(row['mean_feat_norm_std'], 2)} |"
        )
    lines += ["", "## Promotion milestones", "",
        "| epoch | objective | n | ridge | kNN-20 | C100 kNN / probe | rank / norm-rank | std / HSIC | norm mean / std |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in milestones:
        def spread(metric: str, digits: int = 3) -> str:
            mean = _number(row[f"mean_{metric}"])
            std = _number(row[f"std_{metric}"])
            if not math.isfinite(mean):
                return "-"
            result = f"{mean:.{digits}f}"
            return f"{result} +/- {std:.{digits}f}" if math.isfinite(std) else result

        lines.append(
            f"| {row['epoch']} | {row['objective']} | {row['n']} | "
            f"{spread('ridge')} | {spread('knn20')} | "
            f"{spread('c100_knn')} / {spread('c100_probe')} | "
            f"{fmt(row['mean_eff_rank'], 1)} / {fmt(row['mean_norm_eff_rank'], 1)} | "
            f"{fmt(row['mean_std'])} / {fmt(row['mean_hsic'])} | "
            f"{fmt(row['mean_feat_norm_mean'], 2)} / {fmt(row['mean_feat_norm_std'], 2)} |"
        )
    lines += ["", "## Robust SIGReg backup milestones", "",
        "This is the predeclared LR-0.001 runner-up, launched after the promoted LR-0.003 arm showed seed instability.", "",
        "| epoch | objective | n | ridge | kNN-20 | C100 kNN / probe | rank / norm-rank | std / HSIC | norm mean / std |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in backup_milestones:
        def spread(metric: str, digits: int = 3) -> str:
            mean = _number(row[f"mean_{metric}"])
            std = _number(row[f"std_{metric}"])
            if not math.isfinite(mean):
                return "-"
            result = f"{mean:.{digits}f}"
            return f"{result} +/- {std:.{digits}f}" if math.isfinite(std) else result

        lines.append(
            f"| {row['epoch']} | {row['objective']} | {row['n']} | "
            f"{spread('ridge')} | {spread('knn20')} | "
            f"{spread('c100_knn')} / {spread('c100_probe')} | "
            f"{fmt(row['mean_eff_rank'], 1)} / {fmt(row['mean_norm_eff_rank'], 1)} | "
            f"{fmt(row['mean_std'])} / {fmt(row['mean_hsic'])} | "
            f"{fmt(row['mean_feat_norm_mean'], 2)} / {fmt(row['mean_feat_norm_std'], 2)} |"
        )
    lines += ["", "## Time to quality", "",
        "Predeclared thresholds are reported in full; blank crossings are right-censored.", "",
        "| metric | threshold | seed | epoch speedup | GPU-time speedup | end-to-end speedup | VN/SIG crossed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in speeds:
        fmt = lambda key: "-" if row.get(key, "") == "" else f"{float(row[key]):.2f}x"
        lines.append(
            f"| {row['metric']} | {float(row['threshold']):.2f} | {row['seed']} | "
            f"{fmt('speedup_epoch')} | {fmt('speedup_gpu_seconds')} | {fmt('speedup_end_to_end_seconds')} | "
            f"{row['vn_crossed']}/{row['sigreg_crossed']} |"
        )
    lines += ["", "## Robust SIGReg backup time to quality", "",
        "The VN arm is unchanged; SIGReg uses the stable LR-0.001 runner-up. This post-instability comparison is reported separately from the predeclared primary table.", "",
        "| metric | threshold | seed | epoch speedup | GPU-time speedup | end-to-end speedup | VN/SIG crossed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in backup_speeds:
        fmt = lambda key: "-" if row.get(key, "") == "" else f"{float(row[key]):.2f}x"
        lines.append(
            f"| {row['metric']} | {float(row['threshold']):.2f} | {row['seed']} | "
            f"{fmt('speedup_epoch')} | {fmt('speedup_gpu_seconds')} | {fmt('speedup_end_to_end_seconds')} | "
            f"{row['vn_crossed']}/{row['sigreg_crossed']} |"
        )
    (BASE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE, text=True).strip()
    (BASE / "COMMIT.txt").write_text(commit + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
