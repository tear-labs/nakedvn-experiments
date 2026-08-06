"""Collect Exp31 training, frozen IN-100, C100 transfer, timing, DDP demo,
threshold crossings, and paired VN-vs-SIGReg speedups from logs/ into runs/.

Predeclared time-to-quality ladders (fixed before the promote phase; see
notes.md): frozen IN-100 ridge top-1 and cosine kNN-20 top-1.
"""
from __future__ import annotations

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

RIDGE_THRESHOLDS = (0.40, 0.50, 0.60, 0.70)
KNN_THRESHOLDS = (0.30, 0.40, 0.50, 0.60)

PREFIXES = {
    "[METRICS] ": "learning_curves.csv",
    "[TIMING] ": "timing.csv",
    "[IMAGENET100_RIDGE] ": "imagenet100_ridge.csv",
    "[C100_TRANSFER] ": "c100_transfer.csv",
    "[CHUNK_FINAL] ": "final_runs.csv",
    "[DDP_EQUIV] ": "ddp_equiv_raw.csv",
    "[DDP_TIMING] ": "ddp_timing_raw.csv",
}

# Dedup keys per table; "run"/seed-aware so multi-seed rows never clobber
# (the Exp19 collector keyed timing on profile only and lost seed rows).
DEDUP_KEYS = {
    "learning_curves.csv": ("run", "epoch"),
    "timing.csv": ("run", "epoch"),
    "imagenet100_ridge.csv": ("run_tag", "checkpoint_epoch", "checkpoint_sha256"),
    "c100_transfer.csv": ("run_tag", "checkpoint_epoch", "checkpoint_sha256"),
    "final_runs.csv": ("run", "profile", "target_epoch"),
    "ddp_equiv_raw.csv": ("precision", "world_size", "batch_per_gpu"),
    "ddp_timing_raw.csv": ("objective", "world_size", "batch_per_gpu"),
}


def _write(name: str, rows: list[dict]) -> None:
    keys = sorted({key for row in rows for key in row}) if rows else ["run"]
    with (RUNS / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n", extrasaction="ignore")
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


def _std(rows: list[dict], key: str) -> float:
    values = [_number(row.get(key)) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    return statistics.stdev(values) if len(values) > 1 else float("nan")


def _deduplicate(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    """Keep the last copy, so recovery logs supersede earlier fetched logs."""
    unique = {}
    for row in rows:
        unique[tuple(str(row.get(key, "")) for key in keys)] = row
    return list(unique.values())


def _seed_of(run: str) -> str:
    match = re.search(r"_s(\d+)$", run)
    return match.group(1) if match else ""


def _reconstruct_timing(rows: list[dict]) -> list[dict]:
    """Make cumulative timers continuous when a checkpoint resumes in a new
    process (screen chunk -> promote chunk, or a pod-death restart)."""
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


def collect() -> dict[str, list[dict]]:
    tables: dict[str, list[dict]] = {name: [] for name in PREFIXES.values()}
    decoder = json.JSONDecoder()
    for path in sorted(LOGS.glob("*.log")):
        text = path.read_text(encoding="utf-8", errors="replace")
        # Parallel arms tee'ing to one console can concatenate two prefixed
        # records onto one physical line; scan markers and raw-decode one JSON
        # object per marker instead of assuming one record per line.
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
    for name, rows in tables.items():
        tables[name] = _deduplicate(rows, DEDUP_KEYS[name])
    tables["timing.csv"] = _reconstruct_timing(tables["timing.csv"])
    for name in ("learning_curves.csv", "timing.csv"):
        tables[name].sort(key=lambda row: (str(row.get("run", "")), int(_number(row.get("epoch", 0)))))
    for name in ("imagenet100_ridge.csv", "c100_transfer.csv"):
        tables[name].sort(
            key=lambda row: (str(row.get("run_tag", "")), int(_number(row.get("checkpoint_epoch", 0))))
        )
    return tables


def frozen_rows(ridge_table: list[dict]) -> list[dict]:
    """Normalize frozen evals: 1-indexed epoch aligned with [TIMING] epochs."""
    rows = []
    for row in ridge_table:
        run = str(row.get("run_tag", ""))
        rows.append({
            "run": run,
            "objective": row.get("arm", ""),
            "seed": _seed_of(run),
            "lr": row.get("lr", ""),
            "checkpoint_epoch": int(_number(row.get("checkpoint_epoch", 0))),
            "epoch": int(_number(row.get("checkpoint_epoch", 0))) + 1,
            "ridge": _number(row.get("ridge_validation_top1")),
            "knn20": _number(row.get("knn_validation_top1")),
            "eff_rank": _number(row.get("rankme")),
            "mean_dim_std": _number(row.get("mean_dim_std")),
            "min_dim_std": _number(row.get("min_dim_std")),
            "mean_feature_norm": _number(row.get("mean_feature_norm")),
        })
    rows.sort(key=lambda row: (row["run"], row["epoch"]))
    return rows


def selected_promote_runs() -> dict[str, str] | None:
    """The screen decision is committed as runs/selected_lrs.json before the
    promote phase; pairing only ever uses the promoted arms."""
    path = RUNS / "selected_lrs.json"
    if not path.exists():
        return None
    selected = json.loads(path.read_text(encoding="utf-8"))
    return {
        "nakedvn_avgfree": f"in100-vn-lr{float(selected['nakedvn_avgfree']):g}_s",
        "sigreg": f"in100-sigreg-lr{float(selected['sigreg']):g}_s",
    }


def threshold_rows(frozen: list[dict], timing: list[dict]) -> list[dict]:
    prefixes = selected_promote_runs()
    if prefixes is None:
        return []
    timing_by_run_epoch = {
        (str(row["run"]), int(row["epoch"])): row for row in timing
    }
    rows = []
    promoted = [
        row for row in frozen
        if any(str(row["run"]).startswith(prefix) for prefix in prefixes.values())
    ]
    for run in sorted({str(row["run"]) for row in promoted}):
        trajectory = sorted(
            (row for row in promoted if row["run"] == run), key=lambda row: int(row["epoch"])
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
                    "metric": metric, "threshold": threshold,
                    "crossed": int(crossing is not None), "epoch": epoch if crossing else "",
                    "right_censor_epoch": "" if crossing else epoch,
                    "right_censor_gpu_seconds": (
                        "" if crossing else timing_row.get("cumulative_gpu_seconds", "")
                    ),
                    "steps": int(_number(timing_row.get("steps", 0))) * epoch if crossing else "",
                    "images": timing_row.get("images", "") if crossing else "",
                    "gpu_seconds": timing_row.get("cumulative_gpu_seconds", "") if crossing else "",
                    "train_seconds": timing_row.get("cumulative_train_seconds", "") if crossing else "",
                    "end_to_end_seconds": timing_row.get("end_to_end_seconds", "") if crossing else "",
                })
    return rows


def speed_rows(thresholds: list[dict]) -> list[dict]:
    grouped: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in thresholds:
        grouped[(row["seed"], row["metric"], row["threshold"])][str(row["objective"])] = row
    out = []
    for (seed, metric, threshold), arms in sorted(grouped.items()):
        vn = arms.get("nakedvn_avgfree")
        sig = arms.get("sigreg")
        if not vn or not sig:
            continue
        row = {"seed": seed, "metric": metric, "threshold": threshold}
        row["vn_crossed"] = vn["crossed"]
        row["sigreg_crossed"] = sig["crossed"]
        for label, arm in (("vn", vn), ("sigreg", sig)):
            row[f"{label}_gpu_seconds"] = arm.get("gpu_seconds", "")
            row[f"{label}_right_censor_gpu_seconds"] = arm.get(
                "right_censor_gpu_seconds", ""
            )
        for unit in ("epoch", "steps", "images", "gpu_seconds", "train_seconds", "end_to_end_seconds"):
            numerator, denominator = _number(sig.get(unit)), _number(vn.get(unit))
            row[f"speedup_{unit}"] = numerator / denominator if denominator > 0 and math.isfinite(numerator) else ""
        out.append(row)
    return out


def milestone_rows(frozen: list[dict], c100: list[dict]) -> list[dict]:
    prefixes = selected_promote_runs()
    if prefixes is None:
        return []
    transfer = {
        (str(row.get("run_tag", "")), int(_number(row.get("checkpoint_epoch", -1)))): row
        for row in c100
    }
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in frozen:
        if any(str(row["run"]).startswith(prefix) for prefix in prefixes.values()):
            grouped[(str(row["objective"]), int(row["epoch"]))].append(row)
    out = []
    for (objective, epoch), rows in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][0])):
        summary = {"objective": objective, "epoch": epoch, "n": len(rows)}
        for metric in ("ridge", "knn20", "eff_rank", "mean_dim_std", "mean_feature_norm"):
            summary[f"mean_{metric}"] = _mean(rows, metric)
            summary[f"std_{metric}"] = _std(rows, metric)
        transfers = [
            transfer[(str(row["run"]), row["checkpoint_epoch"])]
            for row in rows
            if (str(row["run"]), row["checkpoint_epoch"]) in transfer
        ]
        summary["n_c100"] = len(transfers)
        summary["mean_c100_probe"] = _mean(transfers, "ridge_test_top1")
        summary["mean_c100_knn"] = _mean(transfers, "knn_test_top1")
        out.append(summary)
    return out


def summary_by_arm(frozen: list[dict], c100: list[dict], thresholds: list[dict]) -> list[dict]:
    prefixes = selected_promote_runs()
    if prefixes is None:
        return []
    transfer = {
        (str(row.get("run_tag", "")), int(_number(row.get("checkpoint_epoch", -1)))): row
        for row in c100
    }
    promoted = [
        row for row in frozen
        if any(str(row["run"]).startswith(prefix) for prefix in prefixes.values())
    ]
    if not promoted:
        return []
    final_epoch = max(row["epoch"] for row in promoted)
    summary = []
    for objective in ("nakedvn_avgfree", "sigreg"):
        rows = [
            row for row in promoted
            if row["objective"] == objective and row["epoch"] == final_epoch
        ]
        if not rows:
            continue
        transfers = [
            transfer[(str(row["run"]), row["checkpoint_epoch"])]
            for row in rows
            if (str(row["run"]), row["checkpoint_epoch"]) in transfer
        ]
        entry = {
            "arm_id": objective, "arm": objective, "n": len(rows), "epochs": final_epoch,
            "in100_frozen_ridge_top1": _mean(rows, "ridge"),
            "p100": _mean(rows, "ridge"), "p100_std": _std(rows, "ridge"),
            "in100_knn20": _mean(rows, "knn20"), "in100_knn20_std": _std(rows, "knn20"),
            "c100_probe": _mean(transfers, "ridge_test_top1"),
            "c100_probe_std": _std(transfers, "ridge_test_top1"),
            "c100_knn": _mean(transfers, "knn_test_top1"),
            "c100_knn_std": _std(transfers, "knn_test_top1"),
            "eff_rank": _mean(rows, "eff_rank"), "eff_rank_std": _std(rows, "eff_rank"),
            "mean_dim_std": _mean(rows, "mean_dim_std"),
            "mean_feature_norm": _mean(rows, "mean_feature_norm"),
        }
        arm_thresholds = [row for row in thresholds if row["objective"] == objective]
        for metric, ladder in (("ridge", RIDGE_THRESHOLDS), ("knn20", KNN_THRESHOLDS)):
            for threshold in ladder:
                cell = [
                    row for row in arm_thresholds
                    if row["metric"] == metric and row["threshold"] == threshold
                ]
                crossed = [row for row in cell if row["crossed"]]
                tag = f"{metric}_{threshold:g}"
                entry[f"crossed_{tag}"] = f"{len(crossed)}/{len(cell)}" if cell else ""
                entry[f"mean_epochs_to_{tag}"] = _mean(crossed, "epoch")
                entry[f"mean_gpu_hours_to_{tag}"] = _mean(crossed, "gpu_seconds") / 3600.0
                observed = []
                for row in cell:
                    value = row.get("gpu_seconds") if row.get("crossed") else row.get(
                        "right_censor_gpu_seconds"
                    )
                    observed.append({"observed_gpu_seconds": value})
                entry[f"lower_bound_mean_gpu_hours_to_{tag}"] = (
                    _mean(observed, "observed_gpu_seconds") / 3600.0
                )
        summary.append(entry)
    return summary


def ddp_demo_rows(equiv: list[dict], timing: list[dict], failure_text: str = "") -> list[dict]:
    rows = [{"kind": "equiv", **row} for row in equiv]
    rows += [{"kind": "timing", **row} for row in timing]
    by_objective = {str(row.get("objective", "")): row for row in timing}
    vn = by_objective.get("vn-cov-ddp")
    sig = by_objective.get("sigreg-ddp")
    if vn and sig and _number(sig.get("mean_step_ms")) > 0:
        overhead = (
            _number(vn.get("mean_step_ms")) - _number(sig.get("mean_step_ms"))
        ) / _number(sig.get("mean_step_ms"))
        rows.append({
            "kind": "overhead",
            "objective": "vn-cov-ddp_vs_sigreg-ddp",
            "world_size": vn.get("world_size", ""),
            "batch_per_gpu": vn.get("batch_per_gpu", ""),
            "overhead_pct": 100.0 * overhead,
        })
    if not rows and "ProcessGroupNCCL's watchdog got stuck" in failure_text:
        rows.append({
            "kind": "failure",
            "stage": "equivalence",
            "reason": "NCCL watchdog during full-batch Gram eigendecomposition",
            "accepted": 0,
        })
    return rows


def _fmt(value: object, digits: int = 4) -> str:
    number = _number(value)
    return f"{number:.{digits}f}" if math.isfinite(number) else "-"


def write_results_md(speedups, milestones, summary, ddp) -> None:
    lines = ["# Exp31 Results — ImageNet-100 ViT-S time-to-quality", ""]
    if summary:
        lines += [
            "## Final frozen results (promoted arms)", "",
            "Values are mean ± sample standard deviation at epoch "
            f"{summary[0]['epochs']}.", "",
            "| arm | n | IN-100 ridge | IN-100 kNN-20 | C100 ridge | C100 kNN | RankMe |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in summary:
            def pm(mean, std):
                return f"{_fmt(mean)} ± {_fmt(std)}"

            lines.append(
                f"| {row['arm']} | {row['n']} | {pm(row['p100'], row['p100_std'])} | "
                f"{pm(row['in100_knn20'], row['in100_knn20_std'])} | "
                f"{pm(row['c100_probe'], row['c100_probe_std'])} | "
                f"{pm(row['c100_knn'], row['c100_knn_std'])} | "
                f"{pm(row['eff_rank'], row['eff_rank_std'])} |"
            )
        lines.append("")
    if speedups:
        lines += [
            "## Paired time-to-threshold speedups (SIGReg / VN)", "",
            "A dash means at least one paired arm did not cross; the row remains "
            "right-censored and no speedup is imputed.", "",
            "| metric | threshold | seed | epoch speedup | GPU-time speedup | end-to-end speedup | VN/SIG crossed |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for row in speedups:
            lines.append(
                f"| {row['metric']} | {row['threshold']:g} | {row['seed']} | "
                f"{_fmt(row.get('speedup_epoch'), 2)} | {_fmt(row.get('speedup_gpu_seconds'), 2)} | "
                f"{_fmt(row.get('speedup_end_to_end_seconds'), 2)} | "
                f"{row['vn_crossed']}/{row['sigreg_crossed']} |"
            )
        lines.append("")
    if milestones:
        lines += [
            "## Promotion milestones (mean over seeds)", "",
            "| objective | epoch | n | IN-100 ridge | IN-100 kNN-20 | RankMe |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in milestones:
            lines.append(
                f"| {row['objective']} | {row['epoch']} | {row['n']} | "
                f"{_fmt(row['mean_ridge'])} | {_fmt(row['mean_knn20'])} | "
                f"{_fmt(row['mean_eff_rank'], 2)} |"
            )
        lines.append("")
    if ddp:
        lines += ["## DDP demo (covariance all-reduce VN)", ""]
        for row in ddp:
            if row["kind"] == "equiv":
                lines.append(
                    f"- equivalence {row.get('precision')}: rel diff "
                    f"{_number(row.get('rel_diff')):.3g} (pass={row.get('pass')})"
                )
            elif row["kind"] == "timing":
                lines.append(
                    f"- step time {row.get('objective')}: "
                    f"{_fmt(row.get('mean_step_ms'), 1)} ms (world {row.get('world_size')}, "
                    f"batch/GPU {row.get('batch_per_gpu')})"
                )
            elif row["kind"] == "overhead":
                lines.append(
                    f"- VN-DDP step-time overhead vs SIGReg-DDP: "
                    f"{_fmt(row.get('overhead_pct'), 2)}%"
                )
            elif row["kind"] == "failure":
                lines.append(
                    f"- not accepted: {row.get('reason')} (stage={row.get('stage')})"
                )
        lines.append("")
    if not summary:
        lines += ["Frozen milestone evaluations are pending until checkpoints exist.", ""]
    (BASE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    RUNS.mkdir(exist_ok=True)
    tables = collect()
    frozen = frozen_rows(tables["imagenet100_ridge.csv"])
    thresholds = threshold_rows(frozen, tables["timing.csv"])
    speedups = speed_rows(thresholds)
    milestones = milestone_rows(frozen, tables["c100_transfer.csv"])
    summary = summary_by_arm(frozen, tables["c100_transfer.csv"], thresholds)
    ddp_log = LOGS / "_ddp_demo.log"
    ddp_failure_text = (
        ddp_log.read_text(encoding="utf-8", errors="replace") if ddp_log.exists() else ""
    )
    ddp = ddp_demo_rows(
        tables.pop("ddp_equiv_raw.csv"),
        tables.pop("ddp_timing_raw.csv"),
        ddp_failure_text,
    )
    for name, rows in tables.items():
        _write(name, rows)
    _write("frozen_trajectories.csv", frozen)
    _write("threshold_crossings.csv", thresholds)
    _write("paired_speedups.csv", speedups)
    _write("milestones.csv", milestones)
    _write("summary_by_arm.csv", summary)
    _write("ddp_demo.csv", ddp)
    write_results_md(speedups, milestones, summary, ddp)

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE, text=True).strip()
    (BASE / "COMMIT.txt").write_text(commit + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
