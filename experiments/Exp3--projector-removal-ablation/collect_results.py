"""Parse Paper Exp3 projector-removal logs and import frozen legacy controls."""
from __future__ import annotations

import ast
import csv
import math
import re
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path


BASE = Path(__file__).resolve().parent
LOGS = BASE / "logs"
RUNS = BASE / "runs"
RESULTS = BASE / "RESULTS.md"
COMMIT = BASE / "COMMIT.txt"

RUN_FIELDS = [
    "run", "arm_id", "objective", "loss_substrate", "eval_substrate",
    "projector_depth", "seed", "lr", "epochs", "bstat_lambda",
    "align_weight", "entropy_weight", "norm_var_weight", "eval_feature_norm",
    "lowpass_kernel", "lowpass_steps",
    "lowpass_mix", "p1", "p10", "p100", "p100_mlp", "knn20", "c100_knn",
    "c100_probe", "c100_mlp_probe", "eff_rank", "std", "hsic", "norm_eff_rank",
    "top1_mass", "top5_mass", "feat_norm_mean", "feat_norm_std",
    "eval_regime", "train_cap", "probe_epochs", "source_experiment",
    "source_commit",
]
EPOCH_FIELDS = [
    "run", "epoch", "loss", "online_acc", "lr", "inv", "reg", "align",
    "entropy", "raw_disagree", "raw_resid", "eff_content", "norm_var",
    "log_norm_mean", "log_norm_std",
]
FROZEN_FIELDS = [
    "run", "arm_id", "objective", "loss_substrate", "eval_substrate",
    "projector_depth", "seed", "lr", "epochs", "bstat_lambda",
    "align_weight", "entropy_weight", "norm_var_weight", "eval_feature_norm",
    "lowpass_kernel", "lowpass_steps",
    "lowpass_mix", "eval_regime", "epoch", "train_cap", "probe_epochs",
    "p1", "p10", "p100", "p100_mlp", "knn20", "c100_knn", "c100_probe",
    "c100_mlp_probe", "eff_rank", "std", "hsic", "norm_eff_rank", "top1_mass",
    "top5_mass", "feat_norm_mean", "feat_norm_std",
]
SUMMARY_FIELDS = [
    "arm_id", "arm", "n", "seeds", "objective", "loss_substrate",
    "eval_substrate", "projector_depth", "lr", "epochs", "bstat_lambda",
    "align_weight", "entropy_weight", "norm_var_weight", "eval_feature_norm",
    "mean_p100", "sd_p100", "se_p100",
    "mean_p100_mlp", "sd_p100_mlp", "se_p100_mlp",
    "mean_knn20", "sd_knn20", "se_knn20", "mean_c100_probe",
    "sd_c100_probe", "se_c100_probe", "mean_c100_mlp_probe",
    "sd_c100_mlp_probe", "se_c100_mlp_probe", "mean_c100_knn", "sd_c100_knn",
    "se_c100_knn", "mean_eff_rank", "sd_eff_rank", "mean_norm_eff_rank",
    "mean_top1_mass", "mean_top5_mass", "mean_feat_norm_std",
]
PAIRED_FIELDS = ["comparison", "metric", "n", "mean_delta", "sd_delta"]

ARM_LABELS = {
    "avgfree_proj_lr1e2_h1": "NEW cell: avg-free NakedVN through projector, lr 1e-2",
    "avgfree_proj_lr3e3_h1": "NEW cell: avg-free NakedVN through projector, lr 3e-3",
    "sigreg_backbone_lr3e3_lam002": "NEW cell: head-free SIGReg on backbone, lr 3e-3",
    "sigreg_backbone_lr1e2_lam002": "NEW cell: head-free SIGReg on backbone, lr 1e-2 sentinel",
    "avgfree_lr1e2_h1": "Exp32 control: avg-free NakedVN on backbone (head-free)",
    "sigreg_lr3e3_lam002": "Exp32 control: tuned SIGReg through projector",
    "sigreg_proj_lr1e2_lam002": "Audit closure: SIGReg through projector at the winner's lr 1e-2",
    "raw_eval_lr1e2_h1": "Exp34 sentinel: avg-free backbone rerun in this code path",
}
PAIRED_COMPARISONS = [
    ("avgfree_proj_lr1e2_h1", "avgfree_lr1e2_h1"),
    ("avgfree_proj_lr3e3_h1", "avgfree_lr1e2_h1"),
    ("avgfree_proj_lr1e2_h1", "sigreg_lr3e3_lam002"),
    ("avgfree_proj_lr3e3_h1", "sigreg_lr3e3_lam002"),
    ("sigreg_backbone_lr3e3_lam002", "sigreg_lr3e3_lam002"),
    ("sigreg_backbone_lr3e3_lam002", "avgfree_lr1e2_h1"),
    ("avgfree_proj_lr1e2_h1", "avgfree_proj_lr3e3_h1"),
    ("avgfree_proj_lr1e2_h1", "sigreg_proj_lr1e2_lam002"),
    ("sigreg_proj_lr1e2_lam002", "sigreg_lr3e3_lam002"),
]
# Imported control rows are immutable snapshots from legacy paper Exp32/Exp34.
IMPORT_ARMS: dict[Path, set[str]] = {
    BASE / "imports" / "exp32_final_runs.csv": {
        "avgfree_lr1e2_h1",
        "sigreg_lr3e3_lam002",
    },
    BASE / "imports" / "exp34_final_runs.csv": {
        "raw_eval_lr1e2_h1",
    },
}
KEY_METRICS = ["p100", "p100_mlp", "knn20", "c100_probe", "c100_mlp_probe", "c100_knn"]


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=BASE, text=True).strip()
    except Exception:
        return "unknown"


def _float(value: object) -> float:
    try:
        return float(str(value))
    except Exception:
        return float("nan")


def _fmt(value: object, digits: int = 4) -> str:
    v = _float(value)
    return "-" if math.isnan(v) else f"{v:.{digits}f}"


def _metric(line: str, key: str) -> str:
    m = re.search(rf"\b{re.escape(key)}=([0-9.eE+-]+)", line)
    return m.group(1) if m else ""


def _value(line: str, key: str) -> str:
    m = re.search(rf"\b{re.escape(key)}=([^ ]+)", line)
    return m.group(1) if m else ""


def _config_value(value: object) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _seed(run: str) -> str:
    m = re.search(r"_s([0-9]+)$", run)
    return m.group(1) if m else ""


def _arm_id(run: str) -> str:
    return re.sub(r"_s[0-9]+$", "", run)


def _empty(run: str) -> dict[str, str]:
    return {
        **{k: "" for k in RUN_FIELDS},
        "run": run,
        "arm_id": _arm_id(run),
        "seed": _seed(run),
        "source_experiment": "paper_experiments/Exp3--projector-removal-ablation",
        "source_commit": _git_commit(),
    }


def _parse_log(path: Path) -> tuple[dict[str, str] | None, list[dict[str, str]], list[dict[str, str]]]:
    run = path.stem.removeprefix("_launch_")
    row = _empty(run)
    epochs: list[dict[str, str]] = []
    frozen: list[dict[str, str]] = []
    complete = False

    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if line.startswith("[CONFIG] "):
            try:
                cfg = ast.literal_eval(line.removeprefix("[CONFIG] ").strip())
            except Exception:
                cfg = {}
            for key in (
                "objective", "loss_substrate", "eval_substrate", "projector_depth",
                "seed", "lr", "epochs", "bstat_lambda", "align_weight",
                "entropy_weight", "norm_var_weight", "eval_feature_norm",
                "lowpass_kernel", "lowpass_steps", "lowpass_mix", "probe_epochs",
            ):
                if key in cfg:
                    row[key] = _config_value(cfg[key])
        elif line.startswith("[epoch "):
            m = re.match(r"\[epoch ([0-9]+)\]", line)
            if not m:
                continue
            erow = {k: "" for k in EPOCH_FIELDS}
            erow["run"] = run
            erow["epoch"] = m.group(1)
            for key in EPOCH_FIELDS[2:]:
                erow[key] = _metric(line, key)
            epochs.append(erow)
        elif line.startswith("[FROZEN-EVAL] "):
            frow = {k: "" for k in FROZEN_FIELDS}
            frow["run"] = run
            frow["arm_id"] = _arm_id(run)
            frow["eval_regime"] = "checkpoint"
            for key in FROZEN_FIELDS:
                if key in row:
                    frow[key] = row.get(key, "")
            for key in (
                "epoch", "train_cap", "probe_epochs", "p1", "p10", "p100",
                "p100_mlp", "knn20", "c100_knn", "c100_probe", "c100_mlp_probe",
                "eff_rank", "std", "hsic", "norm_eff_rank", "top1_mass",
                "top5_mass", "feat_norm_mean", "feat_norm_std",
            ):
                frow[key] = _metric(line, key)
            frozen.append(frow)
        elif line.startswith("[FINAL] "):
            complete = True
            row["eval_regime"] = "final"
            row["train_cap"] = "full"
            for key in (
                "run", "objective", "loss_substrate", "eval_substrate",
                "eval_feature_norm", "lowpass_kernel",
            ):
                value = _value(line, key)
                if value:
                    row[key] = value
            for key in (
                "projector_depth", "seed", "lr", "epochs", "bstat_lambda",
                "align_weight", "entropy_weight", "norm_var_weight",
                "lowpass_steps", "lowpass_mix",
                "p1", "p10", "p100", "p100_mlp", "knn20", "c100_knn",
                "c100_probe", "c100_mlp_probe", "eff_rank", "std", "hsic",
                "probe_epochs", "norm_eff_rank", "top1_mass", "top5_mass",
                "feat_norm_mean", "feat_norm_std",
            ):
                value = _metric(line, key)
                if value:
                    row[key] = value
            if row.get("run") and row["run"] != run:
                run = row["run"]
                row["arm_id"] = _arm_id(run)
                row["seed"] = _seed(run)
    return (row if complete else None), epochs, frozen


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _vals(rows: list[dict[str, str]], key: str) -> list[float]:
    return [v for v in (_float(row.get(key, "")) for row in rows) if not math.isnan(v)]


def _mean(rows: list[dict[str, str]], key: str) -> float:
    vals = _vals(rows, key)
    return statistics.mean(vals) if vals else float("nan")


def _sd(rows: list[dict[str, str]], key: str) -> float:
    vals = _vals(rows, key)
    return statistics.stdev(vals) if len(vals) > 1 else 0.0


def _se(rows: list[dict[str, str]], key: str) -> float:
    vals = _vals(rows, key)
    return statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0


def _summaries(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["arm_id"]].append(row)

    out = []
    for arm_id, group in sorted(groups.items(), key=lambda kv: _mean(kv[1], "p100"), reverse=True):
        first = group[0]
        out.append({
            "arm_id": arm_id,
            "arm": ARM_LABELS.get(arm_id, arm_id),
            "n": str(len(group)),
            "seeds": ",".join(sorted(row.get("seed", "") for row in group)),
            "objective": first.get("objective", ""),
            "loss_substrate": first.get("loss_substrate", ""),
            "eval_substrate": first.get("eval_substrate", ""),
            "projector_depth": first.get("projector_depth", ""),
            "lr": first.get("lr", ""),
            "epochs": first.get("epochs", ""),
            "bstat_lambda": first.get("bstat_lambda", ""),
            "align_weight": first.get("align_weight", ""),
            "entropy_weight": first.get("entropy_weight", ""),
            "norm_var_weight": first.get("norm_var_weight", ""),
            "eval_feature_norm": first.get("eval_feature_norm", ""),
            "mean_p100": f"{_mean(group, 'p100'):.6f}",
            "sd_p100": f"{_sd(group, 'p100'):.6f}",
            "se_p100": f"{_se(group, 'p100'):.6f}",
            "mean_p100_mlp": f"{_mean(group, 'p100_mlp'):.6f}",
            "sd_p100_mlp": f"{_sd(group, 'p100_mlp'):.6f}",
            "se_p100_mlp": f"{_se(group, 'p100_mlp'):.6f}",
            "mean_knn20": f"{_mean(group, 'knn20'):.6f}",
            "sd_knn20": f"{_sd(group, 'knn20'):.6f}",
            "se_knn20": f"{_se(group, 'knn20'):.6f}",
            "mean_c100_probe": f"{_mean(group, 'c100_probe'):.6f}",
            "sd_c100_probe": f"{_sd(group, 'c100_probe'):.6f}",
            "se_c100_probe": f"{_se(group, 'c100_probe'):.6f}",
            "mean_c100_mlp_probe": f"{_mean(group, 'c100_mlp_probe'):.6f}",
            "sd_c100_mlp_probe": f"{_sd(group, 'c100_mlp_probe'):.6f}",
            "se_c100_mlp_probe": f"{_se(group, 'c100_mlp_probe'):.6f}",
            "mean_c100_knn": f"{_mean(group, 'c100_knn'):.6f}",
            "sd_c100_knn": f"{_sd(group, 'c100_knn'):.6f}",
            "se_c100_knn": f"{_se(group, 'c100_knn'):.6f}",
            "mean_eff_rank": f"{_mean(group, 'eff_rank'):.6f}",
            "sd_eff_rank": f"{_sd(group, 'eff_rank'):.6f}",
            "mean_norm_eff_rank": f"{_mean(group, 'norm_eff_rank'):.6f}",
            "mean_top1_mass": f"{_mean(group, 'top1_mass'):.6f}",
            "mean_top5_mass": f"{_mean(group, 'top5_mass'):.6f}",
            "mean_feat_norm_std": f"{_mean(group, 'feat_norm_std'):.6f}",
        })
    return out


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _imported_controls() -> list[dict[str, str]]:
    out = []
    for path, arm_ids in IMPORT_ARMS.items():
        rows = [row for row in _read_csv(path) if row.get("arm_id", "") in arm_ids]
        if not rows:
            print(f"[IMPORT-WARN] no control rows for {sorted(arm_ids)} in {path}")
        for row in rows:
            mapped = {k: row.get(k, "") for k in RUN_FIELDS}
            if not mapped["source_experiment"]:
                mapped["source_experiment"] = str(path.parent.parent.relative_to(BASE.parent.parent))
            out.append(mapped)
    return out


def _paired_deltas(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    by_arm_seed = {(row["arm_id"], row["seed"]): row for row in rows}
    out = []
    for a, b in PAIRED_COMPARISONS:
        seeds = sorted({seed for arm, seed in by_arm_seed if arm == a} & {seed for arm, seed in by_arm_seed if arm == b})
        for metric in KEY_METRICS:
            vals = [_float(by_arm_seed[(a, seed)].get(metric, "")) - _float(by_arm_seed[(b, seed)].get(metric, "")) for seed in seeds]
            vals = [v for v in vals if not math.isnan(v)]
            if not vals:
                continue
            out.append({
                "comparison": f"{a} - {b}",
                "metric": metric,
                "n": str(len(vals)),
                "mean_delta": f"{statistics.mean(vals):.6f}",
                "sd_delta": f"{statistics.stdev(vals) if len(vals) > 1 else 0.0:.6f}",
            })
    return out


def _write_results(rows: list[dict[str, str]], summaries: list[dict[str, str]], frozen: list[dict[str, str]], paired: list[dict[str, str]]) -> None:
    lines = [
        "# Paper Exp3 RESULTS - Projector Removal Ablation",
        "",
        f"Paper collector commit: `{_git_commit()}` (`COMMIT.txt`).",
        "",
        "Primary read: does the loss substrate (projector vs backbone), not the objective, carry the C100 transfer gap?",
        "Controls imported from committed Exp32/Exp34 CSVs (see `source_experiment`): avg-free backbone C100 probe `0.4263`, SIGReg projector C100 probe `0.5098` (gap 8.35pp).",
        "MLP-probe columns exist only for new arms and the Exp34 sentinel; Exp33 references: avg-free C100 MLP `0.4743`, SIGReg C100 MLP `0.5318`.",
        "Checkpoint rows (`[FROZEN-EVAL]`) are only compared with checkpoint rows; final rows (`[FINAL]`) are only compared with final rows.",
        "",
        "## Arm Means",
        "",
        "| arm_id | n | seeds | objective | loss/eval/norm | lr | ep | H | norm w | p100 lin | p100 MLP | kNN20 | C100 lin | C100 MLP | C100 kNN | eff-rank | norm eff-rank | norm std |",
        "|--------|--:|-------|-----------|----------------|---:|---:|--:|-------:|---------:|---------:|------:|---------:|---------:|---------:|---------:|--------------:|---------:|",
    ]
    if summaries:
        for row in summaries:
            lines.append(
                f"| `{row['arm_id']}` | {row['n']} | {row['seeds']} | {row['objective']} | "
                f"{row['loss_substrate'] or '-'}/{row['eval_substrate'] or '-'}/{row['eval_feature_norm'] or '-'} | "
                f"{row['lr']} | {row['epochs']} | {row['entropy_weight'] or '-'} | {row['norm_var_weight'] or '0'} | "
                f"{_fmt(row['mean_p100'])}+-{_fmt(row['se_p100'])} | "
                f"{_fmt(row['mean_p100_mlp'])}+-{_fmt(row['se_p100_mlp'])} | "
                f"{_fmt(row['mean_knn20'])}+-{_fmt(row['se_knn20'])} | "
                f"{_fmt(row['mean_c100_probe'])}+-{_fmt(row['se_c100_probe'])} | "
                f"{_fmt(row['mean_c100_mlp_probe'])}+-{_fmt(row['se_c100_mlp_probe'])} | "
                f"{_fmt(row['mean_c100_knn'])}+-{_fmt(row['se_c100_knn'])} | "
                f"{_fmt(row['mean_eff_rank'], 1)} | {_fmt(row['mean_norm_eff_rank'], 1)} | {_fmt(row['mean_feat_norm_std'], 1)} |"
            )
    else:
        lines.append("| _(no completed final runs yet)_ | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |")

    lines.extend([
        "",
        "## Paired Seed Deltas",
        "",
        "| comparison | n | metric | mean delta | sd delta |",
        "|------------|--:|--------|-----------:|---------:|",
    ])
    if paired:
        for row in paired:
            lines.append(f"| {row['comparison']} | {row['n']} | {row['metric']} | {_fmt(row['mean_delta'])} | {_fmt(row['sd_delta'])} |")
    else:
        lines.append("| _(need overlapping seeds)_ | 0 | - | - | - |")

    lines.extend([
        "",
        "## Final Runs",
        "",
        "| run | objective | loss/eval/norm | seed | lr | norm w | ep | p1 | p10 | p100 lin | p100 MLP | kNN20 | C100 kNN | C100 lin | C100 MLP | eff-rank | norm eff-rank | norm std |",
        "|-----|-----------|----------------|-----:|---:|-------:|---:|---:|----:|---------:|---------:|------:|---------:|---------:|---------:|---------:|--------------:|---------:|",
    ])
    for row in sorted(rows, key=lambda r: _float(r.get("p100", "")), reverse=True):
        lines.append(
            f"| `{row['run']}` | {row['objective']} | {row['loss_substrate'] or '-'}/{row['eval_substrate'] or '-'}/{row.get('eval_feature_norm') or '-'} | "
            f"{row['seed']} | {row['lr']} | {row.get('norm_var_weight') or '0'} | {row['epochs']} | {_fmt(row['p1'])} | {_fmt(row['p10'])} | "
            f"{_fmt(row['p100'])} | {_fmt(row['p100_mlp'])} | {_fmt(row['knn20'])} | "
            f"{_fmt(row['c100_knn'])} | {_fmt(row['c100_probe'])} | {_fmt(row['c100_mlp_probe'])} | "
            f"{_fmt(row['eff_rank'], 1)} | {_fmt(row['norm_eff_rank'], 1)} | {_fmt(row['feat_norm_std'], 1)} |"
        )
    if not rows:
        lines.append("| _(none)_ | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |")

    latest: dict[str, dict[str, str]] = {}
    for row in frozen:
        run = row["run"]
        if run not in latest or _float(row["epoch"]) > _float(latest[run]["epoch"]):
            latest[run] = row
    lines.extend([
        "",
        "## Latest Checkpoint Evals",
        "",
        "| run | epoch | objective | lr | p100 lin | p100 MLP | kNN20 | C100 lin | C100 MLP | C100 kNN | eff-rank | norm eff-rank |",
        "|-----|------:|-----------|---:|---------:|---------:|------:|---------:|---------:|---------:|---------:|--------------:|",
    ])
    if latest:
        for row in sorted(latest.values(), key=lambda r: r["run"]):
            lines.append(
                f"| `{row['run']}` | {row['epoch']} | {row.get('objective') or '-'} | {row.get('lr') or '-'} | "
                f"{_fmt(row['p100'])} | {_fmt(row['p100_mlp'])} | {_fmt(row['knn20'])} | "
                f"{_fmt(row['c100_probe'])} | {_fmt(row['c100_mlp_probe'])} | {_fmt(row['c100_knn'])} | "
                f"{_fmt(row['eff_rank'], 1)} | {_fmt(row.get('norm_eff_rank', ''), 1)} |"
            )
    else:
        lines.append("| _(none)_ | - | - | - | - | - | - | - | - | - | - | - |")
    RESULTS.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    RUNS.mkdir(exist_ok=True)
    rows_by_run: dict[str, dict[str, str]] = {}
    epochs: list[dict[str, str]] = []
    frozen: list[dict[str, str]] = []

    canonical = {p.stem for p in LOGS.glob("*.log")}
    logs = sorted(LOGS.glob("*.log")) + [
        p for p in sorted(LOGS.glob("_launch_*.out"))
        if p.stem.removeprefix("_launch_") not in canonical
    ]
    for log in logs:
        row, erows, frows = _parse_log(log)
        epochs.extend(erows)
        frozen.extend(frows)
        if row is not None:
            rows_by_run[row["run"]] = row
            _write_csv(RUNS / f"{row['run']}.csv", RUN_FIELDS, [row])

    for row in _imported_controls():
        rows_by_run.setdefault(row["run"], row)

    rows = list(rows_by_run.values())
    summaries = _summaries(rows)
    paired = _paired_deltas(rows)
    _write_csv(RUNS / "final_runs.csv", RUN_FIELDS, rows)
    _write_csv(RUNS / "learning_curves.csv", EPOCH_FIELDS, epochs)
    _write_csv(RUNS / "frozen_evals.csv", FROZEN_FIELDS, frozen)
    _write_csv(RUNS / "summary_by_arm.csv", SUMMARY_FIELDS, summaries)
    _write_csv(RUNS / "paired_deltas.csv", PAIRED_FIELDS, paired)
    COMMIT.write_text(_git_commit() + "\n", encoding="utf-8")
    _write_results(rows, summaries, frozen, paired)
    print(f"parsed {len(rows)} final run(s)")


if __name__ == "__main__":
    main()
