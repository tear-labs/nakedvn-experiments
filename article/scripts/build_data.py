from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path


SITE = Path(__file__).resolve().parents[1]
ROOT = SITE.parent
OUT = SITE / "data" / "results.json"

EXP1 = ROOT / "experiments/Exp1--cifar-vn-objective-swap/runs"
EXP3 = ROOT / "experiments/Exp3--projector-removal-ablation/runs"
EXP19 = ROOT / "experiments/Exp19--imagenette-vit-gpu-pipeline/runs"
EXP5 = ROOT / "experiments/Exp5--tabular-scarf-vn-objective-swap/runs"
EXP9 = ROOT / "experiments/Exp9--speechcommands-seed-confirm/runs"
EXP13 = ROOT / "experiments/Exp13--ucf101-20epoch/runs"
EXP29 = ROOT / "experiments/Exp29--sigreg-distribution-audit/runs"
EXP30 = ROOT / "experiments/Exp30--measured-2d-geometry/runs"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def one(items: list[dict[str, str]], key: str, value: str) -> dict[str, str]:
    found = [row for row in items if row[key] == value]
    if len(found) != 1:
        raise ValueError(f"expected one {key}={value}, found {len(found)}")
    return found[0]


def number(row: dict[str, str], key: str) -> float:
    return float(row[key])


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict:
    exp1_summary_path = EXP1 / "summary_by_arm.csv"
    exp1_rows = rows(exp1_summary_path)
    sigreg = one(exp1_rows, "arm_id", "backup_sigreg_lr0.001_lam0.02_w4")
    vn = one(exp1_rows, "arm_id", "promote_vn_lr0.01_w4")
    if int(sigreg["n"]) != 3 or int(vn["n"]) != 3:
        raise ValueError("core CIFAR arms must retain three seeds")

    image_metrics = {
        "C10 ridge": "ridge",
        "C10 p100": "p100",
        "C10 kNN": "knn20",
        "C100 kNN": "c100_knn",
        "C100 probe": "c100_probe",
    }
    cifar_final = {
        label: {
            "SIGReg": number(sigreg, f"mean_{column}"),
            "VN": number(vn, f"mean_{column}"),
        }
        for label, column in image_metrics.items()
    }
    if not all(values["VN"] > values["SIGReg"] for values in cifar_final.values()):
        raise ValueError("VN no longer wins every core CIFAR readout")

    speed_path = EXP1 / "paired_speedups_backup.csv"
    crossed = [
        row for row in rows(speed_path)
        if row["vn_crossed"] == row["sigreg_crossed"] == "1"
    ]
    epoch_speed = [number(row, "speedup_epoch") for row in crossed]
    gpu_speed = [number(row, "speedup_gpu_seconds") for row in crossed]
    speed = {
        "epochs": [min(epoch_speed), max(epoch_speed)],
        "gpu": [min(gpu_speed), max(gpu_speed)],
        "comparisons": len(crossed),
    }
    if [round(value, 2) for value in (*speed["epochs"], *speed["gpu"])] != [3, 6, 2.15, 4.62]:
        raise ValueError(f"headline speed drifted: {speed}")

    trajectory_path = EXP1 / "frozen_trajectories.csv"
    selected = [
        row for row in rows(trajectory_path)
        if row["run"].startswith(("backup_sigreg_", "promote_vn_"))
    ]
    grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in selected:
        arm = "VN" if row["objective"] == "nakedvn_avgfree" else "SIGReg"
        grouped[(arm, int(row["epoch"]))].append(row)
    trajectories: dict[str, list[dict]] = {"SIGReg": [], "VN": []}
    for (arm, epoch), group in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1])):
        if {int(row["seed"]) for row in group} != {0, 1, 2}:
            raise ValueError(f"{arm} epoch {epoch} does not contain all seeds")
        trajectories[arm].append({
            "epoch": epoch,
            "ridge": statistics.mean(number(row, "ridge") for row in group),
            "knn": statistics.mean(number(row, "knn20") for row in group),
            "eff_rank": statistics.mean(number(row, "eff_rank") for row in group),
            "norm_eff_rank": statistics.mean(number(row, "norm_eff_rank") for row in group),
        })
    if trajectories["VN"][-1]["eff_rank"] < 150 or trajectories["SIGReg"][-1]["eff_rank"] > 10:
        raise ValueError("final raw effective ranks no longer separate the arms")

    spectra_path = EXP29 / "eigenspectra.csv"
    spectra_grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows(spectra_path):
        spectra_grouped[(row["arm"], int(row["rank_index"]))].append(row)
    eigenvalues: dict[str, list[float]] = {"SIGReg": [], "VN": []}
    for (arm, rank_index), group in sorted(spectra_grouped.items(), key=lambda item: (item[0][0], item[0][1])):
        if {int(row["seed"]) for row in group} != {0, 1, 2}:
            raise ValueError(f"{arm} rank {rank_index} does not contain all seeds")
        value = statistics.mean(number(row, "eigenvalue") for row in group)
        eigenvalues[arm].append(float(f"{value:.4e}"))
    for arm, values in eigenvalues.items():
        if len(values) != 512:
            raise ValueError(f"{arm} spectrum has {len(values)} eigenvalues")
        if min(values) <= 0:
            raise ValueError(f"{arm} spectrum has non-positive eigenvalues")
        if any(late > early * 1.001 for early, late in zip(values, values[1:])):
            raise ValueError(f"{arm} spectrum is not sorted by decreasing eigenvalue")
    audit_rows = rows(EXP29 / "summary_by_arm.csv")
    audit = {}
    for arm in ("SIGReg", "VN"):
        row = one(audit_rows, "arm", arm)
        audit[arm] = {
            "eff_rank": number(row, "mean_vn_effective_rank"),
            "eff_rank_sd": number(row, "sd_vn_effective_rank"),
            "entropy": number(row, "mean_vn_entropy"),
            "entropy_sd": number(row, "sd_vn_entropy"),
        }
    if not (audit["VN"]["eff_rank"] > 300 and audit["SIGReg"]["eff_rank"] < 50):
        raise ValueError("projector spectrum audit no longer separates the arms")

    timing_path = EXP1 / "timing.csv"
    timing_grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows(timing_path):
        if not row["run"].startswith(("backup_sigreg_", "promote_vn_")):
            continue
        arm = "VN" if row["run"].startswith("promote_vn_") else "SIGReg"
        timing_grouped[(arm, int(row["epoch"]))].append(row)
    pareto: dict[str, list[dict]] = {"SIGReg": [], "VN": []}
    for arm, points in trajectories.items():
        for point in points:
            group = timing_grouped[(arm, point["epoch"])]
            if {int(row["seed"]) for row in group} != {0, 1, 2}:
                raise ValueError(f"{arm} epoch {point['epoch']} timing does not contain all seeds")
            pareto[arm].append({
                "epoch": point["epoch"],
                "gpu_seconds": statistics.mean(
                    number(row, "cumulative_gpu_seconds") for row in group
                ),
                "ridge": point["ridge"],
                "knn": point["knn"],
            })
    for arm, points in pareto.items():
        if len(points) != 11:
            raise ValueError(f"{arm} pareto has {len(points)} points")
        if any(late["gpu_seconds"] <= early["gpu_seconds"] for early, late in zip(points, points[1:])):
            raise ValueError(f"{arm} cumulative GPU seconds are not increasing")

    speedups = [
        {
            "metric": row["metric"],
            "threshold": number(row, "threshold"),
            "seed": int(row["seed"]),
            "epochs": number(row, "speedup_epoch"),
            "gpu": number(row, "speedup_gpu_seconds"),
        }
        for row in crossed
    ]
    if len(speedups) != 24:
        raise ValueError(f"expected 24 paired speedups, found {len(speedups)}")

    exp19_path = EXP19 / "summary_by_arm.csv"
    exp19_rows = rows(exp19_path)
    vit_vn = one(exp19_rows, "arm_id", "nakedvn_avgfree")
    vit_sig = one(exp19_rows, "arm_id", "sigreg")
    if int(vit_vn["n"]) != 3 or int(vit_sig["n"]) != 3:
        raise ValueError("Imagenette arms must retain three seeds")
    vit_metrics = {
        "Imagenette ridge": "imagenette_frozen_ridge_top1",
        "C100 ridge": "c100_probe",
        "C100 kNN": "c100_knn",
    }
    vit_final = {
        label: {"SIGReg": number(vit_sig, column), "VN": number(vit_vn, column)}
        for label, column in vit_metrics.items()
    }
    if not all(values["VN"] > values["SIGReg"] for values in vit_final.values()):
        raise ValueError("VN no longer wins every ViT frozen readout")
    imagenette_gain = 100 * (
        vit_final["Imagenette ridge"]["VN"] - vit_final["Imagenette ridge"]["SIGReg"]
    )

    geometry_summary_path = EXP30 / "summary_by_arm.csv"
    geometry_points_path = EXP30 / "geometry_points.csv"
    geometry_summary_rows = rows(geometry_summary_path)
    geometry_summary = {}
    for arm in ("SIGReg", "VN"):
        row = one(geometry_summary_rows, "arm", arm)
        geometry_summary[arm] = {
            "pca2": number(row, "mean_pca_explained_2d"),
            "knn1": number(row, "mean_heldout_knn1"),
        }
    geometry = {
        arm: {str(seed): [] for seed in range(3)}
        for arm in ("SIGReg", "VN")
    }
    for row in rows(geometry_points_path):
        if int(row["sample_index"]) % 2:
            continue
        geometry[row["arm"]][row["seed"]].append({
            "label": int(row["label"]),
            "x": round(number(row, "backbone_pca_x"), 5),
            "y": round(number(row, "backbone_pca_y"), 5),
        })
    for arm, seeds in geometry.items():
        for seed, points in seeds.items():
            if len(points) != 512:
                raise ValueError(f"{arm} seed {seed} has {len(points)} display points")

    exp3_path = EXP3 / "summary_by_arm.csv"
    exp3_rows = rows(exp3_path)
    with_mlp = one(exp3_rows, "arm_id", "avgfree_proj_lr1e2_h1")
    naked = one(exp3_rows, "arm_id", "avgfree_lr1e2_h1")
    if int(with_mlp["n"]) != 2 or int(naked["n"]) != 2:
        raise ValueError("Exp3 matched projector arms must retain two seeds")
    projector_metrics = {
        "C10 p100": "mean_p100",
        "C10 kNN": "mean_knn20",
        "C100 kNN": "mean_c100_knn",
        "C100 probe": "mean_c100_probe",
    }
    projector = {
        "n": 2,
        "MLP": {label: number(with_mlp, column) for label, column in projector_metrics.items()},
        "Naked": {label: number(naked, column) for label, column in projector_metrics.items()},
    }
    if not all(projector["MLP"][label] > projector["Naked"][label] for label in projector_metrics):
        raise ValueError("projector removal no longer costs quality on every readout")
    for label in ("C100 kNN", "C100 probe"):
        if 100 * (projector["MLP"][label] - projector["Naked"][label]) < 10:
            raise ValueError("projector transfer gap dropped below 10 points")

    modality_sources = {
        "CoverType": (EXP5 / "summary_by_arm.csv", "probe", "primary_value"),
        "Speech Commands": (EXP9 / "summary_by_arm.csv", "frozen", "mean_frozen_accuracy"),
        "UCF101": (EXP13 / "summary_by_arm.csv", "frozen", "mean_frozen_accuracy"),
    }
    modalities = []
    for domain, (path, readout, column) in modality_sources.items():
        items = rows(path)
        base = one(items, "arm_id", "sigreg")
        candidate = one(items, "arm_id", "vn")
        modalities.append({
            "domain": domain,
            "readout": readout,
            "n": int(candidate["n"]),
            "main": {"SIGReg": number(base, column), "VN": number(candidate, column)},
            "knn": {
                "SIGReg": number(base, "mean_knn20"),
                "VN": number(candidate, "mean_knn20"),
            },
        })

    sources = [
        exp1_summary_path,
        speed_path,
        trajectory_path,
        timing_path,
        spectra_path,
        EXP29 / "summary_by_arm.csv",
        exp3_path,
        exp19_path,
        geometry_summary_path,
        geometry_points_path,
        *(value[0] for value in modality_sources.values()),
    ]
    return {
        "headline": {
            "epoch_speed": speed["epochs"],
            "gpu_speed": speed["gpu"],
            "imagenette_gain_points": imagenette_gain,
            "wins": len(cifar_final) + len(vit_final),
        },
        "curves": trajectories,
        "spectra": {"eigenvalues": eigenvalues, "audit": audit},
        "pareto": pareto,
        "speedups": speedups,
        "image_results": {"ResNet-18": cifar_final, "ViT-S": vit_final},
        "projector": projector,
        "geometry": {"summary": geometry_summary, "points": geometry},
        "modalities": modalities,
        "provenance": [
            {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
            for path in sources
        ],
    }


def main() -> None:
    payload = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
