"""Collect the six-checkpoint SIGReg/VN distribution audit."""
from __future__ import annotations

import csv
import json
import statistics
import subprocess
from pathlib import Path


BASE = Path(__file__).resolve().parent
LOGS = BASE / "logs"
RUNS = BASE / "runs"


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = sorted({key for row in rows for key in row}) if rows else ["run_tag"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect() -> dict:
    payloads = []
    for path in sorted(LOGS.glob("*.log")):
        for line in path.read_text(errors="replace").splitlines():
            if line.startswith("[AUDIT_FINAL] "):
                payloads.append(json.loads(line.removeprefix("[AUDIT_FINAL] ")))
    if not payloads:
        raise RuntimeError("no [AUDIT_FINAL] payload found")
    payload = payloads[-1]
    audits = payload["audits"]
    if len(audits) != 6:
        raise ValueError(f"expected six checkpoint audits, found {len(audits)}")
    for arm in ("VN", "SIGReg"):
        seeds = sorted(row["seed"] for row in audits if row["arm"] == arm)
        if seeds != [0, 1, 2]:
            raise ValueError(f"{arm} seeds are {seeds}")

    RUNS.mkdir(exist_ok=True)
    summary_rows = []
    for row in audits:
        summary_rows.append({
            key: row[key]
            for key in (
                "run_tag", "arm", "seed", "checkpoint_epoch", "checkpoint_sha256",
                "source_objective", "sigreg", "vn_entropy", "vn_effective_rank",
                "raw_view_invariance", "cosine_alignment", "projector_norm_mean",
                "projector_norm_std",
            )
        })
    write_csv(RUNS / "audit_runs.csv", summary_rows)

    arm_rows = []
    for arm in ("SIGReg", "VN"):
        group = [row for row in summary_rows if row["arm"] == arm]
        output = {"arm": arm, "n": len(group), "seeds": "0;1;2"}
        for metric in (
            "sigreg", "vn_entropy", "vn_effective_rank", "raw_view_invariance",
            "cosine_alignment", "projector_norm_mean", "projector_norm_std",
        ):
            values = [float(row[metric]) for row in group]
            output[f"mean_{metric}"] = statistics.mean(values)
            output[f"sd_{metric}"] = statistics.stdev(values)
        arm_rows.append(output)
    write_csv(RUNS / "summary_by_arm.csv", arm_rows)

    quantiles, frequencies, spectra, representatives, moments = [], [], [], [], []
    for row in audits:
        common = {"run_tag": row["run_tag"], "arm": row["arm"], "seed": row["seed"]}
        for item in row["sigreg_slice_quantiles"]:
            quantiles.append({**common, **item})
        for item in row["frequency_curve"]:
            frequencies.append({**common, **item})
        for index, value in enumerate(row["vn_eigenvalues"], 1):
            spectra.append({**common, "rank_index": index, "eigenvalue": value})
        for rep in row["representative_slices"]:
            for item in rep["histogram"]:
                representatives.append({
                    **common, "slice_label": rep["label"], "slice_index": rep["slice_index"],
                    "statistic": rep["statistic"], "kind": "histogram", **item,
                })
            for item in rep["characteristic_function"]:
                representatives.append({
                    **common, "slice_label": rep["label"], "slice_index": rep["slice_index"],
                    "statistic": rep["statistic"], "kind": "characteristic_function", **item,
                })
        for metric, values in row["projected_moments"].items():
            for item in values:
                moments.append({**common, "metric": metric, **item})
    write_csv(RUNS / "slice_quantiles.csv", quantiles)
    write_csv(RUNS / "frequency_curves.csv", frequencies)
    write_csv(RUNS / "eigenspectra.csv", spectra)
    write_csv(RUNS / "representative_slices.csv", representatives)
    write_csv(RUNS / "projected_moments.csv", moments)
    (RUNS / "protocol.json").write_text(json.dumps(payload["protocol"], indent=2) + "\n")

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE, text=True).strip()
    (BASE / "COMMIT.txt").write_text(commit + "\n")
    return {"protocol": payload["protocol"], "summary": arm_rows}


def render(result: dict) -> str:
    rows = result["summary"]
    lines = [
        "# Results",
        "",
        "Inference-only cross-audit of the three final VN and three stable-SIGReg Exp1 checkpoints.",
        "Both diagnostics are evaluated on the same 1,024 held-out examples, crops, and random slices.",
        "",
        "| arm | n | exact SIGReg ↓ | VN entropy ↑ | VN effective rank ↑ | raw view variance ↓ | cosine disagreement ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['arm']} | {row['n']} | "
            f"{row['mean_sigreg']:.4f} ± {row['sd_sigreg']:.4f} | "
            f"{row['mean_vn_entropy']:.4f} ± {row['sd_vn_entropy']:.4f} | "
            f"{row['mean_vn_effective_rank']:.1f} ± {row['sd_vn_effective_rank']:.1f} | "
            f"{row['mean_raw_view_invariance']:.4f} ± {row['sd_raw_view_invariance']:.4f} | "
            f"{row['mean_cosine_alignment']:.4f} ± {row['sd_cosine_alignment']:.4f} |"
        )
    lines += [
        "",
        "The raw objectives have different scales and are not downstream validation losses.",
        "See `runs/` for per-seed spectra, slice quantiles, characteristic-function curves, and checkpoint hashes.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    result = collect()
    (BASE / "RESULTS.md").write_text(render(result))
    print(f"wrote {BASE / 'RESULTS.md'}")
