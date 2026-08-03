"""Collect measured 2D geometry for six final VN/SIGReg checkpoints."""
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
            if line.startswith("[PROJECTION_FINAL] "):
                payloads.append(json.loads(line.removeprefix("[PROJECTION_FINAL] ")))
    if not payloads:
        raise RuntimeError("no [PROJECTION_FINAL] payload found")
    payload = payloads[-1]
    projections = payload["projections"]
    if len(projections) != 6:
        raise ValueError(f"expected six checkpoint projections, found {len(projections)}")

    RUNS.mkdir(exist_ok=True)
    summaries, points = [], []
    for projection in projections:
        if len(projection["points"]) != 1024:
            raise ValueError(f"{projection['run_tag']} has {len(projection['points'])} points")
        summaries.append({
            key: projection[key]
            for key in (
                "run_tag", "arm", "seed", "checkpoint_epoch", "checkpoint_sha256",
                "source_objective", "pca_explained_2d", "class_separation",
                "heldout_knn1",
            )
        })
        common = {
            "run_tag": projection["run_tag"],
            "arm": projection["arm"],
            "seed": projection["seed"],
        }
        points.extend({**common, **point} for point in projection["points"])

    for arm in ("SIGReg", "VN"):
        seeds = sorted(int(row["seed"]) for row in summaries if row["arm"] == arm)
        if seeds != [0, 1, 2]:
            raise ValueError(f"{arm} seeds are {seeds}")
    write_csv(RUNS / "checkpoint_summary.csv", summaries)
    write_csv(RUNS / "geometry_points.csv", points)

    arm_summary = []
    for arm in ("SIGReg", "VN"):
        group = [row for row in summaries if row["arm"] == arm]
        output = {"arm": arm, "n": len(group), "seeds": "0;1;2"}
        for metric in ("pca_explained_2d", "class_separation", "heldout_knn1"):
            values = [float(row[metric]) for row in group]
            output[f"mean_{metric}"] = statistics.mean(values)
            output[f"sd_{metric}"] = statistics.stdev(values)
        arm_summary.append(output)
    write_csv(RUNS / "summary_by_arm.csv", arm_summary)
    (RUNS / "protocol.json").write_text(json.dumps(payload["protocol"], indent=2) + "\n")

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE, text=True).strip()
    (BASE / "COMMIT.txt").write_text(commit + "\n")
    return {"summary": arm_summary}


def render(result: dict) -> str:
    lines = [
        "# Results",
        "",
        "Measured 2D geometry from the same held-out view for all six final checkpoints.",
        "",
        "| arm | n | PCA-2 explained variance | class separation ↑ | held-out 1-NN ↑ |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in result["summary"]:
        lines.append(
            f"| {row['arm']} | {row['n']} | "
            f"{row['mean_pca_explained_2d']:.4f} ± {row['sd_pca_explained_2d']:.4f} | "
            f"{row['mean_class_separation']:.4f} ± {row['sd_class_separation']:.4f} | "
            f"{row['mean_heldout_knn1']:.4f} ± {row['sd_heldout_knn1']:.4f} |"
        )
    lines += [
        "",
        "PCA axes are fitted independently per checkpoint because separately trained",
        "feature bases are identifiable only up to rotation. Labels are used only for",
        "post-hoc coloring and diagnostics, never to fit either projection.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    result = collect()
    (BASE / "RESULTS.md").write_text(render(result))
    print(f"wrote {BASE / 'RESULTS.md'}")
