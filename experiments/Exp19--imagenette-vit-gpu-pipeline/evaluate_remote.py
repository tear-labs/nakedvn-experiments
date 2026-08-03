"""Parallel frozen readouts for Exp19 checkpoints stored on the Modal volume."""
from __future__ import annotations

import os
import hashlib
import json
import subprocess
from typing import Literal

import modal

HERE = os.path.dirname(__file__)
UPSTREAM = os.path.join(HERE, "upstream", "stable-pretraining")
APP_NAME = os.environ.get("WHITEJEPA_APP", "paper-exp19-frozen-eval")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")
    .env({"SETUPTOOLS_SCM_PRETEND_VERSION_FOR_STABLE_PRETRAINING": "0.0.0+7830274"})
    .add_local_dir(UPSTREAM, remote_path="/opt/stable-pretraining", copy=True)
    .add_local_file(f"{HERE}/evaluate_imagenette.py", "/root/evaluate_imagenette.py", copy=True)
    .add_local_file(f"{HERE}/evaluate_cifar100.py", "/root/evaluate_cifar100.py", copy=True)
    .run_commands("pip install /opt/stable-pretraining")
)
app = modal.App(APP_NAME)
results_volume = modal.Volume.from_name("whitejepa-results", create_if_missing=True)
cache_volume = modal.Volume.from_name("whitejepa-eval-cache", create_if_missing=True)


@app.function(
    image=image,
    cpu=16,
    memory=32768,
    timeout=2 * 3600,
    volumes={"/results": results_volume, "/root/.hf-cache": cache_volume},
)
def evaluate(task: dict[str, str]) -> str:
    script = f"/root/evaluate_{task['domain']}.py"
    checkpoint = (
        "/results/exp19-imagenette-gpu-pipeline/"
        f"{task['run']}/checkpoints/last.ckpt"
    )
    command = [
        "python", script, "--arm", task["arm"], "--checkpoint", checkpoint,
        "--run-tag", task["run"], "--lr", str(task["lr"]),
    ]
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    print(completed.stdout, end="", flush=True)
    return completed.stdout


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=15 * 60,
    volumes={"/results": results_volume},
)
def identify(task: dict[str, str]) -> str:
    checkpoint = (
        "/results/exp19-imagenette-gpu-pipeline/"
        f"{task['run']}/checkpoints/last.ckpt"
    )
    digest = hashlib.sha256()
    with open(checkpoint, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    payload = {**task, "checkpoint_sha256": digest.hexdigest()}
    output = "[CHECKPOINT_MAP] " + json.dumps(payload, sort_keys=True) + "\n"
    print(output, end="", flush=True)
    return output


@app.local_entrypoint()
def main(
    domain: Literal["imagenette", "cifar100"] = "imagenette",
    vn_lr: float = 8e-4,
    sigreg_lr: float = 1e-3,
    identify_only: bool = False,
    all_seeds: bool = False,
) -> None:
    if all_seeds:
        tasks = [
            {
                "domain": domain, "arm": arm, "lr": lr,
                "run": f"imagenette-{tag}-lr{lr:g}_s{seed}",
            }
            for seed in (0, 1, 2)
            for arm, tag, lr in (
                ("nakedvn_avgfree", "vn", vn_lr),
                ("sigreg", "sigreg", sigreg_lr),
            )
        ]
    elif domain == "imagenette":
        tasks = [
            {
                "domain": domain, "arm": arm, "lr": lr,
                "run": f"imagenette-{tag}-lr{lr:g}_s0",
            }
            for arm, tag, lrs in (
                ("nakedvn_avgfree", "vn", (2e-4, 4e-4, 6e-4, 8e-4)),
                ("sigreg", "sigreg", (1e-4, 4e-4, 1e-3, 3e-3)),
            )
            for lr in lrs
        ]
    else:
        tasks = [
            {
                "domain": domain, "arm": arm, "lr": lr,
                "run": f"imagenette-{tag}-lr{lr:g}_s0",
            }
            for arm, tag, lr in (
                ("nakedvn_avgfree", "vn", vn_lr),
                ("sigreg", "sigreg", sigreg_lr),
            )
        ]
    print(f"[EVAL_GRID] {tasks}", flush=True)
    function = identify if identify_only else evaluate
    for output in function.map(tasks, order_outputs=False):
        print(output, end="", flush=True)
    print(
        f"[EVAL_FINAL] domain={domain} arms={len(tasks)} identify_only={identify_only}",
        flush=True,
    )
