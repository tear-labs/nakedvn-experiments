"""Exp5: matched VN/SIGReg/alignment-only screen on CoverType + SCARF."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import modal
import numpy as np
import torch
import torch.nn as nn

from objectives import (
    ObjectiveConfig,
    Projector,
    build_sigreg,
    collapsed,
    objective_loss,
    representation_diagnostics,
)
from runtime_metrics import GpuMonitor


BASE = Path(__file__).resolve().parent
APP_NAME = os.environ.get("WHITEJEPA_APP", "whitejepa-exp5-tabular-scarf")
VOLUME_ROOT = Path(os.environ.get("WHITEJEPA_VOLUME_ROOT", str(BASE / "data_cache")))
GPU_PRICE_SEC = float(os.environ.get("GPU_PRICE_SEC", "0.000306"))
LEJEPA_REVISION = "c293d291ca87cd4fddee9d3fffe4e914c7272052"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.12.0",
        "numpy",
        "scikit-learn>=1.7",
        f"lejepa @ git+https://github.com/rbalestr-lab/lejepa.git@{LEJEPA_REVISION}",
        "wandb>=0.19,<1",
    )
    .add_local_file(str(BASE / "objectives.py"), remote_path="/root/objectives.py")
    .add_local_file(
        str(BASE / "runtime_metrics.py"), remote_path="/root/runtime_metrics.py"
    )
)
app = modal.App(APP_NAME)
volume = modal.Volume.from_name("whitejepa-paper-modalities", create_if_missing=True)


@dataclass(frozen=True)
class Config:
    run: str
    objective: str
    lr: float
    seed: int = 0
    stage: str = "screen"
    epochs: int = 50
    batch_size: int = 8192
    views: int = 4
    corrupt_p: float = 0.6
    max_train: int = 100_000
    hidden_dim: int = 512
    embedding_dim: int = 512
    weight_decay: float = 1e-4
    warmup_ratio: float = 0.05
    eval_every: int = 5
    max_steps: int = 0
    synthetic: bool = False
    resume: bool = True
    wandb_enabled: bool = True


class TabEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512, embedding_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Model(nn.Module):
    def __init__(self, input_dim: int, config: Config):
        super().__init__()
        self.backbone = TabEncoder(input_dim, config.hidden_dim, config.embedding_dim)
        self.projector = Projector(config.embedding_dim)

    def forward_views(self, views: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v, b, d = views.shape
        emb = self.backbone(views.reshape(v * b, d)).reshape(v, b, -1)
        return emb, self.projector(emb)


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_data(config: Config) -> tuple[np.ndarray, ...]:
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    if config.synthetic:
        rng = np.random.default_rng(config.seed)
        x = rng.normal(size=(1024, 54)).astype("float32")
        y = ((x[:, :7] @ np.arange(1, 8)) > 0).astype("int64") % 7
    else:
        from sklearn.datasets import fetch_covtype

        dataset = fetch_covtype(data_home=str(VOLUME_ROOT / "sklearn"))
        x = dataset.data.astype("float32")
        y = (dataset.target - 1).astype("int64")
    train_x, test_x, train_y, test_y = train_test_split(
        x, y, test_size=0.2, random_state=0, stratify=y
    )
    if config.max_train and len(train_x) > config.max_train:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(train_x), config.max_train, replace=False)
        train_x, train_y = train_x[idx], train_y[idx]
    train_x, val_x, train_y, val_y = train_test_split(
        train_x, train_y, test_size=0.1, random_state=0, stratify=train_y
    )
    scaler = StandardScaler().fit(train_x)
    return (
        scaler.transform(train_x).astype("float32"),
        train_y,
        scaler.transform(val_x).astype("float32"),
        val_y,
        scaler.transform(test_x).astype("float32"),
        test_y,
    )


def _corrupt(
    x: torch.Tensor, probability: float, generator: torch.Generator
) -> torch.Tensor:
    n, d = x.shape
    mask = torch.rand((n, d), device=x.device, generator=generator) < probability
    order = torch.rand((n, d), device=x.device, generator=generator).argsort(dim=0)
    shuffled = torch.gather(x, 0, order)
    return torch.where(mask, shuffled, x)


@torch.no_grad()
def _features(
    model: Model, x: np.ndarray, device: torch.device, batch: int = 4096
) -> np.ndarray:
    model.eval()
    out = []
    tensor = torch.from_numpy(x)
    for start in range(0, len(tensor), batch):
        out.append(
            model.backbone(tensor[start : start + batch].to(device)).float().cpu()
        )
    return torch.cat(out).numpy()


def _ridge(
    train_x: np.ndarray, train_y: np.ndarray, eval_x: np.ndarray, eval_y: np.ndarray
) -> float:
    from sklearn.linear_model import RidgeClassifier

    clf = RidgeClassifier(alpha=1.0).fit(train_x, train_y)
    return float(clf.score(eval_x, eval_y))


def _knn(
    train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray
) -> float:
    from sklearn.neighbors import KNeighborsClassifier

    count = min(25_000, len(train_x))
    idx = np.random.default_rng(0).choice(len(train_x), count, replace=False)
    clf = KNeighborsClassifier(
        n_neighbors=20, weights="distance", metric="cosine", n_jobs=-1
    )
    clf.fit(train_x[idx], train_y[idx])
    return float(clf.score(test_x, test_y))


def _evaluate(
    model: Model, data: tuple[np.ndarray, ...], device: torch.device
) -> dict[str, float]:
    train_x, train_y, val_x, val_y, test_x, test_y = data
    f_train = _features(model, train_x, device)
    f_val = _features(model, val_x, device)
    f_test = _features(model, test_x, device)
    rng = np.random.default_rng(0)
    probes = {}
    for fraction, key in ((0.01, "probe1"), (0.1, "probe10"), (1.0, "probe100")):
        count = max(7, int(len(f_train) * fraction))
        idx = rng.choice(len(f_train), count, replace=False)
        probes[key] = _ridge(f_train[idx], train_y[idx], f_test, test_y)
    diag = representation_diagnostics(torch.from_numpy(f_test))
    return {
        "val_primary": _ridge(f_train, train_y, f_val, val_y),
        "test_primary": probes["probe100"],
        "knn20": _knn(f_train, train_y, f_test, test_y),
        **probes,
        **diag,
    }


def _wandb(config: Config):
    if not config.wandb_enabled:
        return None
    try:
        import wandb

        immutable = asdict(config) | {
            "experiment": "paper_exp5_tabular_scarf_vn_objective_swap"
        }
        run_id = hashlib.sha1(
            json.dumps(immutable, sort_keys=True).encode()
        ).hexdigest()[:16]
        return wandb.init(
            project=os.environ.get("WANDB_PROJECT", "whitejepa"),
            id=run_id,
            resume="allow",
            config=immutable,
        )
    except Exception as exc:
        print(f"[wandb-warning] {exc}", flush=True)
        return None


def train(config: Config) -> dict[str, float]:
    _seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = _load_data(config)
    train_x = torch.from_numpy(data[0]).to(device)
    model = Model(train_x.shape[1], config).to(device)
    sigreg = build_sigreg().to(device) if config.objective == "sigreg" else None
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    steps_per_epoch = math.ceil(len(train_x) / config.batch_size)
    total_steps = config.max_steps or config.epochs * steps_per_epoch
    warmup = max(1, int(total_steps * config.warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            min(1.0, (step + 1) / warmup)
            * 0.5
            * (1 + math.cos(math.pi * min(step, total_steps) / total_steps))
        ),
    )
    checkpoint = VOLUME_ROOT / "checkpoints" / f"exp5-{config.run}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    global_step = 0
    if config.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, global_step = int(state["epoch"]), int(state["step"])
    wb = _wandb(config)
    print(
        "RUN_SPEC_JSON "
        + json.dumps(
            asdict(config)
            | {"primary_metric": "probe100", "lejepa_revision": LEJEPA_REVISION},
            sort_keys=True,
        ),
        flush=True,
    )
    monitor = GpuMonitor()
    monitor.start()
    started = time.perf_counter()
    generator = torch.Generator(device=device).manual_seed(config.seed + 10_000)
    last_eval: dict[str, float] = {}
    for epoch in range(start_epoch, config.epochs):
        model.train()
        permutation = torch.randperm(len(train_x), device=device, generator=generator)
        totals: dict[str, float] = {
            "loss": 0.0,
            "align": 0.0,
            "entropy": 0.0,
            "eff_rank": 0.0,
            "mean_std": 0.0,
        }
        seen = 0
        for start in range(0, len(train_x), config.batch_size):
            if config.max_steps and global_step >= config.max_steps:
                break
            xb = train_x[permutation[start : start + config.batch_size]]
            if len(xb) < 2:
                continue
            views = torch.stack(
                [_corrupt(xb, config.corrupt_p, generator) for _ in range(config.views)]
            )
            _, projected = model.forward_views(views)
            loss, metrics = objective_loss(
                projected, ObjectiveConfig(config.objective), sigreg
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            global_step += 1
            seen += 1
            for key in totals:
                value = metrics.get(key, float("nan"))
                if math.isfinite(value):
                    totals[key] += value
        due = config.stage != "microbench" and (
            (epoch + 1) % config.eval_every == 0 or epoch + 1 == config.epochs
        )
        if due:
            last_eval = _evaluate(model, data, device)
            payload = {
                "run": config.run,
                "epoch": epoch + 1,
                "step": global_step,
                **{key: value / max(1, seen) for key, value in totals.items()},
                **last_eval,
                "lr": scheduler.get_last_lr()[0],
            }
            print("EPOCH_JSON " + json.dumps(payload, sort_keys=True), flush=True)
            if wb:
                wb.log(payload, step=global_step)
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch + 1,
                    "step": global_step,
                },
                checkpoint,
            )
        if config.max_steps and global_step >= config.max_steps:
            break
    wall = time.perf_counter() - started
    gpu_metrics = monitor.stop()
    if not last_eval:
        last_eval = _evaluate(model, data, device)
    final = {
        "run": config.run,
        "objective": config.objective,
        "seed": config.seed,
        "lr": config.lr,
        "epochs": config.epochs,
        "steps": global_step,
        "primary_metric": "probe100",
        **last_eval,
        "collapsed": collapsed(last_eval),
        "gpu_seconds": wall if device.type == "cuda" else 0.0,
        "wall_seconds": wall,
        **gpu_metrics,
        "estimated_cost_usd": wall * GPU_PRICE_SEC * 1.25
        if device.type == "cuda"
        else 0.0,
    }
    print("FINAL_JSON " + json.dumps(final, sort_keys=True), flush=True)
    if wb:
        wb.log(final, step=global_step)
        wb.finish()
    return final


@app.function(
    image=image,
    gpu="A10",
    cpu=8,
    memory=32768,
    timeout=3 * 60 * 60,
    volumes={"/vol": volume},
    secrets=[modal.Secret.from_name("wandb")],
)
def remote_train(config_dict: dict) -> dict:
    os.environ["WHITEJEPA_VOLUME_ROOT"] = "/vol/exp5"
    globals()["VOLUME_ROOT"] = Path("/vol/exp5")
    result = train(Config(**config_dict))
    volume.commit()
    return result


def _config(stage: str, objective: str, lr: float, seed: int) -> Config:
    run = f"{stage}_{objective}_lr{lr:g}_s{seed}"
    if stage == "smoke":
        return Config(
            run,
            objective,
            lr,
            seed,
            stage,
            epochs=1,
            batch_size=64,
            max_train=1024,
            eval_every=1,
            max_steps=2,
            synthetic=True,
            wandb_enabled=False,
            resume=False,
        )
    if stage == "microbench":
        run = f"{stage}_{objective}_lr{lr:g}_b8192_s{seed}"
        return Config(
            run,
            objective,
            lr,
            seed,
            stage,
            epochs=50,
            eval_every=1,
            max_steps=500,
            resume=False,
        )
    return Config(run, objective, lr, seed, stage)


@app.local_entrypoint()
def main(
    stage: str = "smoke",
    objective: str = "vn",
    lr: float = 1e-3,
    seed: int = 0,
    local: bool = False,
):
    config = _config(stage, objective, lr, seed)
    if local or stage == "smoke":
        train(config)
    else:
        remote_train.spawn(asdict(config))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("smoke", "microbench", "screen"), default="smoke"
    )
    parser.add_argument(
        "--objective", choices=("vn", "sigreg", "alignonly"), default="vn"
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(_config(args.stage, args.objective, args.lr, args.seed))
