"""Exp9: three-seed confirmation of fixed Speech Commands objective arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tarfile
import time
import urllib.request
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import modal
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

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
APP_NAME = os.environ.get("WHITEJEPA_APP", "paper-exp9-speechcommands-confirm")
VOLUME_ROOT = Path(os.environ.get("WHITEJEPA_VOLUME_ROOT", str(BASE / "data_cache")))
DATA_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
DATA_SHA256 = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"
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
    epochs: int = 20
    batch_size: int = 256
    weight_decay: float = 1e-4
    warmup_ratio: float = 0.05
    eval_every: int = 2
    workers: int = 8
    max_steps: int = 0
    synthetic: bool = False
    resume: bool = True
    wandb_enabled: bool = True


def _read_wave(path: Path) -> torch.Tensor:
    with wave.open(str(path), "rb") as handle:
        if handle.getframerate() != 16_000 or handle.getsampwidth() != 2:
            raise ValueError(f"unexpected WAV format: {path}")
        samples = (
            np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(
                "float32"
            )
            / 32768.0
        )
        channels = handle.getnchannels()
    tensor = torch.from_numpy(samples.reshape(-1, channels).mean(1))
    if len(tensor) < 16_000:
        tensor = torch.nn.functional.pad(tensor, (0, 16_000 - len(tensor)))
    return tensor[:16_000]


def _download() -> Path:
    root = VOLUME_ROOT / "speech_commands_v0.02"
    if (root / "validation_list.txt").exists():
        return root
    archive = VOLUME_ROOT / "speech_commands_v0.02.tar.gz"
    VOLUME_ROOT.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        urllib.request.urlretrieve(DATA_URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        raise RuntimeError(f"Speech Commands checksum mismatch: {digest}")
    with tarfile.open(archive, "r:gz") as handle:
        handle.extractall(VOLUME_ROOT, filter="data")
    if not (root / "validation_list.txt").exists():
        # The archive sometimes extracts directly into the volume root.
        root = VOLUME_ROOT
    return root


class SpeechDataset(Dataset):
    def __init__(
        self, files: list[Path], labels: dict[str, int], synthetic: bool = False
    ):
        self.files, self.labels, self.synthetic = files, labels, synthetic

    def __len__(self) -> int:
        return len(self.files) if not self.synthetic else 1024

    def __getitem__(self, index: int):
        if self.synthetic:
            generator = torch.Generator().manual_seed(index)
            label = index % 35
            t = torch.linspace(0, 1, 16_000)
            waveform = 0.5 * torch.sin(
                2 * math.pi * (100 + label * 20) * t
            ) + 0.02 * torch.randn(16_000, generator=generator)
            return waveform, label
        path = self.files[index]
        return _read_wave(path), self.labels[path.parent.name]


def _splits(
    config: Config,
) -> tuple[SpeechDataset, SpeechDataset, SpeechDataset, list[torch.Tensor]]:
    if config.synthetic:
        labels = {str(i): i for i in range(35)}
        empty: list[Path] = []
        return (
            SpeechDataset(empty, labels, True),
            SpeechDataset(empty, labels, True),
            SpeechDataset(empty, labels, True),
            [],
        )
    root = _download()
    labels = {
        name: index
        for index, name in enumerate(
            sorted(
                path.name
                for path in root.iterdir()
                if path.is_dir() and not path.name.startswith("_")
            )
        )
    }
    validation = {
        str((root / line.strip()).resolve())
        for line in (root / "validation_list.txt").read_text().splitlines()
    }
    testing = {
        str((root / line.strip()).resolve())
        for line in (root / "testing_list.txt").read_text().splitlines()
    }
    all_files = sorted(path for name in labels for path in (root / name).glob("*.wav"))
    train_files = [
        path
        for path in all_files
        if str(path.resolve()) not in validation and str(path.resolve()) not in testing
    ]
    val_files = [Path(path) for path in sorted(validation)]
    test_files = [Path(path) for path in sorted(testing)]
    background = [
        _read_wave(path) for path in sorted((root / "_background_noise_").glob("*.wav"))
    ]
    return (
        SpeechDataset(train_files, labels),
        SpeechDataset(val_files, labels),
        SpeechDataset(test_files, labels),
        background,
    )


class M5Encoder(nn.Module):
    def __init__(self, embedding_dim: int = 512):
        super().__init__()
        channels = (1, 64, 128, 256, 512)
        layers = []
        for index in range(4):
            kernel, stride = (80, 16) if index == 0 else (3, 2)
            layers += [
                nn.Conv1d(
                    channels[index],
                    channels[index + 1],
                    kernel,
                    stride,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm1d(channels[index + 1]),
                nn.GELU(),
            ]
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1))
        self.output = nn.Linear(512, embedding_dim)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.output(self.net(waveform.unsqueeze(1)).squeeze(-1))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M5Encoder()
        self.projector = Projector(512)

    def forward_views(self, views: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v, b, n = views.shape
        emb = self.backbone(views.reshape(v * b, n)).reshape(v, b, -1)
        return emb, self.projector(emb)


def _augment(
    waveform: torch.Tensor, generator: torch.Generator, background: list[torch.Tensor]
) -> torch.Tensor:
    batch, length = waveform.shape
    shifts = torch.randint(
        -1600, 1601, (batch,), generator=generator, device=waveform.device
    )
    output = torch.stack(
        [
            torch.roll(row, int(shift))
            for row, shift in zip(waveform, shifts, strict=True)
        ]
    )
    gains = torch.empty((batch, 1), device=waveform.device).uniform_(
        0.7, 1.3, generator=generator
    )
    output = output * gains
    if background:
        bank = background[
            int(
                torch.randint(
                    0,
                    len(background),
                    (),
                    generator=generator,
                    device=waveform.device,
                )
            )
        ].to(waveform.device)
        if len(bank) >= length:
            starts = torch.randint(
                0,
                len(bank) - length + 1,
                (batch,),
                generator=generator,
                device=waveform.device,
            )
            noise = torch.stack(
                [bank[int(start) : int(start) + length] for start in starts]
            )
            output = output + noise * torch.empty(
                (batch, 1), device=waveform.device
            ).uniform_(0.0, 0.1, generator=generator)
    output = output + 0.005 * torch.randn(
        output.shape, device=output.device, generator=generator
    )
    return output.clamp(-1, 1)


@torch.no_grad()
def _extract(
    model: Model, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    features, labels = [], []
    for waveform, target in loader:
        features.append(model.backbone(waveform.to(device)).float().cpu())
        labels.append(target)
    return torch.cat(features).numpy(), torch.cat(labels).numpy()


def _ridge(train_x, train_y, eval_x, eval_y) -> float:
    from sklearn.linear_model import RidgeClassifier

    return float(RidgeClassifier(alpha=1.0).fit(train_x, train_y).score(eval_x, eval_y))


def _evaluate(
    model: Model,
    loaders: tuple[DataLoader, DataLoader, DataLoader],
    device: torch.device,
) -> dict[str, float]:
    train_x, train_y = _extract(model, loaders[0], device)
    val_x, val_y = _extract(model, loaders[1], device)
    test_x, test_y = _extract(model, loaders[2], device)
    from sklearn.neighbors import KNeighborsClassifier

    count = min(25_000, len(train_x))
    idx = np.random.default_rng(0).choice(len(train_x), count, replace=False)
    knn = KNeighborsClassifier(20, weights="distance", metric="cosine", n_jobs=-1).fit(
        train_x[idx], train_y[idx]
    )
    diag = representation_diagnostics(torch.from_numpy(test_x))
    return {
        "val_primary": _ridge(train_x, train_y, val_x, val_y),
        "test_primary": _ridge(train_x, train_y, test_x, test_y),
        "knn20": float(knn.score(test_x, test_y)),
        **diag,
    }


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _wandb(config: Config):
    if not config.wandb_enabled:
        return None
    try:
        import wandb

        immutable = asdict(config) | {
            "experiment": "paper_exp9_speechcommands_seed_confirm",
            "data_sha256": DATA_SHA256,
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
    train_ds, val_ds, test_ds, background = _splits(config)
    loader_args = {
        "batch_size": config.batch_size,
        "num_workers": 0 if config.synthetic else config.workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_args)
    eval_batch = min(512, config.batch_size * 2)
    eval_args = {
        "batch_size": eval_batch,
        "num_workers": loader_args["num_workers"],
        "pin_memory": loader_args["pin_memory"],
    }
    loaders = (
        DataLoader(train_ds, **eval_args),
        DataLoader(val_ds, **eval_args),
        DataLoader(test_ds, **eval_args),
    )
    model = Model().to(device)
    sigreg = build_sigreg().to(device) if config.objective == "sigreg" else None
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    total_steps = config.max_steps or config.epochs * len(train_loader)
    warmup = max(1, int(total_steps * config.warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            min(1.0, (step + 1) / warmup)
            * 0.5
            * (1 + math.cos(math.pi * min(step, total_steps) / total_steps))
        ),
    )
    checkpoint = VOLUME_ROOT / "checkpoints" / f"exp9-{config.run}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    start_epoch = step = 0
    if config.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, step = int(state["epoch"]), int(state["step"])
    wb = _wandb(config)
    print(
        "RUN_SPEC_JSON "
        + json.dumps(
            asdict(config)
            | {
                "primary_metric": "frozen_accuracy",
                "data_sha256": DATA_SHA256,
                "lejepa_revision": LEJEPA_REVISION,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    generator = torch.Generator(device=device).manual_seed(config.seed + 30_000)
    monitor = GpuMonitor()
    monitor.start()
    started = time.perf_counter()
    last_eval = None
    last_features = None
    for epoch in range(start_epoch, config.epochs):
        model.train()
        totals = {
            key: 0.0 for key in ("loss", "align", "entropy", "eff_rank", "mean_std")
        }
        seen = 0
        for waveform, _ in train_loader:
            if config.max_steps and step >= config.max_steps:
                break
            waveform = waveform.to(device, non_blocking=True)
            views = torch.stack(
                (
                    _augment(waveform, generator, background),
                    _augment(waveform, generator, background),
                )
            )
            features, projected = model.forward_views(views)
            last_features = features.detach()
            loss, metrics = objective_loss(
                projected, ObjectiveConfig(config.objective), sigreg
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            seen += 1
            for key in totals:
                value = metrics.get(key, float("nan"))
                totals[key] += value if math.isfinite(value) else 0.0
        if config.stage != "microbench" and (
            (epoch + 1) % config.eval_every == 0 or epoch + 1 == config.epochs
        ):
            last_eval = _evaluate(model, loaders, device)
            payload = {
                "run": config.run,
                "epoch": epoch + 1,
                "step": step,
                **{key: value / max(1, seen) for key, value in totals.items()},
                **last_eval,
                "lr": scheduler.get_last_lr()[0],
            }
            print("EPOCH_JSON " + json.dumps(payload, sort_keys=True), flush=True)
            if wb:
                wb.log(payload, step=step)
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch + 1,
                    "step": step,
                },
                checkpoint,
            )
        if config.max_steps and step >= config.max_steps:
            break
    wall = time.perf_counter() - started
    gpu_metrics = monitor.stop()
    if config.stage == "microbench":
        if last_features is None:
            raise RuntimeError("microbenchmark completed without a training batch")
        last_eval = {
            "val_primary": float("nan"),
            "test_primary": float("nan"),
            "knn20": float("nan"),
            **representation_diagnostics(last_features),
        }
    else:
        last_eval = last_eval or _evaluate(model, loaders, device)
    final = {
        "run": config.run,
        "objective": config.objective,
        "seed": config.seed,
        "lr": config.lr,
        "epochs": config.epochs,
        "steps": step,
        "primary_metric": "frozen_accuracy",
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
        wb.log(final, step=step)
        wb.finish()
    return final


@app.function(
    image=image,
    gpu="A10",
    cpu=12,
    memory=32768,
    timeout=3 * 60 * 60,
    volumes={"/vol": volume},
    secrets=[modal.Secret.from_name("wandb")],
)
def remote_train(config_dict: dict) -> dict:
    # Reuse Exp6's checksum-validated immutable dataset cache. Exp9 checkpoint
    # names remain distinct (``exp9-*``), so no training state is shared.
    os.environ["WHITEJEPA_VOLUME_ROOT"] = "/vol/exp6"
    globals()["VOLUME_ROOT"] = Path("/vol/exp6")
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
            batch_size=32,
            eval_every=1,
            workers=0,
            max_steps=2,
            synthetic=True,
            wandb_enabled=False,
            resume=False,
        )
    if stage == "microbench":
        return Config(
            run,
            objective,
            lr,
            seed,
            stage,
            epochs=1,
            eval_every=1,
            max_steps=100,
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
