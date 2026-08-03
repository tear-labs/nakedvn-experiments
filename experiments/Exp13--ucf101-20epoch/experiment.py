"""Exp13: conditional 20-epoch VN/SIGReg UCF101 official-split endpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import ssl
import subprocess
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import modal
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models.video import mc3_18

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
APP_NAME = os.environ.get("WHITEJEPA_APP", "paper-exp13-ucf101-20epoch")
VOLUME_ROOT = Path(os.environ.get("WHITEJEPA_VOLUME_ROOT", str(BASE / "data_cache")))
VIDEO_URL = "https://www.crcv.ucf.edu/data/UCF101/UCF101.rar"
SPLIT_URL = (
    "https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip"
)
EXPECTED_DOWNLOAD_BYTES = {
    VIDEO_URL: 6_932_971_618,
    SPLIT_URL: 113_943,
}
GPU_PRICE_SEC = float(os.environ.get("GPU_PRICE_SEC", "0.000306"))
LEJEPA_REVISION = "c293d291ca87cd4fddee9d3fffe4e914c7272052"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "unar")
    .pip_install(
        "torch==2.12.0",
        "torchvision==0.27.0",
        "torchcodec==0.14.0",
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
    epochs: int = 5
    batch_size: int = 32
    frames: int = 8
    crop_size: int = 112
    weight_decay: float = 1e-4
    warmup_ratio: float = 0.05
    eval_every: int = 1
    workers: int = 8
    max_steps: int = 0
    synthetic: bool = False
    compile_model: bool = True
    resume: bool = True
    wandb_enabled: bool = True
    ucf_split: int = 1


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> None:
    expected_bytes = EXPECTED_DOWNLOAD_BYTES[url]
    if destination.exists() and destination.stat().st_size == expected_bytes:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    context = ssl.create_default_context()
    # UCF's official host currently serves a certificate without a trusted issuer.
    # Scope the exception to that exact host and enforce the official byte count.
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    request = urllib.request.Request(url, headers={"User-Agent": "WhiteJepa/1.0"})
    with urllib.request.urlopen(request, context=context, timeout=60) as response:
        content_length = int(response.headers.get("Content-Length", -1))
        if content_length != expected_bytes:
            raise RuntimeError(
                f"unexpected Content-Length for {url}: {content_length} != {expected_bytes}"
            )
        with partial.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=8 << 20)
    if partial.stat().st_size != expected_bytes:
        raise RuntimeError(f"incomplete download for {url}: {partial.stat().st_size}")
    partial.replace(destination)


def _last_decodable_frame(decoder, reported_count: int) -> int:
    """Find the final contiguous decodable frame when AVI metadata overreports."""
    low, high = 0, max(0, reported_count - 1)
    while low < high:
        middle = (low + high + 1) // 2
        try:
            decoder.get_frames_at(indices=[middle])
            low = middle
        except RuntimeError:
            high = middle - 1
    return low


def _decode_clip(videos_root: Path, record: dict) -> np.ndarray:
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(str(videos_root / record["path"]), device="cpu")
    count = int(decoder.metadata.num_frames)
    indices = np.linspace(0, max(0, count - 1), 16).round().astype("int64").tolist()
    try:
        decoded = decoder.get_frames_at(indices=indices).data.float()
    except RuntimeError:
        final_index = _last_decodable_frame(decoder, count)
        indices = np.linspace(0, final_index, 16).round().astype("int64").tolist()
        try:
            decoded = decoder.get_frames_at(indices=indices).data.float()
        except RuntimeError:
            path = videos_root / record["path"]
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-vf",
                    "scale=171:128",
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ],
                check=True,
                capture_output=True,
            )
            frame_bytes = 128 * 171 * 3
            frame_count = len(result.stdout) // frame_bytes
            if frame_count == 0:
                raise RuntimeError(f"ffmpeg decoded no frames from {record['path']}")
            frames = np.frombuffer(
                result.stdout[: frame_count * frame_bytes], dtype="uint8"
            ).reshape(frame_count, 128, 171, 3)
            sample = (
                np.linspace(0, frame_count - 1, 16).round().astype("int64").tolist()
            )
            return frames[sample].transpose(0, 3, 1, 2).copy()
    return (
        F.interpolate(decoded, size=(128, 171), mode="bilinear", align_corners=False)
        .clamp(0, 255)
        .byte()
        .numpy()
    )


def prepare_cache() -> dict:
    """Download official assets and make fixed-size uint8 frame shards once."""
    raw = VOLUME_ROOT / "ucf101" / "raw"
    cache = VOLUME_ROOT / "ucf101" / "cache"
    manifest_path = cache / "manifest.json"
    frames_path = cache / "frames.npy"
    progress_path = cache / "progress.txt"
    if manifest_path.exists() and frames_path.exists():
        return json.loads(manifest_path.read_text())
    video_archive = raw / "UCF101.rar"
    split_archive = raw / "UCF101TrainTestSplits-RecognitionTask.zip"
    _download(VIDEO_URL, video_archive)
    _download(SPLIT_URL, split_archive)
    videos_root = raw / "UCF-101"
    extract_marker = raw / ".ucf101_extracted"
    if not extract_marker.exists():
        shutil.rmtree(videos_root, ignore_errors=True)
        subprocess.run(
            [
                "unar",
                "-force-overwrite",
                "-output-directory",
                str(raw),
                str(video_archive),
            ],
            check=True,
        )
        video_count = sum(1 for _ in videos_root.rglob("*.avi"))
        if video_count != 13_320:
            raise RuntimeError(f"incomplete UCF101 extraction: {video_count} videos")
        extract_marker.write_text(f"{video_count}\n", encoding="utf-8")
    split_root = raw / "ucfTrainTestlist"
    if not split_root.exists():
        with zipfile.ZipFile(split_archive) as handle:
            handle.extractall(raw)
    train_names = [
        line.split()[0]
        for line in (split_root / "trainlist01.txt").read_text().splitlines()
        if line.strip()
    ]
    test_names = [
        line.strip()
        for line in (split_root / "testlist01.txt").read_text().splitlines()
        if line.strip()
    ]
    labels = {
        name: index
        for index, name in enumerate(
            sorted({Path(item).parent.name for item in train_names + test_names})
        )
    }
    records = []
    for split, names in (("train", train_names), ("test", test_names)):
        for name in names:
            match = re.search(r"_g(\d+)_c\d+\.avi$", name)
            if not match:
                raise RuntimeError(f"cannot parse UCF group from {name}")
            records.append(
                {
                    "path": name,
                    "split": split,
                    "label": labels[Path(name).parent.name],
                    "group": int(match.group(1)),
                }
            )
    cache.mkdir(parents=True, exist_ok=True)
    start_record = 0
    if frames_path.exists() and progress_path.exists():
        array = np.lib.format.open_memmap(frames_path, mode="r+")
        start_record = int(progress_path.read_text())
    else:
        array = np.lib.format.open_memmap(
            frames_path,
            mode="w+",
            dtype="uint8",
            shape=(len(records), 16, 3, 128, 171),
        )
    torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=16) as executor:
        for start in range(start_record, len(records), 200):
            stop = min(start + 200, len(records))
            decoded_batch = executor.map(
                lambda record: _decode_clip(videos_root, record), records[start:stop]
            )
            for index, decoded in zip(range(start, stop), decoded_batch, strict=True):
                array[index] = decoded
            array.flush()
            progress_path.write_text(f"{stop}\n", encoding="utf-8")
            print(f"[cache] {stop}/{len(records)}", flush=True)
    array.flush()
    progress_path.unlink(missing_ok=True)
    manifest = {
        "video_url": VIDEO_URL,
        "split_url": SPLIT_URL,
        "video_sha256": _sha(video_archive),
        "split_sha256": _sha(split_archive),
        "shape": list(array.shape),
        "records": records,
        "labels": labels,
    }
    manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    return manifest


class UCFDataset(Dataset):
    def __init__(self, indices: list[int], synthetic: bool = False, size: int = 64):
        self.indices, self.synthetic, self.size = indices, synthetic, size
        self.frames = None
        self.records = None
        if not synthetic:
            root = VOLUME_ROOT / "ucf101" / "cache"
            manifest = json.loads((root / "manifest.json").read_text())
            self.records = manifest["records"]
            self.frames = np.load(root / "frames.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = self.indices[item]
        if self.synthetic:
            generator = torch.Generator().manual_seed(index)
            label = index % 8
            clip = torch.randint(
                0,
                256,
                (16, 3, self.size, self.size),
                dtype=torch.uint8,
                generator=generator,
            )
            clip[:, :, label : label + 8, :] = 255
            return clip, label
        return torch.from_numpy(np.array(self.frames[index], copy=True)), int(
            self.records[index]["label"]
        )

def official_membership(split_root: Path, split: int, record_paths: set[str], expected_count: int = 13_320):
    train = {line.split()[0] for line in (split_root / f"trainlist0{split}.txt").read_text().splitlines() if line.strip()}
    test = {line.strip() for line in (split_root / f"testlist0{split}.txt").read_text().splitlines() if line.strip()}
    if train & test or len(train | test) != expected_count: raise RuntimeError("official UCF split membership is overlapping or incomplete")
    if record_paths != train | test: raise RuntimeError("decoded cache does not exactly cover official split membership")
    return train, test

def partition_records(records: list[dict], train_names: set[str], test_names: set[str]):
    train_by_class: dict[int, list[int]] = {}
    for record in records:
        if record["path"] in train_names: train_by_class.setdefault(int(record["label"]), []).append(int(record["group"]))
    val_groups = {label: min(set(groups), key=lambda group: hashlib.sha256(f"{label}:{group}".encode()).hexdigest()) for label, groups in train_by_class.items()}
    train, val, test = [], [], []
    for index, record in enumerate(records):
        if record["path"] in test_names: test.append(index)
        elif int(record["group"]) == val_groups[int(record["label"])]: val.append(index)
        else: train.append(index)
    assert not ({(records[i]["label"],records[i]["group"]) for i in train} & {(records[i]["label"],records[i]["group"]) for i in val})
    return train, val, test


def _datasets(config: Config) -> tuple[UCFDataset, UCFDataset, UCFDataset]:
    if config.synthetic:
        return (
            UCFDataset(list(range(16)), True, 64),
            UCFDataset(list(range(16, 24)), True, 64),
            UCFDataset(list(range(24, 32)), True, 64),
        )
    manifest_path = VOLUME_ROOT / "ucf101" / "cache" / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError("UCF cache missing; run the prepare-data Modal stage first")
    records = json.loads(manifest_path.read_text())["records"]
    if config.ucf_split not in (1, 2, 3):
        raise ValueError(f"invalid official UCF split: {config.ucf_split}")
    split_root = VOLUME_ROOT / "ucf101" / "raw" / "ucfTrainTestlist"
    train_names, test_names = official_membership(split_root, config.ucf_split, {record["path"] for record in records})
    train, val, test = partition_records(records, train_names, test_names)
    return UCFDataset(train), UCFDataset(val), UCFDataset(test)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = mc3_18(weights=None)
        self.backbone.fc = nn.Identity()
        self.projector = Projector(512)

    def forward_views(self, views: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v, b, c, t, h, w = views.shape
        emb = self.backbone(views.reshape(v * b, c, t, h, w)).reshape(v, b, -1)
        return emb, self.projector(emb)


def _view(
    clips: torch.Tensor, config: Config, generator: torch.Generator, train: bool = True
) -> torch.Tensor:
    # Input B,T,C,H,W uint8; sample one coherent crop and temporal window per view.
    clips = clips.float().div_(255)
    start_t = (
        int(
            torch.randint(
                0, 17 - config.frames, (), generator=generator, device=clips.device
            )
        )
        if train
        else (16 - config.frames) // 2
    )
    clips = clips[:, start_t : start_t + config.frames]
    height, width = clips.shape[-2:]
    crop = min(height, width, config.crop_size + (16 if train else 0))
    top = (
        int(
            torch.randint(
                0, height - crop + 1, (), generator=generator, device=clips.device
            )
        )
        if train
        else (height - crop) // 2
    )
    left = (
        int(
            torch.randint(
                0, width - crop + 1, (), generator=generator, device=clips.device
            )
        )
        if train
        else (width - crop) // 2
    )
    clips = clips[..., top : top + crop, left : left + crop]
    clips = F.interpolate(
        clips.reshape(-1, 3, crop, crop),
        size=(config.crop_size, config.crop_size),
        mode="bilinear",
        align_corners=False,
    ).reshape(clips.shape[0], config.frames, 3, config.crop_size, config.crop_size)
    if train:
        flip = (
            torch.rand((clips.shape[0],), generator=generator, device=clips.device)
            < 0.5
        )
        clips[flip] = clips[flip].flip(-1)
        gains = torch.empty((clips.shape[0], 1, 3, 1, 1), device=clips.device).uniform_(
            0.8, 1.2, generator=generator
        )
        clips = (clips * gains).clamp(0, 1)
    mean = clips.new_tensor((0.43216, 0.394666, 0.37645)).view(1, 1, 3, 1, 1)
    std = clips.new_tensor((0.22803, 0.22145, 0.216989)).view(1, 1, 3, 1, 1)
    return (
        ((clips - mean) / std)
        .permute(0, 2, 1, 3, 4)
        .contiguous(memory_format=torch.channels_last_3d)
    )


@torch.no_grad()
def _extract(
    model: Model, loader: DataLoader, config: Config, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    features, labels = [], []
    generator = torch.Generator(device=device).manual_seed(0)
    for clips, target in loader:
        features.append(
            model.backbone(
                _view(
                    clips.to(device, non_blocking=True), config, generator, train=False
                )
            )
            .float()
            .cpu()
        )
        labels.append(target)
    return torch.cat(features).numpy(), torch.cat(labels).numpy()


def _ridge(train_x, train_y, eval_x, eval_y) -> float:
    from sklearn.linear_model import RidgeClassifier

    return float(RidgeClassifier(alpha=1.0).fit(train_x, train_y).score(eval_x, eval_y))


def _evaluate(
    model: Model,
    loaders: tuple[DataLoader, DataLoader, DataLoader],
    config: Config,
    device: torch.device,
) -> dict[str, float]:
    train_x, train_y = _extract(model, loaders[0], config, device)
    val_x, val_y = _extract(model, loaders[1], config, device)
    test_x, test_y = _extract(model, loaders[2], config, device)
    from sklearn.neighbors import KNeighborsClassifier

    knn = KNeighborsClassifier(
        min(20, len(train_x)), weights="distance", metric="cosine", n_jobs=-1
    ).fit(train_x, train_y)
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
            "experiment": "paper_exp13_ucf101_20epoch",
            "split": config.ucf_split,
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
    train_ds, val_ds, test_ds = _datasets(config)
    workers = 0 if config.synthetic else config.workers
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    eval_batch = max(1, config.batch_size)
    eval_args = {
        "batch_size": eval_batch,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
    }
    loaders = (
        DataLoader(train_ds, **eval_args),
        DataLoader(val_ds, **eval_args),
        DataLoader(test_ds, **eval_args),
    )
    model = Model().to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last_3d)
    # Compile only remote real-data runs; keep the eager model for portable smokes.
    if config.compile_model and not config.synthetic and hasattr(torch, "compile"):
        try:
            model.backbone = torch.compile(model.backbone)
        except Exception as exc:
            print(f"[compile-warning] {exc}", flush=True)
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
    checkpoint = VOLUME_ROOT / "checkpoints" / f"exp13-{config.run}.pt"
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
                "ucf_split": config.ucf_split,
                "lejepa_revision": LEJEPA_REVISION,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    generator = torch.Generator(device=device).manual_seed(config.seed + 40_000)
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
        for clips, _ in train_loader:
            if config.max_steps and step >= config.max_steps:
                break
            clips = clips.to(device, non_blocking=True)
            views = torch.stack(
                (_view(clips, config, generator), _view(clips, config, generator))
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
            last_eval = _evaluate(model, loaders, config, device)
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
        last_eval = last_eval or _evaluate(model, loaders, config, device)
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
    image=image, cpu=32, memory=65536, timeout=12 * 60 * 60, volumes={"/vol": volume}
)
def remote_prepare() -> dict:
    os.environ["WHITEJEPA_VOLUME_ROOT"] = "/vol/exp7"
    globals()["VOLUME_ROOT"] = Path("/vol/exp7")
    result = prepare_cache()
    volume.commit()
    return {key: value for key, value in result.items() if key != "records"}


@app.function(
    image=image,
    gpu="A10",
    cpu=16,
    memory=65536,
    timeout=8 * 60 * 60,
    volumes={"/vol": volume},
    secrets=[modal.Secret.from_name("wandb")],
)
def remote_train(config_dict: dict) -> dict:
    os.environ["WHITEJEPA_VOLUME_ROOT"] = "/vol/exp7"
    globals()["VOLUME_ROOT"] = Path("/vol/exp7")
    result = train(Config(**config_dict))
    volume.commit()
    return result


def _config(
    stage: str, objective: str, lr: float, seed: int, batch_size: int = 64,
    ucf_split: int = 1,
) -> Config:
    run = f"{stage}_{objective}_lr{lr:g}_b{batch_size}_split{ucf_split}_s{seed}"
    if stage == "smoke":
        return Config(
            run,
            objective,
            lr,
            seed,
            stage,
            epochs=1,
            batch_size=2,
            frames=4,
            crop_size=48,
            eval_every=1,
            workers=0,
            max_steps=2,
            synthetic=True,
            compile_model=False,
            wandb_enabled=False,
            resume=False,
            ucf_split=ucf_split,
        )
    if stage == "microbench":
        return Config(
            run,
            objective,
            lr,
            seed,
            stage,
            epochs=1,
            batch_size=batch_size,
            eval_every=1,
            max_steps=100,
            resume=False,
            ucf_split=ucf_split,
        )
    if stage == "long":
        return Config(run, objective, lr, seed, stage, epochs=20, batch_size=batch_size, ucf_split=ucf_split)
    return Config(run, objective, lr, seed, stage, batch_size=batch_size, ucf_split=ucf_split)


@app.local_entrypoint()
def main(
    stage: str = "smoke",
    objective: str = "vn",
    lr: float = 1e-3,
    seed: int = 0,
    batch_size: int = 32,
    ucf_split: int = 1,
    local: bool = False,
):
    if stage == "prepare-data":
        remote_prepare.spawn()
        return
    config = _config(stage, objective, lr, seed, batch_size, ucf_split)
    if local or stage == "smoke":
        train(config)
    else:
        remote_train.spawn(asdict(config))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("smoke", "microbench", "screen", "long", "prepare-data"),
        default="smoke",
    )
    parser.add_argument(
        "--objective", choices=("vn", "sigreg", "alignonly"), default="vn"
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ucf-split", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    if args.stage == "prepare-data":
        prepare_cache()
    else:
        train(_config(args.stage, args.objective, args.lr, args.seed, args.batch_size, args.ucf_split))
