"""Measured 2D geometry from the six final VN/SIGReg checkpoints.

This experiment does not train. It reuses one fixed held-out augmented view for
all six models and exports two complementary measured projections:

1. a standardized random 2D slice of raw projector outputs, which directly
   visualizes the distribution constrained by SIGReg; and
2. a per-checkpoint PCA of row-normalized frozen backbone features, colored by
   held-out CIFAR-10 class, which visualizes downstream structure.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import modal


APP_NAME = os.environ.get("WHITEJEPA_APP", "paper-exp30-measured-2d")
RESULTS_MOUNT = "/results"
VOLUME_NAME = "whitejepa-results"
PINNED_LEJEPA = "c293d291ca87cd4fddee9d3fffe4e914c7272052"
CHECKPOINT_DIR = Path(RESULTS_MOUNT) / "checkpoints/Exp51--vn-time-to-quality-mechanism"
AUDIT_SIZE = 1024
AUDIT_BATCH = 128
DATA_SEED = 30001
PROJECTION_SEED = 30002

RUNS = [
    (f"promote_vn_lr0.01_w4_s{seed}", "VN", seed) for seed in range(3)
] + [
    (f"backup_sigreg_lr0.001_lam0.02_w4_s{seed}", "SIGReg", seed) for seed in range(3)
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch",
        "torchvision",
        "numpy",
        "kornia",
        f"git+https://github.com/galilai-group/lejepa.git@{PINNED_LEJEPA}",
    )
    .env({"PYTHONUNBUFFERED": "1"})
)
app = modal.App(APP_NAME)
results_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(False)


def _crop_transform(size: int, scale: tuple[float, float]):
    from torchvision.transforms import v2

    return v2.Compose([v2.RandomResizedCrop(size, scale=scale, antialias=True), v2.ToImage()])


class _MultiCrop:
    def __init__(self, base):
        self.base = base
        self.global_tf = _crop_transform(224, (0.3, 1.0))
        self.local_tf = _crop_transform(98, (0.05, 0.3))

    def __len__(self):
        return min(AUDIT_SIZE, len(self.base))

    def __getitem__(self, idx):
        import torch

        image, label = self.base[idx]
        if image.mode != "RGB":
            image = image.convert("RGB")
        global_views = torch.stack([self.global_tf(image) for _ in range(2)])
        local_views = torch.stack([self.local_tf(image) for _ in range(6)])
        return (global_views, local_views), int(label), int(idx)


def _gpu_augmentation():
    import kornia.augmentation as K
    import torch

    return K.AugmentationSequential(
        K.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
        K.RandomGrayscale(p=0.2),
        K.RandomGaussianBlur(kernel_size=(7, 7), sigma=(0.1, 2.0), p=0.5),
        K.RandomSolarize(thresholds=0.0, additions=0.0, p=0.2),
        K.RandomHorizontalFlip(p=0.5),
        K.Normalize(
            mean=torch.tensor([0.485, 0.456, 0.406]),
            std=torch.tensor([0.229, 0.224, 0.225]),
        ),
        same_on_batch=False,
    )


def _encoder():
    import torch.nn as nn
    from torchvision import models

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            backbone = models.resnet18(weights=None)
            backbone.fc = nn.Identity()
            self.backbone = backbone
            self.projector = nn.Sequential(
                nn.Linear(512, 2048, bias=False),
                nn.BatchNorm1d(2048),
                nn.GELU(),
                nn.Linear(2048, 512),
            )

        def forward_multicrop(self, views):
            outputs = []
            for crops in views:
                batch, n_views, channels, height, width = crops.shape
                flat = crops.reshape(batch * n_views, channels, height, width)
                z = self.projector(self.backbone(flat))
                outputs.append(z.reshape(batch, n_views, -1).permute(1, 0, 2))
            return __import__("torch").cat(outputs, 0)

        def forward_geometry(self, images):
            h = self.backbone(images)
            return h, self.projector(h)

    return Encoder()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _geometry(h, z, labels, directions):
    import torch
    import torch.nn.functional as F

    # A random 2D marginal of the exact raw-projector space constrained by
    # SIGReg. Standardization removes arbitrary location/scale while preserving
    # higher-order shape. The same directions are reused for all checkpoints.
    projector_2d = z @ directions
    projector_2d = (
        (projector_2d - projector_2d.mean(0, keepdim=True))
        / projector_2d.std(0, keepdim=True).clamp_min(1e-8)
    )

    # PCA is computed independently because separately trained representation
    # bases are identifiable only up to rotation. Exact SVD is deterministic.
    normalized = F.normalize(h.float(), dim=-1)
    centered = normalized - normalized.mean(0, keepdim=True)
    _, singular, vh = torch.linalg.svd(centered, full_matrices=False)
    components = vh[:2].clone()
    for axis in range(2):
        anchor = components[axis].abs().argmax()
        components[axis] *= components[axis, anchor].sign().clamp(min=-1, max=1)
    backbone_2d = centered @ components.T
    scale = backbone_2d.abs().quantile(0.995).clamp_min(1e-8)
    backbone_display = backbone_2d / scale
    explained = singular.square()
    explained_2d = explained[:2].sum() / explained.sum()

    # Rotation-invariant class-structure diagnostics in the original frozen
    # feature space. Labels are used only after inference for visualization.
    total = centered.square().sum()
    between = torch.zeros((), device=h.device)
    for label in range(10):
        group = normalized[labels == label]
        delta = group.mean(0) - normalized.mean(0)
        between += group.shape[0] * delta.square().sum()
    class_separation = between / total.clamp_min(1e-8)
    similarities = normalized @ normalized.T
    similarities.fill_diagonal_(-float("inf"))
    nearest = similarities.argmax(1)
    knn1 = (labels[nearest] == labels).float().mean()

    points = []
    for index in range(h.shape[0]):
        points.append({
            "sample_index": index,
            "label": int(labels[index]),
            "projector_x": float(projector_2d[index, 0]),
            "projector_y": float(projector_2d[index, 1]),
            "backbone_pca_x": float(backbone_display[index, 0]),
            "backbone_pca_y": float(backbone_display[index, 1]),
        })
    return {
        "points": points,
        "pca_explained_2d": float(explained_2d),
        "class_separation": float(class_separation),
        "heldout_knn1": float(knn1),
    }


@app.function(
    gpu="A10G",
    cpu=8,
    memory=32768,
    image=image,
    volumes={RESULTS_MOUNT: results_volume},
    timeout=1800,
)
def project_remote() -> dict:
    import torch
    from torch.amp import autocast
    from torch.utils.data import DataLoader
    from torchvision import datasets

    started = time.perf_counter()
    _set_seed(DATA_SEED)
    device = "cuda"
    data_root = Path(RESULTS_MOUNT) / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    base = datasets.CIFAR10(root=str(data_root), train=False, download=True, transform=None)
    loader = DataLoader(
        _MultiCrop(base),
        batch_size=AUDIT_BATCH,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    models = {}
    checkpoint_meta = {}
    for run_tag, arm, seed in RUNS:
        path = CHECKPOINT_DIR / f"{run_tag}.pt"
        if not path.exists():
            raise FileNotFoundError(path)
        checkpoint = torch.load(path, map_location="cpu")
        model = _encoder()
        model.load_state_dict(checkpoint["net"], strict=True)
        model.to(device).to(memory_format=torch.channels_last).eval()
        models[run_tag] = model
        checkpoint_meta[run_tag] = {
            "arm": arm,
            "seed": seed,
            "checkpoint_path": str(path),
            "checkpoint_sha256": _sha256(path),
            "checkpoint_epoch": int(checkpoint["epoch"]) + 1,
            "source_objective": checkpoint["objective"],
        }

    augmentation = _gpu_augmentation().to(device)
    collected_h = {run_tag: [] for run_tag, _, _ in RUNS}
    collected_z = {run_tag: [] for run_tag, _, _ in RUNS}
    sample_ids = []
    labels_all = []
    with torch.inference_mode():
        for views, labels, indices in loader:
            sample_ids.extend(int(value) for value in indices)
            labels_all.extend(int(value) for value in labels)
            augmented = []
            for crops in views:
                batch, n_views, channels, height, width = crops.shape
                flat = crops.to(device).reshape(batch * n_views, channels, height, width).float().div_(255)
                flat = augmentation(flat)
                augmented.append(flat.reshape(batch, n_views, channels, height, width))
            views = tuple(augmented)
            global_view = views[0][:, 0].contiguous(memory_format=torch.channels_last)
            for run_tag, _, _ in RUNS:
                with autocast("cuda", dtype=torch.bfloat16):
                    h, z = models[run_tag].forward_geometry(global_view)
                collected_h[run_tag].append(h.float().cpu())
                collected_z[run_tag].append(z.float().cpu())

    generator = torch.Generator(device=device).manual_seed(PROJECTION_SEED)
    directions = torch.randn(512, 2, generator=generator, device=device)
    directions = torch.linalg.qr(directions, mode="reduced").Q
    labels_tensor = torch.tensor(labels_all, device=device)
    projections = []
    for run_tag, arm, seed in RUNS:
        h = torch.cat(collected_h[run_tag]).to(device)
        z = torch.cat(collected_z[run_tag]).to(device)
        result = _geometry(h, z, labels_tensor, directions)
        projections.append({
            "run_tag": run_tag,
            "arm": arm,
            "seed": seed,
            **checkpoint_meta[run_tag],
            **result,
        })
        print(
            f"[PROJECTION] run={run_tag} arm={arm} seed={seed} "
            f"pca2={result['pca_explained_2d']:.6f} "
            f"class_sep={result['class_separation']:.6f} "
            f"knn1={result['heldout_knn1']:.6f}",
            flush=True,
        )

    return {
        "protocol": {
            "audit_size": AUDIT_SIZE,
            "audit_batch": AUDIT_BATCH,
            "sample_ids": sample_ids,
            "data_seed": DATA_SEED,
            "projection_seed": PROJECTION_SEED,
            "view": "first_global",
            "projector_projection": "fixed random orthonormalized directions, per-axis standardized",
            "backbone_projection": "per-checkpoint exact PCA of row-normalized features, 99.5% display scaling",
            "checkpoint_dir": str(CHECKPOINT_DIR),
            "elapsed_seconds": time.perf_counter() - started,
            "gpu": torch.cuda.get_device_name(),
        },
        "projections": projections,
    }


@app.local_entrypoint()
def main() -> None:
    result = project_remote.remote()
    print("[PROJECTION_FINAL] " + json.dumps(result, sort_keys=True), flush=True)
