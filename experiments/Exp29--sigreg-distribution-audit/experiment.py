"""Inference-only cross-audit of VN and SIGReg checkpoint geometry.

This experiment does not train. It loads the six final Exp1 checkpoints, applies
one fixed held-out multi-crop audit set, and evaluates both exact diagnostics on
every representation: normalized VN entropy and the training-time sliced
Epps--Pulley SIGReg statistic.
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


APP_NAME = os.environ.get("WHITEJEPA_APP", "paper-exp29-sigreg-audit")
RESULTS_MOUNT = "/results"
VOLUME_NAME = "whitejepa-results"
PINNED_LEJEPA = "c293d291ca87cd4fddee9d3fffe4e914c7272052"
CHECKPOINT_DIR = Path(RESULTS_MOUNT) / "checkpoints/Exp51--vn-time-to-quality-mechanism"
AUDIT_SIZE = 1024
AUDIT_BATCH = 128
N_SLICES = 1000
N_POINTS = 17
T_MAX = 3.0
DATA_SEED = 29001
SLICE_SEED = 29002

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

    return Encoder()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _quantiles(values, points=(0, .01, .05, .1, .2, .25, .3, .4, .5, .6, .7, .75, .8, .9, .95, .99, 1)):
    import torch

    q = torch.tensor(points, device=values.device, dtype=values.dtype)
    return [{"q": float(p), "value": float(v)} for p, v in zip(points, torch.quantile(values, q))]


def _moments(projected):
    import torch

    mean = projected.mean(1)
    centered = projected - mean[:, None, :]
    variance = centered.square().mean(1).clamp_min(1e-8)
    skew = centered.pow(3).mean(1) / variance.pow(1.5)
    kurtosis = centered.pow(4).mean(1) / variance.square() - 3
    return {
        "mean_abs": _quantiles(mean.abs().flatten()),
        "variance": _quantiles(variance.flatten()),
        "skew_abs": _quantiles(skew.abs().flatten()),
        "excess_kurtosis_abs": _quantiles(kurtosis.abs().flatten()),
    }


def _audit_representation(z, directions):
    import torch
    import torch.nn.functional as F

    # Exact training-time SIGReg configuration: raw z, per-view samples.
    projected = z @ directions
    t = torch.linspace(0, T_MAX, N_POINTS, device=z.device)
    dt = T_MAX / (N_POINTS - 1)
    phi = torch.exp(-0.5 * t.square())
    weights = torch.full_like(t, 2 * dt) * phi
    weights[[0, -1]] = dt * phi[[0, -1]]
    error_by_t = []
    cos_curve = []
    sin_curve = []
    for index, point in enumerate(t):
        cos_mean = torch.cos(projected * point).mean(1)
        sin_mean = torch.sin(projected * point).mean(1)
        error = (cos_mean - phi[index]).square() + sin_mean.square()
        error_by_t.append(error)
        cos_curve.append(cos_mean)
        sin_curve.append(sin_mean)
    error_by_t = torch.stack(error_by_t, -1)
    slice_stats = (error_by_t * weights).sum(-1) * z.shape[1]

    # Exact VN diagnostic on the same projector outputs.
    u = F.normalize(z.float(), dim=-1, eps=1e-6)
    flat = u.permute(1, 0, 2).reshape(-1, u.shape[-1])
    rho_feature = flat.T @ flat
    rho_feature /= rho_feature.trace().clamp_min(1e-8)
    eig = torch.linalg.eigvalsh(rho_feature).clamp_min(1e-12)
    eig /= eig.sum()
    entropy_raw = -(eig * eig.log()).sum()
    entropy = entropy_raw / math.log(min(flat.shape))
    effective_rank = torch.exp(entropy_raw)

    # Alignment metrics exactly matching each objective's invariance substrate.
    raw_invariance = (z - z.mean(0, keepdim=True)).square().mean()
    pairwise = []
    for i in range(z.shape[0]):
        for j in range(i + 1, z.shape[0]):
            pairwise.append(1 - (u[i] * u[j]).sum(-1))
    cosine_alignment = torch.stack(pairwise).mean()

    frequency = []
    for idx, point in enumerate(t):
        frequency.append({
            "t": float(point),
            "target_real": float(phi[idx]),
            "empirical_real_mean": float(torch.stack(cos_curve, -1)[..., idx].mean()),
            "empirical_imag_mean": float(torch.stack(sin_curve, -1)[..., idx].mean()),
            "squared_error_mean": float(error_by_t[..., idx].mean()),
            "weight": float(weights[idx]),
        })

    representative = []
    global_stats = slice_stats[0]
    for label, quantile in (("p10", .1), ("p50", .5), ("p90", .9)):
        target = torch.quantile(global_stats, quantile)
        slice_index = int((global_stats - target).abs().argmin())
        values = projected[0, :, slice_index]
        hist = torch.histc(values, bins=41, min=-5, max=5)
        hist = hist / hist.sum().clamp_min(1)
        representative.append({
            "label": label,
            "slice_index": slice_index,
            "statistic": float(global_stats[slice_index]),
            "histogram": [
                {"x": -5 + (i + .5) * 10 / 41, "density": float(value)}
                for i, value in enumerate(hist)
            ],
            "characteristic_function": [
                {
                    "t": float(t[idx]),
                    "empirical_real": float(cos_curve[idx][0, slice_index]),
                    "empirical_imag": float(sin_curve[idx][0, slice_index]),
                    "target_real": float(phi[idx]),
                    "squared_error": float(error_by_t[0, slice_index, idx]),
                }
                for idx in range(N_POINTS)
            ],
        })

    return {
        "sigreg": float(slice_stats.mean()),
        "sigreg_slice_quantiles": _quantiles(slice_stats.flatten()),
        "frequency_curve": frequency,
        "projected_moments": _moments(projected),
        "representative_slices": representative,
        "vn_entropy": float(entropy),
        "vn_effective_rank": float(effective_rank),
        "vn_eigenvalues": [float(value) for value in eig.flip(0)],
        "raw_view_invariance": float(raw_invariance),
        "cosine_alignment": float(cosine_alignment),
        "projector_norm_mean": float(z.norm(dim=-1).mean()),
        "projector_norm_std": float(z.norm(dim=-1).std()),
    }


@app.function(
    gpu="A10G",
    cpu=8,
    memory=32768,
    image=image,
    volumes={RESULTS_MOUNT: results_volume},
    timeout=1800,
)
def audit_remote() -> dict:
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
    collected = {run_tag: [] for run_tag, _, _ in RUNS}
    sample_ids = []
    with torch.inference_mode():
        for views, _, indices in loader:
            sample_ids.extend(int(value) for value in indices)
            augmented = []
            for crops in views:
                batch, n_views, channels, height, width = crops.shape
                flat = crops.to(device).reshape(batch * n_views, channels, height, width).float().div_(255)
                flat = augmentation(flat)
                augmented.append(flat.reshape(batch, n_views, channels, height, width))
            views = tuple(augmented)
            for run_tag, _, _ in RUNS:
                with autocast("cuda", dtype=torch.bfloat16):
                    z = models[run_tag].forward_multicrop(views)
                collected[run_tag].append(z.float().cpu())

    generator = torch.Generator(device=device).manual_seed(SLICE_SEED)
    directions = torch.randn(512, N_SLICES, generator=generator, device=device)
    directions /= directions.norm(dim=0, keepdim=True).clamp_min(1e-8)
    audits = []
    for run_tag, arm, seed in RUNS:
        z = torch.cat(collected[run_tag], 1).to(device)
        result = _audit_representation(z, directions)
        audits.append({
            "run_tag": run_tag,
            "arm": arm,
            "seed": seed,
            **checkpoint_meta[run_tag],
            **result,
        })
        print(
            f"[AUDIT] run={run_tag} arm={arm} seed={seed} "
            f"sigreg={result['sigreg']:.6f} vn_entropy={result['vn_entropy']:.6f} "
            f"vn_effective_rank={result['vn_effective_rank']:.3f}",
            flush=True,
        )

    return {
        "protocol": {
            "audit_size": AUDIT_SIZE,
            "audit_batch": AUDIT_BATCH,
            "sample_ids": sample_ids,
            "data_seed": DATA_SEED,
            "slice_seed": SLICE_SEED,
            "n_global": 2,
            "n_local": 6,
            "global_size": 224,
            "local_size": 98,
            "num_slices": N_SLICES,
            "n_points": N_POINTS,
            "t_max": T_MAX,
            "checkpoint_dir": str(CHECKPOINT_DIR),
            "elapsed_seconds": time.perf_counter() - started,
            "gpu": torch.cuda.get_device_name(),
        },
        "audits": audits,
    }


@app.local_entrypoint()
def main() -> None:
    result = audit_remote.remote()
    print("[AUDIT_FINAL] " + json.dumps(result, sort_keys=True), flush=True)
