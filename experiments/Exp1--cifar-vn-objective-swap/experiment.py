"""Matched-objective CIFAR time-to-quality and optimization-mechanism study.

This script is copied into the pinned upstream LeJEPA clone by
`prepare_upstream.sh`. It intentionally keeps the training/eval path shared
between the original SIGReg objective and NakedVN; only the SSL objective changes.
"""
from __future__ import annotations

import math
import os
import random
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import modal
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models
from torchvision.transforms import v2 as transforms_v2
from tqdm import tqdm


APP_NAME = os.environ.get("WHITEJEPA_APP", "paper-exp51-vn-time-to-quality")
RESULTS_MOUNT = "/results"
DEFAULT_VOLUME = "whitejepa-results"
PINNED_LEJEPA = "c293d291ca87cd4fddee9d3fffe4e914c7272052"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .pip_install(
        "torch",
        "torchvision",
        "tqdm",
        "numpy",
        "scipy",
        "kornia",
        f"git+https://github.com/galilai-group/lejepa.git@{PINNED_LEJEPA}",
    )
    .env({"PYTHONUNBUFFERED": "1"})
)

app = modal.App(APP_NAME)
results_volume = modal.Volume.from_name(DEFAULT_VOLUME, create_if_missing=True)


@dataclass
class Config:
    run_tag: str
    objective: Literal["sigreg", "nakedvn", "nakedvn_lowpass", "nakedvn_avgfree"] = "sigreg"
    loss_substrate: Literal["projector", "backbone"] = "projector"
    eval_substrate: Literal["backbone", "projector"] = "backbone"
    seed: int = 0
    epochs: int = 20
    schedule_epochs: int = 120
    batch_size: int = 512
    lr: float = 5e-4
    min_lr_ratio: float = 1e-3
    warmup_epochs: int = 10
    weight_decay: float = 5e-4
    img_size: int = 224
    local_size: int = 98
    n_global: int = 2
    n_local: int = 6
    embedding_dim: int = 512
    projector_dim: int = 512
    hidden_dim: int = 2048
    projector_depth: int = 2
    bstat_lambda: float = 0.05
    bstat_num_slices: int = 1000
    align_weight: float = 1.0
    entropy_weight: float = 0.5
    norm_var_weight: float = 0.0
    eval_feature_norm: Literal["raw", "unit"] = "raw"
    lowpass_kernel: Literal["laplacian", "rbf"] = "laplacian"
    lowpass_steps: int = 1
    lowpass_mix: float = 0.5
    eval_epochs: tuple[int, ...] = (1, 5, 10, 15, 20)
    c100_eval_epochs: tuple[int, ...] = (20,)
    eval_train_cap: int = 10000
    probe_epochs: int = 100
    checkpoint_probe_epochs: int = 25
    knn_k: int = 20
    num_workers: int = 12
    mechanism_epochs: tuple[int, ...] = (1, 5, 20)
    compile_model: bool = False
    channels_last: bool = True
    microbench: bool = False
    full_final_eval: bool = False


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def _crop_transform(size: int, scale: tuple[float, float]):
    return transforms_v2.Compose([
        transforms_v2.RandomResizedCrop(size, scale=scale, antialias=True),
        transforms_v2.ToImage(),
    ])


def _build_gpu_augmentation():
    import kornia.augmentation as K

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


def _clean_transform(size: int):
    return transforms_v2.Compose(
        [
            transforms_v2.Resize(size),
            transforms_v2.CenterCrop(size),
            transforms_v2.ToImage(),
            transforms_v2.ToDtype(torch.float32, scale=True),
            transforms_v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class MultiCropCIFAR(Dataset):
    def __init__(self, base: Dataset, cfg: Config):
        self.base = base
        self.cfg = cfg
        self.global_tf = _crop_transform(cfg.img_size, (0.3, 1.0))
        self.local_tf = _crop_transform(cfg.local_size, (0.05, 0.3))

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        img, label = self.base[idx]
        if img.mode != "RGB":
            img = img.convert("RGB")
        g = torch.stack([self.global_tf(img) for _ in range(self.cfg.n_global)])
        loc = torch.stack([self.local_tf(img) for _ in range(self.cfg.n_local)])
        return (g, loc), int(label)


class CleanCIFAR(Dataset):
    def __init__(self, base: Dataset, img_size: int):
        self.base = base
        self.tf = _clean_transform(img_size)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        img, label = self.base[idx]
        if img.mode != "RGB":
            img = img.convert("RGB")
        return self.tf(img), int(label)


class Encoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 512,
        projector_dim: int = 512,
        hidden_dim: int = 2048,
        projector_depth: int = 2,
    ):
        super().__init__()
        base = models.resnet18(weights=None)
        base.fc = nn.Identity()
        self.backbone = base
        if projector_depth <= 0:
            self.projector = nn.Identity()
            self.projector_dim = embedding_dim
        else:
            self.projector = nn.Sequential(
                nn.Linear(embedding_dim, hidden_dim, bias=False),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, projector_dim),
            )
            self.projector_dim = projector_dim

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.backbone(x)
        proj = self.projector(emb)
        return emb, proj

    def forward_multicrop(self, views) -> tuple[torch.Tensor, torch.Tensor]:
        globals_, locals_ = views
        z_parts = []
        e_parts = []
        for crops in (globals_, locals_):
            b, v, c, h, w = crops.shape
            emb, proj = self.encode(crops.reshape(b * v, c, h, w))
            e_parts.append(emb.reshape(b, v, -1).permute(1, 0, 2))
            z_parts.append(proj.reshape(b, v, -1).permute(1, 0, 2))
        return torch.cat(e_parts, 0), torch.cat(z_parts, 0)


def _build_sigreg(num_slices: int) -> nn.Module:
    from lejepa.multivariate import SlicingUnivariateTest
    from lejepa.univariate import EppsPulley

    return SlicingUnivariateTest(
        univariate_test=EppsPulley(t_max=3, n_points=17),
        num_slices=num_slices,
        reduction="mean",
    )


def _normalized_vn_entropy(x: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    with autocast("cuda", enabled=False):
        xf = x.float()
        gram = xf @ xf.T
        gram = gram / gram.trace().clamp_min(eps)
        eig = torch.linalg.eigvalsh(gram).clamp_min(eps)
        eig = eig / eig.sum().clamp_min(eps)
        entropy = -(eig * eig.log()).sum()
        denom = math.log(max(2, min(x.shape)))
        return entropy / denom, eig


def _pairwise_sq_dists(x: torch.Tensor) -> torch.Tensor:
    sq = (x * x).sum(dim=-1)
    return (sq[:, None] + sq[None, :] - 2.0 * (x @ x.T)).clamp_min(0.0)


def _median_offdiag(x: torch.Tensor, eps: float) -> torch.Tensor:
    m = x.size(0)
    if m <= 1:
        return x.new_tensor(1.0)
    mask = ~torch.eye(m, dtype=torch.bool, device=x.device)
    return x.detach()[mask].median().clamp_min(eps)


def _lowpass_gram(x: torch.Tensor, kernel: str, eps: float = 1e-6) -> torch.Tensor:
    d2 = _pairwise_sq_dists(x)
    if kernel == "rbf":
        gamma = 1.0 / (2.0 * _median_offdiag(d2, eps))
        return torch.exp(-gamma * d2)
    if kernel == "laplacian":
        d = (d2 + eps).sqrt()
        gamma = 1.0 / _median_offdiag(d, eps)
        return torch.exp(-gamma * d)
    raise ValueError(f"unsupported lowpass_kernel={kernel!r}")


def _loss_sigreg(z: torch.Tensor, sigreg: nn.Module, cfg: Config) -> tuple[torch.Tensor, dict[str, float]]:
    inv = (z - z.mean(0, keepdim=True)).square().mean()
    reg = sigreg(z.float())
    loss = (1.0 - cfg.bstat_lambda) * inv + cfg.bstat_lambda * reg
    return loss, {
        "_invariance_tensor": (1.0 - cfg.bstat_lambda) * inv,
        "_regularizer_tensor": cfg.bstat_lambda * reg,
        "inv": inv.item(),
        "reg": reg.item(),
        "align": float("nan"),
        "entropy": float("nan"),
        "raw_disagree": float("nan"),
        "raw_resid": float("nan"),
        "eff_content": float("nan"),
        "norm_var": float("nan"),
        "log_norm_mean": float("nan"),
        "log_norm_std": float("nan"),
    }


def _log_norm_stats(z: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flat = z.float().reshape(-1, z.shape[-1])
    log_norm = flat.norm(dim=-1).clamp_min(eps).log()
    return log_norm.var(unbiased=False), log_norm.mean(), log_norm.std(unbiased=False)


def _loss_nakedvn(z: torch.Tensor, cfg: Config) -> tuple[torch.Tensor, dict[str, float]]:
    norm_var, log_norm_mean, log_norm_std = _log_norm_stats(z)
    z_hat = F.normalize(z.float(), dim=-1, eps=1e-6)
    content = F.normalize(z_hat.mean(0), dim=-1, eps=1e-6)
    align = 1.0 - (z_hat * content.unsqueeze(0)).sum(-1).mean()
    entropy, eig = _normalized_vn_entropy(content)
    loss = cfg.align_weight * align - cfg.entropy_weight * entropy + cfg.norm_var_weight * norm_var
    eff_rank = torch.exp(-(eig * eig.log()).sum()).item()
    raw_resid = (z_hat - content.unsqueeze(0)).square().mean()
    return loss, {
        "_invariance_tensor": cfg.align_weight * align,
        "_regularizer_tensor": -cfg.entropy_weight * entropy + cfg.norm_var_weight * norm_var,
        "inv": float("nan"),
        "reg": float("nan"),
        "align": align.item(),
        "entropy": entropy.item(),
        "raw_disagree": align.item(),
        "raw_resid": raw_resid.item(),
        "eff_content": eff_rank,
        "norm_var": norm_var.item(),
        "log_norm_mean": log_norm_mean.item(),
        "log_norm_std": log_norm_std.item(),
    }


def _loss_nakedvn_avgfree(z: torch.Tensor, cfg: Config) -> tuple[torch.Tensor, dict[str, float]]:
    """Average-free NakedVN: pairwise same-origin invariance plus all-view entropy."""
    with autocast("cuda", enabled=False):
        norm_var, log_norm_mean, log_norm_std = _log_norm_stats(z)
        u = F.normalize(z.float(), dim=-1, eps=1e-6)
        v, _n, _d = u.shape
        if v < 2:
            raise ValueError("nakedvn_avgfree requires at least two augmented views")

        pair_losses = []
        for i in range(v):
            for j in range(i + 1, v):
                pair_losses.append(1.0 - (u[i] * u[j]).sum(dim=-1))
        align = torch.stack(pair_losses, dim=0).mean()

        flat = u.reshape(-1, u.size(-1))
        entropy, eig = _normalized_vn_entropy(flat)
        loss = cfg.align_weight * align - cfg.entropy_weight * entropy + cfg.norm_var_weight * norm_var
        eff_rank = torch.exp(-(eig * eig.log()).sum()).item()
        raw_resid = pair_losses[0].new_tensor(0.0)
        for loss_ij in pair_losses:
            raw_resid = raw_resid + loss_ij.mean()
        raw_resid = raw_resid / len(pair_losses)

    return loss, {
        "_invariance_tensor": cfg.align_weight * align,
        "_regularizer_tensor": -cfg.entropy_weight * entropy + cfg.norm_var_weight * norm_var,
        "inv": float("nan"),
        "reg": float("nan"),
        "align": align.item(),
        "entropy": entropy.item(),
        "raw_disagree": align.item(),
        "raw_resid": raw_resid.item(),
        "eff_content": eff_rank,
        "norm_var": norm_var.item(),
        "log_norm_mean": log_norm_mean.item(),
        "log_norm_std": log_norm_std.item(),
    }


def _loss_nakedvn_lowpass(z: torch.Tensor, cfg: Config) -> tuple[torch.Tensor, dict[str, float]]:
    with autocast("cuda", enabled=False):
        norm_var, log_norm_mean, log_norm_std = _log_norm_stats(z)
        u = F.normalize(z.float(), dim=-1, eps=1e-6)
        v, n, d = u.shape
        flat = u.reshape(v * n, d)
        k = _lowpass_gram(flat, cfg.lowpass_kernel)
        degree = k.sum(dim=1).clamp_min(1e-6)
        smooth = degree.rsqrt()[:, None] * k * degree.rsqrt()[None, :]

        low_flat = flat
        for _ in range(max(0, int(cfg.lowpass_steps))):
            low_flat = smooth @ low_flat
        mix = max(0.0, min(1.0, float(cfg.lowpass_mix)))
        low_flat = (1.0 - mix) * flat + mix * low_flat
        low_flat = F.normalize(low_flat, dim=-1, eps=1e-6)
        low = low_flat.reshape(v, n, d)

        low_content = F.normalize(low.mean(0), dim=-1, eps=1e-6)
        align = 1.0 - (low * low_content.unsqueeze(0)).sum(-1).mean()

        raw_content = F.normalize(u.mean(0), dim=-1, eps=1e-6)
        entropy, eig = _normalized_vn_entropy(raw_content)
        raw_disagree = 1.0 - (u * raw_content.unsqueeze(0)).sum(-1).mean()
        raw_resid = (u - raw_content.unsqueeze(0)).square().mean()

        loss = cfg.align_weight * align - cfg.entropy_weight * entropy + cfg.norm_var_weight * norm_var
        eff_rank = torch.exp(-(eig * eig.log()).sum()).item()

    return loss, {
        "_invariance_tensor": cfg.align_weight * align,
        "_regularizer_tensor": -cfg.entropy_weight * entropy + cfg.norm_var_weight * norm_var,
        "inv": float("nan"),
        "reg": float("nan"),
        "align": align.item(),
        "entropy": entropy.item(),
        "raw_disagree": raw_disagree.item(),
        "raw_resid": raw_resid.item(),
        "eff_content": eff_rank,
        "norm_var": norm_var.item(),
        "log_norm_mean": log_norm_mean.item(),
        "log_norm_std": log_norm_std.item(),
    }


def _scheduler(opt: torch.optim.Optimizer, cfg: Config, steps_per_epoch: int) -> LambdaLR:
    total_steps = max(1, cfg.schedule_epochs * steps_per_epoch)
    warmup_steps = max(1, cfg.warmup_epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(1e-8, (step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine

    return LambdaLR(opt, lr_lambda)


def _checkpoint_path(cfg: Config) -> Path:
    safe_tag = "".join(c if c.isalnum() or c in "._-" else "_" for c in cfg.run_tag)
    return Path(RESULTS_MOUNT) / "checkpoints" / "Exp51--vn-time-to-quality-mechanism" / f"{safe_tag}.pt"


def _save_checkpoint(
    path: Path,
    cfg: Config,
    epoch: int,
    net: nn.Module,
    online_probe: nn.Module,
    opt: torch.optim.Optimizer,
    probe_opt: torch.optim.Optimizer,
    sched: LambdaLR,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "run_tag": cfg.run_tag,
            "objective": cfg.objective,
            "seed": cfg.seed,
            "lr": cfg.lr,
            "epochs": cfg.epochs,
            "schedule_epochs": cfg.schedule_epochs,
            "warmup_epochs": cfg.warmup_epochs,
            "weight_decay": cfg.weight_decay,
            "loss_substrate": cfg.loss_substrate,
            "projector_depth": cfg.projector_depth,
            "epoch": epoch,
            "net": net.state_dict(),
            "online_probe": online_probe.state_dict(),
            "opt": opt.state_dict(),
            "probe_opt": probe_opt.state_dict(),
            "sched": sched.state_dict(),
        },
        tmp,
    )
    os.replace(tmp, path)
    try:
        results_volume.commit()
    except Exception as exc:
        print(f"[CHECKPOINT-WARN] commit failed: {exc}", flush=True)


def _load_checkpoint(
    path: Path,
    cfg: Config,
    device: str,
    net: nn.Module,
    online_probe: nn.Module,
    opt: torch.optim.Optimizer,
    probe_opt: torch.optim.Optimizer,
    sched: LambdaLR,
) -> int:
    if not path.exists():
        return 0
    ckpt = torch.load(path, map_location=device)
    expected = {
        "run_tag": cfg.run_tag,
        "objective": cfg.objective,
        "seed": cfg.seed,
        "lr": cfg.lr,
        "epochs": cfg.epochs,
        "schedule_epochs": cfg.schedule_epochs,
        "warmup_epochs": cfg.warmup_epochs,
        "weight_decay": cfg.weight_decay,
        "loss_substrate": cfg.loss_substrate,
        "projector_depth": cfg.projector_depth,
    }
    mismatched = {k: (ckpt.get(k), v) for k, v in expected.items() if k in ckpt and ckpt.get(k) != v}
    if mismatched:
        print(f"[CHECKPOINT-WARN] ignoring mismatched checkpoint at {path}: {mismatched}", flush=True)
        return 0
    net.load_state_dict(ckpt["net"])
    online_probe.load_state_dict(ckpt["online_probe"])
    opt.load_state_dict(ckpt["opt"])
    probe_opt.load_state_dict(ckpt["probe_opt"])
    sched.load_state_dict(ckpt["sched"])
    start_epoch = int(ckpt.get("epoch", -1)) + 1
    print(f"[CHECKPOINT] resumed from epoch={start_epoch - 1} path={path}", flush=True)
    return max(0, start_epoch)


def _effective_rank(x: torch.Tensor, eps: float = 1e-8) -> float:
    x = x.float() - x.float().mean(0, keepdim=True)
    cov = x.T @ x / max(1, x.shape[0] - 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(eps)
    p = eig / eig.sum().clamp_min(eps)
    return torch.exp(-(p * p.log()).sum()).item()


def _feature_spectrum_stats(x: torch.Tensor, eps: float = 1e-8) -> dict[str, float]:
    xf = x.float()
    norms = xf.norm(dim=1)
    xn = F.normalize(xf, dim=1, eps=eps)
    xn = xn - xn.mean(0, keepdim=True)
    cov = xn.T @ xn / max(1, xn.shape[0] - 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(eps)
    p = eig / eig.sum().clamp_min(eps)
    p_desc = torch.flip(p, dims=[0])
    norm_eff_rank = torch.exp(-(p * p.log()).sum()).item()
    return {
        "norm_eff_rank": norm_eff_rank,
        "top1_mass": p_desc[0].item(),
        "top5_mass": p_desc[: min(5, p_desc.numel())].sum().item(),
        "feat_norm_mean": norms.mean().item(),
        "feat_norm_std": norms.std(unbiased=False).item(),
    }


def _linear_hsic(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> float:
    x = x.float() - x.float().mean(0, keepdim=True)
    y = y.float() - y.float().mean(0, keepdim=True)
    k = x @ x.T
    l = y @ y.T
    hs = (k * l).mean()
    denom = ((k * k).mean().sqrt() * (l * l).mean().sqrt()).clamp_min(eps)
    return (hs / denom).item()


@torch.no_grad()
def _extract_features(
    net: Encoder,
    loader: DataLoader,
    device: str,
    substrate: str,
    feature_norm: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    net.eval()
    feats, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with autocast("cuda", dtype=torch.bfloat16):
            emb, proj = net.encode(x)
        feat = emb if substrate == "backbone" else proj
        if feature_norm == "unit":
            feat = F.normalize(feat.float(), dim=1, eps=1e-6)
        feats.append(feat.float().cpu())
        labels.append(y.cpu())
    return torch.cat(feats), torch.cat(labels)


def _subset_by_frac(y: torch.Tensor, frac: float, seed: int) -> torch.Tensor:
    if frac >= 1.0:
        return torch.arange(y.numel())
    g = torch.Generator().manual_seed(seed)
    keep = []
    for cls in sorted(set(int(v) for v in y.tolist())):
        idx = (y == cls).nonzero(as_tuple=True)[0]
        n = max(1, int(round(frac * idx.numel())))
        keep.append(idx[torch.randperm(idx.numel(), generator=g)[:n]])
    return torch.cat(keep)


def _fit_probe(
    xtr: torch.Tensor,
    ytr: torch.Tensor,
    xte: torch.Tensor,
    yte: torch.Tensor,
    num_classes: int,
    epochs: int,
    device: str,
    probe: Literal["linear", "mlp"] = "linear",
) -> float:
    xtr, ytr = xtr.to(device), ytr.to(device)
    xte, yte = xte.to(device), yte.to(device)
    if probe == "linear":
        clf = nn.Sequential(nn.LayerNorm(xtr.shape[1]), nn.Linear(xtr.shape[1], num_classes)).to(device)
    elif probe == "mlp":
        clf = nn.Sequential(
            nn.LayerNorm(xtr.shape[1]),
            nn.Linear(xtr.shape[1], 2048),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2048, num_classes),
        ).to(device)
    else:
        raise ValueError(f"unsupported probe={probe!r}")
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    bs = 1024
    for _ in range(epochs):
        clf.train()
        perm = torch.randperm(xtr.shape[0], device=device)
        for i in range(0, xtr.shape[0], bs):
            idx = perm[i : i + bs]
            loss = F.cross_entropy(clf(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        clf.eval()
        pred = clf(xte).argmax(1)
    return (pred == yte).float().mean().item()


def _stratified_indices(y: torch.Tensor, tune_fraction: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    fit, tune = [], []
    for label in sorted(set(int(value) for value in y.tolist())):
        indices = torch.where(y == label)[0]
        indices = indices[torch.randperm(indices.numel(), generator=generator)]
        n_tune = max(1, round(tune_fraction * indices.numel()))
        tune.append(indices[:n_tune])
        fit.append(indices[n_tune:])
    return torch.cat(fit), torch.cat(tune)


def _ridge_fit(x: torch.Tensor, y: torch.Tensor, num_classes: int, regularization: float):
    x = x.double()
    x_mean = x.mean(0, keepdim=True)
    centered_x = x - x_mean
    targets = F.one_hot(y.long(), num_classes).double()
    target_mean = targets.mean(0, keepdim=True)
    centered_y = targets - target_mean
    gram = centered_x.T @ centered_x
    gram.diagonal().add_(regularization)
    weights = torch.linalg.solve(gram, centered_x.T @ centered_y)
    return weights, target_mean - x_mean @ weights


def _ridge_score(model, x: torch.Tensor, y: torch.Tensor) -> float:
    weights, bias = model
    pred = (x.double() @ weights + bias).argmax(1)
    return (pred == y.long()).float().mean().item()


def _frozen_ridge(
    xtr: torch.Tensor, ytr: torch.Tensor, xte: torch.Tensor, yte: torch.Tensor,
    num_classes: int, seed: int,
) -> tuple[float, float, bool]:
    fit, tune = _stratified_indices(ytr, 0.2, seed)
    candidates = []
    for normalized in (False, True):
        fit_x = F.normalize(xtr[fit], dim=1) if normalized else xtr[fit]
        tune_x = F.normalize(xtr[tune], dim=1) if normalized else xtr[tune]
        for regularization in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
            model = _ridge_fit(fit_x, ytr[fit], num_classes, regularization)
            candidates.append((_ridge_score(model, tune_x, ytr[tune]), regularization, normalized))
    tune_score, regularization, normalized = max(candidates, key=lambda row: (row[0], row[2], -row[1]))
    all_x = F.normalize(xtr, dim=1) if normalized else xtr
    test_x = F.normalize(xte, dim=1) if normalized else xte
    return _ridge_score(_ridge_fit(all_x, ytr, num_classes, regularization), test_x, yte), regularization, normalized


@torch.no_grad()
def _knn(xtr: torch.Tensor, ytr: torch.Tensor, xte: torch.Tensor, yte: torch.Tensor, num_classes: int, k: int) -> float:
    xtr = F.normalize(xtr.float(), dim=1)
    xte = F.normalize(xte.float(), dim=1)
    ytr = ytr.long()
    correct = 0
    k = min(k, xtr.shape[0])
    for i in range(0, xte.shape[0], 1024):
        sim = xte[i : i + 1024] @ xtr.T
        vals, idx = sim.topk(k, dim=1)
        weights = (vals / 0.07).exp()
        labs = ytr[idx]
        votes = torch.zeros(idx.shape[0], num_classes)
        votes.scatter_add_(1, labs, weights)
        pred = votes.argmax(1)
        correct += (pred == yte[i : i + 1024].long()).sum().item()
    return correct / xte.shape[0]


def _cap(x: torch.Tensor, y: torch.Tensor, cap: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if cap <= 0 or cap >= x.shape[0]:
        return x, y
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(x.shape[0], generator=g)[:cap]
    return x[idx], y[idx]


def _shots_per_class(x: torch.Tensor, y: torch.Tensor, shots: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    selected = []
    for label in sorted(set(int(value) for value in y.tolist())):
        indices = torch.where(y == label)[0]
        selected.append(indices[torch.randperm(indices.numel(), generator=generator)[:shots]])
    indices = torch.cat(selected)
    return x[indices], y[indices]


def _make_clean_loaders(
    data_root: str, img_size: int, batch_size: int, cifar100: bool = False,
    train_per_class: int = 0, seed: int = 0,
):
    cls = datasets.CIFAR100 if cifar100 else datasets.CIFAR10
    train = cls(root=data_root, train=True, download=True, transform=None)
    test = cls(root=data_root, train=False, download=True, transform=None)
    if train_per_class > 0:
        labels = torch.tensor(train.targets)
        generator = torch.Generator().manual_seed(seed)
        selected = []
        for label in range(100 if cifar100 else 10):
            indices = torch.where(labels == label)[0]
            order = torch.randperm(indices.numel(), generator=generator)
            selected.extend(indices[order[:train_per_class]].tolist())
        train = Subset(train, selected)
    return (
        DataLoader(CleanCIFAR(train, img_size), batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True),
        DataLoader(CleanCIFAR(test, img_size), batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True),
        100 if cifar100 else 10,
    )


def _eval(
    net: Encoder, cfg: Config, data_root: str, device: str, *, final: bool,
    epoch: int, include_c100: bool = False,
) -> dict[str, float]:
    probe_epochs = cfg.probe_epochs if final else cfg.checkpoint_probe_epochs
    cap = 0 if final else cfg.eval_train_cap
    train_per_class = 0 if final or cap <= 0 else max(1, cap // 10)
    tr, te, ncls = _make_clean_loaders(
        data_root, cfg.img_size, 256, cifar100=False,
        train_per_class=train_per_class, seed=cfg.seed + 51000,
    )
    xtr, ytr = _extract_features(net, tr, device, cfg.eval_substrate, cfg.eval_feature_norm)
    xte, yte = _extract_features(net, te, device, cfg.eval_substrate, cfg.eval_feature_norm)
    # The exact same subset is reused at every milestone; epoch must not affect it.
    xtr_cap, ytr_cap = xtr, ytr
    ridge, ridge_lambda, ridge_normalized = _frozen_ridge(
        xtr_cap, ytr_cap, xte, yte, ncls, cfg.seed + 51001
    )
    accs = {0.01: float("nan"), 0.1: float("nan"), 1.0: float("nan")}
    p100_mlp = float("nan")
    if final:
        for frac in (0.01, 0.1, 1.0):
            idx = _subset_by_frac(ytr_cap, frac, cfg.seed + int(frac * 1000))
            accs[frac] = _fit_probe(xtr_cap[idx], ytr_cap[idx], xte, yte, ncls, probe_epochs, device)
        p100_mlp = _fit_probe(xtr_cap, ytr_cap, xte, yte, ncls, probe_epochs, device, probe="mlp")
    knn20 = _knn(xtr_cap, ytr_cap, xte, yte, ncls, cfg.knn_k)

    c100_knn = c100_probe = c100_mlp_probe = float("nan")
    if include_c100 or final:
        c_tr, c_te, c_cls = _make_clean_loaders(
            data_root, cfg.img_size, 256, cifar100=True,
            train_per_class=100, seed=cfg.seed + 51100,
        )
        cxtr, cytr = _extract_features(net, c_tr, device, cfg.eval_substrate, cfg.eval_feature_norm)
        cxte, cyte = _extract_features(net, c_te, device, cfg.eval_substrate, cfg.eval_feature_norm)
        cxtr_cap, cytr_cap = cxtr, cytr
        c100_knn = _knn(cxtr_cap, cytr_cap, cxte, cyte, c_cls, cfg.knn_k)
        c100_probe, _, _ = _frozen_ridge(
            cxtr_cap, cytr_cap, cxte, cyte, c_cls, cfg.seed + 51101
        )
        if final:
            c100_mlp_probe = _fit_probe(
                cxtr_cap, cytr_cap, cxte, cyte, c_cls, probe_epochs, device, probe="mlp"
            )

    y_onehot = F.one_hot(yte.long(), ncls).float()
    out = {
        "p1": accs[0.01],
        "p10": accs[0.1],
        "p100": accs[1.0],
        "p100_mlp": p100_mlp,
        "ridge": ridge,
        "ridge_lambda": ridge_lambda,
        "ridge_normalized": float(ridge_normalized),
        "knn20": knn20,
        "c100_knn": c100_knn,
        "c100_probe": c100_probe,
        "c100_mlp_probe": c100_mlp_probe,
        "eff_rank": _effective_rank(xte),
        "std": xte.float().std(0).mean().item(),
        "hsic": _linear_hsic(xte[:5000], y_onehot[:5000]),
        "probe_epochs": float(probe_epochs),
        "train_cap": float(cap),
    }
    out.update(_feature_spectrum_stats(xte))
    return out


def _gradient_mechanism(
    net: Encoder, loss: torch.Tensor, parts: dict[str, object],
    loss_input: torch.Tensor, cfg: Config, sigreg: nn.Module | None,
) -> tuple[dict[str, float], list[torch.Tensor]]:
    """Measure component geometry and local curvature on one predeclared batch."""
    params = [parameter for parameter in net.parameters() if parameter.requires_grad]
    invariance = parts["_invariance_tensor"]
    regularizer = parts["_regularizer_tensor"]
    inv_grads = torch.autograd.grad(invariance, params, retain_graph=True, allow_unused=True)
    reg_grads = torch.autograd.grad(regularizer, params, retain_graph=True, allow_unused=True)
    inv_sq = reg_sq = dot = loss.new_tensor(0.0)
    for inv_grad, reg_grad in zip(inv_grads, reg_grads):
        if inv_grad is not None:
            inv_sq = inv_sq + inv_grad.float().square().sum()
        if reg_grad is not None:
            reg_sq = reg_sq + reg_grad.float().square().sum()
        if inv_grad is not None and reg_grad is not None:
            dot = dot + (inv_grad.float() * reg_grad.float()).sum()

    representation_grad = torch.autograd.grad(loss, loss_input, retain_graph=True)[0].detach().float()
    direction = representation_grad / representation_grad.norm().clamp_min(1e-12)
    center = loss_input.detach().float()
    step = 1e-2 * center.norm().clamp_min(1e-6)

    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state()

    def objective_value(value: torch.Tensor) -> torch.Tensor:
        torch.random.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng)
        if cfg.objective == "sigreg":
            assert sigreg is not None
            return _loss_sigreg(value, sigreg, cfg)[0].detach()
        if cfg.objective == "nakedvn_avgfree":
            return _loss_nakedvn_avgfree(value, cfg)[0].detach()
        if cfg.objective == "nakedvn_lowpass":
            return _loss_nakedvn_lowpass(value, cfg)[0].detach()
        return _loss_nakedvn(value, cfg)[0].detach()

    with torch.no_grad():
        center_value = objective_value(center)
        plus_value = objective_value(center + step * direction)
        minus_value = objective_value(center - step * direction)
    torch.random.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state(cuda_rng)
    curvature = (plus_value - 2.0 * center_value + minus_value) / step.square()
    snapshots = [parameter.detach().clone() for parameter in params]
    return {
        "grad_invariance": inv_sq.sqrt().item(),
        "grad_regularizer": reg_sq.sqrt().item(),
        "grad_cosine": (dot / (inv_sq * reg_sq).sqrt().clamp_min(1e-12)).item(),
        "directional_curvature": curvature.item(),
    }, snapshots


def _update_mechanism(
    net: Encoder, opt: torch.optim.Optimizer, before: list[torch.Tensor]
) -> dict[str, float]:
    params = [parameter for parameter in net.parameters() if parameter.requires_grad]
    weight_sq = update_sq = adam_sq = 0.0
    for parameter, old in zip(params, before):
        weight_sq += old.float().square().sum().item()
        update_sq += (parameter.detach().float() - old.float()).square().sum().item()
        state = opt.state.get(parameter, {})
        if "exp_avg" in state and "exp_avg_sq" in state:
            effective = state["exp_avg"].float() / state["exp_avg_sq"].float().sqrt().add(1e-8)
            adam_sq += effective.square().sum().item()
    return {
        "update_weight_ratio": math.sqrt(update_sq / max(weight_sq, 1e-24)),
        "adam_effective_update_norm": math.sqrt(adam_sq),
    }


@app.function(
    gpu="A100", cpu=16, memory=65536, image=image,
    volumes={RESULTS_MOUNT: results_volume}, timeout=3600 * 24,
)
def train_remote(cfg_dict: dict) -> dict[str, float | str]:
    cfg = Config(**cfg_dict)
    _set_seed(cfg.seed)
    device = "cuda"
    data_root = os.path.join(RESULTS_MOUNT, "data")
    Path(data_root).mkdir(parents=True, exist_ok=True)

    train_base = datasets.CIFAR10(root=data_root, train=True, download=True, transform=None)
    train_ds = MultiCropCIFAR(train_base, cfg)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
    )

    net = Encoder(cfg.embedding_dim, cfg.projector_dim, cfg.hidden_dim, cfg.projector_depth).to(device)
    if cfg.channels_last:
        net = net.to(memory_format=torch.channels_last)
    sigreg = _build_sigreg(cfg.bstat_num_slices).to(device) if cfg.objective == "sigreg" else None
    gpu_augmentation = _build_gpu_augmentation().to(device)
    online_probe = nn.Linear(cfg.embedding_dim, 10).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    probe_opt = torch.optim.AdamW(online_probe.parameters(), lr=1e-3, weight_decay=1e-6)
    sched = _scheduler(opt, cfg, len(train_loader))
    ckpt_path = _checkpoint_path(cfg)
    start_epoch = _load_checkpoint(ckpt_path, cfg, device, net, online_probe, opt, probe_opt, sched)

    print(f"[CONFIG] {asdict(cfg)}", flush=True)
    run_wall_start = time.perf_counter()
    cumulative_gpu_seconds = 0.0
    cumulative_train_seconds = 0.0
    last_eval: dict[str, float] = {}
    for epoch in range(start_epoch, cfg.epochs):
        epoch_wall_start = time.perf_counter()
        data_wait_seconds = 0.0
        gpu_events = []
        net.train()
        online_probe.train()
        sums: dict[str, float] = {
            "loss": 0.0,
            "online": 0.0,
            "inv": 0.0,
            "reg": 0.0,
            "align": 0.0,
            "entropy": 0.0,
            "raw_disagree": 0.0,
            "raw_resid": 0.0,
            "eff_content": 0.0,
            "norm_var": 0.0,
            "log_norm_mean": 0.0,
            "log_norm_std": 0.0,
        }
        total = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", dynamic_ncols=True)
        iterator_ready = time.perf_counter()
        for batch_index, (views, labels) in enumerate(pbar):
            data_wait_seconds += time.perf_counter() - iterator_ready
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            labels = labels.to(device, non_blocking=True)
            augmented = []
            for crops in views:
                batch, n_views, channels, height, width = crops.shape
                flat = crops.to(device, non_blocking=True).reshape(
                    batch * n_views, channels, height, width
                ).float().div_(255.0)
                flat = gpu_augmentation(flat)
                augmented.append(flat.reshape(batch, n_views, channels, height, width))
            views = tuple(augmented)
            with autocast("cuda", dtype=torch.bfloat16):
                emb, z = net.forward_multicrop(views)
                loss_input = emb if cfg.loss_substrate == "backbone" else z
                if cfg.objective == "sigreg":
                    assert sigreg is not None
                    ssl_loss, parts = _loss_sigreg(loss_input, sigreg, cfg)
                elif cfg.objective == "nakedvn_avgfree":
                    ssl_loss, parts = _loss_nakedvn_avgfree(loss_input, cfg)
                elif cfg.objective == "nakedvn_lowpass":
                    ssl_loss, parts = _loss_nakedvn_lowpass(loss_input, cfg)
                else:
                    ssl_loss, parts = _loss_nakedvn(loss_input, cfg)
                logits = online_probe(emb[: cfg.n_global].mean(0).detach())
                probe_loss = F.cross_entropy(logits, labels)

            mechanism_epoch = None
            if batch_index == 0 and epoch in (0, 1, 5):
                mechanism_epoch = epoch
            if epoch == cfg.epochs - 1 and batch_index == len(train_loader) - 1:
                mechanism_epoch = cfg.epochs
            mechanism = snapshots = None
            if not cfg.microbench and mechanism_epoch is not None and mechanism_epoch in (0, 1, 5, 20):
                mechanism, snapshots = _gradient_mechanism(
                    net, ssl_loss, parts, loss_input, cfg, sigreg
                )
            opt.zero_grad(set_to_none=True)
            ssl_loss.backward()
            opt.step()
            sched.step()
            if mechanism is not None and snapshots is not None:
                mechanism.update(_update_mechanism(net, opt, snapshots))
                print(
                    "[MECHANISM] " + json.dumps(
                        {"run": cfg.run_tag, "epoch": mechanism_epoch, **mechanism}, sort_keys=True
                    ), flush=True,
                )

            probe_opt.zero_grad(set_to_none=True)
            probe_loss.backward()
            probe_opt.step()
            end_event.record()
            gpu_events.append((start_event, end_event))

            bs = labels.numel()
            total += bs
            sums["loss"] += ssl_loss.item() * bs
            sums["online"] += (logits.argmax(1) == labels).float().sum().item()
            for key in (
                "inv", "reg", "align", "entropy", "raw_disagree", "raw_resid",
                "eff_content", "norm_var", "log_norm_mean", "log_norm_std",
            ):
                value = parts.get(key, float("nan"))
                if not math.isnan(value):
                    sums[key] += value * bs
            pbar.set_postfix(loss=ssl_loss.item(), online=sums["online"] / total, lr=sched.get_last_lr()[0])
            iterator_ready = time.perf_counter()

        torch.cuda.synchronize()
        gpu_seconds = sum(start.elapsed_time(end) for start, end in gpu_events) / 1000.0
        epoch_seconds = time.perf_counter() - epoch_wall_start
        cumulative_gpu_seconds += gpu_seconds
        cumulative_train_seconds += epoch_seconds

        denom = max(1, total)
        msg = (
            f"[epoch {epoch}] loss={sums['loss']/denom:.6f} "
            f"online_acc={sums['online']/denom:.4f} lr={sched.get_last_lr()[0]:.8g}"
        )
        for key in (
            "inv", "reg", "align", "entropy", "raw_disagree", "raw_resid",
            "eff_content", "norm_var", "log_norm_mean", "log_norm_std",
        ):
            value = sums[key] / denom if sums[key] != 0.0 else float("nan")
            if not math.isnan(value):
                msg += f" {key}={value:.6f}"
        print(msg, flush=True)
        print(
            "[TIMING] " + json.dumps(
                {
                    "run": cfg.run_tag, "epoch": epoch + 1,
                    "steps": len(train_loader), "images": (epoch + 1) * len(train_loader) * cfg.batch_size,
                    "gpu_seconds": gpu_seconds, "train_seconds": epoch_seconds,
                    "data_wait_seconds": data_wait_seconds,
                    "gpu_busy_fraction": gpu_seconds / max(epoch_seconds, 1e-12),
                    "cumulative_gpu_seconds": cumulative_gpu_seconds,
                    "cumulative_train_seconds": cumulative_train_seconds,
                    "end_to_end_seconds": time.perf_counter() - run_wall_start,
                }, sort_keys=True
            ), flush=True,
        )
        _save_checkpoint(ckpt_path, cfg, epoch, net, online_probe, opt, probe_opt, sched)

        completed_epoch = epoch + 1
        if not cfg.microbench and completed_epoch in cfg.eval_epochs:
            vals = _eval(
                net, cfg, data_root, device, final=False, epoch=completed_epoch,
                include_c100=completed_epoch in cfg.c100_eval_epochs,
            )
            last_eval = vals
            print(
                "[FROZEN-EVAL] "
                f"run={cfg.run_tag} epoch={completed_epoch} train_cap={int(vals['train_cap'])} probe_epochs={int(vals['probe_epochs'])} "
                f"ridge={vals['ridge']:.4f} ridge_lambda={vals['ridge_lambda']:g} "
                f"ridge_normalized={int(vals['ridge_normalized'])} "
                f"p1={vals['p1']:.4f} p10={vals['p10']:.4f} p100={vals['p100']:.4f} "
                f"p100_mlp={vals['p100_mlp']:.4f} "
                f"knn20={vals['knn20']:.4f} c100_knn={vals['c100_knn']:.4f} "
                f"c100_probe={vals['c100_probe']:.4f} c100_mlp_probe={vals['c100_mlp_probe']:.4f} "
                f"eff_rank={vals['eff_rank']:.1f} "
                f"std={vals['std']:.4f} hsic={vals['hsic']:.4f} "
                f"norm_eff_rank={vals['norm_eff_rank']:.1f} top1_mass={vals['top1_mass']:.6f} "
                f"top5_mass={vals['top5_mass']:.6f} feat_norm_mean={vals['feat_norm_mean']:.4f} "
                f"feat_norm_std={vals['feat_norm_std']:.4f}",
                flush=True,
            )

    if cfg.microbench:
        print(
            "[BENCHMARK_FINAL] " + json.dumps({
                "run": cfg.run_tag, "objective": cfg.objective,
                "gpu_seconds": cumulative_gpu_seconds,
                "train_seconds": cumulative_train_seconds,
                "gpu_busy_fraction": cumulative_gpu_seconds / max(cumulative_train_seconds, 1e-12),
            }, sort_keys=True), flush=True,
        )
        return {
            "run": cfg.run_tag, "objective": cfg.objective, "lr": cfg.lr,
            "warmup_epochs": cfg.warmup_epochs, "ridge": float("nan"),
            "knn20": float("nan"), "eff_rank": float("nan"),
            "gpu_seconds": cumulative_gpu_seconds, "train_seconds": cumulative_train_seconds,
        }

    vals = last_eval or _eval(
        net, cfg, data_root, device, final=cfg.full_final_eval, epoch=cfg.epochs,
        include_c100=cfg.epochs in cfg.c100_eval_epochs,
    )
    if cfg.full_final_eval:
        vals = _eval(net, cfg, data_root, device, final=True, epoch=cfg.epochs, include_c100=True)
    print(
        "[FINAL] "
        f"run={cfg.run_tag} objective={cfg.objective} seed={cfg.seed} lr={cfg.lr:g} "
        f"loss_substrate={cfg.loss_substrate} eval_substrate={cfg.eval_substrate} "
        f"projector_depth={cfg.projector_depth} "
        f"epochs={cfg.epochs} bstat_lambda={cfg.bstat_lambda:g} align_weight={cfg.align_weight:g} "
        f"entropy_weight={cfg.entropy_weight:g} norm_var_weight={cfg.norm_var_weight:g} "
        f"eval_feature_norm={cfg.eval_feature_norm} lowpass_kernel={cfg.lowpass_kernel} "
        f"lowpass_steps={cfg.lowpass_steps} lowpass_mix={cfg.lowpass_mix:g} "
        f"ridge={vals['ridge']:.4f} ridge_lambda={vals['ridge_lambda']:g} "
        f"ridge_normalized={int(vals['ridge_normalized'])} "
        f"p1={vals['p1']:.4f} p10={vals['p10']:.4f} p100={vals['p100']:.4f} "
        f"p100_mlp={vals['p100_mlp']:.4f} "
        f"knn20={vals['knn20']:.4f} c100_knn={vals['c100_knn']:.4f} "
        f"c100_probe={vals['c100_probe']:.4f} c100_mlp_probe={vals['c100_mlp_probe']:.4f} "
        f"eff_rank={vals['eff_rank']:.1f} "
        f"std={vals['std']:.4f} hsic={vals['hsic']:.4f} "
        f"norm_eff_rank={vals['norm_eff_rank']:.1f} top1_mass={vals['top1_mass']:.6f} "
        f"top5_mass={vals['top5_mass']:.6f} feat_norm_mean={vals['feat_norm_mean']:.4f} "
        f"feat_norm_std={vals['feat_norm_std']:.4f}",
        flush=True,
    )
    return {
        "run": cfg.run_tag, "objective": cfg.objective, "lr": cfg.lr,
        "warmup_epochs": cfg.warmup_epochs, "ridge": vals["ridge"],
        "knn20": vals["knn20"], "eff_rank": vals["eff_rank"],
        "gpu_seconds": cumulative_gpu_seconds, "train_seconds": cumulative_train_seconds,
        **vals,
    }


@app.local_entrypoint()
def main(
    phase: Literal["microbench", "screen", "warmup", "promote", "evaluate", "single"] = "microbench",
    run_tag: str = "single",
    objective: Literal["sigreg", "nakedvn_avgfree"] = "nakedvn_avgfree",
    seed: int = 0,
    epochs: int = 20,
    batch_size: int = 512,
    lr: float = 1e-2,
    bstat_lambda: float = 0.05,
    entropy_weight: float = 1.0,
    weight_decay: float = 5e-4,
    warmup_epochs: int = 4,
    num_workers: int = 12,
    selected_vn_lr: float = 1e-2,
    selected_sigreg_lr: float = 3e-3,
    runnerup_vn_lr: float = 3e-3,
    runnerup_sigreg_lr: float = 1e-3,
    selected_sigreg_lambda: float = 0.05,
    runnerup_sigreg_lambda: float = 0.05,
    selected_vn_warmup: int = 4,
    selected_sigreg_warmup: int = 4,
) -> None:
    def config(
        tag: str, obj: str, run_seed: int, run_epochs: int, run_lr: float,
        run_warmup: int, lam: float = 0.05, microbench: bool = False,
    ) -> Config:
        milestones = tuple(value for value in (1, 5, 10, 15, 20, 30, 40, 60, 80, 100, 120) if value <= run_epochs)
        return Config(
            run_tag=tag, objective=obj, seed=run_seed, epochs=run_epochs,
            batch_size=batch_size, lr=run_lr, warmup_epochs=run_warmup,
            weight_decay=weight_decay, bstat_lambda=lam,
            entropy_weight=entropy_weight, num_workers=num_workers,
            eval_epochs=milestones, c100_eval_epochs=tuple(
                value for value in (20, 60, 120) if value <= run_epochs
            ), microbench=microbench, full_final_eval=run_epochs >= 120,
        )

    if phase == "microbench":
        configs = [
            config("microbench_vn_s0", "nakedvn_avgfree", 0, 2, 1e-2, 1, microbench=True),
            config("microbench_sigreg_s0", "sigreg", 0, 2, 3e-3, 1, 0.05, microbench=True),
        ]
    elif phase == "screen":
        configs = [
            config(f"screen_vn_lr{run_lr:g}_w4_s0", "nakedvn_avgfree", 0, 20, run_lr, 4)
            for run_lr in (1e-3, 3e-3, 1e-2, 3e-2)
        ]
        configs += [
            config(f"screen_sigreg_lr{run_lr:g}_lam{lam:g}_w4_s0", "sigreg", 0, 20, run_lr, 4, lam)
            for run_lr in (3e-4, 1e-3, 3e-3, 1e-2)
            for lam in (0.02, 0.05)
        ]
    elif phase == "warmup":
        configs = [
            config(f"warmup_vn_lr{run_lr:g}_w{run_warmup}_s0", "nakedvn_avgfree", 0, 20, run_lr, run_warmup)
            for run_lr in (selected_vn_lr, runnerup_vn_lr)
            for run_warmup in (1, 10)
        ]
        configs += [
            config(
                f"warmup_sigreg_lr{run_lr:g}_lam{lam:g}_w{run_warmup}_s0",
                "sigreg", 0, 20, run_lr, run_warmup, lam,
            )
            for run_lr, lam in (
                (selected_sigreg_lr, selected_sigreg_lambda),
                (runnerup_sigreg_lr, runnerup_sigreg_lambda),
            )
            for run_warmup in (1, 10)
        ]
    elif phase in ("promote", "evaluate"):
        run_epochs = 120
        seeds = (0, 1, 2) if phase == "promote" else (seed,)
        configs = []
        for run_seed in seeds:
            configs.extend([
                config(
                    f"promote_vn_lr{selected_vn_lr:g}_w{selected_vn_warmup}_s{run_seed}",
                    "nakedvn_avgfree", run_seed, run_epochs, selected_vn_lr, selected_vn_warmup,
                ),
                config(
                    f"promote_sigreg_lr{selected_sigreg_lr:g}_lam{selected_sigreg_lambda:g}_w{selected_sigreg_warmup}_s{run_seed}",
                    "sigreg", run_seed, run_epochs, selected_sigreg_lr,
                    selected_sigreg_warmup, selected_sigreg_lambda,
                ),
            ])
    else:
        configs = [config(run_tag, objective, seed, epochs, lr, warmup_epochs, bstat_lambda)]

    print("[GRID] " + json.dumps([asdict(cfg) for cfg in configs], sort_keys=True), flush=True)
    for result in train_remote.map([asdict(cfg) for cfg in configs], order_outputs=False):
        print("[ARM_FINAL] " + json.dumps(result, sort_keys=True), flush=True)
    print(f"[GRID_FINAL] phase={phase} arms={len(configs)}", flush=True)
