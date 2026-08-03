"""Objective and evaluation primitives shared by this standalone iteration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class Projector(nn.Module):
    """Discarded two-layer MLP used by every arm."""

    def __init__(self, input_dim: int, hidden_dim: int = 2048, output_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.to(dtype=self.net[0].weight.dtype)
        return self.net(x.reshape(-1, shape[-1])).reshape(*shape[:-1], -1)


@dataclass(frozen=True)
class ObjectiveConfig:
    name: str
    entropy_weight: float = 1.0
    sigreg_lambda: float = 0.02
    sigreg_slices: int = 1000
    eps: float = 1e-6


def build_sigreg(num_slices: int = 1000) -> nn.Module:
    from lejepa.multivariate import SlicingUnivariateTest
    from lejepa.univariate import EppsPulley

    return SlicingUnivariateTest(
        univariate_test=EppsPulley(t_max=3, n_points=17),
        num_slices=num_slices,
        reduction="mean",
    )


def normalized_vn_entropy(
    x: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalized entropy of XX^T / trace, evaluated in float32."""
    xf = x.float()
    # Use the smaller covariance when the batch/view axis exceeds feature width.
    gram = xf @ xf.T if xf.shape[0] <= xf.shape[1] else xf.T @ xf
    gram = gram / gram.trace().clamp_min(eps)
    eig = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    eig = eig / eig.sum().clamp_min(eps)
    nz = eig.clamp_min(eps)
    entropy_raw = -(eig * nz.log()).sum()
    denom = math.log(max(2, min(xf.shape)))
    return entropy_raw / denom, eig


def pairwise_alignment(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mean same-example cosine disagreement over all unordered view pairs."""
    if z.ndim != 3 or z.shape[0] < 2:
        raise ValueError(
            f"expected (views,batch,dim) with >=2 views, got {tuple(z.shape)}"
        )
    u = F.normalize(z.float(), dim=-1, eps=eps)
    losses = [
        1.0 - (u[i] * u[j]).sum(-1) for i in range(len(u)) for j in range(i + 1, len(u))
    ]
    return torch.stack(losses).mean()


def objective_loss(
    z: torch.Tensor,
    config: ObjectiveConfig,
    sigreg: nn.Module | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute one of the three predeclared projector objectives."""
    if config.name not in {"vn", "sigreg", "alignonly"}:
        raise ValueError(f"unknown objective {config.name!r}")

    align = pairwise_alignment(z, config.eps)
    entropy = z.new_tensor(float("nan"), dtype=torch.float32)
    reg = z.new_tensor(float("nan"), dtype=torch.float32)
    if config.name == "vn":
        u = F.normalize(z.float(), dim=-1, eps=config.eps).reshape(-1, z.shape[-1])
        entropy, _ = normalized_vn_entropy(u, config.eps)
        loss = align - config.entropy_weight * entropy
    elif config.name == "alignonly":
        loss = align
    else:
        if sigreg is None:
            raise ValueError("sigreg module is required for objective='sigreg'")
        inv = (z.float() - z.float().mean(0, keepdim=True)).square().mean()
        reg = sigreg(z.float())
        loss = (1.0 - config.sigreg_lambda) * inv + config.sigreg_lambda * reg

    flat = F.normalize(
        z.detach().float().reshape(-1, z.shape[-1]), dim=-1, eps=config.eps
    )
    _, diag_eig = normalized_vn_entropy(flat, config.eps)
    diag_nz = diag_eig.clamp_min(config.eps)
    eff_rank = torch.exp(-(diag_eig * diag_nz.log()).sum())
    per_dim_std = flat.std(0, unbiased=False).mean()
    return loss, {
        "loss": float(loss.detach()),
        "align": float(align.detach()),
        "entropy": float(entropy.detach()),
        "sigreg": float(reg.detach()),
        "eff_rank": float(eff_rank.detach()),
        "norm_eff_rank": float(eff_rank.detach() / max(1, min(flat.shape))),
        "mean_std": float(per_dim_std.detach()),
    }


@torch.no_grad()
def representation_diagnostics(x: torch.Tensor, eps: float = 1e-6) -> dict[str, float]:
    flat = x.float().reshape(-1, x.shape[-1])
    unit = F.normalize(flat, dim=-1, eps=eps)
    entropy, eig = normalized_vn_entropy(unit, eps)
    nz = eig.clamp_min(eps)
    eff_rank = torch.exp(-(eig * nz.log()).sum())
    return {
        "entropy": float(entropy),
        "eff_rank": float(eff_rank),
        "norm_eff_rank": float(eff_rank / max(1, min(unit.shape))),
        "mean_std": float(unit.std(0, unbiased=False).mean()),
        "norm_mean": float(flat.norm(dim=-1).mean()),
        "norm_std": float(flat.norm(dim=-1).std(unbiased=False)),
    }


def collapsed(metrics: dict[str, float]) -> bool:
    return (
        not math.isfinite(metrics.get("eff_rank", float("nan")))
        or metrics.get("eff_rank", 0.0) < 2.0
        or metrics.get("mean_std", 0.0) < 0.005
    )
