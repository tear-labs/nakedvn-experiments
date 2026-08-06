"""Distributed-correct NakedVN loss via an all-reduced D×D projector covariance.

The training-grid VN loss (experiment.py `LeJEPANakedVN._compute_loss`)
eigendecomposes the N×N Gram of the local batch and is therefore not
DDP-correct: at world size W the SIGReg arm sees the W·B effective batch
through its `all_reduce` while VN would see only B. This module computes the
identical spectrum from the D×D covariance (D = 512 projector dim) and sums
that covariance across ranks with a *differentiable* all-reduce — the same
`torch.distributed.nn.all_reduce` primitive upstream SIGReg uses. The nonzero
spectrum of the summed covariance equals the gathered Gram's, so DDP at
per-rank batch B reproduces the single-GPU loss at batch W·B exactly (the
zero-eigenvalue padding below replicates even the Gram path's clamp behavior).

Only torch is required; the upstream model wiring is behind a lazy factory so
the CPU unit tests run without stable-pretraining installed.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _working_dtype(tensor: torch.Tensor) -> torch.dtype:
    """fp32 for reduced-precision inputs, fp64 preserved for the fp64 checks."""
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _multiview_alignment(u: torch.Tensor) -> torch.Tensor:
    """Mean pairwise cosine misalignment across views; per-sample, no comms.

    Under DDP with equal per-rank batches, gradient averaging over ranks
    reproduces the world-batch mean of this term, so it needs no all-reduce.
    """
    n_views = u.shape[0]
    if n_views < 2:
        raise ValueError("NakedVN requires at least two views")
    pairwise = [
        1.0 - (u[i] * u[j]).sum(dim=-1)
        for i in range(n_views)
        for j in range(i + 1, n_views)
    ]
    return torch.stack(pairwise).mean()


def vn_entropy_from_covariance(cov: torch.Tensor, total_rows: int) -> torch.Tensor:
    """Von Neumann entropy matching the Gram-path computation exactly.

    The Gram path eigendecomposes the total_rows×total_rows Gram, clamps at
    1e-6, renormalizes, and divides by log(min(total_rows, D)). The covariance
    spectrum equals the Gram spectrum up to zero padding/truncation, which is
    replicated here so both paths agree to float tolerance for any total_rows.
    """
    dim = cov.shape[0]
    cov = cov / cov.trace().clamp_min(1e-6)
    eig = torch.linalg.eigvalsh(cov)
    if total_rows > dim:
        eig = torch.cat([eig.new_zeros(total_rows - dim), eig])
    elif total_rows < dim:
        eig = eig[dim - total_rows:]
    eig = eig.clamp_min(1e-6)
    eig = eig / eig.sum().clamp_min(1e-6)
    entropy = -(eig * eig.log()).sum()
    return entropy / math.log(max(2, min(total_rows, dim)))


def gram_vn_loss(all_projected: torch.Tensor, lamb: float):
    """Reference single-process Gram-path loss, identical math to
    experiment.py `LeJEPANakedVN._compute_loss` (kept in sync by a source
    contract test in test_logging.py)."""
    with torch.autocast(device_type=all_projected.device.type, enabled=False):
        u = F.normalize(all_projected.to(_working_dtype(all_projected)), dim=-1, eps=1e-6)
        align = _multiview_alignment(u)
        flat = u.reshape(-1, u.shape[-1])
        gram = flat @ flat.T
        gram = gram / gram.trace().clamp_min(1e-6)
        eig = torch.linalg.eigvalsh(gram).clamp_min(1e-6)
        eig = eig / eig.sum().clamp_min(1e-6)
        entropy = -(eig * eig.log()).sum()
        entropy = entropy / math.log(max(2, min(flat.shape)))
        loss = align - lamb * entropy
    return loss, align, entropy


def covariance_vn_loss(all_projected: torch.Tensor, lamb: float, distributed: bool = False):
    """NakedVN loss from the D×D covariance; DDP-correct when distributed."""
    with torch.autocast(device_type=all_projected.device.type, enabled=False):
        u = F.normalize(all_projected.to(_working_dtype(all_projected)), dim=-1, eps=1e-6)
        align = _multiview_alignment(u)
        flat = u.reshape(-1, u.shape[-1])
        cov = flat.T @ flat
        total_rows = flat.shape[0]
        if distributed:
            from torch.distributed.nn import all_reduce

            cov = all_reduce(cov)
            total_rows *= torch.distributed.get_world_size()
        entropy = vn_entropy_from_covariance(cov, total_rows)
        loss = align - lamb * entropy
    return loss, align, entropy


def make_naked_vn_ddp_class():
    """Return an upstream LeJEPA subclass using the DDP-correct VN loss."""
    from stable_pretraining.methods.lejepa import LeJEPA

    class LeJEPANakedVNDDP(LeJEPA):
        @staticmethod
        def _compute_loss(all_projected, n_global, sigreg, lamb):
            del n_global, sigreg
            distributed = (
                torch.distributed.is_available() and torch.distributed.is_initialized()
            )
            return covariance_vn_loss(all_projected, lamb, distributed=distributed)

    return LeJEPANakedVNDDP
