"""CPU unit tests for the DDP-correct covariance VN loss (no process group)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"paper_exp31_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


vn_distributed = _load("vn_distributed")


def _projections(views: int, batch: int, dim: int = 512, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(views, batch, dim, generator=generator)


def test_covariance_path_matches_gram_path_when_rows_exceed_dim():
    z = _projections(views=8, batch=80)  # 640 rows > 512 dims
    gram_loss, gram_align, gram_entropy = vn_distributed.gram_vn_loss(z, lamb=1.0)
    cov_loss, cov_align, cov_entropy = vn_distributed.covariance_vn_loss(z, lamb=1.0)
    assert torch.allclose(gram_align, cov_align, atol=1e-6)
    assert torch.allclose(gram_entropy, cov_entropy, atol=1e-6)
    assert torch.allclose(gram_loss, cov_loss, atol=1e-6)


def test_covariance_path_matches_gram_path_when_rows_below_dim():
    # 2 views × 100 = 200 rows < 512 dims exercises the truncation branch.
    z = _projections(views=2, batch=100)
    gram_loss, _, gram_entropy = vn_distributed.gram_vn_loss(z, lamb=1.0)
    cov_loss, _, cov_entropy = vn_distributed.covariance_vn_loss(z, lamb=1.0)
    assert torch.allclose(gram_entropy, cov_entropy, atol=1e-5)
    assert torch.allclose(gram_loss, cov_loss, atol=1e-5)


def test_sharded_covariance_sum_equals_full_batch_loss():
    """World-2 simulation without a process group: summing per-rank covariances
    must reproduce the full-batch Gram loss at the combined batch."""
    world = 2
    views, per_rank_batch, dim = 8, 40, 512
    full = _projections(views=views, batch=world * per_rank_batch, dim=dim)

    reference_loss, reference_align, reference_entropy = vn_distributed.gram_vn_loss(full, lamb=1.0)

    shard_covs, shard_aligns, total_rows = [], [], 0
    for rank in range(world):
        local = full[:, rank * per_rank_batch:(rank + 1) * per_rank_batch]
        u = torch.nn.functional.normalize(local.float(), dim=-1, eps=1e-6)
        shard_aligns.append(vn_distributed._multiview_alignment(u))
        flat = u.reshape(-1, dim)
        shard_covs.append(flat.T @ flat)
        total_rows += flat.shape[0]

    entropy = vn_distributed.vn_entropy_from_covariance(sum(shard_covs), total_rows)
    align = torch.stack(shard_aligns).mean()
    loss = align - 1.0 * entropy

    assert torch.allclose(entropy, reference_entropy, atol=1e-5)
    assert torch.allclose(align, reference_align, atol=1e-6)
    assert torch.allclose(loss, reference_loss, atol=1e-5)


def test_covariance_path_gradients_are_finite():
    z = _projections(views=8, batch=80).requires_grad_(True)
    loss, _, _ = vn_distributed.covariance_vn_loss(z, lamb=1.0)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(z.grad).all()


def test_fp64_agreement_is_tight():
    z = _projections(views=8, batch=80).double()
    gram_loss, _, _ = vn_distributed.gram_vn_loss(z, lamb=1.0)
    cov_loss, _, _ = vn_distributed.covariance_vn_loss(z, lamb=1.0)
    assert abs(float(gram_loss) - float(cov_loss)) < 1e-9
