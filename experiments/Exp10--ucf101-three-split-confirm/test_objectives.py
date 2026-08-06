from __future__ import annotations

import torch

from experiment import _last_decodable_frame
from objectives import (
    ObjectiveConfig,
    Projector,
    collapsed,
    normalized_vn_entropy,
    objective_loss,
)


class _MockSigreg(torch.nn.Module):
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z.float().square().mean()


class _ShortDecoder:
    def get_frames_at(self, indices):
        if max(indices) > 7:
            raise RuntimeError("past end")
        return None


def test_last_decodable_frame_handles_overreported_metadata():
    assert _last_decodable_frame(_ShortDecoder(), 12) == 7


def test_projector_contract():
    projector = Projector(64)
    assert isinstance(projector.net[0], torch.nn.Linear)
    assert projector.net[0].out_features == 2048
    assert isinstance(projector.net[1], torch.nn.BatchNorm1d)
    assert projector.net[-1].out_features == 512
    out = projector(torch.randn(2, 8, 64))
    assert out.shape == (2, 8, 512)


def test_projector_accepts_bfloat16_backbone_features():
    projector = Projector(64)
    inputs = torch.randn(2, 8, 64, dtype=torch.bfloat16, requires_grad=True)
    output = projector(inputs)
    assert output.dtype == torch.float32
    output.square().mean().backward()
    assert inputs.grad is not None


def test_vn_is_view_permutation_invariant_and_finite():
    torch.manual_seed(0)
    views = torch.randn(4, 16, 32, requires_grad=True)
    loss, metrics = objective_loss(views, ObjectiveConfig("vn"))
    permuted, _ = objective_loss(views[[2, 0, 3, 1]], ObjectiveConfig("vn"))
    assert torch.allclose(loss, permuted, atol=1e-6)
    assert 0.0 <= metrics["entropy"] <= 1.00001
    loss.backward()
    assert torch.isfinite(views.grad).all()


def test_alignment_only_and_sigreg_have_gradients():
    for name, module in (("alignonly", None), ("sigreg", _MockSigreg())):
        views = torch.randn(2, 8, 16, requires_grad=True)
        loss, _ = objective_loss(views, ObjectiveConfig(name), module)
        loss.backward()
        assert torch.isfinite(views.grad).all()


def test_entropy_and_collapse_extremes():
    entropy, _ = normalized_vn_entropy(torch.eye(16))
    assert torch.allclose(entropy, torch.tensor(1.0), atol=1e-5)
    assert collapsed({"eff_rank": 1.0, "mean_std": 0.1})
    assert not collapsed({"eff_rank": 4.0, "mean_std": 0.02})
