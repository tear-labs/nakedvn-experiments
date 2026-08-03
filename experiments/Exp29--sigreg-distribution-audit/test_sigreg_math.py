from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("exp29_audit", HERE / "experiment.py")
assert SPEC and SPEC.loader
EXPERIMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT)


def direct_epps_pulley(z: torch.Tensor, directions: torch.Tensor) -> float:
    projected = z @ directions
    t = torch.linspace(0, EXPERIMENT.T_MAX, EXPERIMENT.N_POINTS)
    dt = EXPERIMENT.T_MAX / (EXPERIMENT.N_POINTS - 1)
    target = torch.exp(-0.5 * t.square())
    weights = 2 * dt * target
    weights[[0, -1]] = dt * target[[0, -1]]
    empirical = torch.exp(1j * projected[..., None] * t).mean(1)
    error = (empirical - target).abs().square()
    return float((error * weights).sum(-1).mean() * z.shape[1])


def test_exact_statistic_matches_complex_ecf() -> None:
    generator = torch.Generator().manual_seed(29)
    z = torch.randn(3, 257, 11, generator=generator)
    directions = torch.randn(11, 37, generator=generator)
    directions /= directions.norm(dim=0, keepdim=True)
    observed = EXPERIMENT._audit_representation(z, directions)["sigreg"]
    expected = direct_epps_pulley(z, directions)
    assert abs(observed - expected) < 2e-5


def test_gaussian_target_distinguishes_equal_variance_non_gaussian_data() -> None:
    generator = torch.Generator().manual_seed(2901)
    gaussian = torch.randn(2, 8192, 8, generator=generator)
    rademacher = torch.randint(0, 2, gaussian.shape, generator=generator).float() * 2 - 1
    directions = torch.eye(8)
    gaussian_stat = EXPERIMENT._audit_representation(gaussian, directions)["sigreg"]
    rademacher_stat = EXPERIMENT._audit_representation(rademacher, directions)["sigreg"]
    assert gaussian_stat < rademacher_stat


if __name__ == "__main__":
    test_exact_statistic_matches_complex_ecf()
    test_gaussian_target_distinguishes_equal_variance_non_gaussian_data()
    print("Exp29 SIGReg math tests passed")
