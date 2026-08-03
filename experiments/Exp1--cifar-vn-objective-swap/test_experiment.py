from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch


PATH = Path(__file__).with_name("experiment.py")
SPEC = importlib.util.spec_from_file_location("paper_exp51_experiment", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_avgfree_loss_is_view_permutation_invariant():
    torch.manual_seed(0)
    views = torch.randn(4, 8, 16, requires_grad=True)
    config = MODULE.Config(run_tag="test", entropy_weight=1.0)
    loss, _ = MODULE._loss_nakedvn_avgfree(views, config)
    permuted, _ = MODULE._loss_nakedvn_avgfree(views[[2, 0, 3, 1]], config)
    assert torch.allclose(loss, permuted, atol=1e-6)
    loss.backward()
    assert torch.isfinite(views.grad).all()


def test_frozen_ridge_is_deterministic():
    torch.manual_seed(1)
    train_x = torch.randn(80, 12)
    train_y = torch.arange(80) % 4
    test_x = torch.randn(20, 12)
    test_y = torch.arange(20) % 4
    first = MODULE._frozen_ridge(train_x, train_y, test_x, test_y, 4, 7)
    second = MODULE._frozen_ridge(train_x, train_y, test_x, test_y, 4, 7)
    assert first == second


def test_schedule_horizon_is_independent_of_screen_length():
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    config = MODULE.Config(run_tag="test", epochs=20, schedule_epochs=120, warmup_epochs=4)
    scheduler = MODULE._scheduler(optimizer, config, steps_per_epoch=10)
    for _ in range(200):
        optimizer.step()
        scheduler.step()
    assert scheduler.get_last_lr()[0] > 0.5
