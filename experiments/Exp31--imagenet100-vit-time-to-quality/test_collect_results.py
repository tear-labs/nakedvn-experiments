"""Collector contracts for exact crossings, censoring, and run-aware dedup."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent


def _load_collector():
    spec = importlib.util.spec_from_file_location("paper_exp31_collect_results", HERE / "collect_results.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


collector = _load_collector()


def _select_runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(collector, "RUNS", tmp_path)
    (tmp_path / "selected_lrs.json").write_text(
        json.dumps({"nakedvn_avgfree": 8e-4, "sigreg": 1e-3}), encoding="utf-8"
    )


def test_threshold_rows_preserve_right_censor_gpu_time(monkeypatch, tmp_path):
    _select_runs(monkeypatch, tmp_path)
    monkeypatch.setattr(collector, "RIDGE_THRESHOLDS", (0.4,))
    monkeypatch.setattr(collector, "KNN_THRESHOLDS", ())
    frozen = [
        {"run": "in100-vn-lr0.0008_s0", "objective": "nakedvn_avgfree", "seed": "0", "lr": 8e-4, "epoch": 10, "ridge": 0.45},
        {"run": "in100-vn-lr0.0008_s0", "objective": "nakedvn_avgfree", "seed": "0", "lr": 8e-4, "epoch": 20, "ridge": 0.55},
        {"run": "in100-sigreg-lr0.001_s0", "objective": "sigreg", "seed": "0", "lr": 1e-3, "epoch": 10, "ridge": 0.25},
        {"run": "in100-sigreg-lr0.001_s0", "objective": "sigreg", "seed": "0", "lr": 1e-3, "epoch": 20, "ridge": 0.35},
    ]
    timing = [
        {"run": "in100-vn-lr0.0008_s0", "epoch": 10, "cumulative_gpu_seconds": 100.0, "steps": 395},
        {"run": "in100-vn-lr0.0008_s0", "epoch": 20, "cumulative_gpu_seconds": 200.0, "steps": 395},
        {"run": "in100-sigreg-lr0.001_s0", "epoch": 20, "cumulative_gpu_seconds": 240.0, "steps": 395},
    ]

    thresholds = collector.threshold_rows(frozen, timing)
    by_arm = {row["objective"]: row for row in thresholds}
    assert by_arm["nakedvn_avgfree"]["gpu_seconds"] == 100.0
    assert by_arm["nakedvn_avgfree"]["right_censor_gpu_seconds"] == ""
    assert by_arm["sigreg"]["gpu_seconds"] == ""
    assert by_arm["sigreg"]["right_censor_epoch"] == 20
    assert by_arm["sigreg"]["right_censor_gpu_seconds"] == 240.0

    paired = collector.speed_rows(thresholds)[0]
    assert paired["vn_gpu_seconds"] == 100.0
    assert paired["sigreg_right_censor_gpu_seconds"] == 240.0
    assert paired["speedup_gpu_seconds"] == ""


def _final_rows():
    return [
        {
            "run": f"in100-{tag}-lr{lr}_s{seed}",
            "objective": objective,
            "seed": str(seed),
            "epoch": 80,
            "checkpoint_epoch": 79,
            "ridge": 0.6,
            "knn20": 0.5,
            "eff_rank": 100.0,
            "mean_dim_std": 0.2,
            "mean_feature_norm": 10.0,
        }
        for tag, lr, objective in (
            ("vn", "0.0008", "nakedvn_avgfree"),
            ("sigreg", "0.001", "sigreg"),
        )
        for seed in range(3)
    ]


def test_summary_reports_partial_censoring_as_lower_bound(monkeypatch, tmp_path):
    _select_runs(monkeypatch, tmp_path)
    monkeypatch.setattr(collector, "RIDGE_THRESHOLDS", (0.4,))
    monkeypatch.setattr(collector, "KNN_THRESHOLDS", ())
    thresholds = [
        {"objective": "sigreg", "metric": "ridge", "threshold": 0.4, "crossed": 1, "epoch": 10, "gpu_seconds": 3600.0, "right_censor_gpu_seconds": ""},
        {"objective": "sigreg", "metric": "ridge", "threshold": 0.4, "crossed": 1, "epoch": 20, "gpu_seconds": 7200.0, "right_censor_gpu_seconds": ""},
        {"objective": "sigreg", "metric": "ridge", "threshold": 0.4, "crossed": 0, "epoch": "", "gpu_seconds": "", "right_censor_gpu_seconds": 10800.0},
    ]
    summary = collector.summary_by_arm(_final_rows(), [], thresholds)
    sigreg = next(row for row in summary if row["arm_id"] == "sigreg")
    assert sigreg["crossed_ridge_0.4"] == "2/3"
    assert sigreg["mean_gpu_hours_to_ridge_0.4"] == pytest.approx(1.5)
    assert sigreg["lower_bound_mean_gpu_hours_to_ridge_0.4"] == pytest.approx(2.0)


def test_summary_keeps_fully_censored_exact_mean_empty(monkeypatch, tmp_path):
    _select_runs(monkeypatch, tmp_path)
    monkeypatch.setattr(collector, "RIDGE_THRESHOLDS", (0.4,))
    monkeypatch.setattr(collector, "KNN_THRESHOLDS", ())
    thresholds = [
        {"objective": "sigreg", "metric": "ridge", "threshold": 0.4, "crossed": 0, "epoch": "", "gpu_seconds": "", "right_censor_gpu_seconds": seconds}
        for seconds in (3600.0, 7200.0, 10800.0)
    ]
    summary = collector.summary_by_arm(_final_rows(), [], thresholds)
    sigreg = next(row for row in summary if row["arm_id"] == "sigreg")
    assert sigreg["crossed_ridge_0.4"] == "0/3"
    assert math.isnan(sigreg["mean_gpu_hours_to_ridge_0.4"])
    assert sigreg["lower_bound_mean_gpu_hours_to_ridge_0.4"] == pytest.approx(2.0)


def test_deduplication_is_run_aware():
    rows = [
        {"run": "in100-vn-lr0.0008_s0", "epoch": 1, "value": "seed0"},
        {"run": "in100-vn-lr0.0008_s1", "epoch": 1, "value": "seed1"},
        {"run": "in100-vn-lr0.0008_s0", "epoch": 1, "value": "newer"},
    ]
    deduped = collector._deduplicate(rows, ("run", "epoch"))
    assert len(deduped) == 2
    assert {row["value"] for row in deduped} == {"newer", "seed1"}


def test_ddp_watchdog_failure_is_preserved_as_evidence():
    rows = collector.ddp_demo_rows(
        [], [], "ProcessGroupNCCL's watchdog got stuck for 480 seconds"
    )
    assert rows == [{
        "kind": "failure",
        "stage": "equivalence",
        "reason": "NCCL watchdog during full-batch Gram eigendecomposition",
        "accepted": 0,
    }]
