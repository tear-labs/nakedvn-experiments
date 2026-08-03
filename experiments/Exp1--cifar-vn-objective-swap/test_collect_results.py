from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


PATH = Path(__file__).with_name("collect_results.py")
SPEC = importlib.util.spec_from_file_location("paper_exp51_collect_results", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _row(epoch, source, gpu, train, end_to_end):
    return {
        "run": "arm", "epoch": epoch, "source_log": source,
        "gpu_seconds": gpu, "train_seconds": train,
        "cumulative_gpu_seconds": gpu, "cumulative_train_seconds": train,
        "end_to_end_seconds": end_to_end,
    }


def test_reconstruct_timing_handles_fetched_duplicates_and_true_resume():
    rows = [
        _row(1, "grid.log", 10.0, 12.0, 14.0),
        _row(2, "fetched.log", 11.0, 13.0, 29.0),
        _row(3, "resume.log", 12.0, 14.0, 16.0),
    ]
    rebuilt = MODULE._reconstruct_timing(rows)
    assert rebuilt[-1]["cumulative_gpu_seconds"] == 33.0
    assert rebuilt[-1]["cumulative_train_seconds"] == 39.0
    assert rebuilt[-1]["end_to_end_seconds"] == 45.0


def test_deduplicate_prefers_later_recovery_record():
    original = _row(5, "grid.log", 1.0, 2.0, 3.0)
    recovered = _row(5, "arm.log", 4.0, 5.0, 6.0)
    assert MODULE._deduplicate([original, recovered], ("run", "epoch")) == [recovered]


def test_reconstruct_timing_marks_missing_epochs_incomplete():
    rebuilt = MODULE._reconstruct_timing([
        _row(1, "grid.log", 10.0, 12.0, 14.0),
        _row(3, "resume.log", 12.0, 14.0, 16.0),
    ])
    assert rebuilt[-1]["missing_epoch_count"] == 1
    assert rebuilt[-1]["timing_complete"] == 0
    assert str(rebuilt[-1]["cumulative_gpu_seconds"]) == "nan"
    assert rebuilt[-1]["observed_cumulative_gpu_seconds"] == 22.0


def test_speed_rows_keeps_primary_and_backup_sigreg_comparisons_separate():
    common = {"seed": 0, "metric": "ridge", "threshold": 0.75, "crossed": 1}
    thresholds = [
        {**common, "run": "promote_vn_s0", "objective": "nakedvn_avgfree",
         "epoch": 5, "steps": 5, "images": 5, "gpu_seconds": 10,
         "train_seconds": 12, "end_to_end_seconds": 14},
        {**common, "run": "promote_sig_s0", "objective": "sigreg",
         "epoch": 20, "steps": 20, "images": 20, "gpu_seconds": 30,
         "train_seconds": 36, "end_to_end_seconds": 42},
        {**common, "run": "backup_sig_s0", "objective": "sigreg",
         "epoch": 30, "steps": 30, "images": 30, "gpu_seconds": 50,
         "train_seconds": 60, "end_to_end_seconds": 70},
    ]

    primary = MODULE.speed_rows(thresholds)
    backup = MODULE.speed_rows(thresholds, sigreg_prefix="backup_")

    assert primary[0]["speedup_epoch"] == 4
    assert primary[0]["speedup_gpu_seconds"] == 3
    assert backup[0]["speedup_epoch"] == 6
    assert backup[0]["speedup_gpu_seconds"] == 5
