from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load_experiment():
    spec = importlib.util.spec_from_file_location("paper_exp19_experiment", HERE / "experiment.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_wandb_id_resumes_across_chunk_boundaries():
    experiment = load_experiment()
    first = experiment.RunConfig(run_tag="promote-vn_s0", profile="promote-vn", objective="nakedvn_avgfree", target_epoch=40)
    resumed = experiment.RunConfig(run_tag="promote-vn_s0", profile="promote-vn", objective="nakedvn_avgfree", target_epoch=120)
    changed_lr = experiment.RunConfig(run_tag="promote-vn_s0", profile="promote-vn", objective="nakedvn_avgfree", target_epoch=120, lr=8e-4)

    assert experiment._wandb_run_id(first) == experiment._wandb_run_id(resumed)
    assert experiment._wandb_run_id(first) != experiment._wandb_run_id(changed_lr)


def test_screen_winner_keeps_identity_when_promoted():
    experiment = load_experiment()
    screen = experiment.RunConfig("imagenette-vn-lr0.0004_s0", "screen-vn", "nakedvn_avgfree", target_epoch=40)
    promote = experiment.RunConfig("imagenette-vn-lr0.0004_s0", "promote-vn", "nakedvn_avgfree", target_epoch=120)
    assert experiment._wandb_run_id(screen) == experiment._wandb_run_id(promote)


def test_wandb_logger_contract(monkeypatch, tmp_path):
    experiment = load_experiment()
    monkeypatch.setenv("WANDB_PROJECT", "whitejepa-test")
    monkeypatch.setenv("WANDB_ENTITY", "research-team")
    config = experiment.RunConfig(run_tag="screen-vn_s0", profile="screen-vn", objective="nakedvn_avgfree")

    kwargs = experiment._wandb_logger_kwargs(config, tmp_path)

    assert kwargs["project"] == "whitejepa-test"
    assert kwargs["entity"] == "research-team"
    assert kwargs["group"] == experiment.WANDB_GROUP
    assert kwargs["resume"] == "allow"
    assert kwargs["version"] == experiment._wandb_run_id(config)
    assert "target_epoch" not in kwargs["config"]
    assert kwargs["config"]["upstream_commit"] == experiment.UPSTREAM_COMMIT


def test_logging_source_has_real_validation_loss_and_modal_secret():
    source = (HERE / "experiment.py").read_text(encoding="utf-8")

    assert 'modal.Secret.from_name("wandb")' in source
    assert '"eval/linear_probe_loss"' in source
    assert 'logger=[csv_logger, wandb_logger]' in source
    assert 'self.log(f"{stage}/loss"' not in source


def test_gpu_pipeline_contract_is_explicit():
    source = (HERE / "experiment.py").read_text(encoding="utf-8")
    assert "GPULeJEPAMultiCrop" in source
    assert "GPUGaussianBlur" in source
    assert 'gpu_transform=gpu_multicrop_transform()' in source
    assert "pin_memory=True" in source
    assert "torch.channels_last" in source
    assert 'for batch in (128, 192, 256)' in source
    assert "class TrainingGpuMonitor" in source
    assert "on_train_epoch_start" in source
    assert "on_train_epoch_end" in source
    assert "utilization = training_gpu_monitor.latest" in source
    assert 'phase == "microbench320"' in source
    assert 'batch_size=320' in source


def test_remote_frozen_eval_contract():
    source = (HERE / "evaluate_remote.py").read_text(encoding="utf-8")
    assert "modal.Image.debian_slim" in source
    assert 'modal.Volume.from_name("whitejepa-results"' in source
    assert 'volumes={"/results": results_volume' in source
    assert 'domain == "imagenette"' in source
    assert '(2e-4, 4e-4, 6e-4, 8e-4)' in source
    assert '(1e-4, 4e-4, 1e-3, 3e-3)' in source
    assert "function.map(tasks" in source
