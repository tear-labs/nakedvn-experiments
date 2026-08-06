from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load_experiment():
    spec = importlib.util.spec_from_file_location("paper_exp31_experiment", HERE / "experiment.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_wandb_id_resumes_across_chunk_boundaries():
    experiment = load_experiment()
    first = experiment.RunConfig(run_tag="in100-vn-lr0.0008_s0", profile="promote-vn", objective="nakedvn_avgfree", target_epoch=20)
    resumed = experiment.RunConfig(run_tag="in100-vn-lr0.0008_s0", profile="promote-vn", objective="nakedvn_avgfree", target_epoch=80)
    changed_lr = experiment.RunConfig(run_tag="in100-vn-lr0.0008_s0", profile="promote-vn", objective="nakedvn_avgfree", target_epoch=80, lr=8e-4)

    assert experiment._wandb_run_id(first) == experiment._wandb_run_id(resumed)
    assert experiment._wandb_run_id(first) != experiment._wandb_run_id(changed_lr)


def test_screen_winner_keeps_identity_when_promoted():
    experiment = load_experiment()
    screen = experiment.RunConfig("in100-vn-lr0.0008_s0", "screen-vn-lr0.0008", "nakedvn_avgfree", lr=8e-4, target_epoch=20)
    promote = experiment.RunConfig("in100-vn-lr0.0008_s0", "promote-vn", "nakedvn_avgfree", lr=8e-4, target_epoch=80)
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
    assert kwargs["config"]["imagenet100_revision"] == experiment.IMAGENET100_REVISION


def test_screen_and_promote_grids():
    import argparse

    experiment = load_experiment()
    args = argparse.Namespace(
        emit_grid="screen", selected_batch_size=320, selected_vn_lr=8e-4,
        selected_sigreg_lr=1e-3, seed=0, target_epoch=80,
        objective="nakedvn_avgfree", lr=4e-4,
    )
    screen = experiment.emit_grid(args)
    assert len(screen) == 6
    assert {config.objective for config in screen} == {"nakedvn_avgfree", "sigreg"}
    assert all(config.target_epoch == 20 and config.total_epochs == 80 for config in screen)
    vn_wds = {config.weight_decay for config in screen if config.objective == "nakedvn_avgfree"}
    sigreg_wds = {config.weight_decay for config in screen if config.objective == "sigreg"}
    assert vn_wds == {experiment.VN_WEIGHT_DECAY}
    assert sigreg_wds == {experiment.SIGREG_WEIGHT_DECAY}

    args.emit_grid = "promote"
    promote = experiment.emit_grid(args)
    assert len(promote) == 6
    assert all(config.target_epoch == 80 for config in promote)
    winner_tags = {config.run_tag for config in promote if config.seed == 0}
    screen_tags = {config.run_tag for config in screen}
    # Seed-0 promote arms resume the screen winners' checkpoints and W&B runs.
    assert winner_tags <= screen_tags


def test_dataset_contract():
    from data_imagenet100 import (
        IMAGENET100_REVISION,
        NUM_CLASSES,
        TRAIN_CARDINALITY,
        VAL_CARDINALITY,
        imagenet100_data_files,
    )

    assert (TRAIN_CARDINALITY, VAL_CARDINALITY, NUM_CLASSES) == (126689, 5000, 100)
    files = imagenet100_data_files()
    assert IMAGENET100_REVISION in files["train"]
    assert files["train"].startswith("hf://datasets/clane9/imagenet-100@")


def test_source_contracts():
    source = (HERE / "experiment.py").read_text(encoding="utf-8")

    assert "import modal" not in source
    assert '"eval/linear_probe_loss"' in source
    assert "logger=[csv_logger, wandb_logger]" in source
    assert '"run": self.run_tag' in source  # TIMING carries the run tag
    assert '"run": getattr(pl_module, "run_tag", "")' in source  # METRICS too
    assert "GPULeJEPAMultiCrop" in source
    assert "GPUGaussianBlur" in source
    assert "gpu_transform=gpu_multicrop_transform()" in source
    assert "pin_memory=True" in source
    assert "torch.channels_last" in source
    assert "for batch in (256, 320)" in source
    assert "class TrainingGpuMonitor" in source
    assert "every_n_epochs=10" in source
    assert "nn.Linear(model.embed_dim, NUM_CLASSES)" in source
    assert "queue_length=20000" in source


def test_vn_loss_implementations_stay_in_sync():
    """The demo's Gram-path reference must match the training loss line for line."""
    experiment_source = (HERE / "experiment.py").read_text(encoding="utf-8")
    reference_source = (HERE / "vn_distributed.py").read_text(encoding="utf-8")
    for fragment in (
        "gram = flat @ flat.T",
        "gram = gram / gram.trace().clamp_min(1e-6)",
        "eig = torch.linalg.eigvalsh(gram).clamp_min(1e-6)",
        "eig = eig / eig.sum().clamp_min(1e-6)",
        "entropy = -(eig * eig.log()).sum()",
        "entropy = entropy / math.log(max(2, min(flat.shape)))",
    ):
        assert fragment in experiment_source
        assert fragment in reference_source
