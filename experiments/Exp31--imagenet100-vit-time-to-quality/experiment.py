"""Exp31: ImageNet-100 ViT-S time-to-quality scale-up (plain Python, RunPod).

De-Modaled port of Exp19's GPU-pipeline harness. One process trains one arm
chunk on one GPU; the bash driver (runpod_matrix.sh) shards arms across GPUs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data_imagenet100 import (  # noqa: E402
    IMAGENET100_REVISION,
    NUM_CLASSES,
    assert_cardinality,
    imagenet100_cache_dir,
    imagenet100_data_files,
)

UPSTREAM = HERE / "upstream" / "stable-pretraining"
UPSTREAM_COMMIT = "7830274c5b92637da7b1a433766494df0d5dbe85"
UPSTREAM_BENCHMARK_SHA256 = "6b4c9d4853c0e9a612a1652812f1d2e037c220d45d8075977f8e5ff688ee047e"
UPSTREAM_METHOD_SHA256 = "54099fe163ae8d3d994af71192c25972f1eee16b80e32e5417f08b1817d66a86"
RESULTS_ROOT = os.path.join(
    os.environ.get("WHITEJEPA_RESULTS_MOUNT", "/workspace/results"), "exp31-imagenet100"
)
WANDB_GROUP = "paper-exp31-imagenet100"

SCREEN_VN_LRS = (4e-4, 8e-4, 1.6e-3)
SCREEN_SIGREG_LRS = (4e-4, 1e-3, 2e-3)
VN_WEIGHT_DECAY = 5e-4
SIGREG_WEIGHT_DECAY = 0.05


@dataclass(frozen=True)
class RunConfig:
    run_tag: str
    profile: str
    objective: Literal["sigreg", "nakedvn_avgfree"]
    seed: int = 0
    total_epochs: int = 80
    target_epoch: int = 20
    batch_size: int = 320
    num_workers: int = 12
    lr: float = 4e-4
    weight_decay: float = 0.05
    entropy_weight: float = 1.0
    sigreg_lambda: float = 0.02
    warmup_epochs: int = 10
    precision: Literal["16-mixed", "32-true"] = "16-mixed"


def _wandb_identity(config: RunConfig) -> dict:
    """Return immutable fields shared by every resumed chunk of one run."""
    identity = asdict(config)
    identity.pop("target_epoch")
    identity.pop("profile")
    return identity


def _wandb_run_id(config: RunConfig) -> str:
    payload = json.dumps(_wandb_identity(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{WANDB_GROUP}:{payload}".encode()).hexdigest()[:24]


def _wandb_logger_kwargs(config: RunConfig, run_dir: Path) -> dict:
    run_config = {
        **_wandb_identity(config),
        "experiment": "paper_experiments/Exp31--imagenet100-vit-time-to-quality",
        "source_experiment": "paper_experiments/Exp19--imagenette-vit-gpu-pipeline",
        "upstream_commit": UPSTREAM_COMMIT,
        "imagenet100_revision": IMAGENET100_REVISION,
    }
    kwargs = {
        "project": os.environ.get("WANDB_PROJECT", "whitejepa"),
        "name": config.run_tag,
        "version": _wandb_run_id(config),
        "resume": "allow",
        "group": WANDB_GROUP,
        "job_type": config.profile,
        "tags": ["paper-exp31", config.objective, config.profile, config.precision, "imagenet100"],
        "config": run_config,
        "save_dir": str(run_dir),
        "log_model": False,
    }
    entity = os.environ.get("WANDB_ENTITY")
    if entity:
        kwargs["entity"] = entity
    return kwargs


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_vendored_upstream() -> None:
    benchmark = UPSTREAM / "benchmarks" / "imagenet10" / "lejepa-vit-small.py"
    method = UPSTREAM / "stable_pretraining" / "methods" / "lejepa.py"
    assert _sha256(benchmark) == UPSTREAM_BENCHMARK_SHA256
    assert _sha256(method) == UPSTREAM_METHOD_SHA256


def _runtime_components():
    import lightning as pl
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchmetrics

    import stable_pretraining as spt
    from stable_pretraining.data import gpu_transforms as gt, transforms
    from stable_pretraining.methods.lejepa import LeJEPA, LeJEPAOutput

    class LeJEPANakedVN(LeJEPA):
        """Upstream LeJEPA with only the static loss implementation replaced."""

        @staticmethod
        def _compute_loss(all_projected, n_global, sigreg, lamb):
            del n_global, sigreg
            with torch.autocast(device_type=all_projected.device.type, enabled=False):
                u = F.normalize(all_projected.float(), dim=-1, eps=1e-6)
                n_views = u.shape[0]
                if n_views < 2:
                    raise ValueError("NakedVN requires at least two views")

                pairwise = [
                    1.0 - (u[i] * u[j]).sum(dim=-1)
                    for i in range(n_views)
                    for j in range(i + 1, n_views)
                ]
                align = torch.stack(pairwise).mean()

                flat = u.reshape(-1, u.shape[-1])
                gram = flat @ flat.T
                gram = gram / gram.trace().clamp_min(1e-6)
                eig = torch.linalg.eigvalsh(gram).clamp_min(1e-6)
                eig = eig / eig.sum().clamp_min(1e-6)
                entropy = -(eig * eig.log()).sum()
                entropy = entropy / math.log(max(2, min(flat.shape)))
                loss = align - lamb * entropy
            return loss, align, entropy

    def cpu_train_transform():
        """Only decode and make one batchable source image on CPU."""
        return transforms.Compose(
            transforms.RGB(),
            transforms.Resize((256, 256)),
            transforms.ToImage(rgb=True, scale=True),
        )

    def gpu_chain(size, scale):
        return gt.GPUCompose(
            [
                gt.GPURandomResizedCrop(size=size, scale=scale),
                gt.GPURandomHorizontalFlip(p=0.5),
                gt.GPUColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8
                ),
                gt.GPURandomGrayscale(p=0.2),
                gt.GPUGaussianBlur(kernel_size=23, sigma=(0.1, 2.0), p=0.5),
                gt.GPURandomSolarize(thresholds=0.5, additions=0.0, p=0.2),
                gt.GPUNormalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ],
            compile=True,
        )

    class GPULeJEPAMultiCrop(nn.Module):
        """Produce 2 global and 6 local views in two batched GPU chain calls."""

        def __init__(self):
            super().__init__()
            self.global_chain = gpu_chain(224, (0.3, 1.0))
            self.local_chain = gpu_chain(96, (0.05, 0.3))

        @staticmethod
        def _views(chain, source, count, labels):
            batch_size = source.shape[0]
            stacked = source.repeat(count, 1, 1, 1)
            augmented = chain({"image": stacked})["image"]
            return [
                {"image": view.contiguous(memory_format=torch.channels_last), "label": labels}
                for view in torch.split(augmented, batch_size, dim=0)
            ]

        def forward(self, batch):
            source, labels = batch["image"], batch["label"]
            batch["views"] = self._views(self.global_chain, source, 2, labels)
            batch["views"] += self._views(self.local_chain, source, 6, labels)
            del batch["image"]
            return batch

    def gpu_multicrop_transform():
        return GPULeJEPAMultiCrop()

    def forward(self, batch, stage):
        images = batch.get("image")
        if stage == "fit":
            if "views" in batch:
                views = batch["views"]
                global_views = [view["image"] for view in views[:2]]
                local_views = [view["image"] for view in views[2:]]
                labels = views[0]["label"]
            else:
                global_views = [batch[k]["image"] for k in batch if k.startswith("global")]
                local_views = [batch[k]["image"] for k in batch if k.startswith("local")]
                first_view = next(k for k in batch if k.startswith(("global", "local")))
                labels = batch[first_view]["label"]
            output = self.model.forward(global_views=global_views, local_views=local_views, images=images)
            out = {"label": labels.repeat(len(global_views))}
        else:
            output = self.model.forward(images=images)
            out = {
                "label": batch["label"].long(),
                "projection": self.model.projector(output.embedding),
            }

        out.update(loss=output.loss, embedding=output.embedding)
        if stage == "fit":
            regularizer_name = "sigreg" if self.model.objective == "sigreg" else "vn_entropy"
            self.log(f"train/ssl_{regularizer_name}", output.sigreg_loss, on_step=True, on_epoch=True)
            if self.model.objective == "nakedvn_avgfree":
                projector_eff_rank = torch.exp(output.sigreg_loss * math.log(512.0))
                self.log(
                    "train/projector_eff_rank",
                    projector_eff_rank,
                    on_step=True,
                    on_epoch=True,
                )
            self.log("train/ssl_align", output.inv_loss, on_step=True, on_epoch=True)
            self.log("train/ssl_loss", output.loss, on_step=True, on_epoch=True)
        return out

    class HeldOutProbeLoss(pl.Callback):
        """Log a common held-out loss; image-only LeJEPA eval loss is always zero."""

        def on_validation_batch_end(
            self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
        ):
            del trainer, batch, batch_idx, dataloader_idx
            logits = outputs["linear_probe_preds"].float()
            labels = outputs["label"].long()
            loss = F.cross_entropy(logits, labels)
            pl_module.log(
                "eval/linear_probe_loss",
                loss,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=labels.shape[0],
            )

    class RepresentationStats(pl.Callback):
        """Report collapse diagnostics separately before and after the projector."""

        def __init__(self, limit=1000):
            self.limit = limit
            self.buffers = {}

        def on_validation_epoch_start(self, trainer, pl_module):
            self.buffers = {"backbone": [], "projector": [], "label": []}

        def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
            current = sum(x.shape[0] for x in self.buffers["label"])
            take = min(outputs["label"].shape[0], self.limit - current)
            if take <= 0:
                return
            self.buffers["backbone"].append(outputs["embedding"][:take].detach().float().cpu())
            self.buffers["projector"].append(outputs["projection"][:take].detach().float().cpu())
            self.buffers["label"].append(outputs["label"][:take].detach().cpu())

        @staticmethod
        def _hsic_cka(x, labels):
            x = x - x.mean(0, keepdim=True)
            y = F.one_hot(labels.long(), num_classes=NUM_CLASSES).float()
            y = y - y.mean(0, keepdim=True)
            cross = (x.T @ y).square().sum()
            denom = (x.T @ x).square().sum().sqrt() * (y.T @ y).square().sum().sqrt()
            return cross / denom.clamp_min(1e-12)

        def on_validation_epoch_end(self, trainer, pl_module):
            labels = torch.cat(self.buffers["label"])
            for name in ("backbone", "projector"):
                x = torch.cat(self.buffers[name])
                s = torch.linalg.svdvals(x)
                p = s / s.sum().clamp_min(1e-12)
                rankme = torch.exp(-(p * p.clamp_min(1e-12).log()).sum())
                values = {
                    "rankme": rankme,
                    "std": x.std(0).mean(),
                    "norm": x.norm(dim=1).mean(),
                    "top1_mass": p[0],
                    "top5_mass": p[:5].sum(),
                    "hsic_cka": self._hsic_cka(x, labels),
                }
                for metric, value in values.items():
                    pl_module.log(f"repr/{name}_{metric}", value.to(pl_module.device), sync_dist=False)

    class MetricPrinter(pl.Callback):
        def on_validation_epoch_end(self, trainer, pl_module):
            metrics = {}
            for key, value in trainer.callback_metrics.items():
                if hasattr(value, "numel") and value.numel() == 1:
                    metrics[key] = float(value.detach().cpu())
            payload = {
                "run": getattr(pl_module, "run_tag", ""),
                "profile": pl_module.run_profile,
                "epoch": int(trainer.current_epoch),
                **metrics,
            }
            print("[METRICS] " + json.dumps(payload, sort_keys=True), flush=True)

    class TrainTimer(pl.Callback):
        """Separate GPU train time from epoch and end-to-end wall time."""

        def __init__(self, batch_size, run_tag):
            self.batch_size = batch_size
            self.run_tag = run_tag

        def on_fit_start(self, trainer, pl_module):
            self.fit_start = time.perf_counter()
            self.cumulative_gpu_seconds = 0.0

        def on_train_epoch_start(self, trainer, pl_module):
            self.epoch_start = time.perf_counter()
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.end_event = torch.cuda.Event(enable_timing=True)
            self.start_event.record()

        def on_train_epoch_end(self, trainer, pl_module):
            self.end_event.record()
            torch.cuda.synchronize()
            gpu_seconds = self.start_event.elapsed_time(self.end_event) / 1000.0
            train_seconds = time.perf_counter() - self.epoch_start
            self.cumulative_gpu_seconds += gpu_seconds
            timing = {
                "epoch_gpu_seconds": gpu_seconds,
                "epoch_train_seconds": train_seconds,
                "gpu_busy_fraction": gpu_seconds / max(train_seconds, 1e-12),
                "chunk_cumulative_gpu_seconds": self.cumulative_gpu_seconds,
                "chunk_end_to_end_seconds": time.perf_counter() - self.fit_start,
            }
            for metric, value in timing.items():
                pl_module.log(
                    f"timing/{metric}", value, on_step=False, on_epoch=True, sync_dist=False
                )
            print("[TIMING] " + json.dumps({
                "run": self.run_tag,
                "profile": pl_module.run_profile,
                "epoch": int(trainer.current_epoch) + 1,
                "steps": int(trainer.num_training_batches),
                "images": (int(trainer.current_epoch) + 1) * int(trainer.num_training_batches) * self.batch_size,
                "gpu_seconds": gpu_seconds,
                "train_seconds": train_seconds,
                "gpu_busy_fraction": gpu_seconds / max(train_seconds, 1e-12),
                "cumulative_gpu_seconds": self.cumulative_gpu_seconds,
                "end_to_end_seconds": time.perf_counter() - self.fit_start,
            }, sort_keys=True), flush=True)

    return pl, torch, nn, torchmetrics, spt, transforms, LeJEPA, LeJEPAOutput, LeJEPANakedVN, cpu_train_transform, gpu_multicrop_transform, forward, HeldOutProbeLoss, RepresentationStats, MetricPrinter, TrainTimer


def _run(config: RunConfig) -> dict[str, float]:
    from runtime_metrics import GpuMonitor
    (
        pl,
        torch,
        nn,
        torchmetrics,
        spt,
        transforms,
        LeJEPA,
        _LeJEPAOutput,
        LeJEPANakedVN,
        cpu_train_transform,
        gpu_multicrop_transform,
        forward,
        HeldOutProbeLoss,
        RepresentationStats,
        MetricPrinter,
        TrainTimer,
    ) = _runtime_components()

    torch.set_float32_matmul_precision("high")
    pl.seed_everything(config.seed, workers=True)
    run_dir = Path(RESULTS_ROOT) / config.run_tag
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    spt.set(cache_dir=str(run_dir / "spt-cache"))

    train_transform = cpu_train_transform()
    val_transform = transforms.Compose(
        transforms.RGB(),
        transforms.Resize((256, 256)),
        transforms.CenterCrop((224, 224)),
        transforms.ToImage(**spt.data.static.ImageNet),
    )
    data_files = imagenet100_data_files()
    train_dataset = spt.data.HFDataset(
        "parquet",
        data_files=data_files,
        split="train",
        cache_dir=imagenet100_cache_dir(),
        transform=train_transform,
        gpu_transform=gpu_multicrop_transform(),
    )
    val_dataset = spt.data.HFDataset(
        "parquet",
        data_files=data_files,
        split="validation",
        cache_dir=imagenet100_cache_dir(),
        transform=val_transform,
    )
    assert_cardinality(len(train_dataset), len(val_dataset))
    print(
        f"[DATASET] dataset=clane9/imagenet-100 revision={IMAGENET100_REVISION} "
        f"train={len(train_dataset)} val={len(val_dataset)}",
        flush=True,
    )
    data = spt.data.DataModule(
        train=torch.utils.data.DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            drop_last=True,
            persistent_workers=config.num_workers > 0,
            shuffle=True,
            pin_memory=True,
            prefetch_factor=4 if config.num_workers > 0 else None,
        ),
        val=torch.utils.data.DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            persistent_workers=config.num_workers > 0,
            pin_memory=True,
            prefetch_factor=4 if config.num_workers > 0 else None,
        ),
    )

    model_class = LeJEPA if config.objective == "sigreg" else LeJEPANakedVN
    objective_weight = config.sigreg_lambda if config.objective == "sigreg" else config.entropy_weight
    model = model_class(
        encoder_name="vit_small_patch16_224",
        lamb=objective_weight,
        n_slices=1024,
        n_points=17,
    )
    model.objective = config.objective
    lr = config.lr
    module = spt.Module(
        model=model,
        forward=forward,
        optim={
            "optimizer": {
                "type": "AdamW",
                "lr": lr,
                "weight_decay": config.weight_decay,
                "betas": (0.9, 0.999),
            },
            "scheduler": {
                "type": "LinearWarmupCosineAnnealing",
                "peak_step": config.warmup_epochs / config.total_epochs,
                "start_factor": 0.01,
                "end_lr": lr / 1000,
                "total_steps": len(data.train) * config.total_epochs,
            },
            "interval": "step",
        },
    )
    module.run_profile = config.profile
    module.run_tag = config.run_tag

    checkpoint_callback = pl.pytorch.callbacks.ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename="epoch-{epoch:03d}",
        save_top_k=-1,
        every_n_epochs=10,
        save_last=True,
    )

    class TrainingGpuMonitor(pl.Callback):
        """Sample NVIDIA utilization during training, excluding setup/eval/I/O."""

        def __init__(self):
            self.monitor = None
            self.latest = {
                "gpu_util_mean": math.nan,
                "gpu_util_peak": math.nan,
                "gpu_memory_peak_mb": math.nan,
                "gpu_power_mean_w": math.nan,
                "gpu_samples": 0,
                "utilization_pass": False,
            }

        def on_train_epoch_start(self, trainer, pl_module):
            self.monitor = GpuMonitor()
            self.monitor.start()

        def on_train_epoch_end(self, trainer, pl_module):
            self.latest = self.monitor.stop()
            self.monitor = None

        def close(self):
            if self.monitor is not None:
                self.latest = self.monitor.stop()
                self.monitor = None

    training_gpu_monitor = TrainingGpuMonitor()
    callbacks = [
        spt.callbacks.OnlineProbe(
            module,
            name="linear_probe",
            input="embedding",
            target="label",
            probe=nn.Linear(model.embed_dim, NUM_CLASSES),
            loss=nn.CrossEntropyLoss(),
            metrics={
                "top1": torchmetrics.classification.MulticlassAccuracy(NUM_CLASSES),
                "top5": torchmetrics.classification.MulticlassAccuracy(NUM_CLASSES, top_k=5),
            },
            optimizer={"type": "AdamW", "lr": 0.03, "weight_decay": 1e-6},
        ),
        spt.callbacks.OnlineKNN(
            name="knn_probe",
            input="embedding",
            target="label",
            queue_length=20000,
            metrics={"top1": torchmetrics.classification.MulticlassAccuracy(NUM_CLASSES)},
            input_dim=model.embed_dim,
            k=20,
            num_classes=NUM_CLASSES,
            distance_metric="cosine",
        ),
        HeldOutProbeLoss(),
        RepresentationStats(limit=1000),
        checkpoint_callback,
        pl.pytorch.callbacks.LearningRateMonitor(logging_interval="step"),
        MetricPrinter(),
        TrainTimer(config.batch_size, config.run_tag),
        training_gpu_monitor,
    ]
    csv_logger = pl.pytorch.loggers.CSVLogger(
        save_dir=str(run_dir), name="csv", version=f"to-{config.target_epoch:03d}"
    )
    wandb_logger = pl.pytorch.loggers.WandbLogger(**_wandb_logger_kwargs(config, run_dir))
    trainer = pl.Trainer(
        max_epochs=config.target_epoch,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        logger=[csv_logger, wandb_logger],
        precision=config.precision,
        devices=1,
        accelerator="gpu",
        strategy="auto",
        benchmark=True,
        enable_progress_bar=False,
    )
    last_checkpoint = checkpoint_dir / "last.ckpt"
    manager = spt.Manager(
        trainer=trainer,
        module=module,
        data=data,
        seed=config.seed,
        ckpt_path=str(last_checkpoint) if last_checkpoint.exists() else None,
        weights_only=False,
    )
    projector_parameters = sum(p.numel() for p in model.projector.parameters())
    print("[CONFIG] " + json.dumps(asdict(config), sort_keys=True), flush=True)
    print(
        "[AUDIT] " + json.dumps(
            {
                "backbone": "vit_small_patch16_224",
                "objective": config.objective,
                "alignment_weight": 1.0,
                "norm_variance_weight": 0.0,
                "projector_parameters": projector_parameters,
                "optimizer": "AdamW",
                "optimizer_groups": [{"weight_decay": config.weight_decay, "parameter_count": sum(p.numel() for p in model.parameters())}],
                "scheduler_horizon": config.total_epochs,
                "warmup_epochs": config.warmup_epochs,
                "sigreg_lambda": config.sigreg_lambda,
                "entropy_weight": config.entropy_weight,
                "precision": config.precision,
                "pipeline": "gpu_multicrop_2global_6local",
                "cpu_source_size": 256,
                "channels_last_views": True,
            }, sort_keys=True
        ), flush=True,
    )
    exit_code = 1
    try:
        manager()
        source_checkpoint = Path(checkpoint_callback.last_model_path)
        if not source_checkpoint.exists():
            raise RuntimeError(
                f"upstream Manager did not produce a resumable checkpoint: {source_checkpoint}"
            )
        stable_checkpoint = checkpoint_dir / "last.ckpt"
        if source_checkpoint.resolve() != stable_checkpoint.resolve():
            shutil.copy2(source_checkpoint, stable_checkpoint)
        print(
            f"[CHECKPOINT] source={source_checkpoint} stable={stable_checkpoint} "
            f"bytes={stable_checkpoint.stat().st_size}",
            flush=True,
        )
        metrics = {
            key: float(value.detach().cpu())
            for key, value in trainer.callback_metrics.items()
            if hasattr(value, "numel") and value.numel() == 1
        }
        utilization = training_gpu_monitor.latest
        print(
            "[CHUNK_FINAL] "
            + json.dumps({"run": config.run_tag, "profile": config.profile,
                          "objective": config.objective, "seed": config.seed,
                          "target_epoch": config.target_epoch,
                          "batch_size": config.batch_size,
                          "num_workers": config.num_workers,
                          "pipeline": "gpu_multicrop_2global_6local",
                          **utilization, **metrics}, sort_keys=True),
            flush=True,
        )
        exit_code = 0
        return metrics
    finally:
        training_gpu_monitor.close()
        import wandb

        if wandb.run is not None:
            wandb.finish(exit_code=exit_code)


def verify_components() -> dict[str, float]:
    """CPU-only sanity checks: loss implementations, identical initialization."""
    _, torch, _, _, _, _, LeJEPA, _, LeJEPANakedVN, *_ = _runtime_components()
    torch.manual_seed(0)
    z = torch.randn(8, 8, 512, requires_grad=True)
    upstream = LeJEPA._compute_loss(z, 2, lambda x: x.square().mean(), 0.02)
    expected_inv = (z[:2].mean(0).unsqueeze(0) - z).square().mean()
    assert torch.allclose(upstream[1], expected_inv)
    vn = LeJEPANakedVN._compute_loss(z, 2, None, 1.0)
    vn[0].backward()
    assert torch.isfinite(vn[0]) and torch.isfinite(z.grad).all()

    torch.manual_seed(11)
    strict_deep = LeJEPA("vit_small_patch16_224", lamb=0.02)
    torch.manual_seed(11)
    tuned_deep = LeJEPANakedVN("vit_small_patch16_224", lamb=1.0)
    assert all(
        torch.equal(a, b)
        for a, b in zip(strict_deep.state_dict().values(), tuned_deep.state_dict().values())
    ), "deep arms do not start from identical tensors"
    assert strict_deep.projector(torch.randn(8, 384)).shape == (8, 512)
    strict_optimizer = torch.optim.AdamW(strict_deep.parameters(), lr=4e-4, weight_decay=SIGREG_WEIGHT_DECAY)
    tuned_optimizer = torch.optim.AdamW(tuned_deep.parameters(), lr=4e-4, weight_decay=VN_WEIGHT_DECAY)
    assert strict_optimizer.param_groups[0]["weight_decay"] == SIGREG_WEIGHT_DECAY
    assert tuned_optimizer.param_groups[0]["weight_decay"] == VN_WEIGHT_DECAY
    return {
        "upstream_loss": float(upstream[0].detach()),
        "vn_loss": float(vn[0].detach()),
        "deep_projector_parameters": float(sum(p.numel() for p in strict_deep.projector.parameters())),
        "identical_initialization": 1.0,
    }


def verify_wandb_smoke() -> dict[str, str]:
    """Verify W&B credentials and destination without allocating GPU time."""
    import wandb
    from lightning.pytorch.loggers import WandbLogger

    smoke_stamp = int(time.time())
    config = RunConfig(
        run_tag=f"logging-smoke-{smoke_stamp}",
        profile="logging-smoke",
        objective="nakedvn_avgfree",
        total_epochs=1,
        target_epoch=1,
    )
    logger = WandbLogger(**_wandb_logger_kwargs(config, Path("/tmp/wandb")))
    logger.log_metrics({"smoke/metric": 1.0}, step=0)
    run = logger.experiment
    result = {
        "entity": run.entity or "",
        "project": run.project,
        "run_id": run.id,
        "url": run.url or "",
    }
    logger.finalize("success")
    if wandb.run is not None:
        wandb.finish(exit_code=0)
    return result


def _arm_config(profile, obj, run_seed, target, run_lr, batch_size, total_epochs=80, precision="16-mixed"):
    objective_tag = "vn" if obj == "nakedvn_avgfree" else "sigreg"
    weight_decay = VN_WEIGHT_DECAY if obj == "nakedvn_avgfree" else SIGREG_WEIGHT_DECAY
    stable_tag = f"in100-{objective_tag}-lr{run_lr:g}_s{run_seed}"
    if profile.startswith(("microbench", "smoke")):
        stable_tag = f"{profile}_s{run_seed}"
    return RunConfig(
        run_tag=stable_tag, profile=profile, objective=obj,
        seed=run_seed, total_epochs=total_epochs, target_epoch=target,
        lr=run_lr, weight_decay=weight_decay,
        batch_size=batch_size, num_workers=12,
    )


def emit_grid(args: argparse.Namespace) -> list[RunConfig]:
    arms = (("vn", "nakedvn_avgfree"), ("sigreg", "sigreg"))
    if args.emit_grid == "microbench":
        configs = [
            _arm_config(f"microbench-gpu-{arm}-b{batch}", obj, 0, 3, 4e-4, batch)
            for batch in (256, 320)
            for arm, obj in arms
        ]
    elif args.emit_grid == "smoke":
        configs = [
            _arm_config(f"smoke-{arm}-b{args.selected_batch_size}", obj, 0, 1, 4e-4, args.selected_batch_size)
            for arm, obj in arms
        ]
    elif args.emit_grid == "screen":
        configs = [
            _arm_config(f"screen-vn-lr{run_lr:g}", "nakedvn_avgfree", 0, 20, run_lr, args.selected_batch_size)
            for run_lr in SCREEN_VN_LRS
        ] + [
            _arm_config(f"screen-sigreg-lr{run_lr:g}", "sigreg", 0, 20, run_lr, args.selected_batch_size)
            for run_lr in SCREEN_SIGREG_LRS
        ]
    elif args.emit_grid == "promote":
        configs = [
            _arm_config(f"promote-{arm}", obj, run_seed, args.target_epoch, run_lr, args.selected_batch_size)
            for run_seed in (0, 1, 2)
            for (arm, obj), run_lr in zip(arms, (args.selected_vn_lr, args.selected_sigreg_lr))
        ]
    else:
        configs = [
            _arm_config(
                f"single-{args.objective}", args.objective, args.seed,
                args.target_epoch, args.lr, args.selected_batch_size,
            )
        ]
    return configs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-config", type=str, help="JSON RunConfig for one arm chunk")
    parser.add_argument(
        "--emit-grid",
        choices=("microbench", "smoke", "screen", "promote", "single"),
        help="print one RunConfig JSON per line for the requested phase",
    )
    parser.add_argument("--selected-batch-size", type=int, default=320)
    parser.add_argument("--selected-vn-lr", type=float, default=8e-4)
    parser.add_argument("--selected-sigreg-lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-epoch", type=int, default=80)
    parser.add_argument("--objective", choices=("sigreg", "nakedvn_avgfree"), default="nakedvn_avgfree")
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-wandb", action="store_true")
    args = parser.parse_args()

    verify_vendored_upstream()
    if args.verify:
        print("[VERIFIED] " + json.dumps(verify_components(), sort_keys=True), flush=True)
        return
    if args.verify_wandb:
        print("[WANDB_VERIFIED] " + json.dumps(verify_wandb_smoke(), sort_keys=True), flush=True)
        return
    if args.emit_grid:
        for config in emit_grid(args):
            print(json.dumps(asdict(config), sort_keys=True), flush=True)
        return
    if args.run_config:
        config = RunConfig(**json.loads(args.run_config))
        _run(config)
        return
    parser.error("pass one of --run-config, --emit-grid, --verify, --verify-wandb")


if __name__ == "__main__":
    main()
