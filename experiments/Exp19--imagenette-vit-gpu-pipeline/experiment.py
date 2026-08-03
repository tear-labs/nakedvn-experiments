"""Exp19: GPU-fed Imagenette ViT time-to-quality loss-swap validation."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import modal


HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream" / "stable-pretraining"
UPSTREAM_COMMIT = "7830274c5b92637da7b1a433766494df0d5dbe85"
UPSTREAM_BENCHMARK_SHA256 = "6b4c9d4853c0e9a612a1652812f1d2e037c220d45d8075977f8e5ff688ee047e"
UPSTREAM_METHOD_SHA256 = "54099fe163ae8d3d994af71192c25972f1eee16b80e32e5417f08b1817d66a86"
IMAGENETTE_REVISION = "823b9fdada70ebfa6486d411b6d9f2cb96cb9117"
APP_NAME = os.environ.get("WHITEJEPA_APP", "paper-exp19-imagenette-gpu-pipeline")
RESULTS_ROOT = "/results/exp19-imagenette-gpu-pipeline"
WANDB_GROUP = "paper-exp19-imagenette-gpu-pipeline"


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_STABLE_PRETRAINING": "0.0.0+7830274",
        }
    )
    .add_local_dir(UPSTREAM, remote_path="/opt/stable-pretraining", copy=True)
    .add_local_file(str(HERE / "runtime_metrics.py"), remote_path="/root/runtime_metrics.py", copy=True)
    .run_commands("pip install /opt/stable-pretraining 'wandb>=0.19,<1'")
)

app = modal.App(APP_NAME)
data_volume = modal.Volume.from_name("whitejepa-data", create_if_missing=True)
results_volume = modal.Volume.from_name("whitejepa-results", create_if_missing=True)
wandb_secret = modal.Secret.from_name("wandb")


@dataclass(frozen=True)
class RunConfig:
    run_tag: str
    profile: str
    objective: Literal["sigreg", "nakedvn_avgfree"]
    seed: int = 0
    total_epochs: int = 120
    target_epoch: int = 40
    batch_size: int = 128
    num_workers: int = 8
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
        "experiment": "paper_experiments/Exp19--imagenette-vit-gpu-pipeline",
        "source_experiment": "paper_experiments/Exp2--imagenette-vit-vn-objective-swap",
        "upstream_commit": UPSTREAM_COMMIT,
        "imagenette_revision": IMAGENETTE_REVISION,
    }
    kwargs = {
        "project": os.environ.get("WANDB_PROJECT", "whitejepa"),
        "name": config.run_tag,
        "version": _wandb_run_id(config),
        "resume": "allow",
        "group": WANDB_GROUP,
        "job_type": config.profile,
        "tags": ["paper-exp19", config.objective, config.profile, config.precision, "gpu-augmentation"],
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
            y = F.one_hot(labels.long(), num_classes=10).float()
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
            payload = {"profile": pl_module.run_profile, "epoch": int(trainer.current_epoch), **metrics}
            print("[METRICS] " + json.dumps(payload, sort_keys=True), flush=True)

    class TrainTimer(pl.Callback):
        """Separate GPU train time from epoch and end-to-end wall time."""

        def __init__(self, batch_size):
            self.batch_size = batch_size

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
    data_files = {
        "train": f"hf://datasets/frgfm/imagenette@{IMAGENETTE_REVISION}/160px/train/*.parquet",
        "validation": f"hf://datasets/frgfm/imagenette@{IMAGENETTE_REVISION}/160px/validation/*.parquet",
    }
    train_dataset = spt.data.HFDataset(
        "parquet",
        data_files=data_files,
        split="train",
        cache_dir="/data/imagenet10",
        transform=train_transform,
        gpu_transform=gpu_multicrop_transform(),
    )
    val_dataset = spt.data.HFDataset(
        "parquet",
        data_files=data_files,
        split="validation",
        cache_dir="/data/imagenet10",
        transform=val_transform,
    )
    if len(train_dataset) != 9469 or len(val_dataset) != 3925:
        raise RuntimeError(
            f"Imagenette cardinality drift: train={len(train_dataset)} val={len(val_dataset)}"
        )
    print(
        f"[DATASET] revision={IMAGENETTE_REVISION} config=160px "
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

    checkpoint_callback = pl.pytorch.callbacks.ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename="epoch-{epoch:03d}",
        save_top_k=-1,
        every_n_epochs=5,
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
            probe=nn.Linear(model.embed_dim, 10),
            loss=nn.CrossEntropyLoss(),
            metrics={
                "top1": torchmetrics.classification.MulticlassAccuracy(10),
                "top5": torchmetrics.classification.MulticlassAccuracy(10, top_k=5),
            },
            optimizer={"type": "AdamW", "lr": 0.03, "weight_decay": 1e-6},
        ),
        spt.callbacks.OnlineKNN(
            name="knn_probe",
            input="embedding",
            target="label",
            queue_length=10000,
            metrics={"top1": torchmetrics.classification.MulticlassAccuracy(10)},
            input_dim=model.embed_dim,
            k=20,
            num_classes=10,
            distance_metric="cosine",
        ),
        HeldOutProbeLoss(),
        RepresentationStats(limit=1000),
        checkpoint_callback,
        pl.pytorch.callbacks.LearningRateMonitor(logging_interval="step"),
        MetricPrinter(),
        TrainTimer(config.batch_size),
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
        results_volume.commit()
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


@app.function(image=image, timeout=3600, cpu=4)
def verify_remote() -> dict[str, float]:
    import sys

    sys.path.insert(0, "/opt/stable-pretraining")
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
    strict_optimizer = torch.optim.AdamW(strict_deep.parameters(), lr=4e-4, weight_decay=0.05)
    tuned_optimizer = torch.optim.AdamW(tuned_deep.parameters(), lr=4e-4, weight_decay=5e-4)
    assert strict_optimizer.param_groups[0]["weight_decay"] == 0.05
    assert tuned_optimizer.param_groups[0]["weight_decay"] == 5e-4
    return {
        "upstream_loss": float(upstream[0].detach()),
        "vn_loss": float(vn[0].detach()),
        "deep_projector_parameters": float(sum(p.numel() for p in strict_deep.projector.parameters())),
        "identical_initialization": 1.0,
    }


@app.function(image=image, timeout=600, cpu=2, secrets=[wandb_secret])
def verify_wandb() -> dict[str, str]:
    """Verify the Modal secret and W&B destination without allocating a GPU."""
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


@app.function(
    image=image,
    gpu="A100",
    cpu=16,
    memory=65536,
    timeout=24 * 3600,
    secrets=[wandb_secret],
    volumes={"/data": data_volume, "/results": results_volume},
)
def train_chunk(config_dict: dict) -> dict[str, float]:
    import sys

    sys.path.insert(0, "/opt/stable-pretraining")
    return _run(RunConfig(**config_dict))


@app.local_entrypoint()
def main(
    phase: Literal["microbench", "microbench320", "screen", "promote", "sentinel", "single"] = "microbench",
    seed: int = 0,
    target_epoch: int = 40,
    smoke: bool = False,
    verify_only: bool = False,
    verify_wandb_only: bool = False,
    objective: Literal["sigreg", "nakedvn_avgfree"] = "nakedvn_avgfree",
    lr: float = 4e-4,
    weight_decay: float = 5e-4,
    selected_vn_lr: float = 4e-4,
    selected_sigreg_lr: float = 4e-4,
    selected_batch_size: int = 128,
) -> None:
    verify_vendored_upstream()
    verification = verify_remote.remote()
    print("[VERIFIED] " + json.dumps(verification, sort_keys=True), flush=True)
    if verify_wandb_only:
        logging_verification = verify_wandb.remote()
        print("[WANDB_VERIFIED] " + json.dumps(logging_verification, sort_keys=True), flush=True)
        return
    if verify_only:
        return

    def config(profile, obj, run_seed, target, run_lr, wd, precision="16-mixed", batch_size=128):
        objective_tag = "vn" if obj == "nakedvn_avgfree" else "sigreg"
        stable_tag = f"imagenette-{objective_tag}-lr{run_lr:g}_s{run_seed}"
        if profile.startswith("microbench") or profile.startswith("sentinel"):
            stable_tag = f"{profile}_s{run_seed}"
        return RunConfig(
            run_tag=stable_tag, profile=profile, objective=obj,
            seed=run_seed, total_epochs=120, target_epoch=1 if smoke else target,
            lr=run_lr, weight_decay=wd, precision=precision,
            batch_size=batch_size, num_workers=8,
        )

    if phase == "microbench":
        configs = [
            config(f"microbench-gpu-{arm}-b{batch}", obj, 0, 3, 4e-4, wd, batch_size=batch)
            for batch in (128, 192, 256)
            for arm, obj, wd in (
                ("vn", "nakedvn_avgfree", 5e-4),
                ("sigreg", "sigreg", 0.05),
            )
        ]
    elif phase == "microbench320":
        configs = [
            config(f"microbench-gpu-{arm}-b320", obj, 0, 2, 4e-4, wd, batch_size=320)
            for arm, obj, wd in (
                ("vn", "nakedvn_avgfree", 5e-4),
                ("sigreg", "sigreg", 0.05),
            )
        ]
    elif phase == "screen":
        configs = [
            config(f"screen-vn-lr{run_lr:g}", "nakedvn_avgfree", 0, 40, run_lr, 5e-4, batch_size=selected_batch_size)
            for run_lr in (2e-4, 4e-4, 6e-4, 8e-4)
        ] + [
            config(f"screen-sigreg-lr{run_lr:g}", "sigreg", 0, 40, run_lr, 0.05, batch_size=selected_batch_size)
            for run_lr in (1e-4, 4e-4, 1e-3, 3e-3)
        ]
    elif phase == "promote":
        configs = [
            config(f"promote-{arm}", obj, run_seed, 120, run_lr, wd, batch_size=selected_batch_size)
            for run_seed in (0, 1, 2)
            for arm, obj, run_lr, wd in (
                ("vn", "nakedvn_avgfree", selected_vn_lr, 5e-4),
                ("sigreg", "sigreg", selected_sigreg_lr, 0.05),
            )
        ]
    elif phase == "sentinel":
        configs = [config("sentinel-vn-fp32", "nakedvn_avgfree", 0, 120, selected_vn_lr, 5e-4, "32-true")]
    else:
        configs = [config(f"single-{objective}", objective, seed, target_epoch, lr, weight_decay)]
    print("[GRID] " + json.dumps([asdict(c) for c in configs], sort_keys=True), flush=True)
    for result in train_chunk.map([asdict(config) for config in configs], order_outputs=False):
        print("[ARM_FINAL] " + json.dumps(result, sort_keys=True), flush=True)
    print(f"[FINAL] phase={phase} arms={len(configs)}", flush=True)
