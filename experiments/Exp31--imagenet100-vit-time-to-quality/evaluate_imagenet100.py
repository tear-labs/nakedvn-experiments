"""Frozen IN-100 ridge + cosine kNN-20 trajectory probe for Exp31 checkpoints.

Single checkpoint:
  python evaluate_imagenet100.py --arm sigreg --checkpoint .../epoch-019.ckpt \
      --run-tag in100-sigreg-lr0.001_s0 --lr 1e-3

Batch over milestone checkpoints (run_tag/arm/lr derived from directory names):
  python evaluate_imagenet100.py --checkpoint-root $WHITEJEPA_RESULTS_MOUNT/exp31-imagenet100 \
      [--only-run in100-vn] [--only-epoch 19 --only-epoch 79]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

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

SEED = 31001
KNN_K = 20


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_backbone(path: Path):
    import timm

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = timm.create_model(
        "vit_small_patch16_224", num_classes=0, dynamic_img_size=True,
        drop_path_rate=0.1,
    )
    prefix = "model.backbone."
    state = {
        key[len(prefix):]: value
        for key, value in checkpoint["state_dict"].items()
        if key.startswith(prefix)
    }
    model.load_state_dict(state, strict=True)
    return checkpoint, model.eval()


def imagenet100_loaders(batch_size: int, num_workers: int):
    from datasets import load_dataset
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    dataset = load_dataset(
        "parquet", data_files=imagenet100_data_files(), cache_dir=imagenet100_cache_dir()
    )
    assert_cardinality(len(dataset["train"]), len(dataset["validation"]))
    transform = transforms.Compose([
        transforms.Lambda(lambda image: image.convert("RGB")),
        transforms.Resize((256, 256)),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        ),
    ])

    class Wrapped(Dataset):
        def __init__(self, split):
            self.data = dataset[split]

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            row = self.data[index]
            return transform(row["image"]), int(row["label"])

    kwargs = dict(batch_size=batch_size, num_workers=num_workers, shuffle=False, pin_memory=True)
    return DataLoader(Wrapped("train"), **kwargs), DataLoader(Wrapped("validation"), **kwargs)


@torch.inference_mode()
def encode(model, loader, split, device):
    features, labels = [], []
    for index, (images, target) in enumerate(loader):
        features.append(model(images.to(device, non_blocking=True)).float())
        labels.append(target.long().to(device))
        if index % 50 == 0:
            print(f"[ENCODE] split={split} batches={index + 1}/{len(loader)}", flush=True)
    return torch.cat(features), torch.cat(labels)


def stratified_split(labels):
    generator = torch.Generator().manual_seed(SEED)
    fit, tune = [], []
    for label in range(NUM_CLASSES):
        indices = torch.where(labels == label)[0].cpu()
        indices = indices[torch.randperm(len(indices), generator=generator)]
        tune_count = round(0.2 * len(indices))
        tune.extend(indices[:tune_count].tolist())
        fit.extend(indices[tune_count:].tolist())
    return torch.tensor(fit, device=labels.device), torch.tensor(tune, device=labels.device)


def ridge_fit(x, y, regularization):
    x_mean = x.mean(0, keepdim=True)
    centered_x = x - x_mean
    targets = F.one_hot(y, NUM_CLASSES).float()
    target_mean = targets.mean(0, keepdim=True)
    centered_y = targets - target_mean
    gram = centered_x.T @ centered_x
    gram.diagonal().add_(regularization)
    weights = torch.linalg.solve(gram, centered_x.T @ centered_y)
    return weights, target_mean - x_mean @ weights


def ridge_score(model, x, y):
    weights, bias = model
    return float(((x @ weights + bias).argmax(1) == y).float().mean())


def select_and_test_ridge(train_x, train_y, validation_x, validation_y):
    fit_indices, tune_indices = stratified_split(train_y)
    candidates = []
    for normalized in (False, True):
        fit_x = F.normalize(train_x[fit_indices], dim=1) if normalized else train_x[fit_indices]
        tune_x = F.normalize(train_x[tune_indices], dim=1) if normalized else train_x[tune_indices]
        for regularization in (
            1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1,
            1.0, 10.0, 100.0, 1000.0,
        ):
            model = ridge_fit(fit_x, train_y[fit_indices], regularization)
            candidates.append({
                "normalized": normalized,
                "regularization": regularization,
                "tune_top1": ridge_score(model, tune_x, train_y[tune_indices]),
            })
    selected = max(
        candidates,
        key=lambda row: (row["tune_top1"], row["normalized"], -row["regularization"]),
    )
    all_x = F.normalize(train_x, dim=1) if selected["normalized"] else train_x
    test_x = F.normalize(validation_x, dim=1) if selected["normalized"] else validation_x
    model = ridge_fit(all_x, train_y, selected["regularization"])
    return selected, ridge_score(model, test_x, validation_y), len(tune_indices)


@torch.inference_mode()
def knn20_top1(train_x, train_y, validation_x, validation_y, chunk=1024):
    """Parameter-free cosine kNN: uniform vote over the fixed 20 neighbors."""
    bank = F.normalize(train_x, dim=1)
    correct = 0
    for start in range(0, len(validation_x), chunk):
        queries = F.normalize(validation_x[start:start + chunk], dim=1)
        similarity = queries @ bank.T
        _, indices = similarity.topk(KNN_K, dim=1)
        votes = torch.zeros(len(queries), NUM_CLASSES, device=train_x.device)
        votes.scatter_add_(
            1, train_y[indices], torch.ones_like(indices, dtype=votes.dtype)
        )
        correct += int((votes.argmax(1) == validation_y[start:start + chunk]).sum())
    return correct / len(validation_y)


def representation_metrics(features):
    centered = features - features.mean(0, keepdim=True)
    singular_values = torch.linalg.svdvals(centered.double()).float()
    probabilities = singular_values / singular_values.sum()
    rankme = float(
        torch.exp(-(probabilities * probabilities.clamp_min(1e-12).log()).sum())
    )
    std = centered.std(0)
    return {
        "rankme": rankme,
        "mean_dim_std": float(std.mean()),
        "min_dim_std": float(std.min()),
        "mean_feature_norm": float(features.norm(dim=1).mean()),
    }


def evaluate_checkpoint(checkpoint_path: Path, arm: str, run_tag: str, lr: float, args, loaders) -> None:
    device = torch.device(args.device)
    checkpoint, model = load_backbone(checkpoint_path)
    model = model.to(device)
    train_loader, validation_loader = loaders
    print(f"[RUN] arm={arm} run={run_tag} epoch={checkpoint['epoch']}", flush=True)
    train_x, train_y = encode(model, train_loader, "train", device)
    validation_x, validation_y = encode(model, validation_loader, "validation", device)
    selected, validation_top1, tune_examples = select_and_test_ridge(
        train_x, train_y, validation_x, validation_y
    )
    knn_top1 = knn20_top1(train_x, train_y, validation_x, validation_y)
    payload = {
        "arm": arm,
        "run_tag": run_tag,
        "lr": lr,
        "dataset_revision": IMAGENET100_REVISION,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_sha256": sha256(checkpoint_path),
        "train_examples": len(train_y),
        "tune_examples": tune_examples,
        "validation_examples": len(validation_y),
        "ridge_normalized": selected["normalized"],
        "ridge_regularization": selected["regularization"],
        "ridge_tune_top1": selected["tune_top1"],
        "ridge_validation_top1": validation_top1,
        "knn_k": KNN_K,
        "knn_metric": "cosine",
        "knn_validation_top1": knn_top1,
        **representation_metrics(train_x),
    }
    print("[IMAGENET100_RIDGE] " + json.dumps(payload, sort_keys=True), flush=True)
    del model, train_x, train_y, validation_x, validation_y
    if device.type == "cuda":
        torch.cuda.empty_cache()


def arm_of(run_tag: str) -> str:
    return "nakedvn_avgfree" if "-vn-" in run_tag else "sigreg"


def lr_of(run_tag: str) -> float:
    match = re.search(r"-lr([0-9.e+-]+)_s\d+$", run_tag)
    if not match:
        raise ValueError(f"cannot parse lr from run tag {run_tag!r}")
    return float(match.group(1))


def batch_checkpoints(root: Path, only_runs: list[str], only_epochs: list[int]):
    for run_dir in sorted(root.iterdir()):
        if not run_dir.is_dir() or not run_dir.name.startswith("in100-"):
            continue
        if only_runs and not any(token in run_dir.name for token in only_runs):
            continue
        # Upstream spt.Manager re-homes periodic checkpoints under
        # spt-cache/runs/<stamp>/<hash>/checkpoints/epoch-epoch=NNN.ckpt, so
        # search recursively; a restart creates a second stamped dir, so keep
        # the newest file per epoch.
        by_epoch: dict[int, Path] = {}
        for checkpoint_path in run_dir.glob("**/checkpoints/epoch-*.ckpt"):
            match = re.search(r"(\d+)$", checkpoint_path.stem)
            if not match:
                continue
            epoch = int(match.group(1))
            current = by_epoch.get(epoch)
            if current is None or checkpoint_path.stat().st_mtime > current.stat().st_mtime:
                by_epoch[epoch] = checkpoint_path
        for epoch, checkpoint_path in sorted(by_epoch.items()):
            if only_epochs and epoch not in only_epochs:
                continue
            yield checkpoint_path, run_dir.name, epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("nakedvn_avgfree", "sigreg"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--run-tag")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--checkpoint-root", type=Path, help="batch mode over run dirs")
    parser.add_argument("--only-run", action="append", default=[], help="substring filter")
    parser.add_argument("--only-epoch", action="append", type=int, default=[])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    torch.set_num_threads(8)

    loaders = imagenet100_loaders(args.batch_size, args.num_workers)
    if args.checkpoint_root:
        for checkpoint_path, run_tag, _epoch in batch_checkpoints(
            args.checkpoint_root, args.only_run, args.only_epoch
        ):
            evaluate_checkpoint(
                checkpoint_path, arm_of(run_tag), run_tag, lr_of(run_tag), args, loaders
            )
    else:
        if not (args.checkpoint and args.arm and args.run_tag and args.lr is not None):
            parser.error("single mode needs --checkpoint --arm --run-tag --lr")
        evaluate_checkpoint(args.checkpoint, args.arm, args.run_tag, args.lr, args, loaders)


if __name__ == "__main__":
    main()
