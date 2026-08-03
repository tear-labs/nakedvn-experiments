"""Offline frozen-ridge trajectory probe for Exp19 Imagenette checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
REVISION = "823b9fdada70ebfa6486d411b6d9f2cb96cb9117"
SEED = 52001
NUM_CLASSES = 10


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


def imagenette_loaders(batch_size: int):
    from datasets import load_dataset
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    urls = {
        "train": f"hf://datasets/frgfm/imagenette@{REVISION}/160px/train/*.parquet",
        "validation": f"hf://datasets/frgfm/imagenette@{REVISION}/160px/validation/*.parquet",
    }
    dataset = load_dataset(
        "parquet", data_files=urls, cache_dir=str(HERE / ".hf-cache")
    )
    if len(dataset["train"]) != 9469 or len(dataset["validation"]) != 3925:
        raise RuntimeError(
            f"dataset cardinality drift: train={len(dataset['train'])}, "
            f"validation={len(dataset['validation'])}"
        )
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

    kwargs = dict(batch_size=batch_size, num_workers=4, shuffle=False)
    return DataLoader(Wrapped("train"), **kwargs), DataLoader(Wrapped("validation"), **kwargs)


@torch.inference_mode()
def encode(model, loader, split):
    features, labels = [], []
    for index, (images, target) in enumerate(loader):
        features.append(model(images).float())
        labels.append(target.long())
        if index % 50 == 0:
            print(f"[ENCODE] split={split} batches={index + 1}/{len(loader)}", flush=True)
    return torch.cat(features), torch.cat(labels)


def stratified_split(labels):
    generator = torch.Generator().manual_seed(SEED)
    fit, tune = [], []
    for label in range(NUM_CLASSES):
        indices = torch.where(labels == label)[0]
        indices = indices[torch.randperm(len(indices), generator=generator)]
        tune_count = round(0.2 * len(indices))
        tune.extend(indices[:tune_count].tolist())
        fit.extend(indices[tune_count:].tolist())
    return torch.tensor(fit), torch.tensor(tune)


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=("nakedvn_avgfree", "sigreg"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(8)

    checkpoint, model = load_backbone(args.checkpoint)
    train_loader, validation_loader = imagenette_loaders(args.batch_size)
    print(f"[RUN] arm={args.arm} epoch={checkpoint['epoch']}", flush=True)
    train_x, train_y = encode(model, train_loader, "train")
    validation_x, validation_y = encode(model, validation_loader, "validation")
    selected, validation_top1, tune_examples = select_and_test_ridge(
        train_x, train_y, validation_x, validation_y
    )
    payload = {
        "arm": args.arm,
        "run_tag": args.run_tag,
        "lr": args.lr,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_sha256": sha256(args.checkpoint),
        "train_examples": len(train_y),
        "tune_examples": tune_examples,
        "validation_examples": len(validation_y),
        "ridge_normalized": selected["normalized"],
        "ridge_regularization": selected["regularization"],
        "ridge_tune_top1": selected["tune_top1"],
        "ridge_validation_top1": validation_top1,
        **representation_metrics(train_x),
    }
    print("[IMAGENETTE_RIDGE] " + json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
