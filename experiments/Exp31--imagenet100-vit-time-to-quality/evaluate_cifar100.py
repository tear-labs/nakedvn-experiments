"""Exp31 fixed 100-shot CIFAR-100 transfer audit at promote milestones."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data_imagenet100 import cifar100_cache_dir  # noqa: E402

SEED = 52100
NUM_CLASSES = 100
TRAIN_PER_CLASS = 100
TUNE_PER_CLASS = 20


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


def cifar100_loaders(batch_size: int):
    from datasets import load_dataset
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    dataset = load_dataset(
        "uoft-cs/cifar100", cache_dir=cifar100_cache_dir()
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

    labels = torch.tensor(dataset["train"]["fine_label"])
    generator = torch.Generator().manual_seed(SEED)
    selected = []
    for label in range(NUM_CLASSES):
        indices = torch.where(labels == label)[0]
        order = torch.randperm(len(indices), generator=generator)
        selected.extend(indices[order[:TRAIN_PER_CLASS]].tolist())

    class Wrapped(Dataset):
        def __init__(self, split, indices=None):
            self.data = dataset[split]
            self.indices = indices if indices is not None else range(len(self.data))

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, index):
            row = self.data[int(self.indices[index])]
            return transform(row["img"]), int(row["fine_label"])

    kwargs = dict(batch_size=batch_size, num_workers=4, shuffle=False)
    return DataLoader(Wrapped("train", selected), **kwargs), DataLoader(Wrapped("test"), **kwargs)


@torch.inference_mode()
def encode(model, loader, split, device):
    features, labels = [], []
    for index, (images, target) in enumerate(loader):
        features.append(model(images.to(device, non_blocking=True)).float().cpu())
        labels.append(target.long())
        if index % 50 == 0:
            print(f"[ENCODE] split={split} batches={index + 1}/{len(loader)}", flush=True)
    return torch.cat(features), torch.cat(labels)


def fit_tune_indices(labels):
    generator = torch.Generator().manual_seed(SEED + 1)
    fit, tune = [], []
    for label in range(NUM_CLASSES):
        indices = torch.where(labels == label)[0]
        order = indices[torch.randperm(len(indices), generator=generator)]
        tune.extend(order[:TUNE_PER_CLASS].tolist())
        fit.extend(order[TUNE_PER_CLASS:].tolist())
    return torch.tensor(fit), torch.tensor(tune)


@torch.inference_mode()
def neighbor_table(query, bank, max_k=200, batch_size=256):
    query, bank = F.normalize(query, dim=1), F.normalize(bank, dim=1)
    values, indices = [], []
    for start in range(0, len(query), batch_size):
        similarity = query[start:start + batch_size] @ bank.T
        chunk_values, chunk_indices = similarity.topk(max_k, dim=1)
        values.append(chunk_values); indices.append(chunk_indices)
    return torch.cat(values), torch.cat(indices)


def knn_candidates():
    rows = []
    for k in (1, 3, 5, 10, 20, 50, 100, 200):
        rows.append({"family": "uniform", "k": k})
    for k in (5, 10, 20, 50, 100, 200):
        for temperature in (0.01, 0.02, 0.05, 0.07, 0.1, 0.2, 0.5):
            rows.append({"family": "softmax", "k": k, "temperature": temperature})
    return rows


def score_knn(rows, similarities, indices, bank_labels, targets):
    neighbor_labels = bank_labels[indices]
    scores = []
    for row in rows:
        k = row["k"]
        if row["family"] == "uniform":
            weights = torch.ones_like(similarities[:, :k])
        else:
            weights = torch.softmax(similarities[:, :k] / row["temperature"], dim=1)
        votes = torch.zeros(len(targets), NUM_CLASSES)
        votes.scatter_add_(1, neighbor_labels[:, :k], weights)
        scores.append(float((votes.argmax(1) == targets).float().mean()))
    return scores


def select_and_test_knn(train_x, train_y, test_x, test_y, fit_indices, tune_indices):
    rows = knn_candidates()
    similarities, indices = neighbor_table(train_x[tune_indices], train_x[fit_indices])
    tune_scores = score_knn(rows, similarities, indices, train_y[fit_indices], train_y[tune_indices])
    selected_index = max(range(len(rows)), key=lambda i: (tune_scores[i], -rows[i]["k"]))
    selected = {**rows[selected_index], "tune_top1": tune_scores[selected_index]}
    similarities, indices = neighbor_table(test_x, train_x)
    test_top1 = score_knn([selected], similarities, indices, train_y, test_y)[0]
    return selected, test_top1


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


def select_and_test_ridge(train_x, train_y, test_x, test_y, fit_indices, tune_indices):
    candidates = []
    for normalized in (False, True):
        fit_x = F.normalize(train_x[fit_indices], dim=1) if normalized else train_x[fit_indices]
        tune_x = F.normalize(train_x[tune_indices], dim=1) if normalized else train_x[tune_indices]
        for regularization in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
            model = ridge_fit(fit_x, train_y[fit_indices], regularization)
            candidates.append({
                "normalized": normalized,
                "regularization": regularization,
                "tune_top1": ridge_score(model, tune_x, train_y[tune_indices]),
            })
    selected = max(candidates, key=lambda row: row["tune_top1"])
    all_x = F.normalize(train_x, dim=1) if selected["normalized"] else train_x
    evaluation_x = F.normalize(test_x, dim=1) if selected["normalized"] else test_x
    model = ridge_fit(all_x, train_y, selected["regularization"])
    return selected, ridge_score(model, evaluation_x, test_y)


def representation_metrics(features):
    centered = features - features.mean(0, keepdim=True)
    singular_values = torch.linalg.svdvals(centered.double()).float()
    probabilities = singular_values / singular_values.sum()
    rankme = float(torch.exp(-(probabilities * probabilities.clamp_min(1e-12).log()).sum()))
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
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    torch.set_num_threads(8)
    device = torch.device(args.device)

    checkpoint, model = load_backbone(args.checkpoint)
    model = model.to(device)
    train_loader, test_loader = cifar100_loaders(args.batch_size)
    print(f"[RUN] arm={args.arm} epoch={checkpoint['epoch']}", flush=True)
    train_x, train_y = encode(model, train_loader, "train", device)
    test_x, test_y = encode(model, test_loader, "test", device)
    fit_indices, tune_indices = fit_tune_indices(train_y)
    knn, knn_test = select_and_test_knn(
        train_x, train_y, test_x, test_y, fit_indices, tune_indices
    )
    ridge, ridge_test = select_and_test_ridge(
        train_x, train_y, test_x, test_y, fit_indices, tune_indices
    )
    payload = {
        "arm": args.arm,
        "run_tag": args.run_tag,
        "lr": args.lr,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_sha256": sha256(args.checkpoint),
        "train_examples": len(train_y),
        "tune_examples": len(tune_indices),
        "test_examples": len(test_y),
        "knn_metric": "cosine",
        "knn_family": knn["family"],
        "knn_k": knn["k"],
        "knn_temperature": knn.get("temperature"),
        "knn_tune_top1": knn["tune_top1"],
        "knn_test_top1": knn_test,
        "ridge_normalized": ridge["normalized"],
        "ridge_regularization": ridge["regularization"],
        "ridge_tune_top1": ridge["tune_top1"],
        "ridge_test_top1": ridge_test,
        **representation_metrics(train_x),
    }
    print("[C100_TRANSFER] " + json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
