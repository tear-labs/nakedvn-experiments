"""Exp31 DDP demo: VN covariance all-reduce equivalence + step-time overhead.

Run with: torchrun --nproc_per_node=2 ddp_demo.py [--batch-size 320]

Emits:
  [DDP_EQUIV]  loss agreement between 2-rank covariance all-reduce VN and the
               single-process full-batch Gram VN, fp32 and fp64.
  [DDP_TIMING] mean/p50 optimizer-step time for sigreg-ddp, vn-cov-ddp (both
               world 2), and vn-gram-1gpu (rank 0 only, same per-GPU batch).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from vn_distributed import covariance_vn_loss, gram_vn_loss, make_naked_vn_ddp_class  # noqa: E402

VIEWS = 8
DIM = 512


def log(rank: int, prefix: str, payload: dict) -> None:
    if rank == 0:
        print(prefix + " " + json.dumps(payload, sort_keys=True), flush=True)


def equivalence(rank: int, world: int, device: torch.device, batch: int) -> None:
    for dtype, label, tolerance in ((torch.float32, "fp32", 1e-5), (torch.float64, "fp64", 1e-9)):
        log(rank, "[DDP_STAGE]", {
            "stage": "equivalence",
            "precision": label,
            "batch_per_gpu": batch,
            "world_size": world,
        })
        torch.manual_seed(123)
        full = torch.randn(VIEWS, world * batch, DIM, device=device, dtype=dtype)
        local = full[:, rank * batch:(rank + 1) * batch]
        ddp_loss, _, _ = covariance_vn_loss(local, lamb=1.0, distributed=True)
        # Per-sample alignment means differ per rank; average them the way DDP
        # gradient averaging does before comparing against the full batch.
        mean_loss = ddp_loss.detach().clone()
        dist.all_reduce(mean_loss, op=dist.ReduceOp.AVG)
        reference_loss, _, _ = gram_vn_loss(full, lamb=1.0)
        abs_diff = float(abs(mean_loss - reference_loss))
        rel_diff = abs_diff / max(abs(float(reference_loss)), 1e-12)
        payload = {
            "precision": label,
            "world_size": world,
            "batch_per_gpu": batch,
            "views": VIEWS,
            "dim": DIM,
            "ddp_loss": float(mean_loss),
            "reference_loss": float(reference_loss),
            "abs_diff": abs_diff,
            "rel_diff": rel_diff,
            "pass": rel_diff < tolerance,
        }
        log(rank, "[DDP_EQUIV]", payload)
        if not payload["pass"]:
            raise SystemExit(f"DDP equivalence failed at {label}: rel_diff={rel_diff}")
        # Gradient sanity through the all-reduce.
        probe = local.detach().clone().requires_grad_(True)
        loss, _, _ = covariance_vn_loss(probe, lamb=1.0, distributed=True)
        loss.backward()
        assert torch.isfinite(probe.grad).all()


def build_model(objective: str):
    from stable_pretraining.methods.lejepa import LeJEPA

    if objective == "sigreg":
        model = LeJEPA("vit_small_patch16_224", lamb=0.02, n_slices=1024, n_points=17)
    else:
        model = make_naked_vn_ddp_class()("vit_small_patch16_224", lamb=1.0, n_slices=1024, n_points=17)
    return model


def timed_steps(model, batch: int, device: torch.device, warmup: int = 5, steps: int = 30) -> list[float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.05)
    torch.manual_seed(7)
    global_views = [torch.randn(batch, 3, 224, 224, device=device) for _ in range(2)]
    local_views = [torch.randn(batch, 3, 96, 96, device=device) for _ in range(6)]
    durations = []
    for step in range(warmup + steps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            output = model(global_views=global_views, local_views=local_views)
        output.loss.backward()
        optimizer.step()
        end.record()
        torch.cuda.synchronize()
        if step >= warmup:
            durations.append(start.elapsed_time(end))
    return durations


def timing(rank: int, world: int, device: torch.device, batch: int) -> None:
    from torch.nn.parallel import DistributedDataParallel

    for objective in ("sigreg", "nakedvn_cov"):
        torch.manual_seed(11)
        model = build_model(objective).to(device)
        wrapped = DistributedDataParallel(
            model, device_ids=[device.index], find_unused_parameters=True
        )
        durations = timed_steps(wrapped, batch, device)
        log(rank, "[DDP_TIMING]", {
            "objective": "sigreg-ddp" if objective == "sigreg" else "vn-cov-ddp",
            "world_size": world,
            "batch_per_gpu": batch,
            "mean_step_ms": statistics.mean(durations),
            "p50_step_ms": statistics.median(durations),
            "steps": len(durations),
        })
        del wrapped, model
        torch.cuda.empty_cache()
        dist.barrier()

    # Single-GPU Gram-path reference on rank 0 while rank 1 waits.
    if rank == 0:
        from experiment import _runtime_components

        LeJEPANakedVN = _runtime_components()[8]
        torch.manual_seed(11)
        model = LeJEPANakedVN("vit_small_patch16_224", lamb=1.0, n_slices=1024, n_points=17).to(device)
        durations = timed_steps(model, batch, device)
        log(rank, "[DDP_TIMING]", {
            "objective": "vn-gram-1gpu",
            "world_size": 1,
            "batch_per_gpu": batch,
            "mean_step_ms": statistics.mean(durations),
            "p50_step_ms": statistics.median(durations),
            "steps": len(durations),
        })
        del model
        torch.cuda.empty_cache()
    dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=320, help="per-GPU timing batch")
    parser.add_argument(
        "--equiv-batch-size",
        type=int,
        default=32,
        help=(
            "per-rank equivalence batch; kept separate because the reference "
            "Gram eigendecomposition scales cubically in 8*world*batch"
        ),
    )
    parser.add_argument("--skip-timing", action="store_true", help="equivalence only")
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")

    equivalence(rank, world, device, args.equiv_batch_size)
    if not args.skip_timing:
        timing(rank, world, device, args.batch_size)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
