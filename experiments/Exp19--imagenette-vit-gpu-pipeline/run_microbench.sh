#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
uv run python budget_guard.py --cap 50 --reserve 6 --run microbench_gpu_batches
export WHITEJEPA_APP="paper-exp19-microbench_gpu_batches"
uv run modal run --detach experiment.py --phase microbench | tee logs/_launch_microbench.out
