#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
uv run python budget_guard.py --cap 50 --reserve 2 --run microbench_gpu_b320
export WHITEJEPA_APP="paper-exp19-microbench_gpu_b320"
uv run modal run --detach experiment.py --phase microbench320 | tee logs/_launch_microbench320.out
