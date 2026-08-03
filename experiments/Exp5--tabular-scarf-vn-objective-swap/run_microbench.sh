#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
run="microbench_vn_lr1e-3_b8192_s0"
uv run python budget_guard.py --cap 10 --reserve 0.5 --run "${run}"
export WHITEJEPA_APP="paper-exp5-${run}"
uv run modal run --detach experiment.py --stage microbench --objective vn --lr 1e-3 --seed 0 | tee "logs/_launch_${run}.out"
