#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
uv run python check_gate.py
SELECTED_BATCH_SIZE="$(tail -n 1 runs/selected_batch.txt)"
uv run python budget_guard.py --cap 50 --reserve 14 --run screen_seed0
export WHITEJEPA_APP="paper-exp19-screen_seed0_b${SELECTED_BATCH_SIZE}"
uv run modal run --detach experiment.py --phase screen --selected-batch-size "$SELECTED_BATCH_SIZE" | tee logs/_launch_screen_seed0.out
