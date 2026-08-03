#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
uv run python budget_guard.py --cap 50 --reserve 2 --run eval_screen_epoch40
export WHITEJEPA_APP="paper-exp19-eval_screen_epoch40"
uv run modal run --detach evaluate_remote.py --domain imagenette | tee logs/_launch_eval_screen.out
