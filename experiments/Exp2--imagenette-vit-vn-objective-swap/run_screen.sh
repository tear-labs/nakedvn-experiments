#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
uv run python check_gate.py
uv run python budget_guard.py --cap 50 --reserve 14 --run screen_seed0
export WHITEJEPA_APP="paper-exp2-screen_seed0"
uv run modal run --detach experiment.py --phase screen | tee logs/_launch_screen_seed0.out
