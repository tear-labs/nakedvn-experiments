#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
uv run python check_gate.py
for objective in sigreg alignonly vn; do
  for lr in 1e-3 3e-3; do
    run="screen_${objective}_lr${lr}_s0"
    uv run python budget_guard.py --cap 10 --reserve 1.5 --run "${run}"
    export WHITEJEPA_APP="paper-exp5-${run}"
    uv run modal run --detach experiment.py --stage screen --objective "${objective}" --lr "${lr}" --seed 0 | tee "logs/_launch_${run}.out"
  done
done
