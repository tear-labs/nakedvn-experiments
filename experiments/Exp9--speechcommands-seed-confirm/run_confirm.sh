#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
for seed in 1 2; do
  for spec in alignonly:0.003 sigreg:0.001 vn:0.003; do
    objective="${spec%%:*}"; lr="${spec##*:}"; run="confirm_${objective}_s${seed}"
    uv run python budget_guard.py --cap 4 --reserve 0.6 --run "$run"
    export WHITEJEPA_APP="paper-exp9-${run}"
    uv run modal run --detach experiment.py --stage screen --objective "$objective" --lr "$lr" --seed "$seed" | tee "logs/_launch_${run}.out"
  done
done
