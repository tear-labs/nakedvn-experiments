#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
for split in 2 3; do
  for spec in alignonly:0.001 sigreg:0.003 vn:0.001; do
    objective="${spec%%:*}"; lr="${spec##*:}"; run="confirm_${objective}_split${split}"
    uv run python budget_guard.py --cap 8 --reserve 1.2 --run "$run"
    export WHITEJEPA_APP="paper-exp10-${run}"
    uv run modal run --detach experiment.py --stage screen --objective "$objective" --lr "$lr" --seed 0 --batch-size 64 --ucf-split "$split" | tee "logs/_launch_${run}.out"
  done
done
