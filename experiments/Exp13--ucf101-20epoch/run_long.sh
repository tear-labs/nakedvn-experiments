#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs; uv run python check_parent_gate.py
for split in 1 2 3; do for spec in sigreg:0.003 vn:0.001; do objective="${spec%%:*}"; lr="${spec##*:}"; run="long_${objective}_split${split}"; uv run python budget_guard.py --cap 20 --reserve 3.3 --run "$run"; export WHITEJEPA_APP="paper-exp13-${run}"; uv run modal run --detach experiment.py --stage long --objective "$objective" --lr "$lr" --seed 0 --batch-size 64 --ucf-split "$split" | tee "logs/_launch_${run}.out"; done; done
