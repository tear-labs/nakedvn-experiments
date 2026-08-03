#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
: "${SELECTED_VN_LR:=0.0008}"
: "${SELECTED_SIGREG_LR:=0.001}"
uv run python budget_guard.py --cap 50 --reserve 1 --run eval_winners_c100_epoch40
export WHITEJEPA_APP="paper-exp19-eval_winners_c100_epoch40"
uv run modal run --detach evaluate_remote.py --domain cifar100 \
  --vn-lr "$SELECTED_VN_LR" --sigreg-lr "$SELECTED_SIGREG_LR" \
  | tee logs/_launch_eval_winners.out
