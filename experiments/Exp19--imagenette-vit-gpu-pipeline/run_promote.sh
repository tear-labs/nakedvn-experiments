#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
: "${SELECTED_VN_LR:?set SELECTED_VN_LR after frozen epoch-40 selection}"
: "${SELECTED_SIGREG_LR:?set SELECTED_SIGREG_LR after frozen epoch-40 selection}"
: "${SELECTED_BATCH_SIZE:=$(tail -n 1 runs/selected_batch.txt)}"
# The measured 40-epoch screen implies about $17 for the 640 remaining
# objective-epochs. Reserve $23, leaving $2 for the final frozen audits.
uv run python budget_guard.py --cap 50 --reserve 23 --run promote_selected
export WHITEJEPA_APP="paper-exp19-promote_selected_b${SELECTED_BATCH_SIZE}"
uv run modal run --detach experiment.py --phase promote --selected-vn-lr "$SELECTED_VN_LR" --selected-sigreg-lr "$SELECTED_SIGREG_LR" --selected-batch-size "$SELECTED_BATCH_SIZE" | tee logs/_launch_promote_selected.out
