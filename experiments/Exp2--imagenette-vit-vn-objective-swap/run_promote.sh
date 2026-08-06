#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
: "${SELECTED_VN_LR:?set SELECTED_VN_LR after frozen epoch-40 selection}"
: "${SELECTED_SIGREG_LR:?set SELECTED_SIGREG_LR after frozen epoch-40 selection}"
uv run python budget_guard.py --cap 50 --reserve 34 --run promote_selected
export WHITEJEPA_APP="paper-exp2-promote_selected"
uv run modal run --detach experiment.py --phase promote --selected-vn-lr "$SELECTED_VN_LR" --selected-sigreg-lr "$SELECTED_SIGREG_LR" | tee logs/_launch_promote_selected.out
