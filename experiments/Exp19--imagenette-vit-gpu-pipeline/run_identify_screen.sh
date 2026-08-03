#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
export WHITEJEPA_APP="paper-exp19-identify_screen_epoch40"
uv run modal run --detach evaluate_remote.py --domain imagenette --identify-only | tee logs/_launch_identify_screen.out
