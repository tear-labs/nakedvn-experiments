#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export WHITEJEPA_APP="${WHITEJEPA_APP:-paper-exp51-screen}"
uv run modal run --detach experiment.py --phase screen | tee logs/screen.log
