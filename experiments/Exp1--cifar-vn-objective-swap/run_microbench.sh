#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export WHITEJEPA_APP="${WHITEJEPA_APP:-paper-exp51-microbench}"
uv run modal run --detach experiment.py --phase microbench | tee logs/microbench.log
