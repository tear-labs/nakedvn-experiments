#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs runs
for objective in sigreg alignonly vn; do
  uv run python experiment.py --stage smoke --objective "${objective}" --lr 1e-3 | tee "logs/smoke_${objective}.log"
done
uv run python collect_results.py

