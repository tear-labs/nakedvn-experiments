#!/usr/bin/env bash
# Pull logs (and optionally final checkpoints) back from the pod, then collect.
# Usage: POD_IP=... POD_PORT=... ./fetch_results.sh [--with-checkpoints]
set -euo pipefail
cd "$(dirname "$0")"

: "${POD_IP:?set POD_IP}"
: "${POD_PORT:?set POD_PORT}"
REMOTE="root@$POD_IP"
DEST="/workspace/whitejepa/Exp31"

rsync -rzlt --no-owner --no-group -e "ssh -p $POD_PORT -o StrictHostKeyChecking=accept-new" \
  "$REMOTE:$DEST/logs/" logs/
if [ "${1:-}" = "--with-checkpoints" ]; then
  mkdir -p checkpoints_fetched
  rsync -rzlt --no-owner --no-group -e "ssh -p $POD_PORT -o StrictHostKeyChecking=accept-new" \
    --include='*/' --include='last.ckpt' --exclude='*' \
    "$REMOTE:/workspace/results/exp31-imagenet100/" checkpoints_fetched/
fi
uv run python collect_results.py
echo "collected -> runs/ and RESULTS.md"
