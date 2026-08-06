#!/usr/bin/env bash
# Local phase launcher: reserves budget FIRST, then prints the exact remote
# commands. Requires POD_IP and POD_PORT env vars (from provision_pod.py status).
#
# Usage: ./run_phase.sh <phase> <reserve_usd> [phase args...]
#   e.g. ./run_phase.sh microbench 4
#        ./run_phase.sh promote 76 320 8e-4 1e-3
set -euo pipefail
cd "$(dirname "$0")"

PHASE="${1:?phase}"; RESERVE="${2:?reserve dollars}"; shift 2
uv run python budget_guard.py --cap 150 --reserve "$RESERVE" --run "$PHASE"

: "${POD_IP:?set POD_IP (see provision_pod.py status)}"
: "${POD_PORT:?set POD_PORT}"
REMOTE="root@$POD_IP"
DEST="/workspace/whitejepa/Exp31"

echo "== sync code =="
rsync -rzlt --no-owner --no-group --exclude logs/ --exclude runs/ --exclude __pycache__/ --exclude .hf-cache/ \
  -e "ssh -p $POD_PORT -o StrictHostKeyChecking=accept-new" ./ "$REMOTE:$DEST/"

echo "== launch (detached tmux on pod) =="
ssh -p "$POD_PORT" -o StrictHostKeyChecking=accept-new "$REMOTE" \
  "cd $DEST && tmux new-session -d -s exp31-$PHASE \"bash runpod_matrix.sh $PHASE $*; echo PHASE_EXIT=\\\$?\" && tmux ls"
echo "launched: tmux session exp31-$PHASE on $REMOTE (attach: ssh -p $POD_PORT $REMOTE -t 'tmux attach -t exp31-$PHASE')"
