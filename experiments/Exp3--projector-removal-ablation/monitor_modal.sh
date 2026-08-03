#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p logs/_monitor

INTERVAL="${INTERVAL:-180}"
TIMEOUT="${TIMEOUT:-25}"
TAIL="${TAIL:-2000}"
MAX_POLLS="${MAX_POLLS:-240}"
SESSION="${SESSION:-paper_exp36_monitor}"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "Paper Exp36 monitor already running in tmux session ${SESSION}"
  echo "Summary: logs/_monitor/ongoing.md"
  exit 0
fi

tmux new-session -d -s "${SESSION}" \
  "cd '${PWD}' && uv run python monitor_modal.py --interval '${INTERVAL}' --timeout '${TIMEOUT}' --tail '${TAIL}' --max-polls '${MAX_POLLS}' >> logs/_monitor/stdout.log 2>&1"

tmux display-message -p -t "${SESSION}" "#{pane_pid}" > logs/_monitor/pid
echo "Paper Exp36 monitor started in tmux session ${SESSION} with shell pid $(cat logs/_monitor/pid)"
echo "Summary: logs/_monitor/ongoing.md"
