#!/usr/bin/env bash
# Public quick-tunnel for the dev server (Cloudflare, no account needed).
#
#   ./share.sh          # tunnels localhost:8000
#   ./share.sh 9000     # custom port
#
# Prints an https://*.trycloudflare.com URL anyone can open. The URL is
# random/unlisted, changes on every run, and dies when this process stops.
set -euo pipefail
PORT="${1:-8000}"
if ! curl -sf -o /dev/null --max-time 2 "http://localhost:${PORT}/"; then
  echo "nothing serving on :${PORT} — start it first: $(dirname "$0")/serve.sh ${PORT}" >&2
  exit 1
fi
exec cloudflared tunnel --url "http://localhost:${PORT}"
