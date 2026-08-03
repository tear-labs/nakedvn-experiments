#!/usr/bin/env bash
# Watch-mode dev server for the v3 article site.
#
#   ./serve.sh          # port 8000
#   ./serve.sh 9000     # custom port
#
# Rebuilds index.html on any edit under src/ and serves with no-store cache
# headers, so a plain browser refresh always shows your latest copy.
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --extra story python article/scripts/serve.py "${1:-8000}"
