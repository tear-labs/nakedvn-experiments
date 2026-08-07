#!/usr/bin/env bash
# Stage the built article + PDF under the /naked-vn/ path and deploy the
# Worker route. Requires `CLOUDFLARE_API_TOKEN` (or `npx wrangler login`) and
# a fresh build:
#   uv run --extra story python article/scripts/build_site.py
#   uv run --with playwright --with pypdf --extra story python article/scripts/build_latex.py
# For a headless machine, pass an env file containing the API token:
#   ./article/deploy/deploy.sh --env-file /path/to/cloudflare.env
set -euo pipefail
cd "$(dirname "$0")"

test -f ../index.html && test -f ../dist/naked-vn.pdf

rm -rf public
mkdir -p public/naked-vn
cp ../index.html public/naked-vn/index.html
cp -r ../assets public/naked-vn/assets
cp -r ../data public/naked-vn/data
cp ../dist/naked-vn.pdf public/naked-vn/naked-vn.pdf

npx -y wrangler@latest deploy "$@"

echo
echo "check: curl -s https://research.tearlabs.ai/naked-vn/ | grep citation_"
