#!/usr/bin/env bash
# Stage the built article + PDF under the /__naked-vn/ path and deploy the
# Worker route. Requires `npx wrangler login` (once) and a fresh build:
#   uv run --extra story python article/scripts/build_site.py
#   uv run --with playwright --with pypdf --extra story python article/scripts/build_pdf.py
set -euo pipefail
cd "$(dirname "$0")"

test -f ../index.html && test -f ../dist/naked-vn.pdf

rm -rf public
mkdir -p public/__naked-vn
cp ../index.html public/__naked-vn/index.html
cp -r ../assets public/__naked-vn/assets
cp -r ../data public/__naked-vn/data
cp ../dist/naked-vn.pdf public/__naked-vn/naked-vn.pdf

npx -y wrangler@latest deploy

echo
echo "check: curl -s https://research.tearlabs.ai/__naked-vn/ | grep citation_"
