#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PINNED_COMMIT="c293d291ca87cd4fddee9d3fffe4e914c7272052"
UPSTREAM_DIR="upstream/lejepa"

mkdir -p upstream logs runs

if [ ! -d "${UPSTREAM_DIR}/.git" ]; then
  git clone https://github.com/galilai-group/lejepa.git "${UPSTREAM_DIR}"
fi

git -C "${UPSTREAM_DIR}" fetch --quiet origin
git -C "${UPSTREAM_DIR}" checkout --quiet "${PINNED_COMMIT}"
git -C "${UPSTREAM_DIR}" reset --quiet --hard "${PINNED_COMMIT}"

cp experiment.py "${UPSTREAM_DIR}/scripts/cifar10_loss_swap.py"

echo "[prepare] upstream LeJEPA pinned at ${PINNED_COMMIT}"
echo "[prepare] installed scripts/cifar10_loss_swap.py from experiment.py"
