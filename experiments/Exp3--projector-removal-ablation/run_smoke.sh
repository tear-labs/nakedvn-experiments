#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
# 2-epoch smokes of the two swapped cells only, under smoke_ tags so their
# checkpoints and runs/ CSVs never collide with the real 40ep runs.
SEEDS="${SEEDS:-0}" \
ARMS="${ARMS:-avgfree_proj_lr1e2 sigreg_backbone_lr3e3}" \
TAG_PREFIX="smoke_" \
EPOCHS="${EPOCHS:-2}" PROBE_EP="${PROBE_EP:-2}" CKPT_PROBE_EP="${CKPT_PROBE_EP:-2}" \
bash run_seed_gate.sh
