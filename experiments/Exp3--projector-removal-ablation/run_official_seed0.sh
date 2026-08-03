#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
SEEDS="${SEEDS:-0}" bash run_seed_gate.sh
