#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
SEEDS="${SEEDS:-2 3 4}" bash run_seed_gate.sh
