#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
domain="${1:?usage: $0 imagenette|cifar100}"
if [[ "$domain" != "imagenette" && "$domain" != "cifar100" ]]; then
  echo "domain must be imagenette or cifar100" >&2
  exit 2
fi
uv run python budget_guard.py --cap 50 --reserve 2 --run eval_promoted_frozen
export WHITEJEPA_APP="paper-exp19-eval_promoted_${domain}_epoch120"
uv run modal run --detach evaluate_remote.py --domain "$domain" --all-seeds \
  --vn-lr 0.0008 --sigreg-lr 0.001 \
  | tee "logs/_launch_eval_promoted_${domain}.out"
