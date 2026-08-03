#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
script_path="$PWD/$(basename "$0")"

if [[ "${1:-}" == "__cell" ]]; then
  app_name="$2"
  run_tag="$3"
  lr="$4"
  bstat_lambda="$5"
  warmup="$6"
  seed="$7"
  export WHITEJEPA_APP="$app_name"
  code_commit="$(git rev-parse HEAD)"
  set -o pipefail
  printf '[LAUNCH] code_commit=%s app=%s run=%s\n' \
    "$code_commit" "$app_name" "$run_tag" | tee "logs/${run_tag}.log"
  uv run modal run --detach experiment.py --phase single \
    --run-tag "$run_tag" --objective sigreg --epochs 120 --seed "$seed" \
    --lr "$lr" --bstat-lambda "$bstat_lambda" --warmup-epochs "$warmup" \
    2>&1 | tee -a "logs/${run_tag}.log"
  exit "${PIPESTATUS[0]}"
fi

if [[ "$#" -ne 3 ]]; then
  echo "usage: $0 SIG_LR SIG_LAMBDA SIG_WARMUP" >&2
  exit 2
fi

for seed in 0 1 2; do
  run_tag="backup_sigreg_lr${1}_lam${2}_w${3}_s${seed}"
  app_name="paper-${run_tag//./p}-$(git rev-parse --short HEAD)"
  session_name="exp51-${run_tag//./p}"
  if [[ -e "logs/${run_tag}.log" ]]; then
    echo "refusing to overwrite logs/${run_tag}.log" >&2
    exit 1
  fi
  printf -v command '%q ' "$script_path" __cell \
    "$app_name" "$run_tag" "$1" "$2" "$3" "$seed"
  if [[ "${WHITEJEPA_LAUNCH_DRY_RUN:-0}" == "1" ]]; then
    echo "$command"
  else
    tmux new-session -d -s "$session_name" "$command"
    echo "launched $session_name ($app_name)"
  fi
done
