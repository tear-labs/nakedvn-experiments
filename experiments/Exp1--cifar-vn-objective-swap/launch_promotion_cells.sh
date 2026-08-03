#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
script_path="$PWD/$(basename "$0")"

if [[ "${1:-}" == "__cell" ]]; then
  app_name="$2"
  run_tag="$3"
  objective="$4"
  lr="$5"
  bstat_lambda="$6"
  warmup="$7"
  seed="$8"
  export WHITEJEPA_APP="$app_name"
  code_commit="$(git rev-parse HEAD)"
  set -o pipefail
  printf '[LAUNCH] code_commit=%s app=%s run=%s\n' \
    "$code_commit" "$app_name" "$run_tag" | tee "logs/${run_tag}.log"
  uv run modal run --detach experiment.py --phase single \
    --run-tag "$run_tag" --objective "$objective" --epochs 120 \
    --seed "$seed" --lr "$lr" --bstat-lambda "$bstat_lambda" \
    --warmup-epochs "$warmup" \
    2>&1 | tee -a "logs/${run_tag}.log"
  exit "${PIPESTATUS[0]}"
fi

if [[ "$#" -ne 5 ]]; then
  echo "usage: $0 VN_LR VN_WARMUP SIG_LR SIG_LAMBDA SIG_WARMUP" >&2
  exit 2
fi

launch_cell() {
  local run_tag="$1" objective="$2" lr="$3" lam="$4" warmup="$5" seed="$6"
  local app_name="paper-${run_tag//./p}-$(git rev-parse --short HEAD)"
  local session_name="exp51-${run_tag//./p}"
  local command
  if [[ -e "logs/${run_tag}.log" ]]; then
    echo "refusing to overwrite logs/${run_tag}.log" >&2
    return 1
  fi
  printf -v command '%q ' "$script_path" __cell \
    "$app_name" "$run_tag" "$objective" "$lr" "$lam" "$warmup" "$seed"
  if [[ "${WHITEJEPA_LAUNCH_DRY_RUN:-0}" == "1" ]]; then
    echo "$command"
  else
    tmux new-session -d -s "$session_name" "$command"
    echo "launched $session_name ($app_name)"
  fi
}

for seed in 0 1 2; do
  launch_cell "promote_vn_lr${1}_w${2}_s${seed}" nakedvn_avgfree "$1" 0.05 "$2" "$seed"
  launch_cell \
    "promote_sigreg_lr${3}_lam${4}_w${5}_s${seed}" sigreg "$3" "$4" "$5" "$seed"
done
