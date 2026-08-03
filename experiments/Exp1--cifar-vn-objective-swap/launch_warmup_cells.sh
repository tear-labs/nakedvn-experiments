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
  export WHITEJEPA_APP="$app_name"
  code_commit="$(git rev-parse HEAD)"
  set -o pipefail
  printf '[LAUNCH] code_commit=%s app=%s run=%s\n' \
    "$code_commit" "$app_name" "$run_tag" | tee "logs/${run_tag}.log"
  uv run modal run --detach experiment.py --phase single \
    --run-tag "$run_tag" --objective "$objective" --epochs 20 \
    --lr "$lr" --bstat-lambda "$bstat_lambda" --warmup-epochs "$warmup" \
    2>&1 | tee -a "logs/${run_tag}.log"
  exit "${PIPESTATUS[0]}"
fi

if [[ "$#" -ne 6 ]]; then
  echo "usage: $0 VN_LR_1 VN_LR_2 SIG_LR_1 SIG_LAMBDA_1 SIG_LR_2 SIG_LAMBDA_2" >&2
  exit 2
fi

vn_lrs=("$1" "$2")
sig_lrs=("$3" "$5")
sig_lambdas=("$4" "$6")

launch_cell() {
  local run_tag="$1" objective="$2" lr="$3" lam="$4" warmup="$5"
  local app_name session_name command
  app_name="paper-${run_tag//./p}-$(git rev-parse --short HEAD)"
  session_name="exp51-${run_tag//./p}"
  if [[ -e "logs/${run_tag}.log" ]]; then
    echo "refusing to overwrite logs/${run_tag}.log" >&2
    return 1
  fi
  printf -v command '%q ' "$script_path" __cell \
    "$app_name" "$run_tag" "$objective" "$lr" "$lam" "$warmup"
  tmux new-session -d -s "$session_name" "$command"
  echo "launched $session_name ($app_name)"
}

for lr in "${vn_lrs[@]}"; do
  for warmup in 1 10; do
    launch_cell "warmup_vn_lr${lr}_w${warmup}_s0" nakedvn_avgfree "$lr" 0.05 "$warmup"
  done
done
for index in 0 1; do
  for warmup in 1 10; do
    launch_cell \
      "warmup_sigreg_lr${sig_lrs[$index]}_lam${sig_lambdas[$index]}_w${warmup}_s0" \
      sigreg "${sig_lrs[$index]}" "${sig_lambdas[$index]}" "$warmup"
  done
done
