#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
bash prepare_upstream.sh
mkdir -p logs runs

EPOCHS="${EPOCHS:-40}"
BATCH="${BATCH:-512}"
PROBE_EP="${PROBE_EP:-100}"
CKPT_PROBE_EP="${CKPT_PROBE_EP:-25}"
SEEDS="${SEEDS:-0 1}"
ARMS="${ARMS:-avgfree_proj_lr1e2 avgfree_proj_lr3e3 sigreg_backbone_lr3e3 sigreg_backbone_lr1e2}"
TAG_PREFIX="${TAG_PREFIX:-}"

want_arm() {
  [[ " ${ARMS} " == *" $1 "* ]]
}

launch() {
  local tag="${TAG_PREFIX}$1"
  local seed="$2"
  local objective="$3"
  local lr="$4"
  local entropy_weight="$5"
  local loss_substrate="$6"
  local eval_substrate="$7"
  local projector_depth="$8"
  local bstat_lambda="$9"
  local norm_var_weight="${10}"
  local eval_feature_norm="${11}"
  local app="paper-exp36-${tag//_/-}"
  local session="paper_exp36_${tag}"
  local cmd

  if [ -s "runs/${tag}.csv" ]; then
    echo "[skip] ${tag} already has parsed results"
    return 0
  fi
  if tmux has-session -t "${session}" 2>/dev/null; then
    echo "[skip] ${session} already exists"
    return 0
  fi

  printf -v cmd '%q ' \
    env "WHITEJEPA_APP=${app}" uv run modal run --detach --name "${app}" \
    upstream/lejepa/scripts/cifar10_loss_swap.py::main \
    --run-tag "${tag}" --objective "${objective}" --lr "${lr}" \
    --seed "${seed}" --epochs "${EPOCHS}" --batch-size "${BATCH}" \
    --eval-every 20 --probe-epochs "${PROBE_EP}" \
    --checkpoint-probe-epochs "${CKPT_PROBE_EP}" --warmup-epochs 4 \
    --loss-substrate "${loss_substrate}" --eval-substrate "${eval_substrate}" \
    --projector-depth "${projector_depth}" --bstat-lambda "${bstat_lambda}" \
    --bstat-num-slices 1000 --entropy-weight "${entropy_weight}" \
    --norm-var-weight "${norm_var_weight}" --eval-feature-norm "${eval_feature_norm}"
  cmd="cd $(printf '%q' "$PWD") && ${cmd} 2>&1 | tee logs/_launch_${tag}.out"
  tmux new-session -d -s "${session}" "${cmd}"
  echo "[launch] ${session} -> ${app}"
}

# 2x2 swapped cells. Objective hyperparameters travel with the objective
# (avgfree: H=1.0; sigreg: lambda=0.02); only LR is gated per cell because LR
# is substrate-coupled. entropy_weight on sigreg arms and bstat_lambda on
# avgfree arms are inert (logged defaults). Backbone-substrate arms use
# projector_depth 0 to match the imported Exp32 controls; projector arms use
# depth 2 to match the sigreg control. Keep projector_dim at the 512 default
# so the VN entropy denominator log(min(shape)) is substrate-invariant.
for seed in ${SEEDS}; do
  if want_arm avgfree_proj_lr1e2; then
    launch "avgfree_proj_lr1e2_h1_s${seed}" "${seed}" nakedvn_avgfree 1e-2 1.0 projector backbone 2 0.05 0.0 raw
  fi
  if want_arm avgfree_proj_lr3e3; then
    launch "avgfree_proj_lr3e3_h1_s${seed}" "${seed}" nakedvn_avgfree 3e-3 1.0 projector backbone 2 0.05 0.0 raw
  fi
  if want_arm sigreg_backbone_lr3e3; then
    launch "sigreg_backbone_lr3e3_lam002_s${seed}" "${seed}" sigreg 3e-3 0.5 backbone backbone 0 0.02 0.0 raw
  fi
done

# LR sentinel for the head-free sigreg cell: seed 0 only.
if want_arm sigreg_backbone_lr1e2; then
  launch "sigreg_backbone_lr1e2_lam002_s0" 0 sigreg 1e-2 0.5 backbone backbone 0 0.02 0.0 raw
fi

echo "Launched Exp36 projector-buffer 2x2 runs for seeds: ${SEEDS}; arms: ${ARMS}"
