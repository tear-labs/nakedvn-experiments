#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
bash prepare_upstream.sh
mkdir -p logs runs

# Contingency arms. Launch only when the pre-registered trigger in notes.md
# fires; do not run these as part of the default grid.
#
#   lam005 : both sigreg-backbone LRs collapse at the epoch-19 checkpoint
#            (eff_rank < 5 or p100 < 0.60). lambda=0.02 was tuned with the
#            projector, so a head-free failure needs a lambda sentinel before
#            concluding "SIGReg fails head-free".
#   proj3  : avgfree-projector moves C100 probe by >= 2pp vs the backbone
#            control -> depth-3 dose-response check. Set PROJ3_LR to the
#            winning avgfree-projector LR first.
#   sigproj1e2 : audit caveat closure — the Exp32 SIGReg-projector control's
#            LR sweep (Exp8) never tried the winner's lr 1e-2. Run tuned
#            SIGReg (projector/backbone, depth 2, lambda=0.02) at lr 1e-2,
#            seeds 0+1, so the headline comparison is LR-matched both ways.
ARMS="${ARMS:-}"
PROJ3_LR="${PROJ3_LR:-1e-2}"

if [[ -z "${ARMS}" ]]; then
  echo "No sentinel requested. Use ARMS=\"lam005\" and/or ARMS=\"proj3\" (with PROJ3_LR) once a trigger fires."
  exit 0
fi

launch() {
  local tag="$1"
  local seed="$2"
  local objective="$3"
  local lr="$4"
  local entropy_weight="$5"
  local loss_substrate="$6"
  local eval_substrate="$7"
  local projector_depth="$8"
  local bstat_lambda="$9"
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
    --seed "${seed}" --epochs 40 --batch-size 512 \
    --eval-every 20 --probe-epochs 100 \
    --checkpoint-probe-epochs 25 --warmup-epochs 4 \
    --loss-substrate "${loss_substrate}" --eval-substrate "${eval_substrate}" \
    --projector-depth "${projector_depth}" --bstat-lambda "${bstat_lambda}" \
    --bstat-num-slices 1000 --entropy-weight "${entropy_weight}" \
    --norm-var-weight 0.0 --eval-feature-norm raw
  cmd="cd $(printf '%q' "$PWD") && ${cmd} 2>&1 | tee logs/_launch_${tag}.out"
  tmux new-session -d -s "${session}" "${cmd}"
  echo "[launch] ${session} -> ${app}"
}

if [[ " ${ARMS} " == *" lam005 "* ]]; then
  launch "sigreg_backbone_lr3e3_lam005_s0" 0 sigreg 3e-3 0.5 backbone backbone 0 0.05
fi
if [[ " ${ARMS} " == *" proj3 "* ]]; then
  lr_tag="${PROJ3_LR/e-/e}"
  launch "avgfree_proj3_lr${lr_tag}_h1_s0" 0 nakedvn_avgfree "${PROJ3_LR}" 1.0 projector backbone 3 0.05
fi
if [[ " ${ARMS} " == *" sigproj1e2 "* ]]; then
  launch "sigreg_proj_lr1e2_lam002_s0" 0 sigreg 1e-2 0.5 projector backbone 2 0.02
  launch "sigreg_proj_lr1e2_lam002_s1" 1 sigreg 1e-2 0.5 projector backbone 2 0.02
fi
