#!/usr/bin/env bash
# On-pod driver for Exp31. Runs FROM INSIDE the synced Exp31 folder on RunPod.
#
# Usage:
#   bash runpod_matrix.sh setup                 # install vendored upstream + wandb, verify
#   bash runpod_matrix.sh prewarm               # pull IN-100 + CIFAR-100 caches (once, serial)
#   bash runpod_matrix.sh smoke                 # 1-epoch pipeline check, both arms
#   bash runpod_matrix.sh microbench            # b256+b320 pairs, 3 epochs, for check_gate.py
#   bash runpod_matrix.sh screen [batch]        # 3 LRs x 2 objectives, 20 epochs
#   bash runpod_matrix.sh promote <batch> <vn_lr> <sigreg_lr> [target_epoch]
#   bash runpod_matrix.sh evals [extra args]    # frozen IN-100 milestones, sharded per GPU
#   bash runpod_matrix.sh evals_c100            # CIFAR-100 transfer on final checkpoints
#   bash runpod_matrix.sh ddp [batch]           # torchrun world-2 equivalence + timing demo
#
# One arm per GPU (gpushard), waves separated by `wait`. Logs append to
# logs/<run_tag>.log so resumed chunks accumulate into one file.
set -uo pipefail

# RunPod-injected env vars do not reach sshd sessions; source them if exposed.
[ -f /etc/rp_environment ] && . /etc/rp_environment 2>/dev/null || true
export PYTHONUNBUFFERED=1
export WHITEJEPA_RESULTS_MOUNT="${WHITEJEPA_RESULTS_MOUNT:-/workspace/results}"
export HF_HOME="${HF_HOME:-/workspace/hf}"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_STABLE_PRETRAINING="0.0.0+7830274"
mkdir -p "$WHITEJEPA_RESULTS_MOUNT" "$HF_HOME" logs
PY="${PY:-python}"
RESULTS_DIR="$WHITEJEPA_RESULTS_MOUNT/exp31-imagenet100"
NUM_GPUS=$(nvidia-smi -L | wc -l)

run_tag_of() { $PY -c 'import json,sys; print(json.loads(sys.argv[1])["run_tag"])' "$1"; }

gpushard() {  # gpushard <phase> [extra emit-grid args...]
  local phase="$1"; shift
  mapfile -t configs < <($PY experiment.py --emit-grid "$phase" "$@")
  if [ "${#configs[@]}" -eq 0 ]; then echo "no configs emitted for $phase"; exit 1; fi
  echo "=== [$(date -u +%H:%M:%S)] $phase: ${#configs[@]} arms on $NUM_GPUS GPUs ==="
  local i=0
  for cfg in "${configs[@]}"; do
    local tag; tag=$(run_tag_of "$cfg")
    local gpu=$((i % NUM_GPUS))
    echo "=== [$(date -u +%H:%M:%S)] START gpu=$gpu $tag ==="
    CUDA_VISIBLE_DEVICES=$gpu nohup $PY experiment.py --run-config "$cfg" >> "logs/${tag}.log" 2>&1 &
    i=$((i + 1))
    if (( i % NUM_GPUS == 0 )); then wait; fi
  done
  wait
  echo "=== [$(date -u +%H:%M:%S)] $phase DONE ==="
}

case "${1:-}" in
  setup)
    apt-get install -y -qq rsync tmux >/dev/null 2>&1 || true
    # Upstream needs DTensor (torch>=2.5); the image ships 2.4.0 and the host
    # driver is CUDA 12.8, so pin the newest cu128 build rather than latest.
    pip install -q torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
      --index-url https://download.pytorch.org/whl/cu128
    # Editable install: the vendored tree has no .git, so a regular wheel build
    # under setuptools-scm discovers no files and installs an empty package.
    pip install -e ./upstream/stable-pretraining 'wandb>=0.19,<1' | tail -5
    $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
    $PY experiment.py --verify | tee logs/_verify.log
    ;;
  prewarm)
    $PY prewarm_data.py 2>&1 | tee logs/_prewarm.log
    ;;
  smoke)
    gpushard smoke
    ;;
  microbench)
    gpushard microbench
    ;;
  screen)
    gpushard screen --selected-batch-size "${2:-320}"
    ;;
  promote)
    if [ $# -lt 4 ]; then echo "promote needs <batch> <vn_lr> <sigreg_lr>"; exit 1; fi
    gpushard promote --selected-batch-size "$2" --selected-vn-lr "$3" \
      --selected-sigreg-lr "$4" --target-epoch "${5:-80}"
    ;;
  evals)
    shift
    CUDA_VISIBLE_DEVICES=0 nohup $PY evaluate_imagenet100.py \
      --checkpoint-root "$RESULTS_DIR" --only-run in100-vn "$@" \
      >> logs/_eval_in100_vn.log 2>&1 &
    if [ "$NUM_GPUS" -ge 2 ]; then
      CUDA_VISIBLE_DEVICES=1 nohup $PY evaluate_imagenet100.py \
        --checkpoint-root "$RESULTS_DIR" --only-run in100-sigreg "$@" \
        >> logs/_eval_in100_sigreg.log 2>&1 &
    else
      CUDA_VISIBLE_DEVICES=0 nohup $PY evaluate_imagenet100.py \
        --checkpoint-root "$RESULTS_DIR" --only-run in100-sigreg "$@" \
        >> logs/_eval_in100_sigreg.log 2>&1
    fi
    wait
    echo "=== evals DONE ==="
    ;;
  evals_c100)
    i=0
    for run_dir in "$RESULTS_DIR"/in100-*/; do
      run=$(basename "$run_dir")
      last=$($PY -c '
import re, sys
from pathlib import Path
by_epoch = {}
for p in Path(sys.argv[1]).glob("**/checkpoints/epoch-*.ckpt"):
    m = re.search(r"(\d+)$", p.stem)
    if m:
        e = int(m.group(1))
        if e not in by_epoch or p.stat().st_mtime > by_epoch[e].stat().st_mtime:
            by_epoch[e] = p
print(by_epoch[max(by_epoch)] if by_epoch else "")
' "$run_dir")
      if [ -z "$last" ]; then echo "no checkpoints for $run, skipping"; continue; fi
      arm=$($PY -c 'import sys; print("nakedvn_avgfree" if "-vn-" in sys.argv[1] else "sigreg")' "$run")
      lr=$($PY -c 'import re,sys; print(re.search(r"-lr([0-9.e+-]+)_s\d+$", sys.argv[1]).group(1))' "$run")
      gpu=$((i % NUM_GPUS))
      echo "=== [$(date -u +%H:%M:%S)] C100 gpu=$gpu $run ($last) ==="
      CUDA_VISIBLE_DEVICES=$gpu nohup $PY evaluate_cifar100.py --arm "$arm" \
        --checkpoint "$last" --run-tag "$run" --lr "$lr" \
        >> "logs/_eval_c100_${run}.log" 2>&1 &
      i=$((i + 1))
      if (( i % NUM_GPUS == 0 )); then wait; fi
    done
    wait
    echo "=== evals_c100 DONE ==="
    ;;
  ddp)
    torchrun --nproc_per_node=2 ddp_demo.py --batch-size "${2:-320}" 2>&1 | tee logs/_ddp_demo.log
    ;;
  *)
    echo "unknown mode: ${1:-<none>} (see header for usage)"; exit 1
    ;;
esac
