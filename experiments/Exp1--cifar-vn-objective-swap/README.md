# Exp1: CIFAR VN Objective Swap

Completed paper-facing matched-loss-swap study. Both arms use the same CIFAR-10 data,
2 global + 6 local views, ResNet-18, two-layer 512-d projector, AdamW training,
and frozen backbone evaluation. The treatment changes only upstream SIGReg to
the average-free von Neumann (VN) objective; each objective receives its own
declared LR tuning. Historical run tags and checkpoint namespaces retain
`Exp51` so the recorded runs remain resumable and auditable.

## Phases

```bash
WHITEJEPA_APP=paper-exp51-microbench uv run modal run --detach experiment.py --phase microbench \
  | tee logs/microbench.log
WHITEJEPA_APP=paper-exp51-screen uv run modal run --detach experiment.py --phase screen \
  | tee logs/screen.log
./launch_warmup_cells.sh \
  <vn-winner-lr> <vn-runner-up-lr> \
  <sig-winner-lr> <sig-winner-lambda> \
  <sig-runner-up-lr> <sig-runner-up-lambda>
./launch_promotion_cells.sh \
  <vn-lr> <vn-warmup> <sig-lr> <sig-lambda> <sig-warmup>
./launch_sigreg_backup_cells.sh \
  <sig-runner-up-lr> <sig-runner-up-lambda> <sig-runner-up-warmup>
uv run python collect_results.py
```

The microbenchmark must precede the grid. Inspect `[TIMING] gpu_busy_fraction`;
do not launch the long phase if host augmentation leaves the A100 substantially
idle. Screens are 20 epochs at seed 0. Promotion is 120 epochs at seeds 0, 1,
and 2. Checkpoints are resumable and scoped by run tag.

The launchers run every cell as its own detached Modal app in a tmux session.
Warmup reuses the screen's four-epoch-warmup cells and runs only warmups 1 and
10 for the top two LR/lambda configurations per objective. Promotion starts
only after those results select one stable configuration per objective.
The SIGReg backup launcher is a stability contingency, not part of the primary
paired-speedup table; use it only if the selected long-run control destabilizes.

## Declared analysis

CIFAR-10 frozen ridge thresholds: 0.70, 0.75, 0.80, 0.85. Cosine kNN-20
thresholds: 0.65, 0.70, 0.75, 0.80. Report epochs, steps, images, GPU seconds,
training seconds, and end-to-end seconds. Uncrossed thresholds are right-censored.
CIFAR-100 uses a fixed 100-shot-per-class train subset at epochs 20, 60, 120.
Online probe is diagnostic only.

The collector reconstructs cumulative GPU and train time by summing unique
per-epoch records across checkpoint resumes. End-to-end time is reconstructed
from monotonic log-clock segments; its milestone timestamp is before that
milestone's frozen evaluation, so GPU/train time is the primary speed axis.
