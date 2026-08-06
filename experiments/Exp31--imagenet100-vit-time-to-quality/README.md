# Exp31 — ImageNet-100 ViT-S time-to-quality scale-up (RunPod)

One research question: **does the NakedVN time-to-quality advantage over
SIGReg persist at 13.4× the data (ImageNet-100) on the same pinned LeJEPA
protocol?** Plus a bounded DDP demo: a distributed-correct VN loss that
all-reduces the 512×512 projector covariance, verified equivalent to the
single-GPU Gram loss and timed against SIGReg's existing DDP path.

Protocol invariants (inherited from Exp19, unchanged): ViT-S/16, two 224px
global + six 96px local crops with GPU-side kornia augmentation, LeJEPA's
2048→2048→512 MLP projector, AdamW (VN wd 5e-4 / SIGReg wd 0.05), 16-mixed,
pinned upstream stable-pretraining `7830274c`. Dataset: `clane9/imagenet-100`
pinned parquet revision (126,689 train / 5,000 val, non-gated), hard
cardinality asserts everywhere (`data_imagenet100.py`).

Execution platform: **RunPod on-demand** (not Modal), one 2×GPU pod, one arm
per GPU (`runpod_matrix.sh` gpushard). Hard budget cap **$150** enforced by
`budget_guard.py` (`--cap 150`); every phase reserves before any pod exists.

## Phase order

```bash
# local, once — code sanity before any rental
uv run python verify_provenance.py
uv run --with pytest pytest test_vn_distributed.py test_logging.py -q

# P0 — provision + prewarm + smoke   (reserve $3)
uv run python provision_pod.py price
uv run python provision_pod.py deploy            # A100-80 preferred, H100 fallback
uv run python provision_pod.py status --pod-id <ID>   # -> POD_IP / POD_PORT
POD_IP=... POD_PORT=... ./run_phase.sh setup 0   # setup reserves nothing
POD_IP=... POD_PORT=... ./run_phase.sh prewarm 3
POD_IP=... POD_PORT=... ./run_phase.sh smoke 0

# P1 — microbench + utilization gate (reserve $4)
POD_IP=... POD_PORT=... ./run_phase.sh microbench 4
POD_IP=... POD_PORT=... ./fetch_results.sh
uv run python check_gate.py                      # -> runs/selected_batch.txt

# P2 — LR screen, 3 LRs x 2 objectives x 20 epochs (reserve $20)
POD_IP=... POD_PORT=... ./run_phase.sh screen 20 <batch>
POD_IP=... POD_PORT=... ./run_phase.sh evals 0 --only-epoch 19
POD_IP=... POD_PORT=... ./fetch_results.sh
# record the LR decision in notes.md AND runs/selected_lrs.json

# P3 — promote, 2 arms x seeds 0-2 x 80 epochs (reserve $76 after $/epoch recalibration)
POD_IP=... POD_PORT=... ./run_phase.sh promote 76 <batch> <vn_lr> <sigreg_lr>
POD_IP=... POD_PORT=... ./run_phase.sh evals 0
POD_IP=... POD_PORT=... ./run_phase.sh evals_c100 0
POD_IP=... POD_PORT=... ./fetch_results.sh

# P4 — DDP demo (reserve $5)
POD_IP=... POD_PORT=... ./run_phase.sh ddp 5
POD_IP=... POD_PORT=... ./fetch_results.sh
uv run python provision_pod.py terminate --pod-id <ID>
```

The DDP harness uses batch 32/rank for the Gram-vs-covariance equivalence
check and batch 320/rank for timing. Keeping these separate avoids a cubic
5,120×5,120 Gram eigendecomposition while preserving the predeclared
batch-320 timing comparison. The recorded Exp31 DDP attempt predates this fix
and failed the NCCL watchdog; it is reported as unaccepted and was not rerun.

Screen seed 0 continues into promote on the same 80-epoch cosine horizon
(identical run tag → checkpoint resume + same W&B run), so the promote wave
only trains 20→80 for seed 0.

## Gates and predeclarations

- Utilization gate: `check_gate.py` requires ≥40% mean GPU utilization and no
  collapse for **both** objectives at a **common** batch size (candidates 256,
  320) before the screen launches. If it fails: predeclared fallbacks are more
  DataLoader workers, then a one-time 256px re-encoded cache applied to both
  arms; if both arms still fail, stop and record.
- Time-to-quality ladders, LR-selection rule, DDP acceptance thresholds, and
  the budget cut order are predeclared in `notes.md` (written before promote).
- The screen decision is committed as `runs/selected_lrs.json`
  (`{"nakedvn_avgfree": <lr>, "sigreg": <lr>}`); the collector only pairs
  promoted arms through that file.

## Collection

`fetch_results.sh` rsyncs `logs/` back and runs `collect_results.py`, which
writes `runs/` CSVs (learning curves, timing with resume reconstruction,
frozen trajectories, threshold crossings, paired speedups, milestones,
`summary_by_arm.csv`, `ddp_demo.csv`) and regenerates `RESULTS.md`. Commit
`runs/`, `RESULTS.md`, `COMMIT.txt`, and `notes.md` after each phase.
Uncrossed thresholds retain their observed right-censor epoch and GPU time;
paired speedups stay blank unless both arms cross, and aggregate GPU-hour
lower bounds include censor times rather than silently dropping those seeds.

## Operational discipline

Monitor per repo rules: watch the first 15 minutes live (`[DATASET]` counts,
first `[TIMING]`, `nvidia-smi`), then W&B (project `whitejepa`, group
`paper-exp31-imagenet100`) every 2–4 hours; fetch logs after every wave. Pods
die: checkpoints save every 10 epochs and `last.ckpt` resumes with the same
`--run-config`; `collect_results.py` stitches timing across restarts. Record
every rental (pod id, $/h, start/stop) in `notes.md`; terminate pods idle
longer than an hour (`provision_pod.py terminate`, which refuses pods it did
not create).
