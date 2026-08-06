# Exp2: Imagenette ViT VN Objective Swap

> **Published for provenance only.** This arm was blocked on GPU utilization and
> superseded by `Exp19--imagenette-vit-gpu-pipeline`, which carries the Imagenette
> evidence used in the article. The `runs/` CSVs here are empty stubs apart from
> microbenchmark/profile data, and unlike Exp19 and Exp31 this folder ships
> **without** its vendored `upstream/stable-pretraining` tree (a different pinned
> commit, and nothing here can produce results from it). Recreate it from the
> commit and SHA-256 pins recorded at the top of `experiment.py` if you need it.

Conditional scale validation for Exp1. This vendors the exact pinned upstream
LeJEPA tree and Imagenette benchmark used by Exp44. SIGReg instantiates upstream
`LeJEPA` unchanged. NakedVN subclasses it and replaces only `_compute_loss`;
ViT-S/16, the upstream deep projector, two global plus six local views, loaders,
online readouts, and representation diagnostics remain shared.

Every arm logs to W&B project `whitejepa` by default using the Modal secret
`wandb`. `WANDB_PROJECT` and `WANDB_ENTITY` in that secret override the
destination. Checkpoint chunks reuse a deterministic run ID, so extending an arm
from epoch 40 to 120 appends to the same dashboard run. CSVLogger, tee'd raw logs,
and committed collector outputs remain enabled and authoritative.

The comparable held-out loss is `eval/linear_probe_loss` (cross-entropy on the
Imagenette validation split). `train/ssl_loss` and its objective components are
training diagnostics only: NakedVN and SIGReg have different raw objective scales
and must not be compared as a shared validation loss. W&B also receives online
linear-probe/kNN accuracy, LR, timing, GPU telemetry, RankMe, HSIC, and feature
standard-deviation diagnostics.

Verify W&B credentials without allocating a GPU:

```bash
WHITEJEPA_APP=paper-exp52-wandb-check uv run modal run experiment.py --verify-wandb-only
```

Do not launch the screen until Exp1 promotion shows at least 2x on two declared
frozen-ridge and two cosine-kNN thresholds with no final-quality regression.

```bash
uv run python verify_provenance.py
./run_microbench.sh
./fetch_results.sh
./run_screen.sh
./fetch_results.sh
SELECTED_VN_LR=<winner> SELECTED_SIGREG_LR=<winner> ./run_promote.sh
```

The launchers reserve against a hard $50 folder cap. Both microbenchmark arms
must have at least three NVIDIA samples, at least 40% mean utilization, and no
per-dimension-std collapse. Seed-zero screen winners resume their existing
checkpoint directories and W&B identities at epoch 120; they are not rerun.

The legacy FP32 sentinel is not part of this $50 plan and is not authorized for
launch. VN and SIGReg use separately tuned learning rates and weight decay
(5e-4 versus .05); the matched claim is architecture/data/projector/optimizer
family, not identical optimizer hyperparameters.

Run `evaluate_imagenette.py` on checkpoints at epochs 5, 10, 20, 40, 80,
and 120. Run `evaluate_cifar100.py` at epochs 40 and 120. Both use deterministic
frozen readouts with independent train-only hyperparameter selection.

Historical Modal app names, W&B tags, and checkpoint identifiers retain
`paper-exp52` so resumable runs do not fork after the repository cleanup.
