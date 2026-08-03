# Exp30 — measured 2D geometry

Inference-only visualization of the three final VN and three stable-SIGReg
Exp1 checkpoints. It exports:

- a standardized random 2D marginal of raw projector outputs; and
- an exact two-component PCA of row-normalized frozen backbone features.

The same 1,024 held-out CIFAR-10 examples and realized augmented view are reused
for all six models. Labels are used only after inference for coloring and
rotation-invariant class-structure diagnostics.

```bash
WHITEJEPA_APP=paper-exp30-measured-2d-$(git rev-parse --short HEAD) \
  modal run --detach experiments/Exp30--measured-2d-geometry/experiment.py \
  | tee experiments/Exp30--measured-2d-geometry/logs/projection.log

python3 experiments/Exp30--measured-2d-geometry/collect_results.py
python3 experiments/Exp30--measured-2d-geometry/analyze.py
```

PCA is fitted independently per checkpoint because separately trained feature
bases are identifiable only up to rotation. The random projector directions
are fixed and reused; axes are standardized only for display.
