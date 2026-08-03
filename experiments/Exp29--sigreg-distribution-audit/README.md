# Exp29 — SIGReg distribution audit

Inference-only audit of the three final VN and three stable-SIGReg Exp1
checkpoints. It evaluates both the exact sliced Epps–Pulley SIGReg statistic and
normalized VN entropy on one identical held-out multi-crop sample.

No training controls are rerun.

```bash
WHITEJEPA_APP=paper-exp29-sigreg-audit-$(git rev-parse --short HEAD) \
  modal run --detach experiments/Exp29--sigreg-distribution-audit/experiment.py \
  | tee experiments/Exp29--sigreg-distribution-audit/logs/audit.log

python3 experiments/Exp29--sigreg-distribution-audit/collect_results.py
python3 experiments/Exp29--sigreg-distribution-audit/analyze.py
uv run python experiments/Exp29--sigreg-distribution-audit/test_sigreg_math.py
```

The audit uses an A10G, 1,024 fixed CIFAR-10 test examples, the original
two-global/six-local augmentation recipe, 1,000 fixed slices, and the original
17-point Epps–Pulley integration grid.
