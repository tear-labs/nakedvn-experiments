# Exp13 — conditional 20-epoch UCF101 endpoint

Runs only if Exp10 passes. VN (LR .001) and SIGReg (LR .003) train from scratch
for 20 epochs on all three official splits using the validated decoded cache,
batch 64, matched MLP heads, AdamW, W&B, and a hard $20 cap. Report official
split mean/std; alignment-only is not rerun.
