# Exp10 — UCF101 official three-split confirmation

Imports the five-epoch split-one Exp7 result and runs the fixed arms on official
splits two and three: alignment-only LR .001, SIGReg LR .003, VN LR .001. It reuses
the complete decoded cache and verifies exact 13,320-video coverage, train/test
disjointness, and group-disjoint validation. Batch 64 already passed at 81.2% mean
GPU utilization. `run_confirm.sh` is detached and hard-capped at $8.

Pass: VN has at least .02 mean validation advantage, wins at least two official
splits, does not lower kNN, and does not collapse.
