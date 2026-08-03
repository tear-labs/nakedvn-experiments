# Exp9 — Speech Commands seed confirmation

Imports the selected Exp6 seed-zero cells with immutable provenance and runs only
seeds 1 and 2: alignment-only LR .003, SIGReg LR .001, and VN LR .003, all AdamW,
batch 256, 20 epochs. `run_confirm.sh` is detached and guarded by a hard $4 cap.

Pass: VN mean validation exceeds SIGReg by .02 and wins at least two seeds, exceeds
alignment-only by .05, does not collapse, and kNN is no more than .03 lower.
