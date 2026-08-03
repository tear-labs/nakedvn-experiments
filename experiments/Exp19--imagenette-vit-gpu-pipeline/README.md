# Exp19 — Imagenette ViT GPU pipeline qualification

Exp2's matched Imagenette ViT-S/16 objective swap was blocked because its
CPU-side eight-view augmentation pipeline left the A100 at 24--28% mean
utilization. Exp19 preserves the encoder, two-global/six-local crop recipe,
projector, objectives, optimizer family, validation readouts, dataset revision,
and pinned upstream implementation while moving stochastic multi-crop
augmentation to kornia on the GPU.

CPU workers now decode and resize one 256px source image. Two batched GPU chain
calls create the two 224px global and six 96px local views with the same crop
scales and photometric probabilities. DataLoaders use pinned memory and
prefetching; model inputs use channels-last storage.

First qualify common batch sizes 128, 192, and 256 for both objectives:

```bash
uv run python verify_provenance.py
./run_microbench.sh
./fetch_results.sh
uv run python check_gate.py
```

If those sizes have no common pass but batch 256 remains below 30 GiB, run the
final two-arm batch-320 qualification before ending the attempt:

```bash
./run_microbench320.sh
./fetch_results.sh
uv run python check_gate.py
```

`check_gate.py` writes the best common passing batch to
`runs/selected_batch.txt`. No screen is authorized unless both objectives reach
40% mean GPU utilization with non-collapsed backbone features. If the gate
passes:

```bash
./run_screen.sh
./fetch_results.sh
./run_eval_screen.sh
./fetch_results.sh
./run_identify_screen.sh
./fetch_results.sh
./run_eval_winners.sh
./fetch_results.sh
```

After all six promoted runs reach epoch 120, evaluate both final domains:

```bash
./run_eval_promoted.sh imagenette
./run_eval_promoted.sh cifar100
./fetch_results.sh
```

The folder hard cap remains `$50`; the six-arm qualification reserves `$6`
and the conditional batch-320 pair reserves `$2`.
W&B, folder-local raw logs, collectors, checkpointing, and all Exp2 frozen
readout requirements remain in force.
