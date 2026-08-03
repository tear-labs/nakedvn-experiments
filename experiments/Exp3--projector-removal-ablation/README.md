# Paper Exp3 - Projector Removal Ablation

This completed supporting ablation was originally paper Exp36. Historical
run tags and checkpoint namespaces retain that identifier. Its central result
is that the VN objective still trains without a projector, but the standard
MLP projector substantially improves both in-domain and transfer quality.

Legacy paper Exp32's 40ep apples-to-apples left one architectural confound: the SIGReg arm
trains its loss on a 2-layer projector head (`projector/backbone`) while
average-free NakedVN trains directly on the backbone (`backbone/backbone`).
Root Exp11-13 established the projector as a causal class-specialization
buffer. Exp33 (MLP readout), Exp35 (RMSNorm probe), Exp9 (entropy/local-crop/
low-pass), and Exp34 (norm control) all failed to close the 8.35pp C100 probe
gap. This iteration completes the 2x2
`{nakedvn_avgfree, sigreg} x {backbone, projector}` by running the two
never-run swapped cells; the two home cells are imported from committed Exp32
CSVs, not rerun.

## Protocol

- Pinned LeJEPA repo: `c293d291ca87cd4fddee9d3fffe4e914c7272052`.
- CIFAR-10 pretrain; CIFAR-10 and CIFAR-100 eval.
- ResNet-18, official 2 global `224` crops plus 6 local `98` crops.
- AdamW, batch `512`, warmup `4`, cosine decay, 40 epochs.
- Final eval uses full train data and `probe_epochs=100`; checkpoint evals use
  `train_cap=10000` and `probe_epochs=25`.
- Linear probe is `LayerNorm -> Linear`; MLP probe is
  `LayerNorm -> Linear(2048) -> GELU -> Dropout(0.1) -> Linear`.
- `projector_dim` stays at `512` (= backbone dim) so the VN entropy
  denominator `log(min(shape))` is substrate-invariant.

## Arms

New (this iteration; objective hyperparameters travel with the objective, only
LR is gated per swapped cell):

| arm | objective | loss/eval | depth | lr | H / lambda | seeds |
|-----|-----------|-----------|------:|---:|-----------:|-------|
| `avgfree_proj_lr1e2_h1` | `nakedvn_avgfree` | projector/backbone | 2 | `1e-2` | H `1.0` | `0 1` |
| `avgfree_proj_lr3e3_h1` | `nakedvn_avgfree` | projector/backbone | 2 | `3e-3` | H `1.0` | `0 1` |
| `sigreg_backbone_lr3e3_lam002` | `sigreg` | backbone/backbone | 0 | `3e-3` | lambda `0.02` | `0 1` |
| `sigreg_backbone_lr1e2_lam002` | `sigreg` | backbone/backbone | 0 | `1e-2` | lambda `0.02` | `0` |

Imported controls (committed CSVs; never rerun):

| arm | source | loss/eval | C100 probe | p100 |
|-----|--------|-----------|-----------:|-----:|
| `avgfree_lr1e2_h1` | Exp32 | backbone/backbone | `0.4263` | `0.8585` |
| `sigreg_lr3e3_lam002` | Exp32 | projector/backbone | `0.5098` | `0.8238` |
| `raw_eval_lr1e2_h1` | Exp34 | backbone/backbone | `0.4288` | `0.8582` |

Contingency arms live in `run_sentinels.sh` (lambda=0.05 head-free SIGReg;
depth-3 avgfree projector) with their pre-registered triggers.

## Run

```bash
cd experiments/Exp3--projector-removal-ablation
bash run_smoke.sh        # 2-epoch smoke of both swapped cells first
bash run_seed_gate.sh    # 7 detached 40ep Modal runs
bash monitor_modal.sh
bash fetch_results.sh
```

## Local Checks

```bash
uv run python -m py_compile experiment.py collect_results.py analyze.py monitor_modal.py
bash -n run_smoke.sh run_seed_gate.sh run_sentinels.sh fetch_results.sh monitor_modal.sh
uv run python collect_results.py   # must show the 3 imported control arms pre-launch
uv run python analyze.py
```

The unchanged controls are snapshotted under `imports/` with their original
commit and checksums; the collector never depends on mutable legacy paths.
