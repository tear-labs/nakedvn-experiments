# NakedVN experiments

Experiment code and committed results behind the Tear Labs research note on the
**NakedVN objective** — pairwise view alignment plus a von Neumann entropy term
over normalized projector outputs, swapped in for SIGReg in a LeJEPA-style
self-supervised pipeline.

> Article: https://research.tearlabs.ai/__naked-vn/ (hidden path while in pre-release; see [TODO.md](TODO.md))

Licensed under Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
© Tear Labs Corp. — company-sponsored open research.

## What is here

Each folder under `experiments/` is a standalone experiment: its own
`experiment.py` (a [Modal](https://modal.com) app), collector, result tables,
and the committed per-run CSVs (`runs/`) that every number and figure in the
article is generated from.

| Folder | Article role |
|---|---|
| `Exp1--cifar-vn-objective-swap` | CIFAR-10 ResNet-18 head-to-head — Figures 3, 4, 5, 6 (ResNet-18 panel), 8b; headline speedups |
| `Exp3--projector-removal-ablation` | Projector-removal ablation (appendix numbers) |
| `Exp5--tabular-scarf-vn-objective-swap` | Table 1, CoverType (tabular/SCARF) |
| `Exp9--speechcommands-seed-confirm` | Table 1, Speech Commands (audio) |
| `Exp13--ucf101-20epoch` | Table 1, UCF101 (video) |
| `Exp19--imagenette-vit-gpu-pipeline` | Imagenette ViT-S — Figure 6 (ViT-S panel), +13.1 ridge headline |
| `Exp29--sigreg-distribution-audit` | Figure 8a — eigenspectra / effective-rank audit of Exp1 checkpoints |
| `Exp30--measured-2d-geometry` | Figure 7 — measured 2D PCA geometry of Exp1 checkpoints |
| `Exp31--imagenet100-vit-time-to-quality` | ImageNet-100 ViT-S scale-up — Figure 10; 65.35% vs 51.51% frozen ridge, 1.87–3.82× less GPU time |
| `Exp2`, `Exp6`, `Exp10` | Provenance only — the predecessors and gate parents the folders above reference (see [experiments/README.md](experiments/README.md)) |

`experiments/collect_all.py` regenerates the cross-experiment table
(`experiments/summary.csv` / `summary.md`) from the registered
`runs/summary_by_arm.csv` files:

```bash
uv run python experiments/collect_all.py
```

The objective implementations live in `Exp1/experiment.py`
(`_loss_nakedvn_avgfree`, `_normalized_vn_entropy`, `_loss_sigreg`) for images
and in each modality folder's `objectives.py` for tabular/audio/video.

`article/` holds the full source of the research note itself: the Markdown
copy, the interactive figures, and the build pipeline that regenerates
`article/data/results.json` directly from the committed CSVs under
`experiments/` (recording their SHA-256 digests, and failing if any headline
claim drifts from the raw data). See [article/README.md](article/README.md)
for build/serve instructions:

```bash
uv run --extra story python article/scripts/build_data.py   # CSVs -> results.json
uv run --extra story python article/scripts/build_site.py   # src/ -> index.html
uv run --extra story python article/scripts/test_site.py    # audit both
article/serve.sh                                            # dev server on :8000
```

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Training runs execute remotely on [Modal](https://modal.com) (the local
environment only launches and collects). You need:

- A Modal account (`uv run modal setup`).
- A Modal secret named `wandb` containing a `WANDB_API_KEY`
  (experiments log to Weights & Biases, project `whitejepa` by default;
  override with `WANDB_PROJECT` / `WANDB_ENTITY`).

Heavy training dependencies (torchvision, timm, datasets, …) are installed
inside the Modal images pinned in each `experiment.py` — the local environment
stays small.

Third-party code:

- **LeJEPA** (SIGReg reference implementation) is installed inside the Modal
  images from a pinned commit
  (`galilai-group/lejepa@c293d291ca87cd4fddee9d3fffe4e914c7272052`), and the
  same pin is declared in `pyproject.toml` for local tests.
  `Exp3/prepare_upstream.sh` clones the same pin when a local checkout is
  needed.
- **stable-pretraining** (MIT, rbalestr-lab) is vendored at
  `upstream/stable-pretraining/` inside both `Exp19--imagenette-vit-gpu-pipeline`
  and `Exp31--imagenet100-vit-time-to-quality`, each with its own LICENSE; the
  folder's `verify_provenance.py` pins the SHA-256 of the files the experiment
  depends on. `Exp2` pins a different upstream commit and ships without the
  vendored tree — it is provenance only and produced no results.
- **KaTeX 0.16.11** (MIT) is vendored at `article/assets/vendor/katex/` so the
  article renders math with no CDN requests, and the **Space Mono** and
  **Pixelify Sans** typefaces (SIL Open Font License) are vendored at
  `article/assets/vendor/fonts/`.

## Reproducing

Each folder's `README.md` documents its exact protocol and launch commands.
The general pattern, from the repository root:

```bash
cd experiments/Exp1--cifar-vn-objective-swap
WHITEJEPA_APP=<unique-app-name> uv run modal run --detach experiment.py --phase <phase> ...
uv run python collect_results.py   # parse logs/ into runs/ and RESULTS.md
```

Cheap local checks that need no GPU:

```bash
uv run pytest experiments/*/test_*.py
uv run python experiments/Exp19--imagenette-vit-gpu-pipeline/verify_provenance.py
```

## Citing

See [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button uses
it). The web article is the primary version; a PDF snapshot is submitted to
arXiv ([article/SUBMISSION.md](article/SUBMISSION.md) has the checklist and
the post-announcement steps for wiring in the arXiv ID).

```bibtex
@misc{stambler2026nakedvn,
  title       = {Naked Von Neumann: VN Entropy is Better and Faster for JEPA},
  author      = {Stambler, Lev},
  year        = {2026},
  month       = {July},
  institution = {Tear Labs},
  url         = {https://research.tearlabs.ai/__naked-vn/},
  note        = {arXiv ID pending}
}
```

## Caveats

- **Exp29 and Exp30 are inference-only re-evaluations of the Exp1
  checkpoints**, which live in a Modal volume produced by the Exp1 training
  runs. To rerun them from scratch, rerun Exp1 first.
- `COMMIT.txt` files and the `legacy/...` provenance paths in
  `Exp3/imports/README.md` refer to commits/paths of Tear Labs' internal
  research repository; they are kept as provenance for the committed CSVs.
- Gate scripts (`check_gate.py`, `check_parent_gate.py`, `budget_guard.py`)
  enforced sequencing against internal parent experiments that are not part of
  this release; skip them when rerunning from scratch. Imported parent data
  needed by the shipped experiments is snapshotted under each folder's
  `imports/` with provenance notes.
- The committed `runs/` CSVs are the record the article was built from; rerun
  collectors only after producing new logs, since collectors rewrite `runs/`
  from `logs/`.
