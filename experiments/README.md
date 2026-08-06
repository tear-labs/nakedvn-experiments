# Experiments

Each folder is a standalone experiment iteration. Nothing here is a library:
an experiment owns its code, its protocol, and the committed CSVs that are the
record of what it measured.

| file | purpose |
|---|---|
| `experiment.py` | the experiment itself — a [Modal](https://modal.com) app (RunPod for Exp31) |
| `collect_results.py` | parses `logs/` into `runs/` CSVs and regenerates `RESULTS.md` |
| `analyze.py` | step-by-step analysis of this iteration's logs |
| `README.md` | protocol, launch commands, options |
| `RESULTS.md` | generated result tables |
| `COMMIT.txt` | the internal-repo commit the recorded results came from |
| `runs/` | committed per-run and summary CSVs — the evidence layer |
| `imports/` | immutable snapshots of a parent experiment's CSVs, with provenance and SHA-256 |
| `logs/` | raw logs; **not published** (kept in the internal repo) |

Design notes (`notes.md`) and raw logs are intentionally not published. The
scientific caveats they discuss — censoring, failed runs, gate decisions — are
stated in each folder's `RESULTS.md` and in the article itself.

## Cross-experiment table

`registry.yaml` lists the published experiments with their domain, status, and
primary metric. `collect_all.py` reads each registered `runs/summary_by_arm.csv`
and regenerates the aggregate tables — it never parses logs and never launches
anything:

```bash
uv run python experiments/collect_all.py   # -> summary.csv, summary.md
```

`Exp29--sigreg-distribution-audit` and `Exp30--measured-2d-geometry` are not in
the registry: they are inference-only re-evaluations of Exp1 checkpoints and
report a different set of columns. Their results live in their own `RESULTS.md`.

## Which experiments carry the article's claims

`Exp1`, `Exp19`, `Exp31`, `Exp29`, `Exp30`, `Exp3`, `Exp5`, `Exp9`, and `Exp13`
produce the figures and tables (see the root README for the figure map).
`Exp2`, `Exp6`, and `Exp10` are published as provenance: they are the
predecessors and gate parents the shipped folders reference — `Exp13`'s
`check_parent_gate.py` reads Exp10's summary, and `Exp9/imports/` is snapshotted
from Exp6.
