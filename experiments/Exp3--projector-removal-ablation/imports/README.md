# Imported controls

These immutable CSV snapshots prevent unchanged controls from being rerun and
keep the active collector independent of the legacy directory layout.

| file | original source | commit | SHA-256 |
|---|---|---|---|
| `exp32_final_runs.csv` | `legacy/paper_experiments/Exp32--official-lejepa-40ep-apples/runs/final_runs.csv` | `4c6df4c` | `441d847b4df6f1725fd36fc1ebaf26d39bc1c16b5b9823c23a95bda36f8d0b76` |
| `exp34_final_runs.csv` | `legacy/paper_experiments/Exp34--avgfree-norm-geometry/runs/final_runs.csv` | `4c6df4c` | `8dd7d5c682620307e32d10775923fee947bf898f0e46e5505a60b42b73cb74cd` |

The collector selects only the predeclared control arms documented in the
experiment README and results. The snapshots must not be edited in place.
