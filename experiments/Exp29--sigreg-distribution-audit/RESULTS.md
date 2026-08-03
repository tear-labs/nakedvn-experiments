# Results

Inference-only cross-audit of the three final VN and three stable-SIGReg Exp1 checkpoints.
Both diagnostics are evaluated on the same 1,024 held-out examples, crops, and random slices.

| arm | n | exact SIGReg ↓ | VN entropy ↑ | VN effective rank ↑ | raw view variance ↓ | cosine disagreement ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SIGReg | 3 | 13.5939 ± 0.6415 | 0.5868 ± 0.0012 | 38.9 ± 0.3 | 0.2498 ± 0.0054 | 0.3573 ± 0.0008 |
| VN | 3 | 190.4313 ± 10.2797 | 0.9278 ± 0.0011 | 326.4 ± 2.3 | 1.9058 ± 0.0740 | 0.4385 ± 0.0009 |

The raw objectives have different scales and are not downstream validation losses.
See `runs/` for per-seed spectra, slice quantiles, characteristic-function curves, and checkpoint hashes.
