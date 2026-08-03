# Results

Measured 2D geometry from the same held-out view for all six final checkpoints.

| arm | n | PCA-2 explained variance | class separation ↑ | held-out 1-NN ↑ |
|---|---:|---:|---:|---:|
| SIGReg | 3 | 0.1276 ± 0.0014 | 0.2060 ± 0.0034 | 0.6631 ± 0.0061 |
| VN | 3 | 0.0877 ± 0.0022 | 0.1385 ± 0.0032 | 0.7266 ± 0.0064 |

PCA axes are fitted independently per checkpoint because separately trained
feature bases are identifiable only up to rotation. Labels are used only for
post-hoc coloring and diagnostics, never to fit either projection.
