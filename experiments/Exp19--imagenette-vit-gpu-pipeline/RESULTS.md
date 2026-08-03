# Results

## Final three-seed frozen results

Values are mean ± sample standard deviation at epoch 120.

| arm | n | Imagenette ridge | C100 ridge | C100 cosine kNN | RankMe |
|---|---:|---:|---:|---:|---:|
| nakedvn_avgfree | 3 | 0.8619 ± 0.0018 | 0.3850 ± 0.0036 | 0.3250 ± 0.0015 | 227.7121 ± 1.2614 |
| sigreg | 3 | 0.7309 ± 0.0075 | 0.3152 ± 0.0075 | 0.2487 ± 0.0023 | 143.8307 ± 2.7187 |

## Per-checkpoint audit

| arm | run | LR | epoch | Imagenette ridge | C100 ridge | C100 cosine kNN |
|---|---|---:|---:|---:|---:|---:|
| nakedvn_avgfree | imagenette-vn-lr0.0002_s0 | 0.0002 | 39 | 0.7697 | - | - |
| nakedvn_avgfree | imagenette-vn-lr0.0006_s0 | 0.0006 | 39 | 0.8043 | - | - |
| nakedvn_avgfree | imagenette-vn-lr0.0004_s0 | 0.0004 | 39 | 0.7967 | - | - |
| nakedvn_avgfree | imagenette-vn-lr0.0008_s0 | 0.0008 | 39 | 0.8089 | 0.3526 | 0.2887 |
| nakedvn_avgfree | imagenette-vn-lr0.0008_s0 | 0.0008 | 119 | 0.8604 | 0.3812 | 0.3235 |
| nakedvn_avgfree | imagenette-vn-lr0.0008_s2 | 0.0008 | 119 | 0.8639 | 0.3884 | 0.3250 |
| nakedvn_avgfree | imagenette-vn-lr0.0008_s1 | 0.0008 | 119 | 0.8614 | 0.3855 | 0.3264 |
| sigreg | imagenette-sigreg-lr0.003_s0 | 0.0030 | 39 | 0.6099 | - | - |
| sigreg | imagenette-sigreg-lr0.001_s0 | 0.0010 | 39 | 0.6622 | 0.2635 | 0.2044 |
| sigreg | imagenette-sigreg-lr0.0001_s0 | 0.0001 | 39 | 0.5766 | - | - |
| sigreg | imagenette-sigreg-lr0.0004_s0 | 0.0004 | 39 | 0.6385 | - | - |
| sigreg | imagenette-sigreg-lr0.001_s0 | 0.0010 | 119 | 0.7394 | 0.3237 | 0.2499 |
| sigreg | imagenette-sigreg-lr0.001_s2 | 0.0010 | 119 | 0.7254 | 0.3122 | 0.2461 |
| sigreg | imagenette-sigreg-lr0.001_s1 | 0.0010 | 119 | 0.7279 | 0.3097 | 0.2502 |
