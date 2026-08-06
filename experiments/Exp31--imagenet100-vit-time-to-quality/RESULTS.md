# Exp31 Results — ImageNet-100 ViT-S time-to-quality

## Final frozen results (promoted arms)

Values are mean ± sample standard deviation at epoch 80.

| arm | n | IN-100 ridge | IN-100 kNN-20 | C100 ridge | C100 kNN | RankMe |
|---|---:|---:|---:|---:|---:|---:|
| nakedvn_avgfree | 3 | 0.6535 ± 0.0022 | 0.6572 ± 0.0007 | 0.4946 ± 0.0047 | 0.3362 ± 0.0102 | 248.4166 ± 0.9871 |
| sigreg | 3 | 0.5151 ± 0.0198 | 0.5333 ± 0.0213 | 0.4567 ± 0.0046 | 0.3485 ± 0.0071 | 163.4271 ± 15.1827 |

## Paired time-to-threshold speedups (SIGReg / VN)

A dash means at least one paired arm did not cross; the row remains right-censored and no speedup is imputed.

| metric | threshold | seed | epoch speedup | GPU-time speedup | end-to-end speedup | VN/SIG crossed |
|---|---:|---:|---:|---:|---:|---|
| knn20 | 0.3 | 0 | 2.00 | 1.91 | 1.91 | 1/1 |
| knn20 | 0.4 | 0 | 3.00 | 2.86 | 2.86 | 1/1 |
| knn20 | 0.5 | 0 | 3.00 | 2.85 | 2.85 | 1/1 |
| knn20 | 0.6 | 0 | - | - | - | 1/0 |
| ridge | 0.4 | 0 | 2.00 | 1.91 | 1.91 | 1/1 |
| ridge | 0.5 | 0 | 3.50 | 3.32 | 3.32 | 1/1 |
| ridge | 0.6 | 0 | - | - | - | 1/0 |
| ridge | 0.7 | 0 | - | - | - | 0/0 |
| knn20 | 0.3 | 1 | 2.00 | 1.91 | 1.91 | 1/1 |
| knn20 | 0.4 | 1 | 4.00 | 3.82 | 3.83 | 1/1 |
| knn20 | 0.5 | 1 | 3.50 | 3.33 | 3.34 | 1/1 |
| knn20 | 0.6 | 1 | - | - | - | 1/0 |
| ridge | 0.4 | 1 | 4.00 | 3.82 | 3.83 | 1/1 |
| ridge | 0.5 | 1 | - | - | - | 1/0 |
| ridge | 0.6 | 1 | - | - | - | 1/0 |
| ridge | 0.7 | 1 | - | - | - | 0/0 |
| knn20 | 0.3 | 2 | 2.00 | 1.87 | 1.87 | 1/1 |
| knn20 | 0.4 | 2 | 3.00 | 2.79 | 2.79 | 1/1 |
| knn20 | 0.5 | 2 | 2.50 | 2.36 | 2.36 | 1/1 |
| knn20 | 0.6 | 2 | - | - | - | 1/0 |
| ridge | 0.4 | 2 | 4.00 | 3.73 | 3.73 | 1/1 |
| ridge | 0.5 | 2 | 3.00 | 2.85 | 2.85 | 1/1 |
| ridge | 0.6 | 2 | - | - | - | 1/0 |
| ridge | 0.7 | 2 | - | - | - | 0/0 |

## Promotion milestones (mean over seeds)

| objective | epoch | n | IN-100 ridge | IN-100 kNN-20 | RankMe |
|---|---:|---:|---:|---:|---:|
| nakedvn_avgfree | 10 | 3 | 0.4016 | 0.4286 | 177.32 |
| sigreg | 10 | 3 | 0.2684 | 0.2623 | 127.25 |
| nakedvn_avgfree | 20 | 3 | 0.5070 | 0.5332 | 199.07 |
| sigreg | 20 | 3 | 0.3330 | 0.3378 | 117.62 |
| nakedvn_avgfree | 30 | 3 | 0.5635 | 0.5873 | 217.53 |
| sigreg | 30 | 3 | 0.3718 | 0.3827 | 115.94 |
| nakedvn_avgfree | 40 | 3 | 0.6037 | 0.6158 | 229.73 |
| sigreg | 40 | 3 | 0.4268 | 0.4444 | 131.73 |
| nakedvn_avgfree | 50 | 3 | 0.6284 | 0.6377 | 239.11 |
| sigreg | 50 | 3 | 0.4617 | 0.4821 | 143.38 |
| nakedvn_avgfree | 60 | 3 | 0.6448 | 0.6470 | 245.05 |
| sigreg | 60 | 3 | 0.4942 | 0.5172 | 155.81 |
| nakedvn_avgfree | 70 | 3 | 0.6526 | 0.6551 | 247.92 |
| sigreg | 70 | 3 | 0.5109 | 0.5337 | 162.20 |
| nakedvn_avgfree | 80 | 3 | 0.6535 | 0.6572 | 248.42 |
| sigreg | 80 | 3 | 0.5151 | 0.5333 | 163.43 |

## DDP demo (covariance all-reduce VN)

- not accepted: NCCL watchdog during full-batch Gram eigendecomposition (stage=equivalence)

