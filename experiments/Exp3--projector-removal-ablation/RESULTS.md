# Paper Exp36 RESULTS - Projector-Buffer 2x2

Paper collector commit: `07b3743` (`COMMIT.txt`).

Primary read: does the loss substrate (projector vs backbone), not the objective, carry the C100 transfer gap?
Controls imported from committed Exp32/Exp34 CSVs (see `source_experiment`): avg-free backbone C100 probe `0.4263`, SIGReg projector C100 probe `0.5098` (gap 8.35pp).
MLP-probe columns exist only for new arms and the Exp34 sentinel; Exp33 references: avg-free C100 MLP `0.4743`, SIGReg C100 MLP `0.5318`.
Checkpoint rows (`[FROZEN-EVAL]`) are only compared with checkpoint rows; final rows (`[FINAL]`) are only compared with final rows.

## Arm Means

| arm_id | n | seeds | objective | loss/eval/norm | lr | ep | H | norm w | p100 lin | p100 MLP | kNN20 | C100 lin | C100 MLP | C100 kNN | eff-rank | norm eff-rank | norm std |
|--------|--:|-------|-----------|----------------|---:|---:|--:|-------:|---------:|---------:|------:|---------:|---------:|---------:|---------:|--------------:|---------:|
| `avgfree_proj3_lr1e2_h1` | 1 | 0 | nakedvn_avgfree | projector/backbone/raw | 0.01 | 40 | 1 | 0 | 0.9059+-0.0000 | 0.9138+-0.0000 | 0.8718+-0.0000 | 0.5852+-0.0000 | 0.6370+-0.0000 | 0.4971+-0.0000 | 144.3 | 148.4 | 1.0 |
| `avgfree_proj_lr1e2_h1` | 2 | 0,1 | nakedvn_avgfree | projector/backbone/raw | 0.01 | 40 | 1 | 0 | 0.9017+-0.0005 | 0.9129+-0.0013 | 0.8712+-0.0009 | 0.5825+-0.0032 | 0.6280+-0.0029 | 0.4879+-0.0019 | 143.8 | 148.4 | 1.0 |
| `avgfree_proj_lr3e3_h1` | 2 | 0,1 | nakedvn_avgfree | projector/backbone/raw | 0.003 | 40 | 1 | 0 | 0.8909+-0.0003 | 0.9022+-0.0004 | 0.8576+-0.0015 | 0.5632+-0.0024 | 0.6057+-0.0023 | 0.4577+-0.0024 | 103.7 | 111.4 | 2.2 |
| `avgfree_lr1e2_h1` | 2 | 0,1 | nakedvn_avgfree | backbone/backbone/- | 0.01 | 40 | 1 | 0 | 0.8585+-0.0002 | -+-0.0000 | 0.8315+-0.0014 | 0.4263+-0.0013 | -+-0.0000 | 0.3628+-0.0005 | 1.1 | 300.8 | 87.9 |
| `raw_eval_lr1e2_h1` | 2 | 0,1 | nakedvn_avgfree | backbone/backbone/raw | 0.01 | 40 | 1 | 0 | 0.8582+-0.0004 | 0.8665+-0.0022 | 0.8314+-0.0050 | 0.4288+-0.0008 | 0.4691+-0.0036 | 0.3567+-0.0040 | 107.7 | 304.2 | 256.3 |
| `sigreg_lr3e3_lam002` | 2 | 0,1 | sigreg | projector/backbone/- | 0.003 | 40 | 0.5 | 0 | 0.8238+-0.0025 | -+-0.0000 | 0.7861+-0.0014 | 0.5098+-0.0018 | -+-0.0000 | 0.3714+-0.0039 | 34.8 | 50.2 | 8.2 |
| `sigreg_proj_lr1e2_lam002` | 2 | 0,1 | sigreg | projector/backbone/raw | 0.01 | 40 | 0.5 | 0 | 0.8024+-0.0029 | 0.8212+-0.0046 | 0.7638+-0.0053 | 0.4981+-0.0054 | 0.5220+-0.0041 | 0.3676+-0.0008 | 2.5 | 57.1 | 27.3 |
| `smoke_avgfree_proj_lr1e2_h1` | 1 | 0 | nakedvn_avgfree | projector/backbone/raw | 0.01 | 2 | 1 | 0 | 0.6280+-0.0000 | 0.7066+-0.0000 | 0.6577+-0.0000 | 0.3056+-0.0000 | 0.3890+-0.0000 | 0.3344+-0.0000 | 44.7 | 45.9 | 1.2 |
| `sigreg_backbone_lr1e2_lam002` | 1 | 0 | sigreg | backbone/backbone/raw | 0.01 | 40 | 0.5 | 0 | 0.4557+-0.0000 | 0.4503+-0.0000 | 0.4305+-0.0000 | 0.1484+-0.0000 | 0.1487+-0.0000 | 0.1209+-0.0000 | 127.2 | 137.2 | 5.1 |
| `sigreg_backbone_lr3e3_lam002` | 2 | 0,1 | sigreg | backbone/backbone/raw | 0.003 | 40 | 0.5 | 0 | 0.3912+-0.0120 | 0.3882+-0.0137 | 0.3666+-0.0121 | 0.1148+-0.0001 | 0.1197+-0.0019 | 0.0948+-0.0004 | 92.7 | 98.8 | 5.1 |
| `sigreg_backbone_lr3e3_lam005` | 1 | 0 | sigreg | backbone/backbone/raw | 0.003 | 40 | 0.5 | 0 | 0.2932+-0.0000 | 0.2967+-0.0000 | 0.2795+-0.0000 | 0.0723+-0.0000 | 0.0818+-0.0000 | 0.0604+-0.0000 | 52.2 | 74.2 | 8.1 |
| `smoke_sigreg_backbone_lr3e3_lam002` | 1 | 0 | sigreg | backbone/backbone/raw | 0.003 | 2 | 0.5 | 0 | 0.2725+-0.0000 | 0.3013+-0.0000 | 0.2939+-0.0000 | 0.0598+-0.0000 | 0.0700+-0.0000 | 0.0862+-0.0000 | 9.7 | 11.9 | 12.2 |

## Paired Seed Deltas

| comparison | n | metric | mean delta | sd delta |
|------------|--:|--------|-----------:|---------:|
| avgfree_proj_lr1e2_h1 - avgfree_lr1e2_h1 | 2 | p100 | 0.0432 | 0.0010 |
| avgfree_proj_lr1e2_h1 - avgfree_lr1e2_h1 | 2 | knn20 | 0.0398 | 0.0006 |
| avgfree_proj_lr1e2_h1 - avgfree_lr1e2_h1 | 2 | c100_probe | 0.1562 | 0.0028 |
| avgfree_proj_lr1e2_h1 - avgfree_lr1e2_h1 | 2 | c100_knn | 0.1252 | 0.0021 |
| avgfree_proj_lr3e3_h1 - avgfree_lr1e2_h1 | 2 | p100 | 0.0323 | 0.0006 |
| avgfree_proj_lr3e3_h1 - avgfree_lr1e2_h1 | 2 | knn20 | 0.0261 | 0.0041 |
| avgfree_proj_lr3e3_h1 - avgfree_lr1e2_h1 | 2 | c100_probe | 0.1369 | 0.0052 |
| avgfree_proj_lr3e3_h1 - avgfree_lr1e2_h1 | 2 | c100_knn | 0.0949 | 0.0040 |
| avgfree_proj_lr1e2_h1 - sigreg_lr3e3_lam002 | 2 | p100 | 0.0779 | 0.0028 |
| avgfree_proj_lr1e2_h1 - sigreg_lr3e3_lam002 | 2 | knn20 | 0.0852 | 0.0006 |
| avgfree_proj_lr1e2_h1 - sigreg_lr3e3_lam002 | 2 | c100_probe | 0.0727 | 0.0021 |
| avgfree_proj_lr1e2_h1 - sigreg_lr3e3_lam002 | 2 | c100_knn | 0.1166 | 0.0027 |
| avgfree_proj_lr3e3_h1 - sigreg_lr3e3_lam002 | 2 | p100 | 0.0670 | 0.0032 |
| avgfree_proj_lr3e3_h1 - sigreg_lr3e3_lam002 | 2 | knn20 | 0.0715 | 0.0041 |
| avgfree_proj_lr3e3_h1 - sigreg_lr3e3_lam002 | 2 | c100_probe | 0.0534 | 0.0059 |
| avgfree_proj_lr3e3_h1 - sigreg_lr3e3_lam002 | 2 | c100_knn | 0.0863 | 0.0088 |
| sigreg_backbone_lr3e3_lam002 - sigreg_lr3e3_lam002 | 2 | p100 | -0.4325 | 0.0206 |
| sigreg_backbone_lr3e3_lam002 - sigreg_lr3e3_lam002 | 2 | knn20 | -0.4194 | 0.0190 |
| sigreg_backbone_lr3e3_lam002 - sigreg_lr3e3_lam002 | 2 | c100_probe | -0.3949 | 0.0027 |
| sigreg_backbone_lr3e3_lam002 - sigreg_lr3e3_lam002 | 2 | c100_knn | -0.2766 | 0.0061 |
| sigreg_backbone_lr3e3_lam002 - avgfree_lr1e2_h1 | 2 | p100 | -0.4672 | 0.0168 |
| sigreg_backbone_lr3e3_lam002 - avgfree_lr1e2_h1 | 2 | knn20 | -0.4648 | 0.0190 |
| sigreg_backbone_lr3e3_lam002 - avgfree_lr1e2_h1 | 2 | c100_probe | -0.3114 | 0.0020 |
| sigreg_backbone_lr3e3_lam002 - avgfree_lr1e2_h1 | 2 | c100_knn | -0.2681 | 0.0013 |
| avgfree_proj_lr1e2_h1 - avgfree_proj_lr3e3_h1 | 2 | p100 | 0.0109 | 0.0004 |
| avgfree_proj_lr1e2_h1 - avgfree_proj_lr3e3_h1 | 2 | p100_mlp | 0.0106 | 0.0012 |
| avgfree_proj_lr1e2_h1 - avgfree_proj_lr3e3_h1 | 2 | knn20 | 0.0137 | 0.0035 |
| avgfree_proj_lr1e2_h1 - avgfree_proj_lr3e3_h1 | 2 | c100_probe | 0.0192 | 0.0080 |
| avgfree_proj_lr1e2_h1 - avgfree_proj_lr3e3_h1 | 2 | c100_mlp_probe | 0.0222 | 0.0073 |
| avgfree_proj_lr1e2_h1 - avgfree_proj_lr3e3_h1 | 2 | c100_knn | 0.0303 | 0.0061 |
| avgfree_proj_lr1e2_h1 - sigreg_proj_lr1e2_lam002 | 2 | p100 | 0.0993 | 0.0047 |
| avgfree_proj_lr1e2_h1 - sigreg_proj_lr1e2_lam002 | 2 | p100_mlp | 0.0917 | 0.0048 |
| avgfree_proj_lr1e2_h1 - sigreg_proj_lr1e2_lam002 | 2 | knn20 | 0.1075 | 0.0088 |
| avgfree_proj_lr1e2_h1 - sigreg_proj_lr1e2_lam002 | 2 | c100_probe | 0.0843 | 0.0030 |
| avgfree_proj_lr1e2_h1 - sigreg_proj_lr1e2_lam002 | 2 | c100_mlp_probe | 0.1060 | 0.0018 |
| avgfree_proj_lr1e2_h1 - sigreg_proj_lr1e2_lam002 | 2 | c100_knn | 0.1203 | 0.0016 |
| sigreg_proj_lr1e2_lam002 - sigreg_lr3e3_lam002 | 2 | p100 | -0.0214 | 0.0076 |
| sigreg_proj_lr1e2_lam002 - sigreg_lr3e3_lam002 | 2 | knn20 | -0.0222 | 0.0094 |
| sigreg_proj_lr1e2_lam002 - sigreg_lr3e3_lam002 | 2 | c100_probe | -0.0117 | 0.0052 |
| sigreg_proj_lr1e2_lam002 - sigreg_lr3e3_lam002 | 2 | c100_knn | -0.0037 | 0.0042 |

## Final Runs

| run | objective | loss/eval/norm | seed | lr | norm w | ep | p1 | p10 | p100 lin | p100 MLP | kNN20 | C100 kNN | C100 lin | C100 MLP | eff-rank | norm eff-rank | norm std |
|-----|-----------|----------------|-----:|---:|-------:|---:|---:|----:|---------:|---------:|------:|---------:|---------:|---------:|---------:|--------------:|---------:|
| `avgfree_proj3_lr1e2_h1_s0` | nakedvn_avgfree | projector/backbone/raw | 0 | 0.01 | 0 | 40 | 0.8031 | 0.8767 | 0.9059 | 0.9138 | 0.8718 | 0.4971 | 0.5852 | 0.6370 | 144.3 | 148.4 | 1.0 |
| `avgfree_proj_lr1e2_h1_s0` | nakedvn_avgfree | projector/backbone/raw | 0 | 0.01 | 0 | 40 | 0.8009 | 0.8771 | 0.9022 | 0.9116 | 0.8722 | 0.4899 | 0.5792 | 0.6251 | 144.6 | 149.8 | 1.0 |
| `avgfree_proj_lr1e2_h1_s1` | nakedvn_avgfree | projector/backbone/raw | 1 | 0.01 | 0 | 40 | 0.8074 | 0.8769 | 0.9012 | 0.9141 | 0.8703 | 0.4860 | 0.5857 | 0.6308 | 142.9 | 147.0 | 1.0 |
| `avgfree_proj_lr3e3_h1_s0` | nakedvn_avgfree | projector/backbone/raw | 0 | 0.003 | 0 | 40 | 0.7973 | 0.8628 | 0.8911 | 0.9018 | 0.8560 | 0.4553 | 0.5656 | 0.6080 | 103.9 | 111.5 | 2.2 |
| `avgfree_proj_lr3e3_h1_s1` | nakedvn_avgfree | projector/backbone/raw | 1 | 0.003 | 0 | 40 | 0.7973 | 0.8632 | 0.8906 | 0.9026 | 0.8591 | 0.4600 | 0.5608 | 0.6034 | 103.5 | 111.3 | 2.3 |
| `avgfree_lr1e2_h1_s1` | nakedvn_avgfree | backbone/backbone/- | 1 | 0.01 | 0 | 40 | 0.7746 | 0.8339 | 0.8587 | - | 0.8301 | 0.3623 | 0.4275 | - | 1.0 | 302.6 | 163.4 |
| `raw_eval_lr1e2_h1_s1` | nakedvn_avgfree | backbone/backbone/raw | 1 | 0.01 | 0 | 40 | 0.7786 | 0.8315 | 0.8587 | 0.8686 | 0.8364 | 0.3527 | 0.4280 | 0.4655 | 214.3 | 306.7 | 0.8 |
| `avgfree_lr1e2_h1_s0` | nakedvn_avgfree | backbone/backbone/- | 0 | 0.01 | 0 | 40 | 0.7693 | 0.8329 | 0.8583 | - | 0.8328 | 0.3633 | 0.4250 | - | 1.1 | 299.0 | 12.4 |
| `raw_eval_lr1e2_h1_s0` | nakedvn_avgfree | backbone/backbone/raw | 0 | 0.01 | 0 | 40 | 0.7636 | 0.8336 | 0.8578 | 0.8643 | 0.8263 | 0.3606 | 0.4295 | 0.4727 | 1.0 | 301.7 | 511.8 |
| `sigreg_lr3e3_lam002_s0` | sigreg | projector/backbone/- | 0 | 0.003 | 0 | 40 | 0.7267 | 0.7873 | 0.8263 | - | 0.7874 | 0.3752 | 0.5080 | - | 23.4 | 50.1 | 11.1 |
| `sigreg_lr3e3_lam002_s1` | sigreg | projector/backbone/- | 1 | 0.003 | 0 | 40 | 0.7197 | 0.7845 | 0.8213 | - | 0.7847 | 0.3675 | 0.5115 | - | 46.2 | 50.4 | 5.3 |
| `sigreg_proj_lr1e2_lam002_s1` | sigreg | projector/backbone/raw | 1 | 0.01 | 0 | 40 | 0.7037 | 0.7681 | 0.8053 | 0.8258 | 0.7691 | 0.3668 | 0.5035 | 0.5261 | 3.0 | 58.3 | 24.1 |
| `sigreg_proj_lr1e2_lam002_s0` | sigreg | projector/backbone/raw | 0 | 0.01 | 0 | 40 | 0.6906 | 0.7539 | 0.7996 | 0.8165 | 0.7585 | 0.3685 | 0.4927 | 0.5179 | 2.1 | 56.0 | 30.5 |
| `smoke_avgfree_proj_lr1e2_h1_s0` | nakedvn_avgfree | projector/backbone/raw | 0 | 0.01 | 0 | 2 | 0.1667 | 0.3938 | 0.6280 | 0.7066 | 0.6577 | 0.3344 | 0.3056 | 0.3890 | 44.7 | 45.9 | 1.2 |
| `sigreg_backbone_lr1e2_lam002_s0` | sigreg | backbone/backbone/raw | 0 | 0.01 | 0 | 40 | 0.3435 | 0.4191 | 0.4557 | 0.4503 | 0.4305 | 0.1209 | 0.1484 | 0.1487 | 127.2 | 137.2 | 5.1 |
| `sigreg_backbone_lr3e3_lam002_s1` | sigreg | backbone/backbone/raw | 1 | 0.003 | 0 | 40 | 0.2977 | 0.3725 | 0.4033 | 0.4019 | 0.3787 | 0.0952 | 0.1147 | 0.1178 | 90.3 | 96.2 | 5.2 |
| `sigreg_backbone_lr3e3_lam002_s0` | sigreg | backbone/backbone/raw | 0 | 0.003 | 0 | 40 | 0.2802 | 0.3476 | 0.3792 | 0.3746 | 0.3545 | 0.0943 | 0.1150 | 0.1217 | 95.1 | 101.4 | 5.0 |
| `sigreg_backbone_lr3e3_lam005_s0` | sigreg | backbone/backbone/raw | 0 | 0.003 | 0 | 40 | 0.2215 | 0.2778 | 0.2932 | 0.2967 | 0.2795 | 0.0604 | 0.0723 | 0.0818 | 52.2 | 74.2 | 8.1 |
| `smoke_sigreg_backbone_lr3e3_lam002_s0` | sigreg | backbone/backbone/raw | 0 | 0.003 | 0 | 2 | 0.1364 | 0.2372 | 0.2725 | 0.3013 | 0.2939 | 0.0862 | 0.0598 | 0.0700 | 9.7 | 11.9 | 12.2 |

## Latest Checkpoint Evals

| run | epoch | objective | lr | p100 lin | p100 MLP | kNN20 | C100 lin | C100 MLP | C100 kNN | eff-rank | norm eff-rank |
|-----|------:|-----------|---:|---------:|---------:|------:|---------:|---------:|---------:|---------:|--------------:|
| `avgfree_proj3_lr1e2_h1_s0` | 39 | - | - | 0.8705 | 0.8919 | 0.8480 | 0.4724 | 0.5089 | 0.3914 | 144.3 | 148.4 |
| `avgfree_proj_lr1e2_h1_s0` | 39 | - | - | 0.8728 | 0.8901 | 0.8521 | 0.4685 | 0.5100 | 0.3853 | 144.6 | 149.8 |
| `avgfree_proj_lr1e2_h1_s1` | 39 | - | - | 0.8743 | 0.8896 | 0.8470 | 0.4696 | 0.5114 | 0.3771 | 142.9 | 147.0 |
| `avgfree_proj_lr3e3_h1_s0` | 39 | - | - | 0.8576 | 0.8778 | 0.8370 | 0.4375 | 0.4917 | 0.3555 | 103.9 | 111.5 |
| `avgfree_proj_lr3e3_h1_s1` | 39 | - | - | 0.8616 | 0.8795 | 0.8365 | 0.4373 | 0.4802 | 0.3565 | 103.5 | 111.3 |
| `sigreg_backbone_lr1e2_lam002_s0` | 39 | - | - | 0.4323 | 0.4347 | 0.4009 | 0.1181 | 0.1173 | 0.0911 | 127.2 | 137.2 |
| `sigreg_backbone_lr3e3_lam002_s0` | 39 | - | - | 0.3538 | 0.3566 | 0.3268 | 0.0964 | 0.0950 | 0.0747 | 95.1 | 101.4 |
| `sigreg_backbone_lr3e3_lam002_s1` | 39 | - | - | 0.3782 | 0.3831 | 0.3573 | 0.0939 | 0.0952 | 0.0735 | 90.3 | 96.2 |
| `sigreg_backbone_lr3e3_lam005_s0` | 39 | - | - | 0.2838 | 0.2850 | 0.2615 | 0.0604 | 0.0619 | 0.0548 | 52.2 | 74.2 |
| `sigreg_proj_lr1e2_lam002_s0` | 39 | - | - | 0.7491 | 0.7821 | 0.7304 | 0.3411 | 0.3948 | 0.2850 | 2.1 | 56.0 |
| `sigreg_proj_lr1e2_lam002_s1` | 39 | - | - | 0.7629 | 0.7862 | 0.7457 | 0.3446 | 0.3990 | 0.2913 | 3.0 | 58.3 |
| `smoke_avgfree_proj_lr1e2_h1_s0` | 1 | nakedvn_avgfree | 0.01 | 0.5131 | 0.6341 | 0.6087 | 0.1540 | 0.2546 | 0.2433 | 44.7 | 45.9 |
| `smoke_sigreg_backbone_lr3e3_lam002_s0` | 1 | sigreg | 0.003 | 0.2515 | 0.2814 | 0.2870 | 0.0472 | 0.0582 | 0.0663 | 9.7 | 11.9 |
