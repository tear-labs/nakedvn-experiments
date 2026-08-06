# Paper Experiments Summary

Generated from committed per-experiment `runs/summary_by_arm.csv` files.

## Completed / Parsed Arms

| experiment | domain | arm | n | primary | lr | ep/steps | p1 | p10 | p100 | kNN20 | C100 kNN | C100 probe | eff-rank | norm rank | HSIC | std | cost | source |
|------------|--------|-----|--:|--------:|---:|---------:|---:|----:|-----:|------:|---------:|-----------:|---------:|----------:|-----:|----:|-----:|--------|
| `pexp1_cifar_vn_objective_swap` | image | `promote_vn_lr0.01_w4` | 3 | mean_ridge=0.9108 | 0.01 | 120 | - | - | 0.9214 | 0.8886 | 0.3898 | 0.4605 | 162.7 | 177.6000 | 0.3707 | 0.1572 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `screen_vn_lr0.01_w4` | 1 | mean_ridge=0.8639 | 0.01 | 20 | - | - | - | 0.8184 | 0.3731 | 0.4520 | 124.3 | 128.6000 | 0.3797 | 0.1921 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp19_imagenette_vit_gpu_pipeline` | image | `nakedvn_avgfree` | 3 | imagenette_frozen_ridge_top1=0.8619 |  | 120 | - | - | - | - | 0.3250 | 0.3850 | 227.7 | - | - | - | - | experiments/Exp19--imagenette-vit-gpu-pipeline |
| `pexp1_cifar_vn_objective_swap` | image | `backup_sigreg_lr0.001_lam0.02_w4` | 3 | mean_ridge=0.8601 | 0.001 | 120 | - | - | 0.8776 | 0.8440 | 0.3211 | 0.4166 | 3.7 | 76.8000 | 0.0640 | 0.9900 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `warmup_vn_lr0.01_w10` | 1 | mean_ridge=0.8572 | 0.01 | 20 | - | - | - | 0.8247 | 0.3657 | 0.4411 | 116.3 | 120.1000 | 0.4158 | 0.2354 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `warmup_vn_lr0.003_w1` | 1 | mean_ridge=0.8562 | 0.003 | 20 | - | - | - | 0.8145 | 0.3578 | 0.4407 | 102.4 | 107.9000 | 0.4155 | 0.2608 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `warmup_vn_lr0.01_w1` | 1 | mean_ridge=0.8500 | 0.01 | 20 | - | - | - | 0.8073 | 0.3651 | 0.4438 | 124.1 | 125.8000 | 0.3740 | 0.1980 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `screen_vn_lr0.003_w4` | 1 | mean_ridge=0.8487 | 0.003 | 20 | - | - | - | 0.8075 | 0.3442 | 0.4264 | 92.5 | 99.3000 | 0.4306 | 0.3453 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `warmup_vn_lr0.003_w10` | 1 | mean_ridge=0.8384 | 0.003 | 20 | - | - | - | 0.7973 | 0.3338 | 0.4188 | 86.1 | 91.6000 | 0.4206 | 0.4176 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `promote_sigreg_lr0.003_lam0.02_w4` | 3 | mean_ridge=0.8360 | 0.003 | 120 | - | - | 0.8516 | 0.8183 | 0.3139 | 0.4001 | 7.0 | 81.9333 | 0.0404 | 1.4795 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `screen_vn_lr0.03_w4` | 1 | mean_ridge=0.8321 | 0.03 | 20 | - | - | - | 0.7862 | 0.3618 | 0.4436 | 114.8 | 117.5000 | 0.3660 | 0.2660 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `screen_vn_lr0.001_w4` | 1 | mean_ridge=0.8171 | 0.001 | 20 | - | - | - | 0.7751 | 0.3194 | 0.4164 | 69.3 | 72.8000 | 0.3909 | 0.6161 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp5_tabular_scarf_vn_objective_swap` | tabular | `vn` | 1 | mean_probe100=0.7574 | 0.003 | 50 | 0.6858 | 0.7445 | 0.7574 | 0.8127 | - | - | 30.6 | 0.0599 | - | 0.0366 | 0.09 | experiments/Exp5--tabular-scarf-vn-objective-swap |
| `pexp5_tabular_scarf_vn_objective_swap` | tabular | `sigreg` | 1 | mean_probe100=0.7563 | 0.003 | 50 | 0.6963 | 0.7424 | 0.7563 | 0.8240 | - | - | 23.2 | 0.0452 | - | 0.0389 | 0.17 | experiments/Exp5--tabular-scarf-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `screen_sigreg_lr0.003_lam0.02_w4` | 1 | mean_ridge=0.7562 | 0.003 | 20 | - | - | - | 0.7014 | 0.2645 | 0.3692 | 36.9 | 42.0000 | 0.3302 | 0.7173 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `warmup_sigreg_lr0.003_lam0.02_w10` | 1 | mean_ridge=0.7560 | 0.003 | 20 | - | - | - | 0.7021 | 0.2584 | 0.3549 | 2.5 | 44.1000 | 0.0530 | 1.5888 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp5_tabular_scarf_vn_objective_swap` | tabular | `alignonly` | 1 | mean_probe100=0.7503 | 0.001 | 50 | 0.6949 | 0.7359 | 0.7503 | 0.8133 | - | - | 8.8 | 0.0171 | - | 0.0407 | 0.10 | experiments/Exp5--tabular-scarf-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `warmup_sigreg_lr0.003_lam0.02_w1` | 1 | mean_ridge=0.7434 | 0.003 | 20 | - | - | - | 0.6893 | 0.2536 | 0.3556 | 3.0 | 40.0000 | 0.0206 | 1.2532 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `screen_sigreg_lr0.001_lam0.02_w4` | 1 | mean_ridge=0.7354 | 0.001 | 20 | - | - | - | 0.6811 | 0.2530 | 0.3507 | 12.4 | 42.4000 | 0.0767 | 0.9659 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `warmup_sigreg_lr0.001_lam0.02_w1` | 1 | mean_ridge=0.7354 | 0.001 | 20 | - | - | - | 0.6894 | 0.2542 | 0.3492 | 11.5 | 43.4000 | 0.0603 | 0.9954 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp19_imagenette_vit_gpu_pipeline` | image | `sigreg` | 3 | imagenette_frozen_ridge_top1=0.7309 |  | 120 | - | - | - | - | 0.2487 | 0.3152 | 143.8 | - | - | - | - | experiments/Exp19--imagenette-vit-gpu-pipeline |
| `pexp1_cifar_vn_objective_swap` | image | `warmup_sigreg_lr0.001_lam0.02_w10` | 1 | mean_ridge=0.7283 | 0.001 | 20 | - | - | - | 0.6704 | 0.2501 | 0.3466 | 7.0 | 41.1000 | 0.0836 | 1.1299 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `screen_sigreg_lr0.01_lam0.05_w4` | 1 | mean_ridge=0.6965 | 0.01 | 20 | - | - | - | 0.6283 | 0.2361 | 0.3302 | 2.1 | 44.3000 | 0.0302 | 1.3091 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `screen_sigreg_lr0.003_lam0.05_w4` | 1 | mean_ridge=0.6879 | 0.003 | 20 | - | - | - | 0.6130 | 0.2410 | 0.3231 | 3.9 | 44.6000 | 0.0319 | 1.2299 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `screen_sigreg_lr0.0003_lam0.02_w4` | 1 | mean_ridge=0.6630 | 0.0003 | 20 | - | - | - | 0.5937 | 0.2192 | 0.3155 | 33.3 | 36.7000 | 0.2421 | 0.8480 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp1_cifar_vn_objective_swap` | image | `screen_sigreg_lr0.001_lam0.05_w4` | 1 | mean_ridge=0.6615 | 0.001 | 20 | - | - | - | 0.5917 | 0.2295 | 0.3112 | 6.7 | 49.3000 | 0.0316 | 1.0494 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp31_imagenet100_vit_time_to_quality` | image | `nakedvn_avgfree` | 3 | in100_frozen_ridge_top1=0.6535 |  | 80 | - | - | - | - | 0.3362 | 0.4946 | 248.4 | - | - | - | - | experiments/Exp31--imagenet100-vit-time-to-quality |
| `pexp1_cifar_vn_objective_swap` | image | `screen_sigreg_lr0.0003_lam0.05_w4` | 1 | mean_ridge=0.6065 | 0.0003 | 20 | - | - | - | 0.5410 | 0.2064 | 0.2781 | 48.3 | 49.7000 | 0.2061 | 0.6923 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp3_projector_removal_ablation` | image | `avgfree_proj3_lr1e2_h1` | 1 | mean_c100_probe=0.5852 | 0.01 | 40 | - | - | 0.9059 | 0.8718 | 0.4971 | 0.5852 | 144.3 | 148.4000 | - | - | - | experiments/Exp3--projector-removal-ablation |
| `pexp3_projector_removal_ablation` | image | `avgfree_proj_lr1e2_h1` | 2 | mean_c100_probe=0.5825 | 0.01 | 40 | - | - | 0.9017 | 0.8712 | 0.4879 | 0.5825 | 143.8 | 148.4000 | - | - | - | experiments/Exp3--projector-removal-ablation |
| `pexp3_projector_removal_ablation` | image | `avgfree_proj_lr3e3_h1` | 2 | mean_c100_probe=0.5632 | 0.003 | 40 | - | - | 0.8909 | 0.8576 | 0.4577 | 0.5632 | 103.7 | 111.4000 | - | - | - | experiments/Exp3--projector-removal-ablation |
| `pexp1_cifar_vn_objective_swap` | image | `screen_sigreg_lr0.01_lam0.02_w4` | 1 | mean_ridge=0.5420 | 0.01 | 20 | - | - | - | 0.4521 | 0.1523 | 0.2455 | 16.0 | 27.0000 | 0.1192 | 0.5213 | - | experiments/Exp1--cifar-vn-objective-swap |
| `pexp31_imagenet100_vit_time_to_quality` | image | `sigreg` | 3 | in100_frozen_ridge_top1=0.5151 |  | 80 | - | - | - | - | 0.3485 | 0.4567 | 163.4 | - | - | - | - | experiments/Exp31--imagenet100-vit-time-to-quality |
| `pexp3_projector_removal_ablation` | image | `sigreg_lr3e3_lam002` | 2 | mean_c100_probe=0.5098 | 0.003 | 40 | - | - | 0.8238 | 0.7861 | 0.3714 | 0.5098 | 34.8 | 50.2500 | - | - | - | experiments/Exp3--projector-removal-ablation |
| `pexp3_projector_removal_ablation` | image | `sigreg_proj_lr1e2_lam002` | 2 | mean_c100_probe=0.4981 | 0.01 | 40 | - | - | 0.8024 | 0.7638 | 0.3676 | 0.4981 | 2.5 | 57.1500 | - | - | - | experiments/Exp3--projector-removal-ablation |
| `pexp3_projector_removal_ablation` | image | `raw_eval_lr1e2_h1` | 2 | mean_c100_probe=0.4288 | 0.01 | 40 | - | - | 0.8582 | 0.8314 | 0.3567 | 0.4288 | 107.7 | 304.2000 | - | - | - | experiments/Exp3--projector-removal-ablation |
| `pexp3_projector_removal_ablation` | image | `avgfree_lr1e2_h1` | 2 | mean_c100_probe=0.4263 | 0.01 | 40 | - | - | 0.8585 | 0.8315 | 0.3628 | 0.4263 | 1.1 | 300.8000 | - | - | - | experiments/Exp3--projector-removal-ablation |
| `pexp6_speechcommands_vn_objective_swap` | audio | `vn` | 1 | mean_frozen_accuracy=0.3317 | 0.003 | 20 | - | - | - | 0.2548 | - | - | 26.8 | 0.0523 | - | 0.0418 | 0.27 | experiments/Exp6--speechcommands-vn-objective-swap |
| `pexp9_speechcommands_seed_confirm` | audio | `vn` | 3 | mean_frozen_accuracy=0.3209 | 0.003 | 20 | - | - | - | 0.2483 | - | - | 25.7 | 0.0502 | - | 0.0416 | 0.26 | experiments/Exp9--speechcommands-seed-confirm |
| `pexp3_projector_removal_ablation` | image | `smoke_avgfree_proj_lr1e2_h1` | 1 | mean_c100_probe=0.3056 | 0.01 | 2 | - | - | 0.6280 | 0.6577 | 0.3344 | 0.3056 | 44.7 | 45.9000 | - | - | - | experiments/Exp3--projector-removal-ablation |
| `pexp13_ucf101_20epoch` | video | `vn` | 3 | mean_frozen_accuracy=0.3010 | 0.001 | 20 | - | - | - | 0.2420 | - | - | 3.1 | 0.0060 | - | 0.0182 | 1.27 | experiments/Exp13--ucf101-20epoch |
| `pexp9_speechcommands_seed_confirm` | audio | `sigreg` | 3 | mean_frozen_accuracy=0.2910 | 0.001 | 20 | - | - | - | 0.2869 | - | - | 8.2 | 0.0161 | - | 0.0290 | 0.24 | experiments/Exp9--speechcommands-seed-confirm |
| `pexp6_speechcommands_vn_objective_swap` | audio | `sigreg` | 1 | mean_frozen_accuracy=0.2909 | 0.001 | 20 | - | - | - | 0.2789 | - | - | 9.0 | 0.0175 | - | 0.0298 | 0.24 | experiments/Exp6--speechcommands-vn-objective-swap |
| `pexp10_ucf101_three_split_confirm` | video | `vn` | 3 | mean_frozen_accuracy=0.2602 | 0.001 | 5 | - | - | - | 0.2063 | - | - | 2.7 | 0.0052 | - | 0.0173 | 0.32 | experiments/Exp10--ucf101-three-split-confirm |
| `pexp13_ucf101_20epoch` | video | `sigreg` | 3 | mean_frozen_accuracy=0.2595 | 0.003 | 20 | - | - | - | 0.1964 | - | - | 4.0 | 0.0077 | - | 0.0240 | 1.25 | experiments/Exp13--ucf101-20epoch |
| `pexp9_speechcommands_seed_confirm` | audio | `alignonly` | 3 | mean_frozen_accuracy=0.2174 | 0.003 | 20 | - | - | - | 0.1268 | - | - | 3.3 | 0.0064 | - | 0.0360 | 0.24 | experiments/Exp9--speechcommands-seed-confirm |
| `pexp6_speechcommands_vn_objective_swap` | audio | `alignonly` | 1 | mean_frozen_accuracy=0.2134 | 0.003 | 20 | - | - | - | 0.1179 | - | - | 3.5 | 0.0068 | - | 0.0347 | 0.24 | experiments/Exp6--speechcommands-vn-objective-swap |
| `pexp10_ucf101_three_split_confirm` | video | `sigreg` | 3 | mean_frozen_accuracy=0.2050 | 0.003 | 5 | - | - | - | 0.1357 | - | - | 3.2 | 0.0062 | - | 0.0223 | 0.32 | experiments/Exp10--ucf101-three-split-confirm |
| `pexp3_projector_removal_ablation` | image | `sigreg_backbone_lr1e2_lam002` | 1 | mean_c100_probe=0.1484 | 0.01 | 40 | - | - | 0.4557 | 0.4305 | 0.1209 | 0.1484 | 127.2 | 137.2000 | - | - | - | experiments/Exp3--projector-removal-ablation |
| `pexp10_ucf101_three_split_confirm` | video | `alignonly` | 3 | mean_frozen_accuracy=0.1449 | 0.001 | 5 | - | - | - | 0.0928 | - | - | 1.6 | 0.0032 | - | 0.0154 | 0.32 | experiments/Exp10--ucf101-three-split-confirm |
| `pexp3_projector_removal_ablation` | image | `sigreg_backbone_lr3e3_lam002` | 2 | mean_c100_probe=0.1148 | 0.003 | 40 | - | - | 0.3912 | 0.3666 | 0.0948 | 0.1148 | 92.7 | 98.8000 | - | - | - | experiments/Exp3--projector-removal-ablation |
| `pexp3_projector_removal_ablation` | image | `sigreg_backbone_lr3e3_lam005` | 1 | mean_c100_probe=0.0723 | 0.003 | 40 | - | - | 0.2932 | 0.2795 | 0.0604 | 0.0723 | 52.2 | 74.2000 | - | - | - | experiments/Exp3--projector-removal-ablation |
| `pexp3_projector_removal_ablation` | image | `smoke_sigreg_backbone_lr3e3_lam002` | 1 | mean_c100_probe=0.0598 | 0.003 | 2 | - | - | 0.2725 | 0.2939 | 0.0862 | 0.0598 | 9.7 | 11.9000 | - | - | - | experiments/Exp3--projector-removal-ablation |

## Missing / Unrun Arms

| experiment | arm | n | status | priority | source |
|------------|-----|--:|--------|----------|--------|
| _(none)_ | - | - | - | - | - |

## Missing Summaries

| experiment | status | priority | source |
|------------|--------|----------|--------|
| `pexp2_imagenette_vit_vn_objective_swap` | ready_to_run | p0 | experiments/Exp2--imagenette-vit-vn-objective-swap |
