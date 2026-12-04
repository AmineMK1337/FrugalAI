# svd125_seed42: spatial SVD, target 1.25x on the block 3x3 convs

Achieved 1.25x on the 16 block convs; whole model 1.82 -> 1.48 GMACs, 11.18 M -> 8.95 M parameters. Selected epoch 9.

| Metric (validation, %) | Baseline FP32 | Post-SVD (BN recalibrated) | Post-fine-tune |
|---|---|---|---|
| accuracy | 82.18 | 79.11 | 82.31 |
| balanced_accuracy | 71.50 | 67.26 | 72.33 |
| f1_macro | 71.04 | 67.68 | 71.82 |
| auc_macro | 96.34 | 94.97 | 96.42 |
| melanoma_recall | 66.47 | 58.38 | 71.68 |
| specificity_macro | 96.19 | 95.44 | 96.40 |
| latency, 1 thread (ms) | 50.71 (FP32 this session: 51.02) | same as post-fine-tune | 44.71 (1.14x) |
| size (MB) | 44.8 | | 35.9 |

Macro F1 change vs FP32 after fine-tuning: +0.78 points (paired bootstrap p = 0.648). Right after SVD, before BatchNorm recalibration (GPU validation): macro F1 70.86.

Layers that cost most when decomposed alone (train calibration subset, BN recalibrated):

| Layer | Rank | Reconstruction error | Loss increase | Macro F1 drop (pts) |
|---|---|---|---|---|
| layer1.0.conv1 | 24 | 0.0016 | +0.003 | -0.2 |
| layer1.1.conv1 | 48 | 0.0023 | +0.003 | -0.2 |
| layer3.1.conv1 | 256 | 0.0028 | +0.001 | -0.1 |
| layer4.1.conv1 | 480 | 0.0023 | +0.001 | -0.0 |
| layer4.1.conv2 | 416 | 0.0017 | -0.000 | -0.0 |
