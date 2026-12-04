# svd300_seed42: spatial SVD, target 3.0x on the block 3x3 convs

Achieved 3.01x on the 16 block convs; whole model 1.82 -> 0.70 GMACs, 11.18 M -> 3.49 M parameters. Selected epoch 1.

| Metric (validation, %) | Baseline FP32 | Post-SVD (BN recalibrated) | Post-fine-tune |
|---|---|---|---|
| accuracy | 82.18 | 78.85 | 74.93 |
| balanced_accuracy | 71.50 | 63.34 | 71.45 |
| f1_macro | 71.04 | 65.24 | 67.12 |
| auc_macro | 96.34 | 94.23 | 95.32 |
| melanoma_recall | 66.47 | 60.12 | 75.14 |
| specificity_macro | 96.19 | 95.21 | 95.38 |
| latency, 1 thread (ms) | 50.71 (FP32 this session: 51.02) | same as post-fine-tune | 30.46 (1.67x) |
| size (MB) | 44.8 | | 14.1 |

Macro F1 change vs FP32 after fine-tuning: -3.92 points (paired bootstrap p = 0.070). Right after SVD, before BatchNorm recalibration (GPU validation): macro F1 58.99.

Layers that cost most when decomposed alone (train calibration subset, BN recalibrated):

| Layer | Rank | Reconstruction error | Loss increase | Macro F1 drop (pts) |
|---|---|---|---|---|
| layer1.0.conv1 | 8 | 0.0146 | +0.150 | +4.3 |
| layer2.0.conv1 | 48 | 0.0134 | +0.017 | +0.3 |
| layer2.0.conv2 | 64 | 0.0258 | +0.011 | -0.3 |
| layer1.1.conv2 | 40 | 0.0227 | +0.009 | +1.0 |
| layer3.0.conv2 | 144 | 0.0231 | +0.008 | +0.0 |
