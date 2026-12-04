# svd150_seed42: spatial SVD, target 1.5x on the block 3x3 convs

Achieved 1.50x on the 16 block convs; whole model 1.82 -> 1.26 GMACs, 11.18 M -> 7.51 M parameters. Selected epoch 10.

| Metric (validation, %) | Baseline FP32 | Post-SVD (BN recalibrated) | Post-fine-tune |
|---|---|---|---|
| accuracy | 82.18 | 78.92 | 82.90 |
| balanced_accuracy | 71.50 | 66.74 | 71.25 |
| f1_macro | 71.04 | 67.30 | 71.82 |
| auc_macro | 96.34 | 94.90 | 96.66 |
| melanoma_recall | 66.47 | 57.80 | 72.25 |
| specificity_macro | 96.19 | 95.30 | 96.21 |
| latency, 1 thread (ms) | 50.71 (FP32 this session: 51.02) | same as post-fine-tune | 45.40 (1.12x) |
| size (MB) | 44.8 | | 30.1 |

Macro F1 change vs FP32 after fine-tuning: +0.78 points (paired bootstrap p = 0.650). Right after SVD, before BatchNorm recalibration (GPU validation): macro F1 70.33.

Layers that cost most when decomposed alone (train calibration subset, BN recalibrated):

| Layer | Rank | Reconstruction error | Loss increase | Macro F1 drop (pts) |
|---|---|---|---|---|
| layer1.0.conv1 | 24 | 0.0016 | +0.003 | -0.2 |
| layer2.1.conv1 | 144 | 0.0046 | +0.002 | +0.1 |
| layer3.1.conv1 | 224 | 0.0041 | +0.002 | -0.0 |
| layer2.0.conv2 | 136 | 0.0057 | +0.002 | -0.2 |
| layer3.1.conv2 | 288 | 0.0041 | +0.001 | +0.2 |
