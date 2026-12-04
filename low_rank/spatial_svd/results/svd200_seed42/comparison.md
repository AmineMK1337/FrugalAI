# svd200_seed42: spatial SVD, target 2.0x on the block 3x3 convs

Achieved 2.02x on the 16 block convs; whole model 1.82 -> 0.98 GMACs, 11.18 M -> 5.35 M parameters. Selected epoch 10.

| Metric (validation, %) | Baseline FP32 | Post-SVD (BN recalibrated) | Post-fine-tune |
|---|---|---|---|
| accuracy | 82.18 | 79.70 | 81.53 |
| balanced_accuracy | 71.50 | 66.59 | 70.22 |
| f1_macro | 71.04 | 67.25 | 70.63 |
| auc_macro | 96.34 | 94.93 | 96.36 |
| melanoma_recall | 66.47 | 57.80 | 73.41 |
| specificity_macro | 96.19 | 95.45 | 96.07 |
| latency, 1 thread (ms) | 50.71 (FP32 this session: 51.02) | same as post-fine-tune | 36.78 (1.39x) |
| size (MB) | 44.8 | | 21.5 |

Macro F1 change vs FP32 after fine-tuning: -0.41 points (paired bootstrap p = 0.838). Right after SVD, before BatchNorm recalibration (GPU validation): macro F1 68.70.

Layers that cost most when decomposed alone (train calibration subset, BN recalibrated):

| Layer | Rank | Reconstruction error | Loss increase | Macro F1 drop (pts) |
|---|---|---|---|---|
| layer1.0.conv1 | 16 | 0.0040 | +0.016 | +0.3 |
| layer2.0.conv1 | 64 | 0.0060 | +0.010 | -0.2 |
| layer3.1.conv1 | 160 | 0.0094 | +0.006 | -0.2 |
| layer1.1.conv2 | 56 | 0.0102 | +0.004 | -0.1 |
| layer4.0.conv1 | 240 | 0.0057 | +0.004 | +0.2 |
