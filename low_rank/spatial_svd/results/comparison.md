# Spatial SVD: all targets (validation)

Baseline FP32 (read from quantization/ptq/results/evaluation): macro F1 71.04, 1.82 GMACs, 50.71 ms (1 thread).

| Run | Target | Achieved (block convs) | GMACs | Macro F1 post-SVD | Macro F1 fine-tuned | Change vs FP32 (p) | Melanoma recall | Latency 1t (ms) | Speed-up | Costliest layer |
|---|---|---|---|---|---|---|---|---|---|---|
| svd125_seed42 | 1.25x | 1.25x | 1.48 | 67.68 | 71.82 | +0.78 (0.648) | 71.7 | 44.71 | 1.14x | layer1.0.conv1 |
| svd150_seed42 | 1.5x | 1.50x | 1.26 | 67.30 | 71.82 | +0.78 (0.650) | 72.3 | 45.40 | 1.12x | layer1.0.conv1 |
| svd200_seed42 | 2.0x | 2.02x | 0.98 | 67.25 | 70.63 | -0.41 (0.838) | 73.4 | 36.78 | 1.39x | layer1.0.conv1 |
| svd300_seed42 | 3.0x | 3.01x | 0.70 | 65.24 | 67.12 | -3.92 (0.070) | 75.1 | 30.46 | 1.67x | layer1.0.conv1 |
