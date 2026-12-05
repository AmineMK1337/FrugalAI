# Validation vs held-out test: chosen setting of each method

Validation n = 1,532, test n = 1,502 (never used before this evaluation; evaluation/test_protocol.md). Mean of 3 seeds where the setting has 3. In brackets: change vs FP32 in points and, in bold, the number of runs whose change is significant (paired bootstrap, p < 0.05). Speed-up, size and energy: CPU, the same on both splits.

## Macro F1

| Model | Seeds | Validation | Test |
|---|---|---|---|
| FP32 baseline | 1 | 71.04 | 72.42 |
| FP32 control (+10 epochs, no compression) | 3 | 72.27 (+1.23) | 69.98 (-2.44, **1/3**) |
| Weight-only INT8, per-channel | 1 | 71.03 (-0.02) | 72.60 (+0.17) |
| Static PTQ INT8 (calibration seed 42) | 1 | 70.72 (-0.32) | 72.62 (+0.20) |
| QAT INT8 | 3 | 71.36 (+0.31) | 71.88 (-0.55) |
| Unstructured pruning 70% | 3 | 74.02 (+2.98, **1/3**) | 72.59 (+0.16) |
| Filter pruning 10% | 3 | 70.39 (-0.66) | 68.25 (-4.17, **2/3**) |
| Whole-block pruning, 2 blocks | 3 | 71.23 (+0.19) | 68.43 (-4.00, **2/3**) |
| Residual-branch pruning, 2 branches | 3 | 71.02 (-0.02) | 67.87 (-4.55, **1/3**) |
| Spatial SVD 2x | 3 | 70.98 (-0.06) | 72.23 (-0.19) |
| Spatial SVD 2x + static PTQ (final model) | 3 | 70.28 (-0.76) | 71.39 (-1.04) |
| Spatial SVD 2x + QAT | 3 | 69.83 (-1.21) | 71.70 (-0.73) |

## Balanced acc.

| Model | Seeds | Validation | Test |
|---|---|---|---|
| FP32 baseline | 1 | 71.50 | 73.38 |
| FP32 control (+10 epochs, no compression) | 3 | 73.03 (+1.53) | 72.67 (-0.71) |
| Weight-only INT8, per-channel | 1 | 70.64 (-0.86) | 72.25 (-1.12) |
| Static PTQ INT8 (calibration seed 42) | 1 | 71.15 (-0.34) | 73.41 (+0.03) |
| QAT INT8 | 3 | 70.90 (-0.59) | 72.26 (-1.12, **1/3**) |
| Unstructured pruning 70% | 3 | 73.86 (+2.37, **1/3**) | 74.54 (+1.16) |
| Filter pruning 10% | 3 | 70.94 (-0.56) | 70.44 (-2.93, **1/3**) |
| Whole-block pruning, 2 blocks | 3 | 72.61 (+1.11) | 72.03 (-1.34) |
| Residual-branch pruning, 2 branches | 3 | 71.84 (+0.34) | 71.23 (-2.15, **1/3**) |
| Spatial SVD 2x | 3 | 70.67 (-0.82) | 73.10 (-0.28) |
| Spatial SVD 2x + static PTQ (final model) | 3 | 71.25 (-0.25) | 73.90 (+0.52) |
| Spatial SVD 2x + QAT | 3 | 68.30 (-3.20, **2/3**) | 71.24 (-2.14) |

## Accuracy

| Model | Seeds | Validation | Test |
|---|---|---|---|
| FP32 baseline | 1 | 82.18 | 81.76 |
| FP32 control (+10 epochs, no compression) | 3 | 82.35 (+0.17) | 80.83 (-0.93, **1/3**) |
| Weight-only INT8, per-channel | 1 | 82.70 (+0.52) | 81.96 (+0.20) |
| Static PTQ INT8 (calibration seed 42) | 1 | 82.44 (+0.26) | 81.96 (+0.20) |
| QAT INT8 | 3 | 82.66 (+0.48) | 81.71 (-0.04) |
| Unstructured pruning 70% | 3 | 83.49 (+1.31, **1/3**) | 82.11 (+0.36) |
| Filter pruning 10% | 3 | 82.11 (-0.07) | 79.89 (-1.86, **2/3**) |
| Whole-block pruning, 2 blocks | 3 | 81.31 (-0.87) | 78.94 (-2.82, **3/3**) |
| Residual-branch pruning, 2 branches | 3 | 81.40 (-0.78) | 78.74 (-3.02, **3/3**) |
| Spatial SVD 2x | 3 | 82.29 (+0.11) | 81.54 (-0.22) |
| Spatial SVD 2x + static PTQ (final model) | 3 | 80.70 (-1.48, **2/3**) | 80.18 (-1.58, **2/3**) |
| Spatial SVD 2x + QAT | 3 | 81.85 (-0.33) | 81.14 (-0.62) |

## Other test metrics and efficiency

| Model | Macro AUC (test) | Melanoma recall (test) | Speed-up, 1 thread | Size (MB) | Energy vs FP32 |
|---|---|---|---|---|---|
| FP32 baseline | 96.31 | 64.67 | 1.00× | 44.8 | +0% |
| FP32 control (+10 epochs, no compression) | 96.02 (-0.29) | 62.08 (-2.59) | 1.00× | 44.8 | -2% |
| Weight-only INT8, per-channel | 96.32 (+0.01) | 62.87 (-1.80) | 1.00× | 11.3 | -2% |
| Static PTQ INT8 (calibration seed 42) | 96.31 (-0.00) | 64.07 (-0.60) | 7.47× | 11.3 | -87% |
| QAT INT8 | 96.15 (-0.16) | 66.67 (+2.00) | 7.52× | 11.3 | -87% |
| Unstructured pruning 70% | 95.77 (-0.55, **2/3**) | 64.27 (-0.40) | 1.00× | 44.8 | -2% |
| Filter pruning 10% | 95.55 (-0.76, **2/3**) | 64.07 (-0.60) | 1.07× | 36.3 | -6% |
| Whole-block pruning, 2 blocks | 95.73 (-0.59, **2/3**) | 61.28 (-3.39) | 1.27× | 43.3 | -22% |
| Residual-branch pruning, 2 branches | 95.81 (-0.50, **1/3**) | 61.68 (-2.99, **1/3**) | 1.25× | 43.3 | -22% |
| Spatial SVD 2x | 95.83 (-0.48, **2/3**) | 66.87 (+2.20) | 1.39× | 21.5 | -25% |
| Spatial SVD 2x + static PTQ (final model) | 95.64 (-0.67, **3/3**) | 65.27 (+0.60) | 10.07× | 5.6 | -90% |
| Spatial SVD 2x + QAT | 95.70 (-0.62, **3/3**) | 63.07 (-1.60) | 10.06× | 5.6 | -90% |
