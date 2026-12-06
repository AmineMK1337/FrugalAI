# Tucker-2 vs spatial SVD before fine-tuning (validation, 1,532 images)

Same 16 block convs, same calibration images, same per-layer rank selection and BN recalibration; no fine-tuning. Spatial SVD numbers: low_rank/spatial_svd/results/svd<t>_seed42/metrics.csv.

| Method | Fewer MACs | Stage | Macro F1 | Bal. acc. | Accuracy | Melanoma recall |
|---|---|---|---|---|---|---|
| FP32 baseline | 1× | - | 71.04 | 71.50 | 82.18 | 66.47 |
| Tucker-2 | 2× | raw | 58.68 | 53.70 | 78.00 | 22.54 |
| spatial SVD | 2× | raw | 68.70 | 65.64 | 83.03 | 49.71 |
| Tucker-2 | 2× | BN recalibrated | 65.71 | 65.02 | 79.90 | 65.32 |
| spatial SVD | 2× | BN recalibrated | 67.25 | 66.59 | 79.70 | 57.80 |
| Tucker-2 | 3× | raw | 52.59 | 45.95 | 75.91 | 15.03 |
| spatial SVD | 3× | raw | 58.99 | 53.94 | 78.92 | 27.75 |
| Tucker-2 | 3× | BN recalibrated | 64.93 | 63.86 | 80.48 | 67.63 |
| spatial SVD | 3× | BN recalibrated | 65.24 | 63.34 | 78.85 | 60.12 |
