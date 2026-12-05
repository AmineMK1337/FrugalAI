# FP32 baseline vs spatial SVD 2× + INT8 (static PTQ, QAT)

Validation split (1,532 images), one evaluation session (`low_rank/spatial_svd/results/evaluation_int8`). SVD + INT8 = mean of seeds 42, 1, 2; in brackets: change vs FP32 in points, and number of seeds whose change is significant (paired bootstrap, p < 0.05).

| Metric | FP32 | SVD 2× + PTQ | SVD 2× + QAT |
|---|---|---|---|
| Accuracy | 82.18 | 80.70 (-1.48, 2/3) | 81.85 (-0.33, 0/3) |
| Balanced accuracy | 71.50 | 71.25 (-0.25, 0/3) | 68.30 (-3.20, 2/3) |
| Macro F1 | 71.04 | 70.28 (-0.76, 0/3) | 69.83 (-1.21, 0/3) |
| Macro precision | 72.31 | 72.01 (-0.29, 0/3) | 74.21 (+1.90, 0/3) |
| Macro specificity | 96.19 | 96.02 (-0.17, 0/3) | 96.01 (-0.18, 1/3) |
| Macro AUC | 96.34 | 96.20 (-0.14, 0/3) | 96.13 (-0.21, 1/3) |
| Size (MB) | 44.8 | 5.6 (-88%) | 5.6 (-88%) |
| Latency, 1 thread (ms) | 50.87 | 5.05 (10.1× faster) | 5.05 (10.1× faster) |
| Latency, 4 threads (ms) | 14.85 | 1.88 (7.9× faster) | 1.89 (7.9× faster) |
| Peak RAM, 1 thread (MB) | 78.0 | 47.3 (-39%) | 47.3 (-39%) |
| Energy / 1000 img (Wh) | 3.332 | 0.317 (-90%) | 0.317 (-90%) |
| FLOPs per image (G) | 3.64 | 1.95 (-46%) | 1.95 (-46%) |
| Parameters | 11,180,103 | 5,352,519 (-52%) | 5,352,519 (-52%) |
| Throughput, 1 thread (img/s) | 20.8 | 217.8 (+946%) | 218.9 (+951%) |
| Throughput, 4 threads (img/s) | 75.4 | 723.2 (+859%) | 712.6 (+845%) |
| Peak RAM, 4 threads (MB) | 78.4 | 47.2 (-40%) | 47.2 (-40%) |
| CO2e / 1000 img (g) | 1.879 | 0.179 (-90%) | 0.179 (-90%) |

Figure: `fp32_vs_svd_ptq_vs_qat_validation.png`. Regenerate with `python low_rank/spatial_svd/comparaison/plot_comparison.py`.
