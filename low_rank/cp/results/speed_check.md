# CP vs spatial SVD, channel SVD and Tucker-2: CPU speed at equal MACs (random weights)

Median of 3 repeats; batch 1; fused + TorchScript; evaluate.py's measure(). Target = MAC reduction of the 16 block 3x3 convs, the same in every layer (uniform ranks, multiples of 8).

| Model | Factorization | MAC reduction (block convs) | GMACs (model) | Params (M) | 1 thread (ms) | Speed-up | 4 threads (ms) | Speed-up |
|---|---|---|---|---|---|---|---|---|
| fp32 | FP32 | 1.00x | 1.82 | 11.18 | 53.51 | 1.00x | 15.98 | 1.00x |
| svd_u200 | spatial SVD | 2.00x | 0.98 | 5.49 | 38.69 | 1.38x | 14.05 | 1.14x |
| channel_svd_u200 | channel SVD | 1.96x | 1.00 | 5.68 | 38.12 | 1.40x | 14.31 | 1.12x |
| tucker2_u200 | Tucker-2 | 1.95x | 1.00 | 5.59 | 37.05 | 1.44x | 16.04 | 1.00x |
| cp_u200 | CP | 2.01x | 0.98 | 5.29 | 36.80 | 1.45x | 20.94 | 0.76x |
| svd_u300 | spatial SVD | 3.00x | 0.70 | 3.72 | 31.59 | 1.69x | 12.05 | 1.33x |
| channel_svd_u300 | channel SVD | 3.10x | 0.68 | 3.84 | 29.26 | 1.83x | 11.72 | 1.36x |
| tucker2_u300 | Tucker-2 | 2.89x | 0.72 | 3.81 | 28.95 | 1.85x | 12.86 | 1.24x |
| cp_u300 | CP | 3.05x | 0.69 | 3.58 | 31.90 | 1.68x | 17.47 | 0.91x |
