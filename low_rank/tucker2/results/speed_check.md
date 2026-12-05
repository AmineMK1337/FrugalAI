# Tucker-2 vs spatial SVD: CPU speed at equal MACs (random weights)

Median of 3 repeats; batch 1; fused + TorchScript; evaluate.py's measure(). Targets = MAC reduction of the 16 block 3x3 convs, the same in every layer for the uniform models.

| Model | Factorization | MAC reduction (block convs) | Params (M) | 1 thread (ms) | Speed-up | 4 threads (ms) | Speed-up |
|---|---|---|---|---|---|---|---|
| fp32 | fp32 | 1.00x | 11.18 | 51.28 | 1.00x | 14.97 | 1.00x |
| svd200_real | spatial SVD, real model (non-uniform ranks) | 2.02x | 5.35 | 36.71 | 1.40x | 12.45 | 1.20x |
| svd_u150 | spatial SVD, uniform | 1.50x | 7.26 | 45.21 | 1.13x | 15.97 | 0.94x |
| svd_u200 | spatial SVD, uniform | 2.00x | 5.49 | 37.13 | 1.38x | 12.35 | 1.21x |
| svd_u300 | spatial SVD, uniform | 3.00x | 3.72 | 30.22 | 1.70x | 10.58 | 1.41x |
| tucker2_u150 | Tucker-2, uniform | 1.47x | 7.43 | 40.54 | 1.26x | 15.46 | 0.97x |
| tucker2_u200 | Tucker-2, uniform | 1.95x | 5.59 | 35.65 | 1.44x | 14.49 | 1.03x |
| tucker2_u300 | Tucker-2, uniform | 2.89x | 3.81 | 27.49 | 1.87x | 11.61 | 1.29x |
