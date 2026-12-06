# Tucker-2 2x check, seed 42 (validation, 1,532 images)

| Model | Macro F1 | Bal. acc. | 1 thread (ms) | Speed-up | 4 threads (ms) | Speed-up |
|---|---|---|---|---|---|---|
| tucker200_seed42 | 71.78 | 73.54 | – | – | – | – |
| tucker200_seed42_ptq | 46.27 | 56.03 | 5.47 | 9.33× | 2.21 | 6.68× |
| svd200_seed42 | 70.63 | 70.22 | – | – | – | – |
| svd200_seed42_ptq | 70.59 | 71.68 | 5.03 | 10.14× | 1.87 | 7.91× |
| fp32 (reference, F1 71.04) | | | 51.02 | 1.00× | 14.76 | 1.00× |
