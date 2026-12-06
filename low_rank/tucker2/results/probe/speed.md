# CPU speed of the probe models (median of 3 repeats, batch 1, fused + TorchScript)

| Model | 1 thread (ms) | Speed-up | 4 threads (ms) | Speed-up |
|---|---|---|---|---|
| fp32 | 51.19 | 1.00× | 15.39 | 1.00× |
| svd200 | 37.17 | 1.38× | 13.41 | 1.15× |
| tucker200 | 32.66 | 1.57× | 14.21 | 1.08× |
| svd300 | 30.32 | 1.69× | 12.05 | 1.28× |
| tucker300 | 27.35 | 1.87× | 13.15 | 1.17× |
