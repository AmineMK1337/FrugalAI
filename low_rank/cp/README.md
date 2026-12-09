# CP decomposition of ResNet-18: CPU speed check (no training)

CP decomposition (Lebedev et al., 2015) was considered as a fourth low-rank method, after [spatial SVD](../spatial_svd/),
[Tucker-2](../tucker2/) and [channel SVD](../channel_svd/). Before training it, its possible CPU speed was measured
against the other three, as was done for Tucker-2. It was **not trained**: it showed no speed advantage, so there are no
accuracy results.

## What was done

A CP decomposition of rank R replaces each 3×3 conv C → N by four convolutions, with no nonlinearity between them:

```
3×3 conv C → N   becomes   1×1 conv C → R
                           3×1 depthwise conv, R channels   (stride (s, 1), padding (1, 0))
                           1×3 depthwise conv, R channels   (stride (1, s), padding (0, 1))
                           1×1 conv R → N
```

The script is [speed_check_cp.py](speed_check_cp.py).
- **Models:** the 16 block 3×3 convs of ResNet-18 are factorized with CP, spatial SVD, channel SVD and Tucker-2. Every
  layer gets the same MAC reduction (2× or 3×); stem, shortcuts and `fc` are untouched.
- **Random weights:** speed does not depend on the weight values, so there is no fitting and no data.
- **Timing:** each model is fused (BatchNorm folded into the last conv of each chain), exported to TorchScript, and
  timed with the same code as every model of the project (`measure()` of `evaluation/evaluate.py`).
- **Check:** fused and unfused outputs agree to within 6e-7 (relative) for every factorization.

## Parameters

| Parameter | Value |
|---|---|
| Layers | the 16 block 3×3 convs |
| MAC targets | 2× and 3× in every layer (uniform); achieved 1.95–2.01× and 2.89–3.10× |
| Ranks | uniform per-layer target, rounded to multiples of 8. CP: R = original MACs / target / MACs per unit of rank. Tucker-2: R1 = ρC, R2 = ρN |
| MACs of a CP layer | H_in·W_in·C·R + 3R·H_out·W_in + 3R·H_out·W_out + H_out·W_out·R·N |
| CP ranks | 2×: 136 (64-channel layers) up to 1,144 (512-channel layers); 3×: 88 up to 760 |
| Timing | batch 1, 30 warm-up + 200 runs, median; fresh process per run; 1 and 4 threads; 3 interleaved repeats; energy skipped |
| Hardware | Intel Xeon Gold 6348 (the evaluation VM of the main README, section 5) |

## Results

Speed-up vs FP32 (53.5 ms on 1 thread, 16.0 ms on 4 threads), median of 3 repeats:

| MAC reduction | Spatial SVD | Channel SVD | Tucker-2 | CP |
|---|---|---|---|---|
| 2×, 1 / 4 threads | 1.38× / 1.14× | 1.40× / 1.12× | 1.44× / 1.00× | 1.45× / **0.76×** |
| 3×, 1 / 4 threads | 1.69× / 1.33× | 1.83× / 1.36× | 1.85× / 1.24× | 1.68× / **0.91×** |
| Params at 3× | 3.72 M | 3.84 M | 3.81 M | 3.58 M |

- **1 thread:** CP ties Tucker-2 at 2×. At 3× it is slower than Tucker-2 and channel SVD.
- **4 threads:** CP is **slower than the uncompressed FP32 model**. Its two depthwise convs and its chain of four thin
  layers use the threads poorly.
- **Why:** depthwise convs cost almost no MACs, so at an equal MAC budget CP needs very high ranks, wider than the layer
  itself. Fewer MACs does not mean less time.
- **Decision: not trained.**
  - At best it would match Tucker-2's speed.
  - CP fits are known to be hard to recover by fine-tuning.
  - INT8 would add three unbounded intermediate activations per conv; Tucker-2 already lost 26 points with two.
- **Finding:** CP minimizes MACs and parameters (about 5% fewer than the others at 3×), but not CPU latency.

## Files

| File | Role |
|---|---|
| [speed_check_cp.py](speed_check_cp.py) | builds, fuses and times the models (reuses `low_rank/tucker2/speed_check.py`) |
| `results/speed_check.md`, `speed_check.csv` | the table above, with GMACs, parameters and ranks |
| `results/speed_check_runs.csv` | every timing run |
| `results/speed_check.log` | console log |
| `models/`, `results/work/` | random-weight TorchScript models and timing scratch (gitignored) |

## Reproduce

```bash
CUDA_VISIBLE_DEVICES="" python low_rank/cp/speed_check_cp.py   # about 20 min on the CPU
```
