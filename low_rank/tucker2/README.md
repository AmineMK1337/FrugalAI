# Tucker-2 decomposition of ResNet-18 (low-rank factorization)

Tucker-2 (Kim et al., 2016) applied to the fine-tuned FP32 ResNet-18 baseline on HAM10000. It uses the same layers,
calibration images, rank selection and fine-tuning as [spatial SVD](../spatial_svd/). Only the factorization changes.

It was run after the first test-set evaluation. Its settings were fixed on validation beforehand
([test_protocol.md](../../evaluation/test_protocol.md)), and it does not replace the final model. Summary in the main
[README](../../README.md), section 13.

## What was done

Each of the 16 3×3 convolutions inside the 8 BasicBlocks is replaced by three convolutions, with no nonlinearity
between them:

```
3×3 conv C → N   becomes   1×1 conv C → R1        (input factor)
                           3×3 conv R1 → R2       (core; stride and padding of the original)
                           1×1 conv R2 → N        (output factor)
```

The stem, the 1×1 shortcuts and `fc` are not touched.

0. **Speed check first, random weights, no training** ([speed_check.py](speed_check.py)). Tucker-2 was compared with
   spatial SVD at the same MAC reduction in every layer (1.5×, 2×, 3×). It was a little faster on 1 thread and slower
   on 4, so it was trained only to test accuracy.
1. **Data-aware fit** ([compress_tucker2.py](compress_tucker2.py)), on the 2,000 calibration train images of spatial
   SVD (fit 3/4, held out 1/4):
   - **Input factor:** whitened SVD of the input-channel unfolding of W. The covariance of the layer's input channels
     weights the approximation.
   - **Output factor:** the top-R2 eigenvectors of the second moment of the core's outputs.
   - **Refit:** least-squares refit of the output 1×1 conv on the layer's real outputs.
2. **Per-layer rank selection.** The greedy walk on the (MACs, error) lower convex hulls, as for spatial SVD. Candidate
   ranks are R1 = ρ·C and R2 = ρ·N, with ρ = k/48 rounded to multiples of 8, kept while cheaper than the original conv.
3. **BatchNorm recalibration**, then a **probe**: validation scores before any training.
4. **Fine-tuning** ([finetune_tucker2.py](finetune_tucker2.py)): exactly the spatial-SVD recipe. The epoch with the best
   validation macro F1 is kept.
5. **INT8 static PTQ** of the 2× models ([ptq_tucker2.py](ptq_tucker2.py)): the recipe of
   `spatial_svd/quantize_ptq.py`, with BatchNorm and ReLU folded into the last conv of the chain.
6. **CPU evaluation** (`evaluation/evaluate.py`), then scored once on the test split.

## Parameters

| Parameter | Value |
|---|---|
| Layers decomposed | the 16 block 3×3 convs |
| MAC targets (block convs) | 2× (achieved 2.03×) and 3× (3.01×) |
| Candidate ranks | R1 = ρC, R2 = ρN, ρ = k/48 (k = 1…48), multiples of 8, only if cheaper than the original |
| Calibration | 2,000 train images (the spatial-SVD subset, checked image by image), fit 3/4, held out 1/4 |
| Regularization | input covariance + 1e-5 × mean diagonal; output refit ridge 1e-4 × mean diagonal |
| BatchNorm | re-estimated on the 2,000 calibration images |
| Fine-tuning | 10 epochs, Adam, lr 1e-4, cosine, batch 32, class-weighted cross-entropy, strong augmentation ([svd_config.yaml](../spatial_svd/svd_config.yaml)) |
| Checkpoint kept | best validation macro F1 |
| Seeds | 2×: 42, 1, 2 (same factorization; seed = fine-tuning seed). 3×: 42 |
| Static PTQ | x86 engine, INT8 per-channel weights and INT8 activations, 1,000 train images (seed 42) |

Chosen ranks R1 × R2 per layer (`-` = not decomposed). Source: `results/probe/ranks_tucker<t>_seed42.json`.

| Layer (C → N, input size) | 2× | 3× |
|---|---|---|
| layer1.0.conv1 (64 → 64, 56²) | 16 × 16 | 16 × 16 |
| layer1.0.conv2 (64 → 64, 56²) | 32 × 32 | 24 × 24 |
| layer1.1.conv1 (64 → 64, 56²) | 32 × 32 | 24 × 24 |
| layer1.1.conv2 (64 → 64, 56²) | 40 × 40 | 40 × 40 |
| layer2.0.conv1 (64 → 128, s2) | 40 × 88 | 32 × 72 |
| layer2.0.conv2 (128 → 128, 28²) | 80 × 80 | 64 × 64 |
| layer2.1.conv1 (128 → 128, 28²) | 88 × 88 | 72 × 72 |
| layer2.1.conv2 (128 → 128, 28²) | - | 88 × 88 |
| layer3.0.conv1 (128 → 256, s2) | - | 72 × 136 |
| layer3.0.conv2 (256 → 256, 14²) | 160 × 160 | 128 × 128 |
| layer3.1.conv1 (256 → 256, 14²) | 128 × 128 | 96 × 96 |
| layer3.1.conv2 (256 → 256, 14²) | 160 × 160 | 120 × 120 |
| layer4.0.conv1 (256 → 512, s2) | 136 × 264 | 104 × 200 |
| layer4.0.conv2 (512 → 512, 7²) | 280 × 280 | 200 × 200 |
| layer4.1.conv1 (512 → 512, 7²) | 200 × 200 | 152 × 152 |
| layer4.1.conv2 (512 → 512, 7²) | 280 × 280 | 224 × 224 |

## Results (FP32: macro F1 71.04 validation / 72.42 test)

| Model | Params | Macro F1 val → test | Speed-up, 1 / 4 threads | Size (MB) | Energy |
|---|---|---|---|---|---|
| 2× (mean of 3 seeds) | 4.78 M | 71.78 → 69.95 | 1.56× / 1.12× | 19.3 | −24% |
| 3× (seed 42) | 3.07 M | 72.47 → 70.21 | 1.85× / 1.24× | 12.4 | −32% |
| 2× + static PTQ (3 seeds) | 4.78 M | 43.95 → 46.55 | 9.27× / 6.63× | 5.0 | −90% |

Before fine-tuning (BN recalibrated, seed 42), validation → test: 65.71 → 66.14 (2×) and 64.88 → 65.58 (3×).

- **FP32:** the best low-rank method on validation and the fastest on 1 thread. At 2× its validation lead did not hold
  on test (70.0 vs 72.2 for spatial SVD). At 3× it is clearly better than spatial SVD 3× (70.2 vs 62.7 on test).
- **INT8 breaks it:** static PTQ costs about 26 macro-F1 points on every seed. A likely cause is the two extra
  activations per chain with no BatchNorm to bound them; this was not tested further.

## Files

| File | Role |
|---|---|
| [speed_check.py](speed_check.py) | step 0: CPU speed at equal MACs with random weights (`results/speed_check.md`) |
| [compress_tucker2.py](compress_tucker2.py) | data-aware fit, rank selection, BN recalibration, probe (`results/probe/`) |
| [time_probe.py](time_probe.py) | CPU speed of the probe models; its `fuse()` is reused by channel SVD |
| [finetune_tucker2.py](finetune_tucker2.py) | fine-tuning (`results/tucker<t>_seed<s>/`) |
| [ptq_tucker2.py](ptq_tucker2.py) | INT8 static PTQ + timing |
| `results/evaluation/`, `results/evaluation_test/` | CPU evaluation on validation, and the test-split scoring |
| `models/` | saved models (gitignored) |

## Reproduce

```bash
CUDA_VISIBLE_DEVICES="" python low_rank/tucker2/speed_check.py
python low_rank/tucker2/compress_tucker2.py --targets 2 3
python low_rank/tucker2/finetune_tucker2.py --target 2 --seed 42   # also --seed 1, --seed 2, and --target 3
python low_rank/tucker2/ptq_tucker2.py --target 2 --seed 42        # also seeds 1, 2 with --no-timing
# CPU evaluation and test scoring: see the main README, "Reproduce"
```
