# Spatial SVD of ResNet-18 (low-rank factorization)

Spatial SVD (Jaderberg et al., 2014, scheme 2) applied to the fine-tuned FP32 ResNet-18 baseline on HAM10000. It is the
low-rank method of the final model: **spatial SVD 2× + INT8 static PTQ**. Summary in the main
[README](../../README.md), sections 13–15.

## What was done

Each of the 16 3×3 convolutions inside the 8 BasicBlocks (`layer<i>.<j>.conv1/conv2`) is replaced by two convolutions
with no nonlinearity between them:

```
3×3 conv C → N   becomes   3×1 conv C → r   (stride (s, 1), padding (1, 0))
                           1×3 conv r → N   (stride (1, s), padding (0, 1))
```

The 7×7 stem, the 1×1 downsample shortcuts and the `fc` layer are not touched. BatchNorm and ReLU stay as they are.

1. **Calibration set.** 2,000 train images, class-stratified, at least 50 per class, seed 42. The first 3/4 fit the
   factors and the last 1/4 is held out to measure the error. Validation and test images are never used.
2. **Data-aware factors, per layer and per candidate rank.**
   - A whitened SVD: the covariance of the layer's real input patches weights the approximation.
   - Then a least-squares refit of the 1×3 conv on the layer's real outputs.
   - Error = ‖ŷ − y‖² / ‖y‖² on the held-out quarter, also computed for the plain SVD of the weights for comparison.
3. **Per-layer rank selection.** For each layer, the (MACs, error) points of all candidate ranks, plus "not
   decomposed", are reduced to their lower convex hull. A greedy walk then always takes the step with the smallest error
   increase per MAC saved, until the 16 block convs reach the MAC target.
4. **BatchNorm recalibration** on the 2,000 calibration images.
5. **Fine-tuning** for 10 epochs; the epoch with the best validation macro F1 is kept. The test split is never loaded.
6. **Combined with INT8:**
   - static PTQ ([quantize_ptq.py](quantize_ptq.py));
   - QAT ([qat_svd.py](qat_svd.py)).

   Both apply to the 2× models of the three seeds.

## Parameters

| Parameter | Value |
|---|---|
| Layers decomposed | the 16 block 3×3 convs |
| MAC targets (block convs) | 1.25×, 1.5×, 2×, 3× (achieved 1.25×, 1.50×, 2.02×, 3.01×) |
| Candidate ranks | steps of max(8, full rank / 48) up to break-even; full rank = 3·min(C, N) |
| Calibration | 2,000 train images, ≥ 50 per class, seed 42, fit 3/4, held out 1/4 |
| Least-squares refit | ridge 1e-4 × mean diagonal |
| BatchNorm | re-estimated on the 2,000 calibration images |
| Fine-tuning | 10 epochs, Adam, lr 1e-4, CosineAnnealingLR(T_max = 10), batch 32, class-weighted cross-entropy, strong augmentation |
| Checkpoint kept | best validation macro F1 |
| Seeds | 42 for every target; 1 and 2 also for 2× (same calibration and ranks) |
| Static PTQ | x86 engine, INT8 per-channel weights and INT8 activations, 1,000 train images (seed 42) |
| QAT | 10 epochs: lr 1e-5 for epochs 1–2, then cosine; BatchNorm and observers frozen for epochs 8–10; starts from the PTQ ranges |

All hyperparameters are in [svd_config.yaml](svd_config.yaml), which channel SVD and Tucker-2 also use.

Chosen rank per layer (`-` = not decomposed). The full lists are in `results/svd<t>_seed42/svd_ranks.json`.

| Layer (C → N, input size) | 1.25× | 1.5× | 2× | 3× |
|---|---|---|---|---|
| layer1.0.conv1 (64 → 64, 56²) | 24 | 24 | 16 | 8 |
| layer1.0.conv2 (64 → 64, 56²) | 48 | 48 | 32 | 24 |
| layer1.1.conv1 (64 → 64, 56²) | 48 | 40 | 32 | 24 |
| layer1.1.conv2 (64 → 64, 56²) | - | 72 | 56 | 40 |
| layer2.0.conv1 (64 → 128, s2) | - | - | 64 | 48 |
| layer2.0.conv2 (128 → 128, 28²) | - | 136 | 96 | 64 |
| layer2.1.conv1 (128 → 128, 28²) | - | 144 | 104 | 72 |
| layer2.1.conv2 (128 → 128, 28²) | - | - | 144 | 104 |
| layer3.0.conv1 (128 → 256, s2) | - | - | - | 104 |
| layer3.0.conv2 (256 → 256, 14²) | - | 272 | 208 | 144 |
| layer3.1.conv1 (256 → 256, 14²) | 256 | 224 | 160 | 96 |
| layer3.1.conv2 (256 → 256, 14²) | - | 288 | 224 | 144 |
| layer4.0.conv1 (256 → 512, s2) | - | - | 240 | 160 |
| layer4.0.conv2 (512 → 512, 7²) | - | 544 | 384 | 224 |
| layer4.1.conv1 (512 → 512, 7²) | 480 | 416 | 288 | 160 |
| layer4.1.conv2 (512 → 512, 7²) | 416 | 384 | 320 | 256 |

## Results (validation; FP32: macro F1 71.04, 50.7 ms on 1 thread, 44.8 MB)

| Model | Params | Macro F1 | Speed-up, 1 / 4 threads | Size (MB) | Energy |
|---|---|---|---|---|---|
| 1.25× (seed 42) | 8.95 M | 71.82 | 1.14× / 1.08× | 35.9 | −12% |
| 1.5× (seed 42) | 7.51 M | 71.82 | 1.12× / 0.95× | 30.1 | −20% |
| **2×** (mean of 3 seeds) | 5.35 M | 70.98 | 1.39× / 1.14× | 21.5 | −25% |
| 3× (seed 42) | 3.49 M | 67.12 | 1.67× / 1.34× | 14.1 | −36% |
| **2× + static PTQ** (3 seeds, final model) | 5.35 M | 70.28 | 10.1× / 7.9× | 5.6 | −90% |
| 2× + QAT (3 seeds) | 5.35 M | 69.83 | 10.1× / 7.9× | 5.6 | −90% |

On test (scored once, after every choice was frozen):
- SVD 2× gets 72.23, against 72.42 for FP32.
- SVD 2× + PTQ gets 71.39: no significant change.
- SVD 3× gets 62.7: significant loss.

## Files

| File | Role |
|---|---|
| [svd_layers.py](svd_layers.py) | the decomposition, MAC count and BatchNorm fusion (also imported by `evaluation/evaluate.py`) |
| [compress_spatial_svd.py](compress_spatial_svd.py) | calibration, rank selection, BN recalibration, fine-tuning; `--report` writes the per-run reports |
| [quantize_ptq.py](quantize_ptq.py), [qat_svd.py](qat_svd.py) | SVD 2× + INT8 static PTQ / QAT |
| [plot_simple.py](plot_simple.py), [plot_process.py](plot_process.py), [comparaison/](comparaison/) | figures |
| `results/svd<t>_seed<s>/` | config, ranks, metrics, training history, layer sensitivity, logs |
| `results/evaluation*/` | CPU evaluations (`evaluation_int8`: + INT8; `*_test`: test split) |
| `models/` | saved models: `*_selected` and `*_epoch10` (.pt, .ts) and the INT8 files in git; `*_raw.pt`, `*_recal.pt` ignored |

## Reproduce

```bash
python low_rank/spatial_svd/compress_spatial_svd.py --targets 1.25 1.5 2 3 --seeds 42
python low_rank/spatial_svd/compress_spatial_svd.py --targets 2 --seeds 1 2
python low_rank/spatial_svd/quantize_ptq.py --target 2 --seeds 42 1 2
python low_rank/spatial_svd/qat_svd.py --target 2 --seeds 42 1 2
# CPU evaluation: evaluation/evaluate.py (model lists in the main README, section 13–15)
```
