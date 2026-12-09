# Channel-wise SVD of ResNet-18 (low-rank factorization)

Channel-wise SVD (Zhang et al., 2016, linear case) applied to the fine-tuned FP32 ResNet-18 baseline on HAM10000. It
is the third low-rank method, after [spatial SVD](../spatial_svd/) and [Tucker-2](../tucker2/), and uses the same layers,
calibration images, rank selection and fine-tuning. Only the factorization changes.

It was run after the test rounds, in FP32 only (no INT8), with seed 42 only. It is **not yet scored on the test split**,
and it does not replace the final model. Summary in the main [README](../../README.md), section 13.

## What was done

Each of the 16 3×3 convolutions W (C → N) inside the 8 BasicBlocks is replaced by two convolutions, with no
nonlinearity between them:

```
3×3 conv C → N   becomes   3×3 conv C → r   weight PᵀW   (stride and padding of the original)
                           1×1 conv r → N   weight P     (N × r)
```

W is replaced by P Pᵀ W: the N output channels are kept in an r-dimensional subspace. Compared with the other two
methods:
- spatial SVD splits the 3×3 kernel into 3×1 + 1×3;
- Tucker-2 also compresses the C input channels (1×1, 3×3, 1×1). Channel SVD is Tucker-2 with the input channels left
  uncompressed, so it has one fewer conv per layer.

**How P is chosen.** Let u be the 3×3 input patch at one position and y = W u the N outputs. The best rank-r replacement
for the data, min E‖W u − W′ u‖², is W′ = P Pᵀ W, where P holds the top-r eigenvectors of E[y yᵀ] (reduced-rank
regression). So P is the PCA of the original conv's outputs on the calibration images.
- It is already optimal, so a least-squares refit (used by the other two methods) would return P itself. There is none.
- At full rank (r = N), P Pᵀ = I and the pair is exact.

Pipeline ([compress_channel_svd.py](compress_channel_svd.py)):
1. **Calibration.** The 2,000 train images of spatial SVD, checked image by image: fit 3/4, held out 1/4.
2. **Per layer:** E[y yᵀ] on the fitting part and its eigenvectors. For each candidate rank, the relative output error
   on the held-out part; the error of the plain SVD of the weights is logged too.
3. **Rank selection:** the greedy walk on the (MACs, error) lower convex hulls under one MAC budget, as for spatial SVD.
4. **Rebuild, then BatchNorm recalibration** on the 2,000 calibration images.
5. **Fine-tuning:** 10 epochs; the epoch with the best validation macro F1 is kept.
6. **Diagnostics:** each layer decomposed alone, scored on the train calibration subset.
7. **CPU evaluation** with `evaluation/evaluate.py` on validation.

**Checks** (the run stops on failure):
- the FP32 checkpoint reproduces its result, and the calibration subset is identical to spatial SVD's;
- the full-rank pair is exact (relative error < 1e-4, measured with TF32 off);
- the output shape is right, and the MAC count equals torch_pruning's;
- BN recalibration is reproducible;
- fused + TorchScript logits are within 1e-3 of the unfused model, and saved files reload identically;
- the protected files are unchanged.

## Parameters

| Parameter | Value |
|---|---|
| Layers decomposed | the 16 block 3×3 convs |
| MAC targets (block convs) | 1.25×, 1.5×, 2×, 3× (achieved 1.27×, 1.50×, 2.03×, 3.00×) |
| Candidate ranks | multiples of 8, while 3×3 (C → r) + 1×1 (r → N) costs fewer MACs than the original; full rank = N |
| MACs of a pair | (9·r·C + r·N) · H_out · W_out |
| Calibration | 2,000 train images, ≥ 50 per class, seed 42, fit 3/4, held out 1/4 |
| Refit | none (the eigenvector basis is already the optimum) |
| BatchNorm | re-estimated on the 2,000 calibration images |
| Fine-tuning | 10 epochs, Adam, lr 1e-4, cosine, batch 32, class-weighted cross-entropy, strong augmentation ([svd_config.yaml](../spatial_svd/svd_config.yaml)) |
| Checkpoint kept | best validation macro F1 |
| Seed | 42 |

Chosen rank r per layer (`-` = not decomposed). Source: `results/csvd<t>_seed42/svd_ranks.json`.

| Layer (C → N, input size) | 1.25× | 1.5× | 2× | 3× |
|---|---|---|---|---|
| layer1.0.conv1 (64 → 64, 56²) | 16 | 16 | 8 | 8 |
| layer1.0.conv2 (64 → 64, 56²) | 32 | 32 | 24 | 16 |
| layer1.1.conv1 (64 → 64, 56²) | 32 | 32 | 24 | 16 |
| layer1.1.conv2 (64 → 64, 56²) | - | 48 | 40 | 24 |
| layer2.0.conv1 (64 → 128, s2) | - | 88 | 72 | 56 |
| layer2.0.conv2 (128 → 128, 28²) | - | 80 | 64 | 40 |
| layer2.1.conv1 (128 → 128, 28²) | - | - | 72 | 56 |
| layer2.1.conv2 (128 → 128, 28²) | - | - | 88 | 56 |
| layer3.0.conv1 (128 → 256, s2) | - | 160 | 128 | 96 |
| layer3.0.conv2 (256 → 256, 14²) | - | 176 | 136 | 96 |
| layer3.1.conv1 (256 → 256, 14²) | 160 | 128 | 96 | 64 |
| layer3.1.conv2 (256 → 256, 14²) | - | 160 | 120 | 80 |
| layer4.0.conv1 (256 → 512, s2) | 288 | 240 | 184 | 128 |
| layer4.0.conv2 (512 → 512, 7²) | 360 | 288 | 184 | 112 |
| layer4.1.conv1 (512 → 512, 7²) | 248 | 192 | 120 | 64 |
| layer4.1.conv2 (512 → 512, 7²) | 312 | 272 | 216 | 152 |

## Results (validation, seed 42; FP32 macro F1 71.04, 51.8 ms on 1 thread in this session)

| Model | Params | Macro F1 | Change vs FP32 (p) | Melanoma recall | Speed-up, 1 / 4 threads | Size (MB) | Energy |
|---|---|---|---|---|---|---|---|
| 1.25× | 8.20 M | 71.27 | +0.2 (0.90) | 72.8 | 1.20× / 1.12× | 32.9 | −9% |
| 1.5× | 6.68 M | **72.02** | +1.0 (0.52) | 75.7 | 1.33× / 1.16× | 26.8 | −17% |
| 2× | 4.86 M | 70.97 | −0.1 (0.98) | 72.3 | 1.42× / 1.14× | 19.5 | −25% |
| 3× | 3.26 M | 69.80 | −1.2 (0.50) | 74.0 | 1.81× / 1.43× | 13.1 | −33% |

Macro F1 before fine-tuning:
- after BN recalibration: 64.92 / 65.51 / 62.65 / 60.30 at 1.25 / 1.5 / 2 / 3×;
- straight after the factorization, before recalibration (GPU): 37.8 at 2× and 23.8 at 3×.

- **No significant change vs FP32** at any target, with a 1.2–1.8× speed-up on 1 thread. Fine-tuning is essential.
- **Compared with the other low-rank methods:**
  - as accurate as spatial SVD up to 2×, slightly faster at every target, and clearly better at 3× (69.8 vs 67.1);
  - below Tucker-2 at 2× and 3×, in both macro F1 and speed.
- **Limits:** one seed and no test result yet.

## Files

| File | Role |
|---|---|
| [compress_channel_svd.py](compress_channel_svd.py) | everything up to the fine-tuned model (about 6 min per target on the GPU) |
| `results/layer_candidates.json`, `candidates.log` | per-layer candidates: rank, MACs, error, plain-SVD error |
| `results/csvd<t>_seed42/` | config, ranks, metrics, training history, layer sensitivity, summary, log |
| `results/evaluation/` | CPU evaluation on validation (`evaluation.log`) |
| `results/run_seed42.log` | training log (`run_seed42_failed_tf32_check.log`: first attempt, stopped by the exactness check under TF32) |
| `models/` | saved models (gitignored) |

## Reproduce

```bash
python low_rank/channel_svd/compress_channel_svd.py --targets 1.25 1.5 2 3
MODELS="fp32 csvd125_seed42_recal csvd125_seed42 csvd150_seed42_recal csvd150_seed42 csvd200_seed42_recal \
    csvd200_seed42 csvd300_seed42_recal csvd300_seed42"
CUDA_VISIBLE_DEVICES="" python evaluation/evaluate.py --results-dir low_rank/channel_svd/results/evaluation --models $MODELS
```
