# CP decomposition of ResNet-18

CP decomposition (Lebedev et al., 2015) is the fourth low-rank method, after [spatial SVD](../spatial_svd/),
[Tucker-2](../tucker2/) and [channel SVD](../channel_svd/). It was done in two steps:

1. **CPU speed check** (random weights, no training): CP showed no speed advantage over the other three methods.
2. **Training** at 2× and 3× MAC reduction anyway, to measure its accuracy with the same recipe as the other methods
   (validation only; the test split is never loaded), then the CPU evaluation of the trained models.

**In short:** CP keeps the baseline's macro F1 (no significant change at 2× or 3×) with 2.3–3.5× fewer parameters, and is
1.6–1.8× faster on 1 thread, but it gives **no speed-up on 4 threads** and saves little energy (3×) or costs more (2×).
On this CPU, channel SVD and Tucker-2 are the better low-rank choices.

# Part 1: CPU speed check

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
- **First decision: not trained.**
  - At best it would match Tucker-2's speed.
  - CP fits are known to be hard to recover by fine-tuning.
  - INT8 would add three unbounded intermediate activations per conv; Tucker-2 already lost 26 points with two.
- **Finding:** CP minimizes MACs and parameters (about 5% fewer than the others at 3×), but not CPU latency.
- It was then trained anyway, to complete the accuracy comparison (Part 2).

# Part 2: training (2× and 3×)

## What was done

The script is [compress_cp.py](compress_cp.py). Everything except the factorization is shared with the other three
methods: same layers, calibration images, rank selection, BatchNorm recalibration and fine-tuning.

1. **Fit, per layer and candidate rank:**
   - **CP-ALS** on the 3×3 weight tensor (float64, GPU): the four factors are updated in turn by least squares. There is
     no library (tensorly is not installed).
   - **Data-aware refit:** the last 1×1 conv is refitted by ridge least squares on the real outputs of the original
     conv, on 3/4 of the calibration images (as for spatial SVD and Tucker-2).
   - **Error of a candidate:** relative output error on the held-out 1/4 of the calibration images.
2. **Structural check:** CP has no exact full rank, so instead each 4-conv chain is checked to equal a plain 3×3 conv
   with the CP-reconstructed weight (TF32 off). All 16 layers pass, between 6e-8 and 3.4e-7.
3. **Rank selection:** the greedy walk on the (MACs, error) lower convex hull of each layer, as in spatial SVD. A
   layer may also stay undecomposed.
4. **Rebuild, BatchNorm recalibration, 10 epochs of fine-tuning;** the epoch with the best validation macro F1 is kept.

## Parameters

| Parameter | Value |
|---|---|
| Layers | the 16 block 3×3 convs; stem, shortcuts and `fc` untouched |
| MAC targets | 2× and 3× on the 16 block convs (runs `cp200_seed42`, `cp300_seed42`) |
| CP-ALS | at most 200 sweeps, stop when the relative weight error changes by < 1e-7, ridge 1e-9 × trace of the Gram matrix |
| ALS initialization | leading singular vectors of each mode unfolding, completed by random columns (fixed seed 0) when R exceeds the mode size; deterministic |
| Refit ridge | 1e-4 × mean diagonal |
| Candidate ranks | about 32 per layer: steps of max(8, R_break / 32) rounded to 8, up to R_break, the rank at which the four convs cost as much as the original conv |
| Candidate ranks found | 8–272 (64-ch layers), 16–560 (128-ch), 32–1,120 (256-ch), 72–2,232 (512-ch) |
| Calibration | the 2,000 stratified train images of spatial SVD (seed 42); fit on 3/4, error on 1/4 |
| Fine-tuning | 10 epochs, Adam lr 1e-4, cosine schedule, best validation macro F1 kept |
| Seed | 42 |
| Candidate search time | about 80 min on the A40 (the three 512→512 layers take about 16 min each); fine-tuning and saving about 6 min per target |

## Results

![CP pipeline and validation F1 per stage](results/cp_pipeline.png)

The figure is made by [plot_cp_pipeline.py](plot_cp_pipeline.py).

### Size and MACs

| Run | MAC cut, block convs | GMACs, whole model | Params | Layers decomposed |
|---|---|---|---|---|
| FP32 | 1× | 1.821 | 11.18 M | 0 |
| `cp200_seed42` | 2.007× | 0.980 (1.86× fewer) | 4.80 M | 14 of 16 |
| `cp300_seed42` | 3.019× | 0.700 (2.60× fewer) | 3.24 M | 16 of 16 |

### Selected ranks

The MAC cut of a layer is its original MACs divided by the MACs of its four convs.

| Layer | C → N | Break-even rank | 2×: rank (MAC cut) | 3×: rank (MAC cut) |
|---|---|---|---|---|
| layer1.0.conv1 | 64 → 64 | 275 | 48 (5.7×) | 32 (8.6×) |
| layer1.0.conv2 | 64 → 64 | 275 | 96 (2.9×) | 56 (4.9×) |
| layer1.1.conv1 | 64 → 64 | 275 | 96 (2.9×) | 48 (5.7×) |
| layer1.1.conv2 | 64 → 64 | 275 | 160 (1.7×) | 112 (2.5×) |
| layer2.0.conv1 | 64 → 128 | 187 | not decomposed | 120 (1.6×) |
| layer2.0.conv2 | 128 → 128 | 562 | 352 (1.6×) | 224 (2.5×) |
| layer2.1.conv1 | 128 → 128 | 562 | 320 (1.8×) | 224 (2.5×) |
| layer2.1.conv2 | 128 → 128 | 562 | 384 (1.5×) | 272 (2.1×) |
| layer3.0.conv1 | 128 → 256 | 379 | not decomposed | 216 (1.8×) |
| layer3.0.conv2 | 256 → 256 | 1,138 | 640 (1.8×) | 448 (2.5×) |
| layer3.1.conv1 | 256 → 256 | 1,138 | 448 (2.5×) | 320 (3.6×) |
| layer3.1.conv2 | 256 → 256 | 1,138 | 544 (2.1×) | 384 (3.0×) |
| layer4.0.conv1 | 256 → 512 | 763 | 504 (1.5×) | 336 (2.3×) |
| layer4.0.conv2 | 512 → 512 | 2,290 | 1,152 (2.0×) | 864 (2.7×) |
| layer4.1.conv1 | 512 → 512 | 2,290 | 792 (2.9×) | 504 (4.5×) |
| layer4.1.conv2 | 512 → 512 | 2,290 | 648 (3.5×) | 432 (5.3×) |

### Validation metrics (%, seed 42, GPU)

| Run | Stage | Macro F1 | Accuracy | Balanced acc. | Melanoma recall | Macro AUC |
|---|---|---|---|---|---|---|
| FP32 (reference: `baseline_reference.json`) | | 71.04 | 82.18 | 71.50 | 66.47 | 96.34 |
| 2× | after CP fit | 66.13 | 81.72 | 63.59 | 34.68 | 95.54 |
| 2× | after BN recalibration | 66.89 | 78.13 | 66.46 | 53.76 | 94.41 |
| 2× | fine-tuned (epoch 10) | 69.95 | 79.90 | 73.84 | 74.57 | 96.35 |
| 3× | after CP fit | 58.75 | 77.81 | 55.31 | 19.08 | 94.55 |
| 3× | after BN recalibration | 66.45 | 78.52 | 65.81 | 53.18 | 94.08 |
| 3× | fine-tuned (epoch 10) | 72.04 | 81.01 | 76.14 | 76.88 | 96.43 |

- **The CP fit keeps the model close to FP32 before any training.** At 2×, F1 is 66.1 right after decomposition; channel
  SVD scored 37.8 at the same target. At 3×: 58.8 against 23.8.
- **Fine-tuning first lowers F1, then recovers it.** In epochs 1–6, F1 falls to about 44–62, then climbs. Both runs
  kept epoch 10 and were still improving, so 10 epochs may be too few for CP.
- **3× ends above FP32 (72.04 against 71.04) and above 2× (69.95)** on the GPU. This is one seed, and validation F1
  moves by 3–4 points from one epoch to the next: the CPU evaluation below finds no significant difference from FP32.
- **CP-ALS is not monotone in rank.** For example, layer1.0.conv1 has output error 0.004 at rank 56 but 0.046 at rank 64
  (a poor local optimum). The convex-hull rank selection skips such candidates.
- **Saved models:** the fused and unfused difference is 2.9e-05 for both runs, as for the other methods.

### CPU evaluation (validation, 1,532 images)

[evaluation/evaluate.py](../../evaluation/evaluate.py), the protocol of every model of the project (main README,
section 5): fused + TorchScript, batch 1, 1 and 4 threads, 3 interleaved repeats, FP32 timed in the same session
(50.6 ms on 1 thread, 14.7 ms on 4). Performance on the CPU, with 95% bootstrap CIs and a paired bootstrap against FP32.
Every model passed the fused-vs-unfused check (100% identical predictions, max logit difference ≤ 3.6e-05) and matches
its training-time validation accuracy within 2 images.

| Model | Macro F1 (95% CI) | ΔF1 vs FP32 (p) | Melanoma recall | Size (MB) | Speed-up 1T / 4T | Throughput 1T | Energy |
|---|---|---|---|---|---|---|---|
| FP32 | 71.04 (66.3–75.0) | – | 66.5 | 44.8 | 1× / 1× | 21.3 img/s | 3.35 Wh/1000 |
| 2×, BN recalibrated | 66.98 | −4.1 (0.024) | 53.8 | 19.3 | 1.46× / 1.11× | −23% | +29% |
| **2×, fine-tuned** | 69.89 (65.3–73.5) | −1.2 (0.56) | 74.6 (+8.1, p=0.002) | 19.3 | 1.57× / 0.95× | −21% | **+27%** |
| 3×, BN recalibrated | 66.44 | −4.6 (0.018) | 52.6 | 13.1 | 1.80× / 1.03× | +5% | −3% |
| **3×, fine-tuned** | 71.98 (67.8–75.6) | +0.9 (0.61) | 77.5 (+11.0, p<0.01) | 13.1 | 1.81× / 0.97× | +6% | −6% |

- **Accuracy:** after fine-tuning, no significant change in macro F1 or AUC at 2× or 3×; balanced accuracy rises
  significantly at 3× (+4.7 points, p=0.032), not at 2× (+2.3, p=0.32); melanoma
  recall rises significantly at both. Plain accuracy drops at 2× (−2.4 points, p=0.008), not at 3× (−1.1, p=0.25).
  Before fine-tuning (BN recalibrated only), both lose 4–5 points of macro F1 (significant).
- **1 thread:** 1.57× and 1.81× faster, as predicted by the speed check of Part 1 (1.45× and 1.68×).
- **4 threads: no speed-up** (0.95–1.11×; the three repeats vary by about ±1.5 ms). The other low-rank methods reach
  1.1–1.4× on 4 threads.
- **Energy:** CodeCarbon estimates energy from the run time of a separate throughput run, in which CP is slower than
  FP32 at 2× (−21% images/s, despite its lower latency on single images): **+27% energy at 2×**, −6% at 3×. Channel
  SVD saves 25% and 33% at the same targets.

The four low-rank methods at the same targets (validation, after fine-tuning; spatial SVD 2× and Tucker-2 2×: mean of
3 seeds, the rest seed 42; each from its own CPU session):

| Method | 2×: macro F1, speed-up 1T / 4T, energy | 3×: macro F1, speed-up 1T / 4T, energy | Params 2× / 3× |
|---|---|---|---|
| Spatial SVD | 70.98, 1.39× / 1.14×, −25% | 67.12, 1.67× / 1.34×, −36% | 5.35 / 3.49 M |
| Tucker-2 | **71.78**, 1.56× / 1.12×, −24% | **72.47**, **1.85×** / 1.24×, −32% | 4.78 / 3.07 M |
| Channel SVD | 70.97, 1.42× / 1.14×, −25% | 69.80, 1.81× / **1.43×**, −33% | 4.86 / 3.26 M |
| CP | 69.89, **1.57×** / 0.95×, +27% | 71.98, 1.81× / 0.97×, −6% | 4.80 / 3.24 M |

No macro-F1 change in this table is significant against FP32 (the largest, spatial SVD 3× at −3.9 points, has p = 0.07).

## Files

| File | Role |
|---|---|
| [speed_check_cp.py](speed_check_cp.py) | Part 1: builds, fuses and times the models (reuses `low_rank/tucker2/speed_check.py`) |
| [compress_cp.py](compress_cp.py) | Part 2: CP-ALS fit, refit, rank selection, recalibration and fine-tuning |
| [plot_cp_pipeline.py](plot_cp_pipeline.py) | the pipeline figure, `results/cp_pipeline.png` |
| `results/layer_candidates.json`, `candidates.log` | every candidate rank of every layer, with its output and weight error (cached; reused on rerun) |
| `results/calibration_subset.csv`, `baseline_reference.json` | calibration images and the FP32 reference |
| `results/cp200_seed42/`, `cp300_seed42/` | config, chosen ranks, metrics, training history, layer sensitivity, summary, log |
| `results/run_seed42.log` | console log of the training run |
| `results/evaluation/` | CPU evaluation: per-model metrics and plots, `comparison/` tables, `run_info.json` |
| `results/evaluation.log` | console log of the CPU evaluation (`evaluation_interrupted.log`: a first run stopped before timing) |
| `results/speed_check.md`, `speed_check.csv` | the table above, with GMACs, parameters and ranks |
| `results/speed_check_runs.csv` | every timing run |
| `results/speed_check.log` | console log |
| `models/`, `results/work/` | trained and random-weight models, and timing scratch (gitignored) |

## Reproduce

```bash
CUDA_VISIBLE_DEVICES="" python low_rank/cp/speed_check_cp.py   # Part 1, about 20 min on the CPU
python low_rank/cp/compress_cp.py --targets 2 3                 # Part 2, GPU: about 80 min search + fine-tuning
python low_rank/cp/plot_cp_pipeline.py                          # the pipeline figure
CUDA_VISIBLE_DEVICES="" python evaluation/evaluate.py --models fp32 cp200_seed42_recal cp200_seed42 \
    cp300_seed42_recal cp300_seed42 --results-dir low_rank/cp/results/evaluation   # CPU, about 90 min
```
