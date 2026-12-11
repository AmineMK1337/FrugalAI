# FrugalAI

Skin-lesion classification on HAM 10000 with a fine-tuned ResNet-18. This page summarizes the work so far: the data split, fine-tuning, and the evaluation of the FP32 baseline against its INT8 versions: weight-only quantization, per-channel and per-tensor ([quantization/ptq/weight_only/](quantization/ptq/weight_only/)), static post-training quantization ([quantization/ptq/static/](quantization/ptq/static/)), and quantization-aware training ([quantization/qat/](quantization/qat/)), plus four pruning methods in FP32: structured filter pruning ([pruning/structured/filter/](pruning/structured/filter/)), unstructured weight pruning ([pruning/unstructured/](pruning/unstructured/)), whole-block pruning ([pruning/structured/whole_block/](pruning/structured/whole_block/)) and residual-branch pruning ([pruning/structured/residual_branch/](pruning/structured/residual_branch/)), and four low-rank methods in FP32: spatial SVD ([low_rank/spatial_svd/](low_rank/spatial_svd/)), Tucker-2 ([low_rank/tucker2/](low_rank/tucker2/)), channel-wise SVD ([low_rank/channel_svd/](low_rank/channel_svd/)) and CP decomposition ([low_rank/cp/](low_rank/cp/)), all in section 13. Section 12 compares all of them, and section 14 combines the best low-rank model with INT8 quantization; a paper-style comparison of every method is in [evaluation/tables/comparison_table.pdf](evaluation/tables/comparison_table.pdf).

Status: quantization, pruning and low-rank factorization (spatial SVD) are done, each on its own, and the first combination, spatial SVD 2× + INT8 static PTQ, gives the fastest and smallest model so far (section 14: 10× faster, 8× smaller). The chosen setting of every method is confirmed on 3 seeds (see [Seed coverage](#seed-coverage) in section 12). Sections 4–14 are on the **validation** split, which was used for every choice. All models were then evaluated once on the held-out **test** split (section 15): the final model, **spatial SVD 2× + INT8 static PTQ**, keeps the FP32 macro F1 and balanced accuracy on test.

### Repository layout

Each technique keeps its scripts, models and its own evaluation together; `evaluation/` holds only what all techniques share.

```
resnet18_finetunning/           FP32 fine-tuning of ResNet-18 (the baseline)
quantization/
  ptq/weight_only/              weight-only INT8 (per-channel, per-tensor), bit-width sweep
  ptq/static/                   static PTQ (W8A8)
  ptq/results/evaluation/       CPU evaluation of FP32, weight-only and static PTQ
  qat/                          quantization-aware training; results/evaluation_seeds/ = its CPU evaluation
pruning/
  unstructured/                 magnitude pruning;            results/evaluation/
  structured/filter/            filter pruning;               results/evaluation/
  structured/whole_block/       whole-block pruning;          results/evaluation/, results/evaluation_seeds/
  structured/residual_branch/   residual-branch pruning;      results/evaluation/, results/evaluation_seeds/
  structured/block_scoring.py   ranking code shared by the two block methods
low_rank/
  spatial_svd/                  spatial SVD of the block convs; results/evaluation/, evaluation_seeds/;
                                SVD 2× + INT8 (quantize_ptq.py, qat_svd.py): results/ptq/, results/qat/,
                                results/evaluation_int8/
  tucker2/                      Tucker-2: speed check, fine-tuning, INT8 PTQ, evaluation
  channel_svd/                  channel-wise SVD of the block convs; results/evaluation/
  cp/                           CP decomposition: speed check, training; results/evaluation/
evaluation/                     shared by every technique
  evaluate.py                   the CPU evaluation protocol (section 5)
  plot_results.py               the evaluation plots
  tables/                       comparison of all methods (comparison_table.pdf)
```

## 1. Dataset

[HAM10000](https://doi.org/10.7910/DVN/DBW86T): 10,015 dermoscopy images of 7,470 lesions in 7 classes. The classes are heavily imbalanced:

| nv | mel | bkl | bcc | akiec | vasc | df |
|---|---|---|---|---|---|---|
| 6,705 | 1,113 | 1,099 | 514 | 327 | 142 | 115 |

## 2. Train / validation / test split

`make_splits.py` builds one fixed split that every run uses:

- **Split by lesion, not by image.** A lesion often has several images, and all of them land in the same partition. This stops near-duplicate images from leaking from training into evaluation. HAM10000 has no patient ID, so splitting by patient is not possible.
- **Stratified by diagnosis**, seed 42. Lesions are split 70% train, then the remaining 30% is halved into validation and test.

| Partition | Images | Lesions |
|---|---|---|
| Train | 6,981 | 5,229 |
| Validation | 1,532 | 1,120 |
| Test | 1,502 | 1,121 |

All 7 classes appear in every partition. Each class's share of every partition is within 0.53 percentage points of its share of the full dataset. The script checks the dataset and the split before writing anything, and all checks passed ([integrity_report.txt](resnet18_finetunning/splits/integrity_report.txt)). It also records SHA-256 hashes of the split files ([split_config.json](resnet18_finetunning/splits/split_config.json)).

## 3. Fine-tuning

`finetune_resnet18.py` fine-tunes an ImageNet-pretrained ResNet-18. Both runs share these settings:

- 224×224 input, batch 32, 25 epochs, Adam with learning rate 1e-4, seed 42
- **Class-weighted cross-entropy** to counter the class imbalance
- **Strong augmentation:** rotation at any angle, horizontal and vertical flips, random crops covering 60–100% of the image, and colour jitter. Dermoscopy images have no natural "up" direction, so none of these change the diagnosis.
- The checkpoint with the lowest validation loss is kept.

The two runs differ in a single setting, the learning-rate schedule:

| Run | Config | Learning-rate schedule |
|---|---|---|
| strong_aug | [strong_aug.yaml](resnet18_finetunning/configs/strong_aug.yaml) | constant 1e-4 |
| strong_cosine25 | [strong_cosine25.yaml](resnet18_finetunning/configs/strong_cosine25.yaml) | cosine, decaying from 1e-4 to ~0 |

Both runs trained on an NVIDIA A40 in about 18 minutes each.

## 4. Results (validation set, 1,532 images)

| Run | Accuracy | Macro F1 | Weighted F1 | Melanoma recall | Best epoch | Best val loss |
|---|---|---|---|---|---|---|
| strong_aug | 79.9% | 0.678 | 0.809 | 61.3% | 19 | 0.609 |
| **strong_cosine25** | **82.2%** | **0.710** | **0.827** | **66.5%** | 19 | **0.553** |

The cosine schedule beats the constant learning rate on every overall metric, with the same augmentation and the same number of epochs. Per class, it improves F1 on six of the seven classes; the exception is vasc (0.76 against 0.78), which has only 22 validation images.

These scores are on the validation set, which was also used to pick the best epoch, so they are slightly optimistic. The test set (1,502 images) was used only once, for the final evaluation of every model (section 15); the baseline scores 72.42 macro F1 there.

Each run's folder in [resnet18_finetunning/results/](resnet18_finetunning/results/) contains:
- per-class classification reports
- confusion matrices, as counts and normalized
- the training history for every epoch
- Grad-CAM maps for 5 correct and 5 incorrect predictions
- the exact config and software environment

## 5. Evaluation machine and thread protocol

All five models (FP32 baseline, weight-only INT8 per-channel, weight-only INT8 per-tensor, INT8 static PTQ, INT8 QAT) are evaluated by [evaluation/evaluate.py](evaluation/evaluate.py) on the same validation images, on the same machine, on the CPU only, and in the same format, so the only difference between models is the precision (FP32 or INT8). The exact settings and file hashes of each run are saved in [quantization/ptq/results/evaluation/run_info.json](quantization/ptq/results/evaluation/run_info.json) (FP32, weight-only and static PTQ) and [quantization/qat/results/evaluation_seeds/run_info.json](quantization/qat/results/evaluation_seeds/run_info.json) (QAT, three training seeds, with FP32 re-measured in the same session).

### The virtual machine

| Component | Value |
|---|---|
| Type | KVM virtual machine |
| CPU | Intel Xeon Gold 6348 @ 2.60 GHz, 32 vCPUs (1 thread per vCPU), AVX-512 with VNNI (INT8 instructions) |
| Memory | 62 GB |
| GPU | NVIDIA A40-24Q (virtual GPU): used for fine-tuning only, not for evaluation |
| OS | Ubuntu 23.10, Linux kernel 6.5 |
| Software | Python 3.11.6, PyTorch 2.12.0, quantized backend `x86` |

The VM exposes no power counter: there is no RAPL for the CPU, and the virtual GPU does not report power. Energy and CO₂e are therefore estimated by CodeCarbon, not measured (see below).

### Same format for every model: fused + TorchScript

Every model runs as TorchScript with each convolution fused with its BatchNorm and ReLU. The FP32 and weight-only models are loaded into `torchvision.models.quantization.resnet18` (`quantize=False`), fused with `fuse_model()` and traced with `torch.jit.trace`; the static PTQ and QAT models are already fused INT8 TorchScript. Before anything is measured, each fused model is compared with its unfused version on the validation set: predictions are 100% identical and logits differ by at most 3e-5 (float rounding) ([fused_vs_unfused_check_validation.csv](quantization/ptq/results/evaluation/comparison/performance/fused_vs_unfused_check_validation.csv)). Model size is still the size of each model's original file.

### Measuring at 1 and 4 threads

The thread count is the number of CPU cores PyTorch uses for one inference (`torch.set_num_threads`). Latency, throughput and peak memory depend on it, so each is measured at 1 and 4 threads. Energy and CO₂e are measured at 1 thread. Accuracy and the other performance metrics, file size and FLOPs do not depend on it, so they are computed once.

- **Main protocol: 1 thread.** It is the most stable and reproducible setting, close to a small device. The 4-thread results show how each model scales on a multi-core CPU.
- **One shared function** measures every model, with the same steps and settings.
- **One fresh process per measurement.** Each combination of model and thread count runs in a new Python process, so no cache or memory is carried over between runs. Inter-op parallelism is fixed at 1 thread.
- **3 repeats, interleaved.** The runs go repeat → thread count → model, all back to back in one session. A slowdown of the machine at one moment therefore affects every model, not just one. The reported value is the median of the 3 repeats.
- **Same inputs.** The validation images are decoded once and saved, and every run reads the same tensors.

In each run:

| Metric | How it is measured |
|---|---|
| Latency | One image (batch 1): 30 warm-up runs, then 200 timed runs. Median and 95th percentile, in ms. |
| Peak RAM | Increase in the process's resident memory (psutil, sampled every millisecond) while loading the model and running the batch-1 warm-up, in MB. |
| Throughput | All 1,532 validation images in batches of 32, in images per second. |
| Energy and CO₂e | At 1 thread: CodeCarbon (offline, process mode) over whole passes of the validation set (batch 32) lasting at least 60 s, scaled to 1,000 images. CO₂e uses Tunisia's grid intensity, 564 gCO₂e/kWh. |

**Limit of the energy estimate:** without a power counter, CodeCarbon assumes about 250 W per thread in use. Energy is therefore roughly that power × run time: it is an estimate, useful to compare models, not a measured value.

To rerun the evaluation (validation split):

```
python evaluation/evaluate.py
```

Results and plots are written to `evaluation/results/` by default (the weight-only and static PTQ results are kept in [quantization/ptq/results/evaluation/](quantization/ptq/results/evaluation/), and QAT in [quantization/qat/results/evaluation_seeds/](quantization/qat/results/evaluation_seeds/)), by model (`fp32`, `weight_only_per_channel`, `weight_only_per_tensor`, `ptq_static`; `qat`, `qat_seed1`, `qat_seed2`) and metric type (`performance`, `efficiency`, `environment`), with cross-model comparisons in `comparison/`. Every quantized model is compared with FP32: its plots show FP32 next to it, `performance/change_vs_fp32` shows each metric's change with a paired-bootstrap CI and p-value, and each metric folder has a `vs_fp32_<split>.csv` table. Performance metrics are accuracy, balanced accuracy (= macro recall), precision, specificity, F1, AUC (macro) and melanoma recall, each with a 95% bootstrap CI.

`--models` picks which models to evaluate and `--results-dir` where to write them. The pruned models are evaluated this way in their own session, with FP32 re-measured there as the timing reference (section 8). FLOPs and parameters are counted on each model's own architecture.

## 6. Static post-training quantization (PTQ) and quantization-aware training (QAT)

### Static PTQ

[quantization/ptq/static/ptq_static.py](quantization/ptq/static/ptq_static.py) quantizes the FP32 baseline without any training (eager mode, x86 backend): Conv+BN+ReLU are fused, observers record the activation ranges on 1,000 training images (class-stratified sample, evaluation preprocessing), then weights (per-channel symmetric INT8) and activations (per-tensor INT8, `reduce_range=True`) are converted to INT8. The choice of the 1,000 images moves accuracy by a few tenths of a point, so the script calibrates three samples (seeds 42, 1, 2): macro F1 70.72, 71.00 and 70.32 (FP32 71.04). The seed-42 model is saved as [resnet18_static_int8.pt](quantization/ptq/static/) (TorchScript) and evaluated below. Results per seed: [quantization/ptq/static/results/](quantization/ptq/static/results/).

### QAT


[quantization/qat/qat.py](quantization/qat/qat.py) fine-tunes the FP32 baseline (strong_cosine25) with fake quantization, so the model learns to work with INT8 weights and activations: x86 backend, per-channel symmetric INT8 weights, per-tensor INT8 activations with `reduce_range=True`. Train split: QAT training and observer initialization. Validation split: monitoring each epoch only. The test set is not used.

**Starting point.** The observers (which set the INT8 scales) are initialized on 1,000 training images, so training starts from a working INT8 model.

**3-phase schedule, 10 epochs, training seeds 42, 1 and 2** (`--seed`; every seed starts from the same seed-42 static-PTQ ranges, so only the training randomness differs). Weights train in every phase, with class-weighted cross-entropy, strong augmentation, batch 32 and Adam.

| Epochs | Phase | Learning rate | BatchNorm statistics | Observers (scales, zero points) |
|---|---|---|---|---|
| 1–2 | Adaptation | 1e-5, constant | updating | updating |
| 3–7 | Fine-tuning | cosine decay from 1e-5 | updating | updating |
| 8–10 | Stabilization | cosine continues toward 0 | frozen | disabled |

**Saved models.** [resnet18_qat_int8.pt](quantization/qat/) (seed 42), `resnet18_qat_int8_seed1.pt` and `resnet18_qat_int8_seed2.pt` are the final models (epoch 10); no epoch is picked on validation. Per-epoch logs, the training curves and the settings are in [quantization/qat/results/](quantization/qat/results/) (seed 42) and its `seed1/` and `seed2/` folders.

The three QAT models are evaluated together with FP32 in their own session:

```
python evaluation/evaluate.py --models fp32 qat qat_seed1 qat_seed2 --results-dir quantization/qat/results/evaluation_seeds
python quantization/qat/plot_latency.py     # latency summary figure
python quantization/qat/plot_seed_mean.py   # QAT vs FP32, mean of the 3 seeds, one summary figure
python quantization/qat/plot_simple.py      # simple bar plots: accuracy, size, speed, energy (for slides)
```

Figures: [latency_summary_validation.png](quantization/qat/results/evaluation_seeds/latency_summary_validation.png), [qat_mean_of_3_seeds_validation.png](quantization/qat/results/evaluation_seeds/qat_mean_of_3_seeds_validation.png) and the simple plots in [simple/](quantization/qat/results/evaluation_seeds/simple/). Older single-seed QAT evaluations were deleted; only the 3-seed session is kept.

**Why three seeds.** One fine-tuning run is a single draw: the image order and the augmentation are random, and on 1,532 validation images that alone moves macro F1 by about ±2 points (the three FP32 controls of section 8 range from 70.98 to 73.19). A difference between two models smaller than that cannot be attributed to the method with one run. Repeating with seeds 42, 1 and 2 gives the mean and the spread, and a result is called significant only when it is significant in all three seeds, in the same direction. Seeds are used for every method that trains (QAT, pruning fine-tuning) at its best setting; static PTQ has no training, so its three seeds are three calibration sets.

## 7. Results: FP32 baseline vs quantized models (validation set, 1,532 images)

From [quantization/ptq/results/evaluation/comparison/](quantization/ptq/results/evaluation/comparison/) and, for QAT, [quantization/qat/results/evaluation_seeds/comparison/](quantization/qat/results/evaluation_seeds/comparison/) (mean of training seeds 42, 1, 2; speed-up and energy against the FP32 model re-measured in that session). CPU, fused + TorchScript, latency at 1 thread (main protocol).

| Model | Accuracy | Macro F1 | Melanoma recall | Size (MB) | Latency (ms), 1 / 4 threads | Speed-up, 1 / 4 threads | Peak RAM vs FP32 | Energy / 1,000 images (Wh, estimate) |
|---|---|---|---|---|---|---|---|---|
| FP32 baseline | 82.18 | 71.04 | 66.47 | 44.80 | 50.71 / 14.63 | 1.00× | – | 3.37 |
| Weight-only INT8, per-channel | 82.70 | 71.03 | 64.74 | 11.31 | 50.80 / 14.86 | 1.00× / 0.98× | +1.5% | 3.31 |
| Weight-only INT8, per-tensor | 81.27 | 70.22 | 69.36 | 11.29 | 50.97 / 14.71 | 0.99× / 1.00× | +3.2% | 3.38 |
| INT8 static PTQ | 82.44 | 70.72 | 65.90 | 11.32 | 6.79 / 2.13 | 7.47× / 6.88× | −31.5% | 0.45 (−87%) |
| INT8 QAT (mean of 3 seeds) | 82.66 | 71.36 | 73.03 | 11.32 | 6.76 / 2.10 | 7.52× / 7.05× | −32.0% | 0.45 (−87%) |

- **Weight-only INT8** makes the file 4× smaller with no significant change in accuracy or macro F1 (paired bootstrap, p ≥ 0.05). It gives no speed or energy gain, because the weights are dequantized back to FP32 when the model loads and the computation stays in FP32.
- **INT8 static PTQ** computes in INT8 with no training at all, only calibration on 1,000 training images: 4× smaller, 7.5× faster at 1 thread (6.9× at 4 threads), −31% peak RAM and an estimated −87% energy. Macro F1 −0.32 points (95% CI −2.22 to +1.47, p = 0.69) and melanoma recall −0.58 (p = 0.79): no significant change.
- **INT8 QAT** has the same runtime as static PTQ (same INT8 graph): 7.5× faster at 1 thread, the same for all three seeds (medians 6.75–6.77 ms; figure: [latency_summary_validation.png](quantization/qat/results/evaluation_seeds/latency_summary_validation.png)). Over three training seeds, accuracy and macro F1 equal FP32 within noise (macro F1 71.36 ± 0.53 vs 71.04; not significant in any seed, p ≥ 0.55). Melanoma recall is higher in every seed (73.41, 75.14, 70.52 vs 66.47; significant for seeds 42 and 1, p = 0.07 for seed 2). The gain comes from QAT predicting melanoma more often (melanoma AUC unchanged), and its size depends on the seed, so it still needs to be confirmed on the test set.

FP32, weight-only and static PTQ were measured in one session; QAT was re-measured with its three seeds in a separate session (FP32 latency 50.71 ms vs 50.85 ms between the two).

### Why 8-bit weights lose almost nothing: bit-width sweep

**Question it answers:** how many bits do the weights really need before the model breaks, i.e. is 8 bits a safe margin or close to the edge? It isolates the weights (activations stay FP32, as in weight-only PTQ). **Answer: performance holds down to 7 bits and collapses at 4 bits**, so INT8 has about one bit of margin. Figure (macro F1, melanoma recall, accuracy and % of predictions identical to FP32 against the bit width, bit labels on every panel): [bitwidth_sweep.png](quantization/ptq/weight_only/results/bitwidth_sweep/bitwidth_sweep.png); regenerate the figure only with `python quantization/ptq/weight_only/bitwidth_sweep.py --plot-only`.

[bitwidth_sweep.py](quantization/ptq/weight_only/bitwidth_sweep.py) applies the same weight-only integer scheme with 32, 24, 20 and 16 bits, then every width from 15 down to 2 (validation only; 8 bits reproduces the saved INT8 results exactly). The 16-bit float formats FP16 and BF16 are added for reference. Plot and full table (every bit width, with 95% bootstrap CIs): [results/bitwidth_sweep/](quantization/ptq/weight_only/results/bitwidth_sweep/).

| Bits | Weight error, per-channel / per-tensor | Macro F1, per-channel | Macro F1, per-tensor | Identical to FP32, per-channel / per-tensor |
|---|---|---|---|---|
| FP32 (32-bit float) | 0 | 71.04 | 71.04 | 100 / 100 |
| INT 32, 24, 20, 16 | ≤ 0.005% / ≤ 0.014% | 71.04 | 71.04 | 100 / 100 |
| FP16 / BF16 (float, for reference) | 0.02% / 0.17% | 71.04 / 70.94 | – | 100 / 99.74 |
| 12 | 0.08% / 0.22% | 70.98 | 71.37 | 99.93 / 99.87 |
| 10 | 0.33% / 0.89% | 71.49 | 71.20 | 99.67 / 98.89 |
| 9 | 0.66% / 1.79% | 71.60 | 71.38 | 98.69 / 98.50 |
| 8 | 1.3% / 3.6% | 71.03 | 70.22 | 97.72 / 96.54 |
| 7 | 2.7% / 7.2% | 70.64 | 69.66 | 95.30 / 91.91 |
| 6 | 5.4% / 14.7% | 65.67 | 66.15 | 89.10 / 89.36 |
| 5 | 11.2% / 30.3% | 57.45 | 48.39 | 84.60 / 73.17 |
| 4 | 23.8% / 60.7% | 36.69 | 11.24 | 63.84 / 51.11 |
| 3 | 51.3% / 89.3% | 14.42 | 11.41 | 45.23 / 62.34 |
| 2 | 91.6% / 99.1% | 11.41 | 11.41 | 62.34 / 62.34 |

From 32 down to 16 bits nothing changes: the predictions are 100% identical to FP32, because an FP32 weight carries only 24 bits of precision, and at 16 bits the rounding error is at most 0.014%. Between 15 and 9 bits a few images (at most 1.5%) change class, in both directions, and every metric stays at the FP32 level. Each bit removed doubles the weight error. At 8 and 7 bits the error (1–7%) stays within what the network tolerates, and macro F1 stays within the FP32 confidence interval. From 6 bits down, performance degrades, and it collapses at 4 bits: per-channel macro F1 falls to 37, and per-tensor ends up predicting "nv" for every image. That gives 66.45% accuracy (the share of nv in the validation set) but macro F1 11.4 and melanoma recall 0. Accuracy alone hides this collapse, which is why macro F1 and melanoma recall are the main metrics. Per-channel scales hold up about one bit longer than per-tensor scales.

## 8. Structured pruning: filters (FP32)

[pruning/structured/filter/prune.py](pruning/structured/filter/prune.py) removes whole filters (output channels) from the convolutions, so the layers become physically smaller. Weights stay FP32; there is no quantization and no unstructured pruning. Data roles: train split = fine-tuning; validation split = choosing ratios and epochs; the test set is not used.

**How a pruned model is made** (diagram and measured macro F1 at each stage: [pruning_process.png](pruning/structured/filter/results/report/pruning_process.png)):

1. **Start from the FP32 baseline**, loaded (`strict=True`) into `torchvision.models.quantization.resnet18(quantize=False)`, so the pruned models can be fused now and quantized later.
2. **Dependency groups.** [Torch-Pruning](https://github.com/VainF/Torch-Pruning) 1.6.1 builds the dependency graph. Convolutions whose outputs are added by a residual connection (the second conv of each block and the downsample conv) share their channel indices and are pruned together, so the additions stay consistent.
3. **Rank the filters: L1 filter norm.** Each output filter's importance is the L1 norm of its weights, the criterion of classic L1 filter pruning (Li et al., 2017, *Pruning Filters for Efficient ConvNets*). When several convolutions share a channel group (residual stream), the filter norms of those convolutions are averaged per channel. BatchNorm weights and the input weights of the next layers are not used.
4. **Remove the lowest-ranked filters.** Local pruning: the same target ratio (10, 20, 30 or 40%) in every prunable group. Two layers are excluded:
   - the stem `conv1`, which protects its whole channel group: the layer1 residual stream (outputs of `layer1.*.conv2`). In layer1, only the inner `conv1` of each block is pruned;
   - the classifier `fc`, which keeps its 7 outputs (its inputs follow layer4).

   The achieved ratio is recorded per layer (rounding): 10.2–10.9%, 20.1–20.3%, 30.1–31.2% and 40.0–40.6% in the pruned groups.
5. **Fine-tune**, with the same setup as the FP32 training: class-weighted cross-entropy (weights from the train split), strong augmentation, Adam, batch 32, lr 1e-4 with cosine decay over 10 epochs, seed 42 (the best ratio, 10%, and the control are repeated with seeds 1 and 2). The model is evaluated on validation right after pruning and after every epoch.
6. **Select and save** the epoch with the best validation macro F1 (epoch 10 is also reported), as the whole model (`torch.save`) and as TorchScript.
7. **Evaluate** with the shared protocol (section 5), in [pruning/structured/filter/results/evaluation/](pruning/structured/filter/results/evaluation/).

**FP32 control.** The unpruned model fine-tuned with exactly the same settings. Comparing pruned models with it separates the effect of pruning from the effect of the extra fine-tuning.

Settings: [settings.json](pruning/structured/filter/results/settings.json), with a copy in each run's `summary.json`. Per-layer channels before/after: `pruning/structured/filter/results/<run>/layers.csv`.

### Results (validation set)

All models were evaluated in one session by evaluate.py (CPU, fused + TorchScript; latency at 1 thread), FP32 included as the timing reference: [pruning/structured/filter/results/evaluation/](pruning/structured/filter/results/evaluation/). Change vs FP32: paired bootstrap, 95% CI. Energy is an estimate, about run time × an assumed power. Between models with the same architecture (FP32 and the three controls) it varies by up to ±5%, so only larger differences are meaningful.

| Model | Params | GMACs | Macro F1 right after pruning | Macro F1 after fine-tuning | Change vs FP32 (95% CI) | Melanoma recall | Latency (ms), 1 / 4 threads | Size (MB) | Peak RAM vs FP32 | Energy vs FP32 |
|---|---|---|---|---|---|---|---|---|---|---|
| FP32 baseline | 11.18 M | 1.82 | – | 71.04 | – | 66.47 | 50.94 / 14.55 | 44.8 | – | – |
| FP32 control, seed 42 | 11.18 M | 1.82 | – | 72.65 | +1.60 (−1.62 to +4.86) | 71.10 | 50.75 / 14.67 | 44.8 | −1% | −2% |
| FP32 control, seed 1 | 11.18 M | 1.82 | – | 73.19 | +2.15 (−1.39 to +5.64) | 69.94 | 50.82 / 14.66 | 44.8 | +1% | −5% |
| FP32 control, seed 2 | 11.18 M | 1.82 | – | 70.98 | −0.07 (−3.33 to +3.43) | 70.52 | 50.86 / 14.69 | 44.8 | −1% | 0% |
| Pruned 10%, seed 42 | 9.05 M (−19%) | 1.54 (−16%) | 37.98 | 70.34 | −0.70 (−4.40 to +2.88) | 75.72 | 47.82 / 14.04 (1.07×) | 36.3 | −10% | −5% |
| Pruned 10%, seed 1 | 9.05 M | 1.54 | 37.98 | 69.42 | −1.63 (−6.03 to +2.47) | 71.10 | 47.20 / 14.06 (1.08×) | 36.3 | −12% | −7% |
| Pruned 10%, seed 2 | 9.05 M | 1.54 | 37.98 | 71.41 | +0.36 (−3.32 to +3.86) | 69.36 | 47.64 / 14.01 (1.07×) | 36.3 | −12% | −6% |
| Pruned 20%, seed 42 | 7.17 M (−36%) | 1.29 (−29%) | 16.74 | 67.25 | −3.79 (−7.64 to +0.23) | 72.25 | 43.17 / 13.26 (1.18×) | 28.8 | −20% | −15% |
| Pruned 30%, seed 42 | 5.52 M (−51%) | 1.06 (−42%) | 11.44 | 63.25 | −7.80 (−12.00 to −3.58) | 73.41 | 36.80 / 11.66 (1.38×) | 22.2 | −28% | −31% |
| Pruned 40%, seed 42 | 4.07 M (−64%) | 0.85 (−53%) | 11.41 | 60.66 | −10.39 (−14.25 to −6.64) | 61.85 | 31.92 / 10.43 (1.60×) | 16.4 | −35% | −37% |

"Right after pruning" is the CPU evaluation of the pruned models before fine-tuning (see *Three comparisons* below). Pruning is deterministic, so it is the same for every seed. It differs from prune.py's GPU validation by at most one image (one image at 10%: 37.96 there). Consolidated table, pruned − control by seed and training plots: [pruning/structured/filter/results/report/](pruning/structured/filter/results/report/).

**Best ratio on validation (10%), 3 seeds** (seeds only change the fine-tuning: image order and augmentation):

| | FP32 | FP32 control, mean (min–max) | Pruned 10%, mean (min–max) | Pruned − control, by seed 42 / 1 / 2 (mean) |
|---|---|---|---|---|
| Macro F1 | 71.04 | 72.27 (70.98–73.19) | 70.39 (69.42–71.41) | −2.31 / −3.78 / +0.43 (−1.89) |
| Balanced accuracy | 71.50 | 73.03 (71.85–74.26) | 70.94 (69.08–72.56) | −1.80 / −5.18 / +0.71 (−2.09) |
| Melanoma recall | 66.47 | 70.52 (69.94–71.10) | 72.06 (69.36–75.72) | +4.62 / +1.16 / −1.16 (+1.54) |
| Accuracy | 82.18 | 82.35 (81.79–82.70) | 82.11 (81.53–82.90) | −0.78 / +0.33 / −0.26 (−0.24) |

Pruned − control above uses each model's selected epoch (CPU evaluation). At epoch 10 for both models, macro F1 pruned − control is −1.79 / −4.91 / +0.94 (mean −1.92; prune.py validation, [pruned_minus_control.csv](pruning/structured/filter/results/report/pruned_minus_control.csv)).

- **Fine-tuning is essential.** Right after pruning, every model is broken: macro F1 11–38 (every drop significant, p < 0.001), and at 30–40% the model predicts "nv" for almost every image (melanoma recall 0). Ten epochs recover most of the loss.
- **10% is nearly free compared with the original model.** On 3 seeds, macro F1 is 70.39 on average vs 71.04 for FP32 (−0.65), and no seed's difference is significant. The seed-to-seed spread is about 2 points, both for the pruned model and for the control, so one training run cannot resolve differences of this size.
- **Compared with the control, 10% probably costs about 2 points, but this is not established.** Pruned − control is −1.9 macro F1 on average, but the sign changes with the seed (−2.3, −3.8, +0.4).
- **From 20% the loss grows clearly with the ratio** (single seed, but much larger than the seed spread): −3.8, −7.8 and −10.4 points vs FP32 at 20, 30 and 40%, significant from 30%.
- **Speed-up is smaller than the compute cut.** GMACs fall by 16–53%, but latency only by 6–37% at 1 thread (1.07–1.60×) and 3–28% at 4 threads (1.04–1.40×). layer1, which runs at the highest resolution, is only half prunable (its residual stream is protected), and a ResNet-18 on this CPU is not limited by arithmetic alone. Peak RAM falls by 10–35%, and estimated energy by 5–37%.
- **Most pruned models were still improving at their last epochs** (best epoch 9 or 10 for 10–30%), so a longer fine-tuning could narrow the gap.
- **Melanoma recall** rises at 10% (+5.6 points vs FP32 on average), but the control rises too (+4.1), so most of it comes from the extra fine-tuning, not from pruning (pruned − control +1.5, with the sign changing by seed). Macro F1 falls at the same time, and the per-seed values vary by 6 points.
- **Compared with INT8 quantization** (section 7, a different evaluation session): static PTQ and QAT are 7.4–7.5× faster and 4× smaller with no significant loss of macro F1 (static PTQ needs no training at all). Pruning gives 1.07× at 10% and 1.6× (2.7× smaller) at 40% with −10 points. For this model on this CPU, quantization is the far better trade-off. The two can also be combined: the pruned models keep the quantizable architecture.

### Three comparisons

[pruning/structured/filter/comparisons.py](pruning/structured/filter/comparisons.py) presents the results as three comparisons, each with a table (PDF, PNG, CSV) and a figure, plus one efficiency and one environment figure: [pruning/structured/filter/results/comparaison/](pruning/structured/filter/results/comparaison/). Nothing is retrained. The pruned models before fine-tuning were not saved by prune.py, so the script rebuilds them with prune.py's own deterministic pruning (parameter count and prune.py's logged accuracy are checked) and evaluates them like evaluate.py, with a paired bootstrap against FP32.

1. **FP32 baseline vs pruned, before fine-tuning:** the immediate damage of one-shot pruning.
2. **FP32 baseline vs pruned, after fine-tuning:** the final compressed model against the original model.
3. **FP32 control vs pruned 10%, after fine-tuning, matched by seed:** the effect of pruning alone, with the extra 10 epochs of fine-tuning removed. This is the fairest comparison.

Every table gives accuracy, balanced accuracy, macro precision, specificity, F1 and AUC, and melanoma recall, as value, absolute difference and relative change. The figures show the metrics of the evaluation protocol (performance, efficiency, environment). The models before fine-tuning have the same architecture as after, so the efficiency and environment figures cover both.

## 9. Unstructured pruning (FP32)

[pruning/unstructured/prune_unstructured.py](pruning/unstructured/prune_unstructured.py) sets individual weights to zero instead of removing whole filters. The layers keep their shape: only the number of non-zero weights changes. Weights stay FP32, with no quantization and no structured pruning. Data roles are the same as in section 8: the train split is used for fine-tuning, the validation split for every choice, and the test set is never loaded.

**How a sparse model is made:**

1. **Start from the FP32 baseline**, loaded (`strict=True`) into `torchvision.models.quantization.resnet18(quantize=False)`, as for structured pruning.
2. **Rank all weights together: global L1 magnitude.** `torch.nn.utils.prune.global_unstructured` with `L1Unstructured` covers the weights of every convolution and of `fc`, the stem `conv1` included. The given fraction of weights with the smallest |w| is set to zero. The ranking is global across layers, so each layer ends up with a different sparsity: the large layers are pruned most. At 70% sparsity, per-layer sparsity runs from 33.8% (`conv1`) to 84.1% (`layer4.1.conv2`). Biases and BatchNorm are not touched.
3. **Fine-tune** with exactly the same settings as the structured runs and the FP32 control: class-weighted cross-entropy, strong augmentation, Adam, batch 32, lr 1e-4 with cosine decay over 10 epochs. The pruning masks stay active during fine-tuning, so pruned weights stay exactly zero; `prune.remove` then makes the zeros permanent.
4. **Select** the epoch with the best validation macro F1; epoch 10 is also reported. Ratios: 30, 50, 70 and 90% (seed 42). The best ratio, 70%, is repeated with seeds 1 and 2.
5. **Checks.** The run stops if a check fails. The achieved sparsity must equal the target. The zero count must be unchanged after fine-tuning, after `fuse_model()` and in the TorchScript export. The FP32 checkpoint, the split and the config are hashed before and after the run. Every check passed.
6. **Evaluate** with the shared protocol (section 5), all sparse models and FP32 in one session: [pruning/unstructured/results/evaluation/](pruning/unstructured/results/evaluation/).

**FP32 control.** The controls from section 8 are reused (same fine-tuning, unpruned, seeds 42, 1 and 2), not retrained.

Settings: [settings.json](pruning/unstructured/results/settings.json). Per-layer sparsity: `pruning/unstructured/results/<run>/layers.csv`. Consolidated table and plots: [pruning/unstructured/results/report/](pruning/unstructured/results/report/). The same three comparisons as for structured pruning (tables and figures): [pruning/unstructured/results/comparisons/](pruning/unstructured/results/comparisons/), made by [comparisons.py](pruning/unstructured/comparisons.py) from these results.

### Results (validation set)

CPU, fused + TorchScript, latency at 1 thread. Change vs FP32: paired bootstrap, 95% CI. Pruned − control: macro F1 difference with the control of the same seed, both from the CPU evaluation, as in section 8. "Before fine-tuning" is the pruned model evaluated on the CPU right after pruning.

| Model | Non-zero params | Macro F1 before fine-tuning | Macro F1 after fine-tuning (epoch) | Change vs FP32 (95% CI) | Pruned − control | Melanoma recall | Compressed size, gzip (MB) | Latency (ms), 1 / 4 threads |
|---|---|---|---|---|---|---|---|---|
| FP32 baseline | 11.18 M | – | 71.04 | – | – | 66.47 | 41.6 | 50.72 / 14.64 |
| 30% sparse, seed 42 | 7.83 M | 72.25 | 72.37 (7) | +1.33 (−2.36 to +5.26) | −0.28 | 69.94 | 32.0 | 50.87 / 14.68 |
| 50% sparse, seed 42 | 5.59 M | 71.16 | 72.76 (5) | +1.71 (−1.54 to +5.14) | +0.11 | 63.58 | 24.3 | 50.79 / 14.66 |
| 70% sparse, seed 42 | 3.36 M | 43.63 | 75.51 (9) | +4.46 (+1.00 to +8.22) | +2.86 | 70.52 | 16.2 | 50.76 / 14.65 |
| 70% sparse, seed 1 | 3.36 M | 43.63 | 74.65 (7) | +3.61 (−0.08 to +7.56) | +1.46 | 69.94 | 16.2 | 50.71 / 14.68 |
| 70% sparse, seed 2 | 3.36 M | 43.63 | 71.90 (8) | +0.86 (−2.38 to +4.12) | +0.92 | 67.63 | 16.2 | 50.82 / 14.73 |
| 90% sparse, seed 42 | 1.13 M | 11.41 | 71.03 (8) | −0.02 (−3.69 to +3.39) | −1.62 | 75.72 | 7.2 | 50.89 / 14.63 |

Every model has 11.18 M parameters in total, 1.82 GMACs and a 44.8 MB file, as FP32. The compressed size is the `state_dict` compressed with gzip (level 9).

**Best ratio on validation (70%), 3 seeds:**

| | FP32 | FP32 control, mean (min–max) | 70% sparse, mean (min–max) | Pruned − control, by seed 42 / 1 / 2 (mean) |
|---|---|---|---|---|
| Macro F1 | 71.04 | 72.27 (70.98–73.19) | 74.02 (71.90–75.51) | +2.86 / +1.46 / +0.92 (+1.75) |
| Balanced accuracy | 71.50 | 73.03 (71.85–74.26) | 73.86 (71.33–76.15) | +3.18 / −0.15 / −0.51 (+0.84) |
| Melanoma recall | 66.47 | 70.52 (69.94–71.10) | 69.36 (67.63–70.52) | −0.58 / 0.00 / −2.89 (−1.16) |
| Accuracy | 82.18 | 82.35 (81.79–82.70) | 83.49 (82.90–84.66) | +0.20 / +2.09 / +1.11 (+1.13) |

Pruned − control above uses each model's selected epoch (CPU evaluation). At epoch 10 for both models, macro F1 pruned − control is +2.02 / +0.69 / +2.58 (mean +1.76; validation pass of the training script).

- **Before fine-tuning, 30% costs almost nothing, 50% already shifts the model.** Right after pruning, macro F1 is 72.3 at 30% and 71.2 at 50%, the FP32 level. But the model leans toward the majority class: accuracy rises (+1.3 and +2.0) while melanoma recall falls (−3.5 and −5.8, both significant) and, at 50%, balanced accuracy too (−5.3, significant). FP32, trained with a class-weighted loss, over-predicts the rare classes; pruning partly undoes this, and accuracy, dominated by "nv", rewards it. At 70% macro F1 falls to 43.6, and at 90% the model predicts "nv" for every image (macro F1 11.4).
- **After fine-tuning, no ratio up to 90% loses macro F1 against FP32.** Even at 90% sparsity (1.1 M non-zero weights), macro F1 is 71.03, against 71.04 for FP32.
- **70% gives no loss, and maybe a small gain.** On 3 seeds, macro F1 is 74.02 on average against 71.04 for FP32 (+3.0). Every seed beats its control, by +0.9 to +2.9 (mean +1.75). That is about the seed-to-seed spread (about 2 points), only seed 42 is significant against FP32, and no confidence interval against the control exists yet. The seed-42 result alone (+2.9 vs control) overstated the gain. Balanced accuracy is level with the control, and melanoma recall does not improve (−1.2 vs control on average).
- **No speed, memory or energy gain.** PyTorch runs the zeros through dense kernels, so latency stays within 0.6% of FP32 at every ratio, peak RAM within +3%, and estimated energy within −4%, inside the ±5% noise of this estimate. The file is the same 44.8 MB. The only real saving is storage once compressed: 16.2 MB at 70% (2.6× smaller than FP32 compressed) and 7.2 MB at 90% (5.7×). A speed-up would need sparse kernels or hardware that skip zeros.
- **Compared with structured pruning** (section 8): unstructured pruning keeps accuracy at far higher ratios (70–90% of weights against 10% of filters) but gives no speed-up, whereas structured pruning is 1.07× faster at 10% and 1.6× at 40%, at the cost of accuracy. Compared with INT8 QAT (section 7), which is 7.5× faster and 4× smaller with no loss, unstructured pruning only competes on compressed storage.

## 10. Whole-block pruning (FP32)

Instead of thinning every layer, whole residual blocks (BasicBlocks) are removed, so the network gets shallower. Scripts: [rank_blocks.py](pruning/structured/whole_block/rank_blocks.py) (which blocks, in which order), [prune_blocks.py](pruning/structured/whole_block/prune_blocks.py) (remove, fine-tune, save), with the shared method in [block_scoring.py](pruning/structured/block_scoring.py). Data roles as in sections 8–9: the ranking and the fine-tuning use the train split only, the validation split picks the epoch, the test set is never loaded.

**How a block-pruned model is made:**

1. **Candidates.** Only the 5 blocks with an identity shortcut can be removed whole: `layer1.0`, `layer1.1`, `layer2.1`, `layer3.1`, `layer4.1`. The 3 other blocks (`layer2.0`, `layer3.0`, `layer4.0`) change the resolution and channel count, so the network would break without them. A removed block is replaced by `nn.Identity()`. This is exact: the block's input comes out of a ReLU (≥ 0), so `ReLU(x + 0) = x` (checked: logits identical).
2. **Rank the blocks: greedy loss increase.** On a stratified subset of 2,000 training images, each remaining candidate is removed in turn, BatchNorm statistics are re-estimated on the subset, and the class-weighted cross-entropy is measured. The block whose removal raises the loss least is removed for good, and the search repeats on what is left. Order (subset seed 42): **`layer2.1`, `layer1.0`, `layer3.1`, `layer4.1`, `layer1.1`**. A second subset (seed 1) gives the same first, third and fourth block (`layer2.1`, `layer1.1`, `layer3.1`, `layer4.1`, `layer1.0`). Details and plots: [results/selection/](pruning/structured/whole_block/results/selection/), [results/report/](pruning/structured/whole_block/results/report/).
3. **Remove the first k blocks** (k = 1 to 5), then **re-estimate BatchNorm** on 2,000 training images.
4. **Fine-tune** with exactly the recipe of the other pruning methods and of the FP32 control (class-weighted cross-entropy, strong augmentation, Adam, batch 32, lr 1e-4 cosine, 10 epochs), keep the epoch with the best validation macro F1. **Seeds 42, 1 and 2 for every k** (the order stays the seed-42 one; seeds change only the fine-tuning).
5. **Evaluate** with the shared CPU protocol (section 5): seed 42 in [results/evaluation/](pruning/structured/whole_block/results/evaluation/), seeds 1 and 2 in [results/evaluation_seeds/](pruning/structured/whole_block/results/evaluation_seeds/), each with FP32 and the matching controls re-measured in the same session.

### Results (validation set, mean of 3 seeds)

Speed-up, RAM and energy are against the FP32 model of the same session (seeds 1 and 2 session; the seed-42 session agrees within about 5%). Significant: paired bootstrap vs FP32, p < 0.05, counted over the three seeds. Pruned − control: macro F1 minus the control of the same seed (controls 72.65 / 73.19 / 70.98).

| Blocks removed | Params | GMACs | Macro F1 before fine-tuning (raw / after BN re-estimation) | Macro F1 after fine-tuning, seeds 42 / 1 / 2 (mean) | Significant vs FP32 | Pruned − control (mean) | Melanoma recall (mean) | Speed-up, 1 / 4 threads | Size (MB) | Peak RAM | Energy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (FP32 baseline) | 11.18 M | 1.82 | – | 71.04 | – | – | 66.47 | 1.00× | 44.8 | – | – |
| 1 (`layer2.1`) | 10.88 M (−3%) | 1.59 (−13%) | 53.6 / 59.5 | 71.15 / 74.70 / 70.00 (**71.95**) | 0 / 3 | −0.32 | 68.98 | 1.10× / 1.10× | 43.6 | −3% | −11% |
| 2 (+`layer1.0`) | 10.81 M (−3%) | 1.36 (−25%) | 13.8 / 48.9 | 71.15 / 69.13 / 73.42 (**71.23**) | 0 / 3 | −1.04 | 71.48 | 1.25× / 1.22× | 43.3 | −6% | −23% |
| 3 (+`layer3.1`) | 9.63 M (−14%) | 1.13 (−38%) | 11.4 / 40.1 | 67.82 / 67.29 / 66.85 (67.32) | 2 / 3 | −4.95 | 68.59 | 1.43× / 1.41× | 38.6 | −12% | −33% |
| 4 (+`layer4.1`) | 4.91 M (−56%) | 0.90 (−51%) | 11.4 / 11.4 | 62.74 / 62.62 / 62.34 (62.57) | 3 / 3 | −9.71 | 69.37 | 1.81× / 1.75× | 19.7 | −35% | −41% |
| 5 (+`layer1.1`) | 4.84 M (−57%) | 0.66 (−64%) | 11.4 / 11.4 | 54.77 / 56.60 / 52.82 (54.73) | 3 / 3 | −17.54 | 70.91 | 2.24× / 2.10× | 19.4 | −36% | −51% |

- **1 or 2 blocks removed costs nothing.** Mean macro F1 71.95 and 71.23 vs 71.04 for FP32, not significant in any seed, and within the ±2-point seed spread of the control. 2 blocks is **1.25× faster** and uses an estimated 23% less energy. These are the best structured-pruning results: filter pruning reaches only 1.07× at no loss (section 8).
- **From 3 blocks the loss is real:** −3.7 points vs FP32 (−5.0 vs control), significant in 2 of 3 seeds, the same in every seed. 4 and 5 blocks lose 8.5 and 16.3 points in every seed.
- **Seeds were needed.** For 1 and 2 blocks a single seed ranges from 69.1 to 74.7; seed 42 alone (71.15 for both) was right on the mean by chance.
- **Speed follows compute, not parameters.** The early blocks (`layer1.0`, `layer2.1`) run at high resolution: few parameters but many operations, so removing them speeds the model up while the file barely shrinks (43.3 MB at 2 blocks). The file halves only when `layer4.1` (4.7 M parameters, little compute) goes, at 4 blocks.
- **BatchNorm re-estimation helps, fine-tuning is still essential.** Right after removal macro F1 falls to 54 (1 block) or to 11.4 (single-class collapse); re-estimating BatchNorm recovers part of it (59.5 at 1 block, 48.9 at 2) and fine-tuning the rest.

## 11. Residual-branch pruning (FP32)

The next step after whole blocks: remove only the **residual branch** of a block (its two 3×3 convolutions with their BatchNorms) and keep the shortcut. For an identity-shortcut block this is exactly whole-block removal. For the 3 downsampling blocks, the 1×1 projection shortcut (conv + BN) stays, followed by the block's ReLU, so these blocks become removable too. Scripts: [rank_branches.py](pruning/structured/residual_branch/rank_branches.py) and [prune_branches.py](pruning/structured/residual_branch/prune_branches.py), `mode="shortcut"` in [block_scoring.py](pruning/structured/block_scoring.py).

**Method:** identical to section 10 (same greedy loss-increase ranking with BatchNorm re-estimation, same 2,000-image subsets, same fine-tuning and checks), but over all 8 blocks. Ranking order (subset seed 42): **`layer2.1`, `layer1.0`, `layer3.1`, `layer4.1`, `layer4.0`, `layer2.0`, `layer1.1`, `layer3.0`**. The 4 first are the same as for whole-block pruning, and the downsampling blocks come 5th, 6th and 8th (subset seed 1: Kendall τ = 0.36, same first block and same 3rd–6th). Exactness of the replacement, parameter and MAC counts were checked analytically for each k. Which layers were ranked, every greedy step and how far the order can be trusted: [ranking_report.md](pruning/structured/residual_branch/results/report/ranking_report.md). Branches 1 to 8 removed, each fine-tuned with 3 seeds (42, 1, 2), like whole-block pruning; CPU evaluation in [results/evaluation/](pruning/structured/residual_branch/results/evaluation/) (seed 42) and [results/evaluation_seeds/](pruning/structured/residual_branch/results/evaluation_seeds/) (seeds 1 and 2). The table gives the mean of the 3 seeds, with the range in brackets.

| Branches removed | Params | GMACs | Macro F1 after fine-tuning (3 seeds) | Change vs FP32 | Melanoma recall | Speed-up, 1 / 4 threads | Size (MB) | Energy |
|---|---|---|---|---|---|---|---|---|
| 1 (`layer2.1`) | same model as 1 block (section 10) | | 72.89 [72.15–74.01] | +1.8 (n.s. for all 3 seeds) | 70.9 | 1.11× / 1.12× | 43.6 | −11% |
| 2 (+`layer1.0`) | same model as 2 blocks | | 71.02 [69.45–72.97] | 0.0 (n.s. for all 3 seeds) | 72.3 | 1.25× / 1.25× | 43.3 | −22% |
| 3 (+`layer3.1`) | same model as 3 blocks | | 66.68 [66.23–67.14] | −4.4 (significant, all 3 seeds) | 66.5 | 1.44× / 1.43× | 38.6 | −31% |
| 4 (+`layer4.1`) | same model as 4 blocks | | 62.63 [62.19–63.04] | −8.4 (significant) | 69.4 | 1.82× / 1.80× | 19.7 | −41% |
| 5 (+`layer4.0`) | 1.37 M (−88%) | 0.72 | 49.80 [48.65–50.78] | −21.2 (significant) | 72.4 | 2.06× / 1.94× | 5.5 | −48% |
| 6 (+`layer2.0`) | 1.15 M | 0.55 | 42.66 [41.83–43.87] | −28.4 | 68.8 | 2.44× / 2.31× | 4.6 | −54% |
| 7 (+`layer1.1`) | 1.07 M | 0.32 | 37.64 [37.07–38.52] | −33.4 | 68.0 | 3.25× / 3.02× | 4.3 | −64% |
| 8 (+`layer3.0`) | 0.19 M | 0.14 | 32.84 [32.70–33.08] | −38.2 | 56.6 | 4.37× / 3.94× | 0.8 | −70% |

FP32 reference: macro F1 71.04, melanoma recall 66.5. FP32 control (same fine-tuning, no pruning, 3 seeds): 72.27. "n.s." = not significant (paired bootstrap, p ≥ 0.05).

- **For 1–4 branches it is the same model as whole-block pruning**, and the 3-seed means match within 1 point (72.89 vs 71.95, 71.02 vs 71.23, 66.68 vs 67.32, 62.63 vs 62.57). The differences come from GPU non-determinism in training, even with the same seed: differences below about 1–2 points are noise.
- **Removing a downsampling block's branch is very costly.** At 5 branches (`layer4.0`: 3.5 M parameters) the file falls to 5.5 MB and the model is 2× faster, but macro F1 drops to 49.8 (3 seeds, range 48.6–50.8), worse than the 5th whole block (54.7). From 6 branches on the model is unusable. Before fine-tuning, the models with 5–8 branches removed collapse to a single class (macro F1 ≤ 11.4), even after BatchNorm re-estimation.
- **Seeds:** the seed spread is small (range ≤ 3.5 points, at most 2.1 for k ≥ 3), so every conclusion holds for all 3 seeds. The 5–8 losses (−21 to −38 points) are about 10 times larger than the spread.
- **Melanoma recall stays near 70% up to 7 branches**, even when macro F1 has collapsed to 38: the class-weighted loss keeps the model catching melanoma while it loses the other rare classes. Macro F1 is therefore the stricter criterion here.
- **Conclusion: residual-branch pruning adds nothing useful over whole-block pruning here.** It confirms that the downsampling blocks cannot be removed without a large loss.

## 12. All methods compared (validation set)

Best setting of each method without a significant loss of macro F1 against FP32 (paired bootstrap, p < 0.05). Full tables with every setting, before/after fine-tuning and seed spread: [evaluation/tables/comparison_table.pdf](evaluation/tables/comparison_table.pdf) (LaTeX source generated by [make_comparison_table.py](evaluation/tables/make_comparison_table.py); rebuild with `cd evaluation/tables && python make_comparison_table.py && pdflatex -jobname=comparison_table preview.tex`).

| Method | Best setting | Macro F1 (FP32 71.04) | Seeds | Speed-up, 1 thread | Size (MB) | Energy (estimate) | Extra training |
|---|---|---|---|---|---|---|---|
| Weight-only INT8 | per-channel | 71.03 | – | 1.00× | 11.3 (4×) | −2% (noise) | none |
| Static PTQ INT8 | W8A8 | 70.72 | 3 calibrations | 7.47× | 11.3 (4×) | −87% | none (calibration) |
| **QAT INT8** | W8A8 | **71.36** | 3 | **7.52×** | 11.3 (4×) | **−87%** | 10 epochs |
| Unstructured pruning | 70% of weights zeroed | 74.02 | 3 | 1.00× | 44.8 (16.2 gzip) | 0% | 10 epochs |
| Filter pruning | 10% of filters | 70.39 | 3 | 1.07× | 36.3 | −6% | 10 epochs |
| **Whole-block pruning** | 2 blocks | **71.23** | 3 | **1.25×** | 43.3 | −23% | 10 epochs |
| Residual-branch pruning | 2 branches (= 2 blocks); ≥ 5 fails | 71.02 | 3 | 1.25× | 43.3 | −22% | 10 epochs |
| **Spatial SVD** (section 13) | 2× fewer MACs in the block convs | **70.98** | 3 | **1.39×** | 21.5 (2.1×) | −25% | 10 epochs |
| Tucker-2 (section 13) | 3× fewer MACs in the block convs | 72.47 | 1 | 1.85× | 12.4 (3.6×) | −32% | 10 epochs |
| Channel SVD (section 13) | 3× fewer MACs in the block convs | 69.80 | 1 | 1.81× | 13.1 (3.4×) | −33% | 10 epochs |
| CP decomposition (section 13) | 3× fewer MACs in the block convs; no speed-up on 4 threads | 71.98 | 1 | 1.81× | 13.1 (3.4×) | −6% | 10 epochs |
| **Spatial SVD 2× + static PTQ INT8** (section 14) | both combined | **70.28** | 3 | **10.1×** | **5.6 (8×)** | **−90%** | 10 epochs (SVD) + calibration |

- **Quantization is the far better single technique on this CPU:** INT8 QAT (or static PTQ, with no training at all) is 7.5× faster, 4× smaller and uses an estimated 87% less energy, at the FP32 macro F1.
- **The best pruning method is whole-block pruning (2 blocks):** 1.25× faster at no loss. Unstructured pruning keeps or even raises accuracy but gives no speed or energy gain (dense kernels); filter pruning gains little before it loses accuracy.
- **Spatial SVD 2× is the best FP32 method confirmed on 3 seeds and on test:** 1.39× faster, a 2.1× smaller file and 25% less energy at no loss (70.98 on 3 seeds), ahead of whole-block pruning.
- **The three later low-rank methods** (run after the test round of section 15, seed 42 only) all keep macro F1 at 3× fewer MACs (no significant change), with 1.8× speed-up on 1 thread and a 3.4–3.6× smaller file. **Tucker-2** is the most accurate and fastest on 1 thread, but its validation lead did not hold on test (section 13). **Channel SVD** is the fastest on 4 threads (1.43×). **CP** has no speed-up on 4 threads (0.97×) and saves only 6% energy. Their macro F1 values (69.8–72.5) come from one seed each, and none differs significantly from FP32.
- **They combine well.** Spatial SVD 2× followed by INT8 static PTQ (section 14) is 10.1× faster than FP32 (5.05 ms vs 6.8 ms for INT8 alone), 8× smaller (5.6 MB) and uses an estimated 90% less energy, with no significant loss of macro F1 (70.28 on 3 seeds). Plain accuracy drops by 2 points for 2 of the 3 seeds (significant). QAT on the SVD model recovers plain accuracy but significantly lowers balanced accuracy for 2 seeds, so static PTQ is kept.
- **Limits.** All numbers in this section are on the validation split, which was also used to pick epochs (slightly optimistic); the held-out test results are in section 15. The fine-tuning length (10 epochs) was fixed for every method, not tuned, and many heavy-pruning runs were still improving at epoch 10, so their losses may be overestimated. Energy is estimated from run time (no power counter).

### Seed coverage

A single training run varies by about ±1–2 macro-F1 points with the seed (sections 10–11), so every setting that is kept or that decides a conclusion was repeated with seeds 42, 1 and 2.

| Method | Settings run with 3 seeds | Settings run with seed 42 only |
|---|---|---|
| Weight-only INT8 (per-channel, per-tensor) | not needed: no training, deterministic | – |
| Static PTQ INT8 | 3 calibration sets (its only random part) | – |
| QAT INT8 | W8A8 | – |
| FP32 control (same fine-tuning, no pruning) | ✅ | – |
| Unstructured pruning | 70% | 30%, 50%, 90% |
| Filter pruning | 10% | 20%, 30%, 40% |
| Whole-block pruning | all: 1–5 blocks | – |
| Residual-branch pruning | all: 1–8 branches | – |
| Spatial SVD | 2× | 1.25×, 1.5×, 3× |
| Tucker-2 | 2× | 3× |
| Channel SVD | – | 1.25×, 1.5×, 2×, 3× |
| CP decomposition | – | 2×, 3× |

The single-seed settings do not change any conclusion: unstructured 30%, 50% and 90% show no loss after fine-tuning (macro F1 72.4, 72.8 and 71.0 vs 71.04 for FP32), like 70% on 3 seeds, and the filter-pruning losses at 30% and 40% (−7.8 and −10.4 points) are far beyond the seed spread. The only borderline one is **filter pruning 20%** (−3.8 points, single seed, not significant), whose loss is of the order of the seed spread. Tucker-2 3×, channel SVD and CP do not change the conclusions either (they were run after the final model was chosen), but their ranking among themselves is not settled by one seed.

## 13. Low-rank factorization: spatial SVD (FP32)

Each 3×3 convolution of the 8 residual blocks (16 convs; the stem, the 1×1 shortcuts and the classifier are untouched) can be replaced by a **3×1 convolution to r channels followed by a 1×3 convolution** (Jaderberg et al., 2014, scheme 2), with no nonlinearity between them. Only the convolutions change; the architecture is otherwise the same, and a decomposed layer is a plain `nn.Sequential` of two `nn.Conv2d`. Code: [svd_layers.py](low_rank/spatial_svd/svd_layers.py) (decomposition, MAC count, fusion) and [compress_spatial_svd.py](low_rank/spatial_svd/compress_spatial_svd.py); hyperparameters in [svd_config.yaml](low_rank/spatial_svd/svd_config.yaml).

**Method** (starts from the FP32 baseline, `resnet18_baseline.pth`):

1. **Calibration set:** 2,000 train images, stratified, at least 50 per class (seed 42; the subset of sections 10–11). Only the train split is used, and the script checks it shares no image with validation or test.
2. **Data-optimized factors, per layer and rank:** whitened SVD (the covariance of the layer's real input patches weights the approximation), then a least-squares refit of the 1×3 conv on the real outputs. The output reconstruction error is measured on a held-out quarter of the calibration set. At the lowest rank of `layer1.0.conv1` the error is 0.015, against 0.224 for plain SVD of the weights.
3. **Per-layer rank selection:** a greedy search picks a rank for every layer (or leaves it undecomposed) to reach a MAC target on the 16 block convs at the lowest total reconstruction error. Targets: **1.25×, 1.5×, 2× and 3×** fewer MACs; achieved 1.25×, 1.50×, 2.02× and 3.01×. Chosen ranks: `results/<run>/svd_ranks.json`.
4. **BatchNorm recalibration** on the calibration set, then **fine-tuning** with the recipe of every other method (10 epochs, Adam 1e-4, cosine, strong augmentation, class-weighted loss); the epoch with the best validation macro F1 is kept.

All 4 targets with seed 42; the chosen target, 2×, also with seeds 1 and 2 (fine-tuning seed; same calibration subset and ranks). CPU evaluation (protocol of section 5): [results/evaluation/](low_rank/spatial_svd/results/evaluation/) (seed 42) and [results/evaluation_seeds/](low_rank/spatial_svd/results/evaluation_seeds/) (seeds 1 and 2); per-run report: [results/comparison.md](low_rank/spatial_svd/results/comparison.md). For 2× the table gives the mean of the 3 seeds, with the range in brackets.

| Target (block convs) | Params | GMACs | Macro F1 after SVD (no training) | Macro F1 fine-tuned | Change vs FP32 | Melanoma recall | Speed-up, 1 / 4 threads | Size (MB) | Energy |
|---|---|---|---|---|---|---|---|---|---|
| 1.25× | 8.95 M | 1.48 | 70.9 | 71.82 | +0.8 (n.s.) | 71.7 | 1.14× / 1.08× | 35.9 | −12% |
| 1.5× | 7.51 M | 1.26 | 70.3 | 71.82 | +0.8 (n.s.) | 72.3 | 1.12× / 0.95× | 30.1 | −20% |
| **2×** (3 seeds) | **5.35 M** | **0.98** | 68.7 | **70.98** [70.63–71.31] | **−0.1 (n.s. for all 3 seeds)** | 72.6 | **1.39× / 1.14×** | **21.5** | **−25%** |
| 3× | 3.49 M | 0.70 | 59.0 | 67.12 | −3.9 (n.s., p = 0.07) | 75.1 | 1.67× / 1.34× | 14.1 | −36% |

FP32 reference: 11.18 M parameters, 1.82 GMACs, 44.8 MB, macro F1 71.04, melanoma recall 66.5. "n.s." = not significant (paired bootstrap, p ≥ 0.05).

One-figure summary, FP32 vs SVD 2× (mean of 3 seeds): [results/simple/overview_validation.png](low_rank/spatial_svd/results/simple/overview_validation.png) (script: [plot_simple.py](low_rank/spatial_svd/plot_simple.py)).
The method step by step (pipeline, one factorized convolution, the rank chosen per layer and macro F1 through the process): [results/simple/svd_process.png](low_rank/spatial_svd/results/simple/svd_process.png) (script: [plot_process.py](low_rank/spatial_svd/plot_process.py)).

- **2× is the best setting:** half the MACs, 52% fewer parameters, a 2.1× smaller file and 1.39× faster on 1 thread, at no loss of macro F1: 70.98 on 3 seeds (range 70.63–71.31, p ≥ 0.84 for every seed) vs 71.04 for FP32. It is faster than the best pruning (2 blocks, 1.25×) at the same accuracy; its seed spread is small (0.7 points).
- **3× loses 3.9 points.** Almost all of the damage comes from one layer, `layer1.0.conv1` (64 channels, 56×56): at rank 8, SVD of that layer alone costs 4.3 macro-F1 points. Its best epoch was epoch 1, so the 67.1 is also optimistic (epoch chosen on validation).
- **The speed gain is smaller than the MAC reduction**, especially with 4 threads: two thin convolutions use the threads less well than one large one. At 1.5× the model is even 5% slower than FP32 with 4 threads.
- **BatchNorm recalibration did not help, except at 3×.** Macro F1 before fine-tuning, before → after recalibration: 70.9 → 67.7 (1.25×), 70.3 → 67.3 (1.5×), 68.7 → 67.2 (2×), 59.0 → 65.2 (3×). The factors are already fitted to the real outputs, so the original BatchNorm statistics remain nearly right; recalibration on the class-stratified calibration subset (which over-represents the rare classes compared with the training distribution) shifts them away. Fine-tuning recovers it in every case.
- **Melanoma recall rises after fine-tuning** (+5 to +9 points, significant). The FP32 control, fine-tuned the same way without compression, also gains +4.6 (71.1), so most of this comes from the extra fine-tuning, not from SVD itself.
- **Limits:** 1.25×, 1.5× and 3× have one seed each (a single training run varies by about ±1–2 points); none of them changes the conclusion: 1.25× and 1.5× are barely faster, and 3× loses 3.9 points.

### Tucker-2: speed check (no training)

Before implementing a second low-rank method, its possible speed was measured: Tucker-2 (each 3×3 conv → 1×1 conv C→R1, 3×3 conv R1→R2, 1×1 conv R2→N; Kim et al., 2016) against spatial SVD, **at the same MAC reduction in every layer** (1.5×, 2×, 3×; ranks rounded to multiples of 8), with random weights (speed does not depend on the values), timed with the same code as every model (`measure()` of [evaluate.py](evaluation/evaluate.py): fused + TorchScript, batch 1, 3 repeats, energy skipped). The real SVD 2× model, timed alongside, gives 1.40× (1.39× in the full evaluation). Script: [speed_check.py](low_rank/tucker2/speed_check.py); results: [speed_check.md](low_rank/tucker2/results/speed_check.md).

| MAC reduction | Spatial SVD, 1 / 4 threads | Tucker-2, 1 / 4 threads |
|---|---|---|
| 1.5× | 1.13× / 0.94× | 1.26× / 0.97× |
| 2× | 1.38× / 1.21× | 1.44× / 1.03× |
| 3× | 1.70× / 1.41× | 1.87× / 1.29× |

Tucker-2 is a little faster on 1 thread (about 4% at 2×, 10% at 3×; its rounded ranks even give it slightly more MACs: 1.47/1.95/2.89×) and clearly slower on 4 threads (three thin layers in a row use the threads poorly). At equal MACs the gain is too small to justify training it; the only case worth an accuracy test is 3× (1.87× on 1 thread, where spatial SVD 3× lost 3.9 points).

### Tucker-2 with real weights: full evaluation (validation and test)

Run after the test-set evaluation of section 15, so that every compression method is measured on the baseline in the same way; its settings were fixed on validation and written down before any Tucker-2 model was run on test ([test_protocol.md](evaluation/test_protocol.md), addendum). It does not replace the final model.

**Method:** the same 16 block convs, the same 2,000 calibration images, the same greedy per-layer rank selection, BatchNorm recalibration and fine-tuning recipe as spatial SVD; only the factorization changes. Tucker-2 is fitted from data, the counterpart of the whitened SVD + refit: input 1×1 factor from a whitened SVD of the input-channel unfolding, output 1×1 factor from the top eigenvectors of the output second moment, then a least-squares refit of the output 1×1 conv on the real outputs. Ranks R1 = ρC, R2 = ρN (multiples of 8). Achieved 2.03× and 3.01× fewer MACs in the block convs. Targets: 2× (seeds 42, 1, 2) and 3× (seed 42), plus INT8 static PTQ of 2× (recipe of section 14, same calibration images).

Code: [compress_tucker2.py](low_rank/tucker2/compress_tucker2.py) (factorization + BN recalibration), [finetune_tucker2.py](low_rank/tucker2/finetune_tucker2.py), [ptq_tucker2.py](low_rank/tucker2/ptq_tucker2.py); evaluation with [evaluate.py](evaluation/evaluate.py) (section 5 protocol; FP32, SVD 2× and SVD 2× + PTQ timed in the same session as references): [results/evaluation/](low_rank/tucker2/results/evaluation/) and [results/evaluation_test/](low_rank/tucker2/results/evaluation_test/) (plots: seeds averaged). The first check before fine-tuning is in [results/probe/](low_rank/tucker2/results/probe/).

Macro F1 (%), validation → test; seed mean for 2× (3 seeds). Speed, size and energy from the same CPU session (FP32: 50.7 ms):

| Model | Params | Macro F1 val → test | Change vs FP32 on test | Speed-up 1 / 4 threads | Size (MB) | Energy |
|---|---|---|---|---|---|---|
| FP32 baseline | 11.18 M | 71.04 → 72.42 | – | 1.00× / 1.00× | 44.8 | – |
| Spatial SVD 2× (3 seeds, section 13) | 5.35 M | 70.98 → 72.23 | −0.2 (n.s.) | 1.41× / 1.18× | 21.5 | −27% |
| **Tucker-2 2×** (3 seeds) | 4.78 M | 71.78 → 69.95 | −2.5 (significant for seed 42 only) | **1.56× / 1.12×** | 19.3 | −24% |
| Spatial SVD 3× (seed 42) | 3.49 M | 67.12 → 62.7 | −9.7 (significant) | 1.67× / 1.34× | 14.1 | −36% |
| **Tucker-2 3×** (seed 42) | 3.07 M | 72.47 → 70.21 | −2.2 (n.s., p = 0.17) | **1.85× / 1.24×** | 12.4 | −32% |
| Spatial SVD 2× + INT8 PTQ (3 seeds, final model) | 5.35 M | 70.28 → 71.39 | −1.0 (n.s.) | 10.11× / 7.83× | 5.6 | −90% |
| Tucker-2 2× + INT8 PTQ (3 seeds) | 4.78 M | 43.95 → 46.55 | −25.9 (significant, all seeds) | 9.27× / 6.63× | 5.0 | −90% |

Tucker-2 before fine-tuning (BN recalibrated, seed 42), validation → test: 65.71 → 66.14 (2×), 64.88 → 65.58 (3×).

- **FP32, 2×:** faster than spatial SVD on 1 thread (1.56× vs 1.41×, the per-layer ranks compress the convs that cost the most time) but slower on 4 threads (three thin layers in a row use the threads poorly). On validation it looked slightly better than SVD (71.8 vs 71.0); **on test it is lower (70.0 vs 72.2)**, with a wide seed spread (67.9–71.6). The validation advantage did not hold.
- **FP32, 3×: the best low-rank result at high compression.** 72.5 / 70.2 (val / test) against 67.1 / 62.7 for spatial SVD 3×, with fewer parameters (3.07 M) and a 1.85× speed-up on 1 thread. One seed only.
- **INT8 breaks Tucker-2:** static PTQ costs about 26 macro-F1 points on every seed (SVD 2× loses about 1). Each Tucker chain adds two intermediate activations (after the input 1×1 and after the core 3×3) with no BatchNorm to bound them, each rounded to 8 bits; a likely cause, not tested further. Tucker-2 + INT8 is also slower than SVD 2× + INT8 (5.46 vs 5.01 ms on 1 thread), so even a QAT that recovered the accuracy would not beat the final model on this CPU.
- **Conclusion:** in FP32, Tucker-2 is a better choice than spatial SVD at 3× and a faster but less stable one at 2×; combined with INT8, spatial SVD 2× + PTQ remains the best model.

### Channel-wise SVD (validation only)

The third low-rank method, run after the test rounds of section 15 and Tucker-2, so that every low-rank family is measured on the baseline in the same way. FP32 only (no INT8), seed 42 only, **not yet scored on the test split**; it does not replace the final model.

**Method** (Zhang et al., 2016, linear case): each block 3×3 conv W (C → N) becomes a 3×3 conv C → r with weight PᵀW, then a 1×1 conv r → N with weight P. P holds the top-r eigenvectors of E[y yᵀ], the second moment of the original conv's outputs on the calibration images: this is the best rank-r replacement of W for those data (reduced-rank regression), so no least-squares refit is needed, and at full rank (r = N) the pair is exact. It is Tucker-2 with the input channels left uncompressed: 2 convs per layer instead of 3. Everything else is shared with spatial SVD: the same 16 block convs, the same 2,000 calibration train images (checked image by image), the same greedy per-layer rank selection (ranks in multiples of 8), BatchNorm recalibration, and fine-tuning recipe (10 epochs, the epoch with the best validation macro F1 is kept). Targets: 1.25×, 1.5×, 2×, 3× fewer MACs in the block convs (achieved 1.27/1.50/2.03/3.00×).

Code: [compress_channel_svd.py](low_rank/channel_svd/compress_channel_svd.py) (factorization, rank selection, BN recalibration, fine-tuning; about 6 min per target on the GPU); evaluation with [evaluate.py](evaluation/evaluate.py) (section 5 protocol, FP32 timed in the same session): [results/evaluation/](low_rank/channel_svd/results/evaluation/). Every model passed the fused-vs-unfused check (100% identical predictions) and matches its training-time validation result.

Validation, seed 42, CPU session with FP32 at 51.8 ms (1 thread):

| Channel SVD | Params | Macro F1 | Change vs FP32 (p) | Melanoma recall | Speed-up 1 / 4 threads | Size (MB) | Energy |
|---|---|---|---|---|---|---|---|
| FP32 baseline | 11.18 M | 71.04 | – | 66.5 | 1.00× / 1.00× | 44.8 | – |
| 1.25× | 8.20 M | 71.27 | +0.2 (0.90) | 72.8 | 1.20× / 1.12× | 32.9 | −9% |
| 1.5× | 6.68 M | **72.02** | +1.0 (0.52) | 75.7 | 1.33× / 1.16× | 26.8 | −17% |
| 2× | 4.86 M | 70.97 | −0.1 (0.98) | 72.3 | 1.42× / 1.14× | 19.5 | −25% |
| 3× | 3.26 M | 69.80 | −1.2 (0.50) | 74.0 | 1.81× / 1.43× | 13.1 | −33% |

Before fine-tuning (BN recalibrated): 64.92 / 65.51 / 62.65 / 60.30 at 1.25 / 1.5 / 2 / 3× (all significantly below FP32); right after the factorization, before BN recalibration (GPU): 37.8 at 2× and 23.8 at 3× (spatial SVD: 68.7 and 59.0).

The three low-rank methods at the same targets (validation macro F1, speed-up on 1 thread, each from its own CPU session; spatial SVD 2× and Tucker-2 2×: mean of 3 seeds, the rest seed 42):

| MAC reduction | Spatial SVD | Channel SVD | Tucker-2 |
|---|---|---|---|
| 1.25× | 71.82, 1.14× | 71.27, 1.20× | – |
| 1.5× | 71.82, 1.12× | 72.02, 1.33× | – |
| 2× | 70.98, 1.39× | 70.97, 1.42× | **71.78, 1.56×** |
| 3× | 67.12, 1.67× | 69.80, 1.81× | **72.47, 1.85×** |

- **No significant change vs FP32 at any target** (p ≥ 0.5), with 1.2–1.8× speed-up on 1 thread and 26–71% fewer parameters. Fine-tuning is essential: the factorization alone costs 5–11 points, more than spatial SVD.
- **Between the other two methods:** as accurate as spatial SVD up to 2× and slightly faster at every target; clearly better at 3× (69.8 vs 67.1). Below Tucker-2 in both macro F1 and speed at 2× and 3×: two convs per layer instead of three does not make it faster, because Tucker-2 also shrinks the input channels of its 3×3 core.
- **Limits:** one seed and no test result yet; Tucker-2 showed that a validation lead of 1–2 points may not hold on test (section 13 above). Combining with INT8 was not tried.

### CP decomposition (validation only)

The fourth low-rank method, run after channel SVD. FP32 only, seed 42 only, **not scored on the test split**; it does not replace the final model. Details, per-layer ranks and a pipeline figure: [low_rank/cp/README.md](low_rank/cp/README.md).

**Method** (Lebedev et al., 2015): each block 3×3 conv (C → N) becomes four convs with no nonlinearity between them: a 1×1 conv C → R, a 3×1 and a 1×3 depthwise conv on R channels, and a 1×1 conv R → N. The factors come from a CP decomposition of rank R of the 3×3 weight tensor, fitted by CP-ALS (own implementation, float64, at most 200 sweeps); the last 1×1 conv is then refitted by least squares on the real outputs of the original conv. CP has no exact full rank, so each 4-conv chain is checked instead to equal a plain conv with the CP-reconstructed weight (all 16 layers: ≤ 3.4e-7). Everything else is shared with spatial SVD and channel SVD: the same 16 block convs and 2,000 calibration train images, greedy per-layer rank selection, BatchNorm recalibration and fine-tuning (10 epochs, best validation macro F1 kept). Targets 2× and 3× fewer MACs in the block convs (achieved 2.01× and 3.02×). Ranks go up to 1,152 on 512-channel layers, because the depthwise convs cost almost no MACs.

**Speed check first** (random weights, as for Tucker-2, [results/speed_check.md](low_rank/cp/results/speed_check.md)): CP was no faster than the other three methods on 1 thread and slower than FP32 on 4 threads (0.76× at 2×). It was trained anyway to complete the accuracy comparison.

Code: [compress_cp.py](low_rank/cp/compress_cp.py) (rank search about 80 min on the GPU, then about 6 min per target); evaluation with [evaluate.py](evaluation/evaluate.py) (section 5 protocol, FP32 timed in the same session at 50.6 ms): [results/evaluation/](low_rank/cp/results/evaluation/). Every model passed the fused-vs-unfused check and matches its training-time validation result within 2 images.

| CP | Params | Macro F1 | Change vs FP32 (p) | Melanoma recall | Speed-up 1 / 4 threads | Size (MB) | Energy |
|---|---|---|---|---|---|---|---|
| FP32 baseline | 11.18 M | 71.04 | – | 66.5 | 1.00× / 1.00× | 44.8 | – |
| 2× | 4.80 M | 69.89 | −1.2 (0.56) | 74.6 | 1.57× / 0.95× | 19.3 | **+27%** |
| 3× | 3.24 M | 71.98 | +0.9 (0.61) | 77.5 | 1.81× / 0.97× | 13.1 | −6% |

Before fine-tuning (BN recalibrated): 66.98 and 66.44 (both significantly below FP32); right after the factorization (GPU): 66.1 at 2× and 58.8 at 3×, much closer to FP32 than channel SVD (37.8 and 23.8).

- **Accuracy kept:** no significant change in macro F1 at 2× or 3× (3.24 M parameters at 3×; Tucker-2: 3.07 M); melanoma recall rises significantly at both targets.
- **No speed-up on 4 threads** (0.95× and 0.97×), where the other three methods reach 1.1–1.4×: the four thin convs per layer, two of them depthwise, use the threads poorly. On 1 thread it is as fast as channel SVD (1.81× at 3×).
- **Energy:** +27% at 2× and −6% at 3× (estimate from run time: CP is slower than FP32 in the batched throughput run), against −25% and −33% for channel SVD.
- **Conclusion:** on this CPU, CP is the weakest of the four low-rank methods for efficiency; Tucker-2 remains the best in FP32. Limits as for channel SVD: one seed, no test result, INT8 not tried (INT8 would add three intermediate activations per conv).

## 14. Combining: spatial SVD 2× + INT8 (static PTQ and QAT)

The two kinds of compression act on different things: spatial SVD reduces the **number** of operations (half the MACs and parameters), INT8 the **cost** of each one (8-bit weights and activations, integer kernels). The three fine-tuned SVD 2× models (seeds 42, 1, 2) were quantized in two ways, each with **exactly the recipe of section 6**:

- **Static PTQ** ([quantize_ptq.py](low_rank/spatial_svd/quantize_ptq.py)): eager mode, x86 engine, `get_default_qconfig` (weights INT8 per channel, activations INT8), calibrated on the same 1,000 class-stratified training images (calibration seed 42) as the saved `ptq_static` model; no training. Before quantization every Conv-BN(-ReLU) is fused; in a factorized conv the BatchNorm (and, after `conv1`, the ReLU) is fused with the 1×3 conv, and the output of the 3×1 conv becomes an INT8 activation of its own.
- **QAT** ([qat_svd.py](low_rank/spatial_svd/qat_svd.py), reusing [qat.py](quantization/qat/qat.py)): the same fusion in QAT form, observers initialized from the static-PTQ calibration (checked: before training the QAT model gives exactly the SVD + PTQ predictions), then 10 epochs with the QAT schedule of section 6 (lr 1e-5, cosine, BatchNorm frozen and observers off for the last 3 epochs), training seed = the SVD model's seed, CPU; the final (epoch-10) model is kept.

Checks: all 36 conv/linear layers are INT8 with per-channel weights, each saved TorchScript file reloads to identical outputs, the FP32 SVD models are unchanged, and the CPU evaluation reproduces the accuracies saved by both scripts exactly.

All models below were evaluated **in one session** (protocol of section 5): [results/evaluation_int8/](low_rank/spatial_svd/results/evaluation_int8/). SVD + INT8 rows: mean of 3 seeds [range]; plots show each of them as one mean-of-3-seeds entry.

| Model | Macro F1 | Accuracy | Balanced accuracy | Latency, 1 thread | Speed-up | 4 threads | Size (MB) | Peak RAM (MB) | Energy |
|---|---|---|---|---|---|---|---|---|---|
| FP32 | 71.04 | 82.2 | 71.5 | 50.9 ms | 1× | 14.9 ms (1×) | 44.8 | 78 | – |
| Spatial SVD 2× (seed 42) | 70.63 | 81.5 | 70.2 | 36.7 ms | 1.39× | 13.5 ms (1.10×) | 21.5 | 59 | −27% |
| INT8 static PTQ | 70.72 | 82.4 | 71.2 | 6.8 ms | 7.44× | 2.12 ms (7.0×) | 11.3 | 53 | −87% |
| INT8 QAT | 71.18 | 82.7 | 71.0 | 6.8 ms | 7.50× | 2.14 ms (6.9×) | 11.3 | 53 | −87% |
| **SVD 2× + INT8 static PTQ** | **70.28** [69.70–70.59] | 80.7 [80.2–81.8] | **71.3** [70.5–71.7] | **5.05 ms** | **10.1×** | **1.88 ms (7.9×)** | **5.6 (8×)** | **47** | **−90%** |
| SVD 2× + INT8 QAT | 69.83 [68.33–71.37] | 81.9 [80.6–82.6] | 68.3 [66.7–70.4] | 5.05 ms | 10.1× | 1.89 ms (7.9×) | 5.6 (8×) | 47 | −90% |

- **The gains multiply.** On top of INT8, SVD 2× adds a further 1.35× on 1 thread (5.05 vs 6.8 ms; 1.39× in FP32) and 1.13× on 4 threads. PTQ and QAT give the same speed (same INT8 architecture), and the 6 models time within 0.06 ms of each other.
- **Smallest and leanest model of the project:** 5.6 MB (half of INT8 alone, 8× smaller than FP32) and the lowest peak memory (47 MB).
- **Static PTQ keeps every class-balanced metric:** macro F1, balanced accuracy, AUC and melanoma recall are not significantly changed for any seed (p ≥ 0.43, melanoma p ≥ 0.05). Plain accuracy drops by 2.0 points for seeds 42 and 1 (p = 0.012 and 0.018), not for seed 2: quantization mainly shifts predictions of the majority class (benign nevi), without hurting the rare classes.
- **QAT does not help here, unlike on FP32.** It brings plain accuracy back (81.9; no seed significantly below FP32), but at the cost of the rare classes: balanced accuracy is **significantly lower for 2 of 3 seeds** (67.8 and 66.7; p = 0.036 and 0.010; AUC too for seed 2), and its macro F1 varies much more between seeds (68.3–71.4). The SVD model has already been fine-tuned for 10 epochs; 10 more epochs of QAT mostly re-weight the classes, which the macro metrics of this project penalize.
- **Chosen combined model: SVD 2× + INT8 static PTQ:** 10× faster, 8× smaller, 90% less energy, no significant change in any class-balanced metric, and no training beyond the SVD fine-tuning.

## 15. Final evaluation on the held-out test set (1,502 images)

Every result above is on the validation split, which was also used for every choice (epochs, settings, final model), so it is slightly optimistic. The test split had never been loaded before this evaluation. Before loading it, the list of models and every choice were frozen in [evaluation/test_protocol.md](evaluation/test_protocol.md). Then **all 11 evaluation sessions (96 model runs, every model of every method) were repeated once on the test split**, with the same model lists. Nothing was retrained or re-selected afterwards.

- **How:** `evaluate.py --split test --device cuda --efficiency-from <validation session>`. Performance metrics were computed on the GPU for FP32 models and on the CPU for INT8 models, which have no GPU kernels. On validation, this gives the CPU scores to within 3e-16. Speed, size and energy are the CPU measurements of the validation sessions, because they do not depend on the images. Results are in a sibling `*_test` folder of every session; the validation folders are unchanged. Every model evaluated in several sessions (FP32 in all 11) gets identical scores.
- **Speed and energy re-measured on test images for the finalists.** FP32, INT8 static PTQ, INT8 QAT, SVD 2× and SVD 2× + PTQ (3 seeds) were evaluated again with the full CPU protocol on the test images, scores included ([evaluation_finalists_test/](low_rank/spatial_svd/results/evaluation_finalists_test/)). The CPU test scores equal the GPU ones (largest difference 2e-6). Speed and energy agree with the validation measurements: SVD 2× + PTQ is 10.1× faster at 1 thread (5.04 ms vs 51.1 ms for FP32), 7.2–7.9× at 4 threads, and uses an estimated 90.5% less energy; INT8 PTQ / QAT 7.4–7.5×, SVD 2× 1.37×.
- **Tables:**
  - [validation_vs_test.md](evaluation/tables/validation_vs_test.md): the chosen setting of each method on both splits;
  - [comparison_table.pdf](evaluation/tables/comparison_table.pdf), table 3 (also in the test PDF): **every model on the validation and the test split side by side**, with speed-up, size and energy;
  - [comparison_table_test.pdf](evaluation/tables/comparison_table_test.pdf): every model, test split;
  - [low_rank/spatial_svd/comparaison/](low_rank/spatial_svd/comparaison/): the final model, all metric types (`*_test`).
- **Plots:** seeds of the same setting averaged into one entry, labelled with its seeds, for the validation and the test sessions ([evaluation/replot_seed_means.py](evaluation/replot_seed_means.py)). Sessions holding seeds 1 and 2 only show the mean of those two; the 3-seed means are in the tables.

| Method (chosen on validation) | Seeds | Macro F1, validation | Macro F1, test | Balanced acc., test | Accuracy, test | Speed-up, 1 thread | Size (MB) | Energy |
|---|---|---|---|---|---|---|---|---|
| FP32 baseline | 1 | 71.04 | 72.42 | 73.38 | 81.76 | 1.00× | 44.8 | – |
| FP32 control (+10 epochs, no compression) | 3 | 72.27 | 69.98 (−2.4) | 72.67 | 80.83 | 1.00× | 44.8 | −2% |
| Weight-only INT8, per-channel | 1 | 71.03 | 72.60 (+0.2) | 72.25 | 81.96 | 1.00× | 11.3 | −2% |
| Static PTQ INT8 | 1 | 70.72 | 72.62 (+0.2) | 73.41 | 81.96 | 7.47× | 11.3 | −87% |
| QAT INT8 | 3 | 71.36 | 71.88 (−0.5) | 72.26 | 81.71 | 7.52× | 11.3 | −87% |
| Unstructured pruning 70% | 3 | 74.02 | 72.59 (+0.2) | 74.54 | 82.11 | 1.00× | 44.8 | −2% |
| Filter pruning 10% | 3 | 70.39 | 68.25 (−4.2; 2/3 sig.) | 70.44 | 79.89 | 1.07× | 36.3 | −6% |
| Whole-block pruning, 2 blocks | 3 | 71.23 | 68.43 (−4.0; 2/3 sig.) | 72.03 | 78.94 (3/3 sig.) | 1.27× | 43.3 | −22% |
| Residual-branch pruning, 2 branches | 3 | 71.02 | 67.87 (−4.6; 1/3 sig.) | 71.23 | 78.74 (3/3 sig.) | 1.25× | 43.3 | −22% |
| **Spatial SVD 2×** | 3 | 70.98 | **72.23 (−0.2)** | 73.10 | 81.54 | 1.39× | 21.5 | −25% |
| **SVD 2× + static PTQ (final model)** | 3 | 70.28 | **71.39 (−1.0)** | **73.90** | 80.18 (2/3 sig.) | **10.1×** | **5.6** | **−90%** |
| SVD 2× + QAT | 3 | 69.83 | 71.70 (−0.7) | 71.24 | 81.14 | 10.1× | 5.6 | −90% |

In brackets: change vs FP32 in points, and the number of seeds whose change is significant (paired bootstrap, p < 0.05). Without a count, no seed is significant.

- **The conclusions on quantization and low rank hold on test.**
  - Static PTQ, spatial SVD 2× and SVD 2× + PTQ show no significant macro-F1 or balanced-accuracy change for any seed. QAT has no significant macro-F1 change, but its balanced accuracy is significantly lower for 1 of 3 seeds.
  - The final model, SVD 2× + static PTQ, keeps macro F1 and balanced accuracy (73.90, slightly above FP32) while being 10× faster, 8× smaller and using an estimated 90% less energy.
  - As on validation, it loses about 1.6 points of plain accuracy (significant for 2 of 3 seeds). On test it also loses 0.7 points of macro AUC (significant for all 3 seeds; SVD + QAT too).
- **The pruning results do not hold on test.**
  - Filter (10%), whole-block (2 blocks) and residual-branch (2 branches) pruning, all at no loss on validation, lose 4.0–4.6 points of macro F1 on test (significant for 1–2 of 3 seeds) and 1.9–3.0 points of accuracy.
  - The FP32 control, the same 10-epoch fine-tuning without pruning, also drops from +1.2 to −2.4 points.
  - So a large part of the gap comes from the fine-tuning itself: each model keeps the epoch with the best validation macro F1, which overfits the validation split. Pruned − control stays the cleaner measure of pruning alone.
  - Spatial SVD 2× was fine-tuned and selected the same way and still holds on test, so the selection does not explain everything. Removing whole blocks or filters seems to leave the model more fragile than factorizing its convolutions. With 3 seeds, this is an observation, not a proven cause.
- **Unstructured pruning (70%)** stays at the FP32 level on test (72.59), but still gives no speed gain.
- **Recommendation unchanged:** spatial SVD 2× + INT8 static PTQ is the final model. The test split confirms that it keeps the class-balanced metrics of FP32, at a cost of 1–2 points of plain accuracy and 0.7 points of AUC.

## Next steps

- Done: final evaluation on the held-out test set (section 15).
- Fine-tuning protocol for pruning: the test drop of the control shows that selecting the epoch on validation overfits it. A fixed number of epochs (or a separate selection split) would give more reliable pruning results.
- Done: Tucker-2 (section 13), evaluated on validation and test. Better than spatial SVD at 3× in FP32, but it loses about 26 points with INT8 PTQ and is slower than SVD 2× + INT8.
- Done: channel-wise SVD (section 13), validation only, seed 42. Between spatial SVD and Tucker-2 in FP32. Not yet scored on test (it would be a fourth test round, logged in [test_protocol.md](evaluation/test_protocol.md)); INT8 not tried.
- Done: CP decomposition (section 13), validation only, seed 42. Keeps macro F1 but gives no speed-up on 4 threads and little or negative energy saving; not scored on test, INT8 not tried.
- Seeds 1 and 2 for filter pruning 20%, the only borderline setting with a single seed (2 training runs + 1 CPU evaluation, under 1 hour).
- Longer fine-tuning (e.g. 30 epochs) for the borderline pruning settings (3 blocks, 20% filters), to check whether their loss is due to too short a fine-tuning.
- Combine pruning and quantization: 2 blocks removed (or 3, if longer fine-tuning recovers it) + INT8 static PTQ / QAT, to compare with SVD 2× + INT8.
- Paired bootstrap of each pruned model against its control (inference only), to give pruned − control a confidence interval.

## Reproduce

See [resnet18_finetunning/README.md](resnet18_finetunning/README.md). The model checkpoints (`.pth`) are gitignored and are not in the repository.

**Spatial SVD (section 13)**, from the repository root (needs `resnet18_finetunning/results/strong_cosine25_resnet18/resnet18_baseline.pth` and the dataset in `dataset/`):

```bash
# 1. Calibration, rank search, BatchNorm recalibration, fine-tuning (about 15 min per target on 24 CPU threads)
python low_rank/spatial_svd/compress_spatial_svd.py --targets 1.25 1.5 2 3 --seeds 42 --device cpu --threads 24
# 2. CPU evaluation (section 5 protocol; about 2 h for 9 models). The FP32 row is timed again only so that every
#    model is timed in the same session; the saved baseline results are not changed.
python evaluation/evaluate.py --models fp32 svd125_seed42_recal svd125_seed42 svd150_seed42_recal svd150_seed42 \
    svd200_seed42_recal svd200_seed42 svd300_seed42_recal svd300_seed42 --results-dir low_rank/spatial_svd/results/evaluation
# 3. final_metrics.json and comparison.md per run, results/comparison.md for all runs
python low_rank/spatial_svd/compress_spatial_svd.py --report
```

**SVD 2× + INT8 static PTQ and QAT (section 14)** and the **Tucker-2 speed check** (CPU only). evaluate.py draws one entry per seed; the section-14 plots average the seeds with `plot_results.main(..., groups={"svd200_ptq_mean3": [...], "svd200_qat_mean3": [...]})`:

```bash
CUDA_VISIBLE_DEVICES="" python low_rank/spatial_svd/quantize_ptq.py --target 2 --seeds 42 1 2
CUDA_VISIBLE_DEVICES="" python low_rank/spatial_svd/qat_svd.py --target 2 --seeds 42 1 2 --device cpu   # about 50 min
CUDA_VISIBLE_DEVICES="" python evaluation/evaluate.py --models fp32 ptq_static qat svd200_seed42 svd200_seed42_ptq \
    svd200_seed1_ptq svd200_seed2_ptq svd200_seed42_qat svd200_seed1_qat svd200_seed2_qat \
    --results-dir low_rank/spatial_svd/results/evaluation_int8   # about 70 min
CUDA_VISIBLE_DEVICES="" python low_rank/tucker2/speed_check.py   # about 15 min
```

**Tucker-2 with real weights (section 13):**

```bash
python low_rank/tucker2/compress_tucker2.py --targets 2 3                     # probe: factorize + BN recalibration
CUDA_VISIBLE_DEVICES="" python low_rank/tucker2/time_probe.py                 # CPU speed of the probe models
python low_rank/tucker2/finetune_tucker2.py --target 2 --seed 42              # fine-tuning (about 4 min on GPU)
python low_rank/tucker2/finetune_tucker2.py --target 2 --seed 1; python low_rank/tucker2/finetune_tucker2.py --target 2 --seed 2
python low_rank/tucker2/finetune_tucker2.py --target 3 --seed 42
python low_rank/tucker2/ptq_tucker2.py --target 2 --seed 42                   # INT8 PTQ + timing vs SVD 2x + PTQ
python low_rank/tucker2/ptq_tucker2.py --target 2 --seed 1 --no-timing; python low_rank/tucker2/ptq_tucker2.py --target 2 --seed 2 --no-timing
MODELS="fp32 svd200_seed42 svd200_seed42_ptq tucker200_seed42_recal tucker200_seed42 tucker200_seed1 tucker200_seed2 \
    tucker300_seed42_recal tucker300_seed42 tucker200_seed42_ptq tucker200_seed1_ptq tucker200_seed2_ptq"
CUDA_VISIBLE_DEVICES="" python evaluation/evaluate.py --results-dir low_rank/tucker2/results/evaluation --models $MODELS
python evaluation/evaluate.py --split test --device cuda --efficiency-from low_rank/tucker2/results/evaluation \
    --results-dir low_rank/tucker2/results/evaluation_test --models $MODELS
```

**Channel-wise SVD (section 13):**

```bash
python low_rank/channel_svd/compress_channel_svd.py --targets 1.25 1.5 2 3      # about 25 min on the GPU
MODELS="fp32 csvd125_seed42_recal csvd125_seed42 csvd150_seed42_recal csvd150_seed42 csvd200_seed42_recal \
    csvd200_seed42 csvd300_seed42_recal csvd300_seed42"
CUDA_VISIBLE_DEVICES="" python evaluation/evaluate.py --results-dir low_rank/channel_svd/results/evaluation --models $MODELS
```

**CP decomposition (section 13):**

```bash
CUDA_VISIBLE_DEVICES="" python low_rank/cp/speed_check_cp.py                 # speed check, random weights (about 20 min)
python low_rank/cp/compress_cp.py --targets 2 3                               # about 90 min on the GPU
CUDA_VISIBLE_DEVICES="" python evaluation/evaluate.py --models fp32 cp200_seed42_recal cp200_seed42 \
    cp300_seed42_recal cp300_seed42 --results-dir low_rank/cp/results/evaluation   # about 90 min
```

**Final test-set evaluation (section 15).** Each validation session is repeated with `--split test` into a sibling `*_test` folder (model lists: [evaluation/test_protocol.md](evaluation/test_protocol.md)). For example:

```bash
python evaluation/evaluate.py --split test --device cuda --efficiency-from low_rank/spatial_svd/results/evaluation_int8 \
    --results-dir low_rank/spatial_svd/results/evaluation_int8_test --models fp32 ptq_static qat svd200_seed42 \
    svd200_seed42_ptq svd200_seed1_ptq svd200_seed2_ptq svd200_seed42_qat svd200_seed1_qat svd200_seed2_qat
python evaluation/replot_seed_means.py                      # comparison plots of every session, seeds averaged
python evaluation/tables/validation_vs_test.py               # validation vs test summary
cd evaluation/tables && python make_comparison_table.py --split test && pdflatex -jobname=comparison_table_test preview_test.tex
python low_rank/spatial_svd/comparaison/plot_comparison.py --split test
```

Without `--efficiency-from`, the session is timed again on the CPU (about 7 min per model).

The per-layer candidate fits are cached in `low_rank/spatial_svd/results/layer_candidates.json` (use `--recompute-candidates` to redo them). `--device cuda` works when a GPU is free. On CPU while the GPU is full, run every command with `CUDA_VISIBLE_DEVICES=""`: the shared data loader pins memory whenever a GPU is visible, which fails on a full GPU.
