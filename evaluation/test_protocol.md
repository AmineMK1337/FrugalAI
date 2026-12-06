# Final evaluation on the held-out test split

Written on 2026-12-05, **before the test split was loaded for the first time**. Until this date every result in the
project (README, tables, plots) is on the validation split; the test split was never used for training, calibration,
selection or evaluation.

## Rule

Every choice stays the one made on the validation split: the settings of each method, the selected epochs, the chosen
settings below and the final model. The test results are reported as they come out, for every model listed here, and
nothing is retrained, re-tuned or re-selected after seeing them.

## Choices made on validation (frozen)

| Method | Chosen setting (validation) |
|---|---|
| Weight-only INT8 | per-channel |
| Static PTQ INT8 | W8A8, calibration seed 42 |
| QAT INT8 | W8A8 (seeds 42, 1, 2) |
| Unstructured pruning | 70% of weights zeroed (seeds 42, 1, 2) |
| Filter pruning | 10% of filters (seeds 42, 1, 2) |
| Whole-block pruning | 2 blocks (seeds 42, 1, 2) |
| Residual-branch pruning | 2 branches (seeds 42, 1, 2) |
| Spatial SVD | 2× fewer MACs in the block convs (seeds 42, 1, 2) |
| **Final model** | **Spatial SVD 2× + INT8 static PTQ (seeds 42, 1, 2)** |

## Sessions (same models and protocol as the validation sessions; results in a sibling `*_test` folder)

The protocol is the one of README section 5 (evaluation/evaluate.py, CPU only, fused + TorchScript, 1 and 4 threads,
3 repeats, CodeCarbon energy estimate, paired bootstrap vs FP32), with `--split test`. Each session repeats exactly
the model list of its validation session, FP32 included as the reference of that session. The validation folders are
not touched.

| # | Validation session | Test session | Models |
|---|---|---|---|
| 1 | low_rank/spatial_svd/results/evaluation_int8 | …/evaluation_int8_test | fp32, ptq_static, qat, svd200_seed42, svd200_seed{42,1,2}_ptq, svd200_seed{42,1,2}_qat |
| 2 | quantization/ptq/results/evaluation | …/evaluation_test | fp32, weight_only_per_channel, weight_only_per_tensor, ptq_static |
| 3 | quantization/qat/results/evaluation_seeds | …/evaluation_seeds_test | fp32, qat, qat_seed1, qat_seed2 |
| 4 | pruning/unstructured/results/evaluation | …/evaluation_test | fp32, sparse{30,50,70,90}_seed42, sparse70_seed{1,2} |
| 5 | pruning/structured/filter/results/evaluation | …/evaluation_test | fp32, control_seed{42,1,2}, pruned10_seed{42,1,2}, pruned{20,30,40}_seed42 |
| 6 | pruning/structured/whole_block/results/evaluation | …/evaluation_test | fp32, control_seed42, blocks{1..5}_seed42 |
| 7 | pruning/structured/whole_block/results/evaluation_seeds | …/evaluation_seeds_test | fp32, control_seed{1,2}, blocks{1..5}_seed{1,2} |
| 8 | pruning/structured/residual_branch/results/evaluation | …/evaluation_test | fp32, control_seed42, branches{1..8}_seed42 |
| 9 | pruning/structured/residual_branch/results/evaluation_seeds | …/evaluation_seeds_test | fp32, control_seed{1,2}, branches{1..8}_seed{1,2} |
| 10 | low_rank/spatial_svd/results/evaluation | …/evaluation_test | fp32, svd{125,150,200,300}_seed42 and their `_recal` versions |
| 11 | low_rank/spatial_svd/results/evaluation_seeds | …/evaluation_seeds_test | fp32, svd200_seed{1,2} |

## Addendum, 2026-12-06: Tucker-2 (added after the final evaluation above)

Tucker-2 was run after the test split had been used for the sessions above, so that every compression method is
measured on the baseline the same way. It does not replace the final model chosen above. Written **before any
Tucker-2 model was run on the test split**; every choice below was made on validation (low_rank/tucker2, README
section 13) and is frozen.

| Choice (validation) | Setting |
|---|---|
| Factorization | data-aware Tucker-2 of the 16 block 3x3 convs, spatial-SVD calibration subset and greedy rank selection |
| Targets | 2x (seeds 42, 1, 2) and 3x (seed 42), the targets probed; BN-recalibrated versions of seed 42 also listed |
| Epoch | best validation macro F1 of 10 (same recipe as spatial SVD) |
| INT8 | static PTQ of 2x, seeds 42, 1, 2 (calibration seed 42, the 1,000 images of SVD 2x + PTQ) |

| # | Validation session | Test session | Models |
|---|---|---|---|
| 12 | low_rank/tucker2/results/evaluation | …/evaluation_test | fp32, svd200_seed42, svd200_seed42_ptq (same-session references), tucker200_seed42_recal, tucker200_seed{42,1,2}, tucker300_seed42_recal, tucker300_seed42, tucker200_seed{42,1,2}_ptq |
