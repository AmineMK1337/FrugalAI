# Residual-branch pruning: which layers were ranked, and how

This report explains the ranking step of residual-branch pruning ([rank_branches.py](../../rank_branches.py)): which parts of ResNet-18 were candidates, how they were ranked, what order came out, and how far that order can be trusted. Pruning results after fine-tuning are in the main [README](../../../../../README.md), section 11.

## 1. What was ranked

ResNet-18 has a stem (`conv1`, `bn1`, ReLU, max-pool), then **4 stages of 2 BasicBlocks each (8 blocks)**, then global average pooling and the classifier `fc`. **The 8 BasicBlocks are the only candidates.** The stem and `fc` are never touched, and single convolutions are never ranked alone: one candidate is the **whole residual branch of one block**.

Each BasicBlock computes

```
output = ReLU( branch(x) + shortcut(x) )
branch(x)   = BN2( conv2( ReLU( BN1( conv1(x) ) ) ) )     <- two 3x3 convolutions: this is what is removed
shortcut(x) = x                                          (identity block)
            = BN( conv1x1, stride 2 (x) )                 (downsampling block: layer2.0, layer3.0, layer4.0)
```

**Removing a branch keeps the shortcut:**

- **Identity block:** the block becomes `ReLU(x) = x`, because its input comes out of a ReLU and is never negative. It is replaced by `nn.Identity()`. This is exactly whole-block removal.
- **Downsampling block:** the block becomes `ReLU(BN(conv1x1(x)))`. The 1×1 projection stays, so the resolution and channel count still change as before and the next layers still fit.

Before ranking, each replacement was checked on the real images. For every block the replaced module gives exactly the same output as the original block with its branch zeroed: maximum logit difference 0.0 for all 8 blocks. That check is stored in `checks.json`.

| Block | Stage | Feature map (H×W × channels) | Shortcut | Replaced by | Parameters removed | MACs removed per image |
|---|---|---|---|---|---|---|
| `layer1.0` | 1 | 56×56 × 64 | identity | `nn.Identity()` | 73,984 | 231 M |
| `layer1.1` | 1 | 56×56 × 64 | identity | `nn.Identity()` | 73,984 | 231 M |
| `layer2.0` | 2 | 56×56×64 → 28×28×128 | 1×1 conv, stride 2 | conv 1×1 + BN + ReLU | 221,696 | 173 M |
| `layer2.1` | 2 | 28×28 × 128 | identity | `nn.Identity()` | 295,424 | 231 M |
| `layer3.0` | 3 | 28×28×128 → 14×14×256 | 1×1 conv, stride 2 | conv 1×1 + BN + ReLU | 885,760 | 173 M |
| `layer3.1` | 3 | 14×14 × 256 | identity | `nn.Identity()` | 1,180,672 | 231 M |
| `layer4.0` | 4 | 14×14×256 → 7×7×512 | 1×1 conv, stride 2 | conv 1×1 + BN + ReLU | 3,540,992 | 173 M |
| `layer4.1` | 4 | 7×7 × 512 | identity | `nn.Identity()` | 4,720,640 | 231 M |

The whole model has 11.18 M parameters and 1.82 GMACs. Every identity block costs the same compute (231 M MACs), but its parameter count grows 4× per stage. The early blocks are therefore cheap to store but just as expensive to run, while `layer4.0` and `layer4.1` hold 74% of all parameters. The parameter and MAC counts were also checked against an analytic formula for every pruned model.

![Parameters and compute of each branch](fig1_blocks.png)

Whole-block pruning (section 10 of the README) can only remove the 5 identity blocks. Residual-branch pruning makes the 3 downsampling blocks removable too, which is the reason for this method.

## 2. How they were ranked

The method is the same as for whole-block pruning ([block_scoring.py](../../../block_scoring.py), `mode="shortcut"`):

1. **Data:** 2,000 **training** images, sampled per class (at least 50 per class) with seed 42:
   - nv 1,291, mel 221, bkl 221, bcc 103, akiec 64, df 50, vasc 50.
   - It is the same subset as for whole-block pruning (checked image by image).
   - No validation or test image is used, and no image shares a lesion with the validation or test split (leakage check: 0).
2. **Score:** the class-weighted cross-entropy on the subset, with the same class weights as training. The score is measured after **re-estimating the BatchNorm statistics** on the subset, because removing a branch changes the activations that the later BatchNorms see.
3. **Greedy search:**
   - At step 1, each of the 8 branches is removed on its own and scored; the one whose removal gives the lowest loss is removed for good.
   - At step 2, each of the 7 remaining branches is tried on top of that, and so on until all 8 are removed.
   - That gives the removal order; "k branches" means the first k of the order.
4. **Stability check:** the whole ranking was repeated on a second subset of 2,000 training images (seed 1).

The full model scores loss 0.193 and macro F1 88.1 on this subset; these are training images, so the scores are high.

## 3. Result: the greedy steps (subset seed 42)

Loss after BatchNorm re-estimation; macro F1 on the 2,000 subset images (%). "Runner-up" is the second-best candidate at that step.

| Step | Removed (best) | Loss | Macro F1 | Runner-up (loss, F1) | Worst candidate (loss, F1) |
|---|---|---|---|---|---|
| 1 | **`layer2.1`** | 0.330 | 83.9 | `layer1.0` (0.435, 79.5) | `layer4.1` (1.965, 11.2) |
| 2 | **`layer1.0`** | 0.807 | 70.2 | `layer1.1` (0.892, 70.4) | `layer3.0` (2.182, 44.2) |
| 3 | **`layer3.1`** | 1.753 | 57.8 | `layer4.1` (1.974, 11.2) | `layer3.0` (2.671, 36.6) |
| 4 | **`layer4.1`** | 1.979 | 11.2 | `layer1.1` (2.791, 39.1) | `layer2.0` (3.337, 38.9) |
| 5 | **`layer4.0`** | 1.965 | 11.2 | `layer1.1` (1.968, 11.2) | `layer2.0` (1.985, 11.2) |
| 6 | **`layer2.0`** | 1.961 | 11.2 | `layer1.1` (1.961, 11.2) | `layer3.0` (1.969, 11.2) |
| 7 | **`layer1.1`** | 1.960 | 11.2 | `layer3.0` (1.966, 11.2) | – |
| 8 | **`layer3.0`** | 1.964 | 11.2 | – | – |

Read each column of the grid from top to bottom: the cheapest branch (black box) is removed, and the remaining ones are scored again in the next column.

![How the branches were chosen](fig0_ranking_steps.png)

The same steps as bar charts, with the subset macro F1 of every candidate:

![Ranking steps in detail](fig0b_ranking_steps_detail.png)

All candidates at every step on one chart:

![Every greedy step](fig3_greedy_steps.png)

**Removal order used for pruning:** `layer2.1` → `layer1.0` → `layer3.1` → `layer4.1` → `layer4.0` → `layer2.0` → `layer1.1` → `layer3.0`.

Removing one branch alone (step 1 column, every candidate on the full model):

| Block | Loss increase | Macro F1 on the subset |
|---|---|---|
| `layer2.1` | +0.14 | 83.9 |
| `layer1.0` | +0.24 | 79.5 |
| `layer1.1` | +0.29 | 79.3 |
| `layer3.1` | +0.34 | 80.1 |
| `layer2.0` | +0.55 | 73.9 |
| `layer4.0` | +1.51 | 53.8 |
| `layer3.0` | +1.73 | 49.3 |
| `layer4.1` | +1.77 | 11.2 (single-class) |

![Each branch removed alone](fig2_single_removal.png)

## 4. How to read the ranking

- **Steps 1–3 are informative.** The cheapest branches to remove are identity blocks in the middle and early network (`layer2.1`, `layer1.0`, `layer3.1`), and the score differences between candidates are clear (0.1 or more in loss).
- **The downsampling blocks are expensive.** Removing `layer4.0` or `layer3.0` alone already drops subset macro F1 to about 50, and `layer2.0` to 74. Even with the shortcut kept, a 1×1 projection cannot replace the two 3×3 convolutions that change the resolution.
- **`layer4.1` is special.** Removing it alone makes the model predict a single class (macro F1 11.2 = one class out of 7, after BatchNorm re-estimation), yet it is chosen at step 4. By step 4 every other candidate gives a model that is confidently wrong, and its loss is higher (2.8 or more) than that of the collapsed model. The collapsed model outputs close to uniform probabilities, which gives a loss near ln 7 ≈ 1.95. This is a known weakness of a loss-based score: it can prefer a model that hedges over one that is wrong with confidence. Fine-tuning later recovers this model (macro F1 62.7 on validation with 4 branches removed, the same as whole-block pruning).
- **Positions 5–8 are not a real ranking.** From step 4 on, every candidate gives a single-class model (subset macro F1 11.2), and the losses differ by at most 0.02. The order of `layer4.0`, `layer2.0`, `layer1.1` and `layer3.0` is therefore decided by noise-level differences. That explains why 5 or more branches removed fail after fine-tuning (macro F1 49.8 and below, mean of 3 seeds). It also explains why the 5th removal here (`layer4.0`) does worse than the 5th whole block (`layer1.1`, 54.7): with a meaningful score, the cheap `layer1.1` would probably have come first.
- **Stability across subsets.** The second subset (seed 1) gives `layer2.1`, `layer1.1`, `layer3.1`, `layer4.1`, `layer4.0`, `layer2.0`, `layer1.0`, `layer3.0`:
  - The order is the same except that `layer1.0` and `layer1.1` swap. They are the two identical-cost blocks of stage 1, and their single-removal losses are close (+0.24 vs +0.29).
  - So for every k, the same **number of blocks per stage** is removed in both subsets.
  - The Kendall τ of 0.36 between the two orders comes entirely from this one swap. The two blocks are 5 positions apart (2nd and 7th), so swapping them reverses 9 of the 28 pairs.
  ![Order on the two subsets](fig4_order_seeds.png)

- **Same as whole-block pruning for 1–4.** The first 4 branches are all identity blocks, and their order matches the whole-block ranking. With 1–4 branches removed, the pruned models are exactly the whole-block models.

## 5. What this gives after fine-tuning

![Validation macro F1 after fine-tuning](fig5_after_finetune.png)

Each pruned model was fine-tuned with 3 seeds (42, 1, 2), as for whole-block pruning. The figure shows the mean and the range of the 3 seeds.

| Branches removed | Macro F1, mean [range] | Melanoma recall | Speed-up (1 thread) |
|---|---|---|---|
| 1 | 72.9 [72.2–74.0] | 70.9 | 1.11× |
| 2 | 71.0 [69.4–73.0] | 72.3 | 1.25× |
| 3 | 66.7 [66.2–67.1] | 66.5 | 1.44× |
| 4 | 62.6 [62.2–63.0] | 69.4 | 1.82× |
| 5 | 49.8 [48.6–50.8] | 72.4 | 2.06× |
| 6 | 42.7 [41.8–43.9] | 68.8 | 2.44× |
| 7 | 37.6 [37.1–38.5] | 68.0 | 3.25× |
| 8 | 32.8 [32.7–33.1] | 56.6 | 4.37× |

FP32: macro F1 71.0, melanoma recall 66.5; FP32 control (same fine-tuning, no pruning, 3 seeds): 72.3.

- **1–4 removed:** the same models as whole-block pruning, and the same scores within 1 point of the whole-block 3-seed means.
- **1–2 removed:** no significant loss against FP32 for any of the 3 seeds (paired bootstrap).
- **5 on:** the downsampling branches are removed and macro F1 falls to 49.8, then 42.7, 37.6 and 32.8, for every seed. The seed spread (at most 3.5 points) is far smaller than these losses, so the ranking's weak positions 5–8 lead to the same conclusion whatever the seed.
- **Melanoma recall** stays near 70% up to 7 branches while macro F1 collapses: the class-weighted training keeps melanoma, and the other rare classes are lost instead.

## 6. Conclusion

- The ranking covered the 8 residual branches of ResNet-18; the stem, `fc` and single layers were never candidates.
- The reliable part of the order is the first 3–4 removals, all identity blocks: `layer2.1`, `layer1.0`, `layer3.1`, then `layer4.1`.
- The three downsampling blocks are among the most important parts of the network, even with their shortcut kept.
- Beyond 4 removals the score can no longer separate the candidates, because every option already collapses the model on the subset.
- A more informative ranking there would need another criterion, for example macro F1 or a short fine-tuning per candidate. Given how much the model loses at 5 branches (−20 macro F1 points after fine-tuning), it would not change the conclusion that these blocks should be kept.

## Files

| File | Content |
|---|---|
| [selection/ranking_seed42.csv](../selection/ranking_seed42.csv) | Every greedy step and candidate: loss, F1, loss without BatchNorm re-estimation, Taylor score (computed for comparison, not used) |
| [selection/ranking_seed1.csv](../selection/ranking_seed1.csv) | The same for the second subset |
| [selection/ranking_comparison.csv](../selection/ranking_comparison.csv) | Removal position and single-removal score of each block, for both subsets |
| [selection/checks.json](../selection/checks.json) | Subset per class, leakage check, exactness check per block, class weights, orders, Kendall τ, file hashes |
| [selection/subset_seed42.csv](../selection/subset_seed42.csv), [subset_seed1.csv](../selection/subset_seed1.csv) | The 2,000 training images used for each ranking |
| [selection/run.log](../selection/run.log) | Log of the ranking run |
| `fig0_ranking_steps`, `fig0b_ranking_steps_detail`, `fig1_blocks` … `fig5_after_finetune` (.png, .pdf) | The figures of this report, made by [plot_ranking.py](../../plot_ranking.py) (`python pruning/structured/residual_branch/plot_ranking.py`) |
