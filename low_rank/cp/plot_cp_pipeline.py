"""One-figure explanation of the CP decomposition pipeline (low_rank/cp), with the validation results of seed 42.

Top: the pipeline, step by step. Bottom left: what CP does to one 3x3 conv. Bottom right: validation macro F1 after
each stage, at 2x and 3x, against the FP32 baseline. Reads results/cp<t>_seed42/summary.json and baseline_reference.json;
writes results/cp_pipeline.png. Usage: python low_rank/cp/plot_cp_pipeline.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "low_rank" / "cp" / "results"
OUT = RES / "cp_pipeline.png"

INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
BOX, SHARED, CPBOX = "#f6f8fa", "#eef2f7", "#fff4e5"
COLORS = {2: "#2a6fdb", 3: "#d9480f"}  # fixed order: 2x blue, 3x orange

runs = {}
for t in (2, 3):
    p = RES / f"cp{t}00_seed42" / "summary.json"
    if p.exists():
        runs[t] = json.loads(p.read_text())
base = json.loads((RES / "baseline_reference.json").read_text())


def find_f1(d):
    if isinstance(d, dict):
        for k, v in d.items():
            if k == "f1_macro" and isinstance(v, (int, float)):
                return v
            r = find_f1(v)
            if r is not None:
                return r
    return None


base_f1 = find_f1(base)

fig = plt.figure(figsize=(13, 7.0), dpi=150)
fig.patch.set_facecolor("white")

# ---------------------------------------------------------------- top: pipeline
ax = fig.add_axes([0.02, 0.58, 0.96, 0.33])
ax.set_xlim(0, 100)
ax.set_ylim(0, 30)
ax.axis("off")
fig.text(0.02, 0.965, "CP decomposition of ResNet-18 (HAM10000): what was done", fontsize=15, weight="bold", color=INK)
fig.text(0.02, 0.935, "Seed 42, validation split only (test never loaded). Orange steps are specific to CP; "
         "grey steps are shared with spatial SVD, Tucker-2 and channel SVD.", fontsize=9.5, color=MUTED)

steps = [
    ("0  Speed check", "random weights, CPU\n2x: 1.45x (1T) / 0.76x (4T)\n3x: 1.68x / 0.91x\nno speed advantage", SHARED),
    ("1  Start", "fine-tuned FP32\nResNet-18: its 16\nblock 3x3 convs (stem,\nshortcuts, fc untouched)", SHARED),
    ("2  Calibration", "2,000 train images\n(same as spatial SVD)\nfit on 3/4,\nerror on held-out 1/4", SHARED),
    ("3  CP fit per layer", "CP-ALS on the weights\n(float64, <=200 sweeps)\n+ least-squares refit\nof the last 1x1 conv", CPBOX),
    ("4  Candidates", "~32 ranks per layer\n(8 ... 2,232); structural\ncheck 6e-8 ... 3.4e-7,\nall 16 layers pass", CPBOX),
    ("5  Rank selection", "greedy walk on each\nlayer's (MACs, error)\nhull until 2x or 3x\nfewer block-conv MACs", SHARED),
    ("6  BN recalibration", "rebuild model,\nre-estimate BatchNorm\nstatistics on train", SHARED),
    ("7  Fine-tuning", "10 epochs, Adam 1e-4,\ncosine; keep best\nvalidation macro F1\nthen fuse + save", SHARED),
]
n, gap, y0, h = len(steps), 1.3, 6, 20
w = (99.2 - (n - 1) * gap) / n
for i, (title, body, fc) in enumerate(steps):
    x = i * (w + gap) + 0.4
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=1.2", fc=fc, ec=GRID, lw=1.2))
    ax.text(x + w / 2, y0 + h - 3.0, title, ha="center", va="center", fontsize=9.5, weight="bold", color=INK)
    ax.text(x + w / 2, y0 + h / 2 - 2.2, body, ha="center", va="center", fontsize=7.6, color=INK, linespacing=1.35)
    if i < n - 1:
        ax.add_patch(FancyArrowPatch((x + w + 0.1, y0 + h / 2), (x + w + gap - 0.1, y0 + h / 2),
                                     arrowstyle="-|>", mutation_scale=11, color=MUTED, lw=1.2))
ax.text(0.4, 0.8, "Then: CPU evaluation (fused, TorchScript, batch 1, 1 and 4 threads) with evaluation/evaluate.py",
        fontsize=8.5, color=MUTED, style="italic")

# ---------------------------------------------------------------- bottom left: one layer
bx = fig.add_axes([0.02, 0.02, 0.46, 0.50])
bx.set_xlim(0, 100)
bx.set_ylim(-2, 60)
bx.axis("off")
bx.text(0, 57, "What CP does to one 3x3 conv (C in, N out, rank R)", fontsize=11, weight="bold", color=INK)


def box(a, x, y, w, h, text, fc):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=1", fc=fc, ec=GRID, lw=1.2))
    a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, color=INK, linespacing=1.3)


box(bx, 2, 26, 22, 14, "3x3 conv\nC -> N\n9CN weights", BOX)
bx.add_patch(FancyArrowPatch((25, 33), (33, 33), arrowstyle="-|>", mutation_scale=14, color=MUTED, lw=1.5))
chain = [("1x1 conv  C -> R", "mixes channels"), ("3x1 depthwise, R ch.", "vertical filter"),
         ("1x3 depthwise, R ch.", "horizontal filter"), ("1x1 conv  R -> N", "refit on real outputs")]
for k, (a_, b_) in enumerate(chain):
    y = 46 - k * 10
    box(bx, 35, y, 30, 7.5, a_, CPBOX)
    bx.text(67, y + 3.75, b_, va="center", fontsize=8, color=MUTED)
    if k < 3:
        bx.add_patch(FancyArrowPatch((50, y - 0.1), (50, y - 2.4), arrowstyle="-|>", mutation_scale=9, color=MUTED))
bx.text(0, -1, "W[n,c,i,j] ~ sum_r A[n,r] B[c,r] U[i,r] V[j,r]   (no nonlinearity between the four convs)\n"
        "Depthwise convs cost almost no MACs, so CP needs high ranks (up to 2,232 > 512 channels):\n"
        "fewer MACs and parameters, but four thin layers that use CPU threads poorly.",
        fontsize=8, color=MUTED, linespacing=1.4)

# ---------------------------------------------------------------- bottom right: F1 by stage
cx = fig.add_axes([0.56, 0.08, 0.36, 0.38])
stages = ["raw", "recal", "selected"]
labels = ["after CP fit\n(no training)", "after BN\nrecalibration", "after\nfine-tuning"]
vals = {t: [100 * s[k]["f1_macro"] for k in stages] for t, s in runs.items()}
for t, s in runs.items():
    ys = vals[t]
    cx.plot(range(3), ys, "-o", color=COLORS[t], lw=2, ms=8, mec="white", mew=1.5,
            label=f"CP {t}x  ({s['params_after'] / 1e6:.2f} M params, {s['gmacs_after']:.2f} GMACs)")
    for i, v in enumerate(ys):
        cx.annotate(f"{v:.1f}", (i, v), textcoords="offset points", xytext=(0, 9 if v >= max(vv[i] for vv in vals.values()) else -16),
                    ha="center", fontsize=8.5, color=INK)
if base_f1:
    cx.axhline(100 * base_f1, color=MUTED, ls="--", lw=1.2)
    cx.text(2.32, 100 * base_f1, f"FP32 baseline\n{100 * base_f1:.1f}", va="center", fontsize=8.5, color=MUTED)
cx.set_xticks(range(3), labels, fontsize=8.5, color=INK)
cx.set_xlim(-0.3, 2.3)
cx.set_ylim(min(min(v) for v in vals.values()) - 2.5, max(max(v) for v in vals.values()) + 1.5)
cx.set_ylabel("validation macro F1 (%)", fontsize=9, color=INK)
cx.grid(axis="y", color=GRID, lw=0.8)
cx.set_axisbelow(True)
for side in ("top", "right"):
    cx.spines[side].set_visible(False)
for side in ("left", "bottom"):
    cx.spines[side].set_color(GRID)
cx.tick_params(colors=MUTED, labelsize=8.5)
cx.legend(loc="lower right", fontsize=8.5, frameon=False)
fig.text(0.56, 0.49, "Validation macro F1 after each stage (seed 42)",
         fontsize=11, weight="bold", color=INK)

fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print(OUT)
