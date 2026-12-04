"""Figure explaining the spatial-SVD method step by step (same style as the filter-pruning process figure):
  top     the pipeline, from the FP32 model to the CPU evaluation
  middle  left: what happens to one 3x3 convolution; right: the rank chosen for each of the 16 block convs
  bottom  measured validation macro F1 through the process, for each target (seed 42)

Reads results/<run>/{svd_ranks.json, metrics.csv, training_history.csv} and results/baseline_reference.json.
Writes results/simple/svd_process.{png,pdf}.

Usage: python low_rank/spatial_svd/plot_process.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = RESULTS / "simple"
INK, NOTE, GRID = "#1f1e1c", "#5f6368", "#e6e6e6"
FP32_COLOR = "#257de0"
TARGETS = [(125, "1.25×"), (150, "1.5×"), (200, "2×"), (300, "3×")]
COLORS = {125: "#33a02c", 150: "#ff7f00", 200: "#e31a1c", 300: "#6a3d9a"}  # ColorBrewer Paired, as in every SVD plot


def box(ax, x, y, w, h, title, body="", face="#ffffff", title_size=9.5, body_size=8.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", facecolor=face,
                                edgecolor=INK, linewidth=1))
    ax.text(x + w / 2, y + h * (0.8 if body else 0.5), title, ha="center", va="center", fontsize=title_size,
            fontweight="semibold")
    if body:
        ax.text(x + w / 2, y + h * 0.4, body, ha="center", va="center", fontsize=body_size, linespacing=1.4)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color=INK, linewidth=1.2))


def pipeline(ax):
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    steps = [
        ("1. FP32 model", "fine-tuned ResNet-18\n11.18 M params\n1.82 GMACs", "#ffffff"),
        ("2. Calibration", "2,000 training images\n(stratified); record the\ninput and output of\neach block 3×3 conv", "#f2f2f2"),
        ("3. Factorize", "each 3×3 conv →\n3×1 then 1×3 conv,\nfor many ranks r;\nfit on real data", "#e9e9e9"),
        ("4. Choose ranks", "per layer, lowest total\nerror for the target:\n1.25 / 1.5 / 2 / 3×\nfewer MACs", "#e0e0e0"),
        ("5. Recalibrate BN", "re-estimate BatchNorm\nstatistics on the\n2,000 images", "#d8d8d8"),
        ("6. Fine-tune", "10 epochs, Adam,\nlr 1e-4 cosine,\nclass-weighted CE,\nstrong augmentation", "#d0d0d0"),
        ("7. Evaluate", "CPU, fused +\nTorchScript, 1 & 4\nthreads, same protocol\nas every model", "#ffffff"),
    ]
    width, gap = 12.4, 2.0
    for i, (title, body, face) in enumerate(steps):
        x = 0.5 + i * (width + gap)
        box(ax, x, 8, width, 24, title, body, face, title_size=9.2, body_size=7.8)
        if i < len(steps) - 1:
            arrow(ax, x + width + 0.3, 20, x + width + gap - 0.3, 20)
    ax.text(0.5, 39, "How each spatial-SVD model is made (same procedure for every target; only the 16 3×3 convs of "
            "the residual blocks change)", fontsize=11, fontweight="semibold", va="top")
    centre = lambda i: 0.5 + i * (width + gap) + width / 2  # noqa: E731
    ax.annotate("", xy=(centre(2), 5), xytext=(centre(3), 5), arrowprops=dict(arrowstyle="<->", color=NOTE, lw=0.8))
    ax.text((centre(2) + centre(3)) / 2, 1.8, "no training: computed once per layer", ha="center", fontsize=7.5,
            color=NOTE)
    ax.annotate("", xy=(centre(4), 5), xytext=(centre(5), 5), arrowprops=dict(arrowstyle="<->", color=NOTE, lw=0.8))
    ax.text((centre(4) + centre(5)) / 2, 1.8, "validation F1 measured after each", ha="center", fontsize=7.5,
            color=NOTE)


def decomposition(ax):
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.set_title("Step 3 for one convolution (C input, N output channels)", loc="left", fontsize=10.5,
                 fontweight="semibold")
    # before
    ax.text(2, 50, "Before", fontsize=9.5, fontweight="semibold", color=NOTE)
    box(ax, 2, 33, 20, 12, "input", "C channels", "#ffffff", body_size=8)
    box(ax, 34, 33, 26, 12, "3×3 conv", "C → N", "#e0e0e0", body_size=8)
    box(ax, 72, 33, 20, 12, "output", "N channels", "#ffffff", body_size=8)
    arrow(ax, 22.6, 39, 33.4, 39)
    arrow(ax, 60.6, 39, 71.4, 39)
    ax.text(47, 29, "9·C·N multiplications per pixel", ha="center", fontsize=8, color=NOTE)
    # after
    ax.text(2, 22, "After", fontsize=9.5, fontweight="semibold", color=NOTE)
    box(ax, 2, 5, 16, 12, "input", "C channels", "#ffffff", body_size=8)
    box(ax, 24, 5, 21, 12, "3×1 conv", "C → r", "#f6d1d1", body_size=8)
    box(ax, 51, 5, 21, 12, "1×3 conv", "r → N", "#f6d1d1", body_size=8)
    box(ax, 78, 5, 16, 12, "output", "N channels", "#ffffff", body_size=8)
    arrow(ax, 18.6, 11, 23.4, 11)
    arrow(ax, 45.6, 11, 50.4, 11)
    arrow(ax, 72.6, 11, 77.4, 11)
    ax.text(48, 0.5, "3·r·(C + N) multiplications per pixel: fewer when r is small", ha="center", fontsize=8,
            color=NOTE)


def ranks(ax):
    data = {t: json.loads((RESULTS / f"svd{t}_seed42" / "svd_ranks.json").read_text())["layers"] for t, _ in TARGETS}
    layers = list(data[200])
    x = range(len(layers))
    for k, (t, label) in enumerate(TARGETS):
        y = [100 * v["rank"] / v["full_rank"] if v["decomposed"] else None for v in data[t].values()]
        ax.plot(x, [v if v is not None else float("nan") for v in y], marker="o", markersize=4.5, linewidth=1.6,
                color=COLORS[t], label=f"target {label}")
        kept = [i for i, v in enumerate(y) if v is None]  # one row per target, so markers never overlap
        ax.plot(kept, [88 - 5 * k] * len(kept), marker="x", markersize=6.5, markeredgewidth=1.6, linestyle="none",
                color=COLORS[t])
    ax.axhspan(70, 93, color="#f7f7f7", zorder=0)
    ax.text(-0.4, 91, "× = layer not factorized (kept as 3×3)", fontsize=7.5, color=NOTE, va="center")
    ax.set_xticks(list(x), [n.replace("layer", "L").replace(".conv", ".c") for n in layers], rotation=60,
                  fontsize=7.5)
    ax.set_ylabel("rank r, % of full rank")
    ax.set_ylim(0, 95)
    ax.set_yticks([0, 10, 20, 30, 40, 50, 60])
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Step 4: rank chosen for each block conv (seed 42)", loc="left", fontsize=10.5,
                 fontweight="semibold")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.72), fontsize=8, ncol=4, frameon=False)


def curves(ax):
    base = json.loads((RESULTS / "baseline_reference.json").read_text())["overall"]["f1_macro"] * 100
    for t, label in TARGETS:
        run = RESULTS / f"svd{t}_seed42"
        stages = pd.read_csv(run / "metrics.csv").set_index("stage")
        hist = pd.read_csv(run / "training_history.csv")
        hist = hist[hist["epoch"] >= 1]
        x = [-1, 0] + hist["epoch"].tolist()
        y = [stages.loc["raw", "f1_macro"] * 100, stages.loc["bn_recalibrated", "f1_macro"] * 100] + \
            (hist["val_f1_macro"] * 100).tolist()
        ax.plot(x, y, marker="o", markersize=4.5, markerfacecolor="white", linewidth=1.8, color=COLORS[t],
                label=f"target {label}")
        best = hist.loc[hist["val_f1_macro"].idxmax()]
        ax.plot(best["epoch"], best["val_f1_macro"] * 100, marker="*", markersize=13, color=COLORS[t],
                markeredgecolor=INK, linestyle="none", zorder=4)
    ax.axhline(base, color=FP32_COLOR, linestyle="--", linewidth=1.2, label=f"FP32 baseline ({base:.1f})")
    ax.axvspan(-1.5, -0.5, color="#f2f2f2", zorder=0)
    ax.axvspan(-0.5, 0.5, color="#dcdcdc", zorder=0)
    ax.text(5.5, 0.02, "step 6: fine-tuning (validation after each epoch)", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=8, color="#444444")
    ax.set_xticks(range(-1, 11), ["after\nstep 4", "after\nstep 5"] + [str(e) for e in range(1, 11)])
    ax.set_xlim(-1.6, 10.5)
    ax.set_xlabel("Stage / fine-tuning epoch")
    ax.set_ylabel("Validation macro F1 (%)")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Measured macro F1 through the process (seed 42; star = selected epoch)", loc="left",
                 fontsize=10.5, fontweight="semibold")
    ax.legend(loc="lower right", fontsize=8, ncol=1)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(15, 13))
    pipeline(fig.add_axes([0.02, 0.72, 0.96, 0.26]))
    decomposition(fig.add_axes([0.03, 0.40, 0.42, 0.28]))
    ranks(fig.add_axes([0.53, 0.43, 0.44, 0.24]))
    curves(fig.add_axes([0.06, 0.05, 0.91, 0.28]))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"svd_process.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", OUT / "svd_process.png")


if __name__ == "__main__":
    main()
