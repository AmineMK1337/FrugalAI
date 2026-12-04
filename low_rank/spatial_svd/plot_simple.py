"""Simple FP32 vs spatial SVD 2x plots (same layout as quantization/qat/plot_simple.py): plain side-by-side bars, real
values on every bar, the answer in the title.

SVD 2x = mean of the three fine-tuning seeds (42, 1, 2). Seed 42 was evaluated in results/evaluation/, seeds 1 and 2
in results/evaluation_seeds/, each session with its own FP32 measurement. FP32 bars = mean of those two FP32
measurements; speed-ups and energy savings = mean of each seed's ratio to the FP32 of its own session.
One question per plot:
  1_accuracy  -> does SVD 2x keep the accuracy?
  2_size      -> how much smaller is the file?
  3_speed     -> how much faster is one prediction?
  4_energy    -> how much less energy?
  overview    -> the four together

Writes low_rank/spatial_svd/results/simple/<name>_validation.{png,pdf}.

Usage: python low_rank/spatial_svd/plot_simple.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = RESULTS / "simple"
SESSIONS = {"svd200_seed42": RESULTS / "evaluation", "svd200_seed1": RESULTS / "evaluation_seeds",
            "svd200_seed2": RESULTS / "evaluation_seeds"}
FP32_COLOR, SVD_COLOR = "#257de0", "#e31a1c"  # FP32 blue of the QAT plots; SVD 2x red of the SVD evaluation plots
INK, MUTED, GRID = "#1f1e1c", "#5f6368", "#e6e6e6"
FP32_LABEL, SVD_LABEL = "FP32 (original)", "Spatial SVD 2× (mean of 3 seeds)"
SVD_TICK = "SVD 2×"


def load(folder, kind):
    return pd.read_csv(folder / "comparison" / kind / "table_validation.csv").set_index("model")


TABLES = {folder: {kind: load(folder, kind) for kind in ("performance", "efficiency", "environment")}
          for folder in set(SESSIONS.values())}


def fp32(kind, col):
    """FP32: mean over the evaluation sessions (one FP32 measurement each)."""
    return float(np.mean([t[kind].loc["fp32", col] for t in TABLES.values()]))


def svd(kind, col):
    """SVD 2x: mean over the 3 seeds."""
    return float(np.mean([TABLES[folder][kind].loc[run, col] for run, folder in SESSIONS.items()]))


def ratio(kind, col):
    """Mean over the 3 seeds of FP32 / SVD, each against the FP32 of its own session."""
    return float(np.mean([TABLES[f][kind].loc["fp32", col] / TABLES[f][kind].loc[run, col]
                          for run, f in SESSIONS.items()]))


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=12)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#b0b0b0")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, colors=MUTED)
    ax.tick_params(axis="x", length=0, colors=INK, labelsize=10.5)


def pair_bars(ax, groups, fp32_values, svd_values, fmt, ymax):
    x = np.arange(len(groups))
    w = 0.36
    b1 = ax.bar(x - w / 2 - 0.01, fp32_values, w, color=FP32_COLOR, label=FP32_LABEL)
    b2 = ax.bar(x + w / 2 + 0.01, svd_values, w, color=SVD_COLOR, label=SVD_LABEL)
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + ymax * 0.015, fmt(bar.get_height()),
                    ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, ymax)
    return x, w


def draw_accuracy(ax):
    metrics = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced\naccuracy"), ("f1_macro", "Macro F1"),
               ("auc_macro", "AUC"), ("melanoma_recall", "Melanoma\nrecall")]
    f = [fp32("performance", k) * 100 for k, _ in metrics]
    s = [svd("performance", k) * 100 for k, _ in metrics]
    pair_bars(ax, [label for _, label in metrics], f, s, lambda v: f"{v:.1f}", 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("%  (higher is better)", color=MUTED)
    style(ax, "Accuracy: SVD 2× is as good as FP32\n(half the computations)")


def single_bars(ax, f, s, fmt):
    ax.bar([0], [f], 0.5, color=FP32_COLOR, label=FP32_LABEL)
    ax.bar([1], [s], 0.5, color=SVD_COLOR, label=SVD_LABEL)
    for xi, v in ((0, f), (1, s)):
        ax.text(xi, v + f * 0.02, fmt(v), ha="center", va="bottom", fontsize=10.5, color=INK)
    ax.set_xticks([0, 1], ["FP32", SVD_TICK])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, f * 1.18)


def draw_size(ax):
    f, s = fp32("efficiency", "size_mb"), svd("efficiency", "size_mb")
    single_bars(ax, f, s, lambda v: f"{v:.1f} MB")
    ax.set_ylabel("MB  (lower is better)", color=MUTED)
    style(ax, f"File size: {f / s:.1f}× smaller")


def draw_speed(ax):
    groups = ["1 CPU thread", "4 CPU threads"]
    cols = ["latency_median_ms_1t", "latency_median_ms_4t"]
    f = [fp32("efficiency", c) for c in cols]
    s = [svd("efficiency", c) for c in cols]
    speedups = [ratio("efficiency", c) for c in cols]
    ymax = f[0] * 1.2
    x, w = pair_bars(ax, groups, f, s, lambda v: f"{v:.1f} ms", ymax)
    for xi, si, sp in zip(x, s, speedups):
        ax.text(xi + w / 2 + 0.01, si + ymax * 0.09, f"{sp:.2f}×\nfaster", ha="center", va="bottom",
                fontsize=10.5, fontweight="bold", color=INK)
    ax.set_ylabel("ms per image  (lower is better)", color=MUTED)
    style(ax, f"Time per image: {speedups[0]:.2f}× faster")


def draw_energy(ax):
    f, s = fp32("environment", "energy_wh_per_1000"), svd("environment", "energy_wh_per_1000")
    saving = (1 - 1 / ratio("environment", "energy_wh_per_1000")) * 100
    single_bars(ax, f, s, lambda v: f"{v:.2f} Wh")
    ax.set_ylabel("Wh per 1,000 images  (lower is better)", color=MUTED)
    style(ax, f"Energy: {saving:.0f}% less (estimate)")


NOTE = ("Validation set (1,532 images), CPU (Intel Xeon Gold 6348), one image at a time. SVD 2× = 3×3 convs of the "
        "8 residual blocks split into 3×1 + 1×3 (2× fewer MACs in them), fine-tuned 10 epochs; mean of 3 seeds. "
        "Energy is a CodeCarbon estimate.")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}_validation.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    singles = [("1_accuracy", draw_accuracy, (8.5, 4.6)), ("2_size", draw_size, (4.6, 4.4)),
               ("3_speed", draw_speed, (6.2, 4.6)), ("4_energy", draw_energy, (4.6, 4.4))]
    notes = {"1_accuracy": "Validation set (1,532 images). SVD 2× = mean of 3 fine-tuning seeds.",
             "2_size": "Size of the saved model file.\nSVD 2×: the same for all 3 seeds.",
             "3_speed": "CPU (Intel Xeon Gold 6348), one image at a time.\nSVD 2× = mean of 3 seeds.",
             "4_energy": "CodeCarbon estimate, 1 CPU thread.\nSVD 2× = mean of 3 seeds."}
    for name, draw, size in singles:
        fig, ax = plt.subplots(figsize=size)
        draw(ax)
        grouped = name in ("1_accuracy", "3_speed")  # only grouped bars need a legend
        if grouped:
            ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2, frameon=False, fontsize=9.5)
        fig.text(0.01, -0.12 if grouped else -0.02, notes[name], fontsize=8.5, color=MUTED, va="top")
        save(fig, name)

    fig, axes = plt.subplots(1, 4, figsize=(19, 5), gridspec_kw={"width_ratios": [2.4, 1, 1.5, 1], "wspace": 0.38})
    for ax, (_, draw, _) in zip(axes, singles):
        draw(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.12, 1.06), ncol=2, frameon=False, fontsize=11)
    fig.text(0.12, -0.02, NOTE, fontsize=9, color=MUTED, va="top")
    save(fig, "overview")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
