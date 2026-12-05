"""SVD 2x + INT8 static PTQ vs SVD 2x + INT8 QAT: one figure, each variant = mean of its 3 seeds (42, 1, 2).

Left:   each performance metric, PTQ mean vs QAT mean (validation, %).
Middle: difference QAT - PTQ in percentage points: mean over seeds of the per-seed difference (same seed, same
        validation images); the whisker spans the smallest and largest per-seed difference.
Right:  efficiency (size, latency at 1 and 4 threads, peak RAM, energy): means, PTQ vs QAT.

Reads results/evaluation_int8/comparison/*/table_validation.csv (one evaluation session for all models).
Writes low_rank/spatial_svd/comparaison/svd_ptq_vs_qat_validation.{png,pdf}.

Usage: python low_rank/spatial_svd/comparaison/plot_ptq_vs_qat.py [--split validation|test]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent
SPLIT = "test" if "--split" in sys.argv and sys.argv[sys.argv.index("--split") + 1] == "test" else "validation"
N_IMAGES = "1,502" if SPLIT == "test" else "1,532"
RESULTS = OUT.parent / "results" / ("evaluation_int8_test" if SPLIT == "test" else "evaluation_int8") / "comparison"
SEEDS = (42, 1, 2)
# same colour and hatch as INT8 static PTQ / INT8 QAT in evaluation/plot_results.py
PTQ = dict(label="SVD 2× + INT8 static PTQ", color="#e87ba4", hatch="xx")
QAT = dict(label="SVD 2× + INT8 QAT", color="#8b5cc7", hatch="...")
INK, MUTED, GRID = "#1f1e1c", "#5f6368", "#e6e6e6"
METRICS = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"), ("f1_macro", "Macro F1"),
           ("precision_macro", "Macro precision"), ("specificity_macro", "Macro specificity"),
           ("auc_macro", "Macro AUC")]
EFFICIENCY = [("size_mb", "Size (MB)", "{:.2f}"), ("latency_median_ms_1t", "Latency, 1 thread (ms)", "{:.2f}"),
              ("latency_median_ms_4t", "Latency, 4 threads (ms)", "{:.2f}"),
              ("peak_memory_mb_1t", "Peak RAM, 1 thread (MB)", "{:.1f}"),
              ("energy_wh_per_1000", "Energy / 1000 images (Wh)", "{:.3f}")]


def load(kind):
    table = pd.read_csv(RESULTS / kind / f"table_{SPLIT}.csv")
    if "threads" in table:
        table = table[table["threads"] == 1]
    return table.set_index("model")


def runs(kind):
    return [f"svd200_seed{s}_{kind}" for s in SEEDS]


def main():
    perf = load("performance")
    eff = load("efficiency").join(load("environment")[["energy_wh_per_1000"]])
    keys = [k for k, _ in METRICS]
    ptq = perf.loc[runs("ptq"), keys] * 100
    qat = perf.loc[runs("qat"), keys] * 100
    diff = qat.to_numpy() - ptq.to_numpy()  # per seed, paired (same seed)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42, "hatch.linewidth": 0.8,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(16, 5.6))
    ax1 = fig.add_axes([0.05, 0.17, 0.38, 0.68])
    ax2 = fig.add_axes([0.53, 0.17, 0.18, 0.68])
    ax3 = fig.add_axes([0.75, 0.17, 0.24, 0.68])

    # left: means
    x = np.arange(len(METRICS))
    w = 0.38
    for offset, style, values in ((-w / 2, PTQ, ptq.mean()), (w / 2, QAT, qat.mean())):
        bars = ax1.bar(x + offset, values, w, color=style["color"], hatch=style["hatch"], edgecolor=INK,
                       linewidth=0.6, label=f"{style['label']} (mean of 3 seeds)")
        for bar, v in zip(bars, values):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x, [label.replace(" ", "\n", 1) for _, label in METRICS], fontsize=9)
    ax1.set_ylim(50, 102)
    ax1.set_ylabel(f"{SPLIT.capitalize()} score (%)")
    ax1.grid(axis="y", color=GRID)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2, bbox_to_anchor=(0, 1.12))
    ax1.set_title("Performance (y axis starts at 50%)", loc="left", fontsize=11, fontweight="semibold", pad=28)

    # middle: QAT - PTQ
    y = np.arange(len(METRICS))[::-1]
    mean = diff.mean(axis=0)
    err = np.vstack([mean - diff.min(axis=0), diff.max(axis=0) - mean])
    ax2.barh(y, mean, 0.55, color=[QAT["color"] if m > 0 else PTQ["color"] for m in mean],
             hatch=None, edgecolor=INK, linewidth=0.6)
    ax2.errorbar(mean, y, xerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    ax2.axvline(0, color=INK, linewidth=0.9)
    for yi, m, hi, lo in zip(y, mean, diff.max(axis=0), diff.min(axis=0)):
        edge = hi if m > 0 else lo
        ax2.text(edge + (0.25 if m > 0 else -0.25), yi, f"{m:+.2f}", va="center",
                 ha="left" if m > 0 else "right", fontsize=8.5, fontweight="semibold")
    ax2.set_yticks(y, [label for _, label in METRICS], fontsize=9)
    limit = np.ceil(np.abs(diff).max()) + 1.5
    ax2.set_xlim(-limit, limit)
    ax2.set_xlabel("QAT − PTQ (percentage points)")
    ax2.grid(axis="x", color=GRID)
    ax2.set_axisbelow(True)
    ax2.text(0.02, -0.2, "◀ PTQ better", transform=ax2.transAxes, fontsize=8, color=MUTED)
    ax2.text(0.98, -0.2, "QAT better ▶", transform=ax2.transAxes, fontsize=8, color=MUTED, ha="right")
    ax2.set_title("Difference, mean of 3 seeds\n(whisker = min–max over seeds)", loc="left", fontsize=11,
                  fontweight="semibold")

    # right: efficiency table
    ax3.set_axis_off()
    keys_e = [k for k, _, _ in EFFICIENCY]
    e_ptq, e_qat = eff.loc[runs("ptq"), keys_e].mean(), eff.loc[runs("qat"), keys_e].mean()
    rows = [[label, fmt.format(e_ptq[k]), fmt.format(e_qat[k]), f"{(e_qat[k] / e_ptq[k] - 1) * 100:+.1f}%"]
            for k, label, fmt in EFFICIENCY]
    table = ax3.table(cellText=rows, colLabels=["", "PTQ", "QAT", "QAT vs PTQ"], loc="upper center",
                      cellLoc="center", colWidths=[0.44, 0.15, 0.15, 0.26])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.9)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(fontweight="semibold")
        if c == 0:
            cell.set_text_props(ha="left")
            cell.PAD = 0.03
    ax3.text(0, 0.36, "Same architecture, same INT8 kernels: speed, size and\nenergy are identical "
             "(differences = timing noise).\nOnly the weights and quantization ranges differ.",
             transform=ax3.transAxes, fontsize=8.5, color=MUTED, va="top")
    ax3.set_title("Efficiency, mean of 3 seeds", loc="left", fontsize=11, fontweight="semibold")

    fig.suptitle(f"Spatial SVD 2× + INT8: static PTQ vs QAT ({SPLIT} set, {N_IMAGES} images)", x=0.05, ha="left",
                 fontsize=13, fontweight="semibold", y=1.0)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"svd_ptq_vs_qat_{SPLIT}.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", OUT / f"svd_ptq_vs_qat_{SPLIT}.png")
    print(pd.DataFrame({"ptq_mean": ptq.mean(), "qat_mean": qat.mean(), "diff_mean": mean,
                        "diff_min": diff.min(axis=0), "diff_max": diff.max(axis=0)}).round(2))


if __name__ == "__main__":
    main()
