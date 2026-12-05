"""FP32 baseline vs SVD 2x + INT8 static PTQ vs SVD 2x + INT8 QAT: one figure, one table.

Each SVD + INT8 variant = mean of its 3 fine-tuning seeds (42, 1, 2); FP32 = the single baseline model. All numbers
come from ONE evaluation session (low_rank/spatial_svd/results/evaluation_int8, validation split, evaluate.py).

Left:   each performance metric, FP32 vs PTQ mean vs QAT mean (%).
Middle: change vs FP32 in percentage points: mean over seeds; whisker = smallest and largest per-seed change;
        "k/3" = number of seeds whose change is significant (paired bootstrap vs FP32, p < 0.05).
Right:  efficiency: size, latency (1 and 4 threads), peak RAM, energy; speed-up / reduction vs FP32.

Also draws the standard evaluation plots (evaluation/plot_results.py) for the same three entries, all kinds of
metrics: performance/ (all metrics with 95% CI), efficiency/ (size, FLOPs, latency, throughput, peak RAM),
environment/ (energy, CO2e).

Writes low_rank/spatial_svd/comparaison/{fp32_vs_svd_ptq_vs_qat_validation.{png,pdf}, comparison_validation.csv,
comparison_validation.md, performance/, efficiency/, environment/}.

Usage: python low_rank/spatial_svd/comparaison/plot_comparison.py [--split validation|test]
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SPLIT = "test" if "--split" in sys.argv and sys.argv[sys.argv.index("--split") + 1] == "test" else "validation"
N_IMAGES = "1,502" if SPLIT == "test" else "1,532"
RESULTS = OUT.parent / "results" / ("evaluation_int8_test" if SPLIT == "test" else "evaluation_int8") / "comparison"
SEEDS = (42, 1, 2)
# same colours and hatches as FP32 / INT8 static PTQ / INT8 QAT in evaluation/plot_results.py
STYLES = {
    "fp32": dict(label="FP32 baseline", color="#2a78d6", hatch=""),
    "ptq": dict(label="SVD 2× + INT8 static PTQ (mean of 3 seeds)", color="#e87ba4", hatch="xx"),
    "qat": dict(label="SVD 2× + INT8 QAT (mean of 3 seeds)", color="#8b5cc7", hatch="..."),
}
INK, MUTED, GRID = "#1f1e1c", "#5f6368", "#e6e6e6"
METRICS = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"), ("f1_macro", "Macro F1"),
           ("precision_macro", "Macro precision"), ("specificity_macro", "Macro specificity"),
           ("auc_macro", "Macro AUC")]
EFFICIENCY = [("size_mb", "Size (MB)", "{:.1f}"), ("latency_median_ms_1t", "Latency, 1 thread (ms)", "{:.2f}"),
              ("latency_median_ms_4t", "Latency, 4 threads (ms)", "{:.2f}"),
              ("peak_memory_mb_1t", "Peak RAM, 1 thread (MB)", "{:.1f}"),
              ("energy_wh_per_1000", "Energy / 1000 img (Wh)", "{:.3f}")]
# in the tables only (the figure keeps the main ones)
EXTRA = [("gflops", "FLOPs per image (G)", "{:.2f}"), ("params", "Parameters", "{:,.0f}"),
         ("throughput_img_s_1t", "Throughput, 1 thread (img/s)", "{:.1f}"),
         ("throughput_img_s_4t", "Throughput, 4 threads (img/s)", "{:.1f}"),
         ("peak_memory_mb_4t", "Peak RAM, 4 threads (MB)", "{:.1f}"),
         ("co2e_g_per_1000", "CO2e / 1000 img (g)", "{:.3f}")]


def load(kind):
    table = pd.read_csv(RESULTS / kind / f"table_{SPLIT}.csv")
    if "threads" in table:
        table = table[table["threads"] == 1]
    return table.set_index("model")


def runs(kind):
    return [f"svd200_seed{s}_{kind}" for s in SEEDS]


def vs_fp32(value, fp32, key):
    """speed-up (x) for latency, otherwise % change."""
    if key.startswith("latency"):
        return f"{fp32 / value:.1f}× faster"
    if key == "gflops" or key == "params":
        return f"{(value / fp32 - 1) * 100:+.0f}%"
    return f"{(value / fp32 - 1) * 100:+.0f}%"


def main():
    perf = load("performance")
    eff = load("efficiency").join(load("environment")[["energy_wh_per_1000", "co2e_g_per_1000"]])
    keys = [k for k, _ in METRICS]
    ekeys = [k for k, _, _ in EFFICIENCY + EXTRA]
    fp32 = perf.loc["fp32", keys] * 100
    score = {"fp32": fp32, "ptq": (perf.loc[runs("ptq"), keys] * 100).mean(),
             "qat": (perf.loc[runs("qat"), keys] * 100).mean()}
    change = {k: perf.loc[runs(k), keys].to_numpy() * 100 - fp32.to_numpy() for k in ("ptq", "qat")}
    significant = {k: (perf.loc[runs(k), [f"{m}_paired_bootstrap_p" for m in keys]].to_numpy() < 0.05).sum(axis=0)
                   for k in ("ptq", "qat")}
    e = {"fp32": eff.loc["fp32", ekeys], "ptq": eff.loc[runs("ptq"), ekeys].mean(),
         "qat": eff.loc[runs("qat"), ekeys].mean()}

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42, "hatch.linewidth": 0.8,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(18, 6))
    ax1 = fig.add_axes([0.04, 0.17, 0.36, 0.66])
    ax2 = fig.add_axes([0.49, 0.17, 0.2, 0.66])
    ax3 = fig.add_axes([0.72, 0.17, 0.27, 0.66])

    # left: scores
    x = np.arange(len(METRICS))
    w = 0.27
    for i, name in enumerate(("fp32", "ptq", "qat")):
        s = STYLES[name]
        bars = ax1.bar(x + (i - 1) * w, score[name], w, color=s["color"], hatch=s["hatch"], edgecolor=INK,
                       linewidth=0.6, label=s["label"])
        for bar, v in zip(bars, score[name]):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x, [label.replace(" ", "\n", 1) for _, label in METRICS], fontsize=9)
    ax1.set_ylim(50, 102)
    ax1.set_ylabel(f"{SPLIT.capitalize()} score (%)")
    ax1.grid(axis="y", color=GRID)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower left", fontsize=8.5, frameon=False, ncol=1, bbox_to_anchor=(0, 1.0))
    ax1.set_title("Performance (y axis starts at 50%)", loc="left", fontsize=11, fontweight="semibold", pad=58)

    # middle: change vs FP32
    y = np.arange(len(METRICS))[::-1].astype(float)
    h = 0.34
    for offset, name in ((h / 2, "ptq"), (-h / 2, "qat")):
        d, s = change[name], STYLES[name]
        mean = d.mean(axis=0)
        ax2.barh(y + offset, mean, h, color=s["color"], hatch=s["hatch"], edgecolor=INK, linewidth=0.6)
        ax2.errorbar(mean, y + offset, xerr=np.vstack([mean - d.min(axis=0), d.max(axis=0) - mean]), fmt="none",
                     ecolor=INK, elinewidth=0.9, capsize=2.5)
        for yi, m, lo, hi, k in zip(y + offset, mean, d.min(axis=0), d.max(axis=0), significant[name]):
            right = m >= 0
            ax2.text((hi if right else lo) + (0.2 if right else -0.2), yi, f"{m:+.1f}  ({k}/3)", va="center",
                     ha="left" if right else "right", fontsize=7.5, fontweight="semibold" if k else "normal")
    ax2.axvline(0, color=STYLES["fp32"]["color"], linewidth=1.4, linestyle="--")
    ax2.set_yticks(y, [label for _, label in METRICS], fontsize=9)
    limit = np.ceil(max(np.abs(d).max() for d in change.values())) + 3
    ax2.set_xlim(-limit, limit)
    ax2.set_xlabel("Change vs FP32 (percentage points)")
    ax2.grid(axis="x", color=GRID)
    ax2.set_axisbelow(True)
    ax2.set_title("Change vs FP32 (dashed line = FP32)\nwhisker = min–max over seeds;\n(k/3) = seeds significant, "
                  "p < 0.05", loc="left", fontsize=10, fontweight="semibold")

    # right: efficiency table
    ax3.set_axis_off()
    rows = []
    for k, label, fmt in EFFICIENCY:
        rows.append([label, fmt.format(e["fp32"][k]),
                     f"{fmt.format(e['ptq'][k])}\n{vs_fp32(e['ptq'][k], e['fp32'][k], k)}",
                     f"{fmt.format(e['qat'][k])}\n{vs_fp32(e['qat'][k], e['fp32'][k], k)}"])
    table = ax3.table(cellText=rows, colLabels=["", "FP32", "SVD 2× + PTQ", "SVD 2× + QAT"], loc="upper center",
                      cellLoc="center", colWidths=[0.37, 0.15, 0.24, 0.24])
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 2.9)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(fontweight="semibold")
        if c == 0:
            cell.set_text_props(ha="left")
            cell.PAD = 0.03
    ax3.text(0, 0.02, "PTQ and QAT models have the same architecture and INT8 kernels:\nsame size, speed and energy. "
             "Energy = CodeCarbon estimate.", transform=ax3.transAxes, fontsize=8.5, color=MUTED, va="top")
    ax3.set_title("Efficiency (CPU, batch 1)", loc="left", fontsize=11, fontweight="semibold")

    fig.suptitle(f"FP32 baseline vs spatial SVD 2× + INT8 (static PTQ, QAT) — {SPLIT} set, {N_IMAGES} images, "
                 "one evaluation session", x=0.04, ha="left", fontsize=13, fontweight="semibold", y=1.02)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fp32_vs_svd_ptq_vs_qat_{SPLIT}.{ext}", dpi=200, bbox_inches="tight")

    # table: means (seed min-max for the SVD variants)
    rows = []
    for name, label in (("fp32", "FP32 baseline"), ("ptq", "SVD 2× + INT8 static PTQ"), ("qat", "SVD 2× + INT8 QAT")):
        row = {"model": label, "seeds": "1 model" if name == "fp32" else "mean of 42, 1, 2"}
        for k, title in METRICS:
            row[title] = round(score[name][k], 2)
            if name != "fp32":
                row[f"{title} vs FP32 (pp)"] = round(change[name][:, keys.index(k)].mean(), 2)
                row[f"{title} significant seeds"] = f"{significant[name][keys.index(k)]}/3"
        for k, title, _ in EFFICIENCY + EXTRA:
            row[title] = round(e[name][k], 3)
        row["Speed-up 1 thread"] = round(e["fp32"]["latency_median_ms_1t"] / e[name]["latency_median_ms_1t"], 2)
        row["Speed-up 4 threads"] = round(e["fp32"]["latency_median_ms_4t"] / e[name]["latency_median_ms_4t"], 2)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"comparison_{SPLIT}.csv", index=False)

    md = ["# FP32 baseline vs spatial SVD 2× + INT8 (static PTQ, QAT)", "",
          f"{SPLIT.capitalize()} split ({N_IMAGES} images), one evaluation session "
          f"(`low_rank/spatial_svd/results/{RESULTS.parent.name}`). "
          "SVD + INT8 = mean of seeds 42, 1, 2; in brackets: change vs FP32 in points, and number of seeds whose "
          "change is significant (paired bootstrap, p < 0.05).", "",
          "| Metric | FP32 | SVD 2× + PTQ | SVD 2× + QAT |", "|---|---|---|---|"]
    for k, title in METRICS:
        i = keys.index(k)
        cells = [f"{score[n][k]:.2f} ({change[n][:, i].mean():+.2f}, {significant[n][i]}/3)" for n in ("ptq", "qat")]
        md.append(f"| {title} | {score['fp32'][k]:.2f} | {cells[0]} | {cells[1]} |")
    for k, title, fmt in EFFICIENCY + EXTRA:
        cells = [f"{fmt.format(e[n][k])} ({vs_fp32(e[n][k], e['fp32'][k], k)})" for n in ("ptq", "qat")]
        md.append(f"| {title} | {fmt.format(e['fp32'][k])} | {cells[0]} | {cells[1]} |")
    md += ["", f"Figure: `fp32_vs_svd_ptq_vs_qat_{SPLIT}.png`. Regenerate with "
           "`python low_rank/spatial_svd/comparaison/plot_comparison.py`."]
    (OUT / f"comparison_{SPLIT}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    standard_plots()


def standard_plots():
    """evaluation/plot_results.py comparison plots for FP32 + the two SVD + INT8 variants (mean of 3 seeds each),
    written under this folder; the per-model plots in evaluation_int8 are left as they are."""
    spec = importlib.util.spec_from_file_location("plot_results", ROOT / "evaluation" / "plot_results.py")
    pr = importlib.util.module_from_spec(spec)
    sys.argv = sys.argv[:1]
    spec.loader.exec_module(pr)
    for kind in ("ptq", "qat"):  # colours of this figure (= INT8 PTQ / QAT in every plot); labelled per seed here,
        s = STYLES[kind]         # plot_results relabels the group "mean of 3 seeds"
        for seed in SEEDS:
            pr.STYLE[f"svd200_seed{seed}_{kind}"] = dict(
                label=f"Spatial SVD 2x + INT8 {'static PTQ' if kind == 'ptq' else 'QAT'} (seed {seed})",
                short=f"SVD 2x + INT8\n{kind.upper()} s{seed}", color=s["color"], hatch=s["hatch"])
    pr.main(SPLIT, RESULTS.parent, ["fp32", *runs("ptq"), *runs("qat")],
            groups={f"svd200_{k}_mean3": runs(k) for k in ("ptq", "qat")}, out=OUT, per_model=False)


if __name__ == "__main__":
    main()
