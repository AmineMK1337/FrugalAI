"""Figures of the report (report/report.tex), from the result files already in the repo (no model is run).

  figures/tradeoff_test.pdf     test macro F1 vs CPU speed-up (1 thread) for the chosen setting of every method
  figures/val_vs_test.pdf       macro F1 on validation and on test, chosen setting of every method
  figures/summary.csv           the numbers drawn (and quoted in the report)

Rows are built with evaluation/tables/make_comparison_table.py (same sessions, same seed means as the tables).
Usage: python report/make_figures.py
"""
import csv
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "figures"

sys.argv = sys.argv[:1]
spec = importlib.util.spec_from_file_location("tc", ROOT / "evaluation/tables/make_comparison_table.py")
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)

# Okabe-Ito (colour-blind safe), one colour per family, fixed order
FAMILY = {"Quantization": "#0072B2", "Pruning": "#E69F00", "Low rank": "#009E73", "Combined": "#CC79A7"}
INK, MUTED = "#222222", "#6b6b6b"


def chosen(split):
    """(label, family, Model) for the chosen setting of every method; data of `split`."""
    tc.DATA = tc.load_split(split)
    test = split == "test"
    return [
        ("FP32 baseline", None, tc.Model("Q", "fp32")),
        ("Weight-only INT8", "Quantization", tc.Model("Q", "weight_only_per_channel")),
        ("Static PTQ INT8", "Quantization", tc.Model("Q", "ptq_static", ptq=not test)),
        ("QAT INT8", "Quantization", tc.Model("QS", names=tc.QAT_RUNS)),
        ("Unstructured 70%", "Pruning", tc.Model("U", "sparse70", multi=True)),
        ("Filter 10%", "Pruning", tc.Model("F", "pruned10", multi=True)),
        ("Whole-block, 2 blocks", "Pruning", tc.Model(pairs=tc.block_runs(2))),
        ("Spatial SVD 2×", "Low rank", tc.svd_model(200)),
        ("Spatial SVD 3×", "Low rank", tc.svd_model(300)),
        ("Tucker-2 2×", "Low rank", tc.tucker_model(200)),
        ("Tucker-2 3×", "Low rank", tc.tucker_model(300)),
        ("SVD 2× + PTQ (final)", "Combined", tc.Model("I", names=[f"svd200_seed{s}_ptq" for s in tc.SEEDS])),
        ("SVD 2× + QAT", "Combined", tc.Model("I", names=[f"svd200_seed{s}_qat" for s in tc.SEEDS])),
        ("Tucker-2 2× + PTQ", "Combined", tc.Model("T", names=[f"tucker200_seed{s}_ptq" for s in tc.SEEDS])),
    ]


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#b0b0b0",
                         "axes.grid": True, "grid.color": "#e8e8e8", "axes.axisbelow": True,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "pdf.fonttype": 42})


def main():
    OUT.mkdir(exist_ok=True)
    style()
    val, test = chosen("validation"), chosen("test")
    rows = []
    for (label, fam, mv), (_, _, mt) in zip(val, test):
        rows.append({"method": label, "family": fam or "FP32", "seeds": len(mv.runs),
                     "f1_validation": 100 * float(mv.row["f1_macro"]), "f1_test": 100 * float(mt.row["f1_macro"]),
                     "bal_acc_test": 100 * float(mt.row["balanced_accuracy"]),
                     "speedup_1t": float(mv.row["speedup_vs_fp32_1t"]), "size_mb": float(mv.row["size_mb"]),
                     "energy_change_pct": float(mv.row["energy_wh_per_1000_change_vs_fp32_pct"])})
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # 1. trade-off on test. Labels placed by hand (data coordinates) with leader lines; the y axis stops at 60, so
    # the one model far below it (Tucker-2 2x + PTQ) is drawn on the bottom edge with its value in the label.
    fp32 = rows[0]
    by = {r["method"]: r for r in rows}
    ymin, ymax = 60, 74.4
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.axhline(fp32["f1_test"], color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(3.0, fp32["f1_test"] + 0.12, f"FP32 on test: {fp32['f1_test']:.1f}", ha="center", va="bottom",
            color=MUTED, fontsize=7.5)
    labels = {  # method: (text x, text y, ha)
        "Filter 10%": (0.9, 66.9, "left"), "Whole-block, 2 blocks": (1.33, 67.4, "left"),
        "Spatial SVD 2×": (1.47, 73.3, "left"), "Tucker-2 2×": (1.6, 68.9, "left"),
        "Tucker-2 3×": (1.98, 70.9, "left"), "Spatial SVD 3×": (1.78, 62.66, "left"),
        "Static PTQ INT8": (4.6, 73.6, "left"), "QAT INT8": (4.6, 70.9, "left"),
        "SVD 2× + QAT": (14.5, 73.6, "right"), "SVD 2× + PTQ (final)": (14.5, 69.6, "right"),
    }
    for r in rows:
        name, x, y = r["method"], r["speedup_1t"], r["f1_test"]
        color = FAMILY.get(r["family"], INK)
        final = "final" in name
        off = y < ymin
        ax.scatter(x, ymin + 0.25 if off else y, s=170 if final else 36, color=color, edgecolor="white",
                   linewidth=1.2, zorder=3, marker="*" if final else "v" if off else "o", clip_on=False)
        if name in labels:
            tx, ty, ha = labels[name]
            ax.annotate(name, (x, y), xytext=(tx, ty), textcoords="data", fontsize=7.5, color=INK, ha=ha,
                        va="center", fontweight="bold" if final else "normal",
                        arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.6, shrinkA=1, shrinkB=3))
        elif off:
            ax.annotate(f"{name}: {y:.1f} (below the axis)", (x, ymin + 0.25), xytext=(8.6, ymin + 1.1),
                        textcoords="data", fontsize=7.5, color=INK, ha="right", va="center",
                        arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.6, shrinkA=1, shrinkB=3))
    ax.annotate("FP32 · weight-only INT8 · unstructured 70%", (1.0, 72.6), xytext=(0.9, 74.1), textcoords="data",
                fontsize=7.5, color=INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.6, shrinkA=1, shrinkB=3))
    ax.set_xscale("log")
    ax.set_xticks([1, 1.5, 2, 3, 5, 7.5, 10])
    ax.set_xticklabels(["1×", "1.5×", "2×", "3×", "5×", "7.5×", "10×"])
    ax.minorticks_off()
    ax.set_xlim(0.85, 15)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("CPU speed-up vs FP32, 1 thread (log scale)")
    ax.set_ylabel("Macro F1 on the test split (%)")
    for fam, color in FAMILY.items():
        ax.scatter([], [], color=color, s=36, label=fam)
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "tradeoff_test.pdf")
    fig.savefig(OUT / "tradeoff_test.png", dpi=200)
    plt.close(fig)

    # 2. validation vs test (dumbbell)
    order = rows[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for i, r in enumerate(order):
        ax.plot([r["f1_validation"], r["f1_test"]], [i, i], color="#c8c8c8", lw=2, zorder=1)
        ax.scatter(r["f1_validation"], i, color="white", edgecolor=INK, s=34, zorder=2, linewidth=1.2)
        ax.scatter(r["f1_test"], i, color=FAMILY.get(r["family"], INK), s=34, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{r['method']} (" + ("val: 3 calibrations, test: 1" if r["method"].startswith("Static")
                        else f"{r['seeds']} seed{'s' if r['seeds'] > 1 else ''}") + ")" for r in order],
                       fontsize=8)
    ax.axvline(fp32["f1_test"], color=MUTED, lw=1, ls="--", zorder=0)
    ax.set_xlabel("Macro F1 (%)")
    ax.scatter([], [], color="white", edgecolor=INK, s=34, label="validation (used for every choice)")
    ax.scatter([], [], color=INK, s=34, label="test (held out, scored after freezing)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "val_vs_test.pdf")
    fig.savefig(OUT / "val_vs_test.png", dpi=200)
    plt.close(fig)
    for r in rows:
        print(f"{r['method']:<24} val {r['f1_validation']:6.2f}  test {r['f1_test']:6.2f}  "
              f"x{r['speedup_1t']:5.2f}  {r['size_mb']:5.1f} MB  {r['energy_change_pct']:+5.0f}%")


if __name__ == "__main__":
    main()
