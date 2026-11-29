"""Figures for the residual-branch ranking report (results/report/ranking_report.md).

  fig1_blocks          what was ranked: parameters and MACs removed with each of the 8 branches
  fig2_single_removal  each branch removed alone: loss increase and macro F1 on the ranking subset
  fig3_greedy_steps    every greedy step: score of every candidate, the chosen one highlighted
  fig4_order_seeds     removal order on the two ranking subsets (seed 42, seed 1)
  fig5_after_finetune  validation macro F1 after fine-tuning vs number removed (branches vs whole blocks)

Reads results/selection/*.csv, results/evaluation/comparison and whole_block/results/evaluation*/comparison.
Writes results/report/<name>.{png,pdf}. Usage: python pruning/structured/residual_branch/plot_ranking.py
"""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SEL, OUT = RESULTS / "selection", RESULTS / "report"
WHOLE_BLOCK = HERE.parent / "whole_block" / "results"

BLOCKS = ["layer1.0", "layer1.1", "layer2.0", "layer2.1", "layer3.0", "layer3.1", "layer4.0", "layer4.1"]
DOWNSAMPLE = {"layer2.0", "layer3.0", "layer4.0"}
ORDER = ["layer2.1", "layer1.0", "layer3.1", "layer4.1", "layer4.0", "layer2.0", "layer1.1", "layer3.0"]
# parameters and MACs of each residual branch (two 3x3 conv + 2 BN), checked analytically by prune_branches.py
PARAMS = {"layer1.0": 73984, "layer1.1": 73984, "layer2.0": 221696, "layer2.1": 295424, "layer3.0": 885760,
          "layer3.1": 1180672, "layer4.0": 3540992, "layer4.1": 4720640}
MACS = {b: (173408256 if b in DOWNSAMPLE else 231211008) for b in BLOCKS}
TOTAL_PARAMS = 11180103

IDENT, DOWN = "#257de0", "#f47230"  # pair validated for colour-blind separation (dataviz validator)
INK, MUTED, GRID, FAINT = "#1f1e1c", "#5f6368", "#e6e6e6", "#b9b9b9"
LN7 = math.log(7)


def color(block):
    return DOWN if block in DOWNSAMPLE else IDENT


def type_legend(ax, **kw):
    ax.legend(handles=[Patch(color=IDENT, label="identity shortcut (branch removed = whole block removed)"),
                       Patch(color=DOWN, label="downsampling block (1x1 projection kept)")],
              frameon=False, fontsize=9, **kw)


def style(ax, title=None, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#b0b0b0")
    ax.spines["bottom"].set_color("#b0b0b0")
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK, length=0)
    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)


def note(fig, text, y=-0.02):
    fig.text(0.01, y, text, fontsize=8.5, color=MUTED, va="top")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig1_blocks():
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"wspace": 0.22})
    x = np.arange(len(BLOCKS))
    for ax, values, scale, unit, title in [
            (axes[0], PARAMS, 1e6, "M", "Parameters in the branch\n"
             f"layer4.0 + layer4.1 = {(PARAMS['layer4.0'] + PARAMS['layer4.1']) / TOTAL_PARAMS * 100:.0f}% of all "
             "parameters"),
            (axes[1], MACS, 1e6, "M", "Compute (MACs) per image in the branch\n"
             "every identity block costs the same compute")]:
        v = [values[b] / scale for b in BLOCKS]
        ax.bar(x, v, 0.62, color=[color(b) for b in BLOCKS], edgecolor="white", linewidth=1.5)
        for xi, vi in zip(x, v):
            ax.text(xi, vi + max(v) * 0.015, f"{vi:.2f}" if vi < 1 else f"{vi:.1f}" if vi < 100 else f"{vi:.0f}",
                    ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(x, BLOCKS, fontsize=9)
        ax.set_ylim(0, max(v) * 1.15)
        ax.set_ylabel(f"{unit} per branch", color=MUTED)
        style(ax, title)
    type_legend(axes[0], loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2)
    fig.suptitle("What was ranked: the residual branch of each of the 8 ResNet-18 blocks", x=0.01, ha="left",
                 fontsize=12.5, fontweight="bold", color=INK, y=1.02)
    note(fig, "Branch = two 3x3 convolutions with their BatchNorms. Whole model: 11.18 M parameters, 1.82 GMACs. "
              "The stem (conv1), the classifier (fc) and single layers were never candidates.", y=-0.08)
    save(fig, "fig1_blocks")


def fig2_single_removal(rank):
    step1 = rank[rank["step"] == 1].set_index("candidate")
    full = rank[rank["step"] == 0].iloc[0]
    blocks = step1.sort_values("loss").index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"wspace": 0.35})
    y = np.arange(len(blocks))[::-1]
    for ax, col, scale, xlabel, title, fmt in [
            (axes[0], "loss_increase", 1, "Loss increase vs full model (lower = cheaper to remove)",
             "Loss increase when removed alone", "+{:.2f}"),
            (axes[1], "f1_macro", 100, "Macro F1 on the ranking subset (%)",
             f"Macro F1 when removed alone (full model: {full['f1_macro'] * 100:.1f})", "{:.1f}")]:
        v = step1.loc[blocks, col].to_numpy() * scale
        ax.barh(y, v, 0.6, color=[color(b) for b in blocks], edgecolor="white", linewidth=1.5)
        for yi, vi in zip(y, v):
            ax.text(vi + (max(v) * 0.015), yi, fmt.format(vi), va="center", fontsize=9, color=INK)
        ax.set_yticks(y, blocks, fontsize=9.5)
        ax.set_xlabel(xlabel, color=MUTED)
        ax.set_xlim(0, max(v) * 1.18)
        style(ax, title, grid="x")
    type_legend(axes[0], loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
    fig.suptitle("Each branch removed on its own (step 1 of the greedy search, subset seed 42)", x=0.01, ha="left",
                 fontsize=12.5, fontweight="bold", color=INK, y=1.02)
    note(fig, "2,000 training images, class-weighted cross-entropy, BatchNorm re-estimated after the removal. "
              "Training images, so the full model scores high (macro F1 88.1).\n"
              "Macro F1 11.2 = the model predicts a single class.", y=-0.13)
    save(fig, "fig2_single_removal")


def fig3_greedy_steps(rank):
    steps = rank[rank["step"] >= 1]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.2), sharex=True, gridspec_kw={"hspace": 0.18})
    for ax, col, scale, ylabel in [(axes[0], "loss", 1, "Loss after removal\n(lower = chosen)"),
                                   (axes[1], "f1_macro", 100, "Macro F1 on the\nranking subset (%)")]:
        for s in range(1, 9):
            st = steps[steps["step"] == s]
            for _, r in st.iterrows():
                chosen = bool(r["chosen"]) if not isinstance(r["chosen"], str) else r["chosen"] == "True"
                ax.scatter(s, r[col] * scale, s=110 if chosen else 34, color=color(r["candidate"]),
                           edgecolor=INK if chosen else "white", linewidth=1.4 if chosen else 0.8,
                           alpha=1 if chosen else 0.55, zorder=3 if chosen else 2)
        style(ax)
        ax.set_ylabel(ylabel, color=MUTED)
    chosen_rows = steps[steps["chosen"].astype(str) == "True"].set_index("step")
    for s, r in chosen_rows.iterrows():
        axes[0].annotate(r["candidate"], (s, r["loss"]), textcoords="offset points", xytext=(0, -17), ha="center",
                         fontsize=8.5, fontweight="bold", color=INK)
    axes[0].axhline(LN7, color=MUTED, linewidth=1, linestyle=":")
    axes[0].text(8.45, LN7 + 0.06, "ln 7 = 1.95\n(near-uniform output)", fontsize=8, color=MUTED, va="bottom")
    axes[1].axhline(11.2, color=MUTED, linewidth=1, linestyle=":")
    axes[1].text(8.45, 13, "11.2 = one class\npredicted", fontsize=8, color=MUTED, va="bottom")
    for ax in axes:
        ax.axvspan(3.5, 8.5, color="#f4f4f4", zorder=0)
    axes[0].text(6.6, axes[0].get_ylim()[1] * 0.97, "from step 4: every candidate collapses to one class,\n"
                 "losses differ by < 0.02, so the order is not meaningful", ha="center", va="top", fontsize=9,
                 color=INK)
    axes[1].set_xticks(range(1, 9), [f"step {s}\n({9 - s} candidate{'s' if s < 8 else ''})" for s in range(1, 9)], fontsize=9)
    axes[1].set_xlim(0.5, 9.4)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=10, markerfacecolor=IDENT, markeredgecolor=INK,
                      label="chosen (identity block)"),
               Line2D([], [], marker="o", linestyle="", markersize=10, markerfacecolor=DOWN, markeredgecolor=INK,
                      label="chosen (downsampling block)"),
               Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor="#9a9a9a",
                      markeredgecolor="white", alpha=0.6, label="other candidates at that step")]
    axes[0].legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Greedy ranking: at each step, every remaining branch is tried and the one with the lowest loss "
                 "is removed", x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK, y=0.985)
    note(fig, "Subset seed 42 (2,000 training images). Loss: class-weighted cross-entropy after BatchNorm "
              "re-estimation. Points are coloured by block type.", y=0.06)
    save(fig, "fig3_greedy_steps")


def fig4_order_seeds(comp):
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    for _, r in comp.iterrows():
        b, p42, p1 = r["block"], r["position_seed42"], r["position_seed1"]
        moved = p42 != p1
        ax.plot([0, 1], [p42, p1], color=color(b), linewidth=2.6 if moved else 1.6, alpha=1 if moved else 0.75,
                zorder=3 if moved else 2)
        ax.scatter([0, 1], [p42, p1], s=46, color=color(b), edgecolor="white", linewidth=1, zorder=4)
        ax.text(-0.04, p42, f"{int(p42)}. {b}", ha="right", va="center", fontsize=9.5, color=INK,
                fontweight="bold" if moved else "normal")
        ax.text(1.04, p1, f"{int(p1)}. {b}", ha="left", va="center", fontsize=9.5, color=INK,
                fontweight="bold" if moved else "normal")
    ax.set_ylim(8.6, 0.4)
    ax.set_xlim(-0.55, 1.55)
    ax.set_xticks([0, 1], ["subset seed 42\n(order used)", "subset seed 1\n(check)"], fontsize=9.5)
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.axhspan(4.5, 8.6, color="#f4f4f4", zorder=0)
    ax.text(0.5, 8.45, "positions 5-8: model already collapsed", ha="center", fontsize=8.5, color=MUTED)
    ax.set_title("Removal order on two different ranking subsets", loc="left", fontsize=12, fontweight="bold",
                 color=INK, pad=12)
    type_legend(ax, loc="upper left", bbox_to_anchor=(-0.05, -0.12), ncol=1)
    note(fig, "Only layer1.0 and layer1.1 (the two equal-cost stage-1 blocks) swap; for every k the same number of "
              "blocks per stage is removed.\nKendall tau = 0.36, entirely from that swap.", y=-0.1)
    save(fig, "fig4_order_seeds")


def fig5_after_finetune():
    def perf(path):
        return pd.read_csv(path / "comparison" / "performance" / "table_validation.csv").set_index("model")
    br = perf(RESULTS / "evaluation")
    wb42, wbs = perf(WHOLE_BLOCK / "evaluation"), perf(WHOLE_BLOCK / "evaluation_seeds")
    fp32, control = br.loc["fp32", "f1_macro"] * 100, br.loc["control_seed42", "f1_macro"] * 100
    ks = range(1, 9)
    seeds_dir = RESULTS / "evaluation_seeds"
    brs = perf(seeds_dir) if (seeds_dir / "comparison" / "performance" / "table_validation.csv").exists() else None
    branch_runs = {k: [br.loc[f"branches{k}_seed42", "f1_macro"] * 100]
                   + ([brs.loc[f"branches{k}_seed{s}", "f1_macro"] * 100 for s in (1, 2)] if brs is not None else [])
                   for k in ks}
    n_seeds = len(branch_runs[1])
    if brs is not None:
        control = np.mean([control] + [brs.loc[f"control_seed{s}", "f1_macro"] * 100 for s in (1, 2)])
    branches = [np.mean(branch_runs[k]) for k in ks]
    blocks = {k: [wb42.loc[f"blocks{k}_seed42", "f1_macro"] * 100, wbs.loc[f"blocks{k}_seed1", "f1_macro"] * 100,
                  wbs.loc[f"blocks{k}_seed2", "f1_macro"] * 100] for k in range(1, 6)}

    fig, ax = plt.subplots(figsize=(11, 5.2))
    style(ax)
    ax.axhline(fp32, color=INK, linewidth=1, linestyle="--")
    ax.text(9.05, fp32 + 0.4, f"FP32 {fp32:.1f}", va="bottom", ha="right", fontsize=8.5, color=INK)
    ax.axhspan(fp32 - 2, fp32 + 2, color="#eeeeee", zorder=0)
    ax.text(5.3, fp32 + 2.4, "grey band: FP32 ± 2 points (seed-to-seed spread)", fontsize=8, color=MUTED)
    # whole-block: 3 seeds, mean + range
    kb = list(blocks)
    means = [np.mean(blocks[k]) for k in kb]
    ax.vlines([k - 0.1 for k in kb], [min(blocks[k]) for k in kb], [max(blocks[k]) for k in kb], color=MUTED,
              linewidth=2, zorder=2)
    ax.plot([k - 0.1 for k in kb], means, color=MUTED, linewidth=1.6, marker="s", markersize=7, zorder=3,
            label="whole-block pruning (mean of 3 seeds, bar = range)")
    if n_seeds > 1:
        ax.vlines([k + 0.1 for k in ks], [min(branch_runs[k]) for k in ks], [max(branch_runs[k]) for k in ks],
                  color=INK, linewidth=2, zorder=3)
    ax.plot([k + 0.1 for k in ks], branches, color=INK, linewidth=1, zorder=2)
    ax.scatter([k + 0.1 for k in ks], branches, s=70, color=[color(b) for b in ORDER], edgecolor=INK, linewidth=1,
               zorder=4)
    ax.plot([], [], color=INK, marker="o", markersize=8, markerfacecolor="white", label="residual-branch pruning " + ("(mean of 3 seeds, bar = range)" if n_seeds > 1 else "(seed 42)"))
    for k, v, b in zip(ks, branches, ORDER):
        ax.annotate(f"{v:.1f}", (k + 0.1, v), textcoords="offset points", xytext=(10, 4), fontsize=8.5,
                    color=INK, va="bottom")
    ax.set_xticks(list(ks), [f"{k}\n+{b}" for k, b in zip(ks, ORDER)], fontsize=9)
    ax.set_xlim(0.5, 9.1)
    ax.set_ylim(25, 80)
    ax.set_xlabel("Number removed, and the branch added at that step (ranking order)", color=MUTED)
    ax.set_ylabel("Validation macro F1 after fine-tuning (%)", color=MUTED)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    ax.set_title("After fine-tuning: 1-4 removed = whole-block pruning; removing the downsampling branches fails",
                 loc="left", fontsize=12, fontweight="bold", color=INK, pad=12)
    note(fig, f"Validation split (1,532 images), CPU evaluation; 10 epochs of fine-tuning, best epoch kept. "
              f"FP32 control (same fine-tuning, no pruning"
              + (", mean of 3 seeds" if n_seeds > 1 else "") + f"): {control:.1f}.\nResidual-branch points are coloured by "
              "the type of the last block removed (blue identity, orange downsampling).", y=-0.0)
    save(fig, "fig5_after_finetune")


def is_chosen(value):
    return value is True or str(value) == "True"


def fig0_ranking_steps(rank, seed=42):
    """Same layout as whole_block's fig01_ranking_steps: grid branch x step of removal costs (read a column top to
    bottom, the cheapest is removed), and the subset macro F1 of the model after each removal."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    full = rank[rank["step"] == 0].iloc[0]
    table = rank[rank["step"] > 0]
    chosen = table[table["chosen"].map(is_chosen)].sort_values("step")
    order, steps = chosen["candidate"].tolist(), sorted(table["step"].unique())
    cost = table.pivot(index="candidate", columns="step", values="loss_increase").reindex(order)
    cmap = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf",
                                                       "#184f95", "#0d366b"])
    vmax = float(np.nanmax(cost.values))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(19, 7.2), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.22))
    ax.imshow(np.ma.masked_invalid(cost.values), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i, block in enumerate(order):
        for j, step in enumerate(steps):
            value = cost.loc[block, step]
            if np.isnan(value):  # already removed at an earlier step
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#f3f2ee", edgecolor="white", lw=2))
                ax.text(j, i, "removed", ha="center", va="center", fontsize=8, color=MUTED)
                continue
            dark = value / vmax > 0.45
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="white", lw=2))
            if block == order[j]:
                ax.add_patch(Rectangle((j - 0.44, i - 0.44), 0.88, 0.88, fill=False, edgecolor=INK, lw=3))
                ax.text(j, i - 0.14, f"+{value:.2f}", ha="center", va="center", fontsize=10.5, fontweight="bold",
                        color="white" if dark else INK)
                ax.text(j, i + 0.2, "✓ remove", ha="center", va="center", fontsize=8, fontweight="bold",
                        color="white" if dark else INK)
            else:
                ax.text(j, i, f"+{value:.2f}", ha="center", va="center", fontsize=9.5, color="white" if dark else INK)
    ax.set_xticks(range(len(steps)), [f"Step {s}" for s in steps])
    ax.set_yticks(range(len(order)), [f"{b}  (down)" if b in DOWNSAMPLE else b for b in order])
    for label, block in zip(ax.get_yticklabels(), order):
        label.set_color(DOWN if block in DOWNSAMPLE else IDENT)
        label.set_fontweight("bold")
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.annotate("", xy=(len(steps) - 0.5, -0.95), xytext=(2.5, -0.95), xycoords="data", annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.2))
    ax.text((2.5 + len(steps) - 0.5) / 2, -1.05, "steps 4-8: every candidate collapses the model; costs differ "
            "by < 0.02", ha="center", va="bottom", fontsize=8.5, color=MUTED)
    ax.set_title("How much the loss goes up if this branch is removed now\n(lighter = cheaper to remove; "
                 "black box = cheapest, removed)", loc="left", fontsize=10.5, pad=48)

    k = list(range(len(order) + 1))
    f1 = [full["f1_macro"]] + chosen["f1_macro"].tolist()
    ax2.plot(k, f1, color=INK, lw=1.2, zorder=2)
    ax2.scatter(k, f1, s=70, color=[MUTED] + [color(b) for b in order], edgecolor="white", linewidth=1.5, zorder=3)
    for x, y in zip(k, f1):
        if x <= 3:
            ax2.text(x + 0.12, y + 0.03, f"{y:.2f}", ha="left", fontsize=9, color=INK)
        elif x == 4:
            ax2.text(x, y + 0.04, f"{y:.2f} from here on", ha="left", fontsize=9, color=INK)
    floor = chosen["f1_macro"].iloc[-1]
    ax2.axhline(floor, color=MUTED, ls=":", lw=1.2)
    ax2.text(len(order), floor - 0.04, "predicts one class for every image", ha="right", va="top", fontsize=8.5,
             color=MUTED)
    ax2.set_xticks(k, ["none\n(full)"] + ["+" + b.replace("layer", "layer\n") for b in order], fontsize=8.5)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("Branches removed so far (k)", color=MUTED)
    ax2.set_ylabel("Macro F1 on the 2,000 ranking images", color=MUTED)
    style(ax2, "What the model keeps after each removal\n(before fine-tuning, BatchNorm re-estimated)")
    fig.legend(handles=[Patch(color=IDENT, label="identity shortcut (branch removed = whole block removed)"),
                        Patch(color=DOWN, label="downsampling block (1x1 projection kept), marked (down)")],
               loc="lower left", bbox_to_anchor=(0.05, -0.04), ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle(f"How the branches were chosen (greedy, subset seed {seed})\n"
                 "At each step, every remaining branch is removed on a copy and scored; the cheapest one is removed "
                 "for good, then the remaining branches are scored again.", x=0.01, ha="left", fontsize=11, y=1.07,
                 linespacing=1.5)
    save(fig, "fig0_ranking_steps")


def fig0b_ranking_steps_detail(rank, seed=42):
    """Same as whole_block's fig01b: one bar chart per greedy step, every candidate's cost and subset macro F1."""
    table = rank[rank["step"] > 0]
    steps = sorted(table["step"].unique())
    fig, axes = plt.subplots(2, 4, figsize=(19, 9.6), gridspec_kw=dict(wspace=0.75, hspace=0.75))
    xmax = table["loss_increase"].max() * 1.75
    for ax, step in zip(axes.flat, steps):
        t = table[table["step"] == step].sort_values("loss_increase", ascending=False)
        chosen = t["chosen"].map(is_chosen).to_numpy()
        bars = ax.barh(range(len(t)), t["loss_increase"], height=0.6, color=[color(c) for c in t["candidate"]],
                       edgecolor=[INK if c else "white" for c in chosen], linewidth=[2 if c else 0.5 for c in chosen])
        for bar, c in zip(bars, chosen):
            bar.set_alpha(1 if c else 0.45)
        for i, ((_, r), c) in enumerate(zip(t.iterrows(), chosen)):
            ax.text(r["loss_increase"] + xmax * 0.02, i, f"+{r['loss_increase']:.2f}  F1 {r['f1_macro']:.2f}"
                    + ("  ✓" if c else ""), va="center", fontsize=8, color=INK if c else MUTED,
                    fontweight="bold" if c else "normal")
        ax.set_yticks(range(len(t)), t["candidate"], fontsize=8.5)
        removed = str(t["removed_before"].fillna("").iloc[0]).replace(",", " ").split()
        ax.set_xlim(0, xmax)
        ax.set_xlabel("Loss increase vs full model", color=MUTED, fontsize=8.5)
        style(ax, f"Step {step}" + ("  (model collapsed)" if step >= 4 else ""), grid="x")
        lines = [", ".join(removed[i:i + 4]) for i in range(0, len(removed), 4)] or ["none"]
        ax.text(0, -0.24, "already removed: " + "\n".join(lines), transform=ax.transAxes, fontsize=7.5,
                color=MUTED, va="top", linespacing=1.3)
        if step >= 4:
            ax.set_facecolor("#f7f7f7")
    fig.legend(handles=[Patch(color=IDENT, label="identity shortcut (branch removed = whole block removed)"),
                        Patch(color=DOWN, label="downsampling block (1x1 projection kept)")],
               loc="lower left", bbox_to_anchor=(0.1, -0.03), ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle(f"Greedy branch ranking, step by step (subset seed {seed}): class-weighted cross-entropy increase "
                 "after BatchNorm re-estimation, 2,000 training images.\nBold outline and ✓ = removed at this step; "
                 "F1 = macro F1 on the ranking images. Grey panels: every candidate collapses the model.", x=0.01,
                 ha="left", fontsize=10.5, y=1.02, linespacing=1.5)
    save(fig, "fig0b_ranking_steps_detail")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    rank = pd.read_csv(SEL / "ranking_seed42.csv")
    comp = pd.read_csv(SEL / "ranking_comparison.csv")
    fig0_ranking_steps(rank)
    fig0b_ranking_steps_detail(rank)
    fig1_blocks()
    fig2_single_removal(rank)
    fig3_greedy_steps(rank)
    fig4_order_seeds(comp)
    fig5_after_finetune()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
