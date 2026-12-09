"""Build the paper-style LaTeX tables: baseline vs quantization vs pruning of the fine-tuned ResNet-18.

Reads only result files already in the repo and writes, next to this script:
  comparison_table.tex  -- seven tables, \\input-able:
      1 training / fine-tuning set-up        (tab:setup)
      2 what every model variant is          (tab:variants)
      3 every model, validation vs test      (tab:val-test)
      4 main comparison after fine-tuning    (tab:compression-comparison)
      5 pruning x INT8, every setting         (tab:pruned-int8)
      6 pruning before vs after fine-tuning  (tab:before-after, validation only)
      7 seed robustness                      (tab:seed-robustness)
  preview.tex           -- minimal document that \\inputs the tables (compile it to get the PDF)

Models run with several seeds (control, filter 10 %, unstructured 70 %: seeds 42/1/2; static PTQ: three
calibration sets) are shown as the mean over the three runs in tables 3 and 4.

Usage:  python3 evaluation/tables/make_comparison_table.py [--split validation|test]
        cd evaluation/tables && pdflatex -jobname=comparison_table preview.tex             (validation)
        cd evaluation/tables && pdflatex -jobname=comparison_table_test preview_test.tex   (test)
--split test reads the *_test sessions (held-out test split, evaluation/test_protocol.md) and writes
comparison_table_test.tex / preview_test.tex. The before/after fine-tuning table is a development table (validation
only) and is left out; static PTQ has one calibration set on test (calibration seed 42, the saved model).
Packages: booktabs, makecell, threeparttable, rotating, tabularx, amssymb, xcolor (table option).
"""
import csv
import json
import statistics
import sys
from pathlib import Path

SPLIT = "test" if "--split" in sys.argv and sys.argv[sys.argv.index("--split") + 1] == "test" else "validation"
TEST = SPLIT == "test"
N_IMAGES = "1{,}502" if TEST else "1{,}532"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = {
    "Q": ROOT / "quantization/ptq/results/evaluation",
    "F": ROOT / "pruning/structured/filter/results/evaluation",
    "B": ROOT / "pruning/structured/whole_block/results/evaluation",
    "U": ROOT / "pruning/unstructured/results/evaluation",
    "QS": ROOT / "quantization/qat/results/evaluation_seeds",  # QAT seeds 42, 1, 2 (+ FP32), one session
    "BS": ROOT / "pruning/structured/whole_block/results/evaluation_seeds",  # block pruning seeds 1, 2
    "R": ROOT / "pruning/structured/residual_branch/results/evaluation",  # residual-branch pruning, seed 42
    "RS": ROOT / "pruning/structured/residual_branch/results/evaluation_seeds",  # residual-branch seeds 1, 2
    "L": ROOT / "low_rank/spatial_svd/results/evaluation",  # spatial SVD, all targets, seed 42
    "LS": ROOT / "low_rank/spatial_svd/results/evaluation_seeds",  # spatial SVD 2x, seeds 1, 2
    "I": ROOT / "low_rank/spatial_svd/results/evaluation_int8",  # spatial SVD 2x + INT8 PTQ / QAT, seeds 42, 1, 2
    "T": ROOT / "low_rank/tucker2/results/evaluation",  # Tucker-2 2x (seeds 42, 1, 2) + PTQ, 3x (seed 42)
    "C": ROOT / "low_rank/channel_svd/results/evaluation",  # channel SVD, all targets, seed 42
    "P": ROOT / "low_rank/cp/results/evaluation",  # CP decomposition, 2x and 3x, seed 42
    # pruned models (seed 42) + INT8 weight-only / static PTQ / QAT, one session per pruning method
    "PU": ROOT / "pruning/quantized/results/evaluation_unstructured",
    "PF": ROOT / "pruning/quantized/results/evaluation_filter",
    "PB": ROOT / "pruning/quantized/results/evaluation_blocks",
    "PR": ROOT / "pruning/quantized/results/evaluation_branches",
}
PRUNED_QUANT = [  # (title, FP32 session, INT8 session, [(label, run)])
    ("Unstructured pruning", "U", "PU", [(f"{x}\\% zeroed", f"sparse{x}_seed42") for x in (30, 50, 70, 90)]),
    ("Filter pruning", "F", "PF", [(f"{x}\\% of filters", f"pruned{x}_seed42") for x in (10, 20, 30, 40)]),
    ("Whole-block pruning", "B", "PB", [(f"{k} block{'s' if k > 1 else ''}", f"blocks{k}_seed42") for k in range(1, 6)]),
    ("Residual-branch pruning", "R", "PR", [(f"{k} branches", f"branches{k}_seed42") for k in range(5, 9)]),
]
# channel SVD (session C) and CP (session P) were run after the test rounds: in the test tables only once their
# test session exists
CHANNEL_SVD_TESTED = (SRC["C"].with_name(SRC["C"].name + "_test") / "comparison").exists()
CP_TESTED = (SRC["P"].with_name(SRC["P"].name + "_test") / "comparison").exists()
SRC_BY_SPLIT = {"validation": SRC, "test": {k: v.with_name(v.name + "_test") for k, v in SRC.items()
                                            if (k != "C" or CHANNEL_SVD_TESTED) and (k != "P" or CP_TESTED)}}
CP_TARGETS = [(200, "2"), (300, "3")]
SRC = SRC_BY_SPLIT[SPLIT]
SVD_TARGETS = [(125, "1.25"), (150, "1.5"), (200, "2"), (300, "3")]
PTQ_SEEDS = ROOT / "quantization/ptq/static/results/validation_results.csv"
STAGE1 = {"F": ROOT / "pruning/structured/filter/results/comparaison/stage1_cpu_validation.csv",
          "U": ROOT / "pruning/unstructured/results/report/stage1_cpu_validation.csv"}
BLOCK_RUNS = ROOT / "pruning/structured/whole_block/results"
SEEDS = (42, 1, 2)
QAT_RUNS = ["qat", "qat_seed1", "qat_seed2"]  # training seeds 42, 1, 2
BLOCK_ORDER = ["layer2.1", "layer1.0", "layer3.1", "layer4.1", "layer1.1"]
BRANCH_ORDER = ["layer2.1", "layer1.0", "layer3.1", "layer4.1", "layer4.0", "layer2.0", "layer1.1", "layer3.0"]


def block_runs(k):
    """Block pruning, k blocks: seed 42 from the first session, seeds 1 and 2 from the second."""
    return [("B", f"blocks{k}_seed42"), ("BS", f"blocks{k}_seed1"), ("BS", f"blocks{k}_seed2")]


def branch_runs(k):
    return [("R", f"branches{k}_seed42"), ("RS", f"branches{k}_seed1"), ("RS", f"branches{k}_seed2")]


def svd_model(t):
    """Spatial SVD row: 2x is the mean of seeds 42, 1, 2; the other targets have seed 42 only."""
    if t == 200:
        return Model(pairs=[("L", "svd200_seed42"), ("LS", "svd200_seed1"), ("LS", "svd200_seed2")])
    return Model("L", f"svd{t}_seed42")


def tucker_model(t):
    """Tucker-2 row: 2x is the mean of seeds 42, 1, 2; 3x has seed 42 only (all in one session)."""
    if t == 200:
        return Model("T", "tucker200", multi=True)
    return Model("T", f"tucker{t}_seed42")


def channel_model(t):
    """Channel-wise SVD row: seed 42 only."""
    return Model("C", f"csvd{t}_seed42")


def cp_model(t):
    """CP decomposition row: seed 42 only."""
    return Model("P", f"cp{t}_seed42")


def read_csv(path):
    return list(csv.DictReader(open(path)))


def load(session, kind, split=SPLIT):
    return {r["model"]: r for r in
            read_csv(SRC_BY_SPLIT[split][session] / "comparison" / kind / f"table_{split}.csv")}


def load_split(split):
    return {s: {k: load(s, k, split) for k in ("performance", "efficiency", "environment")} for s in SRC_BY_SPLIT[split]}


DATA = load_split(SPLIT)


def get(session, model):
    row = {}
    for kind in ("performance", "efficiency", "environment"):
        row.update(DATA[session][kind][model])
    return row


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def mean_row(rows):
    """Field-wise mean of numeric fields (first row's value for text fields)."""
    out = dict(rows[0])
    for key in rows[0]:
        values = [num(r.get(key)) for r in rows]
        if all(v is not None for v in values):
            out[key] = statistics.mean(values)
    return out


def ptq_seed_rows():
    """Per-calibration-set performance of static PTQ (balanced accuracy = macro recall)."""
    rows = {int(float(r["seed"])): dict(r, balanced_accuracy=r["recall_macro"])
            for r in read_csv(PTQ_SEEDS) if r["model"].startswith("INT8_seed")}
    return [rows[s] for s in SEEDS]


PERF_KEYS = ["accuracy", "balanced_accuracy", "precision_macro", "specificity_macro", "f1_macro", "auc_macro",
             "melanoma_recall"]


class Model:
    """One table row: a single run, or the mean of several seeds (self.runs holds every run)."""

    def __init__(self, session=None, base=None, multi=False, ptq=False, names=None, pairs=None):
        if ptq:  # efficiency measured on the saved (seed-42) model only; performance averaged over 3 calibrations
            seeds = ptq_seed_rows()
            self.runs = [dict(get(session, base), **{k: s[k] for k in PERF_KEYS}) for s in seeds]
            for run in self.runs[1:]:  # no paired-bootstrap p for calibration sets 1 and 2
                for k in PERF_KEYS:
                    run[f"{k}_paired_bootstrap_p"] = ""
        elif pairs:  # [(session, model)] across sessions; changes vs FP32 are each session's own
            self.runs = [get(s, n) for s, n in pairs]
        elif names:
            self.runs = [get(session, n) for n in names]
        elif multi:
            self.runs = [get(session, f"{base}_seed{s}") for s in SEEDS]
        else:
            self.runs = [get(session, base)]
        self.row = mean_row(self.runs)
        self.averaged = len(self.runs) > 1

    def significant(self, key):
        """p < 0.05 in every run, all changes in the same direction."""
        ps = [num(r.get(f"{key}_paired_bootstrap_p")) for r in self.runs]
        changes = [num(r.get(f"{key}_change_vs_fp32")) for r in self.runs]
        if any(p is None for p in ps) or any(c is None for c in changes):
            return False
        same_sign = all(c > 0 for c in changes) or all(c < 0 for c in changes)
        return all(p < 0.05 for p in ps) and same_sign


# ================================================================ formatting helpers
def pct(x):
    return f"{100 * float(x):.1f}"


def fmt(n):
    return lambda x: f"{float(x):.{n}f}"


def signed(x, digits=0):
    v = round(float(x), digits)
    if v == 0:
        return f"{0:.{digits}f}"
    return ("$+$" if v > 0 else "$-$") + f"{abs(v):.{digits}f}"


AVG = "$^{\\dagger}$"   # marks rows averaged over 3 runs
COLLAPSE = "$^{\\ddagger}$"


# ================================================================ Table 1: set-up
def training_minutes():
    def total(path, col):
        return sum(float(r[col]) for r in read_csv(path) if r.get("epoch") != "0" and r[col])

    base = json.load(open(ROOT / "resnet18_finetunning/results/strong_cosine25_resnet18/final_metrics.json"))
    ft = [total(p, "seconds") for p in sorted((ROOT / "pruning").glob("**/results/*/training_history.csv"))]
    qat = total(ROOT / "quantization/qat/results/training_history.csv", "epoch_seconds")
    return base["total_training_time_sec"] / 60, statistics.mean(ft) / 60, qat / 60, base["best_epoch"]


def table_setup():
    base_min, ft_min, qat_min, best_epoch = training_minutes()
    span = lambda text: (  # noqa: E731  -- X columns cannot be spanned, so give the span an explicit width
        "\\multicolumn{3}{>{\\raggedright\\arraybackslash}p{\\dimexpr\\linewidth-2.3cm-2\\tabcolsep\\relax}@{}}"
        f"{{{text}}}")
    rows = [
        ("\\textit{Data}", None),
        ("Dataset", span("HAM10000 dermoscopy images, 7 classes, 10{,}015 images; very imbalanced "
                         "(\\textit{nv} = 67\\%, \\textit{df} and \\textit{vasc} $\\approx$1\\% each).")),
        ("Split", span("By lesion (no lesion in two partitions), class-stratified, seed 42: "
                       "6{,}981 train / 1{,}532 validation / 1{,}502 test. "
                       + ("All results are on the held-out test split, evaluated once after every choice was made "
                          "on the validation split." if TEST else
                          "All results here are on the validation split, used for every choice; the held-out test results are in "
                          "comparison\\_table\\_test.pdf."))),
        ("Input", span("224$\\times$224 RGB, ImageNet mean/std normalisation (evaluation: resize only).")),
        ("\\textit{Training}", None),
        ("Starting point", "ImageNet weights (\\texttt{IMAGENET1K\\_V1}), new 7-class \\texttt{fc}",
         "FP32 baseline, after pruning (control: not pruned)",
         "FP32 baseline; quantizer ranges copied from static PTQ"),
        ("Epochs", "25", "10", "10"),
        ("Optimizer", span("Adam")),
        ("Learning rate", "$10^{-4}$, cosine decay to $\\approx$0", "$10^{-4}$, cosine decay to $\\approx$0",
         "$10^{-5}$ (ep.\\ 1--2), then cosine decay to $\\approx$0"),
        ("Batch size", span("32")),
        ("Loss", span("Cross-entropy with balanced class weights computed on the training split")),
        ("Augmentation", span("Rotation $\\pm$180$^\\circ$; random resized crop (scale 0.6--1.0, ratio 0.75--1.33); "
                              "horizontal and vertical flips ($p=0.5$); colour jitter (brightness and contrast 0.2, "
                              "saturation 0.15, hue 0.02)")),
        ("BatchNorm", "Trained", "Trained (block pruning: re-estimated on 2{,}000 training images first)",
         "Trained until ep.\\ 7, then frozen; quantizer ranges frozen from ep.\\ 8"),
        ("Checkpoint kept", f"Lowest validation loss (epoch {best_epoch})", "Highest validation macro F1",
         "Last epoch (no selection)"),
        ("Seeds", "42", "42 (+1, 2 for control, filter 10\\%, unstructured 70\\%)", "42, 1, 2"),
        ("Hardware", span("NVIDIA A40 (24\\,GB), PyTorch 2.12")),
        ("GPU time", f"{base_min:.1f} min", f"$\\approx${ft_min:.1f} min per run", f"{qat_min:.1f} min"),
    ]
    out = ["% ---------------------------------------------------------------- Table: set-up",
           "% Generated by evaluation/tables/make_comparison_table.py -- do not edit by hand.",
           "\\begin{table}[htbp]", "\\centering",
           "\\caption{Training and fine-tuning set-up. \\emph{Fine-tuning} is the recipe applied after pruning; "
           "the \\emph{control} uses exactly the same recipe without pruning (Table~\\ref{tab:variants}). "
           "Static PTQ and weight-only PTQ need no training.}",
           "\\label{tab:setup}", "\\small", "\\renewcommand{\\arraystretch}{1.18}",
           "\\begin{tabularx}{\\linewidth}{@{}>{\\raggedright\\arraybackslash}p{2.3cm}LLL@{}}", "\\toprule",
           " & \\textbf{Baseline (FP32)} & \\textbf{Fine-tuning after pruning, and control} & \\textbf{QAT (INT8)} \\\\",
           "\\midrule"]
    for row in rows:
        if row[1] is None:
            out.append(f"\\multicolumn{{4}}{{@{{}}l}}{{{row[0]}}} \\\\[1pt]")
        elif len(row) == 2:
            out.append(f"{row[0]} & {row[1]} \\\\")
        else:
            out.append(" & ".join(row) + " \\\\")
        if row[0] == "Input":
            out.append("\\midrule")
    out += ["\\bottomrule", "\\end{tabularx}", "\\end{table}", ""]
    return out


# ================================================================ Table 2: model variants
def table_variants():
    rows = [
        ("FP32 baseline", "ResNet-18 trained on HAM10000 (Table~\\ref{tab:setup}). The reference for every comparison.",
         "11.18\\,M parameters, 3.64 GFLOPs", "--"),
        ("FP32 control", "The baseline fine-tuned for \\textbf{10 more epochs} with exactly the pruning recipe, "
         "\\textbf{without} any compression.",
         "Not a compression method. Extra training alone changes the scores, so a pruned model should also be "
         "compared with the control: pruned $-$ control = effect of pruning only.", "10 ep."),
        ("Weight-only PTQ", "Conv and \\texttt{fc} weights stored as INT8, turned back into FP32 when loaded.",
         "Symmetric, scale $=\\max|w|/127$, one scale per tensor or per output channel. Only the file shrinks: "
         "compute stays FP32.", "No"),
        ("Static PTQ (W8A8)", "Weights \\emph{and} activations in INT8, integer kernels.",
         "x86 backend; weights per-channel symmetric, activations per-tensor affine; ranges calibrated on 1{,}000 "
         "class-stratified training images (3 different sets tried).", "No"),
        ("QAT (W8A8)", "Same INT8 format as static PTQ, but trained with simulated quantization.",
         "Starts from the static-PTQ ranges (Table~\\ref{tab:setup}).", "10 ep."),
        ("Unstructured pruning", "Individual weights set to zero; layer shapes unchanged.",
         "Global L1 magnitude over all conv and \\texttt{fc} weights; 30/50/70/90\\% zeroed. Mask kept during "
         "fine-tuning. Zeros are still stored and computed (dense kernels).", "10 ep."),
        ("Filter pruning", "Whole convolution filters removed: thinner layers.",
         "L1 norm of each filter; same ratio (10/20/30/40\\%) in every channel group (Torch-Pruning dependency "
         "graph); stem \\texttt{conv1} and \\texttt{fc} untouched.", "10 ep."),
        ("Block pruning", "Whole residual blocks replaced by identity: shallower network.",
         "Removed in a greedy order: " + ", ".join(f"\\texttt{{{b}}}" for b in BLOCK_ORDER) + " (1 to 5 blocks); "
         "BatchNorm re-estimated on 2{,}000 training images before fine-tuning.", "10 ep."),
        ("Residual-branch pruning", "The two convolutions of a block removed, its shortcut kept (for the 3 downsampling blocks, the $1{\\times}1$ projection + ReLU stays).",
         "Same greedy ranking as block pruning, over all 8 blocks: " + ", ".join(f"\\texttt{{{b}}}" for b in BRANCH_ORDER)
         + ". For 1--4 branches the model is identical to block pruning, so only 5--8 are reported.", "10 ep."),
        ("Spatial SVD (low rank)", "Each $3{\\times}3$ conv of the 8 blocks replaced by a $3{\\times}1$ conv to $r$ "
         "channels followed by a $1{\\times}3$ conv.",
         "Factors fitted on the layer's real inputs/outputs (whitened SVD + least-squares refit, 2{,}000 training "
         "images); per-layer ranks chosen greedily for 1.25/1.5/2/3$\\times$ fewer MACs in the block convs; "
         "BatchNorm re-estimated before fine-tuning.", "10 ep."),
        ("Tucker-2 (low rank)", "Each $3{\\times}3$ conv of the 8 blocks replaced by a $1{\\times}1$ conv to $R_1$ "
         "channels, a $3{\\times}3$ conv to $R_2$ channels and a $1{\\times}1$ conv back.",
         "Same calibration images, rank selection (2/3$\\times$ fewer MACs), BatchNorm re-estimation and "
         "fine-tuning as spatial SVD; factors fitted on real inputs/outputs (whitened SVD of the input side, "
         "output eigenvectors, least-squares refit). Run after the test evaluation of the other models.", "10 ep."),
        ("Channel SVD (low rank)", "Each $3{\\times}3$ conv of the 8 blocks replaced by a $3{\\times}3$ conv to $r$ "
         "channels followed by a $1{\\times}1$ conv back.",
         "Same calibration images, rank selection (1.25/1.5/2/3$\\times$ fewer MACs), BatchNorm re-estimation and "
         "fine-tuning as spatial SVD; $1{\\times}1$ weights = top-$r$ eigenvectors of the layer's real outputs (the "
         "best rank-$r$ fit for those data, no refit). Seed 42; run after the test evaluations.", "10 ep."),
        ("CP (low rank)", "Each block $3{\\times}3$ conv replaced by four: $1{\\times}1$ to $R$ channels, "
         "$3{\\times}1$ and $1{\\times}3$ depthwise, $1{\\times}1$ back.",
         "As channel SVD (2/3$\\times$ fewer MACs); factors from CP-ALS on the weights, last $1{\\times}1$ conv "
         "refitted on real outputs. Seed 42; after the test evaluations.", "10 ep."),
        ("Spatial SVD 2$\\times$ + INT8", "The fine-tuned spatial-SVD 2$\\times$ model, then quantized to W8A8.",
         "Static PTQ: same recipe and calibration images as static PTQ above, no training. QAT: same recipe as QAT "
         "above, starting from the PTQ ranges.", "PTQ: no; QAT: 10 ep."),
        ("Tucker-2 2$\\times$ + INT8", "The fine-tuned Tucker-2 2$\\times$ model, then static PTQ (W8A8).",
         "Same recipe and calibration images as SVD 2$\\times$ + static PTQ, no training.", "No"),
        ("Pruning + INT8", "Each fine-tuned pruned model (every setting, seed 42), then weight-only INT8, static PTQ "
         "or QAT.", "Exactly the recipes above (same calibration images); a removed downsampling branch is fused into "
         "one Conv-ReLU. Unstructured: zeros kept in INT8 (and during QAT). Table~\\ref{tab:pruned-int8}.",
         "PTQ: no; QAT: 10 ep."),
    ]
    out = ["% ---------------------------------------------------------------- Table: variants",
           "\\begin{table}[htbp]", "\\centering",
           "\\caption{What each model in the result tables is. \\emph{Retrained}: epochs of training after "
           "compression (recipe in Table~\\ref{tab:setup}).}",
           "\\label{tab:variants}", "\\footnotesize", "\\renewcommand{\\arraystretch}{1.0}",
           "\\begin{tabularx}{\\linewidth}{@{}>{\\raggedright\\arraybackslash}p{2.5cm}"
           ">{\\raggedright\\arraybackslash}p{4.1cm}L>{\\centering\\arraybackslash}p{1.45cm}@{}}",
           "\\toprule",
           "\\textbf{Model} & \\textbf{What changes} & \\textbf{Settings} & \\makecell{\\textbf{Re-}\\\\\\textbf{trained}} \\\\", "\\midrule"]
    groups = {"Weight-only PTQ": "Quantization", "Unstructured pruning": "Pruning"}
    for name, what, settings, retrained in rows:
        if name in groups:
            out.append(f"\\addlinespace[2pt]\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{groups[name]}}}}} \\\\")
        out.append(f"{name} & {what} & {settings} & {retrained} \\\\")
    out += ["\\bottomrule", "\\end{tabularx}", "\\end{table}", ""]
    return out


# ================================================================ Table 3: main comparison
PERF = [("accuracy", "Acc.", "max"), ("balanced_accuracy", "Bal.\\\\Acc.", "max"),
        ("precision_macro", "Prec.", "max"), ("specificity_macro", "Spec.", "max"),
        ("f1_macro", "F1", "max"), ("auc_macro", "AUC", "max"), ("melanoma_recall", "Mel.\\\\Rec.", "max")]
EFF = [("size_mb", "Size\\\\(MB)", "min", fmt(2)),
       ("size_ratio_fp32_over_model", "Compr.\\\\($\\times$)", "max", fmt(2)),
       ("params", "Params\\\\(M)", "min", lambda x: f"{float(x) / 1e6:.2f}"),
       ("gflops", "GFLOPs", "min", fmt(2)),
       ("latency_median_ms_1t", "Lat. 1T\\\\(ms)", "min", fmt(1)),
       ("speedup_vs_fp32_1t", "Speed-\\\\up 1T\\\\($\\times$)", "max", fmt(2)),
       ("latency_median_ms_4t", "Lat. 4T\\\\(ms)", "min", fmt(1)),
       ("throughput_img_s_4t", "Thr. 4T\\\\(img/s)", "max", fmt(0)),
       ("peak_memory_mb_1t", "Peak\\\\RAM\\\\(MB)", "min", fmt(1))]
ENV = [("energy_wh_per_1000", "Energy\\\\(Wh/1k)", "min", fmt(2)),
       ("energy_wh_per_1000_change_vs_fp32_pct", "$\\Delta$\\\\Energy\\\\(\\%)", "min", signed),
       ("co2e_g_per_1000", "CO$_2$e\\\\(g/1k)", "min", fmt(2))]
ARROW = {"max": "$\\uparrow$", "min": "$\\downarrow$"}
COLUMNS = ([(k, h, d, pct, True) for k, h, d in PERF]
           + [(k, h, d, f, False) for k, h, d, f in EFF]
           + [(k, h, d, f, False) for k, h, d, f in ENV])
NCOL = 1 + len(COLUMNS)

# (group title or None, [(label, Model, kind)]) ; kind: base | ref | method
def make_groups(test):
    """The rows of the main table, built from the current DATA (static PTQ: 3 calibrations on validation only)."""
    return [
    (None, [("FP32 baseline (ResNet-18)", Model("Q", "fp32"), "base"),
            ("FP32 control (baseline + 10 ep.)", Model("F", "control", multi=True), "ref")]),
    ("Quantization (INT8)", [
        ("Weight-only PTQ, per-tensor$^{a}$", Model("Q", "weight_only_per_tensor"), "method"),
        ("Weight-only PTQ, per-channel$^{a}$", Model("Q", "weight_only_per_channel"), "method"),
        ("Static PTQ (W8A8)", Model("Q", "ptq_static", ptq=not test), "method"),
        ("QAT (W8A8)", Model("QS", names=QAT_RUNS), "method")]),
    ("Unstructured pruning (weights zeroed)$^{b}$, after fine-tuning", [
        (f"{s}\\% of weights zeroed", Model("U", f"sparse{s}", multi=True) if s == 70 else Model("U", f"sparse{s}_seed42"),
         "method") for s in (30, 50, 70, 90)]),
    ("Filter pruning (filters removed), after fine-tuning", [
        (f"{r}\\% of filters removed", Model("F", f"pruned{r}", multi=True) if r == 10 else Model("F", f"pruned{r}_seed42"),
         "method") for r in (10, 20, 30, 40)]),
    ("Block pruning (residual blocks removed), after fine-tuning", [
        (f"{k} block{'s' if k > 1 else ''} ({'+' if k > 1 else ''}\\texttt{{{BLOCK_ORDER[k - 1]}}})",
         Model(pairs=block_runs(k)), "method") for k in range(1, 6)]),
    ("Residual-branch pruning (branch removed, shortcut kept), after fine-tuning$^{c}$", [
        (f"{k} branches (+\\texttt{{{BRANCH_ORDER[k - 1]}}})", Model(pairs=branch_runs(k)), "method")
        for k in range(5, 9)]),
    ("Low-rank factorization (spatial SVD of the block convs), after fine-tuning", [
        (f"{label}$\\times$ fewer MACs", svd_model(t), "method") for t, label in SVD_TARGETS]),
    ("Low-rank factorization (Tucker-2 of the block convs), after fine-tuning$^{d}$", [
        (f"{label}$\\times$ fewer MACs", tucker_model(t), "method") for t, label in ((200, "2"), (300, "3"))]),
    *([("Low-rank factorization (channel SVD of the block convs), after fine-tuning$^{f}$", [
        (f"{label}$\\times$ fewer MACs", channel_model(t), "method") for t, label in SVD_TARGETS])]
      if CHANNEL_SVD_TESTED else []),
    *([("Low-rank factorization (CP of the block convs), after fine-tuning$^{g}$", [
        (f"{label}$\\times$ fewer MACs", cp_model(t), "method") for t, label in CP_TARGETS])]
      if CP_TESTED else []),
    ("Combined: spatial SVD 2$\\times$ + INT8 (W8A8)", [
        ("+ static PTQ", Model("I", names=[f"svd200_seed{s}_ptq" for s in SEEDS]), "method"),
        ("+ QAT", Model("I", names=[f"svd200_seed{s}_qat" for s in SEEDS]), "method")]),
    ("Combined: Tucker-2 2$\\times$ + INT8 (W8A8)$^{d}$", [
        ("+ static PTQ", Model("T", names=[f"tucker200_seed{s}_ptq" for s in SEEDS]), "method")]),
    ("Combined: pruning (chosen setting, seed 42) + INT8 (W8A8)$^{e}$", [
        (f"{label} + {q}", Model(sess, f"{run}_{suffix}"), "method")
        for label, sess, run in (("70\\% zeroed", "PU", "sparse70_seed42"), ("10\\% of filters", "PF", "pruned10_seed42"),
                                 ("2 blocks", "PB", "blocks2_seed42"))
        for q, suffix in (("static PTQ", "ptq"), ("QAT", "qat"))]),
    ]


GROUPS = make_groups(TEST)


def groups_of_split(split):
    """make_groups() on the data of `split` (DATA is swapped, then restored)."""
    global DATA
    saved, DATA = DATA, load_split(split)
    try:
        return make_groups(split == "test")
    finally:
        DATA = saved


# ================================================================ Table: validation vs test
VT_PERF = [("accuracy", "Acc."), ("balanced_accuracy", "Bal.\\\\Acc."), ("f1_macro", "F1"), ("auc_macro", "AUC"),
           ("melanoma_recall", "Mel.\\\\Rec.")]
VT_EFF = [("speedup_vs_fp32_1t", "Speed-\\\\up 1T\\\\($\\times$)", fmt(2)), ("size_mb", "Size\\\\(MB)", fmt(1)),
          ("energy_wh_per_1000_change_vs_fp32_pct", "$\\Delta$\\\\Energy\\\\(\\%)", signed)]


def table_val_test():
    """Every model on validation and test, side by side; two pages (quantization + pruning, low rank + combined)."""
    val, test = groups_of_split("validation"), groups_of_split("test")
    split = next(i for i, (title, _) in enumerate(val) if title and title.startswith("Low-rank"))
    parts = [(val[:split], test[:split]), (val[:1] + val[split:], test[:1] + test[split:])]
    ncol = 1 + 2 * len(VT_PERF) + len(VT_EFF)
    out = []
    w = out.append
    w("% ---------------------------------------------------------------- Table: validation vs test")
    for n, (val_part, test_part) in enumerate(parts):
        w("\\begin{sidewaystable}")
        w("\\centering")
        if n == 0:
            w("\\caption{Every model on the validation split (V, $n=1{,}532$, used for every choice) and the held-out "
              "test split (T, $n=1{,}502$, scored after the choices were frozen), in \\%. Part 1 of 2: quantization "
              f"and pruning. $^{{\\ast}}$: significant vs.\\ FP32 on that split (paired bootstrap, $p<0.05$; averaged "
              f"rows: all runs, same direction). {AVG}: mean of seeds 42, 1, 2 (static PTQ: 3 calibrations on V, 1 on "
              "T). Speed-up, size, $\\Delta$Energy: CPU, independent of the images. $^{a}$--$^{c}$: notes of "
              "Table~\\ref{tab:compression-comparison}.}")
            w("\\label{tab:val-test}")
        else:
            w("\\addtocounter{table}{-1}")
            w("\\caption{(continued) Part 2 of 2: low-rank factorization and combined methods; same columns and "
              "notation as part 1. $^{d}$: Tucker-2 and $^{e}$: pruning + INT8 (seed 42), run after the first test "
              "evaluation with their settings fixed on validation beforehand (evaluation/test\\_protocol.md); "
              "they do not replace the final model.}")
        w("\\footnotesize")
        w("\\setlength{\\tabcolsep}{3.5pt}")
        w("\\renewcommand{\\arraystretch}{1.08}")
        w("\\begin{tabular}{@{}l " + " ".join(["cc"] * len(VT_PERF)) + " " + "c" * len(VT_EFF) + "@{}}")
        w("\\toprule")
        w(" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{\\makecell{{{h}\\,$\\uparrow$}}}}" for _, h in VT_PERF)
          + " & " * len(VT_EFF) + " \\\\")
        w(" ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(VT_PERF))))
        w("\\makecell[l]{\\textbf{Model}} & " + " & ".join(["V & T"] * len(VT_PERF)) + " & "
          + " & ".join(f"\\makecell{{{h}}}" for _, h, _ in VT_EFF) + " \\\\")
        w("\\midrule")
        for (title, items_v), (_, items_t) in zip(val_part, test_part):
            if title:
                w("\\addlinespace[2pt]")
                w(f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
            for (lab, mv, kind), (_, mt, _) in zip(items_v, items_t):
                label = ("" if kind == "base" else "\\quad ") + lab + (AVG if mv.averaged else "")
                cells = [label]
                for key, _ in VT_PERF:
                    for m in (mv, mt):
                        text = pct(m.row[key])
                        if kind != "base" and m.significant(key):
                            text += "$^{\\ast}$"
                        cells.append(text)
                cells += [f(mv.row[key]) for key, _, f in VT_EFF]
                w(("\\rowcolor{gray!12} " if kind == "base" else "") + " & ".join(cells) + " \\\\")
        w("\\bottomrule")
        w("\\end{tabular}")
        w("\\end{sidewaystable}")
        w("")
    return out


# ================================================================ Table 4 (main) and the detail tables 5-10
# Main table: one row per method at its chosen setting, 13 columns. Detail tables: every setting of one family,
# same columns. Columns left out here (precision, specificity, compression ratio, 4-thread latency and throughput,
# CO2e) follow the ones kept; every model with every column is in the CSV files of each evaluation session.
SHORT_PERF = [("accuracy", "Acc.", "max"), ("balanced_accuracy", "Bal.\\\\Acc.", "max"), ("f1_macro", "F1", "max"),
              ("auc_macro", "AUC", "max"), ("melanoma_recall", "Mel.\\\\Rec.", "max")]
SHORT_EFF = [("size_mb", "Size\\\\(MB)", "min", fmt(1)),
             ("params", "Params\\\\(M)", "min", lambda x: f"{float(x) / 1e6:.2f}"),
             ("gflops", "GFLOPs", "min", fmt(2)),
             ("latency_median_ms_1t", "Latency\\\\1T (ms)", "min", fmt(1)),
             ("speedup_vs_fp32_1t", "Speed-up\\\\1T ($\\times$)", "max", fmt(2)),
             ("peak_memory_mb_1t", "Peak\\\\RAM (MB)", "min", fmt(0)),
             ("energy_wh_per_1000", "Energy\\\\(Wh/1k)", "min", fmt(2)),
             ("energy_wh_per_1000_change_vs_fp32_pct", "$\\Delta$Energy\\\\(\\%)", "min", signed)]
SHORT_COLUMNS = ([(k, h, d, pct, True) for k, h, d in SHORT_PERF]
                 + [(k, h, d, f, False) for k, h, d, f in SHORT_EFF])
SHORT_NCOL = 1 + len(SHORT_COLUMNS)
REFERENCE_ROWS = lambda: [("FP32 baseline (ResNet-18)", Model("Q", "fp32"), "base"),
                          ("FP32 control (baseline + 10 ep.)", Model("F", "control", multi=True), "ref")]


def main_groups():
    """One row per method, at the setting chosen on validation (evaluation/test_protocol.md)."""
    return [
        (None, REFERENCE_ROWS()),
        ("Quantization (INT8), no training except QAT", [
            ("Weight-only, per-channel$^{a}$", Model("Q", "weight_only_per_channel"), "method"),
            ("Static PTQ (W8A8)", Model("Q", "ptq_static", ptq=not TEST), "method"),
            ("QAT (W8A8)", Model("QS", names=QAT_RUNS), "method")]),
        ("Pruning, after fine-tuning", [
            ("Unstructured, 70\\% of weights zeroed$^{b}$", Model("U", "sparse70", multi=True), "method"),
            ("Filter, 10\\% of filters removed", Model("F", "pruned10", multi=True), "method"),
            ("Whole-block, 2 blocks removed$^{c}$", Model(pairs=block_runs(2)), "method")]),
        ("Low-rank factorization, after fine-tuning", [
            ("Spatial SVD, 2$\\times$ fewer MACs", svd_model(200), "method"),
            ("Tucker-2, 2$\\times$ fewer MACs$^{d}$", tucker_model(200), "method"),
            *([("Channel SVD, 2$\\times$ fewer MACs$^{f}$", channel_model(200), "method")] if "C" in DATA else []),
            *([("CP, 2$\\times$ fewer MACs$^{g}$", cp_model(200), "method")] if "P" in DATA else [])]),
        ("Combined with INT8 (W8A8)", [
            ("\\textbf{Spatial SVD 2$\\times$ + static PTQ (final model)}",
             Model("I", names=[f"svd200_seed{s}_ptq" for s in SEEDS]), "method"),
            ("Spatial SVD 2$\\times$ + QAT", Model("I", names=[f"svd200_seed{s}_qat" for s in SEEDS]), "method"),
            ("Tucker-2 2$\\times$ + static PTQ$^{d}$", Model("T", names=[f"tucker200_seed{s}_ptq" for s in SEEDS]),
             "method"),
            ("Unstructured 70\\% + static PTQ$^{e}$", Model("PU", "sparse70_seed42_ptq"), "method"),
            ("Filter 10\\% + static PTQ$^{e}$", Model("PF", "pruned10_seed42_ptq"), "method"),
            ("2 blocks + QAT$^{e}$", Model("PB", "blocks2_seed42_qat"), "method")]),
    ]


def detail_groups():
    """(title, label, groups) of the detail tables: every setting of one family."""
    pruned_quant = {}
    for title, fsess, qsess, items in PRUNED_QUANT:
        fp32 = []
        for label, run in items:
            base = run.rsplit("_seed", 1)[0]
            if base == "sparse70":
                model = Model("U", "sparse70", multi=True)
            elif base == "pruned10":
                model = Model("F", "pruned10", multi=True)
            elif fsess in ("B", "R"):
                k = int(base.removeprefix("blocks").removeprefix("branches"))
                model = Model(pairs=(block_runs if fsess == "B" else branch_runs)(k))
            else:
                model = Model(fsess, run)
            fp32.append((label, model, "method"))
        groups = [(None, REFERENCE_ROWS()), ("Pruned, FP32 (after fine-tuning)", fp32)]
        for q, suffix in (("+ weight-only INT8 (per-channel)$^{a}$", "wo"), ("+ static PTQ (W8A8)", "ptq"),
                          ("+ QAT (W8A8)", "qat")):
            groups.append((f"{q}$^{{e}}$ (seed 42)", [(label, Model(qsess, f"{run}_{suffix}"), "method")
                                                    for label, run in items]))
        pruned_quant[fsess] = groups
    return [
        ("Quantization (INT8): every method", "tab:detail-quant", [
            (None, REFERENCE_ROWS()[:1]),
            ("Post-training (no training)", [
                ("Weight-only, per-tensor$^{a}$", Model("Q", "weight_only_per_tensor"), "method"),
                ("Weight-only, per-channel$^{a}$", Model("Q", "weight_only_per_channel"), "method"),
                ("Static PTQ (W8A8)", Model("Q", "ptq_static", ptq=not TEST), "method")]),
            ("Quantization-aware training (10 epochs)", [
                ("QAT (W8A8)", Model("QS", names=QAT_RUNS), "method")])]),
        ("Unstructured pruning (weights zeroed$^{b}$): every sparsity, alone and with INT8", "tab:detail-unstructured",
         pruned_quant["U"]),
        ("Filter pruning (filters removed): every ratio, alone and with INT8", "tab:detail-filter", pruned_quant["F"]),
        ("Whole-block pruning (residual blocks removed, in the order " + ", ".join(
            f"\\texttt{{{b}}}" for b in BLOCK_ORDER) + "): every depth, alone and with INT8",
         "tab:detail-blocks", pruned_quant["B"]),
        ("Residual-branch pruning (branch removed, shortcut kept$^{c}$): 5--8 branches, alone and with INT8",
         "tab:detail-branches", pruned_quant["R"]),
        ("Low-rank factorization: every target, alone and with INT8", "tab:detail-lowrank", [
            (None, REFERENCE_ROWS()),
            ("Spatial SVD of the block convs, after fine-tuning", [
                (f"{label}$\\times$ fewer MACs", svd_model(t), "method") for t, label in SVD_TARGETS]),
            ("Tucker-2 of the block convs, after fine-tuning$^{d}$", [
                (f"{label}$\\times$ fewer MACs", tucker_model(t), "method") for t, label in ((200, "2"), (300, "3"))]),
            *([("Channel SVD of the block convs, after fine-tuning$^{f}$", [
                (f"{label}$\\times$ fewer MACs", channel_model(t), "method") for t, label in SVD_TARGETS])]
              if "C" in DATA else []),
            *([("CP of the block convs, after fine-tuning$^{g}$", [
                (f"{label}$\\times$ fewer MACs", cp_model(t), "method") for t, label in CP_TARGETS])]
              if "P" in DATA else []),
            ("Combined with INT8 (W8A8)", [
                ("SVD 2$\\times$ + static PTQ (final model)", Model("I", names=[f"svd200_seed{s}_ptq" for s in SEEDS]),
                 "method"),
                ("SVD 2$\\times$ + QAT", Model("I", names=[f"svd200_seed{s}_qat" for s in SEEDS]), "method"),
                ("Tucker-2 2$\\times$ + static PTQ$^{d}$",
                 Model("T", names=[f"tucker200_seed{s}_ptq" for s in SEEDS]), "method")])]),
    ]


def metric_table(caption, label, groups, notes, bold=False, columns=None, portrait=False, size="\\footnotesize",
                 tabcolsep="4pt", arraystretch="1.15"):
    """One table (landscape by default) with SHORT_COLUMNS or `columns`. bold: best method value per column in bold."""
    columns = columns or SHORT_COLUMNS
    n_perf = sum(1 for c in columns if c[4])
    ncol = 1 + len(columns)
    best = {}
    if bold:
        methods = [m for _, items in groups for _, m, kind in items if kind == "method"]
        for key, _, direction, f, _ in columns:
            values = [f(m.row[key]) for m in methods]
            nums = [float(v.replace("$", "")) for v in values]  # "$-$12" -> "-12"
            target = max(nums) if direction == "max" else min(nums)
            best[key] = {v for v, n in zip(values, nums) if n == target}

    def cell(model, kind, key, f, is_perf):
        text = f(model.row[key])
        if kind == "method" and text in best.get(key, ()):
            text = f"\\textbf{{{text}}}"
        if is_perf and kind != "base" and model.significant(key):
            text += "$^{\\ast}$"
        return text

    out = []
    w = out.append
    w(f"% ---------------------------------------------------------------- Table: {label}")
    env = "table" if portrait else "sidewaystable"
    w(f"\\begin{{{env}}}" + ("[p]" if portrait else ""))
    w("\\centering")
    w(f"\\caption{{{caption}}}")
    w(f"\\label{{{label}}}")
    w(size)
    w(f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}")
    w(f"\\renewcommand{{\\arraystretch}}{{{arraystretch}}}")
    w("\\begin{threeparttable}")
    w("\\begin{tabular}{@{}l" + "c" * len(columns) + "@{}}")
    w("\\toprule")
    a, b = 2, 1 + n_perf
    w(f" & \\multicolumn{{{n_perf}}}{{c}}{{\\textbf{{Performance}} (\\%, macro-averaged)}}"
      f" & \\multicolumn{{{len(columns) - n_perf}}}{{c}}{{"
      + ("\\makecell{\\textbf{Efficiency} (CPU, batch 1)\\\\and \\textbf{energy} (estimated)}" if portrait else
         "\\textbf{Efficiency} (CPU, batch 1) and \\textbf{energy} (estimated)") + "} \\\\")
    w(f"\\cmidrule(lr){{{a}-{b}}} \\cmidrule(l){{{b + 1}-{ncol}}}")
    heads = ["\\textbf{Model}"] + [f"\\makecell{{{h}\\,{ARROW[d]}}}" for _, h, d, _, _ in columns]
    w(" & ".join(heads) + " \\\\")
    w("\\midrule")
    for title, items in groups:
        if title:
            w("\\addlinespace[3pt]")
            w(f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        for lab, model, kind in items:
            text = ("" if kind == "base" else "\\quad ") + lab + (AVG if model.averaged else "")
            cells = [text] + [cell(model, kind, key, f, is_perf) for key, _, _, f, is_perf in columns]
            w(("\\rowcolor{gray!12} " if kind == "base" else "") + " & ".join(cells) + " \\\\")
    w("\\bottomrule")
    w("\\end{tabular}")
    w("\\begin{tablenotes}[flushleft]")
    w("\\scriptsize")
    used = caption + "".join(str(t) + "".join(lab for lab, _, _ in items) for t, items in groups)
    for note in notes:  # a lettered note only if its marker is used in this table
        if note.startswith("[]") or f"$^{{{note[1]}}}$" in used:
            w(f"\\item{note}")
    w("\\end{tablenotes}")
    w("\\end{threeparttable}")
    w(f"\\end{{{env}}}")
    w("")
    return out


# ================================================================ Table: one-page overview of every experiment
OVERVIEW_HEADS = {"latency_median_ms_1t": "Lat.\\\\1T (ms)", "speedup_vs_fp32_1t": "Speed-\\\\up 1T",
                  "gflops": "GFL-\\\\OPs", "energy_wh_per_1000_change_vs_fp32_pct": "$\\Delta$En.\\\\(\\%)"}
OVERVIEW_COLUMNS = [(k, OVERVIEW_HEADS.get(k, h), d, f, p) for k, h, d, f, p in SHORT_COLUMNS
                    if k not in ("peak_memory_mb_1t", "energy_wh_per_1000")]


def overview_groups():
    """Every setting of every method on one page; pruning + INT8 only at the three chosen pruning settings."""
    return [
        (None, [("FP32 baseline (ResNet-18)", Model("Q", "fp32"), "base"),
                ("FP32 control (+10 epochs)", Model("F", "control", multi=True), "ref")]),
        ("Quantization (INT8)", [
            ("Weight-only, per-tensor$^{a}$", Model("Q", "weight_only_per_tensor"), "method"),
            ("Weight-only, per-channel$^{a}$", Model("Q", "weight_only_per_channel"), "method"),
            ("Static PTQ (W8A8)", Model("Q", "ptq_static", ptq=not TEST), "method"),
            ("QAT (W8A8)", Model("QS", names=QAT_RUNS), "method")]),
        ("Unstructured pruning (zeroed$^{b}$)", [
            (f"{s}\\% of weights", Model("U", f"sparse{s}", multi=True) if s == 70 else Model("U", f"sparse{s}_seed42"),
             "method") for s in (30, 50, 70, 90)]),
        ("Filter pruning (filters removed)", [
            (f"{r}\\% of filters", Model("F", f"pruned{r}", multi=True) if r == 10 else Model("F", f"pruned{r}_seed42"),
             "method") for r in (10, 20, 30, 40)]),
        ("Whole-block pruning", [
            (f"{k} block{'s' if k > 1 else ''}", Model(pairs=block_runs(k)), "method") for k in range(1, 6)]),
        ("Residual-branch pruning$^{c}$", [
            (f"{k} branches", Model(pairs=branch_runs(k)), "method") for k in range(5, 9)]),
        ("Low rank: spatial SVD", [
            (f"{label}$\\times$ fewer MACs", svd_model(t), "method") for t, label in SVD_TARGETS]),
        ("Low rank: Tucker-2$^{d}$", [
            (f"{label}$\\times$ fewer MACs", tucker_model(t), "method") for t, label in ((200, "2"), (300, "3"))]),
        *([("Low rank: channel SVD$^{f}$", [
            (f"{label}$\\times$ fewer MACs", channel_model(t), "method") for t, label in SVD_TARGETS])]
          if "C" in DATA else []),
        *([("Low rank: CP$^{g}$", [
            (f"{label}$\\times$ fewer MACs", cp_model(t), "method") for t, label in CP_TARGETS])]
          if "P" in DATA else []),
        ("Combined with INT8 (W8A8; PTQ = static PTQ)", [
            ("\\textbf{Spatial SVD 2$\\times$ + PTQ (final)}",
             Model("I", names=[f"svd200_seed{s}_ptq" for s in SEEDS]), "method"),
            ("Spatial SVD 2$\\times$ + QAT", Model("I", names=[f"svd200_seed{s}_qat" for s in SEEDS]), "method"),
            ("Tucker-2 2$\\times$ + PTQ$^{d}$", Model("T", names=[f"tucker200_seed{s}_ptq" for s in SEEDS]),
             "method"),
            ("Unstructured 70\\% + PTQ$^{e}$", Model("PU", "sparse70_seed42_ptq"), "method"),
            ("Filter 10\\% + PTQ$^{e}$", Model("PF", "pruned10_seed42_ptq"), "method"),
            ("2 blocks + QAT$^{e}$", Model("PB", "blocks2_seed42_qat"), "method")]),
    ]


def table_overview():
    split = (f"held-out test split ($n={N_IMAGES}$)" if TEST else f"validation split ($n={N_IMAGES}$), used for every "
             "choice")
    caption = (f"All experiments on one page: every setting of every method, {split}. Pruned and factorized models "
               "after fine-tuning; pruning + INT8 at the three chosen pruning settings only (all of them: "
               "Table~\\ref{tab:pruned-int8}). \\textbf{Bold}: best compressed model in the column.")
    note = ("[] $^{\\ast}$: significant change vs.\\ the baseline (paired bootstrap, $p<0.05$). "
            f"{AVG}: mean of seeds 42, 1, 2{'' if TEST else ' (static PTQ: 3 calibration sets)'}; other rows: seed 42. "
            "Speed: CPU, batch 1, 1 thread; speed-up and $\\Delta$Energy vs.\\ the FP32 model timed in the same "
            "session; $\\Delta$En.: change in energy per image. Notes $^{a}$--$^{g}$: Table~\\ref{tab:compression-comparison}; more columns: the detail tables.")
    return metric_table(caption, "tab:overview", overview_groups(), [note], bold=True, columns=OVERVIEW_COLUMNS,
                        portrait=True, size="\\scriptsize", tabcolsep="2.8pt", arraystretch="1.15")


def table_notes():
    """Footnotes shared by the main and detail tables."""
    nz = {s: float(get("U", f"sparse{s}_seed42")["params_nonzero"]) / 1e6 for s in (30, 50, 70, 90)}
    lat = sorted(float(DATA[s]["efficiency"]["fp32"]["latency_median_ms_1t"]) for s in DATA)
    split = (f"Held-out test split ($n={N_IMAGES}$): every choice was made on validation before the test split was "
             "loaded (evaluation/test\\_protocol.md). Performance on the GPU for FP32 models and the CPU for INT8 "
             "models; speed, size and energy are the CPU measurements of the validation sessions."
             if TEST else
             f"Validation split ($n={N_IMAGES}$), used for every choice. Pruned and factorized models keep the "
             "fine-tuning epoch with the best validation macro F1, so their validation scores are slightly "
             "optimistic; held-out test results: comparison\\_table\\_test.pdf.")
    return [
        f"[] {split} $\\uparrow$/$\\downarrow$: higher/lower is better. $^{{\\ast}}$: significant change vs.\\ the "
        "baseline, up or down (paired bootstrap, $p<0.05$; 95\\% CIs are about $\\pm$4 points on macro F1, so "
        f"1--2 point differences without $^{{\\ast}}$ are not meaningful). {AVG}: mean of 3 runs (seeds 42, 1, 2"
        f"{'' if TEST else '; static PTQ: 3 calibration sets'}), $^{{\\ast}}$ only if significant in all 3 in the "
        "same direction; other rows: seed 42. Bal.\\ Acc.\\ = macro recall; Mel.\\ Rec.\\ = melanoma recall.",
        "[] Speed: CPU (Intel Xeon Gold 6348), BatchNorm fused, TorchScript; batch 1, median of 200 runs, median of "
        f"3 interleaved repeats, 1 thread. FP32 latency varied from {lat[0]:.1f} to {lat[-1]:.1f}\\,ms between the "
        f"{len(DATA)} timing sessions, so speed-up and $\\Delta$Energy are against the FP32 model timed in the same "
        "session. GFLOPs are counted on the FP32 graph (INT8 runs the same operations in INT8). Energy: CodeCarbon "
        "estimate per 1{,}000 images (no power counter; it follows run time); differences below about 5\\% are noise.",
        "[a] Weights are INT8 on disk only and converted back to FP32 when loaded: smaller file, same speed.",
        "[b] Zeros are still stored and computed (dense kernels), so no gain in size or speed. Non-zero parameters: "
        + "/".join(f"{nz[s]:.2f}" for s in (30, 50, 70, 90)) + "\\,M at 30/50/70/90\\%.",
        "[c] Removing the residual branch of a block with an identity shortcut is removing the block, so 1--4 "
        "branches are the models of 1--4 blocks; 5--8 also remove downsampling blocks (their 1$\\times$1 shortcut "
        "is kept).",
        "[d] Tucker-2 was run after the first test evaluation, settings fixed on validation beforehand "
        "(evaluation/test\\_protocol.md, addendum).",
        "[e] Pruning + INT8: seed 42 only, run after the first test evaluation, settings fixed beforehand "
        "(evaluation/test\\_protocol.md, addendum). In Table~\\ref{tab:compression-comparison}: the pruning setting "
        "chosen on its own, with the W8A8 method (static PTQ or QAT) of higher validation macro F1; every "
        "combination is in the detail tables.",
        "[f] Channel SVD: seed 42 only, run after the test evaluations, not yet scored on the test split. In "
        "Table~\\ref{tab:compression-comparison}: the 2$\\times$ setting, as for spatial SVD and Tucker-2.",
        "[g] CP: seed 42 only, run after the test evaluations, not yet scored on the test split. Each block conv "
        "becomes four convs ($1{\\times}1$, $3{\\times}1$ and $1{\\times}3$ depthwise, $1{\\times}1$): fewest "
        "parameters, but no speed-up on 4 threads. In Table~\\ref{tab:compression-comparison}: the 2$\\times$ "
        "setting.",
    ]


def table_main():
    notes = table_notes()
    caption = ("Effect of each compression method on the baseline, at the setting chosen on validation: ResNet-18 "
               f"on HAM10000, {'held-out test' if TEST else 'validation'} split. \\textbf{{Bold}}: best compressed "
               "model in the column. Every setting of every method: detail tables "
               "\\ref{tab:detail-quant}--\\ref{tab:detail-lowrank}; what each model is: Table~\\ref{tab:variants}.")
    out = metric_table(caption, "tab:compression-comparison", main_groups(), notes, bold=True)
    for title, label, groups in detail_groups():
        out += metric_table(f"Detail: {title}. {'Test' if TEST else 'Validation'} split; same columns and notes as "
                            "Table~\\ref{tab:compression-comparison}.", label, groups,
                            [n for n in notes if not n.startswith("[]")])
    return out


# ================================================================ Table 4: before vs after fine-tuning
def before_rows():
    stage1 = {s: {r["run"]: r for r in read_csv(p)} for s, p in STAGE1.items()}
    blocks = {}
    for k in range(1, 6):
        for r in read_csv(BLOCK_RUNS / f"blocks{k}_seed42" / "metrics.csv"):
            blocks[(k, r["stage"])] = r
    for k in range(5, 9):
        for r in read_csv(BLOCK_RUNS.parents[1] / "residual_branch/results" / f"branches{k}_seed42" / "metrics.csv"):
            blocks[("branch", k, r["stage"])] = r
    return stage1, blocks


def table_before_after():
    stage1, blocks = before_rows()
    base = get("Q", "fp32")
    f1_base = float(base["f1_macro"])
    ref = "Fine-tuned (10 ep.)"
    # (model label, [(stage label, row, averaged)])
    entries = [("FP32 baseline", [("--", base, False)])]
    control = Model("F", "control", multi=True)
    entries.append(("FP32 control", [(ref, control.row, True)]))
    groups = [("Unstructured pruning", [
        (f"{s}\\% of weights zeroed",
         [("Pruned, not fine-tuned", stage1["U"][f"sparse{s}_seed42"], False),
          (ref, *(lambda m: (m.row, m.averaged))(Model("U", f"sparse{s}", multi=True) if s == 70
                                                 else Model("U", f"sparse{s}_seed42")))])
        for s in (30, 50, 70, 90)])]
    groups.append(("Filter pruning", [
        (f"{r}\\% of filters removed",
         [("Pruned, not fine-tuned", stage1["F"][f"pruned{r}_seed42"], False),
          (ref, *(lambda m: (m.row, m.averaged))(Model("F", f"pruned{r}", multi=True) if r == 10
                                                 else Model("F", f"pruned{r}_seed42")))])
        for r in (10, 20, 30, 40)]))
    groups.append(("Block pruning", [
        (f"{k} block{'s' if k > 1 else ''}",
         [("Pruned, not fine-tuned", blocks[(k, "raw")], False),
          ("+ BatchNorm re-estimated", blocks[(k, "bn_recalibrated")], False),
          (ref, Model(pairs=block_runs(k)).row, True)])
        for k in range(1, 6)]))
    groups.append(("Residual-branch pruning (1--4 branches = block pruning)", [
        (f"{k} branches",
         [("Pruned, not fine-tuned", blocks[("branch", k, "raw")], False),
          ("+ BatchNorm re-estimated", blocks[("branch", k, "bn_recalibrated")], False),
          (ref, Model(pairs=branch_runs(k)).row, True)])
        for k in range(5, 9)]))

    out = []
    w = out.append
    w("% ---------------------------------------------------------------- Table: before vs after fine-tuning")
    w("\\begin{table}[htbp]")
    w("\\centering")
    w("\\caption{Pruning before and after fine-tuning (validation split, \\%). Efficiency does not change with "
      "fine-tuning (same architecture), see Table~\\ref{tab:compression-comparison}. "
      "Last column: macro F1 minus the FP32 baseline, in points. "
      f"{AVG}: mean of 3 fine-tuning seeds (42, 1, 2); pruning itself is deterministic, so the \\emph{{not "
      "fine-tuned} rows are the same for every seed.}")
    w("\\label{tab:before-after}")
    w("\\footnotesize")
    w("\\setlength{\\tabcolsep}{3.2pt}")
    w("\\begin{threeparttable}")
    w("\\begin{tabular}{@{}ll" + "c" * len(PERF_KEYS) + "c@{}}")
    w("\\toprule")
    heads = ["\\textbf{Model}", "\\textbf{Stage}", "Acc.", "\\makecell{Bal.\\\\Acc.}", "Prec.", "Spec.", "F1", "AUC",
             "\\makecell{Mel.\\\\Rec.}", "\\makecell{$\\Delta$F1 vs.\\\\baseline}"]
    w(" & ".join(heads) + " \\\\")
    w("\\midrule")

    def emit(label, stages):
        for i, (stage, row, averaged) in enumerate(stages):
            collapsed = float(row["balanced_accuracy"]) < 0.15
            stage_txt = stage + (AVG if averaged else "") + (COLLAPSE if collapsed else "")
            cells = [label if i == 0 else "", stage_txt] + [pct(row[k]) for k in PERF_KEYS]
            delta = 100 * (float(row["f1_macro"]) - f1_base)
            cells.append("--" if row is base else signed(delta, 1))
            if stage == ref:
                cells = cells[:2] + [f"\\textbf{{{c}}}" for c in cells[2:]]
            prefix = "\\rowcolor{gray!12} " if row is base else ""
            w(prefix + " & ".join(cells) + " \\\\")

    for label, stages in entries:
        emit(label, stages)
    for title, items in groups:
        w("\\addlinespace[3pt]")
        w(f"\\multicolumn{{{2 + len(PERF_KEYS) + 1}}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        for i, (label, stages) in enumerate(items):
            if i:
                w("\\addlinespace[2pt]")
            emit("\\quad " + label, stages)
    w("\\bottomrule")
    w("\\end{tabular}")
    w("\\begin{tablenotes}[flushleft]")
    w("\\footnotesize")
    w("\\item Bold rows: final models (after fine-tuning), as in Table~\\ref{tab:compression-comparison}.")
    w(f"\\item[{COLLAPSE}] Collapsed model: it predicts (almost) a single class for every image, so balanced "
      "accuracy $\\approx$ 1/7 = 14.3\\% and melanoma recall = 0. Accuracy stays near 66\\% only because "
      "\\textit{nv} is 66\\% of the images.")
    w("\\item Block- and branch-pruning rows before fine-tuning were evaluated on the training GPU (not fused); all other rows "
      "on CPU with the protocol of Table~\\ref{tab:compression-comparison}.")
    w("\\end{tablenotes}")
    w("\\end{threeparttable}")
    w("\\end{table}")
    w("")
    return out


# ================================================================ Table 5: seed robustness
SEED_PERF = [("accuracy", "Acc."), ("balanced_accuracy", "Bal.\\ Acc."), ("precision_macro", "Prec."),
             ("specificity_macro", "Spec."), ("f1_macro", "F1"), ("auc_macro", "AUC"),
             ("melanoma_recall", "Mel.\\ Rec.")]


def mean_sd(values):
    values = [100 * v for v in values]
    return f"{statistics.mean(values):.1f}\\,{{\\tiny$\\pm$\\,{statistics.stdev(values):.1f}}}"


def table_seeds():
    control = [get("F", f"control_seed{s}") for s in SEEDS]
    entries = [
        ("FP32 baseline (single model)", [get("Q", "fp32")], None),
        ("FP32 control (baseline + 10 ep.)", control, None),
        *([] if TEST else [("Static PTQ (W8A8), 3 calibration sets", ptq_seed_rows(), None)]),
        ("QAT (W8A8)", [get("QS", n) for n in QAT_RUNS], None),
        ("Unstructured pruning, 70\\% zeroed", [get("U", f"sparse70_seed{s}") for s in SEEDS], control),
        ("Filter pruning, 10\\% of filters", [get("F", f"pruned10_seed{s}") for s in SEEDS], control),
        *[(f"Block pruning, {k} block{'s' if k > 1 else ''}", [get(*r) for r in block_runs(k)], control)
          for k in range(1, 6)],
        *[(f"Residual-branch pruning, {k} branches", [get(*r) for r in branch_runs(k)], control)
          for k in range(5, 9)],
        ("Spatial SVD, 2$\\times$ fewer MACs", svd_model(200).runs, control),
        ("Spatial SVD 2$\\times$ + static PTQ", [get("I", f"svd200_seed{s}_ptq") for s in SEEDS], control),
        ("Spatial SVD 2$\\times$ + QAT", [get("I", f"svd200_seed{s}_qat") for s in SEEDS], control),
        ("Tucker-2, 2$\\times$ fewer MACs", tucker_model(200).runs, control),
        ("Tucker-2 2$\\times$ + static PTQ", [get("T", f"tucker200_seed{s}_ptq") for s in SEEDS], control),
    ]
    out = []
    w = out.append
    w("% ---------------------------------------------------------------- Table: seed robustness")
    w("\\begin{table}[htbp]")
    w("\\centering")
    w(f"\\caption{{How much the results move with the random seed (seeds 42, 1, 2), {SPLIT} split: "
      "mean\\,$\\pm$\\,standard deviation, in \\%. For static PTQ the seed picks the 1{,}000 calibration images; otherwise it sets "
      "fine-tuning. Last column: each pruned model minus the control trained with the same seed, i.e.\\ the effect "
      "of pruning alone.}")
    w("\\label{tab:seed-robustness}")
    w("\\footnotesize")
    w("\\setlength{\\tabcolsep}{2.6pt}")
    w("\\begin{tabular}{@{}l" + "c" * len(SEED_PERF) + "c@{}}")
    w("\\toprule")
    heads = (["\\textbf{Model}"] + [f"\\makecell{{{h}}}" for _, h in SEED_PERF]
             + ["\\makecell{$\\Delta$F1 vs.\\\\control}"])
    w(" & ".join(heads) + " \\\\")
    w("\\midrule")
    for label, rows, ctrl in entries:
        if len(rows) == 1:
            cells = [f"{100 * float(rows[0][k]):.1f}" for k, _ in SEED_PERF]
        else:
            cells = [mean_sd([float(r[k]) for r in rows]) for k, _ in SEED_PERF]
        if ctrl:
            delta = [100 * (float(r["f1_macro"]) - float(c["f1_macro"])) for r, c in zip(rows, ctrl)]
            dcell = f"{signed(statistics.mean(delta), 1)}\\,{{\\tiny$\\pm$\\,{statistics.stdev(delta):.1f}}}"
        else:
            dcell = "--"
        prefix = "\\rowcolor{gray!12} " if "baseline" in label else ""
        w(prefix + " & ".join([label, *cells, dcell]) + " \\\\")
    w("\\bottomrule")
    w("\\end{tabular}")
    w("\\end{table}")
    return out


PREVIEW = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=2.5cm]{geometry}
\usepackage{booktabs,makecell,threeparttable,rotating,tabularx,amssymb}
\usepackage[table]{xcolor}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\begin{document}
\input{comparison_table}
\end{document}
"""


def table_pruned_quant():
    """Every pruning setting (seed 42) alone and with each INT8 method: macro F1 on validation and test."""
    val, test = load_split("validation"), load_split("test")

    def row(data, session, model):
        r = {}
        for kind in ("performance", "efficiency"):
            r.update(data[session][kind][model])
        return r

    def f1(r):
        p = num(r.get("f1_macro_paired_bootstrap_p"))
        return pct(r["f1_macro"]) + ("$^{\\ast}$" if p is not None and p < 0.05 else "")

    out = []
    w = out.append
    w("% ---------------------------------------------------------------- Table: pruning x INT8")
    w("\\begin{table}[htbp]")
    w("\\centering")
    w("\\caption{Pruning combined with INT8 quantization: every pruning setting (seed 42), alone and followed by "
      "weight-only INT8, static PTQ or QAT. Macro F1 (\\%) on validation (V) and test (T); $^{\\ast}$: significant "
      "vs.\\ FP32 on that split (paired bootstrap, $p<0.05$). Speed-up at 1 thread against the FP32 model of the same "
      "session (INT8: static PTQ; QAT is within 1\\%). FP32 baseline: 71.0 (V) / 72.4 (T); static PTQ alone: 70.7 / 72.6, "
      "7.5$\\times$, 11.3\\,MB. Run after the test evaluation of the other models, settings fixed beforehand.}")
    w("\\label{tab:pruned-int8}")
    w("\\footnotesize")
    w("\\setlength{\\tabcolsep}{3pt}")
    w("\\begin{tabular}{@{}l" + "cc" * 4 + "ccc@{}}")
    w("\\toprule")
    w(" & \\multicolumn{2}{c}{Pruned FP32} & \\multicolumn{2}{c}{+ weight-only} & \\multicolumn{2}{c}{+ static PTQ} "
      "& \\multicolumn{2}{c}{+ QAT} & \\multicolumn{2}{c}{Speed-up 1T} & Size \\\\")
    w("\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11}")
    w("Setting & V & T & V & T & V & T & V & T & FP32 & INT8 & INT8 (MB) \\\\")
    w("\\midrule")
    for title, fsess, qsess, items in PRUNED_QUANT:
        w(f"\\addlinespace[2pt]\\multicolumn{{12}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        for label, run in items:
            cells = [label]
            for sess, model in ((fsess, run), (qsess, f"{run}_wo"), (qsess, f"{run}_ptq"), (qsess, f"{run}_qat")):
                cells += [f1(row(val, sess, model)), f1(row(test, sess, model))]
            ptq = row(val, qsess, f"{run}_ptq")
            cells += [fmt(2)(row(val, fsess, run)["speedup_vs_fp32_1t"]), fmt(1)(ptq["speedup_vs_fp32_1t"]),
                      fmt(1)(ptq["size_mb"])]
            w("\\quad " + " & ".join(cells) + " \\\\")
    w("\\bottomrule")
    w("\\end{tabular}")
    w("\\end{table}")
    w("")
    return out


def main():
    lines = (["% Generated by evaluation/tables/make_comparison_table.py -- do not edit by hand.",
              "% Needs in the preamble: booktabs, makecell, threeparttable, rotating, tabularx, amssymb,",
              "% \\usepackage[table]{xcolor} and \\newcolumntype{L}{>{\\raggedright\\arraybackslash}X}", ""]
             + table_overview() + table_setup() + table_variants() + table_val_test() + table_main() + table_pruned_quant() + ([] if TEST else table_before_after())
             + table_seeds())
    name = "comparison_table_test" if TEST else "comparison_table"
    (HERE / f"{name}.tex").write_text("\n".join(lines) + "\n")
    (HERE / ("preview_test.tex" if TEST else "preview.tex")).write_text(PREVIEW.replace("comparison_table", name))
    print("wrote", HERE / f"{name}.tex")


if __name__ == "__main__":
    main()
