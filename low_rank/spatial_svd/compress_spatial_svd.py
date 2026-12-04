"""Data-optimized spatial SVD of the fine-tuned ResNet-18 (FP32), per-layer rank selection, BatchNorm recalibration and
fine-tuning. One run per MAC target; the baseline evaluation is read, never re-run.

What is decomposed: the 16 3x3 convolutions inside the BasicBlocks (layer<i>.<j>.conv1/conv2). The 7x7 stem, the 1x1
downsample shortcuts and fc are never touched. Each decomposed conv becomes nn.Sequential(3x1 conv, 1x3 conv), no
nonlinearity between them (svd_layers.py); its BatchNorm, ReLU and the rest of the architecture are unchanged.

Pipeline, for a target t (MACs of the 16 block convs divided by t):
  1. Baseline: the FP32 metrics of the CPU evaluation are read from --baseline-results (evaluate.py output) and the
     confusion matrix from --baseline-confusion; the run stops if a required metric is missing.
  2. Calibration: 2,000 TRAIN images, stratified by class (>= 50 per class), evaluation preprocessing (no augmentation),
     seed 42: block_scoring.stratified_subset, the subset already used to rank blocks (checked image by image against
     pruning/structured/residual_branch/results/selection/subset_seed42.csv). Validation and test are never used for it.
     It is split into a fitting part (first 3/4) and a held-out part (last 1/4).
  3. Per layer, on the inputs of the ORIGINAL model: covariance of the vertical input patches (fitting part); for each
     candidate rank, whitened SVD factors, least-squares refit of the horizontal conv on the real conv outputs (fitting
     part), then the relative output reconstruction error ||y_hat - y||^2 / ||y||^2 on the held-out part. Candidates:
     ranks in steps of max(8, K*min(C,N)/48) up to the rank where the pair costs as much as the original conv, plus
     "not decomposed" (error 0, original cost).
  4. Rank selection: minimize the sum of the per-layer errors under the MAC budget, by a greedy walk along each layer's
     lower convex hull of (MACs, error) (always the move with the smallest error increase per MAC saved). One global
     budget by default; --stage-targets t1 t2 t3 t4 gives each stage its own budget (e.g. compress layer3/4 more).
  5. Rebuild: every chosen layer replaced by its pair (raw); BatchNorm statistics re-estimated on the 2,000 calibration
     images (recal: block_scoring.recalibrate_bn, every BatchNorm reset, cumulative average, train-mode passes); output
     shapes and MACs checked against the analytic values.
  6. Fine-tuning from recal: the recipe of every other method here (filter/prune.py: class-weighted cross-entropy, strong
     augmentation, Adam, batch 32, lr 1e-4, CosineAnnealingLR(T_max=epochs), 10 epochs by default); the epoch with the
     best validation macro F1 is kept (validation only selects; the test split is never loaded). Logged per epoch:
     loss, accuracy, balanced accuracy, macro F1, melanoma recall.
  7. Diagnostics (train calibration subset, no fine-tuning): each layer decomposed ALONE at its chosen rank, with
     BatchNorm recalibration, and the subset loss / accuracy / macro F1 against the full model: which layers cost most.

Checks (the run stops on failure): FP32 checkpoint reproduces its saved validation result; full-rank decomposition is
exact; output shape (1, 7) at every stage; MACs of the rebuilt model equal the analytic count (torch_pruning);
recalibration reproducible; fused (svd_layers.fuse_decomposed + fuse_model) + TorchScript logits within 1e-3 of the
unfused model; reloaded .pt / .ts equal the saved model; protected files (checkpoint, split, config) unchanged.

Writes, for run svd<100*t>_seed<s> (e.g. svd150_seed42 for 1.5x):
  low_rank/spatial_svd/models/<run>_{raw,recal}.pt, <run>_{selected,epoch<E>}.{pt,ts}   (not in git)
  low_rank/spatial_svd/results/<run>/
      config.json          every hyperparameter, the targets, the chosen rank of every layer, versions, file hashes
      svd_ranks.json       per layer: chosen rank, original and decomposed shapes, MACs, error of every candidate
      metrics.csv          validation metrics (GPU) at raw / bn_recalibrated / selected / last epoch
      training_history.csv per epoch
      layer_sensitivity.csv each layer decomposed alone (train subset)
      summary.json, run.log
After the CPU evaluation (evaluation/evaluate.py, which uses the same metric definitions as the baseline), --report writes
final_metrics.json and comparison.md per run and results/comparison.md across targets.

Usage:
  python low_rank/spatial_svd/compress_spatial_svd.py --targets 1.25 1.5 2 3 --seeds 42
  python evaluation/evaluate.py --models fp32 svd125_seed42_recal svd125_seed42 ... \
      --results-dir low_rank/spatial_svd/results/evaluation
  python low_rank/spatial_svd/compress_spatial_svd.py --report
"""
import argparse
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "pruning" / "structured"))
sys.path.insert(0, str(HERE))
import block_scoring as bs  # noqa: E402  (loads filter/prune.py: chdir to the fine-tuning project, its sys.path)
import svd_layers as sl  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch_pruning as tp  # noqa: E402
import yaml  # noqa: E402
from importlib.metadata import version  # noqa: E402

from ham10000.data import build_dataloaders, compute_class_weights  # noqa: E402
from ham10000.utils import load_config  # noqa: E402

sp = bs.sp
CheckFailed, log = sp.CheckFailed, sp.log
EXAMPLE = torch.zeros(1, 3, 224, 224)
DEFAULT_CONFIG = HERE / "svd_config.yaml"
FP32_REFERENCE = ROOT / "pruning/structured/filter/results/fp32_validation.json"
SUBSET_REFERENCE = ROOT / "pruning/structured/residual_branch/results/selection/subset_seed42.csv"
REQUIRED_BASELINE = {
    "performance/metrics_validation.csv": ["accuracy", "balanced_accuracy", "f1_macro", "auc_macro",
                                           "melanoma_recall", "specificity_macro", "recall_macro"],
    "performance/per_class_validation.csv": ["class", "recall", "specificity"],
    "efficiency/metrics_validation.csv": ["params", "size_mb", "gflops", "latency_median_ms_1t",
                                          "latency_median_ms_4t"],
}


def rel(path):
    """Path relative to the repository when inside it, else absolute."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def run_name(target, seed):
    return f"svd{round(target * 100)}_seed{seed}"


# ── 1. Baseline ──────────────────────────────────────────────────────────────

def load_baseline(folder, confusion_csv):
    """Baseline metrics of the existing CPU evaluation; stops listing what is missing."""
    folder, missing, out = Path(folder), [], {}
    for table_name, columns in REQUIRED_BASELINE.items():
        path = folder / "fp32" / table_name
        if not path.exists():
            missing.append(str(path))
            continue
        table = pd.read_csv(path)
        missing += [f"{table_name}: {c}" for c in columns if c not in table]
        out[table_name] = table
    if not Path(confusion_csv).exists():
        missing.append(f"confusion matrix {confusion_csv}")
    if missing:
        raise CheckFailed("baseline results incomplete, missing: " + "; ".join(missing))
    perf = out["performance/metrics_validation.csv"].iloc[0]
    eff = out["efficiency/metrics_validation.csv"].iloc[0]
    per_class = out["performance/per_class_validation.csv"]
    return {
        "source": rel(folder),
        "overall": {k: float(perf[k]) for k in perf.index if k not in ("model", "format", "note")
                    and pd.api.types.is_number(perf[k])},
        "per_class": per_class.set_index("class")[["support", "precision", "recall", "specificity", "f1", "auc"]]
        .to_dict(orient="index"),
        "confusion_matrix": pd.read_csv(confusion_csv, index_col=0).to_dict(orient="index"),
        "confusion_matrix_source": rel(confusion_csv),
        "efficiency": {k: float(eff[k]) for k in REQUIRED_BASELINE["efficiency/metrics_validation.csv"]}
        | {"gmacs": float(eff["gflops"]) / 2, "throughput_img_s_1t": float(eff["throughput_img_s_1t"])},
    }


# ── 2-3. Calibration and per-layer candidates ────────────────────────────────

def input_resolutions(model):
    """{conv name: (h_in, w_in)} for the 16 block convs, from one forward pass."""
    sizes, hooks = {}, []
    for name in sl.BLOCK_CONVS:
        conv = sl.get_module(model, name)
        hooks.append(conv.register_forward_pre_hook(lambda m, i, n=name: sizes.__setitem__(n, tuple(i[0].shape[2:]))))
    with torch.no_grad():
        model.eval()(EXAMPLE.to(next(model.parameters()).device))
    for h in hooks:
        h.remove()
    return sizes


@torch.no_grad()
def layer_io(model, name, batches):
    """Inputs and outputs of one conv of the original model over the batches (CPU, float16 to save memory)."""
    conv, xs, ys = sl.get_module(model, name), [], []

    def keep(module, inputs, output):  # returns None: the output is not replaced
        xs.append(inputs[0].half().cpu())
        ys.append(output.half().cpu())

    hook = conv.register_forward_hook(keep)
    model.eval()
    for x, _ in batches:
        model(x)
    hook.remove()
    return xs, ys


def candidate_ranks(conv, h, w, step_divisor):
    k = conv.kernel_size[0]
    step = max(8, int(round(sl.full_rank(conv) / step_divisor)))
    original = sl.original_macs(conv, h, w)
    return [r for r in range(step, sl.full_rank(conv) + 1, step) if sl.decomposed_macs(conv, r, h, w) < original] \
        or [step], k


@torch.no_grad()
def fit_rank(conv, rank, cov, xs_fit, ys_fit, ridge, device, chunk):
    """Whitened SVD factors, then least-squares refit of the horizontal conv on the fitting outputs."""
    n, c, k = conv.out_channels, conv.in_channels, conv.kernel_size[0]
    a, b = sl.whitened_factors(conv.weight.data.to(device), rank, cov)
    vertical_w, horizontal_w = sl.factors_to_weights(a.float(), b.float(), n, c, k)
    pair = sl.build_pair(conv, vertical_w, horizontal_w).to(device)
    zz = torch.zeros(rank * k, rank * k, dtype=torch.float64, device=device)
    yz = torch.zeros(n, rank * k, dtype=torch.float64, device=device)
    for x, y in zip(xs_fit, ys_fit):
        for i in range(0, len(x), chunk):
            z = sl.horizontal_patches(pair[0](x[i:i + chunk].to(device).float()), pair[1]).double()
            target = y[i:i + chunk].to(device).double().transpose(0, 1).reshape(n, -1)
            if conv.bias is not None:
                target = target - conv.bias.double()[:, None]
            zz += z @ z.T
            yz += target @ z.T
    zz += ridge * zz.diagonal().mean() * torch.eye(len(zz), dtype=zz.dtype, device=device)
    refit = torch.linalg.solve(zz, yz.T).T  # (N, r*K), columns (r, kw)
    pair[1].weight.data.copy_(refit.reshape(n, rank, 1, k).float())
    return pair


@torch.no_grad()
def relative_error(module, xs, ys, device, chunk):
    num = den = 0.0
    for x, y in zip(xs, ys):
        for i in range(0, len(x), chunk):
            target = y[i:i + chunk].to(device).float()
            num += float(((module(x[i:i + chunk].to(device).float()) - target) ** 2).sum())
            den += float((target ** 2).sum())
    return num / den


def layer_candidates(model, batches, cfg, device, logfile):
    """{conv name: {shape info, candidates [(rank, macs, error)]}} on the original model."""
    sizes = input_resolutions(model)
    n_fit = int(len(batches) * cfg["calibration"]["fit_fraction"])
    out = {}
    for name in sl.BLOCK_CONVS:
        t0 = time.time()
        conv = sl.get_module(model, name)
        h, w = sizes[name]
        xs, ys = layer_io(model, name, batches)
        xs_fit, ys_fit, xs_held, ys_held = xs[:n_fit], ys[:n_fit], xs[n_fit:], ys[n_fit:]
        cov = torch.zeros(conv.in_channels * 3, conv.in_channels * 3, dtype=torch.float64, device=device)
        count = 0
        for x in xs_fit:
            for i in range(0, len(x), cfg["chunk"]):
                u = sl.vertical_patches(x[i:i + cfg["chunk"]].to(device).float(), conv).double()
                cov += u @ u.T
                count += u.shape[1]
        cov /= count
        ranks, _ = candidate_ranks(conv, h, w, cfg["rank_step_divisor"])
        original = sl.original_macs(conv, h, w)
        rows = [{"rank": None, "macs": original, "error": 0.0, "error_plain_svd": 0.0}]
        for r in ranks:
            pair = fit_rank(conv, r, cov, xs_fit, ys_fit, cfg["ridge"], device, cfg["chunk"])
            plain = sl.build_pair(conv, *sl.factors_to_weights(*(f.float() for f in sl.whitened_factors(
                conv.weight.data.to(device), r)), conv.out_channels, conv.in_channels, 3)).to(device)
            rows.append({"rank": r, "macs": sl.decomposed_macs(conv, r, h, w),
                         "error": relative_error(pair, xs_held, ys_held, device, cfg["chunk"]),
                         "error_plain_svd": relative_error(plain, xs_held, ys_held, device, cfg["chunk"])})
        # exactness of the factorization itself at full rank (plain SVD, no data)
        full = sl.build_pair(conv, *sl.factors_to_weights(*(f.float() for f in sl.whitened_factors(
            conv.weight.data.double().to(device), sl.full_rank(conv))), conv.out_channels, conv.in_channels, 3))
        x0 = xs_held[0][:2].to(device).float()
        exact = float((full.to(device)(x0) - conv(x0)).abs().max() / conv(x0).abs().max())
        if exact > 1e-4:
            raise CheckFailed(f"{name}: full-rank decomposition not exact ({exact:.2e})")
        out[name] = {"in_channels": conv.in_channels, "out_channels": conv.out_channels, "stride": conv.stride[0],
                     "input_hw": [h, w], "output_hw": list(sl.conv_geometry(conv, h, w)),
                     "full_rank": sl.full_rank(conv), "original_macs": original,
                     "full_rank_relative_max_difference": exact, "candidates": rows}
        best = [r for r in rows if r["rank"]]
        log(f"{name}: {conv.in_channels}->{conv.out_channels} s{conv.stride[0]} {h}x{w}, {len(best)} ranks "
            f"{best[0]['rank']}..{best[-1]['rank']}, error {best[0]['error']:.3f}..{best[-1]['error']:.4f} "
            f"(plain SVD {best[0]['error_plain_svd']:.3f}..{best[-1]['error_plain_svd']:.4f}), {time.time() - t0:.0f}s",
            logfile)
        del xs, ys
    return out


# ── 4. Rank selection ────────────────────────────────────────────────────────

def lower_hull(points):
    """Lower convex hull of (macs, error) points, ordered from the most MACs (no decomposition) to the fewest."""
    points = sorted(points, key=lambda p: (-p["macs"], p["error"]))
    hull = []
    for p in points:
        if hull and p["error"] <= hull[-1]["error"] and p["macs"] <= hull[-1]["macs"]:
            hull.pop()  # dominated predecessor
            while hull and hull[-1]["error"] >= p["error"]:
                hull.pop()
        while len(hull) >= 2:
            (m1, e1), (m2, e2) = (hull[-2]["macs"], hull[-2]["error"]), (hull[-1]["macs"], hull[-1]["error"])
            # slope (error gained per MAC saved) must increase along the hull
            if (e2 - e1) * (m2 - p["macs"]) >= (p["error"] - e2) * (m1 - m2):
                hull.pop()
            else:
                break
        if not hull or p["error"] >= hull[-1]["error"]:
            hull.append(p)
    return hull


def select_ranks(layers, budgets):
    """budgets: {stage prefix ('' = all layers): max MACs}. Greedy on the convex hulls: smallest error increase per
    MAC saved first, until every budget is met. Returns {conv name: chosen candidate}."""
    hulls = {n: lower_hull(v["candidates"]) for n, v in layers.items()}
    position = {n: 0 for n in layers}
    for prefix, budget in budgets.items():
        names = [n for n in layers if n.startswith(prefix)]
        while sum(hulls[n][position[n]]["macs"] for n in names) > budget:
            moves = [((hulls[n][position[n] + 1]["error"] - hulls[n][position[n]]["error"])
                      / (hulls[n][position[n]]["macs"] - hulls[n][position[n] + 1]["macs"]), n)
                     for n in names if position[n] + 1 < len(hulls[n])]
            if not moves:
                raise CheckFailed(f"budget {budget:,} MACs for '{prefix or 'all'}' cannot be met")
            position[min(moves)[1]] += 1
    return {n: hulls[n][position[n]] for n in layers}


# ── 5. Rebuild ───────────────────────────────────────────────────────────────

def rebuild(model, layers, chosen, calib_fit, cfg, device):
    """Copy of model with each chosen layer replaced by its refitted pair (fitted again on the fitting part)."""
    model = copy.deepcopy(model).to(device).eval()
    original = copy.deepcopy(model)
    n_fit = int(len(calib_fit) * cfg["calibration"]["fit_fraction"])
    for name, choice in chosen.items():
        if choice["rank"] is None:
            continue
        conv = sl.get_module(original, name)
        xs, ys = layer_io(original, name, calib_fit[:n_fit])
        cov = torch.zeros(conv.in_channels * 3, conv.in_channels * 3, dtype=torch.float64, device=device)
        count = 0
        for x in xs:
            for i in range(0, len(x), cfg["chunk"]):
                u = sl.vertical_patches(x[i:i + cfg["chunk"]].to(device).float(), conv).double()
                cov += u @ u.T
                count += u.shape[1]
        sl.set_module(model, name, fit_rank(conv, choice["rank"], cov / count, xs, ys, cfg["ridge"], device,
                                            cfg["chunk"]))
    return model


def macs_params(model):
    macs, params = tp.utils.count_ops_and_params(copy.deepcopy(model).cpu().eval(), EXAMPLE)
    return int(macs), int(params)


def save_pt(model, path):
    model = copy.deepcopy(model).cpu().eval()
    torch.save(model, path)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        if not torch.equal(torch.load(path, map_location="cpu", weights_only=False).eval()(x), model(x)):
            raise CheckFailed(f"{path.name}: reloaded whole model differs")


def save_model(model, models_dir, stem):
    save_pt(model, models_dir / f"{stem}.pt")
    model = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        traced = torch.jit.trace(model, EXAMPLE)
        traced.save(str(models_dir / f"{stem}.ts"))
        x = torch.randn(2, 3, 224, 224)
        if (torch.jit.load(str(models_dir / f"{stem}.ts"))(x) - model(x)).abs().max() > 1e-4:
            raise CheckFailed(f"{stem}: TorchScript differs")


@torch.no_grad()
def fused_difference(model, images):
    model = copy.deepcopy(model).cpu().eval()
    reference = model(images)
    fused = sl.fuse_decomposed(copy.deepcopy(model))
    fused.fuse_model()
    return float((torch.jit.trace(fused, EXAMPLE)(images) - reference).abs().max())


def recalibrated(model, batches):
    previous = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    try:
        a = bs.recalibrate_bn(copy.deepcopy(model), batches)
        b = bs.recalibrate_bn(copy.deepcopy(model), batches)
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = previous
    if any(not torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict()):
        raise CheckFailed("BN recalibration is not reproducible")
    return a


# ── 7. Diagnostics ───────────────────────────────────────────────────────────

def layer_sensitivity(fp32, svd_model, chosen, batches, criterion):
    """Each chosen layer alone in the FP32 model (+ BN recalibration), scored on the train calibration subset."""
    reference = bs.subset_scores(bs.recalibrate_bn(copy.deepcopy(fp32), batches), batches, criterion)
    rows = []
    for name, choice in chosen.items():
        if choice["rank"] is None:
            continue
        single = copy.deepcopy(fp32)
        sl.set_module(single, name, copy.deepcopy(sl.get_module(svd_model, name)))
        s = bs.subset_scores(bs.recalibrate_bn(single, batches), batches, criterion)
        rows.append({"layer": name, "rank": choice["rank"], "error": choice["error"],
                     "loss_increase": s["loss"] - reference["loss"],
                     "accuracy_drop_pts": (reference["accuracy"] - s["accuracy"]) * 100,
                     "f1_macro_drop_pts": (reference["f1_macro"] - s["f1_macro"]) * 100})
    return pd.DataFrame(rows).sort_values("loss_increase", ascending=False), reference


# ── Run ──────────────────────────────────────────────────────────────────────

def budgets_for(layers, target, stage_targets):
    if stage_targets:
        return {f"layer{i + 1}.": sum(v["original_macs"] for n, v in layers.items() if n.startswith(f"layer{i + 1}."))
                / t for i, t in enumerate(stage_targets)}
    return {"": sum(v["original_macs"] for v in layers.values()) / target}


def run(target, seed, ctx):
    cfg, out_root, models_dir = ctx["cfg"], ctx["results"], ctx["models"]
    name = run_name(target, seed) + (ctx["suffix"] or "")
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    logfile = out / "run.log"
    logfile.write_text("")
    device, layers, fp32 = ctx["device"], ctx["layers"], ctx["fp32"]
    y, batches, fp32_pred, mel, images = ctx["val"]

    budgets = budgets_for(layers, target, ctx["stage_targets"])
    chosen = select_ranks(layers, budgets)
    conv_macs0 = sum(v["original_macs"] for v in layers.values())
    conv_macs1 = sum(c["macs"] for c in chosen.values())
    raw = rebuild(fp32, layers, chosen, ctx["calib"], cfg, device)
    macs0, p0 = macs_params(fp32)
    macs1, p1 = macs_params(raw)
    if abs((macs0 - macs1) - (conv_macs0 - conv_macs1)) > 0.001 * macs0:
        raise CheckFailed(f"MAC reduction {macs0 - macs1:,} differs from the analytic {conv_macs0 - conv_macs1:,}")
    with torch.no_grad():
        if tuple(raw(EXAMPLE.to(device)).shape) != (1, sp.NUM_CLASSES):
            raise CheckFailed("output shape after decomposition")
    log(f"{name}: target {target}x on the block 3x3 convs -> achieved {conv_macs0 / conv_macs1:.3f}x "
        f"({conv_macs0 / 1e9:.3f} -> {conv_macs1 / 1e9:.3f} GMACs); whole model GMACs {macs0 / 1e9:.3f} -> "
        f"{macs1 / 1e9:.3f} ({macs0 / macs1:.3f}x), params {p0:,} -> {p1:,}", logfile)

    ranks = {}
    for n, v in layers.items():
        c = chosen[n]
        conv = sl.get_module(fp32, n)
        ranks[n] = {
            "decomposed": c["rank"] is not None, "rank": c["rank"], "full_rank": v["full_rank"],
            "original_shape": list(conv.weight.shape), "stride": v["stride"], "input_hw": v["input_hw"],
            "output_hw": v["output_hw"],
            "decomposed_shapes": None if c["rank"] is None else
            {"vertical": [c["rank"], v["in_channels"], 3, 1], "horizontal": [v["out_channels"], c["rank"], 1, 3]},
            "macs_original": v["original_macs"], "macs_chosen": c["macs"],
            "reconstruction_error": c["error"], "reconstruction_error_plain_svd": c.get("error_plain_svd", 0.0),
            "candidates": v["candidates"]}
        log(f"  {n}: {'rank ' + str(c['rank']) if c['rank'] else 'kept'} of {v['full_rank']}, MACs "
            f"{v['original_macs'] / 1e6:.0f}M -> {c['macs'] / 1e6:.0f}M, error {c['error']:.4f}", logfile)
    (out / "svd_ranks.json").write_text(json.dumps(
        {"run": name, "target": target, "stage_targets": ctx["stage_targets"], "budgets_macs": budgets,
         "achieved_ratio_block_convs": conv_macs0 / conv_macs1, "layers": ranks}, indent=2, default=float))

    recal = recalibrated(raw, ctx["calib"])
    save_pt(raw, models_dir / f"{name}_raw.pt")
    save_pt(recal, models_dir / f"{name}_recal.pt")
    sp.set_seed(seed)
    train_loader, _, _ = build_dataloaders(ctx["config"])
    criterion = nn.CrossEntropyLoss(weight=compute_class_weights(train_loader, sp.NUM_CLASSES, device))
    cpu_criterion = nn.CrossEntropyLoss(weight=criterion.weight.cpu())
    stage = {s: sp.metrics(sp.predict(m.to(device), batches, device), y, fp32_pred, mel, cpu_criterion)
             for s, m in (("raw", raw), ("recal", recal))}
    for s, m in stage.items():
        log(f"{name} {s}: val F1 {m['f1_macro']:.4f}, acc {m['accuracy']:.4f}, bal acc {m['balanced_accuracy']:.4f}, "
            f"mel {m['melanoma_recall']:.4f}", logfile)

    sens, ref = layer_sensitivity(fp32.to(device), raw, chosen, ctx["calib"], criterion)
    sens.to_csv(out / "layer_sensitivity.csv", index=False)
    log(f"{name}: costliest layers alone (train subset, full model loss {ref['loss']:.3f}): " + ", ".join(
        f"{r.layer} {r.loss_increase:+.3f} (F1 {-r.f1_macro_drop_pts:+.1f})" for r in sens.head(4).itertuples()),
        logfile)

    # ── fine-tuning (filter/prune.py recipe) ──
    epochs = cfg["fine_tuning"]["epochs"]
    model = copy.deepcopy(recal).to(device)
    sp.set_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["fine_tuning"]["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = [{"epoch": 0, "lr": None, "train_loss": None, **{f"val_{k}": v for k, v in stage["recal"].items()}}]
    best = None
    for epoch in range(1, epochs + 1):
        t0, lr = time.time(), optimizer.param_groups[0]["lr"]
        loss = sp.train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        m = sp.metrics(sp.predict(model, batches, device), y, fp32_pred, mel, cpu_criterion)
        history.append({"epoch": epoch, "lr": lr, "train_loss": loss, **{f"val_{k}": v for k, v in m.items()},
                        "seconds": time.time() - t0})
        log(f"{name} epoch {epoch}: loss {loss:.4f}, val loss {m['val_loss']:.4f}, F1 {m['f1_macro']:.4f}, "
            f"bal acc {m['balanced_accuracy']:.4f}, mel {m['melanoma_recall']:.4f}", logfile)
        if best is None or m["f1_macro"] > best[1]["f1_macro"]:
            best = (epoch, m, copy.deepcopy(model).cpu())
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)

    last = {k[4:]: v for k, v in history[-1].items() if k.startswith("val_")}
    diffs = {"raw": fused_difference(raw, images), "recal": fused_difference(recal, images),
             "selected": fused_difference(best[2], images), f"epoch{epochs}": fused_difference(model, images)}
    if max(diffs.values()) > 1e-3:
        raise CheckFailed(f"fused + TorchScript differs from the unfused model by {max(diffs.values()):.2e}")
    save_model(best[2], models_dir, f"{name}_selected")
    save_model(model, models_dir, f"{name}_epoch{epochs}")
    pd.DataFrame([{"run": name, "stage": s, **v} for s, v in
                  (("raw", stage["raw"]), ("bn_recalibrated", stage["recal"]),
                   (f"selected_epoch{best[0]}", best[1]), (f"epoch{epochs}", last))]).to_csv(out / "metrics.csv",
                                                                                              index=False)
    summary = {"run": name, "target": target, "seed": seed, "stage_targets": ctx["stage_targets"],
               "achieved_ratio_block_convs": conv_macs0 / conv_macs1, "block_conv_gmacs": [conv_macs0 / 1e9,
                                                                                          conv_macs1 / 1e9],
               "gmacs_before": macs0 / 1e9, "gmacs_after": macs1 / 1e9, "params_before": p0, "params_after": p1,
               "layers_decomposed": sum(c["rank"] is not None for c in chosen.values()),
               "raw": stage["raw"], "recal": stage["recal"], "selected_epoch": best[0], "selected": best[1],
               f"epoch{epochs}": last, "fused_vs_unfused_max_abs_logit_difference": diffs,
               "files": {s: rel(models_dir / f"{name}_{s}.pt")
                         for s in ("raw", "recal", "selected", f"epoch{epochs}")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (out / "config.json").write_text(json.dumps(
        {**ctx["settings"], "target": target, "seed": seed, "stage_targets": ctx["stage_targets"],
         "chosen_ranks": {n: chosen[n]["rank"] for n in chosen}}, indent=2, default=float))
    log(f"{name}: selected epoch {best[0]} (val F1 {best[1]['f1_macro']:.4f}), epoch {epochs} F1 "
        f"{last['f1_macro']:.4f}; fused difference {max(diffs.values()):.1e}; saved", logfile)


def main(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    models_dir, results = Path(args.out_dir) / "models", Path(args.out_dir) / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    if args.checkpoint:
        sp.CHECKPOINT = Path(args.checkpoint).resolve()
    baseline = load_baseline(args.baseline_results, args.baseline_confusion)
    (results / "baseline_reference.json").write_text(json.dumps(baseline, indent=2, default=float))
    log(f"baseline read from {baseline['source']}: macro F1 {baseline['overall']['f1_macro']:.4f}, "
        f"{baseline['efficiency']['gmacs']:.3f} GMACs, {baseline['efficiency']['latency_median_ms_1t']:.2f} ms")
    device = torch.device(args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    log(f"device {device}" + (f", {torch.get_num_threads()} threads" if device.type == "cpu" else ""))
    hashes = {str(p): sp.sha256(p) for p in [sp.CHECKPOINT, *sp.PROTECTED[1:]]}
    config = load_config(sp.CONFIG)
    if args.data_root:
        root = Path(args.data_root).resolve()
        config.data_dir, config.metadata_csv = str(root), str(root / Path(config.metadata_csv).name)

    _, val_loader, class_to_idx = build_dataloaders(config)
    classes = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    batches = list(val_loader)
    y = torch.cat([labels for _, labels in batches]).numpy()
    fp32 = sp.load_fp32().to(device)
    logits = sp.predict(fp32, batches, device)
    mel = classes.index(sp.MELANOMA)
    fp32_metrics = sp.metrics(logits, y, logits.argmax(1).numpy(), mel)
    saved = json.loads(FP32_REFERENCE.read_text())
    if abs(fp32_metrics["accuracy"] - saved["accuracy"]) * len(y) > 2:
        raise CheckFailed("the FP32 checkpoint does not reproduce its saved validation result")

    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    subset, alloc = bs.stratified_subset(cfg["calibration"]["seed"], cfg["calibration"]["images"],
                                         cfg["calibration"]["min_per_class"])
    if (cfg["calibration"]["seed"], cfg["calibration"]["images"], cfg["calibration"]["min_per_class"]) == (42, 2000, 50) \
            and SUBSET_REFERENCE.exists() and \
            subset["image_id"].tolist() != pd.read_csv(SUBSET_REFERENCE)["image_id"].tolist():
        raise CheckFailed("calibration subset differs from the block-ranking subset")
    subset.to_csv(results / "calibration_subset.csv", index=False)
    calib, leakage = bs.load_subset(config, subset, device)
    log(f"calibration: {len(subset)} train images { {k: int(v) for k, v in alloc.items()} }, leakage check {leakage}")

    layers_file = results / "layer_candidates.json"
    if layers_file.exists() and not args.recompute_candidates:
        layers = json.loads(layers_file.read_text())
        log(f"per-layer candidates read from {layers_file.name}")
    else:
        layers = layer_candidates(fp32, calib, cfg, device, results / "candidates.log")
        layers_file.write_text(json.dumps(layers, indent=2, default=float))
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, False

    settings = {"checkpoint": rel(sp.CHECKPOINT), "config": sp.CONFIG, "svd_config": cfg,
                "model": "torchvision.models.quantization.resnet18(weights=None, quantize=False, num_classes=7)",
                "decomposed": "the 16 3x3 convs of the BasicBlocks; stem, 1x1 downsample convs and fc untouched",
                "calibration_leakage_check": leakage, "calibration_per_class": {k: int(v) for k, v in alloc.items()},
                "baseline": baseline["source"], "torch": torch.__version__,
                "torch_pruning": version("torch-pruning"), "device": torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU, {torch.get_num_threads()} threads",
                "sha256_protected": hashes}
    ctx = {"cfg": cfg, "results": results, "models": models_dir, "device": device, "layers": layers, "fp32": fp32,
           "val": (y, batches, logits.argmax(1).numpy(), mel, torch.cat([x for x, _ in calib[:2]]).cpu()),
           "calib": calib, "config": config, "settings": settings, "stage_targets": args.stage_targets,
           "suffix": args.suffix}
    for seed in args.seeds:
        for target in args.targets:
            run(target, seed, ctx)
    if {str(p): sp.sha256(p) for p in [sp.CHECKPOINT, *sp.PROTECTED[1:]]} != hashes:
        raise CheckFailed("the checkpoint, split or config changed during the run")
    log("protected files unchanged")


# ── Report (after evaluate.py) ───────────────────────────────────────────────

def report(args):
    results = Path(args.out_dir) / "results"
    base = json.loads((results / "baseline_reference.json").read_text())
    # evaluation/ (seed 42, every target) and evaluation_seeds/ (other seeds): one evaluate.py session each, with its
    # own FP32 row, so each model is compared with the FP32 timed in its own session
    perf_parts, eff_parts, where, fp32_ms = [], [], {}, {}
    for folder in (results / "evaluation", results / "evaluation_seeds"):
        if not (folder / "comparison").exists():
            continue
        p_ = pd.read_csv(folder / "comparison/performance/table_validation.csv").set_index("model")
        e_ = pd.read_csv(folder / "comparison/efficiency/table_validation.csv").set_index("model")
        for m in p_.index.drop("fp32", errors="ignore"):
            where[m], fp32_ms[m] = folder, float(e_.loc["fp32", "latency_median_ms_1t"])
        perf_parts.append(p_.drop("fp32", errors="ignore"))
        eff_parts.append(e_.drop("fp32", errors="ignore"))
    perf, eff = pd.concat(perf_parts), pd.concat(eff_parts)
    metrics = ["accuracy", "balanced_accuracy", "f1_macro", "auc_macro", "melanoma_recall", "specificity_macro"]
    summary_rows = []
    for run_dir in sorted(p for p in results.glob("svd*_seed*") if (p / "summary.json").exists()):
        name = run_dir.name
        if name not in perf.index:
            continue
        s = json.loads((run_dir / "summary.json").read_text())
        per_class = {stage: pd.read_csv(where[m] / m / "performance/per_class_validation.csv").set_index("class")
                     for stage, m in (("post_svd", f"{name}_recal"), ("post_finetune", name)) if m in where}
        final = {
            "run": name, "target": s["target"], "achieved_ratio_block_convs": s["achieved_ratio_block_convs"],
            "gmacs": s["gmacs_after"], "params": s["params_after"], "selected_epoch": s["selected_epoch"],
            "baseline": {**{k: base["overall"][k] for k in metrics}, "latency_ms_1t":
                         base["efficiency"]["latency_median_ms_1t"], "gmacs": base["efficiency"]["gmacs"],
                         "params": base["efficiency"]["params"], "size_mb": base["efficiency"]["size_mb"]},
            "post_svd_raw_gpu": {k: s["raw"][k] for k in metrics},
            "post_svd": {k: float(perf.loc[f"{name}_recal", k]) for k in metrics} if f"{name}_recal" in perf.index
            else None,
            "post_finetune": {**{k: float(perf.loc[name, k]) for k in metrics},
                              **{f"{k}_ci": [float(perf.loc[name, f"{k}_ci_low"]), float(perf.loc[name, f"{k}_ci_high"])]
                                 for k in metrics},
                              "f1_macro_change_vs_fp32": float(perf.loc[name, "f1_macro_change_vs_fp32"]),
                              "f1_macro_paired_bootstrap_p": float(perf.loc[name, "f1_macro_paired_bootstrap_p"])},
            "efficiency": {k: float(eff.loc[name, k]) for k in
                           ("size_mb", "params", "latency_median_ms_1t", "latency_median_ms_4t",
                            "speedup_vs_fp32_1t", "speedup_vs_fp32_4t")},
            "fp32_latency_this_session_ms_1t": fp32_ms[name],
            "evaluation_folder": rel(where[name]),
            "per_class": {stage: t[["recall", "specificity", "f1"]].to_dict(orient="index")
                          for stage, t in per_class.items()},
        }
        (run_dir / "final_metrics.json").write_text(json.dumps(final, indent=2, default=float))
        sens = pd.read_csv(run_dir / "layer_sensitivity.csv")
        b, ps, pf = final["baseline"], final["post_svd"] or {}, final["post_finetune"]
        lines = [f"# {name}: spatial SVD, target {s['target']}x on the block 3x3 convs", "",
                 f"Achieved {s['achieved_ratio_block_convs']:.2f}x on the 16 block convs; whole model "
                 f"{b['gmacs']:.2f} -> {s['gmacs_after']:.2f} GMACs, {b['params'] / 1e6:.2f} M -> "
                 f"{s['params_after'] / 1e6:.2f} M parameters. Selected epoch {s['selected_epoch']}.", "",
                 "| Metric (validation, %) | Baseline FP32 | Post-SVD (BN recalibrated) | Post-fine-tune |",
                 "|---|---|---|---|"]
        for k in metrics:
            lines.append(f"| {k} | {b[k] * 100:.2f} | {ps.get(k, float('nan')) * 100:.2f} | {pf[k] * 100:.2f} |")
        e = final["efficiency"]
        lines += [f"| latency, 1 thread (ms) | {b['latency_ms_1t']:.2f} (FP32 this session: "
                  f"{final['fp32_latency_this_session_ms_1t']:.2f}) | same as post-fine-tune | "
                  f"{e['latency_median_ms_1t']:.2f} ({e['speedup_vs_fp32_1t']:.2f}x) |",
                  f"| size (MB) | {b['size_mb']:.1f} | | {e['size_mb']:.1f} |", "",
                  f"Macro F1 change vs FP32 after fine-tuning: {pf['f1_macro_change_vs_fp32'] * 100:+.2f} points "
                  f"(paired bootstrap p = {pf['f1_macro_paired_bootstrap_p']:.3f}). Right after SVD, before BatchNorm "
                  f"recalibration (GPU validation): macro F1 {final['post_svd_raw_gpu']['f1_macro'] * 100:.2f}.", "",
                  "Layers that cost most when decomposed alone (train calibration subset, BN recalibrated):", "",
                  "| Layer | Rank | Reconstruction error | Loss increase | Macro F1 drop (pts) |", "|---|---|---|---|---|"]
        lines += [f"| {r.layer} | {r.rank} | {r.error:.4f} | {r.loss_increase:+.3f} | {r.f1_macro_drop_pts:+.1f} |"
                  for r in sens.head(5).itertuples()]
        (run_dir / "comparison.md").write_text("\n".join(lines) + "\n")
        summary_rows.append({"run": name, "target": s["target"], "achieved": s["achieved_ratio_block_convs"],
                             "gmacs": s["gmacs_after"], "f1_post_svd": ps.get("f1_macro", np.nan),
                             "f1_finetuned": pf["f1_macro"], "delta": pf["f1_macro_change_vs_fp32"],
                             "p": pf["f1_macro_paired_bootstrap_p"], "mel": pf["melanoma_recall"],
                             "latency": e["latency_median_ms_1t"], "speedup": e["speedup_vs_fp32_1t"],
                             "worst_layer": sens.iloc[0]["layer"] if len(sens) else ""})
    table = pd.DataFrame(summary_rows)
    lines = ["# Spatial SVD: all targets (validation)", "",
             f"Baseline FP32 (read from {base['source']}): macro F1 {base['overall']['f1_macro'] * 100:.2f}, "
             f"{base['efficiency']['gmacs']:.2f} GMACs, {base['efficiency']['latency_median_ms_1t']:.2f} ms (1 thread).",
             "", "| Run | Target | Achieved (block convs) | GMACs | Macro F1 post-SVD | Macro F1 fine-tuned | Change vs FP32 "
             "(p) | Melanoma recall | Latency 1t (ms) | Speed-up | Costliest layer |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r.run} | {r.target}x | {r.achieved:.2f}x | {r.gmacs:.2f} | {r.f1_post_svd * 100:.2f} | "
              f"{r.f1_finetuned * 100:.2f} | {r.delta * 100:+.2f} ({r.p:.3f}) | {r.mel * 100:.1f} | {r.latency:.2f} | "
              f"{r.speedup:.2f}x | {r.worst_layer} |" for r in table.itertuples()]
    seeds = table.groupby("target").filter(lambda g: len(g) > 1)
    if len(seeds):
        lines += ["", "Targets run with several seeds (fine-tuning seed; same calibration subset and ranks): "
                  "mean [min-max]", "",
                  "| Target | Seeds | Macro F1 fine-tuned | Change vs FP32 | Melanoma recall | Speed-up, 1 thread |",
                  "|---|---|---|---|---|---|"]
        for target, g in seeds.groupby("target"):
            span = lambda c, f=100: f"{g[c].mean() * f:.2f} [{g[c].min() * f:.2f}-{g[c].max() * f:.2f}]"
            lines.append(f"| {target}x | {len(g)} | {span('f1_finetuned')} | {g['delta'].mean() * 100:+.2f} "
                         f"(p {g['p'].min():.3f}-{g['p'].max():.3f}) | {span('mel')} | {span('speedup', 1)}x |")
    (results / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", help="FP32 state dict (default: the fine-tuned baseline)")
    parser.add_argument("--data-root", help="HAM10000 folder (default: the config's data_dir)")
    parser.add_argument("--baseline-results", default=str(ROOT / "quantization/ptq/results/evaluation"),
                        help="evaluate.py folder holding fp32/ (read only)")
    parser.add_argument("--baseline-confusion",
                        default=str(ROOT / "quantization/ptq/static/results/confusion_matrix_FP32.csv"))
    parser.add_argument("--targets", type=float, nargs="+", default=[1.5],
                        help="MAC reduction of the 16 block 3x3 convs, e.g. 1.25 1.5 2 3")
    parser.add_argument("--stage-targets", type=float, nargs=4, metavar=("L1", "L2", "L3", "L4"),
                        help="one target per stage instead of one global budget")
    parser.add_argument("--suffix", default="", help="appended to the run name (e.g. _stage)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out-dir", default=str(HERE))
    parser.add_argument("--recompute-candidates", action="store_true")
    parser.add_argument("--device", default="auto", help="cuda, cpu or auto")
    parser.add_argument("--threads", type=int, default=16, help="CPU threads when --device cpu")
    parser.add_argument("--report", action="store_true", help="write final_metrics.json / comparison.md only")
    a = parser.parse_args()
    try:
        report(a) if a.report else main(a)
    except CheckFailed as error:
        sys.exit(f"CHECK FAILED, stopping: {error}")
