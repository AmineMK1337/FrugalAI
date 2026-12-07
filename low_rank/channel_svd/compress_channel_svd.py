"""Data-optimized channel-wise SVD of the fine-tuned ResNet-18 (FP32), per-layer rank selection, BatchNorm
recalibration and fine-tuning. One run per MAC target; seed 42. The third low-rank method, next to spatial SVD
(low_rank/spatial_svd/) and Tucker-2 (low_rank/tucker2/), with the same layers, data, rank selection and fine-tuning.

What is decomposed: the 16 3x3 convolutions inside the BasicBlocks (layer<i>.<j>.conv1/conv2), as for the other two
methods. The 7x7 stem, the 1x1 downsample shortcuts and fc are never touched. Each decomposed conv W (N out, C in)
becomes nn.Sequential of two convs, no nonlinearity between them:
    3x3 conv  C -> r   (stride and padding of the original), weight P^T W
    1x1 conv  r -> N   weight P (N x r), the original bias (none in ResNet-18)
i.e. W is replaced by P P^T W: the N output channels are approximated in an r-dimensional subspace (Zhang et al., 2016,
"Accelerating very deep convolutional networks", linear case). Its BatchNorm, ReLU and the rest are unchanged.
Spatial SVD instead splits the 3x3 kernel into 3x1 + 1x3; Tucker-2 also compresses the C input channels (1x1, 3x3,
1x1). Channel SVD is Tucker-2 with the input channels left uncompressed: one fewer conv per layer.

Data-optimized factors. With u the 3x3 input patch (C*9 values) at one position and y = W u the N outputs, the best
rank-r replacement W' of W for the outputs, min E||W u - W' u||^2 subject to rank(W') <= r, is W' = P P^T W with P the
top-r eigenvectors of E[y y^T] (reduced-rank regression). So P is the PCA of the original conv's outputs on the
calibration images; it is the optimum for the data, and a least-squares refit of the 1x1 conv (as done for spatial
SVD and Tucker-2) would return P itself, so there is none. At full rank (r = N) P P^T = I and the pair is exact.

Pipeline, for a target t (MACs of the 16 block convs divided by t):
  1. Calibration: the 2,000 stratified TRAIN images of spatial SVD and Tucker-2 (seed 42, checked image by image against
     low_rank/spatial_svd/results/calibration_subset.csv); first 3/4 fit, last 1/4 held out. Validation and test are
     never used for it.
  2. Per layer, on the outputs of the ORIGINAL model: E[y y^T] (fitting part) and its eigenvectors; for each candidate
     rank, the relative output error ||y_hat - y||^2 / ||y||^2 on the held-out part (and the error of the plain SVD of
     the weight, no data, for comparison). Candidate ranks: multiples of 8 while the pair costs fewer MACs than the
     original conv, plus "not decomposed" (error 0, original cost).
  3. Rank selection: low_rank/spatial_svd's greedy walk on each layer's (MACs, error) lower convex hull under one MAC
     budget for the 16 block convs (cs.select_ranks).
  4. Rebuild, BatchNorm recalibration on the 2,000 calibration images (cs.recalibrated), MAC and shape checks.
  5. Fine-tuning from recal: the recipe of every other method (class-weighted cross-entropy, strong augmentation, Adam,
     batch 32, lr 1e-4, CosineAnnealingLR(T_max=10), 10 epochs); the epoch with the best VALIDATION macro F1 is kept.
     The test split is never loaded.
  6. Diagnostics: each layer decomposed alone (train calibration subset, BN recalibrated), as for spatial SVD.

Checks (the run stops on failure): FP32 checkpoint reproduces its saved validation result; calibration subset equals
that of spatial SVD; full-rank decomposition exact; output shape (1, 7); MACs of the rebuilt model equal the analytic
count (torch_pruning); recalibration reproducible; fused (BN folded into the 1x1 conv) + TorchScript logits within 1e-3
of the unfused model; reloaded .pt / .ts equal the saved model; protected files (checkpoint, split, config) unchanged.

Writes, for run csvd<100*t>_seed42 (e.g. csvd200_seed42 for 2x):
  low_rank/channel_svd/models/<run>_{raw,recal}.pt, <run>_{selected,epoch10}.{pt,ts}   (not in git)
  low_rank/channel_svd/results/
      layer_candidates.json, candidates.log, calibration_subset.csv, baseline_reference.json
      <run>/{config.json, svd_ranks.json, metrics.csv, training_history.csv, layer_sensitivity.csv, summary.json, run.log}

Usage:
  python low_rank/channel_svd/compress_channel_svd.py --targets 1.25 1.5 2 3
  python evaluation/evaluate.py --models fp32 csvd125_seed42_recal csvd125_seed42 ... \
      --results-dir low_rank/channel_svd/results/evaluation
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SVD = ROOT / "low_rank" / "spatial_svd"
TUCKER = ROOT / "low_rank" / "tucker2"
sys.path[:0] = [str(SVD), str(TUCKER)]
import compress_spatial_svd as cs  # noqa: E402  (loads block_scoring / filter/prune.py, as the SVD script does)
from time_probe import fuse  # noqa: E402  (BN folded into the last conv of each factorized chain, then fuse_model)

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402

from ham10000.data import build_dataloaders, compute_class_weights  # noqa: E402
from ham10000.utils import load_config  # noqa: E402

sl, bs, sp = cs.sl, cs.bs, cs.sp
log, CheckFailed = sp.log, sp.CheckFailed
EXAMPLE = cs.EXAMPLE
RANK_STEP = 8


def run_name(target, seed):
    return f"csvd{round(target * 100)}_seed{seed}"


# ── Decomposition ────────────────────────────────────────────────────────────

def channel_macs(conv, rank, h_in, w_in):
    """MACs of the 3x3 (C -> r) + 1x1 (r -> N) pair, both at the output resolution."""
    h, w = sl.conv_geometry(conv, h_in, w_in)
    k = conv.kernel_size[0]
    return (rank * conv.in_channels * k * k + conv.out_channels * rank) * h * w


def candidate_ranks(conv, h, w):
    original = sl.original_macs(conv, h, w)
    return [r for r in range(RANK_STEP, conv.out_channels + 1, RANK_STEP) if channel_macs(conv, r, h, w) < original]


def build_pair(conv, p):
    """nn.Sequential(3x3 C -> r with weight P^T W, 1x1 r -> N with weight P); P (N, r)."""
    if conv.groups != 1 or conv.dilation != (1, 1):
        raise ValueError(f"unsupported conv {conv}")
    n, r = p.shape
    w = conv.weight.data.double()
    first = nn.Conv2d(conv.in_channels, r, conv.kernel_size, stride=conv.stride, padding=conv.padding, bias=False)
    second = nn.Conv2d(r, n, 1, bias=conv.bias is not None)
    device, dtype = conv.weight.device, conv.weight.dtype
    first.weight.data.copy_(torch.einsum("nr,nchw->rchw", p.to(w.device), w).to(device, dtype))
    second.weight.data.copy_(p.reshape(n, r, 1, 1).to(device, dtype))
    if conv.bias is not None:
        second.bias.data.copy_(conv.bias.data)
    return nn.Sequential(first, second).to(device)


@torch.no_grad()
def output_moment(ys, device, chunk):
    """E[y y^T] over the pixels of the conv outputs (bias removed: none in ResNet-18), float64."""
    total, count = None, 0
    for y in ys:
        for i in range(0, len(y), chunk):
            v = y[i:i + chunk].to(device).double()
            v = v.transpose(0, 1).reshape(v.shape[1], -1)
            total = v @ v.T if total is None else total + v @ v.T
            count += v.shape[1]
    return total / count


def data_basis(conv, ys_fit, device, chunk):
    """Eigenvectors of E[y y^T], largest eigenvalue first: (N, N), float64."""
    if conv.bias is not None:
        raise CheckFailed("convs with a bias are not handled (none in ResNet-18)")
    _, vecs = torch.linalg.eigh(output_moment(ys_fit, device, chunk))
    return vecs.flip(1)


def weight_basis(conv):
    """Left singular vectors of the weight matrix W (N, C*9), no data: the plain SVD, for comparison only."""
    u, _, _ = torch.linalg.svd(conv.weight.data.double().reshape(conv.out_channels, -1), full_matrices=False)
    return u


def layer_candidates(model, calib, cfg, device, logfile):
    """{conv name: {shape info, candidates [(rank, macs, error, error_plain_svd)]}} on the original model."""
    sizes = cs.input_resolutions(model)
    n_fit = int(len(calib) * cfg["calibration"]["fit_fraction"])
    out = {}
    for name in sl.BLOCK_CONVS:
        t0 = time.time()
        conv = sl.get_module(model, name)
        h, w = sizes[name]
        xs, ys = cs.layer_io(model, name, calib)
        xs_held, ys_held = xs[n_fit:], ys[n_fit:]
        basis, plain = data_basis(conv, ys[:n_fit], device, cfg["chunk"]), weight_basis(conv).to(device)
        original = sl.original_macs(conv, h, w)
        rows = [{"rank": None, "macs": original, "error": 0.0, "error_plain_svd": 0.0}]
        for r in candidate_ranks(conv, h, w):
            rows.append({"rank": r, "macs": channel_macs(conv, r, h, w),
                         "error": cs.relative_error(build_pair(conv, basis[:, :r]), xs_held, ys_held, device,
                                                    cfg["chunk"]),
                         "error_plain_svd": cs.relative_error(build_pair(conv, plain[:, :r]), xs_held, ys_held, device,
                                                              cfg["chunk"])})
        full = build_pair(conv, basis)  # full rank: P P^T = I, exact
        x0 = xs_held[0][:2].to(device).float()
        tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False  # TF32 (~1e-3 precision) would hide the exactness being checked
        with torch.no_grad():
            exact = float((full(x0) - conv(x0)).abs().max() / conv(x0).abs().max())
        torch.backends.cudnn.allow_tf32 = tf32
        if exact > 1e-4:
            raise CheckFailed(f"{name}: full-rank decomposition not exact ({exact:.2e})")
        out[name] = {"in_channels": conv.in_channels, "out_channels": conv.out_channels, "stride": conv.stride[0],
                     "input_hw": [h, w], "output_hw": list(sl.conv_geometry(conv, h, w)),
                     "full_rank": conv.out_channels, "original_macs": original,
                     "full_rank_relative_max_difference": exact, "candidates": rows}
        best = rows[1:]
        log(f"{name}: {conv.in_channels}->{conv.out_channels} s{conv.stride[0]} {h}x{w}, {len(best)} ranks "
            f"{best[0]['rank']}..{best[-1]['rank']}, error {best[0]['error']:.3f}..{best[-1]['error']:.4f} "
            f"(plain SVD {best[0]['error_plain_svd']:.3f}..{best[-1]['error_plain_svd']:.4f}), "
            f"full-rank check {exact:.1e}, {time.time() - t0:.0f}s", logfile)
        del xs, ys
    return out


def rebuild(fp32, chosen, calib, cfg, device):
    """Copy of fp32 with each chosen layer replaced by its pair (basis from the fitting part, as for the candidates)."""
    model = copy.deepcopy(fp32).to(device).eval()
    n_fit = int(len(calib) * cfg["calibration"]["fit_fraction"])
    for name, choice in chosen.items():
        if choice["rank"] is None:
            continue
        conv = sl.get_module(fp32, name)
        _, ys = cs.layer_io(fp32, name, calib[:n_fit])
        sl.set_module(model, name, build_pair(conv, data_basis(conv, ys, device, cfg["chunk"])[:, :choice["rank"]]))
    return model


@torch.no_grad()
def fused_difference(model, images):
    model = copy.deepcopy(model).cpu().eval()
    reference = model(images)
    return float((torch.jit.trace(fuse(copy.deepcopy(model)), EXAMPLE)(images) - reference).abs().max())


def save_model(model, models_dir, stem):
    """Whole module (.pt, reload checked) and its unfused TorchScript (.ts, checked)."""
    cs.save_pt(model, models_dir / f"{stem}.pt")
    model = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        torch.jit.trace(model, EXAMPLE).save(str(models_dir / f"{stem}.ts"))
        x = torch.randn(2, 3, 224, 224)
        if (torch.jit.load(str(models_dir / f"{stem}.ts"))(x) - model(x)).abs().max() > 1e-4:
            raise CheckFailed(f"{stem}: TorchScript differs")


# ── Run ──────────────────────────────────────────────────────────────────────

def run(target, seed, ctx):
    cfg, models_dir, device, layers, fp32 = ctx["cfg"], ctx["models"], ctx["device"], ctx["layers"], ctx["fp32"]
    name = run_name(target, seed)
    out = ctx["results"] / name
    out.mkdir(parents=True, exist_ok=True)
    logfile = out / "run.log"
    logfile.write_text("")
    y, batches, fp32_pred, mel, images = ctx["val"]

    budgets = cs.budgets_for(layers, target, None)
    chosen = cs.select_ranks(layers, budgets)
    conv_macs0 = sum(v["original_macs"] for v in layers.values())
    conv_macs1 = sum(c["macs"] for c in chosen.values())
    raw = rebuild(fp32, chosen, ctx["calib"], cfg, device)
    macs0, p0 = cs.macs_params(fp32)
    macs1, p1 = cs.macs_params(raw)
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
        ranks[n] = {
            "decomposed": c["rank"] is not None, "rank": c["rank"], "full_rank": v["full_rank"],
            "original_shape": list(sl.get_module(fp32, n).weight.shape), "stride": v["stride"],
            "input_hw": v["input_hw"], "output_hw": v["output_hw"],
            "decomposed_shapes": None if c["rank"] is None else
            {"3x3": [c["rank"], v["in_channels"], 3, 3], "1x1": [v["out_channels"], c["rank"], 1, 1]},
            "macs_original": v["original_macs"], "macs_chosen": c["macs"], "reconstruction_error": c["error"],
            "reconstruction_error_plain_svd": c.get("error_plain_svd", 0.0), "candidates": v["candidates"]}
        log(f"  {n}: {'rank ' + str(c['rank']) if c['rank'] else 'kept'} of {v['full_rank']}, MACs "
            f"{v['original_macs'] / 1e6:.0f}M -> {c['macs'] / 1e6:.0f}M, error {c['error']:.4f}", logfile)
    (out / "svd_ranks.json").write_text(json.dumps(
        {"run": name, "target": target, "budgets_macs": budgets, "achieved_ratio_block_convs": conv_macs0 / conv_macs1,
         "layers": ranks}, indent=2, default=float))

    recal = cs.recalibrated(raw, ctx["calib"])
    cs.save_pt(raw, models_dir / f"{name}_raw.pt")
    cs.save_pt(recal, models_dir / f"{name}_recal.pt")
    sp.set_seed(seed)
    train_loader, _, _ = build_dataloaders(ctx["config"])
    criterion = nn.CrossEntropyLoss(weight=compute_class_weights(train_loader, sp.NUM_CLASSES, device))
    cpu_criterion = nn.CrossEntropyLoss(weight=criterion.weight.cpu())
    stage = {s: sp.metrics(sp.predict(m.to(device), batches, device), y, fp32_pred, mel, cpu_criterion)
             for s, m in (("raw", raw), ("recal", recal))}
    for s, m in stage.items():
        log(f"{name} {s}: val F1 {m['f1_macro']:.4f}, acc {m['accuracy']:.4f}, bal acc {m['balanced_accuracy']:.4f}, "
            f"mel {m['melanoma_recall']:.4f}", logfile)

    sens, ref = cs.layer_sensitivity(fp32.to(device), raw, chosen, ctx["calib"], criterion)
    sens.to_csv(out / "layer_sensitivity.csv", index=False)
    log(f"{name}: costliest layers alone (train subset, full model loss {ref['loss']:.3f}): " + ", ".join(
        f"{r.layer} {r.loss_increase:+.3f} (F1 {-r.f1_macro_drop_pts:+.1f})" for r in sens.head(4).itertuples()),
        logfile)

    # ── fine-tuning (the recipe of compress_spatial_svd.py / finetune_tucker2.py) ──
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
            f"bal acc {m['balanced_accuracy']:.4f}, mel {m['melanoma_recall']:.4f} ({time.time() - t0:.0f} s)",
            logfile)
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
    (out / "summary.json").write_text(json.dumps(
        {"run": name, "target": target, "seed": seed, "achieved_ratio_block_convs": conv_macs0 / conv_macs1,
         "block_conv_gmacs": [conv_macs0 / 1e9, conv_macs1 / 1e9], "gmacs_before": macs0 / 1e9,
         "gmacs_after": macs1 / 1e9, "params_before": p0, "params_after": p1,
         "layers_decomposed": sum(c["rank"] is not None for c in chosen.values()),
         "raw": stage["raw"], "recal": stage["recal"], "selected_epoch": best[0], "selected": best[1],
         f"epoch{epochs}": last, "fused_vs_unfused_max_abs_logit_difference": diffs,
         "files": {s: cs.rel(models_dir / f"{name}_{s}.pt") for s in ("raw", "recal", "selected", f"epoch{epochs}")}},
        indent=2, default=float))
    (out / "config.json").write_text(json.dumps(
        {**ctx["settings"], "target": target, "seed": seed, "chosen_ranks": {n: chosen[n]["rank"] for n in chosen}},
        indent=2, default=float))
    log(f"{name}: selected epoch {best[0]} (val F1 {best[1]['f1_macro']:.4f}), epoch {epochs} F1 "
        f"{last['f1_macro']:.4f}; fused difference {max(diffs.values()):.1e}; saved", logfile)


def main(args):
    cfg = yaml.safe_load((SVD / "svd_config.yaml").read_text())  # same hyperparameters as spatial SVD
    models_dir, results = HERE / "models", HERE / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    baseline = cs.load_baseline(ROOT / "quantization/ptq/results/evaluation",
                                ROOT / "quantization/ptq/static/results/confusion_matrix_FP32.csv")
    (results / "baseline_reference.json").write_text(json.dumps(baseline, indent=2, default=float))
    device = torch.device(args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    log(f"device {device}; baseline macro F1 {baseline['overall']['f1_macro']:.4f}")
    hashes = {str(p): sp.sha256(p) for p in [sp.CHECKPOINT, *sp.PROTECTED[1:]]}
    config = load_config(sp.CONFIG)
    _, val_loader, class_to_idx = build_dataloaders(config)  # validation only; no test loader exists here
    classes = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    batches = list(val_loader)
    y = torch.cat([labels for _, labels in batches]).numpy()
    fp32 = sp.load_fp32().to(device)
    logits = sp.predict(fp32, batches, device)
    mel = classes.index(sp.MELANOMA)
    fp32_metrics = sp.metrics(logits, y, logits.argmax(1).numpy(), mel)
    if abs(fp32_metrics["accuracy"] - json.loads(cs.FP32_REFERENCE.read_text())["accuracy"]) * len(y) > 2:
        raise CheckFailed("the FP32 checkpoint does not reproduce its saved validation result")

    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    c = cfg["calibration"]
    subset, alloc = bs.stratified_subset(c["seed"], c["images"], c["min_per_class"])
    if subset["image_id"].tolist() != pd.read_csv(SVD / "results" / "calibration_subset.csv")["image_id"].tolist():
        raise CheckFailed("calibration subset differs from the one of spatial SVD")
    subset.to_csv(results / "calibration_subset.csv", index=False)
    calib, leakage = bs.load_subset(config, subset, device)
    log(f"calibration: {len(subset)} train images (same subset as spatial SVD), leakage check {leakage}")

    layers_file = results / "layer_candidates.json"
    if layers_file.exists() and not args.recompute_candidates:
        layers = json.loads(layers_file.read_text())
        log(f"per-layer candidates read from {layers_file.name}")
    else:
        layers = layer_candidates(fp32, calib, cfg, device, results / "candidates.log")
        layers_file.write_text(json.dumps(layers, indent=2, default=float))
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, False

    settings = {"method": "channel-wise SVD (W -> P P^T W, P = top eigenvectors of E[y y^T] on the calibration images)",
                "checkpoint": cs.rel(sp.CHECKPOINT), "config": sp.CONFIG, "svd_config": cfg, "rank_step": RANK_STEP,
                "model": "torchvision.models.quantization.resnet18(weights=None, quantize=False, num_classes=7)",
                "decomposed": "the 16 3x3 convs of the BasicBlocks; stem, 1x1 downsample convs and fc untouched",
                "calibration_leakage_check": leakage, "calibration_per_class": {k: int(v) for k, v in alloc.items()},
                "baseline": baseline["source"], "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU", "sha256_protected": hashes}
    ctx = {"cfg": cfg, "results": results, "models": models_dir, "device": device, "layers": layers, "fp32": fp32,
           "val": (y, batches, logits.argmax(1).numpy(), mel, torch.cat([x for x, _ in calib[:2]]).cpu()),
           "calib": calib, "config": config, "settings": settings}
    for seed in args.seeds:
        for target in args.targets:
            run(target, seed, ctx)
    if {str(p): sp.sha256(p) for p in [sp.CHECKPOINT, *sp.PROTECTED[1:]]} != hashes:
        raise CheckFailed("the checkpoint, split or config changed during the run")
    log("protected files unchanged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--targets", type=float, nargs="+", default=[1.25, 1.5, 2.0, 3.0],
                        help="MAC reduction of the 16 block 3x3 convs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--recompute-candidates", action="store_true")
    parser.add_argument("--device", default="auto", help="cuda, cpu or auto")
    a = parser.parse_args()
    try:
        main(a)
    except CheckFailed as error:
        sys.exit(f"CHECK FAILED, stopping: {error}")
