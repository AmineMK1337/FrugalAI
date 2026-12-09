"""CP decomposition of the fine-tuned ResNet-18 (FP32): CP-ALS fit + least-squares refit, per-layer rank selection,
BatchNorm recalibration and fine-tuning. One run per MAC target; seed 42. The fourth low-rank method, next to spatial
SVD, Tucker-2 and channel SVD, with the same layers, calibration images, rank selection and fine-tuning recipe. Its CPU
speed was checked first with random weights (speed_check_cp.py, results/speed_check.md).

What is decomposed: the 16 3x3 convolutions inside the BasicBlocks (layer<i>.<j>.conv1/conv2). The 7x7 stem, the 1x1
downsample shortcuts and fc are never touched. A conv W (N out, C in, 3x3) becomes, with rank R and no nonlinearity
in between (Lebedev et al., 2015):
    1x1 conv            C -> R            weight B^T          (B: C x R)
    3x1 depthwise conv  R channels        weight U^T          (U: 3 x R), stride (s, 1), padding (1, 0)
    1x3 depthwise conv  R channels        weight V^T          (V: 3 x R), stride (1, s), padding (0, 1)
    1x1 conv            R -> N            weight A            (A: N x R), the original bias (none in ResNet-18)
which computes the conv with W_hat[n, c, i, j] = sum_r A[n, r] B[c, r] U[i, r] V[j, r]: a rank-R CP model of W.
Its BatchNorm, ReLU and the rest are unchanged.

Fit, per layer and candidate rank:
  1. CP-ALS on the weight tensor (float64, GPU): A, B, U, V updated in turn by least squares (ridge 1e-9 x trace of
     the Gram matrix), at most 200 sweeps, stop when the relative weight error changes by < 1e-7; initialisation: the
     leading singular vectors of each mode unfolding, completed by random columns (fixed seed) when R exceeds the mode
     size. Deterministic, so the rebuild gives the same factors as the candidate search.
  2. Data-aware refit, as for spatial SVD and Tucker-2: the last 1x1 conv (A) refitted by ridge least squares (1e-4 x
     mean diagonal) on the real outputs of the original conv, fitting part of the calibration images.
  Error of a candidate: ||y_hat - y||^2 / ||y||^2 on the held-out part (and the relative weight error of the ALS fit).
  Candidate ranks: steps of max(8, R_break / 32) rounded to 8, up to R_break, the rank at which the four convs cost as
  much as the original conv; plus "not decomposed". CP has no exact full rank, so the exactness check is structural: the
  4-conv chain equals a plain conv with W_hat (TF32 off).

Pipeline, for a target t (MACs of the 16 block convs divided by t), the rest as in low_rank/channel_svd:
  calibration = the 2,000 stratified TRAIN images of spatial SVD (checked image by image; fit 3/4, held out 1/4);
  rank selection = low_rank/spatial_svd's greedy walk on the (MACs, error) lower convex hulls; rebuild, MAC check
  against torch_pruning, BatchNorm recalibration, 10 epochs of fine-tuning (the recipe of every other method), the epoch
  with the best VALIDATION macro F1 is kept; layer sensitivity on the train subset. The test split is never loaded.

Writes, for run cp<100*t>_seed42 (e.g. cp200_seed42 for 2x):
  low_rank/cp/models/<run>_{raw,recal}.pt, <run>_{selected,epoch10}.{pt,ts}   (not in git)
  low_rank/cp/results/{layer_candidates.json, candidates.log, calibration_subset.csv, baseline_reference.json}
  low_rank/cp/results/<run>/{config.json, cp_ranks.json, metrics.csv, training_history.csv, layer_sensitivity.csv,
                             summary.json, run.log}

Usage:
  python low_rank/cp/compress_cp.py --targets 2 3
  python evaluation/evaluate.py --models fp32 cp200_seed42_recal cp200_seed42 cp300_seed42_recal cp300_seed42 \
      --results-dir low_rank/cp/results/evaluation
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
sys.path[:0] = [str(SVD), str(ROOT / "low_rank" / "tucker2"), str(ROOT / "low_rank" / "channel_svd")]
import compress_spatial_svd as cs  # noqa: E402  (loads block_scoring / filter/prune.py, as the SVD script does)
import compress_channel_svd as ccs  # noqa: E402  (fused_difference, save_model)

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402

from ham10000.data import build_dataloaders, compute_class_weights  # noqa: E402
from ham10000.utils import load_config  # noqa: E402

sl, bs, sp = cs.sl, cs.bs, cs.sp
log, CheckFailed = sp.log, sp.CheckFailed
EXAMPLE = cs.EXAMPLE
ALS_SWEEPS, ALS_TOL, ALS_RIDGE, CANDIDATES = 200, 1e-7, 1e-9, 32


def run_name(target, seed):
    return f"cp{round(target * 100)}_seed{seed}"


# ── CP model of one conv ─────────────────────────────────────────────────────

def cp_macs(conv, rank, h_in, w_in):
    """1x1 at the input resolution, 3x1 depthwise (stride (s, 1)), 1x3 depthwise (stride (1, s)), 1x1 at the output."""
    h_out, w_out = sl.conv_geometry(conv, h_in, w_in)
    return rank * (h_in * w_in * conv.in_channels + 3 * h_out * w_in + 3 * h_out * w_out + h_out * w_out * conv.out_channels)


def break_even(conv, h, w):
    return sl.original_macs(conv, h, w) // cp_macs(conv, 1, h, w)


def candidate_ranks(conv, h, w):
    top = break_even(conv, h, w)
    step = max(8, int(round(top / CANDIDATES / 8)) * 8)
    return [r for r in range(step, top + 1, step) if cp_macs(conv, r, h, w) < sl.original_macs(conv, h, w)]


def _solve(m, gram):
    """m @ gram^-1 (gram symmetric PSD), with a small ridge."""
    ridge = ALS_RIDGE * gram.diagonal().sum()
    return torch.linalg.solve(gram + ridge * torch.eye(len(gram), dtype=gram.dtype, device=gram.device), m.T).T


def _init(unfolding, rank, gen):
    u = torch.linalg.svd(unfolding, full_matrices=False)[0][:, :rank]
    if u.shape[1] < rank:
        extra = torch.randn(len(unfolding), rank - u.shape[1], generator=gen, dtype=u.dtype).to(u.device)
        u = torch.cat([u, extra / extra.norm(dim=0, keepdim=True)], 1)
    return u


@torch.no_grad()
def cp_als(weight, rank, device):
    """Rank-R CP model of W (N, C, 3, 3): factors A (N,R), B (C,R), U (3,R), V (3,R), float64; relative weight error."""
    w = weight.double().to(device)
    n, c, kh, kw = w.shape
    gen = torch.Generator().manual_seed(0)
    a = _init(w.reshape(n, -1), rank, gen)
    b = _init(w.permute(1, 0, 2, 3).reshape(c, -1), rank, gen)
    u = _init(w.permute(2, 0, 1, 3).reshape(kh, -1), rank, gen)
    v = _init(w.permute(3, 0, 1, 2).reshape(kw, -1), rank, gen)
    norm2, previous = float((w ** 2).sum()), None
    for _ in range(ALS_SWEEPS):
        a = _solve(torch.einsum("ncij,cr,ir,jr->nr", w, b, u, v), (b.T @ b) * (u.T @ u) * (v.T @ v))
        b = _solve(torch.einsum("ncij,nr,ir,jr->cr", w, a, u, v), (a.T @ a) * (u.T @ u) * (v.T @ v))
        u = _solve(torch.einsum("ncij,nr,cr,jr->ir", w, a, b, v), (a.T @ a) * (b.T @ b) * (v.T @ v))
        m = torch.einsum("ncij,nr,cr,ir->jr", w, a, b, u)
        v = _solve(m, (a.T @ a) * (b.T @ b) * (u.T @ u))
        # ||W - W_hat||^2 = ||W||^2 - 2 <W, W_hat> + ||W_hat||^2, without forming W_hat (R can exceed 2,000)
        cross = float((m * v).sum())
        model2 = float(((a.T @ a) * (b.T @ b) * (u.T @ u) * (v.T @ v)).sum())
        error = max(norm2 - 2 * cross + model2, 0.0) ** 0.5 / norm2 ** 0.5
        if previous is not None and abs(previous - error) < ALS_TOL:
            break
        previous = error
    return (a, b, u, v), error


def reconstruct(a, b, u, v):
    """W_hat (N, C, 3, 3) = A times the Khatri-Rao product of B, U, V (no N x C x R intermediate)."""
    kr = torch.einsum("cr,ir,jr->cijr", b, u, v).reshape(-1, a.shape[1])
    return (a @ kr.T).reshape(len(a), len(b), len(u), len(v))


def build_chain(conv, factors):
    """nn.Sequential(1x1 C->R, 3x1 depthwise, 1x3 depthwise, 1x1 R->N) with the CP factors."""
    if conv.groups != 1 or conv.dilation != (1, 1) or conv.kernel_size != (3, 3):
        raise ValueError(f"unsupported conv {conv}")
    a, b, u, v = factors
    r, (sh, sw), (ph, pw) = a.shape[1], conv.stride, conv.padding
    chain = nn.Sequential(
        nn.Conv2d(conv.in_channels, r, 1, bias=False),
        nn.Conv2d(r, r, (3, 1), stride=(sh, 1), padding=(ph, 0), groups=r, bias=False),
        nn.Conv2d(r, r, (1, 3), stride=(1, sw), padding=(0, pw), groups=r, bias=False),
        nn.Conv2d(r, conv.out_channels, 1, bias=conv.bias is not None))
    device, dtype = conv.weight.device, conv.weight.dtype
    chain[0].weight.data.copy_(b.T.reshape(r, -1, 1, 1).to(device, dtype))
    chain[1].weight.data.copy_(u.T.reshape(r, 1, 3, 1).to(device, dtype))
    chain[2].weight.data.copy_(v.T.reshape(r, 1, 1, 3).to(device, dtype))
    chain[3].weight.data.copy_(a.reshape(-1, r, 1, 1).to(device, dtype))
    if conv.bias is not None:
        chain[3].bias.data.copy_(conv.bias.data)
    return chain.to(device)


@torch.no_grad()
def refit_last(chain, conv, xs_fit, ys_fit, ridge, device, chunk):
    """Least-squares refit of the last 1x1 conv on the real outputs of the original conv (in place)."""
    r, n = chain[3].in_channels, conv.out_channels
    tt = torch.zeros(r, r, dtype=torch.float64, device=device)
    yt = torch.zeros(n, r, dtype=torch.float64, device=device)
    for x, y in zip(xs_fit, ys_fit):
        for i in range(0, len(x), chunk):
            t = chain[:3](x[i:i + chunk].to(device).float()).double()
            t = t.transpose(0, 1).reshape(r, -1)
            target = y[i:i + chunk].to(device).double().transpose(0, 1).reshape(n, -1)
            if conv.bias is not None:
                target = target - conv.bias.double()[:, None]
            tt += t @ t.T
            yt += target @ t.T
    tt += ridge * tt.diagonal().mean() * torch.eye(r, dtype=tt.dtype, device=device)
    chain[3].weight.data.copy_(torch.linalg.solve(tt, yt.T).T.reshape(n, r, 1, 1).float())
    return chain


def fit_layer(conv, rank, xs_fit, ys_fit, cfg, device):
    factors, weight_error = cp_als(conv.weight.data, rank, device)
    chain = build_chain(conv, factors)
    return refit_last(chain, conv, xs_fit, ys_fit, cfg["ridge"], device, cfg["chunk"]), weight_error, factors


@torch.no_grad()
def structural_difference(chain, factors, conv, x):
    """The chain (before refit) against a plain conv with the reconstructed weight, TF32 off."""
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        reference = F.conv2d(x.double(), reconstruct(*factors), stride=conv.stride, padding=conv.padding)
        return float((chain.double()(x.double()) - reference).abs().max() / reference.abs().max())
    finally:
        torch.backends.cudnn.allow_tf32 = tf32


def layer_candidates(model, calib, cfg, device, logfile):
    """{conv name: {shape info, candidates [(rank, macs, error, weight_error)]}} on the original model."""
    sizes = cs.input_resolutions(model)
    n_fit = int(len(calib) * cfg["calibration"]["fit_fraction"])
    out = {}
    for name in sl.BLOCK_CONVS:
        t0 = time.time()
        conv = sl.get_module(model, name)
        h, w = sizes[name]
        xs, ys = cs.layer_io(model, name, calib)
        xs_fit, ys_fit, xs_held, ys_held = xs[:n_fit], ys[:n_fit], xs[n_fit:], ys[n_fit:]
        original = sl.original_macs(conv, h, w)
        rows = [{"rank": None, "macs": original, "error": 0.0, "weight_error": 0.0}]
        ranks = candidate_ranks(conv, h, w)
        for r in ranks:
            chain, weight_error, factors = fit_layer(conv, r, xs_fit, ys_fit, cfg, device)
            rows.append({"rank": r, "macs": cp_macs(conv, r, h, w), "weight_error": weight_error,
                         "error": cs.relative_error(chain, xs_held, ys_held, device, cfg["chunk"])})
        # structural check on the largest candidate: the 4-conv chain computes the conv with W_hat
        factors, _ = cp_als(conv.weight.data, ranks[-1], device)
        diff = structural_difference(build_chain(conv, factors), factors, conv, xs_held[0][:2].to(device).double())
        if diff > 1e-6:
            raise CheckFailed(f"{name}: CP chain differs from the conv with the CP weight ({diff:.2e})")
        out[name] = {"in_channels": conv.in_channels, "out_channels": conv.out_channels, "stride": conv.stride[0],
                     "input_hw": [h, w], "output_hw": list(sl.conv_geometry(conv, h, w)),
                     "break_even_rank": int(break_even(conv, h, w)), "original_macs": original,
                     "structural_relative_max_difference": diff, "candidates": rows}
        best = rows[1:]
        log(f"{name}: {conv.in_channels}->{conv.out_channels} s{conv.stride[0]} {h}x{w}, {len(best)} ranks "
            f"{best[0]['rank']}..{best[-1]['rank']}, output error {best[0]['error']:.3f}..{best[-1]['error']:.4f}, "
            f"weight error {best[0]['weight_error']:.3f}..{best[-1]['weight_error']:.4f}, structural check {diff:.1e}, "
            f"{time.time() - t0:.0f}s", logfile)
        del xs, ys
    return out


def rebuild(fp32, chosen, calib, cfg, device):
    """Copy of fp32 with each chosen layer replaced by its CP chain (same deterministic fit as the candidates)."""
    model = copy.deepcopy(fp32).to(device).eval()
    n_fit = int(len(calib) * cfg["calibration"]["fit_fraction"])
    for name, choice in chosen.items():
        if choice["rank"] is None:
            continue
        conv = sl.get_module(fp32, name)
        xs, ys = cs.layer_io(fp32, name, calib[:n_fit])
        sl.set_module(model, name, fit_layer(conv, choice["rank"], xs, ys, cfg, device)[0])
    return model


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
        ranks[n] = {"decomposed": c["rank"] is not None, "rank": c["rank"], "break_even_rank": v["break_even_rank"],
                    "original_shape": list(sl.get_module(fp32, n).weight.shape), "stride": v["stride"],
                    "input_hw": v["input_hw"], "output_hw": v["output_hw"],
                    "macs_original": v["original_macs"], "macs_chosen": c["macs"], "reconstruction_error": c["error"],
                    "weight_error": c.get("weight_error", 0.0), "candidates": v["candidates"]}
        log(f"  {n}: {'rank ' + str(c['rank']) if c['rank'] else 'kept'} (break-even {v['break_even_rank']}), MACs "
            f"{v['original_macs'] / 1e6:.0f}M -> {c['macs'] / 1e6:.0f}M, error {c['error']:.4f}", logfile)
    (out / "cp_ranks.json").write_text(json.dumps(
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

    # ── fine-tuning (the recipe of compress_spatial_svd.py / compress_channel_svd.py) ──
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
    diffs = {"raw": ccs.fused_difference(raw, images), "recal": ccs.fused_difference(recal, images),
             "selected": ccs.fused_difference(best[2], images), f"epoch{epochs}": ccs.fused_difference(model, images)}
    if max(diffs.values()) > 1e-3:
        raise CheckFailed(f"fused + TorchScript differs from the unfused model by {max(diffs.values()):.2e}")
    ccs.save_model(best[2], models_dir, f"{name}_selected")
    ccs.save_model(model, models_dir, f"{name}_epoch{epochs}")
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

    settings = {"method": "CP decomposition (Lebedev et al., 2015): CP-ALS on the weight + least-squares refit of the "
                          "last 1x1 conv on the real outputs",
                "als": {"max_sweeps": ALS_SWEEPS, "tolerance": ALS_TOL, "ridge": ALS_RIDGE,
                        "init": "leading singular vectors of each unfolding, random columns (seed 0) beyond"},
                "candidates_per_layer": CANDIDATES,
                "checkpoint": cs.rel(sp.CHECKPOINT), "config": sp.CONFIG, "svd_config": cfg,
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
    parser.add_argument("--targets", type=float, nargs="+", default=[2.0, 3.0],
                        help="MAC reduction of the 16 block 3x3 convs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--recompute-candidates", action="store_true")
    parser.add_argument("--device", default="auto", help="cuda, cpu or auto")
    a = parser.parse_args()
    try:
        main(a)
    except CheckFailed as error:
        sys.exit(f"CHECK FAILED, stopping: {error}")
