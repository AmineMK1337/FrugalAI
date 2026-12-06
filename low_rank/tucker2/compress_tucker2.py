"""Tucker-2 accuracy probe of the fine-tuned ResNet-18 (FP32): factorize, recalibrate BatchNorm, evaluate on
validation; NO fine-tuning. Decides whether Tucker-2 is worth training, against spatial SVD at the same stages.

Tucker-2 (Kim et al., 2016) of a 3x3 conv W (N out, C in), no nonlinearity in between:
    1x1 conv C -> R1      (input factor)
    3x3 conv R1 -> R2     (core; stride and padding of the original)
    1x1 conv R2 -> N      (output factor; the original bias, none in ResNet-18)
Applied to the same 16 3x3 convs of the BasicBlocks as spatial SVD; stem, 1x1 shortcuts and fc untouched.

Data-aware fit, the counterpart of low_rank/spatial_svd's whitened SVD + least-squares refit (same data):
  1. Input factor. With x the C input channels at one pixel and S = E[x x^T] = L L^T (fitting images), the output error
     of replacing x by A B x (B: R1 x C, A: C x R1) is ||W1^T (I - A B) L||, W1 = mode-C unfolding of W (C x N*9),
     if the 9 taps are treated as independent (the simplification of the whitened SVD). Its minimum is the rank-R1 SVD
     of W1^T L = U s V^T: B = V_r^T L^T (the first 1x1 conv), A = L^-T V_r, folded into the 3x3 conv: W' = W x_C A^T.
  2. Output factor. On the fitting images, the outputs of the 3x3 conv W' (N channels) have second moment
     E[y' y'^T]; its top R2 eigenvectors Q (N x R2) give the core Q^T W' (R2 outputs) and the output conv Q.
  3. Least-squares refit of the output 1x1 conv on the TRUE outputs of the original conv (ridge, as for SVD).
  Error of a candidate: ||y_hat - y||^2 / ||y||^2 on the held-out quarter of the calibration set (as for SVD).
Ranks: R1 = rho*C, R2 = rho*N rounded to multiples of 8, rho = k/48, while the factorized conv costs fewer MACs than
the original; per-layer choice by low_rank/spatial_svd's greedy walk on the (MACs, error) lower convex hulls under
the MAC budget of the 16 block convs (targets 2x and 3x by default).

Data: calibration = the 2,000 stratified TRAIN images of spatial SVD (seed 42, first 3/4 fit, last 1/4 held out);
validation = metrics only. The test split is never loaded.

Writes low_rank/tucker2/results/probe/{layer_candidates.json, ranks_<run>.json, probe.csv, probe.md, run.log} and
models/tucker<100t>_seed42_{raw,recal}.pt (gitignored). Compared with results/svd<100t>_seed42/metrics.csv of spatial SVD.

Usage: python low_rank/tucker2/compress_tucker2.py [--targets 2 3] [--device cuda|cpu]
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
sys.path.insert(0, str(SVD))
import compress_spatial_svd as cs  # noqa: E402  (loads block_scoring / filter/prune.py, as the SVD script does)

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402

from ham10000.data import build_dataloaders  # noqa: E402
from ham10000.utils import load_config  # noqa: E402

sl, bs, sp = cs.sl, cs.bs, cs.sp
log, CheckFailed = sp.log, sp.CheckFailed
OUT = HERE / "results" / "probe"
MODELS = HERE / "models"
EPS = 1e-5


def round8(x):
    return max(8, int(round(x / 8)) * 8)


def tucker_macs(c, n, r1, r2, h_in, w_in, stride):
    h_out, w_out = (h_in + 2 - 3) // stride + 1, (w_in + 2 - 3) // stride + 1
    return h_in * w_in * c * r1 + h_out * w_out * (9 * r1 * r2 + r2 * n)


def candidates(conv, h, w):
    c, n, s = conv.in_channels, conv.out_channels, conv.stride[0]
    original = sl.original_macs(conv, h, w)
    out = []
    for k in range(1, 49):
        r1, r2 = min(c, round8(k / 48 * c)), min(n, round8(k / 48 * n))
        if (r1, r2) not in out and tucker_macs(c, n, r1, r2, h, w, s) < original:
            out.append((r1, r2))
    return out


def build_triple(conv, b, core, q):
    """nn.Sequential(1x1 C->R1, 3x3 R1->R2, 1x1 R2->N) with the given weights."""
    c, n = conv.in_channels, conv.out_channels
    r1, r2 = b.shape[0], core.shape[0]
    first = nn.Conv2d(c, r1, 1, bias=False)
    middle = nn.Conv2d(r1, r2, 3, stride=conv.stride, padding=conv.padding, bias=False)
    last = nn.Conv2d(r2, n, 1, bias=conv.bias is not None)
    device, dtype = conv.weight.device, conv.weight.dtype
    first.weight.data.copy_(b.reshape(r1, c, 1, 1).to(device, dtype))
    middle.weight.data.copy_(core.to(device, dtype))
    last.weight.data.copy_(q.reshape(n, r2, 1, 1).to(device, dtype))
    if conv.bias is not None:
        last.bias.data.copy_(conv.bias.data)
    return nn.Sequential(first, middle, last).to(device)


@torch.no_grad()
def channel_moment(tensors, device, chunk, fn=None):
    """E[v v^T] over pixels of (B, C, H, W) tensors (optionally after fn), float64."""
    total, count = None, 0
    for t in tensors:
        for i in range(0, len(t), chunk):
            v = t[i:i + chunk].to(device).float()
            if fn is not None:
                v = fn(v)
            v = v.transpose(0, 1).reshape(v.shape[1], -1).double()
            total = v @ v.T if total is None else total + v @ v.T
            count += v.shape[1]
    return total / count


@torch.no_grad()
def fit_tucker(conv, r1, r2, s_in, xs_fit, ys_fit, ridge, device, chunk):
    """Data-aware Tucker-2 factors (steps 1-3 of the docstring)."""
    w = conv.weight.data.double().to(device)  # (N, C, 3, 3)
    n, c = w.shape[:2]
    s_in = s_in + EPS * s_in.diagonal().mean() * torch.eye(c, dtype=s_in.dtype, device=device)
    lower = torch.linalg.cholesky(s_in)
    w1 = w.permute(1, 0, 2, 3).reshape(c, -1)  # (C, N*9)
    _, _, vh = torch.linalg.svd(w1.T @ lower, full_matrices=False)
    v = vh[:r1].T  # (C, R1)
    b = (lower @ v).T  # (R1, C): B = V^T L^T
    a = torch.linalg.solve_triangular(lower.T, v, upper=True)  # (C, R1): A = L^-T V
    w_in = torch.einsum("ncij,cr->nrij", w, a)  # 3x3 conv R1 -> N

    def projected_conv(x):
        return F.conv2d(F.conv2d(x.double(), b[:, :, None, None]), w_in, stride=conv.stride, padding=conv.padding)

    s_out = channel_moment(xs_fit, device, chunk, projected_conv)
    _, vecs = torch.linalg.eigh(s_out)
    q = vecs[:, -r2:].flip(1)  # (N, R2), top eigenvectors
    core = torch.einsum("nm,nrij->mrij", q, w_in)  # (R2, R1, 3, 3)
    triple = build_triple(conv, b.float(), core.float(), q.float())
    # 3. least-squares refit of the output 1x1 conv on the true outputs
    tt = torch.zeros(r2, r2, dtype=torch.float64, device=device)
    yt = torch.zeros(n, r2, dtype=torch.float64, device=device)
    for x, y in zip(xs_fit, ys_fit):
        for i in range(0, len(x), chunk):
            t = triple[1](triple[0](x[i:i + chunk].to(device).float())).double()
            t = t.transpose(0, 1).reshape(r2, -1)
            target = y[i:i + chunk].to(device).double().transpose(0, 1).reshape(n, -1)
            if conv.bias is not None:
                target = target - conv.bias.double()[:, None]
            tt += t @ t.T
            yt += target @ t.T
    tt += ridge * tt.diagonal().mean() * torch.eye(r2, dtype=tt.dtype, device=device)
    triple[2].weight.data.copy_(torch.linalg.solve(tt, yt.T).T.reshape(n, r2, 1, 1).float())
    return triple


def layer_candidates(model, calib, cfg, device, logfile):
    sizes = cs.input_resolutions(model)
    n_fit = int(len(calib) * cfg["calibration"]["fit_fraction"])
    out = {}
    for name in sl.BLOCK_CONVS:
        t0 = time.time()
        conv = sl.get_module(model, name)
        h, w = sizes[name]
        xs, ys = cs.layer_io(model, name, calib)
        xs_fit, ys_fit, xs_held, ys_held = xs[:n_fit], ys[:n_fit], xs[n_fit:], ys[n_fit:]
        s_in = channel_moment(xs_fit, device, cfg["chunk"])
        original = sl.original_macs(conv, h, w)
        rows = [{"rank": None, "macs": original, "error": 0.0}]
        for r1, r2 in candidates(conv, h, w):
            triple = fit_tucker(conv, r1, r2, s_in, xs_fit, ys_fit, cfg["ridge"], device, cfg["chunk"])
            rows.append({"rank": [r1, r2], "macs": tucker_macs(conv.in_channels, conv.out_channels, r1, r2, h, w,
                                                                conv.stride[0]),
                         "error": cs.relative_error(triple, xs_held, ys_held, device, cfg["chunk"])})
        # exactness at full rank
        full = fit_tucker(conv, conv.in_channels, conv.out_channels, s_in, xs_fit, ys_fit, 0.0, device, cfg["chunk"])
        x0 = xs_held[0][:2].to(device).float()
        exact = float((full(x0) - conv(x0)).abs().max() / conv(x0).abs().max())
        if exact > 1e-3:
            raise CheckFailed(f"{name}: full-rank Tucker-2 not exact ({exact:.2e})")
        out[name] = {"in_channels": conv.in_channels, "out_channels": conv.out_channels, "stride": conv.stride[0],
                     "input_hw": [h, w], "original_macs": original, "full_rank_relative_max_difference": exact,
                     "candidates": rows}
        best = rows[1:]
        log(f"{name}: {conv.in_channels}->{conv.out_channels} s{conv.stride[0]} {h}x{w}, {len(best)} rank pairs "
            f"{best[0]['rank']}..{best[-1]['rank']}, error {best[0]['error']:.3f}..{best[-1]['error']:.4f}, "
            f"full-rank check {exact:.1e}, {time.time() - t0:.0f}s", logfile)
        del xs, ys
    return out


def rebuild(fp32, layers, chosen, calib, cfg, device):
    model = copy.deepcopy(fp32).to(device).eval()
    n_fit = int(len(calib) * cfg["calibration"]["fit_fraction"])
    for name, choice in chosen.items():
        if choice["rank"] is None:
            continue
        conv = sl.get_module(fp32, name)
        xs, ys = cs.layer_io(fp32, name, calib[:n_fit])
        s_in = channel_moment(xs, device, cfg["chunk"])
        sl.set_module(model, name, fit_tucker(conv, *choice["rank"], s_in, xs, ys, cfg["ridge"], device,
                                              cfg["chunk"]))
    return model


def main(args):
    cfg = yaml.safe_load((SVD / "svd_config.yaml").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    logfile = OUT / "run.log"
    device = torch.device(args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    log(f"device {device}", logfile)
    hashes = {str(p): sp.sha256(p) for p in [sp.CHECKPOINT, *sp.PROTECTED[1:]]}
    config = load_config(sp.CONFIG)
    _, val_loader, class_to_idx = build_dataloaders(config)  # validation only; no test loader exists here
    classes = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    batches = list(val_loader)
    y = torch.cat([labels for _, labels in batches]).numpy()
    fp32 = sp.load_fp32().to(device)
    logits = sp.predict(fp32, batches, device)
    mel = classes.index(sp.MELANOMA)
    fp32_pred = logits.argmax(1).numpy()
    base = sp.metrics(logits, y, fp32_pred, mel)
    log(f"FP32 validation macro F1 {base['f1_macro']:.4f}", logfile)

    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    c = cfg["calibration"]
    subset, _ = bs.stratified_subset(c["seed"], c["images"], c["min_per_class"])
    if subset["image_id"].tolist() != pd.read_csv(SVD / "results" / "calibration_subset.csv")["image_id"].tolist():
        raise CheckFailed("calibration subset differs from the one of spatial SVD")
    calib, leakage = bs.load_subset(config, subset, device)
    log(f"calibration: {len(subset)} train images (same subset as spatial SVD), leakage check {leakage}", logfile)

    cand_file = OUT / "layer_candidates.json"
    if cand_file.exists() and not args.recompute:
        layers = json.loads(cand_file.read_text())
        log("per-layer candidates read from layer_candidates.json", logfile)
    else:
        layers = layer_candidates(fp32, calib, cfg, device, logfile)
        cand_file.write_text(json.dumps(layers, indent=2, default=float))

    rows = [{"method": "FP32 baseline", "target": 1.0, "stage": "-", **base}]
    for target in args.targets:
        name = f"tucker{round(target * 100)}_seed42"
        budgets = cs.budgets_for(layers, target, None)
        chosen = cs.select_ranks(layers, budgets)
        before = sum(v["original_macs"] for v in layers.values())
        after = sum(ch["macs"] for ch in chosen.values())
        raw = rebuild(fp32, layers, chosen, calib, cfg, device)
        macs0, p0 = cs.macs_params(fp32)
        macs1, p1 = cs.macs_params(raw)
        if abs((macs0 - macs1) - (before - after)) > 0.001 * macs0:
            raise CheckFailed(f"MAC reduction {macs0 - macs1:,} differs from the analytic {before - after:,}")
        recal = cs.recalibrated(raw, calib)
        torch.save(raw.cpu(), MODELS / f"{name}_raw.pt")
        torch.save(recal.cpu(), MODELS / f"{name}_recal.pt")
        (OUT / f"ranks_{name}.json").write_text(json.dumps(
            {"target": target, "achieved_ratio_block_convs": before / after, "params": [p0, p1],
             "layers": {n: {"rank": ch["rank"], "macs": ch["macs"], "error": ch["error"]}
                        for n, ch in chosen.items()}}, indent=2, default=float))
        log(f"{name}: {before / after:.3f}x fewer MACs in the block convs, params {p0:,} -> {p1:,}; "
            + ", ".join(f"{n.replace('layer', 'L')} {ch['rank'] or 'kept'}" for n, ch in chosen.items()), logfile)
        svd = pd.read_csv(SVD / "results" / f"svd{round(target * 100)}_seed42" / "metrics.csv").set_index("stage")
        for stage, model, svd_stage in (("raw", raw, "raw"), ("BN recalibrated", recal, "bn_recalibrated")):
            m = sp.metrics(sp.predict(model.to(device), batches, device), y, fp32_pred, mel)
            rows.append({"method": "Tucker-2", "target": target, "stage": stage, **m,
                         "params_m": p1 / 1e6, "layers_factorized": sum(ch["rank"] is not None for ch in chosen.values())})
            rows.append({"method": "spatial SVD", "target": target, "stage": stage,
                         **{k: svd.loc[svd_stage, k] for k in m if k in svd.columns}})
            log(f"{name} {stage}: macro F1 {m['f1_macro']:.4f} (spatial SVD {svd.loc[svd_stage, 'f1_macro']:.4f}), "
                f"bal acc {m['balanced_accuracy']:.4f}, acc {m['accuracy']:.4f}", logfile)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "probe.csv", index=False)
    keys = [("f1_macro", "Macro F1"), ("balanced_accuracy", "Bal. acc."), ("accuracy", "Accuracy"),
            ("melanoma_recall", "Melanoma recall")]
    md = ["# Tucker-2 vs spatial SVD before fine-tuning (validation, 1,532 images)", "",
          "Same 16 block convs, same calibration images, same per-layer rank selection and BN recalibration; no "
          "fine-tuning. Spatial SVD numbers: low_rank/spatial_svd/results/svd<t>_seed42/metrics.csv.", "",
          "| Method | Fewer MACs | Stage | " + " | ".join(h for _, h in keys) + " |",
          "|---|---|---|" + "---|" * len(keys)]
    for r in table.itertuples():
        md.append(f"| {r.method} | {r.target:g}× | {r.stage} | "
                  + " | ".join(f"{getattr(r, k) * 100:.2f}" for k, _ in keys) + " |")
    (OUT / "probe.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if {str(p): sp.sha256(p) for p in [sp.CHECKPOINT, *sp.PROTECTED[1:]]} != hashes:
        raise CheckFailed("the checkpoint, split or config changed during the run")
    log("protected files unchanged", logfile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--targets", type=float, nargs="+", default=[2.0, 3.0])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--recompute", action="store_true")
    main(parser.parse_args())
