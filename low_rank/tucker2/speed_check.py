"""Speed check before implementing Tucker-2: is a Tucker-2 ResNet-18 faster on this CPU than spatial SVD at the same
MACs? Speed does not depend on the weight values, so the factorized models here have RANDOM weights (no accuracy).

Tucker-2 (Kim et al., 2016) of a 3x3 conv C -> N:  1x1 C -> R1,  3x3 R1 -> R2 (stride, padding of the original),
1x1 R2 -> N.  Spatial SVD (as in low_rank/spatial_svd):  3x1 C -> r,  1x3 r -> N.
Both are applied to the 16 3x3 convs of the residual blocks, with the SAME MAC reduction in every layer (uniform),
rounded to multiples of 8 channels; stem, 1x1 shortcuts and fc unchanged. Targets 1.5x, 2x, 3x on the block convs.
Also timed: FP32 and the real (fine-tuned, non-uniform ranks) spatial SVD 2x model, as a check against the numbers of
the full evaluation.

Timing = evaluation/evaluate.py's measure() (fused + TorchScript, batch-1 latency: 30 warm-up + 200 runs, median),
in a fresh process per run, 1 and 4 threads, 3 repeats with the models interleaved; energy is skipped. Throughput is
measured on 128 random images (latency is the main number).

Writes low_rank/tucker2/results/speed_check.{csv,md} and models/ (TorchScript, random weights; gitignored).
Usage: CUDA_VISIBLE_DEVICES="" python low_rank/tucker2/speed_check.py
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results"
MODELS = HERE / "models"
TARGETS = (1.5, 2.0, 3.0)
REPEATS, THREADS = 3, (1, 4)


def load_evaluate():
    spec = importlib.util.spec_from_file_location("evaluate", ROOT / "evaluation" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    sys.argv = sys.argv[:1]
    spec.loader.exec_module(module)
    return module


def block_convs(model):
    """(name, conv, h_in) for the 16 block 3x3 convs; h_in = input height (= width)."""
    out, h = [], 56
    for li in range(1, 5):
        layer = getattr(model, f"layer{li}")
        for bi, block in enumerate(layer):
            out.append((f"layer{li}.{bi}.conv1", block, "conv1", h))
            h = h // block.conv1.stride[0]
            out.append((f"layer{li}.{bi}.conv2", block, "conv2", h))
    return out


def round8(x):
    return max(8, int(round(x / 8)) * 8)


def tucker_macs(c, n, r1, r2, h_in, s):
    h_out = h_in // s
    return h_in * h_in * c * r1 + h_out * h_out * (9 * r1 * r2 + r2 * n)


def svd_macs(c, n, r, h_in, s):
    h_out = h_in // s
    return r * c * 3 * h_out * h_in + n * r * 3 * h_out * h_out


def original_macs(c, n, h_in, s):
    return 9 * c * n * (h_in // s) ** 2


def tucker_ranks(c, n, h_in, s, target):
    """R1 = rho*C, R2 = rho*N with rho such that the layer's MACs are original / target (bisection), rounded to 8."""
    goal, lo, hi = original_macs(c, n, h_in, s) / target, 0.0, 1.0
    for _ in range(60):
        rho = (lo + hi) / 2
        lo, hi = (rho, hi) if tucker_macs(c, n, rho * c, rho * n, h_in, s) < goal else (lo, rho)
    return round8(lo * c), round8(lo * n)


def svd_rank(c, n, h_in, s, target):
    goal = original_macs(c, n, h_in, s) / target
    per_rank = svd_macs(c, n, 1, h_in, s)
    return round8(goal / per_rank)


def factorize(model, kind, target):
    """In place: replace each block 3x3 conv by a random-weight Tucker-2 or spatial-SVD Sequential."""
    before = after = 0
    for name, block, attr, h in block_convs(model):
        conv = getattr(block, attr)
        c, n, s = conv.in_channels, conv.out_channels, conv.stride[0]
        before += original_macs(c, n, h, s)
        if kind == "tucker2":
            r1, r2 = tucker_ranks(c, n, h, s, target)
            new = nn.Sequential(nn.Conv2d(c, r1, 1, bias=False),
                                nn.Conv2d(r1, r2, 3, stride=s, padding=1, bias=False),
                                nn.Conv2d(r2, n, 1, bias=False))
            after += tucker_macs(c, n, r1, r2, h, s)
        else:
            r = svd_rank(c, n, h, s, target)
            new = nn.Sequential(nn.Conv2d(c, r, (3, 1), stride=(s, 1), padding=(1, 0), bias=False),
                                nn.Conv2d(r, n, (1, 3), stride=(1, s), padding=(0, 1), bias=False))
            after += svd_macs(c, n, r, h, s)
        setattr(block, attr, new)
    return before / after


def fuse(model):
    """Like svd_layers.fuse_decomposed, for any Sequential of convs: BN folded into the last conv of the chain."""
    model.eval()
    for block in [m for m in model.modules() if hasattr(m, "conv1") and hasattr(m, "bn2")]:
        if not isinstance(block.conv1, nn.Sequential):
            continue
        for conv_name, bn_name in (("conv1", "bn1"), ("conv2", "bn2")):
            seq, bn = getattr(block, conv_name), getattr(block, bn_name)
            setattr(block, conv_name, nn.Sequential(*seq[:-1], fuse_conv_bn_eval(seq[-1], bn)))
            setattr(block, bn_name, nn.Identity())
        if block.downsample is not None:
            block.downsample = nn.Sequential(fuse_conv_bn_eval(block.downsample[0], block.downsample[1]))
        block.fuse_model = lambda *args, **kwargs: None
    model.fuse_model()
    return model


def build(ev):
    from torchvision.models.quantization import resnet18 as quantizable_resnet18
    MODELS.mkdir(parents=True, exist_ok=True)
    rows, paths = [], {}

    def save(name, module, kind, target, achieved):
        with torch.no_grad():
            ts = torch.jit.trace(module, torch.zeros(1, 3, 224, 224))
        path = MODELS / f"{name}.ts"
        torch.jit.save(ts, path)
        paths[name] = path
        params = sum(p.numel() for p in module.parameters())
        rows.append({"model": name, "kind": kind, "target": target, "achieved_block_convs": achieved,
                     "params_m": params / 1e6})

    torch.manual_seed(0)
    fp32 = quantizable_resnet18(weights=None, quantize=False, num_classes=7)
    fp32.load_state_dict(ev.fp32_state(), strict=True)
    fp32.eval().fuse_model()
    save("fp32", ev.fuse_sequentials(fp32), "fp32", 1.0, 1.0)
    real = torch.load(ROOT / "low_rank/spatial_svd/models/svd200_seed42_selected.pt", weights_only=False)
    ev.svd_layers.fuse_decomposed(real.eval())
    real.fuse_model()
    save("svd200_real", real, "spatial SVD, real model (non-uniform ranks)", 2.0, 2.02)
    for kind in ("svd", "tucker2"):
        for target in TARGETS:
            torch.manual_seed(0)
            model = quantizable_resnet18(weights=None, quantize=False, num_classes=7).eval()
            achieved = factorize(model, kind, target)
            label = "spatial SVD, uniform" if kind == "svd" else "Tucker-2, uniform"
            save(f"{kind}_u{int(target * 100)}", fuse(model), label, target, achieved)
    return pd.DataFrame(rows), paths


def time_all(paths):
    workdir = OUT / "work"
    workdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    images = torch.randn(128, 3, 224, 224)
    torch.save(images, workdir / "images.pt")
    torch.save(images[:1].clone(), workdir / "sample.pt")
    rows = []
    for repeat in range(REPEATS):
        for threads in THREADS:
            for name, path in paths.items():
                out = workdir / "result.json"
                subprocess.run([sys.executable, __file__, "--worker", str(path), str(threads), str(workdir), str(out)],
                               check=True)
                r = json.loads(out.read_text())
                rows.append({"model": name, "threads": threads, "repeat": repeat,
                             "latency_median_ms": r["latency_median_ms"], "throughput_img_s": r["throughput_img_s"]})
                print(f"repeat {repeat + 1}/{REPEATS}, {threads} thread(s), {name}: {r['latency_median_ms']:.2f} ms",
                      flush=True)
    return pd.DataFrame(rows)


def worker(path, threads, workdir, out):
    ev = load_evaluate()
    ev.ENERGY_THREADS = -1  # no energy measurement
    result = ev.measure(path, int(threads), workdir, "TUN")
    result.pop("latency_samples_ms")
    Path(out).write_text(json.dumps(result))


def main():
    ev = load_evaluate()
    OUT.mkdir(parents=True, exist_ok=True)
    info, paths = build(ev)
    runs = time_all(paths)
    runs.to_csv(OUT / "speed_check_runs.csv", index=False)
    med = runs.groupby(["model", "threads"])["latency_median_ms"].median().unstack()
    table = info.set_index("model")
    for t in THREADS:
        table[f"latency_ms_{t}t"] = med[t]
        table[f"speedup_{t}t"] = med.loc["fp32", t] / med[t]
    table.to_csv(OUT / "speed_check.csv")
    lines = ["# Tucker-2 vs spatial SVD: CPU speed at equal MACs (random weights)", "",
             "Median of 3 repeats; batch 1; fused + TorchScript; evaluate.py's measure(). Targets = MAC reduction of "
             "the 16 block 3x3 convs, the same in every layer for the uniform models.", "",
             "| Model | Factorization | MAC reduction (block convs) | Params (M) | 1 thread (ms) | Speed-up | "
             "4 threads (ms) | Speed-up |", "|---|---|---|---|---|---|---|---|"]
    for name, r in table.iterrows():
        lines.append(f"| {name} | {r['kind']} | {r['achieved_block_convs']:.2f}x | {r['params_m']:.2f} | "
                     f"{r['latency_ms_1t']:.2f} | {r['speedup_1t']:.2f}x | {r['latency_ms_4t']:.2f} | "
                     f"{r['speedup_4t']:.2f}x |")
    (OUT / "speed_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(*sys.argv[2:6])
    else:
        main()
