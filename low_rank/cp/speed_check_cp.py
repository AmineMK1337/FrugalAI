"""Speed check before implementing CP decomposition: is a CP ResNet-18 faster on this CPU than the three low-rank
methods already done (spatial SVD, channel SVD, Tucker-2) at the same MACs? Speed does not depend on the weight values,
so the factorized models here have RANDOM weights (no accuracy); no training, no data.

CP (Lebedev et al., 2015) of a 3x3 conv C -> N with rank R, four convs, no nonlinearity in between:
    1x1 C -> R,  3x1 depthwise R (stride (s, 1), padding (1, 0)),  1x3 depthwise R (stride (1, s), padding (0, 1)),
    1x1 R -> N.
MACs per layer: H_in*W_in*C*R + R*3*H_out*W_in + R*3*H_out*W_out + H_out*W_out*R*N.
Compared, in the same session:  spatial SVD (3x1 C -> r, 1x3 r -> N),  channel SVD (3x3 C -> r, 1x1 r -> N),
Tucker-2 (1x1 C -> R1, 3x3 R1 -> R2, 1x1 R2 -> N; R1 = rho*C, R2 = rho*N), each with the SAME MAC reduction in every
layer (uniform), ranks rounded to multiples of 8; applied to the 16 block 3x3 convs; stem, 1x1 shortcuts and fc
unchanged. Targets 2x and 3x on the block convs, plus FP32.

Timing = evaluation/evaluate.py's measure() (fused + TorchScript, batch-1 latency: 30 warm-up + 200 runs, median),
in a fresh process per run, 1 and 4 threads, 3 repeats with the models interleaved; energy is skipped
(low_rank/tucker2/speed_check.py, whose helpers are reused).

Writes low_rank/cp/results/speed_check.{csv,md}, speed_check_runs.csv and models/ (TorchScript, random weights;
gitignored).
Usage: CUDA_VISIBLE_DEVICES="" python low_rank/cp/speed_check_cp.py
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "low_rank" / "tucker2"))
import speed_check as sc  # noqa: E402  (helpers of the Tucker-2 speed check: MACs, Tucker ranks, fuse, timing worker)

OUT = HERE / "results"
MODELS = HERE / "models"
TARGETS = (2.0, 3.0)
KINDS = ("svd", "channel_svd", "tucker2", "cp")
LABELS = {"svd": "spatial SVD", "channel_svd": "channel SVD", "tucker2": "Tucker-2", "cp": "CP"}
REPEATS, THREADS = 3, (1, 4)


def cp_macs(c, n, r, h_in, s):
    h_out = h_in // s
    return h_in * h_in * c * r + r * 3 * h_out * h_in + r * 3 * h_out * h_out + h_out * h_out * r * n


def channel_macs(c, n, r, h_in, s):
    return (h_in // s) ** 2 * r * (9 * c + n)


def linear_rank(macs, c, n, h_in, s, target):
    """Rank (multiple of 8) giving original / target MACs, for a MAC count linear in the rank."""
    return sc.round8(sc.original_macs(c, n, h_in, s) / target / macs(c, n, 1, h_in, s))


def factorize(model, kind, target):
    """In place: replace each block 3x3 conv by a random-weight factorized Sequential. Returns (achieved, ranks)."""
    before = after = 0
    ranks = []
    for _, block, attr, h in sc.block_convs(model):
        conv = getattr(block, attr)
        c, n, s = conv.in_channels, conv.out_channels, conv.stride[0]
        before += sc.original_macs(c, n, h, s)
        if kind == "cp":
            r = linear_rank(cp_macs, c, n, h, s, target)
            new = nn.Sequential(nn.Conv2d(c, r, 1, bias=False),
                                nn.Conv2d(r, r, (3, 1), stride=(s, 1), padding=(1, 0), groups=r, bias=False),
                                nn.Conv2d(r, r, (1, 3), stride=(1, s), padding=(0, 1), groups=r, bias=False),
                                nn.Conv2d(r, n, 1, bias=False))
            after += cp_macs(c, n, r, h, s)
        elif kind == "channel_svd":
            r = linear_rank(channel_macs, c, n, h, s, target)
            new = nn.Sequential(nn.Conv2d(c, r, 3, stride=s, padding=1, bias=False), nn.Conv2d(r, n, 1, bias=False))
            after += channel_macs(c, n, r, h, s)
        elif kind == "tucker2":
            r1, r2 = sc.tucker_ranks(c, n, h, s, target)
            r = (r1, r2)
            new = nn.Sequential(nn.Conv2d(c, r1, 1, bias=False),
                                nn.Conv2d(r1, r2, 3, stride=s, padding=1, bias=False),
                                nn.Conv2d(r2, n, 1, bias=False))
            after += sc.tucker_macs(c, n, r1, r2, h, s)
        else:
            r = sc.svd_rank(c, n, h, s, target)
            new = nn.Sequential(nn.Conv2d(c, r, (3, 1), stride=(s, 1), padding=(1, 0), bias=False),
                                nn.Conv2d(r, n, (1, 3), stride=(1, s), padding=(0, 1), bias=False))
            after += sc.svd_macs(c, n, r, h, s)
        ranks.append(r)
        setattr(block, attr, new)
    return before / after, ranks


def build(ev):
    from torchvision.models.quantization import resnet18 as quantizable_resnet18
    import torch_pruning as tp
    MODELS.mkdir(parents=True, exist_ok=True)
    rows, paths = [], {}
    example = torch.zeros(1, 3, 224, 224)

    def save(name, module, kind, target, achieved, ranks):
        macs, params = tp.utils.count_ops_and_params(module, example)
        with torch.no_grad():
            ts = torch.jit.trace(module, example)
        path = MODELS / f"{name}.ts"
        torch.jit.save(ts, path)
        paths[name] = path
        rows.append({"model": name, "kind": kind, "target": target, "achieved_block_convs": achieved,
                     "gmacs_model": macs / 1e9, "params_m": params / 1e6, "ranks": json.dumps(ranks)})

    fp32 = quantizable_resnet18(weights=None, quantize=False, num_classes=7)
    fp32.load_state_dict(ev.fp32_state(), strict=True)
    fp32.eval().fuse_model()
    save("fp32", ev.fuse_sequentials(fp32), "FP32", 1.0, 1.0, [])
    for target in TARGETS:
        for kind in KINDS:
            torch.manual_seed(0)
            model = quantizable_resnet18(weights=None, quantize=False, num_classes=7).eval()
            achieved, ranks = factorize(model, kind, target)
            save(f"{kind}_u{int(target * 100)}", sc.fuse(model), LABELS[kind], target, achieved, ranks)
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
                subprocess.run([sys.executable, str(ROOT / "low_rank/tucker2/speed_check.py"), "--worker", str(path),
                                str(threads), str(workdir), str(out)], check=True)
                r = json.loads(out.read_text())
                rows.append({"model": name, "threads": threads, "repeat": repeat,
                             "latency_median_ms": r["latency_median_ms"], "throughput_img_s": r["throughput_img_s"]})
                print(f"repeat {repeat + 1}/{REPEATS}, {threads} thread(s), {name}: {r['latency_median_ms']:.2f} ms",
                      flush=True)
    return pd.DataFrame(rows)


def main():
    ev = sc.load_evaluate()
    OUT.mkdir(parents=True, exist_ok=True)
    info, paths = build(ev)
    print(info.drop(columns="ranks").to_string(index=False), flush=True)
    runs = time_all(paths)
    runs.to_csv(OUT / "speed_check_runs.csv", index=False)
    med = runs.groupby(["model", "threads"])["latency_median_ms"].median().unstack()
    table = info.set_index("model")
    for t in THREADS:
        table[f"latency_ms_{t}t"] = med[t]
        table[f"speedup_{t}t"] = med.loc["fp32", t] / med[t]
    table.to_csv(OUT / "speed_check.csv")
    lines = ["# CP vs spatial SVD, channel SVD and Tucker-2: CPU speed at equal MACs (random weights)", "",
             "Median of 3 repeats; batch 1; fused + TorchScript; evaluate.py's measure(). Target = MAC reduction of "
             "the 16 block 3x3 convs, the same in every layer (uniform ranks, multiples of 8).", "",
             "| Model | Factorization | MAC reduction (block convs) | GMACs (model) | Params (M) | 1 thread (ms) | "
             "Speed-up | 4 threads (ms) | Speed-up |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r in table.iterrows():
        lines.append(f"| {name} | {r['kind']} | {r['achieved_block_convs']:.2f}x | {r['gmacs_model']:.2f} | "
                     f"{r['params_m']:.2f} | {r['latency_ms_1t']:.2f} | {r['speedup_1t']:.2f}x | "
                     f"{r['latency_ms_4t']:.2f} | {r['speedup_4t']:.2f}x |")
    (OUT / "speed_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
