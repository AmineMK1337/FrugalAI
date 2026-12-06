"""CPU speed of the probe models (real Tucker-2 ranks, BN recalibrated; speed does not depend on fine-tuning) against
FP32 and the real spatial-SVD models at the same MAC targets. Same timing as speed_check.py / evaluate.py: fused +
TorchScript, batch 1, 30 warm-up + 200 runs, median; fresh process per run; 1 and 4 threads; 3 interleaved repeats.

Writes low_rank/tucker2/results/probe/speed.{csv,md}.
Usage: CUDA_VISIBLE_DEVICES="" python low_rank/tucker2/time_probe.py
"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import speed_check as sc  # noqa: E402

OUT = HERE / "results" / "probe"


def fuse(model):
    """BN folded into the last conv of each factorized chain (blocks where conv1, conv2 or both are factorized);
    untouched blocks and the stem by fuse_model()."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    nn = torch.nn
    model.eval()
    for block in [m for m in model.modules() if hasattr(m, "conv1") and hasattr(m, "bn2")]:
        if not (isinstance(block.conv1, nn.Sequential) or isinstance(block.conv2, nn.Sequential)):
            continue
        for conv_name, bn_name in (("conv1", "bn1"), ("conv2", "bn2")):
            conv, bn = getattr(block, conv_name), getattr(block, bn_name)
            if isinstance(conv, nn.Sequential):
                setattr(block, conv_name, nn.Sequential(*conv[:-1], fuse_conv_bn_eval(conv[-1], bn)))
            else:
                setattr(block, conv_name, fuse_conv_bn_eval(conv, bn))
            setattr(block, bn_name, nn.Identity())
        if block.downsample is not None:
            block.downsample = nn.Sequential(fuse_conv_bn_eval(block.downsample[0], block.downsample[1]))
        block.fuse_model = lambda *args, **kwargs: None
    model.fuse_model()
    return model


def main():
    ev = sc.load_evaluate()
    from torchvision.models.quantization import resnet18 as quantizable_resnet18
    work = HERE / "models" / "probe_ts"
    work.mkdir(parents=True, exist_ok=True)
    paths = {}

    def save(name, module):
        with torch.no_grad():
            ts = torch.jit.trace(module.cpu().eval(), torch.zeros(1, 3, 224, 224))
        paths[name] = work / f"{name}.ts"
        torch.jit.save(ts, paths[name])

    fp32 = quantizable_resnet18(weights=None, quantize=False, num_classes=7)
    fp32.load_state_dict(ev.fp32_state(), strict=True)
    fp32.eval().fuse_model()
    save("fp32", ev.fuse_sequentials(fp32))
    for t in (200, 300):
        svd = torch.load(ROOT / f"low_rank/spatial_svd/models/svd{t}_seed42_recal.pt", map_location="cpu",
                         weights_only=False)
        save(f"svd{t}", fuse(svd))
        tucker = torch.load(HERE / "models" / f"tucker{t}_seed42_recal.pt", map_location="cpu", weights_only=False)
        save(f"tucker{t}", fuse(tucker))
    sc.OUT = OUT
    runs = sc.time_all(paths)
    runs.to_csv(OUT / "speed_runs.csv", index=False)
    med = runs.groupby(["model", "threads"])["latency_median_ms"].median().unstack()
    table = med.rename(columns={1: "latency_ms_1t", 4: "latency_ms_4t"})
    table["speedup_1t"] = med.loc["fp32", 1] / med[1]
    table["speedup_4t"] = med.loc["fp32", 4] / med[4]
    table.to_csv(OUT / "speed.csv")
    lines = ["# CPU speed of the probe models (median of 3 repeats, batch 1, fused + TorchScript)", "",
             "| Model | 1 thread (ms) | Speed-up | 4 threads (ms) | Speed-up |", "|---|---|---|---|---|"]
    for name in ["fp32", "svd200", "tucker200", "svd300", "tucker300"]:
        r = table.loc[name]
        lines.append(f"| {name} | {r.latency_ms_1t:.2f} | {r.speedup_1t:.2f}× | {r.latency_ms_4t:.2f} | "
                     f"{r.speedup_4t:.2f}× |")
    (OUT / "speed.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
