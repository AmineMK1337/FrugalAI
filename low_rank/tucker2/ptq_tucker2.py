"""Static INT8 PTQ of the fine-tuned Tucker-2 model and CPU timing against SVD 2x + INT8 (step 2 of the Tucker-2 check).

Quantization: exactly low_rank/spatial_svd/quantize_ptq.py (eager mode, x86 engine, default qconfig: INT8 per-channel
weights, INT8 activations; same 1,000 training images, calibration seed 42). Its fusion folds BN (and the ReLU of
conv1) into the LAST conv of a factorized chain, so the 1x1 -> 3x3 -> 1x1 Tucker chain is handled as the SVD pair is.
Validation metrics only; the test split is never loaded.

Timing: the protocol of evaluate.py / speed_check.py (fused + TorchScript, batch 1, 30 warm-up + 200 runs, median;
fresh process per run; 1 and 4 threads; 3 interleaved repeats) for FP32, SVD 2x + PTQ (seed 42) and Tucker-2 2x + PTQ.

Writes models/tucker<100t>_seed<s>_ptq_int8.pt (TorchScript, gitignored) and
results/tucker<100t>_seed<s>/{ptq_validation.csv, speed.csv, speed_runs.csv, check.md}.

Usage: .venv/bin/python low_rank/tucker2/ptq_tucker2.py [--target 2] [--seed 42] [--no-timing]
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SVD = ROOT / "low_rank" / "spatial_svd"
sys.path.insert(0, str(SVD))
sys.path.insert(0, str(HERE))
import quantize_ptq as qp  # noqa: E402  (hides the GPU: the INT8 kernels run on CPU)

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import speed_check as sc  # noqa: E402


def main(args):
    tag = f"tucker{round(args.target * 100)}"
    name = f"{tag}_seed{args.seed}"
    out = HERE / "results" / name
    ps = qp.load_ptq_static()
    ps.OUT = out
    torch.set_num_threads(16)
    config = ps.load_config(ps.CONFIG)
    _, val_loader, class_to_idx = ps.build_dataloaders(config)  # validation only
    classes = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    batches = list(val_loader)
    y = torch.cat([labels for _, labels in batches]).numpy()
    reference = ps.predict(ps.load_fp32(config.num_classes), batches).argmax(1).numpy()
    calibration, picked, _ = ps.calibration_subset(config, qp.CALIBRATION_SEED)
    if picked["image_id"].tolist() != pd.read_csv(SVD / "results" / "ptq" / "calibration_images.csv")["image_id"].tolist():
        raise RuntimeError("calibration images differ from those of SVD 2x + PTQ")
    loader = DataLoader(calibration, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)

    fp32_path = HERE / "models" / f"{name}_selected.pt"
    before = qp.sha256(fp32_path)
    with torch.inference_mode():
        fp32_logits = ps.predict(torch.load(fp32_path, map_location="cpu", weights_only=False).eval(), batches)
    int8, engine = qp.quantize(fp32_path, loader)
    n_layers = qp.check_quantized(int8)
    with torch.inference_mode():
        int8_logits = ps.predict(int8, batches)
    path = HERE / "models" / f"{name}_ptq_int8.pt"
    torch.jit.save(torch.jit.script(int8), path)
    with torch.inference_mode():
        if not torch.equal(ps.predict(torch.jit.load(str(path), map_location="cpu").eval(), batches), int8_logits):
            raise RuntimeError("the reloaded TorchScript file gives different outputs")
    if qp.sha256(fp32_path) != before:
        raise RuntimeError(f"{fp32_path} changed")
    rows = [ps.metrics(name, fp32_logits, y, reference, classes), ps.metrics(f"{name}_ptq", int8_logits, y, reference,
                                                                              classes)]
    svd = pd.read_csv(SVD / "results" / "ptq" / "validation_results.csv")
    svd = svd[svd["model"].isin([f"svd{round(args.target * 100)}_seed{args.seed}",
                                 f"svd{round(args.target * 100)}_seed{args.seed}_ptq"])]
    table = pd.concat([pd.DataFrame(rows), svd.drop(columns="seed")], ignore_index=True)
    table.to_csv(out / "ptq_validation.csv", index=False)
    print(f"{name}_ptq: engine {engine}, {n_layers} INT8 conv/linear layers, {path.stat().st_size / 1e6:.1f} MB",
          flush=True)
    print(table[["model", "accuracy", "f1_macro", "recall_macro", "melanoma_recall"]].round(4).to_string(
        index=False), flush=True)
    if args.no_timing:
        return

    sc.OUT = out
    paths = {"fp32": HERE / "models" / "probe_ts" / "fp32.ts",
             f"svd{round(args.target * 100)}_seed{args.seed}_ptq":
                 SVD / "models" / f"svd{round(args.target * 100)}_seed{args.seed}_ptq_int8.pt",
             f"{name}_ptq": path}
    runs = sc.time_all(paths)
    runs.to_csv(out / "speed_runs.csv", index=False)
    med = runs.groupby(["model", "threads"])["latency_median_ms"].median().unstack()
    speed = med.rename(columns={1: "latency_ms_1t", 4: "latency_ms_4t"})
    speed["speedup_1t"] = med.loc["fp32", 1] / med[1]
    speed["speedup_4t"] = med.loc["fp32", 4] / med[4]
    speed.to_csv(out / "speed.csv")

    f1 = table.set_index("model")["f1_macro"]
    bal = table.set_index("model")["recall_macro"]
    lines = [f"# Tucker-2 {args.target:g}x check, seed {args.seed} (validation, 1,532 images)", "",
             "| Model | Macro F1 | Bal. acc. | 1 thread (ms) | Speed-up | 4 threads (ms) | Speed-up |",
             "|---|---|---|---|---|---|---|"]
    for model in table["model"]:
        r = speed.loc[model] if model in speed.index else None
        timing = (f"{r.latency_ms_1t:.2f} | {r.speedup_1t:.2f}× | {r.latency_ms_4t:.2f} | {r.speedup_4t:.2f}×"
                  if r is not None else "– | – | – | –")
        lines.append(f"| {model} | {f1[model] * 100:.2f} | {bal[model] * 100:.2f} | {timing} |")
    r = speed.loc["fp32"]
    lines.append(f"| fp32 (reference, F1 71.04) | | | {r.latency_ms_1t:.2f} | 1.00× | {r.latency_ms_4t:.2f} | 1.00× |")
    (out / "check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-timing", action="store_true", help="quantize and check only (evaluate.py times it)")
    main(parser.parse_args())
