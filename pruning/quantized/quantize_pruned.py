"""INT8 quantization of the pruned models (pruning x quantization), seed 42, every pruning setting.

Pruned models (whole saved FP32 modules, the epoch with the best validation macro F1):
  unstructured  sparse{30,50,70,90}_seed42     pruning/unstructured/models
  filter        pruned{10,20,30,40}_seed42     pruning/structured/filter/models
  whole-block   blocks{1..5}_seed42            pruning/structured/whole_block/models
  residual      branches{5..8}_seed42          pruning/structured/residual_branch/models  (1-4 = blocks 1-4)
Each is quantized with EXACTLY the recipe of the corresponding method on the baseline:
  wo   weight-only INT8, per-channel (quantization/ptq/weight_only/quantize.py): INT8 weights + FP32 scales on disk,
       dequantized to FP32 at load, computation in FP32.
  ptq  static PTQ W8A8 (quantization/ptq/static, low_rank/spatial_svd/quantize_ptq.py): eager mode, x86 engine,
       default qconfig, the same 1,000 calibration images (seed 42). Conv-BN(-ReLU) fused first; a removed residual
       branch of a downsampling block, Sequential(conv, BN, ReLU), is fused into one ConvReLU2d.
  qat  QAT (quantization/qat/qat.py, as low_rank/spatial_svd/qat_svd.py): observers initialized from the static PTQ
       calibration (checked: epoch 0 = PTQ), 10 epochs, lr 1e-5 (1-2 constant, 3-7 cosine, 8-10 BN frozen +
       observers off), training seed 42, final model kept. Unstructured models: the zero mask is re-applied after
       every optimizer step, so the pruned weights stay exactly zero.
Train split: calibration and QAT training. Validation: metrics only. The test split is never loaded.
Checks: every conv/linear INT8 per-channel (ptq, qat); the reloaded file gives identical outputs; unstructured
sparsity kept (zeros of the FP32 model are zeros in INT8); the pruned FP32 files are unchanged (sha256).

Writes pruning/quantized/models/<run>_{wo,ptq,qat}_int8.pt (gitignored) and pruning/quantized/results/:
validation_results.csv (one row per quantized model), qat/<run>/{training_history.csv, settings.json}.
Evaluate afterwards with evaluation/evaluate.py (models <run>_wo, <run>_ptq, <run>_qat).

Usage: python pruning/quantized/quantize_pruned.py --method wo ptq qat [--runs sparse70_seed42 ...] [--device cuda]
"""
import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if "--device" not in sys.argv or sys.argv[sys.argv.index("--device") + 1] != "cuda":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.ao.quantization import fuse_modules, fuse_modules_qat  # noqa: E402

MODELS, OUT = HERE / "models", HERE / "results"
SOURCES = {"sparse": ROOT / "pruning/unstructured/models", "pruned": ROOT / "pruning/structured/filter/models",
           "blocks": ROOT / "pruning/structured/whole_block/models",
           "branches": ROOT / "pruning/structured/residual_branch/models"}
RUNS = ([f"sparse{p}_seed42" for p in (30, 50, 70, 90)] + [f"pruned{p}_seed42" for p in (10, 20, 30, 40)]
        + [f"blocks{k}_seed42" for k in range(1, 6)] + [f"branches{k}_seed42" for k in range(5, 9)])


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


q = load(ROOT / "quantization/qat/qat.py", "qat_recipe")  # chdirs into the fine-tuning project, as when run
wo = load(ROOT / "quantization/ptq/weight_only/quantize.py", "weight_only")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source(run):
    return SOURCES[next(k for k in SOURCES if run.startswith(k))] / f"{run}_selected.pt"


def load_pruned(run):
    return torch.load(source(run), map_location="cpu", weights_only=False)


def conv_bn_relu_sequentials(model):
    """Names of Sequential(Conv2d, BatchNorm2d, ReLU): removed residual branches of downsampling blocks."""
    return [n for n, m in model.named_modules() if type(m) is nn.Sequential and len(m) == 3
            and isinstance(m[0], nn.Conv2d) and isinstance(m[1], nn.BatchNorm2d) and isinstance(m[2], nn.ReLU)]


def fuse_for_ptq(model):
    model.eval()
    model.fuse_model()  # stem and every remaining QuantizableBasicBlock (Identity blocks are skipped)
    for name in conv_bn_relu_sequentials(model):
        fuse_modules(model.get_submodule(name), ["0", "1", "2"], inplace=True)
    return model


def fuse_for_qat(model):
    model.train()
    model.fuse_model(is_qat=True)
    for name in conv_bn_relu_sequentials(model):
        fuse_modules_qat(model.get_submodule(name), ["0", "1", "2"], inplace=True)
    return model


def ptq_prepared(run, calibration):
    model = fuse_for_ptq(load_pruned(run))
    model.qconfig = q.get_default_qconfig(q.ENGINE)
    q.prepare(model, inplace=True)
    with torch.inference_mode():
        for images, _ in calibration:
            model(images)
    return model


def qat_prepared(run):
    model = fuse_for_qat(load_pruned(run))
    model.qconfig = q.get_default_qat_qconfig(q.ENGINE)
    q.prepare_qat(model, inplace=True)
    return model


def check_int8(model):
    """Every conv and linear INT8 with per-channel weights, no float conv/linear left."""
    quantized = [(n, m) for n, m in model.named_modules() if hasattr(m, "weight") and callable(m.weight)]
    floats = [n for n, m in model.named_modules() if type(m) in (nn.Conv2d, nn.Linear)]
    if floats or not quantized:
        raise q.CheckFailed(f"float layers left: {floats}")
    for name, module in quantized:
        w = module.weight()
        if w.dtype != torch.qint8 or w.qscheme() not in (torch.per_channel_affine, torch.per_channel_symmetric):
            raise q.CheckFailed(f"{name}: weight {w.dtype}, {w.qscheme()}")
    return quantized


def zeros_fp32(run):
    return sum(int((m.weight == 0).sum()) for m in load_pruned(run).modules()
               if isinstance(m, (nn.Conv2d, nn.Linear)))


def check_sparsity(run, quantized):
    """Unstructured models: every weight that is zero in FP32 stays zero in INT8 (BN folding and symmetric
    quantization keep zeros; more zeros may appear from rounding)."""
    if not run.startswith("sparse"):
        return None
    before = zeros_fp32(run)
    after = sum(int((m.weight().int_repr() == 0).sum()) for _, m in quantized)
    if after < before:
        raise q.CheckFailed(f"{run}: {before:,} zero weights in FP32, only {after:,} in INT8")
    return {"zeros_fp32": before, "zeros_int8": after}


def save_script(model, path, logits, val_batches):
    torch.jit.save(torch.jit.script(model), path)
    if not torch.equal(q.predict(torch.jit.load(str(path), map_location="cpu").eval(), val_batches), logits):
        raise q.CheckFailed(f"{path.name}: the reloaded TorchScript file gives different outputs")


def run_wo(run, ctx):
    y, val_batches, fp32_ref, classes = ctx["val"]
    model = load_pruned(run).eval()
    compressed = wo.quantize_weights(model, per_channel=True)
    path = MODELS / f"{run}_wo_int8.pt"
    wo.save_compressed(compressed, path)
    model.load_state_dict(wo.dequantize_weights(wo.load_compressed(path)), strict=True)
    zeros = sum(int((e["q"] == 0).sum()) for e in compressed["weights"].values())
    if run.startswith("sparse") and zeros < zeros_fp32(run):
        raise q.CheckFailed(f"{run}: zeros lost in weight-only INT8")
    result = q.metrics(f"{run}_wo", q.predict(model, val_batches), y, fp32_ref, classes)
    q.log(f"{run}_wo: macro F1 {result['f1_macro'] * 100:.2f}, {path.stat().st_size / 1e6:.1f} MB")
    return result


def run_ptq(run, ctx):
    y, val_batches, fp32_ref, classes = ctx["val"]
    ptq = ptq_prepared(run, ctx["calibration"])
    int8 = q.convert(ptq, inplace=False).eval()
    quantized = check_int8(int8)
    sparsity = check_sparsity(run, quantized)
    logits = q.predict(int8, val_batches)
    path = MODELS / f"{run}_ptq_int8.pt"
    save_script(int8, path, logits, val_batches)
    result = q.metrics(f"{run}_ptq", logits, y, fp32_ref, classes)
    q.log(f"{run}_ptq: {len(quantized)} INT8 layers, macro F1 {result['f1_macro'] * 100:.2f}, "
          f"{path.stat().st_size / 1e6:.1f} MB" + (f", zeros {sparsity}" if sparsity else ""))
    return result


def run_qat(run, ctx):
    y, val_batches, fp32_ref, classes = ctx["val"]
    config, device, seed = ctx["config"], ctx["device"], 42
    q.set_seed(seed)
    train_loader, _, _ = q.build_dataloaders(config)
    criterion = nn.CrossEntropyLoss(weight=q.compute_class_weights(train_loader, config.num_classes, device))
    model = qat_prepared(run).to(device)
    ptq = ptq_prepared(run, ctx["calibration"])
    ptq_logits = q.predict(q.convert(copy.deepcopy(ptq), inplace=False).eval(), val_batches)
    q.init_observers(model, ctx["calibration"], device)
    info = {"run": f"{run}_qat", "training_seed": seed, "calibration_seed": q.CALIBRATION_SEED,
            "start_model": str(source(run).relative_to(ROOT)),
            "activation_observers_copied": q.copy_ptq_activation_ranges(model, ptq),
            "weight_observers_copied": q.copy_ptq_weight_ranges(model, ptq)}
    epoch0 = q.predict(q.to_int8(model), val_batches)
    if not torch.equal(epoch0.argmax(1), ptq_logits.argmax(1)):
        raise q.CheckFailed(f"{run}: epoch 0 does not reproduce static PTQ")
    masks = None
    if run.startswith("sparse"):  # keep the pruned weights at exactly zero
        masks = [(m.weight, (m.weight != 0).float()) for m in model.modules()
                 if hasattr(m, "weight_fake_quant") and isinstance(getattr(m, "weight", None), torch.Tensor)]
        info["masked_weights"] = sum(int((mask == 0).sum()) for _, mask in masks)

    q.set_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=q.LR)
    if masks:
        step = optimizer.step

        def masked_step(*args, **kwargs):
            out = step(*args, **kwargs)
            with torch.no_grad():
                for weight, mask in masks:
                    weight.mul_(mask)
            return out
        optimizer.step = masked_step
    history = []
    for epoch in range(q.EPOCHS + 1):
        start = time.time()
        bn_frozen, observers_on = epoch > q.FINETUNE_END, epoch <= q.FINETUNE_END
        row = {"epoch": epoch, "phase": q.phase(epoch), "lr": None, "train_loss": None}
        if epoch > 0:
            for group in optimizer.param_groups:
                group["lr"] = q.lr_at(epoch)
            row["lr"] = q.lr_at(epoch)
            model.train()
            if bn_frozen:
                model.apply(q.nniqat.freeze_bn_stats)
            if not observers_on:
                model.apply(q.disable_observer)
            row["train_loss"] = q.train_one_epoch(model, train_loader, criterion, optimizer, device)
        m = q.metrics("x", q.predict(q.to_int8(model), val_batches), y, fp32_ref, classes)
        row.update({f"val_{k}": m[k] for k in q.SCORES})
        row["epoch_seconds"] = time.time() - start
        history.append(row)
        q.log(f"{run}_qat epoch {epoch}: loss {row['train_loss']}, val INT8 F1 {m['f1_macro']:.4f}, "
              f"bal acc {m['balanced_accuracy']:.4f} ({row['epoch_seconds']:.0f}s)")
    int8 = q.to_int8(model)
    quantized = check_int8(int8)
    sparsity = check_sparsity(run, quantized)
    logits = q.predict(int8, val_batches)
    path = MODELS / f"{run}_qat_int8.pt"
    save_script(int8, path, logits, val_batches)
    result = q.metrics(f"{run}_qat", logits, y, fp32_ref, classes)
    folder = OUT / "qat" / run
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(folder / "training_history.csv", index=False)
    (folder / "settings.json").write_text(json.dumps({
        **info, "int8_layers": len(quantized), "sparsity": sparsity, "epochs": q.EPOCHS, "lr": q.LR,
        "schedule": "as quantization/qat/qat.py: 1-2 constant, 3-7 cosine, 8-10 BN frozen + observers off",
        "device_training": str(device), "saved_model": f"final model (epoch {q.EPOCHS}), no epoch selection",
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "torch": torch.__version__}, indent=2))
    q.log(f"{run}_qat: macro F1 {result['f1_macro'] * 100:.2f}; saved {path.name}")
    return result


def main(args):
    torch.backends.quantized.engine = q.ENGINE
    torch.set_num_threads(args.threads)
    MODELS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    protected = [q.CHECKPOINT, *[source(r) for r in args.runs]]
    hashes = {str(f): sha256(f) for f in protected}
    config = q.load_config(q.CONFIG)
    _, val_loader, class_to_idx = q.build_dataloaders(config)  # validation only; no test loader
    classes = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    val_batches = list(val_loader)
    y = torch.cat([labels for _, labels in val_batches]).numpy()
    fp32_ref = q.predict(q.load_fp32(config.num_classes).eval(), val_batches).argmax(1).numpy()
    ctx = {"val": (y, val_batches, fp32_ref, classes), "config": config, "device": torch.device(args.device),
           "calibration": q.calibration_subset(config, q.CALIBRATION_SEED)}
    results_path = OUT / "validation_results.csv"
    for method in args.method:
        for run in args.runs:
            name = f"{run}_{method}"
            result = {"wo": run_wo, "ptq": run_ptq, "qat": run_qat}[method](run, ctx)
            rows = pd.read_csv(results_path).to_dict("records") if results_path.exists() else []
            rows = [r for r in rows if r["model"] != name] + [{**result, "model": name, "pruned_from": run,
                                                               "quantization": method}]
            pd.DataFrame(rows).to_csv(results_path, index=False)
    if {str(f): sha256(f) for f in protected} != hashes:
        raise q.CheckFailed("a protected file changed during the run")
    q.log("protected files unchanged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--method", nargs="+", default=["wo", "ptq", "qat"], choices=["wo", "ptq", "qat"])
    parser.add_argument("--runs", nargs="+", default=RUNS)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=16)
    main(parser.parse_args())
