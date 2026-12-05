"""Quantization-aware training (QAT) of the fine-tuned spatial-SVD models: SVD + INT8 QAT.

Exactly the recipe of quantization/qat/qat.py (its functions are reused), applied to svd<t>_seed<s>_selected.pt:
 1. Fusion for QAT (train mode): every Conv-BN(-ReLU) -> ConvBn(ReLU)2d intrinsic module; in a factorized conv,
    Sequential(3x1, 1x3), the BatchNorm (and after conv1 the ReLU) goes with the 1x3 conv. get_default_qat_qconfig("x86")
    (weights INT8 per-channel symmetric, activations INT8 per-tensor, reduce_range=True); prepare_qat.
 2. Observer initialization: a static PTQ of the same SVD model (quantize_ptq.py recipe) is calibrated on the same
    1,000 training images (calibration seed 42); its activation and per-channel weight ranges are copied into the QAT
    observers, so before training the INT8 model equals SVD + static PTQ (checked: identical predictions, same metrics
    as results/ptq/validation_results.csv).
 3. 10 epochs, training seed = the SVD model's seed, weights trained in every phase (class-weighted cross-entropy,
    strong augmentation, batch 32, Adam): epochs 1-2 lr 1e-5 constant; 3-7 cosine decay; 8-10 BN statistics frozen and
    observers disabled, cosine toward 0.
 4. After every epoch: CPU INT8 copy, validation (monitoring only). The saved model is the final one (epoch 10).
Train split only for training and calibration; validation for monitoring; the test split is never loaded.

Writes models/svd<t>_seed<s>_qat_int8.pt (TorchScript) and results/qat/: validation_results.csv (all runs),
svd<t>_seed<s>/{training_history.csv, settings.json}.

Usage: python low_rank/spatial_svd/qat_svd.py [--target 2] [--seeds 42 1 2] [--device cpu|cuda] [--threads 24]
"""
import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.ao.nn.intrinsic import ConvBn2d, ConvBnReLU2d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = HERE / "models"
OUT = HERE / "results" / "qat"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


q = load(ROOT / "quantization/qat/qat.py", "qat_recipe")  # chdirs into the fine-tuning project, as when run
p = load(HERE / "quantize_ptq.py", "svd_ptq")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fuse_for_qat(model):
    """In place, train mode: Conv-BN(-ReLU) -> ConvBn(ReLU)2d, the QAT counterpart of quantize_ptq's
    fuse_for_quantization (same module names, so the PTQ ranges can be copied)."""
    model.train()
    for block in [m for m in model.modules() if hasattr(m, "conv1") and hasattr(m, "bn2")]:
        if not (isinstance(block.conv1, nn.Sequential) or isinstance(block.conv2, nn.Sequential)):
            continue
        for conv_name, bn_name, relu in (("conv1", "bn1", True), ("conv2", "bn2", False)):
            conv, bn = getattr(block, conv_name), getattr(block, bn_name)
            last = conv[-1] if isinstance(conv, nn.Sequential) else conv
            fused = ConvBnReLU2d(last, bn, nn.ReLU()) if relu else ConvBn2d(last, bn)
            setattr(block, conv_name, nn.Sequential(*conv[:-1], fused) if isinstance(conv, nn.Sequential) else fused)
            setattr(block, bn_name, nn.Identity())
        block.relu = nn.Identity()
        if block.downsample is not None:
            block.downsample = nn.Sequential(ConvBn2d(block.downsample[0], block.downsample[1]))
        block.fuse_model = lambda *args, **kwargs: None
    model.fuse_model(is_qat=True)
    return model


def qat_prepared(fp32_path):
    model = fuse_for_qat(torch.load(fp32_path, map_location="cpu", weights_only=False))
    model.qconfig = q.get_default_qat_qconfig(q.ENGINE)
    q.prepare_qat(model, inplace=True)
    return model


def ptq_prepared(fp32_path, calibration):
    """quantize_ptq.py up to convert: fuse, x86 qconfig, prepare, calibrate (CPU)."""
    model = p.fuse_for_quantization(torch.load(fp32_path, map_location="cpu", weights_only=False))
    model.qconfig = q.get_default_qconfig(q.ENGINE)
    q.prepare(model, inplace=True)
    with torch.inference_mode():
        for images, _ in calibration:
            model(images)
    return model


def run(seed, tag, config, val, fp32_ref, classes, device, saved_ptq):
    y, val_batches = val
    name = f"{tag}_seed{seed}"
    fp32_path = MODELS / f"{name}_selected.pt"
    before = sha256(fp32_path)
    info = {"run": f"{name}_qat", "training_seed": seed, "calibration_seed": q.CALIBRATION_SEED,
            "start_model": str(fp32_path.relative_to(ROOT))}

    q.set_seed(seed)
    train_loader, _, _ = q.build_dataloaders(config)
    criterion = nn.CrossEntropyLoss(weight=q.compute_class_weights(train_loader, config.num_classes, device))
    model = qat_prepared(fp32_path).to(device)

    # observer initialization from the SVD static PTQ calibration; epoch 0 must equal SVD + static PTQ
    calibration = q.calibration_subset(config, q.CALIBRATION_SEED)
    ptq = ptq_prepared(fp32_path, calibration)
    ptq_logits = q.predict(q.convert(copy.deepcopy(ptq), inplace=False).eval(), val_batches)
    q.init_observers(model, calibration, device)
    info["activation_observers_copied"] = q.copy_ptq_activation_ranges(model, ptq)
    info["weight_observers_copied"] = q.copy_ptq_weight_ranges(model, ptq)
    epoch0 = q.predict(q.to_int8(model), val_batches)
    e0 = q.metrics("e0", epoch0, y, fp32_ref, classes)
    ref = saved_ptq.loc[f"{name}_ptq"]
    info["epoch0_vs_static_ptq"] = {
        "identical_predictions_pct": float((epoch0.argmax(1) == ptq_logits.argmax(1)).float().mean() * 100),
        "max_abs_logit_difference": float((epoch0 - ptq_logits).abs().max())}
    q.log(f"{name}: epoch 0 vs SVD static PTQ: {info['epoch0_vs_static_ptq']}")
    if not torch.equal(epoch0.argmax(1), ptq_logits.argmax(1)) or \
            not all(abs(e0[k] - ref[k]) < 1e-9 for k in ("accuracy", "f1_macro", "melanoma_recall")):
        raise q.CheckFailed(f"{name}: epoch 0 does not reproduce SVD + static PTQ")

    q.set_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=q.LR)
    history = []
    for epoch in range(q.EPOCHS + 1):
        start = time.time()
        bn_frozen, observers_on = epoch > q.FINETUNE_END, epoch <= q.FINETUNE_END
        row = {"epoch": epoch, "phase": q.phase(epoch), "lr": None, "bn": "frozen" if bn_frozen else "updating",
               "observers": "updating" if observers_on else "disabled", "train_loss": None}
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
        row.update({f"val_{k}": m[k] for k in q.SCORES + ["identical_to_fp32_pct"]})
        row["epoch_seconds"] = time.time() - start
        history.append(row)
        q.log(f"{name} epoch {epoch} [{row['phase']}, lr {row['lr']}]: loss {row['train_loss']}, val INT8 F1 "
              f"{m['f1_macro']:.4f}, acc {m['accuracy']:.4f}, bal acc {m['balanced_accuracy']:.4f}, mel "
              f"{m['melanoma_recall']:.4f} ({row['epoch_seconds']:.0f}s)")

    int8 = q.to_int8(model)
    n_layers = p.check_quantized(int8)
    logits = q.predict(int8, val_batches)
    result = q.metrics(f"{name}_qat", logits, y, fp32_ref, classes)
    if abs(result["f1_macro"] - history[-1]["val_f1_macro"]) > 1e-12:
        raise q.CheckFailed("final metrics differ from the training-time evaluation")
    path = MODELS / f"{name}_qat_int8.pt"
    torch.jit.save(torch.jit.script(int8), path)
    if not torch.equal(q.predict(torch.jit.load(str(path), map_location="cpu").eval(), val_batches), logits):
        raise q.CheckFailed("the reloaded TorchScript file gives different outputs from the converted model")
    if sha256(fp32_path) != before:
        raise q.CheckFailed(f"{fp32_path} changed")
    result.update({"seed": seed, "epoch": q.EPOCHS, "size_mb": path.stat().st_size / 1e6})
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(folder / "training_history.csv", index=False)
    (folder / "settings.json").write_text(json.dumps({
        **info, "int8_layers": n_layers, "fusion": "fuse_for_qat (ConvBn(ReLU)2d; BN with the 1x3 conv of a pair)",
        "qconfig": f"get_default_qat_qconfig('{q.ENGINE}')", "epochs": q.EPOCHS, "lr": q.LR,
        "schedule": "as quantization/qat/qat.py: 1-2 constant, 3-7 cosine, 8-10 BN frozen + observers off",
        "lr_per_epoch": {e: q.lr_at(e) for e in range(1, q.EPOCHS + 1)}, "batch_size": config.batch_size,
        "device_training": str(device), "saved_model": f"final model (epoch {q.EPOCHS}), no epoch selection",
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "torch": torch.__version__,
    }, indent=2))
    q.log(f"{name}_qat: macro F1 {ref['f1_macro'] * 100:.2f} (SVD + PTQ) -> {result['f1_macro'] * 100:.2f} (QAT), "
          f"accuracy {ref['accuracy'] * 100:.2f} -> {result['accuracy'] * 100:.2f}; saved {path.name}")
    return result


def main(args):
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    device = torch.device(args.device)
    torch.backends.quantized.engine = q.ENGINE
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    protected = [q.CHECKPOINT, *[MODELS / f"svd{int(round(args.target * 100))}_seed{s}_selected.pt" for s in args.seeds],
                 HERE / "results/ptq/validation_results.csv"]
    hashes = {str(f): sha256(f) for f in protected}
    config = q.load_config(q.CONFIG)
    _, val_loader, class_to_idx = q.build_dataloaders(config)  # validation only; no test loader
    classes = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    val_batches = list(val_loader)
    y = torch.cat([labels for _, labels in val_batches]).numpy()
    fp32_ref = q.predict(q.load_fp32(config.num_classes).eval(), val_batches).argmax(1).numpy()
    saved_ptq = pd.read_csv(HERE / "results/ptq/validation_results.csv").set_index("model")
    tag = f"svd{int(round(args.target * 100))}"
    results_path = OUT / "validation_results.csv"
    rows = pd.read_csv(results_path).to_dict("records") if results_path.exists() else []
    for seed in args.seeds:
        rows = [r for r in rows if r["model"] != f"{tag}_seed{seed}_qat"]
        rows.append(run(seed, tag, config, (y, val_batches), fp32_ref, classes, device, saved_ptq))
        pd.DataFrame(rows).to_csv(results_path, index=False)
    if {str(f): sha256(f) for f in protected} != hashes:
        raise q.CheckFailed("a protected file changed during the run")
    q.log("protected files unchanged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", type=float, default=2.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=24)
    main(parser.parse_args())
