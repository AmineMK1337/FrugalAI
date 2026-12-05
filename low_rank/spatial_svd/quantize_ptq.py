"""Static INT8 post-training quantization of the fine-tuned spatial-SVD models (SVD 2x + INT8).

Exactly the recipe of quantization/ptq/static/ptq_static.py (eager mode, x86 engine, get_default_qconfig: weights INT8
per channel, activations INT8), calibrated on the SAME 1,000 training images (class-stratified, calibration seed 42,
as the saved ptq_static model), applied to svd<t>_seed<s>_selected.pt for each fine-tuning seed. Validation split
only; the test split is never loaded.

Fusion before quantization: every Conv-BN(-ReLU) is folded as fuse_model() does. In a factorized conv,
Sequential(3x1, 1x3), BatchNorm is folded into the 1x3 conv and, for conv1, the ReLU is fused with it (ConvReLU2d);
the 3x1 conv has no BN or ReLU after it, so its output is a new INT8 activation of its own.

Checks: every conv and the fc are INT8 with per-channel weights (no float conv/linear left); the saved TorchScript file
reloads to identical outputs; the FP32 SVD model is not modified (sha256).

Writes models/svd<t>_seed<s>_ptq_int8.pt (TorchScript) and results/ptq/{validation_results.csv,
calibration_images.csv, confusion_matrix_<model>.csv}. Evaluate afterwards with evaluation/evaluate.py
(models svd<t>_seed<s>_ptq).

Usage: python low_rank/spatial_svd/quantize_ptq.py [--target 2] [--seeds 42 1 2]
"""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only (the quantized x86 kernels run on CPU)

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.ao.nn.intrinsic import ConvReLU2d  # noqa: E402
from torch.ao.quantization import convert, get_default_qconfig, prepare  # noqa: E402
from torch.nn.utils.fusion import fuse_conv_bn_eval  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = HERE / "models"
OUT = HERE / "results" / "ptq"
CALIBRATION_SEED = 42  # the calibration set of the saved ptq_static model


def load_ptq_static():
    """quantization/ptq/static/ptq_static.py, for its calibration subset, metrics and checks (it chdirs into the
    fine-tuning project on import, as it does when run)."""
    spec = importlib.util.spec_from_file_location("ptq_static", ROOT / "quantization/ptq/static/ptq_static.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = OUT  # its metrics() writes confusion matrices to OUT: keep them here, not in quantization/
    return module


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fuse_for_quantization(model):
    """In place, eval mode: Conv-BN(-ReLU) folding of fuse_model() for blocks with factorized convs (the conv that
    precedes BN is the 1x3 conv of a pair); untouched blocks and the stem are fused by model.fuse_model()."""
    model.eval()
    for block in [m for m in model.modules() if hasattr(m, "conv1") and hasattr(m, "bn2")]:
        if not (isinstance(block.conv1, nn.Sequential) or isinstance(block.conv2, nn.Sequential)):
            continue
        for conv_name, bn_name, relu in (("conv1", "bn1", True), ("conv2", "bn2", False)):
            conv, bn = getattr(block, conv_name), getattr(block, bn_name)
            last = conv[-1] if isinstance(conv, nn.Sequential) else conv
            fused = fuse_conv_bn_eval(last, bn)
            if relu:
                fused = ConvReLU2d(fused, nn.ReLU())
            setattr(block, conv_name, nn.Sequential(*conv[:-1], fused) if isinstance(conv, nn.Sequential) else fused)
            setattr(block, bn_name, nn.Identity())
        block.relu = nn.Identity()  # fused into conv1 (QuantizableBasicBlock uses self.relu only after bn1)
        if block.downsample is not None:
            block.downsample = nn.Sequential(fuse_conv_bn_eval(block.downsample[0], block.downsample[1]))
        block.fuse_model = lambda *args, **kwargs: None  # instance attribute: this block is already fused
    model.fuse_model()
    return model


def quantize(fp32_path, calibration_loader):
    engine = "x86" if "x86" in torch.backends.quantized.supported_engines else "onednn"
    torch.backends.quantized.engine = engine
    model = fuse_for_quantization(torch.load(fp32_path, map_location="cpu", weights_only=False))
    model.qconfig = get_default_qconfig(engine)
    prepare(model, inplace=True)
    with torch.inference_mode():
        for images, _ in calibration_loader:
            model(images)
    convert(model, inplace=True)
    return model.eval(), engine


def check_quantized(model):
    """Every conv and the fc must be INT8 with per-channel weights; no float conv/linear left."""
    quantized = [(n, m) for n, m in model.named_modules() if hasattr(m, "weight") and callable(m.weight)]
    floats = [n for n, m in model.named_modules() if type(m) in (nn.Conv2d, nn.Linear)]
    if floats:
        raise RuntimeError(f"float layers left after convert: {floats}")
    for name, module in quantized:
        w = module.weight()
        if w.dtype != torch.qint8 or w.qscheme() not in (torch.per_channel_affine, torch.per_channel_symmetric):
            raise RuntimeError(f"{name}: weight {w.dtype}, {w.qscheme()}")
    return len(quantized)


def main(args):
    ps = load_ptq_static()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    config = ps.load_config(ps.CONFIG)
    _, val_loader, class_to_idx = ps.build_dataloaders(config)  # validation only: no test loader exists here
    classes = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    batches = list(val_loader)
    y = torch.cat([labels for _, labels in batches]).numpy()
    fp32 = ps.load_fp32(config.num_classes)
    reference = ps.predict(fp32, batches).argmax(1).numpy()  # FP32 baseline predictions (for agreement columns)

    calibration, picked, counts = ps.calibration_subset(config, CALIBRATION_SEED)
    picked.assign(seed=CALIBRATION_SEED).to_csv(OUT / "calibration_images.csv", index=False)
    print(f"calibration: {len(picked)} training images (seed {CALIBRATION_SEED}), all 7 classes", flush=True)
    loader = DataLoader(calibration, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)

    rows = []
    tag = f"svd{int(round(args.target * 100))}"
    for seed in args.seeds:
        fp32_path = MODELS / f"{tag}_seed{seed}_selected.pt"
        before = sha256(fp32_path)
        svd = torch.load(fp32_path, map_location="cpu", weights_only=False).eval()
        svd_logits = ps.predict(svd, batches)
        rows.append({"seed": seed, **ps.metrics(f"{tag}_seed{seed}", svd_logits, y, reference, classes)})

        int8, engine = quantize(fp32_path, loader)
        n_layers = check_quantized(int8)
        int8_logits = ps.predict(int8, batches)
        name = f"{tag}_seed{seed}_ptq"
        path = MODELS / f"{name}_int8.pt"
        torch.jit.save(torch.jit.script(int8), path)
        reloaded = torch.jit.load(str(path), map_location="cpu").eval()
        if not torch.equal(ps.predict(reloaded, batches), int8_logits):
            raise RuntimeError("the reloaded TorchScript file gives different outputs from the converted model")
        if sha256(fp32_path) != before:
            raise RuntimeError(f"{fp32_path} changed")
        row = ps.metrics(name, int8_logits, y, reference, classes)
        row["identical_to_svd_fp32_pct"] = float((int8_logits.argmax(1) == svd_logits.argmax(1)).float().mean() * 100)
        rows.append({"seed": seed, **row})
        print(f"{name}: engine {engine}, {n_layers} INT8 conv/linear layers; macro F1 "
              f"{rows[-2]['f1_macro'] * 100:.2f} (FP32 SVD) -> {row['f1_macro'] * 100:.2f} (INT8), "
              f"{row['identical_to_svd_fp32_pct']:.1f}% identical predictions; {path.stat().st_size / 1e6:.1f} MB",
              flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "validation_results.csv", index=False)
    print(table[["model", "accuracy", "f1_macro", "balanced_accuracy" if "balanced_accuracy" in table else
                 "recall_macro", "melanoma_recall"]].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", type=float, default=2.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    parser.add_argument("--threads", type=int, default=16)
    main(parser.parse_args())
