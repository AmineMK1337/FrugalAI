"""Fine-tuning of the Tucker-2 probe model (step 1 of the Tucker-2 check, one seed).

Starts from models/tucker<100t>_seed42_recal.pt (compress_tucker2.py: factorized + BN recalibrated) and applies EXACTLY
the fine-tuning of low_rank/spatial_svd/compress_spatial_svd.py: train split, strong augmentation, class-weighted CE,
Adam lr 1e-4, batch 32, CosineAnnealingLR(T_max=10), 10 epochs, the epoch with the best VALIDATION macro F1 is kept.
The test split is never loaded.

Writes models/tucker<100t>_seed<s>_{selected,epoch10}.pt (gitignored) and
results/tucker<100t>_seed<s>/{training_history.csv, metrics.csv, summary.json, run.log}; compared with
low_rank/spatial_svd/results/svd<100t>_seed<s>/metrics.csv.

Usage: python low_rank/tucker2/finetune_tucker2.py [--target 2] [--seed 42]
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
sys.path.insert(0, str(HERE))
import compress_spatial_svd as cs  # noqa: E402  (loads filter/prune.py and chdirs as the SVD script does)

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402

from ham10000.data import build_dataloaders, compute_class_weights  # noqa: E402
from ham10000.utils import load_config  # noqa: E402
from time_probe import fuse  # noqa: E402

sp = cs.sp
log, CheckFailed = sp.log, sp.CheckFailed
MODELS = HERE / "models"


@torch.no_grad()
def fused_difference(model, images):
    model = copy.deepcopy(model).cpu().eval()
    reference = model(images)
    return float((torch.jit.trace(fuse(copy.deepcopy(model)), cs.EXAMPLE)(images) - reference).abs().max())


def main(args):
    cfg = yaml.safe_load((SVD / "svd_config.yaml").read_text())
    name = f"tucker{round(args.target * 100)}_seed{args.seed}"
    out = HERE / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    logfile = out / "run.log"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"{name}: device {device}", logfile)
    hashes = {str(p): sp.sha256(p) for p in [sp.CHECKPOINT, *sp.PROTECTED[1:]]}
    config = load_config(sp.CONFIG)
    _, val_loader, class_to_idx = build_dataloaders(config)  # validation only; no test loader exists here
    classes = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    batches = list(val_loader)
    y = torch.cat([labels for _, labels in batches]).numpy()
    fp32 = sp.load_fp32().to(device)
    fp32_pred = sp.predict(fp32, batches, device).argmax(1).numpy()
    mel = classes.index(sp.MELANOMA)
    del fp32

    start = MODELS / f"tucker{round(args.target * 100)}_seed42_recal.pt"  # ranks and fit use calibration seed 42
    recal = torch.load(start, map_location="cpu", weights_only=False)
    sp.set_seed(args.seed)
    train_loader, _, _ = build_dataloaders(config)
    criterion = nn.CrossEntropyLoss(weight=compute_class_weights(train_loader, sp.NUM_CLASSES, device))
    cpu_criterion = nn.CrossEntropyLoss(weight=criterion.weight.cpu())
    m0 = sp.metrics(sp.predict(recal.to(device), batches, device), y, fp32_pred, mel, cpu_criterion)
    log(f"{name} start ({start.name}): val F1 {m0['f1_macro']:.4f}", logfile)

    epochs = cfg["fine_tuning"]["epochs"]
    model = copy.deepcopy(recal).to(device)
    sp.set_seed(args.seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["fine_tuning"]["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = [{"epoch": 0, "lr": None, "train_loss": None, **{f"val_{k}": v for k, v in m0.items()}}]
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

    images = torch.cat([x for x, _ in batches[:2]]).cpu()
    diffs = {"selected": fused_difference(best[2], images), f"epoch{epochs}": fused_difference(model, images)}
    if max(diffs.values()) > 1e-3:
        raise CheckFailed(f"fused + TorchScript differs from the unfused model by {max(diffs.values()):.2e}")
    torch.save(best[2], MODELS / f"{name}_selected.pt")
    torch.save(model.cpu(), MODELS / f"{name}_epoch{epochs}.pt")
    last = {k[4:]: v for k, v in history[-1].items() if k.startswith("val_")}
    pd.DataFrame([{"run": name, "stage": s, **v} for s, v in
                  (("bn_recalibrated", m0), (f"selected_epoch{best[0]}", best[1]), (f"epoch{epochs}", last))]
                 ).to_csv(out / "metrics.csv", index=False)
    (out / "summary.json").write_text(json.dumps(
        {"run": name, "target": args.target, "seed": args.seed, "start": cs.rel(start), "selected_epoch": best[0],
         "recal": m0, "selected": best[1], f"epoch{epochs}": last, "fused_vs_unfused_max_abs_logit_difference": diffs},
        indent=2, default=float))
    svd = pd.read_csv(SVD / "results" / f"svd{round(args.target * 100)}_seed{args.seed}" / "metrics.csv")
    svd_sel = svd[svd["stage"].str.startswith("selected")].iloc[0]
    log(f"{name}: selected epoch {best[0]}, val F1 {best[1]['f1_macro']:.4f} (spatial SVD {svd_sel['f1_macro']:.4f}, "
        f"{svd_sel['stage']}), bal acc {best[1]['balanced_accuracy']:.4f} "
        f"(SVD {svd_sel['balanced_accuracy']:.4f}); fused difference {max(diffs.values()):.1e}", logfile)
    if {str(p): sp.sha256(p) for p in [sp.CHECKPOINT, *sp.PROTECTED[1:]]} != hashes:
        raise CheckFailed("the checkpoint, split or config changed during the run")
    log("protected files unchanged", logfile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
