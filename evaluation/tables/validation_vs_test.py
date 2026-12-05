"""Validation vs held-out test, for the setting of each method chosen on validation (evaluation/test_protocol.md).

Mean of the 3 seeds where a setting has 3 (seeds 42, 1, 2; for block / branch pruning and SVD 2x, seed 42 comes from
the first session and seeds 1, 2 from the *_seeds session). Change vs FP32 in points; "k/3" = number of runs whose
change is significant (paired bootstrap vs the FP32 model of the same session, p < 0.05). Speed-up and energy are the
CPU measurements (the same for both splits: they do not depend on the images).

Writes evaluation/tables/validation_vs_test.{md,csv}.
Usage: python evaluation/tables/validation_vs_test.py
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S = {"Q": "quantization/ptq/results/evaluation", "QS": "quantization/qat/results/evaluation_seeds",
     "U": "pruning/unstructured/results/evaluation", "F": "pruning/structured/filter/results/evaluation",
     "B": "pruning/structured/whole_block/results/evaluation",
     "BS": "pruning/structured/whole_block/results/evaluation_seeds",
     "R": "pruning/structured/residual_branch/results/evaluation",
     "RS": "pruning/structured/residual_branch/results/evaluation_seeds",
     "L": "low_rank/spatial_svd/results/evaluation", "LS": "low_rank/spatial_svd/results/evaluation_seeds",
     "I": "low_rank/spatial_svd/results/evaluation_int8"}
ROWS = [
    ("FP32 baseline", [("Q", "fp32")]),
    ("FP32 control (+10 epochs, no compression)", [("F", "control_seed42"), ("F", "control_seed1"), ("F", "control_seed2")]),
    ("Weight-only INT8, per-channel", [("Q", "weight_only_per_channel")]),
    ("Static PTQ INT8 (calibration seed 42)", [("Q", "ptq_static")]),
    ("QAT INT8", [("QS", "qat"), ("QS", "qat_seed1"), ("QS", "qat_seed2")]),
    ("Unstructured pruning 70%", [("U", "sparse70_seed42"), ("U", "sparse70_seed1"), ("U", "sparse70_seed2")]),
    ("Filter pruning 10%", [("F", "pruned10_seed42"), ("F", "pruned10_seed1"), ("F", "pruned10_seed2")]),
    ("Whole-block pruning, 2 blocks", [("B", "blocks2_seed42"), ("BS", "blocks2_seed1"), ("BS", "blocks2_seed2")]),
    ("Residual-branch pruning, 2 branches", [("R", "branches2_seed42"), ("RS", "branches2_seed1"),
                                             ("RS", "branches2_seed2")]),
    ("Spatial SVD 2x", [("L", "svd200_seed42"), ("LS", "svd200_seed1"), ("LS", "svd200_seed2")]),
    ("Spatial SVD 2x + static PTQ (final model)", [("I", f"svd200_seed{s}_ptq") for s in (42, 1, 2)]),
    ("Spatial SVD 2x + QAT", [("I", f"svd200_seed{s}_qat") for s in (42, 1, 2)]),
]
METRICS = [("f1_macro", "Macro F1"), ("balanced_accuracy", "Balanced acc."), ("accuracy", "Accuracy"),
           ("auc_macro", "Macro AUC"), ("melanoma_recall", "Melanoma recall")]


def table(session, split, kind):
    folder = ROOT / (S[session] + ("_test" if split == "test" else ""))
    return pd.read_csv(folder / "comparison" / kind / f"table_{split}.csv").set_index("model")


def main():
    out = []
    for label, runs in ROWS:
        row = {"model": label, "seeds": len(runs)}
        for split in ("validation", "test"):
            perf = [table(s, split, "performance").loc[m] for s, m in runs]
            for key, _ in METRICS:
                row[f"{key}_{split}"] = 100 * sum(p[key] for p in perf) / len(perf)
                if label != "FP32 baseline":
                    row[f"{key}_change_{split}"] = 100 * sum(p[f"{key}_change_vs_fp32"] for p in perf) / len(perf)
                    row[f"{key}_significant_{split}"] = sum(p[f"{key}_paired_bootstrap_p"] < 0.05 for p in perf)
        eff = [table(s, "validation", "efficiency").loc[m] for s, m in runs]
        env = [table(s, "validation", "environment").loc[m] for s, m in runs]
        row["speedup_1t"] = sum(e["speedup_vs_fp32_1t"] for e in eff) / len(eff)
        row["size_mb"] = sum(e["size_mb"] for e in eff) / len(eff)
        row["energy_change_pct"] = sum(e["energy_wh_per_1000_change_vs_fp32_pct"] for e in env) / len(env)
        out.append(row)
    t = pd.DataFrame(out)
    t.round(3).to_csv(HERE / "validation_vs_test.csv", index=False)

    def cell(r, key, split):
        value = f"{r[f'{key}_{split}']:.2f}"
        if r["model"] == "FP32 baseline":
            return value
        k = int(r[f"{key}_significant_{split}"])
        mark = f", **{k}/{r['seeds']}**" if k else ""
        return f"{value} ({r[f'{key}_change_{split}']:+.2f}{mark})"

    md = ["# Validation vs held-out test: chosen setting of each method", "",
          "Validation n = 1,532, test n = 1,502 (never used before this evaluation; evaluation/test_protocol.md). "
          "Mean of 3 seeds where the setting has 3. In brackets: change vs FP32 in points and, in bold, the number of "
          "runs whose change is significant (paired bootstrap, p < 0.05). Speed-up, size and energy: CPU, the same "
          "on both splits.", ""]
    for key, title in METRICS[:2] + METRICS[2:3]:
        md += [f"## {title}", "", "| Model | Seeds | Validation | Test |", "|---|---|---|---|"]
        md += [f"| {r['model']} | {r['seeds']} | {cell(r, key, 'validation')} | {cell(r, key, 'test')} |"
               for _, r in t.iterrows()]
        md.append("")
    md += ["## Other test metrics and efficiency", "",
           "| Model | Macro AUC (test) | Melanoma recall (test) | Speed-up, 1 thread | Size (MB) | Energy vs FP32 |",
           "|---|---|---|---|---|---|"]
    md += [f"| {r['model']} | {cell(r, 'auc_macro', 'test')} | {cell(r, 'melanoma_recall', 'test')} | "
           f"{r['speedup_1t']:.2f}× | {r['size_mb']:.1f} | {r['energy_change_pct']:+.0f}% |" for _, r in t.iterrows()]
    (HERE / "validation_vs_test.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
