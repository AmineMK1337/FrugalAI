"""Comparison plots of the test sessions with the seeds of each model averaged into ONE entry ("mean of N seeds").

evaluate.py draws every run of a session as its own entry; for the test sessions (evaluation/test_protocol.md) the
comparison plots are redrawn here with evaluation/plot_results.py's `groups=` option, so no plot shows several seeds
of the same model side by side. Per-model plots (one seed each) are left as evaluate.py wrote them.

Only seeds evaluated in the same session can be averaged in its plots (e.g. block pruning: seed 42 is in
evaluation_test, seeds 1 and 2 in evaluation_seeds_test); the mean over all 3 seeds is in the comparison tables.

Usage: python evaluation/plot_test_groups.py
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def seeds(base, ss):
    return [f"{base}_seed{s}" for s in ss]


SESSIONS = {
    "low_rank/spatial_svd/results/evaluation_int8_test": {
        "svd200_ptq_mean3": [f"svd200_seed{s}_ptq" for s in (42, 1, 2)],
        "svd200_qat_mean3": [f"svd200_seed{s}_qat" for s in (42, 1, 2)]},
    "quantization/ptq/results/evaluation_test": {},
    "quantization/qat/results/evaluation_seeds_test": {"qat_mean3": ["qat", "qat_seed1", "qat_seed2"]},
    "pruning/unstructured/results/evaluation_test": {"sparse70_mean3": seeds("sparse70", (42, 1, 2))},
    "pruning/structured/filter/results/evaluation_test": {"control_mean3": seeds("control", (42, 1, 2)),
                                                          "pruned10_mean3": seeds("pruned10", (42, 1, 2))},
    "pruning/structured/whole_block/results/evaluation_test": {},
    "pruning/structured/whole_block/results/evaluation_seeds_test": {
        "control_mean2": seeds("control", (1, 2)), **{f"blocks{k}_mean2": seeds(f"blocks{k}", (1, 2))
                                                     for k in range(1, 6)}},
    "pruning/structured/residual_branch/results/evaluation_test": {},
    "pruning/structured/residual_branch/results/evaluation_seeds_test": {
        "control_mean2": seeds("control", (1, 2)), **{f"branches{k}_mean2": seeds(f"branches{k}", (1, 2))
                                                     for k in range(1, 9)}},
    "low_rank/spatial_svd/results/evaluation_test": {},
    "low_rank/spatial_svd/results/evaluation_seeds_test": {"svd200_mean2": seeds("svd200", (1, 2))},
}


def plot_results():
    spec = importlib.util.spec_from_file_location("plot_results", ROOT / "evaluation" / "plot_results.py")
    module = importlib.util.module_from_spec(spec)
    sys.argv = sys.argv[:1]
    spec.loader.exec_module(module)
    return module


def main():
    for folder, groups in SESSIONS.items():
        results = ROOT / folder
        models = json.loads((results / "run_info.json").read_text())["models"]
        pr = plot_results()  # fresh module: STYLE is changed by each call
        for m in models:
            pr.add_style(m)
        if "qat" in pr.STYLE:  # the seed-42 QAT model has no seed in its name
            pr.STYLE["qat"] = dict(pr.STYLE["qat"], label="INT8 QAT (seed 42)", short="INT8\nQAT s42")
        pr.main("test", results, models, groups=groups, per_model=False)


if __name__ == "__main__":
    main()
