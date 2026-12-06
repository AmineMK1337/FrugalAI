"""Redraw the comparison plots of every evaluation session with the seeds of one setting averaged into ONE entry
(rule: an evaluation plot shows one seed or the mean of the seeds, never several seeds side by side).

For each session folder (validation and its *_test twin), the models of run_info.json are grouped by name without the
seed (qat, qat_seed1, qat_seed2 -> qat; svd200_seed42_ptq, svd200_seed1_ptq, ... -> svd200_ptq). Settings with 2 or
more runs in the session become one entry, the mean of those runs, labelled with its seeds; single runs stay as they
are. Only the comparison plots (<session>/comparison/*) are redrawn; the per-model plots (one seed each) and every
CSV are left unchanged. Sessions that hold seeds 1 and 2 only (evaluation_seeds) show the mean of those two seeds;
the 3-seed means are in the tables (evaluation/tables) and the README.

Usage: python evaluation/replot_seed_means.py [--split validation test]
"""
import argparse
import importlib.util
import json
import re
import sys
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ["low_rank/spatial_svd/results/evaluation_int8", "quantization/ptq/results/evaluation",
            "quantization/qat/results/evaluation_seeds", "pruning/unstructured/results/evaluation",
            "pruning/structured/filter/results/evaluation", "pruning/structured/whole_block/results/evaluation",
            "pruning/structured/whole_block/results/evaluation_seeds",
            "pruning/structured/residual_branch/results/evaluation",
            "pruning/structured/residual_branch/results/evaluation_seeds",
            "low_rank/spatial_svd/results/evaluation", "low_rank/spatial_svd/results/evaluation_seeds",
            "low_rank/tucker2/results/evaluation"]


def setting(model):
    return re.sub(r"_seed\d+", "", model)


def groups_of(models):
    by_setting = OrderedDict()
    for m in models:
        by_setting.setdefault(setting(m), []).append(m)
    return {f"{base}_mean{len(runs)}": runs for base, runs in by_setting.items() if len(runs) > 1}


def main(splits):
    spec = importlib.util.spec_from_file_location("plot_results", ROOT / "evaluation" / "plot_results.py")
    pr = importlib.util.module_from_spec(spec)
    sys.argv = sys.argv[:1]
    spec.loader.exec_module(pr)
    for split in splits:
        for session in SESSIONS:
            folder = ROOT / (session + ("_test" if split == "test" else ""))
            models = json.loads((folder / "run_info.json").read_text())["models"]
            groups = groups_of(models)
            print(f"{split}: {folder.relative_to(ROOT)}: {len(models)} models, "
                  f"{', '.join(f'{g} = {r}' for g, r in groups.items()) or 'no seeds to average'}", flush=True)
            pr.main(split, folder, models, groups=groups, per_model=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", nargs="+", default=["validation", "test"], choices=["validation", "test"])
    main(parser.parse_args().split)
