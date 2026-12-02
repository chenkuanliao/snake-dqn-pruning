"""Diagnose why inherited weights help or hurt fine-tuning in each image task.

For each task, seed and target, compares the starting network of a one-shot
L1 fine-tune (the cut reference) with a random-init network of the same shape:
- dead fraction: hidden units (conv channels, dense units) whose ReLU output is
  zero on every one of the cut parent's greedy validation states
- weight RMS of the dense hidden layer, and the mean |Q| on those states
Writes followup/results/<phase>/plasticity.csv.
Usage: PYTHONPATH=src python scripts/followup_plasticity.py phase_c phase_d
"""

import json
from pathlib import Path
import sys

import pandas as pd
import torch

from followup import nets, trainer
from followup.runner import collect_states

ROOT, OUT = Path("runs_followup"), Path("followup/results")


@torch.no_grad()
def stats(model, states):
    acts = []
    x = states
    for m in model:
        x = m(x)
        if isinstance(m, torch.nn.ReLU):
            acts.append(x.reshape(x.shape[0], x.shape[1], -1).amax(dim=(0, 2)) if x.dim() > 2 else x.amax(0))
    dense = [m for m in model if isinstance(m, torch.nn.Linear)][0]
    return {"dead_conv": float((acts[0] <= 0).float().mean()), "dead_dense": float((acts[1] <= 0).float().mean()),
            "dense_w_rms": float(dense.weight.pow(2).mean().sqrt()), "mean_abs_q": float(model(states).abs().mean())}


def main(phases):
    for phase in phases:
        rows, cache = [], {}
        for run in sorted((ROOT / phase).glob("*oneshot_l1_*_s*")):
            cut = json.loads((run / "stage1" / "cut.json").read_text())
            summary = json.loads((run / "stage1" / "summary.json").read_text())
            cfg = summary["config"]
            parent_name = run.name.split("oneshot_l1_")[0] + "ref_s" + run.name.rsplit("_s", 1)[1]
            parent, ck = trainer.load(ROOT / phase / parent_name / "checkpoints" / f"best_{cfg['steps'] * 2}.pt")
            if parent_name not in cache:  # the three targets share one parent's states
                cache[parent_name] = collect_states(parent, cfg["env"], cfg["val_seeds"][:10], max_states=2048).float()
            states = cache[parent_name]
            small = nets.cut(parent, ck["net"], cut["keep"])
            torch.manual_seed(0)
            fresh = nets.build(ck["net"], cut["arch"])
            task = run.name.split("_oneshot")[0] if phase == "phase_d" else phase
            for kind, m in (("pruned", small), ("random", fresh)):
                rows.append({"task": task, "run": run.name, "target": cut["arch"], "init": kind, **stats(m, states)})
        df = pd.DataFrame(rows)
        df.to_csv(OUT / phase / "plasticity.csv", index=False, float_format="%.4f")
        print(df.groupby(["task", "target", "init"])[["dead_conv", "dead_dense", "dense_w_rms", "mean_abs_q"]].mean().round(3))


if __name__ == "__main__":
    main(sys.argv[1:])
