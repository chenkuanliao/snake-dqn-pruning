"""Collect follow-up runs into committed tables.

For each phase directory under runs_followup/, writes followup/results/<phase>/:
- runs.csv: one row per (run, selection budget) with validation and held-out scores,
  the score right after a cut (pre-fine-tune), parameters and total frames.
- summary.csv: mean/SD over seeds per condition and target, plus paired
  differences against budget-matched scratch.
- summaries/<run>.json: each run's summary without checkpoints (eval curves,
  held-out per-game scores, config).

Usage: PYTHONPATH=src python scripts/followup_collect.py phase_a [phase_b ...]
"""

import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("runs_followup")
OUT = Path("followup/results")
TASK_PREFIXES = ["breakout", "space_invaders", "asterix", "seaquest", "freeway"]
NAME = re.compile(r"^(?P<cond>.+?)_(?:(?P<target>\d+(?:-\d+)*)_)?s(?P<seed>\d+)$")


def rows_for(phase: str):
    rows = []
    for run in sorted((ROOT / phase).iterdir()):
        task, bare = phase, run.name
        for prefix in TASK_PREFIXES:
            if run.name.startswith(prefix + "_"):
                task, bare = prefix, run.name[len(prefix) + 1:]
        m = NAME.match(bare)
        if not m:
            continue
        stages = sorted(run.glob("stage*/summary.json"), key=lambda p: int(p.parent.name[5:]))
        if stages:
            summaries = [json.loads(p.read_text()) for p in stages]
        elif (run / "summary.json").is_file():
            summaries = [json.loads((run / "summary.json").read_text())]
        else:
            continue
        final = summaries[-1]
        own = sum(s["frames"] for s in summaries)
        first_eval = summaries[-1]["evals"][0] if summaries[-1]["evals"][0]["frame"] == 0 else None
        cut_info = [json.loads((p.parent / "cut.json").read_text()) for p in stages] if stages else []
        for budget, sel in final["selected"].items():
            rows.append({
                "run": run.name, "task": task, "condition": m["cond"], "target": m["target"] or final["config"]["arch"],
                "seed": int(m["seed"]), "budget": int(budget), "own_frames": own if stages else int(budget),
                "n_stages": len(summaries) if stages else 0, "selected_frame": sel["frame"],
                "arch": sel["arch"], "params": sel["params"], "val_mean": sel["val_mean"],
                "heldout_mean": sel["heldout_mean"], "heldout_sd_games": sel["heldout_sd_games"],
                "heldout_mean_length": sel["heldout_mean_length"],
                "val_after_cut": first_eval["val_mean"] if (stages and first_eval) else np.nan,
                "heldout_after_cut": final.get("heldout_initial", np.nan) if stages else np.nan,
                "val_after_first_cut": summaries[0]["evals"][0]["val_mean"] if stages else np.nan,
                "cut_method": cut_info[-1]["method"] if cut_info else "",
                "bias_comp": cut_info[-1]["bias_comp"] if cut_info else False,
                "wall_s": sum(s["wall_s"] for s in summaries),
            })
        dest = OUT / phase / "summaries"
        dest.mkdir(parents=True, exist_ok=True)
        payload = summaries if stages else summaries[0]
        (dest / f"{run.name}.json").write_text(json.dumps(payload, indent=None, default=str))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, ref_frames: int) -> pd.DataFrame:
    """Per condition/target stats; paired diff vs scratch at the matched budget."""
    df = df.copy()
    # Total experience charged to each policy.
    inherits = df["n_stages"] > 0
    df["total_frames"] = np.where(inherits, ref_frames + df["own_frames"], df["budget"])
    out = []
    scratch = df[df.condition == "scratch"]
    for (cond, target, budget), g in df.groupby(["condition", "target", "budget"]):
        row = {"condition": cond, "target": target, "budget": budget, "n": len(g),
               "total_frames": int(g.total_frames.iloc[0]), "params": int(g.params.iloc[0]),
               "heldout_mean": g.heldout_mean.mean(), "heldout_sd": g.heldout_mean.std(ddof=1),
               "val_mean": g.val_mean.mean(), "val_after_cut": g.val_after_cut.mean(),
               "heldout_after_cut": g.heldout_after_cut.mean()}
        match = scratch[(scratch.target == target) & (scratch.budget == g.total_frames.iloc[0])]
        if cond != "scratch" and len(match):
            paired = g.merge(match[["seed", "heldout_mean"]], on="seed", suffixes=("", "_scratch"))
            d = paired.heldout_mean - paired.heldout_mean_scratch
            row.update(vs_scratch_n=len(d), vs_scratch_diff=d.mean(), vs_scratch_sd=d.std(ddof=1),
                       vs_scratch_ci95=stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)),
                       vs_scratch_p=stats.ttest_rel(paired.heldout_mean, paired.heldout_mean_scratch).pvalue
                       if len(d) > 1 else np.nan)
        out.append(row)
    return pd.DataFrame(out).sort_values(["target", "condition", "budget"])


# Paired contrasts (A minus B, same seed and target) worth reporting per phase.
CONTRASTS = {
    "phase_a": [
        ("oneshot_l1_orig", "iter_l1_orig", "one cut vs iterative (same total budget)"),
        ("oneshot_l1_hi", "oneshot_l1_orig", "fine-tune recipe hi vs orig"),
        ("oneshot_l1_hi", "oneshot_random_hi", "L1 vs random ranking (hi)"),
        ("oneshot_l1_orig", "oneshot_random_orig", "L1 vs random ranking (orig)"),
        ("oneshot_l1_hi", "reinit_hi", "inherited vs random init (hi, same N)"),
        ("oneshot_l1_orig", "reinit_orig", "inherited vs random init (orig, same N)"),
    ],
    "phase_b": [
        ("gl_group_bc", "oneshot_l1_hi", "group lasso + BC vs plain one-shot L1"),
        ("gl3_group_bc", "oneshot_l1_hi", "group lasso (3e-4) + BC vs plain one-shot L1"),
        ("gl_group_bc", "gl_group", "bias compensation under group lasso"),
        ("gl3_group_bc", "gl3_group", "bias compensation under group lasso (3e-4)"),
        ("l1_bc", "oneshot_l1_hi", "bias compensation, plain reference"),
        ("gradual", "oneshot_l1_hi", "gradual vs one-shot L1"),
        ("gl3_group_bc", "reinit_hi", "group lasso (3e-4) + BC vs random init, same N"),
    ],
}
IMAGE_CONTRASTS = [
    ("oneshot_l1", "reinit", "inherited vs random init (same N)"),
    ("gl_group", "oneshot_l1", "group lasso vs plain one-shot L1"),
    ("gl_group", "reinit", "group lasso cut vs random init (same N)"),
    ("gl3_group", "oneshot_l1", "group lasso (secondary lambda) vs plain one-shot L1"),
    ("gl3_group", "reinit", "group lasso (secondary lambda) cut vs random init (same N)"),
]
CONTRASTS["phase_c"] = IMAGE_CONTRASTS
CONTRASTS["phase_d"] = IMAGE_CONTRASTS + [
    ("glx_group", "oneshot_l1", "EXPLORATORY group lasso 1e-4 vs plain one-shot L1"),
    ("glx_group", "reinit", "EXPLORATORY group lasso 1e-4 cut vs random init (same N)"),
]
# Baseline conditions borrowed from another phase (same seeds, same trainer).
BORROW = {"phase_b": ("phase_a", ["scratch", "oneshot_l1_hi", "reinit_hi", "ref"])}


def contrasts(df, pairs):
    final = df.sort_values("budget").groupby("run").tail(1)
    out = []
    for a, b, label in pairs:
        for target in sorted(final.target.unique()):
            x = final[(final.condition == a) & (final.target == target)][["seed", "heldout_mean"]]
            y = final[(final.condition == b) & (final.target == target)][["seed", "heldout_mean"]]
            m = x.merge(y, on="seed", suffixes=("_a", "_b"))
            if len(m) < 2:
                continue
            d = m.heldout_mean_a - m.heldout_mean_b
            out.append({"a": a, "b": b, "label": label, "target": target, "n": len(d),
                        "diff": d.mean(), "sd": d.std(ddof=1),
                        "ci95": stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)),
                        "p": stats.ttest_rel(m.heldout_mean_a, m.heldout_mean_b).pvalue})
    return pd.DataFrame(out)


def main(phases):
    for phase in phases:
        df = rows_for(phase)
        if phase in BORROW:
            src, conds = BORROW[phase]
            other = pd.read_csv(OUT / src / "runs.csv")
            other = other[other.condition.isin(conds)].assign(task=phase)
            df = pd.concat([df, other], ignore_index=True)
        (OUT / phase).mkdir(parents=True, exist_ok=True)
        df.to_csv(OUT / phase / "runs.csv", index=False)
        if "task" not in df:
            df["task"] = phase
        df["task"] = df["task"].fillna(phase)
        parts, cparts = [], []
        if not df.condition.str.contains("ref").any() or phase.startswith(("pilot", "gl_pilot")):
            print(f"{phase}: pilot, wrote runs.csv only ({len(df)} rows)")
            continue
        for task, sub in df.groupby("task"):
            ref_frames = int(sub[sub.condition.str.contains("ref")].budget.max())
            parts.append(summarize(sub, ref_frames).assign(task=task))
            if phase in CONTRASTS:
                cparts.append(contrasts(sub, CONTRASTS[phase]).assign(task=task))
        s = pd.concat(parts, ignore_index=True)
        s.to_csv(OUT / phase / "summary.csv", index=False, float_format="%.4f")
        with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
            print(phase)
            print(s.drop(columns=["val_mean"]).round(3).to_string(index=False))
            if cparts:
                c = pd.concat(cparts, ignore_index=True)
                c.to_csv(OUT / phase / "contrasts.csv", index=False, float_format="%.4f")
                print(c.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
