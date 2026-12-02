"""Figures for the follow-up study, written to followup/results/figures/.

Usage: PYTHONPATH=src python scripts/followup_figures.py
Each figure is drawn only when its phase's runs.csv exists.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

RES = Path("followup/results")
FIG = RES / "figures"
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
                     "grid.linewidth": 0.8, "axes.axisbelow": True})


def final_rows(df):
    return df.sort_values("budget").groupby("run").tail(1)


def ci(x):
    x = np.asarray(x, float)
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0


def dot_panels(df, conds, labels, title, path, ref_cond="scratch", note=""):
    targets = [t for t in ["32-16", "16-8", "8-4", "8-64", "4-32", "2-16"] if t in set(df.target)]
    fig, axes = plt.subplots(1, len(targets), figsize=(3.3 * len(targets), 0.38 * len(conds) + 1.4),
                             sharey=True)
    axes = np.atleast_1d(axes)
    fin = final_rows(df)
    for ax, target in zip(axes, targets):
        sub = fin[fin.target == target]
        ref = sub[sub.condition == ref_cond].heldout_mean
        if len(ref):
            ax.axvline(ref.mean(), color=ORANGE, lw=2, zorder=1)
            ax.axvspan(ref.mean() - ci(ref), ref.mean() + ci(ref), color=ORANGE, alpha=0.12, lw=0)
        for i, cond in enumerate(conds):
            v = sub[sub.condition == cond].heldout_mean
            if not len(v):
                continue
            ax.errorbar(v.mean(), i, xerr=ci(v), fmt="o", ms=6, color=BLUE, ecolor=BLUE,
                        elinewidth=2, capsize=0, zorder=3, mec="white", mew=1)
        ax.set_title(f"target {target}", color=INK, fontsize=9.5)
        ax.set_xlabel("held-out score")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(conds)), labels)
    axes[0].invert_yaxis()
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    note = (note + " " if note else "") + "Dots: mean over seeds; bars: 95% CI."
    fig.text(0.01, 0.005, note,
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def dumbbell(df, conds, labels, title, path):
    targets = [t for t in ["32-16", "16-8", "8-4"] if t in set(df.target)]
    fig, axes = plt.subplots(1, len(targets), figsize=(3.3 * len(targets), 0.4 * len(conds) + 1.5), sharey=True)
    fin = final_rows(df)
    for ax, target in zip(axes, targets):
        sub = fin[fin.target == target]
        for i, cond in enumerate(conds):
            g = sub[sub.condition == cond]
            if not len(g):
                continue
            a, b = g.heldout_after_cut.mean(), g.heldout_mean.mean()
            ax.plot([a, b], [i, i], color="#c8c8c8", lw=2, zorder=1)
            ax.plot(a, i, "o", ms=8, mfc="none", mec=ORANGE, mew=2, zorder=4,
                    label="right after the cut" if i == 0 else None)
            ax.plot(b, i, "o", ms=7, color=BLUE, mec="white", mew=1, zorder=3,
                    label="after fine-tuning" if i == 0 else None)
        ax.set_title(f"target {target}", color=INK, fontsize=9.5)
        ax.set_xlabel("held-out food per game")
        ax.set_xlim(-1, 38)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(conds)), labels)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    a = RES / "phase_a" / "runs.csv"
    if a.exists():
        df = pd.read_csv(a)
        conds = ["iter_l1_orig", "oneshot_l1_orig", "oneshot_l1_hi", "oneshot_random_hi", "reinit_hi"]
        labels = ["iterative L1 (original)", "one cut, L1, orig FT", "one cut, L1, hi FT",
                  "one cut, random units, hi FT", "random init, hi FT (N frames only)"]
        dot_panels(df, conds, labels, "Phase A · feature Snake: the iterative schedule causes the gap",
                   FIG / "phase_a_controls.png",
                   note="Orange line and band: scratch at the same total budget (100k + N). Random init gets only N frames, so it is not budget-matched.")
    b = RES / "phase_b" / "runs.csv"
    if b.exists() and a.exists():
        df = pd.concat([pd.read_csv(b), pd.read_csv(a)], ignore_index=True)
        conds = ["oneshot_l1_hi", "l1_bc", "gl_group", "gl_group_bc", "gl3_group", "gl3_group_bc"]
        labels = ["plain L1", "plain L1 + bias comp.", "group lasso 1e-4", "group lasso 1e-4 + BC",
                  "group lasso 3e-4", "group lasso 3e-4 + BC"]
        dumbbell(df, conds, labels, "Phase B · feature Snake: better methods fix the starting point, not the end point",
                 FIG / "phase_b_cut_vs_finetune.png")
        dot_panels(df, conds + ["gradual"], labels + ["gradual (during training)"],
                   "Phase B · after fine-tuning, no method beats budget-matched scratch",
                   FIG / "phase_b_methods.png",
                   note="Orange line and band: scratch at the same total budget (100k + N).")
    image_tasks = [("phase_c", "phase_c", "Phase C · grid Snake"),
                   ("phase_d", "breakout", "Phase D · MinAtar Breakout"),
                   ("phase_d", "space_invaders", "Phase D · MinAtar Space Invaders")]
    for phase, task, title in image_tasks:
        path = RES / phase / "runs.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df[df.task == task] if "task" in df else df
        if df.empty:
            continue
        conds = [c for c in ["oneshot_l1", "gl_group", "gl3_group", "reinit"] if c in set(df.condition)]
        names = {"oneshot_l1": "one cut, L1", "gl_group": "group lasso 1e-4, one cut",
                 "gl3_group": "group lasso 3e-4, one cut", "reinit": "random init (N frames only)"}
        dot_panels(df, conds, [names[c] for c in conds], f"{title}: pruned vs scratch at the same total budget",
                   FIG / f"{task}_methods.png",
                   note="Orange line and band: scratch at the same total budget (T + N).")


if __name__ == "__main__":
    main()
