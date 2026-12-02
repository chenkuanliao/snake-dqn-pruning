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
        conds = [c for c in ["oneshot_l1", "gl_group", "gl3_group", "glx_group", "reinit"] if c in set(df.condition)]
        names = {"oneshot_l1": "one cut, L1", "gl_group": "group lasso 1e-4, one cut",
                 "gl3_group": "group lasso 3e-4, one cut",
                 "glx_group": "group lasso 1e-4 (exploratory)", "reinit": "random init (N frames only)"}
        dot_panels(df, conds, [names[c] for c in conds], f"{title}: pruned vs scratch at the same total budget",
                   FIG / f"{task}_methods.png",
                   note="Orange line and band: scratch at the same total budget (T + N).")
    overview()


# Width fraction of each target relative to its task's reference.
FRACTION = {"32-16": "1/2", "16-8": "1/4", "8-4": "1/8", "8-64": "1/2", "4-32": "1/4", "2-16": "1/8"}
TASKS = [  # (label, summary csv, task, plain condition, group-lasso condition, scratch budget at T)
    ("feature Snake", "phase_b", "phase_b", "oneshot_l1_hi", "gl_group", 100_000),
    ("grid Snake", "phase_c", "phase_c", "oneshot_l1", "gl_group", 1_000_000),
    ("Breakout", "phase_d", "breakout", "oneshot_l1", "glx_group", 2_000_000),
    ("Space Invaders", "phase_d", "space_invaders", "oneshot_l1", "glx_group", 2_000_000),
]


def overview():
    """Two summary figures across all tasks, aligned by target width fraction."""
    rows = []
    for label, phase, task, plain, gl, t_budget in TASKS:
        path = RES / phase / "summary.csv"
        if not path.exists():
            return
        s = pd.read_csv(path)
        s = s[s.task == task]
        ref = s[s.condition.isin(["ref"])].heldout_mean
        ref = ref.iloc[0] if len(ref) else pd.read_csv(RES / "phase_a" / "summary.csv").query("condition == 'ref'").heldout_mean.iloc[0]
        for target, frac in FRACTION.items():
            sc = s[(s.condition == "scratch") & (s.target == target) & (s.budget == t_budget)]
            if sc.empty:
                continue
            row = {"task": label, "frac": frac, "retention": sc.heldout_mean.iloc[0] / ref}
            for kind, cond in (("plain", plain), ("gl", gl)):
                r = s[(s.condition == cond) & (s.target == target)]
                if len(r):
                    row[f"{kind}_diff"] = r.vs_scratch_diff.iloc[0]
                    row[f"{kind}_ci"] = r.vs_scratch_ci95.iloc[0]
                    row[f"{kind}_rel"] = r.vs_scratch_diff.iloc[0] / ref
                    row[f"{kind}_ci_rel"] = r.vs_scratch_ci95.iloc[0] / ref
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "overview.csv", index=False, float_format="%.4f")
    order = ["1/2", "1/4", "1/8"]
    labels = [t[0] for t in TASKS]

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    colors = [BLUE, ORANGE, AQUA, "#6a4ce2"]
    ends = {}
    for color, label in zip(colors, labels):
        d = df[df.task == label].set_index("frac").reindex(order)
        ax.plot(range(3), d.retention * 100, "-o", color=color, lw=2, ms=6, mec="white", mew=1)
        ends[label] = d.retention.iloc[-1] * 100
    placed = []  # spread end labels at least 7 points apart, top to bottom
    for label, y in sorted(ends.items(), key=lambda kv: -kv[1]):
        y_label = min([y] + [p - 7 for p in placed[-1:]])
        placed.append(y_label)
        ax.annotate(label, (2, y), xytext=(2.12, y_label), textcoords="data", va="center", color=INK, fontsize=8.5)
    ax.set_xticks(range(3), [f"{o} width" for o in order])
    ax.set_xlim(-0.2, 2.9)
    ax.set_ylim(0, 115)
    ax.set_ylabel("scratch score, % of reference")
    ax.set_title("Network size barely matters with hand-built features; it matters on images",
                 loc="left", fontsize=10, color=INK)
    fig.text(0.01, 0.01, "Scratch trained for the reference's budget; held-out mean over seeds.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "overview_capacity.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.4), sharey=True)
    for ax, label in zip(axes, labels):
        d = df[df.task == label].set_index("frac").reindex(order)
        ax.axhline(0, color=GRAY, lw=1)
        for k, (kind, color, name) in enumerate((("plain", BLUE, "one cut, L1"),
                                                  ("gl", ORANGE, "one cut, group lasso"))):
            x = np.arange(3) + (k - 0.5) * 0.18
            ax.errorbar(x, d[f"{kind}_rel"] * 100, yerr=d[f"{kind}_ci_rel"] * 100, fmt="o", color=color,
                        ms=6, mec="white", mew=1, elinewidth=2, capsize=0, label=name)
        ax.set_xticks(range(3), order)
        ax.set_xlabel("target width")
        ax.set_title(label, color=INK, fontsize=9.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("pruned − scratch, % of reference")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Pruned minus budget-matched scratch (95% CI over seeds)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.text(0.01, 0.01, "Group lasso: lambda 1e-4 in every task (exploratory arm on MinAtar). Above zero means pruning wins.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(FIG / "overview_pruned_vs_scratch.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
