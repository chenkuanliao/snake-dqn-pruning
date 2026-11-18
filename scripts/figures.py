"""Plot dense DQN architecture scores and write a threshold table from runs.csv."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import fmean, stdev

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


SCORE_COLUMNS = {"validation": "best_val_mean_score", "heldout": "heldout_mean_score"}
TRAIN_SEEDS = tuple(range(5))
REFERENCE_FRACTION = 0.9
SWEEP_WIDTHS = (4, 8, 16, 32, 64)
EXPECTED_ARCHITECTURES = {
    "reference": ["64-32"],
    "sweep": [
        *(str(width) for width in SWEEP_WIDTHS),
        *(f"{first}-{second}" for first, second in product(SWEEP_WIDTHS, repeat=2)),
    ],
}


@dataclass(frozen=True)
class ArchitectureScores:
    experiment: str
    arch: str
    param_count: int
    seed_means: tuple[float, ...]

    @property
    def hidden_layers(self) -> int:
        return len(self.arch.split("-"))

    @property
    def mean_score(self) -> float:
        return fmean(self.seed_means)

    @property
    def sd_score(self) -> float:
        return stdev(self.seed_means)


def summarize_sweep(
    path: Path, split: str, expected: dict[str, list[str]],
) -> list[ArchitectureScores]:
    score_column = SCORE_COLUMNS[split]
    groups = {
        (experiment, arch): defaultdict(list)
        for experiment, architectures in expected.items()
        for arch in architectures
    }
    counts = defaultdict(set)
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {"experiment", "arch", "param_count", "train_seed", "status", score_column}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"runs.csv is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            experiment = row["experiment"]
            if experiment not in expected:
                continue
            group = (experiment, row["arch"])
            context = f"runs.csv line {reader.line_num} ({experiment}/{row['arch']})"
            if group not in groups:
                raise ValueError(f"{context}: architecture is absent from the experiment config")
            try:
                seed = int(row["train_seed"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{context}: invalid training seed {row['train_seed']!r}") from error
            if seed not in TRAIN_SEEDS:
                raise ValueError(f"{context}: expected training seeds 0..4, found {seed}")
            if row["status"] != "done":
                continue
            try:
                count = int(row["param_count"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{context}: invalid trained parameter count {row['param_count']!r}"
                ) from error
            widths = [11, *map(int, row["arch"].split("-")), 3]
            expected_count = sum((a + 1) * b for a, b in zip(widths, widths[1:]))
            if count != expected_count:
                raise ValueError(f"{context}: expected {expected_count} dense parameters, found {count}")
            counts[group].add(count)
            if not row[score_column]:
                continue
            try:
                score = float(row[score_column])
            except ValueError as error:
                raise ValueError(f"{context}: invalid {score_column} {row[score_column]!r}") from error
            if not isfinite(score):
                raise ValueError(f"{context}: {score_column} must be finite")
            if seed in groups[group]:
                raise ValueError(f"{context}: duplicate completed score for seed {seed}")
            groups[group][seed].append(score)

    incomplete = []
    summaries = []
    for (experiment, arch), seed_scores in groups.items():
        group_counts = counts[experiment, arch]
        if len(group_counts) > 1:
            raise ValueError(f"{experiment}/{arch}: inconsistent trained parameter counts {sorted(group_counts)}")
        missing_seeds = [seed for seed in TRAIN_SEEDS if seed not in seed_scores]
        if missing_seeds:
            incomplete.append(f"{experiment}/{arch} missing seeds {', '.join(map(str, missing_seeds))}")
            continue
        summaries.append(ArchitectureScores(
            experiment, arch, next(iter(group_counts)),
            tuple(fmean(seed_scores[seed]) for seed in TRAIN_SEEDS),
        ))
    if incomplete:
        details = "\n  ".join(incomplete)
        raise ValueError(f"incomplete {split} coverage for completed runs with {score_column}:\n  {details}")
    return sorted(summaries, key=lambda row: (row.experiment, row.hidden_layers, row.param_count, row.arch))


def write_threshold_table(
    path: Path, rows: list[ArchitectureScores], reference_mean: float,
) -> None:
    seed_columns = [f"seed_{seed}_mean_score" for seed in TRAIN_SEEDS]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow([
            "experiment", "arch", "param_count", "n_seeds", "mean_score", "sd_score",
            "reference_mean", "threshold", "passes", "n_hidden_layers", *seed_columns,
        ])
        threshold = REFERENCE_FRACTION * reference_mean
        for row in rows:
            writer.writerow([
                row.experiment, row.arch, row.param_count, len(row.seed_means), row.mean_score,
                row.sd_score, reference_mean, threshold, row.mean_score >= threshold,
                row.hidden_layers, *row.seed_means,
            ])


def plot_sweep(
    path: Path, rows: list[ArchitectureScores], reference_mean: float, split: str,
) -> None:
    figure = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(2, 2, height_ratios=(1, 0.15))
    left = figure.add_subplot(grid[0, 0])
    right = figure.add_subplot(grid[0, 1], sharex=left, sharey=left)
    right.tick_params(labelleft=False)
    cutoff = REFERENCE_FRACTION * reference_mean
    threshold_color = "#555555"
    sweep_color = "#0072B2"
    reference_color = "#A23969"
    for depth, label, ax in (
        (1, "One hidden layer", left), (2, "Two hidden layers", right),
    ):
        ax.set_title(label)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda count, _: f"{count:,.0f}"))
        ax.grid(axis="y", color="#dddddd", linewidth=0.7)
        ax.axhline(cutoff, color=threshold_color, linestyle="--", linewidth=1.2)
        for experiment, color, marker in (
            ("sweep", sweep_color, "o"), ("reference", reference_color, "D"),
        ):
            group = [row for row in rows if row.hidden_layers == depth and row.experiment == experiment]
            if not group:
                continue
            ax.scatter(
                [row.param_count for row in group for _ in row.seed_means],
                [mean for row in group for mean in row.seed_means],
                color=color, s=21, alpha=0.45, linewidths=0, zorder=3,
            )
            ax.errorbar(
                [row.param_count for row in group], [row.mean_score for row in group],
                yerr=[row.sd_score for row in group], fmt=marker, color=color,
                markerfacecolor="white", markersize=6, capsize=3, linewidth=1.2,
                zorder=4 if experiment == "sweep" else 5,
            )
    smallest = min(row.param_count for row in rows)
    largest = max(row.param_count for row in rows)
    left.set_xlim(smallest / 1.2, largest * 1.2)
    left.set_ylabel("Mean food per game")
    title = "Validation scores (descriptive)" if split == "validation" else "Held-out scores"
    figure.suptitle(title, fontweight="bold")
    footer = figure.add_subplot(grid[1, :])
    footer.set_axis_off()
    footer.text(0.5, 1, "Trained dense parameters (log scale)", ha="center", va="top")
    footer.legend(handles=[
        Line2D([], [], color=sweep_color, marker="o", markerfacecolor="white",
               linestyle="none", label="Sweep mean ± 1 SD"),
        Line2D([], [], color=reference_color, marker="D", markerfacecolor="white",
               linestyle="none", label="Reference mean ± 1 SD"),
        Line2D([], [], color="#555555", alpha=0.55, marker="o", linestyle="none", label="Seed mean"),
        Line2D([], [], color=threshold_color, linestyle="--", label=f"90% of reference ({cutoff:.2f})"),
    ], loc="lower center", ncols=4, frameon=False, borderaxespad=0)
    figure.savefig(path, dpi=180)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument(
        "--split", choices=SCORE_COLUMNS, default="validation",
        help="validation is descriptive; heldout is used for the experimental threshold",
    )
    args = parser.parse_args()
    try:
        rows = summarize_sweep(args.results / "runs.csv", args.split, EXPECTED_ARCHITECTURES)
        reference_mean = next(row.mean_score for row in rows if row.experiment == "reference")
        stem = f"sweep_{args.split}"
        figures = args.results / "figures"
        figures.mkdir(exist_ok=True)
        plot_sweep(figures / f"{stem}.png", rows, reference_mean, args.split)
        write_threshold_table(args.results / f"{stem}.csv", rows, reference_mean)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
