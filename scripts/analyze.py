"""Validate final experiment inputs and regenerate Phase 6 tables and figures."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, stdev

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import yaml

if __package__:
    from .aggregate import total_training_time, write_csv
    from .figures import EXPECTED_ARCHITECTURES, PRUNING_CUTS, REFERENCE_FRACTION, TRAIN_SEEDS
else:
    from aggregate import total_training_time, write_csv
    from figures import EXPECTED_ARCHITECTURES, PRUNING_CUTS, REFERENCE_FRACTION, TRAIN_SEEDS


ARCHITECTURES = {
    "baseline": ("random",),
    **EXPECTED_ARCHITECTURES,
    "matched": PRUNING_CUTS,
    "prune": PRUNING_CUTS,
    "prune_activation": PRUNING_CUTS[:1],
}
ROUTES = {
    "baseline": "Random baseline",
    "reference": "Reference",
    "sweep": "Scratch sweep",
    "matched": "Scratch matched",
    "prune": "Primary pruned",
    "prune_activation": "Activation sensitivity",
}
HELDOUT_SEEDS = tuple(range(10000, 10100))
DEATH_CAUSES = ("wall", "self", "timeout")
LENGTH_BINS = ("0–99", "100–299", "300+")
BACKENDS = ("torch", "numpy")
TIMING_METRICS = ("median", "p95")


def require(condition, context, message):
    if not condition:
        raise ValueError(f"{context}: {message}")


def number(row, field, context, *, minimum=0):
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{context}: missing or invalid {field}") from None
    require(isfinite(value) and value >= minimum, context, f"invalid {field}: {value}")
    return value


def agrees(row, field, expected, context):
    require(isclose(number(row, field, context), expected, rel_tol=1e-9, abs_tol=1e-9),
            context, f"{field} disagrees with source data")


def read_table(path):
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            require(None not in row and None not in row.values(), path.name, "malformed CSV row")
            yield row


def dense_count(arch):
    widths = (11, *map(int, arch.split("-")), 3)
    return sum((inputs + 1) * outputs for inputs, outputs in zip(widths, widths[1:]))


def length_bin(length):
    return LENGTH_BINS[0 if length < 100 else 1 if length < 300 else 2]


def load_games(path, run):
    run_id = run["run_id"]
    checkpoint = "random" if run["experiment"] == "baseline" else "final"
    with (path / run_id / "heldout.json").open(encoding="utf-8") as source:
        data = json.load(source)
    require(data["run_id"] == run_id and data["checkpoint"] == run["heldout_checkpoint"] == checkpoint,
            run_id, "wrong held-out run ID or checkpoint")
    games = data["games"]
    require(tuple(game["game_seed"] for game in games) == HELDOUT_SEEDS
            and all(type(game["game_seed"]) is int for game in games),
            run_id, "expected exactly ordered held-out seeds 10000..10099")
    counts = Counter()
    for game in games:
        length, score, cause = game["length"], game["score"], game["death_cause"]
        require(type(length) is int and type(score) is int and 0 <= score <= length
                and cause in DEATH_CAUSES, run_id, f"invalid game at seed {game['game_seed']}")
        counts[length_bin(length), cause] += 1
    run["score"] = fmean(game["score"] for game in games)
    run["length"] = fmean(game["length"] for game in games)
    run["failures"] = counts
    agrees(run, "heldout_mean_score", run["score"], run_id)
    agrees(run, "heldout_mean_length", run["length"], run_id)


def load_runs(runs_path, results_path):
    groups = defaultdict(dict)
    by_id = {}
    for row in read_table(results_path / "runs.csv"):
        experiment, arch, run_id = (row[key] for key in ("experiment", "arch", "run_id"))
        if experiment not in ARCHITECTURES or row["status"] != "done":
            continue
        require(arch in ARCHITECTURES[experiment], run_id, f"unexpected final architecture {arch}")
        require(run_id and Path(run_id).name == run_id and run_id not in {".", ".."} and run_id not in by_id,
                "runs.csv", f"invalid or duplicate run ID {run_id}")
        for field in ("train_seed", "param_count", "env_steps_own", "env_steps_total"):
            row[field] = int(row[field])
        seed = row["train_seed"]
        group = groups[experiment, arch]
        require(seed in TRAIN_SEEDS and seed not in group, run_id, f"unexpected or duplicate training seed {seed}")
        expected_count = 0 if experiment == "baseline" else dense_count(arch)
        require(row["param_count"] == expected_count, run_id, "incorrect dense parameter count")
        row["wall_time_s"] = number(row, "wall_time_s", run_id)
        if experiment != "baseline":
            row["final_checkpoint_bytes"] = int(row["final_checkpoint_bytes"])
            require(row["final_checkpoint_bytes"] > 0 and row["env_steps_own"] > 0,
                    run_id, "missing checkpoint bytes or training budget")
        else:
            require(row["env_steps_own"] == 0, run_id, "baseline cannot have training steps")
        by_id[run_id] = group[seed] = row

    ordered = {}
    for experiment, arches in ARCHITECTURES.items():
        for arch in arches:
            group = groups[experiment, arch]
            require(set(group) == set(TRAIN_SEEDS), f"{experiment}/{arch}",
                    f"expected one completed run per training seed 0..4; found {sorted(group)}")
            ordered[experiment, arch] = [group[seed] for seed in TRAIN_SEEDS]
    for run_id, run in by_id.items():
        experiment = run["experiment"]
        parent_id = run["parent_run_id"]
        if experiment in {"prune", "prune_activation"}:
            cut = PRUNING_CUTS.index(run["arch"])
            parent_key = ("prune", PRUNING_CUTS[cut - 1]) if cut else ("reference", ARCHITECTURES["reference"][0])
            expected_parent = groups[parent_key][run["train_seed"]]["run_id"]
            require(parent_id == expected_parent, run_id, "wrong same-seed pruning parent")
        else:
            require(not parent_id, run_id, "unexpected training parent")
        run["total_train_wall_time_s"] = total_training_time(run, by_id)
        load_games(runs_path, run)
    return ordered


def spread(stem, values):
    """Summarize one value per contributing training seed."""
    return {f"{stem}_mean": fmean(values) if values else None,
            f"{stem}_sd": stdev(values) if len(values) >= 2 else None}


def identity(key, group):
    experiment, arch = key
    return dict(experiment=experiment, arch=arch, param_count=group[0]["param_count"],
                n_seeds=len(group), route=ROUTES[experiment])


def unique_value(rows, field, context):
    values = {row[field] for row in rows}
    require(len(values) == 1, context, f"inconsistent {field}")
    return values.pop()


def retention_tables(groups, results):
    reference_key = ("reference", ARCHITECTURES["reference"][0])
    reference_mean = fmean([run["score"] for run in groups[reference_key]])
    threshold = REFERENCE_FRACTION * reference_mean
    retention, models = {}, []
    for key, group in groups.items():
        experiment, _ = key
        scores = [run["score"] for run in group]
        mean_score = fmean(scores)
        group_identity = identity(key, group)
        route = group_identity.pop("route")
        retention[key] = dict(**group_identity, mean_score=mean_score, sd_score=stdev(scores),
                              reference_mean=reference_mean, threshold=threshold,
                              passes=experiment != "baseline" and mean_score >= threshold, route=route)
        models.append(dict(**identity(key, group),
                           env_steps_total=unique_value(group, "env_steps_total", key),
                           **spread("length_actions", [run["length"] for run in group]),
                           **spread("checkpoint_bytes", [run["final_checkpoint_bytes"] for run in group]
                                    if experiment != "baseline" else []),
                           **spread("train_wall_time_s", [run["wall_time_s"] for run in group]
                                    if experiment != "baseline" else []),
                           **spread("total_train_wall_time_s", [run["total_train_wall_time_s"] for run in group]
                                    if experiment != "baseline" else [])))

    expected = {key for key in groups if key[0] in {"sweep", "reference"}}
    for row in read_table(results / "sweep_heldout.csv"):
        key = row["experiment"], row["arch"]
        require(key in expected, "sweep_heldout.csv", f"unexpected or duplicate group {key}")
        expected.remove(key)
        for field in ("param_count", "n_seeds", "mean_score", "sd_score", "reference_mean", "threshold"):
            agrees(row, field, retention[key][field], f"sweep_heldout.csv {key}")
        require(row["passes"] == str(retention[key]["passes"]), f"sweep_heldout.csv {key}", "wrong threshold flag")
        for run in groups[key]:
            agrees(row, f"seed_{run['train_seed']}_mean_score", run["score"], f"sweep_heldout.csv {key}")
    require(not expected, "sweep_heldout.csv", f"missing groups {sorted(expected)}")

    minima = []
    for experiment in ("sweep", "matched", "prune", "prune_activation"):
        passing = [row for key, row in retention.items() if key[0] == experiment and row["passes"]]
        smallest = min((row["param_count"] for row in passing), default=None)
        minima.append(dict(experiment=experiment, route=ROUTES[experiment],
                           smallest_passing_param_count=smallest,
                           architectures=";".join(row["arch"] for row in passing if row["param_count"] == smallest),
                           n_passing=len(passing)))
    return retention, models, minima


def matched_summary(groups, results):
    expected = {(arch, seed): (pruned, scratch) for arch in ARCHITECTURES["matched"]
                for seed, pruned, scratch in zip(TRAIN_SEEDS, groups["prune", arch], groups["matched", arch])}
    pairs = defaultdict(list)
    for row in read_table(results / "matched_pairs.csv"):
        key = row["arch"], int(row["train_seed"])
        context = f"matched_pairs.csv {key}"
        require(key in expected, context, "unexpected or duplicate pair")
        pruned, scratch = expected.pop(key)
        for route, run in (("pruned", pruned), ("scratch", scratch)):
            require(row[f"{route}_run_id"] == run["run_id"], context, f"wrong {route} run ID")
            for field in ("param_count", "env_steps_total"):
                require(int(row[field]) == run[field], context, f"{route} {field} mismatch")
            agrees(row, f"{route}_heldout_mean_score", run["score"], context)
            agrees(row, f"{route}_train_wall_time_s", run["total_train_wall_time_s"], context)
        pairs[key[0]].append((pruned["score"], scratch["score"], float(row["pruned_train_wall_time_s"]),
                              float(row["scratch_train_wall_time_s"])))
    require(not expected, "matched_pairs.csv", f"missing pairs {sorted(expected)}")
    rows = []
    for arch, values in pairs.items():
        group = groups["matched", arch]
        pruned, scratch, pruned_time, scratch_time = map(list, zip(*values))
        rows.append(dict(arch=arch, param_count=group[0]["param_count"], n_seeds=len(values),
                         env_steps_total=unique_value(group, "env_steps_total", arch),
                         **spread("pruned_score", pruned), **spread("scratch_score", scratch),
                         **spread("pruned_minus_scratch_score", [left - right for left, right in zip(pruned, scratch)]),
                         **spread("pruned_train_wall_time_s", pruned_time),
                         **spread("scratch_train_wall_time_s", scratch_time),
                         **spread("pruned_minus_scratch_train_wall_time_s",
                                  [left - right for left, right in zip(pruned_time, scratch_time)])))
    return sorted(rows, key=lambda row: row["param_count"])


def pruning_summary(groups, retention, results):
    expected = {run["run_id"]: run for key, group in groups.items() if key[0] in {"prune", "prune_activation"}
                for run in group}
    records = defaultdict(list)
    for row in read_table(results / "prune_curves.csv"):
        run_id = row["run_id"]
        require(run_id in expected, "prune_curves.csv", f"unexpected or duplicate cut run {run_id}")
        run = expected.pop(run_id)
        key = run["experiment"], run["arch"]
        cut = PRUNING_CUTS.index(run["arch"]) + 1
        require(row["parent_run_id"] == run["parent_run_id"] and row["widths_after"] == run["arch"],
                run_id, "pruning curve lineage or width mismatch")
        for field, value in (("train_seed", run["train_seed"]), ("cut", cut), ("params_after", run["param_count"]),
                             ("cumulative_env_steps", run["env_steps_total"]), ("ft_env_steps", run["env_steps_own"])):
            require(int(row[field]) == value, run_id, f"pruning curve {field} mismatch")
        previous_arch = PRUNING_CUTS[cut - 2] if cut > 1 else ARCHITECTURES["reference"][0]
        require(row["widths_before"] == previous_arch and int(row["params_before"]) == dense_count(previous_arch),
                run_id, "wrong pre-cut width or parameter count")
        before = number(row, "val_score_before_ft", run_id)
        after = number(row, "val_score_after_ft", run_id)
        agrees(run, "best_val_mean_score", after, run_id)
        records[key].append((before, after))
    require(not expected, "prune_curves.csv", f"missing cut runs {sorted(expected)}")

    summaries = {}
    for key, values in records.items():
        heldout = retention[key]
        before, after = map(list, zip(*values))
        summaries[key] = dict(**identity(key, groups[key]), cut=PRUNING_CUTS.index(key[1]) + 1,
                              env_steps_total=unique_value(groups[key], "env_steps_total", key),
                              **spread("validation_pre_ft", before), **spread("validation_post_ft", after),
                              heldout_mean=heldout["mean_score"], heldout_sd=heldout["sd_score"],
                              reference_mean=heldout["reference_mean"], threshold=heldout["threshold"],
                              retention_fraction=heldout["mean_score"] / heldout["reference_mean"]
                              if heldout["reference_mean"] else None, passes=heldout["passes"])

    rollup = results / "prune_validation.csv"
    if rollup.is_file():
        remaining = set(summaries)
        for row in read_table(rollup):
            key = row["experiment"], row["arch"]
            require(key in remaining, rollup.name, f"unexpected or duplicate group {key}")
            remaining.remove(key)
            for field in ("cut", "param_count", "n_seeds", "env_steps_total", "pre_mean", "pre_sd", "post_mean", "post_sd"):
                target = f"validation_{field.replace('_', '_ft_', 1)}" if field.startswith(("pre_", "post_")) else field
                agrees(row, field, summaries[key][target], f"{rollup.name} {key}")
        require(not remaining, rollup.name, f"missing groups {sorted(remaining)}")
    return sorted(summaries.values(), key=lambda row: (row["experiment"], row["cut"]))


def latency_summary(groups):
    rows = []
    protocol = {"warmup": 1000, "samples": 10000, "threads": 1, "affinity_count": 1}
    for key, group in groups.items():
        if key[0] == "baseline":
            continue
        timings = defaultdict(list)
        for run in group:
            run_id = run["run_id"]
            for field, expected in protocol.items():
                require(number(run, f"latency_{field}", run_id) == expected,
                        run_id, f"expected latency_{field}={expected}")
            for backend in BACKENDS:
                median = number(run, f"latency_{backend}_median_us", run_id)
                p95 = number(run, f"latency_{backend}_p95_us", run_id)
                require(0 < median <= p95, run_id, f"invalid {backend} latency percentiles")
                timings[f"latency_{backend}_median_us"].append(median)
                timings[f"latency_{backend}_p95_us"].append(p95)
        rows.append(dict(**identity(key, group), **{f"latency_{field}": value for field, value in protocol.items()},
                         **{field: value for name, values in timings.items() for field, value in spread(name, values).items()}))
    return rows


def failure_summary(groups):
    rows = []
    for key, group in groups.items():
        for bucket in LENGTH_BINS:
            seed_bin_counts = [sum(run["failures"][bucket, cause] for cause in DEATH_CAUSES) for run in group]
            for cause in DEATH_CAUSES:
                counts = [run["failures"][bucket, cause] for run in group]
                conditional = [count / total for count, total in zip(counts, seed_bin_counts) if total]
                rows.append(dict(**identity(key, group), length_bin=bucket, death_cause=cause,
                                 **spread("all_games_share", [count / len(HELDOUT_SEEDS) for count in counts]),
                                 n_conditional_seeds=len(conditional), **spread("within_bin_share", conditional)))
    return rows


def make_figure(width, height):
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def errorbar(ax, positions, rows, mean, sd, label, *, marker="o", color=None):
    ax.errorbar(positions, [row[mean] for row in rows], yerr=[row[sd] for row in rows],
                label=label, fmt=marker, color=color, capsize=2, markersize=4)


def plot_pruning(path, rows, reference):
    figure = make_figure(10, 6)
    axes = figure.subplots(2, 2, sharex="col", sharey="row", width_ratios=(3, 1))
    for column, experiment in enumerate(("prune", "prune_activation")):
        selection = [row for row in rows if row["experiment"] == experiment]
        positions = [row["cut"] for row in selection]
        validation, heldout = axes[:, column]
        validation.set_title(ROUTES[experiment])
        errorbar(validation, positions, selection, "validation_pre_ft_mean", "validation_pre_ft_sd",
                 "Immediately after cut", marker="s", color="C1")
        errorbar(validation, positions, selection, "validation_post_ft_mean", "validation_post_ft_sd",
                 "After fine-tuning", color="C0")
        errorbar(heldout, positions, selection, "heldout_mean", "heldout_sd", "Held-out final", color="C2")
        heldout.axhline(reference["mean_score"], color="0.4", linestyle=":", label="Reference mean")
        heldout.axhline(reference["threshold"], color="0.4", linestyle="--", label="90% threshold")
        heldout.set_xticks(positions, [f"{row['param_count']:,}" for row in selection])
        heldout.set_xlabel("Dense parameters remaining (cut order)")
    axes[0, 0].set_ylabel("Validation food/game")
    axes[1, 0].set_ylabel("Held-out food/game")
    for ax in axes[:, 0]:
        ax.legend(frameon=False)
    figure.suptitle("Pruning evaluation: mean ± seed SD (n=5)")
    figure.savefig(path, dpi=160)


def plot_matched(path, rows):
    figure = make_figure(8, 8)
    scores, delta, time = figure.subplots(3, 1, sharex=True)
    positions = list(range(len(rows)))
    errorbar(scores, [pos - 0.12 for pos in positions], rows, "pruned_score_mean", "pruned_score_sd", "Pruned")
    errorbar(scores, [pos + 0.12 for pos in positions], rows, "scratch_score_mean", "scratch_score_sd",
             "Scratch", marker="s")
    scores.set_ylabel("Held-out food/game")
    scores.legend(frameon=False)
    for ax, metric, label in ((delta, "score", "Paired food/game difference"),
                              (time, "train_wall_time_s", "Paired training time difference (s)")):
        stem = f"pruned_minus_scratch_{metric}"
        errorbar(ax, positions, rows, f"{stem}_mean", f"{stem}_sd", "Pruned minus scratch", color="C2")
        ax.axhline(0, color="0.5", linestyle="--")
        ax.set_ylabel(label)
        ax.legend(frameon=False)
    time.set_xticks(positions, [f"{row['param_count']:,}\n{row['env_steps_total']:,}" for row in rows])
    time.set_xlabel("Dense parameters / shared training steps")
    figure.suptitle("Matched budgets: mean ± seed SD (n=5); training time includes ancestry")
    figure.savefig(path, dpi=160)


def plot_latency(path, rows):
    figure = make_figure(10, 6)
    axes = figure.subplots(2, 2, sharex=True)
    for row_index, metric in enumerate(TIMING_METRICS):
        for column, backend in enumerate(BACKENDS):
            ax = axes[row_index, column]
            for index, (experiment, route) in enumerate(ROUTES.items()):
                selection = [row for row in rows if row["experiment"] == experiment]
                if not selection:
                    continue
                stem = f"latency_{backend}_{metric}_us"
                errorbar(ax, [row["param_count"] for row in selection], selection,
                         f"{stem}_mean", f"{stem}_sd", route, marker="os^DvX"[index], color=f"C{index}")
            ax.set_xscale("log")
            ax.set_title(f"{'PyTorch' if backend == 'torch' else 'NumPy'} {metric}")
            ax.set_ylabel("Single-state forward pass (µs)")
    for ax in axes[-1]:
        ax.set_xlabel("Dense parameters (log scale)")
    axes[0, 0].legend(frameon=False, fontsize="small")
    figure.suptitle("CPU latency: mean ± seed SD of per-policy percentiles (n=5)")
    figure.savefig(path, dpi=160)


def plot_failures(path, rows):
    groups = defaultdict(list)
    for row in rows:
        key = row["experiment"], row["param_count"], row["arch"]
        groups[key].append(row["all_games_share_mean"] * 100)
    keys = sorted(groups, key=lambda key: (list(ROUTES).index(key[0]), key[1], key[2]))
    figure = make_figure(10, max(5, len(keys) * 0.23 + 1.5))
    ax = figure.subplots()
    image = ax.imshow([groups[key] for key in keys], vmin=0, vmax=100, aspect="auto", cmap="viridis")
    ax.set_xticks(range(9), [f"{cause}\n{bucket}" for bucket in LENGTH_BINS for cause in DEATH_CAUSES])
    ax.set_yticks(range(len(keys)), [f"{ROUTES[experiment]} · {arch} ({params:,})"
                                    for experiment, params, arch in keys], fontsize="small")
    ax.set(xlabel="Death cause and applied-action length at termination", ylabel="Route · width (dense parameters)")
    figure.colorbar(image, ax=ax, label="Mean share of all held-out games (%)")
    figure.suptitle("Held-out death cause by game length (five training seeds per group)")
    figure.savefig(path, dpi=160)


def methods_summary(runs, groups, latency):
    reference = groups["reference", "64-32"][0]
    first_cut = groups["prune", PRUNING_CUTS[0]][0]
    reference_path = runs / reference["run_id"]
    with (reference_path / "config.yaml").open(encoding="utf-8") as source:
        training = yaml.safe_load(source)
    with (runs / first_cut["run_id"] / "config.yaml").open(encoding="utf-8") as source:
        pruning = yaml.safe_load(source)
    replay_file = min((reference_path / "replays" / "final").glob("*.json"))
    with replay_file.open(encoding="utf-8") as source:
        replay = json.load(source)

    fields = (
        "env_steps", "max_steps_without_food", "food_reward", "collision_reward",
        "distance_shaping", "eval_every", "buffer_size", "warmup_steps", "update_every",
        "batch_size", "target_sync_every", "gamma", "lr", "epsilon_start",
        "epsilon_end", "epsilon_decay_steps",
    )
    return {
        "grid": replay["grid"],
        "input_features": len(replay["features"][0]),
        "relative_actions": len(replay["q_values"][0]),
        "initial_snake_length": len(replay["initial_snake"]),
        "train_seeds": list(TRAIN_SEEDS),
        "validation_seeds": training["validation_seeds"],
        "heldout_seeds": list(HELDOUT_SEEDS),
        "showcase_seeds": sorted(int(path.stem) for path in replay_file.parent.glob("*.json")),
        "reference_arch": reference["arch"],
        "reference_training": {key: training[key] for key in fields},
        "sweep_architectures": list(ARCHITECTURES["sweep"]),
        "pruning_schedule": list(PRUNING_CUTS),
        "pruning_training": {key: pruning[key] for key in fields},
        "retention_fraction": REFERENCE_FRACTION,
        "latency": {key.removeprefix("latency_"): unique_value(latency, key, "benchmark")
                    for key in ("latency_warmup", "latency_samples", "latency_threads", "latency_affinity_count")},
    }


def analyze(runs, results):
    groups = load_runs(runs, results)
    retention, models, minima = retention_tables(groups, results)
    matched = matched_summary(groups, results)
    pruning = pruning_summary(groups, retention, results)
    failures = failure_summary(groups)
    latency = latency_summary(groups)
    methods = methods_summary(runs, groups, latency)

    for stem, rows in (("retention", list(retention.values())), ("model_summary", models),
                       ("retention_minima", minima), ("matched_summary", matched), ("prune_heldout", pruning),
                       ("latency_summary", latency), ("failure_by_length", failures)):
        write_csv(results / f"{stem}.csv", rows[0], rows)
    (results / "methods.json").write_text(json.dumps(methods, indent=2) + "\n", encoding="utf-8")
    figures = results / "figures"
    figures.mkdir(exist_ok=True)
    reference = retention["reference", ARCHITECTURES["reference"][0]]
    plot_pruning(figures / "prune_heldout.png", pruning, reference)
    plot_matched(figures / "matched.png", matched)
    plot_latency(figures / "latency.png", latency)
    plot_failures(figures / "failures.png", failures)
    return minima


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        minima = analyze(args.runs, args.results)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    for row in minima:
        count = row["smallest_passing_param_count"]
        label = "no qualifying architecture" if count is None else f"{count:,} parameters ({row['architectures']})"
        print(f"{row['route']}: {label}")


if __name__ == "__main__":
    main()
