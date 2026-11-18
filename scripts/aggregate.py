"""Build analysis tables from raw run records without loading model weights."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import fmean, stdev


META_FIELDS = (
    "run_id", "experiment", "arch", "param_count", "train_seed", "parent_run_id",
    "env_steps_own", "env_steps_total", "git_commit", "python", "torch", "threads_used",
    "started_at", "finished_at", "wall_time_s", "status",
)
SUMMARY_FIELDS = ("mean_score", "std_score", "mean_length", "frac_wall", "frac_self", "frac_timeout")
VALIDATION_FIELDS = (
    "best_val_env_step", "best_val_checkpoint",
    *(f"best_val_{field}" for field in SUMMARY_FIELDS),
)
HELDOUT_FIELDS = ("heldout_checkpoint", *(f"heldout_{field}" for field in SUMMARY_FIELDS))
ARCH_FIELDS = (
    "experiment", "arch", "n_runs", "n_seeds",
    "n_validation_runs", "n_validation_seeds", "val_mean_score", "val_std_score",
    "n_heldout_runs", "n_heldout_seeds", "heldout_mean_score", "heldout_std_score",
)
PRUNE_FIELDS = (
    "run_id", "parent_run_id", "train_seed", "cut", "widths_before", "widths_after",
    "params_before", "params_after", "removed_neurons", "ranking_method",
    "val_score_before_ft", "val_score_after_ft", "ft_env_steps", "cumulative_env_steps",
    "checkpoint",
)
MATCHED_FIELDS = (
    "arch", "param_count", "train_seed", "env_steps_total", "pruned_run_id", "scratch_run_id",
    "pruned_best_val_mean_score", "scratch_best_val_mean_score",
    "pruned_heldout_mean_score", "scratch_heldout_mean_score",
    "pruned_final_checkpoint_bytes", "scratch_final_checkpoint_bytes",
    "pruned_train_wall_time_s", "scratch_train_wall_time_s",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as source:
        # A training process can still be appending the final line.
        return [row for row in csv.DictReader(source) if None not in row.values()]


def write_csv(path: Path, fields, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def best_validation(path: Path) -> dict:
    rows = [row for row in read_csv(path) if row["val_mean_score"] and row["env_step"]]
    if not rows:
        return {}
    best = max(rows, key=lambda row: (float(row["val_mean_score"]), -int(row["env_step"])))
    return {
        "best_val_env_step": best["env_step"],
        "best_val_checkpoint": best["checkpoint"],
        **{
            f"best_val_{field}": best[field if field.startswith("frac_") else f"val_{field}"]
            for field in SUMMARY_FIELDS
        },
    }


def latency_fields(record: dict, prefix: str = "latency") -> dict:
    """Preserve timing units and backend names from the latency record."""
    fields = {}
    for key, value in record.items():
        column = f"{prefix}_{key}"
        if isinstance(value, dict):
            fields.update(latency_fields(value, column))
        else:
            fields[column] = json.dumps(value) if isinstance(value, list) else value
    return fields


def summarize_run(path: Path, meta: dict) -> dict:
    row = {**meta, **best_validation(path / "evals.csv")}
    heldout_path = path / "heldout.json"
    if heldout_path.is_file():
        heldout = read_json(heldout_path)
        row.update({field: heldout[field.removeprefix("heldout_")] for field in HELDOUT_FIELDS})
    latency_path = path / "latency.json"
    if latency_path.is_file():
        row.update(latency_fields(read_json(latency_path)))
    final = path / "checkpoints" / "final.pt"
    if final.is_file():
        row["final_checkpoint_bytes"] = final.stat().st_size
    return row


def score_by_seed(rows: list[dict], score_field: str, count_prefix: str, score_prefix: str) -> dict:
    """Give each seed equal weight and report sample spread across seeds."""
    scores = defaultdict(list)
    for row in rows:
        if row.get(score_field) not in (None, ""):
            scores[row["train_seed"]].append(float(row[score_field]))
    seed_means = [fmean(values) for values in scores.values()]
    return {
        f"n_{count_prefix}_runs": sum(map(len, scores.values())),
        f"n_{count_prefix}_seeds": len(seed_means),
        f"{score_prefix}_mean_score": fmean(seed_means) if seed_means else None,
        f"{score_prefix}_std_score": stdev(seed_means) if len(seed_means) >= 2 else None,
    }


def summarize_architectures(runs: list[dict]):
    groups = defaultdict(list)
    for row in runs:
        if row["status"] == "done":
            groups[row["experiment"], row["arch"]].append(row)
    for (experiment, arch), rows in sorted(groups.items()):
        yield {
            "experiment": experiment,
            "arch": arch,
            "n_runs": len(rows),
            "n_seeds": len({row["train_seed"] for row in rows}),
            **score_by_seed(rows, "best_val_mean_score", "validation", "val"),
            **score_by_seed(rows, "heldout_mean_score", "heldout", "heldout"),
        }


def total_training_time(run: dict, by_id: dict[str, dict]) -> float:
    lineage = [float(run["wall_time_s"])]
    seen = {run["run_id"]}
    while parent_id := run["parent_run_id"]:
        parent = by_id.get(parent_id)
        if parent_id in seen or parent is None or parent["status"] != "done":
            raise ValueError(f"invalid completed ancestry for {run['run_id']}: {parent_id}")
        if run["env_steps_total"] != run["env_steps_own"] + parent["env_steps_total"]:
            raise ValueError(f"incorrect ancestor budget in {run['run_id']}")
        lineage.append(float(parent["wall_time_s"]))
        seen.add(parent_id)
        run = parent
    if run["env_steps_total"] != run["env_steps_own"]:
        raise ValueError(f"incorrect root budget in {run['run_id']}")
    return sum(lineage)


def matched_pairs(runs: list[dict]):
    by_id = {run["run_id"]: run for run in runs}
    by_arch_and_seed = {}
    for run in runs:
        if run["status"] != "done" or run["experiment"] not in {"matched", "prune"}:
            continue
        key = run["experiment"], run["arch"], run["train_seed"]
        if key in by_arch_and_seed:
            raise ValueError(f"duplicate pairing candidate: {key}")
        by_arch_and_seed[key] = run

    for (experiment, arch, seed), scratch in sorted(by_arch_and_seed.items()):
        if experiment != "matched":
            continue
        pruned = by_arch_and_seed.get(("prune", arch, seed))
        if (
            pruned is None or not pruned["parent_run_id"] or scratch["parent_run_id"] is not None
            or scratch["env_steps_own"] != scratch["env_steps_total"]
            or pruned["env_steps_total"] != scratch["env_steps_total"]
            or pruned["param_count"] != scratch["param_count"]
        ):
            raise ValueError(f"{scratch['run_id']} has no same-width, same-budget pruning pair")
        yield {
            "arch": arch, "param_count": scratch["param_count"], "train_seed": seed,
            "env_steps_total": scratch["env_steps_total"],
            **{
                f"{route}_{field}": run.get(field)
                for route, run in (("pruned", pruned), ("scratch", scratch))
                for field in ("run_id", "best_val_mean_score", "heldout_mean_score", "final_checkpoint_bytes")
            },
            "pruned_train_wall_time_s": total_training_time(pruned, by_id),
            "scratch_train_wall_time_s": total_training_time(scratch, by_id),
        }


def aggregate(runs: Path, results: Path) -> None:
    run_rows = []
    prune_rows = []
    for meta_path in sorted(runs.glob("*/meta.json")):
        meta = read_json(meta_path)
        run_rows.append(summarize_run(meta_path.parent, meta))
        lineage = {key: meta[key] for key in ("run_id", "parent_run_id", "train_seed")}
        prune_rows.extend({**cut, **lineage} for cut in read_csv(meta_path.parent / "prune_log.csv"))

    latency_columns = sorted({key for row in run_rows for key in row if key.startswith("latency_")})
    results.mkdir(parents=True, exist_ok=True)
    write_csv(
        results / "runs.csv",
        (*META_FIELDS, *VALIDATION_FIELDS, *HELDOUT_FIELDS, "final_checkpoint_bytes", *latency_columns),
        run_rows,
    )
    write_csv(results / "by_arch.csv", ARCH_FIELDS, summarize_architectures(run_rows))
    write_csv(results / "prune_curves.csv", PRUNE_FIELDS, prune_rows)
    # Pair rows require an explicit link between the pruned and scratch runs.
    write_csv(results / "matched_pairs.csv", MATCHED_FIELDS, matched_pairs(run_rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not args.runs.is_dir():
        parser.error(f"run directory does not exist: {args.runs}")
    aggregate(args.runs, args.results)


if __name__ == "__main__":
    main()
