"""Export completed study results, saved policies, and matched replays for the site."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from math import isclose, isfinite
import os
from pathlib import Path
import re
import shutil
from statistics import fmean, stdev
from tempfile import NamedTemporaryFile, TemporaryDirectory

import torch
import yaml

from aggregate import read_csv, read_json
from snake_rl.env import SnakeEnv
from snake_rl.evaluate import DEATH_CAUSES, SHOWCASE_SEEDS, _play_batch
from snake_rl.logging import write_json
from snake_rl.model import load_checkpoint


TRAIN_SEEDS = tuple(range(5))
EXPERIMENTS = ("reference", "sweep", "prune", "matched")
RETENTION = 0.9
GRID = [SnakeEnv.width, SnakeEnv.height]
CLIPS = {
    "head_to_head": "media/head-to-head.webm",
    "training_timeline": "media/training-timeline.webm",
    "pruning": "media/pruning.webm",
}


def component(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"invalid path component {value!r}")
    return value


def number(value):
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"expected a finite score, found {value!r}")
    return result


def same_number(left, right):
    return isclose(number(left), number(right), rel_tol=1e-9, abs_tol=1e-9)


def rows_by_seed(rows, label):
    by_seed = {}
    for row in rows:
        seed = int(row["train_seed"])
        if seed in by_seed:
            raise ValueError(f"{label}: duplicate training seed {seed}")
        by_seed[seed] = row
    if set(by_seed) != set(TRAIN_SEEDS):
        raise ValueError(f"{label}: expected seeds 0–4, found {sorted(by_seed)}")
    return [by_seed[seed] for seed in TRAIN_SEEDS]


def scores(values):
    values = list(map(number, values))
    return fmean(values), stdev(values)


def hidden_widths(value):
    if value.startswith("["):
        return json.loads(value)
    return list(map(int, value.split("-")))


@dataclass
class Group:
    experiment: str
    arch: str
    rows: list
    param_count: int
    mean: float
    sd: float

    @property
    def id(self):
        return self.rows[0]["run_id"]

    @property
    def total_steps(self):
        return int(self.rows[0]["env_steps_total"])

    def passes(self, threshold):
        return self.mean >= threshold


def group_runs(results):
    if not (results / "runs.csv").is_file():
        raise ValueError(f"missing {results / 'runs.csv'}")
    by_group = defaultdict(list)
    seen_ids = set()
    for row in read_csv(results / "runs.csv"):
        if row["experiment"] not in EXPERIMENTS or row["status"] != "done":
            continue
        run_id = component(row["run_id"])
        if run_id in seen_ids:
            raise ValueError(f"runs.csv: duplicate run ID {run_id}")
        seen_ids.add(run_id)
        by_group[row["experiment"], row["arch"]].append(row)

    table = results / "sweep_heldout.csv"
    if not table.is_file():
        table = results / "figures" / table.name
    if not table.is_file():
        raise ValueError(f"missing sweep_heldout.csv under {results} or its figures directory")
    published = {}
    for row in read_csv(table):
        key = row["experiment"], row["arch"]
        if key in published or key[0] not in ("reference", "sweep") or int(row["n_seeds"]) != len(TRAIN_SEEDS):
            raise ValueError(f"{table}: invalid or duplicate summary for {key}")
        published[key] = row
    if set(published) != {key for key in by_group if key[0] in ("reference", "sweep")}:
        raise ValueError(f"{table}: reference and sweep groups differ from completed runs.csv")

    groups = {}
    for (experiment, arch), rows in sorted(by_group.items()):
        key = experiment, arch
        rows = rows_by_seed(rows, f"{experiment}/{arch}")
        counts = {int(row["param_count"]) for row in rows}
        if len(counts) != 1 or min(counts) < 1:
            raise ValueError(f"{key}: inconsistent parameter counts {sorted(counts)}")
        count = counts.pop()
        heldout = [number(row["heldout_mean_score"]) for row in rows]
        if key in published:
            summary = published[key]
            if int(summary["param_count"]) != count or any(
                not same_number(value, summary[f"seed_{seed}_mean_score"])
                for seed, value in enumerate(heldout)
            ):
                raise ValueError(f"{table}: parameters or seed scores differ from runs.csv for {key}")
            mean, sd = number(summary["mean_score"]), number(summary["sd_score"])
        else:
            mean, sd = scores(heldout)
        groups[key] = Group(experiment, arch, rows, count, mean, sd)
    for experiment in EXPERIMENTS:
        if not any(key[0] == experiment for key in groups):
            raise ValueError(f"runs.csv: no completed {experiment} group")
    return groups


def prune_chart(results, groups, reference):
    pruned = {row["run_id"]: group for group in groups.values() if group.experiment == "prune"
              for row in group.rows}
    by_cut = defaultdict(list)
    for row in read_csv(results / "prune_curves.csv"):
        group = pruned.get(row["run_id"])
        if group is not None and hidden_widths(row["widths_after"]) == hidden_widths(group.arch):
            by_cut[int(row["cut"])].append(row)
    widths = hidden_widths(reference.arch)
    survivors = [set(range(width)) for width in widths]
    cuts = []
    cut_checkpoints = {}
    seen = set()
    for cut, rows in sorted(by_cut.items()):
        rows = rows_by_seed(rows, f"prune cut {cut}")
        first = rows[0]
        group = pruned[first["run_id"]]
        if [row["run_id"] for row in rows] != [row["run_id"] for row in group.rows] or group.id in seen:
            raise ValueError(f"prune cut {cut}: expected one run per seed from the same architecture")
        for row, run in zip(rows, group.rows):
            if (int(row["params_after"]) != group.param_count
                    or int(row["cumulative_env_steps"]) != int(run["env_steps_total"])
                    or row["parent_run_id"] != run["parent_run_id"]
                    or hidden_widths(row["widths_before"]) != list(map(len, survivors))):
                raise ValueError(f"prune cut {cut}: inconsistent lineage for {run['run_id']}")
        removed = json.loads(first["removed_neurons"])
        if len(removed) != len(survivors) or any(
            len(ids) != len(set(ids)) or not set(ids) <= remaining
            for ids, remaining in zip(removed, survivors)
        ):
            raise ValueError(f"prune cut {cut}: expected incremental original neuron IDs")
        for remaining, ids in zip(survivors, removed):
            remaining.difference_update(ids)
        if list(map(len, survivors)) != hidden_widths(first["widths_after"]):
            raise ValueError(f"prune cut {cut}: removed neuron counts do not match cut widths")
        before_mean, before_sd = scores(row["val_score_before_ft"] for row in rows)
        after_mean, after_sd = scores(row["val_score_after_ft"] for row in rows)
        cuts.append({
            "cut": cut, "arch": group.arch, "param_count": group.param_count,
            "removed_neurons": removed, "before_mean": before_mean, "before_sd": before_sd,
            "after_mean": after_mean, "after_sd": after_sd, "heldout_mean": group.mean,
            "heldout_sd": group.sd, "model_id": group.id, "total_steps": group.total_steps,
        })
        cut_checkpoints[group.id] = first
        seen.add(group.id)
    if seen != {group.id for group in pruned.values()}:
        raise ValueError("prune_curves.csv: missing cuts for completed main pruning runs")
    return {"reference_id": reference.id, "original_widths": widths, "cuts": cuts}, cut_checkpoints


def matched_chart(results, groups):
    by_arch = defaultdict(list)
    for row in read_csv(results / "matched_pairs.csv"):
        by_arch[row["arch"]].append(row)
    expected = {arch for experiment, arch in groups if experiment == "matched"}
    if set(by_arch) != expected:
        raise ValueError("matched_pairs.csv: architectures differ from completed matched runs")
    pairs = []
    for arch in sorted(by_arch, key=lambda arch: (groups["matched", arch].param_count, arch)):
        scratch = groups["matched", arch]
        pruned = groups["prune", arch]
        rows = rows_by_seed(by_arch[arch], f"matched {arch}")
        budgets = {int(row["env_steps_total"]) for row in rows}
        if len(budgets) != 1:
            raise ValueError(f"matched {arch}: expected one shared step budget")
        budget = budgets.pop()
        for row, left, right in zip(rows, pruned.rows, scratch.rows):
            if (row["pruned_run_id"] != left["run_id"] or row["scratch_run_id"] != right["run_id"]
                    or int(row["param_count"]) != pruned.param_count or scratch.param_count != pruned.param_count
                    or any(int(run["env_steps_total"]) != budget for run in (left, right))
                    or not same_number(row["pruned_heldout_mean_score"], left["heldout_mean_score"])
                    or not same_number(row["scratch_heldout_mean_score"], right["heldout_mean_score"])):
                raise ValueError(f"matched {arch}: inconsistent pair for seed {row['train_seed']}")
        left = [number(row["pruned_heldout_mean_score"]) for row in rows]
        right = [number(row["scratch_heldout_mean_score"]) for row in rows]
        pruned_mean, pruned_sd = scores(left)
        scratch_mean, scratch_sd = scores(right)
        delta_mean, delta_sd = scores(a - b for a, b in zip(left, right))
        pairs.append({
            "arch": arch, "param_count": scratch.param_count, "budget": budget,
            "pruned_mean": pruned_mean, "pruned_sd": pruned_sd,
            "scratch_mean": scratch_mean, "scratch_sd": scratch_sd,
            "delta_mean": delta_mean, "delta_sd": delta_sd, "n_seeds": len(rows),
        })
    return {"pairs": pairs}


def select_showcase(groups, threshold):
    for group in groups:
        if group.passes(threshold):
            return group
    return min(groups, key=lambda group: (-group.mean, group.param_count, group.id))


def write_new_json(path, value):
    """Publish a complete raw replay without replacing a concurrent writer's file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as temporary:
        json.dump(value, temporary, allow_nan=False, separators=(",", ":"))
        temporary.write("\n")
        temporary.flush()
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            pass


def replay_path(model_id, checkpoint, seed):
    return Path("replays", model_id, checkpoint, f"{seed}.json")


def weight_path(model_id, checkpoint):
    if checkpoint == "final":
        return Path("models", f"{model_id}.json")
    return Path("models", model_id, f"{checkpoint}.json")


def replay_files(run, checkpoint, timeout, output, record_missing):
    raw = {seed: run / "replays" / checkpoint.stem / f"{seed}.json" for seed in SHOWCASE_SEEDS}
    missing = {seed for seed, path in raw.items() if not path.is_file()}
    if missing:
        if not record_missing:
            sample = raw[min(missing)]
            raise ValueError(f"missing raw replay {sample}. Use --record-missing to create missing replays")
        games = _play_batch(load_checkpoint(checkpoint), SHOWCASE_SEEDS,
                            max_steps_without_food=timeout, replay=(run.name, checkpoint.stem))
        for game in games:
            seed = game["game_seed"]
            if seed in missing:
                write_new_json(raw[seed], game)

    outcomes = {}
    for seed, path in raw.items():
        game = read_json(path)
        if (game["run_id"] != run.name or game["checkpoint"] != checkpoint.stem
                or game["game_seed"] != seed or game["grid"] != GRID
                or game["death_cause"] not in DEATH_CAUSES
                or game["length"] != len(game["actions"])
                or any(len(game[field]) != game["length"] for field in ("features", "q_values"))):
            raise ValueError(f"invalid replay contract in {path}")
        destination = output / replay_path(run.name, checkpoint.stem, seed)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        outcomes[seed] = {field: game[field] for field in ("score", "length", "death_cause")}
    return outcomes


def policy_weights(checkpoint, group):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = saved["state_dict"]
    widths = [11, *map(int, saved["arch"].split("-")), 3]
    count = sum(tensor.numel() for tensor in state.values())
    layers = []
    if len(state) != 2 * (len(widths) - 1):
        raise ValueError(f"{checkpoint}: incompatible dense layer count")
    for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        weights, bias = state[f"{2 * index}.weight"], state[f"{2 * index}.bias"]
        if tuple(weights.shape) != (outputs, inputs) or tuple(bias.shape) != (outputs,):
            raise ValueError(f"{checkpoint}: incompatible dense layer shape")
        layers.append({"weights": weights.tolist(), "bias": bias.tolist()})
    if checkpoint.stem == "final" and (saved["arch"] != group.arch or count != group.param_count):
        raise ValueError(f"{checkpoint}: final architecture or parameter count differs from runs.csv")
    return {"layers": layers}, saved.get("env_step")


def export_model(runs, stage, group, all_checkpoints, record_missing, threshold, cut):
    run = runs / group.id
    row = group.rows[0]
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    timeout = config.get("max_steps_without_food", config.get("timeout"))
    if type(timeout) is not int or timeout < 1:
        raise ValueError(f"{run}: expected a positive timeout in config.yaml")
    heldout = read_json(run / "heldout.json")
    if (heldout["run_id"] != group.id or Path(heldout["checkpoint"]).stem != "final"
            or not same_number(heldout["mean_score"], row["heldout_mean_score"])):
        raise ValueError(f"{run}: final heldout.json differs from runs.csv")

    evaluations = {Path(item["checkpoint"]).stem: item for item in read_csv(run / "evals.csv")}
    final = run / "checkpoints" / "final.pt"
    checkpoints = sorted(final.parent.glob("*.pt")) if all_checkpoints else [final]
    if not final.is_file():
        raise ValueError(f"missing checkpoint {final}")
    metadata = []
    final_outcomes = None
    for checkpoint in checkpoints:
        checkpoint_id = component(checkpoint.stem)
        weights, env_step = policy_weights(checkpoint, group)
        evaluation = evaluations.get(checkpoint_id)
        if evaluation is None and checkpoint == final and row.get("best_val_checkpoint"):
            best = evaluations.get(Path(row["best_val_checkpoint"]).stem)
            if best is not None and (env_step is None or int(best["env_step"]) == env_step):
                evaluation = best
        if evaluation is None and env_step is not None:
            matches = [item for item in evaluations.values() if int(item["env_step"]) == env_step]
            if len(matches) == 1:
                evaluation = matches[0]
        if evaluation is not None:
            logged_step = int(evaluation["env_step"])
            if env_step is not None and int(env_step) != logged_step:
                raise ValueError(f"{checkpoint}: checkpoint and validation log disagree on the step")
            env_step, val = logged_step, number(evaluation["val_mean_score"])
        elif checkpoint == final and row.get("best_val_env_step") and (
            env_step is None or int(row["best_val_env_step"]) == env_step
        ):
            env_step = int(row["best_val_env_step"])
            val = number(row["best_val_mean_score"])
        elif cut is not None and Path(cut["checkpoint"]).stem == checkpoint_id:
            if env_step is None:
                env_step = int(cut["cumulative_env_steps"])
            val = number(cut["val_score_after_ft"])
        else:
            val = None
        if env_step is None:
            raise ValueError(f"{checkpoint}: missing saved or logged checkpoint step")
        metadata.append({"id": checkpoint_id, "env_step": int(env_step), "validation_mean": val})
        destination = stage / weight_path(group.id, checkpoint_id)
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_json(destination, weights)
        outcomes = replay_files(run, checkpoint, timeout, stage, record_missing)
        if checkpoint == final:
            final_outcomes = outcomes
    metadata.sort(key=lambda item: (item["env_step"], item["id"] == "final", item["id"]))
    return {
        "id": group.id, "experiment": group.experiment, "arch": group.arch,
        "param_count": group.param_count, "train_seed": 0, "total_steps": group.total_steps,
        "mean_score": group.mean, "sd_score": group.sd, "passes": group.passes(threshold),
        "checkpoints": metadata,
    }, timeout, final_outcomes


def failure_gallery(groups, reference, outcomes):
    entries = []
    for group in groups:
        if group.param_count >= reference.param_count:
            continue
        for seed in SHOWCASE_SEEDS:
            baseline = outcomes[reference.id][seed]
            entries.append({
                "model_id": group.id, "game_seed": seed, **outcomes[group.id][seed],
                **{f"ref_{field}": value for field, value in baseline.items()},
            })
    return {"entries": entries}


def owned_model_files(manifest):
    """Identify generated paths from the previous manifest for targeted cleanup."""
    paths = set()
    for model in manifest["models"]:
        model_id = component(model["id"])
        for checkpoint in model["checkpoints"]:
            checkpoint_id = component(checkpoint["id"])
            paths.add(weight_path(model_id, checkpoint_id))
            paths.update(replay_path(model_id, checkpoint_id, seed) for seed in SHOWCASE_SEEDS)
    return paths


def publish(stage, output, manifest):
    manifest_path = Path("manifest.json")
    old_manifest = output / manifest_path
    if old_manifest.is_symlink():
        raise ValueError(f"refusing to replace symlink {old_manifest}")
    stale = set()
    if old_manifest.exists():
        stale = owned_model_files(read_json(old_manifest)) - owned_model_files(manifest)
    generated = {path.relative_to(stage) for path in stage.rglob("*.json")}
    for relative in generated | stale:
        destination = output / relative
        if any((output / part).is_symlink() for part in (relative, *relative.parents)):
            raise ValueError(f"refusing to export through a symlink at {destination}")
        for parent in relative.parents:
            directory = output / parent
            if directory.exists() and not directory.is_dir():
                raise ValueError(f"expected a directory at {directory}")
        if destination.exists() and not destination.is_file():
            raise ValueError(f"expected a regular file at {destination}")
    for relative in sorted(generated - {manifest_path}) + [manifest_path]:
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        (stage / relative).replace(destination)
    for relative in sorted(stale):
        (output / relative).unlink(missing_ok=True)
        for parent in relative.parents:
            if parent in (Path("."), Path("models"), Path("replays")):
                break
            directory = output / parent
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()


def export(runs, results, output, record_missing):
    resolved_output = output.resolve()
    for source in (runs, results):
        if resolved_output.is_relative_to(source) or source.is_relative_to(resolved_output):
            raise ValueError(f"output path overlaps input directory {source}")
    groups = group_runs(results)
    references = [group for group in groups.values() if group.experiment == "reference"]
    if len(references) != 1:
        raise ValueError("expected exactly one reference architecture")
    reference = references[0]
    threshold = RETENTION * reference.mean
    ordered = sorted(groups.values(), key=lambda group: (group.param_count, group.experiment, group.arch))
    scratch = select_showcase([group for group in ordered if group.experiment in ("sweep", "matched")], threshold)
    pruned = select_showcase([group for group in ordered if group.experiment == "prune"], threshold)
    roles = {"reference": reference.id, "scratch": scratch.id, "pruned": pruned.id, "timeline": reference.id}
    sweep = {
        "threshold": threshold,
        "reference": {"param_count": reference.param_count, "mean_score": reference.mean, "sd_score": reference.sd},
        "points": [{
            "model_id": group.id, "arch": group.arch, "param_count": group.param_count,
            "mean_score": group.mean, "sd_score": group.sd, "n_seeds": len(group.rows),
            "passes": group.passes(threshold),
        } for group in ordered if group.experiment == "sweep"],
    }
    pruning, cut_checkpoints = prune_chart(results, groups, reference)
    curves = {"sweep": sweep, "prune": pruning, "matched": matched_chart(results, groups)}

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-site-", dir=output.parent) as temporary:
        stage = Path(temporary)
        models, timeouts, outcomes = [], set(), {}
        for group in ordered:
            model, timeout, outcomes[group.id] = export_model(
                runs, stage, group, group.id in roles.values(), record_missing, threshold,
                cut_checkpoints.get(group.id),
            )
            models.append(model)
            timeouts.add(timeout)
        if len(timeouts) != 1:
            raise ValueError("showcase run configs must share a timeout")
        manifest = {
            "study": {
                "reference_mean": reference.mean, "retention_fraction": RETENTION, "threshold": threshold,
                "train_seeds": list(TRAIN_SEEDS), "showcase_seeds": list(SHOWCASE_SEEDS),
                "grid": GRID, "timeout": timeouts.pop(),
            },
            "roles": roles, "models": models, "clips": CLIPS,
        }
        curves["failure"] = failure_gallery(ordered, reference, outcomes)
        (stage / "curves").mkdir()
        for name, curve in curves.items():
            write_json(stage / "curves" / f"{name}.json", curve)
        write_json(stage / "manifest.json", manifest)
        publish(stage, output, manifest)
    return len(models), sum(len(model["checkpoints"]) for model in models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("site/public/data"))
    parser.add_argument("--record-missing", action="store_true",
                        help="record missing showcase replays under --runs before copying them")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        models, checkpoints = export(args.runs.resolve(), args.results.resolve(), args.output.absolute(),
                                     args.record_missing)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"Exported {models} seed-0 models, {checkpoints} checkpoints and "
          f"{checkpoints * len(SHOWCASE_SEEDS)} replays to {args.output}")


if __name__ == "__main__":
    main()
