"""Launch independent CPU chains of dense neuron cuts and fine-tuning."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from fcntl import LOCK_EX, flock
from filecmp import cmp
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys

import torch
import yaml

from .evaluate import evaluate
from .logging import TABLE_FIELDS, archive_attempt
from .model import build_model, checkpoint_digest, load_checkpoint
from .train import _resolve_config, train_run


def _widths(arch: str) -> list[int]:
    if not isinstance(arch, str) or not re.fullmatch(r"[1-9][0-9]*(?:-[1-9][0-9]*)*", arch):
        raise ValueError(f"invalid hidden widths: {arch!r}")
    return list(map(int, arch.split("-")))


def _param_count(arch: str) -> int:
    widths = [11, *_widths(arch), 3]
    return sum((inputs + 1) * outputs for inputs, outputs in zip(widths, widths[1:]))


@torch.no_grad()
def outgoing_l1(model) -> list[torch.Tensor]:
    """Score each hidden unit against all current units in its next layer."""
    return [layer.weight.abs().sum(dim=0) for layer in model[2::2]]


def mean_activation(model, validation_seeds, *, max_steps_without_food) -> list[torch.Tensor]:
    """Average post-ReLU activations across decisions in greedy validation games."""
    totals = [torch.zeros(layer.out_features, dtype=torch.float64) for layer in model[:-1:2]]
    counts = [0] * len(totals)

    def collect(layer_index):
        def hook(_module, _inputs, output):
            totals[layer_index].add_(output.sum(dim=0, dtype=torch.float64))
            counts[layer_index] += output.shape[0]
        return hook

    handles = [layer.register_forward_hook(collect(idx)) for idx, layer in enumerate(model[1::2])]
    try:
        evaluate(model, validation_seeds, max_steps_without_food=max_steps_without_food)
    finally:
        for handle in handles:
            handle.remove()
    return [total / count for total, count in zip(totals, counts)]


@torch.no_grad()
def cut_model(model, arch: str, original_indices: list[list[int]], scores: list[torch.Tensor]):
    """Return the smaller dense model, retained map, and incremental removals."""
    widths = _widths(arch)
    if not len(widths) == len(original_indices) == len(scores) == len(model) // 2:
        raise ValueError("a cut must preserve hidden depth")
    kept_positions, retained, removed = [], [], []
    for width, indices, layer_scores, layer in zip(widths, original_indices, scores, model[:-1:2]):
        if not width <= len(indices) == layer_scores.numel() == layer.out_features:
            raise ValueError("cut widths and scores must match the current layers")
        if indices != sorted(set(indices)) or not layer_scores.isfinite().all():
            raise ValueError("original indices must be ordered and scores must be finite")
        values = layer_scores.tolist()
        ranked = sorted(range(len(indices)), key=lambda pos: (-values[pos], indices[pos]))
        keep = sorted(ranked[:width])
        kept_positions.append(keep)
        retained.append([indices[pos] for pos in keep])
        removed.append(sorted(indices[pos] for pos in ranked[width:]))

    with torch.random.fork_rng(devices=[]):
        clipped = build_model(arch)
    inputs = list(range(model[0].in_features))
    for source, target, outputs in zip(model[::2], clipped[::2], [*kept_positions, list(range(3))]):
        target.weight.copy_(source.weight[outputs][:, inputs])
        target.bias.copy_(source.bias[outputs])
        inputs = outputs
    return clipped.eval(), retained, removed


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_table(path, table):
    with (path / f"{table}.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(TABLE_FIELDS[table]):
            raise ValueError(f"incorrect columns in {table}")
        return list(reader)


def _retained_after(indices, removed, arch):
    if not isinstance(removed, list) or len(removed) != len(indices):
        raise ValueError("invalid removed-neuron layers")
    retained = []
    for current, dropped, width in zip(indices, removed, _widths(arch)):
        if (not isinstance(dropped, list) or any(type(idx) is not int for idx in dropped)
                or dropped != sorted(set(dropped)) or not set(dropped).issubset(current)
                or len(current) - len(dropped) != width):
            raise ValueError("invalid incremental removed indices")
        retained.append([idx for idx in current if idx not in dropped])
    return retained


def _completed_cut(path, config, parent_meta, cut, method, indices):
    """Return the retained map only if the completed cut record is consistent."""
    try:
        meta = _read_json(path / "meta.json")
        budget = config["env_steps"]
        total = parent_meta["env_steps_total"] + budget
        arch = config["arch"]
        before = parent_meta["arch"]
        expected_meta = {
            "status": "done", "run_id": config["run_id"], "arch": arch,
            "experiment": config["experiment"], "train_seed": config["train_seed"],
            "parent_run_id": parent_meta["run_id"], "param_count": _param_count(arch),
            "env_steps_own": budget, "env_steps_total": total,
        }
        if not isinstance(meta, dict) or any(meta.get(key) != val for key, val in expected_meta.items()):
            return None
        resolved = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
        parent_checkpoint = path.parent / parent_meta["run_id"] / "checkpoints/final.pt"
        if resolved != {
            **config, "parent_checkpoint": "checkpoints/final.pt",
            "parent_checkpoint_sha256": checkpoint_digest(parent_checkpoint),
            "rng_substream": f"{config['train_seed']}:prune:{cut}",
        }:
            return None
        row, = _read_table(path, "prune_log")
        if set(row) != set(TABLE_FIELDS["prune_log"]):
            return None
        expected_row = {
            "cut": cut, "widths_before": before, "widths_after": arch,
            "params_before": _param_count(before), "params_after": _param_count(arch),
            "ranking_method": method, "ft_env_steps": budget, "cumulative_env_steps": total,
        }
        if any(row[key] != str(val) for key, val in expected_row.items()):
            return None
        evals = _read_table(path, "evals")
        steps = [*range(config["eval_every"], budget, config["eval_every"]), budget]
        if [(int(entry["env_step"]), entry["checkpoint"]) for entry in evals] != [
            (step, f"checkpoints/step_{step}.pt") for step in steps
        ]:
            return None
        if not all((path / entry["checkpoint"]).is_file() for entry in evals):
            return None
        best = max(evals, key=lambda entry: float(entry["val_mean_score"]))
        if (not math.isfinite(float(row["val_score_before_ft"]))
                or not math.isfinite(float(row["val_score_after_ft"]))
                or float(row["val_score_after_ft"]) != float(best["val_mean_score"])
                or row["checkpoint"] != best["checkpoint"]
                or not cmp(path / best["checkpoint"], path / "checkpoints/final.pt", shallow=False)):
            return None
        return _retained_after(indices, json.loads(row["removed_neurons"]), arch), meta
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
        return None


def run_chain(config: dict, runs: Path, seed: int, *, activation: bool = False) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    experiment, method = ("prune_activation", "mean_activation") if activation else ("prune", "l1_outgoing")
    reference = config["reference_arch"]
    schedule = config["widths"][:1] if activation else config["widths"]
    shared = {key: value for key, value in config.items()
              if key not in {"reference_arch", "widths", "train_seeds", "activation_pilot"}}
    parent_id = f"reference_{reference}_s{seed}"
    parent_meta = _read_json(runs / parent_id / "meta.json")
    if (parent_meta["status"] != "done" or parent_meta["run_id"] != parent_id
            or parent_meta["experiment"] != "reference" or parent_meta["arch"] != reference
            or parent_meta["train_seed"] != seed
            or not (runs / parent_id / "checkpoints/final.pt").is_file()):
        raise ValueError(f"requires a completed reference with a selected checkpoint: {parent_id}")

    indices = [list(range(width)) for width in _widths(reference)]
    locks = runs / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{experiment}_ref-s{seed}.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        chain_changed = False
        for cut, arch in enumerate(schedule, start=1):
            run_id = f"{experiment}_ref-s{seed}_cut{cut:02d}"
            path = runs / run_id
            training = _resolve_config({**shared, "experiment": experiment, "run_id": run_id,
                                        "arch": arch, "train_seed": seed}, parent_id)
            completed = None if chain_changed else _completed_cut(path, training, parent_meta, cut, method, indices)
            if completed is not None:
                indices, parent_meta = completed
                parent_id = run_id
                print(f"{run_id} already complete", flush=True)
                continue

            if path.exists() or path.is_symlink():
                print(f"{run_id}: previous attempt archived at {archive_attempt(path)}", flush=True)
            chain_changed = True
            parent = load_checkpoint(runs / parent_id / "checkpoints/final.pt")
            parent_arch = "-".join(str(layer.out_features) for layer in parent[:-1:2])
            if parent_arch != parent_meta["arch"]:
                raise ValueError(f"selected checkpoint architecture differs from metadata: {parent_id}")
            seeds = training["validation_seeds"]
            timeout = training["max_steps_without_food"]
            scores = mean_activation(parent, seeds, max_steps_without_food=timeout) if activation else outgoing_l1(parent)
            clipped, indices, removed = cut_model(parent, arch, indices, scores)
            before = evaluate(clipped, seeds, max_steps_without_food=timeout)["mean_score"]
            train_run(training, runs, initial_model=clipped, parent_run_id=parent_id, prune_record={
                "cut": cut, "widths_before": parent_arch, "params_before": _param_count(parent_arch),
                "removed_neurons": json.dumps(removed, separators=(",", ":")),
                "ranking_method": method, "val_score_before_ft": before,
            })
            parent_id, parent_meta = run_id, _read_json(path / "meta.json")
            print(f"{run_id} complete", flush=True)


def _jobs(config):
    if not isinstance(config, dict):
        raise ValueError("config must be a YAML mapping")
    seeds = config["train_seeds"]
    if (not isinstance(seeds, list) or not seeds or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError("train_seeds must be a nonempty list of unique nonnegative integers")
    schedule = config["widths"]
    if not isinstance(schedule, list) or not schedule:
        raise ValueError("widths must be a nonempty list of architectures")
    before = _widths(config["reference_arch"])
    for arch in schedule:
        after = _widths(arch)
        if len(before) != len(after) or any(new >= old for old, new in zip(before, after)):
            raise ValueError("each cut must shrink all hidden layers")
        before = after
    activation = config.get("activation_pilot", False)
    if type(activation) is not bool:
        raise ValueError("activation_pilot must be a boolean")
    return [(seed, pilot) for pilot in ([False, True] if activation else [False]) for seed in seeds]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/prune.yaml"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 2))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        jobs = _jobs(config)
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        parser.error(str(error))

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    failed = False
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run_chain, config, args.runs, seed, activation=pilot): (seed, pilot)
                   for seed, pilot in jobs}
        for future in as_completed(futures):
            seed, pilot = futures[future]
            try:
                future.result()
            except Exception as error:
                failed = True
                method = "activation" if pilot else "outgoing L1"
                print(f"{method} seed {seed} failed: {error}", file=sys.stderr, flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
