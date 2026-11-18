"""Verify the reference gate and the fixed showcase coverage from raw records."""

import argparse
from collections import Counter
import csv
import filecmp
import json
import math
from pathlib import Path
from statistics import fmean, stdev

import torch
import yaml

from snake_rl.model import build_model


POLICY_SEEDS = range(5)
VALIDATION_SEEDS = range(1000, 1050)
SHOWCASE_SEEDS = range(10000, 10005)
DEATH_CAUSES = {"wall", "self", "timeout"}


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_reference(run: Path, seed: int) -> float:
    meta = read_json(run / "meta.json")
    evaluations = csv_rows(run / "evals.csv")
    budget = meta["env_steps_own"]
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    expected_parameters = (11 + 1) * 64 + (64 + 1) * 32 + (32 + 1) * 3
    if (
        meta["status"] != "done"
        or meta["train_seed"] != seed
        or meta["param_count"] != expected_parameters
        or meta["threads_used"] != 1
        or meta["parent_run_id"] is not None
        or meta["env_steps_total"] != budget
        or config["env_steps"] != budget
        or config["train_seed"] != seed
        or config["validation_seeds"] != list(VALIDATION_SEEDS)
    ):
        raise ValueError(f"incomplete reference run or inconsistent metadata: {run.name}")

    steps = [*range(config["eval_every"], budget, config["eval_every"]), budget]
    if [int(row["env_step"]) for row in evaluations] != steps:
        raise ValueError(f"incorrect reference evaluation schedule: {run.name}")
    model = build_model("64-32")
    for step, row in zip(steps, evaluations, strict=True):
        expected_path = f"checkpoints/step_{step}.pt"
        if row["checkpoint"] != expected_path or not math.isfinite(float(row["val_mean_score"])):
            raise ValueError(f"incorrect validation record at step {step}: {run.name}")
        checkpoint = torch.load(run / expected_path, map_location="cpu", weights_only=True)
        if checkpoint["arch"] != "64-32" or checkpoint["env_step"] != step:
            raise ValueError(f"incorrect checkpoint at step {step}: {run.name}")
        model.load_state_dict(checkpoint["state_dict"])

    best = max(evaluations, key=lambda row: float(row["val_mean_score"]))
    if not filecmp.cmp(run / best["checkpoint"], run / "checkpoints/final.pt", shallow=False):
        raise ValueError(f"final checkpoint differs from the selected validation winner: {run.name}")

    for episode in csv_rows(run / "episodes.csv"):
        if (
            not 0 < int(episode["env_step"]) <= budget
            or not 0 <= int(episode["score"]) <= int(episode["length"])
            or episode["death_cause"] not in DEATH_CAUSES
        ):
            raise ValueError(f"invalid episode row in {run.name}: {episode}")

    checkpoints = {path.stem for path in (run / "checkpoints").glob("*.pt")}
    replays = sorted((run / "replays").glob("*/*.json"))
    expected = Counter((checkpoint, seed) for checkpoint in checkpoints for seed in SHOWCASE_SEEDS)
    actual = Counter((path.parent.name, int(path.stem)) for path in replays)
    if checkpoints != {"final", *(f"step_{step}" for step in steps)} or actual != expected:
        raise ValueError(f"incorrect showcase seed or checkpoint coverage: {run.name}")
    for path in replays:
        replay = read_json(path)
        if (
            replay["run_id"] != run.name
            or replay["checkpoint"] != path.parent.name
            or replay["game_seed"] != int(path.stem)
            or replay["grid"] != [20, 20]
            or replay["death_cause"] not in DEATH_CAUSES
            or any(len(replay[key]) != replay["length"] for key in ("actions", "features", "q_values"))
            or any(action not in (0, 1, 2) for action in replay["actions"])
            or any(len(row) != 11 or any(bit not in (0, 1) for bit in row) for row in replay["features"])
            or any(len(row) != 3 or not all(map(math.isfinite, row)) for row in replay["q_values"])
        ):
            raise ValueError(f"inconsistent replay: {path}")
    return float(best["val_mean_score"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    torch.set_num_threads(1)

    baseline_scores = [
        float(csv_rows(args.runs / f"baseline_random_s{seed}" / "evals.csv")[0]["val_mean_score"])
        for seed in POLICY_SEEDS
    ]
    baseline = fmean(baseline_scores)
    reference_scores = [
        verify_reference(args.runs / f"reference_64-32_s{seed}", seed) for seed in POLICY_SEEDS
    ]
    print(f"Random validation mean {baseline:.3f}, sample SD {stdev(baseline_scores):.3f}")
    for seed, score in enumerate(reference_scores):
        print(f"Reference seed {seed}: {score:.3f} food per validation game")
    print(f"Reference validation mean {fmean(reference_scores):.3f}, sample SD {stdev(reference_scores):.3f}")
    if min(reference_scores) < baseline + 1:
        parser.exit(1, "At least one reference seed missed the validation gate.\n")


if __name__ == "__main__":
    main()
