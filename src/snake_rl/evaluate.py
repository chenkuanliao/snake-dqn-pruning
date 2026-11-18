"""Evaluate greedy Snake policies or record replays from saved checkpoints."""

import argparse
from collections.abc import Iterable
from itertools import islice
import json
from operator import index
from pathlib import Path
from statistics import fmean, pstdev

import numpy as np
import torch
import yaml

from .env import SnakeEnv
from .logging import write_json


DEATH_CAUSES = ("wall", "self", "timeout")
HELDOUT_SEEDS = range(10000, 10100)
SHOWCASE_SEEDS = range(10000, 10005)
BATCH_SIZE = 128


@torch.inference_mode()
def _play_batch(model, seeds, *, max_steps_without_food, replay=None) -> list[dict]:
    games = []
    live = []
    for seed in seeds:
        seed = index(seed)
        env = SnakeEnv(max_steps_without_food=max_steps_without_food)
        observation = env.reset(seed)
        game = {"game_seed": seed}
        if replay is not None:
            run_id, checkpoint = replay
            game.update(
                run_id=run_id, checkpoint=checkpoint, grid=[env.width, env.height],
                initial_snake=[list(position) for position in env.snake],
                actions=[], food=[[0, *env.food]], q_values=[], features=[],
            )
        games.append(game)
        live.append((env, observation, game))

    while live:
        features = np.stack([observation for _, observation, _ in live])
        values = model(torch.from_numpy(features))
        actions = values.argmax(dim=1).tolist()
        if replay is not None:
            values = values.tolist()

        survivors = []
        for row, (env, _, game) in enumerate(live):
            action = actions[row]
            previous_food = env.food if replay is not None else None
            observation, _, done, info = env.step(action)
            if replay is not None:
                game["actions"].append(action)
                game["q_values"].append(values[row])
                game["features"].append(features[row].tolist())
                if env.food is not None and env.food != previous_food:
                    game["food"].append([len(game["actions"]), *env.food])
            if done:
                game.update(score=info["score"], length=info["length"], death_cause=info["death_cause"])
            else:
                survivors.append((env, observation, game))
        live = survivors
    return games


def evaluate(model, seeds: Iterable[int], *, max_steps_without_food: int) -> dict:
    """Return population episode statistics and game rows in input seed order."""
    seeds = iter(seeds)
    games = []
    while batch := list(islice(seeds, BATCH_SIZE)):
        games.extend(_play_batch(model, batch, max_steps_without_food=max_steps_without_food))
    if not games:
        raise ValueError("evaluation requires at least one seed")

    scores = [game["score"] for game in games]
    return {
        "mean_score": fmean(scores),
        "std_score": pstdev(scores),
        "mean_length": fmean(game["length"] for game in games),
        **{
            f"frac_{cause}": fmean(game["death_cause"] == cause for game in games)
            for cause in DEATH_CAUSES
        },
        "games": games,
    }


def _completed_runs(runs: Path, run_ids: list[str] | None):
    paths = (runs / run_id for run_id in run_ids) if run_ids else sorted(runs.iterdir())
    for path in paths:
        meta_path = path / "meta.json"
        final = path / "checkpoints" / "final.pt"
        if meta_path.is_file() and final.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta["status"] == "done":
                yield path, meta["run_id"]
                continue
        if run_ids:
            raise ValueError(f"{path.name} must be a completed run with checkpoints/final.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--heldout", action="store_true", help="evaluate final.pt on the held-out set")
    mode.add_argument("--showcase", action="store_true", help="record five replays per saved checkpoint")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--run", action="extend", nargs="+", help="run IDs, repeatable")
    selection.add_argument("--all", action="store_true", help="all completed model runs (default)")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="run directory root")
    args = parser.parse_args()

    try:
        selected = list(_completed_runs(args.runs, args.run))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    if not selected:
        parser.error("no completed model runs found")

    from .model import load_checkpoint

    torch.set_num_threads(1)
    for path, run_id in selected:
        config = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
        timeout = config.get("max_steps_without_food", config.get("timeout"))
        if timeout is None:
            parser.error(f"{run_id} config is missing max_steps_without_food")

        if args.heldout:
            model = load_checkpoint(path / "checkpoints" / "final.pt")
            stats = evaluate(model, HELDOUT_SEEDS, max_steps_without_food=timeout)
            write_json(path / "heldout.json", {"run_id": run_id, "checkpoint": "final", **stats})
            continue

        for checkpoint in sorted((path / "checkpoints").glob("*.pt")):
            model = load_checkpoint(checkpoint)
            games = _play_batch(
                model, SHOWCASE_SEEDS, max_steps_without_food=timeout,
                replay=(run_id, checkpoint.stem),
            )
            output = path / "replays" / checkpoint.stem
            output.mkdir(parents=True, exist_ok=True)
            for game in games:
                write_json(output / f"{game['game_seed']}.json", game)


if __name__ == "__main__":
    main()
