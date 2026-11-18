"""Measure simulator throughput or evaluate the uniform-action baseline."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
from statistics import fmean, pstdev
import subprocess
from time import perf_counter

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import yaml

from snake_rl.env import SnakeEnv
from snake_rl.logging import append_row, archive_attempt, initialize_run, write_json


DEATH_CAUSES = ("wall", "self", "timeout")


def benchmark_worker(steps: int, seed: int, timeout: int) -> None:
    torch.set_num_threads(1)
    generator = random.Random(seed)
    env = SnakeEnv(max_steps_without_food=timeout)
    env.reset(seed)
    for _ in range(steps):
        _, _, done, _ = env.step(generator.randrange(3))
        if done:
            env.reset(generator.getrandbits(64))


def benchmark(workers: int, steps: int, timeout: int) -> None:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        started = perf_counter()
        futures = [
            pool.submit(benchmark_worker, steps, seed, timeout)
            for seed in range(workers)
        ]
        for future in futures:
            future.result()
        seconds = perf_counter() - started
    print(json.dumps({
        "workers": workers,
        "steps_per_worker": steps,
        "seconds": seconds,
        "aggregate_steps_per_second": workers * steps / seconds,
    }))


def play_games(timeout: int, policy_seed: int, game_seeds: range) -> list[dict]:
    env = SnakeEnv(max_steps_without_food=timeout)
    games = []
    for game_seed in game_seeds:
        env.reset(game_seed)
        action_rng = random.Random((policy_seed << 32) | game_seed)
        done = False
        length = 0
        while not done:
            _, _, done, info = env.step(action_rng.randrange(3))
            length += 1
        games.append({
            "game_seed": game_seed,
            "score": info["score"],
            "length": length,
            "death_cause": info["death_cause"],
        })
    return games


def summarize(games: list[dict]) -> dict:
    scores = [game["score"] for game in games]
    summary = {
        "mean_score": fmean(scores),
        "std_score": pstdev(scores),
        "mean_length": fmean(game["length"] for game in games),
    }
    for cause in DEATH_CAUSES:
        summary[f"frac_{cause}"] = fmean(game["death_cause"] == cause for game in games)
    return summary


def run_baseline(config: dict, runs: Path) -> None:
    torch.set_num_threads(1)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for seed in config["train_seeds"]:
        run_id = f"baseline_random_s{seed}"
        path = runs / run_id
        if path.exists() or path.is_symlink():
            try:
                meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
            except (FileNotFoundError, NotADirectoryError, ValueError):
                meta = None
            if isinstance(meta, dict) and meta.get("status") == "done":
                print(f"{run_id} already complete")
                continue
            print(f"{run_id}: archived interrupted run under {archive_attempt(path)}")
        valid_start, valid_end = config["validation_seeds"]
        heldout_start, heldout_end = config["heldout_seeds"]
        resolved = {
            "experiment": "baseline",
            "arch": "random",
            "train_seed": seed,
            "timeout": config["timeout"],
            "validation_seeds": list(range(valid_start, valid_end + 1)),
            "heldout_seeds": list(range(heldout_start, heldout_end + 1)),
            "env_steps": 0,
        }
        initialize_run(path, resolved)
        started = perf_counter()
        meta = {
            "run_id": run_id,
            "experiment": "baseline",
            "arch": "random",
            "param_count": 0,
            "train_seed": seed,
            "parent_run_id": None,
            "env_steps_own": 0,
            "env_steps_total": 0,
            "git_commit": commit,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "threads_used": torch.get_num_threads(),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "wall_time_s": None,
            "status": "running",
        }
        write_json(path / "meta.json", meta)
        try:
            valid = play_games(config["timeout"], seed, range(valid_start, valid_end + 1))
            validation = summarize(valid)
            append_row(path, "evals", {
                "env_step": 0,
                "checkpoint": "random",
                "val_mean_score": validation["mean_score"],
                "val_std_score": validation["std_score"],
                "val_mean_length": validation["mean_length"],
                **{f"frac_{cause}": validation[f"frac_{cause}"] for cause in DEATH_CAUSES},
            })
            heldout = play_games(config["timeout"], seed, range(heldout_start, heldout_end + 1))
            write_json(path / "heldout.json", {
                "run_id": run_id, "checkpoint": "random", "games": heldout, **summarize(heldout),
            })
            meta["status"] = "done"
        except BaseException:
            meta["status"] = "failed"
            raise
        finally:
            meta["finished_at"] = datetime.now(timezone.utc).isoformat()
            meta["wall_time_s"] = perf_counter() - started
            write_json(path / "meta.json", meta)
        print(f"{run_id} validation mean: {validation['mean_score']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "benchmark"))
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 2))
    parser.add_argument("--steps", type=int, default=120_000, help="benchmark steps per worker")
    args = parser.parse_args()
    if args.workers < 1 or args.steps < 1:
        parser.error("workers and steps must be positive")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.mode == "baseline":
        run_baseline(config, args.runs)
    else:
        benchmark(args.workers, args.steps, config["timeout"])


if __name__ == "__main__":
    main()
