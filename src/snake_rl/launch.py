"""Launch an architecture-by-seed grid of independent CPU training runs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from fcntl import LOCK_EX, flock
import json
import multiprocessing
import os
from pathlib import Path
import sys

import yaml


def _expand_grid(config: dict) -> list[dict]:
    shared = config.copy()
    if shared.get("parent_run_id") is not None:
        raise ValueError("the scratch launcher cannot inherit a parent checkpoint")
    architectures = shared.pop("architectures", None)
    if architectures is None:
        architectures = [shared["arch"]]
    seeds = shared.pop("train_seeds", None)
    if seeds is None:
        seeds = [shared["train_seed"]]
    if not isinstance(architectures, list) or not architectures:
        raise ValueError("architectures must be a nonempty list")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("train_seeds must be a nonempty list")
    budgets = shared.pop("step_budgets", None)
    if budgets is not None and (
        "env_steps" in shared or not isinstance(budgets, dict)
        or set(budgets) != set(architectures)
        or any(type(value) is not int or value < 1 for value in budgets.values())
    ):
        raise ValueError("step_budgets must give one positive budget per architecture and replace env_steps")
    jobs = [{**shared, "arch": arch, "train_seed": seed} for arch in architectures for seed in seeds]
    if budgets is not None:
        for job in jobs:
            job["env_steps"] = budgets[job["arch"]]
    if "run_id" in shared and len(jobs) != 1:
        raise ValueError("run_id can only override the ID of a single run")
    return jobs


def _run(config: dict, runs: Path) -> str:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from .logging import archive_attempt
    from .train import run_id_for, train_run

    run_id = run_id_for(config)
    locks = runs / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{run_id}.lock").open("a") as lock:
        # The OS releases the lock even if a worker is killed mid-run.
        flock(lock, LOCK_EX)
        path = runs / run_id
        message = ""
        if path.exists() or path.is_symlink():
            try:
                meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
            except (FileNotFoundError, NotADirectoryError, ValueError):
                meta = None
            if isinstance(meta, dict) and meta.get("status") == "done":
                return f"{run_id} already complete"

            destination = archive_attempt(path)
            message = f" (previous attempt archived at {destination})"

        train_run(config, runs)
        return f"{run_id} complete{message}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 2))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("config must be a YAML mapping")
        jobs = _expand_grid(config)
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        parser.error(str(error))

    failed = False
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(jobs)),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        futures = {pool.submit(_run, job, args.runs): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                print(future.result(), flush=True)
            except Exception as error:
                failed = True
                print(f"{job['arch']} seed {job['train_seed']} failed: {error}", file=sys.stderr, flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
