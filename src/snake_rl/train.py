"""Train a CPU DQN and write its local run record."""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
from random import Random
import re
from shutil import copyfile
import subprocess
from time import perf_counter

import torch
from torch import nn

from .dqn import DQN, ReplayBuffer
from .env import SnakeEnv
from .logging import append_row, initialize_run, write_json
from .model import build_model, checkpoint_digest


HELDOUT_SEEDS = range(10000, 10100)
DEFAULTS = {
    "validation_seeds": list(range(1000, 1050)),
    "max_steps_without_food": 100,
    "food_reward": 1.0,
    "collision_reward": -1.0,
    "distance_shaping": 0.05,
    "eval_every": 20_000,
    "buffer_size": 50_000,
    "warmup_steps": 1_000,
    "update_every": 4,
    "batch_size": 128,
    "target_sync_every": 1_000,
    "gamma": 0.97,
    "lr": 0.0007,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay_steps": 80_000,
    "log_every_updates": 100,
}


def _check_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError(f"invalid run ID: {run_id!r}")
    return run_id


def run_id_for(config: dict) -> str:
    if "run_id" in config:
        return _check_run_id(config["run_id"])
    return _check_run_id(f"{config['experiment']}_{config['arch']}_s{config['train_seed']}")


def _resolve_config(config: dict, parent_run_id: str | None) -> dict:
    if not isinstance(config["experiment"], str) or not config["experiment"]:
        raise ValueError("experiment must be a nonempty string")
    resolved = {**DEFAULTS, **config, "run_id": run_id_for(config), "parent_run_id": parent_run_id}
    for key, minimum in {
        "train_seed": 0,
        "env_steps": 1,
        "max_steps_without_food": 1,
        "eval_every": 1,
        "buffer_size": 1,
        "warmup_steps": 0,
        "update_every": 1,
        "batch_size": 1,
        "target_sync_every": 1,
        "epsilon_decay_steps": 1,
        "log_every_updates": 1,
    }.items():
        value = resolved[key]
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")

    if resolved["train_seed"] >= 2**64:
        raise ValueError("train_seed must be less than 2**64")
    if resolved["batch_size"] > resolved["buffer_size"]:
        raise ValueError("batch_size must not exceed buffer_size")
    for key in ("food_reward", "collision_reward", "distance_shaping", "gamma", "lr",
                "epsilon_start", "epsilon_end"):
        if type(resolved[key]) not in (int, float) or not math.isfinite(resolved[key]):
            raise ValueError(f"{key} must be finite")
    if resolved["lr"] <= 0 or not 0 <= resolved["gamma"] <= 1:
        raise ValueError("lr must be positive and gamma must be between zero and one")
    if not 0 <= resolved["epsilon_end"] <= resolved["epsilon_start"] <= 1:
        raise ValueError("epsilon must decay within [0, 1]")

    seeds = resolved["validation_seeds"]
    if isinstance(seeds, dict) and set(seeds) == {"start", "end"}:
        start, end = seeds["start"], seeds["end"]
        if type(start) is not int or type(end) is not int:
            raise ValueError("validation seed range endpoints must be integers")
        seeds = range(start, end + 1)
    if not isinstance(seeds, (list, tuple, range)) or not seeds or any(
        type(seed) is not int for seed in seeds
    ):
        raise ValueError("validation_seeds must be a nonempty integer list or an inclusive start/end range")
    if resolved["train_seed"] in HELDOUT_SEEDS or any(seed in HELDOUT_SEEDS for seed in seeds):
        raise ValueError("training and validation seeds must be disjoint from the held-out set")
    resolved["validation_seeds"] = list(seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError("validation seeds must be unique")
    if resolved["experiment"] == "reference" and list(seeds) != DEFAULTS["validation_seeds"]:
        raise ValueError("reference validation requires exactly the fixed validation set")
    return resolved


def train_run(
    config: dict,
    runs: Path,
    *,
    initial_model: nn.Sequential | None = None,
    parent_run_id: str | None = None,
    prune_record: dict | None = None,
) -> Path:
    """Train for exactly env_steps actions and return the new run directory.

    An initial model supplies weights for the configured architecture. The
    optimizer, replay buffer, target, and all schedules start fresh. A pruning
    record supplies cut details; the trainer adds the selected result and budget.
    """
    config = _resolve_config(config, parent_run_id)
    run_id = config["run_id"]
    path = runs / run_id
    ancestor_steps = 0
    if prune_record is not None and parent_run_id is None:
        raise ValueError("a pruning run requires a parent")
    if parent_run_id is not None:
        parent_run_id = _check_run_id(parent_run_id)
        if parent_run_id == run_id:
            raise ValueError("a run cannot be its own parent")
        if initial_model is None:
            raise ValueError("a lineage run requires inherited weights")
        parent_path = runs / parent_run_id
        parent_meta = json.loads((parent_path / "meta.json").read_text(encoding="utf-8"))
        parent_checkpoint = Path("checkpoints") / "final.pt"
        if parent_meta["status"] != "done" or not (parent_path / parent_checkpoint).is_file():
            raise ValueError("a lineage run requires a completed parent with a selected checkpoint")
        ancestor_steps = parent_meta["env_steps_total"]
        config["parent_checkpoint"] = parent_checkpoint.as_posix()
        config["parent_checkpoint_sha256"] = checkpoint_digest(parent_path / parent_checkpoint)

    from .evaluate import evaluate

    torch.set_num_threads(1)
    train_seed = config["train_seed"]
    rng_seed = str(train_seed)
    model_seed = train_seed
    if prune_record is not None:
        rng_seed = f"{train_seed}:prune:{prune_record['cut']}"
        config["rng_substream"] = rng_seed
        model_seed = Random(f"{rng_seed}:model").getrandbits(64)
    action_rng = Random(f"{rng_seed}:actions")
    replay_rng = Random(f"{rng_seed}:replay")
    game_rng = Random(f"{rng_seed}:games")
    validation_seeds = set(config["validation_seeds"])

    def game_seed() -> int:
        seed = game_rng.getrandbits(64)
        while seed in HELDOUT_SEEDS or seed in validation_seeds:
            seed = game_rng.getrandbits(64)
        return seed

    arch = config["arch"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(model_seed)
        model = build_model(arch)
    if initial_model is not None:
        model.load_state_dict(initial_model.state_dict())
    agent = DQN(model, lr=config["lr"], gamma=config["gamma"])
    replay = ReplayBuffer(config["buffer_size"], replay_rng)
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True,
    ).strip()

    initialize_run(path, config, pruning=prune_record is not None)
    started = perf_counter()
    meta = {
        "run_id": run_id,
        "experiment": config["experiment"],
        "arch": arch,
        "param_count": sum(parameter.numel() for parameter in model.parameters()),
        "train_seed": train_seed,
        "parent_run_id": parent_run_id,
        "env_steps_own": 0,
        "env_steps_total": ancestor_steps,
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
    env_step = 0
    try:
        env = SnakeEnv(
            max_steps_without_food=config["max_steps_without_food"],
            food_reward=config["food_reward"],
            collision_reward=config["collision_reward"],
            distance_shaping=config["distance_shaping"],
            seed=game_seed(),
        )
        state = env.observe()
        episode, update = 0, 0
        episode_start = perf_counter()
        episode_return = 0.0
        best_checkpoint, best_score = None, -math.inf
        budget = config["env_steps"]
        while env_step < budget:
            fraction = min(env_step / config["epsilon_decay_steps"], 1.0)
            epsilon = config["epsilon_start"] + fraction * (config["epsilon_end"] - config["epsilon_start"])
            action = agent.act(state, epsilon, action_rng)
            next_state, reward, done, info = env.step(action)
            env_step += 1
            replay.append((state, action, reward, next_state, done))
            state = next_state
            episode_return += reward

            if done:
                episode += 1
                append_row(path, "episodes", {
                    "episode": episode,
                    "env_step": env_step,
                    "score": info["score"],
                    "length": info["length"],
                    "train_return": episode_return,
                    "epsilon": epsilon,
                    "death_cause": info["death_cause"],
                    "wall_time_s": perf_counter() - episode_start,
                })

            if (
                env_step >= config["warmup_steps"]
                and env_step % config["update_every"] == 0
                and len(replay) >= config["batch_size"]
            ):
                update += 1
                log_update = update % config["log_every_updates"] == 0
                metrics = agent.update(replay.sample(config["batch_size"]), diagnostics=log_update)
                if log_update:
                    append_row(path, "updates", {"update": update, "env_step": env_step, **metrics})

            if env_step % config["target_sync_every"] == 0:
                agent.sync_target()

            if env_step % config["eval_every"] == 0 or env_step == budget:
                checkpoint = Path("checkpoints") / f"step_{env_step}.pt"
                torch.save(
                    {"arch": arch, "env_step": env_step, "state_dict": model.state_dict()},
                    path / checkpoint,
                )
                model.eval()
                with torch.inference_mode():
                    result = evaluate(
                        model, config["validation_seeds"],
                        max_steps_without_food=config["max_steps_without_food"],
                    )
                model.train()
                score = result["mean_score"]
                if not math.isfinite(score):
                    raise ValueError("non-finite validation mean")
                append_row(path, "evals", {
                    "env_step": env_step,
                    "checkpoint": checkpoint.as_posix(),
                    "val_mean_score": score,
                    "val_std_score": result["std_score"],
                    "val_mean_length": result["mean_length"],
                    "frac_wall": result["frac_wall"],
                    "frac_self": result["frac_self"],
                    "frac_timeout": result["frac_timeout"],
                })
                if score > best_score:
                    best_checkpoint, best_score = path / checkpoint, score
                meta.update(env_steps_own=env_step, env_steps_total=ancestor_steps + env_step)
                write_json(path / "meta.json", meta)

            if done and env_step < budget:
                state = env.reset(game_seed())
                episode_start = perf_counter()
                episode_return = 0.0

        copyfile(best_checkpoint, path / "checkpoints" / "final.pt")
        if prune_record is not None:
            append_row(path, "prune_log", {
                **prune_record,
                "widths_after": arch,
                "params_after": meta["param_count"],
                "val_score_after_ft": best_score,
                "ft_env_steps": env_step,
                "cumulative_env_steps": ancestor_steps + env_step,
                "checkpoint": best_checkpoint.relative_to(path).as_posix(),
            })
        meta["status"] = "done"
    except BaseException:
        meta["status"] = "failed"
        raise
    finally:
        meta.update(
            env_steps_own=env_step,
            env_steps_total=ancestor_steps + env_step,
            finished_at=datetime.now(timezone.utc).isoformat(),
            wall_time_s=perf_counter() - started,
        )
        write_json(path / "meta.json", meta)
    return path
