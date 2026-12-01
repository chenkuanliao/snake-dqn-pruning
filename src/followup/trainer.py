"""One DQN trainer for every follow-up phase.

A run trains for ``steps`` environment frames (summed over ``n_envs``
parallel copies), evaluates greedily on fixed validation seeds every
``eval_every`` frames, and keeps the best validation checkpoint for each
budget in ``select_budgets``. Held-out seeds are scored only for those
selected checkpoints, after training, so they never influence selection.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from random import Random
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import nets
from .envs import make_env

DEFAULTS = {
    "n_envs": 1,
    "device": "cpu",
    "lr": 7e-4,
    "gamma": 0.97,
    "buffer_size": 50_000,
    "batch_size": 128,
    "update_every": 4,
    "warmup": 1_000,
    "target_sync_every": 1_000,
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay": 80_000,
    "eval_every": 20_000,
    "gl_lambda": 0.0,
    "gradual": None,
    "eval_initial": True,
}


def net_spec(env) -> dict:
    shape = tuple(env.obs_shape)
    return {"kind": "mlp" if len(shape) == 1 else "cnn", "in_shape": list(shape),
            "n_actions": env.num_actions}


@torch.inference_mode()
def evaluate(model, env_spec, seeds, *, device="cpu") -> dict:
    """Greedy play, one episode per seed, all seeds advanced as one batch."""
    envs = [make_env(env_spec) for _ in seeds]
    obs = [env.reset(seed) for env, seed in zip(envs, seeds)]
    live = list(range(len(envs)))
    scores = [0.0] * len(envs)
    lengths = [0] * len(envs)
    causes = [None] * len(envs)
    model.eval()
    while live:
        batch = torch.from_numpy(np.stack([obs[i] for i in live])).to(device)
        actions = model(batch).argmax(1).tolist()
        still = []
        for i, action in zip(live, actions):
            obs[i], _, terminal, truncated, info = envs[i].step(action)
            if terminal or truncated:
                scores[i], lengths[i], causes[i] = float(info["score"]), info["length"], info["cause"]
            else:
                still.append(i)
        live = still
    out = {"mean": float(np.mean(scores)), "sd": float(np.std(scores)),
           "mean_length": float(np.mean(lengths)), "scores": scores}
    for cause in sorted({c for c in causes if c}):
        out[f"frac_{cause}"] = float(np.mean([c == cause for c in causes]))
    return out


class Replay:
    def __init__(self, capacity, obs_shape, seed):
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros_like(self.obs)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.terminal = np.zeros(capacity, dtype=np.bool_)
        self.capacity, self.size, self.pos = capacity, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, o, a, r, o2, d):
        i = self.pos
        self.obs[i], self.action[i], self.reward[i], self.next_obs[i], self.terminal[i] = o, a, r, o2, d
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n, device):
        idx = self.rng.choice(self.size, n, replace=False)
        to = lambda x: torch.from_numpy(x[idx]).to(device)
        return (to(self.obs).float(), to(self.action), to(self.reward), to(self.next_obs).float(),
                to(self.terminal))


def _gradual_widths(full, target, frame, g):
    t0, t1 = g["start"], g["end"]
    p = min(max((frame - t0) / (t1 - t0), 0.0), 1.0)
    frac = 1 - (1 - p) ** 3
    return [round(f - (f - t) * frac) for f, t in zip(full, target)]


def train(config: dict, out: Path, *, init_state: dict | None = None) -> dict:
    """Train one run into ``out`` and return its summary.

    ``init_state`` is ``{"arch": ..., "state_dict": ...}`` for runs that start
    from inherited (pruned) weights.
    """
    cfg = {**DEFAULTS, **config}
    for key in ("steps", "eval_every", *(cfg.get("select_budgets") or [])):
        value = cfg[key] if isinstance(key, str) else key
        if value % cfg["n_envs"]:
            raise ValueError("steps, eval_every and budgets must be multiples of n_envs")
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device(cfg["device"])
    seed = cfg["seed"]
    rng = Random(f"{seed}:actions")
    game_rng = Random(f"{seed}:games")
    reserved = set(cfg["val_seeds"]) | set(cfg["heldout_seeds"])

    def new_game_seed():
        s = game_rng.getrandbits(63)
        while s in reserved:
            s = game_rng.getrandbits(63)
        return s

    env_spec = cfg["env"]
    envs = [make_env(env_spec) for _ in range(cfg["n_envs"])]
    net = net_spec(envs[0])
    arch = cfg["arch"] if init_state is None else init_state["arch"]
    torch.manual_seed(Random(f"{seed}:model").getrandbits(63))
    model = nets.build(net, arch)
    if init_state is not None:
        model.load_state_dict(init_state["state_dict"])
    model.to(device)
    target = nets.build(net, arch).to(device)
    target.load_state_dict(model.state_dict())
    target.requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    replay = Replay(cfg["buffer_size"], envs[0].obs_shape, Random(f"{seed}:replay").getrandbits(63))

    gradual = cfg["gradual"]
    mask = None
    if gradual:
        mask = nets.UnitMask(model)
        full_widths, target_widths = nets.widths(arch), nets.widths(gradual["target"])

    steps, budgets = cfg["steps"], sorted(cfg.get("select_budgets") or [cfg["steps"]])
    best = {b: (-math.inf, None) for b in budgets}
    evals, episode_rows, update_rows = [], [], []
    started = time.perf_counter()

    def deployable():
        """The model as it would ship: gradual runs are physically cut to their mask."""
        if mask is None:
            return model
        return nets.cut(model, net, mask.keep_lists()).to(device)

    def do_eval(frame):
        deployed = deployable()
        result = evaluate(deployed, env_spec, cfg["val_seeds"], device=device)
        model.train()
        row = {"frame": frame, "val_mean": result["mean"], "val_sd": result["sd"],
               "val_mean_length": result["mean_length"], "arch": nets.model_arch(deployed),
               "params": nets.param_count(deployed), "wall_s": time.perf_counter() - started}
        row.update({k: v for k, v in result.items() if k.startswith("frac_")})
        evals.append(row)
        with (out / "progress.json").open("w") as f:
            json.dump({"frame": frame, "of": cfg["steps"], "wall_s": row["wall_s"], "val_mean": row["val_mean"]}, f)
        if frame > 0 and (not gradual or row["arch"] == gradual["target"]):
            for b in budgets:
                if frame <= b and result["mean"] > best[b][0]:
                    path = out / "checkpoints" / f"best_{b}.pt"
                    torch.save({"arch": nets.model_arch(deployed), "net": net,
                                "state_dict": {k: v.cpu() for k, v in deployed.state_dict().items()},
                                "frame": frame}, path)
                    best[b] = (result["mean"], frame)

    if cfg["eval_initial"]:
        do_eval(0)
    obs = [env.reset(new_game_seed()) for env in envs]
    returns = [0.0] * len(envs)
    frame, updates, update_credit = 0, 0, 0.0
    next_eval = cfg["eval_every"]
    while frame < steps:
        eps = cfg["eps_start"] + min(frame / cfg["eps_decay"], 1.0) * (cfg["eps_end"] - cfg["eps_start"])
        with torch.no_grad():
            greedy = model(torch.from_numpy(np.stack(obs)).to(device)).argmax(1).tolist()
        for i, env in enumerate(envs):
            action = rng.randrange(env.num_actions) if rng.random() < eps else greedy[i]
            nxt, reward, terminal, truncated, info = env.step(action)
            replay.add(obs[i], action, reward, nxt, terminal)
            returns[i] += reward
            frame += 1
            if terminal or truncated:
                episode_rows.append({"frame": frame, "score": info["score"], "length": info["length"],
                                     "return": returns[i], "cause": info["cause"], "eps": eps})
                returns[i] = 0.0
                nxt = env.reset(new_game_seed())
            obs[i] = nxt
            if frame % cfg["target_sync_every"] == 0:
                target.load_state_dict(model.state_dict())
            if mask is not None and frame % gradual["every"] == 0 and frame >= gradual["start"]:
                mask.prune_to(_gradual_widths(full_widths, target_widths, frame, gradual))
        if frame >= cfg["warmup"] and replay.size >= cfg["batch_size"]:
            update_credit += len(envs) / cfg["update_every"]
        while update_credit >= 1:
            update_credit -= 1
            o, a, r, o2, d = replay.sample(cfg["batch_size"], device)
            q = model(o).gather(1, a.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                y = r + cfg["gamma"] * target(o2).amax(1).masked_fill(d, 0.0)
            loss = F.smooth_l1_loss(q, y)
            penalty = cfg["gl_lambda"] * nets.group_lasso(model) if cfg["gl_lambda"] else None
            total = loss + penalty if penalty is not None else loss
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            if mask is not None:
                mask.apply()
            updates += 1
            if updates % 500 == 0:
                update_rows.append({"update": updates, "frame": frame, "loss": loss.item(),
                                    "mean_q": q.detach().mean().item(),
                                    "penalty": penalty.item() if penalty is not None else 0.0})
        if frame % 50_000 < len(envs):
            with (out / "progress.json").open("w") as f:
                json.dump({"frame": frame, "of": steps, "wall_s": time.perf_counter() - started,
                           "val_mean": evals[-1]["val_mean"] if evals else None}, f)
        if frame >= next_eval:
            do_eval(frame)
            next_eval += cfg["eval_every"]

    if not evals or evals[-1]["frame"] != steps:
        do_eval(steps)
    wall = time.perf_counter() - started

    selected = {}
    for b in budgets:
        score, at = best[b]
        if at is None:
            raise RuntimeError(f"no eligible checkpoint for budget {b}")
        ck = torch.load(out / "checkpoints" / f"best_{b}.pt", map_location="cpu", weights_only=False)
        m = nets.build(ck["net"], ck["arch"])
        m.load_state_dict(ck["state_dict"])
        m.to(device)
        held = evaluate(m, env_spec, cfg["heldout_seeds"], device=device)
        selected[str(b)] = {"frame": at, "val_mean": score, "heldout_mean": held["mean"],
                            "heldout_sd_games": held["sd"], "heldout_scores": held["scores"],
                            "heldout_mean_length": held["mean_length"],
                            **{k: v for k, v in held.items() if k.startswith("frac_")},
                            "arch": ck["arch"], "params": nets.param_count(m)}
    summary = {"config": cfg, "init_arch": None if init_state is None else init_state["arch"],
               "frames": frame, "updates": updates, "wall_s": wall, "selected": selected,
               "evals": evals}
    if init_state is not None and cfg.get("heldout_initial", True):
        m = nets.build(net, init_state["arch"])
        m.load_state_dict(init_state["state_dict"])
        summary["heldout_initial"] = evaluate(m.to(device), env_spec, cfg["heldout_seeds"],
                                              device=device)["mean"]
    for name, rows in (("evals", evals), ("episodes", episode_rows), ("updates", update_rows)):
        if rows:
            keys = list(dict.fromkeys(k for row in rows for k in row))
            with (out / f"{name}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


def load(path: Path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = nets.build(ck["net"], ck["arch"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck
