"""Run follow-up jobs: plain training runs and prune-then-fine-tune chains.

A job is a dict with a unique ``name``:
- ``{"type": "train", "config": {...}}``
- ``{"type": "prune", "parent": <run name>, "parent_budget": <int>,
     "stages": [{"arch": ..., "method": ..., "bias_comp": bool, "config": {...}}, ...]}``
  Each stage cuts the previous stage's selected model (the first stage cuts the
  parent's ``best_<parent_budget>.pt``) and fine-tunes it. Stage runs are named
  ``<name>/stage<k>``.
- ``{"type": "reinit", "config": {...}}`` is a train job that only differs in intent.

Finished runs (``summary.json`` present) are skipped, so a launch can resume.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import resource
from random import Random
import sys
import traceback

import numpy as np
import torch

from . import nets, trainer
from .envs import make_env


@torch.inference_mode()
def collect_states(model, env_spec, seeds, max_states=4096, device="cpu"):
    """States visited by the greedy policy on the given (validation) seeds."""
    states = []
    for seed in seeds:
        env = make_env(env_spec)
        obs = env.reset(seed)
        for _ in range(2000):
            states.append(obs)
            action = int(model(torch.from_numpy(obs).unsqueeze(0).to(device)).argmax())
            obs, _, terminal, truncated, _ = env.step(action)
            if terminal or truncated:
                break
    idx = np.random.default_rng(0).permutation(len(states))[:max_states]
    return torch.from_numpy(np.stack([states[i] for i in idx]))


def _on_device(job: dict, device: str) -> dict:
    job = json.loads(json.dumps(job))
    for cfg in [job.get("config")] + [st["config"] for st in job.get("stages", [])]:
        if cfg is not None:
            cfg["device"] = device
    return job


def run_job(job: dict, root: str, device: str | None = None) -> str:
    root = Path(root)
    if device is not None:
        job = _on_device(job, device)
    torch.set_num_threads(1)
    out = root / job["name"]
    if job["type"] in ("train", "reinit"):
        if not (out / "summary.json").is_file():
            trainer.train(job["config"], out)
        return job["name"], _peak_mb()
    parent = root / job["parent"] / "checkpoints" / f"best_{job['parent_budget']}.pt"
    model, ck = trainer.load(parent)
    net = ck["net"]
    for k, stage in enumerate(job["stages"], start=1):
        stage_out = out / f"stage{k}"
        if not (stage_out / "summary.json").is_file():
            cfg = stage["config"]
            target = nets.widths(stage["arch"])
            needs_states = stage["method"] == "activation" or stage.get("bias_comp")
            states = collect_states(model, cfg["env"], cfg["val_seeds"]) if needs_states else None
            gen = torch.Generator().manual_seed(Random(f"{cfg['seed']}:cut:{k}").getrandbits(63))
            unit_scores = nets.scores(model, stage["method"], states=states, generator=gen)
            keep = nets.keep_top(unit_scores, target)
            small = nets.cut(model, net, keep, bias_states=states if stage.get("bias_comp") else None)
            stage_out.mkdir(parents=True, exist_ok=True)
            (stage_out / "cut.json").write_text(json.dumps({
                "parent_arch": nets.model_arch(model), "arch": stage["arch"], "method": stage["method"],
                "bias_comp": bool(stage.get("bias_comp")), "keep": keep}, indent=1))
            trainer.train(cfg, stage_out, init_state={"arch": stage["arch"], "state_dict": small.state_dict()})
        best = max(int(b) for b in json.loads((stage_out / "summary.json").read_text())["selected"])
        model, ck = trainer.load(stage_out / "checkpoints" / f"best_{best}.pt")
    return job["name"], _peak_mb()


def _peak_mb() -> int:
    """Peak resident memory of this worker process (one process per job)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def _deps(job):
    return {job["parent"]} if job["type"] == "prune" else set()


def run_all(jobs: list[dict], root: Path, workers: int, gpu: bool = False, gpu_slots: int = 0) -> int:
    """Run jobs in dependency order. With ``gpu_slots`` > 0, that many jobs at a
    time run on the GPU and the rest on CPU (several processes sharing one GPU
    slow each other down, so a few GPU slots plus CPU workers is fastest)."""
    names = [j["name"] for j in jobs]
    if len(names) != len(set(names)):
        raise ValueError("job names must be unique")
    pending = {j["name"]: j for j in jobs}
    done = {j["name"] for j in jobs if j["type"] != "prune" and (root / j["name"] / "summary.json").is_file()}
    for name in done:
        pending.pop(name)
    failed = set()
    if not gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ctx = multiprocessing.get_context("spawn")
    # One fresh process per job: memory is returned after every job and the
    # logged peak belongs to that job alone.
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, max_tasks_per_child=1) as pool:
        running, devices, devices_seen = {}, {}, {}
        while pending or running:
            ready = [j for j in pending.values()
                     if all(d in done or (root / d / "summary.json").is_file() for d in _deps(j))
                     and j["name"] not in running.values()]
            blocked = [j for j in pending.values() if _deps(j) & failed]
            # Parents may live in another phase (e.g. "../phase_a/ref_s0").
            for j in blocked:
                print(f"skip {j['name']}: parent failed", flush=True)
                failed.add(j["name"])
                pending.pop(j["name"])
            # Big networks gain most from the GPU, so they are offered GPU slots first.
            ready.sort(key=lambda j: -int(bool(j.get("gpu_pref"))))
            for j in ready:
                if j["name"] in pending and len(running) < workers:
                    device = None
                    if gpu_slots:
                        free = sum(d == "cuda" for d in devices.values()) < gpu_slots
                        device = "cuda" if free and j.get("gpu_pref") else "cpu"
                    future = pool.submit(run_job, j, str(root), device)
                    running[future] = j["name"]
                    devices[future] = device
                    devices_seen[j["name"]] = device or "cpu"
                    pending.pop(j["name"])
            if not running:
                if pending:
                    raise RuntimeError(f"unsatisfiable dependencies: {sorted(pending)[:5]}")
                break
            future = next(as_completed(running))
            name = running.pop(future)
            devices.pop(future, None)
            try:
                _, peak = future.result()
                done.add(name)
                print(f"done {name} ({len(done)}/{len(jobs)}) device={devices_seen.get(name)} peak_rss_mb={peak}",
                      flush=True)
            except Exception:
                failed.add(name)
                print(f"FAILED {name}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
    return len(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", help="module under followup.phases, e.g. phase_a")
    parser.add_argument("--root", type=Path, default=Path("runs_followup"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--gpu-slots", type=int, default=0, help="jobs on the GPU at once (rest on CPU)")
    parser.add_argument("--only", default=None, help="substring filter on job names")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    module = importlib.import_module(f"followup.phases.{args.phase}")
    jobs = module.jobs()
    if args.only:
        keep = {j["name"] for j in jobs if args.only in j["name"]}
        keep |= {d for j in jobs if j["name"] in keep for d in _deps(j)}
        jobs = [j for j in jobs if j["name"] in keep]
    if args.list:
        for j in jobs:
            print(j["name"])
        print(len(jobs), "jobs")
        return 0
    gpu = getattr(module, "GPU", False)
    return run_all(jobs, args.root / module.PHASE, args.workers, gpu=gpu,
                   gpu_slots=args.gpu_slots if gpu else 0)


if __name__ == "__main__":
    raise SystemExit(main())
