"""Shared settings for the feature-Snake phases (A and B)."""

SNAKE = {"kind": "snake_features", "max_steps_without_food": 100, "distance_shaping": 0.05}
VAL = list(range(1000, 1050))
HELDOUT = list(range(10000, 10100))
SEEDS = list(range(10))
REF_ARCH = "64-32"
REF_STEPS = 100_000
# Fine-tuning budget N per target = 15k per cut of the original schedule.
TARGETS = {"32-16": 30_000, "16-8": 45_000, "8-4": 60_000}
ITER_PATH = ["48-24", "32-16", "16-8", "8-4"]

BASE = {"env": SNAKE, "val_seeds": VAL, "heldout_seeds": HELDOUT, "eval_every": 5_000}

# Fine-tuning recipes. "orig" is the original study's; "hi" restores the
# scratch learning rate and more exploration to repair a damaged policy.
RECIPES = {
    "orig": {"lr": 3e-4, "eps_start": 0.20, "eps_end": 0.05},
    "hi": {"lr": 7e-4, "eps_start": 0.50, "eps_end": 0.05},
}


def ft_config(seed, arch, steps, recipe, stage_seed):
    return {**BASE, **RECIPES[recipe], "arch": arch, "seed": stage_seed, "steps": steps,
            "eps_decay": int(steps * 0.8), "select_budgets": [steps]}


def ref_job(seed, name="ref", **extra):
    return {"type": "train", "name": f"{name}_s{seed}", "config": {
        **BASE, "arch": REF_ARCH, "seed": seed, "steps": REF_STEPS, "select_budgets": [REF_STEPS], **extra}}
