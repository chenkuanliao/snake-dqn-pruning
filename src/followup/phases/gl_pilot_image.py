"""Group-lasso pilot for the image tasks (pilot seed 200 only).

For each task and lambda, train a group-lasso 16-128 reference for the task's
reference budget, then cut it to every target and score the cut model on the
validation seeds (a one-interval fine-tune run records the step-0 score).
Rule: take the largest lambda whose reference keeps >= 90% of the plain
pilot reference's validation score; among those, prefer the best mean
validation right after the cut. Plain references come from pilot_cnn.
"""

from .image import image_jobs  # noqa: F401  (shared settings)
from .image import REF_ARCH, base
from .tasks import TASKS

PHASE = "gl_pilot_image"
GPU = True
LAMBDAS = {"lam1em4": 1e-4, "lam3em4": 3e-4, "lam1em3": 1e-3}
SEED = 200


def jobs():
    out = []
    for task, t in TASKS.items():
        b = base(t["env"], gamma=t["gamma"])
        T = t["ref_steps"]
        every = T // 10
        for code, lam in LAMBDAS.items():
            name = f"{task}_glref_{code}"
            out.append({"type": "train", "name": f"{name}_s{SEED}", "config": {
                **b, "arch": REF_ARCH, "seed": SEED, "steps": T, "eps_decay": T // 10,
                "eval_every": every, "select_budgets": [T], "gl_lambda": lam}})
            for target in t["targets"]:
                probe = {**b, "arch": target, "seed": SEED * 100 + 50, "steps": 8 * 1000,
                         "eps_start": 0.05, "eps_decay": 8, "eval_every": 8 * 1000,
                         "select_budgets": [8 * 1000], "warmup": 10**9}
                out.append({"type": "prune", "name": f"{task}_cut_{code}_{target}_s{SEED}",
                            "parent": f"{name}_s{SEED}", "parent_budget": T,
                            "stages": [{"arch": target, "method": "group", "config": probe}]})
        for target in t["targets"]:
            probe = {**b, "arch": target, "seed": SEED * 100 + 50, "steps": 8 * 1000, "eps_start": 0.05,
                     "eps_decay": 8, "eval_every": 8 * 1000, "select_budgets": [8 * 1000], "warmup": 10**9}
            out.append({"type": "prune", "name": f"{task}_cut_plain_{target}_s{SEED}",
                        "parent": f"../pilot_cnn/{t['pilot_name']}_16-128_s{SEED}", "parent_budget": t["pilot_steps"],
                        "stages": [{"arch": target, "method": "l1_out", "config": probe}]})
    return out
