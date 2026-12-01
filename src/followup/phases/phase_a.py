"""Phase A: is the pruning gap a method problem? Diagnostic controls.

Per seed (10) and target size (32-16, 16-8, 8-4), with N the original
lineage's fine-tuning total for that size:
- scratch:        random init, scratch recipe, 100k + N frames (also scored at 100k)
- iter_l1_orig:   the original schedule (cut by outgoing L1 every 15k, orig recipe)
- oneshot_{l1,random}_{orig,hi}: one cut from the reference, then N frames
- reinit_{orig,hi}: same as one-shot but from random weights (no inheritance)
"""

from .common import (ITER_PATH, REF_STEPS, SEEDS, TARGETS, BASE, ft_config, ref_job)

PHASE = "phase_a"


def jobs():
    out = [ref_job(s) for s in SEEDS]
    for seed in SEEDS:
        for target, n in TARGETS.items():
            tag = f"{target}_s{seed}"
            out.append({"type": "train", "name": f"scratch_{tag}", "config": {
                **BASE, "arch": target, "seed": seed, "steps": REF_STEPS + n,
                "select_budgets": [REF_STEPS, REF_STEPS + n]}})
            path = ITER_PATH[: ITER_PATH.index(target) + 1]
            out.append({"type": "prune", "name": f"iter_l1_orig_{tag}", "parent": f"ref_s{seed}",
                        "parent_budget": REF_STEPS, "stages": [
                            {"arch": a, "method": "l1_out",
                             "config": ft_config(seed, a, 15_000, "orig", seed * 100 + k)}
                            for k, a in enumerate(path, start=1)]})
            for recipe in ("orig", "hi"):
                for method in ("l1_out", "random"):
                    short = "l1" if method == "l1_out" else method
                    out.append({"type": "prune", "name": f"oneshot_{short}_{recipe}_{tag}",
                                "parent": f"ref_s{seed}", "parent_budget": REF_STEPS, "stages": [
                                    {"arch": target, "method": method,
                                     "config": ft_config(seed, target, n, recipe, seed * 100 + 50)}]})
                cfg = ft_config(seed, target, n, recipe, seed * 100 + 50)
                out.append({"type": "reinit", "name": f"reinit_{recipe}_{tag}", "config": cfg})
    return out
