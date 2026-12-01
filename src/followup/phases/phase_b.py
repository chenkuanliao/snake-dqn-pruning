"""Phase B: does a stronger pruning method beat scratch on feature Snake?

Per seed (0-9) and target (32-16, 16-8, 8-4), all fine-tuning with the `hi`
recipe chosen in Phase A:
- gl_group_bc:  group-lasso (lambda 1e-4) reference -> one cut by group norm, bias compensated
- gl3_*:        the same with lambda 3e-4 (secondary arm)
- gl_group:     same without bias compensation (isolates bias compensation)
- l1_bc:        Phase A reference -> one outgoing-L1 cut, bias compensated
- gradual:      64-32 from scratch, structured magnitude pruning to the target
                between 20% and 80% of the matched budget (100k + N)
Scratch, one-shot L1 and reinit baselines come from Phase A.
"""

from .common import BASE, REF_ARCH, REF_STEPS, SEEDS, TARGETS, ft_config, ref_job

PHASE = "phase_b"
# Primary lambda: best pilot validation after fine-tuning (1e-4: 36.17 vs 34.26
# for 3e-4; 1e-3 and 3e-3 stop the reference from learning). 3e-4 is a labeled
# secondary arm because it is the only setting whose cut keeps a working
# policy before fine-tuning (pilot: 30.4 validation food right after the cut).
LAMBDAS = {"gl": 1e-4, "gl3": 3e-4}


def jobs():
    out = [ref_job(s, name=f"{code}ref", gl_lambda=lam) for code, lam in LAMBDAS.items() for s in SEEDS]
    for seed in SEEDS:
        for target, n in TARGETS.items():
            tag = f"{target}_s{seed}"
            ft = ft_config(seed, target, n, "hi", seed * 100 + 50)
            arms = [(f"{code}_group_bc", f"{code}ref_s{seed}", "group", True) for code in LAMBDAS]
            arms += [(f"{code}_group", f"{code}ref_s{seed}", "group", False) for code in LAMBDAS]
            arms += [("l1_bc", f"../phase_a/ref_s{seed}", "l1_out", True)]
            for name, parent, method, bc in arms:
                out.append({"type": "prune", "name": f"{name}_{tag}", "parent": parent,
                            "parent_budget": REF_STEPS,
                            "stages": [{"arch": target, "method": method, "bias_comp": bc, "config": ft}]})
            total = REF_STEPS + n
            out.append({"type": "train", "name": f"gradual_{tag}", "config": {
                **BASE, "arch": REF_ARCH, "seed": seed, "steps": total, "select_budgets": [total],
                "gradual": {"target": target, "start": int(total * 0.2) // 1000 * 1000,
                            "end": int(total * 0.8) // 1000 * 1000, "every": 1000}}})
    return out
