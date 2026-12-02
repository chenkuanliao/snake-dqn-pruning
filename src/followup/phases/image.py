"""Shared job builder for the image tasks (grid Snake and MinAtar).

Per task: a 16-128 CNN reference trained for T frames, then for each target
size and seed:
- scratch:      the target from random weights for T + N frames (also scored at T)
- oneshot_l1:   one outgoing-L1 cut of the reference, fine-tuned for N frames
- reinit:       the target from random weights for the same N frames and recipe
- gl_group:     one group-norm cut of a group-lasso reference, fine-tuned for N
Fine-tuning follows Phase A's `hi` recipe in spirit: the scratch learning
rate, with exploration restarting at 0.5 and decaying over 80% of N.
"""

REF_ARCH = "16-128"
VAL = list(range(1000, 1030))
HELDOUT = list(range(10000, 10100))


def base(env, *, gamma):
    return {"env": env, "n_envs": 8, "device": "cpu", "lr": 2.5e-4, "gamma": gamma,
            "buffer_size": 100_000, "batch_size": 128, "update_every": 4, "warmup": 5_000,
            "target_sync_every": 4_000, "eps_start": 1.0, "eps_end": 0.05,
            "val_seeds": VAL, "heldout_seeds": HELDOUT}


def image_jobs(env, *, gamma, ref_steps, ft_steps, targets, seeds, gl_lambdas=None, evals=10):
    """``gl_lambdas`` maps an arm code (e.g. "gl", "gl3") to its group-lasso strength."""
    gl_lambdas = gl_lambdas or {}
    T, N = ref_steps, ft_steps
    every = T // evals
    if N % every:
        raise ValueError("fine-tune budget must be a multiple of the eval interval")
    b = base(env, gamma=gamma)
    eps_decay = T // 10
    ref = lambda name, seed, **extra: {"type": "train", "name": f"{name}_s{seed}", "gpu_pref": True, "config": {
        **b, "arch": REF_ARCH, "seed": seed, "steps": T, "eps_decay": eps_decay,
        "eval_every": every, "select_budgets": [T], **extra}}
    ft = lambda seed, arch: {**b, "arch": arch, "seed": seed * 100 + 50, "steps": N, "eps_start": 0.5,
                             "eps_decay": int(N * 0.8) // 8 * 8, "eval_every": every, "select_budgets": [N]}
    out = [ref("ref", s) for s in seeds]
    for code, lam in gl_lambdas.items():
        out += [ref(f"{code}ref", s, gl_lambda=lam) for s in seeds]
    for seed in seeds:
        for target in targets:
            tag = f"{target}_s{seed}"
            out.append({"type": "train", "name": f"scratch_{tag}", "config": {
                **b, "arch": target, "seed": seed, "steps": T + N, "eps_decay": eps_decay,
                "eval_every": every, "select_budgets": [T, T + N]}})
            out.append({"type": "prune", "name": f"oneshot_l1_{tag}", "parent": f"ref_s{seed}",
                        "parent_budget": T, "stages": [
                            {"arch": target, "method": "l1_out", "config": ft(seed, target)}]})
            out.append({"type": "reinit", "name": f"reinit_{tag}", "config": ft(seed, target)})
            for code in gl_lambdas:
                out.append({"type": "prune", "name": f"{code}_group_{tag}", "parent": f"{code}ref_s{seed}",
                            "parent_budget": T, "stages": [
                                {"arch": target, "method": "group", "config": ft(seed, target)}]})
    return out
