"""Pilot for the image tasks: learning speed and whether capacity matters.

Grid Snake and four MinAtar candidates, reference CNN 16-128 versus small
scratch CNNs, 2 pilot seeds (200-201), short budgets. Used only to fix the
frame budgets and to pick the hard MinAtar game; no main-seed run is touched.
"""

PHASE = "pilot_cnn"
GPU = True

GRID = {"kind": "snake_grid", "max_steps_without_food": 100, "distance_shaping": 0.05}
GAMES = ["breakout", "space_invaders", "asterix", "seaquest"]


def image_config(env, arch, seed, steps, *, gamma=0.99):
    return {"env": env, "arch": arch, "seed": seed, "steps": steps, "device": "cuda", "n_envs": 8,
            "lr": 2.5e-4, "gamma": gamma, "buffer_size": 100_000, "batch_size": 128, "update_every": 4,
            "warmup": 5_000, "target_sync_every": 4_000, "eps_start": 1.0, "eps_end": 0.05,
            "eps_decay": steps // 10, "eval_every": steps // 10, "select_budgets": [steps],
            "val_seeds": list(range(1000, 1030)), "heldout_seeds": list(range(10000, 10100))}


def jobs():
    out = []
    for seed in (200, 201):
        for arch in ("16-128", "4-32", "2-16"):
            out.append({"type": "train", "name": f"grid_{arch}_s{seed}",
                        "config": image_config(GRID, arch, seed, 1_000_000, gamma=0.97)})
            for game in GAMES:
                out.append({"type": "train", "name": f"{game.replace('_', '')}_{arch}_s{seed}",
                            "config": image_config({"kind": "minatar", "game": game}, arch, seed, 2_000_000)})
    return out
