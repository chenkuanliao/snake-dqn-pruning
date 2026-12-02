"""Phase D: MinAtar, one easy game (Breakout) and one hard game.

Run one game at a time: ``python -m followup.runner phase_d --only breakout_``
(job names are prefixed with the game).
"""

from .image import image_jobs
from .tasks import HARD_GAME, TASKS

PHASE = "phase_d"
GPU = True
SEEDS = [0, 1, 2, 3, 4]
# gl_pilot_image (seed 200): no lambda keeps 90% of the plain reference's
# validation score in either game (Breakout 28.7 plain vs 24.3 / 13.4 / 2.9 for
# 1e-4 / 3e-4 / 1e-3; Space Invaders 92.6 vs 77.3 / 35.5 / 12.2), so by the
# pre-set rule Phase D has no group-lasso arm.
GL_LAMBDAS = {}


def jobs():
    out = []
    for game in ["breakout", HARD_GAME]:
        if game is None or game not in TASKS:
            continue
        t = TASKS[game]
        for job in image_jobs(t["env"], gamma=t["gamma"], ref_steps=t["ref_steps"], ft_steps=t["ft_steps"],
                              targets=t["targets"], seeds=SEEDS, gl_lambdas=GL_LAMBDAS.get(game)):
            job["name"] = f"{game}_{job['name']}"
            if job["type"] == "prune":
                job["parent"] = f"{game}_{job['parent']}"
            out.append(job)
    return out
