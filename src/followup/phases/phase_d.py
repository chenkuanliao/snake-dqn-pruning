"""Phase D: MinAtar, one easy game (Breakout) and one hard game.

Run one game at a time: ``python -m followup.runner phase_d --only breakout_``
(job names are prefixed with the game).
"""

from .image import image_jobs
from .tasks import HARD_GAME, TASKS

PHASE = "phase_d"
GPU = True
SEEDS = [0, 1, 2, 3, 4]
GL_LAMBDAS = {}  # per game: {arm code: lambda}, from gl_pilot_image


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
