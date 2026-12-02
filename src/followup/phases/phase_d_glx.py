"""Exploratory: a group-lasso arm (lambda 1e-4) for both MinAtar games.

Added after Phase C, against the pre-set pilot rule (see decisions). Runs into
the Phase D directory so it pairs with the same seeds' scratch runs; the arm
is named ``glx`` to keep it apart from the pre-registered conditions.
"""

from .image import image_jobs
from .tasks import TASKS

PHASE = "phase_d"
GPU = True
SEEDS = [0, 1, 2, 3, 4]
LAMBDA = 1e-4


def jobs():
    out = []
    for game in ["breakout", "space_invaders"]:
        t = TASKS[game]
        for job in image_jobs(t["env"], gamma=t["gamma"], ref_steps=t["ref_steps"], ft_steps=t["ft_steps"],
                              targets=t["targets"], seeds=SEEDS, gl_lambdas={"glx": LAMBDA}):
            if not job["name"].startswith("glx"):
                continue
            job["name"] = f"{game}_{job['name']}"
            if job["type"] == "prune":
                job["parent"] = f"{game}_{job['parent']}"
            out.append(job)
    return out
