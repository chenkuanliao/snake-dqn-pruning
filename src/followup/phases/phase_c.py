"""Phase C: grid Snake, where the network must read the board itself."""

from .image import image_jobs
from .tasks import TASKS

PHASE = "phase_c"
GPU = True
SEEDS = [0, 1, 2, 3, 4]
# gl_pilot_image (grid, seed 200): the 90% rule picks 1e-4 (reference 25.13 vs
# plain 27.67), but its cuts keep almost nothing (<= 1.0 validation food).
# 3e-4 misses the rule by 0.3% (24.83) and is the only setting whose 8-64 cut
# keeps the whole policy (24.83), so it runs as a labeled secondary arm.
GL_LAMBDAS = {"gl": 1e-4, "gl3": 3e-4}


def jobs():
    t = TASKS["grid"]
    return image_jobs(t["env"], gamma=t["gamma"], ref_steps=t["ref_steps"], ft_steps=t["ft_steps"],
                      targets=t["targets"], seeds=SEEDS, gl_lambdas=GL_LAMBDAS)
