"""Image tasks for Phases C and D and their budgets (fixed from pilot_cnn).

T is the reference budget, N = T / 2 the fine-tuning budget per pruned model.
Targets keep the 16-128 reference's channel:hidden ratio at 1/2, 1/4 and 1/8
width (about 1/4, 1/16 and 1/64 of the dense-layer parameters).
"""

TARGETS = ["8-64", "4-32", "2-16"]
GRID = {"kind": "snake_grid", "max_steps_without_food": 100, "distance_shaping": 0.05}

TASKS = {
    "grid": {"env": GRID, "gamma": 0.97, "ref_steps": 1_000_000, "ft_steps": 500_000,
             "targets": TARGETS, "pilot_name": "grid", "pilot_steps": 1_000_000},
    "breakout": {"env": {"kind": "minatar", "game": "breakout"}, "gamma": 0.99, "ref_steps": 2_000_000,
                 "ft_steps": 1_000_000, "targets": TARGETS, "pilot_name": "breakout", "pilot_steps": 2_000_000},
    "space_invaders": {"env": {"kind": "minatar", "game": "space_invaders"}, "gamma": 0.99,
                       "ref_steps": 2_000_000, "ft_steps": 1_000_000, "targets": TARGETS,
                       "pilot_name": "spaceinvaders", "pilot_steps": 2_000_000},
}
# Chosen from pilot_cnn by the rule in followup/notes/decisions.md: 4-32 scratch
# keeps 0.39 of the 16-128 validation score (Asterix 0.53, Seaquest 0.98).
HARD_GAME = "space_invaders"
