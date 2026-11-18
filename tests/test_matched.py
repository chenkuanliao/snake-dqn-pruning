"""Matched records must preserve both architecture and lineage cost."""

import pytest

from scripts.aggregate import matched_pairs
from snake_rl.launch import _expand_grid


def test_launcher_applies_each_architectures_budget():
    jobs = _expand_grid({
        "experiment": "matched",
        "architectures": ["4-2", "8-4"],
        "train_seeds": [0, 1],
        "step_budgets": {"4-2": 175, "8-4": 160},
    })
    assert [(job["arch"], job["train_seed"], job["env_steps"]) for job in jobs] == [
        ("4-2", 0, 175), ("4-2", 1, 175), ("8-4", 0, 160), ("8-4", 1, 160),
    ]


def test_pair_uses_full_lineage_and_rejects_a_budget_mismatch():
    common = {"status": "done", "train_seed": 0, "parent_run_id": None}
    reference = {
        **common, "run_id": "ref", "experiment": "reference", "arch": "64-32",
        "env_steps_own": 100, "env_steps_total": 100, "wall_time_s": 8,
    }
    prune = {
        **common, "run_id": "pruned", "experiment": "prune", "arch": "8-4",
        "param_count": 147, "parent_run_id": "ref",
        "env_steps_own": 15, "env_steps_total": 115, "wall_time_s": 2,
        "heldout_mean_score": 21.5,
    }
    scratch = {
        **common, "run_id": "scratch", "experiment": "matched", "arch": "8-4",
        "param_count": 147, "env_steps_own": 115, "env_steps_total": 115,
        "wall_time_s": 12, "heldout_mean_score": 24.5,
    }
    row, = matched_pairs([scratch, reference, prune])
    assert row["env_steps_total"] == 115
    assert (row["pruned_train_wall_time_s"], row["scratch_train_wall_time_s"]) == (10, 12)
    assert (row["pruned_heldout_mean_score"], row["scratch_heldout_mean_score"]) == (21.5, 24.5)
    with pytest.raises(ValueError, match="same-budget"):
        list(matched_pairs([reference, prune, {**scratch, "env_steps_total": 114}]))
