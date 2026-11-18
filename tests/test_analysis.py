"""Phase 6 regressions for raw game order and seed-level aggregation."""

from collections import Counter
import json
from statistics import stdev

import pytest

from scripts.aggregate import write_csv
from scripts.analyze import ARCHITECTURES, HELDOUT_SEEDS, failure_summary, latency_summary, load_games, matched_summary


def test_heldout_game_order_and_applied_action_bins(tmp_path):
    run = dict(run_id="fixture", experiment="reference", heldout_checkpoint="final",
               heldout_mean_score=0, heldout_mean_length=199.5)
    games = [dict(game_seed=seed, length=(99, 100, 299, 300)[offset % 4], score=0, death_cause="wall")
             for offset, seed in enumerate(HELDOUT_SEEDS)]
    payload = dict(run_id="fixture", checkpoint="final", games=games)
    record = tmp_path / "fixture" / "heldout.json"
    record.parent.mkdir()
    record.write_text(json.dumps(payload), encoding="utf-8")
    load_games(tmp_path, run)
    assert run["failures"] == {("0–99", "wall"): 25, ("100–299", "wall"): 50, ("300+", "wall"): 25}

    games[0], games[1] = games[1], games[0]
    record.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly ordered held-out seeds"):
        load_games(tmp_path, run)


def test_failure_denominators_and_sample_sd():
    group = [dict(param_count=63, failures=Counter({("0–99", "wall"): 100})) for seed in range(5)]
    group[0]["failures"] = Counter({("0–99", "wall"): 97, ("300+", "self"): 2, ("300+", "wall"): 1})
    rows = {(row["length_bin"], row["death_cause"]): row for row in failure_summary({("sweep", "4"): group})}
    late_self = rows["300+", "self"]
    assert late_self["n_seeds"] == 5
    assert late_self["all_games_share_mean"] == pytest.approx(0.004)
    assert late_self["all_games_share_sd"] == pytest.approx(stdev([0.02, 0, 0, 0, 0]))
    assert late_self["n_conditional_seeds"] == 1
    assert late_self["within_bin_share_mean"] == pytest.approx(2 / 3)
    assert late_self["within_bin_share_sd"] is None
    empty = rows["100–299", "wall"]
    assert empty["n_conditional_seeds"] == 0
    assert empty["within_bin_share_mean"] is None


def test_latency_requires_valid_per_policy_timing_for_activation():
    group = [dict(run_id=f"activation-{seed}", param_count=1827, latency_warmup=1000, latency_samples=10000,
                  latency_threads=1, latency_affinity_count=1, latency_torch_median_us=10 + seed,
                  latency_torch_p95_us=20 + seed, latency_numpy_median_us=2 + seed, latency_numpy_p95_us=5 + seed)
             for seed in range(5)]
    groups = {("baseline", "random"): [dict(param_count=0)], ("prune_activation", "48-24"): group}
    row, = latency_summary(groups)
    assert row["latency_torch_median_us_mean"] == 12
    assert row["latency_torch_median_us_sd"] == pytest.approx(stdev(range(10, 15)))
    del group[0]["latency_numpy_p95_us"]
    with pytest.raises(ValueError, match="activation-0: missing or invalid latency_numpy_p95_us"):
        latency_summary(groups)


def test_matched_differences_are_computed_within_seed_and_verify_join(tmp_path, monkeypatch):
    arch = "2-1"
    monkeypatch.setitem(ARCHITECTURES, "matched", (arch,))
    pruned = [dict(run_id=f"prune-{seed}", param_count=33, env_steps_total=190000,
                   score=2 * seed + 2, total_train_wall_time_s=30 + seed) for seed in range(5)]
    scratch = [dict(run_id=f"scratch-{seed}", param_count=33, env_steps_total=190000,
                    score=seed, total_train_wall_time_s=20 + seed) for seed in range(5)]
    groups = {("prune", arch): pruned, ("matched", arch): scratch}
    rows = [dict(arch=arch, param_count=33, train_seed=seed, env_steps_total=190000,
                 pruned_run_id=left["run_id"], scratch_run_id=right["run_id"],
                 pruned_heldout_mean_score=left["score"], scratch_heldout_mean_score=right["score"],
                 pruned_train_wall_time_s=left["total_train_wall_time_s"],
                 scratch_train_wall_time_s=right["total_train_wall_time_s"])
            for seed, (left, right) in enumerate(zip(pruned, scratch))]
    path = tmp_path / "matched_pairs.csv"
    write_csv(path, rows[0], rows)
    row, = matched_summary(groups, tmp_path)
    assert row["pruned_minus_scratch_score_mean"] == 4
    assert row["pruned_minus_scratch_score_sd"] == pytest.approx(stdev(range(2, 7)))
    assert row["pruned_minus_scratch_train_wall_time_s_sd"] == 0

    rows[0]["scratch_run_id"] = rows[1]["scratch_run_id"]
    write_csv(path, rows[0], rows)
    with pytest.raises(ValueError, match="wrong scratch run ID"):
        matched_summary(groups, tmp_path)
    rows[0]["scratch_run_id"] = scratch[0]["run_id"]
    scratch[0]["env_steps_total"] -= 1
    write_csv(path, rows[0], rows)
    with pytest.raises(ValueError, match="scratch env_steps_total mismatch"):
        matched_summary(groups, tmp_path)
