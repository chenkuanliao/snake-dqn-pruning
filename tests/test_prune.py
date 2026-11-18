import copy
import csv
import json
import math
import subprocess
import sys

import pytest
import torch
import yaml

from snake_rl import evaluate, prune, train
from snake_rl.logging import TABLE_FIELDS
from snake_rl.model import build_model, load_checkpoint


@torch.no_grad()
def masked_output(model, features, removed):
    for linear, relu, dropped in zip(model[:-1:2], model[1::2], removed):
        features = relu(linear(features))
        features[:, dropped] = 0
    return model[-1](features)


def test_dense_cuts_match_reference_with_removed_units_zeroed():
    reference = build_model("8-4")
    unchanged = copy.deepcopy(reference.state_dict())
    features = torch.randn((41, 11), generator=torch.Generator().manual_seed(123))
    parent = reference
    indices = [list(range(8)), list(range(4))]
    cumulative = [[], []]
    for arch, expected_shapes, params in [
        ("6-3", [(6, 11), (3, 6), (3, 3)], 105),
        ("3-2", [(3, 11), (2, 3), (3, 2)], 53),
        ("2-1", [(2, 11), (1, 2), (3, 1)], 33),
    ]:
        clipped, retained, dropped = prune.cut_model(parent, arch, indices, prune.outgoing_l1(parent))
        assert [tuple(layer.weight.shape) for layer in clipped[::2]] == expected_shapes
        assert sum(parameter.numel() for parameter in clipped.parameters()) == params
        assert torch.equal(clipped[-1].bias, reference[-1].bias)
        assert all(clipped_layer.weight.data_ptr() != source.weight.data_ptr()
                   for source, clipped_layer in zip(parent[::2], clipped[::2]))
        local = [[current.index(idx) for idx in removed] for current, removed in zip(indices, dropped)]
        torch.testing.assert_close(clipped(features), masked_output(parent, features, local))
        for layer, removed in zip(cumulative, dropped):
            assert not set(layer).intersection(removed)
            layer.extend(removed)
        torch.testing.assert_close(clipped(features), masked_output(reference, features, cumulative))
        parent, indices = clipped, retained
    for key, tensor in reference.state_dict().items():
        assert torch.equal(unchanged[key], tensor)


def test_outgoing_l1_uses_all_rows_and_stable_original_indices():
    model = build_model("4-3")
    with torch.no_grad():
        model[2].weight.copy_(torch.tensor([[0, -3, 0, 0], [0, 0, 0, 0], [-5, 0, 0, 5]]))
        model[4].weight.copy_(torch.tensor([[1, -1, 0], [2, 2, 0], [0, 0, 0]]))
    scores = prune.outgoing_l1(model)
    assert [layer.tolist() for layer in scores] == [[5, 3, 0, 5], [3, 3, 0]]
    clipped, kept, dropped = prune.cut_model(model, "3-1", [[2, 4, 7, 8], [0, 3, 5]], scores)
    assert kept == [[2, 4, 8], [0]]
    assert dropped == [[7], [3, 5]]
    assert clipped[2].weight.tolist() == [[0, -3, 0]]
    _, kept, dropped = prune.cut_model(model, "1-1", [[2, 4, 7, 8], [0, 3, 5]], scores)
    assert kept == [[2], [0]]
    assert dropped == [[4, 7, 8], [3, 5]]


def test_activation_scores_are_post_relu_and_deterministic():
    model = build_model("3-2").eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model[0].bias.copy_(torch.tensor([-1., 2., 4.]))
        model[2].weight[0, 1] = 1
        model[2].bias[1] = -10
        model[-1].bias[1] = 1
    for _ in range(2):
        scores = prune.mean_activation(model, [1001, 1002], max_steps_without_food=4)
        assert [layer.tolist() for layer in scores] == [[0, 2, 4], [2, 0]]
    assert not any(layer._forward_hooks for layer in model)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_cut(path):
    with (path / "prune_log.csv").open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        assert rows.fieldnames == list(TABLE_FIELDS["prune_log"])
        row, = rows
    return row


@pytest.fixture
def tiny_pruning(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    runs = tmp_path / "runs"
    training = {"env_steps": 4, "eval_every": 2, "max_steps_without_food": 4, "warmup_steps": 2,
                "buffer_size": 4, "batch_size": 2, "update_every": 2, "log_every_updates": 1}
    reference = train.train_run({**training, "experiment": "reference", "arch": "8-4", "train_seed": 0}, runs)
    config = {**training, "reference_arch": "8-4", "train_seeds": [0], "widths": ["5-3", "2-1"],
              "activation_pilot": True, "validation_seeds": [1000, 1001]}
    return runs, reference, config


def test_pruning_lineage_selection_and_restart(tiny_pruning, monkeypatch):
    runs, reference, config = tiny_pruning
    original_evaluate = evaluate.evaluate
    original_append = train.append_row
    selected = []

    def training_validation(model, seeds, *, max_steps_without_food):
        assert seeds == [1000, 1001]
        result = original_evaluate(model, seeds, max_steps_without_food=max_steps_without_food)
        return {**result, "mean_score": 9.0}

    def check_row_before_done(path, table, row):
        if table == "prune_log":
            assert read_json(path / "meta.json")["status"] == "running"
            assert (path / "checkpoints/final.pt").read_bytes() == (path / row["checkpoint"]).read_bytes()
            selected.append((path.name, row["checkpoint"]))
        original_append(path, table, row)

    monkeypatch.setattr(evaluate, "evaluate", training_validation)
    monkeypatch.setattr(train, "append_row", check_row_before_done)
    first, second = (runs / f"prune_ref-s0_cut{cut:02d}" for cut in [1, 2])
    original_train = prune.train_run

    def interrupt_second(training, runs, **kwargs):
        if training["run_id"] == second.name:
            second.mkdir()
            (second / "partial").touch()
            raise InterruptedError("simulated interruption")
        return original_train(training, runs, **kwargs)

    monkeypatch.setattr(prune, "train_run", interrupt_second)
    with pytest.raises(InterruptedError):
        prune.run_chain(config, runs, 0)
    first_record = read_cut(first)
    first_meta = (first / "meta.json").read_bytes()
    reference_model = load_checkpoint(reference / "checkpoints/final.pt")
    first_model = load_checkpoint(first / "checkpoints/final.pt")
    first_indices = [list(range(8)), list(range(4))]
    clipped, retained, first_dropped = prune.cut_model(reference_model, "5-3", first_indices,
                                                     prune.outgoing_l1(reference_model))
    assert first_dropped == json.loads(first_record["removed_neurons"])
    assert float(first_record["val_score_before_ft"]) == original_evaluate(
        clipped, config["validation_seeds"], max_steps_without_food=4,
    )["mean_score"]
    _, _, expected_second_dropped = prune.cut_model(first_model, "2-1", retained, prune.outgoing_l1(first_model))

    monkeypatch.setattr(prune, "train_run", original_train)
    prune.run_chain(config, runs, 0)
    assert (first / "meta.json").read_bytes() == first_meta
    assert (runs / ".attempts" / second.name / "attempt-1" / "partial").is_file()
    assert json.loads(read_cut(second)["removed_neurons"]) == expected_second_dropped
    assert selected == [(path.name, "checkpoints/step_2.pt") for path in (first, second)]
    for cut, path, parent, widths, params, total in [
        (1, first, reference, ("8-4", "5-3"), (147, 90), 8),
        (2, second, first, ("5-3", "2-1"), (90, 33), 12),
    ]:
        meta = read_json(path / "meta.json")
        row = read_cut(path)
        resolved = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
        assert (meta["parent_run_id"], meta["env_steps_own"], meta["env_steps_total"]) == (parent.name, 4, total)
        assert (meta["status"], meta["experiment"], meta["param_count"]) == ("done", "prune", params[1])
        assert (row["widths_before"], row["widths_after"]) == widths
        assert (int(row["params_before"]), int(row["params_after"])) == params
        assert (row["cut"], row["ranking_method"], row["val_score_after_ft"]) == (str(cut), "l1_outgoing", "9.0")
        assert (int(row["ft_env_steps"]), int(row["cumulative_env_steps"])) == (4, total)
        assert resolved["parent_checkpoint"] == "checkpoints/final.pt"
        assert resolved["rng_substream"] == f"0:prune:{cut}"
        assert not (path / "heldout.json").exists()


def test_cli_launches_parallel_branches_and_skips_done(tiny_pruning, tmp_path):
    runs, reference, config = tiny_pruning
    config_path = tmp_path / "prune.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    command = [sys.executable, "-m", "snake_rl.prune", "--config", str(config_path),
               "--runs", str(runs), "--workers", "14"]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    run_ids = ["prune_ref-s0_cut01", "prune_ref-s0_cut02", "prune_activation_ref-s0_cut01"]
    assert set(completed.stdout.splitlines()) == {f"{run_id} complete" for run_id in run_ids}
    primary, _, pilot = [runs / run_id for run_id in run_ids]
    pilot_meta = read_json(pilot / "meta.json")
    assert pilot_meta["experiment"] == "prune_activation"
    assert pilot_meta["parent_run_id"] == reference.name
    row = read_cut(pilot)
    assert row["ranking_method"] == "mean_activation"
    assert [len(layer) for layer in json.loads(row["removed_neurons"])] == [3, 1]
    assert math.isfinite(float(row["val_score_before_ft"]))
    assert not (pilot / "heldout.json").exists()
    configs = [yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8")) for path in (pilot, primary)]
    for config in configs:
        del config["experiment"], config["run_id"]
    assert configs[0] == configs[1]
    retried = subprocess.run(command, check=True, capture_output=True, text=True)
    assert set(retried.stdout.splitlines()) == {f"{run_id} already complete" for run_id in run_ids}
