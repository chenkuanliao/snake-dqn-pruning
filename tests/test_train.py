import csv
import json
import subprocess
import sys

import pytest
import torch
import yaml

from snake_rl import evaluate
from snake_rl.logging import TABLE_FIELDS
from snake_rl.model import build_model, load_checkpoint
from snake_rl.train import train_run


@pytest.fixture
def tiny_config():
    return {
        "experiment": "test",
        "arch": "8-4",
        "train_seed": 2,
        "env_steps": 19,
        "validation_seeds": [1000, 1001],
        "max_steps_without_food": 5,
        "eval_every": 7,
        "buffer_size": 8,
        "warmup_steps": 3,
        "update_every": 2,
        "batch_size": 3,
        "target_sync_every": 4,
        "epsilon_decay_steps": 5,
        "log_every_updates": 1,
    }


def _read_table(path, table):
    with (path / f"{table}.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == list(TABLE_FIELDS[table])
        return list(reader)


def _read_meta(path):
    return json.loads((path / "meta.json").read_text(encoding="utf-8"))


def _checkpoints(path):
    return {
        checkpoint.stem: torch.load(checkpoint, map_location="cpu", weights_only=True)
        for checkpoint in (path / "checkpoints").glob("*.pt")
    }


def test_training_is_deterministic(tmp_path, tiny_config):
    first = train_run(tiny_config, tmp_path / "first")
    torch.rand(11)
    second = train_run(tiny_config, tmp_path / "second")

    first_saved, second_saved = _checkpoints(first), _checkpoints(second)
    assert set(first_saved) == set(second_saved) == {"step_7", "step_14", "step_19", "final"}
    for name, checkpoint in first_saved.items():
        assert set(checkpoint) == {"arch", "env_step", "state_dict"}
        assert checkpoint["arch"] == "8-4"
        for key, tensor in checkpoint["state_dict"].items():
            torch.testing.assert_close(tensor, second_saved[name]["state_dict"][key], rtol=0, atol=0)
    assert any(
        not torch.equal(tensor, first_saved["step_19"]["state_dict"][key])
        for key, tensor in first_saved["step_7"]["state_dict"].items()
    )
    for table in ("updates", "evals", "episodes"):
        rows = [_read_table(path, table) for path in (first, second)]
        for row in rows[0] + rows[1]:
            row.pop("wall_time_s", None)
        assert rows[0] == rows[1]
    assert [int(row["env_step"]) for row in _read_table(first, "updates")] == list(range(4, 20, 2))
    assert all(
        (first / row["checkpoint"]).is_file()
        for row in _read_table(first, "evals")
    )
    assert not (first / "heldout.json").exists()


def test_budget_lineage_and_best_checkpoint(tmp_path, tiny_config, monkeypatch):
    calls = []

    def tied_evaluation(model, seeds, *, max_steps_without_food):
        score = int(bool(calls))
        calls.append((seeds.copy(), max_steps_without_food))
        assert not model.training
        return dict(mean_score=score, std_score=0, mean_length=10, frac_wall=1,
                    frac_self=0, frac_timeout=0, games=[])

    monkeypatch.setattr(evaluate, "evaluate", tied_evaluation)
    config = {
        **tiny_config, "env_steps": 12, "eval_every": 5, "warmup_steps": 100,
        "epsilon_start": 0, "epsilon_end": 0, "max_steps_without_food": 100,
        "validation_seeds": {"start": 1002, "end": 1004},
    }
    straight = build_model(config["arch"])
    with torch.no_grad():
        for parameter in straight.parameters():
            parameter.zero_()
        straight[-1].bias[1] = 1
    root = train_run(config, tmp_path, initial_model=straight)
    assert root.name == "test_8-4_s2"
    assert calls == [([1002, 1003, 1004], 100)] * 3
    saved = _checkpoints(root)
    assert {name: saved[name]["env_step"] for name in saved} == {
        "step_5": 5, "step_10": 10, "step_12": 12, "final": 10,
    }
    loaded = load_checkpoint(root / "checkpoints" / "final.pt")
    assert isinstance(loaded, torch.nn.Sequential)
    for key, tensor in loaded.state_dict().items():
        assert tensor.device.type == "cpu"
        torch.testing.assert_close(tensor, straight.state_dict()[key], rtol=0, atol=0)
    episodes = _read_table(root, "episodes")
    assert [(row["env_step"], row["length"], row["death_cause"]) for row in episodes] == [
        ("10", "10", "wall"),
    ]
    resolved = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    assert resolved["validation_seeds"] == [1002, 1003, 1004]

    smaller = build_model("3")
    child = train_run({**config, "arch": "3", "env_steps": 7, "run_id": "prune_1"}, tmp_path,
                      initial_model=smaller, parent_run_id=root.name)
    grandchild = train_run({**config, "arch": "2", "env_steps": 3, "run_id": "prune_2"}, tmp_path,
                           initial_model=build_model("2"), parent_run_id=child.name)
    for path, own, total, parent, size in [
        (root, 12, 12, None, 147),
        (child, 7, 19, root.name, 48),
        (grandchild, 3, 22, child.name, 33),
    ]:
        meta = _read_meta(path)
        assert set(meta) == {
            "run_id", "experiment", "arch", "param_count", "train_seed", "parent_run_id",
            "env_steps_own", "env_steps_total", "git_commit", "python", "torch",
            "threads_used", "started_at", "finished_at", "wall_time_s", "status",
        }
        assert (meta["env_steps_own"], meta["env_steps_total"], meta["parent_run_id"]) == (own, total, parent)
        assert meta["status"] == "done"
        assert meta["param_count"] == size
        assert meta["threads_used"] == 1
        assert meta["git_commit"] and meta["started_at"] and meta["finished_at"]


@pytest.mark.parametrize("override", [{"train_seed": 10000}, {"validation_seeds": [1000, 10099]}])
def test_heldout_seeds_are_rejected(tmp_path, tiny_config, override):
    with pytest.raises(ValueError, match="held-out"):
        train_run({**tiny_config, **override}, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_validation_failure_records_actions_taken(tmp_path, tiny_config, monkeypatch):
    def fail_evaluation(*args, **kwargs):
        raise RuntimeError("validation stopped")

    monkeypatch.setattr(evaluate, "evaluate", fail_evaluation)
    with pytest.raises(RuntimeError, match="validation stopped"):
        train_run(tiny_config, tmp_path)
    path = tmp_path / "test_8-4_s2"
    meta = _read_meta(path)
    assert meta["status"] == "failed"
    assert meta["env_steps_own"] == meta["env_steps_total"] == tiny_config["eval_every"]
    assert meta["finished_at"]
    assert set(_checkpoints(path)) == {"step_7"}


def test_reference_requires_fixed_validation_and_lineage_requires_weights(tmp_path, tiny_config):
    with pytest.raises(ValueError, match="fixed validation"):
        train_run({**tiny_config, "experiment": "reference"}, tmp_path)

    with pytest.raises(ValueError, match="unique"):
        train_run({**tiny_config, "validation_seeds": [1000, 1000]}, tmp_path)

    with pytest.raises(ValueError, match="inherited weights"):
        train_run(tiny_config, tmp_path, parent_run_id="reference_8-4_s2")
    assert list(tmp_path.iterdir()) == []


def test_launcher_retries_and_skips(tmp_path, tiny_config):
    runs = tmp_path / "runs"
    interrupted = runs / "test_3_s2"
    interrupted.mkdir(parents=True)
    (interrupted / "meta.json").write_text('{"status":"running"}', encoding="utf-8")
    (interrupted / "partial.txt").write_text("original", encoding="utf-8")
    config = {
        **tiny_config, "architectures": ["3", "4"], "train_seeds": [2, 10000],
        "env_steps": 3, "eval_every": 2,
    }
    yaml_path = tmp_path / "launch.yaml"
    yaml_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    command = [sys.executable, "-m", "snake_rl.launch", "--config", str(yaml_path),
               "--runs", str(runs), "--workers", "2"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    assert "held-out" in result.stderr
    assert _read_meta(interrupted)["status"] == "done"
    assert _read_meta(runs / "test_4_s2")["status"] == "done"
    archived = runs / ".attempts" / interrupted.name / "attempt-1" / "partial.txt"
    assert archived.read_text(encoding="utf-8") == "original"

    yaml_path.write_text(yaml.safe_dump({**config, "train_seeds": [2]}), encoding="utf-8")
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("already complete") == 2
    assert sorted(path.name for path in archived.parent.parent.iterdir()) == ["attempt-1"]
