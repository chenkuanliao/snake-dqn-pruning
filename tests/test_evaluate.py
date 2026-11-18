import pytest
import torch
from torch import nn

from snake_rl.env import SnakeEnv
from snake_rl.evaluate import _play_batch, evaluate


def policy(bias):
    layer = nn.Linear(11, 3)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.copy_(torch.tensor(bias))
    return nn.Sequential(layer)


def test_evaluate_summarizes_terminal_games_and_uses_first_argmax():
    # Seed 34566 puts two consecutive food spawns on the left-turn path.
    seeds = [34566, 0, 34566]
    model = policy([0.0, 0.0, 0.0])
    result = evaluate(model, (seed for seed in seeds), max_steps_without_food=10)

    assert result == evaluate(model, seeds, max_steps_without_food=10)
    assert result["games"] == [
        {"game_seed": 34566, "score": 2, "length": 3, "death_cause": "self"},
        {"game_seed": 0, "score": 0, "length": 10, "death_cause": "timeout"},
        {"game_seed": 34566, "score": 2, "length": 3, "death_cause": "self"},
    ]
    assert result["mean_score"] == pytest.approx(4 / 3)
    assert result["std_score"] == pytest.approx((8 / 9) ** 0.5)
    assert result["mean_length"] == pytest.approx(16 / 3)
    assert result["frac_wall"] == 0
    assert result["frac_self"] == pytest.approx(2 / 3)
    assert result["frac_timeout"] == pytest.approx(1 / 3)


def test_evaluate_counts_the_fatal_wall_action():
    result = evaluate(policy([0.0, 1.0, 0.0]), [0], max_steps_without_food=10)

    assert result["games"] == [{"game_seed": 0, "score": 0, "length": 10, "death_cause": "wall"}]
    assert result["frac_wall"] == 1
    assert result["std_score"] == 0


def test_replay_records_features_and_q_values_before_each_action():
    seed = 34566
    model = policy([2.0, 0.0, -1.0])
    with torch.no_grad():
        model[0].weight[:, 8] = 1  # Movement right changes after the first action.
    replay, = _play_batch(model, [seed], max_steps_without_food=10, replay=("reference", "step_10"))

    env = SnakeEnv(max_steps_without_food=10)
    obs = env.reset(seed)
    assert replay["game_seed"] == seed
    assert replay["run_id"] == "reference"
    assert replay["checkpoint"] == "step_10"
    assert replay["grid"] == [env.width, env.height]
    assert replay["initial_snake"] == [list(position) for position in env.snake]

    food = [[0, *env.food]]
    trace = zip(replay["actions"], replay["features"], replay["q_values"], strict=True)
    for step, (action, features, values) in enumerate(trace, 1):
        assert features == obs.tolist()
        with torch.inference_mode():
            expected_values = model(torch.from_numpy(obs))
        assert values == expected_values.tolist()
        assert action == expected_values.argmax().item()
        old_food = env.food
        obs, _, done, info = env.step(action)
        assert done == (step == replay["length"])
        if env.food != old_food:
            food.append([step, *env.food])

    assert [step for step, *_ in replay["food"]] == [0, 1, 2]
    assert replay["food"] == food
    assert len(replay["actions"]) == replay["length"]
    assert {key: replay[key] for key in info} == dict(info)
