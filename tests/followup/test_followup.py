import json
from random import Random

import numpy as np
import pytest
import torch

from followup import envs, nets, trainer
from snake_rl.features import encode_features


def test_grid_view_is_heading_up_and_agrees_with_danger_features():
    env = envs.SnakeGrid()
    rng = Random(0)
    checked = 0
    for seed in range(40):
        obs = env.reset(seed)
        for _ in range(200):
            head = np.argwhere(obs[2] == 1)
            assert len(head) == 1
            r, c = head[0]
            blocked = obs[0] + obs[1]
            features = encode_features(env.env)
            tail = env.env.snake[-1]
            # departing tail is legal, so only compare cells that are not the tail
            for cell, flag in zip(((r, c - 1), (r - 1, c), (r, c + 1)), features[:3]):
                if not (obs[1][cell] and len(env.env.snake) > 1 and _is_tail(env, obs, cell, tail)):
                    assert bool(blocked[cell]) == bool(flag)
                    checked += 1
            obs, _, done, _, _ = env.step(rng.randrange(3))
            if done:
                break
    assert checked > 500


def _is_tail(env, obs, cell, tail):
    # Recover the tail position in the rotated frame by rendering a marker.
    probe = envs.SnakeGrid.__new__(envs.SnakeGrid)
    probe.env = env.env
    saved = env.env.snake
    env.env.snake = [saved[0], tail]
    marked = probe.observe()
    env.env.snake = saved
    return bool(marked[1][cell])


def test_grid_food_channel_rotates_with_heading():
    env = envs.SnakeGrid()
    env.reset(0)
    env.env.snake = [(5, 5), (5, 6), (5, 7)]
    env.env.food = (5, 2)  # three cells ahead of an upward snake
    for direction, expect in [((0, -1), (3, 6)), ((1, 0), (6 + 0, 3)), ((-1, 0), (6, 9))]:
        env.env.direction = direction
        obs = env.observe()
        head = tuple(np.argwhere(obs[2] == 1)[0])
        food = tuple(np.argwhere(obs[3] == 1)[0])
        world = np.array([0, -3])  # food minus head in world coordinates (x, y)
        if direction == (0, -1):
            assert (food[0] - head[0], food[1] - head[1]) == (-3, 0)
        elif direction == (1, 0):  # food is to the snake's left
            assert (food[0] - head[0], food[1] - head[1]) == (0, -3)
        else:  # heading left: food is to the snake's right
            assert (food[0] - head[0], food[1] - head[1]) == (0, 3)


@pytest.mark.parametrize("net,arch,keep,shape", [
    ({"kind": "mlp", "in_shape": [11], "n_actions": 3}, "8-4", [[0, 3, 5], [1, 2]], (11,)),
    ({"kind": "cnn", "in_shape": [4, 12, 12], "n_actions": 3}, "6-10", [[1, 4], [0, 2, 9]], (4, 12, 12)),
])
def test_cut_equals_masked_parent(net, arch, keep, shape):
    torch.manual_seed(0)
    model = nets.build(net, arch)
    x = torch.rand(17, *shape)
    small = nets.cut(model, net, keep)
    mask = nets.UnitMask(model)
    for alive, k in zip(mask.alive, keep):
        alive[:] = False
        alive[k] = True
    mask.apply()
    assert torch.allclose(small(x), model(x), atol=1e-6)
    assert nets.model_arch(small) == nets.arch_of(len(k) for k in keep)


def test_bias_compensation_preserves_mean_preactivation_of_next_layer():
    net = {"kind": "mlp", "in_shape": [11], "n_actions": 3}
    torch.manual_seed(1)
    model = nets.build(net, "16")
    x = (torch.rand(256, 11) > 0.5).float()
    keep = [[0, 1, 2, 3]]
    plain = nets.cut(model, net, keep)
    comp = nets.cut(model, net, keep, bias_states=x)
    target = model(x).mean(0)
    assert torch.allclose(comp(x).mean(0), target, atol=1e-5)
    assert (plain(x).mean(0) - target).abs().max() > 1e-3


def test_cnn_bias_compensation_uses_spatial_means():
    net = {"kind": "cnn", "in_shape": [4, 12, 12], "n_actions": 3}
    torch.manual_seed(2)
    model = nets.build(net, "6-8")
    x = (torch.rand(64, 4, 12, 12) > 0.7).float()
    keep = [[0, 2, 4], list(range(8))]
    comp = nets.cut(model, net, keep, bias_states=x)
    pre_parent = model[:4](x).mean(0)
    pre_small = comp[:4](x).mean(0)
    assert torch.allclose(pre_parent, pre_small, atol=1e-4)


def test_gradual_mask_reaches_target_and_zeroes_units():
    net = {"kind": "mlp", "in_shape": [11], "n_actions": 3}
    model = nets.build(net, "64-32")
    mask = nets.UnitMask(model)
    mask.prune_to([16, 8])
    assert [int(a.sum()) for a in mask.alive] == [16, 8]
    small = nets.cut(model, net, mask.keep_lists())
    x = torch.rand(9, 11)
    assert torch.allclose(small(x), model(x), atol=1e-6)
    widths = [trainer._gradual_widths([64, 32], [16, 8], f, {"start": 10, "end": 110}) for f in (0, 60, 110, 500)]
    assert widths[0] == [64, 32] and widths[2] == widths[3] == [16, 8]
    assert 16 < widths[1][0] < 64


def test_group_lasso_matches_hand_computation():
    net = {"kind": "mlp", "in_shape": [3], "n_actions": 2}
    model = nets.build(net, "2")
    w1, b1, w2 = model[0].weight, model[0].bias, model[2].weight
    expected = sum(torch.sqrt(w1[u].square().sum() + b1[u] ** 2 + w2[:, u].square().sum()) for u in range(2))
    assert torch.allclose(nets.group_lasso(model), expected, atol=1e-5)


def _tiny(kind, tmp_path, **extra):
    env = {"kind": kind} if kind != "minatar" else {"kind": "minatar", "game": "breakout"}
    cfg = {"env": env, "arch": "8-4" if kind == "snake_features" else "4-8", "seed": 3, "steps": 800,
           "warmup": 100, "eval_every": 400, "eps_decay": 600, "buffer_size": 1000, "batch_size": 32,
           "val_seeds": [1000, 1001], "heldout_seeds": [10000, 10001], "select_budgets": [400, 800], **extra}
    return trainer.train(cfg, tmp_path / kind)


@pytest.mark.parametrize("kind", ["snake_features", "snake_grid", "minatar"])
def test_trainer_smoke(kind, tmp_path):
    summary = _tiny(kind, tmp_path)
    assert summary["frames"] == 800
    assert set(summary["selected"]) == {"400", "800"}
    assert summary["selected"]["400"]["frame"] <= 400
    assert json.loads((tmp_path / kind / "summary.json").read_text())["frames"] == 800


def test_trainer_gradual_and_group_lasso(tmp_path):
    summary = _tiny("snake_features", tmp_path, arch="16-8", gl_lambda=1e-3,
                    gradual={"target": "4-2", "start": 100, "end": 300, "every": 50})
    assert summary["selected"]["800"]["arch"] == "4-2"
    assert summary["selected"]["800"]["frame"] >= 300


def test_trainer_is_deterministic(tmp_path):
    a = _tiny("snake_features", tmp_path / "a")
    b = _tiny("snake_features", tmp_path / "b")
    assert a["selected"] == b["selected"]
