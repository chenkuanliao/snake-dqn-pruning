from random import Random

import numpy as np
import pytest

from snake_rl.env import SnakeEnv


def test_seeded_trajectory_repeats_after_reset():
    env = SnakeEnv(max_steps_without_food=6)

    def trajectory():
        obs = env.reset(seed=836)
        assert (env.width, env.height) == (20, 20)
        assert env.snake == [(10, 10), (9, 10), (8, 10)]
        assert env.direction == (1, 0)
        assert env.food == (11, 10)
        trace = [(obs.tolist(), env.food)]
        for action in (1, 0, 2, 1, 2, 1, 0):
            obs, reward, done, info = env.step(action)
            trace.append((obs.tolist(), reward, done, info, tuple(env.snake), env.food))
            if done:
                break
        return trace

    first = trajectory()
    assert first == trajectory()
    assert first[1][3] == {"score": 1, "length": 1, "death_cause": None}
    assert first[-1][2:4] == (True, {"score": 1, "length": 7, "death_cause": "timeout"})


@pytest.mark.parametrize(
    ("snake", "direction", "action", "cause"),
    [
        ([(0, 1), (1, 1), (2, 1)], (-1, 0), 1, "wall"),
        ([(1, 1), (1, 2), (0, 2), (0, 1), (0, 0)], (0, -1), 0, "self"),
    ],
)
def test_collision_ends_episode(snake, direction, action, cause):
    env = SnakeEnv(max_steps_without_food=1, collision_reward=-4.0, distance_shaping=0.5)
    env.snake = snake.copy()
    env.direction = direction
    env.food = (4, 4)

    obs, reward, done, info = env.step(action)

    assert done
    assert reward == -4.0
    assert info == {"score": 0, "length": 1, "death_cause": cause}
    assert env.snake == snake
    assert env.direction == direction
    assert obs[action] == 1
    with pytest.raises(RuntimeError):
        env.step(1)


def test_timeout_after_configured_number_of_moves_without_food():
    env = SnakeEnv(max_steps_without_food=2)
    env.food = (0, 0)

    assert env.step(1)[1:] == (0.0, False, {"score": 0, "length": 1, "death_cause": None})
    assert env.step(1)[1:] == (0.0, True, {"score": 0, "length": 2, "death_cause": "timeout"})
    assert env.snake[0] == (12, 10)


def test_move_into_vacating_tail():
    env = SnakeEnv()
    env.snake = [(1, 1), (1, 2), (0, 2), (0, 1)]
    env.direction = (0, -1)
    env.food = (3, 1)

    assert env.observe()[0] == 0
    assert env.step(0)[1:] == (0.0, False, {"score": 0, "length": 1, "death_cause": None})
    assert env.snake == [(0, 1), (1, 1), (1, 2), (0, 2)]
    assert env.direction == (-1, 0)


def test_food_grows_snake_respawns_and_resets_timeout():
    seed = 7
    env = SnakeEnv(max_steps_without_food=2, food_reward=3.0, seed=seed)
    rng = Random(seed)

    def expected_food():
        free = [
            (x, y)
            for y in range(env.height)
            for x in range(env.width)
            if (x, y) not in env.snake
        ]
        return rng.choice(free)

    assert env.food == expected_food()
    env.food = (12, 10)
    assert not env.step(1)[2]
    assert env.steps_without_food == 1

    assert env.step(1)[1:] == (3.0, False, {"score": 1, "length": 2, "death_cause": None})
    assert env.snake == [(12, 10), (11, 10), (10, 10), (9, 10)]
    assert env.food == expected_food()
    assert env.steps_without_food == 0


def test_filling_board_counts_last_food_and_ends_as_timeout():
    env = SnakeEnv(max_steps_without_food=1)
    env.snake = [
        (x, y)
        for y in range(env.height)
        for x in (range(env.width) if y % 2 == 0 else reversed(range(env.width)))
    ][1:]
    env.direction = (-1, 0)
    env.food = (0, 0)

    obs, reward, done, info = env.step(1)

    assert done
    assert reward == 1.0
    assert info == {"score": 1, "length": 1, "death_cause": "timeout"}
    assert len(set(env.snake)) == env.width * env.height
    assert env.food is None
    np.testing.assert_array_equal(obs[3:7], [0, 0, 0, 0])


@pytest.mark.parametrize(
    ("snake", "direction", "food", "expected"),
    [
        ([(0, 1), (0, 2), (0, 3)], (0, -1), (2, 0), [1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0]),
        ([(3, 0), (2, 0), (1, 0)], (1, 0), (3, 3), [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0]),
        ([(0, 1), (1, 1), (2, 1)], (-1, 0), (4, 1), [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0]),
        ([(1, 2), (1, 1), (0, 1), (0, 2), (0, 3)], (0, 1), (0, 0), [0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1]),
    ],
)
def test_feature_order_on_hand_built_boards(snake, direction, food, expected):
    env = SnakeEnv()
    env.snake = snake.copy()
    env.direction = direction
    env.food = food

    obs = env.observe()

    assert obs.shape == (11,)
    assert obs.dtype == np.float32
    np.testing.assert_array_equal(obs, expected)


def test_distance_shaping_uses_food_before_move():
    env = SnakeEnv(food_reward=3.0, distance_shaping=0.25)
    env.food = (12, 10)

    assert env.step(0)[1] == -0.25
    assert env.step(2)[1] == 0.25
    assert env.step(2)[1] == 0.25
    assert env.step(0)[1] == 3.25


@pytest.mark.parametrize("action", [-1, 3, 1.5])
def test_invalid_actions_leave_episode_unchanged(action):
    env = SnakeEnv(seed=7)
    before = env.snake.copy(), env.direction, env.food

    with pytest.raises((TypeError, ValueError)):
        env.step(action)

    assert (env.snake, env.direction, env.food) == before
    assert env.length == 0
