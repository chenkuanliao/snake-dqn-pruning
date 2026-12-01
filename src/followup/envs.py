"""Environments for the follow-up study behind one small interface.

Every environment exposes ``reset(seed) -> obs`` and
``step(action) -> (obs, reward, terminal, truncated, info)``. ``info`` carries
the game metric ``score`` and the episode ``length`` once an episode ends.
"""

from __future__ import annotations

import numpy as np

from snake_rl.env import SnakeEnv


class SnakeFeatures:
    """The original 20x20 Snake with the 11 hand-built binary features."""

    num_actions = 3
    obs_shape = (11,)

    def __init__(self, *, max_steps_without_food=100, distance_shaping=0.05, **_):
        self.env = SnakeEnv(max_steps_without_food=max_steps_without_food,
                            distance_shaping=distance_shaping)

    def reset(self, seed):
        return self.env.reset(seed)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        # The original study bootstraps through no terminal, timeouts included.
        return obs, reward, done, False, {**info, "cause": info["death_cause"]}


class _SmallSnake(SnakeEnv):
    width = 10
    height = 10

    def reset(self, seed=None):
        self._rng.seed(seed)
        self.snake = [(5, 5), (4, 5), (3, 5)]
        self.direction = (1, 0)
        self.food = self._spawn_food()
        self.score = 0
        self.length = 0
        self.steps_without_food = 0
        self.death_cause = None
        return self.observe()

    def observe(self):  # the grid wrapper builds observations itself
        return None


# np.rot90 turns counterclockwise; pick k so the heading points up (row - 1).
_ROTATIONS = {(0, -1): 0, (1, 0): 1, (0, 1): 2, (-1, 0): 3}


class SnakeGrid:
    """10x10 Snake seen as a heading-up 12x12 image with a wall border.

    Channels: wall, body (every segment but the head), head, food. Actions are
    the same relative left/straight/right as the feature version.
    """

    num_actions = 3
    obs_shape = (4, 12, 12)

    def __init__(self, *, max_steps_without_food=100, distance_shaping=0.05, **_):
        self.env = _SmallSnake(max_steps_without_food=max_steps_without_food,
                               distance_shaping=distance_shaping)

    def observe(self):
        env = self.env
        grid = np.zeros((4, 12, 12), dtype=np.float32)
        grid[0, 0, :] = grid[0, -1, :] = grid[0, :, 0] = grid[0, :, -1] = 1
        for x, y in env.snake[1:]:
            grid[1, y + 1, x + 1] = 1
        hx, hy = env.snake[0]
        grid[2, hy + 1, hx + 1] = 1
        if env.food is not None:
            fx, fy = env.food
            grid[3, fy + 1, fx + 1] = 1
        return np.ascontiguousarray(np.rot90(grid, _ROTATIONS[env.direction], axes=(1, 2)))

    def reset(self, seed):
        self.env.reset(seed)
        return self.observe()

    def step(self, action):
        _, reward, done, info = self.env.step(action)
        return self.observe(), reward, done, False, {**info, "cause": info["death_cause"]}


class MinAtarGame:
    """A MinAtar game with sticky actions, channels first, and a length cap."""

    num_actions = 6

    def __init__(self, *, game, max_episode_frames=10_000, sticky_action_prob=0.1, **_):
        from minatar import Environment

        self.env = Environment(game, sticky_action_prob=sticky_action_prob)
        h, w, c = self.env.state_shape()
        self.obs_shape = (c, h, w)
        self.max_episode_frames = max_episode_frames

    def _obs(self):
        return np.ascontiguousarray(self.env.state().transpose(2, 0, 1), dtype=np.float32)

    def reset(self, seed):
        self.env.seed(int(seed) % 2**32)
        self.env.last_action = 0
        self.env.reset()
        self.score, self.length = 0.0, 0
        return self._obs()

    def step(self, action):
        reward, terminal = self.env.act(int(action))
        self.score += reward
        self.length += 1
        truncated = not terminal and self.length >= self.max_episode_frames
        cause = "terminal" if terminal else ("truncated" if truncated else None)
        return self._obs(), float(reward), bool(terminal), truncated, {
            "score": self.score, "length": self.length, "cause": cause,
        }


def make_env(spec: dict):
    kind = spec["kind"]
    if kind == "snake_features":
        return SnakeFeatures(**spec)
    if kind == "snake_grid":
        return SnakeGrid(**spec)
    if kind == "minatar":
        return MinAtarGame(**spec)
    raise ValueError(f"unknown environment kind: {kind}")
