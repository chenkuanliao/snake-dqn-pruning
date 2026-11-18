"""Binary observations for the Snake controller."""

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .env import SnakeEnv


def encode_features(env: "SnakeEnv") -> np.ndarray:
    """Return danger (left, straight, right), then food and movement (L, R, U, D)."""
    x, y = env.snake[0]
    danger = tuple(
        env.collision_at((x + dx, y + dy)) is not None
        for dx, dy in env.relative_directions()
    )

    food = env.food
    if food is None:
        food_features = (False, False, False, False)
    else:
        fx, fy = food
        food_features = (fx < x, fx > x, fy < y, fy > y)

    dx, dy = env.direction
    movement = (dx < 0, dx > 0, dy < 0, dy > 0)
    return np.array((*danger, *food_features, *movement), dtype=np.float32)
