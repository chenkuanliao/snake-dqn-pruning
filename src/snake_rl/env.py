"""Headless Snake with a per-episode random number generator."""

from operator import index
from random import Random

import numpy as np

from .features import encode_features

Position = tuple[int, int]


class SnakeEnv:
    """A 20×20 board with x increasing rightward and y downward.

    The public snake is a head-first list of (x, y) pairs. Direction is a unit
    vector. Food is an (x, y) pair or None when the board is full. These fields
    can be set directly for hand-built boards.

    A collision consumes an action and leaves the board unchanged. A legal
    move can end in timeout when the food cap is reached or the board fills.
    Distance shaping scales the decrease in Manhattan distance to the food
    present before a legal move, including the move that eats it.
    """

    width = 20
    height = 20

    def __init__(
        self,
        *,
        max_steps_without_food: int = 100,
        food_reward: float = 1.0,
        collision_reward: float = -1.0,
        distance_shaping: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.max_steps_without_food = index(max_steps_without_food)
        if self.max_steps_without_food < 1:
            raise ValueError("max_steps_without_food must be positive")
        self.food_reward = food_reward
        self.collision_reward = collision_reward
        self.distance_shaping = distance_shaping
        self._rng = Random()
        self.reset(seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Start a fresh episode and return its initial observation."""
        self._rng.seed(seed)
        self.snake: list[Position] = [(10, 10), (9, 10), (8, 10)]
        self.direction: Position = (1, 0)
        self.food = self._spawn_food()
        self.score = 0
        self.length = 0
        self.steps_without_food = 0
        self.death_cause: str | None = None
        return self.observe()

    def observe(self) -> np.ndarray:
        """Encode the current board as 11 binary float32 features."""
        return encode_features(self)

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, dict[str, int | str | None]]:
        """Advance by one relative action (0 left, 1 straight, 2 right)."""
        if self.death_cause is not None:
            raise RuntimeError("reset the environment before stepping again")

        action = index(action)
        if not 0 <= action <= 2:
            raise ValueError("action must be 0 (left), 1 (straight), or 2 (right)")

        direction = self.relative_directions()[action]
        x, y = self.snake[0]
        dx, dy = direction
        target = (x + dx, y + dy)
        food = self.food
        self.length += 1
        self.death_cause = self.collision_at(target)

        if self.death_cause is not None:
            reward = self.collision_reward
        else:
            reward = 0.0
            if self.distance_shaping and food is not None:
                fx, fy = food
                tx, ty = target
                before = abs(x - fx) + abs(y - fy)
                after = abs(tx - fx) + abs(ty - fy)
                reward = self.distance_shaping * (before - after)

            self.direction = direction
            self.snake.insert(0, target)
            if target == food:
                reward += self.food_reward
                self.score += 1
                self.steps_without_food = 0
                self.food = self._spawn_food()
                if self.food is None:
                    self.death_cause = "timeout"
            else:
                self.snake.pop()
                self.steps_without_food += 1
                if self.steps_without_food >= self.max_steps_without_food:
                    self.death_cause = "timeout"

        info = {"score": self.score, "length": self.length, "death_cause": self.death_cause}
        return self.observe(), reward, self.death_cause is not None, info

    def relative_directions(self) -> tuple[Position, Position, Position]:
        dx, dy = self.direction
        return (dy, -dx), self.direction, (-dy, dx)

    def collision_at(self, target: Position) -> str | None:
        x, y = target
        if not (0 <= x < self.width and 0 <= y < self.height):
            return "wall"
        if target == self.snake[-1] and target != self.food:
            return None
        if target in self.snake:
            return "self"
        return None

    def _spawn_food(self) -> Position | None:
        occupied = sorted(y * self.width + x for x, y in self.snake)
        free_count = self.width * self.height - len(occupied)
        if free_count == 0:
            return None

        # Sample a free square by rank in row-major order, skipping occupied cells.
        cell = self._rng.randrange(free_count)
        for blocked in occupied:
            if blocked > cell:
                break
            cell += 1
        y, x = divmod(cell, self.width)
        return x, y
