const UINT32_RANGE = 2 ** 32;

function seededRandomRank(seed) {
  let state = seed >>> 0;
  return (count) => {
    // A full-period counter mixed by the MurmurHash3 32-bit finalizer.
    const limit = UINT32_RANGE - (UINT32_RANGE % count);
    let sample;
    do {
      state = (state + 0x9e3779b9) >>> 0;
      sample = Math.imul(state ^ (state >>> 16), 0x85ebca6b);
      sample = Math.imul(sample ^ (sample >>> 13), 0xc2b2ae35);
      sample = (sample ^ (sample >>> 16)) >>> 0;
    } while (sample >= limit);
    return sample % count;
  };
}

function sameCell(left, right) {
  return right !== null && left[0] === right[0] && left[1] === right[1];
}

function startingSnake(width, height) {
  const size = Math.min(3, width);
  const x = Math.max(size - 1, Math.floor(width / 2));
  const y = Math.floor(height / 2);
  return Array.from({ length: size }, (_, i) => [x - i, y]);
}

export class SnakeGame {
  #randomRank;
  #foodEvents;
  #foodEventIndex = 0;
  #stepsWithoutFood = 0;

  constructor({
    seed = 0,
    width = 20,
    height = 20,
    maxStepsWithoutFood = 100,
    initialSnake = startingSnake(width, height),
    foodEvents,
  } = {}) {
    if (!Number.isInteger(width) || !Number.isInteger(height) ||
        width < 1 || height < 1 || width * height > UINT32_RANGE) {
      throw new RangeError("Expected positive integer board dimensions with at most 2^32 cells");
    }
    if (!Number.isSafeInteger(maxStepsWithoutFood) || maxStepsWithoutFood < 1) {
      throw new RangeError("maxStepsWithoutFood must be a positive integer");
    }
    if (initialSnake.length === 0 || initialSnake.length > width * height) {
      throw new RangeError("initialSnake must be nonempty and fit on the board");
    }

    this.width = width;
    this.height = height;
    this.maxStepsWithoutFood = maxStepsWithoutFood;
    this.snake = initialSnake.map((cell) => cell.slice());
    const [head, neck] = this.snake;
    this.direction = neck ? [head[0] - neck[0], head[1] - neck[1]] : [1, 0];
    this.score = 0;
    this.length = 0;
    this.#randomRank = seededRandomRank(seed);
    this.#foodEvents = foodEvents;
    this.food = this.#spawnFood(this.snake, 0);
    this.deathCause = this.food === null ? "timeout" : null;
  }

  get done() {
    return this.deathCause !== null;
  }

  observe() {
    const danger = this.#targetCells().map((target) => Number(this.#collisionAt(target) !== null));
    const [x, y] = this.snake[0];
    const [fx, fy] = this.food ?? [x, y];
    const [dx, dy] = this.direction;
    return [...danger, ...[fx < x, fx > x, fy < y, fy > y, dx < 0, dx > 0, dy < 0, dy > 0].map(Number)];
  }

  // Length counts actions, including the one that collides.
  step(action) {
    if (this.done) {
      throw new Error("Cannot step a finished game");
    }
    if (!Number.isInteger(action) || action < 0 || action > 2) {
      throw new RangeError("action must be 0 (left), 1 (straight), or 2 (right)");
    }

    const target = this.#targetCells()[action];
    const collision = this.#collisionAt(target);
    const eats = collision === null && sameCell(target, this.food);
    const nextLength = this.length + 1;
    const nextFoodEvent = this.#foodEvents?.[this.#foodEventIndex];
    if (nextFoodEvent?.[0] === nextLength && !eats) {
      throw new Error(`Unexpected food event at action count ${nextLength}`);
    }

    // Validate any recorded respawn before committing the move.
    const nextFood = eats ? this.#spawnFood([target, ...this.snake], nextLength) : this.food;
    this.length = nextLength;
    this.deathCause = collision;
    if (!collision) {
      const [x, y] = this.snake[0];
      this.direction = [target[0] - x, target[1] - y];
      this.snake.unshift(target);
      if (eats) {
        this.score += 1;
        this.#stepsWithoutFood = 0;
        this.food = nextFood;
        if (this.food === null) this.deathCause = "timeout";
      } else {
        this.snake.pop();
        this.#stepsWithoutFood += 1;
        if (this.#stepsWithoutFood >= this.maxStepsWithoutFood) this.deathCause = "timeout";
      }
    }

    return { done: this.done, score: this.score, length: this.length, deathCause: this.deathCause };
  }

  #targetCells() {
    const [x, y] = this.snake[0];
    const [dx, dy] = this.direction;
    return [[x + dy, y - dx], [x + dx, y + dy], [x - dy, y + dx]];
  }

  #onBoard([x, y]) {
    return x >= 0 && x < this.width && y >= 0 && y < this.height;
  }

  #collisionAt(target) {
    if (!this.#onBoard(target)) return "wall";
    if (sameCell(target, this.snake.at(-1)) && !sameCell(target, this.food)) return null;
    return this.snake.some((cell) => sameCell(target, cell)) ? "self" : null;
  }

  #spawnFood(snake, length) {
    const freeCount = this.width * this.height - snake.length;
    if (this.#foodEvents !== undefined) {
      const event = this.#foodEvents[this.#foodEventIndex];
      if (freeCount === 0 && event === undefined) return null;
      if (event?.[0] !== length) {
        throw new Error(`Missing food event at action count ${length}`);
      }
      const [, x, y] = event;
      const cell = [x, y];
      if (!Number.isInteger(x) || !Number.isInteger(y) || !this.#onBoard(cell) ||
          snake.some((segment) => sameCell(cell, segment))) {
        throw new Error(`Invalid food position at action count ${length}`);
      }
      this.#foodEventIndex += 1;
      return cell;
    }

    if (freeCount === 0) return null;
    const occupied = snake.map(([x, y]) => y * this.width + x).sort((a, b) => a - b);
    let cell = this.#randomRank(freeCount);
    for (const blocked of occupied) {
      if (blocked > cell) break;
      cell += 1;
    }
    return [cell % this.width, Math.floor(cell / this.width)];
  }
}

/** Reconstruct the board before each action, plus the board after the last action. */
export function replayFrames(replay, { maxStepsWithoutFood = 100 } = {}) {
  const {
    grid: [width, height], initial_snake: initialSnake, actions,
    food: foodEvents = [], q_values: qValues,
  } = replay;
  const game = new SnakeGame({ width, height, initialSnake, foodEvents, maxStepsWithoutFood });
  const frames = [];

  for (let index = 0; index <= actions.length; index += 1) {
    const final = index === actions.length;
    frames.push({
      snake: game.snake.map((cell) => cell.slice()),
      food: game.food?.slice() ?? null,
      score: game.score,
      length: game.length,
      deathCause: game.deathCause,
      features: game.observe(),
      qValues: final ? null : qValues?.[index]?.slice() ?? null,
      action: final ? null : actions[index],
    });
    if (!final) game.step(actions[index]);
  }
  return frames;
}
