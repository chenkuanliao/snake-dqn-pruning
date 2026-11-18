import assert from "node:assert/strict";
import { globSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { argmax, forward } from "../src/mlp.js";
import { SnakeGame, replayFrames } from "../src/snake.js";

const readJson = (path) => JSON.parse(readFileSync(path, "utf8"));
const runsDir = fileURLToPath(new URL("../../runs/", import.meta.url));
const dataDir = fileURLToPath(new URL("../public/data/", import.meta.url));
const requireExport = process.env.REQUIRE_EXPORTED_DATA === "1";

test("live games start on the Python board and repeat the same JS trajectory by seed", () => {
  const play = () => {
    const game = new SnakeGame({ seed: 7 });
    assert.deepEqual(game.snake, [[10, 10], [9, 10], [8, 10]]);
    assert.deepEqual(game.direction, [1, 0]);
    const trace = [game.food];
    game.food = [11, 10];
    for (const action of [1, 0, 2, 1, 2, 1, 0]) {
      trace.push(game.step(action), game.observe(), game.food, game.snake.slice());
      assert.ok(!game.snake.some((cell) => String(cell) === String(game.food)));
    }
    return trace;
  };
  assert.deepEqual(play(), play());

  const positions = new Set();
  for (let seed = 0; seed < 100; seed += 1) {
    const game = new SnakeGame({ seed, width: 4, height: 2 });
    assert.ok(game.food.every((coord, axis) => coord >= 0 && coord < [4, 2][axis]));
    assert.ok(!game.snake.some((cell) => String(cell) === String(game.food)));
    positions.add(String(game.food));
  }
  assert.equal(positions.size, 5);
});

test("relative turns and all 11 feature positions match hand-built boards", () => {
  for (const [initialSnake, food, expected] of [
    [[[0, 1], [0, 2], [0, 3]], [2, 0], [1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0]],
    [[[3, 0], [2, 0], [1, 0]], [3, 3], [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0]],
    [[[0, 1], [1, 1], [2, 1]], [4, 1], [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0]],
    [[[1, 2], [1, 1], [0, 1], [0, 2], [0, 3]], [0, 0], [0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1]],
  ]) {
    const game = new SnakeGame({ initialSnake, foodEvents: [[0, ...food]] });
    assert.deepEqual(game.observe(), expected);
  }
});

test("wall and body collisions count the attempted action and preserve the board and heading", () => {
  for (const [initialSnake, action, deathCause] of [
    [[[0, 1], [0, 2], [0, 3]], 0, "wall"],
    [[[1, 1], [1, 2], [0, 2], [0, 1], [0, 0]], 0, "self"],
  ]) {
    const game = new SnakeGame({ initialSnake, foodEvents: [[0, 3, 1]], maxStepsWithoutFood: 1 });
    assert.equal(game.observe()[action], 1);
    const before = game.observe();
    assert.deepEqual(game.step(action), { done: true, score: 0, length: 1, deathCause });
    assert.deepEqual(game.snake, initialSnake);
    assert.deepEqual(game.food, [3, 1]);
    assert.deepEqual(game.direction, [0, -1]);
    assert.deepEqual(game.observe(), before);
    assert.throws(() => game.step(1), /finished game/);
  }
});

test("a vacating tail is safe and an occupied tail that would grow is dangerous", () => {
  const initialSnake = [[1, 1], [1, 2], [0, 2], [0, 1]];
  const game = new SnakeGame({ initialSnake, foodEvents: [[0, 3, 1]] });
  assert.equal(game.observe()[0], 0);
  assert.equal(game.step(0).done, false);
  assert.deepEqual(game.snake, [[0, 1], [1, 1], [1, 2], [0, 2]]);
  assert.deepEqual(game.direction, [-1, 0]);

  const growing = new SnakeGame({ initialSnake, foodEvents: [[0, 3, 1]] });
  growing.food = [0, 1];
  assert.equal(growing.observe()[0], 1);
  assert.equal(growing.step(0).deathCause, "self");
});

test("food grows the snake and resets the cap at the applied action count", () => {
  const game = new SnakeGame({
    maxStepsWithoutFood: 2,
    foodEvents: [[0, 12, 10], [2, 0, 0]],
  });
  assert.equal(game.step(1).done, false);
  assert.deepEqual(game.step(1), { done: false, score: 1, length: 2, deathCause: null });
  assert.deepEqual(game.food, [0, 0]);
  assert.deepEqual(game.snake, [[12, 10], [11, 10], [10, 10], [9, 10]]);
  assert.equal(game.step(1).done, false);
  assert.deepEqual(game.step(1), { done: true, score: 1, length: 4, deathCause: "timeout" });
  assert.deepEqual(game.snake[0], [14, 10]);
  assert.deepEqual(game.food, [0, 0]);
});

test("the final food fills the board and ends the game with no food features", () => {
  const initialSnake = [[1, 0], [1, 1], [0, 1]];
  for (const foodEvents of [undefined, [[0, 0, 0]]]) {
    const game = new SnakeGame({ width: 2, height: 2, initialSnake, foodEvents, maxStepsWithoutFood: 1 });
    assert.deepEqual(game.food, [0, 0]);
    assert.deepEqual(game.step(0), { done: true, score: 1, length: 1, deathCause: "timeout" });
    assert.equal(game.food, null);
    assert.deepEqual(game.observe().slice(3, 7), [0, 0, 0, 0]);
    assert.deepEqual(game.snake, [[0, 0], ...initialSnake]);
  }

  const frames = replayFrames({
    grid: [2, 2], initial_snake: initialSnake, food: [[0, 0, 0]], actions: [0],
    q_values: [[0.5, 0, -0.5]],
  }, { maxStepsWithoutFood: 1 });
  assert.deepEqual(frames.map(({ food, score, length, deathCause, action, qValues }) =>
    ({ food, score, length, deathCause, action, qValues })), [
    { food: [0, 0], score: 0, length: 0, deathCause: null, action: 0, qValues: [0.5, 0, -0.5] },
    { food: null, score: 1, length: 1, deathCause: "timeout", action: null, qValues: null },
  ]);
  assert.deepEqual(frames[1].features.slice(3, 7), [0, 0, 0, 0]);
  frames[1].snake[1][0] = -1;
  assert.deepEqual(frames[0].snake[0], [1, 0]);
  frames[0].snake[0][0] = -1;
  assert.deepEqual(initialSnake[0], [1, 0]);
});

test("invalid actions and misaligned food events are rejected", () => {
  const game = new SnakeGame({ foodEvents: [[0, 12, 10]] });
  for (const action of [-1, 3, 1.5, "1"]) {
    assert.throws(() => game.step(action), RangeError);
    assert.equal(game.length, 0);
  }
  game.step(1);
  assert.throws(() => game.step(1), /Missing food event at action count 2/);
  assert.equal(game.length, 1);
  assert.equal(game.score, 0);
  assert.throws(() => new SnakeGame({ foodEvents: [[0, 10, 10]] }), /Invalid food position/);
  assert.throws(() => new SnakeGame({ foodEvents: [[0, 12, 10], [1, 0, 0]] }).step(1),
    /Unexpected food event at action count 1/);
});

test("the MLP uses row-major weights, hidden ReLU, linear output, and first-index argmax", () => {
  const model = {
    layers: [
      { weights: [[1, 2], [-1, 0], [0, 1]], bias: [1, 0, 0.5] },
      { weights: [[0, 0, 1], [1, 99, 0]], bias: [0, -4] },
      { weights: [[2, 1], [0, 0], [0, -2]], bias: [-2, -1, 1] },
    ],
  };
  const inputs = [1, 1];
  assert.deepEqual(forward(model, inputs), [1, -1, 1]);
  assert.deepEqual(inputs, [1, 1]);
  assert.deepEqual(forward({ layers: [{ weights: [[-3], [0]], bias: [0.5, -1] }] }, [2]), [-5.5, -1]);
  assert.equal(argmax([1, -1, 1]), 0);
  assert.equal(argmax([-3, -1, -1]), 1);
  assert.equal(argmax([-3, -2, -1]), 2);
});

// JS Number arithmetic and PyTorch float32 kernels can sum terms in a different order.
const absoluteTolerance = 1e-5;
const relativeTolerance = 1e-5;

function checkReplay(replay, label, model) {
  const { actions, features, q_values: qValues } = replay;
  const frames = replayFrames(replay);
  assert.equal(frames.length, actions.length + 1, label);
  assert.equal(features.length, actions.length, label);
  assert.equal(qValues.length, actions.length, label);
  assert.deepEqual(frames[0].snake, replay.initial_snake, label);

  const foodEvents = new Map(replay.food.map(([count, x, y]) => [count, [x, y]]));
  assert.equal(foodEvents.size, replay.food.length, label);
  let expectedFood = null;
  let eaten = 0;
  let maxError = 0;
  for (const [index, frame] of frames.entries()) {
    const context = `${label} action count ${index}`;
    const final = index === actions.length;
    if (foodEvents.has(index)) {
      expectedFood = foodEvents.get(index);
      eaten = index === 0 ? 0 : eaten + 1;
      foodEvents.delete(index);
    } else if (final && frame.snake.length === replay.grid[0] * replay.grid[1]) {
      expectedFood = null;
      eaten += 1;
    }
    assert.equal(frame.length, index, context);
    assert.equal(frame.score, eaten, context);
    assert.equal(frame.snake.length, replay.initial_snake.length + eaten, context);
    assert.deepEqual(frame.food, expectedFood, context);
    assert.equal(frame.deathCause, final ? replay.death_cause : null, context);

    if (final) {
      assert.equal(frame.length, replay.length, context);
      assert.equal(frame.score, replay.score, context);
      assert.equal(frame.action, null, context);
      assert.equal(frame.qValues, null, context);
      continue;
    }

    assert.equal(frame.action, actions[index], context);
    assert.deepEqual(frame.features, features[index], context);
    assert.deepEqual(frame.qValues, qValues[index], context);
    assert.equal(argmax(frame.qValues), frame.action, context);
    const next = frames[index + 1];
    const [west, east, north, south] = features[index].slice(7);
    const dx = east - west;
    const dy = south - north;
    const [moveX, moveY] = [[dy, -dx], [dx, dy], [-dy, dx]][frame.action];
    const [x, y] = frame.snake[0];
    const target = [x + moveX, y + moveY];

    if (features[index][frame.action] === 1) {
      const [width, height] = replay.grid;
      const [tx, ty] = target;
      const wall = tx < 0 || tx >= width || ty < 0 || ty >= height;
      assert.equal(next.deathCause, wall ? "wall" : "self", context);
      assert.deepEqual(next.snake, frame.snake, context);
    } else {
      const grows = expectedFood !== null && target[0] === expectedFood[0] && target[1] === expectedFood[1];
      assert.equal(next.score, frame.score + Number(grows), context);
      const retained = grows ? frame.snake : frame.snake.slice(0, -1);
      assert.deepEqual(next.snake, [target, ...retained], context);
    }

    if (model) {
      const actual = forward(model, frame.features);
      assert.equal(actual.length, frame.qValues.length, context);
      for (const [output, expected] of frame.qValues.entries()) {
        const error = Math.abs(actual[output] - expected);
        maxError = Math.max(error, maxError);
        const tolerance = absoluteTolerance + relativeTolerance * Math.abs(expected);
        assert.ok(error <= tolerance, `${context}, Q[${output}]: ${actual[output]} vs ${expected} (tolerance ${tolerance})`);
      }
      const predicted = argmax(actual);
      // Float32 and JS Number can rank nearly equal outputs differently.
      const margin = frame.qValues[frame.action] - frame.qValues[predicted];
      assert.ok(predicted === frame.action || margin <= absoluteTolerance,
        `${context}, predicted action ${predicted} with recorded Q margin ${margin}`);
    }
  }
  assert.equal(foodEvents.size, 0, `${label} contains a food event after the last action`);
  return maxError;
}

test("raw Python reference replays match every reconstructed state", (t) => {
  const paths = globSync("reference_64-32_s[0-4]/replays/*/*.json", { cwd: runsDir }).sort();
  if (paths.length === 0) {
    t.skip("Raw reference replays are absent under runs/");
    return;
  }
  let actions = 0;
  for (const path of paths) {
    const replay = readJson(join(runsDir, path));
    checkReplay(replay, path);
    actions += replay.actions.length;
  }
  t.diagnostic(`Checked ${paths.length} raw replays and ${actions} actions`);
});

test("exported Python replays match the JS environment and exported MLP weights", (t) => {
  const paths = globSync("replays/*/*/*.json", { cwd: dataDir }).sort();
  if (paths.length === 0) {
    const message = "No exported replays in site/public/data/replays/<id>/<checkpoint>/<seed>.json";
    assert.ok(!requireExport, message);
    t.skip(message);
    return;
  }

  const models = new Map();
  let maxError = 0;
  let actions = 0;
  for (const path of paths) {
    const replay = readJson(join(dataDir, path));
    const [, id, checkpoint] = path.split("/");
    const modelPath = checkpoint === "final"
      ? `models/${id}.json`
      : `models/${id}/${checkpoint}.json`;
    if (!models.has(modelPath)) {
      try {
        models.set(modelPath, readJson(join(dataDir, modelPath)));
      } catch (error) {
        if (error.code !== "ENOENT") throw error;
        assert.fail(`Missing exported model site/public/data/${modelPath} for ${path}`);
      }
    }
    maxError = Math.max(maxError, checkReplay(replay, path, models.get(modelPath)));
    actions += replay.actions.length;
  }
  t.diagnostic(`Checked ${paths.length} exported replays, ${models.size} models, and ${actions} actions. Max Q error ${maxError}`);
});
