import { SnakeGame, replayFrames } from "./snake.js";
import { forward, argmax } from "./mlp.js";

export const number = value => Number.isFinite(value) ? value.toLocaleString("en-US") : "—";
export const score = value => Number.isFinite(value) ? value.toFixed(2) : "—";
export const meanSD = (mean, sd) => Number.isFinite(sd) ? `${score(mean)} ± ${score(sd)}` : score(mean);

const requests = new Map();

export function getJSON(path) {
  if (!requests.has(path)) {
    const request = fetch(new URL(path, document.baseURI)).then(response => {
      if (!response.ok) throw new Error(`Export unavailable (${response.status})`);
      return response.json();
    }).catch(error => {
      requests.delete(path);
      throw error;
    });
    requests.set(path, request);
  }
  return requests.get(path);
}

export const segment = value => encodeURIComponent(value);

export function gameCanvas(container, id) {
  const canvas = document.createElement("canvas");
  canvas.dataset.canvas = id;
  canvas.setAttribute("role", "img");
  container.append(canvas);
  return canvas;
}

export function selectOptions(select, options) {
  select.replaceChildren(...options.map(({ value, label }) => new Option(label, value)));
}

export function setStatus(element, message) {
  element.textContent = message;
}

export function gameControls(container, { live = false } = {}) {
  container.innerHTML = `
    <div class="controls">
      ${live ? '<label>Source <select data-control="source"><option value="replay">Recorded replay</option><option value="live">Fresh browser game</option></select></label>' : ""}
      <label data-seed-choice>Replay seed <select data-control="seed"></select></label>
      ${live ? '<label data-seed-input hidden>Game seed <input data-control="live-seed" type="number" min="0" max="4294967295" step="1" required></label>' : ""}
      <label>Speed <select data-control="speed"><option value="4">4 moves/s</option><option value="10" selected>10 moves/s</option><option value="20">20 moves/s</option><option value="40">40 moves/s</option></select></label>
    </div>
    <div class="controls playback">
      <button class="primary" type="button" data-control="play" disabled>Play</button>
      <button type="button" data-control="step" disabled>Step</button>
      <button type="button" data-control="restart" disabled>Restart</button>
      <p class="hint" role="status" data-play-status></p>
    </div>`;
  return Object.fromEntries([...container.querySelectorAll("[data-control]")].map(node => [node.dataset.control, node]));
}

const deathLabel = { wall: "Wall collision", self: "Self collision", timeout: "Timeout" };

function paintBoards(canvas, slots, study, caption) {
  const ctx = canvas.getContext("2d");
  const gap = 12;
  const panelWidth = 300;
  const panelHeight = caption ? 346 : 320;
  const columns = Math.max(1, slots.length);
  const width = columns * panelWidth + (columns - 1) * gap;
  if (canvas.width !== width || canvas.height !== panelHeight) {
    canvas.width = width;
    canvas.height = panelHeight;
  }
  canvas.style.aspectRatio = `${width} / ${panelHeight}`;
  ctx.fillStyle = "#efeee5";
  ctx.fillRect(0, 0, width, panelHeight);
  slots.forEach((slot, index) => {
    const x = index * (panelWidth + gap);
    const { frame } = slot;
    const box = 236;
    const [gridX, gridY] = slot.grid ?? study.grid;
    const cell = box / Math.max(gridX, gridY);
    const left = x + (panelWidth - cell * gridX) / 2;
    const top = 44 + (box - cell * gridY) / 2;
    ctx.fillStyle = "#182823";
    ctx.beginPath();
    ctx.roundRect(x, 0, panelWidth, panelHeight, 12);
    ctx.fill();
    ctx.fillStyle = "#e9f0de";
    ctx.font = "bold 15px system-ui";
    ctx.fillText(slot.label, x + 16, 26, 174);
    ctx.fillStyle = "#9bbeaa";
    ctx.font = "12px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.fillText(slot.model ? `${number(slot.model.param_count)} params` : "", x + panelWidth - 16, 26);
    ctx.textAlign = "left";
    ctx.fillStyle = "#111e1a";
    ctx.fillRect(left, top, gridX * cell, gridY * cell);
    ctx.strokeStyle = "#273933";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let col = 0; col <= gridX; col++) {
      ctx.moveTo(left + col * cell, top);
      ctx.lineTo(left + col * cell, top + gridY * cell);
    }
    for (let row = 0; row <= gridY; row++) {
      ctx.moveTo(left, top + row * cell);
      ctx.lineTo(left + gridX * cell, top + row * cell);
    }
    ctx.stroke();
    if (frame) {
      frame.snake.forEach(([cx, cy], i) => {
        ctx.fillStyle = i === 0 ? "#e3fc9b" : slot.color ?? "#8abf88";
        ctx.beginPath();
        ctx.roundRect(left + cx * cell + 1, top + cy * cell + 1, Math.max(1, cell - 2), Math.max(1, cell - 2), 2);
        ctx.fill();
      });
      if (frame.food) {
        ctx.fillStyle = "#ff8a62";
        ctx.beginPath();
        ctx.arc(left + (frame.food[0] + .5) * cell, top + (frame.food[1] + .5) * cell, cell * .34, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (slot.message) {
      ctx.fillStyle = "#c4d3c8";
      ctx.font = "14px system-ui";
      ctx.textAlign = "center";
      ctx.fillText(slot.message, x + panelWidth / 2, top + gridY * cell / 2, box - 12);
      ctx.textAlign = "left";
    }
    ctx.fillStyle = "#d7e9d6";
    ctx.font = "12px ui-monospace, monospace";
    if (frame) ctx.fillText(`Score ${frame.score}  ·  ${deathLabel[frame.deathCause] ?? "In play"}`, x + 16, 304);
    if (caption) {
      ctx.fillStyle = "#9bbeaa";
      ctx.fillText(caption, x + 16, 328, panelWidth - 32);
    }
  });
}

async function prepareSlot(slot, seed, source, study) {
  if (!slot.model) return { ...slot, message: slot.message ?? "No model exported" };
  try {
    const id = segment(slot.model.id);
    const checkpoint = slot.checkpoint ?? "final";
    let iterator;
    let grid;
    if (source === "live") {
      const model = await getJSON(checkpoint === "final" ? `data/models/${id}.json` : `data/models/${id}/${segment(checkpoint)}.json`);
      grid = study.grid;
      const game = new SnakeGame({ seed, width: grid[0], height: grid[1], maxStepsWithoutFood: study.timeout });
      iterator = liveFrames(game, model);
    } else {
      const replay = await getJSON(`data/replays/${id}/${segment(checkpoint)}/${segment(seed)}.json`);
      grid = replay.grid;
      iterator = replayFrames(replay, { maxStepsWithoutFood: study.timeout })[Symbol.iterator]();
    }
    return { ...slot, iterator, frame: iterator.next().value, grid };
  } catch {
    return { ...slot, message: source === "live" ? "Weights unavailable" : "Replay unavailable" };
  }
}

function* liveFrames(game, model) {
  while (!game.done) {
    const features = Array.from(game.observe());
    const qValues = forward(model, features);
    const action = argmax(qValues);
    yield { snake: game.snake, food: game.food, score: game.score, length: game.length, deathCause: game.deathCause, features, qValues, action };
    game.step(action);
  }
  yield { snake: game.snake, food: game.food, score: game.score, length: game.length, deathCause: game.deathCause };
}

export function createPlayer({ canvas, controls, status, study, signal, onFrame }) {
  let slots = [];
  let caption = "";
  let loading = false;
  let timer;
  let request = 0;
  let current;
  let ready = false;

  function render() {
    paintBoards(canvas, slots, study, caption);
    canvas.setAttribute("aria-label", slots.map(slot => slot.frame
      ? `${slot.label}: score ${slot.frame.score}, ${deathLabel[slot.frame.deathCause] ?? "in play"}`
      : `${slot.label}: ${slot.message ?? "Loading"}`).join(". "));
    canvas.dataset.state = loading ? "loading" : !ready ? "unavailable" : slots.some(slot => slot.iterator) ? (timer ? "playing" : "paused") : "ended";
    canvas.dataset.models = JSON.stringify(slots.map(slot => slot.model?.id ?? null));
    canvas.dataset.moves = JSON.stringify(slots.map(slot => slot.frame?.length ?? null));
    canvas.dataset.outcomes = JSON.stringify(slots.map(slot => slot.frame?.deathCause ?? null));
    onFrame?.(slots);
  }

  function updateButtons() {
    const playable = slots.some(slot => slot.iterator);
    controls.play.disabled = loading || !playable;
    controls.step.disabled = loading || !playable || Boolean(timer);
    controls.restart.disabled = loading || !ready;
    controls.play.textContent = timer ? "Pause" : "Play";
  }

  function stop() {
    clearInterval(timer);
    timer = undefined;
  }

  function step() {
    try {
      for (const slot of slots) {
        if (!slot.iterator) continue;
        const next = slot.iterator.next();
        if (next.done || next.value.deathCause) slot.iterator = undefined;
        if (!next.done) slot.frame = next.value;
      }
    } catch {
      slots.forEach(slot => { slot.iterator = undefined; });
      stop();
      setStatus(status, "Playback stopped because a game could not be advanced.");
      updateButtons();
      render();
      return;
    }
    if (!slots.some(slot => slot.iterator)) {
      stop();
      setStatus(status, "Playback complete.");
    }
    updateButtons();
    render();
  }

  function play() {
    if (timer) stop();
    else timer = setInterval(step, 1000 / Number(controls.speed.value));
    updateButtons();
    render();
  }

  async function load(next) {
    current = next;
    const token = ++request;
    stop();
    loading = true;
    ready = false;
    caption = next.caption ?? (canvas.dataset.canvas === "head-to-head"
      ? `Seed ${next.seed} · ${next.source === "live" ? "Browser game" : "Recorded replay"}`
      : "");
    canvas.dataset.source = next.source;
    canvas.dataset.seed = next.seed ?? "";
    slots = next.slots.map(slot => ({ ...slot, message: slot.model ? "Loading game…" : slot.message }));
    setStatus(status, "Loading games…");
    updateButtons();
    render();
    const prepared = await Promise.all(next.slots.map(slot => prepareSlot(slot, next.seed, next.source, study)));
    if (token !== request || signal.aborted) return;
    slots = prepared;
    loading = false;
    ready = slots.some(slot => slot.frame);
    const missing = slots.filter(slot => slot.model && !slot.frame);
    const seedText = next.seed === undefined ? "" : `Seed ${next.seed}. `;
    const missingText = missing.map(slot => `${slot.label}: ${slot.message}.`).join(" ");
    setStatus(status, `${seedText}${missingText || (ready ? "Ready to play." : "No games available.")}`);
    updateButtons();
    render();
  }

  controls.play.addEventListener("click", play);
  controls.step.addEventListener("click", step);
  controls.restart.addEventListener("click", () => { if (current) load(current); });
  controls.speed.addEventListener("change", () => {
    if (timer) {
      stop();
      play();
    }
  });
  signal.addEventListener("abort", () => {
    stop();
    ++request;
  }, { once: true });
  return { load };
}

export function connectRecording(container, canvas, { id, clip, signal, unavailable }) {
  container.innerHTML = `
    <div class="recording">
      <button type="button" data-record="${id}" data-recording="false">Record</button>
      <span data-record-status role="status">Capture the canvas as WebM.</span>
    </div>
    <details class="backup" data-backup="${id}">
      <summary>Backup clip</summary>
      <div data-clip-slot></div>
    </details>`;
  const button = container.querySelector("[data-record]");
  const message = container.querySelector("[data-record-status]");
  const backup = container.querySelector("[data-backup]");
  const slot = container.querySelector("[data-clip-slot]");
  const mime = globalThis.MediaRecorder && ["video/webm;codecs=vp8", "video/webm;codecs=vp9", "video/webm"].find(type => MediaRecorder.isTypeSupported(type));
  let recorder;
  let stream;
  let redraw;
  let download;
  if (unavailable || !mime || !canvas?.captureStream) {
    button.disabled = true;
    message.textContent = unavailable ?? "WebM recording is unavailable in this browser.";
  }
  button.addEventListener("click", () => {
    if (recorder?.state === "recording") {
      button.disabled = true;
      recorder.stop();
      return;
    }
    try {
      stream = canvas.captureStream(25);
      recorder = new MediaRecorder(stream, { mimeType: mime });
      const chunks = [];
      recorder.ondataavailable = ({ data }) => { if (data.size) chunks.push(data); };
      recorder.onstop = () => {
        stream.getTracks().forEach(track => track.stop());
        button.disabled = false;
        button.textContent = "Record";
        button.dataset.recording = "false";
        if (signal.aborted) return;
        cancelAnimationFrame(redraw);
        if (!chunks.length) {
          message.textContent = "No frames were captured.";
          return;
        }
        if (download) URL.revokeObjectURL(download);
        download = URL.createObjectURL(new Blob(chunks, { type: mime }));
        const link = document.createElement("a");
        link.href = download;
        link.download = `${id}.webm`;
        link.textContent = "Download WebM";
        message.replaceChildren("Recording ready. ", link);
        link.click();
      };
      recorder.start();
      function capture() {
        const context = canvas.getContext("2d");
        const pixel = context.getImageData(0, 0, 1, 1);
        context.putImageData(pixel, 0, 0);
        redraw = requestAnimationFrame(capture);
      }
      redraw = requestAnimationFrame(capture);
      button.textContent = "Stop & download";
      button.dataset.recording = "true";
      message.textContent = "Recording…";
    } catch {
      stream?.getTracks().forEach(track => track.stop());
      message.textContent = "The canvas could not be recorded.";
    }
  });
  signal.addEventListener("abort", () => {
    if (recorder?.state === "recording") recorder.stop();
    cancelAnimationFrame(redraw);
    if (download) URL.revokeObjectURL(download);
  }, { once: true });

  if (!clip) slot.textContent = "No backup clip was exported.";
  else backup.addEventListener("toggle", () => {
    if (!backup.open || slot.childNodes.length) return;
    const video = document.createElement("video");
    video.controls = true;
    video.setAttribute("aria-label", `${id.replaceAll("-", " ")} backup clip`);
    video.addEventListener("error", () => { slot.textContent = "The backup clip could not be loaded."; });
    video.src = new URL(clip, document.baseURI);
    slot.append(video);
    signal.addEventListener("abort", () => {
      video.pause();
      video.removeAttribute("src");
      video.load();
    }, { once: true });
  });
}
