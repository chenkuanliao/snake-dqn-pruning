import {
  connectRecording, createPlayer, gameCanvas, gameControls, getJSON, meanSD, number, score, selectOptions, setStatus,
} from "./player.js";
import { drawNetwork, pruningChart, scatterChart, signed, trainingChart } from "./charts.js";

const seedLabels = seeds => seeds.map(seed => ({ value: seed, label: String(seed) }));

function player(container, context, id, { live = false, seeds = context.study.showcase_seeds, onFrame, mode = "replay" } = {}) {
  container.innerHTML = '<div data-player-controls></div><div class="board-scroll" tabindex="0" role="region" aria-label="Snake game boards" data-boards></div>';
  const canvas = gameCanvas(container.querySelector("[data-boards]"), id);
  const controls = gameControls(container.querySelector("[data-player-controls]"), { live });
  const status = container.querySelector("[data-play-status]");
  const engine = createPlayer({ canvas, controls, status, study: context.study, signal: context.signal, onFrame });
  let selection;
  selectOptions(controls.seed, seedLabels(seeds));
  controls.seed.disabled = seeds.length <= 1;
  if (live) {
    controls.source.value = mode;
    controls["live-seed"].value = seeds[0] ?? 0;
    if (!seeds.length) controls.source.options[0].disabled = true;
    if (!seeds.length) controls.source.value = "live";
  }

  function refresh() {
    const source = controls.source?.value ?? "replay";
    const fresh = source === "live";
    container.querySelector("[data-seed-choice]").hidden = fresh;
    if (live) container.querySelector("[data-seed-input]").hidden = !fresh;
    if (fresh && !controls["live-seed"].reportValidity()) return;
    const seed = fresh ? controls["live-seed"].valueAsNumber : Number(controls.seed.value);
    if (selection) engine.load({ ...selection, seed, source });
  }

  [controls.seed, controls.source, controls["live-seed"]].forEach(control => control?.addEventListener("change", refresh));
  return {
    canvas,
    load(slots, caption) {
      selection = { slots, caption };
      refresh();
    },
    setSeeds(next) {
      selectOptions(controls.seed, seedLabels(next));
      controls.seed.disabled = next.length <= 1;
    },
  };
}

function message(container, text) {
  const node = document.createElement("p");
  node.className = "empty";
  node.setAttribute("role", "status");
  node.textContent = text;
  container.replaceChildren(node);
}

function dataTable(container, headers, rows, caption) {
  const table = document.createElement("table");
  const label = table.createCaption();
  label.textContent = caption;
  const headings = table.createTHead().insertRow();
  for (const text of headers) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = text;
    headings.append(th);
  }
  const body = table.createTBody();
  for (const [first, ...rest] of rows) {
    const row = body.insertRow();
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = first;
    row.append(th);
    for (const value of rest) row.insertCell().textContent = value;
  }
  container.replaceChildren(table);
}

async function curve(context, key) {
  const data = await getJSON(`data/curves/${key}.json`);
  return context.signal.aborted ? null : data;
}

const modelDetails = model => `${model.arch} · ${number(model.param_count)} parameters`;

export function headToHead(container, context) {
  const slots = [
    { label: "Reference", model: context.role("reference") },
    { label: "Scratch", model: context.role("scratch"), color: "#f1ab7b", message: "No qualifying scratch model" },
    { label: "Pruned", model: context.role("pruned"), color: "#a7cfe1", message: "No qualifying pruned model" },
  ];
  container.innerHTML = '<div class="policy-strip" data-policy-summary></div><div data-player></div><div data-recording></div>';
  const summary = container.querySelector("[data-policy-summary]");
  for (const slot of slots) {
    const card = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = slot.label;
    const detail = document.createElement("span");
    const qualifier = slot.model?.passes === false && slot.label !== "Reference" ? " · Fallback below target" : "";
    detail.textContent = slot.model ? modelDetails(slot.model) + qualifier : slot.message ?? "Reference unavailable";
    card.append(title, detail);
    summary.append(card);
  }
  const game = player(container.querySelector("[data-player]"), context, "head-to-head", { live: true });
  game.load(slots);
  connectRecording(container.querySelector("[data-recording]"), game.canvas, { id: "head-to-head", clip: context.clips.head_to_head, signal: context.signal });
}

export function timeline(container, context) {
  const model = context.role("timeline");
  const checkpoints = [...(model?.checkpoints ?? [])].sort((a, b) => a.env_step - b.env_step);
  container.innerHTML = '<div data-timeline></div><div data-recording></div>';
  const area = container.querySelector("[data-timeline]");
  const recording = container.querySelector("[data-recording]");
  if (!checkpoints.length) message(area, "No training checkpoints were exported.");
  else {
    area.innerHTML = `
      <div class="range-row">
        <label for="checkpoint">Checkpoint</label>
        <input id="checkpoint" data-control="checkpoint" type="range" min="0" step="1">
        <output for="checkpoint" data-checkpoint-label></output>
      </div>
      <div class="chart" data-chart="timeline"></div>
      <div class="single-board" data-player></div>`;
    const slider = area.querySelector("#checkpoint");
    const label = area.querySelector("output");
    const marker = trainingChart(area.querySelector("[data-chart]"), checkpoints);
    const game = player(area.querySelector("[data-player]"), context, "training-timeline");
    slider.max = checkpoints.length - 1;
    slider.value = 0;
    function update() {
      const checkpoint = checkpoints[Number(slider.value)];
      const steps = `${number(checkpoint.env_step)} steps${checkpoint.id === "final" ? " · selected" : ""}`;
      label.value = `${steps} · ${score(checkpoint.validation_mean)} mean food`;
      label.dataset.checkpoint = checkpoint.id;
      slider.setAttribute("aria-valuetext", label.value);
      marker(checkpoint);
      game.load([{ label: "Training policy", model, checkpoint: checkpoint.id }], label.value);
    }
    slider.addEventListener("input", update);
    update();
    connectRecording(recording, game.canvas, { id: "training-timeline", clip: context.clips.training_timeline, signal: context.signal });
    return;
  }
  connectRecording(recording, null, {
    id: "training-timeline", clip: context.clips.training_timeline, signal: context.signal,
    unavailable: "A checkpoint is required to record.",
  });
}

export async function sizeExplorer(container, context) {
  const data = await curve(context, "sweep");
  if (!data) return;
  const reference = data.reference && { ...data.reference, model_id: context.roles.reference, reference: true, passes: true };
  const points = [...(reference ? [reference] : []), ...data.points].filter(point => Number.isFinite(point.mean_score) && Number.isFinite(point.param_count));
  if (!points.length) return message(container, "No sweep results were exported.");
  container.innerHTML = `
    <div class="plot-key" aria-label="Chart legend">
      <span><i class="key-reference"></i> Reference</span><span><i class="key-pass"></i> Qualifies</span>
      <span><i class="key-below"></i> Below target</span><span><i class="key-threshold"></i> Target <b data-target></b></span>
      <span>Whiskers show ±1 SD across training seeds</span>
    </div>
    <div class="chart" data-chart="sweep"></div>
    <label class="picker">Show a policy <select data-control="sweep-model"></select></label>
    <p class="detail" data-point-detail aria-live="polite"></p>
    <div class="single-board" data-player></div>`;
  const threshold = data.threshold ?? context.study.threshold;
  container.querySelector("[data-target]").textContent = score(threshold);
  const select = container.querySelector("select");
  const detail = container.querySelector("[data-point-detail]");
  const game = player(container.querySelector("[data-player]"), context, "size-explorer", { live: true });
  const named = point => point.reference ? "Reference" : point.arch;
  const selectPoint = scatterChart(container.querySelector("[data-chart]"), points, threshold, choose);
  selectOptions(select, points.filter(point => point.model_id).map(point => ({
    value: point.model_id, label: `${named(point)} · ${number(point.param_count)} parameters`,
  })));
  function choose(id) {
    const point = points.find(candidate => candidate.model_id === id);
    if (!point) return;
    select.value = id;
    selectPoint(id);
    const qualification = point.reference ? "" : point.passes ? " · Qualifies" : " · Below target";
    const seedCount = Number.isFinite(point.n_seeds) ? ` · ${number(point.n_seeds)} training seeds` : "";
    detail.textContent = `${named(point)} · ${meanSD(point.mean_score, point.sd_score)} mean food${seedCount}${qualification}`;
    game.load([{ label: named(point), model: context.models.get(id) }]);
  }
  select.addEventListener("change", () => choose(select.value));
  select.disabled = !select.options.length;
  if (select.disabled) message(container.querySelector("[data-player]"), "No representative policy was exported.");
  else choose(select.value);
}

function pruningPanel(container, data, context) {
  const cuts = data.cuts;
  const canvas = gameCanvas(container.querySelector("[data-network]"), "pruning");
  canvas.width = 780;
  canvas.height = 334;
  const recording = container.querySelector("[data-recording]");
  connectRecording(recording, canvas, { id: "pruning", clip: context.clips.pruning, signal: context.signal });
  const slider = container.querySelector("#cut");
  const toggle = container.querySelector('[data-control="animate"]');
  const label = container.querySelector("output");
  const stats = container.querySelector("[data-cut-stats]");
  const ids = container.querySelector("[data-cut-ids]");
  const marker = pruningChart(container.querySelector("[data-chart]"), cuts);
  const widths = data.original_widths;
  slider.max = cuts.length;
  slider.value = 0;
  slider.disabled = !cuts.length;
  toggle.disabled = !cuts.length;
  let raf;
  let timer;
  function update(animate) {
    const stage = Number(slider.value);
    const cut = cuts[stage - 1];
    canvas.dataset.stage = String(stage);
    const removed = widths.map((_, layer) => new Set(cuts.slice(0, stage).flatMap(item => item.removed_neurons[layer] ?? [])));
    const newest = widths.map((_, layer) => new Set(cut?.removed_neurons[layer] ?? []));
    label.value = cut ? `Stage ${stage} of ${cuts.length} · ${cut.arch}` : "Original network";
    slider.setAttribute("aria-valuetext", label.value);
    canvas.setAttribute("aria-label", `${label.value}. ${removed.map((set, i) => `Layer ${i + 1}: ${widths[i] - set.size} active`).join(". ")}`);
    stats.textContent = cut ? `${number(cut.param_count)} parameters · Validation before fine-tuning ${meanSD(cut.before_mean, cut.before_sd)} · After ${meanSD(cut.after_mean, cut.after_sd)}` : "All original neurons are active.";
    ids.textContent = cut ? newest.map((set, layer) => `Layer ${layer + 1}: ${[...set].join(", ") || "none"}`).join("  ·  ") : "Advance a stage to see the removed neuron IDs.";
    marker(stage - 1);
    cancelAnimationFrame(raf);
    const start = performance.now();
    function paint(time) {
      const progress = animate && !matchMedia("(prefers-reduced-motion: reduce)").matches ? Math.min(1, (time - start) / 650) : 1;
      drawNetwork(canvas, { widths, removed, newest, progress, cut, stage });
      if (progress < 1) raf = requestAnimationFrame(paint);
    }
    paint(start);
  }
  function stop() {
    clearInterval(timer);
    timer = undefined;
    toggle.textContent = "Play cuts";
    toggle.setAttribute("aria-pressed", "false");
  }
  slider.addEventListener("input", () => {
    stop();
    update(true);
  });
  toggle.addEventListener("click", () => {
    if (timer) return stop();
    if (Number(slider.value) === cuts.length) {
      slider.value = 0;
      update(false);
    }
    toggle.textContent = "Pause cuts";
    toggle.setAttribute("aria-pressed", "true");
    timer = setInterval(() => {
      slider.value = Number(slider.value) + 1;
      update(true);
      if (Number(slider.value) === cuts.length) stop();
    }, 1100);
  });
  context.signal.addEventListener("abort", () => {
    stop();
    cancelAnimationFrame(raf);
  }, { once: true });
  update(false);
}

export async function pruning(container, context) {
  container.innerHTML = `
    <div class="range-row">
      <label for="cut">Pruning stage</label>
      <input id="cut" type="range" data-control="cut" min="0" step="1">
      <output for="cut"></output>
      <button type="button" data-control="animate" aria-pressed="false">Play cuts</button>
    </div>
    <div class="network" data-network></div>
    <p class="detail" data-cut-stats></p>
    <details class="original-ids"><summary>Original neuron IDs removed at this stage</summary><p data-cut-ids></p></details>
    <div class="chart" data-chart="pruning"></div>
    <div class="plot-key"><span><i class="key-before"></i> Before fine-tuning</span><span><i class="key-pass"></i> After fine-tuning</span></div>
    <div data-recording></div>`;
  let data;
  try {
    data = await curve(context, "prune");
  } catch {
    if (context.signal.aborted) return;
  }
  if (data?.original_widths.length) pruningPanel(container, data, context);
  else if (!context.signal.aborted) {
    const area = document.createElement("div");
    const recording = document.createElement("div");
    container.replaceChildren(area, recording);
    message(area, "No pruning stages were exported.");
    connectRecording(recording, null, {
      id: "pruning", clip: context.clips.pruning, signal: context.signal,
      unavailable: "A pruning export is required to record.",
    });
  }
}

export async function matched(container, context) {
  const data = await curve(context, "matched");
  if (!data) return;
  if (!data.pairs.length) return message(container, "No matched-budget pairs were exported.");
  const scratchWins = data.pairs.filter(pair => pair.scratch_mean > pair.pruned_mean).length;
  container.innerHTML = `
    <p class="detail">Scratch had the higher mean at ${number(scratchWins)} of ${number(data.pairs.length)} matched sizes.</p>
    <p class="detail">Scores are held-out mean food ± SD across training seeds. The delta is pruned minus scratch, paired by training seed.</p>
    <div class="table-scroll" tabindex="0" role="region" aria-label="Matched-budget results"></div>`;
  const rows = [...data.pairs].sort((a, b) => a.param_count - b.param_count).map(pair => [
    pair.arch, number(pair.param_count), number(pair.budget), meanSD(pair.scratch_mean, pair.scratch_sd),
    meanSD(pair.pruned_mean, pair.pruned_sd), Number.isFinite(pair.delta_sd) ? `${signed(pair.delta_mean)} ± ${score(pair.delta_sd)}` : signed(pair.delta_mean),
    number(pair.n_seeds),
  ]);
  dataTable(container.querySelector(".table-scroll"), ["Architecture", "Parameters", "Steps each", "Scratch", "Pruned", "Paired Δ", "Seeds"], rows, "Training budgets and paired held-out scores");
}

const features = [
  ["Danger ahead", ["Left", "Straight", "Right"]],
  ["Food relative to head", ["Left", "Right", "Up", "Down"]],
  ["Current heading", ["Left", "Right", "Up", "Down"]],
];
const actions = ["Turn left", "Straight", "Turn right"];

function inspectionPanel(panel) {
  panel.innerHTML = '<h3>What the policy sees</h3><div data-features></div><h3>Action values</h3><div class="q-list" data-actions></div><p class="hint" data-decision></p>';
  const lists = panel.querySelector("[data-features]");
  const qs = panel.querySelector("[data-actions]");
  const decision = panel.querySelector("[data-decision]");
  const bits = features.flatMap(([title, names]) => {
    const group = document.createElement("section");
    const heading = document.createElement("h4");
    heading.textContent = title;
    const list = document.createElement("dl");
    list.className = "bit-list";
    group.append(heading, list);
    lists.append(group);
    return names.map(name => {
      const box = document.createElement("div");
      const term = document.createElement("dt");
      const value = document.createElement("dd");
      term.textContent = name;
      box.append(term, value);
      list.append(box);
      return value;
    });
  });
  const values = actions.map((name, index) => {
    const box = document.createElement("div");
    box.dataset.action = String(index);
    const label = document.createElement("span");
    const value = document.createElement("strong");
    label.textContent = name;
    box.append(label, value);
    qs.append(box);
    return [box, value];
  });
  return ([slot]) => {
    const frame = slot?.frame;
    bits.forEach((node, i) => {
      const value = frame?.features?.[i];
      node.dataset.feature = String(i);
      node.dataset.active = String(value === 1);
      node.textContent = value ?? "—";
    });
    values.forEach(([node, value], i) => {
      node.dataset.selected = String(frame?.action === i);
      value.textContent = score(frame?.qValues?.[i]);
    });
    decision.textContent = frame?.action != null ? `Chosen action: ${actions[frame.action]}.` : "Step or play a game to inspect its decisions.";
  };
}

export function inspection(container, context) {
  const preferred = [context.role("pruned"), context.role("scratch"), context.role("reference")].filter(Boolean);
  const models = [...new Map([...preferred, ...context.models.values()].map(model => [model.id, model])).values()];
  if (!models.length) return message(container, "No policy was exported for inspection.");
  container.innerHTML = `
    <label class="picker">Policy <select data-control="inspect-model"></select></label>
    <div class="inspection"><div data-player></div><aside class="inspection-panel" aria-label="Policy inspection"></aside></div>`;
  const select = container.querySelector("select");
  selectOptions(select, models.map(model => ({ value: model.id, label: `${model.experiment} · ${modelDetails(model)} · seed ${model.train_seed}` })));
  const onFrame = inspectionPanel(container.querySelector("aside"));
  const game = player(container.querySelector("[data-player]"), context, "agent-inspection", { live: true, onFrame, mode: "live" });
  function update() {
    game.load([{ label: "Selected policy", model: context.models.get(select.value) }]);
  }
  select.addEventListener("change", update);
  update();
}

const causeLabels = { wall: "Wall collision", self: "Self collision", timeout: "Timeout" };

export async function failureGallery(container, context) {
  const data = await curve(context, "failure");
  if (!data) return;
  container.innerHTML = `
    <div class="controls">
      <label>Failure type <select data-control="failure-filter"><option value="all">All failures</option><option value="wall">Wall collision</option><option value="self">Self collision</option><option value="timeout">Timeout</option></select></label>
      <label>Game <select data-control="failure-game"></select></label>
    </div>
    <p class="detail" data-failure-detail aria-live="polite"></p>
    <div data-player></div>`;
  const filter = container.querySelector('[data-control="failure-filter"]');
  const select = container.querySelector('[data-control="failure-game"]');
  const detail = container.querySelector("[data-failure-detail]");
  const reference = context.role("reference");
  const game = player(container.querySelector("[data-player]"), context, "failure-gallery", { seeds: [] });
  function show() {
    const entry = select.value === "" ? null : data.entries[Number(select.value)];
    if (!entry) {
      setStatus(detail, "No games match this filter.");
      game.setSeeds([]);
      game.load([{ label: "Small policy", message: "No matching games" }, { label: "Reference", message: "No matching games" }]);
      return;
    }
    const model = context.models.get(entry.model_id);
    game.setSeeds([entry.game_seed]);
    game.load([{ label: "Small policy", model, color: "#f1ab7b" }, { label: "Reference", model: reference }]);
    const result = (food, moves, cause) => `${number(food)} food in ${number(moves)} moves · ${causeLabels[cause] ?? cause ?? "Outcome unavailable"}`;
    detail.textContent = `Seed ${entry.game_seed} · ${model ? modelDetails(model) : "Small policy"}. Small policy: ${result(entry.score, entry.length, entry.death_cause)}. Reference: ${result(entry.ref_score, entry.ref_length, entry.ref_death_cause)}.`;
  }
  function applyFilter() {
    const options = data.entries.flatMap((entry, index) => {
      if (filter.value !== "all" && filter.value !== entry.death_cause) return [];
      const model = context.models.get(entry.model_id);
      return [{ value: index, label: `Seed ${entry.game_seed} · ${model?.arch ?? "Small policy"} · ${causeLabels[entry.death_cause] ?? entry.death_cause}` }];
    });
    selectOptions(select, options);
    select.disabled = !options.length;
    show();
  }
  filter.addEventListener("change", applyFilter);
  select.addEventListener("change", show);
  applyFilter();
}
