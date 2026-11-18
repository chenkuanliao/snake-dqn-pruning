import "./style.css";
import { connectRecording, getJSON, score } from "./player.js";
import { failureGallery, headToHead, inspection, matched, pruning, sizeExplorer, timeline } from "./presentation.js";

const chapters = [
  ["head-to-head", "Head-to-head", "Play", "Give each policy the same starting seed. Compare the reference with the smallest qualifying models from scratch training and pruning.", headToHead],
  ["training-timeline", "Training timeline", "Learn", "Move through the saved checkpoints. Each point pairs a validation score with a game played by that version of the policy.", timeline],
  ["size-explorer", "Size explorer", "Compare", "Choose a point to play a representative model. The dashed line marks the minimum held-out score needed to qualify.", sizeExplorer],
  ["pruning", "The pruning process", "Prune", "Follow the cuts through the hidden layers. Each neuron keeps its original ID, so you can track exactly which units disappear.", pruning],
  ["matched-budget", "Matched training budget", "Measure", "Compare policies of the same architecture with equal training budgets to see how much fine-tuning after pruning changes the score.", matched],
  ["agent-inspection", "Inside the agent", "Inspect", "Step through a game to see the 11 binary inputs, the three Q-values, and the move chosen by the policy.", inspection],
  ["failure-gallery", "Failure gallery", "Investigate", "Replay a small policy’s failure beside the reference on the identical seed. Filter by the way the game ended.", failureGallery],
];

const recordedChapters = new Set(["head-to-head", "training-timeline", "pruning"]);

const nav = document.querySelector("#chapters");
const view = document.querySelector("#view");
const study = document.querySelector("#study");
const dataset = getJSON("data/manifest.json").catch(() => null);
let pending;
let active;

const label = document.createElement("p");
label.className = "nav-title";
label.textContent = "Explore the study";
const list = document.createElement("ul");
for (const [id, title] of chapters) {
  const item = document.createElement("li");
  const link = document.createElement("a");
  link.href = `#${id}`;
  link.dataset.chapter = id;
  link.textContent = title;
  item.append(link);
  list.append(item);
}
nav.append(label, list);

function studyStats(data) {
  if (!data) return;
  const retention = Number.isFinite(data.retention_fraction)
    ? new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 2 }).format(data.retention_fraction)
    : "—";
  const metrics = [
    ["Reference mean food", score(data.reference_mean)],
    ["Retention target", retention],
    ["Qualifying mean food", score(data.threshold)],
  ];
  study.replaceChildren(...metrics.map(([name, value]) => {
    const group = document.createElement("div");
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = name;
    detail.textContent = value;
    group.append(term, detail);
    return group;
  }));
}

async function navigate(moveFocus = false) {
  const id = location.hash.slice(1);
  if (id === "main" && active) return;
  const [chapter, title, topic, description, mount] = chapters.find(([key]) => key === id) ?? chapters[0];
  if (active === chapter) return;
  active = chapter;
  pending?.abort();
  pending = new AbortController();
  const signal = pending.signal;
  nav.querySelectorAll("a").forEach(link => {
    if (link.dataset.chapter === chapter) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  });
  view.dataset.view = chapter;
  view.innerHTML = `
    <header class="chapter-header">
      <p class="eyebrow chapter-topic">${topic}</p>
      <h2 id="view-title" tabindex="-1">${title}</h2>
      <p>${description}</p>
    </header>
    <div class="chapter-content" data-content><p class="empty" role="status">Loading study data…</p></div>`;
  const heading = view.querySelector("h2");
  const content = view.querySelector("[data-content]");
  if (moveFocus && id !== "main") heading.focus();
  const manifest = await dataset;
  if (signal.aborted) return;
  if (!manifest) {
    content.querySelector("p").textContent = "Study data is unavailable. Add the exported data to the site and reload.";
    if (recordedChapters.has(chapter)) {
      const recording = document.createElement("div");
      content.append(recording);
      connectRecording(recording, null, {
        id: chapter, clip: `media/${chapter}.webm`, signal, unavailable: "Study data is required to record.",
      });
    }
    return;
  }
  const models = new Map(manifest.models.map(model => [model.id, model]));
  const context = { ...manifest, clips: manifest.clips ?? {}, models, role: name => models.get(manifest.roles[name]), signal };
  try {
    await mount(content, context);
  } catch {
    if (!signal.aborted) {
      const error = document.createElement("p");
      error.className = "empty";
      error.setAttribute("role", "status");
      error.textContent = "This chapter’s data could not be loaded.";
      content.replaceChildren(error);
    }
  }
}

dataset.then(manifest => studyStats(manifest?.study));
window.addEventListener("hashchange", () => navigate(true));
navigate();
