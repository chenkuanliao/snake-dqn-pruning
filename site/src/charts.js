import { meanSD, number, score } from "./player.js";

const svgNS = "http://www.w3.org/2000/svg";

function svgElement(tag, attributes, label) {
  const node = document.createElementNS(svgNS, tag);
  Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
  if (label !== undefined) node.textContent = label;
  return node;
}

function plot(container, { xMin = 0, xMax, yMin = 0, yMax, xLabel, yLabel, label, xFormat = number }) {
  const bounds = { left: 65, right: 658, top: 20, bottom: 213 };
  const x = value => bounds.left + (value - xMin) / (xMax - xMin || 1) * (bounds.right - bounds.left);
  const y = value => bounds.bottom - (value - yMin) / (yMax - yMin || 1) * (bounds.bottom - bounds.top);
  const svg = svgElement("svg", { viewBox: "0 0 680 270", role: "group", "aria-label": label });
  const add = (tag, attrs, text) => {
    const node = svgElement(tag, attrs, text);
    svg.append(node);
    return node;
  };
  const horizontal = (value, cssClass = "grid-line", from = bounds.left, to = bounds.right) =>
    add("line", { x1: from, x2: to, y1: y(value), y2: y(value), class: cssClass });
  for (let index = 0; index <= 4; index++) {
    const yValue = yMin + index * (yMax - yMin) / 4;
    horizontal(yValue);
    add("text", { x: bounds.left - 9, y: y(yValue) + 4, "text-anchor": "end", class: "axis-text" }, Number(yValue.toFixed(2)));
    const xValue = xMin + index * (xMax - xMin) / 4;
    add("text", { x: x(xValue), y: 233, "text-anchor": "middle", class: "axis-text" }, xFormat(xValue));
  }
  add("text", { x: 8, y: 13, class: "axis-title" }, yLabel);
  add("text", { x: (bounds.left + bounds.right) / 2, y: 258, "text-anchor": "middle", class: "axis-title" }, xLabel);
  container.replaceChildren(svg);
  return { add, x, y, horizontal };
}

function roundedTop(value) {
  return Math.max(1, Math.ceil(value));
}

function line(chart, values, cssClass = "plot-line") {
  chart.add("polyline", {
    points: values.map(([x, y]) => `${chart.x(x)},${chart.y(y)}`).join(" "),
    class: cssClass,
  });
}

const available = points => points.filter(([, value]) => Number.isFinite(value));

export function trainingChart(container, checkpoints) {
  const points = available(checkpoints.map(cp => [cp.env_step, cp.validation_mean]));
  if (!points.length) {
    container.textContent = "Validation scores are unavailable.";
    return () => {};
  }
  const chart = plot(container, {
    xMax: Math.max(1, ...checkpoints.map(cp => cp.env_step)),
    yMax: roundedTop(Math.max(...points.map(([, value]) => value))),
    xLabel: "Environment steps",
    yLabel: "Mean food",
    label: "Validation mean by training checkpoint",
    xFormat: value => number(Math.round(value)),
  });
  line(chart, points);
  points.forEach(([x, y]) => chart.add("circle", { cx: chart.x(x), cy: chart.y(y), r: 3, class: "plot-dot" }));
  const marker = chart.add("circle", { r: 7, class: "plot-marker", "data-marker": "timeline" });
  return checkpoint => {
    if (!Number.isFinite(checkpoint.validation_mean)) {
      marker.setAttribute("visibility", "hidden");
      return;
    }
    marker.setAttribute("visibility", "visible");
    marker.setAttribute("cx", chart.x(checkpoint.env_step));
    marker.setAttribute("cy", chart.y(checkpoint.validation_mean));
  };
}

export function scatterChart(container, points, threshold, onChoose) {
  const lower = points.map(point => point.mean_score - (point.sd_score ?? 0));
  const upper = points.map(point => point.mean_score + (point.sd_score ?? 0));
  const chart = plot(container, {
    xMax: Math.max(1, ...points.map(point => point.param_count)) * 1.03,
    yMin: Math.min(0, ...lower),
    yMax: roundedTop(Math.max(Number.isFinite(threshold) ? threshold : 0, ...upper)),
    xLabel: "Model parameters",
    yLabel: "Held-out mean food",
    label: "Held-out scores with one standard deviation across training seeds",
    xFormat: value => number(Math.round(value)),
  });
  if (Number.isFinite(threshold)) chart.horizontal(threshold, "threshold");
  const dots = points.map(point => {
    const x = chart.x(point.param_count);
    const y = chart.y(point.mean_score);
    const sd = point.sd_score;
    if (Number.isFinite(sd)) {
      const yLow = chart.y(point.mean_score - sd);
      const yHigh = chart.y(point.mean_score + sd);
      chart.add("path", { d: `M${x - 4} ${yLow}h8 M${x} ${yLow}V${yHigh} M${x - 4} ${yHigh}h8`, class: "whisker" });
    }
    const name = point.reference ? "Reference" : point.arch;
    const selectable = Boolean(point.model_id);
    const dot = chart.add("circle", {
      cx: x, cy: y, r: point.reference ? 8 : 6,
      class: `scatter-dot ${point.reference ? "reference-dot" : point.passes ? "passing-dot" : ""}`,
      ...(selectable ? {
        role: "button", tabindex: 0, "aria-pressed": "false", "data-model-point": point.model_id,
        "aria-label": `${name}, ${number(point.param_count)} parameters, mean score ${meanSD(point.mean_score, sd)}`,
      } : {}),
    });
    dot.append(svgElement("title", {}, `${name} · ${number(point.param_count)} params · ${meanSD(point.mean_score, sd)}`));
    if (selectable) {
      dot.addEventListener("click", () => onChoose(point.model_id));
      dot.addEventListener("keydown", event => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          onChoose(point.model_id);
        }
      });
    }
    return [point.model_id, dot];
  });
  return id => dots.forEach(([value, dot]) => {
    if (value) dot.setAttribute("aria-pressed", String(value === id));
  });
}

export function pruningChart(container, cuts) {
  const before = available(cuts.map((cut, i) => [i + 1, cut.before_mean]));
  const after = available(cuts.map((cut, i) => [i + 1, cut.after_mean]));
  if (!before.length && !after.length) {
    container.textContent = "Validation scores are unavailable.";
    return () => {};
  }
  const chart = plot(container, {
    xMin: .75,
    xMax: cuts.length + .25,
    yMax: roundedTop(Math.max(...[...before, ...after].map(([, value]) => value))),
    xLabel: "Pruning stage",
    yLabel: "Mean food",
    label: "Validation score before and after fine-tuning at each cut",
    xFormat: value => Number.isInteger(value) ? value : "",
  });
  cuts.forEach((_, index) => chart.add("text", {
    x: chart.x(index + 1), y: 233, "text-anchor": "middle", class: "axis-text",
  }, index + 1));
  line(chart, before, "plot-before");
  line(chart, after);
  const marks = [before, after].flatMap((series, group) => series.map(([index, value]) => [index,
    chart.add("circle", { cx: chart.x(index), cy: chart.y(value), r: 4, class: group ? "plot-dot" : "plot-before-dot" }),
  ]));
  return index => marks.forEach(([stage, mark]) => mark.setAttribute("r", stage === index + 1 ? 7 : 4));
}

export function drawNetwork(canvas, { widths, removed, newest, progress, cut, stage }) {
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  ctx.fillStyle = "#182823";
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = "#e9f0de";
  ctx.font = "bold 21px system-ui";
  ctx.fillText(stage ? `Stage ${stage}  ·  ${cut.arch}` : "Original network", 24, 34);
  const scores = cut ? `Validation before ${meanSD(cut.before_mean, cut.before_sd)}    After fine-tuning ${meanSD(cut.after_mean, cut.after_sd)}` : "All original neurons are active";
  ctx.fillStyle = "#b6d2c0";
  ctx.font = "14px ui-monospace, monospace";
  ctx.fillText(scores, 24, height - 20, width - 48);
  const layerWidth = (width - 48) / widths.length;
  widths.forEach((count, layer) => {
    const x = 24 + layer * layerWidth;
    const columns = Math.min(8, Math.max(1, count));
    const rows = Math.ceil(count / columns);
    const dx = Math.min(40, (layerWidth - 20) / columns);
    const dy = Math.min(30, 198 / Math.max(1, rows));
    ctx.fillStyle = "#b6d2c0";
    ctx.font = "14px system-ui";
    ctx.fillText(`Hidden layer ${layer + 1}  ·  ${count - removed[layer].size} / ${count} active`, x, 70, layerWidth - 12);
    for (let id = 0; id < count; id++) {
      const cx = x + 12 + (id % columns) * dx;
      const cy = 100 + Math.floor(id / columns) * dy;
      const isNew = newest[layer].has(id);
      ctx.globalAlpha = isNew ? 1 - .77 * progress : removed[layer].has(id) ? .23 : 1;
      ctx.fillStyle = isNew ? "#ff986f" : "#c4e88c";
      ctx.beginPath();
      ctx.arc(cx, cy, Math.min(11, dy / 2 - 1 > 1 ? dy / 2 - 1 : 1), 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#182823";
      ctx.font = "9px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText(id, cx, cy + 3);
      ctx.textAlign = "left";
      ctx.globalAlpha = 1;
    }
  });
}

export const signed = value => Number.isFinite(value) && value > 0 ? `+${score(value)}` : score(value);
