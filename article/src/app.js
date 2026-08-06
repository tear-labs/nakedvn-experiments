const NS = "http://www.w3.org/2000/svg";
const COLORS = {
  ink: "#0A0008", muted: "#6d6763", faint: "#97918b", line: "#ddd7d0",
  vn: "#00D4E8", sigreg: "#FF5A5A",
};
const CLASS_NAMES = ["airplane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"];
const CLASS_COLORS = ["#5d2b68", "#00D4E8", "#f2b84b", "#FF5A5A", "#4f76d3", "#34a76f", "#d95eaa", "#9b7ad1", "#de8a36", "#61727d"];
const FOCUS = new Set([3, 5, 7]);
/* Wide charts (900-unit viewBox) shrink ~2.5× on phones; scale their text up.
   FS is sampled once per page life; crossing the breakpoint reloads so every
   chart redraws at the correct scale. */
const NARROW = window.matchMedia("(max-width: 700px)");
const FS = NARROW.matches ? 1.65 : 1;
const fs = (size) => size * FS;
NARROW.addEventListener("change", () => window.location.reload());

function svgEl(name, attrs = {}) {
  const node = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}

function text(svg, content, attrs = {}) {
  const node = svgEl("text", {fill: COLORS.muted, "font-size": 12, ...attrs});
  node.textContent = content;
  svg.append(node);
  return node;
}

function pressed(buttons, selected, field) {
  buttons.forEach((button) => {
    const on = button.dataset[field] === String(selected);
    button.classList.toggle("active", on);
    button.setAttribute("aria-pressed", String(on));
  });
}

function extent(values) {
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const pad = Math.max((hi - lo) * 0.08, 0.001);
  return [lo - pad, hi + pad];
}

function scale(value, domain, range) {
  return range[0] + (value - domain[0]) / (domain[1] - domain[0]) * (range[1] - range[0]);
}

function armColor(arm) {
  return arm === "VN" ? COLORS.vn : COLORS.sigreg;
}

/* Pixel idiom: brand hues are light, so every mark rides an ink outline. */
function armPath(svg, d, color, width) {
  svg.append(svgEl("path", {d, fill: "none", stroke: COLORS.ink, "stroke-width": width + 2.6, "stroke-linecap": "round", "stroke-linejoin": "round"}));
  svg.append(svgEl("path", {d, fill: "none", stroke: color, "stroke-width": width, "stroke-linecap": "round", "stroke-linejoin": "round"}));
}

function armDot(svg, cx, cy, r, color) {
  svg.append(svgEl("circle", {cx, cy, r, fill: color, stroke: COLORS.ink, "stroke-width": 1.6}));
}

function seriesLabel(svg, content, x, y, color, anchor = "start", scale = 1) {
  const label = text(svg, content, {x, y, fill: COLORS.ink, "font-weight": 700, "font-size": 12 * scale, "text-anchor": anchor});
  const width = content.length * 7.6 * scale + 6;
  const box = 8 * scale;
  const sx = anchor === "end" ? x - width - 12 - box : x - 6 - box;
  svg.append(svgEl("rect", {x: sx, y: y - box, width: box, height: box, fill: color, stroke: COLORS.ink, "stroke-width": 1.6}));
  return label;
}

/* ---- figure 2: interactive toy spectrum ---- */
function spectrumDemo() {
  const svg = document.querySelector("#spectrum");
  const slider = document.querySelector("#spread");
  const output = document.querySelector("#spread-value");
  let timer = null;

  function draw() {
    const spread = Number(slider.value) / 100;
    output.value = `${slider.value}%`;
    svg.replaceChildren();
    const center = [184, 202];
    const panelX = 390;
    svg.append(svgEl("circle", {cx: center[0], cy: center[1], r: 112, fill: "none", stroke: COLORS.line}));
    svg.append(svgEl("circle", {cx: center[0], cy: center[1], r: 3, fill: COLORS.ink}));

    const eigen = [];
    for (let i = 0; i < 9; i += 1) {
      const base = i === 0 ? 0.88 : 0.12 / 8;
      const flat = 1 / 9;
      eigen.push(base * (1 - spread) + flat * spread);
      const collapsed = -0.22 + i * 0.055;
      const broad = (i / 9) * Math.PI * 2 + 0.15;
      const angle = collapsed * (1 - spread) + broad * spread;
      const x = center[0] + Math.cos(angle) * 92;
      const y = center[1] + Math.sin(angle) * 92;
      armPath(svg, `M${center[0]},${center[1]} L${x},${y}`, COLORS.vn, 3);
      armDot(svg, x, y, 5, COLORS.vn);
    }
    const entropy = -eigen.reduce((sum, value) => sum + value * Math.log(value), 0);
    const effectiveRank = Math.exp(entropy);
    eigen.forEach((value, i) => {
      const y = 70 + i * 29;
      svg.append(svgEl("rect", {x: panelX, y, width: 220, height: 13, fill: "#e7e2db"}));
      svg.append(svgEl("rect", {x: panelX, y, width: value / .9 * 220, height: 13, fill: i === 0 ? COLORS.sigreg : COLORS.vn, stroke: COLORS.ink, "stroke-width": 1.4}));
    });
    text(svg, "Eigenvalues", {x: panelX, y: 40, fill: COLORS.ink, "font-size": fs(13), "font-weight": 700});
    text(svg, `effective rank  ${effectiveRank.toFixed(1)} / 9`, {x: 660, y: 365, fill: COLORS.ink, "font-size": fs(16), "font-weight": 700, "text-anchor": "end"});
    text(svg, "normalized embeddings", {x: center[0], y: 356, "font-size": fs(12), "text-anchor": "middle"});
  }

  slider.addEventListener("input", () => {
    if (timer) window.clearInterval(timer);
    draw();
  });
  draw();
  if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    let direction = -1;
    timer = window.setInterval(() => {
      let value = Number(slider.value) + direction * 2;
      if (value <= 8 || value >= 100) direction *= -1;
      slider.value = String(Math.max(8, Math.min(100, value)));
      draw();
    }, 70);
  }
}

/* ---- figure 3: learning curves ---- */
function drawCurve(svg, curves, metric) {
  svg.replaceChildren();
  const width = 900, height = 430, box = {left: 64 * FS, right: 25, top: 30, bottom: 58 * FS};
  const all = Object.values(curves).flat();
  const xd = extent(all.map((row) => row.epoch));
  const yd = extent(all.map((row) => row[metric]));
  const X = (v) => scale(v, xd, [box.left, width - box.right]);
  const Y = (v) => scale(v, yd, [height - box.bottom, box.top]);
  for (let i = 0; i <= 4; i += 1) {
    const value = yd[0] + (yd[1] - yd[0]) * i / 4;
    const y = Y(value);
    svg.append(svgEl("line", {x1: box.left, y1: y, x2: width - box.right, y2: y, stroke: COLORS.line}));
    text(svg, `${(value * 100).toFixed(0)}%`, {x: box.left - 10, y: y + 4, "text-anchor": "end", "font-size": fs(12)});
  }
  [1, 20, 40, 60, 80, 100, 120].forEach((epoch) => {
    text(svg, String(epoch), {x: X(epoch), y: height - box.bottom + 22 * FS, "text-anchor": "middle", "font-size": fs(12)});
  });
  for (const [arm, rows] of Object.entries(curves)) {
    const color = armColor(arm);
    const d = rows.map((row, index) => `${index ? "L" : "M"}${X(row.epoch)},${Y(row[metric])}`).join(" ");
    armPath(svg, d, color, arm === "VN" ? 3.5 : 2.5);
    rows.forEach((row) => armDot(svg, X(row.epoch), Y(row[metric]), 4, color));
    const last = rows[rows.length - 1];
    seriesLabel(svg, arm, X(last.epoch) - 4, Y(last[metric]) + (arm === "VN" ? -16 : 26) * FS, color, "end", FS);
  }
  text(svg, "PRETRAINING EPOCH", {x: (box.left + width - box.right) / 2, y: height - 8, "text-anchor": "middle", "font-size": fs(11)});
}

function curveControls(data) {
  const buttons = [...document.querySelectorAll("[data-curve]")];
  const svg = document.querySelector("#curve-chart");
  buttons.forEach((button) => button.addEventListener("click", () => {
    pressed(buttons, button.dataset.curve, "curve");
    drawCurve(svg, data.curves, button.dataset.curve);
  }));
  drawCurve(svg, data.curves, "ridge");
}

/* ---- figure 4: paired speedups ---- */
function speedupRows(speedups) {
  const keys = [];
  const byKey = new Map();
  for (const row of speedups) {
    const key = `${row.metric}|${row.threshold}`;
    if (!byKey.has(key)) {
      byKey.set(key, []);
      keys.push(key);
    }
    byKey.get(key).push(row);
  }
  keys.sort((a, b) => {
    const [ma, ta] = a.split("|");
    const [mb, tb] = b.split("|");
    if (ma !== mb) return ma === "ridge" ? -1 : 1;
    return Number(ta) - Number(tb);
  });
  return keys.map((key) => {
    const [metric, threshold] = key.split("|");
    const label = `${metric === "ridge" ? "Ridge" : "kNN"} ≥ ${(Number(threshold) * 100).toFixed(0)}%`;
    return {label, rows: byKey.get(key)};
  });
}

function drawSpeedups(svg, speedups, measure) {
  svg.replaceChildren();
  const width = 900, height = 380, box = {left: 130 * FS, right: 40, top: 34, bottom: 52 * FS};
  const groups = speedupRows(speedups);
  const xd = [0.6, 6.6];
  const X = (v) => scale(v, xd, [box.left, width - box.right]);
  const rowH = (height - box.top - box.bottom) / groups.length;
  [1, 2, 3, 4, 5, 6].forEach((value) => {
    const x = X(value);
    svg.append(svgEl("line", {
      x1: x, y1: box.top, x2: x, y2: height - box.bottom,
      stroke: value === 1 ? COLORS.faint : COLORS.line,
      "stroke-dasharray": value === 1 ? "4 4" : "none",
    }));
    text(svg, `${value}×`, {x, y: height - box.bottom + 22 * FS, "text-anchor": "middle", "font-size": fs(12)});
  });
  text(svg, "same speed", {x: X(1), y: box.top - 10, "text-anchor": "middle", "font-size": fs(11)});
  groups.forEach((group, index) => {
    const y = box.top + rowH * (index + 0.5);
    if (index) {
      svg.append(svgEl("line", {x1: box.left, y1: y - rowH / 2, x2: width - box.right, y2: y - rowH / 2, stroke: COLORS.line, opacity: .6}));
    }
    text(svg, group.label, {x: box.left - 14, y: y + 4, "text-anchor": "end", fill: COLORS.ink, "font-size": fs(13)});
    group.rows.forEach((row) => {
      const jitter = (row.seed - 1) * 6;
      armDot(svg, X(row[measure === "epochs" ? "epochs" : "gpu"]), y + jitter, 6, COLORS.vn);
    });
  });
  const caption = measure === "epochs" ? "SPEEDUP IN EPOCHS, VN OVER SIGREG" : "SPEEDUP IN GPU SECONDS, VN OVER SIGREG";
  text(svg, caption, {x: (box.left + width - box.right) / 2, y: height - 8, "text-anchor": "middle", "font-size": fs(11)});
}

function speedupControls(data) {
  const buttons = [...document.querySelectorAll("[data-measure]")];
  const svg = document.querySelector("#speedup-chart");
  buttons.forEach((button) => button.addEventListener("click", () => {
    pressed(buttons, button.dataset.measure, "measure");
    drawSpeedups(svg, data.speedups, button.dataset.measure);
  }));
  drawSpeedups(svg, data.speedups, "epochs");
}

/* ---- figure 5: accuracy vs GPU time ---- */
function drawPareto(svg, pareto, metric) {
  svg.replaceChildren();
  const width = 900, height = 430, box = {left: 64 * FS, right: 30, top: 30, bottom: 62 * FS};
  const all = Object.values(pareto).flat();
  const xd = [Math.log10(50), Math.log10(9000)];
  const yd = extent(all.map((row) => row[metric]));
  const X = (v) => scale(Math.log10(v), xd, [box.left, width - box.right]);
  const Y = (v) => scale(v, yd, [height - box.bottom, box.top]);
  for (let i = 0; i <= 4; i += 1) {
    const value = yd[0] + (yd[1] - yd[0]) * i / 4;
    const y = Y(value);
    svg.append(svgEl("line", {x1: box.left, y1: y, x2: width - box.right, y2: y, stroke: COLORS.line}));
    text(svg, `${(value * 100).toFixed(0)}%`, {x: box.left - 10, y: y + 4, "text-anchor": "end", "font-size": fs(12)});
  }
  [100, 300, 1000, 3000].forEach((seconds) => {
    const x = X(seconds);
    svg.append(svgEl("line", {x1: x, y1: height - box.bottom, x2: x, y2: height - box.bottom + 6, stroke: COLORS.faint}));
    text(svg, seconds.toLocaleString("en-US"), {x, y: height - box.bottom + 24 * FS, "text-anchor": "middle", "font-size": fs(12)});
  });
  const sigregFinal = pareto.SIGReg[pareto.SIGReg.length - 1];
  const reference = sigregFinal[metric];
  svg.append(svgEl("line", {
    x1: box.left, y1: Y(reference), x2: width - box.right, y2: Y(reference),
    stroke: COLORS.sigreg, "stroke-dasharray": "5 5", opacity: .55,
  }));
  const crossing = pareto.VN.find((row) => row[metric] >= reference);
  if (crossing) {
    const ratio = sigregFinal.gpu_seconds / crossing.gpu_seconds;
    const note = FS > 1
      ? `${ratio.toFixed(1)}× less GPU time to match`
      : `VN matches SIGReg's final accuracy with ${ratio.toFixed(1)}× less GPU time`;
    text(svg, note, {x: box.left + 8, y: Y(reference) - 10, fill: COLORS.ink, "font-size": fs(12.5)});
    svg.append(svgEl("circle", {cx: X(crossing.gpu_seconds), cy: Y(crossing[metric]), r: 8, fill: "none", stroke: COLORS.ink, "stroke-width": 1.5}));
  }
  for (const [arm, rows] of Object.entries(pareto)) {
    const color = armColor(arm);
    const d = rows.map((row, index) => `${index ? "L" : "M"}${X(row.gpu_seconds)},${Y(row[metric])}`).join(" ");
    armPath(svg, d, color, arm === "VN" ? 3.5 : 2.5);
    rows.forEach((row) => armDot(svg, X(row.gpu_seconds), Y(row[metric]), 4, color));
    const last = rows[rows.length - 1];
    seriesLabel(svg, arm, X(last.gpu_seconds) - 2, Y(last[metric]) + (arm === "VN" ? -16 : 26) * FS, color, "end", FS);
  }
  text(svg, "CUMULATIVE GPU SECONDS (LOG SCALE)", {x: (box.left + width - box.right) / 2, y: height - 8, "text-anchor": "middle", "font-size": fs(11)});
}

function paretoControls(data) {
  const buttons = [...document.querySelectorAll("[data-pareto]")];
  const svg = document.querySelector("#pareto-chart");
  buttons.forEach((button) => button.addEventListener("click", () => {
    pressed(buttons, button.dataset.pareto, "pareto");
    drawPareto(svg, data.pareto, button.dataset.pareto === "ridge" ? "ridge" : "knn");
  }));
  drawPareto(svg, data.pareto, "ridge");
}

/* ---- figure 6: final readouts ---- */
function resultControls(data) {
  const buttons = [...document.querySelectorAll("[data-model]")];
  const target = document.querySelector("#result-bars");
  function draw(model) {
    target.replaceChildren();
    const metrics = data.image_results[model];
    const maximum = Math.max(...Object.values(metrics).flatMap((pair) => Object.values(pair)));
    for (const [label, pair] of Object.entries(metrics)) {
      const row = document.createElement("div");
      row.className = "bar-row";
      const heading = document.createElement("div");
      heading.className = "bar-label";
      heading.textContent = label;
      const bars = document.createElement("div");
      bars.className = "bar-pair";
      for (const arm of ["VN", "SIGReg"]) {
        const bar = document.createElement("div");
        bar.className = `bar ${arm.toLowerCase()}`;
        bar.style.width = `${Math.max(15, pair[arm] / maximum * 100)}%`;
        bar.textContent = `${arm} ${(pair[arm] * 100).toFixed(1)}`;
        bars.append(bar);
      }
      row.append(heading, bars);
      target.append(row);
    }
  }
  buttons.forEach((button) => button.addEventListener("click", () => {
    pressed(buttons, button.dataset.model, "model");
    draw(button.dataset.model);
  }));
  draw("ResNet-18");
}

/* ---- figure 7: measured PCA ---- */
function drawPca(svg, points, view) {
  svg.replaceChildren();
  const shown = view === "focus" ? points.filter((point) => FOCUS.has(point.label)) : points;
  const xd = extent(points.map((point) => point.x));
  const yd = extent(points.map((point) => point.y));
  const X = (v) => scale(v, xd, [28, 492]);
  const Y = (v) => scale(v, yd, [412, 20]);
  svg.append(svgEl("line", {x1: 28, y1: Y(0), x2: 492, y2: Y(0), stroke: COLORS.line}));
  svg.append(svgEl("line", {x1: X(0), y1: 20, x2: X(0), y2: 412, stroke: COLORS.line}));
  shown.forEach((point) => svg.append(svgEl("circle", {
    cx: X(point.x), cy: Y(point.y), r: view === "focus" ? 3.3 : 2.5,
    fill: CLASS_COLORS[point.label], opacity: view === "focus" ? .68 : .55,
  })));
}

function geometryControls(data) {
  const seedButtons = [...document.querySelectorAll("[data-seed]")];
  const viewButtons = [...document.querySelectorAll("[data-view]")];
  const sig = document.querySelector("#pca-sigreg");
  const vn = document.querySelector("#pca-vn");
  const legend = document.querySelector("#class-legend");
  let seed = "0", view = "focus";
  function draw() {
    drawPca(sig, data.geometry.points.SIGReg[seed], view);
    drawPca(vn, data.geometry.points.VN[seed], view);
    legend.replaceChildren();
    CLASS_NAMES.forEach((name, label) => {
      if (view === "focus" && !FOCUS.has(label)) return;
      const item = document.createElement("span");
      item.className = "legend-item";
      const dot = document.createElement("i");
      dot.className = "legend-dot";
      dot.style.background = CLASS_COLORS[label];
      item.append(dot, name);
      legend.append(item);
    });
  }
  seedButtons.forEach((button) => button.addEventListener("click", () => {
    seed = button.dataset.seed;
    pressed(seedButtons, seed, "seed");
    draw();
  }));
  viewButtons.forEach((button) => button.addEventListener("click", () => {
    view = button.dataset.view;
    pressed(viewButtons, view, "view");
    draw();
  }));
  draw();
}

/* ---- figure 8a: projector eigenspectrum ---- */
function decadeLabel(svg, exponent, x, y) {
  const label = svgEl("text", {x, y, fill: COLORS.muted, "font-size": 12, "text-anchor": "end"});
  const base = document.createTextNode("10");
  const sup = svgEl("tspan", {"baseline-shift": "super", "font-size": 9});
  sup.textContent = String(exponent);
  label.append(base, sup);
  svg.append(label);
}

function drawEigenspectrum(svg, spectra) {
  svg.replaceChildren();
  const width = 460, height = 380, box = {left: 56, right: 14, top: 40, bottom: 52};
  const xd = [1, 512];
  const yd = [-8, -1];
  const X = (v) => scale(v, xd, [box.left, width - box.right]);
  const Y = (v) => scale(v, yd, [height - box.bottom, box.top]);
  for (let exponent = -8; exponent <= -1; exponent += 1) {
    const y = Y(exponent);
    svg.append(svgEl("line", {x1: box.left, y1: y, x2: width - box.right, y2: y, stroke: COLORS.line}));
    decadeLabel(svg, exponent, box.left - 6, y + 4);
  }
  [1, 128, 256, 384, 512].forEach((rank) => {
    text(svg, String(rank), {x: X(rank), y: height - box.bottom + 22, "text-anchor": "middle"});
  });
  for (const [arm, values] of Object.entries(spectra.eigenvalues)) {
    const color = armColor(arm);
    const d = values.map((value, index) =>
      `${index ? "L" : "M"}${X(index + 1).toFixed(1)},${Y(Math.log10(value)).toFixed(1)}`
    ).join(" ");
    armPath(svg, d, color, 2.5);
    const rank = spectra.audit[arm].eff_rank;
    const labelY = arm === "VN" ? Y(Math.log10(values[256])) - 14 : Y(Math.log10(values[256])) + 48;
    seriesLabel(svg, `${arm} · eff. rank ${Math.round(rank)} / 512`, X(96), labelY, color, "start");
  }
  text(svg, "(a) projector eigenspectrum", {x: box.left, y: 20, fill: COLORS.ink, "font-size": 13, "font-weight": 700});
  text(svg, "EIGENVALUE RANK", {x: (box.left + width - box.right) / 2, y: height - 12, "text-anchor": "middle", "font-size": 11});
}

/* ---- figure 8b: backbone effective rank ---- */
function drawRankTrajectory(svg, curves, mode) {
  svg.replaceChildren();
  const width = 460, height = 380, box = {left: 56, right: 14, top: 40, bottom: 52};
  const xd = [1, 120];
  const yd = [0, 200];
  const X = (v) => scale(v, xd, [box.left, width - box.right]);
  const Y = (v) => scale(v, yd, [height - box.bottom, box.top]);
  for (let value = 0; value <= 200; value += 50) {
    const y = Y(value);
    svg.append(svgEl("line", {x1: box.left, y1: y, x2: width - box.right, y2: y, stroke: COLORS.line}));
    text(svg, String(value), {x: box.left - 6, y: y + 4, "text-anchor": "end"});
  }
  [1, 30, 60, 90, 120].forEach((epoch) => {
    text(svg, String(epoch), {x: X(epoch), y: height - box.bottom + 22, "text-anchor": "middle"});
  });
  for (const [arm, rows] of Object.entries(curves)) {
    const color = armColor(arm);
    const d = rows.map((row, index) => `${index ? "L" : "M"}${X(row.epoch)},${Y(row[mode])}`).join(" ");
    armPath(svg, d, color, 2.5);
    rows.forEach((row) => armDot(svg, X(row.epoch), Y(row[mode]), 3.5, color));
    const last = rows[rows.length - 1];
    seriesLabel(svg, `${arm} ${Math.round(last[mode])}`, X(last.epoch) - 4, Y(last[mode]) - 12, color, "end");
  }
  text(svg, "(b) backbone effective rank", {x: box.left, y: 20, fill: COLORS.ink, "font-size": 13, "font-weight": 700});
  text(svg, "PRETRAINING EPOCH", {x: (box.left + width - box.right) / 2, y: height - 12, "text-anchor": "middle", "font-size": 11});
}

function spectraControls(data) {
  drawEigenspectrum(document.querySelector("#eigenspectrum-chart"), data.spectra);
  const buttons = [...document.querySelectorAll("[data-rank]")];
  const svg = document.querySelector("#rank-chart");
  buttons.forEach((button) => button.addEventListener("click", () => {
    pressed(buttons, button.dataset.rank, "rank");
    drawRankTrajectory(svg, data.curves, button.dataset.rank);
  }));
  drawRankTrajectory(svg, data.curves, "eff_rank");
}

/* ---- figure 9: naked (no-MLP) ablation ---- */
function nakedBars(data) {
  const target = document.querySelector("#naked-bars");
  const arms = [["with MLP", "MLP", "vn"], ["naked", "Naked", "naked"]];
  const values = Object.values(data.projector.MLP).concat(Object.values(data.projector.Naked));
  const maximum = Math.max(...values);
  for (const label of Object.keys(data.projector.MLP)) {
    const row = document.createElement("div");
    row.className = "bar-row";
    const heading = document.createElement("div");
    heading.className = "bar-label";
    heading.textContent = label;
    const bars = document.createElement("div");
    bars.className = "bar-pair";
    for (const [name, key, cls] of arms) {
      const bar = document.createElement("div");
      bar.className = `bar ${cls}`;
      const value = data.projector[key][label];
      bar.style.width = `${Math.max(15, value / maximum * 100)}%`;
      bar.textContent = `${name} ${(value * 100).toFixed(1)}`;
      bars.append(bar);
    }
    row.append(heading, bars);
    target.append(row);
  }
}

/* ---- figure 10: ImageNet-100 time to frozen quality ---- */
function drawScaleChart(svg, exp31) {
  svg.replaceChildren();
  const width = 900, height = 470;
  const box = {left: 150 * FS, right: 118, top: 42, bottom: 54 * FS};
  const rows = exp31.tta;
  const maximum = Math.max(
    ...rows.flatMap((row) => Object.values(row.arms).map((arm) => arm.lower_bound_gpu_hours)),
  );
  const xd = [0, maximum * 1.06];
  const X = (v) => scale(v, xd, [box.left, width - box.right]);

  /* Hatching marks a right-censored bar: the arm never crossed, so the bar
     length is a lower bound, not a measurement. */
  const defs = svgEl("defs");
  for (const [name, color] of [["vn", COLORS.vn], ["sigreg", COLORS.sigreg]]) {
    const pattern = svgEl("pattern", {
      id: `hatch-${name}`, width: 8, height: 8,
      patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)",
    });
    pattern.append(svgEl("rect", {width: 8, height: 8, fill: COLORS.paper || "#F3F1EE"}));
    pattern.append(svgEl("rect", {width: 4, height: 8, fill: color}));
    defs.append(pattern);
  }
  svg.append(defs);

  const ticks = [0, 3, 6, 9, 12].filter((value) => value <= xd[1]);
  ticks.forEach((value) => {
    const x = X(value);
    svg.append(svgEl("line", {
      x1: x, y1: box.top, x2: x, y2: height - box.bottom,
      stroke: value === 0 ? COLORS.ink : COLORS.line,
    }));
    text(svg, `${value} h`, {x, y: height - box.bottom + 22 * FS, "text-anchor": "middle", "font-size": fs(12)});
  });

  const groupH = (height - box.top - box.bottom) / rows.length;
  const barH = Math.min(13, groupH / 2 - 4);
  rows.forEach((row, index) => {
    const top = box.top + groupH * index;
    if (index) {
      svg.append(svgEl("line", {
        x1: box.left, y1: top, x2: width - box.right, y2: top,
        stroke: COLORS.line, opacity: .6,
      }));
    }
    const metric = row.metric === "ridge" ? "Ridge" : "kNN";
    text(svg, `${metric} \u2265 ${Math.round(row.threshold * 100)}%`, {
      x: box.left - 14, y: top + groupH / 2 + 4,
      "text-anchor": "end", fill: COLORS.ink, "font-size": fs(13),
    });
    /* When neither arm crossed, the bar lengths are the two training budgets,
       not crossing times \u2014 drawing them invites a comparison that the data
       does not support. Show the null result as a rule instead. */
    if (!row.arms.VN.fully_crossed && !row.arms.SIGReg.fully_crossed) {
      const mid = top + groupH / 2;
      svg.append(svgEl("line", {
        x1: box.left, y1: mid, x2: width - box.right, y2: mid,
        stroke: COLORS.faint, "stroke-dasharray": "5 5",
      }));
      text(svg, `neither arm crossed within the ${exp31.epochs}-epoch budget`, {
        x: (box.left + width - box.right) / 2, y: mid - 7,
        "text-anchor": "middle", "font-size": fs(11),
      });
      return;
    }
    ["VN", "SIGReg"].forEach((arm, order) => {
      const result = row.arms[arm];
      const value = result.lower_bound_gpu_hours;
      const censored = !result.fully_crossed;
      const y = top + groupH / 2 - barH - 2 + order * (barH + 4);
      const w = Math.max(2, X(value) - X(0));
      svg.append(svgEl("rect", {
        x: X(0), y, width: w, height: barH,
        fill: censored ? `url(#hatch-${arm === "VN" ? "vn" : "sigreg"})` : armColor(arm),
        stroke: COLORS.ink, "stroke-width": 1.6,
      }));
      if (censored) {
        /* Open chevron past the bar end: the true value lies further right. */
        const tip = X(0) + w;
        armPath(svg, `M${tip + 5},${y + barH / 2 - 4} L${tip + 11},${y + barH / 2} L${tip + 5},${y + barH / 2 + 4}`, armColor(arm), 1.8);
      }
      const label = censored
        ? `\u2265${value.toFixed(1)} h \u00b7 ${result.crossed}/${result.n}`
        : `${value.toFixed(1)} h`;
      text(svg, label, {
        x: X(0) + w + (censored ? 18 : 8), y: y + barH - 2,
        fill: COLORS.ink, "font-size": fs(11), "font-weight": censored ? 400 : 700,
      });
    });
  });

  seriesLabel(svg, "VN", box.left + 18, box.top - 16, COLORS.vn, "start", FS);
  seriesLabel(svg, "SIGReg", box.left + 108, box.top - 16, COLORS.sigreg, "start", FS);
  text(svg, "hatched = never crossed (lower bound)", {
    x: width - box.right, y: box.top - 16, "text-anchor": "end", "font-size": fs(11),
  });
  text(svg, "GPU-HOURS TO THRESHOLD, MEAN OF THREE SEEDS \u00b7 LOWER IS BETTER", {
    x: (box.left + width - box.right) / 2, y: height - 8,
    "text-anchor": "middle", "font-size": fs(11),
  });
}

function scaleChart(data) {
  const svg = document.querySelector("#in100-chart");
  if (!svg || !data.exp31) return;
  drawScaleChart(svg, data.exp31);
}

/* ---- table 1: other domains ---- */
function modalities(data) {
  const body = document.querySelector("#modality-rows");
  data.modalities.forEach((row) => {
    const tr = document.createElement("tr");
    const values = [
      row.domain, row.readout,
      row.main.VN, row.main.SIGReg,
      row.knn.VN, row.knn.SIGReg,
    ];
    values.forEach((value, index) => {
      const td = document.createElement("td");
      td.textContent = index < 2 ? value : (Number(value) * 100).toFixed(1);
      if (index === 2 && row.main.VN > row.main.SIGReg) td.className = "best";
      if (index === 3 && row.main.SIGReg > row.main.VN) td.className = "best";
      if (index === 4 && row.knn.VN > row.knn.SIGReg) td.className = "best";
      if (index === 5 && row.knn.SIGReg > row.knn.VN) td.className = "best";
      tr.append(td);
    });
    body.append(tr);
  });
}

function provenance(data) {
  const target = document.querySelector("#provenance");
  data.provenance.forEach((source) => {
    const row = document.createElement("code");
    row.textContent = `${source.path} · ${source.sha256.slice(0, 12)}`;
    target.append(row);
  });
}

function renderMath() {
  if (typeof katex === "undefined") return;
  document.querySelectorAll("[data-tex]").forEach((el) => {
    katex.render(el.dataset.tex, el, {
      displayMode: el.classList.contains("equation"),
      throwOnError: false,
    });
  });
}

async function main() {
  renderMath();
  let data = window.__RESULTS__;
  if (!data) {
    const response = await fetch("data/results.json");
    if (!response.ok) throw new Error(`results fetch failed: ${response.status}`);
    data = await response.json();
  }
  spectrumDemo();
  curveControls(data);
  speedupControls(data);
  paretoControls(data);
  resultControls(data);
  geometryControls(data);
  spectraControls(data);
  nakedBars(data);
  scaleChart(data);
  modalities(data);
  provenance(data);
}

main().catch((error) => {
  document.body.dataset.error = "true";
  console.error(error);
});
