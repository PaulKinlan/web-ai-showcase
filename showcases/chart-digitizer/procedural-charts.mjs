// First-party zero-person procedural high-DPI Canvas chart renderer for
// /showcases/chart-digitizer/ (Wave 31 Signature Showcase #59).
//
// Strictly uses rgb(...) color syntax (zero raw hex literals) and renders high-contrast
// editorial charts (bar, grouped bar, multi-series line, and donut) onto any 2D canvas
// context. Never exports ground truth into the extraction path: Stage 1 PP-OCRv5 + pixel
// geometry probing and Stage 2 Qwen3.5-0.8B VLM read the rendered canvas pixels directly.

export const CHART_WIDTH = 860;
export const CHART_HEIGHT = 560;

const PAPER_BG = "rgb(255 255 255)";
const INK_PRIMARY = "rgb(25 24 22)";
const INK_MUTED = "rgb(87 83 78)";
const AXIS_STROKE = "rgb(48 45 42)";
const GRID_STROKE = "rgb(226 221 211)";

const C_INDIGO = "rgb(63 53 232)";
const C_TEAL = "rgb(19 122 99)";
const C_AMBER = "rgb(196 104 16)";
const C_CRIMSON = "rgb(176 46 82)";
const C_COBALT = "rgb(24 114 176)";

export const CHART_PRESETS = Object.freeze([
  Object.freeze({
    id: "cloud-latency",
    label: "Cloud Latency",
    category: "Bar · ms",
    title: "Quarterly Cloud Latency (ms)",
    subtitle: "Global Edge API p95 Response Time",
    chartType: "bar",
    unit: "ms",
    yTicks: Object.freeze([0, 40, 80, 120, 160]),
    categories: Object.freeze(["Q1", "Q2", "Q3", "Q4"]),
    series: Object.freeze([
      Object.freeze({
        name: "p95 Latency",
        color: C_INDIGO,
        values: Object.freeze([144, 116, 92, 68]),
      }),
    ]),
  }),
  Object.freeze({
    id: "gpu-wasm-throughput",
    label: "GPU vs WASM",
    category: "Grouped · tok/s",
    title: "GPU vs WASM Throughput (tok/s)",
    subtitle: "Decode Speed by Runtime",
    chartType: "grouped-bar",
    unit: "tok/s",
    yTicks: Object.freeze([0, 25, 50, 75, 100]),
    categories: Object.freeze(["Qwen", "Gemma", "Llama", "SmolLM"]),
    series: Object.freeze([
      Object.freeze({
        name: "WebGPU",
        color: C_INDIGO,
        values: Object.freeze([64, 52, 46, 86]),
      }),
      Object.freeze({
        name: "CPU WASM",
        color: C_TEAL,
        values: Object.freeze([18, 14, 12, 28]),
      }),
    ]),
  }),
  Object.freeze({
    id: "carbon-grid-line",
    label: "Carbon Grid",
    category: "Line · g/kWh",
    title: "Carbon Grid Intensity (g/kWh)",
    subtitle: "Bi-Monthly Regional Emissions",
    chartType: "line",
    unit: "g/kWh",
    yTicks: Object.freeze([0, 50, 100, 150, 200]),
    categories: Object.freeze(["Jan", "Mar", "May", "Jul", "Sep", "Nov"]),
    series: Object.freeze([
      Object.freeze({
        name: "Solar Grid",
        color: C_AMBER,
        values: Object.freeze([168, 134, 96, 72, 108, 152]),
      }),
      Object.freeze({
        name: "Wind Grid",
        color: C_COBALT,
        values: Object.freeze([118, 102, 136, 154, 94, 78]),
      }),
    ]),
  }),
  Object.freeze({
    id: "market-share-donut",
    label: "Runtime Share",
    category: "Donut · %",
    title: "Edge AI Runtime Share (%)",
    subtitle: "Client-Side Inference Workload Distribution",
    chartType: "donut",
    unit: "%",
    yTicks: Object.freeze([]),
    categories: Object.freeze(["WebGPU", "CPU WASM", "WebNN", "Native"]),
    series: Object.freeze([
      Object.freeze({
        name: "Share",
        color: C_INDIGO,
        sliceColors: Object.freeze([C_INDIGO, C_TEAL, C_AMBER, C_CRIMSON]),
        values: Object.freeze([38, 29, 20, 13]),
      }),
    ]),
  }),
]);

export function getChartPreset(id) {
  return CHART_PRESETS.find((p) => p.id === id) || CHART_PRESETS[0];
}

function drawPaperFrame(ctx, w, h, preset) {
  ctx.save();
  ctx.fillStyle = PAPER_BG;
  ctx.fillRect(0, 0, w, h);

  // Crisp subtle editorial border
  ctx.strokeStyle = GRID_STROKE;
  ctx.lineWidth = 2;
  ctx.strokeRect(1, 1, w - 2, h - 2);

  // Chart Title
  ctx.fillStyle = INK_PRIMARY;
  ctx.font = '700 24px "Avenir Next", "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(preset.title, 48, 46);

  // Subtitle (rendered only when no top legend shares the header band)
  if (preset.chartType === "bar" || preset.chartType === "donut") {
    ctx.fillStyle = INK_MUTED;
    ctx.font = '500 15px "Avenir Next", "Segoe UI", system-ui, sans-serif';
    ctx.fillText(preset.subtitle, 48, 72);
  }
  ctx.restore();
}

function drawTopLegend(ctx, series, startX, y) {
  ctx.save();
  ctx.font = '600 17px "Avenir Next", "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  let cursorX = startX;
  for (const s of series) {
    ctx.fillStyle = s.color;
    ctx.fillRect(cursorX, y - 7, 18, 14);
    ctx.fillStyle = INK_PRIMARY;
    ctx.fillText(s.name, cursorX + 34, y);
    cursorX += 228;
  }
  ctx.restore();
}

function drawCartesianAxes(ctx, plot, yTicks) {
  const yMin = yTicks[0];
  const yMax = yTicks[yTicks.length - 1];
  const span = Math.max(1e-6, yMax - yMin);

  ctx.save();
  ctx.font = '600 17px "Avenir Next", "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  for (const tick of yTicks) {
    const ratio = (tick - yMin) / span;
    const y = Math.round(plot.bottom - ratio * (plot.bottom - plot.top));
    ctx.strokeStyle = tick === yMin ? AXIS_STROKE : GRID_STROKE;
    ctx.lineWidth = tick === yMin ? 2.5 : 1.5;
    ctx.beginPath();
    ctx.moveTo(plot.left, y);
    ctx.lineTo(plot.right, y);
    ctx.stroke();

    ctx.fillStyle = INK_PRIMARY;
    ctx.fillText(String(tick), plot.left - 18, y);
  }

  // Left vertical Y-axis spine
  ctx.strokeStyle = AXIS_STROKE;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(plot.left, plot.top);
  ctx.lineTo(plot.left, plot.bottom);
  ctx.stroke();
  ctx.restore();
}

function drawBarPreset(ctx, preset, w, h) {
  const sx = w / CHART_WIDTH;
  const sy = h / CHART_HEIGHT;
  ctx.save();
  ctx.scale(sx, sy);

  drawPaperFrame(ctx, CHART_WIDTH, CHART_HEIGHT, preset);
  const plot = { left: 106, top: 112, right: 806, bottom: 468 };
  drawCartesianAxes(ctx, plot, preset.yTicks);

  const yMin = preset.yTicks[0];
  const yMax = preset.yTicks[preset.yTicks.length - 1];
  const plotH = plot.bottom - plot.top;
  const plotW = plot.right - plot.left;
  const cats = preset.categories;
  const s = preset.series[0];
  const step = plotW / cats.length;
  const barW = Math.round(step * 0.48);

  ctx.font = '600 17px "Avenir Next", "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "top";

  for (let i = 0; i < cats.length; i++) {
    const cx = plot.left + step * (i + 0.5);
    const val = s.values[i];
    const barH = Math.round(((val - yMin) / (yMax - yMin)) * plotH);
    const x0 = Math.round(cx - barW / 2);
    const y0 = plot.bottom - barH;

    ctx.fillStyle = s.color;
    ctx.fillRect(x0, y0, barW, barH);

    ctx.fillStyle = INK_PRIMARY;
    ctx.fillText(cats[i], cx, plot.bottom + 18);
  }
  ctx.restore();
}

function drawGroupedBarPreset(ctx, preset, w, h) {
  const sx = w / CHART_WIDTH;
  const sy = h / CHART_HEIGHT;
  ctx.save();
  ctx.scale(sx, sy);

  drawPaperFrame(ctx, CHART_WIDTH, CHART_HEIGHT, preset);
  drawTopLegend(ctx, preset.series, 48, 78);

  const plot = { left: 106, top: 118, right: 806, bottom: 468 };
  drawCartesianAxes(ctx, plot, preset.yTicks);

  const yMin = preset.yTicks[0];
  const yMax = preset.yTicks[preset.yTicks.length - 1];
  const plotH = plot.bottom - plot.top;
  const plotW = plot.right - plot.left;
  const cats = preset.categories;
  const numSeries = preset.series.length;
  const step = plotW / cats.length;
  const barW = 46;
  const innerGap = 12;
  const groupW = numSeries * barW + (numSeries - 1) * innerGap;

  ctx.font = '600 17px "Avenir Next", "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "top";

  for (let i = 0; i < cats.length; i++) {
    const cx = plot.left + step * (i + 0.5);
    const groupStart = Math.round(cx - groupW / 2);

    for (let sIdx = 0; sIdx < numSeries; sIdx++) {
      const ser = preset.series[sIdx];
      const val = ser.values[i];
      const barH = Math.round(((val - yMin) / (yMax - yMin)) * plotH);
      const x0 = groupStart + sIdx * (barW + innerGap);
      const y0 = plot.bottom - barH;

      ctx.fillStyle = ser.color;
      ctx.fillRect(x0, y0, barW, barH);
    }

    ctx.fillStyle = INK_PRIMARY;
    ctx.fillText(cats[i], cx, plot.bottom + 18);
  }
  ctx.restore();
}

function drawLinePreset(ctx, preset, w, h) {
  const sx = w / CHART_WIDTH;
  const sy = h / CHART_HEIGHT;
  ctx.save();
  ctx.scale(sx, sy);

  drawPaperFrame(ctx, CHART_WIDTH, CHART_HEIGHT, preset);
  drawTopLegend(ctx, preset.series, 48, 78);

  const plot = { left: 106, top: 118, right: 806, bottom: 468 };
  drawCartesianAxes(ctx, plot, preset.yTicks);

  const yMin = preset.yTicks[0];
  const yMax = preset.yTicks[preset.yTicks.length - 1];
  const plotH = plot.bottom - plot.top;
  const plotW = plot.right - plot.left;
  const cats = preset.categories;
  const padX = 48;
  const innerW = plotW - padX * 2;
  const xAt = (idx) => plot.left + padX + (cats.length > 1 ? (idx / (cats.length - 1)) * innerW : innerW / 2);
  const yAt = (val) => plot.bottom - ((val - yMin) / (yMax - yMin)) * plotH;

  // Draw crisp lines + circular markers per series
  for (const ser of preset.series) {
    ctx.strokeStyle = ser.color;
    ctx.lineWidth = 4.5;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    for (let i = 0; i < cats.length; i++) {
      const px = xAt(i);
      const py = yAt(ser.values[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    for (let i = 0; i < cats.length; i++) {
      const px = xAt(i);
      const py = yAt(ser.values[i]);
      ctx.beginPath();
      ctx.arc(px, py, 8.5, 0, Math.PI * 2);
      ctx.fillStyle = PAPER_BG;
      ctx.fill();
      ctx.beginPath();
      ctx.arc(px, py, 6.5, 0, Math.PI * 2);
      ctx.fillStyle = ser.color;
      ctx.fill();
    }
  }

  // Category labels along X axis
  ctx.fillStyle = INK_PRIMARY;
  ctx.font = '600 17px "Avenir Next", "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let i = 0; i < cats.length; i++) {
    ctx.fillText(cats[i], xAt(i), plot.bottom + 18);
  }
  ctx.restore();
}

function drawDonutPreset(ctx, preset, w, h) {
  const sx = w / CHART_WIDTH;
  const sy = h / CHART_HEIGHT;
  ctx.save();
  ctx.scale(sx, sy);

  drawPaperFrame(ctx, CHART_WIDTH, CHART_HEIGHT, preset);

  const cx = 286;
  const cy = 324;
  const rOuter = 166;
  const rInner = 88;
  const ser = preset.series[0];
  const values = ser.values;
  const sliceColors = ser.sliceColors;
  const total = values.reduce((a, b) => a + b, 0) || 100;

  let startAngle = -Math.PI / 2;
  for (let i = 0; i < values.length; i++) {
    const sweep = (values[i] / total) * Math.PI * 2;
    const endAngle = startAngle + sweep;

    ctx.beginPath();
    ctx.arc(cx, cy, rOuter, startAngle, endAngle, false);
    ctx.arc(cx, cy, rInner, endAngle, startAngle, true);
    ctx.closePath();
    ctx.fillStyle = sliceColors[i % sliceColors.length];
    ctx.fill();

    ctx.strokeStyle = PAPER_BG;
    ctx.lineWidth = 2.5;
    ctx.stroke();

    startAngle = endAngle;
  }

  // Center hole readout (neutral ink)
  ctx.fillStyle = INK_PRIMARY;
  ctx.font = '700 24px "SF Mono", Menlo, ui-monospace, monospace';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("100%", cx, cy - 10);
  ctx.fillStyle = INK_MUTED;
  ctx.font = '600 14px "Avenir Next", "Segoe UI", system-ui, sans-serif';
  ctx.fillText("Local Share", cx, cy + 16);

  // Right-side legend with crisp 22x22 chromatic swatches + category labels
  const legendX = 534;
  const startY = 216;
  const rowGap = 68;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";

  for (let i = 0; i < preset.categories.length; i++) {
    const rowY = startY + i * rowGap;
    ctx.fillStyle = sliceColors[i % sliceColors.length];
    ctx.fillRect(legendX, rowY - 11, 22, 22);

    ctx.fillStyle = INK_PRIMARY;
    ctx.font = '600 18px "Avenir Next", "Segoe UI", system-ui, sans-serif';
    ctx.fillText(preset.categories[i], legendX + 34, rowY);
  }

  ctx.restore();
}

export function renderChartPreset(ctx, presetId, w = CHART_WIDTH, h = CHART_HEIGHT) {
  const preset = getChartPreset(presetId);
  if (preset.chartType === "grouped-bar") {
    drawGroupedBarPreset(ctx, preset, w, h);
  } else if (preset.chartType === "line") {
    drawLinePreset(ctx, preset, w, h);
  } else if (preset.chartType === "donut") {
    drawDonutPreset(ctx, preset, w, h);
  } else {
    drawBarPreset(ctx, preset, w, h);
  }
  return preset;
}
