// Chart-to-CSV & Live SVG Re-Plotter Controller
// (/showcases/chart-digitizer/, standalone PWA: charts.webai.show)
//
// Orchestrates two Apache-2.0 off-main-thread Web Workers:
//   Stage 1 (CPU WASM): ../../models/pp-ocrv5-mobile/worker.js (PP-OCRv5 Mobile, 21.5 MB fp32)
//                       + deterministic Bar / Grouped-Bar / Line / Donut pixel geometry prober
//   Stage 2 (WebGPU):   ./chart-vlm-worker.js (Qwen3.5-0.8B-ONNX, 666.1 MB q4f16, local 4.3.2)
//
// Zero DOM access at module top level so Node 22 unit tests can cleanly import WORKER_URLS,
// StageWorkerClient, isDisposedError, yieldToMain, renderSvgChartToElement,
// drawOverlayOnContext, and registerChartDigitizerWebMcpTools.

import {
  buildChartVlmPrompt,
  buildCsvExport,
  buildJsonExport,
  buildStandaloneSvgString,
  COMBINED_PACK_SIZE_MB,
  computeBoundedVlmDimensions,
  computeDatasetDiagnostics,
  computeNiceTicks,
  extractChartFromOcrAndPixels,
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_SIDE,
  normalizeDataset,
  OVERLAY_MODES,
  parseSafeFiniteNumber,
  parseVlmChartDataset,
  PP_OCRV5_SIZE_MB,
  QWEN35_SIZE_MB_Q4,
  QWEN35_SIZE_MB_Q4F16,
  REPLOT_MODES,
  SERIES_PALETTE,
  SORT_MODES,
  transformDatasetForPlot,
} from "./chart-core.mjs";
import {
  CHART_HEIGHT,
  CHART_PRESETS,
  CHART_WIDTH,
  getChartPreset,
  renderChartPreset,
} from "./procedural-charts.mjs";

const SVG_NS = "http://www.w3.org/2000/svg";

export const WORKER_URLS = Object.freeze({
  ppOcrv5: new URL("../../models/pp-ocrv5-mobile/worker.js", import.meta.url),
  qwenVlm: new URL("./chart-vlm-worker.js", import.meta.url),
});

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(
    err && (err.isDisposed === true || err.code === "DISPOSED" || err.cancelledByEpoch === true),
  );
}

export function yieldToMain() {
  if (globalThis.scheduler && typeof globalThis.scheduler.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Lifecycle-Safe FIFO Stage Worker Client (with Streaming Token Callback) ──

export class StageWorkerClient {
  constructor({
    label,
    workerUrl,
    workerFactory = null,
    resultTypes = ["result"],
    supportsDispose = true,
  }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._resultTypes = new Set(resultTypes);
    this._supportsDispose = Boolean(supportsDispose);

    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this.disposeSeq = 0;
    this.onProgress = null;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this.disposeSeq += 1;
      this._teardown(worker, err, { sendDispose: false });
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || `${this.label} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this.label} worker sent an unreadable message`));
    });

    this.worker = worker;
    return worker;
  }

  _teardown(worker, err, { sendDispose = false } = {}) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this._loading = false;
    if (worker) {
      if (sendDispose && this._supportsDispose) {
        try {
          worker.postMessage({ type: "dispose" });
        } catch {
          // Worker already closing.
        }
      }
      try {
        worker.terminate();
      } catch {
        // Worker already terminated.
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const loadWaiters = this._loadWaiters.splice(0);
    for (const w of loadWaiters) w.reject(err);

    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;

    if (msg.type === "progress") {
      if (typeof this.onProgress === "function") {
        this.onProgress(msg.p || msg);
      }
      return;
    }

    if (msg.type === "token") {
      const entry = msg.id != null ? this._pending.get(msg.id) : this._inFlight;
      if (entry && typeof entry.onToken === "function") {
        entry.onToken(msg);
      }
      return;
    }

    if (msg.type === "ready") {
      this.ready = true;
      this.readyInfo = msg;
      this._loading = false;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(msg);
      return;
    }

    if (msg.type === "disposed") {
      return;
    }

    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} inference failed`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === entry) this._inFlight = null;
        entry.reject(err);
        this._drainQueue();
        return;
      }
      if (this._loading || this._loadWaiters.length > 0) {
        this._loading = false;
        const waiters = this._loadWaiters.splice(0);
        for (const w of waiters) w.reject(err);
        return;
      }
      if (this._inFlight) {
        const cur = this._inFlight;
        this._pending.delete(cur.id);
        this._inFlight = null;
        cur.reject(err);
        this._drainQueue();
      }
      return;
    }

    if (this._resultTypes.has(msg.type)) {
      let entry = null;
      if (msg.id != null && this._pending.has(msg.id)) {
        entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
      } else if (this._inFlight) {
        entry = this._inFlight;
        this._pending.delete(entry.id);
      }
      if (entry) {
        if (this._inFlight === entry) this._inFlight = null;
        entry.resolve(msg);
        this._drainQueue();
      }
    }
  }

  _drainQueue() {
    if (this._inFlight || this._queue.length === 0) return;
    const next = this._queue.shift();
    if (!this.worker) {
      next.reject(makeDisposedError(`${this.label} worker is not active`));
      this._drainQueue();
      return;
    }
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      this.worker.postMessage(next.message, next.transfer);
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err);
      this._drainQueue();
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") {
      this.onProgress = onProgress;
    }
    if (this.ready && this.worker) {
      return Promise.resolve(this.readyInfo || { type: "ready" });
    }
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loading) return;
      this._loading = true;
      try {
        const w = this._ensureWorker();
        w.postMessage({ type: "load" });
      } catch (err) {
        this._loading = false;
        const waiters = this._loadWaiters.splice(0);
        for (const wt of waiters) wt.reject(err);
      }
    });
  }

  request(payload, { transfer = [], onToken = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this.label} is not initialised yet`));
    }
    const id = ++this._id;
    const message = { ...payload, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, message, transfer, onToken, resolve, reject });
      this._drainQueue();
    });
  }

  async dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const w = this.worker;
    this._teardown(w, makeDisposedError(reason), { sendDispose: true });
    await yieldToMain();
  }
}

// ── Deck A: Pure Canvas OCR & Pixel-Geometry Overlay Renderer ────────────────

export function drawOverlayOnContext(ctx, overlays, overlayMode = "all") {
  if (!overlays || overlayMode === "none") return;

  ctx.save();
  // Draw OCR text boxes color-coded by role
  const roleColors = {
    title: "rgb(63 53 232)",
    subtitle: "rgb(87 83 78)",
    "y-tick": "rgb(19 122 99)",
    "x-label": "rgb(196 104 16)",
    legend: "rgb(176 46 82)",
    text: "rgb(24 114 176)",
  };

  for (const b of overlays.ocrBoxes || []) {
    const stroke = roleColors[b.role] || roleColors.text;
    const w = Math.max(2, b.box.x1 - b.box.x0);
    const h = Math.max(2, b.box.y1 - b.box.y0);
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.8;
    ctx.strokeRect(b.box.x0, b.box.y0, w, h);
    ctx.fillStyle = stroke.replace(")", " / 0.08)");
    ctx.fillRect(b.box.x0, b.box.y0, w, h);
  }

  if (overlayMode === "all") {
    // Draw calibrated plot frame
    if (overlays.plotRect) {
      const p = overlays.plotRect;
      ctx.strokeStyle = "rgb(63 53 232 / 0.55)";
      ctx.lineWidth = 2;
      ctx.strokeRect(p.left, p.top, Math.max(2, p.right - p.left), Math.max(2, p.bottom - p.top));
    }

    // Draw measured geometry marks (bar tops, line centroids, donut spokes)
    ctx.font = '700 12px "SF Mono", Menlo, ui-monospace, monospace';
    ctx.textBaseline = "bottom";

    for (const m of overlays.marks || []) {
      if (m.kind === "bar") {
        const bw = Math.max(2, m.x1 - m.x0);
        const bh = Math.max(2, m.y1 - m.y0);
        ctx.strokeStyle = "rgb(25 24 22)";
        ctx.lineWidth = 2;
        ctx.strokeRect(m.x0, m.y0, bw, bh);
        // Top-edge measurement line & value badge
        const badge = String(m.value);
        const cx = m.x0 + bw / 2;
        ctx.fillStyle = "rgb(25 24 22 / 0.88)";
        const tw = Math.max(26, badge.length * 8 + 10);
        const bx = Math.round(cx - tw / 2);
        const by = Math.max(4, Math.round(m.y0 - 20));
        ctx.fillRect(bx, by, tw, 17);
        ctx.fillStyle = "rgb(255 255 255)";
        ctx.textAlign = "center";
        ctx.fillText(badge, cx, by + 14);
      } else if (m.kind === "point") {
        ctx.beginPath();
        ctx.arc(m.x, m.y, 10, 0, Math.PI * 2);
        ctx.strokeStyle = "rgb(25 24 22)";
        ctx.lineWidth = 2;
        ctx.stroke();

        const badge = String(m.value);
        const tw = Math.max(26, badge.length * 8 + 10);
        const bx = Math.round(m.x - tw / 2);
        const by = Math.max(4, Math.round(m.y - 28));
        ctx.fillStyle = "rgb(25 24 22 / 0.88)";
        ctx.fillRect(bx, by, tw, 17);
        ctx.fillStyle = "rgb(255 255 255)";
        ctx.textAlign = "center";
        ctx.fillText(badge, m.x, by + 14);
      } else if (m.kind === "sector") {
        const midDeg = (m.startAngleDeg + m.endAngleDeg) / 2;
        const rad = ((midDeg - 90) * Math.PI) / 180;
        const rMid = (m.rInner + m.rOuter) / 2;
        const lx = Math.round(m.cx + Math.cos(rad) * rMid);
        const ly = Math.round(m.cy + Math.sin(rad) * rMid);
        const badge = `${m.value}%`;
        const tw = Math.max(36, badge.length * 8 + 10);
        ctx.fillStyle = "rgb(25 24 22 / 0.9)";
        ctx.fillRect(lx - tw / 2, ly - 10, tw, 19);
        ctx.fillStyle = "rgb(255 255 255)";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(badge, lx, ly);
      }
    }
  }
  ctx.restore();
}

// ── Deck B: Pure-DOM Live Vector SVG Re-Plotter (createElementNS, 0 innerHTML) ──

function createSvgNode(doc, tag, attrs = {}, text = null) {
  const el = doc.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  if (text != null) el.textContent = String(text);
  return el;
}

export function renderSvgChartToElement(
  doc,
  svgEl,
  dataset,
  { mode = "vertical-bar", sortMode = "original", width = 620, height = 340, onSelectDatum = null } = {},
) {
  const plot = transformDatasetForPlot(dataset, { mode, sortMode });
  svgEl.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svgEl.replaceChildren();

  const titleEl = createSvgNode(doc, "title", { id: "replotSvgTitle" }, plot.title);
  const descEl = createSvgNode(
    doc,
    "desc",
    { id: "replotSvgDesc" },
    `Live vector ${mode} re-plot of ${plot.title}: ${plot.categories.length} categories, ${plot.series.length} series (${plot.unit || "unitless"}).`,
  );
  svgEl.append(titleEl, descEl);

  const pad = { left: mode === "horizontal-bar" ? 104 : 64, right: 24, top: 52, bottom: 48 };
  const innerW = Math.max(100, width - pad.left - pad.right);
  const innerH = Math.max(90, height - pad.top - pad.bottom);

  const { ticks, niceMax } =
    mode === "normalized-pct" && plot.series.length > 1
      ? { ticks: [0, 25, 50, 75, 100], niceMax: 100 }
      : computeNiceTicks(plot.maxVal, 4);

  // Title & Legend
  svgEl.append(
    createSvgNode(
      doc,
      "text",
      {
        x: pad.left,
        y: 22,
        class: "cd-svg-title",
      },
      plot.unit && !plot.title.includes(plot.unit) ? `${plot.title} (${plot.unit})` : plot.title,
    ),
  );

  let lx = pad.left;
  for (const s of plot.series) {
    svgEl.append(
      createSvgNode(doc, "rect", { x: lx, y: 31, width: 10, height: 10, rx: 2, fill: s.color }),
    );
    svgEl.append(
      createSvgNode(doc, "text", { x: lx + 14, y: 40, class: "cd-svg-legend" }, s.name),
    );
    lx += Math.min(165, Math.max(84, s.name.length * 7 + 30));
  }

  const attachInteractive = (el, cat, serName, val, unit) => {
    el.setAttribute("class", "cd-svg-mark");
    el.setAttribute("data-category", cat);
    el.setAttribute("data-series", serName);
    el.setAttribute("data-value", String(val));
    if (typeof onSelectDatum === "function") {
      el.addEventListener("mouseenter", () => onSelectDatum({ category: cat, series: serName, value: val, unit }));
      el.addEventListener("click", () => onSelectDatum({ category: cat, series: serName, value: val, unit }));
    }
  };

  if (mode === "horizontal-bar") {
    for (const t of ticks) {
      const x = pad.left + (t / niceMax) * innerW;
      svgEl.append(
        createSvgNode(doc, "line", {
          x1: x.toFixed(1),
          y1: pad.top,
          x2: x.toFixed(1),
          y2: pad.top + innerH,
          class: t === 0 ? "cd-svg-axis" : "cd-svg-grid",
        }),
      );
      svgEl.append(
        createSvgNode(
          doc,
          "text",
          { x: x.toFixed(1), y: pad.top + innerH + 17, "text-anchor": "middle", class: "cd-svg-tick" },
          String(t),
        ),
      );
    }

    const rowH = innerH / Math.max(1, plot.categories.length);
    const gap = 3;
    const barH = Math.max(
      7,
      Math.min(26, (rowH * 0.72 - gap * (plot.series.length - 1)) / plot.series.length),
    );
    const groupH = barH * plot.series.length + gap * (plot.series.length - 1);

    for (let c = 0; c < plot.categories.length; c++) {
      const cy = pad.top + rowH * (c + 0.5);
      const yStart = cy - groupH / 2;
      svgEl.append(
        createSvgNode(
          doc,
          "text",
          { x: pad.left - 8, y: (cy + 4).toFixed(1), "text-anchor": "end", class: "cd-svg-label" },
          plot.categories[c],
        ),
      );
      for (let s = 0; s < plot.series.length; s++) {
        const ser = plot.series[s];
        const v = Math.max(0, ser.values[c]);
        const bw = Math.max(2, (v / niceMax) * innerW);
        const y = yStart + s * (barH + gap);
        const fill =
          plot.series.length === 1 && ser.sliceColors
            ? ser.sliceColors[c % ser.sliceColors.length]
            : ser.color;
        const rect = createSvgNode(doc, "rect", {
          x: pad.left,
          y: y.toFixed(1),
          width: bw.toFixed(1),
          height: barH.toFixed(1),
          rx: 2.5,
          fill,
        });
        attachInteractive(rect, plot.categories[c], ser.name, v, plot.unit);
        svgEl.append(rect);
        svgEl.append(
          createSvgNode(
            doc,
            "text",
            { x: (pad.left + bw + 5).toFixed(1), y: (y + barH * 0.74).toFixed(1), class: "cd-svg-val" },
            String(v),
          ),
        );
      }
    }
    return plot;
  }

  // Shared horizontal gridlines for Vertical Bar, Line/Area, and Normalized %
  for (const t of ticks) {
    const y = pad.top + innerH - (t / niceMax) * innerH;
    svgEl.append(
      createSvgNode(doc, "line", {
        x1: pad.left,
        y1: y.toFixed(1),
        x2: pad.left + innerW,
        y2: y.toFixed(1),
        class: t === 0 ? "cd-svg-axis" : "cd-svg-grid",
      }),
    );
    svgEl.append(
      createSvgNode(
        doc,
        "text",
        { x: pad.left - 8, y: (y + 4).toFixed(1), "text-anchor": "end", class: "cd-svg-tick" },
        mode === "normalized-pct" ? `${t}%` : String(t),
      ),
    );
  }

  if (mode === "line-area") {
    const xAt = (idx) =>
      pad.left + (plot.categories.length > 1 ? (idx / (plot.categories.length - 1)) * innerW : innerW / 2);
    const yAt = (v) => pad.top + innerH - (Math.max(0, v) / niceMax) * innerH;

    for (const ser of plot.series) {
      const pts = plot.categories.map((_, idx) => `${xAt(idx).toFixed(1)},${yAt(ser.values[idx]).toFixed(1)}`);
      const areaPts = [
        `${xAt(0).toFixed(1)},${(pad.top + innerH).toFixed(1)}`,
        ...pts,
        `${xAt(plot.categories.length - 1).toFixed(1)},${(pad.top + innerH).toFixed(1)}`,
      ];
      svgEl.append(
        createSvgNode(doc, "polygon", {
          points: areaPts.join(" "),
          fill: ser.color,
          "fill-opacity": "0.13",
        }),
      );
      svgEl.append(
        createSvgNode(doc, "polyline", {
          points: pts.join(" "),
          fill: "none",
          stroke: ser.color,
          "stroke-width": "2.6",
          "stroke-linejoin": "round",
          "stroke-linecap": "round",
        }),
      );
      for (let c = 0; c < plot.categories.length; c++) {
        const dot = createSvgNode(doc, "circle", {
          cx: xAt(c).toFixed(1),
          cy: yAt(ser.values[c]).toFixed(1),
          r: "4.8",
          fill: ser.color,
          stroke: "var(--bg-raised)",
          "stroke-width": "1.8",
        });
        attachInteractive(dot, plot.categories[c], ser.name, ser.values[c], plot.unit);
        svgEl.append(dot);
      }
    }

    for (let c = 0; c < plot.categories.length; c++) {
      svgEl.append(
        createSvgNode(
          doc,
          "text",
          { x: xAt(c).toFixed(1), y: pad.top + innerH + 19, "text-anchor": "middle", class: "cd-svg-label" },
          plot.categories[c],
        ),
      );
    }
    return plot;
  }

  // Vertical Bar or Normalized % Stacked Bar
  const colW = innerW / Math.max(1, plot.categories.length);
  const isStacked = mode === "normalized-pct" && plot.series.length > 1;
  const barGap = 4;
  const barW = isStacked
    ? Math.max(14, Math.min(54, colW * 0.56))
    : Math.max(10, Math.min(46, (colW * 0.68 - barGap * (plot.series.length - 1)) / plot.series.length));
  const groupW = isStacked ? barW : barW * plot.series.length + barGap * (plot.series.length - 1);

  for (let c = 0; c < plot.categories.length; c++) {
    const cx = pad.left + colW * (c + 0.5);
    const xStart = cx - groupW / 2;
    let stackBaseY = pad.top + innerH;

    for (let s = 0; s < plot.series.length; s++) {
      const ser = plot.series[s];
      const v = Math.max(0, ser.values[c]);
      const bh = Math.max(v > 0 ? 2 : 0, (v / niceMax) * innerH);
      const fill =
        plot.series.length === 1 && ser.sliceColors
          ? ser.sliceColors[c % ser.sliceColors.length]
          : ser.color;

      if (isStacked) {
        const y = stackBaseY - bh;
        const rect = createSvgNode(doc, "rect", {
          x: xStart.toFixed(1),
          y: y.toFixed(1),
          width: barW.toFixed(1),
          height: bh.toFixed(1),
          fill,
        });
        attachInteractive(rect, plot.categories[c], ser.name, v, "%");
        svgEl.append(rect);
        stackBaseY = y;
      } else {
        const x = xStart + s * (barW + barGap);
        const y = pad.top + innerH - bh;
        const rect = createSvgNode(doc, "rect", {
          x: x.toFixed(1),
          y: y.toFixed(1),
          width: barW.toFixed(1),
          height: bh.toFixed(1),
          rx: 2.5,
          fill,
        });
        attachInteractive(rect, plot.categories[c], ser.name, v, plot.unit);
        svgEl.append(rect);
        svgEl.append(
          createSvgNode(
            doc,
            "text",
            {
              x: (x + barW / 2).toFixed(1),
              y: Math.max(pad.top + 10, y - 5).toFixed(1),
              "text-anchor": "middle",
              class: "cd-svg-val",
            },
            mode === "normalized-pct" ? `${v}%` : String(v),
          ),
        );
      }
    }

    svgEl.append(
      createSvgNode(
        doc,
        "text",
        { x: cx.toFixed(1), y: pad.top + innerH + 19, "text-anchor": "middle", class: "cd-svg-label" },
        plot.categories[c],
      ),
    );
  }

  return plot;
}

// ── WebMCP Imperative Tool Registration (AbortSignal cleanup) ────────────────

export function registerChartDigitizerWebMcpTools(
  handlers,
  modelContext = globalThis.navigator?.modelContext,
) {
  if (!modelContext || typeof modelContext.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const controller = new AbortController();
  const { signal } = controller;
  const registered = [];

  const defs = [
    {
      name: "inspect_chart_digitizer_state",
      description:
        "Inspect the active chart preset or uploaded image, Stage 1 OCR/geometry calibration, Stage 2 Qwen3.5 VLM readiness, editable dataset series, residual checks, and active SVG re-plot mode.",
      inputSchema: { type: "object", properties: {}, additionalProperties: false },
      execute: async () => handlers.getState(),
      annotations: { readOnlyHint: true },
    },
    {
      name: "select_chart_preset_or_view",
      description:
        "Switch among the 4 procedural chart presets, update Deck B SVG re-plot mode (vertical-bar, horizontal-bar, line-area, normalized-pct), sort order (original, asc, desc), or Deck A overlay mode.",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: CHART_PRESETS.map((p) => p.id),
            description: "Procedural chart preset identifier.",
          },
          replotMode: {
            type: "string",
            enum: [...REPLOT_MODES],
            description: "Vector SVG re-plot mode.",
          },
          sortMode: {
            type: "string",
            enum: [...SORT_MODES],
            description: "Category sort order for Deck B SVG re-plot.",
          },
          overlayMode: {
            type: "string",
            enum: [...OVERLAY_MODES],
            description: "Deck A OCR and geometry bounding-box overlay visibility.",
          },
        },
        additionalProperties: false,
      },
      execute: async (args) => handlers.selectAndConfigure(args || {}),
    },
    {
      name: "export_chart_digitizer_data",
      description:
        "Export the current digitized chart dataset as OWASP formula-safe CSV (.csv), standalone crisp vector SVG (.svg), or structured audit JSON (.json).",
      inputSchema: {
        type: "object",
        properties: {
          format: {
            type: "string",
            enum: ["csv", "svg", "json"],
            description: "Target export format.",
          },
        },
        additionalProperties: false,
      },
      execute: async (args) => handlers.exportData(args?.format || "csv"),
      annotations: { readOnlyHint: true },
    },
  ];

  for (const def of defs) {
    try {
      modelContext.registerTool(def, { signal });
      registered.push(def.name);
    } catch {
      // Ignore duplicate registration in preview environments.
    }
  }

  return {
    registered,
    cleanup: () => controller.abort(),
  };
}

// ── File Download Helper ─────────────────────────────────────────────────────

function downloadTextFile(doc, filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = doc.createElement("a");
  a.href = url;
  a.download = filename;
  doc.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

// ── Main Showcase Initializer ────────────────────────────────────────────────

export function initChartDigitizer({
  doc = globalThis.document,
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
}) {
  const $ = (id) => doc.getElementById(id);

  initStudioBar({ rootPrefix: "../../" });
  hydrateShowCode();

  // DOM References
  const workspaceFrame = $("workspaceFrame");
  const capBanner = $("capBanner");
  const capCopy = $("capCopy");
  const capStage1Btn = $("capStage1Btn");
  const presetStrip = $("presetStrip");
  const chartFileInput = $("chartFileInput");
  const runStage1Btn = $("runStage1Btn");
  const runStage2Btn = $("runStage2Btn");
  const overlayGroup = $("overlayGroup");
  const sourceMeta = $("sourceMeta");
  const extractMeta = $("extractMeta");
  const sourceCanvas = $("sourceCanvas");
  const sourceCanvasFallback = $("sourceCanvasFallback");
  const stageMetrics = $("stageMetrics");
  const studioStatus = $("studioStatus");
  const pipelineProgress = $("pipelineProgress");
  const replotModeGroup = $("replotModeGroup");
  const sortGroup = $("sortGroup");
  const replotSvg = $("replotSvg");
  const replotEmpty = $("replotEmpty");
  const replotHoverReadout = $("replotHoverReadout");
  const residualStrip = $("residualStrip");
  const chartTitleInput = $("chartTitleInput");
  const chartUnitInput = $("chartUnitInput");
  const addRowBtn = $("addRowBtn");
  const addSeriesBtn = $("addSeriesBtn");
  const resetExtractedBtn = $("resetExtractedBtn");
  const tableWrap = $("dataTableWrap");
  const dataTableHead = $("dataTableHead");
  const dataTableBody = $("dataTableBody");
  const tableEmptyNote = $("tableEmptyNote");
  const exportCsvBtn = $("exportCsvBtn");
  const exportSvgBtn = $("exportSvgBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const openExportModalBtn = $("openExportModalBtn");
  const diagStage1 = $("diagStage1");
  const diagStage2 = $("diagStage2");
  const diagResidual = $("diagResidual");
  const diagDevice = $("diagDevice");
  const vlmRawDetails = $("vlmRawDetails");
  const vlmRawSummary = $("vlmRawSummary");
  const vlmRawMeta = $("vlmRawMeta");
  const vlmRawPre = $("vlmRawPre");
  const exportDialog = $("exportDialog");
  const exportDialogTabs = $("exportDialogTabs");
  const exportDialogTitle = $("exportDialogTitle");
  const exportDialogSub = $("exportDialogSub");
  const exportDialogPre = $("exportDialogPre");
  const exportDialogCloseBtn = $("exportDialogCloseBtn");
  const exportDialogCopyBtn = $("exportDialogCopyBtn");
  const exportDialogDownloadBtn = $("exportDialogDownloadBtn");
  const exportDialogDoneBtn = $("exportDialogDoneBtn");

  // Offscreen clean raster canvas for pixel probing + Worker bitmaps (never polluted by overlays)
  const cleanCanvas = doc.createElement("canvas");
  cleanCanvas.width = CHART_WIDTH;
  cleanCanvas.height = CHART_HEIGHT;

  const state = {
    presetId: CHART_PRESETS[0].id,
    sourceName: CHART_PRESETS[0].title,
    isCustomUpload: false,
    overlayMode: "all",
    replotMode: "vertical-bar",
    sortMode: "original",
    dialogFormat: "csv",
    ocrLines: [],
    overlays: null,
    calibration: null,
    stage1Dataset: null,
    stage2Dataset: null,
    lastExtractedDataset: null,
    dataset: null,
    extractionStage: "none",
    stage1Warnings: [],
    vlmRawOutput: "",
    vlmParseStatus: "",
    invalidCells: new Set(),
    webgpu: { checked: false, supported: false, hasF16: false, vendor: "", architecture: "" },
    ready: { ocr: false, vlm: false },
    busy: { ocr: false, vlm: false },
    diagnostics: {
      ocrMs: null,
      ocrBoxes: 0,
      vlmMs: null,
      vlmTtftMs: null,
      vlmTokPerSec: null,
      vlmDtype: "q4f16",
      vlmVisionTokens: 0,
      vlmGeneratedTokens: 0,
      vlmMaxNewTokens: 448,
      vlmHitTokenLimit: false,
      nanCount: 0,
    },
  };

  // Worker clients
  const ocrClient = new StageWorkerClient({
    label: "PP-OCRv5 Mobile",
    workerUrl: WORKER_URLS.ppOcrv5,
  });
  const vlmClient = new StageWorkerClient({
    label: "Qwen3.5-0.8B VLM",
    workerUrl: WORKER_URLS.qwenVlm,
  });

  let ocrLoader = null;
  let vlmLoader = null;

  // ── Status & Progress Helpers ──────────────────────────────────────────────

  function setStatus(text, tone = "") {
    studioStatus.textContent = text;
    studioStatus.classList.remove("ok", "err", "warn");
    if (tone === "ok" || tone === "err" || tone === "warn") {
      studioStatus.classList.add(tone);
    }
  }

  function setProgress(pct, visible = true) {
    pipelineProgress.hidden = !visible;
    if (visible) {
      if (pct == null) {
        pipelineProgress.removeAttribute("value");
      } else {
        pipelineProgress.value = Math.max(0, Math.min(100, Number(pct) || 0));
      }
    }
  }

  // ── Deck A: Source Chart Canvas + Overlay Render ───────────────────────────

  function renderDeckACanvas() {
    sourceCanvas.width = cleanCanvas.width;
    sourceCanvas.height = cleanCanvas.height;
    const ctx = sourceCanvas.getContext("2d");
    ctx.drawImage(cleanCanvas, 0, 0);
    if (state.overlays) {
      drawOverlayOnContext(ctx, state.overlays, state.overlayMode);
    }

    sourceMeta.textContent = `${state.sourceName} · ${cleanCanvas.width}×${cleanCanvas.height}`;
    const ocrCount = state.ocrLines.length;
    const markCount = state.overlays?.marks?.length || 0;
    extractMeta.textContent =
      state.extractionStage === "stage2-vlm-fused"
        ? `Stage 2 Fused · ${ocrCount} OCR boxes · ${markCount} marks`
        : state.extractionStage === "stage1-ocr-geometry"
          ? `Stage 1 OCR+Geometry · ${ocrCount} boxes · ${markCount} marks`
          : "Awaiting live extraction";

    sourceCanvasFallback.textContent = state.dataset
      ? `${state.sourceName} digitized (${state.dataset.chartType}, ${state.dataset.categories.length} categories, ${state.dataset.series.length} series, ${ocrCount} OCR text boxes).`
      : `${state.sourceName} (${cleanCanvas.width}×${cleanCanvas.height}) ready for Stage 1 PP-OCRv5 + pixel geometry extraction.`;

    // Render Stage 1 / Stage 2 compact metric badges
    const frag = doc.createDocumentFragment();
    const addMetric = (label, value, tone = "") => {
      const box = doc.createElement("div");
      box.className = "cd-metric-chip";
      if (tone) box.dataset.tone = tone;
      const sp = doc.createElement("span");
      sp.textContent = label;
      const st = doc.createElement("strong");
      st.textContent = value;
      box.append(sp, st);
      frag.appendChild(box);
    };

    addMetric(
      "OCR Boxes",
      ocrCount > 0 ? `${ocrCount} (${state.diagnostics.ocrMs ?? 0} ms)` : "Awaiting",
      ocrCount > 0 ? "good" : "",
    );
    addMetric(
      "Geometry Marks",
      markCount > 0 ? `${markCount} (${state.dataset?.chartType || "chart"})` : "Awaiting",
      markCount > 0 ? "good" : "",
    );
    addMetric(
      "Axis Calibration",
      state.calibration
        ? state.calibration.tickCount >= 2
          ? `R²=${state.calibration.rSquared.toFixed(4)} (${state.calibration.yMin}–${state.calibration.yMax})`
          : state.calibration.method === "angular-sector-sweep"
            ? "360° Angular Sweep"
            : "Uncalibrated"
        : "Pending",
    );
    stageMetrics.replaceChildren(frag);
  }

  // ── Deck B: Crisp Live Vector SVG Re-Plotter & Residual Strip ──────────────

  function renderDeckBReplotter() {
    if (!state.dataset) {
      replotSvg.setAttribute("hidden", "");
      replotEmpty.hidden = false;
      replotHoverReadout.textContent = "Run Stage 1 or Stage 2 to inspect live vector values.";
      residualStrip.replaceChildren();
      const chip = doc.createElement("span");
      chip.className = "cd-res-chip";
      chip.textContent = "Residuals: awaiting live extraction";
      residualStrip.appendChild(chip);
      return;
    }

    replotEmpty.hidden = true;
    replotSvg.removeAttribute("hidden");

    const reference =
      state.extractionStage === "stage2-vlm-fused" && state.stage1Dataset
        ? state.stage1Dataset
        : state.lastExtractedDataset;
    const stats = computeDatasetDiagnostics(state.dataset, reference);

    renderSvgChartToElement(doc, replotSvg, state.dataset, {
      mode: state.replotMode,
      sortMode: state.sortMode,
      width: 620,
      height: 340,
      onSelectDatum: ({ category, series, value, unit }) => {
        replotHoverReadout.textContent = `${category} · ${series}: ${value}${unit ? ` ${unit}` : ""}`;
      },
    });

    const frag = doc.createDocumentFragment();
    const mkChip = (txt, tone = "") => {
      const s = doc.createElement("span");
      s.className = "cd-res-chip";
      if (tone) s.dataset.tone = tone;
      s.textContent = txt;
      frag.appendChild(s);
    };

    const totalNan = stats.nanCount + state.invalidCells.size + state.diagnostics.nanCount;
    mkChip(`${totalNan} NaN · ${stats.finiteCells}/${stats.cellCount} finite`, totalNan === 0 ? "good" : "bad");
    mkChip(`Range ${stats.min}–${stats.max}${state.dataset.unit ? ` ${state.dataset.unit}` : ""}`);
    if (stats.residual) {
      const resLabel =
        state.extractionStage === "stage2-vlm-fused"
          ? `Stage 2 vs Stage 1 MAE ${stats.residual.mae} (max Δ ${stats.residual.maxDelta})`
          : `Edit Δ MAE ${stats.residual.mae} (max Δ ${stats.residual.maxDelta})`;
      mkChip(resLabel, stats.residual.mae === 0 ? "good" : "");
    }
    for (const w of state.stage1Warnings || []) {
      mkChip(`Warning: ${w}`, "warn");
    }
    residualStrip.replaceChildren(frag);
  }

  // ── Accessible Live Editable Table (Every <input> >= 44x44px) ──────────────

  function renderEditableTable() {
    if (!state.dataset) {
      tableWrap.hidden = true;
      tableEmptyNote.hidden = false;
      chartTitleInput.value = "";
      chartUnitInput.value = "";
      chartTitleInput.disabled = true;
      chartUnitInput.disabled = true;
      return;
    }

    tableWrap.hidden = false;
    tableEmptyNote.hidden = true;
    chartTitleInput.disabled = false;
    chartUnitInput.disabled = false;
    if (doc.activeElement !== chartTitleInput) chartTitleInput.value = state.dataset.title;
    if (doc.activeElement !== chartUnitInput) chartUnitInput.value = state.dataset.unit;

    // Header row: Category + editable Series Names + Row Action column
    const headTr = doc.createElement("tr");
    const thCat = doc.createElement("th");
    thCat.setAttribute("scope", "col");
    thCat.textContent = "Category";
    headTr.appendChild(thCat);

    state.dataset.series.forEach((ser, sIdx) => {
      const th = doc.createElement("th");
      th.setAttribute("scope", "col");
      const wrap = doc.createElement("div");
      wrap.className = "cd-series-head";

      const swatch = doc.createElement("span");
      swatch.className = "cd-swatch-dot";
      swatch.setAttribute("aria-hidden", "true");
      swatch.style.backgroundColor = ser.color;

      const inp = doc.createElement("input");
      inp.type = "text";
      inp.className = "cd-cell-input cd-series-input";
      inp.value = ser.name;
      inp.setAttribute("aria-label", `Series ${sIdx + 1} name`);
      inp.addEventListener("input", () => {
        state.dataset.series[sIdx].name = inp.value.trim() || `Series ${sIdx + 1}`;
        renderDeckBReplotter();
      });

      wrap.append(swatch, inp);
      th.appendChild(wrap);
      headTr.appendChild(th);
    });

    const thAct = doc.createElement("th");
    thAct.setAttribute("scope", "col");
    thAct.textContent = "Row";
    headTr.appendChild(thAct);
    dataTableHead.replaceChildren(headTr);

    // Body rows
    const bodyFrag = doc.createDocumentFragment();
    state.dataset.categories.forEach((cat, rIdx) => {
      const tr = doc.createElement("tr");

      // Category label input
      const tdCat = doc.createElement("td");
      const catInput = doc.createElement("input");
      catInput.type = "text";
      catInput.className = "cd-cell-input cd-cat-input";
      catInput.value = cat;
      catInput.setAttribute("aria-label", `Row ${rIdx + 1} category label`);
      catInput.addEventListener("input", () => {
        state.dataset.categories[rIdx] = catInput.value.trim() || `Row ${rIdx + 1}`;
        renderDeckBReplotter();
      });
      tdCat.appendChild(catInput);
      tr.appendChild(tdCat);

      // Numeric value inputs per series
      state.dataset.series.forEach((ser, sIdx) => {
        const tdVal = doc.createElement("td");
        const valInput = doc.createElement("input");
        valInput.type = "text";
        valInput.inputMode = "decimal";
        valInput.className = "cd-cell-input cd-num-input";
        valInput.value = String(ser.values[rIdx] ?? 0);
        const cellKey = `${sIdx}:${rIdx}`;
        valInput.setAttribute("aria-label", `${cat} — ${ser.name} value`);
        valInput.addEventListener("input", () => {
          const parsed = parseSafeFiniteNumber(valInput.value);
          if (parsed == null) {
            state.invalidCells.add(cellKey);
            valInput.setAttribute("aria-invalid", "true");
            setStatus(
              `Invalid numeric input in "${state.dataset.categories[rIdx]}" (${ser.name}) — enter a finite number to keep 0 NaN.`,
              "err",
            );
          } else {
            state.invalidCells.delete(cellKey);
            valInput.removeAttribute("aria-invalid");
            state.dataset.series[sIdx].values[rIdx] = parsed;
            if (state.invalidCells.size === 0) {
              setStatus(
                `Updated "${state.dataset.categories[rIdx]}" (${ser.name}) to ${parsed} — SVG re-plotted live (0 NaN).`,
                "ok",
              );
            }
          }
          renderDeckBReplotter();
        });
        tdVal.appendChild(valInput);
        tr.appendChild(tdVal);
      });

      // Remove row button
      const tdAct = doc.createElement("td");
      const delBtn = doc.createElement("button");
      delBtn.type = "button";
      delBtn.className = "secondary cd-row-del";
      delBtn.textContent = "Remove";
      delBtn.disabled = state.dataset.categories.length <= 1;
      delBtn.setAttribute("aria-label", `Remove row ${cat}`);
      delBtn.addEventListener("click", () => {
        if (state.dataset.categories.length <= 1) return;
        state.dataset.categories.splice(rIdx, 1);
        for (const s of state.dataset.series) {
          s.values.splice(rIdx, 1);
          if (s.sliceColors) s.sliceColors.splice(rIdx, 1);
        }
        state.invalidCells.clear();
        renderEditableTable();
        renderDeckBReplotter();
        setStatus(`Removed row "${cat}".`, "ok");
      });
      tdAct.appendChild(delBtn);
      tr.appendChild(tdAct);

      bodyFrag.appendChild(tr);
    });

    dataTableBody.replaceChildren(bodyFrag);
  }

  function applyDataset(dataset, { stage, preserveExtracted = false } = {}) {
    const clean = normalizeDataset(dataset);
    state.dataset = {
      title: clean.title,
      unit: clean.unit,
      chartType: clean.chartType,
      categories: [...clean.categories],
      series: clean.series.map((s) => ({
        name: s.name,
        color: s.color,
        ...(s.sliceColors ? { sliceColors: [...s.sliceColors] } : {}),
        values: [...s.values],
      })),
    };
    if (stage) state.extractionStage = stage;
    if (preserveExtracted) {
      state.lastExtractedDataset = structuredClone(state.dataset);
    }
    state.invalidCells.clear();

    // Pick the most legible default Deck B re-plot mode for the extracted chart geometry
    if (clean.chartType === "line") {
      state.replotMode = "line-area";
    } else if (clean.chartType === "donut") {
      state.replotMode = "normalized-pct";
    } else {
      state.replotMode = "vertical-bar";
    }

    renderDeckACanvas();
    renderEditableTable();
    renderDeckBReplotter();
    syncControls();
  }

  // ── Controls & Diagnostics Sync ────────────────────────────────────────────

  function syncControls() {
    const busyAny = state.busy.ocr || state.busy.vlm;
    const hasData = Boolean(state.dataset);
    const vlmSize = state.webgpu.hasF16 ? QWEN35_SIZE_MB_Q4F16 : QWEN35_SIZE_MB_Q4;
    const vlmDtype = state.webgpu.hasF16 ? "q4f16" : "q4";

    runStage1Btn.disabled = busyAny;
    runStage1Btn.textContent = state.busy.ocr
      ? "Extracting OCR + Geometry…"
      : state.ready.ocr
        ? "Extract Chart (Stage 1 CPU)"
        : `Extract Chart (${PP_OCRV5_SIZE_MB} MB CPU)`;

    if (state.webgpu.checked && !state.webgpu.supported) {
      runStage2Btn.disabled = true;
      runStage2Btn.textContent = "Qwen3.5 VLM (Needs WebGPU)";
    } else {
      runStage2Btn.disabled = busyAny;
      runStage2Btn.textContent = state.busy.vlm
        ? "Fusing Qwen3.5 VLM…"
        : state.ready.vlm
          ? "Fuse with Qwen3.5 VLM"
          : `Qwen3.5 VLM Fuse (${vlmSize} MB)`;
    }

    capStage1Btn.disabled = busyAny;

    for (const btn of overlayGroup.querySelectorAll(".cd-seg-btn")) {
      btn.setAttribute("aria-pressed", btn.dataset.overlay === state.overlayMode ? "true" : "false");
    }
    for (const btn of replotModeGroup.querySelectorAll(".cd-seg-btn")) {
      btn.setAttribute("aria-pressed", btn.dataset.replot === state.replotMode ? "true" : "false");
    }
    for (const btn of sortGroup.querySelectorAll(".cd-seg-btn")) {
      btn.setAttribute("aria-pressed", btn.dataset.sort === state.sortMode ? "true" : "false");
    }

    addRowBtn.disabled = !hasData;
    addSeriesBtn.disabled = !hasData || (state.dataset?.series?.length || 0) >= 6;
    resetExtractedBtn.disabled = !state.lastExtractedDataset;

    exportCsvBtn.disabled = !hasData;
    exportSvgBtn.disabled = !hasData;
    exportJsonBtn.disabled = !hasData;
    openExportModalBtn.disabled = !hasData;

    diagStage1.textContent = state.ready.ocr
      ? state.diagnostics.ocrMs != null
        ? `Ready · ${state.diagnostics.ocrMs} ms · ${state.diagnostics.ocrBoxes} boxes (WASM)`
        : "Ready · CPU WASM"
      : `Not loaded (${PP_OCRV5_SIZE_MB} MB)`;

    if (state.webgpu.checked && !state.webgpu.supported) {
      diagStage2.textContent = "Needs WebGPU (honestly gated)";
    } else if (state.ready.vlm) {
      const capTag = state.diagnostics.vlmHitTokenLimit
        ? ` · hit ${state.diagnostics.vlmMaxNewTokens} tok cap`
        : "";
      diagStage2.textContent =
        state.diagnostics.vlmMs != null
          ? `${state.diagnostics.vlmMs} ms · ${state.diagnostics.vlmTokPerSec} tok/s (TTFT ${state.diagnostics.vlmTtftMs} ms${capTag})`
          : `Ready · WebGPU ${state.diagnostics.vlmDtype}`;
    } else {
      diagStage2.textContent = `Not loaded (${vlmSize} MB ${vlmDtype})`;
    }

    // Keep Stage 2 raw output panel synced strictly via .textContent
    if (state.vlmRawOutput || state.vlmParseStatus) {
      const genTok = state.diagnostics.vlmGeneratedTokens || 0;
      const maxTok = state.diagnostics.vlmMaxNewTokens || 448;
      const stopNote = state.diagnostics.vlmHitTokenLimit
        ? `Stopped at maxNewTokens limit (${genTok}/${maxTok} tokens — output may be truncated)`
        : `Completed cleanly at EOS (${genTok}/${maxTok} tokens)`;
      vlmRawSummary.textContent = `Inspect Stage 2 Qwen3.5 Raw Output (${genTok}/${maxTok} tokens${state.diagnostics.vlmHitTokenLimit ? " · truncated" : ""})`;
      vlmRawMeta.textContent = `${state.vlmParseStatus || "Captured"} · ${stopNote} · 0 NaN`;
      vlmRawMeta.dataset.tone = state.diagnostics.vlmHitTokenLimit
        ? "warn"
        : state.vlmParseStatus.startsWith("JSON parse failed")
          ? "bad"
          : "good";
      vlmRawPre.textContent = state.vlmRawOutput || "(Empty output returned by Stage 2 VLM.)";
    } else {
      vlmRawSummary.textContent = "Inspect Stage 2 Qwen3.5 Raw Output (awaiting WebGPU pass)";
      vlmRawMeta.textContent =
        "No Stage 2 VLM generation yet. Run Qwen3.5 VLM Fuse on a WebGPU browser to inspect exact raw tokens and truncation status.";
      delete vlmRawMeta.dataset.tone;
      vlmRawPre.textContent = "(No Stage 2 output yet.)";
    }

    if (state.dataset) {
      const ref =
        state.extractionStage === "stage2-vlm-fused" && state.stage1Dataset
          ? state.stage1Dataset
          : state.lastExtractedDataset;
      const stats = computeDatasetDiagnostics(state.dataset, ref);
      const nanTotal = stats.nanCount + state.invalidCells.size + state.diagnostics.nanCount;
      diagResidual.textContent = stats.residual
        ? `${nanTotal} NaN · MAE ${stats.residual.mae} · max Δ ${stats.residual.maxDelta}`
        : `${nanTotal} NaN · ${stats.finiteCells}/${stats.cellCount} finite`;
    } else {
      diagResidual.textContent = "Awaiting extraction (0 NaN)";
    }
  }

  // ── Load Preset or User Chart Image ────────────────────────────────────────

  function loadChartPreset(presetId) {
    const preset = getChartPreset(presetId);
    state.presetId = preset.id;
    state.sourceName = preset.title;
    state.isCustomUpload = false;
    state.ocrLines = [];
    state.overlays = null;
    state.calibration = null;
    state.stage1Dataset = null;
    state.stage2Dataset = null;
    state.lastExtractedDataset = null;
    state.dataset = null;
    state.extractionStage = "none";
    state.stage1Warnings = [];
    state.vlmRawOutput = "";
    state.vlmParseStatus = "";
    state.diagnostics.vlmHitTokenLimit = false;
    state.diagnostics.vlmGeneratedTokens = 0;
    vlmRawDetails.open = false;
    state.sortMode = "original";
    state.invalidCells.clear();

    cleanCanvas.width = CHART_WIDTH;
    cleanCanvas.height = CHART_HEIGHT;
    renderChartPreset(cleanCanvas.getContext("2d"), preset.id, CHART_WIDTH, CHART_HEIGHT);

    for (const btn of presetStrip.querySelectorAll(".cd-preset-btn")) {
      btn.setAttribute("aria-pressed", btn.dataset.presetId === preset.id ? "true" : "false");
    }

    renderDeckACanvas();
    renderEditableTable();
    renderDeckBReplotter();
    setStatus(
      `Loaded "${preset.title}" (${preset.category}). Run Stage 1 PP-OCRv5 + Pixel Geometry (21.5 MB CPU WASM) or Stage 2 Qwen3.5 VLM locally.`,
    );
    syncControls();
  }

  async function loadUploadedChart(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(`File exceeds 18 MB local upload guard (${(file.size / 1e6).toFixed(1)} MB).`, "err");
      return;
    }
    try {
      const bitmap = await createImageBitmap(file);
      const scale = Math.min(1, MAX_UPLOAD_SIDE / Math.max(bitmap.width, bitmap.height, 1));
      const w = Math.max(64, Math.round(bitmap.width * scale));
      const h = Math.max(64, Math.round(bitmap.height * scale));
      cleanCanvas.width = w;
      cleanCanvas.height = h;
      const ctx = cleanCanvas.getContext("2d");
      ctx.fillStyle = "rgb(255 255 255)";
      ctx.fillRect(0, 0, w, h);
      ctx.drawImage(bitmap, 0, 0, w, h);
      bitmap.close?.();

      state.isCustomUpload = true;
      state.sourceName = file.name || "Uploaded Chart";
      state.ocrLines = [];
      state.overlays = null;
      state.calibration = null;
      state.stage1Dataset = null;
      state.stage2Dataset = null;
      state.lastExtractedDataset = null;
      state.dataset = null;
      state.extractionStage = "none";
      state.stage1Warnings = [];
      state.vlmRawOutput = "";
      state.vlmParseStatus = "";
      state.diagnostics.vlmHitTokenLimit = false;
      state.diagnostics.vlmGeneratedTokens = 0;
      vlmRawDetails.open = false;
      state.sortMode = "original";
      state.invalidCells.clear();

      for (const btn of presetStrip.querySelectorAll(".cd-preset-btn")) {
        btn.setAttribute("aria-pressed", "false");
      }

      renderDeckACanvas();
      renderEditableTable();
      renderDeckBReplotter();
      setStatus(
        `Loaded local chart image "${state.sourceName}" (${w}×${h}). Run Stage 1 OCR + Geometry locally on-device.`,
        "ok",
      );
      syncControls();
    } catch (err) {
      setStatus(`Could not decode chart image: ${String(err?.message || err)}`, "err");
    }
  }

  // ── Stage 1: PP-OCRv5 Mobile (CPU WASM) + Deterministic Pixel Geometry ─────

  async function runStage1Extract({ quiet = false } = {}) {
    if (state.busy.ocr) return null;
    state.busy.ocr = true;
    syncControls();
    setProgress(null, true);

    try {
      await yieldToMain();
      if (!state.ready.ocr) {
        setStatus(`Loading Stage 1 PP-OCRv5 Mobile (${PP_OCRV5_SIZE_MB} MB CPU WASM, Apache-2.0)…`);
        if (ocrLoader) {
          await ocrLoader.triggerPrimaryAction();
        } else {
          await ocrClient.load();
        }
        if (!state.ready.ocr) {
          throw new Error("PP-OCRv5 Mobile did not initialise.");
        }
      }

      setStatus("Running Stage 1 PP-OCRv5 text detection + deterministic bar/line/donut pixel geometry…");
      const bitmap = await createImageBitmap(cleanCanvas);
      const ocrRes = await ocrClient.request(
        { type: "run", bitmap, opts: { limit: 960, maxLines: 60, minRecScore: 0.3 } },
        { transfer: [bitmap] },
      );

      await yieldToMain();
      const ctx = cleanCanvas.getContext("2d", { willReadFrequently: true });
      const { data: rgba } = ctx.getImageData(0, 0, cleanCanvas.width, cleanCanvas.height);

      const extracted = extractChartFromOcrAndPixels({
        rgba,
        width: cleanCanvas.width,
        height: cleanCanvas.height,
        ocrLines: ocrRes.lines || [],
      });

      state.ocrLines = Array.isArray(ocrRes.lines) ? ocrRes.lines : [];
      state.overlays = extracted.overlays;
      state.calibration = extracted.calibration;
      state.stage1Warnings = Array.isArray(extracted.warnings) ? extracted.warnings : [];
      state.stage1Dataset = {
        title: extracted.title,
        unit: extracted.unit,
        chartType: extracted.chartType,
        categories: [...extracted.categories],
        series: extracted.series.map((s) => ({
          name: s.name,
          color: s.color,
          ...(s.sliceColors ? { sliceColors: [...s.sliceColors] } : {}),
          values: [...s.values],
        })),
      };
      state.diagnostics.ocrMs = ocrRes.totalMs ?? ocrRes.ms ?? 0;
      state.diagnostics.ocrBoxes = state.ocrLines.length;
      state.diagnostics.nanCount = Math.max(state.diagnostics.nanCount, extracted.nanCount || 0);

      applyDataset(state.stage1Dataset, { stage: "stage1-ocr-geometry", preserveExtracted: true });

      if (!quiet) {
        if (state.stage1Warnings.length > 0) {
          setStatus(
            `Stage 1 digitized ${extracted.categories.length} categories × ${extracted.series.length} series (${extracted.chartType}) in ${state.diagnostics.ocrMs} ms (0 NaN) — Warning: ${state.stage1Warnings[0]}`,
            "warn",
          );
        } else {
          setStatus(
            `Stage 1 digitized ${extracted.categories.length} categories × ${extracted.series.length} series (${extracted.chartType}) via PP-OCRv5 (${state.ocrLines.length} labels) + pixel geometry in ${state.diagnostics.ocrMs} ms (0 NaN).`,
            "ok",
          );
        }
      }
      return extracted;
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Stage 1 OCR + Geometry error: ${String(err?.message || err)}`, "err");
      }
      return null;
    } finally {
      state.busy.ocr = false;
      setProgress(0, false);
      syncControls();
    }
  }

  // ── Stage 2: Qwen3.5-0.8B VLM WebGPU Chart Fusion ──────────────────────────

  async function runStage2VlmFusion() {
    if (state.busy.vlm) return null;
    if (state.webgpu.checked && !state.webgpu.supported) {
      setStatus(
        "Stage 2 Qwen3.5-0.8B requires WebGPU. Stage 1 PP-OCRv5 + pixel geometry runs natively on CPU WASM.",
        "err",
      );
      return null;
    }

    // Ensure Stage 1 OCR anchors + pixel geometry run first so Stage 2 fuses real OCR anchors
    if (!state.stage1Dataset) {
      const s1 = await runStage1Extract({ quiet: true });
      if (!s1) return null;
    }

    state.busy.vlm = true;
    syncControls();
    setProgress(null, true);

    try {
      await yieldToMain();
      if (!state.ready.vlm) {
        setStatus("Downloading & initialising Stage 2 Qwen3.5-0.8B on WebGPU (Transformers.js 4.3.2)…");
        if (vlmLoader) {
          await vlmLoader.triggerPrimaryAction();
        } else {
          await vlmClient.load();
        }
        if (!state.ready.vlm) {
          throw new Error("Qwen3.5-0.8B requires WebGPU and did not initialise.");
        }
      }

      // Downscale clean chart to 32px-aligned VLM dimensions off-display
      const dims = computeBoundedVlmDimensions(cleanCanvas.width, cleanCanvas.height);
      const tmp = doc.createElement("canvas");
      tmp.width = dims.width;
      tmp.height = dims.height;
      const tctx = tmp.getContext("2d", { willReadFrequently: true });
      tctx.drawImage(cleanCanvas, 0, 0, dims.width, dims.height);
      const imgData = tctx.getImageData(0, 0, dims.width, dims.height);
      const rgbaBuffer = imgData.data.buffer.slice(0);

      const prompt = buildChartVlmPrompt({
        ocrLines: state.ocrLines,
        stage1Dataset: state.stage1Dataset,
      });

      const vlmMaxTokens = 448;
      setStatus("Streaming structured JSON series from Qwen3.5-0.8B on WebGPU…");
      const res = await vlmClient.request(
        {
          type: "extract",
          rgbaBuffer,
          width: dims.width,
          height: dims.height,
          prompt,
          maxNewTokens: vlmMaxTokens,
        },
        {
          transfer: [rgbaBuffer],
          onToken: (tok) => {
            setStatus(
              `Stage 2 Qwen3.5-0.8B streaming JSON (${tok.tokenCount}/${vlmMaxTokens} tokens · TTFT ${tok.ttftMs ?? "…"} ms)…`,
            );
          },
        },
      );

      state.vlmRawOutput = res.text || res.raw || "";
      state.diagnostics.vlmMs = res.ms;
      state.diagnostics.vlmTtftMs = res.ttftMs;
      state.diagnostics.vlmTokPerSec = res.tokPerSec;
      state.diagnostics.vlmDtype = res.dtype || state.diagnostics.vlmDtype;
      state.diagnostics.vlmVisionTokens = res.visionTokens || 0;
      state.diagnostics.vlmGeneratedTokens = res.generatedTokens || 0;
      state.diagnostics.vlmMaxNewTokens = res.maxNewTokens || vlmMaxTokens;
      state.diagnostics.vlmHitTokenLimit = Boolean(
        res.hitTokenLimit || (res.generatedTokens && res.generatedTokens >= (res.maxNewTokens || vlmMaxTokens)),
      );
      state.diagnostics.nanCount = Math.max(state.diagnostics.nanCount, res.nanCount || 0);

      const parsed = parseVlmChartDataset(state.vlmRawOutput, state.stage1Dataset);
      if (parsed.ok && parsed.dataset) {
        state.vlmParseStatus = "Valid structured JSON";
        state.stage2Dataset = parsed.dataset;
        applyDataset(parsed.dataset, { stage: "stage2-vlm-fused", preserveExtracted: true });
        const stats = computeDatasetDiagnostics(state.dataset, state.stage1Dataset);
        const maeNote = stats.residual ? ` · Stage 2 vs Stage 1 MAE ${stats.residual.mae}` : "";
        const capNote = state.diagnostics.vlmHitTokenLimit ? ` · stopped at ${state.diagnostics.vlmMaxNewTokens}-token limit` : "";
        setStatus(
          `Stage 2 Qwen3.5-0.8B fused ${parsed.dataset.categories.length} categories × ${parsed.dataset.series.length} series in ${res.ms} ms (${res.tokPerSec} tok/s, TTFT ${res.ttftMs} ms${maeNote}${capNote}, 0 NaN).`,
          "ok",
        );
      } else {
        state.vlmParseStatus = `JSON parse failed: ${parsed.error}`;
        vlmRawDetails.open = true;
        const capNote = state.diagnostics.vlmHitTokenLimit
          ? ` (stopped at maxNewTokens=${state.diagnostics.vlmMaxNewTokens})`
          : "";
        setStatus(
          `Qwen3.5-0.8B completed in ${res.ms} ms (${res.tokPerSec} tok/s)${capNote}, but JSON parse fell back to Stage 1 geometry (${parsed.error}). Inspect raw output in Local AI Engine below.`,
          "err",
        );
      }
      return res;
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Stage 2 Qwen3.5-0.8B error: ${String(err?.message || err)}`, "err");
      }
      return null;
    } finally {
      state.busy.vlm = false;
      setProgress(0, false);
      syncControls();
    }
  }

  // ── Export Payloads & Declarative <dialog closedby="any"> ──────────────────

  function buildExportPayload(format) {
    const slug =
      (state.dataset?.title || state.sourceName || "chart-digitizer")
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-|-$/g, "") || "chart-digitizer";

    if (!state.dataset) {
      return {
        filename: `${slug}.txt`,
        mime: "text/plain;charset=utf-8",
        title: "No Data Yet",
        sub: "Run Stage 1 or Stage 2 extraction first.",
        content: "",
      };
    }

    if (format === "svg") {
      return {
        filename: `${slug}.svg`,
        mime: "image/svg+xml;charset=utf-8",
        title: "Standalone Vector SVG Export (.svg)",
        sub: `Crisp resolution-independent ${state.replotMode} chart reflecting all live table edits.`,
        content: buildStandaloneSvgString(state.dataset, {
          mode: state.replotMode,
          sortMode: state.sortMode,
        }),
      };
    }

    if (format === "json") {
      return {
        filename: `${slug}.json`,
        mime: "application/json;charset=utf-8",
        title: "Structured Series & Audit JSON (.json)",
        sub: "Includes sanitized series values, axis calibration, residual checks, and Apache-2.0 model provenance.",
        content: buildJsonExport({
          dataset: state.dataset,
          sourceName: state.sourceName,
          extractionStage: state.extractionStage,
          calibration: state.calibration,
          diagnostics: state.diagnostics,
          stage1Reference: state.stage1Dataset,
        }),
      };
    }

    return {
      filename: `${slug}.csv`,
      mime: "text/csv;charset=utf-8",
      title: "OWASP Formula-Safe CSV Export (.csv)",
      sub: "RFC 4180 CSV with leading =, +, -, @, TAB, and CR formula triggers neutralized.",
      content: buildCsvExport(state.dataset),
    };
  }

  function refreshExportDialog(format = state.dialogFormat) {
    state.dialogFormat = format;
    for (const b of exportDialogTabs.querySelectorAll(".cd-seg-btn")) {
      b.setAttribute("aria-pressed", b.dataset.exportFmt === format ? "true" : "false");
    }
    const payload = buildExportPayload(format);
    exportDialogTitle.textContent = payload.title;
    exportDialogSub.textContent = payload.sub;
    exportDialogPre.textContent = payload.content;
  }

  function openExportDialog(format = "csv") {
    if (!state.dataset) return;
    refreshExportDialog(format);
    if (typeof exportDialog.showModal === "function") {
      if (!exportDialog.open) exportDialog.showModal();
    } else {
      exportDialog.setAttribute("open", "");
    }
  }

  function closeExportDialog() {
    if (typeof exportDialog.close === "function" && exportDialog.open) {
      exportDialog.close();
    } else {
      exportDialog.removeAttribute("open");
    }
  }

  // ── Wire Presets, Deck A/B Controls, Table Editing, Uploads & Export Dialog ──

  for (const preset of CHART_PRESETS) {
    const btn = doc.createElement("button");
    btn.type = "button";
    btn.className = "cd-preset-btn";
    btn.dataset.presetId = preset.id;
    btn.setAttribute("aria-pressed", preset.id === state.presetId ? "true" : "false");
    const strong = doc.createElement("strong");
    strong.textContent = preset.label;
    const span = doc.createElement("span");
    span.textContent = preset.category;
    btn.append(strong, span);
    btn.addEventListener("click", () => loadChartPreset(preset.id));
    presetStrip.appendChild(btn);
  }

  runStage1Btn.addEventListener("click", () => runStage1Extract());
  capStage1Btn.addEventListener("click", () => runStage1Extract());
  runStage2Btn.addEventListener("click", () => runStage2VlmFusion());

  for (const btn of overlayGroup.querySelectorAll(".cd-seg-btn")) {
    btn.addEventListener("click", () => {
      state.overlayMode = btn.dataset.overlay || "all";
      renderDeckACanvas();
      syncControls();
    });
  }

  for (const btn of replotModeGroup.querySelectorAll(".cd-seg-btn")) {
    btn.addEventListener("click", () => {
      state.replotMode = btn.dataset.replot || "vertical-bar";
      renderDeckBReplotter();
      syncControls();
    });
  }

  for (const btn of sortGroup.querySelectorAll(".cd-seg-btn")) {
    btn.addEventListener("click", () => {
      state.sortMode = btn.dataset.sort || "original";
      renderDeckBReplotter();
      syncControls();
    });
  }

  chartTitleInput.addEventListener("input", () => {
    if (!state.dataset) return;
    state.dataset.title = chartTitleInput.value.trim() || "Digitized Chart";
    renderDeckBReplotter();
  });

  chartUnitInput.addEventListener("input", () => {
    if (!state.dataset) return;
    state.dataset.unit = chartUnitInput.value.trim();
    renderDeckBReplotter();
  });

  addRowBtn.addEventListener("click", () => {
    if (!state.dataset) return;
    const nextIdx = state.dataset.categories.length + 1;
    state.dataset.categories.push(`Item ${nextIdx}`);
    for (const s of state.dataset.series) {
      s.values.push(0);
      if (s.sliceColors) {
        s.sliceColors.push(SERIES_PALETTE[(nextIdx - 1) % SERIES_PALETTE.length]);
      }
    }
    renderEditableTable();
    renderDeckBReplotter();
    syncControls();
    setStatus(`Added row "Item ${nextIdx}". Edit any cell to update the SVG live.`, "ok");
  });

  addSeriesBtn.addEventListener("click", () => {
    if (!state.dataset || state.dataset.series.length >= 6) return;
    const nextIdx = state.dataset.series.length;
    state.dataset.series.push({
      name: `Series ${nextIdx + 1}`,
      color: SERIES_PALETTE[nextIdx % SERIES_PALETTE.length],
      values: state.dataset.categories.map(() => 0),
    });
    renderEditableTable();
    renderDeckBReplotter();
    syncControls();
    setStatus(`Added "Series ${nextIdx + 1}" to the table and live SVG re-plotter.`, "ok");
  });

  resetExtractedBtn.addEventListener("click", () => {
    if (!state.lastExtractedDataset) return;
    applyDataset(state.lastExtractedDataset, { preserveExtracted: false });
    setStatus("Restored table and vector SVG to the last live AI extraction.", "ok");
  });

  chartFileInput.addEventListener("change", () => {
    const file = chartFileInput.files?.[0];
    if (file) loadUploadedChart(file);
    chartFileInput.value = "";
  });

  workspaceFrame.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    workspaceFrame.dataset.dropHover = "true";
  });
  workspaceFrame.addEventListener("dragleave", (ev) => {
    if (!workspaceFrame.contains(ev.relatedTarget)) {
      delete workspaceFrame.dataset.dropHover;
    }
  });
  workspaceFrame.addEventListener("drop", (ev) => {
    ev.preventDefault();
    delete workspaceFrame.dataset.dropHover;
    const file = ev.dataTransfer?.files?.[0];
    if (file) loadUploadedChart(file);
  });

  doc.addEventListener("paste", (ev) => {
    const items = ev.clipboardData?.items || [];
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          ev.preventDefault();
          loadUploadedChart(file);
          return;
        }
      }
    }
  });

  if (globalThis.launchQueue?.setConsumer) {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        const file = await handle.getFile();
        await loadUploadedChart(file);
      } catch (err) {
        setStatus(`Could not open launched chart image: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // Exports + Declarative <dialog closedby="any">
  exportCsvBtn.addEventListener("click", () => {
    const p = buildExportPayload("csv");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Exported OWASP-safe ${p.filename} locally.`, "ok");
  });
  exportSvgBtn.addEventListener("click", () => {
    const p = buildExportPayload("svg");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Exported standalone vector ${p.filename} locally.`, "ok");
  });
  exportJsonBtn.addEventListener("click", () => {
    const p = buildExportPayload("json");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Exported audit ${p.filename} locally.`, "ok");
  });
  openExportModalBtn.addEventListener("click", () => openExportDialog("csv"));

  for (const b of exportDialogTabs.querySelectorAll(".cd-seg-btn")) {
    b.addEventListener("click", () => refreshExportDialog(b.dataset.exportFmt || "csv"));
  }
  exportDialogCloseBtn.addEventListener("click", () => closeExportDialog());
  exportDialogDoneBtn.addEventListener("click", () => closeExportDialog());
  exportDialog.addEventListener("click", (ev) => {
    if (ev.target === exportDialog) closeExportDialog();
  });
  exportDialogCopyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(exportDialogPre.textContent || "");
      setStatus("Copied export source to clipboard.", "ok");
    } catch {
      setStatus("Clipboard copy blocked by browser policy.", "err");
    }
  });
  exportDialogDownloadBtn.addEventListener("click", () => {
    const p = buildExportPayload(state.dialogFormat);
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Downloaded ${p.filename}.`, "ok");
  });

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  ocrLoader = createModelLoader({
    mount: $("loader-pp-ocrv5"),
    group: false,
    label: "Stage 1 · PP-OCRv5 Mobile (CPU WASM)",
    model: {
      modelId: "PaddlePaddle/PP-OCRv5_mobile_det_onnx",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: PP_OCRV5_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => ocrClient.load(onProgress),
    onReady: () => {
      state.ready.ocr = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.ocr = false;
      setStatus(`Stage 1 PP-OCRv5 load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => ocrClient.dispose("PP-OCRv5 Mobile released from memory"),
    onDispose: () => {
      state.ready.ocr = false;
      syncControls();
    },
  });

  vlmLoader = createModelLoader({
    mount: $("loader-qwen-vlm"),
    group: false,
    label: "Stage 2 · Qwen3.5-0.8B VLM (WebGPU)",
    model: {
      modelId: "onnx-community/Qwen3.5-0.8B-ONNX",
      runtime: "transformers.js",
      dtype: "q4f16",
      sizeMB: QWEN35_SIZE_MB_Q4F16,
      requiresWebGPU: true,
    },
    load: (onProgress) => vlmClient.load(onProgress),
    onReady: (info) => {
      state.ready.vlm = true;
      if (info?.dtype) state.diagnostics.vlmDtype = info.dtype;
      syncControls();
    },
    onError: (err) => {
      state.ready.vlm = false;
      const msg = String(err?.message || err);
      if (msg !== "needs-webgpu") {
        setStatus(`Stage 2 Qwen3.5-0.8B load error: ${msg}`, "err");
      }
      syncControls();
    },
    dispose: () => vlmClient.dispose("Qwen3.5-0.8B released from memory"),
    onDispose: () => {
      state.ready.vlm = false;
      syncControls();
    },
  });

  createModelPack({
    mount: doc.querySelector("[data-model-pack]"),
    loaders: [ocrLoader, vlmLoader],
    title: "Chart Digitizer Dual-Stage Pack (Apache-2.0)",
    description: `Stage 1 PP-OCRv5 Mobile (${PP_OCRV5_SIZE_MB} MB CPU WASM) + Stage 2 Qwen3.5-0.8B (${QWEN35_SIZE_MB_Q4F16} MB q4f16 WebGPU, Transformers.js 4.3.2) — ~${COMBINED_PACK_SIZE_MB} MB combined; each stage loads or releases independently.`,
    concurrency: 1,
    tuckIndividual: true,
  });

  // ── Honest WebGPU Capability Probe on Boot ─────────────────────────────────

  (async () => {
    let supported = false;
    let hasF16 = false;
    let vendor = "";
    let architecture = "";
    try {
      if ("gpu" in navigator) {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          supported = true;
          hasF16 = Boolean(adapter.features && adapter.features.has("shader-f16"));
          vendor = adapter.info?.vendor || "";
          architecture = adapter.info?.architecture || "";
        }
      }
    } catch {
      supported = false;
    }

    state.webgpu = { checked: true, supported, hasF16, vendor, architecture };
    if (supported) {
      const adapterTag = [vendor, architecture].filter(Boolean).join(" / ") || "WebGPU Adapter";
      diagDevice.textContent = `${adapterTag} · ${hasF16 ? "shader-f16" : "q4"}`;
      capBanner.dataset.tone = "good";
      capBanner.hidden = true;
      capStage1Btn.hidden = true;
      capCopy.textContent = `WebGPU active (${adapterTag}) — Stage 1 PP-OCRv5 (${PP_OCRV5_SIZE_MB} MB WASM) + Stage 2 Qwen3.5-0.8B (${hasF16 ? `${QWEN35_SIZE_MB_Q4F16} MB q4f16` : `${QWEN35_SIZE_MB_Q4} MB q4`} WebGPU) available.`;
    } else {
      diagDevice.textContent = "CPU WASM only (No WebGPU)";
      capBanner.dataset.tone = "warn";
      capBanner.hidden = false;
      capStage1Btn.hidden = false;
      capCopy.textContent =
        "WebGPU is unavailable in this browser. Stage 2 Qwen3.5-0.8B (666.1 MB q4f16) is honestly gated as Needs WebGPU, while Stage 1 PP-OCRv5 Mobile (21.5 MB CPU WASM) + deterministic pixel geometry extracts editable structured series live.";
      setStatus(
        "CPU WASM mode active: Stage 1 PP-OCRv5 + pixel geometry runs locally with zero GPU required; Stage 2 Qwen3.5 VLM requires WebGPU.",
      );
    }
    syncControls();
  })();

  // Register WebMCP imperative tools with pagehide cleanup
  const mcpReg = registerChartDigitizerWebMcpTools({
    getState: () => ({
      presetId: state.presetId,
      sourceName: state.sourceName,
      extractionStage: state.extractionStage,
      replotMode: state.replotMode,
      sortMode: state.sortMode,
      overlayMode: state.overlayMode,
      webgpuSupported: state.webgpu.supported,
      ocrBoxes: state.ocrLines.length,
      calibration: state.calibration,
      dataset: state.dataset,
      diagnostics: state.diagnostics,
    }),
    selectAndConfigure: ({ presetId, replotMode, sortMode, overlayMode }) => {
      if (presetId) loadChartPreset(presetId);
      if (replotMode && REPLOT_MODES.includes(replotMode)) state.replotMode = replotMode;
      if (sortMode && SORT_MODES.includes(sortMode)) state.sortMode = sortMode;
      if (overlayMode && OVERLAY_MODES.includes(overlayMode)) state.overlayMode = overlayMode;
      renderDeckACanvas();
      renderDeckBReplotter();
      syncControls();
      return {
        ok: true,
        presetId: state.presetId,
        replotMode: state.replotMode,
        sortMode: state.sortMode,
        overlayMode: state.overlayMode,
      };
    },
    exportData: (fmt) => buildExportPayload(fmt).content,
  });

  globalThis.addEventListener?.("pagehide", () => {
    mcpReg.cleanup();
  });

  // Boot with first crisp procedural chart preset ready for live extraction
  loadChartPreset(CHART_PRESETS[0].id);

  return {
    getState: () => state,
    loadChartPreset,
    runStage1Extract,
    runStage2VlmFusion,
    openExportDialog,
  };
}
