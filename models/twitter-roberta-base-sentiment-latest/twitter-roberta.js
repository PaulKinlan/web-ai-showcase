// Front-end lifecycle-safe Web Worker clients, pure-DOM rendering helpers, Barycentric
// simplex canvas renderer, drag-and-drop / paste wiring, and file/export utilities
// for Twitter-RoBERTa-Base Sentiment Latest.

import {
  ID2LABEL,
  LABEL_META,
  simplexToBarycentric,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./twitter-roberta-core.mjs";

const SENTIMENT_WORKER_URL = new URL("./worker.js", import.meta.url);
const ZERO_SHOT_WORKER_URL = new URL("../zero-shot-text/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

// ── 1. Twitter-RoBERTa Sentiment Worker Client ───────────────────────────────

export class TwitterRobertaEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.id2label = ID2LABEL;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(SENTIMENT_WORKER_URL)
      : new Worker(SENTIMENT_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Twitter-RoBERTa worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Twitter-RoBERTa worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this._loading = false;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch {
          // Worker already closing.
        }
      }
      try {
        w.terminate();
      } catch {
        // Worker already terminated.
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    this.worker.postMessage(job.payload);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;

    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      if (msg.id2label) this.id2label = msg.id2label;

      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        id2label: this.id2label,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result" || msg.type === "batchResult") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Twitter-RoBERTa worker error");
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(err);
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const job = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          job.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        id2label: this.id2label,
      });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  classify(text, { preprocess = true, comparePreprocess = false } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Twitter-RoBERTa model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "classify",
      id,
      text: String(text ?? ""),
      preprocess: Boolean(preprocess),
      comparePreprocess: Boolean(comparePreprocess),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  classifyBatch(items, { preprocess = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Twitter-RoBERTa model is not initialised yet."));
    }
    const id = ++this._id;
    const normItems = (Array.isArray(items) ? items : []).map((it) =>
      typeof it === "string" ? { text: it, preprocess: Boolean(preprocess) } : {
        text: String(it?.text ?? ""),
        preprocess: "preprocess" in (it || {}) ? Boolean(it.preprocess) : Boolean(preprocess),
      }
    );
    const payload = {
      type: "classifyBatch",
      id,
      items: normItems,
      preprocess: Boolean(preprocess),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Twitter-RoBERTa released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Zero-Shot NLI Topic Stage Client (Multi-Model) ─────────────────

export class ZeroShotTopicClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(ZERO_SHOT_WORKER_URL)
      : new Worker(ZERO_SHOT_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Zero-Shot Topic NLI worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Zero-Shot Topic NLI worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err) {
    this.ready = false;
    this._loading = false;
    const w = this.worker;
    this.worker = null;
    if (w) {
      try {
        w.terminate();
      } catch {
        // Already terminated.
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    this.worker.postMessage(job.payload);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;

    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) {
        w.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
      }
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Zero-Shot Topic NLI worker error");
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(err);
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const job = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          job.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  classify(text, labels, multiLabel = false) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Zero-Shot Topic classifier is not initialised yet."));
    }
    const cleanLabels = (Array.isArray(labels) ? labels : [])
      .map((l) => String(l ?? "").trim())
      .filter(Boolean);
    if (!cleanLabels.length) {
      return Promise.reject(new Error("Provide at least one topic candidate label."));
    }
    const id = ++this._id;
    const payload = {
      type: "run",
      id,
      text: String(text ?? ""),
      labels: cleanLabels,
      multiLabel: Boolean(multiLabel),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Zero-Shot Topic classifier released from memory") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── 3. Pure-DOM Rendering & Platform Helpers (ZERO HTML string injection) ────

export function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) {
        if (dv != null) node.dataset[dk] = String(dv);
      }
    } else if (k === "style" && typeof v === "object") {
      for (const [sk, sv] of Object.entries(v)) {
        if (sv != null) node.style[sk] = String(sv);
      }
    } else if (k in node && !k.includes("-") && k !== "list" && k !== "role") {
      node[k] = v;
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child == null || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.append(document.createTextNode(String(child)));
    } else {
      node.append(child);
    }
  }
  return node;
}

export function renderProbabilityBars(container, orderedScores, topLabel = "") {
  const frag = document.createDocumentFragment();
  const list = Array.isArray(orderedScores) ? orderedScores : [];

  for (const item of list) {
    const pct = Math.max(0, Math.min(100, (item.score ?? 0) * 100));
    const meta = LABEL_META[item.label] || { title: item.label, tone: "accent" };
    const isTop = item.label === topLabel;

    frag.append(
      el(
        "div",
        {
          className: `tr-bar-row${isTop ? " is-top" : ""}`,
          dataset: { label: item.label },
        },
        [
          el("div", { className: "tr-bar-head" }, [
            el("span", { className: "tr-bar-name" }, [
              meta.title,
              isTop
                ? el("span", { className: `tr-pill tone-${meta.tone}`, textContent: "Top" })
                : null,
            ]),
            el("span", { className: "tr-bar-pct", textContent: `${pct.toFixed(1)}%` }),
          ]),
          el("div", { className: "tr-bar-track", role: "presentation" }, [
            el("div", {
              className: `tr-bar-fill tone-${meta.tone}`,
              style: { inlineSize: `${pct.toFixed(2)}%` },
            }),
          ]),
        ],
      ),
    );
  }

  container.replaceChildren(frag);
}

/**
 * Draw the 3-Class Barycentric Ternary Simplex Plot on a responsive HiDPI <canvas>
 * using live CSS custom properties (ZERO raw hex literals).
 */
export function renderTernaryCanvas(canvas, points = [], activeId = "") {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const styles = getComputedStyle(document.documentElement);
  const token = (name, fallback) => styles.getPropertyValue(name).trim() || fallback;
  const cBg = token("--bg-raised", "Canvas");
  const cSub = token("--bg-secondary", "Canvas");
  const cBorder = token("--border-strong", "GrayText");
  const cInk = token("--color", "CanvasText");
  const cMuted = token("--muted", "GrayText");
  const cBad = token("--bad", "crimson");
  const cWarn = token("--warn", "goldenrod");
  const cGood = token("--good", "seagreen");
  const cAccent = token("--accent", "royalblue");

  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(260, Math.min(440, Math.round(rect.width || 320)));
  const cssH = Math.round(cssW * 0.86);
  const dpr = Math.min(3, Math.max(1, window.devicePixelRatio || 1));

  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.blockSize = `${cssH}px`;

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);
  ctx.fillStyle = cBg;
  ctx.fillRect(0, 0, cssW, cssH);

  const padding = Math.max(36, Math.round(cssW * 0.12));
  const ref = simplexToBarycentric(
    { negative: 1 / 3, neutral: 1 / 3, positive: 1 / 3 },
    cssW,
    cssH,
    padding,
  );
  const { neutral: vNeu, negative: vNeg, positive: vPos } = ref.vertices;

  // Triangle interior fill
  ctx.beginPath();
  ctx.moveTo(vNeu.x, vNeu.y);
  ctx.lineTo(vNeg.x, vNeg.y);
  ctx.lineTo(vPos.x, vPos.y);
  ctx.closePath();
  ctx.fillStyle = cSub;
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = cBorder;
  ctx.stroke();

  // Subtle internal grid lines at 25%, 50%, 75% iso-contours
  ctx.save();
  ctx.strokeStyle = cBorder;
  ctx.globalAlpha = 0.28;
  ctx.lineWidth = 1;
  for (const frac of [0.25, 0.5, 0.75]) {
    const lerp = (a, b, t) => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
    const p1 = lerp(vNeg, vNeu, frac);
    const p2 = lerp(vPos, vNeu, frac);
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();

    const p3 = lerp(vNeu, vPos, frac);
    const p4 = lerp(vNeg, vPos, frac);
    ctx.beginPath();
    ctx.moveTo(p3.x, p3.y);
    ctx.lineTo(p4.x, p4.y);
    ctx.stroke();

    const p5 = lerp(vNeu, vNeg, frac);
    const p6 = lerp(vPos, vNeg, frac);
    ctx.beginPath();
    ctx.moveTo(p5.x, p5.y);
    ctx.lineTo(p6.x, p6.y);
    ctx.stroke();
  }
  ctx.restore();

  // Centroid marker (33.3% / 33.3% / 33.3%)
  ctx.beginPath();
  ctx.arc(ref.x, ref.y, 3.5, 0, Math.PI * 2);
  ctx.fillStyle = cMuted;
  ctx.fill();

  // Vertex labels
  ctx.font = "600 12px system-ui, -apple-system, sans-serif";
  ctx.textAlign = "center";
  ctx.fillStyle = cWarn;
  ctx.fillText("Neutral (100%)", vNeu.x, Math.max(16, vNeu.y - 10));

  ctx.textAlign = "left";
  ctx.fillStyle = cBad;
  ctx.fillText("Negative", Math.max(8, vNeg.x - 16), Math.min(cssH - 10, vNeg.y + 18));

  ctx.textAlign = "right";
  ctx.fillStyle = cGood;
  ctx.fillText("Positive", Math.min(cssW - 8, vPos.x + 16), Math.min(cssH - 10, vPos.y + 18));

  // Connect sequential ablation trajectory if multiple points
  const coords = (Array.isArray(points) ? points : []).map((pt, idx) => ({
    ...pt,
    idx,
    pos: simplexToBarycentric(pt.byLabel, cssW, cssH, padding),
  }));

  if (coords.length > 1) {
    ctx.save();
    ctx.beginPath();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = cAccent;
    ctx.lineWidth = 1.5;
    coords.forEach((pt, i) => {
      if (i === 0) ctx.moveTo(pt.pos.x, pt.pos.y);
      else ctx.lineTo(pt.pos.x, pt.pos.y);
    });
    ctx.stroke();
    ctx.restore();
  }

  // Plot individual ablation points
  for (const pt of coords) {
    const toneColor = pt.topLabel === "positive"
      ? cGood
      : pt.topLabel === "negative"
      ? cBad
      : cWarn;
    const isActive = pt.id === activeId;
    const radius = isActive ? 8 : 6;

    ctx.beginPath();
    ctx.arc(pt.pos.x, pt.pos.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = toneColor;
    ctx.fill();
    ctx.lineWidth = isActive ? 2.5 : 1.5;
    ctx.strokeStyle = isActive ? cInk : cBg;
    ctx.stroke();

    // Point index badge
    ctx.font = "600 11px ui-monospace, monospace";
    ctx.textAlign = pt.pos.x > cssW * 0.65 ? "right" : "left";
    const lx = pt.pos.x > cssW * 0.65 ? pt.pos.x - 10 : pt.pos.x + 10;
    const ly = pt.pos.y - 4;
    ctx.fillStyle = cInk;
    ctx.fillText(`${pt.idx + 1}. ${pt.shortLabel || pt.label}`, lx, ly);
  }

  ctx.restore();
}

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

export async function readTextFile(file, maxBytes = 2 * 1024 * 1024) {
  if (!file) throw new Error("No file selected.");
  if (file.size > maxBytes) {
    throw new Error(
      `File is too large (${(file.size / 1_000_000).toFixed(2)} MB). Keep local uploads under ${
        (maxBytes / 1_000_000).toFixed(1)
      } MB.`,
    );
  }
  return await file.text();
}

function isEditableTarget(target) {
  if (!target || typeof target !== "object") return false;
  if (target.isContentEditable) return true;
  const tag = String(target.tagName || "").toUpperCase();
  if (tag === "TEXTAREA" || tag === "SELECT") return true;
  if (tag === "INPUT") {
    const type = String(target.type || "text").toLowerCase();
    return ![
      "checkbox",
      "radio",
      "button",
      "submit",
      "reset",
      "file",
      "range",
      "color",
      "image",
      "hidden",
    ].includes(type);
  }
  return false;
}

/**
 * Wire accessible drag-and-drop (WITHOUT e.stopPropagation(), with capture-phase window
 * drop/dragend cleanup) and window paste (respecting e.defaultPrevented).
 */
export function wireDropAndPaste({
  dropZone,
  onFile,
  onPastedText,
}) {
  const clearHighlight = () => {
    dropZone?.classList.remove("is-dragover");
  };

  if (dropZone) {
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("is-dragover");
    });
    dropZone.addEventListener("dragleave", (e) => {
      if (e.relatedTarget && dropZone.contains(e.relatedTarget)) return;
      clearHighlight();
    });
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      clearHighlight();
      const file = e.dataTransfer?.files?.[0];
      if (file) {
        onFile?.(file, "drop");
        return;
      }
      const text = e.dataTransfer?.getData?.("text/plain");
      if (text && text.trim()) {
        onPastedText?.(text, "drop");
      }
    });
  }

  const onWindowDragOver = (e) => {
    e.preventDefault();
  };
  const onWindowDropOrEnd = (e) => {
    if (e.type === "drop") e.preventDefault();
    clearHighlight();
  };
  const onWindowPaste = (e) => {
    if (e.defaultPrevented) return;
    const files = e.clipboardData?.files;
    if (files && files.length > 0) {
      e.preventDefault();
      onFile?.(files[0], "paste");
      return;
    }
    if (isEditableTarget(e.target) || isEditableTarget(document.activeElement)) {
      // Allow native paste inside editable text controls without double-handling.
      return;
    }
    const text = e.clipboardData?.getData?.("text/plain");
    if (text && text.trim()) {
      e.preventDefault();
      onPastedText?.(text, "paste");
    }
  };

  window.addEventListener("dragover", onWindowDragOver, true);
  window.addEventListener("drop", onWindowDropOrEnd, true);
  window.addEventListener("dragend", onWindowDropOrEnd, true);
  window.addEventListener("paste", onWindowPaste);

  return () => {
    window.removeEventListener("dragover", onWindowDragOver, true);
    window.removeEventListener("drop", onWindowDropOrEnd, true);
    window.removeEventListener("dragend", onWindowDropOrEnd, true);
    window.removeEventListener("paste", onWindowPaste);
  };
}

const pendingBlobUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingBlobUrls.has(url)) {
      URL.revokeObjectURL(url);
      pendingBlobUrls.delete(url);
    }
  }, 60_000);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke error.
    }
  }
  pendingBlobUrls.clear();
}
