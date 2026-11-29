// Front-end lifecycle-safe Web Worker clients, pure-DOM rendering helpers (createElement + replaceChildren),
// HiDPI 2D Affective Circumplex canvas renderer, BPE token chip preview, drag-and-drop / paste
// wiring, and OWASP-safe export utilities for Twitter-RoBERTa-Base Emotion.

import {
  ID2LABEL,
  LABEL_META,
  projectEmotionGeometry,
  SCRAMBLED_CONFIG_ID2LABEL,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./emotion-core.mjs";

const EMOTION_WORKER_URL = new URL("./worker.js", import.meta.url);
const SENTIMENT_WORKER_URL = new URL(
  "../twitter-roberta-base-sentiment-latest/worker.js",
  import.meta.url,
);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

function createWorkerQueueClient({
  workerUrl,
  workerFactory,
  defaultDtype,
  defaultSizeMB,
  label,
}) {
  return {
    workerUrl,
    workerFactory,
    defaultDtype,
    defaultSizeMB,
    label,
  };
}

// ── 1. Twitter-RoBERTa Emotion Worker Client ─────────────────────────────────

export class TwitterEmotionEngine {
  constructor({ workerFactory = null } = {}) {
    this._cfg = createWorkerQueueClient({
      workerUrl: EMOTION_WORKER_URL,
      workerFactory,
      defaultDtype: WASM_DTYPE,
      defaultSizeMB: WASM_SIZE_MB,
      label: "Twitter-RoBERTa Emotion",
    });
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.id2label = ID2LABEL;
    this.rawConfigId2Label = SCRAMBLED_CONFIG_ID2LABEL;
    this.remappedFromConfig = true;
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
    const worker = this._cfg.workerFactory
      ? this._cfg.workerFactory(this._cfg.workerUrl)
      : new Worker(this._cfg.workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || `${this._cfg.label} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._cfg.label} worker sent an unreadable message`));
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
      this.dtype = msg.dtype || this._cfg.defaultDtype;
      this.sizeMB = msg.sizeMB ?? this._cfg.defaultSizeMB;
      if (msg.id2label) this.id2label = msg.id2label;
      if (msg.rawConfigId2Label) this.rawConfigId2Label = msg.rawConfigId2Label;
      if ("remappedFromConfig" in msg) this.remappedFromConfig = Boolean(msg.remappedFromConfig);

      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        id2label: this.id2label,
        rawConfigId2Label: this.rawConfigId2Label,
        remappedFromConfig: this.remappedFromConfig,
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
      const err = new Error(msg.message || `${this._cfg.label} worker error`);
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

  classify(text, { preprocess = true, comparePreprocess = false, includeTokens = false } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this._cfg.label} is not initialised yet.`));
    }
    const id = ++this._id;
    const payload = {
      type: "classify",
      id,
      text: String(text ?? ""),
      preprocess: Boolean(preprocess),
      comparePreprocess: Boolean(comparePreprocess),
      includeTokens: Boolean(includeTokens),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  classifyBatch(items, { preprocess = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this._cfg.label} is not initialised yet.`));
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

  dispose(reason = "Twitter-RoBERTa Emotion released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Sibling Twitter-RoBERTa Sentiment Worker Client (Stage 2) ──────

export class SiblingSentimentClient {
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
      onFatal(
        new Error(e?.message || "Twitter-RoBERTa Sentiment worker crashed or failed to start"),
      );
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Twitter-RoBERTa Sentiment worker sent an unreadable message"));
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
      this.dtype = msg.dtype || STAGE2_DTYPE;
      this.sizeMB = msg.sizeMB ?? STAGE2_SIZE_MB;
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
      const err = new Error(msg.message || "Twitter-RoBERTa Sentiment worker error");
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

  classify(text, { preprocess = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Twitter-RoBERTa Sentiment is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "classify",
      id,
      text: String(text ?? ""),
      preprocess: Boolean(preprocess),
      comparePreprocess: false,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Twitter-RoBERTa Sentiment released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 3. Pure-DOM Rendering & Platform Helpers (createElement + replaceChildren) ──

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

export function renderProbabilityBars(
  container,
  orderedScores,
  topLabel = "",
  labelMap = LABEL_META,
) {
  const frag = document.createDocumentFragment();
  const list = Array.isArray(orderedScores) ? orderedScores : [];

  for (const item of list) {
    const pct = Math.max(0, Math.min(100, (item.score ?? 0) * 100));
    const meta = labelMap[item.label] || { title: item.label, tone: "accent" };
    const isTop = item.label === topLabel;

    frag.append(
      el(
        "div",
        {
          className: `em-bar-row${isTop ? " is-top" : ""}`,
          dataset: { label: item.label },
        },
        [
          el("div", { className: "em-bar-head" }, [
            el("span", { className: "em-bar-name" }, [
              meta.title,
              isTop
                ? el("span", { className: `em-pill tone-${meta.tone}`, textContent: "Top" })
                : null,
            ]),
            el("span", { className: "em-bar-pct", textContent: `${pct.toFixed(1)}%` }),
          ]),
          el("div", { className: "em-bar-track", role: "presentation" }, [
            el("div", {
              className: `em-bar-fill tone-${meta.tone}`,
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
 * Render real RoBERTa Byte-Level BPE token chips from pipe.tokenizer output.
 * Highlights <s>, </s>, @user, http, and any tokens truncated past max 512 positions.
 */
export function renderBpeTokenChips(container, tokens = [], totalCount = 0) {
  const list = Array.isArray(tokens) ? tokens : [];
  if (!list.length) {
    container.replaceChildren(
      el("p", {
        className: "muted",
        style: { margin: "0", fontSize: "0.84rem" },
        textContent: "Run inference to inspect real RoBERTa Byte-Level BPE tokens.",
      }),
    );
    return;
  }

  const frag = document.createDocumentFragment();
  for (const tok of list) {
    const pieceText = String(tok.piece ?? "");
    const isNormAnchor = pieceText.includes("@user") || pieceText === "http" ||
      pieceText === "Ġhttp";
    const cls = tok.dropped
      ? "em-tok is-dropped"
      : tok.special
      ? "em-tok is-special"
      : isNormAnchor
      ? "em-tok is-anchor"
      : "em-tok";
    frag.append(
      el("span", {
        className: cls,
        title: `BPE id ${tok.id}${tok.special ? " (special)" : ""}${
          tok.dropped ? " (truncated >512)" : ""
        }`,
      }, [
        el("span", { className: "em-tok-piece", textContent: pieceText }),
        el("span", { className: "em-tok-id", textContent: String(tok.id) }),
      ]),
    );
  }

  if (totalCount > list.length) {
    frag.append(
      el("span", {
        className: "em-tok is-special",
        textContent: `+${totalCount - list.length} more BPE tokens`,
      }),
    );
  }

  container.replaceChildren(frag);
}

/**
 * Draw the 2D Affective Circumplex / 4-Emotion Geometry Plot on a responsive HiDPI <canvas>
 * using live CSS custom properties (ZERO raw hex literals).
 */
export function renderEmotionCircumplexCanvas(canvas, points = [], activeId = "") {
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
  const cGood = token("--good", "seagreen");
  const cAccent = token("--accent", "royalblue");
  const cBad = token("--bad", "crimson");
  const cWarn = token("--warn", "goldenrod");

  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(260, Math.min(440, Math.round(rect.width || 340)));
  const cssH = Math.round(cssW * 0.88);
  const dpr = Math.min(3, Math.max(1, window.devicePixelRatio || 1));

  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.blockSize = `${cssH}px`;

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);
  ctx.fillStyle = cBg;
  ctx.fillRect(0, 0, cssW, cssH);

  const padding = Math.max(40, Math.round(cssW * 0.13));
  const ref = projectEmotionGeometry(
    { joy: 0.25, optimism: 0.25, anger: 0.25, sadness: 0.25 },
    cssW,
    cssH,
    padding,
  );
  const { left, right, top, bottom, cx, cy, side } = ref.bounds;

  // Circumplex square surface
  ctx.fillStyle = cSub;
  ctx.fillRect(left, top, side, side);
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = cBorder;
  ctx.strokeRect(left, top, side, side);

  // Subtle quadrant crosshairs & concentric diamond (50% iso-contour)
  ctx.save();
  ctx.strokeStyle = cBorder;
  ctx.globalAlpha = 0.4;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx, top);
  ctx.lineTo(cx, bottom);
  ctx.moveTo(left, cy);
  ctx.lineTo(right, cy);
  ctx.stroke();

  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.arc(cx, cy, side * 0.35, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // Origin dot (uniform 25% x 4)
  ctx.beginPath();
  ctx.arc(cx, cy, 3.5, 0, Math.PI * 2);
  ctx.fillStyle = cMuted;
  ctx.fill();

  // Corner labels
  ctx.font = "600 12px system-ui, -apple-system, sans-serif";
  ctx.textAlign = "left";
  ctx.fillStyle = cBad;
  ctx.fillText("Anger", left, Math.max(16, top - 10));

  ctx.textAlign = "right";
  ctx.fillStyle = cGood;
  ctx.fillText("Joy", right, Math.max(16, top - 10));

  ctx.textAlign = "left";
  ctx.fillStyle = cWarn;
  ctx.fillText("Sadness", left, Math.min(cssH - 10, bottom + 18));

  ctx.textAlign = "right";
  ctx.fillStyle = cAccent;
  ctx.fillText("Optimism", right, Math.min(cssH - 10, bottom + 18));

  // Axis hints
  ctx.font = "500 10px ui-monospace, monospace";
  ctx.fillStyle = cMuted;
  ctx.textAlign = "center";
  ctx.fillText("+Valence →", cx, Math.min(cssH - 10, bottom + 18));
  ctx.fillText("↑ High Activation", cx, Math.max(15, top - 10));

  const coords = (Array.isArray(points) ? points : []).map((pt, idx) => ({
    ...pt,
    idx,
    pos: projectEmotionGeometry(pt.byLabel, cssW, cssH, padding),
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

  for (const pt of coords) {
    const toneColor = pt.topLabel === "joy"
      ? cGood
      : pt.topLabel === "optimism"
      ? cAccent
      : pt.topLabel === "anger"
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

    ctx.font = "600 11px ui-monospace, monospace";
    const onRight = pt.pos.x > cssW * 0.6;
    ctx.textAlign = onRight ? "right" : "left";
    const lx = onRight ? pt.pos.x - 10 : pt.pos.x + 10;
    const ly = pt.pos.y + (pt.pos.y < top + 24 ? 14 : -5);
    ctx.fillStyle = cInk;
    ctx.fillText(pt.badge || `${pt.idx + 1}. ${pt.shortLabel || pt.label}`, lx, ly);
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
 * Accessible drag-and-drop (no e.stopPropagation(), capture-phase window cleanup)
 * and window paste (respecting e.defaultPrevented).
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
