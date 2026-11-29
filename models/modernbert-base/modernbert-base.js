// Front-end lifecycle-safe Web Worker clients, XSS-safe DOM renderers (zero innerHTML),
// effortless file/drag-drop/paste handlers, HiDPI Canvas 2D retention chart (design tokens only),
// and cooperative main-thread yield helpers for ModernBERT-Base Fill-Mask
// (onnx-community/ModernBERT-base-ONNX + Stage 2 ../zero-shot-text/worker.js).

import {
  buildFilledSegments,
  DEFAULT_TOPK,
  GLOBAL_ATTN_EVERY_N_LAYERS,
  MASK_TOKEN,
  MASK_TOKEN_ID,
  MAX_POSITION_EMBEDDINGS,
  NUM_LAYERS,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./modernbert-core.mjs";

const FILL_WORKER_URL = new URL("./worker.js", import.meta.url);
const NLI_WORKER_URL = new URL("../zero-shot-text/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason || "Model released from memory");
  err.isDisposed = true;
  return err;
}

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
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
      ? this._workerFactory(this._url)
      : new Worker(this._url, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || `${this._name} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._name} worker sent an unreadable message`));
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

  _resolveReady(info) {
    this.ready = true;
    this._loading = false;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.resolve(info);
    this._pumpQueue();
  }

  _handleError(msg) {
    const err = new Error(msg.message || `${this._name} worker error`);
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

  _enqueue(payload) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} released from memory`, { sendDispose = true } = {}) {
    this._teardownWorker(makeDisposedError(reason), { sendDispose });
  }
}

// ── 1. ModernBERT-Base Fill-Mask Worker Client ───────────────────────────────

export class ModernBertFillMaskEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: FILL_WORKER_URL, name: "ModernBERT-Base Fill-Mask" });
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.maskTokenId = MASK_TOKEN_ID;
    this.vocabSize = VOCAB_SIZE;
    this.maxPositionEmbeddings = MAX_POSITION_EMBEDDINGS;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      maskTokenId: this.maskTokenId,
      vocabSize: this.vocabSize,
      maxPositionEmbeddings: this.maxPositionEmbeddings,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      this.maskTokenId = msg.maskTokenId ?? MASK_TOKEN_ID;
      this.vocabSize = msg.vocabSize ?? VOCAB_SIZE;
      this.maxPositionEmbeddings = msg.maxPositionEmbeddings ?? MAX_POSITION_EMBEDDINGS;
      this._resolveReady(this._info());
    } else if (msg.type === "fill" || msg.type === "fillMany" || msg.type === "scores") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Coalesced load() for onnx-community/ModernBERT-base-ONNX (~154.68 MB WASM q8). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Fill all `[MASK]` positions in one text via strict FIFO queue. */
  fill(text, { topk = DEFAULT_TOPK, maxLength = null, includeTokens = false } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ModernBERT-Base model is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "fill",
      id,
      text: String(text ?? ""),
      topk,
      maxLength,
      includeTokens: Boolean(includeTokens),
    });
  }

  /** Fill a batch of texts sequentially inside the worker. */
  fillMany(texts, { topk = DEFAULT_TOPK, maxLength = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ModernBERT-Base model is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "fillMany",
      id,
      texts: Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [],
      topk,
      maxLength,
    });
  }

  /** Score explicit candidate words at the first `[MASK]` position. */
  scoreCandidates(text, candidates, { maxLength = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ModernBERT-Base model is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "scoreCandidates",
      id,
      text: String(text ?? ""),
      candidates: Array.isArray(candidates) ? candidates.map((c) => String(c ?? "")) : [],
      maxLength,
    });
  }
}

// ── 2. Reused Zero-Shot NLI Stage 2 Client (Multi-Model) ─────────────────────

export class ZeroShotNliClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: NLI_WORKER_URL, name: "DeBERTa-v3 Zero-Shot NLI" });
    this.device = "wasm";
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this._resolveReady(this._info());
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Coalesced load() for Xenova/nli-deberta-v3-xsmall (87.3 MB WASM q8). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Score completed text against NLI labels via ../zero-shot-text/worker.js. */
  classify(text, labels, multiLabel = true) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Stage 2 Zero-Shot NLI model is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "run",
      id,
      text: String(text ?? ""),
      labels: Array.isArray(labels)
        ? labels.map((l) => String(l ?? "").trim()).filter(Boolean)
        : [],
      multiLabel: Boolean(multiLabel),
    });
  }

  dispose(reason = "Stage 2 Zero-Shot NLI released from memory") {
    // ../zero-shot-text/worker.js has no dispose handler; terminate() frees its WASM session cleanly.
    super.dispose(reason, { sendDispose: false });
  }
}

// ── 3. Safe DOM Helpers (Zero innerHTML) ─────────────────────────────────────

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  if (props && typeof props === "object") {
    for (const [k, v] of Object.entries(props)) {
      if (v == null || v === false) continue;
      if (k === "className") node.className = String(v);
      else if (k === "textContent") node.textContent = String(v);
      else if (k === "dataset" && typeof v === "object") {
        for (const [dk, dv] of Object.entries(v)) {
          if (dv != null) node.dataset[dk] = String(dv);
        }
      } else if (k.startsWith("on") && typeof v === "function") {
        node.addEventListener(k.slice(2).toLowerCase(), v);
      } else if (v === true) {
        node.setAttribute(k, "");
      } else {
        node.setAttribute(k, String(v));
      }
    }
  }
  for (const ch of children.flat()) {
    if (ch == null || ch === false) continue;
    node.append(typeof ch === "string" ? document.createTextNode(ch) : ch);
  }
  return node;
}

/** Render the completed sentence using pure TextNodes + highlighted span slots (zero innerHTML). */
export function renderFilledSentence(container, text, masks = [], chosenTokens = null) {
  const segs = buildFilledSegments(text, masks, chosenTokens);
  if (!segs.length) {
    container.replaceChildren();
    container.hidden = true;
    return;
  }
  container.replaceChildren(
    ...segs.map((s) =>
      s.isMask
        ? el("span", { className: "mb-filled-slot", title: `Mask #${s.maskIdx + 1}` }, s.text)
        : document.createTextNode(s.text)
    ),
  );
  container.hidden = false;
}

/** Render one mask slot's ranked candidate bars + BPE piece markers + raw logits. */
export function renderPredictionGroup(container, maskData, maskIndex, totalMasks, onPick = null) {
  const preds = Array.isArray(maskData?.predictions) ? maskData.predictions : [];
  const maxProb = Math.max(1e-6, ...preds.map((p) => p.prob));
  const m = maskData?.metrics;
  const headerText = totalMasks > 1
    ? `Mask #${maskIndex + 1} (token pos ${maskData.pos}) · entropy ${
      m?.entropyBits?.toFixed(2) ?? "–"
    } bits`
    : `Top-${preds.length} predictions at token pos ${maskData.pos} · entropy ${
      m?.entropyBits?.toFixed(2) ?? "–"
    } bits · top-k mass ${((m?.topkMass ?? 0) * 100).toFixed(1)}%`;

  const list = el(
    "div",
    { className: "mb-pred-list" },
    preds.map((p, i) => {
      const row = document.createElement(onPick ? "button" : "div");
      row.className = `mb-pred-row${i === 0 ? " is-top" : ""}`;
      if (onPick) {
        row.type = "button";
        row.addEventListener("click", () => onPick(p, maskIndex));
      }
      const bar = el("span", { className: "mb-pred-bar" }, [
        el("span", {
          className: "mb-pred-fill",
          style: `inline-size:${Math.max(2, (p.prob / maxProb) * 100).toFixed(1)}%`,
        }),
      ]);
      row.append(
        el("span", { className: "mb-pred-rank", textContent: `#${i + 1}` }),
        el("span", {
          className: "mb-pred-tok",
          textContent: p.token || MASK_TOKEN,
          title: `BPE piece: ${p.rawPiece ?? p.token} (id ${p.tokenId})`,
        }),
        bar,
        el("span", { className: "mb-pred-prob", textContent: `${(p.prob * 100).toFixed(1)}%` }),
        el("span", { className: "mb-pred-logit", textContent: `logit ${p.logit.toFixed(2)}` }),
      );
      return row;
    }),
  );

  container.append(
    el("div", { className: "mb-pred-group" }, [
      el("div", { className: "mb-pred-head" }, [
        el("span", { textContent: headerText }),
        onPick ? el("span", { textContent: "Click any candidate to substitute" }) : null,
      ]),
      list,
    ]),
  );
}

/** Render byte-level BPE token chips with explicit `Ġ` word-initial & `[MASK]` markers. */
export function renderTokenStrip(container, tokenStrip) {
  if (!tokenStrip || !Array.isArray(tokenStrip.strip)) {
    container.replaceChildren();
    return;
  }
  const nodes = tokenStrip.strip.map((t) =>
    el("span", {
      className: `mb-tok-chip${t.isMask ? " is-mask" : t.isSpecial ? " is-special" : ""}`,
      title: `pos ${t.index} · id ${t.tokenId} · raw "${t.rawPiece}"`,
      textContent: `${t.rawPiece} (${t.tokenId})`,
    })
  );
  if (tokenStrip.omittedTokens > 0) {
    nodes.push(
      el("span", {
        className: "mb-tok-chip is-special",
        textContent: `+${tokenStrip.omittedTokens} more tokens`,
      }),
    );
  }
  container.replaceChildren(...nodes);
}

/** Render ModernBERT's 22-layer alternating Global (1/3) vs 128-tok Local Sliding Window strip. */
export function renderLayerArchitectureBar(container) {
  const cells = [];
  for (let layer = 0; layer < NUM_LAYERS; layer++) {
    const isGlobal = layer % GLOBAL_ATTN_EVERY_N_LAYERS === 0;
    cells.push(
      el("span", {
        className: `mb-layer-cell ${isGlobal ? "is-global" : "is-local"}`,
        title: `Layer ${layer + 1}/22: ${
          isGlobal
            ? "Global full-context attention (RoPE θ=160k)"
            : "Local 128-tok sliding window (RoPE θ=10k)"
        }`,
      }),
    );
  }
  container.replaceChildren(...cells);
}

// ── 4. Effortless Input UX (Upload, Drag-Drop, Window Paste) ─────────────────

/**
 * Wire file input (`accept`, optional `multiple`) and window/zone drag-and-drop without
 * `stopPropagation()`, cleaning `.is-drag` on window `drop`/`dragend`.
 */
export function wireFileAndDrop({ dropZone, fileInput, onFiles, onError }) {
  const clearDrag = () => dropZone?.classList.remove("is-drag");

  fileInput?.addEventListener("change", async (e) => {
    const files = Array.from(e.target?.files || []);
    if (!files.length) return;
    try {
      await onFiles(files);
    } catch (err) {
      onError?.(err);
    } finally {
      e.target.value = "";
    }
  });

  const onDragOver = (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      e.preventDefault();
      dropZone?.classList.add("is-drag");
    }
  };
  const onDragLeave = (e) => {
    if (!dropZone || !e.relatedTarget || !dropZone.contains(e.relatedTarget)) {
      clearDrag();
    }
  };
  const onDrop = async (e) => {
    const files = Array.from(e.dataTransfer?.files || []);
    clearDrag();
    if (!files.length) return;
    e.preventDefault();
    try {
      await onFiles(files);
    } catch (err) {
      onError?.(err);
    }
  };

  dropZone?.addEventListener("dragover", onDragOver);
  dropZone?.addEventListener("dragleave", onDragLeave);
  window.addEventListener("dragover", onDragOver);
  window.addEventListener("drop", onDrop);
  window.addEventListener("drop", clearDrag, { capture: true });
  window.addEventListener("dragend", clearDrag, { capture: true });

  return () => {
    window.removeEventListener("dragover", onDragOver);
    window.removeEventListener("drop", onDrop);
    window.removeEventListener("drop", clearDrag, { capture: true });
    window.removeEventListener("dragend", clearDrag, { capture: true });
  };
}

/** Wire global Ctrl/Cmd+V paste when focus is outside editable controls and event is not handled. */
export function wireWindowPaste(onText) {
  const handler = (e) => {
    if (e.defaultPrevented) return;
    const tag = String(e.target?.tagName || "").toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA" || e.target?.isContentEditable) return;
    const text = e.clipboardData?.getData("text/plain");
    if (!text || !text.trim()) return;
    e.preventDefault();
    onText(text);
  };
  window.addEventListener("paste", handler);
  return () => window.removeEventListener("paste", handler);
}

// ── 5. Blob Downloads + Main-Thread Yield + HiDPI Canvas Chart ───────────────

const pendingUrls = new Set();

export function revokePendingDownloads() {
  for (const url of pendingUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke errors.
    }
  }
  pendingUrls.clear();
}

export function triggerTextDownload(filename, content, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  pendingUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingUrls.delete(url);
  }, 5000);
}

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

function resolveCssToken(tokenName) {
  const val = getComputedStyle(document.documentElement).getPropertyValue(tokenName).trim();
  if (!val) return "currentColor";
  const probe = document.createElement("canvas");
  probe.width = 1;
  probe.height = 1;
  const pctx = probe.getContext("2d");
  pctx.fillStyle = val;
  return pctx.fillStyle;
}

/**
 * Draw HiDPI Canvas 2D line chart comparing Full ModernBERT RoPE (up to 8,192 tok)
 * vs a simulated 512-token BERT truncation clip across increasing premise lengths.
 */
export function drawLengthRetentionChart(canvas, rows) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cssW = Math.max(280, Math.floor(canvas.clientWidth || 620));
  const cssH = 220;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const bg = resolveCssToken("--bg-raised");
  const fg = resolveCssToken("--color");
  const muted = resolveCssToken("--muted");
  const border = resolveCssToken("--border");
  const accent = resolveCssToken("--accent");
  const good = resolveCssToken("--good");
  const bad = resolveCssToken("--bad");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssW, cssH);

  const pad = { left: 46, right: 20, top: 26, bottom: 34 };
  const plotW = Math.max(60, cssW - pad.left - pad.right);
  const plotH = Math.max(60, cssH - pad.top - pad.bottom);

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillStyle = muted;
  for (const pct of [0, 25, 50, 75, 100]) {
    const y = pad.top + plotH * (1 - pct / 100);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(`${pct}%`, pad.left - 6, y);
  }

  if (!Array.isArray(rows) || !rows.length) {
    ctx.fillStyle = muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      "Run the Length Retention Audit to plot Full RoPE vs 512-tok clip.",
      cssW / 2,
      cssH / 2,
    );
    return;
  }

  const maxTok = Math.max(600, ...rows.map((r) => r.fullTokens || 0));
  const xFor = (tok) => pad.left + (tok / maxTok) * plotW;
  const yFor = (prob) => pad.top + plotH * (1 - Math.max(0, Math.min(1, prob)));

  // 512-token vertical boundary marker
  if (maxTok > 512) {
    const x512 = xFor(512);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = bad;
    ctx.beginPath();
    ctx.moveTo(x512, pad.top);
    ctx.lineTo(x512, pad.top + plotH);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = bad;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("512 BERT cap", Math.min(cssW - 86, x512 + 4), pad.top + 3);
  }

  const drawSeries = (points, color, dashed = false) => {
    ctx.save();
    if (dashed) ctx.setLineDash([5, 3]);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    points.forEach((pt, idx) => {
      const x = xFor(pt.x);
      const y = yFor(pt.y);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
    for (const pt of points) {
      const x = xFor(pt.x);
      const y = yFor(pt.y);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fill();
    }
  };

  drawSeries(rows.map((r) => ({ x: r.fullTokens, y: r.fullTargetProb })), good, false);
  drawSeries(rows.map((r) => ({ x: r.fullTokens, y: r.clipTargetProb })), accent, true);

  // X axis labels + legend
  ctx.fillStyle = fg;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const r of rows) {
    ctx.fillText(`${r.fullTokens}t`, xFor(r.fullTokens), pad.top + plotH + 8);
  }
  ctx.textAlign = "right";
  ctx.fillStyle = good;
  ctx.fillText("— Full ModernBERT RoPE", cssW - 12, 8);
  ctx.fillStyle = accent;
  ctx.fillText("-- 512-tok BERT clip", cssW - 165, 8);
}
