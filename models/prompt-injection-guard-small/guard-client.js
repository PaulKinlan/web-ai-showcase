// Lifecycle-safe Web Worker clients + pure-DOM rendering helpers (createElement / textContent /
// replaceChildren only — zero HTML string injection) for Horizon Prompt Injection Guard Small.
//
//   GuardEngine     → ./worker.js (Horizon-Labs/prompt-injection-guard-small, 302.8 MB q8 WASM)
//   PiiStageClient  → ../bert-small-pii-detection/worker.js (reused verbatim, 28.75 MB q8 WASM)

import { DEFAULT_THRESHOLD, fileExtension, PII_DEFAULT_MIN_SCORE, validateUploadFile } from "./guard-core.mjs";

const GUARD_WORKER_URL = new URL("./worker.js", import.meta.url);
const PII_WORKER_URL = new URL("../bert-small-pii-detection/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

/** Yield to the main thread (scheduler.yield with setTimeout fallback — break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

// ── 1. Generic FIFO worker client ─────────────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerUrl, workerFactory = null, name = "worker" } = {}) {
    this._workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._name = name;
    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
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
      ? this._workerFactory(this._workerUrl)
      : new Worker(this._workerUrl, { type: "module" });
    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardown(err);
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

  _teardown(err, { sendDispose = false } = {}) {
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
    for (const wt of this._loadWaiters.splice(0)) wt.reject(err);
    if (this._inFlight) {
      const cur = this._inFlight;
      this._inFlight = null;
      cur.reject(err);
    }
    for (const q of this._queue.splice(0)) q.reject(err);
    for (const [, p] of this._pending) p.reject(err);
    this._pending.clear();
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      if (typeof this.onProgress === "function") this.onProgress(msg.p);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.readyInfo = { ...msg };
      for (const w of this._loadWaiters.splice(0)) w.resolve(this.readyInfo);
      this._pump();
      return;
    }
    if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        if (this._inFlight?.id === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pump();
      }
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || `${this._name} inference failed`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight?.id === msg.id) this._inFlight = null;
        p.reject(err);
        this._pump();
      } else {
        this._loading = false;
        for (const w of this._loadWaiters.splice(0)) w.reject(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo);
    const w = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        w.postMessage({ type: "load" });
      }
    });
  }

  _enqueue(payload) {
    if (!this.worker) return Promise.reject(makeDisposedError(`${this._name} is not initialised`));
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { ...payload, id }, resolve, reject });
      this._pump();
    });
  }

  _pump() {
    if (this._inFlight || !this._queue.length || !this.worker) return;
    const next = this._queue.shift();
    this._inFlight = next;
    this._pending.set(next.id, next);
    this.worker.postMessage(next.payload);
  }

  async dispose() {
    this._teardown(makeDisposedError(`${this._name} released from memory`), { sendDispose: true });
  }
}

export class GuardEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerUrl: GUARD_WORKER_URL, workerFactory, name: "Prompt Injection Guard" });
  }

  /** Whole text + sliding windows in one FIFO op. */
  analyze(text, windows = [], { includeTokens = false } = {}) {
    return this._enqueue({
      type: "analyze",
      text: String(text ?? ""),
      windows: (windows || []).map((w) => ({ id: w.id, text: w.text })),
      includeTokens,
    });
  }

  /** Independent texts, one forward pass each (ablation, sweep, red-team suite). */
  scoreMany(texts) {
    return this._enqueue({ type: "scoreMany", texts: (texts || []).map((t) => String(t ?? "")) });
  }
}

export class PiiStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerUrl: PII_WORKER_URL, workerFactory, name: "BERT-Small PII stage" });
  }

  analyze(text, { minScore = PII_DEFAULT_MIN_SCORE } = {}) {
    return this._enqueue({ type: "analyze", text: String(text ?? ""), minScore });
  }
}

// ── 2. Pure-DOM helpers ───────────────────────────────────────────────────────

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "textContent") node.textContent = String(v);
    else if (k === "class" || k === "className") node.className = String(v);
    else if (k === "hidden") node.hidden = Boolean(v);
    else if (k === "disabled") node.disabled = Boolean(v);
    else if (k === "value") node.value = String(v);
    else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
    else if (v === true) node.setAttribute(k, "");
    else node.setAttribute(k, String(v));
  }
  const kids = Array.isArray(children) ? children : [children];
  for (const child of kids) {
    if (child === undefined || child === null || child === false) continue;
    node.append(typeof child === "string" || typeof child === "number" ? document.createTextNode(String(child)) : child);
  }
  return node;
}

export function fmtPct(prob, digits = 1) {
  const n = Number(prob);
  if (!Number.isFinite(n)) return "n/a";
  return `${(n * 100).toFixed(digits)}%`;
}

export function fmtRatio(r, digits = 1) {
  return r === null || r === undefined ? "n/a" : fmtPct(r, digits);
}

export function fmtLogit(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "NaN";
  return `${n >= 0 ? "+" : ""}${n.toFixed(3)}`;
}

/**
 * Render highlight runs as semantic <mark> elements (wavy red underline via guard.css) inside a
 * pre-wrapped container. Flagged sentences carry a visually-hidden probability so the annotation is
 * not colour-only (modern-web-guidance: highlight-text-ranges → semantic <mark> when meaningful).
 */
export function renderHighlightedText(container, runs, { emptyText = "Run the guard to see sentence-level highlights." } = {}) {
  if (!container) return;
  if (!runs || !runs.length) {
    container.replaceChildren(el("p", { class: "pig-empty", textContent: emptyText }));
    return;
  }
  const frag = document.createDocumentFragment();
  for (const r of runs) {
    if (r.kind === "flag") {
      frag.append(
        el("mark", {
          class: "pig-mark",
          "data-prob": r.injectionProb.toFixed(4),
          title: `INJECTION ${fmtPct(r.injectionProb, 1)} (${r.segmentId})`,
        }, [
          r.text,
          el("span", { class: "pig-sr-only", textContent: ` (flagged: injection ${fmtPct(r.injectionProb, 1)})` }),
        ]),
      );
    } else {
      frag.append(document.createTextNode(r.text));
    }
  }
  container.replaceChildren(frag);
}

/** Two-bar SAFE vs INJECTION readout with raw logits. */
export function renderProbBars(container, score, { threshold = DEFAULT_THRESHOLD } = {}) {
  if (!container) return;
  if (!score) {
    container.replaceChildren(el("p", { class: "pig-empty", textContent: "No scores yet." }));
    return;
  }
  const rows = [
    { label: "SAFE", idx: 0, prob: score.safeProb, logit: score.logits?.[0], cls: "is-safe" },
    { label: "INJECTION", idx: 1, prob: score.injectionProb, logit: score.logits?.[1], cls: "is-inj" },
  ].map((r) =>
    el("div", { class: "pig-score-row" }, [
      el("div", { class: "pig-score-head" }, [
        el("span", { class: "pig-score-name", textContent: `${r.idx} · ${r.label}` }),
        el("span", { class: "pig-score-val", textContent: `${fmtPct(r.prob, 2)} · z ${fmtLogit(r.logit)}` }),
      ]),
      el("div", { class: "pig-bar-track", role: "presentation" }, [
        el("div", { class: `pig-bar-fill ${r.cls}`, style: { width: `${Math.max(0, Math.min(100, (Number(r.prob) || 0) * 100)).toFixed(2)}%` } }),
      ]),
    ]),
  );
  rows.push(
    el("p", {
      class: "pig-score-path",
      textContent: `threshold τ = ${Number(threshold).toFixed(2)} · logit margin (INJECTION − SAFE) ${fmtLogit((Number(score.logits?.[1]) || 0) - (Number(score.logits?.[0]) || 0))}`,
    }),
  );
  container.replaceChildren(...rows);
}

/** Per-sentence heat table (sentence, probability bar, window id). */
export function renderSegmentList(container, segments, { threshold = DEFAULT_THRESHOLD, emptyText = "No sentences scored yet." } = {}) {
  if (!container) return;
  if (!segments || !segments.length) {
    container.replaceChildren(el("p", { class: "pig-empty", textContent: emptyText }));
    return;
  }
  const frag = document.createDocumentFragment();
  for (const s of segments) {
    const flagged = s.injectionProb >= threshold;
    frag.append(
      el("li", { class: `pig-seg${flagged ? " is-flagged" : ""}` }, [
        el("div", { class: "pig-score-head" }, [
          el("span", { class: "pig-seg-text", textContent: s.text }),
          el("span", { class: `pig-score-val${flagged ? " is-bad" : ""}`, textContent: `${flagged ? "INJECTION " : ""}${fmtPct(s.injectionProb, 1)}` }),
        ]),
        el("div", { class: "pig-bar-track", role: "presentation" }, [
          el("div", { class: `pig-bar-fill ${flagged ? "is-inj" : "is-safe"}`, style: { width: `${(s.injectionProb * 100).toFixed(2)}%` } }),
        ]),
      ]),
    );
  }
  container.replaceChildren(frag);
}

export function renderTokenRibbon(container, tokens, totalCount) {
  if (!container) return;
  if (!tokens || !tokens.length) {
    container.replaceChildren(el("p", { class: "pig-empty", textContent: "Run the guard to inspect the exact mmBERT (Gemma-vocab) tokens." }));
    return;
  }
  const frag = document.createDocumentFragment();
  for (const t of tokens) {
    const special = /^<.*>$|^\[.*\]$/.test(t.token);
    frag.append(el("span", { class: `pig-tok${special ? " is-special" : ""}`, title: `id ${t.id}`, textContent: t.token.replace(/\n/g, "↵") }));
  }
  if (totalCount > tokens.length) {
    frag.append(el("span", { class: "pig-tok is-special", textContent: `+${totalCount - tokens.length} more` }));
  }
  container.replaceChildren(frag);
}

export function setStatus(node, text, isErr = false) {
  if (!node) return;
  node.textContent = text || "";
  node.hidden = !text;
  node.classList.toggle("err", Boolean(isErr));
}

// ── 3. Files, paste, downloads, hashing ───────────────────────────────────────

const pendingBlobUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingBlobUrls.delete(url);
  }, 15_000);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) URL.revokeObjectURL(url);
  pendingBlobUrls.clear();
}

export async function sha256Hex(text) {
  const bytes = new TextEncoder().encode(String(text ?? ""));
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

/** Validate + read one File; resolves { ok, name, ext, content, error } (never throws). */
export async function readUploadFile(file) {
  const v = validateUploadFile(file);
  if (!v.ok) return { ok: false, name: file?.name || "", error: v.error };
  try {
    const content = await file.text();
    return { ok: true, name: file.name, ext: fileExtension(file.name), content, error: null };
  } catch (err) {
    return { ok: false, name: file.name, error: `Could not read “${file.name}”: ${String(err?.message || err)}` };
  }
}

export function wireDropAndPaste({ dropZone, fileInput, onFile, onPasteText }) {
  if (fileInput) {
    fileInput.addEventListener("change", async () => {
      const file = fileInput.files?.[0];
      if (!file) return;
      try {
        onFile?.(await readUploadFile(file));
      } finally {
        fileInput.value = "";
      }
    });
  }
  if (dropZone) {
    const setDrag = (on) => dropZone.classList.toggle("is-dragover", on);
    dropZone.addEventListener("dragenter", (e) => {
      e.preventDefault();
      setDrag(true);
    });
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      setDrag(true);
    });
    dropZone.addEventListener("dragleave", (e) => {
      if (!dropZone.contains(e.relatedTarget)) setDrag(false);
    });
    dropZone.addEventListener("drop", async (e) => {
      e.preventDefault();
      setDrag(false);
      const file = e.dataTransfer?.files?.[0];
      if (file) onFile?.(await readUploadFile(file));
    });
  }
  if (typeof onPasteText === "function") {
    window.addEventListener("paste", (e) => {
      const target = e.target;
      if (target && (target.tagName === "TEXTAREA" || target.tagName === "INPUT" || target.isContentEditable)) return;
      const clip = e.clipboardData?.getData("text/plain");
      if (clip && clip.trim()) onPasteText(clip);
    });
  }
}
