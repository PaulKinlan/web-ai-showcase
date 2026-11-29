// Lifecycle-safe Web Worker clients, effortless input UX, CSS Custom Highlight API helpers,
// and XSS-safe DOM builders for OpenMed DiseaseDetect BioMed 335M.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker).
// - Coalesced load(): concurrent callers share one { type: "load" } message.
// - Worker-identity guards ignore late messages from terminated workers.
// - Fatal error / messageerror / load-phase failure terminates worker so Retry spawns clean.
// - dispose() rejects waiters immediately with err.isDisposed = true (0 .status.err flashes).
// - Drag-drop handlers allow normal event bubbling; window paste checks !e.defaultPrevented.
// - DOM constructed strictly with createElement + textContent (zero innerHTML).

import {
  DEFAULT_CONFIDENCE_THRESHOLD,
  ID2LABEL,
  MAX_POSITION_EMBEDDINGS,
  NUM_LABELS,
  STAGE1_DTYPE,
  STAGE1_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./openmed-disease-core.mjs";

const DISEASE_WORKER_URL = new URL("./worker.js", import.meta.url);
// Multi-model Stage 1 reuses the published Clinical DeID-BERT worker directly.
const DEID_WORKER_URL = new URL("../deid-bert-i2b2/worker.js", import.meta.url);

export function makeDisposedError(reason = "Model released from memory") {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") await globalThis.scheduler.yield();
  else await new Promise((resolve) => setTimeout(resolve, 0));
}

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
    this.info = null;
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
      ? this._workerFactory(this._url)
      : new Worker(this._url, { type: "module" });
    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardown(err);
    };
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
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
          // Ignore teardown errors when worker is closing.
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore terminate errors.
      }
    }
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    const queued = this._queue;
    this._queue = [];
    for (const item of [...waiters, ...pending, ...queued]) item.reject(err);
  }

  _pump() {
    while (this._inFlight == null && this._queue.length && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        this.worker.postMessage(job.payload);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _settle(id, fn) {
    const job = this._pending.get(id);
    if (!job) return;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    fn(job);
    this._pump();
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.info = { ...msg };
      delete this.info.type;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this.info);
      this._pump();
    } else if (msg.type === "result") {
      if (msg.id != null) this._settle(msg.id, (job) => job.resolve(msg));
    } else if (msg.type === "error") {
      const err = new Error(msg.message || `${this._name} worker error`);
      if (msg.id != null) this._settle(msg.id, (job) => job.reject(err));
      else if (!this.ready || this._loadWaiters.length) this._teardown(err);
      else if (this._inFlight != null) this._settle(this._inFlight, (job) => job.reject(err));
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.info);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  _enqueue(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this._name} is not initialised yet.`));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { ...payload, id }, resolve, reject });
      this._pump();
    });
  }

  dispose(reason = `${this._name} released from memory`) {
    this._teardown(makeDisposedError(reason), { sendDispose: true });
  }
}

/** OpenMed DiseaseDetect BioMed 335M client (./worker.js, WASM q8, 336.51 MB). */
export class OpenMedDiseaseEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: DISEASE_WORKER_URL, name: "OpenMed DiseaseDetect 335M" });
    this.info = {
      device: "wasm",
      dtype: WASM_DTYPE,
      sizeMB: WASM_SIZE_MB,
      numLabels: NUM_LABELS,
      id2label: ID2LABEL,
      maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
    };
  }

  analyze(
    text,
    {
      minScore = DEFAULT_CONFIDENCE_THRESHOLD,
      repairOrphanI = true,
      mergeSubwordO = true,
      bridgeHyphens = true,
      includeLogits = false,
    } = {},
  ) {
    return this._enqueue({
      type: "analyze",
      text: String(text ?? ""),
      minScore: minScore ?? DEFAULT_CONFIDENCE_THRESHOLD,
      repairOrphanI: Boolean(repairOrphanI),
      mergeSubwordO: Boolean(mergeSubwordO),
      bridgeHyphens: Boolean(bridgeHyphens),
      includeLogits: Boolean(includeLogits),
    });
  }

  analyzeBatch(
    texts,
    {
      minScore = DEFAULT_CONFIDENCE_THRESHOLD,
      repairOrphanI = true,
      mergeSubwordO = true,
      bridgeHyphens = true,
    } = {},
  ) {
    const list = (Array.isArray(texts) ? texts : [texts]).map((t) => String(t ?? ""));
    return this._enqueue({
      type: "analyzeBatch",
      texts: list,
      minScore: minScore ?? DEFAULT_CONFIDENCE_THRESHOLD,
      repairOrphanI: Boolean(repairOrphanI),
      mergeSubwordO: Boolean(mergeSubwordO),
      bridgeHyphens: Boolean(bridgeHyphens),
    });
  }
}

/** Reused Stage 1 Clinical DeID-BERT client (../deid-bert-i2b2/worker.js, WASM q8, 108.51 MB). */
export class DeidBertStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: DEID_WORKER_URL, name: "Clinical DeID-BERT (i2b2)" });
    this.info = {
      device: "wasm",
      dtype: STAGE1_DTYPE,
      sizeMB: STAGE1_SIZE_MB,
      maxTokens: MAX_POSITION_EMBEDDINGS,
    };
  }

  analyze(text, { minScore = 0.5 } = {}) {
    return this._enqueue({
      type: "analyze",
      text: String(text ?? ""),
      minScore: minScore ?? 0.5,
    });
  }
}

// ── Tracked Blob downloads ────────────────────────────────────────────────────

const pendingDownloadUrls = new Set();

export function triggerTextDownload(content, filename, mime = "text/plain;charset=utf-8") {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingDownloadUrls.delete(url)) {
      try {
        URL.revokeObjectURL(url);
      } catch {
        // ignore
      }
    }
  }, 60_000);
}

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // ignore
    }
  }
  pendingDownloadUrls.clear();
}

// ── Effortless Input UX (file upload, bubbling drag-drop, window paste) ──

const ACCEPTED_EXTENSIONS = new Set(["txt", "md", "markdown", "csv", "jsonl", "ndjson", "json"]);

export function isAcceptedTextFile(file) {
  if (!file) return false;
  const name = String(file.name || "");
  const ext = name.includes(".") ? name.split(".").pop().toLowerCase() : "";
  if (ACCEPTED_EXTENSIONS.has(ext)) return true;
  const type = String(file.type || "").toLowerCase();
  return type.startsWith("text/") || type === "application/json" || type === "application/x-ndjson";
}

export async function readUploadedTextFile(file, { maxBytes = 2_097_152 } = {}) {
  if (!file) throw new Error("No file selected.");
  if (!isAcceptedTextFile(file)) {
    throw new Error(
      `Unsupported file “${file.name}”. Please choose a .txt, .md, .csv, .jsonl, or .json file.`,
    );
  }
  if (file.size > maxBytes) {
    throw new Error(
      `“${file.name}” is ${(file.size / 1024).toFixed(0)} KB — please choose a file under ${
        Math.round(maxBytes / 1024)
      } KB.`,
    );
  }
  const text = await file.text();
  if (!text.trim()) throw new Error(`“${file.name}” is empty.`);
  return text;
}

/**
 * Wire drag-and-drop with normal bubbling, and wire <input type="file"> change.
 */
export function wireDropzone(zone, fileInput, { onFiles, onReject } = {}) {
  if (!zone) return () => {};
  let dragDepth = 0;

  const onEnter = (e) => {
    e.preventDefault();
    dragDepth += 1;
    zone.classList.add("is-dragover");
  };
  const onOver = (e) => {
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    zone.classList.add("is-dragover");
  };
  const onLeave = (e) => {
    e.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) zone.classList.remove("is-dragover");
  };
  const onDrop = (e) => {
    e.preventDefault();
    dragDepth = 0;
    zone.classList.remove("is-dragover");
    const files = [...(e.dataTransfer?.files || [])];
    if (!files.length) return;
    const valid = files.filter(isAcceptedTextFile);
    if (!valid.length) {
      onReject?.(
        `Unsupported file type (${files[0].name}). Drop a .txt, .md, .csv, .jsonl, or .json file.`,
      );
      return;
    }
    onFiles?.(valid);
  };

  zone.addEventListener("dragenter", onEnter);
  zone.addEventListener("dragover", onOver);
  zone.addEventListener("dragleave", onLeave);
  zone.addEventListener("drop", onDrop);

  const onChange = () => {
    const files = [...(fileInput?.files || [])];
    if (fileInput) fileInput.value = "";
    if (!files.length) return;
    const valid = files.filter(isAcceptedTextFile);
    if (!valid.length) {
      onReject?.(
        `Unsupported file type (${
          files[0].name
        }). Choose a .txt, .md, .csv, .jsonl, or .json file.`,
      );
      return;
    }
    onFiles?.(valid);
  };
  if (fileInput) fileInput.addEventListener("change", onChange);

  return () => {
    zone.removeEventListener("dragenter", onEnter);
    zone.removeEventListener("dragover", onOver);
    zone.removeEventListener("dragleave", onLeave);
    zone.removeEventListener("drop", onDrop);
    if (fileInput) fileInput.removeEventListener("change", onChange);
  };
}

/**
 * Window paste handler checking `!e.defaultPrevented`, `isBusy()`, and editable targets.
 */
export function wireWindowPaste(
  { onFiles = null, onText = null } = {},
  {
    isBusy = () => false,
    win = typeof window !== "undefined" ? window : null,
    doc = typeof document !== "undefined" ? document : null,
  } = {},
) {
  const target = win && typeof win.addEventListener === "function" ? win : doc;
  if (!target || typeof target.addEventListener !== "function") return () => {};

  const onPaste = (e) => {
    if (e.defaultPrevented || isBusy()) return;
    const active = doc?.activeElement;
    if (
      active &&
      (active.tagName === "INPUT" ||
        active.tagName === "TEXTAREA" ||
        active.tagName === "SELECT" ||
        active.isContentEditable) &&
      active.type !== "file"
    ) {
      return;
    }
    const cd = e.clipboardData;
    if (!cd) return;
    const files = [];
    if (cd.items?.length) {
      for (const item of cd.items) {
        if (item.kind === "file") {
          const f = item.getAsFile?.();
          if (f && isAcceptedTextFile(f)) files.push(f);
        }
      }
    }
    if (!files.length && cd.files?.length) {
      for (const f of cd.files) {
        if (isAcceptedTextFile(f)) files.push(f);
      }
    }
    if (files.length && onFiles) {
      e.preventDefault();
      onFiles(files.slice(0, 1));
      return;
    }
    const text = cd.getData?.("text/plain");
    if (text && text.trim() && onText) {
      e.preventDefault();
      onText(text);
    }
  };

  target.addEventListener("paste", onPaste);
  return () => target.removeEventListener("paste", onPaste);
}

// ── XSS-safe DOM builders & Custom Highlight API ──────────────────────────────

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class" || k === "className") node.className = v;
    else if (k === "text" || k === "textContent") node.textContent = String(v);
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child == null || child === false) continue;
    node.append(
      typeof child === "string" || typeof child === "number"
        ? document.createTextNode(String(child))
        : child,
    );
  }
  return node;
}

/**
 * Render clinical/biomedical text with semantic <mark> DISEASE spans and score/BIO tooltips.
 */
export function renderHighlightedDiseases(container, text, spans) {
  if (!container) return;
  const src = String(text ?? "");
  const frag = document.createDocumentFragment();
  const ordered = (Array.isArray(spans) ? spans : [])
    .filter((s) => s.start != null && s.end != null && s.end > s.start)
    .slice()
    .sort((a, b) => a.start - b.start);

  let cursor = 0;
  for (const s of ordered) {
    if (s.start < cursor) continue;
    if (s.start > cursor) frag.append(document.createTextNode(src.slice(cursor, s.start)));
    const pct = Number.isFinite(Number(s.score)) ? (s.score * 100).toFixed(1) : "0.0";
    frag.append(
      el(
        "mark",
        {
          class: `om-mark${s.repairedOrphanI ? " is-repaired" : ""}`,
          title: `DISEASE · ${pct}% · ${s.bioPattern || "BIO"}`,
        },
        [
          src.slice(s.start, s.end),
          el("span", { class: "om-tag", text: `DISEASE ${pct}%` }),
        ],
      ),
    );
    cursor = s.end;
  }
  if (cursor < src.length) frag.append(document.createTextNode(src.slice(cursor)));
  container.replaceChildren(frag);
}

/**
 * Apply transient CSS Custom Highlight API range focus inside a rendered container (TreeWalker + Range),
 * falling back cleanly when CSS.highlights is unsupported.
 */
export function applyCustomFocusHighlight(container, needle, name = "openmed-disease-focus") {
  if (typeof CSS === "undefined" || !CSS.highlights) return 0;
  CSS.highlights.delete(name);
  const query = String(needle ?? "").trim().toLowerCase();
  if (!container || !query) return 0;

  const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT);
  const ranges = [];
  let node = walker.nextNode();
  while (node) {
    if (!node.parentElement?.classList?.contains("om-tag")) {
      const hay = (node.textContent || "").toLowerCase();
      let idx = hay.indexOf(query);
      while (idx >= 0) {
        const range = new Range();
        range.setStart(node, idx);
        range.setEnd(node, idx + query.length);
        ranges.push(range);
        idx = hay.indexOf(query, idx + query.length);
      }
    }
    node = walker.nextNode();
  }
  if (ranges.length) {
    CSS.highlights.set(name, new Highlight(...ranges));
  }
  return ranges.length;
}

/**
 * Render PHI-highlighted text (Stage 1 Clinical DeID-BERT output).
 */
export function renderHighlightedPhi(container, text, spans) {
  if (!container) return;
  const src = String(text ?? "");
  const frag = document.createDocumentFragment();
  const ordered = (Array.isArray(spans) ? spans : [])
    .filter((s) => s.start != null && s.end != null && s.end > s.start)
    .slice()
    .sort((a, b) => a.start - b.start);

  let cursor = 0;
  for (const s of ordered) {
    if (s.start < cursor) continue;
    if (s.start > cursor) frag.append(document.createTextNode(src.slice(cursor, s.start)));
    frag.append(
      el(
        "mark",
        {
          class: "om-mark-phi",
          title: `HIPAA PHI ${s.type} · ${((s.score || 0) * 100).toFixed(1)}%`,
        },
        [
          src.slice(s.start, s.end),
          el("span", { class: "om-tag", text: s.type }),
        ],
      ),
    );
    cursor = s.end;
  }
  if (cursor < src.length) frag.append(document.createTextNode(src.slice(cursor)));
  container.replaceChildren(frag);
}

/**
 * Render per-token BIO WordPiece chips.
 */
export function renderBioTokenStrip(
  container,
  tokens,
  { includeO = false, maxDisplay = 140 } = {},
) {
  if (!container) return;
  const filtered = includeO ? tokens || [] : (tokens || []).filter((t) => t.prefix !== "O");
  if (!filtered.length) {
    container.replaceChildren(
      el("p", { class: "muted", text: "No DISEASE-tagged WordPiece tokens detected." }),
    );
    return;
  }
  const shown = filtered.slice(0, maxDisplay);
  const nodes = shown.map((t) => {
    const isO = t.prefix === "O";
    const pct = Number.isFinite(t.score) ? `${(t.score * 100).toFixed(0)}%` : "NaN";
    return el(
      "span",
      {
        class: `om-tok ${isO ? "is-o" : t.prefix === "B" ? "is-b" : "is-i"}`,
        title: `${t.word} -> ${t.entity} (${pct})`,
      },
      [
        el("span", { class: "om-tok-w", text: t.word }),
        el("span", { class: "om-tok-e", text: t.entity }),
        el("span", { class: "om-tok-s", text: pct }),
      ],
    );
  });
  if (filtered.length > shown.length) {
    nodes.push(
      el("span", { class: "om-tok is-o", text: `+${filtered.length - shown.length} more` }),
    );
  }
  container.replaceChildren(...nodes);
}

/**
 * Render per-token raw logits & 3-class probabilities (`O`, `B-DISEASE`, `I-DISEASE`).
 */
export function renderTokenLogitTable(tbody, tokens, { includeO = false, maxDisplay = 100 } = {}) {
  if (!tbody) return;
  const filtered = includeO ? tokens || [] : (tokens || []).filter((t) => t.prefix !== "O");
  if (!filtered.length) {
    tbody.replaceChildren(
      el(
        "tr",
        {},
        el("td", {
          colspan: "7",
          class: "muted",
          text: "No matching WordPiece tokens to inspect.",
        }),
      ),
    );
    return;
  }
  const rows = filtered.slice(0, maxDisplay).map((t) => {
    const l = Array.isArray(t.logits) && t.logits.length >= 3 ? t.logits : null;
    const p = Array.isArray(t.probs) && t.probs.length >= 3 ? t.probs : null;
    const fmtClass = (idx) => {
      if (!l || !p) return "–";
      return `${(p[idx] * 100).toFixed(1)}% (${l[idx].toFixed(2)})`;
    };
    const isO = t.prefix === "O";
    return el("tr", {}, [
      el("td", { class: "om-mono", text: String(t.index) }),
      el("td", { class: "om-mono", text: t.word }),
      el(
        "td",
        {},
        el("span", {
          class: `om-pill ${isO ? "" : t.prefix === "B" ? "is-good" : "is-accent"}`,
          text: t.entity,
        }),
      ),
      el("td", {
        class: "om-mono",
        text: Number.isFinite(t.score) ? `${(t.score * 100).toFixed(1)}%` : "NaN",
      }),
      el("td", { class: "om-mono", text: fmtClass(0) }),
      el("td", { class: "om-mono", text: fmtClass(1) }),
      el("td", { class: "om-mono", text: fmtClass(2) }),
    ]);
  });
  tbody.replaceChildren(...rows);
}
