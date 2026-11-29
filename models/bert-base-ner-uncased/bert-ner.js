// BERT-Base Uncased NER front-end: lifecycle-safe Web Worker client, unified drop/paste/file
// upload bindings, DOM-only renderers (zero innerHTML), and theme-aware Knowledge Graph canvas.

import {
  DEFAULT_STRATEGY,
  ENTITY_META,
  ID2LABEL,
  NUM_LABELS,
  typeMassFromProbs,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./bert-ner-core.mjs";

const NER_WORKER_URL = new URL("./worker.js", import.meta.url);

export function makeDisposedError(message = "BERT-Base Uncased NER released from memory") {
  const err = new Error(message);
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.isDisposed === true);
}

/** Yield to the main thread between heavy DOM slices (scheduler.yield with setTimeout fallback). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

// ── 1. Lifecycle-safe FIFO Web Worker client ─────────────────────────────────

export class BertNerEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.numLabels = NUM_LABELS;
    this.id2label = ID2LABEL;
    this.doLowerCase = true;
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
      ? this._workerFactory(NER_WORKER_URL)
      : new Worker(NER_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || "BERT-Base Uncased NER worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("BERT-Base Uncased NER worker sent an unreadable message"));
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
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const waiter of waiters) waiter.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const job of pending) job.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const job of queued) job.reject(err);
  }

  _pumpQueue() {
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    try {
      this.worker.postMessage(job.payload);
    } catch (err) {
      this._pending.delete(job.id);
      this._inFlight = null;
      job.reject(err instanceof Error ? err : new Error(String(err)));
      this._pumpQueue();
    }
  }

  _settle(id, fn) {
    const job = this._pending.get(id);
    if (!job) return;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    fn(job);
    this._pumpQueue();
  }

  _readyInfo() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      numLabels: this.numLabels,
      id2label: this.id2label,
      doLowerCase: this.doLowerCase,
    };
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
      this.numLabels = msg.numLabels ?? NUM_LABELS;
      if (msg.id2label) this.id2label = msg.id2label;
      if (typeof msg.doLowerCase === "boolean") this.doLowerCase = msg.doLowerCase;
      const info = this._readyInfo();
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      this._settle(msg.id, (job) => job.resolve(msg));
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "BERT-Base Uncased NER worker error");
      if (msg.id != null && this._pending.has(msg.id)) {
        this._settle(msg.id, (job) => job.reject(err));
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(err);
      } else if (this._inFlight != null) {
        this._settle(this._inFlight, (job) => job.reject(err));
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._readyInfo());
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  extract(text, { withProbs = true, strategy = DEFAULT_STRATEGY } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("BERT-Base Uncased NER is not initialised yet."));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: {
          type: "extract",
          id,
          text: String(text ?? ""),
          withProbs: Boolean(withProbs),
          strategy,
        },
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  dispose(reason = "BERT-Base Uncased NER released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. DOM-only builders (ZERO innerHTML) ────────────────────────────────────

export function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent" || k === "text") node.textContent = String(v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) {
        if (dv != null) node.dataset[dk] = String(dv);
      }
    } else if (k === "style" && typeof v === "object") {
      for (const [sk, sv] of Object.entries(v)) {
        if (sv != null) node.style.setProperty(sk, String(sv));
      }
    } else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (k in node && !k.includes("-") && k !== "list" && k !== "role") {
      node[k] = v;
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
    }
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
 * Render annotated entity spans using semantic <mark> + visible type/confidence badge.
 * When `onSelectSpan` is provided, each span is keyboard-focusable and clickable.
 */
export function renderHighlighted(
  container,
  text,
  spans,
  {
    showTags = true,
    emptyText = "No text yet.",
    selectedIndex = -1,
    onSelectSpan = null,
  } = {},
) {
  const src = String(text ?? "");
  if (!src.trim()) {
    container.replaceChildren(el("span", { className: "muted", textContent: emptyText }));
    return;
  }

  const sorted = (Array.isArray(spans) ? spans : [])
    .filter((s) => s && Number.isFinite(s.start) && Number.isFinite(s.end) && s.end > s.start)
    .slice()
    .sort((a, b) => a.start - b.start);

  const frag = document.createDocumentFragment();
  let cursor = 0;

  sorted.forEach((s, idx) => {
    if (s.start < cursor) return;
    if (s.start > cursor) frag.append(document.createTextNode(src.slice(cursor, s.start)));
    const meta = ENTITY_META[s.type] || { cls: "misc", label: s.type };
    const pct = Math.round((s.score ?? 0) * 100);
    const spanText = src.slice(s.start, s.end);
    const badge = showTags
      ? el("span", { className: "bn-tag", textContent: `${s.type} ${pct}%` })
      : null;

    if (typeof onSelectSpan === "function") {
      const btn = el(
        "button",
        {
          type: "button",
          className: `bn-mark-btn bn-${meta.cls}${idx === selectedIndex ? " is-selected" : ""}`,
          "aria-pressed": String(idx === selectedIndex),
          title: `${meta.label} (${s.type}) · ${
            (s.score * 100).toFixed(1)
          }% · chars [${s.start}, ${s.end})`,
          onclick: () => onSelectSpan(s, idx),
        },
        [
          el("mark", { className: `bn-mark bn-${meta.cls}` }, [
            document.createTextNode(spanText),
            badge,
          ]),
        ],
      );
      frag.append(btn);
    } else {
      const mark = el(
        "mark",
        {
          className: `bn-mark bn-${meta.cls}`,
          title: `${meta.label} (${s.type}) · ${(s.score * 100).toFixed(1)}%`,
        },
        [document.createTextNode(spanText), badge],
      );
      frag.append(mark);
    }
    cursor = s.end;
  });

  if (cursor < src.length) frag.append(document.createTextNode(src.slice(cursor)));
  container.replaceChildren(frag);
}

export function renderRedacted(
  container,
  redactedObj,
  { emptyText = "Run NER to preview redaction." } = {},
) {
  if (!redactedObj || !redactedObj.redactedText) {
    container.replaceChildren(el("span", { className: "muted", textContent: emptyText }));
    return;
  }
  const src = redactedObj.redactedText;
  const reps = redactedObj.replacements || [];
  if (!reps.length) {
    container.replaceChildren(document.createTextNode(src));
    return;
  }
  const frag = document.createDocumentFragment();
  // Walk original offsets converted to redacted offsets.
  let origCursor = 0;
  let redCursor = 0;
  for (const r of reps) {
    const gapLen = Math.max(0, r.start - origCursor);
    if (gapLen > 0) {
      frag.append(document.createTextNode(src.slice(redCursor, redCursor + gapLen)));
      redCursor += gapLen;
    }
    const meta = ENTITY_META[r.type] || { cls: "misc" };
    const repSlice = src.slice(redCursor, redCursor + r.replacement.length);
    frag.append(
      el("span", {
        className: `bn-redact bn-${meta.cls}`,
        title: `Redacted ${r.type}: "${r.original}" (${(r.score * 100).toFixed(1)}%)`,
        textContent: repSlice,
      }),
    );
    redCursor += r.replacement.length;
    origCursor = r.end;
  }
  if (redCursor < src.length) frag.append(document.createTextNode(src.slice(redCursor)));
  container.replaceChildren(frag);
}

export function renderTokenTable(tbody, tokens, { id2label = ID2LABEL, limit = 160 } = {}) {
  const list = Array.isArray(tokens) ? tokens.slice(0, limit) : [];
  if (!list.length) {
    tbody.replaceChildren(
      el("tr", {}, el("td", { colSpan: 6, className: "muted", textContent: "No tokens yet." })),
    );
    return;
  }
  const rows = list.map((t) => {
    const meta = ENTITY_META[t.entityType];
    const badgeCls = meta ? `bn-bio bn-${meta.cls}` : "bn-bio is-o";
    let top3Text = "–";
    if (Array.isArray(t.probs) && t.probs.length) {
      const ranked = t.probs
        .map((p, i) => ({ label: id2label[i] ?? String(i), p }))
        .sort((a, b) => b.p - a.p)
        .slice(0, 3);
      top3Text = ranked.map((x) => `${x.label} ${(x.p * 100).toFixed(1)}%`).join(" · ");
    } else if (t.probs == null) {
      const mass = typeMassFromProbs([], id2label);
      void mass;
    }
    return el("tr", {}, [
      el("td", { className: "bn-mono", textContent: String(t.index) }),
      el("td", { className: "bn-mono", textContent: t.word }),
      el("td", {}, el("span", { className: badgeCls, textContent: t.entity })),
      el("td", { className: "bn-mono", textContent: `${(t.score * 100).toFixed(1)}%` }),
      el("td", {
        className: "bn-mono",
        textContent: t.start != null ? `[${t.start}, ${t.end})` : "–",
      }),
      el("td", { className: "bn-mono muted", textContent: top3Text }),
    ]);
  });
  tbody.replaceChildren(...rows);
}

// ── 3. Theme-aware Knowledge Graph Canvas (Zero Hex) ─────────────────────────

function readThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bgRaised: get("--bg-raised", "Canvas"),
    bgSecondary: get("--bg-secondary", "Canvas"),
    border: get("--border", "GrayText"),
    color: get("--color", "CanvasText"),
    muted: get("--muted", "GrayText"),
    accent: get("--accent", "Highlight"),
    good: get("--good", "Highlight"),
    warn: get("--warn", "Highlight"),
    bad: get("--bad", "Mark"),
    mono: get("--font-mono", "ui-monospace, monospace"),
    body: get("--font-body", "system-ui, sans-serif"),
  };
}

export function drawKnowledgeGraph(canvas, graph, { selectedNodeId = null } = {}) {
  if (!canvas) return [];
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(280, Math.round(rect.width || 640));
  const h = Math.max(240, Math.round(rect.height || 320));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return [];

  const t = readThemeTokens();
  const typeColor = {
    PER: t.accent,
    ORG: t.good,
    LOC: t.warn,
    MISC: t.bad,
  };

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const nodes = graph?.nodes || [];
  const edges = graph?.edges || [];

  if (!nodes.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `13px ${t.mono}`;
    ctx.textAlign = "center";
    ctx.fillText("Run Stage 1 → Stage 2 to extract entities into a graph.", w / 2, h / 2);
    ctx.restore();
    return [];
  }

  const padX = 64;
  const padY = 44;
  const placed = nodes.map((n) => ({
    ...n,
    px: padX + n.x * (w - padX * 2),
    py: padY + n.y * (h - padY * 2),
    r: Math.min(22, 11 + n.mentions * 2),
  }));
  const byId = new Map(placed.map((n) => [n.id, n]));

  // Draw edges
  for (const e of edges) {
    const a = byId.get(e.source);
    const b = byId.get(e.target);
    if (!a || !b) continue;
    const isSel = selectedNodeId && (a.id === selectedNodeId || b.id === selectedNodeId);
    ctx.strokeStyle = isSel ? t.accent : t.border;
    ctx.lineWidth = isSel ? 2.5 : Math.min(3, 1 + e.weight * 0.6);
    ctx.beginPath();
    ctx.moveTo(a.px, a.py);
    ctx.lineTo(b.px, b.py);
    ctx.stroke();
  }

  // Draw nodes + labels
  for (const n of placed) {
    const col = typeColor[n.type] || t.accent;
    const isSel = n.id === selectedNodeId;
    ctx.fillStyle = t.bgSecondary;
    ctx.beginPath();
    ctx.arc(n.px, n.py, n.r, 0, Math.PI * 2);
    ctx.fill();

    ctx.lineWidth = isSel ? 3.5 : 2;
    ctx.strokeStyle = col;
    ctx.stroke();

    if (isSel) {
      ctx.lineWidth = 2;
      ctx.strokeStyle = t.color;
      ctx.beginPath();
      ctx.arc(n.px, n.py, n.r + 5, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.fillStyle = col;
    ctx.font = `700 10px ${t.mono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(n.type, n.px, n.py);

    ctx.fillStyle = t.color;
    ctx.font = `600 12px ${t.body}`;
    ctx.textBaseline = "top";
    const lbl = n.label.length > 22 ? `${n.label.slice(0, 20)}…` : n.label;
    ctx.fillText(lbl, n.px, n.py + n.r + 5);
  }

  ctx.restore();
  return placed;
}

// ── 4. Effortless Input: File + Drag-Drop (no stopPropagation) + Window Paste ──

export async function readTextFile(file, { maxBytes = 2_097_152 } = {}) {
  if (!file) throw new Error("No file selected.");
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
 * Bind file input, accessible drag-drop (allowing event bubbling), capture-phase window drop/dragend
 * cleanup, and window paste respecting e.defaultPrevented and editable targets.
 */
export function bindTextDropAndPaste({
  input,
  dropZone,
  onFiles,
  onTextPaste = null,
  isLocked = () => false,
  onError = () => {},
}) {
  const clearHover = () => dropZone?.classList.remove("is-dragover");

  const onInputChange = async () => {
    const files = [...(input?.files || [])];
    if (input) input.value = "";
    if (!files.length) return;
    if (isLocked()) {
      onError("Wait for the active run or file read to finish before uploading.");
      return;
    }
    await onFiles?.(files, "file");
  };

  const onDragEnter = (e) => {
    e.preventDefault();
    if (!isLocked()) dropZone?.classList.add("is-dragover");
  };
  const onDragOver = (e) => {
    e.preventDefault();
    if (!isLocked()) dropZone?.classList.add("is-dragover");
  };
  const onDragLeave = (e) => {
    if (!e.relatedTarget || !dropZone?.contains(e.relatedTarget)) clearHover();
  };
  const onDrop = async (e) => {
    e.preventDefault();
    clearHover();
    if (isLocked()) {
      onError("Wait for the active run or file read to finish before dropping files.");
      return;
    }
    const files = [...(e.dataTransfer?.files || [])];
    if (files.length) await onFiles?.(files, "drop");
  };

  const onPaste = async (e) => {
    if (e.defaultPrevented || isLocked()) return;
    const files = [...(e.clipboardData?.files || [])];
    if (files.length) {
      e.preventDefault();
      await onFiles?.(files, "paste");
      return;
    }
    const target = e.target;
    const isEditable = target instanceof HTMLElement &&
      (target.tagName === "INPUT" ||
        target.tagName === "TEXTAREA" ||
        target.tagName === "SELECT" ||
        target.isContentEditable);
    if (isEditable || !onTextPaste) return;
    const txt = e.clipboardData?.getData("text/plain") || "";
    if (txt.trim()) {
      e.preventDefault();
      await onTextPaste(txt);
    }
  };

  input?.addEventListener("change", onInputChange);
  dropZone?.addEventListener("dragenter", onDragEnter);
  dropZone?.addEventListener("dragover", onDragOver);
  dropZone?.addEventListener("dragleave", onDragLeave);
  dropZone?.addEventListener("drop", onDrop);
  window.addEventListener("drop", clearHover, true);
  window.addEventListener("dragend", clearHover, true);
  window.addEventListener("paste", onPaste);

  return () => {
    input?.removeEventListener("change", onInputChange);
    dropZone?.removeEventListener("dragenter", onDragEnter);
    dropZone?.removeEventListener("dragover", onDragOver);
    dropZone?.removeEventListener("dragleave", onDragLeave);
    dropZone?.removeEventListener("drop", onDrop);
    window.removeEventListener("drop", clearHover, true);
    window.removeEventListener("dragend", clearHover, true);
    window.removeEventListener("paste", onPaste);
  };
}

// ── 5. Tracked Blob downloads & clipboard ────────────────────────────────────

const pendingDownloads = new Set();

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const entry = { url, timer: 0 };
  entry.timer = setTimeout(() => {
    pendingDownloads.delete(entry);
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Already revoked.
    }
  }, 4000);
  pendingDownloads.add(entry);
  return url;
}

export function revokePendingDownloads() {
  for (const entry of pendingDownloads) {
    clearTimeout(entry.timer);
    try {
      URL.revokeObjectURL(entry.url);
    } catch {
      // Ignore revoke error.
    }
  }
  pendingDownloads.clear();
}

export async function copyToClipboard(text) {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(String(text ?? ""));
    return true;
  }
  throw new Error("Clipboard API unavailable in this browser context.");
}
