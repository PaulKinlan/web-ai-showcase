// Interactive dual-worker controller for /showcases/rag-workbench/
// (Local Hybrid Search & Rerank Workbench).
//
// Chains TWO existing local workers with ZERO weight duplication (~46 MB total):
//   Stage 1: ../../models/minilm-embeddings/worker.js (Xenova/all-MiniLM-L6-v2, ~23 MB q8 WASM)
//   Stage 2: ../../models/ms-marco-reranker/worker.js (Xenova/ms-marco-MiniLM-L-6-v2, ~23 MB q8 WASM)
//
// Zero DOM access at module top-level so Node unit tests can directly import and verify
// EmbedStageClient and RerankStageClient lifecycle invariants without a browser.

import {
  chunkText,
  computeCorpusSignature,
  CORPORA,
  cosineSimilarity,
  DEFAULT_CHUNK_OPTS,
  EMBED_MODEL_ID,
  estimateTokens,
  fitPca2D,
  formatBenchmarkCsv,
  formatBenchmarkJson,
  formatBenchmarkMarkdown,
  formatDeltaLabel,
  fuseRankings,
  getCorpusById,
  hitTestConstellation,
  parseUploadedCorpus,
  projectConstellationLayout,
  RERANK_MODEL_ID,
  scoreBm25,
} from "./workbench-core.mjs";

const EMBED_WORKER_URL = new URL("../../models/minilm-embeddings/worker.js", import.meta.url);
const RERANK_WORKER_URL = new URL("../../models/ms-marco-reranker/worker.js", import.meta.url);
const SVG_NS = "http://www.w3.org/2000/svg";
export const RERANK_BATCH_SIZE = 32;

/**
 * Score EVERY chunk honestly through the FIFO cross-encoder client in bounded batches
 * (e.g. 32 pairs/batch -> at most 2 sequential calls for a 48-chunk custom corpus).
 * Never stamps synthetic fallback logits; fails closed if a batch omits any chunk.
 */
export async function rerankAllChunksInBatches(
  client,
  query,
  chunks,
  { batchSize = RERANK_BATCH_SIZE } = {},
) {
  const list = Array.isArray(chunks) ? chunks : [];
  if (list.length === 0) {
    return { byIndex: [], ms: 0, scoredCount: 0, batches: 0 };
  }
  const safeBatch = Math.max(1, Math.round(Number(batchSize) || RERANK_BATCH_SIZE));
  const byIndex = new Array(list.length);
  let totalMs = 0;
  let batches = 0;

  for (let offset = 0; offset < list.length; offset += safeBatch) {
    const slice = list.slice(offset, offset + safeBatch);
    const passages = slice.map((c) => `${c.title}: ${c.text}`);
    const res = await client.rerank(query, passages);
    totalMs += Number.isFinite(res?.ms) ? res.ms : 0;
    batches++;
    for (const item of res?.results || []) {
      const globalIdx = offset + item.idx;
      if (globalIdx >= offset && globalIdx < offset + slice.length) {
        byIndex[globalIdx] = { idx: globalIdx, logit: item.logit, prob: item.prob };
      }
    }
  }

  for (let i = 0; i < list.length; i++) {
    if (!byIndex[i] || !Number.isFinite(byIndex[i].logit)) {
      throw new Error(`MS MARCO MiniLM returned incomplete scores (missing chunk index ${i}).`);
    }
  }

  return { byIndex, ms: totalMs, scoredCount: list.length, batches };
}

function createDisposedError(message) {
  const err = new Error(message);
  err.code = "DISPOSED";
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.code === "DISPOSED");
}

// ── Lifecycle-Safe FIFO-Serialized Local Worker Clients ─────────────────────────────────────────
// Neither upstream worker maintains an internal opQueue or handles { type: "dispose" }.
// Both clients strictly serialize outbound { type: "run" } calls FIFO, coalesce concurrent load()
// calls, tear down cleanly on worker error/messageerror/load-phase error (so Retry starts fresh),
// guard every handler by worker identity, and terminate workers immediately on dispose().

export class EmbedStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.onProgress = null;
    this.disposeSeq = 0;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._running = false;
    this._runQueue = [];
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(EMBED_WORKER_URL)
      : new Worker(EMBED_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      try {
        worker.terminate();
      } catch { /* ignore */ }
      this.worker = null;
      this.ready = false;
      this._loading = false;
      this._rejectAll(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "all-MiniLM-L6-v2 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("all-MiniLM-L6-v2 worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _rejectAll(err) {
    this._running = false;

    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);

    const queued = this._runQueue;
    this._runQueue = [];
    for (const q of queued) q.reject(err);
  }

  _drainRunQueue() {
    while (!this._running && this._runQueue.length > 0) {
      const next = this._runQueue.shift();
      if (this.worker !== next.worker || !this.ready) {
        next.reject(
          createDisposedError("all-MiniLM-L6-v2 was released before this embedding run started."),
        );
        continue;
      }
      this._running = true;
      const id = ++this._id;
      this._pending.set(id, { resolve: next.resolve, reject: next.reject });
      try {
        next.worker.postMessage({ type: "run", id, texts: next.texts });
      } catch (err) {
        this._pending.delete(id);
        this._running = false;
        next.reject(err);
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const info = { device: this.device, modelId: EMBED_MODEL_ID };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
    } else if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        this._running = false;
        p.resolve(msg);
        this._drainRunQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "all-MiniLM-L6-v2 inference failed");
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._running = false;
        p.reject(err);
        this._drainRunQueue();
      } else {
        // Load-phase or unattributed worker error: terminate so createModelLoader Retry spawns clean
        if (this.worker === worker) {
          try {
            worker.terminate();
          } catch { /* ignore */ }
          this.worker = null;
        }
        this.ready = false;
        this._loading = false;
        this._rejectAll(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, modelId: EMBED_MODEL_ID });
    }
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          if (this.worker === worker) {
            try {
              worker.terminate();
            } catch { /* ignore */ }
            this.worker = null;
          }
          this.ready = false;
          this._loading = false;
          this._rejectAll(err);
        }
      }
    });
  }

  embed(texts) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("all-MiniLM-L6-v2 is not initialised yet."));
    }
    if (!Array.isArray(texts) || texts.length === 0) {
      return Promise.reject(new Error("At least one text string is required for embedding."));
    }
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._runQueue.push({ worker, texts, resolve, reject });
      this._drainRunQueue();
    });
  }

  async dispose() {
    this.disposeSeq++;
    const w = this.worker;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this._rejectAll(createDisposedError("all-MiniLM-L6-v2 released from memory"));
    if (!w) return;
    try {
      w.terminate();
    } catch { /* ignore teardown errors */ }
  }
}

export class RerankStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.onProgress = null;
    this.disposeSeq = 0;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._running = false;
    this._runQueue = [];
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(RERANK_WORKER_URL)
      : new Worker(RERANK_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      try {
        worker.terminate();
      } catch { /* ignore */ }
      this.worker = null;
      this.ready = false;
      this._loading = false;
      this._rejectAll(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "MS MARCO MiniLM worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("MS MARCO MiniLM worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _rejectAll(err) {
    this._running = false;

    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);

    const queued = this._runQueue;
    this._runQueue = [];
    for (const q of queued) q.reject(err);
  }

  _drainRunQueue() {
    while (!this._running && this._runQueue.length > 0) {
      const next = this._runQueue.shift();
      if (this.worker !== next.worker || !this.ready) {
        next.reject(
          createDisposedError("MS MARCO MiniLM was released before this rerank pass started."),
        );
        continue;
      }
      this._running = true;
      const id = ++this._id;
      this._pending.set(id, { resolve: next.resolve, reject: next.reject });
      try {
        next.worker.postMessage({ type: "run", id, query: next.query, passages: next.passages });
      } catch (err) {
        this._pending.delete(id);
        this._running = false;
        next.reject(err);
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const info = { device: this.device, modelId: RERANK_MODEL_ID };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
    } else if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        this._running = false;
        p.resolve(msg);
        this._drainRunQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "MS MARCO MiniLM reranking failed");
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._running = false;
        p.reject(err);
        this._drainRunQueue();
      } else {
        if (this.worker === worker) {
          try {
            worker.terminate();
          } catch { /* ignore */ }
          this.worker = null;
        }
        this.ready = false;
        this._loading = false;
        this._rejectAll(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, modelId: RERANK_MODEL_ID });
    }
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          if (this.worker === worker) {
            try {
              worker.terminate();
            } catch { /* ignore */ }
            this.worker = null;
          }
          this.ready = false;
          this._loading = false;
          this._rejectAll(err);
        }
      }
    });
  }

  rerank(query, passages) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("MS MARCO MiniLM is not initialised yet."));
    }
    if (!query || !Array.isArray(passages) || passages.length === 0) {
      return Promise.reject(
        new Error("A query and at least one passage are required for reranking."),
      );
    }
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._runQueue.push({ worker, query, passages, resolve, reject });
      this._drainRunQueue();
    });
  }

  async dispose() {
    this.disposeSeq++;
    const w = this.worker;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this._rejectAll(createDisposedError("MS MARCO MiniLM released from memory"));
    if (!w) return;
    try {
      w.terminate();
    } catch { /* ignore teardown errors */ }
  }
}

// ── File Download & Clipboard Helpers ───────────────────────────────────────────────────────────

const activeDownloadUrls = new Map();

function downloadTextFile(filename, text, mime) {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const timerId = setTimeout(() => {
    activeDownloadUrls.delete(url);
    URL.revokeObjectURL(url);
  }, 3000);
  activeDownloadUrls.set(url, timerId);
}

function revokeAllDownloadUrls() {
  for (const [url, timerId] of activeDownloadUrls) {
    clearTimeout(timerId);
    URL.revokeObjectURL(url);
  }
  activeDownloadUrls.clear();
}

async function copyToClipboard(text) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.append(ta);
  ta.select();
  const ok = document.execCommand("copy");
  ta.remove();
  if (!ok) throw new Error("Clipboard unavailable");
}

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v != null) el.setAttribute(k, String(v));
  }
  return el;
}

function resolveThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    color: get("--color", "#191816"),
    bg: get("--background", "#f9f8f4"),
    bgSecondary: get("--bg-secondary", "#f2efe8"),
    bgRaised: get("--bg-raised", "#ffffff"),
    border: get("--border", "#e2ddd3"),
    borderStrong: get("--border-strong", "#857e74"),
    muted: get("--muted", "#57534e"),
    accent: get("--accent", "#3f35e8"),
    accentInk: get("--accent-ink", "#ffffff"),
    good: get("--good", "#156c32"),
    warn: get("--warn", "#8a5a00"),
    bad: get("--bad", "#b42318"),
    fontMono: get("--font-mono", "ui-monospace, Menlo, monospace"),
    fontBody: get("--font-body", "system-ui, sans-serif"),
  };
}

function colorWithAlpha(cssColor, alpha) {
  const a = Math.max(0, Math.min(1, alpha));
  const c = cssColor.trim();
  if (/^#[0-9a-fA-F]{6}$/.test(c)) {
    const r = parseInt(c.slice(1, 3), 16);
    const g = parseInt(c.slice(3, 5), 16);
    const b = parseInt(c.slice(5, 7), 16);
    return `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
  }
  if (/^#[0-9a-fA-F]{3}$/.test(c)) {
    const r = parseInt(c[1] + c[1], 16);
    const g = parseInt(c[2] + c[2], 16);
    const b = parseInt(c[3] + c[3], 16);
    return `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
  }
  const rgbMatch = c.match(/^rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i);
  if (rgbMatch) {
    return `rgba(${rgbMatch[1]}, ${rgbMatch[2]}, ${rgbMatch[3]}, ${a.toFixed(3)})`;
  }
  return c;
}

function drawStar(ctx, cx, cy, outerR, innerR, points = 5) {
  ctx.beginPath();
  for (let i = 0; i < points * 2; i++) {
    const r = i % 2 === 0 ? outerR : innerR;
    const angle = (i * Math.PI) / points - Math.PI / 2;
    const x = cx + Math.cos(angle) * r;
    const y = cy + Math.sin(angle) * r;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
}

function drawWrappedCanvasText(ctx, text, x, y, maxWidth, lineHeight, maxLines = 3) {
  const words = String(text ?? "").split(/\s+/).filter(Boolean);
  if (words.length === 0) return y;
  const lines = [];
  let current = words[0];
  for (let i = 1; i < words.length; i++) {
    const candidate = `${current} ${words[i]}`;
    if (ctx.measureText(candidate).width <= maxWidth) {
      current = candidate;
    } else {
      lines.push(current);
      current = words[i];
      if (lines.length === maxLines - 1) {
        // Pack remaining words onto the final line (bounded by maxWidth in fillText)
        const tail = [current, ...words.slice(i + 1)].join(" ");
        current = tail;
        break;
      }
    }
  }
  lines.push(current);
  let curY = y;
  for (const line of lines.slice(0, maxLines)) {
    ctx.fillText(line, x, curY, maxWidth);
    curY += lineHeight;
  }
  return curY;
}

function appendHighlightedText(container, text, matchedTerms) {
  container.replaceChildren();
  const terms = (matchedTerms || []).filter((t) => t && t.length >= 2);
  if (!terms.length) {
    container.textContent = text;
    return;
  }
  const escaped = terms
    .sort((a, b) => b.length - a.length)
    .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const re = new RegExp(`\\b(${escaped.join("|")})\\b`, "gi");
  let last = 0;
  let m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) {
      container.append(document.createTextNode(text.slice(last, m.index)));
    }
    const mark = document.createElement("mark");
    mark.className = "lex-hit";
    mark.textContent = m[0];
    container.append(mark);
    last = m.index + m[0].length;
  }
  if (last < text.length) {
    container.append(document.createTextNode(text.slice(last)));
  }
}

const DEFAULT_CUSTOM_SAMPLE = `# Browser Vector Search Notes

Edge retrieval pipelines work best when lexical BM25 catches exact identifiers, error codes, and SKU strings while dense bi-encoder embeddings resolve paraphrases and intent.

A 6-layer MiniLM bi-encoder compresses each passage into a single 384-dimensional unit vector. Precomputing chunk vectors once lets every new search query finish in ~15 milliseconds on CPU WebAssembly.

Cross-encoder rerankers take the shortlisted candidates and attend jointly across [CLS] query [SEP] passage [SEP]. Joint attention fixes negation mistakes and suppresses high-overlap decoy paragraphs that fail to answer the question.

Chunk size and overlap strongly shape retrieval recall. Very short chunks lose surrounding policy qualifiers, while overly long chunks dilute the embedding vector across multiple unrelated topics.`;

// ── Main Interactive Workbench Controller ───────────────────────────────────────────────────────

export function initRagWorkbench({ createModelLoader, createModelPack = null }) {
  const $ = (id) => document.getElementById(id);

  const corpusStrip = $("corpusStrip");
  const customDrawer = $("customDrawer");
  const customTextInput = $("customTextInput");
  const uploadCorpusBtn = $("uploadCorpusBtn");
  const corpusFileInput = $("corpusFileInput");
  const chunkSizeInput = $("chunkSizeInput");
  const chunkSizeOut = $("chunkSizeOut");
  const chunkOverlapInput = $("chunkOverlapInput");
  const chunkOverlapOut = $("chunkOverlapOut");
  const applyCustomBtn = $("applyCustomBtn");
  const customMeta = $("customMeta");

  const queryInput = $("queryInput");
  const queryChipStrip = $("queryChipStrip");
  const runFullBtn = $("runFullBtn");
  const runDenseBtn = $("runDenseBtn");
  const runBm25Btn = $("runBm25Btn");
  const stageStatus = $("stageStatus");
  const ragProgress = $("ragProgress");
  const staleQueryBadge = $("staleQueryBadge");

  const constellationCanvas = $("constellationCanvas");
  const constellationCtx = constellationCanvas.getContext("2d");
  const constellationLegend = $("constellationLegend");
  const constellationHint = $("constellationHint");
  const constellationNodeRail = $("constellationNodeRail");

  const bumpChartHost = $("bumpChartHost");
  const bumpMidDenseBtn = $("bumpMidDenseBtn");
  const bumpMidHybridBtn = $("bumpMidHybridBtn");

  const fusionRrfBtn = $("fusionRrfBtn");
  const fusionAlphaBtn = $("fusionAlphaBtn");
  const alphaInput = $("alphaInput");
  const alphaOut = $("alphaOut");
  const rrfKRow = $("rrfKRow");
  const rrfKInput = $("rrfKInput");
  const rrfKOut = $("rrfKOut");
  const includeRerankToggle = $("includeRerankToggle");
  const rescueCallout = $("rescueCallout");
  const demotionCallout = $("demotionCallout");

  const sortSelect = $("sortSelect");
  const resultsListHost = $("resultsListHost");
  const chunkInspectorHost = $("chunkInspectorHost");
  const mdCode = $("mdCode");
  const csvCode = $("csvCode");
  const jsonCode = $("jsonCode");

  const copyMdBtn = $("copyMdBtn");
  const dlMdBtn = $("dlMdBtn");
  const copyCsvBtn = $("copyCsvBtn");
  const dlCsvBtn = $("dlCsvBtn");
  const copyJsonBtn = $("copyJsonBtn");
  const dlJsonBtn = $("dlJsonBtn");

  const embedClient = new EmbedStageClient();
  const rerankClient = new RerankStageClient();

  let embedReady = false;
  let rerankReady = false;
  let embedBusy = false;
  let rerankBusy = false;
  let packing = false;
  let packPercent = null;
  let pendingSearchMode = null;
  let packBar = null;
  let embedLoader = null;
  let rerankLoader = null;
  let pendingStageReadyRerun = false;
  let runSeq = 0;
  let pulseRaf = null;
  let pulseStart = 0;

  // Corpus state
  let currentCorpusId = CORPORA[0].id;
  let currentCorpusTitle = CORPORA[0].title;
  let isCustomCorpus = false;
  let currentChunks = CORPORA[0].chunks.map((c, idx) => ({
    ...c,
    index: idx,
    charStart: 0,
    charEnd: c.text.length,
    charLength: c.text.length,
    hasOverlap: false,
  }));
  let customTruncatedCount = 0;
  let corpusSignature = "";

  // Cached chunk embeddings keyed by corpusSignature so new queries on the same corpus
  // only embed the 1 query vector (~15 ms) without re-embedding all passages!
  let cachedCorpusEmbeddings = null; // { signature, embeddings, norms, dim }

  // Last evaluated run results (never mutated by un-run textarea edits!)
  let evaluatedQuery = CORPORA[0].defaultQuery;
  let lastBm25 = null;
  let lastQueryEmbedding = null;
  let lastDenseScores = null;
  let lastRerankByIndex = null;
  let lastPca = null;
  let lastTimings = { bm25: null, embed: null, rerank: null };
  let lastEmbedCacheHit = false;
  let evaluatedAt = null;
  let currentSnapshot = null;

  // Fusion Lab controls (live instant recomputation over cached stage scores)
  let fusionMode = "rrf";
  let fusionAlpha = 0.6;
  let fusionRrfK = 60;
  let includeRerankInHybrid = false;
  let bumpMiddleColumn = "dense"; // "dense" | "hybrid"
  let activeSort = "auto"; // "auto" | "rerank" | "hybrid" | "dense" | "bm25"

  // Cross-linked selection across Canvas 2D constellation, SVG bump chart, and passage cards
  let hoveredIndex = null;
  let selectedIndex = null;
  let lastLayout = { nodes: [], queryNode: null, plotRect: { x: 0, y: 0, w: 0, h: 0 } };
  let lastCssWidth = 560;
  let lastCssHeight = 420;

  // Exports cache (strictly stamped from currentSnapshot)
  let lastMarkdown = "";
  let lastCsv = "";
  let lastJson = "";

  const anyBusy = () => embedBusy || rerankBusy;
  const prefersReducedMotion = () =>
    typeof window !== "undefined" &&
    Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);

  function startPulseAnimation() {
    if (prefersReducedMotion() || pulseRaf !== null) return;
    pulseStart = performance.now();
    const tick = (now) => {
      if (!anyBusy()) {
        pulseRaf = null;
        drawConstellation();
        return;
      }
      drawConstellation(now);
      pulseRaf = requestAnimationFrame(tick);
    };
    pulseRaf = requestAnimationFrame(tick);
  }

  function stopPulseAnimation() {
    if (pulseRaf !== null) {
      cancelAnimationFrame(pulseRaf);
      pulseRaf = null;
    }
  }

  function setStatus(text, cls = "") {
    stageStatus.textContent = text;
    stageStatus.className = cls ? `status ${cls}` : "status";
  }

  function syncStaleQueryBadge() {
    const live = queryInput.value.trim();
    const isStale = Boolean(currentSnapshot && live && live !== evaluatedQuery);
    staleQueryBadge.hidden = !isStale;
  }

  function syncControls() {
    const busy = anyBusy();
    const embedUp = embedReady && embedClient.ready;
    const rerankUp = rerankReady && rerankClient.ready;
    const canActivatePack = Boolean(packBar || embedLoader);
    const pctSuffix = packing && packPercent != null ? ` (${packPercent}%)` : "";

    runBm25Btn.disabled = busy || currentChunks.length === 0;
    runDenseBtn.disabled = busy || packing || currentChunks.length === 0 ||
      (!embedUp && !embedLoader);
    runFullBtn.disabled = busy || packing || currentChunks.length === 0 ||
      (!embedUp && !rerankUp && !canActivatePack);

    if (packing) {
      runFullBtn.textContent = `Loading AI${pctSuffix}…`;
      runDenseBtn.textContent = "Loading…";
    } else if (embedUp && rerankUp) {
      runFullBtn.textContent = "Search";
      runDenseBtn.textContent = "Embeddings";
    } else if (embedUp) {
      runFullBtn.textContent = "Search + Embeddings";
      runDenseBtn.textContent = "Embeddings";
    } else if (rerankUp) {
      runFullBtn.textContent = "Search + Rerank";
      runDenseBtn.textContent = "Enable Embeddings";
    } else {
      runFullBtn.textContent = "Enable AI & Search (~46 MB)";
      runDenseBtn.textContent = "Enable Embeddings";
    }

    const hasExport = Boolean(currentSnapshot && currentSnapshot.rows.length > 0);
    copyMdBtn.disabled = !hasExport;
    dlMdBtn.disabled = !hasExport;
    copyCsvBtn.disabled = !hasExport;
    dlCsvBtn.disabled = !hasExport;
    copyJsonBtn.disabled = !hasExport;
    dlJsonBtn.disabled = !hasExport;

    includeRerankToggle.disabled = !lastRerankByIndex;
    syncStaleQueryBadge();
  }

  // ── Cluster Palette Mapping (Design System Tokens Only) ───────────────────────────────────────

  function getClusterColorMap(rows, theme) {
    const palette = [theme.accent, theme.good, theme.warn, theme.bad];
    const clusters = [];
    for (const r of rows) {
      if (!clusters.includes(r.cluster)) clusters.push(r.cluster);
    }
    const map = new Map();
    clusters.forEach((name, idx) => {
      map.set(name, palette[idx % palette.length]);
    });
    return { clusters, map };
  }

  // ── 2D Semantic Constellation Canvas (HiDPI DPR, Light+Dark Reactive) ─────────────────────────

  function drawConstellation(now = 0) {
    const theme = resolveThemeTokens();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = constellationCanvas.getBoundingClientRect();
    const cssW = Math.max(280, Math.round(rect.width || lastCssWidth || 560));
    const cssH = Math.max(290, Math.min(390, Math.round(cssW * 0.68)));
    lastCssWidth = cssW;
    lastCssHeight = cssH;

    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (constellationCanvas.width !== targetW || constellationCanvas.height !== targetH) {
      constellationCanvas.width = targetW;
      constellationCanvas.height = targetH;
    }

    const ctx = constellationCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    // Card canvas background
    ctx.fillStyle = theme.bgRaised;
    ctx.fillRect(0, 0, cssW, cssH);

    const rows = currentSnapshot?.rows || [];
    const { clusters, map: clusterColors } = getClusterColorMap(rows, theme);

    // Update cluster legend pills
    constellationLegend.replaceChildren();
    for (const cluster of clusters) {
      const pill = document.createElement("span");
      pill.className = "const-legend-item";
      const dot = document.createElement("span");
      dot.className = "const-legend-dot";
      dot.style.background = clusterColors.get(cluster);
      pill.append(dot, document.createTextNode(cluster));
      constellationLegend.append(pill);
    }
    if (lastPca?.queryPoint) {
      const qPill = document.createElement("span");
      qPill.className = "const-legend-item";
      const star = document.createElement("span");
      star.className = "const-legend-star";
      star.textContent = "★";
      qPill.append(star, document.createTextNode("Live Query"));
      constellationLegend.append(qPill);
    }

    // Honest BM25-only preview before Stage 1 embeddings are available
    if (!lastPca || !lastPca.points.length) {
      lastLayout = {
        nodes: [],
        queryNode: null,
        plotRect: { x: 24, y: 24, w: cssW - 48, h: cssH - 48 },
      };
      drawPreEmbeddingPreview(ctx, cssW, cssH, rows, clusterColors, theme);
      return;
    }

    const compact = cssW < 380;
    const padX = compact ? 24 : 46;
    const padY = compact ? 46 : 44;
    const layout = projectConstellationLayout(lastPca, cssW, cssH, { padX, padY });
    lastLayout = layout;
    const { plotRect, nodes, queryNode } = layout;

    // 1. Subtle engineering grid + PCA axes
    ctx.save();
    ctx.strokeStyle = colorWithAlpha(theme.border, 0.78);
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const gx = plotRect.x + (plotRect.w * i) / 4;
      const gy = plotRect.y + (plotRect.h * i) / 4;
      ctx.beginPath();
      ctx.moveTo(gx, plotRect.y);
      ctx.lineTo(gx, plotRect.y + plotRect.h);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(plotRect.x, gy);
      ctx.lineTo(plotRect.x + plotRect.w, gy);
      ctx.stroke();
    }

    // Axis labels with real explained variance % (adaptive for narrow 360px/390px viewports)
    const [pc1, pc2] = lastPca.explained;
    ctx.font = `600 ${compact ? 10 : 11}px ${theme.fontMono}`;
    ctx.fillStyle = theme.muted;

    const bottomLbl = compact
      ? `PC1 (${(pc1 * 100).toFixed(0)}%) →`
      : `PC1 (${(pc1 * 100).toFixed(1)}% var) →`;
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText(bottomLbl, plotRect.x + plotRect.w, cssH - 10, plotRect.w);

    const leftLbl = compact
      ? `↑ PC2 (${(pc2 * 100).toFixed(0)}%)`
      : `↑ PC2 (${(pc2 * 100).toFixed(1)}% var)`;
    const rightLbl = compact
      ? `2D PCA · ${((pc1 + pc2) * 100).toFixed(0)}% var`
      : `384-d → 2D PCA (${((pc1 + pc2) * 100).toFixed(1)}% total)`;
    const leftW = ctx.measureText(leftLbl).width;
    const rightW = ctx.measureText(rightLbl).width;

    ctx.textBaseline = "top";
    if (leftW + rightW + 12 <= plotRect.w) {
      ctx.textAlign = "left";
      ctx.fillText(leftLbl, plotRect.x, 12);
      ctx.textAlign = "right";
      ctx.fillText(rightLbl, plotRect.x + plotRect.w, 12);
    } else {
      ctx.textAlign = "left";
      ctx.fillText(leftLbl, plotRect.x, 8, plotRect.w);
      ctx.fillText(rightLbl, plotRect.x, 22, plotRect.w);
    }
    ctx.restore();

    // 2. Soft cluster halos around multi-node semantic neighborhoods
    for (const cluster of clusters) {
      const members = nodes.filter((n) => rows[n.index]?.cluster === cluster);
      if (members.length < 2) continue;
      let cx = 0;
      let cy = 0;
      for (const m of members) {
        cx += m.cx;
        cy += m.cy;
      }
      cx /= members.length;
      cy /= members.length;
      let maxR = 24;
      for (const m of members) {
        const d = Math.hypot(m.cx - cx, m.cy - cy);
        if (d + 22 > maxR) maxR = d + 22;
      }
      const haloR = Math.min(maxR, Math.min(plotRect.w, plotRect.h) * 0.36);
      const cCol = clusterColors.get(cluster);
      ctx.save();
      const grad = ctx.createRadialGradient(cx, cy, 4, cx, cy, haloR);
      grad.addColorStop(0, colorWithAlpha(cCol, 0.12));
      grad.addColorStop(1, colorWithAlpha(cCol, 0));
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, haloR, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    const activeIdx = hoveredIndex ?? selectedIndex;
    const rankOrder = currentSnapshot?.stagesAvailable?.rerank
      ? currentSnapshot.orders.rerank
      : currentSnapshot.orders.dense;
    const topKBeams = new Set((currentSnapshot?.orders?.dense || []).slice(0, 5));
    if (rankOrder?.[0] != null) topKBeams.add(rankOrder[0]);
    if (activeIdx != null) topKBeams.add(activeIdx);

    // 3. Glowing cosine-similarity beams from the live Query Star to top-K / active chunks
    const beamBadgeRects = [];
    if (queryNode) {
      for (const idx of topKBeams) {
        const node = nodes[idx];
        const row = rows[idx];
        if (!node || !row || row.denseScore == null) continue;
        const sim = Math.max(0, row.denseScore);
        const isActive = activeIdx === idx;
        const isTopWinner = row.rerankRank === 1 ||
          (!currentSnapshot.stagesAvailable.rerank && row.denseRank === 1);
        const beamColor = isTopWinner ? theme.good : theme.accent;

        ctx.save();
        // Soft outer glow stroke
        ctx.strokeStyle = colorWithAlpha(beamColor, isActive ? 0.28 : 0.08 + sim * 0.14);
        ctx.lineWidth = isActive ? 8 : 4 + sim * 4;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(queryNode.cx, queryNode.cy);
        ctx.lineTo(node.cx, node.cy);
        ctx.stroke();

        // Crisp inner beam
        ctx.strokeStyle = colorWithAlpha(beamColor, isActive ? 0.92 : 0.25 + sim * 0.52);
        ctx.lineWidth = isActive ? 2.4 : 1.1 + sim * 1.6;
        if (!isActive && !isTopWinner) ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(queryNode.cx, queryNode.cy);
        ctx.lineTo(node.cx, node.cy);
        ctx.stroke();
        ctx.restore();

        // Midpoint cosine badge for Top-1 winner or actively inspected node when beam has breathing room
        const beamLen = Math.hypot(node.cx - queryNode.cx, node.cy - queryNode.cy);
        if ((isActive || isTopWinner) && beamLen >= 72) {
          const mx = (queryNode.cx + node.cx) / 2;
          const my = (queryNode.cy + node.cy) / 2;
          const label = `cos ${row.denseScore.toFixed(2)}`;
          ctx.save();
          ctx.font = `600 10.5px ${theme.fontMono}`;
          const tw = ctx.measureText(label).width + 10;
          ctx.fillStyle = theme.bgRaised;
          ctx.strokeStyle = beamColor;
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.roundRect(mx - tw / 2, my - 9, tw, 18, 9);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = beamColor;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(label, mx, my + 0.5);
          ctx.restore();
          beamBadgeRects.push({ x: mx - tw / 2 - 2, y: my - 11, w: tw + 4, h: 22 });
        }
      }
    }

    // 4. Chunk nodes
    const placedLabelRects = [
      ...beamBadgeRects,
      ...nodes.map((n) => ({ x: n.cx - 14, y: n.cy - 14, w: 28, h: 28 })),
    ];
    if (queryNode) {
      placedLabelRects.push({ x: queryNode.cx - 20, y: queryNode.cy - 20, w: 40, h: 40 });
    }
    for (const node of nodes) {
      const row = rows[node.index];
      if (!row) continue;
      const finalRank = row.rerankRank ?? row.denseRank ?? row.bm25Rank;
      const isTop3 = finalRank <= 3;
      const isWinner = finalRank === 1;
      const isRescued = row.deltaBm25ToRerank != null && row.deltaBm25ToRerank >= 2 && isTop3;
      const isActive = activeIdx === node.index;
      const isDimmed = activeIdx != null && !isActive;

      const radius = isWinner ? 13 : isTop3 ? 11 : 8;
      const fill = clusterColors.get(row.cluster) || theme.accent;

      ctx.save();
      ctx.globalAlpha = isDimmed ? 0.36 : 1;

      // Rescued-by-Cross-Encoder outer emerald halo ring
      if (isRescued) {
        ctx.strokeStyle = theme.good;
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(node.cx, node.cy, radius + 5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Active double ring
      if (isActive) {
        ctx.strokeStyle = theme.accent;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(node.cx, node.cy, radius + 5.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Figure-ground outer ring
      ctx.fillStyle = theme.bgRaised;
      ctx.beginPath();
      ctx.arc(node.cx, node.cy, radius + 2, 0, Math.PI * 2);
      ctx.fill();

      // Core node
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.arc(node.cx, node.cy, radius, 0, Math.PI * 2);
      ctx.fill();

      // Rank numeral inside top-5 / active nodes
      if (finalRank <= 5 || isActive) {
        ctx.fillStyle = theme.accentInk;
        ctx.font = `700 ${isWinner ? 11 : 9.5}px ${theme.fontMono}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(finalRank), node.cx, node.cy + 0.5);
      }

      // Compact chunk ID tag near top-3 or active node with strict collision & clearance selection
      if (isTop3 || isActive) {
        const deltaStr = row.deltaBm25ToRerank != null && row.deltaBm25ToRerank !== 0
          ? ` (${formatDeltaLabel(row.deltaBm25ToRerank)})`
          : "";
        const tag = `${row.id}${deltaStr}`;
        ctx.font = `600 ${compact ? 9.5 : 10}px ${theme.fontMono}`;
        const tw = ctx.measureText(tag).width;
        const th = 14;
        const candidates = [
          { x: node.cx + radius + 7, y: node.cy, align: "left" },
          { x: node.cx - radius - 7, y: node.cy, align: "right" },
          { x: node.cx, y: node.cy - radius - 12, align: "center" },
          { x: node.cx, y: node.cy + radius + 12, align: "center" },
          { x: node.cx + radius + 7, y: node.cy - 16, align: "left" },
          { x: node.cx + radius + 7, y: node.cy + 16, align: "left" },
          { x: node.cx - radius - 7, y: node.cy - 16, align: "right" },
          { x: node.cx - radius - 7, y: node.cy + 16, align: "right" },
        ];

        const topBound = compact ? 38 : 30;
        const botBound = cssH - 26;
        let chosen = null;
        let bestFallback = null;
        let bestPenalty = Infinity;

        for (const cand of candidates) {
          const lx = cand.align === "right"
            ? cand.x - tw
            : cand.align === "center"
            ? cand.x - tw / 2
            : cand.x;
          const ly = cand.y - th / 2;
          if (lx < 8 || lx + tw > cssW - 8 || ly < topBound || ly + th > botBound) continue;

          let overlapArea = 0;
          for (const r of placedLabelRects) {
            const ox = Math.max(0, Math.min(lx + tw + 3, r.x + r.w + 3) - Math.max(lx, r.x));
            const oy = Math.max(0, Math.min(ly + th + 2, r.y + r.h + 2) - Math.max(ly, r.y));
            overlapArea += ox * oy;
          }
          if (overlapArea === 0) {
            chosen = { cand, rect: { x: lx, y: ly, w: tw, h: th } };
            break;
          }
          // Penalize overlapping the Query Star heavily if we must fall back
          const qOverlap = queryNode
            ? Math.max(0, Math.min(lx + tw, queryNode.cx + 22) - Math.max(lx, queryNode.cx - 22)) *
              Math.max(0, Math.min(ly + th, queryNode.cy + 22) - Math.max(ly, queryNode.cy - 22))
            : 0;
          const penalty = overlapArea + qOverlap * 10;
          if (penalty < bestPenalty) {
            bestPenalty = penalty;
            bestFallback = { cand, rect: { x: lx, y: ly, w: tw, h: th } };
          }
        }

        // On compact screens, suppress colliding non-active labels rather than painting over the star/nodes
        const finalChoice = chosen || (isActive || !compact ? bestFallback : null);
        if (finalChoice) {
          placedLabelRects.push(finalChoice.rect);
          ctx.fillStyle = isWinner ? theme.good : theme.color;
          ctx.textAlign = finalChoice.cand.align;
          ctx.textBaseline = "middle";
          ctx.fillText(tag, finalChoice.cand.x, finalChoice.cand.y, cssW - 16);
        }
      }
      ctx.restore();
    }

    // 5. Live Embedded Query Star (★)
    if (queryNode) {
      ctx.save();
      const pulse = !prefersReducedMotion() && anyBusy() && now > 0
        ? Math.sin(((now - pulseStart) / 300) * Math.PI) * 4
        : 0;
      // Concentric soft radar rings
      ctx.strokeStyle = colorWithAlpha(theme.accent, 0.24);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(queryNode.cx, queryNode.cy, 22 + pulse, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = colorWithAlpha(theme.accent, 0.14);
      ctx.beginPath();
      ctx.arc(queryNode.cx, queryNode.cy, 15, 0, Math.PI * 2);
      ctx.fill();

      // Crisp 5-point star
      ctx.fillStyle = theme.accent;
      ctx.strokeStyle = theme.bgRaised;
      ctx.lineWidth = 2;
      drawStar(ctx, queryNode.cx, queryNode.cy, 11.5, 5.2, 5);
      ctx.fill();
      ctx.stroke();

      // Anchored "★ QUERY" pill placed on the clearest open side away from nearby nodes
      const qTag = "★ QUERY";
      ctx.font = `700 10px ${theme.fontMono}`;
      const qW = ctx.measureText(qTag).width + 12;
      const qH = 18;
      const pillOpts = [
        { x: queryNode.cx - qW / 2, y: queryNode.cy - 34 },
        { x: queryNode.cx - qW / 2, y: queryNode.cy + 18 },
        { x: queryNode.cx + 18, y: queryNode.cy - qH / 2 },
        { x: queryNode.cx - qW - 18, y: queryNode.cy - qH / 2 },
      ];
      let bestPill = pillOpts[0];
      let bestScore = -Infinity;
      const minPillY = compact ? 38 : 30;
      for (const opt of pillOpts) {
        const px = Math.max(8, Math.min(cssW - qW - 8, opt.x));
        const py = Math.max(minPillY, Math.min(cssH - qH - 26, opt.y));
        const pcx = px + qW / 2;
        const pcy = py + qH / 2;
        let minD = Infinity;
        for (const n of nodes) {
          const d = Math.hypot(n.cx - pcx, n.cy - pcy);
          if (d < minD) minD = d;
        }
        let labelOverlap = 0;
        for (const r of placedLabelRects) {
          const ox = Math.max(0, Math.min(px + qW + 2, r.x + r.w + 2) - Math.max(px, r.x));
          const oy = Math.max(0, Math.min(py + qH + 2, r.y + r.h + 2) - Math.max(py, r.y));
          labelOverlap += ox * oy;
        }
        const score = minD - labelOverlap * 0.5;
        if (score > bestScore) {
          bestScore = score;
          bestPill = { x: px, y: py };
        }
      }
      ctx.fillStyle = theme.accent;
      ctx.beginPath();
      ctx.roundRect(bestPill.x, bestPill.y, qW, qH, 9);
      ctx.fill();
      ctx.fillStyle = theme.accentInk;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(qTag, bestPill.x + qW / 2, bestPill.y + qH / 2 + 0.5);
      ctx.restore();
    }

    // 6. Floating Callout Card for active hovered/selected node (clamped cleanly inside bounds)
    if (activeIdx != null && nodes[activeIdx] && rows[activeIdx]) {
      const node = nodes[activeIdx];
      const row = rows[activeIdx];
      const line1 = `${row.id} · ${
        row.title.length > 32 ? `${row.title.slice(0, 31)}…` : row.title
      }`;
      const parts = [
        `BM25 #${row.bm25Rank}`,
        row.denseRank != null ? `Cos ${row.denseScore.toFixed(2)} (#${row.denseRank})` : null,
        row.rerankRank != null
          ? `Rerank #${row.rerankRank} (${formatDeltaLabel(row.deltaBm25ToRerank)})`
          : null,
      ].filter(Boolean);
      const line2 = parts.join(" · ");

      ctx.save();
      ctx.font = `600 11.5px ${theme.fontBody}`;
      const w1 = ctx.measureText(line1).width;
      ctx.font = `500 10.5px ${theme.fontMono}`;
      const w2 = ctx.measureText(line2).width;
      const boxW = Math.min(cssW - 20, Math.max(w1, w2) + 20);
      const boxH = 42;
      const boxX = Math.max(10, Math.min(cssW - boxW - 10, node.cx - boxW / 2));
      const boxY = node.cy >= boxH + 22
        ? node.cy - boxH - 16
        : Math.min(cssH - boxH - 10, node.cy + 18);

      ctx.fillStyle = theme.bgRaised;
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.roundRect(boxX, boxY, boxW, boxH, 8);
      ctx.fill();
      ctx.stroke();

      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillStyle = theme.color;
      ctx.font = `600 11.5px ${theme.fontBody}`;
      ctx.fillText(line1, boxX + 10, boxY + 7, Math.max(40, boxW - 20));
      ctx.fillStyle = theme.muted;
      ctx.font = `500 10.5px ${theme.fontMono}`;
      ctx.fillText(line2, boxX + 10, boxY + 23, Math.max(40, boxW - 20));
      ctx.restore();
    }
  }

  function drawPreEmbeddingPreview(ctx, cssW, cssH, rows, clusterColors, theme) {
    // Honest pre-Stage-1 schematic: shows instant BM25 scores along a horizontal ruler
    // while explicitly stating 384-d PCA requires Stage 1 (all-MiniLM-L6-v2).
    const compact = cssW < 380;
    const padX = compact ? 22 : 28;
    const innerW = Math.max(80, cssW - padX * 2);
    ctx.save();
    ctx.strokeStyle = colorWithAlpha(theme.border, 0.9);
    ctx.setLineDash([5, 5]);
    ctx.strokeRect(12, 12, cssW - 24, cssH - 24);
    ctx.setLineDash([]);

    ctx.fillStyle = theme.color;
    ctx.font = `600 ${compact ? 12.5 : 13.5}px ${theme.fontBody}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    const titleEndY = drawWrappedCanvasText(
      ctx,
      "Semantic map — awaiting embeddings",
      padX,
      24,
      innerW,
      compact ? 16 : 18,
      2,
    );

    ctx.fillStyle = theme.muted;
    ctx.font = `500 ${compact ? 10 : 11}px ${theme.fontBody}`;
    const subEndY = drawWrappedCanvasText(
      ctx,
      "Click Enable AI & Search (~46 MB) above to project 384-d MiniLM passage embeddings into 2D PCA.",
      padX,
      titleEndY + 4,
      innerW,
      compact ? 14 : 15,
      3,
    );

    // Draw honest live BM25 lexical score distribution preview
    const sorted = [...rows].sort((a, b) => a.bm25Rank - b.bm25Rank).slice(0, 8);
    const maxScore = Math.max(0.01, ...sorted.map((r) => r.bm25Score));
    const startY = Math.max(84, subEndY + 10);
    const rowH = Math.min(32, Math.max(20, (cssH - startY - 22) / Math.max(1, sorted.length)));
    const labelColW = compact ? 70 : 86;
    const scoreColW = compact ? 42 : 50;
    const barMaxW = Math.max(44, innerW - labelColW - scoreColW);

    sorted.forEach((row, idx) => {
      const y = startY + idx * rowH;
      if (y + rowH > cssH - 14) return;
      const col = clusterColors.get(row.cluster) || theme.accent;
      ctx.fillStyle = theme.muted;
      ctx.font = `600 ${compact ? 10 : 10.5}px ${theme.fontMono}`;
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.fillText(`#${row.bm25Rank} ${row.id}`, padX, y + rowH / 2, labelColW - 6);

      const barX = padX + labelColW;
      const barW = Math.max(4, (row.bm25Score / maxScore) * barMaxW);
      ctx.fillStyle = theme.bgSecondary;
      ctx.beginPath();
      ctx.roundRect(barX, y + rowH / 2 - 5, barMaxW, 10, 5);
      ctx.fill();

      ctx.fillStyle = row.bm25Score > 0 ? colorWithAlpha(col, 0.78) : theme.borderStrong;
      ctx.beginPath();
      ctx.roundRect(barX, y + rowH / 2 - 5, barW, 10, 5);
      ctx.fill();

      ctx.fillStyle = theme.color;
      ctx.textAlign = "right";
      ctx.fillText(row.bm25Score.toFixed(2), cssW - padX, y + rowH / 2, scoreColW - 4);
      ctx.textAlign = "left";
    });
    ctx.restore();
  }

  // ── Accessible 3-Stage Rank-Shift Bump Chart (SVG via createElementNS — Zero innerHTML) ───────

  function renderBumpChart() {
    bumpChartHost.replaceChildren();
    if (!currentSnapshot || !currentSnapshot.rows.length) {
      const p = document.createElement("p");
      p.className = "muted empty-hint";
      p.textContent =
        "Run a query to inspect rank trajectories across BM25, Bi-Encoder, and Cross-Encoder.";
      bumpChartHost.append(p);
      return;
    }

    const rows = currentSnapshot.rows;
    const { stagesAvailable, metrics } = currentSnapshot;
    const visibleCount = Math.min(12, rows.length);

    // Determine visible chunk indices: all chunks when <=12, else top-12 union prioritizing final order
    let visibleIndices;
    if (rows.length <= visibleCount) {
      visibleIndices = rows.map((_, i) => i);
    } else {
      const primary = stagesAvailable.rerank
        ? currentSnapshot.orders.rerank
        : stagesAvailable.dense
        ? currentSnapshot.orders.hybrid
        : currentSnapshot.orders.bm25;
      const picked = new Set(primary.slice(0, 8));
      for (const idx of currentSnapshot.orders.bm25) {
        if (picked.size >= visibleCount) break;
        picked.add(idx);
      }
      visibleIndices = [...picked];
    }

    // Re-index display slots 0..visibleCount-1 for each column so paths never clip out of viewBox
    const slotFor = (key) => {
      const sorted = [...visibleIndices].sort((a, b) =>
        (rows[a][key] ?? 999) - (rows[b][key] ?? 999)
      );
      const map = new Map();
      sorted.forEach((idx, slot) => map.set(idx, slot));
      return map;
    };

    const bm25Slots = slotFor("bm25Rank");
    const midKey = bumpMiddleColumn === "hybrid" ? "hybridRank" : "denseRank";
    const midHasData = bumpMiddleColumn === "hybrid" ? true : stagesAvailable.dense;
    const midSlots = midHasData ? slotFor(midKey) : null;
    const rerankSlots = stagesAvailable.rerank ? slotFor("rerankRank") : null;

    const W = 560;
    const headerH = 42;
    const rowStep = 26;
    const H = headerH + visibleIndices.length * rowStep + 16;

    const colX = [86, 280, 466];
    const colW = 148;
    const yForSlot = (slot) => headerH + 13 + slot * rowStep;

    const svg = svgEl("svg", {
      viewBox: `0 0 ${W} ${H}`,
      class: "bump-svg",
      role: "img",
      "aria-label": `3-stage rank shift bump chart comparing BM25 Lexical, ${
        bumpMiddleColumn === "hybrid" ? "Hybrid Fusion" : "Bi-Encoder Dense"
      }, and Cross-Encoder Reranker across ${visibleIndices.length} chunks`,
    });

    // Column Headers
    const colHeaders = [
      { x: colX[0], title: "KEYWORD", sub: "BM25" },
      {
        x: colX[1],
        title: bumpMiddleColumn === "hybrid" ? "HYBRID" : "EMBEDDINGS",
        sub: bumpMiddleColumn === "hybrid"
          ? (fusionMode === "rrf"
            ? `RRF k=${fusionRrfK} α=${fusionAlpha.toFixed(2)}`
            : `Linear α=${fusionAlpha.toFixed(2)}`)
          : (stagesAvailable.dense ? "all-MiniLM-L6 (384-d)" : "Not loaded"),
      },
      {
        x: colX[2],
        title: "RERANKER",
        sub: stagesAvailable.rerank ? "MS MARCO MiniLM" : "Not loaded",
      },
    ];

    for (const h of colHeaders) {
      const t1 = svgEl("text", { x: h.x, y: 16, "text-anchor": "middle", class: "bump-col-title" });
      t1.textContent = h.title;
      const t2 = svgEl("text", { x: h.x, y: 31, "text-anchor": "middle", class: "bump-col-sub" });
      t2.textContent = h.sub;
      svg.append(t1, t2);
    }

    // Subtle column guide rails
    for (let c = 0; c < 3; c++) {
      const inactive = (c === 1 && !midHasData) || (c === 2 && !stagesAvailable.rerank);
      svg.append(
        svgEl("line", {
          x1: colX[c],
          y1: headerH,
          x2: colX[c],
          y2: H - 14,
          class: inactive ? "bump-rail bump-rail-dashed" : "bump-rail",
        }),
      );
    }

    // Honest empty placeholders for unrun neural columns
    if (!midHasData) {
      const box = svgEl("rect", {
        x: colX[1] - 66,
        y: headerH + 26,
        width: 132,
        height: Math.max(80, H - headerH - 64),
        rx: 8,
        class: "bump-placeholder-box",
      });
      const lbl = svgEl("text", {
        x: colX[1],
        y: headerH + Math.max(80, H - headerH - 64) / 2 + 24,
        "text-anchor": "middle",
        class: "bump-placeholder-text",
      });
      lbl.textContent = "Load embeddings";
      svg.append(box, lbl);
    }
    if (!stagesAvailable.rerank) {
      const box = svgEl("rect", {
        x: colX[2] - 66,
        y: headerH + 26,
        width: 132,
        height: Math.max(80, H - headerH - 64),
        rx: 8,
        class: "bump-placeholder-box",
      });
      const lbl = svgEl("text", {
        x: colX[2],
        y: headerH + Math.max(80, H - headerH - 64) / 2 + 24,
        "text-anchor": "middle",
        class: "bump-placeholder-text",
      });
      lbl.textContent = "Load reranker";
      svg.append(box, lbl);
    }

    const activeIdx = hoveredIndex ?? selectedIndex;
    const ribbonLayer = svgEl("g", { class: "bump-ribbons" });
    const nodeLayer = svgEl("g", { class: "bump-nodes" });

    // Order drawing so highlighted/top ribbons render cleanly on top
    const drawOrder = [...visibleIndices].sort((a, b) => {
      const pa = a === activeIdx ? 3 : rows[a].rerankRank === 1 ? 2 : 0;
      const pb = b === activeIdx ? 3 : rows[b].rerankRank === 1 ? 2 : 0;
      return pa - pb;
    });

    const rescueId = metrics?.biggestRescue?.id;
    const demotionId = metrics?.biggestDemotion?.id;

    for (const idx of drawOrder) {
      const row = rows[idx];
      const y1 = yForSlot(bm25Slots.get(idx));
      const y2 = midSlots ? yForSlot(midSlots.get(idx)) : null;
      const y3 = rerankSlots ? yForSlot(rerankSlots.get(idx)) : null;

      const isActive = activeIdx === idx;
      const isDimmed = activeIdx != null && !isActive;
      const isWinner = row.rerankRank === 1 || (!stagesAvailable.rerank && row.denseRank === 1);
      const isRescue = row.id === rescueId;
      const isDemotion = row.id === demotionId;

      let toneClass = "bump-tone-neutral";
      if (isActive) toneClass = "bump-tone-active";
      else if (isWinner || isRescue) toneClass = "bump-tone-good";
      else if (isDemotion) toneClass = "bump-tone-bad";
      else if ((row.rerankRank ?? row.denseRank ?? 99) <= 3) toneClass = "bump-tone-accent";

      const pathCls = `bump-ribbon ${toneClass}${isDimmed ? " is-dim" : ""}${
        isActive ? " is-active" : ""
      }`;

      // Segment 1 -> 2
      if (y2 != null) {
        const xStart = colX[0] + colW / 2 - 4;
        const xEnd = colX[1] - colW / 2 + 4;
        const mx = (xStart + xEnd) / 2;
        ribbonLayer.append(
          svgEl("path", {
            d: `M ${xStart} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${xEnd} ${y2}`,
            class: pathCls,
          }),
        );
      }
      // Segment 2 -> 3 (or 1 -> 3 directly if Stage 2 ran without Stage 1 and Col 2 is Dense)
      if (y3 != null && y2 != null) {
        const xStart = colX[1] + colW / 2 - 4;
        const xEnd = colX[2] - colW / 2 + 4;
        const mx = (xStart + xEnd) / 2;
        ribbonLayer.append(
          svgEl("path", {
            d: `M ${xStart} ${y2} C ${mx} ${y2}, ${mx} ${y3}, ${xEnd} ${y3}`,
            class: pathCls,
          }),
        );
      } else if (y3 != null && y2 == null) {
        const xStart = colX[0] + colW / 2 - 4;
        const xEnd = colX[2] - colW / 2 + 4;
        const mx = (xStart + xEnd) / 2;
        ribbonLayer.append(
          svgEl("path", {
            d: `M ${xStart} ${y1} C ${mx} ${y1}, ${mx} ${y3}, ${xEnd} ${y3}`,
            class: pathCls,
          }),
        );
      }

      // Draw interactive pill nodes per active column (pointer-interactive; keyboard & >=44px touch
      // navigation live on the linked node rail and passage cards so mobile SVG pills never fail 44px checks)
      const addPill = (cx, cy, rankNum, scoreStr, deltaVal, stageLabel) => {
        const g = svgEl("g", {
          class: `bump-pill ${toneClass}${isDimmed ? " is-dim" : ""}${
            isActive ? " is-active" : ""
          }`,
        });
        const tip = svgEl("title");
        tip.textContent = `${row.id} ${row.title} — ${stageLabel} #${rankNum} (${scoreStr}${
          deltaVal != null ? `, ${formatDeltaLabel(deltaVal)}` : ""
        })`;
        g.append(tip);

        const rectW = colW - 8;
        const rectH = 20;
        g.append(
          svgEl("rect", {
            x: cx - rectW / 2,
            y: cy - rectH / 2,
            width: rectW,
            height: rectH,
            rx: 6,
            class: "bump-pill-bg",
          }),
        );

        const rankText = svgEl("text", {
          x: cx - rectW / 2 + 7,
          y: cy + 3.5,
          class: "bump-pill-rank",
        });
        rankText.textContent = `#${rankNum} ${row.id}`;
        g.append(rankText);

        const rightLabel = deltaVal != null && deltaVal !== 0
          ? `${scoreStr} ${formatDeltaLabel(deltaVal)}`
          : scoreStr;
        const scoreText = svgEl("text", {
          x: cx + rectW / 2 - 7,
          y: cy + 3.5,
          "text-anchor": "end",
          class: "bump-pill-score",
        });
        scoreText.textContent = rightLabel;
        g.append(scoreText);

        g.addEventListener("pointerenter", () => setHoveredIndex(idx));
        g.addEventListener("pointerleave", () => {
          if (hoveredIndex === idx) setHoveredIndex(null);
        });
        g.addEventListener("click", () => toggleSelectedIndex(idx, true));
        nodeLayer.append(g);
      };

      addPill(colX[0], y1, row.bm25Rank, row.bm25Score.toFixed(1), null, "BM25 Lexical");
      if (y2 != null) {
        if (bumpMiddleColumn === "hybrid") {
          addPill(
            colX[1],
            y2,
            row.hybridRank,
            row.hybridScore.toFixed(3),
            row.deltaBm25ToHybrid,
            "Hybrid Fusion",
          );
        } else {
          addPill(
            colX[1],
            y2,
            row.denseRank,
            row.denseScore.toFixed(2),
            row.deltaBm25ToDense,
            "Bi-Encoder",
          );
        }
      }
      if (y3 != null) {
        const logitTxt = row.rerankLogit >= 0
          ? `+${row.rerankLogit.toFixed(1)}`
          : row.rerankLogit.toFixed(1);
        addPill(colX[2], y3, row.rerankRank, logitTxt, row.deltaBm25ToRerank, "Cross-Encoder");
      }
    }

    svg.append(ribbonLayer, nodeLayer);
    bumpChartHost.append(svg);
  }

  // ── Accessible Keyboard Node Rail for Constellation ───────────────────────────────────────────

  function renderNodeRail() {
    constellationNodeRail.replaceChildren();
    if (!currentSnapshot?.rows?.length) return;
    const order = currentSnapshot.stagesAvailable.rerank
      ? currentSnapshot.orders.rerank
      : currentSnapshot.stagesAvailable.dense
      ? currentSnapshot.orders.dense
      : currentSnapshot.orders.bm25;

    for (const idx of order) {
      const row = currentSnapshot.rows[idx];
      const rank = row.rerankRank ?? row.denseRank ?? row.bm25Rank;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "secondary rail-chip";
      btn.dataset.chunkIdx = String(idx);
      btn.setAttribute("aria-pressed", String(selectedIndex === idx));
      btn.textContent = `#${rank} ${row.id}`;
      btn.setAttribute("aria-label", `Inspect ${row.id}: ${row.title} (rank #${rank})`);
      btn.addEventListener("pointerenter", () => setHoveredIndex(idx));
      btn.addEventListener("pointerleave", () => {
        if (hoveredIndex === idx) setHoveredIndex(null);
      });
      btn.addEventListener("focus", () => setHoveredIndex(idx));
      btn.addEventListener("blur", () => {
        if (hoveredIndex === idx) setHoveredIndex(null);
      });
      btn.addEventListener("click", () => toggleSelectedIndex(idx, true));
      constellationNodeRail.append(btn);
    }
  }

  // ── Ranked Passages & Chunking Inspector ──────────────────────────────────────────────────────

  function getOrderedRowsForList() {
    if (!currentSnapshot?.rows?.length) return [];
    const { orders, stagesAvailable } = currentSnapshot;
    let chosenOrder;
    if (activeSort === "bm25") chosenOrder = orders.bm25;
    else if (activeSort === "dense" && stagesAvailable.dense) chosenOrder = orders.dense;
    else if (activeSort === "hybrid") chosenOrder = orders.hybrid;
    else if (activeSort === "rerank" && stagesAvailable.rerank) chosenOrder = orders.rerank;
    else {
      chosenOrder = stagesAvailable.rerank
        ? orders.rerank
        : stagesAvailable.dense
        ? orders.hybrid
        : orders.bm25;
    }
    return chosenOrder.map((i) => currentSnapshot.rows[i]);
  }

  function renderRankedPassages() {
    resultsListHost.replaceChildren();
    const ordered = getOrderedRowsForList();
    if (!ordered.length) {
      const p = document.createElement("p");
      p.className = "muted empty-hint";
      p.textContent =
        "Enter a query and run retrieval to inspect ranked passages and lexical highlights.";
      resultsListHost.append(p);
      return;
    }

    const list = document.createElement("ol");
    list.className = "passage-list";

    ordered.forEach((row, displayPos) => {
      const li = document.createElement("li");
      const card = document.createElement("button");
      card.type = "button";
      card.className = "passage-card";
      card.dataset.chunkIdx = String(row.index);
      card.setAttribute("aria-pressed", String(selectedIndex === row.index));
      if (displayPos === 0) card.classList.add("is-top-hit");

      const head = document.createElement("div");
      head.className = "passage-head";

      const left = document.createElement("div");
      left.className = "passage-id-group";

      const rankPill = document.createElement("span");
      rankPill.className = "rank-pill";
      rankPill.textContent = `#${displayPos + 1}`;

      const idTag = document.createElement("span");
      idTag.className = "chunk-code";
      idTag.textContent = row.id;

      const title = document.createElement("strong");
      title.className = "passage-title";
      title.textContent = row.title;

      const clusterTag = document.createElement("span");
      clusterTag.className = "tag";
      clusterTag.textContent = row.cluster;

      left.append(rankPill, idTag, title, clusterTag);

      const deltaVal = row.deltaBm25ToRerank ?? row.deltaBm25ToDense;
      const deltaTag = document.createElement("span");
      deltaTag.className = "delta-pill";
      if (deltaVal != null && deltaVal > 0) {
        deltaTag.classList.add("delta-up");
        deltaTag.textContent = `▲ ${formatDeltaLabel(deltaVal)} vs BM25`;
      } else if (deltaVal != null && deltaVal < 0) {
        deltaTag.classList.add("delta-down");
        deltaTag.textContent = `▼ ${formatDeltaLabel(deltaVal)} vs BM25`;
      } else {
        deltaTag.textContent = deltaVal === 0 ? "• 0 shift" : "BM25 only";
      }

      head.append(left, deltaTag);

      const body = document.createElement("p");
      body.className = "passage-text";
      appendHighlightedText(body, row.text, row.matchedTerms);

      const scores = document.createElement("div");
      scores.className = "score-strip";

      const addScoreChip = (label, value, emphasis = "") => {
        const s = document.createElement("span");
        s.className = emphasis ? `score-chip ${emphasis}` : "score-chip";
        const k = document.createElement("span");
        k.textContent = label;
        const v = document.createElement("b");
        v.textContent = value;
        s.append(k, v);
        scores.append(s);
      };

      addScoreChip("BM25", `#${row.bm25Rank} (${row.bm25Score.toFixed(2)})`);
      addScoreChip(
        "Bi-Encoder",
        row.denseRank != null ? `#${row.denseRank} (cos ${row.denseScore.toFixed(3)})` : "pending",
      );
      addScoreChip(
        "Hybrid",
        `#${row.hybridRank} (${row.hybridScore.toFixed(4)})`,
      );
      addScoreChip(
        "Cross-Encoder",
        row.rerankRank != null
          ? `#${row.rerankRank} (logit ${row.rerankLogit >= 0 ? "+" : ""}${
            row.rerankLogit.toFixed(2)
          } · ${(row.rerankProb * 100).toFixed(0)}%)`
          : "pending",
        row.rerankRank === 1 ? "is-good" : "",
      );

      card.append(head, body, scores);

      card.addEventListener("pointerenter", () => setHoveredIndex(row.index));
      card.addEventListener("pointerleave", () => {
        if (hoveredIndex === row.index) setHoveredIndex(null);
      });
      card.addEventListener("focus", () => setHoveredIndex(row.index));
      card.addEventListener("blur", () => {
        if (hoveredIndex === row.index) setHoveredIndex(null);
      });
      card.addEventListener("click", () => toggleSelectedIndex(row.index, false));

      li.append(card);
      list.append(li);
    });

    resultsListHost.append(list);
  }

  function renderChunkInspector() {
    chunkInspectorHost.replaceChildren();
    if (!currentChunks.length) {
      const p = document.createElement("p");
      p.className = "muted empty-hint";
      p.textContent = "No chunks in active corpus.";
      chunkInspectorHost.append(p);
      return;
    }

    const summary = document.createElement("p");
    summary.className = "inspector-subhead";
    const totalChars = currentChunks.reduce((s, c) => s + c.text.length, 0);
    const avgChars = Math.round(totalChars / currentChunks.length);
    const totalTokens = currentChunks.reduce((s, c) => s + (c.tokenEstimate || 0), 0);
    const hasVecs = Boolean(
      cachedCorpusEmbeddings && cachedCorpusEmbeddings.signature === corpusSignature,
    );
    summary.textContent =
      `${currentChunks.length} chunks · avg ${avgChars} chars · ~${totalTokens} est. tokens` +
      (hasVecs
        ? ` · ${cachedCorpusEmbeddings.dim}-d unit vectors cached`
        : " · embeddings not cached yet") +
      (customTruncatedCount > 0
        ? ` · ${customTruncatedCount} extra chunks truncated at 48-chunk cap`
        : "");
    chunkInspectorHost.append(summary);

    const grid = document.createElement("div");
    grid.className = "chunk-grid";

    currentChunks.forEach((chunk, idx) => {
      const card = document.createElement("div");
      card.className = "chunk-inspect-card";

      const meta = document.createElement("div");
      meta.className = "chunk-inspect-head";

      const idEl = document.createElement("strong");
      idEl.textContent = `${chunk.id} · ${chunk.section}`;
      const statsEl = document.createElement("span");
      statsEl.className = "chunk-inspect-meta";
      const norm = hasVecs ? cachedCorpusEmbeddings.norms[idx] : null;
      statsEl.textContent = `${chunk.charLength} chars · ~${chunk.tokenEstimate} tok` +
        (chunk.hasOverlap ? " · overlap" : "") +
        (norm != null ? ` · ‖v‖=${norm.toFixed(2)}` : "");

      meta.append(idEl, statsEl);

      const preview = document.createElement("p");
      preview.className = "chunk-inspect-body";
      preview.textContent = chunk.text;

      card.append(meta, preview);

      // Show live 32-dim vector fingerprint bar when Stage 1 embeddings are cached
      if (hasVecs && cachedCorpusEmbeddings.embeddings[idx]) {
        const vec = cachedCorpusEmbeddings.embeddings[idx];
        const strip = document.createElement("div");
        strip.className = "vec-fingerprint";
        strip.setAttribute(
          "aria-label",
          `First 32 of ${vec.length} embedding dimensions for ${chunk.id}`,
        );
        const slice = vec.slice(0, 32);
        const maxAbs = Math.max(0.01, ...slice.map(Math.abs));
        for (const val of slice) {
          const bar = document.createElement("span");
          bar.className = val >= 0 ? "vf-pos" : "vf-neg";
          const pct = Math.max(12, Math.round((Math.abs(val) / maxAbs) * 100));
          bar.style.opacity = (0.2 + 0.8 * (pct / 100)).toFixed(2);
          strip.append(bar);
        }
        card.append(strip);
      }

      grid.append(card);
    });

    chunkInspectorHost.append(grid);
  }

  // ── Selection Sync Across Constellation, Bump Chart & Ranked Cards ────────────────────────────

  function updateConstellationHint() {
    const activeIdx = hoveredIndex ?? selectedIndex;
    if (activeIdx == null || !currentSnapshot?.rows?.[activeIdx]) {
      constellationHint.textContent = lastPca
        ? "Hover, click, or use the passage buttons / Arrow keys to cross-link across the map, rank chart, and results."
        : "Keyword ranks are active now. Click Enable AI & Search (~46 MB) above to light up the semantic constellation and neural rank ribbons.";
      return;
    }
    const row = currentSnapshot.rows[activeIdx];
    const pinned = selectedIndex === activeIdx ? " [pinned]" : "";
    const denseBit = row.denseRank != null
      ? ` · Bi-Encoder #${row.denseRank} (cos ${row.denseScore.toFixed(3)})`
      : "";
    const rerankBit = row.rerankRank != null
      ? ` · Cross-Encoder #${row.rerankRank} (logit ${row.rerankLogit >= 0 ? "+" : ""}${
        row.rerankLogit.toFixed(2)
      }, ${formatDeltaLabel(row.deltaBm25ToRerank)})`
      : "";
    constellationHint.textContent =
      `${row.id}${pinned} (${row.cluster}): "${row.title}" · BM25 #${row.bm25Rank} (${
        row.bm25Score.toFixed(2)
      })${denseBit}${rerankBit}`;
  }

  function syncLinkedHighlights(scrollCard = false) {
    const activeIdx = hoveredIndex ?? selectedIndex;
    for (const el of document.querySelectorAll("[data-chunk-idx]")) {
      const idx = Number(el.dataset.chunkIdx);
      el.classList.toggle("is-linked-hover", activeIdx != null && idx === activeIdx);
      el.setAttribute("aria-pressed", String(selectedIndex != null && idx === selectedIndex));
      if (scrollCard && el.classList.contains("passage-card") && selectedIndex === idx) {
        el.scrollIntoView({ block: "nearest", inline: "nearest" });
      }
    }
  }

  function setHoveredIndex(idx) {
    if (hoveredIndex === idx) return;
    hoveredIndex = idx;
    drawConstellation();
    renderBumpChart();
    updateConstellationHint();
    syncLinkedHighlights(false);
  }

  function toggleSelectedIndex(idx, scrollCard = false) {
    if (idx == null) selectedIndex = null;
    else if (selectedIndex === idx) selectedIndex = null;
    else selectedIndex = idx;
    drawConstellation();
    renderBumpChart();
    updateConstellationHint();
    syncLinkedHighlights(scrollCard);
  }

  // ── Recompute Fusion, Analytics, Telemetry & Stamped Exports ──────────────────────────────────

  function refreshDerivedViews() {
    if (!lastBm25) return;

    const fused = fuseRankings({
      chunks: currentChunks,
      bm25Results: lastBm25.results,
      denseScores: lastDenseScores,
      rerankByIndex: lastRerankByIndex,
      mode: fusionMode,
      alpha: fusionAlpha,
      rrfK: fusionRrfK,
      includeRerankInHybrid,
    });

    currentSnapshot = {
      evaluatedAt,
      corpusId: currentCorpusId,
      corpusTitle: currentCorpusTitle,
      isCustom: isCustomCorpus,
      query: evaluatedQuery,
      fusionMode,
      alpha: fusionAlpha,
      rrfK: fusionRrfK,
      includeRerankInHybrid: Boolean(includeRerankInHybrid && fused.stagesAvailable.rerank),
      timingsMs: { ...lastTimings },
      embedCacheHit: lastEmbedCacheHit,
      pca: lastPca,
      ...fused,
    };

    // Update Fusion Lab callouts
    const { biggestRescue, biggestDemotion, kendallBm25Rerank, kendallBm25Dense } = fused.metrics;
    if (biggestRescue) {
      rescueCallout.textContent =
        `Top lift: ${biggestRescue.id} moved #${biggestRescue.fromRank} → #${biggestRescue.toRank} (+${biggestRescue.delta})`;
    } else if (fused.stagesAvailable.rerank || fused.stagesAvailable.dense) {
      rescueCallout.textContent = "Top lift: Top-3 already matched keyword order on this query";
    } else {
      rescueCallout.textContent = "Top lift: download local models below to measure semantic lift";
    }

    if (biggestDemotion) {
      demotionCallout.textContent =
        `Lexical decoy: ${biggestDemotion.id} dropped #${biggestDemotion.fromRank} → #${biggestDemotion.toRank} (${biggestDemotion.delta})`;
    } else if (fused.stagesAvailable.rerank || fused.stagesAvailable.dense) {
      demotionCallout.textContent = "Lexical decoy: No top-3 keyword result demoted";
    } else {
      demotionCallout.textContent =
        "Lexical decoy: download local models below to inspect demotions";
    }

    // Update Telemetry Strip
    $("mChunks").textContent = `${currentChunks.length} · 384-d`;
    $("mBm25Ms").textContent = lastTimings.bm25 != null ? `${lastTimings.bm25} ms` : "—";
    $("mEmbedMs").textContent = lastTimings.embed != null
      ? `${lastTimings.embed} ms${lastEmbedCacheHit ? " (cached)" : ""}`
      : "—";
    $("mRerankMs").textContent = lastTimings.rerank != null ? `${lastTimings.rerank} ms` : "—";
    $("mPcaVar").textContent = lastPca ? `${(lastPca.explained[2] * 100).toFixed(1)}%` : "—";
    const tauVal = kendallBm25Rerank ?? kendallBm25Dense;
    $("mKendall").textContent = tauVal != null ? `τ = ${tauVal.toFixed(2)}` : "—";

    // Stamped Benchmark Exports (strictly reflect evaluatedSnapshot, never un-run edits)
    lastMarkdown = formatBenchmarkMarkdown(currentSnapshot);
    lastCsv = formatBenchmarkCsv(currentSnapshot);
    lastJson = formatBenchmarkJson(currentSnapshot);

    mdCode.textContent = lastMarkdown;
    csvCode.textContent = lastCsv;
    jsonCode.textContent = lastJson;

    renderNodeRail();
    drawConstellation();
    renderBumpChart();
    renderRankedPassages();
    renderChunkInspector();
    updateConstellationHint();
    syncControls();
  }

  // ── Corpus & Query Switching ──────────────────────────────────────────────────────────────────

  function renderQueryChips(queries) {
    queryChipStrip.replaceChildren();
    for (const item of queries) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "secondary query-chip";
      btn.dataset.query = item.query;

      const txt = document.createElement("span");
      txt.textContent = item.query;
      btn.append(txt);

      btn.addEventListener("click", () => {
        queryInput.value = item.query;
        syncQueryChipActive();
        runPipeline({ mode: "auto" });
      });
      queryChipStrip.append(btn);
    }
    syncQueryChipActive();
  }

  function syncQueryChipActive() {
    const val = queryInput.value.trim();
    for (const btn of queryChipStrip.querySelectorAll(".query-chip")) {
      const active = btn.dataset.query === val;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
  }

  function selectCuratedCorpus(corpusId, { autoRun = true } = {}) {
    const corpus = getCorpusById(corpusId);
    runSeq++;
    embedBusy = false;
    rerankBusy = false;

    isCustomCorpus = false;
    customDrawer.hidden = true;
    currentCorpusId = corpus.id;
    currentCorpusTitle = corpus.title;
    customTruncatedCount = 0;
    currentChunks = corpus.chunks.map((c, idx) => ({
      ...c,
      index: idx,
      charStart: 0,
      charEnd: c.text.length,
      charLength: c.text.length,
      tokenEstimate: estimateTokens(c.text),
      hasOverlap: false,
    }));
    corpusSignature = computeCorpusSignature(currentCorpusId, currentChunks);

    queryInput.value = corpus.defaultQuery;
    renderQueryChips(corpus.queries);

    for (const btn of corpusStrip.querySelectorAll("[data-corpus]")) {
      const active = btn.dataset.corpus === corpus.id;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }

    hoveredIndex = null;
    selectedIndex = null;
    lastQueryEmbedding = null;
    lastDenseScores = null;
    lastRerankByIndex = null;
    lastPca = null;
    lastTimings = { bm25: null, embed: null, rerank: null };
    lastEmbedCacheHit = false;

    if (autoRun) {
      runPipeline({ mode: "auto" });
    } else {
      runBm25Instant();
    }
  }

  function openCustomCorpusMode() {
    isCustomCorpus = true;
    customDrawer.hidden = false;
    for (const btn of corpusStrip.querySelectorAll("[data-corpus]")) {
      const active = btn.dataset.corpus === "__custom__";
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
    if (!customTextInput.value.trim()) {
      customTextInput.value = DEFAULT_CUSTOM_SAMPLE;
    }
    renderQueryChips([
      { label: "Hybrid synergy", query: "why combine BM25 lexical search with a cross-encoder?" },
      { label: "Chunk tuning", query: "what happens when text chunks are too short or too long?" },
    ]);
    applyCustomText({ autoRun: false });
  }

  function applyCustomText(
    { title = "Custom Pasted Corpus", autoRun = true, preParsed = null } = {},
  ) {
    const maxChars = Number(chunkSizeInput.value) || DEFAULT_CHUNK_OPTS.maxChars;
    const overlapChars = Number(chunkOverlapInput.value) || DEFAULT_CHUNK_OPTS.overlapChars;

    let chunks;
    let truncatedCount = 0;
    if (preParsed) {
      chunks = preParsed.chunks;
      truncatedCount = preParsed.truncatedCount;
    } else {
      const res = chunkText(customTextInput.value, { maxChars, overlapChars });
      chunks = res.chunks;
      truncatedCount = res.truncatedCount;
    }

    if (chunks.length === 0) {
      customMeta.textContent = "Paste or upload at least one paragraph to build chunks.";
      setStatus("Custom corpus is empty — paste text or upload a .txt / .md / .json file.", "err");
      return;
    }

    runSeq++;
    embedBusy = false;
    rerankBusy = false;

    currentCorpusId = "custom";
    currentCorpusTitle = title;
    currentChunks = chunks;
    customTruncatedCount = truncatedCount;
    corpusSignature = computeCorpusSignature(currentCorpusId, currentChunks);

    const avgLen = Math.round(chunks.reduce((s, c) => s + c.charLength, 0) / chunks.length);
    const isJsonImport = Boolean(preParsed && preParsed.format === "json");
    customMeta.textContent = isJsonImport
      ? `Imported "${title}" (${chunks.length} JSON passage${
        chunks.length === 1 ? "" : "s"
      } · avg ${avgLen} chars)` +
        (truncatedCount > 0 ? ` — capped at 48 chunks (${truncatedCount} omitted)` : "")
      : `Chunked "${title}" into ${chunks.length} passage${
        chunks.length === 1 ? "" : "s"
      } (avg ${avgLen} chars · overlap ${overlapChars} chars)` +
        (truncatedCount > 0 ? ` — capped at 48 chunks (${truncatedCount} omitted)` : "");

    if (
      !queryInput.value.trim() || CORPORA.some((c) => c.defaultQuery === queryInput.value.trim())
    ) {
      queryInput.value = "why combine BM25 lexical search with a cross-encoder?";
    }

    hoveredIndex = null;
    selectedIndex = null;
    lastQueryEmbedding = null;
    lastDenseScores = null;
    lastRerankByIndex = null;
    lastPca = null;
    lastTimings = { bm25: null, embed: null, rerank: null };
    lastEmbedCacheHit = false;

    if (autoRun) {
      runPipeline({ mode: "auto" });
    } else {
      runBm25Instant();
    }
  }

  // ── Retrieval Execution Engine (Instant BM25 + Parallel Stage 1/2 with Promise.allSettled) ────

  function runBm25Instant() {
    const query = queryInput.value.trim();
    if (!query) {
      setStatus("Enter a search query first.", "err");
      return;
    }
    runSeq++;
    embedBusy = false;
    rerankBusy = false;
    stopPulseAnimation();
    const t0 = performance.now();
    lastBm25 = scoreBm25(query, currentChunks);
    const ms = Math.max(0.1, Number((performance.now() - t0).toFixed(1)));
    evaluatedQuery = query;
    evaluatedAt = new Date().toISOString();
    lastTimings = { bm25: ms, embed: null, rerank: null };
    lastQueryEmbedding = null;
    lastDenseScores = null;
    lastRerankByIndex = null;
    lastPca = null;
    lastEmbedCacheHit = false;
    syncQueryChipActive();
    refreshDerivedViews();

    if (!embedReady && !rerankReady) {
      setStatus(
        `Keyword search scored ${currentChunks.length} passages in ${ms} ms. Click Enable AI & Search (~46 MB) above for semantic search and reranking.`,
      );
    } else {
      setStatus(`Keyword search scored ${currentChunks.length} passages in ${ms} ms.`, "ok");
    }
  }

  async function runPipeline({ mode = "auto" } = {}) {
    const query = queryInput.value.trim();
    if (!query) {
      setStatus("Enter a search query before running retrieval.", "err");
      return;
    }
    if (currentChunks.length === 0) {
      setStatus("Active corpus has zero chunks to search.", "err");
      return;
    }

    const embedUp = embedReady && embedClient.ready;
    const rerankUp = rerankReady && rerankClient.ready;

    const wantEmbed = mode === "dense-only" ? embedUp : (mode === "bm25-only" ? false : embedUp);
    const wantRerank = mode === "auto" ? rerankUp : false;

    // Always compute instant BM25 first
    const tBm0 = performance.now();
    const bm25Res = scoreBm25(query, currentChunks);
    const bm25Ms = Math.max(0.1, Number((performance.now() - tBm0).toFixed(1)));

    if (!wantEmbed && !wantRerank) {
      runSeq++;
      embedBusy = false;
      rerankBusy = false;
      stopPulseAnimation();
      lastBm25 = bm25Res;
      evaluatedQuery = query;
      evaluatedAt = new Date().toISOString();
      lastTimings = { bm25: bm25Ms, embed: null, rerank: null };
      lastQueryEmbedding = null;
      lastDenseScores = null;
      lastRerankByIndex = null;
      lastPca = null;
      lastEmbedCacheHit = false;
      syncQueryChipActive();
      refreshDerivedViews();
      setStatus(
        `Keyword search completed in ${bm25Ms} ms (${currentChunks.length} passages). Click Enable AI & Search (~46 MB) above for semantic embeddings and reranking.`,
      );
      return;
    }

    const seq = ++runSeq;
    const activeSig = corpusSignature;
    const activeChunks = currentChunks;
    const startEmbedDisposeSeq = embedClient.disposeSeq;
    const startRerankDisposeSeq = rerankClient.disposeSeq;

    embedBusy = wantEmbed;
    rerankBusy = wantRerank;
    syncControls();
    syncQueryChipActive();
    startPulseAnimation();

    const stageSummary = wantEmbed && wantRerank
      ? "Stage 1 (all-MiniLM-L6-v2) + Stage 2 (MS MARCO Cross-Encoder) in parallel"
      : wantEmbed
      ? "Stage 1 (all-MiniLM-L6-v2 Bi-Encoder)"
      : "Stage 2 (MS MARCO Cross-Encoder)";
    setStatus(`Running BM25 (${bm25Ms} ms) → ${stageSummary} locally…`);

    // Build Stage 1 embedding task (reusing cached corpus vectors when signature matches!)
    const runStage1 = async () => {
      if (!wantEmbed) return null;
      const cacheHit = Boolean(
        cachedCorpusEmbeddings && cachedCorpusEmbeddings.signature === activeSig,
      );
      if (cacheHit) {
        const res = await embedClient.embed([query]);
        return {
          cacheHit: true,
          queryEmbedding: res.embeddings[0],
          chunkEmbeddings: cachedCorpusEmbeddings.embeddings,
          chunkNorms: cachedCorpusEmbeddings.norms,
          dim: res.dim,
          ms: res.ms,
        };
      }
      const texts = [query, ...activeChunks.map((c) => `${c.title}. ${c.text}`)];
      const res = await embedClient.embed(texts);
      return {
        cacheHit: false,
        queryEmbedding: res.embeddings[0],
        chunkEmbeddings: res.embeddings.slice(1),
        chunkNorms: res.norms.slice(1),
        dim: res.dim,
        ms: res.ms,
      };
    };

    // Build Stage 2 cross-encoder rerank task (scores ALL chunks in FIFO batches of 32 — zero synthetic logits)
    const runStage2 = async () => {
      if (!wantRerank) return null;
      return rerankAllChunksInBatches(rerankClient, query, activeChunks);
    };

    const [embedSettled, rerankSettled] = await Promise.allSettled([runStage1(), runStage2()]);

    // Bail cleanly if superseded by a newer query or corpus switch
    if (seq !== runSeq || activeSig !== corpusSignature) {
      return;
    }

    embedBusy = false;
    rerankBusy = false;
    stopPulseAnimation();
    embedReady = embedReady && embedClient.ready;
    rerankReady = rerankReady && rerankClient.ready;

    const embedDisposedDuringRun = embedClient.disposeSeq !== startEmbedDisposeSeq;
    const rerankDisposedDuringRun = rerankClient.disposeSeq !== startRerankDisposeSeq;

    let denseScores = null;
    let pca = null;
    let embedMs = null;
    let embedCacheHit = false;
    let queryVec = null;
    let embedErr = null;

    if (wantEmbed) {
      if (embedSettled.status === "fulfilled" && embedSettled.value && !embedDisposedDuringRun) {
        const ev = embedSettled.value;
        cachedCorpusEmbeddings = {
          signature: activeSig,
          embeddings: ev.chunkEmbeddings,
          norms: ev.chunkNorms,
          dim: ev.dim,
        };
        queryVec = ev.queryEmbedding;
        denseScores = ev.chunkEmbeddings.map((vec) => cosineSimilarity(queryVec, vec));
        pca = fitPca2D(ev.chunkEmbeddings, queryVec);
        embedMs = ev.ms;
        embedCacheHit = ev.cacheHit;
      } else if (
        embedSettled.status === "rejected" && !isDisposedError(embedSettled.reason) &&
        !embedDisposedDuringRun
      ) {
        embedErr = embedSettled.reason;
      }
    }

    let rerankByIndex = null;
    let rerankMs = null;
    let rerankErr = null;

    if (wantRerank) {
      if (rerankSettled.status === "fulfilled" && rerankSettled.value && !rerankDisposedDuringRun) {
        rerankByIndex = rerankSettled.value.byIndex;
        rerankMs = rerankSettled.value.ms;
      } else if (
        rerankSettled.status === "rejected" && !isDisposedError(rerankSettled.reason) &&
        !rerankDisposedDuringRun
      ) {
        rerankErr = rerankSettled.reason;
      }
    }

    // Commit evaluated results (honest partial results when one stage was released or unavailable)
    lastBm25 = bm25Res;
    evaluatedQuery = query;
    evaluatedAt = new Date().toISOString();
    lastQueryEmbedding = queryVec;
    lastDenseScores = denseScores;
    lastRerankByIndex = rerankByIndex;
    lastPca = pca;
    lastEmbedCacheHit = embedCacheHit;
    lastTimings = { bm25: bm25Ms, embed: embedMs, rerank: rerankMs };

    refreshDerivedViews();

    // Honest status message — NEVER flash .status.err when user intentionally clicked Release from memory!
    if (embedErr || rerankErr) {
      const msgs = [
        embedErr ? `Stage 1 failed: ${embedErr.message || embedErr}` : null,
        rerankErr ? `Stage 2 failed: ${rerankErr.message || rerankErr}` : null,
      ].filter(Boolean);
      setStatus(`${msgs.join(" · ")}. Reload the affected stage above to retry.`, "err");
      return;
    }

    const parts = [`BM25 ${bm25Ms} ms`];
    if (embedMs != null) {
      parts.push(`Bi-Encoder ${embedMs} ms${embedCacheHit ? " (corpus vectors reused)" : ""}`);
    }
    if (rerankMs != null) {
      parts.push(`Cross-Encoder ${rerankMs} ms`);
    }

    const releasedNotes = [];
    if (wantEmbed && embedDisposedDuringRun) releasedNotes.push("Stage 1 was released mid-run");
    if (wantRerank && rerankDisposedDuringRun) releasedNotes.push("Stage 2 was released mid-run");

    if (releasedNotes.length > 0) {
      setStatus(
        `Completed available stages (${parts.join(" · ")}); ${releasedNotes.join(" and ")}.`,
      );
      return;
    }

    const topRow = currentSnapshot.rows[
      currentSnapshot.stagesAvailable.rerank
        ? currentSnapshot.orders.rerank[0]
        : currentSnapshot.stagesAvailable.dense
        ? currentSnapshot.orders.dense[0]
        : currentSnapshot.orders.bm25[0]
    ];
    const deltaNote = topRow?.deltaBm25ToRerank != null && topRow.deltaBm25ToRerank > 0
      ? ` — Cross-Encoder lifted ${topRow.id} from BM25 #${topRow.bm25Rank} to #1 (+${topRow.deltaBm25ToRerank})`
      : "";
    setStatus(
      `Done (${parts.join(" · ")} · 0 bytes uploaded)${deltaNote}.`,
      "ok",
    );

    // If the companion stage finished initialising while this run was in-flight (e.g. Cache Storage
    // auto-init race), immediately execute one follow-up pass so both neural stages populate.
    if (pendingStageReadyRerun && mode === "auto") {
      pendingStageReadyRerun = false;
      const missingReadyStage = (embedReady && embedClient.ready && !denseScores) ||
        (rerankReady && rerankClient.ready && !rerankByIndex);
      if (missingReadyStage) {
        void runPipeline({ mode: "auto" });
      }
    }
  }

  // ── Shared Auto-Init Model Loaders (Exact Cache Keys — Zero Weight Duplication) ───────────────

  embedLoader = createModelLoader({
    mount: $("loader-embed"),
    group: typeof createModelPack === "function" ? false : true,
    model: {
      modelId: EMBED_MODEL_ID,
      runtime: "transformers.js",
      dtype: "q8",
      sizeMB: 23,
      requiresWebGPU: false,
    },
    load: (onProgress) => embedClient.load(onProgress),
    dispose: () => embedClient.dispose(),
    onReady: () => {
      embedReady = true;
      syncControls();
      if (!packing) {
        if (!anyBusy()) {
          runPipeline({ mode: pendingSearchMode || "auto" });
          pendingSearchMode = null;
        } else {
          pendingStageReadyRerun = true;
        }
      }
    },
    onDispose: () => {
      embedReady = false;
      if (embedBusy) {
        embedBusy = false;
      }
      if (!anyBusy()) stopPulseAnimation();
      syncControls();
      // Inform cleanly with neutral status (zero .status.err flash!)
      if (!anyBusy()) {
        setStatus(
          "Bi-encoder released from memory. Reload it below to compute fresh semantic embeddings.",
        );
      }
    },
    onError: (err) => {
      embedReady = false;
      syncControls();
      setStatus(`Bi-encoder failed to load: ${err?.message || err}`, "err");
    },
  });

  rerankLoader = createModelLoader({
    mount: $("loader-rerank"),
    group: typeof createModelPack === "function" ? false : true,
    model: {
      modelId: RERANK_MODEL_ID,
      runtime: "transformers.js",
      dtype: "q8",
      sizeMB: 23,
      requiresWebGPU: false,
    },
    load: (onProgress) => rerankClient.load(onProgress),
    dispose: () => rerankClient.dispose(),
    onReady: () => {
      rerankReady = true;
      syncControls();
      if (!packing) {
        if (!anyBusy()) {
          runPipeline({ mode: pendingSearchMode || "auto" });
          pendingSearchMode = null;
        } else {
          pendingStageReadyRerun = true;
        }
      }
    },
    onDispose: () => {
      rerankReady = false;
      if (rerankBusy) {
        rerankBusy = false;
      }
      if (!anyBusy()) stopPulseAnimation();
      syncControls();
      if (!anyBusy()) {
        setStatus(
          "Cross-encoder reranker released from memory. Reload it below to rerank passages again.",
        );
      }
    },
    onError: (err) => {
      rerankReady = false;
      syncControls();
      setStatus(`Cross-encoder reranker failed to load: ${err?.message || err}`, "err");
    },
  });

  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    packBar = createModelPack({
      mount: packMount,
      loaders: [embedLoader, rerankLoader],
      title: "Local Search & Rerank Models (~46 MB · CPU WASM)",
      description:
        "Downloads and initialises all-MiniLM-L6-v2 (~23 MB) and MS MARCO MiniLM-L-6-v2 (~23 MB) locally in your browser.",
      tuckIndividual: true,
    });
    let packTeardownSeen = false;
    packBar.subscribe((packSnap) => {
      const wasPacking = packing;
      const isBusy = packSnap.state === "busy";
      packPercent = isBusy && Number.isFinite(packSnap.progress?.percent)
        ? Math.round(packSnap.progress.percent)
        : null;
      if (isBusy) {
        const anyTeardown = Boolean(
          packSnap.loaders?.some((l) => l.operation === "releasing" || l.operation === "clearing"),
        );
        if (anyTeardown) packTeardownSeen = true;
        if (!anyTeardown && !anyBusy()) {
          if (ragProgress) {
            ragProgress.hidden = false;
            if (packPercent != null) ragProgress.value = packPercent;
            else ragProgress.removeAttribute("value");
          }
          setStatus(
            packSnap.activeStageText ||
              `Loading local retrieval models (${packSnap.readyCount}/${packSnap.total} ready)…`,
          );
        }
      }
      packing = isBusy;
      syncControls();
      if (wasPacking && !packing) {
        if (ragProgress) {
          ragProgress.hidden = true;
          ragProgress.value = 0;
        }
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) {
          pendingSearchMode = null;
          return;
        }
        const mode = pendingSearchMode || "auto";
        pendingSearchMode = null;
        const pSnap = packBar?.getSnapshot?.();
        if (pSnap?.state === "ready" || embedReady || rerankReady) {
          queueMicrotask(() => {
            if (!packing && !anyBusy() && currentChunks.length > 0) {
              runPipeline({ mode });
            }
          });
        }
      }
    });
  }

  async function triggerSearchOrEnablePack(mode = "auto") {
    const embedUp = embedReady && embedClient.ready;
    const rerankUp = rerankReady && rerankClient.ready;
    if (mode === "dense-only") {
      if (embedUp) {
        await runPipeline({ mode: "dense-only" });
        return;
      }
      if (embedLoader) {
        pendingSearchMode = "dense-only";
        setStatus("Downloading & initialising all-MiniLM-L6-v2 bi-encoder (~23 MB) locally…");
        syncControls();
        await embedLoader.triggerPrimaryAction();
      }
      return;
    }
    if (embedUp || rerankUp) {
      await runPipeline({ mode: "auto" });
      return;
    }
    if (packBar) {
      pendingSearchMode = "auto";
      setStatus("Downloading & initialising MiniLM + MS MARCO models (~46 MB) locally…");
      syncControls();
      await packBar.triggerPrimaryAction();
    } else if (embedLoader) {
      pendingSearchMode = "auto";
      await embedLoader.triggerPrimaryAction();
    }
  }

  // ── UI Event Wiring ───────────────────────────────────────────────────────────────────────────

  // Build corpus switcher buttons cleanly via DOM APIs
  for (const corpus of CORPORA) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "corpus-btn";
    btn.dataset.corpus = corpus.id;
    btn.setAttribute("aria-pressed", "false");

    const title = document.createElement("strong");
    title.textContent = corpus.shortLabel;
    btn.append(title);

    btn.addEventListener("click", () => selectCuratedCorpus(corpus.id));
    corpusStrip.append(btn);
  }

  // 5th button: Custom Paste / Upload Corpus
  {
    const customBtn = document.createElement("button");
    customBtn.type = "button";
    customBtn.className = "corpus-btn";
    customBtn.dataset.corpus = "__custom__";
    customBtn.setAttribute("aria-pressed", "false");

    const title = document.createElement("strong");
    title.textContent = "Custom";
    customBtn.append(title);
    customBtn.addEventListener("click", () => openCustomCorpusMode());
    corpusStrip.append(customBtn);
  }

  // Custom corpus chunking + upload wiring
  const syncChunkSliders = () => {
    const maxC = Number(chunkSizeInput.value);
    const maxAllowedOverlap = Math.floor(maxC * 0.45);
    if (Number(chunkOverlapInput.value) > maxAllowedOverlap) {
      chunkOverlapInput.value = String(maxAllowedOverlap);
    }
    chunkSizeOut.textContent = `${maxC} chars`;
    chunkOverlapOut.textContent = `${chunkOverlapInput.value} chars`;
  };
  chunkSizeInput.addEventListener("input", () => {
    syncChunkSliders();
    if (isCustomCorpus) applyCustomText({ autoRun: false });
  });
  chunkOverlapInput.addEventListener("input", () => {
    syncChunkSliders();
    if (isCustomCorpus) applyCustomText({ autoRun: false });
  });
  applyCustomBtn.addEventListener("click", () => applyCustomText({ autoRun: true }));

  uploadCorpusBtn.addEventListener("click", () => corpusFileInput.click());
  corpusFileInput.addEventListener("change", async () => {
    const file = corpusFileInput.files?.[0];
    corpusFileInput.value = "";
    if (!file) return;
    try {
      const raw = await file.text();
      const parsed = parseUploadedCorpus(file.name, raw, {
        maxChars: Number(chunkSizeInput.value),
        overlapChars: Number(chunkOverlapInput.value),
      });
      if (parsed.format !== "json") {
        customTextInput.value = raw;
      } else {
        customTextInput.value = parsed.chunks.map((c) => `# ${c.title}\n${c.text}`).join("\n\n");
      }
      if (parsed.suggestedQuery) {
        queryInput.value = parsed.suggestedQuery;
      }
      applyCustomText({
        title: parsed.title,
        autoRun: true,
        preParsed: parsed.format === "json" ? parsed : null,
      });
    } catch (err) {
      setStatus(`Could not load corpus file: ${err?.message || err}`, "err");
    }
  });

  // Query command bar wiring
  queryInput.addEventListener("input", () => {
    syncStaleQueryBadge();
    syncQueryChipActive();
  });
  queryInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      runPipeline({ mode: "auto" });
    }
  });

  runFullBtn.addEventListener("click", () => void triggerSearchOrEnablePack("auto"));
  runDenseBtn.addEventListener("click", () => void triggerSearchOrEnablePack("dense-only"));
  runBm25Btn.addEventListener("click", () => runPipeline({ mode: "bm25-only" }));

  // Bump chart Column 2 switcher
  const setBumpMid = (which) => {
    bumpMiddleColumn = which;
    bumpMidDenseBtn.classList.toggle("active", which === "dense");
    bumpMidDenseBtn.setAttribute("aria-pressed", String(which === "dense"));
    bumpMidHybridBtn.classList.toggle("active", which === "hybrid");
    bumpMidHybridBtn.setAttribute("aria-pressed", String(which === "hybrid"));
    renderBumpChart();
  };
  bumpMidDenseBtn.addEventListener("click", () => setBumpMid("dense"));
  bumpMidHybridBtn.addEventListener("click", () => setBumpMid("hybrid"));

  // Hybrid Fusion Lab live controls (instant recomputation, zero model re-inference!)
  const setFusionMode = (next) => {
    fusionMode = next;
    fusionRrfBtn.classList.toggle("active", next === "rrf");
    fusionRrfBtn.setAttribute("aria-pressed", String(next === "rrf"));
    fusionAlphaBtn.classList.toggle("active", next === "alpha");
    fusionAlphaBtn.setAttribute("aria-pressed", String(next === "alpha"));
    rrfKRow.hidden = next !== "rrf";
    refreshDerivedViews();
  };
  fusionRrfBtn.addEventListener("click", () => setFusionMode("rrf"));
  fusionAlphaBtn.addEventListener("click", () => setFusionMode("alpha"));

  alphaInput.addEventListener("input", () => {
    fusionAlpha = Number(alphaInput.value);
    alphaOut.textContent = `${Math.round(fusionAlpha * 100)}% dense / ${
      Math.round((1 - fusionAlpha) * 100)
    }% BM25`;
    refreshDerivedViews();
  });

  rrfKInput.addEventListener("input", () => {
    fusionRrfK = Number(rrfKInput.value);
    rrfKOut.textContent = `k = ${fusionRrfK}`;
    refreshDerivedViews();
  });

  includeRerankToggle.addEventListener("click", () => {
    includeRerankInHybrid = !includeRerankInHybrid;
    includeRerankToggle.setAttribute("aria-checked", String(includeRerankInHybrid));
    includeRerankToggle.classList.toggle("active", includeRerankInHybrid);
    refreshDerivedViews();
  });

  sortSelect.addEventListener("change", () => {
    activeSort = sortSelect.value;
    renderRankedPassages();
  });

  // Canvas pointer & keyboard interaction
  function canvasCssCoords(e) {
    const rect = constellationCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    return {
      x: ((e.clientX - rect.left) / rect.width) * lastCssWidth,
      y: ((e.clientY - rect.top) / rect.height) * lastCssHeight,
    };
  }

  constellationCanvas.addEventListener("pointermove", (e) => {
    if (!lastLayout.nodes.length) return;
    const pt = canvasCssCoords(e);
    if (!pt) return;
    const hit = hitTestConstellation(pt.x, pt.y, lastLayout.nodes, { maxRadius: 22 });
    setHoveredIndex(hit ? hit.index : null);
  });
  constellationCanvas.addEventListener("pointerleave", () => {
    if (hoveredIndex != null) setHoveredIndex(null);
  });
  constellationCanvas.addEventListener("click", (e) => {
    if (!lastLayout.nodes.length) return;
    const pt = canvasCssCoords(e);
    if (!pt) return;
    const hit = hitTestConstellation(pt.x, pt.y, lastLayout.nodes, { maxRadius: 24 });
    toggleSelectedIndex(hit ? hit.index : null, true);
  });
  constellationCanvas.addEventListener("keydown", (e) => {
    if (!currentSnapshot?.rows?.length) return;
    const order = currentSnapshot.stagesAvailable.rerank
      ? currentSnapshot.orders.rerank
      : currentSnapshot.stagesAvailable.dense
      ? currentSnapshot.orders.dense
      : currentSnapshot.orders.bm25;
    if (!order.length) return;

    const curIdx = selectedIndex ?? hoveredIndex;
    const curPos = curIdx != null ? order.indexOf(curIdx) : -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      const next = order[(curPos + 1) % order.length];
      selectedIndex = next;
      hoveredIndex = null;
      drawConstellation();
      renderBumpChart();
      updateConstellationHint();
      syncLinkedHighlights(false);
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      const prev = order[(curPos - 1 + order.length) % order.length];
      selectedIndex = prev;
      hoveredIndex = null;
      drawConstellation();
      renderBumpChart();
      updateConstellationHint();
      syncLinkedHighlights(false);
    } else if (e.key === "Escape") {
      selectedIndex = null;
      hoveredIndex = null;
      drawConstellation();
      renderBumpChart();
      updateConstellationHint();
      syncLinkedHighlights(false);
    }
  });

  // Responsive HiDPI redraw on resize & light/dark color-scheme transitions
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => drawConstellation());
    ro.observe(constellationCanvas);
  }
  const darkMq = window.matchMedia?.("(prefers-color-scheme: dark)");
  darkMq?.addEventListener?.("change", () => drawConstellation());

  // Accessible Inspector Tablist with ArrowLeft / ArrowRight / Home / End
  const tabButtons = [...document.querySelectorAll('[role="tab"][data-tab]')];
  const tabPanels = [...document.querySelectorAll('[role="tabpanel"][data-panel]')];

  function activateTab(tabName) {
    for (const btn of tabButtons) {
      const active = btn.dataset.tab === tabName;
      btn.setAttribute("aria-selected", String(active));
      btn.tabIndex = active ? 0 : -1;
      btn.classList.toggle("active", active);
    }
    for (const panel of tabPanels) {
      panel.hidden = panel.dataset.panel !== tabName;
    }
  }

  tabButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      let targetIdx = null;
      if (e.key === "ArrowRight") targetIdx = (idx + 1) % tabButtons.length;
      else if (e.key === "ArrowLeft") targetIdx = (idx - 1 + tabButtons.length) % tabButtons.length;
      else if (e.key === "Home") targetIdx = 0;
      else if (e.key === "End") targetIdx = tabButtons.length - 1;
      if (targetIdx !== null) {
        e.preventDefault();
        activateTab(tabButtons[targetIdx].dataset.tab);
        tabButtons[targetIdx].focus();
      }
    });
  });

  // Copy & Download benchmark export actions
  const wireCopy = (btn, getter, label) => {
    btn.addEventListener("click", async () => {
      const content = getter();
      if (!content) return;
      try {
        await copyToClipboard(content);
        setStatus(`Copied ${label} benchmark report to clipboard.`, "ok");
      } catch {
        setStatus(`Clipboard unavailable — select and copy the ${label} block manually.`, "err");
      }
    });
  };
  wireCopy(copyMdBtn, () => lastMarkdown, "Markdown");
  wireCopy(copyCsvBtn, () => lastCsv, "CSV");
  wireCopy(copyJsonBtn, () => lastJson, "JSON");

  const exportStem = () => `rag-benchmark-${currentCorpusId}`;
  dlMdBtn.addEventListener("click", () => {
    if (!lastMarkdown) return;
    downloadTextFile(`${exportStem()}.md`, lastMarkdown, "text/markdown;charset=utf-8");
    setStatus(`Downloaded ${exportStem()}.md locally.`, "ok");
  });
  dlCsvBtn.addEventListener("click", () => {
    if (!lastCsv) return;
    downloadTextFile(`${exportStem()}.csv`, lastCsv, "text/csv;charset=utf-8");
    setStatus(`Downloaded ${exportStem()}.csv locally.`, "ok");
  });
  dlJsonBtn.addEventListener("click", () => {
    if (!lastJson) return;
    downloadTextFile(`${exportStem()}.json`, lastJson, "application/json;charset=utf-8");
    setStatus(`Downloaded ${exportStem()}.json locally.`, "ok");
  });

  // Clean worker & ObjectURL release on pagehide
  window.addEventListener("pagehide", () => {
    runSeq++;
    embedBusy = false;
    rerankBusy = false;
    stopPulseAnimation();
    revokeAllDownloadUrls();
    embedClient.dispose();
    rerankClient.dispose();
  });

  // Initial boot: activate Passages tab & run instant BM25 on Corpus 1
  syncChunkSliders();
  activateTab("passages");
  selectCuratedCorpus(CORPORA[0].id, { autoRun: false });
}
