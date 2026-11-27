// Shared client engine, 100% procedural Canvas 2D document generators (zero bundled images),
// and layout BBox overlay helpers for IBM Granite-Docling 258M (/models/granite-docling-258m/).

import { docLocToPixelRect, docTagsToMarkdown, docTagsToSafeHtml, parseDocTags } from "./docling-core.mjs";

export { docLocToPixelRect, docTagsToMarkdown, docTagsToSafeHtml, parseDocTags };

export const MODEL_INFO = {
  modelId: "onnx-community/granite-docling-258M-ONNX",
  upstreamId: "ibm-granite/granite-docling-258M",
  runtime: "transformers.js",
  dtype: "fp32",
  sizeMB: 1094.6,
  requiresWebGPU: false,
};

export const PROMPTS = [
  { id: "docling", label: "Full page → DocTags", text: "Convert this page to docling." },
  { id: "table", label: "Table → OTSL", text: "Convert table to OTSL." },
  { id: "formula", label: "Formula → LaTeX", text: "Convert formula to latex." },
  { id: "code", label: "Code → Text", text: "Convert code to text." },
];

const WORKER_URL = "/web-ai-showcase/models/granite-docling-258m/worker.js";

export class GraniteDoclingEngine {
  constructor() {
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "embed:q8 · vision:q8 · decoder:q4";
    this.onProgress = null;
    this._loadWaiters = [];
    this._probeWaiters = [];
    this._active = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return;
    this.worker = new Worker(WORKER_URL, { type: "module" });
    this.worker.addEventListener("message", (e) => this._onMessage(e.data));
    this.worker.addEventListener("error", (e) => {
      this._rejectAll(new Error(e.message || "Granite-Docling worker failed to start"));
    });
  }

  _rejectAll(err) {
    for (const w of this._loadWaiters) w.reject(err);
    this._loadWaiters = [];
    if (this._active) {
      this._active.reject(err);
      this._active = null;
    }
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "probe-result":
        for (const w of this._probeWaiters) w.resolve(msg.gpu);
        this._probeWaiters = [];
        break;
      case "ready":
        this.ready = true;
        this.device = msg.device || "wasm";
        if (msg.dtype) this.dtype = msg.dtype;
        for (const w of this._loadWaiters) w.resolve({ device: this.device, dtype: this.dtype });
        this._loadWaiters = [];
        break;
      case "prompt":
        if (this._active && this._active.id === msg.id) {
          this._active.onPrompt?.(msg.template, msg.prompt);
        }
        break;
      case "shape":
        if (this._active && this._active.id === msg.id) {
          this._active.onShape?.({ promptTokens: msg.promptTokens, pixelValues: msg.pixelValues });
        }
        break;
      case "token":
        if (this._active && this._active.id === msg.id) {
          this._active.onToken?.(msg.token, msg.t, msg.tokens);
        }
        break;
      case "done":
        if (this._active && this._active.id === msg.id) {
          this._active.resolve({
            docTags: msg.docTags,
            ms: msg.ms,
            tokens: msg.tokens,
            promptTokens: msg.promptTokens,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
          });
          this._active = null;
        }
        break;
      case "error":
        if (this._active && this._active.id === msg.id) {
          this._active.reject(new Error(msg.message));
          this._active = null;
        } else {
          this._rejectAll(new Error(msg.message));
        }
        break;
    }
  }

  probeGPU() {
    this._ensureWorker();
    return new Promise((resolve) => {
      this._probeWaiters.push({ resolve });
      this.worker.postMessage({ type: "probe" });
    });
  }

  load(onProgress, { backend = "auto" } = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype });
    }
    this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      this.worker.postMessage({ type: "load", backend });
    });
  }

  convert(imageURL, prompt, { maxTokens = 384, onToken, onPrompt, onShape } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Granite-Docling 258M is not initialised yet."));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._active = { id, onToken, onPrompt, onShape, resolve, reject };
      this.worker.postMessage({ type: "run", id, image: imageURL, prompt, maxTokens });
    });
  }

  async dispose() {
    if (!this.worker) return;
    try {
      this.worker.postMessage({ type: "dispose" });
    } catch { /* ignore */ }
    await new Promise((r) => setTimeout(r, 80));
    try {
      this.worker.terminate();
    } catch { /* ignore */ }
    this.worker = null;
    this.ready = false;
  }
}

// ── Procedural Canvas 2D Sample Document Generators (zero bundled rasters) ─────────────────────

function drawInvoiceCanvas(ctx, W, H) {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = "#111111";
  ctx.font = "700 26px Georgia, serif";
  ctx.fillText("Quarterly Cloud Invoice #412", 28, 48);

  ctx.fillStyle = "#222222";
  ctx.font = "500 17px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("Bill To: Elena Vance", 28, 84);
  ctx.fillText("Email: elena.vance@northstar.example", 28, 110);

  // Clean 3-column table fitting comfortably in 560px
  const x0 = 28;
  const y0 = 132;
  const cols = [264, 96, 144];
  const headers = ["Service", "Hours", "Amount"];
  const rows = [
    ["GPU Profiling Audit", "8", "$1,200.00"],
    ["Edge Cache Setup", "4", "$700.00"],
  ];
  const rowH = 38;
  const totalW = cols.reduce((a, b) => a + b, 0);

  ctx.fillStyle = "#eef0f7";
  ctx.fillRect(x0, y0, totalW, rowH);
  ctx.strokeStyle = "#222222";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x0, y0, totalW, rowH * (rows.length + 1));

  let cx = x0;
  ctx.fillStyle = "#111111";
  ctx.font = "700 16px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  for (let i = 0; i < headers.length; i++) {
    ctx.fillText(headers[i], cx + 10, y0 + 25);
    if (i > 0) {
      ctx.beginPath();
      ctx.moveTo(cx, y0);
      ctx.lineTo(cx, y0 + rowH * (rows.length + 1));
      ctx.stroke();
    }
    cx += cols[i];
  }

  ctx.font = "400 16px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  rows.forEach((row, rIdx) => {
    const ry = y0 + rowH * (rIdx + 1);
    ctx.beginPath();
    ctx.moveTo(x0, ry);
    ctx.lineTo(x0 + totalW, ry);
    ctx.stroke();
    let rx = x0;
    row.forEach((cell, cIdx) => {
      ctx.fillText(cell, rx + 10, ry + 25);
      rx += cols[cIdx];
    });
  });

  ctx.font = "700 20px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("Total Due: $1,900.00 USD", 28, 286);

  ctx.font = "400 16px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("Phone: +1-415-555-0194", 28, 322);
  ctx.fillText("IBAN: DE89370400440532013000", 28, 352);
}

function drawReportCanvas(ctx, W, H) {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = "#111111";
  ctx.font = "700 26px Georgia, serif";
  ctx.fillText("Local Web AI Latency Report", 28, 52);

  ctx.font = "700 19px Georgia, serif";
  ctx.fillText("1. Executive Summary", 28, 102);

  ctx.font = "400 17px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("Running ONNX models in Web Workers keeps user", 28, 134);
  ctx.fillText("documents private with zero server uploads.", 28, 160);

  ctx.font = "700 19px Georgia, serif";
  ctx.fillText("2. Measured Benchmarks", 28, 212);

  const items = [
    "- PP-OCRv5 Mobile: 46 ms in WASM.",
    "- Granite-Docling 258M: full DocTags.",
    "- FunctionGemma 270M: 349 ms WebGPU.",
  ];
  ctx.font = "400 17px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  items.forEach((line, idx) => ctx.fillText(line, 36, 248 + idx * 32));

  ctx.font = "700 19px Georgia, serif";
  ctx.fillText("3. Conclusion: 100% Client-Side", 28, 366);
}

function drawFormulaCanvas(ctx, W, H) {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = "#111111";
  ctx.font = "700 26px Georgia, serif";
  ctx.fillText("Quadratic Formula", 28, 56);

  ctx.font = "400 18px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("For any quadratic equation a x^2 + b x + c = 0:", 28, 104);

  ctx.fillStyle = "#111111";
  ctx.font = "700 32px Georgia, serif";
  ctx.fillText("x = (-b +/- sqrt(b^2 - 4ac)) / 2a", 28, 194);

  ctx.font = "400 18px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("The discriminant D = b^2 - 4ac determines the number of real roots.", 28, 274);
}

function drawCodeCanvas(ctx, W, H) {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = "#111111";
  ctx.font = "700 24px Georgia, serif";
  ctx.fillText("Listing 1: Streaming SHA-256", 28, 52);

  ctx.fillStyle = "#f4f5f7";
  ctx.strokeStyle = "#c8ccd4";
  ctx.lineWidth = 1.5;
  ctx.fillRect(28, 78, W - 56, 232);
  ctx.strokeRect(28, 78, W - 56, 232);

  ctx.fillStyle = "#111111";
  ctx.font = "500 17px ui-monospace, SFMono-Regular, Menlo, monospace";
  const codeLines = [
    "export async function hashStream(s) {",
    "  const h = createSha256();",
    "  for await (const chunk of s) {",
    "    h.update(chunk);",
    "  }",
    "  return h.digestHex();",
    "}",
  ];
  codeLines.forEach((line, idx) => ctx.fillText(line, 44, 114 + idx * 28));

  ctx.font = "400 17px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("Hashes weights in O(1) memory.", 28, 354);
}

export const SAMPLE_DOCS = {
  invoice: {
    id: "invoice",
    title: "Quarterly Invoice (Table + PII)",
    defaultPrompt: "Convert this page to docling.",
    draw: drawInvoiceCanvas,
  },
  report: {
    id: "report",
    title: "Engineering Latency Report",
    defaultPrompt: "Convert this page to docling.",
    draw: drawReportCanvas,
  },
  formula: {
    id: "formula",
    title: "Quadratic Formula Excerpt",
    defaultPrompt: "Convert this page to docling.",
    draw: drawFormulaCanvas,
  },
  code: {
    id: "code",
    title: "Code Listing Excerpt",
    defaultPrompt: "Convert this page to docling.",
    draw: drawCodeCanvas,
  },
};

export function renderSampleToCanvas(canvas, key = "invoice", W = 560, H = 400) {
  const spec = SAMPLE_DOCS[key] || SAMPLE_DOCS.invoice;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  spec.draw(ctx, W, H);
  return spec;
}

export async function renderUploadedFileToCanvas(canvas, file, maxSide = 960) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const W = Math.max(1, Math.round(bitmap.width * scale));
  const H = Math.max(1, Math.round(bitmap.height * scale));
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(bitmap, 0, 0, W, H);
  bitmap.close?.();
  return { width: W, height: H };
}

const CAT_COLORS = {
  header: "#3b4cca",
  table: "#0f766e",
  formula: "#b45309",
  code: "#7c3aed",
  list: "#0369a1",
  picture: "#be123c",
  text: "#4b5563",
};

/**
 * Draw parsed DocTags <loc_*> bounding boxes onto an overlay canvas matching the source document.
 */
export function drawLayoutOverlay(
  overlayCanvas,
  elements,
  { activeIndex = -1, enabledCategories = null } = {},
) {
  const ctx = overlayCanvas.getContext("2d");
  const W = overlayCanvas.width;
  const H = overlayCanvas.height;
  ctx.clearRect(0, 0, W, H);

  for (const el of elements || []) {
    if (!el.box) continue;
    if (enabledCategories && !enabledCategories.has(el.category)) continue;
    const rect = docLocToPixelRect(el.box, W, H);
    if (!rect) continue;
    const color = CAT_COLORS[el.category] || CAT_COLORS.text;
    const isActive = el.index === activeIndex;

    ctx.save();
    ctx.fillStyle = color + (isActive ? "3d" : "1c");
    ctx.strokeStyle = color;
    ctx.lineWidth = isActive ? 3 : 1.75;
    ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
    ctx.strokeRect(rect.x, rect.y, rect.w, rect.h);

    const tagLabel = `${el.type}`;
    ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    const tw = ctx.measureText(tagLabel).width + 8;
    const ly = Math.max(0, rect.y - 16);
    ctx.fillStyle = color;
    ctx.fillRect(rect.x, ly, tw, 16);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(tagLabel, rect.x + 4, ly + 11.5);
    ctx.restore();
  }
}
