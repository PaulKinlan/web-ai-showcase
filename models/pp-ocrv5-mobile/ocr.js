// Shared client helpers for every PaddleOCR v5 Mobile (PP-OCRv5) page.
// Owns the Web Worker handshake (zero-copy ImageBitmap transfer + clean dispose), 100% procedural
// canvas sample generators (zero bundled raster images), oriented-polygon + text overlay renderers,
// DBNet probability heatmap renderer, and shared design-system-only CSS.

export const MODEL_INFO = {
  modelId: "PaddlePaddle/PP-OCRv5_mobile_det_onnx",
  recModelId: "PaddlePaddle/PP-OCRv5_mobile_rec_onnx",
  runtime: "onnxruntime-web",
  dtype: "fp32",
  sizeMB: 21.5,
  requiresWebGPU: false,
};

const WORKER_URL = "/web-ai-showcase/models/pp-ocrv5-mobile/worker.js";

export class PpOcrEngine {
  constructor() {
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dictSize = 18383;
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return;
    this.worker = new Worker(WORKER_URL, { type: "module" });
    this.worker.addEventListener("message", (e) => this._onMessage(e.data));
    this.worker.addEventListener("error", (e) => {
      const err = new Error(e.message || "PP-OCRv5 worker failed to start");
      this._rejectAll(err);
    });
  }

  _rejectAll(err) {
    for (const w of this._loadWaiters) w.reject(err);
    this._loadWaiters = [];
    for (const [, p] of this._pending) p.reject(err);
    this._pending.clear();
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device || "wasm";
      if (msg.dictSize) this.dictSize = msg.dictSize;
      for (const w of this._loadWaiters) w.resolve(this);
      this._loadWaiters = [];
    } else if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        p.resolve(msg);
      }
    } else if (msg.type === "error") {
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).reject(new Error(msg.message));
        this._pending.delete(msg.id);
      } else {
        this._rejectAll(new Error(msg.message));
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      this.worker.postMessage({ type: "load" });
    });
  }

  /** Run full 2-stage DBNet detection + CTC recognition on an ImageBitmap (transferred zero-copy). */
  recognize(bitmap, opts = {}) {
    if (!this.worker || !this.ready) {
      bitmap?.close?.();
      return Promise.reject(new Error("PP-OCRv5 Mobile is not initialised yet."));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "run", id, bitmap, opts }, [bitmap]);
    });
  }

  /** Release ORT sessions and terminate the worker cleanly so memory returns to the browser. */
  async dispose() {
    const w = this.worker;
    this.worker = null;
    this.ready = false;
    this._rejectAll(new Error("Model released from memory"));
    if (!w) return;
    try {
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, 350);
        w.addEventListener(
          "message",
          (e) => {
            if (e.data?.type === "disposed") {
              clearTimeout(timer);
              resolve();
            }
          },
          { once: true },
        );
        w.postMessage({ type: "dispose" });
      });
    } catch { /* ignore */ }
    try {
      w.terminate();
    } catch { /* ignore */ }
  }
}

// ── Procedural Canvas Sample Generators (Zero bundled raster images!) ───────────────────────────

export const SAMPLES = [
  {
    id: "receipt",
    label: "Coffee Receipt",
    alt: "Synthetic coffee shop receipt with itemized prices, date, total, and email",
  },
  {
    id: "multilingual",
    label: "Multilingual Sign",
    alt: "Synthetic multilingual transit sign with English, Japanese, Chinese, French, and Spanish",
  },
  {
    id: "invoice",
    label: "Invoice Header",
    alt: "Synthetic business invoice with invoice number, due date, billing email, URL, and total",
  },
  {
    id: "tilted",
    label: "Tilted Note",
    alt: "Synthetic sticky note with angled meeting notes and release metrics",
  },
];

export function renderSampleCanvas(id) {
  const c = document.createElement("canvas");
  if (id === "receipt") {
    c.width = 560;
    c.height = 560;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#faf7f0";
    ctx.fillRect(0, 0, c.width, c.height);
    // Subtle receipt border
    ctx.strokeStyle = "#d8d0c2";
    ctx.lineWidth = 2;
    ctx.strokeRect(20, 18, c.width - 40, c.height - 36);

    ctx.fillStyle = "#1a1917";
    ctx.font = "700 26px system-ui, -apple-system, sans-serif";
    ctx.fillText("NORTHSIDE COFFEE ROASTERS", 52, 72);

    ctx.fillStyle = "#33312d";
    ctx.font = "500 20px ui-monospace, Menlo, monospace";
    ctx.fillText("Date: 2026-11-27  09:42", 52, 114);
    ctx.fillText("Order #4821  Table 7", 52, 148);

    ctx.strokeStyle = "#9c9589";
    ctx.beginPath();
    ctx.moveTo(48, 170);
    ctx.lineTo(512, 170);
    ctx.stroke();

    ctx.fillStyle = "#1a1917";
    ctx.font = "600 22px ui-monospace, Menlo, monospace";
    ctx.fillText("Double Espresso        $4.20", 52, 214);
    ctx.fillText("Almond Croissant       $4.75", 52, 256);
    ctx.fillText("Oat Flat White         $5.40", 52, 298);

    ctx.strokeStyle = "#9c9589";
    ctx.beginPath();
    ctx.moveTo(48, 322);
    ctx.lineTo(512, 322);
    ctx.stroke();

    ctx.fillText("Subtotal              $14.35", 52, 366);
    ctx.fillText("Sales Tax 8%           $1.15", 52, 408);

    ctx.font = "700 26px ui-monospace, Menlo, monospace";
    ctx.fillText("TOTAL DUE             $15.50", 52, 458);

    ctx.fillStyle = "#3b3935";
    ctx.font = "500 18px system-ui, sans-serif";
    ctx.fillText("Receipt help: hello@northside.coffee", 52, 508);
    return c;
  }

  if (id === "multilingual") {
    c.width = 680;
    c.height = 440;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#f4f6fb";
    ctx.fillRect(0, 0, c.width, c.height);

    // Top transit banner
    ctx.fillStyle = "#1d2a5c";
    ctx.fillRect(24, 24, c.width - 48, 92);
    ctx.fillStyle = "#ffffff";
    ctx.font = "700 34px system-ui, -apple-system, sans-serif";
    ctx.fillText("TOKYO CENTRAL STATION", 52, 82);

    ctx.fillStyle = "#111827";
    ctx.font = "700 36px sans-serif";
    ctx.fillText("東京駅 中央出口", 52, 178);

    ctx.font = "600 30px sans-serif";
    ctx.fillText("欢迎光临 Welcome", 52, 246);

    ctx.fillStyle = "#1f2937";
    ctx.font = "600 27px system-ui, sans-serif";
    ctx.fillText("Sortie Est - Salida Este", 52, 314);

    ctx.fillStyle = "#2e2a8a";
    ctx.font = "700 26px ui-monospace, Menlo, monospace";
    ctx.fillText("Platform 4   Track B   10:35", 52, 384);
    return c;
  }

  if (id === "invoice") {
    c.width = 660;
    c.height = 460;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.strokeStyle = "#d4d0c8";
    ctx.lineWidth = 2;
    ctx.strokeRect(18, 18, c.width - 36, c.height - 36);

    ctx.fillStyle = "#1a1917";
    ctx.font = "700 32px Georgia, serif";
    ctx.fillText("INVOICE #INV-2026-0842", 44, 78);

    ctx.fillStyle = "#2b2a27";
    ctx.font = "500 22px system-ui, sans-serif";
    ctx.fillText("Issued: 2026-11-15   Due: 2026-12-15", 44, 134);
    ctx.fillText("Client: Harbor Robotics Studio", 44, 184);
    ctx.fillText("Contact: billing@acme-labs.example", 44, 234);
    ctx.fillText("Pay online: https://acme-labs.example/pay", 44, 284);

    ctx.fillStyle = "#f2efe8";
    ctx.fillRect(42, 318, 576, 86);
    ctx.fillStyle = "#1a1917";
    ctx.font = "700 28px ui-monospace, Menlo, monospace";
    ctx.fillText("AMOUNT DUE: $1,280.00 USD", 64, 372);
    return c;
  }

  // "tilted" — angled sticky note proving oriented DBNet box + deskewed CTC recognition
  c.width = 640;
  c.height = 440;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#efece4";
  ctx.fillRect(0, 0, c.width, c.height);

  ctx.save();
  ctx.translate(320, 220);
  ctx.rotate((-5.5 * Math.PI) / 180);
  ctx.fillStyle = "#fff8d6";
  ctx.fillRect(-260, -165, 520, 330);
  ctx.strokeStyle = "#d9c98a";
  ctx.lineWidth = 2;
  ctx.strokeRect(-260, -165, 520, 330);

  ctx.fillStyle = "#1e1b18";
  ctx.font = "700 32px system-ui, sans-serif";
  ctx.fillText("MEETING NOTES", -220, -96);

  ctx.font = "600 26px system-ui, sans-serif";
  ctx.fillText("Launch Web AI Showcase v2.4", -220, -28);
  ctx.fillText("Model Size: 21.5 MB ONNX", -220, 38);
  ctx.fillText("Ship Target: Friday 14:00", -220, 104);
  ctx.restore();
  return c;
}

// Multilingual visual cards for multi-model/ (Stage 1 PP-OCRv5 Mobile -> Stage 2 mBERT 201-Language ID)
export const MULTI_SAMPLES = [
  {
    id: "fr-poster",
    label: "French Café Sign",
    expectedLang: "French (fra_Latn)",
    alt: "Synthetic French café menu board",
  },
  {
    id: "es-notice",
    label: "Spanish Travel Notice",
    expectedLang: "Spanish (spa_Latn)",
    alt: "Synthetic Spanish railway information notice",
  },
  {
    id: "de-bakery",
    label: "German Bakery Sign",
    expectedLang: "German (deu_Latn)",
    alt: "Synthetic German bakery opening hours sign",
  },
  {
    id: "ja-museum",
    label: "Japanese Museum Sign",
    expectedLang: "Japanese (jpn_Jpan)",
    alt: "Synthetic Japanese museum exhibition notice",
  },
  {
    id: "en-review",
    label: "English Book Blurb",
    expectedLang: "English (eng_Latn)",
    alt: "Synthetic English editorial book card",
  },
];

export function renderMultiSampleCanvas(id) {
  const c = document.createElement("canvas");
  c.width = 640;
  c.height = 380;
  const ctx = c.getContext("2d");

  if (id === "fr-poster") {
    ctx.fillStyle = "#faf7f2";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.strokeStyle = "#c8bfb0";
    ctx.lineWidth = 3;
    ctx.strokeRect(20, 20, 600, 340);
    ctx.fillStyle = "#191816";
    ctx.font = "700 32px Georgia, serif";
    ctx.fillText("BOULANGERIE DU MATIN", 48, 86);
    ctx.font = "500 25px system-ui, sans-serif";
    ctx.fillText("Bonjour et bienvenue dans notre maison.", 48, 152);
    ctx.fillText("Pain chaud tous les matins a sept heures.", 48, 214);
    ctx.fillText("Merci beaucoup pour votre visite aujourd hui.", 48, 276);
    return c;
  }

  if (id === "es-notice") {
    ctx.fillStyle = "#f4f7fb";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.fillStyle = "#1d3557";
    ctx.fillRect(20, 20, 600, 76);
    ctx.fillStyle = "#ffffff";
    ctx.font = "700 30px system-ui, sans-serif";
    ctx.fillText("ESTACION CENTRAL DE TRENES", 48, 69);
    ctx.fillStyle = "#191816";
    ctx.font = "500 24px system-ui, sans-serif";
    ctx.fillText("El proximo tren hacia Madrid sale pronto.", 48, 162);
    ctx.fillText("Por favor mantenga su billete siempre listo.", 48, 226);
    ctx.fillText("Muchas gracias por viajar con nosotros.", 48, 290);
    return c;
  }

  if (id === "de-bakery") {
    ctx.fillStyle = "#fcfaf5";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.strokeStyle = "#bfb8aa";
    ctx.lineWidth = 2;
    ctx.strokeRect(20, 20, 600, 340);
    ctx.fillStyle = "#191816";
    ctx.font = "700 32px system-ui, sans-serif";
    ctx.fillText("STADTBAECKEREI AM MARKT", 48, 86);
    ctx.font = "500 24px system-ui, sans-serif";
    ctx.fillText("Guten Morgen und herzlich willkommen hier.", 48, 156);
    ctx.fillText("Wir backen frisches Brot jeden einzelnen Tag.", 48, 222);
    ctx.fillText("Vielen Dank fuer Ihren freundlichen Besuch.", 48, 288);
    return c;
  }

  if (id === "ja-museum") {
    ctx.fillStyle = "#f8f8f6";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.fillStyle = "#22201d";
    ctx.font = "700 34px sans-serif";
    ctx.fillText("東京現代美術館のご案内", 48, 92);
    ctx.font = "500 28px sans-serif";
    ctx.fillText("本日はご来館ありがとうございます。", 48, 174);
    ctx.fillText("展示室は午前十時から午後六時まで開館。", 48, 248);
    ctx.fillText("写真撮影は指定の場所でお願いします。", 48, 320);
    return c;
  }

  // en-review
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.strokeStyle = "#d4d0c8";
  ctx.lineWidth = 2;
  ctx.strokeRect(20, 20, 600, 340);
  ctx.fillStyle = "#191816";
  ctx.font = "700 30px Georgia, serif";
  ctx.fillText("LOCAL BROWSER INTELLIGENCE", 48, 86);
  ctx.font = "500 24px system-ui, sans-serif";
  ctx.fillText("This model reads printed documents right here.", 48, 156);
  ctx.fillText("Every word stays completely private on device.", 48, 222);
  ctx.fillText("No images are ever uploaded to a remote server.", 48, 288);
  return c;
}

// ── Canvas & Image Helpers ──────────────────────────────────────────────────────────────────────

export function canvasToBitmap(canvas) {
  return createImageBitmap(canvas);
}

export function fileToBitmap(file) {
  return createImageBitmap(file);
}

export function drawImageFit(canvas, bitmap, maxW = 640) {
  const scale = Math.min(maxW / bitmap.width, 1);
  const cw = Math.round(bitmap.width * scale);
  const ch = Math.round(bitmap.height * scale);
  canvas.width = cw;
  canvas.height = ch;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, cw, ch);
  ctx.drawImage(bitmap, 0, 0, cw, ch);
  return { scale, cw, ch };
}

/** Draw oriented OCR polygons + optional recognized text pill onto the canvas. */
export function drawOcrOverlay(
  canvas,
  lines,
  scale,
  { showIndex = true, showText = false, highlightIndex = -1 } = {},
) {
  const ctx = canvas.getContext("2d");
  ctx.font = "600 12px system-ui, -apple-system, sans-serif";

  lines.forEach((line, i) => {
    const isHi = i === highlightIndex;
    const pts = line.points;
    ctx.beginPath();
    ctx.moveTo(pts[0].x * scale, pts[0].y * scale);
    for (let k = 1; k < pts.length; k++) {
      ctx.lineTo(pts[k].x * scale, pts[k].y * scale);
    }
    ctx.closePath();
    ctx.lineWidth = isHi ? 3 : 2;
    ctx.strokeStyle = isHi ? "rgba(21, 108, 50, 0.98)" : "rgba(63, 53, 232, 0.92)";
    ctx.fillStyle = isHi ? "rgba(21, 108, 50, 0.18)" : "rgba(63, 53, 232, 0.11)";
    ctx.fill();
    ctx.stroke();

    if (showIndex || showText) {
      const bx = Math.max(0, line.box.x0 * scale);
      const by = Math.max(16, line.box.y0 * scale);
      const label = showText
        ? `${i + 1}. ${line.text.slice(0, 28)}${line.text.length > 28 ? "…" : ""}`
        : String(i + 1);
      const tw = ctx.measureText(label).width + 8;
      ctx.fillStyle = isHi ? "rgba(21, 108, 50, 0.95)" : "rgba(63, 53, 232, 0.92)";
      ctx.fillRect(bx, by - 16, Math.min(tw, canvas.width - bx), 16);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, bx + 4, by - 4);
    }
  });
}

/** Paint the DBNet probability map (Uint8, mapW×mapH) into a canvas. */
export function drawHeatmap(canvas, heat, mapW, mapH, displayW = 360) {
  const scale = displayW / mapW;
  canvas.width = Math.round(mapW * scale);
  canvas.height = Math.round(mapH * scale);
  const off = new OffscreenCanvas(mapW, mapH);
  const octx = off.getContext("2d");
  const img = octx.createImageData(mapW, mapH);
  for (let i = 0; i < heat.length; i++) {
    const v = heat[i];
    // Deep slate background → vivid indigo → bright cyan/white peak
    img.data[i * 4] = Math.round(18 + (v * 110) / 255);
    img.data[i * 4 + 1] = Math.round(18 + (v * 140) / 255);
    img.data[i * 4 + 2] = Math.round(36 + (v * 219) / 255);
    img.data[i * 4 + 3] = 255;
  }
  octx.putImageData(img, 0, 0);
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

// ── Shared Design-System-Only CSS (ZERO raw hex colors!) ────────────────────────────────────────

export const PPOCR_CSS = `
.two-col {
  display: flex;
  flex-wrap: wrap;
  gap: 1.1rem;
  align-items: flex-start;
}
.two-col > * {
  flex: 1 1 300px;
  min-inline-size: 0;
}
.canvas-frame {
  position: relative;
  inline-size: 100%;
  background: var(--bg-raised);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
  padding: 0.45rem;
}
.ocr-canvas {
  inline-size: 100%;
  block-size: auto;
  display: block;
  max-inline-size: 100%;
  border-radius: calc(var(--radius) - 5px);
}
.sample-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin: 0.65rem 0;
}
.sample-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  min-block-size: 44px;
  padding: 0.45rem 0.8rem;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-strong);
  background: var(--bg-raised);
  color: var(--color);
  font-family: var(--font-body);
  font-size: 0.85rem;
  font-weight: 500;
  cursor: pointer;
  transition: border-color 0.15s ease, background-color 0.15s ease;
}
.sample-btn:hover {
  border-color: var(--accent);
}
.sample-btn.active {
  border-color: var(--accent);
  background: color-mix(in srgb, var(--accent) 12%, var(--bg-raised));
  color: var(--accent);
  font-weight: 600;
}
.dropzone {
  border: 2px dashed var(--border-strong);
  border-radius: var(--radius);
  background: var(--bg-raised);
  color: var(--color);
  padding: 0.75rem 1rem;
  min-block-size: 44px;
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  cursor: pointer;
  font-size: 0.86rem;
  transition: border-color 0.15s ease, background-color 0.15s ease;
}
.dropzone.drag {
  border-color: var(--accent);
  background: var(--bg-secondary);
}
.dropzone:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
.controls-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.6rem;
  align-items: center;
  margin: 0.65rem 0;
}
.controls-row button {
  min-block-size: 44px;
}
.check-toggle {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  min-block-size: 44px;
  min-inline-size: 44px;
  font-size: 0.84rem;
  cursor: pointer;
}
.check-toggle input[type="checkbox"] {
  flex: none;
  inline-size: 1.5rem;
  block-size: 1.5rem;
  min-inline-size: 24px;
  min-block-size: 24px;
  margin: 0;
  cursor: pointer;
}
.param-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 200px), 1fr));
  gap: 0.75rem 1rem;
  margin: 0.6rem 0;
}
.param {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
  min-inline-size: 0;
}
.param label {
  font-size: 0.82rem;
  color: var(--muted);
}
.param input[type="range"] {
  inline-size: 100%;
  min-block-size: 44px;
}
.big-verdict {
  font-size: 1.25rem;
  font-weight: 600;
  margin: 0.35rem 0;
  display: flex;
  gap: 0.5rem;
  align-items: baseline;
  flex-wrap: wrap;
}
.count-num {
  font-family: var(--font-mono);
  font-size: 1.55rem;
  font-weight: 700;
  color: var(--accent);
}
.readout {
  display: flex;
  flex-wrap: wrap;
  gap: 0.55rem 1rem;
  font-family: var(--font-mono);
  font-size: 0.78rem;
  color: var(--muted);
  margin-block-start: 0.5rem;
}
.readout b {
  color: var(--color);
  font-weight: 600;
}
.ocr-list {
  list-style: none;
  padding: 0;
  margin: 0.6rem 0;
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
  max-block-size: 320px;
  overflow: auto;
}
.ocr-list li {
  display: grid;
  grid-template-columns: 2rem minmax(0, 1fr) auto;
  gap: 0.55rem;
  align-items: center;
  padding: 0.4rem 0.55rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--bg-raised);
  font-size: 0.86rem;
}
.ocr-list li[role="button"] {
  min-block-size: 44px;
  cursor: pointer;
}
.ocr-list li.is-selected {
  border-color: var(--good);
  background: color-mix(in srgb, var(--good) 8%, var(--bg-raised));
}
.line-idx {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  inline-size: 1.75rem;
  block-size: 1.75rem;
  border-radius: 6px;
  background: var(--accent);
  color: var(--accent-ink);
  font-family: var(--font-mono);
  font-size: 0.78rem;
  font-weight: 700;
}
.line-text {
  font-family: var(--font-mono);
  color: var(--color);
  word-break: break-word;
  overflow-wrap: anywhere;
}
.line-meta {
  font-family: var(--font-mono);
  font-size: 0.74rem;
  color: var(--muted);
  white-space: nowrap;
}
.inside-table {
  inline-size: 100%;
  border-collapse: collapse;
  font-size: 0.84rem;
  margin-block-start: 0.4rem;
}
.inside-table th,
.inside-table td {
  text-align: start;
  padding: 0.4rem 0.55rem;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
  overflow-wrap: anywhere;
}
.inside-table th {
  color: var(--muted);
  font-weight: 600;
  inline-size: 28%;
}
.heat-canvas {
  inline-size: 100%;
  max-inline-size: 380px;
  block-size: auto;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  display: block;
}
.char-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 0.25rem;
  margin: 0.45rem 0;
}
.char-chip {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  padding: 0.22rem 0.35rem;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--bg-raised);
  font-family: var(--font-mono);
  min-inline-size: 2rem;
}
.char-chip .ch {
  font-size: 0.92rem;
  font-weight: 600;
  color: var(--color);
}
.char-chip .cp {
  font-size: 0.65rem;
  color: var(--muted);
}
.char-chip.hi {
  border-color: color-mix(in srgb, var(--good) 55%, var(--border));
}
.char-chip.mid {
  border-color: color-mix(in srgb, var(--warn) 65%, var(--border));
}
.char-chip.lo {
  border-color: color-mix(in srgb, var(--bad) 65%, var(--border));
}
.entity-badge {
  display: inline-block;
  padding: 0.08rem 0.38rem;
  border-radius: 5px;
  font-family: var(--font-mono);
  font-size: 0.72rem;
  font-weight: 600;
  margin-inline-start: 0.35rem;
  background: color-mix(in srgb, var(--accent) 8%, var(--bg-raised));
  color: var(--accent);
}
.entity-badge.amount {
  background: color-mix(in srgb, var(--good) 8%, var(--bg-raised));
  color: var(--good);
}
.entity-badge.date {
  background: color-mix(in srgb, var(--warn) 8%, var(--bg-raised));
  color: var(--warn);
}
.transcript-box {
  inline-size: 100%;
  min-block-size: 120px;
  padding: 0.65rem 0.75rem;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-strong);
  background: var(--bg-raised);
  color: var(--color);
  font-family: var(--font-mono);
  font-size: 0.84rem;
  line-height: 1.5;
  resize: vertical;
}
.prob-bar-row {
  display: grid;
  grid-template-columns: minmax(0, 11rem) minmax(0, 1fr) 3.6rem;
  gap: 0.5rem;
  align-items: center;
  margin: 0.3rem 0;
  font-size: 0.82rem;
}
.prob-track {
  block-size: 10px;
  border-radius: 999px;
  background: var(--bg-secondary);
  overflow: hidden;
  border: 1px solid var(--border);
}
.prob-fill {
  block-size: 100%;
  background: var(--accent);
  border-radius: 999px;
}
.privacy-note {
  font-size: 0.78rem;
  color: var(--muted);
  margin: 0.45rem 0 0;
}
.stage-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 300px), 1fr));
  gap: 1rem;
  margin: 0.75rem 0;
}
.stage-card {
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--bg-secondary);
  padding: 0.85rem 1rem;
  min-inline-size: 0;
}
.stage-card h4 {
  margin: 0 0 0.4rem;
  font-family: var(--font-display);
  font-size: 1rem;
  font-weight: 400;
}
.bar-split {
  display: flex;
  block-size: 12px;
  inline-size: 100%;
  border-radius: 999px;
  overflow: hidden;
  background: var(--bg-secondary);
  border: 1px solid var(--border);
  margin: 0.4rem 0;
}
.bar-det {
  background: var(--accent);
}
.bar-rec {
  background: var(--good);
}
@media (prefers-reduced-motion: reduce) {
  .sample-btn,
  .dropzone {
    transition: none;
  }
}
@media (max-width: 640px) {
  .inside-table th {
    inline-size: 36%;
  }
  .prob-bar-row {
    grid-template-columns: minmax(0, 8.5rem) minmax(0, 1fr) 3.2rem;
  }
}
`;
