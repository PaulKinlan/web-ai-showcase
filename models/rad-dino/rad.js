// Front-end lifecycle-safe Web Worker clients, procedural 518x518 thoracic X-ray phantom
// plate renderer (zero raster binaries), perturbation generator, 37x37 canvas heatmap & quadrant
// renderers, drag-and-drop / paste wiring, and tracked Blob downloads for Microsoft RAD-DINO.
//
// DOM-only node construction (no HTML string sinks), zero raw hex colors, strict FIFO worker queues,
// err.isDisposed = true on dispose.

import {
  BIO_CLINICALBERT_SIZE_MB,
  computeBoundedDimensions,
  DTYPE,
  flattenRgbaToBlackRgb,
  GRID_SIZE,
  HIDDEN_SIZE,
  IMAGE_SIZE,
  LUNG_QUADRANTS,
  PHANTOM_PLATES,
  TOTAL_TOKENS,
  validateImageDimensions,
  WASM_SIZE_MB,
} from "./rad-core.mjs";

const RAD_WORKER_URL = new URL("./worker.js", import.meta.url);
const BIO_CLINICALBERT_WORKER_URL = new URL("../bio-clinicalbert/worker.js", import.meta.url);

function makeDisposeError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

// ── Shared FIFO Worker Client Base ───────────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
    this.onProgress = null;
    this._loadId = 0;
    this._activeLoadId = null;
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
      this._teardownWorker(err);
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

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this._activeLoadId = null;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch { /* ignore */ }
      }
      try {
        w.terminate();
      } catch { /* ignore */ }
    }

    const loadWaiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const lw of loadWaiters) lw.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    while (this._inFlight == null && this._queue.length && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        if (job.transfer && job.transfer.length) {
          this.worker.postMessage(job.payload, job.transfer);
        } else {
          this.worker.postMessage(job.payload);
        }
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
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
    this._pumpQueue();
  }

  _resolveReady(info) {
    this.ready = true;
    this._activeLoadId = null;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.resolve(info);
    this._pumpQueue();
  }

  _handleError(msg) {
    if (
      msg.id == null &&
      msg.loadId != null &&
      this._activeLoadId != null &&
      msg.loadId !== this._activeLoadId
    ) {
      return;
    }
    const err = new Error(msg.message || `${this._name} worker error`);
    if (msg.id != null) {
      this._settle(msg.id, (job) => job.reject(err));
    } else if (!this.ready || this._loadWaiters.length > 0) {
      this._teardownWorker(err);
    } else {
      const firstKey = this._pending.keys().next().value;
      if (firstKey != null) this._settle(firstKey, (job) => job.reject(err));
    }
  }

  load(onProgress, extra = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    if (this._loadWaiters.length > 0) {
      return new Promise((resolve, reject) => {
        this._loadWaiters.push({ resolve, reject });
      });
    }
    const loadId = ++this._loadId;
    this._activeLoadId = loadId;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      worker.postMessage({ type: "load", loadId, ...extra });
    });
  }

  _enqueue(payload, transfer = [], extraMeta = {}) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject, ...extraMeta });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} disposed`) {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── RadDinoEngine (./worker.js) ──────────────────────────────────────────────

export class RadDinoEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: RAD_WORKER_URL, name: "RAD-DINO" });
    this.device = "wasm";
    this.dtype = DTYPE;
    this.dtypeLabel = "q8 (WASM)";
    this.sizeMB = WASM_SIZE_MB;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      dtypeLabel: this.dtypeLabel,
      sizeMB: this.sizeMB,
    };
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) {
          break;
        }
        this.device = msg.device || "wasm";
        this.dtype = msg.dtype || DTYPE;
        this.dtypeLabel = msg.dtypeLabel || "q8 (WASM)";
        this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "features":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            dims: msg.dims || [1, TOTAL_TOKENS, HIDDEN_SIZE],
            seqLen: msg.seqLen ?? TOTAL_TOKENS,
            hidden: msg.hidden ?? HIDDEN_SIZE,
            patchStart: msg.patchStart ?? 1,
            numRegisters: msg.numRegisters ?? 0,
            gridSize: msg.gridSize ?? GRID_SIZE,
            numPatches: msg.numPatches ?? GRID_SIZE * GRID_SIZE,
            nanCount: Number(msg.nanCount) || 0,
            clsNorm: Number(msg.clsNorm) || 0,
            clsSample: Array.isArray(msg.clsSample) ? msg.clsSample : [],
            clsUnit: msg.clsUnit,
            meanPatchUnit: msg.meanPatchUnit,
            fusedUnit: msg.fusedUnit,
            patchNorms: msg.patchNorms,
            patchCosToCls: msg.patchCosToCls,
            patchUnitFlat: msg.patchUnitFlat || null,
            pcaRgb: msg.pcaRgb || null,
            pcaPc1: msg.pcaPc1 || null,
            pcaVariance: Array.isArray(msg.pcaVariance) ? msg.pcaVariance : [0, 0, 0],
            ms: Number(msg.ms) || 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
            dtypeLabel: msg.dtypeLabel || this.dtypeLabel,
            sizeMB: msg.sizeMB ?? this.sizeMB,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  extract({ rgb = null, width = 0, height = 0, includePatches = true, includePca = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("RAD-DINO is not initialised yet."));
    }
    const check = validateImageDimensions(width, height);
    if (!check.ok) return Promise.reject(new Error(check.error));
    if (!rgb || rgb.length !== check.width * check.height * 3) {
      return Promise.reject(new Error("Invalid RGB pixel buffer for RAD-DINO."));
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgb);
    return this._enqueue(
      {
        type: "extract",
        id,
        rgb: copy,
        width: check.width,
        height: check.height,
        includePatches: Boolean(includePatches),
        includePca: Boolean(includePca),
      },
      [copy.buffer],
    );
  }
}

// ── BioClinicalBertStageClient (reuses ../bio-clinicalbert/worker.js) ────────

export class BioClinicalBertStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: BIO_CLINICALBERT_WORKER_URL, name: "Bio_ClinicalBERT" });
    this.device = "wasm";
    this.dtype = "q8";
    this.sizeMB = BIO_CLINICALBERT_SIZE_MB;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
  }

  load(onProgress) {
    return super.load(onProgress, { which: "clinical" });
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        if (!msg.which || msg.which === "clinical") {
          this.onProgress?.(msg.p);
        }
        break;
      case "ready":
        if (msg.which && msg.which !== "clinical") break;
        this.device = msg.device || "wasm";
        this._resolveReady(this._info());
        break;
      case "fill":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            text: String(msg.text || ""),
            masks: Array.isArray(msg.masks) ? msg.masks : [],
            maskCount: Number(msg.maskCount) || 0,
            vocab: Number(msg.vocab) || 28996,
            ms: Number(msg.ms) || 0,
            device: msg.device || this.device,
          });
        });
        break;
      case "scores":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          const scores = Array.isArray(msg.scores) ? msg.scores : [];
          const ranked = [...scores].sort((a, b) => (Number(b.prob) || 0) - (Number(a.prob) || 0));
          job.resolve({
            text: String(msg.text || ""),
            scores: ranked,
            ms: Number(msg.ms) || 0,
            device: msg.device || this.device,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  fill(text, topk = 8) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Bio_ClinicalBERT is not initialised yet."));
    }
    const clean = String(text || "").trim();
    if (!clean.includes("[MASK]")) {
      return Promise.reject(
        new Error("Study note must contain a [MASK] token for Bio_ClinicalBERT."),
      );
    }
    const id = ++this._id;
    return this._enqueue({
      type: "fill",
      id,
      text: clean,
      topk: Math.max(1, Math.min(20, Number(topk) || 8)),
      which: "clinical",
    });
  }

  scoreCandidates(text, candidates = []) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Bio_ClinicalBERT is not initialised yet."));
    }
    const clean = String(text || "").trim();
    if (!clean.includes("[MASK]")) {
      return Promise.reject(
        new Error("Study note must contain a [MASK] token for Bio_ClinicalBERT."),
      );
    }
    const list = (Array.isArray(candidates) ? candidates : [])
      .map((c) => String(c ?? "").trim())
      .filter(Boolean);
    if (!list.length) {
      return Promise.reject(new Error("Provide at least one clinical candidate term."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "scoreCandidates",
      id,
      text: clean,
      candidates: list,
    });
  }

  dispose(reason = "Bio_ClinicalBERT disposed") {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: false });
  }
}

// ── Procedural 518x518 Thoracic X-Ray Phantom Renderer (Zero Raster Files) ───

function mulberry32(seed) {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function drawLungContours(ctx, enlargedHeart) {
  // Right lung (viewer's left in standard PA orientation)
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(234, 114);
  ctx.bezierCurveTo(188, 108, 128, 140, 100, 212);
  ctx.bezierCurveTo(78, 272, 74, 344, 86, 392);
  ctx.bezierCurveTo(126, 368, 184, 366, enlargedHeart ? 216 : 230, 384);
  ctx.bezierCurveTo(234, 322, 240, 200, 234, 114);
  ctx.closePath();
  const rGrad = ctx.createRadialGradient(156, 232, 18, 162, 250, 168);
  rGrad.addColorStop(0, "rgb(28, 32, 38)");
  rGrad.addColorStop(0.65, "rgb(42, 48, 56)");
  rGrad.addColorStop(1, "rgb(74, 80, 90)");
  ctx.fillStyle = rGrad;
  ctx.fill();
  ctx.restore();

  // Left lung (viewer's right, carved cardiac notch medially)
  const notchX = enlargedHeart ? 350 : 308;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(284, 114);
  ctx.bezierCurveTo(330, 108, 390, 140, 418, 212);
  ctx.bezierCurveTo(440, 274, 444, 348, 432, 404);
  ctx.bezierCurveTo(392, 382, notchX + 24, 382, notchX, 392);
  ctx.bezierCurveTo(
    enlargedHeart ? 356 : 316,
    330,
    enlargedHeart ? 328 : 296,
    252,
    284,
    206,
  );
  ctx.bezierCurveTo(280, 168, 280, 134, 284, 114);
  ctx.closePath();
  const lGrad = ctx.createRadialGradient(362, 232, 18, 354, 252, 168);
  lGrad.addColorStop(0, "rgb(28, 32, 38)");
  lGrad.addColorStop(0.65, "rgb(42, 48, 56)");
  lGrad.addColorStop(1, "rgb(74, 80, 90)");
  ctx.fillStyle = lGrad;
  ctx.fill();
  ctx.restore();
}

function drawVascularTree(ctx, rng, congested = false) {
  ctx.save();
  const alpha = congested ? 0.25 : 0.14;
  ctx.strokeStyle = `rgba(182, 192, 206, ${alpha})`;
  ctx.lineCap = "round";

  const drawSide = (hx, hy, dir) => {
    for (let i = 0; i < 14; i++) {
      const ang = (-1.15 + (i / 13) * 2.2) + (rng() - 0.5) * 0.14;
      const len = (congested ? 115 : 95) + rng() * 48;
      const ex = hx + dir * Math.cos(ang) * len;
      const ey = hy + Math.sin(ang) * len;
      const cx = (hx + ex) * 0.5 + dir * (10 + rng() * 14);
      const cy = (hy + ey) * 0.5 + (rng() - 0.5) * 20;
      ctx.lineWidth = 2.6 - (i % 3) * 0.55;
      ctx.beginPath();
      ctx.moveTo(hx, hy);
      ctx.quadraticCurveTo(cx, cy, ex, ey);
      ctx.stroke();

      // Secondary fork
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ex + dir * 16, ey + (rng() - 0.5) * 28);
      ctx.stroke();
    }
  };
  drawSide(216, 224, -1);
  drawSide(302, 230, 1);
  ctx.restore();
}

function drawRibsAndClavicles(ctx) {
  ctx.save();
  // Posterior ribs (9 arcs each side)
  for (let i = 0; i < 9; i++) {
    const y0 = 114 + i * 31;
    const width = 128 + Math.sin((i / 8) * Math.PI) * 58;
    const drop = 16 + i * 3.4;

    ctx.strokeStyle = `rgba(206, 214, 224, ${(0.18 - i * 0.007).toFixed(3)})`;
    ctx.lineWidth = 8.5 - i * 0.15;
    ctx.lineCap = "round";

    // Right hemithorax (viewer left)
    ctx.beginPath();
    ctx.moveTo(246, y0);
    ctx.bezierCurveTo(
      246 - width * 0.52,
      y0 - 8,
      246 - width,
      y0 + drop * 0.45,
      246 - width * 0.94,
      y0 + drop,
    );
    ctx.stroke();

    // Left hemithorax (viewer right)
    ctx.beginPath();
    ctx.moveTo(272, y0);
    ctx.bezierCurveTo(
      272 + width * 0.52,
      y0 - 8,
      272 + width,
      y0 + drop * 0.45,
      272 + width * 0.94,
      y0 + drop,
    );
    ctx.stroke();
  }

  // Anterior rib shadows (fainter downward diagonal sweep)
  ctx.strokeStyle = "rgba(190, 198, 210, 0.085)";
  ctx.lineWidth = 6.5;
  for (let i = 0; i < 6; i++) {
    const yLat = 168 + i * 36;
    ctx.beginPath();
    ctx.moveTo(96, yLat);
    ctx.quadraticCurveTo(154, yLat + 30, 214, yLat + 44);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(422, yLat);
    ctx.quadraticCurveTo(364, yLat + 30, 304, yLat + 44);
    ctx.stroke();
  }

  // Bright S-curved clavicles
  ctx.strokeStyle = "rgba(226, 232, 240, 0.55)";
  ctx.lineWidth = 10;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(242, 126);
  ctx.bezierCurveTo(200, 114, 152, 122, 92, 106);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(276, 126);
  ctx.bezierCurveTo(318, 114, 366, 122, 426, 106);
  ctx.stroke();
  ctx.restore();
}

function drawSpineAndMediastinum(ctx, enlargedHeart) {
  ctx.save();
  // Central mediastinal soft tissue column
  const medGrad = ctx.createLinearGradient(212, 90, 308, 430);
  medGrad.addColorStop(0, "rgba(156, 164, 174, 0.72)");
  medGrad.addColorStop(0.5, "rgba(182, 190, 200, 0.86)");
  medGrad.addColorStop(1, "rgba(202, 208, 218, 0.92)");
  ctx.fillStyle = medGrad;
  ctx.beginPath();
  ctx.moveTo(234, 88);
  ctx.lineTo(284, 88);
  ctx.bezierCurveTo(292, 162, 300, 212, 302, 250);
  ctx.lineTo(218, 250);
  ctx.bezierCurveTo(222, 200, 228, 150, 234, 88);
  ctx.closePath();
  ctx.fill();

  // Cardiac silhouette (normal vs cardiomegaly)
  ctx.beginPath();
  if (enlargedHeart) {
    ctx.moveTo(248, 202);
    ctx.bezierCurveTo(298, 206, 364, 266, 372, 344);
    ctx.bezierCurveTo(374, 386, 338, 412, 272, 414);
    ctx.bezierCurveTo(212, 414, 188, 376, 198, 314);
    ctx.bezierCurveTo(206, 260, 224, 212, 248, 202);
  } else {
    ctx.moveTo(252, 212);
    ctx.bezierCurveTo(286, 216, 326, 272, 328, 342);
    ctx.bezierCurveTo(330, 382, 302, 404, 262, 404);
    ctx.bezierCurveTo(222, 404, 208, 368, 214, 316);
    ctx.bezierCurveTo(220, 266, 234, 220, 252, 212);
  }
  ctx.closePath();
  const hGrad = ctx.createRadialGradient(274, 326, 16, 270, 320, enlargedHeart ? 118 : 88);
  hGrad.addColorStop(0, "rgb(218, 224, 232)");
  hGrad.addColorStop(0.75, "rgb(192, 198, 208)");
  hGrad.addColorStop(1, "rgba(164, 172, 184, 0.85)");
  ctx.fillStyle = hGrad;
  ctx.fill();

  // Vertebral bodies along midline
  for (let v = 0; v < 11; v++) {
    const vy = 96 + v * 31;
    ctx.fillStyle = "rgba(222, 228, 236, 0.34)";
    ctx.fillRect(243, vy, 32, 22);
    ctx.fillStyle = "rgba(242, 246, 250, 0.36)";
    ctx.beginPath();
    ctx.ellipse(259, vy + 11, 4, 7, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  // Radiolucent tracheal air column descending to carina
  ctx.fillStyle = "rgba(38, 44, 52, 0.65)";
  ctx.fillRect(252, 68, 14, 108);

  // Hemidiaphragm domes + subdiaphragmatic density
  ctx.beginPath();
  ctx.moveTo(64, 412);
  ctx.bezierCurveTo(116, 362, 196, 364, 259, 396);
  ctx.bezierCurveTo(322, 376, 394, 382, 454, 422);
  ctx.lineTo(454, 518);
  ctx.lineTo(64, 518);
  ctx.closePath();
  const dGrad = ctx.createLinearGradient(0, 368, 0, 518);
  dGrad.addColorStop(0, "rgb(186, 192, 202)");
  dGrad.addColorStop(0.35, "rgb(208, 214, 222)");
  dGrad.addColorStop(1, "rgb(172, 178, 188)");
  ctx.fillStyle = dGrad;
  ctx.fill();
  ctx.restore();
}

export function drawPacingWireArtifact(ctx, opacity = 0.96) {
  const a = Math.max(0.2, Math.min(1, Number(opacity) || 0.96));
  ctx.save();
  ctx.globalAlpha = a;

  // Radiopaque pulse-generator casing in left infraclavicular chest wall
  ctx.fillStyle = "rgb(246, 248, 252)";
  ctx.strokeStyle = "rgb(214, 220, 228)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(344, 108, 48, 44, 12);
  ctx.fill();
  ctx.stroke();

  // Translucent header block + lead pins
  ctx.fillStyle = "rgba(196, 204, 216, 0.92)";
  ctx.beginPath();
  ctx.roundRect(334, 114, 14, 24, 4);
  ctx.fill();

  // Internal battery density circle
  ctx.fillStyle = "rgb(232, 236, 244)";
  ctx.beginPath();
  ctx.arc(369, 130, 14, 0, Math.PI * 2);
  ctx.fill();

  // Dual curving metallic transvenous pacing leads (RA + RV apex)
  ctx.strokeStyle = "rgb(248, 250, 255)";
  ctx.lineCap = "round";
  ctx.lineWidth = 3.2;
  ctx.beginPath();
  ctx.moveTo(336, 122);
  ctx.bezierCurveTo(304, 118, 272, 132, 244, 176);
  ctx.bezierCurveTo(226, 212, 226, 266, 244, 294);
  ctx.bezierCurveTo(254, 308, 270, 306, 274, 292);
  ctx.stroke();

  ctx.lineWidth = 2.8;
  ctx.beginPath();
  ctx.moveTo(336, 132);
  ctx.bezierCurveTo(308, 132, 274, 148, 248, 190);
  ctx.bezierCurveTo(232, 232, 240, 296, 266, 338);
  ctx.bezierCurveTo(286, 366, 314, 376, 332, 372);
  ctx.stroke();

  // Radiopaque lead tips
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.beginPath();
  ctx.arc(274, 292, 3.6, 0, Math.PI * 2);
  ctx.arc(332, 372, 3.8, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();
}

function drawSpecificPhantomPattern(ctx, phantomId, rng) {
  if (phantomId === "unilateral-opacity") {
    ctx.save();
    // Dense hazy right lower-to-mid lung alveolar opacity (viewer's left)
    const blobs = [
      [152, 320, 68, 0.72],
      [130, 356, 56, 0.68],
      [176, 344, 54, 0.62],
      [114, 378, 42, 0.75],
      [158, 278, 48, 0.44],
    ];
    for (const [cx, cy, r, alpha] of blobs) {
      const g = ctx.createRadialGradient(cx, cy, 4, cx, cy, r);
      g.addColorStop(0, `rgba(218, 224, 232, ${alpha})`);
      g.addColorStop(0.55, `rgba(184, 192, 204, ${(alpha * 0.65).toFixed(2)})`);
      g.addColorStop(1, "rgba(150, 158, 170, 0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fill();
    }
    // Subtle dark air-bronchogram streaks inside opacity
    ctx.strokeStyle = "rgba(42, 48, 56, 0.42)";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(192, 286);
    ctx.lineTo(148, 326);
    ctx.lineTo(126, 352);
    ctx.moveTo(156, 318);
    ctx.lineTo(166, 354);
    ctx.stroke();
    ctx.restore();
  } else if (phantomId === "device-artifact") {
    drawPacingWireArtifact(ctx, 0.96);
  } else if (phantomId === "bilateral-interstitial") {
    ctx.save();
    ctx.strokeStyle = "rgba(202, 210, 220, 0.24)";
    ctx.lineWidth = 1.6;
    for (let i = 0; i < 95; i++) {
      const isRight = i % 2 === 0;
      const x = isRight ? 96 + rng() * 124 : 300 + rng() * 122;
      const y = 210 + rng() * 165;
      const dx = (rng() - 0.5) * 34;
      const dy = (rng() - 0.5) * 28;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + dx, y + dy);
      ctx.stroke();
      ctx.fillStyle = "rgba(212, 220, 230, 0.22)";
      ctx.beginPath();
      ctx.arc(x, y, 1.5 + rng() * 1.8, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  } else if (phantomId === "apical-nodule") {
    ctx.save();
    const g = ctx.createRadialGradient(356, 158, 3, 356, 158, 28);
    g.addColorStop(0, "rgba(232, 238, 246, 0.94)");
    g.addColorStop(0.55, "rgba(198, 206, 216, 0.72)");
    g.addColorStop(1, "rgba(160, 168, 178, 0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(356, 158, 28, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

function drawQuantumMottleOverlay(ctx, size, seed) {
  const tile = 64;
  const nCanvas = document.createElement("canvas");
  nCanvas.width = tile;
  nCanvas.height = tile;
  const nctx = nCanvas.getContext("2d");
  if (!nctx) return;
  const imgData = nctx.createImageData(tile, tile);
  const rng = mulberry32(seed + 7919);
  for (let i = 0; i < imgData.data.length; i += 4) {
    const v = Math.round(112 + (rng() - 0.5) * 44);
    imgData.data[i] = v;
    imgData.data[i + 1] = v;
    imgData.data[i + 2] = v;
    imgData.data[i + 3] = 20;
  }
  nctx.putImageData(imgData, 0, 0);
  const pat = ctx.createPattern(nCanvas, "repeat");
  if (pat) {
    ctx.save();
    ctx.fillStyle = pat;
    ctx.fillRect(0, 0, size, size);
    ctx.restore();
  }
}

/**
 * Render one of the 6 procedural 518x518 thoracic X-ray phantom plates onto a fresh Canvas 2D.
 * Zero raster binaries committed; deterministic seeded geometry + radiograph shading.
 */
export function renderPhantomCanvas(phantomId = "symmetric-baseline", size = IMAGE_SIZE) {
  const spec = PHANTOM_PLATES.find((p) => p.id === phantomId) || PHANTOM_PLATES[0];
  const dim = Math.max(64, Math.round(Number(size) || IMAGE_SIZE));
  const canvas = document.createElement("canvas");
  canvas.width = dim;
  canvas.height = dim;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");

  const rng = mulberry32(spec.seed);
  const enlargedHeart = spec.id === "cardiomegaly-phantom";

  ctx.save();
  ctx.scale(dim / IMAGE_SIZE, dim / IMAGE_SIZE);

  // Collimated dark X-ray backdrop
  ctx.fillStyle = "rgb(14, 16, 20)";
  ctx.fillRect(0, 0, IMAGE_SIZE, IMAGE_SIZE);

  // Outer thoracic soft-tissue envelope (shoulders + lateral chest wall)
  const torsoGrad = ctx.createRadialGradient(259, 270, 50, 259, 280, 265);
  torsoGrad.addColorStop(0, "rgb(138, 146, 156)");
  torsoGrad.addColorStop(0.7, "rgb(106, 114, 124)");
  torsoGrad.addColorStop(1, "rgb(52, 58, 66)");
  ctx.fillStyle = torsoGrad;
  ctx.beginPath();
  ctx.moveTo(208, 22);
  ctx.lineTo(310, 22);
  ctx.bezierCurveTo(324, 62, 396, 78, 456, 120);
  ctx.bezierCurveTo(486, 148, 492, 340, 476, 518);
  ctx.lineTo(42, 518);
  ctx.bezierCurveTo(26, 340, 32, 148, 62, 120);
  ctx.bezierCurveTo(122, 78, 194, 62, 208, 22);
  ctx.closePath();
  ctx.fill();

  drawLungContours(ctx, enlargedHeart);
  drawVascularTree(ctx, rng, enlargedHeart);
  drawRibsAndClavicles(ctx);
  drawSpineAndMediastinum(ctx, enlargedHeart);
  drawSpecificPhantomPattern(ctx, spec.id, rng);

  // Subtle PA side lead marker ("R" on viewer upper-left)
  ctx.fillStyle = "rgba(232, 238, 246, 0.72)";
  ctx.font = "700 18px ui-monospace, monospace";
  ctx.textBaseline = "top";
  ctx.fillText("R", 26, 24);
  if (spec.id === "device-artifact") {
    ctx.fillText("PA", 464, 24);
  }

  ctx.restore();
  drawQuantumMottleOverlay(ctx, dim, spec.seed);
  return canvas;
}

/**
 * Create a perturbed 518x518 canvas for the Wild Robustness Audit:
 *   "rotation" | "invert" | "pacing-wire" | "intensity-shift"
 */
export function createPerturbedPhantomCanvas(
  source,
  kind,
  { angleDeg = 12, shiftPct = 28, wireOpacity = 0.96 } = {},
) {
  const natW = source.naturalWidth || source.width || IMAGE_SIZE;
  const natH = source.naturalHeight || source.height || IMAGE_SIZE;
  const { width, height } = computeBoundedDimensions(natW, natH, IMAGE_SIZE);

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");

  ctx.fillStyle = "rgb(14, 16, 20)";
  ctx.fillRect(0, 0, width, height);

  if (kind === "rotation") {
    const rad = (Number(angleDeg) * Math.PI) / 180;
    ctx.save();
    ctx.translate(width / 2, height / 2);
    ctx.rotate(rad);
    ctx.drawImage(source, -width / 2, -height / 2, width, height);
    ctx.restore();
  } else if (kind === "invert") {
    ctx.drawImage(source, 0, 0, width, height);
    const id = ctx.getImageData(0, 0, width, height);
    const d = id.data;
    for (let i = 0; i < d.length; i += 4) {
      d[i] = 255 - d[i];
      d[i + 1] = 255 - d[i + 1];
      d[i + 2] = 255 - d[i + 2];
    }
    ctx.putImageData(id, 0, 0);
  } else if (kind === "pacing-wire") {
    ctx.drawImage(source, 0, 0, width, height);
    ctx.save();
    ctx.scale(width / IMAGE_SIZE, height / IMAGE_SIZE);
    drawPacingWireArtifact(ctx, wireOpacity);
    ctx.restore();
  } else if (kind === "intensity-shift") {
    ctx.drawImage(source, 0, 0, width, height);
    const id = ctx.getImageData(0, 0, width, height);
    const d = id.data;
    const pct = Number(shiftPct) || 0;
    const gain = Math.max(0.45, Math.min(1.65, 1 + pct / 100));
    const bias = Math.round((pct / 100) * 42);
    for (let i = 0; i < d.length; i += 4) {
      d[i] = Math.max(0, Math.min(255, Math.round(d[i] * gain + bias)));
      d[i + 1] = Math.max(0, Math.min(255, Math.round(d[i + 1] * gain + bias)));
      d[i + 2] = Math.max(0, Math.min(255, Math.round(d[i + 2] * gain + bias)));
    }
    ctx.putImageData(id, 0, 0);
  } else {
    ctx.drawImage(source, 0, 0, width, height);
  }
  return canvas;
}

// ── Drag-and-Drop, File Input, and Window Paste Wiring ───────────────────────

export function wireDropZone({
  dropZone,
  fileInput,
  onFiles,
  onReject = null,
  isLocked = () => false,
  multiple = false,
  win = typeof window !== "undefined" ? window : null,
} = {}) {
  const clearHover = () => {
    dropZone?.classList?.remove("is-dragover");
  };

  const handleFiles = (fileList) => {
    const arr = Array.from(fileList || []).filter(Boolean);
    if (!arr.length) return;
    if (isLocked()) {
      onReject?.("Wait for the active RAD-DINO step to finish before switching plates.", {
        locked: true,
      });
      return;
    }
    const imgs = arr.filter((f) => !f.type || f.type.startsWith("image/"));
    if (!imgs.length) {
      onReject?.(
        `Unsupported file type "${
          arr[0].type || "unknown"
        }". Please choose a PNG, JPEG, or WebP radiograph.`,
        { locked: false },
      );
      return;
    }
    onFiles?.(multiple ? imgs : [imgs[0]], "drop");
  };

  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const picked = Array.from(fileInput.files || []);
      fileInput.value = "";
      if (!picked.length) return;
      if (isLocked()) {
        onReject?.("Wait for the active RAD-DINO step to finish before switching plates.", {
          locked: true,
        });
        return;
      }
      onFiles?.(multiple ? picked : [picked[0]], "file");
    });
  }

  if (dropZone) {
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      if (!isLocked()) dropZone.classList.add("is-dragover");
    });
    dropZone.addEventListener("dragleave", (e) => {
      if (!e.relatedTarget || !dropZone.contains(e.relatedTarget)) {
        clearHover();
      }
    });
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      clearHover();
      handleFiles(e.dataTransfer?.files);
    });
  }

  if (win && typeof win.addEventListener === "function") {
    win.addEventListener("dragend", clearHover, true);
    win.addEventListener("drop", clearHover, true);
    win.addEventListener("blur", clearHover);
  }

  return () => {
    clearHover();
    if (win && typeof win.removeEventListener === "function") {
      win.removeEventListener("dragend", clearHover, true);
      win.removeEventListener("drop", clearHover, true);
      win.removeEventListener("blur", clearHover);
    }
  };
}

function isEditableTarget(el) {
  if (!el || typeof el !== "object") return false;
  const tag = String(el.tagName || "").toUpperCase();
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
    return el.type !== "file" && el.type !== "button" && el.type !== "checkbox" &&
      el.type !== "radio";
  }
  if (el.isContentEditable) return true;
  if (typeof el.getAttribute === "function" && el.getAttribute("role") === "textbox") return true;
  return false;
}

export function wirePasteImage({
  onFiles,
  onReject = null,
  isLocked = () => false,
  multiple = false,
  win = typeof window !== "undefined" ? window : null,
} = {}) {
  if (!win || typeof win.addEventListener !== "function") return () => {};
  const handler = (e) => {
    if (e.defaultPrevented) return;
    const activeEl = win.document?.activeElement;
    if (isEditableTarget(e.target) || isEditableTarget(activeEl)) return;

    const files = [];
    const rejected = [];
    for (const item of Array.from(e.clipboardData?.items || [])) {
      if (item.kind === "file") {
        const f = item.getAsFile?.();
        if (f) {
          if (!f.type || f.type.startsWith("image/")) files.push(f);
          else rejected.push(f);
        }
      }
    }
    if (!files.length && !rejected.length && e.clipboardData?.files?.length) {
      for (const f of Array.from(e.clipboardData.files)) {
        if (!f.type || f.type.startsWith("image/")) files.push(f);
        else rejected.push(f);
      }
    }
    if (!files.length) {
      if (rejected.length) {
        e.preventDefault();
        onReject?.(
          `Unsupported pasted file type "${
            rejected[0].type || "unknown"
          }". Paste a PNG, JPEG, or WebP radiograph.`,
          { locked: false },
        );
      }
      return;
    }
    e.preventDefault();
    if (isLocked()) {
      onReject?.("Wait for the active RAD-DINO step to finish before pasting a new plate.", {
        locked: true,
      });
      return;
    }
    onFiles?.(multiple ? files : [files[0]], "paste");
  };
  win.addEventListener("paste", handler);
  return () => win.removeEventListener("paste", handler);
}

// ── Image Loading & RGB Buffer Preparation ───────────────────────────────────

export function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      const check = validateImageDimensions(img.naturalWidth, img.naturalHeight);
      if (!check.ok) {
        reject(new Error(check.error));
        return;
      }
      resolve(img);
    };
    img.onerror = () => {
      reject(new Error("Could not decode image file. Upload a valid PNG, JPEG, or WebP image."));
    };
    img.src = url;
  });
}

export async function loadUploadedImageFile(file) {
  if (!file) throw new Error("No file selected.");
  if (file.type && !file.type.startsWith("image/")) {
    throw new Error(`Unsupported file type "${file.type}". Please choose a PNG or JPEG image.`);
  }
  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(objectUrl);
    return { img, objectUrl, name: file.name || "Uploaded radiograph" };
  } catch (err) {
    try {
      URL.revokeObjectURL(objectUrl);
    } catch { /* ignore */ }
    throw err;
  }
}

export function prepareRgbBufferFromSource(source, { maxEdge = IMAGE_SIZE } = {}) {
  const natW = source?.videoWidth ?? source?.naturalWidth ?? source?.width ?? 0;
  const natH = source?.videoHeight ?? source?.naturalHeight ?? source?.height ?? 0;
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) throw new Error(check.error);

  const { width, height } = computeBoundedDimensions(check.width, check.height, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");

  ctx.fillStyle = "rgb(14, 16, 20)";
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(source, 0, 0, width, height);

  const imgData = ctx.getImageData(0, 0, width, height);
  const rgb = flattenRgbaToBlackRgb(imgData.data, width, height);
  return {
    rgb,
    width,
    height,
    sourceWidth: check.width,
    sourceHeight: check.height,
  };
}

// ── Color Ramp & 37x37 Spatial Visualization Helpers (Zero Raw Hex) ──────────

export function plasmaColor(t) {
  const x = Math.max(0, Math.min(1, Number(t) || 0));
  const stops = [
    [13, 8, 135],
    [126, 3, 168],
    [204, 71, 120],
    [248, 149, 64],
    [240, 249, 33],
  ];
  const scaled = x * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

export function drawGridOverlayCanvas(
  canvas,
  source,
  {
    gridSize = GRID_SIZE,
    mode = "patch-norm",
    simGrid = null,
    patchCosToCls = null,
    patchNorms = null,
    driftGrid = null,
    pcaRgb = null,
    fgMask = null,
    selectedRow = -1,
    selectedCol = -1,
    opacity = 0.62,
    smooth = true,
    gridLines = false,
    showQuadrants = false,
    outlierIndices = null,
    maxWidth = IMAGE_SIZE,
    maxHeight = IMAGE_SIZE,
  } = {},
) {
  if (!canvas || !source) return null;
  const natW = source.videoWidth ?? source.naturalWidth ?? source.width ?? 0;
  const natH = source.videoHeight ?? source.naturalHeight ?? source.height ?? 0;
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) return null;

  const { width: w, height: h } = computeBoundedDimensions(
    check.width,
    check.height,
    Math.min(maxWidth, maxHeight),
  );
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  ctx.fillStyle = "rgb(14, 16, 20)";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(source, 0, 0, w, h);

  const g = Math.max(1, Number(gridSize) || GRID_SIZE);
  const n = g * g;
  const alpha = Math.max(0, Math.min(1, Number(opacity) || 0));

  let hasOverlay = false;
  const gridCanvas = document.createElement("canvas");
  gridCanvas.width = g;
  gridCanvas.height = g;
  const gctx = gridCanvas.getContext("2d");
  const imgData = gctx.createImageData(g, g);

  if (mode === "pca" && pcaRgb && pcaRgb.length >= n * 3) {
    hasOverlay = true;
    for (let i = 0; i < n; i++) {
      imgData.data[i * 4] = pcaRgb[i * 3];
      imgData.data[i * 4 + 1] = pcaRgb[i * 3 + 1];
      imgData.data[i * 4 + 2] = pcaRgb[i * 3 + 2];
      imgData.data[i * 4 + 3] = fgMask && !fgMask[i] ? 32 : 255;
    }
  } else {
    let vals = null;
    if (mode === "patch-sim" && simGrid) vals = simGrid;
    else if (mode === "cls-sim" && patchCosToCls) vals = patchCosToCls;
    else if (mode === "patch-norm" && patchNorms) vals = patchNorms;
    else if (mode === "drift" && driftGrid) vals = driftGrid;

    if (vals && vals.length >= n) {
      hasOverlay = true;
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = 0; i < n; i++) {
        if (vals[i] < lo) lo = vals[i];
        if (vals[i] > hi) hi = vals[i];
      }
      const span = hi - lo || 1;
      for (let i = 0; i < n; i++) {
        const t = Math.max(0, Math.min(1, (vals[i] - lo) / span));
        const [r, gc, b] = plasmaColor(t);
        imgData.data[i * 4] = r;
        imgData.data[i * 4 + 1] = gc;
        imgData.data[i * 4 + 2] = b;
        imgData.data[i * 4 + 3] = 255;
      }
    }
  }

  if (hasOverlay && alpha > 0) {
    gctx.putImageData(imgData, 0, 0);
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.imageSmoothingEnabled = Boolean(smooth);
    ctx.drawImage(gridCanvas, 0, 0, w, h);
    ctx.restore();
  }

  const cellW = w / g;
  const cellH = h / g;

  if (gridLines) {
    ctx.save();
    ctx.strokeStyle = "rgb(255 255 255 / 0.28)";
    ctx.lineWidth = 1;
    for (let i = 1; i < g; i++) {
      const x = Math.round(i * cellW) + 0.5;
      const y = Math.round(i * cellH) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    ctx.restore();
  }

  if (showQuadrants) {
    ctx.save();
    const scale = g / GRID_SIZE;
    ctx.strokeStyle = "rgb(240 249 33 / 0.72)";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.font = "700 11px ui-monospace, monospace";
    ctx.textBaseline = "top";
    for (const q of LUNG_QUADRANTS) {
      const x = q.colMin * scale * cellW;
      const y = q.rowMin * scale * cellH;
      const rw = (q.colMax - q.colMin + 1) * scale * cellW;
      const rh = (q.rowMax - q.rowMin + 1) * scale * cellH;
      ctx.strokeRect(x, y, rw, rh);
      ctx.fillStyle = "rgb(25 24 22 / 0.82)";
      const tw = ctx.measureText(q.shortLabel).width + 8;
      ctx.fillRect(x + 2, y + 2, tw, 16);
      ctx.fillStyle = "rgb(240 249 33)";
      ctx.fillText(q.shortLabel, x + 6, y + 4);
    }
    ctx.restore();
  }

  if (outlierIndices && outlierIndices.size > 0) {
    ctx.save();
    ctx.strokeStyle = "rgb(255 215 0)";
    ctx.lineWidth = 2;
    for (const idx of outlierIndices) {
      const r = Math.floor(idx / g);
      const c = idx % g;
      ctx.strokeRect(
        c * cellW + 1,
        r * cellH + 1,
        Math.max(2, cellW - 2),
        Math.max(2, cellH - 2),
      );
    }
    ctx.restore();
  }

  if (selectedRow >= 0 && selectedRow < g && selectedCol >= 0 && selectedCol < g) {
    const x = selectedCol * cellW;
    const y = selectedRow * cellH;
    ctx.save();
    ctx.strokeStyle = "rgb(255 255 255)";
    ctx.lineWidth = 3.5;
    ctx.strokeRect(x - 1, y - 1, Math.max(4, cellW + 2), Math.max(4, cellH + 2));
    ctx.strokeStyle = "rgb(63 53 232)";
    ctx.lineWidth = 2;
    ctx.strokeRect(x - 1, y - 1, Math.max(4, cellW + 2), Math.max(4, cellH + 2));
    ctx.restore();
  }

  return { width: w, height: h };
}

export function eventToPatchCell(canvas, evt, gridSize = GRID_SIZE) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return { row: 0, col: 0 };
  const x = Math.max(0, Math.min(0.9999, (evt.clientX - rect.left) / rect.width));
  const y = Math.max(0, Math.min(0.9999, (evt.clientY - rect.top) / rect.height));
  const g = Math.max(1, Number(gridSize) || GRID_SIZE);
  return {
    row: Math.min(g - 1, Math.max(0, Math.floor(y * g))),
    col: Math.min(g - 1, Math.max(0, Math.floor(x * g))),
  };
}

/** DOM-only norm comparison bar renderer (no HTML string sinks). */
export function renderNormBars(container, { clsNorm = 0, diag = null } = {}) {
  if (!container) return;
  if (!diag || !Number.isFinite(diag.patchMedian)) {
    container.replaceChildren();
    return;
  }
  const rows = [
    { label: "[CLS] (tok 0)", value: clsNorm, tone: "cls" },
    { label: "Patch median", value: diag.patchMedian, tone: "patch" },
    { label: "Patch P95", value: diag.patchP95, tone: "patch" },
    {
      label: "Patch max",
      value: diag.patchMax,
      tone: diag.maxToMedianRatio >= 1.5 ? "outlier" : "patch",
    },
  ];
  const maxVal = Math.max(1e-6, ...rows.map((r) => r.value));
  renderMetricBars(
    container,
    rows.map((r) => ({
      label: r.label,
      ratio: r.value / maxVal,
      displayValue: r.value.toFixed(1),
      tone: r.tone,
    })),
  );
}

/** Generic DOM-only horizontal meter list renderer (no HTML string sinks). */
export function renderMetricBars(container, rows) {
  if (!container) return;
  const frag = document.createDocumentFragment();
  for (const r of rows || []) {
    const row = document.createElement("div");
    row.className = "rad-bar-row";

    const lbl = document.createElement("span");
    lbl.className = "rad-bar-label";
    lbl.textContent = String(r.label ?? "");

    const track = document.createElement("span");
    track.className = "rad-bar-track";

    const fill = document.createElement("span");
    fill.className = r.tone === "outlier"
      ? "rad-bar-fill tone-outlier"
      : r.tone === "patch"
      ? "rad-bar-fill tone-patch"
      : "rad-bar-fill";
    const pct = Math.max(3, Math.min(100, (Number(r.ratio) || 0) * 100));
    fill.style.inlineSize = `${pct.toFixed(1)}%`;
    track.append(fill);

    const val = document.createElement("span");
    val.className = "rad-bar-val";
    val.textContent = String(r.displayValue ?? "");

    row.append(lbl, track, val);
    frag.append(row);
  }
  container.replaceChildren(frag);
}

/** Create a small crisp procedural preview canvas for a phantom or uploaded image. */
export function createThumbCanvas(source, size = 96) {
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  c.className = "rad-thumb-canvas";
  c.setAttribute("aria-hidden", "true");
  const ctx = c.getContext("2d");
  if (ctx && source) {
    ctx.fillStyle = "rgb(14, 16, 20)";
    ctx.fillRect(0, 0, size, size);
    ctx.drawImage(source, 0, 0, size, size);
  }
  return c;
}

// ── Tracked Downloads & Cooperative Main-Thread Yield ────────────────────────

const pendingDownloadUrls = new Set();

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  pendingDownloadUrls.clear();
}

export function triggerBlobDownload(blob, filename) {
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
    if (pendingDownloadUrls.has(url)) {
      pendingDownloadUrls.delete(url);
      try {
        URL.revokeObjectURL(url);
      } catch { /* ignore */ }
    }
  }, 60000);
}

export async function yieldToMain() {
  if (typeof globalThis !== "undefined" && typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}
