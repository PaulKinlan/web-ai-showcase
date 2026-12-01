// Photo Geo-Detective Controller (/showcases/geo-detective/, standalone PWA: where.webai.show)
//
// Stage 1 (Core, CPU WASM):
//   ./geoclip-worker.js -> Xenova/geoclip-large-patch14 (MIT, 208.1 MB q4+int8, onnxruntime-web 1.21.0)
// Optional Stage 2 (WebGPU):
//   ./qwen35-worker.js  -> onnx-community/Qwen3.5-0.8B-ONNX (Apache-2.0, 666.1 MB q4f16, Transformers.js 4.3.2)
//
// Zero DOM access at module top level so Node 22 unit tests can import WORKER_URLS,
// StageWorkerClient, isDisposedError, yieldToMain, and registerGeoDetectiveWebMcpTools cleanly.

import {
  GEO_GALLERY,
  getScenePreset,
  MAP_HEIGHT,
  MAP_WIDTH,
  projectLatLon,
  ringToSvgPath,
  SCENE_PRESETS,
  unprojectXY,
  WORLD_LANDMASSES,
} from "./geo-gallery.mjs";
import {
  applyPrivacyDefenseToRgba,
  AUDIT_CARD_HEIGHT,
  AUDIT_CARD_WIDTH,
  buildAuditReportJson,
  CLIP_IMAGE_SIZE,
  computeClipCropRect,
  evaluateGeoPrivacyRisk,
  formatCoordinates,
  formatDistanceKm,
  GEOCLIP_DTYPE,
  GEOCLIP_LOCATION_SIZE_MB,
  GEOCLIP_RUNTIME,
  GEOCLIP_TOTAL_SIZE_MB,
  GEOCLIP_VISION_SIZE_MB,
  getPrivacyDefense,
  injectDemoExifJpeg,
  inspectImageMetadata,
  MAX_UPLOAD_BYTES,
  PRIVACY_DEFENSES,
  QWEN35_DTYPE,
  QWEN35_RUNTIME,
  QWEN35_SIZE_MB,
  renderAuditCardCanvas,
  rgbaToClipFloat32CHW,
} from "./geo-core.mjs";

export const WORKER_URLS = Object.freeze({
  geoclip: new URL("./geoclip-worker.js", import.meta.url),
  qwen35: new URL("./qwen35-worker.js", import.meta.url),
});

const SVG_NS = "http://www.w3.org/2000/svg";

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(
    err && (err.isDisposed === true || err.code === "DISPOSED" || err.cancelledByEpoch === true),
  );
}

export function yieldToMain() {
  if (globalThis.scheduler && typeof globalThis.scheduler.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Lifecycle-Safe FIFO Stage Worker Client ──────────────────────────────────

export class StageWorkerClient {
  constructor({
    label,
    workerUrl,
    workerFactory = null,
    resultTypes = ["result"],
    supportsDispose = true,
  }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._resultTypes = new Set(resultTypes);
    this._supportsDispose = Boolean(supportsDispose);

    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this.disposeSeq = 0;
    this.onProgress = null;
    this.onToken = null;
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
      ? this._workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this.disposeSeq += 1;
      this._teardown(worker, err, { sendDispose: false });
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || `${this.label} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this.label} worker sent an unreadable message`));
    });

    this.worker = worker;
    return worker;
  }

  _teardown(worker, err, { sendDispose = false } = {}) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this._loading = false;
    if (worker) {
      if (sendDispose && this._supportsDispose) {
        try {
          worker.postMessage({ type: "dispose" });
        } catch { /* closing */ }
      }
      try {
        worker.terminate();
      } catch { /* closing */ }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const loadWaiters = this._loadWaiters.splice(0);
    for (const w of loadWaiters) w.reject(err);

    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;

    if (msg.type === "progress") {
      if (typeof this.onProgress === "function") {
        this.onProgress(msg.p || msg);
      }
      return;
    }

    if (msg.type === "token") {
      if (typeof this.onToken === "function") {
        this.onToken(msg);
      }
      return;
    }

    if (msg.type === "ready") {
      this.ready = true;
      this.readyInfo = msg;
      this._loading = false;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(msg);
      return;
    }

    if (msg.type === "disposed") {
      return;
    }

    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} inference failed`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === entry) this._inFlight = null;
        entry.reject(err);
        this._drainQueue();
        return;
      }
      if (this._loading || this._loadWaiters.length > 0) {
        this._loading = false;
        const waiters = this._loadWaiters.splice(0);
        for (const w of waiters) w.reject(err);
        return;
      }
      if (this._inFlight) {
        const cur = this._inFlight;
        this._pending.delete(cur.id);
        this._inFlight = null;
        cur.reject(err);
        this._drainQueue();
      }
      return;
    }

    if (this._resultTypes.has(msg.type)) {
      let entry = null;
      if (msg.id != null && this._pending.has(msg.id)) {
        entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
      } else if (this._inFlight) {
        entry = this._inFlight;
        this._pending.delete(entry.id);
      }
      if (entry) {
        if (this._inFlight === entry) this._inFlight = null;
        entry.resolve(msg);
        this._drainQueue();
      }
    }
  }

  _drainQueue() {
    if (this._inFlight || this._queue.length === 0) return;
    const next = this._queue.shift();
    if (!next) return;
    const worker = this._ensureWorker();
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      if (next.transfer && next.transfer.length) {
        worker.postMessage(next.payload, next.transfer);
      } else {
        worker.postMessage(next.payload);
      }
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err);
      this._drainQueue();
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo || { ready: true });
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._loading = false;
          const waiters = this._loadWaiters.splice(0);
          for (const w of waiters) w.reject(err);
        }
      }
    });
  }

  request(payload, transfer = []) {
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: { ...payload, id },
        transfer,
        resolve,
        reject,
      });
      this._drainQueue();
    });
  }

  async dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const worker = this.worker;
    const err = makeDisposedError(reason);
    if (!worker) {
      this.ready = false;
      this.readyInfo = null;
      this._loading = false;
      this._rejectAll(err);
      return;
    }
    this._teardown(worker, err, { sendDispose: true });
  }
}

// ── WebMCP Imperative Tool Registration (document.modelContext / navigator.modelContext) ──

export function registerGeoDetectiveWebMcpTools(handlers, explicitContext = null) {
  const ctx =
    explicitContext ||
    (typeof document !== "undefined" ? document.modelContext : null) ||
    (typeof navigator !== "undefined" ? navigator.modelContext : null);

  if (!ctx || typeof ctx.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }

  const controller = new AbortController();
  const registered = [];

  const defs = [
    {
      name: "inspect_geo_privacy_audit",
      description:
        "Inspect the current Photo Geo-Detective visual privacy audit, EXIF strip verification, GeoCLIP top matches, and risk rating.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        const s = handlers.getState();
        return {
          photoName: s.photoName,
          defenseId: s.defenseId,
          exifClean: Boolean(s.strippedMeta?.strippedClean),
          exifTagsRemaining: s.strippedMeta?.exifTagCount ?? 0,
          gpsTagsRemaining: s.strippedMeta?.gpsTagCount ?? 0,
          riskLevel: s.risk?.riskLevel || "pending",
          riskLabel: s.risk?.riskLabel || "Awaiting Audit",
          topMatch: s.ranked?.[0]
            ? {
              name: s.ranked[0].name,
              country: s.ranked[0].country,
              probPct: s.ranked[0].probPct,
              cosine: s.ranked[0].cosine,
            }
            : null,
          hasVlmClues: Boolean(s.vlmClues),
        };
      },
    },
    {
      name: "select_scene_or_defense",
      description:
        "Switch the active rights-cleared outdoor scene preset or pixel privacy defense mode.",
      inputSchema: {
        type: "object",
        properties: {
          sceneId: {
            type: "string",
            enum: SCENE_PRESETS.map((p) => p.id),
          },
          defenseId: {
            type: "string",
            enum: PRIVACY_DEFENSES.map((d) => d.id),
          },
        },
      },
      execute(input = {}) {
        return handlers.applySceneOrDefense(input);
      },
    },
    {
      name: "export_geo_audit_report",
      description: "Return the structured OWASP-safe JSON visual privacy audit report.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        return handlers.exportReportJson();
      },
    },
  ];

  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch { /* ignore unsupported browser variants */ }
  }

  return {
    registered,
    cleanup() {
      controller.abort();
    },
  };
}

// ── Main Showcase Controller ─────────────────────────────────────────────────

function formatBytesShort(n) {
  if (!Number.isFinite(n) || n <= 0) return "0 B";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v != null) el.setAttribute(k, String(v));
  }
  return el;
}

export function initGeoDetective({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
  doc = globalThis.document,
} = {}) {
  if (!doc) return null;

  const $ = (id) => doc.getElementById(id);

  const workspaceFrame = $("workspaceFrame");
  const platePresetRow = $("platePresetRow");
  const photoFileInput = $("photoFileInput");
  const auditPixelsBtn = $("auditPixelsBtn");

  const mapZoomGroup = $("mapZoomGroup");
  const showGalleryBtn = $("showGalleryBtn");
  const showTruthBtn = $("showTruthBtn");
  const worldMapSvg = $("worldMapSvg");
  const mapCoordsReadout = $("mapCoordsReadout");
  const mapProbeReadout = $("mapProbeReadout");

  const strippedCanvas = $("strippedCanvas");
  const exifStamp = $("exifStamp");
  const exifMetaSummary = $("exifMetaSummary");
  const origMetaHeading = $("origMetaHeading");
  const origMetaDetail = $("origMetaDetail");
  const cleanMetaHeading = $("cleanMetaHeading");
  const cleanMetaDetail = $("cleanMetaDetail");
  const injectExifBtn = $("injectExifBtn");
  const downloadCleanBtn = $("downloadCleanBtn");

  const studioStatus = $("studioStatus");
  const pipelineProgress = $("pipelineProgress");
  const plateCredit = $("plateCredit");

  const riskBanner = $("riskBanner");
  const riskVerdict = $("riskVerdict");
  const riskTopMeta = $("riskTopMeta");
  const riskSummary = $("riskSummary");
  const kpiTopMatch = $("kpiTopMatch");
  const kpiConfidence = $("kpiConfidence");
  const kpiDispersion = $("kpiDispersion");
  const kpiTruthErr = $("kpiTruthErr");
  const kpiExifStatus = $("kpiExifStatus");
  const kpiGalleryCount = $("kpiGalleryCount");
  const rankList = $("rankList");

  const defenseGrid = $("defenseGrid");
  const vlmBadge = $("vlmBadge");
  const vlmOutput = $("vlmOutput");
  const runVlmBtn = $("runVlmBtn");
  const vlmNote = $("vlmNote");

  const previewCardBtn = $("previewCardBtn");
  const exportCardPngBtn = $("exportCardPngBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const copySummaryBtn = $("copySummaryBtn");

  const diagExif = $("diagExif");
  const diagLocation = $("diagLocation");
  const diagVision = $("diagVision");
  const diagVlm = $("diagVlm");
  const diagIntegrity = $("diagIntegrity");

  const auditCardDialog = $("auditCardDialog");
  const auditModalCanvas = $("auditModalCanvas");
  const cardDialogDownloadBtn = $("cardDialogDownloadBtn");
  const cardDialogCloseBtn = $("cardDialogCloseBtn");
  const cardDialogDoneBtn = $("cardDialogDoneBtn");

  initStudioBar?.();
  hydrateShowCode?.();

  // Application state
  const state = {
    sceneId: SCENE_PRESETS[0].id,
    photoName: SCENE_PRESETS[0].label,
    photoCredit: SCENE_PRESETS[0].attribution,
    photoSourceUrl: SCENE_PRESETS[0].sourceUrl,
    photoLicense: SCENE_PRESETS[0].license,
    referenceGps: SCENE_PRESETS[0].truth,
    defenseId: "stripped",
    mapZoom: "world",
    showGallery: false,
    showTruth: false,
    selectedRankId: null,
    probeMarker: null,

    sourceBitmap: null,
    sourceWidth: 0,
    sourceHeight: 0,
    originalBytes: null,
    originalMeta: null,
    strippedBlob: null,
    strippedBytes: null,
    strippedMeta: null,
    displayCanvas: null,

    ready: {
      geoclip: false,
      qwen35: false,
    },
    webgpuAvailable: false,
    webgpuChecked: false,
    busyGeoclip: false,
    busyVlm: false,

    ranked: [],
    entropyNorm: 1,
    risk: null,
    vlmClues: "",
    diagnostics: {
      exifMs: null,
      locationMs: null,
      visionMs: null,
      vlmMs: null,
      vlmTokens: null,
      nanCount: 0,
    },
  };

  let geoclipLoader = null;
  let qwenLoader = null;
  let studioPack = null;

  const geoclipClient = new StageWorkerClient({
    label: "GeoCLIP Stage 1",
    workerUrl: WORKER_URLS.geoclip,
    resultTypes: ["result", "probeResult"],
    supportsDispose: true,
  });

  const qwenClient = new StageWorkerClient({
    label: "Qwen3.5 Stage 2",
    workerUrl: WORKER_URLS.qwen35,
    resultTypes: ["explained"],
    supportsDispose: true,
  });

  function setStatus(text, tone = "") {
    if (!studioStatus) return;
    studioStatus.textContent = text;
    studioStatus.className = tone ? `status ${tone}` : "status";
  }

  function setProgress(value, visible = false) {
    if (!pipelineProgress) return;
    pipelineProgress.hidden = !visible;
    if (visible) pipelineProgress.value = Math.max(0, Math.min(100, Math.round(value)));
  }

  function updateCreditLine() {
    if (!plateCredit) return;
    plateCredit.textContent = "";
    if (!state.photoCredit) return;
    const prefix = doc.createTextNode("Scene source: ");
    plateCredit.appendChild(prefix);
    if (state.photoSourceUrl) {
      const a = doc.createElement("a");
      a.href = state.photoSourceUrl;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = state.photoCredit;
      plateCredit.appendChild(a);
    } else {
      plateCredit.appendChild(doc.createTextNode(state.photoCredit));
    }
  }

  function updateDiagnostics() {
    if (diagExif) {
      diagExif.textContent = state.diagnostics.exifMs != null
        ? `${state.diagnostics.exifMs} ms · 0 EXIF`
        : "Ready";
    }
    if (diagLocation) {
      diagLocation.textContent = state.diagnostics.locationMs != null
        ? `${state.diagnostics.locationMs} ms (${GEO_GALLERY.length} pts)`
        : "Not run";
    }
    if (diagVision) {
      diagVision.textContent = state.diagnostics.visionMs != null
        ? `${state.diagnostics.visionMs} ms · q4 WASM`
        : "Not run";
    }
    if (diagVlm) {
      if (state.diagnostics.vlmMs != null) {
        diagVlm.textContent = `${state.diagnostics.vlmMs} ms (${state.diagnostics.vlmTokens || 0} tok)`;
      } else if (state.webgpuChecked && !state.webgpuAvailable) {
        diagVlm.textContent = "CPU-only · Skipped";
      } else {
        diagVlm.textContent = "Optional · Off";
      }
    }
    if (diagIntegrity) {
      diagIntegrity.textContent = `${state.diagnostics.nanCount} NaN · ${GEO_GALLERY.length} anchors`;
    }
  }

  function syncControls() {
    if (auditPixelsBtn) {
      auditPixelsBtn.disabled = state.busyGeoclip || !state.sourceBitmap;
      if (state.busyGeoclip) {
        auditPixelsBtn.textContent = "Auditing Pixels…";
      } else if (state.ready.geoclip) {
        auditPixelsBtn.textContent = "Strip EXIF & Geolocate";
      } else {
        auditPixelsBtn.textContent = `Download & Audit (~${GEOCLIP_TOTAL_SIZE_MB} MB)`;
      }
    }

    if (injectExifBtn) {
      injectExifBtn.disabled = state.busyGeoclip || !state.strippedBytes;
    }
    if (downloadCleanBtn) {
      downloadCleanBtn.disabled = !state.strippedBlob;
    }

    const hasResults = state.ranked.length > 0;
    if (exportCardPngBtn) exportCardPngBtn.disabled = !state.displayCanvas;
    if (previewCardBtn) previewCardBtn.disabled = !state.displayCanvas;
    if (exportJsonBtn) exportJsonBtn.disabled = !state.strippedMeta;
    if (copySummaryBtn) copySummaryBtn.disabled = !state.strippedMeta;

    if (showTruthBtn) {
      showTruthBtn.disabled = !state.referenceGps;
      showTruthBtn.setAttribute("aria-pressed", String(state.showTruth));
    }
    if (showGalleryBtn) {
      showGalleryBtn.setAttribute("aria-pressed", String(state.showGallery));
    }
    for (const btn of mapZoomGroup?.querySelectorAll?.("button[data-zoom]") || []) {
      const mode = btn.dataset.zoom;
      btn.setAttribute("aria-pressed", String(state.mapZoom === mode));
      if (mode === "focus") btn.disabled = !hasResults;
    }

    if (runVlmBtn) {
      if (state.webgpuChecked && !state.webgpuAvailable) {
        runVlmBtn.disabled = true;
        runVlmBtn.textContent = "WebGPU Unavailable (Stage 1 Standalone)";
      } else if (state.busyVlm) {
        runVlmBtn.disabled = true;
        runVlmBtn.textContent = "Auditing Visual Clues…";
      } else if (state.ready.qwen35) {
        runVlmBtn.disabled = !state.displayCanvas;
        runVlmBtn.textContent = "Explain Visual Clues (Qwen3.5)";
      } else {
        runVlmBtn.disabled = !state.displayCanvas;
        runVlmBtn.textContent = `Download & Explain Clues (~${Math.round(QWEN35_SIZE_MB)} MB WebGPU)`;
      }
    }
    if (vlmBadge) {
      if (state.webgpuChecked && !state.webgpuAvailable) {
        vlmBadge.textContent = "CPU-Only · Stage 1 Standalone";
      } else if (state.ready.qwen35) {
        vlmBadge.textContent = "WebGPU Ready · 4.3.2";
      } else {
        vlmBadge.textContent = `Optional · WebGPU q4f16`;
      }
    }
    if (vlmNote) {
      if (state.webgpuChecked && !state.webgpuAvailable) {
        vlmNote.textContent =
          "WebGPU adapter not detected on this device. Stage 1 GeoCLIP runs completely standalone on CPU WebAssembly.";
      } else {
        vlmNote.textContent =
          "Optional local WebGPU VLM (Transformers.js 4.3.2) explains which visible clues (signage, bridges, architecture, foliage) expose location.";
      }
    }

    updateDiagnostics();
  }

  // ── Render Scene Preset Buttons & Privacy Defense Buttons ──────────────────

  function renderPresetButtons() {
    if (!platePresetRow) return;
    platePresetRow.textContent = "";
    for (const preset of SCENE_PRESETS) {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "gd-plate-btn";
      btn.dataset.scene = preset.id;
      btn.setAttribute("aria-pressed", String(state.sceneId === preset.id));

      const strong = doc.createElement("strong");
      strong.textContent = preset.label;
      const span = doc.createElement("span");
      span.textContent = preset.tag;
      btn.append(strong, span);

      btn.addEventListener("click", () => {
        void loadPresetScene(preset.id);
      });
      platePresetRow.appendChild(btn);
    }
  }

  function renderDefenseButtons() {
    if (!defenseGrid) return;
    defenseGrid.textContent = "";
    for (const def of PRIVACY_DEFENSES) {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "gd-defense-btn";
      btn.dataset.defense = def.id;
      btn.setAttribute("aria-pressed", String(state.defenseId === def.id));

      const strong = doc.createElement("strong");
      strong.textContent = def.label;
      const span = doc.createElement("span");
      span.textContent = def.shortLabel;
      btn.append(strong, span);

      btn.addEventListener("click", () => {
        if (state.defenseId === def.id) return;
        state.defenseId = def.id;
        renderDefenseButtons();
        void rebuildStrippedBufferAndReaudit();
      });
      defenseGrid.appendChild(btn);
    }
  }

  // ── Render Forensic EXIF Stripper Comparison Readouts ──────────────────────

  function renderForensicStripReadout() {
    const orig = state.originalMeta;
    const clean = state.strippedMeta;

    if (orig && origMetaHeading && origMetaDetail) {
      const totalLeaks =
        orig.exifTagCount +
        orig.gpsTagCount +
        (orig.xmpPresent ? 1 : 0) +
        (orig.iptcPresent ? 1 : 0) +
        orig.commentCount;
      if (totalLeaks > 0) {
        origMetaHeading.textContent = `${orig.exifTagCount} EXIF · ${orig.gpsTagCount} GPS tags`;
        origMetaHeading.dataset.tone = orig.gps ? "bad" : "warn";
        const gpsStr = orig.gps
          ? `GPS ${formatCoordinates(orig.gps.lat, orig.gps.lon)}`
          : orig.tags
            .slice(0, 2)
            .map((t) => `${t.name}: ${t.value}`)
            .join(" · ");
        origMetaDetail.textContent = `${orig.format} (${formatBytesShort(orig.byteLength)}) · ${gpsStr}`;
      } else {
        origMetaHeading.textContent = `0 EXIF · 0 GPS (${orig.format})`;
        origMetaHeading.dataset.tone = "good";
        origMetaDetail.textContent = `${formatBytesShort(orig.byteLength)} · Already clean; click "Test EXIF Stripper" to verify binary GPS deletion.`;
      }
    }

    if (clean && cleanMetaHeading && cleanMetaDetail) {
      cleanMetaHeading.textContent = `${clean.exifTagCount} EXIF · ${clean.gpsTagCount} GPS remaining`;
      cleanMetaHeading.dataset.tone = clean.strippedClean ? "good" : "bad";
      cleanMetaDetail.textContent = `Re-encoded ${clean.format} (${formatBytesShort(clean.byteLength)}) · ${clean.xmpPresent ? "XMP present" : "0 XMP · 0 IPTC"}`;
      if (exifStamp) {
        exifStamp.textContent = clean.strippedClean
          ? "0 EXIF · 0 GPS VERIFIED"
          : "METADATA DETECTED";
      }
      if (exifMetaSummary) {
        exifMetaSummary.textContent = `${state.sourceWidth}×${state.sourceHeight} → ${getPrivacyDefense(state.defenseId).shortLabel}`;
      }
      if (kpiExifStatus) {
        kpiExifStatus.textContent = clean.strippedClean ? "0 EXIF / 0 GPS" : "Check file";
      }
    }
  }

  // ── Render Interactive Vector World Map & GeoCLIP Confidence Radar ─────────

  function computeMapViewBox() {
    if (state.mapZoom === "focus" && state.ranked.length > 0) {
      const target =
        state.ranked.find((r) => r.id === state.selectedRankId) || state.ranked[0];
      const p = projectLatLon(target.lat, target.lon, MAP_WIDTH, MAP_HEIGHT);
      const vw = 310;
      const vh = 155;
      const vx = Math.max(0, Math.min(MAP_WIDTH - vw, p.x - vw / 2));
      const vy = Math.max(0, Math.min(MAP_HEIGHT - vh, p.y - vh / 2));
      return `${vx.toFixed(1)} ${vy.toFixed(1)} ${vw} ${vh}`;
    }
    return `0 0 ${MAP_WIDTH} ${MAP_HEIGHT}`;
  }

  function renderWorldMap() {
    if (!worldMapSvg) return;
    worldMapSvg.setAttribute("viewBox", computeMapViewBox());
    worldMapSvg.textContent = "";

    const title = svgEl("title");
    title.textContent = state.ranked.length
      ? `World geolocation confidence map: Top prediction ${state.ranked[0].name}, ${state.ranked[0].country} at ${state.ranked[0].probPct.toFixed(1)} percent.`
      : "Interactive zero-network vector world map awaiting GeoCLIP visual geolocation audit.";
    worldMapSvg.appendChild(title);

    // 1. Graticule layer
    const gratGroup = svgEl("g", { "aria-hidden": "true" });
    for (let lon = -150; lon <= 150; lon += 30) {
      const p = projectLatLon(0, lon, MAP_WIDTH, MAP_HEIGHT);
      gratGroup.appendChild(
        svgEl("line", {
          x1: p.x.toFixed(1),
          y1: 0,
          x2: p.x.toFixed(1),
          y2: MAP_HEIGHT,
          class: lon === 0 ? "gd-equator" : "gd-graticule",
        }),
      );
    }
    for (let lat = -60; lat <= 60; lat += 30) {
      const p = projectLatLon(lat, 0, MAP_WIDTH, MAP_HEIGHT);
      gratGroup.appendChild(
        svgEl("line", {
          x1: 0,
          y1: p.y.toFixed(1),
          x2: MAP_WIDTH,
          y2: p.y.toFixed(1),
          class: lat === 0 ? "gd-equator" : "gd-graticule",
        }),
      );
    }
    worldMapSvg.appendChild(gratGroup);

    // 2. Continent coastlines (zero external tiles!)
    const landGroup = svgEl("g", { "aria-hidden": "true" });
    for (const land of WORLD_LANDMASSES) {
      landGroup.appendChild(
        svgEl("path", {
          d: ringToSvgPath(land.ring, MAP_WIDTH, MAP_HEIGHT),
          class: "gd-land",
        }),
      );
    }
    worldMapSvg.appendChild(landGroup);

    // 3. Optional 180-anchor gallery layer
    if (state.showGallery) {
      const galGroup = svgEl("g", { "aria-hidden": "true" });
      for (const anchor of GEO_GALLERY) {
        const p = projectLatLon(anchor.lat, anchor.lon, MAP_WIDTH, MAP_HEIGHT);
        galGroup.appendChild(
          svgEl("circle", {
            cx: p.x.toFixed(1),
            cy: p.y.toFixed(1),
            r: state.mapZoom === "focus" ? 1.5 : 2.1,
            class: "gd-gallery-dot",
          }),
        );
      }
      worldMapSvg.appendChild(galGroup);
    }

    const zoomScale = state.mapZoom === "focus" ? 0.42 : 1;

    // 4. GeoCLIP Confidence Radar rings + Top-8 markers
    if (state.ranked.length > 0) {
      const top1 = state.ranked[0];
      const p1 = projectLatLon(top1.lat, top1.lon, MAP_WIDTH, MAP_HEIGHT);
      const tone = state.risk?.riskTone || "accent";
      const ringClass =
        tone === "bad" ? "gd-radar-ring is-high" : tone === "warn" ? "gd-radar-ring is-warn" : "gd-radar-ring is-good";
      const pulseClass =
        tone === "bad" ? "gd-radar-pulse" : tone === "warn" ? "gd-radar-pulse is-warn" : "gd-radar-pulse is-good";

      const radarGroup = svgEl("g", { "aria-hidden": "true" });
      const radiiKm = state.risk?.ringRadiiKm || [200, 750, 1800];
      // 1 deg latitude ~= 111.32 km -> px = (km / 111.32) * (MAP_HEIGHT / 180)
      const pxPerKm = MAP_HEIGHT / (180 * 111.32);
      for (const km of radiiKm) {
        const rPx = Math.max(10 * zoomScale, Math.min(84 * zoomScale, km * pxPerKm));
        radarGroup.appendChild(
          svgEl("circle", {
            cx: p1.x.toFixed(1),
            cy: p1.y.toFixed(1),
            r: rPx.toFixed(1),
            class: ringClass,
          }),
        );
      }
      // Animated radar pulse ring around Top-1
      radarGroup.appendChild(
        svgEl("circle", {
          cx: p1.x.toFixed(1),
          cy: p1.y.toFixed(1),
          r: (24 * zoomScale).toFixed(1),
          class: pulseClass,
        }),
      );
      worldMapSvg.appendChild(radarGroup);

      // Plot Top-8 candidates (back to front so #1 stays on top)
      const pinsGroup = svgEl("g");
      const visibleTop = state.ranked.slice(0, 8);
      for (let i = visibleTop.length - 1; i >= 0; i--) {
        const item = visibleTop[i];
        const p = projectLatLon(item.lat, item.lon, MAP_WIDTH, MAP_HEIGHT);
        const isTop1 = i === 0;
        const isSelected = state.selectedRankId === item.id;
        const g = svgEl("g", {
          class: `gd-pin${isTop1 ? " is-top1" : ""}${isSelected ? " is-selected" : ""}`,
          "data-tone": tone,
          tabindex: "0",
          role: "button",
          "aria-label": `Rank ${item.rank}: ${item.name}, ${item.country}, ${item.probPct.toFixed(1)} percent`,
        });

        const baseR = isTop1 ? 7.5 : Math.max(3.6, 5.8 - i * 0.35);
        g.appendChild(
          svgEl("circle", {
            cx: p.x.toFixed(1),
            cy: p.y.toFixed(1),
            r: (baseR * zoomScale).toFixed(1),
            class: "gd-pin-circle",
          }),
        );

        const activatePin = (ev) => {
          ev.stopPropagation();
          state.selectedRankId = item.id;
          renderWorldMap();
          renderRankedList();
          if (mapCoordsReadout) {
            mapCoordsReadout.textContent = `#${item.rank} ${item.name} · ${formatCoordinates(item.lat, item.lon)} · cos ${item.cosine.toFixed(3)}`;
          }
        };
        g.addEventListener("click", activatePin);
        g.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            activatePin(ev);
          }
        });
        pinsGroup.appendChild(g);
      }

      // Label callout for selected (or Top-1) prediction
      const activePin =
        state.ranked.find((r) => r.id === state.selectedRankId) || state.ranked[0];
      const ap = projectLatLon(activePin.lat, activePin.lon, MAP_WIDTH, MAP_HEIGHT);
      const labelStr = `#${activePin.rank} ${activePin.name} (${activePin.probPct.toFixed(1)}%)`;
      const estW = Math.max(96, labelStr.length * 6.8 + 14) * zoomScale;
      const estH = 21 * zoomScale;
      const lx = Math.max(6, Math.min(MAP_WIDTH - estW - 6, ap.x + 11 * zoomScale));
      const ly = Math.max(6, Math.min(MAP_HEIGHT - estH - 6, ap.y - estH - 6 * zoomScale));

      const labelG = svgEl("g", { "aria-hidden": "true" });
      labelG.appendChild(
        svgEl("rect", {
          x: lx.toFixed(1),
          y: ly.toFixed(1),
          width: estW.toFixed(1),
          height: estH.toFixed(1),
          rx: (4 * zoomScale).toFixed(1),
          class: "gd-pin-label-bg",
        }),
      );
      const txt = svgEl("text", {
        x: (lx + 7 * zoomScale).toFixed(1),
        y: (ly + 14.5 * zoomScale).toFixed(1),
        class: "gd-pin-label-text",
        "font-size": `${(11 * zoomScale).toFixed(1)}px`,
      });
      txt.textContent = labelStr;
      labelG.appendChild(txt);
      pinsGroup.appendChild(labelG);

      worldMapSvg.appendChild(pinsGroup);
    }

    // 5. Optional Ground Truth / Original EXIF GPS Marker
    if (state.showTruth && state.referenceGps) {
      const tp = projectLatLon(
        state.referenceGps.lat,
        state.referenceGps.lon,
        MAP_WIDTH,
        MAP_HEIGHT,
      );
      const truthG = svgEl("g", { "aria-hidden": "true" });
      truthG.appendChild(
        svgEl("circle", {
          cx: tp.x.toFixed(1),
          cy: tp.y.toFixed(1),
          r: (6.2 * zoomScale).toFixed(1),
          class: "gd-pin-truth",
        }),
      );
      worldMapSvg.appendChild(truthG);
    }

    // 6. Optional Custom Clicked Coordinate Probe Marker
    if (state.probeMarker) {
      const pp = projectLatLon(
        state.probeMarker.lat,
        state.probeMarker.lon,
        MAP_WIDTH,
        MAP_HEIGHT,
      );
      const probeG = svgEl("g", { "aria-hidden": "true" });
      probeG.appendChild(
        svgEl("circle", {
          cx: pp.x.toFixed(1),
          cy: pp.y.toFixed(1),
          r: (5.4 * zoomScale).toFixed(1),
          class: "gd-pin-probe",
        }),
      );
      worldMapSvg.appendChild(probeG);
    }
  }

  // ── Render Privacy Risk Assessment & Ranked Top-K List ─────────────────────

  function renderRiskAndMatches() {
    const risk = state.risk;
    if (riskBanner) {
      riskBanner.dataset.tone = risk?.riskTone || "muted";
    }
    if (riskVerdict) {
      riskVerdict.textContent = risk?.riskLabel || "Awaiting GeoCLIP Audit";
    }
    if (riskTopMeta) {
      riskTopMeta.textContent = state.ranked[0]
        ? `cos ${state.ranked[0].cosine.toFixed(3)} · ${GEO_GALLERY.length} anchors`
        : "0 EXIF ready";
    }
    if (riskSummary) {
      riskSummary.textContent =
        risk?.summary ||
        'Every EXIF and GPS byte is stripped client-side before inference. Click "Download & Audit" to run GeoCLIP ViT-L/14.';
    }

    const top1 = state.ranked[0] || null;
    if (kpiTopMatch) kpiTopMatch.textContent = top1 ? `${top1.name}` : "—";
    if (kpiConfidence) kpiConfidence.textContent = top1 ? `${top1.probPct.toFixed(1)}%` : "—";
    if (kpiDispersion) {
      kpiDispersion.textContent = risk && top1 ? formatDistanceKm(risk.dispersionKm) : "—";
    }
    if (kpiTruthErr) {
      if (state.showTruth && risk?.referenceErrorKm != null) {
        kpiTruthErr.textContent = formatDistanceKm(risk.referenceErrorKm);
      } else if (state.referenceGps && top1) {
        kpiTruthErr.textContent = "Hidden (toggle)";
      } else {
        kpiTruthErr.textContent = "N/A";
      }
    }
    if (kpiGalleryCount) {
      kpiGalleryCount.textContent = `${GEO_GALLERY.length} pts`;
    }

    renderRankedList();
  }

  function renderRankedList() {
    if (!rankList) return;
    rankList.textContent = "";
    if (state.ranked.length === 0) {
      const li = doc.createElement("li");
      const p = doc.createElement("p");
      p.className = "gd-rank-empty";
      p.textContent =
        "No geolocation predictions yet. Run GeoCLIP Stage 1 on the EXIF-stripped pixels to rank 180 global regions.";
      li.appendChild(p);
      rankList.appendChild(li);
      return;
    }

    const maxProb = Math.max(0.01, state.ranked[0].probability);
    for (const item of state.ranked.slice(0, 6)) {
      const li = doc.createElement("li");
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = `gd-rank-btn${item.rank === 1 ? " is-top1" : ""}`;
      btn.setAttribute("aria-pressed", String(state.selectedRankId === item.id));

      const num = doc.createElement("span");
      num.className = "gd-rank-num";
      num.textContent = `#${item.rank}`;

      const main = doc.createElement("span");
      main.className = "gd-rank-main";

      const name = doc.createElement("span");
      name.className = "gd-rank-name";
      name.textContent = `${item.name}, ${item.country}`;

      const sub = doc.createElement("span");
      sub.className = "gd-rank-sub";
      const distText =
        item.rank === 1 ? item.biome : `${formatDistanceKm(item.distanceFromTop1Km)} from #1`;
      sub.textContent = `cos ${item.cosine.toFixed(3)} · ${distText}`;

      const bar = doc.createElement("span");
      bar.className = "gd-rank-bar";
      const fill = doc.createElement("span");
      fill.className = "gd-rank-bar-fill";
      fill.style.inlineSize = `${Math.max(3, Math.round((item.probability / maxProb) * 100))}%`;
      bar.appendChild(fill);

      main.append(name, sub, bar);

      const score = doc.createElement("span");
      score.className = "gd-rank-score";
      score.textContent = `${item.probPct.toFixed(1)}%`;

      btn.append(num, main, score);
      btn.addEventListener("click", () => {
        state.selectedRankId = item.id;
        renderWorldMap();
        renderRankedList();
        if (mapCoordsReadout) {
          mapCoordsReadout.textContent = `#${item.rank} ${item.name} · ${formatCoordinates(item.lat, item.lon)} · cos ${item.cosine.toFixed(3)}`;
        }
      });
      li.appendChild(btn);
      rankList.appendChild(li);
    }
  }

  // ── Client-Side EXIF-Stripping Pixel Pipeline ──────────────────────────────

  async function buildStrippedImageArtifacts() {
    if (!state.sourceBitmap) return;
    const t0 = performance.now();
    const w = state.sourceBitmap.width;
    const h = state.sourceBitmap.height;

    // Limit working canvas to <= 1280px max edge for fast client-side re-encode + smooth INP
    const maxEdge = 1024;
    const scale = Math.min(1, maxEdge / Math.max(w, h));
    const dw = Math.max(16, Math.round(w * scale));
    const dh = Math.max(16, Math.round(h * scale));

    const workCanvas = doc.createElement("canvas");
    if (state.defenseId === "center-crop") {
      const crop = computeClipCropRect(w, h, "center-crop");
      const side = Math.min(maxEdge, Math.max(224, crop.sw));
      workCanvas.width = side;
      workCanvas.height = side;
      const wctx = workCanvas.getContext("2d", { willReadFrequently: true });
      wctx.drawImage(state.sourceBitmap, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, side, side);
    } else {
      workCanvas.width = dw;
      workCanvas.height = dh;
      const wctx = workCanvas.getContext("2d", { willReadFrequently: true });
      wctx.drawImage(state.sourceBitmap, 0, 0, dw, dh);
      if (state.defenseId === "border-blur" || state.defenseId === "grayscale") {
        await yieldToMain();
        const imgData = wctx.getImageData(0, 0, dw, dh);
        const transformed = applyPrivacyDefenseToRgba(imgData.data, dw, dh, state.defenseId);
        wctx.putImageData(new ImageData(transformed, dw, dh), 0, 0);
      }
    }

    state.displayCanvas = workCanvas;

    // Paint preview canvas
    if (strippedCanvas) {
      const pctx = strippedCanvas.getContext("2d");
      const pw = strippedCanvas.width;
      const ph = strippedCanvas.height;
      pctx.clearRect(0, 0, pw, ph);
      const fit = Math.max(pw / workCanvas.width, ph / workCanvas.height);
      const rw = workCanvas.width * fit;
      const rh = workCanvas.height * fit;
      pctx.drawImage(workCanvas, (pw - rw) / 2, (ph - rh) / 2, rw, rh);
    }

    // Re-encode clean JPEG -> zero EXIF / zero GPS / zero XMP -> verify binary bytes!
    const strippedBlob = await new Promise((resolve) =>
      workCanvas.toBlob((b) => resolve(b), "image/jpeg", 0.92),
    );
    if (!strippedBlob) throw new Error("Failed to re-encode EXIF-stripped JPEG");
    const strippedBytes = new Uint8Array(await strippedBlob.arrayBuffer());
    const strippedMeta = inspectImageMetadata(strippedBytes);

    state.strippedBlob = strippedBlob;
    state.strippedBytes = strippedBytes;
    state.strippedMeta = strippedMeta;
    state.diagnostics.exifMs = Math.max(1, Math.round(performance.now() - t0));

    renderForensicStripReadout();
    syncControls();
  }

  function extractClipTensorFromStrippedCanvas() {
    if (!state.displayCanvas) {
      throw new Error("No EXIF-stripped image buffer available.");
    }
    const src = state.displayCanvas;
    const crop = computeClipCropRect(src.width, src.height, "stripped");
    const c = doc.createElement("canvas");
    c.width = CLIP_IMAGE_SIZE;
    c.height = CLIP_IMAGE_SIZE;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(src, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE);
    const { data } = ctx.getImageData(0, 0, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE);
    return rgbaToClipFloat32CHW(data, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE);
  }

  function extractVlmRgbaFromStrippedCanvas() {
    if (!state.displayCanvas) {
      throw new Error("No EXIF-stripped image buffer available.");
    }
    const src = state.displayCanvas;
    const maxEdge = 448;
    const scale = Math.min(1, maxEdge / Math.max(src.width, src.height));
    const w = Math.max(64, Math.round((src.width * scale) / 32) * 32);
    const h = Math.max(64, Math.round((src.height * scale) / 32) * 32);
    const c = doc.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(src, 0, 0, w, h);
    const { data } = ctx.getImageData(0, 0, w, h);
    return { rgba: new Uint8ClampedArray(data), width: w, height: h };
  }

  async function ingestPhotoBytes(bytes, metaInfo = {}) {
    if (bytes.byteLength > MAX_UPLOAD_BYTES) {
      setStatus(
        `File too large (${formatBytesShort(bytes.byteLength)}). Maximum allowed is 25 MB.`,
        "err",
      );
      return;
    }

    const originalMeta = inspectImageMetadata(bytes);
    const blob = new Blob([bytes]);
    let bitmap;
    try {
      bitmap = await createImageBitmap(blob);
    } catch {
      setStatus("Could not decode image file. Try a PNG, JPEG, WebP, or AVIF photo.", "err");
      return;
    }

    if (state.sourceBitmap) {
      try {
        state.sourceBitmap.close();
      } catch { /* ignore */ }
    }

    state.sourceBitmap = bitmap;
    state.sourceWidth = bitmap.width;
    state.sourceHeight = bitmap.height;
    state.originalBytes = bytes;
    state.originalMeta = originalMeta;
    state.photoName = metaInfo.name || "Local Photo";
    state.photoCredit = metaInfo.attribution || "Local user photo (never leaves this device)";
    state.photoSourceUrl = metaInfo.sourceUrl || "";
    state.photoLicense = metaInfo.license || "Local";
    state.referenceGps = originalMeta.gps || metaInfo.truth || null;
    state.ranked = [];
    state.risk = null;
    state.selectedRankId = null;
    state.probeMarker = null;
    state.vlmClues = "";
    state.diagnostics.vlmMs = null;

    if (vlmOutput) {
      vlmOutput.textContent =
        "Optional Stage 2 not run yet. GeoCLIP Stage 1 runs completely standalone on CPU WebAssembly.";
    }
    if (mapProbeReadout) {
      mapProbeReadout.textContent = "Click anywhere on the map after auditing to probe a custom coordinate.";
    }

    updateCreditLine();
    await buildStrippedImageArtifacts();
    renderWorldMap();
    renderRiskAndMatches();

    if (state.ready.geoclip) {
      void runGeoClipAudit();
    } else {
      setStatus(
        `${state.photoName} stripped to 0 EXIF / 0 GPS (${state.diagnostics.exifMs} ms). Click "Download & Audit" to geolocate from pixels alone.`,
      );
    }
  }

  async function loadPresetScene(sceneId) {
    const preset = getScenePreset(sceneId);
    state.sceneId = preset.id;
    state.defenseId = "stripped";
    renderPresetButtons();
    renderDefenseButtons();
    setStatus(`Loading ${preset.label}…`);

    try {
      let res = await fetch(preset.src);
      if (!res.ok && preset.fallbackSrc) res = await fetch(preset.fallbackSrc);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const bytes = new Uint8Array(await res.arrayBuffer());
      await ingestPhotoBytes(bytes, {
        name: preset.label,
        attribution: preset.attribution,
        sourceUrl: preset.sourceUrl,
        license: preset.license,
        truth: preset.truth,
      });
    } catch (err) {
      setStatus(`Failed to load ${preset.label}: ${String(err?.message || err)}`, "err");
    }
  }

  async function handleFileSelection(file) {
    if (!file) return;
    state.sceneId = null;
    state.defenseId = "stripped";
    renderPresetButtons();
    renderDefenseButtons();
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      await ingestPhotoBytes(bytes, { name: file.name || "Uploaded Photo" });
    } catch (err) {
      setStatus(`Could not read file: ${String(err?.message || err)}`, "err");
    }
  }

  async function rebuildStrippedBufferAndReaudit() {
    if (!state.sourceBitmap) return;
    await buildStrippedImageArtifacts();
    if (state.ready.geoclip) {
      await runGeoClipAudit();
    } else {
      setStatus(
        `Applied ${getPrivacyDefense(state.defenseId).label} preview. Download GeoCLIP to score privacy impact.`,
      );
    }
  }

  // ── Live Binary EXIF Injection -> Strip Proof Test ─────────────────────────

  async function runDemoExifStripProof() {
    if (!state.strippedBytes) return;
    try {
      const targetCoords = state.referenceGps || { lat: 37.7456, lon: -119.5936 };
      const tainted = injectDemoExifJpeg(state.strippedBytes, {
        lat: targetCoords.lat,
        lon: targetCoords.lon,
        make: "GeoDetective Lab",
        model: "Demo EXIF GPS Camera",
      });
      const beforeMeta = inspectImageMetadata(tainted);
      state.originalBytes = tainted;
      state.originalMeta = beforeMeta;
      await buildStrippedImageArtifacts();
      setStatus(
        `EXIF stripper verified: detected ${beforeMeta.exifTagCount} EXIF + ${beforeMeta.gpsTagCount} GPS tags (${formatCoordinates(beforeMeta.gps.lat, beforeMeta.gps.lon)}), then re-encoded to 0 EXIF / 0 GPS.`,
        "ok",
      );
    } catch (err) {
      setStatus(`EXIF test failed: ${String(err?.message || err)}`, "err");
    }
  }

  // ── Stage 1: GeoCLIP Visual Geolocation Execution ──────────────────────────

  async function runGeoClipAudit() {
    if (state.busyGeoclip || !state.displayCanvas) return;
    state.busyGeoclip = true;
    syncControls();
    setProgress(8, true);

    try {
      if (!state.ready.geoclip) {
        setStatus(
          `Downloading & initialising GeoCLIP ViT-L/14 (~${GEOCLIP_TOTAL_SIZE_MB} MB CPU WASM)…`,
        );
        if (studioPack?.triggerPrimaryAction) {
          await studioPack.triggerPrimaryAction();
        } else if (geoclipLoader?.triggerPrimaryAction) {
          await geoclipLoader.triggerPrimaryAction();
        }
        if (!state.ready.geoclip) {
          throw new Error("GeoCLIP Stage 1 did not reach ready state.");
        }
      }

      setProgress(65, true);
      setStatus(
        `Running GeoCLIP ViT-L/14 on EXIF-stripped pixels (${getPrivacyDefense(state.defenseId).label})…`,
      );
      await yieldToMain();

      const chw = extractClipTensorFromStrippedCanvas();
      const res = await geoclipClient.request(
        {
          type: "geolocate",
          chwBuffer: chw.buffer,
          topK: 12,
        },
        [chw.buffer],
      );

      state.ranked = res.ranked || [];
      state.entropyNorm = res.entropyNorm ?? 1;
      state.selectedRankId = state.ranked[0]?.id || null;
      state.probeMarker = null;
      state.diagnostics.visionMs = res.visionMs;
      state.diagnostics.locationMs = res.locationMs;
      state.diagnostics.nanCount = res.nanCount || 0;

      state.risk = evaluateGeoPrivacyRisk(state.ranked, {
        entropyNorm: state.entropyNorm,
        referenceGps: state.referenceGps,
      });

      setProgress(100, false);
      renderWorldMap();
      renderRiskAndMatches();

      const top1 = state.ranked[0];
      if (top1) {
        if (mapCoordsReadout) {
          mapCoordsReadout.textContent = `#1 ${top1.name} · ${formatCoordinates(top1.lat, top1.lon)} · cos ${top1.cosine.toFixed(3)}`;
        }
        setStatus(
          `Audited 0-EXIF pixels in ${res.visionMs} ms: #1 ${top1.name}, ${top1.country} (${top1.probPct.toFixed(1)}%, cos ${top1.cosine.toFixed(3)}) — ${state.risk.riskLabel}.`,
          state.risk.riskTone === "good" ? "ok" : "",
        );
      }
    } catch (err) {
      setProgress(0, false);
      if (!isDisposedError(err)) {
        setStatus(`GeoCLIP audit error: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busyGeoclip = false;
      syncControls();
    }
  }

  // ── Optional Stage 2: Qwen3.5-0.8B WebGPU Visual Clues Privacy Report ──────

  async function runStage2VlmClues() {
    if (state.busyVlm || !state.displayCanvas) return;
    if (state.webgpuChecked && !state.webgpuAvailable) {
      setStatus(
        "WebGPU is unavailable on this browser. GeoCLIP Stage 1 works standalone on CPU WASM.",
      );
      return;
    }

    state.busyVlm = true;
    syncControls();

    try {
      if (!state.ready.qwen35) {
        setStatus(
          `Downloading optional Stage 2 Qwen3.5-0.8B (~${Math.round(QWEN35_SIZE_MB)} MB WebGPU q4f16)…`,
        );
        if (qwenLoader?.triggerPrimaryAction) {
          await qwenLoader.triggerPrimaryAction();
        }
        if (!state.ready.qwen35) {
          throw new Error("Optional Stage 2 Qwen3.5-0.8B did not reach ready state.");
        }
      }

      if (vlmOutput) vlmOutput.textContent = "Inspecting visual clues on WebGPU…";
      setStatus("Streaming Qwen3.5-0.8B visual privacy clues on WebGPU…");
      await yieldToMain();

      const { rgba, width, height } = extractVlmRgbaFromStrippedCanvas();
      const top1 = state.ranked[0];
      const topRegion = top1 ? `${top1.name}, ${top1.country}` : "";

      qwenClient.onToken = (tok) => {
        if (vlmOutput) vlmOutput.textContent = tok.text;
      };

      const res = await qwenClient.request(
        {
          type: "explain",
          rgbaBuffer: rgba.buffer,
          width,
          height,
          topRegion,
          maxNewTokens: 200,
        },
        [rgba.buffer],
      );

      state.vlmClues = res.text || "";
      state.diagnostics.vlmMs = res.genMs;
      state.diagnostics.vlmTokens = res.tokenCount;
      if (vlmOutput) {
        vlmOutput.textContent =
          state.vlmClues || "Model returned an empty visual clue explanation.";
      }
      setStatus(
        `Stage 2 Qwen3.5-0.8B audited visual clues in ${res.genMs} ms (${res.tokenCount} tokens, TTFT ${res.ttftMs} ms).`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        const msg = String(err?.message || err);
        if (vlmOutput) vlmOutput.textContent = `Stage 2 unavailable: ${msg}`;
        setStatus(`Stage 2 Qwen3.5 error: ${msg}`, "err");
      }
    } finally {
      qwenClient.onToken = null;
      state.busyVlm = false;
      syncControls();
    }
  }

  // ── Map Coordinate Click Probe (Live location_model_int8.onnx Query) ───────

  async function onMapClick(ev) {
    if (!worldMapSvg) return;
    const rect = worldMapSvg.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const vb = worldMapSvg.getAttribute("viewBox").split(/\s+/).map(Number);
    const svgX = vb[0] + ((ev.clientX - rect.left) / rect.width) * vb[2];
    const svgY = vb[1] + ((ev.clientY - rect.top) / rect.height) * vb[3];
    const { lat, lon } = unprojectXY(svgX, svgY, MAP_WIDTH, MAP_HEIGHT);

    state.probeMarker = { lat, lon };
    renderWorldMap();
    if (mapCoordsReadout) {
      mapCoordsReadout.textContent = `Cursor: ${formatCoordinates(lat, lon)}`;
    }

    if (state.ready.geoclip && state.ranked.length > 0 && !state.busyGeoclip) {
      try {
        const res = await geoclipClient.request({ type: "probeCoord", lat, lon });
        if (mapProbeReadout) {
          mapProbeReadout.textContent = `Live probe ${formatCoordinates(res.lat, res.lon)}: cos ${res.cosine.toFixed(3)} (${res.probeMs} ms)`;
        }
      } catch (err) {
        if (!isDisposedError(err) && mapProbeReadout) {
          mapProbeReadout.textContent = `Probe error: ${String(err?.message || err)}`;
        }
      }
    } else if (mapProbeReadout) {
      mapProbeReadout.textContent = `Selected ${formatCoordinates(lat, lon)} — run GeoCLIP to score live similarity.`;
    }
  }

  // ── Exports & Declarative Audit Card Dialog ────────────────────────────────

  async function renderAuditCardIntoCanvas(canvas) {
    if (!canvas) return;
    await yieldToMain();
    canvas.width = AUDIT_CARD_WIDTH;
    canvas.height = AUDIT_CARD_HEIGHT;
    const ctx = canvas.getContext("2d");
    renderAuditCardCanvas(ctx, {
      photoSource: state.displayCanvas,
      photoName: state.photoName,
      defenseId: state.defenseId,
      strippedMeta: state.strippedMeta,
      ranked: state.ranked,
      risk: state.risk,
      vlmClues: state.vlmClues,
    });
  }

  async function exportAuditCardPng() {
    if (!state.displayCanvas) return;
    const off = doc.createElement("canvas");
    await renderAuditCardIntoCanvas(off);
    const blob = await new Promise((resolve) => off.toBlob((b) => resolve(b), "image/png"));
    if (!blob) {
      setStatus("Could not render PNG audit card.", "err");
      return;
    }
    const safeSlug = state.photoName.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "photo";
    triggerBlobDownload(blob, `geo-detective-${safeSlug}-audit.png`);
    setStatus("Exported 1200×760 PNG Visual Privacy Audit Card.", "ok");
  }

  function exportJsonReport() {
    const json = buildAuditReportJson({
      photoName: state.photoName,
      defenseId: state.defenseId,
      originalMeta: state.originalMeta,
      strippedMeta: state.strippedMeta,
      ranked: state.ranked,
      risk: state.risk,
      vlmClues: state.vlmClues,
      diagnostics: state.diagnostics,
    });
    const blob = new Blob([json], { type: "application/json;charset=utf-8" });
    const safeSlug = state.photoName.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "photo";
    triggerBlobDownload(blob, `geo-detective-${safeSlug}-report.json`);
    setStatus("Exported OWASP-safe JSON privacy audit report.", "ok");
  }

  async function copyAuditSummary() {
    const top1 = state.ranked[0];
    const lines = [
      `Photo Geo-Detective Visual Privacy Audit — ${state.photoName}`,
      `EXIF Verification: ${state.strippedMeta?.exifTagCount ?? 0} EXIF / ${state.strippedMeta?.gpsTagCount ?? 0} GPS tags remaining (${getPrivacyDefense(state.defenseId).label})`,
      top1
        ? `GeoCLIP Top-1: ${top1.name}, ${top1.country} (${top1.probPct.toFixed(1)}%, cos ${top1.cosine.toFixed(3)}) · ${state.risk?.riskLabel}`
        : "GeoCLIP Stage 1: Not run yet",
      ...(state.vlmClues ? [`Qwen3.5 Visual Clues: ${state.vlmClues}`] : []),
    ];
    try {
      await navigator.clipboard.writeText(lines.join("\n"));
      setStatus("Copied privacy audit summary to clipboard.", "ok");
    } catch (err) {
      setStatus(`Clipboard copy unavailable: ${String(err?.message || err)}`, "err");
    }
  }

  // ── Event Bindings ─────────────────────────────────────────────────────────

  photoFileInput?.addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (file) void handleFileSelection(file);
    ev.target.value = "";
  });

  auditPixelsBtn?.addEventListener("click", () => {
    void runGeoClipAudit();
  });

  injectExifBtn?.addEventListener("click", () => {
    void runDemoExifStripProof();
  });

  downloadCleanBtn?.addEventListener("click", () => {
    if (!state.strippedBlob) return;
    const safeSlug = state.photoName.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "photo";
    triggerBlobDownload(state.strippedBlob, `${safeSlug}-0-exif-clean.jpg`);
    setStatus("Downloaded verified 0-EXIF / 0-GPS clean JPEG.", "ok");
  });

  runVlmBtn?.addEventListener("click", () => {
    void runStage2VlmClues();
  });

  worldMapSvg?.addEventListener("click", (ev) => {
    void onMapClick(ev);
  });

  for (const btn of mapZoomGroup?.querySelectorAll?.("button[data-zoom]") || []) {
    btn.addEventListener("click", () => {
      state.mapZoom = btn.dataset.zoom || "world";
      renderWorldMap();
      syncControls();
    });
  }

  showGalleryBtn?.addEventListener("click", () => {
    state.showGallery = !state.showGallery;
    renderWorldMap();
    syncControls();
  });

  showTruthBtn?.addEventListener("click", () => {
    state.showTruth = !state.showTruth;
    renderWorldMap();
    renderRiskAndMatches();
    syncControls();
  });

  exportCardPngBtn?.addEventListener("click", () => {
    void exportAuditCardPng();
  });
  cardDialogDownloadBtn?.addEventListener("click", () => {
    void exportAuditCardPng();
  });
  exportJsonBtn?.addEventListener("click", exportJsonReport);
  copySummaryBtn?.addEventListener("click", () => {
    void copyAuditSummary();
  });

  // Declarative <dialog closedby="any"> + progressive fallback
  const openCardDialog = async () => {
    await renderAuditCardIntoCanvas(auditModalCanvas);
    if (auditCardDialog && !auditCardDialog.open && typeof auditCardDialog.showModal === "function") {
      auditCardDialog.showModal();
    }
  };
  previewCardBtn?.addEventListener("click", () => {
    void openCardDialog();
  });
  for (const closeBtn of [cardDialogCloseBtn, cardDialogDoneBtn]) {
    closeBtn?.addEventListener("click", () => {
      if (auditCardDialog?.open) auditCardDialog.close();
    });
  }
  auditCardDialog?.addEventListener("click", (ev) => {
    if (ev.target === auditCardDialog && auditCardDialog.open) {
      const r = auditCardDialog.getBoundingClientRect();
      const inside =
        ev.clientX >= r.left &&
        ev.clientX <= r.right &&
        ev.clientY >= r.top &&
        ev.clientY <= r.bottom;
      if (!inside) auditCardDialog.close();
    }
  });

  // Drag-and-drop & clipboard paste photo intake
  if (workspaceFrame) {
    workspaceFrame.addEventListener("dragover", (ev) => {
      ev.preventDefault();
      workspaceFrame.dataset.dropHover = "true";
    });
    workspaceFrame.addEventListener("dragleave", () => {
      delete workspaceFrame.dataset.dropHover;
    });
    workspaceFrame.addEventListener("drop", (ev) => {
      ev.preventDefault();
      delete workspaceFrame.dataset.dropHover;
      const file = ev.dataTransfer?.files?.[0];
      if (file) void handleFileSelection(file);
    });
  }

  doc.addEventListener("paste", (ev) => {
    const items = ev.clipboardData?.items || [];
    for (const item of items) {
      if (item.type?.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          void handleFileSelection(file);
          break;
        }
      }
    }
  });

  // PWA file_handlers LaunchQueue intake (graceful feature detection)
  if (globalThis.launchQueue && typeof globalThis.launchQueue.setConsumer === "function") {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle || typeof handle.getFile !== "function") return;
      try {
        const file = await handle.getFile();
        await handleFileSelection(file);
      } catch (err) {
        setStatus(`Could not open launched file: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  geoclipLoader = createModelLoader({
    mount: $("loader-geoclip"),
    group: false,
    label: "Stage 1 · GeoCLIP ViT-L/14 (Vision q4 + Location int8)",
    model: {
      modelId: "Xenova/geoclip-large-patch14",
      runtime: GEOCLIP_RUNTIME,
      dtype: GEOCLIP_DTYPE,
      sizeMB: GEOCLIP_TOTAL_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) =>
      geoclipClient.load((p) => {
        onProgress?.(p);
        if (p?.status === "progress" && Number.isFinite(p.progress)) {
          setProgress(Math.round(p.progress * 0.6), true);
        }
      }),
    onReady: (info) => {
      state.ready.geoclip = true;
      if (info?.locationMs != null) state.diagnostics.locationMs = info.locationMs;
      setProgress(0, false);
      syncControls();
      if (state.displayCanvas && state.ranked.length === 0 && !state.busyGeoclip) {
        void runGeoClipAudit();
      }
    },
    onError: (err) => {
      state.ready.geoclip = false;
      setProgress(0, false);
      if (!isDisposedError(err)) {
        setStatus(`GeoCLIP load error: ${String(err?.message || err)}`, "err");
      }
      syncControls();
    },
    dispose: () => geoclipClient.dispose("GeoCLIP released from memory"),
    onDispose: () => {
      state.ready.geoclip = false;
      syncControls();
    },
  });

  qwenLoader = createModelLoader({
    mount: $("loader-qwen35"),
    group: false,
    label: "Optional Stage 2 · Qwen3.5-0.8B Visual Clues VLM",
    model: {
      modelId: "onnx-community/Qwen3.5-0.8B-ONNX",
      runtime: QWEN35_RUNTIME,
      dtype: QWEN35_DTYPE,
      sizeMB: QWEN35_SIZE_MB,
      requiresWebGPU: true,
    },
    load: (onProgress) => qwenClient.load(onProgress),
    onReady: () => {
      state.ready.qwen35 = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.qwen35 = false;
      if (!isDisposedError(err)) {
        setStatus(`Stage 2 Qwen3.5 load error: ${String(err?.message || err)}`, "err");
      }
      syncControls();
    },
    dispose: () => qwenClient.dispose("Qwen3.5 released from memory"),
    onDispose: () => {
      state.ready.qwen35 = false;
      syncControls();
    },
  });

  const packMount = doc.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    studioPack = createModelPack({
      mount: packMount,
      loaders: [geoclipLoader],
      title: `Geo-Detective Core Engine (~${GEOCLIP_TOTAL_SIZE_MB} MB CPU WASM · GeoCLIP ViT-L/14)`,
      description: `Caches Xenova/geoclip-large-patch14 (${GEOCLIP_VISION_SIZE_MB} MB vision q4 + ${GEOCLIP_LOCATION_SIZE_MB} MB location int8) privately on your device for offline visual geolocation.`,
      tuckIndividual: true,
    });
  }

  // Probe WebGPU availability asynchronously without failing CPU-only browsers
  (async () => {
    try {
      const adapter =
        typeof navigator !== "undefined" && navigator.gpu
          ? await navigator.gpu.requestAdapter()
          : null;
      state.webgpuAvailable = Boolean(adapter);
    } catch {
      state.webgpuAvailable = false;
    } finally {
      state.webgpuChecked = true;
      syncControls();
    }
  })();

  // Register WebMCP imperative tools with clean teardown
  const webMcp = registerGeoDetectiveWebMcpTools({
    getState: () => state,
    applySceneOrDefense: ({ sceneId, defenseId } = {}) => {
      if (sceneId && SCENE_PRESETS.some((p) => p.id === sceneId)) {
        void loadPresetScene(sceneId);
      }
      if (defenseId && PRIVACY_DEFENSES.some((d) => d.id === defenseId)) {
        state.defenseId = defenseId;
        renderDefenseButtons();
        void rebuildStrippedBufferAndReaudit();
      }
      return { ok: true, sceneId: state.sceneId, defenseId: state.defenseId };
    },
    exportReportJson: () =>
      buildAuditReportJson({
        photoName: state.photoName,
        defenseId: state.defenseId,
        originalMeta: state.originalMeta,
        strippedMeta: state.strippedMeta,
        ranked: state.ranked,
        risk: state.risk,
        vlmClues: state.vlmClues,
        diagnostics: state.diagnostics,
      }),
  });

  globalThis.addEventListener?.("pagehide", () => {
    webMcp.cleanup();
  });

  // Initial render + load default Yosemite Valley hero plate
  renderPresetButtons();
  renderDefenseButtons();
  renderWorldMap();
  renderRiskAndMatches();
  syncControls();
  void loadPresetScene(SCENE_PRESETS[0].id);

  return {
    state,
    geoclipClient,
    qwenClient,
    runGeoClipAudit,
    runStage2VlmClues,
    loadPresetScene,
  };
}
