// resumable-loader.mjs — the multi-file, resumable adoption of the shared model-load UX. Used by
// PaliGemma (the proven adoption point) and any Transformers.js demo whose worker prefetches its big
// weights via lib/model-prefetch.mjs and emits download-tracker events as `{type:"dl", evt}`.
//
// It reuses lib/model-cache.js (auto-init a valid cached model; only Download an absent one; "clear
// cached model") and drives lib/download-tracker.mjs + lib/download-ui.mjs for the honest multi-file
// UI, with REAL Pause/Resume/Discard wired to the worker's resumable prefetch (never a fake "Resume").

import { createDownloadTracker } from "./download-tracker.mjs";
import "./model-download-status.mjs"; // registers the <model-download-status> presentation/control element
import "./model-memory-diagnostics.mjs"; // registers visible origin-wide memory snapshots
import {
  checkModelUpdate,
  clearModelCache,
  inspectModel,
  recordValidated,
  settleWithin,
} from "./model-cache.js";
import {
  installCrossOriginCacheBridge,
  isCrossOriginStorageSupported,
} from "./cross-origin-storage.mjs";

installCrossOriginCacheBridge();

function requestPersistentStorage() {
  try {
    navigator.storage?.persist?.().catch(() => {});
  } catch { /* best effort */ }
}

async function adapterAvailable() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) return false;
  try {
    return (await navigator.gpu.requestAdapter()) != null;
  } catch {
    return false;
  }
}

/**
 * @param {object} o
 * @param {HTMLElement} o.mount
 * @param {{modelId:string, runtime?:string, dtype?:string, revision?:string, sizeMB?:number, requiresWebGPU?:boolean}} o.model
 * @param {{load:Function, pause:Function, resume:Function}} o.engine  the worker-backed engine
 * @param {string[]} [o.resumableUrls]  the big-file HF URLs (for Discard-partials)
 * @param {(instance:any)=>void} [o.onReady]
 * @param {(err:any)=>void} [o.onError]
 * @param {(instance:any, reason?:string)=>Promise<void>|void} [o.dispose]
 * @param {()=>void} [o.onDispose]
 */
export function createResumableLoader(
  { mount, model, engine, resumableUrls = [], onReady, onError, dispose, onDispose },
) {
  // Match lib/model-loader.js: preserve the historical three-part key for unpinned families, and
  // append `::${model.revision}` only when an explicit revision is pinned.
  const baseKey = `${model.runtime || "transformers.js"}::${model.modelId}::${
    model.dtype || "default"
  }`;
  const key = model.revision ? `${baseKey}::${model.revision}` : baseKey;
  // The reusable <model-download-status> element is the presentation/control boundary; this loader stays
  // the orchestration (reducer + prefetch + cache). PaliGemma is genuinely resumable → can-pause.
  const ui = document.createElement("model-download-status");
  if (model.sizeMB) ui.setAttribute("size-mb", String(model.sizeMB));
  ui.setAttribute("can-pause", "");
  const memory = document.createElement("model-memory-diagnostics");
  mount.replaceChildren(ui, memory);
  let tracker = createDownloadTracker();
  let instance = null;
  let paused = false;
  let updateInfo = null;

  let loadingActive = false;
  let controlMode = "";

  const feed = (evt) => {
    const snap = tracker.ingest(evt);
    ui.update(snap);
    if (!loadingActive) return;
    // Offer Pause ONLY while the resumable prefetch is actually transferring. Once we reach
    // verifying/initialising (from_pretrained building the model — NOT abortable in 3.7.5), don't show
    // a Pause that would silently no-op; show an honest disabled state instead.
    if (paused) applyControls("paused");
    else if (snap.phase === "verifying" || snap.phase === "initialising") {
      applyControls("preparing");
    } else if (snap.phase === "downloading" || snap.phase === "discovering") {
      applyControls("download");
    }
  };

  function applyControls(mode) {
    if (mode === controlMode) return; // only on transition (no per-event flicker)
    controlMode = mode;
    if (mode === "paused") {
      ui.setActions([
        {
          label: "Resume download",
          onClick: () => {
            paused = false;
            controlMode = "";
            applyControls("download");
            engine.resume(); // continues from persisted partials — a genuine resume
          },
        },
        { label: "Discard partial downloads", className: "secondary", onClick: discardPartials },
      ]);
    } else if (mode === "download") {
      ui.setActions([{
        label: "Pause download",
        className: "secondary",
        onClick: () => engine.pause(),
      }]);
    } else if (mode === "preparing") {
      // Downloads done; the model is building. Pause can't help here — say so honestly.
      ui.setActions([{
        label: "Preparing the model — can't pause",
        className: "secondary",
        disabled: true,
      }]);
    }
  }

  async function disposeCurrent(reason = "Model disposed") {
    if (!instance) return;
    const current = instance;
    try {
      if (dispose) await dispose(current, reason);
    } finally {
      instance = null;
      try {
        onDispose?.();
      } catch { /* route teardown cannot wedge loader lifecycle */ }
    }
  }

  function readyControls() {
    async function clearCachedModel() {
      ui.setActions([]);
      ui.setStorageMessage("Releasing memory before clearing cached files…");
      try {
        await disposeCurrent("Cached model cleared");
        ui.setStorageMessage("Clearing this model's cached files…");
        await settleWithin(
          clearModelCache(model.modelId, key),
          5000,
          "Clear model cache",
        );
        await discardPartials(true);
        instance = null;
        updateInfo = null;
        if (isCrossOriginStorageSupported()) {
          ui.setStorageMessage(
            "Cleared origin-local index. Shared Cross-Origin Storage files remain managed in browser or extension settings.",
          );
        }
        start(); // back to the Download state, honestly
      } catch (err) {
        feed({ status: "error", message: "The browser did not finish clearing the cached model." });
        ui.setStorageMessage(String(err?.message || err));
        ui.setActions([{
          label: "Retry clear",
          className: "secondary",
          onClick: clearCachedModel,
        }]);
      }
    }
    async function releaseModel() {
      if (!instance || !dispose) return;
      ui.setActions([]);
      ui.setStorageMessage("Releasing from memory…");
      try {
        await disposeCurrent("Model released from memory");
      } catch (err) {
        ui.setStorageMessage(`Release reported an error: ${String(err?.message || err)}`);
      }
      ui.setStorageMessage("Model released from memory. Its files stay cached on your device.");
      ui.setActions([
        { label: "Load model into memory", onClick: () => beginLoad("init") },
        { label: "Clear cached model", className: "secondary", onClick: clearCachedModel },
      ]);
    }
    const controls = [];
    if (dispose) {
      controls.push({
        label: "Release from memory",
        className: "secondary",
        onClick: releaseModel,
      });
    }
    controls.push({
      label: "Clear cached model",
      className: "secondary",
      onClick: clearCachedModel,
    });
    if (updateInfo) {
      async function updateModel() {
        ui.setActions([]);
        ui.setStorageMessage("Releasing memory before updating…");
        try {
          await disposeCurrent("Model update requested");
          ui.setStorageMessage("Clearing the older cached version…");
          await settleWithin(
            clearModelCache(model.modelId, key),
            5000,
            "Clear older model version",
          );
          updateInfo = null;
          await beginLoad("download");
        } catch (err) {
          feed({
            status: "error",
            message: "The browser did not finish clearing the older model version.",
          });
          ui.setStorageMessage(String(err?.message || err));
          ui.setActions([{ label: "Retry update", className: "secondary", onClick: updateModel }]);
        }
      }
      controls.push({ label: "Update model", className: "secondary", onClick: updateModel });
    }
    ui.setActions(controls);
  }

  function discoverUpdate(info) {
    if (model.revision || !info?.record) return;
    void checkModelUpdate({ modelId: model.modelId, record: info.record }).then((available) => {
      if (!available) return;
      updateInfo = available;
      ui.setStorageMessage(
        "Update available. Keep using this cached model or update when convenient.",
      );
      if (instance) readyControls();
    });
  }

  async function discardPartials(silent) {
    try {
      const { clearPartial } = await import("./model-download.js");
      for (const u of resumableUrls) await clearPartial(u);
      if (!silent) {
        ui.setStorageMessage("Partial downloads discarded. A fresh download will start over.");
      }
    } catch { /* best effort */ }
  }

  async function beginLoad(kind) {
    paused = false;
    loadingActive = true;
    controlMode = "";
    if (kind === "download") requestPersistentStorage();
    tracker = createDownloadTracker();
    feed({ status: "phase", phase: kind === "download" ? "downloading" : "checking" });
    applyControls("download");
    try {
      // No automatic lifecycle memory capture here either: the native API answers only after a GC pass
      // (measured ~19s idle, ~60s with a model resident; web-ai-showcase-cgr), so this await could only
      // ever resolve by timeout — a guaranteed 1s stall on every load. Measurement is the visitor click.
      await engine.load({
        onEvent: feed,
        onPaused: () => {
          paused = true;
          applyControls("paused");
        },
      });
      loadingActive = false;
      controlMode = "";
      feed({ status: "ready" });
      instance = engine;
      readyControls();
      onReady?.(engine);
      requestPersistentStorage();
      void settleWithin(
        recordValidated({
          key,
          modelId: model.modelId,
          runtime: model.runtime,
          dtype: model.dtype,
          revision: model.revision,
        }),
        5000,
        "Model validation record",
      ).catch(() => {
        ui.setStorageMessage(
          "Model ready, but the browser did not save the local-cache validation record.",
        );
      });
      // (Model-ready memory capture removed with the rest of the automatic sampling.)
    } catch (err) {
      loadingActive = false;
      controlMode = "";
      await disposeCurrent("Model load failed");
      feed({ status: "error", message: String(err?.message || err) });
      onError?.(err);
      ui.setActions([{ label: "Retry", className: "secondary", onClick: () => beginLoad(kind) }]);
    }
  }

  async function start() {
    // Capability gate — honest, never fake output.
    if (model.requiresWebGPU) {
      let available;
      try {
        available = await settleWithin(
          adapterAvailable(),
          5000,
          "WebGPU availability check",
        );
      } catch (err) {
        feed({ status: "error", message: "The WebGPU capability check took too long." });
        ui.setStorageMessage(String(err?.message || err));
        ui.setActions([{
          label: "Retry capability check",
          className: "secondary",
          onClick: start,
        }]);
        return;
      }
      if (!available) {
        feed({ status: "error", message: "This model needs WebGPU (no GPU adapter here)." });
        ui.setStorageMessage("Enable WebGPU (chrome://gpu) or use a WebGPU-capable browser.");
        onError?.(new Error("needs-webgpu"));
        return;
      }
    }
    void ui.showStorage();
    let info;
    try {
      info = await settleWithin(
        inspectModel({ key, timeoutMs: 300 }),
        450,
        "Local model availability check",
      );
    } catch (err) {
      feed({ status: "error", message: "The local model check could not finish." });
      ui.setStorageMessage(
        `${String(err?.message || err)} You can retry or continue without waiting.`,
      );
      ui.setActions([
        { label: "Retry local check", className: "secondary", onClick: start },
        {
          label: `Continue${model.sizeMB ? ` (may download ~${model.sizeMB} MB)` : ""}`,
          onClick: () => beginLoad("download"),
        },
      ]);
      return;
    }
    switch (info.state) {
      case "current":
        // Valid local copy → AUTO-initialise now. Remote revision discovery runs separately and can
        // only add an optional Update action; it never delays local use.
        discoverUpdate(info);
        beginLoad("init");
        break;
      case "partial": {
        // Some cached assets were evicted — prompt the user explicitly instead of silently
        // re-downloading multi-GB model weights.
        const missingCount = info.missing?.length ?? 0;
        ui.setStorageMessage(
          `${missingCount} cached model file(s) were evicted by the browser. Re-download to restore the model.`,
        );
        ui.setActions([
          {
            label: "Re-download missing assets",
            onClick: () => beginLoad("download"),
          },
          {
            label: "Discard partial downloads",
            className: "secondary",
            onClick: () => discardPartials(false),
          },
        ]);
        break;
      }
      case "absent":
      default:
        ui.setActions([{
          label: `Download model${model.sizeMB ? " (~" + model.sizeMB + " MB)" : ""}`,
          onClick: () => beginLoad("download"),
        }]);
        break;
    }
  }

  start().catch((err) => {
    feed({ status: "error", message: String(err?.message || err) });
    onError?.(err);
    ui.setActions([{ label: "Retry local check", className: "secondary", onClick: start }]);
  });
  return {
    get instance() {
      return instance;
    },
    refresh: start,
  };
}

// Match lib/model-loader.js: register the service worker so resumable-loader routes get the same
// offline app-shell + verified CDN runtime cache.
if (typeof navigator !== "undefined" && "serviceWorker" in navigator) {
  navigator.serviceWorker.register("/web-ai-showcase/sw.js").catch(() => {});
}

// This IS the shared auto-init loader architecture (it reuses lib/model-cache.js's inspect/auto-init),
// just the multi-file resumable variant. Export under the canonical name too so pages read as using the
// shared `createModelLoader` auto-init loader (not a hand-rolled Load button).
export { createResumableLoader as createModelLoader };
