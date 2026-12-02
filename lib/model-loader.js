// Shared, accessible model-loading UX. THE single adoption point for every model page.
//
// Behaviour (Paul's mandate): a valid CURRENT on-device model initialises AUTOMATICALLY — returning
// users never click "Load" for an already-local current version. We only surface:
//   • Download  — model is absent locally (loading would transfer assets)
//   • Re-download — some cached assets were evicted (partial)
//   • Update    — a newer model revision exists than the validated cached one (the cached one still
//                 auto-inits and works; Update is optional)
// plus an honest capability fallback (needs-WebGPU / unsupported) and a retry/recovery path on failure.
// Never falls back to fake output. Status is announced via role="status" aria-live; every control is a
// real, labelled, keyboard-operable button.
//
// Usage:
//   import { createModelLoader } from "/lib/model-loader.js";
//   const loader = createModelLoader({
//     mount: document.getElementById("loader"),
//     model: { modelId, runtime, dtype, sizeMB, requiresWebGPU },
//     load: async (onProgress) => (await loadPipeline({task, model:modelId, dtype, onProgress})).pipe,
//     onReady: (instance) => { /* enable controls, keep instance */ },
//     // Optional — opt into genuine memory release. Terminate the worker / dispose the pipeline /
//     // release the ORT session here. When provided, a "Release from memory" control appears once
//     // ready; it drops to a re-initialisable state (assets stay cached — no re-download).
//     dispose: async (instance) => { instance.dispose(); },
//     onDispose: () => { /* disable run controls; onReady re-enables them on reload */ },
//   });

import {
  checkModelUpdate,
  clearModelCache,
  inspectModel,
  recordValidated,
  settleWithin,
  storageEstimate,
} from "./model-cache.js";
import { createDownloadTracker } from "./download-tracker.mjs";
import { transformersAdapter } from "./download-adapters.mjs";
import "./model-download-status.mjs"; // registers <model-download-status>
import "./model-memory-diagnostics.mjs"; // registers <model-memory-diagnostics>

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

const STATE_TEXT = {
  checking: "Checking for a local copy…",
  "check-timeout": "The local model check took too long.",
  initialising: "Initialising the on-device model…",
  ready: "Model ready — running locally on your device.",
  downloading: "Downloading model…",
  "download-required": "This model isn't on your device yet.",
  partial: "Some cached model files were evicted by the browser.",
  update: "A newer version of this model is available.",
  unsupported: "This model can't run on this device/browser.",
  released: "Model released from memory. Its files stay cached on your device.",
  error: "Model initialisation failed.",
};

function formatReadyMeta(model) {
  const parts = [];
  if (model.requiresWebGPU) parts.push("WebGPU");
  else if (model.runtime) parts.push(model.runtime);
  if (model.dtype) parts.push(model.dtype);
  if (Number.isFinite(model.sizeMB) && model.sizeMB > 0) parts.push(`~${model.sizeMB} MB`);
  return parts.join(" · ");
}

function formatCacheDate(iso) {
  if (typeof iso !== "string" || !iso) return "";
  const day = iso.slice(0, 10);
  return /^\d{4}-\d{2}-\d{2}$/.test(day) ? day : "";
}

const LOADER_INTERNAL = Symbol("webai.modelLoaderInternal");
const DEFAULT_PACK_CONCURRENCY = 2;
const PAGE_REGISTRIES = new WeakMap();
let nextLoaderSeq = 0;

/** Format decimal MB cleanly without floating-point noise (e.g. 51.3, 46, 162). */
export function formatPackMB(mb) {
  if (!Number.isFinite(mb) || mb <= 0) return "";
  if (mb >= 100) return String(Math.round(mb));
  const rounded = Math.round(mb * 10) / 10;
  return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(1);
}

/** Run an async worker across items with bounded concurrency, preserving order and isolating errors. */
export async function runWithConcurrency(items, limit, workerFn) {
  const list = [...(items || [])];
  const max = Math.max(1, Math.floor(Number(limit) || 1));
  const results = new Array(list.length);
  let nextIndex = 0;
  async function worker() {
    while (nextIndex < list.length) {
      const idx = nextIndex++;
      try {
        const value = await workerFn(list[idx], idx);
        results[idx] = { status: "fulfilled", value };
      } catch (reason) {
        results[idx] = { status: "rejected", reason };
      }
    }
  }
  const workerCount = Math.min(max, list.length);
  await Promise.all(Array.from({ length: workerCount }, () => worker()));
  return results;
}

function isMountHidden(el) {
  if (!el) return true;
  let cur = el;
  while (cur) {
    if (cur.hidden === true || cur.hasAttribute?.("hidden")) return true;
    cur = cur.parentNode;
  }
  return false;
}

import {
  installCrossOriginCacheBridge,
  isCrossOriginStorageSupported,
} from "./cross-origin-storage.mjs";

installCrossOriginCacheBridge();

function prettifyModelId(modelId) {
  const raw = String(modelId || "model").trim();
  const tail = raw.includes("/") ? raw.slice(raw.lastIndexOf("/") + 1) : raw;
  const cleaned = tail
    .replace(/-(?:ONNX|onnx|web|fp32|fp16|q8|q4f16|q4|int8|uint8)$/i, "")
    .replace(/_/g, " ")
    .trim();
  const text = cleaned || tail || raw;
  return text.length > 34 ? `${text.slice(0, 31).trimEnd()}…` : text;
}

const LOADER_LABEL_CLASSES = new Set([
  "loader-slot-title",
  "mm-loader-label",
  "loader-title",
  "loader-label",
  "stage-title",
]);

function cleanSiblingLabel(raw) {
  let text = String(raw || "").replace(/\s+/g, " ").trim();
  if (!text) return "";
  // Strip leading "Stage 1 · ", "Stage 1 & 3 · ", "1. ", "Step 2 — " prefixes
  text = text
    .replace(/^(?:stage|step)\s+\d+(?:\s*(?:&|and|,|-|\/)\s*\d+)?\s*[·:–—-]\s*/i, "")
    .replace(/^\d+\s*[·.:–—-]\s*/, "")
    .trim();
  // Drop trailing technical metadata parentheticals like "(IS-Net 1024² · 44.3 MB WASM q8)"
  text = text.replace(/\s*\([^)]*(?:MB|MiB|GB|WASM|WebGPU|q8|q4|fp16|fp32|kHz|1024|ONNX)[^)]*\)\s*$/i, "").trim();
  // Drop trailing middle-dot technical suffixes like "· 44.3 MB WASM q8"
  text = text.replace(/\s*[·|]\s*(?:~?\d+(?:\.\d+)?\s*(?:MB|MiB|GB)|WASM|WebGPU|q8|q4|fp16|fp32|ONNX|Apache-2\.0|MIT).*$/i, "").trim();
  // Reject plural workflow section headings
  if (!text || text.length > 44 || /\b(?:initialise|initialize|both|two|three|chained|workflow|models)\b/i.test(text)) {
    return "";
  }
  return text;
}

function getPreviousElementSibling(el) {
  if (!el?.parentNode) return null;
  const kids = el.parentNode.children;
  if (!kids || !kids.length) return null;
  const idx = Array.prototype.indexOf.call(kids, el);
  return idx > 0 ? kids[idx - 1] : null;
}

/** Derive a concise, human-readable stage label for a loader from explicit label, box heading, or modelId. */
export function deriveModelShortLabel(model, mount, explicitLabel) {
  if (typeof explicitLabel === "string" && explicitLabel.trim()) return explicitLabel.trim();
  if (typeof model?.label === "string" && model.label.trim()) return model.label.trim();
  if (typeof model?.name === "string" && model.name.trim()) return model.name.trim();

  const prev = getPreviousElementSibling(mount);
  if (prev) {
    const classTokens = String(prev.className || "").split(/\s+/).filter(Boolean);
    const hasKnownClass = classTokens.some((c) => LOADER_LABEL_CLASSES.has(c));
    const tag = String(prev.tagName || "").toUpperCase();
    const parentTag = String(mount?.parentNode?.tagName || "").toUpperCase();
    const parentLoaderCount = mount?.parentNode?.querySelectorAll?.(".model-loader")?.length ?? 0;
    const isTightBoxHeading =
      parentTag === "DIV" &&
      parentLoaderCount <= 1 &&
      (tag === "H3" || tag === "H4" || tag === "H5" ||
        (tag === "P" && !prev.classList?.contains("muted") && !prev.classList?.contains("status") &&
          !prev.classList?.contains("lede") && !prev.classList?.contains("resource-warning")));
    if (hasKnownClass || isTightBoxHeading) {
      const cleaned = cleanSiblingLabel(prev.textContent);
      if (cleaned) return cleaned;
    }
  }
  return prettifyModelId(model?.modelId);
}

const DISALLOWED_BOX_TAGS = new Set([
  "INPUT",
  "TEXTAREA",
  "SELECT",
  "CANVAS",
  "AUDIO",
  "VIDEO",
  "TABLE",
  "FORM",
  "BUTTON",
  "DETAILS",
  "UL",
  "OL",
  "IMG",
  "SVG",
  "A",
]);

function hasDisallowedDescendants(el) {
  if (!el) return false;
  const tag = String(el.tagName || "").toUpperCase();
  if (DISALLOWED_BOX_TAGS.has(tag)) return true;
  if (el.classList?.contains("resource-warning") || el.classList?.contains("status")) return true;
  const kids = el.children || [];
  for (let i = 0; i < kids.length; i++) {
    if (hasDisallowedDescendants(kids[i])) return true;
  }
  return false;
}

function findDedicatedLoaderBox(mount, allMounts) {
  const box = mount?.parentNode;
  if (!box || String(box.tagName || "").toUpperCase() !== "DIV") return null;
  const kids = [...(box.children || [])];
  if (kids.length === 0 || kids.length > 3) return null;
  for (const other of allMounts) {
    if (other !== mount && (other === box || other?.parentNode === box)) return null;
  }
  for (const child of kids) {
    if (child === mount) continue;
    const tag = String(child.tagName || "").toUpperCase();
    if (!["H2", "H3", "H4", "H5", "H6", "P", "SPAN", "SMALL", "LABEL", "DIV"].includes(tag)) {
      return null;
    }
    if (hasDisallowedDescendants(child)) return null;
    for (const other of allMounts) {
      if (other !== mount && child.querySelector?.(".model-loader") && child !== mount) return null;
    }
  }
  return box;
}

function findSharedLoaderGrid(boxes, ignoreEl = null, mounts = []) {
  // Prefer dedicated per-loader wrapper boxes (.mm-loader-box / .loader-slot), falling back to
  // direct loader mounts when they are the sole children of a shared <div> grid (e.g. .loaders-strip).
  const candidateSets = [];
  if (boxes.length >= 2 && boxes.every(Boolean)) candidateSets.push(boxes);
  if (mounts.length >= 2 && mounts.every(Boolean)) candidateSets.push(mounts);

  for (const items of candidateSets) {
    const unique = new Set(items);
    if (unique.size !== items.length) continue;
    const grid = items[0].parentNode;
    if (!grid || String(grid.tagName || "").toUpperCase() !== "DIV") continue;
    let sameParent = true;
    for (const item of items) {
      if (item.parentNode !== grid) {
        sameParent = false;
        break;
      }
    }
    if (!sameParent) continue;
    const gridKids = [...(grid.children || [])].filter((c) => c !== ignoreEl);
    if (gridKids.length !== items.length) continue;
    if (gridKids.every((child) => unique.has(child))) return grid;
  }
  return null;
}

function sumPositiveSizeMB(snapshots) {
  let sum = 0;
  for (const s of snapshots) {
    if (Number.isFinite(s?.sizeMB) && s.sizeMB > 0) sum += s.sizeMB;
  }
  return sum;
}

/**
 * Compute honest weighted combined workflow progress across all loaders in a pack.
 * Weights by declared `sizeMB` when known, falling back to equal weights. Never fabricates a %
 * when every active loader is indeterminate, never reports 100% while any stage is still busy/queued,
 * and stays honestly indeterminate during maintenance ops (release/clear).
 */
export function computePackProgress(snapshots, { queuedIds = null, batchActive = null } = {}) {
  const list = Array.isArray(snapshots) ? snapshots : [];
  if (list.length === 0) {
    return {
      ratio: 0,
      percent: 0,
      indeterminate: false,
      loadedMB: 0,
      totalMB: 0,
      allSizesKnown: false,
      readyCount: 0,
      total: 0,
    };
  }
  const knownSizes = list
    .map((s) => (Number.isFinite(s.sizeMB) && s.sizeMB > 0 ? s.sizeMB : null))
    .filter((v) => v != null);
  const allSizesKnown = knownSizes.length === list.length;
  const avgKnown = knownSizes.length > 0
    ? knownSizes.reduce((a, b) => a + b, 0) / knownSizes.length
    : 1;
  const weights = list.map((s) =>
    Number.isFinite(s.sizeMB) && s.sizeMB > 0 ? s.sizeMB : avgKnown
  );
  const totalWeight = weights.reduce((a, b) => a + b, 0) || list.length;
  const totalMB = knownSizes.reduce((a, b) => a + b, 0);

  // Release/clear operations are teardown maintenance, not monotonic transfer progress — never flash
  // a stale 99% or misleading partial percentage from already-ready siblings.
  const isTeardownOp =
    batchActive === "release" ||
    batchActive === "clear" ||
    list.some((s) => s.operation === "releasing" || s.operation === "clearing");
  if (isTeardownOp) {
    return {
      ratio: null,
      percent: null,
      indeterminate: true,
      loadedMB: 0,
      totalMB,
      allSizesKnown,
      readyCount: list.filter((s) => s.isReady).length,
      total: list.length,
    };
  }

  let weightedDone = 0;
  let knownLoadedMB = 0;
  let readyCount = 0;
  let busyCount = 0;
  let queuedCount = 0;
  let anyDeterminateActive = false;
  let anyIndeterminateActive = false;

  for (let i = 0; i < list.length; i++) {
    const s = list[i];
    const w = weights[i];
    const hasKnownSize = Number.isFinite(s.sizeMB) && s.sizeMB > 0;
    const isQueued = Boolean(queuedIds?.has?.(s.id));
    if (isQueued) queuedCount++;

    if (s.isReady) {
      readyCount++;
      weightedDone += w;
      if (hasKnownSize) knownLoadedMB += s.sizeMB;
      continue;
    }

    if (s.isBusy) {
      busyCount++;
      // Maintenance sub-phase (clearing older cache before update download starts) has no download ratio.
      if (s.operation === "updating" || s.operation === "releasing" || s.operation === "clearing") {
        anyIndeterminateActive = true;
        continue;
      }
      const prog = s.progress || {};
      let frac = null;
      if (prog.ratio != null && Number.isFinite(prog.ratio)) {
        frac = Math.min(1, Math.max(0, prog.ratio));
        // Prevent early 1 KB metadata file (config.json) from spiking a multi-MB model to 99%
        // before its real weight tensor initiates.
        const hasWeightsFile = Array.isArray(prog.fileNames)
          ? prog.fileNames.some((n) => /\.(?:onnx|onnx_data|bin|safetensors|wasm|tflite|gguf|model)$/i.test(String(n)))
          : true;
        if (
          !prog.runtimeOwned &&
          prog.knownSoFar &&
          !hasWeightsFile &&
          Number.isFinite(s.sizeMB) &&
          s.sizeMB >= 5 &&
          Number.isFinite(prog.totalBytes) &&
          prog.totalBytes > 0 &&
          prog.totalBytes < 512_000
        ) {
          frac = Math.min(0.05, prog.loadedBytes / (s.sizeMB * 1e6));
        }
      } else if (prog.phase === "initialising" && s.operation === "downloading") {
        frac = 0.95;
      }

      if (frac != null) {
        anyDeterminateActive = true;
        weightedDone += w * frac;
        if (hasKnownSize) knownLoadedMB += s.sizeMB * frac;
      } else {
        anyIndeterminateActive = true;
      }
    }
  }

  const allReady = readyCount === list.length;
  const stillWorking = busyCount > 0 || queuedCount > 0 || Boolean(batchActive);

  if (!allReady && readyCount === 0 && !anyDeterminateActive && anyIndeterminateActive) {
    return {
      ratio: null,
      percent: null,
      indeterminate: true,
      loadedMB: 0,
      totalMB,
      allSizesKnown,
      readyCount,
      total: list.length,
    };
  }

  let ratio = totalWeight > 0 ? Math.min(1, Math.max(0, weightedDone / totalWeight)) : 0;
  if (stillWorking && !allReady && ratio >= 1) ratio = 0.99;
  const percent = allReady ? 100 : Math.min(stillWorking ? 99 : 100, Math.round(ratio * 100));
  const loadedMB = allSizesKnown && totalMB > 0
    ? Math.min(stillWorking && !allReady ? totalMB * 0.99 : totalMB, knownLoadedMB)
    : 0;

  return {
    ratio,
    percent,
    indeterminate: false,
    loadedMB,
    totalMB,
    allSizesKnown,
    readyCount,
    total: list.length,
  };
}

/**
 * Pure Workflow Pack state reducer — computes pack state, primary CTA, status summary, stage chips,
 * weighted progress, and which individual loader cards must be auto-revealed.
 */
export function derivePackState(snapshots, { batchActive = null, queuedIds = null, title = "" } = {}) {
  const list = Array.isArray(snapshots) ? snapshots : [];
  const total = list.length;
  const queued = queuedIds instanceof Set ? queuedIds : new Set();

  let checkingCount = 0;
  let busyCount = 0;
  let readyCount = 0;
  let downloadCount = 0;
  let partialCount = 0;
  let releasedCount = 0;
  let errorCount = 0;
  let unsupportedCount = 0;
  let updateCount = 0;
  let canDisposeAny = false;
  let canReleaseNow = false;
  let hasCachedAny = false;

  const downloadIndices = [];
  const releasedIndices = [];
  const actionableIndices = [];
  const errorIndices = [];
  const updateIndices = [];
  const revealIndices = new Set();

  const chips = list.map((s, index) => {
    const isQueued = queued.has(s.id) && !s.isBusy && !s.isReady;
    const isInitialChecking = s.state === "checking" && (s.operation === "checking" || !s.operation);

    if (s.canDispose) canDisposeAny = true;
    if (s.canDispose && s.isReady) canReleaseNow = true;
    if (s.isReady || s.isReleased || s.state === "partial" || s.hasUpdate) hasCachedAny = true;

    if (isInitialChecking) checkingCount++;
    if (s.isBusy) busyCount++;
    if (s.isReady) readyCount++;
    if (s.state === "download-required" || s.state === "partial") {
      downloadCount++;
      downloadIndices.push(index);
      actionableIndices.push(index);
    }
    if (s.state === "partial") partialCount++;
    if (s.state === "released") {
      releasedCount++;
      releasedIndices.push(index);
      actionableIndices.push(index);
    }
    if (s.isError) {
      errorCount++;
      errorIndices.push(index);
      revealIndices.add(index);
    }
    if (s.isUnsupported) {
      unsupportedCount++;
      revealIndices.add(index);
    }
    if (s.isReady && s.hasUpdate) {
      updateCount++;
      updateIndices.push(index);
    }

    let badgeText = "";
    let tone = "muted";
    let chipState = s.state;

    if (isQueued) {
      chipState = "queued";
      badgeText = "Queued";
      tone = "muted";
    } else if (isInitialChecking) {
      badgeText = "Checking…";
      tone = "muted";
    } else if (s.operation === "releasing") {
      badgeText = "Releasing…";
      tone = "muted";
    } else if (s.operation === "clearing") {
      badgeText = "Clearing…";
      tone = "muted";
    } else if (s.operation === "updating") {
      badgeText = "Updating…";
      tone = "accent";
    } else if (s.state === "downloading") {
      const r = s.progress?.ratio;
      badgeText = r != null && Number.isFinite(r) ? `${Math.min(99, Math.round(r * 100))}%` : "Downloading…";
      tone = "accent";
    } else if (s.state === "initialising") {
      badgeText = "Loading…";
      tone = "accent";
    } else if (s.isReady && s.hasUpdate) {
      badgeText = "↑ Update";
      tone = "warn";
    } else if (s.isReady) {
      badgeText = "✓ Ready";
      tone = "good";
    } else if (s.state === "released") {
      badgeText = "✓ Cached";
      tone = "good";
    } else if (s.state === "partial") {
      badgeText = "⚠ Partial";
      tone = "warn";
    } else if (s.state === "download-required") {
      const mbStr = formatPackMB(s.sizeMB);
      badgeText = mbStr ? `↓ ${mbStr} MB` : "↓ Download";
      tone = "accent";
    } else if (s.isError) {
      badgeText = "✗ Failed";
      tone = "bad";
    } else if (s.isUnsupported) {
      badgeText = "⚠ Unsupported";
      tone = "bad";
    } else {
      badgeText = s.state;
      tone = "muted";
    }

    return {
      index,
      id: s.id,
      numLabel: `${index + 1}.`,
      name: s.label || prettifyModelId(s.model?.modelId),
      state: chipState,
      badgeText,
      tone,
    };
  });

  const totalSizeMB = sumPositiveSizeMB(list);
  const remainingDownloadMB = sumPositiveSizeMB(downloadIndices.map((i) => list[i]));
  const progress = computePackProgress(list, { queuedIds: queued, batchActive });

  let state = "actionable";
  let primaryAction = null;
  let statusText = "";
  let metaText = "";
  let activeStageText = "";

  const isBatchBusy = Boolean(batchActive) || busyCount > 0;

  if (checkingCount > 0 && !isBatchBusy) {
    state = "checking";
    statusText = `Checking ${total} workflow models in local cache…`;
  } else if (isBatchBusy) {
    state = "busy";
    const anyReleasing = batchActive === "release" || list.some((s) => s.operation === "releasing");
    const anyClearing = batchActive === "clear" || list.some((s) => s.operation === "clearing");
    const anyUpdating = batchActive === "update" || list.some((s) => s.operation === "updating");
    const isMemoryLoadOnly =
      batchActive === "load" ||
      (!anyReleasing && !anyClearing && !anyUpdating &&
        list.some((s) => s.operation === "initialising") &&
        !list.some((s) => s.operation === "downloading"));

    if (anyReleasing) {
      statusText = "Releasing workflow models from memory…";
    } else if (anyClearing) {
      statusText = "Clearing cached workflow models…";
    } else if (anyUpdating) {
      statusText = `Updating workflow · ${readyCount} of ${total} ready${
        progress.percent != null ? ` · ${progress.percent}%` : ""
      }`;
    } else if (isMemoryLoadOnly) {
      statusText = `Loading workflow into memory · ${readyCount} of ${total} ready${
        progress.percent != null ? ` · ${progress.percent}%` : ""
      }`;
    } else {
      const pctPart = progress.percent != null ? ` · ${progress.percent}%` : "";
      const mbPart =
        progress.allSizesKnown && progress.totalMB > 0 && progress.percent != null
          ? ` · ~${formatPackMB(progress.loadedMB) || "0"} / ${formatPackMB(progress.totalMB)} MB`
          : "";
      statusText = `Downloading workflow · ${readyCount} of ${total} ready${pctPart}${mbPart}`;
    }

    const activeBits = [];
    const queuedBits = [];
    for (const c of chips) {
      const snap = list[c.index];
      if (snap.isBusy) {
        const opLabel = snap.operation === "initialising" ? "initialising" : snap.operation || snap.state;
        activeBits.push(`${c.numLabel} ${c.name} (${c.badgeText !== opLabel ? c.badgeText : opLabel})`);
      } else if (c.state === "queued") {
        queuedBits.push(`${c.numLabel} ${c.name}`);
      }
    }
    const lineParts = [];
    if (activeBits.length) lineParts.push(`Active: ${activeBits.join(" · ")}`);
    if (queuedBits.length) lineParts.push(`Queued: ${queuedBits.join(", ")}`);
    activeStageText = lineParts.join(" · ");
  } else if (errorCount > 0) {
    state = "partial-error";
    const extra = unsupportedCount > 0 ? ` · ${unsupportedCount} unsupported` : "";
    statusText = `${readyCount} of ${total} ready · ${errorCount} failed${extra}`;
    primaryAction = {
      kind: "retry",
      label: `Retry failed (${errorCount})`,
      targetIndices: errorIndices,
    };
  } else if (unsupportedCount > 0) {
    state = "unsupported";
    statusText = readyCount > 0
      ? `${readyCount} of ${total} ready · ${unsupportedCount} unsupported on this device`
      : `${unsupportedCount} of ${total} workflow model${unsupportedCount === 1 ? "" : "s"} unsupported on this device`;
    if (actionableIndices.length > 0) {
      if (downloadCount === 0 && releasedCount > 0) {
        primaryAction = {
          kind: "load",
          label: "Load all into memory (0 B)",
          targetIndices: releasedIndices,
        };
      } else {
        const mbStr = formatPackMB(remainingDownloadMB);
        primaryAction = {
          kind: "download",
          label: `Download remaining (${downloadCount} of ${total}${mbStr ? ` · ~${mbStr} MB` : ""})`,
          targetIndices: actionableIndices,
        };
      }
    }
  } else if (readyCount === total && total > 0) {
    state = "ready";
    const mbStr = formatPackMB(totalSizeMB);
    statusText = `✓ All ${total} workflow models ready`;
    metaText = mbStr ? `~${mbStr} MB cached` : "";
    if (updateCount > 0) {
      primaryAction = {
        kind: "update",
        label: `Update all (${updateCount})`,
        targetIndices: updateIndices,
      };
    }
  } else {
    state = "actionable";
    if (downloadCount === 0 && releasedCount > 0) {
      statusText = readyCount > 0
        ? `${readyCount} of ${total} ready · ${releasedCount} cached on device`
        : `${total} workflow models cached on device`;
      primaryAction = {
        kind: "load",
        label: "Load all into memory (0 B)",
        targetIndices: releasedIndices,
      };
    } else if (downloadCount === total) {
      const mbStr = formatPackMB(remainingDownloadMB);
      statusText = partialCount > 0
        ? `${total} workflow models · ${partialCount} need re-download`
        : `${total} workflow models${mbStr ? ` · ~${mbStr} MB total` : ""}`;
      primaryAction = {
        kind: "download",
        label: `Download all (${total} models${mbStr ? ` · ~${mbStr} MB` : ""})`,
        targetIndices: actionableIndices,
      };
    } else {
      const mbStr = formatPackMB(remainingDownloadMB);
      const cachedOrReady = readyCount + releasedCount;
      statusText = readyCount > 0
        ? `${readyCount} of ${total} ready · ${downloadCount} to download`
        : `${cachedOrReady} of ${total} cached · ${downloadCount} to download`;
      primaryAction = {
        kind: "download",
        label: `Download remaining (${downloadCount} of ${total}${mbStr ? ` · ~${mbStr} MB` : ""})`,
        targetIndices: actionableIndices,
      };
    }
  }

  return {
    state,
    total,
    readyCount,
    busyCount,
    checkingCount,
    errorCount,
    unsupportedCount,
    downloadCount,
    releasedCount,
    updateCount,
    canDisposeAny,
    canReleaseNow,
    hasCachedAny,
    totalSizeMB,
    remainingDownloadMB,
    primaryAction,
    statusText,
    metaText,
    activeStageText,
    progress,
    chips,
    revealIndices,
  };
}

function getPageRegistry(doc) {
  if (!doc) return null;
  let reg = PAGE_REGISTRIES.get(doc);
  if (!reg) {
    reg = { entries: [], scheduled: false, autoPack: null };
    PAGE_REGISTRIES.set(doc, reg);
  }
  return reg;
}

function scheduleAutoPackCheck(doc) {
  const reg = getPageRegistry(doc);
  if (!reg || reg.scheduled) return;
  reg.scheduled = true;
  queueMicrotask(() => {
    reg.scheduled = false;
    // Prune loaders whose mount elements have been removed from the document (e.g. sequential
    // single-loader harnesses like scripts/validate-central-loader.mjs).
    reg.entries = reg.entries.filter((entry) => {
      const internal = entry[LOADER_INTERNAL];
      return Boolean(internal?.mount?.isConnected);
    });

    const eligible = reg.entries.filter((entry) => {
      const internal = entry[LOADER_INTERNAL];
      return (
        internal &&
        internal.group !== false &&
        !internal.packOwner &&
        internal.mount?.isConnected &&
        internal.mount?.parentNode &&
        !isMountHidden(internal.mount)
      );
    });

    if (reg.autoPack && !reg.autoPack.destroyed) {
      for (const entry of eligible) {
        reg.autoPack._addLoader(entry);
      }
      return;
    }

    if (eligible.length < 2) return;

    const explicitMount = doc.querySelector?.("[data-model-pack]") || null;
    reg.autoPack = createModelPack({
      mount: explicitMount || undefined,
      loaders: eligible,
      _isAuto: true,
    });
  });
}

/**
 * Mount a unified Workflow Model Pack Bar orchestrating 2+ createModelLoader() instances with
 * one-click bounded-concurrency download/load/update/retry, weighted progress, sleek ready bar,
 * Release all, Clear all cached models, and progressive disclosure of individual loader cards.
 */
export function createModelPack({
  mount = null,
  loaders = [],
  title = "",
  description = "",
  concurrency = DEFAULT_PACK_CONCURRENCY,
  tuckIndividual = true,
  _isAuto = false,
} = {}) {
  const doc = mount?.ownerDocument ||
    loaders[0]?.[LOADER_INTERNAL]?.mount?.ownerDocument ||
    (typeof document !== "undefined" ? document : null);
  if (!doc) {
    throw new Error("createModelPack requires a document environment or mounted loaders.");
  }

  const bar = doc.createElement("section");
  bar.className = "model-pack-bar panel";
  bar.setAttribute("aria-label", title || "Workflow models");
  bar.dataset.packState = "checking";

  const headEl = doc.createElement("div");
  headEl.className = "model-pack-head";

  const summaryEl = doc.createElement("div");
  summaryEl.className = "model-pack-summary";

  const titleEl = doc.createElement("p");
  titleEl.className = "model-pack-title";
  titleEl.hidden = !title;
  titleEl.textContent = title || "";

  const statusRowEl = doc.createElement("div");
  statusRowEl.className = "model-pack-status-row";

  const statusEl = doc.createElement("p");
  statusEl.className = "status model-pack-status";

  // Dedicated calm polite live region: announces meaningful pack state/stage transitions without
  // flooding screen readers on every per-chunk percentage/MB tick.
  const srStatusEl = doc.createElement("span");
  srStatusEl.className = "model-pack-sr";
  srStatusEl.setAttribute("role", "status");
  srStatusEl.setAttribute("aria-live", "polite");

  const metaEl = doc.createElement("span");
  metaEl.className = "model-pack-meta";
  metaEl.hidden = true;

  statusRowEl.append(statusEl, metaEl, srStatusEl);

  const descEl = doc.createElement("p");
  descEl.className = "muted model-pack-desc";
  descEl.hidden = !description;
  descEl.textContent = description || "";

  summaryEl.append(titleEl, statusRowEl, descEl);

  const actionsEl = doc.createElement("div");
  actionsEl.className = "model-pack-actions";

  const primaryBtn = doc.createElement("button");
  primaryBtn.type = "button";
  primaryBtn.className = "model-pack-primary";
  primaryBtn.hidden = true;

  const releaseBtn = doc.createElement("button");
  releaseBtn.type = "button";
  releaseBtn.className = "secondary model-pack-release";
  releaseBtn.textContent = "Release all";
  releaseBtn.hidden = true;

  const toggleBtn = doc.createElement("button");
  toggleBtn.type = "button";
  toggleBtn.className = "secondary model-pack-toggle";
  toggleBtn.setAttribute("aria-expanded", "false");

  actionsEl.append(primaryBtn, releaseBtn, toggleBtn);
  headEl.append(summaryEl, actionsEl);

  const progressWrapEl = doc.createElement("div");
  progressWrapEl.className = "model-pack-progress-wrap";
  progressWrapEl.hidden = true;

  const progressRowEl = doc.createElement("div");
  progressRowEl.className = "model-pack-progress-row";

  const progressEl = doc.createElement("progress");
  progressEl.className = "model-pack-progress";
  progressEl.setAttribute("max", "100");
  progressEl.setAttribute("aria-label", "Combined workflow model download progress");

  const pctEl = doc.createElement("span");
  pctEl.className = "model-pack-pct";

  progressRowEl.append(progressEl, pctEl);

  const activeStageEl = doc.createElement("p");
  activeStageEl.className = "muted model-pack-active-stage";
  activeStageEl.hidden = true;

  progressWrapEl.append(progressRowEl, activeStageEl);

  const stagesEl = doc.createElement("ol");
  stagesEl.className = "model-pack-stages";
  stagesEl.setAttribute("aria-label", "Workflow model stages");
  stagesEl.hidden = true;

  const drawerEl = doc.createElement("div");
  drawerEl.className = "model-pack-drawer";
  drawerEl.hidden = true;

  const drawerBarEl = doc.createElement("div");
  drawerBarEl.className = "model-pack-drawer-bar";

  const drawerNoteEl = doc.createElement("span");
  drawerNoteEl.className = "muted model-pack-drawer-note";
  drawerNoteEl.textContent = "Individual stage controls are shown below.";

  const drawerActionsEl = doc.createElement("div");
  drawerActionsEl.className = "model-pack-drawer-actions";

  const clearAllBtn = doc.createElement("button");
  clearAllBtn.type = "button";
  clearAllBtn.className = "secondary model-pack-clear";
  clearAllBtn.textContent = "Clear all cached models";

  const confirmWrapEl = doc.createElement("div");
  confirmWrapEl.className = "model-pack-clear-confirm";
  confirmWrapEl.hidden = true;

  const confirmTextEl = doc.createElement("span");
  confirmTextEl.className = "model-pack-confirm-text";

  const confirmYesBtn = doc.createElement("button");
  confirmYesBtn.type = "button";
  confirmYesBtn.className = "secondary model-pack-confirm-yes";
  confirmYesBtn.textContent = "Confirm clear all";

  const confirmNoBtn = doc.createElement("button");
  confirmNoBtn.type = "button";
  confirmNoBtn.className = "secondary model-pack-confirm-no";
  confirmNoBtn.textContent = "Cancel";

  confirmWrapEl.append(confirmTextEl, confirmYesBtn, confirmNoBtn);
  drawerActionsEl.append(clearAllBtn, confirmWrapEl);
  drawerBarEl.append(drawerNoteEl, drawerActionsEl);

  const memoryEl = doc.createElement("model-memory-diagnostics");
  memoryEl.className = "model-pack-memory";

  drawerEl.append(drawerBarEl, memoryEl);
  bar.append(headEl, progressWrapEl, stagesEl, drawerEl);

  const memberList = [];
  const memberSet = new Set();
  const unsubscribers = new Map();
  const listeners = new Set();

  let loaderBoxes = [];
  let sharedGrid = null;
  let individualExpanded = !tuckIndividual;
  let clearConfirmOpen = false;
  let batchActive = null;
  let batchPromise = null;
  const queuedIds = new Set();
  let lastPackState = null;
  let lastAnnouncement = "";
  let lastSnapshot = null;
  let destroyed = false;

  function isActionValidForBatch(batchKind, actionKind) {
    if (!actionKind) return false;
    switch (batchKind) {
      case "load":
        return actionKind === "load";
      case "update":
        return actionKind === "update";
      case "retry":
        return actionKind === "retry";
      case "download":
        return actionKind === "download" || actionKind === "load";
      default:
        return false;
    }
  }

  function deriveAnnouncement(snap) {
    if (snap.state === "busy") {
      const anyReleasing = batchActive === "release" || snap.loaders.some((s) => s.operation === "releasing");
      const anyClearing = batchActive === "clear" || snap.loaders.some((s) => s.operation === "clearing");
      const anyUpdating = batchActive === "update" || snap.loaders.some((s) => s.operation === "updating");
      const isLoadOnly = batchActive === "load" ||
        (!anyReleasing && !anyClearing && !anyUpdating &&
          snap.loaders.some((s) => s.operation === "initialising") &&
          !snap.loaders.some((s) => s.operation === "downloading"));
      if (anyReleasing) return "Releasing workflow models from memory.";
      if (anyClearing) return "Clearing cached workflow models.";
      if (anyUpdating) return `Updating workflow models: ${snap.readyCount} of ${snap.total} ready.`;
      if (isLoadOnly) return `Loading workflow into memory: ${snap.readyCount} of ${snap.total} ready.`;
      return `Downloading workflow: ${snap.readyCount} of ${snap.total} ready.`;
    }
    return snap.statusText;
  }

  const packController = {
    el: bar,
    isAuto: Boolean(_isAuto),
    get destroyed() {
      return destroyed;
    },
    getSnapshot() {
      return lastSnapshot || computeCurrentSnapshot();
    },
    triggerPrimaryAction,
    releaseAll,
    clearAllCaches,
    setExpanded(expanded) {
      individualExpanded = Boolean(expanded);
      if (!individualExpanded) clearConfirmOpen = false;
      render();
    },
    subscribe(fn) {
      if (typeof fn !== "function") return () => {};
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    destroy,
    _addLoader: attachLoader,
    _removeLoader: detachLoader,
  };

  function recomputeLayoutTargets() {
    for (const oldBox of loaderBoxes) {
      if (oldBox) oldBox.removeAttribute("data-pack-box-tucked");
    }
    if (sharedGrid) sharedGrid.removeAttribute("data-pack-grid-tucked");
    const mounts = memberList.map((l) => l[LOADER_INTERNAL]?.mount || l.getSnapshot?.().mount || null);
    const validMounts = mounts.filter(Boolean);
    loaderBoxes = mounts.map((m) => (m ? findDedicatedLoaderBox(m, validMounts) : null));
    sharedGrid = findSharedLoaderGrid(loaderBoxes, bar, validMounts);
  }

  function clearTuckAttrsForLoader(loader, box) {
    const internal = loader[LOADER_INTERNAL];
    const root = internal?.root || loader.getSnapshot?.().root;
    const mnt = internal?.mount || loader.getSnapshot?.().mount;
    if (root) {
      root.removeAttribute("data-pack-tucked");
      root.classList?.remove("model-loader-pack-tucked");
    }
    if (mnt) mnt.removeAttribute("data-pack-mount-tucked");
    if (box) box.removeAttribute("data-pack-box-tucked");
  }

  function syncTuckedVisibility(derived) {
    if (!tuckIndividual) {
      for (let i = 0; i < memberList.length; i++) {
        clearTuckAttrsForLoader(memberList[i], loaderBoxes[i]);
      }
      if (sharedGrid) sharedGrid.removeAttribute("data-pack-grid-tucked");
      return;
    }

    let allTucked = memberList.length > 0;
    for (let i = 0; i < memberList.length; i++) {
      const loader = memberList[i];
      const internal = loader[LOADER_INTERNAL];
      const root = internal?.root || loader.getSnapshot?.().root;
      const mnt = internal?.mount || loader.getSnapshot?.().mount;
      const box = loaderBoxes[i];
      const mustReveal = individualExpanded || derived.revealIndices.has(i);
      const tucked = !mustReveal;
      if (!tucked) allTucked = false;

      if (root) {
        if (tucked) {
          root.setAttribute("data-pack-tucked", "true");
          root.classList?.add("model-loader-pack-tucked");
        } else {
          root.removeAttribute("data-pack-tucked");
          root.classList?.remove("model-loader-pack-tucked");
        }
      }
      if (box) {
        if (tucked) box.setAttribute("data-pack-box-tucked", "true");
        else box.removeAttribute("data-pack-box-tucked");
        if (mnt) mnt.removeAttribute("data-pack-mount-tucked");
      } else if (mnt) {
        const onlyLoader = mnt.children?.length === 1 && mnt.children[0] === root;
        if (tucked && onlyLoader) mnt.setAttribute("data-pack-mount-tucked", "true");
        else mnt.removeAttribute("data-pack-mount-tucked");
      }
    }

    if (sharedGrid) {
      if (allTucked) sharedGrid.setAttribute("data-pack-grid-tucked", "true");
      else sharedGrid.removeAttribute("data-pack-grid-tucked");
    }
  }

  function computeCurrentSnapshot() {
    const loaderSnapshots = memberList.map((l) => l.getSnapshot());
    const derived = derivePackState(loaderSnapshots, {
      batchActive,
      queuedIds,
      title,
    });
    return {
      ...derived,
      expanded: individualExpanded,
      loaders: loaderSnapshots,
    };
  }

  function render() {
    if (destroyed) return;
    const snap = computeCurrentSnapshot();

    // Auto-collapse cleanly upon transitioning INTO ready state (reclaiming 200-450px above the fold),
    // without collapsing if the user opens Models & memory while already ready.
    if (tuckIndividual && lastPackState !== "ready" && snap.state === "ready") {
      individualExpanded = false;
      clearConfirmOpen = false;
      snap.expanded = false;
    }
    lastPackState = snap.state;
    lastSnapshot = snap;

    bar.dataset.packState = snap.state;
    bar.dataset.packUpdates = snap.updateCount > 0 ? "true" : "false";

    statusEl.textContent = snap.statusText;
    statusEl.classList.toggle("ok", snap.state === "ready");
    statusEl.classList.toggle("err", snap.state === "partial-error" || snap.state === "unsupported");

    const announcement = deriveAnnouncement(snap);
    if (announcement !== lastAnnouncement) {
      lastAnnouncement = announcement;
      srStatusEl.textContent = announcement;
    }

    metaEl.textContent = snap.metaText;
    metaEl.hidden = !snap.metaText;

    // Primary CTA button (never shown while checking or busy)
    if (snap.primaryAction && snap.state !== "checking" && snap.state !== "busy") {
      primaryBtn.textContent = snap.primaryAction.label;
      primaryBtn.hidden = false;
      primaryBtn.disabled = false;
      primaryBtn.dataset.actionKind = snap.primaryAction.kind;
    } else {
      primaryBtn.hidden = true;
      primaryBtn.disabled = true;
      primaryBtn.removeAttribute("data-action-kind");
    }

    // Release all button (only shown when ready and at least one loader exposes dispose)
    const showRelease = snap.state === "ready" && snap.canDisposeAny && snap.canReleaseNow;
    releaseBtn.hidden = !showRelease;
    releaseBtn.disabled = !showRelease || Boolean(batchActive);

    // Progressive disclosure toggle button
    toggleBtn.setAttribute("aria-expanded", String(individualExpanded));
    if (snap.state === "ready") {
      toggleBtn.textContent = individualExpanded ? "Hide models & memory ▴" : "Models & memory ▾";
    } else {
      toggleBtn.textContent = individualExpanded
        ? `Hide individual models (${snap.total}) ▴`
        : `Show individual models (${snap.total}) ▾`;
    }

    // Unified weighted progress bar (visible only while busy)
    const showProgress = snap.state === "busy";
    progressWrapEl.hidden = !showProgress;
    if (showProgress) {
      if (snap.progress.indeterminate || snap.progress.percent == null) {
        progressEl.removeAttribute("value");
        pctEl.textContent = "…";
      } else {
        progressEl.setAttribute("value", String(snap.progress.percent));
        progressEl.value = snap.progress.percent;
        pctEl.textContent = `${snap.progress.percent}%`;
      }
      activeStageEl.textContent = snap.activeStageText;
      activeStageEl.hidden = !snap.activeStageText;
    }

    // Stage list: hidden while checking (ultra-compact), hidden during busy download unless expanded
    // (progress bar + active-stage line stay clean and uncluttered), and hidden in 1-line ready bar.
    const showChips =
      snap.state !== "checking" &&
      ((snap.state !== "ready" && snap.state !== "busy") || individualExpanded);
    stagesEl.hidden = !showChips;
    if (showChips) {
      // Reuse existing <li> nodes when count matches to keep progress updates zero-allocation/low-INP
      while (stagesEl.children.length > snap.chips.length) {
        stagesEl.children[stagesEl.children.length - 1].remove();
      }
      for (let i = 0; i < snap.chips.length; i++) {
        const chip = snap.chips[i];
        let li = stagesEl.children[i];
        if (!li) {
          li = doc.createElement("li");
          li.className = "model-pack-chip";
          const numSpan = doc.createElement("span");
          numSpan.className = "model-pack-chip-num";
          const nameSpan = doc.createElement("span");
          nameSpan.className = "model-pack-chip-name";
          const stateSpan = doc.createElement("span");
          stateSpan.className = "model-pack-chip-state";
          li.append(numSpan, nameSpan, stateSpan);
          stagesEl.append(li);
        }
        li.dataset.stageState = chip.state;
        li.dataset.tone = chip.tone;
        li.children[0].textContent = chip.numLabel;
        li.children[1].textContent = chip.name;
        li.children[2].textContent = chip.badgeText;
      }
    }

    // Reset pending cache-clear confirmation whenever the pack becomes busy or checking.
    if (snap.state === "busy" || snap.state === "checking") {
      clearConfirmOpen = false;
    }

    // Expanded drawer (Clear all cached models + <model-memory-diagnostics>)
    drawerEl.hidden = !individualExpanded;
    if (individualExpanded) {
      const canClear =
        snap.hasCachedAny && !batchActive && snap.state !== "checking" && snap.state !== "busy";
      clearAllBtn.hidden = clearConfirmOpen || !canClear;
      clearAllBtn.disabled = !canClear;
      confirmWrapEl.hidden = !clearConfirmOpen || !canClear;
      confirmTextEl.textContent = `Clear cached files for all ${snap.total} models?`;
      confirmYesBtn.disabled = Boolean(batchActive) || !canClear;
      confirmNoBtn.disabled = Boolean(batchActive) || !canClear;
    }

    syncTuckedVisibility(snap);

    for (const fn of [...listeners]) {
      try {
        fn(snap);
      } catch { /* listener errors must not break pack rendering */ }
    }
  }

  function mountBar() {
    if (mount) {
      mount.replaceChildren(bar);
      return;
    }
    const anchor = sharedGrid || loaderBoxes[0] ||
      memberList[0]?.[LOADER_INTERNAL]?.mount ||
      memberList[0]?.getSnapshot?.().mount ||
      null;
    if (anchor?.parentNode) {
      if (bar.parentNode !== anchor.parentNode || bar.nextSibling !== anchor) {
        anchor.parentNode.insertBefore(bar, anchor);
      }
    }
  }

  function attachLoader(loader, { defer = false } = {}) {
    if (destroyed || !loader || memberSet.has(loader)) return;
    const internal = loader[LOADER_INTERNAL];
    // If an explicit pack claims a loader previously held by an auto-pack, cleanly transfer ownership.
    if (internal?.packOwner && internal.packOwner !== packController) {
      if (internal.packOwner.isAuto && !_isAuto) {
        internal.packOwner._removeLoader(loader);
      } else {
        return;
      }
    }
    if (internal) internal.packOwner = packController;
    memberSet.add(loader);
    memberList.push(loader);
    const unsub = loader.subscribe?.(() => render());
    if (typeof unsub === "function") unsubscribers.set(loader, unsub);
    if (!defer) {
      recomputeLayoutTargets();
      mountBar();
      render();
    }
  }

  function detachLoader(loader) {
    if (!memberSet.has(loader)) return;
    const idx = memberList.indexOf(loader);
    const oldBox = idx >= 0 ? loaderBoxes[idx] : null;
    const oldGrid = sharedGrid;
    clearTuckAttrsForLoader(loader, oldBox);
    if (oldGrid) oldGrid.removeAttribute("data-pack-grid-tucked");

    memberSet.delete(loader);
    if (idx >= 0) memberList.splice(idx, 1);
    const unsub = unsubscribers.get(loader);
    if (unsub) {
      unsub();
      unsubscribers.delete(loader);
    }
    const internal = loader[LOADER_INTERNAL];
    if (internal && internal.packOwner === packController) {
      internal.packOwner = null;
    }
    if (_isAuto && memberList.length < 2) {
      destroy();
      return;
    }
    recomputeLayoutTargets();
    render();
  }

  async function triggerPrimaryAction() {
    if (destroyed) return [];
    if (batchPromise || batchActive) return batchPromise || [];
    const snap = computeCurrentSnapshot();
    if (snap.state === "checking" || snap.state === "busy") return [];
    if (!snap.primaryAction || !snap.primaryAction.targetIndices.length) return [];

    const targets = snap.primaryAction.targetIndices.map((i) => memberList[i]).filter(Boolean);
    if (!targets.length) return [];

    const kind = snap.primaryAction.kind;
    batchActive = kind;
    clearConfirmOpen = false;
    queuedIds.clear();
    for (const ldr of targets) {
      const id = ldr.getSnapshot?.().id;
      if (id) queuedIds.add(id);
    }
    render();

    const p = runWithConcurrency(targets, concurrency, async (ldr) => {
      if (destroyed) return null;
      const cur = ldr.getSnapshot?.();
      if (cur?.id) queuedIds.delete(cur.id);
      if (!cur || !isActionValidForBatch(kind, cur.actionKind)) {
        render();
        return null;
      }
      render();
      return await ldr.triggerPrimaryAction();
    }).finally(() => {
      queuedIds.clear();
      batchActive = null;
      batchPromise = null;
      render();
    });
    batchPromise = p;
    return p;
  }

  async function releaseAll() {
    if (destroyed) return [];
    if (batchPromise || batchActive) return batchPromise || [];
    const snap = computeCurrentSnapshot();
    if (snap.state === "checking" || snap.state === "busy") return [];
    const targets = memberList.filter((ldr) => {
      const s = ldr.getSnapshot?.();
      return Boolean(s?.canDispose && s?.isReady);
    });
    if (!targets.length) return [];

    batchActive = "release";
    clearConfirmOpen = false;
    render();

    const p = Promise.allSettled(targets.map((ldr) => ldr.release())).finally(() => {
      batchActive = null;
      batchPromise = null;
      render();
    });
    batchPromise = p;
    return p;
  }

  async function clearAllCaches() {
    if (destroyed) return [];
    if (batchPromise || batchActive) return batchPromise || [];
    const snap = computeCurrentSnapshot();
    if (snap.state === "checking" || snap.state === "busy") return [];
    const targets = memberList.filter((ldr) => !ldr.getSnapshot?.().isUnsupported);
    if (!targets.length) return [];

    batchActive = "clear";
    clearConfirmOpen = false;
    render();

    const p = Promise.allSettled(targets.map((ldr) => ldr.clearCache())).finally(() => {
      batchActive = null;
      batchPromise = null;
      render();
    });
    batchPromise = p;
    return p;
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    for (let i = 0; i < memberList.length; i++) {
      clearTuckAttrsForLoader(memberList[i], loaderBoxes[i]);
      const internal = memberList[i][LOADER_INTERNAL];
      if (internal && internal.packOwner === packController) {
        internal.packOwner = null;
      }
    }
    if (sharedGrid) sharedGrid.removeAttribute("data-pack-grid-tucked");
    for (const unsub of unsubscribers.values()) unsub();
    unsubscribers.clear();
    memberSet.clear();
    memberList.length = 0;
    listeners.clear();
    bar.remove();
    const reg = getPageRegistry(doc);
    if (reg && reg.autoPack === packController) reg.autoPack = null;
  }

  primaryBtn.addEventListener("click", () => {
    void triggerPrimaryAction();
  });
  releaseBtn.addEventListener("click", () => {
    void releaseAll();
  });
  toggleBtn.addEventListener("click", () => {
    individualExpanded = !individualExpanded;
    if (!individualExpanded) clearConfirmOpen = false;
    render();
  });
  clearAllBtn.addEventListener("click", () => {
    clearConfirmOpen = true;
    render();
  });
  confirmNoBtn.addEventListener("click", () => {
    clearConfirmOpen = false;
    render();
  });
  confirmYesBtn.addEventListener("click", () => {
    void clearAllCaches();
  });

  for (const loader of loaders) {
    attachLoader(loader, { defer: true });
  }
  recomputeLayoutTargets();
  mountBar();
  render();

  return packController;
}

export function createModelLoader({
  mount,
  model,
  load,
  onReady,
  onError,
  dispose,
  onDispose,
  label,
  group = true,
}) {
  // Preserve the historical three-part key for mutable/unpinned families so existing validated
  // caches continue to auto-initialise. Only immutable pinned families extend the identity with the
  // revision; treating an absent revision as a literal `main` segment would strand every legacy
  // validation record and incorrectly ask returning users to download again.
  const baseKey = `${model.runtime || "transformers.js"}::${model.modelId}::${
    model.dtype || "default"
  }`;
  const key = model.revision ? `${baseKey}::${model.revision}` : baseKey;
  const idBase = `ldr-${model.modelId.replace(/[^a-z0-9]+/gi, "-")}`;
  const loaderId = `${idBase}-${++nextLoaderSeq}`;
  const resolvedLabel = deriveModelShortLabel(model, mount, label);

  // Construct loader DOM via safe DOM primitives only.
  const root = document.createElement("div");
  root.className = "model-loader panel";
  root.dataset.state = "checking";

  const headEl = document.createElement("div");
  headEl.className = "loader-ready-head";

  const statusEl = document.createElement("p");
  statusEl.className = "status";
  statusEl.setAttribute("role", "status");
  statusEl.setAttribute("aria-live", "polite");
  statusEl.id = `${idBase}-status`;
  statusEl.textContent = STATE_TEXT.checking;

  const metaEl = document.createElement("span");
  metaEl.className = "loader-meta";
  metaEl.hidden = true;
  metaEl.textContent = formatReadyMeta(model);

  headEl.append(statusEl, metaEl);

  const dl = document.createElement("model-download-status"); // the honest multi-file progress panel
  dl.className = "loader-progress";
  if (model.sizeMB) dl.setAttribute("size-mb", String(model.sizeMB));
  dl.hidden = true;

  const actions = document.createElement("div");
  actions.className = "loader-actions";

  const updateEl = document.createElement("p");
  updateEl.className = "status loader-update";
  updateEl.id = `${idBase}-update`;
  updateEl.setAttribute("role", "status");
  updateEl.setAttribute("aria-live", "polite");
  updateEl.hidden = true;

  const detailEl = document.createElement("p");
  detailEl.className = "muted loader-detail";
  detailEl.id = `${idBase}-detail`;

  const memory = document.createElement("model-memory-diagnostics");

  root.append(headEl, dl, actions, updateEl, detailEl, memory);
  mount.replaceChildren(root);

  let instance = null;
  let updateInfo = null;
  let lastInfo = null;
  let detailGeneration = 0;
  let currentState = "checking";
  let currentErrorText = null;
  let operation = "checking";
  let inFlightOp = null;
  let primaryActionFn = null;
  let lastTrackerSnap = null;
  const subscribers = new Set();

  function buildSnapshot() {
    const isMaintenanceOp =
      operation === "releasing" || operation === "clearing" || operation === "updating";
    const agg = isMaintenanceOp ? null : (lastTrackerSnap?.aggregate || null);
    const isBusy =
      operation === "downloading" ||
      operation === "initialising" ||
      operation === "releasing" ||
      operation === "clearing" ||
      operation === "updating";
    const isReady = currentState === "ready" && !isBusy;
    const isError = currentState === "error" || currentState === "check-timeout";
    const isUnsupported = currentState === "unsupported";
    const isReleased = currentState === "released";
    const isChecking = currentState === "checking" && operation === "checking";

    let actionKind = null;
    if (!isBusy && !isChecking && !isUnsupported) {
      if (isError) actionKind = "retry";
      else if (currentState === "download-required" || currentState === "partial") actionKind = "download";
      else if (isReleased) actionKind = "load";
      else if (isReady && updateInfo) actionKind = "update";
    }

    return {
      id: loaderId,
      key,
      label: resolvedLabel,
      model: { ...model },
      state: currentState,
      operation,
      statusText: statusEl.textContent || "",
      errorText: isError || isUnsupported ? (currentErrorText || statusEl.textContent || "") : null,
      sizeMB: Number.isFinite(model.sizeMB) && model.sizeMB > 0 ? model.sizeMB : null,
      canDispose: Boolean(dispose),
      hasUpdate: Boolean(updateInfo),
      updateInfo: updateInfo
        ? { cachedRevision: updateInfo.cachedRevision, remoteRevision: updateInfo.remoteRevision }
        : null,
      actionKind,
      isBusy,
      isChecking,
      isReady,
      isError,
      isUnsupported,
      isReleased,
      needsDownload: currentState === "download-required" || currentState === "partial",
      progress: {
        ratio: isMaintenanceOp ? null : (isReady ? 1 : (agg ? agg.ratio : (isBusy ? null : 0))),
        loadedBytes: agg?.loadedBytes ?? 0,
        totalBytes: agg?.totalBytes ?? null,
        phase: isMaintenanceOp ? operation : (lastTrackerSnap?.phase ?? currentState),
        fileCount: agg?.fileCount ?? 0,
        completeFiles: agg?.complete ?? 0,
        indeterminate: isMaintenanceOp || Boolean(agg?.indeterminate),
        knownSoFar: Boolean(agg?.knownSoFar),
        runtimeOwned: Boolean(agg?.runtimeOwned),
        fileNames: !isMaintenanceOp && Array.isArray(lastTrackerSnap?.files)
          ? lastTrackerSnap.files.map((f) => f.id || f.name)
          : [],
      },
      mount,
      root,
    };
  }

  function emitChange() {
    if (subscribers.size === 0) return;
    const snap = buildSnapshot();
    for (const fn of [...subscribers]) {
      try {
        fn(snap);
      } catch { /* subscriber errors must not break loader lifecycle */ }
    }
  }

  // Route the demo's raw onProgress payload into the download-tracker via the right runtime adapter, then
  // paint the <model-download-status> panel. Shape-discriminated so it works across families without the
  // page changing: {status,…} = Transformers.js / MediaPipe file vocabulary; {progress:0..1} = WebLLM's
  // runtime-owned overall fraction. A fresh tracker + adapters are built per load (see runLoad).
  let tracker = null, tAdapter = null, aggregateStarted = false;
  const feed = (evt) => {
    if (!tracker) return;
    const snap = tracker.ingest(evt);
    lastTrackerSnap = snap;
    dl.update(snap);
    emitChange();
  };
  function newLoadSession() {
    tracker = createDownloadTracker();
    tAdapter = transformersAdapter(feed);
    aggregateStarted = false;
    lastTrackerSnap = null;
    dl.reset();
  }
  const onProgress = (p) => {
    if (!p || typeof p !== "object") return;
    // Per-file event ({status,file/loaded/total}, or any non-"progress" status) → the multi-file adapter
    // (Transformers.js real bytes; MediaPipe initiate/ready).
    const perFile = typeof p.status === "string" &&
      (p.status !== "progress" || p.file != null || p.name != null || p.loaded != null ||
        p.total != null);
    if (perFile) {
      tAdapter(p);
      return;
    }
    // A single OVERALL fraction/percent with NO per-file bytes → an honest runtime-owned aggregate (never
    // fabricated per-file counts). Covers WebLLM {text,progress:0..1} and raw-ORT self-download
    // {status:"progress", progress:0..100} — the old last-callback-wins single percentage, surfaced calmly.
    if (typeof p.progress === "number") {
      if (!aggregateStarted) {
        aggregateStarted = true;
        feed({ status: "phase", phase: "downloading" });
      }
      feed({
        status: "aggregate",
        ratio: p.progress > 1 ? p.progress / 100 : p.progress,
        label: model.modelId,
      });
    }
  };

  // Keep detailEl and memory safely attached to root whenever leaving the compact ready disclosure.
  function restoreDetailNodes() {
    if (detailEl.parentNode !== root) root.append(detailEl);
    if (memory.parentNode !== root) root.append(memory);
  }

  function setState(state, extra = "") {
    currentState = state;
    currentErrorText = state === "error" || state === "unsupported" || state === "check-timeout"
      ? (extra || STATE_TEXT[state] || state)
      : null;
    root.dataset.state = state;
    statusEl.textContent = (STATE_TEXT[state] || state) + (extra ? " " + extra : "");
    statusEl.classList.toggle("err", state === "error" || state === "unsupported");
    statusEl.classList.toggle("ok", state === "ready");
    const readyMeta = formatReadyMeta(model);
    metaEl.textContent = readyMeta;
    metaEl.hidden = state !== "ready" || !readyMeta;
    emitChange();
  }
  function makeButton(labelText, cls, onClick) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = labelText;
    if (cls) b.className = cls;
    b.addEventListener("click", onClick);
    return b;
  }
  function clearActions() {
    restoreDetailNodes();
    actions.replaceChildren();
  }
  function button(labelText, cls, onClick) {
    clearActions();
    const b = makeButton(labelText, cls, onClick);
    actions.append(b);
    return b;
  }

  function detail(state, info) {
    // Paint deterministic model details immediately. Storage estimation is optional, slow on some
    // browsers, and must never hold the availability state machine hostage.
    const generation = ++detailGeneration;
    const effectiveInfo = info ?? lastInfo;
    const size = model.sizeMB ? `~${model.sizeMB} MB` : "size varies";
    const bits = [`${model.modelId}`, `${model.runtime || "transformers.js"}`, size];
    if (isCrossOriginStorageSupported()) {
      bits.push("Cross-Origin Storage");
    }
    if (Number.isFinite(effectiveInfo?.localCheckMs)) {
      bits.push(`local check ${effectiveInfo.localCheckMs} ms`);
    }
    if (state === "update") {
      bits.push(
        `cached ${effectiveInfo?.cachedRevision?.slice(0, 7)} → new ${
          effectiveInfo?.remoteRevision?.slice(0, 7)
        }`,
      );
    } else {
      const rev = model.revision || effectiveInfo?.record?.revision;
      if (rev) bits.push(`rev ${String(rev).slice(0, 7)}`);
      const cachedDate = formatCacheDate(effectiveInfo?.record?.validatedAt);
      if (cachedDate) bits.push(`cached ${cachedDate}`);
    }
    const base = bits.join(" · ");
    detailEl.textContent = base;
    void storageEstimate(600).then((est) => {
      if (!est || generation !== detailGeneration) return;
      detailEl.textContent = `${base} · ${(est.usage / 1e6) | 0} MB cached of ${
        (est.quota / 1e6) | 0
      } MB`;
      const availableBytes = Number.isFinite(est.quota) && Number.isFinite(est.usage)
        ? Math.max(0, est.quota - est.usage)
        : null;
      const needsBytes = Number.isFinite(model.sizeMB) && model.sizeMB > 0
        ? model.sizeMB * 1e6
        : null;
      const needsDownload = state === "absent" || state === "partial" ||
        state === "download-required" || state === "update";
      if (
        needsDownload && availableBytes != null && needsBytes != null &&
        needsBytes > availableBytes
      ) {
        const availMB = Math.floor(availableBytes / 1e6);
        const warn = document.createElement("span");
        warn.className = "loader-space-warn";
        warn.append(
          ` · Low storage headroom (~${availMB} MB free, needs ~${model.sizeMB} MB) — `,
        );
        const link = document.createElement("a");
        link.href = "/web-ai-showcase/storage/";
        link.textContent = "Manage cached models";
        warn.append(link);
        detailEl.append(warn);
      }
    });
  }

  // Show the download panel (the single live region during a transfer) or the status line (pre/post).
  function showDownloadPanel(on) {
    dl.hidden = !on;
    statusEl.hidden = on;
    headEl.hidden = on;
  }

  function runLoad(kind) {
    if (inFlightOp) return inFlightOp;
    let resolveOp, rejectOp;
    const p = new Promise((resolve, reject) => {
      resolveOp = resolve;
      rejectOp = reject;
    });
    inFlightOp = p;
    (async () => {
      primaryActionFn = null;
      operation = kind === "download" ? "downloading" : "initialising";
      clearActions();
      if (kind === "download") requestPersistentStorage();
      newLoadSession();
      setState(kind === "download" ? "downloading" : "initialising");
      showDownloadPanel(true); // the <model-download-status> panel announces phase + shows per-file progress
      feed({ status: "phase", phase: kind === "download" ? "downloading" : "checking" });
      try {
        // No automatic lifecycle memory capture: the native API answers only after a GC pass, measured
        // at ~19s on an idle page and ~60s with a model resident in BOTH Chrome 150 and Chromium 152
        // (web-ai-showcase-cgr), so a phase capture can never land inside a budget that does not stall
        // the loader. Measurement is explicit: the visitor clicks "Measure memory".
        instance = await load(onProgress);
        feed({ status: "ready" }); // 100% + "Model ready — running locally on your device."
        // Collapse the progress box once ready so the compact single-row ready bar reclaims ~120-160px
        // above the fold while preserving <model-download-status>.snapshot.phase === "ready".
        showDownloadPanel(false);
        operation = null;
        primaryActionFn = updateInfo ? () => updateModel() : null;
        if (inFlightOp === p) inFlightOp = null;
        detail("ready", lastInfo);
        renderManageControls();
        // The runtime has successfully created the model: let the user proceed NOW. Cache inventory,
        // validation-record persistence, revision discovery, and memory diagnostics are background work.
        setState("ready");
        onReady?.(instance);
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
        ).then(() => {
          if (root.dataset.state !== "ready") return;
          if (!lastInfo) lastInfo = {};
          if (!lastInfo.record) {
            lastInfo.record = {
              revision: model.revision || null,
              validatedAt: new Date().toISOString(),
            };
          } else {
            lastInfo.record = {
              ...lastInfo.record,
              validatedAt: new Date().toISOString(),
            };
          }
          if (!updateInfo) detail("ready", lastInfo);
        }).catch(() => {
          detailEl.textContent +=
            " · Cache validation could not be saved; you may need to prepare the model again next visit.";
        });
        // (Model-ready memory capture removed for the same reason — see the note above the load path.)
        return instance;
      } catch (err) {
        // A load can fail after constructing a worker/model. If it became the live instance, tear it
        // down before offering Retry so retries cannot accumulate workers or stale page state.
        await disposeCurrent("Model load failed");
        showDownloadPanel(false); // surface the specific error + a Retry on the status line
        operation = null;
        primaryActionFn = () => runLoad(kind);
        if (inFlightOp === p) inFlightOp = null;
        button("Retry", "secondary", () => runLoad(kind)); // clear recovery path — never fake output
        setState("error", String(err?.message || err));
        onError?.(err);
        return null;
      }
    })().finally(() => {
      if (inFlightOp === p) inFlightOp = null;
    }).then(resolveOp, rejectOp);
    return p;
  }

  async function disposeCurrent(reason = "Model disposed") {
    if (!instance) return;
    const current = instance;
    try {
      if (dispose) await dispose(current, reason);
    } finally {
      // Drop the live reference and synchronise route controls even if runtime disposal reports an
      // error. Keeping a half-disposed instance would be less safe than requiring reinitialisation.
      instance = null;
      try {
        onDispose?.();
      } catch { /* route teardown cannot wedge loader lifecycle */ }
    }
  }

  function clearCache() {
    if (currentState === "unsupported") return Promise.resolve(0);
    if (inFlightOp) return inFlightOp;
    let resolveOp, rejectOp;
    const p = new Promise((resolve, reject) => {
      resolveOp = resolve;
      rejectOp = reject;
    });
    inFlightOp = p;
    (async () => {
      primaryActionFn = null;
      operation = "clearing";
      lastTrackerSnap = null;
      clearActions();
      setState("checking", "Releasing memory before clearing cached files…");
      try {
        await disposeCurrent("Cached model cleared");
        setState("checking", "Clearing this model's cached files…");
        const n = await settleWithin(
          clearModelCache(model.modelId, key),
          5000,
          "Clear model cache",
        );
        updateInfo = null;
        lastInfo = null;
        lastTrackerSnap = null;
        updateEl.hidden = true;
        showDownloadPanel(false); // back to the pre-download status line + Download button
        operation = null;
        primaryActionFn = () => runLoad("download");
        if (inFlightOp === p) inFlightOp = null;
        detail("download-required");
        button(
          `Download model (${model.sizeMB ? "~" + model.sizeMB + " MB" : ""})`,
          "",
          () => runLoad("download"),
        );
        actions.append(clearCacheButton());
        const cosNote = isCrossOriginStorageSupported()
          ? " Shared Cross-Origin Storage files are managed in browser or extension settings."
          : "";
        setState("download-required", `Cleared ${n} cached file(s).${cosNote}`);
        return n;
      } catch (err) {
        showDownloadPanel(false);
        operation = null;
        primaryActionFn = () => clearCache();
        if (inFlightOp === p) inFlightOp = null;
        detailEl.textContent = String(err?.message || err);
        button("Retry clear", "secondary", () => clearCache());
        setState("error", "The browser did not finish clearing the cached model.");
        return 0;
      }
    })().finally(() => {
      if (inFlightOp === p) inFlightOp = null;
    }).then(resolveOp, rejectOp);
    return p;
  }

  function clearCacheButton() {
    // A real per-model cache-clear (accessible, confirmable): first disposes the live instance,
    // synchronises route controls, then removes assets. Inference can never continue behind a
    // "download required" state and a later download cannot replace/leak a live worker.
    return makeButton("Clear cached model", "secondary", () => clearCache());
  }

  // Genuine memory release: hand the in-memory model back to the demo's dispose(), then drop to a
  // re-initialisable state. Assets stay cached, so re-loading is an init (no re-download).
  function releaseModel() {
    if (!instance || !dispose) return Promise.resolve(false);
    if (inFlightOp) return inFlightOp;
    let resolveOp, rejectOp;
    const p = new Promise((resolve, reject) => {
      resolveOp = resolve;
      rejectOp = reject;
    });
    inFlightOp = p;
    (async () => {
      primaryActionFn = null;
      operation = "releasing";
      lastTrackerSnap = null;
      clearActions();
      showDownloadPanel(false);
      setState("initialising", "Releasing from memory…");
      // Release path no longer samples memory: automatic captures cannot land (see the load path note).
      let releaseErrText = "";
      try {
        await disposeCurrent("Model released from memory");
      } catch (err) {
        // A dispose that throws still drops the reference and synchronises controls in disposeCurrent.
        releaseErrText = `Release reported an error: ${String(err?.message || err)}`;
      }
      operation = null;
      lastTrackerSnap = null;
      primaryActionFn = () => runLoad("init");
      if (inFlightOp === p) inFlightOp = null;
      detail("released");
      if (releaseErrText) detailEl.textContent = releaseErrText;
      button("Load model into memory", "", () => runLoad("init"));
      actions.append(clearCacheButton());
      setState("released");
      // (After-release capture removed with the rest of the automatic sampling.)
      return true;
    })().finally(() => {
      if (inFlightOp === p) inFlightOp = null;
    }).then(resolveOp, rejectOp);
    return p;
  }

  function updateModel() {
    if (inFlightOp) return inFlightOp;
    let resolveOp, rejectOp;
    const p = new Promise((resolve, reject) => {
      resolveOp = resolve;
      rejectOp = reject;
    });
    inFlightOp = p;
    (async () => {
      primaryActionFn = null;
      operation = "updating";
      lastTrackerSnap = null;
      clearActions();
      updateEl.hidden = true;
      setState("checking", "Releasing memory before updating…");
      try {
        await disposeCurrent("Model update requested");
        setState("checking", "Clearing the older cached version…");
        await settleWithin(
          clearModelCache(model.modelId, key),
          5000,
          "Clear older model version",
        );
        updateInfo = null;
        lastInfo = null;
        lastTrackerSnap = null;
      } catch (err) {
        showDownloadPanel(false);
        operation = null;
        primaryActionFn = () => updateModel();
        if (inFlightOp === p) inFlightOp = null;
        detailEl.textContent = String(err?.message || err);
        button("Retry update", "secondary", updateModel);
        setState("error", "The browser did not finish clearing the older model version.");
        return null;
      }
      // Hand off cleanly to runLoad("download") by clearing the outer inFlightOp lock first.
      if (inFlightOp === p) inFlightOp = null;
      return await runLoad("download");
    })().finally(() => {
      if (inFlightOp === p) inFlightOp = null;
    }).then(resolveOp, rejectOp);
    return p;
  }

  function renderManageControls() {
    // Once ready, keep "Release from memory" (and optional "Update model") directly visible and
    // clickable in the compact single-row ready bar, while housing verbose cache metadata,
    // "Clear cached model", and <model-memory-diagnostics> inside the "Details & Memory" disclosure.
    // Because .loader-details lives inside .loader-actions, existing `.loader-actions button` and
    // `.model-loader button` selectors continue to find every manage action cleanly.
    const existingDetails = actions.querySelector(".loader-details");
    const wasOpen = Boolean(existingDetails?.open);
    clearActions();

    if (dispose) actions.append(makeButton("Release from memory", "secondary", releaseModel));
    if (updateInfo) actions.append(makeButton("Update model", "secondary", updateModel));

    const detailsEl = document.createElement("details");
    detailsEl.className = "loader-details";
    if (wasOpen) detailsEl.open = true;

    const summaryEl = document.createElement("summary");
    summaryEl.className = "loader-details-toggle";
    summaryEl.textContent = "Details & Memory";

    const bodyEl = document.createElement("div");
    bodyEl.className = "loader-details-body";

    const detailActions = document.createElement("div");
    detailActions.className = "loader-details-actions";
    detailActions.append(clearCacheButton());

    bodyEl.append(detailEl, detailActions, memory);
    detailsEl.append(summaryEl, bodyEl);
    actions.append(detailsEl);
  }

  function discoverUpdate(info) {
    // An immutable revision is intentionally fixed: there is no mutable "latest" to advertise.
    // Explicitly background-only for unpinned routes: this request never blocks local availability.
    if (model.revision || !info?.record) return;
    void checkModelUpdate({ modelId: model.modelId, record: info.record }).then((available) => {
      if (!available) return;
      updateInfo = available;
      updateEl.textContent =
        "Update available. You can keep using the cached model or update when convenient.";
      updateEl.hidden = false;
      detail("update", available);
      if (root.dataset.state === "ready") {
        primaryActionFn = () => updateModel();
        renderManageControls();
      }
      emitChange();
    });
  }

  function start() {
    if (inFlightOp) return inFlightOp;
    let resolveOp, rejectOp;
    const p = new Promise((resolve, reject) => {
      resolveOp = resolve;
      rejectOp = reject;
    });
    inFlightOp = p;
    (async () => {
      primaryActionFn = null;
      operation = "checking";
      lastTrackerSnap = null;
      clearActions();
      showDownloadPanel(false);
      setState("checking");
      try {
        // 1) Capability gate for runtimes that truly require WebGPU (e.g. WebLLM) — honest, no fake.
        if (model.requiresWebGPU) {
          let available;
          try {
            available = await settleWithin(
              adapterAvailable(),
              5000,
              "WebGPU availability check",
            );
          } catch (err) {
            operation = null;
            primaryActionFn = () => start();
            if (inFlightOp === p) inFlightOp = null;
            detailEl.textContent = String(err?.message || err);
            button("Retry capability check", "secondary", start);
            setState(
              "check-timeout",
              "The WebGPU check took too long. Retry when the browser is responsive.",
            );
            return null;
          }
          if (!available) {
            operation = null;
            primaryActionFn = null;
            if (inFlightOp === p) inFlightOp = null;
            detail("unsupported");
            setState(
              "unsupported",
              "It needs WebGPU (no GPU adapter here). Enable it via chrome://gpu / a WebGPU-capable browser.",
            );
            onError?.(new Error("needs-webgpu"));
            return null;
          }
        }
        // 2) Inspect on-device availability and drive the state machine. The inspection is deliberately
        // bounded: the IDB validation record resolves in ~1 ms and the file probe is a single cache
        // pass that cannot hold the check open (a slow probe degrades optimistically to 'current'), so
        // a validated model clears this step almost immediately.
        let info;
        const localCheckStarted = performance.now();
        try {
          info = await settleWithin(
            inspectModel({ key, timeoutMs: 300 }),
            450,
            "Local model availability check",
          );
        } catch (err) {
          operation = null;
          primaryActionFn = () => start();
          if (inFlightOp === p) inFlightOp = null;
          detailEl.textContent =
            `${model.modelId} · The browser's local validation store did not answer within 450 ms. You can retry or continue without waiting.`;
          button("Retry local check", "secondary", start);
          actions.append(makeButton(
            `Continue${model.sizeMB ? ` (may download ~${model.sizeMB} MB)` : ""}`,
            "",
            () => runLoad("download"),
          ));
          setState("check-timeout", "Retry the check, or continue and verify the model now.");
          return null;
        }
        info.localCheckMs = Math.max(0, Math.round(performance.now() - localCheckStarted));
        lastInfo = info;
        root.dataset.localCheckMs = String(info.localCheckMs);
        detail(info.state, info);
        switch (info.state) {
          case "current":
            // Already local — AUTO-initialise immediately. Check for a newer revision in the background;
            // any update becomes an optional notice/button and never blocks this cached copy.
            discoverUpdate(info);
            if (inFlightOp === p) inFlightOp = null;
            return await runLoad("init");
          case "partial":
            operation = null;
            primaryActionFn = () => runLoad("download");
            if (inFlightOp === p) inFlightOp = null;
            button("Re-download missing assets", "", () => runLoad("download"));
            setState("partial", `${info.missing?.length ?? 0} file(s) evicted.`);
            return null;
          case "absent":
          default:
            operation = null;
            primaryActionFn = () => runLoad("download");
            if (inFlightOp === p) inFlightOp = null;
            button(
              `Download model${model.sizeMB ? " (~" + model.sizeMB + " MB)" : ""}`,
              "",
              () => runLoad("download"),
            );
            setState("download-required");
            return null;
        }
      } catch (err) {
        showDownloadPanel(false);
        operation = null;
        primaryActionFn = () => start();
        if (inFlightOp === p) inFlightOp = null;
        button("Retry local check", "secondary", start);
        setState("error", String(err?.message || err));
        onError?.(err);
        return null;
      }
    })().finally(() => {
      if (inFlightOp === p) inFlightOp = null;
    }).then(resolveOp, rejectOp);
    return p;
  }

  void start();

  const controller = {
    get instance() {
      return instance;
    },
    refresh: start,
    getSnapshot() {
      return buildSnapshot();
    },
    triggerPrimaryAction() {
      if (inFlightOp) return inFlightOp;
      if (typeof primaryActionFn === "function") return Promise.resolve(primaryActionFn());
      return Promise.resolve(instance);
    },
    release() {
      return releaseModel();
    },
    clearCache() {
      return clearCache();
    },
    subscribe(fn) {
      if (typeof fn !== "function") return () => {};
      subscribers.add(fn);
      return () => subscribers.delete(fn);
    },
    [LOADER_INTERNAL]: {
      id: loaderId,
      mount,
      root,
      group: group !== false,
      packOwner: null,
    },
  };

  // Register eligible loaders in the page-level registry so 2+ visible loaders automatically get
  // a cohesive Workflow Model Pack Bar on the next microtask without touching existing demo pages.
  const ownerDoc = mount?.ownerDocument || (typeof document !== "undefined" ? document : null);
  if (ownerDoc && group !== false && !isMountHidden(mount)) {
    const reg = getPageRegistry(ownerDoc);
    if (reg) {
      reg.entries.push(controller);
      scheduleAutoPackCheck(ownerDoc);
    }
  }

  return controller;
}

// Every demo page mounts a loader, so registering the service worker here gives EVERY model page
// (and ladder page) the same Network-First offline app-shell fallback and verified CDN runtime cache.
if (typeof navigator !== "undefined" && "serviceWorker" in navigator) {
  navigator.serviceWorker.register("/web-ai-showcase/sw.js").catch(() => {});
}

// Progressively enhance image/video/audio <input type="file"> controls across every demo page with
// Drag-and-Drop, Clipboard Paste, Take Photo, Record Webcam, and Record Mic (16-bit PCM WAV).
// Guarded strictly for real browser documents with a file input (zero overhead in Node tests or
// text-only demos).
if (
  typeof window !== "undefined" &&
  typeof document !== "undefined" &&
  typeof document.querySelector === "function"
) {
  const bootMediaEnhance = () => {
    if (!document.querySelector('input[type="file"]')) return;
    import("./media-input-enhance.js")
      .then((m) => m.autoEnhanceMediaInputs?.(document))
      .catch(() => {});
  };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootMediaEnhance, { once: true });
  } else {
    queueMicrotask(bootMediaEnhance);
  }
}
