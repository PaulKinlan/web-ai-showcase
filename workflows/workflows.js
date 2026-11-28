// Multi-Model Workflows Hub — pure filter/sort/cache-readiness helpers + browser UI controller.
// Pure helpers are exported so unit tests can verify filtering, sorting, and cache readiness without a DOM.

import { mountSiteShell } from "../lib/site-shell.js";
import { inspectModel, listValidationRecords, settleWithin } from "../lib/model-cache.js";

/** Six end-to-end Pinnacle multi-model Signature Showcases featured above the workflow directory. */
export const PINNACLE_SHOWCASES = Object.freeze([
  Object.freeze({
    slug: "cutout-studio",
    title: "Cutout Studio",
    kicker: "2 Vision Models · Apache-2.0",
    description:
      "Sandwich editorial typography behind ORMBG cutouts with Depth Anything v2 bokeh & 3D parallax export.",
    href: "../showcases/cutout-studio/",
    thumb: "../showcases/thumbs/cutout-studio.webp",
    alt: "3D Parallax and Depth-Sandwiched Cutout Studio compositing typography behind an ORMBG cutout over a blurred depth background",
    backend: "wasm",
    stageCount: 2,
    totalSizeMB: 71.3,
    stages: Object.freeze([
      Object.freeze({ modelId: "onnx-community/ormbg-ONNX", label: "ORMBG", sizeMB: 44.3 }),
      Object.freeze({ modelId: "onnx-community/depth-anything-v2-small", label: "Depth Anything v2", sizeMB: 27 }),
    ]),
    modelIds: Object.freeze([
      "onnx-community/ormbg-ONNX",
      "onnx-community/depth-anything-v2-small",
    ]),
  }),
  Object.freeze({
    slug: "rag-workbench",
    title: "RAG & Rerank Workbench",
    kicker: "2 Retrieval Models · Hybrid Search",
    description:
      "Compare BM25, MiniLM 2D PCA vector constellation, RRF fusion, and MS MARCO cross-encoder reranking live.",
    href: "../showcases/rag-workbench/",
    thumb: "../showcases/thumbs/rag-workbench.webp",
    alt: "RAG Hybrid Search and Rerank Workbench showing a 2D PCA semantic constellation and BM25 to cross-encoder rank-shift bump chart",
    backend: "wasm",
    stageCount: 2,
    totalSizeMB: 46,
    stages: Object.freeze([
      Object.freeze({ modelId: "Xenova/all-MiniLM-L6-v2", label: "MiniLM-L6", sizeMB: 23 }),
      Object.freeze({ modelId: "Xenova/ms-marco-MiniLM-L-6-v2", label: "MS MARCO MiniLM", sizeMB: 23 }),
    ]),
    modelIds: Object.freeze([
      "Xenova/all-MiniLM-L6-v2",
      "Xenova/ms-marco-MiniLM-L-6-v2",
    ]),
  }),
  Object.freeze({
    slug: "privacy-redactor",
    title: "Privacy Screenshot Redactor",
    kicker: "2 Privacy Models · Local Redaction",
    description:
      "Detect OCR text lines with PP-OCRv5 and surgically redact 60 PII categories locally before sharing.",
    href: "../showcases/privacy-redactor/",
    thumb: "../showcases/thumbs/privacy-redactor.webp",
    alt: "Privacy Screenshot Redactor masking customer name, email, phone, address, and card number on a support ticket locally",
    backend: "wasm",
    stageCount: 2,
    totalSizeMB: 164.5,
    stages: Object.freeze([
      Object.freeze({ modelId: "PaddlePaddle/PP-OCRv5_mobile_det_onnx", label: "PP-OCRv5", sizeMB: 21.5 }),
      Object.freeze({ modelId: "phatvo/deberta_finetuned_pii-ONNX", label: "DeBERTa-v3 PII", sizeMB: 143 }),
    ]),
    modelIds: Object.freeze([
      "PaddlePaddle/PP-OCRv5_mobile_det_onnx",
      "phatvo/deberta_finetuned_pii-ONNX",
    ]),
  }),
  Object.freeze({
    slug: "doc-scanner",
    title: "Document & Table Scanner",
    kicker: "2 Document Models · Markdown & CSV",
    description:
      "Cross-link PP-OCRv5 polygons with Table Transformer structure grids to export clean Markdown & CSV.",
    href: "../showcases/doc-scanner/",
    thumb: "../showcases/thumbs/doc-scanner.webp",
    alt: "Document and Table Scanner linking PP-OCRv5 text polygons and Table Transformer row/column bands into Markdown and CSV",
    backend: "wasm",
    stageCount: 2,
    totalSizeMB: 51.8,
    stages: Object.freeze([
      Object.freeze({ modelId: "PaddlePaddle/PP-OCRv5_mobile_det_onnx", label: "PP-OCRv5", sizeMB: 21.5 }),
      Object.freeze({
        modelId: "Xenova/table-transformer-structure-recognition-v1.1-all",
        label: "Table Transformer",
        sizeMB: 30.3,
      }),
    ]),
    modelIds: Object.freeze([
      "PaddlePaddle/PP-OCRv5_mobile_det_onnx",
      "Xenova/table-transformer-structure-recognition-v1.1-all",
    ]),
  }),
  Object.freeze({
    slug: "voice-deck",
    title: "Voice Memo Cassette Deck",
    kicker: "3 Audio Models · Record → Transcribe → Speak",
    description:
      "Silero VAD slices silence, Moonshine Base transcribes privately on-device, and Kokoro-82M speaks back.",
    href: "../showcases/voice-deck/",
    thumb: "../showcases/thumbs/voice-deck.webp",
    alt: "Voice Memo Cassette Deck with analog tape reels, Silero VAD speech bands, and Moonshine Base transcription",
    backend: "wasm",
    stageCount: 3,
    totalSizeMB: 162.2,
    stages: Object.freeze([
      Object.freeze({ modelId: "onnx-community/silero-vad", label: "Silero VAD", sizeMB: 2.2 }),
      Object.freeze({ modelId: "onnx-community/moonshine-base-ONNX", label: "Moonshine Base", sizeMB: 68 }),
      Object.freeze({ modelId: "onnx-community/Kokoro-82M-v1.0-ONNX", label: "Kokoro-82M", sizeMB: 92 }),
    ]),
    modelIds: Object.freeze([
      "onnx-community/silero-vad",
      "onnx-community/moonshine-base-ONNX",
      "onnx-community/Kokoro-82M-v1.0-ONNX",
    ]),
  }),
  Object.freeze({
    slug: "ai-lens",
    title: "AI Vision Lens",
    kicker: "3 Vision Models · 60 fps Spotlight",
    description:
      "Drag a tactile local spotlight across Depth Anything v2 maps, YOLOS-Tiny boxes, and Table Transformer grids.",
    href: "../showcases/ai-lens/",
    thumb: "../showcases/thumbs/ai-lens.webp",
    alt: "AI Vision Lens dragging a circular depth-estimation spotlight over an architectural cityscape",
    backend: "wasm",
    stageCount: 3,
    totalSizeMB: 88.3,
    stages: Object.freeze([
      Object.freeze({ modelId: "onnx-community/depth-anything-v2-small", label: "Depth Anything v2", sizeMB: 28 }),
      Object.freeze({ modelId: "Xenova/yolos-tiny", label: "YOLOS-Tiny", sizeMB: 30 }),
      Object.freeze({
        modelId: "Xenova/table-transformer-structure-recognition-v1.1-all",
        label: "Table Transformer",
        sizeMB: 30.3,
      }),
    ]),
    modelIds: Object.freeze([
      "onnx-community/depth-anything-v2-small",
      "Xenova/yolos-tiny",
      "Xenova/table-transformer-structure-recognition-v1.1-all",
    ]),
  }),
]);

export function normalizeBackend(backend = "") {
  const b = String(backend).toLowerCase();
  if (b.includes("webgpu")) return "webgpu";
  if (b.includes("wasm")) return "wasm";
  return b || "wasm";
}

export function getWorkflowTotalSizeMB(wf) {
  if (!wf || typeof wf !== "object") return null;
  if (wf.totalSizeMB != null && Number.isFinite(Number(wf.totalSizeMB))) {
    return Number(wf.totalSizeMB);
  }
  if (wf.sizeMB != null && Number.isFinite(Number(wf.sizeMB))) {
    return Number(wf.sizeMB);
  }
  return null;
}

export function normalizeCachedModelSet(cachedModelIds) {
  const out = new Set();
  if (
    !cachedModelIds ||
    typeof cachedModelIds === "string" ||
    typeof cachedModelIds[Symbol.iterator] !== "function"
  ) {
    return out;
  }
  for (const id of cachedModelIds) {
    if (typeof id === "string" && id.trim()) out.add(id.trim().toLowerCase());
  }
  return out;
}

export function formatSizeMB(sizeMB) {
  if (sizeMB == null || !Number.isFinite(Number(sizeMB))) return "size varies";
  const n = Number(sizeMB);
  if (n >= 1000) return `${(n / 1000).toFixed(1)} GB`;
  return n < 10 ? `${n} MB` : `${Math.round(n)} MB`;
}

/**
 * Pure zero-network readiness classification for a multi-model workflow against locally validated modelIds.
 * Returns { status: 'ready'|'partial'|'none', cachedStages, totalStages, totalSizeMB, remainingMB, ratio, badgeText }.
 */
export function classifyCacheReadiness(wf, cachedModelIds = null) {
  const cachedSet = normalizeCachedModelSet(cachedModelIds);
  const totalMB = getWorkflowTotalSizeMB(wf);

  // Build deduplicated stage list from wf.stages (preferred) or wf.modelIds
  const hasExplicitStages = Array.isArray(wf?.stages) && wf.stages.length > 0;
  const stageList = [];
  const seen = new Set();
  if (hasExplicitStages) {
    for (const st of wf.stages) {
      if (!st || typeof st.modelId !== "string" || !st.modelId.trim()) continue;
      const key = st.modelId.trim().toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      stageList.push({
        modelId: st.modelId.trim(),
        key,
        sizeMB:
          st.sizeMB != null && Number.isFinite(Number(st.sizeMB)) && Number(st.sizeMB) > 0
            ? Number(st.sizeMB)
            : null,
      });
    }
  } else if (Array.isArray(wf?.modelIds) && wf.modelIds.length > 0) {
    for (const id of wf.modelIds) {
      if (typeof id !== "string" || !id.trim()) continue;
      const key = id.trim().toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      stageList.push({ modelId: id.trim(), key, sizeMB: null });
    }
  }

  const totalStages = stageList.length;
  const displayStageCount = Math.max(Number(wf?.stageCount) || 0, totalStages || 1);
  let cachedStages = 0;
  let knownUncachedMB = 0;
  let hasUncachedSize = false;
  let missingUncachedSize = totalStages < displayStageCount;
  let knownCachedMB = 0;
  let hasCachedSize = false;

  for (const st of stageList) {
    if (cachedSet.has(st.key)) {
      cachedStages++;
      if (st.sizeMB != null) {
        knownCachedMB += st.sizeMB;
        hasCachedSize = true;
      }
    } else if (st.sizeMB != null) {
      knownUncachedMB += st.sizeMB;
      hasUncachedSize = true;
    } else {
      missingUncachedSize = true;
    }
  }

  // Only report "ready" when EVERY declared stage is accounted for AND cached locally.
  if (totalStages > 0 && totalStages >= displayStageCount && cachedStages === totalStages) {
    return {
      status: "ready",
      cachedStages,
      totalStages: displayStageCount,
      totalSizeMB: totalMB,
      remainingMB: 0,
      ratio: 1,
      badgeText: "✓ Ready on device (0 B)",
    };
  }

  if (cachedStages > 0 && cachedStages < displayStageCount) {
    let remainingMB = null;
    if (!missingUncachedSize && hasUncachedSize && knownUncachedMB > 0) {
      remainingMB = Math.round(knownUncachedMB * 10) / 10;
    } else if (wf?.totalSizeComplete !== false && totalMB != null && hasCachedSize) {
      const diff = Math.round((totalMB - knownCachedMB) * 10) / 10;
      if (diff > 0) remainingMB = diff;
    }
    const badgeText =
      remainingMB != null && remainingMB > 0
        ? `${cachedStages} of ${displayStageCount} cached · ~${formatSizeMB(remainingMB)} left`
        : `${cachedStages} of ${displayStageCount} cached`;
    return {
      status: "partial",
      cachedStages,
      totalStages: displayStageCount,
      totalSizeMB: totalMB,
      remainingMB,
      ratio: cachedStages / displayStageCount,
      badgeText,
    };
  }

  const modelWord = displayStageCount === 1 ? "model" : "models";
  const incompleteTotal =
    wf?.totalSizeComplete === false ||
    (wf?.totalSizeComplete !== true && hasExplicitStages && missingUncachedSize);
  const badgeText =
    totalMB != null
      ? incompleteTotal
        ? `${displayStageCount} ${modelWord} · ~${formatSizeMB(totalMB)}+`
        : `${displayStageCount} ${modelWord} · ~${formatSizeMB(totalMB)} total`
      : `${displayStageCount} ${modelWord} · size varies`;

  return {
    status: "none",
    cachedStages: 0,
    totalStages: displayStageCount,
    totalSizeMB: totalMB,
    remainingMB: incompleteTotal ? null : totalMB,
    ratio: 0,
    badgeText,
  };
}

export function filterWorkflows(workflows, state = {}, cachedModelIds = null) {
  const query = String(state.q || "").trim().toLowerCase();
  const terms = query ? query.split(/\s+/).filter(Boolean) : [];
  const category = state.category || "all";
  const maxSizeMB = state.maxSizeMB != null ? Number(state.maxSizeMB) : null;
  const backend = state.backend || "all";
  const readyOnly = Boolean(state.readyOnly);
  const cachedSet = readyOnly ? normalizeCachedModelSet(cachedModelIds) : null;

  return workflows.filter((wf) => {
    if (category !== "all" && wf.category !== category) return false;
    if (backend !== "all" && normalizeBackend(wf.backend) !== backend) return false;
    if (maxSizeMB != null && Number.isFinite(maxSizeMB)) {
      if (wf.totalSizeComplete === false) return false;
      const effSize = getWorkflowTotalSizeMB(wf);
      if (effSize == null || effSize > maxSizeMB) return false;
    }
    if (readyOnly) {
      const readiness = classifyCacheReadiness(wf, cachedSet);
      if (readiness.status === "none") return false;
    }
    if (terms.length > 0) {
      const stageText = Array.isArray(wf.stages)
        ? wf.stages.map((s) => `${s.label || ""} ${s.modelId || ""}`).join(" ")
        : "";
      const idsText = Array.isArray(wf.modelIds) ? wf.modelIds.join(" ") : "";
      const hay = `${wf.title} ${wf.modelName} ${wf.description} ${wf.category} ${wf.modality} ${wf.task} ${wf.slug} ${stageText} ${idsText}`.toLowerCase();
      for (const term of terms) {
        if (!hay.includes(term)) return false;
      }
    }
    return true;
  });
}

const READINESS_RANK = Object.freeze({ ready: 2, partial: 1, none: 0 });

export function sortWorkflows(workflows, sortBy = "featured", cachedModelIds = null) {
  const copy = [...workflows];
  if (sortBy === "cached-first") {
    const cachedSet = normalizeCachedModelSet(cachedModelIds);
    const cacheInfo = new Map(copy.map((wf) => [wf, classifyCacheReadiness(wf, cachedSet)]));
    copy.sort((a, b) => {
      const ra = cacheInfo.get(a);
      const rb = cacheInfo.get(b);
      const rankDiff = READINESS_RANK[rb.status] - READINESS_RANK[ra.status];
      if (rankDiff !== 0) return rankDiff;
      if (rb.ratio !== ra.ratio) return rb.ratio - ra.ratio;
      const remA = ra.remainingMB ?? Number.POSITIVE_INFINITY;
      const remB = rb.remainingMB ?? Number.POSITIVE_INFINITY;
      if (remA !== remB) return remA - remB;
      if (Boolean(b.featured) !== Boolean(a.featured)) return b.featured ? 1 : -1;
      const sa = getWorkflowTotalSizeMB(a) ?? Number.POSITIVE_INFINITY;
      const sb = getWorkflowTotalSizeMB(b) ?? Number.POSITIVE_INFINITY;
      if (sa !== sb) return sa - sb;
      return a.title.localeCompare(b.title);
    });
  } else if (sortBy === "size-asc") {
    copy.sort((a, b) => {
      const sa = getWorkflowTotalSizeMB(a) ?? Number.POSITIVE_INFINITY;
      const sb = getWorkflowTotalSizeMB(b) ?? Number.POSITIVE_INFINITY;
      if (sa !== sb) return sa - sb;
      return a.title.localeCompare(b.title);
    });
  } else if (sortBy === "title-asc") {
    copy.sort((a, b) => a.title.localeCompare(b.title));
  } else {
    // featured first, then alphabetical
    copy.sort((a, b) => {
      if (Boolean(b.featured) !== Boolean(a.featured)) return b.featured ? 1 : -1;
      return a.title.localeCompare(b.title);
    });
  }
  return copy;
}

const ALLOWED_BACKENDS = new Set(["all", "webgpu", "wasm"]);
const ALLOWED_SORTS = new Set(["featured", "cached-first", "size-asc", "title-asc"]);
const SAFE_MODEL_HREF_RE = /^\.\.\/models\/(?!\.{1,2}\/)[a-z0-9][a-z0-9._-]*\/(?:multi-model\/)?$/i;
const SAFE_SHOWCASE_HREF_RE = /^\.\.\/showcases\/(?!\.{1,2}\/)[a-z0-9][a-z0-9._-]*\/$/i;

export function isSafeWorkflowHref(href) {
  return typeof href === "string" && SAFE_MODEL_HREF_RE.test(href);
}

export function isSafeShowcaseHref(href) {
  return typeof href === "string" && SAFE_SHOWCASE_HREF_RE.test(href);
}

export function sanitizeUrlState(search = "") {
  const params = new URLSearchParams(search);
  const rawMax = params.get("maxMB");
  const parsedMax = rawMax != null && rawMax !== "" ? Number(rawMax) : null;
  const maxSizeMB =
    parsedMax != null && Number.isFinite(parsedMax) && parsedMax > 0 ? parsedMax : null;

  const rawBackend = String(params.get("backend") || "all").toLowerCase();
  const backend = ALLOWED_BACKENDS.has(rawBackend) ? rawBackend : "all";

  const rawSort = String(params.get("sort") || "featured");
  const sort = ALLOWED_SORTS.has(rawSort) ? rawSort : "featured";

  const readyOnly = params.get("ready") === "1";

  const state = {
    q: String(params.get("q") || "").slice(0, 200),
    category: String(params.get("cat") || "all"),
    maxSizeMB,
    backend,
    sort,
  };
  if (readyOnly) state.readyOnly = true;
  return state;
}

/**
 * Zero-network local cache inspection backed by lib/model-cache.js.
 * Verifies recorded files against Cache Storage so evicted models are never misrepresented as ready.
 * Never throws; returns an empty Set when IndexedDB/Cache Storage are unavailable.
 */
async function inspectCachedModelIds() {
  const readyIds = new Set();
  try {
    const records = await settleWithin(listValidationRecords(), 800, "List validated models");
    if (!Array.isArray(records) || records.length === 0) return readyIds;

    const checks = records.map(async (rec) => {
      if (!rec || typeof rec.modelId !== "string" || !rec.modelId.trim()) return;
      if (!Array.isArray(rec.files) || rec.files.length === 0) {
        readyIds.add(rec.modelId.trim().toLowerCase());
        return;
      }
      if (!("caches" in globalThis)) return;
      try {
        const res = await inspectModel({ key: rec.key, timeoutMs: 450 });
        if (res?.state === "current") {
          readyIds.add(rec.modelId.trim().toLowerCase());
        }
      } catch {
        /* ignore single-record cache probe failure */
      }
    });
    await Promise.allSettled(checks);
  } catch {
    /* private mode or storage unavailable: degrade gracefully to empty Set */
  }
  return readyIds;
}

function buildStageChainElement(wf, cachedSet) {
  const chain = document.createElement("div");
  chain.className = "wf-chain";
  chain.setAttribute("aria-label", "Chained models");

  const stages = Array.isArray(wf.stages) && wf.stages.length > 0
    ? wf.stages
    : [{ modelId: wf.modelIds?.[0] || "", label: wf.modelName || wf.slug, sizeMB: wf.sizeMB }];

  stages.forEach((stage, idx) => {
    if (idx > 0) {
      const arrow = document.createElement("span");
      arrow.className = "wf-stage-arrow";
      arrow.setAttribute("aria-hidden", "true");
      arrow.textContent = "→";
      chain.append(arrow);
    }
    const pill = document.createElement("span");
    const isCached = Boolean(stage.modelId && cachedSet.has(stage.modelId.trim().toLowerCase()));
    pill.className = isCached ? "wf-stage wf-stage-cached" : "wf-stage";
    pill.textContent = isCached ? `✓ ${stage.label}` : stage.label;
    if (stage.sizeMB != null) {
      pill.title = `${stage.modelId || stage.label} (~${formatSizeMB(stage.sizeMB)})`;
    } else if (stage.modelId) {
      pill.title = stage.modelId;
    }
    chain.append(pill);
  });

  if (stages.length === 1 && Number(wf.stageCount) >= 2) {
    const arrow = document.createElement("span");
    arrow.className = "wf-stage-arrow";
    arrow.setAttribute("aria-hidden", "true");
    arrow.textContent = "→";
    const companion = document.createElement("span");
    companion.className = "wf-stage";
    companion.textContent = "Companion stage";
    chain.append(arrow, companion);
  }

  return chain;
}

function createPinnacleCard(app, cachedSet) {
  const safeHref = isSafeShowcaseHref(app.href) ? app.href : "../showcases/";
  const readiness = classifyCacheReadiness(app, cachedSet);

  const link = document.createElement("a");
  link.className = "showcase-card pinnacle-card";
  link.href = safeHref;

  const media = document.createElement("div");
  media.className = "pinnacle-media";

  const img = document.createElement("img");
  img.src = app.thumb;
  img.width = 720;
  img.height = 480;
  img.loading = "eager";
  img.decoding = "async";
  img.alt = app.alt;
  media.append(img);

  const body = document.createElement("div");
  body.className = "pinnacle-body";

  const top = document.createElement("div");
  top.className = "pinnacle-top";

  const kicker = document.createElement("p");
  kicker.className = "pinnacle-kicker";
  kicker.textContent = app.kicker;

  const badge = document.createElement("span");
  badge.className = "wf-readiness";
  badge.dataset.readiness = readiness.status;
  badge.textContent = readiness.badgeText;

  top.append(kicker, badge);

  const h3 = document.createElement("h3");
  h3.textContent = app.title;

  const chain = buildStageChainElement(app, cachedSet);

  const desc = document.createElement("p");
  desc.className = "pinnacle-desc";
  desc.textContent = app.description;

  const foot = document.createElement("div");
  foot.className = "pinnacle-foot";

  const cta = document.createElement("span");
  cta.className = "pinnacle-cta";
  cta.textContent = readiness.status === "ready" ? "Open instant app →" : "Open app →";

  const budgetTag = document.createElement("span");
  budgetTag.className = "tag tag-run";
  budgetTag.textContent = `~${formatSizeMB(app.totalSizeMB)} total`;

  foot.append(cta, budgetTag);
  body.append(top, h3, chain, desc, foot);
  link.append(media, body);
  return link;
}

function createWorkflowCard(wf, { isFeatured = false, cachedSet = new Set() } = {}) {
  const safeHref = isSafeWorkflowHref(wf.href) ? wf.href : "../";
  const safeModelHref = isSafeWorkflowHref(wf.modelHref) ? wf.modelHref : "../";
  const readiness = classifyCacheReadiness(wf, cachedSet);

  const article = document.createElement("article");
  article.className = isFeatured ? "wf-card wf-card-featured" : "wf-card wf-card-deferred";

  const top = document.createElement("div");
  top.className = "wf-card-top";

  const eyebrow = document.createElement("p");
  eyebrow.className = "eyebrow wf-eyebrow";
  eyebrow.textContent = wf.category;

  const readinessBadge = document.createElement("span");
  readinessBadge.className = "wf-readiness";
  readinessBadge.dataset.readiness = readiness.status;
  readinessBadge.textContent = readiness.badgeText;

  top.append(eyebrow, readinessBadge);

  const h3 = document.createElement("h3");
  const link = document.createElement("a");
  link.href = safeHref;
  link.className = "wf-title-link";
  link.textContent = wf.title;
  h3.append(link);

  const chain = buildStageChainElement(wf, cachedSet);

  const desc = document.createElement("p");
  desc.className = "wf-desc";
  desc.textContent = wf.description;

  const tags = document.createElement("div");
  tags.className = "tags";

  const backendTag = document.createElement("span");
  const normBackend = normalizeBackend(wf.backend);
  backendTag.className = normBackend === "webgpu" ? "tag tag-webgpu" : "tag tag-run";
  backendTag.textContent = normBackend === "webgpu" ? "WebGPU" : "WASM";
  tags.append(backendTag);

  if (wf.modality) {
    const modTag = document.createElement("span");
    modTag.className = "tag";
    modTag.textContent = wf.modality;
    tags.append(modTag);
  }

  if (readiness.status !== "none" && readiness.totalSizeMB != null) {
    const totalTag = document.createElement("span");
    totalTag.className = "tag";
    totalTag.textContent = `~${formatSizeMB(readiness.totalSizeMB)} total`;
    tags.append(totalTag);
  }

  const footer = document.createElement("div");
  footer.className = "wf-card-links";

  const openWorkflow = document.createElement("a");
  openWorkflow.href = safeHref;
  openWorkflow.textContent = "Run workflow →";

  const openModel = document.createElement("a");
  openModel.href = safeModelHref;
  openModel.className = "muted";
  openModel.textContent = "Model page";

  footer.append(openWorkflow, openModel);
  article.append(top, h3, chain, desc, tags, footer);
  return article;
}

function readStateFromUrl() {
  const parsed = sanitizeUrlState(location.search);
  return { ...parsed, readyOnly: Boolean(parsed.readyOnly) };
}

function writeStateToUrl(state) {
  const params = new URLSearchParams();
  if (state.q.trim()) params.set("q", state.q.trim());
  if (state.category !== "all") params.set("cat", state.category);
  if (state.maxSizeMB != null) params.set("maxMB", String(state.maxSizeMB));
  if (state.backend !== "all") params.set("backend", state.backend);
  if (state.readyOnly) params.set("ready", "1");
  if (state.sort && state.sort !== "featured") params.set("sort", state.sort);
  const qs = params.toString();
  const next = qs ? `${location.pathname}?${qs}` : location.pathname;
  history.replaceState(null, "", next);
}

async function initWorkflowsHub() {
  mountSiteShell({ active: "workflows", rootPrefix: "../" });

  const pinnacleGrid = document.getElementById("wf-pinnacle-grid");
  const searchInput = document.getElementById("wf-search");
  const categoryBar = document.getElementById("wf-categories");
  const readyToggle = document.getElementById("filter-ready");
  const instantToggle = document.getElementById("filter-instant");
  const sizeToggle = document.getElementById("filter-small");
  const webgpuToggle = document.getElementById("filter-webgpu");
  const wasmToggle = document.getElementById("filter-wasm");
  const sortSelect = document.getElementById("wf-sort");
  const clearBtn = document.getElementById("wf-clear");
  const countEl = document.getElementById("wf-count");
  const errorEl = document.getElementById("wf-error");
  const featuredSection = document.getElementById("wf-featured-section");
  const featuredGrid = document.getElementById("wf-featured-grid");
  const grid = document.getElementById("wf-grid");
  const totalStat = document.getElementById("wf-total-stat");

  const state = readStateFromUrl();
  let allWorkflows = [];
  let categories = [];
  let featuredSlugs = [];
  let cachedSet = new Set();

  function renderPinnacle() {
    if (!pinnacleGrid) return;
    const frag = document.createDocumentFragment();
    for (const app of PINNACLE_SHOWCASES) {
      frag.append(createPinnacleCard(app, cachedSet));
    }
    pinnacleGrid.replaceChildren(frag);
  }

  function countReadyWorkflows() {
    let count = 0;
    for (const wf of allWorkflows) {
      if (classifyCacheReadiness(wf, cachedSet).status !== "none") count++;
    }
    return count;
  }

  function syncReadyControl() {
    const readyCount = countReadyWorkflows();
    if (readyToggle) {
      readyToggle.textContent = `Ready on device (${readyCount})`;
      readyToggle.dataset.hasCached = readyCount > 0 ? "true" : "false";
      readyToggle.disabled = readyCount === 0 && !state.readyOnly;
      readyToggle.setAttribute("aria-pressed", String(Boolean(state.readyOnly)));
    }
    if (totalStat && allWorkflows.length > 0) {
      const readyPart = readyCount > 0 ? ` · ${readyCount} cached locally` : "";
      totalStat.textContent = `${allWorkflows.length} runnable multi-model chains · ${PINNACLE_SHOWCASES.length} Pinnacle apps${readyPart}`;
    }
  }

  function syncControls() {
    searchInput.value = state.q;
    sortSelect.value = state.sort;
    syncReadyControl();
    if (instantToggle) {
      instantToggle.setAttribute("aria-pressed", String(state.maxSizeMB === 50));
    }
    sizeToggle.setAttribute("aria-pressed", String(state.maxSizeMB === 100));
    webgpuToggle.setAttribute("aria-pressed", String(state.backend === "webgpu"));
    wasmToggle.setAttribute("aria-pressed", String(state.backend === "wasm"));

    for (const btn of categoryBar.querySelectorAll("button[data-cat]")) {
      const active = btn.dataset.cat === state.category;
      btn.setAttribute("aria-pressed", String(active));
    }

    const hasFilters =
      state.q.trim().length > 0 ||
      state.category !== "all" ||
      state.maxSizeMB != null ||
      state.backend !== "all" ||
      Boolean(state.readyOnly);
    clearBtn.hidden = !hasFilters;
    featuredSection.hidden = hasFilters;
  }

  function render() {
    syncControls();
    writeStateToUrl(state);

    const filtered = sortWorkflows(filterWorkflows(allWorkflows, state, cachedSet), state.sort, cachedSet);
    const activeParts = [];
    if (state.readyOnly) activeParts.push("Ready on device");
    if (state.category !== "all") activeParts.push(state.category);
    if (state.maxSizeMB === 50) activeParts.push("Instant (< 50 MB)");
    else if (state.maxSizeMB === 100) activeParts.push("Under 100 MB");
    else if (state.maxSizeMB != null) activeParts.push(`≤ ${state.maxSizeMB} MB`);
    if (state.backend !== "all") activeParts.push(state.backend.toUpperCase());
    if (state.q.trim()) activeParts.push(`“${state.q.trim()}”`);

    countEl.textContent = activeParts.length
      ? `Showing ${filtered.length} of ${allWorkflows.length} multi-model workflows (${activeParts.join(" · ")})`
      : `Showing all ${filtered.length} live multi-model workflows`;

    grid.textContent = "";
    if (filtered.length === 0) {
      const empty = document.createElement("div");
      empty.className = "wf-empty panel";
      const p = document.createElement("p");
      p.textContent = state.readyOnly
        ? "No cached multi-model workflows found on this device yet. Open any workflow and click Download All to cache its models locally."
        : "No multi-model workflows match those filters.";
      const reset = document.createElement("button");
      reset.type = "button";
      reset.className = "secondary";
      reset.textContent = "Reset all filters";
      reset.addEventListener("click", resetFilters);
      empty.append(p, reset);
      grid.append(empty);
      return;
    }

    const frag = document.createDocumentFragment();
    for (const wf of filtered) {
      frag.append(createWorkflowCard(wf, { isFeatured: false, cachedSet }));
    }
    grid.append(frag);
  }

  function resetFilters() {
    state.q = "";
    state.category = "all";
    state.maxSizeMB = null;
    state.backend = "all";
    state.readyOnly = false;
    state.sort = "featured";
    render();
    searchInput.focus();
  }

  function buildCategoryPills() {
    categoryBar.textContent = "";
    const allBtn = document.createElement("button");
    allBtn.type = "button";
    allBtn.className = "pill";
    allBtn.dataset.cat = "all";
    allBtn.setAttribute("aria-pressed", String(state.category === "all"));
    allBtn.textContent = `All (${allWorkflows.length})`;
    allBtn.addEventListener("click", () => {
      state.category = "all";
      render();
    });
    categoryBar.append(allBtn);

    for (const cat of categories) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pill";
      btn.dataset.cat = cat.name;
      btn.setAttribute("aria-pressed", String(state.category === cat.name));
      btn.textContent = `${cat.name} (${cat.count})`;
      btn.addEventListener("click", () => {
        state.category = state.category === cat.name ? "all" : cat.name;
        render();
      });
      categoryBar.append(btn);
    }
  }

  function renderFeatured() {
    featuredGrid.textContent = "";
    const bySlug = new Map(allWorkflows.map((w) => [w.slug, w]));
    const frag = document.createDocumentFragment();
    for (const slug of featuredSlugs) {
      const wf = bySlug.get(slug);
      if (wf) frag.append(createWorkflowCard(wf, { isFeatured: true, cachedSet }));
    }
    featuredGrid.append(frag);
  }

  // Render Pinnacle strip immediately so above-the-fold showcases paint without waiting for fetch
  renderPinnacle();

  searchInput.addEventListener("input", () => {
    state.q = searchInput.value;
    render();
  });

  if (readyToggle) {
    readyToggle.addEventListener("click", () => {
      state.readyOnly = !state.readyOnly;
      render();
    });
  }

  if (instantToggle) {
    instantToggle.addEventListener("click", () => {
      state.maxSizeMB = state.maxSizeMB === 50 ? null : 50;
      render();
    });
  }

  sizeToggle.addEventListener("click", () => {
    state.maxSizeMB = state.maxSizeMB === 100 ? null : 100;
    render();
  });

  webgpuToggle.addEventListener("click", () => {
    state.backend = state.backend === "webgpu" ? "all" : "webgpu";
    render();
  });

  wasmToggle.addEventListener("click", () => {
    state.backend = state.backend === "wasm" ? "all" : "wasm";
    render();
  });

  sortSelect.addEventListener("change", () => {
    state.sort = sortSelect.value;
    render();
  });

  clearBtn.addEventListener("click", resetFilters);

  try {
    const [wfResult, cacheResult] = await Promise.allSettled([
      fetch("./workflows.json").then(async (res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status} loading workflows.json`);
        return res.json();
      }),
      inspectCachedModelIds(),
    ]);

    if (cacheResult.status === "fulfilled" && cacheResult.value instanceof Set) {
      cachedSet = cacheResult.value;
      if (cachedSet.size > 0) renderPinnacle();
    }

    if (wfResult.status !== "fulfilled") {
      throw wfResult.reason;
    }

    const data = wfResult.value;
    allWorkflows = Array.isArray(data.workflows) ? data.workflows : [];
    categories = Array.isArray(data.categories) ? data.categories : [];
    if (state.category !== "all" && !categories.some((c) => c.name === state.category)) {
      state.category = "all";
    }
    featuredSlugs = Array.isArray(data.featuredSlugs) ? data.featuredSlugs : [];

    buildCategoryPills();
    renderFeatured();
    render();
  } catch (err) {
    errorEl.hidden = false;
    errorEl.textContent = `Could not load the workflows index: ${err?.message || err}`;
    countEl.textContent = "Unable to load workflows.";
  }
}

if (typeof document !== "undefined") {
  initWorkflowsHub();
}
