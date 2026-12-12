// home-core.mjs — pure, DOM-free helpers shared by the homepage controller (home.js, browser) and the
// deterministic node tests (test/home-core.test.mjs). No imports; no side effects. Everything here is
// data-in/data-out so it can be unit-tested without a browser and reused verbatim by the page.
//
// Design notes (modern-web-guidance ids retained: accessibility, css-layout, scroll-entry-exit-effects,
// interactions-in-complex-layouts, search-hidden-content, size-aware-styling):
// - Section ids derive from the DURABLE modality key, never array position or display text (which drift).
// - Homepage search is built-only + lexical (BM25 in the worker) so it works with no model download.
// - Query state round-trips through `?q=&filter=` for bookmarkable/history-safe search.

// ── Section taxonomy — the REAL generated categories (models.json `modality`), not an invented one ────
// Order is deterministic; only sections with ≥1 built demo render (computed in orderedSections()).
export const MODALITY_ORDER = [
  "vision",
  "vision-language",
  "vision-text",
  "audio",
  "audio-language",
  "multimodal",
  "text",
  "code",
  "time-series",
  "tabular",
  "protein",
  "video",
];

export const MODALITY_LABEL = {
  "vision": "Vision & sight",
  "vision-language": "Vision + language (VLMs)",
  "vision-text": "Vision ↔ text retrieval",
  "audio": "Audio & speech",
  "audio-language": "Audio + language",
  "multimodal": "Multimodal (any-to-any)",
  "text": "Text & language",
  "code": "Code",
  "time-series": "Time-series forecasting",
  "tabular": "Tabular data",
  "protein": "Protein & biology",
  "video": "Video",
};

export const MODALITY_BLURB = {
  "vision": "See, segment, restore and understand images.",
  "vision-language": "Models that look at an image and talk about it.",
  "vision-text": "Cross-modal text-to-image search and zero-shot retrieval.",
  "audio": "Transcribe, classify, and synthesize sound and speech.",
  "audio-language": "Cross-modal audio ↔ text.",
  "multimodal": "Unified text, vision, and audio models operating across multiple modalities at once.",
  "text": "Generate, translate, classify, and embed language.",
  "code": "Code generation and understanding.",
  "time-series": "Zero-shot forecasting and anomaly detection over numeric sequences.",
  "tabular": "Classification and regression directly over structured tables.",
  "protein": "Protein language models, embeddings, and mutation scoring.",
  "video": "Temporal vision and multi-frame video understanding.",
};

/**
 * Deterministic, stable section id from a durable modality key.
 * `cat-<modality>` — the modality strings are already safe kebab-case tokens
 * (vision, vision-language, audio, audio-language, text, code). We still sanitize
 * defensively so any future modality value yields a valid, unique HTML id.
 */
export function sectionId(modality) {
  const key = String(modality || "other")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "") || "other";
  return `cat-${key}`;
}

/**
 * Given the built models, return the ordered list of sections actually present.
 * Known modalities come first in MODALITY_ORDER; any unknown modality is appended
 * (sorted) so a new category is NEVER silently dropped. Each entry has a unique id.
 */
export function orderedSections(builtModels) {
  const counts = new Map();
  for (const m of builtModels) {
    const key = m.modality || "other";
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  const known = MODALITY_ORDER.filter((k) => counts.has(k));
  const unknown = [...counts.keys()].filter((k) => !MODALITY_ORDER.includes(k)).sort();
  const out = [...known, ...unknown].map((key) => ({
    key,
    id: sectionId(key),
    label: MODALITY_LABEL[key] || labelize(key),
    blurb: MODALITY_BLURB[key] || "",
    count: counts.get(key),
  }));
  // Guard: ids must be unique (they are, since one section per distinct modality).
  return out;
}

function labelize(key) {
  return String(key).replace(/[-_]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

// ── HTML escaping for any untrusted catalogue text (name/blurb/task/unlocks/hfId) ─────────────────────
export function esc(s) {
  return String(s == null ? "" : s).replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]),
  );
}

// ── Device-aware quick filters (pure, DOM-free) ───────────────────────────────────────────────────────
export const INSTANT_MAX_MB = 50;

export const QUICK_FILTERS = [
  { id: "all", label: "All built" },
  { id: "instant", label: "Instant (≤ 50 MB)" },
  { id: "webgpu", label: "WebGPU" },
  { id: "wasm", label: "WASM" },
  { id: "cached", label: "Cached on device" },
];

const QUICK_FILTER_IDS = new Set(QUICK_FILTERS.map((f) => f.id));

/** Normalize any candidate filter id to a known quick-filter id (defaulting to "all"). */
export function normalizeFilter(filterId) {
  const key = String(filterId || "").trim().toLowerCase();
  return QUICK_FILTER_IDS.has(key) ? key : "all";
}

/** Label for a quick-filter pill (appends live cached count when cachedCount > 0). */
export function quickFilterLabel(filterId, { cachedCount = 0 } = {}) {
  const entry = QUICK_FILTERS.find((f) => f.id === normalizeFilter(filterId)) || QUICK_FILTERS[0];
  if (entry.id === "cached" && cachedCount > 0) {
    return `${entry.label} (${cachedCount})`;
  }
  return entry.label;
}

/**
 * Filter built models according to the active quick filter.
 * `cachedSlugs` is an optional Set (or iterable) of built model slugs present in local storage.
 */
export function filterBuiltModels(builtModels, filterId = "all", { cachedSlugs } = {}) {
  const active = normalizeFilter(filterId);
  if (active === "all") return builtModels;
  if (active === "instant") {
    return builtModels.filter(
      (m) => typeof m.sizeMB === "number" && Number.isFinite(m.sizeMB) && m.sizeMB <= INSTANT_MAX_MB,
    );
  }
  if (active === "webgpu") {
    return builtModels.filter((m) => String(m.backend || "").toLowerCase() === "webgpu");
  }
  if (active === "wasm") {
    return builtModels.filter((m) => String(m.backend || "").toLowerCase() !== "webgpu");
  }
  if (active === "cached") {
    const cached = cachedSlugs instanceof Set ? cachedSlugs : new Set(cachedSlugs || []);
    return builtModels.filter((m) => cached.has(m.slug));
  }
  return builtModels;
}

/**
 * Match locally cached model identifiers (IndexedDB validation record modelIds + Cache Storage URLs)
 * against the built model catalogue, returning the Set of matching built model slugs.
 */
export function matchCachedSlugs(builtModels, { recordModelIds = [], cacheUrls = [] } = {}) {
  const idSet = new Set(recordModelIds.filter(Boolean));
  const urls = cacheUrls.filter((u) => typeof u === "string" && u.length > 0);
  const matched = new Set();
  for (const m of builtModels) {
    const ids = [m.hfId, m.cachedHint].filter(Boolean);
    if (!ids.length) continue;
    if (ids.some((id) => idSet.has(id))) {
      matched.add(m.slug);
      continue;
    }
    const urlHit = ids.some((id) => {
      const needle = `/${id}/`;
      const encoded = encodeURIComponent(id);
      return urls.some((u) => u.includes(needle) || u.includes(encoded));
    });
    if (urlHit) matched.add(m.slug);
  }
  return matched;
}

// ── Query URL state (bookmarkable, history-safe) ──────────────────────────────────────────────────────
/** Parse the homepage search query + quick filter from a location.search string (`?q=...&filter=...`). */
export function readQuery(searchString) {
  const p = new URLSearchParams(searchString || "");
  return {
    q: (p.get("q") || "").trim(),
    filter: normalizeFilter(p.get("filter")),
  };
}

/** Serialize `{q, filter}` back to canonical query string (empty when default) for pushState/replaceState. */
export function writeQuery({ q, filter } = {}) {
  const p = new URLSearchParams();
  const query = (q || "").trim();
  if (query) p.set("q", query);
  const activeFilter = normalizeFilter(filter);
  if (activeFilter !== "all") p.set("filter", activeFilter);
  const s = p.toString();
  return s ? `?${s}` : "";
}

/**
 * The homepage search payload for the shared search worker. ALWAYS built-only and lexical:
 * lexical BM25 needs no model download (the 25 MB intent model stays on /explore/ only), and
 * status:["built"] keeps homepage results to the interactive demos.
 */
// Floor comfortably above the built-demo count; when `builtCount` is supplied, dynamically sizes
// k above the live built catalogue so homepage search never silently truncates as built demos grow.
export const DEFAULT_HOMEPAGE_SEARCH_K = 2000;

export function homepageSearchPayload(q, { k, builtCount = 0, cursor } = {}) {
  const effectiveK = typeof k === "number" && Number.isFinite(k) && k > 0
    ? Math.floor(k)
    : Math.max(DEFAULT_HOMEPAGE_SEARCH_K, Math.ceil(Number(builtCount) || 0) + 250);
  const payload = {
    q: (q || "").trim(),
    filters: { status: ["built"] },
    mode: "lexical",
    expandAliases: true,
    k: effectiveK,
  };
  if (cursor != null) payload.cursor = cursor;
  return payload;
}

// ── Catalogue view density ("cards" | "compact") ──────────────────────────────────────────────────────
export const VIEW_DENSITIES = Object.freeze(["cards", "compact"]);
const VIEW_DENSITY_SET = new Set(VIEW_DENSITIES);

/** Normalize any candidate catalogue density mode to "cards" or "compact" (defaulting to "cards"). */
export function normalizeDensity(value) {
  const key = String(value || "").trim().toLowerCase();
  return VIEW_DENSITY_SET.has(key) ? key : "cards";
}

/** Human label for a catalogue density toggle button. */
export function densityLabel(density) {
  return normalizeDensity(density) === "compact" ? "Compact" : "Cards";
}

// ── Discovery: "Try a task" intent chips (set the query; NOT a separate engine) ───────────────────────
// Each chip is a plain query string fed to the same lexical search. Labels are human intents; the
// query carries the terms/aliases that surface the relevant built demos.
export const INTENT_CHIPS = [
  { label: "Transcribe speech", q: "transcribe speech audio to text" },
  { label: "Describe an image", q: "describe image caption visual question answering" },
  { label: "Chat with an LLM", q: "chat assistant text generation language model" },
  { label: "Remove a background", q: "remove background image cut out subject" },
  { label: "Depth from a photo", q: "depth estimation distance 3d from single image" },
  { label: "Translate text", q: "translate translation between languages" },
  { label: "Text to speech", q: "text to speech synthesize voice" },
  { label: "Detect objects", q: "object detection bounding boxes in image" },
  { label: "Embed / semantic search", q: "sentence embeddings semantic similarity search" },
  { label: "Upscale an image", q: "super resolution upscale enhance image" },
];

// ── Unified 4-column Capability Band (replaces separate #chips + #start-here duplication) ─────────────
export const CAPABILITY_GROUPS = Object.freeze([
  Object.freeze({
    id: "vision-spatial",
    title: "Vision & Spatial",
    blurb: "Cutouts, depth maps, object boxes & restoration.",
    sectionAnchor: "cat-vision",
    starterSlug: "depth-anything",
    starterWhy: "Depth from a single photo",
    intents: Object.freeze([
      Object.freeze({ label: "Remove a background", q: "remove background image cut out subject" }),
      Object.freeze({ label: "Depth from a photo", q: "depth estimation distance 3d from single image" }),
      Object.freeze({ label: "Detect objects", q: "object detection bounding boxes in image" }),
    ]),
  }),
  Object.freeze({
    id: "voice-audio",
    title: "Voice & Audio",
    blurb: "Speech recognition, neural TTS, VAD & music.",
    sectionAnchor: "cat-audio",
    starterSlug: "whisper-speech-to-text",
    starterWhy: "Speech → text in-browser",
    intents: Object.freeze([
      Object.freeze({ label: "Transcribe speech", q: "transcribe speech audio to text" }),
      Object.freeze({ label: "Text to speech", q: "text to speech synthesize voice" }),
      Object.freeze({ label: "Classify sounds", q: "audio classification sound events speech" }),
    ]),
  }),
  Object.freeze({
    id: "language-chat",
    title: "Language & Chat",
    blurb: "On-device LLMs, translation, classification & safety.",
    sectionAnchor: "cat-text",
    starterSlug: "qwen-tiny-llm",
    starterWhy: "Local chat LLM",
    intents: Object.freeze([
      Object.freeze({ label: "Chat with an LLM", q: "chat assistant text generation language model" }),
      Object.freeze({ label: "Translate text", q: "translate translation between languages" }),
      Object.freeze({ label: "Classify & moderate", q: "sentiment classification moderation safety text" }),
    ]),
  }),
  Object.freeze({
    id: "docs-search-code",
    title: "Docs, Search & Code",
    blurb: "OCR, table parsing, VLMs, embeddings & code.",
    sectionAnchor: "cat-vision-language",
    starterSlug: "minilm-embeddings",
    starterWhy: "Semantic search embeddings",
    intents: Object.freeze([
      Object.freeze({ label: "Describe an image", q: "describe image caption visual question answering" }),
      Object.freeze({ label: "Embed / semantic search", q: "sentence embeddings semantic similarity search" }),
      Object.freeze({ label: "OCR & documents", q: "ocr document table text recognition" }),
    ]),
  }),
]);

/** Resolve CAPABILITY_GROUPS against real built models so starter links never drift. */
export function capabilityGroupsFor(builtModels) {
  const bySlug = new Map((builtModels || []).map((m) => [m.slug, m]));
  return CAPABILITY_GROUPS.map((group) => ({
    ...group,
    starter: bySlug.get(group.starterSlug) || null,
  }));
}

// ── Curated "good places to start" — an explicit tiny config with capability rationale ────────────────
// Chosen for REPRESENTATIVE CAPABILITY breadth, not popularity, and never a fabricated quality score.
// curatedFor() filters to entries that are actually present + built, so a retired slug just drops out.
export const CURATED = [
  { slug: "whisper-speech-to-text", why: "Speech → text, fully in the browser" },
  { slug: "smolvlm-vision-language", why: "Ask questions about any image (VLM)" },
  { slug: "qwen-tiny-llm", why: "A chat LLM running on-device" },
  { slug: "rmbg-background-removal", why: "One-click background removal" },
  { slug: "depth-anything", why: "Depth from a single photo" },
  { slug: "kokoro-text-to-speech", why: "Natural text-to-speech voices" },
  { slug: "clip-zero-shot-image", why: "Classify an image by your own labels" },
  { slug: "detr-object-detection", why: "Find objects in a photo" },
  { slug: "swin2sr-super-resolution", why: "Upscale a low-res image 2×" },
  { slug: "minilm-embeddings", why: "Semantic embeddings for search" },
];

/** Keep only curated entries whose slug is present and status==="built"; preserve config order. */
export function curatedFor(builtModels) {
  const bySlug = new Map(builtModels.map((m) => [m.slug, m]));
  const out = [];
  for (const c of CURATED) {
    const m = bySlug.get(c.slug);
    if (m) out.push({ ...c, model: m });
  }
  return out;
}
