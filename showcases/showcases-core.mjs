// showcases/showcases-core.mjs — Pure, DOM-free filtering, search, tier/backend/cache matching,
// and URL query-state (?cat=&q=&tier=) helpers for /showcases/.
//
// Zero imports, zero side effects, zero DOM access — unit-tested directly in test/showcases.test.mjs
// and imported verbatim by showcases/index.html.
//
// modern-web-guidance applied:
// - accessibility: consistent accessible labels and concise live status copy
// - optimize-image-priority & defer-rendering-heavy-content: card indexing stays O(N) over ~73 items

export const TIER1_MAX_MB = 150;

export const SHOWCASE_CATEGORIES = Object.freeze([
  Object.freeze({ id: "all", label: "All showcases", statusLabel: "visual showcases" }),
  Object.freeze({ id: "vision", label: "Vision & Canvas", statusLabel: "Vision & Canvas showcases" }),
  Object.freeze({ id: "security", label: "Security & Text", statusLabel: "Security & Text showcases" }),
  Object.freeze({ id: "audio", label: "Voice & Audio", statusLabel: "Voice & Audio showcases" }),
  Object.freeze({ id: "workflows", label: "Workflows & Tools", statusLabel: "Workflows & Tools showcases" }),
]);

export const SHOWCASE_TIERS = Object.freeze([
  Object.freeze({ id: "all", label: "All runtimes" }),
  Object.freeze({ id: "tier1", label: `Tier 1 (≤ ${TIER1_MAX_MB} MB)` }),
  Object.freeze({ id: "wasm", label: "CPU WASM" }),
  Object.freeze({ id: "webgpu", label: "WebGPU" }),
  Object.freeze({ id: "cached", label: "Cached on device" }),
]);

const CATEGORY_IDS = new Set(SHOWCASE_CATEGORIES.map((c) => c.id));
const TIER_IDS = new Set(SHOWCASE_TIERS.map((t) => t.id));

/** Normalize any candidate category key to a valid gallery category id (defaulting to "all"). */
export function normalizeCategory(cat) {
  const key = String(cat || "").trim().toLowerCase();
  return CATEGORY_IDS.has(key) ? key : "all";
}

/** Normalize any candidate tier/backend/cached filter id (defaulting to "all"). */
export function normalizeTier(tier) {
  const key = String(tier || "").trim().toLowerCase();
  if (key === "tier-1" || key === "snappy") return "tier1";
  return TIER_IDS.has(key) ? key : "all";
}

/** Human label for a tier/backend/cached pill (appends live cached count when cachedCount > 0). */
export function tierFilterLabel(tierId, { cachedCount = 0 } = {}) {
  const norm = normalizeTier(tierId);
  const entry = SHOWCASE_TIERS.find((t) => t.id === norm) || SHOWCASE_TIERS[0];
  if (entry.id === "cached" && cachedCount > 0) {
    return `${entry.label} (${cachedCount})`;
  }
  return entry.label;
}

/** Parse gallery URL state from `location.search` (`?cat=&q=&tier=`). */
export function readShowcaseQuery(searchString) {
  const params = new URLSearchParams(searchString || "");
  return {
    cat: normalizeCategory(params.get("cat")),
    q: (params.get("q") || "").trim(),
    tier: normalizeTier(params.get("tier")),
  };
}

/** Serialize gallery filter state back to canonical query string (`""` when all defaults). */
export function writeShowcaseQuery({ cat = "all", q = "", tier = "all" } = {}) {
  const params = new URLSearchParams();
  const normCat = normalizeCategory(cat);
  const cleanQ = String(q || "").trim();
  const normTier = normalizeTier(tier);
  if (normCat !== "all") params.set("cat", normCat);
  if (cleanQ) params.set("q", cleanQ);
  if (normTier !== "all") params.set("tier", normTier);
  const str = params.toString();
  return str ? `?${str}` : "";
}

/** Tokenize a gallery search query into lowercase non-empty search terms. */
export function tokenizeShowcaseQuery(query) {
  return String(query || "")
    .toLowerCase()
    .trim()
    .split(/[^a-z0-9.+_-]+/)
    .filter(Boolean);
}

/**
 * Parse a decimal size in MB from card metadata text (e.g. "~26.3 MB", "2.60 GB", "0 MB").
 * Returns null if no size figure is present.
 */
export function parseCardSizeMB(text) {
  const src = String(text || "");
  const gbMatch = src.match(/~?(\d+(?:,\d{3})*(?:\.\d+)?)\s*gb\b/i);
  if (gbMatch) {
    const val = Number(gbMatch[1].replace(/,/g, ""));
    if (Number.isFinite(val)) return Math.round(val * 1000 * 10) / 10;
  }
  const mbMatch = src.match(/~?(\d+(?:,\d{3})*(?:\.\d+)?)\s*mb\b/i);
  if (mbMatch) {
    const val = Number(mbMatch[1].replace(/,/g, ""));
    if (Number.isFinite(val)) return val;
  }
  return null;
}

/** Parse space/comma-separated backend tokens from `data-backend` (falling back to card text). */
export function parseBackendsAttr(attr, fallbackText = "") {
  const raw = String(attr || "").trim().toLowerCase();
  if (raw) {
    const tokens = raw.split(/[\s,]+/).filter((t) => t === "wasm" || t === "webgpu");
    if (tokens.length) return [...new Set(tokens)];
  }
  const lower = String(fallbackText || "").toLowerCase();
  const hasWebGPU = /\bwebgpu\b/.test(lower);
  const hasWasm = /\b(wasm|cpu|fallback|mediapipe|browser api|client-side|local)\b/.test(lower);
  if (hasWebGPU && hasWasm) return ["wasm", "webgpu"];
  if (hasWebGPU) return ["webgpu"];
  return ["wasm"];
}

/** Parse comma/whitespace-separated Hugging Face / runtime model IDs from `data-models`. */
export function parseModelsAttr(attr) {
  return String(attr || "")
    .split(/[\s,]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

/**
 * Match locally cached model identifiers (IndexedDB validation records + Cache Storage URLs)
 * against showcase card descriptors, returning the Set of cached card `href`s.
 */
export function matchCachedShowcases(cards, { recordModelIds = [], cacheUrls = [] } = {}) {
  const exactIds = new Set();
  const lowerIds = new Set();
  for (const id of recordModelIds) {
    if (typeof id !== "string" || !id.trim()) continue;
    const clean = id.trim();
    exactIds.add(clean);
    lowerIds.add(clean.toLowerCase());
  }
  const urls = cacheUrls.filter((u) => typeof u === "string" && u.length > 0);
  const matched = new Set();

  for (const card of cards || []) {
    const models = Array.isArray(card.models) ? card.models : parseModelsAttr(card.models);
    if (!models.length) continue;
    const hit = models.some((id) => {
      if (exactIds.has(id) || lowerIds.has(id.toLowerCase())) return true;
      const needle = `/${id}/`;
      const encoded = encodeURIComponent(id);
      return urls.some((u) => u.includes(needle) || u.includes(encoded));
    });
    if (hit && card.href) matched.add(card.href);
  }
  return matched;
}

/** Build the searchable haystack string for a showcase card descriptor. */
export function cardSearchHaystack(card) {
  const parts = [
    card.title,
    card.kicker,
    card.desc,
    Array.isArray(card.tags) ? card.tags.join(" ") : card.tags,
    card.href,
    card.cat,
    card.tier,
    Array.isArray(card.backends) ? card.backends.join(" ") : card.backends,
    Array.isArray(card.models) ? card.models.join(" ") : card.models,
  ];
  return parts.filter(Boolean).join(" ").toLowerCase();
}

/** Test whether a single showcase card matches `{ cat, q, tier }` + optional `cachedHrefs`. */
export function matchesShowcaseCard(card, { cat = "all", q = "", tier = "all" } = {}, { cachedHrefs } = {}) {
  if (!card) return false;
  const normCat = normalizeCategory(cat);
  if (normCat !== "all" && normalizeCategory(card.cat) !== normCat) return false;

  const normTier = normalizeTier(tier);
  if (normTier === "tier1") {
    const explicitTier = typeof card.tier === "string" ? card.tier.trim().toLowerCase() : "";
    const isTier1 = explicitTier
      ? explicitTier === "tier1"
      : (typeof card.sizeMB === "number" && Number.isFinite(card.sizeMB) && card.sizeMB <= TIER1_MAX_MB);
    if (!isTier1) return false;
  } else if (normTier === "wasm") {
    const backends = Array.isArray(card.backends) ? card.backends : parseBackendsAttr(card.backends);
    if (!backends.includes("wasm")) return false;
  } else if (normTier === "webgpu") {
    const backends = Array.isArray(card.backends) ? card.backends : parseBackendsAttr(card.backends);
    if (!backends.includes("webgpu")) return false;
  } else if (normTier === "cached") {
    const cached = cachedHrefs instanceof Set ? cachedHrefs : new Set(cachedHrefs || []);
    if (!cached.has(card.href)) return false;
  }

  const tokens = tokenizeShowcaseQuery(q);
  if (tokens.length) {
    const haystack = card._haystack || cardSearchHaystack(card);
    for (const tok of tokens) {
      if (!haystack.includes(tok)) return false;
    }
  }
  return true;
}

/** Filter an array of showcase card descriptors by `{ cat, q, tier }` and local cache state. */
export function filterShowcaseCards(cards, state = {}, options = {}) {
  return (cards || []).filter((card) => matchesShowcaseCard(card, state, options));
}

/** Format the live polite status text announced when gallery filters or search change. */
export function formatGalleryStatus({
  shown = 0,
  total = 0,
  cat = "all",
  q = "",
  tier = "all",
  cachedCount = 0,
} = {}) {
  const normCat = normalizeCategory(cat);
  const normTier = normalizeTier(tier);
  const cleanQ = String(q || "").trim();
  const catEntry = SHOWCASE_CATEGORIES.find((c) => c.id === normCat) || SHOWCASE_CATEGORIES[0];

  if (normCat === "all" && normTier === "all" && !cleanQ) {
    return `Showing all ${shown} visual showcases.`;
  }

  const parts = [`Showing ${shown} of ${total} ${catEntry.statusLabel}`];
  if (normTier !== "all") {
    parts.push(`filtered by ${tierFilterLabel(normTier, { cachedCount })}`);
  }
  if (cleanQ) {
    parts.push(`matching “${cleanQ}”`);
  }
  return `${parts.join(" ")}.`;
}
