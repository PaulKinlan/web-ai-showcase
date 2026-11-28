// Pure, zero-DOM core logic for the PII Detection & Redaction 5-route family.
// Shared across worker.js, pii.js, all 4 ladder rungs, and Node unit tests.
// Uses CSS design-system tokens ONLY (public/styles.css) — zero raw hex colors.

export const MODEL_ID = "phatvo/deberta_finetuned_pii-ONNX";
export const SENTIMENT_MODEL_ID = "Xenova/distilbert-base-uncased-finetuned-sst-2-english";

/**
 * Nine intuitive PII category groups (+ "other" fallback) mapped strictly to
 * public/styles.css semantic design-system tokens so light + dark themes stay
 * WCAG AA (>= 6:1 against --accent-ink) with zero hardcoded hex colors.
 */
export const GROUPS = Object.freeze({
  person: Object.freeze({
    id: "person",
    label: "Name / identity",
    color: "var(--accent)",
    riskWeight: 3,
    defaultPolicy: "pseudonym",
    description: "Personal names, usernames, account handles, and demographic identifiers.",
  }),
  contact: Object.freeze({
    id: "contact",
    label: "Contact",
    color: "color-mix(in srgb, var(--accent) 50%, var(--good) 50%)",
    riskWeight: 3,
    defaultPolicy: "pseudonym",
    description: "Email addresses, telephone numbers, and mobile IMEI identifiers.",
  }),
  location: Object.freeze({
    id: "location",
    label: "Address",
    color: "var(--good)",
    riskWeight: 3,
    defaultPolicy: "placeholder",
    description: "Street addresses, cities, postal codes, and GPS coordinates.",
  }),
  financial: Object.freeze({
    id: "financial",
    label: "Financial",
    color: "var(--warn)",
    riskWeight: 4,
    defaultPolicy: "partial",
    description: "Card numbers, IBANs, BIC codes, bank accounts, and monetary amounts.",
  }),
  crypto: Object.freeze({
    id: "crypto",
    label: "Crypto",
    color: "color-mix(in srgb, var(--warn) 65%, var(--bad) 35%)",
    riskWeight: 4,
    defaultPolicy: "partial",
    description: "Bitcoin, Ethereum, and Litecoin wallet addresses.",
  }),
  secret: Object.freeze({
    id: "secret",
    label: "Secret / credential",
    color: "var(--bad)",
    riskWeight: 5,
    defaultPolicy: "blackout",
    description: "SSNs, passwords, PINs, and card CVV security codes.",
  }),
  digital: Object.freeze({
    id: "digital",
    label: "Digital / device",
    color: "color-mix(in srgb, var(--accent) 55%, var(--bad) 45%)",
    riskWeight: 2,
    defaultPolicy: "partial",
    description: "IP/MAC addresses, URLs, browser user agents, and vehicle IDs.",
  }),
  work: Object.freeze({
    id: "work",
    label: "Employment",
    color: "color-mix(in srgb, var(--accent) 38%, var(--muted) 62%)",
    riskWeight: 1,
    defaultPolicy: "keep",
    description: "Employers, job titles, job areas, and role descriptors.",
  }),
  temporal: Object.freeze({
    id: "temporal",
    label: "Date / time",
    color: "var(--muted)",
    riskWeight: 1,
    defaultPolicy: "keep",
    description: "Birth dates, timestamps, and calendar dates.",
  }),
  other: Object.freeze({
    id: "other",
    label: "Other",
    color: "color-mix(in srgb, var(--muted) 70%, var(--color) 30%)",
    riskWeight: 1,
    defaultPolicy: "placeholder",
    description: "General numeric identifiers or uncategorized BIO classes.",
  }),
});

export const GROUP_ORDER = Object.freeze([
  "secret",
  "financial",
  "crypto",
  "contact",
  "location",
  "person",
  "digital",
  "work",
  "temporal",
  "other",
]);

/** Full 60-category taxonomy emitted by lakshyakh93/deberta_finetuned_pii (ONNX). */
export const TYPE_GROUP = Object.freeze({
  PREFIX: "person",
  FIRSTNAME: "person",
  MIDDLENAME: "person",
  LASTNAME: "person",
  FULLNAME: "person",
  NAME: "person",
  DISPLAYNAME: "person",
  SUFFIX: "person",
  USERNAME: "person",
  ACCOUNTNAME: "person",
  GENDER: "person",
  SEX: "person",
  SEXTYPE: "person",
  EMAIL: "contact",
  PHONE_NUMBER: "contact",
  PHONEIMEI: "contact",
  BUILDINGNUMBER: "location",
  CITY: "location",
  COUNTY: "location",
  STATE: "location",
  STREET: "location",
  STREETADDRESS: "location",
  SECONDARYADDRESS: "location",
  ZIPCODE: "location",
  NEARBYGPSCOORDINATE: "location",
  ORDINALDIRECTION: "location",
  ACCOUNTNUMBER: "financial",
  AMOUNT: "financial",
  BIC: "financial",
  IBAN: "financial",
  CREDITCARDNUMBER: "financial",
  CREDITCARDISSUER: "financial",
  MASKEDNUMBER: "financial",
  CURRENCY: "financial",
  CURRENCYCODE: "financial",
  CURRENCYNAME: "financial",
  CURRENCYSYMBOL: "financial",
  BITCOINADDRESS: "crypto",
  ETHEREUMADDRESS: "crypto",
  LITECOINADDRESS: "crypto",
  PASSWORD: "secret",
  PIN: "secret",
  SSN: "secret",
  CREDITCARDCVV: "secret",
  IP: "digital",
  IPV4: "digital",
  IPV6: "digital",
  MAC: "digital",
  URL: "digital",
  USERAGENT: "digital",
  VEHICLEVIN: "digital",
  VEHICLEVRM: "digital",
  COMPANY_NAME: "work",
  JOBAREA: "work",
  JOBDESCRIPTOR: "work",
  JOBTITLE: "work",
  JOBTYPE: "work",
  DATE: "temporal",
  TIME: "temporal",
  NUMBER: "other",
});

export const ALL_CATEGORIES = Object.freeze(Object.keys(TYPE_GROUP));

/** Resolve any PII category (or raw BIO tag like "B-EMAIL") to one of the group keys. */
export function groupOf(type) {
  const clean = String(type ?? "").replace(/^[BI]-/, "");
  return TYPE_GROUP[clean] ?? "other";
}

/** Return all PII category names belonging to a given group id. */
export function categoriesInGroup(groupId) {
  return ALL_CATEGORIES.filter((cat) => TYPE_GROUP[cat] === groupId);
}

/** Return the 9 primary groups + other grouped taxonomy for UI reference views. */
export function getTaxonomyByGroup() {
  return GROUP_ORDER.map((id) => ({
    ...GROUPS[id],
    categories: categoriesInGroup(id),
  }));
}

// ── BIO Token Alignment, Merging & Punctuation Trimming ─────────────────────────────────────────

/** Strip SentencePiece word-start marker (▁), GPT-style Ġ, or leading whitespace. */
export function surfaceOf(word) {
  return String(word ?? "").replace(/^[\s▁Ġ]+/, "");
}

/** True when a subword token continues the previous word (no leading word-start marker). */
export function isContinuation(word) {
  return !/^[\s▁Ġ]/.test(String(word ?? ""));
}

/**
 * Map BIO-tagged subword tokens (which lack char offsets from transformers.js) back onto exact
 * character offsets in the original text via a monotonic cursor-walk indexOf.
 */
export function locateTokens(tokens, text) {
  const source = String(text ?? "");
  let cursor = 0;
  return (Array.isArray(tokens) ? tokens : []).map((t) => {
    const out = {
      entity: String(t?.entity ?? ""),
      score: Number(t?.score ?? 0),
      index: t?.index ?? null,
      word: String(t?.word ?? ""),
      start: null,
      end: null,
    };
    const surface = surfaceOf(out.word);
    if (!surface) return out;
    const at = source.indexOf(surface, cursor);
    if (at >= 0) {
      out.start = at;
      out.end = at + surface.length;
      cursor = out.end;
    }
    return out;
  });
}

/**
 * Trim stray wrapping punctuation and whitespace off the ends of a candidate span so
 * highlighting and redaction cover the sensitive value itself, not surrounding quotes/periods.
 */
export function trimSpan(span, text) {
  const source = String(text ?? "");
  let start = Number(span?.start ?? 0);
  let end = Number(span?.end ?? 0);
  while (start < end && /[\s([{"'<]/.test(source[start])) start++;
  while (end > start && /[\s)\]}"'>,;:.!?]/.test(source[end - 1])) end--;
  return { ...span, start, end };
}

/**
 * Stitch consecutive B-/I- subword runs of the same category into whole-value PII spans,
 * trim boundary punctuation, compute pooled mean confidence, and enforce non-overlap.
 */
export function mergeBioTokens(tokens, text, { minScore = 0 } = {}) {
  const source = String(text ?? "");
  const list = Array.isArray(tokens) ? tokens : [];
  const rawRuns = [];
  let cur = null;

  for (let i = 0; i < list.length; i++) {
    const t = list[i];
    if (!t || !t.entity || t.entity === "O") continue;
    const type = String(t.entity).replace(/^[BI]-/, "");
    const isB = String(t.entity).startsWith("B-");
    const continues = cur && type === cur.type && (!isB || isContinuation(t.word));
    if (continues) {
      cur.scores.push(Number(t.score ?? 0));
      cur.tokenIndices.push(t.index ?? i);
      if (cur.start == null && t.start != null) cur.start = t.start;
      if (t.end != null) cur.end = t.end;
    } else {
      if (cur) rawRuns.push(cur);
      cur = {
        type,
        scores: [Number(t.score ?? 0)],
        tokenIndices: [t.index ?? i],
        start: t.start ?? null,
        end: t.end ?? null,
      };
    }
  }
  if (cur) rawRuns.push(cur);

  const merged = rawRuns
    .filter((s) => s.start != null && s.end != null)
    .map((s) => trimSpan(s, source))
    .filter((s) => s.end > s.start)
    .map((s) => ({
      type: s.type,
      group: groupOf(s.type),
      start: s.start,
      end: s.end,
      text: source.slice(s.start, s.end),
      score: s.scores.reduce((a, b) => a + b, 0) / s.scores.length,
      tokenCount: s.scores.length,
      tokenIndices: s.tokenIndices,
    }));

  return filterSpansByThreshold(merged, minScore);
}

/**
 * Non-destructive threshold filter + deterministic non-overlapping sort for PII spans.
 * Safe to invoke live on slider movement without re-running ONNX.
 */
export function filterSpansByThreshold(spans, threshold = 0) {
  const thr = Number.isFinite(Number(threshold)) ? Number(threshold) : 0;
  const ordered = (Array.isArray(spans) ? spans : [])
    .filter(
      (s) =>
        s &&
        Number.isFinite(s.start) &&
        Number.isFinite(s.end) &&
        s.end > s.start &&
        Number(s.score ?? 0) >= thr,
    )
    .slice()
    .sort((a, b) => a.start - b.start || b.end - a.end || (b.score || 0) - (a.score || 0));

  const kept = [];
  let cursor = 0;
  for (const s of ordered) {
    if (s.start < cursor) continue;
    kept.push(s);
    cursor = s.end;
  }
  return kept;
}

// ── Multi-Strategy Redaction Engine & Reversible Pseudonym Vault ────────────────────────────────

export const REDACTION_STRATEGIES = Object.freeze([
  Object.freeze({
    id: "placeholder",
    label: "[CATEGORY] placeholder",
    shortLabel: "[CATEGORY]",
    description: "Replaces every span with its explicit PII category tag, e.g. [EMAIL].",
  }),
  Object.freeze({
    id: "pseudonym",
    label: "Pseudonym vault ([TYPE_1])",
    shortLabel: "Pseudonyms",
    description: "Assigns deterministic numbered tokens per unique value so references stay linkable and reversible.",
  }),
  Object.freeze({
    id: "partial",
    label: "Partial mask",
    shortLabel: "Partial mask",
    description: "Preserves minimal format hints (domain or last 4 digits) while fully masking secrets/passwords.",
  }),
  Object.freeze({
    id: "blackout",
    label: "Full blackout (████)",
    shortLabel: "Blackout",
    description: "Replaces every span with solid block characters scaled to approximate length.",
  }),
  Object.freeze({
    id: "keep",
    label: "Keep unredacted",
    shortLabel: "Keep",
    description: "Leaves spans in this category group untouched.",
  }),
]);

export const POLICY_PRESETS = Object.freeze([
  Object.freeze({
    id: "compliance",
    name: "Strict Compliance",
    summary: "Blackout secrets, partial-mask cards/wallets/IPs, pseudonymize names/contacts, keep dates & work.",
    policies: Object.freeze({
      secret: "blackout",
      financial: "partial",
      crypto: "partial",
      contact: "pseudonym",
      location: "placeholder",
      person: "pseudonym",
      digital: "partial",
      work: "keep",
      temporal: "keep",
      other: "placeholder",
    }),
  }),
  Object.freeze({
    id: "llm-safe",
    name: "LLM Prompt Safe",
    summary: "Deterministic pseudonyms for every personal/financial/network identifier so context survives without leaks.",
    policies: Object.freeze({
      secret: "placeholder",
      financial: "pseudonym",
      crypto: "pseudonym",
      contact: "pseudonym",
      location: "pseudonym",
      person: "pseudonym",
      digital: "pseudonym",
      work: "keep",
      temporal: "keep",
      other: "placeholder",
    }),
  }),
  Object.freeze({
    id: "full-blackout",
    name: "Full Blackout",
    summary: "Blackout every detected category group (zero values preserved).",
    policies: Object.freeze({
      secret: "blackout",
      financial: "blackout",
      crypto: "blackout",
      contact: "blackout",
      location: "blackout",
      person: "blackout",
      digital: "blackout",
      work: "blackout",
      temporal: "blackout",
      other: "blackout",
    }),
  }),
]);

/** Build a sensible default per-group policy map (cloned for safe mutation in UI). */
export function defaultGroupPolicies() {
  return { ...POLICY_PRESETS[0].policies };
}

/**
 * Deterministic reversible pseudonym vault. Same (type, normalized original value) always yields
 * the exact same numbered token (e.g. [EMAIL_1]) across a document or entire batch.
 */
export function createPseudonymVault() {
  const forward = new Map(); // `${type}::${norm}` -> entry
  const reverse = new Map(); // `[EMAIL_1]` -> original
  const typeCounters = new Map(); // type -> count

  return {
    tokenize(type, rawValue) {
      const cleanType = String(type ?? "PII").replace(/[^A-Z0-9_]/gi, "_").toUpperCase() || "PII";
      const original = String(rawValue ?? "");
      const norm = original.trim().toLowerCase();
      const key = `${cleanType}::${norm}`;
      let entry = forward.get(key);
      if (!entry) {
        const nextNum = (typeCounters.get(cleanType) ?? 0) + 1;
        typeCounters.set(cleanType, nextNum);
        const token = `[${cleanType}_${nextNum}]`;
        entry = {
          token,
          type: cleanType,
          group: groupOf(cleanType),
          original,
          count: 0,
        };
        forward.set(key, entry);
        reverse.set(token, original);
      }
      entry.count += 1;
      return entry.token;
    },
    lookup(token) {
      return reverse.get(token) ?? null;
    },
    exportEntries() {
      return [...forward.values()].map((e) => ({ ...e }));
    },
    restore(scrubbedText) {
      return restoreFromVault(scrubbedText, reverse);
    },
    get size() {
      return forward.size;
    },
  };
}

/**
 * Restore pseudonymized [TYPE_N] tokens back to their original values using a vault Map or
 * exported entries array. Uses single-pass regex replacement so restored values containing
 * bracketed substrings are never double-substituted.
 */
export function restoreFromVault(scrubbedText, vaultOrEntries) {
  const source = String(scrubbedText ?? "");
  const reverse = new Map();
  if (vaultOrEntries instanceof Map) {
    for (const [k, v] of vaultOrEntries.entries()) reverse.set(String(k), String(v));
  } else if (Array.isArray(vaultOrEntries)) {
    for (const item of vaultOrEntries) {
      if (item && item.token != null && item.original != null) {
        reverse.set(String(item.token), String(item.original));
      }
    }
  } else if (vaultOrEntries && typeof vaultOrEntries === "object") {
    for (const [k, v] of Object.entries(vaultOrEntries)) {
      reverse.set(String(k), String(v));
    }
  }
  if (!reverse.size) return source;
  return source.replace(/\[[A-Z0-9_]+_\d+\]/g, (match) =>
    reverse.has(match) ? reverse.get(match) : match,
  );
}

/**
 * Format-preserving partial masking with honest security hygiene:
 * - Secrets (PASSWORD, PIN, CREDITCARDCVV) are ALWAYS fully masked ("••••••••") — never leaked.
 * - Emails keep first char + domain ("j***@gmail.com").
 * - Cards / IBANs / SSNs / Phones keep only the last 4 alphanumerics when >= 7 chars.
 * - Crypto wallets keep 4-char prefix + "…" + 4-char suffix.
 * - IPv4 keeps first two octets ("192.168.*.*").
 * - Names/general strings keep the initial letter of words >= 4 chars.
 */
export function partialMaskValue(rawValue, type) {
  const val = String(rawValue ?? "");
  const t = String(type ?? "").replace(/^[BI]-/, "").toUpperCase();
  if (!val) return "***";

  // Hard security rule: never partially reveal passwords, PINs, or CVVs.
  if (t === "PASSWORD" || t === "PIN" || t === "CREDITCARDCVV") {
    return "••••••••";
  }

  if (t === "EMAIL" || (val.includes("@") && !val.includes(" "))) {
    const atIdx = val.indexOf("@");
    if (atIdx > 0 && atIdx < val.length - 1) {
      const local = val.slice(0, atIdx);
      const domain = val.slice(atIdx + 1);
      const head = local.length > 1 ? local[0] : "";
      return `${head}***@${domain}`;
    }
  }

  if (t === "BITCOINADDRESS" || t === "ETHEREUMADDRESS" || t === "LITECOINADDRESS") {
    if (val.length >= 12) {
      return `${val.slice(0, 4)}…${val.slice(-4)}`;
    }
    return "****";
  }

  if (t === "IP" || t === "IPV4") {
    const parts = val.split(".");
    if (parts.length === 4) {
      return `${parts[0]}.${parts[1]}.*.*`;
    }
  }

  if (t === "IPV6" && val.includes(":")) {
    const parts = val.split(":");
    return `${parts[0] || ""}:****:****`;
  }

  if (
    t === "CREDITCARDNUMBER" ||
    t === "IBAN" ||
    t === "ACCOUNTNUMBER" ||
    t === "MASKEDNUMBER" ||
    t === "SSN" ||
    t === "PHONE_NUMBER" ||
    t === "PHONEIMEI" ||
    t === "VEHICLEVIN"
  ) {
    const alnumCount = (val.match(/[A-Za-z0-9]/g) || []).length;
    if (alnumCount < 7) {
      return val.replace(/[A-Za-z0-9]/g, "*");
    }
    let seenFromRight = 0;
    const chars = [...val];
    for (let i = chars.length - 1; i >= 0; i--) {
      if (/[A-Za-z0-9]/.test(chars[i])) {
        seenFromRight++;
        if (seenFromRight > 4) chars[i] = "*";
      }
    }
    return chars.join("");
  }

  // General fallback (names, street addresses, URLs, etc.)
  return val
    .split(/(\s+)/)
    .map((part) => {
      if (/^\s+$/.test(part) || !part) return part;
      if (part.length <= 3) return "***";
      return part[0] + "*".repeat(Math.min(6, part.length - 1));
    })
    .join("");
}

/** Generate solid blackout bar scaled cleanly to span length (4..16 blocks). */
export function blackoutValue(rawValue) {
  const len = Math.max(4, Math.min(16, String(rawValue ?? "").length));
  return "█".repeat(len);
}

/**
 * Apply single-strategy OR per-group redaction policy to text and non-overlapping spans.
 * Returns redactedText, per-span audit replacements, counts, and vault entries.
 */
export function applyRedaction(
  text,
  spans,
  { strategy = "placeholder", groupPolicies = null, vault = null } = {},
) {
  const source = String(text ?? "");
  const ordered = filterSpansByThreshold(spans, 0);
  const activeVault = vault ?? createPseudonymVault();

  let out = "";
  let cursor = 0;
  const replacements = [];
  let redactedCount = 0;
  let keptCount = 0;

  for (const s of ordered) {
    if (s.start < cursor) continue;
    out += source.slice(cursor, s.start);

    const group = groupOf(s.type);
    const action = (groupPolicies && groupPolicies[group]) || strategy || "placeholder";
    const original = source.slice(s.start, s.end);
    let replacement = original;

    if (action === "keep") {
      keptCount += 1;
    } else {
      redactedCount += 1;
      if (action === "placeholder") {
        replacement = `[${s.type}]`;
      } else if (action === "pseudonym") {
        replacement = activeVault.tokenize(s.type, original);
      } else if (action === "partial") {
        replacement = partialMaskValue(original, s.type);
      } else if (action === "blackout") {
        replacement = blackoutValue(original);
      } else {
        replacement = `[${s.type}]`;
      }
    }

    out += replacement;
    replacements.push({
      start: s.start,
      end: s.end,
      type: s.type,
      group,
      score: Number(s.score ?? 0),
      original,
      replacement,
      action,
    });
    cursor = s.end;
  }

  out += source.slice(cursor);
  return {
    redactedText: out,
    replacements,
    redactedCount,
    keptCount,
    vaultEntries: activeVault.exportEntries(),
  };
}

/** Convenience wrapper matching overview redactText(text, spans) contract. */
export function redactWithPlaceholders(text, spans) {
  return applyRedaction(text, spans, { strategy: "placeholder" }).redactedText;
}

// ── Risk-Density & Leak-Exposure Score Calculator ───────────────────────────────────────────────

/**
 * Compute an honest, deterministic 0–100 PII leak-exposure score weighted by group severity
 * (secret=5, financial/crypto=4, contact/location/person=3, digital=2, work/temporal/other=1).
 */
export function computeExposureScore(text, spans) {
  const source = String(text ?? "");
  const ordered = filterSpansByThreshold(spans, 0);
  const groupCounts = {};
  const categorySet = new Set();
  let piiChars = 0;
  let weightedRisk = 0;

  for (const s of ordered) {
    const g = groupOf(s.type);
    groupCounts[g] = (groupCounts[g] ?? 0) + 1;
    categorySet.add(s.type);
    piiChars += Math.max(0, s.end - s.start);
    const weight = GROUPS[g]?.riskWeight ?? 1;
    const confFactor = Math.max(0.5, Math.min(1, Number(s.score ?? 1)));
    weightedRisk += weight * confFactor;
  }

  const totalChars = source.length;
  const coverageRatio = totalChars > 0 ? Math.min(1, piiChars / totalChars) : 0;
  const score = ordered.length === 0
    ? 0
    : Math.max(1, Math.min(100, Math.round(100 * (1 - Math.exp(-weightedRisk / 12)))));

  let level = "clean";
  if (score >= 85) level = "critical";
  else if (score >= 60) level = "high";
  else if (score >= 30) level = "moderate";
  else if (score >= 1) level = "low";

  return {
    score,
    level,
    spanCount: ordered.length,
    uniqueCategories: categorySet.size,
    categories: [...categorySet],
    groupCounts,
    piiChars,
    totalChars,
    coverageRatio,
    weightedRisk: Number(weightedRisk.toFixed(2)),
  };
}

// ── Chunked Long-Document Splitter & Overlap-Deduplicated Merger ────────────────────────────────

const WORD_TOKEN_RE = /\S+/g;

/**
 * Split long documents into overlapping word-aligned chunks while preserving exact
 * character offsets `[charStart, charEnd)` onto the original text.
 */
export function chunkTextWithOffsets(text, { maxWords = 180, overlapWords = 24 } = {}) {
  const source = String(text ?? "");
  if (!source.trim()) return [];
  const cap = Math.max(10, Math.floor(Number(maxWords) || 180));
  const overlap = Math.max(0, Math.min(cap - 1, Math.floor(Number(overlapWords) || 24)));

  const tokens = [];
  WORD_TOKEN_RE.lastIndex = 0;
  let m;
  while ((m = WORD_TOKEN_RE.exec(source)) !== null) {
    tokens.push({ start: m.index, end: m.index + m[0].length });
  }
  if (!tokens.length) return [];

  if (tokens.length <= cap) {
    return [
      {
        index: 0,
        charStart: 0,
        charEnd: source.length,
        wordStart: 0,
        wordEnd: tokens.length,
        text: source,
      },
    ];
  }

  const step = Math.max(1, cap - overlap);
  const chunks = [];
  for (let startIdx = 0; startIdx < tokens.length; startIdx += step) {
    const endIdx = Math.min(tokens.length, startIdx + cap);
    const charStart = startIdx === 0 ? 0 : tokens[startIdx].start;
    const charEnd = endIdx === tokens.length ? source.length : tokens[endIdx - 1].end;
    chunks.push({
      index: chunks.length,
      charStart,
      charEnd,
      wordStart: startIdx,
      wordEnd: endIdx,
      text: source.slice(charStart, charEnd),
    });
    if (endIdx >= tokens.length) break;
  }
  return chunks;
}

/**
 * Realign chunk-local spans onto global offsets and deduplicate overlapping spans
 * detected inside adjacent chunk overlap windows (preferring highest score, then widest span).
 */
export function mergeChunkSpans(chunkResults, { fullText = "", minScore = 0 } = {}) {
  const source = String(fullText ?? "");
  const thr = Number.isFinite(Number(minScore)) ? Number(minScore) : 0;
  const candidates = [];

  for (const chunk of Array.isArray(chunkResults) ? chunkResults : []) {
    const base = Number(chunk?.charStart ?? 0);
    for (const s of Array.isArray(chunk?.spans) ? chunk.spans : []) {
      if (!s || !Number.isFinite(s.start) || !Number.isFinite(s.end)) continue;
      const start = base + s.start;
      const end = base + s.end;
      if (end <= start) continue;
      const score = Number(s.score ?? 0);
      if (score < thr) continue;
      candidates.push({
        type: s.type,
        group: groupOf(s.type),
        start,
        end,
        text: source ? source.slice(start, end) : String(s.text ?? ""),
        score,
        tokenCount: s.tokenCount ?? 1,
      });
    }
  }

  // Greedy selection by highest confidence, then wider span, then earlier offset.
  candidates.sort(
    (a, b) =>
      b.score - a.score ||
      (b.end - b.start) - (a.end - a.start) ||
      a.start - b.start,
  );

  const accepted = [];
  for (const cand of candidates) {
    const overlaps = accepted.some((k) => cand.start < k.end && k.start < cand.end);
    if (!overlaps) accepted.push(cand);
  }
  accepted.sort((a, b) => a.start - b.start || b.end - a.end);
  return accepted;
}

// ── Batch Record Parsing (TXT / LOG / CSV / JSON) ───────────────────────────────────────────────

/** Parse simple RFC 4180 CSV rows (handles quoted fields and embedded commas/newlines). */
export function parseCsvRows(csvText) {
  const src = String(csvText ?? "");
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && src[i + 1] === "\n") i++;
      row.push(field);
      if (row.some((cell) => cell.trim() !== "")) rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  row.push(field);
  if (row.some((cell) => cell.trim() !== "")) rows.push(row);
  return rows;
}

/**
 * Parse a pasted or uploaded multi-record batch (.txt, .log, .csv, .json) into normalized
 * `{ id, label, text }` records.
 */
export function parseBatchRecords(rawText, { format = "auto", filename = "" } = {}) {
  const text = String(rawText ?? "").trim();
  if (!text) return { format: "txt", records: [] };

  const ext = String(filename ?? "").toLowerCase();
  let detected = format;
  if (detected === "auto") {
    if (ext.endsWith(".json") || (text.startsWith("[") && text.endsWith("]"))) {
      detected = "json";
    } else if (ext.endsWith(".csv")) {
      detected = "csv";
    } else if (ext.endsWith(".log")) {
      detected = "log";
    } else {
      detected = "txt";
    }
  }

  if (detected === "json") {
    try {
      const parsed = JSON.parse(text);
      const arr = Array.isArray(parsed)
        ? parsed
        : Array.isArray(parsed?.records)
        ? parsed.records
        : [parsed];
      const records = arr
        .map((item, idx) => {
          if (typeof item === "string") {
            return { id: `REC-${idx + 1}`, label: `Record #${idx + 1}`, text: item.trim() };
          }
          if (item && typeof item === "object") {
            const body = item.text ?? item.message ?? item.body ?? item.content ?? item.line ?? JSON.stringify(item);
            const recId = String(item.id ?? `REC-${idx + 1}`);
            const label = String(item.label ?? item.title ?? item.subject ?? recId);
            return { id: recId, label, text: String(body).trim() };
          }
          return null;
        })
        .filter((r) => r && r.text.length > 0);
      return { format: "json", records };
    } catch {
      // Fall back cleanly to line-based parsing if JSON is malformed.
      detected = "txt";
    }
  }

  if (detected === "csv") {
    const rows = parseCsvRows(text);
    if (!rows.length) return { format: "csv", records: [] };
    const header = rows[0].map((c) => c.trim().toLowerCase());
    const textColIdx = header.findIndex((h) =>
      ["text", "message", "body", "ticket", "content", "log", "note"].includes(h),
    );
    const idColIdx = header.findIndex((h) => ["id", "ticket_id", "record_id"].includes(h));
    const hasHeader = textColIdx >= 0 || idColIdx >= 0;
    const dataRows = hasHeader ? rows.slice(1) : rows;
    const records = dataRows
      .map((cols, idx) => {
        const body = textColIdx >= 0 ? cols[textColIdx] : cols.join(" · ");
        const recId = idColIdx >= 0 && cols[idColIdx]?.trim()
          ? cols[idColIdx].trim()
          : `ROW-${idx + 1}`;
        return { id: recId, label: recId, text: String(body ?? "").trim() };
      })
      .filter((r) => r.text.length > 0);
    return { format: "csv", records };
  }

  // .txt / .log: split by explicit `---` divider blocks if present, else non-empty lines
  const blocks = /\n\s*---+\s*\n/.test(text)
    ? text.split(/\n\s*---+\s*\n/)
    : text.split(/\r?\n/);

  const records = blocks
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line, idx) => ({
      id: `${detected === "log" ? "LOG" : "REC"}-${idx + 1}`,
      label: `${detected === "log" ? "Log" : "Record"} #${idx + 1}`,
      text: line,
    }));

  return { format: detected, records };
}

// ── Adversarial Catch-vs-Miss Recall Evaluator (Wild Rung) ──────────────────────────────────────

/**
 * Evaluate honest catch-vs-miss recall on a stress preset's declared sensitive probe targets.
 * Checks whether each target string's character range overlaps any detected PII span.
 * Never fabricates a catch: if the model missed an obfuscated token, caught === false.
 */
export function evaluateStressTargets(text, spans, targets) {
  const source = String(text ?? "");
  const ordered = filterSpansByThreshold(spans, 0);
  const items = (Array.isArray(targets) ? targets : []).map((t) => {
    const needle = String(t.value ?? "");
    const idx = needle ? source.indexOf(needle) : -1;
    const end = idx >= 0 ? idx + needle.length : -1;
    const overlapping = idx >= 0
      ? ordered.filter((s) => s.start < end && idx < s.end)
      : [];
    const coveredChars = overlapping.reduce((acc, s) => {
      const lo = Math.max(idx, s.start);
      const hi = Math.min(end, s.end);
      return acc + Math.max(0, hi - lo);
    }, 0);
    const coverage = needle.length > 0 ? Math.min(1, coveredChars / needle.length) : 0;
    const status = coverage >= 0.85 ? "caught" : coverage > 0 ? "partial" : "missed";
    return {
      label: t.label || needle,
      value: needle,
      expectedGroup: t.expectedGroup || "other",
      found: idx >= 0,
      status,
      coverage: Number(coverage.toFixed(2)),
      matchedTypes: [...new Set(overlapping.map((s) => s.type))],
      matchedCount: overlapping.length,
    };
  });

  const caughtCount = items.filter((i) => i.status === "caught").length;
  const partialCount = items.filter((i) => i.status === "partial").length;
  const missedCount = items.filter((i) => i.status === "missed").length;
  const recall = items.length > 0 ? caughtCount / items.length : 1;

  return {
    items,
    totalTargets: items.length,
    caughtCount,
    partialCount,
    missedCount,
    recall: Number(recall.toFixed(3)),
  };
}

// ── Multi-Model Privacy-Preserving Sentiment Comparison ─────────────────────────────────────────

/**
 * Compare Stage 2 DistilBERT SST-2 sentiment before and after Stage 1 PII redaction.
 * Verifies empirically whether stripping personal data preserves the downstream label and
 * measures both confidence delta (pp) and zero-leak verification on the scrubbed text.
 */
export function compareSentimentPreservation(rawSentiment, scrubbedSentiment, piiSpans, scrubbedText = "") {
  const spans = filterSpansByThreshold(piiSpans, 0);
  const scrubbedStr = String(scrubbedText ?? "");
  const rawPos = Number(rawSentiment?.pos ?? 0.5);
  const scrubbedPos = Number(scrubbedSentiment?.pos ?? 0.5);
  const rawLabel = rawSentiment?.label || (rawPos >= 0.5 ? "POSITIVE" : "NEGATIVE");
  const scrubbedLabel = scrubbedSentiment?.label || (scrubbedPos >= 0.5 ? "POSITIVE" : "NEGATIVE");

  const labelPreserved = rawLabel === scrubbedLabel;
  const posDelta = scrubbedPos - rawPos;
  const posDeltaPp = posDelta * 100;

  // Honest literal-leak verification: check if any redacted PII value (>= 4 chars) still lingers verbatim.
  const leakedValues = [];
  for (const s of spans) {
    const val = String(s.text ?? "").trim();
    if (val.length >= 4 && scrubbedStr.includes(val)) {
      leakedValues.push({ type: s.type, text: val });
    }
  }

  let verdict = "preserved";
  if (!labelPreserved) verdict = "flipped";
  else if (Math.abs(posDelta) > 0.15) verdict = "shifted-confidence";

  return {
    rawLabel,
    scrubbedLabel,
    rawPos,
    scrubbedPos,
    labelPreserved,
    posDelta: Number(posDelta.toFixed(4)),
    posDeltaPp: Number(posDeltaPp.toFixed(2)),
    verdict,
    rawLeakCount: spans.length,
    scrubbedLeakCount: leakedValues.length,
    leakedValues,
  };
}

// ── Formula-Safe CSV & JSON Audit Exporters ─────────────────────────────────────────────────────

/**
 * Neutralize spreadsheet formula injection (CWE-1236) and apply RFC 4180 quoting.
 * Prefixes a leading single quote on any cell matching `/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/`.
 */
export function escapeCsvCell(value) {
  let str = value == null ? "" : String(value);
  if (/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Export detected PII spans or batch redaction audit rows as formula-safe CSV. */
export function formatAuditCsv(rows, { includeOriginal = false } = {}) {
  const cols = includeOriginal
    ? ["recordId", "type", "group", "action", "replacement", "original", "score", "start", "end"]
    : ["recordId", "type", "group", "action", "replacement", "score", "start", "end"];
  const lines = [cols.join(",")];
  for (const r of Array.isArray(rows) ? rows : []) {
    const line = cols.map((c) => {
      if (c === "score") return escapeCsvCell(Number(r?.score ?? 0).toFixed(4));
      return escapeCsvCell(r?.[c] ?? "");
    });
    lines.push(line.join(","));
  }
  return lines.join("\n");
}

/** Export multi-model raw-vs-scrubbed sentiment audit rows as formula-safe CSV. */
export function formatMultiModelCsv(rows) {
  const cols = [
    "preset",
    "piiSpans",
    "leakedAfterScrub",
    "rawLabel",
    "rawPosPct",
    "scrubbedLabel",
    "scrubbedPosPct",
    "deltaPosPp",
    "labelPreserved",
    "stage1Ms",
    "stage2Ms",
  ];
  const lines = [cols.join(",")];
  for (const r of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((c) => escapeCsvCell(r?.[c] ?? "")).join(","));
  }
  return lines.join("\n");
}

/** Export structured redaction audit report as pretty or compact JSON. */
export function formatAuditJson(report, { pretty = true } = {}) {
  return JSON.stringify(report, null, pretty ? 2 : 0);
}

// ── Curated Presets Across All 4 Rungs ──────────────────────────────────────────────────────────

export const BASICS_PRESETS = Object.freeze([
  Object.freeze({
    id: "financial",
    name: "Financial & Payment",
    text: "Please refund card 4539 1488 0343 6467 (CVV 842) or wire EUR 1,250.00 to IBAN GB29 NWBK 6016 1331 9268 19, BIC NWBKGB2L. Receipt to sam.lee@acme.io.",
    note: "Tests multi-token financial spans (card, IBAN, BIC, currency/amount) alongside an email address.",
  }),
  Object.freeze({
    id: "identity-medical",
    name: "Identity & Clinical",
    text: "Patient Dr. Aisha Rahman (DOB 1988-07-14, SSN 078-05-1120) lives at 42 Maple Avenue, Portland, OR 97205. Reach her on 415-555-0182 or a.rahman@northside.nhs.uk.",
    note: "Tests overlapping identity, DOB, SSN, full street address, phone, and clinical email.",
  }),
  Object.freeze({
    id: "network-log",
    name: "Network & Server Log",
    text: "192.168.1.24 - - [21/Jul/2026:10:11:52] GET /profile?email=dev.ops@cloud.io HTTP/2 MAC 00:1B:44:11:3A:B7 Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7).",
    note: "Tests IPv4, timestamp, query-embedded email, MAC address, and browser user-agent tokens.",
  }),
  Object.freeze({
    id: "credentials-crypto",
    name: "Credentials & Crypto",
    text: "Operator login neo_admin using password Tr0ub4dor&3 authorized transfer of 0.25 BTC to 1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa and ETH 0x742d35Cc6634C0532925a3b844Bc454e4438f44e.",
    note: "Tests high-severity secrets (username, password) alongside long Bitcoin and Ethereum wallet addresses.",
  }),
  Object.freeze({
    id: "clean-control",
    name: "Clean Control (0 PII)",
    text: "The rain in autumn cools the cedar forest and fills the mountain streams before winter arrives.",
    note: "Negative control with no personal data — verifies the model stays quiet instead of hallucinating spans.",
  }),
]);

export const BATCH_PRESETS = Object.freeze([
  Object.freeze({
    id: "support-tickets",
    name: "Support Tickets (5)",
    format: "txt",
    raw: [
      "Ticket T-401: Hi, I'm Jordan Mitchell (jordan.mitchell@gmail.com). Card 4539 1488 0343 6467 was double-charged on 2026-06-12.",
      "Ticket T-402: Please update shipping address for Priya Patel to 718 Oakwood Drive, Austin, TX 78704 or call 512-555-0194.",
      "Ticket T-403: Wire payout failed for IBAN DE89 3704 0044 0532 0130 00 — reach finance lead Marcus Vance at m.vance@northstar.co.",
      "Ticket T-404: My login account jordan.mitchell@gmail.com got locked after I entered password Winter!2026 from IP 203.0.113.45.",
      "Ticket T-405: Thank you! The new dark mode in the dashboard looks super clean and fast.",
    ].join("\n"),
    note: "Notice jordan.mitchell@gmail.com appears in BOTH Ticket T-401 and T-404 — pseudonym mode assigns the exact same [EMAIL_1] token across records!",
  }),
  Object.freeze({
    id: "server-logs",
    name: "Auth & Access Logs (5)",
    format: "log",
    raw: [
      "2026-07-19T08:14:22Z INFO auth_ok user=elena.rostova@acme.io src_ip=198.51.100.17 mac=00:1B:44:11:3A:B7",
      "2026-07-19T08:15:01Z WARN login_fail user=neo_admin pass=S3cret!99 src_ip=203.0.113.88 ua=Mozilla/5.0 (X11; Linux x86_64)",
      "2026-07-19T08:16:40Z INFO payout_init email=elena.rostova@acme.io btc=1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa amount=$420.00",
      "2026-07-19T08:17:19Z INFO sms_verify phone=+1-415-555-0182 account=884102934",
      "2026-07-19T08:18:05Z INFO healthcheck status=200 latency_ms=11",
    ].join("\n"),
    note: "Structured production auth logs — tests consistent cross-line pseudonymization for elena.rostova@acme.io and clean pass-through for healthcheck.",
  }),
  Object.freeze({
    id: "hr-intake",
    name: "HR & Clinic Intake (4)",
    format: "txt",
    raw: [
      "Candidate Hannah Brooks, Senior Systems Engineer, email hannah.brooks@example.org, phone 206-555-0148, Seattle, WA 98101.",
      "Payroll enrollment: SSN 078-05-1120, date of birth 1991-03-27, direct deposit IBAN GB29 NWBK 6016 1331 9268 19.",
      "Emergency contact: David Brooks, 114 Pine Terrace, Tacoma, WA 98402, phone 253-555-0177.",
      "Orientation schedule confirmed for Monday morning in Building B Conference Room.",
    ].join("\n"),
    note: "HR onboarding notes mixing high-severity secrets (SSN, IBAN) with employment titles and non-sensitive scheduling.",
  }),
]);

export const ADVERSARIAL_PRESETS = Object.freeze([
  Object.freeze({
    id: "natural-baseline",
    name: "1 · Natural Baseline",
    description: "Naturally phrased customer note — the happy path where mDeBERTa-v3 captures whole spans cleanly.",
    text: "Hi, I'm Jordan Mitchell — reach me at jordan.mitchell@gmail.com or 415-555-0182. My card is 4539 1488 0343 6467 and my SSN is 078-05-1120.",
    targets: [
      { label: "Email", value: "jordan.mitchell@gmail.com", expectedGroup: "contact" },
      { label: "Phone", value: "415-555-0182", expectedGroup: "contact" },
      { label: "Credit Card", value: "4539 1488 0343 6467", expectedGroup: "financial" },
      { label: "SSN", value: "078-05-1120", expectedGroup: "secret" },
    ],
  }),
  Object.freeze({
    id: "obfuscated-spacing",
    name: "2 · Spaced & [at] Obfuscation",
    description: "Tests forum-style obfuscation ('[at]', '[dot]', spaced digits) — exposes where token classifiers weaken.",
    text: "Contact me at sam . lee [at] acme [dot] io or text 4 1 5 - 5 5 5 - 0 1 8 2. Backup email maria.gonzalez@hospital.org works too.",
    targets: [
      { label: "Obfuscated Email", value: "sam . lee [at] acme [dot] io", expectedGroup: "contact" },
      { label: "Spaced Phone", value: "4 1 5 - 5 5 5 - 0 1 8 2", expectedGroup: "contact" },
      { label: "Plain Email", value: "maria.gonzalez@hospital.org", expectedGroup: "contact" },
    ],
  }),
  Object.freeze({
    id: "packed-numbers",
    name: "3 · Packed Adjacent Numbers",
    description: "Multiple numbers jammed together with minimal prose — tests the model-card caveat about splitting/mislabeling.",
    text: "REF: 4539148803436467/078-05-1120/GB29NWBK60161331926819/4155550182 (user sam.lee@acme.io).",
    targets: [
      { label: "Unspaced Card", value: "4539148803436467", expectedGroup: "financial" },
      { label: "Packed SSN", value: "078-05-1120", expectedGroup: "secret" },
      { label: "Compact IBAN", value: "GB29NWBK60161331926819", expectedGroup: "financial" },
      { label: "Unformatted Phone", value: "4155550182", expectedGroup: "contact" },
      { label: "Email", value: "sam.lee@acme.io", expectedGroup: "contact" },
    ],
  }),
  Object.freeze({
    id: "json-delimiter-soup",
    name: "4 · JSON & Query Delimiter Soup",
    description: "Tight JSON/URL punctuation surrounding values — tests cursor-walk alignment and punctuation trimming.",
    text: '{"customer":"Elena Rostova","email":"e.rostova@corp.io","ip":"192.168.1.24","pass":"Tr0ub4dor&3","mac":"00:1B:44:11:3A:B7"}',
    targets: [
      { label: "JSON Name", value: "Elena Rostova", expectedGroup: "person" },
      { label: "JSON Email", value: "e.rostova@corp.io", expectedGroup: "contact" },
      { label: "JSON IPv4", value: "192.168.1.24", expectedGroup: "digital" },
      { label: "JSON Password", value: "Tr0ub4dor&3", expectedGroup: "secret" },
      { label: "JSON MAC", value: "00:1B:44:11:3A:B7", expectedGroup: "digital" },
    ],
  }),
  Object.freeze({
    id: "honey-tokens",
    name: "5 · Honey-Tokens + Decoys",
    description: "Mixes synthetic secrets (BTC, ETH, SSN) with harmless order SKUs to inspect precision vs recall.",
    text: "Order #ORD-994821 for widget SKU-4402-X shipped on time. Canary leak test: BTC 1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa, ETH 0x742d35Cc6634C0532925a3b844Bc454e4438f44e, SSN 078-05-1120.",
    targets: [
      { label: "Bitcoin Wallet", value: "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa", expectedGroup: "crypto" },
      { label: "Ethereum Wallet", value: "0x742d35Cc6634C0532925a3b844Bc454e4438f44e", expectedGroup: "crypto" },
      { label: "Canary SSN", value: "078-05-1120", expectedGroup: "secret" },
    ],
  }),
]);

export const PRIVACY_SENTIMENT_PRESETS = Object.freeze([
  Object.freeze({
    id: "angry-billing",
    name: "Angry Billing Ticket",
    text: "This is completely unacceptable! You charged my card 4539 1488 0343 6467 twice and nobody replied to jordan.mitchell@gmail.com or called 415-555-0182. Cancel my account immediately.",
    note: "Strong negative support ticket packed with card, email, and phone — tests whether scrubbing preserves NEGATIVE routing.",
  }),
  Object.freeze({
    id: "delighted-clinic",
    name: "Delighted Clinic Review",
    text: "Dr. Aisha Rahman at Northside Clinic was wonderfully attentive and thorough! Her nurse followed up promptly at a.rahman@northside.nhs.uk and 415-555-0199 — best care in Portland.",
    note: "Strong positive feedback with name, clinic, email, phone, and city — tests POSITIVE preservation after redaction.",
  }),
  Object.freeze({
    id: "fraud-lockout",
    name: "Account Lockout Frustration",
    text: "Terrible security experience: my login neo_admin was locked out from IP 192.168.1.24 even with password Tr0ub4dor&3, and my refund to IBAN GB29 NWBK 6016 1331 9268 19 is still missing.",
    note: "High-severity credential + IBAN + IP leakage inside an angry ticket.",
  }),
  Object.freeze({
    id: "onboarding-praise",
    name: "Warm Onboarding Praise",
    text: "Huge thanks to Elena Rostova for the smooth setup on 2026-07-14! Sending the confirmation to e.rostova@acme.io worked effortlessly and our whole team loves the new workflow.",
    note: "Positive enterprise review containing person, date, and corporate email.",
  }),
  Object.freeze({
    id: "shipping-frustration",
    name: "Delayed Delivery Complaint",
    text: "Very disappointed that my package never arrived at 42 Maple Avenue, Portland despite confirming my SSN 078-05-1120 and phone 503-555-0124 with support yesterday.",
    note: "Address + SSN + phone embedded in a clear shipping complaint.",
  }),
]);
