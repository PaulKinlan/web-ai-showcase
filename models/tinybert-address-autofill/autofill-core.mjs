// Pure, zero-DOM core logic for Firefox TinyBERT Address Autofill (rolf-mozilla/tinybert-address-autofill).
// Shared across worker.js, autofill-client.js, all 5 HTML routes, and Node 22 unit tests.
//
// Grounded Hugging Face metadata (verified from /api/models/rolf-mozilla/tinybert-address-autofill?blobs=true):
//   Repo:       rolf-mozilla/tinybert-address-autofill (v0.2.2, MPL-2.0, strip_type_marker=True)
//   Base:       huawei-noah/TinyBERT_General_4L_312D (4 layers, hidden 312, intermediate 1200, 12 heads, 30,522 vocab)
//   Task:       text-classification (BertForSequenceClassification, 66-class form field classification)
//   ONNX:       onnx/model_quantized.onnx (14,601,388 B) + tokenizer.json (711,494 B) +
//               config.json (4,206 B) + tokenizer_config.json (1,434 B) = 15,318,522 B (15.32 MB decimal)
//   Runtime:    Transformers.js 3.7.5 (shared ../../lib/webai.js), CPU WASM q8
//
// Stage 2 Multi-Model companion (reuses built ../bert-small-pii-detection/worker.js):
//   Upstream:   gravitee-io/bert-small-pii-detection (Apache-2.0)
//   ONNX:       onnx-community/bert-small-pii-detection-ONNX (28.75 MB q8 WASM, 49 BIO labels / 24 PII entity types)
//   Combined:   15.32 + 28.75 = 44.07 MB decimal

export const UPSTREAM_MODEL_ID = "rolf-mozilla/tinybert-address-autofill";
export const LOADED_MODEL_ID = "rolf-mozilla/tinybert-address-autofill";
export const BASE_MODEL_ID = "huawei-noah/TinyBERT_General_4L_312D";
export const PIPELINE_TASK = "text-classification";
export const MODEL_LICENSE = "MPL-2.0";
export const MODEL_LICENSE_SPDX = "mpl-2.0";
export const MODEL_REVISION = "9d3943c00fd36db781e32aaf073aa8d05f3f8e65";

export const WASM_DTYPE = "q8";
export const WASM_WEIGHTS_BYTES = 14_601_388;
export const WASM_TOKENIZER_BYTES = 711_494;
export const WASM_CONFIG_BYTES = 5_640; // config.json (4,206 B) + tokenizer_config.json (1,434 B)
export const WASM_TOTAL_BYTES = WASM_WEIGHTS_BYTES + WASM_TOKENIZER_BYTES + WASM_CONFIG_BYTES; // 15,318,522 B
export const WASM_WEIGHTS_MB = 14.6;
export const WASM_SIZE_MB = 15.32;
export const CATALOGUE_SIZE_MB = 15.3;

export const NUM_LABELS = 66;
export const HIDDEN_SIZE = 312;
export const NUM_HIDDEN_LAYERS = 4;
export const NUM_ATTENTION_HEADS = 12;
export const INTERMEDIATE_SIZE = 1200;
export const VOCAB_SIZE = 30_522;
export const MAX_SEQ_LEN = 512;
export const DEFAULT_TOP_K = 6;
export const MAX_HTML_INPUT_BYTES = 200_000;

// Stage 2 Multi-Model companion (built ../bert-small-pii-detection/worker.js)
export const STAGE2_SLUG = "bert-small-pii-detection";
export const STAGE2_UPSTREAM_ID = "gravitee-io/bert-small-pii-detection";
export const STAGE2_LOADED_ID = "onnx-community/bert-small-pii-detection-ONNX";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 28.75;
export const STAGE2_LICENSE = "Apache-2.0";
export const STAGE2_NUM_LABELS = 49;
export const STAGE2_NUM_ENTITY_TYPES = 24;
export const COMBINED_SIZE_MB = Number((WASM_SIZE_MB + STAGE2_SIZE_MB).toFixed(2)); // 44.07

// Exact 66-class id2label taxonomy verified from rolf-mozilla/tinybert-address-autofill/config.json.
// Note: config.json indexes classes "1".."66" while the ONNX classifier head outputs [1, 66] logits
// at indices 0..65 (matching Transformers.js TextClassificationPipeline direct lookup id2label[String(i)]).
export const FIREFOX_AUTOFILL_LABELS = Object.freeze({
  1: "other",
  2: "given-name",
  3: "family-name",
  4: "name",
  5: "additional-name",
  6: "phonetic-given-name",
  7: "phonetic-family-name",
  8: "phonetic-name",
  9: "honorific-prefix",
  10: "honorific-suffix",
  11: "nickname",
  12: "street-address",
  13: "address-lookup",
  14: "address-line1",
  15: "address-line2",
  16: "address-line3",
  17: "address-level1",
  18: "address-level2",
  19: "address-level3",
  20: "address-level4",
  21: "street",
  22: "address-streetname",
  23: "address-housenumber",
  24: "address-extra-housesuffix",
  25: "postal-code",
  26: "postal-code-lookup",
  27: "postal-code-and-city",
  28: "postal-code-or-suburb",
  29: "country",
  30: "country-name",
  31: "tel",
  32: "tel-country-code",
  33: "tel-national",
  34: "tel-area-code",
  35: "tel-local",
  36: "tel-local-prefix",
  37: "tel-local-suffix",
  38: "tel-extension",
  39: "organization",
  40: "organization-title",
  41: "bday",
  42: "bday-day",
  43: "bday-month",
  44: "bday-year",
  45: "email",
  46: "apartment",
  47: "floor",
  48: "stair",
  49: "building",
  50: "block",
  51: "address-extra",
  52: "cc-name",
  53: "cc-given-name",
  54: "cc-additional-name",
  55: "cc-family-name",
  56: "cc-number",
  57: "cc-exp",
  58: "cc-exp-month",
  59: "cc-exp-year",
  60: "cc-csc",
  61: "cc-type",
  62: "sex",
  63: "id-number",
  64: "vat-number",
  65: "reference-point",
  66: "loginname",
});

export const AUTOFILL_CATEGORIES = Object.freeze({
  identity: Object.freeze({ id: "identity", label: "Identity & Org" }),
  address: Object.freeze({ id: "address", label: "Address & Postal" }),
  contact: Object.freeze({ id: "contact", label: "Contact" }),
  payment: Object.freeze({ id: "payment", label: "Payment Card" }),
  sensitive: Object.freeze({ id: "sensitive", label: "Sensitive / Gov ID" }),
  none: Object.freeze({ id: "none", label: "Non-Autofill" }),
});

// Standard WHATWG HTML autocomplete tokens (HTML Living Standard §4.10.18.7).
export const STANDARD_WHATWG_TOKENS = new Set([
  "name",
  "honorific-prefix",
  "given-name",
  "additional-name",
  "family-name",
  "honorific-suffix",
  "nickname",
  "username",
  "email",
  "organization-title",
  "organization",
  "street-address",
  "address-line1",
  "address-line2",
  "address-line3",
  "address-level4",
  "address-level3",
  "address-level2",
  "address-level1",
  "country",
  "country-name",
  "postal-code",
  "cc-name",
  "cc-given-name",
  "cc-additional-name",
  "cc-family-name",
  "cc-number",
  "cc-exp",
  "cc-exp-month",
  "cc-exp-year",
  "cc-csc",
  "cc-type",
  "bday",
  "bday-day",
  "bday-month",
  "bday-year",
  "sex",
  "tel",
  "tel-country-code",
  "tel-national",
  "tel-area-code",
  "tel-local",
  "tel-local-prefix",
  "tel-local-suffix",
  "tel-extension",
]);

const MOZILLA_TO_WHATWG = Object.freeze({
  "address-lookup": "street-address",
  street: "address-line1",
  "address-streetname": "address-line1",
  "address-housenumber": "address-line1",
  "address-extra-housesuffix": "address-line2",
  "postal-code-lookup": "postal-code",
  "postal-code-and-city": "postal-code",
  "postal-code-or-suburb": "postal-code",
  apartment: "address-line2",
  floor: "address-line2",
  stair: "address-line2",
  building: "address-line2",
  block: "address-line2",
  "address-extra": "address-line2",
  "phonetic-given-name": "given-name",
  "phonetic-family-name": "family-name",
  "phonetic-name": "name",
  "reference-point": "address-line2",
  loginname: "username",
  "id-number": "off",
  "vat-number": "off",
});

// Close-equivalent pairs counted as compatible (aligned with Mozilla's "Close" evaluation metric).
const EQUIVALENT_TOKEN_GROUPS = [
  new Set(["street-address", "address-line1", "street", "address-streetname"]),
  new Set(["country", "country-name"]),
  new Set(["tel", "tel-national"]),
  new Set(["address-line2", "apartment", "floor", "building", "address-extra"]),
  new Set(["postal-code", "postal-code-lookup", "postal-code-and-city", "postal-code-or-suburb"]),
];

export function mapFirefoxLabelToWhatwg(rawLabel) {
  const label = String(rawLabel || "other").trim().toLowerCase();
  if (!label || label === "other" || label.startsWith("slot-0")) {
    return {
      firefoxLabel: label || "other",
      whatwgToken: null,
      isMozillaExtension: false,
      recommendedType: null,
      recommendedInputmode: null,
      category: "none",
      piiSensitive: false,
      avoidNumberType: false,
      avoidPasswordType: false,
      guidanceNote: "Non-autofill field; omit autocomplete so browsers do not auto-populate personal data.",
    };
  }

  const mapped = MOZILLA_TO_WHATWG[label];
  const whatwgToken =
    mapped !== undefined
      ? mapped === "off"
        ? null
        : mapped
      : STANDARD_WHATWG_TOKENS.has(label)
        ? label
        : null;
  const isMozillaExtension = mapped !== undefined;

  let category = "identity";
  if (label.startsWith("cc-")) {
    category = "payment";
  } else if (
    label.startsWith("address") ||
    label.startsWith("postal") ||
    label.startsWith("country") ||
    ["street-address", "street", "apartment", "floor", "stair", "building", "block", "reference-point"].includes(
      label,
    )
  ) {
    category = "address";
  } else if (label === "email" || label.startsWith("tel")) {
    category = "contact";
  } else if (["id-number", "vat-number", "bday", "bday-day", "bday-month", "bday-year", "sex"].includes(label)) {
    category = "sensitive";
  }

  let recommendedType = "text";
  let recommendedInputmode = null;
  let avoidNumberType = false;
  let avoidPasswordType = false;
  let guidanceNote = `Add autocomplete="${whatwgToken || label}" so Chrome, Firefox, and password managers autofill reliably.`;

  if (label === "email") {
    recommendedType = "email";
    recommendedInputmode = "email";
    guidanceNote = 'Use type="email" + autocomplete="email" for mobile @ keyboards and built-in constraint validation.';
  } else if (label.startsWith("tel")) {
    recommendedType = "tel";
    recommendedInputmode = "tel";
    avoidNumberType = true;
    guidanceNote = `Use type="tel" + autocomplete="${whatwgToken || "tel"}" instead of type="number".`;
  } else if (label.startsWith("postal-code")) {
    recommendedType = "text";
    recommendedInputmode = "numeric";
    avoidNumberType = true;
    guidanceNote =
      'Use type="text" + inputmode="numeric" + autocomplete="postal-code" (type="number" strips leading zeros such as 02138).';
  } else if (label === "cc-number") {
    recommendedType = "text";
    recommendedInputmode = "numeric";
    avoidNumberType = true;
    guidanceNote =
      'Use single-input type="text" + inputmode="numeric" + autocomplete="cc-number" (never type="number").';
  } else if (label === "cc-csc") {
    recommendedType = "text";
    recommendedInputmode = "numeric";
    avoidNumberType = true;
    avoidPasswordType = true;
    guidanceNote =
      'Use type="text" + inputmode="numeric" + autocomplete="cc-csc" (avoid type="password" on security codes).';
  } else if (label === "cc-exp" || label === "cc-exp-month" || label === "cc-exp-year") {
    recommendedType = "text";
    recommendedInputmode = "numeric";
    avoidNumberType = true;
    guidanceNote = `Use autocomplete="${whatwgToken}" with a visible format hint outside the placeholder.`;
  } else if (label === "street-address" || label === "address-line1") {
    recommendedType = "text";
    guidanceNote = `Use autocomplete="${whatwgToken}" and allow flexible international street formats.`;
  } else if (label === "id-number" || label === "vat-number") {
    guidanceNote =
      "Mozilla Firefox extended class for government or tax IDs; no standard WHATWG autocomplete token exists.";
  }

  return {
    firefoxLabel: label,
    whatwgToken,
    isMozillaExtension,
    recommendedType,
    recommendedInputmode,
    category,
    piiSensitive: true,
    avoidNumberType,
    avoidPasswordType,
    guidanceNote,
  };
}

export function extractAutocompleteCoreToken(rawAutocomplete) {
  const tokens = String(rawAutocomplete || "")
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
  if (tokens.length === 0) return { raw: "", core: "", sectionPrefix: "", isOff: false };
  const last = tokens[tokens.length - 1];
  const isOff = last === "off" || last === "false" || last === "nope" || last === "new-field";
  const prefixTokens = tokens
    .slice(0, -1)
    .filter((t) => t === "shipping" || t === "billing" || t.startsWith("section-"));
  return {
    raw: tokens.join(" "),
    core: last,
    sectionPrefix: prefixTokens.join(" "),
    isOff,
  };
}

export function areAutofillTokensCompatible(declaredCore, predictedWhatwg, predictedFirefox) {
  const dec = String(declaredCore || "").trim().toLowerCase();
  const whatwg = String(predictedWhatwg || "").trim().toLowerCase();
  const ff = String(predictedFirefox || "").trim().toLowerCase();
  if (!dec) return false;
  if (dec === whatwg || dec === ff) return true;
  for (const grp of EQUIVALENT_TOKEN_GROUPS) {
    if (grp.has(dec) && (grp.has(whatwg) || grp.has(ff))) return true;
  }
  return false;
}

// ── Raw 66-Class Softmax & Logit Telemetry Decoder ───────────────────────────

/**
 * Decode raw [1, 66] BertForSequenceClassification logits with numerically stable softmax.
 * Preserves exact Transformers.js id2label[String(idx)] alignment (indices 1..65 map to
 * "other".."reference-point"; slot 0 is tracked transparently as unassigned padding slot 0).
 */
export function decodeAutofillLogits(rawLogits, id2label = FIREFOX_AUTOFILL_LABELS, { topK = DEFAULT_TOP_K } = {}) {
  const arr = rawLogits ? Array.from(rawLogits) : [];
  const count = arr.length;
  let nanCount = 0;
  const cleanLogits = new Array(count);
  let maxLogit = -Infinity;
  let minLogit = Infinity;

  for (let i = 0; i < count; i++) {
    const v = Number(arr[i]);
    if (!Number.isFinite(v)) {
      nanCount += 1;
      cleanLogits[i] = 0;
    } else {
      cleanLogits[i] = v;
      if (v > maxLogit) maxLogit = v;
      if (v < minLogit) minLogit = v;
    }
  }

  if (count === 0) {
    return {
      topPredictions: [],
      allScores: [],
      best: { index: 1, label: "other", score: 0, logit: 0 },
      runnerUp: null,
      probMargin: 0,
      logitMargin: 0,
      entropyBits: 0,
      minLogit: 0,
      maxLogit: 0,
      slot0Logit: 0,
      slot0Prob: 0,
      nanCount,
      numLogits: 0,
    };
  }

  if (!Number.isFinite(maxLogit)) {
    maxLogit = 0;
    minLogit = 0;
  }

  const exps = new Array(count);
  let sumExp = 0;
  for (let i = 0; i < count; i++) {
    const e = Math.exp(cleanLogits[i] - maxLogit);
    exps[i] = e;
    sumExp += e;
  }
  const denom = sumExp > 0 ? sumExp : 1;

  let entropyBits = 0;
  const allScores = new Array(count);
  for (let i = 0; i < count; i++) {
    const score = exps[i] / denom;
    if (score > 1e-12) {
      entropyBits -= score * Math.log2(score);
    }
    const rawLbl = id2label?.[String(i)] ?? id2label?.[i] ?? null;
    const isSlot0 = i === 0 && !rawLbl;
    const label = rawLbl ? String(rawLbl).trim() : `slot-${i}`;
    allScores[i] = {
      index: i,
      label,
      isSlot0,
      logit: Number(cleanLogits[i].toFixed(4)),
      score: Number(score.toFixed(6)),
    };
  }

  const sorted = [...allScores].sort((a, b) => b.logit - a.logit);
  const k = Math.max(1, Math.min(20, Math.round(Number(topK) || DEFAULT_TOP_K)));
  const namedRanked = sorted.filter((item) => !item.isSlot0);
  const topPredictions = (namedRanked.length ? namedRanked : sorted).slice(0, k);
  const best = topPredictions[0] || { index: 1, label: "other", score: 0, logit: 0 };
  const runnerUp = topPredictions[1] || null;
  const probMargin = runnerUp ? Number((best.score - runnerUp.score).toFixed(4)) : best.score;
  const logitMargin = runnerUp ? Number((best.logit - runnerUp.logit).toFixed(3)) : 0;

  return {
    topPredictions,
    allScores,
    best,
    runnerUp,
    probMargin,
    logitMargin,
    entropyBits: Number(entropyBits.toFixed(3)),
    minLogit: Number(minLogit.toFixed(3)),
    maxLogit: Number(maxLogit.toFixed(3)),
    slot0Logit: allScores[0]?.logit ?? 0,
    slot0Prob: allScores[0]?.score ?? 0,
    nanCount,
    numLogits: count,
  };
}

// ── Firefox v0.2.2 Input Normalization (strip_type_marker=True) ──────────────

export function splitCamelCase(raw) {
  return String(raw || "")
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/[_\-/.:]+/g, " ")
    .replace(/[^\p{L}\p{N}\s]+/gu, " ")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();
}

/**
 * Build the exact Firefox v0.2.2 TinyBERT attribute string (no `**` type marker)
 * with independent toggles for label, name, id, placeholder, type, and autocomplete.
 */
export function buildFieldSignature(
  field,
  {
    includeLabel = true,
    includeName = true,
    includeId = true,
    includePlaceholder = true,
    includeType = true,
    includeAutocomplete = true,
  } = {},
) {
  const parts = [];
  const activeSignals = [];
  let acToken = null;

  if (includeAutocomplete) {
    const ac = extractAutocompleteCoreToken(field?.autocomplete);
    if (ac.core && !ac.isOff) {
      acToken = `a-c-${ac.core}`;
      parts.push({ signal: "autocomplete", raw: field.autocomplete, normalized: acToken });
      activeSignals.push("autocomplete");
    }
  }

  if (includeType) {
    const typeNorm = String(field?.type || "").trim().toLowerCase();
    // Omit generic type="text" / textarea / select; keep semantic input types (email, tel, password, etc.)
    if (typeNorm && typeNorm !== "text" && typeNorm !== "textarea" && typeNorm !== "select") {
      const norm = splitCamelCase(typeNorm);
      if (norm) {
        parts.push({ signal: "type", raw: typeNorm, normalized: norm });
        activeSignals.push("type");
      }
    }
  }

  if (includeId && field?.id) {
    const norm = splitCamelCase(field.id);
    if (norm) {
      parts.push({ signal: "id", raw: field.id, normalized: norm });
      activeSignals.push("id");
    }
  }

  if (includeName && field?.name) {
    const norm = splitCamelCase(field.name);
    if (norm) {
      parts.push({ signal: "name", raw: field.name, normalized: norm });
      activeSignals.push("name");
    }
  }

  if (includePlaceholder && field?.placeholder) {
    const norm = splitCamelCase(field.placeholder);
    if (norm) {
      parts.push({ signal: "placeholder", raw: field.placeholder, normalized: norm });
      activeSignals.push("placeholder");
    }
  }

  if (includeLabel && field?.label) {
    const norm = splitCamelCase(field.label);
    if (norm) {
      parts.push({ signal: "label", raw: field.label, normalized: norm });
      activeSignals.push("label");
    }
  }

  const tokens = parts
    .map((p) => p.normalized)
    .join(" ")
    .split(/\s+/)
    .filter(Boolean);

  return {
    text: tokens.join(" ") || "other",
    isEmptyFallback: tokens.length === 0,
    tokens,
    parts,
    activeSignals,
    acToken,
  };
}

/**
 * Build a multi-field Firefox TinyBERT feature string with optional `bb` (previous field)
 * and `aa` (next field) adjacent-field context tokens.
 */
export function buildFormFieldFeatureString(
  fields,
  index,
  { includeAutocomplete = true, includeContext = true, contextTokenCap = 8 } = {},
) {
  const list = Array.isArray(fields) ? fields : [];
  const field = list[index];
  if (!field) {
    return { text: "other", acToken: null, prevTokens: [], currentTokens: [], nextTokens: [] };
  }

  const cur = buildFieldSignature(field, { includeAutocomplete });
  const prevTokens = [];
  const nextTokens = [];

  if (includeContext && index > 0) {
    const prev = buildFieldSignature(list[index - 1], { includeAutocomplete });
    for (const t of prev.tokens.slice(0, contextTokenCap)) {
      prevTokens.push(`bb${t}`);
    }
  }
  if (includeContext && index < list.length - 1) {
    const next = buildFieldSignature(list[index + 1], { includeAutocomplete });
    for (const t of next.tokens.slice(0, contextTokenCap)) {
      nextTokens.push(`aa${t}`);
    }
  }

  const combined = [...cur.tokens, ...prevTokens, ...nextTokens].join(" ").trim() || "other";
  return {
    text: combined,
    acToken: cur.acToken,
    prevTokens,
    currentTokens: cur.tokens,
    nextTokens,
  };
}

// ── Field-Signal Ablation Delta Helper (Basics) ──────────────────────────────

export function findClassScore(decoded, targetLabel) {
  if (!decoded || !Array.isArray(decoded.allScores)) {
    return { label: targetLabel, score: 0, logit: 0, rank: NUM_LABELS };
  }
  const ranked = decoded.allScores.filter((x) => !x.isSlot0).sort((a, b) => b.logit - a.logit);
  const idx = ranked.findIndex((x) => x.label === targetLabel);
  if (idx === -1) return { label: targetLabel, score: 0, logit: 0, rank: ranked.length + 1 };
  const hit = ranked[idx];
  return { label: hit.label, score: hit.score, logit: hit.logit, rank: idx + 1 };
}

export function computeAblationDelta(baselineDecoded, ablatedDecoded, targetLabel = null) {
  const focusLabel = targetLabel || baselineDecoded?.best?.label || "other";
  const baseHit = findClassScore(baselineDecoded, focusLabel);
  const ablHit = findClassScore(ablatedDecoded, focusLabel);
  const probDelta = Number((ablHit.score - baseHit.score).toFixed(4));
  const logitDelta = Number((ablHit.logit - baseHit.logit).toFixed(3));
  const classFlipped = (baselineDecoded?.best?.label || "") !== (ablatedDecoded?.best?.label || "");
  return {
    focusLabel,
    baselineLabel: baselineDecoded?.best?.label || "other",
    baselineScore: baseHit.score,
    baselineLogit: baseHit.logit,
    ablatedLabel: ablatedDecoded?.best?.label || "other",
    ablatedTopScore: ablatedDecoded?.best?.score ?? 0,
    ablatedFocusScore: ablHit.score,
    ablatedFocusLogit: ablHit.logit,
    ablatedFocusRank: ablHit.rank,
    probDelta,
    logitDelta,
    classFlipped,
  };
}

// ── Inert, Pure-DOM HTML Form Parser (Zero Raw HTML Injection) ───────────────

const ALLOWED_INPUT_TYPES = new Set([
  "text",
  "email",
  "tel",
  "number",
  "password",
  "url",
  "search",
  "date",
  "month",
]);

function decodeEntities(str) {
  return String(str || "")
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
}

function parseTagAttributes(attrStr) {
  const attrs = Object.create(null);
  let handlersStripped = 0;
  let unsafeUrlsStripped = 0;
  const re = /([a-zA-Z_:][a-zA-Z0-9_.:-]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  let m;
  while ((m = re.exec(attrStr)) !== null) {
    const key = m[1].toLowerCase();
    const val = decodeEntities(m[2] ?? m[3] ?? m[4] ?? "");
    if (key.startsWith("on")) {
      handlersStripped += 1;
      continue;
    }
    if (
      (key === "action" || key === "href" || key === "src" || key === "formaction") &&
      /^\s*(?:javascript|vbscript|data):/i.test(val)
    ) {
      unsafeUrlsStripped += 1;
      continue;
    }
    attrs[key] = val;
  }
  return { attrs, handlersStripped, unsafeUrlsStripped };
}

function normalizeActionPath(rawAction) {
  const s = String(rawAction || "").trim();
  if (!s || /^\s*(?:javascript|vbscript|data):/i.test(s)) return "/submit";
  return s.slice(0, 120);
}

/**
 * Pure zero-DOM HTML form parser. Never executes scripts or injects untrusted HTML.
 * Strips <script>, <iframe>, <object>, <embed>, <svg>, <style>, inline on* handlers, and unsafe URLs.
 */
export function parseFormHtmlSafe(rawHtml, sampleValues = null) {
  const source = String(rawHtml || "").slice(0, MAX_HTML_INPUT_BYTES);
  let scriptsStripped = 0;
  let handlersStripped = 0;
  let unsafeUrlsStripped = 0;

  const stripped = source
    .replace(/<(script|iframe|object|embed|svg|style)\b[^>]*>[\s\S]*?<\/\1>/gi, () => {
      scriptsStripped += 1;
      return "";
    })
    .replace(/<(script|iframe|object|embed)\b[^>]*\/?>/gi, () => {
      scriptsStripped += 1;
      return "";
    });

  let method = "post";
  let action = "/submit";
  const formMatch = stripped.match(/<form\b([^>]*)>/i);
  if (formMatch) {
    const parsed = parseTagAttributes(formMatch[1]);
    handlersStripped += parsed.handlersStripped;
    unsafeUrlsStripped += parsed.unsafeUrlsStripped;
    if (parsed.attrs.method) {
      method = parsed.attrs.method.trim().toLowerCase() === "get" ? "get" : "post";
    }
    if (parsed.attrs.action) {
      action = normalizeActionPath(parsed.attrs.action);
    }
  }

  const labelsByFor = new Map();
  const labelRe = /<label\b([^>]*)>([\s\S]*?)<\/label>/gi;
  let lm;
  while ((lm = labelRe.exec(stripped)) !== null) {
    const { attrs, handlersStripped: hs, unsafeUrlsStripped: us } = parseTagAttributes(lm[1]);
    handlersStripped += hs;
    unsafeUrlsStripped += us;
    const labelText = decodeEntities(lm[2].replace(/<[^>]+>/g, " "))
      .replace(/\s+/g, " ")
      .trim();
    if (attrs.for && labelText) {
      labelsByFor.set(attrs.for, labelText);
    }
  }

  let submitLabel = "Submit Form";
  const btnRe = /<button\b([^>]*)>([\s\S]*?)<\/button>/gi;
  let bm;
  while ((bm = btnRe.exec(stripped)) !== null) {
    const { attrs, handlersStripped: hs } = parseTagAttributes(bm[1]);
    handlersStripped += hs;
    const t = String(attrs.type || "submit").toLowerCase();
    if (t === "submit") {
      const txt = decodeEntities(bm[2].replace(/<[^>]+>/g, " ")).replace(/\s+/g, " ").trim();
      if (txt) submitLabel = txt;
      break;
    }
  }

  const fields = [];
  const fieldRe = /<(input|textarea|select)\b([^>]*)>(?:([\s\S]*?)<\/\1>)?/gi;
  let fm;
  let seq = 0;
  const usedKeys = new Set();

  while ((fm = fieldRe.exec(stripped)) !== null) {
    const tag = fm[1].toLowerCase();
    const { attrs, handlersStripped: hs, unsafeUrlsStripped: us } = parseTagAttributes(fm[2]);
    handlersStripped += hs;
    unsafeUrlsStripped += us;
    const inner = fm[3] || "";

    const rawType = tag === "input" ? String(attrs.type || "text").trim().toLowerCase() : tag;
    if (
      tag === "input" &&
      ["hidden", "submit", "button", "reset", "image", "file", "checkbox", "radio"].includes(rawType)
    ) {
      continue;
    }

    seq += 1;
    const id = String(attrs.id || "").trim();
    const name = String(attrs.name || "").trim();
    const baseKey = id || name || `field_${seq}`;
    let key = baseKey;
    let suffix = 2;
    while (usedKeys.has(key)) {
      key = `${baseKey}_${suffix++}`;
    }
    usedKeys.add(key);

    let label = "";
    let labelSource = "none";
    if (id && labelsByFor.has(id)) {
      label = labelsByFor.get(id);
      labelSource = "label-for";
    } else if (attrs["aria-label"]) {
      label = attrs["aria-label"].trim();
      labelSource = "aria-label";
    }

    const fallbackSample = sampleValues && (sampleValues[key] ?? sampleValues[id] ?? sampleValues[name]);
    const initialValue =
      attrs.value ||
      (tag === "textarea" ? decodeEntities(inner).trim() : "") ||
      (typeof fallbackSample === "string" ? fallbackSample : "");

    fields.push({
      key,
      index: fields.length,
      tag,
      type: tag === "input" ? (ALLOWED_INPUT_TYPES.has(rawType) ? rawType : "text") : tag,
      id,
      name,
      label,
      labelSource,
      placeholder: String(attrs.placeholder || "").trim(),
      autocomplete: String(attrs.autocomplete || "").trim(),
      inputmode: String(attrs.inputmode || "").trim(),
      enterkeyhint: String(attrs.enterkeyhint || "").trim(),
      maxlength: attrs.maxlength ? Number(attrs.maxlength) || null : null,
      required: Object.prototype.hasOwnProperty.call(attrs, "required"),
      value: initialValue,
    });
  }

  return {
    method,
    action,
    submitLabel,
    fields,
    sanitized: { scriptsStripped, handlersStripped, unsafeUrlsStripped },
  };
}

// ── Form Audit Engine & Fixed Semantic HTML Emitter ──────────────────────────

function prettifyFieldName(raw) {
  const words = splitCamelCase(raw);
  if (!words) return "Field";
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function auditFieldPrediction(field, prediction, { isLastField = false } = {}) {
  const predLabel = prediction?.label || prediction?.best?.label || "other";
  const predScore = Number(prediction?.score ?? prediction?.best?.score ?? 0);
  const predLogit = Number(prediction?.logit ?? prediction?.best?.logit ?? 0);
  const info = mapFirefoxLabelToWhatwg(predLabel);
  const declared = extractAutocompleteCoreToken(field?.autocomplete);
  const issues = [];

  if (field?.labelSource === "none" && !field?.label) {
    issues.push({
      code: "missing-label",
      severity: "error",
      summary: "Missing visible <label for> (placeholder-only inputs fail WCAG 2.1)",
    });
  }

  if (info.avoidNumberType && field?.type === "number") {
    issues.push({
      code: "number-type-antipattern",
      severity: "error",
      summary: 'type="number" strips leading zeros & adds spinners — use type="text" + inputmode="numeric"',
    });
  }

  if (info.avoidPasswordType && field?.type === "password") {
    issues.push({
      code: "password-type-csc",
      severity: "warn",
      summary: 'Avoid type="password" on card CSC; use type="text" + inputmode="numeric"',
    });
  }

  if (
    info.recommendedType &&
    (info.recommendedType === "email" || info.recommendedType === "tel") &&
    field?.type !== info.recommendedType
  ) {
    issues.push({
      code: "missing-semantic-type",
      severity: "warn",
      summary: `Upgrade type="${field?.type || "text"}" to type="${info.recommendedType}" for mobile keyboards & native validation`,
    });
  }

  let status = "valid";
  let statusText = "Valid autofill";

  if (info.firefoxLabel === "other") {
    status = issues.some((i) => i.severity === "error") ? "error" : "other";
    statusText = status === "error" ? "Fix HTML issue" : "Non-autofill (other)";
  } else if (declared.isOff) {
    issues.push({
      code: "autocomplete-off-sabotage",
      severity: "error",
      summary: `autocomplete="${declared.raw}" blocks autofill for ${info.whatwgToken || info.firefoxLabel}`,
    });
    status = "error";
    statusText = 'Blocked by autocomplete="off"';
  } else if (!declared.core) {
    if (info.whatwgToken) {
      issues.push({
        code: "missing-autocomplete",
        severity: "warn",
        summary: `Missing autocomplete="${info.whatwgToken}"`,
      });
      status = issues.some((i) => i.severity === "error") ? "error" : "missing";
      statusText = `Missing autocomplete="${info.whatwgToken}"`;
    } else {
      status = issues.some((i) => i.severity === "error") ? "error" : "other";
      statusText = `Extended Firefox class (${info.firefoxLabel})`;
    }
  } else if (!areAutofillTokensCompatible(declared.core, info.whatwgToken, info.firefoxLabel)) {
    issues.push({
      code: "wrong-autocomplete",
      severity: "error",
      summary: `Declared autocomplete="${declared.core}" conflicts with predicted "${info.whatwgToken || info.firefoxLabel}"`,
    });
    status = "error";
    statusText = `Wrong token ("${declared.core}")`;
  } else if (issues.some((i) => i.severity === "error")) {
    status = "error";
    statusText = "Fix input semantics";
  } else if (issues.some((i) => i.severity === "warn")) {
    status = "missing";
    statusText = "Upgrade input type";
  }

  const fixedAutocomplete = info.whatwgToken
    ? declared.sectionPrefix
      ? `${declared.sectionPrefix} ${info.whatwgToken}`
      : info.whatwgToken
    : declared.isOff
      ? ""
      : field?.autocomplete || "";

  const recommendedPatch = {
    autocomplete: fixedAutocomplete,
    type:
      field?.tag === "input"
        ? info.recommendedType || (field?.type === "number" && info.avoidNumberType ? "text" : field?.type || "text")
        : field?.type || "text",
    inputmode: info.recommendedInputmode || field?.inputmode || "",
    enterkeyhint: field?.enterkeyhint || (isLastField ? "done" : "next"),
    label: field?.label || field?.placeholder || prettifyFieldName(field?.name || field?.id || field?.key),
  };

  return {
    key: field?.key || "",
    status,
    statusText,
    predictedLabel: info.firefoxLabel,
    predictedScore: predScore,
    predictedLogit: predLogit,
    whatwgToken: info.whatwgToken,
    category: info.category,
    piiSensitive: info.piiSensitive,
    issues,
    recommendedPatch,
    guidanceNote: info.guidanceNote,
  };
}

export function computeFormAuditSummary(parsedForm, auditsByKey) {
  const fields = parsedForm?.fields || [];
  let validCount = 0;
  let missingCount = 0;
  let errorCount = 0;
  let otherCount = 0;
  let pendingCount = 0;
  let totalIssues = 0;
  let piiFieldCount = 0;

  for (const f of fields) {
    const a = auditsByKey?.[f.key];
    if (!a) {
      pendingCount += 1;
      continue;
    }
    if (a.status === "valid") validCount += 1;
    else if (a.status === "missing") missingCount += 1;
    else if (a.status === "error") errorCount += 1;
    else otherCount += 1;
    totalIssues += a.issues.length;
    if (a.piiSensitive) piiFieldCount += 1;
  }

  const formIssues = [];
  if (parsedForm?.method === "get" && (piiFieldCount > 0 || fields.length > 0)) {
    formIssues.push({
      code: "get-method-pii",
      severity: "error",
      summary: 'Form uses method="GET" — submitting personal data over GET leaks PII in URLs, history, and proxy logs.',
    });
    totalIssues += 1;
  }

  const autofillableCount = fields.length - otherCount - pendingCount;
  const readinessPct =
    pendingCount === fields.length
      ? null
      : autofillableCount > 0
        ? Math.round((validCount / autofillableCount) * 100)
        : 100;

  return {
    fieldCount: fields.length,
    auditedCount: fields.length - pendingCount,
    validCount,
    missingCount,
    errorCount,
    otherCount,
    pendingCount,
    totalIssues,
    readinessPct,
    formIssues,
  };
}

export function escapeHtmlAttr(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

export function escapeHtmlText(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

export function generateFixedFormHtml(parsedForm, auditsByKey) {
  const fields = parsedForm?.fields || [];
  const changes = [];
  const method = parsedForm?.method === "get" ? "post" : parsedForm?.method || "post";
  if (parsedForm?.method === "get") {
    changes.push({
      field: "<form>",
      attribute: "method",
      before: "get",
      after: "post",
      reason: "Prevent PII exposure in URL query logs",
    });
  }

  const lines = [
    `<form action="${escapeHtmlAttr(parsedForm?.action || "/submit")}" method="${escapeHtmlAttr(method)}">`,
  ];

  fields.forEach((field, idx) => {
    const audit = auditsByKey?.[field.key];
    const patch = audit?.recommendedPatch;
    const id = field.id || field.key;
    const name = field.name || id;
    const labelText = patch?.label || field.label || field.placeholder || prettifyFieldName(name);
    const type = patch?.type || field.type || "text";
    const autocomplete = patch ? patch.autocomplete : field.autocomplete;
    const inputmode = patch ? patch.inputmode : field.inputmode;
    const enterkeyhint = patch ? patch.enterkeyhint : idx === fields.length - 1 ? "done" : "next";

    if (field.labelSource === "none" && !field.label) {
      changes.push({
        field: id,
        attribute: "<label>",
        before: "(missing)",
        after: labelText,
        reason: "Accessible visible label required (WCAG 2.1)",
      });
    }
    if (field.tag === "input" && type !== field.type) {
      changes.push({
        field: id,
        attribute: "type",
        before: field.type,
        after: type,
        reason: "Semantic input type for virtual keyboard & validation",
      });
    }
    if ((autocomplete || "") !== (field.autocomplete || "")) {
      changes.push({
        field: id,
        attribute: "autocomplete",
        before: field.autocomplete || "(missing)",
        after: autocomplete || "(removed)",
        reason: `Predicted ${audit?.predictedLabel || "autofill class"}`,
      });
    }
    if (inputmode && inputmode !== field.inputmode) {
      changes.push({
        field: id,
        attribute: "inputmode",
        before: field.inputmode || "(none)",
        after: inputmode,
        reason: "Numeric/contact keyboard without type=number spinners",
      });
    }

    lines.push('  <div class="form-row">');
    lines.push(`    <label for="${escapeHtmlAttr(id)}">${escapeHtmlText(labelText)}</label>`);
    const attrs = [`id="${escapeHtmlAttr(id)}"`, `name="${escapeHtmlAttr(name)}"`];
    if (field.tag === "input") attrs.push(`type="${escapeHtmlAttr(type)}"`);
    if (autocomplete) attrs.push(`autocomplete="${escapeHtmlAttr(autocomplete)}"`);
    if (inputmode) attrs.push(`inputmode="${escapeHtmlAttr(inputmode)}"`);
    if (enterkeyhint) attrs.push(`enterkeyhint="${escapeHtmlAttr(enterkeyhint)}"`);
    if (field.placeholder) attrs.push(`placeholder="${escapeHtmlAttr(field.placeholder)}"`);
    if (field.maxlength) attrs.push(`maxlength="${field.maxlength}"`);
    if (field.required) attrs.push("required");

    if (field.tag === "textarea") {
      lines.push(`    <textarea ${attrs.join(" ")}></textarea>`);
    } else if (field.tag === "select") {
      lines.push(`    <select ${attrs.join(" ")}></select>`);
    } else {
      lines.push(`    <input ${attrs.join(" ")} />`);
    }
    lines.push("  </div>");
  });

  lines.push(`  <button type="submit">${escapeHtmlText(parsedForm?.submitLabel || "Submit Form")}</button>`);
  lines.push("</form>");

  return { html: lines.join("\n"), changes };
}

// ── Wild Robustness Evaluator ────────────────────────────────────────────────

export function evaluateWildProbe(probe, decoded) {
  const pred = decoded?.best?.label || "other";
  const score = decoded?.best?.score ?? 0;
  const logitMargin = decoded?.logitMargin ?? 0;
  const expected = probe.expected;
  const exactMatch = pred === expected;
  const closeMatch =
    exactMatch ||
    (Array.isArray(probe.acceptable) && probe.acceptable.includes(pred)) ||
    areAutofillTokensCompatible(pred, expected, expected);

  let outcome = "drift";
  let outcomeLabel = `Drift (${pred})`;
  if (exactMatch) {
    outcome = "exact";
    outcomeLabel = "Exact Match";
  } else if (closeMatch) {
    outcome = "close";
    outcomeLabel = "Close Equivalent";
  } else if (expected !== "other" && pred === "other") {
    outcome = "safe-fallback";
    outcomeLabel = "Safe Fallback (other)";
  }

  return {
    id: probe.id,
    patternId: probe.patternId,
    patternLabel: probe.patternLabel,
    title: probe.title,
    expected,
    predicted: pred,
    score,
    logitMargin,
    exactMatch,
    closeMatch,
    outcome,
    outcomeLabel,
  };
}

// ── Multi-Model Stage 1 (Autofill) × Stage 2 (BERT-Small PII) Fusion ─────────

export function combineAutofillAndPii(field, autofillAudit, piiResult, { formMethod = "post" } = {}) {
  const spans = Array.isArray(piiResult?.spans) ? piiResult.spans : [];
  const piiTypes = [...new Set(spans.map((s) => s.type))];
  const hasPii = spans.length > 0;
  const isShadowPii = hasPii && autofillAudit?.predictedLabel === "other";
  const hasAutofillError = autofillAudit?.status === "error";
  const hasAutofillMissing = autofillAudit?.status === "missing";
  const isGetLeak = formMethod === "get" && (hasPii || autofillAudit?.piiSensitive);

  let severity = "good";
  let verdict = "Semantic & Clean";
  let action = "No action required.";

  if (isShadowPii) {
    severity = "bad";
    verdict = "Critical: Shadow PII Leak";
    action = `Non-autofill field "${field.name || field.id}" carries live PII (${piiTypes.join(", ")}) — scrub before analytics or logging.`;
  } else if (isGetLeak) {
    severity = "bad";
    verdict = "Critical: GET PII Exposure";
    action = 'Switch <form method="post"> immediately so personal data is never logged in query strings.';
  } else if (hasAutofillError && hasPii) {
    severity = "bad";
    verdict = "Broken Autofill + Sensitive PII";
    action = `Fix ${autofillAudit.statusText} and protect ${piiTypes.join(", ")} payload.`;
  } else if (hasAutofillError) {
    severity = "bad";
    verdict = "Autofill / HTML Error";
    action = autofillAudit.issues[0]?.summary || autofillAudit.statusText;
  } else if (hasAutofillMissing && hasPii) {
    severity = "warn";
    verdict = "Missing Token + Live PII";
    action = `Add autocomplete="${autofillAudit.whatwgToken || autofillAudit.predictedLabel}" (${piiTypes.join(", ")} detected).`;
  } else if (hasAutofillMissing) {
    severity = "warn";
    verdict = "Missing Autocomplete";
    action = `Add autocomplete="${autofillAudit.whatwgToken || autofillAudit.predictedLabel}".`;
  } else if (hasPii) {
    severity = "accent";
    verdict = "Valid Token · PII Tracked";
    action = `Autofill token valid; Stage 2 confirmed ${piiTypes.join(", ")} payload.`;
  }

  return {
    key: field.key,
    severity,
    verdict,
    action,
    isShadowPii,
    isGetLeak,
    piiSpanCount: spans.length,
    piiTypes,
  };
}

// ── OWASP Formula-Safe RFC 4180 CSV & JSON Exporters ─────────────────────────

export function csvCell(value) {
  let s = String(value ?? "");
  // Neutralize OWASP spreadsheet formula injection (leading =, +, -, @, tab, CR, even after spaces).
  if (/^[\s]*[=+\-@\t\r]/.test(s) || /^[=+\-@\t\r]/.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(headers, rows) {
  const headLine = headers.map(csvCell).join(",");
  const bodyLines = (rows || []).map((row) => row.map(csvCell).join(","));
  return [headLine, ...bodyLines].join("\r\n") + "\r\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(payload, null, 2) + "\n";
}

// ── Curated Presets for All 5 Rungs ──────────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  Object.freeze({
    id: "postal-code",
    title: "Postal / ZIP Code",
    category: "address",
    label: "ZIP / Postal code",
    name: "postalCode",
    idAttr: "shipping_zip",
    placeholder: "02138",
    type: "text",
    autocomplete: "",
    prevContext: "City town address level 2",
    nextContext: "Country region united states",
  }),
  Object.freeze({
    id: "cc-number",
    title: "Credit Card Number",
    category: "payment",
    label: "Credit card number",
    name: "cardNumber",
    idAttr: "cc_number",
    placeholder: "1234 5678 9012 3456",
    type: "text",
    autocomplete: "",
    prevContext: "Name on card cardholder",
    nextContext: "Expiration date mm yy",
  }),
  Object.freeze({
    id: "given-name",
    title: "First Name",
    category: "identity",
    label: "First name",
    name: "firstName",
    idAttr: "fname",
    placeholder: "Enter your first name",
    type: "text",
    autocomplete: "",
    prevContext: "",
    nextContext: "Last name surname family name",
  }),
  Object.freeze({
    id: "address-line2",
    title: "Apartment / Suite",
    category: "address",
    label: "Apartment, suite, or unit",
    name: "addressLine2",
    idAttr: "apt_unit",
    placeholder: "Apt 4B, Floor 3",
    type: "text",
    autocomplete: "",
    prevContext: "Street address 123 main st",
    nextContext: "City town",
  }),
  Object.freeze({
    id: "work-email",
    title: "Work Email",
    category: "contact",
    label: "Work email address",
    name: "workEmail",
    idAttr: "user_email",
    placeholder: "elena@northwind.example",
    type: "email",
    autocomplete: "",
    prevContext: "Full name",
    nextContext: "Phone number",
  }),
  Object.freeze({
    id: "promo-other",
    title: "Promo Code (other)",
    category: "none",
    label: "Promo code or coupon",
    name: "promoCode",
    idAttr: "discount_code",
    placeholder: "Optional voucher code",
    type: "text",
    autocomplete: "",
    prevContext: "Security code cvv",
    nextContext: "",
  }),
]);

export const BASICS_PRESETS = Object.freeze([
  Object.freeze({
    id: "cardholder-conflict",
    title: "Cardholder Name (Signal Conflict Flip)",
    summary:
      'All four attributes dilute cc-name toward generic name because name="payerFull" adds noise; unchecking name jumps cc-name above 98%, while isolating id="cc_holder" flips to cc-number and placeholder alone abstains to other.',
    targetLabel: "cc-name",
    label: "Name on credit card",
    name: "payerFull",
    idAttr: "cc_holder",
    placeholder: "Jane M. Doe",
    type: "text",
    autocomplete: "",
  }),
  Object.freeze({
    id: "apt-line2",
    title: "Apartment / Suite (Address Line 2)",
    summary: "Compare how unit-level label, camelCase name, and Apt placeholder reinforce address-line2.",
    targetLabel: "address-line2",
    label: "Apartment or suite",
    name: "shippingLine2",
    idAttr: "addr_unit",
    placeholder: "Apt 4B, Floor 3",
    type: "text",
    autocomplete: "",
  }),
  Object.freeze({
    id: "zip-signals",
    title: "Postal / ZIP Code (Redundant Cues)",
    summary: "All four cues independently point to postal-code; observe raw logit strength drop as cues are ablated.",
    targetLabel: "postal-code",
    label: "Postal code",
    name: "postalCode",
    idAttr: "zip",
    placeholder: "02138",
    type: "text",
    autocomplete: "postal-code",
  }),
  Object.freeze({
    id: "email-type-cue",
    title: "Email Input (type='email' vs Copy)",
    summary: "Measure how much semantic weight type=\"email\" adds when label and placeholder are hidden.",
    targetLabel: "email",
    label: "Contact email",
    name: "userContact",
    idAttr: "field_contact",
    placeholder: "name@company.example",
    type: "email",
    autocomplete: "",
  }),
]);

export const PRACTICAL_PRESETS = Object.freeze([
  Object.freeze({
    id: "broken-checkout",
    label: "Broken Checkout (9 fields)",
    description:
      'E-commerce checkout with sabotaged autocomplete="off", placeholder-only email, type="number" on ZIP & card, and a promo note field.',
    html: `<form action="/checkout/complete" method="post">
  <div class="row">
    <label for="fname">First name</label>
    <input id="fname" name="firstName" type="text" placeholder="First name" required>
  </div>
  <div class="row">
    <label for="lname">Last name</label>
    <input id="lname" name="lastName" type="text" placeholder="Last name" autocomplete="off" required>
  </div>
  <div class="row">
    <input id="user_email" name="email" type="text" placeholder="Email address" required>
  </div>
  <div class="row">
    <label for="addr1">Street address</label>
    <input id="addr1" name="streetAddress" type="text" placeholder="123 Main St" required>
  </div>
  <div class="row">
    <label for="city">City</label>
    <input id="city" name="city" type="text" placeholder="City" autocomplete="address-level2" required>
  </div>
  <div class="row">
    <label for="zip">ZIP / Postal code</label>
    <input id="zip" name="postalCode" type="number" placeholder="02138" required>
  </div>
  <div class="row">
    <label for="cc_number">Credit card number</label>
    <input id="cc_number" name="cardNumber" type="number" placeholder="1234 5678 9012 3456" autocomplete="off" required>
  </div>
  <div class="row">
    <label for="cvv">Security code</label>
    <input id="cvv" name="securityCode" type="password" placeholder="CVV" maxlength="4" required>
  </div>
  <div class="row">
    <label for="promo_code">Promo code / delivery notes</label>
    <input id="promo_code" name="promoCode" type="text" placeholder="Optional coupon code or note">
  </div>
  <button type="submit">Complete Order</button>
</form>`,
  }),
  Object.freeze({
    id: "saas-signup",
    label: "SaaS Signup · GET (6 fields)",
    description:
      'B2B onboarding form using insecure method="get", mismatched autocomplete="name" on Company, and missing email/tel types.',
    html: `<form action="/onboarding/start" method="get">
  <div class="row">
    <label for="fullName">Full name</label>
    <input id="fullName" name="fullName" type="text" placeholder="Your full name" required>
  </div>
  <div class="row">
    <label for="workEmail">Work email</label>
    <input id="workEmail" name="workEmail" type="text" placeholder="you@company.example" autocomplete="off" required>
  </div>
  <div class="row">
    <label for="companyName">Company</label>
    <input id="companyName" name="company" type="text" placeholder="Organization" autocomplete="name" required>
  </div>
  <div class="row">
    <label for="mobilePhone">Phone number</label>
    <input id="mobilePhone" name="phone" type="text" placeholder="+1 650-555-0148">
  </div>
  <div class="row">
    <label for="postalCode">Postal code</label>
    <input id="postalCode" name="zipCode" type="number" placeholder="94107">
  </div>
  <div class="row">
    <label for="referralCode">Referral code</label>
    <input id="referralCode" name="referralCode" type="text" placeholder="Optional invite code">
  </div>
  <button type="submit">Create Workspace</button>
</form>`,
  }),
  Object.freeze({
    id: "global-shipping",
    label: "Global Shipping (8 fields)",
    description:
      "International shipping & billing profile mixing valid tokens with missing line1/line2/state/country hints and an extended VAT ID.",
    html: `<form action="/shipping/save" method="post">
  <div class="row">
    <label for="recipient">Full name</label>
    <input id="recipient" name="recipientName" type="text" placeholder="Recipient name" autocomplete="name" required>
  </div>
  <div class="row">
    <label for="streetLine1">Address line 1</label>
    <input id="streetLine1" name="addressLine1" type="text" placeholder="Street and house number" required>
  </div>
  <div class="row">
    <label for="aptUnit">Apartment or suite</label>
    <input id="aptUnit" name="apartment" type="text" placeholder="Apt 4B">
  </div>
  <div class="row">
    <label for="townCity">Town / City</label>
    <input id="townCity" name="city" type="text" placeholder="Paris" required>
  </div>
  <div class="row">
    <label for="regionState">State / Province</label>
    <input id="regionState" name="stateProvince" type="text" placeholder="Region">
  </div>
  <div class="row">
    <label for="postCode">Postal code</label>
    <input id="postCode" name="postalCode" type="text" placeholder="75004" autocomplete="postal-code" required>
  </div>
  <div class="row">
    <label for="countryField">Country</label>
    <input id="countryField" name="country" type="text" placeholder="France" required>
  </div>
  <div class="row">
    <label for="vatNumber">VAT / Tax ID</label>
    <input id="vatNumber" name="vatId" type="text" placeholder="Optional VAT number">
  </div>
  <button type="submit">Save Delivery Address</button>
</form>`,
  }),
]);

export const WILD_ROBUSTNESS_PROBES = Object.freeze([
  Object.freeze({
    id: "react-hash-blind",
    patternId: "hashed-react",
    patternLabel: "1 · Hashed React IDs",
    title: "Blind hashed ID & name (no label)",
    note: "Safe-failure test: opaque React/MUI IDs without visible labels should abstain to other rather than false-fill.",
    expected: "other",
    acceptable: ["other"],
    field: { id: "r1a_field_8f9c", name: "xk29", label: "", placeholder: "", type: "text", autocomplete: "" },
  }),
  Object.freeze({
    id: "react-hash-labeled",
    patternId: "hashed-react",
    patternLabel: "1 · Hashed React IDs",
    title: "Hashed ID rescued by visible <label>",
    note: "Adding only a semantic visible <label> rescues classification despite minified id/name hashes.",
    expected: "street-address",
    acceptable: ["street-address", "address-line1"],
    field: {
      id: "r1a_field_8f9c",
      name: "xk29",
      label: "Street address",
      placeholder: "",
      type: "text",
      autocomplete: "",
    },
  }),
  Object.freeze({
    id: "de-plz",
    patternId: "german",
    patternLabel: "2 · German Checkout (DE)",
    title: "German Postleitzahl (PLZ)",
    note: "Multilingual zero-English checkout field trained in Mozilla's DE corpus.",
    expected: "postal-code",
    acceptable: ["postal-code"],
    field: { id: "plz", name: "postleitzahl", label: "Postleitzahl", placeholder: "10115", type: "text", autocomplete: "" },
  }),
  Object.freeze({
    id: "de-strasse",
    patternId: "german",
    patternLabel: "2 · German Checkout (DE)",
    title: "German Straße und Hausnummer",
    note: "Tests street-address vs address-line1 equivalence on German street input.",
    expected: "address-line1",
    acceptable: ["address-line1", "street-address"],
    field: {
      id: "strasse",
      name: "strasse_hausnummer",
      label: "Straße und Hausnummer",
      placeholder: "Friedrichstraße 43",
      type: "text",
      autocomplete: "",
    },
  }),
  Object.freeze({
    id: "es-cp",
    patternId: "spanish",
    patternLabel: "3 · Spanish Form (ES)",
    title: "Spanish Código postal",
    note: "Tests accented Latin normalization (Código postal) with Spanish abbreviation cp.",
    expected: "postal-code",
    acceptable: ["postal-code"],
    field: {
      id: "cp",
      name: "codigo_postal",
      label: "Código postal",
      placeholder: "28001",
      type: "text",
      autocomplete: "",
    },
  }),
  Object.freeze({
    id: "es-correo",
    patternId: "spanish",
    patternLabel: "3 · Spanish Form (ES)",
    title: "Spanish Correo electrónico",
    note: "Tests Spanish email label paired with type='email'.",
    expected: "email",
    acceptable: ["email"],
    field: {
      id: "correo",
      name: "correo_electronico",
      label: "Correo electrónico",
      placeholder: "tu correo electrónico",
      type: "email",
      autocomplete: "",
    },
  }),
  Object.freeze({
    id: "fr-prenom",
    patternId: "french",
    patternLabel: "4 · French Contact (FR)",
    title: "French Prénom (Given name)",
    note: "Tests French given-name classification without English attribute hints.",
    expected: "given-name",
    acceptable: ["given-name"],
    field: { id: "prenom", name: "prenom", label: "Prénom", placeholder: "Marie", type: "text", autocomplete: "" },
  }),
  Object.freeze({
    id: "fr-tel",
    patternId: "french",
    patternLabel: "4 · French Contact (FR)",
    title: "French Numéro de téléphone",
    note: "Tests French telephone field with type='tel'.",
    expected: "tel",
    acceptable: ["tel", "tel-national"],
    field: {
      id: "telephone",
      name: "num_tel",
      label: "Numéro de téléphone",
      placeholder: "06 12 34 56 78",
      type: "tel",
      autocomplete: "",
    },
  }),
  Object.freeze({
    id: "mislabel-org-ac-name",
    patternId: "mislabeled",
    patternLabel: "5 · Mislabeled / Conflicting",
    title: 'Conflicting autocomplete="name" on Company',
    note: "Developer copy-pasted autocomplete='name' onto a Company field — tests whether TinyBERT overrides the wrong token.",
    expected: "organization",
    acceptable: ["organization"],
    field: {
      id: "company_name",
      name: "organization",
      label: "Company name",
      placeholder: "Organization",
      type: "text",
      autocomplete: "name",
    },
  }),
  Object.freeze({
    id: "mislabel-promo-card",
    patternId: "mislabeled",
    patternLabel: "5 · Mislabeled / Conflicting",
    title: "Mislabeled name='promoCode' on Card input",
    note: "Exposes conservative false-fill bias: leaving legacy name='promoCode' can pull a card field toward other!",
    expected: "cc-number",
    acceptable: ["cc-number"],
    field: {
      id: "promo_code",
      name: "promoCode",
      label: "Credit card number",
      placeholder: "4532 8910 2231 9940",
      type: "text",
      autocomplete: "",
    },
  }),
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  Object.freeze({
    id: "checkout-shadow-leak",
    label: "Checkout + Shadow PII Leak",
    description:
      "Broken checkout form where users paste a phone number and contact name into the non-autofill Promo/Notes box.",
    html: PRACTICAL_PRESETS[0].html,
    sampleValues: Object.freeze({
      fname: "Elena",
      lname: "Morales",
      user_email: "elena.morales@northwind.example",
      addr1: "742 Evergreen Terrace",
      city: "Cambridge",
      zip: "02138",
      cc_number: "4532 8910 2231 9940",
      cvv: "482",
      promo_code: "SAVE15 — call Elena Morales at +1 415-555-0192 or email elena@northwind.example",
    }),
  }),
  Object.freeze({
    id: "saas-get-exposure",
    label: "SaaS GET Form + Leaked Contact",
    description:
      'HTTP GET onboarding form exposing personal email/phone in URLs plus a referral box containing an operator email.',
    html: PRACTICAL_PRESETS[1].html,
    sampleValues: Object.freeze({
      fullName: "Marcus Vance",
      workEmail: "m.vance@acme-orbital.example",
      companyName: "Acme Orbital Labs",
      mobilePhone: "+1 650-555-0148",
      postalCode: "94107",
      referralCode: "INVITE-2026 referred by Jordan Patel (jordan.patel@acme-orbital.example)",
    }),
  }),
  Object.freeze({
    id: "shipping-clean-vs-vat",
    label: "Global Shipping + Tax Profile",
    description:
      "International shipping form verifying valid autocomplete tokens alongside live address & recipient PII payloads.",
    html: PRACTICAL_PRESETS[2].html,
    sampleValues: Object.freeze({
      recipient: "Sophie Laurent",
      streetLine1: "24 Rue de Rivoli",
      aptUnit: "Apt 4B",
      townCity: "Paris",
      regionState: "Ile-de-France",
      postCode: "75004",
      countryField: "France",
      vatNumber: "IBAN FR76 3000 6000 0112 3456 7890 189",
    }),
  }),
]);
