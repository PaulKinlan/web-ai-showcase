// Pure core logic for Clinical DeID-BERT (i2b2 HIPAA PHI De-Identification).
// Zero DOM dependencies — shared across worker.js, all 5 frontend routes, and Node tests.
//
// Upstream model: obi/deid_bert_i2b2 (MIT, Bio_ClinicalBERT fine-tuned on i2b2/UTHealth 2014).
// Browser ONNX:   onnx-community/deid_bert_i2b2-ONNX (onnx/model_quantized.onnx, 108.51 MB q8, WASM).
// Tagging scheme: 45 BILOU labels (B-/I-/L-/U- x 11 HIPAA PHI categories + O).

export const UPSTREAM_MODEL = "obi/deid_bert_i2b2";
export const ONNX_REPO = "onnx-community/deid_bert_i2b2-ONNX";
export const TASK = "token-classification";
export const LICENSE = "MIT";
export const WASM_DTYPE = "q8";
export const MODEL_BYTES = 108_507_617;
export const WASM_SIZE_MB = 108.51;
export const MAX_TOKENS = 512;
export const TRAIN_SEQ_LEN = 128;
export const TRAIN_CONTEXT_WINDOW = 32;
export const VOCAB_SIZE = 28_996;
export const NUM_LABELS = 45;
export const NUM_CATEGORIES = 11;
export const DEFAULT_CONFIDENCE_THRESHOLD = 0.5;

// Stage 2 Multi-Model metadata (reuses ../zero-shot-text/worker.js)
export const STAGE2_REPO = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 87.3;
export const STAGE2_LICENSE = "MIT";

export const SAFETY_NOTICE =
  "All clinical note presets on this page are 100% synthetic (zero real patient records). " +
  "Automated PHI de-identification is an assistive screening tool and requires human review before HIPAA Safe Harbor release.";

// Exact id2label map verified from live onnx-community/deid_bert_i2b2-ONNX/config.json (45 BILOU labels).
export const ID2LABEL = Object.freeze({
  0: "B-AGE",
  1: "B-DATE",
  2: "B-EMAIL",
  3: "B-HOSP",
  4: "B-ID",
  5: "B-LOC",
  6: "B-OTHERPHI",
  7: "B-PATIENT",
  8: "B-PATORG",
  9: "B-PHONE",
  10: "B-STAFF",
  11: "I-AGE",
  12: "I-DATE",
  13: "I-EMAIL",
  14: "I-HOSP",
  15: "I-ID",
  16: "I-LOC",
  17: "I-OTHERPHI",
  18: "I-PATIENT",
  19: "I-PATORG",
  20: "I-PHONE",
  21: "I-STAFF",
  22: "L-AGE",
  23: "L-DATE",
  24: "L-EMAIL",
  25: "L-HOSP",
  26: "L-ID",
  27: "L-LOC",
  28: "L-OTHERPHI",
  29: "L-PATIENT",
  30: "L-PATORG",
  31: "L-PHONE",
  32: "L-STAFF",
  33: "O",
  34: "U-AGE",
  35: "U-DATE",
  36: "U-EMAIL",
  37: "U-HOSP",
  38: "U-ID",
  39: "U-LOC",
  40: "U-OTHERPHI",
  41: "U-PATIENT",
  42: "U-PATORG",
  43: "U-PHONE",
  44: "U-STAFF",
});

// Four visual groups mapped strictly to public/styles.css semantic design tokens (--bad, --warn, --accent, --good).
export const PHI_GROUPS = Object.freeze({
  identity: Object.freeze({
    id: "identity",
    label: "People & Age",
    shortLabel: "Identity",
    token: "bad",
    description: "Patient names, clinical staff names, and ages.",
  }),
  contact: Object.freeze({
    id: "contact",
    label: "IDs & Contact",
    shortLabel: "IDs / Contact",
    token: "warn",
    description: "Phone/fax numbers, emails, MRNs/account IDs, and other PHI.",
  }),
  org: Object.freeze({
    id: "org",
    label: "Hospitals & Orgs",
    shortLabel: "Orgs",
    token: "accent",
    description: "Hospital/clinic names and patient employers/organizations.",
  }),
  temporal: Object.freeze({
    id: "temporal",
    label: "Dates & Locations",
    shortLabel: "Dates / Loc",
    token: "good",
    description: "Dates (admission, discharge, DOB, years) and street/city/state/ZIP locations.",
  }),
});

// Grounded i2b2/UTHealth 2014 PHI categories (train/test counts from obi/deid_bert_i2b2 model card).
export const PHI_CATEGORIES = Object.freeze([
  {
    type: "PATIENT",
    label: "Patient Name",
    shortLabel: "PATIENT",
    hipaaRef: "HIPAA #1 · Names",
    group: "identity",
    i2b2TrainCount: 1316,
    i2b2TestCount: 879,
    description: "Full or partial patient names (first, middle, surname, initials).",
    example: "Jack Reacher, M. Alvarez",
    pseudonyms: ["Patient Alpha", "Patient Beta", "Patient Gamma", "Patient Delta", "Patient Echo"],
  },
  {
    type: "STAFF",
    label: "Clinical Staff",
    shortLabel: "STAFF",
    hipaaRef: "i2b2 Provider/Staff",
    group: "identity",
    i2b2TrainCount: 3149,
    i2b2TestCount: 2004,
    description: "Physicians, nurses, residents, and care team names.",
    example: "Dr. Sarah Jenkins, Hassan V Kim, MD",
    pseudonyms: ["Clinician A", "Clinician B", "Clinician C", "Clinician D", "Clinician E"],
  },
  {
    type: "AGE",
    label: "Age",
    shortLabel: "AGE",
    hipaaRef: "HIPAA #3 · Ages (>89)",
    group: "identity",
    i2b2TrainCount: 1233,
    i2b2TestCount: 764,
    description: "Patient age expressions (i2b2 tags all explicit ages, especially critical for >89).",
    example: "54 y.o., 91-year-old",
    pseudonyms: ["[AGE_A]", "[AGE_B]", "[AGE_C]", "[AGE_D]"],
  },
  {
    type: "DATE",
    label: "Date / Year",
    shortLabel: "DATE",
    hipaaRef: "HIPAA #3 · Dates",
    group: "temporal",
    i2b2TrainCount: 7502,
    i2b2TestCount: 4980,
    description: "Admission/discharge dates, DOBs, appointment dates, and years.",
    example: "10/12/1982, January 21, 1928",
    pseudonyms: ["01/01/2000", "01/08/2000", "01/15/2000", "01/22/2000", "01/29/2000"],
  },
  {
    type: "HOSP",
    label: "Hospital / Facility",
    shortLabel: "HOSP",
    hipaaRef: "i2b2 Facility",
    group: "org",
    i2b2TrainCount: 1437,
    i2b2TestCount: 875,
    description: "Hospitals, clinics, medical centers, and named care units.",
    example: "Harborview Clinic, Northgate Medical Center",
    pseudonyms: ["Facility A", "Facility B", "Facility C", "Facility D"],
  },
  {
    type: "LOC",
    label: "Location / Address",
    shortLabel: "LOC",
    hipaaRef: "HIPAA #2 · Geographic Subdivisions",
    group: "temporal",
    i2b2TrainCount: 1206,
    i2b2TestCount: 856,
    description: "Street addresses, cities, states, countries, and ZIP codes.",
    example: "123 Park Drive, San Diego, CA 92101",
    pseudonyms: ["City A, ST 00001", "City B, ST 00002", "City C, ST 00003", "City D, ST 00004"],
  },
  {
    type: "ID",
    label: "Medical / Account ID",
    shortLabel: "ID",
    hipaaRef: "HIPAA #8/#9/#10 · MRN / Account / SSN",
    group: "contact",
    i2b2TrainCount: 881,
    i2b2TestCount: 625,
    description: "Medical record numbers (MRN), encounter IDs, SSNs, and device/license IDs.",
    example: "MRN-4829103, HCS843",
    pseudonyms: ["ID-0001", "ID-0002", "ID-0003", "ID-0004", "ID-0005"],
  },
  {
    type: "PHONE",
    label: "Phone / Fax",
    shortLabel: "PHONE",
    hipaaRef: "HIPAA #4/#5 · Telephone / Fax",
    group: "contact",
    i2b2TrainCount: 317,
    i2b2TestCount: 217,
    description: "Telephone, pager, and fax numbers.",
    example: "(634) 743-5135, 555-867-5309",
    pseudonyms: ["(555) 010-0101", "(555) 010-0102", "(555) 010-0103", "(555) 010-0104"],
  },
  {
    type: "PATORG",
    label: "Patient Org / Employer",
    shortLabel: "PATORG",
    hipaaRef: "i2b2 Profession / Org",
    group: "org",
    i2b2TrainCount: 124,
    i2b2TestCount: 82,
    description: "Patient employer, school, or non-healthcare organization.",
    example: "Pacific Freight Logistics",
    pseudonyms: ["Employer A", "Employer B", "Employer C"],
  },
  {
    type: "EMAIL",
    label: "Email Address",
    shortLabel: "EMAIL",
    hipaaRef: "HIPAA #6 · Email",
    group: "contact",
    i2b2TrainCount: 4,
    i2b2TestCount: 1,
    description: "Electronic mail addresses (very rare in i2b2 2014: 4 train / 1 test examples).",
    example: "patient.demo@example.invalid",
    pseudonyms: ["contact1@example.invalid", "contact2@example.invalid", "contact3@example.invalid"],
  },
  {
    type: "OTHERPHI",
    label: "Other PHI",
    shortLabel: "OTHERPHI",
    hipaaRef: "HIPAA #18 · Any Other Unique Identifier",
    group: "contact",
    i2b2TrainCount: 2,
    i2b2TestCount: 0,
    description: "Miscellaneous unique identifying numbers/URLs (2 train / 0 test examples in i2b2).",
    example: "URL or unique portal handle",
    pseudonyms: ["[OTHER_1]", "[OTHER_2]", "[OTHER_3]"],
  },
]);

export const PHI_CATEGORY_MAP = Object.freeze(
  Object.fromEntries(PHI_CATEGORIES.map((c) => [c.type, c])),
);

export const ALL_PHI_TYPES = Object.freeze(PHI_CATEGORIES.map((c) => c.type));

export const STRUCTURED_BRIDGE_TYPES = new Set(["DATE", "PHONE", "EMAIL", "ID", "OTHERPHI", "LOC"]);

export const REDACTION_MODES = Object.freeze([
  { id: "tag", label: "[CATEGORY_N] Tag" },
  { id: "block", label: "███ Solid Block" },
  { id: "pseudonym", label: "Synthetic Surrogate" },
]);

export const THRESHOLD_SWEEP_GRID = Object.freeze([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]);

export function groupOfCategory(type) {
  return PHI_CATEGORY_MAP[type]?.group || "contact";
}

export function parseBilouLabel(entity) {
  const raw = String(entity || "O").trim();
  if (raw === "O" || !raw) return { prefix: "O", type: "O" };
  const m = /^([BILU])-(.+)$/.exec(raw);
  if (m) return { prefix: m[1], type: m[2] };
  return { prefix: "U", type: raw };
}

const SPECIAL_TOKEN_RE = /^\[(CLS|SEP|PAD|MASK)\]$/i;
const BRIDGE_PUNCT_RE = /^[-./:@(),]+$/;

/**
 * Align WordPiece tokens returned by `token-classification` back onto character offsets `[start, end]`
 * in the original `text` via monotonic cursor walk (skipping [CLS]/[SEP]/[PAD]).
 */
export function locateTokens(rawTokens, text) {
  const src = String(text ?? "");
  const lower = src.toLowerCase();
  let cursor = 0;
  const located = [];

  for (let i = 0; i < (rawTokens || []).length; i++) {
    const t = rawTokens[i];
    if (!t) continue;
    const word = String(t.word ?? "");
    if (SPECIAL_TOKEN_RE.test(word)) continue;

    const isSubword = word.startsWith("##");
    const surface = isSubword ? word.slice(2) : word;
    const score = Number(t.score);
    const { prefix, type } = parseBilouLabel(t.entity);

    let start = null;
    let end = null;
    if (surface && surface !== "[UNK]") {
      const needle = surface.toLowerCase();
      // Keep a tight window for subwords when possible, else search forward from cursor.
      let at = lower.indexOf(needle, cursor);
      if (at < 0 && cursor > 0) {
        // Fallback if tokenizer normalized punctuation/whitespace slightly.
        const trimmed = needle.trim();
        if (trimmed) at = lower.indexOf(trimmed, cursor);
      }
      if (at >= 0) {
        start = at;
        end = at + needle.length;
        cursor = end;
      }
    }

    located.push({
      index: Number.isFinite(Number(t.index)) ? Number(t.index) : i,
      entity: String(t.entity || "O"),
      prefix,
      entityType: type,
      score: Number.isFinite(score) ? score : NaN,
      word,
      surface,
      isSubword,
      start,
      end,
    });
  }

  return located;
}

/**
 * Merge BILOU (`B-`, `I-`, `L-`, `U-`, `O`) WordPiece token predictions into clean, non-overlapping
 * PHI entity spans. Handles WordPiece `##` subword continuations inside single words and tight
 * punctuation bridging inside structured identifiers (dates, phones, emails, MRNs).
 */
export function mergeBilouSpans(
  rawTokens,
  text,
  {
    minScore = DEFAULT_CONFIDENCE_THRESHOLD,
    allowedTypes = null,
    bridgePunctuation = true,
    rescueSubwordTail = true,
  } = {},
) {
  const src = String(text ?? "");
  const tokens = locateTokens(rawTokens, src);
  let nanCount = 0;
  for (const t of tokens) {
    if (!Number.isFinite(t.score)) nanCount++;
  }

  const rawSpans = [];
  let cur = null;

  function flushCurrent() {
    if (!cur) return;
    const entityScores = cur.entityTokens.map((x) => x.score).filter(Number.isFinite);
    const meanScore = entityScores.length
      ? entityScores.reduce((a, b) => a + b, 0) / entityScores.length
      : 0;
    const minTokenScore = entityScores.length ? Math.min(...entityScores) : 0;
    const spanText =
      cur.start != null && cur.end != null
        ? src.slice(cur.start, cur.end)
        : cur.tokens.map((x) => (x.isSubword ? x.surface : x.word)).join(" ");
    const bilouPattern = cur.entityTokens.map((x) => x.prefix).join("→");

    rawSpans.push({
      type: cur.type,
      label: PHI_CATEGORY_MAP[cur.type]?.label || cur.type,
      group: groupOfCategory(cur.type),
      start: cur.start,
      end: cur.end,
      text: spanText,
      score: meanScore,
      minTokenScore,
      tokenCount: cur.tokens.length,
      subwordCount: cur.tokens.filter((x) => x.isSubword).length,
      bilouPattern,
    });
    cur = null;
  }

  for (const t of tokens) {
    const prevEnd = cur
      ? cur.bridge.length > 0
        ? cur.bridge[cur.bridge.length - 1].end
        : cur.end
      : -1;
    const hasCoords = t.start != null && t.end != null && prevEnd != null && prevEnd >= 0;
    const zeroGap = cur != null && hasCoords && t.start === prevEnd;
    const gapText = cur && hasCoords && t.start >= prevEnd ? src.slice(prevEnd, t.start) : "";
    const tightGap = cur != null && hasCoords && t.start >= prevEnd && gapText.length <= 2 && /^\s*$/.test(gapText);

    if (t.prefix === "O" || t.entityType === "O") {
      if (rescueSubwordTail && cur && t.isSubword && zeroGap && cur.bridge.length === 0) {
        cur.tokens.push(t);
        cur.end = t.end;
        continue;
      }
      if (
        bridgePunctuation &&
        cur &&
        STRUCTURED_BRIDGE_TYPES.has(cur.type) &&
        BRIDGE_PUNCT_RE.test(t.surface.trim()) &&
        t.start != null &&
        cur.end != null &&
        t.start - cur.end <= 1 &&
        cur.bridge.length < 4
      ) {
        cur.bridge.push(t);
        continue;
      }
      flushCurrent();
      continue;
    }

    if (rescueSubwordTail && cur && t.isSubword && zeroGap && cur.bridge.length === 0 && cur.type !== t.entityType) {
      // Unbroken WordPiece continuation inside the same word whose tail flipped category (e.g. U-ID -> ##29 U-PHONE).
      cur.tokens.push(t);
      cur.end = Math.max(cur.end ?? 0, t.end);
      continue;
    }

    const type = t.entityType;
    const sameType = cur && cur.type === type;
    const subwordInSameWord = sameType && t.isSubword && zeroGap;
    const bridgedSameType =
      sameType && cur.bridge.length > 0 && STRUCTURED_BRIDGE_TYPES.has(type) && tightGap;

    let continues = false;
    if (sameType) {
      if (subwordInSameWord || bridgedSameType) {
        continues = true;
      } else if ((t.prefix === "I" || t.prefix === "L") && (zeroGap || !cur.closed)) {
        continues = true;
      }
    }

    if (continues) {
      if (cur.bridge.length > 0) {
        for (const b of cur.bridge) cur.tokens.push(b);
        cur.bridge = [];
      }
      cur.tokens.push(t);
      cur.entityTokens.push(t);
      if (cur.start == null) cur.start = t.start;
      if (t.end != null) cur.end = Math.max(cur.end ?? 0, t.end);
      if (t.prefix === "L" || t.prefix === "U") cur.closed = true;
    } else {
      flushCurrent();
      cur = {
        type,
        tokens: [t],
        entityTokens: [t],
        bridge: [],
        start: t.start,
        end: t.end,
        closed: t.prefix === "L" || t.prefix === "U",
      };
    }
  }
  flushCurrent();

  const allowedSet = allowedTypes instanceof Set ? allowedTypes : allowedTypes ? new Set(allowedTypes) : null;
  const filtered = rawSpans.filter((s) => {
    if (s.start == null || s.end == null || s.end <= s.start) return false;
    if (s.score < minScore) return false;
    if (allowedSet && !allowedSet.has(s.type)) return false;
    return true;
  });

  filtered.sort((a, b) => a.start - b.start || b.end - a.end);
  const cleanSpans = [];
  let lastEnd = -1;
  for (const s of filtered) {
    if (s.start < lastEnd) continue;
    cleanSpans.push(s);
    lastEnd = s.end;
  }

  const counts = {};
  for (const s of cleanSpans) {
    counts[s.type] = (counts[s.type] || 0) + 1;
  }

  return {
    tokens,
    allSpans: rawSpans.filter((s) => s.start != null && s.end != null && s.end > s.start),
    spans: cleanSpans,
    counts,
    nanCount,
  };
}

/**
 * Redact detected PHI spans in one of three deterministic modes:
 *  - "tag":       [PATIENT_1], [DATE_1], ... (consistent ID per normalized value within category)
 *  - "block":     ████ solid block matching original span length
 *  - "pseudonym": consistent clearly synthetic surrogate (e.g. "Patient Alpha", "01/01/2000")
 */
export function redactClinicalText(text, spans, { mode = "tag", allowedTypes = null } = {}) {
  const src = String(text ?? "");
  const allowedSet = allowedTypes instanceof Set ? allowedTypes : allowedTypes ? new Set(allowedTypes) : null;
  const ordered = (Array.isArray(spans) ? spans : [])
    .filter((s) => s && typeof s.start === "number" && typeof s.end === "number" && s.end > s.start)
    .filter((s) => !allowedSet || allowedSet.has(s.type))
    .slice()
    .sort((a, b) => a.start - b.start);

  const typeCounters = new Map();
  const valueMap = new Map();
  const replacements = [];
  let out = "";
  let cursor = 0;

  for (const span of ordered) {
    if (span.start < cursor) continue;
    out += src.slice(cursor, span.start);

    const original = src.slice(span.start, span.end);
    const normKey = `${span.type}\0${original.trim().toLowerCase()}`;
    let replacement = "";

    if (mode === "block") {
      const len = Math.max(3, Math.min(original.length, 32));
      replacement = "█".repeat(len);
    } else if (mode === "pseudonym") {
      if (valueMap.has(normKey)) {
        replacement = valueMap.get(normKey);
      } else {
        const nextIdx = (typeCounters.get(span.type) || 0) + 1;
        typeCounters.set(span.type, nextIdx);
        const pool = PHI_CATEGORY_MAP[span.type]?.pseudonyms || [`[${span.type}_SYNTH]`];
        const base = pool[(nextIdx - 1) % pool.length];
        replacement = nextIdx > pool.length ? `${base} #${nextIdx}` : base;
        valueMap.set(normKey, replacement);
      }
    } else {
      if (valueMap.has(normKey)) {
        replacement = valueMap.get(normKey);
      } else {
        const nextIdx = (typeCounters.get(span.type) || 0) + 1;
        typeCounters.set(span.type, nextIdx);
        replacement = `[${span.type}_${nextIdx}]`;
        valueMap.set(normKey, replacement);
      }
    }

    const redactedStart = out.length;
    out += replacement;
    const redactedEnd = out.length;

    replacements.push({
      index: replacements.length + 1,
      type: span.type,
      label: span.label || PHI_CATEGORY_MAP[span.type]?.label || span.type,
      group: span.group || groupOfCategory(span.type),
      score: span.score,
      start: span.start,
      end: span.end,
      redactedStart,
      redactedEnd,
      original,
      replacement,
    });

    cursor = span.end;
  }

  out += src.slice(cursor);

  return {
    mode,
    originalText: src,
    redactedText: out,
    replacements,
    redactedCount: replacements.length,
  };
}

/**
 * Evaluate detected PHI spans against annotated synthetic gold spans (substring/overlap matching).
 * Used in Basics threshold sweep and Wild leakage stress-tester so Recall/Precision are measured live.
 */
export function evaluatePhiGold(detectedSpans, goldItems, text = "") {
  const detected = Array.isArray(detectedSpans) ? detectedSpans : [];
  const gold = Array.isArray(goldItems) ? goldItems : [];

  // Resolve gold items to character ranges in `text` when only `{ text, type }` is provided.
  const srcLower = String(text ?? "").toLowerCase();
  let searchFrom = 0;
  const resolvedGold = gold.map((g, idx) => {
    if (typeof g.start === "number" && typeof g.end === "number") {
      return { ...g, idx };
    }
    const needle = String(g.text || "").toLowerCase();
    let at = needle ? srcLower.indexOf(needle, searchFrom) : -1;
    if (at < 0 && needle) at = srcLower.indexOf(needle, 0);
    const start = at >= 0 ? at : -1;
    const end = at >= 0 ? at + needle.length : -1;
    if (end > searchFrom) searchFrom = end;
    return { ...g, idx, start, end };
  });

  const matchedPred = new Set();
  const matchedGold = new Set();

  for (const g of resolvedGold) {
    for (let pi = 0; pi < detected.length; pi++) {
      if (matchedPred.has(pi)) continue;
      const p = detected[pi];
      const overlap =
        g.start >= 0 && g.end > g.start && p.start != null && p.end != null
          ? Math.min(g.end, p.end) - Math.max(g.start, p.start) > 0
          : String(p.text || "").toLowerCase().includes(String(g.text || "").toLowerCase()) ||
            String(g.text || "").toLowerCase().includes(String(p.text || "").toLowerCase());
      if (overlap) {
        matchedGold.add(g.idx);
        matchedPred.add(pi);
        break;
      }
    }
  }

  const tp = matchedGold.size;
  const fn = resolvedGold.length - tp;
  const fp = Math.max(0, detected.length - matchedPred.size);
  const recall = resolvedGold.length ? tp / resolvedGold.length : 1;
  const precision = detected.length ? tp / detected.length : 1;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return {
    tp,
    fp,
    fn,
    totalGold: resolvedGold.length,
    totalDetected: detected.length,
    recall,
    precision,
    f1,
    missed: resolvedGold.filter((g) => !matchedGold.has(g.idx)),
    matched: resolvedGold.filter((g) => matchedGold.has(g.idx)),
  };
}

/**
 * Sweep confidence thresholds across already-inferred raw spans (`allSpans`) to plot
 * Recall vs Precision without re-running the ONNX model.
 */
export function sweepConfidenceThresholds(allSpans, goldItems, text, thresholds = THRESHOLD_SWEEP_GRID) {
  const raw = Array.isArray(allSpans) ? allSpans : [];
  return thresholds.map((thr) => {
    const kept = raw.filter((s) => s.score >= thr);
    const metrics = evaluatePhiGold(kept, goldItems, text);
    return { threshold: thr, ...metrics };
  });
}

/**
 * Verify that none of the original PHI values in `replacements` remain verbatim in `redactedText`.
 */
export function verifyZeroPhiHandoff(redactedText, replacements) {
  const red = String(redactedText ?? "");
  const redLower = red.toLowerCase();
  const leakedItems = [];
  const seen = new Set();

  for (const rep of replacements || []) {
    const orig = String(rep?.original ?? "").trim();
    if (orig.length < 3) continue;
    const key = orig.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    // Avoid false alarm if the redacted replacement itself deliberately contains the original (should never happen).
    if (redLower.includes(key)) {
      leakedItems.push({ type: rep.type, original: orig });
    }
  }

  return {
    clean: leakedItems.length === 0,
    leakedCount: leakedItems.length,
    leakedItems,
    checkedCount: seen.size,
  };
}

/**
 * Dynamically map zero-shot-text/worker.js NLI output using `res.classNames` rather than hardcoded indices.
 */
export function mapNliClassProbabilities(nliRows, classNames) {
  const names =
    Array.isArray(classNames) && classNames.length > 0
      ? classNames.map((n) => String(n).toLowerCase())
      : ["contradiction", "neutral", "entailment"];

  const findIdx = (needle, fallback) => {
    const idx = names.findIndex((n) => n.includes(needle));
    return idx >= 0 ? idx : fallback;
  };

  const entailIdx = findIdx("entail", Math.min(2, names.length - 1));
  const contraIdx = findIdx("contra", 0);
  const neutralIdx = findIdx(
    "neutr",
    [0, 1, 2].find((i) => i !== entailIdx && i !== contraIdx && i < names.length) ?? 1,
  );

  const rows = (Array.isArray(nliRows) ? nliRows : []).map((row) => {
    const probs = Array.isArray(row?.probs) ? row.probs : [];
    const logits = Array.isArray(row?.logits) ? row.logits : [];
    return {
      label: String(row?.label ?? ""),
      entailment: Number.isFinite(probs[entailIdx]) ? probs[entailIdx] : 0,
      neutral: Number.isFinite(probs[neutralIdx]) ? probs[neutralIdx] : 0,
      contradiction: Number.isFinite(probs[contraIdx]) ? probs[contraIdx] : 0,
      entailmentLogit: Number.isFinite(logits[entailIdx]) ? logits[entailIdx] : 0,
      neutralLogit: Number.isFinite(logits[neutralIdx]) ? logits[neutralIdx] : 0,
      contradictionLogit: Number.isFinite(logits[contraIdx]) ? logits[contraIdx] : 0,
    };
  });

  return {
    classNames: names,
    indices: { entailment: entailIdx, neutral: neutralIdx, contradiction: contraIdx },
    rows,
  };
}

// ── RFC 4180 CSV Parsing & Formula-Safe Exports ───────────────────────────────

const FORMULA_PREFIX_RE = /^[=+\-@\t\r]/;
const LEADING_WS_FORMULA_RE = /^\s+[=+\-@]/;

export function escapeCsvCell(val) {
  let s = String(val ?? "");
  if (FORMULA_PREFIX_RE.test(s) || LEADING_WS_FORMULA_RE.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    return '"' + s.replace(/"/g, '""') + '"';
  }
  return s;
}

export function formatCsv(rows, columns) {
  const header = columns.map((c) => escapeCsvCell(c)).join(",");
  const lines = (rows || []).map((row) => columns.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  return [header, ...lines].join("\r\n") + "\r\n";
}

export function parseCsv(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          cell += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
      continue;
    }
    if (ch === '"') {
      if (cell.length === 0) inQuotes = true;
      else cell += ch;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r" && src[i + 1] === "\n") {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
      i++;
    } else if (ch === "\n" || ch === "\r") {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (inQuotes) throw new Error("Malformed CSV: unterminated quoted field.");
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => c.trim().length > 0));
}

export function parseMarkdownNotes(text) {
  const lines = String(text ?? "").split(/\r?\n/);
  const notes = [];
  let heading = "";
  let buf = [];

  const flush = () => {
    const body = buf.join(" ").replace(/\*\*([^*]+)\*\*/g, "$1").replace(/`([^`]+)`/g, "$1").trim();
    buf = [];
    if (body) notes.push({ id: `MD-${notes.length + 1}`, title: heading || `Note ${notes.length + 1}`, text: body });
  };

  for (const line of lines) {
    const h = /^#{1,6}\s+(.+)$/.exec(line.trim());
    if (h) {
      flush();
      heading = h[1].trim();
      continue;
    }
    const t = line.trim();
    if (!t) {
      flush();
    } else {
      buf.push(t.replace(/^[-*]\s+/, ""));
    }
  }
  flush();
  return notes;
}

export function parseUploadedNotes(content, filename = "notes.txt", { maxNotes = 200, maxChars = 4000 } = {}) {
  const raw = String(content ?? "");
  const ext = String(filename).split(".").pop()?.toLowerCase() || "txt";
  const warnings = [];
  let notes = [];
  let format = "text";

  if (ext === "json") {
    format = "json";
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (err) {
      throw new Error(`Invalid JSON in ${filename}: ${err.message}`);
    }
    const list = Array.isArray(parsed) ? parsed : parsed?.notes || parsed?.records || parsed?.documents;
    if (!Array.isArray(list)) {
      throw new Error(`JSON in ${filename} must be an array or have a "notes" / "records" array.`);
    }
    let skipped = 0;
    for (let i = 0; i < list.length; i++) {
      const item = list[i];
      if (typeof item === "string" && item.trim()) {
        notes.push({ id: `NOTE-${notes.length + 1}`, title: `Record ${i + 1}`, text: item.trim() });
      } else if (item && typeof item === "object") {
        const body = String(item.text ?? item.note ?? item.body ?? item.content ?? "").trim();
        if (body) {
          notes.push({
            id: String(item.id ?? `NOTE-${notes.length + 1}`),
            title: String(item.title ?? item.type ?? `Record ${i + 1}`),
            text: body,
          });
        } else skipped++;
      } else skipped++;
    }
    if (skipped) warnings.push(`Skipped ${skipped} empty or non-text JSON record(s).`);
  } else if (ext === "csv") {
    format = "csv";
    const rows = parseCsv(raw);
    if (!rows.length) throw new Error(`CSV file ${filename} contains no rows.`);
    const header = rows[0].map((c) => c.trim().toLowerCase());
    const textColNames = ["text", "note", "clinical_note", "note_text", "body", "content", "summary"];
    const idColNames = ["id", "note_id", "encounter_id", "case_id"];
    const titleColNames = ["title", "department", "specialty", "type"];
    const hasHeader = header.some((h) => textColNames.includes(h) || idColNames.includes(h));

    let textCol = header.findIndex((h) => textColNames.includes(h));
    const idCol = hasHeader ? header.findIndex((h) => idColNames.includes(h)) : -1;
    const titleCol = hasHeader ? header.findIndex((h) => titleColNames.includes(h)) : -1;
    const startRow = hasHeader ? 1 : 0;

    if (textCol < 0) {
      // Pick the longest-average column.
      const maxCols = Math.max(...rows.map((r) => r.length));
      let bestCol = 0;
      let bestAvg = -1;
      for (let c = 0; c < maxCols; c++) {
        const slice = rows.slice(startRow);
        const avg = slice.reduce((acc, r) => acc + String(r[c] ?? "").length, 0) / Math.max(1, slice.length);
        if (avg > bestAvg) {
          bestAvg = avg;
          bestCol = c;
        }
      }
      textCol = bestCol;
      warnings.push(`No standard text column header found; using column ${textCol + 1}.`);
    }

    let emptySkipped = 0;
    for (let r = startRow; r < rows.length; r++) {
      const row = rows[r];
      const body = String(row[textCol] ?? "").trim();
      if (!body) {
        emptySkipped++;
        continue;
      }
      notes.push({
        id: idCol >= 0 && row[idCol] ? String(row[idCol]).trim() : `ROW-${notes.length + 1}`,
        title: titleCol >= 0 && row[titleCol] ? String(row[titleCol]).trim() : `Note ${notes.length + 1}`,
        text: body,
      });
    }
    if (emptySkipped) warnings.push(`Skipped ${emptySkipped} empty CSV row(s).`);
  } else if (ext === "md" || ext === "markdown") {
    format = "markdown";
    notes = parseMarkdownNotes(raw);
  } else {
    format = "text";
    const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    notes = lines.map((line, i) => ({ id: `LINE-${i + 1}`, title: `Note ${i + 1}`, text: line }));
  }

  if (notes.length > maxNotes) {
    warnings.push(`Capped batch from ${notes.length} to ${maxNotes} notes.`);
    notes = notes.slice(0, maxNotes);
  }
  let truncatedCount = 0;
  notes = notes.map((n) => {
    if (n.text.length > maxChars) {
      truncatedCount++;
      return { ...n, text: n.text.slice(0, maxChars) };
    }
    return n;
  });
  if (truncatedCount) warnings.push(`Truncated ${truncatedCount} note(s) exceeding ${maxChars} characters.`);

  if (!notes.length) throw new Error(`No non-empty clinical notes found in ${filename}.`);
  return { format, notes, warnings };
}

export const AUDIT_CSV_COLUMNS = Object.freeze([
  "noteId",
  "noteTitle",
  "spanIndex",
  "category",
  "group",
  "score",
  "start",
  "end",
  "originalText",
  "replacement",
  "mode",
]);

export function buildBatchAuditRows(batchResults) {
  const rows = [];
  for (const item of batchResults || []) {
    const reps = item?.redacted?.replacements || [];
    for (const r of reps) {
      rows.push({
        noteId: item.id,
        noteTitle: item.title || item.id,
        spanIndex: r.index,
        category: r.type,
        group: r.group,
        score: Number(r.score).toFixed(4),
        start: r.start,
        end: r.end,
        originalText: r.original,
        replacement: r.replacement,
        mode: item.redacted.mode,
      });
    }
  }
  return rows;
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      task: TASK,
      dtype: WASM_DTYPE,
      safetyNotice: SAFETY_NOTICE,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

// ── 100% Synthetic Clinical Note Presets ──────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "discharge",
    label: "Synthetic Discharge Summary",
    text:
      "Discharge Summary — Harborview Clinic (synthetic note). Patient: Elena Vance, 67 y.o. female (DOB: 04/18/1959), " +
      "MRN-4829103. Admitted 03/12/2026 and discharged 03/17/2026 after stabilization of community-acquired pneumonia. " +
      "Attending: Dr. Sarah Jenkins, MD (pager 555-867-5309). Follow up at 742 Oakridge Drive, Portland, OR 97205 or email " +
      "elena.vance@example.invalid. Employer: Pacific Freight Logistics.",
  },
  {
    id: "radiology",
    label: "Synthetic Radiology Consult",
    text:
      "Chest CT Consult (synthetic): Patient Marcus Chen (age 41, ID: CT-99182) scanned on 06/04/2026 at Northgate Medical Center. " +
      "No acute pulmonary embolism or focal consolidation. Ordered by Dr. Priya Nair (ext. 412-555-0194). " +
      "Results routed to primary clinic in Seattle, WA 98101.",
  },
  {
    id: "intake",
    label: "Synthetic ER Intake",
    text:
      "Emergency Triage (synthetic): 91-year-old male Robert Miller arrived from 18 Maple Ave, Austin, TX 78701 on 11/02/2025 " +
      "with mild dehydration. Emergency contact phone (512) 555-0147. Seen by Nurse Carlos Vega, RN at St. Jude Regional Hospital.",
  },
  {
    id: "clean",
    label: "De-Identified Clinical Prose (Control)",
    text:
      "Assessment and Plan: Community-acquired pneumonia improving on oral amoxicillin-clavulanate. Oxygen saturation 97% on room air, " +
      "afebrile for 24 hours, normal renal function. Recommend repeat chest radiograph in six weeks if cough persists.",
  },
]);

export const BASICS_SUBWORD_PRESETS = Object.freeze([
  {
    id: "subwords-mixed",
    label: "Clinician Names, MRN & Phone",
    text:
      "Attending: Dr. Sarah Jenkins (555-867-5309), MRN-4829103, patient Elena Alvarez, DOB 04/18/1959, Northgate Medical Center.",
  },
  {
    id: "subwords-address",
    label: "Compound Street & Date",
    text:
      "Discharged 10/22/2025 to 1420 Hawthorne Blvd, Apt 4B, San Diego, CA 92101 under care of Dr. Roger C Kelly, MD.",
  },
]);

export const BASICS_THRESHOLD_NOTE = Object.freeze({
  text:
    "Synthetic Clinic Note: Patient Jack Reacher, 54 y.o. male (DOB 01/21/1972, MRN 7741920), seen on 10/12/2025 at " +
    "Harborview Medical Center in San Diego, CA 92101 by Dr. Roger Kelly (phone 634-555-5135). Employer: Meridian Freight.",
  gold: [
    { text: "Jack Reacher", type: "PATIENT" },
    { text: "54", type: "AGE" },
    { text: "01/21/1972", type: "DATE" },
    { text: "7741920", type: "ID" },
    { text: "10/12/2025", type: "DATE" },
    { text: "Harborview Medical Center", type: "HOSP" },
    { text: "San Diego", type: "LOC" },
    { text: "CA", type: "LOC" },
    { text: "92101", type: "LOC" },
    { text: "Roger Kelly", type: "STAFF" },
    { text: "634-555-5135", type: "PHONE" },
    { text: "Meridian Freight", type: "PATORG" },
  ],
});

export const PRACTICAL_BATCH_PRESETS = Object.freeze([
  {
    id: "discharge-queue",
    label: "Discharge Summaries (5 synthetic notes)",
    notes: [
      {
        id: "DS-101",
        title: "Cardiology Discharge",
        text: "Patient Elena Vance (age 67, DOB 04/18/1959, MRN-4829103) discharged from Harborview Clinic on 03/17/2026 by Dr. Sarah Jenkins (555-867-5309). Atrial fibrillation rate-controlled on metoprolol.",
      },
      {
        id: "DS-102",
        title: "Orthopedics Follow-up",
        text: "Inpatient note for Roger Bennett, 54 y.o., admitted 02/01/2026 at Northgate Medical Center, Seattle, WA 98101. Attending: Dr. Hassan Kim, MD (206-555-0133). Left knee arthroplasty recovery uncomplicated.",
      },
      {
        id: "DS-103",
        title: "Pulmonology Consult",
        text: "Marcus Chen (ID CT-99182) evaluated 06/04/2026 by Dr. Priya Nair (412-555-0194). Home address: 18 Maple Ave, Austin, TX 78701. Mild asthma exacerbation resolved with nebulized albuterol.",
      },
      {
        id: "DS-104",
        title: "Geriatrics Transfer",
        text: "91-year-old Robert Miller transferred 11/02/2025 to St. Jude Regional Hospital; family contact (512) 555-0147, employer Retired / Pacific Freight.",
      },
      {
        id: "DS-105",
        title: "Control (Already Clean)",
        text: "Routine post-op wound inspection clean, dry, intact without erythema or drainage. Continue acetaminophen as needed and ambulate twice daily.",
      },
    ],
  },
  {
    id: "intake-queue",
    label: "Intake & Radiology Queue (4 synthetic notes)",
    notes: [
      {
        id: "RAD-201",
        title: "MRI Lumbar Spine",
        text: "Patient Clara Ortiz (age 48, DOB 09/14/1977) referred by Dr. David Patel on 05/19/2026 at Mercy General Hospital. Mild L4-L5 disc bulge without central canal stenosis.",
      },
      {
        id: "RAD-202",
        title: "Lab Requisition",
        text: "Specimen ID LAB-662019 collected 04/03/2026 for Hannah Brooks, phone (312) 555-0188, living at 405 Lincoln St, Chicago, IL 60614. HbA1c 6.4%.",
      },
      {
        id: "RAD-203",
        title: "Telemetry Alert",
        text: "Nursing note by RN Carlos Vega at Memorial Clinic on 01/11/2026: sinus bradycardia episode self-resolved in 12 seconds.",
      },
      {
        id: "RAD-204",
        title: "Control (Clinical Template)",
        text: "Electrocardiogram demonstrates normal sinus rhythm at 72 bpm with normal axis and no acute ST-T wave changes.",
      },
    ],
  },
]);

export const WILD_PERTURBATION_SUITES = Object.freeze([
  {
    id: "clean-baseline",
    label: "1. Clean EHR Baseline",
    description: "Standard cased clinical note matching i2b2 training formatting.",
    text:
      "Patient Elena Vance, 67 y.o. female (DOB: 04/18/1959, MRN-4829103), was discharged on 03/17/2026 from Harborview Clinic, " +
      "Portland, OR 97205. Attending: Dr. Sarah Jenkins (phone 555-867-5309). Email: elena.vance@example.invalid.",
    gold: [
      { text: "Elena Vance", type: "PATIENT" },
      { text: "67", type: "AGE" },
      { text: "04/18/1959", type: "DATE" },
      { text: "MRN-4829103", type: "ID" },
      { text: "03/17/2026", type: "DATE" },
      { text: "Harborview Clinic", type: "HOSP" },
      { text: "Portland", type: "LOC" },
      { text: "OR", type: "LOC" },
      { text: "97205", type: "LOC" },
      { text: "Sarah Jenkins", type: "STAFF" },
      { text: "555-867-5309", type: "PHONE" },
      { text: "elena.vance@example.invalid", type: "EMAIL" },
    ],
  },
  {
    id: "lowercase-dictation",
    label: "2. Lowercase Voice Dictation",
    description: "DeID-BERT uses a CASED Bio_ClinicalBERT tokenizer (do_lower_case: false); uncapitalized names degrade recall.",
    text:
      "patient elena vance 67 yo female dob 04/18/1959 mrn 4829103 discharged 03/17/2026 from harborview clinic " +
      "portland or 97205 seen by dr sarah jenkins call 555 867 5309",
    gold: [
      { text: "elena vance", type: "PATIENT" },
      { text: "67", type: "AGE" },
      { text: "04/18/1959", type: "DATE" },
      { text: "4829103", type: "ID" },
      { text: "03/17/2026", type: "DATE" },
      { text: "harborview clinic", type: "HOSP" },
      { text: "portland", type: "LOC" },
      { text: "or", type: "LOC" },
      { text: "97205", type: "LOC" },
      { text: "sarah jenkins", type: "STAFF" },
      { text: "555 867 5309", type: "PHONE" },
    ],
  },
  {
    id: "abbrev-no-punct",
    label: "3. Abbreviations & Missing Punctuation",
    description: "Compressed clinician shorthand (`Dr`, `DOB`, `pt`, `f/u`) and missing delimiters around IDs and phones.",
    text:
      "pt Marcus Chen 41yo DOB 09141984 MRN991820 f/u Dr Priya Nair Northgate Med Ctr Seattle WA98101 tel 4125550194",
    gold: [
      { text: "Marcus Chen", type: "PATIENT" },
      { text: "41yo", type: "AGE" },
      { text: "09141984", type: "DATE" },
      { text: "MRN991820", type: "ID" },
      { text: "Priya Nair", type: "STAFF" },
      { text: "Northgate Med Ctr", type: "HOSP" },
      { text: "Seattle", type: "LOC" },
      { text: "WA98101", type: "LOC" },
      { text: "4125550194", type: "PHONE" },
    ],
  },
  {
    id: "ocr-typos",
    label: "4. OCR & Typo Perturbations",
    description: "Character substitutions and broken tokens simulating scanned fax/PDF OCR noise.",
    text:
      "Patinet Robret MiIler (age 9l) admt 11-O2-2025 at St Jude Reg Hosp, 18 Map1e Ave Austin TX 78701. " +
      "Contcat Nurse Carl0s Vega 512.555.0147 or robert_m@example.invalid.",
    gold: [
      { text: "Robret MiIler", type: "PATIENT" },
      { text: "9l", type: "AGE" },
      { text: "11-O2-2025", type: "DATE" },
      { text: "St Jude Reg Hosp", type: "HOSP" },
      { text: "18 Map1e Ave", type: "LOC" },
      { text: "Austin", type: "LOC" },
      { text: "TX", type: "LOC" },
      { text: "78701", type: "LOC" },
      { text: "Carl0s Vega", type: "STAFF" },
      { text: "512.555.0147", type: "PHONE" },
      { text: "robert_m@example.invalid", type: "EMAIL" },
    ],
  },
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "cardiology-urgent",
    label: "Cardiology Chest Pain (Urgent)",
    text:
      "Patient Elena Vance, 67 y.o. female (DOB: 04/18/1959, MRN-4829103), presented to Harborview Clinic on 03/17/2026 " +
      "with acute substernal chest pressure radiating to the left jaw, diaphoresis, and elevated troponin I (0.42 ng/mL). " +
      "ECG shows lateral ST depression. Evaluated by Dr. Sarah Jenkins (555-867-5309); urgent cardiology catheterization consult requested.",
  },
  {
    id: "pulmonary-followup",
    label: "Pulmonary Radiology Follow-up",
    text:
      "Patient Marcus Chen (age 41, ID CT-99182) scanned on 06/04/2026 at Northgate Medical Center in Seattle, WA 98101. " +
      "Chest CT demonstrates resolving right lower lobe infiltrate compared with prior film, no pleural effusion, and no pulmonary embolism. " +
      "Attending Dr. Priya Nair (412-555-0194) recommends routine outpatient follow-up in 6 weeks.",
  },
  {
    id: "neurology-stroke",
    label: "Neurology Emergency (STAT)",
    text:
      "91-year-old Robert Miller arrived from 18 Maple Ave, Austin, TX 78701 on 11/02/2025 with sudden-onset right-sided hemiparesis " +
      "and expressive aphasia beginning 45 minutes prior to arrival. Contact Nurse Carlos Vega at (512) 555-0147. " +
      "Code Stroke activated at St. Jude Regional Hospital for emergent non-contrast head CT.",
  },
  {
    id: "routine-wellness",
    label: "Routine Preventive Wellness",
    text:
      "Patient Clara Ortiz (age 48, DOB 09/14/1977) seen by Dr. David Patel at Mercy General Hospital on 05/19/2026 for annual wellness exam. " +
      "Blood pressure 118/74 mmHg, lipids within target range, influenza vaccination updated, no acute complaints.",
  },
]);

export const DEFAULT_TRIAGE_LABELS =
  "urgent emergency escalation, cardiology consultation, neurology stroke alert, pulmonary radiology follow-up, routine outpatient wellness";
