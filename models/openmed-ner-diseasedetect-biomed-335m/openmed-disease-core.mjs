// Pure core logic for OpenMed DiseaseDetect BioMed 335M (BC5CDR Disease NER).
// Zero DOM dependencies — shared across worker.js, all 5 frontend routes, and Node tests.
//
// Upstream model: OpenMed/OpenMed-NER-DiseaseDetect-BioMed-335M (Apache-2.0)
// Browser ONNX:   onnx-community/OpenMed-NER-DiseaseDetect-BioMed-335M-ONNX
// Architecture:   BertForTokenClassification (24 layers, 16 heads, 1024 hidden, 4096 FFN, 512 ctx)
// Exact bytes:    model_quantized.onnx (335,827,631) + tokenizer.json (679,168) +
//                 tokenizer_config.json (1,483) + config.json (810) + special_tokens_map.json (695)
//                 = 336,509,787 B (336.51 MB, WASM q8).

export const UPSTREAM_MODEL = "OpenMed/OpenMed-NER-DiseaseDetect-BioMed-335M";
export const ONNX_REPO = "onnx-community/OpenMed-NER-DiseaseDetect-BioMed-335M-ONNX";
export const TASK = "token-classification";
export const LICENSE = "apache-2.0";
export const MODEL_TYPE = "bert";
export const ARCHITECTURES = "BertForTokenClassification";
export const WASM_DTYPE = "q8";

export const MODEL_ONNX_BYTES = 335_827_631;
export const TOKENIZER_BYTES = 679_168;
export const TOKENIZER_CONFIG_BYTES = 1_483;
export const CONFIG_BYTES = 810;
export const SPECIAL_TOKENS_BYTES = 695;
export const WASM_BYTES = MODEL_ONNX_BYTES + TOKENIZER_BYTES + TOKENIZER_CONFIG_BYTES +
  CONFIG_BYTES + SPECIAL_TOKENS_BYTES;
export const WASM_SIZE_MB = 336.51;

export const NUM_LAYERS = 24;
export const NUM_HEADS = 16;
export const HIDDEN_SIZE = 1024;
export const INTERMEDIATE_SIZE = 4096;
export const MAX_POSITION_EMBEDDINGS = 512;
export const CONFIG_VOCAB_SIZE = 30_522;
export const TOKENIZER_VOCAB_SIZE = 28_895;
export const DO_LOWER_CASE = true;
export const NUM_LABELS = 3;
export const DEFAULT_CONFIDENCE_THRESHOLD = 0.5;

export const ID2LABEL = Object.freeze({
  0: "O",
  1: "B-DISEASE",
  2: "I-DISEASE",
});

export const CARD_METRICS = Object.freeze({
  dataset: "BC5CDR_DISEASE",
  corpusAbstracts: 1500,
  corpusEntities: 5818,
  f1: 0.9005,
  precision: 0.8887,
  recall: 0.9126,
  accuracy: 0.9838,
});

// Stage 1 Multi-Model metadata (reuses ../deid-bert-i2b2/worker.js)
export const STAGE1_UPSTREAM = "obi/deid_bert_i2b2";
export const STAGE1_ONNX_REPO = "onnx-community/deid_bert_i2b2-ONNX";
export const STAGE1_DTYPE = "q8";
export const STAGE1_SIZE_MB = 108.51;
export const STAGE1_LICENSE = "mit";
export const COMBINED_PACK_SIZE_MB = 445.02;

export const CLINICAL_SAFETY_NOTICE =
  "Research and educational biomedical NER demonstration only — not a medical device and not for clinical diagnosis. " +
  "All EHR examples are 100% synthetic (zero real patient records). Automated NER is probabilistic and misses or mislabels entities.";

export const THRESHOLD_SWEEP_GRID = Object.freeze([0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]);

export function countNonFinite(values) {
  let count = 0;
  for (let i = 0; i < (values?.length ?? 0); i++) {
    if (!Number.isFinite(Number(values[i]))) count += 1;
  }
  return count;
}

export function softmax(values) {
  const arr = Array.from(values || [], Number);
  if (!arr.length) return [];
  let max = -Infinity;
  for (const v of arr) {
    if (Number.isFinite(v) && v > max) max = v;
  }
  if (!Number.isFinite(max)) return arr.map(() => 0);
  const exps = arr.map((v) => (Number.isFinite(v) ? Math.exp(v - max) : 0));
  const sum = exps.reduce((a, b) => a + b, 0);
  if (!Number.isFinite(sum) || sum <= 0) return arr.map(() => 0);
  return exps.map((e) => e / sum);
}

export function parseBioLabel(entity) {
  const raw = String(entity ?? "O").trim();
  if (!raw || raw === "O") return { prefix: "O", type: "O" };
  const m = /^([BI])-(.+)$/.exec(raw);
  if (m) return { prefix: m[1], type: m[2] };
  return { prefix: "B", type: raw };
}

const SPECIAL_TOKEN_RE = /^\[(CLS|SEP|PAD|MASK)\]$/i;
const BRIDGE_JOIN_RE = /^[-'’./]+$/;

function foldAsciiChar(ch) {
  return ch.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
}

function buildFoldedIndex(src) {
  let folded = "";
  const origStartAt = [];
  const origEndAt = [];
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    const clean = foldAsciiChar(ch);
    if (!clean) continue;
    for (let k = 0; k < clean.length; k++) {
      folded += clean[k];
      origStartAt.push(i);
      origEndAt.push(i + 1);
    }
  }
  return { folded, origStartAt, origEndAt };
}

/**
 * Align WordPiece tokens returned by `token-classification` back onto character offsets `[start, end]`
 * in the original `text` via monotonic cursor walk (skipping [CLS]/[SEP]/[PAD]/[MASK]).
 * Falls back to accent-folded search so `do_lower_case: true` accent-stripped tokens match source text.
 */
export function locateWordPieceTokens(rawTokens, text) {
  const src = String(text ?? "");
  const lower = src.toLowerCase();
  const { folded, origStartAt, origEndAt } = buildFoldedIndex(src);
  let cursor = 0;
  let foldedCursor = 0;
  const located = [];

  for (let i = 0; i < (rawTokens || []).length; i++) {
    const t = rawTokens[i];
    if (!t) continue;
    const word = String(t.word ?? "");
    if (SPECIAL_TOKEN_RE.test(word)) continue;

    const isSubword = word.startsWith("##");
    const surface = isSubword ? word.slice(2) : word;
    const score = Number(t.score);
    const { prefix, type } = parseBioLabel(t.entity);

    let start = null;
    let end = null;
    if (surface && surface !== "[UNK]") {
      const needle = surface.toLowerCase();
      let at = lower.indexOf(needle, cursor);
      if (at >= 0) {
        start = at;
        end = at + needle.length;
        cursor = end;
        while (foldedCursor < origStartAt.length && origStartAt[foldedCursor] < cursor) {
          foldedCursor++;
        }
      } else {
        const fNeedle = foldAsciiChar(surface);
        if (fNeedle) {
          const fAt = folded.indexOf(fNeedle, foldedCursor);
          if (fAt >= 0 && fAt + fNeedle.length <= origEndAt.length) {
            start = origStartAt[fAt];
            end = origEndAt[fAt + fNeedle.length - 1];
            cursor = end;
            foldedCursor = fAt + fNeedle.length;
          }
        }
      }
    }

    located.push({
      index: Number.isFinite(Number(t.index)) ? Number(t.index) : i,
      entity: String(t.entity || "O"),
      prefix,
      entityType: type,
      score: Number.isFinite(score) ? score : NaN,
      logits: Array.isArray(t.logits) ? t.logits.map(Number) : null,
      probs: Array.isArray(t.probs) ? t.probs.map(Number) : null,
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
 * Merge BIO (`O`, `B-DISEASE`, `I-DISEASE`) WordPiece predictions into non-overlapping disease spans.
 *
 * Options:
 * - `minScore` (default 0.50; explicit `??` so `0` is respected)
 * - `repairOrphanI` (default true): promote orphan `I-DISEASE` after `O` to start a span vs strict drop
 * - `mergeSubwordO` (default true): absorb adjacent `##` subwords tagged `O` into an active word
 * - `bridgeHyphens` (default true): bridge tight `-`/`'` punctuation inside a compound disease phrase
 */
export function mergeDiseaseBioSpans(rawTokens, text, options = {}) {
  const minScore = options?.minScore ?? DEFAULT_CONFIDENCE_THRESHOLD;
  const repairOrphanI = options?.repairOrphanI ?? true;
  const mergeSubwordO = options?.mergeSubwordO ?? true;
  const bridgeHyphens = options?.bridgeHyphens ?? true;

  const src = String(text ?? "");
  const tokens = locateWordPieceTokens(rawTokens, src);

  let nanCount = 0;
  let bCount = 0;
  let iCount = 0;
  let oCount = 0;
  let orphanICount = 0;
  let strictDroppedTokens = 0;

  for (const t of tokens) {
    if (!Number.isFinite(t.score)) nanCount++;
    if (Array.isArray(t.logits)) nanCount += countNonFinite(t.logits);
    if (t.prefix === "B") bCount++;
    else if (t.prefix === "I") iCount++;
    else oCount++;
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
    const spanText = cur.start != null && cur.end != null
      ? src.slice(cur.start, cur.end)
      : cur.tokens.map((x) => (x.isSubword ? x.surface : x.word)).join(" ");
    const bioPattern = cur.entityTokens.map((x) => x.prefix).join("→");

    rawSpans.push({
      type: cur.type,
      start: cur.start,
      end: cur.end,
      text: spanText,
      score: meanScore,
      minTokenScore,
      tokenCount: cur.tokens.length,
      subwordCount: cur.tokens.filter((x) => x.isSubword).length,
      bioPattern,
      repairedOrphanI: cur.repairedOrphanI,
    });
    cur = null;
  }

  for (const t of tokens) {
    const prevEnd = cur
      ? cur.bridge.length > 0 ? cur.bridge[cur.bridge.length - 1].end : cur.end
      : -1;
    const hasCoords = t.start != null && t.end != null && prevEnd != null && prevEnd >= 0;
    const zeroGap = cur != null && hasCoords && t.start === prevEnd;
    const gapText = cur && hasCoords && t.start >= prevEnd ? src.slice(prevEnd, t.start) : "";
    const tightGap = cur != null && hasCoords && t.start >= prevEnd && gapText.length <= 1 &&
      /^\s*$/.test(gapText);

    if (t.prefix === "O" || t.entityType === "O") {
      if (mergeSubwordO && cur && t.isSubword && zeroGap && cur.bridge.length === 0) {
        cur.tokens.push(t);
        cur.end = t.end;
        continue;
      }
      if (
        bridgeHyphens &&
        cur &&
        BRIDGE_JOIN_RE.test(t.surface.trim()) &&
        t.start != null &&
        cur.end != null &&
        t.start - cur.end <= 1 &&
        cur.bridge.length < 2
      ) {
        cur.bridge.push(t);
        continue;
      }
      flushCurrent();
      continue;
    }

    const type = t.entityType;
    const sameType = cur && cur.type === type;
    const subwordInSameWord = sameType && t.isSubword && zeroGap;
    const bridgedContinuation = sameType && cur.bridge.length > 0 && tightGap;

    if (t.prefix === "I") {
      if (sameType && (subwordInSameWord || bridgedContinuation || cur.bridge.length === 0)) {
        if (cur.bridge.length > 0) {
          for (const b of cur.bridge) cur.tokens.push(b);
          cur.bridge = [];
        }
        cur.tokens.push(t);
        cur.entityTokens.push(t);
        if (cur.start == null) cur.start = t.start;
        if (t.end != null) cur.end = Math.max(cur.end ?? 0, t.end);
        continue;
      }
      // Orphan I-DISEASE with no active B-DISEASE span
      orphanICount++;
      flushCurrent();
      if (!repairOrphanI) {
        strictDroppedTokens++;
        continue;
      }
      cur = {
        type,
        tokens: [t],
        entityTokens: [t],
        bridge: [],
        start: t.start,
        end: t.end,
        repairedOrphanI: true,
      };
      continue;
    }

    // t.prefix === "B"
    if (subwordInSameWord) {
      // Subword ## piece inside the same word accidentally tagged B-DISEASE continues the word
      cur.tokens.push(t);
      cur.entityTokens.push(t);
      if (t.end != null) cur.end = Math.max(cur.end ?? 0, t.end);
      continue;
    }

    flushCurrent();
    cur = {
      type,
      tokens: [t],
      entityTokens: [t],
      bridge: [],
      start: t.start,
      end: t.end,
      repairedOrphanI: false,
    };
  }
  flushCurrent();

  const validSpans = rawSpans.filter((s) => s.start != null && s.end != null && s.end > s.start);
  const filtered = validSpans.filter((s) => s.score >= minScore);
  filtered.sort((a, b) => a.start - b.start || b.end - a.end);

  const cleanSpans = [];
  let lastEnd = -1;
  for (const s of filtered) {
    if (s.start < lastEnd) continue;
    cleanSpans.push(s);
    lastEnd = s.end;
  }

  return {
    tokens,
    allSpans: validSpans,
    spans: cleanSpans,
    bioStats: {
      bCount,
      iCount,
      oCount,
      orphanICount,
      repairedSpans: cleanSpans.filter((s) => s.repairedOrphanI).length,
      strictDroppedTokens,
    },
    nanCount,
  };
}

/**
 * Deduplicate detected disease mentions across a batch of notes/abstracts into a normalized lexicon.
 */
export function deduplicateDiseaseLexicon(batchItems) {
  const byKey = new Map();
  for (const item of batchItems || []) {
    const noteId = String(item?.id ?? "NOTE");
    for (const s of item?.spans || []) {
      const surface = String(s?.text ?? "").trim();
      if (!surface) continue;
      const key = surface.toLowerCase().replace(/\s+/g, " ");
      let entry = byKey.get(key);
      if (!entry) {
        entry = {
          normalized: key,
          surfaceCounts: new Map(),
          count: 0,
          scoreSum: 0,
          maxScore: 0,
          noteIds: new Set(),
        };
        byKey.set(key, entry);
      }
      entry.count += 1;
      const sc = Number.isFinite(Number(s.score)) ? Number(s.score) : 0;
      entry.scoreSum += sc;
      if (sc > entry.maxScore) entry.maxScore = sc;
      entry.noteIds.add(noteId);
      entry.surfaceCounts.set(surface, (entry.surfaceCounts.get(surface) || 0) + 1);
    }
  }

  return [...byKey.values()]
    .map((e) => {
      let canonical = e.normalized;
      let bestCnt = -1;
      for (const [surf, cnt] of e.surfaceCounts.entries()) {
        if (cnt > bestCnt) {
          bestCnt = cnt;
          canonical = surf;
        }
      }
      return {
        normalized: e.normalized,
        canonicalText: canonical,
        count: e.count,
        noteCount: e.noteIds.size,
        noteIds: [...e.noteIds],
        meanScore: e.count > 0 ? e.scoreSum / e.count : 0,
        maxScore: e.maxScore,
      };
    })
    .sort((a, b) =>
      b.count - a.count || b.maxScore - a.maxScore || a.canonicalText.localeCompare(b.canonicalText)
    );
}

/**
 * Evaluate detected DISEASE spans against annotated gold disease spans (overlap-based matching).
 */
export function evaluateDiseaseGold(detectedSpans, goldItems, text = "") {
  const detected = Array.isArray(detectedSpans) ? detectedSpans : [];
  const gold = Array.isArray(goldItems) ? goldItems : [];

  const srcLower = String(text ?? "").toLowerCase();
  let searchFrom = 0;
  const resolvedGold = gold.map((g, idx) => {
    const rawText = typeof g === "string" ? g : g.text;
    if (typeof g === "object" && typeof g.start === "number" && typeof g.end === "number") {
      return { ...g, text: rawText, idx };
    }
    const needle = String(rawText || "").toLowerCase();
    let at = needle ? srcLower.indexOf(needle, searchFrom) : -1;
    if (at < 0 && needle) at = srcLower.indexOf(needle, 0);
    const start = at >= 0 ? at : -1;
    const end = at >= 0 ? at + needle.length : -1;
    if (end > searchFrom) searchFrom = end;
    return { text: rawText, type: g?.type || "DISEASE", idx, start, end };
  });

  const matchedPred = new Set();
  const matchedGold = new Set();

  for (const g of resolvedGold) {
    for (let pi = 0; pi < detected.length; pi++) {
      if (matchedPred.has(pi)) continue;
      const p = detected[pi];
      const overlap = g.start >= 0 && g.end > g.start && p.start != null && p.end != null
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

export function sweepConfidenceThresholds(
  allSpans,
  goldItems,
  text,
  thresholds = THRESHOLD_SWEEP_GRID,
) {
  const raw = Array.isArray(allSpans) ? allSpans : [];
  return thresholds.map((thr) => {
    const kept = raw.filter((s) => s.score >= thr);
    return { threshold: thr, ...evaluateDiseaseGold(kept, goldItems, text) };
  });
}

// ── Multi-Model Stage 1 PHI Redaction + Zero-PHI Verification ─────────────────

export function redactPhiSpans(text, phiSpans, { mode = "tag" } = {}) {
  const src = String(text ?? "");
  const ordered = (Array.isArray(phiSpans) ? phiSpans : [])
    .filter((s) => s && typeof s.start === "number" && typeof s.end === "number" && s.end > s.start)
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
    const type = String(span.type || "PHI");
    const normKey = `${type}\0${original.trim().toLowerCase()}`;
    let replacement = "";
    if (mode === "block") {
      replacement = "█".repeat(Math.max(3, Math.min(original.length, 28)));
    } else if (valueMap.has(normKey)) {
      replacement = valueMap.get(normKey);
    } else {
      const idx = (typeCounters.get(type) || 0) + 1;
      typeCounters.set(type, idx);
      replacement = `[${type}_${idx}]`;
      valueMap.set(normKey, replacement);
    }
    const redactedStart = out.length;
    out += replacement;
    const redactedEnd = out.length;
    replacements.push({
      index: replacements.length + 1,
      type,
      score: Number(span.score ?? 0),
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

export function verifyZeroPhiHandoff(redactedText, replacements) {
  const redLower = String(redactedText ?? "").toLowerCase();
  const leakedItems = [];
  const seen = new Set();
  for (const rep of replacements || []) {
    const orig = String(rep?.original ?? "").trim();
    if (orig.length < 3) continue;
    const key = orig.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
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

// ── Ragged RFC 4180 CSV + Upload Parsers + OWASP Formula-Safe Exports ─────────

const FORMULA_PREFIX_RE = /^[ \t\r\n]*[=+\-@\t\r]/;

export function escapeCsvCell(value) {
  let s = value == null ? "" : String(value);
  if (FORMULA_PREFIX_RE.test(s)) {
    s = `'${s}`;
  }
  if (/[",\n\r]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = `${cols.map(escapeCsvCell).join(",")}\r\n`;
  if (!Array.isArray(rows) || !rows.length) return header;
  const body = rows
    .map((row) => cols.map((col) => escapeCsvCell(row?.[col] ?? "")).join(","))
    .join("\r\n");
  return `${header}${body}\r\n`;
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      task: TASK,
      license: LICENSE,
      dtype: WASM_DTYPE,
      safetyNotice: CLINICAL_SAFETY_NOTICE,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

export function parseRaggedCsv(text) {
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

export function detectCsvColumns(rows) {
  if (!Array.isArray(rows) || !rows.length) {
    return {
      hasHeader: false,
      textCol: 0,
      idCol: -1,
      titleCol: -1,
      startRow: 0,
      detectedColumnName: "col_1",
    };
  }
  const header = rows[0].map((c) => c.trim().toLowerCase());
  const textColNames = [
    "text",
    "abstract",
    "note",
    "clinical_note",
    "note_text",
    "body",
    "content",
    "summary",
    "sentence",
    "passage",
    "claim",
  ];
  const idColNames = ["id", "pmid", "note_id", "encounter_id", "case_id", "doc_id"];
  const titleColNames = ["title", "subject", "department", "specialty", "type", "journal"];

  const hasHeader = header.some(
    (h) => textColNames.includes(h) || idColNames.includes(h) || titleColNames.includes(h),
  );
  let textCol = hasHeader ? header.findIndex((h) => textColNames.includes(h)) : -1;
  const idCol = hasHeader ? header.findIndex((h) => idColNames.includes(h)) : -1;
  const titleCol = hasHeader ? header.findIndex((h) => titleColNames.includes(h)) : -1;
  const startRow = hasHeader ? 1 : 0;

  if (textCol < 0) {
    const dataRows = rows.slice(startRow);
    const maxCols = Math.max(...rows.map((r) => r.length));
    let bestCol = 0;
    let bestAvg = -1;
    for (let c = 0; c < maxCols; c++) {
      const avg = dataRows.reduce((acc, r) => acc + String(r[c] ?? "").length, 0) /
        Math.max(1, dataRows.length);
      if (avg > bestAvg) {
        bestAvg = avg;
        bestCol = c;
      }
    }
    textCol = bestCol;
  }

  const detectedColumnName = hasHeader && rows[0][textCol]
    ? rows[0][textCol].trim()
    : `col_${textCol + 1}`;

  return { hasHeader, textCol, idCol, titleCol, startRow, detectedColumnName };
}

export function parseMarkdownNotes(text) {
  const lines = String(text ?? "").split(/\r?\n/);
  const notes = [];
  let heading = "";
  let buf = [];

  const flush = () => {
    const body = buf.join(" ").replace(/\*\*([^*]+)\*\*/g, "$1").replace(/`([^`]+)`/g, "$1").trim();
    buf = [];
    if (body) {
      notes.push({
        id: `MD-${notes.length + 1}`,
        title: heading || `Passage ${notes.length + 1}`,
        text: body,
      });
    }
  };

  for (const line of lines) {
    const h = /^#{1,6}\s+(.+)$/.exec(line.trim());
    if (h) {
      flush();
      heading = h[1].trim();
      continue;
    }
    const t = line.trim();
    if (!t) flush();
    else buf.push(t.replace(/^[-*]\s+/, ""));
  }
  flush();
  return notes;
}

export function parseUploadedDocuments(
  content,
  filename = "notes.txt",
  { maxDocs = 200, maxChars = 4000, splitBlocks = false } = {},
) {
  const raw = String(content ?? "");
  if (!raw.trim()) throw new Error(`“${filename}” is empty.`);
  const ext = String(filename).split(".").pop()?.toLowerCase() || "txt";
  const warnings = [];
  let docs = [];
  let format = "text";
  let detectedColumn = null;

  if (ext === "json") {
    format = "json";
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (err) {
      throw new Error(`Invalid JSON in ${filename}: ${err.message}`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : parsed?.notes || parsed?.records || parsed?.documents || parsed?.abstracts;
    if (!Array.isArray(list)) {
      throw new Error(
        `JSON in ${filename} must be an array or contain a "notes" / "records" / "abstracts" array.`,
      );
    }
    for (let i = 0; i < list.length; i++) {
      const item = list[i];
      if (typeof item === "string" && item.trim()) {
        docs.push({ id: `DOC-${docs.length + 1}`, title: `Record ${i + 1}`, text: item.trim() });
      } else if (item && typeof item === "object") {
        const body = String(
          item.text ?? item.abstract ?? item.note ?? item.body ?? item.content ?? item.summary ??
            "",
        ).trim();
        if (body) {
          docs.push({
            id: String(item.id ?? item.pmid ?? `DOC-${docs.length + 1}`),
            title: String(item.title ?? item.subject ?? item.type ?? `Record ${i + 1}`),
            text: body,
          });
        }
      }
    }
  } else if (ext === "jsonl" || ext === "ndjson") {
    format = "jsonl";
    const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    for (let i = 0; i < lines.length; i++) {
      let item;
      try {
        item = JSON.parse(lines[i]);
      } catch (err) {
        throw new Error(`Invalid JSONL on line ${i + 1} in ${filename}: ${err.message}`);
      }
      const body = typeof item === "string"
        ? item.trim()
        : String(item?.text ?? item?.abstract ?? item?.note ?? item?.body ?? "").trim();
      if (body) {
        docs.push({
          id: String(item?.id ?? `JSONL-${docs.length + 1}`),
          title: String(item?.title ?? `Line ${i + 1}`),
          text: body,
        });
      }
    }
  } else if (ext === "csv") {
    format = "csv";
    const rows = parseRaggedCsv(raw);
    if (!rows.length) throw new Error(`CSV file ${filename} contains no rows.`);
    const colInfo = detectCsvColumns(rows);
    detectedColumn = colInfo.detectedColumnName;
    let raggedCount = 0;
    const expectedWidth = rows[0].length;
    for (let r = colInfo.startRow; r < rows.length; r++) {
      const row = rows[r];
      if (row.length !== expectedWidth) raggedCount++;
      const body = String(row[colInfo.textCol] ?? "").trim();
      if (!body) continue;
      docs.push({
        id: colInfo.idCol >= 0 && row[colInfo.idCol]
          ? String(row[colInfo.idCol]).trim()
          : `ROW-${docs.length + 1}`,
        title: colInfo.titleCol >= 0 && row[colInfo.titleCol]
          ? String(row[colInfo.titleCol]).trim()
          : `Row ${r + 1}`,
        text: body,
      });
    }
    if (raggedCount > 0) {
      warnings.push(`Handled ${raggedCount} ragged CSV row(s) using column "${detectedColumn}".`);
    }
  } else if (ext === "md" || ext === "markdown") {
    format = "markdown";
    docs = parseMarkdownNotes(raw);
  } else {
    format = "text";
    const parts = splitBlocks
      ? raw.split(/\r?\n\s*\r?\n/).map((p) => p.trim()).filter(Boolean)
      : raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    docs = parts.map((text, i) => ({ id: `TXT-${i + 1}`, title: `Entry ${i + 1}`, text }));
  }

  if (docs.length > maxDocs) {
    warnings.push(`Capped batch from ${docs.length} to ${maxDocs} documents.`);
    docs = docs.slice(0, maxDocs);
  }
  let truncated = 0;
  docs = docs.map((d) => {
    if (d.text.length > maxChars) {
      truncated++;
      return { ...d, text: d.text.slice(0, maxChars) };
    }
    return d;
  });
  if (truncated) {
    warnings.push(`Truncated ${truncated} document(s) exceeding ${maxChars} characters.`);
  }
  if (!docs.length) throw new Error(`No non-empty text found in ${filename}.`);
  return { format, docs, warnings, detectedColumn };
}

// ── Presets across all 5 routes ──────────────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "cardiometabolic",
    label: "Cardiometabolic Case Note",
    text:
      "The patient was diagnosed with diabetes mellitus type 2, essential hypertension, and hyperlipidemia. " +
      "Following acute myocardial infarction, left ventricular dysfunction and mild pulmonary edema were noted, " +
      "though deep vein thrombosis was excluded.",
  },
  {
    id: "neuro-onc",
    label: "PubMed Neuro-Oncology Abstract",
    text:
      "Symptoms of Alzheimer's disease and vascular dementia overlap in elderly cohorts, whereas glioblastoma multiforme " +
      "frequently presents with focal seizures, cerebral edema, and progressive aphasia. A possible link between " +
      "Parkinson's disease and neuroinflammation is also investigated.",
  },
  {
    id: "gi-pulm",
    label: "Autoimmune & Pulmonary Consult",
    text:
      "A possible link between Crohn's disease, ulcerative colitis, and gut microbiota is being investigated. " +
      "The sibling has a family history of cystic fibrosis, chronic sinusitis, and recurrent bacterial pneumonia.",
  },
  {
    id: "healthy-control",
    label: "Healthy Control (0 Diseases)",
    text:
      "Annual preventive wellness visit: vital signs normal, blood pressure 116/74 mmHg, resting heart rate 66 bpm, " +
      "normal sinus rhythm on ECG, balanced nutrition, and regular aerobic exercise.",
  },
]);

export const BASICS_BIO_PRESETS = Object.freeze([
  {
    id: "bio-compound",
    label: "Multi-Token & Apostrophe Diseases",
    text:
      "Alzheimer's disease, Crohn's disease, diabetes mellitus type 2, hepatocellular carcinoma, and Stevens-Johnson syndrome.",
  },
  {
    id: "bio-subwords",
    label: "Rare Medical WordPiece Roots",
    text:
      "Pheochromocytoma, cholangiocarcinoma, lymphangioleiomyomatosis, bronchopulmonary dysplasia, and thrombocytopenia.",
  },
  {
    id: "bio-long-512",
    label: ">512 WordPiece Truncation Probe",
    text: "Clinical literature review on chronic kidney disease and cardiovascular risk: " +
      Array.from(
        { length: 42 },
        (_, idx) =>
          `Segment ${
            idx + 1
          } evaluates hypertension, diabetic nephropathy, atrial fibrillation, and coronary artery disease progression in longitudinal follow-up.`,
      ).join(" ") +
      " Final tail mention: glioblastoma multiforme and systemic lupus erythematosus.",
  },
]);

export const BASICS_THRESHOLD_NOTE = Object.freeze({
  text:
    "PubMed Case Summary: The patient presented with chronic obstructive pulmonary disease, type 2 diabetes mellitus, " +
    "and atrial fibrillation. Imaging excluded pulmonary embolism, while biopsy confirmed hepatocellular carcinoma " +
    "with secondary ascites, portal hypertension, and mild anemia. History notable for gout and osteoarthritis.",
  gold: [
    "chronic obstructive pulmonary disease",
    "type 2 diabetes mellitus",
    "atrial fibrillation",
    "pulmonary embolism",
    "hepatocellular carcinoma",
    "ascites",
    "portal hypertension",
    "anemia",
    "gout",
    "osteoarthritis",
  ],
});

export const PRACTICAL_BATCH_QUEUE = Object.freeze([
  {
    id: "PMID-101",
    title: "Endocrinology · Diabetes & Nephropathy",
    text:
      "Longitudinal cohort of patients with diabetes mellitus type 2, diabetic nephropathy, and peripheral neuropathy receiving SGLT2 therapy.",
  },
  {
    id: "PMID-102",
    title: "Cardiology · Post-MI Triage",
    text:
      "Acute ST-elevation myocardial infarction complicated by cardiogenic shock, atrial fibrillation, and acute kidney injury.",
  },
  {
    id: "PMID-103",
    title: "Pulmonology · Airway & Genetic",
    text:
      "Pediatric patients with cystic fibrosis, allergic bronchopulmonary aspergillosis, and recurrent Pseudomonas pneumonia.",
  },
  {
    id: "PMID-104",
    title: "Neurology · Neurodegeneration",
    text:
      "Biomarker comparison across Alzheimer's disease, Lewy body dementia, Parkinson's disease, and frontotemporal lobar degeneration.",
  },
  {
    id: "PMID-105",
    title: "Gastroenterology · IBD Cohort",
    text:
      "Microbiome diversity in Crohn's disease and ulcerative colitis compared with non-inflammatory irritable bowel syndrome.",
  },
  {
    id: "PMID-106",
    title: "Control · Healthy Baseline",
    text:
      "Routine screening laboratory panel within normal reference limits; subject reports full exercise tolerance and normal sleep.",
  },
]);

export const WILD_PERTURBATION_SUITES = Object.freeze([
  {
    id: "abbrev-ambiguity",
    label: "1. Ambiguous Abbreviations (MS / PE / SLE / CHF / CAD)",
    description:
      "Tests clinical shorthand alongside non-medical lookalikes (MS Excel, PE class, CAD software).",
    text:
      "Neurology clinic notes MS and SLE flares; cardiology lists CHF, CAD, and suspected PE. " +
      "Non-medical sentence: She exported the MS Excel file during PE class using CAD software.",
  },
  {
    id: "negation-family",
    label: "2. Negation & Family History Scope",
    description:
      "Token-level BIO NER tags disease mentions regardless of clinical negation ('no evidence of', 'ruled out').",
    text:
      "Chest CT shows no evidence of pneumonia or pulmonary embolism. Patient denies migraine, chest pain, or seizure. " +
      "Family history positive for cystic fibrosis and breast cancer.",
  },
  {
    id: "anatomy-boundary",
    label: "3. Anatomy vs Disease Boundary",
    description:
      "Compares pure anatomical structures ('left ventricle', 'coronary artery') against pathological conditions.",
    text:
      "Left ventricle and coronary artery walls appear normal, whereas adjacent hepatic parenchyma shows liver cirrhosis, " +
      "splenomegaly, and acute renal failure without pulmonary edema.",
  },
  {
    id: "typos-multilingual",
    label: "4. Typos, Diacritics & Non-English Terms",
    description:
      "Probes uncased WordPiece robustness on spelling noise, diacritics, and Spanish/German cognates.",
    text: "Patient reports diabtes melitus, pnuemonia, hypertensíon, and migraine. " +
      "Spanish/German terms: enfermedad de Alzheimer, cáncer de pulmón, and Alzheimer-Krankheit.",
  },
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "synth-cardiology",
    label: "Synthetic Cardiology Discharge",
    text:
      "Discharge Summary (synthetic): Patient Elena Vance, 67 y.o. female (DOB 04/18/1959, MRN-4829103), discharged from " +
      "Harborview Clinic on 03/17/2026 by Dr. Sarah Jenkins (555-867-5309). Diagnosed with atrial fibrillation, " +
      "coronary artery disease, type 2 diabetes mellitus, and community-acquired pneumonia.",
  },
  {
    id: "synth-neuro",
    label: "Synthetic Neurology Emergency",
    text:
      "Emergency Consult (synthetic): 91-year-old Robert Miller from 18 Maple Ave, Austin, TX 78701 arrived on 11/02/2025 " +
      "at St. Jude Regional Hospital (Nurse Carlos Vega, 512-555-0147) with acute ischemic stroke, expressive aphasia, " +
      "and longstanding Alzheimer's disease.",
  },
  {
    id: "synth-oncology",
    label: "Synthetic Oncology & GI Note",
    text:
      "Consult Note (synthetic): Marcus Chen (age 41, ID CT-99182) evaluated on 06/04/2026 at Northgate Medical Center " +
      "by Dr. Priya Nair (412-555-0194). History of Crohn's disease, primary sclerosing cholangitis, and newly biopsied " +
      "cholangiocarcinoma with mild anemia.",
  },
  {
    id: "synth-pulm",
    label: "Synthetic Pediatric Pulmonology",
    text:
      "Outpatient Note (synthetic): Clara Ortiz (age 14, DOB 09/14/2012) seen by Dr. David Patel at Mercy General Hospital " +
      "on 05/19/2026 for cystic fibrosis exacerbation, chronic sinusitis, and allergic bronchopulmonary aspergillosis.",
  },
]);
