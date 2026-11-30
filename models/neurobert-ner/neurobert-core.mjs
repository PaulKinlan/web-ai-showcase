// Pure domain core for NeuroBERT-NER (boltuix/NeuroBERT-NER -> onnx-community/NeuroBERT-NER-ONNX).
// Browser-free, network-free, zero external dependencies.
//
// Verified HF metadata (onnx-community/NeuroBERT-NER-ONNX + boltuix/NeuroBERT-NER):
//   - Architecture: BertForTokenClassification (2 layers, 4 heads, hidden_size 256, intermediate 1024)
//   - Tokenizer:    Uncased BertTokenizer WordPiece (vocab_size 30522, do_lower_case: true, max 512)
//   - Labels:       37 BIO tags across 18 OntoNotes entity classes (0..17 B-*, 18..35 I-*, 36 O)
//   - Quantization: q8 CPU WASM (10,374,043 B = 10.37 MB decimal, rounded catalog sizeMB 10.4)
//   - License:      Apache-2.0
//   - Multi-model:  Paired with built Stage 2 ms-marco-reranker (Xenova/ms-marco-MiniLM-L-6-v2)

export const SLUG = "neurobert-ner";
export const NAME = "NeuroBERT-NER";
export const UPSTREAM_MODEL_ID = "boltuix/NeuroBERT-NER";
export const ONNX_MODEL_ID = "onnx-community/NeuroBERT-NER-ONNX";
export const TASK = "token-classification";
export const MODALITY = "text";
export const DEVICE = "wasm";
export const DTYPE = "q8";
export const SIZE_MB = 10.4;
export const VERIFIED_BYTES = 10374043;
export const VERIFIED_SIZE_MB = 10.37;
export const LICENSE = "apache-2.0";
export const RUNTIME = "transformers.js";
export const BASE_MODEL = "boltuix/NeuroBERT-Mini";
export const DATASET = "boltuix/conll2025-ner";

export const STAGE2_SLUG = "ms-marco-reranker";
export const STAGE2_NAME = "MS MARCO MiniLM Reranker";
export const STAGE2_MODEL_ID = "Xenova/ms-marco-MiniLM-L-6-v2";
export const STAGE2_TASK = "text-classification";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 23.9;
export const STAGE2_VERIFIED_BYTES = 23857086;
export const STAGE2_LICENSE = "apache-2.0";
export const COMBINED_MULTI_SIZE_MB = 34.3;

export const ARCHITECTURE_SPEC = Object.freeze({
  modelClass: "BertForTokenClassification",
  modelType: "bert",
  numHiddenLayers: 2,
  numAttentionHeads: 4,
  hiddenSize: 256,
  intermediateSize: 1024,
  vocabSize: 30522,
  maxPositionEmbeddings: 512,
  doLowerCase: true,
  numLabels: 37,
  numEntityClasses: 18,
  approxParams: "~11M",
  specialTokens: Object.freeze({
    pad: { token: "[PAD]", id: 0 },
    unk: { token: "[UNK]", id: 100 },
    cls: { token: "[CLS]", id: 101 },
    sep: { token: "[SEP]", id: 102 },
    mask: { token: "[MASK]", id: 103 },
  }),
});

export const ENTITY_GROUP_META = Object.freeze({
  actors: {
    id: "actors",
    label: "Actors & Groups",
    description: "People, organizations, nationalities, and political or religious groups.",
  },
  places: {
    id: "places",
    label: "Places & Facilities",
    description:
      "Geopolitical entities, natural landmarks, and physical buildings or transit hubs.",
  },
  values: {
    id: "values",
    label: "Amounts & Numbers",
    description: "Currency figures, percentages, quantities, cardinals, and ordinals.",
  },
  temporal: {
    id: "temporal",
    label: "Dates, Times & Events",
    description: "Calendar dates, clock times, durations, and named events.",
  },
  artifacts: {
    id: "artifacts",
    label: "Laws, Products & Works",
    description: "Statutes, commercial products, creative works, and human languages.",
  },
});

export const ONTONOTES_CLASSES = Object.freeze([
  { id: "PERSON", group: "actors", label: "Person", example: "Dr. Elena Vance" },
  { id: "ORG", group: "actors", label: "Organization", example: "Acme Robotics" },
  { id: "NORP", group: "actors", label: "Nationality / Group", example: "Swiss, European" },
  { id: "GPE", group: "places", label: "Geopolitical Entity", example: "Zurich, Japan" },
  { id: "LOC", group: "places", label: "Location", example: "Alps, Pacific Ocean" },
  { id: "FAC", group: "places", label: "Facility", example: "Zurich Airport" },
  { id: "MONEY", group: "values", label: "Money", example: "$2.4 million" },
  { id: "PERCENT", group: "values", label: "Percent", example: "14.5%" },
  { id: "QUANTITY", group: "values", label: "Quantity", example: "450 kilometers" },
  { id: "CARDINAL", group: "values", label: "Cardinal", example: "three, 120" },
  { id: "ORDINAL", group: "values", label: "Ordinal", example: "first, 3rd" },
  { id: "DATE", group: "temporal", label: "Date", example: "March 14, 2026" },
  { id: "TIME", group: "temporal", label: "Time", example: "9:30 AM" },
  { id: "EVENT", group: "temporal", label: "Event", example: "World Expo" },
  { id: "LAW", group: "artifacts", label: "Law / Statute", example: "Swiss Federal Law" },
  { id: "PRODUCT", group: "artifacts", label: "Product", example: "Atlas-4 Rover" },
  { id: "WORK_OF_ART", group: "artifacts", label: "Work of Art", example: "The Starry Night" },
  { id: "LANGUAGE", group: "artifacts", label: "Language", example: "English, German" },
]);

export const CLASS_BY_ID = Object.freeze(
  Object.fromEntries(ONTONOTES_CLASSES.map((c) => [c.id, c])),
);

// Exact id2label map from onnx-community/NeuroBERT-NER-ONNX config.json (37 labels: 0..36).
export const ID2LABEL = Object.freeze({
  0: "B-CARDINAL",
  1: "B-DATE",
  2: "B-EVENT",
  3: "B-FAC",
  4: "B-GPE",
  5: "B-LANGUAGE",
  6: "B-LAW",
  7: "B-LOC",
  8: "B-MONEY",
  9: "B-NORP",
  10: "B-ORDINAL",
  11: "B-ORG",
  12: "B-PERCENT",
  13: "B-PERSON",
  14: "B-PRODUCT",
  15: "B-QUANTITY",
  16: "B-TIME",
  17: "B-WORK_OF_ART",
  18: "I-CARDINAL",
  19: "I-DATE",
  20: "I-EVENT",
  21: "I-FAC",
  22: "I-GPE",
  23: "I-LANGUAGE",
  24: "I-LAW",
  25: "I-LOC",
  26: "I-MONEY",
  27: "I-NORP",
  28: "I-ORDINAL",
  29: "I-ORG",
  30: "I-PERCENT",
  31: "I-PERSON",
  32: "I-PRODUCT",
  33: "I-QUANTITY",
  34: "I-TIME",
  35: "I-WORK_OF_ART",
  36: "O",
});

export function clamp(n, lo, hi) {
  if (!Number.isFinite(n)) return lo;
  return n < lo ? lo : n > hi ? hi : n;
}

/** Parse a BIO tag string (e.g. "B-PERSON", "I-ORG", "O") into prefix + OntoNotes type. */
export function parseBioTag(tag) {
  const raw = String(tag ?? "O").trim();
  if (!raw || raw === "O") {
    return { raw: "O", prefix: "O", type: null };
  }
  const dash = raw.indexOf("-");
  if (dash === 1 && (raw[0] === "B" || raw[0] === "I")) {
    return { raw, prefix: raw[0], type: raw.slice(2) };
  }
  return { raw, prefix: "B", type: raw };
}

/** Look up the semantic visual group for an OntoNotes entity class. */
export function getEntityGroup(type) {
  return CLASS_BY_ID[type]?.group || "actors";
}

function stripCombiningDiacritics(str) {
  return str.normalize("NFD").replace(/[\u0300-\u036f]/g, "");
}

/**
 * Build a lowercased, accent-stripped search view of `text` with a 1:1 mapping from each
 * normalized character position back to the original UTF-16 code-unit index in `text`.
 */
function buildSearchIndex(text) {
  const chars = [];
  const origOffsets = [];
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    const folded = stripCombiningDiacritics(ch).toLowerCase();
    for (let j = 0; j < folded.length; j++) {
      chars.push(folded[j]);
      origOffsets.push(i);
    }
  }
  return {
    folded: chars.join(""),
    origOffsets,
    origLength: text.length,
  };
}

/**
 * Align Transformers.js WordPiece token outputs sequentially to character offsets [start, end)
 * in the original input text. Handles `##` continuations, uncased folding, and null start/end.
 */
export function alignTokensToText(text, rawTokens) {
  const source = String(text ?? "");
  const list = Array.isArray(rawTokens) ? rawTokens : [];
  const { folded, origOffsets, origLength } = buildSearchIndex(source);
  let cursor = 0;
  let prevIndex = -2;
  let prevAlignedEnd = 0;

  return list.map((item, pos) => {
    const rawWord = String(item?.word ?? "");
    const isSubword = rawWord.startsWith("##");
    const piece = isSubword ? rawWord.slice(2) : rawWord;
    const score = Number(item?.score);
    const tokenIndex = Number.isFinite(Number(item?.index)) ? Number(item.index) : pos + 1;
    const tagInfo = parseBioTag(item?.entity ?? item?.entity_group ?? "O");

    let start = Number.isFinite(item?.start) && item.start !== null ? Number(item.start) : null;
    let end = Number.isFinite(item?.end) && item.end !== null ? Number(item.end) : null;

    if (start === null || end === null || end <= start || end > origLength) {
      const needle = stripCombiningDiacritics(piece).toLowerCase();
      if (needle && needle !== "[unk]" && needle !== "[cls]" && needle !== "[sep]") {
        let hit = -1;
        if (!isSubword && /^[a-z0-9]/.test(needle)) {
          // Look ahead across contiguous ## subword pieces so "ac"+"##me" matches "Acme", not "contr[ac]t".
          let fullWord = needle;
          let expectedIdx = tokenIndex + 1;
          for (let k = pos + 1; k < list.length; k++) {
            const nxt = list[k];
            const nxtWord = String(nxt?.word ?? "");
            const nxtIdx = Number.isFinite(Number(nxt?.index)) ? Number(nxt.index) : k + 1;
            if (!nxtWord.startsWith("##") || nxtIdx !== expectedIdx) break;
            fullWord += stripCombiningDiacritics(nxtWord.slice(2)).toLowerCase();
            expectedIdx += 1;
          }
          const findAtBoundary = (target, requireEndBoundary) => {
            let from = cursor;
            while (from < folded.length) {
              const idx = folded.indexOf(target, from);
              if (idx === -1) return -1;
              const startOk = idx === 0 || !/[a-z0-9]/.test(folded[idx - 1]);
              const afterIdx = idx + target.length;
              const endOk = !requireEndBoundary || afterIdx >= folded.length ||
                !/[a-z0-9]/.test(folded[afterIdx]);
              if (startOk && endOk) return idx;
              from = idx + 1;
            }
            return -1;
          };
          hit = findAtBoundary(fullWord, true);
          if (hit === -1) hit = findAtBoundary(fullWord, false);
          if (hit === -1 && fullWord !== needle) hit = findAtBoundary(needle, false);
          if (hit === -1) hit = folded.indexOf(needle, cursor);
        } else {
          hit = folded.indexOf(needle, cursor);
        }
        if (hit !== -1) {
          const origStart = origOffsets[hit];
          const lastNormIdx = hit + needle.length - 1;
          let origEnd = origOffsets[lastNormIdx] + 1;
          // Extend across trailing combining diacritics belonging to the last character.
          while (
            origEnd < origLength &&
            /[\u0300-\u036f]/.test(source[origEnd].normalize("NFD"))
          ) {
            origEnd += 1;
          }
          start = origStart;
          end = origEnd;
          cursor = hit + needle.length;
        }
      }
    } else {
      // Sync folded cursor forward when real offsets were provided.
      while (cursor < origOffsets.length && origOffsets[cursor] < end) {
        cursor += 1;
      }
    }

    if (start !== null && end !== null) {
      prevAlignedEnd = end;
    }
    prevIndex = tokenIndex;

    return {
      pos,
      index: tokenIndex,
      word: rawWord,
      piece,
      isSubword,
      entity: tagInfo.raw,
      prefix: tagInfo.prefix,
      type: tagInfo.type,
      score: Number.isFinite(score) ? score : NaN,
      start,
      end,
      surface: start !== null && end !== null ? source.slice(start, end) : piece,
    };
  });
}

function aggregateScores(scores, strategy) {
  const valid = scores.filter((s) => Number.isFinite(s));
  if (!valid.length) return 0;
  if (strategy === "first") return valid[0];
  if (strategy === "min") return Math.min(...valid);
  if (strategy === "max") return Math.max(...valid);
  return valid.reduce((a, b) => a + b, 0) / valid.length;
}

function reconstructSpanText(source, tokens) {
  const firstStart = tokens.find((t) => t.start !== null)?.start ?? null;
  let lastEnd = null;
  for (let i = tokens.length - 1; i >= 0; i--) {
    if (tokens[i].end !== null) {
      lastEnd = tokens[i].end;
      break;
    }
  }
  if (firstStart !== null && lastEnd !== null && lastEnd > firstStart) {
    return {
      text: source.slice(firstStart, lastEnd),
      start: firstStart,
      end: lastEnd,
    };
  }
  // Fallback when alignment offsets are unavailable (e.g. synthetic token fixtures without full text).
  let out = "";
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (i === 0) {
      out += t.piece;
    } else if (
      t.isSubword || /^[.,;:!?%)\]]$/.test(t.piece) || /^[\-$£€(]$/.test(tokens[i - 1].piece)
    ) {
      out += t.piece;
    } else {
      out += " " + t.piece;
    }
  }
  return { text: out.trim(), start: firstStart, end: lastEnd };
}

/**
 * Deterministic JS BIO + WordPiece `##` subword merger for NeuroBERT-NER.
 *
 * Transformers.js token-classification emits subword-level BIO items even when
 * aggregation_strategy is supplied. This pure function reconstructs clean entity spans,
 * aligns exact character offsets in the source text, and supports 0 ms client-side
 * threshold, aggregation, merge-mode, and orphan-I experimentation.
 */
export function mergeBioSubwords(text, rawTokens, options = {}) {
  const source = String(text ?? "");
  const threshold = clamp(Number(options.threshold ?? 0), 0, 1);
  const aggregation = options.aggregation || "mean";
  const mode = options.mode || "bio-merged";
  const promoteOrphanI = options.promoteOrphanI !== false;
  const allowedTypes = options.allowedTypes ? new Set(Array.from(options.allowedTypes)) : null;

  const aligned = alignTokensToText(source, rawTokens);
  let nanCount = 0;
  for (const tok of aligned) {
    if (!Number.isFinite(tok.score)) nanCount += 1;
  }

  const nonOTokens = aligned.filter((t) => t.prefix !== "O" && t.type);
  const groups = [];

  if (mode === "raw-subwords") {
    for (const tok of nonOTokens) {
      if (!promoteOrphanI && tok.prefix === "I") continue;
      groups.push({
        type: tok.type,
        orphanI: tok.prefix === "I",
        tokens: [tok],
      });
    }
  } else if (mode === "subword-glued") {
    for (const tok of nonOTokens) {
      const prev = groups[groups.length - 1];
      const prevTok = prev ? prev.tokens[prev.tokens.length - 1] : null;
      const adjacentSubword = prevTok && tok.isSubword && tok.index === prevTok.index + 1;
      if (adjacentSubword) {
        prev.tokens.push(tok);
      } else {
        if (!promoteOrphanI && tok.prefix === "I") continue;
        groups.push({
          type: tok.type,
          orphanI: tok.prefix === "I",
          tokens: [tok],
        });
      }
    }
  } else {
    // Default "bio-merged": glue adjacent `##` subwords AND merge contiguous B-X + I-X chains.
    for (const tok of nonOTokens) {
      const prev = groups[groups.length - 1];
      const prevTok = prev ? prev.tokens[prev.tokens.length - 1] : null;
      const isAdjacent = prevTok !== null && tok.index === prevTok.index + 1;

      if (prev && isAdjacent && tok.isSubword) {
        // Adjacent WordPiece continuation (e.g. "ac" + "##me", "202" + "##6"): glue to active entity.
        prev.tokens.push(tok);
      } else if (prev && isAdjacent && tok.prefix === "I" && tok.type === prev.type) {
        // Standard BIO continuation of the same OntoNotes class.
        prev.tokens.push(tok);
      } else if (tok.prefix === "I") {
        if (!promoteOrphanI) continue;
        groups.push({
          type: tok.type,
          orphanI: true,
          tokens: [tok],
        });
      } else {
        groups.push({
          type: tok.type,
          orphanI: false,
          tokens: [tok],
        });
      }
    }
  }

  const allSpans = groups.map((g, idx) => {
    const scores = g.tokens.map((t) => t.score).filter((s) => Number.isFinite(s));
    const score = aggregateScores(scores, aggregation);
    const minScore = scores.length ? Math.min(...scores) : 0;
    const maxScore = scores.length ? Math.max(...scores) : 0;
    const subwordCount = g.tokens.filter((t) => t.isSubword).length;
    const reconstructed = reconstructSpanText(source, g.tokens);

    return {
      id: `span-${idx + 1}`,
      type: g.type,
      group: getEntityGroup(g.type),
      text: reconstructed.text,
      normalizedText: reconstructed.text.toLowerCase().replace(/\s+/g, " ").trim(),
      start: reconstructed.start,
      end: reconstructed.end,
      score: Number(score.toFixed(4)),
      minScore: Number(minScore.toFixed(4)),
      maxScore: Number(maxScore.toFixed(4)),
      tokenCount: g.tokens.length,
      subwordCount,
      hasSubwordSplit: subwordCount > 0,
      orphanI: g.orphanI,
      tokens: g.tokens,
    };
  });

  const spans = allSpans.filter((s) => {
    if (s.score < threshold) return false;
    if (allowedTypes && !allowedTypes.has(s.type)) return false;
    return true;
  });

  const classCounts = {};
  let scoreSum = 0;
  let subwordSplits = 0;
  let orphanICount = 0;

  for (const s of spans) {
    classCounts[s.type] = (classCounts[s.type] || 0) + 1;
    scoreSum += s.score;
    if (s.hasSubwordSplit) subwordSplits += 1;
    if (s.orphanI) orphanICount += 1;
  }

  return {
    spans,
    unfilteredSpanCount: allSpans.length,
    tokens: aligned,
    nonOTokens,
    stats: {
      rawTokenCount: aligned.length,
      rawNonOTokens: nonOTokens.length,
      mergedSpans: spans.length,
      subwordSplits,
      rawSubwordPieces: nonOTokens.filter((t) => t.isSubword).length,
      orphanICount,
      uniqueClasses: Object.keys(classCounts).length,
      classCounts,
      meanConfidence: spans.length ? Number((scoreSum / spans.length).toFixed(4)) : 0,
      nanCount,
    },
  };
}

/**
 * Split source text into clean, non-overlapping text and entity segments for safe DOM rendering.
 */
export function buildAnnotatedSegments(text, spans) {
  const source = String(text ?? "");
  if (!source) return [];
  const positioned = (Array.isArray(spans) ? spans : [])
    .filter((s) =>
      s.start !== null && s.end !== null && s.end > s.start && s.start >= 0 &&
      s.end <= source.length
    )
    .sort((a, b) => a.start - b.start || b.end - a.end);

  const segments = [];
  let cursor = 0;

  for (const span of positioned) {
    if (span.start < cursor) continue; // Guard against any overlapping span
    if (span.start > cursor) {
      segments.push({
        kind: "text",
        text: source.slice(cursor, span.start),
        start: cursor,
        end: span.start,
      });
    }
    segments.push({
      kind: "entity",
      span,
      text: source.slice(span.start, span.end),
      start: span.start,
      end: span.end,
    });
    cursor = span.end;
  }

  if (cursor < source.length) {
    segments.push({
      kind: "text",
      text: source.slice(cursor),
      start: cursor,
      end: source.length,
    });
  }

  return segments;
}

/** Compute sorted per-class distribution across detected (or all 18) OntoNotes classes. */
export function computeClassDistribution(spans, { includeZero = false } = {}) {
  const list = Array.isArray(spans) ? spans : [];
  const total = list.length;
  const buckets = new Map();

  if (includeZero) {
    for (const c of ONTONOTES_CLASSES) {
      buckets.set(c.id, { type: c.id, group: c.group, label: c.label, count: 0, scoreSum: 0 });
    }
  }

  for (const s of list) {
    if (!buckets.has(s.type)) {
      const meta = CLASS_BY_ID[s.type] || { group: "actors", label: s.type };
      buckets.set(s.type, {
        type: s.type,
        group: meta.group,
        label: meta.label,
        count: 0,
        scoreSum: 0,
      });
    }
    const b = buckets.get(s.type);
    b.count += 1;
    b.scoreSum += Number.isFinite(s.score) ? s.score : 0;
  }

  return [...buckets.values()]
    .map((b) => ({
      type: b.type,
      group: b.group,
      label: b.label,
      count: b.count,
      sharePct: total > 0 ? Number(((b.count / total) * 100).toFixed(1)) : 0,
      meanScore: b.count > 0 ? Number((b.scoreSum / b.count).toFixed(4)) : 0,
    }))
    .sort((a, b) => b.count - a.count || a.type.localeCompare(b.type));
}

// ── Adversarial Perturbations & Robustness Diff (Wild Route) ─────────────────

export const PERTURBATION_MODES = Object.freeze([
  {
    id: "lowercase",
    label: "Lowercase All (Uncased Check)",
    description:
      "Converts all characters to lowercase. Because NeuroBERT-NER uses do_lower_case: true, predictions stay identical — exposing casing insensitivity.",
  },
  {
    id: "strip-punct",
    label: "Strip Punctuation & Currency Symbols",
    description:
      "Drops periods, commas, dollar signs, and hyphens to test structural boundary cues.",
  },
  {
    id: "noisy-asr",
    label: "Noisy Unpunctuated ASR Transcript",
    description:
      "Simulates raw speech-to-text: lowercase, no punctuation, spoken fillers ('uh', 'um'), and stripped symbols.",
  },
  {
    id: "hyphen-url",
    label: "Hyphenate & Wrap in URLs / Handles",
    description:
      "Joins adjacent title-cased tokens with hyphens and injects URL/email wrappers that force WordPiece ## splits.",
  },
  {
    id: "typo-split",
    label: "OCR / Subword Typo Injection",
    description:
      "Inserts subtle character splits into proper nouns to trigger WordPiece ## fragmentation and BIO tag flips.",
  },
]);

export function applyTextPerturbation(text, mode) {
  const src = String(text ?? "");
  if (mode === "lowercase") {
    return src.toLowerCase();
  }
  if (mode === "strip-punct") {
    return src
      .replace(/[$€£¥%.,;:!?()"']/g, " ")
      .replace(/-/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }
  if (mode === "noisy-asr") {
    const cleaned = src
      .replace(/\$(\d+(?:\.\d+)?)\s*million/gi, "$1 million dollars")
      .replace(/[$€£¥.,;:!?()"'-]/g, " ")
      .toLowerCase()
      .replace(/\s+/g, " ")
      .trim();
    const words = cleaned.split(" ").filter(Boolean);
    if (words.length >= 6) {
      words.splice(0, 0, "uh");
      words.splice(Math.floor(words.length / 2), 0, "um");
    }
    return words.join(" ");
  }
  if (mode === "hyphen-url") {
    const hyphenated = src.replace(/\b([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})\b/g, "$1-$2");
    return `${hyphenated} Ref: https://docs.acme-robotics.ch/v2/zurich-2026 (contact: elena.vance@acme-robotics.ch)`;
  }
  if (mode === "typo-split") {
    return src
      .replace(/\bZurich\b/g, "Zuri ch")
      .replace(/\bRobotics\b/g, "Rob0tics")
      .replace(/\bElena\b/g, "Elenaa")
      .replace(/\bMicrosoft\b/g, "Micro-s0ft")
      .replace(/\bSeattle\b/g, "Seattl3")
      .replace(/\bMarch\b/g, "Mrch");
  }
  return src;
}

/**
 * Compare baseline vs perturbed merged spans to compute retention F1, type flips,
 * and dropped/added spans for the Wild tokenization stress lab.
 */
export function computeSpanOverlapMetrics(baselineSpans, perturbedSpans) {
  const base = Array.isArray(baselineSpans) ? baselineSpans : [];
  const pert = Array.isArray(perturbedSpans) ? perturbedSpans : [];

  const normKey = (s) => `${s.type}::${s.normalizedText}`;
  const textOnly = (s) => s.normalizedText;

  const pertCounts = new Map();
  for (const s of pert) {
    const k = normKey(s);
    pertCounts.set(k, (pertCounts.get(k) || 0) + 1);
  }

  let exactMatches = 0;
  const remainingBase = [];
  const pertUsed = new Map();

  for (const s of base) {
    const k = normKey(s);
    const used = pertUsed.get(k) || 0;
    const avail = pertCounts.get(k) || 0;
    if (used < avail) {
      exactMatches += 1;
      pertUsed.set(k, used + 1);
    } else {
      remainingBase.push(s);
    }
  }

  const remainingPert = [];
  const pertSkip = new Map(pertUsed);
  for (const s of pert) {
    const k = normKey(s);
    const left = pertSkip.get(k) || 0;
    if (left > 0) {
      pertSkip.set(k, left - 1);
    } else {
      remainingPert.push(s);
    }
  }

  // Identify same-text type flips among unmatched spans.
  const flips = [];
  const dropped = [];
  const consumedPertIdx = new Set();

  for (const b of remainingBase) {
    const bTxt = textOnly(b);
    const matchIdx = remainingPert.findIndex(
      (p, idx) =>
        !consumedPertIdx.has(idx) &&
        (textOnly(p) === bTxt || textOnly(p).includes(bTxt) || bTxt.includes(textOnly(p))),
    );
    if (matchIdx !== -1) {
      consumedPertIdx.add(matchIdx);
      const p = remainingPert[matchIdx];
      flips.push({
        baseText: b.text,
        baseType: b.type,
        baseScore: b.score,
        pertText: p.text,
        pertType: p.type,
        pertScore: p.score,
        kind: b.type !== p.type ? "type-flip" : "boundary-shift",
      });
    } else {
      dropped.push(b);
    }
  }

  const added = remainingPert.filter((_, idx) => !consumedPertIdx.has(idx));
  const precision = pert.length ? exactMatches / pert.length : base.length === 0 ? 1 : 0;
  const recall = base.length ? exactMatches / base.length : pert.length === 0 ? 1 : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return {
    exactMatches,
    baseCount: base.length,
    pertCount: pert.length,
    precisionPct: Number((precision * 100).toFixed(1)),
    recallPct: Number((recall * 100).toFixed(1)),
    f1Pct: Number((f1 * 100).toFixed(1)),
    flips,
    dropped,
    added,
  };
}

// ── Batch Parsing & OWASP Formula-Safe Exporters (Practical + Multi-model) ──

/** RFC 4180 compliant CSV parser handling quoted fields, embedded commas, and escaped quotes. */
export function parseRfc4180Csv(text) {
  const input = String(text ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (inQuotes) {
      if (ch === '"') {
        if (input[i + 1] === '"') {
          field += '"';
          i += 1;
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
      if (ch === "\r" && input[i + 1] === "\n") i += 1;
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
 * Parse batch documents from line-delimited text, RFC 4180 CSV, JSON array, or JSONL.
 * Caps at `maxItems` (default 100) to keep browser queues predictable and responsive.
 */
export function parseBatchInput(
  rawText,
  format = "lines",
  { csvColIndex = null, maxItems = 100 } = {},
) {
  const text = String(rawText ?? "").trim();
  if (!text) return { records: [], columns: [], selectedCol: 0 };

  if (format === "csv") {
    const rows = parseRfc4180Csv(text);
    if (rows.length < 2) return { records: [], columns: rows[0] || [], selectedCol: 0 };
    const headers = rows[0].map((h, i) => h.trim() || `col_${i + 1}`);
    const body = rows.slice(1);
    let col = Number.isInteger(csvColIndex) && csvColIndex >= 0 && csvColIndex < headers.length
      ? csvColIndex
      : -1;
    if (col === -1) {
      // Auto-select the column with the longest mean text length.
      let bestLen = -1;
      for (let c = 0; c < headers.length; c++) {
        const meanLen = body.reduce((acc, r) => acc + String(r[c] ?? "").trim().length, 0) /
          body.length;
        if (meanLen > bestLen) {
          bestLen = meanLen;
          col = c;
        }
      }
      if (col < 0) col = 0;
    }
    const records = body
      .map((r, idx) => ({
        id: String(r[0] && col !== 0 ? r[0].trim() : `row-${idx + 1}`),
        text: String(r[col] ?? "").trim(),
      }))
      .filter((r) => r.text.length > 0)
      .slice(0, maxItems);
    return { records, columns: headers, selectedCol: col };
  }

  if (format === "jsonl" || format === "json") {
    const records = [];
    if (text.startsWith("[")) {
      const parsed = JSON.parse(text);
      if (Array.isArray(parsed)) {
        for (let i = 0; i < parsed.length && records.length < maxItems; i++) {
          const item = parsed[i];
          if (typeof item === "string" && item.trim()) {
            records.push({ id: `doc-${i + 1}`, text: item.trim() });
          } else if (item && typeof item === "object") {
            const body = String(item.text ?? item.message ?? item.line ?? item.content ?? "")
              .trim();
            if (body) records.push({ id: String(item.id ?? `doc-${i + 1}`), text: body });
          }
        }
      }
      return { records, columns: [], selectedCol: 0 };
    }
    const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    for (let i = 0; i < lines.length && records.length < maxItems; i++) {
      const parsed = JSON.parse(lines[i]);
      const body = typeof parsed === "string"
        ? parsed.trim()
        : String(parsed?.text ?? parsed?.message ?? parsed?.line ?? parsed?.content ?? "").trim();
      if (body) {
        records.push({
          id: typeof parsed === "object" && parsed?.id ? String(parsed.id) : `doc-${i + 1}`,
          text: body,
        });
      }
    }
    return { records, columns: [], selectedCol: 0 };
  }

  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const records = lines.slice(0, maxItems).map((line, i) => ({
    id: `doc-${i + 1}`,
    text: line,
  }));
  return { records, columns: [], selectedCol: 0 };
}

/**
 * OWASP spreadsheet formula-injection safe CSV cell escaping.
 * Neutralizes cells starting with =, +, -, @, tab, or CR (even after leading spaces).
 */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^\s*[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Format extracted entity ledger rows as OWASP formula-safe CSV. */
export function formatEntitiesCsv(records) {
  const header = [
    "doc_id",
    "entity_type",
    "entity_group",
    "entity_text",
    "score",
    "token_count",
    "subword_split",
    "char_start",
    "char_end",
    "infer_ms",
    "source_text",
  ];
  const lines = [header.join(",")];
  for (const rec of Array.isArray(records) ? records : []) {
    const spans = Array.isArray(rec.spans) ? rec.spans : [];
    if (!spans.length) {
      lines.push(
        [
          rec.id,
          "NONE",
          "none",
          "",
          "",
          0,
          false,
          "",
          "",
          rec.inferMs ?? "",
          rec.text,
        ].map(escapeCsvCell).join(","),
      );
      continue;
    }
    for (const s of spans) {
      lines.push(
        [
          rec.id,
          s.type,
          s.group,
          s.text,
          s.score.toFixed(4),
          s.tokenCount,
          s.hasSubwordSplit,
          s.start ?? "",
          s.end ?? "",
          rec.inferMs ?? "",
          rec.text,
        ].map(escapeCsvCell).join(","),
      );
    }
  }
  return lines.join("\n") + "\n";
}

/** Format batch entity extraction output as newline-delimited JSONL (one JSON record per line). */
export function formatEntitiesJsonl(records) {
  const rows = Array.isArray(records) ? records : [];
  return rows
    .map((rec) =>
      JSON.stringify({
        id: rec.id,
        text: rec.text,
        inferMs: rec.inferMs ?? null,
        nanCount: rec.nanCount ?? 0,
        entityCount: Array.isArray(rec.spans) ? rec.spans.length : 0,
        entities: (Array.isArray(rec.spans) ? rec.spans : []).map((s) => ({
          type: s.type,
          group: s.group,
          text: s.text,
          score: s.score,
          start: s.start,
          end: s.end,
          tokenCount: s.tokenCount,
          hasSubwordSplit: s.hasSubwordSplit,
        })),
        upstreamRepo: UPSTREAM_MODEL_ID,
        onnxRepo: ONNX_MODEL_ID,
        dtype: DTYPE,
      })
    )
    .join("\n") + (rows.length ? "\n" : "");
}

// ── Multi-Model Combining & Ranking (Stage 1 NeuroBERT-NER -> Stage 2 MS MARCO) ──

/**
 * Combine Stage 1 NeuroBERT-NER extracted entities with Stage 2 MS MARCO MiniLM
 * cross-encoder logits + lexical overlap to produce an entity-grounded reranking table.
 */
export function rankEntityGroundedPassages(querySpans, passageEntries, rerankResults = null) {
  const qSpans = Array.isArray(querySpans) ? querySpans : [];
  const qTexts = new Set(qSpans.map((s) => s.normalizedText).filter(Boolean));
  const qTypes = new Set(qSpans.map((s) => s.type).filter(Boolean));

  const rerankByIdx = new Map();
  if (Array.isArray(rerankResults)) {
    rerankResults.forEach((r, rankIdx) => {
      rerankByIdx.set(r.idx, { ...r, rerankRank: rankIdx + 1 });
    });
  }

  const enriched = (Array.isArray(passageEntries) ? passageEntries : []).map((entry, idx) => {
    const spans = Array.isArray(entry.spans) ? entry.spans : [];
    const matchedEntities = spans.filter((s) => qTexts.has(s.normalizedText));
    const matchedTypes = [...new Set(spans.map((s) => s.type).filter((t) => qTypes.has(t)))];
    const rr = rerankByIdx.get(idx) || null;
    return {
      idx,
      passage: entry.passage,
      spans,
      entityCount: spans.length,
      entityTypes: [...new Set(spans.map((s) => s.type))],
      matchedEntities: matchedEntities.map((s) => `${s.type}:${s.text}`),
      matchedEntityCount: matchedEntities.length,
      matchedTypeCount: matchedTypes.length,
      logit: rr ? Number(rr.logit) : null,
      prob: rr ? Number(rr.prob) : null,
      lexical: rr ? Number(rr.lexical) : null,
      rerankRank: rr ? rr.rerankRank : null,
    };
  });

  // Compute naive lexical rank and entity-density rank for honest contrast.
  const byLex = [...enriched]
    .sort((a, b) => (b.lexical ?? -1) - (a.lexical ?? -1) || (b.logit ?? -999) - (a.logit ?? -999));
  byLex.forEach((item, i) => {
    item.lexicalRank = item.lexical !== null ? i + 1 : null;
  });

  const sorted = [...enriched].sort((a, b) => {
    if (a.logit !== null && b.logit !== null) return b.logit - a.logit;
    if (a.logit !== null) return -1;
    if (b.logit !== null) return 1;
    return b.matchedEntityCount - a.matchedEntityCount || b.entityCount - a.entityCount;
  });

  sorted.forEach((item, i) => {
    item.finalRank = i + 1;
    item.lexicalShift = item.lexicalRank !== null ? item.lexicalRank - item.finalRank : null;
  });

  return sorted;
}

export function formatMultiModelCsv(query, rows) {
  const header = [
    "final_rank",
    "lexical_rank",
    "ms_marco_logit",
    "ms_marco_sigmoid",
    "lexical_overlap",
    "entity_count",
    "matched_query_entities",
    "extracted_entities",
    "query",
    "passage",
  ];
  const lines = [header.join(",")];
  for (const r of Array.isArray(rows) ? rows : []) {
    lines.push(
      [
        r.finalRank ?? "",
        r.lexicalRank ?? "",
        r.logit !== null ? r.logit.toFixed(4) : "",
        r.prob !== null ? r.prob.toFixed(4) : "",
        r.lexical !== null ? r.lexical.toFixed(4) : "",
        r.entityCount,
        r.matchedEntities.join("; "),
        r.spans.map((s) => `${s.type}:${s.text}`).join("; "),
        query,
        r.passage,
      ].map(escapeCsvCell).join(","),
    );
  }
  return lines.join("\n") + "\n";
}

// ── Curated Presets & Starter Corpora ────────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "contract-zurich",
    label: "Zurich Contract",
    text:
      "Dr. Elena Vance signed a $2.4 million contract with Acme Robotics in Zurich on March 14, 2026 under Swiss Federal Law.",
  },
  {
    id: "seattle-tech",
    label: "Seattle Summit",
    text:
      "Barack Obama visited Microsoft headquarters in Seattle on January 15, 2025 at 9:30 AM before speaking at the Pacific Climate Summit.",
  },
  {
    id: "transit-quantity",
    label: "Alpine Rail",
    text:
      "The first high-speed train crossed 57 kilometers through the Gotthard Base Tunnel in the Swiss Alps, cutting travel time by 35% between Zurich and Milan.",
  },
  {
    id: "arts-language",
    label: "Museum & Arts",
    text:
      "Japanese curator Kenji Sato translated The Tale of Genji into English and French for the third annual Tokyo Design Week at Mori Art Museum.",
  },
  {
    id: "earnings-brief",
    label: "Q4 Earnings",
    text:
      "Northstar Semiconductor reported $18.6 billion in quarterly revenue on February 4, 2026, beating European analyst targets by 6.2% across twelve factories in Taiwan and Oregon.",
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "subword-splits",
    label: "WordPiece ## Splits",
    note:
      "Shows how 'Acme' splits into 'ac' + '##me' and '2026' splits into '202' + '##6' before client-side BIO merging.",
    text:
      "Dr. Elena Vance signed a $2.4 million contract with Acme Robotics in Zurich on March 14, 2026 under Swiss Federal Law.",
  },
  {
    id: "eighteen-classes",
    label: "Broad OntoNotes Coverage",
    note:
      "Packs people, organizations, money, percentages, quantities, dates, times, ordinals, facilities, languages, and laws into one passage.",
    text:
      "On October 3, 2025 at 8:15 AM, British engineer Priya Nair led the second EuroRail test from St. Pancras Station to Paris covering 495 kilometers at 98.4% efficiency under the European Rail Directive, publishing reports in English and German after a $12 million grant.",
  },
  {
    id: "rare-compounds",
    label: "Rare Biotech & Numerals",
    note:
      "Rare terms like 'BioNTech', 'Moderna', and multi-token currency phrases stress WordPiece subword gluing.",
    text:
      "Dr. Katalin Kariko and BioNTech partnered with Pfizer in Mainz to deliver 1.5 billion doses worth $3.8 billion during the 2024 World Health Assembly.",
  },
]);

export const PRACTICAL_CORPORA = Object.freeze([
  {
    id: "invoices",
    label: "AP Invoices (8 rows)",
    format: "lines",
    text: [
      "INV-2026-011 | Vendor: Acme Robotics AG (Zurich) billed $2,400,000 on March 14, 2026 for 12 autonomous pallet units approved by Elena Vance.",
      "INV-2026-012 | Vendor: Northstar Cloud Inc. (Seattle) invoiced $48,900 on January 28, 2026 for Q1 GPU reservation with a 5% enterprise discount.",
      "INV-2026-013 | Vendor: Helvetia Logistics GmbH charged €19,450 on February 2, 2026 for 640 kilometers of refrigerated freight from Basel to Milan.",
      "INV-2026-014 | Vendor: Kyoto Precision Optics delivered three LiDAR rigs to Boston on April 9, 2026 for $134,500 signed by Kenji Sato.",
      "INV-2026-015 | Vendor: Nordic Grid Solutions (Oslo) billed $82,300 on March 1, 2026 under the European Energy Compliance Act.",
      "INV-2026-016 | Vendor: Apex Legal Partners LLP (London) invoiced £31,200 on February 19, 2026 for cross-border GDPR review led by Sarah Jenkins.",
      "INV-2026-017 | Vendor: Pacific Freight Lines shipped 14 tons from Yokohama Port to Los Angeles on March 22, 2026 totaling $67,800.",
      "INV-2026-018 | Vendor: Veridian BioLabs (Cambridge) billed $215,000 on April 2, 2026 for the second Phase-2 clinical audit.",
    ].join("\n"),
  },
  {
    id: "incident-logs",
    label: "Ops & Audit Logs (8 rows)",
    format: "lines",
    text: [
      "2026-03-14 02:14 UTC [WARN] Engineer Marcus Chen escalated Tokyo payment gateway latency (+42%) affecting Stripe Europe webhooks.",
      "2026-03-14 02:29 UTC [INFO] Failover rerouted 18,000 requests per second from Frankfurt Data Center to Dublin within 45 seconds.",
      "2026-03-14 03:05 UTC [AUDIT] Compliance officer Priya Patel verified zero PII export under California Consumer Privacy Act.",
      "2026-03-14 04:10 UTC [ALERT] Cloudflare edge node in Singapore flagged 12.5% packet drop linked to Pacific Telecom link maintenance.",
      "2026-03-14 05:00 UTC [INFO] SRE lead Hannah Brooks closed Incident 409 after verifying 99.98% availability across North America.",
      "2026-03-14 06:15 UTC [AUDIT] Billing reconciliation confirmed $14,200 in SLA credits issued to Meridian Bank in Toronto.",
      "2026-03-14 07:40 UTC [INFO] Scheduled PostgreSQL upgrade completed at 7:30 AM in Amsterdam with zero downtime.",
      "2026-03-14 08:05 UTC [WARN] Japanese and German localization pipelines queued 450 strings awaiting review by Yuki Tanaka.",
    ].join("\n"),
  },
  {
    id: "csv-clauses",
    label: "CSV Ledger Sample (6 rows)",
    format: "csv",
    text: [
      "record_id,department,clause_text",
      'CL-101,Procurement,"Acme Robotics and Zurich Municipal Transit agreed to a $4.5 million milestone payment due June 30, 2026."',
      'CL-102,Legal,"Any dispute arising in England or Wales shall be governed by the Arbitration Act of 1996 in London."',
      'CL-103,Finance,"Quarterly FX hedging covers 80% of Japanese yen and Swiss franc receivables held at UBS."',
      'CL-104,Security,"Dr. Omar Farooq certified that all biometric logs stay within Frankfurt under German Federal Data Protection Law."',
      'CL-105,Operations,"First delivery of 250 solar inverters departs Shenzhen Port for Rotterdam before September 15, 2026."',
      'CL-106,HR,"=SUM(A1:A2) formula test: Maria Gonzalez relocated from Madrid to Austin on May 1, 2026."',
    ].join("\n"),
  },
]);

export const WILD_PROBES = Object.freeze([
  {
    id: "uncased-apple",
    group: "Casing Loss",
    label: "Title Case vs lowercase 'Apple / May'",
    baseline: "Apple hired May Lin in Reading on May 12 to lead Target Analytics.",
    perturbed: "apple hired may lin in reading on may 12 to lead target analytics.",
    hypothesis:
      "NeuroBERT-NER sets do_lower_case: true, so Title Case and lowercase produce identical token IDs and scores.",
  },
  {
    id: "uncased-grant",
    group: "Casing Loss",
    label: "Ambiguous proper nouns ('Grant / Chase / Baker')",
    baseline: "Grant Baker met Chase officers in Phoenix about a $500,000 grant.",
    perturbed: "grant baker met chase officers in phoenix about a $500,000 grant.",
    hypothesis:
      "Without capitalization features, context alone must separate PERSON/ORG from common nouns.",
  },
  {
    id: "hyphen-orgs",
    group: "Hyphen Splits",
    label: "Hyphenated organizations & compounds",
    baseline: "Rolls Royce and Hewlett Packard opened a New York based lab with Mercedes Benz.",
    perturbed: "Rolls-Royce and Hewlett-Packard opened a New York-based lab with Mercedes-Benz.",
    hypothesis:
      "Hyphens split into separate punctuation tokens that can interrupt B-ORG -> I-ORG transitions.",
  },
  {
    id: "hyphen-codes",
    group: "Hyphen Splits",
    label: "COVID-19 & U.S.-EU treaty strings",
    baseline: "The US and EU signed a 2026 health accord in Geneva.",
    perturbed: "The U.S.-EU signed a post-COVID-19 health accord in Geneva-West.",
    hypothesis: "Periods and hyphens inside acronyms/compounds fragment WordPiece spans.",
  },
  {
    id: "url-email",
    group: "URLs & Handles",
    label: "Entities embedded in URLs & emails",
    baseline: "Elena Vance at Acme Robotics in Zurich published the March 2026 report.",
    perturbed:
      "Contact elena.vance@acme-robotics.ch or https://acme-robotics.ch/zurich/march-2026-report.",
    hypothesis:
      "Slashes, dots, and @ signs trigger heavy ## subword fragmentation and suppress PERSON/ORG tags.",
  },
  {
    id: "invoice-ids",
    group: "URLs & Handles",
    label: "Structured invoice SKUs & dates",
    baseline: "Invoice 20260314 from Siemens in Munich totaled $18,500.",
    perturbed: "INV_2026-03-14/SIEMENS_MUC_DE :: USD18,500.00 #PO-9981",
    hypothesis:
      "Underscores and fused currency prefixes ('USD18,500') break numeric MONEY and GPE cues.",
  },
  {
    id: "asr-contract",
    group: "Noisy ASR",
    label: "Punctuation-free spoken contract",
    baseline:
      "Dr. Elena Vance signed a $2.4 million contract with Acme Robotics in Zurich on March 14, 2026.",
    perturbed:
      "uh dr elena vance signed a two point four million dollar contract with acme robotics in zurich march fourteen twenty twenty six",
    hypothesis:
      "Spoken numbers ('two point four million', 'twenty twenty six') and filler words stress MONEY/DATE BIO boundaries.",
  },
  {
    id: "asr-news",
    group: "Noisy ASR",
    label: "Live broadcast transcript drift",
    baseline: "President Macron met Japanese Prime Minister Ishiba in Tokyo at 4:30 PM on Friday.",
    perturbed:
      "um president macron met japanese prime minister ishiba in tokyo at four thirty pm on friday yeah",
    hypothesis:
      "Spoken clock times and trailing discourse markers test TIME/PERSON recall without sentence boundaries.",
  },
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "zurich-robotics",
    label: "Zurich Robotics Procurement",
    query: "Which European robotics supplier signed a multi-million contract in Switzerland?",
    requiredType: "",
    passages: [
      "Dr. Elena Vance signed a $2.4 million contract with Acme Robotics in Zurich on March 14, 2026 under Swiss Federal Law.",
      "Zurich's tram network upgraded 40 electric vehicles in February 2026 to cut winter energy usage by 18%.",
      "Kyoto Precision Optics shipped three surgical sensors to Boston hospitals for $134,500 last quarter.",
      "Swiss watchmakers reported a 4.1% rise in exports to Singapore and Hong Kong during Q4 2025.",
      "Helvetia Automation Labs in Geneva partnered with ETH Zurich on open-source robotic grippers funded by a $900,000 grant.",
      "Microsoft expanded its Seattle cloud campus in January 2025 with two new data centers.",
    ],
  },
  {
    id: "payments-outage",
    label: "Cloud Payments Outage",
    query:
      "Which compliance officer verified customer data privacy after the Tokyo payments incident?",
    requiredType: "",
    passages: [
      "Compliance officer Priya Patel audited the March 14, 2026 Tokyo gateway alert and verified zero PII export under the California Consumer Privacy Act.",
      "Engineer Marcus Chen escalated Tokyo payment gateway latency (+42%) affecting Stripe Europe webhooks at 2:14 AM UTC.",
      "Failover traffic shifted 18,000 requests per second from Frankfurt Data Center to Dublin in 45 seconds.",
      "Tokyo Stock Exchange announced extended afternoon trading hours starting November 2025.",
      "Billing reconciliation issued $14,200 in SLA credits to Meridian Bank in Toronto on March 15, 2026.",
      "Cloudflare completed scheduled subsea fiber maintenance between Singapore and Sydney at 4:10 AM.",
    ],
  },
  {
    id: "biotech-vaccine",
    label: "Biotech Clinical Milestone",
    query: "How many doses did BioNTech and Pfizer agree to supply from Germany?",
    requiredType: "",
    passages: [
      "Dr. Katalin Kariko and BioNTech partnered with Pfizer in Mainz to deliver 1.5 billion doses worth $3.8 billion during the 2024 World Health Assembly.",
      "Veridian BioLabs in Cambridge billed $215,000 on April 2, 2026 for an independent Phase-2 clinical audit.",
      "The European Medicines Agency in Amsterdam updated cold-chain storage guidelines for biologics in June 2025.",
      "Pfizer opened a new oncology research wing in San Diego employing 320 scientists.",
      "Mainz University hosted 600 German and French researchers at the Rhine Life Sciences Symposium.",
      "Global cold-chain air freight rates dropped 9.5% across Atlantic routes in Q1 2026.",
    ],
  },
  {
    id: "alpine-rail",
    label: "Alpine Rail Infrastructure",
    query:
      "How much faster did the Gotthard Base Tunnel make rail travel between Switzerland and Italy?",
    requiredType: "",
    passages: [
      "The first high-speed train crossed 57 kilometers through the Gotthard Base Tunnel in the Swiss Alps, cutting travel time by 35% between Zurich and Milan.",
      "EuroRail tested regenerative braking from St. Pancras Station to Paris covering 495 kilometers at 98.4% efficiency.",
      "Milan hosted the 2026 Winter Olympic opening ceremony with delegations from 92 countries.",
      "Swiss Federal Railways ordered 60 double-deck commuter trains from Stadler Rail worth $1.3 billion.",
      "Freights crossing the Brenner Pass between Austria and Italy rose 11% in 2025.",
      "Zurich Airport served 31 million passengers in 2025, an 8% increase over the previous year.",
    ],
  },
]);
