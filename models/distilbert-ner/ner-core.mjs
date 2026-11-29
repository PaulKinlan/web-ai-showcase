// DistilBERT-NER pure helpers — browser-free, network-free, DOM-free (unit-tested in node).
//
// Model:    dslim/distilbert-NER (Apache-2.0, distilbert-base-cased fine-tuned on CoNLL-2003 English)
// Browser:  onnx-community/distilbert-NER-ONNX · onnx/model_quantized.onnx (65,772,734 B, WASM q8)
// Labels:   9 BIO tags — O, B-/I- × {PER, ORG, LOC, MISC} (config.id2label, verified live)
//
// Everything that turns raw per-WordPiece pipeline output into entities lives here so the worker,
// every ladder route, and the node test suite share ONE implementation:
//   1. alignTokensToText()      — recover exact character offsets for each WordPiece token
//   2. groupWordPieces()        — fold `##` continuations into whole words (first/max/average)
//   3. mergeEntities()          — BIO-merge words into PER/ORG/LOC/MISC spans (+ naive token view)
//   4. buildEntityIndex()       — dedup entity mentions across a corpus into a master index
//   5. analyzeCaseFragility()   — compare cased vs ALL-CAPS vs lowercase runs
//   6. parseBatchInput()        — RFC 4180 CSV / TSV / JSON / TXT / Markdown → documents
//   7. toConllBio() / toEntityCsv() / formatExportJson() — formula-safe, snapshot-aligned exports
//   8. buildCooccurrence() / layoutGraph() — sentence-level entity co-occurrence network
//   9. redactEntities()         — selective redaction by entity class
//  10. Stage 2 (multi-model) hypothesis builders for entity-conditioned zero-shot NLI

// ── 0. Grounded model facts ──────────────────────────────────────────────────

export const SLUG = "distilbert-ner";
export const UPSTREAM_MODEL = "dslim/distilbert-NER";
export const ONNX_MODEL_ID = "onnx-community/distilbert-NER-ONNX";
export const BASE_MODEL = "distilbert-base-cased";
export const DATASET = "CoNLL-2003 (English, Reuters news)";
export const TASK = "token-classification";
export const DEVICE = "wasm";
export const WASM_DTYPE = "q8";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const WASM_BYTES = 65772734;
export const WASM_SIZE_MB = 65.77;
export const PARAMS = "66M";
export const LICENSE_NAME = "Apache-2.0";
export const MAX_SEQ_LEN = 512;
export const DEFAULT_THRESHOLD = 0.5;
export const DEFAULT_STRATEGY = "average";
export const STRATEGIES = Object.freeze(["first", "max", "average"]);
export const CARD_METRICS = Object.freeze({ precision: 0.9202, recall: 0.9232, f1: 0.9217, accuracy: 0.981 });

export const STAGE2_MODEL_ID = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_DTYPE = "q8";
export const STAGE2_BYTES = 87246587;
export const STAGE2_SIZE_MB = 87.25;
export const STAGE2_LICENSE = "MIT";

export const ID2LABEL = Object.freeze({
  0: "O",
  1: "B-PER",
  2: "I-PER",
  3: "B-ORG",
  4: "I-ORG",
  5: "B-LOC",
  6: "I-LOC",
  7: "B-MISC",
  8: "I-MISC",
});
export const NUM_LABELS = 9;

export const ENTITY_TYPES = Object.freeze(["PER", "ORG", "LOC", "MISC"]);
export const ENTITY_META = Object.freeze({
  PER: { type: "PER", label: "Person", cls: "per", hint: "People, fictional characters, named individuals" },
  ORG: { type: "ORG", label: "Organization", cls: "org", hint: "Companies, institutions, teams, agencies" },
  LOC: { type: "LOC", label: "Location", cls: "loc", hint: "Cities, countries, regions, landmarks" },
  MISC: { type: "MISC", label: "Miscellaneous", cls: "misc", hint: "Nationalities, events, awards, products, works" },
});

// ── 1. Grounded presets (factual public-record sentences) ────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "science",
    label: "Science",
    text:
      "Marie Curie worked at the Sorbonne in Paris, France, and shared the Nobel Prize in Physics with Pierre Curie.",
  },
  {
    id: "diplomacy",
    label: "Diplomacy",
    text:
      "Angela Merkel met Emmanuel Macron at the Élysée Palace to discuss Volkswagen and the Bundesliga.",
  },
  {
    id: "web",
    label: "Technology",
    text:
      "Tim Berners-Lee invented the World Wide Web while working at CERN near Geneva, Switzerland.",
  },
  {
    id: "sport",
    label: "Sport",
    text:
      "Lionel Messi led Argentina to victory over France in the 2022 FIFA World Cup final at Lusail Stadium in Qatar.",
  },
  {
    id: "business",
    label: "Business",
    text:
      "Satya Nadella became chief executive of Microsoft in 2014, succeeding Steve Ballmer at its Redmond, Washington headquarters.",
  },
  {
    id: "music",
    label: "Culture",
    text:
      "The Beatles recorded Abbey Road at EMI Studios in London before John Lennon moved to New York.",
  },
]);

export const CASE_PRESETS = Object.freeze([
  { id: "curie", label: "Curie · Sorbonne", text: "Marie Curie worked at the Sorbonne in Paris, France." },
  {
    id: "merkel",
    label: "Merkel · Macron",
    text: "Angela Merkel met Emmanuel Macron at the Élysée Palace to discuss Volkswagen and the Bundesliga.",
  },
  {
    id: "webb",
    label: "NASA · Webb",
    text: "NASA launched the James Webb Space Telescope on an Ariane 5 rocket from Kourou in French Guiana.",
  },
  {
    id: "wolfgang",
    label: "Model-card example",
    text: "My name is Wolfgang and I live in Berlin",
  },
]);

export const NEWS_CORPUS = Object.freeze([
  {
    id: "webb-launch",
    title: "Webb telescope launch",
    text:
      "NASA and the European Space Agency launched the James Webb Space Telescope on an Ariane 5 rocket from Kourou, French Guiana, in December 2021. Senior project scientist John Mather said the observatory would study the earliest galaxies.",
  },
  {
    id: "world-cup",
    title: "World Cup final",
    text:
      "Lionel Messi led Argentina to victory over France in the 2022 FIFA World Cup final at Lusail Stadium in Qatar. Kylian Mbappé scored a hat-trick for the French side.",
  },
  {
    id: "vaccine",
    title: "Oxford vaccine",
    text:
      "Researchers at the University of Oxford worked with AstraZeneca on a COVID-19 vaccine, and Sarah Gilbert led the team in England.",
  },
  {
    id: "olympics",
    title: "Paris Olympics",
    text:
      "Emmanuel Macron declared the 2024 Summer Olympics open in Paris, France, where Simone Biles competed for the United States and Léon Marchand won four gold medals.",
  },
  {
    id: "cop28",
    title: "COP28 summit",
    text:
      "António Guterres, Secretary-General of the United Nations, addressed delegates at the COP28 summit in Dubai, United Arab Emirates.",
  },
  {
    id: "vision-pro",
    title: "Vision Pro unveiling",
    text:
      "Apple chief executive Tim Cook unveiled the Vision Pro headset in Cupertino, California, and analysts at Morgan Stanley compared it with devices from Meta.",
  },
]);

export const STORY_PRESETS = Object.freeze([
  {
    id: "apollo",
    label: "Apollo 11",
    text:
      "In 1969, Neil Armstrong and Buzz Aldrin landed on the Moon during the Apollo 11 mission run by NASA. Michael Collins stayed in lunar orbit aboard the command module Columbia. The crew had trained at the Manned Spacecraft Center in Houston, Texas. President Richard Nixon spoke to Armstrong and Aldrin by telephone from the White House in Washington. In Moscow, the Soviet Union had launched its Luna 15 probe days earlier.",
  },
  {
    id: "apple",
    label: "Apple & Pixar",
    text:
      "Steve Jobs and Steve Wozniak founded Apple in California in 1976. Jobs later started NeXT and bought the computer graphics group that became Pixar from Lucasfilm. Pixar released Toy Story with Disney in 1995. Disney acquired Pixar in 2006, making Jobs its largest individual shareholder. Tim Cook succeeded Jobs as chief executive of Apple in 2011.",
  },
  {
    id: "guardiola",
    label: "Guardiola's clubs",
    text:
      "Pep Guardiola coached Barcelona before moving to Bayern Munich and then Manchester City. At Barcelona he worked with Lionel Messi, who later joined Paris Saint-Germain and Inter Miami. Guardiola won the UEFA Champions League with Manchester City in Istanbul in 2023. Messi won the World Cup with Argentina in Qatar in 2022.",
  },
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "laureates",
    label: "Laureates & critics",
    text:
      "Marie Curie won the Nobel Prize in Chemistry in 1911 for discovering radium and polonium. The French Academy of Sciences had rejected her membership that same year. Albert Einstein praised her integrity in a letter from Prague.",
  },
  {
    id: "deal",
    label: "Business deal",
    text:
      "Microsoft completed its acquisition of Activision Blizzard after the Competition and Markets Authority in Britain approved a revised deal. Satya Nadella welcomed the decision, while the Federal Trade Commission continued to challenge the merger.",
  },
  {
    id: "final",
    label: "World Cup final",
    text:
      "Lionel Messi lifted the World Cup for Argentina after a dramatic final against France in Qatar. Kylian Mbappé scored a hat-trick but still finished on the losing side. FIFA praised the Lusail Stadium crowd.",
  },
]);

// Entity-conditioned Stage 2 label sets (zero-shot NLI hypotheses).
export const ROLE_LABELS = Object.freeze({
  PER: ["a scientist", "a politician", "an athlete", "a business executive", "an artist or musician", "a writer or journalist"],
  ORG: ["a company", "a university or research institute", "a government agency", "a sports club", "an international organization", "a media outlet"],
  LOC: ["a city", "a country", "a region or state", "a building or venue"],
  MISC: ["an award or prize", "an event or competition", "a nationality or people", "a product or creative work", "a mission or programme"],
});
// Chosen by a live 5-template probe (8 hand-labelled sentences): "The sentence is {} about X." scored 7/8
// vs 6/8 for "This sentence portrays X {}." on Xenova/nli-deberta-v3-xsmall.
export const SENTIMENT_LABELS = Object.freeze(["positive", "negative", "neutral"]);
export const TOPIC_LABELS = Object.freeze(["science", "politics", "business", "sports", "technology", "arts and culture"]);
export const ROLE_TEMPLATE_PREFIX = "In this sentence,";
export const TOPIC_TEMPLATE = "This sentence is about {}.";

// ── 2. Label parsing + numeric helpers ───────────────────────────────────────

/** Parse a CoNLL BIO label into { raw, bioTag: "B"|"I"|"O", entityType }. Unknown → O. */
export function parseBioLabel(label) {
  const raw = String(label ?? "O").trim();
  const m = /^([BI])-(PER|ORG|LOC|MISC)$/.exec(raw);
  if (m) return { raw, bioTag: m[1], entityType: m[2] };
  return { raw: raw === "O" ? "O" : raw, bioTag: "O", entityType: "O" };
}

/** Numerically stable softmax over a finite numeric array. */
export function softmax(values) {
  const arr = Array.from(values ?? [], Number);
  if (!arr.length) return [];
  let max = -Infinity;
  for (const v of arr) if (v > max) max = v;
  const exps = arr.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((v) => v / sum);
}

export function argmax(values) {
  let best = -1;
  let bestVal = -Infinity;
  const arr = Array.from(values ?? []);
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] > bestVal) {
      bestVal = arr[i];
      best = i;
    }
  }
  return best;
}

function clamp01(x) {
  const n = Number(x);
  if (!Number.isFinite(n)) return 0;
  return Math.min(1, Math.max(0, n));
}

/** Map a token-level label + full softmax row to per-entity-type probability mass (B+I summed). */
export function typeMassFromProbs(probs, id2label = ID2LABEL) {
  const out = { O: 0, PER: 0, ORG: 0, LOC: 0, MISC: 0 };
  const arr = Array.isArray(probs) ? probs : [];
  for (let i = 0; i < arr.length; i++) {
    const { entityType } = parseBioLabel(id2label[i]);
    out[entityType] = (out[entityType] || 0) + (Number.isFinite(arr[i]) ? arr[i] : 0);
  }
  return out;
}

// ── 3. WordPiece → character offset alignment ────────────────────────────────

/** Build an accent-stripped search string with a per-char map back to source indices. */
function buildNormMap(src) {
  let norm = "";
  const starts = [];
  const ends = [];
  let i = 0;
  for (const ch of src) {
    const len = ch.length;
    const stripped = ch.normalize("NFD").replace(/[\u0300-\u036f]/g, "");
    const piece = stripped.length ? stripped : ch;
    for (const c of piece) {
      norm += c;
      starts.push(i);
      ends.push(i + len);
    }
    i += len;
  }
  return { norm, starts, ends };
}

function stripAccents(s) {
  return String(s).normalize("NFD").replace(/[\u0300-\u036f]/g, "");
}

/**
 * Align raw token-classification output (`{ entity, score, index, word }` — Transformers.js 3.7.5
 * does not return character offsets) to exact source-text offsets.
 *
 * `word` is the single-token decode, so continuation pieces keep their `##` prefix. Each piece is
 * located left-to-right from a cursor: exact (cased) match first, then an accent-insensitive
 * fallback, then a case-insensitive fallback. `[UNK]` consumes one non-space run.
 */
export function alignTokensToText(rawTokens, text) {
  const src = String(text ?? "");
  const list = Array.isArray(rawTokens) ? rawTokens : [];
  const norm = buildNormMap(src);
  const lowerSrc = src.toLowerCase();
  const tokens = [];
  let cursor = 0;
  let nanCount = 0;

  for (let k = 0; k < list.length; k++) {
    const t = list[k] || {};
    const word = String(t.word ?? "");
    const isSubword = word.startsWith("##");
    const piece = isSubword ? word.slice(2) : word;
    const parsed = parseBioLabel(t.entity);
    let score = Number(t.score);
    if (!Number.isFinite(score)) {
      nanCount += 1;
      score = 0;
    }
    let probs = null;
    if (Array.isArray(t.probs)) {
      probs = t.probs.map((p) => {
        const n = Number(p);
        if (!Number.isFinite(n)) {
          nanCount += 1;
          return 0;
        }
        return n;
      });
    }

    let start = null;
    let end = null;
    if (word === "[UNK]") {
      while (cursor < src.length && /\s/.test(src[cursor])) cursor += 1;
      if (cursor < src.length) {
        start = cursor;
        while (cursor < src.length && !/\s/.test(src[cursor])) cursor += 1;
        end = cursor;
      }
    } else if (piece.length) {
      let at = -1;
      if (src.startsWith(piece, cursor)) at = cursor;
      else if (!isSubword) {
        const ws = cursor;
        let j = ws;
        while (j < src.length && /\s/.test(src[j])) j += 1;
        if (src.startsWith(piece, j)) at = j;
        else at = src.indexOf(piece, cursor);
      } else at = src.indexOf(piece, cursor);

      if (at >= 0) {
        start = at;
        end = at + piece.length;
      } else {
        // Accent-insensitive fallback (é vs e) via the NFD map.
        const normPiece = stripAccents(piece);
        let normCursor = norm.starts.findIndex((s) => s >= cursor);
        if (normCursor < 0) normCursor = norm.norm.length;
        const nAt = norm.norm.indexOf(normPiece, normCursor);
        if (nAt >= 0 && normPiece.length) {
          start = norm.starts[nAt];
          end = norm.ends[nAt + normPiece.length - 1];
        } else {
          const lAt = lowerSrc.indexOf(piece.toLowerCase(), cursor);
          if (lAt >= 0) {
            start = lAt;
            end = lAt + piece.length;
          }
        }
      }
      if (end != null) cursor = end;
    }

    tokens.push({
      index: Number.isFinite(Number(t.index)) ? Number(t.index) : k + 1,
      word,
      piece,
      isSubword,
      entity: parsed.raw,
      bioTag: parsed.bioTag,
      entityType: parsed.entityType,
      score,
      probs,
      start,
      end,
      surface: start != null && end != null ? src.slice(start, end) : piece,
    });
  }
  return { tokens, nanCount };
}

// ── 4. WordPiece → word grouping with aggregation strategies ─────────────────

function labelFromProbs(probs, id2label) {
  const idx = argmax(probs);
  return { label: id2label[idx] ?? "O", score: probs[idx] ?? 0 };
}

/**
 * Fold `##` continuation pieces into whole words and assign each word ONE BIO label.
 *   - "first":   the first sub-token's label/score decides the word (HF `first`)
 *   - "max":     the most confident sub-token decides (HF `max`)
 *   - "average": average the full 9-way softmax rows, then argmax (HF `average`; needs `probs`,
 *                falls back to "first" when the worker ran without full distributions)
 * Words whose sub-tokens disagree on entity type are flagged `disagreement: true` — that is the
 * exact place where strategy choice changes the output (e.g. `So`→LOC + `##rbonne`→ORG).
 */
export function groupWordPieces(alignedTokens, { strategy = DEFAULT_STRATEGY, id2label = ID2LABEL } = {}) {
  const words = [];
  let cur = null;
  const flush = () => {
    if (cur) words.push(cur);
    cur = null;
  };
  for (const t of Array.isArray(alignedTokens) ? alignedTokens : []) {
    const attaches = cur && t.isSubword && (t.start == null || cur.end == null || t.start === cur.end);
    if (attaches) {
      cur.pieces.push(t);
      if (t.end != null) cur.end = t.end;
    } else {
      flush();
      cur = { pieces: [t], start: t.start, end: t.end };
    }
  }
  flush();

  return words.map((w, wi) => {
    const pieces = w.pieces;
    const first = pieces[0];
    let label = first.entity;
    let score = first.score;
    let usedStrategy = strategy;
    if (strategy === "max") {
      let best = first;
      for (const p of pieces) if (p.score > best.score) best = p;
      label = best.entity;
      score = best.score;
    } else if (strategy === "average") {
      const withProbs = pieces.every((p) => Array.isArray(p.probs) && p.probs.length);
      if (withProbs) {
        const n = pieces[0].probs.length;
        const avg = new Array(n).fill(0);
        for (const p of pieces) for (let i = 0; i < n; i++) avg[i] += p.probs[i] / pieces.length;
        const r = labelFromProbs(avg, id2label);
        label = r.label;
        score = r.score;
      } else {
        usedStrategy = "first";
      }
    }
    const parsed = parseBioLabel(label);
    const types = new Set(pieces.map((p) => p.entityType));
    return {
      wordIndex: wi,
      start: w.start,
      end: w.end,
      text: pieces.map((p) => p.piece).join(""),
      pieces,
      label: parsed.raw,
      bioTag: parsed.bioTag,
      entityType: parsed.entityType,
      score: clamp01(score),
      strategy: usedStrategy,
      disagreement: types.size > 1,
    };
  });
}

// ── 5. BIO span merging ──────────────────────────────────────────────────────

function finalizeSpan(cur, src) {
  const scores = cur.units.map((u) => u.score);
  const mean = scores.reduce((a, b) => a + b, 0) / (scores.length || 1);
  return {
    type: cur.type,
    label: ENTITY_META[cur.type]?.label ?? cur.type,
    start: cur.start,
    end: cur.end,
    text: src.slice(cur.start, cur.end),
    score: mean,
    minScore: Math.min(...scores),
    maxScore: Math.max(...scores),
    unitCount: cur.units.length,
    pieceCount: cur.units.reduce((n, u) => n + (u.pieces ? u.pieces.length : 1), 0),
    labels: cur.units.map((u) => u.label ?? u.entity),
  };
}

/**
 * BIO-merge labelled units (words or raw tokens) into entity spans.
 *   - B-X opens a new X span; I-X continues an open X span separated by ≤ 1 whitespace char or 0 gap
 *   - a same-type unit with ZERO gap continues the span even if tagged B- (a new entity cannot start
 *     mid-word: the model emits B-MISC for each of `COVID` `-` `19`, which are one orthographic word)
 *   - an orphan I-X (no open X span) opens a new span so no entity is silently dropped
 *   - O, unlocated units, or a type change close the open span
 */
export function bioMerge(units, text, { joinZeroGap = true } = {}) {
  const src = String(text ?? "");
  const spans = [];
  let cur = null;
  const close = () => {
    if (cur) spans.push(finalizeSpan(cur, src));
    cur = null;
  };
  for (const u of Array.isArray(units) ? units : []) {
    if (u.start == null || u.end == null || u.entityType === "O") {
      close();
      continue;
    }
    const gap = cur ? src.slice(cur.end, u.start) : "";
    const tight = cur && u.start >= cur.end && gap.length <= 1 && /^\s*$/.test(gap);
    const zeroGap = joinZeroGap && cur && u.start === cur.end;
    if (cur && cur.type === u.entityType && ((u.bioTag === "I" && tight) || zeroGap)) {
      cur.units.push(u);
      cur.end = u.end;
    } else {
      close();
      cur = { type: u.entityType, start: u.start, end: u.end, units: [u] };
    }
  }
  close();
  return spans;
}

/**
 * Naive strict-BIO token-level merge that ignores word boundaries (each `##` piece is its own unit
 * and every B- opens a span) — shown on Basics to demonstrate why WordPiece repair matters
 * (ALL-CAPS `MA ##RI ##E`, all tagged B-PER → 3 fragments).
 */
export function naiveTokenSpans(alignedTokens, text) {
  return bioMerge(
    (Array.isArray(alignedTokens) ? alignedTokens : []).map((t) => ({ ...t, label: t.entity })),
    text,
    { joinZeroGap: false },
  );
}

/**
 * Full post-processing: align → group words → BIO-merge → threshold + type filter → non-overlap.
 * `allSpans` keeps every merged span (threshold 0) so pages can re-filter without re-running inference.
 */
export function mergeEntities(rawTokens, text, options = {}) {
  const {
    minScore = 0,
    types = null,
    strategy = DEFAULT_STRATEGY,
    id2label = ID2LABEL,
  } = options;
  const src = String(text ?? "");
  const { tokens, nanCount } = alignTokensToText(rawTokens, src);
  const words = groupWordPieces(tokens, { strategy, id2label });
  const allSpans = bioMerge(words, src);
  const spans = filterSpans(allSpans, { minScore, types });
  const counts = countByType(spans);
  return {
    tokens,
    words,
    allSpans,
    spans,
    counts,
    nanCount,
    unaligned: tokens.filter((t) => t.start == null).length,
    disagreements: words.filter((w) => w.disagreement).length,
  };
}

/**
 * Re-run word grouping + BIO merge on already-aligned tokens (no inference) — lets a page switch the
 * first/max/average strategy instantly using the worker's returned tokens + softmax rows.
 */
export function regroupEntities(alignedTokens, text, { strategy = DEFAULT_STRATEGY, id2label = ID2LABEL } = {}) {
  const words = groupWordPieces(alignedTokens, { strategy, id2label });
  const allSpans = bioMerge(words, text);
  return { words, allSpans, disagreements: words.filter((w) => w.disagreement).length };
}

export function filterSpans(spans, { minScore = 0, types = null } = {}) {
  const allow = types instanceof Set ? types : Array.isArray(types) ? new Set(types) : null;
  const kept = (Array.isArray(spans) ? spans : [])
    .filter((s) => s && s.score >= minScore && (!allow || allow.has(s.type)))
    .slice()
    .sort((a, b) => a.start - b.start || b.end - a.end);
  const out = [];
  let lastEnd = -1;
  for (const s of kept) {
    if (s.start < lastEnd) continue;
    out.push(s);
    lastEnd = s.end;
  }
  return out;
}

export function countByType(spans) {
  const counts = { PER: 0, ORG: 0, LOC: 0, MISC: 0 };
  for (const s of Array.isArray(spans) ? spans : []) {
    if (s && counts[s.type] != null) counts[s.type] += 1;
  }
  return counts;
}

/** Shift a span/token list by a chunk's character offset (used when long inputs are chunked). */
export function shiftOffsets(items, offset) {
  return (Array.isArray(items) ? items : []).map((x) => ({
    ...x,
    start: x.start == null ? null : x.start + offset,
    end: x.end == null ? null : x.end + offset,
  }));
}

// ── 6. Sentence splitting + chunking for the 512-token window ────────────────

/** Split text into sentences with exact offsets (Intl.Segmenter when present, regex fallback). */
export function splitSentences(text) {
  const src = String(text ?? "");
  const out = [];
  const push = (start, end) => {
    let s = start;
    let e = end;
    while (s < e && /\s/.test(src[s])) s += 1;
    while (e > s && /\s/.test(src[e - 1])) e -= 1;
    if (e > s) out.push({ index: out.length, start: s, end: e, text: src.slice(s, e) });
  };
  if (typeof Intl !== "undefined" && typeof Intl.Segmenter === "function") {
    const seg = new Intl.Segmenter("en", { granularity: "sentence" });
    for (const part of seg.segment(src)) push(part.index, part.index + part.segment.length);
    return out;
  }
  const re = /[^.!?\n]+(?:[.!?]+|\n+|$)/g;
  let m;
  while ((m = re.exec(src)) !== null) {
    if (!m[0].length) {
      re.lastIndex += 1;
      continue;
    }
    push(m.index, m.index + m[0].length);
  }
  return out;
}

/**
 * Chunk long text on sentence boundaries so each pass stays well inside DistilBERT's 512-token
 * window (≈ 4 chars/token for English news; default 1,400 chars ≈ 350 WordPieces).
 */
export function chunkText(text, { maxChars = 1400 } = {}) {
  const src = String(text ?? "");
  if (src.length <= maxChars) return src.length ? [{ start: 0, text: src }] : [];
  const sentences = splitSentences(src);
  const chunks = [];
  let curStart = null;
  let curEnd = null;
  const flush = () => {
    if (curStart != null) chunks.push({ start: curStart, text: src.slice(curStart, curEnd) });
    curStart = null;
    curEnd = null;
  };
  for (const s of sentences) {
    if (s.end - s.start > maxChars) {
      flush();
      // Hard-split an over-long sentence on whitespace.
      let pos = s.start;
      while (pos < s.end) {
        let cut = Math.min(s.end, pos + maxChars);
        if (cut < s.end) {
          const ws = src.lastIndexOf(" ", cut);
          if (ws > pos) cut = ws;
        }
        chunks.push({ start: pos, text: src.slice(pos, cut) });
        pos = cut;
        while (pos < s.end && /\s/.test(src[pos])) pos += 1;
      }
      continue;
    }
    if (curStart == null) {
      curStart = s.start;
      curEnd = s.end;
    } else if (s.end - curStart <= maxChars) {
      curEnd = s.end;
    } else {
      flush();
      curStart = s.start;
      curEnd = s.end;
    }
  }
  flush();
  return chunks;
}

// ── 7. Corpus-level entity index (dedup across documents) ────────────────────

export function normalizeEntityKey(type, text) {
  const t = String(text ?? "")
    .normalize("NFC")
    .replace(/\s+/g, " ")
    .replace(/^[\s"'“”‘’([{]+|[\s"'“”‘’)\]}.,;:!?]+$/g, "")
    .toLocaleLowerCase("en");
  return `${type}::${t}`;
}

/**
 * Deduplicate entity mentions across docs: `docs = [{ id, title, spans }]` →
 * sorted `[{ key, type, text, mentions, docCount, docs: [ids], maxScore, meanScore, variants }]`.
 */
export function buildEntityIndex(docs) {
  const map = new Map();
  for (const d of Array.isArray(docs) ? docs : []) {
    for (const s of Array.isArray(d?.spans) ? d.spans : []) {
      const key = normalizeEntityKey(s.type, s.text);
      if (key.endsWith("::")) continue;
      let e = map.get(key);
      if (!e) {
        e = { key, type: s.type, variants: new Map(), docs: new Set(), mentions: 0, scoreSum: 0, maxScore: 0 };
        map.set(key, e);
      }
      e.mentions += 1;
      e.scoreSum += s.score;
      e.maxScore = Math.max(e.maxScore, s.score);
      e.docs.add(d.id);
      e.variants.set(s.text, (e.variants.get(s.text) || 0) + 1);
    }
  }
  const out = [];
  for (const e of map.values()) {
    const variants = [...e.variants.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    out.push({
      key: e.key,
      type: e.type,
      text: variants[0][0],
      variants: variants.map((v) => v[0]),
      mentions: e.mentions,
      docCount: e.docs.size,
      docs: [...e.docs],
      maxScore: e.maxScore,
      meanScore: e.scoreSum / e.mentions,
    });
  }
  out.sort((a, b) => b.mentions - a.mentions || b.docCount - a.docCount || a.text.localeCompare(b.text));
  return out;
}

// ── 8. Case-fragility analysis (cased vs ALL-CAPS vs lowercase) ──────────────

export const CASE_VARIANTS = Object.freeze([
  { id: "original", label: "As written (cased)" },
  { id: "upper", label: "ALL CAPS" },
  { id: "lower", label: "all lowercase" },
  { id: "title", label: "Title Case Every Word" },
]);

export function makeCaseVariant(text, id) {
  const src = String(text ?? "");
  if (id === "upper") return src.toUpperCase();
  if (id === "lower") return src.toLowerCase();
  if (id === "title") {
    return src.replace(/\p{L}[\p{L}\p{M}'’-]*/gu, (w) => w[0].toUpperCase() + w.slice(1).toLowerCase());
  }
  return src;
}

/**
 * Compare entity sets from each casing run against the cased reference, matching on casefolded
 * surface text (lengths can differ after case mapping, e.g. ß → SS, so offsets are not used).
 * `runs = { original: spans, upper: spans, ... }` → per-variant rows with recall + type flips.
 */
export function analyzeCaseFragility(runs) {
  const keyOf = (s) => normalizeEntityKey("", s.text).slice(2);
  const ref = Array.isArray(runs?.original) ? runs.original : [];
  const refMap = new Map();
  for (const s of ref) refMap.set(keyOf(s), s);
  const rows = [];
  for (const v of CASE_VARIANTS) {
    const spans = Array.isArray(runs?.[v.id]) ? runs[v.id] : null;
    if (!spans) continue;
    const got = new Map();
    for (const s of spans) got.set(keyOf(s), s);
    let matched = 0;
    let typeFlips = 0;
    const missed = [];
    for (const [k, s] of refMap) {
      const g = got.get(k);
      if (g) {
        matched += 1;
        if (g.type !== s.type) typeFlips += 1;
      } else missed.push(s.text);
    }
    const spurious = [...got.entries()].filter(([k]) => !refMap.has(k)).map(([, s]) => s.text);
    const meanScore = spans.length ? spans.reduce((a, s) => a + s.score, 0) / spans.length : 0;
    rows.push({
      variant: v.id,
      label: v.label,
      count: spans.length,
      matched,
      exactTypeMatches: matched - typeFlips,
      typeFlips,
      missed,
      spurious,
      recall: refMap.size ? (matched - typeFlips) / refMap.size : spans.length ? 0 : 1,
      meanScore,
    });
  }
  return rows;
}

// ── 9. Batch input parsing (RFC 4180 CSV/TSV, JSON, TXT, Markdown) ───────────

/** RFC 4180 parser: quoted fields, doubled quotes, embedded delimiters/newlines, CRLF. */
export function parseDelimited(text, delimiter = ",") {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          field += '"';
          i += 2;
          continue;
        }
        inQuotes = false;
        i += 1;
        continue;
      }
      field += ch;
      i += 1;
      continue;
    }
    if (ch === '"' && field === "") {
      inQuotes = true;
      i += 1;
      continue;
    }
    if (ch === delimiter) {
      row.push(field);
      field = "";
      i += 1;
      continue;
    }
    if (ch === "\r" || ch === "\n") {
      row.push(field);
      field = "";
      rows.push(row);
      row = [];
      if (ch === "\r" && src[i + 1] === "\n") i += 1;
      i += 1;
      continue;
    }
    field += ch;
    i += 1;
  }
  if (field !== "" || row.length) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((r) => !(r.length === 1 && r[0].trim() === ""));
}

const TEXT_COLUMNS = ["text", "body", "content", "article", "description", "summary", "message", "abstract"];
const TITLE_COLUMNS = ["title", "headline", "name", "subject", "id"];

function docsFromRows(rows, baseName) {
  if (!rows.length) return [];
  const header = rows[0].map((h) => String(h).trim().toLowerCase());
  let textCol = header.findIndex((h) => TEXT_COLUMNS.includes(h));
  let titleCol = header.findIndex((h) => TITLE_COLUMNS.includes(h));
  let body = rows.slice(1);
  if (textCol < 0) {
    // No recognised header: require >= 2 rows before treating row 0 as a header; keep all rows otherwise.
    const looksLikeHeader = rows.length > 1 && rows[0].every((c) => String(c).length < 40);
    if (!looksLikeHeader) {
      body = rows;
      titleCol = -1;
    }
    let maxCols = 0;
    for (const r of rows) if (r.length > maxCols) maxCols = r.length;
    const widths = new Array(maxCols).fill(0);
    for (const r of body) {
      for (let i = 0; i < r.length; i++) widths[i] += String(r[i] ?? "").length;
    }
    textCol = argmax(widths);
  }
  return body
    .map((r, i) => ({
      id: `${baseName}-${i + 1}`,
      title: titleCol >= 0 && r[titleCol] ? String(r[titleCol]).trim() : `${baseName} · row ${i + 1}`,
      text: String(r[textCol] ?? "").trim(),
    }))
    .filter((d) => d.text);
}

function docsFromJson(value, baseName) {
  const pick = (obj) => {
    if (typeof obj === "string") return obj;
    if (!obj || typeof obj !== "object") return "";
    for (const k of TEXT_COLUMNS) if (typeof obj[k] === "string") return obj[k];
    return "";
  };
  const titleOf = (obj, i) => {
    if (obj && typeof obj === "object") {
      for (const k of TITLE_COLUMNS) if (obj[k] != null && String(obj[k]).trim()) return String(obj[k]).trim();
    }
    return `${baseName} · item ${i + 1}`;
  };
  let list = value;
  if (!Array.isArray(list) && list && typeof list === "object") {
    list = Array.isArray(list.documents) ? list.documents
      : Array.isArray(list.articles) ? list.articles
      : Array.isArray(list.items) ? list.items
      : Array.isArray(list.data) ? list.data
      : [list];
  }
  if (!Array.isArray(list)) list = [list];
  return list
    .map((obj, i) => ({ id: `${baseName}-${i + 1}`, title: titleOf(obj, i), text: String(pick(obj)).trim() }))
    .filter((d) => d.text);
}

function docsFromPlain(text, baseName, isMarkdown) {
  const src = String(text ?? "").replace(/\r\n?/g, "\n");
  let parts;
  if (isMarkdown && /^#{1,3}\s/m.test(src)) {
    parts = [];
    let cur = null;
    for (const line of src.split("\n")) {
      const h = /^#{1,3}\s+(.*)$/.exec(line);
      if (h) {
        if (cur && cur.text.trim()) parts.push(cur);
        cur = { title: h[1].trim(), text: "" };
      } else {
        if (!cur) cur = { title: "", text: "" };
        cur.text += line + "\n";
      }
    }
    if (cur && cur.text.trim()) parts.push(cur);
  } else if (/^\s*-{3,}\s*$/m.test(src)) {
    parts = src.split(/^\s*-{3,}\s*$/m).map((t) => ({ title: "", text: t }));
  } else {
    parts = src.split(/\n\s*\n/).map((t) => ({ title: "", text: t }));
  }
  const clean = (t) =>
    t
      .replace(/^\s*[-*+]\s+/gm, "")
      .replace(/[*_`]{1,3}([^*_`]+)[*_`]{1,3}/g, "$1")
      .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
      .replace(/\s*\n\s*/g, " ")
      .trim();
  return parts
    .map((p, i) => ({
      id: `${baseName}-${i + 1}`,
      title: p.title || `${baseName} · part ${i + 1}`,
      text: isMarkdown ? clean(p.text) : p.text.replace(/\s*\n\s*/g, " ").trim(),
    }))
    .filter((d) => d.text);
}

/**
 * Parse an uploaded file into documents `[{ id, title, text }]`.
 * Supports .csv (RFC 4180), .tsv, .json (array / {documents|articles|items|data}), .md (heading
 * sections), .txt (`---` separators or blank-line paragraphs). Throws a readable error on bad JSON.
 */
export function parseBatchInput(filename, content, { maxDocs = 200 } = {}) {
  const name = String(filename ?? "upload.txt");
  const ext = (/\.([a-z0-9]+)$/i.exec(name)?.[1] || "txt").toLowerCase();
  const baseName = name.replace(/\.[^.]+$/, "").replace(/[^\w.-]+/g, "-").slice(0, 40) || "upload";
  let docs;
  if (ext === "csv") docs = docsFromRows(parseDelimited(content, ","), baseName);
  else if (ext === "tsv" || ext === "tab") docs = docsFromRows(parseDelimited(content, "\t"), baseName);
  else if (ext === "json") {
    let parsed;
    try {
      parsed = JSON.parse(String(content ?? ""));
    } catch (err) {
      throw new Error(`Invalid JSON in ${name}: ${err?.message ?? err}`);
    }
    docs = docsFromJson(parsed, baseName);
  } else if (ext === "md" || ext === "markdown") docs = docsFromPlain(content, baseName, true);
  else docs = docsFromPlain(content, baseName, false);
  return docs.slice(0, maxDocs);
}

// ── 10. Formula-safe exports aligned to the rendered snapshot ────────────────

/** RFC 4180 + OWASP CSV-injection-safe cell (prefix ' before = + - @ TAB CR; quote when needed). */
export function csvCell(value) {
  let s = value == null ? "" : String(value);
  if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  if (/[",\r\n]/.test(s) || /^\s|\s$/.test(s)) s = `"${s.replace(/"/g, '""')}"`;
  return s;
}

export function toCsv(rows, columns) {
  const cols = Array.isArray(columns) && columns.length ? columns : Object.keys(rows?.[0] ?? {});
  const lines = [cols.map(csvCell).join(",")];
  for (const r of Array.isArray(rows) ? rows : []) lines.push(cols.map((c) => csvCell(r?.[c])).join(","));
  return lines.join("\r\n") + "\r\n";
}

/** Entity-mention CSV for one or many docs: `docs = [{ id, title, text, spans }]`. */
export function toEntityCsv(docs) {
  const rows = [];
  for (const d of Array.isArray(docs) ? docs : []) {
    for (const s of Array.isArray(d.spans) ? d.spans : []) {
      rows.push({
        doc_id: d.id,
        doc_title: d.title ?? "",
        type: s.type,
        entity: s.text,
        start: s.start,
        end: s.end,
        score: Number(s.score).toFixed(4),
      });
    }
  }
  return toCsv(rows, ["doc_id", "doc_title", "type", "entity", "start", "end", "score"]);
}

/** Master entity index CSV (deduplicated across all docs). */
export function toIndexCsv(index) {
  return toCsv(
    (Array.isArray(index) ? index : []).map((e) => ({
      type: e.type,
      entity: e.text,
      mentions: e.mentions,
      doc_count: e.docCount,
      docs: e.docs.join(" "),
      variants: e.variants.join(" | "),
      max_score: Number(e.maxScore).toFixed(4),
      mean_score: Number(e.meanScore).toFixed(4),
    })),
    ["type", "entity", "mentions", "doc_count", "docs", "variants", "max_score", "mean_score"],
  );
}

/** Whitespace/punctuation word tokenizer with offsets (CoNLL export granularity). */
export function wordTokenize(text) {
  const src = String(text ?? "");
  const out = [];
  const re = /[\p{L}\p{M}\p{N}]+(?:['’][\p{L}]+)*|[^\s\p{L}\p{M}\p{N}]/gu;
  let m;
  while ((m = re.exec(src)) !== null) out.push({ text: m[0], start: m.index, end: m.index + m[0].length });
  return out;
}

/**
 * CoNLL-2003-style BIO export (token TAB tag, blank line between sentences, -DOCSTART- per doc),
 * derived from the SAME filtered spans the page rendered. IOB2: first token of every span is B-.
 */
export function toConllBio(docs) {
  const lines = [];
  for (const d of Array.isArray(docs) ? docs : []) {
    lines.push("-DOCSTART-\tO", "");
    const spans = (Array.isArray(d.spans) ? d.spans : []).slice().sort((a, b) => a.start - b.start);
    const sentences = splitSentences(d.text);
    for (const sent of sentences) {
      const toks = wordTokenize(sent.text).map((t) => ({ ...t, start: t.start + sent.start, end: t.end + sent.start }));
      if (!toks.length) continue;
      let prevSpan = null;
      for (const t of toks) {
        const span = spans.find((s) => t.start < s.end && t.end > s.start) || null;
        let tag = "O";
        if (span) tag = `${span === prevSpan ? "I" : "B"}-${span.type}`;
        prevSpan = span;
        lines.push(`${t.text}\t${tag}`);
      }
      lines.push("");
    }
  }
  return lines.join("\n");
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      generator: "webai.show · DistilBERT-NER",
      upstreamModel: UPSTREAM_MODEL,
      onnx: ONNX_MODEL_ID,
      license: LICENSE_NAME,
      runtime: "Transformers.js 3.7.5 · WASM q8",
      ...payload,
    },
    null,
    2,
  );
}

// ── 11. Sentence co-occurrence network + layouts ─────────────────────────────

/**
 * Build an entity co-occurrence graph: entities (deduped by type + casefolded text) are nodes;
 * two entities mentioned in the same sentence share an edge weighted by the number of sentences.
 */
export function buildCooccurrence(text, spans, { types = null } = {}) {
  const src = String(text ?? "");
  const sentences = splitSentences(src);
  const allow = types instanceof Set ? types : Array.isArray(types) ? new Set(types) : null;
  const nodes = new Map();
  const edges = new Map();
  const sentenceEntities = sentences.map(() => new Set());
  for (const s of Array.isArray(spans) ? spans : []) {
    if (allow && !allow.has(s.type)) continue;
    const key = normalizeEntityKey(s.type, s.text);
    if (key.endsWith("::")) continue;
    let n = nodes.get(key);
    if (!n) {
      n = { id: key, type: s.type, text: s.text, mentions: 0, sentences: new Set(), maxScore: 0 };
      nodes.set(key, n);
    }
    n.mentions += 1;
    n.maxScore = Math.max(n.maxScore, s.score ?? 0);
    const si = sentences.findIndex((x) => s.start >= x.start && s.start < x.end);
    if (si >= 0) {
      n.sentences.add(si);
      sentenceEntities[si].add(key);
    }
  }
  sentenceEntities.forEach((set, si) => {
    const ids = [...set].sort();
    for (let a = 0; a < ids.length; a++) {
      for (let b = a + 1; b < ids.length; b++) {
        const k = `${ids[a]}|${ids[b]}`;
        let e = edges.get(k);
        if (!e) {
          e = { id: k, source: ids[a], target: ids[b], weight: 0, sentences: [] };
          edges.set(k, e);
        }
        e.weight += 1;
        e.sentences.push(si);
      }
    }
  });
  const nodeList = [...nodes.values()].map((n) => ({ ...n, sentences: [...n.sentences].sort((a, b) => a - b) }));
  const degree = new Map(nodeList.map((n) => [n.id, 0]));
  for (const e of edges.values()) {
    degree.set(e.source, degree.get(e.source) + e.weight);
    degree.set(e.target, degree.get(e.target) + e.weight);
  }
  for (const n of nodeList) n.degree = degree.get(n.id) || 0;
  nodeList.sort((a, b) => ENTITY_TYPES.indexOf(a.type) - ENTITY_TYPES.indexOf(b.type) || b.mentions - a.mentions || a.text.localeCompare(b.text));
  return { sentences, nodes: nodeList, edges: [...edges.values()] };
}

/** Neighbours of a node id with shared-sentence weights, strongest first. */
export function neighborsOf(graph, id) {
  const out = [];
  for (const e of graph?.edges ?? []) {
    if (e.source === id) out.push({ id: e.target, weight: e.weight, sentences: e.sentences });
    else if (e.target === id) out.push({ id: e.source, weight: e.weight, sentences: e.sentences });
  }
  return out.sort((a, b) => b.weight - a.weight || a.id.localeCompare(b.id));
}

/** Deterministic seeded PRNG (mulberry32) so force layouts are reproducible. */
export function seededRandom(seed = 1) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Lay out graph nodes in a unit box [0,1]² — "circle" (grouped by type around a ring) or "force"
 * (seeded Fruchterman–Reingold). Returns Map(id → {x, y}) with a margin so labels stay in frame.
 */
export function layoutGraph(graph, { mode = "force", iterations = 220, seed = 7, margin = 0.1 } = {}) {
  const nodes = graph?.nodes ?? [];
  const edges = graph?.edges ?? [];
  const pos = new Map();
  const n = nodes.length;
  if (!n) return pos;
  nodes.forEach((node, i) => {
    const ang = (2 * Math.PI * i) / n - Math.PI / 2;
    pos.set(node.id, { x: 0.5 + 0.38 * Math.cos(ang), y: 0.5 + 0.38 * Math.sin(ang) });
  });
  if (mode === "force" && n > 1) {
    const rnd = seededRandom(seed);
    for (const p of pos.values()) {
      p.x += (rnd() - 0.5) * 0.05;
      p.y += (rnd() - 0.5) * 0.05;
    }
    const k = Math.sqrt(1 / n) * 0.75;
    let temp = 0.1;
    for (let it = 0; it < iterations; it++) {
      const disp = new Map(nodes.map((nd) => [nd.id, { x: 0, y: 0 }]));
      for (let a = 0; a < n; a++) {
        for (let b = a + 1; b < n; b++) {
          const pa = pos.get(nodes[a].id);
          const pb = pos.get(nodes[b].id);
          let dx = pa.x - pb.x;
          let dy = pa.y - pb.y;
          let d = Math.hypot(dx, dy);
          if (d < 1e-4) {
            dx = 1e-3;
            dy = 0;
            d = 1e-3;
          }
          const f = (k * k) / d;
          const da = disp.get(nodes[a].id);
          const db = disp.get(nodes[b].id);
          da.x += (dx / d) * f;
          da.y += (dy / d) * f;
          db.x -= (dx / d) * f;
          db.y -= (dy / d) * f;
        }
      }
      for (const e of edges) {
        const pa = pos.get(e.source);
        const pb = pos.get(e.target);
        if (!pa || !pb) continue;
        const dx = pa.x - pb.x;
        const dy = pa.y - pb.y;
        const d = Math.max(1e-4, Math.hypot(dx, dy));
        const f = ((d * d) / k) * Math.min(3, 1 + 0.35 * (e.weight - 1));
        const da = disp.get(e.source);
        const db = disp.get(e.target);
        da.x -= (dx / d) * f;
        da.y -= (dy / d) * f;
        db.x += (dx / d) * f;
        db.y += (dy / d) * f;
      }
      for (const nd of nodes) {
        const p = pos.get(nd.id);
        const dsp = disp.get(nd.id);
        // gentle gravity to centre keeps disconnected components on screen
        dsp.x += (0.5 - p.x) * 0.6 * k;
        dsp.y += (0.5 - p.y) * 0.6 * k;
        const len = Math.max(1e-6, Math.hypot(dsp.x, dsp.y));
        p.x += (dsp.x / len) * Math.min(len, temp);
        p.y += (dsp.y / len) * Math.min(len, temp);
      }
      temp = Math.max(0.004, temp * 0.97);
    }
  }
  // Normalise into [margin, 1 - margin].
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of pos.values()) {
    minX = Math.min(minX, p.x);
    minY = Math.min(minY, p.y);
    maxX = Math.max(maxX, p.x);
    maxY = Math.max(maxY, p.y);
  }
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;
  for (const p of pos.values()) {
    p.x = n === 1 ? 0.5 : margin + ((p.x - minX) / spanX) * (1 - 2 * margin);
    p.y = n === 1 ? 0.5 : margin + ((p.y - minY) / spanY) * (1 - 2 * margin);
  }
  return pos;
}

/** Nearest node to a normalised point within `radius` (unit-box units), or null. */
export function hitTestNode(positions, x, y, radius = 0.05) {
  let best = null;
  let bestD = radius;
  for (const [id, p] of positions ?? []) {
    const d = Math.hypot(p.x - x, p.y - y);
    if (d <= bestD) {
      bestD = d;
      best = id;
    }
  }
  return best;
}

// ── 12. Selective redaction by entity class ──────────────────────────────────

export const REDACTION_MODES = Object.freeze(["tag", "block", "pseudonym"]);

/**
 * Redact chosen entity classes. Modes: "tag" → [PER], "block" → █ repeated to the span length,
 * "pseudonym" → stable numbered placeholders per unique entity ([PER_1], [ORG_2] …).
 * Returns { redactedText, replacements: [{ type, original, replacement, start, end, redactedStart,
 * redactedEnd, score }], count, keptCount }.
 */
export function redactEntities(text, spans, { types = ENTITY_TYPES, mode = "tag" } = {}) {
  const src = String(text ?? "");
  const allow = types instanceof Set ? types : new Set(types ?? []);
  const sorted = filterSpans(spans, {});
  const pseudo = new Map();
  const perTypeCounter = { PER: 0, ORG: 0, LOC: 0, MISC: 0 };
  let out = "";
  let cursor = 0;
  const replacements = [];
  let keptCount = 0;
  for (const s of sorted) {
    if (!allow.has(s.type)) {
      keptCount += 1;
      continue;
    }
    out += src.slice(cursor, s.start);
    let rep;
    if (mode === "block") rep = "█".repeat(Math.max(1, [...s.text].length));
    else if (mode === "pseudonym") {
      const key = normalizeEntityKey(s.type, s.text);
      if (!pseudo.has(key)) {
        perTypeCounter[s.type] = (perTypeCounter[s.type] || 0) + 1;
        pseudo.set(key, `[${s.type}_${perTypeCounter[s.type]}]`);
      }
      rep = pseudo.get(key);
    } else rep = `[${s.type}]`;
    const redactedStart = out.length;
    out += rep;
    replacements.push({
      type: s.type,
      original: s.text,
      replacement: rep,
      start: s.start,
      end: s.end,
      redactedStart,
      redactedEnd: out.length,
      score: s.score,
    });
    cursor = s.end;
  }
  out += src.slice(cursor);
  return { redactedText: out, replacements, count: replacements.length, keptCount };
}

// ── 13. Stage 2 (multi-model) — entity-conditioned zero-shot hypotheses ──────

/** Strip braces so a user entity can never inject an extra `{}` slot into the NLI template. */
export function sanitizeEntityForTemplate(text) {
  return String(text ?? "").replace(/[{}]/g, "").replace(/\s+/g, " ").trim().slice(0, 80);
}

export function roleTemplate(entityText) {
  return `${ROLE_TEMPLATE_PREFIX} ${sanitizeEntityForTemplate(entityText)} is {}.`;
}

export function sentimentTemplate(entityText) {
  return `The sentence is {} about ${sanitizeEntityForTemplate(entityText)}.`;
}

/**
 * Expand Stage 1 spans into Stage 2 NLI jobs: one role job + one sentiment job per entity mention
 * (context = its sentence), plus one topic job per distinct sentence that contains an entity.
 */
export function buildStage2Jobs(text, spans, { role = true, sentiment = true, topic = true, maxEntities = 24 } = {}) {
  const sentences = splitSentences(text);
  const jobs = [];
  const usedSentences = new Set();
  const list = filterSpans(spans, {}).slice(0, maxEntities);
  list.forEach((s, i) => {
    const si = sentences.findIndex((x) => s.start >= x.start && s.start < x.end);
    const sentence = si >= 0 ? sentences[si].text : String(text ?? "");
    if (si >= 0) usedSentences.add(si);
    if (role) {
      jobs.push({
        kind: "role",
        entityIndex: i,
        entity: s.text,
        type: s.type,
        sentenceIndex: si,
        text: sentence,
        labels: [...(ROLE_LABELS[s.type] ?? ROLE_LABELS.MISC)],
        template: roleTemplate(s.text),
        multiLabel: false,
      });
    }
    if (sentiment) {
      jobs.push({
        kind: "sentiment",
        entityIndex: i,
        entity: s.text,
        type: s.type,
        sentenceIndex: si,
        text: sentence,
        labels: [...SENTIMENT_LABELS],
        template: sentimentTemplate(s.text),
        multiLabel: false,
      });
    }
  });
  if (topic) {
    for (const si of [...usedSentences].sort((a, b) => a - b)) {
      jobs.push({
        kind: "topic",
        entityIndex: -1,
        entity: "",
        type: "",
        sentenceIndex: si,
        text: sentences[si].text,
        labels: [...TOPIC_LABELS],
        template: TOPIC_TEMPLATE,
        multiLabel: false,
      });
    }
  }
  return { jobs, entities: list, sentences };
}

/** Fold Stage 2 job results back into per-entity rows + per-sentence topics. */
export function assembleStage2(entities, sentences, results) {
  const rows = entities.map((s, i) => ({
    entityIndex: i,
    entity: s.text,
    type: s.type,
    score: s.score,
    sentenceIndex: -1,
    role: null,
    sentiment: null,
  }));
  const topics = new Map();
  for (const r of Array.isArray(results) ? results : []) {
    const top = r?.labels?.length ? { label: r.labels[0], score: r.scores[0], labels: r.labels, scores: r.scores } : null;
    if (!top) continue;
    if (r.kind === "topic") topics.set(r.sentenceIndex, top);
    else if (rows[r.entityIndex]) {
      rows[r.entityIndex].sentenceIndex = r.sentenceIndex;
      rows[r.entityIndex][r.kind] = top;
    }
  }
  for (const row of rows) row.topic = topics.get(row.sentenceIndex) ?? null;
  return { rows, topics: [...topics.entries()].map(([si, t]) => ({ sentenceIndex: si, sentence: sentences[si]?.text ?? "", ...t })) };
}

// ── 14. Pipeline explainer strip ─────────────────────────────────────────────

export const ARCHITECTURE_STAGES = Object.freeze([
  { label: "WordPiece tokenizer", detail: "Cased 28,996-entry vocabulary splits rare words into ##pieces (Curie → C ##uri ##e)." },
  { label: "DistilBERT encoder", detail: "6 transformer layers (half of BERT-base), 768-d hidden states, ~66M parameters, int8 weights." },
  { label: "Token classifier", detail: "Linear head → 9 logits per WordPiece: O + B-/I- × PER, ORG, LOC, MISC." },
  { label: "Word + BIO merge", detail: "This page folds ##pieces into words, then joins B-/I- runs into entity spans." },
]);
