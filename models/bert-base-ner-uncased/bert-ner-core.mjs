// Pure, browser-free, DOM-free core utilities for BERT-Base Uncased NER.
// Shared across ./worker.js, all 5 ladder routes, and test/bert-base-ner-uncased.test.mjs.
//
// Grounding (verified live against Xenova/bert-base-NER-uncased + Transformers.js 3.7.5):
//   Upstream HF ID : dslim/bert-base-NER-uncased (MIT, google-bert/bert-base-uncased fine-tuned on CoNLL-2003)
//   Browser ONNX   : Xenova/bert-base-NER-uncased (onnx/model_quantized.onnx, q8 WASM)
//   Exact bytes    : 110,124,223 B ONNX + 711,396 B tokenizer.json + 384 B tokenizer_config.json + 1,012 B config.json
//                  = 110,837,015 B (110.84 MB decimal)
//   Tokenizer      : BertTokenizer, do_lower_case: true, vocab_size: 30,522, max_position_embeddings: 512
//   id2label       : 0:O, 1:B-MISC, 2:I-MISC, 3:B-PER, 4:I-PER, 5:B-ORG, 6:I-ORG, 7:B-LOC, 8:I-LOC
//   Multi-model S1 : Xenova/whisper-tiny.en (Apache-2.0, q8 WASM, 40,852,295 B = 40.85 MB, ../whisper-tiny-en/worker.js)

export const SLUG = "bert-base-ner-uncased";
export const UPSTREAM_MODEL = "dslim/bert-base-NER-uncased";
export const ONNX_MODEL_ID = "Xenova/bert-base-NER-uncased";
export const BASE_MODEL = "google-bert/bert-base-uncased";
export const DATASET = "CoNLL-2003 (English, Reuters news)";
export const TASK = "token-classification";
export const DEVICE = "wasm";
export const WASM_DTYPE = "q8";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const WASM_ONNX_BYTES = 110_124_223;
export const WASM_DOWNLOAD_BYTES = 110_837_015;
export const WASM_SIZE_MB = 110.84;
export const PARAMS = "110M";
export const LICENSE_NAME = "MIT";
export const MAX_SEQ_LEN = 512;
export const VOCAB_SIZE = 30522;
export const DO_LOWER_CASE = true;
export const DEFAULT_THRESHOLD = 0.5;
export const DEFAULT_STRATEGY = "simple";
export const STRATEGIES = Object.freeze(["none", "simple", "first", "average", "max"]);

// Stage 1 in Multi-model (reuses ../whisper-tiny-en/worker.js)
export const WHISPER_MODEL_ID = "Xenova/whisper-tiny.en";
export const WHISPER_UPSTREAM_ID = "openai/whisper-tiny.en";
export const WHISPER_DTYPE = "q8";
export const WHISPER_BYTES = 40_852_295;
export const WHISPER_SIZE_MB = 40.85;
export const WHISPER_LICENSE = "Apache-2.0";
export const COMBINED_SIZE_MB = 151.69;

// Exact id2label from Xenova/bert-base-NER-uncased/config.json (verified live).
export const ID2LABEL = Object.freeze({
  0: "O",
  1: "B-MISC",
  2: "I-MISC",
  3: "B-PER",
  4: "I-PER",
  5: "B-ORG",
  6: "I-ORG",
  7: "B-LOC",
  8: "I-LOC",
});
export const NUM_LABELS = 9;

export const LABEL_DESCRIPTIONS = Object.freeze([
  { id: 0, label: "O", meaning: "Outside any named entity" },
  {
    id: 1,
    label: "B-MISC",
    meaning: "Beginning of a miscellaneous entity (nationality, event, work, language)",
  },
  { id: 2, label: "I-MISC", meaning: "Inside / continuation of a miscellaneous entity" },
  { id: 3, label: "B-PER", meaning: "Beginning of a person's name" },
  { id: 4, label: "I-PER", meaning: "Inside / continuation of a person's name" },
  {
    id: 5,
    label: "B-ORG",
    meaning: "Beginning of an organization (company, agency, team, institution)",
  },
  { id: 6, label: "I-ORG", meaning: "Inside / continuation of an organization name" },
  { id: 7, label: "B-LOC", meaning: "Beginning of a location (city, country, region, landmark)" },
  { id: 8, label: "I-LOC", meaning: "Inside / continuation of a location name" },
]);

export const ENTITY_TYPES = Object.freeze(["PER", "ORG", "LOC", "MISC"]);
export const ENTITY_META = Object.freeze({
  PER: {
    type: "PER",
    label: "Person",
    cls: "per",
    hint: "People, named individuals, public figures",
  },
  ORG: {
    type: "ORG",
    label: "Organization",
    cls: "org",
    hint: "Companies, institutions, teams, agencies",
  },
  LOC: {
    type: "LOC",
    label: "Location",
    cls: "loc",
    hint: "Cities, countries, regions, landmarks",
  },
  MISC: {
    type: "MISC",
    label: "Miscellaneous",
    cls: "misc",
    hint: "Nationalities, events, awards, products, works",
  },
});

export const REDACTION_MODES = Object.freeze([
  { id: "tag", label: "[TYPE] tag" },
  { id: "pseudonym", label: "[TYPE_1] pseudonym" },
  { id: "block", label: "█ blocks" },
]);

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "1 · Uncased WordPiece",
    detail:
      "do_lower_case: true folds Original, lowercase, and ALL-CAPS into identical 30,522-vocab token IDs.",
  },
  {
    label: "2 · 12-Layer BERT Encoder",
    detail:
      "110M-parameter bidirectional Transformer (768-d, 12 heads) contextualizes ambiguous words.",
  },
  {
    label: "3 · 9-Way BIO Head",
    detail: "Linear token head scores O + B-/I- for MISC, PER, ORG, LOC per WordPiece (0..8).",
  },
  {
    label: "4 · Subword Aggregation",
    detail: "none keeps raw ## pieces; simple/first/average/max fold subwords into clean spans.",
  },
]);

// ── Grounded presets ─────────────────────────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "voice-asr",
    label: "Voice-ASR Uncased Transcript",
    text:
      "hey alexa remind john smith to call google cloud support in mountain view before visiting the eiffel tower in paris",
  },
  {
    id: "all-caps",
    label: "ALL-CAPS Wire Dispatch",
    text:
      "URGENT WIRE: JANET YELLEN MET CHRISTINE LAGARDE IN FRANKFURT TO DISCUSS THE EUROPEAN CENTRAL BANK AND THE WORLD BANK OUTLOOK.",
  },
  {
    id: "news-lead",
    label: "News Lead",
    text:
      "Marie Curie worked at the Sorbonne in Paris, France, and shared the Nobel Prize in Physics with Pierre Curie.",
  },
  {
    id: "tech-release",
    label: "Tech Release Note",
    text:
      "mozilla and cloudflare shipped new webassembly benchmarks in amsterdam with contributions from linus torvalds and the linux foundation.",
  },
  {
    id: "mixed-chat",
    label: "Mixed Chat Thread",
    text:
      "did microsoft azure or amazon web services reply about the dublin outage? theresa may and sarah chen are still in london.",
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "curie",
    label: "Curie · Sorbonne",
    text: "Marie Curie worked at the Sorbonne in Paris, France.",
  },
  {
    id: "cupertino",
    label: "Cupertino · WordPiece split",
    text: "apple announced new silicon in cupertino, california with tim cook.",
  },
  {
    id: "card",
    label: "Model-card example",
    text: "My name is Sarah and I live in London",
  },
  {
    id: "khatri",
    label: "Hyphenated OOV name",
    text: "dr. xavier-khatri spoke at cern in zurich about the nobel symposium.",
  },
]);

export const PRACTICAL_CORPUS = Object.freeze([
  {
    id: "asr-01",
    title: "asr-voicemail-01",
    text:
      "hi this is maria gonzalez calling from acme robotics in austin texas please ask david kim to call me back",
  },
  {
    id: "wire-02",
    title: "wire-dispatch-02",
    text:
      "DISPATCH: REUTERS REPORTS THAT SONY AND NINTENDO EXPANDED OPERATIONS IN TOKYO AND OSAKA.",
  },
  {
    id: "ticket-03",
    title: "support-chat-03",
    text:
      "customer elena rostova says her stripe invoice from london failed after migrating to google cloud in frankfurt",
  },
  {
    id: "log-04",
    title: "incident-log-04",
    text:
      "2026-11-28 alert: failover from aws dublin cluster to azure amsterdam completed by engineer priya patel",
  },
  {
    id: "asr-05",
    title: "meeting-note-05",
    text:
      "action item for thomas muller: send the european union compliance brief to geneva before monday",
  },
]);

export const WILD_PROBE_PAIRS = Object.freeze([
  {
    id: "apple",
    label: "Apple (fruit vs Apple Inc.)",
    trapA: {
      caption: "Lowercase fruit context",
      text: "i ate a fresh red apple after lunch in seattle.",
      expectNote: '"apple" should stay O (common fruit); only "seattle" is LOC.',
    },
    trapB: {
      caption: "Lowercase tech-company context",
      text: "apple announced a new silicon chip in cupertino california.",
      expectNote: '"apple" flips to B-ORG purely from surrounding lowercase verbs/places.',
    },
  },
  {
    id: "may",
    label: "May (month vs Theresa May)",
    trapA: {
      caption: "Calendar month context",
      text: "the conference starts on may 14 in london.",
      expectNote: '"may" stays O (month); "london" is LOC.',
    },
    trapB: {
      caption: "Full person name context",
      text: "theresa may spoke in parliament in london.",
      expectNote: '"theresa may" merges into PER alongside LOC "london".',
    },
  },
  {
    id: "paris",
    label: "Paris (city vs Paris Hilton)",
    trapA: {
      caption: "Travel city context",
      text: "we flew to paris for the weekend.",
      expectNote: '"paris" tags as B-LOC.',
    },
    trapB: {
      caption: "Person surname context",
      text: "paris hilton attended the gala in los angeles.",
      expectNote: '"paris hilton" flips to B-PER I-PER; "los angeles" is LOC.',
    },
  },
  {
    id: "amazon",
    label: "Amazon (rainforest vs retailer)",
    trapA: {
      caption: "Geography / rainforest context",
      text: "heavy rain fell over the amazon rainforest in brazil.",
      expectNote: '"amazon" tags as B-LOC next to "rainforest" and "brazil".',
    },
    trapB: {
      caption: "Corporate logistics context",
      text: "amazon opened a logistics hub near seattle.",
      expectNote: '"amazon" flips to B-ORG next to "logistics hub" and "seattle".',
    },
  },
  {
    id: "asr-no-punct",
    label: "ASR punctuation loss vs punctuated",
    trapA: {
      caption: "Punctuation-free ASR stream",
      text:
        "hey alexa remind john smith to call google cloud support in mountain view before friday",
      expectNote:
        "Zero capitals and zero punctuation: uncased context still separates ORG, PER, and LOC.",
    },
    trapB: {
      caption: "Punctuated cased transcript",
      text:
        "Hey Alexa, remind John Smith to call Google Cloud support in Mountain View before Friday.",
      expectNote:
        "With do_lower_case=true, capitalization adds zero information; only commas change tokenization.",
    },
  },
  {
    id: "oov-hashtag",
    label: "Typos, hashtags & OOV hyphenation",
    trapA: {
      caption: "Social handle + hashtag + hyphenated OOV name",
      text: "dr. xavier-khatri tweeted #openai and @huggingface from zurich yesterday!!",
      expectNote:
        "Hyphenated surname splits into WordPieces (k ##hat ##ri) while #openai / @huggingface stress OOV boundaries.",
    },
    trapB: {
      caption: "Spaced & spelled-out variant",
      text: "dr. xavier khatri tweeted openai and hugging face from zurich yesterday.",
      expectNote: "Removing #/@ markers often raises organization recall.",
    },
  },
]);

// Reuse existing rights-cleared audio clips from models/whisper-speech-to-text/ (never copy/bundle new WAVs).
export const AUDIO_PRESETS = Object.freeze([
  {
    id: "jfk",
    label: "JFK inaugural (11.0 s · Public domain)",
    shortLabel: "JFK inaugural (11.0 s)",
    url: new URL("../whisper-speech-to-text/jfk.wav", import.meta.url).href,
    attribution:
      "John F. Kennedy inaugural address (20 Jan 1961, public domain U.S. government work)",
    reference:
      "And so, my fellow Americans: ask not what your country can do for you, ask what you can do for your country.",
  },
  {
    id: "libri",
    label: "LibriSpeech Robin Hood (4.9 s · CC BY 4.0)",
    shortLabel: "LibriSpeech (4.9 s)",
    url:
      new URL("../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav", import.meta.url).href,
    attribution: "LibriSpeech test-clean 61-70968-0000 (OpenSLR SLR12, CC BY 4.0)",
    reference:
      "He began a confused complaint against the wizard, who had vanished behind the curtain on the left.",
  },
]);

// ── Numeric & label helpers ──────────────────────────────────────────────────

export function parseBioLabel(label) {
  const raw = String(label ?? "O").trim();
  const m = /^([BI])-(PER|ORG|LOC|MISC)$/.exec(raw);
  if (m) return { raw, bioTag: m[1], entityType: m[2] };
  return { raw: raw === "O" ? "O" : raw, bioTag: "O", entityType: "O" };
}

export function softmax(values) {
  const arr = Array.from(values ?? [], Number);
  if (!arr.length) return [];
  let max = -Infinity;
  for (const v of arr) {
    if (Number.isFinite(v) && v > max) max = v;
  }
  if (!Number.isFinite(max)) return arr.map(() => 0);
  const exps = arr.map((v) => (Number.isFinite(v) ? Math.exp(v - max) : 0));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((v) => v / sum);
}

export function argmax(values) {
  let best = -1;
  let bestVal = -Infinity;
  const arr = Array.from(values ?? []);
  for (let i = 0; i < arr.length; i++) {
    if (Number.isFinite(arr[i]) && arr[i] > bestVal) {
      bestVal = arr[i];
      best = i;
    }
  }
  return best;
}

export function countNonFinite(values) {
  let n = 0;
  for (const v of values || []) {
    if (!Number.isFinite(Number(v))) n += 1;
  }
  return n;
}

function clamp01(x) {
  const n = Number(x);
  if (!Number.isFinite(n)) return 0;
  return Math.min(1, Math.max(0, n));
}

export function parseFiniteThreshold(raw, fallback = DEFAULT_THRESHOLD) {
  const n = Number(raw);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(0.99, Math.max(0.0, n));
}

export function typeMassFromProbs(probs, id2label = ID2LABEL) {
  const out = { O: 0, PER: 0, ORG: 0, LOC: 0, MISC: 0 };
  const arr = Array.isArray(probs) ? probs : [];
  for (let i = 0; i < arr.length; i++) {
    const { entityType } = parseBioLabel(id2label[i]);
    out[entityType] = (out[entityType] || 0) + (Number.isFinite(arr[i]) ? arr[i] : 0);
  }
  return out;
}

// ── Uncased WordPiece → original-text character offset alignment ─────────────

function stripAccents(s) {
  return String(s).normalize("NFD").replace(/[\u0300-\u036f]/g, "");
}

function buildNormMap(src) {
  let norm = "";
  const starts = [];
  const ends = [];
  let i = 0;
  for (const ch of src) {
    const len = ch.length;
    const stripped = stripAccents(ch).toLowerCase();
    const piece = stripped.length ? stripped : ch.toLowerCase();
    for (const c of piece) {
      norm += c;
      starts.push(i);
      ends.push(i + len);
    }
    i += len;
  }
  return { norm, starts, ends };
}

/**
 * Align uncased WordPiece tokens (`{ entity, score, index, word }`) back to the original source
 * string (which may be cased, ALL-CAPS, or lowercase). Recovers exact `[start, end)` and original
 * `surface` substring.
 */
export function alignTokensToText(rawTokens, text) {
  const src = String(text ?? "");
  const lowerSrc = src.toLowerCase();
  const norm = buildNormMap(src);
  const list = Array.isArray(rawTokens) ? rawTokens : [];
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
      const lowPiece = piece.toLowerCase();
      let at = -1;
      if (lowerSrc.startsWith(lowPiece, cursor)) {
        at = cursor;
      } else if (!isSubword) {
        let j = cursor;
        while (j < src.length && /\s/.test(src[j])) j += 1;
        if (lowerSrc.startsWith(lowPiece, j)) at = j;
        else at = lowerSrc.indexOf(lowPiece, cursor);
      } else {
        at = lowerSrc.indexOf(lowPiece, cursor);
      }

      if (at >= 0) {
        start = at;
        end = at + piece.length;
      } else {
        const normPiece = stripAccents(lowPiece);
        let normCursor = norm.starts.findIndex((s) => s >= cursor);
        if (normCursor < 0) normCursor = norm.norm.length;
        const nAt = norm.norm.indexOf(normPiece, normCursor);
        if (nAt >= 0 && normPiece.length) {
          start = norm.starts[nAt];
          end = norm.ends[nAt + normPiece.length - 1];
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

// ── Chunking for inputs exceeding 512 WordPieces ─────────────────────────────

export function splitSentences(text) {
  const src = String(text ?? "");
  if (!src.trim()) return [];
  const out = [];
  const re = /[^.!?\n]+(?:[.!?]+|\n|$)/g;
  let m;
  while ((m = re.exec(src)) !== null) {
    const raw = m[0];
    const lead = raw.search(/\S/);
    if (lead < 0) continue;
    const trimmed = raw.slice(lead).replace(/\s+$/, "");
    out.push({
      text: trimmed,
      start: m.index + lead,
      end: m.index + lead + trimmed.length,
    });
  }
  return out.length
    ? out
    : [{ text: src.trim(), start: src.search(/\S/), end: src.trimEnd().length }];
}

export function chunkText(text, { maxChars = 1400 } = {}) {
  const src = String(text ?? "");
  if (!src.trim()) return [];
  if (src.length <= maxChars) return [{ text: src, start: 0, end: src.length }];
  const sents = splitSentences(src);
  const chunks = [];
  let curStart = null;
  let curEnd = 0;

  const pushSlice = (start, end) => {
    if (end > start) chunks.push({ text: src.slice(start, end), start, end });
  };

  for (const s of sents) {
    if (s.end - s.start > maxChars) {
      if (curStart != null) {
        pushSlice(curStart, curEnd);
        curStart = null;
      }
      let pos = s.start;
      while (pos < s.end) {
        let end = Math.min(s.end, pos + maxChars);
        if (end < s.end) {
          const sp = src.lastIndexOf(" ", end);
          if (sp > pos + Math.floor(maxChars * 0.5)) end = sp;
        }
        pushSlice(pos, end);
        pos = end;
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
      pushSlice(curStart, curEnd);
      curStart = s.start;
      curEnd = s.end;
    }
  }
  if (curStart != null) pushSlice(curStart, curEnd);
  return chunks;
}

export function shiftOffsets(items, offset) {
  if (!offset) return (items || []).map((x) => ({ ...x }));
  return (items || []).map((x) => ({
    ...x,
    start: x.start != null ? x.start + offset : null,
    end: x.end != null ? x.end + offset : null,
  }));
}

// ── WordPiece → word grouping + BIO aggregation strategies ───────────────────

function labelFromProbs(probs, id2label) {
  const idx = argmax(probs);
  return { label: id2label[idx] ?? "O", score: probs[idx] ?? 0 };
}

/**
 * Group aligned WordPiece tokens into orthographic words according to strategy:
 *   - "none":    do not merge `##` pieces — each token is its own unit
 *   - "simple":  collapse `##` continuations onto the word using mean token score (HF simple style)
 *   - "first":   first sub-token's BIO label & score governs the whole word
 *   - "max":     highest-confidence sub-token governs the word
 *   - "average": average full 9-way softmax distributions across `##` pieces, then argmax
 */
export function groupWordPieces(
  alignedTokens,
  { strategy = DEFAULT_STRATEGY, id2label = ID2LABEL } = {},
) {
  const list = Array.isArray(alignedTokens) ? alignedTokens : [];
  if (strategy === "none") {
    return list.map((t, idx) => ({
      wordIndex: idx,
      start: t.start,
      end: t.end,
      text: t.surface ?? t.piece ?? t.word,
      pieces: [t],
      label: t.entity,
      bioTag: t.bioTag,
      entityType: t.entityType,
      score: clamp01(t.score),
      strategy: "none",
      disagreement: false,
    }));
  }

  const words = [];
  let cur = null;
  const flush = () => {
    if (cur) words.push(cur);
    cur = null;
  };
  for (const t of list) {
    const attaches = cur && t.isSubword &&
      (t.start == null || cur.end == null || t.start === cur.end);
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
      for (const p of pieces) {
        if (p.score > best.score) best = p;
      }
      label = best.entity;
      score = best.score;
    } else if (strategy === "average") {
      const withProbs = pieces.every((p) => Array.isArray(p.probs) && p.probs.length);
      if (withProbs) {
        const n = pieces[0].probs.length;
        const avg = new Array(n).fill(0);
        for (const p of pieces) {
          for (let i = 0; i < n; i++) avg[i] += p.probs[i] / pieces.length;
        }
        const r = labelFromProbs(avg, id2label);
        label = r.label;
        score = r.score;
      } else {
        usedStrategy = "first";
      }
    } else if (strategy === "simple") {
      // HF "simple": first non-O piece sets the entity tag if the first piece is O, otherwise first piece;
      // word score is the arithmetic mean across pieces.
      const nonO = pieces.find((p) => p.entityType !== "O") || first;
      label = first.entityType !== "O" ? first.entity : nonO.entity;
      score = pieces.reduce((acc, p) => acc + p.score, 0) / (pieces.length || 1);
    }

    const parsed = parseBioLabel(label);
    const types = new Set(pieces.map((p) => p.entityType));
    return {
      wordIndex: wi,
      start: w.start,
      end: w.end,
      text: pieces.map((p) => p.surface ?? p.piece).join(""),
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
 * Merge BIO-tagged units into entity spans.
 * When `strategy === "none"`, every non-O token stays an unmerged raw span so users can inspect
 * exact WordPiece fragmentation vs aggregated spans.
 */
export function bioMerge(units, text, { joinZeroGap = true, allowMerge = true } = {}) {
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
    if (!allowMerge) {
      close();
      spans.push(finalizeSpan({ type: u.entityType, start: u.start, end: u.end, units: [u] }, src));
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
    if (s && s.type in counts) counts[s.type] += 1;
  }
  return counts;
}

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
  const allSpans = bioMerge(words, src, {
    joinZeroGap: strategy !== "none",
    allowMerge: strategy !== "none",
  });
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

export function regroupEntities(
  alignedTokens,
  text,
  { strategy = DEFAULT_STRATEGY, id2label = ID2LABEL } = {},
) {
  const words = groupWordPieces(alignedTokens, { strategy, id2label });
  const allSpans = bioMerge(words, text, {
    joinZeroGap: strategy !== "none",
    allowMerge: strategy !== "none",
  });
  return {
    words,
    allSpans,
    disagreements: words.filter((w) => w.disagreement).length,
  };
}

// ── Case invariance analysis (Basics) ────────────────────────────────────────

export const CASE_VARIANTS = Object.freeze([
  { id: "original", label: "Original case" },
  { id: "lower", label: "all lowercase" },
  { id: "upper", label: "ALL CAPS" },
]);

export function makeCaseVariant(text, variantId) {
  const src = String(text ?? "");
  if (variantId === "lower") return src.toLowerCase();
  if (variantId === "upper") return src.toUpperCase();
  return src;
}

/**
 * Compare Original, all lowercase, and ALL CAPS runs on BERT-Base Uncased NER.
 * Checks token ID identity, max logit delta, and casefolded entity span parity.
 */
export function analyzeCaseInvariance(variantRuns) {
  const ref = variantRuns?.original;
  const refIds = ref?.inputIds || [];
  const refSpans = (ref?.spans || []).map((s) => `${s.type}:${s.text.toLowerCase()}`);

  return CASE_VARIANTS.map((v) => {
    const run = variantRuns?.[v.id] || {};
    const ids = run.inputIds || [];
    const spans = run.spans || [];
    const spanKeys = spans.map((s) => `${s.type}:${s.text.toLowerCase()}`);
    const idsIdentical = refIds.length > 0 &&
      ids.length === refIds.length &&
      ids.every((x, i) => x === refIds[i]);
    const spansIdentical = spanKeys.length === refSpans.length &&
      spanKeys.every((x, i) => x === refSpans[i]);

    let maxLogitDiff = 0;
    if (Array.isArray(ref?.headLogits) && Array.isArray(run.headLogits)) {
      const len = Math.min(ref.headLogits.length, run.headLogits.length);
      for (let i = 0; i < len; i++) {
        const d = Math.abs(Number(ref.headLogits[i]) - Number(run.headLogits[i]));
        if (Number.isFinite(d) && d > maxLogitDiff) maxLogitDiff = d;
      }
    }

    return {
      id: v.id,
      label: v.label,
      tokenCount: ids.length,
      entityCount: spans.length,
      idsIdentical,
      spansIdentical,
      maxLogitDiff,
      ms: run.ms ?? 0,
    };
  });
}

// ── Selective redaction & deduplicated corpus index ──────────────────────────

export function redactEntities(
  text,
  spans,
  { enabledTypes = ENTITY_TYPES, mode = "tag" } = {},
) {
  const src = String(text ?? "");
  const allow = enabledTypes instanceof Set ? enabledTypes : new Set(enabledTypes || []);
  const sorted = (Array.isArray(spans) ? spans : [])
    .filter((s) =>
      s && allow.has(s.type) && Number.isFinite(s.start) && Number.isFinite(s.end) &&
      s.end > s.start
    )
    .slice()
    .sort((a, b) => a.start - b.start);

  const pseudoIds = new Map();
  const typeCounters = { PER: 0, ORG: 0, LOC: 0, MISC: 0 };
  const replacements = [];
  let cursor = 0;
  let redactedText = "";

  for (const s of sorted) {
    if (s.start < cursor) continue;
    redactedText += src.slice(cursor, s.start);
    const original = src.slice(s.start, s.end);
    let replacement = `[${s.type}]`;
    if (mode === "block") {
      replacement = "█".repeat(Math.max(3, Math.min(18, original.length)));
    } else if (mode === "pseudonym") {
      const key = `${s.type}:${original.trim().toLowerCase()}`;
      if (!pseudoIds.has(key)) {
        typeCounters[s.type] = (typeCounters[s.type] || 0) + 1;
        pseudoIds.set(key, `[${s.type}_${typeCounters[s.type]}]`);
      }
      replacement = pseudoIds.get(key);
    }
    redactedText += replacement;
    replacements.push({
      index: replacements.length + 1,
      type: s.type,
      original,
      replacement,
      start: s.start,
      end: s.end,
      score: s.score,
    });
    cursor = s.end;
  }
  redactedText += src.slice(cursor);

  return {
    mode,
    redactedText,
    redactedCount: replacements.length,
    replacements,
  };
}

export function normalizeEntityKey(text, type) {
  return `${type}::${String(text ?? "").trim().replace(/\s+/g, " ").toLowerCase()}`;
}

export function buildEntityIndex(docs) {
  const map = new Map();
  for (const d of Array.isArray(docs) ? docs : []) {
    for (const s of Array.isArray(d.spans) ? d.spans : []) {
      const key = normalizeEntityKey(s.text, s.type);
      let entry = map.get(key);
      if (!entry) {
        entry = {
          key,
          type: s.type,
          text: s.text.trim(),
          mentions: 0,
          docIds: new Set(),
          variants: new Set(),
          scores: [],
        };
        map.set(key, entry);
      }
      entry.mentions += 1;
      entry.docIds.add(d.id);
      entry.variants.add(s.text.trim());
      entry.scores.push(Number(s.score) || 0);
    }
  }
  return [...map.values()]
    .map((e) => ({
      key: e.key,
      type: e.type,
      text: e.text,
      mentions: e.mentions,
      docCount: e.docIds.size,
      docs: [...e.docIds],
      variants: [...e.variants],
      maxScore: Math.max(...e.scores),
      meanScore: e.scores.reduce((a, b) => a + b, 0) / (e.scores.length || 1),
    }))
    .sort((a, b) =>
      b.mentions - a.mentions || b.maxScore - a.maxScore || a.text.localeCompare(b.text)
    );
}

// ── Ragged-safe RFC 4180 CSV & multi-file batch parser ───────────────────────

/**
 * Ragged-safe RFC 4180 CSV parser: handles quoted fields, doubled quotes (`""`), embedded
 * newlines (LF/CRLF), BOM stripping, and uneven column counts per row without crashing.
 */
export function parseRfc4180Csv(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
  if (!src.trim()) return [];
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
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
      continue;
    }

    if (ch === '"' && cell.length === 0) {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && src[i + 1] === "\n") i += 1;
      row.push(cell);
      if (row.some((v) => v.trim().length > 0)) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    if (row.some((v) => v.trim().length > 0)) rows.push(row);
  }
  return rows;
}

const TEXT_COL_CANDIDATES = [
  "text",
  "transcript",
  "message",
  "body",
  "content",
  "note",
  "log",
  "utterance",
  "summary",
];
const ID_COL_CANDIDATES = ["id", "doc_id", "ticket_id", "call_id", "row_id"];
const TITLE_COL_CANDIDATES = ["title", "subject", "source", "channel", "name"];

/**
 * Parse uploaded `.csv` (ragged-safe with header/column auto-detection), `.json`, `.md`, or `.txt`
 * into normalized batch documents `[{ id, title, text }]` plus `meta` (detected format/column).
 */
export function parseBatchUpload(content, filename = "batch.txt", { maxDocs = 200 } = {}) {
  const name = String(filename ?? "batch.txt");
  const ext = (/\.([a-z0-9]+)$/i.exec(name)?.[1] || "txt").toLowerCase();
  const base = name.replace(/\.[^.]+$/, "").replace(/[^\w.-]+/g, "-").slice(0, 32) || "doc";
  const raw = String(content ?? "");
  if (!raw.trim()) throw new Error(`“${name}” is empty.`);

  let docs = [];
  let detectedColumn = null;
  let format = ext;

  if (ext === "csv") {
    format = "csv";
    const rows = parseRfc4180Csv(raw);
    if (!rows.length) throw new Error(`CSV “${name}” has no non-empty rows.`);
    const header = rows[0].map((c) => String(c ?? "").trim().toLowerCase());
    let textCol = header.findIndex((h) => TEXT_COL_CANDIDATES.includes(h));
    const idCol = header.findIndex((h) => ID_COL_CANDIDATES.includes(h));
    const titleCol = header.findIndex((h) => TITLE_COL_CANDIDATES.includes(h));
    const hasKnownHeader = textCol >= 0 || idCol >= 0 || titleCol >= 0;
    const looksHeader = hasKnownHeader ||
      (rows.length > 1 && rows[0].every((c) => String(c).trim().length < 36));
    const body = looksHeader ? rows.slice(1) : rows;
    if (!body.length) throw new Error(`CSV “${name}” has a header row but zero data rows.`);

    if (textCol < 0) {
      let maxCols = 0;
      for (const r of rows) {
        if (r.length > maxCols) maxCols = r.length;
      }
      let bestCol = 0;
      let bestScore = -1;
      for (let c = 0; c < maxCols; c++) {
        const total = body.reduce((acc, r) => acc + String(r[c] ?? "").trim().length, 0);
        if (total > bestScore) {
          bestScore = total;
          bestCol = c;
        }
      }
      textCol = bestCol;
      detectedColumn = looksHeader && rows[0][textCol]
        ? rows[0][textCol].trim()
        : `column ${textCol + 1}`;
    } else {
      detectedColumn = rows[0][textCol].trim();
    }

    docs = body
      .map((r, i) => {
        const text = String(r[textCol] ?? "").trim();
        if (!text) return null;
        return {
          id: idCol >= 0 && r[idCol] ? String(r[idCol]).trim() : `${base}-${i + 1}`,
          title: titleCol >= 0 && r[titleCol]
            ? String(r[titleCol]).trim()
            : `${base} · row ${i + 1}`,
          text,
        };
      })
      .filter(Boolean);
  } else if (ext === "json") {
    format = "json";
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (err) {
      throw new Error(`Invalid JSON in “${name}”: ${err?.message ?? err}`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : parsed?.documents || parsed?.records || parsed?.items || parsed?.notes || [parsed];
    docs = (Array.isArray(list) ? list : [list])
      .map((item, i) => {
        if (typeof item === "string" && item.trim()) {
          return { id: `${base}-${i + 1}`, title: `${base} · item ${i + 1}`, text: item.trim() };
        }
        if (item && typeof item === "object") {
          let txt = "";
          for (const k of TEXT_COL_CANDIDATES) {
            if (typeof item[k] === "string" && item[k].trim()) {
              txt = item[k].trim();
              break;
            }
          }
          if (!txt) return null;
          return {
            id: String(item.id ?? `${base}-${i + 1}`),
            title: String(item.title ?? item.subject ?? `${base} · item ${i + 1}`),
            text: txt,
          };
        }
        return null;
      })
      .filter(Boolean);
  } else if (ext === "md" || ext === "markdown") {
    format = "markdown";
    const lines = raw.replace(/\r\n?/g, "\n").split("\n");
    let heading = "";
    let buf = [];
    const flush = () => {
      const body = buf.join(" ").replace(/[*_`]+([^`*_]+)[*_`]+/g, "$1").trim();
      buf = [];
      if (body) {
        docs.push({
          id: `${base}-${docs.length + 1}`,
          title: heading || `${base} · section ${docs.length + 1}`,
          text: body,
        });
      }
    };
    for (const line of lines) {
      const h = /^#{1,6}\s+(.+)$/.exec(line.trim());
      if (h) {
        flush();
        heading = h[1].trim();
      } else if (!line.trim()) {
        flush();
      } else {
        buf.push(line.trim().replace(/^[-*]\s+/, ""));
      }
    }
    flush();
  } else {
    format = "text";
    const parts = /^\s*-{3,}\s*$/m.test(raw) ? raw.split(/^\s*-{3,}\s*$/m) : raw.split(/\r?\n/);
    docs = parts
      .map((p) => p.replace(/\s+/g, " ").trim())
      .filter(Boolean)
      .map((text, i) => ({
        id: `${base}-${i + 1}`,
        title: `${base} · line ${i + 1}`,
        text,
      }));
  }

  if (!docs.length) throw new Error(`No non-empty documents found in “${name}”.`);
  return {
    format,
    detectedColumn,
    docs: docs.slice(0, maxDocs),
  };
}

// ── Formula-safe CSV & JSON exports ──────────────────────────────────────────

/** OWASP CSV-injection safe cell: prefix `'` before leading `= + - @ TAB CR` and quote as needed. */
export function csvCell(value) {
  let s = value == null ? "" : String(value);
  if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  if (/[",\r\n]/.test(s) || /^\s|\s$/.test(s)) s = `"${s.replace(/"/g, '""')}"`;
  return s;
}

/** Always emits explicit header row even when `rows.length === 0`. */
export function toCsv(rows, columns) {
  const cols = Array.isArray(columns) && columns.length ? columns : Object.keys(rows?.[0] ?? {});
  if (!cols.length) return "";
  const lines = [cols.map(csvCell).join(",")];
  for (const r of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((c) => csvCell(r?.[c])).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export const ENTITY_CSV_COLUMNS = Object.freeze([
  "doc_id",
  "doc_title",
  "type",
  "entity",
  "start",
  "end",
  "score",
]);

export function toEntityCsv(docs) {
  const rows = [];
  for (const d of Array.isArray(docs) ? docs : []) {
    for (const s of Array.isArray(d.spans) ? d.spans : []) {
      rows.push({
        doc_id: d.id ?? "",
        doc_title: d.title ?? "",
        type: s.type,
        entity: s.text,
        start: s.start,
        end: s.end,
        score: Number(s.score ?? 0).toFixed(4),
      });
    }
  }
  return toCsv(rows, ENTITY_CSV_COLUMNS);
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      generator: "webai.show · BERT-Base Uncased NER",
      upstreamModel: UPSTREAM_MODEL,
      onnxModel: ONNX_MODEL_ID,
      license: LICENSE_NAME,
      runtime: "Transformers.js 3.7.5 · WASM q8",
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

// ── Knowledge Graph builder (Multi-model: Voice → Uncased Entities Graph) ───

export function buildKnowledgeGraph(text, spans) {
  const src = String(text ?? "");
  const list = Array.isArray(spans) ? spans : [];
  const sentences = splitSentences(src);

  const nodeMap = new Map();
  for (const s of list) {
    const key = normalizeEntityKey(s.text, s.type);
    let node = nodeMap.get(key);
    if (!node) {
      node = {
        id: key,
        type: s.type,
        label: s.text.trim(),
        mentions: 0,
        maxScore: 0,
        sentences: new Set(),
      };
      nodeMap.set(key, node);
    }
    node.mentions += 1;
    node.maxScore = Math.max(node.maxScore, Number(s.score) || 0);
    const sIdx = sentences.findIndex((sent) => s.start >= sent.start && s.end <= sent.end);
    node.sentences.add(sIdx >= 0 ? sIdx : 0);
  }

  const nodes = [...nodeMap.values()]
    .map((n) => ({ ...n, sentences: [...n.sentences] }))
    .sort((a, b) => b.mentions - a.mentions || a.label.localeCompare(b.label));

  const edgeMap = new Map();
  const bucketCount = Math.max(1, sentences.length);
  for (let si = 0; si < bucketCount; si++) {
    const inSent = nodes.filter((n) => n.sentences.includes(si));
    for (let i = 0; i < inSent.length; i++) {
      for (let j = i + 1; j < inSent.length; j++) {
        const a = inSent[i];
        const b = inSent[j];
        const eKey = a.id < b.id ? `${a.id}|${b.id}` : `${b.id}|${a.id}`;
        let edge = edgeMap.get(eKey);
        if (!edge) {
          edge = {
            source: a.id < b.id ? a.id : b.id,
            target: a.id < b.id ? b.id : a.id,
            weight: 0,
            sentenceIndices: [],
          };
          edgeMap.set(eKey, edge);
        }
        edge.weight += 1;
        edge.sentenceIndices.push(si);
      }
    }
  }

  const edges = [...edgeMap.values()];

  // Deterministic circular-by-type layout in normalized [0, 1] space
  const total = nodes.length;
  const positionedNodes = nodes.map((n, idx) => {
    const angle = total > 0 ? (idx / total) * Math.PI * 2 - Math.PI / 2 : 0;
    const radius = total === 1 ? 0 : 0.34;
    return {
      ...n,
      x: 0.5 + radius * Math.cos(angle),
      y: 0.5 + radius * Math.sin(angle),
    };
  });

  return {
    nodes: positionedNodes,
    edges,
    sentenceCount: sentences.length,
  };
}
