// TinyFix — Pure Zero-DOM Core Module (models/tinyfix/)
// Houses grounded paperweight/tinyfix model specifications (verified from HF API & LICENSE),
// the MIT-licensed bidirectional GRU preprocessing, 80k-word flat Trie + QWERTY keyboard-aware
// typo cost engine, candidate margin & confidence ranking, inline <del>/<ins> diff segmentation,
// safe file upload validation, adversarial stress-matrix scoring, Before/After Stage 2
// DistilBERT SST-2 comparison math, and OWASP formula-safe CSV/JSON/TXT exports.
//
// Zero DOM access anywhere in this module so Node 22 unit tests and Web Workers can import it directly.

// ── 1. Grounded Model Specifications, Budgets, Revisions & Licenses ──────────

export const TINYFIX_SLUG = "tinyfix";
export const TINYFIX_MODEL_ID = "paperweight/tinyfix";
export const TINYFIX_REVISION = "5b1491e3e3a59ca75a51a952912ca1200b172d87";
export const TINYFIX_TASK = "text2text-generation";
export const TINYFIX_BACKEND = "wasm";
export const TINYFIX_RUNTIME = "onnxruntime-web";
export const TINYFIX_ORT_VERSION = "1.21.0";
export const TINYFIX_DTYPE = "quint8";
export const TINYFIX_LICENSE = "MIT";
export const TINYFIX_LICENSE_SPDX = "mit";

export const TINYFIX_ONNX_FILE = "wrong-word.onnx";
export const TINYFIX_VOCAB_FILE = "wrong-word-vocab.txt";
export const TINYFIX_CONFUSIONS_FILE = "wrong-word-confusions.txt";
export const TINYFIX_WORDS_FILE = "words.txt";

// Exact byte sizes verified live via https://huggingface.co/api/models/paperweight/tinyfix?blobs=true
export const TINYFIX_ONNX_BYTES = 2_092_692;
export const TINYFIX_VOCAB_BYTES = 171_815;
export const TINYFIX_CONFUSIONS_BYTES = 2_908;
export const TINYFIX_WORDS_BYTES = 1_282_042;
export const TINYFIX_TOTAL_BYTES =
  TINYFIX_ONNX_BYTES + TINYFIX_VOCAB_BYTES + TINYFIX_CONFUSIONS_BYTES + TINYFIX_WORDS_BYTES; // 3,549,457 B
export const TINYFIX_ONNX_MB = 2.09;
export const TINYFIX_SIZE_MB = 3.55; // 3.55 MB decimal (3.39 MiB)

export const ARCHITECTURE = Object.freeze({
  className: "BidirectionalGRUContextualScorer",
  onnxFile: TINYFIX_ONNX_FILE,
  parameters: "1.9M",
  embeddingDim: 64,
  hiddenSize: 256,
  vocabSize: 20_000,
  lexiconWords: 80_000,
  confusionGroups: 160,
  leftWindow: 16,
  rightWindow: 4,
  maxNeighbors: 8,
  candidateSlots: 9,
  specialTokens: Object.freeze(["<pad>", "<unk>", "<num>", "<start>", "<name>"]),
  trainingWords: "120M (70M FineWeb-Edu + 50M SmolTalk + OpenAssistant)",
});

// Stage 2 built text model for multi-model/ (reusing models/distilbert-base-uncased-finetuned-sst-2-english/worker.js)
export const STAGE2_SLUG = "distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_UPSTREAM_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_MODEL_ID = "Xenova/distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_TASK = "text-classification";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 68.29;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_SIZE_MB = Number((TINYFIX_SIZE_MB + STAGE2_SIZE_MB).toFixed(2)); // 71.84 MB

export const MAX_UPLOAD_BYTES = 512 * 1024; // 512 KB plain-text / Markdown cap
export const ALLOWED_UPLOAD_EXT_RE = /\.(txt|md|markdown|log|csv)$/i;

// ── 2. Bidirectional GRU Constants & Ranking Parameters ──────────────────────

export const TINYFIX_LEFT_WINDOW = 16;
export const TINYFIX_RIGHT_WINDOW = 4;
export const TINYFIX_MAX_NEIGHBORS = 8;
export const TINYFIX_CANDIDATES = 9;
export const TINYFIX_PAD = 0;
export const TINYFIX_UNK = 1;
export const TINYFIX_NUM = 2;
export const TINYFIX_START = 3;
export const TINYFIX_NAME = 4;
export const TINYFIX_SPECIAL_TOKENS = 5;

export const TINYFIX_MODES = Object.freeze({
  careful: Object.freeze({
    id: "careful",
    label: "Careful",
    threshold: 5,
    costWeight: 0.5,
    note: "~1 wrong edit per 2,000 words",
  }),
  eager: Object.freeze({
    id: "eager",
    label: "Eager",
    threshold: 3,
    costWeight: 1.5,
    note: "Higher catch rate on subtle real-word slips",
  }),
});

export const DEFAULT_TINYFIX_MODE = "eager";
export const DEFAULT_CONFIDENCE_THRESHOLD = 0.70;
export const MIN_CONFIDENCE_THRESHOLD = 0.50;
export const MAX_CONFIDENCE_THRESHOLD = 0.99;

export const SPELLING_WITH_MODEL_WEIGHTS = Object.freeze({
  frequency: 0.5,
  context: 0.25,
  keepCost: 10,
  minConfidence: 0.50,
});

const MAX_KNOWN_MIXUP_COST = 1.5;
const KNOWN_MIXUP_BONUS = 1;
const OTHER_WORD_PENALTY = 1;
const INFLECTION_PENALTY = 1;
const INFLECTION_ENDINGS = new Set(["", "s", "es", "d", "ed", "ing", "r", "er", "ly"]);
const MIN_STEM = 3;

const TINYFIX_TOKEN_RE = /[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:[.,]\d+)*|\n|[^\s\w]/g;
const SENTENCE_OPENERS = new Set([".", "!", "?", ":", '"']);
const LOWER_WORD_RE = /^[a-z]+(?:'[a-z]+)?$/;
const LISTED_WORD_RE = /^[A-Za-z]+(?:'[A-Za-z]+)?$/;
export const PROSE_WORD_RE = /[A-Za-z']+/g;
const FENCED_CODE_RE = /```[\s\S]*?(?:```|$)/g;
const INLINE_CODE_RE = /`[^`\n]*(?:`|$)/gm;
export const NOT_PROSE_RE = /[@/\\_#\d]|\.\w/;

const CONTRACTIONS = new Map(
  Object.entries({
    arent: "aren't",
    cant: "can't",
    couldnt: "couldn't",
    didnt: "didn't",
    doesnt: "doesn't",
    dont: "don't",
    hadnt: "hadn't",
    hasnt: "hasn't",
    havent: "haven't",
    im: "I'm",
    isnt: "isn't",
    ive: "I've",
    shouldnt: "shouldn't",
    thats: "that's",
    theres: "there's",
    theyre: "they're",
    theyve: "they've",
    wasnt: "wasn't",
    werent: "weren't",
    weve: "we've",
    whats: "what's",
    wont: "won't",
    wouldnt: "wouldn't",
    youre: "you're",
    youve: "you've",
  }),
);

const BRITISH_OUR_ENDING =
  /(.{2,})our(s|ed|ing|ite|ites|ful|able|ably|less|hood|hoods|ly|ist|ists|er|ers)?$/;
const BRITISH_ISE_ENDING = /(is|ys)(e|es|ed|ing|er|ers|ation|ations|able)$/;
const BRITISH_DOUBLED_L =
  /^(un|re|mis|pre)?(travel|cancel|model|label|signal|fuel|level|total|marvel|counsel|jewel|tunnel|channel|shovel|dial|equal|quarrel|rival|panel|funnel|pencil|spiral|trial)l(ed|ing|er|ers|or|ors)$/;
const BRITISH_DOUBLED_L_ENDING = /ll(ed|ing|er|ers|or|ors|ist|ists|ous)$/;
const BRITISH_RE_ENDING = /([^aeiou])re(s|d)?$/;
const BRITISH_DIGRAPH = /(ae|oe)/;
const BRITISH_WORDS = new Set(
  (
    "theatre centre centred metre litre fibre calibre sombre spectre defence offence licence pretence " +
    "catalogue analogue programme judgement ageing aluminium fulfil enrol skilful wilful jewellery tyre " +
    "grey mould moulding plough sceptical sceptic cheque kerb draught manoeuvre paediatric anaesthetic " +
    "foetus oestrogen moustache pyjamas storey acknowledgement instalment distil instil appal whisky enquiry amongst whilst"
  )
    .split(" ")
    .flatMap((w) => [w, `${w}s`]),
);

const NEWER_WORDS = new Set(
  (
    "https emoji todo selfie hashtag livestream chatbot vlog vlogger influencer fintech covid podcaster " +
    "blogger unfollow unfriend retweet screenshare webinar onboarding offboarding skincare smartwatch earbud " +
    "airpod wifi bluetooth async runtime frontend backend dataset username login logout signup checkout " +
    "touchscreen spreadsheet workflow timeline toolbar dropdown popup tooltip codebase repo config dev devops " +
    "cybersecurity crypto kombucha matcha ramen udon pho bao boba poke quinoa kale hummus falafel tahini " +
    "sriracha kimchi gochujang tofu tempeh seitan acai chia granola brunch latte cappuccino espresso macchiato " +
    "americano frappe smoothie barista crema robusta arabica croissant focaccia ciabatta brioche sourdough " +
    "gelato prosecco charcuterie hygge wellness mindfulness hangry yeet meme binge rewatch preorder crowdfund " +
    "carpool rideshare staycation glamping bae vibe vibes ghosting doomscroll doomscrolling cringe adulting " +
    "newsprint copyediting slop redpen tinyfix wasm webgpu onnx"
  )
    .split(" ")
    .flatMap((w) => [w, `${w}s`]),
);

const KEYBOARD_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"];
const VOWELS = new Set("aeiou");
const TYPO_COSTS = {
  swap: 1.2,
  doubledKey: 1.2,
  adjacentKey: 1.6,
  vowelForVowel: 2,
  extraNearbyKey: 1.8,
  missedKey: 2.4,
  extraKey: 3,
  wrongKey: 3.4,
  firstLetterPenalty: 1.5,
};

const KEYBOARD_NEIGHBORS = (() => {
  const map = new Map();
  KEYBOARD_ROWS.forEach((row, rIdx) => {
    [...row].forEach((key, kIdx) => {
      const near = new Set();
      for (const [or, sh] of [
        [rIdx, -1],
        [rIdx, 1],
        [rIdx - 1, 0],
        [rIdx - 1, 1],
        [rIdx + 1, -1],
        [rIdx + 1, 0],
      ]) {
        const other = KEYBOARD_ROWS[or]?.[kIdx + sh];
        if (other) near.add(other);
      }
      map.set(key, near);
    });
  });
  return map;
})();

const isNearbyKey = (a, b) => Boolean(a && b && KEYBOARD_NEIGHBORS.get(a)?.has(b));

// ── 3. QWERTY Typo Cost, Compact Flat-Array WordTrie & Tokenization ──────────

export function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

/** QWERTY keyboard-aware weighted Damerau-Levenshtein distance (lower = more likely slip). */
export function typoCost(typed, intended) {
  const rows = typed.length + 1;
  const cols = intended.length + 1;
  const table = Array.from({ length: rows }, () => new Array(cols).fill(0));
  const startPen = (pos) => (pos === 0 ? TYPO_COSTS.firstLetterPenalty : 0);
  const subCost = (a, b) => {
    if (isNearbyKey(a, b)) return TYPO_COSTS.adjacentKey;
    if (VOWELS.has(a) && VOWELS.has(b)) return TYPO_COSTS.vowelForVowel;
    return TYPO_COSTS.wrongKey;
  };
  const extraCost = (str, pos) => {
    const k = str[pos];
    if (k === str[pos - 1] || k === str[pos + 1]) return TYPO_COSTS.doubledKey;
    if (isNearbyKey(k, str[pos - 1]) || isNearbyKey(k, str[pos + 1])) return TYPO_COSTS.extraNearbyKey;
    return TYPO_COSTS.extraKey;
  };
  const missCost = (str, pos) =>
    str[pos] === str[pos - 1] ? TYPO_COSTS.doubledKey : TYPO_COSTS.missedKey;

  for (let r = 1; r < rows; r++) table[r][0] = table[r - 1][0] + extraCost(typed, r - 1) + startPen(r - 1);
  for (let c = 1; c < cols; c++) table[0][c] = table[0][c - 1] + missCost(intended, c - 1) + startPen(c - 1);

  for (let r = 1; r < rows; r++) {
    for (let c = 1; c < cols; c++) {
      const tk = typed[r - 1];
      const ik = intended[c - 1];
      const fl = startPen(Math.min(r, c) - 1);
      const rep = tk === ik ? 0 : subCost(tk, ik) + fl;
      let best = Math.min(
        table[r - 1][c] + extraCost(typed, r - 1) + fl,
        table[r][c - 1] + missCost(intended, c - 1) + fl,
        table[r - 1][c - 1] + rep,
      );
      if (r > 1 && c > 1 && tk === intended[c - 2] && typed[r - 2] === ik) {
        best = Math.min(best, table[r - 2][c - 2] + TYPO_COSTS.swap);
      }
      table[r][c] = best;
    }
  }
  return table[rows - 1][cols - 1];
}

/** Compact flat-array Trie supporting bounded Damerau-Levenshtein search (1-2 edits). */
export class WordTrie {
  constructor(words = []) {
    this.character = [0];
    this.firstChild = [-1];
    this.nextSibling = [-1];
    this.wordIndex = [-1];
    for (let i = 0; i < words.length; i++) {
      this.insert(words[i], i);
    }
  }

  insert(word, index) {
    let node = 0;
    for (let i = 0; i < word.length; i++) {
      const code = word.charCodeAt(i);
      let child = this.firstChild[node];
      while (child !== -1 && this.character[child] !== code) {
        child = this.nextSibling[child];
      }
      if (child === -1) {
        child = this.character.length;
        this.character.push(code);
        this.firstChild.push(-1);
        this.nextSibling.push(this.firstChild[node]);
        this.wordIndex.push(-1);
        this.firstChild[node] = child;
      }
      node = child;
    }
    this.wordIndex[node] = index;
  }

  search(query, maxEdits) {
    const typed = new Uint16Array(query.length);
    for (let i = 0; i < query.length; i++) typed[i] = query.charCodeAt(i);
    const width = typed.length + 1;
    const matches = [];

    const walk = (node, prevCode, row, rowBefore) => {
      for (let child = this.firstChild[node]; child !== -1; child = this.nextSibling[child]) {
        const code = this.character[child];
        const next = new Uint8Array(width);
        next[0] = row[0] + 1;
        let smallest = next[0];
        for (let col = 1; col < width; col++) {
          const sub = row[col - 1] + (typed[col - 1] === code ? 0 : 1);
          let val = Math.min(row[col] + 1, next[col - 1] + 1, sub);
          const isSwap =
            rowBefore && col > 1 && typed[col - 1] === prevCode && typed[col - 2] === code;
          if (isSwap) val = Math.min(val, rowBefore[col - 2] + 1);
          next[col] = val;
          if (val < smallest) smallest = val;
        }
        const dist = next[width - 1];
        if (this.wordIndex[child] !== -1 && dist <= maxEdits) {
          matches.push({ index: this.wordIndex[child], distance: dist });
        }
        if (smallest <= maxEdits) walk(child, code, next, row);
      }
    };

    const init = Uint8Array.from({ length: width }, (_, col) => col);
    walk(0, -1, init, null);
    return matches;
  }
}

export function isSentenceStart(textBefore) {
  return /(^|[.!?:\n]\s*|^\s*[-*•]\s+|["“]\s*)$/.test(textBefore);
}

export function matchCase(typed, replacement) {
  if (!typed || !replacement) return replacement;
  const isCap = typed[0] !== typed[0].toLowerCase();
  return isCap ? replacement[0].toUpperCase() + replacement.slice(1) : replacement;
}

export function applyFixedRule(word) {
  if (word === "i") return "I";
  const lower = word.toLowerCase();
  const contraction = CONTRACTIONS.get(lower);
  if (!contraction) return null;
  return contraction.startsWith("I") ? contraction : matchCase(word, contraction);
}

export function isNewerWord(lower) {
  return NEWER_WORDS.has(lower);
}

export function isBritishSpelling(lower, isKnown) {
  if (BRITISH_WORDS.has(lower)) return true;
  if (BRITISH_DOUBLED_L.test(lower)) return true;
  const withOr = lower.replace(BRITISH_OUR_ENDING, "$1or$2");
  if (withOr !== lower && isKnown(withOr)) return true;
  const singleL = lower.replace(BRITISH_DOUBLED_L_ENDING, "l$1");
  if (singleL !== lower && isKnown(singleL)) return true;
  if (lower.length >= 5) {
    const withEr = lower.replace(
      BRITISH_RE_ENDING,
      (_, before, ending = "") => `${before}er${ending === "d" ? "ed" : ending}`,
    );
    if (withEr !== lower && isKnown(withEr)) return true;
  }
  if (lower.length >= 7 && BRITISH_DIGRAPH.test(lower) && isKnown(lower.replace(BRITISH_DIGRAPH, "e"))) {
    return true;
  }
  if (lower.length < 7) return false;
  const withZ = lower.replace(
    BRITISH_ISE_ENDING,
    (_, stem, ending) => `${stem === "is" ? "iz" : "yz"}${ending}`,
  );
  return withZ !== lower && isKnown(withZ);
}

export function isCheckable(word, textBefore) {
  if (word.length < 3 || !/^[A-Za-z]+$/.test(word)) return false;
  if (word === word.toUpperCase()) return false;
  if (/[A-Z]/.test(word.slice(1))) return false;
  const isCap = word[0] !== word[0].toLowerCase();
  if (isCap && !isSentenceStart(textBefore)) return false;
  const prevTok = textBefore.trimEnd().split(/\s/).pop() ?? "";
  return !/[/@\\_#]|\.\w/.test(prevTok);
}

export function differsOnlyInEnding(first, second) {
  let shared = 0;
  while (shared < Math.min(first.length, second.length) && first[shared] === second[shared]) {
    shared += 1;
  }
  for (let stem = shared; stem >= MIN_STEM; stem--) {
    if (INFLECTION_ENDINGS.has(first.slice(stem)) && INFLECTION_ENDINGS.has(second.slice(stem))) {
      return true;
    }
  }
  return false;
}

export function tokenizeForTinyfix(text, startsSentence) {
  const tokens = [];
  for (const raw of String(text || "").replaceAll("’", "'").match(TINYFIX_TOKEN_RE) ?? []) {
    if (raw === "\n") {
      if (tokens.length > 0 && !SENTENCE_OPENERS.has(tokens[tokens.length - 1])) tokens.push(".");
      continue;
    }
    const prev = tokens[tokens.length - 1];
    const atStart = prev === undefined ? startsSentence : SENTENCE_OPENERS.has(prev);
    const isPronoun = raw === "I" || raw.startsWith("I'");
    tokens.push(/^[A-Z]/.test(raw) && !atStart && !isPronoun ? "<name>" : raw.toLowerCase());
  }
  return tokens;
}

export function padLeftIds(ids, length) {
  if (ids.length >= length) return ids.slice(-length);
  return [...new Array(length - ids.length).fill(TINYFIX_PAD), ...ids];
}

export function parseWordList(text) {
  const out = [];
  for (const line of String(text || "").split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const parts = trimmed.split(/\s+/);
    if (parts.length >= 2) {
      const count = Number(parts[1]);
      if (parts[0] && Number.isFinite(count)) out.push({ word: parts[0], count });
    }
  }
  return out;
}

export function findCodeRanges(text) {
  const src = String(text || "");
  const ranges = [];
  let masked = src;
  for (const m of src.matchAll(FENCED_CODE_RE)) {
    const start = m.index;
    const end = start + m[0].length;
    ranges.push([start, end]);
    masked = masked.slice(0, start) + " ".repeat(end - start) + masked.slice(end);
  }
  for (const m of masked.matchAll(INLINE_CODE_RE)) {
    ranges.push([m.index, m.index + m[0].length]);
  }
  return ranges;
}

export function tokenAround(text, from, to) {
  let start = from;
  while (start > 0 && !/\s/.test(text[start - 1])) start -= 1;
  let end = to;
  while (end < text.length && !/\s/.test(text[end])) end += 1;
  return text.slice(start, end);
}

export function isListedWord(word) {
  return LISTED_WORD_RE.test(word);
}

export function isLowerWord(token) {
  return LOWER_WORD_RE.test(token);
}

// ── 4. Candidate Scoring, Margin Softmax & Confidence Thresholding ───────────

/** Ranks out-of-vocabulary spelling candidates combining edit cost, corpus frequency, and GRU gain. */
export function pickSpellingCandidate(candidates, weights = SPELLING_WITH_MODEL_WEIGHTS) {
  if (!candidates || candidates.length === 0) return null;
  const scored = candidates.map((c) => ({
    word: c.word,
    score: -c.cost + weights.frequency * c.logFrequency + weights.context * c.contextGain,
    cost: c.cost,
    contextGain: c.contextGain,
  }));
  const best = scored.reduce((top, entry) => (entry.score > top.score ? entry : top));
  const total = scored.reduce(
    (sum, entry) => sum + Math.exp(entry.score - best.score),
    Math.exp(-weights.keepCost - best.score),
  );
  const confidence = 1 / total;
  return confidence >= weights.minConfidence ? { ...best, confidence, scored } : null;
}

/**
 * Ranks contextual real-word swap candidates using TinyFix's exact margin & penalty formula.
 */
export function rankWrongWordCandidates(typedWord, candidateItems, modeId = DEFAULT_TINYFIX_MODE) {
  const settings = TINYFIX_MODES[modeId] || TINYFIX_MODES.eager;
  const lower = String(typedWord || "").toLowerCase();
  const typedHasMixups = candidateItems.some((c) => c.isKnownMixup);

  const ranked = candidateItems
    .map((item) => {
      const effectiveCost = item.isKnownMixup ? Math.min(item.cost, MAX_KNOWN_MIXUP_COST) : item.cost;
      let val = item.margin - settings.costWeight * effectiveCost;
      if (item.isKnownMixup) {
        val += KNOWN_MIXUP_BONUS;
      } else {
        let penalty = typedHasMixups ? OTHER_WORD_PENALTY : 0;
        if (differsOnlyInEnding(lower, item.word)) penalty += INFLECTION_PENALTY;
        val -= penalty;
      }
      const prob = 1 / (1 + Math.exp(-item.margin));
      return {
        ...item,
        effectiveCost: Number(effectiveCost.toFixed(2)),
        value: Number(val.toFixed(3)),
        confidence: Number(prob.toFixed(4)),
      };
    })
    .sort((a, b) => b.value - a.value);

  const best = ranked[0] || null;
  const accepted = best && best.value >= settings.threshold ? best : null;
  return { ranked, best, accepted, settings };
}

/** Numerically stable softmax over candidate raw GRU logits (preserves 0 NaN count). */
export function computeCandidateSoftmax(candidates) {
  const list = Array.isArray(candidates) ? candidates : [];
  if (list.length === 0) return [];
  let maxLogit = -Infinity;
  for (const c of list) {
    if (Number.isFinite(c.logit) && c.logit > maxLogit) maxLogit = c.logit;
  }
  if (!Number.isFinite(maxLogit)) {
    return list.map((c) => ({ ...c, prob: 0 }));
  }
  const exps = list.map((c) => (Number.isFinite(c.logit) ? Math.exp(c.logit - maxLogit) : 0));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return list.map((c, idx) => ({
    ...c,
    prob: Number((exps[idx] / sum).toFixed(4)),
  }));
}

/** Filters real GRU fixes cleanly against the user's live confidence threshold slider. */
export function filterFixesByConfidence(fixes, minConfidence = DEFAULT_CONFIDENCE_THRESHOLD) {
  const cutoff = clamp(Number(minConfidence) || DEFAULT_CONFIDENCE_THRESHOLD, MIN_CONFIDENCE_THRESHOLD, MAX_CONFIDENCE_THRESHOLD);
  const applied = [];
  const suppressed = [];
  for (const fx of fixes || []) {
    const conf = Number.isFinite(fx?.confidence) ? fx.confidence : 0;
    if (conf >= cutoff) applied.push(fx);
    else suppressed.push(fx);
  }
  return { cutoff, applied, suppressed };
}

/**
 * Applies accepted non-overlapping fixes to source text and returns structured diff segments
 * suitable for zero-innerHTML <del>/<ins> DOM rendering.
 */
export function applyFixesToText(sourceText, fixes = []) {
  const src = String(sourceText || "");
  const sorted = [...(fixes || [])]
    .filter((f) => Number.isInteger(f?.from) && Number.isInteger(f?.to) && f.to > f.from && f.from >= 0 && f.to <= src.length)
    .sort((a, b) => a.from - b.from || b.to - a.to);

  const segments = [];
  let cleanedText = "";
  let cursor = 0;

  for (const fx of sorted) {
    if (fx.from < cursor) continue;
    if (fx.from > cursor) {
      const plain = src.slice(cursor, fx.from);
      segments.push({ kind: "plain", text: plain });
      cleanedText += plain;
    }
    segments.push({
      kind: "edit",
      id: fx.id,
      original: src.slice(fx.from, fx.to),
      replacement: fx.replacement,
      fix: fx,
    });
    cleanedText += fx.replacement;
    cursor = fx.to;
  }

  if (cursor < src.length) {
    const tail = src.slice(cursor);
    segments.push({ kind: "plain", text: tail });
    cleanedText += tail;
  }

  return { cleanedText, segments };
}

export function countWords(text) {
  const matches = String(text || "").match(/[A-Za-z0-9]+(?:'[A-Za-z]+)?/g);
  return matches ? matches.length : 0;
}

// ── 5. Safe File Validation & Text Extraction ────────────────────────────────

/** Validates uploaded plain-text/Markdown files, surfacing explicit errors for binaries/invalid formats. */
export function validateUploadFile({ name = "", size = 0, text = "" } = {}) {
  const filename = String(name || "").trim();
  if (!filename || !ALLOWED_UPLOAD_EXT_RE.test(filename)) {
    return {
      ok: false,
      error: `Unsupported file "${filename || "unknown"}". Please upload a plain-text or Markdown document (.txt, .md, .markdown, .log, .csv).`,
      text: "",
    };
  }
  if (Number(size) > MAX_UPLOAD_BYTES) {
    return {
      ok: false,
      error: `File "${filename}" exceeds the ${Math.round(MAX_UPLOAD_BYTES / 1024)} KB browser proof cap (${(size / 1024).toFixed(1)} KB).`,
      text: "",
    };
  }
  const raw = String(text ?? "");
  if (raw.includes("\u0000")) {
    return {
      ok: false,
      error: `File "${filename}" appears to contain binary null bytes rather than UTF-8 plain text.`,
      text: "",
    };
  }
  const normalized = raw.replace(/\r\n?/g, "\n").trim();
  if (!normalized) {
    return {
      ok: false,
      error: `File "${filename}" is empty — provide at least one sentence of English prose.`,
      text: "",
    };
  }
  return { ok: true, error: "", text: normalized };
}

// ── 6. Curated Presets Across All 5 Rungs ────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  Object.freeze({
    id: "homophones-harbor",
    label: "Homophones & Context",
    summary: "Mixes real-word traps (form/from, their/there, to/too, your/you're) with a clean control ('fill out the form').",
    text: "I got a letter form the harbor clerk before dawn. Their is no return address on the envelope, only a date stamp in blue ink. Please fill out the form and return it before noon, because I am to tired to recieve another late manifest. I think your right about the missing cargo.",
  }),
  Object.freeze({
    id: "swapped-letters",
    label: "Swapped-Letter Typos",
    summary: "Classic QWERTY transpositions, doubled keys, and dropped vowels re-ranked by left GRU context.",
    text: "We definately need to seperate teh final draft before we accomodate another revision. The enginer noticed that the sensor occured twice in the log and could not beleive how fast it recovered.",
  }),
  Object.freeze({
    id: "clean-control",
    label: "Clean Control (Quiet Test)",
    summary: "Correct English with valid 'form', 'their', 'too', and 'brake/break' — verifies TinyFix stays quiet.",
    text: "Please fill out the form and leave it on their desk before five. The weather is calm and their house is quiet at this hour. The inspector checked whether the brass brake would break under load.",
  }),
  Object.freeze({
    id: "tech-markdown",
    label: "Prose + Code Blocks",
    summary: "Fenced code, inline identifiers, and URLs stay untouched while surrounding prose typos are corrected.",
    text: "Run `const form = parseArgs(argv)` and check https://webai.show/models/tinyfix/ before shipping. Their is a small typo in the release note form yesterday's build, and we dont want users to recieve broken instructions.\n\n```js\nconst recieve = (form, their) => form + their;\n```",
  }),
]);

export const BASICS_MINIMAL_PAIRS = Object.freeze([
  Object.freeze({
    id: "form-from",
    title: "form ↔ from",
    targetWord: "form",
    explanation: "With 'a letter … the harbor', the bidirectional GRU strongly prefers 'from'; with 'fill out the … before noon', it keeps 'form'.",
    contextA: Object.freeze({
      label: "Context A (expects 'from')",
      left: "I got a letter",
      right: "the harbor clerk today",
      expectedTop: "from",
    }),
    contextB: Object.freeze({
      label: "Context B (expects 'form')",
      left: "Please fill out the",
      right: "and sign at bottom",
      expectedTop: "form",
    }),
  }),
  Object.freeze({
    id: "their-there",
    title: "their ↔ there ↔ they're",
    targetWord: "their",
    explanation: "Right context ('is no return address') flips 'their' to 'there'; possessive right context ('house is quiet') keeps 'their'.",
    contextA: Object.freeze({
      label: "Context A (expects 'there')",
      left: "Before dawn,",
      right: "is no return address",
      expectedTop: "there",
    }),
    contextB: Object.freeze({
      label: "Context B (expects 'their')",
      left: "The weather is calm and",
      right: "house is quiet tonight",
      expectedTop: "their",
    }),
  }),
  Object.freeze({
    id: "to-too",
    title: "to ↔ too",
    targetWord: "to",
    explanation: "Adjective degree context ('I am … tired to work') flips 'to' to 'too'; infinitive context ('we need … finish') keeps 'to'.",
    contextA: Object.freeze({
      label: "Context A (expects 'too')",
      left: "After the night shift I am",
      right: "tired to drive home",
      expectedTop: "too",
    }),
    contextB: Object.freeze({
      label: "Context B (expects 'to')",
      left: "After the meeting we need",
      right: "drive back before dark",
      expectedTop: "to",
    }),
  }),
  Object.freeze({
    id: "your-youre",
    title: "your ↔ you're",
    targetWord: "your",
    explanation: "Predicate context ('I think … right about') flips 'your' to 'you're'; noun phrase ('bring … umbrella') keeps 'your'.",
    contextA: Object.freeze({
      label: "Context A (expects 'you're')",
      left: "After reading the report I think",
      right: "right about the delay",
      expectedTop: "you're",
    }),
    contextB: Object.freeze({
      label: "Context B (expects 'your')",
      left: "Before leaving the office grab",
      right: "notebook off the desk",
      expectedTop: "your",
    }),
  }),
  Object.freeze({
    id: "its-its",
    title: "its ↔ it's",
    targetWord: "its",
    explanation: "Clause predicate ('I think … time we left') flips 'its' to 'it's'; possessive ('lost … signal') keeps 'its'.",
    contextA: Object.freeze({
      label: "Context A (expects 'it's')",
      left: "Look at the clock, I think",
      right: "time to head home",
      expectedTop: "it's",
    }),
    contextB: Object.freeze({
      label: "Context B (expects 'its')",
      left: "The old radio slowly lost",
      right: "signal in the tunnel",
      expectedTop: "its",
    }),
  }),
]);

export const PRACTICAL_STARTERS = Object.freeze([
  Object.freeze({
    id: "doc-memo",
    title: "Harbor Operations Memo",
    category: "Operations",
    text: "We recieved a notice form the port authority this morning. Their is a scheduled inspection at pier four, so crews are to busy to offload extra pallets before noon. Please fill out the form cleanly.",
  }),
  Object.freeze({
    id: "doc-support",
    title: "Customer Support Reply",
    category: "Support",
    text: "Thank you for reaching out. I think your right that the invoice date looked confusing, and we definately apologize for teh delay. We cant reissue the badge untill the courier scans the parcel.",
  }),
  Object.freeze({
    id: "doc-release",
    title: "Engineering Release Note",
    category: "Engineering",
    text: "This patch fixes a cache race form v2.4 while leaving `const form = loadConfig()` untouched. Their is no migration required; run `npm run gate` and verify https://webai.show/models/tinyfix/ loads cleanly.",
  }),
  Object.freeze({
    id: "doc-dispatch",
    title: "Field Inspection Dispatch",
    category: "Editorial",
    text: "The sensor team checked weather the steel beam shifted overnight, and its clear the bolt held firm. No damage occured during the storm, and their instruments remained calibrated.",
  }),
]);

export const WILD_STRESS_BUCKETS = Object.freeze([
  Object.freeze({
    id: "homophones",
    title: "1 · Classic Homophone Traps",
    goal: "High recall on real-word contextual mix-ups",
    text: "I got a message form the desk. Their is no spare key, and I am to tired to wait. I think your right that its time to leave.",
    expectedFixes: Object.freeze([
      { original: "form", replacement: "from" },
      { original: "Their", replacement: "There" },
      { original: "to", replacement: "too" },
      { original: "your", replacement: "you're" },
      { original: "its", replacement: "it's" },
    ]),
    protectedTokens: Object.freeze([]),
  }),
  Object.freeze({
    id: "keyboard-swaps",
    title: "2 · QWERTY Adjacency & Swaps",
    goal: "Recover 1-edit transpositions and neighbor-key slips",
    text: "We need teh updated ledger to recieve every seperate shipment before friday, becuase clients wont wait untill monday.",
    expectedFixes: Object.freeze([
      { original: "teh", replacement: "the" },
      { original: "recieve", replacement: "receive" },
      { original: "seperate", replacement: "separate" },
      { original: "becuase", replacement: "because" },
      { original: "wont", replacement: "won't" },
      { original: "untill", replacement: "until" },
    ]),
    protectedTokens: Object.freeze([]),
  }),
  Object.freeze({
    id: "double-typos",
    title: "3 · Double-Typo & Distance-2 Stress",
    goal: "Test 2-edit lexicon recovery vs honest silence on extreme garble",
    text: "The team will accomodate the new enviroment once the goverment review is definately complete, even if xqzvplm stays garbled.",
    expectedFixes: Object.freeze([
      { original: "accomodate", replacement: "accommodate" },
      { original: "enviroment", replacement: "environment" },
      { original: "goverment", replacement: "government" },
      { original: "definately", replacement: "definitely" },
    ]),
    protectedTokens: Object.freeze(["xqzvplm"]),
  }),
  Object.freeze({
    id: "code-protection",
    title: "4 · Code, URLs & Identifiers Guard",
    goal: "Zero false edits inside fenced code, inline backticks, URLs, camelCase, and acronyms",
    text: "Keep `const recieve = formData.get('their')`, https://api.webai.show/form/recieve, getUserForm, HTTP, JSON, WASM, and `teh_var` intact.\n\n```js\nfunction seperateForm(their) { return their + ' form'; }\n```",
    expectedFixes: Object.freeze([]),
    protectedTokens: Object.freeze(["recieve", "formData", "their", "getUserForm", "HTTP", "JSON", "WASM", "seperateForm"]),
  }),
  Object.freeze({
    id: "clean-british-jargon",
    title: "5 · Clean Prose, UK Spelling & Modern Jargon",
    goal: "Zero false positives on valid 'form'/'their', British spellings, and newer tech/food terms",
    text: "Please fill out the form at their theatre centre and check the colour of the catalogue. Our frontend dataset runs async in wasm while we sip matcha and kombucha.",
    expectedFixes: Object.freeze([]),
    protectedTokens: Object.freeze(["form", "their", "theatre", "centre", "colour", "catalogue", "frontend", "dataset", "async", "wasm", "matcha", "kombucha"]),
  }),
]);

export const MULTIMODEL_PRESETS = Object.freeze([
  Object.freeze({
    id: "review-positive-noisy",
    label: "Noisy Praise Review",
    domain: "Product Review",
    note: "Heavy misspellings fragment DistilBERT's WordPiece tokens ('absolutly', 'briliant', 'wonderfull', 'recieve') — TinyFix collapses fragments and sharpens sentiment.",
    text: "This headphones set is absolutly briliant and wonderfull form start to finish. I couldnt beleive how fast we recieved teh order, and their support team was truely fantastic.",
  }),
  Object.freeze({
    id: "review-negative-noisy",
    label: "Noisy Defect Complaint",
    domain: "Support Ticket",
    note: "Garbled complaint terms ('terible', 'experiance', 'dissaster', 'completly', 'recieve') disrupt subwords — TinyFix restores clean lexical cues.",
    text: "What a terible experiance form day one. The parcel arrived completly broken, their is no refund button, and I am to frustated to recieve another automated reply.",
  }),
  Object.freeze({
    id: "review-subtle-mixup",
    label: "Homophone Context Review",
    domain: "Hospitality",
    note: "Real-word swaps ('form/from', 'to/too', 'your/you're', 'its/it's') look like valid words to naive spellcheckers; TinyFix repairs them before sentiment scoring.",
    text: "We walked home form the bistro feeling to happy to complain. I think your going to love the sourdough, and its clearly the best kitchen in town.",
  }),
  Object.freeze({
    id: "review-clean-baseline",
    label: "Clean Baseline (Control)",
    domain: "Control",
    note: "Clean review with valid 'form' and 'their' — TinyFix leaves it untouched so Before and After sentiment match identically.",
    text: "Their customer team reviewed the claim form promptly and issued a full refund the same afternoon.",
  }),
]);

// ── 7. Wild Stress Bucket Grading & Multi-Model Comparison ───────────────────

export function evaluateStressBucket(bucket, fixes = []) {
  const expected = bucket.expectedFixes || [];
  const protectedList = bucket.protectedTokens || [];
  const actualFixes = fixes || [];

  let matchedExpected = 0;
  const expectedDetail = expected.map((exp) => {
    const hit = actualFixes.find(
      (f) => f.original.toLowerCase() === exp.original.toLowerCase() &&
        f.replacement.toLowerCase() === exp.replacement.toLowerCase(),
    );
    if (hit) matchedExpected += 1;
    return {
      ...exp,
      caught: Boolean(hit),
      actual: hit ? hit.replacement : null,
      margin: hit?.margin ?? null,
      confidence: hit?.confidence ?? null,
    };
  });

  const unexpectedFixes = actualFixes.filter(
    (f) => !expected.some((exp) => exp.original.toLowerCase() === f.original.toLowerCase()),
  );

  const violatedProtected = protectedList.filter((tok) =>
    actualFixes.some((f) => f.original.toLowerCase() === tok.toLowerCase()),
  );

  const recallPct = expected.length > 0
    ? Number(((matchedExpected / expected.length) * 100).toFixed(1))
    : null;
  const protectedPreservedPct = protectedList.length > 0
    ? Number((((protectedList.length - violatedProtected.length) / protectedList.length) * 100).toFixed(1))
    : 100;

  let verdict = "Pass";
  if (violatedProtected.length > 0 || (expected.length === 0 && unexpectedFixes.length > 0)) {
    verdict = "False positive";
  } else if (expected.length > 0 && matchedExpected < expected.length) {
    verdict = matchedExpected > 0 ? "Partial recall" : "Missed";
  }

  return {
    id: bucket.id,
    title: bucket.title,
    expectedCount: expected.length,
    matchedExpected,
    actualFixCount: actualFixes.length,
    unexpectedCount: unexpectedFixes.length,
    violatedProtected,
    recallPct,
    protectedPreservedPct,
    expectedDetail,
    unexpectedFixes,
    verdict,
  };
}

export function compareSentimentBeforeAfter(beforeRes, afterRes, tinyfixRes = {}) {
  const pickPos = (r) => Number(r?.byLabel?.POSITIVE ?? r?.positive ?? 0.5);
  const pickNeg = (r) => Number(r?.byLabel?.NEGATIVE ?? r?.negative ?? 0.5);
  const pickLabel = (r) => r?.topLabel || r?.label || "–";
  const pickConf = (r) => Number(r?.topScore ?? r?.confidence ?? 0);
  const pickMargin = (r) => Number(r?.logitMargin ?? r?.margin ?? 0);

  const bPos = pickPos(beforeRes);
  const aPos = pickPos(afterRes);
  const bNeg = pickNeg(beforeRes);
  const aNeg = pickNeg(afterRes);
  const bLabel = pickLabel(beforeRes);
  const aLabel = pickLabel(afterRes);
  const bMargin = pickMargin(beforeRes);
  const aMargin = pickMargin(afterRes);
  const bSub = Number(beforeRes?.subwordCount ?? 0);
  const aSub = Number(afterRes?.subwordCount ?? 0);
  const bTok = Number(beforeRes?.tokenCount ?? 0);
  const aTok = Number(afterRes?.tokenCount ?? 0);

  return {
    beforeLabel: bLabel,
    afterLabel: aLabel,
    labelFlipped: Boolean(bLabel !== "–" && aLabel !== "–" && bLabel !== aLabel),
    beforePositive: Number(bPos.toFixed(4)),
    afterPositive: Number(aPos.toFixed(4)),
    beforeNegative: Number(bNeg.toFixed(4)),
    afterNegative: Number(aNeg.toFixed(4)),
    deltaPositive: Number((aPos - bPos).toFixed(4)),
    deltaConfidence: Number((pickConf(afterRes) - pickConf(beforeRes)).toFixed(4)),
    beforeMargin: Number(bMargin.toFixed(3)),
    afterMargin: Number(aMargin.toFixed(3)),
    deltaMargin: Number((aMargin - bMargin).toFixed(3)),
    beforeTokens: bTok,
    afterTokens: aTok,
    tokenDelta: aTok - bTok,
    beforeSubwords: bSub,
    afterSubwords: aSub,
    subwordReduction: bSub - aSub,
    fixesApplied: Number(tinyfixRes?.appliedCount ?? 0),
    nanCount: Number(tinyfixRes?.nanCount ?? 0) + Number(beforeRes?.nanCount ?? 0) + Number(afterRes?.nanCount ?? 0),
  };
}

// ── 8. OWASP Formula-Safe Exports (.CSV / .JSON / .TXT) ──────────────────────

/** OWASP CSV formula neutralization & control-character stripping. */
export function escapeCsvCell(value) {
  let str = String(value ?? "").replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]+/g, " ");
  if (/^[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replaceAll('"', '""')}"`;
  }
  return str;
}

export function formatBatchTxt(docs = []) {
  const sections = [];
  for (const doc of docs) {
    const title = String(doc?.title || doc?.id || "Document").trim();
    const cleaned = doc?.result?.cleanedText ?? doc?.text ?? "";
    const fixCount = doc?.result?.appliedCount ?? 0;
    sections.push(`=== ${title} (${fixCount} fix${fixCount === 1 ? "" : "es"}) ===\n${cleaned}`);
  }
  return `${sections.join("\n\n")}\n`;
}

export function formatBatchCsv(docs = []) {
  const header = [
    "doc_id",
    "doc_title",
    "category",
    "status",
    "original",
    "replacement",
    "kind",
    "confidence",
    "gru_margin",
    "typo_cost",
    "offset_from",
    "offset_to",
  ].join(",");
  const rows = [header];

  for (const doc of docs) {
    const applied = doc?.result?.applied || [];
    if (applied.length === 0) {
      rows.push(
        [
          doc.id,
          doc.title,
          doc.category || "document",
          doc.state || "done",
          "",
          "",
          "clean",
          "",
          "",
          "",
          "",
          "",
        ]
          .map(escapeCsvCell)
          .join(","),
      );
      continue;
    }
    for (const fx of applied) {
      rows.push(
        [
          doc.id,
          doc.title,
          doc.category || "document",
          doc.state || "done",
          fx.original,
          fx.replacement,
          fx.kind,
          Number.isFinite(fx.confidence) ? fx.confidence.toFixed(4) : "",
          Number.isFinite(fx.margin) ? fx.margin.toFixed(3) : "",
          Number.isFinite(fx.cost) ? fx.cost.toFixed(2) : "",
          fx.from,
          fx.to,
        ]
          .map(escapeCsvCell)
          .join(","),
      );
    }
  }
  return `${rows.join("\n")}\n`;
}

export function formatBatchJson(docs = [], meta = {}) {
  return JSON.stringify(
    {
      schema: "webai.tinyfix-batch-ledger.v1",
      hfId: TINYFIX_MODEL_ID,
      revision: TINYFIX_REVISION,
      task: TINYFIX_TASK,
      dtype: TINYFIX_DTYPE,
      runtime: `${TINYFIX_RUNTIME} ${TINYFIX_ORT_VERSION}`,
      license: TINYFIX_LICENSE,
      mode: meta.mode || DEFAULT_TINYFIX_MODE,
      confidenceThreshold: Number(meta.confidenceThreshold ?? DEFAULT_CONFIDENCE_THRESHOLD),
      generatedAt: new Date().toISOString(),
      documents: docs.map((d) => ({
        id: d.id,
        title: d.title,
        category: d.category || "document",
        state: d.state,
        wordsChecked: d.result?.wordsChecked ?? 0,
        appliedCount: d.result?.appliedCount ?? 0,
        suppressedCount: d.result?.suppressedCount ?? 0,
        ms: d.result?.ms ?? null,
        nanCount: d.result?.nanCount ?? 0,
        originalText: d.text,
        cleanedText: d.result?.cleanedText ?? d.text,
        edits: (d.result?.applied || []).map((fx) => ({
          original: fx.original,
          replacement: fx.replacement,
          kind: fx.kind,
          confidence: fx.confidence,
          margin: fx.margin,
          cost: fx.cost,
          from: fx.from,
          to: fx.to,
        })),
      })),
    },
    null,
    2,
  );
}

export function formatOverviewJson(payload = {}) {
  return JSON.stringify(
    {
      schema: "webai.tinyfix-proof.v1",
      hfId: TINYFIX_MODEL_ID,
      revision: TINYFIX_REVISION,
      task: TINYFIX_TASK,
      dtype: TINYFIX_DTYPE,
      sizeMB: TINYFIX_SIZE_MB,
      license: TINYFIX_LICENSE,
      generatedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

export function formatMultiModelCsv(record = {}) {
  const header = [
    "stage",
    "label",
    "positive_prob",
    "negative_prob",
    "logit_margin",
    "wordpiece_tokens",
    "subword_fragments",
    "fixes_applied",
    "text",
  ].join(",");
  const rows = [
    header,
    [
      "before_tinyfix",
      record.before?.label ?? "",
      record.before?.positive != null ? Number(record.before.positive).toFixed(4) : "",
      record.before?.negative != null ? Number(record.before.negative).toFixed(4) : "",
      record.before?.margin != null ? Number(record.before.margin).toFixed(3) : "",
      record.before?.tokenCount ?? "",
      record.before?.subwordCount ?? "",
      0,
      record.rawText ?? "",
    ]
      .map(escapeCsvCell)
      .join(","),
    [
      "after_tinyfix",
      record.after?.label ?? "",
      record.after?.positive != null ? Number(record.after.positive).toFixed(4) : "",
      record.after?.negative != null ? Number(record.after.negative).toFixed(4) : "",
      record.after?.margin != null ? Number(record.after.margin).toFixed(3) : "",
      record.after?.tokenCount ?? "",
      record.after?.subwordCount ?? "",
      record.comparison?.fixesApplied ?? 0,
      record.cleanedText ?? "",
    ]
      .map(escapeCsvCell)
      .join(","),
  ];
  return `${rows.join("\n")}\n`;
}

export function formatMultiModelJson(record = {}) {
  return JSON.stringify(
    {
      schema: "webai.tinyfix-sst2-pipeline.v1",
      stage1HfId: TINYFIX_MODEL_ID,
      stage1Revision: TINYFIX_REVISION,
      stage1SizeMB: TINYFIX_SIZE_MB,
      stage2HfId: STAGE2_MODEL_ID,
      stage2Upstream: STAGE2_UPSTREAM_ID,
      stage2SizeMB: STAGE2_SIZE_MB,
      generatedAt: new Date().toISOString(),
      ...record,
    },
    null,
    2,
  );
}
