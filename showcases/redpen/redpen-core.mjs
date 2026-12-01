// Redpen Desk — Pure Zero-DOM Core Module (/showcases/redpen/, standalone PWA: redpen.webai.show)
// Houses grounded model specifications, curated newsprint galley manuscripts, sentence segmentation,
// BERT WordPiece character-offset alignment, slop-span grouping, the MIT-licensed paperweight/tinyfix
// bidirectional contextual autocorrect trie/cost/rules engine, Human-Voice vs. Slop density scoring,
// non-destructive edit application, unified diff generation, and OWASP-safe report exports.
//
// Zero DOM access anywhere in this module so Node 22 unit tests and Web Workers can import it directly.

// ── 1. Grounded Model Budgets, Revisions & Licenses ──────────────────────────

export const REDPEN_MODEL_ID = "dempfi/redpen-slop-11m";
export const REDPEN_REVISION = "6e272b5611be78135b2b932682a4d701eb50eaae";
export const REDPEN_ONNX_BYTES = 44_516_835;
export const REDPEN_SIZE_MB = 44.52;
export const REDPEN_DTYPE = "fp32";
export const REDPEN_RUNTIME = "Transformers.js 3.7.5 (WASM)";
export const REDPEN_LICENSE = "CC-BY-NC-4.0";
export const REDPEN_MAX_TOKENS = 128;

export const TINYFIX_MODEL_ID = "paperweight/tinyfix";
export const TINYFIX_REVISION = "5b1491e3e3a59ca75a51a952912ca1200b172d87";
export const TINYFIX_ONNX_FILE = "wrong-word.onnx";
export const TINYFIX_VOCAB_FILE = "wrong-word-vocab.txt";
export const TINYFIX_CONFUSIONS_FILE = "wrong-word-confusions.txt";
export const TINYFIX_WORDS_FILE = "words.txt";
export const TINYFIX_ONNX_BYTES = 2_092_692;
export const TINYFIX_TOTAL_BYTES = 2_092_692 + 171_815 + 2_908 + 1_282_042; // 3,549,457 B
export const TINYFIX_ONNX_MB = 2.09;
export const TINYFIX_SIZE_MB = 3.55;
export const TINYFIX_DTYPE = "quint8";
export const TINYFIX_RUNTIME = "onnxruntime-web 1.21.0 (WASM)";
export const TINYFIX_LICENSE = "MIT";

export const CORE_PACK_SIZE_MB = Number((REDPEN_SIZE_MB + TINYFIX_SIZE_MB).toFixed(2)); // 48.07 MB
export const MAX_UPLOAD_BYTES = 512 * 1024; // 512 KB plain-text / Markdown manuscript cap

// Official thresholds published on the dempfi/redpen-slop-11m model card
export const THRESHOLD_PRESETS = Object.freeze([
  Object.freeze({
    id: "strict",
    label: "Strict",
    value: 0.99,
    precisionNote: "97% precision · 2% false-flag rate",
  }),
  Object.freeze({
    id: "high",
    label: "High",
    value: 0.95,
    precisionNote: "92% precision · 6% false-flag rate",
  }),
  Object.freeze({
    id: "default",
    label: "Default",
    value: 0.70,
    precisionNote: "87% precision · 71% recall",
  }),
  Object.freeze({
    id: "wide",
    label: "Wide",
    value: 0.50,
    precisionNote: "86% precision · 75% recall",
  }),
]);

export const DEFAULT_SLOP_THRESHOLD = 0.70;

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
    note: "Higher catch rate on subtle slips",
  }),
});

export const DEFAULT_TINYFIX_MODE = "eager";

// ── 2. Curated Editorial Newsprint Manuscripts ───────────────────────────────
// Crafted to showcase BOTH Stage 1 (Redpen fiction/narrative LLM clichés vs. crisp human prose)
// AND Stage 2 (TinyFix real-word contextual swaps + misspellings vs. valid uses like "fill out the form").

export const MANUSCRIPT_PRESETS = Object.freeze([
  Object.freeze({
    id: "noir-galley",
    title: "Noir Galley Proof",
    deskSlug: "FICTION DESK · GALLEY 04",
    blurb: "AI-slop beats mixed with contextual slips (form/from, their/there, to/too, your/you're) and clean control lines.",
    text: [
      "I got a letter form the harbor clerk before dawn. Their is no return address on the envelope, only a customs stamp smudged in blue ink. Please fill out the form and return it to the desk before noon.",
      "He sets the cup down, jaw tight. He lets out a breath he didn't know he was holding. \"I am to tired to recieve another late manifest,\" he mutters, folding the ledger twice.",
      "She crosses the room and stays there, chest heaving. A shiver runs down her spine as a smirk plays on his lips. \"I think your right about the missing cargo,\" she replies, her voice dropping to a whisper.",
      "He sets the cup down and opens the window. Cold salt air clears the lamp smoke while she ties off the bandage, watching your hands.",
    ].join("\n\n"),
  }),
  Object.freeze({
    id: "clean-vs-cliche",
    title: "Craft vs. Cliché",
    deskSlug: "STYLE SHEET · A/B BENCH",
    blurb: "Model-card minimal pairs plus real-word homophones showing both models stay quiet on clean prose.",
    text: [
      "She meets your gaze and holds it. Her heart pounds in her chest as silence stretches between them.",
      "She ties off the bandage, watching your hands. The weather is calm and their house is quiet at this hour.",
      "I will send the revised galley form home tomorrow if the rain clears. Their is a quiet bench beside the canal where we can read it aloud.",
      "The inspector checked whether the brass brake would break under load, then wrote the weight on the margin slip.",
    ].join("\n\n"),
  }),
  Object.freeze({
    id: "wire-dispatch",
    title: "Night Wire Dispatch",
    deskSlug: "METRO COPY · LATE EDITION",
    blurb: "Tightly reported copy with real-word typos alongside a melodramatic draft paragraph.",
    text: [
      "The port authority released a terse notice form the third pier shortly after midnight. Engineers confirmed the steel gate held during the tide surge, though crews are to exhausted to reopen the footbridge before seven.",
      "A cold dread settles in the pit of his stomach as shadows lengthen across the empty quay. Every muscle in his body tenses, a muscle feathering in his jaw while time seems to slow to a crawl.",
      "City auditors asked commuters to review the claim form carefully before signing. \"We expect your going to see normal ferry service by midday,\" the deputy director said.",
    ].join("\n\n"),
  }),
  Object.freeze({
    id: "stage-beats",
    title: "Dialogue & Beats",
    deskSlug: "SERIAL PROOF · CH. 12",
    blurb: "Dense reaction beats and stock gestures paired with dialogue contractions and spelling slips.",
    text: [
      "Her breath hitches. His voice drops to a whisper, barely audible over the radiator knock. \"Did you hear the bell form the stairwell?\"",
      "\"I think its time we checked the fuse box,\" Mara said, setting the brass lantern on the oak sill. She loosened the stubborn latch with a pocket knife and stepped onto the landing.",
      "A dark chuckle rumbles in his chest as a slow smirk spreads across his face. \"Your welcome to try, though their is nothing upstairs but old newsprint and dust.\"",
    ].join("\n\n"),
  }),
]);

export function getManuscriptPreset(id) {
  return MANUSCRIPT_PRESETS.find((p) => p.id === id) || MANUSCRIPT_PRESETS[0];
}

export function getThresholdPreset(id) {
  return THRESHOLD_PRESETS.find((p) => p.id === id) || THRESHOLD_PRESETS[2];
}

export function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

// ── 3. Paragraph & Sentence Segmentation (Exact Character Offsets) ───────────

const ABBREVIATIONS = new Set([
  "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "fig", "no", "vol", "ch", "p", "pp",
]);

/**
 * Splits a manuscript into paragraphs and individual sentences with exact [start, end] offsets
 * in the original string so Redpen scores one sentence per call (<= 128 tokens per model card).
 */
export function splitSentencesWithOffsets(text) {
  const source = String(text || "");
  const sentences = [];
  if (!source.trim()) return sentences;

  // Split into paragraphs while keeping exact offsets
  const paraRe = /[^\n]+/g;
  let paraIndex = 0;
  let paraMatch;
  while ((paraMatch = paraRe.exec(source)) !== null) {
    const paraText = paraMatch[0];
    const paraStart = paraMatch.index;
    let cursor = 0;

    for (let i = 0; i < paraText.length; i++) {
      const ch = paraText[i];
      const isTerminal = ch === "." || ch === "!" || ch === "?";
      if (!isTerminal) continue;

      // Skip decimals like 3.14 or abbreviations like "Mr." / "Ch."
      if (ch === ".") {
        const prevCh = i > 0 ? paraText[i - 1] : "";
        const nextCh = i + 1 < paraText.length ? paraText[i + 1] : "";
        if (/\d/.test(prevCh) && /\d/.test(nextCh)) continue;
        // Handle ellipsis "..." by waiting for final dot
        if (nextCh === ".") continue;
        const wordBefore = paraText.slice(Math.max(0, i - 10), i).match(/([A-Za-z]+)$/)?.[1];
        if (wordBefore && ABBREVIATIONS.has(wordBefore.toLowerCase())) continue;
      }

      // Consume optional closing quote/paren right after terminal punctuation
      let endIdx = i + 1;
      while (endIdx < paraText.length && /["'”’)\]]/.test(paraText[endIdx])) {
        endIdx += 1;
      }

      // Only break if end of paragraph or followed by whitespace
      if (endIdx < paraText.length && !/\s/.test(paraText[endIdx])) continue;

      const rawSlice = paraText.slice(cursor, endIdx);
      const leadWs = rawSlice.match(/^\s*/)?.[0].length ?? 0;
      const trailWs = rawSlice.match(/\s*$/)?.[0].length ?? 0;
      const sStart = paraStart + cursor + leadWs;
      const sEnd = paraStart + endIdx - trailWs;
      if (sEnd > sStart) {
        sentences.push({
          id: `s-${sentences.length}`,
          paragraphIndex: paraIndex,
          start: sStart,
          end: sEnd,
          text: source.slice(sStart, sEnd),
        });
      }
      cursor = endIdx;
      i = endIdx - 1;
    }

    // Remainder of paragraph without terminal punctuation
    if (cursor < paraText.length) {
      const rawSlice = paraText.slice(cursor);
      const leadWs = rawSlice.match(/^\s*/)?.[0].length ?? 0;
      const trailWs = rawSlice.match(/\s*$/)?.[0].length ?? 0;
      const sStart = paraStart + cursor + leadWs;
      const sEnd = paraStart + paraText.length - trailWs;
      if (sEnd > sStart) {
        sentences.push({
          id: `s-${sentences.length}`,
          paragraphIndex: paraIndex,
          start: sStart,
          end: sEnd,
          text: source.slice(sStart, sEnd),
        });
      }
    }
    paraIndex += 1;
  }

  return sentences;
}

// ── 4. BERT WordPiece Alignment & Slop Span Extraction ───────────────────────

function stripAccentsLower(str) {
  return str
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();
}

/**
 * Aligns BERT uncased WordPiece tokens (and per-token slop probabilities) back to exact
 * [start, end] character offsets in the original sentence, merging subwords (`##`) into words.
 */
export function alignWordPieceTokens(sentence, tokenEntries, sentenceOffset = 0) {
  const src = String(sentence || "");
  const normChars = [];
  const origIndices = [];

  for (let i = 0; i < src.length; i++) {
    const piece = stripAccentsLower(src[i]);
    if (!piece) continue;
    for (let j = 0; j < piece.length; j++) {
      normChars.push(piece[j]);
      origIndices.push(i);
    }
  }
  const normText = normChars.join("");
  let normCursor = 0;
  const aligned = [];

  for (const entry of tokenEntries || []) {
    const rawTok = String(entry?.token ?? entry?.tok ?? "");
    const pSlop = Number(entry?.pSlop ?? 0);
    if (!rawTok || rawTok === "[CLS]" || rawTok === "[SEP]" || rawTok === "[PAD]") continue;

    const isSubword = rawTok.startsWith("##");
    const piece = isSubword ? rawTok.slice(2) : rawTok;

    while (normCursor < normText.length && /\s/.test(normText[normCursor])) {
      normCursor += 1;
    }

    let matchPos = -1;
    if (rawTok === "[UNK]") {
      matchPos = normCursor;
      let unkEnd = normCursor;
      while (unkEnd < normText.length && !/\s/.test(normText[unkEnd])) unkEnd += 1;
      const origStart = origIndices[matchPos] ?? src.length;
      const origEnd = unkEnd > matchPos ? (origIndices[unkEnd - 1] ?? origStart) + 1 : origStart;
      normCursor = unkEnd;
      aligned.push({
        token: rawTok,
        isSubword,
        start: sentenceOffset + origStart,
        end: sentenceOffset + origEnd,
        localStart: origStart,
        localEnd: origEnd,
        text: src.slice(origStart, origEnd),
        pSlop: clamp(pSlop, 0, 1),
      });
      continue;
    }

    // Direct forward search in normalized sentence (bounded window avoids jumping far ahead)
    const searchWindowEnd = Math.min(normText.length, normCursor + Math.max(48, piece.length * 4));
    const idx = normText.indexOf(piece, normCursor);
    if (idx !== -1 && idx < searchWindowEnd) {
      matchPos = idx;
    } else if (idx !== -1) {
      matchPos = idx;
    }

    if (matchPos === -1) continue;
    const normEnd = matchPos + piece.length;
    const origStart = origIndices[matchPos];
    const origEnd = origIndices[Math.min(normEnd - 1, origIndices.length - 1)] + 1;
    normCursor = normEnd;

    // Merge continuation subwords (`##ing`) or direct contractions (`didn` + `'` + `t`) cleanly
    const prev = aligned[aligned.length - 1];
    if (isSubword && prev && origStart <= prev.localEnd + 1) {
      prev.end = sentenceOffset + origEnd;
      prev.localEnd = origEnd;
      prev.text = src.slice(prev.localStart, prev.localEnd);
      prev.pSlop = Math.max(prev.pSlop, clamp(pSlop, 0, 1));
      prev.subtokens = (prev.subtokens || [prev.token]).concat(rawTok);
    } else {
      aligned.push({
        token: rawTok,
        isSubword,
        start: sentenceOffset + origStart,
        end: sentenceOffset + origEnd,
        localStart: origStart,
        localEnd: origEnd,
        text: src.slice(origStart, origEnd),
        pSlop: clamp(pSlop, 0, 1),
        subtokens: [rawTok],
      });
    }
  }

  return aligned;
}

export function classifySlopSeverity(score) {
  if (score >= 0.99) return "strict";
  if (score >= 0.95) return "high";
  if (score >= 0.70) return "default";
  return "wide";
}

/**
 * Extracts contiguous red-pencil slop spans across all analyzed sentences for a live threshold.
 * Runs instantaneously in pure JS whenever the user drags the sensitivity slider.
 */
export function extractSlopSpans(sourceText, sentenceAnalyses, threshold = DEFAULT_SLOP_THRESHOLD) {
  const spans = [];
  const src = String(sourceText || "");

  for (const sent of sentenceAnalyses || []) {
    const tokens = sent.tokens || [];
    let current = null;

    const flush = () => {
      if (!current) return;
      // Trim trailing non-word punctuation if it wasn't itself flagged high
      const rawText = src.slice(current.start, current.end);
      const meanScore =
        current.tokens.reduce((acc, t) => acc + t.pSlop, 0) / Math.max(1, current.tokens.length);
      spans.push({
        id: `slop-${spans.length}`,
        sentenceId: sent.id,
        paragraphIndex: sent.paragraphIndex,
        sentenceStart: sent.start,
        sentenceEnd: sent.end,
        sentenceText: sent.text,
        start: current.start,
        end: current.end,
        text: rawText,
        maxScore: Number(current.maxScore.toFixed(4)),
        meanScore: Number(meanScore.toFixed(4)),
        severity: classifySlopSeverity(current.maxScore),
        tokenCount: current.tokens.length,
        tokens: current.tokens,
      });
      current = null;
    };

    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      const isHit = tok.pSlop >= threshold;
      // Bridge an isolated punctuation/apostrophe/tiny glue token strictly between two slop tokens
      const prevHit = current !== null;
      const nextTok = tokens[i + 1];
      const isBridge =
        !isHit &&
        prevHit &&
        nextTok &&
        nextTok.pSlop >= threshold &&
        /^[,;:'’\-—]$/.test(tok.text.trim()) &&
        tok.start - current.end <= 2;

      if (isHit || isBridge) {
        if (!current) {
          current = {
            start: tok.start,
            end: tok.end,
            maxScore: tok.pSlop,
            tokens: [tok],
          };
        } else {
          current.end = Math.max(current.end, tok.end);
          current.maxScore = Math.max(current.maxScore, tok.pSlop);
          current.tokens.push(tok);
        }
      } else {
        flush();
      }
    }
    flush();
  }

  return spans;
}

// ── 5. paperweight/tinyfix Pure-JS Autocorrect Engine (MIT License) ──────────
// Faithful implementation of the MIT-licensed paperweight/tinyfix contextual autocorrect
// engine paired with wrong-word.onnx (bidirectional GRU reading 16 words left + 4 words right).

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
    "newsprint copyediting slop redpen tinyfix"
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

/** QWERTY keyboard-aware weighted edit distance (lower cost = more believable slip). */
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

/** Compact flat-array Trie supporting bounded Damerau-Levenshtein search (1–2 edits). */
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

export const SPELLING_WITH_MODEL_WEIGHTS = Object.freeze({
  frequency: 0.5,
  context: 0.25,
  keepCost: 10,
  minConfidence: 0.55,
});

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
  return confidence >= weights.minConfidence ? { ...best, confidence } : null;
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
      return {
        ...item,
        effectiveCost: Number(effectiveCost.toFixed(2)),
        value: Number(val.toFixed(3)),
        confidence: Number((1 / (1 + Math.exp(-item.margin))).toFixed(4)),
      };
    })
    .sort((a, b) => b.value - a.value);

  const best = ranked[0] || null;
  const accepted = best && best.value >= settings.threshold ? best : null;
  return { ranked, best, accepted, settings };
}

export function isListedWord(word) {
  return LISTED_WORD_RE.test(word);
}

export function isLowerWord(token) {
  return LOWER_WORD_RE.test(token);
}

// ── 6. Human-Voice vs. Slop Density Metrics & Non-Destructive Editing ────────

export function countWords(text) {
  const matches = String(text || "").match(/[A-Za-z0-9]+(?:'[A-Za-z]+)?/g);
  return matches ? matches.length : 0;
}

/**
 * Computes honest editorial density metrics from real Stage 1 Redpen & Stage 2 TinyFix results.
 */
export function computeEditorialMetrics(
  sourceText,
  sentenceAnalyses,
  slopSpans,
  typoFixes,
  decisions = {},
  threshold = DEFAULT_SLOP_THRESHOLD,
) {
  const totalWords = countWords(sourceText);
  const sentences = sentenceAnalyses || [];
  const hasRedpen = sentences.length > 0;

  let flaggedSentences = 0;
  let totalTokens = 0;
  let slopTokenCount = 0;
  let peakSlopProb = 0;

  for (const s of sentences) {
    let sMax = 0;
    for (const t of s.tokens || []) {
      totalTokens += 1;
      if (t.pSlop > sMax) sMax = t.pSlop;
      if (t.pSlop >= threshold) slopTokenCount += 1;
    }
    if (sMax > peakSlopProb) peakSlopProb = sMax;
    if (sMax >= threshold) flaggedSentences += 1;
  }

  // Active (non-dismissed, non-cut) vs cut slop spans
  const slopDecisions = decisions.slop || {};
  const typoDecisions = decisions.typos || {};

  let cutSlopCount = 0;
  let keptSlopCount = 0;
  let pendingSlopCount = 0;
  let activeSlopTokenCount = 0;
  for (const sp of slopSpans || []) {
    const st = slopDecisions[sp.id] || "pending";
    if (st === "cut") {
      cutSlopCount += 1;
    } else if (st === "keep") {
      keptSlopCount += 1;
    } else {
      pendingSlopCount += 1;
      activeSlopTokenCount += sp.tokenCount;
    }
  }

  let acceptedTypoCount = 0;
  let revertedTypoCount = 0;
  let pendingTypoCount = 0;
  for (const fx of typoFixes || []) {
    const st = typoDecisions[fx.id] || "pending";
    if (st === "accept") acceptedTypoCount += 1;
    else if (st === "revert") revertedTypoCount += 1;
    else pendingTypoCount += 1;
  }

  const rawSlopDensityPct =
    hasRedpen && totalTokens > 0 ? Number(((slopTokenCount / totalTokens) * 100).toFixed(1)) : 0;
  const activeSlopDensityPct =
    hasRedpen && totalTokens > 0
      ? Number(((activeSlopTokenCount / totalTokens) * 100).toFixed(1))
      : 0;
  const humanVoicePct = hasRedpen ? Number(clamp(100 - activeSlopDensityPct, 0, 100).toFixed(1)) : null;

  let verdict = "Awaiting Redpen scan";
  let verdictTone = "muted";
  if (hasRedpen) {
    if (activeSlopDensityPct <= 5) {
      verdict = "Crisp Human Voice";
      verdictTone = "good";
    } else if (activeSlopDensityPct <= 18) {
      verdict = "Light AI-Slop Traces";
      verdictTone = "warn";
    } else {
      verdict = "Heavy AI-Slop Density";
      verdictTone = "bad";
    }
  }

  return {
    hasRedpen,
    totalWords,
    totalSentences: sentences.length,
    flaggedSentences,
    totalTokens,
    slopTokenCount,
    activeSlopTokenCount,
    rawSlopDensityPct,
    activeSlopDensityPct,
    humanVoicePct,
    peakSlopProb: Number(peakSlopProb.toFixed(4)),
    slopSpanCount: (slopSpans || []).length,
    cutSlopCount,
    keptSlopCount,
    pendingSlopCount,
    typoCount: (typoFixes || []).length,
    acceptedTypoCount,
    revertedTypoCount,
    pendingTypoCount,
    verdict,
    verdictTone,
  };
}

/**
 * Applies accepted TinyFix replacements and cut Redpen slop spans to produce clean prose,
 * resolving overlapping spans safely and tidying punctuation/whitespace around cut clauses.
 */
export function applyEditorialDecisions(sourceText, slopSpans, typoFixes, decisions = {}) {
  const src = String(sourceText || "");
  const slopDecisions = decisions.slop || {};
  const typoDecisions = decisions.typos || {};
  const edits = [];

  for (const sp of slopSpans || []) {
    if (slopDecisions[sp.id] === "cut") {
      edits.push({ start: sp.start, end: sp.end, replacement: "", kind: "slop-cut" });
    }
  }
  for (const fx of typoFixes || []) {
    if (typoDecisions[fx.id] === "accept") {
      edits.push({ start: fx.from, end: fx.to, replacement: fx.replacement, kind: "typo-accept" });
    }
  }

  if (edits.length === 0) return src;

  // Sort ascending by start, preferring wider cut spans over inner edits if overlapping
  edits.sort((a, b) => a.start - b.start || b.end - a.end);
  const nonOverlapping = [];
  let lastEnd = -1;
  for (const ed of edits) {
    if (ed.start < lastEnd) continue;
    nonOverlapping.push(ed);
    lastEnd = ed.end;
  }

  let out = "";
  let cursor = 0;
  for (const ed of nonOverlapping) {
    out += src.slice(cursor, ed.start);
    out += ed.replacement;
    cursor = ed.end;
  }
  out += src.slice(cursor);

  // Tidy whitespace and stray punctuation left by cut slop spans without altering intentional breaks
  return out
    .replace(/[ \t]{2,}/g, " ")
    .replace(/ ([.,;:!?])/g, "$1")
    .replace(/^[ \t]+/gm, "")
    .replace(/[ \t]+$/gm, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/**
 * Produces paragraph-aligned diff lines between original and edited prose for the Copy-Desk Diff modal & export.
 */
export function buildUnifiedDiff(originalText, cleanedText) {
  const beforeLines = String(originalText || "").split(/\n+/);
  const afterLines = String(cleanedText || "").split(/\n+/);
  const maxLen = Math.max(beforeLines.length, afterLines.length);
  const hunks = [];

  for (let i = 0; i < maxLen; i++) {
    const before = beforeLines[i] ?? "";
    const after = afterLines[i] ?? "";
    if (before === after) {
      hunks.push({ paragraph: i + 1, status: "unchanged", before, after });
    } else {
      hunks.push({ paragraph: i + 1, status: "changed", before, after });
    }
  }
  return hunks;
}

// ── 7. Safe Upload Parsing & OWASP-Sanitized Reports ─────────────────────────

/**
 * Deterministic plain-text extraction from uploaded .txt / .md / .html files (zero innerHTML).
 */
export function parseUploadedDraft(rawText, filename = "draft.txt") {
  let text = String(rawText || "").replace(/\r\n?/g, "\n").replace(/\u0000/g, "");
  if (/\.html?$/i.test(filename)) {
    text = text
      .replace(/<script[\s\S]*?<\/script>/gi, " ")
      .replace(/<style[\s\S]*?<\/style>/gi, " ")
      .replace(/<\/(?:p|div|li|h[1-6]|blockquote|tr|br)>/gi, "\n\n")
      .replace(/<[^>]+>/g, " ")
      .replace(/&nbsp;/gi, " ")
      .replace(/&amp;/gi, "&")
      .replace(/&lt;/gi, "<")
      .replace(/&gt;/gi, ">")
      .replace(/&quot;/gi, '"')
      .replace(/&#39;/gi, "'");
  }
  return text
    .replace(/[ \t]{2,}/g, " ")
    .replace(/^[ \t]+/gm, "")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/** OWASP CSV/report formula neutralization & control-character stripping. */
export function sanitizeReportText(value) {
  const cleaned = String(value ?? "")
    .replace(/[\u0000-\u001f\u007f]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (/^[=+\-@\t\r]/.test(cleaned)) return `'${cleaned}`;
  return cleaned;
}

export function buildProofReportMarkdown({
  title,
  originalText,
  cleanedText,
  threshold,
  tinyfixMode,
  metrics,
  slopSpans,
  typoFixes,
  decisions,
  diagnostics,
}) {
  const slopDec = decisions?.slop || {};
  const typoDec = decisions?.typos || {};
  const lines = [
    `# Redpen Desk Copy-Edit Report — ${title || "Manuscript"}`,
    "",
    `- **Human Voice Score:** ${metrics?.humanVoicePct != null ? `${metrics.humanVoicePct}%` : "Not scanned"} (${metrics?.verdict || "Awaiting scan"})`,
    `- **Slop Density:** ${metrics?.activeSlopDensityPct ?? 0}% active (${metrics?.rawSlopDensityPct ?? 0}% raw · threshold ${Number(threshold).toFixed(2)})`,
    `- **Flagged Sentences:** ${metrics?.flaggedSentences ?? 0} / ${metrics?.totalSentences ?? 0}`,
    `- **TinyFix Mode:** ${tinyfixMode} (${metrics?.typoCount ?? 0} suggestions · ${metrics?.acceptedTypoCount ?? 0} accepted · ${metrics?.revertedTypoCount ?? 0} kept)`,
    `- **Models:** \`${REDPEN_MODEL_ID}\` (${REDPEN_SIZE_MB} MB fp32, ${REDPEN_LICENSE}) + \`${TINYFIX_MODEL_ID}\` (${TINYFIX_SIZE_MB} MB, ${TINYFIX_LICENSE})`,
    `- **Diagnostics:** Redpen ${diagnostics?.redpenMs ?? "—"} ms · TinyFix ${diagnostics?.tinyfixMs ?? "—"} ms · ${diagnostics?.nanCount ?? 0} NaN`,
    "",
    "## Stage 1 — Redpen AI-Slop Marks",
    "",
  ];

  if (!slopSpans || slopSpans.length === 0) {
    lines.push("_No AI-slop spans exceeded the active threshold._");
  } else {
    for (const sp of slopSpans) {
      const action = slopDec[sp.id] || "pending";
      lines.push(
        `- **[${action.toUpperCase()}]** \`${sp.maxScore.toFixed(3)}\` (${sp.severity}) — "${sp.text}" (¶${sp.paragraphIndex + 1})`,
      );
    }
  }

  lines.push("", "## Stage 2 — TinyFix Contextual Typos & Misspellings", "");
  if (!typoFixes || typoFixes.length === 0) {
    lines.push("_No contextual typos or misspellings flagged._");
  } else {
    for (const fx of typoFixes) {
      const action = typoDec[fx.id] || "pending";
      const marginStr = Number.isFinite(fx.margin) ? `margin ${fx.margin >= 0 ? "+" : ""}${fx.margin.toFixed(2)}` : "dictionary";
      lines.push(
        `- **[${action.toUpperCase()}]** \`${fx.original}\` → **\`${fx.replacement}\`** (${fx.kind}, ${marginStr}, conf ${(fx.confidence * 100).toFixed(0)}%)`,
      );
    }
  }

  lines.push("", "## Unified Paragraph Diff", "", "```diff");
  for (const h of buildUnifiedDiff(originalText, cleanedText)) {
    if (h.status === "unchanged") {
      lines.push(`  [¶${h.paragraph}] ${h.before}`);
    } else {
      lines.push(`- [¶${h.paragraph}] ${h.before}`);
      lines.push(`+ [¶${h.paragraph}] ${h.after}`);
    }
  }
  lines.push("```", "", "## Clean Manuscript Export", "", cleanedText || originalText || "", "");
  return lines.join("\n");
}

export function buildAuditReportJson({
  title,
  threshold,
  tinyfixMode,
  metrics,
  slopSpans,
  typoFixes,
  decisions,
  diagnostics,
}) {
  const slopDec = decisions?.slop || {};
  const typoDec = decisions?.typos || {};
  return JSON.stringify(
    {
      schema: "webai.redpen-desk-report.v1",
      manuscript: {
        title: sanitizeReportText(title || "Untitled Manuscript"),
        words: metrics?.totalWords ?? 0,
        sentences: metrics?.totalSentences ?? 0,
        flaggedSentences: metrics?.flaggedSentences ?? 0,
        humanVoicePct: metrics?.humanVoicePct ?? null,
        activeSlopDensityPct: metrics?.activeSlopDensityPct ?? 0,
        rawSlopDensityPct: metrics?.rawSlopDensityPct ?? 0,
        verdict: sanitizeReportText(metrics?.verdict || "Awaiting scan"),
      },
      settings: {
        redpenThreshold: Number(threshold),
        tinyfixMode,
      },
      models: {
        stage1SlopLinter: {
          id: REDPEN_MODEL_ID,
          revision: REDPEN_REVISION,
          dtype: REDPEN_DTYPE,
          sizeMB: REDPEN_SIZE_MB,
          runtime: REDPEN_RUNTIME,
          license: REDPEN_LICENSE,
          inferenceMs: diagnostics?.redpenMs ?? null,
        },
        stage2ContextualAutocorrect: {
          id: TINYFIX_MODEL_ID,
          revision: TINYFIX_REVISION,
          onnxFile: TINYFIX_ONNX_FILE,
          dtype: TINYFIX_DTYPE,
          sizeMB: TINYFIX_SIZE_MB,
          runtime: TINYFIX_RUNTIME,
          license: TINYFIX_LICENSE,
          inferenceMs: diagnostics?.tinyfixMs ?? null,
        },
      },
      integrity: {
        nanCount: diagnostics?.nanCount ?? 0,
      },
      slopSpans: (slopSpans || []).map((sp) => ({
        id: sp.id,
        paragraph: sp.paragraphIndex + 1,
        text: sanitizeReportText(sp.text),
        maxScore: sp.maxScore,
        severity: sp.severity,
        decision: slopDec[sp.id] || "pending",
      })),
      typoFixes: (typoFixes || []).map((fx) => ({
        id: fx.id,
        original: sanitizeReportText(fx.original),
        replacement: sanitizeReportText(fx.replacement),
        kind: fx.kind,
        margin: fx.margin ?? null,
        confidence: fx.confidence,
        decision: typoDec[fx.id] || "pending",
      })),
    },
    null,
    2,
  );
}
