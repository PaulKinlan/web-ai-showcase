// Ink Notes — Pure Zero-DOM Core Module (/showcases/ink-notes/, standalone PWA: ink-notes.webai.show)
// Houses grounded model specifications, bundled notebook plate definitions, pure line-box geometry
// (DBNet normalization, same-line fragment merging, top-to-bottom reading-order sorting, hit testing,
// move/resize/clamp, padded crop computation), MIT-licensed paperweight/tinyfix contextual proof
// utilities, cross-linked transcript assembly, OPFS notebook validation, and OWASP-safe exports.
//
// Zero DOM access anywhere in this module so Node 22 unit tests and Web Workers can import it cleanly.

// ── 1. Grounded Model Budgets, Revisions, URLs & Licenses ────────────────────

export const UVDOC_MODEL_ID = "PaddlePaddle/UVDoc_onnx";
export const UVDOC_ONNX_FILE = "inference.onnx";
export const UVDOC_URL = `https://huggingface.co/${UVDOC_MODEL_ID}/resolve/main/${UVDOC_ONNX_FILE}`;
export const UVDOC_SIZE_MB = 30.0;
export const UVDOC_DTYPE = "fp32";
export const UVDOC_RUNTIME = "onnxruntime-web 1.21.0 (WASM)";
export const UVDOC_LICENSE = "Apache-2.0";

export const DET_MODEL_ID = "breezedeus/cnstd-ppocr-en_PP-OCRv3_det";
export const DET_ONNX_FILE = "en_PP-OCRv3_det_infer.onnx";
export const DET_URL = `https://huggingface.co/${DET_MODEL_ID}/resolve/main/${DET_ONNX_FILE}`;
export const DET_SIZE_MB = 3.0; // Catalogued decimal MB (2.4 MB ONNX weights)
export const DET_DTYPE = "fp32";
export const DET_RUNTIME = "onnxruntime-web 1.21.0 (WASM)";
export const DET_LICENSE = "Apache-2.0";

export const TROCR_MODEL_ID = "Xenova/trocr-small-handwritten";
export const TROCR_SIZE_MB = 64.0;
export const TROCR_DTYPE = "q8";
export const TROCR_RUNTIME = "Transformers.js 3.7.5 (WASM)";
export const TROCR_LICENSE = "MIT";

export const TINYFIX_MODEL_ID = "paperweight/tinyfix";
export const TINYFIX_REVISION = "5b1491e3e3a59ca75a51a952912ca1200b172d87";
export const TINYFIX_ONNX_FILE = "wrong-word.onnx";
export const TINYFIX_VOCAB_FILE = "wrong-word-vocab.txt";
export const TINYFIX_CONFUSIONS_FILE = "wrong-word-confusions.txt";
export const TINYFIX_WORDS_FILE = "words.txt";
export const TINYFIX_BASE_URL = `https://huggingface.co/${TINYFIX_MODEL_ID}/resolve/${TINYFIX_REVISION}/`;
export const TINYFIX_URLS = Object.freeze({
  onnx: `${TINYFIX_BASE_URL}${TINYFIX_ONNX_FILE}`,
  vocab: `${TINYFIX_BASE_URL}${TINYFIX_VOCAB_FILE}`,
  confusions: `${TINYFIX_BASE_URL}${TINYFIX_CONFUSIONS_FILE}`,
  words: `${TINYFIX_BASE_URL}${TINYFIX_WORDS_FILE}`,
});
export const TINYFIX_TOTAL_BYTES = 2_092_692 + 171_815 + 2_908 + 1_282_042; // 3,549,457 B
export const TINYFIX_SIZE_MB = 3.55;
export const TINYFIX_DTYPE = "quint8";
export const TINYFIX_RUNTIME = "onnxruntime-web 1.21.0 (WASM)";
export const TINYFIX_LICENSE = "MIT";

export const CORE_PACK_SIZE_MB = Number((UVDOC_SIZE_MB + DET_SIZE_MB + TROCR_SIZE_MB).toFixed(1)); // 97.0 MB
export const FULL_PACK_SIZE_MB = Number((CORE_PACK_SIZE_MB + TINYFIX_SIZE_MB).toFixed(2)); // 100.55 MB
export const MAX_IMAGE_UPLOAD_BYTES = 18 * 1024 * 1024; // 18 MB photo cap

// ── 2. Bundled Rights-Safe & Procedural Curled Notebook Plates ───────────────

export const NOTEBOOK_PLATES = Object.freeze([
  Object.freeze({
    id: "field-journal",
    title: "Field Journal (Curled)",
    kicker: "PROCEDURAL · CURLED RULED",
    kind: "procedural",
    paper: "ruled",
    curlAmount: 0.56,
    blurb: "Synthetically curled cream ruled notebook page with 5 handwritten lines including subtle contextual slips.",
    attribution: "First-party procedural notebook plate generated locally on canvas (zero third-party assets).",
    lines: Object.freeze([
      "Got a letter form the harbor clerk",
      "Their is a draft on the desk",
      "We are to tired to recieve it",
      "Check the brass gauge before noon",
      "Pack field compass and warm ink",
    ]),
  }),
  Object.freeze({
    id: "lab-action-notes",
    title: "Lab Action Notes (Angle)",
    kicker: "PROCEDURAL · SKEWED GRID",
    kind: "procedural",
    paper: "grid",
    curlAmount: 0.48,
    blurb: "Angled engineering grid notebook with 4 handwritten action items and real-word confusions.",
    attribution: "First-party procedural notebook plate generated locally on canvas (zero third-party assets).",
    lines: Object.freeze([
      "Check weather the valve holds pressure",
      "Its time to calibrate both sensors",
      "Send the final note form lab four",
      "Record voltage drift after dusk",
    ]),
  }),
  Object.freeze({
    id: "exercise-book-photo",
    title: "Exercise Book Photo",
    kicker: "REAL PHOTO · CC BY-SA 4.0",
    kind: "image",
    src: "../../models/trocr-handwriting/sample-note.jpg",
    curlAmount: 0,
    blurb: "Real folded handwritten economics exercise book photographed on a table.",
    attribution:
      "Photo: Hauwasysy — A handwriting assignment note in an exercise book placed on a table (Wikimedia Commons, CC BY-SA 4.0).",
    sourceUrl:
      "https://commons.wikimedia.org/wiki/File:A_handwriting_assignment_note_in_an_exercise_book_placed_on_a_table.jpg",
    lines: Object.freeze([]),
  }),
]);

export function getNotebookPlate(id) {
  return NOTEBOOK_PLATES.find((p) => p.id === id) || NOTEBOOK_PLATES[0];
}

// ── 3. Pure Geometry & Direct-Manipulation Line-Box Engine ───────────────────

export function clamp(value, min, max) {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}

export const MIN_BOX_W = 0.035;
export const MIN_BOX_H = 0.022;

/** Clamp a normalized box {x, y, w, h} strictly inside [0, 1] while preserving minimum dimensions. */
export function clampBox(box) {
  const w = clamp(Number(box.w) || MIN_BOX_W, MIN_BOX_W, 1);
  const h = clamp(Number(box.h) || MIN_BOX_H, MIN_BOX_H, 1);
  const x = clamp(Number(box.x) || 0, 0, Math.max(0, 1 - w));
  const y = clamp(Number(box.y) || 0, 0, Math.max(0, 1 - h));
  return {
    ...box,
    x: Number(x.toFixed(5)),
    y: Number(y.toFixed(5)),
    w: Number(w.toFixed(5)),
    h: Number(h.toFixed(5)),
  };
}

/** Convert pixel-space DBNet region objects into normalized 0..1 boxes. */
export function normalizeDbnetRegions(regions, imgW, imgH) {
  const W = Math.max(1, Number(imgW) || 1);
  const H = Math.max(1, Number(imgH) || 1);
  const out = [];
  for (let i = 0; i < (regions || []).length; i++) {
    const r = regions[i];
    if (!r || !r.box) continue;
    const x0 = clamp(r.box.x0 / W, 0, 1);
    const y0 = clamp(r.box.y0 / H, 0, 1);
    const x1 = clamp(r.box.x1 / W, 0, 1);
    const y1 = clamp(r.box.y1 / H, 0, 1);
    const w = x1 - x0;
    const h = y1 - y0;
    if (w < 0.012 || h < 0.01) continue;
    // Normalize orientation angle to [-90, 90] degrees so near-horizontal tilt is clear
    let rawAngle = Number.isFinite(r.angle) ? r.angle : 0;
    rawAngle = ((rawAngle % 180) + 180) % 180;
    if (rawAngle > 90) rawAngle -= 180;
    out.push(
      clampBox({
        id: `box-${i + 1}`,
        x: x0,
        y: y0,
        w,
        h,
        score: Number((Number(r.score) || 0).toFixed(4)),
        angle: Number(rawAngle.toFixed(1)),
        source: "dbnet",
        text: "",
        tokens: 0,
        ocrMs: 0,
        edited: false,
      }),
    );
  }
  return out;
}

/**
 * Compute vertical overlap ratio between two normalized boxes relative to the shorter box's height.
 */
export function verticalOverlapRatio(a, b) {
  const top = Math.max(a.y, b.y);
  const bottom = Math.min(a.y + a.h, b.y + b.h);
  const overlap = Math.max(0, bottom - top);
  const minH = Math.max(1e-6, Math.min(a.h, b.h));
  return overlap / minH;
}

/**
 * Merge horizontally adjacent word/phrase fragments detected on the same notebook baseline into
 * single TrOCR-friendly handwritten lines using transitive fixed-point clustering so slight
 * vertical baseline jitter never leaves a middle bridge unmerged. Pure and deterministic.
 */
export function mergeLineFragments(
  boxes,
  { minVerticalOverlap = 0.42, maxHorizontalGapFactor = 3.2, maxCenterDeltaFactor = 0.65 } = {},
) {
  if (!Array.isArray(boxes) || boxes.length <= 1) {
    return (boxes || []).map((b, idx) => clampBox({ ...b, id: b.id || `line-${idx + 1}` }));
  }

  let clusters = boxes.map((b) => ({
    ...b,
    _count: b.mergedCount || 1,
    mergedCount: b.mergedCount || 1,
  }));

  const canMerge = (a, b) => {
    const cyA = a.y + a.h / 2;
    const cyB = b.y + b.h / 2;
    const refH = Math.max(a.h, b.h);
    const overlap = verticalOverlapRatio(a, b);
    const centerDelta = Math.abs(cyA - cyB);
    if (overlap < minVerticalOverlap && centerDelta > refH * maxCenterDeltaFactor) return false;
    const gap = Math.max(0, b.x - (a.x + a.w), a.x - (b.x + b.w));
    return gap <= refH * maxHorizontalGapFactor;
  };

  let changed = true;
  while (changed) {
    changed = false;
    clusters.sort((a, b) => a.x - b.x || a.y - b.y);
    outer: for (let i = 0; i < clusters.length; i++) {
      for (let j = i + 1; j < clusters.length; j++) {
        if (!canMerge(clusters[i], clusters[j])) continue;
        const a = clusters[i];
        const b = clusters[j];
        const x0 = Math.min(a.x, b.x);
        const y0 = Math.min(a.y, b.y);
        const x1 = Math.max(a.x + a.w, b.x + b.w);
        const y1 = Math.max(a.y + a.h, b.y + b.h);
        const count = a._count + b._count;
        clusters[i] = {
          ...a,
          x: x0,
          y: y0,
          w: x1 - x0,
          h: y1 - y0,
          score: Number(((a.score * a._count + (b.score || 0) * b._count) / count).toFixed(4)),
          angle: Number(((a.angle * a._count + (b.angle || 0) * b._count) / count).toFixed(1)),
          _count: count,
          mergedCount: count,
        };
        clusters.splice(j, 1);
        changed = true;
        break outer;
      }
    }
  }

  return sortReadingOrder(
    clusters.map(({ _count, ...rest }, idx) =>
      clampBox({
        ...rest,
        id: `line-${idx + 1}`,
      }),
    ),
  );
}

/**
 * Sort line boxes into natural top-to-bottom, left-to-right reading order using vertical-band
 * clustering so slightly tilted baselines still read cleanly left→right.
 */
export function sortReadingOrder(boxes, { bandToleranceFactor = 0.52 } = {}) {
  if (!Array.isArray(boxes) || boxes.length === 0) return [];
  const items = boxes.map((b) => ({ ...b, _cy: b.y + b.h / 2 }));
  items.sort((a, b) => a._cy - b._cy || a.x - b.x);

  const bands = [];
  for (const item of items) {
    const last = bands[bands.length - 1];
    if (last) {
      const tol = Math.max(last.avgH, item.h) * bandToleranceFactor;
      if (Math.abs(item._cy - last.avgCy) <= tol) {
        last.items.push(item);
        const n = last.items.length;
        last.avgCy = (last.avgCy * (n - 1) + item._cy) / n;
        last.avgH = (last.avgH * (n - 1) + item.h) / n;
        continue;
      }
    }
    bands.push({ avgCy: item._cy, avgH: item.h, items: [item] });
  }

  const ordered = [];
  for (const band of bands) {
    band.items.sort((a, b) => a.x - b.x || a._cy - b._cy);
    for (const { _cy, ...clean } of band.items) {
      ordered.push(clean);
    }
  }
  return ordered;
}

/**
 * Hit-test normalized pointer coordinates (nx, ny) against line boxes.
 * Prioritizes resize handles on the currently selected box, then box bodies (topmost/last first).
 * Returns { id, part: "nw"|"ne"|"sw"|"se"|"n"|"s"|"w"|"e"|"move" } or null.
 */
export function hitTestBox(boxes, nx, ny, { selectedId = null, handleRadius = 0.026 } = {}) {
  const list = boxes || [];
  const r = Math.max(0.01, handleRadius);

  const testHandles = (b) => {
    const x0 = b.x;
    const y0 = b.y;
    const x1 = b.x + b.w;
    const y1 = b.y + b.h;
    const mx = (x0 + x1) / 2;
    const my = (y0 + y1) / 2;
    const corners = [
      ["nw", x0, y0],
      ["ne", x1, y0],
      ["sw", x0, y1],
      ["se", x1, y1],
      ["w", x0, my],
      ["e", x1, my],
      ["n", mx, y0],
      ["s", mx, y1],
    ];
    for (const [part, hx, hy] of corners) {
      if (Math.hypot(nx - hx, ny - hy) <= r) return { id: b.id, part };
    }
    return null;
  };

  if (selectedId) {
    const sel = list.find((b) => b.id === selectedId);
    if (sel) {
      const handleHit = testHandles(sel);
      if (handleHit) return handleHit;
    }
  }

  for (let i = list.length - 1; i >= 0; i--) {
    const b = list[i];
    if (nx >= b.x && nx <= b.x + b.w && ny >= b.y && ny <= b.y + b.h) {
      return { id: b.id, part: "move" };
    }
  }
  return null;
}

/** Translate a normalized box by (dx, dy), clamped strictly within [0, 1]. */
export function moveBox(box, dx, dy) {
  const x = clamp(box.x + dx, 0, Math.max(0, 1 - box.w));
  const y = clamp(box.y + dy, 0, Math.max(0, 1 - box.h));
  return clampBox({ ...box, x, y });
}

/** Resize a normalized box using any of the 8 handles ("nw","ne","sw","se","n","s","w","e"). */
export function resizeBox(box, part, dx, dy) {
  let x0 = box.x;
  let y0 = box.y;
  let x1 = box.x + box.w;
  let y1 = box.y + box.h;

  if (part.includes("w")) x0 = clamp(x0 + dx, 0, x1 - MIN_BOX_W);
  if (part.includes("e")) x1 = clamp(x1 + dx, x0 + MIN_BOX_W, 1);
  if (part.includes("n")) y0 = clamp(y0 + dy, 0, y1 - MIN_BOX_H);
  if (part.includes("s")) y1 = clamp(y1 + dy, y0 + MIN_BOX_H, 1);

  return clampBox({
    ...box,
    x: x0,
    y: y0,
    w: x1 - x0,
    h: y1 - y0,
  });
}

/** Build a new manually drawn line box from drag start/end normalized coordinates. */
export function createManualBox(xStart, yStart, xEnd, yEnd, id = null) {
  const x0 = clamp(Math.min(xStart, xEnd), 0, 1);
  const y0 = clamp(Math.min(yStart, yEnd), 0, 1);
  const x1 = clamp(Math.max(xStart, xEnd), 0, 1);
  const y1 = clamp(Math.max(yStart, yEnd), 0, 1);
  if (x1 - x0 < MIN_BOX_W * 0.7 || y1 - y0 < MIN_BOX_H * 0.7) return null;
  return clampBox({
    id: id || `manual-${Date.now().toString(36)}`,
    x: x0,
    y: y0,
    w: Math.max(MIN_BOX_W, x1 - x0),
    h: Math.max(MIN_BOX_H, y1 - y0),
    score: 1,
    angle: 0,
    source: "manual",
    mergedCount: 1,
    text: "",
    tokens: 0,
    ocrMs: 0,
    edited: false,
  });
}

/** Reorder a line box array by moving item at `fromIndex` to `toIndex`. */
export function reorderLines(lines, fromIndex, toIndex) {
  const arr = [...(lines || [])];
  if (fromIndex < 0 || fromIndex >= arr.length || toIndex < 0 || toIndex >= arr.length) return arr;
  if (fromIndex === toIndex) return arr;
  const [item] = arr.splice(fromIndex, 1);
  arr.splice(toIndex, 0, item);
  return arr;
}

/**
 * Compute pixel crop bounds for TrOCR with gentle vertical/horizontal padding so tall ascenders
 * and descenders on handwritten lines are never clipped.
 */
export function computeCropRect(box, imgW, imgH, { padXRatio = 0.04, padYRatio = 0.14 } = {}) {
  const W = Math.max(1, Math.round(imgW));
  const H = Math.max(1, Math.round(imgH));
  const bw = box.w * W;
  const bh = box.h * H;
  const padX = Math.max(4, Math.round(bh * padXRatio + bw * 0.015));
  const padY = Math.max(4, Math.round(bh * padYRatio));
  const sx = clamp(Math.floor(box.x * W) - padX, 0, W - 2);
  const sy = clamp(Math.floor(box.y * H) - padY, 0, H - 2);
  const ex = clamp(Math.ceil((box.x + box.w) * W) + padX, sx + 2, W);
  const ey = clamp(Math.ceil((box.y + box.h) * H) + padY, sy + 2, H);
  return { sx, sy, sw: ex - sx, sh: ey - sy };
}

/** Summarize geometric metrics across detected line boxes (tilt, coverage, line count). */
export function computeBoxStats(boxes) {
  const list = boxes || [];
  if (list.length === 0) {
    return { count: 0, meanAbsAngle: 0, meanScore: 0, manualCount: 0 };
  }
  let absAngleSum = 0;
  let scoreSum = 0;
  let manualCount = 0;
  for (const b of list) {
    absAngleSum += Math.abs(Number(b.angle) || 0);
    scoreSum += Number(b.score) || 0;
    if (b.source === "manual") manualCount += 1;
  }
  return {
    count: list.length,
    meanAbsAngle: Number((absAngleSum / list.length).toFixed(1)),
    meanScore: Number((scoreSum / list.length).toFixed(3)),
    manualCount,
  };
}

// ── 4. MIT-Licensed TinyFix Bidirectional Contextual Proof Core ──────────────

export const TINYFIX_PAD = 0;
export const TINYFIX_START = 1;
export const TINYFIX_UNK = 2;
export const TINYFIX_NAME = 3;
export const TINYFIX_NUM = 4;
export const TINYFIX_SPECIAL_TOKENS = 5;
export const TINYFIX_LEFT_WINDOW = 16;
export const TINYFIX_RIGHT_WINDOW = 4;
export const TINYFIX_MAX_NEIGHBORS = 8;
export const TINYFIX_CANDIDATES = TINYFIX_MAX_NEIGHBORS + 1;

const TINYFIX_TOKEN_RE = /\n|[A-Za-z0-9]+(?:'[A-Za-z]+)?|[.,!?;:()\-"]/g;
const SENTENCE_OPENERS = new Set([".", "!", "?", ";", ":", '"', "("]);
const INFLECTION_ENDINGS = new Set(["", "s", "es", "ed", "d", "ing", "er", "est"]);
const MIN_STEM = 3;
const KNOWN_MIXUP_BONUS = 2;
const MAX_KNOWN_MIXUP_COST = 1.6;
const OTHER_WORD_PENALTY = 5;
const INFLECTION_PENALTY = 2;

const LOWER_WORD_RE = /^[a-z]+(?:'[a-z]+)?$/;
const LISTED_WORD_RE = /^[A-Za-z]+(?:'[A-Za-z]+)?$/;
export const PROSE_WORD_RE = /[A-Za-z']+/g;
const FENCED_CODE_RE = /```[\s\S]*?(?:```|$)/g;
const INLINE_CODE_RE = /`[^`\n]*(?:`|$)/gm;
export const NOT_PROSE_RE = /[@/\\_#\d]|\.\w/;

export const TINYFIX_MODES = Object.freeze({
  careful: Object.freeze({
    id: "careful",
    label: "Careful",
    threshold: 5,
    costWeight: 0.5,
    note: "~1 false edit per 2,000 words",
  }),
  eager: Object.freeze({
    id: "eager",
    label: "Eager",
    threshold: 3,
    costWeight: 1.5,
    note: "Higher catch rate on OCR slips",
  }),
});

export const DEFAULT_TINYFIX_MODE = "eager";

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
    "uvdoc dbnet trocr tinyfix dewarp dewarped dewarping opfs wasm webgpu"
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

export class WordTrie {
  constructor(words = []) {
    this.character = [0];
    this.firstChild = [-1];
    this.nextSibling = [-1];
    this.wordIndex = [-1];
    for (let i = 0; i < words.length; i++) this.insert(words[i], i);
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

// ── 5. Cross-Linked Transcript Assembly & Proof Decisions ────────────────────

export function countWords(text) {
  const matches = String(text || "").match(/[A-Za-z0-9]+(?:'[A-Za-z]+)?/g);
  return matches ? matches.length : 0;
}

/**
 * Join ordered line boxes into a single newline-delimited transcript while tracking exact
 * [start, end] offsets per line so TinyFix suggestions map 1:1 back to line boxes and DOM ranges.
 */
export function joinTranscriptLines(lines) {
  const ranges = [];
  let text = "";
  for (let i = 0; i < (lines || []).length; i++) {
    const line = lines[i];
    const lineText = String(line?.text || "").trim();
    if (i > 0) text += "\n";
    const start = text.length;
    text += lineText;
    const end = text.length;
    ranges.push({ lineIndex: i, lineId: line.id, start, end, text: lineText });
  }
  return { text, ranges };
}

/** Annotate TinyFix fixes with the lineId and line-local offsets they belong to. */
export function mapFixesToLines(fixes, lineRanges) {
  const ranges = lineRanges || [];
  return (fixes || []).map((fx) => {
    const owner = ranges.find((r) => fx.from >= r.start && fx.to <= r.end) || null;
    return {
      ...fx,
      lineId: owner ? owner.lineId : null,
      lineIndex: owner ? owner.lineIndex : -1,
      localFrom: owner ? fx.from - owner.start : fx.from,
      localTo: owner ? fx.to - owner.start : fx.to,
    };
  });
}

/** Apply accepted TinyFix decisions non-destructively to the joined transcript string. */
export function applyProofDecisions(sourceText, fixes, decisions = {}) {
  const src = String(sourceText || "");
  const active = (fixes || [])
    .filter((fx) => decisions[fx.id] === "accept")
    .sort((a, b) => a.from - b.from || b.to - a.to);

  if (active.length === 0) return src;
  let out = "";
  let cursor = 0;
  for (const fx of active) {
    if (fx.from < cursor || fx.to > src.length) continue;
    out += src.slice(cursor, fx.from);
    out += fx.replacement;
    cursor = fx.to;
  }
  out += src.slice(cursor);
  return out;
}

// ── 6. OWASP-Safe Exports (.md, .txt, .json) & OPFS Record Validation ────────

/** Strip control characters and neutralize spreadsheet/formula lead characters (=, +, -, @). */
export function sanitizeReportText(value) {
  const cleaned = String(value ?? "")
    .replace(/[\u0000-\u001f\u007f]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (/^[=+\-@\t\r]/.test(cleaned)) return `'${cleaned}`;
  return cleaned;
}

export function buildPlainTextExport(lines, fixes = [], decisions = {}) {
  const { text } = joinTranscriptLines(lines);
  return applyProofDecisions(text, fixes, decisions);
}

export function buildMarkdownExport({
  title,
  plateId,
  lines,
  fixes = [],
  decisions = {},
  diagnostics = {},
  createdAt = new Date().toISOString(),
}) {
  const cleanText = buildPlainTextExport(lines, fixes, decisions);
  const cleanLines = cleanText ? cleanText.split("\n") : [];
  const acceptedFixes = (fixes || []).filter((fx) => decisions[fx.id] === "accept");
  const out = [
    `# ${title || "Digitized Notebook Page"}`,
    "",
    `- **Captured:** ${createdAt}`,
    `- **Source:** ${plateId || "uploaded-photo"}`,
    `- **Lines recognized:** ${(lines || []).length} · **Words:** ${countWords(cleanText)}`,
    `- **UVDoc Dewarp:** ${diagnostics.dewarpMs != null ? `${diagnostics.dewarpMs} ms (RMS ${Number(diagnostics.correction || 0).toFixed(3)})` : "Skipped / Not run"}`,
    `- **DBNet Detection:** ${diagnostics.detMs != null ? `${diagnostics.detMs} ms` : "Not run"} · **TrOCR Read:** ${diagnostics.ocrTotalMs != null ? `${diagnostics.ocrTotalMs} ms (${diagnostics.ocrTokens || 0} tokens)` : "Not run"}`,
    `- **TinyFix Proof:** ${diagnostics.tinyfixMs != null ? `${diagnostics.tinyfixMs} ms (${fixes.length} flagged, ${acceptedFixes.length} accepted)` : "Not run"}`,
    "",
    "## Transcript",
    "",
  ];

  if (cleanLines.length === 0) {
    out.push("_No transcribed lines yet._");
  } else {
    for (const line of cleanLines) {
      out.push(line || "");
    }
  }

  if (acceptedFixes.length > 0) {
    out.push("", "## Accepted TinyFix Proof Edits", "");
    for (const fx of acceptedFixes) {
      const marginStr = Number.isFinite(fx.margin)
        ? `margin ${fx.margin >= 0 ? "+" : ""}${fx.margin.toFixed(2)}`
        : "dictionary";
      out.push(`- \`${fx.original}\` → **\`${fx.replacement}\`** (${fx.kind}, ${marginStr})`);
    }
  }
  out.push("");
  return out.join("\n");
}

export function buildAuditJsonExport({
  title,
  plateId,
  lines,
  fixes = [],
  decisions = {},
  diagnostics = {},
  createdAt = new Date().toISOString(),
}) {
  const { text: rawTranscript } = joinTranscriptLines(lines);
  const cleanTranscript = applyProofDecisions(rawTranscript, fixes, decisions);
  const boxStats = computeBoxStats(lines);

  return JSON.stringify(
    {
      schema: "webai.ink-notes-export.v1",
      createdAt,
      notebook: {
        title: sanitizeReportText(title || "Digitized Notebook Page"),
        sourcePlate: sanitizeReportText(plateId || "custom"),
        lineCount: (lines || []).length,
        wordCount: countWords(cleanTranscript),
        meanBoxTiltDeg: boxStats.meanAbsAngle,
        manualBoxCount: boxStats.manualCount,
      },
      models: {
        stage1Dewarp: {
          id: UVDOC_MODEL_ID,
          dtype: UVDOC_DTYPE,
          sizeMB: UVDOC_SIZE_MB,
          runtime: UVDOC_RUNTIME,
          license: UVDOC_LICENSE,
          ms: diagnostics.dewarpMs ?? null,
          correctionRms: diagnostics.correction ?? null,
        },
        stage2TextDetection: {
          id: DET_MODEL_ID,
          dtype: DET_DTYPE,
          sizeMB: DET_SIZE_MB,
          runtime: DET_RUNTIME,
          license: DET_LICENSE,
          ms: diagnostics.detMs ?? null,
        },
        stage3HandwritingOcr: {
          id: TROCR_MODEL_ID,
          dtype: TROCR_DTYPE,
          sizeMB: TROCR_SIZE_MB,
          runtime: TROCR_RUNTIME,
          license: TROCR_LICENSE,
          totalMs: diagnostics.ocrTotalMs ?? null,
          totalTokens: diagnostics.ocrTokens ?? 0,
        },
        stage4ContextualProof: {
          id: TINYFIX_MODEL_ID,
          revision: TINYFIX_REVISION,
          dtype: TINYFIX_DTYPE,
          sizeMB: TINYFIX_SIZE_MB,
          runtime: TINYFIX_RUNTIME,
          license: TINYFIX_LICENSE,
          ms: diagnostics.tinyfixMs ?? null,
        },
      },
      integrity: {
        nanCount: diagnostics.nanCount ?? 0,
        storageSource: sanitizeReportText(diagnostics.storageSource || "opfs"),
      },
      lines: (lines || []).map((line, index) => ({
        order: index + 1,
        id: sanitizeReportText(line.id),
        source: line.source === "manual" ? "manual" : "dbnet",
        box: { x: line.x, y: line.y, w: line.w, h: line.h },
        score: line.score ?? 1,
        angleDeg: line.angle ?? 0,
        text: sanitizeReportText(line.text || ""),
        tokens: line.tokens ?? 0,
        ocrMs: line.ocrMs ?? 0,
      })),
      proofFixes: (fixes || []).map((fx) => ({
        id: sanitizeReportText(fx.id),
        lineId: fx.lineId ? sanitizeReportText(fx.lineId) : null,
        original: sanitizeReportText(fx.original),
        replacement: sanitizeReportText(fx.replacement),
        kind: fx.kind,
        margin: fx.margin ?? null,
        confidence: fx.confidence ?? null,
        decision: decisions[fx.id] || "pending",
      })),
      transcript: {
        raw: sanitizeReportText(rawTranscript),
        proofed: sanitizeReportText(cleanTranscript),
      },
    },
    null,
    2,
  );
}

/** Validate and normalize a saved OPFS notebook record before loading it into the workspace. */
export function normalizeSavedNotebook(raw) {
  if (!raw || typeof raw !== "object") return null;
  const id = String(raw.id || "").replace(/[^a-z0-9_-]/gi, "");
  if (!id) return null;
  const title = String(raw.title || "Saved Notebook Page").slice(0, 120);
  const savedAt = typeof raw.savedAt === "string" ? raw.savedAt : new Date().toISOString();
  const lines = Array.isArray(raw.lines)
    ? raw.lines.slice(0, 80).map((b, idx) =>
        clampBox({
          id: String(b?.id || `line-${idx + 1}`).slice(0, 40),
          x: Number(b?.x) || 0,
          y: Number(b?.y) || 0,
          w: Number(b?.w) || MIN_BOX_W,
          h: Number(b?.h) || MIN_BOX_H,
          score: Number(b?.score) || 1,
          angle: Number(b?.angle) || 0,
          source: b?.source === "manual" ? "manual" : "dbnet",
          mergedCount: Math.max(1, Number(b?.mergedCount) || 1),
          text: String(b?.text || "").slice(0, 400),
          tokens: Number(b?.tokens) || 0,
          ocrMs: Number(b?.ocrMs) || 0,
          edited: Boolean(b?.edited),
        }),
      )
    : [];
  return {
    id,
    title,
    plateId: String(raw.plateId || "saved").slice(0, 60),
    savedAt,
    lines,
    previewDataUrl:
      typeof raw.previewDataUrl === "string" && raw.previewDataUrl.startsWith("data:image/")
        ? raw.previewDataUrl
        : null,
    diagnostics: raw.diagnostics && typeof raw.diagnostics === "object" ? raw.diagnostics : {},
  };
}
