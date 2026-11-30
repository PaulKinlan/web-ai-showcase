// Pure math, preprocessing, D-FINE character decoding, horizontal x-overlap NMS, CER alignment,
// and export formatters for rtr46/meiki.txt.recognition.v0 (meiki.text.rec.v0.960x32.onnx,
// 18,593,254 B = 18.59 MB decimal / 17.73 MiB binary, fp32, LGPL-3.0).
//
// Zero DOM dependencies so unit tests and the dedicated Web Worker share one exact source of truth.

export const MODEL_SLUG = "meiki-txt-recognition-v0";
export const MODEL_NAME = "meiki.txt.recognition.v0";
export const MODEL_ID = "rtr46/meiki.txt.recognition.v0";
export const MODEL_FILE = "meiki.text.rec.v0.960x32.onnx";
export const MODEL_URL =
  "https://huggingface.co/rtr46/meiki.txt.recognition.v0/resolve/main/meiki.text.rec.v0.960x32.onnx";
export const MODEL_BYTES = 18593254;
export const MODEL_SIZE_MB = 18.6;
export const MODEL_EXACT_MB = 18.59;
export const MODEL_MIB = 17.73;
export const OPTIONAL_VERTICAL_FILE = "meiki.text.rec.v0.vertical.32x480.onnx";
export const OPTIONAL_VERTICAL_BYTES = 12872961;
export const OPTIONAL_VERTICAL_MB = 12.87;
export const CACHE_NAME = "meiki-ocr-onnx-cache";

export const DEVICE = "wasm";
export const DTYPE = "fp32";
export const LICENSE = "lgpl-3.0";
export const TASK = "image-to-text";
export const MODALITY = "vision-language";
export const ORT_VERSION = "1.21.0";

export const INPUT_WIDTH = 960;
export const INPUT_HEIGHT = 32;
export const MAX_DETECTIONS = 48;
export const DEFAULT_CONFIDENCE = 0.1;
export const DEFAULT_X_OVERLAP = 0.3;
export const EPSILON = 1e-6;

// Paired Stage 2 model on multi-model/: ALREADY-BUILT models/opus-mt-ja-en/ (Apache-2.0)
export const OPUS_SLUG = "opus-mt-ja-en";
export const OPUS_HF_ID = "Helsinki-NLP/opus-mt-ja-en";
export const OPUS_LOADED_ID = "Xenova/opus-mt-ja-en";
export const OPUS_SIZE_MB = 108.7;
export const OPUS_EXACT_MB = 108.71;
export const OPUS_DTYPE = "q8";
export const OPUS_LICENSE = "apache-2.0";
export const COMBINED_MULTI_SIZE_MB = 127.3;

// Procedural typography plates rendered onto Canvas 2D (zero unledgered external raster images).
// Uses rgb(...) notation only so every file stays free of raw hex literals.
export const TYPOGRAPHY_PLATES = [
  {
    id: "tokyo-station",
    label: "Station Sign",
    text: "東京駅へようこそ Hello 2026",
    note: "Bilingual JR/station welcome banner (high-contrast light-on-slate)",
    theme: "slate",
    fontSize: 22,
    width: 960,
    height: 44,
    bg: "rgb(20 26 38)",
    fg: "rgb(245 247 252)",
    accent: "rgb(94 148 255)",
    border: "rgb(56 72 104)",
  },
  {
    id: "jrpg-dialogue",
    label: "JRPG Dialogue",
    text: "勇者は古い地図を開いて北の森へ向かった。",
    note: "Classic Japanese RPG single-line dialogue window (primary training domain)",
    theme: "jrpg",
    fontSize: 22,
    width: 960,
    height: 44,
    bg: "rgb(18 22 44)",
    fg: "rgb(252 252 255)",
    accent: "rgb(236 192 92)",
    border: "rgb(212 220 245)",
  },
  {
    id: "arcade-hud",
    label: "Arcade HUD",
    text: "STAGE 04 新宿ネオン街 スコア 98500",
    note: "Warm amber-on-charcoal game HUD mixing katakana, kanji, and ASCII",
    theme: "arcade",
    fontSize: 22,
    width: 960,
    height: 44,
    bg: "rgb(24 20 28)",
    fg: "rgb(252 214 102)",
    accent: "rgb(232 98 112)",
    border: "rgb(122 86 64)",
  },
  {
    id: "cafe-receipt",
    label: "Light Menu",
    text: "抹茶ラテ 480円・あんぱん 220円 合計700円",
    note: "Dark-ink-on-warm-paper banner testing inverted luminance contrast",
    theme: "paper",
    fontSize: 22,
    width: 960,
    height: 44,
    bg: "rgb(248 245 236)",
    fg: "rgb(24 22 20)",
    accent: "rgb(63 53 232)",
    border: "rgb(198 190 176)",
  },
];

export const MULTI_MODEL_PLATES = [
  {
    id: "mm-station",
    label: "Platform Notice",
    text: "東京駅へようこそ。次の電車は三番線です。",
    note: "Transit welcome & platform announcement",
    bg: "rgb(20 26 38)",
    fg: "rgb(245 247 252)",
    accent: "rgb(94 148 255)",
    border: "rgb(56 72 104)",
    fontSize: 22,
    width: 960,
    height: 44,
  },
  {
    id: "mm-jrpg",
    label: "RPG Quest",
    text: "勇者は古い地図を開いて北の森へ向かった。",
    note: "Visual novel / JRPG narration banner",
    bg: "rgb(18 22 44)",
    fg: "rgb(252 252 255)",
    accent: "rgb(236 192 92)",
    border: "rgb(212 220 245)",
    fontSize: 22,
    width: 960,
    height: 44,
  },
  {
    id: "mm-cafe",
    label: "Cafe Special",
    text: "本日の特別メニューは抹茶ラテと焼きたてのパンです。",
    note: "Bakery / cafe daily menu board",
    bg: "rgb(248 245 236)",
    fg: "rgb(24 22 20)",
    accent: "rgb(63 53 232)",
    border: "rgb(198 190 176)",
    fontSize: 22,
    width: 960,
    height: 44,
  },
  {
    id: "mm-browser",
    label: "Local AI Banner",
    text: "この翻訳はブラウザの中で完全に動作します。",
    note: "On-device software status message",
    bg: "rgb(22 30 34)",
    fg: "rgb(238 250 245)",
    accent: "rgb(82 196 154)",
    border: "rgb(64 98 92)",
    fontSize: 22,
    width: 960,
    height: 44,
  },
];

// Multi-line procedural sheets for practical/ (subtitle & manga horizontal strip extraction).
export const MULTI_LINE_SHEETS = [
  {
    id: "jrpg-log",
    label: "JRPG Dialogue Log (5 lines)",
    width: 960,
    height: 360,
    bg: "rgb(18 22 36)",
    fg: "rgb(248 250 255)",
    border: "rgb(86 102 146)",
    headerBg: "rgb(28 36 62)",
    headerText: "SCENE 12 · 夜の図書館 (SUBTITLE CAPTURE)",
    lines: [
      { text: "静かな図書館に時計の音だけが響いていた。", startSec: 0, endSec: 3 },
      { text: "彼女は机の上の古い日記をそっと開いた。", startSec: 3, endSec: 6 },
      { text: "そこには十年前の約束が書かれていた。", startSec: 6, endSec: 9 },
      { text: "「明日の朝、東京駅の時計台で待っている」", startSec: 9, endSec: 12 },
      { text: "窓の外では静かに雪が降り始めていた。", startSec: 12, endSec: 15 },
    ],
  },
  {
    id: "station-board",
    label: "Station Departure Board (5 lines)",
    width: 960,
    height: 360,
    bg: "rgb(16 19 24)",
    fg: "rgb(252 222 128)",
    border: "rgb(72 78 92)",
    headerBg: "rgb(28 33 44)",
    headerText: "TOKYO CENTRAL · 出発案内 BOARD",
    lines: [
      { text: "08:15 のぞみ12号 新大阪ゆき 14番線", startSec: 0, endSec: 2.5 },
      { text: "08:24 山手線 内回り 渋谷・新宿方面", startSec: 2.5, endSec: 5 },
      { text: "08:30 中央線 快速 高尾ゆき 2番線", startSec: 5, endSec: 7.5 },
      { text: "08:42 成田エクスプレス 成田空港ゆき", startSec: 7.5, endSec: 10 },
      { text: "本日は全線平常通り運転しています。", startSec: 10, endSec: 13 },
    ],
  },
  {
    id: "manga-strips",
    label: "Manga Paper Strips (4 lines)",
    width: 960,
    height: 304,
    bg: "rgb(248 245 236)",
    fg: "rgb(22 20 18)",
    border: "rgb(176 168 154)",
    headerBg: "rgb(236 230 218)",
    headerText: "CHAPTER 03 · 放課後の屋上 (LIGHT PAPER)",
    lines: [
      { text: "放課後の屋上は風がとても気持ちいい。", startSec: 0, endSec: 3 },
      { text: "「ねえ、来週の文化祭の準備は終わった？」", startSec: 3, endSec: 6 },
      { text: "「看板の文字なら今ちょうど描き終えたよ！」", startSec: 6, endSec: 9 },
      { text: "二人は夕焼けの街を見ながら笑った。", startSec: 9, endSec: 12 },
    ],
  },
];

// High-chroma colored banner + >48-character overflow corpus for wild/ stress lab.
export const WILD_TEST_LINES = {
  18: "東京駅へようこそ。次の電車は三番線。",
  36: "東京駅へようこそ。次の電車は三番線です。お忘れ物のないようご注意ください。",
  48:
    "東京駅へようこそ。次の電車は三番線です。お忘れ物のないようご注意ください。本日もご利用ありがとう。",
  60:
    "東京駅へようこそ。次の電車は三番線です。お忘れ物のないようご注意ください。本日もご利用ありがとうございます。良い旅を！",
  72:
    "東京駅へようこそ。次の電車は三番線です。お忘れ物のないようご注意ください。本日もご利用ありがとうございます。良い旅をお過ごしください。2026",
};

export function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    throw new Error(`Invalid image dimensions: ${width}×${height}`);
  }
  return { width: Math.round(w), height: Math.round(h) };
}

/**
 * Compute exact aspect-preserving resize + right/bottom black zero-pad geometry matching
 * rtr46/meiki.txt.recognition.v0 inference.py (height=32, max width=960).
 */
export function computeLineResizeLayout(
  origW,
  origH,
  targetW = INPUT_WIDTH,
  targetH = INPUT_HEIGHT,
) {
  const { width, height } = validateImageDimensions(origW, origH);
  let newH = targetH;
  let newW = Math.max(1, Math.round(width * (newH / height)));
  let clippedByWidth = false;

  if (newW > targetW) {
    clippedByWidth = true;
    const scale = targetW / newW;
    newW = targetW;
    newH = Math.max(1, Math.round(newH * scale));
  }

  return {
    origW: width,
    origH: height,
    effectiveW: newW,
    effectiveH: newH,
    targetW,
    targetH,
    padRight: targetW - newW,
    padBottom: targetH - newH,
    clippedByWidth,
  };
}

/**
 * Pack a 960×32 RGBA Uint8ClampedArray into CHW float32 [1, 3, height, width] scaled to [0, 1].
 * Supports "rgb" (Canvas ImageData order) and "bgr" (OpenCV cv2.imread order used by inference.py).
 */
export function rgbaToMeikiFloat32CHW(
  rgba,
  width = INPUT_WIDTH,
  height = INPUT_HEIGHT,
  channelOrder = "rgb",
) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const planeSize = w * h;
  if (!rgba || rgba.length < planeSize * 4) {
    throw new Error(`Expected RGBA buffer of at least ${planeSize * 4} bytes.`);
  }
  const out = new Float32Array(3 * planeSize);
  const isBgr = channelOrder === "bgr";
  const c0Offset = isBgr ? 2 : 0;
  const c2Offset = isBgr ? 0 : 2;
  const inv255 = 1 / 255;

  for (let i = 0; i < planeSize; i++) {
    const p = i * 4;
    out[i] = rgba[p + c0Offset] * inv255;
    out[planeSize + i] = rgba[p + 1] * inv255;
    out[2 * planeSize + i] = rgba[p + c2Offset] * inv255;
  }
  return out;
}

/**
 * Safely decode an integer/BigInt Unicode codepoint returned by meiki.txt.recognition.v0.
 * Guards against out-of-range or surrogate values so String.fromCodePoint never throws.
 */
export function safeDecodeCodePoint(rawCode) {
  const cp = typeof rawCode === "bigint" ? Number(rawCode) : Number(rawCode);
  const valid = Number.isInteger(cp) &&
    cp > 0 &&
    cp <= 0x10ffff &&
    !(cp >= 0xd800 && cp <= 0xdfff);
  if (!valid) {
    return { char: "", codePoint: Number.isFinite(cp) ? cp : -1, hex: "INVALID", valid: false };
  }
  return {
    char: String.fromCodePoint(cp),
    codePoint: cp,
    hex: `U+${cp.toString(16).toUpperCase().padStart(4, "0")}`,
    valid: true,
  };
}

/** Classify a decoded single character by Japanese/ASCII script category. */
export function classifyCharScript(ch) {
  if (!ch) return "other";
  const cp = ch.codePointAt(0) ?? 0;
  if (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0xf900 && cp <= 0xfaff)
  ) {
    return "kanji";
  }
  if (cp >= 0x3040 && cp <= 0x309f) return "hiragana";
  if ((cp >= 0x30a0 && cp <= 0x30ff) || (cp >= 0xff65 && cp <= 0xff9f)) return "katakana";
  if (cp >= 0x20 && cp <= 0x7e) return "ascii";
  if ((cp >= 0x3000 && cp <= 0x303f) || (cp >= 0xff01 && cp <= 0xff60)) return "punct";
  return "other";
}

/**
 * Post-process raw D-FINE [charCodes, boxes, scores] outputs into sorted characters + boxes,
 * implementing exact horizontal x-interval overlap NMS from rtr46/meiki.txt.recognition.v0
 * inference.py (overlap / candWidth > xOverlapThreshold), plus suppressed-candidate diagnostics.
 */
export function postprocessMeikiDetections({
  charCodes,
  boxes,
  scores,
  origW,
  origH,
  effectiveW,
  effectiveH = INPUT_HEIGHT,
  confidenceThreshold = DEFAULT_CONFIDENCE,
  xOverlapThreshold = DEFAULT_X_OVERLAP,
}) {
  const n = Math.min(
    charCodes?.length ?? 0,
    scores?.length ?? 0,
    Math.floor((boxes?.length ?? 0) / 4),
  );
  const safeEffW = Math.max(1, Number(effectiveW) || INPUT_WIDTH);
  const safeEffH = Math.max(1, Number(effectiveH) || INPUT_HEIGHT);
  const safeOrigW = Math.max(1, Number(origW) || safeEffW);
  const safeOrigH = Math.max(1, Number(origH) || safeEffH);
  const confCut = clamp(Number(confidenceThreshold) || 0, 0, 1);
  const overlapCut = clamp(Number(xOverlapThreshold) ?? DEFAULT_X_OVERLAP, 0, 1.01);

  let nanCount = 0;
  let filteredBelowConf = 0;
  const rawSlots = [];
  const candidates = [];

  for (let i = 0; i < n; i++) {
    const score = Number(scores[i]);
    const rx1Raw = Number(boxes[i * 4]);
    const ry1Raw = Number(boxes[i * 4 + 1]);
    const rx2Raw = Number(boxes[i * 4 + 2]);
    const ry2Raw = Number(boxes[i * 4 + 3]);
    const decoded = safeDecodeCodePoint(charCodes[i]);

    if (
      !Number.isFinite(score) ||
      !Number.isFinite(rx1Raw) ||
      !Number.isFinite(ry1Raw) ||
      !Number.isFinite(rx2Raw) ||
      !Number.isFinite(ry2Raw)
    ) {
      nanCount++;
      continue;
    }

    const rx1 = clamp(Math.min(rx1Raw, rx2Raw), 0, safeEffW);
    const rx2 = clamp(Math.max(rx1Raw, rx2Raw), 0, safeEffW);
    const ry1 = clamp(Math.min(ry1Raw, ry2Raw), 0, safeEffH);
    const ry2 = clamp(Math.max(ry1Raw, ry2Raw), 0, safeEffH);
    const inPaddingOnly = rx2 - rx1 < 1 || ry2 - ry1 < 1;

    const cx1 = (rx1 / safeEffW) * safeOrigW;
    const cx2 = (rx2 / safeEffW) * safeOrigW;
    const cy1 = (ry1 / safeEffH) * safeOrigH;
    const cy2 = (ry2 / safeEffH) * safeOrigH;

    const slot = {
      slotIndex: i,
      char: decoded.char,
      codePoint: decoded.codePoint,
      hex: decoded.hex,
      validCode: decoded.valid,
      script: classifyCharScript(decoded.char),
      score,
      bbox: [Math.round(cx1), Math.round(cy1), Math.round(cx2), Math.round(cy2)],
      recBox: [
        Math.round(rx1 * 10) / 10,
        Math.round(ry1 * 10) / 10,
        Math.round(rx2 * 10) / 10,
        Math.round(ry2 * 10) / 10,
      ],
      xInterval: [cx1, cx2],
      status: "below-cutoff",
      suppressedBySlot: null,
      overlapRatio: 0,
    };
    rawSlots.push(slot);

    if (score < confCut || !decoded.valid || inPaddingOnly) {
      filteredBelowConf++;
      continue;
    }
    candidates.push(slot);
  }

  // Sort high-confidence first for greedy horizontal x-overlap NMS (exact inference.py logic)
  candidates.sort((a, b) => b.score - a.score || a.xInterval[0] - b.xInterval[0]);

  const accepted = [];
  const suppressedByNms = [];

  for (const cand of candidates) {
    const [x1c, x2c] = cand.xInterval;
    const widthC = x2c - x1c + EPSILON;
    let keeper = null;
    let maxRatio = 0;

    for (const acc of accepted) {
      const [x1a, x2a] = acc.xInterval;
      const overlap = Math.max(0, Math.min(x2c, x2a) - Math.max(x1c, x1a));
      const ratio = overlap / widthC;
      if (ratio > overlapCut && ratio > maxRatio) {
        maxRatio = ratio;
        keeper = acc;
      }
    }

    if (keeper) {
      cand.status = "nms-suppressed";
      cand.suppressedBySlot = keeper.slotIndex;
      cand.suppressedByChar = keeper.char;
      cand.overlapRatio = Math.round(maxRatio * 1000) / 1000;
      suppressedByNms.push(cand);
    } else {
      cand.status = "accepted";
      accepted.push(cand);
    }
  }

  // Sort accepted left-to-right for reading order
  accepted.sort((a, b) => a.xInterval[0] - b.xInterval[0]);
  accepted.forEach((item, idx) => {
    item.order = idx;
  });

  const text = accepted.map((c) => c.char).join("");
  const scriptCounts = { kanji: 0, hiragana: 0, katakana: 0, ascii: 0, punct: 0, other: 0 };
  let scoreSum = 0;
  let minConfidence = accepted.length ? 1 : 0;
  let maxConfidence = 0;

  for (const item of accepted) {
    scriptCounts[item.script] = (scriptCounts[item.script] || 0) + 1;
    scoreSum += item.score;
    if (item.score < minConfidence) minConfidence = item.score;
    if (item.score > maxConfidence) maxConfidence = item.score;
  }

  const meanConfidence = accepted.length ? scoreSum / accepted.length : 0;

  return {
    text,
    accepted,
    suppressedByNms,
    rawSlots,
    rawCount: n,
    aboveConfCount: candidates.length,
    filteredBelowConf,
    meanConfidence: Math.round(meanConfidence * 10000) / 10000,
    minConfidence: Math.round(minConfidence * 10000) / 10000,
    maxConfidence: Math.round(maxConfidence * 10000) / 10000,
    hitDetectorCap: accepted.length >= MAX_DETECTIONS - 4,
    scriptCounts,
    nanCount,
    confidenceThreshold: confCut,
    xOverlapThreshold: overlapCut,
  };
}

/**
 * Compute Character Error Rate (CER), Levenshtein edit distance, and per-character alignment ops
 * between a ground-truth Unicode string and a recognized hypothesis (used by wild/ stress lab).
 */
export function computeCer(reference, hypothesis, { ignoreSpaces = true } = {}) {
  const norm = (s) => {
    const str = String(s ?? "");
    const cleaned = ignoreSpaces ? str.replace(/\s+/g, "") : str;
    return Array.from(cleaned);
  };
  const ref = norm(reference);
  const hyp = norm(hypothesis);
  const m = ref.length;
  const n = hyp.length;

  const dp = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;

  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }

  // Backtrack alignment operations for visual diff display
  const ops = [];
  let i = m;
  let j = n;
  let matches = 0;
  let substitutions = 0;
  let deletions = 0;
  let insertions = 0;

  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && ref[i - 1] === hyp[j - 1] && dp[i][j] === dp[i - 1][j - 1]) {
      ops.push({ op: "match", ref: ref[i - 1], hyp: hyp[j - 1] });
      matches++;
      i--;
      j--;
    } else if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + 1) {
      ops.push({ op: "sub", ref: ref[i - 1], hyp: hyp[j - 1] });
      substitutions++;
      i--;
      j--;
    } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
      ops.push({ op: "del", ref: ref[i - 1], hyp: "" });
      deletions++;
      i--;
    } else {
      ops.push({ op: "ins", ref: "", hyp: hyp[j - 1] });
      insertions++;
      j--;
    }
  }
  ops.reverse();

  const edits = dp[m][n];
  const cer = m === 0 ? (n === 0 ? 0 : 1) : edits / m;
  const accuracy = clamp(1 - cer, 0, 1);

  return {
    refLength: m,
    hypLength: n,
    edits,
    matches,
    substitutions,
    deletions,
    insertions,
    cerPct: Math.round(cer * 1000) / 10,
    accuracyPct: Math.round(accuracy * 1000) / 10,
    ops,
  };
}

/** Compute default horizontal strip rectangles tightly framing each line of a procedural sheet. */
export function buildDefaultStripsForSheet(sheet) {
  const lines = sheet?.lines || [];
  const headerH = 44;
  const padX = 20;
  const usableH = Math.max(40, (sheet?.height || 360) - headerH - 16);
  const rowH = Math.floor(usableH / Math.max(1, lines.length));
  const stripH = Math.max(32, Math.min(40, rowH - 16));
  const maxW = Math.max(64, (sheet?.width || 960) - padX * 2);

  return lines.map((line, idx) => {
    const rowTop = headerH + 8 + idx * rowH;
    const y = Math.round(rowTop + (rowH - stripH) / 2);
    // Estimate tight horizontal crop width matching 24px Japanese/ASCII glyph advance
    let estUnits = 0;
    for (const ch of Array.from(String(line.text || ""))) {
      estUnits += (ch.codePointAt(0) ?? 0) <= 0x7e ? 0.62 : 1.02;
    }
    const tightW = clamp(Math.ceil(estUnits * 24 + 28), 160, maxW);
    return {
      id: `strip-${idx + 1}`,
      label: `Line ${idx + 1}`,
      x: padX,
      y,
      w: tightW,
      h: stripH,
      startSec: line.startSec ?? idx * 3,
      endSec: line.endSec ?? (idx + 1) * 3,
      expectedText: line.text || "",
      status: "queued",
      text: "",
      charCount: 0,
      meanConfidence: 0,
      inferMs: null,
      nanCount: 0,
      chars: [],
    };
  });
}

// ── OWASP Formula-Safe CSV & SubRip (.srt) Export Formatters ─────────────────

export function csvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r =+\-@]/.test(s)) {
    // Prefix leading spreadsheet formula characters (OWASP CSV Injection mitigation)
    if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replaceAll('"', '""')}"`;
  }
  return s;
}

export function formatSrtTimestamp(seconds) {
  const clamped = Math.max(0, Number(seconds) || 0);
  const totalMs = Math.round(clamped * 1000);
  const hrs = Math.floor(totalMs / 3600000);
  const mins = Math.floor((totalMs % 3600000) / 60000);
  const secs = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${
    String(secs).padStart(2, "0")
  },${String(ms).padStart(3, "0")}`;
}

export function formatStripsAsSrt(strips) {
  const blocks = [];
  let cue = 0;
  for (const s of strips || []) {
    const lineText = String(s.text ?? "").replace(/\r?\n/g, " ").trim();
    if (!lineText) continue;
    cue += 1;
    const start = formatSrtTimestamp(s.startSec ?? (cue - 1) * 3);
    const end = formatSrtTimestamp(Math.max((s.startSec ?? 0) + 0.5, s.endSec ?? cue * 3));
    blocks.push(`${cue}\n${start} --> ${end}\n${lineText}`);
  }
  return blocks.join("\n\n") + (blocks.length ? "\n" : "");
}

export function formatCharactersCsv(chars) {
  const header = "order,char,unicode,script,confidence,x1,y1,x2,y2,rec_x1,rec_y1,rec_x2,rec_y2";
  const rows = (chars || []).map((c, idx) =>
    [
      idx + 1,
      c.char,
      c.hex,
      c.script,
      Number(c.score ?? 0).toFixed(4),
      c.bbox?.[0] ?? 0,
      c.bbox?.[1] ?? 0,
      c.bbox?.[2] ?? 0,
      c.bbox?.[3] ?? 0,
      c.recBox?.[0] ?? 0,
      c.recBox?.[1] ?? 0,
      c.recBox?.[2] ?? 0,
      c.recBox?.[3] ?? 0,
    ].map(csvCell).join(",")
  );
  return [header, ...rows].join("\n") + "\n";
}

export function formatStripBatchCsv(strips) {
  const header =
    "strip_index,label,x,y,w,h,start_time,end_time,status,char_count,mean_conf,infer_ms,recognized_text";
  const rows = (strips || []).map((s, idx) =>
    [
      idx + 1,
      s.label || `Line ${idx + 1}`,
      Math.round(s.x ?? 0),
      Math.round(s.y ?? 0),
      Math.round(s.w ?? 0),
      Math.round(s.h ?? 0),
      formatSrtTimestamp(s.startSec ?? idx * 3),
      formatSrtTimestamp(s.endSec ?? (idx + 1) * 3),
      s.status || "queued",
      s.charCount ?? 0,
      Number(s.meanConfidence ?? 0).toFixed(4),
      s.inferMs ?? "",
      s.text ?? "",
    ].map(csvCell).join(",")
  );
  return [header, ...rows].join("\n") + "\n";
}

export function formatStressAuditCsv(rows) {
  const header =
    "condition,channel_order,blur_px,font_px,target_chars,detected_chars,cap_hit,cer_pct,accuracy_pct,mean_conf,infer_ms,recognized_text";
  const lines = (rows || []).map((r) =>
    [
      r.label,
      r.channelOrder,
      r.blurPx,
      r.fontPx,
      r.targetChars,
      r.detectedChars,
      r.capHit ? "yes" : "no",
      r.cerPct,
      r.accuracyPct,
      Number(r.meanConf ?? 0).toFixed(4),
      r.inferMs,
      r.text ?? "",
    ].map(csvCell).join(",")
  );
  return [header, ...lines].join("\n") + "\n";
}

export function formatMultiModelCsv(entries) {
  const header =
    "source,ocr_chars,ocr_mean_conf,ocr_ms,beams,translation_ms,ocr_japanese,english_translation";
  const lines = (entries || []).map((e) =>
    [
      e.source,
      e.ocrChars,
      Number(e.ocrMeanConf ?? 0).toFixed(4),
      e.ocrMs,
      e.beams,
      e.translationMs,
      e.japanese,
      e.english,
    ].map(csvCell).join(",")
  );
  return [header, ...lines].join("\n") + "\n";
}
