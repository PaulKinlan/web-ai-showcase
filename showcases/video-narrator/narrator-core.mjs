// Pure, zero-DOM mathematics, shot-boundary detection, Ken-Burns reel framing,
// WebVTT / Markdown / OWASP-safe CSV / JSON formatting, audio-description ducking,
// timeline stitching, and 24 kHz WAV encoding for Video Narrator (/showcases/video-narrator/).
//
// Zero DOM access and zero CDN pins so Node unit tests import every helper directly.

export const DINOV3_MODEL_ID = "onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX";
export const DINOV3_UPSTREAM_MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m";
export const DINOV3_RUNTIME = "transformers.js";
export const DINOV3_DTYPE = "q8";
export const DINOV3_SIZE_MB = 21.94;
export const DINOV3_WEBGPU_SIZE_MB = 14.83;
export const DINOV3_LICENSE = "DINOv3 License";

export const CAPTION_MODEL_ID = "Xenova/vit-gpt2-image-captioning";
export const CAPTION_UPSTREAM_MODEL = "nlpconnect/vit-gpt2-image-captioning";
export const CAPTION_RUNTIME = "transformers.js";
export const CAPTION_DTYPE = "q8";
export const CAPTION_SIZE_MB = 250;
export const CAPTION_LICENSE = "Apache-2.0";

export const TTS_MODEL_ID = "KittenML/kitten-tts-nano-0.8-int8";
export const TTS_UPSTREAM_MODEL = "KittenML/kitten-tts-nano-0.8-int8";
export const TTS_RUNTIME = "onnxruntime-web";
export const TTS_DTYPE = "int8";
export const TTS_SIZE_MB = 27.65;
export const TTS_LICENSE = "Apache-2.0";

export const TOTAL_PACK_SIZE_MB =
  Math.round((DINOV3_SIZE_MB + CAPTION_SIZE_MB + TTS_SIZE_MB) * 10) / 10;

export const TTS_SAMPLE_RATE = 24000;
export const DEFAULT_CUT_THRESHOLD = 0.72;
export const MIN_CUT_THRESHOLD = 0.4;
export const MAX_CUT_THRESHOLD = 0.95;
export const DEFAULT_SAMPLE_INTERVAL_SEC = 1.0;
export const MAX_SAMPLE_FRAMES = 36;
export const MAX_UPLOAD_BYTES = 150 * 1024 * 1024;
export const DINO_INPUT_EDGE = 224;
export const THUMB_WIDTH = 240;
export const THUMB_HEIGHT = 135;

export const KITTEN_VOICES = Object.freeze([
  Object.freeze({
    alias: "Bella",
    key: "expr-voice-2-f",
    gender: "Female",
    tone: "Warm expressive narrator",
  }),
  Object.freeze({
    alias: "Jasper",
    key: "expr-voice-2-m",
    gender: "Male",
    tone: "Clear resonant studio host",
  }),
  Object.freeze({
    alias: "Luna",
    key: "expr-voice-3-f",
    gender: "Female",
    tone: "Bright nimble storyteller",
  }),
  Object.freeze({
    alias: "Bruno",
    key: "expr-voice-3-m",
    gender: "Male",
    tone: "Grounded baritone reader",
  }),
  Object.freeze({
    alias: "Rosie",
    key: "expr-voice-4-f",
    gender: "Female",
    tone: "Lively conversational guide",
  }),
  Object.freeze({
    alias: "Hugo",
    key: "expr-voice-4-m",
    gender: "Male",
    tone: "Brisk authoritative anchor",
  }),
  Object.freeze({
    alias: "Kiki",
    key: "expr-voice-5-f",
    gender: "Female",
    tone: "Crisp energetic announcer",
  }),
  Object.freeze({
    alias: "Leo",
    key: "expr-voice-5-m",
    gender: "Male",
    tone: "Calm natural narrator",
  }),
]);

// Curated multi-shot video reels composed strictly from ledgered, zero-people media/assets/*.webp
// plates (verified in media/manifest.json and image-provenance/ledger.json).
export const SAMPLE_REELS = Object.freeze([
  Object.freeze({
    id: "everyday-outdoors",
    label: "Everyday Living & Outdoors",
    badge: "12.0s · 4 shots · Cat · Bike · Yosemite · Pizza",
    durationSec: 12.0,
    ambientHz: [174.61, 220.0, 261.63],
    shots: Object.freeze([
      Object.freeze({
        assetId: "obj-cat",
        label: "Cat on Sofa",
        url: "../../media/assets/obj-cat.webp",
        startSec: 0.0,
        endSec: 3.0,
        creator: "Smirkybec",
        license: "CC BY-SA 4.0",
        sourceUrl: "https://commons.wikimedia.org/wiki/File:Female_cat_sitting_down_on_sofa.jpg",
        motion: Object.freeze({
          startScale: 1.0,
          endScale: 1.08,
          startX: 0.5,
          endX: 0.48,
          startY: 0.44,
          endY: 0.42,
        }),
      }),
      Object.freeze({
        assetId: "bicycle-object",
        label: "Mountain Bike",
        url: "../../media/assets/bicycle-object.webp",
        startSec: 3.0,
        endSec: 6.0,
        creator: "Ingolfson",
        license: "Public domain",
        sourceUrl: "https://commons.wikimedia.org/wiki/File%3AMountain_Bike_In_The_Snow.jpg",
        motion: Object.freeze({
          startScale: 1.02,
          endScale: 1.1,
          startX: 0.48,
          endX: 0.52,
          startY: 0.5,
          endY: 0.48,
        }),
      }),
      Object.freeze({
        assetId: "obj-river",
        label: "Yosemite Valley",
        url: "../../media/assets/obj-river.webp",
        startSec: 6.0,
        endSec: 9.0,
        creator: "King of Hearts",
        license: "CC BY-SA 3.0",
        sourceUrl:
          "https://commons.wikimedia.org/wiki/File:Valley_View_Yosemite_August_2013_002.jpg",
        motion: Object.freeze({
          startScale: 1.0,
          endScale: 1.09,
          startX: 0.52,
          endX: 0.48,
          startY: 0.5,
          endY: 0.47,
        }),
      }),
      Object.freeze({
        assetId: "food-pizza",
        label: "Pizza Plate",
        url: "../../media/assets/food-pizza.webp",
        startSec: 9.0,
        endSec: 12.0,
        creator: "JIP",
        license: "CC BY-SA 4.0",
        sourceUrl:
          "https://commons.wikimedia.org/wiki/File:Convenience_food_pizza_on_a_round_plate.jpg",
        motion: Object.freeze({
          startScale: 1.0,
          endScale: 1.08,
          startX: 0.5,
          endX: 0.52,
          startY: 0.5,
          endY: 0.52,
        }),
      }),
    ]),
  }),
  Object.freeze({
    id: "city-kitchen-trails",
    label: "City, Kitchen & Trails",
    badge: "12.0s · 4 shots · Dog · Bedroom · Evora · Sushi",
    durationSec: 12.0,
    ambientHz: [196.0, 246.94, 293.66],
    shots: Object.freeze([
      Object.freeze({
        assetId: "dog-outdoor",
        label: "Dog on Grass",
        url: "../../media/assets/dog-outdoor.webp",
        startSec: 0.0,
        endSec: 3.0,
        creator: "Tudor Washington Collins",
        license: "CC BY 4.0",
        sourceUrl:
          "https://commons.wikimedia.org/wiki/File%3APortrait_of_a_dog_standing_on_the_grass_(AM_76499-1).jpg",
        motion: Object.freeze({
          startScale: 1.0,
          endScale: 1.08,
          startX: 0.48,
          endX: 0.52,
          startY: 0.48,
          endY: 0.46,
        }),
      }),
      Object.freeze({
        assetId: "obj-room",
        label: "Historic Bedroom",
        url: "../../media/assets/obj-room.webp",
        startSec: 3.0,
        endSec: 6.0,
        creator: "Sgerbic",
        license: "CC BY-SA 4.0",
        sourceUrl:
          "https://commons.wikimedia.org/wiki/File:Winchester_Mystery_House_bedroom_with_massive_headboard.jpg",
        motion: Object.freeze({
          startScale: 1.0,
          endScale: 1.08,
          startX: 0.52,
          endX: 0.48,
          startY: 0.5,
          endY: 0.48,
        }),
      }),
      Object.freeze({
        assetId: "city-street",
        label: "Evora Street",
        url: "../../media/assets/city-street.webp",
        startSec: 6.0,
        endSec: 9.0,
        creator: "Ken & Nyetta",
        license: "CC BY 2.0",
        sourceUrl: "https://commons.wikimedia.org/wiki/File%3AEvora_Street_Scene_-_Apr_2011.jpg",
        motion: Object.freeze({
          startScale: 1.02,
          endScale: 1.1,
          startX: 0.5,
          endX: 0.5,
          startY: 0.48,
          endY: 0.44,
        }),
      }),
      Object.freeze({
        assetId: "food-sushi",
        label: "Sushi Platter",
        url: "../../media/assets/food-sushi.webp",
        startSec: 9.0,
        endSec: 12.0,
        creator: "Priscila Guimarães",
        license: "CC BY-SA 2.0",
        sourceUrl:
          "https://commons.wikimedia.org/wiki/File:Sushi_platter_with_omelette,_cooked_salmon,_kani_and_cucumber_sushi.jpg",
        motion: Object.freeze({
          startScale: 1.0,
          endScale: 1.08,
          startX: 0.49,
          endX: 0.52,
          startY: 0.5,
          endY: 0.48,
        }),
      }),
    ]),
  }),
]);

export const EXPORT_CSV_COLUMNS = Object.freeze([
  "shot_index",
  "start_vtt",
  "end_vtt",
  "start_sec",
  "end_sec",
  "duration_sec",
  "dinov3_cut_cosine",
  "description",
  "caption_tokens",
  "caption_ms",
  "tts_voice",
  "tts_duration_sec",
  "tts_rms",
]);

export function clampNumber(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

export function cosineSimilarity(vecA, vecB) {
  if (!vecA || !vecB || !vecA.length || vecA.length !== vecB.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < vecA.length; i++) {
    const a = Number(vecA[i]);
    const b = Number(vecB[i]);
    if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  if (!(denom > 0)) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

/**
 * White-flatten RGBA canvas pixels to a contiguous 3-channel RGB Uint8ClampedArray for
 * models/dinov3-vits16/worker.js `extract` (prevents black-matte artifacts on transparent inputs).
 */
export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const w = Math.max(0, Math.trunc(Number(width) || 0));
  const h = Math.max(0, Math.trunc(Number(height) || 0));
  const pxCount = w * h;
  if (!rgba || rgba.length < pxCount * 4 || pxCount === 0) {
    throw new Error(`Invalid RGBA buffer for ${w}x${h} frame.`);
  }
  const rgb = new Uint8ClampedArray(pxCount * 3);
  for (let i = 0, j = 0; i < pxCount * 4; i += 4, j += 3) {
    const alpha = rgba[i + 3] / 255;
    const inv = 1 - alpha;
    rgb[j] = Math.round(rgba[i] * alpha + 255 * inv);
    rgb[j + 1] = Math.round(rgba[i + 1] * alpha + 255 * inv);
    rgb[j + 2] = Math.round(rgba[i + 2] * alpha + 255 * inv);
  }
  return rgb;
}

/**
 * Compute monotonically increasing sample timestamps covering [0, durationSec] without exceeding
 * maxFrames so both short 12s reels and longer uploaded clips stay responsive in CPU WASM.
 */
export function computeSampleTimestamps(
  durationSec,
  intervalSec = DEFAULT_SAMPLE_INTERVAL_SEC,
  maxFrames = MAX_SAMPLE_FRAMES,
) {
  const dur = clampNumber(durationSec, 0.2, 3600, 12);
  const rawStep = clampNumber(intervalSec, 0.25, 10, DEFAULT_SAMPLE_INTERVAL_SEC);
  const cap = Math.max(2, Math.trunc(Number(maxFrames) || MAX_SAMPLE_FRAMES));
  const effectiveStep = Math.max(rawStep, dur / cap);
  const maxT = Math.max(0, dur - 0.05);
  const times = [];
  for (let i = 0; i < cap; i++) {
    const t = Math.round(i * effectiveStep * 1000) / 1000;
    if (i > 0 && t > maxT) break;
    times.push(Math.min(t, maxT));
  }
  if (!times.length) times.push(0);
  return times;
}

/**
 * Detect genuine shot-boundary cuts from consecutive 384-d DINOv3 visual embeddings.
 * Frame 0 opens Shot 1; every subsequent frame whose cosine similarity to the prior frame
 * drops below `threshold` (and satisfies `minShotGapSec`) starts a new shot boundary.
 */
export function detectShotBoundaries(
  frames,
  {
    threshold = DEFAULT_CUT_THRESHOLD,
    minShotGapSec = 0.4,
    durationSec = 0,
  } = {},
) {
  const list = Array.isArray(frames) ? frames : [];
  const cutThreshold = clampNumber(
    threshold,
    MIN_CUT_THRESHOLD,
    MAX_CUT_THRESHOLD,
    DEFAULT_CUT_THRESHOLD,
  );
  const minGap = clampNumber(minShotGapSec, 0, 10, 0.4);

  if (!list.length) {
    return {
      threshold: cutThreshold,
      similarities: [],
      shots: [],
      stats: {
        frameCount: 0,
        shotCount: 0,
        cutCount: 0,
        minCosine: null,
        maxCosine: null,
        meanCosine: null,
      },
    };
  }

  const similarities = [];
  const boundaries = [0];
  let lastBoundaryTime = Number(list[0].timeSec) || 0;
  let minCos = Infinity;
  let maxCos = -Infinity;
  let sumCos = 0;
  let pairCount = 0;

  for (let i = 0; i < list.length; i++) {
    const cur = list[i];
    const t = Number(cur.timeSec) || 0;
    if (i === 0) {
      similarities.push({
        frameIndex: i,
        timeSec: t,
        cosine: 1.0,
        isCut: true,
        isOpening: true,
      });
      continue;
    }

    const prev = list[i - 1];
    const cos = cosineSimilarity(prev.embedding, cur.embedding);
    if (cos < minCos) minCos = cos;
    if (cos > maxCos) maxCos = cos;
    sumCos += cos;
    pairCount += 1;

    const isCut = cos < cutThreshold && (t - lastBoundaryTime) >= minGap - 1e-6;
    if (isCut) {
      boundaries.push(i);
      lastBoundaryTime = t;
    }
    similarities.push({
      frameIndex: i,
      timeSec: t,
      cosine: Math.round(cos * 10000) / 10000,
      isCut,
      isOpening: false,
    });
  }

  const inferredEnd = list.length > 1
    ? (Number(list[list.length - 1].timeSec) || 0) +
      Math.max(0.5, (Number(list[1].timeSec) || 1) - (Number(list[0].timeSec) || 0))
    : Math.max(1.0, (Number(list[0].timeSec) || 0) + 1.0);
  const totalDur = Math.max(Number(durationSec) || 0, inferredEnd);

  const shots = boundaries.map((frameIdx, idx) => {
    const frame = list[frameIdx];
    const nextFrameIdx = idx + 1 < boundaries.length ? boundaries[idx + 1] : null;
    const startSec = Math.round((Number(frame.timeSec) || 0) * 1000) / 1000;
    const rawEnd = nextFrameIdx !== null
      ? Number(list[nextFrameIdx].timeSec) || totalDur
      : totalDur;
    const endSec = Math.round(Math.max(startSec + 0.1, rawEnd) * 1000) / 1000;
    const simEntry = similarities[frameIdx];
    return {
      shotIndex: idx,
      frameIndex: frameIdx,
      startSec,
      endSec,
      durationSec: Math.round((endSec - startSec) * 1000) / 1000,
      cutCosine: idx === 0 ? null : simEntry.cosine,
      isOpening: idx === 0,
      thumbDataUrl: frame.thumbDataUrl || "",
      captionDataUrl: frame.captionDataUrl || frame.thumbDataUrl || "",
    };
  });

  return {
    threshold: cutThreshold,
    similarities,
    shots,
    stats: {
      frameCount: list.length,
      shotCount: shots.length,
      cutCount: Math.max(0, shots.length - 1),
      minCosine: pairCount > 0 ? Math.round(minCos * 1000) / 1000 : null,
      maxCosine: pairCount > 0 ? Math.round(maxCos * 1000) / 1000 : null,
      meanCosine: pairCount > 0 ? Math.round((sumCos / pairCount) * 1000) / 1000 : null,
    },
  };
}

/**
 * Compute exact cover-crop source rect (sx, sy, sw, sh) for Ken-Burns pan/zoom motion inside
 * a 16:9 viewport without letterboxing or aspect-ratio distortion.
 */
export function computeKenBurnsFrameRect(srcW, srcH, dstW, dstH, localProgress, motion = {}) {
  const sw0 = Math.max(1, Number(srcW) || 1);
  const sh0 = Math.max(1, Number(srcH) || 1);
  const dw = Math.max(1, Number(dstW) || 1);
  const dh = Math.max(1, Number(dstH) || 1);
  const p = clampNumber(localProgress, 0, 1, 0);

  const startScale = clampNumber(motion.startScale, 1.0, 1.5, 1.0);
  const endScale = clampNumber(motion.endScale, 1.0, 1.5, 1.08);
  const scale = startScale + (endScale - startScale) * p;

  const focusX = clampNumber(
    (motion.startX ?? 0.5) + ((motion.endX ?? 0.5) - (motion.startX ?? 0.5)) * p,
    0,
    1,
    0.5,
  );
  const focusY = clampNumber(
    (motion.startY ?? 0.5) + ((motion.endY ?? 0.5) - (motion.startY ?? 0.5)) * p,
    0,
    1,
    0.5,
  );

  const srcAspect = sw0 / sh0;
  const dstAspect = dw / dh;
  let baseCropW = sw0;
  let baseCropH = sh0;
  if (srcAspect > dstAspect) {
    baseCropW = sh0 * dstAspect;
  } else {
    baseCropH = sw0 / dstAspect;
  }

  const cropW = baseCropW / scale;
  const cropH = baseCropH / scale;
  const maxX = Math.max(0, sw0 - cropW);
  const maxY = Math.max(0, sh0 - cropH);
  const sx = clampNumber(focusX * sw0 - cropW / 2, 0, maxX, 0);
  const sy = clampNumber(focusY * sh0 - cropH / 2, 0, maxY, 0);

  return { sx, sy, sw: cropW, sh: cropH, scale };
}

/**
 * Format seconds as standard WebVTT timestamp `HH:MM:SS.mmm` with safe millisecond rounding carry.
 */
export function formatVttTimestamp(sec) {
  const safe = Math.max(0, Number.isFinite(Number(sec)) ? Number(sec) : 0);
  const totalMs = Math.round(safe * 1000);
  const ms = totalMs % 1000;
  const totalSec = Math.floor(totalMs / 1000);
  const s = totalSec % 60;
  const totalMin = Math.floor(totalSec / 60);
  const m = totalMin % 60;
  const h = Math.floor(totalMin / 60);
  const pad2 = (n) => String(n).padStart(2, "0");
  const pad3 = (n) => String(n).padStart(3, "0");
  return `${pad2(h)}:${pad2(m)}:${pad2(s)}.${pad3(ms)}`;
}

export function formatClockSec(sec) {
  const safe = Math.max(0, Number.isFinite(Number(sec)) ? Number(sec) : 0);
  const mins = Math.floor(safe / 60);
  const rem = safe - mins * 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
}

export function sanitizeVttCueText(raw) {
  return String(raw ?? "")
    .replace(/\r\n?/g, "\n")
    .replace(/-->/g, "—")
    .replace(/\n{2,}/g, "\n")
    .trim();
}

/**
 * Serialize editable shot cues into a standards-compliant WebVTT Audio Descriptions track
 * (`<track kind="descriptions">`).
 */
export function formatWebVtt(cues, { headerNote = "Video Narrator Audio Descriptions" } = {}) {
  const lines = [`WEBVTT - ${String(headerNote || "").replace(/[\r\n]+/g, " ").trim()}`];
  const list = Array.isArray(cues) ? cues : [];
  let cueNum = 1;
  for (const cue of list) {
    const startSec = Math.max(0, Number(cue?.startSec) || 0);
    const endSec = Math.max(startSec + 0.1, Number(cue?.endSec) || startSec + 1);
    const text = sanitizeVttCueText(cue?.text || cue?.caption || "");
    if (!text) continue;
    lines.push("");
    lines.push(String(cueNum++));
    lines.push(`${formatVttTimestamp(startSec)} --> ${formatVttTimestamp(endSec)}`);
    lines.push(text);
  }
  lines.push("");
  return lines.join("\n");
}

/**
 * Format an accessible WCAG 2.2 AA Markdown Alt-Text Storyboard with timestamps, DINOv3 cut scores,
 * and editable scene descriptions.
 */
export function formatAltTextMarkdown(cues, meta = {}) {
  const title = String(meta.sourceTitle || "Video Storyboard").trim();
  const duration = Number(meta.durationSec) || 0;
  const threshold = clampNumber(
    meta.cutThreshold,
    MIN_CUT_THRESHOLD,
    MAX_CUT_THRESHOLD,
    DEFAULT_CUT_THRESHOLD,
  );
  const voice = String(meta.voice || "Bella");
  const list = Array.isArray(cues) ? cues : [];

  const lines = [
    `# Audio Description & Alt-Text Storyboard — ${title}`,
    "",
    `- **Duration:** ${duration.toFixed(1)}s`,
    `- **Shot-Cut Detector:** \`${DINOV3_MODEL_ID}\` (threshold \`${threshold.toFixed(2)}\`)`,
    `- **Scene Captioner:** \`${CAPTION_MODEL_ID}\``,
    `- **Audio Narrator:** \`${TTS_MODEL_ID}\` (voice: ${voice})`,
    `- **Accessibility Target:** WCAG 2.2 AA Audio Descriptions (\`<track kind="descriptions">\`)`,
    "",
    "## Shot-by-Shot Descriptions",
    "",
  ];

  if (!list.length) {
    lines.push("_No shot cues detected yet._");
    lines.push("");
    return lines.join("\n");
  }

  for (let i = 0; i < list.length; i++) {
    const cue = list[i];
    const start = formatVttTimestamp(cue.startSec);
    const end = formatVttTimestamp(cue.endSec);
    const cutNote = cue.isOpening || cue.cutCosine == null
      ? "Opening shot"
      : `DINOv3 cut cosine ${Number(cue.cutCosine).toFixed(3)} (< ${threshold.toFixed(2)})`;
    const desc = String(cue.text || cue.caption || "(pending caption)").trim();
    lines.push(`### Shot ${i + 1} — \`${start} --> ${end}\``);
    lines.push("");
    lines.push(`- **Boundary:** ${cutNote}`);
    if (Number.isFinite(cue.ttsDurationSec) && cue.ttsDurationSec > 0) {
      lines.push(`- **Narration Audio:** ${cue.ttsDurationSec.toFixed(2)}s (${voice}, 24 kHz)`);
    }
    lines.push(`- **Alt Text / Audio Description:** ${desc}`);
    lines.push("");
  }

  return lines.join("\n");
}

/**
 * OWASP formula-injection neutralization + RFC 4180 CSV escaping.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\s\u0000-\u001f]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatStoryboardCsv(cues, { voice = "Bella" } = {}) {
  const rows = [EXPORT_CSV_COLUMNS.join(",")];
  const list = Array.isArray(cues) ? cues : [];
  for (let i = 0; i < list.length; i++) {
    const c = list[i];
    const startSec = Number(c.startSec) || 0;
    const endSec = Number(c.endSec) || startSec;
    const durSec = Math.max(0, endSec - startSec);
    rows.push(
      [
        i + 1,
        formatVttTimestamp(startSec),
        formatVttTimestamp(endSec),
        startSec.toFixed(3),
        endSec.toFixed(3),
        durSec.toFixed(3),
        c.cutCosine == null ? "" : Number(c.cutCosine).toFixed(4),
        String(c.text || c.caption || "").trim(),
        Number.isFinite(c.captionTokens) ? c.captionTokens : "",
        Number.isFinite(c.captionMs) ? Math.round(c.captionMs) : "",
        c.ttsVoice || voice,
        Number.isFinite(c.ttsDurationSec) ? c.ttsDurationSec.toFixed(3) : "",
        Number.isFinite(c.ttsRms) ? c.ttsRms.toFixed(4) : "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return `${rows.join("\r\n")}\r\n`;
}

export function formatSessionJson({
  sourceTitle = "",
  sourceKind = "reel",
  reelId = null,
  durationSec = 0,
  sampleIntervalSec = DEFAULT_SAMPLE_INTERVAL_SEC,
  cutThreshold = DEFAULT_CUT_THRESHOLD,
  voice = "Bella",
  speed = 1.0,
  duckingPct = 75,
  shotStats = null,
  cues = [],
  timings = {},
} = {}) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      app: "video-narrator",
      exportedAt: new Date().toISOString(),
      source: {
        title: sourceTitle,
        kind: sourceKind,
        reelId,
        durationSec: Math.round((Number(durationSec) || 0) * 1000) / 1000,
      },
      pipeline: {
        upstreamModel:
          `${DINOV3_UPSTREAM_MODEL} + ${CAPTION_UPSTREAM_MODEL} + ${TTS_UPSTREAM_MODEL}`,
        stage1: {
          role: "shot-cut-detector",
          modelId: DINOV3_MODEL_ID,
          upstreamModel: DINOV3_UPSTREAM_MODEL,
          runtime: DINOV3_RUNTIME,
          dtype: DINOV3_DTYPE,
          sizeMB: DINOV3_SIZE_MB,
          license: DINOV3_LICENSE,
        },
        stage2: {
          role: "scene-alt-text-captioner",
          modelId: CAPTION_MODEL_ID,
          upstreamModel: CAPTION_UPSTREAM_MODEL,
          runtime: CAPTION_RUNTIME,
          dtype: CAPTION_DTYPE,
          sizeMB: CAPTION_SIZE_MB,
          license: CAPTION_LICENSE,
        },
        stage3: {
          role: "audio-description-narrator",
          modelId: TTS_MODEL_ID,
          upstreamModel: TTS_UPSTREAM_MODEL,
          runtime: TTS_RUNTIME,
          dtype: TTS_DTYPE,
          sizeMB: TTS_SIZE_MB,
          license: TTS_LICENSE,
        },
      },
      settings: {
        sampleIntervalSec,
        cutThreshold,
        voice,
        speed,
        duckingPct,
      },
      shotStats,
      timings,
      cues: (Array.isArray(cues) ? cues : []).map((c, idx) => ({
        shotIndex: idx + 1,
        startSec: c.startSec,
        endSec: c.endSec,
        startVtt: formatVttTimestamp(c.startSec),
        endVtt: formatVttTimestamp(c.endSec),
        cutCosine: c.cutCosine,
        description: String(c.text || c.caption || "").trim(),
        captionTokens: c.captionTokens ?? null,
        captionMs: c.captionMs ?? null,
        ttsVoice: c.ttsVoice ?? null,
        ttsDurationSec: c.ttsDurationSec ?? null,
        ttsRms: c.ttsRms ?? null,
      })),
    },
    null,
    2,
  );
}

/**
 * Stitch synthesized 24 kHz KittenTTS cue PCM buffers onto a full timeline track without
 * overlapping consecutive spoken descriptions (shifting later cues forward by `gapSec` only
 * when a narration extends past the next shot cut).
 */
export function stitchAudioDescriptionTrack(
  cues,
  { totalDurationSec = 0, sampleRate = TTS_SAMPLE_RATE, gapSec = 0.18 } = {},
) {
  const sr = Math.max(8000, Math.trunc(Number(sampleRate) || TTS_SAMPLE_RATE));
  const gapSamples = Math.max(0, Math.round(clampNumber(gapSec, 0, 2, 0.18) * sr));
  const valid = (Array.isArray(cues) ? cues : [])
    .filter((c) => c && c.pcm && c.pcm.length > 0)
    .sort((a, b) => (Number(a.startSec) || 0) - (Number(b.startSec) || 0));

  const placedCues = [];
  let cursorSample = 0;
  for (const cue of valid) {
    const desiredStart = Math.max(0, Math.round((Number(cue.startSec) || 0) * sr));
    const startSample = Math.max(desiredStart, cursorSample);
    const endSample = startSample + cue.pcm.length;
    placedCues.push({
      shotIndex: cue.shotIndex,
      desiredStartSec: Math.round((desiredStart / sr) * 1000) / 1000,
      placedStartSec: Math.round((startSample / sr) * 1000) / 1000,
      placedEndSec: Math.round((endSample / sr) * 1000) / 1000,
      shifted: startSample > desiredStart,
      startSample,
      endSample,
      pcm: cue.pcm,
    });
    cursorSample = endSample + gapSamples;
  }

  const baseSamples = Math.max(0, Math.round((Number(totalDurationSec) || 0) * sr));
  const maxPlaced = placedCues.length ? placedCues[placedCues.length - 1].endSample : 0;
  const totalSamples = Math.max(baseSamples, maxPlaced);
  const pcm = new Float32Array(totalSamples);

  for (const item of placedCues) {
    const src = item.pcm;
    for (let i = 0; i < src.length; i++) {
      const idx = item.startSample + i;
      if (idx >= totalSamples) break;
      const sample = Number.isFinite(src[i]) ? src[i] : 0;
      const summed = pcm[idx] + sample;
      pcm[idx] = Math.max(-0.98, Math.min(0.98, summed));
    }
  }

  let sumSq = 0;
  let peak = 0;
  let finite = true;
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i];
    if (!Number.isFinite(v)) {
      finite = false;
      continue;
    }
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }

  return {
    pcm,
    sampleRate: sr,
    durationSec: totalSamples / sr,
    extendedSec: Math.max(0, totalSamples / sr - (Number(totalDurationSec) || 0)),
    placedCues: placedCues.map(({ pcm: _drop, ...rest }) => rest),
    rms: pcm.length ? Math.sqrt(sumSq / pcm.length) : 0,
    peak,
    finite,
  };
}

/**
 * Encode mono Float32Array PCM [-1..1] to a 16-bit RIFF WAVE Uint8Array.
 */
export function encodeWav16BitMono(samples, sampleRate = TTS_SAMPLE_RATE) {
  const sr = Math.max(8000, Math.trunc(Number(sampleRate) || TTS_SAMPLE_RATE));
  const n = samples ? samples.length : 0;
  const bytes = new Uint8Array(44 + n * 2);
  const dv = new DataView(bytes.buffer);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  dv.setUint32(4, 36 + n * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true); // PCM
  dv.setUint16(22, 1, true); // mono
  dv.setUint32(24, sr, true);
  dv.setUint32(28, sr * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, n * 2, true);
  let off = 44;
  for (let i = 0; i < n; i++) {
    const s = Number.isFinite(samples[i]) ? Math.max(-1, Math.min(1, samples[i])) : 0;
    dv.setInt16(off, s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff), true);
    off += 2;
  }
  return bytes;
}

/**
 * Compute smooth linear volume ducking multiplier [0..1] for the original video/ambience
 * audio while an Audio Description cue is speaking (with 120 ms attack/release ramps).
 */
export function computeDuckingGain(playheadSec, speechWindows, duckingPct = 75, rampSec = 0.12) {
  const t = Number(playheadSec) || 0;
  const duckRatio = clampNumber(duckingPct, 0, 100, 75) / 100;
  const floorGain = 1 - duckRatio;
  const ramp = clampNumber(rampSec, 0.01, 1, 0.12);
  const windows = Array.isArray(speechWindows) ? speechWindows : [];
  let minGain = 1;
  for (const w of windows) {
    const start = Number(w?.startSec);
    const end = Number(w?.endSec);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) continue;
    if (t >= start && t <= end) {
      return floorGain;
    }
    if (t >= start - ramp && t < start) {
      const frac = (t - (start - ramp)) / ramp;
      minGain = Math.min(minGain, 1 - frac * duckRatio);
    } else if (t > end && t <= end + ramp) {
      const frac = 1 - (t - end) / ramp;
      minGain = Math.min(minGain, 1 - frac * duckRatio);
    }
  }
  return Math.max(0, Math.min(1, minGain));
}

export function computeTimelineGeometry(width, height) {
  const w = Math.max(240, Number(width) || 640);
  const h = Math.max(84, Number(height) || 120);
  const padL = 40;
  const padR = 14;
  const padT = 14;
  const padB = 24;
  return {
    width: w,
    height: h,
    plotX: padL,
    plotY: padT,
    plotW: Math.max(120, w - padL - padR),
    plotH: Math.max(40, h - padT - padB),
  };
}
