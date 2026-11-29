// AI Anime Image Detector ViT — pure, DOM-free domain logic, math, procedural SVG illustration
// plates, ledgered media presets, ViT 32×32 patch occlusion grid & calibration math, audit-queue
// triage, out-of-domain/compression perturbation specs, multi-model forensics pairing, and
// formula-safe RFC 4180 CSV / JSON exports shared by all 5 routes, worker.js, and Node tests.
//
// Upstream: legekka/AI-Anime-Image-Detector-ViT (Apache-2.0)
// ONNX:     onnx-community/AI-Anime-Image-Detector-ViT-ONNX (onnx/model_quantized.onnx, 88,943,600 B = 88.94 MB q8)
// Arch:     ViTForImageClassification (vit, 12 layers, 12 heads, hidden 768, 512×512 input, 32×32 patches -> 16×16 = 256 patches + [CLS])
// Labels:   id2label {"0": "real", "1": "ai"}

export const SLUG = "ai-anime-image-detector";
export const UPSTREAM_MODEL = "legekka/AI-Anime-Image-Detector-ViT";
export const ONNX_REPO = "onnx-community/AI-Anime-Image-Detector-ViT-ONNX";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "image-classification";
export const MODALITY = "vision";
export const FAMILY = "ai-anime-image-detector";
export const ARCHITECTURE =
  "ViTForImageClassification (12-layer ViT, 12 heads, hidden 768, MLP 3072, 512×512 input, 32×32 patches → 16×16 = 256 tokens + [CLS])";
export const IMAGE_PROCESSOR =
  "ViTImageProcessor (512×512 bilinear resize, rescale 1/255, mean [0.5, 0.5, 0.5], std [0.5, 0.5, 0.5])";
export const LICENSE_NAME = "Apache-2.0";
export const DEVICE = "wasm";
export const DTYPE = "q8";
export const TRANSFORMERS_VERSION = "4.3.0";

export const Q8_BYTES = 88943600;
export const Q8_SIZE_MB = 88.94;
export const Q4_BYTES = 64013570;
export const Q4_SIZE_MB = 64.01;
export const FP16_BYTES = 175501445;
export const FP16_SIZE_MB = 175.5;
export const FP32_BYTES = 350657288;
export const FP32_SIZE_MB = 350.66;

export const INPUT_SIZE = 512;
export const PATCH_SIZE = 32;
export const PATCH_GRID = 16; // 512 / 32 = 16×16 = 256 patches + 1 [CLS] = 257 tokens
export const NUM_CLASSES = 2;
export const MAX_PREP_EDGE = 512;

export const CLASS_LABELS = Object.freeze({
  real: "Human Illustration (real)",
  ai: "Synthetic / AI (ai)",
});

// Stage 2 of multi-model/: TinyCLIP ViT-8M/16 (reused ../../tinyclip-vit-8m-16-text-3m-yfcc15m/worker.js).
export const TINYCLIP_UPSTREAM = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M";
export const TINYCLIP_ONNX_REPO = "onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX";
export const TINYCLIP_SIZE_MB = 24.28;
export const TINYCLIP_LICENSE = "MIT";
export const COMBINED_SIZE_MB = 113.22;

export const REVIEW_BAND_DEFAULTS = Object.freeze({
  highAi: 0.7,
  lowAi: 0.3,
});

export const VIT_ARCHITECTURE_STAGES = Object.freeze([
  Object.freeze({
    stage: 1,
    name: "512×512 Patch Embedding",
    detail: "Conv2d(3, 768, k=32, s=32)",
    shape: "[1, 256, 768]",
    note:
      "Splits the 512×512 frame into a 16×16 grid of non-overlapping 32×32 px patches (no hierarchical merging).",
  }),
  Object.freeze({
    stage: 2,
    name: "[CLS] + Learned 1D Pos Embed",
    detail: "Concat [CLS] + 257×768 pos",
    shape: "[1, 257, 768]",
    note:
      "Prepends 1 trainable [CLS] classification token and adds 257 learned position embeddings.",
  }),
  Object.freeze({
    stage: 3,
    name: "12× Global Transformer Blocks",
    detail: "12 heads · GELU · MLP 3072",
    shape: "[1, 257, 768]",
    note:
      "Every 32×32 patch attends globally to every other patch across all 12 layers (~85.8M backbone params).",
  }),
  Object.freeze({
    stage: 4,
    name: "Binary Provenance Head",
    detail: "LayerNorm → Linear(768, 2)",
    shape: "[1, 2]",
    note:
      'Projects [CLS] into raw logits [z_real, z_ai] (id2label {"0": "real", "1": "ai"}), softmaxed to P(real) + P(ai) = 1.',
  }),
]);

// Deterministic procedural 512×512 SVG artwork plates (zero external raster files, zero rights risk).
export const PROCEDURAL_ART_PLATES = Object.freeze([
  Object.freeze({
    id: "plate-cel-portrait",
    kind: "procedural",
    label: "Cel Anime Portrait",
    domain: "In-domain illustration",
    medium: "Digital cel-shaded vector",
    alt:
      "Procedural 512 by 512 cel-shaded anime character portrait with indigo hair, starlight eyes, and sakura petals",
    width: 512,
    height: 512,
    svg: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <defs>
    <linearGradient id="bg1" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#fde8e9"/>
      <stop offset="55%" stop-color="#e3d7ff"/>
      <stop offset="100%" stop-color="#c4dbf8"/>
    </linearGradient>
    <linearGradient id="hair1" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#27245e"/>
      <stop offset="65%" stop-color="#453c96"/>
      <stop offset="100%" stop-color="#7068d4"/>
    </linearGradient>
    <linearGradient id="eye1" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#191645"/>
      <stop offset="55%" stop-color="#3b6ef5"/>
      <stop offset="100%" stop-color="#8be9fd"/>
    </linearGradient>
  </defs>
  <rect width="512" height="512" fill="url(#bg1)"/>
  <circle cx="256" cy="230" r="196" fill="#ffffff" opacity="0.45"/>
  <path d="M110 512 C122 365 180 326 256 326 C332 326 390 365 402 512 Z" fill="#2d346b" stroke="#181533" stroke-width="5"/>
  <path d="M210 328 L256 410 L302 328 Z" fill="#ffffff" stroke="#181533" stroke-width="4"/>
  <path d="M228 365 L256 418 L284 365 L256 382 Z" fill="#e84a7f" stroke="#181533" stroke-width="3.5"/>
  <rect x="228" y="295" width="56" height="52" rx="14" fill="#ffe1d0" stroke="#181533" stroke-width="4"/>
  <path d="M228 310 Q256 328 284 310 L284 298 L228 298 Z" fill="#ecc0ab"/>
  <path d="M138 225 C138 110 374 110 374 225 C374 315 310 342 256 342 C202 342 138 315 138 225 Z" fill="url(#hair1)" stroke="#181533" stroke-width="5"/>
  <path d="M166 218 C166 138 346 138 346 218 C346 286 306 322 256 326 C206 322 166 286 166 218 Z" fill="#fff0e6" stroke="#181533" stroke-width="4.5"/>
  <ellipse cx="200" cy="256" rx="18" ry="9" fill="#ff9eb5" opacity="0.55"/>
  <ellipse cx="312" cy="256" rx="18" ry="9" fill="#ff9eb5" opacity="0.55"/>
  <ellipse cx="212" cy="232" rx="22" ry="27" fill="url(#eye1)" stroke="#181533" stroke-width="4"/>
  <ellipse cx="300" cy="232" rx="22" ry="27" fill="url(#eye1)" stroke="#181533" stroke-width="4"/>
  <circle cx="204" cy="221" r="7" fill="#ffffff"/>
  <circle cx="292" cy="221" r="7" fill="#ffffff"/>
  <circle cx="220" cy="244" r="3.5" fill="#ffffff"/>
  <circle cx="308" cy="244" r="3.5" fill="#ffffff"/>
  <path d="M186 208 Q212 197 236 208" fill="none" stroke="#181533" stroke-width="5.5" stroke-linecap="round"/>
  <path d="M276 208 Q300 197 326 208" fill="none" stroke="#181533" stroke-width="5.5" stroke-linecap="round"/>
  <path d="M244 282 Q256 294 268 282" fill="none" stroke="#b85b6d" stroke-width="3.5" stroke-linecap="round"/>
  <path d="M142 195 C154 102 358 102 370 195 C342 152 315 178 296 146 C272 184 242 186 220 148 C196 184 166 166 142 195 Z" fill="url(#hair1)" stroke="#181533" stroke-width="4.5"/>
  <path d="M180 142 Q256 118 332 142" fill="none" stroke="#a6b8ff" stroke-width="6" stroke-linecap="round" opacity="0.7"/>
  <g fill="#ff8fb1" stroke="#c94c76" stroke-width="2">
    <ellipse cx="86" cy="118" rx="14" ry="7" transform="rotate(-28 86 118)"/>
    <ellipse cx="424" cy="148" rx="16" ry="8" transform="rotate(24 424 148)"/>
    <ellipse cx="96" cy="348" rx="12" ry="6" transform="rotate(35 96 348)"/>
    <ellipse cx="418" cy="366" rx="14" ry="7" transform="rotate(-22 418 366)"/>
  </g>
</svg>`,
  }),
  Object.freeze({
    id: "plate-manga-ink",
    kind: "procedural",
    label: "Manga Ink & Tone",
    domain: "In-domain monochrome lineart",
    medium: "Black & white sumi ink + screentone",
    alt:
      "Procedural 512 by 512 monochrome manga ink illustration with radial speed lines, screentone shading, and sharp silhouette",
    width: 512,
    height: 512,
    svg: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <defs>
    <pattern id="tone1" width="8" height="8" patternUnits="userSpaceOnUse">
      <circle cx="4" cy="4" r="1.7" fill="#181818"/>
    </pattern>
    <pattern id="hatch1" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(35)">
      <line x1="0" y1="0" x2="0" y2="10" stroke="#181818" stroke-width="1.6"/>
    </pattern>
  </defs>
  <rect width="512" height="512" fill="#fbfaf6"/>
  <rect x="20" y="20" width="472" height="472" fill="none" stroke="#111111" stroke-width="6"/>
  <g stroke="#111111" stroke-width="2" opacity="0.48">
    <line x1="256" y1="256" x2="20" y2="30"/><line x1="256" y1="256" x2="90" y2="20"/>
    <line x1="256" y1="256" x2="175" y2="20"/><line x1="256" y1="256" x2="335" y2="20"/>
    <line x1="256" y1="256" x2="420" y2="20"/><line x1="256" y1="256" x2="492" y2="38"/>
    <line x1="256" y1="256" x2="20" y2="120"/><line x1="256" y1="256" x2="492" y2="130"/>
    <line x1="256" y1="256" x2="20" y2="380"/><line x1="256" y1="256" x2="492" y2="375"/>
  </g>
  <circle cx="256" cy="240" r="154" fill="#ffffff" stroke="#111111" stroke-width="4"/>
  <path d="M126 492 L176 340 L256 355 L336 340 L386 492 Z" fill="url(#tone1)" stroke="#111111" stroke-width="5"/>
  <path d="M168 230 C168 135 344 135 344 230 C344 300 302 332 256 332 C210 332 168 300 168 230 Z" fill="#ffffff" stroke="#111111" stroke-width="5"/>
  <path d="M168 230 C186 284 220 315 256 332 L256 300 C215 290 185 262 168 230 Z" fill="url(#hatch1)"/>
  <path d="M150 205 L188 122 L236 168 L272 108 L314 166 L362 126 L354 214 L322 178 L280 202 L254 160 L218 202 L180 176 Z" fill="#151515"/>
  <path d="M192 222 L232 232 L226 250 L194 244 Z" fill="#111111"/>
  <path d="M320 222 L280 232 L286 250 L318 244 Z" fill="#111111"/>
  <circle cx="207" cy="233" r="4" fill="#ffffff"/>
  <circle cx="305" cy="233" r="4" fill="#ffffff"/>
  <path d="M236 286 L276 282" stroke="#111111" stroke-width="4" stroke-linecap="round"/>
  <polygon points="348,88 468,60 452,136 370,136" fill="#ffffff" stroke="#111111" stroke-width="4"/>
  <line x1="376" y1="88" x2="438" y2="88" stroke="#111111" stroke-width="5"/>
  <line x1="382" y1="108" x2="426" y2="108" stroke="#111111" stroke-width="5"/>
</svg>`,
  }),
  Object.freeze({
    id: "plate-neon-shrine",
    kind: "procedural",
    label: "Cyber Neon Shrine",
    domain: "In-domain anime background",
    medium: "Neon anime matte illustration",
    alt:
      "Procedural 512 by 512 cyberpunk anime shrine background with glowing cyan and magenta neon torii gate against night skyline",
    width: 512,
    height: 512,
    svg: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <defs>
    <linearGradient id="sky2" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#0d0b24"/>
      <stop offset="55%" stop-color="#28164d"/>
      <stop offset="100%" stop-color="#60206b"/>
    </linearGradient>
    <linearGradient id="road2" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#191636"/>
      <stop offset="100%" stop-color="#0a0a18"/>
    </linearGradient>
  </defs>
  <rect width="512" height="360" fill="url(#sky2)"/>
  <circle cx="386" cy="112" r="54" fill="#ff5ca8" opacity="0.88"/>
  <rect x="28" y="130" width="56" height="230" fill="#161435"/>
  <rect x="96" y="165" width="48" height="195" fill="#1f1b47"/>
  <rect x="372" y="146" width="64" height="214" fill="#161435"/>
  <rect x="444" y="182" width="46" height="178" fill="#1f1b47"/>
  <rect y="360" width="512" height="152" fill="url(#road2)"/>
  <polygon points="196,360 316,360 400,512 112,512" fill="#231c49"/>
  <path d="M116 146 Q256 126 396 146 L386 168 Q256 154 126 168 Z" fill="#ff3b8d" stroke="#ffd2e8" stroke-width="3"/>
  <rect x="148" y="196" width="216" height="16" rx="4" fill="#00e5ff"/>
  <rect x="172" y="164" width="22" height="206" fill="#ff3b8d" stroke="#180e2e" stroke-width="3"/>
  <rect x="318" y="164" width="22" height="206" fill="#ff3b8d" stroke="#180e2e" stroke-width="3"/>
  <rect x="247" y="156" width="18" height="42" fill="#00e5ff"/>
  <g stroke="#00e5ff" stroke-width="2" opacity="0.45">
    <line x1="60" y1="40" x2="40" y2="110"/><line x1="180" y1="30" x2="160" y2="95"/>
    <line x1="300" y1="50" x2="280" y2="115"/><line x1="450" y1="40" x2="430" y2="105"/>
    <line x1="172" y1="395" x2="160" y2="490"/><line x1="340" y1="395" x2="352" y2="490"/>
  </g>
</svg>`,
  }),
  Object.freeze({
    id: "plate-watercolor-hill",
    kind: "procedural",
    label: "Pastel Hilltop",
    domain: "In-domain painted background",
    medium: "Pastel anime sky & hilltop",
    alt:
      "Procedural 512 by 512 pastel anime landscape illustration with cumulus clouds, distant hillside, and delicate grass",
    width: 512,
    height: 512,
    svg: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <defs>
    <linearGradient id="sky3" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#4e8df5"/>
      <stop offset="60%" stop-color="#9ad4ff"/>
      <stop offset="100%" stop-color="#fef4df"/>
    </linearGradient>
    <linearGradient id="hill3" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#69b86c"/>
      <stop offset="100%" stop-color="#2f7d57"/>
    </linearGradient>
  </defs>
  <rect width="512" height="512" fill="url(#sky3)"/>
  <g fill="#ffffff" opacity="0.92">
    <circle cx="145" cy="168" r="56"/><circle cx="204" cy="148" r="70"/>
    <circle cx="272" cy="166" r="54"/><circle cx="332" cy="182" r="40"/>
    <rect x="92" y="168" width="280" height="56" rx="28"/>
  </g>
  <path d="M0 356 Q165 288 330 338 T512 316 L512 512 L0 512 Z" fill="#82c987"/>
  <path d="M0 398 Q185 338 360 392 T512 374 L512 512 L0 512 Z" fill="url(#hill3)"/>
  <path d="M350 326 L350 284 L390 284 L390 326 M340 284 L400 284 M346 296 L394 296" fill="none" stroke="#c84b4b" stroke-width="5" stroke-linecap="round"/>
  <g stroke="#1f5c41" stroke-width="3" fill="none" stroke-linecap="round">
    <path d="M72 470 Q80 434 94 416"/><path d="M88 474 Q92 442 104 428"/>
    <path d="M132 482 Q142 446 154 432"/><path d="M412 468 Q402 430 388 414"/>
  </g>
</svg>`,
  }),
]);

// Verified rights-cleared gallery assets strictly from media/manifest.json & image-provenance/ledger.json.
export const LEDGERED_MEDIA_PRESETS = Object.freeze([
  Object.freeze({
    id: "statistics-chart",
    kind: "media",
    label: "Bar Chart (OOD)",
    domain: "Out-of-domain synthetic chart",
    medium: "Raster bar chart",
    repoPath: "media/assets/statistics-chart.jpg",
    alt: "Bar chart graphic with vertical bars and labels",
    width: 967,
    height: 670,
    creator: "User:Dcrjsr",
    license: "CC-BY-SA-3.0",
  }),
  Object.freeze({
    id: "portrait-person",
    kind: "media",
    label: "Studio Portrait (OOD)",
    domain: "Out-of-domain real photo",
    medium: "Vintage monochrome photograph",
    repoPath: "media/assets/portrait-person.jpg",
    alt: "Young woman wearing a striped cardigan reclining on a chair in a studio portrait",
    width: 1000,
    height: 722,
    creator: "Jones, W. A.",
    license: "Public-Domain",
  }),
  Object.freeze({
    id: "obj-cat",
    kind: "media",
    label: "Domestic Cat (OOD)",
    domain: "Out-of-domain real photo",
    medium: "Real animal photograph",
    repoPath: "media/assets/obj-cat.jpg",
    alt: "A black-and-white domestic cat sitting on a sofa",
    width: 1200,
    height: 1600,
    creator: "Smirkybec",
    license: "CC-BY-SA-4.0",
  }),
  Object.freeze({
    id: "city-street",
    kind: "media",
    label: "Street Scene (OOD)",
    domain: "Out-of-domain real photo",
    medium: "Real architectural photograph",
    repoPath: "media/assets/city-street.jpg",
    alt: "Narrow historic street scene with parked cars and pedestrians",
    width: 1063,
    height: 1600,
    creator: "Ken & Nyetta",
    license: "CC-BY-2.0",
  }),
  Object.freeze({
    id: "fruit-still-life",
    kind: "media",
    label: "Citrus Still Life (OOD)",
    domain: "Out-of-domain real photo",
    medium: "Real food photograph",
    repoPath: "media/assets/fruit-still-life.jpg",
    alt: "Assorted fresh citrus fruits arranged on a surface",
    width: 1600,
    height: 1054,
    creator: "Scott Bauer, USDA",
    license: "Public-Domain",
  }),
  Object.freeze({
    id: "mountain-landscape",
    kind: "media",
    label: "Valley Peaks (OOD)",
    domain: "Out-of-domain real photo",
    medium: "Real landscape photograph",
    repoPath: "media/assets/mountain-landscape.jpg",
    alt: "View of mountain peaks across the Pahalgam Valley",
    width: 1600,
    height: 893,
    creator: "KennyOMG",
    license: "CC-BY-SA-3.0",
  }),
]);

export const ALL_PRESETS = Object.freeze([...PROCEDURAL_ART_PLATES, ...LEDGERED_MEDIA_PRESETS]);

export function findPreset(id) {
  return ALL_PRESETS.find((p) => p.id === id) || null;
}

export function svgToDataUrl(svgText) {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(String(svgText || ""))}`;
}

export function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.min(max, Math.max(min, n));
}

export function formatPct(p, digits = 1) {
  const n = Number(p);
  if (!Number.isFinite(n)) return "–";
  return `${(n * 100).toFixed(digits)}%`;
}

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return { ok: false, error: `Invalid image dimensions (${width}×${height}).` };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h) };
}

export function computeBoundedDimensions(width, height, maxEdge = MAX_PREP_EDGE) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const scale = Math.min(1, maxEdge / Math.max(check.width, check.height));
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

/** Flatten RGBA onto an opaque white backdrop and drop alpha -> RGB Uint8ClampedArray. */
export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const pxCount = check.width * check.height;
  if (!rgba || rgba.length < pxCount * 4) {
    throw new Error(`Invalid RGBA buffer length (${rgba?.length ?? 0} < ${pxCount * 4}).`);
  }
  const rgb = new Uint8ClampedArray(pxCount * 3);
  for (let i = 0, j = 0; i < pxCount * 4; i += 4, j += 3) {
    const a = rgba[i + 3] / 255;
    const inv = 1 - a;
    rgb[j] = Math.round(rgba[i] * a + 255 * inv);
    rgb[j + 1] = Math.round(rgba[i + 1] * a + 255 * inv);
    rgb[j + 2] = Math.round(rgba[i + 2] * a + 255 * inv);
  }
  return rgb;
}

/** Numerically stable 2-class softmax over raw logits. */
export function softmaxScores(logits) {
  const arr = (Array.isArray(logits) ? logits : []).map(Number);
  if (!arr.length || arr.some((v) => !Number.isFinite(v))) return [];
  const maxVal = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  if (!(sum > 0)) return [];
  return exps.map((e) => e / sum);
}

/** Shannon entropy in bits over probabilities (max 1.000 bits for binary real/ai). */
export function shannonEntropyBits(scores) {
  const vals = (Array.isArray(scores) ? scores : [])
    .map((s) => Number(typeof s === "number" ? s : s?.score))
    .filter((v) => Number.isFinite(v) && v > 0);
  const sum = vals.reduce((a, b) => a + b, 0);
  if (!(sum > 0)) return 0;
  let h = 0;
  for (const v of vals) {
    const p = v / sum;
    if (p > 0) h -= p * Math.log2(p);
  }
  return h;
}

export function countNonFiniteValues(values) {
  if (!values || typeof values[Symbol.iterator] !== "function") return 0;
  let bad = 0;
  for (const v of values) {
    if (!Number.isFinite(Number(v))) bad += 1;
  }
  return bad;
}

/**
 * Analyze raw Transformers.js binary `image-classification` output (`real` / `ai`) plus optional
 * raw logits `[z_real, z_ai]` into ranked scores, probability margin, logit margin, entropy, and nanCount.
 */
export function analyzeDetection(rawScores, { logits = null } = {}) {
  const list = Array.isArray(rawScores?.[0])
    ? rawScores[0]
    : Array.isArray(rawScores)
    ? rawScores
    : [];

  let nanCount = countNonFiniteValues(logits);
  const valid = [];
  for (const item of list) {
    const score = Number(item?.score);
    const label = String(item?.label ?? "").trim().toLowerCase();
    if (!Number.isFinite(score)) {
      nanCount += 1;
      continue;
    }
    if (!label) continue;
    valid.push({ label, score: Math.max(0, score) });
  }

  valid.sort((a, b) => b.score - a.score);
  const top1 = valid[0] || null;
  const top2 = valid[1] || null;
  const realScore = findLabelScore(valid, "real");
  const aiScore = findLabelScore(valid, "ai");
  const margin = top1 && top2 ? Math.max(0, top1.score - top2.score) : top1 ? top1.score : 0;
  const entropyBits = shannonEntropyBits(valid);

  const logitArr =
    Array.isArray(logits) && logits.length >= 2 && logits.every((v) => Number.isFinite(Number(v)))
      ? logits.map(Number)
      : null;
  const realLogit = logitArr ? logitArr[0] : null;
  const aiLogit = logitArr ? logitArr[1] : null;
  const logitMargin = logitArr ? aiLogit - realLogit : null;

  return {
    valid: valid.length > 0,
    scores: valid,
    top1,
    top2,
    realScore,
    aiScore,
    margin,
    entropyBits,
    realLogit,
    aiLogit,
    logitMargin,
    nanCount,
  };
}

export function findLabelScore(scores, targetLabel) {
  const target = String(targetLabel ?? "").trim().toLowerCase();
  if (!target) return 0;
  for (const item of Array.isArray(scores) ? scores : []) {
    if (String(item?.label ?? "").trim().toLowerCase() === target) {
      const s = Number(item.score);
      return Number.isFinite(s) ? Math.max(0, s) : 0;
    }
  }
  return 0;
}

/** Review-band verdict tier for art contest & portfolio provenance auditing. */
export function triageProvenance(aiScore, band = REVIEW_BAND_DEFAULTS) {
  const p = Number(aiScore);
  const highAi = clamp(band?.highAi ?? REVIEW_BAND_DEFAULTS.highAi, 0.5, 0.99);
  const lowAi = clamp(band?.lowAi ?? REVIEW_BAND_DEFAULTS.lowAi, 0.01, highAi - 0.02);
  if (!Number.isFinite(p)) return "review";
  if (p >= highAi) return "ai-flagged";
  if (p <= lowAi) return "human-clear";
  return "review";
}

export function triageProvenanceLabel(tier) {
  if (tier === "ai-flagged") return "AI-Flagged";
  if (tier === "human-clear") return "Human-Clear";
  return "Human Review";
}

/** Build an N×N occlusion patch grid aligned to the 512×512 ViT 32×32 patch geometry. */
export function computeOcclusionGrid(gridSize = 4, width = INPUT_SIZE, height = INPUT_SIZE) {
  const n = Math.round(clamp(gridSize, 2, 16));
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const cells = [];
  for (let row = 0; row < n; row++) {
    const y0 = Math.round((row * check.height) / n);
    const y1 = Math.round(((row + 1) * check.height) / n);
    for (let col = 0; col < n; col++) {
      const x0 = Math.round((col * check.width) / n);
      const x1 = Math.round(((col + 1) * check.width) / n);
      cells.push({
        index: row * n + col,
        row,
        col,
        x: x0,
        y: y0,
        w: Math.max(1, x1 - x0),
        h: Math.max(1, y1 - y0),
        nx: x0 / check.width,
        ny: y0 / check.height,
        nw: (x1 - x0) / check.width,
        nh: (y1 - y0) / check.height,
      });
    }
  }
  return cells;
}

/**
 * Compute per-cell P(ai) shift when masking each spatial patch region.
 * Positive `aiDrop` means masking that region lowers P(ai) (the region contributed to `ai`);
 * negative `aiDrop` means masking that region increases P(ai) (the region supported `real`).
 */
export function computeOcclusionSaliency(baselineAiScore, baselineLabel, cellRuns = []) {
  const baseAi = Number.isFinite(Number(baselineAiScore))
    ? clamp(Number(baselineAiScore), 0, 1)
    : 0;
  const baseLbl = String(baselineLabel ?? "").trim().toLowerCase();

  const rows = cellRuns.map((run) => {
    const occAi = Number.isFinite(Number(run?.aiScore)) ? clamp(Number(run.aiScore), 0, 1) : 0;
    const occReal = Number.isFinite(Number(run?.realScore))
      ? clamp(Number(run.realScore), 0, 1)
      : Math.max(0, 1 - occAi);
    const aiDrop = baseAi - occAi; // >0 => region drove AI score; <0 => region drove Real score
    const absShift = Math.abs(aiDrop);
    const occTop1 = String(run?.top1Label ?? "").trim().toLowerCase();
    const labelFlipped = Boolean(baseLbl && occTop1 && occTop1 !== baseLbl);
    return {
      ...run,
      aiScore: occAi,
      realScore: occReal,
      aiDrop,
      absShift,
      top1Label: occTop1,
      top1Score: Number.isFinite(Number(run?.top1Score)) ? Number(run.top1Score) : 0,
      labelFlipped,
    };
  });

  const maxAbsShift = rows.reduce((m, r) => Math.max(m, r.absShift), 0);
  const scored = rows.map((r) => ({
    ...r,
    importance: maxAbsShift > 0 ? r.absShift / maxAbsShift : 0,
  }));

  const sortedByAbs = [...scored].sort((a, b) => b.absShift - a.absShift);
  const mostSensitive = sortedByAbs[0] || null;
  const flipCount = scored.filter((r) => r.labelFlipped).length;
  const meanAbsShift = scored.length
    ? scored.reduce((s, r) => s + r.absShift, 0) / scored.length
    : 0;

  return {
    baselineAiScore: baseAi,
    baselineLabel: baseLbl,
    maxAbsShift,
    meanAbsShift,
    flipCount,
    mostSensitive,
    cells: scored,
  };
}

/** Build a 5-bin P(ai) confidence calibration histogram (0–20%, 20–40%, 40–60%, 60–80%, 80–100%). */
export function buildConfidenceHistogram(items = [], { useAiProb = true } = {}) {
  const bins = [
    { id: "0-20", label: "0–20%", min: 0, max: 0.2, count: 0 },
    { id: "20-40", label: "20–40%", min: 0.2, max: 0.4, count: 0 },
    { id: "40-60", label: "40–60%", min: 0.4, max: 0.6, count: 0 },
    { id: "60-80", label: "60–80%", min: 0.6, max: 0.8, count: 0 },
    { id: "80-100", label: "80–100%", min: 0.8, max: 1.01, count: 0 },
  ];
  let total = 0;
  for (const it of Array.isArray(items) ? items : []) {
    if (it?.state !== "done" || !it?.analysis?.valid) continue;
    const raw = useAiProb ? it.analysis.aiScore : (it.analysis.top1?.score ?? it.analysis.aiScore);
    const s = clamp(raw, 0, 1);
    const bin = bins.find((b) => s >= b.min && s < b.max) || bins[bins.length - 1];
    bin.count += 1;
    total += 1;
  }
  return { bins, total };
}

/** Evaluate how a single decision threshold T separates calibrated P(ai) scores across samples. */
export function evaluateThresholdCalibration(samples = [], threshold = 0.5) {
  const t = clamp(threshold, 0.05, 0.95);
  const done = (Array.isArray(samples) ? samples : []).filter(
    (s) => s?.state === "done" && s?.analysis?.valid,
  );
  let flaggedAi = 0;
  let clearedHuman = 0;
  let nearBoundary = 0;
  let sumAi = 0;
  let sumEntropy = 0;
  for (const s of done) {
    const p = s.analysis.aiScore;
    if (p >= t) flaggedAi += 1;
    else clearedHuman += 1;
    if (Math.abs(p - t) <= 0.15) nearBoundary += 1;
    sumAi += p;
    sumEntropy += s.analysis.entropyBits;
  }
  const n = done.length;
  return {
    threshold: t,
    total: n,
    flaggedAi,
    clearedHuman,
    nearBoundary,
    meanAiProb: n ? sumAi / n : null,
    meanEntropyBits: n ? sumEntropy / n : null,
  };
}

/** Filter audit queue items by provenance verdict tier and filename/domain search query. */
export function filterAuditQueue(
  items = [],
  { tier = "all", query = "", band = REVIEW_BAND_DEFAULTS } = {},
) {
  const q = String(query ?? "").trim().toLowerCase();
  const targetTier = String(tier || "all").toLowerCase();

  return (Array.isArray(items) ? items : []).filter((it) => {
    if (!it) return false;
    const isDone = it.state === "done" && it.analysis?.valid;
    const itemTier = isDone ? triageProvenance(it.analysis.aiScore, band) : null;
    if (targetTier !== "all") {
      if (!isDone || itemTier !== targetTier) return false;
    }
    if (!q) return true;
    const haystack = [
      it.name,
      it.domain,
      it.analysis?.top1?.label,
      itemTier ? triageProvenanceLabel(itemTier) : "",
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();
    return haystack.includes(q);
  });
}

export function aggregateAuditQueue(items = [], band = REVIEW_BAND_DEFAULTS) {
  const done = (Array.isArray(items) ? items : []).filter(
    (it) => it?.state === "done" && it?.analysis?.valid,
  );
  let aiFlaggedCount = 0;
  let reviewCount = 0;
  let humanClearCount = 0;
  let sumAi = 0;
  let sumEntropy = 0;
  let sumMs = 0;

  for (const it of done) {
    const tier = triageProvenance(it.analysis.aiScore, band);
    if (tier === "ai-flagged") aiFlaggedCount += 1;
    else if (tier === "human-clear") humanClearCount += 1;
    else reviewCount += 1;
    sumAi += it.analysis.aiScore;
    sumEntropy += it.analysis.entropyBits;
    sumMs += Number(it.ms) || 0;
  }

  const n = done.length;
  return {
    count: n,
    aiFlaggedCount,
    reviewCount,
    humanClearCount,
    meanAiProb: n ? sumAi / n : null,
    meanEntropyBits: n ? sumEntropy / n : null,
    meanMs: n ? Math.round(sumMs / n) : null,
  };
}

export const OVERVIEW_CSV_COLUMNS = Object.freeze([
  "label",
  "probability",
  "probability_pct",
  "raw_logit",
]);

export const AUDIT_CSV_COLUMNS = Object.freeze([
  "name",
  "domain",
  "top_prediction",
  "p_ai_pct",
  "p_real_pct",
  "logit_margin",
  "entropy_bits",
  "verdict",
  "latency_ms",
  "nan_count",
]);

export function buildAuditCsvRows(items = [], band = REVIEW_BAND_DEFAULTS) {
  const rows = [];
  for (const it of Array.isArray(items) ? items : []) {
    if (it?.state !== "done" || !it?.analysis?.valid) continue;
    const a = it.analysis;
    const tier = triageProvenance(a.aiScore, band);
    rows.push({
      name: it.name || "submission",
      domain: it.domain || "Uploaded image",
      top_prediction: a.top1?.label || "",
      p_ai_pct: (a.aiScore * 100).toFixed(2),
      p_real_pct: (a.realScore * 100).toFixed(2),
      logit_margin: a.logitMargin == null ? "" : a.logitMargin.toFixed(3),
      entropy_bits: a.entropyBits.toFixed(3),
      verdict: triageProvenanceLabel(tier),
      latency_ms: Math.round(Number(it.ms) || 0),
      nan_count: Number(it.nanCount) || 0,
    });
  }
  return rows;
}

/** Center-square crop helper for crop/upscale tests. */
export function computeCenterCropRect(width, height, pct = 1) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const ratio = clamp(pct, 0.25, 1);
  if (ratio >= 0.999) return { x: 0, y: 0, w: check.width, h: check.height };
  const minSide = Math.min(check.width, check.height);
  const side = Math.max(1, Math.round(minSide * ratio));
  return {
    x: Math.round((check.width - side) / 2),
    y: Math.round((check.height - side) / 2),
    w: side,
    h: side,
  };
}

/** Wild stress-lab specs: compression, grayscale lineart, crop/upscale, rotation, mirror, contrast. */
export const PERTURBATION_SPECS = Object.freeze([
  Object.freeze({
    id: "clean",
    label: "Clean 512×512",
    group: "baseline",
    kind: "clean",
    params: Object.freeze({}),
  }),
  Object.freeze({
    id: "jpeg-q18",
    label: "JPEG Compress (q=18%)",
    group: "compression",
    kind: "reencode",
    params: Object.freeze({ mime: "image/jpeg", quality: 0.18 }),
  }),
  Object.freeze({
    id: "webp-q22",
    label: "WebP Compress (q=22%)",
    group: "compression",
    kind: "reencode",
    params: Object.freeze({ mime: "image/webp", quality: 0.22 }),
  }),
  Object.freeze({
    id: "grayscale-lineart",
    label: "Grayscale Lineart",
    group: "color",
    kind: "filter",
    params: Object.freeze({ grayscale: 100, contrast: 155 }),
  }),
  Object.freeze({
    id: "center-crop-60",
    label: "Center Crop 60%",
    group: "crop",
    kind: "crop",
    params: Object.freeze({ cropPct: 0.6 }),
  }),
  Object.freeze({
    id: "downscale-128",
    label: "128px → 512px Upscale",
    group: "resampling",
    kind: "downscale",
    params: Object.freeze({ smallSize: 128 }),
  }),
  Object.freeze({
    id: "rot-90",
    label: "Rotation 90°",
    group: "geometry",
    kind: "rotate",
    params: Object.freeze({ rotateDeg: 90 }),
  }),
  Object.freeze({
    id: "mirror-h",
    label: "Horizontal Mirror",
    group: "geometry",
    kind: "mirror",
    params: Object.freeze({ mirrorH: true }),
  }),
  Object.freeze({
    id: "high-contrast",
    label: "High Contrast (175%)",
    group: "color",
    kind: "filter",
    params: Object.freeze({ contrast: 175, brightness: 106 }),
  }),
]);

export function buildPerturbationFilter(params = {}) {
  const parts = [];
  if (params.brightness != null && Number(params.brightness) !== 100) {
    parts.push(`brightness(${clamp(params.brightness, 20, 220)}%)`);
  }
  if (params.contrast != null && Number(params.contrast) !== 100) {
    parts.push(`contrast(${clamp(params.contrast, 20, 240)}%)`);
  }
  if (params.blur != null && Number(params.blur) > 0) {
    parts.push(`blur(${clamp(params.blur, 0, 12)}px)`);
  }
  if (params.grayscale != null && Number(params.grayscale) > 0) {
    parts.push(`grayscale(${clamp(params.grayscale, 0, 100)}%)`);
  }
  return parts.length ? parts.join(" ") : "none";
}

export function describePerturbation(spec) {
  if (!spec || spec.kind === "clean") return "none (512×512 native)";
  const p = spec.params || {};
  if (spec.kind === "reencode") return `${p.mime} quality=${Math.round((p.quality || 0.2) * 100)}%`;
  if (spec.kind === "downscale") {
    return `downsample ${p.smallSize}×${p.smallSize} → bilinear 512×512`;
  }
  if (spec.kind === "rotate") return `rotate(${p.rotateDeg}°)`;
  if (spec.kind === "crop") return `center-crop(${Math.round((p.cropPct || 0.6) * 100)}%)`;
  if (spec.kind === "mirror") return "scaleX(-1) horizontal flip";
  return buildPerturbationFilter(p);
}

export function evaluatePerturbation(baselineAnalysis, perturbedAnalysis, spec) {
  const baseAi = baselineAnalysis?.aiScore ?? 0;
  const baseTop1 = baselineAnalysis?.top1?.label || "real";
  const pertAi = perturbedAnalysis?.aiScore ?? 0;
  const pertTop1 = perturbedAnalysis?.top1?.label || "real";
  const pertScore = perturbedAnalysis?.top1?.score ?? 0;
  const aiShift = pertAi - baseAi;
  const verdictFlipped = Boolean(baseTop1 && pertTop1 && baseTop1 !== pertTop1);

  return {
    id: spec.id,
    label: spec.label,
    group: spec.group,
    kind: spec.kind,
    transform: describePerturbation(spec),
    baselineLabel: baseTop1,
    baselineAiScore: baseAi,
    top1Label: pertTop1,
    top1Score: pertScore,
    pertAiScore: pertAi,
    aiShift,
    verdictFlipped,
    entropyBits: perturbedAnalysis?.entropyBits ?? 0,
  };
}

export function summarizeStressSuite(rows = []) {
  const nonBase = rows.filter((r) => r.kind !== "clean");
  const meanAbsShift = nonBase.length
    ? nonBase.reduce((s, r) => s + Math.abs(Number(r.aiShift) || 0), 0) / nonBase.length
    : null;
  const flipCount = nonBase.filter((r) => r.verdictFlipped).length;
  const maxShiftRow = nonBase.length
    ? [...nonBase].sort((a, b) => Math.abs(b.aiShift) - Math.abs(a.aiShift))[0]
    : null;
  return {
    count: rows.length,
    nonBaseCount: nonBase.length,
    meanAbsShift,
    flipCount,
    maxShiftRow,
  };
}

// Multi-model Stage 2 zero-shot tag sets for TinyCLIP ViT-8M/16 forensics.
export const STYLE_CANDIDATES = Object.freeze([
  "anime cel-shaded illustration",
  "digital anime painting",
  "monochrome manga ink drawing",
  "real-world photograph",
  "bar chart or data diagram",
  "3D CGI render",
]);

export const SUBJECT_CANDIDATES = Object.freeze([
  "anime character portrait",
  "cyberpunk city or neon shrine",
  "pastel outdoor landscape",
  "human studio portrait",
  "animal or pet",
  "document or statistical chart",
]);

export const IN_DOMAIN_STYLES = new Set([
  "anime cel-shaded illustration",
  "digital anime painting",
  "monochrome manga ink drawing",
]);

/**
 * Combine Stage 1 (AI Anime Image Detector ViT) authenticity with Stage 2 (TinyCLIP ViT-8M/16)
 * style & subject tags into an honest forensic domain-match assessment.
 */
export function analyzeForensicCombo(stage1Analysis, stage2StyleRes, stage2SubjectRes) {
  if (!stage1Analysis?.valid) return null;
  const topStyle = stage2StyleRes?.scores?.[0] || null;
  const topSubject = stage2SubjectRes?.scores?.[0] || null;
  const styleLabel = topStyle?.label || "unknown";
  const inDomain = IN_DOMAIN_STYLES.has(styleLabel);

  let guardrailStatus = "In-domain illustration";
  let guardrailNote =
    `TinyCLIP classifies the visual medium as "${styleLabel}", matching the anime detector's training domain.`;
  if (!inDomain && topStyle) {
    guardrailStatus = "Out-of-domain caution";
    guardrailNote = `TinyCLIP predicts "${styleLabel}" (${
      formatPct(topStyle.score)
    }), which lies outside AI-Anime-Image-Detector-ViT's anime illustration training distribution. Treat Stage 1 authenticity scores as unreliable here.`;
  }

  return {
    provenanceVerdict: stage1Analysis.top1?.label || "unknown",
    aiProb: stage1Analysis.aiScore,
    realProb: stage1Analysis.realScore,
    logitMargin: stage1Analysis.logitMargin,
    topStyle,
    topSubject,
    inDomain,
    guardrailStatus,
    guardrailNote,
  };
}

/** RFC 4180 CSV cell escaping with OWASP spreadsheet formula-injection neutralization. */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[ \t\r\n]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/** Format rows into RFC 4180 CSV, always emitting the explicit header row even on 0 rows. */
export function formatExportCsv(rows = [], columns = []) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = cols.map(escapeCsvCell).join(",");
  const lines = [header];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      schema: "webai.ai-anime-image-detector.v1",
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE_NAME,
      ...payload,
    },
    null,
    2,
  );
}
