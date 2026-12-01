// Pure, browser-free deterministic core for PaddlePaddle/PP-OCRv6_small_det_onnx
// (2.48M-param LCNetV4 + RepLKFPN DBNet text-line detector, 9.88 MB fp32 ONNX, Apache-2.0)
// and sibling Stage 2 recognizer PaddlePaddle/PP-OCRv6_small_rec_onnx (21.31 MB total, Apache-2.0).
//
// Zero DOM / Canvas / network dependencies — directly unit-tested under Node 22.

export const SLUG = "pp-ocrv6-small-det-onnx";
export const FAMILY = "pp-ocrv6-small-det";
export const MODEL_ID = "PaddlePaddle/PP-OCRv6_small_det_onnx";
export const REC_MODEL_ID = "PaddlePaddle/PP-OCRv6_small_rec_onnx";
export const TASK = "image-to-text";
export const MODALITY = "vision";
export const LICENSE = "apache-2.0";
export const DEVICE = "wasm";
export const DTYPE = "fp32";
export const ORT_VERSION = "1.21.0";

// Exact verified Hugging Face API (?blobs=true) byte lengths
export const DET_ONNX_FILE = "inference.onnx";
export const DET_YML_FILE = "inference.yml";
export const DET_ONNX_BYTES = 9880512;
export const DET_YML_BYTES = 885;
export const DET_TOTAL_BYTES = DET_ONNX_BYTES + DET_YML_BYTES; // 9,881,397 B = 9.88 MB decimal
export const DET_SIZE_MB = 9.9;
export const DET_EXACT_MB = 9.88;

export const REC_ONNX_FILE = "inference.onnx";
export const REC_YML_FILE = "inference.yml";
export const REC_ONNX_BYTES = 21159378;
export const REC_YML_BYTES = 150579;
export const REC_TOTAL_BYTES = REC_ONNX_BYTES + REC_YML_BYTES; // 21,309,957 B = 21.31 MB decimal
export const REC_SIZE_MB = 21.3;
export const REC_EXACT_MB = 21.31;
export const COMBINED_MULTI_SIZE_MB = 31.2;

export const DET_ONNX_URL =
  "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/main/inference.onnx";
export const DET_YML_URL =
  "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/main/inference.yml";
export const REC_ONNX_URL =
  "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/main/inference.onnx";
export const REC_YML_URL =
  "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/main/inference.yml";

export const DET_DEFAULT_MEAN = Object.freeze([0.485, 0.456, 0.406]);
export const DET_DEFAULT_STD = Object.freeze([0.229, 0.224, 0.225]);
export const DET_DEFAULT_THRESH = 0.2;
export const DET_DEFAULT_BOX_THRESH = 0.45;
export const DET_DEFAULT_UNCLIP_RATIO = 1.4;
export const DET_DEFAULT_LIMIT = 640;
export const DET_MAX_CANDIDATES = 3000;
export const REC_TARGET_HEIGHT = 48;
export const REC_VOCAB_SIZE = 18710;
export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;

export const ABLATION_THRESHOLDS = Object.freeze([0.2, 0.3, 0.4, 0.5, 0.6, 0.7]);
export const ABLATION_UNCLIP_RATIOS = Object.freeze([1.0, 1.4, 1.8, 2.2]);

// Zero new raster binaries: 4 first-party procedural Canvas text scenes + 3 ledgered zero-face media/assets
export const SCENE_PRESETS = Object.freeze([
  {
    id: "street-signs",
    label: "Street Signs & Plates",
    shortLabel: "Street Signs",
    kind: "procedural",
    width: 960,
    height: 600,
    category: "signage",
    alt: "Procedural daylight street intersection showing OAK AVE street sign, EXIT 42B highway sign, STOP sign, house plaque 418, and vehicle plates 7TRK 492 and LDN 64K",
    description: "Multi-scale outdoor signs, house number, and vehicle license plates.",
  },
  {
    id: "thermal-receipt",
    label: "Café Thermal Receipt",
    shortLabel: "Receipt",
    kind: "procedural",
    width: 760,
    height: 640,
    category: "receipt",
    alt: "Procedural café thermal receipt with header Harbor Coffee Roasters, itemized order lines, prices, tax, and authorization code",
    description: "Tightly spaced itemized receipt rows, SKU amounts, and footer totals.",
  },
  {
    id: "commercial-invoice",
    label: "Commercial Invoice",
    shortLabel: "Invoice",
    kind: "procedural",
    width: 900,
    height: 620,
    category: "invoice",
    alt: "Procedural B2B commercial invoice form with invoice number INV-2026-0841, billing address, purchase order, itemized table, and amount due",
    description: "Structured document header, tabular columns, and payment totals.",
  },
  {
    id: "parking-plates",
    label: "Parking Bay Plates",
    shortLabel: "Plates",
    kind: "procedural",
    width: 920,
    height: 580,
    category: "plates",
    alt: "Procedural parking bay scene with three license plates CA 8KLP209, UK LDN 64K, and DE BMW 4021 plus bay signage",
    description: "High-contrast regional plates and painted bay markings.",
  },
  {
    id: "blog-article",
    label: "Tech Blog Article",
    shortLabel: "Blog Post",
    kind: "asset",
    file: "media/assets/screenshot-paul-post.webp",
    fallbackFile: "media/assets/screenshot-paul-post.jpg",
    width: 1280,
    height: 900,
    category: "document",
    alt: "Screenshot of a technical blog article on converting PyTorch models for the browser with headings and code text",
    description: "Real ledgered web-article screenshot with dense prose and code lines.",
  },
  {
    id: "wiki-article",
    label: "Wikipedia Article",
    shortLabel: "Wikipedia",
    kind: "asset",
    file: "media/assets/screenshot-wikipedia-article.webp",
    fallbackFile: "media/assets/screenshot-wikipedia-article.jpg",
    width: 1280,
    height: 900,
    category: "document",
    alt: "Screenshot of the English Wikipedia Depth map encyclopedia article with navigation links, headings, paragraphs, and captions",
    description: "Real ledgered multi-column encyclopedia layout with mixed typography.",
  },
  {
    id: "stats-chart",
    label: "Chart Labels",
    shortLabel: "Bar Chart",
    kind: "asset",
    file: "media/assets/statistics-chart.webp",
    fallbackFile: "media/assets/statistics-chart.jpg",
    width: 967,
    height: 670,
    category: "chart",
    alt: "Vertical bar chart displaying survey vote counts with numeric axis ticks, category labels, and chart title",
    description: "Real ledgered statistical chart with sparse axis ticks and legends.",
  },
]);

// 5-regime stress suite for wild/ measuring detection recall & box IoU retention
export const WILD_REGIMES = Object.freeze([
  {
    id: "tiny-8px",
    label: "Tiny 8px Text",
    shortLabel: "Tiny 8px",
    challenge: "Micro-scale 8px–10px legal/label lines testing spatial stride resolution floor.",
    width: 900,
    height: 540,
  },
  {
    id: "skewed-18",
    label: "Skewed 18° Sign",
    shortLabel: "Skewed 18°",
    challenge: "Directional road/transit signs rotated exactly 18° testing oriented DBNet quads.",
    width: 900,
    height: 540,
  },
  {
    id: "low-contrast",
    label: "Low-Contrast Receipt",
    shortLabel: "Low Contrast",
    challenge: "Faded thermal ink (~18% luminance contrast) on mottled warm receipt stock.",
    width: 900,
    height: 540,
  },
  {
    id: "motion-blur",
    label: "Motion Blur",
    shortLabel: "Motion Blur",
    challenge: "Horizontal directional dashcam motion blur (7px smear) across signs and plates.",
    width: 900,
    height: 540,
  },
  {
    id: "dense-table",
    label: "Dense Multi-Column Table",
    shortLabel: "Dense Table",
    challenge: "4-column × 7-row tightly spaced financial ledger testing horizontal box separation.",
    width: 900,
    height: 540,
  },
]);

export function clamp(value, min, max) {
  if (!Number.isFinite(value)) return min;
  return value < min ? min : value > max ? max : value;
}

export function getScenePreset(id) {
  return SCENE_PRESETS.find((s) => s.id === id) || SCENE_PRESETS[0];
}

export function getWildRegime(id) {
  return WILD_REGIMES.find((r) => r.id === id) || WILD_REGIMES[0];
}

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 8 || h < 8 || w > 12000 || h > 12000) {
    throw new Error(`Invalid image dimensions (${width}x${height}). Expected 8..12000 px.`);
  }
  return { width: Math.round(w), height: Math.round(h) };
}

export function countNonFinite(arr) {
  if (!arr || !arr.length) return 0;
  let bad = 0;
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) bad += 1;
  }
  return bad;
}

/**
 * Parse PP-OCRv6_small_det_onnx/inference.yml to ground default DBPostProcess & NormalizeImage parameters.
 */
export function parseDetInferenceYaml(ymlText) {
  const text = String(ymlText || "");
  const pickNum = (re, fallback) => {
    const m = text.match(re);
    if (!m) return fallback;
    const v = Number(m[1]);
    return Number.isFinite(v) ? v : fallback;
  };
  const pickStr = (re, fallback) => {
    const m = text.match(re);
    return m ? m[1].trim() : fallback;
  };
  const pickList3 = (key, fallback) => {
    const re = new RegExp(`${key}:\\s*\\n\\s*-\\s*([\\d.]+)\\s*\\n\\s*-\\s*([\\d.]+)\\s*\\n\\s*-\\s*([\\d.]+)`);
    const m = text.match(re);
    if (!m) return [...fallback];
    const nums = [Number(m[1]), Number(m[2]), Number(m[3])];
    return nums.every(Number.isFinite) ? nums : [...fallback];
  };

  return {
    modelName: pickStr(/model_name:\s*([^\r\n]+)/, "PP-OCRv6_small_det"),
    postProcessName: pickStr(/PostProcess:[\s\S]*?name:\s*([^\r\n]+)/, "DBPostProcess"),
    thresh: pickNum(/(?:^|\n)\s*thresh:\s*([\d.]+)/, DET_DEFAULT_THRESH),
    boxThresh: pickNum(/(?:^|\n)\s*box_thresh:\s*([\d.]+)/, DET_DEFAULT_BOX_THRESH),
    unclipRatio: pickNum(/(?:^|\n)\s*unclip_ratio:\s*([\d.]+)/, DET_DEFAULT_UNCLIP_RATIO),
    maxCandidates: Math.round(pickNum(/(?:^|\n)\s*max_candidates:\s*(\d+)/, DET_MAX_CANDIDATES)),
    imgMode: pickStr(/img_mode:\s*([^\r\n]+)/, "BGR"),
    mean: pickList3("mean", DET_DEFAULT_MEAN),
    std: pickList3("std", DET_DEFAULT_STD),
  };
}

/**
 * Parse PostProcess.character_dict from PP-OCRv6_small_rec_onnx/inference.yml.
 * Index 0 = CTC blank, 1..18708 = character_dict entries, 18709 = space (" ") => 18,710 vocab.
 */
export function parsePaddleCharacterDict(ymlText) {
  const lines = String(ymlText || "").split(/\r?\n/);
  const start = lines.findIndex((l) => l.trim() === "character_dict:");
  if (start < 0) {
    throw new Error("character_dict not found in PP-OCRv6_small_rec_onnx inference.yml");
  }
  const chars = [""]; // index 0 = CTC blank
  for (let i = start + 1; i < lines.length; i++) {
    const line = lines[i];
    if (!line.startsWith("  - ")) break;
    let v = line.slice(4);
    if (v.length >= 2 && v[0] === "'" && v[v.length - 1] === "'") {
      v = v.slice(1, -1).replace(/''/g, "'");
    } else if (v.length >= 2 && v[0] === '"' && v[v.length - 1] === '"') {
      v = v.slice(1, -1).replace(/\\"/g, '"').replace(/\\\\/g, "\\");
    }
    chars.push(v);
  }
  chars.push(" ");
  return chars;
}

/**
 * Compute DBNet input dimensions snapped to multiples of 32 (minimum 32x32), clamped to maxSide.
 */
export function computeDetResizeDims(origW, origH, limit = DET_DEFAULT_LIMIT) {
  validateImageDimensions(origW, origH);
  const maxSide = clamp(Math.round(Number(limit) || DET_DEFAULT_LIMIT), 128, 1280);
  const scale = Math.min(maxSide / Math.max(origW, origH), 1);
  const nw = Math.max(32, Math.round((origW * scale) / 32) * 32);
  const nh = Math.max(32, Math.round((origH * scale) / 32) * 32);
  return { nw, nh, scaleX: origW / nw, scaleY: origH / nh };
}

/**
 * Convert an RGBA Uint8ClampedArray [nh * nw * 4] into BGR ImageNet-normalized Float32 CHW [3 * nh * nw]
 * matching PP-OCRv6_small_det_onnx/inference.yml (img_mode: BGR, scale: 1/255, ImageNet mean/std).
 */
export function preprocessDetRgbaToBgrChw(
  rgba,
  nw,
  nh,
  mean = DET_DEFAULT_MEAN,
  std = DET_DEFAULT_STD,
) {
  const N = nw * nh;
  const out = new Float32Array(3 * N);
  const m0 = mean[0];
  const m1 = mean[1];
  const m2 = mean[2];
  const s0 = std[0];
  const s1 = std[1];
  const s2 = std[2];
  for (let i = 0; i < N; i++) {
    const p = i * 4;
    // Channel 0 = B, Channel 1 = G, Channel 2 = R
    out[i] = (rgba[p + 2] / 255 - m0) / s0;
    out[N + i] = (rgba[p + 1] / 255 - m1) / s1;
    out[2 * N + i] = (rgba[p] / 255 - m2) / s2;
  }
  return out;
}

/**
 * Convert an RGBA line-crop buffer [h * w * 4] into BGR [-1, 1] Float32 CHW [3 * h * w]
 * matching PP-OCRv6_small_rec_onnx/inference.yml ((v / 255 - 0.5) / 0.5).
 */
export function preprocessRecRgbaToBgrChw(rgba, width, height) {
  const N = width * height;
  const out = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) {
    const p = i * 4;
    out[i] = (rgba[p + 2] / 255 - 0.5) / 0.5;
    out[N + i] = (rgba[p + 1] / 255 - 0.5) / 0.5;
    out[2 * N + i] = (rgba[p] / 255 - 0.5) / 0.5;
  }
  return out;
}

/** Monotone-chain 2D convex hull over { x, y } integer/float points. */
export function convexHull(rawPts) {
  const pts = rawPts.map((p) => ({ x: p.x, y: p.y })).sort((a, b) => a.x - b.x || a.y - b.y);
  if (pts.length <= 2) return pts;
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

/**
 * Compute minimum-area oriented bounding rectangle and expand outward via DBNet Vatti-style unclipping:
 *   distance d = (area * unclipRatio) / perimeter.
 */
export function minAreaUnclippedRect(pts, unclipRatio = DET_DEFAULT_UNCLIP_RATIO) {
  const hull = convexHull(pts);
  if (hull.length < 3) return null;
  let best = null;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i];
    const b = hull[(i + 1) % hull.length];
    const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    const ux = (b.x - a.x) / len;
    const uy = (b.y - a.y) / len;
    const vx = -uy;
    const vy = ux;
    let minu = Infinity;
    let maxu = -Infinity;
    let minv = Infinity;
    let maxv = -Infinity;
    for (const p of hull) {
      const du = p.x * ux + p.y * uy;
      const dv = p.x * vx + p.y * vy;
      if (du < minu) minu = du;
      if (du > maxu) maxu = du;
      if (dv < minv) minv = dv;
      if (dv > maxv) maxv = dv;
    }
    const area = (maxu - minu) * (maxv - minv);
    if (!best || area < best.area) {
      best = { area, ux, uy, vx, vy, minu, maxu, minv, maxv };
    }
  }
  const c = best;
  const du = c.maxu - c.minu;
  const dv = c.maxv - c.minv;
  if (Math.min(du, dv) < 1.5) return null;

  const ratio = clamp(Number(unclipRatio), 0.5, 3.0);
  const perimeter = 2 * (du + dv);
  const expansion = perimeter > 0 ? (c.area * ratio) / perimeter : 0;
  const corner = (u, v) => ({ x: c.ux * u + c.vx * v, y: c.uy * u + c.vy * v });
  return {
    rawArea: c.area,
    expansion,
    quad: [
      corner(c.minu - expansion, c.minv - expansion),
      corner(c.maxu + expansion, c.minv - expansion),
      corner(c.maxu + expansion, c.maxv + expansion),
      corner(c.minu - expansion, c.maxv + expansion),
    ],
  };
}

/** Order quad vertices clockwise starting from top-left along the longest edge, clamped to [0..imgW, 0..imgH]. */
export function canonicalizeQuad(pts, imgW, imgH) {
  const clamped = pts.map((p) => ({
    x: Math.max(0, Math.min(imgW, p.x)),
    y: Math.max(0, Math.min(imgH, p.y)),
  }));
  const d01 = Math.hypot(clamped[1].x - clamped[0].x, clamped[1].y - clamped[0].y);
  const d03 = Math.hypot(clamped[3].x - clamped[0].x, clamped[3].y - clamped[0].y);
  let q = d03 > d01 ? [clamped[3], clamped[0], clamped[1], clamped[2]] : clamped;
  const dx = q[1].x - q[0].x;
  const dy = q[1].y - q[0].y;
  if (dx < -1e-3 || (Math.abs(dx) <= 1e-3 && dy < 0)) {
    q = [q[2], q[3], q[0], q[1]];
  }
  const e1x = q[1].x - q[0].x;
  const e1y = q[1].y - q[0].y;
  const e2x = q[3].x - q[0].x;
  const e2y = q[3].y - q[0].y;
  if (e1x * e2y - e1y * e2x < 0) {
    q = [q[3], q[2], q[1], q[0]];
  }
  return q;
}

/** Sort detected boxes in natural top-to-bottom, left-to-right reading order. */
export function sortBoxesReadingOrder(boxes) {
  const list = [...boxes];
  list.sort((a, b) => {
    const lineBand = Math.max(10, Math.min(a.h || 16, b.h || 16) * 0.55);
    if (Math.abs(a.cy - b.cy) > lineBand) return a.cy - b.cy;
    return a.box.x0 - b.box.x0;
  });
  return list.map((b, idx) => ({ ...b, index: idx + 1 }));
}

/**
 * Pure DBNet post-processor over raw probability map Float32Array [nh * nw].
 * Reports both surviving text polygons AND raw 8-connected component counts so threshold
 * and unclip-ratio ablations expose exact box merging vs fragmenting behavior.
 */
export function decodeDbProbabilityMap(prob, nw, nh, opts = {}, imgW = nw, imgH = nh) {
  const thresh = clamp(Number(opts.detThresh ?? opts.thresh ?? DET_DEFAULT_THRESH), 0.05, 0.95);
  const boxThresh = clamp(Number(opts.boxThresh ?? DET_DEFAULT_BOX_THRESH), 0.05, 0.99);
  const unclipRatio = clamp(Number(opts.unclipRatio ?? DET_DEFAULT_UNCLIP_RATIO), 0.5, 3.0);
  const minPixels = Math.max(4, Math.round(Number(opts.minPixels ?? 6)));
  const minSidePx = Math.max(3, Number(opts.minSidePx ?? 5));
  const maxCandidates = Math.max(1, Math.round(Number(opts.maxCandidates ?? DET_MAX_CANDIDATES)));

  const sx = imgW / nw;
  const sy = imgH / nh;
  const N = nw * nh;
  const bin = new Uint8Array(N);

  let nanCount = 0;
  let probMin = Infinity;
  let probMax = -Infinity;
  let probSum = 0;
  let activePixels = 0;

  for (let i = 0; i < N; i++) {
    const v = prob[i];
    if (!Number.isFinite(v)) {
      nanCount += 1;
      bin[i] = 0;
      continue;
    }
    if (v < probMin) probMin = v;
    if (v > probMax) probMax = v;
    probSum += v;
    if (v > thresh) {
      bin[i] = 1;
      activePixels += 1;
    }
  }
  if (!Number.isFinite(probMin)) probMin = 0;
  if (!Number.isFinite(probMax)) probMax = 0;

  const seen = new Uint8Array(N);
  const stack = new Int32Array(N);
  const boxes = [];
  let rawComponentCount = 0;
  let filteredSmallCount = 0;
  let filteredLowScoreCount = 0;

  for (let start = 0; start < N; start++) {
    if (!bin[start] || seen[start]) continue;
    rawComponentCount += 1;
    let sp = 0;
    stack[sp++] = start;
    seen[start] = 1;
    const pts = [];
    let scoreSum = 0;
    let maxBlobProb = 0;

    while (sp > 0) {
      const idx = stack[--sp];
      const x = idx % nw;
      const y = (idx / nw) | 0;
      pts.push({ x, y });
      const pv = prob[idx];
      scoreSum += pv;
      if (pv > maxBlobProb) maxBlobProb = pv;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (!dx && !dy) continue;
          const ny = y + dy;
          const nx = x + dx;
          if (ny < 0 || ny >= nh || nx < 0 || nx >= nw) continue;
          const nidx = ny * nw + nx;
          if (bin[nidx] && !seen[nidx]) {
            seen[nidx] = 1;
            stack[sp++] = nidx;
          }
        }
      }
    }

    if (pts.length < minPixels) {
      filteredSmallCount += 1;
      continue;
    }
    const detScore = scoreSum / pts.length;
    if (detScore < boxThresh) {
      filteredLowScoreCount += 1;
      continue;
    }
    if (boxes.length >= maxCandidates) continue;

    const unclipped = minAreaUnclippedRect(pts, unclipRatio);
    if (!unclipped) {
      filteredSmallCount += 1;
      continue;
    }

    const scaled = unclipped.quad.map((p) => ({ x: p.x * sx, y: p.y * sy }));
    const quad = canonicalizeQuad(scaled, imgW, imgH);
    const w = Math.hypot(quad[1].x - quad[0].x, quad[1].y - quad[0].y);
    const h = Math.hypot(quad[3].x - quad[0].x, quad[3].y - quad[0].y);
    if (w < minSidePx || h < minSidePx) {
      filteredSmallCount += 1;
      continue;
    }

    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    for (const p of quad) {
      if (p.x < x0) x0 = p.x;
      if (p.x > x1) x1 = p.x;
      if (p.y < y0) y0 = p.y;
      if (p.y > y1) y1 = p.y;
    }
    const cx = (quad[0].x + quad[1].x + quad[2].x + quad[3].x) / 4;
    const cy = (quad[0].y + quad[1].y + quad[2].y + quad[3].y) / 4;
    const angleRad = Math.atan2(quad[1].y - quad[0].y, quad[1].x - quad[0].x);
    const areaPx = Math.round(w * h);

    boxes.push({
      points: quad.map((p) => ({ x: Math.round(p.x * 10) / 10, y: Math.round(p.y * 10) / 10 })),
      box: {
        x0: Math.round(x0 * 10) / 10,
        y0: Math.round(y0 * 10) / 10,
        x1: Math.round(x1 * 10) / 10,
        y1: Math.round(y1 * 10) / 10,
      },
      cx: Math.round(cx * 10) / 10,
      cy: Math.round(cy * 10) / 10,
      w: Math.round(w * 10) / 10,
      h: Math.round(h * 10) / 10,
      areaPx,
      kernelPixels: pts.length,
      unclipDistancePx: Math.round(unclipped.expansion * ((sx + sy) / 2) * 10) / 10,
      angleRad,
      angle: Math.round(((angleRad * 180) / Math.PI) * 10) / 10,
      detScore: Math.round(detScore * 10000) / 10000,
      peakProb: Math.round(maxBlobProb * 10000) / 10000,
    });
  }

  const ordered = sortBoxesReadingOrder(boxes);
  const meanBoxScore = ordered.length
    ? Math.round((ordered.reduce((acc, b) => acc + b.detScore, 0) / ordered.length) * 10000) / 10000
    : 0;
  const meanBoxAreaPx = ordered.length
    ? Math.round(ordered.reduce((acc, b) => acc + b.areaPx, 0) / ordered.length)
    : 0;

  return {
    boxes: ordered,
    rawComponentCount,
    filteredSmallCount,
    filteredLowScoreCount,
    meanBoxScore,
    meanBoxAreaPx,
    nanCount,
    params: { thresh, boxThresh, unclipRatio },
    probStats: {
      min: Math.round(probMin * 10000) / 10000,
      max: Math.round(probMax * 10000) / 10000,
      mean: N > 0 ? Math.round((probSum / N) * 10000) / 10000 : 0,
      activePixels,
      activePixelPct: N > 0 ? Math.round((activePixels / N) * 10000) / 100 : 0,
    },
  };
}

/**
 * Run a deterministic DBNet threshold ablation (0.2..0.7) and unclip-ratio sweep (1.0..2.2)
 * directly on a live probability map so Basics visitors observe box merging vs fragmenting.
 */
export function runThresholdAblation(prob, nw, nh, imgW, imgH, opts = {}) {
  const thresholds = opts.thresholds || ABLATION_THRESHOLDS;
  const unclipRatios = opts.unclipRatios || ABLATION_UNCLIP_RATIOS;
  const fixedUnclip = Number(opts.unclipRatio ?? DET_DEFAULT_UNCLIP_RATIO);
  const fixedThresh = Number(opts.thresh ?? DET_DEFAULT_THRESH);
  const boxThresh = Number(opts.boxThresh ?? DET_DEFAULT_BOX_THRESH);

  const thresholdRows = thresholds.map((t) => {
    const res = decodeDbProbabilityMap(
      prob,
      nw,
      nh,
      { thresh: t, boxThresh, unclipRatio: fixedUnclip },
      imgW,
      imgH,
    );
    return {
      thresh: Number(t.toFixed(2)),
      unclipRatio: fixedUnclip,
      rawComponentCount: res.rawComponentCount,
      boxCount: res.boxes.length,
      filteredSmallCount: res.filteredSmallCount,
      filteredLowScoreCount: res.filteredLowScoreCount,
      meanBoxScore: res.meanBoxScore,
      meanBoxAreaPx: res.meanBoxAreaPx,
      activePixelPct: res.probStats.activePixelPct,
      nanCount: res.nanCount,
    };
  });

  // Classify each threshold point relative to the mid-range reference (t = 0.3 or 0.4)
  const midRow = thresholdRows.find((r) => Math.abs(r.thresh - 0.3) < 0.05) || thresholdRows[0];
  const refBoxes = Math.max(1, midRow?.boxCount || 1);
  const refArea = Math.max(1, midRow?.meanBoxAreaPx || 1);
  for (const row of thresholdRows) {
    if (row.boxCount === 0) {
      row.regime = "Dropped";
    } else if (row.thresh <= 0.25 && (row.meanBoxAreaPx > refArea * 1.18 || row.boxCount < refBoxes * 0.85)) {
      row.regime = "Merging risk";
    } else if (row.thresh >= 0.55 && (row.boxCount > refBoxes * 1.15 || row.rawComponentCount > (midRow?.rawComponentCount || 1) * 1.15)) {
      row.regime = "Fragmenting";
    } else if (row.thresh >= 0.55 && row.boxCount < refBoxes * 0.75) {
      row.regime = "Pruning weak lines";
    } else {
      row.regime = "Balanced";
    }
  }

  const unclipRows = unclipRatios.map((u) => {
    const res = decodeDbProbabilityMap(
      prob,
      nw,
      nh,
      { thresh: fixedThresh, boxThresh, unclipRatio: u },
      imgW,
      imgH,
    );
    const meanExpansionPx = res.boxes.length
      ? Math.round((res.boxes.reduce((s, b) => s + b.unclipDistancePx, 0) / res.boxes.length) * 10) / 10
      : 0;
    const totalAreaPct = Math.round(
      (res.boxes.reduce((s, b) => s + b.areaPx, 0) / Math.max(1, imgW * imgH)) * 1000,
    ) / 10;
    return {
      unclipRatio: Number(u.toFixed(1)),
      thresh: fixedThresh,
      boxCount: res.boxes.length,
      rawComponentCount: res.rawComponentCount,
      meanBoxAreaPx: res.meanBoxAreaPx,
      meanExpansionPx,
      totalAreaPct,
      nanCount: res.nanCount,
    };
  });

  return { thresholdRows, unclipRows };
}

/**
 * Convert a DBNet [nh * nw] probability map into a perceptually legible RGBA heatmap buffer
 * (deep slate -> indigo -> amber -> warm cream) highlighting pixels above `thresh`.
 */
export function buildProbHeatmapRgba(prob, nw, nh, thresh = DET_DEFAULT_THRESH) {
  const N = nw * nh;
  const rgba = new Uint8ClampedArray(N * 4);
  for (let i = 0; i < N; i++) {
    const raw = prob[i];
    const v = Number.isFinite(raw) ? clamp(raw, 0, 1) : 0;
    let r = 0;
    let g = 0;
    let b = 0;
    if (v < 0.25) {
      const t = v / 0.25;
      r = Math.round(18 + t * 45);
      g = Math.round(20 + t * 33);
      b = Math.round(34 + t * 145);
    } else if (v < 0.6) {
      const t = (v - 0.25) / 0.35;
      r = Math.round(63 + t * 168);
      g = Math.round(53 + t * 72);
      b = Math.round(179 - t * 142);
    } else {
      const t = (v - 0.6) / 0.4;
      r = Math.round(231 + t * 24);
      g = Math.round(125 + t * 124);
      b = Math.round(37 + t * 188);
    }
    const p = i * 4;
    rgba[p] = r;
    rgba[p + 1] = g;
    rgba[p + 2] = b;
    rgba[p + 3] = v >= thresh ? 230 : Math.round(70 + v * 260);
  }
  return rgba;
}

/** Standard axis-aligned Intersection over Union between two { x0, y0, x1, y1 } boxes. */
export function computeBoxIoU(a, b) {
  if (!a || !b) return 0;
  const ix0 = Math.max(a.x0, b.x0);
  const iy0 = Math.max(a.y0, b.y0);
  const ix1 = Math.min(a.x1, b.x1);
  const iy1 = Math.min(a.y1, b.y1);
  const iw = Math.max(0, ix1 - ix0);
  const ih = Math.max(0, iy1 - iy0);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.x1 - a.x0) * Math.max(0, a.y1 - a.y0);
  const areaB = Math.max(0, b.x1 - b.x0) * Math.max(0, b.y1 - b.y0);
  const denom = areaA + areaB - inter;
  return denom > 0 ? inter / denom : 0;
}

/**
 * Evaluate DBNet detection recall and box IoU retention against ground-truth text-line boxes
 * via greedy 1-to-1 best-IoU matching.
 */
export function evaluateDetectionRecall(detectedBoxes = [], referenceBoxes = [], iouThresh = 0.35) {
  const dets = detectedBoxes.map((d, i) => ({
    idx: i,
    box: d.box || d,
    score: d.detScore ?? 1,
  }));
  const refs = referenceBoxes.map((r, i) => ({
    idx: i,
    label: r.label || `Line ${i + 1}`,
    box: r.box || r,
  }));

  if (!refs.length) {
    return {
      refCount: 0,
      detCount: dets.length,
      matchedCount: 0,
      recall: 0,
      recallPct: 0,
      precision: 0,
      precisionPct: 0,
      meanMatchedIoU: 0,
      boxIoURetention: 0,
      boxIoURetentionPct: 0,
      matches: [],
    };
  }

  const pairs = [];
  for (const r of refs) {
    for (const d of dets) {
      const iou = computeBoxIoU(r.box, d.box);
      if (iou > 0) pairs.push({ rIdx: r.idx, dIdx: d.idx, iou });
    }
  }
  pairs.sort((a, b) => b.iou - a.iou);

  const usedRef = new Set();
  const usedDet = new Set();
  const bestByRef = new Map();
  for (const p of pairs) {
    if (usedRef.has(p.rIdx) || usedDet.has(p.dIdx)) continue;
    usedRef.add(p.rIdx);
    usedDet.add(p.dIdx);
    bestByRef.set(p.rIdx, p);
  }

  let matchedCount = 0;
  let matchedIoUSum = 0;
  let allRefIoUSum = 0;
  const matches = refs.map((r) => {
    const m = bestByRef.get(r.idx);
    const iou = m ? m.iou : 0;
    const hit = iou >= iouThresh;
    allRefIoUSum += iou;
    if (hit) {
      matchedCount += 1;
      matchedIoUSum += iou;
    }
    return {
      refIndex: r.idx + 1,
      label: r.label,
      detIndex: m ? m.dIdx + 1 : null,
      iou: Math.round(iou * 1000) / 1000,
      matched: hit,
    };
  });

  const recall = matchedCount / refs.length;
  const precision = dets.length > 0 ? matchedCount / dets.length : 0;
  const meanMatchedIoU = matchedCount > 0 ? matchedIoUSum / matchedCount : 0;
  const boxIoURetention = allRefIoUSum / refs.length;

  return {
    refCount: refs.length,
    detCount: dets.length,
    matchedCount,
    recall: Math.round(recall * 10000) / 10000,
    recallPct: Math.round(recall * 1000) / 10,
    precision: Math.round(precision * 10000) / 10000,
    precisionPct: Math.round(precision * 1000) / 10,
    meanMatchedIoU: Math.round(meanMatchedIoU * 10000) / 10000,
    boxIoURetention: Math.round(boxIoURetention * 10000) / 10000,
    boxIoURetentionPct: Math.round(boxIoURetention * 1000) / 10,
    matches,
  };
}

/**
 * Pure horizontal directional motion-blur kernel over RGBA pixels (used by wild/ Motion Blur regime).
 */
export function applyHorizontalMotionBlurRgba(rgba, width, height, radius = 6) {
  const r = clamp(Math.round(Number(radius) || 6), 1, 24);
  const out = new Uint8ClampedArray(rgba.length);
  const win = r * 2 + 1;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    let sr = 0;
    let sg = 0;
    let sb = 0;
    for (let k = -r; k <= r; k++) {
      const cx = clamp(k, 0, width - 1);
      const idx = (row + cx) * 4;
      sr += rgba[idx];
      sg += rgba[idx + 1];
      sb += rgba[idx + 2];
    }
    for (let x = 0; x < width; x++) {
      const oi = (row + x) * 4;
      out[oi] = Math.round(sr / win);
      out[oi + 1] = Math.round(sg / win);
      out[oi + 2] = Math.round(sb / win);
      out[oi + 3] = 255;
      const outX = clamp(x - r, 0, width - 1);
      const inX = clamp(x + r + 1, 0, width - 1);
      const iOut = (row + outX) * 4;
      const iIn = (row + inX) * 4;
      sr += rgba[iIn] - rgba[iOut];
      sg += rgba[iIn + 1] - rgba[iOut + 1];
      sb += rgba[iIn + 2] - rgba[iOut + 2];
    }
  }
  return out;
}

/**
 * Greedy CTC decoder for PP-OCRv6_small_rec_onnx output tensor [1, T, 18710].
 * Blank token = 0; collapses consecutive duplicate indices and tracks NaN/Inf counts.
 */
export function decodeCtcLogits(data, T, V, charset) {
  let text = "";
  let prev = 0;
  let scoreSum = 0;
  let charCount = 0;
  let nanCount = 0;

  for (let t = 0; t < T; t++) {
    const base = t * V;
    let bestIdx = 0;
    let bestVal = -Infinity;
    for (let v = 0; v < V; v++) {
      const val = data[base + v];
      if (!Number.isFinite(val)) {
        nanCount += 1;
        continue;
      }
      if (val > bestVal) {
        bestVal = val;
        bestIdx = v;
      }
    }
    if (bestIdx !== 0 && bestIdx !== prev) {
      const ch = charset[bestIdx] ?? "";
      if (ch) {
        text += ch;
        scoreSum += clamp(bestVal, 0, 1);
        charCount += 1;
      }
    }
    prev = bestIdx;
  }

  return {
    text: text.trim(),
    recScore: charCount > 0 ? Math.round((scoreSum / charCount) * 10000) / 10000 : 0,
    charCount,
    nanCount,
  };
}

// ── OWASP formula-injection-safe CSV formatting ───────────────────────────────

export function csvCell(value) {
  let s = String(value ?? "")
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, " ")
    .replace(/\r?\n/g, " ");
  if (/^[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatOverviewCsv(boxes = [], meta = {}) {
  const header = [
    "box_index",
    "source",
    "x0",
    "y0",
    "x1",
    "y1",
    "width_px",
    "height_px",
    "angle_deg",
    "det_score",
    "peak_prob",
    "unclip_dist_px",
    "quad_points",
  ].join(",");
  const rows = boxes.map((b, i) =>
    [
      csvCell(b.index ?? i + 1),
      csvCell(meta.source || "scene"),
      csvCell(b.box.x0),
      csvCell(b.box.y0),
      csvCell(b.box.x1),
      csvCell(b.box.y1),
      csvCell(b.w),
      csvCell(b.h),
      csvCell(b.angle),
      csvCell(b.detScore),
      csvCell(b.peakProb ?? b.detScore),
      csvCell(b.unclipDistancePx ?? 0),
      csvCell(JSON.stringify(b.points)),
    ].join(","),
  );
  return [header, ...rows].join("\n");
}

export function formatAblationCsv(thresholdRows = [], unclipRows = [], source = "scene") {
  const header = [
    "sweep_kind",
    "source",
    "thresh",
    "unclip_ratio",
    "raw_components",
    "detected_boxes",
    "mean_box_score",
    "mean_box_area_px",
    "regime_or_area_pct",
    "nan_count",
  ].join(",");
  const rows = [];
  for (const r of thresholdRows) {
    rows.push(
      [
        csvCell("threshold"),
        csvCell(source),
        csvCell(r.thresh),
        csvCell(r.unclipRatio),
        csvCell(r.rawComponentCount),
        csvCell(r.boxCount),
        csvCell(r.meanBoxScore),
        csvCell(r.meanBoxAreaPx),
        csvCell(r.regime),
        csvCell(r.nanCount),
      ].join(","),
    );
  }
  for (const u of unclipRows) {
    rows.push(
      [
        csvCell("unclip_ratio"),
        csvCell(source),
        csvCell(u.thresh),
        csvCell(u.unclipRatio),
        csvCell(u.rawComponentCount),
        csvCell(u.boxCount),
        csvCell(""),
        csvCell(u.meanBoxAreaPx),
        csvCell(`${u.totalAreaPct}%`),
        csvCell(u.nanCount),
      ].join(","),
    );
  }
  return [header, ...rows].join("\n");
}

export function formatQueueCsv(items = []) {
  const header = [
    "document",
    "status",
    "box_index",
    "x0",
    "y0",
    "x1",
    "y1",
    "width_px",
    "height_px",
    "angle_deg",
    "det_score",
    "det_ms",
    "nan_count",
    "quad_points",
  ].join(",");
  const rows = [];
  for (const item of items) {
    if (!item.boxes || !item.boxes.length) {
      rows.push(
        [
          csvCell(item.name),
          csvCell(item.status),
          csvCell(0),
          csvCell(""),
          csvCell(""),
          csvCell(""),
          csvCell(""),
          csvCell(""),
          csvCell(""),
          csvCell(""),
          csvCell(""),
          csvCell(item.detMs ?? ""),
          csvCell(item.nanCount ?? 0),
          csvCell("[]"),
        ].join(","),
      );
      continue;
    }
    for (const b of item.boxes) {
      rows.push(
        [
          csvCell(item.name),
          csvCell(item.status),
          csvCell(b.index),
          csvCell(b.box.x0),
          csvCell(b.box.y0),
          csvCell(b.box.x1),
          csvCell(b.box.y1),
          csvCell(b.w),
          csvCell(b.h),
          csvCell(b.angle),
          csvCell(b.detScore),
          csvCell(item.detMs ?? ""),
          csvCell(item.nanCount ?? 0),
          csvCell(JSON.stringify(b.points)),
        ].join(","),
      );
    }
  }
  return [header, ...rows].join("\n");
}

export function formatWildCsv(rows = []) {
  const header = [
    "regime_id",
    "regime_label",
    "gt_boxes",
    "detected_boxes",
    "matched_boxes",
    "recall_pct",
    "precision_pct",
    "box_iou_retention_pct",
    "mean_matched_iou",
    "det_ms",
    "nan_count",
  ].join(",");
  const body = rows.map((r) =>
    [
      csvCell(r.id),
      csvCell(r.label),
      csvCell(r.refCount),
      csvCell(r.detCount),
      csvCell(r.matchedCount),
      csvCell(r.recallPct),
      csvCell(r.precisionPct),
      csvCell(r.boxIoURetentionPct),
      csvCell(r.meanMatchedIoU),
      csvCell(r.detMs),
      csvCell(r.nanCount),
    ].join(","),
  );
  return [header, ...body].join("\n");
}

export function formatMultiModelCsv(lines = [], source = "scene") {
  const header = [
    "line_index",
    "source",
    "recognized_text",
    "rec_score",
    "det_score",
    "angle_deg",
    "x0",
    "y0",
    "x1",
    "y1",
    "quad_points",
  ].join(",");
  const body = lines.map((l, i) =>
    [
      csvCell(l.index ?? i + 1),
      csvCell(source),
      csvCell(l.text || ""),
      csvCell(l.recScore ?? 0),
      csvCell(l.detScore ?? 0),
      csvCell(l.angle ?? 0),
      csvCell(l.box?.x0 ?? 0),
      csvCell(l.box?.y0 ?? 0),
      csvCell(l.box?.x1 ?? 0),
      csvCell(l.box?.y1 ?? 0),
      csvCell(JSON.stringify(l.points || [])),
    ].join(","),
  );
  return [header, ...body].join("\n");
}
