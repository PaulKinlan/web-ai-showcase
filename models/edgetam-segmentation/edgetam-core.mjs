// Pure, browser-free core utilities, backend selection, prompt geometry, 3-mask ambiguity
// ranking, mask metrics, synthetic pan-zoom tracking geometry, curated rights-verified
// preset manifest, and formula-safe exporters for Meta EdgeTAM (onnx-community/EdgeTAM-ONNX)
// paired with Roboflow RF-DETR Nano (onnx-community/rfdetr_nano-ONNX).

export const SLUG = "edgetam-segmentation";
export const UPSTREAM_MODEL = "facebook/EdgeTAM";
export const HF_PORT_MODEL = "yonigozlan/EdgeTAM-hf";
export const ONNX_REPO = "onnx-community/EdgeTAM-ONNX";
export const TASK = "mask-generation";
export const MODALITY = "vision";
export const FAMILY = "edgetam";
export const ARCHITECTURE = "EdgeTamModel";
export const MODEL_TYPE = "edgetam";

export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://huggingface.co/facebook/EdgeTAM";

export const INPUT_SIZE = 1024;
export const NUM_AMBIGUITY_MASKS = 3;
export const AMBIGUITY_LABELS = ["Sub-part", "Object", "Whole"];

// Live-verified decimal MB (?blobs=true) from Wave 8 scout report.
// CRITICAL: NEVER use q8/int8/uint8 on EdgeTAM — int8 silently collapses logits to IoU 0.0057 (0% mask).
export const WEBGPU_DTYPE = "fp16";
export const WEBGPU_DTYPE_LABEL = "fp16 (WebGPU)";
export const WEBGPU_SIZE_MB = 20.59;

export const WASM_DTYPE = Object.freeze({
  vision_encoder: "fp16",
  prompt_encoder_mask_decoder: "fp32",
});
export const WASM_DTYPE_LABEL = "fp16 encoder + fp32 decoder (WASM)";
export const WASM_SIZE_MB = 31.08;
export const FP32_SIZE_MB = 40.9;
export const Q8_BROKEN_SIZE_MB = 14.21;

export const RFDETR_UPSTREAM_MODEL = "roboflow/rf-detr";
export const RFDETR_ONNX_REPO = "onnx-community/rfdetr_nano-ONNX";
export const RFDETR_WASM_DTYPE = "q8";
export const RFDETR_SIZE_MB = 28.83;

export const MIN_IMAGE_EDGE = 1;
export const MAX_IMAGE_EDGE = 16384;

export const DEFAULT_MASK_RGB = Object.freeze([75, 58, 255]);
export const INSTANCE_PALETTE = Object.freeze([
  Object.freeze([75, 58, 255]),
  Object.freeze([16, 152, 118]),
  Object.freeze([220, 92, 34]),
  Object.freeze([182, 46, 134]),
  Object.freeze([24, 128, 206]),
  Object.freeze([196, 136, 14]),
  Object.freeze([124, 68, 224]),
  Object.freeze([38, 158, 72]),
]);

/**
 * Curated, rights-verified sample photos from media/manifest.json (zero unledgered rasters).
 * Every path is repo-relative under media/assets/*.jpg and credited via public/image-credit.js.
 */
export const PRESET_IMAGES = [
  {
    id: "obj-cat",
    label: "Domestic cat",
    category: "Animal",
    repoPath: "media/assets/obj-cat.jpg",
    alt: "Black-and-white domestic cat sitting on a sofa",
    width: 1200,
    height: 1600,
    license: "CC BY-SA 4.0",
    credit: "Smirkybec",
    defaultPoint: { x: 0.5, y: 0.5, label: 1 },
    refinementSteps: [
      {
        title: "Step 1: Single foreground click",
        note: "One click on the cat's torso — check all 3 ambiguity levels.",
        points: [{ x: 0.5, y: 0.5, label: 1 }],
      },
      {
        title: "Step 2: + Second foreground point",
        note: "Add a positive point on the head to lock the full cat silhouette.",
        points: [
          { x: 0.5, y: 0.5, label: 1 },
          { x: 0.48, y: 0.28, label: 1 },
        ],
      },
      {
        title: "Step 3: − Background exclusion point",
        note: "Exclude the surrounding sofa cushion with a negative prompt.",
        points: [
          { x: 0.5, y: 0.5, label: 1 },
          { x: 0.48, y: 0.28, label: 1 },
          { x: 0.14, y: 0.16, label: 0 },
        ],
      },
    ],
  },
  {
    id: "dog-outdoor",
    label: "Dog on grass",
    category: "Animal",
    repoPath: "media/assets/dog-outdoor.jpg",
    alt: "Dog standing on grass in front of a wire fence",
    width: 1275,
    height: 978,
    license: "CC BY 4.0",
    credit: "Tudor Washington Collins",
    defaultPoint: { x: 0.5, y: 0.56, label: 1 },
    refinementSteps: [
      {
        title: "Step 1: Single foreground click",
        note: "One click on the dog's torso.",
        points: [{ x: 0.5, y: 0.56, label: 1 }],
      },
      {
        title: "Step 2: + Head foreground point",
        note: "Add a positive click on the dog's head.",
        points: [
          { x: 0.5, y: 0.56, label: 1 },
          { x: 0.36, y: 0.32, label: 1 },
        ],
      },
      {
        title: "Step 3: − Grass background point",
        note: "Carve out the lawn and fence background.",
        points: [
          { x: 0.5, y: 0.56, label: 1 },
          { x: 0.36, y: 0.32, label: 1 },
          { x: 0.12, y: 0.22, label: 0 },
        ],
      },
    ],
  },
  {
    id: "bicycle-object",
    label: "Mountain bike",
    category: "Object",
    repoPath: "media/assets/bicycle-object.jpg",
    alt: "Mountain bike leaning against a plain wall",
    width: 1600,
    height: 1200,
    license: "Public domain",
    credit: "Ingolfson",
    defaultPoint: { x: 0.5, y: 0.54, label: 1 },
    refinementSteps: [
      {
        title: "Step 1: Single frame click",
        note: "One click on the bicycle frame.",
        points: [{ x: 0.5, y: 0.54, label: 1 }],
      },
      {
        title: "Step 2: + Front wheel foreground point",
        note: "Include the front wheel & tire.",
        points: [
          { x: 0.5, y: 0.54, label: 1 },
          { x: 0.26, y: 0.68, label: 1 },
        ],
      },
      {
        title: "Step 3: − Wall background point",
        note: "Exclude the wall behind the bike.",
        points: [
          { x: 0.5, y: 0.54, label: 1 },
          { x: 0.26, y: 0.68, label: 1 },
          { x: 0.12, y: 0.18, label: 0 },
        ],
      },
    ],
  },
  {
    id: "food-pizza",
    label: "Pizza on plate",
    category: "Food",
    repoPath: "media/assets/food-pizza.jpg",
    alt: "Pizza on a round plate with a fork",
    width: 1280,
    height: 960,
    license: "CC BY-SA 4.0",
    credit: "JIP",
    defaultPoint: { x: 0.52, y: 0.5, label: 1 },
    refinementSteps: [
      {
        title: "Step 1: Center pizza click",
        note: "One click on the center of the pizza.",
        points: [{ x: 0.52, y: 0.5, label: 1 }],
      },
      {
        title: "Step 2: + Crust foreground point",
        note: "Add a positive point near the outer crust.",
        points: [
          { x: 0.52, y: 0.5, label: 1 },
          { x: 0.34, y: 0.44, label: 1 },
        ],
      },
      {
        title: "Step 3: − Tablecloth background point",
        note: "Exclude the surrounding table surface.",
        points: [
          { x: 0.52, y: 0.5, label: 1 },
          { x: 0.34, y: 0.44, label: 1 },
          { x: 0.08, y: 0.12, label: 0 },
        ],
      },
    ],
  },
  {
    id: "fruit-still-life",
    label: "Fruit still life",
    category: "Object",
    repoPath: "media/assets/fruit-still-life.jpg",
    alt: "Arrangement of fresh fruit on a wooden table",
    width: 1600,
    height: 1054,
    license: "Public domain",
    credit: "Public domain",
    defaultPoint: { x: 0.5, y: 0.56, label: 1 },
    refinementSteps: [
      {
        title: "Step 1: Single fruit click",
        note: "Isolate a single piece of fruit or cluster.",
        points: [{ x: 0.5, y: 0.56, label: 1 }],
      },
      {
        title: "Step 2: + Adjacent fruit foreground point",
        note: "Expand the mask across the main cluster.",
        points: [
          { x: 0.5, y: 0.56, label: 1 },
          { x: 0.36, y: 0.62, label: 1 },
        ],
      },
      {
        title: "Step 3: − Backdrop exclusion point",
        note: "Remove background shadow from the mask.",
        points: [
          { x: 0.5, y: 0.56, label: 1 },
          { x: 0.36, y: 0.62, label: 1 },
          { x: 0.1, y: 0.14, label: 0 },
        ],
      },
    ],
  },
  {
    id: "fashion-sneaker",
    label: "Running sneaker",
    category: "Product",
    repoPath: "media/assets/fashion-sneaker.jpg",
    alt: "Close-up product photo of a sneaker",
    width: 960,
    height: 595,
    license: "CC0 1.0",
    credit: "CC0",
    defaultPoint: { x: 0.52, y: 0.54, label: 1 },
    refinementSteps: [
      {
        title: "Step 1: Upper shoe click",
        note: "Click the sneaker body for instant product cutout.",
        points: [{ x: 0.52, y: 0.54, label: 1 }],
      },
      {
        title: "Step 2: + Toe box foreground point",
        note: "Ensure the front toe box and sole are fully included.",
        points: [
          { x: 0.52, y: 0.54, label: 1 },
          { x: 0.72, y: 0.6, label: 1 },
        ],
      },
      {
        title: "Step 3: − Studio backdrop point",
        note: "Keep the background clean and crisp.",
        points: [
          { x: 0.52, y: 0.54, label: 1 },
          { x: 0.72, y: 0.6, label: 1 },
          { x: 0.1, y: 0.15, label: 0 },
        ],
      },
    ],
  },
  {
    id: "people-yoga",
    label: "Sunset yoga pose",
    category: "Scene",
    repoPath: "media/assets/people-yoga.jpg",
    alt: "A person holding a yoga pose against a sunset sky",
    width: 1600,
    height: 1067,
    license: "CC BY 2.0",
    credit: "Zach Dischner",
    defaultPoint: { x: 0.5, y: 0.52, label: 1 },
    refinementSteps: [
      {
        title: "Step 1: Person click",
        note: "Click the person in the scene.",
        points: [{ x: 0.5, y: 0.52, label: 1 }],
      },
      {
        title: "Step 2: + Upper body point",
        note: "Refine full-body silhouette.",
        points: [
          { x: 0.5, y: 0.52, label: 1 },
          { x: 0.5, y: 0.36, label: 1 },
        ],
      },
      {
        title: "Step 3: − Sunset sky point",
        note: "Exclude surrounding sunset sky.",
        points: [
          { x: 0.5, y: 0.52, label: 1 },
          { x: 0.5, y: 0.36, label: 1 },
          { x: 0.1, y: 0.16, label: 0 },
        ],
      },
    ],
  },
  {
    id: "city-street",
    label: "Évora street",
    category: "Scene",
    repoPath: "media/assets/city-street.jpg",
    alt: "Narrow medieval pedestrian street scene in Évora, Portugal",
    width: 1063,
    height: 1600,
    license: "CC BY 2.0",
    credit: "Ken & Nyetta",
    defaultPoint: { x: 0.48, y: 0.64, label: 1 },
    refinementSteps: [
      {
        title: "Step 1: Street object click",
        note: "Click a vehicle or pedestrian on the street.",
        points: [{ x: 0.48, y: 0.64, label: 1 }],
      },
      {
        title: "Step 2: + Secondary foreground point",
        note: "Include the upper portion of the target.",
        points: [
          { x: 0.48, y: 0.64, label: 1 },
          { x: 0.48, y: 0.52, label: 1 },
        ],
      },
      {
        title: "Step 3: − Building background point",
        note: "Separate subject from urban architecture.",
        points: [
          { x: 0.48, y: 0.64, label: 1 },
          { x: 0.48, y: 0.52, label: 1 },
          { x: 0.14, y: 0.18, label: 0 },
        ],
      },
    ],
  },
];

// ── Backend / Dtype Selection (NEVER q8/int8!) ───────────────────────────────

/**
 * Choose execution backend and live-verified dtype for Meta EdgeTAM.
 * - WebGPU: dtype "fp16" (20.59 MB, ~282 ms encode, IoU 0.8911)
 * - CPU WASM: dtype { vision_encoder: "fp16", prompt_encoder_mask_decoder: "fp32" }
 *             (31.08 MB, ~962 ms encode, ~145 ms decode, IoU 0.9316)
 * - NEVER selects q8/int8/uint8 (proven degenerate: IoU 0.0057 / 0% mask).
 */
export function selectBackendConfig(first = {}, second = undefined) {
  let hasWebGPU = false;
  let preferredBackend = "auto";

  if (typeof first === "boolean") {
    hasWebGPU = first;
    preferredBackend = String(second || "auto").toLowerCase();
  } else if (first && typeof first === "object") {
    hasWebGPU = Boolean(first.hasWebGPU);
    preferredBackend = String(first.preferredBackend || "auto").toLowerCase();
  }

  if (preferredBackend === "wasm") {
    return {
      device: "wasm",
      dtype: { ...WASM_DTYPE },
      dtypeLabel: WASM_DTYPE_LABEL,
      sizeMB: WASM_SIZE_MB,
      unsupported: false,
      reason: "wasm-requested",
    };
  }

  if (preferredBackend === "webgpu") {
    if (!hasWebGPU) {
      return {
        device: "webgpu",
        dtype: WEBGPU_DTYPE,
        dtypeLabel: WEBGPU_DTYPE_LABEL,
        sizeMB: WEBGPU_SIZE_MB,
        unsupported: true,
        reason: "webgpu-unavailable",
      };
    }
    return {
      device: "webgpu",
      dtype: WEBGPU_DTYPE,
      dtypeLabel: WEBGPU_DTYPE_LABEL,
      sizeMB: WEBGPU_SIZE_MB,
      unsupported: false,
      reason: "webgpu-requested",
    };
  }

  // Auto: WebGPU fp16 when adapter exists, universal CPU WASM fp16+fp32 otherwise.
  if (hasWebGPU) {
    return {
      device: "webgpu",
      dtype: WEBGPU_DTYPE,
      dtypeLabel: WEBGPU_DTYPE_LABEL,
      sizeMB: WEBGPU_SIZE_MB,
      unsupported: false,
      reason: "auto-webgpu",
    };
  }
  return {
    device: "wasm",
    dtype: { ...WASM_DTYPE },
    dtypeLabel: WASM_DTYPE_LABEL,
    sizeMB: WASM_SIZE_MB,
    unsupported: false,
    reason: "auto-wasm-fallback",
  };
}

// ── Geometry & Prompt Clamping ───────────────────────────────────────────────

export function clamp01(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(1, n));
}

export function normalizePointPrompt(pt) {
  if (!pt || typeof pt !== "object") return null;
  const x = Number(pt.x);
  const y = Number(pt.y);
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return {
    x: clamp01(x),
    y: clamp01(y),
    label: Number(pt.label) === 0 ? 0 : 1,
  };
}

export function normalizePointPrompts(points) {
  if (!Array.isArray(points)) return [];
  const out = [];
  for (const pt of points) {
    const clean = normalizePointPrompt(pt);
    if (clean) out.push(clean);
  }
  return out;
}

/**
 * Clamp and order a normalized [x1, y1, x2, y2] box prompt.
 * Returns null if the box is invalid or smaller than minSpan on either axis.
 */
export function normalizeBoxPrompt(box, { minSpan = 0.01 } = {}) {
  if (!box) return null;
  let x1, y1, x2, y2;
  if (Array.isArray(box) && box.length === 4) {
    [x1, y1, x2, y2] = box.map(Number);
  } else if (typeof box === "object") {
    x1 = Number(box.xmin ?? box.x1);
    y1 = Number(box.ymin ?? box.y1);
    x2 = Number(box.xmax ?? box.x2);
    y2 = Number(box.ymax ?? box.y2);
  } else {
    return null;
  }
  if (![x1, y1, x2, y2].every(Number.isFinite)) return null;
  const loX = clamp01(Math.min(x1, x2));
  const loY = clamp01(Math.min(y1, y2));
  const hiX = clamp01(Math.max(x1, x2));
  const hiY = clamp01(Math.max(y1, y2));
  if (hiX - loX < minSpan || hiY - loY < minSpan) return null;
  return [loX, loY, hiX, hiY];
}

/** Convert pixel-space detection box `{ xmin, ymin, xmax, ymax }` to normalized `[x1, y1, x2, y2]`. */
export function pixelBoxToNormalized(box, imageWidth, imageHeight, { minSpan = 0.01 } = {}) {
  const w = Number(imageWidth);
  const h = Number(imageHeight);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0 || !box) return null;
  return normalizeBoxPrompt(
    [
      Number(box.xmin) / w,
      Number(box.ymin) / h,
      Number(box.xmax) / w,
      Number(box.ymax) / h,
    ],
    { minSpan },
  );
}

// ── 3-Mask Ambiguity Ranking & Mask Metrics ──────────────────────────────────

/**
 * Rank EdgeTAM's 3 candidate masks by predicted IoU while preserving canonical ambiguity labels.
 */
export function rankAmbiguityMasks(scores, areas, width, height) {
  const count = Math.min(
    Array.isArray(scores) || ArrayBuffer.isView(scores) ? scores.length : 0,
    Array.isArray(areas) || ArrayBuffer.isView(areas) ? areas.length : 0,
  );
  const totalPx = Math.max(1, Math.round(Number(width) || 0) * Math.round(Number(height) || 0));
  if (count === 0) {
    return { bestIndex: 0, candidates: [], ranked: [] };
  }

  let bestIndex = 0;
  let bestScore = -Infinity;
  const candidates = [];

  for (let i = 0; i < count; i++) {
    const rawIou = Number(scores[i]);
    const iou = Number.isFinite(rawIou) ? Math.max(0, Math.min(1, rawIou)) : 0;
    const areaPx = Math.max(0, Math.round(Number(areas[i]) || 0));
    const coveragePct = (areaPx / totalPx) * 100;
    if (iou > bestScore) {
      bestScore = iou;
      bestIndex = i;
    }
    candidates.push({
      index: i,
      label: AMBIGUITY_LABELS[i] || `Mask ${i + 1}`,
      iou,
      areaPx,
      coveragePct,
      isBest: false,
    });
  }

  // Assign semantic scale labels by ascending area when 3 masks are present
  if (candidates.length === 3) {
    const byArea = [...candidates].sort((a, b) => a.areaPx - b.areaPx);
    byArea[0].scaleLabel = "Sub-part";
    byArea[1].scaleLabel = "Object";
    byArea[2].scaleLabel = "Whole";
  } else {
    for (const c of candidates) c.scaleLabel = c.label;
  }

  candidates[bestIndex].isBest = true;
  const ranked = [...candidates].sort((a, b) => b.iou - a.iou || a.index - b.index);
  return { bestIndex, candidates, ranked };
}

/**
 * Compute pixel area, foreground coverage %, tight bounding box (pixel & normalized),
 * centroid, perimeter pixel count, and isoperimetric compactness for a binary mask plane.
 */
export function computeMaskMetrics(plane, width, height) {
  const w = Math.max(0, Math.round(Number(width) || 0));
  const h = Math.max(0, Math.round(Number(height) || 0));
  const totalPx = w * h;
  if (!plane || totalPx === 0 || plane.length < totalPx) {
    return {
      width: w,
      height: h,
      totalPx,
      areaPx: 0,
      coveragePct: 0,
      perimeterPx: 0,
      compactness: 0,
      centroid: null,
      bboxPx: null,
      bboxNorm: null,
    };
  }

  let areaPx = 0;
  let perimeterPx = 0;
  let sumX = 0;
  let sumY = 0;
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const i = rowOff + x;
      if (!plane[i]) continue;
      areaPx += 1;
      sumX += x;
      sumY += y;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;

      const isEdge =
        x === 0 ||
        y === 0 ||
        x === w - 1 ||
        y === h - 1 ||
        !plane[i - 1] ||
        !plane[i + 1] ||
        !plane[i - w] ||
        !plane[i + w];
      if (isEdge) perimeterPx += 1;
    }
  }

  if (areaPx === 0) {
    return {
      width: w,
      height: h,
      totalPx,
      areaPx: 0,
      coveragePct: 0,
      perimeterPx: 0,
      compactness: 0,
      centroid: null,
      bboxPx: null,
      bboxNorm: null,
    };
  }

  const cx = (sumX / areaPx + 0.5) / w;
  const cy = (sumY / areaPx + 0.5) / h;
  const bboxPx = {
    x1: minX,
    y1: minY,
    x2: maxX + 1,
    y2: maxY + 1,
    w: maxX - minX + 1,
    h: maxY - minY + 1,
  };
  const bboxNorm = [
    clamp01(minX / w),
    clamp01(minY / h),
    clamp01((maxX + 1) / w),
    clamp01((maxY + 1) / h),
  ];
  const rawCompact = perimeterPx > 0 ? (4 * Math.PI * areaPx) / (perimeterPx * perimeterPx) : 0;
  const compactness = Math.max(0, Math.min(1, rawCompact));

  return {
    width: w,
    height: h,
    totalPx,
    areaPx,
    coveragePct: (areaPx / totalPx) * 100,
    perimeterPx,
    compactness,
    centroid: { x: clamp01(cx), y: clamp01(cy) },
    bboxPx,
    bboxNorm,
  };
}

/** Exact binary Intersection-over-Union between two binary mask planes of equal length. */
export function computeMaskIoU(planeA, planeB) {
  if (!planeA || !planeB || planeA.length !== planeB.length || planeA.length === 0) {
    return 0;
  }
  let inter = 0;
  let union = 0;
  for (let i = 0; i < planeA.length; i++) {
    const a = planeA[i] ? 1 : 0;
    const b = planeB[i] ? 1 : 0;
    if (a && b) inter += 1;
    if (a || b) union += 1;
  }
  return union === 0 ? 0 : inter / union;
}

// ── Synthetic Camera Pan-Zoom Sequence & Prompt Propagation (Wild Route) ─────

export const MOTION_PRESETS = Object.freeze([
  {
    id: "pan-right",
    label: "Camera Pan Left → Right",
    panX: 0.16,
    panY: 0.0,
    zoomStart: 0.82,
    zoomEnd: 0.82,
    description: "Smooth horizontal camera pan across the scene at constant framing.",
  },
  {
    id: "dolly-in",
    label: "Dolly Zoom-In",
    panX: 0.04,
    panY: 0.02,
    zoomStart: 0.96,
    zoomEnd: 0.72,
    description: "Progressive camera push-in shrinking the field of view onto the subject.",
  },
  {
    id: "diagonal-orbit",
    label: "Diagonal Pan & Slight Zoom",
    panX: 0.12,
    panY: 0.1,
    zoomStart: 0.86,
    zoomEnd: 0.76,
    description: "Combined diagonal drift and zoom simulating handheld mobile motion.",
  },
  {
    id: "pan-left",
    label: "Camera Pan Right → Left",
    panX: -0.16,
    panY: 0.0,
    zoomStart: 0.82,
    zoomEnd: 0.82,
    description: "Reverse horizontal pan verifying bidirectional centroid lock.",
  },
]);

/**
 * Generate N smooth normalized crop rectangles [{ frameIndex, x, y, w, h, label }]
 * over the source image for the synthetic multi-frame object tracker.
 */
export function buildPanZoomFrames(
  frameCount = 5,
  { panX = 0.14, panY = 0.0, zoomStart = 0.84, zoomEnd = 0.84 } = {},
) {
  const n = Math.max(2, Math.min(10, Math.round(Number(frameCount) || 5)));
  const frames = [];
  for (let i = 0; i < n; i++) {
    const t = n === 1 ? 0 : i / (n - 1);
    const scale = Math.max(0.55, Math.min(1, zoomStart + (zoomEnd - zoomStart) * t));
    const maxOffset = Math.max(0, 1 - scale);
    const baseCx = 0.5 - panX * 0.5 + panX * t;
    const baseCy = 0.5 - panY * 0.5 + panY * t;
    const x = Math.max(0, Math.min(maxOffset, baseCx - scale * 0.5));
    const y = Math.max(0, Math.min(maxOffset, baseCy - scale * 0.5));
    frames.push({
      frameIndex: i,
      label: `Frame ${i + 1}`,
      x,
      y,
      w: scale,
      h: scale,
    });
  }
  return frames;
}

/**
 * Project a previous frame's mask centroid + tight bounding box through the camera crop
 * transform into the next frame's normalized coordinate space so EdgeTAM tracks the object.
 */
export function propagateTrackingPrompt(prevMetrics, prevCrop, nextCrop, { padRatio = 0.08 } = {}) {
  if (!prevMetrics?.centroid || !prevMetrics?.bboxNorm || !prevCrop || !nextCrop) {
    return null;
  }

  const mapPoint = (nx, ny) => {
    const worldX = prevCrop.x + nx * prevCrop.w;
    const worldY = prevCrop.y + ny * prevCrop.h;
    const nextX = (worldX - nextCrop.x) / Math.max(1e-6, nextCrop.w);
    const nextY = (worldY - nextCrop.y) / Math.max(1e-6, nextCrop.h);
    return { x: clamp01(nextX), y: clamp01(nextY) };
  };

  const cNext = mapPoint(prevMetrics.centroid.x, prevMetrics.centroid.y);
  const [bx1, by1, bx2, by2] = prevMetrics.bboxNorm;
  const tl = mapPoint(bx1, by1);
  const br = mapPoint(bx2, by2);

  const bw = Math.max(0.04, br.x - tl.x);
  const bh = Math.max(0.04, br.y - tl.y);
  const padX = bw * padRatio;
  const padY = bh * padRatio;

  const box = normalizeBoxPrompt([
    clamp01(tl.x - padX),
    clamp01(tl.y - padY),
    clamp01(br.x + padX),
    clamp01(br.y + padY),
  ]);

  return {
    point: {
      x: Math.max(0.02, Math.min(0.98, cNext.x)),
      y: Math.max(0.02, Math.min(0.98, cNext.y)),
      label: 1,
    },
    box,
  };
}

// ── Image Validation & Transparent-PNG White-Flatten ─────────────────────────

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < MIN_IMAGE_EDGE || h < MIN_IMAGE_EDGE) {
    return {
      ok: false,
      error: `Image has invalid or zero dimensions (${width}×${height}). Upload a non-empty PNG, JPEG, or WebP photo.`,
    };
  }
  if (w > MAX_IMAGE_EDGE || h > MAX_IMAGE_EDGE) {
    return {
      ok: false,
      error: `Image dimensions (${w}×${h}) exceed the ${MAX_IMAGE_EDGE}px browser safety limit.`,
    };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h) };
}

export function computeBoundedDimensions(width, height, maxEdge = 1024) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const cap = Math.max(64, Math.round(Number(maxEdge) || 1024));
  const longest = Math.max(check.width, check.height);
  if (longest <= cap) return { width: check.width, height: check.height, scale: 1 };
  const scale = cap / longest;
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

/**
 * Flatten an RGBA Uint8ClampedArray onto an opaque white background and return a packed
 * 3-channel RGB Uint8ClampedArray (length = width * height * 3).
 * Prevents transparent PNGs from turning black before entering EdgeTAM's vision encoder.
 */
export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const pixelCount = check.width * check.height;
  if (!rgba || rgba.length < pixelCount * 4) {
    throw new Error(`Invalid RGBA buffer length (${rgba?.length ?? 0} < ${pixelCount * 4}).`);
  }
  const rgb = new Uint8ClampedArray(pixelCount * 3);
  for (let i = 0; i < pixelCount; i++) {
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    const a = rgba[i * 4 + 3];
    if (a === 255) {
      rgb[i * 3] = r;
      rgb[i * 3 + 1] = g;
      rgb[i * 3 + 2] = b;
    } else if (a === 0) {
      rgb[i * 3] = 255;
      rgb[i * 3 + 1] = 255;
      rgb[i * 3 + 2] = 255;
    } else {
      const alpha = a / 255;
      const inv = 1 - alpha;
      rgb[i * 3] = Math.round(r * alpha + 255 * inv);
      rgb[i * 3 + 1] = Math.round(g * alpha + 255 * inv);
      rgb[i * 3 + 2] = Math.round(b * alpha + 255 * inv);
    }
  }
  return rgb;
}

// ── Formula-Safe CSV & JSON Exporters ────────────────────────────────────────

const FORMULA_LEAD_RE = /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/;

/**
 * RFC 4180 CSV cell escaping with spreadsheet formula-injection neutralization.
 * Neutralizes any string starting with =, +, -, @ (even after leading spaces/tabs/newlines)
 * or starting with a leading tab/CR/LF.
 */
export function escapeCsvCell(value) {
  let str = value == null ? "" : String(value);
  if (FORMULA_LEAD_RE.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((col) => escapeCsvCell(row?.[col])).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      model: SLUG,
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      architecture: ARCHITECTURE,
      task: TASK,
      license: LICENSE_NAME,
      licenseUrl: LICENSE_URL,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}
