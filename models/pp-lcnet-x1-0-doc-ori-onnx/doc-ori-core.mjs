// Pure ESM core for PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx (Document Orientation Classification).
//
// Zero top-level DOM access so Node 22 unit tests import every math, preprocessing,
// perturbation, PKZIP, and OWASP-safe export helper directly.
// Zero raw hex color literals anywhere (Canvas 2D uses rgb(...) palette strings only).

// ── Verified Model & Multi-Model Contract Constants (HF API ?blobs=true) ──────

export const SLUG = "pp-lcnet-x1-0-doc-ori-onnx";
export const MODEL_ID = "PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx";
export const REVISION_SHA = "7330ab7039123e46af2dc03154b9969aa412c61d";
export const TASK = "image-to-text";
export const MODALITY = "vision";
export const FAMILY = "pp-lcnet-x1-0-doc-ori";
export const LICENSE = "apache-2.0";
export const RUNTIME = "onnxruntime-web";
export const ORT_VERSION = "1.21.0";
export const DEVICE = "wasm";
export const DTYPE = "fp32";

export const ONNX_FILE = "inference.onnx";
export const YML_FILE = "inference.yml";
export const ONNX_BYTES = 6788069; // 6.79 MB decimal (LFS sha256 af9a0a4f...2d9c92)
export const YML_BYTES = 766;
export const TOTAL_BYTES = ONNX_BYTES + YML_BYTES; // 6,788,835 B
export const MODEL_SIZE_MB = 6.8; // decimal MB = 6,788,835 / 1e6 rounded to 1 decimal

export const ONNX_URL = `https://huggingface.co/${MODEL_ID}/resolve/main/${ONNX_FILE}`;
export const YML_URL = `https://huggingface.co/${MODEL_ID}/resolve/main/${YML_FILE}`;

export const INPUT_NAME = "x";
export const OUTPUT_NAME = "fetch_name_0";
export const RESIZE_SHORT = 256;
export const CROP_SIZE = 224;
export const IMAGENET_MEAN = Object.freeze([0.485, 0.456, 0.406]);
export const IMAGENET_STD = Object.freeze([0.229, 0.224, 0.225]);
export const ORIENTATION_ANGLES = Object.freeze([0, 90, 180, 270]);

// Stage 2 reused built model on multi-model/
export const PP_OCRV5_MODEL_ID = "PaddlePaddle/PP-OCRv5_mobile_det_onnx";
export const PP_OCRV5_REC_MODEL_ID = "PaddlePaddle/PP-OCRv5_mobile_rec_onnx";
export const PP_OCRV5_SIZE_MB = 21.5;
export const PP_OCRV5_DTYPE = "fp32";
export const COMBINED_MULTI_SIZE_MB = Number((MODEL_SIZE_MB + PP_OCRV5_SIZE_MB).toFixed(1)); // 28.3 MB

export const DOC_WIDTH = 840;
export const DOC_HEIGHT = 640;
export const MAX_UPLOAD_BYTES = 18 * 1024 * 1024;
export const MAX_UPLOAD_SIDE = 2048;

// ── Zero-Person Procedural Document & Receipt Presets ─────────────────────────

export const DOCUMENT_PRESETS = Object.freeze([
  Object.freeze({
    id: "freight-invoice-90",
    label: "90° Freight Invoice",
    shortLabel: "Invoice (90°)",
    initialRotation: 90,
    category: "90° CW · Commercial Table",
    description: "Sideways (90° CW) itemized maritime freight invoice with SKUs, dates, and billing summary.",
    expectedKeywords: Object.freeze(["INVOICE", "FREIGHT", "HARBOR", "TOTAL", "2026"]),
  }),
  Object.freeze({
    id: "thermal-receipt-180",
    label: "180° Transit Receipt",
    shortLabel: "Receipt (180°)",
    initialRotation: 180,
    category: "180° Inverted · Thermal Slip",
    description: "Upside-down (180°) rail and cafe receipt with line items, tax subtotal, and settlement code.",
    expectedKeywords: Object.freeze(["RECEIPT", "STATION", "SUBTOTAL", "TOTAL", "PAID"]),
  }),
  Object.freeze({
    id: "lab-report-270",
    label: "270° Calibration Sheet",
    shortLabel: "Lab Spec (270°)",
    initialRotation: 270,
    category: "270° CW · Lab Certificate",
    description: "Rotated (270° CW) optical bench calibration sheet with tolerance table and sign-off status.",
    expectedKeywords: Object.freeze(["CALIBRATION", "OPTICAL", "SENSOR", "PASS", "2026"]),
  }),
  Object.freeze({
    id: "memo-upright-0",
    label: "0° Operations Memo",
    shortLabel: "Memo (0°)",
    initialRotation: 0,
    category: "0° Upright · Control Scan",
    description: "Already upright (0°) archival operations memo verifying zero-rotation no-op classification.",
    expectedKeywords: Object.freeze(["MEMORANDUM", "OPERATIONS", "ARCHIVE", "LOCAL", "APPROVED"]),
  }),
  Object.freeze({
    id: "customs-manifest-90",
    label: "90° Bilingual Manifest",
    shortLabel: "Manifest (90°)",
    initialRotation: 90,
    category: "90° CW · EN + 中文",
    description: "Sideways (90° CW) bilingual English and Chinese container packing manifest for deskew + OCR.",
    expectedKeywords: Object.freeze(["CUSTOMS", "MANIFEST", "PORT", "WEIGHT", "TOTAL"]),
  }),
  Object.freeze({
    id: "pharmacy-ledger-180",
    label: "180° Inventory Ledger",
    shortLabel: "Ledger (180°)",
    initialRotation: 180,
    category: "180° Inverted · Supply Audit",
    description: "Upside-down (180°) warehouse supply audit ledger for multi-page batch queue straightening.",
    expectedKeywords: Object.freeze(["INVENTORY", "LEDGER", "BATCH", "STOCK", "VERIFIED"]),
  }),
]);

export function getDocumentPreset(id) {
  return DOCUMENT_PRESETS.find((p) => p.id === id) || DOCUMENT_PRESETS[0];
}

// ── Basics Crop & Aspect-Ratio Ablation Policies ──────────────────────────────

export const CROP_ABLATION_POLICIES = Object.freeze([
  Object.freeze({
    id: "official-center-256",
    label: "Official Center Crop (256 → 224)",
    resizeShort: 256,
    cropSize: 224,
    cropMode: "center",
    stretchToSquare: false,
    note: "Exact PaddleX inference.yml PreProcess: resize_short=256 then 224×224 center crop.",
  }),
  Object.freeze({
    id: "top-left-corner-256",
    label: "Top-Left Corner Crop (256 → 224)",
    resizeShort: 256,
    cropSize: 224,
    cropMode: "top-left",
    stretchToSquare: false,
    note: "Shifts 224×224 window to top-left corner, testing margin/header sensitivity.",
  }),
  Object.freeze({
    id: "tight-inner-384",
    label: "Tight Inner Zoom (384 → 224)",
    resizeShort: 384,
    cropSize: 224,
    cropMode: "center",
    stretchToSquare: false,
    note: "Scales short side to 384 px before 224×224 center crop, removing outer headers.",
  }),
  Object.freeze({
    id: "stretch-square-224",
    label: "Aspect Stretch (224 × 224 Direct)",
    resizeShort: 224,
    cropSize: 224,
    cropMode: "center",
    stretchToSquare: true,
    note: "Ignores aspect ratio and squashes full page directly to 224×224 before BGR norm.",
  }),
]);

// ── Wild 5-Perturbation Stress Suite Definitions ──────────────────────────────

export const WILD_PERTURBATIONS = Object.freeze([
  Object.freeze({
    id: "heavy-crop",
    label: "Heavy Crop (52% Center Window)",
    shortLabel: "Heavy Crop",
    description: "Retains only the inner 52% of the scan, discarding outer headers, page borders, and footers.",
  }),
  Object.freeze({
    id: "gaussian-blur",
    label: "Gaussian Blur (Out-of-Focus Scan)",
    shortLabel: "Gaussian Blur",
    description: "Two-pass separable blur simulating defocused mobile document capture softening glyph ascenders.",
  }),
  Object.freeze({
    id: "low-contrast",
    label: "Low-Contrast Faded Scan",
    shortLabel: "Low Contrast",
    description: "Compresses ink dynamic range toward washed-out paper gray (faded thermal receipt / low toner).",
  }),
  Object.freeze({
    id: "border-noise",
    label: "Scanner Border & Speckle Noise",
    shortLabel: "Border Noise",
    description: "Adds dark flatbed cover bands along scan edges plus deterministic salt-and-pepper scanner dust.",
  }),
  Object.freeze({
    id: "aspect-stretch",
    label: "Aspect Stretch (1.8× Anisotropic Warp)",
    shortLabel: "Aspect Stretch",
    description: "Stretches one axis 1.8× relative to the other, stressing the 256-short / 224-crop geometry.",
  }),
]);

export function getWildPerturbation(id) {
  return WILD_PERTURBATIONS.find((p) => p.id === id) || WILD_PERTURBATIONS[0];
}

// ── YAML Label Parsing, Geometry & Preprocessing Math ─────────────────────────

export function parseOrientationLabels(ymlText) {
  const lines = String(ymlText || "").split(/\r?\n/);
  const idx = lines.findIndex((line) => line.trim() === "label_list:");
  if (idx < 0) return [...ORIENTATION_ANGLES];
  const parsed = [];
  for (let i = idx + 1; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (!trimmed.startsWith("- ")) break;
    const raw = trimmed.slice(2).replace(/^['"]|['"]$/g, "");
    const angle = Number(raw);
    if (Number.isFinite(angle)) parsed.push(angle);
  }
  return parsed.length === 4 ? parsed : [...ORIENTATION_ANGLES];
}

export function normalizeRotationAngle(deg) {
  const n = Number(deg);
  if (!Number.isFinite(n)) return 0;
  const snapped = Math.round(n / 90) * 90;
  return ((snapped % 360) + 360) % 360;
}

export function computeDeskewCorrectionCW(predictedAngle) {
  const norm = normalizeRotationAngle(predictedAngle);
  return (360 - norm) % 360;
}

export function describeDeskewAction(predictedAngle) {
  const norm = normalizeRotationAngle(predictedAngle);
  if (norm === 0) return "Already upright (0° — no rotation needed)";
  if (norm === 90) return "Rotated 90° CW → apply +270° CW (−90° CCW)";
  if (norm === 180) return "Inverted 180° → apply 180° flip";
  return "Rotated 270° CW → apply +90° CW";
}

export function rotatedDimensions(width, height, angleCW) {
  const norm = normalizeRotationAngle(angleCW);
  if (norm === 90 || norm === 270) {
    return { width: height, height: width };
  }
  return { width, height };
}

export function validateImageDimensions(width, height) {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    throw new Error(`Invalid image dimensions (${width}×${height}).`);
  }
  return { width: Math.round(width), height: Math.round(height) };
}

export function computeResizeAndCropPlan(
  srcWidth,
  srcHeight,
  { resizeShort = RESIZE_SHORT, cropSize = CROP_SIZE, cropMode = "center", stretchToSquare = false } = {},
) {
  const { width: sw, height: sh } = validateImageDimensions(srcWidth, srcHeight);
  const targetCrop = Math.max(32, Math.round(cropSize));
  if (stretchToSquare) {
    return {
      srcWidth: sw,
      srcHeight: sh,
      resizedWidth: targetCrop,
      resizedHeight: targetCrop,
      cropX: 0,
      cropY: 0,
      cropSize: targetCrop,
      cropMode: "stretch",
      stretchToSquare: true,
    };
  }
  const shortTarget = Math.max(targetCrop, Math.round(resizeShort));
  const scale = shortTarget / Math.max(1, Math.min(sw, sh));
  const rw = Math.max(targetCrop, Math.round(sw * scale));
  const rh = Math.max(targetCrop, Math.round(sh * scale));

  let cropX = Math.floor((rw - targetCrop) / 2);
  let cropY = Math.floor((rh - targetCrop) / 2);
  if (cropMode === "top-left") {
    cropX = 0;
    cropY = 0;
  } else if (cropMode === "bottom-right") {
    cropX = Math.max(0, rw - targetCrop);
    cropY = Math.max(0, rh - targetCrop);
  }
  return {
    srcWidth: sw,
    srcHeight: sh,
    resizedWidth: rw,
    resizedHeight: rh,
    cropX,
    cropY,
    cropSize: targetCrop,
    cropMode,
    stretchToSquare: false,
  };
}

export function rgbaToBgrImageNetCHW(rgba, width = CROP_SIZE, height = CROP_SIZE) {
  const n = width * height;
  if (!rgba || rgba.length < n * 4) {
    throw new Error(`Expected RGBA buffer of at least ${n * 4} bytes, got ${rgba?.length ?? 0}.`);
  }
  const out = new Float32Array(3 * n);
  const m0 = IMAGENET_MEAN[0];
  const m1 = IMAGENET_MEAN[1];
  const m2 = IMAGENET_MEAN[2];
  const s0 = IMAGENET_STD[0];
  const s1 = IMAGENET_STD[1];
  const s2 = IMAGENET_STD[2];
  for (let i = 0; i < n; i++) {
    const p = i * 4;
    // Exact PaddleX cv2 BGR channel order matching PP-LCNet_x1_0_doc_ori_onnx/inference.yml
    out[i] = (rgba[p + 2] / 255 - m0) / s0;
    out[n + i] = (rgba[p + 1] / 255 - m1) / s1;
    out[2 * n + i] = (rgba[p] / 255 - m2) / s2;
  }
  return out;
}

export function countNonFinite(values) {
  if (!values || typeof values.length !== "number") return 0;
  let bad = 0;
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) bad += 1;
  }
  return bad;
}

export function analyzeOrientationScores(rawValues, labelAngles = ORIENTATION_ANGLES) {
  const vals = Array.from(rawValues || [], (v) => Number(v));
  const nanCount = countNonFinite(vals);
  const labels = Array.isArray(labelAngles) && labelAngles.length === 4 ? [...labelAngles] : [...ORIENTATION_ANGLES];

  if (nanCount > 0 || vals.length < 4) {
    return {
      probs: [0, 0, 0, 0],
      scores: labels.map((angle) => ({ angle, probability: 0, probPct: 0 })),
      predictedAngle: 0,
      correctionCW: 0,
      confidence: 0,
      secondBestAngle: 90,
      secondBestConfidence: 0,
      margin: 0,
      entropyNorm: 1,
      alreadyNormalized: false,
      nanCount: nanCount || 4,
    };
  }

  const slice4 = vals.slice(0, 4);
  const allNonNeg = slice4.every((v) => v >= -1e-4 && v <= 1.0001);
  const sum = slice4.reduce((a, b) => a + b, 0);

  let probs;
  let alreadyNormalized = false;
  if (allNonNeg && Math.abs(sum - 1) < 0.02) {
    const clamped = slice4.map((v) => Math.max(0, v));
    const normSum = clamped.reduce((a, b) => a + b, 0) || 1;
    probs = clamped.map((v) => v / normSum);
    alreadyNormalized = true;
  } else {
    const maxVal = Math.max(...slice4);
    const exps = slice4.map((v) => Math.exp(v - maxVal));
    const denom = exps.reduce((a, b) => a + b, 0) || 1;
    probs = exps.map((v) => v / denom);
  }

  const rankedIndices = [0, 1, 2, 3].sort((a, b) => probs[b] - probs[a]);
  const bestIdx = rankedIndices[0];
  const secondIdx = rankedIndices[1];

  const predictedAngle = normalizeRotationAngle(labels[bestIdx]);
  const correctionCW = computeDeskewCorrectionCW(predictedAngle);
  const confidence = Number(probs[bestIdx].toFixed(5));
  const secondBestAngle = normalizeRotationAngle(labels[secondIdx]);
  const secondBestConfidence = Number(probs[secondIdx].toFixed(5));
  const margin = Number(Math.max(0, probs[bestIdx] - probs[secondIdx]).toFixed(5));

  let entropy = 0;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i] > 1e-12) entropy -= probs[i] * Math.log(probs[i]);
  }
  const entropyNorm = Number((entropy / Math.log(4)).toFixed(5));

  const scores = labels.map((angle, idx) => ({
    angle: normalizeRotationAngle(angle),
    probability: Number(probs[idx].toFixed(5)),
    probPct: Number((probs[idx] * 100).toFixed(2)),
  }));

  return {
    probs,
    scores,
    predictedAngle,
    correctionCW,
    confidence,
    secondBestAngle,
    secondBestConfidence,
    margin,
    entropyNorm,
    alreadyNormalized,
    nanCount: 0,
  };
}

// ── Pure Pixel Perturbations (Wild 5-Perturbation Stress Suite) ───────────────

function clampByte(v) {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

function boxBlurPass(src, dst, width, height, radius, horizontal) {
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0;
      let g = 0;
      let b = 0;
      let count = 0;
      for (let k = -radius; k <= radius; k++) {
        const sx = horizontal ? Math.min(width - 1, Math.max(0, x + k)) : x;
        const sy = horizontal ? y : Math.min(height - 1, Math.max(0, y + k));
        const p = (sy * width + sx) * 4;
        r += src[p];
        g += src[p + 1];
        b += src[p + 2];
        count += 1;
      }
      const q = (y * width + x) * 4;
      dst[q] = clampByte(r / count);
      dst[q + 1] = clampByte(g / count);
      dst[q + 2] = clampByte(b / count);
      dst[q + 3] = 255;
    }
  }
}

export function applyPerturbationToRgba(srcRgba, width, height, perturbationId) {
  validateImageDimensions(width, height);
  const out = new Uint8ClampedArray(srcRgba);

  if (perturbationId === "low-contrast") {
    // Wash out dynamic range toward faded paper tone (~212) while keeping faint glyph contrast
    for (let i = 0; i < out.length; i += 4) {
      out[i] = clampByte(208 + (out[i] - 208) * 0.24);
      out[i + 1] = clampByte(206 + (out[i + 1] - 206) * 0.24);
      out[i + 2] = clampByte(200 + (out[i + 2] - 200) * 0.24);
      out[i + 3] = 255;
    }
    return { rgba: out, width, height };
  }

  if (perturbationId === "gaussian-blur") {
    const tmp = new Uint8ClampedArray(out.length);
    const radius = Math.max(2, Math.min(4, Math.round(Math.min(width, height) / 140)));
    boxBlurPass(out, tmp, width, height, radius, true);
    boxBlurPass(tmp, out, width, height, radius, false);
    boxBlurPass(out, tmp, width, height, Math.max(1, radius - 1), true);
    boxBlurPass(tmp, out, width, height, Math.max(1, radius - 1), false);
    return { rgba: out, width, height };
  }

  if (perturbationId === "border-noise") {
    const borderX = Math.max(8, Math.round(width * 0.08));
    const borderY = Math.max(8, Math.round(height * 0.08));
    let seed = 0x51a7c3d1;
    const nextRand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 0x100000000;
    };
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const p = (y * width + x) * 4;
        const onBorder = x < borderX || x >= width - borderX || y < borderY || y >= height - borderY;
        const r = nextRand();
        if (onBorder) {
          const shade = clampByte(24 + r * 36);
          out[p] = shade;
          out[p + 1] = shade;
          out[p + 2] = shade;
        } else if (r < 0.032) {
          // Dark scanner dust speckle
          out[p] = 28;
          out[p + 1] = 26;
          out[p + 2] = 24;
        } else if (r > 0.975) {
          // Bright dropout speck
          out[p] = 252;
          out[p + 1] = 251;
          out[p + 2] = 247;
        }
        out[p + 3] = 255;
      }
    }
    return { rgba: out, width, height };
  }

  if (perturbationId === "heavy-crop") {
    const cw = Math.max(32, Math.round(width * 0.52));
    const ch = Math.max(32, Math.round(height * 0.52));
    const ox = Math.floor((width - cw) / 2);
    const oy = Math.floor((height - ch) / 2);
    const cropped = new Uint8ClampedArray(cw * ch * 4);
    for (let y = 0; y < ch; y++) {
      const srcOff = ((oy + y) * width + ox) * 4;
      const dstOff = y * cw * 4;
      cropped.set(out.subarray(srcOff, srcOff + cw * 4), dstOff);
    }
    return { rgba: cropped, width: cw, height: ch };
  }

  if (perturbationId === "aspect-stretch") {
    const newW = Math.max(32, Math.round(width * 1.45));
    const newH = Math.max(32, Math.round(height * 0.8));
    const stretched = new Uint8ClampedArray(newW * newH * 4);
    for (let y = 0; y < newH; y++) {
      const sy = Math.min(height - 1, Math.floor((y / newH) * height));
      for (let x = 0; x < newW; x++) {
        const sx = Math.min(width - 1, Math.floor((x / newW) * width));
        const sp = (sy * width + sx) * 4;
        const dp = (y * newW + x) * 4;
        stretched[dp] = out[sp];
        stretched[dp + 1] = out[sp + 1];
        stretched[dp + 2] = out[sp + 2];
        stretched[dp + 3] = 255;
      }
    }
    return { rgba: stretched, width: newW, height: newH };
  }

  return { rgba: out, width, height };
}

export function evaluatePerturbationResult(baseline, stressed, groundTruthAngle) {
  const truth = normalizeRotationAngle(groundTruthAngle);
  const baseCorrect = normalizeRotationAngle(baseline.predictedAngle) === truth;
  const stressedCorrect = normalizeRotationAngle(stressed.predictedAngle) === truth;
  const flipped = normalizeRotationAngle(stressed.predictedAngle) !== normalizeRotationAngle(baseline.predictedAngle);
  const confidenceDelta = Number(((stressed.confidence - baseline.confidence) * 100).toFixed(2));
  const marginDelta = Number(((stressed.margin - baseline.margin) * 100).toFixed(2));
  return {
    groundTruthAngle: truth,
    baselineAngle: normalizeRotationAngle(baseline.predictedAngle),
    stressedAngle: normalizeRotationAngle(stressed.predictedAngle),
    baseCorrect,
    stressedCorrect,
    flipped,
    confidencePct: Number((stressed.confidence * 100).toFixed(2)),
    confidenceDeltaPct: confidenceDelta,
    marginPct: Number((stressed.margin * 100).toFixed(2)),
    marginDeltaPct: marginDelta,
    nanCount: stressed.nanCount || 0,
    ms: stressed.ms || 0,
  };
}

// ── Batch Queue & Multi-Model OCR Comparison Summaries ────────────────────────

export function classifyBatchDisposition(result, minConfidence = 0.75) {
  if (!result || result.nanCount > 0) {
    return { tier: "review", label: "Needs Review" };
  }
  if (result.confidence < minConfidence) {
    return { tier: "review", label: "Low Confidence" };
  }
  if (result.correctionCW === 0) {
    return { tier: "upright", label: "Already Upright" };
  }
  return { tier: "fixed", label: `Auto-Fixed (+${result.correctionCW}°)` };
}

export function summarizeBatchQueue(items) {
  const list = Array.isArray(items) ? items : [];
  let completed = 0;
  let fixed = 0;
  let upright = 0;
  let review = 0;
  let failed = 0;
  let totalMs = 0;
  let nanTotal = 0;

  for (const item of list) {
    if (item.status === "done") {
      completed += 1;
      totalMs += Number(item.ms || 0);
      nanTotal += Number(item.nanCount || 0);
      if (item.disposition?.tier === "fixed") fixed += 1;
      else if (item.disposition?.tier === "upright") upright += 1;
      else review += 1;
    } else if (item.status === "error") {
      failed += 1;
    }
  }
  return {
    total: list.length,
    completed,
    fixed,
    upright,
    review,
    failed,
    meanMs: completed > 0 ? Math.round(totalMs / completed) : 0,
    nanTotal,
  };
}

export function compareOcrExtractions(rawLines, deskewedLines, expectedKeywords = []) {
  const normalizeLines = (arr) =>
    (Array.isArray(arr) ? arr : [])
      .map((l) => ({
        text: String(l?.text || "").trim(),
        recScore: Number(l?.recScore || 0),
      }))
      .filter((l) => l.text.length > 0);

  const raw = normalizeLines(rawLines);
  const deskewed = normalizeLines(deskewedLines);
  const rawText = raw.map((l) => l.text).join("\n");
  const deskewedText = deskewed.map((l) => l.text).join("\n");
  const rawUpper = rawText.toUpperCase();
  const deskewedUpper = deskewedText.toUpperCase();

  const keywords = (expectedKeywords || []).map((k) => String(k).toUpperCase()).filter(Boolean);
  const rawHits = keywords.filter((k) => rawUpper.includes(k));
  const deskewedHits = keywords.filter((k) => deskewedUpper.includes(k));

  const meanConf = (list) =>
    list.length > 0 ? Number(((list.reduce((s, x) => s + x.recScore, 0) / list.length) * 100).toFixed(1)) : 0;

  return {
    rawLineCount: raw.length,
    deskewedLineCount: deskewed.length,
    lineGain: deskewed.length - raw.length,
    rawCharCount: rawText.replace(/\s+/g, "").length,
    deskewedCharCount: deskewedText.replace(/\s+/g, "").length,
    rawMeanConfPct: meanConf(raw),
    deskewedMeanConfPct: meanConf(deskewed),
    keywordTotal: keywords.length,
    rawKeywordHits: rawHits,
    deskewedKeywordHits: deskewedHits,
    rawRecallPct: keywords.length ? Math.round((rawHits.length / keywords.length) * 100) : 0,
    deskewedRecallPct: keywords.length ? Math.round((deskewedHits.length / keywords.length) * 100) : 0,
  };
}

// ── Procedural Zero-Person Document Renderer (Canvas 2D, Zero Hex) ────────────

const PALETTE = Object.freeze({
  paper: "rgb(252 251 247)",
  tint: "rgb(241 238 231)",
  ink: "rgb(23 22 20)",
  muted: "rgb(84 80 74)",
  ruleStrong: "rgb(42 39 35)",
  ruleSoft: "rgb(184 178 168)",
  accent: "rgb(56 46 214)",
  good: "rgb(21 108 50)",
  warn: "rgb(138 90 0)",
});

function drawHeaderFrame(ctx, w, h, kicker, title, code) {
  ctx.save();
  ctx.fillStyle = PALETTE.paper;
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = PALETTE.ruleSoft;
  ctx.lineWidth = 2;
  ctx.strokeRect(18, 18, w - 36, h - 36);

  ctx.fillStyle = PALETTE.accent;
  ctx.font = "600 14px 'SF Mono', Menlo, monospace";
  ctx.textAlign = "left";
  ctx.fillText(kicker, 42, 54);

  ctx.fillStyle = PALETTE.muted;
  ctx.textAlign = "right";
  ctx.fillText(code, w - 42, 54);
  ctx.textAlign = "left";

  ctx.fillStyle = PALETTE.ink;
  ctx.font = "bold 28px Georgia, serif";
  ctx.fillText(title, 42, 92);

  ctx.strokeStyle = PALETTE.ruleStrong;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(42, 108);
  ctx.lineTo(w - 42, 108);
  ctx.stroke();
  ctx.restore();
}

function drawGridTable(ctx, x, y, colWidths, rowHeights, headers, rows) {
  const totalW = colWidths.reduce((a, b) => a + b, 0);
  const totalH = rowHeights.reduce((a, b) => a + b, 0);

  ctx.save();
  ctx.fillStyle = PALETTE.tint;
  ctx.fillRect(x, y, totalW, rowHeights[0]);
  ctx.strokeStyle = PALETTE.ruleStrong;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x, y, totalW, totalH);

  let cy = y;
  for (let r = 0; r < rowHeights.length - 1; r++) {
    cy += rowHeights[r];
    ctx.beginPath();
    ctx.moveTo(x, cy);
    ctx.lineTo(x + totalW, cy);
    ctx.stroke();
  }
  let cx = x;
  for (let c = 0; c < colWidths.length - 1; c++) {
    cx += colWidths[c];
    ctx.beginPath();
    ctx.moveTo(cx, y);
    ctx.lineTo(cx, y + totalH);
    ctx.stroke();
  }

  ctx.fillStyle = PALETTE.ink;
  ctx.font = "bold 16px 'Avenir Next', 'Segoe UI', sans-serif";
  ctx.textAlign = "left";
  cx = x;
  for (let c = 0; c < headers.length; c++) {
    ctx.fillText(headers[c], cx + 12, y + 26);
    cx += colWidths[c];
  }

  ctx.font = "16px 'Avenir Next', 'Segoe UI', sans-serif";
  cy = y + rowHeights[0];
  for (let r = 0; r < rows.length; r++) {
    cx = x;
    for (let c = 0; c < rows[r].length; c++) {
      ctx.fillText(rows[r][c], cx + 12, cy + 26);
      cx += colWidths[c];
    }
    cy += rowHeights[r + 1] || 40;
  }
  ctx.restore();
}

export function renderUprightDocumentPreset(ctx, presetId, width = DOC_WIDTH, height = DOC_HEIGHT) {
  const preset = getDocumentPreset(presetId);

  if (preset.id === "thermal-receipt-180") {
    drawHeaderFrame(
      ctx,
      width,
      height,
      "NORTHGATE STATION ROASTERY · TERMINAL B",
      "CUSTOMER TRANSIT & CAFE RECEIPT",
      "ORDER #STN-9041",
    );
    ctx.save();
    ctx.fillStyle = PALETTE.ink;
    ctx.font = "600 18px 'Avenir Next', sans-serif";
    ctx.fillText("Date: 2026-11-28 08:42 UTC   Register: LANE-04   Payment: CONTACTLESS", 42, 146);
    ctx.fillStyle = PALETTE.muted;
    ctx.font = "17px 'Avenir Next', sans-serif";
    ctx.fillText("Location: Platform 6 Concourse · Zero-Egress Local Receipt Scan Sample", 42, 176);

    drawGridTable(
      ctx,
      42,
      204,
      [110, 386, 100, 160],
      [40, 42, 42, 42, 42, 42],
      ["QTY", "ITEM DESCRIPTION", "TAX", "AMOUNT"],
      [
        ["2", "Regional Express Day Pass (Zone 1-4)", "0%", "$28.00"],
        ["1", "Single-Origin Pour-Over Coffee 12oz", "8%", "$5.40"],
        ["1", "Cardamom Morning Bun (Bakery)", "8%", "$4.80"],
        ["1", "SUBTOTAL BEFORE TAX", "--", "$38.20"],
        ["--", "TOTAL AMOUNT DUE (USD)", "TAX $0.82", "$39.02"],
      ],
    );

    ctx.fillStyle = PALETTE.tint;
    ctx.fillRect(42, 476, width - 84, 114);
    ctx.strokeStyle = PALETTE.ruleSoft;
    ctx.strokeRect(42, 476, width - 84, 114);
    ctx.fillStyle = PALETTE.good;
    ctx.font = "bold 20px 'SF Mono', Menlo, monospace";
    ctx.fillText("STATUS: PAID IN FULL · AUTH CODE 7742-OK", 58, 514);
    ctx.fillStyle = PALETTE.ink;
    ctx.font = "17px 'Avenir Next', sans-serif";
    ctx.fillText("Retain this receipt for commuter reimbursement and local OCR audit.", 58, 548);
    ctx.fillText("Orientation test card: designed for 180-degree inversion detection.", 58, 574);
    ctx.restore();
    return preset;
  }

  if (preset.id === "lab-report-270") {
    drawHeaderFrame(
      ctx,
      width,
      height,
      "METROLOGY BENCH DIVISION · ISO-17025 SHEET",
      "OPTICAL SENSOR CALIBRATION REPORT",
      "CERT #CAL-2026-270",
    );
    ctx.save();
    ctx.fillStyle = PALETTE.ink;
    ctx.font = "600 18px 'Avenir Next', sans-serif";
    ctx.fillText("Instrument: Bench Spectrometer MK-IV   Serial: OPT-88120   Temp: 21.4 C", 42, 146);
    ctx.fillStyle = PALETTE.muted;
    ctx.font = "17px 'Avenir Next', sans-serif";
    ctx.fillText("Calibration Date: 2026-11-29   Next Due: 2027-05-29   Humidity: 44% RH", 42, 176);

    drawGridTable(
      ctx,
      42,
      204,
      [220, 150, 150, 126, 110],
      [40, 42, 42, 42, 42],
      ["CHANNEL / PARAMETER", "NOMINAL", "MEASURED", "TOLERANCE", "RESULT"],
      [
        ["Wavelength Reference A", "435.83 nm", "435.81 nm", "+/- 0.10 nm", "PASS"],
        ["Wavelength Reference B", "546.07 nm", "546.09 nm", "+/- 0.10 nm", "PASS"],
        ["Dark Current Baseline", "< 12.0 pA", "4.8 pA", "Max 12 pA", "PASS"],
        ["Linearity Residual RMS", "< 0.25%", "0.08%", "Max 0.25%", "PASS"],
      ],
    );

    ctx.fillStyle = PALETTE.tint;
    ctx.fillRect(42, 438, width - 84, 152);
    ctx.strokeStyle = PALETTE.ruleSoft;
    ctx.strokeRect(42, 438, width - 84, 152);
    ctx.fillStyle = PALETTE.ink;
    ctx.font = "bold 18px Georgia, serif";
    ctx.fillText("Engineering Sign-Off & Traceability Notes", 58, 472);
    ctx.font = "17px 'Avenir Next', sans-serif";
    ctx.fillText("1. All four spectral checkpoints fall well inside factory specification.", 58, 506);
    ctx.fillText("2. Scan intentionally rotated 270 degrees clockwise to test +90 auto-deskew.", 58, 536);
    ctx.fillStyle = PALETTE.good;
    ctx.font = "bold 17px 'SF Mono', Menlo, monospace";
    ctx.fillText("VERIFICATION: PASS · BENCH READY FOR ARCHIVE", 58, 570);
    ctx.restore();
    return preset;
  }

  if (preset.id === "memo-upright-0") {
    drawHeaderFrame(
      ctx,
      width,
      height,
      "ARCHIVAL OPERATIONS · INTERNAL BULLETIN",
      "DOCUMENT INGESTION MEMORANDUM",
      "DOC #OPS-000-UP",
    );
    ctx.save();
    ctx.fillStyle = PALETTE.ink;
    ctx.font = "600 18px 'Avenir Next', sans-serif";
    ctx.fillText("TO: Records Engineering Team        FROM: Local Web AI Archive Desk", 42, 146);
    ctx.fillText("SUBJECT: Zero-Egress On-Device Orientation Verification Checklist", 42, 178);

    ctx.fillStyle = PALETTE.tint;
    ctx.fillRect(42, 206, width - 84, 210);
    ctx.strokeStyle = PALETTE.ruleSoft;
    ctx.strokeRect(42, 206, width - 84, 210);

    ctx.fillStyle = PALETTE.ink;
    ctx.font = "bold 18px Georgia, serif";
    ctx.fillText("Standard Operating Procedure (Upright Control Document)", 58, 240);
    ctx.font = "18px 'Avenir Next', sans-serif";
    ctx.fillText("1. Classify page orientation locally in WebAssembly before OCR runs.", 58, 278);
    ctx.fillText("2. Apply (360 - angle) mod 360 correction so every scan lands at 0 deg.", 58, 312);
    ctx.fillText("3. Flag any low-confidence scan below 75% for human visual review.", 58, 346);
    ctx.fillText("4. Export straightened PNG pages and OWASP-safe CSV audit manifests.", 58, 380);

    drawGridTable(
      ctx,
      42,
      442,
      [220, 260, 276],
      [40, 42, 42],
      ["PIPELINE STAGE", "LOCAL MODEL", "STATUS"],
      [
        ["Stage 1 Orientation", "PP-LCNet_x1_0_doc_ori (6.8 MB)", "APPROVED · 0 DEG"],
        ["Stage 2 Text OCR", "PP-OCRv5 Mobile (21.5 MB)", "APPROVED · LOCAL"],
      ],
    );
    ctx.restore();
    return preset;
  }

  if (preset.id === "customs-manifest-90") {
    drawHeaderFrame(
      ctx,
      width,
      height,
      "PACIFIC CONTAINER LINE · CUSTOMS PACKING LIST",
      "CUSTOMS CARGO MANIFEST / 报关装箱单",
      "BL #PCL-2026-508",
    );
    ctx.save();
    ctx.fillStyle = PALETTE.ink;
    ctx.font = "600 18px 'Avenir Next', 'PingFang SC', sans-serif";
    ctx.fillText("Port of Loading: SHANGHAI PORT (CNSHA)  ->  Port of Discharge: SEATTLE (USSEA)", 42, 146);
    ctx.fillStyle = PALETTE.muted;
    ctx.font = "17px 'Avenir Next', 'PingFang SC', sans-serif";
    ctx.fillText("Container: MSKU-904821-7   Seal: 441982   发货日期: 2026-11-26", 42, 178);

    drawGridTable(
      ctx,
      42,
      206,
      [120, 326, 150, 160],
      [40, 42, 42, 42, 42],
      ["HS CODE", "DESCRIPTION / 货物品名", "CARTONS", "GROSS WEIGHT"],
      [
        ["8504.40", "Power Supply Module 电源模块", "40 CTNS", "620.0 kg"],
        ["9013.80", "Optical Prism Assembly 光学棱镜", "18 CTNS", "215.5 kg"],
        ["8471.70", "Edge Storage Enclosure 存储机箱", "25 CTNS", "390.0 kg"],
        ["TOTAL", "TOTAL DECLARED CARGO 总计", "83 CTNS", "1,225.5 kg"],
      ],
    );

    ctx.fillStyle = PALETTE.tint;
    ctx.fillRect(42, 444, width - 84, 140);
    ctx.strokeStyle = PALETTE.ruleSoft;
    ctx.strokeRect(42, 444, width - 84, 140);
    ctx.fillStyle = PALETTE.ink;
    ctx.font = "bold 18px 'Avenir Next', sans-serif";
    ctx.fillText("Customs Declaration Summary", 58, 478);
    ctx.font = "17px 'Avenir Next', 'PingFang SC', sans-serif";
    ctx.fillText("All wood pallets ISPM-15 heat-treated. No hazardous materials declared.", 58, 512);
    ctx.fillStyle = PALETTE.good;
    ctx.font = "bold 17px 'SF Mono', Menlo, monospace";
    ctx.fillText("CUSTOMS CLEARANCE: VERIFIED FOR LOCAL DESKEW + OCR", 58, 554);
    ctx.restore();
    return preset;
  }

  if (preset.id === "pharmacy-ledger-180") {
    drawHeaderFrame(
      ctx,
      width,
      height,
      "CENTRAL WAREHOUSE · CYCLE COUNT SHEET",
      "SUPPLY INVENTORY AUDIT LEDGER",
      "AUDIT #INV-2026-180",
    );
    ctx.save();
    ctx.fillStyle = PALETTE.ink;
    ctx.font = "600 18px 'Avenir Next', sans-serif";
    ctx.fillText("Facility: Cold-Chain Bay 03   Cycle Date: 2026-11-30   Supervisor: DESK-09", 42, 146);
    ctx.fillStyle = PALETTE.muted;
    ctx.font = "17px 'Avenir Next', sans-serif";
    ctx.fillText("Batch Scan Verification: Inverted 180-degree ledger page for auto-straighten queue.", 42, 178);

    drawGridTable(
      ctx,
      42,
      206,
      [130, 316, 150, 160],
      [40, 42, 42, 42, 42],
      ["BATCH ID", "SUPPLY ITEM", "STOCK COUNT", "AUDIT STATUS"],
      [
        ["BCH-4102", "Sterile Filter Cartridge 0.22um", "480 units", "VERIFIED"],
        ["BCH-4119", "Thermal Shipping Data Logger", "125 units", "VERIFIED"],
        ["BCH-4155", "Borosilicate Sample Vial 10mL", "1,200 units", "VERIFIED"],
        ["SUMMARY", "TOTAL LINE ITEMS AUDITED", "1,805 units", "RECONCILED"],
      ],
    );

    ctx.fillStyle = PALETTE.tint;
    ctx.fillRect(42, 444, width - 84, 140);
    ctx.strokeStyle = PALETTE.ruleSoft;
    ctx.strokeRect(42, 444, width - 84, 140);
    ctx.fillStyle = PALETTE.ink;
    ctx.font = "bold 18px Georgia, serif";
    ctx.fillText("Audit Discrepancy Check", 58, 478);
    ctx.font = "17px 'Avenir Next', sans-serif";
    ctx.fillText("Zero missing lots. Temperature log remained between 2.1 C and 3.8 C.", 58, 514);
    ctx.fillStyle = PALETTE.good;
    ctx.font = "bold 17px 'SF Mono', Menlo, monospace";
    ctx.fillText("LEDGER LOCKED: VERIFIED · READY FOR ARCHIVAL EXPORT", 58, 554);
    ctx.restore();
    return preset;
  }

  // Default: freight-invoice-90 (90° CW commercial freight invoice)
  drawHeaderFrame(
    ctx,
    width,
    height,
    "NORTHSTAR MARITIME FREIGHT · BILLING DESK",
    "COMMERCIAL FREIGHT INVOICE",
    "INV #NMF-2026-4418",
  );
  ctx.save();
  ctx.fillStyle = PALETTE.ink;
  ctx.font = "600 18px 'Avenir Next', sans-serif";
  ctx.fillText("Consignee: Harbor Robotics Supply Co. — Pier 19 Logistics Annex", 42, 146);
  ctx.fillStyle = PALETTE.muted;
  ctx.font = "17px 'Avenir Next', sans-serif";
  ctx.fillText("Invoice Date: 2026-11-27   Terms: Net 30   Port Route: ROTTERDAM -> BOSTON", 42, 178);

  drawGridTable(
    ctx,
    42,
    206,
    [125, 341, 120, 170],
    [40, 42, 42, 42, 42],
    ["ITEM CODE", "FREIGHT & HANDLING DESCRIPTION", "UNITS", "AMOUNT USD"],
    [
      ["FRT-204", "40ft Ocean Container Freight (RTM-BOS)", "1 CTR", "$3,420.00"],
      ["HDL-112", "Terminal Crane & Port Handling Fee", "1 LOT", "$485.00"],
      ["INS-088", "Marine Cargo Transit Coverage Policy", "1 POL", "$195.00"],
      ["TOTAL", "TOTAL INVOICE BALANCE DUE (USD)", "3 LINES", "$4,100.00"],
    ],
  );

  ctx.fillStyle = PALETTE.tint;
  ctx.fillRect(42, 444, width - 84, 142);
  ctx.strokeStyle = PALETTE.ruleSoft;
  ctx.strokeRect(42, 444, width - 84, 142);
  ctx.fillStyle = PALETTE.ink;
  ctx.font = "bold 18px Georgia, serif";
  ctx.fillText("Remittance & Automated Scan Intake Notice", 58, 478);
  ctx.font = "17px 'Avenir Next', sans-serif";
  ctx.fillText("Reference INV #NMF-2026-4418 on wire transfer. Keep original scan on file.", 58, 512);
  ctx.fillText("Default scan arrives rotated 90 degrees CW to verify PP-LCNet auto-deskew.", 58, 542);
  ctx.fillStyle = PALETTE.good;
  ctx.font = "bold 17px 'SF Mono', Menlo, monospace";
  ctx.fillText("HARBOR LOGISTICS VERIFIED · ZERO-CLOUD LOCAL INTAKE", 58, 572);
  ctx.restore();
  return preset;
}

// ── Zero-Dependency PKZIP (Store / Method 0) Archive Builder ──────────────────

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    table[i] = c >>> 0;
  }
  return table;
})();

export function crc32Uint8(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function buildUncompressedZip(entries) {
  const encoder = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const entry of entries || []) {
    const safeName = String(entry.name || "page.bin").replace(/^\/+/, "");
    const nameBytes = encoder.encode(safeName);
    const data = entry.data instanceof Uint8Array ? entry.data : new Uint8Array(entry.data);
    const crc = crc32Uint8(data);
    const size = data.byteLength;

    const lh = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(lh.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0x0800, true);
    lv.setUint16(8, 0, true); // Store (Method 0) — PNG is already deflate-compressed
    lv.setUint16(10, 0, true);
    lv.setUint16(12, 0x5821, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, size, true);
    lv.setUint32(22, size, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    lh.set(nameBytes, 30);

    const ch = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(ch.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0x5821, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, size, true);
    cv.setUint32(24, size, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    ch.set(nameBytes, 46);

    localParts.push(lh, data);
    centralParts.push(ch);
    offset += lh.byteLength + size;
  }

  const centralOffset = offset;
  let centralSize = 0;
  for (const ch of centralParts) centralSize += ch.byteLength;

  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, centralParts.length, true);
  ev.setUint16(10, centralParts.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, centralOffset, true);
  ev.setUint16(20, 0, true);

  const totalLen = centralOffset + centralSize + eocd.byteLength;
  const out = new Uint8Array(totalLen);
  let pos = 0;
  for (const part of localParts) {
    out.set(part, pos);
    pos += part.byteLength;
  }
  for (const part of centralParts) {
    out.set(part, pos);
    pos += part.byteLength;
  }
  out.set(eocd, pos);
  return out;
}

// ── OWASP-Safe CSV & XML Formatting ───────────────────────────────────────────

export function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

export function csvCell(value) {
  let text = String(value ?? "");
  if (/^[=+\-@\t\r]/.test(text)) {
    text = `'${text}`;
  }
  if (/[",\r\n]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

export function formatOverviewCsv(sourceName, result) {
  const header = [
    "source",
    "angle_deg",
    "probability",
    "prob_pct",
    "is_predicted",
    "deskew_cw_deg",
    "margin",
    "infer_ms",
    "nan_count",
  ].join(",");
  const rows = (result?.scores || []).map((s) =>
    [
      csvCell(sourceName),
      s.angle,
      s.probability,
      s.probPct,
      s.angle === result.predictedAngle ? "true" : "false",
      result.correctionCW,
      result.margin,
      result.ms ?? 0,
      result.nanCount ?? 0,
    ].join(","),
  );
  return [header, ...rows].join("\n") + "\n";
}

export function formatBasicsCsv(roundTripRows, cropRows) {
  const header = [
    "section",
    "label",
    "input_angle_deg",
    "predicted_angle_deg",
    "correction_cw_deg",
    "roundtrip_angle_deg",
    "confidence_pct",
    "margin_pct",
    "passed",
    "infer_ms",
    "nan_count",
  ].join(",");
  const rows = [];
  for (const r of roundTripRows || []) {
    rows.push(
      [
        "round-trip",
        csvCell(r.label),
        r.inputAngle,
        r.predictedAngle,
        r.correctionCW,
        r.roundTripAngle,
        r.confidencePct,
        r.marginPct,
        r.restoredToZero ? "true" : "false",
        r.ms,
        r.nanCount,
      ].join(","),
    );
  }
  for (const c of cropRows || []) {
    rows.push(
      [
        "crop-ablation",
        csvCell(c.label),
        c.inputAngle,
        c.predictedAngle,
        c.correctionCW,
        "",
        c.confidencePct,
        c.marginPct,
        c.matchesTruth ? "true" : "false",
        c.ms,
        c.nanCount,
      ].join(","),
    );
  }
  return [header, ...rows].join("\n") + "\n";
}

export function formatBatchAuditCsv(items) {
  const header = [
    "page_index",
    "filename",
    "status",
    "predicted_angle_deg",
    "deskew_applied_cw_deg",
    "confidence_pct",
    "margin_pct",
    "disposition",
    "infer_ms",
    "nan_count",
  ].join(",");
  const rows = (items || []).map((item, idx) =>
    [
      idx + 1,
      csvCell(item.name),
      csvCell(item.status),
      item.predictedAngle ?? "",
      item.correctionCW ?? "",
      item.confidence != null ? Number((item.confidence * 100).toFixed(2)) : "",
      item.margin != null ? Number((item.margin * 100).toFixed(2)) : "",
      csvCell(item.disposition?.label || ""),
      item.ms ?? "",
      item.nanCount ?? "",
    ].join(","),
  );
  return [header, ...rows].join("\n") + "\n";
}

export function formatWildStressCsv(rows) {
  const header = [
    "perturbation",
    "ground_truth_deg",
    "baseline_pred_deg",
    "stressed_pred_deg",
    "accurate",
    "flipped",
    "confidence_pct",
    "confidence_delta_pct",
    "margin_pct",
    "margin_delta_pct",
    "infer_ms",
    "nan_count",
  ].join(",");
  const body = (rows || []).map((r) =>
    [
      csvCell(r.label),
      r.groundTruthAngle,
      r.baselineAngle,
      r.stressedAngle,
      r.stressedCorrect ? "true" : "false",
      r.flipped ? "true" : "false",
      r.confidencePct,
      r.confidenceDeltaPct,
      r.marginPct,
      r.marginDeltaPct,
      r.ms,
      r.nanCount,
    ].join(","),
  );
  return [header, ...body].join("\n") + "\n";
}

export function formatMultiModelCsv(sourceName, stage1, rawOcr, deskewedOcr) {
  const header = ["stage", "source", "line_index", "angle_or_conf", "text_or_summary"].join(",");
  const rows = [];
  if (stage1) {
    rows.push(
      [
        "stage1-pp-lcnet-doc-ori",
        csvCell(sourceName),
        0,
        `${stage1.predictedAngle}deg (${(stage1.confidence * 100).toFixed(2)}%)`,
        csvCell(`correctionCW=${stage1.correctionCW}deg margin=${(stage1.margin * 100).toFixed(2)}% ms=${stage1.ms}`),
      ].join(","),
    );
  }
  for (let i = 0; i < (rawOcr?.lines || []).length; i++) {
    const l = rawOcr.lines[i];
    rows.push(
      [
        "stage2-pp-ocrv5-raw",
        csvCell(sourceName),
        i + 1,
        `${(Number(l.recScore || 0) * 100).toFixed(1)}%`,
        csvCell(l.text),
      ].join(","),
    );
  }
  for (let i = 0; i < (deskewedOcr?.lines || []).length; i++) {
    const l = deskewedOcr.lines[i];
    rows.push(
      [
        "stage2-pp-ocrv5-deskewed",
        csvCell(sourceName),
        i + 1,
        `${(Number(l.recScore || 0) * 100).toFixed(1)}%`,
        csvCell(l.text),
      ].join(","),
    );
  }
  return [header, ...rows].join("\n") + "\n";
}
