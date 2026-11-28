// Pure, browser-free, deterministic core for OpenCV YuNet 230 KB 5-Landmark Face Detector
// (opencv/face_detection_yunet -> face_detection_yunet_2023mar.onnx, 232,589 B = 0.23 MB, MIT)
// paired with OpenCV eDifFIQA(T) (opencv/face_image_quality_assessment_ediffiqa, 7.3 MB, Apache-2.0).
//
// CRITICAL YUNET TENSOR CONTRACT (verified live in headless Chrome on onnxruntime-web@1.21.0 ):
//   Input:  "input" float32 [1, 3, padH, padW] in BGR channel order, UNNORMALIZED 0..255 (NOT RGB 0..1!)
//           padW and padH MUST be multiples of 32 (zero-padded right/bottom, aspect-preserving).
//   Heads:  cls_{8,16,32} [1, N_s, 1], obj_{8,16,32} [1, N_s, 1],
//           bbox_{8,16,32} [1, N_s, 4], kps_{8,16,32} [1, N_s, 10]
//   Score:  sqrt(clamp01(cls) * clamp01(obj))
//   Decode: anchor-free per stride s in [8, 16, 32] + greedy IoU NMS (default 0.3).

export const SLUG = "yunet-face-detection";
export const UPSTREAM_MODEL = "opencv/face_detection_yunet";
export const ONNX_REPO = "opencv/face_detection_yunet";
export const MODEL_FILE = "face_detection_yunet_2023mar.onnx";
export const MODEL_BYTES = 232589;
export const MODEL_SIZE_MB = 0.23;
export const INT8_MODEL_FILE = "face_detection_yunet_2023mar_int8.onnx";
export const INT8_MODEL_BYTES = 100416;
export const INT8_SIZE_MB = 0.1;

export const EDIFFIQA_MODEL_ID = "opencv/face_image_quality_assessment_ediffiqa";
export const EDIFFIQA_MODEL_FILE = "ediffiqa_tiny_jun2024.onnx";
export const EDIFFIQA_SIZE_MB = 7.3;
export const EDIFFIQA_INPUT_SIZE = 112;
export const COMBINED_SIZE_MB = 7.53;

export const TASK = "face-detection";
export const MODALITY = "vision";
export const FAMILY = "yunet";
export const ARCHITECTURE = "YuNet Anchor-Free Multi-Stride CNN";
export const LICENSE_NAME = "MIT";
export const EDIFFIQA_LICENSE_NAME = "Apache-2.0";

export const STRIDES = Object.freeze([8, 16, 32]);
export const DEFAULT_INPUT_SIZE = 640;
export const INPUT_SIZE_OPTIONS = Object.freeze([320, 480, 640]);
export const DEFAULT_SCORE_THRESHOLD = 0.6;
export const DEFAULT_NMS_THRESHOLD = 0.3;
export const DEFAULT_TOP_K = 5000;
export const DEFAULT_MAX_DETECTIONS = 100;

export const LANDMARK_NAMES = Object.freeze([
  "Right eye",
  "Left eye",
  "Nose tip",
  "Right mouth",
  "Left mouth",
]);

export const LANDMARK_SHORT_KEYS = Object.freeze([
  "rightEye",
  "leftEye",
  "nose",
  "rightMouth",
  "leftMouth",
]);

// Verified rights-safe local assets from media/manifest.json (zero hotlinking).
export const PRESET_IMAGES = Object.freeze([
  {
    id: "portrait-person",
    label: "Studio Portrait",
    repoPath: "media/assets/portrait-person.jpg",
    width: 1000,
    height: 722,
    alt: "Young woman wearing a skirt and striped cardigan, reclining on a chair for a studio portrait, 1940-1950",
    credit: "Jones, W. A. — Public domain",
    license: "Public-Domain",
    category: "single",
  },
  {
    id: "faces-crowd",
    label: "8-Face Montage",
    repoPath: "media/assets/faces-crowd.jpg",
    width: 1356,
    height: 674,
    alt: "A montage of eight licensed portrait photos arranged 4x2 as a multi-face test image",
    credit: "Graham Crumb; Jorge Royan; RForster; Basile Morin — CC BY-SA 4.0",
    license: "CC-BY-SA-4.0",
    category: "multi",
  },
  {
    id: "face-young-woman",
    label: "Smiling Portrait",
    repoPath: "media/assets/face-young-woman.jpg",
    width: 1280,
    height: 850,
    alt: "Smiling young woman, close-up portrait",
    credit: "Graham Crumb — CC BY-SA 3.0",
    license: "CC-BY-SA-3.0",
    category: "closeup",
  },
  {
    id: "face-old-woman",
    label: "Elder Portrait",
    repoPath: "media/assets/face-old-woman.jpg",
    width: 1280,
    height: 850,
    alt: "Smiling elderly woman, close-up portrait",
    credit: "Graham Crumb — CC BY-SA 3.0",
    license: "CC-BY-SA-3.0",
    category: "closeup",
  },
  {
    id: "face-man-delhi",
    label: "Bearded Portrait",
    repoPath: "media/assets/face-man-delhi.jpg",
    width: 1067,
    height: 1600,
    alt: "Older man with grey beard and turban, close-up portrait",
    credit: "Jorge Royan — CC BY-SA 3.0",
    license: "CC-BY-SA-3.0",
    category: "closeup",
  },
  {
    id: "face-colombia",
    label: "Sunglasses Test",
    repoPath: "media/assets/face-colombia.jpg",
    width: 1191,
    height: 1459,
    alt: "Young man wearing a cap and round sunglasses, close-up portrait",
    credit: "RForster — CC BY-SA 4.0",
    license: "CC-BY-SA-4.0",
    category: "occluded",
  },
  {
    id: "face-morocco",
    label: "Headscarf Portrait",
    repoPath: "media/assets/face-morocco.jpg",
    width: 1280,
    height: 1102,
    alt: "Young man wearing a headscarf, close-up portrait",
    credit: "RForster — CC BY-SA 4.0",
    license: "CC-BY-SA-4.0",
    category: "closeup",
  },
  {
    id: "people-group-hike",
    label: "Group Hike",
    repoPath: "media/assets/people-group-hike.jpg",
    width: 1280,
    height: 853,
    alt: "A group of friends walking on a casual hike",
    credit: "Altitonantis — CC0",
    license: "CC0-1.0",
    category: "multi",
  },
  {
    id: "old-portrait-logger",
    label: "1906 Vintage",
    repoPath: "media/assets/old-portrait-logger.jpg",
    width: 249,
    height: 249,
    alt: "'Sam', a logger at Howkan, Alaska — a 1906 studio portrait (face crop)",
    credit: "B. A. Haldane (1906) — Public domain",
    license: "Public-Domain",
    category: "vintage",
  },
]);

export function clamp(value, min, max) {
  if (!Number.isFinite(value)) return min;
  return value < min ? min : value > max ? max : value;
}

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return {
      ok: false,
      reason: `Invalid image dimensions (${width}x${height}); width and height must be positive.`,
    };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h) };
}

/**
 * Compute aspect-preserving scaled size inside YuNet's fixed 640x640 ONNX tensor
 * (right/bottom zero-padded to [1, 3, 640, 640], preserving exact face aspect ratio).
 */
export function computePaddedInputSize(origWidth, origHeight, maxSide = DEFAULT_INPUT_SIZE) {
  const valid = validateImageDimensions(origWidth, origHeight);
  if (!valid.ok) {
    throw new Error(valid.reason);
  }
  const target = clamp(Math.round(Number(maxSide) || DEFAULT_INPUT_SIZE), 160, DEFAULT_INPUT_SIZE);
  const scale = target / Math.max(valid.width, valid.height);
  const scaledW = Math.max(1, Math.min(DEFAULT_INPUT_SIZE, Math.round(valid.width * scale)));
  const scaledH = Math.max(1, Math.min(DEFAULT_INPUT_SIZE, Math.round(valid.height * scale)));
  const padW = DEFAULT_INPUT_SIZE;
  const padH = DEFAULT_INPUT_SIZE;
  return {
    origW: valid.width,
    origH: valid.height,
    scaledW,
    scaledH,
    padW,
    padH,
    scaleX: scaledW / valid.width,
    scaleY: scaledH / valid.height,
  };
}

/**
 * Alpha-flatten an RGBA buffer onto a white background (255, 255, 255) in RGB byte order.
 */
export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const valid = validateImageDimensions(width, height);
  if (!valid.ok) throw new Error(valid.reason);
  const pixels = valid.width * valid.height;
  if (!rgba || rgba.length < pixels * 4) {
    throw new Error(`RGBA buffer too short (${rgba?.length ?? 0} < ${pixels * 4})`);
  }
  const rgb = new Uint8ClampedArray(pixels * 3);
  for (let i = 0; i < pixels; i++) {
    const p4 = i * 4;
    const p3 = i * 3;
    const a = rgba[p4 + 3] / 255;
    const inv = 1 - a;
    rgb[p3] = Math.round(rgba[p4] * a + 255 * inv);
    rgb[p3 + 1] = Math.round(rgba[p4 + 1] * a + 255 * inv);
    rgb[p3 + 2] = Math.round(rgba[p4 + 2] * a + 255 * inv);
  }
  return rgb;
}

/**
 * Convert an RGBA pixel buffer (scaledW x scaledH) into YuNet's exact NCHW float32 tensor:
 *   - Shape: [1, 3, padH, padW]
 *   - Channel order: BGR (plane 0 = Blue, plane 1 = Green, plane 2 = Red)
 *   - Value range: 0..255 UNNORMALIZED float32
 *   - Right/bottom padding region outside (scaledW, scaledH) stays 0.0
 *   - Transparent pixels inside (scaledW, scaledH) are flattened onto white when flattenAlphaWhite=true.
 */
export function rgbaToBgrFloat32CHW(
  rgba,
  scaledW,
  scaledH,
  { padW = scaledW, padH = scaledH, flattenAlphaWhite = true } = {},
) {
  const valid = validateImageDimensions(scaledW, scaledH);
  if (!valid.ok) throw new Error(valid.reason);
  const w = valid.width;
  const h = valid.height;
  const outW = Math.max(w, Math.round(Number(padW) || w));
  const outH = Math.max(h, Math.round(Number(padH) || h));
  if (outW % 32 !== 0 || outH % 32 !== 0) {
    throw new Error(`YuNet padded dimensions must be divisible by 32 (got ${outW}x${outH}).`);
  }
  if (!rgba || rgba.length < w * h * 4) {
    throw new Error(`RGBA buffer too short (${rgba?.length ?? 0} < ${w * h * 4})`);
  }

  const plane = outW * outH;
  const out = new Float32Array(3 * plane); // zero-initialized for bottom/right padding
  const gOff = plane;
  const rOff = 2 * plane;

  for (let y = 0; y < h; y++) {
    const srcRow = y * w;
    const dstRow = y * outW;
    for (let x = 0; x < w; x++) {
      const p4 = (srcRow + x) * 4;
      let r = rgba[p4];
      let g = rgba[p4 + 1];
      let b = rgba[p4 + 2];
      if (flattenAlphaWhite) {
        const alpha = rgba[p4 + 3];
        if (alpha < 255) {
          const a = alpha / 255;
          const inv = 255 * (1 - a);
          r = r * a + inv;
          g = g * a + inv;
          b = b * a + inv;
        }
      }
      const dst = dstRow + x;
      // CRITICAL: BGR channel order in 0..255 unnormalized float32!
      out[dst] = b;
      out[gOff + dst] = g;
      out[rOff + dst] = r;
    }
  }
  return out;
}

/** Compute Intersection-over-Union (IoU) for two { x, y, w, h } boxes. */
export function computeBoxIoU(a, b) {
  const ax1 = a.x;
  const ay1 = a.y;
  const ax2 = a.x + Math.max(0, a.w);
  const ay2 = a.y + Math.max(0, a.h);

  const bx1 = b.x;
  const by1 = b.y;
  const bx2 = b.x + Math.max(0, b.w);
  const by2 = b.y + Math.max(0, b.h);

  const ix1 = Math.max(ax1, bx1);
  const iy1 = Math.max(ay1, by1);
  const ix2 = Math.min(ax2, bx2);
  const iy2 = Math.min(ay2, by2);

  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;

  const areaA = Math.max(0, ax2 - ax1) * Math.max(0, ay2 - ay1);
  const areaB = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1);
  const denom = areaA + areaB - inter;
  return denom > 0 ? inter / denom : 0;
}

/**
 * Derive 5-landmark facial geometry: inter-ocular distance, head roll angle (degrees),
 * horizontal yaw asymmetry ratio, and eye-to-mouth vertical distance.
 */
export function computeFaceGeometry(landmarks, box = null) {
  const [rightEye, leftEye, nose, rightMouth, leftMouth] = landmarks;
  const dxEye = leftEye.x - rightEye.x;
  const dyEye = leftEye.y - rightEye.y;
  const interOcularPx = Math.hypot(dxEye, dyEye);
  const rollRad = Math.atan2(dyEye, dxEye);
  const rollDeg = (rollRad * 180) / Math.PI;

  const eyeMidpoint = {
    x: (rightEye.x + leftEye.x) * 0.5,
    y: (rightEye.y + leftEye.y) * 0.5,
  };
  const mouthMidpoint = {
    x: (rightMouth.x + leftMouth.x) * 0.5,
    y: (rightMouth.y + leftMouth.y) * 0.5,
  };
  const mouthWidthPx = Math.hypot(leftMouth.x - rightMouth.x, leftMouth.y - rightMouth.y);
  const eyeToMouthPx = Math.hypot(
    mouthMidpoint.x - eyeMidpoint.x,
    mouthMidpoint.y - eyeMidpoint.y,
  );

  // Project nose displacement onto eye-line unit vector so yaw estimate stays roll-invariant.
  const ux = interOcularPx > 1e-4 ? dxEye / interOcularPx : 1;
  const uy = interOcularPx > 1e-4 ? dyEye / interOcularPx : 0;
  const noseOffsetAlongEyeAxis = (nose.x - eyeMidpoint.x) * ux + (nose.y - eyeMidpoint.y) * uy;
  const yawRatio = interOcularPx > 1e-4 ? noseOffsetAlongEyeAxis / interOcularPx : 0;

  let poseLabel = "Frontal";
  const absYaw = Math.abs(yawRatio);
  if (absYaw >= 0.35) poseLabel = yawRatio > 0 ? "Turned left" : "Turned right";
  else if (absYaw >= 0.16) poseLabel = yawRatio > 0 ? "Slight left" : "Slight right";

  const boxAreaPx = box ? Math.max(0, box.w) * Math.max(0, box.h) : 0;
  return {
    eyeMidpoint,
    mouthMidpoint,
    interOcularPx,
    mouthWidthPx,
    eyeToMouthPx,
    rollRad,
    rollDeg,
    yawRatio,
    poseLabel,
    boxAreaPx,
  };
}

function readHeadArray(outputs, key) {
  const item = outputs?.[key];
  if (!item) return null;
  return item.data ? item.data : item;
}

/**
 * Decode YuNet multi-stride anchor-free heads (cls_{8,16,32}, obj_{8,16,32}, bbox_{8,16,32}, kps_{8,16,32})
 * into sorted, NMS-filtered face detections in original image coordinates with 5 facial landmarks and geometry.
 */
export function decodeYuNetHeads(
  outputs,
  {
    padW,
    padH,
    scaleX = 1,
    scaleY = 1,
    origW = padW,
    origH = padH,
    scoreThreshold = DEFAULT_SCORE_THRESHOLD,
    nmsThreshold = DEFAULT_NMS_THRESHOLD,
    topK = DEFAULT_TOP_K,
    maxDetections = DEFAULT_MAX_DETECTIONS,
  } = {},
) {
  if (!Number.isFinite(padW) || !Number.isFinite(padH) || padW <= 0 || padH <= 0) {
    throw new Error(`Invalid padded dimensions for YuNet decode (${padW}x${padH}).`);
  }
  const thresh = clamp(Number(scoreThreshold), 0.01, 0.999);
  const nmsThresh = clamp(Number(nmsThreshold), 0.01, 0.99);
  const limitTopK = Math.max(1, Math.round(Number(topK) || DEFAULT_TOP_K));
  const limitDet = Math.max(1, Math.round(Number(maxDetections) || DEFAULT_MAX_DETECTIONS));
  const invScaleX = scaleX > 0 ? 1 / scaleX : 1;
  const invScaleY = scaleY > 0 ? 1 / scaleY : 1;

  const candidates = [];
  const strideStats = {};

  for (const s of STRIDES) {
    const cols = Math.floor(padW / s);
    const rows = Math.floor(padH / s);
    const totalCells = rows * cols;
    const cls = readHeadArray(outputs, `cls_${s}`);
    const obj = readHeadArray(outputs, `obj_${s}`);
    const bbox = readHeadArray(outputs, `bbox_${s}`);
    const kps = readHeadArray(outputs, `kps_${s}`);

    let rawCount = 0;
    let maxScore = 0;
    if (!cls || !obj || !bbox || !kps) {
      strideStats[s] = { stride: s, rows, cols, totalCells, rawCount: 0, keptCount: 0, maxScore: 0 };
      continue;
    }

    const cellLimit = Math.min(
      totalCells,
      cls.length,
      obj.length,
      Math.floor(bbox.length / 4),
      Math.floor(kps.length / 10),
    );

    for (let idx = 0; idx < cellLimit; idx++) {
      const clsScore = clamp(cls[idx], 0, 1);
      const objScore = clamp(obj[idx], 0, 1);
      const score = Math.sqrt(clsScore * objScore);
      if (score > maxScore) maxScore = score;
      if (score < thresh) continue;

      rawCount += 1;
      const r = Math.floor(idx / cols);
      const c = idx - r * cols;

      const bOff = idx * 4;
      const cx = (c + bbox[bOff]) * s;
      const cy = (r + bbox[bOff + 1]) * s;
      const bw = Math.exp(clamp(bbox[bOff + 2], -10, 10)) * s;
      const bh = Math.exp(clamp(bbox[bOff + 3], -10, 10)) * s;

      const rawX1 = (cx - bw * 0.5) * invScaleX;
      const rawY1 = (cy - bh * 0.5) * invScaleY;
      const rawX2 = (cx + bw * 0.5) * invScaleX;
      const rawY2 = (cy + bh * 0.5) * invScaleY;

      const x1 = clamp(rawX1, 0, origW);
      const y1 = clamp(rawY1, 0, origH);
      const x2 = clamp(rawX2, 0, origW);
      const y2 = clamp(rawY2, 0, origH);
      const w = x2 - x1;
      const h = y2 - y1;
      if (w < 1 || h < 1) continue;

      const kOff = idx * 10;
      const landmarks = [];
      for (let k = 0; k < 5; k++) {
        const lx = clamp((c + kps[kOff + k * 2]) * s * invScaleX, 0, origW);
        const ly = clamp((r + kps[kOff + k * 2 + 1]) * s * invScaleY, 0, origH);
        landmarks.push({
          key: LANDMARK_SHORT_KEYS[k],
          name: LANDMARK_NAMES[k],
          x: lx,
          y: ly,
        });
      }

      candidates.push({
        score,
        clsScore,
        objScore,
        stride: s,
        gridRow: r,
        gridCol: c,
        box: { x: x1, y: y1, w, h },
        normBox: [
          origW > 0 ? x1 / origW : 0,
          origH > 0 ? y1 / origH : 0,
          origW > 0 ? x2 / origW : 0,
          origH > 0 ? y2 / origH : 0,
        ],
        landmarks,
      });
    }

    strideStats[s] = {
      stride: s,
      rows,
      cols,
      totalCells,
      rawCount,
      keptCount: 0,
      maxScore,
    };
  }

  candidates.sort((a, b) => b.score - a.score);
  const topCandidates = candidates.length > limitTopK ? candidates.slice(0, limitTopK) : candidates;

  // Greedy IoU Non-Maximum Suppression across all strides.
  const kept = [];
  const suppressed = new Uint8Array(topCandidates.length);
  for (let i = 0; i < topCandidates.length && kept.length < limitDet; i++) {
    if (suppressed[i]) continue;
    const cur = topCandidates[i];
    const geometry = computeFaceGeometry(cur.landmarks, cur.box);
    kept.push({
      id: kept.length + 1,
      ...cur,
      geometry,
    });
    if (strideStats[cur.stride]) strideStats[cur.stride].keptCount += 1;

    for (let j = i + 1; j < topCandidates.length; j++) {
      if (suppressed[j]) continue;
      if (computeBoxIoU(cur.box, topCandidates[j].box) > nmsThresh) {
        suppressed[j] = 1;
      }
    }
  }

  return {
    faces: kept,
    rawCandidateCount: candidates.length,
    nmsSuppressedCount: Math.max(0, topCandidates.length - kept.length),
    strideStats,
    padW,
    padH,
    origW,
    origH,
  };
}

/**
 * Compute an eye-aligned similarity transform for passport/biometric cropping:
 * levels the eye line to 0 degrees, centers eyes at (outputSize/2, outputSize * eyeYRatio),
 * and scales so inter-ocular distance equals outputSize * eyeSpanRatio.
 */
export function computeEyeAlignedTransform(
  face,
  { outputSize = 256, eyeYRatio = 0.38, eyeSpanRatio = 0.34 } = {},
) {
  const size = Math.max(32, Math.round(Number(outputSize) || 256));
  const geom = face.geometry || computeFaceGeometry(face.landmarks, face.box);
  const fallbackSpan = Math.max(8, (face.box?.w || 64) * 0.42);
  const iod = Math.max(4, geom.interOcularPx || fallbackSpan);
  const targetSpan = size * clamp(Number(eyeSpanRatio) || 0.34, 0.15, 0.6);
  const scale = targetSpan / iod;
  return {
    outputSize: size,
    centerX: geom.eyeMidpoint.x,
    centerY: geom.eyeMidpoint.y,
    targetX: size * 0.5,
    targetY: size * clamp(Number(eyeYRatio) || 0.38, 0.2, 0.6),
    angleRad: -geom.rollRad,
    rollDeg: geom.rollDeg,
    scale,
  };
}

/**
 * Classify eDifFIQA scalar biometric quality score into a clear visual tier.
 */
export function classifyFaceQuality(score) {
  const s = Number(score);
  if (!Number.isFinite(s)) return { tier: "Unknown", tone: "muted", pct: 0 };
  const pct = clamp(Math.round(s * 100), 0, 100);
  if (s >= 0.42) return { tier: "High", tone: "ok", pct };
  if (s >= 0.26) return { tier: "Usable", tone: "accent", pct };
  if (s >= 0.14) return { tier: "Marginal", tone: "warn", pct };
  return { tier: "Low", tone: "err", pct };
}

/**
 * RFC 4180 + spreadsheet formula-injection-safe CSV cell serializer.
 * Prefixes cells matching /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/ with a leading single quote.
 */
export function escapeCsvCell(value) {
  let str = value == null ? "" : String(value);
  if (/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatExportCsv(rows, columns) {
  const header = columns.map(escapeCsvCell).join(",");
  const body = rows.map((row) => columns.map((col) => escapeCsvCell(row?.[col])).join(","));
  return [header, ...body].join("\r\n") + "\r\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      model: "yunet-face-detection",
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      modelFile: MODEL_FILE,
      sizeMB: MODEL_SIZE_MB,
      license: LICENSE_NAME,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}
