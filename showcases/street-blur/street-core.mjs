// Pure, browser-free deterministic core for Street & Dashcam Privacy Blur
// (/showcases/street-blur/, standalone PWA: plates.webai.show).
//
// Models (all permissive Apache-2.0 / MIT, 100% client-side, zero uploads):
//   Stage 1: onnx-community/rfdetr_nano-ONNX (Apache-2.0, local Transformers.js 4.3.2 pin in rfdetr-worker.js)
//            - WebGPU q4: 25.0 MB (~56-161 ms; avoids ORT WebGPU FP16 constant-logit collapse observed on q4f16/fp16)
//            - CPU WASM int8: 28.8 MB (~770-840 ms)
//   Stage 2: PaddlePaddle/PP-OCRv6_small_det_onnx (9.88 MB) + PP-OCRv6_small_rec_onnx (21.16 MB + 0.15 MB yml = 31.2 MB)
//            - Apache-2.0, raw onnxruntime-web@1.21.0 CPU WASM (18,708-char multilingual dict, 18,710 CTC vocab)
//   Stage 3: opencv/face_detection_yunet (0.23 MB fp32, MIT, built ../../models/yunet-face-detection/worker.js)
//            - Raw onnxruntime-web@1.21.0 CPU WASM (~20-35 ms at 640x640)

export const STAGE_WIDTH = 960;
export const STAGE_HEIGHT = 600;
export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024; // 25 MB upload safety guard

export const RFDETR_MODEL_ID = "onnx-community/rfdetr_nano-ONNX";
export const RFDETR_TRANSFORMERS_VERSION = "4.3.2";
export const RFDETR_WEBGPU_DTYPE = "q4";
export const RFDETR_WEBGPU_SIZE_MB = 25.0;
export const RFDETR_WASM_DTYPE = "int8";
export const RFDETR_WASM_SIZE_MB = 28.8;
export const RFDETR_LICENSE = "Apache-2.0";

export const PPOCRV6_DET_MODEL_ID = "PaddlePaddle/PP-OCRv6_small_det_onnx";
export const PPOCRV6_REC_MODEL_ID = "PaddlePaddle/PP-OCRv6_small_rec_onnx";
export const PPOCRV6_ORT_VERSION = "1.21.0";
export const PPOCRV6_DET_SIZE_MB = 9.88;
export const PPOCRV6_REC_SIZE_MB = 21.16;
export const PPOCRV6_YML_SIZE_MB = 0.15;
export const PPOCRV6_TOTAL_SIZE_MB = 31.2;
export const PPOCRV6_LICENSE = "Apache-2.0";

export const YUNET_MODEL_ID = "opencv/face_detection_yunet";
export const YUNET_SIZE_MB = 0.23;
export const YUNET_LICENSE = "MIT";

export const VEHICLE_LABELS = Object.freeze(new Set(["car", "truck", "bus", "motorcycle"]));
export const ROAD_OBJECT_LABELS = Object.freeze(
  new Set(["car", "truck", "bus", "motorcycle", "bicycle", "traffic light", "stop sign", "person"]),
);

export const REDACTION_MODES = Object.freeze([
  { id: "pixelate", label: "Mosaic", short: "Mosaic", description: "Block-average mosaic pixelation" },
  { id: "blur", label: "Gaussian Blur", short: "Blur", description: "Smooth multi-pass Gaussian privacy blur" },
  { id: "bar", label: "Solid Bar", short: "Bar", description: "Archival opaque black redaction bar" },
  { id: "none", label: "Unredact", short: "Keep", description: "Leave original pixels visible" },
]);

export const REGION_CATEGORIES = Object.freeze({
  plate: { id: "plate", label: "License Plate", defaultMode: "pixelate", order: 1 },
  face: { id: "face", label: "Bystander Face", defaultMode: "blur", order: 2 },
  address: { id: "address", label: "House # / Unit", defaultMode: "blur", order: 3 },
  sign: { id: "sign", label: "Street Sign / Text", defaultMode: "blur", order: 4 },
  manual: { id: "manual", label: "Manual Brush", defaultMode: "pixelate", order: 5 },
  bystander: { id: "bystander", label: "Bystander", defaultMode: "blur", order: 6 },
  vehicle: { id: "vehicle", label: "Vehicle", defaultMode: "none", order: 7 },
  road_object: { id: "road_object", label: "Road Object", defaultMode: "none", order: 8 },
});

// Zero-identifiable-person starter plates: 3 first-party procedural Canvas plates + 3 rights-cleared media/assets.
export const SCENE_PRESETS = Object.freeze([
  {
    id: "dashcam-commute",
    label: "Dashcam Commute",
    subtitle: "Plates · Sign · 418",
    kind: "procedural",
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    attribution: "First-party procedural Canvas dashcam street plate (zero people, zero third-party photos).",
    sourceUrl: "https://webai.show/showcases/street-blur/",
    license: "MIT",
  },
  {
    id: "delivery-curb",
    label: "Delivery Curb",
    subtitle: "Van · Porch · QR",
    kind: "procedural",
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    attribution: "First-party procedural Canvas curbside delivery plate (zero people, zero third-party photos).",
    sourceUrl: "https://webai.show/showcases/street-blur/",
    license: "MIT",
  },
  {
    id: "downtown-parking",
    label: "Metered Curb",
    subtitle: "Zone 4B · Plates",
    kind: "procedural",
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    attribution: "First-party procedural Canvas urban curb & parking plate (zero people, zero third-party photos).",
    sourceUrl: "https://webai.show/showcases/street-blur/",
    license: "MIT",
  },
  {
    id: "city-street",
    label: "Évora Street",
    subtitle: "Street · CC BY",
    kind: "asset",
    assetId: "city-street",
    src: "../../media/assets/city-street.webp",
    fallbackSrc: "../../media/assets/city-street.jpg",
    depictsPeople: true,
    depictsIdentifiablePerson: false,
    attribution: "Ken & Nyetta — Evora Street Scene - Apr 2011.jpg — Wikimedia Commons (CC BY 2.0, no identifiable faces).",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AEvora_Street_Scene_-_Apr_2011.jpg",
    license: "CC-BY-2.0",
  },
  {
    id: "night-city",
    label: "Night Skyline",
    subtitle: "Night · CC BY-SA",
    kind: "asset",
    assetId: "night-city",
    src: "../../media/assets/night-city.webp",
    fallbackSrc: "../../media/assets/night-city.jpg",
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    attribution: "King of Hearts — Long Island City New York May 2015 panorama 3.jpg — Wikimedia Commons (CC BY-SA 3.0).",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3ALong_Island_City_New_York_May_2015_panorama_3.jpg",
    license: "CC-BY-SA-3.0",
  },
  {
    id: "bicycle-object",
    label: "Trail Bicycle",
    subtitle: "Bike · Public Domain",
    kind: "asset",
    assetId: "bicycle-object",
    src: "../../media/assets/bicycle-object.webp",
    fallbackSrc: "../../media/assets/bicycle-object.jpg",
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    attribution: "Ingolfson — Mountain Bike In The Snow.jpg — Wikimedia Commons (Public Domain).",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AMountain_Bike_In_The_Snow.jpg",
    license: "Public-Domain",
  },
]);

export function clamp(value, min, max) {
  if (!Number.isFinite(value)) return min;
  return value < min ? min : value > max ? max : value;
}

export function getScenePreset(id) {
  return SCENE_PRESETS.find((s) => s.id === id) || SCENE_PRESETS[0];
}

export function getRedactionMode(id) {
  return REDACTION_MODES.find((m) => m.id === id) || REDACTION_MODES[0];
}

/**
 * Parse PostProcess.character_dict from PP-OCRv6_small_rec_onnx/inference.yml.
 * Index 0 = CTC blank, 1..N = character_dict entries, N+1 = space (" ").
 */
export function parsePaddleCharacterDict(ymlText) {
  const lines = String(ymlText || "").split(/\r?\n/);
  const start = lines.findIndex((l) => l.trim() === "character_dict:");
  if (start < 0) {
    throw new Error("character_dict not found in PP-OCRv6 inference.yml");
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
  chars.push(" "); // trailing space token matching recOut dims[2] === 18710
  return chars;
}

/** Compute normalized intersection-over-smaller-box ratio to check whether OCR text sits inside a vehicle. */
export function boxContainmentRatio(inner, outer) {
  const ix0 = Math.max(inner.x0, outer.x0);
  const iy0 = Math.max(inner.y0, outer.y0);
  const ix1 = Math.min(inner.x1, outer.x1);
  const iy1 = Math.min(inner.y1, outer.y1);
  const iw = Math.max(0, ix1 - ix0);
  const ih = Math.max(0, iy1 - iy0);
  const inter = iw * ih;
  const innerArea = Math.max(1, (inner.x1 - inner.x0) * (inner.y1 - inner.y0));
  return inter / innerArea;
}

/** Compute standard IoU between two { x0, y0, x1, y1 } boxes. */
export function boxIoU(a, b) {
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
 * Classify a PP-OCRv6 recognized text box into license plate, house/unit address, or street sign.
 * Uses both regex structure (alphanumeric plate codes, house numbers, unit prefixes) and spatial
 * overlap with RF-DETR detected vehicle boxes.
 */
export function classifyOcrText(rawText, box, vehicleBoxes = []) {
  const text = String(rawText || "").trim();
  const compact = text.replace(/[\s\-·.]+/g, "").toUpperCase();
  const upper = text.toUpperCase();

  const insideVehicle = vehicleBoxes.some((vb) => boxContainmentRatio(box, vb) >= 0.45);
  const hasLetters = /[A-Z]/.test(compact);
  const hasDigits = /\d/.test(compact);

  // Regulatory traffic commands like STOP / YIELD stay toggleable but default unredacted unless on a vehicle.
  if (!insideVehicle && /^(STOP|YIELD|SLOW|EXIT|ONE WAY|NO PARKING)$/i.test(upper)) {
    return { category: "sign", defaultMode: "none", reason: "Regulatory road sign (toggle to blur)" };
  }

  // Street name suffixes (AVE, ST, RD, BLVD, LN, DR, WAY, PKWY)
  if (/\b(AVE|AVENUE|ST|STREET|RD|ROAD|BLVD|LANE|LN|DR|DRIVE|WAY|PLAZA|SQ|SQUARE)\b/i.test(upper)) {
    const isAddress = /^\d{1,5}\s+/.test(upper);
    return {
      category: isAddress ? "address" : "sign",
      defaultMode: "blur",
      reason: isAddress ? "Street address plaque" : "Street name sign",
    };
  }

  // Unit / suite / apt / parcel / zone markers
  if (/\b(APT|SUITE|STE|UNIT|BOX|LOT|ZONE|BAY|PARCEL|CODE|FL|NO\.?)\b/i.test(upper)) {
    return { category: "address", defaultMode: "blur", reason: "Unit, zone, or parcel identifier" };
  }

  // Pure numeric 2..5-digit house number plaque (not inside a vehicle)
  if (!insideVehicle && /^\d{2,5}[A-Z]?$/.test(compact)) {
    return { category: "address", defaultMode: "blur", reason: "House or building number" };
  }

  // License plate heuristics: inside a vehicle OR classic 4..9-char mixed alphanumeric plate pattern
  if (insideVehicle && compact.length >= 3 && compact.length <= 10) {
    return { category: "plate", defaultMode: "pixelate", reason: "Text inside RF-DETR vehicle bumper zone" };
  }
  if (hasLetters && hasDigits && compact.length >= 4 && compact.length <= 9 && /^[A-Z0-9]+$/.test(compact)) {
    return { category: "plate", defaultMode: "pixelate", reason: "Alphanumeric license plate format" };
  }

  return { category: "sign", defaultMode: "blur", reason: "Detected street text / signage" };
}

/** Clamp and pad a bounding box within [0, imgW] x [0, imgH]. */
export function padClampBox(box, imgW, imgH, padRatioX = 0, padRatioY = 0) {
  const bw = Math.max(1, box.x1 - box.x0);
  const bh = Math.max(1, box.y1 - box.y0);
  const px = bw * padRatioX;
  const py = bh * padRatioY;
  const x0 = Math.round(clamp(box.x0 - px, 0, imgW));
  const y0 = Math.round(clamp(box.y0 - py, 0, imgH));
  const x1 = Math.round(clamp(box.x1 + px, x0 + 1, imgW));
  const y1 = Math.round(clamp(box.y1 + py, y0 + 1, imgH));
  return { x0, y0, x1, y1 };
}

/**
 * Fuse outputs from all 3 neural stages (RF-DETR Nano + PP-OCRv6 Small + YuNet Face)
 * into a unified, sorted list of interactive privacy regions.
 */
export function buildPrivacyRegions({
  imgW,
  imgH,
  rfdetrDetections = [],
  ocrLines = [],
  yunetFaces = [],
  existingManual = [],
}) {
  const regions = [];
  let seq = 1;

  // Extract RF-DETR vehicle boxes first for plate spatial grounding
  const vehicleBoxes = [];
  for (const det of rfdetrDetections) {
    const rawBox = {
      x0: det.box?.xmin ?? det.box?.x0 ?? 0,
      y0: det.box?.ymin ?? det.box?.y0 ?? 0,
      x1: det.box?.xmax ?? det.box?.x1 ?? 0,
      y1: det.box?.ymax ?? det.box?.y1 ?? 0,
    };
    const box = padClampBox(rawBox, imgW, imgH, 0, 0);
    if (VEHICLE_LABELS.has(det.label)) {
      vehicleBoxes.push(box);
    }
  }

  // Stage 2: PP-OCRv6 Plates, Addresses & Street Signs (ignore isolated 1-char geometric noise such as lenses/circles)
  for (const line of ocrLines) {
    const cleanLen = String(line.text || "").replace(/\s+/g, "").length;
    if (cleanLen < 2) continue;
    const rawBox = line.box || { x0: 0, y0: 0, x1: 1, y1: 1 };
    const classified = classifyOcrText(line.text, rawBox, vehicleBoxes);
    // Pad plates & text slightly so edge glyphs are fully covered when pixelated/blurred
    const padX = classified.category === "plate" ? 0.14 : 0.08;
    const padY = classified.category === "plate" ? 0.24 : 0.14;
    const box = padClampBox(rawBox, imgW, imgH, padX, padY);
    regions.push({
      id: `ocr-${seq++}`,
      stage: "pp-ocrv6",
      category: classified.category,
      label: line.text || "Detected text",
      detail: classified.reason,
      score: clamp(Number(line.recScore ?? line.detScore ?? 0), 0, 1),
      box,
      mode: classified.defaultMode,
    });
  }

  // Stage 3: YuNet Bystander Faces (padded 18% to cover forehead/chin cleanly)
  for (const face of yunetFaces) {
    const b = face.box || {};
    const rawBox = {
      x0: b.x ?? b.x0 ?? 0,
      y0: b.y ?? b.y0 ?? 0,
      x1: b.x != null ? b.x + (b.w ?? 0) : (b.x1 ?? 0),
      y1: b.y != null ? b.y + (b.h ?? 0) : (b.y1 ?? 0),
    };
    const box = padClampBox(rawBox, imgW, imgH, 0.18, 0.22);
    regions.push({
      id: `face-${seq++}`,
      stage: "yunet",
      category: "face",
      label: "Bystander face",
      detail: "YuNet 5-landmark face detection",
      score: clamp(Number(face.score ?? 0), 0, 1),
      box,
      mode: "blur",
    });
  }

  // Stage 1: RF-DETR Nano Vehicles, Bystanders, and Road Objects
  for (const det of rfdetrDetections) {
    const label = String(det.label || "object");
    const rawBox = {
      x0: det.box?.xmin ?? det.box?.x0 ?? 0,
      y0: det.box?.ymin ?? det.box?.y0 ?? 0,
      x1: det.box?.xmax ?? det.box?.x1 ?? 0,
      y1: det.box?.ymax ?? det.box?.y1 ?? 0,
    };
    const box = padClampBox(rawBox, imgW, imgH, 0, 0);
    let category = "road_object";
    let defaultMode = "none";
    let detail = "RF-DETR road context object";
    if (VEHICLE_LABELS.has(label)) {
      category = "vehicle";
      defaultMode = "none";
      detail = "RF-DETR vehicle (toggle to redact whole vehicle)";
    } else if (label === "person") {
      category = "bystander";
      defaultMode = "blur";
      detail = "RF-DETR bystander silhouette";
    }
    regions.push({
      id: `det-${seq++}`,
      stage: "rf-detr",
      category,
      label: label.charAt(0).toUpperCase() + label.slice(1),
      detail,
      score: clamp(Number(det.score ?? 0), 0, 1),
      box,
      mode: defaultMode,
    });
  }

  // Preserve user-painted manual privacy zones across re-sweeps
  for (const m of existingManual) {
    regions.push({ ...m });
  }

  regions.sort((a, b) => {
    const oa = REGION_CATEGORIES[a.category]?.order ?? 99;
    const ob = REGION_CATEGORIES[b.category]?.order ?? 99;
    if (oa !== ob) return oa - ob;
    return (b.score ?? 0) - (a.score ?? 0);
  });

  return regions;
}

/**
 * Separable 2-pass box blur (applied twice to approximate a smooth Gaussian kernel) restricted to [x0, y0, x1, y1].
 */
function gaussianBlurRectInPlace(rgba, width, height, x0, y0, x1, y1, radius) {
  const r = clamp(Math.round(radius), 2, 36);
  const rw = x1 - x0;
  const rh = y1 - y0;
  if (rw <= 1 || rh <= 1) return;

  // Copy local patch with clamping halo so edges never bleed unblurred borders
  const patch = new Uint8ClampedArray(rw * rh * 4);
  for (let py = 0; py < rh; py++) {
    const srcOff = ((y0 + py) * width + x0) * 4;
    patch.set(rgba.subarray(srcOff, srcOff + rw * 4), py * rw * 4);
  }
  const temp = new Uint8ClampedArray(rw * rh * 4);

  const blurPass = (src, dst) => {
    // Horizontal pass
    for (let y = 0; y < rh; y++) {
      const row = y * rw;
      let sr = 0, sg = 0, sb = 0, sa = 0;
      const win = r * 2 + 1;
      for (let k = -r; k <= r; k++) {
        const cx = clamp(k, 0, rw - 1);
        const i = (row + cx) * 4;
        sr += src[i]; sg += src[i + 1]; sb += src[i + 2]; sa += src[i + 3];
      }
      for (let x = 0; x < rw; x++) {
        const oi = (row + x) * 4;
        temp[oi] = Math.round(sr / win);
        temp[oi + 1] = Math.round(sg / win);
        temp[oi + 2] = Math.round(sb / win);
        temp[oi + 3] = Math.round(sa / win);
        const outX = clamp(x - r, 0, rw - 1);
        const inX = clamp(x + r + 1, 0, rw - 1);
        const iOut = (row + outX) * 4;
        const iIn = (row + inX) * 4;
        sr += src[iIn] - src[iOut];
        sg += src[iIn + 1] - src[iOut + 1];
        sb += src[iIn + 2] - src[iOut + 2];
        sa += src[iIn + 3] - src[iOut + 3];
      }
    }
    // Vertical pass
    for (let x = 0; x < rw; x++) {
      let sr = 0, sg = 0, sb = 0, sa = 0;
      const win = r * 2 + 1;
      for (let k = -r; k <= r; k++) {
        const cy = clamp(k, 0, rh - 1);
        const i = (cy * rw + x) * 4;
        sr += temp[i]; sg += temp[i + 1]; sb += temp[i + 2]; sa += temp[i + 3];
      }
      for (let y = 0; y < rh; y++) {
        const oi = (y * rw + x) * 4;
        dst[oi] = Math.round(sr / win);
        dst[oi + 1] = Math.round(sg / win);
        dst[oi + 2] = Math.round(sb / win);
        dst[oi + 3] = Math.round(sa / win);
        const outY = clamp(y - r, 0, rh - 1);
        const inY = clamp(y + r + 1, 0, rh - 1);
        const iOut = (outY * rw + x) * 4;
        const iIn = (inY * rw + x) * 4;
        sr += temp[iIn] - temp[iOut];
        sg += temp[iIn + 1] - temp[iOut + 1];
        sb += temp[iIn + 2] - temp[iOut + 2];
        sa += temp[iIn + 3] - temp[iOut + 3];
      }
    }
  };

  // Two box passes closely approximate a Gaussian kernel
  blurPass(patch, patch);
  blurPass(patch, patch);

  for (let py = 0; py < rh; py++) {
    const dstOff = ((y0 + py) * width + x0) * 4;
    rgba.set(patch.subarray(py * rw * 4, (py + 1) * rw * 4), dstOff);
  }
}

/** Block-average mosaic pixelation restricted to [x0, y0, x1, y1]. */
function pixelateRectInPlace(rgba, width, x0, y0, x1, y1, blockSize) {
  const bs = clamp(Math.round(blockSize), 4, 40);
  for (let by = y0; by < y1; by += bs) {
    const byEnd = Math.min(y1, by + bs);
    for (let bx = x0; bx < x1; bx += bs) {
      const bxEnd = Math.min(x1, bx + bs);
      let sr = 0, sg = 0, sb = 0, count = 0;
      for (let y = by; y < byEnd; y++) {
        let idx = (y * width + bx) * 4;
        for (let x = bx; x < bxEnd; x++) {
          sr += rgba[idx];
          sg += rgba[idx + 1];
          sb += rgba[idx + 2];
          count++;
          idx += 4;
        }
      }
      if (count === 0) continue;
      const ar = Math.round(sr / count);
      const ag = Math.round(sg / count);
      const ab = Math.round(sb / count);
      for (let y = by; y < byEnd; y++) {
        let idx = (y * width + bx) * 4;
        for (let x = bx; x < bxEnd; x++) {
          rgba[idx] = ar;
          rgba[idx + 1] = ag;
          rgba[idx + 2] = ab;
          rgba[idx + 3] = 255;
          idx += 4;
        }
      }
    }
  }
}

/** Solid archival matte black bar restricted to [x0, y0, x1, y1]. */
function solidBarRectInPlace(rgba, width, x0, y0, x1, y1) {
  for (let y = y0; y < y1; y++) {
    let idx = (y * width + x0) * 4;
    for (let x = x0; x < x1; x++) {
      rgba[idx] = 17;
      rgba[idx + 1] = 19;
      rgba[idx + 2] = 24;
      rgba[idx + 3] = 255;
      idx += 4;
    }
  }
}

/**
 * Pure pixel-level redaction engine. Returns a fresh redacted Uint8ClampedArray copy
 * without mutating srcRgba, supporting Mosaic Pixelate, Gaussian Blur, Solid Black Bar, and Keep.
 */
export function applyRedactionsToRgba(srcRgba, width, height, regions = [], options = {}) {
  const out = new Uint8ClampedArray(srcRgba);
  const strength = clamp(Number(options.strength ?? 12), 4, 32);
  const padPx = clamp(Math.round(Number(options.padPx ?? 2)), 0, 20);
  let appliedCount = 0;
  let redactedPixels = 0;

  for (const reg of regions) {
    if (!reg || reg.mode === "none" || !reg.box) continue;
    const x0 = clamp(Math.floor(reg.box.x0 - padPx), 0, width - 1);
    const y0 = clamp(Math.floor(reg.box.y0 - padPx), 0, height - 1);
    const x1 = clamp(Math.ceil(reg.box.x1 + padPx), x0 + 1, width);
    const y1 = clamp(Math.ceil(reg.box.y1 + padPx), y0 + 1, height);
    if (x1 <= x0 || y1 <= y0) continue;

    if (reg.mode === "pixelate") {
      pixelateRectInPlace(out, width, x0, y0, x1, y1, strength);
    } else if (reg.mode === "blur") {
      gaussianBlurRectInPlace(out, width, height, x0, y0, x1, y1, Math.max(4, Math.round(strength * 0.9)));
    } else if (reg.mode === "bar") {
      solidBarRectInPlace(out, width, x0, y0, x1, y1);
    } else {
      continue;
    }
    appliedCount++;
    redactedPixels += (x1 - x0) * (y1 - y0);
  }

  return {
    rgba: out,
    appliedCount,
    redactedCoveragePct: Math.min(100, Math.round((redactedPixels / Math.max(1, width * height)) * 1000) / 10),
  };
}

/**
 * OWASP-safe text sanitizer for exported JSON/CSV audit manifests:
 * strips NUL/control chars, collapses line breaks, and neutralizes spreadsheet formula prefixes (=, +, -, @).
 */
export function sanitizeManifestText(value) {
  const cleaned = String(value ?? "")
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, " ")
    .replace(/[\r\n\t\s]+/g, " ")
    .trim();
  if (/^[=+\-@]/.test(cleaned)) {
    return `'${cleaned}`;
  }
  return cleaned;
}

/**
 * Build a deterministic, OWASP-safe redaction audit manifest JSON string documenting
 * zero-EXIF re-encoding, model versions, timings, numeric integrity, and every redacted region.
 */
export function buildRedactionManifestJson({
  sceneName,
  sourceKind,
  width,
  height,
  strength,
  padPx,
  includeOcrText = false,
  rfdetrMeta = {},
  ocrMeta = {},
  yunetMeta = {},
  regions = [],
  nanCount = 0,
}) {
  const active = regions.filter((r) => r.mode && r.mode !== "none");
  const byCategory = {};
  for (const r of active) {
    byCategory[r.category] = (byCategory[r.category] || 0) + 1;
  }

  const payload = {
    schema: "webai.street-blur-redaction-manifest.v1",
    generatedAt: new Date().toISOString(),
    privacyGuarantees: {
      processingLocation: "100% client-side in-browser Web Workers (zero network uploads)",
      exifStrippedByCanvasReencode: true,
      gpsMetadataPreserved: false,
      ocrTextOmittedForPrivacy: !includeOcrText,
    },
    image: {
      name: sanitizeManifestText(sceneName || "street-scene"),
      sourceKind: sanitizeManifestText(sourceKind || "procedural"),
      width: Math.round(Number(width) || 0),
      height: Math.round(Number(height) || 0),
    },
    redactionSettings: {
      intensityPx: clamp(Number(strength ?? 12), 4, 32),
      paddingPx: clamp(Number(padPx ?? 2), 0, 20),
    },
    models: {
      stage1ObjectDetector: {
        id: RFDETR_MODEL_ID,
        license: RFDETR_LICENSE,
        runtime: `Transformers.js ${RFDETR_TRANSFORMERS_VERSION} (isolated rfdetr-worker.js)`,
        device: sanitizeManifestText(rfdetrMeta.device || "pending"),
        dtype: sanitizeManifestText(rfdetrMeta.dtype || "pending"),
        inferMs: Number.isFinite(rfdetrMeta.inferMs) ? Math.round(rfdetrMeta.inferMs) : null,
      },
      stage2TextAndPlateOcr: {
        detId: PPOCRV6_DET_MODEL_ID,
        recId: PPOCRV6_REC_MODEL_ID,
        license: PPOCRV6_LICENSE,
        runtime: `ONNX Runtime Web ${PPOCRV6_ORT_VERSION} CPU WASM`,
        detMs: Number.isFinite(ocrMeta.detMs) ? Math.round(ocrMeta.detMs) : null,
        recMs: Number.isFinite(ocrMeta.recMs) ? Math.round(ocrMeta.recMs) : null,
      },
      stage3FaceDetector: {
        id: YUNET_MODEL_ID,
        license: YUNET_LICENSE,
        runtime: `ONNX Runtime Web ${PPOCRV6_ORT_VERSION} CPU WASM`,
        inferMs: Number.isFinite(yunetMeta.inferMs) ? Math.round(yunetMeta.inferMs) : null,
      },
    },
    summary: {
      totalDetectedRegions: regions.length,
      activeRedactedRegions: active.length,
      redactedByCategory: byCategory,
    },
    integrity: {
      nanCount: Math.max(0, Math.round(Number(nanCount) || 0)),
    },
    regions: regions.map((r) => ({
      id: sanitizeManifestText(r.id),
      stage: sanitizeManifestText(r.stage),
      category: sanitizeManifestText(r.category),
      mode: sanitizeManifestText(r.mode),
      score: Math.round(clamp(Number(r.score ?? 0), 0, 1) * 1000) / 1000,
      label:
        includeOcrText || r.stage !== "pp-ocrv6"
          ? sanitizeManifestText(r.label)
          : `[REDACTED ${String(r.category || "text").toUpperCase()}]`,
      box: {
        x0: Math.round(r.box.x0),
        y0: Math.round(r.box.y0),
        x1: Math.round(r.box.x1),
        y1: Math.round(r.box.y1),
      },
    })),
  };

  return JSON.stringify(payload, null, 2);
}
