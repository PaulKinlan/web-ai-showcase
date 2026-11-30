// Pure, browser-free deterministic core for Portrait Studio — Hair-Strand Matting &
// ICAO Passport / Badge Lab (/showcases/portrait-studio/, standalone PWA: portrait.webai.show).
//
// Zero DOM dependencies — 100% unit-testable in Node and shared by app.js + trimap-worker.js.
// Chains 3 core CPU WASM models (32.30 MB base) + optional Stage 1b biometric audit (+7.27 MB):
//   Stage 1:  opencv/face_detection_yunet (0.23 MB fp32, onnxruntime-web 1.21.0, MIT)
//   Stage 1b: opencv/face_image_quality_assessment_ediffiqa (7.27 MB fp32, onnxruntime-web 1.21.0, Apache-2.0)
//   Stage 2:  BritishWerewolf/U-2-Netp (4.57 MB fp32, onnxruntime-web 1.21.0, Apache-2.0)
//   Stage 3:  Xenova/vitmatte-small-distinctions-646 (27.50 MB q8, Transformers.js 3.7.5, Apache-2.0)

export const YUNET_MODEL_ID = "opencv/face_detection_yunet";
export const YUNET_MODEL_FILE = "face_detection_yunet_2023mar.onnx";
export const YUNET_SIZE_MB = 0.23;
export const YUNET_DTYPE = "fp32";
export const YUNET_RUNTIME = "onnxruntime-web";
export const YUNET_LICENSE = "MIT";

export const EDIFFIQA_MODEL_ID = "opencv/face_image_quality_assessment_ediffiqa";
export const EDIFFIQA_MODEL_FILE = "ediffiqa_tiny_jun2024.onnx";
export const EDIFFIQA_CATALOG_SIZE_MB = 7.0;
export const EDIFFIQA_BINARY_SIZE_MB = 7.27;
export const EDIFFIQA_DTYPE = "fp32";
export const EDIFFIQA_RUNTIME = "onnxruntime-web";
export const EDIFFIQA_LICENSE = "Apache-2.0";
export const EDIFFIQA_INPUT_SIZE = 112;

export const U2NETP_MODEL_ID = "BritishWerewolf/U-2-Netp";
export const U2NETP_MODEL_FILE = "onnx/model.onnx";
export const U2NETP_SIZE_MB = 4.57;
export const U2NETP_DTYPE = "fp32";
export const U2NETP_RUNTIME = "onnxruntime-web";
export const U2NETP_LICENSE = "Apache-2.0";
export const U2NETP_INPUT_SIZE = 320;

export const VITMATTE_UPSTREAM_ID = "hustvl/vitmatte-small-distinctions-646";
export const VITMATTE_MODEL_ID = "Xenova/vitmatte-small-distinctions-646";
export const VITMATTE_SIZE_MB = 27.5;
export const VITMATTE_DTYPE = "q8";
export const VITMATTE_RUNTIME = "transformers.js";
export const VITMATTE_LICENSE = "Apache-2.0";

export const BASE_PACK_SIZE_MB = Number(
  (YUNET_SIZE_MB + U2NETP_SIZE_MB + VITMATTE_SIZE_MB).toFixed(2),
); // 32.30
export const FULL_AUDIT_PACK_SIZE_MB = Number(
  (BASE_PACK_SIZE_MB + EDIFFIQA_BINARY_SIZE_MB).toFixed(2),
); // 39.57

export const MODEL_DEVICE = "wasm";
export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
export const PRINT_SHEET_DPI = 300;
export const PRINT_SHEET_WIDTH_PX = 1200; // 4 in @ 300 DPI
export const PRINT_SHEET_HEIGHT_PX = 1800; // 6 in @ 300 DPI

export const TRIMAP_BG = 0;
export const TRIMAP_UNKNOWN = 128;
export const TRIMAP_FG = 255;

export const DEFAULT_UNKNOWN_BAND_PX = 16;
export const DEFAULT_FEATHER_PX = 1.0;
export const DEFAULT_BRUSH_RADIUS_PX = 18;
export const DEFAULT_SALIENCY_THRESHOLD = 126;

/**
 * Verified rights-cleared local portrait plates strictly referencing ledgered files in
 * media/assets/ (see media/manifest.json & image-provenance/ledger.json). Zero new raster photos.
 */
export const PORTRAIT_PRESETS = Object.freeze([
  Object.freeze({
    id: "face-woman-cup",
    label: "Daylight Headshot",
    subtitle: "Fine flyaway hair",
    src: "../../media/assets/face-woman-cup.webp",
    fallbackSrc: "../../media/assets/face-woman-cup.jpg",
    repoPath: "media/assets/face-woman-cup.jpg",
    width: 1280,
    height: 1280,
    creator: "Basile Morin",
    license: "CC-BY-SA-4.0",
    licenseName: "CC BY-SA 4.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Smiling_woman_holding_a_cup_of_beer.jpg",
    attribution:
      "Basile Morin — Smiling woman holding a cup of beer.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    alt: "Daylight outdoor headshot of a smiling woman with fine flyaway hair strands",
    depictsIdentifiablePerson: true,
  }),
  Object.freeze({
    id: "face-young-woman",
    label: "Curly Hair Crown",
    subtitle: "Dense curls & foliage",
    src: "../../media/assets/face-young-woman.webp",
    fallbackSrc: "../../media/assets/face-young-woman.jpg",
    repoPath: "media/assets/face-young-woman.jpg",
    width: 1280,
    height: 850,
    creator: "Graham Crumb",
    license: "CC-BY-SA-3.0",
    licenseName: "CC BY-SA 3.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Smiling_Woman_(Imagicity_852).jpg",
    attribution:
      "Graham Crumb — Smiling Woman (Imagicity 852).jpg — via Wikimedia Commons — CC BY-SA 3.0",
    alt:
      "Close-up daylight portrait of a smiling woman with textured curly hair against dark foliage",
    depictsIdentifiablePerson: true,
  }),
  Object.freeze({
    id: "portrait-person",
    label: "1940s Tilted Studio",
    subtitle: "Eye-roll leveling test",
    src: "../../media/assets/portrait-person.webp",
    fallbackSrc: "../../media/assets/portrait-person.jpg",
    repoPath: "media/assets/portrait-person.jpg",
    width: 1000,
    height: 722,
    creator: "Jones, W. A.",
    license: "Public-Domain",
    licenseName: "Public domain",
    sourceUrl:
      "https://commons.wikimedia.org/wiki/File%3AStateLibQld_2_139795_Young_woman_wearing_a_skirt_and_striped_cardigan%2C_reclining_on_a_chair_for_a_studio_portrait%2C_1940-1950.jpg",
    attribution:
      "Jones, W. A. — StateLibQld 2 139795 studio portrait, 1940-1950 — via Wikimedia Commons — Public domain",
    alt:
      "Vintage 1940s black-and-white studio portrait of a young woman reclining with tilted head",
    depictsIdentifiablePerson: true,
  }),
  Object.freeze({
    id: "face-man-delhi",
    label: "Close-Up Beard",
    subtitle: "Tight headroom audit",
    src: "../../media/assets/face-man-delhi.webp",
    fallbackSrc: "../../media/assets/face-man-delhi.jpg",
    repoPath: "media/assets/face-man-delhi.jpg",
    width: 1067,
    height: 1600,
    creator: "Jorge Royan",
    license: "CC-BY-SA-3.0",
    licenseName: "CC BY-SA 3.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:India_-_Delhi_man_-_4579.jpg",
    attribution:
      "Jorge Royan — India - Delhi man - 4579.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    alt: "Close-up portrait of an older man with detailed grey beard and orange turban",
    depictsIdentifiablePerson: true,
  }),
  Object.freeze({
    id: "old-portrait-logger",
    label: "1906 Vintage Plate",
    subtitle: "Low-res print audit",
    src: "../../media/assets/old-portrait-logger.webp",
    fallbackSrc: "../../media/assets/old-portrait-logger.jpg",
    repoPath: "media/assets/old-portrait-logger.jpg",
    width: 249,
    height: 249,
    creator: "B. A. Haldane (1906)",
    license: "Public-Domain",
    licenseName: "Public domain (U.S. National Archives, NARA 297530)",
    sourceUrl:
      "https://commons.wikimedia.org/wiki/File:%22Sam%22_a_white_man._A_logger_at_Howkan,_Alaska._Taken_by_B.A._Haldane,_1906_-_NARA_-_297530.jpg",
    attribution: "B. A. Haldane, 1906 — NARA 297530, via Wikimedia Commons — Public domain",
    alt: "1906 aged monochrome portrait of Sam, a logger at Howkan, Alaska",
    depictsIdentifiablePerson: true,
  }),
]);

/**
 * Standard biometric passport & editorial badge framing specifications.
 * All ratios are normalized to output frame height (0 = top edge, 1 = bottom edge).
 */
export const DOCUMENT_PRESETS = Object.freeze([
  Object.freeze({
    id: "us-passport",
    label: 'US 2×2"',
    fullName: "US Passport 2×2 in (51×51 mm)",
    dimsLabel: "51×51 mm · 600×600 px",
    aspect: 1,
    workWidth: 512,
    workHeight: 512,
    exportWidth: 600,
    exportHeight: 600,
    printTileWidth: 540, // slight 4x6 safe margin for 2x3 = 6 tiles w/ trim ticks
    printTileHeight: 540,
    printExactPx: { w: 600, h: 600 },
    targetEyeY: 0.39,
    eyeBandMin: 0.31,
    eyeBandMax: 0.44,
    targetHeadHeight: 0.59,
    headHeightMin: 0.5,
    headHeightMax: 0.69,
    headroomMin: 0.08,
    headroomMax: 0.2,
    strictWhiteBackdrop: true,
  }),
  Object.freeze({
    id: "eu-icao",
    label: "EU 35×45 mm",
    fullName: "EU / ICAO 35×45 mm Passport",
    dimsLabel: "35×45 mm · 413×531 px",
    aspect: 35 / 45,
    workWidth: 398,
    workHeight: 512,
    exportWidth: 413,
    exportHeight: 531,
    printTileWidth: 413,
    printTileHeight: 531,
    printExactPx: { w: 413, h: 531 },
    targetEyeY: 0.42,
    eyeBandMin: 0.36,
    eyeBandMax: 0.48,
    targetHeadHeight: 0.72,
    headHeightMin: 0.66,
    headHeightMax: 0.8,
    headroomMin: 0.06,
    headroomMax: 0.16,
    strictWhiteBackdrop: true,
  }),
  Object.freeze({
    id: "press-badge",
    label: "Press Badge",
    fullName: "Press / Conference ID Badge (3:4)",
    dimsLabel: "45×60 mm · 531×709 px",
    aspect: 0.75,
    workWidth: 384,
    workHeight: 512,
    exportWidth: 531,
    exportHeight: 709,
    printTileWidth: 531,
    printTileHeight: 709,
    printExactPx: { w: 531, h: 709 },
    targetEyeY: 0.38,
    eyeBandMin: 0.3,
    eyeBandMax: 0.46,
    targetHeadHeight: 0.54,
    headHeightMin: 0.42,
    headHeightMax: 0.66,
    headroomMin: 0.08,
    headroomMax: 0.24,
    strictWhiteBackdrop: false,
  }),
  Object.freeze({
    id: "icao-bio",
    label: "ICAO Biometric",
    fullName: "ICAO Doc 9303 Full-Frontal (7:9)",
    dimsLabel: "35×45 mm · 420×540 px",
    aspect: 7 / 9,
    workWidth: 398,
    workHeight: 512,
    exportWidth: 420,
    exportHeight: 540,
    printTileWidth: 420,
    printTileHeight: 540,
    printExactPx: { w: 420, h: 540 },
    targetEyeY: 0.43,
    eyeBandMin: 0.38,
    eyeBandMax: 0.48,
    targetHeadHeight: 0.74,
    headHeightMin: 0.7,
    headHeightMax: 0.8,
    headroomMin: 0.05,
    headroomMax: 0.14,
    strictWhiteBackdrop: true,
  }),
]);

/**
 * Print-room studio backdrop swatches (zero raw hex literals — RGB tuples + CSS rgb()).
 */
export const BACKDROP_SWATCHES = Object.freeze([
  Object.freeze({
    id: "pure-white",
    label: "Pure White",
    note: "ICAO / US",
    kind: "solid",
    rgb: Object.freeze([255, 255, 255]),
    icaoCompliant: true,
  }),
  Object.freeze({
    id: "studio-neutral",
    label: "Studio Neutral",
    note: "EU light grey",
    kind: "solid",
    rgb: Object.freeze([232, 234, 237]),
    icaoCompliant: true,
  }),
  Object.freeze({
    id: "passport-cream",
    label: "Passport Cream",
    note: "Warm paper",
    kind: "solid",
    rgb: Object.freeze([247, 244, 236]),
    icaoCompliant: true,
  }),
  Object.freeze({
    id: "editorial-slate",
    label: "Editorial Slate",
    note: "Press / Badge",
    kind: "gradient",
    topRgb: Object.freeze([78, 86, 102]),
    bottomRgb: Object.freeze([42, 48, 60]),
    rgb: Object.freeze([60, 67, 81]),
    icaoCompliant: false,
  }),
  Object.freeze({
    id: "alpha",
    label: "Alpha",
    note: "Transparent",
    kind: "alpha",
    rgb: Object.freeze([242, 239, 232]),
    icaoCompliant: false,
  }),
]);

export function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return n < min ? min : n > max ? max : n;
}

export function rgbCss(rgb) {
  const r = clamp(Math.round(rgb?.[0] ?? 0), 0, 255);
  const g = clamp(Math.round(rgb?.[1] ?? 0), 0, 255);
  const b = clamp(Math.round(rgb?.[2] ?? 0), 0, 255);
  return `rgb(${r} ${g} ${b})`;
}

export function getDocumentPreset(id) {
  return DOCUMENT_PRESETS.find((p) => p.id === id) || DOCUMENT_PRESETS[0];
}

export function getBackdropSwatch(id) {
  return BACKDROP_SWATCHES.find((b) => b.id === id) || BACKDROP_SWATCHES[0];
}

/**
 * Compute YuNet aspect-preserving padded dimensions inside 640x640 (multiples of 32).
 */
export function computeYuNetInputLayout(origWidth, origHeight, maxSide = 640) {
  const w = Math.max(1, Math.round(Number(origWidth) || 0));
  const h = Math.max(1, Math.round(Number(origHeight) || 0));
  const limit = clamp(Math.round(Number(maxSide) || 640), 160, 640);
  const scale = limit / Math.max(w, h);
  const scaledW = Math.max(1, Math.min(640, Math.round(w * scale)));
  const scaledH = Math.max(1, Math.min(640, Math.round(h * scale)));
  return {
    origW: w,
    origH: h,
    scaledW,
    scaledH,
    padW: 640,
    padH: 640,
    scaleX: scaledW / w,
    scaleY: scaledH / h,
  };
}

/**
 * Compute U-2-Netp 320x320 aspect-preserving right/bottom letterbox layout.
 */
export function computeU2NetLayout(origWidth, origHeight, targetSize = U2NETP_INPUT_SIZE) {
  const w = Math.max(1, Math.round(Number(origWidth) || 0));
  const h = Math.max(1, Math.round(Number(origHeight) || 0));
  const size = Math.max(32, Math.round(Number(targetSize) || U2NETP_INPUT_SIZE));
  const scale = Math.min(size / w, size / h);
  const drawW = Math.max(1, Math.min(size, Math.round(w * scale)));
  const drawH = Math.max(1, Math.min(size, Math.round(h * scale)));
  return {
    origW: w,
    origH: h,
    targetSize: size,
    drawW,
    drawH,
    padRight: size - drawW,
    padBottom: size - drawH,
  };
}

/**
 * Select the primary portrait subject face when YuNet returns one or more detections.
 * Favors prominent, centered, high-confidence faces.
 */
export function selectPrimaryFace(faces, imgW = 1, imgH = 1) {
  if (!Array.isArray(faces) || faces.length === 0) return null;
  let best = faces[0];
  let bestRank = -1;
  const cx = imgW * 0.5;
  const cy = imgH * 0.45;
  const diag = Math.hypot(imgW, imgH) || 1;
  for (const face of faces) {
    const box = face?.box || { x: 0, y: 0, w: 0, h: 0 };
    const area = Math.max(1, box.w * box.h);
    const fcx = box.x + box.w * 0.5;
    const fcy = box.y + box.h * 0.5;
    const centerDist = Math.hypot(fcx - cx, fcy - cy) / diag;
    const score = clamp(face?.score ?? 0.5, 0.01, 1);
    const rank = score * Math.sqrt(area) * (1 - clamp(centerDist * 0.35, 0, 0.35));
    if (rank > bestRank) {
      bestRank = rank;
      best = face;
    }
  }
  return best;
}

/**
 * Extract 5-landmark geometry from a YuNet detection (computes fallback if geometry absent).
 */
export function extractFaceGeometry(face) {
  if (!face) return null;
  if (face.geometry && face.geometry.eyeMidpoint) {
    return face.geometry;
  }
  const lms = Array.isArray(face.landmarks) ? face.landmarks : [];
  if (lms.length < 5) {
    const b = face.box || { x: 0, y: 0, w: 100, h: 120 };
    return {
      eyeMidpoint: { x: b.x + b.w * 0.5, y: b.y + b.h * 0.36 },
      mouthMidpoint: { x: b.x + b.w * 0.5, y: b.y + b.h * 0.74 },
      interOcularPx: b.w * 0.42,
      mouthWidthPx: b.w * 0.36,
      eyeToMouthPx: b.h * 0.38,
      rollRad: 0,
      rollDeg: 0,
      yawRatio: 0,
      poseLabel: "Frontal",
      boxAreaPx: b.w * b.h,
    };
  }
  const [rightEye, leftEye, nose, rightMouth, leftMouth] = lms;
  const dx = leftEye.x - rightEye.x;
  const dy = leftEye.y - rightEye.y;
  const interOcularPx = Math.hypot(dx, dy);
  const rollRad = Math.atan2(dy, dx);
  const rollDeg = (rollRad * 180) / Math.PI;
  const eyeMidpoint = {
    x: (rightEye.x + leftEye.x) * 0.5,
    y: (rightEye.y + leftEye.y) * 0.5,
  };
  const mouthMidpoint = {
    x: (rightMouth.x + leftMouth.x) * 0.5,
    y: (rightMouth.y + leftMouth.y) * 0.5,
  };
  const eyeToMouthPx = Math.hypot(
    mouthMidpoint.x - eyeMidpoint.x,
    mouthMidpoint.y - eyeMidpoint.y,
  );
  const ux = interOcularPx > 1e-4 ? dx / interOcularPx : 1;
  const uy = interOcularPx > 1e-4 ? dy / interOcularPx : 0;
  const yawRatio = interOcularPx > 1e-4
    ? ((nose.x - eyeMidpoint.x) * ux + (nose.y - eyeMidpoint.y) * uy) / interOcularPx
    : 0;
  let poseLabel = "Frontal";
  if (Math.abs(yawRatio) >= 0.35) poseLabel = yawRatio > 0 ? "Turned left" : "Turned right";
  else if (Math.abs(yawRatio) >= 0.16) poseLabel = yawRatio > 0 ? "Slight left" : "Slight right";
  return {
    eyeMidpoint,
    mouthMidpoint,
    interOcularPx,
    mouthWidthPx: Math.hypot(leftMouth.x - rightMouth.x, leftMouth.y - rightMouth.y),
    eyeToMouthPx,
    rollRad,
    rollDeg,
    yawRatio,
    poseLabel,
    boxAreaPx: face.box ? Math.max(0, face.box.w) * Math.max(0, face.box.h) : 0,
  };
}

/**
 * Transform a 2D point from source image coordinates into the aligned/leveled working portrait frame.
 */
export function projectSourcePoint(pt, transform) {
  const dx = pt.x - transform.centerX;
  const dy = pt.y - transform.centerY;
  const c = Math.cos(transform.angleRad);
  const s = Math.sin(transform.angleRad);
  const rx = dx * c - dy * s;
  const ry = dx * s + dy * c;
  return {
    x: transform.targetX + rx * transform.scale,
    y: transform.targetY + ry * transform.scale,
  };
}

/**
 * Compute eye-leveling + ICAO framing similarity transform mapping the raw source image
 * into the target document working frame (workWidth x workHeight).
 *
 * When `face` is null (e.g., before Stage 1 runs), returns an aspect-preserving cover framing.
 */
export function computePortraitFraming(
  face,
  srcW,
  srcH,
  docPreset,
  {
    autoLevel = true,
    manualRollDeg = 0,
    zoom = 1.0,
    panX = 0,
    panY = 0,
  } = {},
) {
  const preset = typeof docPreset === "string"
    ? getDocumentPreset(docPreset)
    : (docPreset || DOCUMENT_PRESETS[0]);
  const w = preset.workWidth;
  const h = preset.workHeight;
  const sw = Math.max(1, Number(srcW) || w);
  const sh = Math.max(1, Number(srcH) || h);
  const safeZoom = clamp(zoom, 0.65, 1.65);
  const safeManualRoll = clamp(manualRollDeg, -20, 20);
  const safePanX = clamp(panX, -0.35, 0.35);
  const safePanY = clamp(panY, -0.35, 0.35);

  if (!face) {
    const coverScale = Math.max(w / sw, h / sh) * safeZoom;
    const angleRad = (safeManualRoll * Math.PI) / 180;
    return {
      hasFace: false,
      workW: w,
      workH: h,
      centerX: sw * 0.5,
      centerY: sh * 0.5,
      targetX: w * (0.5 + safePanX),
      targetY: h * (0.5 + safePanY),
      scale: coverScale,
      angleRad,
      detectedRollDeg: 0,
      appliedRollDeg: safeManualRoll,
      residualRollDeg: safeManualRoll,
      projected: null,
    };
  }

  const geom = extractFaceGeometry(face);
  const box = face.box || { x: sw * 0.25, y: sh * 0.15, w: sw * 0.5, h: sh * 0.55 };

  // Estimate anatomical crown-to-chin head height in source pixels using both YuNet box height
  // and landmark eye-to-mouth spacing (crown sits ~0.48*head above eyes; chin ~0.52*head below eyes).
  const estHeadFromBox = box.h * 1.24;
  const estHeadFromLandmarks = geom.eyeToMouthPx > 6 ? geom.eyeToMouthPx * 2.95 : estHeadFromBox;
  const estHeadSrcPx = Math.max(
    16,
    estHeadFromBox * 0.58 + estHeadFromLandmarks * 0.42,
  );

  // Target scale places estimated head height onto preset.targetHeadHeight, clamped so tight
  // close-ups do not shrink into empty borders excessively.
  const idealScale = (h * preset.targetHeadHeight) / estHeadSrcPx;
  const minCoverScale = Math.min(w / sw, h / sh) * 0.85;
  const maxScale = Math.max(w / sw, h / sh) * 4.5;
  const scale = clamp(idealScale * safeZoom, minCoverScale, maxScale);

  const autoRollDeg = autoLevel ? -geom.rollDeg : 0;
  const appliedRollDeg = autoRollDeg + safeManualRoll;
  const angleRad = (appliedRollDeg * Math.PI) / 180;
  const residualRollDeg = geom.rollDeg + appliedRollDeg;

  const transform = {
    hasFace: true,
    workW: w,
    workH: h,
    centerX: geom.eyeMidpoint.x,
    centerY: geom.eyeMidpoint.y,
    targetX: w * (0.5 + safePanX),
    targetY: h * (preset.targetEyeY + safePanY),
    scale,
    angleRad,
    detectedRollDeg: Number(geom.rollDeg.toFixed(2)),
    appliedRollDeg: Number(appliedRollDeg.toFixed(2)),
    residualRollDeg: Number(residualRollDeg.toFixed(2)),
  };

  // Project 5 landmarks + crown/chin estimates into working portrait coordinates
  const landmarks = (face.landmarks || []).map((lm) => ({
    ...lm,
    ...projectSourcePoint(lm, transform),
  }));

  const eyeMid = projectSourcePoint(geom.eyeMidpoint, transform);
  const mouthMid = projectSourcePoint(geom.mouthMidpoint, transform);
  const headHeightPx = estHeadSrcPx * scale;
  const crownY = eyeMid.y - headHeightPx * 0.46;
  const chinY = eyeMid.y + headHeightPx * 0.54;
  const headWidthPx = Math.max(box.w * scale, headHeightPx * 0.72);

  // Measure whether the transformed source image leaves blank margin above the crown (tight source)
  const topEdgeInWork = projectSourcePoint({ x: geom.eyeMidpoint.x, y: 0 }, transform).y;
  const clippedCrown = topEdgeInWork > crownY + 2;

  return {
    ...transform,
    projected: {
      landmarks,
      eyeMid,
      mouthMid,
      crownY,
      chinY,
      headHeightPx,
      headWidthPx,
      eyeLineRatio: eyeMid.y / h,
      headHeightRatio: (chinY - crownY) / h,
      headroomRatio: crownY / h,
      centerOffsetRatio: (eyeMid.x - w * 0.5) / w,
      interOcularWorkPx: geom.interOcularPx * scale,
      yawRatio: geom.yawRatio,
      poseLabel: geom.poseLabel,
      clippedCrown,
      topEdgeInWork,
      score: face.score ?? 1,
    },
  };
}

/**
 * Compute similarity crop transform mapping source image -> 112x112 aligned face crop
 * for Stage 1b eDifFIQA biometric quality scoring.
 */
export function computeAlignedFaceCropTransform(face, outputSize = EDIFFIQA_INPUT_SIZE) {
  const size = Math.max(32, Math.round(Number(outputSize) || EDIFFIQA_INPUT_SIZE));
  const geom = extractFaceGeometry(face);
  const iod = Math.max(6, geom?.interOcularPx || (face?.box?.w || 64) * 0.42);
  const scale = (size * 0.34) / iod;
  return {
    outputSize: size,
    centerX: geom?.eyeMidpoint?.x ?? 0,
    centerY: geom?.eyeMidpoint?.y ?? 0,
    targetX: size * 0.5,
    targetY: size * 0.38,
    angleRad: -(geom?.rollRad ?? 0),
    scale,
  };
}

/**
 * Classify scalar eDifFIQA(T) biometric face quality score (0..1 range; typical 0.1..0.6).
 */
export function classifyBiometricQuality(score) {
  if (score == null || typeof score === "boolean" || score === "") {
    return { tier: "Not Run", tone: "muted", pct: 0, note: "Optional Stage 1b audit not run" };
  }
  const s = Number(score);
  if (!Number.isFinite(s)) {
    return { tier: "Not Run", tone: "muted", pct: 0, note: "Optional Stage 1b audit not run" };
  }
  const pct = clamp(Math.round(s * 100), 0, 100);
  if (s >= 0.42) {
    return {
      tier: "High Biometric Quality",
      tone: "good",
      pct,
      note: "Crisp focus, balanced lighting, and frontal geometry suitable for ID print.",
    };
  }
  if (s >= 0.26) {
    return {
      tier: "Usable Quality",
      tone: "accent",
      pct,
      note: "Acceptable facial detail; check glare or framing before final print.",
    };
  }
  if (s >= 0.14) {
    return {
      tier: "Marginal Quality",
      tone: "warn",
      pct,
      note: "Soft focus, harsh contrast, or head turn detected — consider retaking.",
    };
  }
  return {
    tier: "Low Biometric Quality",
    tone: "bad",
    pct,
    note: "Heavy blur, low resolution, or occlusion — likely rejected for biometric IDs.",
  };
}

/**
 * Evaluate full ICAO / US / EU / Press Badge compliance checklist from projected face telemetry.
 */
export function evaluateIcaoCompliance(
  framing,
  docPreset,
  backdropSwatch,
  ediffiqaScore = null,
) {
  const preset = typeof docPreset === "string"
    ? getDocumentPreset(docPreset)
    : (docPreset || DOCUMENT_PRESETS[0]);
  const backdrop = typeof backdropSwatch === "string"
    ? getBackdropSwatch(backdropSwatch)
    : (backdropSwatch || BACKDROP_SWATCHES[0]);

  if (!framing || !framing.hasFace || !framing.projected) {
    return {
      overall: "pending",
      passCount: 0,
      warnCount: 0,
      failCount: 0,
      totalChecks: 6,
      checks: [
        {
          id: "face",
          label: "Face & 5 Landmarks",
          status: "pending",
          value: "Awaiting YuNet",
          detail: "Run Portrait Studio to locate eye line and crown headroom.",
        },
      ],
    };
  }

  const p = framing.projected;
  const checks = [];

  // 1. Eye-line roll leveling
  const absRoll = Math.abs(framing.residualRollDeg);
  checks.push({
    id: "roll",
    label: "Eye-Line Level",
    status: absRoll <= 2.0 ? "pass" : absRoll <= 5.0 ? "warn" : "fail",
    value: `${framing.residualRollDeg >= 0 ? "+" : ""}${framing.residualRollDeg.toFixed(1)}°`,
    detail: `Detected ${framing.detectedRollDeg.toFixed(1)}° · target ≤ 2.0°`,
  });

  // 2. Eye-line vertical band
  const eyePct = p.eyeLineRatio * 100;
  const eyeMinPct = preset.eyeBandMin * 100;
  const eyeMaxPct = preset.eyeBandMax * 100;
  const eyeIn = p.eyeLineRatio >= preset.eyeBandMin && p.eyeLineRatio <= preset.eyeBandMax;
  const eyeNear = p.eyeLineRatio >= preset.eyeBandMin - 0.05 &&
    p.eyeLineRatio <= preset.eyeBandMax + 0.05;
  checks.push({
    id: "eyeline",
    label: "Eye-Line Band",
    status: eyeIn ? "pass" : eyeNear ? "warn" : "fail",
    value: `${eyePct.toFixed(0)}% from top`,
    detail: `Target ${eyeMinPct.toFixed(0)}–${eyeMaxPct.toFixed(0)}% from top`,
  });

  // 3. Head height ratio
  const headPct = p.headHeightRatio * 100;
  const headMinPct = preset.headHeightMin * 100;
  const headMaxPct = preset.headHeightMax * 100;
  const headIn = p.headHeightRatio >= preset.headHeightMin &&
    p.headHeightRatio <= preset.headHeightMax;
  const headNear = p.headHeightRatio >= preset.headHeightMin - 0.07 &&
    p.headHeightRatio <= preset.headHeightMax + 0.07;
  checks.push({
    id: "headsize",
    label: "Head Height",
    status: headIn ? "pass" : headNear ? "warn" : "fail",
    value: `${headPct.toFixed(0)}% of frame`,
    detail: `Target ${headMinPct.toFixed(0)}–${headMaxPct.toFixed(0)}% crown-to-chin`,
  });

  // 4. Crown headroom
  const roomPct = p.headroomRatio * 100;
  const roomIn = !p.clippedCrown && p.headroomRatio >= preset.headroomMin &&
    p.headroomRatio <= preset.headroomMax;
  const roomWarn = !p.clippedCrown && p.headroomRatio >= 0.02 &&
    p.headroomRatio <= preset.headroomMax + 0.07;
  checks.push({
    id: "headroom",
    label: "Crown Headroom",
    status: roomIn ? "pass" : roomWarn ? "warn" : "fail",
    value: p.clippedCrown ? "Cropped crown" : `${roomPct.toFixed(0)}% top margin`,
    detail: p.clippedCrown
      ? "Source photo cuts close to top of head — zoom out or retake with clearance"
      : `Target ${(preset.headroomMin * 100).toFixed(0)}–${
        (preset.headroomMax * 100).toFixed(0)
      }% clearance`,
  });

  // 5. Frontal centering & yaw
  const absCenter = Math.abs(p.centerOffsetRatio);
  const absYaw = Math.abs(p.yawRatio);
  const centeredOk = absCenter <= 0.05 && absYaw <= 0.18;
  const centeredWarn = absCenter <= 0.1 && absYaw <= 0.3;
  checks.push({
    id: "centering",
    label: "Center & Pose",
    status: centeredOk ? "pass" : centeredWarn ? "warn" : "fail",
    value: `${p.poseLabel} · ${(p.centerOffsetRatio * 100).toFixed(1)}%`,
    detail: "Eyes centered horizontally with neutral frontal pose",
  });

  // 6. Backdrop compliance
  const bgOk = !preset.strictWhiteBackdrop || backdrop.icaoCompliant;
  checks.push({
    id: "backdrop",
    label: "Backdrop Tone",
    status: bgOk ? "pass" : "warn",
    value: backdrop.label,
    detail: preset.strictWhiteBackdrop
      ? (bgOk
        ? "Uniform light passport backdrop"
        : "Switch to Pure White, Studio Neutral, or Passport Cream for official IDs")
      : "Any studio tone or alpha allowed for badge format",
  });

  // 7. Optional Stage 1b eDifFIQA biometric quality score
  if (Number.isFinite(ediffiqaScore)) {
    const q = classifyBiometricQuality(ediffiqaScore);
    checks.push({
      id: "biometric-iqa",
      label: "eDifFIQA Lighting/Sharpness",
      status: q.tone === "good" ? "pass" : q.tone === "bad" ? "fail" : "warn",
      value: `${ediffiqaScore.toFixed(3)} · ${q.tier.split(" ")[0]}`,
      detail: q.note,
    });
  }

  let passCount = 0;
  let warnCount = 0;
  let failCount = 0;
  for (const c of checks) {
    if (c.status === "pass") passCount += 1;
    else if (c.status === "warn") warnCount += 1;
    else if (c.status === "fail") failCount += 1;
  }

  const overall = failCount > 0 ? "fail" : warnCount > 0 ? "warn" : "pass";
  return {
    overall,
    passCount,
    warnCount,
    failCount,
    totalChecks: checks.length,
    checks,
  };
}

/**
 * White-flatten an RGBA buffer into tightly packed RGB Uint8Array (length = w * h * 3)
 * required by ViTMatte's RawImage(rgb, w, h, 3).
 */
export function rgbaToRgbUint8(rgba, width, height) {
  const total = width * height;
  const rgb = new Uint8Array(total * 3);
  for (let i = 0; i < total; i++) {
    const q = i * 4;
    const r3 = i * 3;
    const a = rgba[q + 3];
    if (a === 255) {
      rgb[r3] = rgba[q];
      rgb[r3 + 1] = rgba[q + 1];
      rgb[r3 + 2] = rgba[q + 2];
    } else {
      const af = a / 255;
      const inv = 255 * (1 - af);
      rgb[r3] = Math.round(rgba[q] * af + inv);
      rgb[r3 + 1] = Math.round(rgba[q + 1] * af + inv);
      rgb[r3 + 2] = Math.round(rgba[q + 2] * af + inv);
    }
  }
  return rgb;
}

/**
 * Bilinearly upsample U-2-Netp's 320x320 letterboxed Float32 saliency map
 * (active content in [0..drawW, 0..drawH]) to working portrait resolution (dstW x dstH).
 */
export function bilinearUpsampleSaliency(mask320, maskSide, drawW, drawH, dstW, dstH) {
  const out = new Uint8Array(dstW * dstH);
  const maxX = Math.max(0, drawW - 1);
  const maxY = Math.max(0, drawH - 1);
  const scaleX = dstW > 1 ? maxX / (dstW - 1) : 0;
  const scaleY = dstH > 1 ? maxY / (dstH - 1) : 0;

  for (let y = 0; y < dstH; y++) {
    const sy = y * scaleY;
    const y0 = Math.floor(sy);
    const y1 = Math.min(maxY, y0 + 1);
    const fy = sy - y0;
    const row0 = y0 * maskSide;
    const row1 = y1 * maskSide;
    const dstRow = y * dstW;

    for (let x = 0; x < dstW; x++) {
      const sx = x * scaleX;
      const x0 = Math.floor(sx);
      const x1 = Math.min(maxX, x0 + 1);
      const fx = sx - x0;

      const v00 = mask320[row0 + x0] || 0;
      const v10 = mask320[row0 + x1] || 0;
      const v01 = mask320[row1 + x0] || 0;
      const v11 = mask320[row1 + x1] || 0;

      const top = v00 + (v10 - v00) * fx;
      const bot = v01 + (v11 - v01) * fx;
      const val = clamp(top + (bot - top) * fy, 0, 1);
      out[dstRow + x] = Math.round(val * 255);
    }
  }
  return out;
}

// ── Exact O(W * H) 2D Euclidean Distance Transform (Felzenszwalb & Huttenlocher) ──

const EDT_INF = 1e12;

function edt1d(f, n, d, v, z) {
  let k = 0;
  v[0] = 0;
  z[0] = -EDT_INF;
  z[1] = EDT_INF;

  for (let q = 1; q < n; q++) {
    let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k -= 1;
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k += 1;
    v[k] = q;
    z[k] = s;
    z[k + 1] = EDT_INF;
  }

  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k += 1;
    const diff = q - v[k];
    d[q] = diff * diff + f[v[k]];
  }
}

/**
 * Exact 2D Euclidean distance transform from every pixel to the nearest pixel matching targetIsTruthy.
 */
export function euclideanDistanceToSet(binary, width, height, targetIsTruthy = true) {
  const total = width * height;
  const maxDim = Math.max(width, height);
  const grid = new Float64Array(total);
  let anyTarget = false;

  for (let i = 0; i < total; i++) {
    const match = targetIsTruthy ? binary[i] > 0 : binary[i] === 0;
    if (match) {
      grid[i] = 0;
      anyTarget = true;
    } else {
      grid[i] = EDT_INF;
    }
  }

  const out = new Float32Array(total);
  if (!anyTarget) {
    out.fill(maxDim * 2);
    return out;
  }

  const f = new Float64Array(maxDim);
  const d = new Float64Array(maxDim);
  const v = new Int32Array(maxDim);
  const z = new Float64Array(maxDim + 1);

  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) f[y] = grid[y * width + x];
    edt1d(f, height, d, v, z);
    for (let y = 0; y < height; y++) grid[y * width + x] = d[y];
  }

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) f[x] = grid[row + x];
    edt1d(f, width, d, v, z);
    for (let x = 0; x < width; x++) out[row + x] = Math.sqrt(Math.max(0, d[x]));
  }

  return out;
}

/**
 * Build a 3-tone portrait trimap (0 = BG, 128 = Unknown hair/edge band, 255 = FG)
 * from a U-2-Netp upsampled 8-bit saliency map via exact Euclidean erosion/dilation.
 */
export function buildTrimapFromSaliency(
  saliencyU8,
  width,
  height,
  {
    threshold = DEFAULT_SALIENCY_THRESHOLD,
    unknownBandPx = DEFAULT_UNKNOWN_BAND_PX,
    hairCrownBoost = 1.25,
  } = {},
) {
  const total = width * height;
  const thr = clamp(Math.round(Number(threshold) || DEFAULT_SALIENCY_THRESHOLD), 16, 240);
  const band = clamp(Number(unknownBandPx) || DEFAULT_UNKNOWN_BAND_PX, 4, 48);
  const erodeR = Math.max(2, band * 0.42);
  const dilateR = Math.max(3, band * 0.62);

  const binary = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    binary[i] = saliencyU8[i] >= thr ? 1 : 0;
  }

  const distToBg = euclideanDistanceToSet(binary, width, height, false);
  const distToFg = euclideanDistanceToSet(binary, width, height, true);
  const trimap = new Uint8Array(total);

  // Boost outer dilation gently in the upper 65% of the frame where flyaway hair strands live.
  const crownLimitY = Math.round(height * 0.65);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    const crownMul = y < crownLimitY ? hairCrownBoost : 1.0;
    const effDilate = dilateR * crownMul;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (binary[i] === 1) {
        trimap[i] = distToBg[i] > erodeR ? TRIMAP_FG : TRIMAP_UNKNOWN;
      } else {
        trimap[i] = distToFg[i] <= effDilate ? TRIMAP_UNKNOWN : TRIMAP_BG;
      }
    }
  }
  return trimap;
}

/**
 * Paint a capsule stroke onto a 3-tone trimap (0 BG / 128 Unknown / 255 FG).
 * Returns the count of pixels modified.
 */
export function paintTrimapStroke(trimap, width, height, x0, y0, x1, y1, radiusPx, value) {
  const val = value === TRIMAP_FG ? TRIMAP_FG : value === TRIMAP_BG ? TRIMAP_BG : TRIMAP_UNKNOWN;
  const r = clamp(Number(radiusPx) || DEFAULT_BRUSH_RADIUS_PX, 2, 80);
  const r2 = r * r;
  const minX = Math.max(0, Math.floor(Math.min(x0, x1) - r));
  const maxX = Math.min(width - 1, Math.ceil(Math.max(x0, x1) + r));
  const minY = Math.max(0, Math.floor(Math.min(y0, y1) - r));
  const maxY = Math.min(height - 1, Math.ceil(Math.max(y0, y1) + r));

  const dx = x1 - x0;
  const dy = y1 - y0;
  const segLen2 = dx * dx + dy * dy;
  let changed = 0;

  for (let y = minY; y <= maxY; y++) {
    const row = y * width;
    for (let x = minX; x <= maxX; x++) {
      let t = 0;
      if (segLen2 > 1e-6) {
        t = clamp(((x - x0) * dx + (y - y0) * dy) / segLen2, 0, 1);
      }
      const px = x0 + t * dx;
      const py = y0 + t * dy;
      const dist2 = (x - px) * (x - px) + (y - py) * (y - py);
      if (dist2 <= r2) {
        if (trimap[row + x] !== val) {
          trimap[row + x] = val;
          changed += 1;
        }
      }
    }
  }
  return changed;
}

/**
 * Compute trimap class ratios (FG / Unknown / BG) for studio diagnostics.
 */
export function summarizeTrimap(trimap) {
  const total = trimap?.length || 0;
  if (!total) return { fgPct: 0, unknownPct: 0, bgPct: 0 };
  let fg = 0;
  let unk = 0;
  let bg = 0;
  for (let i = 0; i < total; i++) {
    const v = trimap[i];
    if (v >= 200) fg += 1;
    else if (v <= 55) bg += 1;
    else unk += 1;
  }
  return {
    fgPct: Number(((fg / total) * 100).toFixed(1)),
    unknownPct: Number(((unk / total) * 100).toFixed(1)),
    bgPct: Number(((bg / total) * 100).toFixed(1)),
  };
}

/**
 * Separable edge-preserving box feather pass over an 8-bit alpha matte.
 */
export function featherAlphaMatte(alphaU8, width, height, featherPx = 0) {
  const rad = Math.round(clamp(Number(featherPx) || 0, 0, 4));
  if (rad <= 0) return new Uint8Array(alphaU8);
  const total = width * height;
  const tmp = new Float32Array(total);
  const out = new Uint8Array(total);
  const span = rad * 2 + 1;

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -rad; k <= rad; k++) {
        const sx = x + k < 0 ? 0 : x + k >= width ? width - 1 : x + k;
        acc += alphaU8[row + sx];
      }
      tmp[row + x] = acc / span;
    }
  }

  // Vertical pass — blend gently only inside transition edges (preserve interior 255 / exterior 0)
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const orig = alphaU8[row + x];
      let acc = 0;
      for (let k = -rad; k <= rad; k++) {
        const sy = y + k < 0 ? 0 : y + k >= height ? height - 1 : y + k;
        acc += tmp[sy * width + x];
      }
      const blurred = acc / span;
      // Preserve crisp core subject (> 248) while smoothing hair/boundary zone
      const blended = orig >= 248 ? orig : orig <= 4 ? Math.min(orig, blurred) : blurred;
      out[row + x] = clamp(Math.round(blended), 0, 255);
    }
  }
  return out;
}

/**
 * Composite foreground portrait RGBA + 8-bit ViTMatte alpha matte onto the chosen studio backdrop.
 * Also returns a pure transparent RGBA buffer (for lossless transparent PNG export).
 */
export function compositePortraitMatte(
  sourceRgba,
  alphaU8,
  width,
  height,
  { backdropId = "pure-white", featherPx = 0 } = {},
) {
  const swatch = getBackdropSwatch(backdropId);
  const effAlpha = featherPx > 0 ? featherAlphaMatte(alphaU8, width, height, featherPx) : alphaU8;
  const total = width * height;
  const displayRgba = new Uint8ClampedArray(total * 4);
  const transparentRgba = new Uint8ClampedArray(total * 4);

  for (let y = 0; y < height; y++) {
    const tGrad = height > 1 ? y / (height - 1) : 0;
    let bgR = swatch.rgb[0];
    let bgG = swatch.rgb[1];
    let bgB = swatch.rgb[2];
    if (swatch.kind === "gradient") {
      bgR = swatch.topRgb[0] + (swatch.bottomRgb[0] - swatch.topRgb[0]) * tGrad;
      bgG = swatch.topRgb[1] + (swatch.bottomRgb[1] - swatch.topRgb[1]) * tGrad;
      bgB = swatch.topRgb[2] + (swatch.bottomRgb[2] - swatch.topRgb[2]) * tGrad;
    }

    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      const o = i * 4;
      const a8 = effAlpha[i];
      const a = a8 / 255;
      const inv = 1 - a;

      const sr = sourceRgba[o];
      const sg = sourceRgba[o + 1];
      const sb = sourceRgba[o + 2];

      transparentRgba[o] = sr;
      transparentRgba[o + 1] = sg;
      transparentRgba[o + 2] = sb;
      transparentRgba[o + 3] = a8;

      if (swatch.kind === "alpha") {
        // Subtle neutral photo-booth checkerboard preview
        const check = (((x >> 4) + (y >> 4)) & 1) === 0 ? 236 : 214;
        displayRgba[o] = Math.round(sr * a + check * inv);
        displayRgba[o + 1] = Math.round(sg * a + check * inv);
        displayRgba[o + 2] = Math.round(sb * a + check * inv);
        displayRgba[o + 3] = 255;
      } else {
        displayRgba[o] = Math.round(sr * a + bgR * inv);
        displayRgba[o + 1] = Math.round(sg * a + bgG * inv);
        displayRgba[o + 2] = Math.round(sb * a + bgB * inv);
        displayRgba[o + 3] = 255;
      }
    }
  }

  return { displayRgba, transparentRgba, effectiveAlpha: effAlpha };
}

/**
 * Render a color-coded Trimap visualization blended lightly over the source portrait so
 * hair-strand unknown bands (amber), foreground (emerald), and background (slate) are immediately legible.
 */
export function buildTrimapVisualRgba(sourceRgba, trimap, width, height) {
  const total = width * height;
  const out = new Uint8ClampedArray(total * 4);
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const v = trimap[i];
    const sr = sourceRgba[o];
    const sg = sourceRgba[o + 1];
    const sb = sourceRgba[o + 2];

    if (v >= 200) {
      // Definite FG: subtle emerald tint
      out[o] = Math.round(sr * 0.62 + 21 * 0.38);
      out[o + 1] = Math.round(sg * 0.62 + 138 * 0.38);
      out[o + 2] = Math.round(sb * 0.62 + 68 * 0.38);
    } else if (v <= 55) {
      // Definite BG: muted dark slate
      out[o] = Math.round(sr * 0.32 + 28 * 0.68);
      out[o + 1] = Math.round(sg * 0.32 + 30 * 0.68);
      out[o + 2] = Math.round(sb * 0.32 + 38 * 0.68);
    } else {
      // Unknown hair/edge band: crisp high-contrast amber-indigo highlight
      out[o] = Math.round(sr * 0.35 + 235 * 0.65);
      out[o + 1] = Math.round(sg * 0.35 + 168 * 0.65);
      out[o + 2] = Math.round(sb * 0.35 + 42 * 0.65);
    }
    out[o + 3] = 255;
  }
  return out;
}

/**
 * Render an 8-bit greyscale Alpha Matte visualization buffer.
 */
export function buildAlphaVisualRgba(alphaU8, width, height) {
  const total = width * height;
  const out = new Uint8ClampedArray(total * 4);
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const a = alphaU8[i];
    out[o] = a;
    out[o + 1] = a;
    out[o + 2] = a;
    out[o + 3] = 255;
  }
  return out;
}

/**
 * Compute deterministic 4x6" (1200x1800 px @ 300 DPI) multi-tile cut-guide print sheet layout.
 * Places maximum exact-scale passport/badge tiles cleanly inside a 1200x1800 canvas with trim ticks.
 */
export function computePrintSheetLayout(docPreset) {
  const preset = typeof docPreset === "string"
    ? getDocumentPreset(docPreset)
    : (docPreset || DOCUMENT_PRESETS[0]);
  const sheetW = PRINT_SHEET_WIDTH_PX;
  const sheetH = PRINT_SHEET_HEIGHT_PX;
  const footerReserve = 76;
  const usableH = sheetH - footerReserve;

  const exactW = preset.printExactPx?.w || preset.exportWidth || 600;
  const exactH = preset.printExactPx?.h || preset.exportHeight || 600;

  // Choose gap and tile sizing so tiles fit cleanly with cut-guide breathing room.
  // For US 2x2" (600x600), 2x3 = 1200x1800 touches full bleed; use 556x556 (or exact 600x600
  // on 2x2 = 4 tiles w/ 0-scale distortion? Wait: 2x2 exact 600x600 on 4x6" = 4 full-bleed
  // or 2x2 with generous 24px cut gutters AND zero scaling distortion!).
  // Wait: let's check BOTH!
  //   - US 2x2" (600x600 exact @ 300 DPI): 2 cols x 2 rows = 1200x1200 -> Wait: 2x600 = 1200 leaves 0 gutter!
  //     At 560x560 (or 2 cols x 3 rows with 16px hairline trim at 568x568 -> 1152 wide, 1736 tall)?
  //     Even better: check exact physical dimensions @ 300 DPI:
  //     - EU 35x45 mm = 413x531 px: 2 cols (826 px) x 3 rows (1593 px) -> 100% EXACT 1:1 300 DPI + 42px gutters + 6 tiles!
  //     - ICAO 35x45 mm = 420x540 px: 2 cols (840 px) x 3 rows (1620 px) -> 100% EXACT 1:1 300 DPI + 32px gutters + 6 tiles!
  //     - Press Badge 45x60 mm = 531x709 px: 2 cols (1062 px) x 2 rows (1418 px) -> 100% EXACT 1:1 300 DPI + 44px gutters + 4 tiles!
  //     - US 2x2" = 600x600 px: 2 cols x 3 rows at 568x568 with 16px cut guides OR 2 cols x 2 rows exact 600x600?
  //       Wait: on real drugstore 4x6" passport prints, US 2x2" prints 6 tiles (2x3) or 4 tiles (2x2 with crop margin).
  //       Wait: 2x600 = 1200 fits 2 cols x 2 rows = 4 EXACT 2.00"x2.00" (600x600) tiles only if gutter=0,
  //       whereas 2 cols x 3 rows at 564x564 gives 6 uniform tiles with full 20px trim-mark margins on every edge!
  //       Wait — what if US 2x2" prints 4 EXACT 600x600 tiles? No, 2*600 = 1200 leaves zero left/right trim margin!
  //       Actually, on a 4x6" sheet (1200x1800), 6 tiles in 2 cols x 3 rows is the classic photo-booth strip look
  //       when tileW=560, tileH=560 (1.87" w/ trim bleed) OR let's keep EU/ICAO/Badge 1:1 exact 300 DPI and
  //       US 2x2" exact 2x2 (572x572 + 18px gutter = 1162) or 2x3 (552x552 + 24px gutter = 1128x1704)!
  //       2x3 = 6 tiles for US 2x2" (552x552 + 24px cut guides, note "6-up 4×6 in contact sheet") looks super crisp!
  let cols = 2;
  let rows = 3;
  let tileW = exactW;
  let tileH = exactH;
  let gapPx = 28;

  if (preset.id === "us-passport") {
    cols = 2;
    rows = 3;
    tileW = 548;
    tileH = 548;
    gapPx = 24;
  } else if (preset.id === "press-badge") {
    cols = 2;
    rows = 2;
    tileW = exactW;
    tileH = exactH;
    gapPx = 40;
  } else {
    // EU 35x45 mm & ICAO 7:9 -> exact 1:1 300 DPI 2x3 = 6 tiles!
    cols = 2;
    rows = 3;
    tileW = exactW;
    tileH = exactH;
    gapPx = 28;
  }

  const gridW = cols * tileW + (cols - 1) * gapPx;
  const gridH = rows * tileH + (rows - 1) * gapPx;
  const marginX = Math.max(16, Math.round((sheetW - gridW) * 0.5));
  const marginY = Math.max(20, Math.round((usableH - gridH) * 0.5));

  const tiles = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      tiles.push({
        col: c,
        row: r,
        x: marginX + c * (tileW + gapPx),
        y: marginY + r * (tileH + gapPx),
        w: tileW,
        h: tileH,
      });
    }
  }

  return {
    presetId: preset.id,
    presetName: preset.fullName,
    sheetW,
    sheetH,
    dpi: PRINT_SHEET_DPI,
    cols,
    rows,
    tileCount: tiles.length,
    tileW,
    tileH,
    gapPx,
    marginX,
    marginY,
    footerY: sheetH - footerReserve + 18,
    tiles,
  };
}

/**
 * Render a live 4x6" (1200x1800 px @ 300 DPI) multi-tile cut-guide print sheet onto a 2D canvas context.
 */
export function renderPrintSheet(
  ctx,
  tileSource,
  docPreset,
  { backdropLabel = "Pure White" } = {},
) {
  const layout = computePrintSheetLayout(docPreset);
  const { sheetW, sheetH, tiles } = layout;

  // Crisp photo-paper base
  ctx.save();
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, sheetW, sheetH);

  // Subtle darkroom border inset
  ctx.strokeStyle = "rgb(218 214 206)";
  ctx.lineWidth = 2;
  ctx.strokeRect(10, 10, sheetW - 20, sheetH - 20);

  const tick = 14;
  const pad = 4;

  for (const tile of tiles) {
    if (tileSource) {
      ctx.drawImage(tileSource, tile.x, tile.y, tile.w, tile.h);
    } else {
      ctx.fillStyle = "rgb(242 239 232)";
      ctx.fillRect(tile.x, tile.y, tile.w, tile.h);
    }

    // Hairline tile trim outline
    ctx.strokeStyle = "rgb(176 172 164)";
    ctx.lineWidth = 1;
    ctx.strokeRect(tile.x + 0.5, tile.y + 0.5, tile.w - 1, tile.h - 1);

    // Precision L-shaped corner cut guides outside each tile
    ctx.strokeStyle = "rgb(25 24 22)";
    ctx.lineWidth = 2;
    const x1 = tile.x;
    const y1 = tile.y;
    const x2 = tile.x + tile.w;
    const y2 = tile.y + tile.h;

    ctx.beginPath();
    // Top-left
    ctx.moveTo(x1 - pad - tick, y1);
    ctx.lineTo(x1 - pad, y1);
    ctx.moveTo(x1, y1 - pad - tick);
    ctx.lineTo(x1, y1 - pad);
    // Top-right
    ctx.moveTo(x2 + pad, y1);
    ctx.lineTo(x2 + pad + tick, y1);
    ctx.moveTo(x2, y1 - pad - tick);
    ctx.lineTo(x2, y1 - pad);
    // Bottom-left
    ctx.moveTo(x1 - pad - tick, y2);
    ctx.lineTo(x1 - pad, y2);
    ctx.moveTo(x1, y2 + pad);
    ctx.lineTo(x1, y2 + pad + tick);
    // Bottom-right
    ctx.moveTo(x2 + pad, y2);
    ctx.lineTo(x2 + pad + tick, y2);
    ctx.moveTo(x2, y2 + pad);
    ctx.lineTo(x2, y2 + pad + tick);
    ctx.stroke();
  }

  // Print-room footer metadata strip
  ctx.fillStyle = "rgb(87 83 78)";
  ctx.font = '600 22px "SF Mono", ui-monospace, Menlo, monospace';
  ctx.textBaseline = "middle";
  const safeBackdrop = sanitizeReportText(backdropLabel);
  const label =
    `4×6 IN · 1200×1800 PX @ 300 DPI · ${layout.tileCount}-UP ${layout.presetName.toUpperCase()} · ${safeBackdrop.toUpperCase()} · WEBAI.SHOW`;
  ctx.fillText(label, 28, layout.footerY + 18, sheetW - 56);
  ctx.restore();

  return layout;
}

/**
 * Strip control characters and neutralize spreadsheet formula injection (=, +, -, @).
 */
export function sanitizeReportText(value) {
  const raw = String(value ?? "");
  let stripped = "";
  for (let i = 0; i < raw.length; i++) {
    const code = raw.charCodeAt(i);
    stripped += code <= 31 || code === 127 ? " " : raw[i];
  }
  const clean = stripped.replace(/\s+/g, " ").trim();
  if (/^[=+\-@]/.test(clean)) return `'${clean}`;
  return clean;
}

/**
 * Build an OWASP-safe JSON biometric & matting telemetry report for export / WebMCP tools.
 */
export function buildComplianceReportJson({
  portraitName = "Portrait",
  docPresetId = "us-passport",
  backdropId = "pure-white",
  framing = null,
  compliance = null,
  ediffiqaScore = null,
  trimapStats = null,
  diagnostics = {},
} = {}) {
  const preset = getDocumentPreset(docPresetId);
  const backdrop = getBackdropSwatch(backdropId);
  return JSON.stringify(
    {
      schema: "webai.portrait-studio-report.v1",
      generatedAt: new Date().toISOString(),
      portrait: {
        name: sanitizeReportText(portraitName),
        documentPreset: preset.id,
        documentLabel: preset.fullName,
        workingDimensions: `${preset.workWidth}x${preset.workHeight}`,
        exportDimensions: `${preset.exportWidth}x${preset.exportHeight}`,
        printSheetDimensions:
          `${PRINT_SHEET_WIDTH_PX}x${PRINT_SHEET_HEIGHT_PX}@${PRINT_SHEET_DPI}dpi`,
        backdrop: backdrop.label,
      },
      models: {
        stage1FaceLandmarks: {
          id: YUNET_MODEL_ID,
          runtime: YUNET_RUNTIME,
          dtype: YUNET_DTYPE,
          sizeMB: YUNET_SIZE_MB,
          license: YUNET_LICENSE,
        },
        stage1bOptionalBiometricAudit: {
          id: EDIFFIQA_MODEL_ID,
          runtime: EDIFFIQA_RUNTIME,
          dtype: EDIFFIQA_DTYPE,
          sizeMB: EDIFFIQA_BINARY_SIZE_MB,
          license: EDIFFIQA_LICENSE,
          score: Number.isFinite(ediffiqaScore) ? Number(ediffiqaScore.toFixed(4)) : null,
        },
        stage2CoarseSaliency: {
          id: U2NETP_MODEL_ID,
          runtime: U2NETP_RUNTIME,
          dtype: U2NETP_DTYPE,
          sizeMB: U2NETP_SIZE_MB,
          license: U2NETP_LICENSE,
        },
        stage3HairStrandMatting: {
          id: VITMATTE_MODEL_ID,
          upstream: VITMATTE_UPSTREAM_ID,
          runtime: VITMATTE_RUNTIME,
          dtype: VITMATTE_DTYPE,
          sizeMB: VITMATTE_SIZE_MB,
          license: VITMATTE_LICENSE,
        },
      },
      framing: framing
        ? {
          detectedRollDeg: framing.detectedRollDeg,
          appliedRollDeg: framing.appliedRollDeg,
          residualRollDeg: framing.residualRollDeg,
          scale: Number((framing.scale || 1).toFixed(4)),
        }
        : null,
      compliance: compliance
        ? {
          overall: compliance.overall,
          passCount: compliance.passCount,
          warnCount: compliance.warnCount,
          failCount: compliance.failCount,
          checks: (compliance.checks || []).map((c) => ({
            id: c.id,
            label: sanitizeReportText(c.label),
            status: c.status,
            value: sanitizeReportText(c.value),
          })),
        }
        : null,
      trimapStats: trimapStats || null,
      diagnostics: {
        yunetMs: diagnostics.yunetMs || 0,
        ediffiqaMs: diagnostics.ediffiqaMs || 0,
        u2netMs: diagnostics.u2netMs || 0,
        trimapMs: diagnostics.trimapMs || 0,
        vitmatteMs: diagnostics.vitmatteMs || 0,
        nanCount: diagnostics.nanCount || 0,
      },
    },
    null,
    2,
  );
}
