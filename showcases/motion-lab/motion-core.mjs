// Pure, Node-testable domain core for Motion Lab (/showcases/motion-lab/, motion.webai.show).
// Zero DOM/window access at module top level so unit tests import and verify all kinematics,
// Air-Pinch dwell/drag math, ergonomic posture geometry, Theremin synth mapping, and OWASP-safe
// telemetry exports cleanly without a browser.

export const STAGE_HAND_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
export const STAGE_FACE_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
export const STAGE_POSE_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
export const STAGE_GESTURE_URL =
  "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task";

export const STAGE_HAND_UPSTREAM = "google/mediapipe-hand-landmarker";
export const STAGE_FACE_UPSTREAM = "google/mediapipe-face-landmarker";
export const STAGE_POSE_UPSTREAM = "google/mediapipe-pose-landmarker";
export const STAGE_GESTURE_UPSTREAM = "google/mediapipe-gesture-recognizer";

export const STAGE_HAND_SIZE_MB = 8;
export const STAGE_FACE_SIZE_MB = 4;
export const STAGE_POSE_SIZE_MB = 10;
export const STAGE_GESTURE_SIZE_MB = 8;
export const TOTAL_PACK_SIZE_MB = 30;

export const MAX_MEDIA_UPLOAD_BYTES = 64 * 1024 * 1024;
export const DEFAULT_PINCH_THRESHOLD = 0.36;
export const DEFAULT_PINCH_RELEASE = 0.5;
export const DEFAULT_DWELL_MS = 650;

export const HAND_CONNECTIONS = Object.freeze([
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  [13, 17],
  [17, 18],
  [18, 19],
  [19, 20],
  [0, 17],
]);

export const POSE_CONNECTIONS = Object.freeze([
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 7],
  [0, 4],
  [4, 5],
  [5, 6],
  [6, 8],
  [9, 10],
  [11, 12],
  [11, 13],
  [13, 15],
  [15, 17],
  [15, 19],
  [15, 21],
  [17, 19],
  [12, 14],
  [14, 16],
  [16, 18],
  [16, 20],
  [16, 22],
  [18, 20],
  [11, 23],
  [12, 24],
  [23, 24],
  [23, 25],
  [24, 26],
  [25, 27],
  [26, 28],
  [27, 29],
  [28, 30],
  [29, 31],
  [30, 32],
  [27, 31],
  [28, 32],
]);

export const SAMPLE_PLATES = Object.freeze([
  Object.freeze({
    id: "hands-pinch",
    label: "Hands & Thumb",
    badge: "Hand · Gesture",
    kind: "image",
    src: "../../models/hand-landmarker/sample-hands.jpg",
    repoPath: "models/hand-landmarker/sample-hands.jpg",
    alt: "Close-up hand demonstrating thumb-up gesture and 21-point finger tracking",
    focusInstrument: "air-pinch",
    depictsPeople: false,
    attribution: "Grey Geezer — Thumbs up 01.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Thumbs_up_01.jpg",
    licenseName: "CC BY-SA 3.0",
  }),
  Object.freeze({
    id: "face-smile",
    label: "Smile Portrait",
    badge: "Face · 52 Shapes",
    kind: "image",
    src: "../../models/face-landmarker/sample-smile.jpg",
    repoPath: "models/face-landmarker/sample-smile.jpg",
    alt: "Smiling portrait used to inspect ARKit expression blendshapes",
    focusInstrument: "theremin",
    depictsPeople: true,
    attribution:
      "Graham Crumb — Smiling Woman (Imagicity 852).jpg — via Wikimedia Commons — CC BY-SA 3.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Smiling_Woman_(Imagicity_852).jpg",
    licenseName: "CC BY-SA 3.0",
  }),
  Object.freeze({
    id: "face-cup",
    label: "Hand + Expression",
    badge: "Hand · Face",
    kind: "image",
    src: "../../media/assets/face-woman-cup.jpg",
    repoPath: "media/assets/face-woman-cup.jpg",
    alt: "Smiling woman holding a cup, exercising hand, face, and upper-body pose together",
    focusInstrument: "theremin",
    depictsPeople: true,
    attribution:
      "Basile Morin — Smiling woman holding a cup of beer.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Smiling_woman_holding_a_cup_of_beer.jpg",
    licenseName: "CC BY-SA 4.0",
  }),
  Object.freeze({
    id: "pose-yoga",
    label: "Yoga Alignment",
    badge: "Pose · 33-pt",
    kind: "image",
    src: "../../models/pose-landmarker/sample-yoga.jpg",
    repoPath: "models/pose-landmarker/sample-yoga.jpg",
    alt: "Full-body yoga warrior posture for skeletal alignment checks",
    focusInstrument: "posture",
    depictsPeople: true,
    attribution:
      "Zach Dischner — The Yoga Guru (6907982137).jpg — via Wikimedia Commons — CC BY 2.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:The_Yoga_Guru_(6907982137).jpg",
    licenseName: "CC BY 2.0",
  }),
  Object.freeze({
    id: "pose-athlete",
    label: "Runner Stride",
    badge: "Pose · Tilt",
    kind: "image",
    src: "../../models/pose-landmarker/sample-athlete.jpg",
    repoPath: "models/pose-landmarker/sample-athlete.jpg",
    alt: "Marathon runners demonstrating dynamic shoulder tilt and neck angle",
    focusInstrument: "posture",
    depictsPeople: true,
    attribution:
      "JULIAN MASON — London Marathon 2014 Elite Women.jpg — via Wikimedia Commons — CC BY 2.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:London_Marathon_2014_Elite_Women.jpg",
    licenseName: "CC BY 2.0",
  }),
  Object.freeze({
    id: "calibration-rig",
    label: "Kinematics Rig",
    badge: "Synthetic · 0-Person",
    kind: "procedural",
    src: null,
    repoPath: null,
    alt: "Procedural vector spatial calibration rig with hand and posture guides",
    focusInstrument: "air-pinch",
    depictsPeople: false,
    attribution:
      "First-party procedural spatial kinematics calibration plate (zero people depicted)",
    sourceUrl: "",
    licenseName: "First-party",
  }),
]);

export function getSamplePlateById(id) {
  return SAMPLE_PLATES.find((p) => p.id === id) || null;
}

export function clamp(v, lo, hi) {
  if (!Number.isFinite(v)) return lo;
  return Math.min(hi, Math.max(lo, v));
}

export function dist2D(a, b) {
  if (!a || !b) return 0;
  return Math.hypot((a.x ?? 0) - (b.x ?? 0), (a.y ?? 0) - (b.y ?? 0));
}

export function dist3D(a, b) {
  if (!a || !b) return 0;
  return Math.hypot(
    (a.x ?? 0) - (b.x ?? 0),
    (a.y ?? 0) - (b.y ?? 0),
    (a.z ?? 0) - (b.z ?? 0),
  );
}

// ── Instrument 1: Air-Pinch Hands-Free Controller Math ───────────────────────

export function computePinchMetrics(
  landmarks,
  {
    pinchThreshold = DEFAULT_PINCH_THRESHOLD,
    releaseThreshold = DEFAULT_PINCH_RELEASE,
    wasPinching = false,
    mirror = false,
  } = {},
) {
  if (!Array.isArray(landmarks) || landmarks.length < 21) {
    return {
      detected: false,
      cursor: null,
      pinchDistance2D: null,
      pinchDistance3D: null,
      palmScale: null,
      pinchRatio: null,
      aperture: 0,
      isPinching: false,
    };
  }

  const wrist = landmarks[0];
  const thumbTip = landmarks[4];
  const indexTip = landmarks[8];
  const middleMcp = landmarks[9];

  const d2 = dist2D(thumbTip, indexTip);
  const d3 = dist3D(thumbTip, indexTip);
  const palmScale = Math.max(0.035, dist2D(wrist, middleMcp));
  const pinchRatio = d2 / palmScale;

  const isPinching = wasPinching ? pinchRatio <= releaseThreshold : pinchRatio <= pinchThreshold;
  const rawX = (thumbTip.x + indexTip.x) * 0.5;
  const rawY = (thumbTip.y + indexTip.y) * 0.5;
  const cursor = {
    x: clamp(mirror ? 1 - rawX : rawX, 0, 1),
    y: clamp(rawY, 0, 1),
  };

  // Normalized 0 (pinched shut) .. 1 (wide open pinch)
  const aperture = clamp((pinchRatio - 0.22) / 1.15, 0, 1);

  return {
    detected: true,
    cursor,
    pinchDistance2D: Number(d2.toFixed(4)),
    pinchDistance3D: Number(d3.toFixed(4)),
    palmScale: Number(palmScale.toFixed(4)),
    pinchRatio: Number(pinchRatio.toFixed(3)),
    aperture: Number(aperture.toFixed(3)),
    isPinching,
  };
}

export function hitTestSpatialTargets(cursor, targets) {
  if (!cursor || !Array.isArray(targets)) return null;
  for (const t of targets) {
    const r = t?.rect;
    if (!r) continue;
    if (cursor.x >= r.left && cursor.x <= r.right && cursor.y >= r.top && cursor.y <= r.bottom) {
      return t;
    }
  }
  return null;
}

export function stepDwellController(
  prevState,
  {
    cursor = null,
    isPinching = false,
    targets = [],
    nowMs = 0,
    dwellMs = DEFAULT_DWELL_MS,
    cooldownMs = 900,
  } = {},
) {
  const prev = prevState || {
    hoveredId: null,
    dwellStartMs: null,
    lastTriggerMs: -Infinity,
    wasPinching: false,
    draggingTargetId: null,
  };

  const hit = hitTestSpatialTargets(cursor, targets);
  const hoveredId = hit ? hit.id : null;
  const pinchJustStarted = isPinching && !prev.wasPinching;
  const pinchJustReleased = !isPinching && prev.wasPinching;

  let dwellStartMs = prev.dwellStartMs;
  let dwellProgress = 0;
  let event = null;
  let lastTriggerMs = prev.lastTriggerMs ?? -Infinity;
  let draggingTargetId = prev.draggingTargetId || null;

  if (pinchJustStarted && hit) {
    if (hit.kind === "slider") {
      draggingTargetId = hit.id;
      const span = Math.max(1e-4, hit.rect.right - hit.rect.left);
      const value = clamp((cursor.x - hit.rect.left) / span, 0, 1);
      event = { type: "pinch-scrub", targetId: hit.id, value };
    } else {
      event = { type: "pinch-click", targetId: hit.id };
      lastTriggerMs = nowMs;
    }
  } else if (isPinching && draggingTargetId) {
    const slider = targets.find((t) => t.id === draggingTargetId);
    if (slider?.rect && cursor) {
      const span = Math.max(1e-4, slider.rect.right - slider.rect.left);
      const value = clamp((cursor.x - slider.rect.left) / span, 0, 1);
      event = { type: "pinch-scrub", targetId: draggingTargetId, value };
    }
  } else if (pinchJustReleased && draggingTargetId) {
    draggingTargetId = null;
  }

  if (!event && hit && hit.kind !== "slider") {
    if (prev.hoveredId !== hoveredId || dwellStartMs == null) {
      dwellStartMs = nowMs;
      dwellProgress = 0;
    } else {
      const elapsed = Math.max(0, nowMs - dwellStartMs);
      dwellProgress = clamp(elapsed / Math.max(150, dwellMs), 0, 1);
      if (elapsed >= dwellMs && nowMs - lastTriggerMs >= cooldownMs) {
        event = { type: "dwell-click", targetId: hit.id };
        lastTriggerMs = nowMs;
        dwellStartMs = nowMs;
        dwellProgress = 0;
      }
    }
  } else if (!hit) {
    dwellStartMs = null;
    dwellProgress = 0;
  }

  return {
    state: {
      hoveredId,
      dwellStartMs,
      lastTriggerMs,
      wasPinching: Boolean(isPinching),
      draggingTargetId,
    },
    hoveredId,
    dwellProgress: Number(dwellProgress.toFixed(3)),
    event,
  };
}

export function mapGestureAction(gestureName) {
  switch (gestureName) {
    case "Thumb_Up":
      return { action: "log-snapshot", label: "Log Posture Snapshot" };
    case "Open_Palm":
      return { action: "toggle-mute", label: "Toggle Theremin Mute" };
    case "Victory":
      return { action: "toggle-grid", label: "Toggle Overlay Mode" };
    case "Pointing_Up":
      return { action: "toggle-pip", label: "Toggle Posture PiP" };
    case "Closed_Fist":
      return { action: "hold-note", label: "Hold / Freeze Synth" };
    default:
      return null;
  }
}

// ── Instrument 2: Ergonomic Posture & Craniovertebral Angle Coach ────────────

function midpoint(a, b) {
  return { x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5, z: ((a.z ?? 0) + (b.z ?? 0)) * 0.5 };
}

export function computePostureMetrics(poseLandmarks, { minVisibility = 0.45 } = {}) {
  if (!Array.isArray(poseLandmarks) || poseLandmarks.length < 25) {
    return {
      detected: false,
      neckInclinationDeg: null,
      shoulderTiltDeg: null,
      torsoLeanDeg: null,
      hipsVisible: false,
      score: null,
      tier: "insufficient",
      cue: "Show head and shoulders in frame to compute ergonomic posture angles.",
      anchors: null,
    };
  }

  const vis = (idx) => {
    const p = poseLandmarks[idx];
    return Boolean(p && (p.visibility == null || p.visibility >= minVisibility));
  };

  const hasLeftShoulder = vis(11);
  const hasRightShoulder = vis(12);
  if (!hasLeftShoulder && !hasRightShoulder) {
    return {
      detected: false,
      neckInclinationDeg: null,
      shoulderTiltDeg: null,
      torsoLeanDeg: null,
      hipsVisible: false,
      score: null,
      tier: "insufficient",
      cue: "Shoulders not clearly visible — adjust framing or visibility threshold.",
      anchors: null,
    };
  }

  const leftSh = poseLandmarks[11];
  const rightSh = poseLandmarks[12];
  const shoulderMid = hasLeftShoulder && hasRightShoulder
    ? midpoint(leftSh, rightSh)
    : hasLeftShoulder
    ? leftSh
    : rightSh;

  // Head anchor: midpoint of visible ears (7, 8), falling back to nose (0)
  const hasLeftEar = vis(7);
  const hasRightEar = vis(8);
  const headAnchor = hasLeftEar && hasRightEar
    ? midpoint(poseLandmarks[7], poseLandmarks[8])
    : hasLeftEar
    ? poseLandmarks[7]
    : hasRightEar
    ? poseLandmarks[8]
    : vis(0)
    ? poseLandmarks[0]
    : null;

  if (!headAnchor) {
    return {
      detected: false,
      neckInclinationDeg: null,
      shoulderTiltDeg: null,
      torsoLeanDeg: null,
      hipsVisible: false,
      score: null,
      tier: "insufficient",
      cue: "Head landmarks occluded — bring face/ears into view.",
      anchors: null,
    };
  }

  // Angle from vertical upward axis (dx, -dy because image y increases downward)
  const neckDx = headAnchor.x - shoulderMid.x;
  const neckDy = shoulderMid.y - headAnchor.y;
  const neckInclinationDeg = Number(
    (Math.atan2(Math.abs(neckDx), Math.max(1e-4, neckDy)) * (180 / Math.PI)).toFixed(1),
  );

  // Signed shoulder tilt relative to horizontal (0 deg = level)
  let shoulderTiltDeg = null;
  if (hasLeftShoulder && hasRightShoulder) {
    const dx = Math.abs(leftSh.x - rightSh.x);
    const dy = leftSh.y - rightSh.y;
    shoulderTiltDeg = Number(
      (Math.atan2(dy, Math.max(1e-4, dx)) * (180 / Math.PI)).toFixed(1),
    );
  }

  // Torso lean from vertical (hip midpoint -> shoulder midpoint)
  const hasLeftHip = vis(23);
  const hasRightHip = vis(24);
  const hipsVisible = hasLeftHip || hasRightHip;
  let torsoLeanDeg = null;
  let hipMid = null;
  if (hipsVisible) {
    hipMid = hasLeftHip && hasRightHip
      ? midpoint(poseLandmarks[23], poseLandmarks[24])
      : hasLeftHip
      ? poseLandmarks[23]
      : poseLandmarks[24];
    const tDx = shoulderMid.x - hipMid.x;
    const tDy = hipMid.y - shoulderMid.y;
    torsoLeanDeg = Number(
      (Math.atan2(Math.abs(tDx), Math.max(1e-4, tDy)) * (180 / Math.PI)).toFixed(1),
    );
  }

  const neckPenalty = Math.max(0, neckInclinationDeg - 10) * 1.9;
  const tiltPenalty = shoulderTiltDeg != null
    ? Math.max(0, Math.abs(shoulderTiltDeg) - 4) * 2.4
    : 0;
  const torsoPenalty = torsoLeanDeg != null ? Math.max(0, torsoLeanDeg - 8) * 1.4 : 0;
  const score = Math.round(clamp(100 - neckPenalty - tiltPenalty - torsoPenalty, 0, 100));

  let tier = "good";
  let cue = "Aligned — neutral neck angle and level shoulders.";
  if (
    score < 62 || neckInclinationDeg > 28 ||
    (shoulderTiltDeg != null && Math.abs(shoulderTiltDeg) > 14)
  ) {
    tier = "bad";
    cue = neckInclinationDeg > 28
      ? `Forward/lateral head inclination (${neckInclinationDeg}°) — lift crown & align ears over shoulders.`
      : `Pronounced shoulder tilt (${shoulderTiltDeg}°) — level both shoulders.`;
  } else if (
    score < 84 || neckInclinationDeg > 16 ||
    (shoulderTiltDeg != null && Math.abs(shoulderTiltDeg) > 7)
  ) {
    tier = "warn";
    cue = neckInclinationDeg > 16
      ? `Mild head inclination (${neckInclinationDeg}°) — gently tuck chin.`
      : `Slight shoulder tilt (${shoulderTiltDeg}°) — relax and balance posture.`;
  }

  return {
    detected: true,
    neckInclinationDeg,
    shoulderTiltDeg,
    torsoLeanDeg,
    hipsVisible,
    score,
    tier,
    cue,
    anchors: {
      headAnchor,
      shoulderMid,
      hipMid,
      leftShoulder: hasLeftShoulder ? leftSh : null,
      rightShoulder: hasRightShoulder ? rightSh : null,
    },
  };
}

// ── Instrument 3: Expression & Pinch Web Audio Theremin Mapper ───────────────

const PENTATONIC_RATIOS = [0, 2, 4, 7, 9];

function quantizeMidi(midiFloat, mode) {
  if (mode === "continuous") return midiFloat;
  if (mode === "chromatic") return Math.round(midiFloat);
  const oct = Math.floor(midiFloat / 12);
  const rem = ((midiFloat % 12) + 12) % 12;
  let best = PENTATONIC_RATIOS[0];
  let bestDist = Infinity;
  for (const r of PENTATONIC_RATIOS) {
    const d = Math.abs(rem - r);
    if (d < bestDist) {
      bestDist = d;
      best = r;
    }
  }
  return oct * 12 + best;
}

export function extractBlendshapeScores(blendshapes) {
  const categories = blendshapes?.[0]?.categories || [];
  const map = new Map();
  for (const c of categories) {
    if (c?.categoryName) map.set(c.categoryName, Number(c.score) || 0);
  }
  const jawOpen = clamp(map.get("jawOpen") ?? 0, 0, 1);
  const browInnerUp = clamp(map.get("browInnerUp") ?? 0, 0, 1);
  const mouthSmile = clamp(
    ((map.get("mouthSmileLeft") ?? 0) + (map.get("mouthSmileRight") ?? 0)) * 0.5,
    0,
    1,
  );
  const eyeBlink = clamp(
    ((map.get("eyeBlinkLeft") ?? 0) + (map.get("eyeBlinkRight") ?? 0)) * 0.5,
    0,
    1,
  );
  return {
    jawOpen: Number(jawOpen.toFixed(3)),
    browInnerUp: Number(browInnerUp.toFixed(3)),
    mouthSmile: Number(mouthSmile.toFixed(3)),
    eyeBlink: Number(eyeBlink.toFixed(3)),
  };
}

export function computeThereminParams({
  handLandmarks = null,
  pinch = null,
  blendshapes = null,
  minFreq = 130.81,
  maxFreq = 1046.5,
  scaleMode = "pentatonic",
} = {}) {
  const shapes = extractBlendshapeScores(blendshapes);
  const hasHand = Array.isArray(handLandmarks) && handLandmarks.length >= 21;
  const computedPinch = pinch || (hasHand ? computePinchMetrics(handLandmarks) : null);

  // Height from index tip or wrist (1 = top of frame, 0 = bottom)
  const yNorm = hasHand ? clamp(1 - handLandmarks[8].y, 0, 1) : 0.45;
  const rawFreq = minFreq * Math.pow(maxFreq / minFreq, yNorm);
  const rawMidi = 69 + 12 * Math.log2(rawFreq / 440);
  const qMidi = quantizeMidi(rawMidi, scaleMode);
  const frequencyHz = Number((440 * Math.pow(2, (qMidi - 69) / 12)).toFixed(2));

  const aperture = computedPinch?.detected ? computedPinch.aperture : 0.35;
  const cutoffHz = Math.round(280 + Math.pow(aperture, 1.35) * 4400);
  const gain = Number((hasHand ? 0.06 + aperture * 0.2 : 0.04).toFixed(3));

  const vibratoDepthHz = Number((shapes.jawOpen * 16 + shapes.browInnerUp * 12).toFixed(2));
  const vibratoRateHz = Number((4.5 + shapes.browInnerUp * 3.5).toFixed(2));
  const resonanceQ = Number((1.2 + shapes.jawOpen * 7.5).toFixed(2));
  const warmthDetuneCents = Number((shapes.mouthSmile * 18).toFixed(1));

  const noteNames = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const roundedMidi = Math.round(qMidi);
  const noteName = `${noteNames[((roundedMidi % 12) + 12) % 12]}${
    Math.floor(roundedMidi / 12) - 1
  }`;

  return {
    active: hasHand || shapes.jawOpen > 0.08 || shapes.mouthSmile > 0.08,
    frequencyHz,
    noteName,
    cutoffHz,
    gain,
    vibratoDepthHz,
    vibratoRateHz,
    resonanceQ,
    warmthDetuneCents,
    aperture,
    shapes,
  };
}

// ── Media File Validation & OWASP Formula-Safe Exports ───────────────────────

export function validateMediaFile(file) {
  if (!file) return { ok: false, error: "No media file selected." };
  const name = String(file.name || "upload");
  const type = String(file.type || "").toLowerCase();
  const size = Number(file.size ?? 0);

  if (size <= 0) {
    return { ok: false, error: `"${name}" is empty (0 bytes).` };
  }
  if (size > MAX_MEDIA_UPLOAD_BYTES) {
    return { ok: false, error: `"${name}" exceeds the 64 MB local media file limit.` };
  }

  const isImage = type.startsWith("image/") || /\.(png|jpe?g|webp|avif|gif)$/i.test(name);
  const isVideo = type.startsWith("video/") || /\.(mp4|webm|mov|m4v)$/i.test(name);
  if (!isImage && !isVideo) {
    return {
      ok: false,
      error:
        `Unsupported file "${name}". Drop or choose an image (.png, .jpg, .webp) or video (.mp4, .webm).`,
    };
  }
  return { ok: true, kind: isVideo ? "video" : "image", name, size };
}

export const EXPORT_CSV_COLUMNS = Object.freeze([
  "index",
  "timestamp_iso",
  "source_plate",
  "gesture",
  "pinch_ratio",
  "neck_inclination_deg",
  "shoulder_tilt_deg",
  "torso_lean_deg",
  "posture_score",
  "posture_tier",
  "theremin_hz",
  "theremin_note",
  "latency_ms",
]);

export function escapeCsvCell(value) {
  const s = value == null ? "" : String(value);
  const formulaPrefix = /^[\s\u0000-\u001F]*[=+\-@]/.test(s) || /^[\t\r\n]/.test(s);
  const neutralized = formulaPrefix ? `'${s}` : s;
  if (/[",\r\n]/.test(neutralized)) {
    return `"${neutralized.replace(/"/g, '""')}"`;
  }
  return neutralized;
}

export function formatMotionCsv(entries) {
  const header = `${EXPORT_CSV_COLUMNS.join(",")}\r\n`;
  if (!Array.isArray(entries) || entries.length === 0) return header;
  const lines = entries.map((e, idx) =>
    [
      idx + 1,
      e.timestampIso ?? "",
      e.sourcePlate ?? "",
      e.gesture ?? "",
      e.pinchRatio ?? "",
      e.neckInclinationDeg ?? "",
      e.shoulderTiltDeg ?? "",
      e.torsoLeanDeg ?? "",
      e.postureScore ?? "",
      e.postureTier ?? "",
      e.thereminHz ?? "",
      e.thereminNote ?? "",
      e.latencyMs ?? "",
    ]
      .map(escapeCsvCell)
      .join(",")
  );
  return `${header}${lines.join("\r\n")}\r\n`;
}

export function formatMotionJson({
  sourcePlate = "",
  sourceKind = "image",
  entries = [],
  stageInfo = {},
  timings = {},
} = {}) {
  return JSON.stringify(
    {
      showcase: "motion-lab",
      generatedAt: new Date().toISOString(),
      source: {
        plate: sourcePlate,
        kind: sourceKind,
        bytesUploaded: 0,
      },
      pipeline: {
        hand: {
          upstreamModel: STAGE_HAND_UPSTREAM,
          modelUrl: STAGE_HAND_URL,
          runtime: "mediapipe",
          sizeMB: STAGE_HAND_SIZE_MB,
          delegate: stageInfo.hand?.delegate || null,
          lastMs: timings.handMs ?? null,
        },
        face: {
          upstreamModel: STAGE_FACE_UPSTREAM,
          modelUrl: STAGE_FACE_URL,
          runtime: "mediapipe",
          sizeMB: STAGE_FACE_SIZE_MB,
          delegate: stageInfo.face?.delegate || null,
          lastMs: timings.faceMs ?? null,
        },
        pose: {
          upstreamModel: STAGE_POSE_UPSTREAM,
          modelUrl: STAGE_POSE_URL,
          runtime: "mediapipe",
          sizeMB: STAGE_POSE_SIZE_MB,
          delegate: stageInfo.pose?.delegate || null,
          lastMs: timings.poseMs ?? null,
        },
        gesture: {
          upstreamModel: STAGE_GESTURE_UPSTREAM,
          modelUrl: STAGE_GESTURE_URL,
          runtime: "mediapipe",
          sizeMB: STAGE_GESTURE_SIZE_MB,
          delegate: stageInfo.gesture?.delegate || null,
          lastMs: timings.gestureMs ?? null,
        },
      },
      telemetryCount: Array.isArray(entries) ? entries.length : 0,
      entries: Array.isArray(entries) ? entries : [],
    },
    null,
    2,
  );
}
