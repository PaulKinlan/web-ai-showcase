// Pure, testable geometry, anatomy, biomechanics, SVG puppet, and multi-person handoff utilities
// for the DWPose 133-keypoint whole-body pose ladder. Zero DOM dependencies so Node tests and
// browser modules import the exact same logic.

export const IN_W = 288;
export const IN_H = 384;
export const TOTAL_KEYPOINTS = 133;

/**
 * COCO-WholeBody 133-keypoint index partition:
 *   0–16   body (17 COCO skeleton joints)
 *   17–22  feet (6 toe + heel landmarks)
 *   23–90  face (68 iBUG facial landmarks)
 *   91–111 left hand (21 landmarks)
 *   112–132 right hand (21 landmarks)
 */
export const KEYPOINT_GROUPS = Object.freeze({
  body: Object.freeze({ id: "body", label: "Body", start: 0, end: 16, count: 17 }),
  feet: Object.freeze({ id: "feet", label: "Feet", start: 17, end: 22, count: 6 }),
  face: Object.freeze({ id: "face", label: "Face", start: 23, end: 90, count: 68 }),
  leftHand: Object.freeze({ id: "leftHand", label: "Left hand", start: 91, end: 111, count: 21 }),
  rightHand: Object.freeze({ id: "rightHand", label: "Right hand", start: 112, end: 132, count: 21 }),
});

export const BODY_NAMES = Object.freeze([
  "nose",
  "left_eye",
  "right_eye",
  "left_ear",
  "right_ear",
  "left_shoulder",
  "right_shoulder",
  "left_elbow",
  "right_elbow",
  "left_wrist",
  "right_wrist",
  "left_hip",
  "right_hip",
  "left_knee",
  "right_knee",
  "left_ankle",
  "right_ankle",
]);

export const FEET_NAMES = Object.freeze([
  "left_big_toe",
  "left_small_toe",
  "left_heel",
  "right_big_toe",
  "right_small_toe",
  "right_heel",
]);

export const HAND_LOCAL_NAMES = Object.freeze([
  "wrist",
  "thumb_cmc",
  "thumb_mcp",
  "thumb_ip",
  "thumb_tip",
  "index_mcp",
  "index_pip",
  "index_dip",
  "index_tip",
  "middle_mcp",
  "middle_pip",
  "middle_dip",
  "middle_tip",
  "ring_mcp",
  "ring_pip",
  "ring_dip",
  "ring_tip",
  "pinky_mcp",
  "pinky_pip",
  "pinky_dip",
  "pinky_tip",
]);

export const BODY_EDGES = Object.freeze([
  [15, 13],
  [13, 11],
  [16, 14],
  [14, 12],
  [11, 12],
  [5, 11],
  [6, 12],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [1, 2],
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
]);

export const FEET_EDGES = Object.freeze([
  [15, 17],
  [15, 18],
  [15, 19],
  [16, 20],
  [16, 21],
  [16, 22],
]);

export const HAND_LOCAL_EDGES = Object.freeze([
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [0, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  [0, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  [0, 17],
  [17, 18],
  [18, 19],
  [19, 20],
]);

/** 68-point facial contours in local 0..67 offsets (add 23 for 133-keypoint index). */
export const FACE_CONTOURS = Object.freeze([
  { id: "jaw", indices: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], closed: false },
  { id: "leftBrow", indices: [17, 18, 19, 20, 21], closed: false },
  { id: "rightBrow", indices: [22, 23, 24, 25, 26], closed: false },
  { id: "noseBridge", indices: [27, 28, 29, 30], closed: false },
  { id: "noseBase", indices: [31, 32, 33, 34, 35], closed: false },
  { id: "leftEye", indices: [36, 37, 38, 39, 40, 41], closed: true },
  { id: "rightEye", indices: [42, 43, 44, 45, 46, 47], closed: true },
  { id: "outerLip", indices: [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59], closed: true },
  { id: "innerLip", indices: [60, 61, 62, 63, 64, 65, 66, 67], closed: true },
]);

/** Existing ledgered Wikimedia Commons / PD people assets already bundled in media/assets/. */
export const SAMPLE_CROPS = Object.freeze([
  Object.freeze({
    id: "runner-kenya",
    label: "Runner (open stride)",
    src: "/web-ai-showcase/media/assets/people-marathon.jpg",
    alt: "Elite women runners at the London Marathon",
    box: Object.freeze([880, 180, 210, 660]),
    note: "Full-body unoccluded runner — clear arms, knees, feet, face, and both hands.",
  }),
  Object.freeze({
    id: "runner-lead",
    label: "Runner (front lead)",
    src: "/web-ai-showcase/media/assets/people-marathon.jpg",
    alt: "Elite women runners at the London Marathon",
    box: Object.freeze([300, 150, 230, 690]),
    note: "Front runner in stride — crisp knee drive, elbow flexion, and forward lean.",
  }),
  Object.freeze({
    id: "yoga-dancer",
    label: "Yoga dancer pose",
    src: "/web-ai-showcase/media/assets/people-yoga.jpg",
    alt: "A person holding a yoga pose against a sunset sky",
    box: Object.freeze([590, 410, 480, 500]),
    note: "Extreme asymmetric balance silhouette — extended arm, bent raised leg, arched torso.",
  }),
  Object.freeze({
    id: "portrait-reclining",
    label: "Reclining studio pose",
    src: "/web-ai-showcase/media/assets/portrait-person.jpg",
    alt: "Young woman reclining on a chair for a studio portrait",
    box: Object.freeze([40, 25, 885, 695]),
    note: "Full seated/reclining pose — distinct torso tilt, crossed knees, hands, and clear face.",
  }),
  Object.freeze({
    id: "portrait-cup",
    label: "Close portrait + hand",
    src: "/web-ai-showcase/media/assets/face-woman-cup.jpg",
    alt: "Smiling woman holding a glass cup",
    box: Object.freeze([80, 30, 1120, 1250]),
    note: "Upper-body portrait — high-resolution 68-point facial expression and 21-point hand grip.",
  }),
]);

export const MULTI_PERSON_SCENES = Object.freeze([
  Object.freeze({
    id: "marathon",
    label: "London Marathon",
    src: "/web-ai-showcase/media/assets/people-marathon.jpg",
    alt: "Elite women runners at the London Marathon",
    note: "Multi-runner race scene — YOLOv10n detects foreground runners & spectators automatically.",
  }),
  Object.freeze({
    id: "hike",
    label: "Group hike",
    src: "/web-ai-showcase/media/assets/people-group-hike.jpg",
    alt: "A group of friends walking on a casual hike",
    note: "Six friends walking along a trail — tests multi-person spacing and rear-facing poses.",
  }),
  Object.freeze({
    id: "yoga",
    label: "Sunset yoga",
    src: "/web-ai-showcase/media/assets/people-yoga.jpg",
    alt: "A person holding a yoga pose against a sunset sky",
    note: "Single backlit silhouette in a wide landscape — verifies tight auto-boxing before pose.",
  }),
]);

export function keypointGroup(index) {
  if (!Number.isInteger(index) || index < 0 || index >= TOTAL_KEYPOINTS) return null;
  if (index <= 16) return "body";
  if (index <= 22) return "feet";
  if (index <= 90) return "face";
  if (index <= 111) return "leftHand";
  return "rightHand";
}

export function keypointName(index) {
  if (!Number.isInteger(index) || index < 0 || index >= TOTAL_KEYPOINTS) return `kpt_${index}`;
  if (index <= 16) return BODY_NAMES[index];
  if (index <= 22) return FEET_NAMES[index - 17];
  if (index <= 90) return `face_${index - 22}`;
  if (index <= 111) return `left_${HAND_LOCAL_NAMES[index - 91]}`;
  return `right_${HAND_LOCAL_NAMES[index - 112]}`;
}

function isConfidentPoint(p, threshold = 0) {
  if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) return false;
  if (typeof p.c === "number") {
    if (!Number.isFinite(p.c) || p.c < threshold) return false;
  }
  return true;
}

/**
 * Exact interior angle in degrees (0..180) at vertex `b` between rays `b -> a` and `b -> c`.
 * Returns `null` if any keypoint is missing, below `threshold`, or degenerate (zero-length ray).
 */
export function jointAngleDeg(a, b, c, threshold = 0) {
  if (
    !isConfidentPoint(a, threshold) ||
    !isConfidentPoint(b, threshold) ||
    !isConfidentPoint(c, threshold)
  ) {
    return null;
  }
  const ux = a.x - b.x;
  const uy = a.y - b.y;
  const vx = c.x - b.x;
  const vy = c.y - b.y;
  const mu = Math.hypot(ux, uy);
  const mv = Math.hypot(vx, vy);
  if (mu < 1e-9 || mv < 1e-9) return null;
  const cos = Math.max(-1, Math.min(1, (ux * vx + uy * vy) / (mu * mv)));
  return (Math.acos(cos) * 180) / Math.PI;
}

function horizontalTiltDeg(p1, p2, threshold) {
  if (!isConfidentPoint(p1, threshold) || !isConfidentPoint(p2, threshold)) return null;
  const left = p1.x <= p2.x ? p1 : p2;
  const right = p1.x <= p2.x ? p2 : p1;
  const dx = right.x - left.x;
  const dy = right.y - left.y;
  if (Math.hypot(dx, dy) < 1e-9) return null;
  return (Math.atan2(dy, dx) * 180) / Math.PI;
}

export function countByGroup(kpts, threshold = 0.35) {
  const arr = Array.isArray(kpts) ? kpts : [];
  const groups = {};
  let totalVisible = 0;
  let confSum = 0;
  for (const g of Object.values(KEYPOINT_GROUPS)) {
    let visible = 0;
    for (let i = g.start; i <= g.end; i++) {
      const p = arr[i];
      if (isConfidentPoint(p, threshold)) {
        visible++;
        totalVisible++;
        if (typeof p.c === "number") confSum += p.c;
      }
    }
    groups[g.id] = { visible, total: g.count };
  }
  return {
    groups,
    totalVisible,
    totalKeypoints: TOTAL_KEYPOINTS,
    meanConfidence: totalVisible > 0 ? confSum / totalVisible : 0,
  };
}

/**
 * Compute full biomechanics & ergonomics metrics from 133 DWPose keypoints.
 */
export function computeBiomechanicsReport(kpts, threshold = 0.35) {
  const arr = Array.isArray(kpts) ? kpts : [];
  const P = (i) => arr[i];

  const leftElbowDeg = jointAngleDeg(P(5), P(7), P(9), threshold);
  const rightElbowDeg = jointAngleDeg(P(6), P(8), P(10), threshold);
  const leftKneeDeg = jointAngleDeg(P(11), P(13), P(15), threshold);
  const rightKneeDeg = jointAngleDeg(P(12), P(14), P(16), threshold);
  const shoulderTiltDeg = horizontalTiltDeg(P(5), P(6), threshold);
  const hipTiltDeg = horizontalTiltDeg(P(11), P(12), threshold);

  let torsoLeanDeg = null;
  if (
    isConfidentPoint(P(5), threshold) &&
    isConfidentPoint(P(6), threshold) &&
    isConfidentPoint(P(11), threshold) &&
    isConfidentPoint(P(12), threshold)
  ) {
    const msx = (P(5).x + P(6).x) / 2;
    const msy = (P(5).y + P(6).y) / 2;
    const mhx = (P(11).x + P(12).x) / 2;
    const mhy = (P(11).y + P(12).y) / 2;
    const vx = msx - mhx;
    const vy = mhy - msy; // upward is positive
    if (Math.hypot(vx, vy) >= 1e-9) {
      torsoLeanDeg = (Math.atan2(vx, vy) * 180) / Math.PI;
    }
  }

  const { groups, totalVisible, totalKeypoints, meanConfidence } = countByGroup(arr, threshold);

  const joints = [
    { id: "leftElbow", label: "Left elbow", a: 5, b: 7, c: 9, angleDeg: leftElbowDeg },
    { id: "rightElbow", label: "Right elbow", a: 6, b: 8, c: 10, angleDeg: rightElbowDeg },
    { id: "leftKnee", label: "Left knee", a: 11, b: 13, c: 15, angleDeg: leftKneeDeg },
    { id: "rightKnee", label: "Right knee", a: 12, b: 14, c: 16, angleDeg: rightKneeDeg },
  ];

  return {
    threshold,
    leftElbowDeg,
    rightElbowDeg,
    leftKneeDeg,
    rightKneeDeg,
    elbowSymmetryDiffDeg:
      leftElbowDeg != null && rightElbowDeg != null
        ? Math.abs(leftElbowDeg - rightElbowDeg)
        : null,
    kneeSymmetryDiffDeg:
      leftKneeDeg != null && rightKneeDeg != null ? Math.abs(leftKneeDeg - rightKneeDeg) : null,
    shoulderTiltDeg,
    hipTiltDeg,
    torsoLeanDeg,
    groups,
    totalVisible,
    totalKeypoints,
    meanConfidence,
    joints,
  };
}

function csvCell(val) {
  const s = val == null ? "" : String(val);
  if (/[",\n\r]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

function fmtDeg(val) {
  return val == null || !Number.isFinite(val) ? "" : val.toFixed(1);
}

/** Format a biomechanics report as RFC-4180 CSV. */
export function formatReportCsv(report) {
  const r = report || {};
  const g = r.groups || {};
  const rows = [
    ["metric", "value", "unit", "notes"],
    ["confidence_threshold", r.threshold ?? "", "score", "Minimum SimCC peak score"],
    ["left_elbow_flexion", fmtDeg(r.leftElbowDeg), "deg", "left_shoulder -> left_elbow -> left_wrist"],
    ["right_elbow_flexion", fmtDeg(r.rightElbowDeg), "deg", "right_shoulder -> right_elbow -> right_wrist"],
    ["left_knee_flexion", fmtDeg(r.leftKneeDeg), "deg", "left_hip -> left_knee -> left_ankle"],
    ["right_knee_flexion", fmtDeg(r.rightKneeDeg), "deg", "right_hip -> right_knee -> right_ankle"],
    ["elbow_symmetry_delta", fmtDeg(r.elbowSymmetryDiffDeg), "deg", "Absolute left vs right elbow difference"],
    ["knee_symmetry_delta", fmtDeg(r.kneeSymmetryDiffDeg), "deg", "Absolute left vs right knee difference"],
    ["shoulder_tilt", fmtDeg(r.shoulderTiltDeg), "deg", "Angle from horizontal (0 = level)"],
    ["hip_tilt", fmtDeg(r.hipTiltDeg), "deg", "Angle from horizontal (0 = level)"],
    ["torso_lean", fmtDeg(r.torsoLeanDeg), "deg", "Mid-hip to mid-shoulder angle from vertical (0 = upright)"],
    ["visible_total", r.totalVisible ?? 0, "keypoints", `Out of ${r.totalKeypoints ?? TOTAL_KEYPOINTS}`],
    ["mean_confidence", Number.isFinite(r.meanConfidence) ? r.meanConfidence.toFixed(3) : "", "score", "Mean SimCC confidence over visible keypoints"],
    ["visible_body", g.body?.visible ?? 0, "keypoints", "Out of 17 (indices 0-16)"],
    ["visible_feet", g.feet?.visible ?? 0, "keypoints", "Out of 6 (indices 17-22)"],
    ["visible_face", g.face?.visible ?? 0, "keypoints", "Out of 68 (indices 23-90)"],
    ["visible_left_hand", g.leftHand?.visible ?? 0, "keypoints", "Out of 21 (indices 91-111)"],
    ["visible_right_hand", g.rightHand?.visible ?? 0, "keypoints", "Out of 21 (indices 112-132)"],
  ];
  return rows.map((row) => row.map(csvCell).join(",")).join("\n") + "\n";
}

function escapeXml(str) {
  return String(str ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&apos;" }[c]
  ));
}

const PUPPET_PALETTES = Object.freeze({
  editorial: Object.freeze({
    bg: "#f9f8f4",
    grid: "#e7e2d8",
    torsoFill: "rgba(63, 53, 232, 0.14)",
    torsoStroke: "#3f35e8",
    limb: "#1e1b2e",
    feet: "#156c32",
    jointFill: "#f9f8f4",
    jointStroke: "#3f35e8",
    headFill: "rgba(249, 248, 244, 0.88)",
    headStroke: "#3f35e8",
    faceJaw: "#6e685f",
    faceFeature: "#191816",
    lips: "#b42318",
    leftHand: "#8a2be2",
    rightHand: "#0b7285",
    stringColor: "#857e74",
    barFill: "#8c6239",
    glow: false,
  }),
  neon: Object.freeze({
    bg: "#0b0e17",
    grid: "#1b2238",
    torsoFill: "rgba(0, 240, 255, 0.14)",
    torsoStroke: "#00f0ff",
    limb: "#00f0ff",
    feet: "#4eff9f",
    jointFill: "#0b0e17",
    jointStroke: "#ffffff",
    headFill: "rgba(18, 24, 42, 0.85)",
    headStroke: "#ff4fd8",
    faceJaw: "#ffd166",
    faceFeature: "#ffea99",
    lips: "#ff4fd8",
    leftHand: "#ff4fd8",
    rightHand: "#4eff9f",
    stringColor: "#4ea8de",
    barFill: "#ff4fd8",
    glow: true,
  }),
  marionette: Object.freeze({
    bg: "#261b17",
    grid: "#3c2a23",
    torsoFill: "#b8824c",
    torsoStroke: "#f4dfc2",
    limb: "#d9a566",
    feet: "#8f5b2d",
    jointFill: "#3c2618",
    jointStroke: "#f6d7a7",
    headFill: "#e6be8a",
    headStroke: "#6d4420",
    faceJaw: "#6d4420",
    faceFeature: "#2b190d",
    lips: "#a8332a",
    leftHand: "#e09f3e",
    rightHand: "#9ec5ab",
    stringColor: "#f3e6cf",
    barFill: "#8b5a2b",
    glow: false,
  }),
});

/**
 * Build a clean, self-contained `<svg>` vector puppet transferring all 133 DWPose keypoints
 * (body, feet, 42 finger joints, and 68 facial landmarks) in `"editorial"`, `"neon"`, or `"marionette"` style.
 */
export function buildPuppetSvg(
  kpts,
  {
    width = IN_W,
    height = IN_H,
    threshold = 0.35,
    style = "editorial",
    normalize = false,
    background = true,
    title = "DWPose 133-keypoint vector puppet",
  } = {},
) {
  const safeStyle = Object.prototype.hasOwnProperty.call(PUPPET_PALETTES, style)
    ? style
    : "editorial";
  const pal = PUPPET_PALETTES[safeStyle];
  const w = Math.max(64, Math.round(Number(width) || IN_W));
  const h = Math.max(64, Math.round(Number(height) || IN_H));
  const arr = Array.isArray(kpts) ? kpts : [];

  // Optional normalization: fit confident keypoints cleanly into the SVG canvas while keeping aspect ratio.
  let tx = (x) => (x / IN_W) * w;
  let ty = (y) => (y / IN_H) * h;

  const confidentPts = [];
  for (let i = 0; i < TOTAL_KEYPOINTS; i++) {
    if (isConfidentPoint(arr[i], threshold)) confidentPts.push(arr[i]);
  }

  if (normalize && confidentPts.length >= 2) {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of confidentPts) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const spanX = Math.max(1, maxX - minX);
    const spanY = Math.max(1, maxY - minY);
    const topPad = safeStyle === "marionette" ? h * 0.14 : h * 0.08;
    const botPad = h * 0.08;
    const sidePad = w * 0.1;
    const availW = Math.max(1, w - sidePad * 2);
    const availH = Math.max(1, h - topPad - botPad);
    const scale = Math.min(availW / spanX, availH / spanY);
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const dstCx = w / 2;
    const dstCy = topPad + availH / 2;
    tx = (x) => dstCx + (x - cx) * scale;
    ty = (y) => dstCy + (y - cy) * scale;
  }

  const pt = (idx) => {
    const p = arr[idx];
    if (!isConfidentPoint(p, threshold)) return null;
    return { x: Number(tx(p.x).toFixed(2)), y: Number(ty(p.y).toFixed(2)), c: p.c ?? 1 };
  };

  const parts = [];
  const defs = pal.glow
    ? `<defs><filter id="neon-glow" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="2.4" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>`
    : "";

  const counts = countByGroup(arr, threshold);
  const desc = `${safeStyle} vector puppet with ${counts.totalVisible}/133 keypoints (body ${counts.groups.body.visible}/17, feet ${counts.groups.feet.visible}/6, face ${counts.groups.face.visible}/68, left hand ${counts.groups.leftHand.visible}/21, right hand ${counts.groups.rightHand.visible}/21).`;

  parts.push(
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" data-style="${safeStyle}" data-visible-kpts="${counts.totalVisible}">`,
  );
  parts.push(`<title>${escapeXml(title)}</title><desc>${escapeXml(desc)}</desc>`);
  if (defs) parts.push(defs);

  // 1. Background & subtle architectural grid
  if (background) {
    parts.push(`<rect width="${w}" height="${h}" rx="12" fill="${pal.bg}"/>`);
    const gridLines = [];
    const step = Math.max(24, Math.round(w / 10));
    for (let gx = step; gx < w; gx += step) {
      gridLines.push(`M${gx} 0V${h}`);
    }
    for (let gy = step; gy < h; gy += step) {
      gridLines.push(`M0 ${gy}H${w}`);
    }
    parts.push(
      `<path d="${gridLines.join("")}" stroke="${pal.grid}" stroke-width="0.75" opacity="0.55" fill="none"/>`,
    );
  }

  // 2. Marionette cross-bar & strings (rendered behind body so strings feel attached cleanly)
  if (safeStyle === "marionette") {
    const barY = Math.round(h * 0.055);
    const barX1 = Math.round(w * 0.24);
    const barX2 = Math.round(w * 0.76);
    const anchors = [
      { idx: 0, bx: w * 0.5 },
      { idx: 9, bx: w * 0.3 },
      { idx: 10, bx: w * 0.7 },
      { idx: 13, bx: w * 0.38 },
      { idx: 14, bx: w * 0.62 },
    ];
    const strings = [];
    for (const a of anchors) {
      const target = pt(a.idx);
      if (!target) continue;
      strings.push(
        `<line x1="${a.bx.toFixed(1)}" y1="${barY}" x2="${target.x}" y2="${target.y}" stroke="${pal.stringColor}" stroke-width="0.85" stroke-dasharray="2 2" opacity="0.7"/>`,
      );
    }
    parts.push(`<g data-layer="marionette-rig">`);
    parts.push(strings.join(""));
    parts.push(
      `<line x1="${barX1}" y1="${barY}" x2="${barX2}" y2="${barY}" stroke="${pal.barFill}" stroke-width="5" stroke-linecap="round"/>`,
    );
    parts.push(
      `<circle cx="${(w / 2).toFixed(1)}" cy="${barY}" r="3.2" fill="${pal.jointStroke}"/>`,
    );
    parts.push(`</g>`);
  }

  const rigAttr = pal.glow ? ' filter="url(#neon-glow)"' : "";

  // 3. Body torso polygon + limbs
  parts.push(`<g data-layer="body"${rigAttr}>`);
  const lSh = pt(5), rSh = pt(6), rHip = pt(12), lHip = pt(11);
  if (lSh && rSh && rHip && lHip) {
    parts.push(
      `<polygon points="${lSh.x},${lSh.y} ${rSh.x},${rSh.y} ${rHip.x},${rHip.y} ${lHip.x},${lHip.y}" fill="${pal.torsoFill}" stroke="${pal.torsoStroke}" stroke-width="2" stroke-linejoin="round"/>`,
    );
  }
  const limbEdges = [
    [5, 7],
    [7, 9],
    [6, 8],
    [8, 10],
    [11, 13],
    [13, 15],
    [12, 14],
    [14, 16],
    [5, 6],
    [11, 12],
    [5, 11],
    [6, 12],
  ];
  const limbWidth = safeStyle === "marionette" ? 5.2 : 3.4;
  for (const [a, b] of limbEdges) {
    const pa = pt(a), pb = pt(b);
    if (!pa || !pb) continue;
    parts.push(
      `<line x1="${pa.x}" y1="${pa.y}" x2="${pb.x}" y2="${pb.y}" stroke="${pal.limb}" stroke-width="${limbWidth}" stroke-linecap="round"/>`,
    );
  }
  // Neck connector (mid-shoulder to nose or jaw center)
  if (lSh && rSh) {
    const neckTarget = pt(23 + 8) || pt(0);
    if (neckTarget) {
      const nx = ((lSh.x + rSh.x) / 2).toFixed(2);
      const ny = ((lSh.y + rSh.y) / 2).toFixed(2);
      parts.push(
        `<line x1="${nx}" y1="${ny}" x2="${neckTarget.x}" y2="${neckTarget.y}" stroke="${pal.limb}" stroke-width="2.5" stroke-linecap="round"/>`,
      );
    }
  }
  for (let i = 5; i <= 16; i++) {
    const p = pt(i);
    if (!p) continue;
    parts.push(
      `<circle cx="${p.x}" cy="${p.y}" r="${safeStyle === "marionette" ? 4 : 3.2}" fill="${pal.jointFill}" stroke="${pal.jointStroke}" stroke-width="1.8"/>`,
    );
  }
  parts.push(`</g>`);

  // 4. Feet (17–22)
  parts.push(`<g data-layer="feet"${rigAttr}>`);
  for (const [a, b] of FEET_EDGES) {
    const pa = pt(a), pb = pt(b);
    if (!pa || !pb) continue;
    parts.push(
      `<line x1="${pa.x}" y1="${pa.y}" x2="${pb.x}" y2="${pb.y}" stroke="${pal.feet}" stroke-width="2.4" stroke-linecap="round"/>`,
    );
  }
  for (let i = 17; i <= 22; i++) {
    const p = pt(i);
    if (!p) continue;
    parts.push(`<circle cx="${p.x}" cy="${p.y}" r="2.2" fill="${pal.feet}"/>`);
  }
  parts.push(`</g>`);

  // 5. Head & 68 Facial Landmarks (23–90)
  parts.push(`<g data-layer="face">`);
  const facePts = [];
  for (let i = 23; i <= 90; i++) {
    const p = pt(i);
    if (p) facePts.push(p);
  }
  if (facePts.length >= 4) {
    let fMinX = Infinity, fMaxX = -Infinity, fMinY = Infinity, fMaxY = -Infinity;
    for (const p of facePts) {
      if (p.x < fMinX) fMinX = p.x;
      if (p.x > fMaxX) fMaxX = p.x;
      if (p.y < fMinY) fMinY = p.y;
      if (p.y > fMaxY) fMaxY = p.y;
    }
    const fcx = (fMinX + fMaxX) / 2;
    const fcy = (fMinY + fMaxY) / 2 - (fMaxY - fMinY) * 0.08;
    const frx = Math.max(8, (fMaxX - fMinX) * 0.62);
    const fry = Math.max(10, (fMaxY - fMinY) * 0.72);
    parts.push(
      `<ellipse cx="${fcx.toFixed(2)}" cy="${fcy.toFixed(2)}" rx="${frx.toFixed(2)}" ry="${fry.toFixed(2)}" fill="${pal.headFill}" stroke="${pal.headStroke}" stroke-width="1.6"/>`,
    );
  } else {
    // Fallback head circle from body nose/ears when face landmarks are low-confidence
    const nose = pt(0), lEar = pt(3), rEar = pt(4);
    if (nose) {
      const rHead = lEar && rEar ? Math.max(9, Math.hypot(lEar.x - rEar.x, lEar.y - rEar.y) * 0.6) : 13;
      parts.push(
        `<circle cx="${nose.x}" cy="${nose.y}" r="${rHead.toFixed(1)}" fill="${pal.headFill}" stroke="${pal.headStroke}" stroke-width="1.6"/>`,
      );
    }
  }
  for (const contour of FACE_CONTOURS) {
    const pts = contour.indices.map((off) => pt(23 + off)).filter(Boolean);
    if (pts.length < 2) continue;
    const d = pts.map((p, idx) => `${idx === 0 ? "M" : "L"}${p.x} ${p.y}`).join(" ") +
      (contour.closed && pts.length === contour.indices.length ? " Z" : "");
    const stroke = contour.id === "jaw"
      ? pal.faceJaw
      : contour.id === "outerLip" || contour.id === "innerLip"
      ? pal.lips
      : pal.faceFeature;
    const sw = contour.id === "outerLip" || contour.id === "leftEye" || contour.id === "rightEye"
      ? 1.25
      : 1.0;
    parts.push(
      `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round"/>`,
    );
  }
  for (let i = 23; i <= 90; i++) {
    const p = pt(i);
    if (!p) continue;
    parts.push(`<circle cx="${p.x}" cy="${p.y}" r="0.95" fill="${pal.faceFeature}" opacity="0.85"/>`);
  }
  parts.push(`</g>`);

  // 6. Left Hand (91–111) & Right Hand (112–132) — 42 finger joints
  for (const hand of [
    { layer: "left-hand", base: 91, color: pal.leftHand },
    { layer: "right-hand", base: 112, color: pal.rightHand },
  ]) {
    parts.push(`<g data-layer="${hand.layer}"${rigAttr}>`);
    for (const [a, b] of HAND_LOCAL_EDGES) {
      const pa = pt(hand.base + a), pb = pt(hand.base + b);
      if (!pa || !pb) continue;
      parts.push(
        `<line x1="${pa.x}" y1="${pa.y}" x2="${pb.x}" y2="${pb.y}" stroke="${hand.color}" stroke-width="1.5" stroke-linecap="round"/>`,
      );
    }
    for (let i = 0; i < 21; i++) {
      const p = pt(hand.base + i);
      if (!p) continue;
      const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
      parts.push(`<circle cx="${p.x}" cy="${p.y}" r="${isTip ? 1.8 : 1.25}" fill="${hand.color}"/>`);
    }
    parts.push(`</g>`);
  }

  parts.push(`</svg>`);
  return parts.join("");
}

/**
 * Filter YOLOv10 detections down to confident `person` bounding boxes for Stage 1 -> Stage 2 handoff.
 */
export function filterPersonDetections(detections, { minScore = 0.3, maxPeople = 8 } = {}) {
  if (!Array.isArray(detections)) return [];
  const cap = Math.max(0, Math.floor(Number(maxPeople) || 0));
  if (cap === 0) return [];
  return detections
    .filter((d) => {
      if (!d || !d.box) return false;
      const isPerson = d.label === "person" || (d.label == null && d.classId === 0);
      if (!isPerson) return false;
      if (!Number.isFinite(d.score) || d.score < minScore) return false;
      const { xmin, ymin, xmax, ymax } = d.box;
      if (
        !Number.isFinite(xmin) ||
        !Number.isFinite(ymin) ||
        !Number.isFinite(xmax) ||
        !Number.isFinite(ymax)
      ) {
        return false;
      }
      return xmax > xmin && ymax > ymin;
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, cap);
}

/**
 * Expand a detected person bounding box by fractional `pad` on each side and clamp to image bounds.
 * Accepts either `{ xmin, ymin, xmax, ymax }` (YOLOv10 format) or `[x, y, w, h]`.
 */
export function expandPersonBox(box, imgW, imgH, pad = 0.12) {
  let x1, y1, x2, y2;
  if (Array.isArray(box)) {
    x1 = Number(box[0]) || 0;
    y1 = Number(box[1]) || 0;
    x2 = x1 + Math.max(0, Number(box[2]) || 0);
    y2 = y1 + Math.max(0, Number(box[3]) || 0);
  } else if (box && typeof box === "object") {
    x1 = Number(box.xmin) || 0;
    y1 = Number(box.ymin) || 0;
    x2 = Number(box.xmax) || x1;
    y2 = Number(box.ymax) || y1;
  } else {
    return { x: 0, y: 0, w: 0, h: 0, box: [0, 0, 0, 0] };
  }
  const bw = Math.max(0, x2 - x1);
  const bh = Math.max(0, y2 - y1);
  const p = Math.max(0, Number(pad) || 0);
  const dx = bw * p;
  const dy = bh * p;
  const nx1 = Math.max(0, x1 - dx);
  const ny1 = Math.max(0, y1 - dy);
  const nx2 = Math.min(imgW, x2 + dx);
  const ny2 = Math.min(imgH, y2 + dy);
  const w = Math.max(0, nx2 - nx1);
  const h = Math.max(0, ny2 - ny1);
  return { x: nx1, y: ny1, w, h, box: [nx1, ny1, w, h] };
}

/**
 * Compute the exact aspect-matched source rectangle used by `cropPerson(bitmap, [x, y, w, h])` in pose.js.
 */
export function computeAspectCropRect(cropBox, inW = IN_W, inH = IN_H) {
  const [bx, by, bw, bh] = Array.isArray(cropBox)
    ? cropBox
    : [cropBox.x, cropBox.y, cropBox.w, cropBox.h];
  const ar = inW / inH;
  const cx = bx + bw / 2;
  const cy = by + bh / 2;
  let w = bw;
  let h = bh;
  if (w / h < ar) w = h * ar;
  else h = w / ar;
  return { x: cx - w / 2, y: cy - h / 2, w, h };
}

/**
 * Project DWPose crop-space keypoints (`0..IN_W`, `0..IN_H`) back into full-scene image pixels.
 */
export function projectKeypointsToScene(kpts, cropBox, inW = IN_W, inH = IN_H) {
  const rect = computeAspectCropRect(cropBox, inW, inH);
  return (Array.isArray(kpts) ? kpts : []).map((p) => ({
    x: rect.x + (p.x / inW) * rect.w,
    y: rect.y + (p.y / inH) * rect.h,
    c: p.c,
  }));
}
