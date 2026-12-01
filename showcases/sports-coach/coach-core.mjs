// Multi-Athlete Sports & Form Analyzer — Pure ESM Biomechanics, Drill Renderer, Flow Sampler & Exporters.
// Zero DOM access at module top level so Node 22 unit tests and Web Workers can import directly.
// Zero raw hex literals anywhere — all colors use rgb()/rgba() or design-system CSS tokens.

export const STAGE_WIDTH = 640;
export const STAGE_HEIGHT = 400;
export const DEFAULT_CLIP_FRAMES = 6;
export const MAX_UPLOAD_BYTES = 120 * 1024 * 1024;
export const MAX_TIMELINE_FRAMES = 12;

// Grounded ONNX model budgets (decimal MB, verified against HF /api/models/...?blobs=true & Stage 0 Chrome probes)
export const RTMO_MODEL_ID = "Xenova/RTMO-s";
export const RTMO_DTYPE = "fp16";
export const RTMO_SIZE_MB = 19.9; // 19,865,885 bytes (onnx/model_fp16.onnx)
export const RTMO_INPUT_SIZE = 640;

export const MOVENET_MODEL_ID = "Xenova/movenet-multipose-lightning";
export const MOVENET_DTYPE = "fp32";
export const MOVENET_SIZE_MB = 19.0; // 19,049,169 bytes (onnx/model.onnx)
export const MOVENET_INPUT_W = 256;
export const MOVENET_INPUT_H = 160;

export const RAFT_MODEL_ID = "opencv/optical_flow_estimation_raft";
export const RAFT_DTYPE = "fp32";
export const RAFT_SIZE_MB = 64.0; // ~64.0 MB (optical_flow_estimation_raft_2023aug.onnx)
export const RAFT_INPUT_W = 480;
export const RAFT_INPUT_H = 360;

export const ORT_VERSION = "1.21.0";

export const COCO_KEYPOINT_NAMES = Object.freeze([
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

export const COCO_SKELETON_EDGES = Object.freeze([
  // Torso
  [5, 6],
  [5, 11],
  [6, 12],
  [11, 12],
  // Left arm
  [5, 7],
  [7, 9],
  // Right arm
  [6, 8],
  [8, 10],
  // Left leg
  [11, 13],
  [13, 15],
  // Right leg
  [12, 14],
  [14, 16],
]);

// High-contrast, WCAG-conscious athlete track colors (canvas overlay only; always paired with A1/A2/A3 badges)
export const ATHLETE_PALETTE = Object.freeze([
  Object.freeze({
    id: 1,
    tag: "A1",
    label: "Athlete #1",
    stroke: "rgb(63, 53, 232)",
    fill: "rgba(63, 53, 232, 0.18)",
    bright: "rgb(140, 180, 255)",
    badgeBg: "rgb(49, 40, 204)",
  }),
  Object.freeze({
    id: 2,
    tag: "A2",
    label: "Athlete #2",
    stroke: "rgb(16, 140, 74)",
    fill: "rgba(16, 140, 74, 0.18)",
    bright: "rgb(110, 231, 156)",
    badgeBg: "rgb(17, 108, 56)",
  }),
  Object.freeze({
    id: 3,
    tag: "A3",
    label: "Athlete #3",
    stroke: "rgb(198, 110, 12)",
    fill: "rgba(198, 110, 12, 0.18)",
    bright: "rgb(245, 196, 100)",
    badgeBg: "rgb(154, 84, 8)",
  }),
  Object.freeze({
    id: 4,
    tag: "A4",
    label: "Athlete #4",
    stroke: "rgb(180, 35, 24)",
    fill: "rgba(180, 35, 24, 0.18)",
    bright: "rgb(248, 138, 144)",
    badgeBg: "rgb(150, 28, 20)",
  }),
  Object.freeze({
    id: 5,
    tag: "A5",
    label: "Athlete #5",
    stroke: "rgb(126, 46, 186)",
    fill: "rgba(126, 46, 186, 0.18)",
    bright: "rgb(206, 154, 250)",
    badgeBg: "rgb(98, 34, 148)",
  }),
  Object.freeze({
    id: 6,
    tag: "A6",
    label: "Athlete #6",
    stroke: "rgb(14, 116, 144)",
    fill: "rgba(14, 116, 144, 0.18)",
    bright: "rgb(103, 212, 236)",
    badgeBg: "rgb(12, 92, 114)",
  }),
]);

export const DRILL_PRESETS = Object.freeze([
  Object.freeze({
    id: "relay-pass",
    title: "Relay Baton Pass",
    subtitle: "3 Runners · Track Sprint",
    expectedAthletes: 3,
    frameCount: DEFAULT_CLIP_FRAMES,
    focusMetric: "Knee drive & horizontal sprint velocity",
    description:
      "Three faceless articulated mannequin sprinters executing a 4×100m baton handoff down a four-lane stadium track.",
    depictsPeople: false,
  }),
  Object.freeze({
    id: "doubles-tennis",
    title: "Doubles Tennis Serve",
    subtitle: "2 Players · Serve & Return",
    expectedAthletes: 2,
    frameCount: DEFAULT_CLIP_FRAMES,
    focusMetric: "Overhead elbow extension & split-step knee bend",
    description:
      "Two faceless articulated mannequin tennis players executing an overhead serve kinetic chain and opposing baseline split-step return.",
    depictsPeople: false,
  }),
  Object.freeze({
    id: "sync-squat",
    title: "Synchronized Squat Pair",
    subtitle: "2 Athletes · Symmetry Audit",
    expectedAthletes: 2,
    frameCount: DEFAULT_CLIP_FRAMES,
    focusMetric: "Knee flexion depth, hip hinge & L/R symmetry diff",
    description:
      "Two faceless articulated mannequin athletes performing synchronized gym squats — Athlete #1 balanced, Athlete #2 with an intentional lateral shift for symmetry coaching.",
    depictsPeople: false,
  }),
]);

export function getDrillPreset(id) {
  return DRILL_PRESETS.find((d) => d.id === id) || DRILL_PRESETS[0];
}

export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function countNonFinite(arr) {
  if (!arr || typeof arr.length !== "number") return 0;
  let bad = 0;
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) bad += 1;
  }
  return bad;
}

// ── Faceless Articulated Mannequin Sports Drill Renderer ────────────────────
// Strictly geometric, smooth-head mannequin figures (zero facial features, zero identifiable people).

function drawTaperedLimb(ctx, p1, p2, w1, w2, darkCol, lightCol) {
  const dx = p2[0] - p1[0];
  const dy = p2[1] - p1[1];
  const len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len;
  const ny = dx / len;
  const grad = ctx.createLinearGradient(
    p1[0] - nx * w1,
    p1[1] - ny * w1,
    p1[0] + nx * w1,
    p1[1] + ny * w1,
  );
  grad.addColorStop(0, darkCol);
  grad.addColorStop(0.45, lightCol);
  grad.addColorStop(1, darkCol);
  ctx.fillStyle = grad;
  const aEnd = Math.atan2(-ny, -nx);
  const aStart = Math.atan2(ny, nx);
  ctx.beginPath();
  ctx.moveTo(p1[0] - nx * w1, p1[1] - ny * w1);
  ctx.lineTo(p2[0] - nx * w2, p2[1] - ny * w2);
  ctx.arc(p2[0], p2[1], w2, aEnd, aStart, false);
  ctx.lineTo(p1[0] + nx * w1, p1[1] + ny * w1);
  ctx.arc(p1[0], p1[1], w1, aStart, aEnd, false);
  ctx.closePath();
  ctx.fill();
}

function drawMannequinFigure(ctx, cx, groundY, scale, pose, opts) {
  const S = scale;
  const {
    jerseyDark = "rgb(34, 70, 168)",
    jerseyLight = "rgb(74, 118, 224)",
    shortDark = "rgb(28, 34, 48)",
    shortLight = "rgb(56, 65, 86)",
    facing = 1,
    baton = false,
    racquet = false,
    barbell = false,
  } = opts || {};

  const pt = (v) => [cx + v[0] * S, groundY + v[1] * S];
  const p = {};
  for (const [k, v] of Object.entries(pose)) p[k] = pt(v);

  const limbDark = "rgb(154, 118, 88)";
  const limbLight = "rgb(218, 184, 152)";
  const shoeDark = "rgb(32, 36, 46)";
  const shoeLight = "rgb(82, 90, 108)";

  // Ground contact shadow
  ctx.fillStyle = "rgba(16, 20, 28, 0.28)";
  ctx.beginPath();
  ctx.ellipse(cx, groundY + 5 * S, 44 * S, 10 * S, 0, 0, Math.PI * 2);
  ctx.fill();

  // Left (back) leg
  drawTaperedLimb(ctx, p.lHip, p.lKnee, 11.5 * S, 8.2 * S, shortDark, shortLight);
  drawTaperedLimb(ctx, p.lKnee, p.lAnkle, 7.8 * S, 5.2 * S, limbDark, limbLight);
  drawTaperedLimb(
    ctx,
    p.lAnkle,
    [p.lAnkle[0] + 15 * facing * S, p.lAnkle[1] + 4 * S],
    6 * S,
    5 * S,
    shoeDark,
    shoeLight,
  );

  // Left (back) arm
  drawTaperedLimb(ctx, p.lShoulder, p.lElbow, 7.2 * S, 5.6 * S, limbDark, limbLight);
  drawTaperedLimb(ctx, p.lElbow, p.lWrist, 5.4 * S, 4.2 * S, limbDark, limbLight);

  // Torso (shaded jersey)
  const gTorso = ctx.createLinearGradient(
    p.lShoulder[0] - 8 * S,
    p.lShoulder[1],
    p.rShoulder[0] + 8 * S,
    p.rHip[1],
  );
  gTorso.addColorStop(0, jerseyDark);
  gTorso.addColorStop(0.5, jerseyLight);
  gTorso.addColorStop(1, jerseyDark);
  ctx.fillStyle = gTorso;
  ctx.beginPath();
  ctx.moveTo(p.lShoulder[0] - 9 * S, p.lShoulder[1] - 5 * S);
  ctx.lineTo(p.rShoulder[0] + 9 * S, p.rShoulder[1] - 5 * S);
  ctx.lineTo(p.rHip[0] + 8 * S, p.rHip[1] + 7 * S);
  ctx.lineTo(p.lHip[0] - 8 * S, p.lHip[1] + 7 * S);
  ctx.closePath();
  ctx.fill();

  // Pelvis / athletic shorts
  ctx.fillStyle = shortDark;
  ctx.beginPath();
  ctx.moveTo(p.lHip[0] - 10 * S, p.lHip[1] - 2 * S);
  ctx.lineTo(p.rHip[0] + 10 * S, p.rHip[1] - 2 * S);
  ctx.lineTo(p.rHip[0] + 12 * S, p.rHip[1] + 19 * S);
  ctx.lineTo(p.lHip[0] - 12 * S, p.lHip[1] + 19 * S);
  ctx.closePath();
  ctx.fill();

  // Right (front) leg
  drawTaperedLimb(ctx, p.rHip, p.rKnee, 12 * S, 8.5 * S, shortDark, shortLight);
  drawTaperedLimb(ctx, p.rKnee, p.rAnkle, 8 * S, 5.4 * S, limbDark, limbLight);
  drawTaperedLimb(
    ctx,
    p.rAnkle,
    [p.rAnkle[0] + 16 * facing * S, p.rAnkle[1] + 4 * S],
    6.2 * S,
    5 * S,
    shoeDark,
    shoeLight,
  );

  // Smooth neck + faceless geometric mannequin head (explicitly ZERO facial features)
  const shoulderMid = [(p.lShoulder[0] + p.rShoulder[0]) / 2, (p.lShoulder[1] + p.rShoulder[1]) / 2];
  const neckTop = [p.head[0], p.head[1] + 14 * S];
  drawTaperedLimb(ctx, shoulderMid, neckTop, 6.5 * S, 5.5 * S, limbDark, limbLight);

  const gHead = ctx.createRadialGradient(
    p.head[0] - 4 * S,
    p.head[1] - 5 * S,
    2 * S,
    p.head[0],
    p.head[1],
    17 * S,
  );
  gHead.addColorStop(0, "rgb(234, 206, 180)");
  gHead.addColorStop(0.68, "rgb(180, 142, 110)");
  gHead.addColorStop(1, "rgb(122, 92, 68)");
  ctx.fillStyle = gHead;
  ctx.beginPath();
  ctx.ellipse(p.head[0], p.head[1], 13 * S, 16 * S, 0.08 * facing, 0, Math.PI * 2);
  ctx.fill();

  // Front arm
  drawTaperedLimb(ctx, p.rShoulder, p.rElbow, 7.6 * S, 5.8 * S, limbDark, limbLight);
  drawTaperedLimb(ctx, p.rElbow, p.rWrist, 5.6 * S, 4.3 * S, limbDark, limbLight);

  // Optional sport props (geometric only)
  if (baton) {
    ctx.strokeStyle = "rgb(245, 198, 42)";
    ctx.lineWidth = 6 * S;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(p.rWrist[0] - 4 * S, p.rWrist[1] + 4 * S);
    ctx.lineTo(p.rWrist[0] + 22 * S, p.rWrist[1] - 6 * S);
    ctx.stroke();
  }
  if (racquet) {
    const dx = p.rWrist[0] - p.rElbow[0];
    const dy = p.rWrist[1] - p.rElbow[1];
    const ang = Math.atan2(dy, dx);
    const tipX = p.rWrist[0] + Math.cos(ang) * 32 * S;
    const tipY = p.rWrist[1] + Math.sin(ang) * 32 * S;
    ctx.strokeStyle = "rgb(36, 42, 54)";
    ctx.lineWidth = 4 * S;
    ctx.beginPath();
    ctx.moveTo(p.rWrist[0], p.rWrist[1]);
    ctx.lineTo(tipX, tipY);
    ctx.stroke();
    ctx.strokeStyle = "rgb(236, 92, 48)";
    ctx.lineWidth = 3.2 * S;
    ctx.beginPath();
    ctx.ellipse(
      tipX + Math.cos(ang) * 18 * S,
      tipY + Math.sin(ang) * 18 * S,
      19 * S,
      12 * S,
      ang,
      0,
      Math.PI * 2,
    );
    ctx.stroke();
  }
  if (barbell) {
    ctx.strokeStyle = "rgb(66, 72, 84)";
    ctx.lineWidth = 4.5 * S;
    ctx.beginPath();
    ctx.moveTo(p.lWrist[0] - 18 * S, p.lWrist[1]);
    ctx.lineTo(p.rWrist[0] + 18 * S, p.rWrist[1]);
    ctx.stroke();
    ctx.fillStyle = "rgb(38, 42, 52)";
    ctx.fillRect(p.lWrist[0] - 24 * S, p.lWrist[1] - 14 * S, 8 * S, 28 * S);
    ctx.fillRect(p.rWrist[0] + 16 * S, p.rWrist[1] - 14 * S, 8 * S, 28 * S);
  }
}

export function renderDrillFrame(ctx, drillId, frameIndex, frameCount = DEFAULT_CLIP_FRAMES) {
  const W = ctx.canvas.width;
  const H = ctx.canvas.height;
  const denom = Math.max(1, frameCount - 1);
  const t = clamp(frameIndex / denom, 0, 1);

  ctx.save();
  ctx.clearRect(0, 0, W, H);

  if (drillId === "doubles-tennis") {
    // Hard-court stadium backdrop
    const sky = ctx.createLinearGradient(0, 0, 0, H * 0.4);
    sky.addColorStop(0, "rgb(174, 208, 238)");
    sky.addColorStop(1, "rgb(228, 238, 246)");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, W, H * 0.42);

    // Stadium green perimeter wall
    ctx.fillStyle = "rgb(36, 94, 72)";
    ctx.fillRect(0, H * 0.36, W, H * 0.16);

    // Blue hard court surface
    const court = ctx.createLinearGradient(0, H * 0.52, 0, H);
    court.addColorStop(0, "rgb(48, 108, 174)");
    court.addColorStop(1, "rgb(34, 82, 142)");
    ctx.fillStyle = court;
    ctx.fillRect(0, H * 0.52, W, H * 0.48);

    // Court lines
    ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(20, H * 0.58);
    ctx.lineTo(W - 20, H * 0.58);
    ctx.moveTo(10, H * 0.92);
    ctx.lineTo(W - 10, H * 0.92);
    ctx.moveTo(W * 0.5, H * 0.58);
    ctx.lineTo(W * 0.5, H * 0.92);
    ctx.stroke();

    // Center net
    ctx.strokeStyle = "rgba(245, 248, 252, 0.92)";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(W * 0.5, H * 0.49);
    ctx.lineTo(W * 0.5, H * 0.78);
    ctx.stroke();

    // Server (Athlete #1): transitions from trophy bend -> full overhead serve extension -> follow-through
    const lift = Math.sin(t * Math.PI);
    const swing = clamp((t - 0.15) / 0.7, 0, 1);
    const serverPose = {
      head: [6 + swing * 6, -156 - lift * 10],
      lShoulder: [-14, -128 - lift * 8],
      rShoulder: [16, -130 - lift * 10],
      lElbow: [-28, -104 - (1 - swing) * 18],
      lWrist: [-16, -126 - (1 - swing) * 20],
      rElbow: [28 + swing * 10, -138 - lift * 18],
      rWrist: [24 + swing * 30, -166 - lift * 20 + Math.max(0, t - 0.65) * 80],
      lHip: [-11, -74 - lift * 6],
      rHip: [12, -74 - lift * 6],
      lKnee: [-16 - (1 - lift) * 14, -38 - lift * 4],
      rKnee: [18 + (1 - lift) * 14, -38 - lift * 4],
      lAnkle: [-18, -4 - lift * 6],
      rAnkle: [20, -4 - lift * 4],
    };

    // Returner (Athlete #2): athletic split-step -> forehand lunge toward incoming ball
    const crouch = Math.sin(t * Math.PI * 0.95);
    const lunge = t * 26;
    const returnPose = {
      head: [-4 - lunge * 0.2, -148 + crouch * 12],
      lShoulder: [-15, -120 + crouch * 10],
      rShoulder: [15, -120 + crouch * 10],
      lElbow: [-32 - crouch * 10, -96 + crouch * 8],
      lWrist: [-44 - crouch * 12, -84 + crouch * 6],
      rElbow: [30, -94 + crouch * 8],
      rWrist: [18 - crouch * 14, -84 + crouch * 6],
      lHip: [-12, -70 + crouch * 10],
      rHip: [12, -70 + crouch * 10],
      lKnee: [-24 - crouch * 10, -34 + crouch * 6],
      rKnee: [24 + crouch * 10, -34 + crouch * 6],
      lAnkle: [-30 - crouch * 6, -4],
      rAnkle: [28 + crouch * 6, -4],
    };

    drawMannequinFigure(ctx, 165 + t * 24, 336, 1.08, serverPose, {
      jerseyDark: "rgb(34, 70, 168)",
      jerseyLight: "rgb(78, 122, 228)",
      shortDark: "rgb(26, 32, 46)",
      shortLight: "rgb(56, 66, 88)",
      facing: 1,
      racquet: true,
    });
    drawMannequinFigure(ctx, 480 - lunge, 332, 1.06, returnPose, {
      jerseyDark: "rgb(20, 124, 74)",
      jerseyLight: "rgb(56, 174, 114)",
      shortDark: "rgb(26, 32, 46)",
      shortLight: "rgb(56, 66, 88)",
      facing: -1,
      racquet: true,
    });

    // Tennis ball arc across net
    const bx = 210 + t * 245;
    const by = 115 - Math.sin(t * Math.PI) * 34 + t * 88;
    ctx.fillStyle = "rgb(218, 240, 56)";
    ctx.beginPath();
    ctx.arc(bx, by, 7, 0, Math.PI * 2);
    ctx.fill();
  } else if (drillId === "sync-squat") {
    // High-contrast performance studio gym backdrop (cool slate wall so warm limbs & jerseys pop cleanly)
    const wall = ctx.createLinearGradient(0, 0, 0, H * 0.62);
    wall.addColorStop(0, "rgb(58, 76, 98)");
    wall.addColorStop(1, "rgb(88, 110, 134)");
    ctx.fillStyle = wall;
    ctx.fillRect(0, 0, W, H * 0.64);

    // Subtle gym wall panels (kept wide of athlete silhouettes)
    ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
    ctx.lineWidth = 2;
    for (const gx of [64, 320, 576]) {
      ctx.beginPath();
      ctx.moveTo(gx, 24);
      ctx.lineTo(gx, H * 0.62);
      ctx.stroke();
    }

    // Performance turf / wood lifting floor
    const floor = ctx.createLinearGradient(0, H * 0.62, 0, H);
    floor.addColorStop(0, "rgb(142, 114, 84)");
    floor.addColorStop(1, "rgb(104, 80, 58)");
    ctx.fillStyle = floor;
    ctx.fillRect(0, H * 0.62, W, H * 0.38);

    // Horizontal parallel-depth reference marker
    ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(40, H * 0.72);
    ctx.lineTo(W - 40, H * 0.72);
    ctx.stroke();

    // Depth phase: descend frames 0->3, ascend frames 3->5
    const depth = Math.sin(clamp(t * 1.15, 0, 1) * Math.PI);

    // Athlete #1: Balanced symmetric bodyweight athletic squat (arms out for counterbalance)
    const squatBalanced = {
      head: [0, -158 + depth * 34],
      lShoulder: [-20, -130 + depth * 32],
      rShoulder: [20, -130 + depth * 32],
      lElbow: [-42, -104 + depth * 28],
      rElbow: [42, -104 + depth * 28],
      lWrist: [-54, -84 + depth * 20],
      rWrist: [54, -84 + depth * 20],
      lHip: [-15, -76 + depth * 30],
      rHip: [15, -76 + depth * 30],
      lKnee: [-24 - depth * 18, -40 + depth * 10],
      rKnee: [24 + depth * 18, -40 + depth * 10],
      lAnkle: [-24, -4],
      rAnkle: [24, -4],
    };

    // Athlete #2: Asymmetric lateral hip shift & uneven arm/knee bend (triggers real L/R Symmetry Diff alert!)
    const asym = depth;
    const squatAsym = {
      head: [8 * asym, -158 + depth * 30],
      lShoulder: [-18 + 6 * asym, -130 + depth * 24],
      rShoulder: [22 + 8 * asym, -126 + depth * 36],
      lElbow: [-44, -106 + depth * 12],
      rElbow: [46, -98 + depth * 36],
      lWrist: [-56, -122 + depth * 10],
      rWrist: [56, -74 + depth * 34],
      lHip: [-13 + 8 * asym, -76 + depth * 22],
      rHip: [19 + 8 * asym, -72 + depth * 34],
      lKnee: [-18 - depth * 6, -40 + depth * 4],
      rKnee: [30 + depth * 24, -38 + depth * 14],
      lAnkle: [-24, -4],
      rAnkle: [26, -4],
    };

    drawMannequinFigure(ctx, 185, 342, 1.1, squatBalanced, {
      jerseyDark: "rgb(34, 70, 168)",
      jerseyLight: "rgb(78, 122, 228)",
      shortDark: "rgb(26, 32, 46)",
      shortLight: "rgb(56, 66, 88)",
      facing: 1,
    });
    drawMannequinFigure(ctx, 455, 342, 1.1, squatAsym, {
      jerseyDark: "rgb(178, 96, 18)",
      jerseyLight: "rgb(226, 146, 52)",
      shortDark: "rgb(26, 32, 46)",
      shortLight: "rgb(56, 66, 88)",
      facing: 1,
    });
  } else {
    // Default: relay-pass (3 Runners on stadium track)
    const sky = ctx.createLinearGradient(0, 0, 0, H * 0.44);
    sky.addColorStop(0, "rgb(176, 206, 234)");
    sky.addColorStop(1, "rgb(230, 238, 244)");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, W, H * 0.45);

    // Infield turf
    ctx.fillStyle = "rgb(76, 124, 72)";
    ctx.fillRect(0, H * 0.41, W, H * 0.16);

    // 4-lane terracotta athletics track
    const track = ctx.createLinearGradient(0, H * 0.55, 0, H);
    track.addColorStop(0, "rgb(180, 79, 61)");
    track.addColorStop(1, "rgb(138, 56, 42)");
    ctx.fillStyle = track;
    ctx.fillRect(0, H * 0.55, W, H * 0.45);

    // White lane lines & exchange zone tick
    ctx.strokeStyle = "rgba(255, 255, 255, 0.78)";
    ctx.lineWidth = 2.5;
    for (const yf of [0.61, 0.74, 0.87]) {
      ctx.beginPath();
      ctx.moveTo(0, H * yf);
      ctx.lineTo(W, H * yf);
      ctx.stroke();
    }
    ctx.strokeStyle = "rgba(248, 214, 72, 0.8)";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(W * 0.42, H * 0.57);
    ctx.lineTo(W * 0.42, H * 0.96);
    ctx.stroke();

    const makeSprinter = (phase, reachForward = false) => {
      const s = Math.sin(phase);
      return {
        head: [10, -152 + Math.abs(s) * 4],
        lShoulder: [-8, -124],
        rShoulder: [12, -122],
        lElbow: [-26 - s * 14, -96],
        rElbow: [reachForward ? 34 : 28 + s * 12, reachForward ? -106 : -98],
        lWrist: [-10 - s * 16, -78],
        rWrist: [reachForward ? 56 : 44 + s * 16, reachForward ? -114 : -108],
        lHip: [-6, -72],
        rHip: [10, -72],
        lKnee: [-22 - s * 18, -36 - Math.max(0, -s) * 10],
        rKnee: [24 + s * 18, -38 - Math.max(0, s) * 10],
        lAnkle: [-40 - s * 22, -4 - Math.max(0, -s) * 12],
        rAnkle: [18 + s * 22, -6 - Math.max(0, s) * 12],
      };
    };

    const shift = t * 88;
    drawMannequinFigure(ctx, 102 + shift, 318, 1.05, makeSprinter(0.6 + t * 2.6, true), {
      jerseyDark: "rgb(34, 70, 168)",
      jerseyLight: "rgb(78, 122, 228)",
      shortDark: "rgb(26, 32, 46)",
      shortLight: "rgb(56, 66, 88)",
      facing: 1,
      baton: true,
    });
    drawMannequinFigure(ctx, 294 + shift * 1.12, 334, 1.12, makeSprinter(2.3 + t * 2.8, false), {
      jerseyDark: "rgb(20, 124, 74)",
      jerseyLight: "rgb(56, 174, 114)",
      shortDark: "rgb(26, 32, 46)",
      shortLight: "rgb(56, 66, 88)",
      facing: 1,
    });
    drawMannequinFigure(ctx, 478 + shift * 0.92, 322, 1.05, makeSprinter(1.2 + t * 2.4, false), {
      jerseyDark: "rgb(178, 96, 18)",
      jerseyLight: "rgb(226, 146, 52)",
      shortDark: "rgb(26, 32, 46)",
      shortLight: "rgb(56, 66, 88)",
      facing: 1,
    });
  }

  ctx.restore();
}

// ── Biomechanical Joint-Angle Protractor & Multi-Athlete Tracking ───────────

export function computeJointAngleDeg(a, b, c, minConf = 0.2) {
  if (!a || !b || !c) return null;
  if (
    !Number.isFinite(a.x) || !Number.isFinite(a.y) ||
    !Number.isFinite(b.x) || !Number.isFinite(b.y) ||
    !Number.isFinite(c.x) || !Number.isFinite(c.y)
  ) {
    return null;
  }
  if ((a.score ?? 1) < minConf || (b.score ?? 1) < minConf || (c.score ?? 1) < minConf) {
    return null;
  }
  const v1x = a.x - b.x;
  const v1y = a.y - b.y;
  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const m1 = Math.hypot(v1x, v1y);
  const m2 = Math.hypot(v2x, v2y);
  if (m1 < 1e-3 || m2 < 1e-3) return null;
  const cos = clamp((v1x * v2x + v1y * v2y) / (m1 * m2), -1, 1);
  return Math.round((Math.acos(cos) * 180) / Math.PI * 10) / 10;
}

export function computeTorsoLeanDeg(keypoints, minConf = 0.2) {
  const ls = keypoints[5];
  const rs = keypoints[6];
  const lh = keypoints[11];
  const rh = keypoints[12];
  const shPts = [ls, rs].filter((k) => k && (k.score ?? 0) >= minConf);
  const hipPts = [lh, rh].filter((k) => k && (k.score ?? 0) >= minConf);
  if (!shPts.length || !hipPts.length) return null;
  const sx = shPts.reduce((s, p) => s + p.x, 0) / shPts.length;
  const sy = shPts.reduce((s, p) => s + p.y, 0) / shPts.length;
  const hx = hipPts.reduce((s, p) => s + p.x, 0) / hipPts.length;
  const hy = hipPts.reduce((s, p) => s + p.y, 0) / hipPts.length;
  const dx = sx - hx;
  const dy = hy - sy; // upward is positive
  if (Math.hypot(dx, dy) < 1e-3) return null;
  const deg = (Math.atan2(Math.abs(dx), Math.max(1e-3, dy)) * 180) / Math.PI;
  return Math.round(deg * 10) / 10;
}

export function computeAthleteBiomechanics(keypoints, minConf = 0.2) {
  const kp = Array.isArray(keypoints) ? keypoints : [];
  const leftKnee = computeJointAngleDeg(kp[11], kp[13], kp[15], minConf);
  const rightKnee = computeJointAngleDeg(kp[12], kp[14], kp[16], minConf);
  const leftHip = computeJointAngleDeg(kp[5], kp[11], kp[13], minConf);
  const rightHip = computeJointAngleDeg(kp[6], kp[12], kp[14], minConf);
  const leftElbow = computeJointAngleDeg(kp[5], kp[7], kp[9], minConf);
  const rightElbow = computeJointAngleDeg(kp[6], kp[8], kp[10], minConf);
  const torsoLean = computeTorsoLeanDeg(kp, minConf);

  const avgPair = (l, r) => {
    if (l != null && r != null) return Math.round(((l + r) / 2) * 10) / 10;
    return l != null ? l : r;
  };
  const diffPair = (l, r) => (l != null && r != null ? Math.round(Math.abs(l - r) * 10) / 10 : null);

  const kneeFlexion = avgPair(leftKnee, rightKnee);
  const hipHinge = avgPair(leftHip, rightHip);
  const elbowExtension = avgPair(leftElbow, rightElbow);

  const kneeDiff = diffPair(leftKnee, rightKnee);
  const hipDiff = diffPair(leftHip, rightHip);
  const elbowDiff = diffPair(leftElbow, rightElbow);
  const diffs = [kneeDiff, hipDiff, elbowDiff].filter((d) => d != null);
  const symmetryDiffDeg = diffs.length
    ? Math.round((diffs.reduce((s, d) => s + d, 0) / diffs.length) * 10) / 10
    : null;

  let symmetryGrade = "Insufficient bilateral joints";
  let cue = "Ensure full left and right limbs are visible for bilateral form grading.";
  if (symmetryDiffDeg != null) {
    if (symmetryDiffDeg <= 8) {
      symmetryGrade = "Balanced";
      cue = kneeFlexion != null && kneeFlexion < 115
        ? "Deep athletic knee flexion with balanced bilateral alignment."
        : "Balanced left-to-right limb mechanics across tracked joints.";
    } else if (symmetryDiffDeg <= 16) {
      symmetryGrade = "Mild Drift";
      cue = kneeDiff != null && kneeDiff >= (hipDiff ?? 0) && kneeDiff >= (elbowDiff ?? 0)
        ? `Knee flexion differs by ${kneeDiff.toFixed(1)}° left vs right (active stride or slight load bias).`
        : `Moderate bilateral spread (${symmetryDiffDeg.toFixed(1)}°) — monitor hip and arm symmetry.`;
    } else {
      symmetryGrade = "Asymmetric";
      cue = `Notable ${symmetryDiffDeg.toFixed(1)}° L/R divergence (knee Δ${kneeDiff ?? "—"}°, hip Δ${hipDiff ?? "—"}°, elbow Δ${elbowDiff ?? "—"}°).`;
    }
  }

  return {
    leftKnee,
    rightKnee,
    kneeFlexion,
    kneeDiff,
    leftHip,
    rightHip,
    hipHinge,
    hipDiff,
    leftElbow,
    rightElbow,
    elbowExtension,
    elbowDiff,
    torsoLean,
    symmetryDiffDeg,
    symmetryGrade,
    cue,
  };
}

export function sortAndAssignAthletes(rawDetections, {
  boxThreshold = 0.25,
  kptThreshold = 0.2,
  minVisibleKeypoints = 5,
  maxAthletes = 6,
  previousAthletes = null,
} = {}) {
  const valid = [];
  for (const det of rawDetections || []) {
    if (!det || !Number.isFinite(det.score) || det.score < boxThreshold) continue;
    const kpts = Array.isArray(det.keypoints) ? det.keypoints : [];
    const visCount = kpts.filter(
      (k) => k && Number.isFinite(k.x) && Number.isFinite(k.y) && (k.score ?? 0) >= kptThreshold,
    ).length;
    if (visCount < minVisibleKeypoints) continue;

    const [x1, y1, x2, y2] = det.bbox;
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2;
    valid.push({
      score: Math.round(det.score * 1000) / 1000,
      bbox: [Math.round(x1 * 10) / 10, Math.round(y1 * 10) / 10, Math.round(x2 * 10) / 10, Math.round(y2 * 10) / 10],
      centroid: [Math.round(cx * 10) / 10, Math.round(cy * 10) / 10],
      visibleKeypoints: visCount,
      keypoints: kpts.map((k, idx) => ({
        index: idx,
        name: COCO_KEYPOINT_NAMES[idx] || `kp_${idx}`,
        x: Math.round(k.x * 10) / 10,
        y: Math.round(k.y * 10) / 10,
        score: Math.round((k.score ?? 0) * 1000) / 1000,
      })),
      biomechanics: computeAthleteBiomechanics(kpts, kptThreshold),
      velocity: null,
    });
  }

  // Keep highest-confidence detections up to maxAthletes, then order left-to-right for stable track IDs
  valid.sort((a, b) => b.score - a.score);
  const top = valid.slice(0, maxAthletes);
  top.sort((a, b) => a.centroid[0] - b.centroid[0]);

  // If previousAthletes provided, preserve athleteId continuity via greedy nearest-centroid matching
  if (Array.isArray(previousAthletes) && previousAthletes.length > 0 && top.length > 0) {
    const usedPrev = new Set();
    const assignedIds = new Array(top.length).fill(null);
    const pairs = [];
    for (let i = 0; i < top.length; i++) {
      for (let j = 0; j < previousAthletes.length; j++) {
        const p = previousAthletes[j];
        const dist = Math.hypot(top[i].centroid[0] - p.centroid[0], top[i].centroid[1] - p.centroid[1]);
        if (dist < 140) pairs.push({ i, prevId: p.athleteId, j, dist });
      }
    }
    pairs.sort((a, b) => a.dist - b.dist);
    const usedIds = new Set();
    for (const pair of pairs) {
      if (assignedIds[pair.i] != null || usedPrev.has(pair.j) || usedIds.has(pair.prevId)) continue;
      assignedIds[pair.i] = pair.prevId;
      usedPrev.add(pair.j);
      usedIds.add(pair.prevId);
    }
    let nextId = 1;
    for (let i = 0; i < top.length; i++) {
      if (assignedIds[i] == null) {
        while (usedIds.has(nextId)) nextId += 1;
        assignedIds[i] = nextId;
        usedIds.add(nextId);
      }
      top[i].athleteId = assignedIds[i];
      top[i].palette = ATHLETE_PALETTE[(assignedIds[i] - 1) % ATHLETE_PALETTE.length];
    }
    top.sort((a, b) => a.athleteId - b.athleteId);
    return top;
  }

  return top.map((ath, idx) => ({
    ...ath,
    athleteId: idx + 1,
    palette: ATHLETE_PALETTE[idx % ATHLETE_PALETTE.length],
  }));
}

// ── RAFT Optical Flow Per-Athlete Velocity Sampling ─────────────────────────

export function sampleAthleteVelocityFromFlow(
  athlete,
  flowU,
  flowV,
  flowW,
  flowH,
  stageW = STAGE_WIDTH,
  stageH = STAGE_HEIGHT,
) {
  if (!athlete || !flowU || !flowV || !flowW || !flowH) return null;
  const [x1, y1, x2, y2] = athlete.bbox;
  const fx1 = clamp(Math.floor((x1 / stageW) * flowW), 0, flowW - 1);
  const fy1 = clamp(Math.floor((y1 / stageH) * flowH), 0, flowH - 1);
  const fx2 = clamp(Math.ceil((x2 / stageW) * flowW), fx1 + 1, flowW);
  const fy2 = clamp(Math.ceil((y2 / stageH) * flowH), fy1 + 1, flowH);

  let sumU = 0;
  let sumV = 0;
  let sumMag = 0;
  let peakMag = 0;
  let count = 0;
  const step = 2;
  const sx = stageW / flowW;
  const sy = stageH / flowH;

  for (let y = fy1; y < fy2; y += step) {
    const row = y * flowW;
    for (let x = fx1; x < fx2; x += step) {
      const idx = row + x;
      const u = flowU[idx] * sx;
      const v = flowV[idx] * sy;
      if (!Number.isFinite(u) || !Number.isFinite(v)) continue;
      const mag = Math.hypot(u, v);
      sumU += u;
      sumV += v;
      sumMag += mag;
      if (mag > peakMag) peakMag = mag;
      count += 1;
    }
  }
  if (!count) return null;
  const meanVx = sumU / count;
  const meanVy = sumV / count;
  const meanSpeedPx = sumMag / count;
  const headingDeg = ((Math.atan2(meanVy, meanVx) * 180) / Math.PI + 360) % 360;

  return {
    meanVx: Math.round(meanVx * 100) / 100,
    meanVy: Math.round(meanVy * 100) / 100,
    meanSpeedPx: Math.round(meanSpeedPx * 100) / 100,
    peakSpeedPx: Math.round(peakMag * 100) / 100,
    headingDeg: Math.round(headingDeg * 10) / 10,
    samples: count,
  };
}

export function extractFlowArrowField(
  flowU,
  flowV,
  flowW,
  flowH,
  {
    stageW = STAGE_WIDTH,
    stageH = STAGE_HEIGHT,
    gridCols = 20,
    gridRows = 12,
    minMagPx = 1.2,
  } = {},
) {
  if (!flowU || !flowV || !flowW || !flowH) return [];
  const arrows = [];
  const sx = stageW / flowW;
  const sy = stageH / flowH;
  const cellW = flowW / gridCols;
  const cellH = flowH / gridRows;

  for (let gy = 0; gy < gridRows; gy++) {
    const fy = clamp(Math.floor((gy + 0.5) * cellH), 0, flowH - 1);
    for (let gx = 0; gx < gridCols; gx++) {
      const fx = clamp(Math.floor((gx + 0.5) * cellW), 0, flowW - 1);
      const idx = fy * flowW + fx;
      const vx = flowU[idx] * sx;
      const vy = flowV[idx] * sy;
      if (!Number.isFinite(vx) || !Number.isFinite(vy)) continue;
      const mag = Math.hypot(vx, vy);
      if (mag < minMagPx) continue;
      arrows.push({
        x: Math.round(fx * sx * 10) / 10,
        y: Math.round(fy * sy * 10) / 10,
        vx: Math.round(vx * 100) / 100,
        vy: Math.round(vy * 100) / 100,
        mag: Math.round(mag * 100) / 100,
      });
    }
  }
  return arrows;
}

// ── OWASP-Safe Formula-Neutralized CSV & Telemetry JSON Builders ────────────

export function sanitizeFormulaText(value) {
  const cleaned = String(value ?? "").replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F\r\n]+/g, " ");
  if (/^[=+\-@\t\r]/.test(cleaned)) {
    return `'${cleaned}`;
  }
  return cleaned;
}

export function sanitizeCsvCell(value) {
  if (typeof value === "number") {
    return Number.isFinite(value) ? String(value) : "";
  }
  const safe = sanitizeFormulaText(value);
  if (/[",\n\r]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function buildBiomechanicsCsv({ drillName, poseEngine, frames }) {
  const header = [
    "drill",
    "frame_index",
    "athlete_id",
    "pose_engine",
    "confidence",
    "knee_left_deg",
    "knee_right_deg",
    "knee_flexion_deg",
    "hip_left_deg",
    "hip_right_deg",
    "hip_hinge_deg",
    "elbow_left_deg",
    "elbow_right_deg",
    "elbow_extension_deg",
    "torso_lean_deg",
    "symmetry_diff_deg",
    "symmetry_grade",
    "flow_mean_px_per_frame",
    "flow_peak_px_per_frame",
    "flow_heading_deg",
    "coaching_cue",
  ];
  const rows = [header.join(",")];
  const safeDrill = sanitizeCsvCell(drillName || "Custom Clip");
  const safeEngine = sanitizeCsvCell(poseEngine || RTMO_MODEL_ID);

  for (let fi = 0; fi < (frames || []).length; fi++) {
    const frame = frames[fi];
    const athletes = frame?.athletes || [];
    for (const ath of athletes) {
      const b = ath.biomechanics || {};
      const v = ath.velocity || {};
      rows.push(
        [
          safeDrill,
          fi + 1,
          ath.athleteId,
          safeEngine,
          ath.score ?? "",
          b.leftKnee ?? "",
          b.rightKnee ?? "",
          b.kneeFlexion ?? "",
          b.leftHip ?? "",
          b.rightHip ?? "",
          b.hipHinge ?? "",
          b.leftElbow ?? "",
          b.rightElbow ?? "",
          b.elbowExtension ?? "",
          b.torsoLean ?? "",
          b.symmetryDiffDeg ?? "",
          sanitizeCsvCell(b.symmetryGrade || ""),
          v.meanSpeedPx ?? "",
          v.peakSpeedPx ?? "",
          v.headingDeg ?? "",
          sanitizeCsvCell(b.cue || ""),
        ].join(","),
      );
    }
  }
  return rows.join("\n") + "\n";
}

export function buildBiomechanicsJson({
  drillId,
  drillName,
  sourceKind,
  poseEngine,
  width = STAGE_WIDTH,
  height = STAGE_HEIGHT,
  frames = [],
  nanCount = 0,
}) {
  return JSON.stringify(
    {
      schema: "webai.sports-coach-report.v1",
      generatedAt: new Date().toISOString(),
      clip: {
        id: sanitizeFormulaText(drillId || "custom"),
        name: sanitizeFormulaText(drillName || "Custom Clip"),
        sourceKind: sanitizeFormulaText(sourceKind || "procedural-drill"),
        width,
        height,
        frameCount: frames.length,
      },
      models: {
        stage1PosePrimary: {
          id: RTMO_MODEL_ID,
          dtype: RTMO_DTYPE,
          sizeMB: RTMO_SIZE_MB,
          runtime: `onnxruntime-web ${ORT_VERSION} (WASM)`,
          license: "Apache-2.0",
        },
        stage1PoseRealtime: {
          id: MOVENET_MODEL_ID,
          dtype: MOVENET_DTYPE,
          sizeMB: MOVENET_SIZE_MB,
          runtime: `onnxruntime-web ${ORT_VERSION} (WASM)`,
          license: "Apache-2.0",
        },
        stage2OpticalFlow: {
          id: RAFT_MODEL_ID,
          dtype: RAFT_DTYPE,
          sizeMB: RAFT_SIZE_MB,
          runtime: `onnxruntime-web ${ORT_VERSION} (WASM · shared ../../models/raft-optical-flow/worker.js)`,
          license: "BSD-3-Clause / MIT ONNX",
        },
        activePoseEngine: sanitizeFormulaText(poseEngine || RTMO_MODEL_ID),
      },
      integrity: {
        nanCount,
        depictsIdentifiablePerson: false,
      },
      frames: frames.map((f, idx) => ({
        frameIndex: idx + 1,
        poseMs: f.poseMs ?? null,
        flowMs: f.flowMs ?? null,
        flowMeanMagPx: f.flowStats?.meanMag ?? null,
        flowMaxMagPx: f.flowStats?.maxMag ?? null,
        athletes: (f.athletes || []).map((a) => ({
          athleteId: a.athleteId,
          score: a.score,
          bbox: a.bbox,
          visibleKeypoints: a.visibleKeypoints,
          biomechanics: {
            ...a.biomechanics,
            cue: sanitizeFormulaText(a.biomechanics?.cue || ""),
          },
          velocity: a.velocity || null,
        })),
      })),
    },
    null,
    2,
  );
}
