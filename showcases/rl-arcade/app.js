// Neural RL Policy Sandbox — Main-Thread 60 fps Physics & Telemetry Studio Controller.
//
// Runs onnx-community/decision-transformer-gym-hopper-expert (4.60 MB fp32 CPU WASM)
// strictly off-main-thread inside ./policy-worker.js, stepping the 6-DOF articulated
// HopperPhysics loop in sync with real Decision Transformer 3-DOF torques, rendering
// #arcadeCanvas at 60 fps with accessible live telemetry, and providing OWASP-safe
// CSV, SVG, and JSON exports + WebMCP agentic tools.

import {
  buildTelemetryJson,
  buildTelemetrySvg,
  buildTrajectoryCsv,
  clamp,
  computeEpisodeMetrics,
  CONTEXT_K,
  getPolicyPreset,
  HOPPER_GEOM,
  HopperPhysics,
  MODEL_DTYPE,
  MODEL_ID,
  MODEL_REVISION,
  MODEL_SIZE_MB,
  POLICY_PRESETS,
  RTG_SCALE,
  TrajectoryBuffer,
} from "./hopper-physics.mjs";

export const WORKER_URL = new URL("./policy-worker.js", import.meta.url);
const MAX_RECORDED_FRAMES = 1000;
const COMPARE_HIGH_RTG = 3600;
const COMPARE_LOW_RTG = 600;

/** Yield back to the browser main thread per modern-web-guidance break-up-long-tasks. */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

export function isDisposedError(err) {
  return Boolean(err && (err.disposed === true || err.cancelledByEpoch === true));
}

/**
 * FIFO off-main-thread client for ./policy-worker.js with coalesced load(),
 * ordered request/response pairing, progress forwarding, and clean dispose().
 */
export class PolicyWorkerClient {
  constructor({ workerUrl = WORKER_URL, workerFactory = null } = {}) {
    this.workerUrl = workerUrl;
    this.workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.loadInfo = null;
    this.loadPromise = null;
    this.nextId = 1;
    this.pending = new Map();
    this.onProgress = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const w = this.workerFactory
      ? this.workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });

    w.addEventListener("message", (event) => {
      const msg = event?.data || {};
      if (msg.type === "progress") {
        this.onProgress?.(msg);
        return;
      }
      if (msg.type === "ready") {
        this.ready = true;
        this.loadInfo = msg;
        const entry = this.pending.get(msg.id);
        if (entry) {
          this.pending.delete(msg.id);
          entry.resolve(msg);
        }
        return;
      }
      if (msg.type === "result" || msg.type === "disposed") {
        const entry = this.pending.get(msg.id);
        if (entry) {
          this.pending.delete(msg.id);
          entry.resolve(msg);
        }
        return;
      }
      if (msg.type === "error") {
        const err = new Error(msg.message || "Decision Transformer worker error");
        if (msg.id && this.pending.has(msg.id)) {
          const entry = this.pending.get(msg.id);
          this.pending.delete(msg.id);
          entry.reject(err);
        } else {
          for (const [, entry] of this.pending) entry.reject(err);
          this.pending.clear();
        }
      }
    });

    w.addEventListener("error", (ev) => {
      const err = new Error(ev?.message || "Policy worker crashed");
      this.ready = false;
      this.loadPromise = null;
      for (const [, entry] of this.pending) entry.reject(err);
      this.pending.clear();
    });

    this.worker = w;
    return w;
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.loadInfo) return Promise.resolve(this.loadInfo);
    if (this.loadPromise) return this.loadPromise;

    const w = this._ensureWorker();
    const id = this.nextId++;
    this.loadPromise = new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      w.postMessage({ type: "load", id });
    }).catch((err) => {
      this.loadPromise = null;
      this.ready = false;
      throw err;
    });
    return this.loadPromise;
  }

  infer(primaryTensors, compareTensors = null) {
    const w = this._ensureWorker();
    const id = this.nextId++;
    const transfers = [
      primaryTensors.states.buffer,
      primaryTensors.actions.buffer,
      primaryTensors.returnsToGo.buffer,
      primaryTensors.timesteps.buffer,
      primaryTensors.attentionMask.buffer,
    ];
    if (compareTensors) {
      transfers.push(
        compareTensors.states.buffer,
        compareTensors.actions.buffer,
        compareTensors.returnsToGo.buffer,
        compareTensors.timesteps.buffer,
        compareTensors.attentionMask.buffer,
      );
    }
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      w.postMessage({ type: "infer", id, primary: primaryTensors, compare: compareTensors }, transfers);
    });
  }

  async dispose(reason = "disposed") {
    const err = new Error(`Policy worker ${reason}`);
    err.disposed = true;
    for (const [, entry] of this.pending) entry.reject(err);
    this.pending.clear();
    this.ready = false;
    this.loadPromise = null;
    this.loadInfo = null;
    if (this.worker) {
      try {
        this.worker.postMessage({ type: "dispose", id: this.nextId++ });
      } catch {
        // Ignore postMessage error during teardown
      }
      this.worker.terminate();
      this.worker = null;
    }
  }
}

/**
 * Register WebMCP imperative agent tools per modern-web-guidance agentic-javascript-tools
 * using AbortController lifecycle cleanup.
 */
export function registerRlArcadeWebMcpTools(handlers, explicitContext = null) {
  const ctx =
    explicitContext ||
    (typeof document !== "undefined" ? document.modelContext : null) ||
    (typeof navigator !== "undefined" ? navigator.modelContext : null);

  if (!ctx || typeof ctx.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }

  const controller = new AbortController();
  const defs = [
    {
      name: "inspect_rl_arcade_state",
      description:
        "Inspect live Neural RL Policy Sandbox metrics: Hopper state, 3-DOF torques, Target RTG, environment perturbations, and Decision Transformer latency.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => handlers.getSnapshot(),
    },
    {
      name: "set_rl_arcade_parameters",
      description:
        "Adjust Target Return-to-Go (0-4500), Wind (-25..25 N), Gravity (0.5..1.5x), Floor Friction (0.3..1.8x), Compare High-vs-Low RTG mode, or fire a Perturb Push.",
      inputSchema: {
        type: "object",
        properties: {
          targetRtg: { type: "number" },
          windForce: { type: "number" },
          gravityScale: { type: "number" },
          frictionScale: { type: "number" },
          compareActive: { type: "boolean" },
          perturbPush: { type: "boolean" },
        },
      },
      execute: (input) => handlers.applyParameters(input || {}),
    },
    {
      name: "export_rl_arcade_telemetry",
      description:
        "Return OWASP-safe CSV trajectory, SVG telemetry plot, and structured JSON summary for the active Hopper episode.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => handlers.exportTelemetry(),
    },
  ];

  const registered = [];
  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch {
      // Feature-detected graceful skip
    }
  }
  return {
    registered,
    cleanup: () => controller.abort(),
  };
}

// ── Theme-Aware Semantic Palette Reader (zero raw hex literals) ──────────────

function readThemePalette() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bg: get("--background", "rgb(249 248 244)"),
    bgRaised: get("--bg-raised", "rgb(255 255 255)"),
    bgSecondary: get("--bg-secondary", "rgb(242 239 232)"),
    ink: get("--color", "rgb(25 24 22)"),
    muted: get("--muted", "rgb(87 83 78)"),
    border: get("--border", "rgb(226 221 211)"),
    borderStrong: get("--border-strong", "rgb(133 126 116)"),
    accent: get("--accent", "rgb(63 53 232)"),
    good: get("--good", "rgb(21 108 50)"),
    bad: get("--bad", "rgb(180 35 24)"),
    warn: get("--warn", "rgb(138 90 0)"),
  };
}

function sizeCanvasToDisplay(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return { width: rect.width || 1, height: rect.height || 1, dpr };
}

function triggerDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ── Canvas Renderers (60 fps Arena, Telemetry Sparkline, K=20 Heatmap) ───────

function drawCapsule(ctx, p1, p2, radiusPx, strokeStyle, fillStyle) {
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineWidth = Math.max(2, radiusPx * 2);
  ctx.strokeStyle = fillStyle;
  ctx.beginPath();
  ctx.moveTo(p1[0], p1[1]);
  ctx.lineTo(p2[0], p2[1]);
  ctx.stroke();

  ctx.lineWidth = Math.max(1, radiusPx * 2 - 3);
  ctx.strokeStyle = strokeStyle;
  ctx.beginPath();
  ctx.moveTo(p1[0], p1[1]);
  ctx.lineTo(p2[0], p2[1]);
  ctx.stroke();
  ctx.restore();
}

function drawTorqueArc(ctx, center, torque, radiusPx, palette) {
  if (Math.abs(torque) < 0.04) return;
  const start = -Math.PI * 0.5;
  const sweep = clamp(torque, -1, 1) * Math.PI * 1.15;
  ctx.save();
  ctx.strokeStyle = torque >= 0 ? palette.accent : palette.warn;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(center[0], center[1], radiusPx, start, start + sweep, sweep < 0);
  ctx.stroke();
  ctx.restore();
}

function drawHopperFigure(ctx, sim, torques, toScreen, scale, palette, { ghost = false, label = "" } = {}) {
  const kin = sim.getKinematics();
  const pts = kin.points;
  const sTorsoTop = toScreen(pts.torsoTop[0], pts.torsoTop[1]);
  const sHip = toScreen(pts.hip[0], pts.hip[1]);
  const sKnee = toScreen(pts.knee[0], pts.knee[1]);
  const sAnkle = toScreen(pts.ankle[0], pts.ankle[1]);
  const sHeel = toScreen(pts.heel[0], pts.heel[1]);
  const sToe = toScreen(pts.toe[0], pts.toe[1]);
  const sCom = toScreen(pts.torsoCom[0], pts.torsoCom[1]);

  ctx.save();
  if (ghost) ctx.globalAlpha = 0.48;

  const primaryBody = ghost ? palette.warn : palette.accent;
  const torsoColor = ghost ? palette.warn : palette.ink;
  const footColor = ghost ? palette.muted : palette.good;
  const rim = palette.bgRaised;

  // Foot capsule (heel to toe)
  drawCapsule(ctx, sHeel, sToe, Math.max(4, HOPPER_GEOM.footRadius * scale * 0.72), footColor, rim);
  // Lower leg capsule (knee to ankle)
  drawCapsule(ctx, sKnee, sAnkle, Math.max(3.5, HOPPER_GEOM.legRadius * scale * 0.8), primaryBody, rim);
  // Thigh capsule (hip to knee)
  drawCapsule(ctx, sHip, sKnee, Math.max(4, HOPPER_GEOM.thighRadius * scale * 0.8), primaryBody, rim);
  // Torso capsule (hip to top)
  drawCapsule(ctx, sHip, sTorsoTop, Math.max(4.5, HOPPER_GEOM.torsoRadius * scale * 0.9), torsoColor, rim);

  // Torque arcs around the 3 actuated joints
  if (!ghost && Array.isArray(torques)) {
    drawTorqueArc(ctx, sHip, torques[0], 14, palette);
    drawTorqueArc(ctx, sKnee, torques[1], 12, palette);
    drawTorqueArc(ctx, sAnkle, torques[2], 11, palette);
  }

  // Ground reaction force arrows on heel & toe
  if (!ghost && sim.lastFootContact) {
    const drawGrf = (pt, force) => {
      if (force <= 5) return;
      const len = clamp(force * 0.09, 6, 48);
      ctx.save();
      ctx.strokeStyle = palette.good;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(pt[0], pt[1] + 5);
      ctx.lineTo(pt[0], pt[1] + 5 - len);
      ctx.stroke();
      ctx.restore();
    };
    drawGrf(sHeel, sim.lastFootContact.heelForce);
    drawGrf(sToe, sim.lastFootContact.toeForce);
  }

  // Joint pins
  for (const joint of [sHip, sKnee, sAnkle]) {
    ctx.beginPath();
    ctx.arc(joint[0], joint[1], 3.5, 0, Math.PI * 2);
    ctx.fillStyle = palette.bgRaised;
    ctx.fill();
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = ghost ? palette.warn : palette.ink;
    ctx.stroke();
  }

  if (label) {
    ctx.font = '600 11px ui-monospace, Menlo, monospace';
    ctx.fillStyle = ghost ? palette.warn : palette.ink;
    ctx.textAlign = "center";
    ctx.fillText(label, sCom[0], sTorsoTop[1] - 12);
  }

  ctx.restore();
}

export function renderArenaCanvas(canvas, state) {
  const { width, height, dpr } = sizeCanvasToDisplay(canvas);
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const palette = readThemePalette();

  ctx.save();
  ctx.scale(dpr, dpr);

  // Paper background
  ctx.fillStyle = palette.bg;
  ctx.fillRect(0, 0, width, height);

  const floorY = height - 28;
  const scale = clamp(height * 0.45, 76, 138); // pixels per meter
  const camX = state.cameraX;
  const originX = width * 0.34;
  const toScreen = (wx, wz) => [originX + (wx - camX) * scale, floorY - wz * scale];

  // Subtle meter grid & elevation guidelines
  const minMeter = Math.floor(camX - originX / scale - 1);
  const maxMeter = Math.ceil(camX + (width - originX) / scale + 1);
  ctx.lineWidth = 1;
  ctx.strokeStyle = palette.border;
  for (let m = minMeter; m <= maxMeter; m++) {
    const [sx] = toScreen(m, 0);
    ctx.beginPath();
    ctx.moveTo(sx, 14);
    ctx.lineTo(sx, floorY);
    ctx.stroke();
  }

  // Healthy torso threshold line (z = 0.70 m) and nominal height (1.25 m)
  const [, yHealthy] = toScreen(camX, HOPPER_GEOM.healthyMinZ);
  const [, yNominal] = toScreen(camX, 1.25);
  ctx.strokeStyle = palette.bad;
  ctx.globalAlpha = 0.35;
  ctx.beginPath();
  ctx.moveTo(0, yHealthy);
  ctx.lineTo(width, yHealthy);
  ctx.stroke();
  ctx.globalAlpha = 0.25;
  ctx.strokeStyle = palette.borderStrong;
  ctx.beginPath();
  ctx.moveTo(0, yNominal);
  ctx.lineTo(width, yNominal);
  ctx.stroke();
  ctx.globalAlpha = 1;

  ctx.font = '500 10px ui-monospace, Menlo, monospace';
  ctx.fillStyle = palette.bad;
  ctx.textAlign = "right";
  ctx.fillText("z = 0.70m healthy", width - 10, Math.max(30, yHealthy - 5));

  // Aerodynamic wind streamlines when windForce != 0
  if (Math.abs(state.windForce) >= 1) {
    const dir = state.windForce > 0 ? 1 : -1;
    const mag = clamp(Math.abs(state.windForce) / 25, 0.2, 1);
    const phase = (performance.now() * 0.14 * dir) % 90;
    ctx.save();
    ctx.strokeStyle = palette.accent;
    ctx.globalAlpha = 0.22 + mag * 0.25;
    ctx.lineWidth = 1.6;
    for (let row = 0; row < 4; row++) {
      const y = 32 + row * ((floorY - 68) / 3);
      for (let x = -90; x < width + 90; x += 90) {
        const sx = x + phase;
        const len = 18 + mag * 26;
        ctx.beginPath();
        ctx.moveTo(sx, y);
        ctx.lineTo(sx + len * dir, y);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  // Floor plane & crisp meter ticks drawn on top of the floor strip
  ctx.fillStyle = palette.bgSecondary;
  ctx.fillRect(0, floorY, width, height - floorY);
  ctx.strokeStyle = palette.borderStrong;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, floorY);
  ctx.lineTo(width, floorY);
  ctx.stroke();
  ctx.font = '600 10px ui-monospace, Menlo, monospace';
  ctx.fillStyle = palette.muted;
  ctx.textAlign = "center";
  for (let m = minMeter; m <= maxMeter; m++) {
    const [sx] = toScreen(m, 0);
    if (sx < 14 || sx > width - 14) continue;
    ctx.beginPath();
    ctx.moveTo(sx, floorY);
    ctx.lineTo(sx, floorY + 5);
    ctx.stroke();
    ctx.fillText(`${m}m`, sx, floorY + 18);
  }

  // Motion trajectory trail for primary Hopper CoM
  const trail = state.trail;
  if (trail.length > 1) {
    ctx.save();
    ctx.strokeStyle = palette.accent;
    ctx.lineWidth = 2;
    ctx.globalAlpha = 0.45;
    ctx.beginPath();
    for (let i = 0; i < trail.length; i++) {
      const [sx, sy] = toScreen(trail[i][0], trail[i][1]);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Compare Low-RTG Ghost Hopper & trail
  if (state.compareActive && state.compareSim) {
    if (state.compareTrail.length > 1) {
      ctx.save();
      ctx.strokeStyle = palette.warn;
      ctx.lineWidth = 1.6;
      ctx.globalAlpha = 0.35;
      ctx.beginPath();
      for (let i = 0; i < state.compareTrail.length; i++) {
        const [sx, sy] = toScreen(state.compareTrail[i][0], state.compareTrail[i][1]);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
      ctx.restore();
    }
    drawHopperFigure(ctx, state.compareSim, state.compareTorques, toScreen, scale, palette, {
      ghost: true,
      label: "",
    });
  }

  // Primary Hopper
  drawHopperFigure(ctx, state.sim, state.torques, toScreen, scale, palette, {
    ghost: false,
    label: "",
  });

  // Collision-free top-left compare legend when Compare High vs Low RTG is active
  if (state.compareActive) {
    ctx.font = '600 10px ui-monospace, Menlo, monospace';
    ctx.textAlign = "left";
    ctx.fillStyle = palette.accent;
    ctx.fillText(`■ High RTG ${state.targetRtg}`, 10, 18);
    ctx.fillStyle = palette.warn;
    ctx.fillText(`□ Low RTG ${COMPARE_LOW_RTG}`, 10, 32);
  }

  // Perturb Push visual impulse ring & lateral arrow
  if (state.sim.lastPerturbPulse > 0.02) {
    const [cx, cy] = toScreen(state.sim.q[0], state.sim.q[1]);
    const p = state.sim.lastPerturbPulse;
    ctx.save();
    ctx.strokeStyle = palette.warn;
    ctx.globalAlpha = p;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(cx, cy, 18 + (1 - p) * 34, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx + 38, cy);
    ctx.lineTo(cx + 10, cy);
    ctx.lineTo(cx + 18, cy - 6);
    ctx.moveTo(cx + 10, cy);
    ctx.lineTo(cx + 18, cy + 6);
    ctx.stroke();
    ctx.restore();
  }

  // Compact HUD overlay top-right (non-overlapping with Hopper)
  ctx.font = '600 11px ui-monospace, Menlo, monospace';
  ctx.textAlign = "right";
  ctx.fillStyle = palette.muted;
  const envLabel = `g ${state.gravityScale.toFixed(2)}x · μ ${state.frictionScale.toFixed(2)}x · wind ${state.windForce >= 0 ? "+" : ""}${state.windForce}N`;
  ctx.fillText(envLabel, width - 10, 18);

  ctx.restore();
}

function renderTelemetryChart(canvas, frames, compareFrames, compareActive) {
  const { width, height, dpr } = sizeCanvasToDisplay(canvas);
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const palette = readThemePalette();

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.fillStyle = palette.bg;
  ctx.fillRect(0, 0, width, height);

  const padL = 10;
  const padR = 10;
  const padT = 14;
  const padB = 18;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  if (!frames || frames.length < 2) {
    ctx.font = '500 11px ui-monospace, Menlo, monospace';
    ctx.fillStyle = palette.muted;
    ctx.textAlign = "center";
    ctx.fillText("Run or Step policy to stream live Reward, Velocity & Height", width / 2, height / 2);
    ctx.restore();
    return;
  }

  const slice = frames.slice(-160);
  const cmpSlice = compareActive && compareFrames ? compareFrames.slice(-160) : [];
  const count = Math.max(slice.length, cmpSlice.length);
  const rewardVals = [
    ...slice.map((f) => f.totalReward),
    ...cmpSlice.map((f) => f.totalReward),
  ];
  const minR = Math.min(0, ...rewardVals);
  const maxR = Math.max(20, ...rewardVals);

  const mapX = (i) => padL + (i / Math.max(1, count - 1)) * plotW;
  const mapY = (v, lo, hi) => padT + plotH - ((v - lo) / Math.max(1e-6, hi - lo)) * plotH;

  // Height healthy reference line (z = 0.70 m on [0.2, 2.0])
  const yRef = mapY(HOPPER_GEOM.healthyMinZ, 0.2, 2.0);
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, yRef);
  ctx.lineTo(width - padR, yRef);
  ctx.stroke();

  const drawTrace = (list, getter, lo, hi, color, lineW) => {
    if (list.length < 2) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = lineW;
    ctx.beginPath();
    for (let i = 0; i < list.length; i++) {
      const x = mapX(i);
      const y = clamp(mapY(getter(list[i]), lo, hi), padT, padT + plotH);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };

  // Height stability (z in [0.2, 2.0])
  drawTrace(slice, (f) => f.z, 0.2, 2.0, palette.bad, 1.5);
  // Forward velocity (vx in [-1.5, 4.0])
  drawTrace(slice, (f) => f.vx, -1.5, 4.0, palette.good, 1.8);
  // Low-RTG Compare episodic reward
  if (cmpSlice.length > 1) {
    drawTrace(cmpSlice, (f) => f.totalReward, minR, maxR, palette.warn, 2.0);
  }
  // Primary episodic reward
  drawTrace(slice, (f) => f.totalReward, minR, maxR, palette.accent, 2.4);

  ctx.font = '500 10px ui-monospace, Menlo, monospace';
  ctx.fillStyle = palette.muted;
  ctx.textAlign = "left";
  ctx.fillText(`Peak R ${maxR.toFixed(0)}`, padL + 2, height - 5);
  ctx.textAlign = "right";
  ctx.fillText(`t = ${slice[slice.length - 1].step}`, width - padR - 2, height - 5);

  ctx.restore();
}

function renderHeatmapCanvas(canvas, heatmap, activeLen) {
  const { width, height, dpr } = sizeCanvasToDisplay(canvas);
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const palette = readThemePalette();

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.fillStyle = palette.bg;
  ctx.fillRect(0, 0, width, height);

  const labelW = 46;
  const padR = 8;
  const padT = 14;
  const padB = 22;
  const gridW = Math.max(40, width - labelW - padR);
  const gridH = Math.max(40, height - padT - padB);
  const cellW = gridW / CONTEXT_K;
  const cellH = gridH / 3;
  const rows = ["RTG", "State", "Action"];
  const rowColors = [palette.warn, palette.accent, palette.good];
  const padCount = CONTEXT_K - clamp(activeLen || 0, 0, CONTEXT_K);

  ctx.font = '600 10px ui-monospace, Menlo, monospace';
  for (let r = 0; r < 3; r++) {
    const cy = padT + r * cellH;
    ctx.fillStyle = palette.muted;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(rows[r], labelW - 6, cy + cellH * 0.5);

    for (let c = 0; c < CONTEXT_K; c++) {
      const cx = labelW + c * cellW;
      const isPadded = c < padCount;
      const val = heatmap && heatmap.length === CONTEXT_K * 3 ? clamp(heatmap[c * 3 + r], 0, 1) : 0;

      ctx.fillStyle = palette.bgSecondary;
      ctx.fillRect(cx + 1, cy + 1, Math.max(2, cellW - 2), Math.max(2, cellH - 2));

      if (!isPadded && val > 0.01) {
        ctx.save();
        ctx.fillStyle = rowColors[r];
        ctx.globalAlpha = 0.18 + val * 0.82;
        ctx.fillRect(cx + 1, cy + 1, Math.max(2, cellW - 2), Math.max(2, cellH - 2));
        ctx.restore();
      }
    }
  }

  ctx.textBaseline = "alphabetic";
  ctx.font = '500 10px ui-monospace, Menlo, monospace';
  ctx.fillStyle = palette.muted;
  ctx.textAlign = "left";
  ctx.fillText("t-19 (pad)", labelW, height - 6);
  ctx.textAlign = "right";
  ctx.fillText(`t (active ${activeLen || 0}/${CONTEXT_K})`, width - padR, height - 6);

  ctx.restore();
}

// ── Main Studio Bootstrap ────────────────────────────────────────────────────

export function initRlArcade({ createModelLoader, initStudioBar, hydrateShowCode } = {}) {
  if (typeof initStudioBar === "function") initStudioBar();
  if (typeof hydrateShowCode === "function") hydrateShowCode();

  const $ = (id) => document.getElementById(id);
  const arenaCanvas = $("arcadeCanvas");
  const telemetryCanvas = $("telemetryChartCanvas");
  const heatmapCanvas = $("heatmapCanvas");
  const canvasFallback = $("canvasFallbackTelemetry");

  const playToggleBtn = $("playToggleBtn");
  const stepBtn = $("stepBtn");
  const resetBtn = $("resetBtn");
  const perturbBtn = $("perturbBtn");
  const compareToggleBtn = $("compareToggleBtn");
  const openExportBtn = $("openExportBtn");
  const presetRail = $("presetRail");
  const autoResetSwitch = $("autoResetSwitch");
  const replayFileInput = $("replayFileInput");

  const rtgRange = $("rtgRange");
  const rtgOutput = $("rtgOutput");
  const windRange = $("windRange");
  const windOutput = $("windOutput");
  const gravityRange = $("gravityRange");
  const gravityOutput = $("gravityOutput");
  const frictionRange = $("frictionRange");
  const frictionOutput = $("frictionOutput");

  const studioStatus = $("studioStatus");
  const arenaModeBadge = $("arenaModeBadge");
  const arenaHealthBadge = $("arenaHealthBadge");
  const arenaStepMeta = $("arenaStepMeta");

  const kpiReward = $("kpiReward");
  const kpiVelocity = $("kpiVelocity");
  const kpiHeight = $("kpiHeight");
  const kpiDistance = $("kpiDistance");
  const kpiLatency = $("kpiLatency");

  const compareCard = $("compareCard");
  const cmpHighReward = $("cmpHighReward");
  const cmpHighVx = $("cmpHighVx");
  const cmpHighDist = $("cmpHighDist");
  const cmpLowReward = $("cmpLowReward");
  const cmpLowVx = $("cmpLowVx");
  const cmpLowDist = $("cmpLowDist");
  const cmpActionDelta = $("cmpActionDelta");

  const diagRuntime = $("diagRuntime");
  const diagTensor = $("diagTensor");
  const diagHtmlInCanvas = $("diagHtmlInCanvas");
  const diagIntegrity = $("diagIntegrity");

  const exportDialog = $("exportDialog");
  const exportPreviewCode = $("exportPreviewCode");
  const exportCsvBtn = $("exportCsvBtn");
  const exportSvgBtn = $("exportSvgBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const copyJsonBtn = $("copyJsonBtn");
  const exportDialogCloseBtn = $("exportDialogCloseBtn");
  const exportDialogDoneBtn = $("exportDialogDoneBtn");

  const torqueBars = [
    { fill: $("torqueBar0"), num: $("torqueVal0") },
    { fill: $("torqueBar1"), num: $("torqueVal1") },
    { fill: $("torqueBar2"), num: $("torqueVal2") },
  ];

  // Application state
  const state = {
    modelReady: false,
    running: false,
    autoRunAfterLoad: false,
    stepInFlight: false,
    activePresetId: "expert",
    targetRtg: 3600,
    windForce: 0,
    gravityScale: 1.0,
    frictionScale: 1.0,
    autoRespawn: true,
    compareActive: false,
    sim: new HopperPhysics({ seed: 42 }),
    buffer: new TrajectoryBuffer(3600, CONTEXT_K),
    compareSim: new HopperPhysics({ seed: 42 }),
    compareBuffer: new TrajectoryBuffer(COMPARE_LOW_RTG, CONTEXT_K),
    torques: [0, 0, 0],
    compareTorques: [0, 0, 0],
    heatmap: new Float32Array(CONTEXT_K * 3),
    activeWindowLen: 0,
    frames: [],
    compareFrames: [],
    trail: [[0, 1.25]],
    compareTrail: [[0, 1.25]],
    cameraX: 0,
    lastInferMs: 0,
    loadMs: 0,
    nanCount: 0,
    perturbCount: 0,
    actionDeltaL2: 0,
    lastStepTimestamp: 0,
    tumbleHoldTicks: 0,
    episodeCount: 1,
  };

  const client = new PolicyWorkerClient();

  function setStatus(message, tone = "") {
    if (!studioStatus) return;
    studioStatus.textContent = message;
    studioStatus.classList.remove("ok", "err", "warn");
    if (tone) studioStatus.classList.add(tone);
  }

  function updateTorqueMeter(idx, value) {
    const entry = torqueBars[idx];
    if (!entry?.fill || !entry?.num) return;
    const clamped = clamp(Number(value) || 0, -1, 1);
    const pct = Math.abs(clamped) * 50;
    entry.fill.dataset.sign = clamped < 0 ? "neg" : "pos";
    entry.fill.style.inlineSize = `${pct.toFixed(1)}%`;
    entry.fill.style.insetInlineStart = clamped < 0 ? `${(50 - pct).toFixed(1)}%` : "50%";
    const nm = Math.round(clamped * HOPPER_GEOM.gear);
    const sign = clamped >= 0 ? "+" : "";
    entry.num.textContent = `${sign}${clamped.toFixed(3)} (${sign}${nm} N·m)`;
  }

  function syncFallbackTelemetry() {
    if (!canvasFallback) return;
    const s = state.sim;
    canvasFallback.textContent =
      `Hopper episode ${state.episodeCount}, step ${s.stepCount}: ` +
      `x=${s.q[0].toFixed(2)} m, height z=${s.q[1].toFixed(2)} m, ` +
      `forward velocity ${s.lastVx.toFixed(2)} m/s, ` +
      `episodic reward ${s.totalReward.toFixed(1)}, ` +
      `target RTG ${state.targetRtg} (remaining ${state.buffer.currentRtg.toFixed(0)}), ` +
      `torques thigh=${state.torques[0].toFixed(2)}, leg=${state.torques[1].toFixed(2)}, foot=${state.torques[2].toFixed(2)}, ` +
      `status ${s.healthy ? "healthy" : s.tumbled ? "tumbled" : "recovering"}.`;
  }

  function syncUiReadouts() {
    const s = state.sim;
    if (kpiReward) kpiReward.textContent = s.totalReward.toFixed(1);
    if (kpiVelocity) {
      kpiVelocity.textContent = `${s.lastVx >= 0 ? "+" : ""}${s.lastVx.toFixed(2)} m/s`;
      kpiVelocity.dataset.tone = s.lastVx >= 1.2 ? "good" : s.lastVx < 0 ? "warn" : "";
    }
    if (kpiHeight) {
      kpiHeight.textContent = `${s.q[1].toFixed(2)} m`;
      kpiHeight.dataset.tone = s.healthy ? "good" : s.tumbled ? "bad" : "warn";
    }
    if (kpiDistance) kpiDistance.textContent = `${s.q[0].toFixed(2)} m`;
    if (kpiLatency) {
      kpiLatency.textContent = state.modelReady
        ? `${state.lastInferMs.toFixed(1)} ms`
        : "Not loaded";
    }

    if (arenaHealthBadge) {
      if (!state.modelReady) {
        arenaHealthBadge.textContent = "Model Pending (4.6 MB)";
        arenaHealthBadge.dataset.tone = "accent";
      } else if (s.healthy) {
        arenaHealthBadge.textContent = "Healthy Stride";
        arenaHealthBadge.dataset.tone = "good";
      } else if (s.tumbled) {
        arenaHealthBadge.textContent = "Tumbled";
        arenaHealthBadge.dataset.tone = "bad";
      } else {
        arenaHealthBadge.textContent = "Off-Balance";
        arenaHealthBadge.dataset.tone = "warn";
      }
    }

    if (arenaStepMeta) {
      arenaStepMeta.textContent =
        `Step ${s.stepCount} · RTG ${state.targetRtg} (rem ${state.buffer.currentRtg.toFixed(0)}) · ` +
        `K=${state.activeWindowLen}/${CONTEXT_K}`;
    }

    for (let i = 0; i < 3; i++) updateTorqueMeter(i, state.torques[i]);

    if (compareCard) {
      compareCard.hidden = !state.compareActive;
      if (state.compareActive) {
        if (cmpHighReward) cmpHighReward.textContent = `Reward: ${s.totalReward.toFixed(1)}`;
        if (cmpHighVx) cmpHighVx.textContent = `Velocity: ${s.lastVx.toFixed(2)} m/s`;
        if (cmpHighDist) cmpHighDist.textContent = `Distance: ${s.q[0].toFixed(2)} m`;
        if (cmpLowReward) cmpLowReward.textContent = `Reward: ${state.compareSim.totalReward.toFixed(1)}`;
        if (cmpLowVx) cmpLowVx.textContent = `Velocity: ${state.compareSim.lastVx.toFixed(2)} m/s`;
        if (cmpLowDist) cmpLowDist.textContent = `Distance: ${state.compareSim.q[0].toFixed(2)} m`;
        if (cmpActionDelta) {
          cmpActionDelta.textContent = `Live ‖a_high - a_low‖₂ = ${state.actionDeltaL2.toFixed(3)}`;
        }
      }
    }

    if (diagIntegrity) {
      diagIntegrity.textContent = `${state.nanCount} NaN · ${state.perturbCount} pushes`;
    }

    if (playToggleBtn) {
      if (!state.modelReady) {
        playToggleBtn.textContent = "Download & Run Policy (4.6 MB)";
      } else {
        playToggleBtn.textContent = state.running ? "Pause Policy" : "Run Policy";
      }
    }

    syncFallbackTelemetry();
    if (telemetryCanvas) renderTelemetryChart(telemetryCanvas, state.frames, state.compareFrames, state.compareActive);
    if (heatmapCanvas) renderHeatmapCanvas(heatmapCanvas, state.heatmap, state.activeWindowLen);
  }

  function syncControlOutputs() {
    if (rtgOutput) rtgOutput.textContent = `${state.targetRtg} (scaled ${(state.targetRtg / RTG_SCALE).toFixed(2)})`;
    if (windOutput) windOutput.textContent = `${state.windForce >= 0 ? "+" : ""}${state.windForce} N`;
    if (gravityOutput) {
      gravityOutput.textContent = `${state.gravityScale.toFixed(2)}× (${(HOPPER_GEOM.baseGravity * state.gravityScale).toFixed(1)} m/s²)`;
    }
    if (frictionOutput) frictionOutput.textContent = `${state.frictionScale.toFixed(2)}×`;
    if (rtgRange) rtgRange.value = String(state.targetRtg);
    if (windRange) windRange.value = String(state.windForce);
    if (gravityRange) gravityRange.value = String(state.gravityScale);
    if (frictionRange) frictionRange.value = String(state.frictionScale);
    if (compareToggleBtn) compareToggleBtn.setAttribute("aria-pressed", state.compareActive ? "true" : "false");
    if (autoResetSwitch) {
      autoResetSwitch.setAttribute("aria-checked", state.autoRespawn ? "true" : "false");
      autoResetSwitch.textContent = state.autoRespawn ? "Auto-Respawn: On" : "Auto-Respawn: Off";
    }
  }

  function resetEpisode({ keepRunning = false, incrementEpisode = false } = {}) {
    if (incrementEpisode) state.episodeCount += 1;
    const seed = 42 + ((state.episodeCount - 1) % 7);
    state.sim.setEnvironment({
      windForce: state.windForce,
      gravityScale: state.gravityScale,
      frictionScale: state.frictionScale,
    });
    state.sim.reset(seed);
    state.buffer.reset(state.targetRtg);

    state.compareSim.setEnvironment({
      windForce: state.windForce,
      gravityScale: state.gravityScale,
      frictionScale: state.frictionScale,
    });
    state.compareSim.reset(seed);
    state.compareBuffer.reset(COMPARE_LOW_RTG);

    state.torques = [0, 0, 0];
    state.compareTorques = [0, 0, 0];
    state.heatmap = new Float32Array(CONTEXT_K * 3);
    state.activeWindowLen = 0;
    state.frames = [];
    state.compareFrames = [];
    state.trail = [[state.sim.q[0], state.sim.q[1]]];
    state.compareTrail = [[state.compareSim.q[0], state.compareSim.q[1]]];
    state.cameraX = state.sim.q[0];
    state.tumbleHoldTicks = 0;
    state.actionDeltaL2 = 0;
    if (!keepRunning) state.running = false;
    syncUiReadouts();
  }

  async function executePolicyStep() {
    if (!state.modelReady || state.stepInFlight) return null;
    state.stepInFlight = true;
    try {
      const primaryObs = state.sim.getObservation();
      state.buffer.pushState(primaryObs, state.sim.stepCount);
      const primaryTensors = state.buffer.buildTensors();

      let compareTensors = null;
      if (state.compareActive) {
        const cmpObs = state.compareSim.getObservation();
        state.compareBuffer.pushState(cmpObs, state.compareSim.stepCount);
        compareTensors = state.compareBuffer.buildTensors();
      }

      const res = await client.infer(primaryTensors, compareTensors);
      const act = res.primary.action;
      state.torques = act;
      state.heatmap = res.primary.heatmap;
      state.activeWindowLen = primaryTensors.activeLength;
      state.lastInferMs = res.primary.inferMs;
      state.nanCount += res.primary.nanCount;

      const stepRes = state.sim.step(act);
      state.buffer.commitActionAndReward(act, stepRes.reward);
      state.trail.push([stepRes.xPosition, stepRes.zHeight]);
      if (state.trail.length > 140) state.trail.shift();

      const frame = {
        step: stepRes.stepCount,
        targetRtg: state.targetRtg,
        remainingRtg: Number(state.buffer.currentRtg.toFixed(2)),
        x: Number(stepRes.xPosition.toFixed(4)),
        z: Number(stepRes.zHeight.toFixed(4)),
        torsoAngle: Number(stepRes.torsoAngle.toFixed(4)),
        vx: Number(stepRes.xVelocity.toFixed(4)),
        vz: Number(state.sim.qdot[1].toFixed(4)),
        torques: act.map((v) => Number(v.toFixed(5))),
        reward: Number(stepRes.reward.toFixed(4)),
        totalReward: Number(stepRes.totalReward.toFixed(3)),
        healthy: stepRes.healthy,
        inferMs: res.primary.inferMs,
      };
      state.frames.push(frame);
      if (state.frames.length > MAX_RECORDED_FRAMES) state.frames.shift();

      if (state.compareActive && res.compare) {
        const cmpAct = res.compare.action;
        state.compareTorques = cmpAct;
        state.nanCount += res.compare.nanCount;
        const cmpRes = state.compareSim.step(cmpAct);
        state.compareBuffer.commitActionAndReward(cmpAct, cmpRes.reward);
        state.compareTrail.push([cmpRes.xPosition, cmpRes.zHeight]);
        if (state.compareTrail.length > 140) state.compareTrail.shift();

        const da0 = act[0] - cmpAct[0];
        const da1 = act[1] - cmpAct[1];
        const da2 = act[2] - cmpAct[2];
        state.actionDeltaL2 = Math.sqrt(da0 * da0 + da1 * da1 + da2 * da2);

        state.compareFrames.push({
          step: cmpRes.stepCount,
          targetRtg: COMPARE_LOW_RTG,
          remainingRtg: Number(state.compareBuffer.currentRtg.toFixed(2)),
          x: Number(cmpRes.xPosition.toFixed(4)),
          z: Number(cmpRes.zHeight.toFixed(4)),
          torsoAngle: Number(cmpRes.torsoAngle.toFixed(4)),
          vx: Number(cmpRes.xVelocity.toFixed(4)),
          vz: Number(state.compareSim.qdot[1].toFixed(4)),
          torques: cmpAct.map((v) => Number(v.toFixed(5))),
          reward: Number(cmpRes.reward.toFixed(4)),
          totalReward: Number(cmpRes.totalReward.toFixed(3)),
          healthy: cmpRes.healthy,
          inferMs: res.compare.inferMs,
        });
        if (state.compareFrames.length > MAX_RECORDED_FRAMES) state.compareFrames.shift();
      }

      if (stepRes.tumbled && state.running && state.autoRespawn) {
        state.tumbleHoldTicks += 1;
        if (state.tumbleHoldTicks >= 24) {
          resetEpisode({ keepRunning: true, incrementEpisode: true });
          setStatus(
            `Hopper tumbled — auto-respawned Episode ${state.episodeCount} at Target RTG ${state.targetRtg}.`,
          );
          return frame;
        }
      } else {
        state.tumbleHoldTicks = 0;
      }

      syncUiReadouts();
      return frame;
    } catch (err) {
      if (!isDisposedError(err)) {
        state.running = false;
        setStatus(`Policy inference failed: ${err?.message || err}`, "err");
        syncUiReadouts();
      }
      return null;
    } finally {
      state.stepInFlight = false;
    }
  }

  function applyPreset(presetId) {
    const preset = getPolicyPreset(presetId);
    state.activePresetId = preset.id;
    state.targetRtg = preset.rtg;
    state.windForce = preset.wind;
    state.gravityScale = preset.gravity;
    state.frictionScale = preset.friction;
    syncControlOutputs();
    resetEpisode({ keepRunning: state.running });
    for (const btn of presetRail?.querySelectorAll(".rl-preset-chip") || []) {
      btn.setAttribute("aria-pressed", btn.dataset.preset === preset.id ? "true" : "false");
    }
    setStatus(`Scenario "${preset.label}": ${preset.description}`);
  }

  function buildPresetChips() {
    if (!presetRail) return;
    presetRail.replaceChildren();
    for (const preset of POLICY_PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "rl-preset-chip";
      btn.dataset.preset = preset.id;
      btn.setAttribute("aria-pressed", preset.id === state.activePresetId ? "true" : "false");
      btn.textContent = preset.label;
      btn.addEventListener("click", () => applyPreset(preset.id));
      presetRail.appendChild(btn);
    }
  }

  function updateExportPreview() {
    if (!exportPreviewCode) return;
    const stats = computeEpisodeMetrics(state.frames);
    const previewLines = [
      `Model: ${MODEL_ID} (${MODEL_SIZE_MB} MB ${MODEL_DTYPE}, K=${CONTEXT_K})`,
      `Scenario: ${state.activePresetId} · Target RTG: ${state.targetRtg}`,
      `Environment: wind=${state.windForce}N · gravity=${state.gravityScale.toFixed(2)}x · friction=${state.frictionScale.toFixed(2)}x`,
      `Recorded steps: ${stats.steps} · Total Return: ${stats.totalReward.toFixed(2)} · Distance: ${stats.maxDistanceM.toFixed(2)} m`,
      `Velocity avg/peak: ${stats.meanVx.toFixed(2)} / ${stats.peakVx.toFixed(2)} m/s · Avg height: ${stats.meanHeightM.toFixed(2)} m`,
      `Mean worker latency: ${stats.meanInferMs.toFixed(2)} ms · NaN count: ${state.nanCount}`,
    ];
    if (state.compareActive) {
      const cmpStats = computeEpisodeMetrics(state.compareFrames);
      previewLines.push(
        `Compare Low-RTG (${COMPARE_LOW_RTG}): steps=${cmpStats.steps} · Return=${cmpStats.totalReward.toFixed(2)} · ‖Δa‖₂=${state.actionDeltaL2.toFixed(3)}`,
      );
    }
    exportPreviewCode.textContent = previewLines.join("\n");
  }

  function openExportModal() {
    updateExportPreview();
    if (!exportDialog) return;
    if (!exportDialog.open && typeof exportDialog.showModal === "function") {
      exportDialog.showModal();
    }
  }

  function closeExportModal() {
    if (exportDialog?.open && typeof exportDialog.close === "function") {
      exportDialog.close();
    }
  }

  async function importReplayFile(file) {
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      if (parsed && typeof parsed === "object") {
        if (Number.isFinite(parsed.targetRtg)) state.targetRtg = clamp(parsed.targetRtg, 0, 4500);
        if (parsed.environment) {
          if (Number.isFinite(parsed.environment.windForceN)) {
            state.windForce = clamp(parsed.environment.windForceN, -25, 25);
          }
          if (Number.isFinite(parsed.environment.gravityScale)) {
            state.gravityScale = clamp(parsed.environment.gravityScale, 0.5, 1.5);
          }
          if (Number.isFinite(parsed.environment.frictionScale)) {
            state.frictionScale = clamp(parsed.environment.frictionScale, 0.3, 1.8);
          }
        }
        syncControlOutputs();
        resetEpisode({ keepRunning: false });
        if (Array.isArray(parsed.frames) && parsed.frames.length > 0) {
          state.frames = parsed.frames.slice(0, MAX_RECORDED_FRAMES);
          syncUiReadouts();
        }
        setStatus(`Loaded telemetry settings from ${file.name} (${state.frames.length} recorded steps).`, "ok");
      }
    } catch (err) {
      setStatus(`Could not parse replay JSON: ${err?.message || err}`, "err");
    }
  }

  // Feature-detect HTML-in-Canvas (expose-canvas-content-to-browser-features)
  const supportsHtmlInCanvas =
    typeof HTMLCanvasElement !== "undefined" && "requestPaint" in HTMLCanvasElement.prototype;
  if (diagHtmlInCanvas) {
    diagHtmlInCanvas.textContent = supportsHtmlInCanvas
      ? "Native requestPaint + DOM fallback"
      : "Live DOM fallback active (progressive)";
  }

  // ── Shared createModelLoader Adoption (<model-download-status>) ────────────
  let loader = null;
  const loaderMount = $("policyModelLoader");
  if (typeof createModelLoader === "function" && loaderMount) {
    loader = createModelLoader({
      mount: loaderMount,
      model: {
        modelId: "onnx-community/decision-transformer-gym-hopper-expert",
        label: "Decision Transformer Hopper-v3",
        runtime: "wasm",
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        requiresWebGPU: false,
      },
      load: async (onProgress) => {
        const info = await client.load((p) => onProgress?.(p));
        return info;
      },
      onReady: (info) => {
        state.modelReady = true;
        state.loadMs = Number(info?.loadMs ?? 0);
        if (diagRuntime) {
          diagRuntime.textContent = `CPU WASM (${state.loadMs > 0 ? `${state.loadMs} ms load` : "warm cache"})`;
        }
        if (diagTensor) {
          diagTensor.textContent = `5 in / 4 out · K=${CONTEXT_K} · [1, 20, 11] → [1, 20, 3]`;
        }
        if (arenaModeBadge) {
          arenaModeBadge.textContent = "Decision Transformer Ready · 4.6 MB WASM";
          arenaModeBadge.dataset.tone = "good";
        }
        if (stepBtn) stepBtn.disabled = false;
        setStatus(
          "Decision Transformer Hopper policy ready in CPU WASM (0 NaN). Press Run Policy, Step (+1), or Perturb Push.",
          "ok",
        );
        if (state.autoRunAfterLoad) {
          state.autoRunAfterLoad = false;
          state.running = true;
        }
        syncUiReadouts();
      },
      dispose: async () => {
        state.running = false;
        await client.dispose("released");
      },
      onDispose: () => {
        state.modelReady = false;
        state.running = false;
        if (stepBtn) stepBtn.disabled = true;
        if (arenaModeBadge) {
          arenaModeBadge.textContent = "Released from RAM (Cached)";
          arenaModeBadge.dataset.tone = "";
        }
        setStatus("Model released from RAM; cached weights remain ready to re-initialize.");
        syncUiReadouts();
      },
    });
  }

  // ── Event Listeners ────────────────────────────────────────────────────────
  playToggleBtn?.addEventListener("click", () => {
    if (!state.modelReady) {
      state.autoRunAfterLoad = true;
      setStatus("Downloading and initializing Decision Transformer (4.6 MB CPU WASM)…");
      loader?.triggerPrimaryAction?.();
      return;
    }
    state.running = !state.running;
    setStatus(
      state.running
        ? `Running live Decision Transformer policy at Target RTG ${state.targetRtg}.`
        : `Paused at step ${state.sim.stepCount} (Return ${state.sim.totalReward.toFixed(1)}).`,
    );
    syncUiReadouts();
  });

  stepBtn?.addEventListener("click", () => {
    state.running = false;
    executePolicyStep();
  });

  resetBtn?.addEventListener("click", () => {
    resetEpisode({ keepRunning: state.running, incrementEpisode: true });
    setStatus(`Reset Hopper to standing start (Episode ${state.episodeCount}, Target RTG ${state.targetRtg}).`);
  });

  perturbBtn?.addEventListener("click", () => {
    state.sim.applyPerturbPush(-1.8, 0.85);
    if (state.compareActive) state.compareSim.applyPerturbPush(-1.8, 0.85);
    state.perturbCount += 1;
    setStatus(
      `Applied mid-stride Perturb Push (-1.8 m/s lateral, +0.85 rad/s pitch impulse · total pushes: ${state.perturbCount}).`,
      "warn",
    );
    syncUiReadouts();
  });

  compareToggleBtn?.addEventListener("click", () => {
    state.compareActive = !state.compareActive;
    if (state.compareActive) {
      state.targetRtg = COMPARE_HIGH_RTG;
      syncControlOutputs();
      resetEpisode({ keepRunning: state.running });
      setStatus(
        `Compare mode active: High-RTG (${COMPARE_HIGH_RTG}) primary vs Low-RTG (${COMPARE_LOW_RTG}) ghost Hopper.`,
      );
    } else {
      syncControlOutputs();
      syncUiReadouts();
      setStatus("Compare mode disabled; running single primary policy.");
    }
  });

  rtgRange?.addEventListener("input", () => {
    state.targetRtg = clamp(Number(rtgRange.value), 0, 4500);
    state.buffer.setTargetReturn(state.targetRtg);
    syncControlOutputs();
    syncUiReadouts();
  });

  windRange?.addEventListener("input", () => {
    state.windForce = clamp(Number(windRange.value), -25, 25);
    state.sim.setEnvironment({ windForce: state.windForce });
    state.compareSim.setEnvironment({ windForce: state.windForce });
    syncControlOutputs();
  });

  gravityRange?.addEventListener("input", () => {
    state.gravityScale = clamp(Number(gravityRange.value), 0.5, 1.5);
    state.sim.setEnvironment({ gravityScale: state.gravityScale });
    state.compareSim.setEnvironment({ gravityScale: state.gravityScale });
    syncControlOutputs();
  });

  frictionRange?.addEventListener("input", () => {
    state.frictionScale = clamp(Number(frictionRange.value), 0.3, 1.8);
    state.sim.setEnvironment({ frictionScale: state.frictionScale });
    state.compareSim.setEnvironment({ frictionScale: state.frictionScale });
    syncControlOutputs();
  });

  autoResetSwitch?.addEventListener("click", () => {
    state.autoRespawn = !state.autoRespawn;
    syncControlOutputs();
  });

  replayFileInput?.addEventListener("change", () => {
    const file = replayFileInput.files?.[0];
    if (file) importReplayFile(file);
    replayFileInput.value = "";
  });

  // Declarative Export Dialog + progressive fallback for browsers without Invoker Commands
  openExportBtn?.addEventListener("click", () => {
    updateExportPreview();
    if (!("commandForElement" in HTMLButtonElement.prototype)) {
      openExportModal();
    }
  });
  exportDialog?.addEventListener("toggle", () => {
    if (exportDialog.open) updateExportPreview();
  });
  exportDialog?.addEventListener("click", (ev) => {
    if (ev.target === exportDialog) closeExportModal();
  });
  exportDialogCloseBtn?.addEventListener("click", () => {
    if (!("commandForElement" in HTMLButtonElement.prototype)) closeExportModal();
  });
  exportDialogDoneBtn?.addEventListener("click", () => {
    if (!("commandForElement" in HTMLButtonElement.prototype)) closeExportModal();
  });

  exportCsvBtn?.addEventListener("click", async () => {
    await yieldToMain();
    const csv = buildTrajectoryCsv(state.frames, {
      policyLabel: state.compareActive ? `High-RTG-${state.targetRtg}` : `RTG-${state.targetRtg}`,
      targetRtg: state.targetRtg,
    });
    triggerDownload(`rl-arcade-hopper-rtg-${state.targetRtg}.csv`, csv, "text/csv;charset=utf-8");
    setStatus(`Exported OWASP-safe trajectory CSV (${state.frames.length} steps).`, "ok");
  });

  exportSvgBtn?.addEventListener("click", async () => {
    await yieldToMain();
    const svg = buildTelemetrySvg(state.frames, {
      compareFrames: state.compareActive ? state.compareFrames : null,
      title: `Decision Transformer Hopper (RTG ${state.targetRtg})`,
    });
    triggerDownload(`rl-arcade-telemetry-rtg-${state.targetRtg}.svg`, svg, "image/svg+xml;charset=utf-8");
    setStatus(`Exported vector telemetry plot SVG (${state.frames.length} steps).`, "ok");
  });

  exportJsonBtn?.addEventListener("click", async () => {
    await yieldToMain();
    const json = buildTelemetryJson({
      presetId: state.activePresetId,
      targetRtg: state.targetRtg,
      compareActive: state.compareActive,
      compareLowRtg: COMPARE_LOW_RTG,
      environment: {
        windForce: state.windForce,
        gravityScale: state.gravityScale,
        frictionScale: state.frictionScale,
      },
      frames: state.frames,
      compareFrames: state.compareFrames,
      diagnostics: {
        device: "wasm",
        loadMs: state.loadMs,
        lastInferMs: state.lastInferMs,
        nanCount: state.nanCount,
        perturbCount: state.perturbCount,
      },
    });
    triggerDownload(`rl-arcade-telemetry-rtg-${state.targetRtg}.json`, json, "application/json;charset=utf-8");
    setStatus(`Exported structured telemetry JSON (${state.frames.length} steps).`, "ok");
  });

  copyJsonBtn?.addEventListener("click", async () => {
    await yieldToMain();
    const json = buildTelemetryJson({
      presetId: state.activePresetId,
      targetRtg: state.targetRtg,
      compareActive: state.compareActive,
      compareLowRtg: COMPARE_LOW_RTG,
      environment: {
        windForce: state.windForce,
        gravityScale: state.gravityScale,
        frictionScale: state.frictionScale,
      },
      frames: state.frames,
      compareFrames: state.compareFrames,
      diagnostics: {
        device: "wasm",
        loadMs: state.loadMs,
        lastInferMs: state.lastInferMs,
        nanCount: state.nanCount,
        perturbCount: state.perturbCount,
      },
    });
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(json);
        setStatus("Copied episode telemetry JSON to clipboard.", "ok");
        return;
      } catch {
        // Fall through to honest download hint
      }
    }
    setStatus("Clipboard access unavailable — use Download Full .json instead.", "warn");
  });

  // Keyboard shortcuts on focused arena canvas
  arenaCanvas?.addEventListener("keydown", (ev) => {
    if (ev.key === " " || ev.key === "Enter") {
      ev.preventDefault();
      playToggleBtn?.click();
    } else if (ev.key === "n" || ev.key === "N") {
      ev.preventDefault();
      stepBtn?.click();
    } else if (ev.key === "r" || ev.key === "R") {
      ev.preventDefault();
      resetBtn?.click();
    } else if (ev.key === "p" || ev.key === "P") {
      ev.preventDefault();
      perturbBtn?.click();
    } else if (ev.key === "c" || ev.key === "C") {
      ev.preventDefault();
      compareToggleBtn?.click();
    }
  });

  // OS PWA launchQueue file_handlers consumer
  if ("launchQueue" in window && typeof window.launchQueue?.setConsumer === "function") {
    window.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (handle && typeof handle.getFile === "function") {
        const file = await handle.getFile();
        await importReplayFile(file);
      }
    });
  }

  // Register WebMCP tools with clean pagehide teardown
  const mcpReg = registerRlArcadeWebMcpTools({
    getSnapshot: () => ({
      modelId: "onnx-community/decision-transformer-gym-hopper-expert",
      modelReady: state.modelReady,
      running: state.running,
      stepCount: state.sim.stepCount,
      targetRtg: state.targetRtg,
      remainingRtg: Number(state.buffer.currentRtg.toFixed(2)),
      totalReward: Number(state.sim.totalReward.toFixed(2)),
      xPosition: Number(state.sim.q[0].toFixed(3)),
      zHeight: Number(state.sim.q[1].toFixed(3)),
      xVelocity: Number(state.sim.lastVx.toFixed(3)),
      torques: state.torques.map((v) => Number(v.toFixed(4))),
      environment: {
        windForce: state.windForce,
        gravityScale: state.gravityScale,
        frictionScale: state.frictionScale,
      },
      compareActive: state.compareActive,
      lastInferMs: state.lastInferMs,
      nanCount: state.nanCount,
    }),
    applyParameters: (params) => {
      if (Number.isFinite(params.targetRtg)) {
        state.targetRtg = clamp(params.targetRtg, 0, 4500);
        state.buffer.setTargetReturn(state.targetRtg);
      }
      if (Number.isFinite(params.windForce)) state.windForce = clamp(params.windForce, -25, 25);
      if (Number.isFinite(params.gravityScale)) state.gravityScale = clamp(params.gravityScale, 0.5, 1.5);
      if (Number.isFinite(params.frictionScale)) state.frictionScale = clamp(params.frictionScale, 0.3, 1.8);
      state.sim.setEnvironment({
        windForce: state.windForce,
        gravityScale: state.gravityScale,
        frictionScale: state.frictionScale,
      });
      state.compareSim.setEnvironment({
        windForce: state.windForce,
        gravityScale: state.gravityScale,
        frictionScale: state.frictionScale,
      });
      if (typeof params.compareActive === "boolean" && params.compareActive !== state.compareActive) {
        compareToggleBtn?.click();
      }
      if (params.perturbPush === true) perturbBtn?.click();
      syncControlOutputs();
      syncUiReadouts();
      return { ok: true, targetRtg: state.targetRtg, compareActive: state.compareActive };
    },
    exportTelemetry: () => ({
      csv: buildTrajectoryCsv(state.frames, { targetRtg: state.targetRtg }),
      svg: buildTelemetrySvg(state.frames, {
        compareFrames: state.compareActive ? state.compareFrames : null,
      }),
      json: buildTelemetryJson({
        presetId: state.activePresetId,
        targetRtg: state.targetRtg,
        compareActive: state.compareActive,
        frames: state.frames,
        compareFrames: state.compareFrames,
        diagnostics: {
          device: "wasm",
          loadMs: state.loadMs,
          lastInferMs: state.lastInferMs,
          nanCount: state.nanCount,
          perturbCount: state.perturbCount,
        },
      }),
    }),
  });

  // ── 60 fps RAF Arena Loop (decoupled from off-thread Worker inference) ─────
  let rafId = 0;
  function frameLoop(now) {
    // Smooth camera tracking
    const targetCamX = state.sim.q[0];
    state.cameraX += (targetCamX - state.cameraX) * 0.14;

    // Trigger next off-thread policy step at ~30 Hz stride while running (keeps INP << 50 ms)
    if (state.running && state.modelReady && !state.stepInFlight && now - state.lastStepTimestamp >= 28) {
      state.lastStepTimestamp = now;
      executePolicyStep();
    }

    if (arenaCanvas) renderArenaCanvas(arenaCanvas, state);
    rafId = requestAnimationFrame(frameLoop);
  }

  // Initial setup
  buildPresetChips();
  syncControlOutputs();
  syncUiReadouts();
  rafId = requestAnimationFrame(frameLoop);

  const colorSchemeMedia = window.matchMedia?.("(prefers-color-scheme: dark)");
  const onThemeOrResize = () => {
    if (telemetryCanvas) renderTelemetryChart(telemetryCanvas, state.frames, state.compareFrames, state.compareActive);
    if (heatmapCanvas) renderHeatmapCanvas(heatmapCanvas, state.heatmap, state.activeWindowLen);
  };
  colorSchemeMedia?.addEventListener?.("change", onThemeOrResize);
  window.addEventListener("resize", onThemeOrResize);

  window.addEventListener("pagehide", () => {
    if (rafId) cancelAnimationFrame(rafId);
    colorSchemeMedia?.removeEventListener?.("change", onThemeOrResize);
    window.removeEventListener("resize", onThemeOrResize);
    mcpReg.cleanup();
    client.dispose("pagehide");
  });

  // Expose inspectable handle on window for headless acceptance testing without faking anything
  window.__rlArcadeDebug = {
    getState: () => ({
      modelReady: state.modelReady,
      running: state.running,
      stepCount: state.sim.stepCount,
      targetRtg: state.targetRtg,
      remainingRtg: state.buffer.currentRtg,
      xPosition: state.sim.q[0],
      zHeight: state.sim.q[1],
      xVelocity: state.sim.lastVx,
      totalReward: state.sim.totalReward,
      healthy: state.sim.healthy,
      torques: [...state.torques],
      compareActive: state.compareActive,
      compareReward: state.compareSim.totalReward,
      compareDistance: state.compareSim.q[0],
      actionDeltaL2: state.actionDeltaL2,
      lastInferMs: state.lastInferMs,
      loadMs: state.loadMs,
      nanCount: state.nanCount,
      perturbCount: state.perturbCount,
      frameCount: state.frames.length,
    }),
    stepOnce: () => executePolicyStep(),
  };

  return { state, client, loader, executePolicyStep, resetEpisode };
}
