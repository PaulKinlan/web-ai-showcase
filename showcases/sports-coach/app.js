// Multi-Athlete Sports & Form Analyzer Controller (/showcases/sports-coach/, coach.webai.show)
// Chains two real off-main-thread ONNX Runtime Web 1.21.0 worker pipelines:
//   Stage 1: ./worker.js — Xenova/RTMO-s (19.9 MB fp16 precision) + Xenova/movenet-multipose-lightning (19.0 MB fp32 real-time)
//   Stage 2: ../../models/raft-optical-flow/worker.js — opencv/optical_flow_estimation_raft (64.0 MB dense optical flow)
//
// Zero DOM access at module top level so Node 22 tests can import WORKER_URLS, PoseWorkerClient,
// RaftWorkerClient, isDisposedError, yieldToMain, drawCoachOverlays, and registerSportsCoachWebMcpTools.

import {
  ATHLETE_PALETTE,
  buildBiomechanicsCsv,
  buildBiomechanicsJson,
  clamp,
  COCO_SKELETON_EDGES,
  countNonFinite,
  DEFAULT_CLIP_FRAMES,
  DRILL_PRESETS,
  extractFlowArrowField,
  getDrillPreset,
  MAX_TIMELINE_FRAMES,
  MAX_UPLOAD_BYTES,
  MOVENET_DTYPE,
  MOVENET_SIZE_MB,
  RAFT_DTYPE,
  RAFT_INPUT_H,
  RAFT_INPUT_W,
  RAFT_SIZE_MB,
  renderDrillFrame,
  RTMO_DTYPE,
  RTMO_SIZE_MB,
  sampleAthleteVelocityFromFlow,
  STAGE_HEIGHT,
  STAGE_WIDTH,
} from "./coach-core.mjs";

export const WORKER_URLS = Object.freeze({
  pose: new URL("./worker.js", import.meta.url),
  raft: new URL("../../models/raft-optical-flow/worker.js", import.meta.url),
});

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(
    err && (err.isDisposed === true || err.code === "DISPOSED" || err.cancelledByEpoch === true),
  );
}

export function yieldToMain() {
  if (globalThis.scheduler && typeof globalThis.scheduler.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Lifecycle-Safe Multi-Engine Pose Worker Client ──────────────────────────

export class PoseWorkerClient {
  constructor({ workerUrl = WORKER_URLS.pose, workerFactory = null } = {}) {
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this.worker = null;
    this.readyByEngine = { rtmo: false, movenet: false };
    this.progressHandlers = { rtmo: null, movenet: null };
    this._loadPromises = { rtmo: null, movenet: null };
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardown(worker, err);
    };

    worker.addEventListener("message", (ev) => {
      if (this.worker !== worker) return;
      this._onMessage(ev.data, worker);
    });
    worker.addEventListener("error", (ev) => {
      ev?.preventDefault?.();
      onFatal(new Error(ev?.message || "Multi-athlete pose worker crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Multi-athlete pose worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _teardown(worker, err) {
    if (this.worker === worker) this.worker = null;
    this.readyByEngine.rtmo = false;
    this.readyByEngine.movenet = false;
    this._loadPromises.rtmo = null;
    this._loadPromises.movenet = null;
    if (worker) {
      try {
        worker.terminate();
      } catch { /* terminated */ }
    }
    const queued = this._queue.splice(0);
    for (const item of queued) item.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;
    if (msg.type === "progress") {
      const fn = this.progressHandlers[msg.engine];
      if (typeof fn === "function") fn(msg.p || msg);
      return;
    }
    if (msg.id && this._pending.has(msg.id)) {
      const entry = this._pending.get(msg.id);
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      if (msg.type === "error") {
        entry.reject(new Error(msg.message || "Pose inference failed"));
      } else {
        entry.resolve(msg);
      }
      this._pump();
    }
  }

  _enqueue(payload, transfer = []) {
    return new Promise((resolve, reject) => {
      const id = ++this._id;
      this._queue.push({ id, payload: { ...payload, id }, transfer, resolve, reject });
      this._pump();
    });
  }

  _pump() {
    if (this._inFlight || !this._queue.length) return;
    const worker = this._ensureWorker();
    const next = this._queue.shift();
    this._inFlight = next.id;
    this._pending.set(next.id, { resolve: next.resolve, reject: next.reject });
    worker.postMessage(next.payload, next.transfer);
  }

  load(engine = "rtmo", onProgress = null) {
    const key = engine === "movenet" ? "movenet" : "rtmo";
    if (onProgress) this.progressHandlers[key] = onProgress;
    if (this.readyByEngine[key]) return Promise.resolve({ engine: key, device: "wasm" });
    if (this._loadPromises[key]) return this._loadPromises[key];

    const p = this._enqueue({ type: "load", engine: key })
      .then((res) => {
        this.readyByEngine[key] = true;
        return res;
      })
      .finally(() => {
        this._loadPromises[key] = null;
      });
    this._loadPromises[key] = p;
    return p;
  }

  inferPose({ engine = "rtmo", rgba, width, height, boxThreshold, kptThreshold, previousAthletes = null }) {
    const copy = new Uint8ClampedArray(rgba);
    return this._enqueue(
      {
        type: "pose",
        engine: engine === "movenet" ? "movenet" : "rtmo",
        rgba: copy,
        width,
        height,
        boxThreshold,
        kptThreshold,
        previousAthletes,
      },
      [copy.buffer],
    );
  }

  async disposeEngine(engine = "rtmo") {
    const key = engine === "movenet" ? "movenet" : "rtmo";
    this.readyByEngine[key] = false;
    this._loadPromises[key] = null;
    if (!this.worker) return;
    try {
      await this._enqueue({ type: "dispose", engine: key });
    } catch { /* ignore */ }
    if (!this.readyByEngine.rtmo && !this.readyByEngine.movenet && this.worker) {
      this._teardown(this.worker, makeDisposedError("Pose worker disposed"));
    }
  }

  disposeAll(reason = "Pose models released from memory") {
    if (this.worker) {
      this._teardown(this.worker, makeDisposedError(reason));
    }
  }
}

// ── Lifecycle-Safe RAFT Optical Flow Client (Reuses ../../models/raft-optical-flow/worker.js)

export class RaftWorkerClient {
  constructor({ workerUrl = WORKER_URLS.raft, workerFactory = null } = {}) {
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.onProgress = null;
    this._loadPromise = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardown(worker, err);
    };
    worker.addEventListener("message", (ev) => {
      if (this.worker !== worker) return;
      this._onMessage(ev.data, worker);
    });
    worker.addEventListener("error", (ev) => {
      ev?.preventDefault?.();
      onFatal(new Error(ev?.message || "RAFT optical-flow worker crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("RAFT optical-flow worker sent an unreadable message"));
    });
    this.worker = worker;
    return worker;
  }

  _teardown(worker, err) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this._loadPromise = null;
    if (worker) {
      try {
        worker.terminate();
      } catch { /* terminated */ }
    }
    const waiters = this._loadWaiters.splice(0);
    for (const w of waiters) w.reject(err);
    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;
    if (msg.type === "progress") {
      if (typeof this.onProgress === "function") this.onProgress(msg.p || msg);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve({ device: msg.device || "wasm" });
      return;
    }
    if (msg.type === "error" && !msg.id && this._loadWaiters.length) {
      const err = new Error(msg.message || "RAFT model failed to load");
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.reject(err);
      return;
    }
    if (msg.id && this._pending.has(msg.id)) {
      const entry = this._pending.get(msg.id);
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      if (msg.type === "error") {
        entry.reject(new Error(msg.message || "RAFT optical flow failed"));
      } else {
        entry.resolve(msg);
      }
      this._pump();
    }
  }

  _pump() {
    if (this._inFlight || !this._queue.length) return;
    const worker = this._ensureWorker();
    const next = this._queue.shift();
    this._inFlight = next.id;
    this._pending.set(next.id, { resolve: next.resolve, reject: next.reject });
    worker.postMessage(next.payload, next.transfer);
  }

  load(onProgress = null) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready) return Promise.resolve({ device: "wasm" });
    if (this._loadPromise) return this._loadPromise;
    const worker = this._ensureWorker();
    this._loadPromise = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      worker.postMessage({ type: "load" });
    }).finally(() => {
      this._loadPromise = null;
    });
    return this._loadPromise;
  }

  computeFlow(frame1Rgba480x360, frame2Rgba480x360) {
    const f1 = new Uint8ClampedArray(frame1Rgba480x360);
    const f2 = new Uint8ClampedArray(frame2Rgba480x360);
    return new Promise((resolve, reject) => {
      const id = ++this._id;
      this._queue.push({
        id,
        payload: { type: "flow", id, frame1: f1, frame2: f2 },
        transfer: [f1.buffer, f2.buffer],
        resolve,
        reject,
      });
      this._pump();
    });
  }

  dispose(reason = "RAFT optical flow released from memory") {
    if (this.worker) {
      this._teardown(this.worker, makeDisposedError(reason));
    }
  }
}

// ── Canvas Biomechanical Overlays (Skeletons, Protractor Arcs & Flow Arrows) ─

function drawProtractorArc(ctx, a, b, c, angleDeg, labelPrefix, accentColor, stageW, stageH, placedRects) {
  if (!a || !b || !c || angleDeg == null) return;
  const ang1 = Math.atan2(a.y - b.y, a.x - b.x);
  const ang2 = Math.atan2(c.y - b.y, c.x - b.x);
  let diff = ang2 - ang1;
  while (diff > Math.PI) diff -= Math.PI * 2;
  while (diff < -Math.PI) diff += Math.PI * 2;
  const radius = 20;

  ctx.save();
  // Translucent protractor wedge
  ctx.fillStyle = "rgba(255, 255, 255, 0.24)";
  ctx.beginPath();
  ctx.moveTo(b.x, b.y);
  ctx.arc(b.x, b.y, radius, ang1, ang1 + diff, diff < 0);
  ctx.closePath();
  ctx.fill();

  // Crisp protractor arc stroke
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  ctx.arc(b.x, b.y, radius, ang1, ang1 + diff, diff < 0);
  ctx.stroke();

  // Degree callout positioned along bisector, collision-avoided & clamped strictly inside stage
  const bisector = ang1 + diff / 2;
  const txt = `${labelPrefix} ${Math.round(angleDeg)}°`;
  ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
  const tw = ctx.measureText(txt).width + 10;
  const th = 18;
  let lx = clamp(b.x + Math.cos(bisector) * 34 - tw / 2, 6, stageW - tw - 6);
  let ly = clamp(b.y + Math.sin(bisector) * 34 - th / 2, 6, stageH - th - 6);

  if (Array.isArray(placedRects)) {
    const overlaps = (x, y) =>
      placedRects.some((r) => x < r.x + r.w + 4 && x + tw + 4 > r.x && y < r.y + r.h + 3 && y + th + 3 > r.y);
    const offsets = [0, -22, 22, -44, 44];
    for (const dy of offsets) {
      const candY = clamp(ly + dy, 6, stageH - th - 6);
      if (!overlaps(lx, candY)) {
        ly = candY;
        break;
      }
    }
    placedRects.push({ x: lx, y: ly, w: tw, h: th });
  }

  ctx.fillStyle = "rgba(18, 20, 28, 0.88)";
  ctx.fillRect(lx, ly, tw, th);
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 1;
  ctx.strokeRect(lx, ly, tw, th);
  ctx.fillStyle = "rgb(249, 248, 244)";
  ctx.fillText(txt, lx + 5, ly + 13);
  ctx.restore();
}

export function drawCoachOverlays(ctx, {
  athletes = [],
  focusedAthleteId = 1,
  flowArrows = [],
  showSkeletons = true,
  showProtractor = true,
  showFlow = true,
  flowScale = 1.4,
  kptThreshold = 0.2,
} = {}) {
  const W = ctx.canvas.width;
  const H = ctx.canvas.height;
  const placedRects = [];

  // 1. RAFT Optical Flow velocity trail arrows (highlight athlete regions, keep background subtle)
  if (showFlow && Array.isArray(flowArrows) && flowArrows.length > 0) {
    ctx.save();
    const nearAthlete = (x, y) =>
      athletes.some((a) => {
        const [x1, y1, x2, y2] = a.bbox;
        return x >= x1 - 20 && x <= x2 + 20 && y >= y1 - 14 && y <= y2 + 14;
      });
    for (const arrow of flowArrows) {
      const dx = arrow.vx * flowScale;
      const dy = arrow.vy * flowScale;
      const len = Math.hypot(dx, dy);
      if (len < 2.5) continue;
      const onSubject = athletes.length === 0 || nearAthlete(arrow.x, arrow.y) || arrow.mag >= 13;
      const x2 = clamp(arrow.x + dx, 2, W - 2);
      const y2 = clamp(arrow.y + dy, 2, H - 2);
      const norm = clamp(arrow.mag / 20, 0, 1);
      const r = Math.round(48 + norm * 204);
      const g = Math.round(212 - norm * 116);
      const b = Math.round(238 - norm * 190);
      const col = `rgba(${r}, ${g}, ${b}, ${onSubject ? 0.9 : 0.28})`;
      ctx.strokeStyle = col;
      ctx.fillStyle = col;
      ctx.lineWidth = onSubject ? 2.0 : 1.3;
      ctx.beginPath();
      ctx.moveTo(arrow.x, arrow.y);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      const headAng = Math.atan2(y2 - arrow.y, x2 - arrow.x);
      const hl = Math.min(onSubject ? 7.5 : 5, len * 0.45);
      ctx.beginPath();
      ctx.moveTo(x2, y2);
      ctx.lineTo(x2 - hl * Math.cos(headAng - 0.55), y2 - hl * Math.sin(headAng - 0.55));
      ctx.lineTo(x2 - hl * Math.cos(headAng + 0.55), y2 - hl * Math.sin(headAng + 0.55));
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();
  }

  // 2. Multi-athlete bounding brackets, skeletons & velocity summary vectors
  if (showSkeletons && Array.isArray(athletes)) {
    for (const ath of athletes) {
      const pal = ath.palette || ATHLETE_PALETTE[(ath.athleteId - 1) % ATHLETE_PALETTE.length];
      const isFocused = ath.athleteId === focusedAthleteId;
      const [x1, y1, x2, y2] = ath.bbox;

      ctx.save();
      // Subtle athlete frame border (highlighted for focused athlete)
      ctx.strokeStyle = isFocused ? pal.bright : pal.stroke;
      ctx.lineWidth = isFocused ? 2.6 : 1.6;
      ctx.strokeRect(x1, y1, Math.max(8, x2 - x1), Math.max(8, y2 - y1));

      // Athlete identity badge (color + text label, never color alone)
      const velTag = ath.velocity ? ` · ${ath.velocity.meanSpeedPx.toFixed(1)} px/f` : "";
      const tagText = `${pal.tag} · ${Math.round(ath.score * 100)}%${velTag}`;
      ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      const bw = ctx.measureText(tagText).width + 12;
      const bh = 20;
      const bx = clamp(x1, 4, W - bw - 4);
      const by = clamp(y1 - bh - 3, 4, H - bh - 4);
      ctx.fillStyle = pal.badgeBg;
      ctx.fillRect(bx, by, bw, bh);
      ctx.fillStyle = "rgb(249, 248, 244)";
      ctx.fillText(tagText, bx + 6, by + 14);
      placedRects.push({ x: bx, y: by, w: bw, h: bh });

      // Skeleton edges
      const kps = ath.keypoints || [];
      ctx.lineCap = "round";
      for (const [i, j] of COCO_SKELETON_EDGES) {
        const a = kps[i];
        const b = kps[j];
        if (!a || !b || a.score < kptThreshold || b.score < kptThreshold) continue;
        // Dark-outline halo for WCAG legibility over any background
        ctx.strokeStyle = "rgba(18, 20, 28, 0.72)";
        ctx.lineWidth = isFocused ? 5.2 : 4.0;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();

        ctx.strokeStyle = isFocused ? pal.bright : pal.stroke;
        ctx.lineWidth = isFocused ? 3.0 : 2.2;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }

      // Draw the 12 athletic body joints (indices 5..16) cleanly, leaving faceless mannequin heads uncluttered
      for (const kp of kps) {
        if (!kp || kp.index < 5 || kp.score < kptThreshold) continue;
        ctx.fillStyle = "rgb(18, 20, 28)";
        ctx.beginPath();
        ctx.arc(kp.x, kp.y, isFocused ? 4.4 : 3.4, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "rgb(249, 248, 244)";
        ctx.beginPath();
        ctx.arc(kp.x, kp.y, isFocused ? 2.6 : 2.0, 0, Math.PI * 2);
        ctx.fill();
      }

      // Bold per-athlete RAFT velocity resultant arrow from torso centroid
      if (showFlow && ath.velocity && ath.velocity.meanSpeedPx >= 1.0) {
        const cx = ath.centroid[0];
        const cy = ath.centroid[1];
        const vx = ath.velocity.meanVx * flowScale * 2.1;
        const vy = ath.velocity.meanVy * flowScale * 2.1;
        const tx = clamp(cx + vx, 8, W - 8);
        const ty = clamp(cy + vy, 8, H - 8);
        ctx.strokeStyle = "rgba(18, 20, 28, 0.8)";
        ctx.lineWidth = 5;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(tx, ty);
        ctx.stroke();

        ctx.strokeStyle = "rgb(245, 196, 100)";
        ctx.fillStyle = "rgb(245, 196, 100)";
        ctx.lineWidth = 2.8;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(tx, ty);
        ctx.stroke();

        const ang = Math.atan2(ty - cy, tx - cx);
        ctx.beginPath();
        ctx.moveTo(tx, ty);
        ctx.lineTo(tx - 10 * Math.cos(ang - 0.5), ty - 10 * Math.sin(ang - 0.5));
        ctx.lineTo(tx - 10 * Math.cos(ang + 0.5), ty - 10 * Math.sin(ang + 0.5));
        ctx.closePath();
        ctx.fill();
      }

      ctx.restore();
    }
  }

  // 3. Live Biomechanical Joint-Angle Protractor arcs for the focused athlete
  if (showProtractor && Array.isArray(athletes) && athletes.length > 0) {
    const target = athletes.find((a) => a.athleteId === focusedAthleteId) || athletes[0];
    if (target) {
      const k = target.keypoints || [];
      const b = target.biomechanics || {};
      const pal = target.palette || ATHLETE_PALETTE[0];
      // Prefer right side if visible, else left side for knee, hip, and elbow protractors
      if (b.rightKnee != null) {
        drawProtractorArc(ctx, k[12], k[14], k[16], b.rightKnee, "K", pal.bright, W, H, placedRects);
      } else if (b.leftKnee != null) {
        drawProtractorArc(ctx, k[11], k[13], k[15], b.leftKnee, "K", pal.bright, W, H, placedRects);
      }
      if (b.rightHip != null) {
        drawProtractorArc(ctx, k[6], k[12], k[14], b.rightHip, "H", "rgb(110, 231, 156)", W, H, placedRects);
      } else if (b.leftHip != null) {
        drawProtractorArc(ctx, k[5], k[11], k[13], b.leftHip, "H", "rgb(110, 231, 156)", W, H, placedRects);
      }
      if (b.rightElbow != null) {
        drawProtractorArc(ctx, k[6], k[8], k[10], b.rightElbow, "E", "rgb(245, 196, 100)", W, H, placedRects);
      } else if (b.leftElbow != null) {
        drawProtractorArc(ctx, k[5], k[7], k[9], b.leftElbow, "E", "rgb(245, 196, 100)", W, H, placedRects);
      }
    }
  }
}

// ── WebMCP Interoperability Registration ────────────────────────────────────

export function registerSportsCoachWebMcpTools(hooks, modelContext = globalThis.navigator?.modelContext) {
  if (!modelContext || typeof modelContext.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const ac = new AbortController();
  const registered = [];
  const defs = [
    {
      name: "inspect_sports_coach_telemetry",
      description: "Inspect active sports drill, frame index, detected athletes, joint-angle biomechanics, and RAFT flow state.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => {
        const s = hooks.getState();
        const active = s.frames[s.activeIndex];
        return {
          drillId: s.drillId,
          drillName: s.drillName,
          frameIndex: s.activeIndex + 1,
          frameCount: s.frames.length,
          poseEngine: s.poseEngine,
          rtmoReady: s.rtmoReady,
          movenetReady: s.movenetReady,
          raftReady: s.raftReady,
          athleteCount: active?.athletes?.length ?? 0,
          focusedAthleteId: s.focusedAthleteId,
          flowComputed: Boolean(active?.flowArrows?.length),
          nanCount: s.nanCount,
        };
      },
    },
    {
      name: "select_sports_coach_drill_and_frame",
      description: "Switch to a faceless procedural drill preset (relay-pass, doubles-tennis, sync-squat) and jump to a 1-based frame index.",
      inputSchema: {
        type: "object",
        properties: {
          drillId: { type: "string", enum: DRILL_PRESETS.map((d) => d.id) },
          frameIndex: { type: "integer", minimum: 1, maximum: MAX_TIMELINE_FRAMES },
        },
      },
      execute: async (args) => hooks.selectDrillAndFrame(args || {}),
    },
    {
      name: "export_sports_coach_biomechanics_json",
      description: "Return the structured OWASP-safe biomechanics and RAFT velocity JSON report for the current session.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => hooks.exportJson(),
    },
  ];
  for (const def of defs) {
    try {
      modelContext.registerTool(def, { signal: ac.signal });
      registered.push(def.name);
    } catch { /* ignore unsupported registration */ }
  }
  return {
    registered,
    cleanup: () => ac.abort(),
  };
}

// ── Main Studio Controller ──────────────────────────────────────────────────

export async function initSportsCoachStudio({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
}) {
  initStudioBar?.();
  hydrateShowCode?.();

  const $ = (id) => document.getElementById(id);
  const els = {
    workspace: $("workspaceFrame"),
    drillStrip: $("drillPresetRow"),
    mediaFileInput: $("mediaFileInput"),
    cameraBtn: $("cameraToggleBtn"),
    analyzePrimaryBtn: $("analyzePrimaryBtn"),
    engineGroup: $("poseEngineGroup"),
    toggleSkeletonsBtn: $("toggleSkeletonsBtn"),
    toggleProtractorBtn: $("toggleProtractorBtn"),
    toggleFlowBtn: $("toggleFlowBtn"),
    stageFrameReadout: $("stageFrameReadout"),
    stagePoseReadout: $("stagePoseReadout"),
    stageCanvas: $("stageCanvas"),
    canvasFallbackDesc: $("canvasFallbackDesc"),
    liveVideo: $("liveVideo"),
    prevFrameBtn: $("prevFrameBtn"),
    playToggleBtn: $("playToggleBtn"),
    nextFrameBtn: $("nextFrameBtn"),
    fpsSelect: $("fpsSelect"),
    frameScrubInput: $("frameScrubInput"),
    frameScrubOut: $("frameScrubOut"),
    filmstrip: $("filmstrip"),
    studioStatus: $("studioStatus"),
    pipelineProgress: $("pipelineProgress"),
    hwDiagBanner: $("hwDiagBanner"),
    athleteTabs: $("athleteTabs"),
    protractorMeta: $("protractorMeta"),
    kneeVal: $("kneeVal"),
    kneeSides: $("kneeSides"),
    kneeBar: $("kneeBar"),
    hipVal: $("hipVal"),
    hipSides: $("hipSides"),
    hipBar: $("hipBar"),
    elbowVal: $("elbowVal"),
    elbowSides: $("elbowSides"),
    elbowBar: $("elbowBar"),
    torsoVal: $("torsoVal"),
    torsoSides: $("torsoSides"),
    torsoBar: $("torsoBar"),
    symmetryBadge: $("symmetryBadge"),
    symmetryDiffVal: $("symmetryDiffVal"),
    coachingCue: $("coachingCue"),
    confThresholdInput: $("confThresholdInput"),
    confThresholdOut: $("confThresholdOut"),
    flowScaleInput: $("flowScaleInput"),
    flowScaleOut: $("flowScaleOut"),
    runFlowPairBtn: $("runFlowPairBtn"),
    runFlowAllBtn: $("runFlowAllBtn"),
    flowVelocityList: $("flowVelocityList"),
    openExportDialogBtn: $("openExportDialogBtn"),
    quickPngBtn: $("quickPngBtn"),
    quickCsvBtn: $("quickCsvBtn"),
    quickJsonBtn: $("quickJsonBtn"),
    exportDialog: $("exportDialog"),
    exportDialogSub: $("exportDialogSub"),
    exportDialogPreview: $("exportDialogPreview"),
    exportDialogTableBody: $("exportDialogTableBody"),
    exportDialogCloseBtn: $("exportDialogCloseBtn"),
    exportDialogDoneBtn: $("exportDialogDoneBtn"),
    exportDialogPngBtn: $("exportDialogPngBtn"),
    exportDialogCsvBtn: $("exportDialogCsvBtn"),
    exportDialogJsonBtn: $("exportDialogJsonBtn"),
    modelPackMount: document.querySelector("[data-model-pack]"),
    loaderRtmo: $("loader-rtmo"),
    loaderMovenet: $("loader-movenet"),
    loaderRaft: $("loader-raft"),
    diagRtmo: $("diagRtmo"),
    diagMovenet: $("diagMovenet"),
    diagRaft: $("diagRaft"),
    diagIntegrity: $("diagIntegrity"),
  };

  const ctx = els.stageCanvas.getContext("2d", { willReadFrequently: true });
  const poseClient = new PoseWorkerClient();
  const raftClient = new RaftWorkerClient();

  const state = {
    drillId: DRILL_PRESETS[0].id,
    drillName: DRILL_PRESETS[0].title,
    sourceKind: "procedural-drill",
    poseEngine: "rtmo", // "rtmo" | "movenet"
    frames: [],
    activeIndex: 0,
    focusedAthleteId: 1,
    playing: false,
    playTimer: null,
    fps: 4,
    showSkeletons: true,
    showProtractor: true,
    showFlow: true,
    boxThreshold: 0.3,
    kptThreshold: 0.2,
    flowScale: 1.4,
    rtmoReady: false,
    movenetReady: false,
    raftReady: false,
    busy: false,
    nanCount: 0,
    lastRtmoMs: null,
    lastMovenetMs: null,
    lastRaftMs: null,
    cameraStream: null,
    cameraActive: false,
    cameraRaf: 0,
    cameraInFlight: false,
    cameraAthletes: [],
  };

  let rtmoLoader = null;
  let movenetLoader = null;
  let raftLoader = null;

  function setStatus(message, kind = "") {
    els.studioStatus.textContent = message;
    els.studioStatus.classList.remove("err", "ok");
    if (kind) els.studioStatus.classList.add(kind);
  }

  function setProgress(pct, visible = true) {
    if (!visible) {
      els.pipelineProgress.hidden = true;
      els.pipelineProgress.value = 0;
      return;
    }
    els.pipelineProgress.hidden = false;
    els.pipelineProgress.value = clamp(Math.round(pct), 0, 100);
  }

  function getActiveEngineModelId() {
    return state.poseEngine === "movenet" ? "Xenova/movenet-multipose-lightning" : "Xenova/RTMO-s";
  }

  function isActiveEngineReady() {
    return state.poseEngine === "movenet" ? state.movenetReady : state.rtmoReady;
  }

  function createOffscreenCanvas(w, h) {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    return c;
  }

  function extractRgbaAtSize(srcCanvas, w, h) {
    const c = createOffscreenCanvas(w, h);
    c.getContext("2d", { willReadFrequently: true }).drawImage(srcCanvas, 0, 0, w, h);
    return c.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, w, h).data;
  }

  function updateDiagnostics() {
    els.diagRtmo.textContent = state.rtmoReady
      ? state.lastRtmoMs != null
        ? `Ready · ${state.lastRtmoMs} ms`
        : "Ready · CPU WASM fp16"
      : "Not downloaded (19.9 MB)";
    els.diagMovenet.textContent = state.movenetReady
      ? state.lastMovenetMs != null
        ? `Ready · ${state.lastMovenetMs} ms`
        : "Ready · CPU WASM fp32"
      : "Optional · 30 fps (19.0 MB)";
    els.diagRaft.textContent = state.raftReady
      ? state.lastRaftMs != null
        ? `Ready · ${state.lastRaftMs} ms`
        : "Ready · CPU WASM fp32"
      : "Optional · Velocity (64.0 MB)";
    els.diagIntegrity.textContent = `${state.nanCount} NaN · ${STAGE_WIDTH}×${STAGE_HEIGHT}`;
  }

  function updateButtons() {
    const ready = isActiveEngineReady();
    const engLabel = state.poseEngine === "movenet"
      ? `MoveNet 30fps (~${MOVENET_SIZE_MB.toFixed(1)} MB)`
      : `RTMO-s (~${RTMO_SIZE_MB.toFixed(1)} MB)`;
    els.analyzePrimaryBtn.disabled = state.busy;
    els.analyzePrimaryBtn.textContent = state.busy
      ? "Analyzing…"
      : ready
      ? state.frames.length > 1
        ? `Analyze All ${state.frames.length} Frames`
        : "Analyze Frame"
      : `Download & Analyze · ${engLabel}`;

    const hasPair = state.frames.length >= 2 && !state.cameraActive;
    els.runFlowPairBtn.disabled = state.busy || !hasPair;
    els.runFlowPairBtn.textContent = state.raftReady
      ? `Compute Flow (F${Math.min(state.activeIndex + 1, Math.max(1, state.frames.length - 1))}→F${Math.min(state.activeIndex + 2, state.frames.length)})`
      : `Download & Run RAFT (~${RAFT_SIZE_MB.toFixed(0)} MB)`;
    els.runFlowAllBtn.disabled = state.busy || !hasPair;

    els.cameraBtn.setAttribute("aria-pressed", state.cameraActive ? "true" : "false");
    els.cameraBtn.textContent = state.cameraActive ? "Stop Camera" : "Live Camera";

    for (const btn of els.engineGroup.querySelectorAll("button[data-engine]")) {
      btn.setAttribute("aria-pressed", btn.dataset.engine === state.poseEngine ? "true" : "false");
    }
    els.toggleSkeletonsBtn.setAttribute("aria-pressed", state.showSkeletons ? "true" : "false");
    els.toggleProtractorBtn.setAttribute("aria-pressed", state.showProtractor ? "true" : "false");
    els.toggleFlowBtn.setAttribute("aria-pressed", state.showFlow ? "true" : "false");
    els.playToggleBtn.setAttribute("aria-pressed", state.playing ? "true" : "false");
    els.playToggleBtn.textContent = state.playing ? "Pause" : "Play";

    updateDiagnostics();
  }

  function renderProtractorInspector() {
    const active = state.cameraActive
      ? { athletes: state.cameraAthletes, flowStats: null }
      : state.frames[state.activeIndex];
    const athletes = active?.athletes || [];

    // Rebuild athlete selector chips via safe DOM node construction
    els.athleteTabs.replaceChildren();
    if (!athletes.length) {
      const empty = document.createElement("span");
      empty.className = "sc-card-meta";
      empty.textContent = isActiveEngineReady()
        ? "No athletes above confidence threshold — click Analyze or lower threshold."
        : "Run Pose Analysis to detect athletes and unlock live joint protractors.";
      els.athleteTabs.appendChild(empty);
      els.protractorMeta.textContent = "Pending pose inference";
      els.kneeVal.textContent = "—";
      els.kneeSides.textContent = "L — · R —";
      els.kneeBar.style.inlineSize = "0%";
      els.hipVal.textContent = "—";
      els.hipSides.textContent = "L — · R —";
      els.hipBar.style.inlineSize = "0%";
      els.elbowVal.textContent = "—";
      els.elbowSides.textContent = "L — · R —";
      els.elbowBar.style.inlineSize = "0%";
      els.torsoVal.textContent = "—";
      els.torsoSides.textContent = "Forward lean from vertical";
      els.torsoBar.style.inlineSize = "0%";
      els.symmetryDiffVal.textContent = "—";
      els.symmetryBadge.textContent = "Awaiting Pose";
      els.symmetryBadge.removeAttribute("data-grade");
      els.coachingCue.textContent = "No canned biomechanics — run live pose inference to inspect real joint angles.";
      renderFlowReadout(active);
      return;
    }

    if (!athletes.some((a) => a.athleteId === state.focusedAthleteId)) {
      state.focusedAthleteId = athletes[0].athleteId;
    }

    for (const ath of athletes) {
      const pal = ath.palette || ATHLETE_PALETTE[(ath.athleteId - 1) % ATHLETE_PALETTE.length];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sc-athlete-chip";
      btn.setAttribute("aria-pressed", ath.athleteId === state.focusedAthleteId ? "true" : "false");

      const dot = document.createElement("span");
      dot.className = "sc-chip-dot";
      dot.style.backgroundColor = pal.stroke;
      dot.setAttribute("aria-hidden", "true");

      const title = document.createElement("span");
      title.textContent = `${pal.tag} · ${pal.label}`;

      const sub = document.createElement("span");
      sub.className = "sc-chip-sub";
      sub.textContent = `${Math.round(ath.score * 100)}%`;

      btn.append(dot, title, sub);
      btn.addEventListener("click", () => {
        state.focusedAthleteId = ath.athleteId;
        paintStage();
        renderProtractorInspector();
      });
      els.athleteTabs.appendChild(btn);
    }

    const focus = athletes.find((a) => a.athleteId === state.focusedAthleteId) || athletes[0];
    const b = focus.biomechanics || {};
    const fmtDeg = (v) => (v != null ? `${v.toFixed(1)}°` : "—");
    els.protractorMeta.textContent = `Athlete #${focus.athleteId} · ${focus.visibleKeypoints}/17 keypoints`;

    els.kneeVal.textContent = fmtDeg(b.kneeFlexion);
    els.kneeSides.textContent = `L ${fmtDeg(b.leftKnee)} · R ${fmtDeg(b.rightKnee)}`;
    els.kneeBar.style.inlineSize = b.kneeFlexion != null ? `${clamp((b.kneeFlexion / 180) * 100, 0, 100)}%` : "0%";

    els.hipVal.textContent = fmtDeg(b.hipHinge);
    els.hipSides.textContent = `L ${fmtDeg(b.leftHip)} · R ${fmtDeg(b.rightHip)}`;
    els.hipBar.style.inlineSize = b.hipHinge != null ? `${clamp((b.hipHinge / 180) * 100, 0, 100)}%` : "0%";

    els.elbowVal.textContent = fmtDeg(b.elbowExtension);
    els.elbowSides.textContent = `L ${fmtDeg(b.leftElbow)} · R ${fmtDeg(b.rightElbow)}`;
    els.elbowBar.style.inlineSize = b.elbowExtension != null ? `${clamp((b.elbowExtension / 180) * 100, 0, 100)}%` : "0%";

    els.torsoVal.textContent = fmtDeg(b.torsoLean);
    els.torsoSides.textContent = b.torsoLean != null
      ? b.torsoLean > 18
        ? "Athletic drive lean"
        : "Upright trunk posture"
      : "Track shoulders & hips";
    els.torsoBar.style.inlineSize = b.torsoLean != null ? `${clamp((b.torsoLean / 60) * 100, 0, 100)}%` : "0%";

    els.symmetryDiffVal.textContent = b.symmetryDiffDeg != null ? `Δ ${b.symmetryDiffDeg.toFixed(1)}°` : "—";
    els.symmetryBadge.textContent = b.symmetryGrade || "—";
    if (b.symmetryGrade === "Balanced") els.symmetryBadge.dataset.grade = "balanced";
    else if (b.symmetryGrade === "Mild Drift") els.symmetryBadge.dataset.grade = "drift";
    else if (b.symmetryGrade === "Asymmetric") els.symmetryBadge.dataset.grade = "asymmetric";
    else els.symmetryBadge.removeAttribute("data-grade");

    els.coachingCue.textContent = b.cue || "";
    renderFlowReadout(active);
  }

  function renderFlowReadout(activeFrame) {
    els.flowVelocityList.replaceChildren();
    if (!activeFrame?.flowStats) {
      const p = document.createElement("p");
      p.className = "sc-card-meta";
      p.style.margin = "0";
      p.textContent = state.cameraActive
        ? "RAFT dense optical flow applies to multi-frame drill clips and uploaded videos."
        : "Pending Stage 2 RAFT — click Compute Flow to extract real px/frame velocity vectors.";
      els.flowVelocityList.appendChild(p);
      return;
    }
    const summaryRow = document.createElement("div");
    summaryRow.className = "sc-flow-row";
    const sLeft = document.createElement("strong");
    sLeft.textContent = `Frame Field (${activeFrame.flowMs ?? "—"} ms)`;
    const sRight = document.createElement("span");
    sRight.textContent = `mean ${activeFrame.flowStats.meanMag.toFixed(1)} · peak ${activeFrame.flowStats.maxMag.toFixed(1)} px/f`;
    summaryRow.append(sLeft, sRight);
    els.flowVelocityList.appendChild(summaryRow);

    for (const ath of activeFrame.athletes || []) {
      if (!ath.velocity) continue;
      const row = document.createElement("div");
      row.className = "sc-flow-row";
      const left = document.createElement("span");
      left.textContent = `Athlete #${ath.athleteId} (${ath.palette?.tag || "A" + ath.athleteId})`;
      const right = document.createElement("strong");
      right.textContent = `${ath.velocity.meanSpeedPx.toFixed(1)} px/f (peak ${ath.velocity.peakSpeedPx.toFixed(1)}) · ${Math.round(ath.velocity.headingDeg)}°`;
      row.append(left, right);
      els.flowVelocityList.appendChild(row);
    }
  }

  function paintStage() {
    if (state.cameraActive && els.liveVideo.readyState >= 2) {
      ctx.drawImage(els.liveVideo, 0, 0, STAGE_WIDTH, STAGE_HEIGHT);
      drawCoachOverlays(ctx, {
        athletes: state.cameraAthletes,
        focusedAthleteId: state.focusedAthleteId,
        flowArrows: [],
        showSkeletons: state.showSkeletons,
        showProtractor: state.showProtractor,
        showFlow: false,
        flowScale: state.flowScale,
        kptThreshold: state.kptThreshold,
      });
      els.stageFrameReadout.textContent = `Live Camera · ${STAGE_WIDTH}×${STAGE_HEIGHT}`;
      els.stagePoseReadout.textContent = `${state.cameraAthletes.length} athlete(s) · ${state.poseEngine === "movenet" ? "MoveNet" : "RTMO-s"}`;
      els.canvasFallbackDesc.textContent = `Live camera multi-athlete stage tracking ${state.cameraAthletes.length} athlete(s) locally on device.`;
      return;
    }

    const frame = state.frames[state.activeIndex];
    if (!frame) return;
    ctx.clearRect(0, 0, STAGE_WIDTH, STAGE_HEIGHT);
    ctx.drawImage(frame.canvas, 0, 0, STAGE_WIDTH, STAGE_HEIGHT);
    drawCoachOverlays(ctx, {
      athletes: frame.athletes || [],
      focusedAthleteId: state.focusedAthleteId,
      flowArrows: frame.flowArrows || [],
      showSkeletons: state.showSkeletons,
      showProtractor: state.showProtractor,
      showFlow: state.showFlow,
      flowScale: state.flowScale,
      kptThreshold: state.kptThreshold,
    });

    els.stageFrameReadout.textContent = `Frame ${state.activeIndex + 1} / ${state.frames.length} · ${STAGE_WIDTH}×${STAGE_HEIGHT}`;
    if (frame.poseDone) {
      const flowSuffix = frame.flowStats ? ` · RAFT ${frame.flowStats.maxMag.toFixed(1)} px/f` : "";
      els.stagePoseReadout.textContent = `${frame.athletes.length} athlete(s) · ${frame.poseMs} ms${flowSuffix}`;
    } else {
      els.stagePoseReadout.textContent = "Pending pose analysis";
    }

    const focus = (frame.athletes || []).find((a) => a.athleteId === state.focusedAthleteId) || frame.athletes?.[0];
    els.canvasFallbackDesc.textContent = focus
      ? `${state.drillName}, Frame ${state.activeIndex + 1} of ${state.frames.length}: ${frame.athletes.length} athlete(s) detected; Athlete #${focus.athleteId} knee ${focus.biomechanics.kneeFlexion ?? "—"} deg, hip ${focus.biomechanics.hipHinge ?? "—"} deg, symmetry ${focus.biomechanics.symmetryGrade}.`
      : `${state.drillName}, Frame ${state.activeIndex + 1} of ${state.frames.length}, awaiting on-device pose analysis.`;
  }

  function renderFilmstrip() {
    els.filmstrip.replaceChildren();
    for (let i = 0; i < state.frames.length; i++) {
      const f = state.frames[i];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sc-thumb-btn";
      btn.setAttribute("aria-pressed", i === state.activeIndex ? "true" : "false");
      btn.setAttribute("aria-label", `Select Frame ${i + 1} of ${state.frames.length}`);

      const tc = document.createElement("canvas");
      tc.className = "sc-thumb-canvas";
      tc.width = 160;
      tc.height = 100;
      const tctx = tc.getContext("2d");
      tctx.drawImage(f.canvas, 0, 0, 160, 100);

      const meta = document.createElement("span");
      meta.className = "sc-thumb-meta";
      const lbl = document.createElement("span");
      lbl.textContent = `F${i + 1}`;
      const badge = document.createElement("span");
      if (f.poseDone) {
        badge.className = "sc-thumb-badge";
        badge.textContent = `${f.athletes.length}A${f.flowStats ? "·V" : ""}`;
      } else {
        badge.textContent = "—";
      }
      meta.append(lbl, badge);
      btn.append(tc, meta);
      btn.addEventListener("click", () => {
        stopPlayback();
        selectFrame(i);
      });
      els.filmstrip.appendChild(btn);
    }

    els.frameScrubInput.min = "1";
    els.frameScrubInput.max = String(Math.max(1, state.frames.length));
    els.frameScrubInput.value = String(state.activeIndex + 1);
    els.frameScrubOut.textContent = `${state.activeIndex + 1} / ${state.frames.length}`;
  }

  function selectFrame(idx) {
    if (!state.frames.length) return;
    state.activeIndex = clamp(idx, 0, state.frames.length - 1);
    els.frameScrubInput.value = String(state.activeIndex + 1);
    els.frameScrubOut.textContent = `${state.activeIndex + 1} / ${state.frames.length}`;
    const thumbs = els.filmstrip.querySelectorAll("button.sc-thumb-btn");
    thumbs.forEach((b, i) => b.setAttribute("aria-pressed", i === state.activeIndex ? "true" : "false"));
    paintStage();
    renderProtractorInspector();
    updateButtons();
  }

  function stopPlayback() {
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
    state.playing = false;
    updateButtons();
  }

  function togglePlayback() {
    if (state.cameraActive || state.frames.length < 2) return;
    if (state.playing) {
      stopPlayback();
      return;
    }
    state.playing = true;
    updateButtons();
    state.playTimer = setInterval(() => {
      selectFrame((state.activeIndex + 1) % state.frames.length);
    }, Math.max(80, Math.round(1000 / state.fps)));
  }

  async function loadProceduralDrill(drillId) {
    stopCamera();
    stopPlayback();
    const preset = getDrillPreset(drillId);
    state.drillId = preset.id;
    state.drillName = preset.title;
    state.sourceKind = "procedural-drill";
    state.frames = [];
    state.activeIndex = 0;
    state.focusedAthleteId = 1;

    for (let i = 0; i < preset.frameCount; i++) {
      const c = createOffscreenCanvas(STAGE_WIDTH, STAGE_HEIGHT);
      renderDrillFrame(c.getContext("2d"), preset.id, i, preset.frameCount);
      state.frames.push({
        canvas: c,
        athletes: [],
        poseDone: false,
        poseMs: null,
        flowArrows: [],
        flowStats: null,
        flowMs: null,
      });
      await yieldToMain();
    }

    for (const btn of els.drillStrip.querySelectorAll("button[data-drill]")) {
      btn.setAttribute("aria-pressed", btn.dataset.drill === preset.id ? "true" : "false");
    }
    renderFilmstrip();
    paintStage();
    renderProtractorInspector();
    updateButtons();
    setStatus(
      `Loaded ${preset.title} (${preset.frameCount} faceless mannequin frames). Click ${els.analyzePrimaryBtn.textContent} to run live multi-athlete pose inference.`,
    );
  }

  async function ensureActivePoseModelReady() {
    const loader = state.poseEngine === "movenet" ? movenetLoader : rtmoLoader;
    if (!isActiveEngineReady() && loader && typeof loader.triggerPrimaryAction === "function") {
      setStatus(`Downloading ${getActiveEngineModelId()} on device…`);
      await loader.triggerPrimaryAction();
    }
    if (!isActiveEngineReady()) {
      await poseClient.load(state.poseEngine, (p) => {
        if (p?.progress != null) setProgress(p.progress, true);
      });
      if (state.poseEngine === "movenet") state.movenetReady = true;
      else state.rtmoReady = true;
    }
  }

  async function analyzeTimelineFrames() {
    if (state.busy || state.cameraActive || !state.frames.length) return;
    stopPlayback();
    state.busy = true;
    updateButtons();
    setProgress(4, true);

    try {
      await ensureActivePoseModelReady();
      let prevAthletes = null;
      let totalMs = 0;
      const engine = state.poseEngine;

      for (let i = 0; i < state.frames.length; i++) {
        const frame = state.frames[i];
        setStatus(`Running ${getActiveEngineModelId()} on Frame ${i + 1} / ${state.frames.length}…`);
        setProgress(((i + 0.3) / state.frames.length) * 100, true);
        const rgba = extractRgbaAtSize(frame.canvas, STAGE_WIDTH, STAGE_HEIGHT);
        const res = await poseClient.inferPose({
          engine,
          rgba,
          width: STAGE_WIDTH,
          height: STAGE_HEIGHT,
          boxThreshold: state.boxThreshold,
          kptThreshold: state.kptThreshold,
          previousAthletes: prevAthletes,
        });
        state.nanCount += res.nanCount || 0;
        frame.athletes = res.athletes || [];
        frame.poseDone = true;
        frame.poseMs = res.ms;
        if (frame.flowU && frame.flowV) {
          for (const ath of frame.athletes) {
            ath.velocity = sampleAthleteVelocityFromFlow(
              ath,
              frame.flowU,
              frame.flowV,
              RAFT_INPUT_W,
              RAFT_INPUT_H,
            );
          }
        }
        prevAthletes = frame.athletes;
        totalMs += res.ms || 0;
        if (engine === "movenet") state.lastMovenetMs = res.ms;
        else state.lastRtmoMs = res.ms;

        if (i === state.activeIndex) {
          paintStage();
          renderProtractorInspector();
        }
        await yieldToMain();
      }

      renderFilmstrip();
      paintStage();
      renderProtractorInspector();
      const activeCount = state.frames[state.activeIndex]?.athletes?.length ?? 0;
      setStatus(
        `Analyzed ${state.frames.length} frames with ${getActiveEngineModelId()} in ${totalMs} ms (${activeCount} athlete(s) on Frame ${state.activeIndex + 1}, ${state.nanCount} NaN).`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Pose analysis failed: ${err?.message || err}`, "err");
      }
    } finally {
      state.busy = false;
      setProgress(0, false);
      updateButtons();
    }
  }

  async function ensureRaftReady() {
    if (!state.raftReady && raftLoader && typeof raftLoader.triggerPrimaryAction === "function") {
      setStatus("Downloading Stage 2 RAFT Optical Flow (~64 MB) on device…");
      await raftLoader.triggerPrimaryAction();
    }
    if (!state.raftReady) {
      await raftClient.load((p) => {
        if (p?.progress != null) setProgress(p.progress, true);
      });
      state.raftReady = true;
    }
  }

  async function runRaftForPair(pairIndex) {
    const idx = clamp(pairIndex, 0, Math.max(0, state.frames.length - 2));
    const f1 = state.frames[idx];
    const f2 = state.frames[idx + 1];
    if (!f1 || !f2) return;

    const rgba1 = extractRgbaAtSize(f1.canvas, RAFT_INPUT_W, RAFT_INPUT_H);
    const rgba2 = extractRgbaAtSize(f2.canvas, RAFT_INPUT_W, RAFT_INPUT_H);
    const res = await raftClient.computeFlow(rgba1, rgba2);
    state.nanCount += countNonFinite(res.u) + countNonFinite(res.v);
    state.lastRaftMs = res.ms;

    f1.flowU = res.u;
    f1.flowV = res.v;
    f1.flowMs = res.ms;
    f1.flowStats = { meanMag: res.meanMag, maxMag: res.maxMag };
    f1.flowArrows = extractFlowArrowField(res.u, res.v, res.w, res.h, {
      stageW: STAGE_WIDTH,
      stageH: STAGE_HEIGHT,
      gridCols: 20,
      gridRows: 12,
      minMagPx: 1.2,
    });
    for (const ath of f1.athletes || []) {
      ath.velocity = sampleAthleteVelocityFromFlow(ath, res.u, res.v, res.w, res.h);
    }
    return res;
  }

  async function computeOpticalFlow(allPairs = false) {
    if (state.busy || state.cameraActive || state.frames.length < 2) return;
    stopPlayback();
    state.busy = true;
    updateButtons();
    setProgress(8, true);

    try {
      await ensureRaftReady();
      const pairs = allPairs
        ? Array.from({ length: state.frames.length - 1 }, (_, i) => i)
        : [Math.min(state.activeIndex, state.frames.length - 2)];

      for (let k = 0; k < pairs.length; k++) {
        const pi = pairs[k];
        setStatus(`Computing RAFT Optical Flow for Frame ${pi + 1} → Frame ${pi + 2}…`);
        setProgress(((k + 0.35) / pairs.length) * 100, true);
        await runRaftForPair(pi);
        if (pi === state.activeIndex || (!allPairs && pairs.length === 1)) {
          selectFrame(pi);
        }
        await yieldToMain();
      }
      renderFilmstrip();
      paintStage();
      renderProtractorInspector();
      const active = state.frames[state.activeIndex];
      setStatus(
        `RAFT Optical Flow complete (${pairs.length} pair(s), ${state.lastRaftMs} ms, peak ${active?.flowStats?.maxMag?.toFixed(1) ?? "—"} px/f, ${state.nanCount} NaN).`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`RAFT Optical Flow failed: ${err?.message || err}`, "err");
      }
    } finally {
      state.busy = false;
      setProgress(0, false);
      updateButtons();
    }
  }

  // ── User-Initiated Live Camera Coaching (Deterministic Cleanup) ─────────────

  function stopCamera() {
    state.cameraActive = false;
    state.cameraInFlight = false;
    if (state.cameraRaf) {
      cancelAnimationFrame(state.cameraRaf);
      state.cameraRaf = 0;
    }
    if (state.cameraStream) {
      for (const track of state.cameraStream.getTracks()) {
        try {
          track.stop();
        } catch { /* ignore */ }
      }
      state.cameraStream = null;
    }
    els.liveVideo.srcObject = null;
    updateButtons();
  }

  async function toggleCamera() {
    if (state.cameraActive) {
      stopCamera();
      paintStage();
      renderProtractorInspector();
      setStatus("Live camera stopped — all camera tracks released cleanly.");
      return;
    }
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      setStatus("Live camera is unavailable in this browser or context (requires HTTPS / camera=(self)).", "err");
      return;
    }
    stopPlayback();
    setStatus("Requesting camera permission for local-only live multi-athlete coaching (zero video leaves this device)…");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: STAGE_WIDTH }, height: { ideal: STAGE_HEIGHT }, facingMode: "environment" },
        audio: false,
      });
      state.cameraStream = stream;
      els.liveVideo.srcObject = stream;
      await els.liveVideo.play();
      state.cameraActive = true;
      state.cameraAthletes = [];
      updateButtons();

      // Switch to real-time 30fps MoveNet when ready, else load active engine
      if (!state.movenetReady && !state.rtmoReady) {
        state.poseEngine = "movenet";
        updateButtons();
        await ensureActivePoseModelReady();
      }
      setStatus(`Live camera active using ${getActiveEngineModelId()} — 100% local on device.`, "ok");

      const tick = () => {
        if (!state.cameraActive) return;
        paintStage();
        if (!state.cameraInFlight && isActiveEngineReady() && els.liveVideo.readyState >= 2) {
          state.cameraInFlight = true;
          const off = createOffscreenCanvas(STAGE_WIDTH, STAGE_HEIGHT);
          off.getContext("2d").drawImage(els.liveVideo, 0, 0, STAGE_WIDTH, STAGE_HEIGHT);
          const rgba = off.getContext("2d").getImageData(0, 0, STAGE_WIDTH, STAGE_HEIGHT).data;
          poseClient
            .inferPose({
              engine: state.poseEngine,
              rgba,
              width: STAGE_WIDTH,
              height: STAGE_HEIGHT,
              boxThreshold: state.boxThreshold,
              kptThreshold: state.kptThreshold,
              previousAthletes: state.cameraAthletes,
            })
            .then((res) => {
              if (!state.cameraActive) return;
              state.nanCount += res.nanCount || 0;
              state.cameraAthletes = res.athletes || [];
              if (state.poseEngine === "movenet") state.lastMovenetMs = res.ms;
              else state.lastRtmoMs = res.ms;
              renderProtractorInspector();
              updateDiagnostics();
            })
            .catch(() => {})
            .finally(() => {
              state.cameraInFlight = false;
            });
        }
        state.cameraRaf = requestAnimationFrame(tick);
      };
      state.cameraRaf = requestAnimationFrame(tick);
    } catch (err) {
      stopCamera();
      setStatus(`Camera permission denied or unavailable: ${err?.message || err}`, "err");
    }
  }

  // ── Local Photo / Burst / Video Upload & LaunchQueue ────────────────────────

  async function handleIncomingFiles(fileList) {
    const files = [...(fileList || [])];
    if (!files.length) return;
    stopCamera();
    stopPlayback();

    const oversized = files.find((f) => f.size > MAX_UPLOAD_BYTES);
    if (oversized) {
      setStatus(`File "${oversized.name}" exceeds the 120 MB local safety cap.`, "err");
      return;
    }

    const firstVideo = files.find((f) => f.type.startsWith("video/") || /\.(mp4|webm|mov|m4v)$/i.test(f.name));
    if (firstVideo) {
      const url = URL.createObjectURL(firstVideo);
      const vid = document.createElement("video");
      vid.muted = true;
      vid.playsInline = true;
      vid.src = url;
      try {
        await new Promise((resolve, reject) => {
          vid.onloadedmetadata = resolve;
          vid.onerror = () => reject(new Error("Could not decode uploaded video file"));
        });
        const dur = Number.isFinite(vid.duration) && vid.duration > 0 ? vid.duration : 1;
        const count = Math.min(DEFAULT_CLIP_FRAMES, Math.max(2, Math.round(dur * 2)));
        const extracted = [];
        for (let i = 0; i < count; i++) {
          const targetT = count > 1 ? (i / (count - 1)) * Math.max(0.05, dur - 0.05) : 0;
          vid.currentTime = targetT;
          await new Promise((resolve) => {
            vid.onseeked = resolve;
            setTimeout(resolve, 400);
          });
          const c = createOffscreenCanvas(STAGE_WIDTH, STAGE_HEIGHT);
          c.getContext("2d").drawImage(vid, 0, 0, STAGE_WIDTH, STAGE_HEIGHT);
          extracted.push({ canvas: c, athletes: [], poseDone: false, poseMs: null, flowArrows: [], flowStats: null, flowMs: null });
          await yieldToMain();
        }
        state.drillId = "uploaded-video";
        state.drillName = firstVideo.name;
        state.sourceKind = "uploaded-video";
        state.frames = extracted;
        state.activeIndex = 0;
        renderFilmstrip();
        paintStage();
        renderProtractorInspector();
        updateButtons();
        setStatus(`Extracted ${extracted.length} local frames from ${firstVideo.name}. Click Analyze to run pose & optical flow.`);
      } catch (err) {
        setStatus(`Video import failed: ${err?.message || err}`, "err");
      } finally {
        URL.revokeObjectURL(url);
      }
      return;
    }

    const imageFiles = files
      .filter((f) => f.type.startsWith("image/") || /\.(png|jpe?g|webp|avif|gif)$/i.test(f.name))
      .slice(0, MAX_TIMELINE_FRAMES);
    if (!imageFiles.length) {
      setStatus("Please choose an image (.png, .jpg, .webp) or video (.mp4, .webm, .mov) file.", "err");
      return;
    }

    const loaded = [];
    for (const file of imageFiles) {
      const url = URL.createObjectURL(file);
      try {
        const img = new Image();
        await new Promise((resolve, reject) => {
          img.onload = resolve;
          img.onerror = () => reject(new Error(`Could not decode ${file.name}`));
          img.src = url;
        });
        const c = createOffscreenCanvas(STAGE_WIDTH, STAGE_HEIGHT);
        const octx = c.getContext("2d");
        octx.fillStyle = "rgb(24, 24, 28)";
        octx.fillRect(0, 0, STAGE_WIDTH, STAGE_HEIGHT);
        const scale = Math.min(STAGE_WIDTH / img.naturalWidth, STAGE_HEIGHT / img.naturalHeight);
        const dw = Math.round(img.naturalWidth * scale);
        const dh = Math.round(img.naturalHeight * scale);
        octx.drawImage(img, Math.round((STAGE_WIDTH - dw) / 2), Math.round((STAGE_HEIGHT - dh) / 2), dw, dh);
        loaded.push({ canvas: c, athletes: [], poseDone: false, poseMs: null, flowArrows: [], flowStats: null, flowMs: null });
      } finally {
        URL.revokeObjectURL(url);
      }
      await yieldToMain();
    }

    state.drillId = "uploaded-images";
    state.drillName = imageFiles.length === 1 ? imageFiles[0].name : `${imageFiles.length}-Frame Burst`;
    state.sourceKind = "uploaded-image";
    state.frames = loaded;
    state.activeIndex = 0;
    for (const btn of els.drillStrip.querySelectorAll("button[data-drill]")) {
      btn.setAttribute("aria-pressed", "false");
    }
    renderFilmstrip();
    paintStage();
    renderProtractorInspector();
    updateButtons();
    setStatus(`Loaded ${loaded.length} local image frame(s). Click Analyze to run multi-athlete pose detection.`);
  }

  // ── Exports & Declarative <dialog closedby="any"> ───────────────────────────

  function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function buildCurrentJson() {
    return buildBiomechanicsJson({
      drillId: state.drillId,
      drillName: state.drillName,
      sourceKind: state.sourceKind,
      poseEngine: getActiveEngineModelId(),
      width: STAGE_WIDTH,
      height: STAGE_HEIGHT,
      frames: state.frames,
      nanCount: state.nanCount,
    });
  }

  function exportAnnotatedPng() {
    paintStage();
    els.stageCanvas.toBlob((blob) => {
      if (!blob) {
        setStatus("Could not encode annotated PNG from canvas.", "err");
        return;
      }
      triggerBlobDownload(blob, `sports-coach-${state.drillId}-f${state.activeIndex + 1}.png`);
      setStatus(`Exported annotated PNG for Frame ${state.activeIndex + 1}.`, "ok");
    }, "image/png");
  }

  function exportBiomechanicsCsv() {
    const csv = buildBiomechanicsCsv({
      drillName: state.drillName,
      poseEngine: getActiveEngineModelId(),
      frames: state.frames,
    });
    triggerBlobDownload(new Blob([csv], { type: "text/csv;charset=utf-8" }), `sports-coach-${state.drillId}.csv`);
    setStatus("Exported OWASP formula-safe biomechanics CSV.", "ok");
  }

  function exportBiomechanicsJson() {
    const json = buildCurrentJson();
    triggerBlobDownload(
      new Blob([json], { type: "application/json;charset=utf-8" }),
      `sports-coach-${state.drillId}.json`,
    );
    setStatus("Exported structured biomechanics & RAFT telemetry JSON.", "ok");
  }

  function populateExportDialog() {
    paintStage();
    els.exportDialogPreview.src = els.stageCanvas.toDataURL("image/png");
    const active = state.frames[state.activeIndex];
    const athletes = active?.athletes || [];
    els.exportDialogSub.textContent = `${state.drillName} · Frame ${state.activeIndex + 1}/${state.frames.length} · ${athletes.length} athlete(s) · ${getActiveEngineModelId()}`;

    els.exportDialogTableBody.replaceChildren();
    if (!athletes.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.textContent = "Run Pose Analysis to populate live athlete joint angles before exporting CSV/JSON.";
      tr.appendChild(td);
      els.exportDialogTableBody.appendChild(tr);
      return;
    }

    const fmt = (v, unit = "°") => (v != null ? `${v.toFixed(1)}${unit}` : "—");
    for (const ath of athletes) {
      const b = ath.biomechanics || {};
      const tr = document.createElement("tr");
      const cells = [
        `Athlete #${ath.athleteId}`,
        `${Math.round(ath.score * 100)}%`,
        fmt(b.kneeFlexion),
        fmt(b.hipHinge),
        fmt(b.elbowExtension),
        b.symmetryDiffDeg != null ? `Δ ${b.symmetryDiffDeg.toFixed(1)}° (${b.symmetryGrade})` : "—",
        ath.velocity ? `${ath.velocity.meanSpeedPx.toFixed(1)} px/f` : "Pending RAFT",
      ];
      for (const text of cells) {
        const td = document.createElement("td");
        td.textContent = text;
        tr.appendChild(td);
      }
      els.exportDialogTableBody.appendChild(tr);
    }
  }

  // ── Wire Static Controls & Interactions ─────────────────────────────────────

  for (const preset of DRILL_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sc-drill-btn";
    btn.dataset.drill = preset.id;
    btn.setAttribute("aria-pressed", preset.id === state.drillId ? "true" : "false");
    const strong = document.createElement("strong");
    strong.textContent = preset.title;
    const sub = document.createElement("span");
    sub.textContent = preset.subtitle;
    btn.append(strong, sub);
    btn.addEventListener("click", () => void loadProceduralDrill(preset.id));
    els.drillStrip.appendChild(btn);
  }

  els.analyzePrimaryBtn.addEventListener("click", () => void analyzeTimelineFrames());
  els.cameraBtn.addEventListener("click", () => void toggleCamera());
  els.runFlowPairBtn.addEventListener("click", () => void computeOpticalFlow(false));
  els.runFlowAllBtn.addEventListener("click", () => void computeOpticalFlow(true));

  els.engineGroup.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-engine]");
    if (!btn || state.busy) return;
    state.poseEngine = btn.dataset.engine === "movenet" ? "movenet" : "rtmo";
    state.boxThreshold = state.poseEngine === "movenet" ? 0.22 : 0.3;
    els.confThresholdInput.value = String(Math.round(state.boxThreshold * 100));
    els.confThresholdOut.textContent = `${Math.round(state.boxThreshold * 100)}%`;
    updateButtons();
    setStatus(`Active pose engine set to ${getActiveEngineModelId()}.`);
  });

  els.toggleSkeletonsBtn.addEventListener("click", () => {
    state.showSkeletons = !state.showSkeletons;
    updateButtons();
    paintStage();
  });
  els.toggleProtractorBtn.addEventListener("click", () => {
    state.showProtractor = !state.showProtractor;
    updateButtons();
    paintStage();
  });
  els.toggleFlowBtn.addEventListener("click", () => {
    state.showFlow = !state.showFlow;
    updateButtons();
    paintStage();
  });

  els.prevFrameBtn.addEventListener("click", () => {
    stopPlayback();
    selectFrame(state.activeIndex - 1);
  });
  els.nextFrameBtn.addEventListener("click", () => {
    stopPlayback();
    selectFrame(state.activeIndex + 1);
  });
  els.playToggleBtn.addEventListener("click", togglePlayback);
  els.fpsSelect.addEventListener("change", () => {
    state.fps = Number(els.fpsSelect.value) || 4;
    if (state.playing) {
      stopPlayback();
      togglePlayback();
    }
  });
  els.frameScrubInput.addEventListener("input", () => {
    stopPlayback();
    selectFrame((Number(els.frameScrubInput.value) || 1) - 1);
  });

  els.confThresholdInput.addEventListener("input", () => {
    const pct = Number(els.confThresholdInput.value) || 30;
    state.boxThreshold = pct / 100;
    els.confThresholdOut.textContent = `${pct}%`;
  });

  els.flowScaleInput.addEventListener("input", () => {
    state.flowScale = (Number(els.flowScaleInput.value) || 14) / 10;
    els.flowScaleOut.textContent = `${state.flowScale.toFixed(1)}×`;
    paintStage();
  });

  // Direct canvas pointer selection of an athlete + keyboard navigation
  els.stageCanvas.addEventListener("click", (ev) => {
    const rect = els.stageCanvas.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * STAGE_WIDTH;
    const y = ((ev.clientY - rect.top) / rect.height) * STAGE_HEIGHT;
    const athletes = state.cameraActive
      ? state.cameraAthletes
      : state.frames[state.activeIndex]?.athletes || [];
    if (!athletes.length) return;
    let best = null;
    let bestDist = Infinity;
    for (const ath of athletes) {
      const [x1, y1, x2, y2] = ath.bbox;
      const inside = x >= x1 && x <= x2 && y >= y1 && y <= y2;
      const dist = Math.hypot(x - ath.centroid[0], y - ath.centroid[1]) - (inside ? 1000 : 0);
      if (dist < bestDist) {
        bestDist = dist;
        best = ath;
      }
    }
    if (best) {
      state.focusedAthleteId = best.athleteId;
      paintStage();
      renderProtractorInspector();
    }
  });

  els.stageCanvas.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      stopPlayback();
      selectFrame(state.activeIndex - 1);
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      stopPlayback();
      selectFrame(state.activeIndex + 1);
    } else if (ev.key === " ") {
      ev.preventDefault();
      togglePlayback();
    } else if (/^[1-6]$/.test(ev.key)) {
      const targetId = Number(ev.key);
      const athletes = state.frames[state.activeIndex]?.athletes || [];
      if (athletes.some((a) => a.athleteId === targetId)) {
        state.focusedAthleteId = targetId;
        paintStage();
        renderProtractorInspector();
      }
    }
  });

  // Export actions + declarative <dialog closedby="any"> progressive fallback
  els.quickPngBtn.addEventListener("click", exportAnnotatedPng);
  els.quickCsvBtn.addEventListener("click", exportBiomechanicsCsv);
  els.quickJsonBtn.addEventListener("click", exportBiomechanicsJson);
  els.exportDialogPngBtn.addEventListener("click", exportAnnotatedPng);
  els.exportDialogCsvBtn.addEventListener("click", exportBiomechanicsCsv);
  els.exportDialogJsonBtn.addEventListener("click", exportBiomechanicsJson);

  els.openExportDialogBtn.addEventListener("click", () => {
    populateExportDialog();
    if (!("commandForElement" in HTMLButtonElement.prototype) && !els.exportDialog.open) {
      els.exportDialog.showModal?.();
    }
  });
  els.exportDialogCloseBtn.addEventListener("click", () => {
    if (!("commandForElement" in HTMLButtonElement.prototype) && els.exportDialog.open) {
      els.exportDialog.close();
    }
  });
  els.exportDialogDoneBtn.addEventListener("click", () => {
    if (!("commandForElement" in HTMLButtonElement.prototype) && els.exportDialog.open) {
      els.exportDialog.close();
    }
  });
  els.exportDialog.addEventListener("click", (ev) => {
    if (ev.target === els.exportDialog && els.exportDialog.open) els.exportDialog.close();
  });

  // File input, drag-drop, clipboard paste & PWA launchQueue
  els.mediaFileInput.addEventListener("change", () => {
    if (els.mediaFileInput.files?.length) {
      void handleIncomingFiles(els.mediaFileInput.files);
      els.mediaFileInput.value = "";
    }
  });
  els.workspace.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    els.workspace.dataset.dropHover = "true";
  });
  els.workspace.addEventListener("dragleave", (ev) => {
    if (!els.workspace.contains(ev.relatedTarget)) delete els.workspace.dataset.dropHover;
  });
  els.workspace.addEventListener("drop", (ev) => {
    ev.preventDefault();
    delete els.workspace.dataset.dropHover;
    if (ev.dataTransfer?.files?.length) void handleIncomingFiles(ev.dataTransfer.files);
  });
  window.addEventListener("paste", (ev) => {
    const files = ev.clipboardData?.files;
    if (files && files.length > 0) void handleIncomingFiles(files);
  });
  if (globalThis.launchQueue && typeof globalThis.launchQueue.setConsumer === "function") {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      if (!launchParams?.files?.length) return;
      const resolved = [];
      for (const handle of launchParams.files) {
        try {
          resolved.push(await handle.getFile());
        } catch { /* ignore unreadable handle */ }
      }
      if (resolved.length > 0) void handleIncomingFiles(resolved);
    });
  }

  // ── Shared Model Loaders (Literal Quoted modelIds + Tucked Model Pack) ────

  rtmoLoader = createModelLoader({
    mount: els.loaderRtmo,
    group: false,
    model: {
      modelId: "Xenova/RTMO-s",
      runtime: "onnxruntime-web",
      dtype: RTMO_DTYPE,
      sizeMB: RTMO_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => poseClient.load("rtmo", onProgress),
    onReady: () => {
      state.rtmoReady = true;
      updateButtons();
      setStatus("Stage 1A Xenova/RTMO-s (19.9 MB fp16) ready on CPU WASM. Click Analyze to track all athletes.");
    },
    dispose: async () => poseClient.disposeEngine("rtmo"),
    onDispose: () => {
      state.rtmoReady = false;
      updateButtons();
    },
  });

  movenetLoader = createModelLoader({
    mount: els.loaderMovenet,
    group: false,
    model: {
      modelId: "Xenova/movenet-multipose-lightning",
      runtime: "onnxruntime-web",
      dtype: MOVENET_DTYPE,
      sizeMB: MOVENET_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => poseClient.load("movenet", onProgress),
    onReady: () => {
      state.movenetReady = true;
      updateButtons();
      setStatus("Stage 1B MoveNet MultiPose Lightning (19.0 MB fp32) ready — ~35 ms real-time CPU WASM.");
    },
    dispose: async () => poseClient.disposeEngine("movenet"),
    onDispose: () => {
      state.movenetReady = false;
      updateButtons();
    },
  });

  raftLoader = createModelLoader({
    mount: els.loaderRaft,
    group: false,
    model: {
      modelId: "opencv/optical_flow_estimation_raft",
      runtime: "onnxruntime-web",
      dtype: RAFT_DTYPE,
      sizeMB: RAFT_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => raftClient.load(onProgress),
    onReady: () => {
      state.raftReady = true;
      updateButtons();
      setStatus("Stage 2 RAFT Optical Flow (64.0 MB fp32) ready — click Compute Flow to overlay velocity trails.");
    },
    dispose: async () => raftClient.dispose("RAFT optical flow released from memory"),
    onDispose: () => {
      state.raftReady = false;
      updateButtons();
    },
  });

  if (typeof createModelPack === "function" && els.modelPackMount) {
    createModelPack({
      mount: els.modelPackMount,
      loaders: [rtmoLoader, movenetLoader, raftLoader],
      tuckIndividual: true,
      concurrency: 1,
      title: "Sports Form Coach Pipeline (RTMO-s + MoveNet MultiPose + RAFT Flow)",
      description:
        "All three ONNX models run universally in CPU WebAssembly via ONNX Runtime Web 1.21.0 (102.9 MB combined; 19.9 MB RTMO-s precision pose, 19.0 MB MoveNet 30 fps real-time pose, 64.0 MB RAFT dense velocity vectors).",
    });
  }

  const webMcp = registerSportsCoachWebMcpTools({
    getState: () => state,
    selectDrillAndFrame: async ({ drillId, frameIndex }) => {
      if (drillId && drillId !== state.drillId) await loadProceduralDrill(drillId);
      if (Number.isInteger(frameIndex)) selectFrame(frameIndex - 1);
      return {
        ok: true,
        drillId: state.drillId,
        frameIndex: state.activeIndex + 1,
        frameCount: state.frames.length,
      };
    },
    exportJson: () => buildCurrentJson(),
  });

  window.addEventListener("pagehide", () => {
    stopCamera();
    stopPlayback();
    webMcp.cleanup();
    poseClient.disposeAll();
    raftClient.dispose();
  });

  els.hwDiagBanner.textContent =
    "CPU WASM Universal (ONNX Runtime Web 1.21.0) · Zero WebGPU required · Zero identifiable people in starter drills · 0 bytes uploaded";
  await loadProceduralDrill(DRILL_PRESETS[0].id);
  updateButtons();
}
