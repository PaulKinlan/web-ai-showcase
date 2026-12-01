// Comprehensive Node 22 unit, biomechanics, optical-flow, worker-lifecycle, WebMCP,
// vm.Script-balanced show-code, critique, thumbnail, and wiring contract tests for
// /showcases/sports-coach/ (Wave 29 Signature Showcase #49: Multi-Athlete Sports & Form Analyzer).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  ATHLETE_PALETTE,
  buildBiomechanicsCsv,
  buildBiomechanicsJson,
  COCO_KEYPOINT_NAMES,
  COCO_SKELETON_EDGES,
  computeAthleteBiomechanics,
  computeJointAngleDeg,
  computeTorsoLeanDeg,
  countNonFinite,
  DRILL_PRESETS,
  extractFlowArrowField,
  getDrillPreset,
  MOVENET_DTYPE,
  MOVENET_MODEL_ID,
  MOVENET_SIZE_MB,
  ORT_VERSION,
  RAFT_DTYPE,
  RAFT_INPUT_H,
  RAFT_INPUT_W,
  RAFT_MODEL_ID,
  RAFT_SIZE_MB,
  RTMO_DTYPE,
  RTMO_MODEL_ID,
  RTMO_SIZE_MB,
  sampleAthleteVelocityFromFlow,
  sanitizeCsvCell,
  sanitizeFormulaText,
  sortAndAssignAthletes,
  STAGE_HEIGHT,
  STAGE_WIDTH,
} from "../showcases/sports-coach/coach-core.mjs";
import {
  isDisposedError,
  PoseWorkerClient,
  RaftWorkerClient,
  registerSportsCoachWebMcpTools,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/sports-coach/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/sports-coach");
const read = (rel) => readFileSync(join(ROOT, rel), "utf8");

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg) {
      posted.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(data) {
      for (const fn of [...(listeners.get("message") || [])]) fn({ data });
    },
  };
}

function makeSkeleton({
  cx = 200,
  lKneeBend = 0,
  rKneeBend = 0,
  lElbowBend = 0,
  rElbowBend = 0,
} = {}) {
  const kp = new Array(17).fill(null).map((_, idx) => ({ index: idx, x: cx, y: 100, score: 0.9 }));
  // Shoulders
  kp[5] = { index: 5, x: cx - 20, y: 120, score: 0.95 };
  kp[6] = { index: 6, x: cx + 20, y: 120, score: 0.95 };
  // Elbows & wrists
  kp[7] = { index: 7, x: cx - 35, y: 160, score: 0.92 };
  kp[9] = { index: 9, x: cx - 35 - lElbowBend, y: 200 - lElbowBend * 0.5, score: 0.9 };
  kp[8] = { index: 8, x: cx + 35, y: 160, score: 0.92 };
  kp[10] = { index: 10, x: cx + 35 + rElbowBend, y: 200 - rElbowBend * 0.5, score: 0.9 };
  // Hips, knees, ankles
  kp[11] = { index: 11, x: cx - 15, y: 200, score: 0.95 };
  kp[12] = { index: 12, x: cx + 15, y: 200, score: 0.95 };
  kp[13] = { index: 13, x: cx - 15 - lKneeBend, y: 260, score: 0.94 };
  kp[14] = { index: 14, x: cx + 15 + rKneeBend, y: 260, score: 0.94 };
  kp[15] = { index: 15, x: cx - 15, y: 320, score: 0.93 };
  kp[16] = { index: 16, x: cx + 15, y: 320, score: 0.93 };
  return kp;
}

// ── 1. Grounded Model Budgets & Zero-Person Starter Drills ───────────────────

test("grounded model budgets, COCO-17 schema, and zero-person faceless mannequin drill presets", () => {
  assert.equal(RTMO_MODEL_ID, "Xenova/RTMO-s");
  assert.equal(RTMO_DTYPE, "fp16");
  assert.equal(RTMO_SIZE_MB, 19.9);
  assert.equal(MOVENET_MODEL_ID, "Xenova/movenet-multipose-lightning");
  assert.equal(MOVENET_DTYPE, "fp32");
  assert.equal(MOVENET_SIZE_MB, 19.0);
  assert.equal(RAFT_MODEL_ID, "opencv/optical_flow_estimation_raft");
  assert.equal(RAFT_DTYPE, "fp32");
  assert.equal(RAFT_SIZE_MB, 64.0);
  assert.equal(ORT_VERSION, "1.21.0");
  assert.equal(COCO_KEYPOINT_NAMES.length, 17);
  assert.equal(COCO_SKELETON_EDGES.length, 12);
  assert.ok(ATHLETE_PALETTE.length >= 6);

  assert.equal(DRILL_PRESETS.length, 3);
  for (const preset of DRILL_PRESETS) {
    assert.equal(preset.depictsPeople, false, `${preset.id} must be faceless mannequin zero-person`);
    assert.ok(preset.expectedAthletes >= 2, `${preset.id} must feature multiple athletes`);
    assert.equal(preset.frameCount, 6);
  }
  assert.equal(getDrillPreset("unknown").id, "relay-pass");
  assert.equal(countNonFinite([1, 2, NaN, Infinity, -Infinity, 0]), 3);
});

// ── 2. Biomechanical Joint-Angle Protractor & Symmetry Math ──────────────────

test("joint angle protractor, torso lean, bilateral symmetry grading, and multi-athlete ID continuity", () => {
  // Exact geometric angles: 90 deg, 180 deg, low-confidence null, NaN-safe null
  assert.equal(
    computeJointAngleDeg({ x: 0, y: 0, score: 0.9 }, { x: 0, y: 10, score: 0.9 }, { x: 10, y: 10, score: 0.9 }),
    90,
  );
  assert.equal(
    computeJointAngleDeg({ x: 0, y: 0, score: 0.9 }, { x: 0, y: 10, score: 0.9 }, { x: 0, y: 20, score: 0.9 }),
    180,
  );
  assert.equal(
    computeJointAngleDeg({ x: 0, y: 0, score: 0.1 }, { x: 0, y: 10, score: 0.9 }, { x: 10, y: 10, score: 0.9 }, 0.2),
    null,
  );
  assert.equal(
    computeJointAngleDeg({ x: NaN, y: 0, score: 0.9 }, { x: 0, y: 10, score: 0.9 }, { x: 10, y: 10, score: 0.9 }),
    null,
  );

  // Balanced symmetric athlete
  const balancedKp = makeSkeleton({ cx: 180, lKneeBend: 18, rKneeBend: 18, lElbowBend: 10, rElbowBend: 10 });
  const bal = computeAthleteBiomechanics(balancedKp, 0.2);
  assert.equal(bal.symmetryGrade, "Balanced");
  assert.ok(bal.symmetryDiffDeg <= 1);
  assert.equal(computeTorsoLeanDeg(balancedKp, 0.2), 0);

  // Asymmetric athlete (right knee deeply bent vs straight left knee)
  const asymKp = makeSkeleton({ cx: 440, lKneeBend: 0, rKneeBend: 55, lElbowBend: 0, rElbowBend: 45 });
  const asym = computeAthleteBiomechanics(asymKp, 0.2);
  assert.equal(asym.symmetryGrade, "Asymmetric");
  assert.ok(asym.symmetryDiffDeg > 16);

  // Left-to-right assignment + cross-frame nearest-centroid ID tracking
  const frame1 = sortAndAssignAthletes([
    { score: 0.88, bbox: [390, 90, 490, 330], keypoints: asymKp },
    { score: 0.92, bbox: [130, 90, 230, 330], keypoints: balancedKp },
    { score: 0.12, bbox: [10, 10, 40, 40], keypoints: balancedKp }, // below threshold
  ]);
  assert.equal(frame1.length, 2);
  assert.equal(frame1[0].athleteId, 1);
  assert.equal(frame1[1].athleteId, 2);
  assert.ok(frame1[0].centroid[0] < frame1[1].centroid[0]);

  // Frame 2 shifted slightly right: IDs remain locked to the same athletes
  const shifted1 = makeSkeleton({ cx: 196, lKneeBend: 18, rKneeBend: 18 });
  const shifted2 = makeSkeleton({ cx: 456, lKneeBend: 0, rKneeBend: 55 });
  const frame2 = sortAndAssignAthletes(
    [
      { score: 0.85, bbox: [406, 90, 506, 330], keypoints: shifted2 },
      { score: 0.91, bbox: [146, 90, 246, 330], keypoints: shifted1 },
    ],
    { previousAthletes: frame1 },
  );
  assert.equal(frame2[0].athleteId, 1);
  assert.equal(frame2[1].athleteId, 2);
});

// ── 3. RAFT Optical Flow Velocity Sampling & Flow Arrow Field ────────────────

test("RAFT optical flow velocity sampler recovers exact scaled px/frame speed and rejects NaNs", () => {
  const N = RAFT_INPUT_W * RAFT_INPUT_H;
  const u = new Float32Array(N);
  const v = new Float32Array(N);
  // Apply uniform rightward 12 px and upward -3 px shift in 480x360 flow space
  u.fill(12);
  v.fill(-3);
  u[0] = NaN; // ensure sampler skips non-finite cells safely

  const athlete = { athleteId: 1, bbox: [120, 80, 240, 320] };
  const vel = sampleAthleteVelocityFromFlow(athlete, u, v, RAFT_INPUT_W, RAFT_INPUT_H, STAGE_WIDTH, STAGE_HEIGHT);
  // 12 * (640/480) = 16.0 px/f; -3 * (400/360) = -3.33 px/f
  assert.ok(Math.abs(vel.meanVx - 16) < 0.05);
  assert.ok(Math.abs(vel.meanVy - (-3.33)) < 0.05);
  assert.ok(vel.meanSpeedPx > 16 && vel.peakSpeedPx >= vel.meanSpeedPx);
  assert.ok(vel.samples > 100);

  const arrows = extractFlowArrowField(u, v, RAFT_INPUT_W, RAFT_INPUT_H, {
    gridCols: 10,
    gridRows: 6,
    minMagPx: 1.0,
  });
  assert.equal(arrows.length, 60);
  assert.ok(arrows.every((a) => Number.isFinite(a.vx) && Number.isFinite(a.vy) && a.mag > 16));
});

// ── 4. OWASP Formula-Neutralized CSV & Structured Telemetry JSON ─────────────

test("OWASP formula-injection neutralization in CSV and structured biomechanics JSON report", () => {
  assert.equal(sanitizeFormulaText('=HYPERLINK("http://evil")'), '\'=HYPERLINK("http://evil")');
  assert.equal(sanitizeFormulaText("+CMD|' /C calc'!A0"), "'+CMD|' /C calc'!A0");
  assert.equal(sanitizeFormulaText("-2+3"), "'-2+3");
  assert.equal(sanitizeFormulaText("@SUM(A1:A9)"), "'@SUM(A1:A9)");
  assert.equal(sanitizeFormulaText("Relay\u0000\nPass"), "Relay Pass");
  assert.equal(sanitizeCsvCell("A, B"), '"A, B"');

  const kp = makeSkeleton({ cx: 200, lKneeBend: 16, rKneeBend: 18 });
  const athletes = sortAndAssignAthletes([{ score: 0.93, bbox: [150, 90, 250, 330], keypoints: kp }]);
  athletes[0].velocity = { meanVx: 15.2, meanVy: 0.4, meanSpeedPx: 15.2, peakSpeedPx: 22.1, headingDeg: 1.5 };

  const csv = buildBiomechanicsCsv({
    drillName: "=MaliciousDrill",
    poseEngine: RTMO_MODEL_ID,
    frames: [{ athletes, poseMs: 520, flowMs: 5100, flowStats: { meanMag: 9.6, maxMag: 22.7 } }],
  });
  const lines = csv.trim().split("\n");
  assert.equal(lines.length, 2);
  assert.ok(lines[0].startsWith("drill,frame_index,athlete_id,pose_engine,confidence,knee_left_deg"));
  assert.ok(lines[1].startsWith("'=MaliciousDrill,1,1,Xenova/RTMO-s,0.93"));

  const report = JSON.parse(
    buildBiomechanicsJson({
      drillId: "relay-pass",
      drillName: "+EvilHeader",
      sourceKind: "procedural-drill",
      poseEngine: RTMO_MODEL_ID,
      frames: [{ athletes, poseMs: 520, flowMs: 5100, flowStats: { meanMag: 9.6, maxMag: 22.7 } }],
      nanCount: 0,
    }),
  );
  assert.equal(report.schema, "webai.sports-coach-report.v1");
  assert.equal(report.clip.name, "'+EvilHeader");
  assert.equal(report.models.stage1PosePrimary.id, RTMO_MODEL_ID);
  assert.equal(report.models.stage1PoseRealtime.id, MOVENET_MODEL_ID);
  assert.equal(report.models.stage2OpticalFlow.id, RAFT_MODEL_ID);
  assert.equal(report.integrity.nanCount, 0);
  assert.equal(report.integrity.depictsIdentifiablePerson, false);
});

// ── 5. Lifecycle-Safe Pose & RAFT Worker Clients + WebMCP Registration ───────

test("PoseWorkerClient & RaftWorkerClient FIFO queues, dispose rejection, and WebMCP registration", async () => {
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.pose)), "showcases/sports-coach/worker.js exists");
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.raft)), "../../models/raft-optical-flow/worker.js exists");

  const fakePose = createFakeWorker();
  const poseClient = new PoseWorkerClient({ workerFactory: () => fakePose });
  const lp1 = poseClient.load("rtmo");
  const lp2 = poseClient.load("rtmo");
  assert.equal(fakePose.posted.length, 1, "concurrent engine loads coalesce");
  fakePose.emit({ type: "ready", id: fakePose.posted[0].id, engine: "rtmo", device: "wasm" });
  await Promise.all([lp1, lp2]);
  assert.equal(poseClient.readyByEngine.rtmo, true);

  const r1 = poseClient.inferPose({ engine: "rtmo", rgba: new Uint8ClampedArray(16), width: 2, height: 2 });
  const r2 = poseClient.inferPose({ engine: "rtmo", rgba: new Uint8ClampedArray(16), width: 2, height: 2 });
  assert.equal(fakePose.posted.length, 2, "second pose request stays queued");
  fakePose.emit({ type: "pose", id: fakePose.posted[1].id, athletes: [], ms: 42, nanCount: 0 });
  assert.equal((await r1).ms, 42);
  poseClient.disposeAll("released");
  await assert.rejects(r2, (err) => isDisposedError(err));
  assert.equal(fakePose.terminated, true);

  const fakeRaft = createFakeWorker();
  const raftClient = new RaftWorkerClient({ workerFactory: () => fakeRaft });
  const rl = raftClient.load();
  fakeRaft.emit({ type: "ready", device: "wasm" });
  await rl;
  const fReq = raftClient.computeFlow(new Uint8ClampedArray(16), new Uint8ClampedArray(16));
  fakeRaft.emit({ type: "flow", id: fakeRaft.posted[1].id, w: 480, h: 360, u: new Float32Array(1), v: new Float32Array(1), maxMag: 12, meanMag: 5, ms: 4500 });
  assert.equal((await fReq).ms, 4500);
  raftClient.dispose();
  assert.equal(fakeRaft.terminated, true);

  await yieldToMain();

  const tools = new Map();
  let aborted = false;
  const reg = registerSportsCoachWebMcpTools(
    {
      getState: () => ({
        drillId: "relay-pass",
        drillName: "Relay Baton Pass",
        frames: [{ athletes: [{ athleteId: 1 }], flowArrows: [{ x: 1 }] }],
        activeIndex: 0,
        poseEngine: "rtmo",
        rtmoReady: true,
        movenetReady: false,
        raftReady: true,
        focusedAthleteId: 1,
        nanCount: 0,
      }),
      selectDrillAndFrame: async (args) => ({ ok: true, ...args }),
      exportJson: () => '{"schema":"webai.sports-coach-report.v1"}',
    },
    {
      registerTool(def, { signal }) {
        tools.set(def.name, def);
        signal.addEventListener("abort", () => { aborted = true; });
      },
    },
  );
  assert.deepEqual(reg.registered, [
    "inspect_sports_coach_telemetry",
    "select_sports_coach_drill_and_frame",
    "export_sports_coach_biomechanics_json",
  ]);
  const info = await tools.get("inspect_sports_coach_telemetry").execute();
  assert.equal(info.athleteCount, 1);
  assert.equal(info.flowComputed, true);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, vm.Script Show-Code, Thumbnail, Critique & Wiring

test("showcases/sports-coach static invariants, vm.Script show-code bounds, thumbnail, critique, and wiring report", () => {
  const html = read("showcases/sports-coach/index.html");
  const css = read("showcases/sports-coach/styles.css");
  const appJs = read("showcases/sports-coach/app.js");
  const coreJs = read("showcases/sports-coach/coach-core.mjs");
  const workerJs = read("showcases/sports-coach/worker.js");
  const manifest = read("showcases/sports-coach/manifest.webmanifest");
  const iconSvg = read("showcases/sports-coach/icon.svg");
  const wiringRaw = read("reports/w29-coach-wiring.json");
  const critiqueRaw = read("showcases/sports-coach/_questions.json");

  // App-first section ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Required platform wiring & controls
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/sports-coach\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/coach\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);
  assert.match(appJs, /\.\.\/\.\.\/models\/raft-optical-flow\/worker\.js/);

  // Only allowlisted onnxruntime-web@1.21.0 in worker.js; zero CDN URLs in app.js/coach-core.mjs
  assert.match(workerJs, /const ORT_URL = "https:\/\/cdn\.jsdelivr\.net\/npm\/onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs";/);
  for (const [name, src] of [["app.js", appJs], ["coach-core.mjs", coreJs]]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not hardcode CDN URLs`);
  }

  // Literal quoted modelIds & from_pretrained calls (NON_LITERAL_STAGE_PATTERNS)
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [["app.js", appJs], ["worker.js", workerJs], ["coach-core.mjs", coreJs]]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML, zero raw hex literals across showcase files, zero @version: prose punctuation
  const allFiles = [
    ["index.html", html],
    ["styles.css", css],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["coach-core.mjs", coreJs],
    ["worker.js", workerJs],
    ["_questions.json", critiqueRaw],
    ["w29-coach-wiring.json", wiringRaw],
  ];
  for (const [name, src] of allFiles) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+[:.,)]/, `${name} must not contain prose @version punctuation`);
    if (name !== "w29-coach-wiring.json") {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
    }
  }

  // CSS design-system invariants
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pills");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
  assert.match(css, /input\[type="range"\][\s\S]*min-block-size:\s*44px/);

  // Valid PWA manifest + local SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Sports Coach");
  assert.ok(parsedManifest.file_handlers[0].accept["image/*"]);
  assert.ok(parsedManifest.file_handlers[0].accept["video/*"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file, starts on a declaration, ends on }, and parses via vm.Script
  const panels = [
    ...html.matchAll(/<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(panels.length >= 6, `expected >= 6 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const fileLines = readFileSync(abs, "utf8").split("\n");
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(start >= 1 && end > start && end <= fileLines.length, `out-of-bounds ${start}-${end} for ${src}`);
    assert.match(
      fileLines[start - 1],
      /^(?:export\s+)?(?:async\s+)?(?:function\s+\w+|class\s+\w+)/,
      `show-code start ${src}:${start} must be a declaration`,
    );
    assert.equal(fileLines[end - 1].trim(), "}", `show-code end ${src}:${end} must be closing brace`);
    const slice = fileLines.slice(start - 1, end).join("\n").replace(/^export\s+/, "");
    new vm.Script(slice);
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w29-coach-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/sports-coach.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/sports-coach.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 10000);
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiring = JSON.parse(wiringRaw);
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(wiring.workerSubdomainEntry.host, "coach.webai.show");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(self), microphone=(), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "MOTION_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "coach.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="vision"/);
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/sports-coach\.webp/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:sports-coach");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(critiqueRaw);
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
