// Comprehensive browser-free unit & static contract tests for
// /showcases/rl-arcade/ (Signature Showcase #52: Neural RL Policy Sandbox).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  ACT_DIM,
  buildTelemetryJson,
  buildTelemetrySvg,
  buildTrajectoryCsv,
  computeEpisodeMetrics,
  computeHopperKinematics,
  CONTEXT_K,
  getPolicyPreset,
  HOPPER_GEOM,
  HopperPhysics,
  JOINT_LIMITS,
  MODEL_DTYPE,
  MODEL_ID,
  MODEL_REVISION,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  normalizeState,
  POLICY_PRESETS,
  RTG_SCALE,
  sanitizeCsvCell,
  STATE_DIM,
  STATE_MEAN,
  STATE_STD,
  TrajectoryBuffer,
} from "../showcases/rl-arcade/hopper-physics.mjs";
import { computeWindowHeatmap } from "../showcases/rl-arcade/policy-worker.js";
import {
  isDisposedError,
  PolicyWorkerClient,
  registerRlArcadeWebMcpTools,
  WORKER_URL,
  yieldToMain,
} from "../showcases/rl-arcade/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/rl-arcade");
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

// ── 1. Grounded Decision Transformer Constants & Normalization ───────────────

test("grounded Decision Transformer Hopper-v3 model metadata, normalization constants, and presets", () => {
  assert.equal(MODEL_ID, "onnx-community/decision-transformer-gym-hopper-expert");
  assert.equal(MODEL_REVISION, "338299d6ed3f8f03ce0608696f268d607817169c");
  assert.equal(MODEL_DTYPE, "fp32");
  assert.equal(MODEL_SIZE_MB, 4.6);
  assert.equal(MODEL_TOTAL_BYTES, 4599199);
  assert.equal(STATE_DIM, 11);
  assert.equal(ACT_DIM, 3);
  assert.equal(CONTEXT_K, 20);
  assert.equal(RTG_SCALE, 1000);
  assert.equal(STATE_MEAN.length, 11);
  assert.equal(STATE_STD.length, 11);

  const normMean = normalizeState(STATE_MEAN);
  for (let i = 0; i < 11; i++) {
    assert.ok(Math.abs(normMean[i]) < 1e-6, `normalizeState(STATE_MEAN)[${i}] must be ~0`);
  }

  assert.equal(POLICY_PRESETS.length, 6);
  assert.equal(getPolicyPreset("expert").rtg, 3600);
  assert.equal(getPolicyPreset("low").rtg, 600);
  assert.equal(getPolicyPreset("unknown").id, "expert");
});

// ── 2. 6-DOF Articulated Hopper Kinematics, Physics & Perturbations ──────────

test("6-DOF Hopper kinematics, spring-damper contact physics, gravity/wind/friction, and Perturb Push", () => {
  const kin0 = computeHopperKinematics([0, 1.25, 0, 0, 0, 0]);
  assert.ok(Math.abs(kin0.points.torsoTop[1] - 1.45) < 1e-6);
  assert.ok(Math.abs(kin0.points.hip[1] - 1.05) < 1e-6);
  assert.ok(Math.abs(kin0.points.knee[1] - 0.6) < 1e-6);
  assert.ok(Math.abs(kin0.points.ankle[1] - 0.1) < 1e-6);
  assert.ok(Math.abs(kin0.points.heel[0] - (-0.13)) < 1e-6);
  assert.ok(Math.abs(kin0.points.toe[0] - 0.26) < 1e-6);

  // Standing contact stability & finite observations
  const sim = new HopperPhysics({ seed: 42 });
  const obs0 = sim.getObservation();
  assert.equal(obs0.length, 11);
  assert.ok(obs0.every(Number.isFinite));

  for (let i = 0; i < 30; i++) {
    const st = sim.step([0.1, -0.25, 0.2]);
    assert.ok(Number.isFinite(st.reward));
    assert.ok(Number.isFinite(st.zHeight));
    assert.ok(st.zHeight > 0.07, "floor contact must prevent tunneling below ground");
  }
  assert.equal(sim.stepCount, 30);

  // Perturb Push injects real lateral and angular impulse
  const vxBefore = sim.qdot[0];
  const wBefore = sim.qdot[2];
  sim.applyPerturbPush(-1.8, 0.85);
  assert.ok(sim.qdot[0] < vxBefore);
  assert.ok(sim.qdot[2] > wBefore);
  assert.equal(sim.lastPerturbPulse, 1.0);

  // Wind perturbation differentiates horizontal displacement cleanly
  const simCalm = new HopperPhysics({ seed: 42, windForce: 0 });
  const simWind = new HopperPhysics({ seed: 42, windForce: -20 });
  for (let i = 0; i < 20; i++) {
    simCalm.step([0, 0, 0]);
    simWind.step([0, 0, 0]);
  }
  assert.ok(simWind.q[0] < simCalm.q[0], "headwind must push Hopper leftward relative to calm air");

  // Joint limits constants match canonical Gymnasium hopper.xml
  assert.ok(JOINT_LIMITS.thigh[0] < -2.6 && JOINT_LIMITS.thigh[1] === 0);
  assert.equal(HOPPER_GEOM.gear, 200);
});

// ── 3. Causal K=20 TrajectoryBuffer & Hidden-State Heatmap Extraction ────────

test("TrajectoryBuffer builds exact left-padded K=20 tensors and computeWindowHeatmap normalizes activations", () => {
  const buf = new TrajectoryBuffer(3600, CONTEXT_K);
  buf.pushState(STATE_MEAN, 0);
  let t = buf.buildTensors();
  assert.equal(t.seqLen, 20);
  assert.equal(t.activeLength, 1);
  assert.equal(t.states.length, 20 * 11);
  assert.equal(t.actions.length, 20 * 3);
  assert.equal(t.returnsToGo.length, 20);
  assert.equal(t.timesteps.length, 20);
  assert.equal(t.attentionMask.length, 20);
  assert.equal(t.attentionMask[0], 0);
  assert.equal(t.attentionMask[19], 1);
  assert.ok(Math.abs(t.returnsToGo[19] - 3.6) < 1e-5);
  assert.equal(t.timesteps[19], 0n);

  buf.commitActionAndReward([0.12, -0.49, 0.25], 3.5);
  assert.ok(Math.abs(buf.currentRtg - 3596.5) < 1e-4);

  // Mid-episode Target RTG shift preserves remaining delta cleanly
  buf.setTargetReturn(1800);
  assert.ok(Math.abs(buf.currentRtg - 1796.5) < 1e-4);

  // Rolling K=20 eviction over 25 steps keeps activeLength === 20
  for (let step = 1; step <= 25; step++) {
    buf.pushState(STATE_MEAN, step);
    buf.commitActionAndReward([0.1, -0.2, 0.1], 2.0);
  }
  t = buf.buildTensors();
  assert.equal(t.activeLength, 20);
  assert.equal(t.attentionMask[0], 1);
  assert.equal(t.timesteps[19], 25n);

  // Heatmap computation over synthetic [1, 60, 128] last_hidden_state
  const hidden = new Float32Array(20 * 3 * 128);
  for (let i = 0; i < hidden.length; i++) hidden[i] = ((i % 17) + 1) * 0.1;
  const heat = computeWindowHeatmap(hidden, 20, t.attentionMask);
  assert.equal(heat.length, 60);
  assert.ok(heat.every((v) => Number.isFinite(v) && v >= 0 && v <= 1.0001));
  assert.ok(Math.max(...heat) > 0.99);
});

// ── 4. OWASP-Safe CSV, Vector SVG Plot & JSON Telemetry Exports ──────────────

test("OWASP-safe CSV trajectory, zero-hex vector SVG plot, and structured JSON telemetry exports", () => {
  assert.equal(sanitizeCsvCell('=CMD("calc")'), `"'=CMD(""calc"")"`);
  assert.equal(sanitizeCsvCell("+SUM(A1:A2)"), "'+SUM(A1:A2)");
  assert.equal(sanitizeCsvCell("@HYPERLINK"), "'@HYPERLINK");

  const frames = [
    { step: 1, targetRtg: 3600, remainingRtg: 3598, x: 0.02, z: 1.24, torsoAngle: -0.02, vx: 0.8, vz: -0.1, torques: [0.12, -0.49, 0.25], reward: 1.8, totalReward: 1.8, healthy: true, inferMs: 2.1 },
    { step: 2, targetRtg: 3600, remainingRtg: 3595, x: 0.05, z: 1.22, torsoAngle: -0.04, vx: 1.9, vz: 0.2, torques: [0.08, 0.35, -0.41], reward: 2.9, totalReward: 4.7, healthy: true, inferMs: 1.9 },
  ];

  const csv = buildTrajectoryCsv(frames, { policyLabel: "=InjectedPolicy", targetRtg: 3600 });
  assert.match(csv, /^step,time_s,policy_label,/);
  assert.match(csv, /'=InjectedPolicy/);

  const svg = buildTelemetrySvg(frames, { compareFrames: frames, title: "Test Hopper <Plot>" });
  assert.match(svg, /^<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg"/);
  assert.match(svg, /<polyline/);
  assert.doesNotMatch(svg, /#[0-9a-fA-F]{3,8}\b/, "SVG export must use modern rgb() colors, zero raw hex");

  const json = JSON.parse(
    buildTelemetryJson({
      presetId: "=evilPreset",
      targetRtg: 3600,
      compareActive: true,
      frames,
      compareFrames: frames,
      diagnostics: { device: "wasm", loadMs: 8500, lastInferMs: 2.0, nanCount: 0, perturbCount: 1 },
    }),
  );
  assert.equal(json.schema, "webai.rl-arcade-telemetry.v1");
  assert.equal(json.presetId, "'=evilPreset");
  assert.equal(json.model.id, MODEL_ID);
  assert.equal(json.summary.steps, 2);
  assert.equal(json.summary.nanCount, 0);

  const metrics = computeEpisodeMetrics(frames);
  assert.equal(metrics.steps, 2);
  assert.equal(metrics.totalReward, 4.7);
  assert.equal(metrics.nanCount, 0);
});

// ── 5. PolicyWorkerClient FIFO Lifecycle & WebMCP Tool Registration ──────────

test("PolicyWorkerClient load coalescing, FIFO inference, dispose, yieldToMain, and WebMCP tools", async () => {
  assert.ok(existsSync(fileURLToPath(WORKER_URL)), "policy-worker.js must exist");

  const fake = createFakeWorker();
  const client = new PolicyWorkerClient({ workerFactory: () => fake });

  const progressEvents = [];
  const p1 = client.load((ev) => progressEvents.push(ev.status));
  const p2 = client.load();
  assert.equal(fake.posted.length, 1, "concurrent loads must coalesce");
  fake.emit({ type: "progress", status: "progress", file: "onnx/model.onnx", progress: 50 });
  fake.emit({ type: "ready", id: fake.posted[0].id, device: "wasm", loadMs: 1200 });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "wasm");
  assert.equal(r2.loadMs, 1200);
  assert.deepEqual(progressEvents, ["progress"]);

  const buf = new TrajectoryBuffer(3600, CONTEXT_K);
  buf.pushState(STATE_MEAN, 0);
  const inferPromise = client.infer(buf.buildTensors());
  assert.equal(fake.posted.length, 2);
  fake.emit({
    type: "result",
    id: fake.posted[1].id,
    primary: { action: [0.1, -0.4, 0.2], heatmap: new Float32Array(60), inferMs: 2.1, nanCount: 0 },
    compare: null,
  });
  const res = await inferPromise;
  assert.equal(res.primary.nanCount, 0);

  const pendingAfter = client.infer(buf.buildTensors());
  await client.dispose("released");
  assert.equal(fake.terminated, true);
  await assert.rejects(pendingAfter, (err) => isDisposedError(err));
  await yieldToMain();

  // WebMCP registration + AbortController cleanup
  const tools = new Map();
  let aborted = false;
  const fakeCtx = {
    registerTool(def, { signal }) {
      tools.set(def.name, def);
      signal.addEventListener("abort", () => {
        aborted = true;
      });
    },
  };
  const reg = registerRlArcadeWebMcpTools(
    {
      getSnapshot: () => ({ modelReady: true, targetRtg: 3600 }),
      applyParameters: (p) => ({ ok: true, ...p }),
      exportTelemetry: () => ({ csv: "", svg: "", json: "{}" }),
    },
    fakeCtx,
  );
  assert.deepEqual(reg.registered, [
    "inspect_rl_arcade_state",
    "set_rl_arcade_parameters",
    "export_rl_arcade_telemetry",
  ]);
  assert.equal((await tools.get("set_rl_arcade_parameters").execute({ targetRtg: 1800 })).ok, true);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, vm.Script Show-Code, Thumbnail & Wiring Gates ───

test("showcases/rl-arcade static invariants: zero raw hex, zero innerHTML, vm.Script show-code, thumb & wiring", () => {
  const html = read("showcases/rl-arcade/index.html");
  const css = read("showcases/rl-arcade/styles.css");
  const appJs = read("showcases/rl-arcade/app.js");
  const physicsJs = read("showcases/rl-arcade/hopper-physics.mjs");
  const workerJs = read("showcases/rl-arcade/policy-worker.js");
  const manifest = read("showcases/rl-arcade/manifest.webmanifest");
  const iconSvg = read("showcases/rl-arcade/icon.svg");

  // App-first ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical links, standalone popover, ?standalone=1, declarative dialog, shared libs
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/rl-arcade\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/arcade\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(html, /<canvas[^>]*id="arcadeCanvas"[\s\S]*id="canvasFallbackTelemetry"/);

  // Shared Transformers.js 3.7.5 via ../../lib/webai.js only (zero local CDN pin override)
  assert.match(workerJs, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["hopper-physics.mjs", physicsJs],
    ["policy-worker.js", workerJs],
  ]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not hardcode CDN URLs`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: punctuation`);
    assert.doesNotMatch(src, /\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML\b/, `${name} must not use unsafe HTML sinks`);
    assert.doesNotMatch(src, /getUserMedia|MediaRecorder|AudioWorklet/i, `${name} must stay zero camera/mic`);
  }

  // NON_LITERAL_STAGE_PATTERNS compliance
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [["app.js", appJs], ["hopper-physics.mjs", physicsJs], ["policy-worker.js", workerJs]]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero raw hex literals anywhere in showcase files
  for (const [name, src] of [
    ["styles.css", css],
    ["index.html", html],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["hopper-physics.mjs", physicsJs],
    ["policy-worker.js", workerJs],
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed borders, zero 999px pills, zero --ok/--err, mandatory [hidden] rule, >=44px range inputs
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b9999?px\b/, "styles.css must not use 999px pills");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
  assert.match(css, /input\[type="range"\][\s\S]*?block-size:\s*44px;/);

  // Valid PWA manifest & local SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "RL Arcade");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["application/json"]);
  assert.match(iconSvg, /<svg\b/);

  // All show-code panels have exact bounds AND parse cleanly via vm.Script
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.ok(panels.length >= 6, `expected >= 6 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const fileLines = readFileSync(abs, "utf8").split("\n");
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(start >= 1 && end >= start && end <= fileLines.length);
    const slice = fileLines.slice(start - 1, end).join("\n");
    assert.doesNotThrow(
      () => new vm.Script(slice),
      `show-code slice ${src}:${start}-${end} must parse cleanly in vm.Script`,
    );
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w29-arcade-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/rl-arcade.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/rl-arcade.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000);
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w29-arcade-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w29-arcade-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(wiring.workerSubdomainEntry.host, "arcade.webai.show");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "DOCUMENT_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "arcade.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="workflows"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/rl-arcade\.webp/);
  assert.doesNotMatch(wiring.showcasesIndexCardHtml, /@\d+\.\d+\.\d+:/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:rl-arcade");

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/rl-arcade/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
