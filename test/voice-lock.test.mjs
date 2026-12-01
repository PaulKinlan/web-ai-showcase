// Comprehensive browser-free unit & structural contract tests for
// /showcases/voice-lock/ (Signature Showcase #33: Voice Lock Booth, subdomain isolate.webai.show).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  BACKCHANNEL_SIZE_MB,
  blendSignals,
  BOOTH_SCENARIOS,
  buildScenarioAudio,
  buildSessionTelemetryJson,
  computeSpectrogram,
  computeWaveformEnvelope,
  CORE_PACK_SIZE_MB,
  correlation,
  encodeWav16BitMono,
  ENROLL_CAPTURE_SAMPLES,
  evaluateTurnTakingPolicy,
  fftRadix2,
  fitVoxLockEnrollment,
  formatTimeSec,
  FULL_PACK_SIZE_MB,
  getScenarioById,
  GTCRN_SIZE_MB,
  LEDGERED_AUDIO_CLIPS,
  measureIsolationMetrics,
  parseWavBuffer,
  resampleTo16k,
  rmsDb,
  SAMPLE_RATE,
  synthesizeCafeAmbience,
  VOXLOCK_GAIN,
  VOXLOCK_SAMPLE_SAMPLES,
  VOXLOCK_SIZE_MB,
} from "../showcases/voice-lock/voice-lock-core.mjs";
import {
  isDisposedError,
  registerVoiceLockWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/voice-lock/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/voice-lock");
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
    fail(message) {
      for (const fn of [...(listeners.get("error") || [])]) fn({ message });
    },
  };
}

// ── 1. Budgets, Ledgered Audio Clips & Zero New Audio Files ─────────────────

test("grounded Tier 1 CPU WASM budgets (54.25 MB total) and strictly ledgered repo audio fixtures", () => {
  assert.equal(VOXLOCK_SIZE_MB, 49.84);
  assert.equal(BACKCHANNEL_SIZE_MB, 3.87);
  assert.equal(GTCRN_SIZE_MB, 0.54);
  assert.equal(CORE_PACK_SIZE_MB, 53.71);
  assert.equal(FULL_PACK_SIZE_MB, 54.25);
  assert.equal(VOXLOCK_GAIN, -0.5);
  assert.equal(VOXLOCK_SAMPLE_SAMPLES, 48000);
  assert.equal(ENROLL_CAPTURE_SAMPLES, 80000);

  // Every clip referenced must point to an existing ledgered audio asset under models/
  for (const clip of Object.values(LEDGERED_AUDIO_CLIPS)) {
    assert.ok(clip.path.startsWith("../../models/"), `clip must reuse ledgered model fixture: ${clip.path}`);
    assert.ok(existsSync(resolve(DIR, clip.path)), `missing ledgered clip: ${clip.path}`);
  }

  // All 4 booth scenarios present with valid defaults
  assert.equal(BOOTH_SCENARIOS.length, 4);
  assert.equal(getScenarioById("unknown").id, "cafe-crosstalk");
});

// ── 2. WAV Parse/Encode Round-Trip, Resampling & VoxLock 3s Window Selection ─

test("WAV 16-bit PCM round-trip, resampling, and loudest 3.0s enrollment window selection", () => {
  const src = new Float32Array(SAMPLE_RATE * 5);
  // Put loud speech-like sine burst ONLY in seconds [1.2 .. 4.2]
  for (let i = Math.round(1.2 * SAMPLE_RATE); i < Math.round(4.2 * SAMPLE_RATE); i++) {
    src[i] = 0.6 * Math.sin((2 * Math.PI * 240 * i) / SAMPLE_RATE);
  }

  const fit = fitVoxLockEnrollment(src);
  assert.equal(fit.enroll3s.length, VOXLOCK_SAMPLE_SAMPLES);
  assert.equal(fit.padded, false);
  assert.ok(
    fit.startSample >= Math.round(1.0 * SAMPLE_RATE) && fit.startSample <= Math.round(1.4 * SAMPLE_RATE),
    `expected loudest window near 1.2s, got ${(fit.startSample / SAMPLE_RATE).toFixed(2)}s`,
  );

  // Short clip (< 3.0s) pads cleanly to exact 48,000 samples
  const shortClip = new Float32Array(16000);
  shortClip.fill(0.25);
  const shortFit = fitVoxLockEnrollment(shortClip);
  assert.equal(shortFit.enroll3s.length, VOXLOCK_SAMPLE_SAMPLES);
  assert.equal(shortFit.padded, true);

  // WAV encode -> parse round-trip preserves 16 kHz mono signal accurately
  const slice = src.subarray(20000, 24000);
  const wavBytes = encodeWav16BitMono(slice, SAMPLE_RATE);
  const parsed = parseWavBuffer(wavBytes.buffer.slice(wavBytes.byteOffset, wavBytes.byteOffset + wavBytes.byteLength));
  assert.equal(parsed.sampleRate, SAMPLE_RATE);
  assert.equal(parsed.pcm.length, 4000);
  assert.ok(correlation(slice, parsed.pcm) > 0.999);

  // 48 kHz -> 16 kHz resampling produces 1/3 length
  const hi = new Float32Array(4800);
  const lo = resampleTo16k(hi, 48000);
  assert.equal(lo.length, 1600);
  assert.equal(formatTimeSec(65.4), "1:05.4");
});

// ── 3. Deterministic Scenario Synthesis, Crossfade Blend & Isolation Metrics ─

test("deterministic multi-speaker scenario mixing, blending, STFT spectrogram, and suppression audit", () => {
  // Parse the real ledgered WAV clips directly in Node to verify deterministic mixing
  const rawA = readFileSync(resolve(DIR, LEDGERED_AUDIO_CLIPS.speakerA.path));
  const rawB = readFileSync(resolve(DIR, LEDGERED_AUDIO_CLIPS.speakerB.path));
  const pcmA = parseWavBuffer(rawA.buffer.slice(rawA.byteOffset, rawA.byteOffset + rawA.byteLength)).pcm;
  const pcmB = parseWavBuffer(rawB.buffer.slice(rawB.byteOffset, rawB.byteOffset + rawB.byteLength)).pcm;

  const sc1 = buildScenarioAudio("cafe-crosstalk", pcmA, pcmB);
  const sc2 = buildScenarioAudio("cafe-crosstalk", pcmA, pcmB);
  assert.equal(sc1.roomMix.length, sc2.roomMix.length);
  assert.equal(sc1.roomMix[12345], sc2.roomMix[12345], "scenario mixing must be deterministic");
  assert.ok(sc1.bystanderOnlyRanges.length > 0);
  assert.ok(rmsDb(sc1.roomMix) > -40);

  // Swapping target speaker flips enrollment clip to speakerB
  const swapped = buildScenarioAudio("cafe-crosstalk", pcmA, pcmB, "speakerB");
  assert.equal(swapped.targetKey, "speakerB");

  // Ambience generator stays bounded
  const amb = synthesizeCafeAmbience(8000, { noiseLevel: 0.02, humLevel: 0.01 });
  assert.equal(amb.length, 8000);
  assert.ok(rmsDb(amb) < -15);

  // Linear blend at 0%, 50%, 100%
  const a = new Float32Array([1, -1, 0.5, 0]);
  const b = new Float32Array([0, 0, -0.5, 1]);
  assert.deepEqual(Array.from(blendSignals(a, b, 0)), [1, -1, 0.5, 0]);
  assert.deepEqual(Array.from(blendSignals(a, b, 0.5)), [0.5, -0.5, 0, 0.5]);
  assert.deepEqual(Array.from(blendSignals(a, b, 1)), [0, 0, -0.5, 1]);

  // Perfect target extraction measures strong positive bystander suppression & high correlation
  const perfectMetrics = measureIsolationMetrics(sc1.roomMix, sc1.targetTrack, {
    targetTrack: sc1.targetTrack,
    bystanderOnlyRanges: sc1.bystanderOnlyRanges,
  });
  assert.equal(perfectMetrics.nans, 0);
  assert.ok(perfectMetrics.targetCorr > 0.99);
  assert.ok(perfectMetrics.bystanderCutDb > 25);

  // Waveform envelope & radix-2 FFT spectrogram produce finite outputs
  const env = computeWaveformEnvelope(sc1.roomMix, 128);
  assert.equal(env.buckets, 128);
  const re = new Float32Array(256);
  const im = new Float32Array(256);
  for (let i = 0; i < 256; i++) re[i] = Math.sin((2 * Math.PI * 16 * i) / 256);
  fftRadix2(re, im);
  assert.ok(Math.hypot(re[16], im[16]) > 100);

  const spec = computeSpectrogram(sc1.roomMix, { fftSize: 256, maxCols: 64, bins: 32 });
  assert.equal(spec.data.length, 64 * 32);
  assert.ok(spec.data.some((v) => v > 0.2));
});

// ── 4. Pipecat Backchannel vs Barge-In Policy & Telemetry Export ────────────

test("Pipecat VAD-gated backchannel vs barge-in policy and session telemetry JSON", () => {
  // 1. Short conversational backchannel (0.30s = 15 frames @ 20ms) -> Backchannel · Keep Talking
  const bcFrames = [];
  for (let i = 0; i < 40; i++) {
    const active = i >= 10 && i < 25;
    bcFrames.push({
      t: +(i * 0.02).toFixed(2),
      vad: active ? 0.95 : 0.02,
      pBackchannel: active ? 0.78 : 0.6,
      pFloor: active ? 0.18 : 0.2,
    });
  }
  const bcPol = evaluateTurnTakingPolicy(bcFrames, { floorThreshold: 0.7, backchannelThreshold: 0.52 });
  assert.equal(bcPol.verdict, "backchannel");
  assert.equal(bcPol.backchannelCount, 1);
  assert.equal(bcPol.bargeInCount, 0);

  // 2. Sustained bystander interruption inside bystanderOnlyRanges -> Barge-In with measured bystanderBargeSec
  const floorFrames = [];
  for (let i = 0; i < 60; i++) {
    const t = +(i * 0.02).toFixed(2);
    const active = t >= 0.2 && t <= 1.0;
    floorFrames.push({
      t,
      vad: active ? 0.98 : 0.01,
      pBackchannel: 0.1,
      pFloor: active ? 0.88 : 0.15,
    });
  }
  const floorPol = evaluateTurnTakingPolicy(floorFrames, {
    floorThreshold: 0.7,
    bystanderOnlyRanges: [[0.4, 0.9]],
  });
  assert.equal(floorPol.verdict, "barge-in");
  assert.equal(floorPol.bargeInCount, 1);
  assert.ok(floorPol.bystanderBargeSec >= 0.45);

  const report = JSON.parse(
    buildSessionTelemetryJson({
      scenarioId: "cafe-crosstalk",
      targetLabel: "Speaker A",
      blend: 1,
      polishEnabled: true,
      agentSpeaking: true,
      floorThreshold: 0.7,
      enrollMeta: { durationSec: 5, rmsDb: -15 },
      isolationMetrics: { bystanderCutDb: 29.2, targetCorr: 0.976, nans: 0 },
      mixTurnPolicy: floorPol,
      lockedTurnPolicy: bcPol,
      timings: { enrollMs: 85, chunkMs: 7755 },
    }),
  );
  assert.equal(report.schema, "webai.voice-lock-booth.v1");
  assert.equal(report.turnTaking.roomMix.verdict, "barge-in");
  assert.equal(report.turnTaking.lockedVoice.verdict, "backchannel");
});

// ── 5. StageWorkerClient FIFO Queue, Dispose Lifecycle & WebMCP Tools ───────

test("StageWorkerClient FIFO queue, dispose lifecycle, and WebMCP tool registration/teardown", async () => {
  assert.ok(WORKER_URLS.voxlock.href.endsWith("/showcases/voice-lock/voxlock-worker.js"));
  assert.ok(WORKER_URLS.backchannel.href.endsWith("/showcases/voice-lock/backchannel-worker.js"));
  assert.ok(WORKER_URLS.gtcrn.href.endsWith("/models/gtcrn-speech-enhancement/worker.js"));

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "TestStage",
    workerUrl: WORKER_URLS.voxlock,
    workerFactory: () => fakeWorker,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent loads must coalesce");
  fakeWorker.emit({ type: "ready", device: "wasm" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "wasm");
  assert.equal(r2.device, "wasm");

  const req1 = client.request({ type: "isolate" });
  const req2 = client.request({ type: "isolate" });
  assert.equal(fakeWorker.posted.length, 2, "second request must queue behind first");
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, isolated: new Float32Array(4) });
  assert.equal((await req1).isolated.length, 4);
  assert.equal(fakeWorker.posted.length, 3, "second request dispatches once first finishes");

  const disposeP = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);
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
  const reg = registerVoiceLockWebMcpTools(
    {
      getState: () => ({ scenarioId: "cafe-crosstalk", blendPct: 100 }),
      applyControls: (inp) => ({ ok: true, ...inp }),
      exportTelemetry: () => '{"schema":"webai.voice-lock-booth.v1"}',
    },
    fakeCtx,
  );
  assert.deepEqual(reg.registered, [
    "inspect_voice_lock_telemetry",
    "set_voice_lock_controls",
    "export_voice_lock_report",
  ]);
  assert.equal((await tools.get("inspect_voice_lock_telemetry").execute()).blendPct, 100);
  assert.equal((await tools.get("set_voice_lock_controls").execute({ blendPct: 50 })).ok, true);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, Pin Allowlist, Show-Code, Thumb & Wiring Gates ─

test("showcases/voice-lock static invariants: zero .innerHTML, zero hex, zero 999px, zero dashed, exact show-code, thumb & wiring", () => {
  const html = read("showcases/voice-lock/index.html");
  const css = read("showcases/voice-lock/styles.css");
  const appJs = read("showcases/voice-lock/app.js");
  const coreJs = read("showcases/voice-lock/voice-lock-core.mjs");
  const vlWorker = read("showcases/voice-lock/voxlock-worker.js");
  const bcWorker = read("showcases/voice-lock/backchannel-worker.js");
  const manifest = read("showcases/voice-lock/manifest.webmanifest");
  const iconSvg = read("showcases/voice-lock/icon.svg");

  // App-first ordering: workspace precedes tucked #engine-models and #about-code
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical route, isolate.webai.show popover, ?standalone=1, shared loaders & show-code
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/voice-lock\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/isolate\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Workers pin exact allowlisted onnxruntime-web@1.21.0; app/core stay CDN-free
  assert.match(vlWorker, /onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  assert.match(bcWorker, /onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  for (const [name, src] of [["app.js", appJs], ["voice-lock-core.mjs", coreJs]]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not hardcode CDN URLs`);
  }
  for (const [name, src] of [["index.html", html], ["app.js", appJs], ["voice-lock-core.mjs", coreJs], ["voxlock-worker.js", vlWorker], ["backchannel-worker.js", bcWorker]]) {
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: tokens`);
  }

  // NON_LITERAL_STAGE_PATTERNS compliance
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [["app.js", appJs], ["voice-lock-core.mjs", coreJs], ["voxlock-worker.js", vlWorker], ["backchannel-worker.js", bcWorker]]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML anywhere
  for (const [name, src] of [["index.html", html], ["app.js", appJs], ["voice-lock-core.mjs", coreJs], ["voxlock-worker.js", vlWorker], ["backchannel-worker.js", bcWorker]]) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
  }

  // Zero raw hex literals anywhere in showcase code/assets
  for (const [name, src] of [
    ["styles.css", css],
    ["index.html", html],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["voice-lock-core.mjs", coreJs],
    ["voxlock-worker.js", vlWorker],
    ["backchannel-worker.js", bcWorker],
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed borders, zero 999px pills, zero --ok/--err, mandatory [hidden] rule
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill bloat");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest with audio/* file_handlers & local SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Voice Lock Booth");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["audio/wav"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file with valid data-lines bounds & balanced JS syntax
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.ok(panels.length >= 5, `expected >= 5 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const lines = readFileSync(abs, "utf8").split("\n");
    const totalLines = lines.length;
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(
      start >= 1 && end >= start && end <= totalLines,
      `invalid data-lines ${start}-${end} for ${src} (${totalLines} lines)`,
    );
    const snippet = lines.slice(start - 1, end).join("\n").replace(/^\s*export\s+/, "");
    assert.doesNotThrow(
      () => new vm.Script(snippet),
      `show-code snippet ${src}:${start}-${end} must be syntactically balanced`,
    );
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w27-voice-lock-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/voice-lock.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/voice-lock.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000, "voice-lock.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w27-voice-lock-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w27-voice-lock-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(
    wiring.workerSubdomainEntry.permissionsPolicy,
    "camera=(), microphone=(self), geolocation=()",
  );
  assert.equal(wiring.wranglerRoute.pattern, "isolate.webai.show");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/voice-lock\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:voice-lock");

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/voice-lock/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
