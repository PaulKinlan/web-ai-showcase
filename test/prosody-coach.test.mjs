// Comprehensive browser-free unit & structural contract tests for
// /showcases/prosody-coach/ (Signature Showcase #44: Subtext & Prosody Coach, subdomain tone.webai.show).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  analyzeLexicalCues,
  buildCoachingReportJson,
  buildCoachingReportMarkdown,
  buildSlidingWindows,
  classifyQuadrant,
  classifySpeechRate,
  COACH_PRESETS,
  computeValence,
  computeVoiceReaderLogMel,
  computeWaveformEnvelope,
  encodeWav16BitMono,
  evaluateWindowCoaching,
  extractPausesFromVad,
  formatPercent,
  formatTimeSec,
  FULL_PACK_SIZE_MB,
  getPresetById,
  LEDGERED_AUDIO_CLIPS,
  MOONSHINE_SIZE_MB,
  parseWavToMono16k,
  resampleTo16k,
  rfft400Power,
  rmsDb,
  SAMPLE_RATE,
  sanitizeExportText,
  SILERO_VAD_SIZE_MB,
  speedResample,
  summarizeSessionCoaching,
  synthesizeProsodyProbe,
  VOICE_READER_BYTES,
  VOICE_READER_SARCASM_THRESHOLD,
  VOICE_READER_SIZE_MB,
} from "../showcases/prosody-coach/prosody-core.mjs";
import {
  isDisposedError,
  registerProsodyCoachWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/prosody-coach/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/prosody-coach");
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

test("grounded Tier 1 CPU WASM budgets (83.76 MB total) and strictly ledgered repo audio fixtures", () => {
  assert.equal(VOICE_READER_BYTES, 53_375_285);
  assert.equal(VOICE_READER_SIZE_MB, 53.38);
  assert.equal(SILERO_VAD_SIZE_MB, 2.2);
  assert.equal(MOONSHINE_SIZE_MB, 28.18);
  assert.equal(FULL_PACK_SIZE_MB, 83.76);
  assert.ok(VOICE_READER_SARCASM_THRESHOLD > 0.06 && VOICE_READER_SARCASM_THRESHOLD < 0.075);

  // Zero audio files committed inside showcases/prosody-coach/
  const files = readdirSync(DIR);
  for (const f of files) {
    assert.doesNotMatch(
      f,
      /\.(wav|mp3|ogg|m4a|flac|aac|opus|webm|mp4)$/i,
      `no audio files may be committed in showcase dir: ${f}`,
    );
  }

  // Every ledgered clip points to an existing repo fixture under models/
  for (const clip of Object.values(LEDGERED_AUDIO_CLIPS)) {
    assert.ok(clip.path.startsWith("../../models/"), `clip must reuse ledgered model fixture: ${clip.path}`);
    assert.ok(existsSync(resolve(DIR, clip.path)), `missing ledgered clip: ${clip.path}`);
  }

  assert.equal(COACH_PRESETS.length, 5);
  assert.equal(getPresetById("missing").id, "jfk-keynote");
});

// ── 2. Exact 400-pt FFT & Whisper 8s Slaney Log-Mel Feature Extractor ───────

test("400-pt 16x25 real-FFT matches naive DFT and computeVoiceReaderLogMel buckets 4s/6s/8s cleanly", () => {
  const frame = new Float64Array(400);
  for (let i = 0; i < 400; i++) {
    frame[i] = Math.sin(i * 0.17) + 0.35 * Math.cos(i * 0.61) - 0.15 * ((i % 5) - 2);
  }
  const fast = new Float64Array(201);
  rfft400Power(frame, fast);

  let maxErr = 0;
  for (let k = 0; k <= 200; k++) {
    let re = 0;
    let im = 0;
    for (let n = 0; n < 400; n++) {
      const a = (-2 * Math.PI * k * n) / 400;
      re += frame[n] * Math.cos(a);
      im += frame[n] * Math.sin(a);
    }
    maxErr = Math.max(maxErr, Math.abs(re * re + im * im - fast[k]));
  }
  assert.ok(maxErr < 1e-9, `400-pt FFT diverged from DFT: ${maxErr}`);

  // Dynamic read_secs bucketing: 3.0s -> 400f, 5.0s -> 600f, 7.5s -> 800f, zero NaNs
  const s3 = new Float32Array(SAMPLE_RATE * 3);
  const s5 = new Float32Array(SAMPLE_RATE * 5);
  const s75 = new Float32Array(SAMPLE_RATE * 7.5);
  for (let i = 0; i < s3.length; i++) s3[i] = 0.25 * Math.sin((2 * Math.PI * 300 * i) / SAMPLE_RATE) + 0.15; // DC offset
  for (let i = 0; i < s5.length; i++) s5[i] = 0.2 * Math.sin((2 * Math.PI * 220 * i) / SAMPLE_RATE);
  for (let i = 0; i < s75.length; i++) s75[i] = 0.2 * Math.sin((2 * Math.PI * 180 * i) / SAMPLE_RATE);

  const f3 = computeVoiceReaderLogMel(s3);
  const f5 = computeVoiceReaderLogMel(s5);
  const f75 = computeVoiceReaderLogMel(s75);
  assert.deepEqual(f3.dims, [1, 80, 400]);
  assert.deepEqual(f5.dims, [1, 80, 600]);
  assert.deepEqual(f75.dims, [1, 80, 800]);
  assert.equal(f3.data.length, 80 * 400);
  assert.ok(f3.data.every((v) => Number.isFinite(v)), "log-mel features must contain 0 NaN");
});

// ── 3. WAV Round-Trip, Resampling, Procedural Probe & Sliding Windows ───────

test("WAV round-trip, resampling, procedural probe, sliding windows, and Silero VAD pause extraction", () => {
  const probe = synthesizeProsodyProbe();
  assert.equal(probe.length, Math.round(4.6 * SAMPLE_RATE));
  assert.ok(rmsDb(probe) > -35);

  const wavBytes = encodeWav16BitMono(probe.subarray(0, 8000), SAMPLE_RATE);
  const parsed = parseWavToMono16k(
    wavBytes.buffer.slice(wavBytes.byteOffset, wavBytes.byteOffset + wavBytes.byteLength),
  );
  assert.equal(parsed.sampleRate, SAMPLE_RATE);
  assert.equal(parsed.pcm.length, 8000);

  assert.equal(resampleTo16k(new Float32Array(4800), 48000).length, 1600);
  assert.equal(speedResample(new Float32Array(16000), 1.28).length, Math.round(16000 / 1.28));
  assert.equal(computeWaveformEnvelope(probe, 128).buckets, 128);
  assert.equal(formatTimeSec(72.3), "1:12.3");
  assert.equal(formatPercent(0.0679, 1), "6.8%");

  const wins11 = buildSlidingWindows(11.0, { stepSec: 2.0 });
  assert.ok(wins11.length >= 3 && wins11.length <= 6);
  for (const w of wins11) {
    assert.ok(w.endSec - w.startSec <= 8.0 + 1e-6);
  }
  const winsShort = buildSlidingWindows(2.5, { stepSec: 2.0 });
  assert.equal(winsShort.length, 1);

  const vad = extractPausesFromVad(
    [
      { start: 0.2, end: 1.5 },
      { start: 2.0, end: 3.6 },
      { start: 4.6, end: 5.5 },
    ],
    6.0,
    0.4,
  );
  assert.equal(vad.pauseCount, 2);
  assert.equal(vad.hesitationCount, 1);
  assert.equal(vad.longPauseCount, 1);
  assert.equal(vad.longestPauseSec, 1.0);
});

// ── 4. Circumplex Mapping, Word-vs-Tone Mismatch Coach & OWASP-Safe Exports ─

test("Word-vs-Tone mismatch detection, circumplex mapping, and OWASP-safe .md / .json reports", () => {
  assert.ok(Math.abs(computeValence({ positive: 0.8, neutral: 0.1, sad: 0.05, frustrated: 0.05 }) - 0.7) < 1e-9);
  assert.equal(classifyQuadrant(0.6, 0.75).id, "warm-energized");
  assert.equal(classifyQuadrant(-0.5, 0.75).id, "tense-charged");
  assert.equal(classifyQuadrant(-0.3, 0.2).id, "flat-deflated");
  assert.equal(classifyQuadrant(0.1, 0.3).id, "calm-steady");
  assert.equal(classifySpeechRate(2.2).id, "slow");
  assert.equal(classifySpeechRate(3.9).id, "conversational");
  assert.equal(classifySpeechRate(5.6).id, "brisk");

  assert.equal(analyzeLexicalCues("Thank you so much, my fellow friends, great job").polarity, "positive");
  assert.equal(analyzeLexicalCues("He began a confused complaint against the problem").polarity, "critical");

  // Polite/inclusive words + tense/frustrated delivery -> Word vs. Tone Mismatch
  const mismatch = evaluateWindowCoaching(
    { index: 0, startSec: 0, endSec: 6, centerSec: 3 },
    "Thank you, my fellow Americans, happy to help.",
    {
      tone: { positive: 0.01, neutral: 0.3, sad: 0.01, frustrated: 0.68 },
      sarcasm: 0.03,
      laughter: 0.01,
      sad: 0.01,
      upset: 0.28,
      arousal: 0.74,
      speech_rate: 3.4,
      frames: 600,
      inferMs: 105,
    },
    [],
    { sarcasmThreshold: 0.068 },
  );
  assert.equal(mismatch.status, "mismatch");
  assert.equal(mismatch.badge, "Word vs. Tone Mismatch");

  // Complaint words + calm flat delivery -> Deadpan Contrast mismatch
  const deadpan = evaluateWindowCoaching(
    { index: 1, startSec: 0, endSec: 4.9, centerSec: 2.45 },
    "He began a confused complaint against the wizard.",
    {
      tone: { positive: 0, neutral: 0.99, sad: 0.001, frustrated: 0.009 },
      sarcasm: 0.003,
      laughter: 0.001,
      sad: 0.008,
      upset: 0.05,
      arousal: 0.24,
      speech_rate: 5.5,
      frames: 600,
      inferMs: 108,
    },
    [],
    { sarcasmThreshold: 0.068 },
  );
  assert.equal(deadpan.status, "mismatch");
  assert.equal(deadpan.badge, "Deadpan Contrast");

  // Sarcasm gate flag
  const sarcastic = evaluateWindowCoaching(
    { index: 2, startSec: 2, endSec: 6, centerSec: 4 },
    "Sure thing.",
    {
      tone: { positive: 0.05, neutral: 0.85, sad: 0.02, frustrated: 0.08 },
      sarcasm: 0.14,
      laughter: 0.02,
      sad: 0.01,
      upset: 0.05,
      arousal: 0.45,
      speech_rate: 4.1,
      frames: 400,
      inferMs: 85,
    },
    [],
    { sarcasmThreshold: 0.068 },
  );
  assert.equal(sarcastic.sarcasmFlagged, true);

  const summary = summarizeSessionCoaching([mismatch, deadpan], { pauseCount: 1 });
  assert.equal(summary.mismatchCount, 2);

  // OWASP export sanitization
  assert.equal(sanitizeExportText("=HYPERLINK(\"evil\")\x00"), "'=HYPERLINK(\"evil\")");
  const md = buildCoachingReportMarkdown({
    sourceLabel: "=EVIL|<script>alert(1)</script>",
    durationSec: 11,
    sarcasmThreshold: 0.068,
    stepSec: 2,
    minPauseGapSec: 0.4,
    summary,
    vadSummary: { speechRatio: 0.85, segments: [{ start: 0, end: 5 }], pauseCount: 1, longestPauseSec: 0.5 },
    turns: [mismatch],
    timings: { voiceReaderMs: 310, vadMs: 28, moonshineMs: 420, nanCount: 0 },
  });
  assert.match(md, /# Subtext & Prosody Coaching Report/);
  assert.match(md, /'=EVIL/);

  const rawJson = buildCoachingReportJson({
    sourceLabel: "<script>alert(1)</script>",
    presetId: "jfk-keynote",
    durationSec: 11,
    sarcasmThreshold: 0.068,
    stepSec: 2,
    minPauseGapSec: 0.4,
    summary,
    vadSummary: { speechRatio: 0.85, voicedSec: 9.3, segments: [{ start: 0, end: 5 }], pauseCount: 1, longestPauseSec: 0.5, pauses: [] },
    turns: [mismatch],
    timings: { voiceReaderMs: 310, vadMs: 28, moonshineMs: 420, nanCount: 0 },
  });
  assert.doesNotMatch(rawJson, /<script>/, "OWASP-safe JSON must escape angle brackets");
  const parsedJson = JSON.parse(rawJson);
  assert.equal(parsedJson.schema, "webai.prosody-coach.v1");
  assert.equal(parsedJson.windows.length, 1);
  assert.equal(parsedJson.timings.nanCount, 0);
});

// ── 5. StageWorkerClient FIFO Queue, Dispose Lifecycle & WebMCP Tools ───────

test("StageWorkerClient FIFO queue, dispose lifecycle, and WebMCP tool registration/teardown", async () => {
  assert.ok(WORKER_URLS.voiceReader.href.endsWith("/showcases/prosody-coach/voice-reader-worker.js"));
  assert.ok(WORKER_URLS.sileroVad.href.endsWith("/models/silero-vad/worker.js"));
  assert.ok(WORKER_URLS.moonshine.href.endsWith("/models/moonshine-tiny/worker.js"));

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "TestVoiceReader",
    workerUrl: WORKER_URLS.voiceReader,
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

  const req1 = client.request({ type: "analyzeWindows" });
  const req2 = client.request({ type: "analyzeWindows" });
  assert.equal(fakeWorker.posted.length, 2, "second request must queue behind first");
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, readings: [{ index: 0 }] });
  assert.equal((await req1).readings.length, 1);
  assert.equal(fakeWorker.posted.length, 3, "second request dispatches once first finishes");

  const disposeP = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  // WebMCP registration + AbortController teardown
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
  const reg = registerProsodyCoachWebMcpTools(
    {
      getState: () => ({ presetId: "jfk-keynote", viewMode: "timeline" }),
      applyControls: (inp) => ({ ok: true, ...inp }),
      exportReport: (fmt) => (fmt === "json" ? '{"schema":"webai.prosody-coach.v1"}' : "# Report"),
    },
    fakeCtx,
  );
  assert.deepEqual(reg.registered, [
    "inspect_prosody_coach",
    "set_prosody_coach_controls",
    "export_prosody_coaching_report",
  ]);
  assert.equal((await tools.get("inspect_prosody_coach").execute()).presetId, "jfk-keynote");
  assert.equal((await tools.get("set_prosody_coach_controls").execute({ viewMode: "quadrant" })).ok, true);
  assert.match(await tools.get("export_prosody_coaching_report").execute({ format: "md" }), /# Report/);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, Pin Allowlist, Show-Code, Critique, Thumb & Wiring ─

test("showcases/prosody-coach static invariants: zero .innerHTML, zero hex, zero 999px, zero dashed, show-code, critique, thumb & wiring", () => {
  const html = read("showcases/prosody-coach/index.html");
  const css = read("showcases/prosody-coach/styles.css");
  const appJs = read("showcases/prosody-coach/app.js");
  const coreJs = read("showcases/prosody-coach/prosody-core.mjs");
  const vrWorker = read("showcases/prosody-coach/voice-reader-worker.js");
  const manifest = read("showcases/prosody-coach/manifest.webmanifest");
  const iconSvg = read("showcases/prosody-coach/icon.svg");

  // App-first ordering: workspace precedes tucked #engine-models and #about-code
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical route, tone.webai.show popover, ?standalone=1, declarative dialog, shared loaders & show-code
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/prosody-coach\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/tone\.webai\.show"/);
  assert.match(html, /<dialog\b[^>]*id="exportDialog"[^>]*closedby="any"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Worker pins exact allowlisted onnxruntime-web@1.21.0; app/core stay CDN-free
  assert.match(vrWorker, /onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  for (const [name, src] of [["app.js", appJs], ["prosody-core.mjs", coreJs]]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not hardcode CDN URLs`);
  }
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["prosody-core.mjs", coreJs],
    ["voice-reader-worker.js", vrWorker],
  ]) {
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: tokens`);
  }

  // NON_LITERAL_STAGE_PATTERNS compliance
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [
    ["app.js", appJs],
    ["prosody-core.mjs", coreJs],
    ["voice-reader-worker.js", vrWorker],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML anywhere
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["prosody-core.mjs", coreJs],
    ["voice-reader-worker.js", vrWorker],
  ]) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
  }

  // Zero raw hex literals anywhere in showcase code/assets
  for (const [name, src] of [
    ["styles.css", css],
    ["index.html", html],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["prosody-core.mjs", coreJs],
    ["voice-reader-worker.js", vrWorker],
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
  assert.equal(parsedManifest.short_name, "Prosody Coach");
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
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(start >= 1 && end >= start && end <= lines.length, `invalid data-lines ${start}-${end} for ${src}`);
    const snippet = lines.slice(start - 1, end).join("\n").replace(/^\s*export\s+/, "");
    assert.doesNotThrow(
      () => new vm.Script(snippet),
      `show-code snippet ${src}:${start}-${end} must be syntactically balanced`,
    );
  }

  // _questions.json passes validateCritique with zero errors
  const critiquePath = join(DIR, "_questions.json");
  assert.ok(existsSync(critiquePath), "_questions.json must exist");
  const critiqueObj = JSON.parse(readFileSync(critiquePath, "utf8"));
  assert.deepEqual(validateCritique(critiqueObj), [], "_questions.json must pass validateCritique");

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w28-prosody-coach-wiring.json
  const thumbPath = join(ROOT, "showcases/thumbs/prosody-coach.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/prosody-coach.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000, "prosody-coach.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w28-prosody-coach-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w28-prosody-coach-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  assert.equal(wiring.slug, "prosody-coach");
  assert.equal(wiring.subdomain, "tone.webai.show");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(self), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "VOICE_COPILOT_FILE_HANDLERS");
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="audio"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  const actualSha = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, actualSha);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
});
