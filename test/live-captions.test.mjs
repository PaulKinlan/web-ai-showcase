// Comprehensive browser-free unit & structural contract tests for
// /showcases/live-captions/ (Signature Showcase #50: Live Diarizer & 88-Language Punctuator,
// standalone PWA: captions.webai.show).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  applyTruecase,
  buildCartridgeAudio,
  buildSlaneyMelFilters,
  computeWaveformEnvelope,
  countNonFinite,
  decodeDiarizationTurns,
  decodePunctuationFromProbs,
  exportCaptionsJson,
  exportCaptionsMarkdown,
  exportCaptionsSrt,
  exportCaptionsVtt,
  extractNemotronMel,
  fftRadix2,
  formatSrtTimestamp,
  formatTimeSec,
  formatVttTimestamp,
  getCartridgeById,
  LEDGERED_AUDIO_CLIPS,
  lowerKeepLen,
  markForScript,
  MOONSHINE_SIZE_MB,
  MULTILINGUAL_SAMPLES,
  NEMOTRON_NUM_MELS,
  NEMOTRON_NUM_SPEAKERS,
  NEMOTRON_SIZE_MB,
  normalizeAsrToRawStream,
  parseWavBuffer,
  PUNCTUATOR_SIZE_MB,
  resampleTo16k,
  SAMPLE_RATE,
  sanitizeFormulaCell,
  stripPunctuationMarks,
  STUDIO_CARTRIDGES,
  TOTAL_PACK_SIZE_MB,
} from "../showcases/live-captions/live-captions-core.mjs";
import {
  isDisposedError,
  registerLiveCaptionsWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/live-captions/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/live-captions");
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

// ── 1. Budgets, Ledgered Audio Clips & Deterministic Cartridge Synthesis ─────

test("grounded decimal MB budgets, strictly ledgered repo WAVs, and deterministic 3-speaker synthesis", () => {
  assert.equal(NEMOTRON_SIZE_MB, 83.13);
  assert.equal(PUNCTUATOR_SIZE_MB, 302.85);
  assert.equal(MOONSHINE_SIZE_MB, 28.2);
  assert.equal(TOTAL_PACK_SIZE_MB, 414.18);
  assert.equal(STUDIO_CARTRIDGES.length, 4);
  assert.equal(MULTILINGUAL_SAMPLES.length, 7);
  assert.equal(getCartridgeById("unknown").id, "executive-briefing");

  for (const clip of Object.values(LEDGERED_AUDIO_CLIPS)) {
    assert.ok(clip.path.startsWith("../../models/"), `must reuse ledgered clip: ${clip.path}`);
    assert.ok(existsSync(resolve(DIR, clip.path)), `missing ledgered clip: ${clip.path}`);
  }

  // Parse actual ledgered repo WAVs directly in Node and verify deterministic mixing
  const loadClip = (rel) => {
    const buf = readFileSync(resolve(DIR, rel));
    return parseWavBuffer(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)).pcm;
  };
  const clips = {
    jfk: loadClip(LEDGERED_AUDIO_CLIPS.jfk.path),
    ted: loadClip(LEDGERED_AUDIO_CLIPS.ted.path),
    libri: loadClip(LEDGERED_AUDIO_CLIPS.libri.path),
  };

  const c1 = buildCartridgeAudio("executive-briefing", clips);
  const c2 = buildCartridgeAudio("executive-briefing", clips);
  assert.equal(c1.pcm.length, 12 * SAMPLE_RATE);
  assert.equal(c1.pcm[24000], c2.pcm[24000], "mixing must be deterministic");
  assert.equal(countNonFinite(c1.pcm), 0);

  const cCross = buildCartridgeAudio("crosstalk-interview", clips);
  assert.equal(cCross.pcm.length, 10 * SAMPLE_RATE);
  assert.equal(cCross.expectedSpeakers, 2);

  const env = computeWaveformEnvelope(c1.pcm, 180);
  assert.equal(env.buckets, 180);
  assert.ok(env.peaks.some((v) => v > 0.2));

  // Resampling sanity
  const hi = new Float32Array(4800);
  assert.equal(resampleTo16k(hi, 48000).length, 1600);
  assert.equal(formatTimeSec(72.3), "1:12.3");
});

// ── 2. Exact NemotronAsrStreamingFeatureExtractor (128-bin Slaney Log-Mel) ───

test("Nemotron 128-bin Slaney log-mel extractor and radix-2 FFT produce exact finite tensors", () => {
  const re = new Float32Array(512);
  const im = new Float32Array(512);
  for (let i = 0; i < 512; i++) re[i] = Math.sin((2 * Math.PI * 32 * i) / 512);
  fftRadix2(re, im);
  assert.ok(Math.hypot(re[32], im[32]) > 200);

  const filters = buildSlaneyMelFilters(512, 128, 16000);
  assert.equal(filters.length, 128 * 257);
  assert.equal(countNonFinite(filters), 0);

  // 1.0s synthetic 440 Hz tone -> exactly 100 frames x 128 mels
  const tone = new Float32Array(SAMPLE_RATE);
  for (let i = 0; i < tone.length; i++) tone[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE);
  const mel = extractNemotronMel(tone);
  assert.equal(mel.nFrames, 100);
  assert.equal(mel.nMels, NEMOTRON_NUM_MELS);
  assert.equal(mel.feats.length, 100 * 128);
  assert.equal(countNonFinite(mel.feats), 0);

  // Silence should produce bounded log(2^-24) ~ -16.6355
  const silenceMel = extractNemotronMel(new Float32Array(3200));
  assert.equal(silenceMel.nFrames, 20);
  assert.ok(silenceMel.feats[0] < -16.5 && silenceMel.feats[0] > -16.7);
});

// ── 3. Multi-Speaker Turn Decoding, Overlap Detection & Talk-Time Analytics ──

test("decodeDiarizationTurns decodes arrival-order speakers, overlaps, and talk-time share", () => {
  const frames = 1000; // 10.0s @ 10 ms/frame
  const probs = new Float32Array(frames * NEMOTRON_NUM_SPEAKERS);

  // Speaker 0: 0.2s–4.0s and 7.2s–9.6s; Speaker 1: 3.4s–7.0s (0.6s overlap 3.4s–4.0s)
  for (let f = 20; f < 400; f++) probs[f * 8 + 0] = 0.92;
  for (let f = 340; f < 700; f++) probs[f * 8 + 1] = 0.88;
  for (let f = 720; f < 960; f++) probs[f * 8 + 0] = 0.95;

  const decoded = decodeDiarizationTurns(probs, frames, 8, { threshold: 0.45 });
  assert.deepEqual(decoded.activeSpeakers, [0, 1]);
  assert.equal(decoded.turns.length, 3);
  assert.equal(decoded.turns[0].speaker, 0);
  assert.equal(decoded.turns[1].speaker, 1);
  assert.equal(decoded.turns[2].speaker, 0);
  assert.equal(decoded.overlaps.length, 1);
  assert.ok(decoded.analytics.overlapSec >= 0.55 && decoded.analytics.overlapSec <= 0.65);
  assert.equal(decoded.turns[0].hasOverlap, true);
  assert.equal(decoded.turns[1].hasOverlap, true);
  assert.equal(decoded.turns[2].hasOverlap, false);
  assert.equal(decoded.analytics.speakers.length, 2);
  assert.equal(decoded.analytics.speakers[0].turnCount, 2);
  assert.equal(decoded.analytics.speakers[1].turnCount, 1);
});

// ── 4. Horizon-Labs 88-Language Truecasing, Script Marks & Beta Decoding ─────

test("Horizon-Labs truecasing, script-native marks, boundary beta decoding, and exporters", () => {
  assert.equal(stripPunctuationMarks("Hello, world! Pi is 3.14 at 10:30."), "Hello world Pi is 3.14 at 10:30");
  assert.equal(normalizeAsrToRawStream("Hello, WORLD!"), "hello world");
  assert.equal(lowerKeepLen("NASA"), "nasa");
  assert.equal(applyTruecase("london", "Cap"), "London");
  assert.equal(applyTruecase("nasa", "UPPER"), "NASA");
  assert.equal(markForScript(".", "好"), "。");
  assert.equal(markForScript("?", "吗"), "？");
  assert.equal(markForScript(".", "ह"), "।");
  assert.equal(markForScript("?", "ت"), "؟");
  assert.equal(markForScript("-", "word"), " -");

  // Build synthetic 18-class probability vectors for "hello world how are you"
  const id2label = {
    0: "0|lower", 1: "0|Cap", 2: "0|UPPER",
    3: ".|lower", 4: ".|Cap", 5: ".|UPPER",
    6: ",|lower", 7: ",|Cap", 8: ",|UPPER",
    9: "?|lower", 10: "?|Cap", 11: "?|UPPER",
    12: "-|lower", 13: "-|Cap", 14: "-|UPPER",
    15: ":|lower", 16: ":|Cap", 17: ":|UPPER",
  };
  const mkProbs = (hotIdx, altIdx = 0, hotVal = 0.85) => {
    const p = new Array(18).fill(0.005);
    p[altIdx] = 1 - hotVal - 0.08;
    p[hotIdx] = hotVal;
    return p;
  };
  const text = "hello world i live";
  const entries = [
    { start: 0, end: 5, rawWord: "hello", probs: mkProbs(1), margin: 4.1, top3: [] }, // 0|Cap
    { start: 6, end: 11, rawWord: "world", probs: mkProbs(6, 3, 0.52), margin: 0.3, top3: [] }, // ,|lower vs .|lower
    { start: 12, end: 13, rawWord: "i", probs: mkProbs(1, 0, 0.90), margin: 4.8, top3: [] }, // 0|Cap
    { start: 14, end: 18, rawWord: "live", probs: mkProbs(3), margin: 3.5, top3: [] }, // .|lower
  ];
  const d1 = decodePunctuationFromProbs(text, entries, id2label, { beta: 1.0 });
  assert.equal(d1.restoredText, "Hello world, I live.");
  assert.equal(d1.punctEdits, 2);
  assert.equal(d1.caseEdits, 2);

  // Lowering beta resolves comma+Cap conflict into period
  const dBeta = decodePunctuationFromProbs(text, entries, id2label, { beta: 0.4 });
  assert.equal(dBeta.restoredText, "Hello world. I live.");

  // Exporters (.SRT, .VTT, .MD, OWASP-safe .JSON)
  assert.equal(formatSrtTimestamp(65.432), "00:01:05,432");
  assert.equal(formatVttTimestamp(65.432), "00:01:05.432");
  assert.equal(sanitizeFormulaCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");

  const caps = [
    {
      id: "turn-1",
      speaker: 0,
      startSec: 0.1,
      endSec: 3.4,
      hasOverlap: false,
      meanProb: 0.91,
      peakProb: 0.99,
      rawText: "hello world",
      restoredText: "Hello, world.",
      punctEdits: 2,
      caseEdits: 1,
      avgConfidence: 0.92,
    },
  ];
  const names = { 0: "=Moderator" };
  const srt = exportCaptionsSrt(caps, { 0: "Moderator" });
  assert.match(srt, /00:00:00,100 --> 00:00:03,400/);
  assert.match(srt, /Moderator: Hello, world\./);

  const vtt = exportCaptionsVtt(caps, { 0: "Moderator" });
  assert.match(vtt, /^WEBVTT/);
  assert.match(vtt, /<v Moderator>Hello, world\./);

  const md = exportCaptionsMarkdown({
    captions: caps,
    speakerNames: { 0: "Moderator" },
    analytics: { speakers: [{ speaker: 0, talkSec: 3.3, sharePct: 100, turnCount: 1 }] },
  });
  assert.match(md, /Speaker Talk-Time Analytics/);
  assert.match(md, /\*\*Moderator\*\*/);

  const parsedJson = JSON.parse(
    exportCaptionsJson({
      cartridgeId: "executive-briefing",
      sourceLabel: "=Injected",
      durationSec: 12,
      threshold: 0.45,
      beta: 1.0,
      captions: caps,
      speakerNames: names,
    }),
  );
  assert.equal(parsedJson.schema, "webai.live-captions.v1");
  assert.equal(parsedJson.source.label, "'=Injected");
  assert.equal(parsedJson.turns[0].speakerName, "'=Moderator");
});

// ── 5. StageWorkerClient FIFO Queue, Dispose Lifecycle & WebMCP Tools ───────

test("StageWorkerClient FIFO queue, dispose teardown, and WebMCP registration", async () => {
  assert.ok(WORKER_URLS.diarizer.href.endsWith("/showcases/live-captions/diarizer-worker.js"));
  assert.ok(WORKER_URLS.punctuator.href.endsWith("/showcases/live-captions/punctuator-worker.js"));
  assert.ok(WORKER_URLS.asr.href.endsWith("/models/moonshine-tiny/worker.js"));

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "TestDiarizer",
    workerUrl: WORKER_URLS.diarizer,
    workerFactory: () => fakeWorker,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1);
  fakeWorker.emit({ type: "ready", device: "wasm" });
  assert.equal((await Promise.all([p1, p2]))[0].device, "wasm");

  const r1 = client.request({ type: "diarize" });
  const r2 = client.request({ type: "diarize" });
  assert.equal(fakeWorker.posted.length, 2);
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, probs: new Float32Array(8) });
  assert.equal((await r1).probs.length, 8);
  assert.equal(fakeWorker.posted.length, 3);

  const dp = client.dispose("released");
  await assert.rejects(r2, (err) => isDisposedError(err));
  await dp;
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  const tools = new Map();
  let aborted = false;
  const reg = registerLiveCaptionsWebMcpTools(
    {
      getState: () => ({ activeSpeakers: 3 }),
      applyControls: (inp) => ({ ok: true, ...inp }),
      exportArtifact: () => "WEBVTT\n",
    },
    {
      registerTool(def, { signal }) {
        tools.set(def.name, def);
        signal.addEventListener("abort", () => {
          aborted = true;
        });
      },
    },
  );
  assert.deepEqual(reg.registered, [
    "inspect_captions_telemetry",
    "set_captions_controls",
    "export_captions_artifact",
  ]);
  assert.equal((await tools.get("inspect_captions_telemetry").execute()).activeSpeakers, 3);
  assert.equal((await tools.get("export_captions_artifact").execute({ format: "vtt" })), "WEBVTT\n");
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, Show-Code, Thumbnail, Wiring & Critique Gates ──

test("showcases/live-captions static invariants: zero .innerHTML, zero hex, zero 999px/dashed, balanced show-code, thumb & wiring", () => {
  const html = read("showcases/live-captions/index.html");
  const css = read("showcases/live-captions/styles.css");
  const appJs = read("showcases/live-captions/app.js");
  const coreJs = read("showcases/live-captions/live-captions-core.mjs");
  const diarWorker = read("showcases/live-captions/diarizer-worker.js");
  const punctWorker = read("showcases/live-captions/punctuator-worker.js");
  const manifest = read("showcases/live-captions/manifest.webmanifest");
  const iconSvg = read("showcases/live-captions/icon.svg");

  // App-first layout: workspace -> tucked engine -> about & code
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Required modern-web & shared shell hooks
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/live-captions\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/captions\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /<dialog id="exportDialog"[^>]*closedby="any"/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // App/core stay CDN-free; punctuator uses shared ../../lib/webai.js; diarizer uses ORT 1.31.0
  assert.match(punctWorker, /import \{ TRANSFORMERS_URL \} from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(diarWorker, /onnxruntime-web@1\.31\.0-dev\.20260914-8d85527a0/);
  for (const [name, src] of [["app.js", appJs], ["live-captions-core.mjs", coreJs]]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not hardcode CDN URLs`);
  }

  // Zero @version: prose punctuation anywhere
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["live-captions-core.mjs", coreJs],
    ["diarizer-worker.js", diarWorker],
    ["punctuator-worker.js", punctWorker],
  ]) {
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+[^"'\s/]*:/, `${name} must not contain @version: prose punctuation`);
    assert.doesNotMatch(src, /\.(?:innerHTML|outerHTML)\b|insertAdjacentHTML\b/, `${name} must not use unsafe HTML sinks`);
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
    ["live-captions-core.mjs", coreJs],
    ["diarizer-worker.js", diarWorker],
    ["punctuator-worker.js", punctWorker],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage pattern in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero raw hex literals anywhere in showcase assets
  for (const [name, src] of [
    ["styles.css", css],
    ["index.html", html],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["live-captions-core.mjs", coreJs],
    ["diarizer-worker.js", diarWorker],
    ["punctuator-worker.js", punctWorker],
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed borders, zero 999px/9999px pills, zero --ok/--err, global [hidden] rule
  assert.doesNotMatch(css, /\bdashed\b/i);
  assert.doesNotMatch(css, /\b9999?px\b/);
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/);
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest + icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["audio/wav"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel has exact bounds & balanced JS syntax via vm.Script
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.ok(panels.length >= 6, `expected >= 6 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code target missing: ${src}`);
    const lines = readFileSync(abs, "utf8").split("\n");
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(start >= 1 && end >= start && end <= lines.length, `invalid bounds ${start}-${end} for ${src}`);
    const snippet = lines.slice(start - 1, end).join("\n").replace(/^\s*export\s+/, "");
    assert.doesNotThrow(
      () => new vm.Script(snippet),
      `show-code snippet ${src}:${start}-${end} must be syntactically balanced`,
    );
  }

  // Live-captured 1080x720 WebP thumbnail + wiring artifact reconciliation
  const thumbPath = join(ROOT, "showcases/thumbs/live-captions.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/live-captions.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000);
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w29-captions-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w29-captions-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(wiring.workerSubdomainEntry.host, "captions.webai.show");
  assert.equal(
    wiring.workerSubdomainEntry.permissionsPolicy,
    "camera=(), microphone=(self), geolocation=()",
  );
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "VOICE_COPILOT_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "captions.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="audio"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.doesNotMatch(wiring.showcasesIndexCardHtml, /@\d+\.\d+\.\d+:/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:live-captions");

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/live-captions/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
