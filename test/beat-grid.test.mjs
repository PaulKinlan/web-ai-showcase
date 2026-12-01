// Comprehensive browser-free Node 22 unit & structural contract tests for
// /showcases/beat-grid/ (Signature Showcase #39: Beat Grid & Loop Slicer, subdomain beats.webai.show).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  aggregateLogitChunks,
  BASIC_PITCH_SIZE_MB,
  BEAT_THIS_ONNX_BYTES,
  BEAT_THIS_SIZE_MB,
  BORDER_SIZE,
  buildCueMarkersJson,
  buildLoopSlices,
  CHUNK_SIZE,
  computeDisplaySpectrogram,
  computeLogMelSpectrogram,
  computeWaveformEnvelope,
  deduplicatePeaks,
  encodeStandardMidi,
  encodeWav16BitMono,
  fftRadix2,
  formatTimeSec,
  FULL_PACK_SIZE_MB,
  getPresetById,
  GROOVE_PRESETS,
  MEL_FILTERBANK_BYTES,
  midiToName,
  N_BINS,
  N_MELS,
  parseWavBuffer,
  pickBasicPitchNotes,
  postprocessBeatLogits,
  quantizeNotesToBeatGrid,
  reflectPad,
  resampleLinear,
  rmsDb,
  SAMPLE_RATE,
  sanitizeLabelForExport,
  sliceAudioWithFade,
  splitSpectrogramChunks,
  synthesizeGroovePreset,
} from "../showcases/beat-grid/beat-grid-core.mjs";
import {
  isDisposedError,
  registerBeatGridWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/beat-grid/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/beat-grid");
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

// ── 1. Budgets, Procedural Grooves & Zero Committed Audio Files ─────────────

test("grounded budgets (~191.2 MB), deterministic procedural grooves, and zero committed audio files", () => {
  assert.equal(BEAT_THIS_ONNX_BYTES, 190649026);
  assert.equal(MEL_FILTERBANK_BYTES, 262656);
  assert.equal(BEAT_THIS_SIZE_MB, 190.91);
  assert.equal(BASIC_PITCH_SIZE_MB, 0.3);
  assert.equal(FULL_PACK_SIZE_MB, 191.21);
  assert.equal(SAMPLE_RATE, 22050);

  // Zero .wav/.mp3/.ogg/.flac/.m4a/.webm audio files committed inside showcases/beat-grid/
  const files = readdirSync(DIR);
  for (const f of files) {
    assert.doesNotMatch(f, /\.(wav|mp3|ogg|flac|m4a|webm)$/i, `must not commit audio fixture: ${f}`);
  }

  assert.equal(GROOVE_PRESETS.length, 4);
  assert.equal(getPresetById("missing").id, "house-120");

  for (const p of GROOVE_PRESETS) {
    const g1 = synthesizeGroovePreset(p.id);
    const g2 = synthesizeGroovePreset(p.id);
    assert.equal(g1.sampleRate, SAMPLE_RATE);
    assert.equal(g1.pcm.length, g2.pcm.length);
    assert.equal(g1.pcm[4096], g2.pcm[4096], `preset ${p.id} must be deterministic`);
    assert.ok(rmsDb(g1.pcm) > -26 && rmsDb(g1.pcm) < 0, `preset ${p.id} RMS out of range`);
  }
});

// ── 2. Exact Beat This! Log-Mel Spectrogram, Chunking & Postprocessing ──────

test("Beat This! STFT/log-mel, 1500-frame chunking/keep_first aggregation, and minimal peak picking", () => {
  const synth = synthesizeGroovePreset("house-120");
  // Identity-like test filterbank [513, 128]
  const fb = new Float32Array(N_BINS * N_MELS);
  for (let m = 0; m < N_MELS; m++) fb[(m + 2) * N_MELS + m] = 1.0;

  const { spect, nFrames, nMels } = computeLogMelSpectrogram(synth.pcm, fb);
  assert.equal(nMels, 128);
  assert.ok(nFrames >= 395 && nFrames <= 405, `expected ~401 frames for 8s @ 50fps, got ${nFrames}`);
  assert.ok(spect.every((v) => Number.isFinite(v) && v >= 0));

  // Verify reflectPad & radix-2 FFT
  const padded = reflectPad(new Float32Array([1, 2, 3, 4]), 2);
  assert.deepEqual(Array.from(padded), [3, 2, 1, 2, 3, 4, 3, 2]);
  const re = new Float32Array(256);
  const im = new Float32Array(256);
  for (let i = 0; i < 256; i++) re[i] = Math.sin((2 * Math.PI * 12 * i) / 256);
  fftRadix2(re, im);
  assert.ok(Math.hypot(re[12], im[12]) > 100);

  // Verify multi-window chunking + keep_first aggregation on a 2000-frame piece (> 30s)
  const longFrames = 2000;
  const longSpect = new Float32Array(longFrames * N_MELS);
  const { chunks, starts } = splitSpectrogramChunks(longSpect, longFrames, CHUNK_SIZE, BORDER_SIZE);
  assert.equal(chunks.length, 2);
  assert.equal(chunks[0].length, CHUNK_SIZE * N_MELS);
  assert.equal(starts[0], -BORDER_SIZE);

  // Chunk 0 emits logit +5, chunk 1 emits logit +9; overlap must keep_first (+5)
  const out0 = { beat: new Float32Array(CHUNK_SIZE).fill(5), downbeat: new Float32Array(CHUNK_SIZE).fill(1) };
  const out1 = { beat: new Float32Array(CHUNK_SIZE).fill(9), downbeat: new Float32Array(CHUNK_SIZE).fill(2) };
  const agg = aggregateLogitChunks([out0, out1], starts, longFrames, CHUNK_SIZE, BORDER_SIZE);
  assert.equal(agg.beat[100], 5);
  assert.equal(agg.beat[1400], 5, "keep_first must preserve chunk 0 in overlap");
  assert.equal(agg.beat[1990], 9, "chunk 1 must populate tail frames");

  // Deduplicate peaks + postprocessBeatLogits on synthetic 120 BPM 4/4 logits (every 25 frames = 0.5s)
  assert.deepEqual(deduplicatePeaks([10, 11, 35, 60]), [10.5, 35, 60]);
  const beatL = new Float32Array(400).fill(-8);
  const downL = new Float32Array(400).fill(-8);
  for (let b = 0; b < 16; b++) {
    const f = b * 25;
    beatL[f] = 9.0;
    if (f > 0) beatL[f - 1] = 2.0;
    if (f + 1 < 400) beatL[f + 1] = 2.0;
    if (b % 4 === 0) downL[f] = 10.0;
  }
  const post = postprocessBeatLogits(beatL, downL, 400, { durationSec: 8.0 });
  assert.equal(post.bpm, 120);
  assert.equal(post.beatsPerBar, 4);
  assert.equal(post.meterLabel, "4/4");
  assert.equal(post.downbeats.length, 4);
  assert.equal(post.bar1PhaseSec, 0);
});

// ── 3. MPC Loop Slicer, Basic Pitch MIDI Quantizer, WAV/MID/JSON Exports ────

test("MPC bar/beat loop slicing, Basic Pitch MIDI quantization, WAV/MID binary encoders, and OWASP JSON", () => {
  const beats = Array.from({ length: 16 }, (_, i) => +(i * 0.5).toFixed(4));
  const downbeats = [0, 2, 4, 6];

  const beatPads = buildLoopSlices(beats, downbeats, 8.0, "beat", 4);
  assert.equal(beatPads.length, 16);
  assert.equal(beatPads[0].label, "B1.1");
  assert.equal(beatPads[0].isDownbeat, true);
  assert.equal(beatPads[4].label, "B2.1");
  assert.equal(beatPads[4].startSec, 2);

  const barPads = buildLoopSlices(beats, downbeats, 8.0, "bar", 4);
  assert.equal(barPads.length, 4);
  assert.equal(barPads[0].startSec, 0);
  assert.equal(barPads[0].endSec, 2);

  // Synthetic Basic Pitch roll with 1 note near 0.51s (MIDI 60 = C4)
  const frames = 200;
  const keys = 88;
  const note = new Float32Array(frames * keys);
  const onset = new Float32Array(frames * keys);
  const keyIdx = 60 - 21;
  onset[44 * keys + keyIdx] = 0.88;
  for (let f = 44; f < 66; f++) note[f * keys + keyIdx] = 0.82;
  const picked = pickBasicPitchNotes({ note, onset, frames, keys, midiLow: 21, frameSec: 0.0116 });
  assert.equal(picked.length, 1);
  assert.equal(picked[0].name, "C4");
  assert.equal(midiToName(69), "A4");

  // Quantize to 1/4 beat grid -> snaps 0.5104s straight to 0.5000s
  const quantized = quantizeNotesToBeatGrid(picked, beats, 1);
  assert.equal(quantized[0].quantizedStartSec, 0.5);

  // Standard MIDI File Format 0 binary verification
  const mid = encodeStandardMidi(quantized, { bpm: 120, meterNumerator: 4, meterDenominator: 4 });
  assert.equal(Buffer.from(mid.subarray(0, 4)).toString("ascii"), "MThd");
  assert.equal(Buffer.from(mid.subarray(14, 18)).toString("ascii"), "MTrk");
  assert.equal(mid[mid.length - 3], 0xff);
  assert.equal(mid[mid.length - 2], 0x2f);
  assert.equal(mid[mid.length - 1], 0x00);

  // WAV slice + encode/parse round-trip + resampling + waveform/spectrogram
  const synth = synthesizeGroovePreset("boombap-92");
  const slice = sliceAudioWithFade(synth.pcm, 0, 1.0, SAMPLE_RATE, 4);
  assert.equal(slice.length, SAMPLE_RATE);
  assert.equal(slice[0], 0, "4ms fade-in prevents click at start");
  const wav = encodeWav16BitMono(slice, SAMPLE_RATE);
  const parsed = parseWavBuffer(wav.buffer.slice(wav.byteOffset, wav.byteOffset + wav.byteLength));
  assert.equal(parsed.sampleRate, SAMPLE_RATE);
  assert.equal(parsed.pcm.length, SAMPLE_RATE);
  assert.equal(resampleLinear(new Float32Array(44100), 44100, 22050).length, 22050);
  assert.equal(computeWaveformEnvelope(slice, 64).buckets, 64);
  assert.equal(computeDisplaySpectrogram(slice, { fftSize: 256, maxCols: 32, bins: 16 }).data.length, 512);
  assert.equal(formatTimeSec(65.42), "1:05.42");

  // OWASP formula-injection sanitization in Cue JSON export
  assert.equal(sanitizeLabelForExport("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0");
  assert.equal(sanitizeLabelForExport("+SUM(A1:A2)"), "'+SUM(A1:A2)");
  const cueJson = JSON.parse(
    buildCueMarkersJson({
      sourceLabel: "=EVIL.wav",
      durationSec: 8,
      analysis: { bpm: 120, meterLabel: "4/4", beatsPerBar: 4, bar1PhaseSec: 0, ibiJitterMs: 1.2, beats, downbeats },
      sliceMode: "beat",
      slices: beatPads,
      activeSlice: beatPads[0],
      quantizeDivision: 4,
      quantizedNotes: quantized,
      timings: { beatThisInferMs: 213, basicPitchMs: 170, nanCount: 0 },
      backend: "webgpu",
    }),
  );
  assert.equal(cueJson.schema, "webai.beat-grid.v1");
  assert.equal(cueJson.source, "'=EVIL.wav");
  assert.equal(cueJson.slicer.padCount, 16);
  assert.equal(cueJson.midi.noteCount, 1);
});

// ── 4. StageWorkerClient FIFO Queue, Dispose Lifecycle & WebMCP Tools ───────

test("StageWorkerClient FIFO queue, dispose lifecycle, and WebMCP tool registration/teardown", async () => {
  assert.ok(WORKER_URLS.beatThis.href.endsWith("/showcases/beat-grid/beat-this-worker.js"));
  assert.ok(WORKER_URLS.basicPitch.href.endsWith("/models/basic-pitch-transcription/worker.js"));

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "TestBeatThis",
    workerUrl: WORKER_URLS.beatThis,
    workerFactory: () => fakeWorker,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent loads must coalesce");
  fakeWorker.emit({ type: "ready", device: "webgpu", sessionMs: 500 });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "webgpu");
  assert.equal(r2.device, "webgpu");

  const req1 = client.request({ type: "analyze" });
  const req2 = client.request({ type: "analyze" });
  assert.equal(fakeWorker.posted.length, 2, "second request must queue behind first");
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, analysis: { bpm: 120 } });
  assert.equal((await req1).analysis.bpm, 120);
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
  const reg = registerBeatGridWebMcpTools(
    {
      getState: () => ({ presetId: "house-120", bpm: 120.2, padCount: 16 }),
      applyControls: (inp) => ({ ok: true, ...inp }),
      exportCuesJson: () => '{"schema":"webai.beat-grid.v1"}',
    },
    fakeCtx,
  );
  assert.deepEqual(reg.registered, [
    "inspect_beat_grid_state",
    "select_beat_grid_preset_or_slice",
    "export_beat_grid_cues",
  ]);
  assert.equal((await tools.get("inspect_beat_grid_state").execute()).bpm, 120.2);
  assert.equal((await tools.get("select_beat_grid_preset_or_slice").execute({ sliceMode: "bar" })).ok, true);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 5. Static Design-System, Pin Allowlist, Show-Code, Thumb & Wiring Gates ─

test("showcases/beat-grid static invariants: zero .innerHTML, zero hex, zero 999px, zero dashed, exact show-code, thumb & wiring", () => {
  const html = read("showcases/beat-grid/index.html");
  const css = read("showcases/beat-grid/styles.css");
  const appJs = read("showcases/beat-grid/app.js");
  const coreJs = read("showcases/beat-grid/beat-grid-core.mjs");
  const workerJs = read("showcases/beat-grid/beat-this-worker.js");
  const manifest = read("showcases/beat-grid/manifest.webmanifest");
  const iconSvg = read("showcases/beat-grid/icon.svg");

  // App-first ordering: workspace precedes tucked #engine-models and #about-code
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical route, beats.webai.show popover, ?standalone=1, declarative export dialog, shared loaders & show-code
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/beat-grid\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/beats\.webai\.show"/);
  assert.match(html, /<dialog id="exportDialog"[^>]*closedby="any"/);
  assert.match(html, /id="capBanner"/);
  assert.match(html, /id="beatCanvas"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Worker pins exact allowlisted onnxruntime-web 1.21.0; app/core stay CDN-free
  assert.match(workerJs, /onnxruntime-web@1\.21\.0\/dist\/ort\.webgpu\.min\.mjs/);
  assert.match(workerJs, /onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  for (const [name, src] of [["app.js", appJs], ["beat-grid-core.mjs", coreJs]]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not hardcode CDN URLs`);
  }

  // Zero @version: prose punctuation across code, HTML, and wiring report
  const wiringRaw = read("reports/w28-beat-grid-wiring.json");
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["beat-grid-core.mjs", coreJs],
    ["beat-this-worker.js", workerJs],
    ["w28-beat-grid-wiring.json", wiringRaw],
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
  for (const [name, src] of [["app.js", appJs], ["beat-grid-core.mjs", coreJs], ["beat-this-worker.js", workerJs]]) {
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
    ["beat-grid-core.mjs", coreJs],
    ["beat-this-worker.js", workerJs],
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
    ["beat-grid-core.mjs", coreJs],
    ["beat-this-worker.js", workerJs],
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed borders, zero 999px pills, zero --ok/--err, mandatory [hidden] rule & 44px range sliders
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill bloat");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
  assert.match(css, /input\[type="range"\][\s\S]*?min-block-size:\s*44px/);

  // Valid PWA manifest with audio/* file_handlers & local SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Beat Grid Slicer");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["audio/wav"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file with valid data-lines bounds & balanced JS syntax
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.ok(panels.length >= 5 && panels.length <= 6, `expected 5-6 show-code panels, got ${panels.length}`);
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

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w28-beat-grid-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/beat-grid.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/beat-grid.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000, "beat-grid.webp must be a real captured image");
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
  assert.equal(
    wiring.workerSubdomainEntry.permissionsPolicy,
    "camera=(), microphone=(self), geolocation=()",
  );
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "AUDIO_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "beats.webai.show");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 7);
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="audio"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/beat-grid\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:beat-grid");

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/beat-grid/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
