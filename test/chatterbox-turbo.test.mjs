// Comprehensive browser-free unit, lifecycle, audio DSP, STFT spectrogram, WER alignment,
// static design-system, isolated 4.3.2 pin, vm.Script show-code, and schema contract tests
// for models/chatterbox-turbo/ (ResembleAI Chatterbox Turbo + Silero VAD + Moonshine Tiny).
// Node 22 ONLY (zero Deno), network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

import {
  addGaussianNoiseSnr,
  applyTelephoneBandpass,
  ARCHITECTURE,
  ASR_SAMPLE_RATE,
  buildSrtFromSegments,
  CATALOGUE_SIZE_MB,
  COMBINED_PIPELINE_MB,
  computeAudioStats,
  computeLogSpectrogram,
  computeRoundTripWer,
  computeWaveformPeaks,
  countNonFinite,
  deriveCleanSpeechWindow,
  encodeWavPcm16,
  EOS_TOKEN_ID,
  escapeCsvCell,
  EXPRESSIVENESS_PRESETS,
  extractParalinguisticTags,
  fftRadix2,
  formatExportCsv,
  formatExportJson,
  formatSrtTimestamp,
  formatTimecode,
  getReferenceClip,
  getScriptPreset,
  GRAPH_BREAKDOWN,
  HIDDEN_SIZE,
  insertTagAtCursor,
  LICENSE_NAME,
  MODEL_COMMIT,
  MODEL_TYPE,
  MOONSHINE_TINY_REPO,
  MOONSHINE_TINY_SIZE_MB,
  MULTIMODEL_SCRIPTS,
  NAME,
  normalizeWordsForWer,
  NUM_HEADS,
  NUM_LAYERS,
  NUM_PARAMS_M,
  ONNX_REPO,
  OVERVIEW_PROMPTS,
  PARALINGUISTIC_TAGS,
  parseWavToMono,
  Q4_GRAPH_BYTES,
  Q4_SIZE_MB,
  Q4F16_CONFIG_BYTES,
  Q4F16_FULL_TRANSFER_MB,
  Q4F16_GRAPH_BYTES,
  Q4F16_SIZE_MB,
  Q4F16_TOTAL_BYTES,
  REFERENCE_CLIPS,
  resampleLinear,
  SAMPLE_RATE,
  sanitizePcm,
  SCRIPT_PRESETS,
  SILERO_VAD_REPO,
  SILERO_VAD_SIZE_MB,
  SLUG,
  SPEECH_VOCAB_SIZE,
  stitchScriptTakes,
  stripParalinguisticTags,
  TASK,
  trimAudioWindow,
  UPSTREAM_MODEL,
  VAD_SAMPLE_RATE,
  WILD_BASE_PROMPT,
  WILD_STRESS_CASES,
  WILD_TAG_BURST_PROMPT,
} from "../models/chatterbox-turbo/chatterbox-core.mjs";
import {
  CHATTERBOX_WORKER_URL,
  ChatterboxEngine,
  isDisposedError,
  MOONSHINE_TINY_WORKER_URL,
  MoonshineTinyStageClient,
  resolveReferenceClipUrl,
  SILERO_VAD_WORKER_URL,
  SileroVadStageClient,
  yieldToMain,
} from "../models/chatterbox-turbo/chatterbox.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/chatterbox-turbo");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function blankNonScript(src) {
  const keep = new Uint8Array(src.length);
  const re = /<script\b[^>]*>([\s\S]*?)<\/script\s*>/gi;
  let m;
  while ((m = re.exec(src))) {
    if (m[1].length === 0) continue;
    const start = m.index + m[0].indexOf(m[1]);
    for (let i = start; i < start + m[1].length; i++) keep[i] = 1;
  }
  return src.split("").map((ch, i) => (keep[i] || ch === "\n" ? ch : " ")).join("");
}

function blankStringsAndComments(src) {
  const out = src.split("");
  const n = src.length;
  let i = 0;
  while (i < n) {
    const ch = src[i];
    if (ch === "/" && src[i + 1] === "/") {
      while (i < n && src[i] !== "\n") out[i++] = " ";
    } else if (ch === "/" && src[i + 1] === "*") {
      while (i < n && !(src[i] === "*" && src[i + 1] === "/")) {
        if (src[i] !== "\n") out[i] = " ";
        i++;
      }
      for (let k = 0; k < 2 && i < n; k++, i++) if (src[i] !== "\n") out[i] = " ";
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const quote = ch;
      i++;
      while (i < n && src[i] !== quote) {
        if (quote !== "`" && src[i] === "\n") break;
        if (src[i] !== "\n") out[i] = " ";
        i++;
        if (src[i - 1] === "\\" && i < n) {
          if (src[i] !== "\n") out[i] = " ";
          i++;
        }
      }
      i++;
    } else {
      i++;
    }
  }
  return out.join("");
}

function createFakeWorker() {
  const listeners = new Map();
  return {
    posted: [],
    terminated: false,
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      listeners.get(type)?.delete(fn);
    },
    postMessage(msg, transfer = []) {
      this.posted.push({ msg, transfer });
    },
    terminate() {
      this.terminated = true;
    },
    emit(type, evt) {
      for (const fn of listeners.get(type) || []) fn(evt);
    },
  };
}

// ── 1. Grounded Metadata, Byte Sums & Ledgered Audio Reuse ───────────────────

test("grounded HF metadata, exact 4-graph q4f16 byte sum, reused ledgered WAVs, and preset registries", () => {
  assert.equal(SLUG, "chatterbox-turbo");
  assert.equal(NAME, "chatterbox-turbo");
  assert.equal(UPSTREAM_MODEL, "ResembleAI/chatterbox-turbo");
  assert.equal(ONNX_REPO, "ResembleAI/chatterbox-turbo-ONNX");
  assert.equal(MODEL_COMMIT, "d21799bd0354adb85e348b8a0442a8405110a2cf");
  assert.equal(TASK, "text-to-speech");
  assert.equal(ARCHITECTURE, "ChatterboxModel");
  assert.equal(MODEL_TYPE, "chatterbox");
  assert.equal(LICENSE_NAME, "MIT");
  assert.equal(NUM_PARAMS_M, 350);
  assert.equal(NUM_LAYERS, 24);
  assert.equal(NUM_HEADS, 16);
  assert.equal(HIDDEN_SIZE, 1024);
  assert.equal(SPEECH_VOCAB_SIZE, 6563);
  assert.equal(EOS_TOKEN_ID, 6562);
  assert.equal(SAMPLE_RATE, 24000);
  assert.equal(VAD_SAMPLE_RATE, 16000);
  assert.equal(ASR_SAMPLE_RATE, 16000);

  const graphSum = GRAPH_BREAKDOWN.reduce((acc, g) => acc + g.q4f16Bytes, 0);
  assert.equal(graphSum, Q4F16_GRAPH_BYTES);
  assert.equal(Q4F16_GRAPH_BYTES, 561_806_478);
  assert.equal(Q4F16_TOTAL_BYTES, Q4F16_GRAPH_BYTES + Q4F16_CONFIG_BYTES);
  assert.equal(Q4F16_SIZE_MB, 561.81);
  assert.equal(Q4F16_FULL_TRANSFER_MB, 565.37);
  assert.equal(CATALOGUE_SIZE_MB, 561.8);
  assert.equal(Q4_GRAPH_BYTES, 721_357_236);
  assert.equal(Q4_SIZE_MB, 721.36);

  assert.equal(SILERO_VAD_REPO, "onnx-community/silero-vad");
  assert.equal(SILERO_VAD_SIZE_MB, 2.2);
  assert.equal(MOONSHINE_TINY_REPO, "onnx-community/moonshine-tiny-ONNX");
  assert.equal(MOONSHINE_TINY_SIZE_MB, 28.2);
  assert.equal(COMBINED_PIPELINE_MB, 592.2);

  assert.equal(PARALINGUISTIC_TAGS.length, 8);
  assert.equal(OVERVIEW_PROMPTS.length, 3);
  assert.equal(EXPRESSIVENESS_PRESETS.length, 6);
  assert.equal(SCRIPT_PRESETS.length, 3);
  assert.equal(WILD_STRESS_CASES.length, 5);
  assert.equal(MULTIMODEL_SCRIPTS.length, 3);
  assert.ok(WILD_BASE_PROMPT.length > 20);
  assert.ok(extractParalinguisticTags(WILD_TAG_BURST_PROMPT).length >= 4);

  // All reference clips strictly reuse existing ledgered WAVs in sibling model dirs
  assert.equal(REFERENCE_CLIPS.length, 3);
  for (const clip of REFERENCE_CLIPS) {
    assert.ok(clip.relPath.startsWith("../"), `must reuse sibling ledgered WAV: ${clip.relPath}`);
    const absPath = fileURLToPath(resolveReferenceClipUrl(clip));
    assert.equal(fs.existsSync(absPath), true, `missing ledgered WAV: ${absPath}`);
  }
  assert.equal(getReferenceClip("missing").id, REFERENCE_CLIPS[0].id);
  assert.equal(getScriptPreset("missing").id, SCRIPT_PRESETS[0].id);

  // Worker URLs exist on disk
  for (const url of [CHATTERBOX_WORKER_URL, SILERO_VAD_WORKER_URL, MOONSHINE_TINY_WORKER_URL]) {
    assert.equal(fs.existsSync(fileURLToPath(url)), true, `missing worker: ${url.href}`);
  }
});

// ── 2. Paralinguistic Tag, Audio DSP, STFT Spectrogram, Perturbation & WER ───

test("paralinguistic tags, WAV codec, resampling, noise SNR, bandpass, FFT/STFT, stitching, SRT, WER & OWASP CSV/JSON", () => {
  const sample = "Lights up [sigh] on pier four, [chuckle] check the bell!";
  assert.deepEqual(extractParalinguisticTags(sample), ["[sigh]", "[chuckle]"]);
  assert.equal(stripParalinguisticTags(sample), "Lights up on pier four, check the bell!");

  const ins = insertTagAtCursor("Hello world.", "[laugh]", 5, 5);
  assert.equal(ins.text, "Hello [laugh] world.");
  assert.equal(ins.cursor, 13);

  // Generate 1.0 s 440 Hz tone at 24 kHz
  const tone = new Float32Array(SAMPLE_RATE);
  for (let i = 0; i < tone.length; i++) {
    tone[i] = Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE) * 0.5;
  }
  const stats = computeAudioStats(tone, SAMPLE_RATE);
  assert.equal(stats.nan, 0);
  assert.equal(stats.finite, true);
  assert.ok(stats.rms > 0.3 && stats.peak <= 0.5001);

  assert.equal(countNonFinite(new Float32Array([0.1, Number.NaN, Infinity])), 2);
  const san = sanitizePcm(new Float32Array([2.5, Number.NaN, -2.5]));
  assert.equal(san.nonFiniteCount, 1);
  assert.deepEqual([...san.pcm], [1, 0, -1]);

  // Encode -> parse WAV round-trip (24 kHz -> 16 kHz)
  const wavBuf = encodeWavPcm16(tone, SAMPLE_RATE);
  assert.equal(wavBuf.byteLength, 44 + SAMPLE_RATE * 2);
  const decoded16k = parseWavToMono(wavBuf, VAD_SAMPLE_RATE);
  assert.equal(decoded16k.sampleRate, VAD_SAMPLE_RATE);
  assert.equal(decoded16k.pcm.length, VAD_SAMPLE_RATE);

  const up24k = resampleLinear(decoded16k.pcm, VAD_SAMPLE_RATE, SAMPLE_RATE);
  assert.equal(up24k.length, SAMPLE_RATE);

  const trimmed = trimAudioWindow(tone, SAMPLE_RATE, 0.2, 0.7);
  assert.ok(trimmed.length >= 11990 && trimmed.length <= 12010);

  const win = deriveCleanSpeechWindow(
    [
      { start: 0.35, end: 2.1 },
      { start: 2.4, end: 4.8 },
      { start: 6.2, end: 9.5 },
    ],
    11.0,
    5.0,
  );
  assert.equal(win.startSec, 0.35);
  assert.equal(win.endSec, 4.8);
  assert.equal(win.speechCount, 3);

  // Noise SNR & bandpass perturbations stay finite and distinct
  const noisy = addGaussianNoiseSnr(tone, 10, 2026);
  assert.equal(noisy.length, tone.length);
  assert.equal(countNonFinite(noisy), 0);
  const bp = applyTelephoneBandpass(noisy, SAMPLE_RATE);
  assert.equal(bp.length, tone.length);
  assert.equal(countNonFinite(bp), 0);

  // Radix-2 FFT & log spectrogram detect ~440 Hz tone centroid cleanly
  const re = new Float32Array([1, 0, 0, 0]);
  const im = new Float32Array(4);
  fftRadix2(re, im);
  assert.ok(Math.abs(re[0] - 1) < 1e-5 && Math.abs(re[2] - 1) < 1e-5);

  const spec = computeLogSpectrogram(tone, { sampleRate: SAMPLE_RATE, fftSize: 512, maxFrames: 32, maxBins: 64 });
  assert.equal(spec.frames, 32);
  assert.equal(spec.bins, 64);
  assert.ok(spec.centroidHz >= 380 && spec.centroidHz <= 520, `expected centroid ~440 Hz, got ${spec.centroidHz}`);
  assert.equal(computeWaveformPeaks(tone, 40).length, 40);

  // Stitching & SRT export
  const stitched = stitchScriptTakes(
    [
      { lineId: "l1", speaker: "HOST", text: "Hello [chuckle] world.", pcm: new Float32Array(SAMPLE_RATE), rtf: 0.24, cachedSpeaker: false },
      { lineId: "l2", speaker: "HOST", text: "Second line.", pcm: new Float32Array(SAMPLE_RATE / 2), rtf: 0.22, cachedSpeaker: true },
    ],
    SAMPLE_RATE,
    0.5,
  );
  assert.equal(stitched.segments.length, 2);
  assert.equal(stitched.durationSec, 2.0);
  assert.equal(formatTimecode(65.4), "01:05.4");
  assert.equal(formatSrtTimestamp(65.432), "00:01:05,432");
  const srt = buildSrtFromSegments(stitched.segments);
  assert.match(srt, /1\n00:00:00,000 --> 00:00:01,000\nHOST: Hello world\./);
  assert.match(srt, /2\n00:00:01,500 --> 00:00:02,000\nHOST: Second line\./);

  // Round-trip WER / CER alignment
  assert.deepEqual(normalizeWordsForWer("Wait! [chuckle] It's clear."), ["wait", "it's", "clear"]);
  const werPerfect = computeRoundTripWer("Clear skies [sigh] tonight.", "clear skies tonight");
  assert.equal(werPerfect.wer, 0);
  assert.equal(werPerfect.wordAccuracyPct, 100);
  assert.equal(werPerfect.matches, 3);

  const werSub = computeRoundTripWer("The coastal weather station", "The local weather station");
  assert.equal(werSub.substitutions, 1);
  assert.equal(werSub.werPct, 25);
  assert.equal(werSub.alignment.find((a) => a.op === "sub")?.hyp, "local");

  // OWASP formula-safe CSV & JSON
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell(" +1+2"), "' +1+2");
  assert.equal(escapeCsvCell("\t@SUM"), "'\t@SUM");
  assert.equal(formatExportCsv([{ a: "=x", b: "ok" }], ["a", "b"]), "a,b\r\n'=x,ok\r\n");

  const json = JSON.parse(formatExportJson({ rtf: 0.24 }));
  assert.equal(json.onnxRepo, "ResembleAI/chatterbox-turbo-ONNX");
  assert.equal(json.license, "MIT");
});

// ── 3. FIFO Worker Clients Lifecycle (Chatterbox, Silero VAD, Moonshine) ────

test("ChatterboxEngine, SileroVadStageClient, and MoonshineTinyStageClient enforce coalesced load, FIFO, and err.isDisposed", async () => {
  const cbWorkers = [];
  const cb = new ChatterboxEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      cbWorkers.push(w);
      return w;
    },
  });

  const l1 = cb.load();
  const l2 = cb.load();
  assert.equal(cbWorkers.length, 1);
  assert.equal(cbWorkers[0].posted.filter((x) => x.msg.type === "load").length, 1);

  cbWorkers[0].emit("error", { message: "WebGPU adapter lost" });
  await assert.rejects(l1, /WebGPU adapter lost/);
  await assert.rejects(l2, /WebGPU adapter lost/);
  assert.equal(cbWorkers[0].terminated, true);

  const retry = cb.load();
  assert.equal(cbWorkers.length, 2);
  const loadMsg = cbWorkers[1].posted.find((x) => x.msg.type === "load");
  cbWorkers[1].emit("message", {
    data: {
      type: "ready",
      device: "webgpu",
      dtype: "q4f16",
      sizeMB: 561.81,
      shaderF16: true,
      adapterLabel: "apple / metal-3",
      loadId: loadMsg.msg.loadId,
    },
  });
  const info = await retry;
  assert.equal(info.dtype, "q4f16");
  assert.equal(info.shaderF16, true);

  const ref = new Float32Array(2400);
  const c1 = cb.clone({ text: "Line one [chuckle]", refPcm24k: ref, refKey: "spk-1" });
  const c2 = cb.clone({ text: "Line two", refPcm24k: ref, refKey: "spk-1" });
  assert.equal(cbWorkers[1].posted.filter((x) => x.msg.type === "clone").length, 1);

  const job1 = cbWorkers[1].posted.find((x) => x.msg.type === "clone");
  cbWorkers[1].emit("message", {
    data: {
      type: "result",
      id: job1.msg.id,
      pcm: new Float32Array(24000),
      rate: 24000,
      durSec: 1.0,
      encMs: 253,
      genMs: 240,
      rtf: 0.24,
      cachedSpeaker: false,
      nan: 0,
      finite: true,
    },
  });
  const r1 = await c1;
  assert.equal(r1.rtf, 0.24);
  assert.equal(cbWorkers[1].posted.filter((x) => x.msg.type === "clone").length, 2);

  cb.dispose("Released GPU memory");
  await assert.rejects(c2, (err) => isDisposedError(err));
  assert.equal(cbWorkers[1].terminated, true);

  // Silero VAD stage client
  const vadWorkers = [];
  const vad = new SileroVadStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      vadWorkers.push(w);
      return w;
    },
  });
  const vl = vad.load();
  vadWorkers[0].emit("message", { data: { type: "ready", device: "wasm (onnxruntime-web)" } });
  await vl;
  const vp = vad.run(new Float32Array(16000));
  const vJob = vadWorkers[0].posted.find((x) => x.msg.type === "run");
  vadWorkers[0].emit("message", {
    data: { type: "result", id: vJob.msg.id, probs: new Float32Array(31), segments: [{ start: 0.1, end: 0.9 }], ms: 24, speechRatio: 0.8 },
  });
  assert.equal((await vp).segments.length, 1);
  vad.dispose("Done");
  assert.equal(vadWorkers[0].terminated, true);

  // Moonshine Tiny ASR stage client
  const asrWorkers = [];
  const asr = new MoonshineTinyStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      asrWorkers.push(w);
      return w;
    },
  });
  const al = asr.load();
  asrWorkers[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 28.2 } });
  await al;
  const ap = asr.transcribe(new Float32Array(16000));
  const aJob = asrWorkers[0].posted.find((x) => x.msg.type === "transcribe");
  asrWorkers[0].emit("message", {
    data: { type: "result", id: aJob.msg.id, text: "hello world", ms: 180, rtf: 0.18, nanCount: 0 },
  });
  assert.equal((await ap).text, "hello world");
  asr.dispose("Done");
  assert.equal(asrWorkers[0].terminated, true);
  await yieldToMain();
});

// ── 4. Static Invariants, Isolated 4.3.2 Pin, Show-Code & Schemas ────────────

test("all 5 routes, worker, css, and metadata satisfy zero-media, zero-.innerHTML, zero-hex, isolated 4.3.2 pin, vm.Script show-code & schemas", () => {
  const walkFiles = (d) => {
    const out = [];
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, ent.name);
      if (ent.isDirectory()) out.push(...walkFiles(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walkFiles(MODEL_DIR);

  // Zero new audio or raster image binaries inside models/chatterbox-turbo/
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  for (const f of allFiles) {
    if (!/\.(js|mjs|html|json|css)$/.test(f)) continue;
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    // Zero @version: prose punctuation anywhere
    assert.doesNotMatch(
      src,
      /@\d+\.\d+\.\d+[:.,;!?)]/,
      `${rel} must not contain punctuation after @version`,
    );
    assert.doesNotMatch(src, /\b999px\b|\b9999px\b/, `${rel} zero 999px pill soup`);
    assert.doesNotMatch(src, /--(?:ok|err)\b/, `${rel} zero --ok/--err`);

    // Strictly isolate @huggingface/transformers@4.3.2 pin to worker.js ONLY
    if (rel === "models/chatterbox-turbo/worker.js") {
      assert.match(
        src,
        /const TRANSFORMERS_URL = "https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@4\.3\.2";/,
      );
    } else {
      assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${rel} must not contain CDN pin`);
      assert.doesNotMatch(src, /@huggingface\/transformers@/, `${rel} must not repeat raw pin outside worker.js`);
    }

    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} zero raw hex`);
      assert.doesNotMatch(src, /\bdashed\b/i, `${rel} zero dashed borders`);
      assert.match(src, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
      assert.match(src, /min-block-size:\s*44px/);
      assert.match(src, /min-inline-size:\s*44px/);
      continue;
    }

    if (!/\.(js|mjs|html)$/.test(f)) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} zero .innerHTML`);
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} zero raw hex literals`);

    const scan = blankStringsAndComments(f.endsWith(".html") ? blankNonScript(src) : src);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(scan);
      assert.equal(m, null, `${rel} matched NON_LITERAL_STAGE_PATTERNS: ${m?.[0]}`);
    }
  }

  // Worker strict FIFO & single disposeEpoch contract
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /AutoConfig\.from_pretrained\(\s*"ResembleAI\/chatterbox-turbo-ONNX"/);
  assert.match(workerSrc, /AutoProcessor\.from_pretrained\(\s*"ResembleAI\/chatterbox-turbo-ONNX"/);
  assert.match(workerSrc, /ChatterboxModel\.from_pretrained\(\s*"ResembleAI\/chatterbox-turbo-ONNX"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.equal((workerSrc.match(/disposeEpoch \+= 1/g) || []).length, 1);

  // All 5 routes structural, loader, and exact vm.Script show-code verification
  const routes = [
    { rel: "models/chatterbox-turbo/index.html", canonical: "https://webai.show/models/chatterbox-turbo/" },
    { rel: "models/chatterbox-turbo/basics/index.html", canonical: "https://webai.show/models/chatterbox-turbo/basics/" },
    { rel: "models/chatterbox-turbo/practical/index.html", canonical: "https://webai.show/models/chatterbox-turbo/practical/" },
    { rel: "models/chatterbox-turbo/wild/index.html", canonical: "https://webai.show/models/chatterbox-turbo/wild/" },
    { rel: "models/chatterbox-turbo/multi-model/index.html", canonical: "https://webai.show/models/chatterbox-turbo/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical`);
    assert.match(html, /<main[\s>]/, `${rel} <main>`);
    assert.match(html, /class="crumbs"/, `${rel} .crumbs`);
    assert.match(html, /class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(html, /modelId:\s*"ResembleAI\/chatterbox-turbo-ONNX"/, `${rel} literal modelId`);
    assert.match(html, /requiresWebGPU:\s*true/, `${rel} requiresWebGPU: true`);
    assert.match(html, /public\/styles\.css/, `${rel} public/styles.css`);
    assert.match(html, /chatterbox\.css/, `${rel} chatterbox.css`);
    assert.match(html, /clearInputError\(/, `${rel} clearInputError()`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} .status.err`);
    assert.match(html, /finally\s*\{[\s\S]*readingFile = false[\s\S]*syncControls\(\)/, `${rel} try/finally readingFile`);
    assert.match(html, /onDispose:/, `${rel} onDispose`);
    assert.match(html, /pagehide/, `${rel} pagehide`);

    const panels = [
      ...html.matchAll(/<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g),
    ];
    assert.ok(panels.length >= 1, `${rel} must have >=1 show-code panel`);
    const routeDir = path.dirname(path.join(ROOT, rel));
    for (const [, srcPath, startStr, endStr] of panels) {
      const abs = path.resolve(routeDir, srcPath);
      assert.equal(fs.existsSync(abs), true, `${rel} missing data-src ${srcPath}`);
      const allLines = fs.readFileSync(abs, "utf8").split("\n");
      const start = Number(startStr);
      const end = Number(endStr);
      assert.ok(start >= 1 && end > start && end <= allLines.length, `${rel} bad data-lines ${start}-${end}`);
      const snippet = allLines.slice(start - 1, end).join("\n").replace(/^export\s+/gm, "");
      assert.doesNotThrow(() => new vm.Script(snippet), `${rel} show-code ${srcPath}:${start}-${end} must parse in vm.Script`);
    }
  }

  // Multi-model 3-stage pack contract
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /<div data-model-pack><\/div>/);
  assert.match(multiHtml, /<div class="stage-cards">/);
  assert.match(multiHtml, /tuckIndividual:\s*true/);
  assert.equal((multiHtml.match(/group:\s*false/g) || []).length, 3);
  assert.equal((multiHtml.match(/label:\s*"Stage [123]/g) || []).length, 3);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/silero-vad"/);
  assert.match(multiHtml, /modelId:\s*"ResembleAI\/chatterbox-turbo-ONNX"/);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/moonshine-tiny-ONNX"/);

  // Conformance & critique schema checks
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});
