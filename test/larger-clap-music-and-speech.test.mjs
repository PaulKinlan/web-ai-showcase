// Unit, audio synthesis, 48->16 kHz decimation, SNR/pitch/clipping DSP, softmax/entropy/logit-scale
// math, VAD-to-CLAP window partitioning, OWASP formula-safe CSV/JSON/Markdown exports, FIFO worker
// clients (LargerClapEngine + SileroVadStageClient), generation-guarded createMicGuard,
// NON_LITERAL_STAGE_PATTERNS, design-token, Show-the-code line-balance, and schema tests for
// models/larger-clap-music-and-speech/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  applyHardClipping,
  applyPitchTempoShift,
  applyPromptTemplate,
  ARCHITECTURE,
  AUDIO_DEPTHS,
  AUDIO_HIDDEN_SIZE,
  AUDIO_PATCH_EMBED_DIM,
  AUDIO_SAMPLES,
  buildVadClapWindows,
  COMBINED_FIRST_VISIT_BYTES,
  COMBINED_FIRST_VISIT_MB,
  computeEffectiveLogitScale,
  computeRms,
  computeTopMargin,
  computeWaveformPeaks,
  CONFIG_BYTES,
  cosineSimilarity,
  countNonFinite,
  downsample48kTo16k,
  encodeMonoWav,
  escapeCsvCell,
  FEATURE_SIZE,
  FFT_WINDOW_SIZE,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  FREQUENCY_MAX,
  FREQUENCY_MIN,
  FUSION_ENABLED,
  generateSilencePcm,
  HF_PIPELINE_TAG,
  HOP_LENGTH,
  injectGaussianNoiseSnr,
  l2Norm,
  LABEL_TAXONOMIES,
  LICENSE,
  LICENSE_SPDX,
  LOGIT_SCALE_INIT,
  MAX_LENGTH_S,
  MODEL_TYPE,
  MULTIMODEL_SAMPLES,
  N_FFT,
  NB_FREQUENCY_BINS,
  NB_MAX_FRAMES,
  NB_MAX_SAMPLES,
  normalizedEntropy,
  ONNX_FILE,
  ONNX_REPO,
  ONNX_REVISION,
  PADDING_MODE,
  parseLabelList,
  PROJECTION_DIM,
  PROJECTION_HIDDEN_ACT,
  PROMPT_TEMPLATES,
  rankScores,
  resampleLinear,
  SAMPLE_RATE,
  shannonEntropy,
  SILERO_SAMPLE_RATE,
  sliceAudioWindow,
  softmax,
  STAGE1_DTYPE,
  STAGE1_LICENSE,
  STAGE1_ONNX_BYTES,
  STAGE1_REPO,
  STAGE1_SIZE_MB,
  summarizeEmbedding,
  synthDrumGroove,
  synthesizeSampleByKind,
  synthJazzPiano,
  synthSoloStrings,
  synthSpeechFormants,
  synthSpeechThenMusic,
  TASK,
  TEXT_HIDDEN_SIZE,
  TEXT_MAX_LENGTH,
  TOKENIZER_BYTES,
  TRUNCATION_MODE,
  UPSTREAM_MODEL,
  WASM_DTYPE,
  WASM_ONNX_BYTES,
  WASM_SIZE_MB,
  WASM_TOTAL_BYTES,
  WILD_DISTRACTORS,
} from "../models/larger-clap-music-and-speech/clap-music-core.mjs";
import {
  createMicGuard,
  LargerClapEngine,
  SileroVadStageClient,
} from "../models/larger-clap-music-and-speech/clap-music-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/larger-clap-music-and-speech");

const STAGE_PATTERNS = [
  /\bmodelId\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bmodel\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bpipeline\(\s*["'`][^"'`]*["'`]\s*,\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bfrom_?pretrained\(\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/gi,
];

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

test("grounded metadata constants match HF Xenova/larger_clap_music_and_speech and Silero VAD", () => {
  assert.equal(UPSTREAM_MODEL, "laion/larger_clap_music_and_speech");
  assert.equal(ONNX_REPO, "Xenova/larger_clap_music_and_speech");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(ONNX_REVISION, "e9fd5ac1dbf3280936a7fc3ec8a020453ff184db");
  assert.equal(TASK, "zero-shot-audio-classification");
  assert.equal(HF_PIPELINE_TAG, "zero-shot-audio-classification");
  assert.equal(LICENSE, "apache-2.0");
  assert.equal(LICENSE_SPDX, "Apache-2.0");

  assert.equal(WASM_ONNX_BYTES, 204_941_195);
  assert.equal(TOKENIZER_BYTES, 2_108_774);
  assert.equal(CONFIG_BYTES, 3_493);
  assert.equal(WASM_TOTAL_BYTES, 207_053_462);
  assert.equal(WASM_SIZE_MB, 207.05);
  assert.equal(WASM_DTYPE, "q8");

  assert.equal(MODEL_TYPE, "clap");
  assert.equal(AUDIO_HIDDEN_SIZE, 1024);
  assert.equal(AUDIO_PATCH_EMBED_DIM, 128);
  assert.deepEqual([...AUDIO_DEPTHS], [2, 2, 12, 2]);
  assert.equal(TEXT_HIDDEN_SIZE, 768);
  assert.equal(TEXT_MAX_LENGTH, 512);
  assert.equal(PROJECTION_DIM, 512);
  assert.equal(PROJECTION_HIDDEN_ACT, "relu");
  assert.equal(FUSION_ENABLED, false);
  assert.ok(Math.abs(LOGIT_SCALE_INIT - 100 / 7) < 1e-12);

  assert.equal(SAMPLE_RATE, 48_000);
  assert.equal(SILERO_SAMPLE_RATE, 16_000);
  assert.equal(FEATURE_SIZE, 64);
  assert.equal(N_FFT, 1024);
  assert.equal(FFT_WINDOW_SIZE, 1024);
  assert.equal(HOP_LENGTH, 480);
  assert.equal(FREQUENCY_MIN, 50);
  assert.equal(FREQUENCY_MAX, 14_000);
  assert.equal(NB_FREQUENCY_BINS, 513);
  assert.equal(NB_MAX_FRAMES, 1000);
  assert.equal(MAX_LENGTH_S, 10);
  assert.equal(NB_MAX_SAMPLES, 480_000);
  assert.equal(PADDING_MODE, "repeatpad");
  assert.equal(TRUNCATION_MODE, "rand_trunc");
  assert.match(ARCHITECTURE, /HTSAT-large.*1024-d.*RoBERTa.*512-d/);

  assert.equal(STAGE1_REPO, "onnx-community/silero-vad");
  assert.equal(STAGE1_ONNX_BYTES, 2_243_022);
  assert.equal(STAGE1_SIZE_MB, 2.24);
  assert.equal(STAGE1_DTYPE, "fp32");
  assert.equal(STAGE1_LICENSE, "MIT");
  assert.equal(COMBINED_FIRST_VISIT_BYTES, 209_296_484);
  assert.equal(COMBINED_FIRST_VISIT_MB, 209.3);
});

test("CLAP math: softmax, temperature scaling, entropy, cosines, logit scale, embedding stats & templates", () => {
  assert.equal(countNonFinite([0.1, NaN, -Infinity, 0.4]), 2);
  assert.ok(Math.abs(l2Norm([3, 4]) - 5) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  assert.equal(cosineSimilarity([0, 0], [1, 0]), 0);

  const pNative = softmax([4.0, 2.0, 0.0], 1.0);
  const pSharp = softmax([4.0, 2.0, 0.0], 0.5);
  const pFlat = softmax([4.0, 2.0, 0.0], 2.0);
  assert.ok(Math.abs(pNative.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  assert.ok(pSharp[0] > pNative[0] && pNative[0] > pFlat[0]);
  assert.ok(normalizedEntropy(pSharp) < normalizedEntropy(pNative));
  assert.ok(normalizedEntropy(pNative) < normalizedEntropy(pFlat));
  assert.ok(Math.abs(normalizedEntropy([0.25, 0.25, 0.25, 0.25]) - 1) < 1e-12);
  assert.ok(shannonEntropy([1, 0]) === 0);

  const scale = computeEffectiveLogitScale([3.0, 1.5, -0.75], [0.2, 0.1, -0.05]);
  assert.ok(Math.abs(scale - 15) < 1e-9);

  const ranked = rankScores(["a", "b", "c"], [0.1, 0.75, 0.15], [1, 5, 2], [0.05, 0.35, 0.1], [
    3,
    4,
    3,
  ]);
  assert.equal(ranked[0].label, "b");
  assert.ok(Math.abs(computeTopMargin(ranked) - 0.6) < 1e-12);

  const emb = summarizeEmbedding(
    new Array(512).fill(0).map((_, i) => (i % 2 === 0 ? 0.044 : -0.044)),
  );
  assert.equal(emb.dim, 512);
  assert.equal(emb.histogram.length, 16);

  assert.deepEqual(parseLabelList("jazz piano, Jazz Piano\nspeech,  , drums"), [
    "jazz piano",
    "speech",
    "drums",
  ]);
  assert.equal(PROMPT_TEMPLATES.length, 3);
  assert.deepEqual(applyPromptTemplate(["jazz piano"], "a sound of {label}"), [
    "a sound of jazz piano",
  ]);
});

test("audio synthesis, 48->16 kHz decimation, SNR/pitch/clipping DSP, WAV encode & VAD windows", () => {
  for (
    const kind of [
      "jazz-piano",
      "drum-groove",
      "solo-strings",
      "speech-formants",
      "speech-then-music",
    ]
  ) {
    const pcm = synthesizeSampleByKind(kind, 48_000);
    assert.ok(pcm instanceof Float32Array && pcm.length > 48_000);
    assert.equal(countNonFinite(pcm), 0);
    assert.ok(computeRms(pcm) > 0.05, `${kind} RMS should be audible`);
  }
  assert.equal(synthJazzPiano(1.0, 48_000).length, 48_000);
  assert.equal(synthDrumGroove(1.0, 48_000).length, 48_000);
  assert.equal(synthSoloStrings(1.0, 48_000).length, 48_000);
  assert.equal(synthSpeechFormants(1.0, 48_000).length, 48_000);
  assert.ok(synthSpeechThenMusic(48_000).length > 5 * 48_000);

  const clip = synthJazzPiano(2.0, 48_000);
  const crop1s = sliceAudioWindow(clip, 48_000, 0, 1.0);
  assert.equal(crop1s.length, 48_000);

  const pcm16 = downsample48kTo16k(clip);
  assert.equal(pcm16.length, Math.floor(clip.length / 3));
  assert.equal(countNonFinite(pcm16), 0);
  assert.equal(resampleLinear(crop1s, 48_000, 24_000).length, 24_000);

  const noisy0 = injectGaussianNoiseSnr(crop1s, 0, 42);
  const noisyNeg5 = injectGaussianNoiseSnr(crop1s, -5, 42);
  assert.equal(noisy0.length, crop1s.length);
  assert.ok(computeRms(noisyNeg5) > computeRms(noisy0));

  const slow = applyPitchTempoShift(crop1s, 0.75);
  const fast = applyPitchTempoShift(crop1s, 1.35);
  assert.ok(slow.length > crop1s.length && fast.length < crop1s.length);

  const clipped = applyHardClipping(crop1s, 0.12);
  assert.equal(clipped.length, crop1s.length);
  assert.ok(computeRms(clipped) > computeRms(crop1s));

  const sil = generateSilencePcm(1.0, 48_000);
  assert.ok(computeRms(sil) < 0.001);

  const wav = encodeMonoWav(crop1s.subarray(0, 4800), 48_000);
  assert.equal(String.fromCharCode(...wav.subarray(0, 4)), "RIFF");
  assert.equal(String.fromCharCode(...wav.subarray(8, 12)), "WAVE");
  assert.equal(wav.length, 44 + 4800 * 2);

  const peaks = computeWaveformPeaks(crop1s, 120);
  assert.equal(peaks.length, 120);

  const probs = new Float32Array(200).fill(0.1);
  for (let i = 20; i < 80; i++) probs[i] = 0.85;
  const wins = buildVadClapWindows(6.4, [{ start: 0.64, end: 2.56 }], probs, 0.032);
  assert.ok(wins.length >= 2);
  assert.ok(wins.some((w) => w.kind === "speech-or-vocal" && w.meanVadProb > 0.7));
  assert.ok(wins.some((w) => w.kind === "music-or-ambient"));

  // Pure instrumental with zero VAD spans still creates musical windows for Stage 2
  const instWins = buildVadClapWindows(5.0, [], new Float32Array(150).fill(0.02), 0.032);
  assert.equal(instWins.length, 2);
  assert.equal(instWins[0].kind, "music-or-ambient");
});

test("OWASP formula-safe CSV/JSON/Markdown exports and curated presets", () => {
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("+1+2"), "'+1+2");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@SUM(A1)"), "'@SUM(A1)");

  const outCsv = formatExportCsv([{ clip: "=HYPERLINK()", score: 0.9 }], ["clip", "score"]);
  assert.match(outCsv, /'=HYPERLINK\(\)/);

  const outJson = JSON.parse(formatExportJson({ route: "overview" }));
  assert.equal(outJson.upstreamModel, "laion/larger_clap_music_and_speech");
  assert.equal(outJson.onnxRepo, "Xenova/larger_clap_music_and_speech");
  assert.equal(outJson.sampleRate, 48_000);
  assert.equal(outJson.projectionDim, 512);

  const outMd = formatExportMarkdown("Title", ["Meta"], ["a", "b"], [{ a: "x|y", b: "ok" }]);
  assert.match(outMd, /x\\\|y/);

  assert.ok(AUDIO_SAMPLES.length >= 5);
  assert.ok(MULTIMODEL_SAMPLES.length >= 4);
  assert.ok(LABEL_TAXONOMIES.length >= 3);
  assert.ok(WILD_DISTRACTORS.length >= 4);
});

test("LargerClapEngine, SileroVadStageClient, and createMicGuard enforce FIFO, coalesced load, abort & isDisposed", async () => {
  const createFakeWorker = () => {
    const listeners = new Map();
    return {
      posted: [],
      terminated: false,
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      postMessage(msg) {
        this.posted.push(msg);
      },
      terminate() {
        this.terminated = true;
      },
      emit(type, payload) {
        for (const fn of listeners.get(type) || []) fn(payload);
      },
    };
  };

  const spawned = [];
  const clap = new LargerClapEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = clap.load();
  const l2 = clap.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("error", { message: "WASM fetch failed" });
  await assert.rejects(l1, /WASM fetch failed/);
  await assert.rejects(l2, /WASM fetch failed/);
  assert.equal(spawned[0].terminated, true);

  const retry = clap.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 207.05,
      sampleRate: 48_000,
      projectionDim: 512,
    },
  });
  const info = await retry;
  assert.equal(info.sampleRate, 48_000);
  assert.equal(info.projectionDim, 512);

  // Stale error from terminated worker #0 must not clobber ready worker #1
  spawned[0].emit("error", { message: "stale error" });
  assert.equal(clap.ready, true);

  const c1 = clap.classify(new Float32Array(4800), ["piano", "speech"]);
  const c2 = clap.classify(new Float32Array(4800), ["drums", "speech"]);
  const sent = spawned[1].posted.filter((m) => m.type === "classify");
  assert.equal(sent.length, 1);

  spawned[1].emit("message", {
    data: {
      type: "result",
      id: sent[0].id,
      labels: ["piano", "speech"],
      probs: [0.88, 0.12],
      logits: [3.2, 1.2],
      cosines: [0.22, 0.08],
      effectiveLogitScale: 14.5,
      nanCount: 0,
      ms: 42,
    },
  });
  const r1 = await c1;
  assert.equal(r1.ms, 42);

  clap.dispose("User released");
  await assert.rejects(c2, (err) => err?.isDisposed === true);
  assert.equal(spawned[1].terminated, true);

  // Stage 1 Silero VAD FIFO client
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
  const v1 = vad.analyze(new Float32Array(1600));
  const v2 = vad.analyze(new Float32Array(1600));
  assert.equal(vadWorkers[0].posted.filter((m) => m.type === "run").length, 1);
  vad.dispose("Stage 1 released");
  await assert.rejects(v1, (err) => err?.isDisposed === true);
  await assert.rejects(v2, (err) => err?.isDisposed === true);
  assert.equal(vadWorkers[0].terminated, true);

  // Generation-guarded createMicGuard prevents hot-mic leak on abort during pending getUserMedia
  let resolveGum;
  let trackStopped = false;
  const guard = createMicGuard({
    getUserMedia: () =>
      new Promise((resolve) => {
        resolveGum = resolve;
      }),
  });
  const acqPromise = guard.acquire();
  assert.equal(guard.starting, true);
  guard.abort();
  resolveGum({
    getTracks: () => [
      {
        stop() {
          trackStopped = true;
        },
      },
    ],
  });
  const acqRes = await acqPromise;
  assert.equal(acqRes.ok, false);
  assert.equal(acqRes.reason, "aborted");
  assert.equal(trackStopped, true);
});

test("all 5 routes, worker, client, design tokens, Show-the-code, NON_LITERAL_STAGE_PATTERNS, and schemas pass static gates", () => {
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

  // Zero unledgered audio/image binaries inside models/larger-clap-music-and-speech/
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);

  const pinRe =
    /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^\s"'<>`]*)/g;
  const extractedStages = new Set();

  for (const f of allFiles) {
    const rel = path.relative(ROOT, f);
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(
      src,
      /var\(--(?:ok|err)\b/,
      `${rel} must use --good/--bad, never --ok/--err`,
    );
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Invalid runtime pin "${m[0]}" in ${rel}`);
    }
    if (/\.(js|mjs|html)$/.test(f)) {
      const scan = blankStringsAndComments(f.endsWith(".html") ? blankNonScript(src) : src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const hit = re.exec(scan);
        assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${rel}`);
      }
      for (const re of STAGE_PATTERNS) {
        re.lastIndex = 0;
        let m;
        while ((m = re.exec(src))) extractedStages.add(m[1]);
      }
    }
  }

  assert.deepEqual(
    [...extractedStages].sort(),
    ["Xenova/larger_clap_music_and_speech", "onnx-community/silero-vad"],
  );

  for (const f of ["clap-music-client.js", "clap-music-core.mjs", "clap-music.css"]) {
    assert.doesNotMatch(
      fs.readFileSync(path.join(MODEL_DIR, f), "utf8"),
      /#[0-9a-fA-F]{3,8}\b/,
      `${f} must not contain raw hex color literals`,
    );
  }

  // Worker hygiene assertions
  const wSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(wSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.ok(wSrc.includes('"Xenova/larger_clap_music_and_speech"'));
  assert.doesNotMatch(wSrc, /cdn\.jsdelivr\.net/);
  assert.match(wSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(wSrc, /const reqDispose = disposeEpoch/);
  assert.match(wSrc, /cancelledByEpoch/);
  assert.match(wSrc, /isDisposed/);
  assert.match(wSrc, /prevPipe\.dispose\?\.\(\)/);
  assert.match(wSrc, /prevPipe\.model\?\.dispose\?\.\(\)/);
  const disposeBody = wSrc.match(/async function disposeLoaded\(\)\s*\{[\s\S]*?\n\}/)?.[0] || "";
  assert.doesNotMatch(disposeBody, /disposeEpoch\s*\+=/);

  const workerLines = wSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "clap-music-core.mjs"), "utf8").split(
    "\n",
  );
  const clientLines = fs.readFileSync(path.join(MODEL_DIR, "clap-music-client.js"), "utf8").split(
    "\n",
  );
  const clientSrc = clientLines.join("\n");
  assert.doesNotMatch(clientSrc, /stopPropagation\(/, "drag/drop must not call stopPropagation()");

  const routes = [
    {
      rel: "models/larger-clap-music-and-speech/index.html",
      canonical: "https://webai.show/models/larger-clap-music-and-speech/",
    },
    {
      rel: "models/larger-clap-music-and-speech/basics/index.html",
      canonical: "https://webai.show/models/larger-clap-music-and-speech/basics/",
    },
    {
      rel: "models/larger-clap-music-and-speech/practical/index.html",
      canonical: "https://webai.show/models/larger-clap-music-and-speech/practical/",
    },
    {
      rel: "models/larger-clap-music-and-speech/wild/index.html",
      canonical: "https://webai.show/models/larger-clap-music-and-speech/wild/",
    },
    {
      rel: "models/larger-clap-music-and-speech/multi-model/index.html",
      canonical: "https://webai.show/models/larger-clap-music-and-speech/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    const dir = path.dirname(path.join(ROOT, rel));
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main id="content" tabindex="-1">/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /class="crumbs"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"Xenova\/larger_clap_music_and_speech"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /clap-music\.css/);
    assert.match(html, /createMicGuard\(/);
    assert.match(html, /wireAudioDropAndPaste\(/);
    assert.match(html, /<input type="file" id="fileInput" accept="audio\/\*"/);
    assert.match(html, /<audio id="(?:audioPlayer|auditionPlayer)" controls/);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /hasInputError\s*=\s*false/);
    assert.match(html, /function clearInputError\(/);
    assert.match(html, /pagehide/);
    assert.doesNotMatch(html, /\(0 NaN\)/, `${rel} must not hardcode (0 NaN) in status banners`);

    const panels = [
      ...html.matchAll(
        /<details[\s\S]*?class="show-code"[\s\S]*?data-src="([^"]+)"[\s\S]*?data-lines="(\d+)-(\d+)"[\s\S]*?>\s*<summary>/g,
      ),
    ];
    assert.ok(panels.length >= 2, `${rel} must expose >=2 Show-the-code panels`);
    for (const m of panels) {
      const target = path.resolve(dir, m[1]);
      const lines = target.endsWith("worker.js")
        ? workerLines
        : target.endsWith("clap-music-client.js")
        ? clientLines
        : coreLines;
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?(?:function|class)\s+\w+/,
        `${rel} ${m[1]}:${start} must open a function or class`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${m[1]}:${end} must close with '}'`);
    }
  }

  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = multiHtml.indexOf("<div data-model-pack></div>");
  const loadersPos = multiHtml.indexOf('class="stage-cards"');
  assert.ok(
    packPos > 0 && loadersPos > packPos,
    "<div data-model-pack></div> must mount above .stage-cards",
  );
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.equal([...multiHtml.matchAll(/group:\s*false/g)].length, 2);
  assert.match(multiHtml, /createModelPack\(/);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/silero-vad"/);
  assert.match(multiHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /loader2\?\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /loader1\?\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /s2Snap\.operation === "clearing"/);
  assert.match(multiHtml, /s1Snap\.operation === "clearing"/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  assert.equal(conf.identity.hfId, "laion/larger_clap_music_and_speech");
  assert.equal(conf.identity.task, "zero-shot-audio-classification");
  assert.equal(conf.identity.backend, "wasm");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
    for (const fg of q.followUpGoals || []) {
      assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind));
    }
  }
});
