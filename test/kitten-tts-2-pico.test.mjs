// Unit, normalizer, Misaki G2P, NPZ/NPY parser, FFT spectral centroid, A/B delta,
// dialogue stitching, SRT/OWASP-CSV export, stress audit, WER diff, worker FIFO/dispose,
// Stage 2 Moonshine reuse, conformance/critique schema, and static gate contract tests
// for models/kitten-tts-2-pico/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  ASR_SAMPLE_RATE,
  auditStressTake,
  buildSrtFromSegments,
  CATALOG_SIZE_MB,
  COMBINED_SIZE_MB,
  compareTimbreAndRate,
  COMPARISON_PRESETS,
  computeAudioStats,
  computeSpectralCentroidHz,
  computeWaveformBins,
  computeWerAndDiff,
  DIALOGUE_PRESETS,
  encodeWavPcm16,
  escapeCsvCell,
  fallbackWordToMisaki,
  formatCsvRows,
  formatJsonExport,
  formatSrtTimestamp,
  getPicoVoice,
  HF_MODEL_ID,
  ipaToPicoTokenIds,
  MODEL_BACKEND,
  MODEL_COMMIT,
  MODEL_DTYPE,
  MODEL_FILE_BYTES,
  MODEL_FILES,
  MODEL_LICENSE,
  MODEL_PARAMS,
  MODEL_RUNTIME,
  MODEL_SIZE_BYTES,
  MODEL_SIZE_MB,
  MODEL_TASK,
  MOONSHINE_DTYPE,
  MOONSHINE_MODEL_ID,
  MOONSHINE_SIZE_MB,
  normalizeEnglishForPico,
  numberToWords,
  ordinalToWords,
  OVERVIEW_PRESETS,
  parseDialogueScript,
  parseNpy,
  parseNpz,
  PICO_VOICES,
  resampleLinear,
  ROUNDTRIP_PRESETS,
  SAMPLE_RATE,
  sanitizeExportText,
  selectStyleVector,
  splitTextForPico,
  stitchDialogueTakes,
  STRESS_SUITE_CASES,
  textToMisakiIpa,
  TRIM_TAIL_SAMPLES,
  trimWaveformTail,
} from "../models/kitten-tts-2-pico/pico-core.mjs";
import {
  formatDisposeStatus,
  isDisposedError,
  KittenPicoEngine,
  MoonshineStage2Client,
} from "../models/kitten-tts-2-pico/pico.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "kitten-tts-2-pico");

// ── 1. Model Metadata & Grounding Constants ───────────────────────────────────

test("model metadata constants match Hugging Face ?blobs=true and config.json", () => {
  assert.equal(HF_MODEL_ID, "KittenML/kitten-tts-2-pico");
  assert.equal(MODEL_COMMIT, "a5632deac7d92f6178db814d933eba746a97f2dc");
  assert.equal(MODEL_LICENSE, "apache-2.0");
  assert.equal(MODEL_TASK, "text-to-speech");
  assert.equal(MODEL_BACKEND, "wasm");
  assert.equal(MODEL_RUNTIME, "onnxruntime-web");
  assert.equal(MODEL_DTYPE, "int8");
  assert.equal(MODEL_PARAMS, "7.2M");
  assert.equal(MODEL_FILE_BYTES.onnx, 7_953_526);
  assert.equal(MODEL_FILE_BYTES.voices, 2_089_952);
  assert.equal(MODEL_FILE_BYTES.g2p, 3_418_388);
  assert.equal(MODEL_FILE_BYTES.vocab, 1_313);
  assert.equal(MODEL_SIZE_BYTES, 13_463_179);
  assert.equal(MODEL_SIZE_MB, 13.46);
  assert.equal(CATALOG_SIZE_MB, 13.5);
  assert.equal(SAMPLE_RATE, 24000);
  assert.equal(ASR_SAMPLE_RATE, 16000);
  assert.equal(TRIM_TAIL_SAMPLES, 3600);
  assert.equal(MODEL_FILES.onnx, "kitten_tts_2_pico_en.onnx");
  assert.equal(MODEL_FILES.voices, "voices_en.npz");
  assert.equal(MODEL_FILES.g2p, "g2p/cmu_misaki_us.json");
  assert.equal(MODEL_FILES.vocab, "vocab.json");
  assert.deepEqual(
    PICO_VOICES.map((v) => v.key),
    ["eleanor", "edith", "otis", "frank"],
  );
  assert.equal(getPicoVoice("OTIS").key, "otis");
  assert.equal(getPicoVoice("unknown").key, "eleanor");
  assert.equal(MOONSHINE_MODEL_ID, "onnx-community/moonshine-tiny-ONNX");
  assert.equal(MOONSHINE_DTYPE, "q8");
  assert.equal(MOONSHINE_SIZE_MB, 28.18);
  assert.equal(COMBINED_SIZE_MB, 41.6);
  assert.equal(OVERVIEW_PRESETS.length, 4);
  assert.equal(COMPARISON_PRESETS.length, 4);
  assert.equal(DIALOGUE_PRESETS.length, 3);
  assert.equal(STRESS_SUITE_CASES.length, 5);
  assert.equal(ROUNDTRIP_PRESETS.length, 4);
});

// ── 2. Text Normalization, Chunking, Misaki G2P & Vocab Tokenization ──────────

test("normalizeEnglishForPico expands currency, times, units, ordinals, years, and acronyms", () => {
  assert.equal(numberToWords(0), "zero");
  assert.equal(numberToWords(1420), "one thousand four hundred twenty");
  assert.equal(ordinalToWords(1), "first");
  assert.equal(ordinalToWords(2), "second");
  assert.equal(ordinalToWords(21), "twenty first");

  const s1 = normalizeEnglishForPico("Dr. Chen paid $1,420.50 for 3.75 kg at 98.6% on 1st May.");
  assert.match(s1, /Doctor Chen/);
  assert.match(s1, /one thousand four hundred twenty dollars and fifty cents/);
  assert.match(s1, /three point seven five kilograms/);
  assert.match(s1, /ninety eight point six percent/);
  assert.match(s1, /first May/);

  const s2 = normalizeEnglishForPico("At 14:30, the API ran ONNX at 24 kHz in 13.5 MB (0.25x) since 1894.");
  assert.match(s2, /fourteen thirty/);
  assert.match(s2, /A pee I/);
  assert.match(s2, /onyx/);
  assert.match(s2, /twenty four kilohertz/);
  assert.match(s2, /thirteen point five megabytes/);
  assert.match(s2, /zero point two five times/);
  assert.match(s2, /eighteen ninety four/);

  const chunks = splitTextForPico("Hello world. Second sentence without period", 30);
  assert.ok(chunks.length >= 2);
  assert.ok(chunks.every((c) => /[.!?,;:]$/.test(c)));
});

test("textToMisakiIpa resolves CMU entries, suffixes, hyphens, OOV fallbacks, and vocab IDs", () => {
  const dict = { hello: "həlo", world: "wɜɹld", walk: "wɔk", harbor: "hɑɹbɚ", light: "laɪt" };
  const res = textToMisakiIpa("Hello walking harbor-light xylophone!", dict);
  assert.match(res.ipa, /həlo/);
  assert.match(res.ipa, /wɔkɪŋ/);
  assert.deepEqual(res.oov, ["xylophone"]);
  assert.ok(fallbackWordToMisaki("station").includes("ʃən"));

  const vocab = { " ": 16, h: 50, ə: 83, l: 54, o: 57, "!": 5 };
  const tok = ipaToPicoTokenIds("həlo!", vocab);
  assert.deepEqual(tok.ids, [0, 50, 83, 54, 57, 5, 0]);
  assert.equal(tok.tensorData instanceof BigInt64Array, true);
  assert.equal(tok.tensorData.length, 7);
  assert.equal(tok.tensorData[0], 0n);
  assert.equal(tok.tensorData[6], 0n);
});

// ── 3. Pure-JS NumPy .npy & .npz Parsing + Style Lookup ───────────────────────

function makeNpyBuffer(rows, cols, values) {
  const headerStr = `{'descr': '<f4', 'fortran_order': False, 'shape': (${rows}, ${cols}), }`;
  const padLen = (16 - ((10 + headerStr.length + 1) % 16)) % 16;
  const fullHeader = `${headerStr}${" ".repeat(padLen)}\n`;
  const hdrBytes = new TextEncoder().encode(fullHeader);
  const out = new Uint8Array(10 + hdrBytes.length + values.length * 4);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0], 0);
  const dv = new DataView(out.buffer);
  dv.setUint16(8, hdrBytes.length, true);
  out.set(hdrBytes, 10);
  const f32 = new Float32Array(values);
  out.set(new Uint8Array(f32.buffer), 10 + hdrBytes.length);
  return out;
}

function makeStoredZip(entries) {
  const localParts = [];
  const cdParts = [];
  let offset = 0;
  const enc = new TextEncoder();

  for (const { name, data } of entries) {
    const nameBytes = enc.encode(name);
    const local = new Uint8Array(30 + nameBytes.length + data.length);
    const ldv = new DataView(local.buffer);
    ldv.setUint32(0, 0x04034b50, true);
    ldv.setUint16(4, 20, true);
    ldv.setUint16(8, 0, true);
    ldv.setUint32(18, data.length, true);
    ldv.setUint32(22, data.length, true);
    ldv.setUint16(26, nameBytes.length, true);
    local.set(nameBytes, 30);
    local.set(data, 30 + nameBytes.length);
    localParts.push(local);

    const cd = new Uint8Array(46 + nameBytes.length);
    const cdv = new DataView(cd.buffer);
    cdv.setUint32(0, 0x02014b50, true);
    cdv.setUint16(4, 20, true);
    cdv.setUint16(6, 20, true);
    cdv.setUint16(10, 0, true);
    cdv.setUint32(20, data.length, true);
    cdv.setUint32(24, data.length, true);
    cdv.setUint16(28, nameBytes.length, true);
    cdv.setUint32(42, offset, true);
    cd.set(nameBytes, 46);
    cdParts.push(cd);

    offset += local.length;
  }

  const cdSize = cdParts.reduce((a, b) => a + b.length, 0);
  const eocd = new Uint8Array(22);
  const edv = new DataView(eocd.buffer);
  edv.setUint32(0, 0x06054b50, true);
  edv.setUint16(8, entries.length, true);
  edv.setUint16(10, entries.length, true);
  edv.setUint32(12, cdSize, true);
  edv.setUint32(16, offset, true);

  const total = offset + cdSize + eocd.length;
  const out = new Uint8Array(total);
  let pos = 0;
  for (const p of [...localParts, ...cdParts, eocd]) {
    out.set(p, pos);
    pos += p.length;
  }
  return out;
}

test("parseNpy, parseNpz, and selectStyleVector unpack float32 voice matrices accurately", async () => {
  const npyA = makeNpyBuffer(3, 4, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
  const parsed = parseNpy(npyA);
  assert.deepEqual(parsed.shape, [3, 4]);
  assert.equal(parsed.rows, 3);
  assert.equal(parsed.cols, 4);
  assert.equal(parsed.data[4], 5);

  const npz = makeStoredZip([{ name: "eleanor.npy", data: npyA }]);
  const unpacked = await parseNpz(npz);
  assert.ok(unpacked.eleanor);
  const sel = selectStyleVector(unpacked.eleanor, 10); // clamps to row 2
  assert.equal(sel.refId, 2);
  assert.deepEqual([...sel.style], [9, 10, 11, 12]);
});

// ── 4. Audio DSP, Spectral Centroid, Timbre Comparison, WAV & Resampling ──────

test("spectral centroid, audio stats, timbre compare, WAV codec, and 24->16 kHz resampling", () => {
  const lowTone = new Float32Array(4096);
  const highTone = new Float32Array(4096);
  for (let i = 0; i < 4096; i++) {
    lowTone[i] = 0.4 * Math.sin((2 * Math.PI * 350 * i) / SAMPLE_RATE);
    highTone[i] = 0.4 * Math.sin((2 * Math.PI * 2800 * i) / SAMPLE_RATE);
  }
  const cLow = computeSpectralCentroidHz(lowTone, SAMPLE_RATE);
  const cHigh = computeSpectralCentroidHz(highTone, SAMPLE_RATE);
  assert.ok(cLow > 250 && cLow < 500, `Expected ~350 Hz centroid, got ${cLow}`);
  assert.ok(cHigh > 2400 && cHigh < 3200, `Expected ~2800 Hz centroid, got ${cHigh}`);
  assert.ok(cHigh > cLow * 4);

  const statsLow = computeAudioStats(lowTone, SAMPLE_RATE);
  const statsHigh = computeAudioStats(highTone, SAMPLE_RATE);
  assert.equal(statsLow.nanCount, 0);
  assert.equal(statsLow.clippedSamples, 0);
  const cmp = compareTimbreAndRate(
    { durSec: 2.0, rmsDb: statsLow.rmsDb, spectralCentroidHz: cLow, zcr: statsLow.zcr, rtf: 0.25 },
    { durSec: 1.5, rmsDb: statsHigh.rmsDb, spectralCentroidHz: cHigh, zcr: statsHigh.zcr, rtf: 0.22 },
  );
  assert.equal(cmp.durationDeltaSec, -0.5);
  assert.equal(cmp.durationRatio, 0.75);
  assert.ok(cmp.centroidDeltaHz > 2000);

  const wav = encodeWavPcm16(lowTone, SAMPLE_RATE);
  assert.equal(wav.byteLength, 44 + lowTone.length * 2);
  const dv = new DataView(wav);
  assert.equal(dv.getUint32(24, true), 24000);

  const pcm16 = resampleLinear(lowTone, SAMPLE_RATE, ASR_SAMPLE_RATE);
  assert.equal(pcm16.length, Math.round(lowTone.length / 1.5));

  const trimmed = trimWaveformTail(new Float32Array(10000), TRIM_TAIL_SAMPLES);
  assert.equal(trimmed.length, 10000 - TRIM_TAIL_SAMPLES);

  const bins = computeWaveformBins(lowTone, 32);
  assert.equal(bins.peaks.length, 32);
  assert.ok(bins.maxPeak > 0.35);
});

// ── 5. Dialogue Parsing, Stitching, SRT, OWASP CSV, Stress Audit & WER Diff ───

test("dialogue script parsing, stitching, SRT, OWASP CSV, stress audit, and WER diff", () => {
  const rows = parseDialogueScript("Eleanor [1.10x]: Hello harbor.\nOtis: Ready to depart.\nPlain narration line.");
  assert.equal(rows.length, 3);
  assert.equal(rows[0].voice, "eleanor");
  assert.equal(rows[0].speed, 1.1);
  assert.equal(rows[1].voice, "otis");
  assert.equal(rows[2].voice, "eleanor");

  const stitched = stitchDialogueTakes(
    [
      { speaker: "Eleanor", voice: "eleanor", speed: 1.0, text: "Line one.", pcm: new Float32Array(24000), ms: 200, rtf: 0.2, rmsDb: -16, peak: 0.6, nanCount: 0 },
      { speaker: "Otis", voice: "otis", speed: 0.95, text: "Line two.", pcm: new Float32Array(12000), ms: 120, rtf: 0.24, rmsDb: -15, peak: 0.7, nanCount: 0 },
    ],
    SAMPLE_RATE,
    0.5,
  );
  assert.equal(stitched.pcm.length, 24000 + 12000 + 12000);
  assert.equal(stitched.segments.length, 2);
  assert.equal(stitched.segments[1].startSec, 1.5);
  assert.equal(formatSrtTimestamp(1.5), "00:00:01,500");

  const srt = buildSrtFromSegments(stitched.segments);
  assert.match(srt, /00:00:00,000 --> 00:00:01,000/);
  assert.match(srt, /Eleanor: Line one\./);

  // OWASP CSV formula injection neutralization
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd"), "'-cmd");
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=cmd"), "'\t=cmd");
  assert.equal(formatCsvRows([], ["line", "speaker"]), "line,speaker\r\n");
  assert.equal(sanitizeExportText("ok\u0007\r\nnext"), "ok\nnext");
  const json = JSON.parse(formatJsonExport({ ms: 250 }));
  assert.equal(json.upstreamModel, HF_MODEL_ID);
  assert.equal(json.sampleRate, 24000);

  // Stress audit
  const okAudit = auditStressTake(STRESS_SUITE_CASES[0], { peak: 0.72, clippingPct: 0, rtf: 0.24, durSec: 3.1, ms: 740, rmsDb: -16, nanCount: 0, oovWords: [] });
  assert.equal(okAudit.verdict, "PASS");
  const warnAudit = auditStressTake(STRESS_SUITE_CASES[4], { peak: 0.995, clippingPct: 0.3, rtf: 0.3, durSec: 2.5, ms: 750, rmsDb: -12, nanCount: 0, oovWords: [] });
  assert.equal(warnAudit.verdict, "WARN");
  const failAudit = auditStressTake(STRESS_SUITE_CASES[0], { peak: 0, clippingPct: 0, rtf: 0, durSec: 0, ms: 10, rmsDb: -96, nanCount: 2, oovWords: [] });
  assert.equal(failAudit.verdict, "FAIL");

  // Round-trip WER & word diff
  const exact = computeWerAndDiff("Local speech synthesis runs offline.", "local speech synthesis runs offline");
  assert.equal(exact.wer, 0);
  assert.equal(exact.matchPct, 100);
  const partial = computeWerAndDiff("one two three four", "one too three");
  assert.equal(partial.substitutions, 1);
  assert.equal(partial.deletions, 1);
  assert.equal(partial.edits, 2);
  assert.equal(partial.matchPct, 50);
});

// ── 6. Mocked Worker Clients: Coalesced Load, FIFO, Crash Teardown & Dispose ──

function createMockWorkerFactory() {
  const spawned = [];
  const factory = (url) => {
    const listeners = { message: [], error: [], messageerror: [] };
    const w = {
      url: String(url),
      posted: [],
      terminated: false,
      addEventListener(type, fn) {
        listeners[type]?.push(fn);
      },
      postMessage(msg) {
        this.posted.push(msg);
      },
      terminate() {
        this.terminated = true;
      },
      emit(type, payload) {
        for (const fn of listeners[type] || []) fn(payload);
      },
    };
    spawned.push(w);
    return w;
  };
  return { spawned, factory };
}

test("KittenPicoEngine and MoonshineStage2Client enforce FIFO, coalesced load, teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new KittenPicoEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("error", { message: "ORT WASM init failed" });
  await assert.rejects(l1, /ORT WASM init failed/);
  await assert.rejects(l2, /ORT WASM init failed/);
  assert.equal(spawned[0].terminated, true);

  const l3 = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "int8", sizeMB: 13.46, voices: ["eleanor", "edith", "otis", "frank"] },
  });
  await l3;

  const s1 = engine.synthesize("Hello harbor.", { voice: "eleanor", speed: 1.0 });
  const s2 = engine.synthesize("Second line.", { voice: "otis", speed: 1.1 });
  assert.equal(spawned[1].posted.filter((m) => m.type === "synthesize").length, 1);

  const id1 = spawned[1].posted.find((m) => m.type === "synthesize").id;
  spawned[1].emit("message", {
    data: { type: "result", id: id1, pcm: new Float32Array(2400), rate: 24000, durSec: 0.1, ms: 25, rtf: 0.25, nanCount: 0 },
  });
  assert.equal((await s1).rate, 24000);
  assert.equal(spawned[1].posted.filter((m) => m.type === "synthesize").length, 2);

  engine.dispose("Released");
  await assert.rejects(s2, (err) => isDisposedError(err));
  assert.equal(spawned[1].terminated, true);
  assert.ok(spawned[1].posted.some((m) => m.type === "dispose"));

  // Stage 2 MoonshineStage2Client strictly reuses ../moonshine-tiny/worker.js
  const m2 = createMockWorkerFactory();
  const mClient = new MoonshineStage2Client({ workerFactory: m2.factory });
  const ml = mClient.load();
  assert.match(m2.spawned[0].url, /models\/moonshine-tiny\/worker\.js$/);
  m2.spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 28.18 },
  });
  await ml;

  const t1 = mClient.transcribe(new Float32Array(16000), { audioDur: 1.0 });
  const t2 = mClient.transcribe(new Float32Array(16000), { audioDur: 1.0 });
  assert.equal(m2.spawned[0].posted.filter((m) => m.type === "transcribe").length, 1);
  mClient.dispose("Stage 2 released");
  await assert.rejects(t1, (err) => err?.isDisposed === true);
  await assert.rejects(t2, (err) => err?.isDisposed === true);
  assert.equal(m2.spawned[0].terminated, true);
  assert.ok(m2.spawned[0].posted.some((m) => m.type === "dispose"));

  assert.equal(formatDisposeStatus("Kitten TTS 2 Pico", "Model load failed"), null);
  assert.match(formatDisposeStatus("Kitten TTS 2 Pico", "Cache cleared"), /cached files cleared/i);
  assert.match(formatDisposeStatus("Stage 1", "Released", "Stage 2 stays ready."), /Stage 2 stays ready\./);
});

// ── 7. Static Contracts, Pin Hygiene, Show-Code AST Balance & Schema Gates ───

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function stripCommentsAndStrings(src) {
  let out = "";
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    const nxt = src[i + 1];
    if (ch === "/" && nxt === "/") {
      while (i < src.length && src[i] !== "\n") {
        out += " ";
        i++;
      }
    } else if (ch === "/" && nxt === "*") {
      out += "  ";
      i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) {
        out += "  ";
        i += 2;
      }
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const q = ch;
      out += q;
      i++;
      while (i < src.length && src[i] !== q) {
        if (src[i] === "\\") {
          out += "  ";
          i += 2;
        } else {
          out += src[i] === "\n" ? "\n" : " ";
          i++;
        }
      }
      if (i < src.length) {
        out += q;
        i++;
      }
    } else {
      out += ch;
      i++;
    }
  }
  return out;
}

test("all 5 Kitten TTS 2 Pico routes, worker, JS/CSS, Show the code, and metadata satisfy gate invariants", () => {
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

  // Zero bundled audio/raster media files & zero acceptance.json
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const pinRe = /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad, never --ok/--err`);
    if (f.endsWith(".css") || f.endsWith(".js") || f.endsWith(".mjs") || f.endsWith(".html")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} must contain zero raw hex colors`);
      assert.doesNotMatch(src, /\b9999?px\b/, `${rel} must not use 999px/9999px pill radii`);
    }
    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /\bdashed\b/, `${rel} must not use dashed borders`);
    }
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Invalid semver pin "${m[0]}" in ${rel}`);
    }

    if (f.endsWith(".js") || f.endsWith(".mjs")) {
      const scan = stripCommentsAndStrings(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(m, null, `Non-literal stage load in ${rel}: ${m ? src.slice(m.index, m.index + 80) : ""}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStrings(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(m, null, `Non-literal stage load in ${rel}: ${m ? sm[1].slice(m.index, m.index + 80) : ""}`);
        }
      }
    }
  }

  // CSS contract: explicit [hidden]{display:none!important}
  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "pico.css"), "utf8");
  assert.match(cssSrc, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);

  // Worker checks: isolated ORT 1.21.0 WASM, literal HF URL, FIFO opQueue, epochs, release
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  assert.match(workerSrc, /https:\/\/huggingface\.co\/KittenML\/kitten-tts-2-pico\/resolve\/main/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);
  assert.match(workerSrc, /release\?\.\(\)/);

  const routes = [
    { rel: "models/kitten-tts-2-pico/index.html", canonical: "https://webai.show/models/kitten-tts-2-pico/" },
    { rel: "models/kitten-tts-2-pico/basics/index.html", canonical: "https://webai.show/models/kitten-tts-2-pico/basics/" },
    { rel: "models/kitten-tts-2-pico/practical/index.html", canonical: "https://webai.show/models/kitten-tts-2-pico/practical/" },
    { rel: "models/kitten-tts-2-pico/wild/index.html", canonical: "https://webai.show/models/kitten-tts-2-pico/wild/" },
    { rel: "models/kitten-tts-2-pico/multi-model/index.html", canonical: "https://webai.show/models/kitten-tts-2-pico/multi-model/" },
  ];

  let totalShowCode = 0;
  for (const { rel, canonical } of routes) {
    const routePath = path.join(ROOT, rel);
    const html = fs.readFileSync(routePath, "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical mismatch`);
    assert.match(html, /<main id="content" tabindex="-1">/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"KittenML\/kitten-tts-2-pico"/);
    assert.match(html, /isDisposedError/);
    assert.match(html, /pagehide/);

    const dir = path.dirname(routePath);
    for (
      const m of html.matchAll(
        /<details\s+class="show-code"\s+data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)">\s*<summary>/g,
      )
    ) {
      totalShowCode += 1;
      const srcPath = path.resolve(dir, m[1]);
      const startLine = Number(m[2]);
      const endLine = Number(m[3]);
      assert.ok(fs.existsSync(srcPath), `${rel}: missing show-code target ${m[1]}`);
      const lines = fs.readFileSync(srcPath, "utf8").split("\n");
      assert.ok(startLine >= 1 && endLine <= lines.length && startLine < endLine);
      assert.match(lines[startLine - 1], /^(?:export\s+)?(?:async\s+)?(?:function|class|const)\s+/);
      assert.equal(lines[endLine - 1], "}");
      // Verify slice is syntactically balanced JS via Node's built-in vm.Script
      const slice = lines.slice(startLine - 1, endLine).join("\n").replace(/^export\s+/, "");
      assert.doesNotThrow(
        () => new vm.Script(slice),
        `${rel}: show-code slice ${m[1]}:${m[2]}-${m[3]} must parse as balanced JS`,
      );
    }
  }
  assert.equal(totalShowCode, 11);

  // Overview At-a-glance & Multi-model Pack Bar checks
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.ok(overviewHtml.includes("KittenML/kitten-tts-2-pico"));
  assert.ok(overviewHtml.includes("text-to-speech"));
  assert.ok(overviewHtml.includes("int8"));

  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /tuckIndividual:\s*true/);
  assert.match(mmHtml, /modelId:\s*"onnx-community\/moonshine-tiny-ONNX"/);

  // Conformance & Critique schema checks
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.id, "kitten-tts-2-pico");
  assert.equal(suite.identity.hfId, "KittenML/kitten-tts-2-pico");
  assert.equal(suite.identity.task, "text-to-speech");

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.equal(critique.id, "kitten-tts-2-pico");
  assert.ok(critique.guidanceConsulted.length >= 4);
});
