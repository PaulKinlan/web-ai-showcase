import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ALL_SYMBOLS,
  basicEnglishTokenize,
  blendStyleVectors,
  buildTokenIds,
  computeAudioStats,
  computeWer,
  concatAudioClips,
  effectiveSpeedForVoice,
  encodeWav24k,
  ensurePunctuation,
  interpolateStyleVectors,
  normalizeTextForTts,
  numberToWords,
  parseDialogueScript,
  parseNpy,
  parseNpz,
  resamplePcm,
  resolveVoiceKey,
  SAMPLE_RATE,
  selectStyleVector,
  splitForPhonemizer,
  splitTextChunks,
  TextCleaner,
  trimWaveformTail,
  vectorCosineSimilarity,
  vectorL2Norm,
  VOICES,
} from "../models/kitten-tts-nano-0-8/kitten-core.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

function buildNpyBytes(shape, values, version = 1) {
  const shapeStr = shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(", ")})`;
  const headerObj = `{'descr': '<f4', 'fortran_order': False, 'shape': ${shapeStr}, }`;
  const preambleLen = version === 1 ? 10 : 12;
  const padNeeded = (16 - ((preambleLen + headerObj.length + 1) % 16)) % 16;
  const headerStr = headerObj + " ".repeat(padNeeded) + "\n";
  const headerBytes = new TextEncoder().encode(headerStr);
  const f32 = new Float32Array(values);
  const out = new Uint8Array(preambleLen + headerBytes.length + f32.byteLength);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, version, 0], 0);
  const dv = new DataView(out.buffer);
  if (version === 1) dv.setUint16(8, headerBytes.length, true);
  else dv.setUint32(8, headerBytes.length, true);
  out.set(headerBytes, preambleLen);
  out.set(new Uint8Array(f32.buffer), preambleLen + headerBytes.length);
  return out;
}

async function deflateRaw(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("deflate-raw"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** Build a synthetic ZIP archive (optionally with ZIP64 0xFFFFFFFF local/CD sizes or deflate). */
async function buildZip(entries, { useZip64 = false, compress = false } = {}) {
  const localParts = [];
  const cdParts = [];
  let offset = 0;

  for (const { name, data } of entries) {
    const nameBytes = new TextEncoder().encode(name);
    const payload = compress ? await deflateRaw(data) : data;
    const method = compress ? 8 : 0;

    let lExtra = new Uint8Array(0);
    if (useZip64) {
      lExtra = new Uint8Array(20);
      const ldv = new DataView(lExtra.buffer);
      ldv.setUint16(0, 0x0001, true);
      ldv.setUint16(2, 16, true);
      ldv.setBigUint64(4, BigInt(data.byteLength), true);
      ldv.setBigUint64(12, BigInt(payload.byteLength), true);
    }

    const lfh = new Uint8Array(30 + nameBytes.length + lExtra.length);
    const ldv = new DataView(lfh.buffer);
    ldv.setUint32(0, 0x04034b50, true);
    ldv.setUint16(4, useZip64 ? 45 : 20, true);
    ldv.setUint16(8, method, true);
    ldv.setUint32(18, useZip64 ? 0xffffffff : payload.byteLength, true);
    ldv.setUint32(22, useZip64 ? 0xffffffff : data.byteLength, true);
    ldv.setUint16(26, nameBytes.length, true);
    ldv.setUint16(28, lExtra.length, true);
    lfh.set(nameBytes, 30);
    lfh.set(lExtra, 30 + nameBytes.length);

    let cdExtra = new Uint8Array(0);
    if (useZip64) {
      cdExtra = new Uint8Array(20);
      const edv = new DataView(cdExtra.buffer);
      edv.setUint16(0, 0x0001, true);
      edv.setUint16(2, 16, true);
      edv.setBigUint64(4, BigInt(data.byteLength), true);
      edv.setBigUint64(12, BigInt(payload.byteLength), true);
    }

    const cdh = new Uint8Array(46 + nameBytes.length + cdExtra.length);
    const cdv = new DataView(cdh.buffer);
    cdv.setUint32(0, 0x02014b50, true);
    cdv.setUint16(4, 45, true);
    cdv.setUint16(6, useZip64 ? 45 : 20, true);
    cdv.setUint16(10, method, true);
    cdv.setUint32(20, useZip64 ? 0xffffffff : payload.byteLength, true);
    cdv.setUint32(24, useZip64 ? 0xffffffff : data.byteLength, true);
    cdv.setUint16(28, nameBytes.length, true);
    cdv.setUint16(30, cdExtra.length, true);
    cdv.setUint32(42, offset, true);
    cdh.set(nameBytes, 46);
    cdh.set(cdExtra, 46 + nameBytes.length);

    localParts.push(lfh, payload);
    cdParts.push(cdh);
    offset += lfh.byteLength + payload.byteLength;
  }

  const cdOffset = offset;
  const cdSize = cdParts.reduce((s, p) => s + p.byteLength, 0);
  const eocd = new Uint8Array(22);
  const edv = new DataView(eocd.buffer);
  edv.setUint32(0, 0x06054b50, true);
  edv.setUint16(8, entries.length, true);
  edv.setUint16(10, entries.length, true);
  edv.setUint32(12, cdSize, true);
  edv.setUint32(16, cdOffset, true);

  const totalLen = offset + cdSize + eocd.byteLength;
  const out = new Uint8Array(totalLen);
  let pos = 0;
  for (const part of [...localParts, ...cdParts, eocd]) {
    out.set(part, pos);
    pos += part.byteLength;
  }
  return out;
}

test("TextCleaner matches exact 178-symbol upstream KittenTTS index table and Unicode IPA tokenization", () => {
  assert.equal(ALL_SYMBOLS.length, 178);
  const cleaner = new TextCleaner();
  assert.equal(cleaner.wordIndexDictionary.get("$"), 0);
  assert.equal(cleaner.wordIndexDictionary.get("…"), 10);
  assert.equal(cleaner.wordIndexDictionary.get('"'), 15); // last-write-wins over indices 11, 14, 15
  assert.equal(cleaner.wordIndexDictionary.get(" "), 16);
  assert.equal(cleaner.wordIndexDictionary.get("A"), 17);
  assert.equal(cleaner.wordIndexDictionary.get("ɑ"), 69);
  assert.equal(cleaner.wordIndexDictionary.get("'"), 176); // last-write-wins over 174 & 176
  assert.equal(cleaner.wordIndexDictionary.get("ᵻ"), 177);

  // Unicode IPA words (including modifier letters ˈ ˌ ː ɚ ᵻ) stay intact; punctuation separates cleanly
  const sample = "ðə kwˈɪk bɹˈaʊn fˈɑːks, dʒˈʌmps ˌoʊvɚ ðə lˈeɪzi dˈɑːɡ!";
  const tokens = basicEnglishTokenize(sample);
  assert.deepEqual(tokens, [
    "ðə", "kwˈɪk", "bɹˈaʊn", "fˈɑːks", ",", "dʒˈʌmps", "ˌoʊvɚ", "ðə", "lˈeɪzi", "dˈɑːɡ", "!",
  ]);

  const built = buildTokenIds("həlˈoʊ, wˈɜːld!");
  assert.equal(built.wrappedIds[0], 0);
  assert.equal(built.wrappedIds.at(-2), 10);
  assert.equal(built.wrappedIds.at(-1), 0);
  assert.ok(built.tensorData instanceof BigInt64Array);
  assert.equal(built.tensorData.length, built.wrappedIds.length);
  assert.equal(built.skipped.length, 0);
});

test("Voice aliases, speed priors, text normalization, chunking, and phonemizer punctuation splitting work cleanly", () => {
  assert.equal(VOICES.length, 8);
  assert.equal(resolveVoiceKey("Bella"), "expr-voice-2-f");
  assert.equal(resolveVoiceKey("hugo"), "expr-voice-4-m");
  assert.equal(resolveVoiceKey("expr-voice-5-m"), "expr-voice-5-m");
  assert.equal(resolveVoiceKey("unknown-voice"), "expr-voice-2-f");

  assert.equal(effectiveSpeedForVoice(1.0, "expr-voice-2-f").effectiveSpeed, 0.8);
  assert.equal(effectiveSpeedForVoice(1.0, "expr-voice-4-m").effectiveSpeed, 0.9);
  assert.equal(effectiveSpeedForVoice(1.25, "expr-voice-4-m").effectiveSpeed, 1.125);

  assert.equal(numberToWords(0), "zero");
  assert.equal(numberToWords(1200), "twelve hundred");
  assert.equal(numberToWords(24000), "twenty four thousand");

  const norm = normalizeTextForTts("Dr. Maya paid $4.50 at 95% speed for 0.8 models.");
  assert.match(norm, /Doctor Maya paid four dollars and fifty cents at ninety five percent speed for zero point eight models\./);

  assert.equal(ensurePunctuation("Hello world"), "Hello world,");
  assert.equal(ensurePunctuation("Hello world!"), "Hello world!");

  const chunks = splitTextChunks("Dr. Smith arrived early. He tested two sentences!", 400);
  assert.equal(chunks.length, 2);
  assert.equal(chunks[0], "Dr. Smith arrived early.");
  assert.equal(chunks[1], "He tested two sentences!");

  const parts = splitForPhonemizer("Hello, world! Ready?");
  assert.deepEqual(parts, [
    { kind: "text", value: "Hello" },
    { kind: "punct", value: "," },
    { kind: "text", value: "world" },
    { kind: "punct", value: "!" },
    { kind: "text", value: "Ready" },
    { kind: "punct", value: "?" },
  ]);
});

test("parseNpy and parseNpz decode standard stored, ZIP64 extra-field, and deflate-compressed archives", async () => {
  const npyA = buildNpyBytes([2, 4], [1, 2, 3, 4, 5, 6, 7, 8], 1);
  const npyB = buildNpyBytes([2, 4], [-1, 0.5, 2.25, -3.5, 4, 3, 2, 1], 2);

  // Direct parseNpy on unaligned subarray
  const padded = new Uint8Array(npyA.byteLength + 3);
  padded.set(npyA, 3);
  const parsedUnaligned = parseNpy(padded.subarray(3));
  assert.deepEqual(parsedUnaligned.shape, [2, 4]);
  assert.deepEqual(Array.from(parsedUnaligned.data), [1, 2, 3, 4, 5, 6, 7, 8]);

  // Standard stored NPZ
  const zipStored = await buildZip([
    { name: "expr-voice-2-f.npy", data: npyA },
    { name: "expr-voice-3-m.npy", data: npyB },
  ]);
  const resStored = await parseNpz(zipStored);
  assert.deepEqual(resStored["expr-voice-2-f"].shape, [2, 4]);
  assert.deepEqual(Array.from(resStored["expr-voice-3-m"].data), [-1, 0.5, 2.25, -3.5, 4, 3, 2, 1]);

  // ZIP64 sentinel (0xFFFFFFFF sizes — exact format used by NumPy voices.npz)
  const zip64 = await buildZip(
    [{ name: "expr-voice-2-f.npy", data: npyA }],
    { useZip64: true, compress: false },
  );
  const res64 = await parseNpz(zip64);
  assert.equal(res64["expr-voice-2-f"].rows, 2);
  assert.equal(res64["expr-voice-2-f"].cols, 4);
  assert.deepEqual(Array.from(res64["expr-voice-2-f"].data), [1, 2, 3, 4, 5, 6, 7, 8]);

  // Deflate-compressed NPZ (method 8 via DecompressionStream)
  const zipDeflate = await buildZip(
    [{ name: "expr-voice-4-m.npy", data: npyB }],
    { useZip64: false, compress: true },
  );
  const resDeflate = await parseNpz(zipDeflate);
  assert.deepEqual(Array.from(resDeflate["expr-voice-4-m"].data), [-1, 0.5, 2.25, -3.5, 4, 3, 2, 1]);
});

test("Style vector selection, interpolation, barycentric blending, WAV encoding, resampling, dialogue, and WER work accurately", () => {
  const mat = { rows: 3, cols: 4, data: new Float32Array([1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 0]) };
  const sel0 = selectStyleVector(mat, 0);
  assert.equal(sel0.refId, 0);
  assert.deepEqual(Array.from(sel0.style), [1, 0, 0, 0]);
  const selClamp = selectStyleVector(mat, 999);
  assert.equal(selClamp.refId, 2);
  assert.deepEqual(Array.from(selClamp.style), [0, 0, 3, 0]);

  const mid = interpolateStyleVectors(new Float32Array([1, 0]), new Float32Array([0, 1]), 0.25);
  assert.deepEqual(Array.from(mid), [0.75, 0.25]);

  const bary = blendStyleVectors([
    { vector: new Float32Array([3, 0]), weight: 1 },
    { vector: new Float32Array([0, 6]), weight: 2 },
  ]);
  assert.ok(Math.abs(bary[0] - 1) < 1e-6);
  assert.ok(Math.abs(bary[1] - 4) < 1e-6);
  assert.ok(Math.abs(vectorL2Norm(new Float32Array([3, 4])) - 5) < 1e-6);
  assert.ok(Math.abs(vectorCosineSimilarity(new Float32Array([1, 0]), new Float32Array([1, 0])) - 1) < 1e-6);

  // Audio helpers
  const tone = new Float32Array(SAMPLE_RATE); // 1.0 s @ 24 kHz
  for (let i = 0; i < tone.length; i++) tone[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE);
  const trimmed = trimWaveformTail(tone, 5000);
  assert.equal(trimmed.length, SAMPLE_RATE - 5000);

  const stats = computeAudioStats(tone);
  assert.equal(stats.finite, true);
  assert.ok(stats.rms > 0.3 && stats.rms < 0.4);

  const wav = encodeWav24k(tone, SAMPLE_RATE);
  assert.equal(wav.byteLength, 44 + tone.length * 2);
  const dv = new DataView(wav);
  assert.equal(dv.getUint32(24, true), 24000);

  const joined = concatAudioClips([tone, tone], SAMPLE_RATE, 0.25);
  assert.equal(joined.length, tone.length * 2 + 6000);

  const pcm16k = resamplePcm(tone, 24000, 16000);
  assert.equal(pcm16k.length, 16000);

  const turns = parseDialogueScript("# note\nBella: Hello there.\nHugo [1.2x]: Crisp and fast!\nPlain line");
  assert.equal(turns.length, 3);
  assert.deepEqual(turns[0], { voice: "Bella", speed: 1.0, text: "Hello there." });
  assert.deepEqual(turns[1], { voice: "Hugo", speed: 1.2, text: "Crisp and fast!" });
  assert.deepEqual(turns[2], { voice: "Bella", speed: 1.0, text: "Plain line" });

  const exact = computeWer("The quick brown fox!", "the quick brown fox");
  assert.equal(exact.wer, 0);
  assert.equal(exact.matchPct, 100);
  assert.equal(exact.ops.every((o) => o.type === "eq"), true);

  const sub = computeWer("one two three four", "one two tree four");
  assert.equal(sub.edits, 1);
  assert.equal(sub.wer, 0.25);
  assert.equal(sub.matchPct, 75);
  assert.equal(sub.ops.filter((o) => o.type === "sub").length, 1);
});

test("All 5 KittenTTS Nano 0.8 routes satisfy design tokens, <main>, literal modelId, ORT 1.21.0 pin discipline, and zero bundled media", () => {
  const dir = path.join(ROOT, "models/kitten-tts-nano-0-8");
  const allFiles = [];
  const walk = (d) => {
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, ent.name);
      if (ent.isDirectory()) walk(p);
      else allFiles.push(p);
    }
  };
  walk(dir);

  // Zero bundled audio or raster files
  for (const f of allFiles) {
    assert.doesNotMatch(
      f,
      /\.(wav|mp3|ogg|flac|m4a|webm|mp4|png|jpe?g|webp|gif|bmp)$/i,
      `Unexpected bundled media file: ${f}`,
    );
    // Strict pin hygiene: onnxruntime-web@1.21.0 must never be followed by punctuation
    const content = fs.readFileSync(f, "utf8");
    for (const m of content.matchAll(/onnxruntime-web@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\r\n]*)/g)) {
      assert.equal(m[1], "1.21.0", `Invalid ORT version token "${m[1]}" in ${f}`);
    }
  }

  const worker = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(worker, /onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  assert.match(worker, /phonemizer@1\.2\.1\/dist\/phonemizer\.js/);

  const routes = [
    "models/kitten-tts-nano-0-8/index.html",
    "models/kitten-tts-nano-0-8/basics/index.html",
    "models/kitten-tts-nano-0-8/practical/index.html",
    "models/kitten-tts-nano-0-8/wild/index.html",
    "models/kitten-tts-nano-0-8/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/models\/kitten-tts-nano-0-8\//);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /<main>/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader/);
    assert.match(html, /modelId:\s*"KittenML\/kitten-tts-nano-0\.8-int8"/);
    assert.match(html, /onDispose:/);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens only (no raw hex)`,
      );
    }
  }

  // Verify basics/ Show the code data-lines ranges are in bounds and point at the declared functions
  const basicsHtml = fs.readFileSync(path.join(dir, "basics/index.html"), "utf8");
  const coreLines = fs.readFileSync(path.join(dir, "kitten-core.mjs"), "utf8").split("\n");
  const workerLines = worker.split("\n");

  const coreMatch = basicsHtml.match(/data-src="\/web-ai-showcase\/models\/kitten-tts-nano-0-8\/kitten-core\.mjs"[\s\S]*?data-lines="(\d+)-(\d+)"/);
  assert.ok(coreMatch, "basics/index.html must include Show the code for kitten-core.mjs");
  const coreSlice = coreLines.slice(Number(coreMatch[1]) - 1, Number(coreMatch[2])).join("\n");
  assert.match(coreSlice, /^export class TextCleaner \{/);
  assert.match(coreSlice, /export function buildTokenIds/);
  assert.equal(coreSlice.trimEnd().endsWith("}"), true, "kitten-core.mjs slice must end on a complete block");

  const workerMatch = basicsHtml.match(/data-src="\/web-ai-showcase\/models\/kitten-tts-nano-0-8\/worker\.js"[\s\S]*?data-lines="(\d+)-(\d+)"/);
  assert.ok(workerMatch, "basics/index.html must include Show the code for worker.js");
  const workerSlice = workerLines.slice(Number(workerMatch[1]) - 1, Number(workerMatch[2])).join("\n");
  assert.match(workerSlice, /^async function phonemizeChunk/);
  assert.match(workerSlice, /async function runOnnxChunk/);
  assert.equal(workerSlice.trimEnd().endsWith("}"), true, "worker.js slice must end on a complete function boundary");
});

test("kitten-core edge-case guards reject malformed headers/rates and sanitize NaN alpha & non-finite PCM", async () => {
  // NaN alpha falls back to 0.5 midpoint instead of propagating NaN
  const blended = interpolateStyleVectors(new Float32Array([2, 4]), new Float32Array([6, 8]), Number.NaN);
  assert.deepEqual(Array.from(blended), [4, 6]);

  // NPY v2 short buffer (< 12 bytes) throws cleanly
  const shortV2 = new Uint8Array([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 2, 0, 0, 0]);
  assert.throws(() => parseNpy(shortV2), /v2\/v3 buffer too short/i);

  // Truncated CD entry in NPZ throws cleanly
  const badCd = new Uint8Array(68);
  const dv = new DataView(badCd.buffer);
  dv.setUint32(0, 0x02014b50, true); // CD header at offset 0
  dv.setUint16(28, 999, true); // bogus nameLen exceeding buffer
  dv.setUint32(46, 0x06054b50, true); // EOCD at offset 46
  dv.setUint16(46 + 10, 1, true);
  dv.setUint32(46 + 16, 0, true);
  await assert.rejects(() => parseNpz(badCd), /exceeds archive bounds/i);

  // Empty voice matrix throws cleanly
  assert.throws(() => selectStyleVector({ rows: 0, cols: 4, data: new Float32Array(0) }, 5), /no valid style rows/i);

  // Non-finite samples sanitize to 0 in WAV encoding
  const wav = encodeWav24k(new Float32Array([Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 0.5]), 24000);
  const wdv = new DataView(wav);
  assert.equal(wdv.getInt16(44, true), 0);
  assert.equal(wdv.getInt16(46, true), 0);
  assert.equal(wdv.getInt16(48, true), 0);
  assert.ok(wdv.getInt16(50, true) > 16000);

  // Non-positive sample rates throw cleanly
  assert.throws(() => resamplePcm(new Float32Array([0.1, 0.2]), 0, 16000), /positive/i);
  assert.throws(() => resamplePcm(new Float32Array([0.1, 0.2]), 24000, -1), /positive/i);
});

test("KittenEngine coalesces concurrent load(), recovers via fresh worker on error/messageerror, and rejects in-flight work on dispose()", async () => {
  const { KittenEngine } = await import("../models/kitten-tts-nano-0-8/kitten.js");
  const instances = [];
  const prevWorker = globalThis.Worker;
  globalThis.Worker = class FakeWorker {
    constructor(url) {
      this.url = url;
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
      instances.push(this);
    }
    addEventListener(ev, fn) {
      this.listeners.set(ev, fn);
    }
    emit(ev, payload) {
      this.listeners.get(ev)?.(payload);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated = true;
    }
  };
  try {
    const engine = new KittenEngine();

    // 1. Concurrent load() coalesces into a single { type: "load" } message
    const p1 = engine.load();
    const p2 = engine.load();
    assert.equal(instances.length, 1);
    assert.equal(instances[0].posted.filter((m) => m.type === "load").length, 1);

    // 2. Worker "error" event terminates & clears dead worker, rejecting waiters, so Retry spawns a fresh worker
    instances[0].emit("error", { message: "WASM script crash" });
    await assert.rejects(p1, /WASM script crash/);
    await assert.rejects(p2, /WASM script crash/);
    assert.equal(instances[0].terminated, true);
    assert.equal(engine.worker, null);

    // 3. Retry spawns worker #2; "messageerror" also terminates & clears so Retry spawns worker #3
    const pRetry1 = engine.load();
    assert.equal(instances.length, 2);
    instances[1].emit("messageerror", {});
    await assert.rejects(pRetry1, /deserialization failed/i);
    assert.equal(instances[1].terminated, true);
    assert.equal(engine.worker, null);

    // 4. Retry #2 spawns worker #3 and resolves cleanly when ready arrives
    const pRetry2 = engine.load();
    assert.equal(instances.length, 3);
    instances[2].emit("message", { data: { type: "ready", device: "wasm" } });
    await pRetry2;
    assert.equal(engine.ready, true);

    // 5. dispose() terminates active worker and rejects in-flight synthesize() cleanly
    const inFlight = engine.synthesize("Pending utterance");
    engine.dispose("Released mid-run");
    await assert.rejects(inFlight, /Released mid-run/);
    assert.equal(instances[2].terminated, true);
    assert.equal(engine.ready, false);
    assert.equal(engine.worker, null);
    assert.ok(instances[2].posted.some((m) => m.type === "dispose"));
  } finally {
    globalThis.Worker = prevWorker;
  }
});

test("MoonshineWorkerClient enforces single-flight load(), cleans up on error/messageerror, and rejects pending work on dispose()", async () => {
  const { MoonshineWorkerClient } = await import("../models/kitten-tts-nano-0-8/kitten.js");
  const instances = [];
  const prevWorker = globalThis.Worker;
  globalThis.Worker = class FakeWorker {
    constructor(url) {
      this.url = url;
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
      instances.push(this);
    }
    addEventListener(ev, fn) {
      this.listeners.set(ev, fn);
    }
    emit(ev, payload) {
      this.listeners.get(ev)?.(payload);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated = true;
    }
  };
  try {
    const client = new MoonshineWorkerClient();
    const l1 = client.load();
    const l2 = client.load();
    assert.equal(instances.length, 1);
    assert.match(instances[0].url, /\/models\/moonshine-asr\/worker\.js$/);
    assert.equal(instances[0].posted.filter((m) => m.type === "load").length, 1);

    // Load-phase worker error message cleans up and terminates worker so Retry creates a fresh one
    instances[0].emit("message", { data: { type: "error", message: "Network offline" } });
    await assert.rejects(l1, /Network offline/);
    await assert.rejects(l2, /Network offline/);
    assert.equal(instances[0].terminated, true);
    assert.equal(client.worker, null);

    // Retry spawns worker #2 and succeeds
    const l3 = client.load();
    assert.equal(instances.length, 2);
    instances[1].emit("message", { data: { type: "ready", device: "wasm" } });
    await l3;
    assert.equal(client.ready, true);

    // dispose() mid-transcribe rejects cleanly and terminates worker
    const tx = client.transcribe(new Float32Array(1600), 0.1);
    client.dispose("Stage 2 released");
    await assert.rejects(tx, /Stage 2 released/);
    assert.equal(instances[1].terminated, true);
    assert.equal(client.worker, null);
  } finally {
    globalThis.Worker = prevWorker;
  }
});
