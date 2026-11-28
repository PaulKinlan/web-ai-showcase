// Unit, binary CR01 framing, 16-byte voiceprint seal, FIFO worker lifecycle, guarded MicRecorder,
// loader state-machine, and strict design-system/static invariant tests for /showcases/codec-radio/
// ("Codec Radio — 1 kbps Neural Voice Postcard & Walkie-Talkie").
// Strictly browser-free & network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  applyTierAblation,
  CODEC_ONLY_MB,
  compareVoiceprintDigests,
  compareVoiceprintToDigest,
  computeAudioRms,
  computePostcardBudget,
  computeSnrAndEnvelope,
  cosineSimilarity,
  crc16Ccitt,
  csvSafeCell,
  CURATED_PRESETS,
  decodeBase64Url,
  EMBEDDING_DIM,
  encodeBase64Url,
  encodeMonoWav,
  encodePostcardHash,
  evaluateTurnGate,
  evaluateVoiceprintSeal,
  formatByteSize,
  formatPostcardTelemetryCsv,
  formatPostcardTelemetryJson,
  FULL_STACK_MB,
  getPresetById,
  l2Normalize,
  MAX_HASH_CHARS,
  normalizeCodeTiers,
  pack12BitTokens,
  packPostcard,
  parsePostcardHash,
  parseWavToFloat32,
  POSTCARD_MAGIC,
  quantizeVoiceprint16,
  resampleLinear,
  SNAC_SAMPLE_RATE,
  SPEECH_SAMPLE_RATE,
  STAGE_IDS,
  STAGE_SPECS,
  unpack12BitTokens,
  unpackPostcard,
  VOICEPRINT_BYTES,
  voiceprintDigestToHex,
} from "../showcases/codec-radio/codec-radio-core.mjs";
import {
  applyStandaloneHostMode,
  driveLoaderElement,
  isDisposedError,
  RadioMicRecorder,
  SmartTurnStageClient,
  SnacStageClient,
  STAGE_WORKER_URLS,
  WeSpeakerStageClient,
} from "../showcases/codec-radio/codec-radio.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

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
    postMessage(msg, transfer) {
      posted.push({ msg, transfer: transfer || [] });
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of [...(listeners.get(type) || [])]) fn(payload);
    },
  };
}

function parseWebpDimensions(buf) {
  assert.equal(buf.subarray(0, 4).toString("ascii"), "RIFF", "thumbnail must have RIFF header");
  assert.equal(buf.subarray(8, 12).toString("ascii"), "WEBP", "thumbnail must have WEBP signature");
  const chunk = buf.subarray(12, 16).toString("ascii");
  if (chunk === "VP8 ") {
    return {
      width: buf.readUInt16LE(26) & 0x3fff,
      height: buf.readUInt16LE(28) & 0x3fff,
    };
  }
  if (chunk === "VP8L") {
    const bits = buf.readUInt32LE(21);
    return {
      width: (bits & 0x3fff) + 1,
      height: ((bits >> 14) & 0x3fff) + 1,
    };
  }
  if (chunk === "VP8X") {
    return {
      width: (buf[24] | (buf[25] << 8) | (buf[26] << 16)) + 1,
      height: (buf[27] | (buf[28] << 8) | (buf[29] << 16)) + 1,
    };
  }
  throw new Error(`Unsupported WebP chunk type: ${chunk}`);
}

function makeMockCodes(coarseFrames = 46) {
  const c0 = new Int32Array(coarseFrames);
  const c1 = new Int32Array(coarseFrames * 2);
  const c2 = new Int32Array(coarseFrames * 4);
  for (let i = 0; i < c0.length; i++) c0[i] = (i * 97 + 13) % 4096;
  for (let i = 0; i < c1.length; i++) c1[i] = (i * 193 + 57) % 4096;
  for (let i = 0; i < c2.length; i++) c2[i] = (i * 389 + 4091) % 4096;
  return [c0, c1, c2];
}

function makeUnitVec(seed) {
  let a = seed >>> 0;
  const rand = () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const v = new Float32Array(EMBEDDING_DIM);
  for (let i = 0; i < EMBEDDING_DIM; i++) v[i] = rand() * 2 - 1;
  return l2Normalize(v).vector;
}

// ── 1. Curated Presets, Audio Provenance & Reused Workers ───────────────────

test("curated audio presets reuse tracked repo WAVs cleanly (zero new audio files, never ted.wav) and all 3 workers exist", () => {
  assert.equal(CURATED_PRESETS.length, 4);
  assert.equal(STAGE_SPECS.length, 3);
  assert.equal(CODEC_ONLY_MB, 80.3);
  assert.equal(FULL_STACK_MB, 95.6);

  const ledger = JSON.parse(readFileSync(join(ROOT, "audio-provenance/ledger.json"), "utf8"));
  const ledgerPaths = new Set(ledger.entries.flatMap((e) => e.paths));

  const seen = new Set();
  for (const p of CURATED_PRESETS) {
    assert.ok(!seen.has(p.id), `duplicate preset id: ${p.id}`);
    seen.add(p.id);
    assert.ok(!p.sourcePath.includes("ted.wav"), "must never reference ted.wav");
    assert.ok(existsSync(join(ROOT, p.sourcePath)), `audio source missing: ${p.sourcePath}`);
    assert.ok(ledgerPaths.has(p.sourcePath), `audio source must exist in audio-provenance/ledger.json: ${p.sourcePath}`);
    assert.ok(p.endSec > p.startSec && p.endSec - p.startSec <= 5.5, `preset duration should be 2-5s: ${p.id}`);
    assert.equal(getPresetById(p.id).id, p.id);
  }
  assert.equal(getPresetById("unknown").id, CURATED_PRESETS[0].id);

  // Zero new audio files inside showcases/codec-radio/
  const dir = join(ROOT, "showcases/codec-radio");
  const files = readdirSync(dir);
  for (const f of files) {
    assert.doesNotMatch(f, /\.(wav|mp3|ogg|m4a|flac|webm)$/i, `must not bundle audio files in showcase: ${f}`);
  }
  assert.ok(!files.includes("worker.js"), "must reuse existing model workers rather than duplicating worker.js");

  for (const id of STAGE_IDS) {
    assert.ok(existsSync(STAGE_WORKER_URLS[id]), `reused worker missing on disk: ${id}`);
  }
});

// ── 2. 12-Bit Bitpacker, Base64URL, CRC-16 & CR01 Postcard Round-Trip ───────

test("12-bit bitpacker, Base64URL codec, and CR01 binary postcard framing round-trip deterministically and reject corruption", () => {
  // 12-bit packing across even, odd, empty, and extreme values
  for (const sample of [[], [0], [4095], [1, 4095], [0, 2048, 4095], [17, 3001, 42, 4095, 0, 123, 999]]) {
    const packed = pack12BitTokens(sample);
    assert.equal(packed.byteLength, Math.ceil((sample.length * 12) / 8));
    const unpacked = unpack12BitTokens(packed, sample.length);
    assert.deepEqual(Array.from(unpacked), sample);
  }

  // Base64URL round-trip across lengths 0..37
  for (let len = 0; len <= 37; len++) {
    const raw = new Uint8Array(len);
    for (let i = 0; i < len; i++) raw[i] = (i * 37 + 19) & 0xff;
    const enc = encodeBase64Url(raw);
    assert.doesNotMatch(enc, /[+/=]/, "Base64URL must omit +, /, and =");
    if (len > 0) {
      assert.deepEqual(decodeBase64Url(enc), raw);
    }
  }
  assert.throws(() => decodeBase64Url("A"), /length/i);
  assert.throws(() => decodeBase64Url("AB+C"), /invalid Base64URL/i);
  assert.throws(() => decodeBase64Url("AB"), /non-canonical/i);

  // Full 3-tier CR01 postcard with 16-byte voiceprint seal & Smart-Turn badge (~3.9 s -> ~513 B)
  const codes = makeMockCodes(46);
  const digest = quantizeVoiceprint16(makeUnitVec(42));
  const targetSamples = Math.round(3.9 * SNAC_SAMPLE_RATE);

  const hashRes = encodePostcardHash({
    codes,
    activeTiers: [true, true, true],
    targetSamples,
    voiceprintDigest: digest,
    turnProb: 0.91,
    turnComplete: true,
  });
  assert.ok(hashRes.hash.startsWith("#p="));
  assert.equal(hashRes.bytes.byteLength, 12 + 16 + Math.ceil((322 * 12) / 8) + 2);
  assert.equal(hashRes.bytes.byteLength, 513);
  assert.ok(hashRes.hashChars < 700, `expected <700 URL chars, got ${hashRes.hashChars}`);

  const parsed = parsePostcardHash(`https://webai.show/showcases/codec-radio/${hashRes.hash}`);
  assert.equal(parsed.ok, true);
  assert.equal(parsed.present, true);
  assert.equal(parsed.postcard.magic, POSTCARD_MAGIC);
  assert.equal(parsed.postcard.coarseFrames, 46);
  assert.equal(parsed.postcard.targetSamples, targetSamples);
  assert.deepEqual(parsed.postcard.activeTiers, [true, true, true]);
  assert.deepEqual(parsed.postcard.voiceprintDigest, digest);
  assert.equal(parsed.postcard.hasTurn, true);
  assert.equal(parsed.postcard.turnComplete, true);
  assert.ok(Math.abs(parsed.postcard.turnProb - 0.91) < 0.01);
  assert.deepEqual(Array.from(parsed.postcard.codes[0]), Array.from(codes[0]));
  assert.deepEqual(Array.from(parsed.postcard.codes[1]), Array.from(codes[1]));
  assert.deepEqual(Array.from(parsed.postcard.codes[2]), Array.from(codes[2]));

  // Ablating L2 (L0+L1 only) shrinks the binary frame by >50% and unpacks with L2 zeroed
  const ablatedHash = encodePostcardHash({
    codes,
    activeTiers: [true, true, false],
    targetSamples,
    voiceprintDigest: digest,
  });
  assert.ok(ablatedHash.bytes.byteLength < hashRes.bytes.byteLength * 0.52);
  const parsedAbl = parsePostcardHash(ablatedHash.hash);
  assert.equal(parsedAbl.ok, true);
  assert.deepEqual(parsedAbl.postcard.activeTiers, [true, true, false]);
  assert.deepEqual(Array.from(parsedAbl.postcard.codes[0]), Array.from(codes[0]));
  assert.deepEqual(Array.from(parsedAbl.postcard.codes[1]), Array.from(codes[1]));
  assert.ok(parsedAbl.postcard.codes[2].every((v) => v === 0), "omitted L2 tier must unpack to zeros");

  // L0-only ablation shrinks to ~99 bytes
  const l0Only = encodePostcardHash({ codes, activeTiers: [true, false, false], targetSamples });
  assert.equal(l0Only.bytes.byteLength, 12 + Math.ceil((46 * 12) / 8) + 2);

  // Strict rejection of corrupted / truncated / oversized / illegal hashes
  assert.equal(parsePostcardHash("").present, false);
  assert.equal(parsePostcardHash("#other=1").present, false);
  assert.equal(parsePostcardHash("#p=").ok, false);
  assert.equal(parsePostcardHash(`#p=${"A".repeat(MAX_HASH_CHARS + 10)}`).ok, false);
  assert.equal(parsePostcardHash("#p=bad!chars$").ok, false);

  // Flip a single bit in binary frame -> CRC-16 mismatch rejected!
  const tampered = new Uint8Array(hashRes.bytes);
  tampered[20] ^= 0x01;
  const tamperedRes = parsePostcardHash(`#p=${encodeBase64Url(tampered)}`);
  assert.equal(tamperedRes.ok, false);
  assert.match(tamperedRes.error, /CRC-16/i);

  // Truncated frame rejected cleanly
  const trunc = parsePostcardHash(`#p=${encodeBase64Url(hashRes.bytes.subarray(0, 30))}`);
  assert.equal(trunc.ok, false);

  // Bad magic with recalculated CRC rejected
  const badMagic = new Uint8Array(hashRes.bytes);
  badMagic[0] = "X".charCodeAt(0);
  const c = crc16Ccitt(badMagic.subarray(0, badMagic.length - 2));
  badMagic[badMagic.length - 2] = c & 0xff;
  badMagic[badMagic.length - 1] = (c >> 8) & 0xff;
  assert.throws(() => unpackPostcard(badMagic), /magic/i);

  // Disabling all 3 tiers throws cleanly
  assert.throws(() => packPostcard({ codes, activeTiers: [false, false, false] }), /at least one/i);
});

// ── 3. Bitrate Budget, Voiceprint 16-Byte SimHash Seal, Turn Gate & DSP ─────

test("byte budget, 16-byte WeSpeaker SimHash voiceprint seal, Smart-Turn gate, WAV codec, and formula-safe exports", () => {
  const codes = makeMockCodes(46);
  const targetSamples = Math.round(3.9 * SNAC_SAMPLE_RATE);
  const budget = computePostcardBudget({
    codes,
    activeTiers: [true, true, true],
    targetSamples,
    hasVoiceprint: true,
  });
  assert.equal(budget.frameBytes, 513);
  assert.ok(budget.realizedKbps > 0.9 && budget.realizedKbps < 1.05, `expected ~1 kbps, got ${budget.realizedKbps}`);
  assert.ok(budget.tokenCompressionRatio > 380 && budget.tokenCompressionRatio < 400);
  assert.ok(budget.frameCompressionRatio > 360 && budget.frameCompressionRatio < 375);
  assert.equal(formatByteSize(513), "513 B");
  assert.equal(formatByteSize(187_244), "182.9 KB");

  // 16-byte SimHash voiceprint seal preserves angular geometry
  const vA = makeUnitVec(101);
  const vDiff = makeUnitVec(909);
  // Construct vNear with cosine ~0.94 to vA
  const dotAD = cosineSimilarity(vA, vDiff);
  const orth = l2Normalize(vDiff.map((x, i) => x - dotAD * vA[i])).vector;
  const vNear = l2Normalize(vA.map((x, i) => 0.94 * x + Math.sqrt(1 - 0.94 * 0.94) * orth[i])).vector;

  const dA = quantizeVoiceprint16(vA);
  const dNear = quantizeVoiceprint16(vNear);
  const dDiff = quantizeVoiceprint16(vDiff);
  assert.equal(dA.byteLength, VOICEPRINT_BYTES);
  assert.match(voiceprintDigestToHex(dA), /^[0-9A-F]{4}(·[0-9A-F]{4}){7}$/);

  const selfCmp = compareVoiceprintDigests(dA, dA);
  assert.equal(selfCmp.hammingDist, 0);
  assert.equal(selfCmp.estimatedCosine, 1);

  const nearCmp = compareVoiceprintToDigest(vNear, dA);
  const diffCmp = compareVoiceprintToDigest(vDiff, dA);
  assert.ok(nearCmp.estimatedCosine > 0.82, `expected high seal match for cos=0.94, got ${nearCmp.estimatedCosine}`);
  assert.ok(diffCmp.estimatedCosine < 0.45, `expected low seal match for different speaker, got ${diffCmp.estimatedCosine}`);

  // Voiceprint evaluation covers sender exact-256d, recipient 16-byte seal, and enrolled sender mismatch
  const senderEval = evaluateVoiceprintSeal({
    originalVec: vA,
    reconstructedVec: vNear,
    postcardDigest: dA,
    enrolledVec: vDiff,
    enrolledDigest: dDiff,
  });
  assert.ok(senderEval.fidelityCosine >= 0.93 && senderEval.fidelitySource === "exact-256d");
  assert.equal(senderEval.senderMatch, false);

  const recipientEval = evaluateVoiceprintSeal({
    reconstructedVec: vNear,
    postcardDigest: dA,
  });
  assert.equal(recipientEval.fidelitySource, "seal-16b");
  assert.equal(recipientEval.fidelityOk, true);

  // Smart-Turn v3 walkie-talkie gate
  assert.equal(evaluateTurnGate(0.92).state, "ready");
  assert.equal(evaluateTurnGate(0.18).state, "hold");
  assert.equal(evaluateTurnGate(null).state, "idle");

  // WAV round-trip + resampler + SNR/RMS
  const sig = new Float32Array(SNAC_SAMPLE_RATE);
  for (let i = 0; i < sig.length; i++) sig[i] = 0.4 * Math.sin((2 * Math.PI * 440 * i) / SNAC_SAMPLE_RATE);
  const wavBuf = encodeMonoWav(sig, SNAC_SAMPLE_RATE);
  const parsedWav = parseWavToFloat32(wavBuf, SNAC_SAMPLE_RATE);
  assert.equal(parsedWav.pcm.length, sig.length);
  const snr = computeSnrAndEnvelope(sig, parsedWav.pcm, SNAC_SAMPLE_RATE);
  assert.equal(snr.nanCount, 0);
  assert.ok(snr.snrDb > 70, `16-bit PCM WAV roundtrip SNR should exceed 70 dB, got ${snr.snrDb}`);
  assert.ok(snr.envelopeCorr > 0.99);
  assert.ok(computeAudioRms(sig).rms > 0.25);

  const down16k = resampleLinear(sig, SNAC_SAMPLE_RATE, SPEECH_SAMPLE_RATE);
  assert.equal(down16k.length, SPEECH_SAMPLE_RATE);

  // Ablation helper preserves 1:2:4 alignment and zeroed tiers
  const ab = applyTierAblation(codes, [true, false, true]);
  assert.equal(ab.codes[0].length, 46);
  assert.equal(ab.codes[1].length, 92);
  assert.equal(ab.codes[2].length, 184);
  assert.ok(ab.codes[1].every((v) => v === 0));

  // Formula-safe CSV and JSON exports
  assert.equal(csvSafeCell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0");
  assert.equal(csvSafeCell("+SUM(A1:A2)"), "'+SUM(A1:A2)");
  assert.equal(csvSafeCell("-1+2"), "'-1+2");
  assert.equal(csvSafeCell("@evil"), "'@evil");
  assert.equal(csvSafeCell('hello, "world"'), '"hello, ""world"""');

  const csv = formatPostcardTelemetryCsv([
    {
      label: "=FormulaTest",
      durationSec: 3.9,
      activeTiers: "L0+L1+L2",
      realizedKbps: 0.99,
      frameBytes: 513,
      wavBytes: 187244,
      frameCompressionRatio: 365.0,
      snrDb: 5.4,
      envelopeCorr: 0.93,
      turnLabel: "END_OF_TURN",
      turnProb: 0.91,
      voiceprintCosine: 0.94,
      voiceprintSeal: voiceprintDigestToHex(dA),
    },
  ]);
  assert.ok(csv.includes("'=FormulaTest"));
  const json = JSON.parse(
    formatPostcardTelemetryJson({
      sourceLabel: "JFK · Ask Not",
      budget,
      quality: snr,
      codes: normalizeCodeTiers(codes),
    }),
  );
  assert.equal(json.schema, "webai.codec-radio.v1");
  assert.equal(json.models.length, 3);
});

// ── 4. Hardened FIFO Multi-Worker Clients (SNAC, Smart-Turn, WeSpeaker) ─────

test("FIFO worker clients enforce coalesced load, loading-only progress, <=1 in-flight op, error teardown + Retry, and tagged isDisposed errors", async () => {
  const workers = [];
  const snac = new SnacStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      workers.push(w);
      return w;
    },
  });

  // 1. Coalesced load()
  const progressEvents = [];
  const l1 = snac.load((p) => progressEvents.push(p));
  const l2 = snac.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((x) => x.msg.type === "load").length, 1);
  workers[0].emit("message", { data: { type: "progress", p: { status: "progress", progress: 40 } } });
  assert.equal(progressEvents.length, 1);

  // 2. Load-phase unattributed error terminates & nulls worker so Retry spawns cleanly
  workers[0].emit("message", { data: { type: "error", message: "HTTP 503 ONNX" } });
  await assert.rejects(l1, /HTTP 503 ONNX/);
  await assert.rejects(l2, /HTTP 503 ONNX/);
  assert.equal(workers[0].terminated, true);
  assert.equal(snac.worker, null);

  // 3. Retry spawns worker #2; stale events from worker #1 are completely ignored
  const l3 = snac.load((p) => progressEvents.push(p));
  assert.equal(workers.length, 2);
  workers[0].emit("error", { message: "stale crash" });
  workers[0].emit("messageerror", {});
  assert.equal(snac.worker, workers[1]);

  workers[1].emit("message", { data: { type: "ready", device: "webgpu", dtype: "fp32" } });
  const info = await l3;
  assert.equal(info.device, "webgpu");
  assert.equal(snac.ready, true);

  // Loading-only progress guard: stray progress after ready is ignored
  const prevProg = progressEvents.length;
  workers[1].emit("message", { data: { type: "progress", p: { status: "progress", progress: 99 } } });
  assert.equal(progressEvents.length, prevProg);

  // 4. Strict FIFO <=1 in-flight op
  const pcm = new Float32Array(2400);
  const r1 = snac.roundtrip(pcm);
  const r2 = snac.encode(pcm);
  const ops1 = workers[1].posted.filter((x) => x.msg.type === "roundtrip" || x.msg.type === "encode");
  assert.equal(ops1.length, 1, "strictly <=1 op in flight");

  // Per-id error rejects ONLY op #1 and drains op #2 without killing worker
  workers[1].emit("message", { data: { type: "error", id: ops1[0].msg.id, message: "Bad input" } });
  await assert.rejects(r1, /Bad input/);
  assert.equal(snac.ready, true);
  const ops2 = workers[1].posted.filter((x) => x.msg.type === "roundtrip" || x.msg.type === "encode");
  assert.equal(ops2.length, 2);

  // 5. Queue op #3 then dispose() -> increments disposeSeq, sends dispose, terminates, rejects with isDisposedError!
  const r3 = snac.decode(makeMockCodes(4));
  const seqBefore = snac.disposeSeq;
  await snac.dispose("User released SNAC");
  assert.equal(snac.disposeSeq, seqBefore + 1);
  assert.equal(workers[1].terminated, true);
  assert.equal(snac.worker, null);
  await assert.rejects(r2, (err) => isDisposedError(err) && err.isDisposed === true);
  await assert.rejects(r3, (err) => isDisposedError(err) && err.isDisposed === true);

  // SmartTurnStageClient & WeSpeakerStageClient send exact protocol payloads
  const turnWorkers = [];
  const turn = new SmartTurnStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      turnWorkers.push(w);
      return w;
    },
  });
  const tl = turn.load();
  turnWorkers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await tl;
  const tp = turn.predict(new Float32Array(1600), { threshold: 0.5 });
  const tPost = turnWorkers[0].posted.find((x) => x.msg.type === "predict");
  assert.equal(tPost.msg.opts.sr, 16000);
  assert.equal(tPost.msg.opts.paddingMode, "left");
  turnWorkers[0].emit("message", { data: { type: "result", id: tPost.msg.id, prob: 0.91, complete: true, ms: 80 } });
  assert.equal((await tp).prob, 0.91);

  const spkWorkers = [];
  const spk = new WeSpeakerStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      spkWorkers.push(w);
      return w;
    },
  });
  const sl = spk.load();
  spkWorkers[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  await sl;
  const sp = spk.embedClips([{ key: "a", audio: new Float32Array(3200) }]);
  const sPost = spkWorkers[0].posted.find((x) => x.msg.type === "embed");
  assert.equal(sPost.msg.clips.length, 1);
  spkWorkers[0].emit("message", { data: { type: "result", id: sPost.msg.id, embeddings: [Array(256).fill(0.0625)], ms: 140 } });
  assert.equal((await sp).embeddings.length, 1);
});

// ── 5. Guarded RadioMicRecorder (_startGen Abort, try/catch, Error Cleanup) ─

test("RadioMicRecorder guards late getUserMedia via _startGen, catches MediaRecorder.start throws, and handles error events", async () => {
  // 1. Late getUserMedia after abort() stops all tracks immediately
  let resolveGUM;
  let stoppedTracks = 0;
  const fakeStream = {
    getTracks: () => [{ stop: () => { stoppedTracks++; } }, { stop: () => { stoppedTracks++; } }],
  };
  class FakeRec {
    constructor() {
      this.state = "inactive";
      this._listeners = new Map();
    }
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push(fn);
    }
    start() {
      this.state = "recording";
    }
    stop() {
      this.state = "inactive";
      for (const fn of this._listeners.get("stop") || []) fn();
    }
  }

  const mic1 = new RadioMicRecorder({
    getUserMedia: () => new Promise((res) => { resolveGUM = res; }),
    MediaRecorderCtor: FakeRec,
  });
  const pStart = mic1.start();
  mic1.abort();
  resolveGUM(fakeStream);
  assert.equal(await pStart, false);
  assert.equal(stoppedTracks, 2, "all tracks must be stopped by _startGen abort guard");
  assert.equal(mic1.active, false);

  // 2. MediaRecorder.start(100) throwing inside try/catch cleans up tracks & AudioContext immediately
  let throwTracksStopped = 0;
  let ctxClosed = 0;
  class ThrowingRec extends FakeRec {
    start() {
      throw new Error("Codec unsupported");
    }
  }
  class FakeAudioCtx {
    createMediaStreamSource() {
      return { connect: () => {} };
    }
    createAnalyser() {
      return { fftSize: 512, getFloatTimeDomainData: () => {} };
    }
    close() {
      ctxClosed += 1;
    }
  }
  const mic2 = new RadioMicRecorder({
    getUserMedia: async () => ({ getTracks: () => [{ stop: () => { throwTracksStopped++; } }] }),
    MediaRecorderCtor: ThrowingRec,
    AudioContextCtor: FakeAudioCtx,
  });
  await assert.rejects(mic2.start(), /Codec unsupported/);
  assert.equal(throwTracksStopped, 1);
  assert.equal(ctxClosed, 1);
  assert.equal(mic2.active, false);
  assert.equal(mic2.starting, false);

  // 3. Runtime MediaRecorder "error" event cleans up hardware and fires onError
  let errTracksStopped = 0;
  let recInstance = null;
  class EventedRec extends FakeRec {
    constructor(s) {
      super(s);
      recInstance = this;
    }
    emit(type, ev) {
      for (const fn of this._listeners.get(type) || []) fn(ev);
    }
  }
  const mic3 = new RadioMicRecorder({
    getUserMedia: async () => ({ getTracks: () => [{ stop: () => { errTracksStopped++; } }] }),
    MediaRecorderCtor: EventedRec,
  });
  let receivedErr = null;
  assert.equal(await mic3.start({ onError: (e) => { receivedErr = e; } }), true);
  recInstance.emit("error", { error: new Error("Hardware disconnected") });
  assert.equal(errTracksStopped, 1);
  assert.equal(mic3.active, false);
  assert.match(receivedErr.message, /Hardware disconnected/);

  // 4. Auto-stop / stop with 0 chunks calls onFinish(null) when _startGen matches, never after abort()
  let zeroChunkFinishCalls = 0;
  let zeroChunkArg = "UNSET";
  const mic4 = new RadioMicRecorder({
    getUserMedia: async () => ({ getTracks: () => [{ stop: () => {} }] }),
    MediaRecorderCtor: EventedRec,
  });
  assert.equal(
    await mic4.start({
      onFinish: (decoded) => {
        zeroChunkFinishCalls += 1;
        zeroChunkArg = decoded;
      },
    }),
    true,
  );
  await mic4.stop();
  assert.equal(zeroChunkFinishCalls, 1, "0-chunk stop at active generation must call onFinish(null)");
  assert.equal(zeroChunkArg, null);

  let abortedFinishCalls = 0;
  const mic5 = new RadioMicRecorder({
    getUserMedia: async () => ({ getTracks: () => [{ stop: () => {} }] }),
    MediaRecorderCtor: EventedRec,
  });
  assert.equal(
    await mic5.start({
      onFinish: () => {
        abortedFinishCalls += 1;
      },
    }),
    true,
  );
  mic5.abort();
  recInstance.emit("stop");
  assert.equal(abortedFinishCalls, 0, "aborted recorder must not call onFinish");

  // 5. Error classification
  assert.match(RadioMicRecorder.classifyError({ name: "NotAllowedError" }), /permission/i);
  assert.match(RadioMicRecorder.classifyError({ name: "NotFoundError" }), /No microphone/i);
  assert.match(RadioMicRecorder.classifyError({ name: "NotReadableError" }), /busy/i);
  assert.match(RadioMicRecorder.classifyError({ code: "UNSUPPORTED" }), /unavailable/i);
});

// ── 6. Hardened driveLoaderElement() State Machine ──────────────────────────

test("driveLoaderElement handles error -> Retry -> ready, checking -> error, check-timeout, and mid-wait released cleanly", async () => {
  function createMockLoaderRoot(initialState, handlers = {}) {
    const observers = new Set();
    const clicks = [];
    const root = {
      dataset: { state: initialState },
      setState(next) {
        root.dataset.state = next;
        for (const fn of [...observers]) fn();
      },
      querySelector(sel) {
        const cur = root.dataset.state;
        const primary = handlers[cur]?.primary;
        const fallback = handlers[cur]?.any;
        if (sel.includes(":not(.secondary)")) {
          return primary ? { click: () => { clicks.push(`${cur}:primary`); primary(root); } } : null;
        }
        const fn = primary || fallback;
        return fn ? { click: () => { clicks.push(`${cur}:any`); fn(root); } } : null;
      },
      clicks,
      get observerCount() {
        return observers.size;
      },
    };
    class FakeObserver {
      constructor(cb) {
        this._cb = cb;
      }
      observe() {
        observers.add(this._cb);
      }
      disconnect() {
        observers.delete(this._cb);
      }
    }
    return { root, FakeObserver };
  }

  // checking -> error -> Retry -> ready
  {
    const { root, FakeObserver } = createMockLoaderRoot("checking", {
      error: {
        any: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("ready"));
        },
      },
    });
    const p = driveLoaderElement(root, { ObserverImpl: FakeObserver });
    root.setState("error");
    assert.equal(await p, "ready");
    assert.deepEqual(root.clicks, ["error:any"]);
    assert.equal(root.observerCount, 0);
  }

  // Double error stops after 1 retry (never loops!)
  {
    const { root, FakeObserver } = createMockLoaderRoot("error", {
      error: {
        any: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("error"));
        },
      },
    });
    assert.equal(await driveLoaderElement(root, { ObserverImpl: FakeObserver }), "error");
    assert.equal(root.clicks.length, 1);
    assert.equal(root.observerCount, 0);
  }

  // check-timeout -> primary -> downloading -> ready
  {
    const { root, FakeObserver } = createMockLoaderRoot("check-timeout", {
      "check-timeout": {
        primary: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("ready"));
        },
      },
    });
    assert.equal(await driveLoaderElement(root, { ObserverImpl: FakeObserver }), "ready");
    assert.deepEqual(root.clicks, ["check-timeout:primary"]);
  }

  // Mid-wait released settles cleanly instead of hanging state.packing = true
  {
    const { root, FakeObserver } = createMockLoaderRoot("download-required", {
      "download-required": {
        primary: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("released"));
        },
      },
    });
    assert.equal(await driveLoaderElement(root, { ObserverImpl: FakeObserver }), "released");
    assert.equal(root.observerCount, 0);
  }
});

// ── 7. Static, Design-System, Pin-Hygiene, NON_LITERAL & Thumbnail Contracts ─

test("showcases/codec-radio/ satisfies app-shell, zero hex, zero --ok/--err, zero innerHTML, literal modelIds, group:false, exact Show-the-code data-lines, and 1080x720 WebP thumbnail", () => {
  const dir = join(ROOT, "showcases/codec-radio");
  const html = readFileSync(join(dir, "index.html"), "utf8");
  const js = readFileSync(join(dir, "codec-radio.js"), "utf8");
  const core = readFileSync(join(dir, "codec-radio-core.mjs"), "utf8");

  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/codec-radio\/"/);
  assert.match(html, /<body class="app-shell">/);
  assert.match(html, /class="studio-bar"/);
  assert.match(html, /commandfor="standalone-popover"/);
  assert.match(html, /https:\/\/radio\.webai\.show/);
  assert.match(html, /setupInvokerFallback/);
  assert.match(html, /<main[\s>][\s\S]*<\/main>/);
  assert.match(html, /class="skip-link/);
  assert.match(html, /min-block-size:\s*44px/);
  assert.match(html, /min-inline-size:\s*44px/);
  assert.match(html, /audio\s*\{[^}]*min-block-size:\s*44px[^}]*block-size:\s*44px/s);
  assert.match(html, /lib\/show-code\.js/);

  // Accessible file input (never hidden, never 1px .sr-only)
  assert.doesNotMatch(html, /type="file"[^>]*\bhidden\b/);
  assert.doesNotMatch(html, /type="file"[^>]*class="[^"]*sr-only/);

  // Zero --ok / --err CSS tokens anywhere
  for (const [name, src] of [["index.html", html], ["codec-radio.js", js], ["codec-radio-core.mjs", core]]) {
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${name} must use --good/--bad, never --ok/--err`);
    assert.doesNotMatch(src, /\.innerHTML\s*=/, `${name} must not assign .innerHTML`);
    assert.doesNotMatch(src, /@huggingface\/transformers@|onnxruntime-web@/, `${name} must have zero runtime version pins`);
    assert.doesNotMatch(src, /ted\.wav/i, `${name} must never reference ted.wav`);
  }

  // Zero raw hex in <style>, codec-radio.js, and codec-radio-core.mjs
  for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
    const css = m[1].replace(/\/\*[\s\S]*?\*\//g, "");
    assert.doesNotMatch(css, /#[0-9a-fA-F]{3,8}\b/, "index.html <style> must contain zero raw hex");
  }
  assert.doesNotMatch(js, /#[0-9a-fA-F]{3,8}\b/, "codec-radio.js must contain zero raw hex");
  assert.doesNotMatch(core, /#[0-9a-fA-F]{3,8}\b/, "codec-radio-core.mjs must contain zero raw hex");

  // Reused workers + exact literal modelIds + exact NON_LITERAL_STAGE_PATTERNS check
  assert.match(js, /\.\.\/\.\.\/models\/snac-24khz-audio-codec\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/smart-turn-v3\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/wespeaker-resnet34-lm\/worker\.js/);
  assert.match(js, /modelId:\s*"onnx-community\/snac_24khz-ONNX"/);
  assert.match(js, /modelId:\s*"onnx-community\/smart-turn-v3-ONNX"/);
  assert.match(js, /modelId:\s*"onnx-community\/wespeaker-voxceleb-resnet34-LM"/);

  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [["codec-radio.js", js], ["codec-radio-core.mjs", core]]) {
    const stripped = src.replace(/\/\/.*$/gm, "").replace(/\/\*[\s\S]*?\*\//g, "");
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      assert.doesNotMatch(stripped, re, `${name} violated NON_LITERAL_STAGE_PATTERNS (${re})`);
    }
  }

  // All 3 createModelLoader calls must set group: false
  const jsNoComments = js.replace(/\/\/.*$/gm, "").replace(/\/\*[\s\S]*?\*\//g, "");
  const groupFalseMatches = jsNoComments.match(/group:\s*false/g) || [];
  assert.equal(groupFalseMatches.length, 3, "all 3 createModelLoader calls must pass group: false");
  assert.match(js, /Promise\.allSettled/);
  assert.match(js, /pagehide/);
  assert.match(js, /isDisposedError/);
  assert.match(js, /registerTool/);

  // Standalone PWA subdomain adaptation (data-host-mode="standalone") + fixed fallback popover
  assert.match(html, /html\[data-host-mode="standalone"\]/);
  assert.match(html, /id="standaloneHomeLink"[\s\S]*?https:\/\/webai\.show\/showcases\/codec-radio\//);
  assert.match(html, /Standalone PWA · webai\.show ↗/);
  assert.match(html, /id="modelsStandaloneNote"/);
  assert.match(html, /class="studio-popover standalone-popover canonical-only"/);
  assert.match(html, /\.standalone-popover\s*\{[^}]*position:\s*fixed;/s);

  // Export busy-gating, partial-failure surfacing, WebMCP tier intersection & full share URL fallback
  assert.match(js, /copyLinkBtn\.disabled\s*=\s*locked\s*\|\|/);
  assert.match(js, /dlWavBtn\.disabled\s*=\s*locked\s*\|\|/);
  assert.match(js, /dlSnacBtn\.disabled\s*=\s*locked\s*\|\|/);
  assert.match(js, /dlJsonBtn\.disabled\s*=\s*locked\s*\|\|/);
  assert.match(js, /dlCsvBtn\.disabled\s*=\s*locked\s*\|\|/);
  assert.match(js, /Partial stack warning:/);
  assert.match(js, /Boolean\(l0\)\s*&&\s*state\.availableTiers\[0\]/);
  assert.match(js, /postcardUrlInput\.value\s*=\s*fullUrl/);

  // Verify exact complete-function/class data-lines boundaries on every Show the code disclosure
  const fileLineMap = {
    "./codec-radio-core.mjs": core.split("\n"),
    "./codec-radio.js": js.split("\n"),
  };
  const showCodeMatches = [
    ...html.matchAll(/<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/gs),
  ];
  assert.ok(showCodeMatches.length >= 5, "index.html must include >=5 Show the code disclosures with data-lines");
  for (const [, src, startStr, endStr] of showCodeMatches) {
    const lines = fileLineMap[src];
    assert.ok(lines, `unexpected show-code data-src: ${src}`);
    const startIdx = Number(startStr) - 1;
    const endIdx = Number(endStr) - 1;
    assert.match(
      lines[startIdx],
      /^export (async )?(function|class) /,
      `${src}:${startStr} must start on exported function/class header`,
    );
    assert.equal(lines[endIdx].trim(), "}", `${src}:${endStr} must finish on closing brace`);
  }

  // Thumbnail exists, valid WebP, exact 3:2 aspect ratio (1080x720)
  const thumbPath = join(ROOT, "showcases/thumbs/codec-radio.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/codec-radio.webp must exist");
  const thumbBuf = readFileSync(thumbPath);
  const dims = parseWebpDimensions(thumbBuf);
  assert.equal(dims.width, 1080, `thumbnail width must be 1080px, got ${dims.width}`);
  assert.equal(dims.height, 720, `thumbnail height must be 720px, got ${dims.height}`);
  assert.ok(
    thumbBuf.byteLength > 8_000 && thumbBuf.byteLength < 300_000,
    `unexpected thumbnail size: ${thumbBuf.byteLength} bytes`,
  );
});

// ── 8. Standalone PWA Host-Mode Adaptation (`data-host-mode="standalone"`) ──

test("applyStandaloneHostMode hides #standaloneBtn/#standalone-popover, shows webai.show link, and switches cache copy in standalone mode", () => {
  function makeEl(id, classes = []) {
    const attrs = new Map();
    const classSet = new Set(classes);
    return {
      id,
      hidden: false,
      hidePopoverCalls: 0,
      attrs,
      classList: {
        remove: (c) => classSet.delete(c),
        contains: (c) => classSet.has(c),
      },
      setAttribute: (k, v) => attrs.set(k, String(v)),
      getAttribute: (k) => attrs.get(k) ?? null,
      hidePopover() {
        this.hidePopoverCalls += 1;
      },
    };
  }

  function makeMockDoc(hostMode) {
    const standaloneBtn = makeEl("standaloneBtn", ["canonical-only"]);
    const standalonePop = makeEl("standalone-popover", ["canonical-only", ":popover-open"]);
    const standaloneHome = makeEl("standaloneHomeLink", ["standalone-only"]);
    const canonicalNote = makeEl("modelsCacheNote", ["canonical-only"]);
    const standaloneNote = makeEl("modelsStandaloneNote", ["standalone-only"]);
    const all = [standaloneBtn, standalonePop, standaloneHome, canonicalNote, standaloneNote];
    const byId = new Map(all.map((el) => [el.id, el]));
    return {
      els: { standaloneBtn, standalonePop, standaloneHome, canonicalNote, standaloneNote },
      doc: {
        documentElement: {
          getAttribute: (name) => (name === "data-host-mode" ? hostMode : null),
        },
        getElementById: (id) => byId.get(id) || null,
        querySelectorAll: (sel) => {
          const cls = sel.replace(/^\./, "");
          return all.filter((el) => el.classList.contains(cls));
        },
      },
    };
  }

  // Canonical host (webai.show/showcases/codec-radio/)
  const canon = makeMockDoc(null);
  assert.equal(applyStandaloneHostMode(canon.doc), false);
  assert.equal(canon.els.standaloneBtn.hidden, false);
  assert.equal(canon.els.standaloneBtn.getAttribute("aria-hidden"), "false");
  assert.equal(canon.els.standaloneHome.hidden, true);
  assert.equal(canon.els.canonicalNote.hidden, false);
  assert.equal(canon.els.standaloneNote.hidden, true);
  assert.equal(canon.els.standalonePop.hidePopoverCalls, 0);
  assert.equal(canon.els.standalonePop.getAttribute("hidden"), null);

  // Standalone PWA host (radio.webai.show with worker.mjs data-host-mode="standalone")
  const standalone = makeMockDoc("standalone");
  assert.equal(applyStandaloneHostMode(standalone.doc), true);
  assert.equal(standalone.els.standaloneBtn.hidden, true);
  assert.equal(standalone.els.standaloneBtn.getAttribute("aria-hidden"), "true");
  assert.equal(standalone.els.standalonePop.hidePopoverCalls, 1);
  assert.equal(standalone.els.standalonePop.classList.contains(":popover-open"), false);
  assert.equal(standalone.els.standalonePop.getAttribute("hidden"), "");
  assert.equal(standalone.els.standalonePop.getAttribute("aria-hidden"), "true");
  assert.equal(standalone.els.standaloneHome.hidden, false);
  assert.equal(standalone.els.canonicalNote.hidden, true);
  assert.equal(standalone.els.standaloneNote.hidden, false);
});
