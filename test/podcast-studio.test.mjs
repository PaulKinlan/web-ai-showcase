// Unit, DSP, worker-lifecycle, OPFS draft, export security, and design-system contract tests for
// /showcases/podcast-studio/ (Podcast & Meeting Cleaner + Subtitle Studio).
// Browser-free, network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  buildPresetMix,
  computeRms,
  computeSilenceTrimPlan,
  computeSpeakerStats,
  computeTimelinePlotArea,
  computeWaveformEnvelope,
  deriveVadSegmentsFromProbs,
  encodeWav16BitMono,
  escapeCsvFormulaCell,
  formatDisplayTime,
  formatMeetingMarkdown,
  formatSrt,
  formatStudioJson,
  formatSubtitleTimestamp,
  formatTranscriptCsv,
  formatVtt,
  fuseVadAndDiarization,
  getPresetById,
  GTCRN_MODEL_ID,
  GTCRN_SIZE_MB,
  LICENSED_AUDIO_SOURCES,
  measureDenoiseMetrics,
  MOONSHINE_DTYPE,
  MOONSHINE_MODEL_ID,
  MOONSHINE_SIZE_MB,
  normalizeSpeechSegment,
  parseProjectDraft,
  preserveTranscriptsByOverlap,
  PYANNOTE_MODEL_ID,
  PYANNOTE_SIZE_MB,
  renderTrimmedPcm,
  SAMPLE_RATE,
  serializeProjectDraft,
  SILERO_VAD_MODEL_ID,
  SILERO_VAD_SIZE_MB,
  STUDIO_PRESETS,
  synthesizeStudioNoise,
  TOTAL_BUNDLE_SIZE_MB,
  validateSpeakerRename,
} from "../showcases/podcast-studio/studio-core.mjs";

import {
  captureAudioExportSnapshot,
  exportBlobWithSnapshot,
  GtcrnStageClient,
  isDisposedError,
  MicCaptureController,
  MoonshineAsrStageClient,
  OpfsDraftStore,
  PyannoteDiarizeStageClient,
  SileroVadStageClient,
} from "../showcases/podcast-studio/studio.js";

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
      posted.push({ msg, transfer });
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

test("curated studio presets reference ONLY existing ledgered audio sources and ZERO new audio files", () => {
  assert.equal(STUDIO_PRESETS.length, 3);
  assert.equal(TOTAL_BUNDLE_SIZE_MB, 74);
  assert.equal(getPresetById("missing").id, STUDIO_PRESETS[0].id);

  const ledger = JSON.parse(readFileSync(join(ROOT, "audio-provenance/ledger.json"), "utf8"));
  const hashByPath = new Map();
  for (const entry of ledger.entries) {
    for (const p of entry.paths) hashByPath.set(p, entry.hash);
  }

  for (const src of Object.values(LICENSED_AUDIO_SOURCES)) {
    assert.ok(existsSync(join(ROOT, src.path)), `licensed source must exist on disk: ${src.path}`);
    assert.equal(hashByPath.get(src.path), src.ledgerHash, `ledger hash mismatch for ${src.path}`);
    assert.doesNotMatch(src.path, /ted\.wav/i, "must NEVER reference ted.wav");
  }

  // Verify ZERO audio files exist inside showcases/podcast-studio/
  const dir = join(ROOT, "showcases/podcast-studio");
  const files = readdirSync(dir);
  for (const f of files) {
    assert.doesNotMatch(
      f,
      /\.(wav|mp3|ogg|m4a|webm|flac|opus)$/i,
      `no audio file allowed in showcase dir: ${f}`,
    );
  }
});

test("client-side preset mixing, noise synthesis, waveform envelopes, and SNR/noise-floor metrics", () => {
  // Synthesize two synthetic speech-like test buffers (11s and 5s)
  const makeTone = (sec, freq, amp) => {
    const out = new Float32Array(Math.round(sec * SAMPLE_RATE));
    for (let i = 0; i < out.length; i++) {
      out[i] = amp * Math.sin((2 * Math.PI * freq * i) / SAMPLE_RATE);
    }
    return out;
  };
  const fakeJfk = makeTone(11.0, 220, 0.25);
  const fakeLibri = makeTone(4.91, 340, 0.04); // much quieter, like real LibriSpeech!

  const normed = normalizeSpeechSegment(fakeLibri, { targetRms: 0.14 });
  assert.ok(
    Math.abs(computeRms(normed) - 0.14) < 0.015,
    "RMS normalization must match loudness cleanly",
  );
  assert.equal(normed[0], 0, "raised-cosine fade-in starts at zero");

  for (const profile of ["cafe-hvac", "mains-fan", "tape-hiss"]) {
    const n1 = synthesizeStudioNoise(1600, profile, 42);
    const n2 = synthesizeStudioNoise(1600, profile, 42);
    assert.deepEqual(n1, n2, `noise profile ${profile} must be deterministic for same seed`);
    assert.ok(computeRms(n1) > 0.05, `noise profile ${profile} must have non-trivial energy`);
  }

  const preset = STUDIO_PRESETS[0];
  const mix = buildPresetMix(preset, { jfk: fakeJfk, libri: fakeLibri });
  assert.ok(mix.durationSec > 12 && mix.durationSec < 16);
  assert.equal(mix.noisy.length, mix.cleanRef.length);

  // Measure metrics comparing noisy vs cleanRef (simulating ideal denoiser)
  const metrics = measureDenoiseMetrics({
    rawPcm: mix.noisy,
    enhancedPcm: mix.cleanRef,
    cleanRefPcm: mix.cleanRef,
  });
  assert.equal(metrics.hasEnhanced, true);
  assert.ok(
    metrics.noiseFloorDropDb > 20,
    `expected strong noise floor drop, got ${metrics.noiseFloorDropDb}`,
  );
  assert.ok(metrics.snrGainDb > 20, `expected strong SNR gain, got ${metrics.snrGainDb}`);
  assert.ok(
    metrics.inputSnrDb > -2 && metrics.inputSnrDb < 12,
    `input SNR should reflect noisy mix, got ${metrics.inputSnrDb}`,
  );

  // Waveform envelope bins
  const env = computeWaveformEnvelope(mix.noisy, 200);
  assert.equal(env.bins, 200);
  assert.equal(env.min.length, 200);
  assert.equal(env.max.length, 200);
  assert.ok(env.max[50] >= env.min[50]);
});

test("Silero VAD segment derivation, VAD + Pyannote turn fusion, and silence-trim compression", () => {
  // 10 seconds at 32 ms/frame (~312 frames): speech at [0.5-2.5s] and [4.5-7.5s], 2.0s dead air in middle
  const frameSec = 512 / SAMPLE_RATE;
  const nFrames = Math.round(10 / frameSec);
  const probs = new Float32Array(nFrames);
  for (let i = 0; i < nFrames; i++) {
    const t = i * frameSec;
    probs[i] = (t >= 0.5 && t <= 2.5) || (t >= 4.5 && t <= 7.5) ? 0.92 : 0.04;
  }

  const vadSegs = deriveVadSegmentsFromProbs(probs, frameSec, { threshold: 0.45 });
  assert.equal(vadSegs.length, 2, "must detect both speech spans cleanly");
  assert.ok(vadSegs[0].start >= 0.4 && vadSegs[0].end <= 2.65);
  assert.ok(vadSegs[1].start >= 4.4 && vadSegs[1].end <= 7.65);

  // Fuse with Pyannote raw speaker IDs 2 and 0 (non-contiguous IDs)
  const diarSegs = [
    { id: 2, start: 0.45, end: 2.55, confidence: 0.88 },
    { id: 0, start: 4.45, end: 7.55, confidence: 0.93 },
  ];
  const fused = fuseVadAndDiarization({
    vadSegments: vadSegs,
    diarSegments: diarSegs,
    durationSec: 10,
  });
  assert.equal(fused.length, 2);
  assert.equal(fused[0].speakerKey, "spk-0", "first speaker remaps deterministically to spk-0");
  assert.equal(fused[1].speakerKey, "spk-1", "second speaker remaps deterministically to spk-1");
  assert.ok(fused[0].confidence > 0.85);

  // Partial-stage fallbacks: VAD-only & Diar-only
  const vadOnly = fuseVadAndDiarization({
    vadSegments: vadSegs,
    diarSegments: [],
    durationSec: 10,
  });
  assert.equal(vadOnly.length, 2);
  assert.equal(vadOnly[0].speakerKey, "spk-0");

  const diarOnly = fuseVadAndDiarization({
    vadSegments: [],
    diarSegments: diarSegs,
    durationSec: 10,
  });
  assert.equal(diarOnly.length, 2);
  assert.equal(diarOnly[1].speakerKey, "spk-1");

  // Silence-trim compression plan + monotonic remapper + PCM splice render
  const plan = computeSilenceTrimPlan({
    durationSec: 10,
    speechSegments: vadSegs,
    enabled: true,
    minGapSec: 0.6,
    keepPauseSec: 0.2,
  });
  assert.ok(plan.cuts.length >= 2, "must cut middle 2s gap and trailing 2.4s dead air");
  assert.ok(plan.savedSec > 3.5, `expected >3.5s trimmed, got ${plan.savedSec}`);
  assert.ok(plan.trimmedDurationSec < 6.5);

  const t1 = plan.mapRawToTrimmedTime(1.0);
  const t2 = plan.mapRawToTrimmedTime(5.0);
  assert.ok(
    t2 > t1 && t2 < 5.0,
    "trimmed timestamps must stay monotonic and shift earlier after cuts",
  );

  const pcm = new Float32Array(10 * SAMPLE_RATE).fill(0.2);
  const trimmedPcm = renderTrimmedPcm(pcm, SAMPLE_RATE, plan);
  const expectedLen = Math.round(plan.trimmedDurationSec * SAMPLE_RATE);
  assert.ok(
    Math.abs(trimmedPcm.length - expectedLen) <= 32,
    "rendered PCM length matches trim plan",
  );
});

test("WAV 16-bit PCM encoder, SRT, VTT, Markdown, formula-safe CSV, and JSON exporters", () => {
  // 1. RIFF WAV header & clamping
  const samples = new Float32Array([0, 0.5, -0.5, 1.5, -1.5]);
  const wav = encodeWav16BitMono(samples, 16000);
  const buf = Buffer.from(wav.buffer, wav.byteOffset, wav.byteLength);
  assert.equal(buf.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(buf.subarray(8, 12).toString("ascii"), "WAVE");
  assert.equal(buf.readUInt16LE(20), 1, "PCM format = 1");
  assert.equal(buf.readUInt16LE(22), 1, "mono channels = 1");
  assert.equal(buf.readUInt32LE(24), 16000, "sample rate = 16000");
  assert.equal(buf.readUInt16LE(34), 16, "16 bits per sample");
  assert.equal(buf.readUInt32LE(40), 10, "5 samples * 2 bytes");
  assert.equal(buf.readInt16LE(44 + 6), 32767, "clamped +1.5 -> +32767");
  assert.equal(buf.readInt16LE(44 + 8), -32768, "clamped -1.5 -> -32768");

  // 2. Subtitle & note exports
  assert.equal(formatSubtitleTimestamp(3661.25, ","), "01:01:01,250");
  assert.equal(formatSubtitleTimestamp(2.5, "."), "00:00:02.500");

  const turns = [
    {
      id: "turn-1",
      index: 1,
      speakerKey: "spk-0",
      start: 0.5,
      end: 2.5,
      confidence: 0.91,
      text: "Hello <world> & friends",
    },
    {
      id: "turn-2",
      index: 2,
      speakerKey: "spk-1",
      start: 4.5,
      end: 6.5,
      confidence: 0.87,
      text: "=CMD('calc') + risky, \"quoted\"",
    },
  ];
  const names = { "spk-0": "Host <A>", "spk-1": "@Guest" };
  const trimPlan = computeSilenceTrimPlan({
    durationSec: 7.0,
    speechSegments: [
      { start: 0.5, end: 2.5 },
      { start: 4.5, end: 6.5 },
    ],
    enabled: true,
    minGapSec: 0.6,
    keepPauseSec: 0.2,
  });

  const srt = formatSrt(turns, names, { trimPlan });
  assert.match(srt, /^1\n00:00:00,500 --> 00:00:02,500\n\[Host <A>\] Hello <world> & friends/);
  assert.match(srt, /2\n00:00:02,700 --> 00:00:04,700\n\[@Guest\]/);

  const vtt = formatVtt(turns, names, { trimPlan });
  assert.match(
    vtt,
    /^WEBVTT\n\n00:00:00\.500 --> 00:00:02\.500\n<v Host &lt;A&gt;>Hello &lt;world&gt; &amp; friends/,
  );

  // 3. Formula-injection-safe CSV (every prefix vector: = + - @ tab leading-space CR/LF)
  for (
    const dangerous of ["=SUM(A1)", "+1+1", "-2*3", "@IMPORT", "\t=1", "  =HYPERLINK()", "\r\n=1"]
  ) {
    const escaped = escapeCsvFormulaCell(dangerous);
    const unquoted = escaped.startsWith('"') ? escaped.slice(1, -1).replaceAll('""', '"') : escaped;
    assert.ok(
      unquoted.startsWith("'"),
      `formula vector must be prefixed with apostrophe: ${JSON.stringify(dangerous)} -> ${escaped}`,
    );
  }
  const csv = formatTranscriptCsv(turns, names, { trimPlan });
  assert.match(csv, /'@Guest/);
  assert.match(csv, /"'=CMD\('calc'\) \+ risky, ""quoted"""/);

  // 4. Markdown & JSON telemetry
  const stats = computeSpeakerStats(turns, names);
  assert.equal(stats.length, 2);
  assert.equal(Math.round(stats[0].sharePct), 50);

  const md = formatMeetingMarkdown({
    title: "Interview Clean",
    exportedAt: "2026-11-28T22:00:00.000Z",
    sourceLabel: "Café Interview",
    rawDurationSec: 7.0,
    turns,
    speakerNames: names,
    trimPlan,
  });
  assert.match(md, /^# Interview Clean/);
  assert.match(md, /## Speaker Breakdown/);
  assert.match(md, /## Timestamped Transcript/);

  const json = JSON.parse(
    formatStudioJson({
      exportedAt: "2026-11-28T22:00:00.000Z",
      sourceId: "cafe-interview",
      sourceLabel: "Café Interview",
      rawDurationSec: 7.0,
      turns,
      speakerNames: names,
      trimPlan,
    }),
  );
  assert.equal(json.schema, "webai.podcast-studio.v1");
  assert.equal(json.models.stage1Denoiser.modelId, GTCRN_MODEL_ID);
  assert.equal(json.models.stage2Vad.modelId, SILERO_VAD_MODEL_ID);
  assert.equal(json.models.stage3Diarization.modelId, PYANNOTE_MODEL_ID);
  assert.equal(json.models.stage4Asr.modelId, MOONSHINE_MODEL_ID);
  assert.equal(json.turns[1].exportStart, 2.7);

  // 5. Subtitle blank-line sanitization, formatDisplayTime rounding, & negative denoise sign hygiene
  assert.equal(
    formatDisplayTime(59.96),
    "1:00.0",
    "59.96s must round cleanly to 1:00.0, never 0:60.0",
  );
  assert.equal(formatDisplayTime(119.99), "2:00.0");
  const multiLineTurns = [
    {
      id: "t1",
      index: 1,
      speakerKey: "spk-0",
      start: 0,
      end: 2,
      confidence: 1,
      text: "Line one\r\n\r\n\r\nLine two  ",
    },
  ];
  const srtClean = formatSrt(multiLineTurns, names);
  assert.doesNotMatch(srtClean, /\n\nLine two/, "SRT cues must never contain internal blank lines");
  assert.match(srtClean, /\[Host <A>\] Line one\nLine two/);
  const vttClean = formatVtt(multiLineTurns, names);
  assert.doesNotMatch(vttClean, /\n\nLine two/, "VTT cues must never contain internal blank lines");
  assert.match(vttClean, /<v Host &lt;A&gt;>Line one\nLine two/);

  const negMd = formatMeetingMarkdown({
    title: "Negative Gain Check",
    exportedAt: "2026-11-28T22:00:00.000Z",
    sourceLabel: "Clip",
    rawDurationSec: 4,
    turns: [],
    denoiseMetrics: { hasEnhanced: true, noiseFloorDropDb: -1.2, snrGainDb: -0.4 },
  });
  assert.doesNotMatch(negMd, /\+-|--/, "Markdown denoise readout must never emit +- or -- signs");
  assert.match(negMd, /\+1\.2 dB floor, -0\.4 dB SNR/);
});

test("MicCaptureController aborts pending getUserMedia safely, tears down tracks on failure/unload, and locks concurrent starts", async () => {
  // 1. Pending getUserMedia aborted before resolution -> stops every track, never constructs MediaRecorder, never invokes onComplete
  let resolveStream;
  let recorderConstructed = false;
  let completed = false;
  const stoppedTracks = [];
  const fakeStream = {
    getTracks() {
      return [
        { stop: () => stoppedTracks.push("track-1") },
        { stop: () => stoppedTracks.push("track-2") },
      ];
    },
  };
  class FakeRecorder {
    constructor() {
      recorderConstructed = true;
    }
  }
  const ctrl = new MicCaptureController({
    getUserMedia: () =>
      new Promise((res) => {
        resolveStream = res;
      }),
    MediaRecorderCtor: FakeRecorder,
  });

  const p1 = ctrl.start({
    onComplete: () => {
      completed = true;
    },
  });
  assert.equal(ctrl.starting, true);
  // Concurrent start is ignored while pending
  const p2 = await ctrl.start({
    onComplete: () => {
      completed = true;
    },
  });
  assert.equal(p2.started, false);

  // Abort while getUserMedia is still pending (e.g., preset switch or cancel)
  ctrl.abort();
  resolveStream(fakeStream);
  const res1 = await p1;
  assert.equal(res1.started, false);
  assert.equal(res1.aborted, true);
  assert.deepEqual(stoppedTracks, ["track-1", "track-2"]);
  assert.equal(recorderConstructed, false);
  assert.equal(completed, false);
  assert.equal(ctrl.active, false);

  // 2. MediaRecorder constructor failure cleans up acquired stream tracks cleanly
  let errTracksStopped = 0;
  const errCtrl = new MicCaptureController({
    getUserMedia: async () => ({
      getTracks: () => [{
        stop: () => {
          errTracksStopped++;
        },
      }],
    }),
    MediaRecorderCtor: class BrokenRecorder {
      constructor() {
        throw new Error("Unsupported codec");
      }
    },
  });
  await assert.rejects(errCtrl.start(), /Unsupported codec/);
  assert.equal(errTracksStopped, 1);
  assert.equal(errCtrl.active, false);

  // 3. pagehide unload permanently blocks new starts
  ctrl.abort({ unloaded: true });
  const afterUnload = await ctrl.start();
  assert.equal(afterUnload.started, false);
});

test("validateSpeakerRename blocks CSS selector injection, preserveTranscriptsByOverlap survives VAD splits/merges, and computeTimelinePlotArea unifies axis", () => {
  // Valid keys + sanitization
  assert.deepEqual(validateSpeakerRename("spk-0", "  Host\r\n\tAlex  "), {
    speakerKey: "spk-0",
    name: "Host Alex",
  });
  assert.equal(validateSpeakerRename("spk-1", "A".repeat(40)).name.length, 24);
  assert.equal(validateSpeakerRename("spk-2", "   ").name, "Speaker C");

  // Selector injection & out-of-range keys rejected strictly
  for (const badKey of ['spk-0"]', "spk-0, *", "spk-4", "spk--1", "__proto__", "", null, 0]) {
    assert.throws(() => validateSpeakerRename(badKey, "Host"), /Invalid speakerKey/i);
  }

  // Overlap-based transcript preservation across VAD re-segmentation (turn count changes 2 -> 3 & 2 -> 1)
  const prev = [
    { id: "turn-1", start: 0.5, end: 2.5, text: "First sentence.", asrMs: 120, tokens: 3 },
    { id: "turn-2", start: 3.5, end: 6.5, text: "Second sentence.", asrMs: 150, tokens: 3 },
  ];
  const merged = preserveTranscriptsByOverlap(prev, [{
    id: "turn-1",
    start: 0.4,
    end: 6.6,
    text: "",
  }]);
  assert.equal(merged[0].text, "First sentence. Second sentence.");

  const split = preserveTranscriptsByOverlap(prev, [
    { id: "turn-1", start: 0.5, end: 1.4, text: "" },
    { id: "turn-2", start: 1.5, end: 2.5, text: "" },
    { id: "turn-3", start: 3.5, end: 6.5, text: "" },
  ]);
  assert.equal(split[0].text, "First sentence.");
  assert.equal(split[1].text, "First sentence.");
  assert.equal(split[2].text, "Second sentence.");

  // Shared horizontal plot geometry stays cleanly inside canvas bounds on 360px mobile & 1080px desktop
  for (const w of [360, 390, 900, 1080, 1280]) {
    const area = computeTimelinePlotArea(w);
    assert.ok(area.plotX > area.padL + area.gutterW, `plotX must clear left gutter at ${w}px`);
    assert.ok(
      area.plotX + area.plotW <= area.cssW - area.padR + 1,
      `plot must stay inside right padding at ${w}px`,
    );
  }
});

test("OpfsDraftStore persists via OPFS handle and falls back cleanly when OPFS is unavailable", async () => {
  // 1. Mocked OPFS directory handle
  const files = new Map();
  const mockRoot = {
    async getDirectoryHandle() {
      return {
        async getFileHandle(name, { create } = {}) {
          if (!create && !files.has(name)) throw new Error("NotFoundError");
          return {
            async createWritable() {
              let buf = "";
              return {
                async write(chunk) {
                  buf += chunk;
                },
                async close() {
                  files.set(name, buf);
                },
              };
            },
            async getFile() {
              return {
                async text() {
                  return files.get(name) || "";
                },
              };
            },
          };
        },
        async removeEntry(name) {
          files.delete(name);
        },
      };
    },
  };

  const opfsStore = new OpfsDraftStore({ getDirectory: async () => mockRoot });
  const saved = await opfsStore.save("cafe-interview", {
    speakerNames: { "spk-0": "Paul", "spk-1": "Ada" },
    turnEdits: { "turn-1": { text: "Edited line." } },
    silenceTrim: { enabled: true, minGapSec: 0.75, keepPauseSec: 0.2, vadThreshold: 0.5 },
  });
  assert.equal(saved.backend, "opfs");
  const loaded = await opfsStore.load("cafe-interview");
  assert.equal(loaded.speakerNames["spk-0"], "Paul");
  assert.equal(loaded.turnEdits["turn-1"].text, "Edited line.");
  assert.equal(loaded.silenceTrim.minGapSec, 0.75);
  await opfsStore.clear("cafe-interview");
  assert.equal(await opfsStore.load("cafe-interview"), null);

  // 2. Fallback when OPFS throws / unavailable
  const fallbackStore = new OpfsDraftStore({
    getDirectory: async () => {
      throw new Error("Denied");
    },
  });
  const memSaved = await fallbackStore.save("clip-1", { speakerNames: { "spk-0": "Host" } });
  assert.equal(memSaved.backend, "memory");
  const memLoaded = await fallbackStore.load("clip-1");
  assert.equal(memLoaded.speakerNames["spk-0"], "Host");

  // 3. Parser rejects corrupted / wrong-schema drafts cleanly
  assert.equal(parseProjectDraft("not-json"), null);
  assert.equal(parseProjectDraft(JSON.stringify({ schema: "other" })), null);
  assert.ok(parseProjectDraft(serializeProjectDraft({ sourceId: "x" })));
});

test("snapshot-stamped audio/subtitle export remains immutable even if studio source mutates mid-encode", async () => {
  const mutable = {
    id: "cafe-interview",
    label: "Café Interview",
    ext: "wav",
    denoised: true,
    trimmed: true,
  };
  const preview = captureAudioExportSnapshot(mutable);
  assert.equal(preview.filename, "podcast-studio-cafe-interview-clean-trimmed.wav");

  let resolveBlob;
  const delivered = [];
  const promise = exportBlobWithSnapshot(
    () =>
      new Promise((res) => {
        resolveBlob = res;
      }),
    { ...mutable },
    { deliver: (blob, filename) => delivered.push({ blob, filename }) },
  );

  // Mutate active clip mid-encode
  mutable.id = "remote-standup";
  mutable.ext = "srt";

  resolveBlob(new Blob(["wav"], { type: "audio/wav" }));
  const finalSnap = await promise;
  assert.equal(finalSnap.filename, "podcast-studio-cafe-interview-clean-trimmed.wav");
  assert.equal(delivered[0].filename, "podcast-studio-cafe-interview-clean-trimmed.wav");
});

test("all 4 audio worker clients enforce FIFO serialization, coalesced load, error teardown, and DISPOSED lifecycle", async () => {
  const cases = [
    {
      name: "GtcrnStageClient",
      Ctor: GtcrnStageClient,
      run: (c, tag) => c.enhance(new Float32Array([tag, tag + 1])),
      resultMsg: (id) => ({
        type: "result",
        id,
        enhanced: new Float32Array([0.1, 0.2]),
        rate: 16000,
        frames: 1,
        ms: 25,
        device: "wasm",
      }),
    },
    {
      name: "SileroVadStageClient",
      Ctor: SileroVadStageClient,
      run: (c, tag) => c.detect(new Float32Array(512).fill(tag * 0.01), { threshold: 0.45 }),
      resultMsg: (id) => ({
        type: "result",
        id,
        probs: new Float32Array([0.9]),
        frameSec: 0.032,
        segments: [{ start: 0, end: 0.032 }],
        ms: 12,
        durationS: 0.032,
        speechRatio: 1,
        device: "wasm",
      }),
    },
    {
      name: "PyannoteDiarizeStageClient",
      Ctor: PyannoteDiarizeStageClient,
      run: (c, tag) => c.diarize(new Float32Array(1600).fill(tag * 0.01), 16000),
      resultMsg: (id) => ({
        type: "result",
        id,
        segments: [{ id: 0, start: 0, end: 0.1, confidence: 0.9 }],
        speakerIds: [0],
        durationSec: 0.1,
        frames: 6,
        activity: [1],
        speechFrames: 6,
        overlapFrames: 0,
        ms: 40,
        device: "wasm",
      }),
    },
    {
      name: "MoonshineAsrStageClient",
      Ctor: MoonshineAsrStageClient,
      run: (c, tag) => c.transcribe(new Float32Array(1600).fill(tag * 0.01), 0.1),
      resultMsg: (id) => ({
        type: "result",
        id,
        text: "hello world",
        ms: 85,
        tokens: 2,
        rtf: 0.4,
        device: "wasm",
      }),
    },
  ];

  for (const tc of cases) {
    const workers = [];
    const client = new tc.Ctor({
      workerFactory: () => {
        const w = createFakeWorker();
        workers.push(w);
        return w;
      },
    });

    // Coalesced load()
    const l1 = client.load();
    const l2 = client.load();
    assert.equal(workers.length, 1, `${tc.name}: coalesced load spawns 1 worker`);
    assert.equal(workers[0].posted.filter((x) => x.msg.type === "load").length, 1);

    // Load-phase error terminates & nulls worker so Retry spawns clean
    workers[0].emit("message", { data: { type: "error", message: "Network offline" } });
    await assert.rejects(l1, /Network offline/);
    await assert.rejects(l2, /Network offline/);
    assert.equal(workers[0].terminated, true);
    assert.equal(client.worker, null);

    // Retry spawns worker #2; stale events from worker #1 ignored
    const l3 = client.load();
    assert.equal(workers.length, 2);
    workers[0].emit("error", { message: "stale crash" });
    workers[0].emit("messageerror", {});
    assert.equal(client.worker, workers[1]);
    workers[1].emit("message", { data: { type: "ready", device: "wasm" } });
    await l3;
    assert.equal(client.ready, true);

    // Extra load() when already ready posts 0 messages
    await client.load();
    assert.equal(workers[1].posted.filter((x) => x.msg.type === "load").length, 1);

    // GTCRN inference progress stays isolated from loader download progress
    if (tc.name === "GtcrnStageClient") {
      const dlEvents = [];
      const infEvents = [];
      client.onProgress = (p) => dlEvents.push(p);
      client.onInferenceProgress = (p) => infEvents.push(p);
      workers[1].emit("message", {
        data: { type: "progress", p: { status: "enhance", progress: 50 } },
      });
      assert.equal(dlEvents.length, 0, "enhance progress must NOT hit model-download-status");
      assert.equal(infEvents.length, 1);
    }

    // Strict outbound FIFO serialization
    const r1 = tc.run(client, 1);
    const r2 = tc.run(client, 2);
    const sentBefore = workers[1].posted.filter((x) => x.msg.type === "run");
    assert.equal(sentBefore.length, 1, `${tc.name}: only 1 run may be in-flight`);

    // Per-id error rejects #1 and drains #2 without killing the live worker
    workers[1].emit("message", {
      data: { type: "error", id: sentBefore[0].msg.id, message: "Bad slice" },
    });
    await assert.rejects(r1, /Bad slice/);
    assert.equal(workers[1].terminated, false);
    const sentAfter = workers[1].posted.filter((x) => x.msg.type === "run");
    assert.equal(sentAfter.length, 2, `${tc.name}: #2 drains after #1 settles`);

    // Resolve #2, queue #3 and #4, then dispose mid-flight -> DISPOSED + terminate
    workers[1].emit("message", { data: tc.resultMsg(sentAfter[1].msg.id) });
    await r2;

    const r3 = tc.run(client, 3);
    const r4 = tc.run(client, 4);
    const seqBefore = client.disposeSeq;
    await client.dispose();
    assert.equal(client.disposeSeq, seqBefore + 1);
    assert.equal(workers[1].terminated, true);
    assert.equal(client.ready, false);
    await assert.rejects(r3, (e) => isDisposedError(e));
    await assert.rejects(r4, (e) => isDisposedError(e));
  }
});

test("showcases/podcast-studio/ enforces design tokens, exact data-lines, reused workers, a11y, zero innerHTML, and 3:2 WebP thumbnail", () => {
  const dir = join(ROOT, "showcases/podcast-studio");
  const files = readdirSync(dir);
  assert.ok(
    !files.includes("worker.js"),
    "must reuse existing model workers rather than duplicating worker.js",
  );

  const html = readFileSync(join(dir, "index.html"), "utf8");
  const cssFile = readFileSync(join(dir, "styles.css"), "utf8");
  const js = readFileSync(join(dir, "studio.js"), "utf8");
  const core = readFileSync(join(dir, "studio-core.mjs"), "utf8");

  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/podcast-studio\/"/);
  assert.match(html, /<main[\s>]/, "index.html must include <main> landmark");
  assert.match(html, /class="skip-link/, "index.html must include a skip link");
  assert.match(html, /href="styles\.css"/, "index.html must link styles.css");
  assert.match(cssFile, /min-block-size:\s*44px/, "styles.css must enforce >=44px tap targets");
  assert.match(html, /lib\/show-code\.js/, "index.html must wire lib/show-code.js");
  assert.match(cssFile, /prefers-reduced-motion/, "styles.css must support prefers-reduced-motion");
  assert.match(html, /~74 MB/, "index.html must disclose total ~74 MB bundle size honestly");
  assert.match(js, /TOTAL_BUNDLE_SIZE_MB/, "studio.js must import/use TOTAL_BUNDLE_SIZE_MB");
  assert.match(
    js,
    /triggerPrimaryAction/,
    "studio.js must wire triggerPrimaryAction for fresh-visit CTA",
  );

  // Zero raw hex or 999px pill clutter in styles.css or any inline <style>
  const strippedCss = cssFile.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.doesNotMatch(
    strippedCss,
    /#[0-9a-fA-F]{3,8}\b/,
    "styles.css must use design-system tokens only (zero raw hex)",
  );
  assert.doesNotMatch(strippedCss, /999px/, "styles.css must avoid 999px pill clutter");
  for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
    const css = m[1].replace(/\/\*[\s\S]*?\*\//g, "");
    assert.doesNotMatch(
      css,
      /#[0-9a-fA-F]{3,8}\b/,
      "showcases/podcast-studio/index.html <style> must use design-system tokens only (zero raw hex)",
    );
  }

  // Zero .innerHTML assignments, zero ted.wav references, zero direct library pins
  assert.doesNotMatch(html, /\.innerHTML\s*=/);
  assert.doesNotMatch(js, /\.innerHTML\s*=/, "studio.js must never assign innerHTML");
  assert.doesNotMatch(html, /ted\.wav/i);
  assert.doesNotMatch(js, /ted\.wav/i);
  assert.doesNotMatch(core, /ted\.wav/i);
  assert.doesNotMatch(js, /@huggingface\/transformers|onnxruntime-web@|cdn\.jsdelivr\.net/);
  assert.doesNotMatch(core, /@huggingface\/transformers|onnxruntime-web@|cdn\.jsdelivr\.net/);
  assert.doesNotMatch(html, /@huggingface\/transformers@|onnxruntime-web@/);

  // Reuses all 4 existing model workers + exact shared cache keys + Promise.allSettled + pagehide
  assert.match(js, /createModelLoader\(/);
  assert.match(js, /\.\.\/\.\.\/models\/gtcrn-speech-enhancement\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/silero-vad\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/speaker-diarization\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/moonshine-asr\/worker\.js/);
  assert.equal(GTCRN_MODEL_ID, "bitsydarel/gtcrn-onnx");
  assert.equal(SILERO_VAD_MODEL_ID, "onnx-community/silero-vad");
  assert.equal(PYANNOTE_MODEL_ID, "onnx-community/pyannote-segmentation-3.0");
  assert.equal(MOONSHINE_MODEL_ID, "onnx-community/moonshine-base-ONNX");
  assert.equal(MOONSHINE_DTYPE, "q8");
  assert.equal(GTCRN_SIZE_MB, 1);
  assert.equal(SILERO_VAD_SIZE_MB, 2);
  assert.equal(PYANNOTE_SIZE_MB, 6);
  assert.equal(MOONSHINE_SIZE_MB, 65);
  assert.match(js, /Promise\.allSettled/);
  assert.match(js, /fileInput\.disabled\s*=/);
  assert.match(js, /onDispose:/);
  assert.match(js, /pagehide/);

  // Verify exact complete-function/class data-lines boundaries on all 4 Show the code disclosures
  const fileLineMap = {
    "./studio-core.mjs": core.split("\n"),
    "./studio.js": js.split("\n"),
  };
  const showCodeMatches = [
    ...html.matchAll(
      /<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/gs,
    ),
  ];
  assert.equal(
    showCodeMatches.length,
    4,
    "index.html must include exactly 4 Show the code disclosures with data-lines",
  );
  for (const [, src, startStr, endStr] of showCodeMatches) {
    const lines = fileLineMap[src];
    assert.ok(lines, `unexpected show-code data-src: ${src}`);
    const startIdx = Number(startStr) - 1;
    const endIdx = Number(endStr) - 1;
    assert.match(
      lines[startIdx],
      /^export (function|class) /,
      `${src}:${startStr} must start on exported function/class header`,
    );
    assert.equal(lines[endIdx].trim(), "}", `${src}:${endStr} must finish on closing brace`);
  }

  // Thumbnail exists, valid WebP, exact 3:2 aspect ratio (1080x720)
  const thumbPath = join(ROOT, "showcases/thumbs/podcast-studio.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/podcast-studio.webp must exist");
  const thumbBuf = readFileSync(thumbPath);
  const dims = parseWebpDimensions(thumbBuf);
  assert.equal(dims.width, 1080, `thumbnail width must be 1080px, got ${dims.width}`);
  assert.equal(dims.height, 720, `thumbnail height must be 720px, got ${dims.height}`);
  assert.ok(
    thumbBuf.byteLength > 8_000 && thumbBuf.byteLength < 300_000,
    `unexpected thumbnail size: ${thumbBuf.byteLength} bytes`,
  );
});
