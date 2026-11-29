// Unit, worker-lifecycle, binary format, CSV formula-safety, Web MIDI, and static design-system
// contract tests for /showcases/melody-studio/ (Hum-to-MIDI & Practice Loop Studio:
// Basic Pitch + CREPE + DistilHuBERT Music Genre). Browser-free, network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  attachCrepePitchBends,
  BASIC_PITCH_MODEL_ID,
  BASIC_PITCH_SIZE_MB,
  BASIC_PITCH_SR,
  canvasPointToNoteSlot,
  computePianoRollBounds,
  CREPE_MODEL_ID,
  CREPE_SIZE_MB,
  CREPE_SR,
  detectChordProgression,
  encodeStandardMidiFile,
  encodeWavPcm16,
  estimateKey,
  estimateTempo,
  extractPolyphonicNotes,
  formatAsciiTab,
  formatNoteSheetCsv,
  formatNoteSheetJson,
  freqToPitchInfo,
  GENRE_MODEL_ID,
  GENRE_SIZE_MB,
  getPresetById,
  hitTestPianoRollNote,
  matchSynthVoiceForGenre,
  notesToGuitarTab,
  parseStandardMidiHeader,
  renderNotesToPcm,
  sanitizeCsvCell,
  STUDIO_PRESETS,
  summarizeCrepeContour,
  SYNTH_VOICES,
  synthPresetAudio,
  TOTAL_CORE_SIZE_MB,
  transformNotes,
} from "../showcases/melody-studio/melody-core.mjs";
import {
  BasicPitchStageClient,
  captureMelodyExportSnapshot,
  createMicSessionGuard,
  CrepeStageClient,
  GenreStageClient,
  isDisposedError,
  WebMidiBridge,
} from "../showcases/melody-studio/melody.js";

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
    postMessage(msg) {
      posted.push(msg);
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

test("curated preset bank combines 4 deterministic synth loops + 2 reused tracked music WAVs (zero new audio files)", () => {
  assert.equal(STUDIO_PRESETS.length, 6);
  assert.equal(TOTAL_CORE_SIZE_MB, 26.3);
  assert.equal(SYNTH_VOICES.length, 4);

  const synthPresets = STUDIO_PRESETS.filter((p) => p.kind === "synth");
  const wavPresets = STUDIO_PRESETS.filter((p) => p.kind === "wav");
  assert.equal(synthPresets.length, 4);
  assert.equal(wavPresets.length, 2);

  // Reused WAV presets point ONLY to tracked music-genre-classification samples (never ted.wav)
  for (const w of wavPresets) {
    assert.ok(
      w.repoPath.startsWith("models/music-genre-classification/sample-"),
      `unexpected WAV path: ${w.repoPath}`,
    );
    assert.doesNotMatch(w.repoPath, /ted\.wav/i);
    assert.ok(existsSync(join(ROOT, w.repoPath)), `tracked WAV must exist on disk: ${w.repoPath}`);
  }

  // Deterministic Float32Array synthesis across all 4 synth presets
  for (const s of synthPresets) {
    const a = synthPresetAudio(s.id);
    const b = synthPresetAudio(s.id);
    assert.equal(a.pcm22k.length, Math.round(s.durationSec * BASIC_PITCH_SR));
    assert.equal(a.pcm16k.length, Math.round((a.pcm22k.length / BASIC_PITCH_SR) * CREPE_SR));
    assert.deepEqual(a.pcm22k.subarray(0, 64), b.pcm22k.subarray(0, 64));
    let peak = 0;
    for (let i = 0; i < a.pcm22k.length; i++) {
      assert.ok(Number.isFinite(a.pcm22k[i]), `non-finite sample in ${s.id}`);
      const abs = Math.abs(a.pcm22k[i]);
      if (abs > peak) peak = abs;
    }
    assert.ok(
      peak > 0.7 && peak <= 0.95,
      `normalized peak expected ~0.88 for ${s.id}, got ${peak}`,
    );
  }

  assert.equal(getPresetById("missing-id").id, STUDIO_PRESETS[0].id);
});

test("polyphonic extraction, CREPE pitch-bend fusion, chromatic tuner & contour summary", () => {
  const frames = 80;
  const keys = 88;
  const midiLow = 21;
  const frameSec = 0.02;
  const note = new Float32Array(frames * keys);
  const onset = new Float32Array(frames * keys);

  // Insert simultaneous C4 (60) + E4 (64) chord from frames 5..30, and G4 (67) from 35..60
  const fillNote = (midi, f0, f1) => {
    const k = midi - midiLow;
    onset[f0 * keys + k] = 0.85;
    for (let f = f0; f <= f1; f++) note[f * keys + k] = 0.82;
  };
  fillNote(60, 5, 30);
  fillNote(64, 5, 30);
  fillNote(67, 35, 60);

  const extracted = extractPolyphonicNotes({ note, onset, frames, keys, midiLow, frameSec });
  assert.equal(extracted.length, 3);
  assert.deepEqual(extracted.map((n) => n.midi), [60, 64, 67]);
  assert.deepEqual(extracted.map((n) => n.name), ["C4", "E4", "G4"]);

  // Synthetic CREPE contour tracking G4 (67) bent sharp by +36 cents during 0.70..1.20 s
  const g4SharpHz = 440 * Math.pow(2, (67 + 0.36 - 69) / 12);
  const crepeTimes = new Float32Array(50);
  const crepeF0 = new Float32Array(50);
  const crepeConf = new Float32Array(50);
  for (let i = 0; i < 50; i++) {
    const t = i * 0.03;
    crepeTimes[i] = t;
    if (t >= 0.70 && t <= 1.20) {
      crepeF0[i] = g4SharpHz;
      crepeConf[i] = 0.91;
    } else {
      crepeF0[i] = 100;
      crepeConf[i] = 0.1; // unvoiced
    }
  }
  const crepeRes = { f0: crepeF0, conf: crepeConf, times: crepeTimes };

  const fused = attachCrepePitchBends(extracted, crepeRes, { confThreshold: 0.45 });
  const g4 = fused.find((n) => n.midi === 67);
  const c4 = fused.find((n) => n.midi === 60);
  assert.ok(g4.pitchBendPoints.length > 0, "G4 must receive CREPE pitch-bend curve");
  assert.ok(Math.abs(g4.meanCents - 36) < 2, `expected ~+36c on G4, got ${g4.meanCents}`);
  assert.equal(c4.pitchBendPoints.length, 0, "C4 outside voiced range must stay unbent");

  // Tuner & contour summary
  const a4 = freqToPitchInfo(440);
  assert.equal(a4.noteName, "A4");
  assert.equal(a4.cents, 0);
  const a4Sharp = freqToPitchInfo(440 * Math.pow(2, 28 / 1200));
  assert.equal(a4Sharp.noteName, "A4");
  assert.equal(a4Sharp.cents, 28);

  const summary = summarizeCrepeContour(crepeRes, { confThreshold: 0.45 });
  assert.ok(summary.voicedFrames > 10);
  assert.equal(summary.medianNote, "G4");
  assert.equal(summary.inTunePct, 0, "36c sharp frames exceed ±15c in-tune threshold");
});

test("key estimation, non-destructive scale snap & rhythmic quantization, chords, Guitar TAB & genre voice matcher", () => {
  const sampleNotes = [
    { id: "n1", midi: 60, startSec: 0.03, durSec: 0.48, conf: 0.9 }, // C4
    { id: "n2", midi: 64, startSec: 0.04, durSec: 0.48, conf: 0.9 }, // E4
    { id: "n3", midi: 67, startSec: 0.05, durSec: 0.48, conf: 0.9 }, // G4
    { id: "n4", midi: 61, startSec: 0.52, durSec: 0.45, conf: 0.85 }, // C#4 (out of C major!)
    { id: "n5", midi: 65, startSec: 1.02, durSec: 0.48, conf: 0.88 }, // F4
    { id: "n6", midi: 69, startSec: 1.03, durSec: 0.48, conf: 0.88 }, // A4
    { id: "n7", midi: 60, startSec: 1.04, durSec: 0.48, conf: 0.88 }, // C4
  ];

  const key = estimateKey(sampleNotes);
  assert.equal(key.rootPc, 0);
  assert.equal(key.mode, "major");
  assert.equal(key.label, "C major");

  const tempo = estimateTempo(sampleNotes, 120);
  assert.ok(tempo.bpm >= 60 && tempo.bpm <= 180);

  // Snap to C major + 1/8 grid at 120 BPM (step = 0.25 s)
  const snapped = transformNotes(sampleNotes, {
    bpm: 120,
    grid: "1/8",
    rootPc: 0,
    scaleId: "major",
  });
  const cSharp = snapped.find((n) => n.id === "n4");
  assert.equal(cSharp.midi, 60, "C#4 must snap to nearest in-scale note C4");
  assert.equal(cSharp.snappedFromMidi, 61);
  assert.equal(cSharp.startSec, 0.5, "0.52s must quantize cleanly to 0.500s on 1/8 @ 120 BPM");

  // Switching back to chromatic + off restores exact raw pitch & timing
  const restored = transformNotes(snapped, {
    bpm: 120,
    grid: "off",
    rootPc: 0,
    scaleId: "chromatic",
  });
  assert.equal(restored.find((n) => n.id === "n4").midi, 61);
  assert.equal(restored.find((n) => n.id === "n4").startSec, 0.52);

  // Chords
  const chords = detectChordProgression(snapped, { windowSec: 0.75 });
  assert.ok(chords.length >= 2);
  assert.equal(chords[0].chord, "C");

  // 6-string Guitar TAB avoids string collision on simultaneous chord notes & octave-folds extreme pitches
  const withExtreme = [
    ...snapped,
    { id: "sub", midi: 28, startSec: 1.6, durSec: 0.4, conf: 0.8 }, // E1 -> folded up to E2 (40)
  ];
  const { tabNotes, transposedCount } = notesToGuitarTab(withExtreme);
  assert.equal(transposedCount, 1);
  const chordStrings = tabNotes.filter((t) => t.startSec === 0).map((t) => t.stringIdx);
  assert.equal(
    new Set(chordStrings).size,
    chordStrings.length,
    "simultaneous chord notes must not share one guitar string",
  );
  for (const t of tabNotes) {
    assert.ok(t.fret >= 0 && t.fret <= 20, `fret out of playable range: ${t.fret}`);
  }
  const ascii = formatAsciiTab(tabNotes, 2.0);
  assert.equal(ascii.split("\n").length, 6);
  assert.match(ascii, /^e\|-/);

  // Genre -> Synth Voice Matcher
  assert.equal(matchSynthVoiceForGenre([{ label: "jazz", score: 0.84 }]).voice.id, "rhodes");
  assert.equal(matchSynthVoiceForGenre([{ label: "blues", score: 0.77 }]).voice.id, "nylon-guitar");
  assert.equal(
    matchSynthVoiceForGenre([{ label: "classical", score: 0.91 }]).voice.id,
    "electric-piano",
  );
  assert.equal(matchSynthVoiceForGenre([{ label: "hiphop", score: 0.72 }]).voice.id, "saw-synth");

  // Piano Roll layout & hit testing
  const bounds = computePianoRollBounds(snapped, null);
  assert.ok(bounds.maxMidi - bounds.minMidi >= 16);
  const layout = { plotX: 48, plotY: 28, plotW: 600, plotH: 240, totalSec: 2.0, ...bounds };
  const slot = canvasPointToNoteSlot(100, 100, layout);
  assert.ok(slot && slot.midi >= 21 && slot.midi <= 108);
  const c4Note = snapped[0];
  const rowH = layout.plotH / (bounds.maxMidi - bounds.minMidi + 1);
  const hitY = layout.plotY + (bounds.maxMidi - c4Note.midi) * rowH + rowH / 2;
  const hitX = layout.plotX + (c4Note.startSec / layout.totalSec) * layout.plotW + 10;
  assert.equal(hitTestPianoRollNote(snapped, hitX, hitY, layout)?.id, c4Note.id);
});

test("binary Standard MIDI (.mid) encoder, RIFF WAV bounce, formula-safe CSV & snapshot JSON exporters", () => {
  const notes = [
    {
      id: "n-1",
      midi: 64,
      name: "E4",
      startSec: 0.0,
      durSec: 0.5,
      endSec: 0.5,
      velocity: 100,
      conf: 0.92,
      meanCents: 24,
      maxBendCents: 35,
      pitchBendPoints: [
        { tNorm: 0.2, cents: 18, conf: 0.9 },
        { tNorm: 0.6, cents: 35, conf: 0.92 },
      ],
    },
    {
      id: "n-2",
      midi: 67,
      name: "G4",
      startSec: 0.5,
      durSec: 0.5,
      endSec: 1.0,
      velocity: 94,
      conf: 0.88,
      meanCents: -4,
      maxBendCents: 4,
      pitchBendPoints: [],
    },
  ];

  // Valid SMF Type 0 binary .mid with MThd + MTrk + End-of-Track + CREPE pitch bends
  const midWithBends = encodeStandardMidiFile(notes, {
    bpm: 120,
    trackName: "Test Studio",
    gmProgram: 4,
    includePitchBends: true,
  });
  const hdr = parseStandardMidiHeader(midWithBends.bytes);
  assert.equal(hdr.headerTag, "MThd");
  assert.equal(hdr.headerLen, 6);
  assert.equal(hdr.format, 0);
  assert.equal(hdr.tracks, 1);
  assert.equal(hdr.tpq, 480);
  assert.equal(hdr.trackTag, "MTrk");
  assert.equal(hdr.matchesSize, true);
  assert.equal(midWithBends.pitchBendCount, 2);
  // End-of-track meta event: 0xFF 0x2F 0x00
  const tail = midWithBends.bytes.subarray(midWithBends.bytes.length - 3);
  assert.deepEqual([...tail], [0xff, 0x2f, 0x00]);

  const midNoBends = encodeStandardMidiFile(notes, { bpm: 120, includePitchBends: false });
  assert.equal(midNoBends.pitchBendCount, 0);

  // Offline PCM synth WAV bounce honors tempo slow-down (0.5x is longer than 1.0x), clips straddling loop notes, and writes valid RIFF/WAVE header
  const pcm1x = renderNotesToPcm(notes, {
    voiceId: "rhodes",
    rate: 1.0,
    sampleRate: BASIC_PITCH_SR,
  });
  const pcmHalf = renderNotesToPcm(notes, {
    voiceId: "rhodes",
    rate: 0.5,
    sampleRate: BASIC_PITCH_SR,
  });
  assert.ok(
    pcmHalf.length > pcm1x.length * 1.5,
    "0.5x practice slow-down must stretch rendered WAV length",
  );

  // Straddling loop note clipping: a 4s note clipped to loop [0.5s, 1.0s] yields ~0.85s buffer (0.5s + 0.35s tail), not 4.35s
  const straddling = [{
    id: "long-1",
    midi: 60,
    startSec: 0.0,
    durSec: 4.0,
    endSec: 4.0,
    velocity: 100,
  }];
  const pcmClipped = renderNotesToPcm(straddling, {
    voiceId: "electric-piano",
    rate: 1.0,
    sampleRate: BASIC_PITCH_SR,
    loopEnabled: true,
    loopStartSec: 0.5,
    loopEndSec: 1.0,
  });
  assert.equal(pcmClipped.length, Math.round((0.5 + 0.35) * BASIC_PITCH_SR));
  // Verify audio energy decays near end of clipped window rather than sustaining full 4s
  let tailPeak = 0;
  for (let i = Math.round(0.75 * BASIC_PITCH_SR); i < pcmClipped.length; i++) {
    tailPeak = Math.max(tailPeak, Math.abs(pcmClipped[i]));
  }
  assert.ok(
    tailPeak < 0.05,
    `clipped loop note should end by 0.5s (+tail), got tailPeak=${tailPeak}`,
  );

  const wavBytes = encodeWavPcm16(pcm1x, BASIC_PITCH_SR);
  assert.equal(Buffer.from(wavBytes.subarray(0, 4)).toString("ascii"), "RIFF");
  assert.equal(Buffer.from(wavBytes.subarray(8, 12)).toString("ascii"), "WAVE");
  assert.equal(Buffer.from(wavBytes.subarray(36, 40)).toString("ascii"), "data");

  // Formula-injection safety on EVERY dangerous CSV prefix (/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/)
  for (
    const dangerous of [
      "=CMD()",
      "+SUM(1,2)",
      "-2+3",
      "@IMPORT",
      "  =HYPERLINK()",
      "\t=1",
      "\r\n+1",
      "\nplain",
    ]
  ) {
    const safe = sanitizeCsvCell(dangerous);
    assert.ok(
      safe.startsWith("\"'"),
      `expected single-quote formula guard for ${JSON.stringify(dangerous)}, got ${safe}`,
    );
  }
  assert.equal(sanitizeCsvCell("Jazz Piano"), "Jazz Piano");

  // gmProgram: 0 (Acoustic Grand Piano) MUST be preserved, while undefined/null defaults to 4 (Warm Rhodes)
  const pianoSnap = captureMelodyExportSnapshot({
    sourceId: "piano-zero",
    voiceId: "electric-piano",
    gmProgram: 0,
    notes,
  });
  assert.equal(
    pianoSnap.gmProgram,
    0,
    "gmProgram 0 (Acoustic Grand Piano) must not fall back to 4",
  );
  assert.equal(captureMelodyExportSnapshot({ sourceId: "default-prog", notes }).gmProgram, 4);
  assert.equal(
    captureMelodyExportSnapshot({ sourceId: "null-prog", gmProgram: null, notes }).gmProgram,
    4,
  );

  const snap = captureMelodyExportSnapshot({
    sourceId: "blues-guitar",
    sourceLabel: "=EVIL_CLIP,v1",
    sourceKind: "synth",
    durationSec: 3.4,
    bpm: 94,
    playbackRate: 0.75,
    quantizeGrid: "1/8",
    scaleId: "pentatonic-minor",
    voiceId: "nylon-guitar",
    voiceLabel: "Nylon Guitar",
    stagesAvailable: { basicPitch: true, crepe: true, genre: true },
    timingsMs: { basicPitch: 120, crepe: 240, genre: 480 },
    key: { label: "E minor" },
    genreMatch: {
      genreId: "blues",
      genreLabel: "Blues",
      score: 0.81,
      voice: { id: "nylon-guitar" },
    },
    notes,
    tabNotes: notesToGuitarTab(notes).tabNotes,
  });

  const csv = formatNoteSheetCsv(snap);
  assert.match(
    csv,
    /"'=EVIL_CLIP,v1"/,
    "malicious sourceLabel must be formula-sanitized and RFC4180 quoted",
  );
  const json = JSON.parse(formatNoteSheetJson(snap));
  assert.equal(json.schema, "webai.melody-studio.v1");
  assert.equal(json.models.stage1Transcription.modelId, BASIC_PITCH_MODEL_ID);
  assert.equal(json.models.stage2Pitch.modelId, CREPE_MODEL_ID);
  assert.equal(json.models.stage3Genre.modelId, GENRE_MODEL_ID);
  assert.equal(json.notes.length, 2);
});

test("all 3 FIFO stage clients enforce coalesced load, loading-only progress, fatal teardown, FIFO order & DISPOSED lifecycle", async () => {
  // 1. BasicPitchStageClient
  const bpWorkers = [];
  const bpProgress = [];
  const bp = new BasicPitchStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      bpWorkers.push(w);
      return w;
    },
  });

  const bl1 = bp.load((p) => bpProgress.push(p));
  const bl2 = bp.load();
  assert.equal(bpWorkers.length, 1);
  assert.equal(bpWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  bpWorkers[0].emit("message", {
    data: { type: "progress", p: { status: "progress", progress: 42 } },
  });
  assert.equal(bpProgress.length, 1, "load progress must forward during loading");

  // Unattributed load error terminates & nulls worker so Retry spawns fresh
  bpWorkers[0].emit("message", {
    data: { type: "error", message: "Offline Basic Pitch fetch failed" },
  });
  await assert.rejects(bl1, /Offline Basic Pitch/);
  await assert.rejects(bl2, /Offline Basic Pitch/);
  assert.equal(bpWorkers[0].terminated, true);
  assert.equal(bp.worker, null);

  // Retry spawns worker #2; stale events from worker #1 ignored
  const bl3 = bp.load();
  assert.equal(bpWorkers.length, 2);
  bpWorkers[0].emit("error", { message: "stale crash" });
  assert.equal(bp.worker, bpWorkers[1]);
  bpWorkers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal((await bl3).modelId, BASIC_PITCH_MODEL_ID);

  // Inference progress must NOT leak back to createModelLoader's download tracker
  bpWorkers[1].emit("message", {
    data: { type: "progress", p: { status: "progress", progress: 50 } },
  });
  assert.equal(
    bpProgress.length,
    1,
    "post-ready inference progress must not overwrite download status",
  );

  // Strict FIFO serialization
  const bt1 = bp.transcribe(new Float32Array(256));
  const bt2 = bp.transcribe(new Float32Array(256));
  const tSent1 = bpWorkers[1].posted.filter((m) => m.type === "transcribe");
  assert.equal(tSent1.length, 1, "only ONE Basic Pitch transcribe may be in-flight");
  bpWorkers[1].emit("message", { data: { type: "error", id: tSent1[0].id, message: "Bad PCM" } });
  await assert.rejects(bt1, /Bad PCM/);
  const tSent2 = bpWorkers[1].posted.filter((m) => m.type === "transcribe");
  assert.equal(tSent2.length, 2, "queue must drain next run after per-id error");

  const bpSeq0 = bp.disposeSeq;
  await bp.dispose();
  assert.equal(bp.disposeSeq, bpSeq0 + 1);
  assert.equal(bpWorkers[1].terminated, true);
  await assert.rejects(bt2, (err) => isDisposedError(err));

  // 2. CrepeStageClient (clip run + live streamWindow + messageerror teardown)
  const cWorkers = [];
  const crepe = new CrepeStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      cWorkers.push(w);
      return w;
    },
  });
  const cl1 = crepe.load();
  cWorkers[0].emit("messageerror", {});
  await assert.rejects(cl1, /unreadable message/);
  assert.equal(cWorkers[0].terminated, true);

  const cl2 = crepe.load();
  cWorkers[1].emit("message", { data: { type: "ready", device: "wasm (onnxruntime-web)" } });
  assert.equal((await cl2).modelId, CREPE_MODEL_ID);

  const cr1 = crepe.traceClip(new Float32Array(1024));
  const cs1 = crepe.streamWindow(new Float32Array(1024));
  assert.equal(crepe.isBusy(), true);
  assert.equal(
    cWorkers[1].posted.filter((m) => m.type === "run" || m.type === "stream-window").length,
    1,
  );

  const runId = cWorkers[1].posted.find((m) => m.type === "run").id;
  cWorkers[1].emit("message", {
    data: {
      type: "result",
      id: runId,
      f0: new Float32Array([440]),
      conf: new Float32Array([0.95]),
      times: new Float32Array([0]),
      nFrames: 1,
      ms: 42,
    },
  });
  assert.equal((await cr1).ms, 42);

  const streamMsg = cWorkers[1].posted.find((m) => m.type === "stream-window");
  assert.ok(streamMsg, "queued stream-window must drain after traceClip resolves");
  cWorkers[1].emit("message", {
    data: {
      type: "stream",
      id: streamMsg.id,
      f0: 440,
      conf: 0.9,
      activation: new Float32Array(360),
      nBins: 360,
    },
  });
  assert.equal((await cs1).f0, 440);
  await crepe.dispose();
  assert.equal(cWorkers[1].terminated, true);

  // 3. GenreStageClient (sends dispose + terminates cleanly)
  const gWorkers = [];
  const genre = new GenreStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      gWorkers.push(w);
      return w;
    },
  });
  const gl = genre.load();
  gWorkers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal((await gl).modelId, GENRE_MODEL_ID);
  const gr1 = genre.classify(new Float32Array(2048), 10);
  const gr2 = genre.classify(new Float32Array(2048), 10);
  assert.equal(gWorkers[0].posted.filter((m) => m.type === "run").length, 1);

  const gSeq0 = genre.disposeSeq;
  await genre.dispose();
  assert.equal(genre.disposeSeq, gSeq0 + 1);
  assert.ok(
    gWorkers[0].posted.some((m) => m.type === "dispose"),
    "GenreStageClient sends dispose before terminating",
  );
  assert.equal(gWorkers[0].terminated, true);
  await assert.rejects(gr1, (err) => isDisposedError(err));
  await assert.rejects(gr2, (err) => isDisposedError(err));
});

test("WebMidiBridge degrades honestly when unavailable and sends valid MIDI frames when connected", async () => {
  const unsupported = new WebMidiBridge({ requestMIDIAccess: null });
  // In Node, navigator.requestMIDIAccess is absent -> honest degradation
  assert.equal(unsupported.isSupported(), false);
  const res = await unsupported.connect();
  assert.equal(res.supported, false);
  assert.equal(res.connected, false);
  assert.match(res.message, /not supported/i);

  const sentFrames = [];
  const fakePort = {
    id: "port-1",
    name: "Virtual Synth",
    manufacturer: "WebAI",
    state: "connected",
    send: (f) => sentFrames.push(f),
  };
  const fakeAccess = { outputs: new Map([["port-1", fakePort]]), onstatechange: null };
  const bridge = new WebMidiBridge({ requestMIDIAccess: async () => fakeAccess });
  assert.equal(bridge.isSupported(), true);
  const conn = await bridge.connect();
  assert.equal(conn.connected, true);
  assert.equal(conn.outputs.length, 1);
  assert.equal(bridge.sendNoteOn(69, 100), true);
  assert.equal(bridge.sendPitchBend(100), true);
  assert.equal(bridge.sendNoteOff(69), true);
  bridge.allNotesOff();
  assert.deepEqual(sentFrames[0], [0x90, 69, 100]);
  assert.equal(sentFrames[1][0], 0xe0);
  assert.deepEqual(sentFrames[2], [0x80, 69, 0]);
  assert.deepEqual(sentFrames[3], [0xb0, 123, 0]);
});

test("createMicSessionGuard prevents double-start races and stops hot-mic tracks if aborted while getUserMedia is pending", async () => {
  let resolvePrompt;
  let calls = 0;
  let tracksStopped = 0;
  const fakeStream = {
    getTracks: () => [
      {
        stop() {
          tracksStopped++;
        },
      },
      {
        stop() {
          tracksStopped++;
        },
      },
    ],
  };

  const guard = createMicSessionGuard({
    getUserMedia: () => {
      calls++;
      return new Promise((resolve) => {
        resolvePrompt = resolve;
      });
    },
  });

  // 1. Start acquisition; second concurrent call must be rejected cleanly without calling getUserMedia twice
  const firstPromise = guard.acquire({ audio: true });
  assert.equal(guard.starting, true);
  assert.equal(calls, 1);

  const dup = await guard.acquire({ audio: true });
  assert.equal(dup.ok, false);
  assert.equal(dup.reason, "already-starting");
  assert.equal(calls, 1, "concurrent double-start must never invoke getUserMedia a second time");

  // 2. Abort (e.g. pagehide / preset switch / stop) BEFORE getUserMedia resolves -> returned stream tracks stopped immediately!
  guard.abort();
  assert.equal(guard.starting, false);
  resolvePrompt(fakeStream);

  const firstRes = await firstPromise;
  assert.equal(firstRes.ok, false);
  assert.equal(firstRes.reason, "aborted");
  assert.equal(firstRes.stream, null);
  assert.equal(
    tracksStopped,
    2,
    "every MediaStreamTrack must be stopped immediately to prevent hot-mic leak",
  );

  // 3. Subsequent acquire after rejection resets starting cleanly
  const errGuard = createMicSessionGuard({
    getUserMedia: async () => {
      throw new Error("Permission dismissed");
    },
  });
  await assert.rejects(errGuard.acquire({ audio: true }), /Permission dismissed/);
  assert.equal(errGuard.starting, false);

  // 4. Clean normal acquisition succeeds
  const okGuard = createMicSessionGuard({
    getUserMedia: async () => fakeStream,
  });
  const okRes = await okGuard.acquire({ audio: true });
  assert.equal(okRes.ok, true);
  assert.equal(okRes.stream, fakeStream);
  assert.equal(okGuard.starting, false);
});

test("showcases/melody-studio/ enforces design tokens, exact data-lines, reused workers, pin hygiene, a11y & 1080x720 WebP thumbnail", () => {
  const dir = join(ROOT, "showcases/melody-studio");
  const files = readdirSync(dir);
  assert.ok(
    !files.includes("worker.js"),
    "must reuse existing model workers rather than duplicating worker.js",
  );
  for (const f of files) {
    assert.doesNotMatch(
      f,
      /\.(wav|mp3|ogg|m4a|flac|webm|aac|opus)$/i,
      `must not bundle audio files: ${f}`,
    );
  }

  const html = readFileSync(join(dir, "index.html"), "utf8");
  const cssFile = readFileSync(join(dir, "styles.css"), "utf8");
  const js = readFileSync(join(dir, "melody.js"), "utf8");
  const core = readFileSync(join(dir, "melody-core.mjs"), "utf8");

  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/melody-studio\/"/);
  assert.match(html, /<main[\s>]/, "index.html must include <main> landmark");
  assert.match(html, /class="skip-link/, "index.html must include a skip link");
  assert.match(html, /href="styles\.css"/, "index.html must link styles.css");
  assert.match(cssFile, /min-block-size:\s*44px/, "styles.css must enforce >=44px tap targets");
  assert.match(
    cssFile,
    /prefers-reduced-motion:\s*reduce/,
    "styles.css must respect prefers-reduced-motion",
  );
  assert.match(html, /lib\/show-code\.js/, "index.html must wire lib/show-code.js");
  assert.match(html, /26\.3 MB/);
  assert.match(js, /TOTAL_CORE_SIZE_MB/, "melody.js must import/use TOTAL_CORE_SIZE_MB");
  assert.match(
    js,
    /triggerPrimaryAction/,
    "melody.js must wire triggerPrimaryAction for fresh-visit CTA",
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
      "showcases/melody-studio/index.html <style> must use design-system tokens only (zero raw hex)",
    );
  }

  // Zero innerHTML assignments, reused workers, exact modelIds, Promise.allSettled, busy upload lock, pagehide
  assert.doesNotMatch(html, /\.innerHTML\s*=/);
  assert.doesNotMatch(js, /\.innerHTML\s*=/);
  assert.doesNotMatch(core, /\.innerHTML\s*=/);
  assert.match(js, /createModelLoader\(/);
  assert.match(js, /\.\.\/\.\.\/models\/basic-pitch-transcription\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/pitch-detection\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/music-genre-classification\/worker\.js/);
  assert.equal(BASIC_PITCH_MODEL_ID, "spotify/basic-pitch");
  assert.equal(BASIC_PITCH_SIZE_MB, 0.3);
  assert.equal(CREPE_MODEL_ID, "niobures/CREPE");
  assert.equal(CREPE_SIZE_MB, 2);
  assert.equal(GENRE_MODEL_ID, "onnx-community/Musical-genres-Classification-Hubert-V1-ONNX");
  assert.equal(GENRE_SIZE_MB, 24);
  assert.match(js, /Promise\.allSettled/);
  assert.match(js, /fileInput\.disabled\s*=/);
  assert.match(js, /onDispose:/);
  assert.match(js, /pagehide/);

  // Pin hygiene: zero @huggingface/transformers@ or onnxruntime-web@ markers
  for (const [name, text] of [["index.html", html], ["melody.js", js], ["melody-core.mjs", core]]) {
    assert.doesNotMatch(
      text,
      /@huggingface\/transformers@/,
      `${name} must not contain transformers pin markers`,
    );
    assert.doesNotMatch(text, /onnxruntime-web@/, `${name} must not contain ORT pin markers`);
  }

  // Verify exact complete-function/class data-lines boundaries on all 4 Show the code disclosures
  const fileLineMap = {
    "./melody-core.mjs": core.split("\n"),
    "./melody.js": js.split("\n"),
  };
  const showCodeMatches = [
    ...html.matchAll(
      /<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/gs,
    ),
  ];
  assert.equal(
    showCodeMatches.length,
    4,
    "index.html must include exactly 4 Show the code disclosures",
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
  const thumbPath = join(ROOT, "showcases/thumbs/melody-studio.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/melody-studio.webp must exist");
  const thumbBuf = readFileSync(thumbPath);
  const dims = parseWebpDimensions(thumbBuf);
  assert.equal(dims.width, 1080, `thumbnail width must be 1080px, got ${dims.width}`);
  assert.equal(dims.height, 720, `thumbnail height must be 720px, got ${dims.height}`);
  assert.ok(
    thumbBuf.byteLength > 8_000 && thumbBuf.byteLength < 350_000,
    `unexpected thumbnail size: ${thumbBuf.byteLength} bytes`,
  );
});
