// Unit, audio-preset, VAD-segmentation, speaker-diarization, cross-turn PII redaction,
// exporter, FIFO worker lifecycle, MutationObserver pack driver, mic recorder, WebMCP,
// and static/design-system contract tests for /showcases/meeting-scribe/ ("Meeting Scribe Studio").
// Browser-free & network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  buildDiarizedTimeline,
  buildMeetingPresetAudio,
  computeWaveformBins,
  EMBEDDING_DIM,
  encodeMonoWav,
  formatDisplayTime,
  formatMeetingJson,
  formatMeetingMarkdown,
  formatMeetingSrt,
  formatMeetingVtt,
  formatSrtTime,
  formatVttTime,
  FULL_STUDIO_MB,
  getPresetById,
  l2Normalize,
  LICENSED_AUDIO_SOURCES,
  MEETING_PRESETS,
  MOONSHINE_MODEL_ID,
  parseWavToFloat32,
  RAMPART_MODEL_ID,
  resolvePipelineStatus,
  SAMPLE_PII_TURN_TEXT,
  SAMPLE_RATE,
  sanitizeFileToken,
  scrubTranscriptTurns,
  segmentSpeechTurns,
  STAGE_IDS,
  STAGE_SPECS,
  TRANSCRIBE_PACK_MB,
  WESPEAKER_MODEL_ID,
} from "../showcases/meeting-scribe/meeting-scribe-core.mjs";

import {
  computeTimelineGeometry,
  driveLoaderElement,
  isDisposedError,
  projectXToTime,
  registerScribeWebMcpTools,
  ScribeMicRecorder,
  STAGE_WORKER_URLS,
  StudioStageClient,
} from "../showcases/meeting-scribe/meeting-scribe.js";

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

function createMockLoaderRoot(initialState, handlers = {}) {
  const observers = new Set();
  const clicks = [];
  const root = {
    dataset: { state: initialState },
    clicks,
    get observerCount() {
      return observers.size;
    },
    setState(next) {
      root.dataset.state = next;
      for (const cb of [...observers]) cb();
    },
    querySelector(sel) {
      const cur = root.dataset.state;
      const h = handlers[cur];
      if (!h) return null;
      const isPrimarySel = sel.includes(":not(.secondary)");
      if (isPrimarySel && h.primary) {
        return {
          click: () => {
            clicks.push(`${cur}:primary`);
            h.primary(root);
          },
        };
      }
      if (!isPrimarySel && (h.any || h.primary)) {
        const fn = h.any || h.primary;
        const kind = h.any ? "any" : "primary";
        return {
          click: () => {
            clicks.push(`${cur}:${kind}`);
            fn(root);
          },
        };
      }
      return null;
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

// ── 1. Audio Provenance, Presets & Reused Workers ────────────────────────────

test("curated meeting presets use ONLY ledgered audio (never ted.wav, zero new audio files) and all 3 workers exist", () => {
  assert.equal(MEETING_PRESETS.length, 3);
  assert.equal(STAGE_SPECS.length, 3);
  assert.equal(TRANSCRIBE_PACK_MB, 65);
  assert.equal(FULL_STUDIO_MB, 86.4);
  assert.equal(MOONSHINE_MODEL_ID, "onnx-community/moonshine-base-ONNX");
  assert.equal(WESPEAKER_MODEL_ID, "onnx-community/wespeaker-voxceleb-resnet34-LM");
  assert.equal(RAMPART_MODEL_ID, "nationaldesignstudio/rampart");

  const ledger = JSON.parse(readFileSync(join(ROOT, "audio-provenance/ledger.json"), "utf8"));
  const ledgerPaths = new Set(ledger.entries.flatMap((e) => e.paths));

  for (const src of Object.values(LICENSED_AUDIO_SOURCES)) {
    assert.ok(!src.sourcePath.includes("ted.wav"), "must never reference ted.wav");
    assert.ok(existsSync(join(ROOT, src.sourcePath)), `audio source missing: ${src.sourcePath}`);
    assert.ok(ledgerPaths.has(src.sourcePath), `audio source not in ledger: ${src.sourcePath}`);
  }

  const dir = join(ROOT, "showcases/meeting-scribe");
  for (const f of readdirSync(dir)) {
    assert.doesNotMatch(f, /\.(wav|mp3|ogg|m4a|flac|webm)$/i, `must not bundle audio files: ${f}`);
  }
  assert.ok(!readdirSync(dir).includes("worker.js"), "must reuse standalone model workers");

  for (const id of STAGE_IDS) {
    assert.ok(existsSync(STAGE_WORKER_URLS[id]), `missing worker for ${id}`);
  }
  assert.equal(getPresetById("unknown").id, MEETING_PRESETS[0].id);
});

test("preset assembly + WAV codec + energy turn segmentation recover clean speech turns from real ledgered WAVs", () => {
  const jfkBuf = readFileSync(join(ROOT, LICENSED_AUDIO_SOURCES.jfk.sourcePath));
  const libriBuf = readFileSync(join(ROOT, LICENSED_AUDIO_SOURCES.libri.sourcePath));
  const jfk = parseWavToFloat32(jfkBuf.buffer.slice(jfkBuf.byteOffset, jfkBuf.byteOffset + jfkBuf.byteLength));
  const libri = parseWavToFloat32(libriBuf.buffer.slice(libriBuf.byteOffset, libriBuf.byteOffset + libriBuf.byteLength));

  assert.equal(jfk.sampleRate, SAMPLE_RATE);
  assert.equal(libri.sampleRate, SAMPLE_RATE);

  const built = buildMeetingPresetAudio(MEETING_PRESETS[0], { jfk: jfk.pcm, libri: libri.pcm });
  assert.ok(built.durationSec > 10 && built.durationSec < 16);
  assert.equal(built.expectedSegments.length, 3);

  const wavBytes = encodeMonoWav(built.pcm, SAMPLE_RATE);
  const decoded = parseWavToFloat32(wavBytes.buffer);
  assert.equal(decoded.pcm.length, built.pcm.length);

  const turns = segmentSpeechTurns(built.pcm, { sampleRate: SAMPLE_RATE });
  assert.ok(turns.length >= 3, `expected >=3 turns from board-briefing, got ${turns.length}`);
  for (let i = 1; i < turns.length; i++) {
    assert.ok(turns[i].startSec >= turns[i - 1].endSec - 0.001, "turns must be non-overlapping and monotonic");
  }

  const bins = computeWaveformBins(built.pcm, 160);
  assert.equal(bins.bins, 160);
  assert.ok(bins.max.some((v) => v > 0.05));
});

// ── 2. Speaker Diarization & Live Renaming ───────────────────────────────────

test("buildDiarizedTimeline clusters speakers by cosine threshold, honors renames, and computes talk-time breakdown", () => {
  const spkA1 = makeUnitVec(101);
  const spkB1 = makeUnitVec(9001);
  // Perturb spkA1 slightly so cosine ~ 0.94 (same speaker)
  const spkA2Raw = new Float32Array(EMBEDDING_DIM);
  for (let i = 0; i < EMBEDDING_DIM; i++) spkA2Raw[i] = spkA1[i] * 0.96 + spkB1[i] * 0.1;
  const spkA2 = l2Normalize(spkA2Raw).vector;

  const turns = [
    { turnIndex: 0, startSec: 0.4, endSec: 4.0, durationSec: 3.6, text: "Opening agenda." },
    { turnIndex: 1, startSec: 4.8, endSec: 9.6, durationSec: 4.8, text: "Quarterly update." },
    { turnIndex: 2, startSec: 10.4, endSec: 14.0, durationSec: 3.6, text: "Closing action items." },
  ];

  const diar = buildDiarizedTimeline({
    turns,
    embeddings: [spkA1, spkB1, spkA2],
    threshold: 0.48,
    speakerNames: { "spk-0": "Alex", "spk-1": "Jordan" },
  });

  assert.equal(diar.diarized, true);
  assert.equal(diar.speakers.length, 2);
  assert.equal(diar.turns[0].speakerLabel, "Alex");
  assert.equal(diar.turns[1].speakerLabel, "Jordan");
  assert.equal(diar.turns[2].speakerLabel, "Alex");
  assert.equal(diar.similarityMatrix.length, 3);
  assert.ok(Math.abs(diar.similarityMatrix[0][0] - 1) < 1e-6);

  const pctSum = diar.speakers.reduce((s, x) => s + x.sharePct, 0);
  assert.ok(Math.abs(pctSum - 100) < 0.05);

  // Slightly correlated Speaker B (cosine ~0.25 with Speaker A) splits at 0.48 and merges at 0.15
  const spkBCorrRaw = new Float32Array(EMBEDDING_DIM);
  for (let i = 0; i < EMBEDDING_DIM; i++) spkBCorrRaw[i] = spkB1[i] * 0.94 + spkA1[i] * 0.3;
  const spkBCorr = l2Normalize(spkBCorrRaw).vector;

  const merged = buildDiarizedTimeline({
    turns,
    embeddings: [spkA1, spkBCorr, spkA2],
    threshold: 0.15,
  });
  assert.equal(merged.speakers.length, 1);
});

// ── 3. Cross-Turn Rampart PII Scrubbing & Real Exports ───────────────────────

test("scrubTranscriptTurns supports original, [TAG], block, and surrogate modes plus Markdown/SRT/VTT/JSON exports", () => {
  const turns = [
    {
      turnIndex: 0,
      startSec: 0.5,
      endSec: 4.2,
      durationSec: 3.7,
      speakerKey: "spk-0",
      speakerLabel: "Alex",
      text: "Please email Clara Bennett at clara@northwind.org.",
      piiSpans: [
        { type: "GIVEN_NAME", label: "Given Name", group: "identity", start: 13, end: 18, score: 0.96 },
        { type: "SURNAME", label: "Surname", group: "identity", start: 19, end: 26, score: 0.94 },
        { type: "EMAIL", label: "Email", group: "contact", start: 30, end: 49, score: 0.99 },
      ],
    },
    {
      turnIndex: 1,
      startSec: 5.0,
      endSec: 8.5,
      durationSec: 3.5,
      speakerKey: "spk-1",
      speakerLabel: "Jordan",
      text: "Confirm with Clara by calling +1-415-555-0192.",
      piiSpans: [
        { type: "GIVEN_NAME", label: "Given Name", group: "identity", start: 13, end: 18, score: 0.91 },
        { type: "PHONE", label: "Phone", group: "contact", start: 30, end: 45, score: 0.97 },
      ],
    },
  ];

  const tagged = scrubTranscriptTurns(turns, { mode: "tag", minScore: 0.5 });
  assert.equal(tagged.totalSpans, 5);
  assert.equal(tagged.redactedCount, 5);
  assert.match(tagged.turns[0].redactedText, /\[GIVEN_NAME_1\] \[SURNAME_1\] at \[EMAIL_1\]/);
  // Cross-turn consistency: "Clara" gets [GIVEN_NAME_1] again in Turn 2!
  assert.match(tagged.turns[1].redactedText, /\[GIVEN_NAME_1\] by calling \[PHONE_1\]/);

  const blocked = scrubTranscriptTurns(turns, { mode: "block", minScore: 0.5 });
  assert.match(blocked.turns[0].redactedText, /█{4,}/);

  const surr = scrubTranscriptTurns(turns, { mode: "pseudonym", minScore: 0.5 });
  assert.doesNotMatch(surr.turns[0].redactedText, /clara@northwind\.org/);

  const orig = scrubTranscriptTurns(turns, { mode: "original", minScore: 0.5 });
  assert.equal(orig.turns[0].redactedText, turns[0].text);

  // Formatters
  const srt = formatMeetingSrt(tagged.turns, { redacted: true });
  assert.match(srt, /^1\n00:00:00,500 --> 00:00:04,200\n\[Alex\]/);
  assert.match(srt, /\[EMAIL_1\]/);

  const vtt = formatMeetingVtt(tagged.turns, { redacted: true });
  assert.match(vtt, /^WEBVTT\n\n1\n00:00:00\.500 --> 00:00:04\.200\n<v Alex>/);

  const md = formatMeetingMarkdown(
    {
      title: "Q4 Planning",
      durationSec: 8.5,
      redactionMode: "tag",
      piiTotalSpans: tagged.totalSpans,
      piiRiskLevel: tagged.risk.level,
      speakers: [
        { speakerLabel: "Alex", turnCount: 1, totalDurationSec: 3.7, sharePct: 51.4 },
        { speakerLabel: "Jordan", turnCount: 1, totalDurationSec: 3.5, sharePct: 48.6 },
      ],
      turns: tagged.turns,
    },
    { redacted: true },
  );
  assert.match(md, /# Meeting Minutes — Q4 Planning/);
  assert.match(md, /\| Alex \| 1 \| 3\.70 s \| 51\.4% \|/);
  assert.match(md, /\[PHONE_1\]/);

  const jsonStr = formatMeetingJson({ ok: true, turns: tagged.turns });
  assert.equal(JSON.parse(jsonStr).ok, true);

  assert.equal(formatSrtTime(65.125), "00:01:05,125");
  assert.equal(formatVttTime(65.125), "00:01:05.125");
  assert.equal(formatDisplayTime(65.2), "01:05.2");
  assert.equal(sanitizeFileToken("../Weird Meeting!"), "weird-meeting");
  assert.match(SAMPLE_PII_TURN_TEXT, /clara\.bennett@northwind\.org/);
});

// ── 4. Hardened StudioStageClient, Pack Driver, Mic & WebMCP ─────────────────

test("StudioStageClient handles FIFO requests, Rampart batchResult, load errors, and err.isDisposed release", async () => {
  const workers = [];
  const client = new StudioStageClient({
    stageId: "rampart",
    workerUrl: STAGE_WORKER_URLS.rampart,
    label: "Rampart PII",
    workerFactory: () => {
      const w = createFakeWorker();
      workers.push(w);
      return w;
    },
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.length, 1);

  workers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await Promise.all([p1, p2]);
  assert.equal(client.ready, true);

  const r1 = client.request((id) => ({ type: "analyzeBatch", id, texts: ["a"] }));
  const r2 = client.request((id) => ({ type: "analyzeBatch", id, texts: ["b"] }));
  assert.equal(workers[0].posted.length, 2); // FIFO: second stays queued until first resolves

  workers[0].emit("message", { data: { type: "batchResult", id: 1, results: [{ spans: [] }], ms: 12 } });
  const res1 = await r1;
  assert.equal(res1.ms, 12);
  assert.equal(workers[0].posted.length, 3);

  // Intentional dispose rejects in-flight with err.isDisposed = true
  client.dispose("Released");
  assert.equal(workers[0].terminated, true);
  await assert.rejects(r2, (err) => isDisposedError(err));
});

test("driveLoaderElement resolves download-required, single error retry, and mid-load release cleanly", async () => {
  const { root, FakeObserver } = createMockLoaderRoot("download-required", {
    "download-required": {
      primary: (r) => {
        r.setState("downloading");
        setTimeout(() => r.setState("ready"), 5);
      },
    },
  });
  const outcome = await driveLoaderElement(root, { ObserverImpl: FakeObserver });
  assert.equal(outcome, "ready");
  assert.deepEqual(root.clicks, ["download-required:primary"]);
  assert.equal(root.observerCount, 0);

  const errMock = createMockLoaderRoot("error", {
    error: {
      primary: (r) => r.setState("ready"),
    },
  });
  assert.equal(await driveLoaderElement(errMock.root, { ObserverImpl: errMock.FakeObserver }), "ready");
  assert.deepEqual(errMock.root.clicks, ["error:primary"]);

  const relMock = createMockLoaderRoot("released", {
    released: {
      primary: (r) => r.setState("initialising"),
    },
  });
  const relProm = driveLoaderElement(relMock.root, { ObserverImpl: relMock.FakeObserver });
  relMock.root.setState("released");
  assert.equal(await relProm, "released");
});

test("ScribeMicRecorder cleans up tracks on start() throw & abort(), and registerScribeWebMcpTools aborts cleanly", async () => {
  let stopped = 0;
  const fakeStream = { getTracks: () => [{ stop: () => { stopped += 1; } }] };
  class ThrowingRecorder {
    constructor() {}
    addEventListener() {}
    start() {
      throw new Error("boom");
    }
  }
  const rec = new ScribeMicRecorder({
    nav: { mediaDevices: { getUserMedia: async () => fakeStream } },
    MediaRecorderCtor: ThrowingRecorder,
  });
  await assert.rejects(() => rec.start(), /boom/);
  assert.equal(stopped, 1);
  assert.equal(rec.recording, false);
  assert.equal(rec.micPending, false);

  const registered = [];
  const handle = registerScribeWebMcpTools(
    { getSnapshot: () => ({}), setRedactionMode: () => ({}), renameSpeaker: () => ({}) },
    {
      nav: {
        modelContext: {
          registerTool: (def, opts) => registered.push({ def, opts }),
        },
      },
    },
  );
  assert.equal(registered.length, 3);
  assert.equal(registered[0].opts.signal.aborted, false);
  handle.cleanup();
  assert.equal(registered[0].opts.signal.aborted, true);

  // 0-chunk stop invokes onFinish(null) cleanly
  let emptyFinishCalled = false;
  class EmptyRecorder {
    constructor() {
      this._listeners = {};
      this.state = "recording";
    }
    addEventListener(t, fn) {
      (this._listeners[t] ||= []).push(fn);
    }
    start() {}
    stop() {
      this.state = "inactive";
      for (const fn of this._listeners.stop || []) fn();
    }
  }
  const rec2 = new ScribeMicRecorder({
    nav: { mediaDevices: { getUserMedia: async () => fakeStream } },
    MediaRecorderCtor: EmptyRecorder,
  });
  await rec2.start({
    onFinish: (b) => {
      assert.equal(b, null);
      emptyFinishCalled = true;
    },
  });
  await rec2.stop();
  assert.equal(emptyFinishCalled, true);

  const geom = computeTimelineGeometry(340, 200);
  assert.ok(geom.plotW > 200);
  assert.equal(projectXToTime(geom.padX + geom.plotW / 2, geom, 10), 5);
});

test("parseWavToFloat32 decodes 24-bit PCM and throws on unsupported encodings; manual notes stay out of diarization matrix", () => {
  // Build minimal 24-bit PCM WAV (2 frames: +0.5 and -0.5)
  const buf24 = new ArrayBuffer(44 + 6);
  const v24 = new DataView(buf24);
  const wStr = (off, s) => {
    for (let i = 0; i < s.length; i++) v24.setUint8(off + i, s.charCodeAt(i));
  };
  wStr(0, "RIFF");
  v24.setUint32(4, 36 + 6, true);
  wStr(8, "WAVE");
  wStr(12, "fmt ");
  v24.setUint32(16, 16, true);
  v24.setUint16(20, 1, true);
  v24.setUint16(22, 1, true);
  v24.setUint32(24, 16000, true);
  v24.setUint32(28, 16000 * 3, true);
  v24.setUint16(32, 3, true);
  v24.setUint16(34, 24, true);
  wStr(36, "data");
  v24.setUint32(40, 6, true);
  // Frame 0: 0x400000 (+0.5)
  v24.setUint8(44, 0x00);
  v24.setUint8(45, 0x00);
  v24.setUint8(46, 0x40);
  // Frame 1: 0xC00000 (-0.5)
  v24.setUint8(47, 0x00);
  v24.setUint8(48, 0x00);
  v24.setUint8(49, 0xc0);
  const parsed24 = parseWavToFloat32(buf24);
  assert.equal(parsed24.pcm.length, 2);
  assert.ok(Math.abs(parsed24.pcm[0] - 0.5) < 1e-5);
  assert.ok(Math.abs(parsed24.pcm[1] + 0.5) < 1e-5);

  // Unsupported format (mu-law format=7) must throw for AudioContext fallback
  const badBuf = buf24.slice(0);
  new DataView(badBuf).setUint16(20, 7, true);
  assert.throws(() => parseWavToFloat32(badBuf), /Unsupported WAV encoding/);

  // Manual note turn excluded from similarityMatrix & audio talk-time stats
  const spkA = makeUnitVec(11);
  const spkB = makeUnitVec(22);
  const diar = buildDiarizedTimeline({
    turns: [
      { turnIndex: 0, startSec: 0.4, endSec: 2.4, durationSec: 2.0, text: "Hello", isManual: false },
      { turnIndex: 1, startSec: 3.0, endSec: 5.0, durationSec: 2.0, text: "World", isManual: false },
      { turnIndex: 2, startSec: 5.0, endSec: 5.0, durationSec: 0, text: SAMPLE_PII_TURN_TEXT, isManual: true },
    ],
    embeddings: [spkA, spkB, null],
  });
  assert.equal(diar.similarityMatrix.length, 2);
  assert.equal(diar.turns[2].speakerKey, "note");
  assert.equal(diar.speakers.length, 2);
  assert.equal(diar.speakers.reduce((s, x) => s + x.turnCount, 0), 2);
});

test("subtitle/markdown exporters sanitize pipes, blank lines, --> arrows, VTT tags, and exported piiCount", () => {
  const dirtyTurns = [
    {
      speakerLabel: "Alex | Lead\nTeam",
      startSec: 0.5,
      endSec: 2.0,
      text: "Check A --> B\n\n<script> & co",
      redactedText: "Check A --> B\n\n<script> & co",
      piiCount: 2,
    },
  ];
  const srt = formatMeetingSrt(dirtyTurns, { redacted: true });
  assert.doesNotMatch(srt, /-->\s*B/);
  assert.doesNotMatch(srt, /\n\n<script>/);

  const vtt = formatMeetingVtt(dirtyTurns, { redacted: true });
  assert.match(vtt, /&lt;script&gt; &amp; co/);
  assert.doesNotMatch(vtt, /-->\s*B/);

  const md = formatMeetingMarkdown(
    {
      title: "Sync",
      durationSec: 2.0,
      speakers: [{ speakerLabel: "Alex | Lead", turnCount: 1, totalDurationSec: 1.5, sharePct: 100 }],
      turns: dirtyTurns,
    },
    { redacted: true },
  );
  assert.match(md, /Alex \\\| Lead/);
  assert.match(md, /2 PII span\(s\)/);
});

test("resolvePipelineStatus preserves errors, surfaces sourceError, and stays calm on release", () => {
  const rel = resolvePipelineStatus({ isDisposing: true, stageStates: { moonshine: "ready" } });
  assert.equal(rel.tone, "muted");

  const srcErr = resolvePipelineStatus({
    sourceError: "Audio import failed: corrupt header",
    stageStates: { moonshine: "ready" },
  });
  assert.equal(srcErr.tone, "err");
  assert.match(srcErr.text, /corrupt header/);

  const err = resolvePipelineStatus({
    stageStates: { moonshine: "ready", wespeaker: "error", rampart: "ready" },
    stageErrors: { wespeaker: "Fetch failed" },
  });
  assert.equal(err.tone, "err");
  assert.match(err.text, /WeSpeaker ResNet34-LM: Fetch failed/);

  const ok = resolvePipelineStatus({
    stageStates: { moonshine: "ready", wespeaker: "ready", rampart: "ready" },
    turnCount: 3,
    speakerCount: 2,
    piiSpanCount: 4,
  });
  assert.equal(ok.tone, "ok");
  assert.match(ok.text, /3\/3 models/);
  assert.match(ok.text, /4 PII span\(s\) flagged/);
});

// ── 5. Strict Static, Design-System, Currency & Thumbnail Gates ──────────────

test("showcases/meeting-scribe/ satisfies app-shell, studio-bar, zero hex, zero innerHTML, literal modelIds, exact data-lines, and 1080x720 WebP thumbnail", () => {
  const dir = join(ROOT, "showcases/meeting-scribe");
  const html = readFileSync(join(dir, "index.html"), "utf8");
  const css = readFileSync(join(dir, "meeting-scribe.css"), "utf8");
  const js = readFileSync(join(dir, "meeting-scribe.js"), "utf8");
  const core = readFileSync(join(dir, "meeting-scribe-core.mjs"), "utf8");
  const manifest = JSON.parse(readFileSync(join(dir, "manifest.webmanifest"), "utf8"));

  assert.equal(manifest.display, "standalone");
  assert.ok(Array.isArray(manifest.file_handlers) && manifest.file_handlers.length >= 1);

  // App-shell, studio-bar, initStudioBar, standalone popover & host-mode adaptation
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/meeting-scribe\/"/);
  assert.match(html, /<body class="app-shell">/);
  assert.match(html, /class="studio-bar" data-studio-bar/);
  assert.match(html, /href="#about-showcase"/);
  assert.match(html, /id="studio-app-popover"[^>]*popover="auto"/s);
  assert.match(html, /https:\/\/scribe\.webai\.show/);
  assert.match(html, /data-studio-standalone-trigger/);
  assert.match(html, /data-studio-standalone-link/);
  assert.match(html, /initStudioBar\(\)/);
  assert.match(html, /<main id="main-content" tabindex="-1">/);
  assert.match(html, /role="status" aria-live="polite"/);
  assert.match(html, /lib\/show-code\.js/);

  // Accessible full-hit-box file input + :focus-within/:has focus ring + >=44px tap targets
  assert.doesNotMatch(html, /type="file"[^>]*\bhidden\b/);
  assert.doesNotMatch(html, /type="file"[^>]*class="[^"]*sr-only/);
  assert.match(css, /:focus-within[\s\S]*:has\(input:focus-visible\)/);
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);

  // Zero raw hex in CSS, JS, Core, HTML
  const cssNoComments = css.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.doesNotMatch(cssNoComments, /#[0-9a-fA-F]{3,8}\b/, "meeting-scribe.css must contain zero raw hex");
  assert.doesNotMatch(cssNoComments, /var\(--(?:ok|err)\)/, "must use --good/--bad tokens, never --ok/--err");
  assert.doesNotMatch(js, /#[0-9a-fA-F]{3,8}\b/, "meeting-scribe.js must contain zero raw hex");
  assert.doesNotMatch(core, /#[0-9a-fA-F]{3,8}\b/, "meeting-scribe-core.mjs must contain zero raw hex");
  assert.doesNotMatch(js, /--(?:ok|err)\b/);

  // Zero .innerHTML assignments
  assert.doesNotMatch(html, /\.innerHTML\s*=/);
  assert.doesNotMatch(js, /\.innerHTML\s*=/);
  assert.doesNotMatch(core, /\.innerHTML\s*=/);

  // Zero runtime version pins anywhere
  for (const content of [html, css, js, core]) {
    assert.doesNotMatch(content, /@huggingface\/transformers@|onnxruntime-web@/);
  }

  // Reused workers + literal modelIds + group: false on all 3 loaders
  assert.match(js, /\.\.\/\.\.\/models\/moonshine-asr\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/wespeaker-resnet34-lm\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/rampart-pii\/worker\.js/);
  assert.match(js, /modelId:\s*"onnx-community\/moonshine-base-ONNX"/);
  assert.match(js, /modelId:\s*"onnx-community\/wespeaker-voxceleb-resnet34-LM"/);
  assert.match(js, /modelId:\s*"nationaldesignstudio\/rampart"/);
  assert.match(js, /createModelLoader\(\{[\s\S]{0,200}group:\s*false/);
  assert.match(js, /controller\.subscribe\?\.\(/);
  assert.doesNotMatch(js, /\bonStateChange\s*:/, "must use controller.subscribe(), not nonexistent onStateChange");
  assert.match(js, /decodedOk\s*&&\s*seq\s*===\s*state\.sourceSeq/);
  const stageConfigs = js.match(/^\s+wireStageLoader\(\{/gm) || [];
  assert.equal(stageConfigs.length, 3, "all 3 model stages must call wireStageLoader with group: false");

  // NON_LITERAL_STAGE_PATTERNS guard across core & controller
  const nonLiteralModelIdRe = /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/;
  const strippedCore = core.replace(/\/\/.*$/gm, "").replace(/\/\*[\s\S]*?\*\//g, "");
  const strippedJs = js.replace(/\/\/.*$/gm, "").replace(/\/\*[\s\S]*?\*\//g, "");
  assert.doesNotMatch(strippedCore, nonLiteralModelIdRe, "core must not assign non-literal modelId");
  assert.doesNotMatch(strippedJs, nonLiteralModelIdRe, "js must not assign non-literal modelId");

  // Show the code data-lines verification
  const fileLineMap = {
    "./meeting-scribe-core.mjs": core.split("\n"),
    "./meeting-scribe.js": js.split("\n"),
  };
  const showCodeMatches = [
    ...html.matchAll(/<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/gs),
  ];
  assert.ok(showCodeMatches.length >= 4);
  for (const [, src, startStr, endStr] of showCodeMatches) {
    const lines = fileLineMap[src];
    assert.ok(lines, `unexpected show-code data-src: ${src}`);
    const startIdx = Number(startStr) - 1;
    const endIdx = Number(endStr) - 1;
    assert.match(lines[startIdx], /^export (async )?(function|class) /, `${src}:${startStr}`);
    assert.equal(lines[endIdx].trim(), "}", `${src}:${endStr}`);
  }

  // Live-captured 1080x720 3:2 WebP thumbnail exists
  const thumbPath = join(ROOT, "showcases/thumbs/meeting-scribe.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/meeting-scribe.webp must exist");
  const thumbBuf = readFileSync(thumbPath);
  const dims = parseWebpDimensions(thumbBuf);
  assert.equal(dims.width, 1080, `thumbnail width must be 1080px, got ${dims.width}`);
  assert.equal(dims.height, 720, `thumbnail height must be 720px, got ${dims.height}`);
  assert.ok(thumbBuf.byteLength > 8_000 && thumbBuf.byteLength < 350_000);
});
