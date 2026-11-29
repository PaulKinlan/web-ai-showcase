// Unit, procedural DSP, stem separation, STFT spectrogram, VAD regioning, OWASP formula-safe CSV,
// Audacity label track, SRT, upstreamModel JSON, StageWorkerClient FIFO, createMicGuard,
// clearInputError, WebMCP, NON_LITERAL_STAGE_PATTERNS, and static/design-system contract tests for
// /showcases/sound-lab/ (Sound Lab).

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  buildTimelineSlices,
  clampSelectionRange,
  computeAcousticProfile,
  computeRms,
  computeStemSeparation,
  computeStftSpectrogram,
  computeWaveformEnvelope,
  DEFAULT_CLAP_TAGS,
  deriveVadRegions,
  encodeWav16BitMono,
  escapeCsvCell,
  EXPORT_CSV_COLUMNS,
  formatAudacityLabelTrack,
  formatCueLedgerCsv,
  formatEventSrt,
  formatSoundLabJson,
  getPresetById,
  normalizeEventTags,
  rankClapScores,
  resampleLinear,
  sliceAudioForWindow,
  SOUND_PRESETS,
  speechOverlapRatio,
  STAGE1_REPO,
  STAGE1_SIZE_MB,
  STAGE1_UPSTREAM,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM,
  STAGE3_REPO,
  STAGE3_SIZE_MB,
  STAGE3_UPSTREAM,
  synthesizeSceneAudio,
  TOTAL_PACK_SIZE_MB,
} from "../showcases/sound-lab/sound-core.mjs";
import {
  clearInputError,
  computeTimelineGeometry,
  createMicGuard,
  isDisposedError,
  registerSoundLabWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
} from "../showcases/sound-lab/app.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/sound-lab");
const read = (p) => readFileSync(join(ROOT, p), "utf8");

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
    emit(data) {
      for (const fn of [...(listeners.get("message") || [])]) fn({ data });
    },
    fail(message) {
      for (const fn of [...(listeners.get("error") || [])]) fn({ message });
    },
  };
}

// ── 1. Zero Bundled Audio, Procedural Presets, Stem Separation & STFT ────────

test("procedural presets synthesize deterministically with zero bundled audio files in showcases/sound-lab/", () => {
  const dirFiles = readdirSync(DIR);
  for (const f of dirFiles) {
    assert.doesNotMatch(
      f,
      /\.(wav|mp3|ogg|m4a|webm|flac|opus)$/i,
      `showcases/sound-lab/ must NOT bundle audio file: ${f}`,
    );
  }

  assert.equal(SOUND_PRESETS.length, 4);
  assert.equal(TOTAL_PACK_SIZE_MB, 163);
  assert.equal(getPresetById("desk-keystrokes").id, "desk-keystrokes");
  assert.equal(getPresetById("missing"), null);

  for (const preset of SOUND_PRESETS) {
    const a = synthesizeSceneAudio(preset);
    const b = synthesizeSceneAudio(preset.id);
    assert.equal(a.mix48k.length, Math.round(preset.durationSec * 48000));
    assert.equal(a.mix16k.length, Math.round(preset.durationSec * 16000));
    assert.deepEqual(a.mix16k, b.mix16k, `${preset.id} must be deterministic`);
    assert.ok(computeRms(a.mix16k) > 0.03, `${preset.id} mix must have audible energy`);
    assert.ok(computeRms(a.speechRef16k) > 0.02, `${preset.id} speech ref must have energy`);
    assert.ok(computeRms(a.foleyRef16k) > 0.01, `${preset.id} foley ref must have energy`);
  }
});

test("stem separation, acoustic profiler, resampling, STFT spectrogram, and VAD regioning work cleanly", () => {
  const synth = synthesizeSceneAudio("desk-keystrokes");
  const sep = computeStemSeparation({
    noisy16k: synth.mix16k,
    enhanced16k: synth.speechRef16k,
    original48k: synth.mix48k,
  });
  assert.equal(sep.speech16k.length, synth.mix16k.length);
  assert.equal(sep.residual16k.length, synth.mix16k.length);
  assert.equal(sep.speech48k.length, synth.mix48k.length);
  assert.equal(sep.residual48k.length, synth.mix48k.length);

  // Verify additive identity: speech16k + residual16k ≈ noisy16k
  for (let i = 0; i < 200; i += 17) {
    assert.ok(Math.abs(sep.speech16k[i] + sep.residual16k[i] - synth.mix16k[i]) < 1e-5);
  }

  const profile = computeAcousticProfile({
    noisy16k: synth.mix16k,
    speech16k: sep.speech16k,
    residual16k: sep.residual16k,
    speechRef16k: synth.speechRef16k,
  });
  assert.equal(profile.separated, true);
  assert.equal(profile.nanCount, 0);
  assert.ok(
    profile.noiseFloorDropDb > 5,
    `expected noise floor drop > 5 dB, got ${profile.noiseFloorDropDb}`,
  );
  assert.ok(profile.residualEnergySharePct > 1 && profile.residualEnergySharePct < 99);

  const down = resampleLinear(synth.mix48k, 48000, 16000);
  assert.equal(down.length, synth.mix16k.length);

  const env = computeWaveformEnvelope(synth.mix16k, 160);
  assert.equal(env.bins, 160);
  assert.ok(env.max[20] >= env.min[20]);

  const spec = computeStftSpectrogram(synth.mix16k, 16000, { fftSize: 512, maxFrames: 120 });
  assert.equal(spec.frames, 120);
  assert.equal(spec.bins, 257);
  assert.ok(spec.maxDb > spec.minDb);

  // VAD regions + overlap
  const frameSec = 512 / 16000;
  const probs = new Float32Array(Math.round(8 / frameSec));
  for (let i = 0; i < probs.length; i++) {
    const t = i * frameSec;
    probs[i] = t >= 0.5 && t <= 2.3 ? 0.91 : 0.05;
  }
  const vad = deriveVadRegions(probs, frameSec, { threshold: 0.45, durationSec: 8 });
  assert.equal(vad.speechRegions.length, 1);
  assert.ok(vad.foleyRegions.length >= 2);
  assert.ok(speechOverlapRatio(0.5, 2.3, vad.speechRegions) > 0.9);
  assert.equal(speechOverlapRatio(4.0, 6.0, vad.speechRegions), 0);

  const slices = buildTimelineSlices(8.0, { windowSec: 2.0, hopSec: 1.5 });
  assert.ok(slices.length >= 4);
  const clamped = clampSelectionRange(3.2, 3.25, 8.0, 0.25);
  assert.ok(clamped.end - clamped.start >= 0.25);
  const windowed = sliceAudioForWindow(synth.mix48k, 48000, 1.0, 3.0);
  assert.equal(windowed.length, 96000);
  assert.equal(windowed[0], 0);
});

// ── 2. Tag Normalization, WAV Encoder, OWASP CSV, Audacity TXT, SRT & JSON ──

test("tag normalization, 16-bit WAV encoder, OWASP CSV, Audacity labels, SRT, and upstreamModel JSON work cleanly", () => {
  const tags = normalizeEventTags([
    "  human speech ",
    "Human Speech",
    "keyboard\ntyping\u0000",
    "rain on window",
  ]);
  assert.deepEqual(tags, ["human speech", "keyboard typing", "rain on window"]);
  assert.ok(DEFAULT_CLAP_TAGS.includes("keyboard typing"));

  const wav = encodeWav16BitMono(new Float32Array([0, 0.5, -0.5, 1]), 16000);
  assert.equal(wav.byteLength, 44 + 8);
  assert.equal(String.fromCharCode(...wav.subarray(0, 4)), "RIFF");
  assert.equal(String.fromCharCode(...wav.subarray(8, 12)), "WAVE");

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("  +SUM(A1)"), "'  +SUM(A1)");
  assert.equal(escapeCsvCell("\t-1"), "'\t-1");
  assert.equal(escapeCsvCell("\n@evil"), '"\'\n@evil"');

  const emptyCsv = formatCueLedgerCsv([]);
  assert.equal(emptyCsv, `${EXPORT_CSV_COLUMNS.join(",")}\r\n`);

  const rows = [
    {
      index: 1,
      label: "Slice 1",
      start: 0.0,
      end: 2.0,
      stem: "speech",
      vadSpeechRatio: 0.85,
      topEvent: '=HYPERLINK("http://evil")',
      topProb: 0.88,
      topCosine: 0.42,
      runnerUp: "rain on window",
      runnerUpProb: 0.09,
      ranked: [
        { label: '=HYPERLINK("http://evil")', prob: 0.88, cosine: 0.42 },
        { label: "rain on window", prob: 0.09, cosine: 0.14 },
      ],
    },
  ];
  const csv = formatCueLedgerCsv(rows);
  assert.match(csv, /"'=HYPERLINK\(""http:\/\/evil""\)"/);

  const audacity = formatAudacityLabelTrack([
    {
      start: 0.5,
      end: 2.5,
      stem: "residual",
      topEvent: "keyboard\ttyping",
      topProb: 0.81,
    },
  ]);
  assert.equal(audacity, "0.500000\t2.500000\tkeyboard typing [81%] (residual)\n");

  const srt = formatEventSrt([
    {
      start: 0.5,
      end: 2.5,
      stem: "residual",
      topEvent: "keyboard typing",
      topProb: 0.81,
      vadSpeechRatio: 0.1,
    },
  ]);
  assert.match(srt, /00:00:00,500 --> 00:00:02,500/);
  assert.match(srt, /\[keyboard typing · 81%\]/);

  const json = JSON.parse(
    formatSoundLabJson({
      sourceTitle: "Desk Voice + Keystrokes",
      presetId: "desk-keystrokes",
      durationSec: 8.0,
      tags: DEFAULT_CLAP_TAGS,
      timelineEvents: rows,
    }),
  );
  assert.equal(json.pipeline.stage1.upstreamModel, STAGE1_UPSTREAM);
  assert.equal(json.pipeline.stage2.upstreamModel, STAGE2_UPSTREAM);
  assert.equal(json.pipeline.stage3.upstreamModel, STAGE3_UPSTREAM);
  assert.equal("model" in json.pipeline.stage1, false);
  assert.equal("model" in json.pipeline.stage2, false);
  assert.equal("model" in json.pipeline.stage3, false);
});

// ── 3. StageWorkerClient, createMicGuard, clearInputError, WebMCP ───────────

test("StageWorkerClient enforces coalesced load, FIFO, inference progress isolation, and terminate-safe dispose", async () => {
  const spawned = [];
  const client = new StageWorkerClient({
    label: "Stage1GTCRN",
    workerUrl: "https://example.invalid/worker.js",
    supportsDispose: false,
    isInferenceProgress: (p) => p?.status === "enhance",
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const dlEvents = [];
  const infEvents = [];
  client.onInferenceProgress = (p) => infEvents.push(p);

  const l1 = client.load((p) => dlEvents.push(p));
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "load").length, 1);

  spawned[0].emit({ type: "progress", p: { status: "progress", progress: 50 } });
  spawned[0].emit({ type: "progress", p: { status: "enhance", progress: 30 } });
  assert.equal(dlEvents.length, 1);
  assert.equal(infEvents.length, 1);

  spawned[0].emit({ type: "ready", device: "wasm" });
  await Promise.all([l1, l2]);

  const p1 = client.request("run", { noisy: new Float32Array([0.1]) });
  const p2 = client.request("run", { noisy: new Float32Array([0.2]) });
  const sent1 = spawned[0].posted.filter((x) => x.msg.type === "run");
  assert.equal(sent1.length, 1);

  spawned[0].emit({ type: "result", id: sent1[0].msg.id, enhanced: new Float32Array([0.1]) });
  await p1;
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "run").length, 2);

  client.dispose("Released by user");
  await assert.rejects(p2, (err) => isDisposedError(err));
  assert.equal(spawned[0].terminated, true);
  assert.equal(spawned[0].posted.some((x) => x.msg.type === "dispose"), false);
});

test("createMicGuard handles startGen race abort, track cleanup, and clearInputError resets cleanly", async () => {
  const stoppedTracks = [];
  let resolveGum;
  const fakeStream = {
    getTracks: () => [{ stop: () => stoppedTracks.push("stopped") }],
  };
  class FakeRecorder {
    constructor() {
      this.mimeType = "audio/webm";
      this._listeners = {};
    }
    addEventListener(type, fn) {
      this._listeners[type] = fn;
    }
    start() {}
    stop() {
      this._listeners.stop?.();
    }
  }

  const guard = createMicGuard({
    getUserMedia: () =>
      new Promise((res) => {
        resolveGum = res;
      }),
    MediaRecorderCtor: FakeRecorder,
  });

  const startPromise = guard.start({});
  assert.equal(guard.starting, true);
  guard.abort();
  resolveGum(fakeStream);
  const res = await startPromise;
  assert.equal(res.aborted, true);
  assert.equal(stoppedTracks.length, 1);
  assert.equal(guard.active, false);

  // Verify an aborted recorder's late async stop event does NOT clear a newer active recording generation
  let rec1Ref = null;
  let gumCall = 0;
  class ManualRecorder extends FakeRecorder {
    constructor() {
      super();
      if (gumCall === 1) rec1Ref = this;
    }
  }
  const guard2 = createMicGuard({
    getUserMedia: () => {
      gumCall += 1;
      return Promise.resolve({ getTracks: () => [{ stop: () => {} }] });
    },
    MediaRecorderCtor: ManualRecorder,
  });
  await guard2.start({});
  guard2.abort();
  await guard2.start({});
  assert.equal(guard2.recording, true);
  rec1Ref._listeners.stop?.(); // stale stop from aborted generation
  assert.equal(guard2.recording, true, "stale stop must not clobber newer recording generation");
  guard2.abort();

  const errState = { hasInputError: true, inputErrorMsg: "Bad WAV", readingFile: true };
  clearInputError(errState);
  assert.equal(errState.hasInputError, false);
  assert.equal(errState.inputErrorMsg, null);
  assert.equal(errState.readingFile, false);

  const geom = computeTimelineGeometry(680, 312);
  assert.ok(geom.plotW > 500 && geom.specH > 80);
});

test("registerSoundLabWebMcpTools uses 2-arg registerTool({ signal }) and cleans up on abort", () => {
  const unregistered = [];
  const fakeMc = {
    registerTool(def, opts) {
      assert.ok(opts && opts.signal, "must pass { signal } as 2nd argument");
      assert.ok(def.name.startsWith("sound_lab_"));
    },
    unregisterTool(name) {
      unregistered.push(name);
    },
  };
  const res = registerSoundLabWebMcpTools(
    {
      getSnapshot: () => ({ ok: true }),
      selectPreset: async () => ({ ok: true }),
      setTags: () => ({ ok: true }),
      analyzeSelection: async () => ({ ok: true }),
      buildExport: () => ({ filename: "a.csv", content: "" }),
    },
    { doc: { modelContext: fakeMc }, nav: {} },
  );
  assert.equal(res.registered.length, 5);
  res.cleanup();
  assert.equal(res.controller.signal.aborted, true);
  assert.equal(unregistered.length, 5);
});

// ── 4. Static, NON_LITERAL_STAGE_PATTERNS, Design System & Thumbnail Contracts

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

function stripCommentsAndStringsForStageScan(src) {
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
          continue;
        }
        out += src[i] === "\n" ? "\n" : " ";
        i++;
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

function functionRange(src, name) {
  const lines = src.split("\n");
  const start = lines.findIndex((l) =>
    new RegExp(`^export (?:async )?(?:function|class) ${name}\\b`).test(l)
  );
  assert.ok(start >= 0, `${name} not found`);
  let end = start;
  while (end < lines.length && lines[end] !== "}") end++;
  return [start + 1, end + 1];
}

function webpSize(buf) {
  assert.equal(buf.subarray(0, 4).toString(), "RIFF");
  assert.equal(buf.subarray(8, 12).toString(), "WEBP");
  const kind = buf.subarray(12, 16).toString();
  if (kind === "VP8X") return [1 + buf.readUIntLE(24, 3), 1 + buf.readUIntLE(27, 3)];
  if (kind === "VP8 ") return [buf.readUInt16LE(26) & 0x3fff, buf.readUInt16LE(28) & 0x3fff];
  if (kind === "VP8L") {
    const b = buf.readUInt32LE(21);
    return [1 + (b & 0x3fff), 1 + ((b >> 14) & 0x3fff)];
  }
  throw new Error(`unknown webp chunk ${kind}`);
}

test("sound-lab satisfies app-shell, NON_LITERAL_STAGE_PATTERNS, design tokens, show-code, manifest, and thumbnail", () => {
  const files = [
    "index.html",
    "styles.css",
    "app.js",
    "sound-core.mjs",
    "manifest.webmanifest",
    "icon.svg",
  ].map((f) => [f, readFileSync(join(DIR, f), "utf8")]);

  for (const [name, src] of files) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex colours`);
    assert.doesNotMatch(
      src,
      /\.innerHTML\b|outerHTML\s*=|insertAdjacentHTML/,
      `${name} must not use innerHTML`,
    );
    assert.doesNotMatch(src, /--ok\b|--err\b/, `${name} must use --good/--bad tokens`);
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@/,
      `${name} must not pin transformers CDN`,
    );
    assert.doesNotMatch(src, /onnxruntime-web@/, `${name} must not pin ORT CDN`);

    if (name.endsWith(".js") || name.endsWith(".mjs")) {
      const scan = stripCommentsAndStringsForStageScan(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const hit = re.exec(scan);
        assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${name}: ${hit?.[0]}`);
      }
    }
  }

  const html = files.find(([n]) => n === "index.html")[1];
  for (const m of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
    const scan = stripCommentsAndStringsForStageScan(m[1]);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const hit = re.exec(scan);
      assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in inline script: ${hit?.[0]}`);
    }
  }

  assert.match(html, /<body class="app-shell">/);
  assert.match(html, /<header class="studio-bar" data-studio-bar>/);
  assert.match(html, /<nav class="studio-brand crumbs" aria-label="Breadcrumb">/);
  assert.match(html, /<main id="content" tabindex="-1">/);
  assert.match(html, /<div data-model-pack><\/div>/);
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf("sl-stage-cards"),
    "Pack Bar must sit above .sl-stage-cards",
  );
  assert.match(html, /<link rel="manifest" href="manifest\.webmanifest" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/sound-lab\/" \/>/,
  );
  assert.match(html, /https:\/\/foley\.webai\.show/);
  assert.match(html, /<footer class="byline">[\s\S]*<a href="\.\.\/\.\.\/">Web AI Showcase<\/a>/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(html, /accept="audio\/\*,\.wav,\.mp3,\.ogg,\.webm,\.flac"/);
  assert.match(html, /<audio[\s\S]*controls[\s\S]*muted/);

  const blocks = [
    ...html.matchAll(/<details\s+class="show-code"([\s\S]*?)>\s*<summary>([\s\S]*?)<\/summary>/g),
  ];
  assert.ok(blocks.length >= 6);
  const summaries = new Set();
  for (const [, attrs, summary] of blocks) {
    assert.match(summary, /^Show the code — /);
    assert.ok(!summaries.has(summary));
    summaries.add(summary);
    const src = /data-src="\.\/([^"]+)"/.exec(attrs)[1];
    const [a, b] = /data-lines="(\d+)-(\d+)"/.exec(attrs).slice(1).map(Number);
    const fnName = /— (\w+)(\(\))?"/.exec(/data-label="([^"]+)"/.exec(attrs)[0])[1];
    const file = readFileSync(join(DIR, src), "utf8");
    assert.deepEqual([a, b], functionRange(file, fnName), `${src} ${fnName} data-lines`);
  }

  const js = files.find(([n]) => n === "app.js")[1];
  assert.equal((js.match(/group: false/g) || []).length, 3);
  assert.match(js, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s3ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /getSnapshot\?\.\(\)/);
  assert.match(js, /snap\.state !== "released"/);
  assert.match(js, /window\.addEventListener\(\s*"paste"/);
  assert.match(js, /clipboardData/);
  assert.match(js, /clearInputError/);
  assert.match(js, /createMicGuard/);

  // Verify NON_LITERAL_STAGE_PATTERNS did not fire AND stage modelIds use STAGE*_REPO constants safely
  assert.equal(STAGE1_REPO, "bitsydarel/gtcrn-onnx");
  assert.equal(STAGE2_REPO, "onnx-community/silero-vad");
  assert.equal(STAGE3_REPO, "Xenova/clap-htsat-unfused");
  assert.equal(STAGE1_SIZE_MB, 1);
  assert.equal(STAGE2_SIZE_MB, 2);
  assert.equal(STAGE3_SIZE_MB, 160);
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage1)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage2)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage3)));

  const css = files.find(([n]) => n === "styles.css")[1];
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /@container studio/);
  assert.match(css, /audio,\s*audio\[controls\]/);
  assert.doesNotMatch(css, /999px/, "styles.css must avoid 999px pill clutter");
  assert.match(js, /TOTAL_PACK_SIZE_MB/, "app.js must import/use TOTAL_PACK_SIZE_MB");
  assert.match(
    js,
    /triggerPrimaryAction/,
    "app.js must wire triggerPrimaryAction for fresh-visit CTA",
  );

  const manifest = JSON.parse(read("showcases/sound-lab/manifest.webmanifest"));
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.equal(manifest.icons?.[0]?.src, "icon.svg");
  assert.ok(manifest.file_handlers?.[0]?.accept?.["audio/*"]?.includes(".wav"));
  assert.ok(manifest.file_handlers?.[0]?.accept?.["audio/*"]?.includes(".flac"));

  const thumbPath = join(ROOT, "showcases/thumbs/sound-lab.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/sound-lab.webp missing");
  const [w, h] = webpSize(readFileSync(thumbPath));
  assert.equal(Math.round((w / h) * 100), 150, `Expected 3:2 thumbnail, got ${w}x${h}`);
  assert.ok(statSync(thumbPath).size < 150 * 1024, "Thumbnail must be < 150 KB");
});
