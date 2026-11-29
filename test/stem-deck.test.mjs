// Unit, DSP, SMF Type-0 MIDI, OWASP CSV, StageWorkerClient, createMicGuard, WebMCP,
// conformance, and static/design-system contract tests for /showcases/stem-deck/ (Stem Deck).

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  applyPresetToMixer,
  BASIC_PITCH_MODEL_ID,
  BASIC_PITCH_SIZE_MB,
  CC_BY_SONG,
  computeEffectiveStemGain,
  computeStemAnalytics,
  computeWaveformEnvelope,
  createDefaultMixerState,
  DECK_SAMPLES,
  DEMUCS_MODEL_ID,
  DEMUCS_SEG,
  DEMUCS_SIZE_MB,
  DEMUCS_SR,
  encodeSmfType0Midi,
  encodeWav16BitStereo,
  escapeCsvCell,
  estimateKey,
  estimateTempo,
  EXPORT_CSV_COLUMNS,
  formatNotesCsv,
  formatStemDeckJson,
  gainToDbText,
  measureStereo,
  MIXER_PRESETS,
  panToAriaText,
  peakNormalizeMono,
  pickMidiNotes,
  quantizeNotes,
  renderMixedStereo,
  resampleStereoToMono22k,
  STEM_NAMES,
  synthesizeGrooveMultitrack,
  TOTAL_PACK_SIZE_MB,
} from "../showcases/stem-deck/deck-core.mjs";
import {
  clearInputError,
  computeDeckGeometry,
  computePianoRollGeometry,
  createMicGuard,
  isDisposedError,
  registerStemDeckWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
} from "../showcases/stem-deck/app.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/stem-deck");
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
      posted.push({ msg, transfer: transfer || [] });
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

// ── 1. Synthetic Groove, Stem Analytics, Mixer Presets, WAV & Resampling ────

test("synthetic groove multitrack, stem analytics, mixer presets, WAV, and resampling work cleanly", () => {
  assert.equal(STEM_NAMES.length, 4);
  assert.equal(DECK_SAMPLES.length, 3);
  assert.equal(MIXER_PRESETS.length, 5);
  assert.equal(TOTAL_PACK_SIZE_MB, 303.3);
  assert.ok(existsSync(join(DIR, CC_BY_SONG.url)), "bundled CC-BY song must exist");

  const synth = synthesizeGrooveMultitrack(DEMUCS_SEG, DEMUCS_SR);
  assert.equal(synth.len, DEMUCS_SEG);
  assert.equal(synth.refStems.length, 4);
  assert.ok(measureStereo(synth.ch0, synth.ch1).rms > 0.05);

  const analytics = computeStemAnalytics(synth.refStems, synth.ch0, synth.ch1, synth.len);
  assert.ok(
    analytics.correlation > 0.999,
    `expected near-1 correlation, got ${analytics.correlation}`,
  );
  const shareSum = STEM_NAMES.reduce((acc, n) => acc + analytics.perStem[n].sharePct, 0);
  assert.ok(Math.abs(shareSum - 100) < 0.5);

  const env = computeWaveformEnvelope(synth.ch0, synth.ch1, 120);
  assert.equal(env.bins, 120);
  assert.ok(env.max[10] >= env.min[10]);

  const mixer = createDefaultMixerState();
  applyPresetToMixer(mixer, "karaoke");
  assert.equal(computeEffectiveStemGain(mixer, "vocals"), 0);
  assert.ok(computeEffectiveStemGain(mixer, "drums") > 0.9);

  applyPresetToMixer(mixer, "acapella");
  assert.ok(computeEffectiveStemGain(mixer, "vocals") > 1.0);
  assert.equal(computeEffectiveStemGain(mixer, "drums"), 0);
  assert.equal(computeEffectiveStemGain(mixer, "bass"), 0);

  const mixed = renderMixedStereo(synth.refStems, mixer, 44100);
  assert.equal(mixed.l.length, 44100);
  assert.ok(measureStereo(mixed.l, mixed.r).rms > 0.01);

  const wav = encodeWav16BitStereo(mixed.l, mixed.r, DEMUCS_SR);
  assert.equal(wav.byteLength, 44 + 44100 * 4);
  assert.equal(String.fromCharCode(...wav.subarray(0, 4)), "RIFF");
  assert.equal(String.fromCharCode(...wav.subarray(8, 12)), "WAVE");

  const mono22k = resampleStereoToMono22k(synth.ch0, synth.ch1, 44100, 22050);
  assert.equal(mono22k.length, Math.round(DEMUCS_SEG / 2));
  const normed = peakNormalizeMono(new Float32Array([0, 0.22, -0.11]), 0.88);
  assert.ok(Math.abs(normed[1] - 0.88) < 1e-4);

  assert.equal(gainToDbText(0), "-∞ dB (0%)");
  assert.equal(gainToDbText(1), "0.0 dB (100%)");
  assert.equal(panToAriaText(0), "Center");
  assert.equal(panToAriaText(-0.5), "50% Left");
  assert.equal(panToAriaText(0.75), "75% Right");
});

// ── 2. Basic Pitch Note Decoding, Key/BPM, SMF Type-0 .mid & OWASP CSV ──────

test("Basic Pitch note picking, key/tempo estimation, SMF Type-0 .mid, OWASP CSV, and JSON work", () => {
  const frames = 172;
  const keys = 88;
  const midiLow = 21;
  const frameSec = 43844 / 22050 / frames;
  const note = new Float32Array(frames * keys);
  const onset = new Float32Array(frames * keys);

  // Inject C4 (MIDI 60 -> k=39), E4 (64 -> k=43), G4 (67 -> k=46)
  for (const [k, f0, f1] of [[39, 10, 40], [43, 50, 80], [46, 90, 120]]) {
    onset[f0 * keys + k] = 0.85;
    for (let f = f0; f <= f1; f++) {
      note[f * keys + k] = 0.78;
    }
  }

  const picked = pickMidiNotes(
    { note, onset, frames, keys, midiLow, frameSec },
    { noteThresh: 0.3, onsetThresh: 0.45, minFrames: 3 },
  );
  assert.equal(picked.length, 3);
  assert.deepEqual(picked.map((n) => n.name), ["C4", "E4", "G4"]);

  const key = estimateKey(picked);
  assert.match(key.label, /C major|A minor|E minor/);
  const tempo = estimateTempo(picked, 116);
  assert.ok(tempo.bpm >= 60 && tempo.bpm <= 180);

  const quant = quantizeNotes(picked, { bpm: 120, grid: "1/8" });
  assert.equal(quant.length, 3);

  const smf = encodeSmfType0Midi(quant, { bpm: 120, trackName: "Vocals" });
  assert.equal(String.fromCharCode(...smf.bytes.subarray(0, 4)), "MThd");
  assert.equal(String.fromCharCode(...smf.bytes.subarray(14, 18)), "MTrk");
  assert.equal(smf.noteCount, 3);

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("  +SUM(A1)"), "'  +SUM(A1)");
  assert.equal(escapeCsvCell("\t-1"), "'\t-1");
  assert.equal(escapeCsvCell("\n@evil"), '"\'\n@evil"');

  const emptyCsv = formatNotesCsv([]);
  assert.equal(emptyCsv, `${EXPORT_CSV_COLUMNS.join(",")}\r\n`);
  const csv = formatNotesCsv([{ midi: 60, name: "=C4", startSec: 0.1, durSec: 0.4, conf: 0.9 }]);
  assert.match(csv, /'=C4/);

  const json = JSON.parse(
    formatStemDeckJson({
      sourceTitle: "The CC BY Song",
      sampleId: "ccby-chorus",
      offsetSec: 15.5,
      durationSec: 7.8,
      mixerState: createDefaultMixerState(),
      analytics: null,
      transcribedStem: "vocals",
      midiNotes: quant,
      keyEstimate: key,
      tempoEstimate: tempo,
      timings: { stage1Ms: 5000, stage2Ms: 250 },
    }),
  );
  assert.equal(json.pipeline.stage1.upstreamModel, DEMUCS_MODEL_ID);
  assert.equal(json.pipeline.stage2.upstreamModel, BASIC_PITCH_MODEL_ID);
  assert.equal(json.pipeline.upstreamModel, "MrCitron/demucs-v4-onnx + spotify/basic-pitch");
});

// ── 3. StageWorkerClient, createMicGuard, clearInputError, WebMCP ───────────

test("StageWorkerClient enforces coalesced load, FIFO queue, and dispose protocol", async () => {
  const spawned = [];
  const client = new StageWorkerClient({
    label: "Stage 1 Demucs",
    workerUrl: "https://example.invalid/worker.js",
    resultTypes: ["result"],
    supportsDispose: true,
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const dl = [];
  const l1 = client.load((p) => dl.push(p));
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  spawned[0].emit({ type: "progress", p: { status: "progress", progress: 42 } });
  assert.equal(dl.length, 1);

  spawned[0].emit({ type: "ready", device: "wasm" });
  await Promise.all([l1, l2]);

  const p1 = client.request("separate", { len: 10 });
  const p2 = client.request("separate", { len: 20 });
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "separate").length, 1);

  const id1 = spawned[0].posted.find((x) => x.msg.type === "separate").msg.id;
  spawned[0].emit({ type: "result", id: id1, stems: [] });
  await p1;
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "separate").length, 2);

  client.dispose("Released");
  await assert.rejects(p2, (err) => isDisposedError(err));
  assert.equal(spawned[0].terminated, true);
  assert.equal(spawned[0].posted.some((x) => x.msg.type === "dispose"), true);
});

test("createMicGuard handles startGen race abort, stale stop isolation, and clearInputError", async () => {
  const stoppedTracks = [];
  let resolveGum;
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
  resolveGum({ getTracks: () => [{ stop: () => stoppedTracks.push("stopped") }] });
  const res = await startPromise;
  assert.equal(res.aborted, true);
  assert.equal(stoppedTracks.length, 1);

  const errState = { hasInputError: true, inputErrorMsg: "Bad file", readingFile: true };
  clearInputError(errState);
  assert.equal(errState.hasInputError, false);
  assert.equal(errState.inputErrorMsg, null);
  assert.equal(errState.readingFile, false);

  const deckGeom = computeDeckGeometry(680, 320);
  assert.equal(deckGeom.lanes.length, 4);
  const rollGeom = computePianoRollGeometry(620, 220);
  assert.ok(rollGeom.plotW > 500 && rollGeom.plotH > 150);
});

test("registerStemDeckWebMcpTools uses 2-arg registerTool({ signal }) and cleans up on abort", () => {
  const unregistered = [];
  const fakeMc = {
    registerTool(def, opts) {
      assert.ok(opts && opts.signal);
      assert.ok(def.name.startsWith("stem_deck_"));
    },
    unregisterTool(name) {
      unregistered.push(name);
    },
  };
  const res = registerStemDeckWebMcpTools(
    {
      getSnapshot: () => ({ ok: true }),
      applyPreset: () => ({ ok: true }),
      setStemChannel: () => ({ ok: true }),
      transcribeStem: async () => ({ ok: true }),
      buildExport: () => ({ filename: "a.csv", content: "" }),
    },
    { doc: { modelContext: fakeMc }, nav: {} },
  );
  assert.equal(res.registered.length, 5);
  res.cleanup();
  assert.equal(res.controller.signal.aborted, true);
  assert.equal(unregistered.length, 5);
});

// ── 4. Static, Design System, Conformance & Thumbnail Contracts ──────────────

test("stem-deck satisfies app-shell, zero hex/innerHTML/pins, reused workers, show-code, conformance, and 1080x720 thumbnail", () => {
  const dirEntries = readdirSync(DIR);
  assert.ok(!dirEntries.includes("worker.js"), "must reuse existing workers");
  for (const f of dirEntries) {
    assert.doesNotMatch(
      f,
      /\.(wav|mp3|ogg|m4a|webm|flac|opus)$/i,
      `must NOT bundle extra audio file inside showcases/stem-deck/: ${f}`,
    );
  }

  const files = [
    "index.html",
    "styles.css",
    "app.js",
    "deck-core.mjs",
    "manifest.webmanifest",
    "icon.svg",
  ].map((f) => [f, readFileSync(join(DIR, f), "utf8")]);

  for (const [name, src] of files) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex`);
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
  assert.match(html, /<main id="content" tabindex="-1">/);
  assert.match(html, /<div data-model-pack><\/div>/);
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf("sd-stage-cards"),
    "Pack Bar must sit above .sd-stage-cards",
  );
  assert.match(html, /<link rel="manifest" href="manifest\.webmanifest" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/stem-deck\/" \/>/,
  );
  assert.match(html, /https:\/\/stems\.webai\.show\//);
  assert.match(html, /loveshadow/);
  assert.match(html, /Victor Stone/);
  assert.match(html, /CC BY 3\.0/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.doesNotMatch(html, /type="file"[^>]*\bhidden\b/);

  const blocks = [
    ...html.matchAll(/<details\s+class="show-code"([\s\S]*?)>\s*<summary>([\s\S]*?)<\/summary>/g),
  ];
  assert.ok(blocks.length >= 6);
  for (const [, attrs, summary] of blocks) {
    assert.match(summary, /^Show the code — /);
    const src = /data-src="\.\/([^"]+)"/.exec(attrs)[1];
    const [a, b] = /data-lines="(\d+)-(\d+)"/.exec(attrs).slice(1).map(Number);
    const fnName = /— (\w+)(\(\))?"/.exec(/data-label="([^"]+)"/.exec(attrs)[0])[1];
    const file = readFileSync(join(DIR, src), "utf8");
    assert.deepEqual([a, b], functionRange(file, fnName), `${src} ${fnName} data-lines`);
  }

  const js = files.find(([n]) => n === "app.js")[1];
  assert.match(js, /modelId:\s*"MrCitron\/demucs-v4-onnx"/);
  assert.match(js, /modelId:\s*"spotify\/basic-pitch"/);
  assert.match(js, /\.\.\/\.\.\/models\/music-source-separation\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/basic-pitch-transcription\/worker\.js/);
  assert.equal((js.match(/group: false/g) || []).length, 2);
  assert.match(js, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /getSnapshot\?\.\(\)/);
  assert.match(js, /clearInputError/);
  assert.match(js, /createMicGuard/);
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage1)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage2)));
  assert.equal(DEMUCS_SIZE_MB, 303);
  assert.equal(BASIC_PITCH_SIZE_MB, 0.3);

  const css = files.find(([n]) => n === "styles.css")[1];
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /@container studio/);
  assert.match(css, /audio,\s*audio\[controls\]/);

  const manifest = JSON.parse(read("showcases/stem-deck/manifest.webmanifest"));
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.equal(manifest.icons?.[0]?.src, "icon.svg");
  assert.ok(manifest.file_handlers?.[0]?.accept?.["audio/*"]?.includes(".mp3"));

  const suite = JSON.parse(read("showcases/stem-deck/conformance.json"));
  assert.deepEqual(validateSuite(suite), []);

  const critique = JSON.parse(read("showcases/stem-deck/_questions.json"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(critique.guidanceConsulted.length >= 3);

  const thumbPath = join(ROOT, "showcases/thumbs/stem-deck.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/stem-deck.webp missing");
  const [w, h] = webpSize(readFileSync(thumbPath));
  assert.equal(w, 1080, `Expected 1080px width, got ${w}`);
  assert.equal(h, 720, `Expected 720px height, got ${h}`);
  assert.ok(statSync(thumbPath).size < 150 * 1024, "Thumbnail must be < 150 KB");
});
