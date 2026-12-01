// Comprehensive browser-free unit & structural contract tests for
// /showcases/voice-director/ (Signature Showcase #36: Voice Director — dub.webai.show).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  buildDirectorSessionJson,
  buildSrtFromTimeline,
  CHATTERBOX_MODEL_ID,
  CHATTERBOX_SIZE_MB,
  computeAudioStats,
  computeWaveformPeaks,
  CPU_PACK_SIZE_MB,
  deriveCleanSpeechWindow,
  encodeWavPcm16,
  extractParalinguisticTags,
  fallbackWordToMisaki,
  formatSrtTimestamp,
  formatTimecode,
  FULL_PACK_SIZE_MB,
  getPicoVoice,
  getReferenceClip,
  getScenePreset,
  insertTagAtCursor,
  ipaToPicoTokenIds,
  normalizeEnglishForPico,
  PARALINGUISTIC_TAGS,
  parseNpy,
  PICO_MODEL_ID,
  PICO_SIZE_MB,
  PICO_VOICES,
  REFERENCE_CLIPS,
  resampleLinear,
  SAMPLE_RATE,
  sanitizeReportText,
  SCENE_PRESETS,
  selectStyleVector,
  splitTextForPico,
  stitchCueTakes,
  stripParalinguisticTags,
  textToMisakiIpa,
  trimAudioWindow,
  trimWaveformTail,
  VAD_MODEL_ID,
  VAD_SIZE_MB,
} from "../showcases/voice-director/director-core.mjs";
import {
  isDisposedError,
  registerVoiceDirectorWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/voice-director/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/voice-director");
const read = (rel) => readFileSync(join(ROOT, rel), "utf8");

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
    emit(data) {
      for (const fn of [...(listeners.get("message") || [])]) fn({ data });
    },
  };
}

// ── 1. Grounded Model Budgets, Ledgered Audio References & Presets ──────────

test("grounded model IDs, budgets, existing ledgered audio references (zero new audio), voices, and presets", () => {
  assert.equal(CHATTERBOX_MODEL_ID, "ResembleAI/chatterbox-turbo-ONNX");
  assert.equal(PICO_MODEL_ID, "KittenML/kitten-tts-2-pico");
  assert.equal(VAD_MODEL_ID, "onnx-community/silero-vad");

  assert.equal(CPU_PACK_SIZE_MB, Number((PICO_SIZE_MB + VAD_SIZE_MB).toFixed(1)));
  assert.equal(FULL_PACK_SIZE_MB, Number((CHATTERBOX_SIZE_MB + PICO_SIZE_MB + VAD_SIZE_MB).toFixed(1)));
  assert.equal(CPU_PACK_SIZE_MB, 15.7);
  assert.equal(FULL_PACK_SIZE_MB, 577.5);

  // Reference clips strictly reuse existing ledgered audio assets under ../../models/
  assert.equal(REFERENCE_CLIPS.length, 2);
  for (const clip of REFERENCE_CLIPS) {
    assert.ok(clip.src.startsWith("../../models/"), `must reuse existing model wav: ${clip.src}`);
    assert.ok(existsSync(resolve(DIR, clip.src)), `missing ledgered audio: ${clip.src}`);
  }
  assert.equal(getReferenceClip("unknown").id, REFERENCE_CLIPS[0].id);

  assert.equal(PICO_VOICES.length, 4);
  assert.equal(getPicoVoice("OTIS").key, "otis");
  assert.equal(getPicoVoice("missing").key, "eleanor");

  assert.ok(PARALINGUISTIC_TAGS.length >= 8);
  assert.equal(SCENE_PRESETS.length, 3);
  assert.equal(getScenePreset("unknown").id, "harbor-noir");
  for (const s of SCENE_PRESETS) {
    assert.equal(s.cues.length, 3);
  }
});

// ── 2. Paralinguistic Tag Helpers & Kitten TTS 2 Pico Misaki G2P / NPY ─────

test("paralinguistic tag extraction/stripping/insertion, Misaki G2P tokenization, and NPY/style parsing", () => {
  const sample = "Lights up on the harbor. [sigh] Wait, [chuckle] check the bell!";
  assert.deepEqual(extractParalinguisticTags(sample), ["[sigh]", "[chuckle]"]);
  assert.equal(stripParalinguisticTags(sample), "Lights up on the harbor. Wait, check the bell!");

  const inserted = insertTagAtCursor("Hello world.", "[laugh]", 5, 5);
  assert.equal(inserted.text, "Hello [laugh] world.");
  assert.equal(inserted.cursor, 13);

  const norm = normalizeEnglishForPico("Dr. Vance logged 24.5 knots [sigh] at St. Jude.");
  assert.equal(norm, "Doctor Vance logged twenty four point five knots at Saint Jude.");

  const chunks = splitTextForPico("First beat. Second beat without period");
  assert.deepEqual(chunks, ["First beat.", "Second beat without period."]);

  const dict = { lights: "lˈIts", up: "ˈʌp", dawn: "dˈɔn", harbor: "hˈɑɹbəɹ" };
  const g2p = textToMisakiIpa("Lights up harbor, dawn!", dict);
  assert.equal(g2p.ipa, "lˈIts ˈʌp hˈɑɹbəɹ, dˈɔn!");
  assert.deepEqual(g2p.oov, []);

  assert.ok(fallbackWordToMisaki("breakwater").length > 4);

  const vocab = { l: 54, "ˈ": 156, I: 25, t: 62, s: 61, " ": 16, ".": 4 };
  const tok = ipaToPicoTokenIds("lˈIts.", vocab);
  assert.deepEqual(tok.ids, [0, 54, 156, 25, 62, 61, 4, 0]);
  assert.equal(tok.tensorData.length, 8);
  assert.equal(tok.tensorData[0], 0n);

  // Build a minimal v1.0 NPY buffer with shape (2, 4) float32
  const header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 4), }";
  const headerBytes = new TextEncoder().encode(header);
  const buf = new Uint8Array(10 + headerBytes.length + 8 * 4);
  buf.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0]);
  new DataView(buf.buffer).setUint16(8, headerBytes.length, true);
  buf.set(headerBytes, 10);
  const f32 = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]);
  buf.set(new Uint8Array(f32.buffer), 10 + headerBytes.length);

  const parsed = parseNpy(buf);
  assert.deepEqual(parsed.shape, [2, 4]);
  const sel = selectStyleVector(parsed, 1);
  assert.deepEqual([...sel.style], [5, 6, 7, 8]);
});

// ── 3. Audio DSP, VAD Speech Window, Stitching, WAV, SRT & OWASP JSON ───────

test("resampling, VAD clean window derivation, timeline stitching, 24 kHz WAV, SRT & OWASP session JSON", () => {
  const sig = new Float32Array(24000);
  for (let i = 0; i < sig.length; i++) sig[i] = Math.sin((i / 24000) * Math.PI * 200) * 0.5;
  const down = resampleLinear(sig, 24000, 16000);
  assert.equal(down.length, 16000);

  const trimmed = trimAudioWindow(sig, 24000, 0.2, 0.7);
  assert.ok(trimmed.length >= 11990 && trimmed.length <= 12010);

  const win = deriveCleanSpeechWindow([{ start: 0.25, end: 4.65 }], 4.91, 8.0);
  assert.equal(win.startSec, 0.25);
  assert.equal(win.endSec, 4.65);

  const stats = computeAudioStats(sig);
  assert.equal(stats.nan, 0);
  assert.equal(stats.finite, true);
  assert.ok(stats.rms > 0.2 && stats.peak <= 0.5001);

  const badStats = computeAudioStats(new Float32Array([0.1, Number.NaN, -0.2]));
  assert.equal(badStats.nan, 1);
  assert.equal(badStats.finite, false);

  assert.equal(computeWaveformPeaks(sig, 32).length, 32);
  assert.equal(trimWaveformTail(new Float32Array(10000), 3600).length, 6400);

  const stitched = stitchCueTakes(
    [
      { cueId: "cue-1", speaker: "NARRATOR", text: "Line one [sigh] here.", mode: "cloned", pcm: new Float32Array(SAMPLE_RATE) },
      { cueId: "cue-2", speaker: "DETECTIVE", text: "Line two.", mode: "draft", pcm: new Float32Array(SAMPLE_RATE / 2) },
    ],
    SAMPLE_RATE,
    0.5,
  );
  assert.equal(stitched.segments.length, 2);
  assert.equal(stitched.durationSec, 2.0);
  assert.equal(stitched.segments[0].startSec, 0);
  assert.equal(stitched.segments[0].endSec, 1.0);
  assert.equal(stitched.segments[1].startSec, 1.5);
  assert.equal(stitched.segments[1].endSec, 2.0);

  const wav = encodeWavPcm16(stitched.pcm, SAMPLE_RATE);
  assert.equal(wav.byteLength, 44 + stitched.pcm.length * 2);
  const dv = new DataView(wav);
  assert.equal(String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3)), "RIFF");
  assert.equal(String.fromCharCode(dv.getUint8(8), dv.getUint8(9), dv.getUint8(10), dv.getUint8(11)), "WAVE");
  assert.equal(dv.getUint32(24, true), SAMPLE_RATE);

  assert.equal(formatTimecode(65.4), "01:05.4");
  assert.equal(formatSrtTimestamp(65.432), "00:01:05,432");
  const srt = buildSrtFromTimeline(stitched.segments);
  assert.match(srt, /1\n00:00:00,000 --> 00:00:01,000\nNARRATOR: Line one here\./);
  assert.match(srt, /2\n00:00:01,500 --> 00:00:02,000\nDETECTIVE: Line two\./);

  assert.equal(sanitizeReportText('=CMD("calc")'), '\'=CMD("calc")');
  const session = JSON.parse(
    buildDirectorSessionJson({
      sceneTitle: "=InjectedScene",
      referenceLabel: "LibriSpeech Narrator",
      trimWindow: { startSec: 0.26, endSec: 4.67, speechRatio: 0.82 },
      cues: [{ id: "cue-1", speaker: "NARRATOR", text: "Test [sigh]", picoVoice: "eleanor", speed: 1, temperature: 0.72 }],
      timelineSegments: stitched.segments,
    }),
  );
  assert.equal(session.schema, "webai.voice-director-session.v1");
  assert.equal(session.scene, "'=InjectedScene");
  assert.equal(session.models.stage1VoiceCloning.id, CHATTERBOX_MODEL_ID);
});

// ── 4. StageWorkerClient FIFO Lifecycle & WebMCP Tool Registration ──────────

test("StageWorkerClient coalesces loads, serializes FIFO requests, disposes cleanly, and registers WebMCP tools", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "TestVoiceStage",
    workerUrl: WORKER_URLS.pico,
    workerFactory: () => fakeWorker,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1);
  fakeWorker.emit({ type: "ready", device: "wasm" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "wasm");
  assert.equal(r2.device, "wasm");

  const req1 = client.request({ type: "draft" });
  const req2 = client.request({ type: "draft" });
  assert.equal(fakeWorker.posted.length, 2);
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, durSec: 2.0 });
  assert.equal((await req1).durSec, 2.0);
  assert.equal(fakeWorker.posted.length, 3);

  const disp = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disp;
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  const tools = new Map();
  let aborted = false;
  const reg = registerVoiceDirectorWebMcpTools(
    {
      getState: () => ({ sceneId: "harbor-noir", cueCount: 3 }),
      updateCue: ({ cueId, text }) => ({ ok: true, cueId, text }),
      exportSrt: () => "1\n00:00:00,000 --> 00:00:02,000\nNARRATOR: Hello.\n",
    },
    {
      registerTool(def, { signal }) {
        tools.set(def.name, def);
        signal.addEventListener("abort", () => { aborted = true; });
      },
    },
  );
  assert.deepEqual(reg.registered, ["inspect_voice_director", "update_cue_line", "export_cue_sheet_srt"]);
  assert.equal((await tools.get("inspect_voice_director").execute()).sceneId, "harbor-noir");
  assert.equal((await tools.get("update_cue_line").execute({ cueId: "cue-1", text: "Hi" })).ok, true);
  assert.match(await tools.get("export_cue_sheet_srt").execute(), /NARRATOR: Hello/);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 5. Static Design-System, Pin Isolation, Show-Code, Thumb & Wiring Gates ─

test("showcases/voice-director static invariants: zero .innerHTML, zero hex, zero 999px/dashed, isolated 4.3.2 pin, vm.Script show-code, thumb & wiring", () => {
  const html = read("showcases/voice-director/index.html");
  const css = read("showcases/voice-director/styles.css");
  const appJs = read("showcases/voice-director/app.js");
  const coreJs = read("showcases/voice-director/director-core.mjs");
  const chatterJs = read("showcases/voice-director/worker-chatterbox.js");
  const picoJs = read("showcases/voice-director/worker-pico.js");
  const manifest = read("showcases/voice-director/manifest.webmanifest");
  const iconSvg = read("showcases/voice-director/icon.svg");

  // App-first ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/voice-director\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/dub\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\?\.\(\)/);

  // Local 4.3.2 pin is strictly isolated to worker-chatterbox.js
  assert.match(chatterJs, /const TRANSFORMERS_URL = "https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@4\.3\.2";/);
  assert.doesNotMatch(appJs, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/);
  assert.doesNotMatch(coreJs, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/);

  // No prose @version: tokens in UI/report files
  for (const [name, src] of [["index.html", html], ["app.js", appJs], ["director-core.mjs", coreJs]]) {
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+[:)]/, `${name} must not contain trailing punctuation after @version`);
  }

  // NON_LITERAL_STAGE_PATTERNS compliance
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [["app.js", appJs], ["director-core.mjs", coreJs], ["worker-chatterbox.js", chatterJs], ["worker-pico.js", picoJs]]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML anywhere
  for (const [name, src] of [["index.html", html], ["app.js", appJs], ["director-core.mjs", coreJs], ["worker-chatterbox.js", chatterJs], ["worker-pico.js", picoJs]]) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
  }

  // Zero raw hex literals anywhere in showcase source files
  for (const [name, src] of [["styles.css", css], ["index.html", html], ["manifest.webmanifest", manifest], ["icon.svg", iconSvg], ["app.js", appJs], ["director-core.mjs", coreJs], ["worker-chatterbox.js", chatterJs], ["worker-pico.js", picoJs]]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed borders, zero 999px pill soup, zero --ok/--err, mandatory [hidden] rule
  assert.doesNotMatch(css, /\bdashed\b/i);
  assert.doesNotMatch(css, /\b999px\b/);
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/);
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest & SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Voice Director");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["audio/wav"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel has exact vm.Script-balanced start/end bounds
  const panels = [
    ...html.matchAll(/<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(panels.length >= 5, `expected >= 5 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const allLines = readFileSync(abs, "utf8").split("\n");
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(start >= 1 && end >= start && end <= allLines.length, `out-of-range data-lines ${start}-${end} for ${src}`);
    const snippet = allLines.slice(start - 1, end).join("\n").replace(/^export\s+/gm, "");
    assert.doesNotThrow(() => new vm.Script(snippet), `show-code snippet ${src}:${start}-${end} must parse cleanly in vm.Script`);
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w27-voice-director-wiring.json
  const thumbPath = join(ROOT, "showcases/thumbs/voice-director.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/voice-director.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000);
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w27-voice-director-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w27-voice-director-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(self), geolocation=()");
  assert.equal(wiring.wranglerRoute.pattern, "dub.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/voice-director\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:voice-director");
  assert.equal(wiring.usesTransformers432, true);
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/voice-director/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");

  // Fail-closed blocked file must be deleted now that Branch A succeeded
  assert.equal(existsSync(join(ROOT, "reports/w27-voice-director-probe-blocked.json")), false);
});
