// Comprehensive browser-free unit & structural contract tests for
// /showcases/read-along/ (Signature Showcase #46: Read-Along & Karaoke TTS Studio — readalong.webai.show).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  alignKokoroDurationsToWords,
  alignPhononAcousticToWords,
  buildKaraokeVtt,
  buildTimestampsJson,
  clamp,
  COMBINED_WASM_PACK_MB,
  COMBINED_WEBGPU_PACK_MB,
  computeAudioStats,
  computeEnergyEnvelope,
  computeWaveformPeaks,
  DEFAULT_SENTENCE_GAP_SEC,
  encodeWavPcm16,
  estimateWordSyllables,
  findWordIndexAtTime,
  formatTimecode,
  formatVttTimestamp,
  getPassagePreset,
  getVoiceById,
  groupKokoroTokenDurations,
  KOKORO_TS_DTYPE,
  KOKORO_TS_LICENSE,
  KOKORO_TS_MODEL_ID,
  KOKORO_TS_SIZE_MB,
  KOKORO_VOICES,
  normalizePassageText,
  parseUploadedDocument,
  PASSAGE_PRESETS,
  PHONON_LICENSE,
  PHONON_MODEL_ID,
  PHONON_WASM_INT8_SIZE_MB,
  PHONON_WEBGPU_SIZE_MB,
  PHONON_VOICES,
  SAMPLE_RATE,
  sanitizeReportText,
  stitchAudioChunks,
  tokenizeDocument,
} from "../showcases/read-along/read-along-core.mjs";
import {
  isDisposedError,
  registerReadAlongWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/read-along/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/read-along");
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

// ── 1. Grounded Model IDs, Budgets, Voices & 4 Rich Presets ─────────────────

test("grounded model metadata, decimal MB budgets, curated voices, and 4 rich presets", () => {
  assert.equal(PHONON_MODEL_ID, "onnx-community/phonon-31m-en-ONNX");
  assert.equal(PHONON_LICENSE, "Apache-2.0");
  assert.equal(KOKORO_TS_MODEL_ID, "onnx-community/Kokoro-82M-v1.0-ONNX-timestamped");
  assert.equal(KOKORO_TS_LICENSE, "Apache-2.0");
  assert.equal(KOKORO_TS_DTYPE, "q8");

  assert.equal(COMBINED_WEBGPU_PACK_MB, Number((PHONON_WEBGPU_SIZE_MB + KOKORO_TS_SIZE_MB).toFixed(1)));
  assert.equal(COMBINED_WASM_PACK_MB, Number((PHONON_WASM_INT8_SIZE_MB + KOKORO_TS_SIZE_MB).toFixed(1)));
  assert.equal(PHONON_WEBGPU_SIZE_MB, 35.0);
  assert.equal(KOKORO_TS_SIZE_MB, 92.9);

  assert.ok(PHONON_VOICES.length >= 12);
  assert.ok(KOKORO_VOICES.length >= 8);
  assert.equal(getVoiceById("phonon", "LMDIYE0Oa377Qh6Z").name, "Easton");
  assert.equal(getVoiceById("phonon", "missing").id, PHONON_VOICES[0].id);
  assert.equal(getVoiceById("kokoro", "af_heart").name, "Heart");
  assert.equal(getVoiceById("kokoro", "missing").id, KOKORO_VOICES[0].id);

  assert.equal(PASSAGE_PRESETS.length, 4);
  const presetIds = PASSAGE_PRESETS.map((p) => p.id);
  assert.deepEqual(presetIds, ["technical-explainer", "micro-fiction", "legal-terms", "bionic-study"]);
  assert.equal(getPassagePreset("unknown").id, "technical-explainer");
  for (const p of PASSAGE_PRESETS) {
    const parsed = tokenizeDocument(p.text);
    assert.ok(parsed.paragraphs.length >= 2, `preset ${p.id} should have >= 2 paragraphs`);
    assert.ok(parsed.words.length >= 45, `preset ${p.id} should have >= 45 words`);
  }
});

// ── 2. Document Parsing, Exact Offset Tokenization & Syllable Estimator ─────

test("safe .txt/.md/.json document parsing and exact paragraph character offsets", () => {
  const md = "---\ntitle: Demo\n---\n# Heading One\n\nRead **local** [speech](https://example.com) in `Chrome`.\n\nSecond paragraph.";
  const parsedMd = parseUploadedDocument(md, "notes.md");
  assert.equal(parsedMd, "Heading One\n\nRead local speech in Chrome.\n\nSecond paragraph.");

  const parsedJson = parseUploadedDocument(JSON.stringify({ paragraphs: ["First line.", "Second line."] }), "doc.json");
  assert.equal(parsedJson, "First line.\n\nSecond line.");

  const doc = tokenizeDocument("Dr. Vance logged 3.14 seconds. Next line starts here!\n\nSecond paragraph has words.");
  assert.equal(doc.paragraphs.length, 2);
  assert.equal(doc.sentences.length, 3, "Dr. and 3.14 must not split sentences prematurely");
  assert.equal(doc.sentences[0].text, "Dr. Vance logged 3.14 seconds.");

  // Every word's charStart..charEnd must slice the exact word text from its paragraph's plain text node
  for (const w of doc.words) {
    const p = doc.paragraphs[w.paragraphIndex];
    assert.equal(p.text.slice(w.charStart, w.charEnd), w.text);
    assert.ok(w.bionicEnd >= w.bionicStart && w.bionicEnd <= w.charEnd);
  }

  assert.ok(estimateWordSyllables("synchronization") >= 4);
  assert.equal(estimateWordSyllables("cat"), 1);
  assert.equal(clamp(2.5, 0.75, 1.5), 1.5);
  assert.equal(normalizePassageText("  hello   world \r\n\r\n\r\n next "), "hello world\n\nnext");
});

// ── 3. Dual Alignment Engines (Phonon Acoustic Envelope + Kokoro Durations) ─

test("Phonon acoustic RMS envelope alignment & Kokoro native neural duration alignment", () => {
  // Synthetic 24 kHz waveform with 0.2s leading silence, 3 energy bursts separated by dips, 0.2s trailing silence
  const rate = SAMPLE_RATE;
  const pcm = new Float32Array(rate * 2);
  for (let i = Math.round(rate * 0.2); i < Math.round(rate * 1.8); i++) {
    const t = i / rate;
    // Envelope with dips around 0.7s and 1.25s
    const dip1 = Math.abs(t - 0.7) < 0.03 ? 0.05 : 1;
    const dip2 = Math.abs(t - 1.25) < 0.03 ? 0.05 : 1;
    pcm[i] = Math.sin(2 * Math.PI * 220 * t) * 0.35 * dip1 * dip2;
  }

  const env = computeEnergyEnvelope(pcm, rate, 10);
  assert.ok(env.frames.length >= 190 && env.peakRms > 0.2);

  const doc = tokenizeDocument("Local neural synthesis.");
  const alignedPhonon = alignPhononAcousticToWords(doc.words, pcm, rate, 1.0);
  assert.equal(alignedPhonon.length, 3);
  assert.ok(alignedPhonon[0].startSec >= 1.15 && alignedPhonon[0].startSec <= 1.25, "trims leading silence");
  assert.ok(alignedPhonon[2].endSec >= 1.75 + 1.0 && alignedPhonon[2].endSec <= 1.85 + 1.0, "trims trailing silence");
  for (let i = 0; i < alignedPhonon.length; i++) {
    assert.ok(alignedPhonon[i].endSec > alignedPhonon[i].startSec);
    assert.equal(alignedPhonon[i].alignmentSource, "phonon-acoustic-envelope");
    if (i > 0) assert.ok(alignedPhonon[i].startSec >= alignedPhonon[i - 1].endSec - 0.001);
  }

  // Kokoro native neural durations (1-to-1 exact mapping)
  const inputIds = [0, 54, 156, 16, 61, 58, 16, 62, 4, 0];
  const durations = [4, 6, 6, 2, 5, 5, 2, 8, 4, 2];
  const tokenLabels = ["$", "l", "o", " ", "s", "p", " ", "t", ".", "$"];
  const groups = groupKokoroTokenDurations(inputIds, durations, tokenLabels, 0.5, 2.2);
  assert.equal(groups.length, 3);
  assert.equal(groups[0].ipa, "lo");
  assert.equal(groups[2].ipa, "t.");

  const alignedKokoro = alignKokoroDurationsToWords(doc.words, {
    inputIds,
    durations,
    tokenLabels,
    chunkStartSec: 0.5,
    chunkDurSec: 2.2,
  });
  assert.equal(alignedKokoro.length, 3);
  assert.equal(alignedKokoro[0].ipa, "lo");
  assert.equal(alignedKokoro[0].alignmentSource, "kokoro-neural-durations");
  assert.ok(alignedKokoro[0].startSec < alignedKokoro[1].startSec);
  assert.ok(alignedKokoro[1].startSec < alignedKokoro[2].startSec);

  // Also test Kokoro group-expansion fallback when more IPA groups than source words (e.g. "24" -> "twenty four")
  const expanded = alignKokoroDurationsToWords(doc.words.slice(0, 2), {
    inputIds,
    durations,
    tokenLabels,
    chunkStartSec: 0,
    chunkDurSec: 2.2,
  });
  assert.equal(expanded.length, 2);
  assert.ok(expanded[0].endSec <= expanded[1].startSec + 0.001);

  // Binary search lookup
  assert.equal(findWordIndexAtTime(alignedKokoro, alignedKokoro[1].startSec + 0.05), 1);
  assert.equal(findWordIndexAtTime(alignedKokoro, 0), 0);
});

// ── 4. Audio DSP, Stitching, 24 kHz WAV, WebVTT Karaoke & OWASP JSON ────────

test("stitching, 16-bit PCM WAV encoding, W3C WebVTT karaoke captions, and OWASP-safe JSON export", () => {
  const c1 = new Float32Array(SAMPLE_RATE);
  const c2 = new Float32Array(SAMPLE_RATE / 2);
  for (let i = 0; i < c1.length; i++) c1[i] = Math.sin((i / SAMPLE_RATE) * Math.PI * 300) * 0.4;
  for (let i = 0; i < c2.length; i++) c2[i] = Math.sin((i / SAMPLE_RATE) * Math.PI * 440) * 0.3;

  const stats = computeAudioStats(c1);
  assert.equal(stats.nan, 0);
  assert.equal(stats.finite, true);
  assert.ok(stats.rms > 0.2);

  const bad = computeAudioStats(new Float32Array([0.1, Number.NaN]));
  assert.equal(bad.nan, 1);
  assert.equal(bad.finite, false);

  assert.equal(computeWaveformPeaks(c1, 48).length, 48);

  const stitched = stitchAudioChunks([{ pcm: c1 }, { pcm: c2 }], SAMPLE_RATE, DEFAULT_SENTENCE_GAP_SEC);
  assert.equal(stitched.offsetsSec.length, 2);
  assert.equal(stitched.offsetsSec[0], 0);
  assert.equal(stitched.offsetsSec[1], Number((1.0 + DEFAULT_SENTENCE_GAP_SEC).toFixed(3)));
  assert.equal(stitched.durationSec, Number((1.5 + DEFAULT_SENTENCE_GAP_SEC).toFixed(3)));

  const wav = encodeWavPcm16(stitched.pcm, SAMPLE_RATE);
  assert.equal(wav.byteLength, 44 + stitched.pcm.length * 2);
  const dv = new DataView(wav);
  assert.equal(String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3)), "RIFF");
  assert.equal(String.fromCharCode(dv.getUint8(8), dv.getUint8(9), dv.getUint8(10), dv.getUint8(11)), "WAVE");
  assert.equal(dv.getUint32(24, true), SAMPLE_RATE);

  assert.equal(formatTimecode(65.4), "01:05.4");
  assert.equal(formatVttTimestamp(65.432), "00:01:05.432");

  const words = [
    { wordIndex: 0, paragraphIndex: 0, sentenceIndex: 0, text: "Hello", charStart: 0, charEnd: 5, startSec: 0.1, endSec: 0.45, alignmentSource: "kokoro-neural-durations" },
    { wordIndex: 1, paragraphIndex: 0, sentenceIndex: 0, text: "world.", charStart: 6, charEnd: 12, startSec: 0.48, endSec: 0.92, alignmentSource: "kokoro-neural-durations" },
  ];
  const vtt = buildKaraokeVtt(words, [{ sentenceIndex: 0 }]);
  assert.match(vtt, /^WEBVTT/);
  assert.match(vtt, /00:00:00\.100 --> 00:00:00\.920/);
  assert.match(vtt, /<c>Hello<\/c> <00:00:00\.480><c>world\.<\/c>/);

  assert.equal(sanitizeReportText('=CMD("calc")'), '\'=CMD("calc")');
  const exported = JSON.parse(
    buildTimestampsJson({
      title: "=InjectedTitle",
      presetId: "technical-explainer",
      engine: "kokoro",
      voice: KOKORO_VOICES[0],
      speed: 1.15,
      sampleRate: SAMPLE_RATE,
      durationSec: 0.92,
      alignmentMode: "neural-phoneme-durations",
      words,
      sentences: [{ sentenceIndex: 0 }],
      diagnostics: { backend: "CPU WASM", dtype: "q8", synthMs: 420, rtf: 0.46, nanCount: 0 },
    }),
  );
  assert.equal(exported.schema, "webai.read-along-timestamps.v1");
  assert.equal(exported.passage.title, "'=InjectedTitle");
  assert.equal(exported.synthesis.repoId, KOKORO_TS_MODEL_ID);
  assert.equal(exported.words.length, 2);
});

// ── 5. StageWorkerClient FIFO Streaming Lifecycle & WebMCP Registration ─────

test("StageWorkerClient coalesces loads, streams chunks, serializes FIFO requests, disposes cleanly, and registers WebMCP tools", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "TestTTS",
    workerUrl: WORKER_URLS.phonon,
    workerFactory: () => fakeWorker,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent loads must coalesce");
  fakeWorker.emit({ type: "ready", device: "webgpu", dtype: "q4f16" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "webgpu");
  assert.equal(r2.dtype, "q4f16");

  const streamed = [];
  const req1 = client.request({ type: "synthesize", sentences: [] }, { onChunk: (c) => streamed.push(c.chunkIndex) });
  const req2 = client.request({ type: "synthesize", sentences: [] });
  assert.equal(fakeWorker.posted.length, 2, "second request queues behind first");
  fakeWorker.emit({ type: "chunk", id: fakeWorker.posted[1].id, chunkIndex: 0 });
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, totalGenMs: 500 });
  assert.equal((await req1).totalGenMs, 500);
  assert.deepEqual(streamed, [0]);
  assert.equal(fakeWorker.posted.length, 3, "second request dispatches once first finishes");

  const disp = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disp;
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  // WebMCP registration + AbortController teardown
  const tools = new Map();
  let aborted = false;
  const reg = registerReadAlongWebMcpTools(
    {
      getState: () => ({
        title: "Demo",
        presetId: "technical-explainer",
        engine: "phonon",
        voiceId: "LMDIYE0Oa377Qh6Z",
        speed: 1,
        readingRuler: true,
        dyslexiaSpacing: false,
        bionicFocus: false,
        words: [{ wordIndex: 0, text: "Hello", startSec: 0, endSec: 0.4 }],
        durationSec: 0.4,
        currentTimeSec: 0.1,
        activeWordIdx: 0,
        alignmentMode: "chunk-acoustic-syllable",
        diagnostics: { nanCount: 0 },
      }),
      applyPassageAndOptions: ({ speed }) => ({ ok: true, speed }),
      exportVtt: () => "WEBVTT\n\n1\n00:00:00.000 --> 00:00:00.400\n<c>Hello</c>\n",
    },
    {
      registerTool(def, { signal }) {
        tools.set(def.name, def);
        signal.addEventListener("abort", () => {
          aborted = true;
        });
      },
    },
  );
  assert.deepEqual(reg.registered, ["inspect_read_along", "set_read_along_passage", "export_read_along_vtt"]);
  assert.equal((await tools.get("inspect_read_along").execute()).activeWord.text, "Hello");
  assert.equal((await tools.get("set_read_along_passage").execute({ speed: 1.2 })).ok, true);
  assert.match(await tools.get("export_read_along_vtt").execute(), /^WEBVTT/);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, Pin Isolation, Show-Code, Thumb & Wiring Gates ─

test("showcases/read-along static invariants: zero .innerHTML, zero hex, zero 999px/dashed, isolated 4.3.2 pin, vm.Script show-code, thumb & wiring", () => {
  const html = read("showcases/read-along/index.html");
  const css = read("showcases/read-along/styles.css");
  const appJs = read("showcases/read-along/app.js");
  const coreJs = read("showcases/read-along/read-along-core.mjs");
  const phononWorkerJs = read("showcases/read-along/worker-phonon.js");
  const kokoroWorkerJs = read("showcases/read-along/worker-kokoro.js");
  const manifest = read("showcases/read-along/manifest.webmanifest");
  const iconSvg = read("showcases/read-along/icon.svg");

  // App-first ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover & shared primitives
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/read-along\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/readalong\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction/);

  // Local @huggingface/transformers@4.3.2 pin strictly isolated to worker-phonon.js
  assert.match(
    phononWorkerJs,
    /const TRANSFORMERS_URL = "https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@4\.3\.2";/,
  );
  assert.match(kokoroWorkerJs, /const KOKORO_URL = "https:\/\/cdn\.jsdelivr\.net\/npm\/kokoro-js@1\.2\.1\/\+esm";/);
  assert.doesNotMatch(appJs, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/);
  assert.doesNotMatch(coreJs, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/);
  assert.doesNotMatch(kokoroWorkerJs, /@huggingface\/transformers/);

  // Zero @version: trailing punctuation tokens in source/prose files
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["read-along-core.mjs", coreJs],
    ["worker-phonon.js", phononWorkerJs],
    ["worker-kokoro.js", kokoroWorkerJs],
  ]) {
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+[:)]/, `${name} must not contain prose @version: punctuation`);
  }

  // NON_LITERAL_STAGE_PATTERNS compliance
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [
    ["app.js", appJs],
    ["read-along-core.mjs", coreJs],
    ["worker-phonon.js", phononWorkerJs],
    ["worker-kokoro.js", kokoroWorkerJs],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML anywhere
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["read-along-core.mjs", coreJs],
    ["worker-phonon.js", phononWorkerJs],
    ["worker-kokoro.js", kokoroWorkerJs],
  ]) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
  }

  // Zero raw hex literals anywhere in showcase source files
  for (const [name, src] of [
    ["styles.css", css],
    ["index.html", html],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["read-along-core.mjs", coreJs],
    ["worker-phonon.js", phononWorkerJs],
    ["worker-kokoro.js", kokoroWorkerJs],
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed borders, zero 999px pills, zero --ok/--err, mandatory [hidden] rule, CSS.highlights rules
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pills");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
  assert.match(css, /::highlight\(read-along-active\)/);

  // Valid PWA manifest & SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Read-Along Studio");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["text/plain"]);
  assert.ok(parsedManifest.file_handlers[0].accept["text/markdown"]);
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
    assert.doesNotThrow(() => new vm.Script(snippet), `show-code snippet ${src}:${start}-${end} must parse in vm.Script`);
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w28-read-along-wiring.json
  const thumbPath = join(ROOT, "showcases/thumbs/read-along.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/read-along.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000);
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w28-read-along-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w28-read-along-wiring.json must exist");
  const wiringRaw = readFileSync(wiringPath, "utf8");
  assert.doesNotMatch(wiringRaw, /@\d+\.\d+\.\d+[:)]/, "wiring report must not contain prose @version: punctuation");
  const wiring = JSON.parse(wiringRaw);
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "DOCUMENT_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "readalong.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="audio"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/read-along\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:read-along");
  assert.equal(wiring.usesTransformers432, true);
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 7);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/read-along/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
