// Comprehensive browser-free Node 22 unit, worker-lifecycle, DSP/128-mel, OWASP-export,
// NON_LITERAL_STAGE_PATTERNS, vm.Script-balanced Show-the-code, critique, thumbnail & wiring tests
// for /showcases/speech-llm/ (Signature Showcase #54: Speech-to-Text Conversational LLM, speechllm.webai.show).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  buildSessionJson,
  buildSessionMarkdown,
  CLIP_PRESETS,
  computeWaveformEnvelope,
  computeWhisperSpectrogram128,
  encodeWav16BitMono,
  estimateUltravoxAudioTokens,
  extractStructuredJson,
  fingerprintPcm,
  formatTimeSec,
  FULL_PACK_SIZE_MB,
  getClipPreset,
  getReasoningPreset,
  LEDGERED_AUDIO_CLIPS,
  parseWavToMono16k,
  peakAmplitude,
  REASONING_PRESETS,
  resampleTo16k,
  rfft400Power,
  rmsDb,
  SAMPLE_RATE,
  sanitizeExportText,
  SILERO_VAD_SIZE_MB,
  speedResample,
  summarizeVadSegments,
  trimOrCapAudio,
  ULTRAVOX_MODEL_ID,
  ULTRAVOX_SIZE_MB_Q4,
  ULTRAVOX_SIZE_MB_Q4F16,
  VOXTRAL_AUDITED_SIZE_MB,
} from "../showcases/speech-llm/speech-llm-core.mjs";
import {
  isDisposedError,
  registerSpeechLlmWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/speech-llm/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/speech-llm");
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
    fail(message) {
      for (const fn of [...(listeners.get("error") || [])]) fn({ message });
    },
  };
}

// ── 1. Grounded Budgets, Ledgered Audio Clips & Zero New Audio Binaries ─────

test("grounded Ultravox v0.5 1B + Silero VAD budgets, presets, and strictly ledgered repo audio clips", () => {
  assert.equal(ULTRAVOX_MODEL_ID, "onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX");
  assert.equal(ULTRAVOX_SIZE_MB_Q4F16, 1382.7);
  assert.equal(ULTRAVOX_SIZE_MB_Q4, 1534.8);
  assert.equal(SILERO_VAD_SIZE_MB, 2.2);
  assert.equal(FULL_PACK_SIZE_MB, 1384.9);
  assert.ok(VOXTRAL_AUDITED_SIZE_MB > ULTRAVOX_SIZE_MB_Q4F16);

  // Zero binary audio files committed inside showcases/speech-llm/
  for (const f of readdirSync(DIR)) {
    assert.doesNotMatch(
      f,
      /\.(wav|mp3|ogg|m4a|flac|aac|opus|webm|mp4)$/i,
      `no binary audio files may be committed in showcases/speech-llm/: ${f}`,
    );
  }

  // Every ledgered clip points to an existing repo fixture under ../../models/
  for (const clip of Object.values(LEDGERED_AUDIO_CLIPS)) {
    assert.ok(clip.path.startsWith("../../models/"), `clip must reuse ledgered model asset: ${clip.path}`);
    assert.ok(existsSync(resolve(DIR, clip.path)), `missing ledgered clip: ${clip.path}`);
  }

  assert.equal(CLIP_PRESETS.length, 4);
  assert.equal(REASONING_PRESETS.length, 4);
  assert.equal(getClipPreset("unknown").id, "jfk-keynote");
  assert.equal(getReasoningPreset("unknown").id, "direct-qa");
});

// ── 2. Exact 400-pt FFT, 128-Bin Whisper Mel Spectrogram & Ultravox Token Math ─

test("400-pt Cooley-Tukey FFT matches naive DFT, 128-mel spectrogram has 0 NaN, and Ultravox token counts match processor", () => {
  const frame = new Float64Array(400);
  for (let i = 0; i < 400; i++) {
    frame[i] = Math.sin(i * 0.19) + 0.4 * Math.cos(i * 0.53) - 0.12 * ((i % 7) - 3);
  }
  const fast = new Float64Array(201);
  rfft400Power(frame, fast);

  let maxErr = 0;
  for (let k = 0; k <= 200; k++) {
    let re = 0;
    let im = 0;
    for (let n = 0; n < 400; n++) {
      const a = (-2 * Math.PI * k * n) / 400;
      re += frame[n] * Math.cos(a);
      im += frame[n] * Math.sin(a);
    }
    maxErr = Math.max(maxErr, Math.abs(re * re + im * im - fast[k]));
  }
  assert.ok(maxErr < 1e-9, `400-pt FFT diverged from naive DFT: ${maxErr}`);

  // Verified UltravoxProcessor._call() audio token counts from Stage 0 live run:
  // JFK 11.0s (176,000 samples) -> 1,100 mel frames -> 70 <|audio|> tokens
  // LibriSpeech 4.91s (78,480 samples) -> 490 mel frames -> 32 <|audio|> tokens
  const jfkTokens = estimateUltravoxAudioTokens(176_000);
  assert.equal(jfkTokens.melFrames, 1100);
  assert.equal(jfkTokens.audioTokens, 70);

  const libriTokens = estimateUltravoxAudioTokens(78_480);
  assert.equal(libriTokens.melFrames, 490);
  assert.equal(libriTokens.audioTokens, 32);

  // 128-mel spectrogram extraction on synthetic 2s tone
  const pcm = new Float32Array(SAMPLE_RATE * 2);
  for (let i = 0; i < pcm.length; i++) {
    pcm[i] = 0.35 * Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE);
  }
  const spec = computeWhisperSpectrogram128(pcm, { maxDisplayFrames: 120 });
  assert.equal(spec.bins, 128);
  assert.equal(spec.frames, 120);
  assert.equal(spec.totalMelFrames, 200);
  assert.equal(spec.data.length, 128 * 120);
  assert.ok(spec.data.every((v) => Number.isFinite(v) && v >= 0 && v <= 1), "128-mel spectrogram must be finite in [0,1]");
});

// ── 3. WAV Round-Trip, Resampling, Fingerprinting & VAD Summary ──────────────

test("WAV round-trip, resampling, clipping, fingerprinting, and Silero VAD summary behave deterministically", () => {
  const sig = new Float32Array(8000);
  for (let i = 0; i < sig.length; i++) sig[i] = 0.4 * Math.sin((2 * Math.PI * 330 * i) / SAMPLE_RATE);
  assert.ok(rmsDb(sig) > -15);
  assert.ok(peakAmplitude(sig) > 0.39);
  assert.equal(fingerprintPcm(sig), fingerprintPcm(new Float32Array(sig)));

  const wavBytes = encodeWav16BitMono(sig, SAMPLE_RATE);
  const parsed = parseWavToMono16k(
    wavBytes.buffer.slice(wavBytes.byteOffset, wavBytes.byteOffset + wavBytes.byteLength),
  );
  assert.equal(parsed.sampleRate, SAMPLE_RATE);
  assert.equal(parsed.pcm.length, 8000);

  assert.equal(resampleTo16k(new Float32Array(4800), 48000).length, 1600);
  assert.equal(speedResample(new Float32Array(16000), 1.28).length, Math.round(16000 / 1.28));
  assert.equal(trimOrCapAudio(new Float32Array(SAMPLE_RATE * 40), 30).length, SAMPLE_RATE * 30);
  assert.equal(computeWaveformEnvelope(sig, 64).buckets, 64);
  assert.equal(formatTimeSec(65.4), "1:05.4");

  const vad = summarizeVadSegments(
    [
      { start: 0.2, end: 2.0 },
      { start: 2.6, end: 5.1 },
      { start: 6.1, end: 8.5 },
    ],
    9.0,
    0.35,
  );
  assert.equal(vad.segmentCount, 3);
  assert.equal(vad.pauseCount, 2);
  assert.equal(vad.longestPauseSec, 1.0);
});

// ── 4. Structured JSON Extraction & OWASP-Safe .md / .json Exporters ────────

test("extractStructuredJson and OWASP-safe Markdown/JSON session exporters neutralize formula & XSS payloads", () => {
  const ok1 = extractStructuredJson('```json\n{"speaker_intent":"civic duty","tone":"measured"}\n```');
  assert.equal(ok1.ok, true);
  assert.equal(ok1.data.speaker_intent, "civic duty");

  const ok2 = extractStructuredJson('Result: {"tone":"calm","action_items":["act"]}');
  assert.equal(ok2.ok, true);
  assert.equal(ok2.data.tone, "calm");

  const bad = extractStructuredJson("Not JSON at all");
  assert.equal(bad.ok, false);

  assert.equal(sanitizeExportText('=CMD("calc")\x00'), '\'=CMD("calc")');
  assert.equal(sanitizeExportText("+SUM(A1:A2)"), "'+SUM(A1:A2)");

  const md = buildSessionMarkdown({
    clipLabel: "=InjectedClip",
    durationSec: 11,
    audioTokens: 70,
    melFrames: 1100,
    turns: [
      {
        presetLabel: "Direct Q&A from Audio",
        prompt: "What is asked?",
        answer: "Civic duty.",
        ttftMs: 4308,
        genMs: 4663,
        decodeTokPerSec: 101.4,
        newTokens: 37,
        audioEncoderMs: 4111,
        audioCacheHit: false,
        nanCount: 0,
      },
    ],
  });
  assert.match(md, /# Speech-to-Text Conversational LLM Session/);
  assert.match(md, /'=InjectedClip/);

  const rawJson = buildSessionJson({
    clipId: "jfk-keynote",
    clipLabel: "<script>alert(1)</script>",
    durationSec: 11,
    sampleCount: 176_000,
    audioTokens: 70,
    melFrames: 1100,
    turns: [{ presetId: "direct-qa", presetLabel: "Direct Q&A", prompt: "Ask", answer: "Civic duty", nanCount: 0 }],
  });
  assert.doesNotMatch(rawJson, /<script>/, "OWASP-safe JSON must escape angle brackets");
  const parsed = JSON.parse(rawJson);
  assert.equal(parsed.schema, "webai.speech-llm-session.v1");
  assert.equal(parsed.models.primarySpeechLlm.hfRepo, ULTRAVOX_MODEL_ID);
  assert.equal(parsed.models.optionalCpuVad.hfRepo, "onnx-community/silero-vad");
  assert.equal(parsed.turns.length, 1);
});

// ── 5. StageWorkerClient FIFO, Token Streaming, Dispose & WebMCP Teardown ───

test("StageWorkerClient coalesces loads, streams tokens, serializes FIFO requests, disposes cleanly, and registers WebMCP", async () => {
  for (const [k, u] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(u)), `missing worker file for ${k}: ${u.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "Ultravox Audio-LLM",
    workerUrl: WORKER_URLS.speechLlm,
    workerFactory: () => fakeWorker,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent loads must coalesce");
  fakeWorker.emit({ type: "ready", device: "webgpu + wasm audio_encoder", dtype: "q8/q4f16/q4f16" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.dtype, "q8/q4f16/q4f16");
  assert.equal(r2.device, "webgpu + wasm audio_encoder");

  const streamed = [];
  const req1 = client.request({ type: "reason" }, { onToken: (tok) => streamed.push(tok.text) });
  const req2 = client.request({ type: "reason" });
  assert.equal(fakeWorker.posted.length, 2, "second request must queue while first is in-flight");

  fakeWorker.emit({ type: "token", id: fakeWorker.posted[1].id, text: "Civic duty." });
  assert.deepEqual(streamed, ["Civic duty."]);

  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, answer: "Civic duty." });
  assert.equal((await req1).answer, "Civic duty.");
  assert.equal(fakeWorker.posted.length, 3, "queued request dispatches after first completes");

  const dp = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await dp;
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  // WebMCP registration + AbortController cleanup
  const tools = new Map();
  let aborted = false;
  const fakeCtx = {
    registerTool(def, { signal }) {
      tools.set(def.name, def);
      signal.addEventListener("abort", () => {
        aborted = true;
      });
    },
  };
  const reg = registerSpeechLlmWebMcpTools(
    {
      getState: () => ({ clipPresetId: "jfk-keynote", audioTokens: 70 }),
      applySelection: (inp) => ({ ok: true, ...inp }),
      exportSession: (fmt) => (fmt === "json" ? '{"schema":"webai.speech-llm-session.v1"}' : "# Session"),
    },
    fakeCtx,
  );
  assert.deepEqual(reg.registered, [
    "inspect_speech_llm_studio",
    "select_speech_llm_preset",
    "export_speech_llm_session",
  ]);
  assert.equal((await tools.get("inspect_speech_llm_studio").execute()).audioTokens, 70);
  assert.equal((await tools.get("select_speech_llm_preset").execute({ viewMode: "mel" })).ok, true);
  assert.match(await tools.get("export_speech_llm_session").execute({ format: "md" }), /# Session/);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Contracts, Local 4.3.2 Pin Isolation, Show-Code, Critique, Thumb & Wiring ─

test("showcases/speech-llm static invariants: zero .innerHTML, zero hex, local 4.3.2 pin, NON_LITERAL_STAGE_PATTERNS, show-code, thumb & wiring", () => {
  const html = read("showcases/speech-llm/index.html");
  const css = read("showcases/speech-llm/styles.css");
  const appJs = read("showcases/speech-llm/app.js");
  const coreJs = read("showcases/speech-llm/speech-llm-core.mjs");
  const workerJs = read("showcases/speech-llm/speech-llm-worker.js");
  const manifest = read("showcases/speech-llm/manifest.webmanifest");
  const iconSvg = read("showcases/speech-llm/icon.svg");

  // App-first ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover, ?standalone=1, declarative dialog, shared loaders & show-code
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/speech-llm\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/speechllm\.webai\.show"/);
  assert.match(html, /<dialog\b[^>]*id="exportDialog"[^>]*closedby="any"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Local @huggingface/transformers@4.3.2 pin strictly inside speech-llm-worker.js ONLY
  const expectedPin = 'const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";';
  assert.ok(workerJs.includes(expectedPin), "speech-llm-worker.js must isolate @huggingface/transformers@4.3.2 locally");
  for (const [name, src] of [["index.html", html], ["app.js", appJs], ["speech-llm-core.mjs", coreJs]]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not embed CDN URLs`);
  }
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["speech-llm-core.mjs", coreJs],
    ["speech-llm-worker.js", workerJs],
  ]) {
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: punctuation`);
  }

  // Exact NON_LITERAL_STAGE_PATTERNS compliance across all HTML/JS/MJS files
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["speech-llm-core.mjs", coreJs],
    ["speech-llm-worker.js", workerJs],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `NON_LITERAL_STAGE_PATTERNS hit in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML and zero raw hex literals across all owned showcase files
  for (const [name, src] of [
    ["index.html", html],
    ["styles.css", css],
    ["app.js", appJs],
    ["speech-llm-core.mjs", coreJs],
    ["speech-llm-worker.js", workerJs],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
  ]) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Strict CSS design-system rules
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill bloat");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest matching AUDIO_FILE_HANDLERS & local SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Speech LLM");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["audio/wav"]);
  assert.ok(parsedManifest.file_handlers[0].accept["audio/mpeg"]);
  assert.ok(parsedManifest.file_handlers[0].accept["audio/ogg"]);
  assert.ok(parsedManifest.file_handlers[0].accept["audio/webm"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file, valid data-lines, AND parses cleanly in vm.Script
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.equal(panels.length, 6, `expected 6 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const lines = readFileSync(abs, "utf8").split("\n");
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(start >= 1 && end >= start && end <= lines.length, `invalid bounds ${start}-${end} for ${src}`);
    const slice = lines.slice(start - 1, end).join("\n").replace(/^\s*export\s+/gm, "");
    assert.doesNotThrow(() => new vm.Script(slice), `show-code slice ${src}:${start}-${end} must be syntactically balanced`);
  }

  // _questions.json passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/speech-llm/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");

  // Live-captured 1080x720 VP8X WebP thumbnail exists & matches reports/w30-speech-llm-wiring.json
  const thumbPath = join(ROOT, "showcases/thumbs/speech-llm.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/speech-llm.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 10000, "speech-llm.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");
  assert.equal(thumbBytes.subarray(12, 16).toString("ascii"), "VP8X");
  const w = 1 + (thumbBytes[24] | (thumbBytes[25] << 8) | (thumbBytes[26] << 16));
  const h = 1 + (thumbBytes[27] | (thumbBytes[28] << 8) | (thumbBytes[29] << 16));
  assert.equal(w, 1080);
  assert.equal(h, 720);

  const wiringPath = join(ROOT, "reports/w30-speech-llm-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w30-speech-llm-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.showcaseNumber, 54);
  assert.equal(wiring.slug, "speech-llm");
  assert.equal(wiring.subdomain, "speechllm.webai.show");
  assert.equal(wiring.usesTransformers432, true);
  assert.equal(wiring.runtimePinAllowlistEntry.version, "4.3.2");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(wiring.workerSubdomainEntry.host, "speechllm.webai.show");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(self), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "AUDIO_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "speechllm.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="audio"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/speech-llm\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:speech-llm");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);
});
