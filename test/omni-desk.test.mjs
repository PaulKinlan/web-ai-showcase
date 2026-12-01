// Comprehensive browser-free unit & structural contract tests for
// /showcases/omni-desk/ (Wave 30 Signature Showcase #53: Multimodal Omni Desk).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  AUDIO_MAX_SECONDS,
  AUDIO_MAX_TOKENS,
  AUDIO_SAMPLE_RATE,
  buildSessionJson,
  buildSessionMarkdown,
  clampNumber,
  computeRmsDb,
  computeWaveformBars,
  countModalityTokens,
  estimateAudioTokens,
  estimateImageSoftTokens,
  GEMMA4_AUDIO_TOKEN_ID,
  GEMMA4_BASE_MODEL_ID,
  GEMMA4_IMAGE_TOKEN_ID,
  GEMMA4_LICENSE,
  GEMMA4_LICENSE_URL,
  GEMMA4_MODEL_ID,
  GEMMA4_TOTAL_SIZE_MB,
  GEMMA4_TRANSFORMERS_VERSION,
  getOmniStarter,
  IMAGE_MAX_SOFT_TOKENS,
  OMNI_STARTERS,
  parseGemma4Response,
  parseInlineSpans,
  parseMarkdownBlocks,
  resampleLinearTo16k,
  sanitizeExportText,
  sliceAudioMaxDuration,
} from "../showcases/omni-desk/omni-core.mjs";
import {
  isDisposedError,
  registerOmniDeskWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/omni-desk/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/omni-desk");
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

// ── 1. Grounded Gemma 4 E2B Budgets & Zero-Person Ledgered Starters ──────────

test("grounded Gemma 4 E2B QAT Mobile ONNX constants and zero-person starter assets", () => {
  assert.equal(GEMMA4_MODEL_ID, "onnx-community/gemma-4-E2B-it-qat-mobile-ONNX");
  assert.equal(GEMMA4_BASE_MODEL_ID, "google/gemma-4-E2B-it-qat-mobile-transformers");
  assert.equal(GEMMA4_TRANSFORMERS_VERSION, "4.3.2");
  assert.equal(GEMMA4_LICENSE, "Apache-2.0");
  assert.equal(GEMMA4_LICENSE_URL, "https://ai.google.dev/gemma/docs/gemma_4_license");
  assert.equal(GEMMA4_TOTAL_SIZE_MB, 2603.9);
  assert.equal(GEMMA4_IMAGE_TOKEN_ID, 258880);
  assert.equal(GEMMA4_AUDIO_TOKEN_ID, 258881);

  assert.equal(OMNI_STARTERS.length, 6);
  assert.equal(OMNI_STARTERS[0].id, "field-station-omni");
  assert.equal(OMNI_STARTERS[0].image.kind, "procedural");
  assert.deepEqual(OMNI_STARTERS[0].modalities, ["text", "image", "audio"]);

  for (const starter of OMNI_STARTERS) {
    assert.equal(starter.depictsPeople, false, `${starter.id} must be zero-person`);
    assert.equal(starter.depictsIdentifiablePerson, false);
    if (starter.image && starter.image.kind === "asset") {
      assert.ok(starter.image.src.startsWith("../../media/assets/"));
      assert.ok(existsSync(resolve(DIR, starter.image.src)), `missing webp asset ${starter.image.src}`);
      assert.ok(existsSync(resolve(DIR, starter.image.fallbackSrc)), `missing fallback ${starter.image.fallbackSrc}`);
    }
    if (starter.audio) {
      assert.ok(starter.audio.path.startsWith("../../models/"));
      assert.ok(existsSync(resolve(DIR, starter.audio.path)), `missing ledgered wav ${starter.audio.path}`);
    }
  }

  assert.equal(getOmniStarter("unknown").id, "field-station-omni");
  assert.equal(clampNumber(999, 32, 384), 384);
  assert.equal(clampNumber("NaN", 32, 384), 32);
});

// ── 2. Exact Gemma 4 Audio/Vision Token Formulas & Modality Counting ───────────

test("Gemma 4 audio (40ms/tok), vision soft-token estimators, and modality token counter", () => {
  // 11.0s at 16 kHz (176,000 samples) -> exactly 275 <|audio|> tokens verified live in Stage 0!
  assert.equal(estimateAudioTokens(176_000, AUDIO_SAMPLE_RATE), 275);
  assert.equal(estimateAudioTokens(0, AUDIO_SAMPLE_RATE), 0);
  assert.equal(estimateAudioTokens(16_000 * 60, AUDIO_SAMPLE_RATE), AUDIO_MAX_TOKENS);

  // Vision soft tokens bounded by max_soft_tokens = 280
  const plateToks = estimateImageSoftTokens(840, 540);
  assert.ok(plateToks > 100 && plateToks <= IMAGE_MAX_SOFT_TOKENS);
  assert.ok(estimateImageSoftTokens(4000, 3000) <= IMAGE_MAX_SOFT_TOKENS);
  assert.equal(estimateImageSoftTokens(0, 540), 0);

  const ids = BigInt64Array.from([
    2n,
    100n,
    BigInt(GEMMA4_IMAGE_TOKEN_ID),
    BigInt(GEMMA4_IMAGE_TOKEN_ID),
    BigInt(GEMMA4_AUDIO_TOKEN_ID),
    BigInt(GEMMA4_AUDIO_TOKEN_ID),
    BigInt(GEMMA4_AUDIO_TOKEN_ID),
    105n,
  ]);
  assert.deepEqual(countModalityTokens(ids), {
    total: 8,
    textTokens: 3,
    imageTokens: 2,
    audioTokens: 3,
  });
});

// ── 3. Streaming Reasoning Channel Parser & Safe Markdown AST ────────────────

test("Gemma 4 <|channel>thought parser and safe Markdown block/inline parser", () => {
  const plain = parseGemma4Response("Station is B-07.<turn|><eos>");
  assert.equal(plain.thought, "");
  assert.equal(plain.answer, "Station is B-07.");
  assert.equal(plain.isThinkingInProgress, false);

  const streamingThought = parseGemma4Response("<|channel>thought\nStep 1: 90 / 1.5 = 60");
  assert.equal(streamingThought.isThinkingInProgress, true);
  assert.equal(streamingThought.thought, "Step 1: 90 / 1.5 = 60");
  assert.equal(streamingThought.answer, "");

  const doneThought = parseGemma4Response("<|channel>thought\n90 / 1.5 = 60<channel|>The average speed is **60 km/h**.<turn|>");
  assert.equal(doneThought.isThinkingInProgress, false);
  assert.equal(doneThought.thought, "90 / 1.5 = 60");
  assert.equal(doneThought.answer, "The average speed is **60 km/h**.");

  const spans = parseInlineSpans("Run `gemma4` for **94%** charge");
  assert.deepEqual(spans, [
    { type: "text", text: "Run " },
    { type: "code", text: "gemma4" },
    { type: "text", text: " for " },
    { type: "strong", text: "94%" },
    { type: "text", text: " charge" },
  ]);

  const blocks = parseMarkdownBlocks("## Summary\n- Item **one**\n- Item `two`\n```js\nconst x = 1;\n```\nFinal note.");
  assert.deepEqual(
    blocks.map((b) => b.type),
    ["heading", "ul", "code", "paragraph"],
  );
  assert.equal(blocks[2].text, "const x = 1;");
});

// ── 4. Audio DSP & OWASP-Safe Session Markdown/JSON Export ───────────────────

test("audio resampling, duration capping, waveform bars, and OWASP-safe exports", () => {
  const sr48 = new Float32Array(48_000);
  for (let i = 0; i < sr48.length; i++) sr48[i] = Math.sin((2 * Math.PI * 440 * i) / 48_000) * 0.5;
  const pcm16 = resampleLinearTo16k(sr48, 48_000);
  assert.equal(pcm16.length, 16_000);
  assert.ok(computeRmsDb(pcm16) > -12 && computeRmsDb(pcm16) < -6);

  const capped = sliceAudioMaxDuration(new Float32Array(AUDIO_SAMPLE_RATE * 45), AUDIO_SAMPLE_RATE, AUDIO_MAX_SECONDS);
  assert.equal(capped.length, AUDIO_SAMPLE_RATE * AUDIO_MAX_SECONDS);

  const bars = computeWaveformBars(pcm16, 48);
  assert.equal(bars.length, 48);
  assert.ok(bars.every((v) => v >= 0.06 && v <= 1));

  // OWASP formula neutralization
  assert.equal(sanitizeExportText('=HYPERLINK("http://evil")'), '\'=HYPERLINK("http://evil")');
  assert.equal(sanitizeExportText("+CMD()"), "'+CMD()");
  assert.equal(sanitizeExportText("-2+3"), "'-2+3");
  assert.equal(sanitizeExportText("@exec"), "'@exec");

  const turn = {
    timestamp: "2026-12-01T15:05:34.971Z",
    modalities: ["text", "image", "audio"],
    prompt: "=Injected prompt",
    imageTitle: "Alpine Solar Station B-07 Field Plate",
    audioTitle: "JFK 1961 Inaugural Excerpt (11.0s)",
    enableThinking: false,
    thought: "",
    answer: "Station B-07 is at 94%.",
    telemetry: { textTokens: 38, imageTokens: 260, audioTokens: 275, outputTokens: 39, ttftMs: 6498, genMs: 7300, tokPerSec: 5.34 },
  };
  const jsonObj = JSON.parse(buildSessionJson({ starterId: "field-station-omni", turns: [turn], nanCount: 0 }));
  assert.equal(jsonObj.schema, "webai.omni-desk-session.v1");
  assert.equal(jsonObj.model.id, GEMMA4_MODEL_ID);
  assert.equal(jsonObj.turns[0].prompt, "'=Injected prompt");
  assert.equal(jsonObj.integrity.nanCount, 0);

  const md = buildSessionMarkdown({ starterId: "field-station-omni", turns: [turn], nanCount: 0 });
  assert.match(md, /Multimodal Omni Desk/);
  assert.match(md, /'=Injected prompt/);
  assert.match(md, /260 image/);
  assert.match(md, /275 audio/);
});

// ── 5. StageWorkerClient FIFO Streaming, Interrupt, Dispose & WebMCP ─────────

test("StageWorkerClient FIFO streaming, interrupt, dispose, and WebMCP AbortController teardown", async () => {
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.gemma4)), "worker.js must exist");

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "Gemma4Test",
    workerUrl: WORKER_URLS.gemma4,
    workerFactory: () => fakeWorker,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent loads coalesce");
  fakeWorker.emit({ type: "ready", device: "webgpu", dtype: "q2f16 / fp16" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "webgpu");
  assert.equal(r2.dtype, "q2f16 / fp16");

  const streamed = [];
  const req1 = client.request(
    { type: "generate", messages: [] },
    { onEvent: (ev) => streamed.push(ev.type) },
  );
  const req2 = client.request({ type: "generate", messages: [] });
  assert.equal(fakeWorker.posted.length, 2, "second request stays queued");

  const id1 = fakeWorker.posted[1].id;
  fakeWorker.emit({ type: "inputs", id: id1, tokenCounts: { textTokens: 10, imageTokens: 0, audioTokens: 0 } });
  fakeWorker.emit({ type: "token", id: id1, chunk: "Hello" });
  fakeWorker.emit({ type: "result", id: id1, decodedClean: "Hello", outputTokens: 1 });
  assert.equal((await req1).decodedClean, "Hello");
  assert.deepEqual(streamed, ["inputs", "token"]);
  assert.equal(fakeWorker.posted.length, 3, "queued second request dispatched");

  client.interrupt();
  assert.equal(fakeWorker.posted.at(-1).type, "interrupt");

  const disposeP = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  // WebMCP imperative registration + AbortController cleanup
  const tools = new Map();
  let aborted = false;
  const reg = registerOmniDeskWebMcpTools(
    {
      getState: () => ({
        starterId: "field-station-omni",
        modelReady: true,
        hasWebGPU: true,
        includeImage: true,
        hasImage: true,
        includeAudio: true,
        hasAudio: true,
        enableThinking: false,
        maxNewTokens: 160,
        turns: [],
        lastTelemetry: null,
        nanCount: 0,
      }),
      selectStarter: async (args) => ({ ok: true, ...args }),
      exportSession: (fmt) => `format:${fmt}`,
    },
    {
      registerTool(def, { signal }) {
        tools.set(def.name, def);
        signal.addEventListener("abort", () => { aborted = true; });
      },
    },
  );
  assert.deepEqual(reg.registered, [
    "inspect_omni_desk_state",
    "select_omni_desk_starter",
    "export_omni_desk_session",
  ]);
  assert.equal((await tools.get("inspect_omni_desk_state").execute()).starterId, "field-station-omni");
  assert.equal(await tools.get("export_omni_desk_session").execute({ format: "markdown" }), "format:markdown");
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, Pin Scoping, vm.Script, Thumb, Wiring & Critique ─

test("showcases/omni-desk static invariants: zero .innerHTML, zero raw hex, isolated 4.3.2 pin, vm.Script, thumb & wiring", () => {
  const html = read("showcases/omni-desk/index.html");
  const css = read("showcases/omni-desk/styles.css");
  const appJs = read("showcases/omni-desk/app.js");
  const coreJs = read("showcases/omni-desk/omni-core.mjs");
  const platesJs = read("showcases/omni-desk/procedural-plates.mjs");
  const workerJs = read("showcases/omni-desk/worker.js");
  const manifest = read("showcases/omni-desk/manifest.webmanifest");
  const iconSvg = read("showcases/omni-desk/icon.svg");

  // App-first section ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover, ?standalone=1, declarative dialog, shared loader + pack
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/omni-desk\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/omni\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Isolated 4.3.2 pin strictly inside worker.js; zero CDN URLs elsewhere
  assert.match(workerJs, /const TRANSFORMERS_URL = "https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@4\.3\.2";/);
  for (const [name, src] of [
    ["app.js", appJs],
    ["omni-core.mjs", coreJs],
    ["procedural-plates.mjs", platesJs],
  ]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not hardcode CDN URLs`);
  }

  // Zero camera/geolocation APIs (microphone only behind user-initiated button)
  for (const [name, src] of [["index.html", html], ["app.js", appJs], ["omni-core.mjs", coreJs]]) {
    assert.doesNotMatch(src, /navigator\.geolocation|video:\s*true|facingMode/i, `${name} must not access camera or geolocation`);
  }

  // Literal quoted modelIds & from_pretrained calls (NON_LITERAL_STAGE_PATTERNS)
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [["app.js", appJs], ["worker.js", workerJs]]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML, zero raw hex across ALL showcase files, zero @version: prose punctuation
  const allText = [
    ["index.html", html],
    ["styles.css", css],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["omni-core.mjs", coreJs],
    ["procedural-plates.mjs", platesJs],
    ["worker.js", workerJs],
  ];
  for (const [name, src] of allText) {
    assert.doesNotMatch(src, /\.innerHTML\b|outerHTML\b|insertAdjacentHTML\b/, `${name} must not use unsafe HTML sinks`);
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: tokens`);
  }

  // CSS discipline: zero dashed borders, zero 999px pills, zero --ok/--err, mandatory [hidden]
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill bloat");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest with multimodal file_handlers & local SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Omni Desk");
  assert.ok(parsedManifest.file_handlers[0].accept["image/*"]);
  assert.ok(parsedManifest.file_handlers[0].accept["audio/*"]);
  assert.ok(parsedManifest.file_handlers[0].accept["text/plain"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file, is brace-balanced, and parses cleanly in vm.Script
  const panels = [
    ...html.matchAll(/<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(panels.length >= 6, `expected >= 6 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const fileLines = readFileSync(abs, "utf8").split("\n");
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(start >= 1 && end >= start && end <= fileLines.length, `out-of-bounds ${start}-${end} for ${src}`);
    const slice = fileLines.slice(start - 1, end).join("\n");
    const opens = (slice.match(/\{/g) || []).length;
    const closes = (slice.match(/\}/g) || []).length;
    assert.equal(opens, closes, `unbalanced braces in show-code slice ${src}:${start}-${end} (${opens} { vs ${closes} })`);
    const scriptCheck = slice.replace(/^export\s+/gm, "").replace(/^import\s+.*$/gm, "");
    assert.doesNotThrow(() => new vm.Script(scriptCheck), `vm.Script failed on ${src}:${start}-${end}`);
  }

  // Live-captured 1080x720 VP8X WebP thumbnail exists & matches reports/w30-omni-desk-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/omni-desk.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/omni-desk.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 10000);
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");
  assert.equal(thumbBytes.subarray(12, 16).toString("ascii"), "VP8X");

  const wiringRaw = read("reports/w30-omni-desk-wiring.json");
  assert.doesNotMatch(wiringRaw, /@\d+\.\d+\.\d+:/, "wiring JSON must not contain prose @version: tokens");
  const wiring = JSON.parse(wiringRaw);
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(wiring.workerSubdomainEntry.host, "omni.webai.show");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(self), geolocation=()");
  assert.equal(wiring.wranglerRoute.pattern, "omni.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="workflows"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/omni-desk\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:omni-desk");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);

  // Critique artifact passes validateCritique with zero errors
  const critiqueRaw = read("showcases/omni-desk/_questions.json");
  assert.doesNotMatch(critiqueRaw, /@\d+\.\d+\.\d+:/, "_questions.json must not contain prose @version: tokens");
  const critique = JSON.parse(critiqueRaw);
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
