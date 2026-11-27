// Unit and static-contract tests for models/lfm2-5-vl-450m/ (LiquidAI LFM2.5-VL-450M).
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  buildChatMessages,
  cleanGeneratedText,
  computeStreamingStats,
  DECODER_LAYER_TYPES,
  escapeHTML,
  evaluateAltText,
  formatAltTextReport,
  formatPromptPreview,
  LICENSE,
  LICENSED_SAMPLES,
  ONNX_REPO,
  parseStructuredJson,
  PROCEDURAL_SCENES,
  PROMPT_PRESETS,
  selectBackendConfig,
  TASK,
  UPSTREAM_MODEL,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WEBGPU_DTYPE,
  WEBGPU_SIZE_MB,
} from "../models/lfm2-5-vl-450m/lfm25vl-core.mjs";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";
import { KokoroTtsStage, Lfm25VlEngine } from "../models/lfm2-5-vl-450m/lfm25vl.js";

const ROOT = path.resolve(import.meta.dirname, "..");

test("selectBackendConfig enforces WASM fp32 embed_tokens invariant and shader-f16 gate for WebGPU", () => {
  // No WebGPU -> WASM with fp32 embed_tokens, q8 vision, q4 decoder (642.1 MB)
  const noGpu = selectBackendConfig({ preferredBackend: "auto", hasWebGPU: false, hasShaderF16: false });
  assert.equal(noGpu.device, "wasm");
  assert.deepEqual(noGpu.dtype, WASM_DTYPE);
  assert.equal(noGpu.dtype.embed_tokens, "fp32");
  assert.equal(noGpu.dtype.vision_encoder, "q8");
  assert.equal(noGpu.dtype.decoder_model_merged, "q4");
  assert.equal(noGpu.sizeMB, WASM_SIZE_MB);
  assert.equal(noGpu.reason, "no-webgpu-adapter");
  assert.equal(noGpu.doImageSplittingDefault, false);

  // WebGPU WITHOUT shader-f16 -> MUST honestly fall back to WASM
  const noF16 = selectBackendConfig({ preferredBackend: "auto", hasWebGPU: true, hasShaderF16: false });
  assert.equal(noF16.device, "wasm");
  assert.equal(noF16.dtype.embed_tokens, "fp32");
  assert.equal(noF16.sizeMB, 642.1);
  assert.equal(noF16.reason, "missing-shader-f16");

  // WebGPU WITH shader-f16 -> selects WebGPU q4f16 (319.2 MB)
  const gpuF16 = selectBackendConfig({ preferredBackend: "auto", hasWebGPU: true, hasShaderF16: true });
  assert.equal(gpuF16.device, "webgpu");
  assert.equal(gpuF16.dtype, WEBGPU_DTYPE);
  assert.equal(gpuF16.sizeMB, WEBGPU_SIZE_MB);
  assert.equal(gpuF16.reason, "webgpu-shader-f16");
  assert.equal(gpuF16.doImageSplittingDefault, true);

  // Explicit forced WASM overrides WebGPU+f16
  const forced = selectBackendConfig({ preferredBackend: "wasm", hasWebGPU: true, hasShaderF16: true });
  assert.equal(forced.device, "wasm");
  assert.equal(forced.dtype.embed_tokens, "fp32");
  assert.equal(forced.reason, "forced-wasm");
});

test("buildChatMessages and formatPromptPreview match LFM2.5-VL ChatML single-turn and multi-turn format", () => {
  const single = buildChatMessages({ prompt: "Describe the sign." });
  assert.equal(single.length, 1);
  assert.deepEqual(single[0], {
    role: "user",
    content: [{ type: "image" }, { type: "text", text: "Describe the sign." }],
  });

  const preview = formatPromptPreview(single);
  assert.equal(
    preview,
    "<|startoftext|><|im_start|>user\n<image>Describe the sign.<|im_end|>\n<|im_start|>assistant\n",
  );

  // Multi-turn keeps <image> on the first user message only
  const multi = buildChatMessages({
    systemPrompt: "Be concise.",
    history: [
      { role: "user", text: "What city is on the sign?" },
      { role: "assistant", text: "Boston Harbor." },
    ],
    prompt: "And what is the speed limit?",
  });
  assert.equal(multi.length, 4);
  assert.equal(multi[0].role, "system");
  assert.equal(Array.isArray(multi[1].content), true);
  assert.equal(multi[1].content[0].type, "image");
  assert.equal(multi[2].role, "assistant");
  assert.equal(typeof multi[3].content, "string");
  const multiPreview = formatPromptPreview(multi);
  assert.equal((multiPreview.match(/<image>/g) || []).length, 1);
});

test("cleanGeneratedText strips special tokens and computeStreamingStats calculates TTFT, tok/s, and ITL", () => {
  assert.equal(
    cleanGeneratedText("<|startoftext|><|im_start|>assistant\nA red sign.<|im_end|><|endoftext|>"),
    "A red sign.",
  );

  const stats = computeStreamingStats({
    tokenCount: 11,
    ttftMs: 500,
    totalMs: 2500,
    tokenTimestamps: [500, 700, 900, 1100, 1300, 1500, 1700, 1900, 2100, 2300, 2500],
  });
  assert.equal(stats.tokens, 11);
  assert.equal(stats.ttftMs, 500);
  assert.equal(stats.totalMs, 2500);
  assert.equal(stats.decodeMs, 2000);
  assert.equal(stats.tokensPerSec, 4.4);
  assert.equal(stats.decodeTokensPerSec, 5);
  assert.equal(stats.interTokenLatencies.length, 10);
  assert.equal(stats.medianItlMs, 200);

  const empty = computeStreamingStats({});
  assert.equal(empty.tokens, 0);
  assert.equal(empty.tokensPerSec, 0);
  assert.equal(empty.medianItlMs, null);
});

test("parseStructuredJson handles fenced and inline JSON objects safely", () => {
  const fenced = parseStructuredJson('```json\n{"subject":"cat","objects":["sofa","cat"]}\n```');
  assert.equal(fenced.ok, true);
  assert.equal(fenced.data.subject, "cat");
  assert.deepEqual(fenced.data.objects, ["sofa", "cat"]);

  const inline = parseStructuredJson('Here is the result: {"subject":"sign","visible_text":"EXIT 24B"}');
  assert.equal(inline.ok, true);
  assert.equal(inline.data.visible_text, "EXIT 24B");

  const bad = parseStructuredJson("Not valid JSON at all");
  assert.equal(bad.ok, false);
  assert.equal(bad.data, null);
});

test("evaluateAltText and formatAltTextReport enforce WCAG brevity checks and clean md/json exports", () => {
  const good = evaluateAltText(
    "ALT: Black-and-white domestic cat resting calmly on a woven gray sofa.\nLONG: A black-and-white cat sits upright on a textured sofa indoors.\nTEXT: None",
  );
  assert.equal(good.pass, true);
  assert.equal(good.withinLimit, true);
  assert.equal(good.warnings.length, 0);
  assert.equal(good.visibleText, "None");

  const redundant = evaluateAltText(
    "ALT: Image of a very long description " + "word ".repeat(30),
    { maxAltChars: 125 },
  );
  assert.equal(redundant.pass, false);
  assert.equal(redundant.withinLimit, false);
  assert.ok(redundant.warnings.some((w) => w.includes("exceeds 125")));
  assert.ok(redundant.warnings.some((w) => w.includes("Image/Photo of")));

  // Empty ALT: line must NOT steal the following LONG: line or falsely report PASS
  const emptyAlt = evaluateAltText("ALT:\nLONG: A sunlit cobblestone street.\nTEXT: None");
  assert.equal(emptyAlt.alt, "");
  assert.equal(emptyAlt.altChars, 0);
  assert.equal(emptyAlt.longDesc, "A sunlit cobblestone street.");
  assert.equal(emptyAlt.visibleText, "None");
  assert.equal(emptyAlt.withinLimit, false);
  assert.equal(emptyAlt.pass, false);
  assert.ok(emptyAlt.warnings.some((w) => w.includes("empty")));

  const md = formatAltTextReport([{ id: "obj-cat", label: "Domestic Cat", src: "media/assets/obj-cat.jpg", ...good, ms: 3200, device: "wasm" }], "md");
  assert.match(md, /# LFM2\.5-VL-450M WCAG Alt-Text Audit Report/);
  assert.match(md, /LiquidAI\/LFM2\.5-VL-450M/);
  assert.match(md, /<img src="media\/assets\/obj-cat\.jpg" alt="/);

  const parsed = JSON.parse(formatAltTextReport([{ id: "obj-cat", label: "Domestic Cat", ...good, ms: 3200, device: "wasm" }], "json"));
  assert.equal(parsed.upstreamModel, UPSTREAM_MODEL);
  assert.equal(parsed.onnxRepo, ONNX_REPO);
  assert.equal(parsed.count, 1);
  assert.equal(parsed.items[0].withinLimit, true);
  assert.equal(escapeHTML('<img src="x">'), "&lt;img src=&quot;x&quot;&gt;");
});

test("model metadata, 16-layer topology, presets, and procedural scenes are consistent", () => {
  assert.equal(UPSTREAM_MODEL, "LiquidAI/LFM2.5-VL-450M");
  assert.equal(ONNX_REPO, "onnx-community/LFM2.5-VL-450M-ONNX");
  assert.equal(LICENSE, "lfm1.0");
  assert.equal(ARCHITECTURE, "Lfm2VlForConditionalGeneration");
  assert.equal(TASK, "image-text-to-text");
  assert.equal(DECODER_LAYER_TYPES.length, 16);
  assert.equal(DECODER_LAYER_TYPES.filter((t) => t === "conv").length, 10);
  assert.equal(DECODER_LAYER_TYPES.filter((t) => t === "full_attention").length, 6);
  assert.ok(Object.keys(PROMPT_PRESETS).length >= 5);
  assert.ok(Object.keys(PROCEDURAL_SCENES).length === 4);

  // Every licensed sample photo must exist on disk and be ledgered
  const ledger = JSON.parse(fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"));
  for (const s of LICENSED_SAMPLES) {
    assert.ok(fs.existsSync(path.join(ROOT, s.path)), `missing sample asset ${s.path}`);
    assert.ok(
      ledger.entries.some((e) => e.paths.includes(s.path) && e.provenance?.kind === "licensed"),
      `${s.path} must be a licensed entry in image-provenance/ledger.json`,
    );
  }
});

test("all 5 LFM2.5-VL-450M routes enforce design tokens, pin hygiene, literal loader IDs, zero bundled media, and valid metadata", () => {
  const dir = path.join(ROOT, "models/lfm2-5-vl-450m");
  const walk = (d) => {
    const out = [];
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, ent.name);
      if (ent.isDirectory()) out.push(...walk(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walk(dir);

  // Zero bundled raster images or audio files
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(
    allFiles.filter((f) => mediaExt.test(f)),
    [],
    "models/lfm2-5-vl-450m/ must bundle zero raster images or audio files",
  );

  // Pin hygiene: every @huggingface/transformers@ occurrence MUST be exact 4.3.0 with NO trailing punctuation
  const pinRe = /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /ted\.wav/i, `${f} must not reference unledgered ted.wav`);
    for (const m of src.matchAll(pinRe)) {
      assert.equal(m[1], "4.3.0", `Invalid transformers pin token "${m[1]}" in ${path.relative(ROOT, f)}`);
    }
  }

  // Worker checks
  const workerSrc = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(workerSrc, /https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@4\.3\.0/);
  assert.match(workerSrc, /AutoProcessor\.from_pretrained\("onnx-community\/LFM2\.5-VL-450M-ONNX"/);
  assert.match(workerSrc, /AutoModelForImageTextToText\.from_pretrained\("onnx-community\/LFM2\.5-VL-450M-ONNX"/);
  assert.match(workerSrc, /shader-f16/);
  assert.match(workerSrc, /type === "dispose"/);

  // Engine dispose() terminates worker AND rejects pending promises
  const engineSrc = fs.readFileSync(path.join(dir, "lfm25vl.js"), "utf8");
  assert.match(engineSrc, /this\._rejectAll\(/);
  assert.match(engineSrc, /this\.worker\.terminate\(\)/);

  // All 5 routes structural invariants
  const routes = [
    { rel: "models/lfm2-5-vl-450m/index.html", canonical: "https://webai.show/models/lfm2-5-vl-450m/", needsCredits: true },
    { rel: "models/lfm2-5-vl-450m/basics/index.html", canonical: "https://webai.show/models/lfm2-5-vl-450m/basics/", needsCredits: true },
    { rel: "models/lfm2-5-vl-450m/practical/index.html", canonical: "https://webai.show/models/lfm2-5-vl-450m/practical/", needsCredits: true },
    { rel: "models/lfm2-5-vl-450m/wild/index.html", canonical: "https://webai.show/models/lfm2-5-vl-450m/wild/", needsCredits: false },
    { rel: "models/lfm2-5-vl-450m/multi-model/index.html", canonical: "https://webai.show/models/lfm2-5-vl-450m/multi-model/", needsCredits: true },
  ];

  for (const { rel, canonical, needsCredits } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} must use shared createModelLoader`);
    assert.match(html, /modelId:\s*"onnx-community\/LFM2\.5-VL-450M-ONNX"/, `${rel} must use literal modelId`);
    assert.match(html, /public\/styles\.css/, `${rel} must link shared styles.css`);
    assert.match(html, /status err/, `${rel} must surface errors in .status.err`);
    assert.match(html, /pagehide/, `${rel} must dispose workers on pagehide`);
    assert.match(html, /onDispose:/, `${rel} must wire createModelLoader onDispose callback`);
    if (needsCredits) {
      assert.match(html, /public\/image-credit\.js/, `${rel} displays licensed photos and must include public/image-credit.js`);
    }
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system CSS tokens only (zero raw hex)`,
      );
    }
  }

  // Basics wires Show the code with verified exact data-lines boundaries
  const basicsHtml = fs.readFileSync(path.join(dir, "basics/index.html"), "utf8");
  assert.match(basicsHtml, /lib\/show-code\.js/);
  assert.match(basicsHtml, /class="show-code"/);
  const lm = basicsHtml.match(/data-lines="(\d+)-(\d+)"/);
  assert.ok(lm, "basics/index.html must declare data-lines on show-code");
  const workerLines = workerSrc.split("\n");
  assert.match(workerLines[Number(lm[1]) - 1], /^async function runInference\(/);
  assert.equal(workerLines[Number(lm[2]) - 1].trim(), "}");

  // Multi-model wires BOTH Stage 1 (LFM2.5-VL-450M) and Stage 2 (Kokoro-82M) loaders
  const multiHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/Kokoro-82M-v1\.0-ONNX"/);
  assert.match(multiHtml, /\.button[\s\S]{0,160}min-block-size:\s*44px/);
  assert.match(engineSrc, /kokoro-text-to-speech\/worker\.js/);
  assert.match(workerSrc, /loadEpoch/);
  assert.match(workerSrc, /loadingPromise/);
  assert.match(workerSrc, /activeRequestedBackend/);

  // Validate conformance.json & acceptance.json & _questions.json (when present)
  const conf = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  const acc = JSON.parse(fs.readFileSync(path.join(dir, "acceptance.json"), "utf8"));
  assert.equal(acc.slug, "lfm2-5-vl-450m");
  assert.equal(acc.rungs.length, 5);
  assert.equal(acc.rungs[0].inside, true);
  assert.deepEqual(acc.stages, [
    "onnx-community/LFM2.5-VL-450M-ONNX",
    "onnx-community/Kokoro-82M-v1.0-ONNX",
  ]);

  const qPath = path.join(dir, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
  }
});

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() { return terminated; },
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
      for (const fn of listeners.get(type) || []) fn(payload);
    },
  };
}

test("Lfm25VlEngine terminates worker on error/messageerror so Retry spawns a clean worker, and coalesces concurrent load()", async () => {
  const spawned = [];
  const engine = new Lfm25VlEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  // Concurrent loads for "auto" coalesce to ONE worker load message
  const p1 = engine.load(null, { backend: "auto" });
  const p2 = engine.load(null, { backend: "auto" });
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  // Worker crashes with "error" -> terminates worker, clears ready, rejects both promises
  spawned[0].emit("error", { message: "WASM init boom" });
  await assert.rejects(p1, /WASM init boom/);
  await assert.rejects(p2, /WASM init boom/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.worker, null);
  assert.equal(engine.ready, false);

  // Retry spawns a fresh worker and resolves cleanly (simulating WebGPU -> WASM auto fallback)
  const retryP = engine.load(null, { backend: "auto" });
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtypeLabel: "embed:fp32 · vision:q8 · decoder:q4",
      sizeMB: 642.1,
      reason: "no-webgpu-adapter",
      doImageSplittingDefault: false,
    },
  });
  const info = await retryP;
  assert.equal(info.device, "wasm");
  assert.equal(engine.ready, true);

  // Subsequent "auto" load reuses ready instance with ZERO extra worker messages
  const reused = await engine.load(null, { backend: "auto" });
  assert.equal(reused.device, "wasm");
  assert.equal(spawned[1].posted.filter((m) => m.type === "load").length, 1);

  // Worker "messageerror" during active generation terminates worker & rejects cleanly
  const genP = engine.generate({ image: "data:image/png;base64,AA==", prompt: "hi" });
  spawned[1].emit("messageerror", {});
  await assert.rejects(genP, /unreadable message/);
  assert.equal(spawned[1].terminated, true);
  assert.equal(engine.worker, null);
  assert.equal(engine.ready, false);
});

test("KokoroTtsStage coalesces concurrent load() calls and recovers cleanly from worker error/messageerror", async () => {
  const spawned = [];
  const stage = new KokoroTtsStage({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  // Two concurrent load() calls post ONLY ONE { type: "load" } message
  const l1 = stage.load();
  const l2 = stage.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  // Worker crashes -> terminates worker, clears ready, rejects both
  spawned[0].emit("error", { message: "Kokoro worker failed" });
  await assert.rejects(l1, /Kokoro worker failed/);
  await assert.rejects(l2, /Kokoro worker failed/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(stage.worker, null);
  assert.equal(stage.ready, false);

  // Retry spawns worker #2 and resolves
  const retry = stage.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", voices: [{ id: "af_heart", name: "Heart" }] },
  });
  const info = await retry;
  assert.equal(info.device, "wasm");
  assert.equal(info.voices.length, 1);

  // Subsequent load() when ready sends ZERO extra messages
  await stage.load();
  assert.equal(spawned[1].posted.filter((m) => m.type === "load").length, 1);

  // Worker "messageerror" during speak() terminates worker & rejects pending speak Promise
  const sp = stage.speak("Hello world", "af_heart", 1.0);
  spawned[1].emit("messageerror", {});
  await assert.rejects(sp, /unreadable message/);
  assert.equal(spawned[1].terminated, true);
  assert.equal(stage.worker, null);
  assert.equal(stage.ready, false);
});
