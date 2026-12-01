// Unit, lifecycle, PP-OCRv5 Stage 1 client, CSV/JSON/MD safety, zero-raster provenance,
// vm.Script-balanced show-code, and static-contract tests for models/qwen3-5-0-8b/
// (Qwen3.5-0.8B WebGPU VLM + PP-OCRv5 Mobile CPU WASM multi-model pipeline).
// Browser-free, network-free, Node 22+ only.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  ARCHITECTURE,
  buildChatMessages,
  buildOcrGroundedPrompt,
  CATALOGUE_SIZE_MB,
  classifyLayerTopology,
  COMBINED_PIPELINE_MB,
  compareRawVsGroundedExtraction,
  computeBoundedDimensions,
  computeRepetitionStats,
  computeTextOverlapMetrics,
  computeVisionTokenBudget,
  CONFIG_AND_TOKENIZER_BYTES,
  DEFAULT_REPETITION_PENALTY,
  detectWebGpuRequirementNote,
  escapeCsvCell,
  extractStructuredJson,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  FP16_SIZE_MB,
  FP32_SIZE_MB,
  FULL_ATTENTION_INTERVAL,
  HEAD_DIM,
  HIDDEN_SIZE,
  LAYER_TYPES,
  LICENSE_NAME,
  MAX_POSITION_EMBEDDINGS,
  MODEL_TYPE,
  NAME,
  NUM_ATTENTION_HEADS,
  NUM_KEY_VALUE_HEADS,
  NUM_LAYERS,
  ONNX_REPO,
  OVERVIEW_PRESET_PROMPTS,
  PP_OCR_DET_REPO,
  PP_OCR_REC_REPO,
  PP_OCR_SIZE_MB,
  PRACTICAL_SCHEMAS,
  Q4_SIZE_MB,
  Q4_TOTAL_BYTES,
  Q4F16_SIZE_MB,
  Q4F16_TOTAL_BYTES,
  Q8_SIZE_MB,
  SCENE_CATALOG,
  SLUG,
  splitThinkingOutput,
  TASK,
  TEXT_ONLY_STARTERS,
  UPSTREAM_MODEL,
  validateImageDimensions,
  VISION_DEPTH,
  VISION_PATCH_SIZE,
  VISION_SPATIAL_MERGE_SIZE,
  VISION_STRIDE_PX,
  VOCAB_SIZE,
  WEBGPU_CONSTRAINT_NOTE,
} from "../models/qwen3-5-0-8b/qwen35-core.mjs";
import { PpOcrStageClient, Qwen35Engine } from "../models/qwen3-5-0-8b/qwen35.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/qwen3-5-0-8b");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function blankNonScript(src) {
  const keep = new Uint8Array(src.length);
  const re = /<script\b[^>]*>([\s\S]*?)<\/script\s*>/gi;
  let m;
  while ((m = re.exec(src))) {
    if (m[1].length === 0) continue;
    const start = m.index + m[0].indexOf(m[1]);
    for (let i = start; i < start + m[1].length; i++) keep[i] = 1;
  }
  return src.split("").map((ch, i) => (keep[i] || ch === "\n" ? ch : " ")).join("");
}

function blankStringsAndComments(src) {
  const out = src.split("");
  const n = src.length;
  let i = 0;
  while (i < n) {
    const ch = src[i];
    if (ch === "/" && src[i + 1] === "/") {
      while (i < n && src[i] !== "\n") out[i++] = " ";
    } else if (ch === "/" && src[i + 1] === "*") {
      while (i < n && !(src[i] === "*" && src[i + 1] === "/")) {
        if (src[i] !== "\n") out[i] = " ";
        i++;
      }
      for (let k = 0; k < 2 && i < n; k++, i++) if (src[i] !== "\n") out[i] = " ";
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const quote = ch;
      i++;
      while (i < n && src[i] !== quote) {
        if (quote !== "`" && src[i] === "\n") break;
        if (src[i] !== "\n") out[i] = " ";
        i++;
        if (src[i - 1] === "\\" && i < n) {
          if (src[i] !== "\n") out[i] = " ";
          i++;
        }
      }
      i++;
    } else {
      i++;
    }
  }
  return out.join("");
}

function createFakeWorker() {
  const listeners = new Map();
  return {
    posted: [],
    terminated: false,
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      listeners.get(type)?.delete(fn);
    },
    postMessage(msg, transfer = []) {
      this.posted.push({ msg, transfer });
    },
    terminate() {
      this.terminated = true;
    },
    emit(type, evt) {
      for (const fn of listeners.get(type) || []) fn(evt);
    },
  };
}

test("verified Qwen3.5-0.8B HF Hub constants, hybrid architecture, and zero-person starter scenes", () => {
  assert.equal(SLUG, "qwen3-5-0-8b");
  assert.equal(NAME, "Qwen3.5-0.8B");
  assert.equal(UPSTREAM_MODEL, "Qwen/Qwen3.5-0.8B");
  assert.equal(ONNX_REPO, "onnx-community/Qwen3.5-0.8B-ONNX");
  assert.equal(TASK, "image-text-to-text");
  assert.equal(ARCHITECTURE, "Qwen3_5ForConditionalGeneration");
  assert.equal(MODEL_TYPE, "qwen3_5");
  assert.equal(LICENSE_NAME, "Apache-2.0");

  assert.equal(CONFIG_AND_TOKENIZER_BYTES, 19240913);
  assert.equal(Q4F16_TOTAL_BYTES, 666079025);
  assert.equal(Q4F16_SIZE_MB, 666.1);
  assert.equal(CATALOGUE_SIZE_MB, 666.1);
  assert.equal(Q4_TOTAL_BYTES, 736893063);
  assert.equal(Q4_SIZE_MB, 736.9);
  assert.equal(Q8_SIZE_MB, 1310.25);
  assert.equal(FP16_SIZE_MB, 2239.5);
  assert.equal(FP32_SIZE_MB, 4451.0);

  assert.equal(PP_OCR_DET_REPO, "PaddlePaddle/PP-OCRv5_mobile_det_onnx");
  assert.equal(PP_OCR_REC_REPO, "PaddlePaddle/PP-OCRv5_mobile_rec_onnx");
  assert.equal(PP_OCR_SIZE_MB, 21.5);
  assert.equal(COMBINED_PIPELINE_MB, 687.6);

  assert.equal(NUM_LAYERS, 24);
  assert.equal(FULL_ATTENTION_INTERVAL, 4);
  assert.equal(HIDDEN_SIZE, 1024);
  assert.equal(NUM_ATTENTION_HEADS, 8);
  assert.equal(NUM_KEY_VALUE_HEADS, 2);
  assert.equal(HEAD_DIM, 256);
  assert.equal(VOCAB_SIZE, 248320);
  assert.equal(MAX_POSITION_EMBEDDINGS, 262144);
  assert.equal(VISION_DEPTH, 12);
  assert.equal(VISION_PATCH_SIZE, 16);
  assert.equal(VISION_SPATIAL_MERGE_SIZE, 2);
  assert.equal(VISION_STRIDE_PX, 32);
  assert.equal(DEFAULT_REPETITION_PENALTY, 1.15);
  assert.match(WEBGPU_CONSTRAINT_NOTE, /GatherBlockQuantized\(1\)/);

  const topo = classifyLayerTopology(LAYER_TYPES);
  assert.equal(topo.total, 24);
  assert.equal(topo.linearCount, 18);
  assert.equal(topo.fullCount, 6);
  assert.equal(topo.linearPct, 75);
  assert.equal(topo.fullPct, 25);
  assert.equal(topo.kvCacheReductionRatio, 4);

  const assetScenes = SCENE_CATALOG.filter((s) => s.kind === "asset");
  assert.deepEqual(
    assetScenes.map((s) => s.assetFile).sort(),
    ["bicycle-object.webp", "city-street.webp", "obj-river.webp", "statistics-chart.webp"],
  );
  for (const s of assetScenes) {
    assert.equal(fs.existsSync(path.join(ROOT, "media/assets", s.assetFile)), true);
  }
  assert.ok(OVERVIEW_PRESET_PROMPTS.length >= 4);
  assert.ok(TEXT_ONLY_STARTERS.length >= 3);
  assert.ok(PRACTICAL_SCHEMAS.length >= 3);
});

test("thinking splitter, vision budget, ChatML builder, JSON parser, overlap metrics, and OCR cross-verification", () => {
  const t1 = splitThinkingOutput("<think>Step 1: check bars.</think>\nQ4 peaks at $215k.");
  assert.equal(t1.thinking, "Step 1: check bars.");
  assert.equal(t1.answer, "Q4 peaks at $215k.");
  assert.equal(t1.inThinkingBlock, false);

  const t2 = splitThinkingOutput("<think>Still reasoning...");
  assert.equal(t2.inThinkingBlock, true);
  assert.equal(t2.answer, "");

  assert.equal(validateImageDimensions(0, 384).ok, false);
  assert.equal(validateImageDimensions(640, 480).ok, true);
  const bounded = computeBoundedDimensions(1600, 1200, 384, 32);
  assert.equal(bounded.width, 384);
  assert.equal(bounded.height, 288);

  const budget = computeVisionTokenBudget(384, 288);
  assert.equal(budget.gridW, 24);
  assert.equal(budget.gridH, 18);
  assert.equal(budget.mergedW, 12);
  assert.equal(budget.mergedH, 9);
  assert.equal(budget.visionTokens, 108);

  const mmMsgs = buildChatMessages({
    systemPrompt: "Be concise.",
    userPrompt: "Read the receipt.",
    hasImage: true,
  });
  assert.equal(mmMsgs.length, 2);
  assert.deepEqual(mmMsgs[1].content, [
    { type: "image" },
    { type: "text", text: "Read the receipt." },
  ]);

  const txtMsgs = buildChatMessages({
    userPrompt: "Explain DeltaNet.",
    hasImage: false,
  });
  assert.equal(txtMsgs.length, 1);
  assert.equal(txtMsgs[0].content, "Explain DeltaNet.");

  const parsed = extractStructuredJson('Here is the record:\n```json\n{"total": "$15.50", "ok": true}\n```');
  assert.equal(parsed.ok, true);
  assert.equal(parsed.data.total, "$15.50");
  assert.equal(extractStructuredJson("plain prose only").ok, false);

  const repLoop = computeRepetitionStats("the cat sat the cat sat the cat sat the cat sat");
  assert.ok(repLoop.repeatedTrigrams > 0 && repLoop.uniqueTrigramRatio < 0.6);

  const ov = computeTextOverlapMetrics("Northside coffee total $15.50", "Northside coffee total $15.50");
  assert.equal(ov.exactMatch, true);
  assert.equal(ov.jaccard, 1);

  const ocrLines = [
    { text: "NORTHSIDE COFFEE ROASTERS", recScore: 0.99, box: { x0: 50, y0: 44, x1: 480, y1: 78 } },
    { text: "TOTAL DUE $15.50", recScore: 0.98, box: { x0: 50, y0: 430, x1: 480, y1: 465 } },
  ];
  const groundedPrompt = buildOcrGroundedPrompt(ocrLines);
  assert.match(groundedPrompt, /NORTHSIDE COFFEE ROASTERS/);
  assert.match(groundedPrompt, /TOTAL DUE \$15\.50/);

  const cmp = compareRawVsGroundedExtraction({
    rawText: '{"vendor": "Northside Coffee", "total": "$14.00"}',
    groundedText: '{"document_title": "NORTHSIDE COFFEE ROASTERS", "total_or_peak": "$15.50"}',
    ocrLines,
  });
  assert.equal(cmp.rawJsonValid, true);
  assert.equal(cmp.groundedJsonValid, true);
  assert.ok(cmp.groundedRecall > cmp.rawRecall);

  const note = detectWebGpuRequirementNote("GatherBlockQuantized(1) unsupported");
  assert.equal(note.requiresWebGPU, true);
  assert.equal(note.isGatherBlock, true);
});

test("OWASP formula-safe RFC 4180 CSV, JSON, and Markdown exports", () => {
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell(" +SUM(A1)"), "' +SUM(A1)");
  assert.equal(escapeCsvCell("\t@evil"), "'\t@evil");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const csv = formatExportCsv(
    [{ id: "r1", extractedOutput: "=HYPERLINK(\"x\")" }],
    ["id", "extractedOutput"],
  );
  assert.match(csv, /^id,extractedOutput\r\nr1,"'=HYPERLINK\(""x""\)"\r\n$/);

  const json = JSON.parse(formatExportJson({ records: [] }));
  assert.equal(json.upstreamModel, "Qwen/Qwen3.5-0.8B");
  assert.equal(json.onnxRepo, "onnx-community/Qwen3.5-0.8B-ONNX");
  assert.equal(json.license, "Apache-2.0");

  const md = formatExportMarkdown([{ label: "Coffee Receipt", output: "$15.50" }], {
    title: "Batch Report",
  });
  assert.match(md, /^# Batch Report/);
  assert.match(md, /Coffee Receipt/);
});

test("Qwen35Engine and PpOcrStageClient enforce coalesced load, FIFO, streaming callbacks, stop, and err.isDisposed", async () => {
  const spawned = [];
  const engine = new Qwen35Engine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "load").length, 1);

  spawned[0].emit("error", { message: "WebGPU adapter lost" });
  await assert.rejects(l1, /WebGPU adapter lost/);
  await assert.rejects(l2, /WebGPU adapter lost/);
  assert.equal(spawned[0].terminated, true);

  const retry = engine.load();
  const loadMsg = spawned[1].posted.find((x) => x.msg.type === "load");
  spawned[1].emit("message", {
    data: {
      type: "ready",
      device: "webgpu",
      dtype: "q4f16",
      hasF16: true,
      sizeMB: 666.1,
      sessions: ["embed_tokens", "vision_encoder", "decoder_model_merged"],
      loadId: loadMsg.msg.loadId,
    },
  });
  const info = await retry;
  assert.equal(info.dtype, "q4f16");
  assert.equal(info.sizeMB, 666.1);

  const prefillSeen = [];
  const tokensSeen = [];
  const g1 = engine.generate(
    {
      messages: [{ role: "user", content: "Hello" }],
      rgbaBuffer: new Uint8ClampedArray(16).buffer,
      width: 2,
      height: 2,
    },
    {
      onPrefill: (p) => prefillSeen.push(p),
      onToken: (t) => tokensSeen.push(t),
    },
  );
  const g2 = engine.generate({ messages: [{ role: "user", content: "Queued turn" }] });
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "generate").length, 1);

  const job1 = spawned[1].posted.find((x) => x.msg.type === "generate");
  spawned[1].emit("message", { data: { type: "prefill", id: job1.msg.id, visionTokens: 64, textTokens: 12 } });
  spawned[1].emit("message", { data: { type: "token", id: job1.msg.id, chunk: "Hi", answer: "Hi", tokenCount: 1 } });
  engine.stop(job1.msg.id);
  assert.equal(spawned[1].posted.some((x) => x.msg.type === "stop" && x.msg.id === job1.msg.id), true);

  spawned[1].emit("message", {
    data: {
      type: "result",
      id: job1.msg.id,
      answer: "Hi there",
      generatedTokens: 2,
      visionTokens: 64,
      nanCount: 0,
      ms: 420,
      tokPerSec: 32.1,
    },
  });
  const res1 = await g1;
  assert.equal(res1.answer, "Hi there");
  assert.equal(prefillSeen.length, 1);
  assert.equal(tokensSeen.length, 1);
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "generate").length, 2);

  engine.dispose("Released cleanly");
  await assert.rejects(g2, (err) => err?.isDisposed === true);
  assert.equal(spawned[1].terminated, true);

  // Stage 1 PP-OCRv5 client test
  const ocrWorkers = [];
  const ocr = new PpOcrStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      ocrWorkers.push(w);
      return w;
    },
  });
  const ol = ocr.load();
  ocrWorkers[0].emit("message", { data: { type: "ready", device: "wasm", dictSize: 18383 } });
  const oInfo = await ol;
  assert.equal(oInfo.dictSize, 18383);

  const recP = ocr.recognize({ fakeBitmap: true }, { limit: 960 });
  const recJob = ocrWorkers[0].posted.find((x) => x.msg.type === "run");
  ocrWorkers[0].emit("message", {
    data: { type: "result", id: recJob.msg.id, lines: [{ text: "TOTAL $15.50", recScore: 0.99 }], totalMs: 910 },
  });
  const recRes = await recP;
  assert.equal(recRes.lines[0].text, "TOTAL $15.50");
  ocr.dispose("Done");
  assert.equal(ocrWorkers[0].terminated, true);
});

test("all 5 routes, worker, css, and metadata satisfy zero-raster provenance, safe DOM, 4.3.2 worker-only pin, vm.Script show-code, >=44px targets, and schemas", () => {
  const walkFiles = (d) => {
    const out = [];
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, ent.name);
      if (ent.isDirectory()) out.push(...walkFiles(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walkFiles(MODEL_DIR);

  // Zero raster or audio binaries committed inside models/qwen3-5-0-8b/
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  for (const f of allFiles) {
    if (!/\.(js|mjs|html|json|css)$/.test(f)) continue;
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    // Zero trailing punctuation after @huggingface/transformers@X.Y.Z anywhere
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@[0-9]+\.[0-9]+\.[0-9]+[.,;:!?)]/,
      `${rel} must have no punctuation after pin`,
    );

    const pinRe = /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
    const matches = [...src.matchAll(pinRe)];
    if (rel === "models/qwen3-5-0-8b/worker.js") {
      assert.equal(matches.length, 1, "worker.js must have exactly one 4.3.2 pin");
      assert.equal(matches[0][1], "4.3.2", "worker.js must pin 4.3.2");
    } else {
      assert.equal(
        matches.length,
        0,
        `${rel} must not contain @huggingface/transformers@... pin (keep pin strictly inside worker.js)`,
      );
    }

    assert.doesNotMatch(src, /\b999px\b|\b9999px\b/, `${rel} zero 999px pill soup`);
    assert.doesNotMatch(src, /--(?:ok|err)\b/, `${rel} zero --ok/--err`);

    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} zero raw hex`);
      assert.doesNotMatch(src, /\bdashed\b/, `${rel} zero dashed borders`);
      assert.match(src, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
      assert.match(src, /min-block-size:\s*44px/);
      assert.match(src, /min-inline-size:\s*44px/);
      continue;
    }

    if (!/\.(js|mjs|html)$/.test(f)) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(
      src,
      /(?:color|background|fillStyle|strokeStyle)\s*[:=]\s*["']#[0-9a-fA-F]{3,8}["']/,
      `${rel} zero raw hex paint colors`,
    );

    const scan = blankStringsAndComments(f.endsWith(".html") ? blankNonScript(src) : src);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(scan);
      assert.equal(m, null, `${rel} matched NON_LITERAL_STAGE_PATTERNS: ${m?.[0]}`);
    }
  }

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@4\.3\.2/);
  assert.match(workerSrc, /AutoProcessor\.from_pretrained\(\s*"onnx-community\/Qwen3\.5-0\.8B-ONNX"/);
  assert.match(workerSrc, /ModelClass\.from_pretrained\(\s*"onnx-community\/Qwen3\.5-0\.8B-ONNX"/);
  assert.match(workerSrc, /Qwen3_5ForConditionalGeneration/);
  assert.match(workerSrc, /prefetchModel/);
  assert.match(workerSrc, /repetition_penalty/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.equal((workerSrc.match(/disposeEpoch \+= 1/g) || []).length, 1);

  const routes = [
    { rel: "models/qwen3-5-0-8b/index.html", canonical: "https://webai.show/models/qwen3-5-0-8b/" },
    { rel: "models/qwen3-5-0-8b/basics/index.html", canonical: "https://webai.show/models/qwen3-5-0-8b/basics/" },
    { rel: "models/qwen3-5-0-8b/practical/index.html", canonical: "https://webai.show/models/qwen3-5-0-8b/practical/" },
    { rel: "models/qwen3-5-0-8b/wild/index.html", canonical: "https://webai.show/models/qwen3-5-0-8b/wild/" },
    { rel: "models/qwen3-5-0-8b/multi-model/index.html", canonical: "https://webai.show/models/qwen3-5-0-8b/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical`);
    assert.match(html, /<main[\s>]/, `${rel} <main>`);
    assert.match(html, /class="crumbs"/, `${rel} .crumbs`);
    assert.match(html, /class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /class="q35-notice"/, `${rel} WebGPU requirement notice`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(html, /modelId:\s*"onnx-community\/Qwen3\.5-0\.8B-ONNX"/, `${rel} literal modelId`);
    assert.match(html, /requiresWebGPU:\s*true/, `${rel} requiresWebGPU: true`);
    assert.match(html, /public\/styles\.css/, `${rel} public/styles.css`);
    assert.match(html, /qwen35\.css/, `${rel} qwen35.css`);
    assert.match(html, /clearInputError\(/, `${rel} clearInputError()`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} .status.err`);
    assert.match(
      html,
      /finally\s*\{[\s\S]*readingFile = false[\s\S]*syncControls\(\)/,
      `${rel} handleFiles try/finally`,
    );
    assert.match(html, /onDispose:/, `${rel} onDispose`);
    assert.match(html, /pagehide/, `${rel} pagehide`);

    const panels = [
      ...html.matchAll(
        /<details class="show-code"[^>]+data-src="([^"]+)"[^>]+data-lines="(\d+)-(\d+)"/g,
      ),
    ];
    assert.ok(panels.length >= 1, `${rel} must have show-code panel`);
    const routeDir = path.dirname(path.join(ROOT, rel));
    for (const [, src, startStr, endStr] of panels) {
      const targetPath = path.resolve(routeDir, src);
      assert.equal(fs.existsSync(targetPath), true, `${rel} missing data-src ${src}`);
      const lines = fs.readFileSync(targetPath, "utf8").split("\n");
      const start = Number(startStr);
      const end = Number(endStr);
      assert.ok(start >= 1 && end <= lines.length && start < end, `${rel} valid line bounds`);
      const snippet = lines.slice(start - 1, end).join("\n").replace(/^\s*export\s+/, "");
      assert.doesNotThrow(
        () => new vm.Script(snippet),
        `${rel} show-code snippet ${src}:${start}-${end} must parse cleanly with vm.Script`,
      );
    }
  }

  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /<div data-model-pack><\/div>/);
  assert.match(multiHtml, /<div class="stage-cards">/);
  assert.match(multiHtml, /tuckIndividual:\s*true/);
  assert.equal((multiHtml.match(/group:\s*false/g) || []).length, 2);
  assert.match(multiHtml, /label:\s*"Stage 1 · PP-OCRv5 Mobile"/);
  assert.match(multiHtml, /label:\s*"Stage 2 · Qwen3\.5-0\.8B"/);
  assert.match(multiHtml, /s1ReleasedAt = -Infinity/);
  assert.match(multiHtml, /s2ReleasedAt = -Infinity/);
  assert.match(multiHtml, /sibSnap\.state === "released"/);
  assert.match(multiHtml, /modelId:\s*"PaddlePaddle\/PP-OCRv5_mobile_det_onnx"/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});
