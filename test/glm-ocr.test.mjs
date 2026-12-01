// Unit, worker lifecycle, pure-JS Math AST, semantic chunk search, OWASP CSV/Markdown/JSON safety,
// vm.Script-balanced show-code, zero-raster provenance, and static-contract tests for models/glm-ocr/.
// Browser-free, network-free, Node 22+ only.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  ARCHITECTURE,
  BGE_DEVICE,
  BGE_DIM,
  BGE_DTYPE,
  BGE_EXACT_SIZE_MB,
  BGE_LICENSE,
  BGE_ONNX_REPO,
  BGE_QUERY_PREFIX,
  BGE_SIZE_MB,
  BGE_TASK,
  BGE_UPSTREAM_MODEL,
  BGE_WASM_TOTAL_BYTES,
  CATALOGUE_SIZE_MB,
  chunkOcrDocumentForSearch,
  COMBINED_PIPELINE_MB,
  computeBoundedDimensions,
  computeCharacterErrorRate,
  computeTokenJaccard,
  CONFIG_AND_TOKENIZER_BYTES,
  CORE_OVERVIEW_PLATE_IDS,
  cropRectToPixels,
  DECODER_ATTN_HEADS,
  DECODER_HIDDEN_SIZE,
  DECODER_KV_HEADS,
  DECODER_LAYERS,
  DEFAULT_SEARCH_QUERIES,
  DOCUMENT_PLATES,
  dotCosine,
  escapeCsvCell,
  evaluateLegibilityAuditRow,
  extractInlineSegments,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  formatMathPlainText,
  formatTableAsCsv,
  formatTableAsMarkdown,
  getDocumentPlate,
  getTaskPrefix,
  IMAGE_PROCESSOR_CLASS,
  l2Norm,
  LICENSE_NAME,
  MODEL_TYPE,
  NAME,
  normalizeCropRect,
  ONNX_REPO,
  parseHtmlTableBlock,
  parseLatexToAst,
  parseOcrDocument,
  PERTURBATION_SPECS,
  PLATE_HEIGHT,
  PLATE_WIDTH,
  PRACTICAL_EXTRA_IDS,
  PRACTICAL_STARTER_IDS,
  PROCESSOR_CLASS,
  Q4_CATALOGUE_SIZE_MB,
  Q4_DECODER_BYTES,
  Q4_EMBED_BYTES,
  Q4_SIZE_MB,
  Q4_TOTAL_BYTES,
  Q4_VISION_BYTES,
  Q4F16_DECODER_BYTES,
  Q4F16_EMBED_BYTES,
  Q4F16_SIZE_MB,
  Q4F16_TOTAL_BYTES,
  Q4F16_VISION_BYTES,
  rankSemanticChunks,
  SESSION_BREAKDOWN_Q4F16,
  SLUG,
  TASK,
  TASK_PREFIXES,
  UPSTREAM_MODEL,
  validateImageDimensions,
  VISION_HIDDEN_SIZE,
  VISION_LAYERS,
  VISION_MERGE_SIZE,
  VISION_OUT_HIDDEN_SIZE,
  VISION_PATCH_SIZE,
  VOCAB_SIZE,
} from "../models/glm-ocr/glm-core.mjs";
import { BgeSmallEngine, GlmOcrEngine } from "../models/glm-ocr/glm.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/glm-ocr");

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

test("verified GLM-OCR & BGE metadata, exact HF blob byte sizes, and procedural plate registry", () => {
  assert.equal(SLUG, "glm-ocr");
  assert.equal(NAME, "GLM-OCR");
  assert.equal(UPSTREAM_MODEL, "zai-org/GLM-OCR");
  assert.equal(ONNX_REPO, "onnx-community/GLM-OCR-ONNX");
  assert.equal(TASK, "image-text-to-text");
  assert.equal(ARCHITECTURE, "GlmOcrForConditionalGeneration");
  assert.equal(MODEL_TYPE, "glm_ocr");
  assert.equal(PROCESSOR_CLASS, "Glm46VProcessor");
  assert.equal(IMAGE_PROCESSOR_CLASS, "Glm46VImageProcessor");
  assert.equal(LICENSE_NAME, "MIT");

  assert.equal(VISION_LAYERS, 24);
  assert.equal(VISION_HIDDEN_SIZE, 1024);
  assert.equal(VISION_OUT_HIDDEN_SIZE, 1536);
  assert.equal(VISION_PATCH_SIZE, 14);
  assert.equal(VISION_MERGE_SIZE, 2);
  assert.equal(DECODER_LAYERS, 16);
  assert.equal(DECODER_HIDDEN_SIZE, 1536);
  assert.equal(DECODER_ATTN_HEADS, 16);
  assert.equal(DECODER_KV_HEADS, 8);
  assert.equal(VOCAB_SIZE, 59392);

  assert.equal(CONFIG_AND_TOKENIZER_BYTES, 5430463);
  assert.equal(Q4F16_VISION_BYTES, 262746559);
  assert.equal(Q4F16_EMBED_BYTES, 52741156);
  assert.equal(Q4F16_DECODER_BYTES, 337222630);
  assert.equal(Q4F16_TOTAL_BYTES, 658140808);
  assert.equal(Q4F16_SIZE_MB, 658.14);
  assert.equal(CATALOGUE_SIZE_MB, 658.1);

  assert.equal(Q4_VISION_BYTES, 304972537);
  assert.equal(Q4_EMBED_BYTES, 58442582);
  assert.equal(Q4_DECODER_BYTES, 373531116);
  assert.equal(Q4_TOTAL_BYTES, 742376698);
  assert.equal(Q4_SIZE_MB, 742.38);
  assert.equal(Q4_CATALOGUE_SIZE_MB, 742.4);
  assert.equal(SESSION_BREAKDOWN_Q4F16.length, 4);

  assert.equal(BGE_UPSTREAM_MODEL, "BAAI/bge-small-en-v1.5");
  assert.equal(BGE_ONNX_REPO, "Xenova/bge-small-en-v1.5");
  assert.equal(BGE_TASK, "feature-extraction");
  assert.equal(BGE_DIM, 384);
  assert.equal(BGE_DTYPE, "q8");
  assert.equal(BGE_DEVICE, "wasm");
  assert.equal(BGE_LICENSE, "MIT");
  assert.equal(BGE_WASM_TOTAL_BYTES, 34727670);
  assert.equal(BGE_SIZE_MB, 34.7);
  assert.equal(BGE_EXACT_SIZE_MB, 34.73);
  assert.equal(COMBINED_PIPELINE_MB, 692.8);
  assert.match(BGE_QUERY_PREFIX, /Represent this sentence/);

  assert.equal(PLATE_WIDTH, 960);
  assert.equal(PLATE_HEIGHT, 640);
  assert.equal(TASK_PREFIXES.length, 3);
  assert.equal(getTaskPrefix("text").prompt, "Text Recognition:");
  assert.equal(getTaskPrefix("formula").prompt, "Formula Recognition:");
  assert.equal(getTaskPrefix("table").prompt, "Table Recognition:");
  assert.equal(DOCUMENT_PLATES.length, 6);
  assert.equal(CORE_OVERVIEW_PLATE_IDS.length, 4);
  assert.equal(PRACTICAL_STARTER_IDS.length, 4);
  assert.equal(PRACTICAL_EXTRA_IDS.length, 2);
  assert.equal(PERTURBATION_SPECS.length, 5);
  assert.ok(DEFAULT_SEARCH_QUERIES.length >= 3);
  assert.equal(getDocumentPlate("api-spec-memo").id, "api-spec-memo");
});

test("crop geometry, Markdown/LaTeX/HTML-table parser, pure-JS Math AST, CER/Jaccard, and semantic chunk search", () => {
  const norm = normalizeCropRect({ x: 0.9, y: 0.8, w: -0.5, h: -0.3 });
  assert.ok(norm.x >= 0 && norm.y >= 0 && norm.x + norm.w <= 1 && norm.y + norm.h <= 1);
  const px = cropRectToPixels({ x: 0.1, y: 0.2, w: 0.5, h: 0.4 }, 960, 640);
  assert.deepEqual(px, { sx: 96, sy: 128, sw: 480, sh: 256 });

  const sampleDoc = [
    "# 1. Zero-Egress Boundary",
    "Roots obey $ax^2 + bx + c = 0$ inside the browser.",
    "$$",
    "x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}",
    "$$",
    "<table><tr><th>Layer</th><th>Complexity</th></tr><tr><td>Self-Attention</td><td>O(n^2 d)</td></tr></table>",
    "",
    "| Region | Uptime |",
    "| --- | --- |",
    "| EU-West | 99.99% |",
  ].join("\n");

  const parsed = parseOcrDocument(sampleDoc);
  assert.equal(parsed.headings.length, 1);
  assert.equal(parsed.tables.length, 2);
  assert.ok(parsed.equations.length >= 1);
  assert.deepEqual(parsed.tables[0].headers, ["Layer", "Complexity"]);
  assert.deepEqual(parsed.tables[0].rows, [["Self-Attention", "O(n^2 d)"]]);
  assert.deepEqual(parsed.tables[1].headers, ["Region", "Uptime"]);

  const htmlTbl = parseHtmlTableBlock("<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>");
  assert.deepEqual(htmlTbl, { headers: ["A", "B"], rows: [["1", "2"]] });
  assert.match(formatTableAsMarkdown(["A", "B"], [["1", "2"]]), /\| A \| B \|/);

  const segs = extractInlineSegments("Energy $E=mc^2$ holds.");
  assert.equal(segs.filter((s) => s.type === "math").length, 1);

  const ast = parseLatexToAst("\\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}");
  const plain = formatMathPlainText(ast);
  assert.match(plain, /√/);
  assert.match(plain, /\//);

  const identical = computeCharacterErrorRate("Hello world", "Hello   world");
  assert.equal(identical.cer, 0);
  assert.equal(identical.stability, 1);
  const diff = computeCharacterErrorRate("Self-Attention O(n^2 d)", "Self-Attention O(n d)");
  assert.ok(diff.cer > 0 && diff.stability > 0.7 && diff.stability < 1);
  assert.ok(computeTokenJaccard("alpha beta gamma", "alpha beta delta") > 0.4);

  const auditRow = evaluateLegibilityAuditRow("Hello world", {
    id: "rotate-skew",
    label: "Rotated (+6°)",
    taskMode: "text",
    ms: 1200,
    tokPerSec: 45.2,
    generatedTokens: 40,
    nanCount: 0,
    text: "Hello world!",
  });
  assert.equal(auditRow.nanCount, 0);
  assert.ok(auditRow.stability > 0.85);

  const chunks = chunkOcrDocumentForSearch(sampleDoc, { docLabel: "Spec" });
  assert.ok(chunks.length >= 4);
  assert.equal(chunks.some((c) => c.kind === "table"), true);
  assert.equal(chunks.some((c) => c.kind === "equation"), true);

  assert.equal(l2Norm([3, 4]), 5);
  assert.ok(Math.abs(dotCosine([1, 0], [1, 0]) - 1) < 1e-6);
  const ranked = rankSemanticChunks([1, 0], [
    { id: "c1", heading: "Low", embedding: [0, 1] },
    { id: "c2", heading: "High", embedding: [0.95, 0.31] },
  ]);
  assert.equal(ranked[0].id, "c2");
  assert.equal(ranked[0].rank, 1);
});

test("image guards and OWASP formula-safe CSV, Markdown, and JSON exporters", () => {
  assert.equal(validateImageDimensions(0, 640).ok, false);
  assert.equal(validateImageDimensions(960, 640).ok, true);
  assert.deepEqual(computeBoundedDimensions(1920, 960, 960), { width: 960, height: 480, scale: 0.5 });

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell(" +1+2"), "' +1+2");
  assert.equal(escapeCsvCell("\t@SUM"), "'\t@SUM");
  assert.equal(formatExportCsv([], ["a", "b"]), "a,b\r\n");

  const tblCsv = formatTableAsCsv(["SKU", "Formula"], [["OPT-1", "=HYPERLINK()"]]);
  assert.match(tblCsv, /^SKU,Formula\r\nOPT-1,'=HYPERLINK\(\)\r\n$/);

  const md = formatExportMarkdown({
    title: "Binder",
    pages: [{ label: "Page 1", promptText: "Text Recognition:", text: "Hello" }],
  });
  assert.match(md, /onnx-community\/GLM-OCR-ONNX/);
  assert.match(md, /## Page 1 \(Text Recognition:\)/);

  const json = JSON.parse(formatExportJson({ ms: 1200 }));
  assert.equal(json.upstreamModel, "zai-org/GLM-OCR");
  assert.equal(json.onnxRepo, "onnx-community/GLM-OCR-ONNX");
  assert.equal(json.license, "MIT");
});

test("GlmOcrEngine & BgeSmallEngine enforce coalesced load(), streaming, FIFO queueing, and err.isDisposed", async () => {
  const glmWorkers = [];
  const glm = new GlmOcrEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      glmWorkers.push(w);
      return w;
    },
  });

  const l1 = glm.load();
  const l2 = glm.load();
  assert.equal(glmWorkers.length, 1);
  assert.equal(glmWorkers[0].posted.filter((x) => x.msg.type === "load").length, 1);

  glmWorkers[0].emit("error", { message: "WebGPU adapter lost" });
  await assert.rejects(l1, /WebGPU adapter lost/);
  await assert.rejects(l2, /WebGPU adapter lost/);
  assert.equal(glmWorkers[0].terminated, true);

  const retry = glm.load();
  assert.equal(glmWorkers.length, 2);
  const loadMsg = glmWorkers[1].posted.find((x) => x.msg.type === "load");
  glmWorkers[1].emit("message", {
    data: {
      type: "ready",
      device: "webgpu",
      dtype: "q4f16",
      hasF16: true,
      sizeMB: 658.1,
      sessions: ["vision_encoder", "embed_tokens", "decoder_model_merged"],
      loadId: loadMsg.msg.loadId,
    },
  });
  const info = await retry;
  assert.equal(info.dtype, "q4f16");
  assert.equal(info.sessions.length, 3);

  const streamed = [];
  const r1 = glm.recognize({
    dataUrl: "data:image/png;base64,AA==",
    mode: "text",
    onToken: (tok) => streamed.push(tok.accumulated),
  });
  const r2 = glm.recognize({
    dataUrl: "data:image/png;base64,AA==",
    mode: "table",
  });
  assert.equal(glmWorkers[1].posted.filter((x) => x.msg.type === "recognize").length, 1);

  const rec1 = glmWorkers[1].posted.find((x) => x.msg.type === "recognize");
  glmWorkers[1].emit("message", {
    data: { type: "token", id: rec1.msg.id, text: "Hello", accumulated: "Hello", tokenCount: 1 },
  });
  glmWorkers[1].emit("message", {
    data: {
      type: "result",
      id: rec1.msg.id,
      mode: "text",
      promptText: "Text Recognition:",
      text: "Hello world",
      generatedTokens: 2,
      inputTokens: 120,
      ms: 400,
      tokPerSec: 5.0,
      nanCount: 0,
    },
  });
  const res1 = await r1;
  assert.equal(res1.text, "Hello world");
  assert.deepEqual(streamed, ["Hello"]);
  assert.equal(glmWorkers[1].posted.filter((x) => x.msg.type === "recognize").length, 2);

  glm.dispose("Released cleanly");
  await assert.rejects(r2, (err) => err?.isDisposed === true);
  assert.equal(glmWorkers[1].terminated, true);

  const bgeWorkers = [];
  const bge = new BgeSmallEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      bgeWorkers.push(w);
      return w;
    },
  });
  const bl = bge.load();
  const bLoadMsg = bgeWorkers[0].posted.find((x) => x.msg.type === "load");
  bgeWorkers[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", dim: 384, sizeMB: 34.7, loadId: bLoadMsg.msg.loadId },
  });
  await bl;
  await assert.rejects(bge.embed([]), /at least one/);

  const e1 = bge.embed(["Edge inference cache policy"]);
  const embMsg = bgeWorkers[0].posted.find((x) => x.msg.type === "embed");
  bgeWorkers[0].emit("message", {
    data: {
      type: "embeddings",
      id: embMsg.msg.id,
      texts: ["Edge inference cache policy"],
      embeddings: [[1, 0, 0]],
      norms: [12.4],
      dim: 384,
      nanCount: 0,
      ms: 42,
      device: "wasm",
      dtype: "q8",
    },
  });
  const eRes = await e1;
  assert.equal(eRes.nanCount, 0);
  assert.equal(eRes.dim, 384);
  bge.dispose("Done");
  assert.equal(bgeWorkers[0].terminated, true);
});

test("all 5 routes, workers, css, vm.Script-balanced show-code, zero-raster provenance, and schemas satisfy guardrails", () => {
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

  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  for (const f of allFiles) {
    if (!/\.(js|mjs|html|json|css)$/.test(f)) continue;
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    // Pin isolation: @huggingface/transformers@4.3.2 must appear ONLY in models/glm-ocr/worker.js
    const pinRe = /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
    for (const pm of src.matchAll(pinRe)) {
      assert.equal(rel, "models/glm-ocr/worker.js", `${rel} must not repeat raw transformers version pin`);
      assert.equal(pm[1], "4.3.2", `${rel} must pin exact 4.3.2 without trailing punctuation`);
    }
    assert.doesNotMatch(src, /@4\.3\.2[.,;:!?)]/, `${rel} zero @version: prose punctuation`);
    assert.doesNotMatch(src, /\b999px\b|\b9999px\b/, `${rel} zero 999px pill soup`);
    assert.doesNotMatch(src, /--(?:ok|err)\b/, `${rel} zero --ok/--err`);

    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} zero raw hex`);
      assert.doesNotMatch(src, /\bdashed\b/i, `${rel} zero dashed borders`);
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
  assert.match(workerSrc, /use_external_data_format:\s*true/);
  assert.match(workerSrc, /GatherBlockQuantized/);
  assert.match(workerSrc, /ERROR_CODE:\s*9/);
  assert.match(workerSrc, /from_pretrained\(\s*"onnx-community\/GLM-OCR-ONNX"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.equal((workerSrc.match(/disposeEpoch \+= 1/g) || []).length, 1);

  const bgeWorkerSrc = fs.readFileSync(path.join(MODEL_DIR, "bge-worker.js"), "utf8");
  assert.match(bgeWorkerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(bgeWorkerSrc, /cdn\.jsdelivr\.net/);
  assert.match(bgeWorkerSrc, /model:\s*"Xenova\/bge-small-en-v1\.5"/);
  assert.match(bgeWorkerSrc, /pooling:\s*"cls"/);
  assert.match(bgeWorkerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.equal((bgeWorkerSrc.match(/disposeEpoch \+= 1/g) || []).length, 1);

  const routes = [
    { rel: "models/glm-ocr/index.html", canonical: "https://webai.show/models/glm-ocr/" },
    { rel: "models/glm-ocr/basics/index.html", canonical: "https://webai.show/models/glm-ocr/basics/" },
    { rel: "models/glm-ocr/practical/index.html", canonical: "https://webai.show/models/glm-ocr/practical/" },
    { rel: "models/glm-ocr/wild/index.html", canonical: "https://webai.show/models/glm-ocr/wild/" },
    { rel: "models/glm-ocr/multi-model/index.html", canonical: "https://webai.show/models/glm-ocr/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical`);
    assert.match(html, /<main[\s>]/, `${rel} <main>`);
    assert.match(html, /class="crumbs"/, `${rel} .crumbs`);
    assert.match(html, /class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /id="capBanner"/, `${rel} #capBanner`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(html, /modelId:\s*"onnx-community\/GLM-OCR-ONNX"/, `${rel} literal modelId`);
    assert.match(html, /public\/styles\.css/, `${rel} public/styles.css`);
    assert.match(html, /glm\.css/, `${rel} glm.css`);
    assert.match(html, /clearInputError\(/, `${rel} clearInputError()`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} .status.err`);
    assert.match(
      html,
      /finally\s*\{[\s\S]*readingFile = false[\s\S]*syncControls\(\)/,
      `${rel} handleFiles try/finally`,
    );
    assert.match(html, /onDispose:/, `${rel} onDispose`);
    assert.match(html, /pagehide/, `${rel} pagehide`);

    const routeDir = path.dirname(path.join(ROOT, rel));
    const codePanels = [
      ...html.matchAll(/<details class="show-code"[^>]+data-src="([^"]+)"[^>]+data-lines="(\d+)-(\d+)"/g),
    ];
    assert.ok(codePanels.length >= 1, `${rel} must include at least one Show the code panel`);
    for (const m of codePanels) {
      const targetPath = path.resolve(routeDir, m[1]);
      assert.equal(fs.existsSync(targetPath), true, `${rel} missing data-src ${m[1]}`);
      const lines = fs.readFileSync(targetPath, "utf8").split("\n");
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.ok(start >= 1 && end <= lines.length && start < end);
      const snippet = lines.slice(start - 1, end).join("\n").replace(/^export\s+/, "");
      assert.doesNotThrow(() => new vm.Script(snippet), `${rel} show-code ${m[1]}:${m[2]}-${m[3]} must be vm.Script balanced`);
    }
  }

  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /<div data-model-pack><\/div>/);
  assert.match(multiHtml, /<div class="stage-cards">/);
  assert.match(multiHtml, /tuckIndividual:\s*true/);
  assert.equal((multiHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((multiHtml.match(/label:\s*"Stage [12]/g) || []).length, 2);
  assert.match(multiHtml, /s1ReleasedAt = -Infinity/);
  assert.match(multiHtml, /s2ReleasedAt = -Infinity/);
  assert.match(multiHtml, /sibSnap\.state === "released"/);
  assert.match(multiHtml, /modelId:\s*"Xenova\/bge-small-en-v1\.5"/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});
