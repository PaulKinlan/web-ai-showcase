// Comprehensive browser-free Node 22 unit & structural contract tests for
// /showcases/paper-reader/ (Signature Showcase #37: Pocket Paper & Math Reader).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  buildLatexExport,
  buildMarkdownExport,
  buildSessionReportJson,
  buildTutorPrompt,
  cropRectToPixels,
  escapeLatexProse,
  extractInlineSegments,
  formatMathPlainText,
  formatTableAsMarkdown,
  getOcrMode,
  getPaperPreset,
  getTutorAction,
  GLM_OCR_SIZE_MB_Q4,
  GLM_OCR_SIZE_MB_Q4F16,
  normalizeCropRect,
  OCR_MODES,
  PAPER_HEIGHT,
  PAPER_PRESETS,
  PAPER_WIDTH,
  parseHtmlTableBlock,
  parseLatexToAst,
  parseOcrDocument,
  PP_OCRV5_SIZE_MB,
  QWEN35_SIZE_MB_Q4,
  QWEN35_SIZE_MB_Q4F16,
  renderPaperPreset,
  sanitizeReportText,
  TUTOR_ACTIONS,
  WEBGPU_PACK_SIZE_MB,
} from "../showcases/paper-reader/paper-core.mjs";
import {
  isDisposedError,
  registerPaperReaderWebMcpTools,
  renderMathAstToNode,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/paper-reader/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/paper-reader");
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

function createFakeCanvasCtx() {
  const ops = [];
  return {
    ops,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    font: "",
    textAlign: "left",
    save: () => ops.push("save"),
    restore: () => ops.push("restore"),
    fillRect: (...a) => ops.push(["fillRect", ...a]),
    strokeRect: (...a) => ops.push(["strokeRect", ...a]),
    fillText: (...a) => ops.push(["fillText", ...a]),
    measureText: (s) => ({ width: String(s).length * 14 }),
    beginPath: () => ops.push("beginPath"),
    moveTo: () => {},
    lineTo: () => {},
    stroke: () => ops.push("stroke"),
  };
}

function createMinimalDoc() {
  const makeNode = (tag) => ({
    tag,
    className: "",
    textContent: "",
    style: {},
    attrs: {},
    children: [],
    setAttribute(k, v) {
      this.attrs[k] = String(v);
    },
    appendChild(c) {
      this.children.push(c);
      return c;
    },
    append(...list) {
      for (const c of list) this.children.push(c);
    },
  });
  return {
    createElement: (tag) => makeNode(tag),
    createDocumentFragment: () => makeNode("#fragment"),
    createTextNode: (t) => ({ tag: "#text", textContent: String(t) }),
  };
}

// ── 1. Grounded Budgets, Procedural Presets & Crop Geometry ──────────────────

test("grounded WebGPU 4.3.2 & CPU fallback budgets, 4 procedural paper presets, and crop math", () => {
  assert.equal(GLM_OCR_SIZE_MB_Q4F16, 658.1);
  assert.equal(QWEN35_SIZE_MB_Q4F16, 666.1);
  assert.equal(WEBGPU_PACK_SIZE_MB, 1324.2);
  assert.ok(GLM_OCR_SIZE_MB_Q4 > GLM_OCR_SIZE_MB_Q4F16);
  assert.ok(QWEN35_SIZE_MB_Q4 > QWEN35_SIZE_MB_Q4F16);
  assert.equal(PP_OCRV5_SIZE_MB, 21.5);

  assert.equal(PAPER_PRESETS.length, 4);
  assert.equal(OCR_MODES.length, 3);
  assert.equal(TUTOR_ACTIONS.length, 4);
  assert.equal(getPaperPreset("unknown").id, "quadratic-theorem");
  assert.equal(getOcrMode("unknown").id, "text");
  assert.equal(getTutorAction("unknown").id, "explain");

  // Every preset renders deterministically onto Canvas 2D with zero raw hex colors
  for (const preset of PAPER_PRESETS) {
    const ctx = createFakeCanvasCtx();
    const res = renderPaperPreset(ctx, preset.id, PAPER_WIDTH, PAPER_HEIGHT);
    assert.equal(res.id, preset.id);
    const texts = ctx.ops.filter((o) => Array.isArray(o) && o[0] === "fillText");
    assert.ok(texts.length >= 6, `preset ${preset.id} must render substantial paper text`);
  }

  // Crop normalization handles reversed drags and clamps inside [0, 1]
  const norm = normalizeCropRect({ x: 0.8, y: 0.7, w: -0.5, h: -0.4 });
  assert.deepEqual(norm, { x: 0.3, y: 0.3, w: 0.5, h: 0.4 });
  const px = cropRectToPixels(norm, 1000, 500);
  assert.deepEqual(px, { sx: 300, sy: 150, sw: 500, sh: 200 });
});

// ── 2. Structured Markdown/LaTeX/HTML-Table Parser ───────────────────────────

test("parseOcrDocument extracts display equations first, inline math, Markdown tables, and GLM-OCR HTML tables", () => {
  const sample = [
    "# Theorem 1",
    "",
    "For $a \\neq 0$, the roots of $ax^2 + bx + c = 0$ satisfy:",
    "",
    "$$x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}$$",
    "",
    "| Layer Type | Complexity | Max Path |",
    "| --- | --- | --- |",
    "| Self-Attention | O(n^2 d) | O(1) |",
    "| Recurrent | O(n d^2) | O(n) |",
    "",
    "<table border=\"1\"><tr><th>Metric</th><th>Value</th></tr><tr><td>Tokens/s</td><td>51.0</td></tr></table>",
  ].join("\n");

  const doc = parseOcrDocument(sample);
  assert.equal(doc.blocks.length, 5);
  assert.equal(doc.blocks[0].kind, "heading");
  assert.equal(doc.blocks[1].kind, "paragraph");
  assert.equal(doc.blocks[2].kind, "equation");
  assert.equal(doc.blocks[3].kind, "table");
  assert.equal(doc.blocks[4].kind, "table");
  assert.equal(doc.tables.length, 2);
  assert.equal(doc.blocks[3].rows.length, 2);
  assert.equal(doc.blocks[4].headers[0], "Metric");
  assert.equal(doc.blocks[4].rows[0][1], "51.0");

  // Display equation must be prioritized as default selection equations[0]
  assert.equal(doc.equations[0].kind, "equation");
  assert.equal(doc.equations[0].label, "Equation 1");
  assert.match(doc.equations[0].latex, /\\frac\{-b \\pm \\sqrt/);

  const htmlTbl = parseHtmlTableBlock("<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>");
  assert.deepEqual(htmlTbl.headers, ["A", "B"]);
  assert.deepEqual(htmlTbl.rows, [["1", "2"]]);
  assert.match(formatTableAsMarkdown(htmlTbl.headers, htmlTbl.rows), /\| A \| B \|/);

  const segs = extractInlineSegments("Energy $E = mc^2$ and \\(a \\neq 0\\).");
  assert.equal(segs.filter((s) => s.type === "math").length, 2);
});

// ── 3. Zero-CDN Recursive-Descent LaTeX-to-Math-AST & Safe DOM Rendering ────

test("parseLatexToAst handles nested fractions, roots, integral limits, Greek symbols, and safe DOM rendering", () => {
  const quad = parseLatexToAst("$$x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}$$");
  assert.equal(quad.type, "row");
  const frac = quad.children.find((n) => n.type === "frac");
  assert.ok(frac, "must produce frac AST node");
  const sqrt = frac.num.children.find((n) => n.type === "sqrt");
  assert.ok(sqrt, "must produce sqrt AST node inside numerator");
  const plain = formatMathPlainText(quad);
  assert.match(plain, /√/);
  assert.match(plain, /±/);

  const gauss = parseLatexToAst("\\int_{-\\infty}^{\\infty} e^{-x^2} \\, dx = \\sqrt{\\pi}");
  const integral = gauss.children.find((n) => n.type === "subsup");
  assert.ok(integral, "must attach lower and upper limits to integral");
  assert.equal(integral.base.value, "∫");
  assert.match(formatMathPlainText(gauss), /∞/);
  assert.match(formatMathPlainText(gauss), /π/);

  // Render AST into fake DOM using createElement only
  const fakeDoc = createMinimalDoc();
  const node = renderMathAstToNode(fakeDoc, quad, { inline: false });
  assert.equal(node.className, "math-expr");
  assert.equal(node.attrs.role, "math");
  assert.ok(node.attrs["aria-label"].includes("√"));
});

// ── 4. Stage 2 Qwen3.5 Prompts & .md / .tex / OWASP-Safe JSON Exporters ─────

test("buildTutorPrompt and Markdown/LaTeX/OWASP-safe JSON exporters sanitize cleanly", () => {
  const item = { label: "Equation 1", latex: "x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}" };
  for (const action of TUTOR_ACTIONS) {
    const p = buildTutorPrompt(item, action.id, "Quadratic Theorem");
    assert.equal(p.action, action.id);
    assert.ok(p.systemPrompt.length > 20);
    assert.ok(p.userPrompt.includes("\\frac"));
  }

  const parsed = parseOcrDocument("Theorem 1\n\n$$E = mc^2$$\n\nFor $c > 0$.");
  const notes = [
    { label: "Equation 1", action: "explain", actionLabel: "Explain Step-by-Step", latex: "E = mc^2", answer: "Rest energy." },
  ];

  const md = buildMarkdownExport({ title: "Relativity & Energy", rawMarkdown: "$$E = mc^2$$", tutorNotes: notes });
  assert.match(md, /^# Relativity & Energy/);
  assert.match(md, /## Local Qwen3\.5-0\.8B Math Tutor Notes/);

  const tex = buildLatexExport({ title: "Relativity & Energy", parsedDoc: parsed, tutorNotes: notes });
  assert.match(tex, /\\documentclass\[11pt\]\{article\}/);
  assert.match(tex, /\\usepackage\{amsmath,amssymb,booktabs\}/);
  assert.match(tex, /\\title\{Relativity \\& Energy\}/);
  assert.match(tex, /\\\[[\s\S]*E = mc\^2[\s\S]*\\\]/);
  assert.equal(escapeLatexProse("50% & #1_a"), "50\\% \\& \\#1\\_a");

  // OWASP formula-injection neutralization
  assert.equal(sanitizeReportText('=CMD("calc")'), '\'=CMD("calc")');
  assert.equal(sanitizeReportText("+SUM(A1:A2)"), "'+SUM(A1:A2)");
  assert.equal(sanitizeReportText("Line1\u0000\nLine2"), "Line1 Line2");

  const json = JSON.parse(
    buildSessionReportJson({
      documentName: "=InjectedTitle",
      ocrMode: "text",
      ocrBackend: "GLM-OCR (webgpu/q4f16)",
      parsedDoc: parsed,
      tutorNotes: notes,
      diagnostics: { glmMs: 3196, glmTokPerSec: 51.0, qwenMs: 11518, qwenTokPerSec: 31.3 },
    }),
  );
  assert.equal(json.schema, "webai.paper-reader-session.v1");
  assert.equal(json.document.name, "'=InjectedTitle");
  assert.equal(json.models.stage1GlmOcr.hfRepo, "onnx-community/GLM-OCR-ONNX");
  assert.equal(json.models.stage2Qwen35.hfRepo, "onnx-community/Qwen3.5-0.8B-ONNX");
  assert.equal(json.models.optionalCpuFallback.hfRepo, "PaddlePaddle/PP-OCRv5_mobile_det_onnx");
});

// ── 5. StageWorkerClient FIFO + Streaming Tokens & WebMCP Registration ───────

test("StageWorkerClient coalesces loads, streams tokens, serializes FIFO requests, disposes cleanly, and registers WebMCP", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker file for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "GLM-OCR",
    workerUrl: WORKER_URLS.glmOcr,
    workerFactory: () => fakeWorker,
  });

  const progressEvents = [];
  const p1 = client.load((ev) => progressEvents.push(ev));
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent load calls must coalesce");

  fakeWorker.emit({ type: "progress", p: { status: "progress", progress: 42 } });
  assert.equal(progressEvents.length, 1);

  fakeWorker.emit({ type: "ready", device: "webgpu", dtype: "q4f16" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.dtype, "q4f16");
  assert.equal(r2.device, "webgpu");

  const streamed = [];
  const req1 = client.request({ type: "ocr", mode: "text" }, { onToken: (tok) => streamed.push(tok.text) });
  const req2 = client.request({ type: "ocr", mode: "formula" });
  assert.equal(fakeWorker.posted.length, 2, "second request must queue while first is in-flight");

  fakeWorker.emit({ type: "token", id: fakeWorker.posted[1].id, text: "$$E = mc^2$$" });
  assert.deepEqual(streamed, ["$$E = mc^2$$"]);

  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, text: "$$E = mc^2$$" });
  assert.equal((await req1).text, "$$E = mc^2$$");
  assert.equal(fakeWorker.posted.length, 3, "queued request dispatches after first completes");

  const disposeP = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);

  await yieldToMain();

  // WebMCP registration + AbortController teardown
  const tools = new Map();
  let aborted = false;
  const fakeContext = {
    registerTool(def, { signal }) {
      tools.set(def.name, def);
      signal.addEventListener("abort", () => {
        aborted = true;
      });
    },
  };
  const reg = registerPaperReaderWebMcpTools(
    {
      getState: () => ({ presetId: "quadratic-theorem", equationCount: 2 }),
      selectPresetAndMode: ({ presetId, ocrMode }) => ({ ok: true, presetId, ocrMode }),
      exportDocument: (fmt) => `exported:${fmt}`,
    },
    fakeContext,
  );
  assert.deepEqual(reg.registered, [
    "inspect_extracted_paper",
    "select_paper_preset",
    "export_paper_document",
  ]);
  assert.equal((await tools.get("inspect_extracted_paper").execute()).equationCount, 2);
  assert.equal((await tools.get("export_paper_document").execute({ format: "latex" })), "exported:latex");
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, Local 4.3.2 Pin Isolation, Show-Code, Thumb & Wiring Gates ──

test("showcases/paper-reader static invariants: zero hex, zero HTML injection, local 4.3.2 pin, balanced show-code, thumb & wiring", () => {
  const html = read("showcases/paper-reader/index.html");
  const css = read("showcases/paper-reader/styles.css");
  const appJs = read("showcases/paper-reader/app.js");
  const coreJs = read("showcases/paper-reader/paper-core.mjs");
  const glmWorker = read("showcases/paper-reader/glm-ocr-worker.js");
  const qwenWorker = read("showcases/paper-reader/qwen35-worker.js");
  const manifest = read("showcases/paper-reader/manifest.webmanifest");
  const iconSvg = read("showcases/paper-reader/icon.svg");

  // App-first ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover, ?standalone=1, shared loaders, dialog
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/paper-reader\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/papers\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Zero camera/mic APIs & zero external KaTeX/MathJax script/style tags
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["paper-core.mjs", coreJs],
  ]) {
    assert.doesNotMatch(src, /getUserMedia|MediaRecorder|AudioWorklet/i, `${name} must stay zero camera/mic`);
    assert.doesNotMatch(
      src,
      /(?:src|href|import\s*\(?)\s*=?\s*["'][^"']*(?:katex|mathjax)/i,
      `${name} must not load external KaTeX/MathJax scripts or styles`,
    );
  }

  // Local @huggingface/transformers@4.3.2 pin strictly inside the two dedicated workers ONLY
  const expectedPin = 'const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";';
  assert.ok(glmWorker.includes(expectedPin), "glm-ocr-worker.js must pin @huggingface/transformers@4.3.2 locally");
  assert.ok(qwenWorker.includes(expectedPin), "qwen35-worker.js must pin @huggingface/transformers@4.3.2 locally");
  assert.ok(glmWorker.includes("use_external_data_format: true"), "glm-ocr-worker.js must set use_external_data_format: true");
  for (const [name, src] of [["index.html", html], ["app.js", appJs], ["paper-core.mjs", coreJs]]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not embed CDN URLs`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: tokens`);
  }

  // NON_LITERAL_STAGE_PATTERNS compliance across all JS/MJS files
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [
    ["app.js", appJs],
    ["paper-core.mjs", coreJs],
    ["glm-ocr-worker.js", glmWorker],
    ["qwen35-worker.js", qwenWorker],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML and zero raw hex literals anywhere in owned showcase files
  for (const [name, src] of [
    ["index.html", html],
    ["styles.css", css],
    ["app.js", appJs],
    ["paper-core.mjs", coreJs],
    ["glm-ocr-worker.js", glmWorker],
    ["qwen35-worker.js", qwenWorker],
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

  // Valid PWA manifest matching MAGIC_CANVAS_FILE_HANDLERS & local icon.svg
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Paper Reader");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["image/*"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file, valid bounds, AND parses cleanly in vm.Script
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
    const slice = lines.slice(start - 1, end).join("\n").replace(/^export\s+/gm, "");
    assert.doesNotThrow(() => new vm.Script(slice), `show-code slice ${src}:${start}-${end} must be syntactically balanced`);
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w27-paper-reader-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/paper-reader.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/paper-reader.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 10000, "paper-reader.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");
  const chunk = thumbBytes.subarray(12, 16).toString("ascii");
  if (chunk === "VP8X") {
    const w = 1 + (thumbBytes[24] | (thumbBytes[25] << 8) | (thumbBytes[26] << 16));
    const h = 1 + (thumbBytes[27] | (thumbBytes[28] << 8) | (thumbBytes[29] << 16));
    assert.equal(w, 1080);
    assert.equal(h, 720);
  } else if (chunk === "VP8 ") {
    assert.equal(thumbBytes.readUInt16LE(26) & 0x3fff, 1080);
    assert.equal(thumbBytes.readUInt16LE(28) & 0x3fff, 720);
  }

  const wiringPath = join(ROOT, "reports/w27-paper-reader-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w27-paper-reader-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.usesTransformers432, true);
  assert.equal(wiring.runtimePinAllowlistEntry.version, "4.3.2");
  assert.equal(wiring.workerSubdomainEntry.host, "papers.webai.show");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "MAGIC_CANVAS_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "papers.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/paper-reader\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:paper-reader");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/paper-reader/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
