// Comprehensive browser-free Node 22 unit & structural contract tests for
// /showcases/global-ocr/ (Signature Showcase #55: Global Script & Multi-Orientation OCR Workbench).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  analyzeTextScripts,
  buildMarkdownExport,
  buildPlainTextExport,
  buildSessionReportJson,
  computeDeskewCorrectionCW,
  describeDeskewAction,
  DOC_HEIGHT,
  DOC_WIDTH,
  DOCUMENT_PRESETS,
  drawRotatedToContext,
  formatTableAsMarkdown,
  getDocumentPreset,
  LIGHTON_OCR_SIZE_MB_Q4,
  LIGHTON_OCR_SIZE_MB_Q4F16,
  normalizeRotationAngle,
  parseHtmlTableBlock,
  parseOcrDocument,
  PP_LCNET_SIZE_MB,
  PP_OCRV5_SIZE_MB,
  renderDocumentPreset,
  ROTATION_ANGLES,
  rotatedDimensions,
  sanitizeReportText,
  WEBGPU_PACK_SIZE_MB,
} from "../showcases/global-ocr/global-ocr-core.mjs";
import {
  isDisposedError,
  registerGlobalOcrWebMcpTools,
  renderParsedDocumentToNode,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/global-ocr/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/global-ocr");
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
    translate: (...a) => ops.push(["translate", ...a]),
    rotate: (...a) => ops.push(["rotate", ...a]),
    drawImage: (...a) => ops.push(["drawImage", ...a]),
    fillRect: (...a) => ops.push(["fillRect", ...a]),
    strokeRect: (...a) => ops.push(["strokeRect", ...a]),
    fillText: (...a) => ops.push(["fillText", ...a]),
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

// ── 1. Grounded Model Budgets, 4 Multilingual Presets & Deskew Math ──────────

test("grounded Apache-2.0 budgets, 4 procedural multilingual presets, and 0/90/180/270 deskew geometry", () => {
  assert.equal(PP_LCNET_SIZE_MB, 6.8);
  assert.equal(LIGHTON_OCR_SIZE_MB_Q4F16, 713.2);
  assert.equal(LIGHTON_OCR_SIZE_MB_Q4, 764.5);
  assert.equal(PP_OCRV5_SIZE_MB, 21.5);
  assert.equal(WEBGPU_PACK_SIZE_MB, 720.0);
  assert.deepEqual(ROTATION_ANGLES, [0, 90, 180, 270]);

  assert.equal(DOCUMENT_PRESETS.length, 4);
  assert.equal(getDocumentPreset("unknown").id, "multilingual-sign-receipt");
  assert.equal(getDocumentPreset("jp-en-invoice-90").initialRotation, 90);
  assert.equal(getDocumentPreset("ar-ru-abstract-180").initialRotation, 180);
  assert.equal(getDocumentPreset("math-devanagari-270").initialRotation, 270);

  for (const preset of DOCUMENT_PRESETS) {
    const ctx = createFakeCanvasCtx();
    const res = renderDocumentPreset(ctx, preset.id, DOC_WIDTH, DOC_HEIGHT);
    assert.equal(res.id, preset.id);
    const texts = ctx.ops.filter((o) => Array.isArray(o) && o[0] === "fillText");
    assert.ok(texts.length >= 10, `preset ${preset.id} must render dense multilingual document lines`);
  }

  // Exact PP-LCNet inverse rotation deskew formula
  assert.equal(normalizeRotationAngle(-90), 270);
  assert.equal(normalizeRotationAngle(450), 90);
  assert.equal(computeDeskewCorrectionCW(0), 0);
  assert.equal(computeDeskewCorrectionCW(90), 270);
  assert.equal(computeDeskewCorrectionCW(180), 180);
  assert.equal(computeDeskewCorrectionCW(270), 90);
  assert.match(describeDeskewAction(90), /-90° CCW/);
  assert.match(describeDeskewAction(180), /180°/);
  assert.match(describeDeskewAction(270), /\+90° CW/);

  assert.deepEqual(rotatedDimensions(860, 640, 0), { width: 860, height: 640 });
  assert.deepEqual(rotatedDimensions(860, 640, 90), { width: 640, height: 860 });
  assert.deepEqual(rotatedDimensions(860, 640, 270), { width: 640, height: 860 });

  const rctx = createFakeCanvasCtx();
  const rotOut = drawRotatedToContext(rctx, {}, 860, 640, 90);
  assert.deepEqual(rotOut, { width: 640, height: 860, angleCW: 90 });
  assert.ok(rctx.ops.some((o) => Array.isArray(o) && o[0] === "rotate"));
});

// ── 2. Unicode Script Detection, BiDi Directionality, Parser & Pure-DOM Render ──

test("analyzeTextScripts and parseOcrDocument classify Latin, CJK, Arabic RTL, Cyrillic, Devanagari, math & tables", () => {
  const ar = analyzeTextScripts("ملخص البحث: استعادة الوثائق متعددة اللغات محلياً داخل المتصفح");
  assert.equal(ar.direction, "rtl");
  assert.equal(ar.hasRtl, true);
  assert.equal(ar.primaryScript, "arabic");

  const multi = [
    "# Global Archive Receipt",
    "",
    "日本語: 東京駅 領収書 合計 ¥196,900",
    "",
    "ملخص البحث: استعادة الوثائق متعددة اللغات محلياً",
    "",
    "Аннотация: Локальное распознавание документов",
    "",
    "अध्याय 4: ऊर्जा संरक्षण तथा द्विघात समीकरण",
    "",
    "$$E^2 = (pc)^2 + (mc^2)^2$$",
    "",
    "<table><thead><tr><th>SKU</th><th>Amount</th></tr></thead><tbody><tr><td>OPT-402</td><td>¥128,000</td></tr></tbody></table>",
    "",
    "| Script | Dir |",
    "| --- | --- |",
    "| Arabic | RTL |",
  ].join("\n");

  const parsed = parseOcrDocument(multi);
  const scriptIds = new Set(parsed.scriptSummary.scripts.map((s) => s.id));
  assert.ok(scriptIds.has("latin"));
  assert.ok(scriptIds.has("han"));
  assert.ok(scriptIds.has("arabic"));
  assert.ok(scriptIds.has("cyrillic"));
  assert.ok(scriptIds.has("devanagari"));
  assert.equal(parsed.scriptSummary.hasRtl, true);
  assert.equal(parsed.tables.length, 2);
  assert.ok(parsed.blocks.some((b) => b.kind === "equation"));

  const tbl = parseHtmlTableBlock("<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>");
  assert.deepEqual(tbl.headers, ["A", "B"]);
  assert.deepEqual(tbl.rows, [["1", "2"]]);
  assert.match(formatTableAsMarkdown(tbl.headers, tbl.rows), /\| A \| B \|/);

  // Pure-DOM RTL-safe rendering check (createElement only)
  const fakeDoc = createMinimalDoc();
  const frag = renderParsedDocumentToNode(fakeDoc, parsed);
  const rtlNodes = frag.children.filter((n) => n.attrs?.dir === "rtl");
  assert.ok(rtlNodes.length >= 1, "Arabic block must receive explicit dir='rtl'");
  const tableWraps = frag.children.filter((n) => n.className === "go-table-wrap");
  assert.equal(tableWraps.length, 2);
});

// ── 3. OWASP-Safe Exporters (.md / .txt / .json) ─────────────────────────────

test("Markdown, plain-text, and OWASP-safe JSON exporters sanitize formula-injection payloads", () => {
  assert.equal(sanitizeReportText('=HYPERLINK("http://evil")'), '\'=HYPERLINK("http://evil")');
  assert.equal(sanitizeReportText("+CMD|'/C calc'!A0"), "'+CMD|'/C calc'!A0");
  assert.equal(sanitizeReportText("Line1\u0000\nLine2"), "Line1 Line2");

  const parsed = parseOcrDocument("# 領収書\n\n| Item | Fare |\n| --- | --- |\n| Pass | €148.50 |");
  const orientation = {
    predictedAngle: 90,
    correctionCW: 270,
    confidence: 0.92505,
    ms: 11,
    nanCount: 0,
    scores: [
      { angle: 0, probability: 0.02566 },
      { angle: 90, probability: 0.92505 },
      { angle: 180, probability: 0.02419 },
      { angle: 270, probability: 0.0251 },
    ],
  };

  const md = buildMarkdownExport({
    title: "90° JP/EN Invoice",
    rawMarkdown: parsed.raw,
    orientation,
    engineLabel: "LightOnOCR-2-1B (webgpu/q4f16)",
    scriptSummary: parsed.scriptSummary,
  });
  assert.match(md, /^# 90° JP\/EN Invoice/);
  assert.match(md, /Orientation: detected 90° \(92\.5%\)/);

  const txt = buildPlainTextExport({ title: "Invoice", parsedDoc: parsed });
  assert.match(txt, /Item\tFare/);
  assert.match(txt, /Pass\t€148\.50/);

  const json = JSON.parse(
    buildSessionReportJson({
      documentName: "=MaliciousHeader",
      physicalRotationCW: 90,
      deskewAppliedCW: 270,
      orientationResult: orientation,
      ocrBackend: "LightOnOCR-2-1B (webgpu/q4f16)",
      parsedDoc: parsed,
      diagnostics: { oriMs: 11, lightOnMs: 4200, lightOnTtftMs: 410, lightOnTokPerSec: 44.2, nanCount: 0 },
    }),
  );
  assert.equal(json.schema, "webai.global-ocr-session.v1");
  assert.equal(json.document.name, "'=MaliciousHeader");
  assert.equal(json.orientation.predictedAngle, 90);
  assert.equal(json.orientation.correctionCW, 270);
  assert.equal(json.models.stage1Orientation.hfRepo, "PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx");
  assert.equal(json.models.stage2GlobalOcr.hfRepo, "onnx-community/LightOnOCR-2-1B-ONNX");
  assert.equal(json.models.optionalCpuFallback.hfRepo, "PaddlePaddle/PP-OCRv5_mobile_det_onnx");
});

// ── 4. StageWorkerClient FIFO, Token Streaming, Dispose & WebMCP ─────────────

test("StageWorkerClient coalesces loads, serializes FIFO requests, streams tokens, disposes cleanly, and registers WebMCP", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker file for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "LightOnOCR-2-1B",
    workerUrl: WORKER_URLS.lightOnOcr,
    workerFactory: () => fakeWorker,
  });

  const progressEvents = [];
  const p1 = client.load((ev) => progressEvents.push(ev));
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent loads must coalesce");

  fakeWorker.emit({ type: "progress", p: { status: "progress", progress: 55 } });
  assert.equal(progressEvents.length, 1);

  fakeWorker.emit({ type: "ready", device: "webgpu", dtype: "q4f16" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.dtype, "q4f16");
  assert.equal(r2.device, "webgpu");

  const streamed = [];
  const req1 = client.request({ type: "ocr" }, { onToken: (t) => streamed.push(t.text) });
  const req2 = client.request({ type: "ocr" });
  assert.equal(fakeWorker.posted.length, 2, "second request must queue behind first");

  fakeWorker.emit({ type: "token", id: fakeWorker.posted[1].id, text: "東京駅" });
  assert.deepEqual(streamed, ["東京駅"]);

  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, text: "東京駅 領収書" });
  assert.equal((await req1).text, "東京駅 領収書");
  assert.equal(fakeWorker.posted.length, 3, "queued request dispatches after first completes");

  const disposeP = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);

  await yieldToMain();

  // WebMCP registration + AbortSignal teardown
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
  const reg = registerGlobalOcrWebMcpTools(
    {
      getState: () => ({ presetId: "jp-en-invoice-90", physicalRotationCW: 90 }),
      selectAndRotate: ({ presetId, rotationCW }) => ({ ok: true, presetId, rotationCW }),
      exportDocument: (fmt) => `exported:${fmt}`,
    },
    fakeContext,
  );
  assert.deepEqual(reg.registered, [
    "inspect_global_ocr_state",
    "rotate_and_select_document",
    "export_global_ocr_document",
  ]);
  assert.equal((await tools.get("inspect_global_ocr_state").execute()).physicalRotationCW, 90);
  assert.equal((await tools.get("export_global_ocr_document").execute({ format: "json" })), "exported:json");
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 5. Static Design-System, Pin Isolation, Show-Code, Thumb & Wiring Gates ──

test("showcases/global-ocr static invariants: zero hex, zero HTML injection, local pins, balanced show-code, thumb & wiring", () => {
  const html = read("showcases/global-ocr/index.html");
  const css = read("showcases/global-ocr/styles.css");
  const appJs = read("showcases/global-ocr/app.js");
  const coreJs = read("showcases/global-ocr/global-ocr-core.mjs");
  const oriWorker = read("showcases/global-ocr/orientation-worker.js");
  const lightOnWorker = read("showcases/global-ocr/lighton-ocr-worker.js");
  const manifest = read("showcases/global-ocr/manifest.webmanifest");
  const iconSvg = read("showcases/global-ocr/icon.svg");

  // App-first layout order
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover -> scripts.webai.show, ?standalone=1, shared loaders, dialog
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/global-ocr\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/scripts\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Zero camera/mic/geolocation APIs
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["global-ocr-core.mjs", coreJs],
  ]) {
    assert.doesNotMatch(src, /getUserMedia|MediaRecorder|AudioWorklet|navigator\.geolocation/i, `${name} must stay zero camera/mic/geo`);
  }

  // Isolated runtime pins strictly inside dedicated workers ONLY
  assert.ok(
    lightOnWorker.includes('const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";'),
    "lighton-ocr-worker.js must pin @huggingface/transformers@4.3.2 locally",
  );
  assert.ok(
    oriWorker.includes('const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";'),
    "orientation-worker.js must pin allowlisted onnxruntime-web@1.21.0 locally",
  );
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["global-ocr-core.mjs", coreJs],
  ]) {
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
    ["global-ocr-core.mjs", coreJs],
    ["orientation-worker.js", oriWorker],
    ["lighton-ocr-worker.js", lightOnWorker],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML and zero raw hex literals across all owned showcase files
  for (const [name, src] of [
    ["index.html", html],
    ["styles.css", css],
    ["app.js", appJs],
    ["global-ocr-core.mjs", coreJs],
    ["orientation-worker.js", oriWorker],
    ["lighton-ocr-worker.js", lightOnWorker],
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
  assert.equal(parsedManifest.short_name, "Global Script OCR");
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

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w30-global-ocr-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/global-ocr.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/global-ocr.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 10000, "global-ocr.webp must be a real captured image");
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

  const wiringPath = join(ROOT, "reports/w30-global-ocr-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w30-global-ocr-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(wiring.usesTransformers432, true);
  assert.equal(wiring.runtimePinAllowlistEntry.version, "4.3.2");
  assert.equal(wiring.workerSubdomainEntry.host, "scripts.webai.show");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "MAGIC_CANVAS_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "scripts.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/global-ocr\.webp/);
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="vision"/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:global-ocr");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/global-ocr/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
