// Comprehensive browser-free Node 22 unit & structural contract tests for
// /showcases/arch-arena/ (Signature Showcase #51: Pocket Architecture Arena).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  ARENA_SCHEMA_VERSION,
  BAGUETTOTRON_SIZE_MB_WASM,
  BAGUETTOTRON_SIZE_MB_WEBGPU,
  BONSAI_SIZE_MB,
  buildCsvBenchmark,
  buildJsonBenchmark,
  buildMarkdownDossier,
  clampMaxTokens,
  clampTemperature,
  computeEfficiencyMetrics,
  computeWordDiff,
  CONTENDERS,
  CPU_DUO_SIZE_MB,
  DEFAULT_CPU_LANES,
  DEFAULT_WEBGPU_LANES,
  escapeCsvCell,
  evaluateCodeBugFix,
  evaluateJsonSchema,
  evaluateLogicPuzzle,
  evaluateModelOutput,
  evaluateStructuredSummary,
  getContender,
  getEffectiveWeightSpec,
  getStressPreset,
  GRANITE_SIZE_MB,
  MNN_POCKET_SIZE_MB_WASM,
  sanitizeReportText,
  splitReasoningTrace,
  STRESS_PRESETS,
  WEBGPU_TRIO_SIZE_MB,
} from "../showcases/arch-arena/arena-core.mjs";
import {
  isDisposedError,
  registerArenaWebMcpTools,
  renderThroughputSvgChart,
  renderWordDiffToNode,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/arch-arena/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/arch-arena");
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

function createMinimalDoc() {
  const makeNode = (tag) => {
    const node = {
      tag,
      className: "",
      textContent: "",
      attrs: {},
      children: [],
      get firstChild() {
        return this.children[0] || null;
      },
      setAttribute(k, v) {
        this.attrs[k] = String(v);
      },
      appendChild(c) {
        if (c.tag === "#fragment") {
          this.children.push(...c.children);
        } else {
          this.children.push(c);
        }
        return c;
      },
      append(...list) {
        for (const c of list) this.appendChild(c);
      },
      removeChild(c) {
        const idx = this.children.indexOf(c);
        if (idx !== -1) this.children.splice(idx, 1);
      },
    };
    return node;
  };
  return {
    createElement: (tag) => makeNode(tag),
    createElementNS: (_ns, tag) => makeNode(tag),
    createDocumentFragment: () => makeNode("#fragment"),
    createTextNode: (t) => ({ tag: "#text", textContent: String(t) }),
  };
}

// ── 1. Grounded 4-Architecture Catalog, Budgets & Clamp Helpers ──────────────

test("grounded 4-architecture budgets (Mamba-2, 1-Bit q1, 80L Llama, Compact Qwen3) and presets", () => {
  assert.equal(CONTENDERS.length, 4);
  assert.equal(STRESS_PRESETS.length, 4);
  assert.equal(GRANITE_SIZE_MB, 264.8);
  assert.equal(BONSAI_SIZE_MB, 300.2);
  assert.equal(BAGUETTOTRON_SIZE_MB_WEBGPU, 239.2);
  assert.equal(BAGUETTOTRON_SIZE_MB_WASM, 328.6);
  assert.equal(MNN_POCKET_SIZE_MB_WASM, 368.5);
  assert.equal(WEBGPU_TRIO_SIZE_MB, 804.2);
  assert.equal(CPU_DUO_SIZE_MB, 697.1);
  assert.deepEqual(DEFAULT_WEBGPU_LANES, ["granite", "bonsai", "baguettotron"]);
  assert.deepEqual(DEFAULT_CPU_LANES, ["baguettotron", "mnn-pocket", "granite"]);

  assert.equal(getContender("unknown").id, "granite");
  assert.equal(getStressPreset("unknown").id, "strict-json");
  assert.equal(clampTemperature(-5), 0);
  assert.equal(clampTemperature(2.4), 1);
  assert.equal(clampTemperature(0.35), 0.35);
  assert.equal(clampMaxTokens(10), 48);
  assert.equal(clampMaxTokens(999), 256);

  const bagCpu = getEffectiveWeightSpec("baguettotron", "wasm");
  assert.equal(bagCpu.dtype, "q8");
  assert.equal(bagCpu.sizeMB, BAGUETTOTRON_SIZE_MB_WASM);
  const mnnSpec = getEffectiveWeightSpec("mnn-pocket", "webgpu");
  assert.equal(mnnSpec.device, "wasm");
  assert.equal(mnnSpec.dtype, "int8");
});

// ── 2. Strict JSON Schema, Code Bug Fix, Logic Puzzle & Summary Evaluators ───

test("evaluators score strict JSON, fenced JSON, <think> traces, code fixes, logic puzzles, and summaries", () => {
  const rawJson = JSON.stringify({
    name: "Elena Vance",
    role: "WebGPU compiler team lead",
    city: "Bristol",
    year: 2026,
    stack: ["WGSL", "Rust", "WebAssembly"],
  });
  const ok = evaluateJsonSchema(rawJson);
  assert.equal(ok.jsonValid, true);
  assert.equal(ok.strictRawJson, true);
  assert.equal(ok.schemaPass, true);
  assert.equal(ok.taskPass, true);
  assert.equal(ok.scoreLabel, "JSON + Schema Pass");

  const wrapped = `<think>Extracting fields...</think>\n\`\`\`json\n${rawJson}\n\`\`\``;
  const split = splitReasoningTrace(wrapped);
  assert.equal(split.thinking, "Extracting fields...");
  const okWrapped = evaluateModelOutput("strict-json", wrapped);
  assert.equal(okWrapped.jsonValid, true);
  assert.equal(okWrapped.strictRawJson, false);
  assert.equal(okWrapped.schemaPass, true);

  const missing = evaluateJsonSchema('{"name":"Elena Vance"}');
  assert.equal(missing.jsonValid, true);
  assert.equal(missing.schemaPass, false);
  assert.equal(missing.scoreLabel, "JSON OK · Missing 4");

  const typeMismatch = evaluateJsonSchema(
    '{"name":"Elena","role":"Lead","city":"Bristol","year":2026,"stack":["only-one"]}',
  );
  assert.equal(typeMismatch.jsonValid, true);
  assert.equal(typeMismatch.schemaPass, false);
  assert.equal(typeMismatch.scoreLabel, "JSON OK · Type Mismatch");

  const invalid = evaluateJsonSchema("Not JSON at all");
  assert.equal(invalid.jsonValid, false);
  assert.equal(invalid.schemaPass, false);

  const goodFix = evaluateCodeBugFix(
    "The loop started at 1 and read past the end.\nfunction average(nums) {\n  if (nums.length === 0) return 0;\n  let sum = 0;\n  for (let i = 0; i < nums.length; i++) sum += nums[i];\n  return sum / nums.length;\n}",
  );
  assert.equal(goodFix.taskPass, true);

  const goodLogic = evaluateLogicPuzzle(
    "Final assignment:\n- Amara: WASM\n- Ben: WebNN\n- Chen: WebGPU",
  );
  assert.equal(goodLogic.taskPass, true);
  const wrongLogic = evaluateLogicPuzzle("Amara: WebNN, Ben: WebGPU, Chen: WASM");
  assert.equal(wrongLogic.taskPass, false);
  assert.equal(wrongLogic.scoreLabel, "Deduction 0/3");

  const goodSummary = evaluateStructuredSummary(
    "- 4-bit quantization shrank downloads to 260 MB.\n- WebGPU decode rose from 18 to 64 tok/s.\n- Memory fell 76% so three models share one tab.\nRisk: CPU-only laptops fall back to slower int8 WASM.",
  );
  assert.equal(goodSummary.taskPass, true);
});

// ── 3. Efficiency Math, Word-Level LCS Diff & OWASP-Safe .md/.csv/.json ─────

test("computeEfficiencyMetrics, computeWordDiff, and OWASP-safe .md/.csv/.json exporters", () => {
  const bonsaiEff = computeEfficiencyMetrics({
    paramsMillions: 1700,
    weightBytes: 291056445,
    decodeTokPerSec: 52.9,
    ttftMs: 520,
  });
  assert.equal(bonsaiEff.paramsPerByte, 5.84);
  assert.equal(bonsaiEff.bitsPerParam, 1.37);
  assert.ok(bonsaiEff.tokPerSecPerGB > 180);

  const diff = computeWordDiff("Ada Lovelace lived in London", "Ada Lovelace coded in Bristol");
  assert.ok(diff.similarityPct > 40 && diff.similarityPct < 80);
  assert.equal(diff.removedWords, 2);
  assert.equal(diff.addedWords, 2);
  assert.ok(diff.ops.some((o) => o.kind === "del"));
  assert.ok(diff.ops.some((o) => o.kind === "ins"));

  // OWASP spreadsheet formula injection neutralization
  assert.equal(sanitizeReportText('=CMD("calc")'), '\'=CMD("calc")');
  assert.equal(sanitizeReportText("+SUM(A1:A2)"), "'+SUM(A1:A2)");
  assert.equal(sanitizeReportText("-1+1"), "'-1+1");
  assert.equal(sanitizeReportText("@HYPERLINK()"), "'@HYPERLINK()");
  assert.equal(escapeCsvCell('=1+1,"quoted"'), '"\'=1+1,""quoted"""');

  const sampleResults = [
    {
      id: "bonsai",
      name: "PrismML Bonsai 1.7B (1-Bit)",
      archTag: "1-Bit q1 Qwen3",
      hfRepo: "onnx-community/Bonsai-1.7B-ONNX",
      license: "Apache-2.0",
      device: "webgpu",
      dtype: "q1",
      sizeMB: 300.2,
      paramsMillions: 1700,
      efficiency: bonsaiEff,
      ttftMs: 520,
      decodeTokPerSec: 52.9,
      genMs: 879,
      inputTokens: 51,
      generatedTokens: 20,
      evaluation: { jsonValid: true, strictRawJson: true, schemaPass: true, taskPass: true, scoreLabel: "JSON + Schema Pass", details: "5 keys" },
      answer: '=INJECT{"name":"Elena"}',
      nanCount: 0,
    },
  ];

  const csv = buildCsvBenchmark({ presetLabel: "Strict JSON", raceMode: "sequential", results: sampleResults });
  assert.match(csv, /^model_id,model_name,architecture,/);
  assert.match(csv, /'=INJECT/);

  const md = buildMarkdownDossier({
    presetLabel: "Strict JSON",
    prompt: "Extract JSON",
    temperature: 0,
    maxTokens: 144,
    raceMode: "sequential",
    deviceSummary: "apple / metal-3",
    results: sampleResults,
  });
  assert.match(md, /^# Pocket Architecture Arena — Benchmark Dossier/);
  assert.match(md, /PrismML Bonsai 1\.7B/);

  const json = JSON.parse(
    buildJsonBenchmark({
      presetId: "strict-json",
      presetLabel: "=InjectedPreset",
      prompt: "Extract JSON",
      results: sampleResults,
    }),
  );
  assert.equal(json.schema, ARENA_SCHEMA_VERSION);
  assert.equal(json.benchmark.presetLabel, "'=InjectedPreset");
  assert.equal(json.results[0].output, '\'=INJECT{"name":"Elena"}');
});

// ── 4. StageWorkerClient, SVG Chart, Diff DOM Renderer & WebMCP Tools ───────

test("StageWorkerClient FIFO + streaming, pure-DOM SVG chart, diff renderer, and WebMCP registration", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker file for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "Bonsai 1.7B",
    workerUrl: WORKER_URLS.bonsai,
    workerFactory: () => fakeWorker,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent load calls must coalesce");
  fakeWorker.emit({ type: "ready", device: "webgpu", dtype: "q1" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.dtype, "q1");
  assert.equal(r2.device, "webgpu");

  const tokens = [];
  const req1 = client.request({ type: "generate", prompt: "hi" }, { onToken: (t) => tokens.push(t.text) });
  const req2 = client.request({ type: "generate", prompt: "second" });
  assert.equal(fakeWorker.posted.length, 2, "second request must wait in FIFO queue");

  fakeWorker.emit({ type: "token", id: fakeWorker.posted[1].id, text: "{", ttftMs: 410 });
  assert.deepEqual(tokens, ["{"]);
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, answer: '{"ok":true}' });
  assert.equal((await req1).answer, '{"ok":true}');
  assert.equal(fakeWorker.posted.length, 3);

  await client.dispose("stopped");
  await assert.rejects(req2, (err) => isDisposedError(err));
  assert.equal(fakeWorker.terminated, true);

  await yieldToMain();

  // Pure-DOM SVG chart & diff renderer
  const fakeDoc = createMinimalDoc();
  const host = fakeDoc.createElement("div");
  const svg = renderThroughputSvgChart(fakeDoc, host, {
    metric: "tokPerSec",
    rows: [
      { shortName: "Granite 4.0-H", subLabel: "Mamba-2 · q4", value: 77.7, colorToken: "accent" },
      { shortName: "Bonsai 1.7B", subLabel: "1-Bit · q1", value: 52.9, colorToken: "good" },
    ],
  });
  assert.equal(svg.tag, "svg");
  assert.equal(svg.attrs.role, "img");
  assert.ok(svg.children.some((c) => c.tag === "title"));
  assert.ok(svg.children.some((c) => c.tag === "rect" && c.attrs.class === "aa-chart-bar-good"));

  const diffNode = fakeDoc.createElement("div");
  const diffRes = renderWordDiffToNode(fakeDoc, diffNode, "hello world", "hello webgpu");
  assert.equal(diffRes.removedWords, 1);
  assert.equal(diffRes.addedWords, 1);
  assert.ok(diffNode.children.some((c) => c.tag === "del"));
  assert.ok(diffNode.children.some((c) => c.tag === "ins"));

  // WebMCP registration + AbortController teardown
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
  const reg = registerArenaWebMcpTools(
    {
      getState: () => ({ presetId: "strict-json", completedCount: 3 }),
      selectPreset: ({ presetId }) => ({ ok: true, presetId }),
      exportDossier: (fmt) => `dossier:${fmt}`,
    },
    fakeCtx,
  );
  assert.deepEqual(reg.registered, [
    "inspect_arena_state",
    "select_stress_preset",
    "export_arena_dossier",
  ]);
  assert.equal((await tools.get("inspect_arena_state").execute()).completedCount, 3);
  assert.equal((await tools.get("export_arena_dossier").execute({ format: "csv" })), "dossier:csv");
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 5. Static Design-System, Local 4.3.2 Pin, Show-Code, Thumb & Wiring Gates ─

test("showcases/arch-arena static invariants: zero hex, zero HTML injection, local 4.3.2 pins, balanced show-code, thumb & wiring", () => {
  const html = read("showcases/arch-arena/index.html");
  const css = read("showcases/arch-arena/styles.css");
  const appJs = read("showcases/arch-arena/app.js");
  const coreJs = read("showcases/arch-arena/arena-core.mjs");
  const graniteW = read("showcases/arch-arena/granite-worker.js");
  const bonsaiW = read("showcases/arch-arena/bonsai-worker.js");
  const bagW = read("showcases/arch-arena/baguettotron-worker.js");
  const mnnW = read("showcases/arch-arena/mnn-pocket-worker.js");
  const manifest = read("showcases/arch-arena/manifest.webmanifest");
  const iconSvg = read("showcases/arch-arena/icon.svg");

  // App-first ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover, ?standalone=1, shared loaders, dialog
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/arch-arena\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/arena\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Zero camera/mic APIs
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["arena-core.mjs", coreJs],
  ]) {
    assert.doesNotMatch(src, /getUserMedia|MediaRecorder|AudioWorklet/i, `${name} must stay zero camera/mic`);
  }

  // Local @huggingface/transformers@4.3.2 pins strictly inside the 3 dedicated workers ONLY;
  // mnn-pocket-worker.js uses shared ../../lib/webai.js (3.7.5)
  const expectedPin = 'const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";';
  assert.ok(graniteW.includes(expectedPin), "granite-worker.js must pin 4.3.2 locally");
  assert.ok(bonsaiW.includes(expectedPin), "bonsai-worker.js must pin 4.3.2 locally");
  assert.ok(bagW.includes(expectedPin), "baguettotron-worker.js must pin 4.3.2 locally");
  assert.match(mnnW, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/, "mnn-pocket-worker.js must use shared lib/webai.js");
  assert.doesNotMatch(mnnW, /cdn\.jsdelivr\.net/, "mnn-pocket-worker.js must not hardcode CDN URLs");

  for (const [name, src] of [["index.html", html], ["app.js", appJs], ["arena-core.mjs", coreJs]]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not embed CDN URLs`);
  }

  // Zero @version: prose punctuation anywhere in owned showcase files
  for (const [name, src] of [
    ["index.html", html],
    ["styles.css", css],
    ["app.js", appJs],
    ["arena-core.mjs", coreJs],
    ["granite-worker.js", graniteW],
    ["bonsai-worker.js", bonsaiW],
    ["baguettotron-worker.js", bagW],
    ["mnn-pocket-worker.js", mnnW],
    ["manifest.webmanifest", manifest],
  ]) {
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: punctuation`);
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
    ["arena-core.mjs", coreJs],
    ["granite-worker.js", graniteW],
    ["bonsai-worker.js", bonsaiW],
    ["baguettotron-worker.js", bagW],
    ["mnn-pocket-worker.js", mnnW],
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
    ["arena-core.mjs", coreJs],
    ["granite-worker.js", graniteW],
    ["bonsai-worker.js", bonsaiW],
    ["baguettotron-worker.js", bagW],
    ["mnn-pocket-worker.js", mnnW],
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
  assert.match(css, /input\[type="range"\][\s\S]*min-block-size:\s*44px/);

  // Valid PWA manifest matching DOCUMENT_FILE_HANDLERS & local icon.svg
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Arch Arena");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.deepEqual(parsedManifest.file_handlers[0].accept["text/plain"], [".txt"]);
  assert.deepEqual(parsedManifest.file_handlers[0].accept["text/markdown"], [".md", ".markdown"]);
  assert.deepEqual(parsedManifest.file_handlers[0].accept["application/json"], [".json"]);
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

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w29-arena-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/arch-arena.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/arch-arena.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 10000, "arch-arena.webp must be a real captured image");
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

  const wiringPath = join(ROOT, "reports/w29-arena-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w29-arena-wiring.json must exist");
  const wiringRaw = readFileSync(wiringPath, "utf8");
  assert.doesNotMatch(wiringRaw, /@\d+\.\d+\.\d+:/, "wiring JSON must not contain @version: prose punctuation");
  const wiring = JSON.parse(wiringRaw);
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(wiring.usesTransformers432, true);
  assert.equal(wiring.runtimePinAllowlistEntry.version, "4.3.2");
  assert.equal(wiring.workerSubdomainEntry.host, "arena.webai.show");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "DOCUMENT_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "arena.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/arch-arena\.webp/);
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="workflows"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:arch-arena");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/arch-arena/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
