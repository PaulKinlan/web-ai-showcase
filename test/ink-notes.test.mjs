// Comprehensive browser-free unit & structural contract tests for
// /showcases/ink-notes/ (Signature Showcase: Ink Notes — Curled-Page Dewarp & Handwritten Notebook Digitizer).

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  applyFixedRule,
  applyProofDecisions,
  buildAuditJsonExport,
  buildMarkdownExport,
  buildPlainTextExport,
  clampBox,
  computeBoxStats,
  computeCropRect,
  CORE_PACK_SIZE_MB,
  countWords,
  createManualBox,
  DET_LICENSE,
  DET_MODEL_ID,
  DET_SIZE_MB,
  FULL_PACK_SIZE_MB,
  getNotebookPlate,
  hitTestBox,
  isBritishSpelling,
  isCheckable,
  joinTranscriptLines,
  mapFixesToLines,
  mergeLineFragments,
  MIN_BOX_H,
  MIN_BOX_W,
  moveBox,
  normalizeDbnetRegions,
  normalizeSavedNotebook,
  NOTEBOOK_PLATES,
  pickSpellingCandidate,
  rankWrongWordCandidates,
  reorderLines,
  resizeBox,
  sanitizeReportText,
  sortReadingOrder,
  TINYFIX_LICENSE,
  TINYFIX_MODEL_ID,
  TINYFIX_REVISION,
  TINYFIX_SIZE_MB,
  TROCR_LICENSE,
  TROCR_MODEL_ID,
  TROCR_SIZE_MB,
  typoCost,
  UVDOC_LICENSE,
  UVDOC_MODEL_ID,
  UVDOC_SIZE_MB,
  WordTrie,
} from "../showcases/ink-notes/ink-notes-core.mjs";
import {
  OpfsNotebookStore,
  registerInkNotesWebMcpTools,
  scheduleBackgroundTask,
  StageProtocolClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/ink-notes/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/ink-notes");
const read = (rel) => readFileSync(join(ROOT, rel), "utf8");

// ── 1. Grounded Tier-1 CPU WASM Budgets, Revisions, Licenses & Plates ────────

test("grounded Tier-1 CPU WASM budgets (97.0 MB core / 100.55 MB with TinyFix), licenses, and notebook plates", () => {
  assert.equal(UVDOC_MODEL_ID, "PaddlePaddle/UVDoc_onnx");
  assert.equal(UVDOC_SIZE_MB, 30.0);
  assert.equal(UVDOC_LICENSE, "Apache-2.0");

  assert.equal(DET_MODEL_ID, "breezedeus/cnstd-ppocr-en_PP-OCRv3_det");
  assert.equal(DET_SIZE_MB, 3.0);
  assert.equal(DET_LICENSE, "Apache-2.0");

  assert.equal(TROCR_MODEL_ID, "Xenova/trocr-small-handwritten");
  assert.equal(TROCR_SIZE_MB, 64.0);
  assert.equal(TROCR_LICENSE, "MIT");

  assert.equal(TINYFIX_MODEL_ID, "paperweight/tinyfix");
  assert.match(TINYFIX_REVISION, /^[0-9a-f]{40}$/);
  assert.equal(TINYFIX_SIZE_MB, 3.55);
  assert.equal(TINYFIX_LICENSE, "MIT");

  assert.equal(CORE_PACK_SIZE_MB, 97.0);
  assert.equal(FULL_PACK_SIZE_MB, 100.55);
  assert.ok(CORE_PACK_SIZE_MB < 150, "core pack must stay Tier-1 (< 150 MB)");

  assert.equal(NOTEBOOK_PLATES.length, 3);
  assert.equal(getNotebookPlate("unknown").id, "field-journal");
  const photoPlate = getNotebookPlate("exercise-book-photo");
  assert.equal(photoPlate.kind, "image");
  assert.match(photoPlate.attribution, /CC BY-SA 4\.0/);
  assert.ok(existsSync(resolve(DIR, photoPlate.src)), "referenced Wikimedia photo fixture must exist");
});

// ── 2. Pure Line-Box Geometry: Normalize, Merge, Sort, Hit-Test, Edit, Crop ─

test("normalizeDbnetRegions converts pixel boxes, normalizes tilt angle, and drops micro specks", () => {
  const regions = [
    { box: { x0: 50, y0: 100, x1: 450, y1: 150 }, score: 0.91, angle: 178.4 },
    { box: { x0: 10, y0: 10, x1: 12, y1: 12 }, score: 0.8, angle: 0 }, // speck -> dropped
  ];
  const out = normalizeDbnetRegions(regions, 500, 500);
  assert.equal(out.length, 1);
  assert.equal(out[0].x, 0.1);
  assert.equal(out[0].y, 0.2);
  assert.equal(out[0].w, 0.8);
  assert.equal(out[0].h, 0.1);
  assert.equal(out[0].angle, -1.6);
  assert.equal(out[0].source, "dbnet");
});

test("mergeLineFragments combines same-baseline word boxes into full TrOCR lines without merging distinct rows", () => {
  const fragments = [
    { id: "a", x: 0.08, y: 0.12, w: 0.22, h: 0.06, score: 0.9, angle: 1 },
    { id: "b", x: 0.34, y: 0.125, w: 0.28, h: 0.058, score: 0.86, angle: -1 },
    { id: "c", x: 0.65, y: 0.122, w: 0.2, h: 0.06, score: 0.88, angle: 0 },
    { id: "d", x: 0.09, y: 0.28, w: 0.35, h: 0.06, score: 0.92, angle: 0.5 },
    { id: "e", x: 0.48, y: 0.284, w: 0.3, h: 0.058, score: 0.84, angle: 0.5 },
  ];
  const merged = mergeLineFragments(fragments);
  assert.equal(merged.length, 2);
  assert.ok(merged[0].x <= 0.081 && merged[0].x + merged[0].w >= 0.849);
  assert.equal(merged[0].mergedCount, 3);
  assert.ok(merged[1].y > merged[0].y);
  assert.equal(merged[1].mergedCount, 2);
});

test("sortReadingOrder orders slightly skewed baselines top-to-bottom then left-to-right", () => {
  const boxes = [
    { id: "row2-right", x: 0.55, y: 0.41, w: 0.3, h: 0.06 },
    { id: "row1-right", x: 0.52, y: 0.11, w: 0.3, h: 0.06 },
    { id: "row2-left", x: 0.08, y: 0.42, w: 0.3, h: 0.06 },
    { id: "row1-left", x: 0.08, y: 0.12, w: 0.3, h: 0.06 },
  ];
  const ordered = sortReadingOrder(boxes);
  assert.deepEqual(
    ordered.map((b) => b.id),
    ["row1-left", "row1-right", "row2-left", "row2-right"],
  );
});

test("hitTestBox, moveBox, resizeBox, createManualBox, reorderLines, computeCropRect, and computeBoxStats", () => {
  const b1 = clampBox({ id: "l1", x: 0.1, y: 0.2, w: 0.4, h: 0.08, score: 0.9, angle: -2, source: "dbnet" });
  const b2 = clampBox({ id: "l2", x: 0.1, y: 0.5, w: 0.4, h: 0.08, score: 1, angle: 0, source: "manual" });

  // Handle hit takes priority on selected box
  assert.deepEqual(hitTestBox([b1, b2], 0.5, 0.28, { selectedId: "l1", handleRadius: 0.03 }), {
    id: "l1",
    part: "se",
  });
  // Body hit
  assert.deepEqual(hitTestBox([b1, b2], 0.25, 0.54, { selectedId: "l1" }), { id: "l2", part: "move" });
  // Empty canvas hit
  assert.equal(hitTestBox([b1, b2], 0.95, 0.95, { selectedId: "l1" }), null);

  // Move clamps inside [0, 1]
  const moved = moveBox(b1, 0.9, -0.5);
  assert.equal(moved.x, 0.6);
  assert.equal(moved.y, 0);

  // Resize preserves minimum dimensions
  const shrunk = resizeBox(b1, "nw", 0.9, 0.9);
  assert.ok(shrunk.w >= MIN_BOX_W - 1e-5);
  assert.ok(shrunk.h >= MIN_BOX_H - 1e-5);

  // Manual creation rejects micro-drags and creates clean normalized boxes
  assert.equal(createManualBox(0.2, 0.2, 0.205, 0.205), null);
  const manual = createManualBox(0.6, 0.4, 0.2, 0.3, "m1");
  assert.equal(manual.id, "m1");
  assert.equal(manual.x, 0.2);
  assert.equal(manual.y, 0.3);
  assert.equal(manual.w, 0.4);
  assert.equal(manual.h, 0.1);
  assert.equal(manual.source, "manual");

  // Reorder
  assert.deepEqual(
    reorderLines([b1, b2], 0, 1).map((b) => b.id),
    ["l2", "l1"],
  );

  // Padded crop stays strictly inside image dimensions
  const crop = computeCropRect(b1, 600, 800);
  assert.ok(crop.sx >= 0 && crop.sy >= 0);
  assert.ok(crop.sx + crop.sw <= 600 && crop.sy + crop.sh <= 800);
  assert.ok(crop.sw > b1.w * 600 && crop.sh > b1.h * 800);

  // Stats
  const stats = computeBoxStats([b1, b2]);
  assert.equal(stats.count, 2);
  assert.equal(stats.meanAbsAngle, 1);
  assert.equal(stats.manualCount, 1);
});

// ── 3. TinyFix Contextual Core, Transcript Alignment & OWASP-Safe Exports ────

test("TinyFix core: WordTrie, QWERTY typoCost, contractions, British spelling, and contextual candidate ranking", () => {
  const trie = new WordTrie(["from", "form", "farm", "receive", "harbor"]);
  const hits = trie.search("recieve", 2);
  assert.ok(hits.some((h) => h.index === 3 && h.distance === 1));

  assert.ok(typoCost("form", "from") < typoCost("form", "desk"));
  assert.equal(applyFixedRule("dont"), "don't");
  assert.equal(applyFixedRule("i"), "I");
  assert.equal(isBritishSpelling("colour", (w) => w === "color"), true);
  assert.equal(isCheckable("letter", "Got a "), true);
  assert.equal(isCheckable("Harbor", "Got a "), false);

  const ranked = rankWrongWordCandidates(
    "form",
    [
      { word: "from", margin: 7.4, cost: typoCost("form", "from"), isKnownMixup: true },
      { word: "farm", margin: -1.2, cost: typoCost("form", "farm"), isKnownMixup: false },
    ],
    "eager",
  );
  assert.equal(ranked.accepted?.word, "from");

  const spellPick = pickSpellingCandidate([
    { word: "receive", cost: 1.2, logFrequency: -7.2, contextGain: 3.1 },
    { word: "relieve", cost: 2.8, logFrequency: -9.5, contextGain: -0.5 },
  ]);
  assert.equal(spellPick?.word, "receive");
});

test("cross-linked transcript joining, fix mapping, non-destructive proof decisions, and OWASP-safe exports", () => {
  const lines = [
    { id: "line-1", x: 0.1, y: 0.1, w: 0.8, h: 0.08, score: 0.92, angle: 0.4, source: "dbnet", text: "Got a letter form the harbor", tokens: 7, ocrMs: 520 },
    { id: "line-2", x: 0.1, y: 0.25, w: 0.8, h: 0.08, score: 0.89, angle: -0.2, source: "dbnet", text: "=SUM(A1) Their is a draft", tokens: 6, ocrMs: 490 },
  ];
  const { text, ranges } = joinTranscriptLines(lines);
  assert.equal(ranges.length, 2);
  assert.equal(countWords(text), 12);

  const formIdx = text.indexOf("form");
  const theirIdx = text.indexOf("Their");
  const mapped = mapFixesToLines(
    [
      { id: "fix-1", from: formIdx, to: formIdx + 4, original: "form", replacement: "from", kind: "context", margin: 8.1, confidence: 0.99 },
      { id: "fix-2", from: theirIdx, to: theirIdx + 5, original: "Their", replacement: "There", kind: "context", margin: 6.4, confidence: 0.98 },
    ],
    ranges,
  );
  assert.equal(mapped[0].lineId, "line-1");
  assert.equal(mapped[1].lineId, "line-2");

  const applied = applyProofDecisions(text, mapped, { "fix-1": "accept", "fix-2": "keep" });
  assert.match(applied, /letter from the harbor/);
  assert.match(applied, /Their is a draft/);

  const txtOut = buildPlainTextExport(lines, mapped, { "fix-1": "accept" });
  assert.match(txtOut, /letter from the harbor/);

  const mdOut = buildMarkdownExport({
    title: "Field Journal",
    plateId: "field-journal",
    lines,
    fixes: mapped,
    decisions: { "fix-1": "accept" },
    diagnostics: { dewarpMs: 840, correction: 0.142, detMs: 130, ocrTotalMs: 1010, ocrTokens: 13, tinyfixMs: 45 },
  });
  assert.match(mdOut, /# Field Journal/);
  assert.match(mdOut, /`form` → \*\*`from`\*\*/);

  // OWASP formula neutralization on JSON export
  assert.equal(sanitizeReportText("=HYPERLINK(\"evil\")"), `'=HYPERLINK("evil")`);
  const jsonStr = buildAuditJsonExport({
    title: "=BadTitle",
    plateId: "field-journal",
    lines,
    fixes: mapped,
    decisions: { "fix-1": "accept" },
    diagnostics: { dewarpMs: 840, correction: 0.142, detMs: 130, ocrTotalMs: 1010, ocrTokens: 13, tinyfixMs: 45, nanCount: 0 },
  });
  const parsed = JSON.parse(jsonStr);
  assert.equal(parsed.schema, "webai.ink-notes-export.v1");
  assert.equal(parsed.notebook.title, "'=BadTitle");
  assert.equal(parsed.lines[1].text, "'=SUM(A1) Their is a draft");
  assert.equal(parsed.integrity.nanCount, 0);
});

// ── 4. OPFS Notebook Persistence, StageProtocolClient & WebMCP Tools ─────────

test("OpfsNotebookStore persists, lists, and deletes notebooks in OPFS and falls back cleanly to localStorage", async () => {
  // Mock OPFS directory
  const files = new Map();
  const mockDir = {
    async getFileHandle(name, { create = false } = {}) {
      if (!files.has(name) && !create) throw new Error("NotFoundError");
      return {
        kind: "file",
        async getFile() {
          return { text: async () => files.get(name) };
        },
        async createWritable() {
          let buf = "";
          return {
            async write(chunk) {
              buf += String(chunk);
            },
            async close() {
              files.set(name, buf);
            },
          };
        },
      };
    },
    async removeEntry(name) {
      files.delete(name);
    },
    async *entries() {
      for (const [name, content] of files.entries()) {
        yield [name, { kind: "file", getFile: async () => ({ text: async () => content }) }];
      }
    },
  };
  const opfsStore = new OpfsNotebookStore({
    getDirectory: async () => ({ getDirectoryHandle: async () => mockDir }),
  });

  const saved = await opfsStore.save({
    id: "note-1",
    title: "Harbor Log",
    savedAt: "2026-12-12T20:00:00Z",
    lines: [{ id: "line-1", x: 0.1, y: 0.1, w: 0.8, h: 0.08, text: "Test note" }],
  });
  assert.equal(saved.backend, "opfs");
  const listed = await opfsStore.list();
  assert.equal(listed.length, 1);
  assert.equal(listed[0].title, "Harbor Log");
  assert.equal(await opfsStore.remove("note-1"), true);
  assert.equal((await opfsStore.list()).length, 0);

  // Fallback localStorage mode when OPFS unavailable
  const mem = new Map();
  const lsStore = new OpfsNotebookStore({
    getDirectory: async () => null,
    storage: {
      getItem: (k) => mem.get(k) ?? null,
      setItem: (k, v) => mem.set(k, v),
    },
  });
  const lsSaved = await lsStore.save({ id: "note-2", title: "Fallback Note", lines: [] });
  assert.equal(lsSaved.backend, "localStorage");
  assert.equal((await lsStore.list()).length, 1);
  assert.equal(normalizeSavedNotebook({ id: "!!!" }), null);
});

test("StageProtocolClient, yieldToMain, scheduleBackgroundTask, and WebMCP tool registration lifecycle", async () => {
  assert.ok(WORKER_URLS.uvdoc.href.endsWith("/uvdoc-worker.js"));
  assert.ok(WORKER_URLS.det.href.endsWith("/det-worker.js"));
  assert.ok(WORKER_URLS.trocr.href.endsWith("/trocr-worker.js"));
  assert.ok(WORKER_URLS.tinyfix.href.endsWith("/tinyfix-worker.js"));

  await yieldToMain();
  assert.equal(await scheduleBackgroundTask(() => 42), 42);

  let terminated = 0;
  const fakeFactory = () => ({
    state: "ready",
    ready: Promise.resolve(),
    async request(method, payload) {
      if (method === "load") return { result: { device: "wasm", storageSource: "opfs" } };
      return { result: { echoed: payload.value } };
    },
    async terminate() {
      terminated += 1;
    },
  });

  const stage = new StageProtocolClient({ label: "TestStage", name: "test", workerUrl: WORKER_URLS.uvdoc, clientFactory: fakeFactory });
  const loaded = await stage.load();
  assert.equal(loaded.device, "wasm");
  assert.equal(stage.ready, true);
  const res = await stage.run("dewarp", { value: 7 });
  assert.equal(res.echoed, 7);
  await stage.dispose();
  assert.equal(stage.ready, false);
  assert.equal(terminated, 1);

  // WebMCP 2-arg registerTool + AbortController teardown
  const tools = new Map();
  let aborted = false;
  const fakeCtx = {
    registerTool(def, opts) {
      tools.set(def.name, def);
      opts?.signal?.addEventListener("abort", () => {
        aborted = true;
      });
    },
  };
  const reg = registerInkNotesWebMcpTools(
    {
      getState: () => ({
        title: "Field Journal",
        plateId: "field-journal",
        viewMode: "boxes",
        lines: [{ id: "line-1", text: "Hello world" }],
        proofFixes: [],
        proofDecisions: {},
        diagnostics: { nanCount: 0 },
      }),
      applySettings: (s) => ({ ok: true, ...s }),
      exportContent: (fmt) => `exported:${fmt}`,
    },
    fakeCtx,
  );
  assert.deepEqual(reg.registered, ["inspect_ink_notes", "set_ink_notes_view", "export_ink_notes"]);
  assert.equal((await tools.get("inspect_ink_notes").execute()).wordCount, 2);
  assert.equal((await tools.get("set_ink_notes_view").execute({ viewMode: "wipe", splitPct: 60 })).splitPct, 60);
  assert.equal(await tools.get("export_ink_notes").execute({ format: "json" }), "exported:json");
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 5. Static Design-System, Pinning, Show-Code, Thumbnail & Critique Gates ──

test("showcases/ink-notes static invariants: app-first, zero .innerHTML, zero hex, zero 999px, zero dashed, exact pins, show-code, thumb & critique", () => {
  const html = read("showcases/ink-notes/index.html");
  const css = read("showcases/ink-notes/styles.css");
  const appJs = read("showcases/ink-notes/app.js");
  const coreJs = read("showcases/ink-notes/ink-notes-core.mjs");
  const uvdocJs = read("showcases/ink-notes/uvdoc-worker.js");
  const detJs = read("showcases/ink-notes/det-worker.js");
  const trocrJs = read("showcases/ink-notes/trocr-worker.js");
  const tinyfixJs = read("showcases/ink-notes/tinyfix-worker.js");
  const manifest = read("showcases/ink-notes/manifest.webmanifest");
  const iconSvg = read("showcases/ink-notes/icon.svg");

  // App-first ordering: workspace precedes tucked #engine-models and #about-code
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover, ?standalone=1, shared libraries, declarative dialogs
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/ink-notes\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/ink-notes\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /deleteOpfsEntries/);
  assert.match(html, /createCapture/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="cameraDialog"[^>]*closedby="any"/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(html, /id="proofPopover"[^>]*popover="auto"/);
  assert.match(html, /modern-web-guidance consulted/);

  // Exact runtime pins (ZERO new pins)
  assert.match(trocrJs, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(trocrJs, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/);
  for (const [name, src] of [
    ["uvdoc-worker.js", uvdocJs],
    ["det-worker.js", detJs],
    ["tinyfix-worker.js", tinyfixJs],
  ]) {
    assert.match(
      src,
      /https:\/\/cdn\.jsdelivr\.net\/npm\/onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/,
      `${name} must pin allowlisted onnxruntime-web 1.21.0`,
    );
    assert.match(src, /from "\.\.\/\.\.\/lib\/model-store\.mjs"/, `${name} must use OPFS lib/model-store.mjs`);
    assert.match(src, /from "\.\.\/\.\.\/lib\/worker-protocol\.js"/, `${name} must use lib/worker-protocol.js`);
  }
  assert.doesNotMatch(appJs, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/);
  assert.doesNotMatch(coreJs, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/);

  const codeFiles = [
    ["app.js", appJs],
    ["ink-notes-core.mjs", coreJs],
    ["uvdoc-worker.js", uvdocJs],
    ["det-worker.js", detJs],
    ["trocr-worker.js", trocrJs],
    ["tinyfix-worker.js", tinyfixJs],
  ];

  // Zero prose @version: tokens
  for (const [name, src] of codeFiles) {
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: tokens`);
  }

  // NON_LITERAL_STAGE_PATTERNS compliance
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of codeFiles) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML anywhere
  for (const [name, src] of [["index.html", html], ...codeFiles]) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
  }

  // Zero raw hex literals anywhere
  for (const [name, src] of [
    ["styles.css", css],
    ["index.html", html],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ...codeFiles,
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Design system hygiene
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill soup");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
  assert.match(css, /::highlight\(ink-proof-typo\)/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Valid PWA manifest & SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Ink Notes");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["image/png"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file with valid line bounds
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.ok(panels.length >= 5, `expected >= 5 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const totalLines = readFileSync(abs, "utf8").split("\n").length;
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(
      start >= 1 && end >= start && end <= totalLines,
      `invalid data-lines ${start}-${end} for ${src} (${totalLines} lines)`,
    );
  }

  // Live-captured 3:2 WebP thumbnail exists & is genuine RIFF/WEBP
  const thumbPath = join(ROOT, "showcases/thumbs/ink-notes.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/ink-notes.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000, "ink-notes.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/ink-notes/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
