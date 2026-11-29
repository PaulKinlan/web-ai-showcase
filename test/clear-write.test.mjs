// Unit, XSS-safe ingestion, readability, LCS diff/hunks, CSS.highlights / <mark> fallback,
// 24 kHz spoken-clause timeline, OWASP CSV/MD/JSON exports, FIFO worker lifecycle, Built-in AI,
// WebMCP, NON_LITERAL_STAGE_PATTERNS, and static/design-system contract tests for
// /showcases/clear-write/ (Clear Write).

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  applyHunkDecisionsToClause,
  buildClauseDiffHunks,
  buildReaderHighlightSpans,
  buildSpokenClauseTimeline,
  composeAcceptedDocument,
  computeReadabilityMetrics,
  DISCLAIMER_TEXT,
  DOCUMENT_PRESETS,
  escapeCsvCell,
  escapeMarkdownInline,
  EXPORT_CSV_COLUMNS,
  extractTextFromUntrustedHtml,
  findActiveSpokenClause,
  formatWritingJson,
  formatWritingMarkdown,
  formatWritingReportCsv,
  getPresetById,
  KITTEN_VOICES,
  parseDocumentUpload,
  READER_LEADINGS,
  READER_MEASURES,
  READER_TINTS,
  READER_TRACKINGS,
  SAMPLE_RATE,
  segmentDocumentClauses,
  segmentTextByHighlights,
  STAGE1_REPO,
  STAGE1_SIZE_MB,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  STAGE3_REPO,
  STAGE3_SIZE_MB,
  TOTAL_CORE_PACK_SIZE_MB,
} from "../showcases/clear-write/write-core.mjs";
import {
  applyReaderHighlights,
  isDisposedError,
  probeBuiltInAi,
  registerClearWriteWebMcpTools,
  StageWorkerClient,
  supportsCustomHighlights,
  wirePasteText,
  WORKER_URLS,
} from "../showcases/clear-write/app.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/clear-write");
const read = (p) => readFileSync(join(ROOT, p), "utf8");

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

// ── 1. Presets, XSS-Safe Ingestion, Readability & Diff Hunks ─────────────────

test("presets, XSS-safe .html/.md/.txt parsing, readability metrics, and Accept/Reject hunks work", () => {
  assert.equal(DOCUMENT_PRESETS.length, 4);
  assert.equal(KITTEN_VOICES.length, 8);
  assert.equal(READER_MEASURES.length, 3);
  assert.equal(READER_LEADINGS.length, 3);
  assert.equal(READER_TRACKINGS.length, 3);
  assert.equal(READER_TINTS.length, 4);
  assert.match(DISCLAIMER_TEXT, /Zero-egress/i);
  assert.equal(getPresetById("legal-clause").badge, "Legal");
  assert.equal(getPresetById("missing"), null);

  for (const preset of DOCUMENT_PRESETS) {
    const clauses = segmentDocumentClauses(preset.rawText);
    assert.ok(clauses.length >= 3, `${preset.id} must have >= 3 clauses`);
    const metrics = computeReadabilityMetrics(preset.rawText);
    assert.ok(metrics.words >= 30);
    assert.ok(metrics.fleschEase >= 0 && metrics.fleschEase <= 100);
  }

  // Untrusted HTML: dangerous tags stripped deterministically without innerHTML
  const html =
    "<html><head><title>Draft Policy</title></head><body><script>alert(1)</script><style>.x{}</style><p>First sentence here.</p><p>Second sentence here.</p></body></html>";
  const parsedHtml = parseDocumentUpload(html, "policy.html");
  assert.equal(parsedHtml.format, "html");
  assert.equal(parsedHtml.title, "Draft Policy");
  assert.doesNotMatch(parsedHtml.text, /alert\(1\)|<script>/i);
  assert.match(parsedHtml.text, /First sentence here\./);

  const strippedOnly = extractTextFromUntrustedHtml(
    "<svg onload=alert(9)></svg><b>Clean prose</b>",
  );
  assert.equal(strippedOnly, "Clean prose");

  const parsedMd = parseDocumentUpload(
    "# Consent Form\n\n**Patients** must read [this guide](https://example.invalid).",
    "consent.md",
  );
  assert.equal(parsedMd.format, "md");
  assert.equal(parsedMd.title, "Consent Form");
  assert.equal(parsedMd.text, "Consent Form\nPatients must read this guide.");

  assert.throws(() => parseDocumentUpload("", "empty.txt"), /no readable text/i);
  assert.throws(() => parseDocumentUpload("%PDF-1.7", "doc.pdf"), /Unsupported binary/i);
  assert.throws(() => parseDocumentUpload("abc\u0000def", "bad.txt"), /NUL bytes/i);

  // Word-level diff hunks + Accept/Reject decisions
  const orig = "Yesterday i has went to the store and buyed monitors.";
  const corr = "Yesterday I went to the store and bought monitors.";
  const { hunks } = buildClauseDiffHunks("c1", orig, corr, "grammar");
  assert.equal(hunks.length, 2);
  assert.equal(hunks[0].originalText, "i has");
  assert.equal(hunks[0].proposedText, "I");
  assert.equal(hunks[1].originalText, "buyed");
  assert.equal(hunks[1].proposedText, "bought");

  // Accept only first hunk, reject second
  hunks[0].status = "accepted";
  hunks[1].status = "rejected";
  const partial = applyHunkDecisionsToClause(orig, corr, hunks);
  assert.equal(partial, "Yesterday I went to the store and buyed monitors.");

  hunks[1].status = "accepted";
  const full = composeAcceptedDocument(
    [{ id: "c1", text: orig }],
    { c1: { grammarText: corr, grammarHunks: hunks } },
    { activeLayer: "grammar" },
  );
  assert.equal(full, corr);
});

// ── 2. CSS.highlights / <mark> Fallback & 24 kHz Spoken Timeline ──────────────

test("applyReaderHighlights (<mark> fallback) and buildSpokenClauseTimeline work", () => {
  const displayText = "Yesterday I went to the store and bought monitors.";
  const clauses = [{ id: "c1", text: displayText }];
  const clauseStates = {
    c1: {
      grammarHunks: [{
        id: "h1",
        status: "accepted",
        originalText: "i has went",
        proposedText: "I went",
      }],
    },
  };
  const spans = buildReaderHighlightSpans(displayText, {
    clauses,
    clauseStates,
    activeSpokenText: displayText,
  });
  assert.ok(spans.some((s) => s.kind === "spoken-active"));

  const segs = segmentTextByHighlights(displayText, spans);
  assert.equal(segs.length, 1);

  const fakeNodes = [];
  const fakeSurface = {
    textContent: "",
    replaceChildren(...children) {
      fakeNodes.length = 0;
      fakeNodes.push(...children);
    },
  };
  const fakeDoc = {
    createTextNode(t) {
      return { nodeType: 3, textContent: t };
    },
    createElement(tag) {
      return { tagName: tag.toUpperCase(), className: "", textContent: "" };
    },
  };

  assert.equal(supportsCustomHighlights(null, null), false);
  const res = applyReaderHighlights(fakeSurface, displayText, spans, {
    preferCustomHighlights: false,
    cssObj: null,
    HighlightCtor: null,
    doc: fakeDoc,
  });
  assert.equal(res.mode, "mark-fallback");
  assert.equal(res.rangeCount, 1);
  assert.ok(
    fakeNodes.some((n) => n.tagName === "MARK" && n.className.includes("cw-mark-spoken-active")),
  );

  const timeline = buildSpokenClauseTimeline(
    [
      { text: "First clause.", ipa: "fɜːst", tokenCount: 10, samples: 24000 },
      { text: "Second clause.", ipa: "sɛkənd", tokenCount: 12, samples: 36000 },
    ],
    SAMPLE_RATE,
  );
  assert.equal(timeline.length, 2);
  assert.equal(timeline[0].startSec, 0);
  assert.equal(timeline[0].endSec, 1);
  assert.equal(timeline[1].startSec, 1);
  assert.equal(timeline[1].endSec, 2.5);
  assert.equal(findActiveSpokenClause(timeline, 0.4).index, 0);
  assert.equal(findActiveSpokenClause(timeline, 1.8).index, 1);
});

// ── 3. OWASP Formula-Safe CSV, Escaped Markdown & JSON upstreamModel ─────────

test("exports enforce OWASP CSV neutralization, Markdown escaping, and upstreamModel JSON metadata", () => {
  assert.equal(escapeCsvCell("=CMD()"), `"'=CMD()"`);
  assert.equal(escapeCsvCell("  +SUM(A1)"), `"'  +SUM(A1)"`);
  assert.equal(escapeCsvCell("\t-1"), `"'\t-1"`);
  assert.equal(escapeCsvCell("@evil"), `"'@evil"`);
  assert.equal(escapeMarkdownInline("a|b*c#d\ne"), "a\\|b\\*c\\#d e");

  const emptyCsv = formatWritingReportCsv({});
  assert.equal(emptyCsv, `${EXPORT_CSV_COLUMNS.join(",")}\r\n`);

  const clauses = [{ id: "c1", clauseNumber: "C1", text: '=HYPERLINK("http://evil")' }];
  const clauseStates = { c1: { grammarText: "Safe text.", grammarHunks: [] } };
  const csv = formatWritingReportCsv({ clauses, clauseStates });
  assert.match(csv, /"'=HYPERLINK\(""http:\/\/evil""\)"/);

  const md = formatWritingMarkdown({
    title: "Draft | *Review* #1",
    format: "md",
    acceptedText: "Safe text.",
    clauses,
    clauseStates,
    timings: { stage1Ms: 42, stage2Ms: 18, stage3Ms: 55 },
  });
  assert.match(md, /Draft \\\| \\\*Review\\\* \\#1/);

  const json = JSON.parse(
    formatWritingJson({
      title: "Clear Write",
      format: "txt",
      originalText: "Old",
      acceptedText: "New",
      clauses,
      clauseStates,
    }),
  );
  assert.equal(json.pipeline.stage1.upstreamModel, "pszemraj/grammar-synthesis-small");
  assert.equal(json.pipeline.stage2.upstreamModel, "KittenML/kitten-tts-nano-0.8-int8");
  assert.equal(json.pipeline.stage3.upstreamModel, "agentlans/flan-t5-small-simplifier");
});

// ── 4. StageWorkerClient FIFO, wirePasteText, Built-in AI & WebMCP ───────────

test("StageWorkerClient enforces coalesced load, FIFO queue, streaming, isDisposed, and dispose()", async () => {
  const spawned = [];
  const client = new StageWorkerClient({
    label: "Stage1",
    workerUrl: "https://example.invalid/stage1.js",
    supportsDispose: true,
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit({ type: "ready", device: "wasm" });
  await Promise.all([l1, l2]);

  const streamed = [];
  const p1 = client.request("run", { text: "msg 1" }, (txt) => streamed.push(txt));
  const p2 = client.request("run", { text: "msg 2" });
  const req1 = spawned[0].posted.find((m) => m.type === "run");
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  spawned[0].emit({ type: "stream", id: req1.id, text: "fixed" });
  assert.deepEqual(streamed, ["fixed"]);
  spawned[0].emit({ type: "result", id: req1.id, output: "fixed 1" });
  await p1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 2);

  client.dispose("Released");
  await assert.rejects(p2, (err) => isDisposedError(err));
  assert.equal(spawned[0].terminated, true);
  assert.equal(spawned[0].posted.some((m) => m.type === "dispose"), true);
  assert.equal(isDisposedError({ cancelledByEpoch: true }), true);
});

test("wirePasteText, probeBuiltInAi, and registerClearWriteWebMcpTools work cleanly", async () => {
  const listeners = {};
  const fakeTarget = {
    addEventListener(type, fn) {
      listeners[type] = fn;
    },
    removeEventListener(type) {
      delete listeners[type];
    },
  };
  let pastedText = null;
  let pastedFiles = null;
  const fakeDoc = { activeElement: { tagName: "BODY" } };
  const cleanup = wirePasteText({
    target: fakeTarget,
    doc: fakeDoc,
    onText: (t) => {
      pastedText = t;
    },
    onFiles: (f) => {
      pastedFiles = f;
    },
  });

  listeners.paste({
    defaultPrevented: true,
    clipboardData: { getData: () => "ignored" },
    preventDefault() {},
  });
  assert.equal(pastedText, null);

  fakeDoc.activeElement = { tagName: "TEXTAREA" };
  listeners.paste({
    defaultPrevented: false,
    clipboardData: { getData: () => "ignored" },
    preventDefault() {},
  });
  assert.equal(pastedText, null);

  fakeDoc.activeElement = { tagName: "BODY" };
  listeners.paste({
    defaultPrevented: false,
    clipboardData: { getData: () => "Draft text pasted" },
    preventDefault() {},
  });
  assert.equal(pastedText, "Draft text pasted");

  listeners.paste({
    defaultPrevented: false,
    clipboardData: { files: [{ name: "notes.md" }] },
    preventDefault() {},
  });
  assert.equal(pastedFiles.length, 1);
  cleanup();

  // Built-in AI probe: unavailable + available mocks
  const emptyCaps = await probeBuiltInAi({});
  assert.equal(emptyCaps.anyAvailable, false);

  const fullCaps = await probeBuiltInAi({
    LanguageDetector: { availability: async () => "available" },
    Summarizer: { availability: async () => "downloadable" },
    Translator: { availability: async () => "unavailable" },
  });
  assert.equal(fullCaps.languageDetector.availability, "available");
  assert.equal(fullCaps.summarizer.availability, "downloadable");
  assert.equal(fullCaps.anyAvailable, true);

  // WebMCP 2-arg registerTool(def, { signal })
  const unregistered = [];
  const names = [];
  const fakeMc = {
    registerTool(def, opts) {
      assert.ok(opts && opts.signal, "must pass { signal } as 2nd argument");
      names.push(def.name);
    },
    unregisterTool(name) {
      unregistered.push(name);
    },
  };
  const res = registerClearWriteWebMcpTools(
    {
      proofAndSimplify: async () => ({ ok: true }),
      getReadabilityReport: () => ({ ok: true }),
      selectPreset: async () => ({ ok: true }),
      decideHunk: () => ({ ok: true }),
      buildExport: () => ({ filename: "a.md", content: "" }),
    },
    { doc: {}, nav: { modelContext: fakeMc } },
  );
  assert.ok(names.includes("clear_write_proof_and_simplify"));
  assert.ok(names.includes("clear_write_readability_metrics"));
  assert.equal(res.registered.length, 5);
  res.cleanup();
  assert.equal(res.controller.signal.aborted, true);
  assert.equal(unregistered.length, 5);
});

// ── 5. Static, NON_LITERAL_STAGE_PATTERNS, Design System & Manifest Contracts ─

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function stripCommentsAndStringsForStageScan(src) {
  let out = "";
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    const nxt = src[i + 1];
    if (ch === "/" && nxt === "/") {
      while (i < src.length && src[i] !== "\n") {
        out += " ";
        i++;
      }
    } else if (ch === "/" && nxt === "*") {
      out += "  ";
      i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) {
        out += "  ";
        i += 2;
      }
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const q = ch;
      out += q;
      i++;
      while (i < src.length && src[i] !== q) {
        if (src[i] === "\\") {
          out += "  ";
          i += 2;
          continue;
        }
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) {
        out += q;
        i++;
      }
    } else {
      out += ch;
      i++;
    }
  }
  return out;
}

function functionRange(src, name) {
  const lines = src.split("\n");
  const start = lines.findIndex((l) =>
    new RegExp(`^export (?:async )?(?:function|class) ${name}\\b`).test(l)
  );
  assert.ok(start >= 0, `${name} not found`);
  let end = start;
  while (end < lines.length && lines[end] !== "}") end++;
  return [start + 1, end + 1];
}

function webpSize(buf) {
  assert.equal(buf.subarray(0, 4).toString(), "RIFF");
  assert.equal(buf.subarray(8, 12).toString(), "WEBP");
  const kind = buf.subarray(12, 16).toString();
  if (kind === "VP8X") return [1 + buf.readUIntLE(24, 3), 1 + buf.readUIntLE(27, 3)];
  if (kind === "VP8 ") return [buf.readUInt16LE(26) & 0x3fff, buf.readUInt16LE(28) & 0x3fff];
  if (kind === "VP8L") {
    const b = buf.readUInt32LE(21);
    return [1 + (b & 0x3fff), 1 + ((b >> 14) & 0x3fff)];
  }
  throw new Error(`unknown webp chunk ${kind}`);
}

test("clear-write satisfies app-shell, workers, NON_LITERAL_STAGE_PATTERNS, design tokens, schemas, manifest, and thumbnail", () => {
  const files = [
    "index.html",
    "styles.css",
    "app.js",
    "write-core.mjs",
    "stage1-grammar-worker.js",
    "stage3-simplifier-worker.js",
    "manifest.webmanifest",
    "icon.svg",
  ].map((f) => [f, readFileSync(join(DIR, f), "utf8")]);

  for (const [name, src] of files) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex colours`);
    assert.doesNotMatch(
      src,
      /\.innerHTML\b|outerHTML\s*=|insertAdjacentHTML/,
      `${name} must not use innerHTML`,
    );
    assert.doesNotMatch(src, /--ok\b|--err\b/, `${name} must use --good/--bad tokens`);
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@/,
      `${name} must not pin transformers CDN version`,
    );
    assert.doesNotMatch(src, /onnxruntime-web@/, `${name} must not pin ORT CDN version`);

    if (name.endsWith(".js") || name.endsWith(".mjs")) {
      const scan = stripCommentsAndStringsForStageScan(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const hit = re.exec(scan);
        assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${name}: ${hit?.[0]}`);
      }
    }
  }

  for (const workerName of ["stage1-grammar-worker.js", "stage3-simplifier-worker.js"]) {
    const wSrc = files.find(([n]) => n === workerName)[1];
    assert.equal(
      (wSrc.match(/disposeEpoch\s*\+=\s*1/g) || []).length,
      1,
      `${workerName} must bump disposeEpoch exactly once (in dispose handler only)`,
    );
    assert.equal(
      (wSrc.match(/loadEpoch\s*\+=\s*1/g) || []).length,
      1,
      `${workerName} must bump loadEpoch exactly once in dispose handler`,
    );
    assert.match(
      wSrc,
      /reqDispose !== disposeEpoch \|\| !pipe/,
      `${workerName} must re-check epoch and pipe after loadingPromise`,
    );
    assert.match(wSrc, /reqDispose/, `${workerName} missing reqDispose capture`);
    assert.match(
      wSrc,
      /err\?\.cancelledByEpoch\s*\|\|\s*err\?\.isDisposed/,
      `${workerName} missing cancel suppression`,
    );
    assert.match(wSrc, /dispose\?\.\(\)/, `${workerName} missing pipe.dispose?.()`);
  }

  const html = files.find(([n]) => n === "index.html")[1];
  for (const m of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
    const scan = stripCommentsAndStringsForStageScan(m[1]);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const hit = re.exec(scan);
      assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in inline script: ${hit?.[0]}`);
    }
  }

  assert.match(html, /<body class="app-shell">/);
  assert.match(html, /<header class="studio-bar" data-studio-bar>/);
  assert.match(html, /<nav class="studio-brand crumbs" aria-label="Breadcrumb">/);
  assert.match(html, /<main id="content" tabindex="-1">/);
  assert.match(html, /<div data-model-pack><\/div>/);
  assert.doesNotMatch(html, /class="studio-pills"/, "studio-bar must stay free of pastel pill clusters");
  assert.ok(
    html.indexOf('id="readerSurface"') < html.indexOf('id="engine-models"'),
    "Focus Reader workspace must precede Engine & Local Models section",
  );
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf("cw-stage-cards"),
    "Pack Bar must sit above .cw-stage-cards",
  );
  assert.match(html, /<link rel="manifest" href="manifest\.webmanifest" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/clear-write\/" \/>/,
  );
  assert.match(html, /https:\/\/write\.webai\.show/);
  assert.match(html, /<footer class="byline">[\s\S]*<a href="\.\.\/\.\.\/">Web AI Showcase<\/a>/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(html, /accept="\.txt,\.md,\.markdown,\.html,\.htm"/);
  assert.match(html, /<audio[\s\S]*controls[\s\S]*muted/);

  const blocks = [
    ...html.matchAll(/<details\s+class="show-code"([\s\S]*?)>\s*<summary>([\s\S]*?)<\/summary>/g),
  ];
  assert.ok(blocks.length >= 6);
  const summaries = new Set();
  for (const [, attrs, summary] of blocks) {
    assert.match(summary, /^Show the code — /);
    assert.ok(!summaries.has(summary));
    summaries.add(summary);
    const src = /data-src="\.\/([^"]+)"/.exec(attrs)[1];
    const [a, b] = /data-lines="(\d+)-(\d+)"/.exec(attrs).slice(1).map(Number);
    const fnName = /— (\w+)(\(\))?"/.exec(/data-label="([^"]+)"/.exec(attrs)[0])[1];
    const file = readFileSync(join(DIR, src), "utf8");
    assert.deepEqual([a, b], functionRange(file, fnName), `${src} ${fnName} data-lines`);
  }

  const js = files.find(([n]) => n === "app.js")[1];
  assert.match(js, /modelId: "Xenova\/grammar-synthesis-small"/);
  assert.match(js, /modelId: "KittenML\/kitten-tts-nano-0\.8-int8"/);
  assert.match(js, /modelId: "grazh\/agentlans-flan-t5-small-simplifier-onnx-v2"/);
  assert.match(js, /\.\.\/\.\.\/models\/kitten-tts-nano-0-8\/worker\.js/);
  assert.match(js, /tuckIndividual:\s*true/);
  assert.doesNotMatch(js, /tuckIndividual:\s*false/);
  assert.equal((js.match(/group: false/g) || []).length, 3);
  assert.match(js, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s3ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /getSnapshot\?\.\(\)/);
  assert.match(js, /function clearInputError\(\)/);
  assert.match(js, /finally\s*\{[\s\S]*state\.readingFile\s*=\s*false/);
  assert.match(js, /CSS\.highlights|supportsCustomHighlights/);

  assert.equal(STAGE1_REPO, "Xenova/grammar-synthesis-small");
  assert.equal(STAGE2_REPO, "KittenML/kitten-tts-nano-0.8-int8");
  assert.equal(STAGE3_REPO, "grazh/agentlans-flan-t5-small-simplifier-onnx-v2");
  assert.equal(STAGE1_SIZE_MB, 95);
  assert.equal(STAGE2_SIZE_MB, 27.6);
  assert.equal(STAGE3_SIZE_MB, 98);
  assert.equal(TOTAL_CORE_PACK_SIZE_MB, 122.6);
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage1)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage2)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage3)));

  const css = files.find(([n]) => n === "styles.css")[1];
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /min-block-size:\s*48px/);
  assert.match(css, /@container studio/);
  assert.match(css, /::highlight\(cw-spoken-active\)/);
  assert.match(css, /\.cw-meta-pill\s*\{[^}]*max-inline-size:\s*100%/s);
  assert.match(css, /\.cw-meta-pill\s*\{[^}]*text-overflow:\s*ellipsis/s);
  const fileBtnRule = css.match(/\.file-btn\s*\{[^}]*\}/)?.[0] || "";
  assert.doesNotMatch(fileBtnRule, /dashed/, ".file-btn action control must use a crisp solid border");

  const manifest = JSON.parse(read("showcases/clear-write/manifest.webmanifest"));
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.equal(manifest.icons?.[0]?.src, "icon.svg");
  assert.ok(manifest.file_handlers?.[0]?.accept?.["text/plain"]?.includes(".txt"));
  assert.ok(manifest.file_handlers?.[0]?.accept?.["text/plain"]?.includes(".md"));
  assert.ok(manifest.file_handlers?.[0]?.accept?.["text/html"]?.includes(".html"));

  assert.equal(existsSync(join(DIR, "acceptance.json")), false, "acceptance.json must not exist");
  const suite = JSON.parse(read("showcases/clear-write/conformance.json"));
  assert.deepEqual(validateSuite(suite), []);
  const critique = JSON.parse(read("showcases/clear-write/_questions.json"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(critique.guidanceConsulted.length >= 3);

  const thumbPath = join(ROOT, "showcases/thumbs/clear-write.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/clear-write.webp missing");
  const [w, h] = webpSize(readFileSync(thumbPath));
  assert.equal(w, 1080, `Expected 1080px width, got ${w}`);
  assert.equal(h, 720, `Expected 720px height, got ${h}`);
  assert.equal(Math.round((w / h) * 100), 150, `Expected 3:2 thumbnail, got ${w}x${h}`);
  assert.ok(statSync(thumbPath).size < 150 * 1024, "Thumbnail must be < 150 KB");
});
