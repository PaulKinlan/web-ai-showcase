// Unit, redaction policy, Zero-PHI handoff, OWASP formula-safe CSV, Markdown escaping,
// FIFO worker lifecycle, WebMCP, NON_LITERAL_STAGE_PATTERNS, and static/design-system contract tests
// for /showcases/clinical-vault/ (Clinical Vault). Browser-free & network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  ALL_HIPAA_CATEGORY_IDS,
  applyRedactionPolicy,
  CLINICAL_PRESETS,
  DEFAULT_QUICK_QUESTIONS,
  escapeCsvCell,
  escapeMarkdownInline,
  formatCleanNoteTxt,
  formatClinicalAuditJson,
  formatClinicalAuditMarkdown,
  formatPhiLedgerCsv,
  getClinicalPresetById,
  HIPAA_CATEGORIES,
  hipaaCategoryForI2b2,
  normalizeDetectedSpans,
  parseUploadedClinicalInput,
  REDACTION_MODES,
  SAFETY_NOTICE,
  segmentContextBySpan,
  STAGE1_REPO,
  STAGE1_SIZE_MB,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  TOTAL_PACK_SIZE_MB,
  verifyZeroPhiHandoff,
} from "../showcases/clinical-vault/clinical-core.mjs";
import {
  isDisposedError,
  registerClinicalWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
} from "../showcases/clinical-vault/app.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/clinical-vault");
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

// ── 1. Synthetic Presets, HIPAA Mapping & Upload Parsing ─────────────────────

test("synthetic clinical presets and HIPAA mappings cover all 4 workflows cleanly", () => {
  assert.equal(CLINICAL_PRESETS.length, 4);
  for (const p of CLINICAL_PRESETS) {
    assert.ok(
      p.text.length > 200 && p.text.length < 1800,
      `${p.id} fits comfortably inside 512 tokens`,
    );
    assert.doesNotMatch(
      p.text,
      /blood\s*type|abo\s*group|rh\s*positive|rh\s*negative/i,
      `${p.id} must omit blood type`,
    );
  }
  assert.equal(getClinicalPresetById("cardiology-discharge").badge, "Inpatient");
  assert.equal(getClinicalPresetById("missing"), null);
  assert.equal(hipaaCategoryForI2b2("STAFF"), "DOCTOR");
  assert.equal(hipaaCategoryForI2b2("HOSP"), "HOSPITAL");
  assert.equal(hipaaCategoryForI2b2("LOC"), "LOCATION");
  assert.equal(hipaaCategoryForI2b2("PHONE"), "CONTACT");
  assert.equal(hipaaCategoryForI2b2("EMAIL"), "CONTACT");
  assert.equal(hipaaCategoryForI2b2("PATORG"), "PROFESSION");
  assert.equal(HIPAA_CATEGORIES.length, ALL_HIPAA_CATEGORY_IDS.length);
  assert.equal(REDACTION_MODES.length, 3);
  assert.ok(DEFAULT_QUICK_QUESTIONS.some((q) => q.expectUnanswerable === true));
  assert.match(SAFETY_NOTICE, /not a medical device/i);
});

test("parseUploadedClinicalInput parses .txt, .md, .json, .csv and rejects invalid files", () => {
  const txt = parseUploadedClinicalInput("Patient Jane Doe seen 01/02/2026.", "note.txt");
  assert.equal(txt.format, "txt");
  assert.match(txt.text, /Jane Doe/);

  const md = parseUploadedClinicalInput(
    "# Note\nPatient Jane Doe prescribed metformin 500 mg.",
    "note.md",
  );
  assert.equal(md.format, "md");

  const jsonObj = parseUploadedClinicalInput(
    JSON.stringify({ clinical_note: "Patient Jane Doe." }),
    "note.json",
  );
  assert.equal(jsonObj.format, "json");
  assert.equal(jsonObj.text, "Patient Jane Doe.");

  const jsonArr = parseUploadedClinicalInput(
    JSON.stringify([{ text: "Note A" }, { note: "Note B" }]),
    "",
  );
  assert.equal(jsonArr.format, "json");
  assert.equal(jsonArr.noteCount, 2);
  assert.equal(jsonArr.text, "Note A\n\nNote B");

  const csv = parseUploadedClinicalInput(
    'id,clinical_note\n1,"Patient Jane Doe, DOB 01/01/1980"',
    "notes.csv",
  );
  assert.equal(csv.format, "csv");
  assert.equal(csv.text, "Patient Jane Doe, DOB 01/01/1980");

  assert.throws(() => parseUploadedClinicalInput("", "empty.txt"), /empty/i);
  assert.throws(() => parseUploadedClinicalInput("PNG", "scan.png"), /Unsupported binary/i);
  assert.throws(() => parseUploadedClinicalInput("abc\u0000def", "bad.txt"), /NUL bytes/i);
  assert.throws(() => parseUploadedClinicalInput("{bad", "bad.json"), /Invalid JSON/i);
  assert.throws(
    () => parseUploadedClinicalInput("id,clinical_note\n", "empty.csv"),
    /zero clinical note/i,
  );
  assert.throws(
    () => parseUploadedClinicalInput('id,text\n1,"unterminated', "bad.csv"),
    /Malformed CSV/i,
  );
});

// ── 2. Redaction Policy, Per-Span Overrides, Category Filters & Zero-PHI ─────

test("applyRedactionPolicy supports pseudonyms, opaque masks, audit mode, overrides, and Zero-PHI Stage 2 barrier", () => {
  const src =
    "Patient Elena Vance admitted to Harborview Clinic on 03/12/2026. Elena Vance prescribed metoprolol 50 mg.";
  const rawSpans = [
    { type: "PATIENT", start: 8, end: 19, score: 0.99, bilouPattern: "B→L" },
    { type: "HOSP", start: 32, end: 49, score: 0.97, bilouPattern: "B→L" },
    { type: "DATE", start: 53, end: 63, score: 0.98, bilouPattern: "U" },
    { type: "PATIENT", start: 65, end: 76, score: 0.96, bilouPattern: "B→L" },
  ];
  const spans = normalizeDetectedSpans(rawSpans, src);
  assert.equal(spans.length, 4);

  // Mode 1: Consistent Pseudonyms (Elena Vance appears twice -> both [PATIENT_1])
  const pseudo = applyRedactionPolicy(src, spans, { mode: "pseudonym" });
  assert.equal(
    pseudo.displayText,
    "Patient [PATIENT_1] admitted to [HOSPITAL_1] on [DATE_1]. [PATIENT_1] prescribed metoprolol 50 mg.",
  );
  assert.equal(pseudo.stage2ContextText, pseudo.displayText);
  assert.equal(pseudo.zeroPhiCheck.clean, true);
  assert.equal(pseudo.stats.coveragePct, 100);

  // Mode 2: Opaque Masks
  const opaque = applyRedactionPolicy(src, spans, { mode: "opaque" });
  assert.equal(
    opaque.displayText,
    "Patient [REDACTED] admitted to [REDACTED] on [REDACTED]. [REDACTED] prescribed metoprolol 50 mg.",
  );
  assert.equal(opaque.stage2ContextText, opaque.displayText);
  assert.equal(opaque.zeroPhiCheck.clean, true);

  // Mode 3: Audit Highlight Only still keeps Stage 2 strictly de-identified!
  const audit = applyRedactionPolicy(src, spans, { mode: "audit" });
  assert.equal(audit.displayText, src);
  assert.equal(audit.stage2ContextText, pseudo.stage2ContextText);
  assert.equal(audit.zeroPhiCheck.clean, true);

  // Category toggle (disable DATE) + per-span Keep override on span-1 (Harborview Clinic)
  const cats = new Set(ALL_HIPAA_CATEGORY_IDS.filter((c) => c !== "DATE"));
  const overrides = new Map([["span-1", "keep"]]);
  const partial = applyRedactionPolicy(src, spans, {
    mode: "pseudonym",
    enabledCategories: cats,
    spanOverrides: overrides,
  });
  assert.equal(
    partial.stage2ContextText,
    "Patient [PATIENT_1] admitted to Harborview Clinic on 03/12/2026. [PATIENT_1] prescribed metoprolol 50 mg.",
  );
  assert.equal(partial.stats.redactedSpans, 2);
  assert.equal(partial.stats.keptSpans, 2);
  assert.equal(partial.stats.coveragePct, 50);

  // Zero-PHI leak detector flags raw PHI if unmasked
  const leak = verifyZeroPhiHandoff(src, [{ hipaaCategory: "PATIENT", original: "Elena Vance" }]);
  assert.equal(leak.clean, false);
  assert.equal(leak.leakedCount, 1);

  // Highlight span segmentation
  const segs = segmentContextBySpan("Prescribed metoprolol 50 mg daily.", 11, 27);
  assert.deepEqual(segs, [
    { text: "Prescribed ", highlighted: false },
    { text: "metoprolol 50 mg", highlighted: true },
    { text: " daily.", highlighted: false },
  ]);
});

// ── 3. Exports: Clean .txt, OWASP CSV, Escaped Markdown, JSON ────────────────

test("exports enforce OWASP CSV neutralization, 0-row CSV headers, Markdown escaping, and upstreamModel JSON", () => {
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("  +SUM(A1)"), "'  +SUM(A1)");
  assert.equal(escapeCsvCell("\t-1"), "'\t-1");
  assert.equal(escapeCsvCell("\n@evil"), '"\'\n@evil"');
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const emptyCsv = formatPhiLedgerCsv([]);
  assert.equal(
    emptyCsv,
    "spanIndex,spanId,hipaaCategory,i2b2Type,status,confidence,bilouPattern,startOffset,endOffset,originalText,replacement\r\n",
  );

  const populatedCsv = formatPhiLedgerCsv([
    {
      index: 1,
      spanId: "span-0",
      hipaaCategory: "PATIENT",
      i2b2Type: "PATIENT",
      status: "redacted",
      score: 0.9876,
      bilouPattern: "B→L",
      start: 8,
      end: 19,
      original: '=HYPERLINK("http://evil")',
      replacement: "[PATIENT_1]",
    },
  ]);
  assert.match(populatedCsv, /"'=HYPERLINK\(""http:\/\/evil""\)"/);

  assert.equal(escapeMarkdownInline("a|b*c#d\ne"), "a\\|b\\*c\\#d e");

  const redaction = applyRedactionPolicy(
    "Patient Elena Vance.",
    normalizeDetectedSpans([
      { type: "PATIENT", start: 8, end: 19, score: 0.99, bilouPattern: "B→L" },
    ], "Patient Elena Vance."),
  );
  assert.equal(formatCleanNoteTxt(redaction), "Patient [PATIENT_1].");

  const md = formatClinicalAuditMarkdown({
    presetTitle: "Test | *Chart* #1",
    redactionResult: redaction,
    qaResult: {
      question: "What | meds?",
      abstained: true,
      topScore: 0.12,
      nullProb: 0.85,
      logitMargin: -2.1,
    },
    stage1Meta: { ms: 120, nanCount: 0 },
    stage2Meta: { ms: 48, nanCount: 0 },
  });
  assert.match(md, /Test \\\| \\\*Chart\\\* \\#1/);
  assert.match(md, /Not documented in chart \\\(unanswerable\\\)/);

  const json = JSON.parse(
    formatClinicalAuditJson({
      presetTitle: "Cardiology",
      redactionResult: redaction,
      qaResult: null,
      stage1Meta: { ms: 120, nanCount: 0 },
      stage2Meta: null,
    }),
  );
  assert.equal(json.pipeline.stage1.upstreamModel, "obi/deid_bert_i2b2");
  assert.equal(json.pipeline.stage2.upstreamModel, "csarron/mobilebert-uncased-squad-v2");
  assert.equal("model" in json.pipeline.stage1, false);
});

// ── 4. StageWorkerClient FIFO, isDisposed & WebMCP Registration ─────────────

test("StageWorkerClient enforces coalesced load, FIFO serialization, isDisposed, and Retry teardown", async () => {
  const spawned = [];
  const client = new StageWorkerClient({
    label: "TestDeid",
    workerUrl: "https://example.invalid/worker.js",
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

  const p1 = client.request("analyze", { text: "Note 1" });
  const p2 = client.request("analyze", { text: "Note 2" });
  const req1 = spawned[0].posted.find((m) => m.type === "analyze");
  assert.equal(spawned[0].posted.filter((m) => m.type === "analyze").length, 1);

  spawned[0].emit({ type: "result", id: req1.id, spans: [] });
  await p1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "analyze").length, 2);

  const prevSeq = client.disposeSeq;
  client.dispose("Released by user");
  assert.equal(client.disposeSeq, prevSeq + 1);
  await assert.rejects(p2, (err) => isDisposedError(err));
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.type === "dispose"));

  // Late message from terminated worker is ignored
  spawned[0].emit({ type: "result", id: 999, spans: [] });

  // Load-phase error tears down cleanly so Retry spawns a fresh worker
  const l3 = client.load();
  spawned[1].emit({ type: "error", id: null, message: "404 weights missing" });
  await assert.rejects(l3, /404 weights missing/);
  assert.equal(spawned[1].terminated, true);

  const l4 = client.load();
  assert.equal(spawned.length, 3);
  spawned[2].fail("worker crashed");
  await assert.rejects(l4, /worker crashed/);
});

test("registerClinicalWebMcpTools uses 2-arg registerTool({ signal }) and cleans up on abort", () => {
  const unregistered = [];
  const fakeMc = {
    registerTool(def, opts) {
      assert.ok(opts && opts.signal, "must pass { signal } as 2nd argument");
      assert.ok(def.name.startsWith("clinical_vault_"));
    },
    unregisterTool(name) {
      unregistered.push(name);
    },
  };
  const res = registerClinicalWebMcpTools(
    {
      getSnapshot: () => ({ ok: true }),
      selectPreset: async () => ({ ok: true }),
      askQuestion: async () => ({ ok: true }),
      buildExport: () => ({ filename: "a.txt", content: "" }),
    },
    { nav: { modelContext: fakeMc } },
  );
  assert.equal(res.registered.length, 4);
  res.cleanup();
  assert.equal(res.controller.signal.aborted, true);
  assert.equal(unregistered.length, 4);
});

// ── 5. Static, NON_LITERAL_STAGE_PATTERNS, Design System & Manifest Contracts ─

const STAGE_PATTERNS = [
  /\bmodelId\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bmodel\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bpipeline\(\s*["'`][^"'`]*["'`]\s*,\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bfrom_?pretrained\(\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/gi,
];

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

test("clinical-vault satisfies app-shell, NON_LITERAL_STAGE_PATTERNS, design tokens, show-code, manifest, and thumbnail", () => {
  const files = [
    "index.html",
    "styles.css",
    "app.js",
    "clinical-core.mjs",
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
  assert.ok(
    html.indexOf('class="studio-workspace"') < html.indexOf("<div data-model-pack></div>"),
    "Main clinical workspace must appear above Model Pack",
  );
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf("cv-loaders-strip"),
    "Pack Bar must sit above .cv-loaders-strip",
  );
  assert.doesNotMatch(html, /class="studio-pills"/, "Header must stay calm without pill cluster");
  assert.match(html, /<link rel="manifest" href="manifest\.webmanifest" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/clinical-vault\/" \/>/,
  );
  assert.match(html, /https:\/\/clinic\.webai\.show/);
  assert.match(html, /<footer class="byline">[\s\S]*<a href="\.\.\/\.\.\/">Web AI Showcase<\/a>/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(html, /accept="\.txt,\.md,\.json,\.csv"/);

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
  assert.match(js, /modelId: "onnx-community\/deid_bert_i2b2-ONNX"/);
  assert.match(js, /modelId: "onnx-community\/mobilebert-uncased-squad-v2-ONNX"/);
  assert.match(js, /tuckIndividual:\s*true/);
  assert.doesNotMatch(js, /tuckIndividual:\s*false/);
  assert.equal((js.match(/group: false/g) || []).length, 2);
  const extractedStages = new Set();
  for (const re of STAGE_PATTERNS) {
    re.lastIndex = 0;
    let m;
    while ((m = re.exec(js))) extractedStages.add(m[1]);
  }
  assert.deepEqual(
    [...extractedStages].sort(),
    ["onnx-community/deid_bert_i2b2-ONNX", "onnx-community/mobilebert-uncased-squad-v2-ONNX"],
  );
  assert.match(js, /\.subscribe\(/);
  assert.match(js, /getSnapshot\?\.\(\)/);
  assert.match(js, /operation [!=]== "releasing"/);
  assert.match(js, /stage1Busy = false/);
  assert.match(js, /capture:\s*true/);
  assert.equal(STAGE1_REPO, "onnx-community/deid_bert_i2b2-ONNX");
  assert.equal(STAGE2_REPO, "onnx-community/mobilebert-uncased-squad-v2-ONNX");
  assert.equal(STAGE1_SIZE_MB, 108.51);
  assert.equal(STAGE2_SIZE_MB, 26.9);
  assert.equal(TOTAL_PACK_SIZE_MB, 135.4);
  if (/\bTOTAL_PACK_SIZE_MB\b/.test(js)) {
    const coreImport = /import\s*\{([\s\S]*?)\}\s*from\s*["']\.\/clinical-core\.mjs["']/.exec(js);
    assert.ok(
      coreImport && /\bTOTAL_PACK_SIZE_MB\b/.test(coreImport[1]),
      "app.js references TOTAL_PACK_SIZE_MB without importing it from ./clinical-core.mjs",
    );
  }
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage1)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage2)));

  const css = files.find(([n]) => n === "styles.css")[1];
  assert.match(css, /\[hidden\]\s*\{[^}]*display:\s*none\s*!important/s);
  assert.doesNotMatch(css, /\.file-btn\s*\{[^}]*border:\s*[^;]*dashed/s);
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /@container studio/);

  const manifest = JSON.parse(read("showcases/clinical-vault/manifest.webmanifest"));
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.equal(manifest.icons?.[0]?.src, "icon.svg");
  assert.ok(manifest.file_handlers?.[0]?.accept?.["text/plain"]?.includes(".txt"));
  assert.ok(manifest.file_handlers?.[0]?.accept?.["text/markdown"]?.includes(".md"));

  const thumbPath = join(ROOT, "showcases/thumbs/clinical-vault.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/clinical-vault.webp missing");
  const [w, h] = webpSize(readFileSync(thumbPath));
  assert.equal(Math.round((w / h) * 100), 150, `Expected 3:2 thumbnail, got ${w}x${h}`);
  assert.ok(statSync(thumbPath).size < 150 * 1024, "Thumbnail must be < 150 KB");
});
