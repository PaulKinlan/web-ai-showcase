// Unit, lifecycle, concurrency and static-contract tests for models/deid-bert-i2b2/
// (obi/deid_bert_i2b2 via onnx-community/deid_bert_i2b2-ONNX + Xenova/nli-deberta-v3-xsmall Stage 2).
// Browser-free and network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ALL_PHI_TYPES,
  AUDIT_CSV_COLUMNS,
  BASICS_SUBWORD_PRESETS,
  BASICS_THRESHOLD_NOTE,
  buildBatchAuditRows,
  DEFAULT_CONFIDENCE_THRESHOLD,
  escapeCsvCell,
  evaluatePhiGold,
  formatCsv,
  formatExportJson,
  ID2LABEL,
  LICENSE,
  locateTokens,
  mapNliClassProbabilities,
  MAX_TOKENS,
  mergeBilouSpans,
  MODEL_BYTES,
  MULTI_MODEL_PRESETS,
  NUM_CATEGORIES,
  NUM_LABELS,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  parseBilouLabel,
  parseCsv,
  parseMarkdownNotes,
  parseUploadedNotes,
  PHI_CATEGORIES,
  PRACTICAL_BATCH_PRESETS,
  redactClinicalText,
  SAFETY_NOTICE,
  STAGE2_DTYPE,
  STAGE2_LICENSE,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  sweepConfidenceThresholds,
  TASK,
  THRESHOLD_SWEEP_GRID,
  UPSTREAM_MODEL,
  verifyZeroPhiHandoff,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_PERTURBATION_SUITES,
} from "../models/deid-bert-i2b2/deid-core.mjs";
import { ClinicalNliClient, DeidBertEngine } from "../models/deid-bert-i2b2/deid.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const DIR = path.join(ROOT, "models/deid-bert-i2b2");
const read = (rel) => fs.readFileSync(path.join(DIR, rel), "utf8");
const ROUTES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];
const CODE = [...ROUTES, "deid-core.mjs", "deid.js", "worker.js", "deid.css"];

test("grounded metadata, 45 BILOU labels, 11 PHI categories and presets", () => {
  assert.equal(UPSTREAM_MODEL, "obi/deid_bert_i2b2");
  assert.equal(ONNX_REPO, "onnx-community/deid_bert_i2b2-ONNX");
  assert.equal(TASK, "token-classification");
  assert.equal(LICENSE, "MIT");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(MODEL_BYTES, 108_507_617);
  assert.equal(WASM_SIZE_MB, 108.51);
  assert.equal(MAX_TOKENS, 512);
  assert.equal(VOCAB_SIZE, 28_996);
  assert.equal(NUM_LABELS, 45);
  assert.equal(NUM_CATEGORIES, 11);
  assert.equal(Object.keys(ID2LABEL).length, 45);
  assert.equal(ID2LABEL[33], "O");
  assert.equal(PHI_CATEGORIES.length, 11);
  assert.equal(ALL_PHI_TYPES.length, 11);
  assert.equal(STAGE2_REPO, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_SIZE_MB, 87.3);
  assert.equal(STAGE2_LICENSE, "MIT");
  assert.match(SAFETY_NOTICE, /100% synthetic/i);
  assert.match(SAFETY_NOTICE, /human review/i);

  assert.ok(OVERVIEW_PRESETS.length >= 4);
  assert.ok(BASICS_SUBWORD_PRESETS.length >= 2);
  assert.ok(BASICS_THRESHOLD_NOTE.gold.length >= 10);
  assert.ok(PRACTICAL_BATCH_PRESETS.length >= 2);
  assert.equal(WILD_PERTURBATION_SUITES.length, 4);
  assert.ok(MULTI_MODEL_PRESETS.length >= 4);
});

test("BILOU label parsing, WordPiece offset alignment, ## subword merging & punctuation bridging", () => {
  assert.deepEqual(parseBilouLabel("O"), { prefix: "O", type: "O" });
  assert.deepEqual(parseBilouLabel("B-STAFF"), { prefix: "B", type: "STAFF" });
  assert.deepEqual(parseBilouLabel("L-PATIENT"), { prefix: "L", type: "PATIENT" });
  assert.deepEqual(parseBilouLabel("U-AGE"), { prefix: "U", type: "AGE" });

  const text = "Dr. Sarah Jenkins (555-867-5309), 67 y.o.";
  const raw = [
    { index: 1, word: "Dr", entity: "O", score: 0.99 },
    { index: 2, word: ".", entity: "O", score: 0.99 },
    { index: 3, word: "Sarah", entity: "B-STAFF", score: 0.98 },
    { index: 4, word: "Jen", entity: "I-STAFF", score: 0.97 },
    { index: 5, word: "##kins", entity: "L-STAFF", score: 0.96 },
    { index: 6, word: "(", entity: "O", score: 0.99 },
    { index: 7, word: "555", entity: "B-PHONE", score: 0.99 },
    { index: 8, word: "-", entity: "O", score: 0.65 },
    { index: 9, word: "867", entity: "I-PHONE", score: 0.99 },
    { index: 10, word: "-", entity: "I-PHONE", score: 0.98 },
    { index: 11, word: "5309", entity: "L-PHONE", score: 0.99 },
    { index: 12, word: ")", entity: "O", score: 0.99 },
    { index: 13, word: ",", entity: "O", score: 0.99 },
    { index: 14, word: "67", entity: "U-AGE", score: 0.95 },
  ];

  const located = locateTokens(raw, text);
  assert.equal(located[2].start, 4);
  assert.equal(located[4].end, 17);

  const merged = mergeBilouSpans(raw, text, { minScore: 0.5 });
  assert.equal(merged.nanCount, 0);
  assert.equal(merged.spans.length, 3);
  assert.deepEqual(
    merged.spans.map((s) => [s.type, s.text, s.bilouPattern]),
    [
      ["STAFF", "Sarah Jenkins", "B→I→L"],
      ["PHONE", "555-867-5309", "B→I→I→L"],
      ["AGE", "67", "U"],
    ],
  );

  // Category filter & threshold filter
  const onlyAge = mergeBilouSpans(raw, text, { minScore: 0.96, allowedTypes: new Set(["AGE"]) });
  assert.equal(onlyAge.spans.length, 0);

  // NaN score counting
  const withNan = mergeBilouSpans([{ index: 1, word: "Sarah", entity: "U-STAFF", score: NaN }], "Sarah");
  assert.equal(withNan.nanCount, 1);
  assert.equal(withNan.spans.length, 0);

  // Zero-gap U->I->L date & unbroken WordPiece subword ID rescue
  const idDateText = "DOB: 04/18/1959, MRN-4829103";
  const idDateRaw = [
    { index: 1, word: "04", entity: "U-DATE", score: 1.0 },
    { index: 2, word: "/", entity: "I-DATE", score: 0.5 },
    { index: 3, word: "18", entity: "L-DATE", score: 0.502 },
    { index: 4, word: "/", entity: "O", score: 0.88 },
    { index: 5, word: "1959", entity: "U-DATE", score: 0.464 },
    { index: 6, word: "48", entity: "U-ID", score: 0.969 },
    { index: 7, word: "##29", entity: "U-PHONE", score: 0.41 },
    { index: 8, word: "##10", entity: "O", score: 0.877 },
    { index: 9, word: "##3", entity: "O", score: 0.9 },
  ];
  const idDateMerged = mergeBilouSpans(idDateRaw, idDateText, { minScore: 0.5 });
  assert.deepEqual(
    idDateMerged.spans.map((s) => [s.type, s.text]),
    [
      ["DATE", "04/18/1959"],
      ["ID", "4829103"],
    ],
  );
});

test("3 deterministic redaction modes: tag, block, and consistent synthetic surrogate", () => {
  const text = "Patient Elena Vance called Elena Vance at 555-867-5309 on 03/17/2026.";
  const spans = [
    { type: "PATIENT", start: 8, end: 19, score: 0.98 },
    { type: "PATIENT", start: 27, end: 38, score: 0.97 },
    { type: "PHONE", start: 42, end: 54, score: 0.99 },
    { type: "DATE", start: 58, end: 68, score: 0.99 },
  ];

  const tagOut = redactClinicalText(text, spans, { mode: "tag" });
  assert.equal(
    tagOut.redactedText,
    "Patient [PATIENT_1] called [PATIENT_1] at [PHONE_1] on [DATE_1].",
  );
  assert.equal(tagOut.redactedCount, 4);

  const blockOut = redactClinicalText(text, spans, { mode: "block" });
  assert.ok(!blockOut.redactedText.includes("Elena Vance"));
  assert.ok(!blockOut.redactedText.includes("555-867-5309"));
  assert.ok(blockOut.redactedText.includes("███████████"));

  const pseudoOut = redactClinicalText(text, spans, { mode: "pseudonym" });
  assert.equal(
    pseudoOut.redactedText,
    "Patient Patient Alpha called Patient Alpha at (555) 010-0101 on 01/01/2000.",
  );
});

test("gold evaluation, confidence threshold sweep, zero-PHI handoff check and dynamic NLI mapping", () => {
  const text = "Patient Jack Reacher (54) DOB 01/21/1972";
  const gold = [
    { text: "Jack Reacher", type: "PATIENT" },
    { text: "54", type: "AGE" },
    { text: "01/21/1972", type: "DATE" },
  ];
  const allSpans = [
    { type: "PATIENT", start: 8, end: 20, text: "Jack Reacher", score: 0.92 },
    { type: "AGE", start: 22, end: 24, text: "54", score: 0.62 },
    { type: "DATE", start: 30, end: 40, text: "01/21/1972", score: 0.45 },
  ];
  const sweep = sweepConfidenceThresholds(allSpans, gold, text, [0.3, 0.5, 0.8]);
  assert.equal(sweep[0].recall, 1);
  assert.equal(sweep[1].fn, 1);
  assert.equal(sweep[1].missed[0].text, "01/21/1972");
  assert.ok(sweep[2].recall < sweep[1].recall);

  const redactedClean = redactClinicalText(text, allSpans, { mode: "tag" });
  assert.equal(verifyZeroPhiHandoff(redactedClean.redactedText, redactedClean.replacements).clean, true);
  assert.equal(
    verifyZeroPhiHandoff("Patient Jack Reacher [DATE_1]", redactedClean.replacements).clean,
    false,
  );

  // Non-standard NLI classNames order must map dynamically.
  const mapped = mapNliClassProbabilities(
    [{ label: "cardiology", probs: [0.85, 0.1, 0.05], logits: [3.1, 0.2, -1.2] }],
    ["entailment", "neutral", "contradiction"],
  );
  assert.equal(mapped.indices.entailment, 0);
  assert.equal(mapped.indices.contradiction, 2);
  assert.equal(mapped.rows[0].entailment, 0.85);
  assert.equal(mapped.rows[0].contradiction, 0.05);
});

test("RFC 4180 CSV, JSON, Markdown uploads & formula-safe audit export", () => {
  assert.deepEqual(parseCsv('a,b\r\n"x, y","say ""hi"""\n'), [["a", "b"], ["x, y", 'say "hi"']]);
  assert.throws(() => parseCsv('a,"unterminated'), /unterminated/);

  const csvNotes = parseUploadedNotes(
    'id,title,note\nDS-1,Cardiology,"Patient Elena Vance seen 03/17/2026."\nDS-2,Empty,\n',
    "queue.csv",
  );
  assert.equal(csvNotes.format, "csv");
  assert.equal(csvNotes.notes.length, 1);
  assert.match(csvNotes.warnings[0], /1 empty/);

  const jsonNotes = parseUploadedNotes(
    JSON.stringify({ notes: ["First note", { id: "N2", title: "Rad", text: "Second note" }] }),
    "notes.json",
  );
  assert.equal(jsonNotes.notes.length, 2);
  assert.throws(() => parseUploadedNotes("{bad", "bad.json"), /Invalid JSON/);

  const md = parseMarkdownNotes("# Discharge\nPatient seen on **03/17/2026**.\n\n# Lab\nHbA1c 6.2%.");
  assert.equal(md.length, 2);
  assert.equal(md[0].title, "Discharge");

  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell(" +1-555-0100"), "' +1-555-0100");
  assert.equal(escapeCsvCell("@mention"), "'@mention");
  assert.equal(escapeCsvCell("\t-1"), "'\t-1");

  const auditRows = buildBatchAuditRows([
    {
      id: "DS-1",
      title: "Cardiology",
      redacted: {
        mode: "tag",
        replacements: [
          { index: 1, type: "PATIENT", group: "identity", score: 0.98, start: 8, end: 19, original: "=Elena", replacement: "[PATIENT_1]" },
        ],
      },
    },
  ]);
  const csvOut = formatCsv(auditRows, AUDIT_CSV_COLUMNS);
  assert.ok(csvOut.startsWith("noteId,noteTitle,spanIndex,category,group,score,start,end,originalText,replacement,mode\r\n"));
  assert.ok(csvOut.includes("'=Elena"));

  const jsonOut = JSON.parse(formatExportJson({ noteCount: 1 }));
  assert.equal(jsonOut.upstreamModel, UPSTREAM_MODEL);
  assert.equal(jsonOut.onnxRepo, ONNX_REPO);
});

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
    emit(type, payload) {
      for (const fn of listeners.get(type) || []) fn(payload);
    },
  };
}

test("DeidBertEngine & ClinicalNliClient: coalesced load, crash teardown + Retry, FIFO queue, isDisposed", async () => {
  const spawned = [];
  const urls = [];
  const engine = new DeidBertEngine({
    workerFactory: (url) => {
      urls.push(String(url));
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });
  await assert.rejects(engine.analyze("x"), /not initialised/);

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.match(urls[0], /deid-bert-i2b2\/worker\.js$/);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);
  spawned[0].emit("message", { data: { type: "error", id: null, message: "ONNX fetch failed" } });
  await assert.rejects(l1, /ONNX fetch failed/);
  await assert.rejects(l2, /ONNX fetch failed/);
  assert.equal(spawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 108.51 } });
  assert.equal(await retry, engine);

  // Stale worker messages ignored
  spawned[0].emit("message", { data: { type: "result", id: 1 } });
  spawned[0].emit("error", { message: "stale error" });
  assert.equal(engine.ready, true);

  const a1 = engine.analyze("note 1", { minScore: 0.4 });
  const a2 = engine.analyzeBatch(["note 2"], { minScore: 0.5 });
  let sent = spawned[1].posted.filter((m) => m.type === "analyze" || m.type === "analyzeBatch");
  assert.equal(sent.length, 1, "strict FIFO: only 1 in-flight op");
  assert.equal(sent[0].minScore, 0.4);
  spawned[1].emit("message", { data: { type: "result", id: sent[0].id, spans: [], ms: 78 } });
  assert.equal((await a1).ms, 78);

  sent = spawned[1].posted.filter((m) => m.type === "analyze" || m.type === "analyzeBatch");
  assert.equal(sent.length, 2);
  assert.equal(sent[1].type, "analyzeBatch");

  engine.dispose("Released by user");
  const err2 = await a2.catch((e) => e);
  assert.equal(err2.isDisposed, true);
  assert.ok(spawned[1].posted.some((m) => m.type === "dispose"));
  assert.equal(spawned[1].terminated, true);

  const nliSpawned = [];
  const nli = new ClinicalNliClient({
    workerFactory: (url) => {
      assert.match(String(url), /zero-shot-text\/worker\.js$/);
      const w = createFakeWorker();
      nliSpawned.push(w);
      return w;
    },
  });
  const nl = nli.load();
  nliSpawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await nl;
  const c1 = nli.classify("scrubbed", "cardiology, neurology", true);
  const cSent = nliSpawned[0].posted.filter((m) => m.type === "run");
  assert.deepEqual(cSent[0].labels, ["cardiology", "neurology"]);
  nliSpawned[0].emit("message", { data: { type: "result", id: cSent[0].id, scored: [{ label: "cardiology", score: 0.9 }] } });
  assert.equal((await c1).scored[0].label, "cardiology");
});

test("all 5 routes, worker, client and CSS satisfy static, concurrency and design-system contracts", () => {
  for (const rel of ROUTES) {
    const html = read(rel);
    assert.ok(/<main\b/.test(html), `${rel}: <main>`);
    assert.ok(html.includes('<nav class="crumbs"'), `${rel}: crumbs`);
    assert.ok(html.includes('<nav class="ladder-nav"'), `${rel}: ladder-nav`);
    assert.equal((html.match(/aria-current="page"/g) || []).length, 2, `${rel}: crumbs + ladder current`);
    assert.ok(html.includes('modelId: "onnx-community/deid_bert_i2b2-ONNX"'), `${rel}: literal modelId`);
    assert.ok(html.includes('label: "'), `${rel}: explicit loader label`);
    assert.ok(html.includes("createModelLoader") && html.includes("onDispose"), `${rel}: shared loader + onDispose`);
    assert.ok(html.includes("err?.isDisposed"), `${rel}: suppress isDisposed on Release`);
    assert.ok(html.includes('role="status"') && html.includes('aria-live="polite"'), `${rel}: live status`);
    assert.ok(/runSeq/.test(html), `${rel}: run sequencing`);
    assert.ok(html.includes("/web-ai-showcase/public/styles.css"), `${rel}: design system`);
    assert.ok(!/<button(?![^>]*type=)/.test(html), `${rel}: every <button> has explicit type`);
    assert.match(html, /100% synthetic/i, `${rel}: synthetic preset note`);
    assert.match(html, /human review/i, `${rel}: human review safety note`);

    const panels = [
      ...html.matchAll(
        /<details class="show-code" data-src="([^"]+)" data-lines="(\d+)-(\d+)" data-label="[^"]*—\s*([A-Za-z0-9_]+)[^"]*">\s*<summary>([^<]+)<\/summary>/g,
      ),
    ];
    assert.ok(panels.length >= 2, `${rel}: at least two show-code panels`);
    for (const [, src, a, b, name, summary] of panels) {
      assert.match(summary, /^Show the code — \S/, `${rel}: descriptive summary`);
      const lines = fs.readFileSync(path.resolve(path.dirname(path.join(DIR, rel)), src), "utf8").split("\n");
      assert.match(lines[Number(a) - 1], new RegExp(`(function|class)\\s+${name}\\b`), `${rel}: ${name} starts at ${a}`);
      assert.equal(lines[Number(b) - 1].trimEnd(), "}", `${rel}: ${name} closes at ${b}`);
      assert.ok(lines.slice(Number(a), Number(b) - 1).every((l) => l.trimEnd() !== "}"), `${rel}: ${name} no earlier top-level close`);
    }
  }

  const mm = read("multi-model/index.html");
  assert.ok(mm.includes('modelId: "Xenova/nli-deberta-v3-xsmall"'), "Stage 2 literal modelId");
  assert.equal((mm.match(/createModelLoader\(\{/g) || []).length, 2);
  assert.equal((mm.match(/label: "Stage [12] · /g) || []).length, 2, "explicit labels on both loaders");
  const packAt = mm.indexOf("<div data-model-pack></div>");
  assert.ok(packAt > 0 && packAt < mm.indexOf('id="s1-loader"') && packAt < mm.indexOf('id="s2-loader"'), "pack above stage cards");
  assert.ok(mm.indexOf('id="s1Err"') > mm.indexOf('id="s2-loader"'), "stage errors outside stage cards");
  assert.ok(mm.includes("clearStage2Outputs") && mm.includes("invalidateAllOutputs"), "stale Stage 2 clearing");

  const practical = read("practical/index.html");
  assert.ok(practical.includes('type="file"') && practical.includes("wireDropzone"), "file upload + drag-and-drop");
  assert.match(practical, /await yieldToMain\(\);\s*\n\s*if \(myRender !== renderSeq \|\| myVersion !== batchVersion\) return;/, "post-yield renderSeq guard");
  assert.ok(practical.includes("const myUpload = ++uploadSeq;") && practical.includes("if (myUpload !== uploadSeq) return;"), "upload sequence guard");
  assert.ok(
    practical.includes("const auditRows = buildBatchAuditRows(items);") &&
      practical.includes("renderedSnapshot.auditRows"),
    "CSV audit aligned to rendered snapshot",
  );
  assert.ok(
    practical.includes("uploadSeq++;\n        readingFile = false;"),
    "typing or preset switch resets readingFile alongside uploadSeq",
  );
  assert.ok(
    practical.includes("let loadedOk = false;") &&
      practical.includes("loadedOk = true;") &&
      practical.includes("if (loadedOk && modelReady && queueNotes.length && !processing)"),
    "failed upload preserves error status without auto-running stale queue",
  );
  assert.ok(
    practical.includes("if (!rawBatchResults?.length) return;") &&
      practical.includes("if (rawBatchResults?.length === 0) rawBatchResults = null;"),
    "mid-note-1 cancel clears empty rawBatchResults array",
  );
  assert.ok(
    mm.includes("if (s1.proof.clean)") && mm.includes("s1.proof.leakedCount"),
    "Stage 1 status derives clean/warning text and kind from s1.proof.clean",
  );
  assert.ok(
    mm.includes("followUpRun = false;\n        clearStage2Outputs();"),
    "triage label / multi-label changes clear followUpRun",
  );
  const basics = read("basics/index.html");
  assert.ok(
    basics.includes('for (const b of document.querySelectorAll("#subwordChips button")) b.disabled = busy;') &&
      /async function runAllBasics\(\)[\s\S]*?const mySeq = \+\+runSeq;/.test(basics),
    "basics runAllBasics owns one runSeq and disables preset chips while busy",
  );

  // Stage extraction contract (matches check-portfolio-acceptance.mjs STAGE_PATTERNS)
  const stageIds = new Set();
  const stageRes = [
    /\bmodelId\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
    /\bmodel\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
    /\bpipeline\(\s*["'`][^"'`]*["'`]\s*,\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  ];
  for (const rel of CODE) {
    const src = read(rel);
    for (const re of stageRes) {
      re.lastIndex = 0;
      let m;
      while ((m = re.exec(src))) stageIds.add(m[1]);
    }
  }
  assert.deepEqual([...stageIds].sort(), [
    "Xenova/nli-deberta-v3-xsmall",
    "onnx-community/deid_bert_i2b2-ONNX",
  ]);

  const css = read("deid.css");
  assert.ok(css.includes(".deid-upload:focus-within") && css.includes(".deid-upload:has(input:focus-visible)"), "upload focus ring");
  assert.ok(/\.deid-upload input\[type="file"\][^}]*inset: 0/s.test(css), "full-hitbox file input");

  for (const rel of CODE) {
    const src = read(rel);
    assert.ok(!/\.innerHTML\b/.test(src), `${rel}: no innerHTML`);
    assert.ok(!/var\(--(?:ok|err)\b/.test(src), `${rel}: --good/--bad only`);
    assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(src), `${rel}: no raw hex colours`);
    for (const m of src.match(/@huggingface\/transformers@[^\s"'`<>]*/g) || []) {
      assert.equal(m, "@huggingface/transformers@3.7.5", `${rel}: clean pin token`);
    }
  }
});

test("worker uses shared runtime, literal repo id, q8/wasm, epochs and FIFO queue", () => {
  const w = read("worker.js");
  assert.ok(w.includes('import { TRANSFORMERS_URL } from "/web-ai-showcase/lib/webai.js"'));
  assert.ok(w.includes('pipeline("token-classification", "onnx-community/deid_bert_i2b2-ONNX"'));
  assert.ok(w.includes('device: "wasm"') && w.includes('dtype: "q8"'));
  assert.ok(w.includes("ignore_labels: []"));
  for (const token of ["loadEpoch", "disposeEpoch", "cancelledByEpoch", "enqueueOp", "dispose?.()", "nanCount"]) {
    assert.ok(w.includes(token), `worker.js: ${token}`);
  }
});

test("conformance.json and _questions.json are schema-valid and no acceptance.json is committed", () => {
  const conf = JSON.parse(read("conformance.json"));
  assert.deepEqual(validateSuite(conf), []);
  assert.equal(conf.id, "deid-bert-i2b2");
  assert.equal(conf.identity.hfId, UPSTREAM_MODEL);
  assert.equal(conf.identity.task, "token-classification");
  assert.equal(conf.identity.backend, "wasm");
  assert.equal(conf.suiteHash, computeSuiteHash(conf.assertions));
  assert.equal(fs.existsSync(path.join(DIR, "acceptance.json")), false);

  const q = JSON.parse(read("_questions.json"));
  assert.deepEqual(validateCritique(q), []);
  assert.equal(q.id, "deid-bert-i2b2");
  assert.equal(q.frontend, true);
  assert.ok(q.rubric.length >= 10);
  assert.ok(q.guidanceConsulted.length >= 3);
  assert.ok(
    q.followUpGoals.length >= 1 &&
      q.followUpGoals.every((g) => ["additive-demo", "targeted-fix"].includes(g.kind)),
  );
  for (const m of JSON.stringify(q).match(/@huggingface\/transformers@[^\s"'`<>]*/g) || []) {
    assert.equal(m, "@huggingface/transformers@3.7.5");
  }
});
