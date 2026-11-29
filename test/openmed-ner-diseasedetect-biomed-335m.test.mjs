// Unit, worker-lifecycle, BIO-merging, formula-safe export, static-invariant,
// Show-the-code boundary, and conformance/critique schema tests for
// models/openmed-ner-diseasedetect-biomed-335m/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURES,
  BASICS_BIO_PRESETS,
  BASICS_THRESHOLD_NOTE,
  CARD_METRICS,
  COMBINED_PACK_SIZE_MB,
  CONFIG_BYTES,
  CONFIG_VOCAB_SIZE,
  deduplicateDiseaseLexicon,
  DEFAULT_CONFIDENCE_THRESHOLD,
  detectCsvColumns,
  DO_LOWER_CASE,
  escapeCsvCell,
  evaluateDiseaseGold,
  formatExportCsv,
  formatExportJson,
  HIDDEN_SIZE,
  ID2LABEL,
  INTERMEDIATE_SIZE,
  LICENSE,
  locateWordPieceTokens,
  MAX_POSITION_EMBEDDINGS,
  mergeDiseaseBioSpans,
  MODEL_ONNX_BYTES,
  MODEL_TYPE,
  MULTI_MODEL_PRESETS,
  NUM_HEADS,
  NUM_LABELS,
  NUM_LAYERS,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  parseBioLabel,
  parseRaggedCsv,
  parseUploadedDocuments,
  PRACTICAL_BATCH_QUEUE,
  redactPhiSpans,
  softmax,
  SPECIAL_TOKENS_BYTES,
  STAGE1_DTYPE,
  STAGE1_LICENSE,
  STAGE1_ONNX_REPO,
  STAGE1_SIZE_MB,
  sweepConfidenceThresholds,
  TASK,
  THRESHOLD_SWEEP_GRID,
  TOKENIZER_BYTES,
  TOKENIZER_CONFIG_BYTES,
  TOKENIZER_VOCAB_SIZE,
  UPSTREAM_MODEL,
  verifyZeroPhiHandoff,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_PERTURBATION_SUITES,
} from "../models/openmed-ner-diseasedetect-biomed-335m/openmed-disease-core.mjs";
import {
  DeidBertStageClient,
  OpenMedDiseaseEngine,
} from "../models/openmed-ner-diseasedetect-biomed-335m/openmed-disease-client.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "openmed-ner-diseasedetect-biomed-335m");

test("grounded metadata, exact ?blobs=true byte count, and presets", () => {
  assert.equal(UPSTREAM_MODEL, "OpenMed/OpenMed-NER-DiseaseDetect-BioMed-335M");
  assert.equal(ONNX_REPO, "onnx-community/OpenMed-NER-DiseaseDetect-BioMed-335M-ONNX");
  assert.equal(TASK, "token-classification");
  assert.equal(LICENSE, "apache-2.0");
  assert.equal(MODEL_TYPE, "bert");
  assert.equal(ARCHITECTURES, "BertForTokenClassification");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(MODEL_ONNX_BYTES, 335_827_631);
  assert.equal(TOKENIZER_BYTES, 679_168);
  assert.equal(TOKENIZER_CONFIG_BYTES, 1_483);
  assert.equal(CONFIG_BYTES, 810);
  assert.equal(SPECIAL_TOKENS_BYTES, 695);
  assert.equal(WASM_BYTES, 336_509_787);
  assert.equal(WASM_SIZE_MB, 336.51);
  assert.equal(Math.round(WASM_BYTES / 1e4) / 100, WASM_SIZE_MB);
  assert.equal(NUM_LAYERS, 24);
  assert.equal(NUM_HEADS, 16);
  assert.equal(HIDDEN_SIZE, 1024);
  assert.equal(INTERMEDIATE_SIZE, 4096);
  assert.equal(MAX_POSITION_EMBEDDINGS, 512);
  assert.equal(CONFIG_VOCAB_SIZE, 30_522);
  assert.equal(TOKENIZER_VOCAB_SIZE, 28_895);
  assert.equal(DO_LOWER_CASE, true);
  assert.equal(NUM_LABELS, 3);
  assert.deepEqual(ID2LABEL, { 0: "O", 1: "B-DISEASE", 2: "I-DISEASE" });
  assert.equal(CARD_METRICS.dataset, "BC5CDR_DISEASE");
  assert.equal(STAGE1_ONNX_REPO, "onnx-community/deid_bert_i2b2-ONNX");
  assert.equal(STAGE1_DTYPE, "q8");
  assert.equal(STAGE1_SIZE_MB, 108.51);
  assert.equal(STAGE1_LICENSE, "mit");
  assert.equal(COMBINED_PACK_SIZE_MB, 445.02);
  assert.ok(OVERVIEW_PRESETS.length >= 4);
  assert.ok(BASICS_BIO_PRESETS.length >= 3);
  assert.ok(BASICS_THRESHOLD_NOTE.gold.length >= 10);
  assert.ok(PRACTICAL_BATCH_QUEUE.length >= 6);
  assert.equal(WILD_PERTURBATION_SUITES.length, 4);
  assert.ok(MULTI_MODEL_PRESETS.length >= 4);
});

test("BIO decoding, orphan I-DISEASE ablation, minScore=0 preservation, and accent-folded alignment", () => {
  assert.deepEqual(parseBioLabel("O"), { prefix: "O", type: "O" });
  assert.deepEqual(parseBioLabel("B-DISEASE"), { prefix: "B", type: "DISEASE" });
  assert.deepEqual(parseBioLabel("I-DISEASE"), { prefix: "I", type: "DISEASE" });

  const text = "Symptoms of Alzheimer's disease and hypertensíon improved.";
  const raw = [
    { index: 1, word: "symptoms", entity: "O", score: 0.99 },
    { index: 2, word: "of", entity: "O", score: 0.99 },
    { index: 3, word: "alzheimer", entity: "B-DISEASE", score: 0.96 },
    { index: 4, word: "'", entity: "I-DISEASE", score: 0.91 },
    { index: 5, word: "s", entity: "I-DISEASE", score: 0.93 },
    { index: 6, word: "disease", entity: "I-DISEASE", score: 0.97 },
    { index: 7, word: "and", entity: "O", score: 0.99 },
    // Orphan I-DISEASE on accent-folded word with low score (0.20)
    { index: 8, word: "hyper", entity: "I-DISEASE", score: 0.25 },
    { index: 9, word: "##tens", entity: "I-DISEASE", score: 0.25 },
    { index: 10, word: "##ion", entity: "O", score: 0.85 },
  ];

  const located = locateWordPieceTokens(raw, text);
  assert.equal(located[2].start, 12);
  assert.equal(located[7].start, 36);
  assert.equal(located[9].end, 48);
  assert.equal(text.slice(located[7].start, located[9].end), "hypertensíon");

  // Default minScore=0.50 drops the 0.25 span, while minScore=0 keeps it (no falsy `||` bug).
  const strictDefault = mergeDiseaseBioSpans(raw, text);
  assert.equal(strictDefault.spans.length, 1);
  assert.equal(strictDefault.spans[0].text, "Alzheimer's disease");

  const zeroThrRepaired = mergeDiseaseBioSpans(raw, text, { minScore: 0, repairOrphanI: true });
  assert.equal(zeroThrRepaired.spans.length, 2);
  assert.equal(zeroThrRepaired.spans[1].text, "hypertensíon");
  assert.equal(zeroThrRepaired.spans[1].repairedOrphanI, true);
  assert.equal(zeroThrRepaired.bioStats.orphanICount, 1);

  const zeroThrUnrepaired = mergeDiseaseBioSpans(raw, text, { minScore: 0, repairOrphanI: false });
  assert.equal(zeroThrUnrepaired.spans.length, 1);
  assert.equal(zeroThrUnrepaired.bioStats.strictDroppedTokens, 2);

  // Softmax and NaN counting
  const probs = softmax([2, 0, -2]);
  assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1) < 1e-9);
  const nanCheck = mergeDiseaseBioSpans(
    [{ index: 1, word: "asthma", entity: "B-DISEASE", score: NaN, logits: [0, NaN, 1] }],
    "asthma",
  );
  assert.equal(nanCheck.nanCount, 2);
  assert.equal(nanCheck.spans.length, 0);
});

test("deduplicateDiseaseLexicon, gold evaluation, threshold sweep, and zero-PHI Stage 1 firewall", () => {
  const lexicon = deduplicateDiseaseLexicon([
    {
      id: "D1",
      spans: [
        { text: "Asthma", score: 0.94 },
        { text: "asthma", score: 0.88 },
        { text: "pneumonia", score: 0.91 },
      ],
    },
    { id: "D2", spans: [{ text: "asthma", score: 0.96 }] },
  ]);
  assert.equal(lexicon.length, 2);
  assert.equal(lexicon[0].canonicalText, "asthma");
  assert.equal(lexicon[0].count, 3);
  assert.equal(lexicon[0].noteCount, 2);

  const note = "Patient has asthma, gout, and pneumonia.";
  const allSpans = [
    { text: "asthma", start: 12, end: 18, score: 0.96 },
    { text: "gout", start: 20, end: 24, score: 0.72 },
    { text: "pneumonia", start: 30, end: 39, score: 0.54 },
  ];
  const sweep = sweepConfidenceThresholds(allSpans, ["asthma", "gout", "pneumonia"], note, [
    0.5,
    0.75,
    0.9,
  ]);
  assert.equal(sweep[0].recall, 1);
  assert.equal(sweep[1].fn, 2);
  assert.equal(evaluateDiseaseGold(allSpans, ["asthma", "gout", "pneumonia"], note).f1, 1);

  const phiNote = "Patient Elena Vance (DOB 04/18/1959) diagnosed with atrial fibrillation.";
  const redacted = redactPhiSpans(phiNote, [
    { type: "PATIENT", start: 8, end: 19, score: 0.98 },
    { type: "DATE", start: 25, end: 35, score: 0.99 },
  ]);
  assert.equal(
    redacted.redactedText,
    "Patient [PATIENT_1] (DOB [DATE_1]) diagnosed with atrial fibrillation.",
  );
  assert.equal(verifyZeroPhiHandoff(redacted.redactedText, redacted.replacements).clean, true);
  assert.equal(
    verifyZeroPhiHandoff("Patient Elena Vance [DATE_1]", redacted.replacements).clean,
    false,
  );
});

test("ragged CSV auto-column detection, multi-format uploads, and OWASP formula-safe exports", () => {
  const ragged = parseRaggedCsv(
    'pmid,journal,clinical_summary\n101,NEJM,"Patient has ""type 2 diabetes"".\nFollow-up."\n102,JAMA\n',
  );
  assert.equal(ragged.length, 3);
  assert.deepEqual(ragged[2], ["102", "JAMA"]);
  const cols = detectCsvColumns(ragged);
  assert.equal(cols.textCol, 2);
  assert.equal(cols.detectedColumnName, "clinical_summary");

  const parsedCsv = parseUploadedDocuments(
    'id,note_blob\nA1,"Acute myocardial infarction"\nA2,"Asthma"\n',
    "cohort.csv",
  );
  assert.equal(parsedCsv.format, "csv");
  assert.equal(parsedCsv.detectedColumn, "note_blob");
  assert.equal(parsedCsv.docs.length, 2);

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("  +1"), "'  +1");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@SUM"), "'@SUM");
  assert.equal(formatExportCsv([{ a: "=1", b: 'x,"y"' }], ["a", "b"]), 'a,b\r\n\'=1,"x,""y"""\r\n');

  const json = JSON.parse(formatExportJson({ mode: "test" }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, LICENSE);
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

test("OpenMedDiseaseEngine & DeidBertStageClient: coalesced load, FIFO queue, error teardown, and err.isDisposed", async () => {
  const spawned = [];
  const engine = new OpenMedDiseaseEngine({
    workerFactory: (url) => {
      assert.match(String(url), /openmed-ner-diseasedetect-biomed-335m\/worker\.js$/);
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  spawned[0].emit("message", { data: { type: "error", id: null, message: "Offline" } });
  await assert.rejects(l1, /Offline/);
  await assert.rejects(l2, /Offline/);
  assert.equal(spawned[0].terminated, true);

  const l3 = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 336.51,
      id2label: ID2LABEL,
    },
  });
  const info = await l3;
  assert.equal(info.sizeMB, 336.51);

  const a1 = engine.analyze("diabetes", { minScore: 0 });
  const a2 = engine.analyzeBatch(["asthma"]);
  const sentOps = () =>
    spawned[1].posted.filter((m) => m.type === "analyze" || m.type === "analyzeBatch");
  assert.equal(sentOps().length, 1);
  assert.equal(sentOps()[0].minScore, 0);
  spawned[1].emit("message", {
    data: { type: "result", id: sentOps()[0].id, tokens: [], spans: [], ms: 85, nanCount: 0 },
  });
  await a1;
  assert.equal(sentOps().length, 2);

  engine.dispose("Released");
  await assert.rejects(a2, (err) => err?.isDisposed === true);
  assert.equal(spawned[1].terminated, true);

  // Stage 1 reused DeID-BERT worker protocol
  const deidSpawned = [];
  const deid = new DeidBertStageClient({
    workerFactory: (url) => {
      assert.match(String(url), /deid-bert-i2b2\/worker\.js$/);
      const w = createFakeWorker();
      deidSpawned.push(w);
      return w;
    },
  });
  const dl = deid.load();
  assert.deepEqual(deidSpawned[0].posted[0], { type: "load" });
  deidSpawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 108.51 },
  });
  await dl;
  const da = deid.analyze("Patient Elena Vance", { minScore: 0.5 });
  const req = deidSpawned[0].posted.find((m) => m.type === "analyze");
  assert.equal(req.text, "Patient Elena Vance");
  deidSpawned[0].emit("message", {
    data: { type: "result", id: req.id, spans: [], ms: 40, nanCount: 0 },
  });
  await da;
  deid.dispose("Done");
  assert.equal(deidSpawned[0].posted.at(-1).type, "dispose");
  assert.equal(deidSpawned[0].terminated, true);
});

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function stripCommentsAndStrings(src) {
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
        } else {
          out += src[i] === "\n" ? "\n" : " ";
          i++;
        }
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

function walkFiles(d) {
  const out = [];
  for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
    const full = path.join(d, ent.name);
    if (ent.isDirectory()) out.push(...walkFiles(full));
    else out.push(full);
  }
  return out;
}

const ROUTES = [
  {
    rel: "index.html",
    canonical: "https://webai.show/models/openmed-ner-diseasedetect-biomed-335m/",
    upload: true,
  },
  {
    rel: "basics/index.html",
    canonical: "https://webai.show/models/openmed-ner-diseasedetect-biomed-335m/basics/",
    upload: false,
  },
  {
    rel: "practical/index.html",
    canonical: "https://webai.show/models/openmed-ner-diseasedetect-biomed-335m/practical/",
    upload: true,
  },
  {
    rel: "wild/index.html",
    canonical: "https://webai.show/models/openmed-ner-diseasedetect-biomed-335m/wild/",
    upload: false,
  },
  {
    rel: "multi-model/index.html",
    canonical: "https://webai.show/models/openmed-ner-diseasedetect-biomed-335m/multi-model/",
    upload: true,
  },
];

test("every file: zero .innerHTML, --good/--bad tokens only, zero stopPropagation, literal stage IDs, no acceptance.json", () => {
  const allFiles = walkFiles(MODEL_DIR);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);
  for (const f of ROUTES) assert.ok(fs.existsSync(path.join(MODEL_DIR, f.rel)), `missing ${f.rel}`);

  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    if (f.endsWith(".json")) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad`);
    assert.doesNotMatch(src, /stopPropagation\s*\(/, `${rel} must not call stopPropagation`);
    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} CSS raw hex`);
    } else if (f.endsWith(".js") || f.endsWith(".mjs")) {
      assert.doesNotMatch(src, /["'`]#[0-9a-fA-F]{3,8}["'`]/, `${rel} raw hex`);
      const scan = stripCommentsAndStrings(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        assert.equal(re.exec(scan), null, `non-literal stage load in ${rel}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/gi)) {
        assert.doesNotMatch(sm[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> raw hex`);
      }
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
        const scan = stripCommentsAndStrings(sm[1]);
        assert.doesNotMatch(sm[1], /["'`]#[0-9a-fA-F]{3,8}["'`]/, `${rel} <script> raw hex`);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          assert.equal(re.exec(scan), null, `non-literal stage load in ${rel}`);
        }
      }
    }
  }
});

test("worker lifecycle invariants and shared Transformers.js 3.7.5 pin", () => {
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/);
  assert.match(workerSrc, /"token-classification"/);
  assert.match(workerSrc, /"onnx-community\/OpenMed-NER-DiseaseDetect-BioMed-335M-ONNX"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;/);
  assert.match(workerSrc, /disposeEpoch \+= 1;\s*loadEpoch \+= 1;/);
  assert.match(workerSrc, /prevPipe\.dispose\?\.\(\)/);
  assert.match(workerSrc, /prevPipe\.model\?\.\s*dispose\?\.\(\)/);
  assert.match(workerSrc, /cancelledByEpoch/);
});

test("all 5 routes: landmarks, loaders, literal IDs, uploads, Pack Bar, and exact Show the code bounds", () => {
  const fileLines = new Map();
  const linesOf = (abs) => {
    if (!fileLines.has(abs)) fileLines.set(abs, fs.readFileSync(abs, "utf8").split("\n"));
    return fileLines.get(abs);
  };
  for (const { rel, canonical, upload } of ROUTES) {
    const abs = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(abs, "utf8");
    assert.match(
      html,
      new RegExp(`rel="canonical"\\s+href="${canonical.replace(/\./g, "\\.")}"`),
      `${rel} canonical`,
    );
    assert.match(html, /<main id="content" tabindex="-1">/, `${rel} <main>`);
    assert.match(html, /<nav class="crumbs"/, `${rel} nav.crumbs`);
    assert.match(html, /<nav class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(
      html,
      /modelId: "onnx-community\/OpenMed-NER-DiseaseDetect-BioMed-335M-ONNX"/,
      `${rel} literal modelId`,
    );
    assert.match(html, /classList\.toggle\("err"/, `${rel} visible .status.err`);
    assert.match(html, /clearInputError\(/, `${rel} clearInputError()`);
    assert.match(html, /err\?\.isDisposed/, `${rel} isDisposed suppression`);
    assert.doesNotMatch(
      html,
      /\binst\.dispose\s*\(/,
      `${rel} must call engine.dispose(), not inst.dispose()`,
    );
    assert.match(
      html,
      /dispose:\s*(?:async\s*)?\([^)]*\)\s*=>\s*\{[\s\S]*?(?:engine|diseaseEngine|deidClient)\.dispose\(/,
      `${rel} dispose hook must call worker client .dispose()`,
    );
    assert.match(html, /onDispose:/, `${rel} onDispose`);
    assert.match(html, /pagehide/, `${rel} pagehide`);
    assert.match(html, /role="status"/, `${rel} role=status`);
    if (upload) {
      assert.match(html, /type="file"/, `${rel} file input`);
      assert.match(html, /wireDropzone\(/, `${rel} wireDropzone`);
      assert.match(html, /wireWindowPaste\(/, `${rel} wireWindowPaste`);
      assert.match(html, /handleFiles[\s\S]*finally\s*\{/, `${rel} handleFiles try/finally`);
    }
    const panels = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(panels.length >= 2, `${rel} has >=2 Show the code panels`);
    for (const m of panels) {
      const target = path.resolve(path.dirname(abs), m[1]);
      assert.ok(fs.existsSync(target), `${rel} Show the code target ${m[1]} exists`);
      const lines = linesOf(target);
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.ok(end > start && end <= lines.length, `${rel} ${m[1]} range ${start}-${end}`);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?(?:function\s+\w+|class\s+\w+)/,
        `${rel} ${m[1]} start ${start} must be a declaration: ${lines[start - 1]}`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${m[1]} end ${end} must be closing brace`);
    }
  }

  const mm = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.ok(mm.includes("<div data-model-pack></div>"), "multi-model has [data-model-pack]");
  assert.ok(
    mm.indexOf("data-model-pack") < mm.indexOf('class="stage-cards"'),
    "Pack Bar placed ABOVE .stage-cards",
  );
  assert.equal([...mm.matchAll(/group: false/g)].length, 2, "both stage loaders pass group: false");
  assert.match(mm, /s1ReleasedAt = -Infinity/, "s1ReleasedAt initialized to -Infinity");
  assert.match(mm, /s2ReleasedAt = -Infinity/, "s2ReleasedAt initialized to -Infinity");
  assert.match(mm, /s2Loader\?\.getSnapshot\?\.\(\)/, "s2Loader?.getSnapshot?.() present");
  assert.match(mm, /s1Loader\?\.getSnapshot\?\.\(\)/, "s1Loader?.getSnapshot?.() present");
  assert.match(mm, /modelId: "onnx-community\/deid_bert_i2b2-ONNX"/);
  assert.match(mm, /modelId: "onnx-community\/OpenMed-NER-DiseaseDetect-BioMed-335M-ONNX"/);
});

test("conformance.json and _questions.json are schema-valid", () => {
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.id, "openmed-ner-diseasedetect-biomed-335m");
  assert.equal(suite.identity.hfId, "OpenMed/OpenMed-NER-DiseaseDetect-BioMed-335M");
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.equal(critique.id, "openmed-ner-diseasedetect-biomed-335m");
  assert.ok(critique.guidanceConsulted.length >= 2);
});
