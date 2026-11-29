// Unit, worker-lifecycle, formula-safe export, static-invariant, NON_LITERAL_STAGE_PATTERNS,
// Show-the-code boundary, and conformance/critique schema tests for
// models/deberta-v3-xsmall-zeroshot-v1-1-all-33/.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCTIC_DTYPE,
  ARCTIC_MODEL_ID,
  ARCTIC_SIZE_MB,
  BACKBONE_PARAMS_M,
  BASE_ENCODER,
  BASICS_PASSAGES,
  BASICS_TEMPLATE_PRESETS,
  buildHypothesis,
  CALIBRATION_SWEEP_PRESETS,
  COMBINED_PACK_SIZE_MB,
  compareShortlistVsNli,
  CONFIG_BYTES,
  cosineSimilarity,
  countNonFinite,
  DEFAULT_HYPOTHESIS_TEMPLATE,
  DEFAULT_ID2LABEL,
  escapeCsvCell,
  formatExportCsv,
  formatExportJson,
  LARGE_TAXONOMY_24,
  LICENSE_SPDX,
  MAX_POSITION_EMBEDDINGS,
  MODEL_ID,
  MODEL_TASK,
  MULTIMODEL_CASES,
  OVERVIEW_PRESETS,
  parseCandidateLabels,
  parseRaggedCsv,
  parseUploadedDocuments,
  PRACTICAL_QUEUE,
  rankTaxonomyByCosine,
  resolveBinaryNliIndices,
  scoreFromBinaryNliLogits,
  shannonEntropy,
  softmax,
  summarizeRoutingRollup,
  summarizeTemplateSensitivity,
  TOKENIZER_BYTES,
  TRAIN_DATASETS_COUNT,
  UPSTREAM_MODEL,
  VOCAB_PARAMS_M,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_MODEL_BYTES,
  WASM_SIZE_MB,
  WILD_ADVERSARIAL_PROBES,
  WILD_DILUTION_PRESET,
  WILD_FRAMING_DUEL_PRESET,
} from "../models/deberta-v3-xsmall-zeroshot-v1-1-all-33/deberta-zs-core.mjs";
import {
  ArcticEmbedStageClient,
  DebertaZeroshotEngine,
} from "../models/deberta-v3-xsmall-zeroshot-v1-1-all-33/deberta-zs.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "deberta-v3-xsmall-zeroshot-v1-1-all-33");

test("metadata constants are grounded in the real model card + Hub ?blobs=true listing", () => {
  assert.equal(MODEL_ID, "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33");
  assert.equal(UPSTREAM_MODEL, "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33");
  assert.equal(BASE_ENCODER, "microsoft/deberta-v3-xsmall");
  assert.equal(MODEL_TASK, "zero-shot-classification");
  assert.equal(WASM_MODEL_BYTES, 87_246_195);
  assert.equal(TOKENIZER_BYTES, 8_656_646);
  assert.equal(CONFIG_BYTES, 1_597);
  assert.equal(WASM_BYTES, WASM_MODEL_BYTES + TOKENIZER_BYTES + CONFIG_BYTES);
  assert.equal(WASM_BYTES, 95_904_438);
  assert.equal(WASM_SIZE_MB, 95.9);
  assert.equal(Math.round(WASM_BYTES / 1e5) / 10, WASM_SIZE_MB);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(LICENSE_SPDX, "mit");
  assert.equal(MAX_POSITION_EMBEDDINGS, 512);
  assert.equal(BACKBONE_PARAMS_M, 22);
  assert.equal(VOCAB_PARAMS_M, 128);
  assert.equal(TRAIN_DATASETS_COUNT, 33);
  assert.equal(ARCTIC_MODEL_ID, "Snowflake/snowflake-arctic-embed-xs");
  assert.equal(ARCTIC_DTYPE, "q8");
  assert.equal(ARCTIC_SIZE_MB, 22.97);
  assert.equal(COMBINED_PACK_SIZE_MB, 118.9);
});

test("dynamic 2-class id2label resolution and NLI scoring match ZeroShotClassificationPipeline math", () => {
  // deberta-v3-xsmall-zeroshot-v1.1-all-33 uses { 0: "entailment", 1: "not_entailment" }
  const binaryIdx = resolveBinaryNliIndices(DEFAULT_ID2LABEL);
  assert.equal(binaryIdx.entailmentIdx, 0);
  assert.equal(binaryIdx.notEntailmentIdx, 1);

  // Reversed binary mapping
  const revIdx = resolveBinaryNliIndices({ 0: "NOT_ENTAILMENT", 1: "ENTAILMENT" });
  assert.equal(revIdx.entailmentIdx, 1);
  assert.equal(revIdx.notEntailmentIdx, 0);

  // 3-class MNLI mapping compatibility
  const triIdx = resolveBinaryNliIndices({ 0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT" });
  assert.equal(triIdx.entailmentIdx, 2);
  assert.equal(triIdx.notEntailmentIdx, 0);

  const rows = [
    {
      label: "billing dispute",
      hypothesis: "This example is billing dispute.",
      logits: [2.8, -2.4],
      tokenCount: 22,
      usedTokens: 22,
    },
    {
      label: "shipping delay",
      hypothesis: "This example is shipping delay.",
      logits: [-1.5, 1.9],
      tokenCount: 22,
      usedTokens: 22,
    },
  ];

  const single = scoreFromBinaryNliLogits(rows, DEFAULT_ID2LABEL, false);
  assert.equal(single.scored[0].label, "billing dispute");
  assert.ok(Math.abs(single.scored[0].score + single.scored[1].score - 1) < 1e-9);
  assert.ok(Math.abs(single.scored[0].score - softmax([2.8, -1.5])[0]) < 1e-9);
  assert.equal(single.nanCount, 0);

  const multi = scoreFromBinaryNliLogits(rows, DEFAULT_ID2LABEL, true);
  assert.equal(multi.scored[0].label, "billing dispute");
  // Independent 2-class softmax([not_entailment, entailment])[1]
  const expectedBilling = softmax([-2.4, 2.8])[1];
  assert.ok(Math.abs(multi.scored[0].score - expectedBilling) < 1e-9);
  assert.ok(
    Math.abs(multi.scored[0].entailmentProb + multi.scored[0].notEntailmentProb - 1) < 1e-9,
  );
  assert.ok(Math.abs(multi.scored[0].logitMargin - 5.2) < 1e-9);

  assert.equal(countNonFinite([1, NaN, Infinity]), 2);
  const ent = shannonEntropy([0.5, 0.5]);
  assert.ok(Math.abs(ent.bits - 1) < 1e-9);
  assert.ok(Math.abs(ent.normalized - 1) < 1e-9);

  assert.deepEqual(parseCandidateLabels("a, b, A,  c\nd"), ["a", "b", "c", "d"]);
  assert.equal(
    buildHypothesis(DEFAULT_HYPOTHESIS_TEMPLATE, "privacy"),
    "This example is privacy.",
  );
});

test("RFC 4180 ragged CSV, JSONL/JSON/MD/TXT upload parsing, and OWASP formula-safe CSV/JSON export", () => {
  const ragged = parseRaggedCsv(
    'id,title,text\n"1","Alpha","Hello, ""world""\nnext line"\n2,"Short"\n',
  );
  assert.equal(ragged.length, 3);
  assert.equal(ragged[1][2], 'Hello, "world"\nnext line');
  assert.deepEqual(ragged[2], ["2", "Short"]);

  const docsCsv = parseUploadedDocuments(
    'id,subject,body\nT1,Delay,"Late box, week 2"\nT2,Refund',
    "tickets.csv",
  );
  assert.equal(docsCsv.length, 2);
  assert.equal(docsCsv[0].id, "T1");
  assert.equal(docsCsv[0].title, "Delay");
  assert.equal(docsCsv[0].text, "Late box, week 2");
  assert.equal(docsCsv[1].text, "Refund");

  const docsJsonl = parseUploadedDocuments(
    '{"id":"J1","title":"One","text":"First line"}\n{"id":"J2","body":"Second line"}\n',
    "stream.jsonl",
  );
  assert.equal(docsJsonl.length, 2);
  assert.equal(docsJsonl[0].id, "J1");
  assert.equal(docsJsonl[1].text, "Second line");

  const docsJson = parseUploadedDocuments(
    JSON.stringify({ records: [{ id: "R1", title: "Spec", text: "Clause text" }, "Raw entry"] }),
    "batch.json",
  );
  assert.equal(docsJson.length, 2);
  assert.equal(docsJson[1].text, "Raw entry");

  const docsMd = parseUploadedDocuments("# One\nFirst body\n## Two\nSecond body", "notes.md");
  assert.deepEqual(docsMd.map((d) => d.title), ["One", "Two"]);

  const docsTxt = parseUploadedDocuments("Para one\n\nPara two", "notes.txt", {
    splitBlocks: true,
  });
  assert.equal(docsTxt.length, 2);

  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell("  +cmd"), "'  +cmd");
  assert.equal(escapeCsvCell("\t-1"), "'\t-1");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(formatExportCsv([], ["a", "b"]), "a,b\r\n");
  assert.equal(formatExportCsv([{ a: "=1", b: 'x,"y"' }], ["a", "b"]), 'a,b\r\n\'=1,"x,""y"""\r\n');

  const json = JSON.parse(formatExportJson({ mode: "test" }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, MODEL_ID);
  assert.equal(json.license, LICENSE_SPDX);
  assert.equal(json.mode, "test");
});

test("presets, cosine shortlist ranking, rollup, and template sensitivity helpers", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 4);
  assert.ok(BASICS_TEMPLATE_PRESETS.length >= 4);
  assert.ok(BASICS_PASSAGES.length >= 3);
  assert.ok(CALIBRATION_SWEEP_PRESETS.length >= 3);
  assert.ok(PRACTICAL_QUEUE.length >= 8);
  assert.ok(WILD_ADVERSARIAL_PROBES.length >= 4);
  assert.ok(WILD_FRAMING_DUEL_PRESET.frames.length >= 4);
  assert.deepEqual(WILD_DILUTION_PRESET.tiers.map((t) => t.k), [3, 8, 12]);
  assert.equal(LARGE_TAXONOMY_24.length, 24);
  assert.ok(MULTIMODEL_CASES.length >= 5);

  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-9);
  const ranked = rankTaxonomyByCosine([1, 0], ["alpha", "beta", "gamma"], [
    [0.2, 0.9],
    [0.95, 0.1],
    [0.5, 0.5],
  ], 2);
  assert.equal(ranked.shortlist.length, 2);
  assert.equal(ranked.shortlist[0].label, "beta");
  assert.equal(ranked.shortlist[0].embeddingRank, 1);

  const comp = compareShortlistVsNli(ranked.shortlist, {
    scored: [
      { label: "gamma", score: 0.9, entailmentProb: 0.9, notEntailmentProb: 0.1, logitMargin: 2.2 },
      { label: "beta", score: 0.1, entailmentProb: 0.1, notEntailmentProb: 0.9, logitMargin: -2.2 },
    ],
  });
  assert.equal(comp[0].label, "gamma");
  assert.equal(comp[0].rankDelta, 1);

  const rollup = summarizeRoutingRollup(
    [
      { result: { scored: [{ label: "A", score: 0.8 }], ms: 100, nanCount: 0 } },
      { result: { scored: [{ label: "B", score: 0.4 }], ms: 200, nanCount: 0 } },
    ],
    0.5,
  );
  assert.equal(rollup.completed, 2);
  assert.equal(rollup.needsReview, 1);
  assert.equal(rollup.meanMs, 150);

  const sens = summarizeTemplateSensitivity([
    { scored: [{ label: "A", score: 0.9 }] },
    { scored: [{ label: "B", score: 0.6 }] },
  ]);
  assert.equal(sens.flipped, true);
  assert.equal(sens.consensusPct, 50);
  assert.ok(Math.abs(sens.maxTopSpread - 0.3) < 1e-9);
});

// ── Fake worker helper for FIFO + lifecycle tests ────────────────────────────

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

test("DebertaZeroshotEngine & ArcticEmbedStageClient: coalesced load, teardown, FIFO, and err.isDisposed", async () => {
  const spawned = [];
  const engine = new DebertaZeroshotEngine({
    workerFactory: (url) => {
      assert.match(String(url), /deberta-v3-xsmall-zeroshot-v1-1-all-33\/worker\.js$/);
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
      sizeMB: 95.9,
      id2label: DEFAULT_ID2LABEL,
    },
  });
  const info = await l3;
  assert.equal(info.dtype, "q8");

  const c1 = engine.classify("text one", ["a", "b"]);
  const c2 = engine.classify("text two", ["c", "d"]);
  const calls = () => spawned[1].posted.filter((m) => m.type === "classify");
  assert.equal(calls().length, 1);
  spawned[1].emit("message", {
    data: {
      type: "result",
      id: calls()[0].id,
      scored: [{ label: "a", score: 0.9 }],
      nli: [],
      classNames: ["entailment", "not_entailment"],
      nanCount: 0,
      ms: 140,
    },
  });
  assert.equal((await c1).scored[0].label, "a");
  assert.equal(calls().length, 2);

  engine.dispose("Released");
  await assert.rejects(c2, (err) => err?.isDisposed === true);
  assert.equal(spawned[1].terminated, true);

  const aSpawned = [];
  const arctic = new ArcticEmbedStageClient({
    workerFactory: (url) => {
      assert.match(String(url), /snowflake-arctic-embed-xs\/worker\.js$/);
      const w = createFakeWorker();
      aSpawned.push(w);
      return w;
    },
  });
  const al = arctic.load();
  aSpawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 22.97, dim: 384 },
  });
  await al;
  const ae = arctic.embed(["hello"]);
  const msg = aSpawned[0].posted.find((m) => m.type === "embed");
  aSpawned[0].emit("message", {
    data: {
      type: "result",
      id: msg.id,
      embeddings: [Array(384).fill(0)],
      ms: 25,
      nanCount: 0,
    },
  });
  assert.equal((await ae).embeddings.length, 1);
  arctic.dispose("Done");
  assert.equal(aSpawned[0].terminated, true);
});

// ── Static invariants ────────────────────────────────────────────────────────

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
    canonical: "https://webai.show/models/deberta-v3-xsmall-zeroshot-v1-1-all-33/",
    upload: true,
  },
  {
    rel: "basics/index.html",
    canonical: "https://webai.show/models/deberta-v3-xsmall-zeroshot-v1-1-all-33/basics/",
    upload: false,
  },
  {
    rel: "practical/index.html",
    canonical: "https://webai.show/models/deberta-v3-xsmall-zeroshot-v1-1-all-33/practical/",
    upload: true,
  },
  {
    rel: "wild/index.html",
    canonical: "https://webai.show/models/deberta-v3-xsmall-zeroshot-v1-1-all-33/wild/",
    upload: false,
  },
  {
    rel: "multi-model/index.html",
    canonical: "https://webai.show/models/deberta-v3-xsmall-zeroshot-v1-1-all-33/multi-model/",
    upload: true,
  },
];

test("every file: zero .innerHTML, --good/--bad tokens only, semver-only pins, literal stage IDs, no acceptance.json", () => {
  const allFiles = walkFiles(MODEL_DIR);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);
  for (const f of ROUTES) assert.ok(fs.existsSync(path.join(MODEL_DIR, f.rel)), `missing ${f.rel}`);

  const auditTransformersRe = /@huggingface\/transformers@([^/ \t"'<>`]+)/g;
  const auditOrtRe = /onnxruntime-web@([^/ \t"'<>`]+)/g;

  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    for (const m of src.matchAll(auditTransformersRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `non-semver pin token in ${rel}: ${m[0]}`);
    }
    for (const m of src.matchAll(auditOrtRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `non-semver ORT token in ${rel}: ${m[0]}`);
    }
    if (f.endsWith(".json")) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad`);
    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} CSS raw hex`);
    } else if (f.endsWith(".js") || f.endsWith(".mjs")) {
      assert.doesNotMatch(src, /["'`]#[0-9a-fA-F]{3,8}["'`]/, `${rel} raw hex`);
      const scan = stripCommentsAndStrings(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(m, null, `non-literal stage load in ${rel}`);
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
          const m = re.exec(scan);
          assert.equal(m, null, `non-literal stage load in ${rel}`);
        }
      }
    }
  }
});

test("worker lifecycle invariants and shared Transformers.js pin", () => {
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/);
  assert.match(workerSrc, /task: "zero-shot-classification"/);
  assert.match(workerSrc, /model: "MoritzLaurer\/deberta-v3-xsmall-zeroshot-v1\.1-all-33"/);
  assert.match(workerSrc, /dtype: "q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;/);
  assert.equal(
    [...workerSrc.matchAll(/enqueueOp\(\(\) => .*reqDisposeEpoch/g)].length,
    4,
  );
  assert.match(
    workerSrc,
    /await ensureLoaded\(\{ emitReady: false, reqDisposeEpoch: myDisposeEpoch \}\);\s*const myLoadEpoch = loadEpoch;/,
  );
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /disposeEpoch \+= 1;\s*loadEpoch \+= 1;/);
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
      /modelId: "MoritzLaurer\/deberta-v3-xsmall-zeroshot-v1\.1-all-33"/,
      `${rel} literal modelId`,
    );
    assert.match(html, /classList\.toggle\("err"/, `${rel} visible .status.err`);
    assert.match(html, /clearInputError\(/, `${rel} clearInputError()`);
    assert.match(html, /err\?\.isDisposed/, `${rel} isDisposed suppression`);
    assert.match(html, /onDispose:/, `${rel} onDispose`);
    assert.match(html, /pagehide/, `${rel} pagehide`);
    assert.match(html, /role="status"/, `${rel} role=status`);
    if (upload) {
      assert.match(html, /type="file"/, `${rel} file input`);
      assert.match(html, /wireFileAndDrop\(/, `${rel} wireFileAndDrop`);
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
  assert.match(mm, /s1ReleasedAt/, "s1ReleasedAt present");
  assert.match(mm, /s2ReleasedAt/, "s2ReleasedAt present");
  assert.match(mm, /s2Loader\?\.getSnapshot\?\.\(\)/, "s2Loader?.getSnapshot?.() present");
  assert.match(mm, /s1Loader\?\.getSnapshot\?\.\(\)/, "s1Loader?.getSnapshot?.() present");
  assert.match(mm, /modelId: "Snowflake\/snowflake-arctic-embed-xs"/);
  assert.match(mm, /modelId: "MoritzLaurer\/deberta-v3-xsmall-zeroshot-v1\.1-all-33"/);
});

test("conformance.json and _questions.json are schema-valid", () => {
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.id, "deberta-v3-xsmall-zeroshot-v1-1-all-33");
  assert.equal(suite.identity.hfId, "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33");
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.equal(critique.id, "deberta-v3-xsmall-zeroshot-v1-1-all-33");
  assert.ok(critique.guidanceConsulted.length >= 2);
});
