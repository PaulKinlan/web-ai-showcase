// Unit, worker-lifecycle, formula-safe export, static-invariant, NON_LITERAL_STAGE_PATTERNS,
// Show-the-code boundary, and conformance/critique schema tests for models/bge-reranker-large/.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateBenchmarkMetrics,
  ARCHITECTURE,
  BASE_BACKBONE,
  BASICS_SCENARIOS,
  COMBINED_PACK_SIZE_MB,
  computeQueryMetrics,
  computeRankShifts,
  cosineSimilarity,
  countNonFinite,
  DEFAULT_ID2LABEL,
  detectScriptFamily,
  escapeCsvCell,
  finalizeRankedRows,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  HIDDEN_SIZE,
  INTERMEDIATE_SIZE,
  lexicalOverlap,
  LICENSE_SPDX,
  MAX_CONTEXT_TOKENS,
  MAX_POSITION_EMBEDDINGS,
  MODEL_ID,
  MULTIMODEL_PRESETS,
  NUM_HEADS,
  NUM_LAYERS,
  OVERVIEW_PRESETS,
  PARAM_COUNT_M,
  parsePassages,
  parseRaggedCsv,
  parseUploadedCorpus,
  PIPELINE_TASK,
  PRACTICAL_BENCHMARK,
  rankByQuery,
  resolveId2LabelNames,
  sigmoid,
  softmaxLogits,
  STAGE1_DTYPE,
  STAGE1_MODEL_ID,
  STAGE1_SIZE_MB,
  summarizeRanking,
  TASK,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_CONFIG_BYTES,
  WASM_DTYPE,
  WASM_ONNX_BYTES,
  WASM_SIZE_MB,
  WASM_TOKENIZER_BYTES,
  WASM_TOTAL_BYTES,
  WILD_ADVERSARIAL_PROBES,
} from "../models/bge-reranker-large/bge-reranker-large-core.mjs";
import {
  BgeRerankerLargeClient,
  MultilingualE5Client,
} from "../models/bge-reranker-large/bge-reranker-large.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "bge-reranker-large");

test("metadata constants match verified HF model card and ?blobs=true listing", () => {
  assert.equal(UPSTREAM_MODEL, "BAAI/bge-reranker-large");
  assert.equal(MODEL_ID, "Xenova/bge-reranker-large");
  assert.equal(BASE_BACKBONE, "FacebookAI/xlm-roberta-large");
  assert.equal(TASK, "text-ranking");
  assert.equal(PIPELINE_TASK, "text-classification");
  assert.equal(LICENSE_SPDX, "MIT");
  assert.match(ARCHITECTURE, /XLMRobertaForSequenceClassification/);
  assert.equal(PARAM_COUNT_M, 560);
  assert.equal(NUM_LAYERS, 24);
  assert.equal(NUM_HEADS, 16);
  assert.equal(HIDDEN_SIZE, 1024);
  assert.equal(INTERMEDIATE_SIZE, 4096);
  assert.equal(MAX_POSITION_EMBEDDINGS, 514);
  assert.equal(MAX_CONTEXT_TOKENS, 512);
  assert.equal(VOCAB_SIZE, 250_002);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_ONNX_BYTES, 562_938_749);
  assert.equal(WASM_TOKENIZER_BYTES, 17_098_079);
  assert.equal(WASM_CONFIG_BYTES, 883 + 443);
  assert.equal(WASM_TOTAL_BYTES, 580_038_154);
  assert.equal(WASM_SIZE_MB, 580.04);
  assert.equal(STAGE1_MODEL_ID, "Xenova/multilingual-e5-small");
  assert.equal(STAGE1_DTYPE, "q8");
  assert.equal(STAGE1_SIZE_MB, 118.43);
  assert.equal(COMBINED_PACK_SIZE_MB, 698.47);
});

test("math, ranking, MRR@5, nDCG@5, rank shifts, and dynamic id2label resolution", () => {
  assert.deepEqual(resolveId2LabelNames(DEFAULT_ID2LABEL), ["LABEL_0"]);
  assert.deepEqual(resolveId2LabelNames({ 1: "REL", 0: "IRR" }), ["IRR", "REL"]);

  assert.equal(countNonFinite([1, -2.5, NaN, Infinity]), 2);
  assert.ok(Math.abs(sigmoid(0) - 0.5) < 1e-12);
  assert.ok(sigmoid(50) > 0.999999);
  assert.ok(sigmoid(-50) < 1e-10);

  const probs = softmaxLogits([3.0, 1.0, -1.0]);
  assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1) < 1e-9);
  assert.ok(probs[0] > probs[1] && probs[1] > probs[2]);

  assert.ok(lexicalOverlap("vector index migration", "shadow vector index backfill") > 0.5);
  assert.ok(lexicalOverlap("vector index", "向量索引双写切换") === 0);
  assert.ok(lexicalOverlap("向量索引切换", "向量索引双写切换") > 0);
  assert.equal(detectScriptFamily("向量索引"), "CJK");
  assert.equal(detectScriptFamily("vector 向量"), "Mixed EN+CJK");
  assert.equal(detectScriptFamily("vector index"), "Latin");

  const ranked = finalizeRankedRows(
    [
      { idx: 0, logit: -2.1, prob: sigmoid(-2.1), lexical: 0.5 },
      { idx: 1, logit: 4.4, prob: sigmoid(4.4), lexical: 0.1 },
      { idx: 2, logit: 0.8, prob: sigmoid(0.8), lexical: 0.2 },
    ],
    [
      { id: "A", title: "Distractor", relevant: false },
      { id: "B", title: "Gold", relevant: true },
      { id: "C", title: "Partial", relevant: false },
    ],
  );
  assert.equal(ranked[0].id, "B");
  assert.equal(ranked[0].rank, 1);
  const sum = summarizeRanking(ranked, 0);
  assert.ok(Math.abs(sum.scoreGap - 3.6) < 1e-9);

  const m = computeQueryMetrics(ranked, 5);
  assert.equal(m.mrrAtK, 1);
  assert.equal(m.ndcgAtK, 1);
  assert.equal(m.top1Hit, true);

  const agg = aggregateBenchmarkMetrics([{ ranked, ms: 250, nanCount: 0 }], 5);
  assert.equal(agg.mrrAt5, 1);
  assert.equal(agg.top1Recall, 1);
  assert.equal(agg.meanMs, 250);

  const docs = [
    { id: "D1", title: "First", relevant: false, text: "a" },
    { id: "D2", title: "Second", relevant: true, text: "b" },
    { id: "D3", title: "Third", relevant: false, text: "c" },
  ];
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-9);
  const s1 = rankByQuery([1, 0], [[0.9, 0.1], [0.4, 0.9], [0.2, 0.9]], docs);
  assert.equal(s1[0].item.id, "D1");
  const shifts = computeRankShifts(s1, [
    { idx: 1, logit: 3.9, prob: sigmoid(3.9), lexical: 0.2 },
    { idx: 2, logit: -0.2, prob: sigmoid(-0.2), lexical: 0.1 },
    { idx: 0, logit: -2.4, prob: sigmoid(-2.4), lexical: 0.7 },
  ]);
  assert.equal(shifts.top1Changed, true);
  assert.equal(shifts.rows[0].id, "D2");
  assert.equal(shifts.rows[0].rankDelta, 1);
  assert.ok(shifts.spearman < 1);
});

test("presets, ragged CSV, corpus uploads, and OWASP formula-safe exports", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 4);
  assert.ok(BASICS_SCENARIOS.length >= 3);
  assert.equal(PRACTICAL_BENCHMARK.length, 5);
  assert.equal(WILD_ADVERSARIAL_PROBES.length, 6);
  assert.ok(MULTIMODEL_PRESETS.length >= 3);

  assert.deepEqual(parsePassages("alpha\n\nbeta\nalpha\n"), ["alpha", "beta"]);

  const ragged = parseRaggedCsv('id,title,text\n"1","ZH","向量, ""切换""\nline2"\n2,"Short"\n');
  assert.equal(ragged.length, 3);
  assert.equal(ragged[1][2], '向量, "切换"\nline2');

  const csvCorpus = parseUploadedCorpus(
    'query,title,text,relevant\n"test q",T1,"first, text",0\n,T2,"second gold",1',
    "eval.csv",
  );
  assert.equal(csvCorpus.query, "test q");
  assert.equal(csvCorpus.passages.length, 2);
  assert.equal(csvCorpus.items[1].relevant, true);

  const jsonCorpus = parseUploadedCorpus(
    JSON.stringify({ query: "q1", passages: ["one", "two"] }),
    "corp.json",
  );
  assert.equal(jsonCorpus.passages.length, 2);
  assert.throws(() => parseUploadedCorpus("{bad json", "bad.json"), /Invalid JSON/);

  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell("+cmd"), "'+cmd");
  assert.equal(escapeCsvCell("-1"), "'-1");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\tfoo"), "'\tfoo");
  assert.equal(
    formatExportCsv([{ a: "=1", b: 'x,"y"' }], ["a", "b"]),
    'a,b\r\n\'=1,"x,""y"""\r\n',
  );

  const json = JSON.parse(formatExportJson({ mode: "unit-test" }));
  assert.equal(json.upstreamModel, "BAAI/bge-reranker-large");
  assert.equal(json.onnxRepo, "Xenova/bge-reranker-large");
  assert.equal(json.model, undefined);

  const md = formatExportMarkdown("Title", ["Note"], ["col1", "col2"], [{
    col1: "a|b",
    col2: "c",
  }]);
  assert.ok(md.includes("a\\|b"));
  assert.ok(md.includes("BAAI/bge-reranker-large"));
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

test("BgeRerankerLargeClient & MultilingualE5Client: coalesced load, FIFO, err.isDisposed", async () => {
  const spawned = [];
  const client = new BgeRerankerLargeClient({
    workerFactory: (url) => {
      assert.match(String(url), /bge-reranker-large\/worker\.js$/);
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  spawned[0].emit("message", { data: { type: "error", id: null, message: "Offline" } });
  await assert.rejects(l1, /Offline/);
  await assert.rejects(l2, /Offline/);
  assert.equal(spawned[0].terminated, true);

  const l3 = client.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 580.04,
      id2label: DEFAULT_ID2LABEL,
      classNames: ["LABEL_0"],
    },
  });
  assert.equal((await l3).sizeMB, 580.04);

  const r1 = client.rerank("query 1", ["a", "b"]);
  const r2 = client.rerank("query 2", ["c", "d"]);
  const runs = () => spawned[1].posted.filter((m) => m.type === "run");
  assert.equal(runs().length, 1);
  spawned[1].emit("message", {
    data: {
      type: "result",
      id: runs()[0].id,
      results: [
        { idx: 0, passage: "a", logit: 1.5, prob: sigmoid(1.5), lexical: 0 },
        { idx: 1, passage: "b", logit: -0.5, prob: sigmoid(-0.5), lexical: 0 },
      ],
      classNames: ["LABEL_0"],
      nanCount: 0,
      ms: 120,
      perPairMs: 60,
    },
  });
  assert.equal((await r1).results[0].logit, 1.5);
  assert.equal(runs().length, 2);

  client.dispose("Released");
  await assert.rejects(r2, (err) => err?.isDisposed === true);
  assert.equal(spawned[1].terminated, true);

  const eSpawned = [];
  const e5 = new MultilingualE5Client({
    workerFactory: (url) => {
      assert.match(String(url), /multilingual-e5-small\/worker\.js$/);
      const w = createFakeWorker();
      eSpawned.push(w);
      return w;
    },
  });
  const eload = e5.load();
  eSpawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await eload;
  const ecall = e5.embed([
    { text: "query text", kind: "query" },
    { text: "doc text", kind: "passage" },
  ]);
  const em = eSpawned[0].posted.find((m) => m.type === "embed");
  eSpawned[0].emit("message", {
    data: {
      type: "embed",
      id: em.id,
      vectors: [[1, 0], [0.9, 0.1]],
      sims: [[1, 0.9], [0.9, 1]],
      ms: 35,
      device: "wasm",
    },
  });
  const eres = await ecall;
  assert.equal(eres.vectors.length, 2);
  assert.equal(eres.nanCount, 0);
  e5.dispose("Done");
  assert.equal(eSpawned[0].terminated, true);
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
  { rel: "index.html", canonical: "https://webai.show/models/bge-reranker-large/", upload: true },
  {
    rel: "basics/index.html",
    canonical: "https://webai.show/models/bge-reranker-large/basics/",
    upload: false,
  },
  {
    rel: "practical/index.html",
    canonical: "https://webai.show/models/bge-reranker-large/practical/",
    upload: true,
  },
  {
    rel: "wild/index.html",
    canonical: "https://webai.show/models/bge-reranker-large/wild/",
    upload: false,
  },
  {
    rel: "multi-model/index.html",
    canonical: "https://webai.show/models/bge-reranker-large/multi-model/",
    upload: true,
  },
];

test("every file: zero .innerHTML, --good/--bad only, zero raw hex, semver pins, no acceptance.json", () => {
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

test("worker lifecycle invariants and shared Transformers.js pin", () => {
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/);
  assert.match(workerSrc, /task: "text-classification"/);
  assert.match(workerSrc, /model: "Xenova\/bge-reranker-large"/);
  assert.match(workerSrc, /dtype: "q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.equal(
    [...workerSrc.matchAll(/const reqDisposeEpoch = disposeEpoch;\s*(?:await\s+)?enqueueOp\(/g)]
      .length,
    3,
  );
  assert.match(
    workerSrc,
    /await ensureLoaded\(\{ emitReady: false, reqDisposeEpoch: myDisposeEpoch \}\);\s*\n?\s*\}?\s*\n?\s*const myLoadEpoch = loadEpoch;/,
  );
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /model\?\.dispose\?\.\(\)/);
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
      new RegExp(`rel="canonical"\\s+href="${canonical.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"`),
      `${rel} canonical`,
    );
    assert.match(html, /<main id="content" tabindex="-1">/, `${rel} <main>`);
    assert.match(html, /<nav class="crumbs"/, `${rel} nav.crumbs`);
    assert.match(html, /<nav class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(html, /modelId: "Xenova\/bge-reranker-large"/, `${rel} literal modelId`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} visible .status.err`);
    assert.match(html, /err\?\.isDisposed/, `${rel} isDisposed suppression`);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /role="status"/);
    assert.match(html, /function clearInputError\(\)/, `${rel} defines clearInputError()`);
    assert.match(html, /addEventListener\("input",/, `${rel} wires input error-clearing listener`);
    if (upload) {
      assert.match(html, /type="file"/, `${rel} file input`);
      assert.match(html, /wireFileAndDrop\(/, `${rel} wireFileAndDrop`);
      assert.match(html, /wireWindowPaste\(/, `${rel} wireWindowPaste`);
      assert.match(
        html,
        /finally\s*\{\s*if\s*\(myInputSeq === inputSeq\)\s*\{\s*readingFile = false;\s*syncControls\(\);/,
        `${rel} handleFiles finally resets readingFile`,
      );
    }
    const panels = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(panels.length >= 2, `${rel} has show-code panels`);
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
    mm.indexOf("data-model-pack") < mm.indexOf("stage-cards"),
    "Pack Bar placed ABOVE .stage-cards",
  );
  assert.equal([...mm.matchAll(/group: false/g)].length, 2, "both stage loaders pass group: false");
  assert.match(mm, /modelId: "Xenova\/multilingual-e5-small"/);
  assert.match(mm, /modelId: "Xenova\/bge-reranker-large"/);
  assert.match(mm, /siblingLoader\?\.getSnapshot\?\.\(\)/);
  assert.match(mm, /s1ReleasedAt = -Infinity/);
  assert.match(mm, /s2ReleasedAt = -Infinity/);
  assert.match(mm, /res\.classNames/);
});

test("conformance.json and _questions.json are schema-valid", () => {
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.id, "bge-reranker-large");
  assert.equal(suite.identity.hfId, "Xenova/bge-reranker-large");
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.equal(critique.id, "bge-reranker-large");
  assert.ok(critique.guidanceConsulted.length >= 2);
});
