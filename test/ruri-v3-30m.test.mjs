// Unit, worker-lifecycle, Effortless Input UX, OWASP CSV/JSON export, static-invariant,
// Show-the-code delimiter-balance, and conformance/critique schema tests for models/ruri-v3-30m/.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeJapaneseText,
  ARCHITECTURE,
  BASICS_LONG_PASSAGES,
  CATALOGUE_TASK,
  classifyTokenScript,
  COMBINED_MULTI_MB,
  computeRetrievalMargin,
  CONTEXT_CAP_OPTIONS,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  DEFAULT_CONTEXT_CAP,
  defaultRelevantIndices,
  EMBEDDING_DIM,
  escapeCsvCell,
  formatExportCsv,
  formatExportJson,
  formatRuriText,
  l2Norm,
  l2Normalize,
  LICENSE_SPDX,
  MAX_CONTEXT_TOKENS,
  meanPoolHidden,
  MODEL_SIZE_MB,
  MULTIMODEL_PRESETS,
  ONNX_CONFIG_BYTES,
  ONNX_FILE,
  ONNX_MODEL_BYTES,
  ONNX_REPO,
  ONNX_SIZE_MB,
  OVERVIEW_PRESETS,
  parseCorpusFile,
  parseCsv,
  PIPELINE_TASK,
  PRACTICAL_CORPUS_PRESETS,
  rankByQuery,
  RURI_PREFIXES,
  STAGE2_MODEL,
  STAGE2_SIZE_MB,
  stripRuriPrefix,
  summarizeTokens,
  summarizeVector,
  TOKENIZATION_SAMPLES,
  TOKENIZER_CONFIG_BYTES,
  TOKENIZER_JSON_BYTES,
  TOTAL_DOWNLOAD_BYTES,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_DTYPE,
  WILD_STRESS_SUITES,
} from "../models/ruri-v3-30m/ruri-core.mjs";
import { OpusMtStageClient, RuriEmbedEngine } from "../models/ruri-v3-30m/ruri-client.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "ruri-v3-30m");

test("metadata constants are grounded in HF API ?blobs=true, config.json, and README.md", () => {
  assert.equal(UPSTREAM_MODEL, "cl-nagoya/ruri-v3-30m");
  assert.equal(ONNX_REPO, "onnx-community/ruri-v3-30m-ONNX");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(CATALOGUE_TASK, "sentence-similarity");
  assert.equal(PIPELINE_TASK, "feature-extraction");
  assert.equal(LICENSE_SPDX, "Apache-2.0");
  assert.equal(EMBEDDING_DIM, 256);
  assert.equal(VOCAB_SIZE, 102400);
  assert.equal(MAX_CONTEXT_TOKENS, 8192);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(
    TOTAL_DOWNLOAD_BYTES,
    ONNX_MODEL_BYTES + ONNX_CONFIG_BYTES + TOKENIZER_JSON_BYTES + TOKENIZER_CONFIG_BYTES,
  );
  assert.equal(TOTAL_DOWNLOAD_BYTES, 43_778_410);
  assert.equal(MODEL_SIZE_MB, 43.78);
  assert.equal(ONNX_SIZE_MB, 37.05);
  assert.equal(STAGE2_MODEL, "Xenova/opus-mt-ja-en");
  assert.equal(STAGE2_SIZE_MB, 108.71);
  assert.equal(COMBINED_MULTI_MB, 152.49);
  assert.ok(CONTEXT_CAP_OPTIONS.includes(DEFAULT_CONTEXT_CAP));
  assert.match(ARCHITECTURE, /ModernBertModel/);
});

test("Ruri v3 1+3 task prefixes apply idempotently and strip cleanly", () => {
  assert.equal(RURI_PREFIXES.bare, "");
  assert.equal(RURI_PREFIXES.topic, "トピック: ");
  assert.equal(RURI_PREFIXES.query, "検索クエリ: ");
  assert.equal(RURI_PREFIXES.document, "検索文書: ");

  assert.equal(formatRuriText("瑠璃色はどんな色？", "query"), "検索クエリ: 瑠璃色はどんな色？");
  assert.equal(
    formatRuriText("検索クエリ: 瑠璃色はどんな色？", "query"),
    "検索クエリ: 瑠璃色はどんな色？",
  );
  assert.equal(
    formatRuriText("検索クエリ: 瑠璃色はどんな色？", "document"),
    "検索文書: 瑠璃色はどんな色？",
  );
  assert.equal(formatRuriText("瑠璃色のサーファー", "topic"), "トピック: 瑠璃色のサーファー");
  assert.equal(formatRuriText("トピック: 瑠璃色のサーファー", "bare"), "瑠璃色のサーファー");
  assert.equal(stripRuriPrefix("検索文書:   テスト"), "テスト");
  assert.equal(formatRuriText("   ", "query"), "");
});

test("masked mean pooling, L2 norm, cosine matrix, ranking, and margins", () => {
  const data = new Float32Array([3, 4, 1, 0, 99, 99]);
  const pooled = meanPoolHidden(data, [1, 3, 2], [1, 1, 0]);
  assert.equal(pooled.tokens, 2);
  assert.equal(pooled.nanCount, 0);
  assert.deepEqual(Array.from(pooled.pooled), [2, 2]);
  assert.ok(Math.abs(l2Norm(pooled.vector) - 1) < 1e-6);

  // Non-finite hidden-state outputs must be counted before L2 normalization zeros them.
  const corrupt = meanPoolHidden(
    new Float32Array([1, Number.NaN, 3, Infinity, Number.NaN, 5]),
    [1, 3, 2],
    [1, 1, 0],
  );
  assert.equal(corrupt.nanCount, 2);
  assert.equal(countNonFinite(corrupt.vector), 0);
  assert.deepEqual(Array.from(corrupt.vector), [1, 0]);
  const allCorrupt = meanPoolHidden(
    new Float32Array([Infinity, Number.NaN]),
    [1, 1, 2],
    [1],
  );
  assert.equal(allCorrupt.nanCount, 2);
  assert.deepEqual(Array.from(allCorrupt.vector), [0, 0]);

  const normZero = l2Normalize([0, 0, 0]);
  assert.equal(normZero.norm, 0);
  assert.deepEqual(Array.from(normZero.vector), [0, 0, 0]);

  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1])) < 1e-12);
  const mat = cosineMatrix([[1, 0], [0, 1], [1, 1]]);
  assert.equal(mat[0][0], 1);
  assert.ok(Math.abs(mat[0][2] - Math.SQRT1_2) < 1e-9);
  assert.equal(mat[2][0], mat[0][2]);

  assert.equal(countNonFinite([1, Number.NaN, Infinity, -2]), 2);
  const summary = summarizeVector([0.5, -0.5, 0.5, -0.5], 2);
  assert.equal(summary.dim, 4);
  assert.ok(Math.abs(summary.l2 - 1) < 1e-9);
  assert.equal(summary.topDims.length, 2);

  const ranked = rankByQuery([1, 0], [[0, 1], [1, 0.1], [0.5, 0.5]], [{ id: "A" }, { id: "B" }, {
    id: "C",
  }]);
  assert.deepEqual(ranked.map((r) => r.item.id), ["B", "C", "A"]);
  const margin = computeRetrievalMargin(ranked, [1]);
  assert.equal(margin.top1Relevant, true);
  assert.ok(margin.margin > 0);
  assert.deepEqual(defaultRelevantIndices(2), [0]);
  assert.deepEqual(defaultRelevantIndices(4), [0, 1]);
});

test("Japanese script analysis, SentencePiece piece classification, corpus parsing, and OWASP CSV/JSON export", () => {
  const mixed = analyzeJapaneseText("最新のブラウザで日本語モデルを実行する");
  assert.ok(mixed.kanji > 0 && mixed.hiragana > 0 && mixed.katakana > 0);
  assert.equal(mixed.scriptHint, "Kanji + Hiragana + Katakana");

  assert.equal(classifyTokenScript("<s>"), "special");
  assert.equal(classifyTokenScript("▁瑠璃"), "kanji");
  assert.equal(classifyTokenScript("るり"), "hiragana");
  assert.equal(classifyTokenScript("ブラウザ"), "katakana");
  assert.equal(classifyTokenScript("Ruri"), "ascii");

  const tokSum = summarizeTokens("瑠璃色", [
    { id: 1, piece: "<s>" },
    { id: 64260, piece: "瑠璃" },
    { id: 1200, piece: "色" },
    { id: 2, piece: "</s>" },
  ]);
  assert.equal(tokSum.totalTokens, 4);
  assert.equal(tokSum.contentTokens, 2);
  assert.equal(tokSum.chars, 3);

  const txtDocs = parseCorpusFile("Doc one\n---\nDoc two", "notes.txt");
  assert.equal(txtDocs.length, 2);
  const mdDocs = parseCorpusFile("# 見出し1\n本文A\n## 見出し2\n本文B", "guide.md");
  assert.deepEqual(mdDocs.map((d) => d.title), ["見出し1", "見出し2"]);
  const csvRows = parseCsv('id,title,text\n1,"A,B","日本語テスト"');
  assert.equal(csvRows.length, 2);
  const csvDocs = parseCorpusFile('id,title,text\n1,"Title A","日本語テスト"', "kb.csv");
  assert.equal(csvDocs[0].id, "1");
  assert.equal(csvDocs[0].text, "日本語テスト");
  const jsonDocs = parseCorpusFile(
    JSON.stringify({ documents: [{ id: "J1", text: "JSON本文" }] }),
    "kb.json",
  );
  assert.equal(jsonDocs[0].id, "J1");
  assert.throws(() => parseCorpusFile("{}", "bad.json"), /JSON upload must be/);

  assert.equal(escapeCsvCell("=cmd()"), "'=cmd()");
  assert.equal(escapeCsvCell("  +1"), "'  +1");
  assert.equal(escapeCsvCell("-2"), "'-2");
  assert.equal(escapeCsvCell("@SUM"), "'@SUM");
  const csvOut = formatExportCsv([{ a: "=1", b: 'x,"y"' }], ["a", "b"]);
  assert.equal(csvOut, 'a,b\r\n\'=1,"x,""y"""\r\n');
  const jsonOut = JSON.parse(formatExportJson({ mode: "unit-test" }));
  assert.equal(jsonOut.upstreamModel, "cl-nagoya/ruri-v3-30m");
  assert.equal(jsonOut.onnxRepo, "onnx-community/ruri-v3-30m-ONNX");
  assert.equal(jsonOut.mode, "unit-test");
});

test("curated presets are well-formed for all 5 routes", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 3);
  for (const p of OVERVIEW_PRESETS) {
    assert.ok(p.documents.length >= 4);
    assert.ok(p.documents.some((d) => d.relevant) && p.documents.some((d) => !d.relevant));
  }
  assert.ok(BASICS_LONG_PASSAGES.documents.length >= 3);
  assert.ok(TOKENIZATION_SAMPLES.length >= 3);
  assert.ok(PRACTICAL_CORPUS_PRESETS.every((p) => p.documents.length >= 10));
  assert.ok(WILD_STRESS_SUITES.length >= 4);
  assert.ok(MULTIMODEL_PRESETS.every((p) => p.documents.length >= 8));
});

// ── Fake worker helper for FIFO + lifecycle tests ──────────────────────────────────────────────────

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
      for (const fn of listeners.get(type) || []) {
        fn(type === "message" ? { data: payload } : payload);
      }
    },
  };
}

test("RuriEmbedEngine: coalesced load, strict FIFO queue, batch cancel, and clean dispose", async () => {
  const workers = [];
  const engine = new RuriEmbedEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      workers.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.length, 1);
  assert.equal(workers[0].posted[0].type, "load");
  workers[0].emit("message", { type: "ready", device: "wasm" });
  await Promise.all([l1, l2]);
  assert.equal(engine.ready, true);

  const p1 = engine.embed(["one"]);
  const p2 = engine.embed(["two"]);
  assert.equal(workers[0].posted.length, 2, "only 1 embed in flight at a time (FIFO)");
  const id1 = workers[0].posted[1].id;
  workers[0].emit("message", { type: "result", id: id1, embeddings: [[1]], ms: 5, nanCount: 0 });
  await p1;
  assert.equal(workers[0].posted.length, 3, "second embed dispatches after first resolves");
  const id2 = workers[0].posted[2].id;

  // Batch cancel while queued
  const b1 = engine.batchEmbed([{ id: "B1", text: "hi" }]);
  engine.cancelBatch(b1.jobId);
  const b1Res = await b1.promise;
  assert.equal(b1Res.cancelled, true);

  // Dispose rejects pending call with err.isDisposed === true
  engine.dispose("user released");
  assert.equal(workers[0].terminated, true);
  assert.equal(workers[0].posted.at(-1).type, "dispose");
  await assert.rejects(p2, (err) => err?.isDisposed === true);

  // Clean reload after fatal error
  const eng2 = new RuriEmbedEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      workers.push(w);
      return w;
    },
  });
  const failLoad = eng2.load();
  workers.at(-1).emit("error", { message: "boom" });
  await assert.rejects(failLoad, /boom/);
  const okLoad = eng2.load();
  workers.at(-1).emit("message", { type: "ready", device: "wasm" });
  await okLoad;
  assert.equal(eng2.ready, true);
});

test("OpusMtStageClient: FIFO serialization, batch cancel, and clean dispose", async () => {
  const workers = [];
  const client = new OpusMtStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      workers.push(w);
      return w;
    },
  });
  const lp = client.load();
  workers[0].emit("message", { type: "ready", device: "wasm" });
  await lp;
  const b = client.translateBatch(["日本語テスト"]);
  const bId = workers[0].posted[1].id;
  client.cancelBatch(bId);
  assert.equal(workers[0].posted[2].type, "cancel");
  client.dispose("released");
  await assert.rejects(b.promise, (err) => err?.isDisposed === true);
});

// ── Static invariants & Show-the-code delimiter balance ─────────────────────────────────────────────

const ROUTES = [
  { rel: "index.html", canonical: "https://webai.show/models/ruri-v3-30m/" },
  { rel: "basics/index.html", canonical: "https://webai.show/models/ruri-v3-30m/basics/" },
  { rel: "practical/index.html", canonical: "https://webai.show/models/ruri-v3-30m/practical/" },
  { rel: "wild/index.html", canonical: "https://webai.show/models/ruri-v3-30m/wild/" },
  {
    rel: "multi-model/index.html",
    canonical: "https://webai.show/models/ruri-v3-30m/multi-model/",
  },
];

function checkDelimiterBalance(text) {
  let curly = 0;
  let paren = 0;
  let bracket = 0;
  let inSingle = false;
  let inDouble = false;
  let inTemplate = false;
  let escaped = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if ((inSingle || inDouble || inTemplate) && ch === "\\") {
      escaped = true;
      continue;
    }
    if (!inDouble && !inTemplate && ch === "'") {
      inSingle = !inSingle;
      continue;
    }
    if (!inSingle && !inTemplate && ch === '"') {
      inDouble = !inDouble;
      continue;
    }
    if (!inSingle && !inDouble && ch === "`") {
      inTemplate = !inTemplate;
      continue;
    }
    if (inSingle || inDouble || inTemplate) continue;
    if (ch === "/" && text[i + 1] === "/") {
      while (i < text.length && text[i] !== "\n") i++;
      continue;
    }
    if (ch === "{") curly++;
    else if (ch === "}") curly--;
    else if (ch === "(") paren++;
    else if (ch === ")") paren--;
    else if (ch === "[") bracket++;
    else if (ch === "]") bracket--;
    if (curly < 0 || paren < 0 || bracket < 0) return false;
  }
  return curly === 0 && paren === 0 && bracket === 0;
}

test("static invariants: zero .innerHTML, zero raw hex, zero --ok/--err, pin hygiene, and worker lifecycle", () => {
  const allFiles = [
    ...ROUTES.map((r) => path.join(MODEL_DIR, r.rel)),
    path.join(MODEL_DIR, "ruri.css"),
    path.join(MODEL_DIR, "ruri-core.mjs"),
    path.join(MODEL_DIR, "ruri-client.js"),
    path.join(MODEL_DIR, "worker.js"),
    path.join(MODEL_DIR, "conformance.json"),
    path.join(MODEL_DIR, "_questions.json"),
  ].filter((f) => fs.existsSync(f));

  const auditTransformersRe = /@huggingface\/transformers@([^/ \t"'<>`]+)/g;
  const auditOrtRe = /onnxruntime-web@([^/ \t"'<>`]+)/g;

  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    for (const m of src.matchAll(auditTransformersRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `non-semver pin token in ${rel}: ${m[0]}`);
    }
    for (const m of src.matchAll(auditOrtRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `non-semver ORT pin token in ${rel}: ${m[0]}`);
    }
    if (f.endsWith(".json")) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad`);
    assert.doesNotMatch(src, /\(0 NaN\)/, `${rel} must not hardcode (0 NaN)`);
    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} raw hex color`);
    } else if (f.endsWith(".js") || f.endsWith(".mjs")) {
      assert.doesNotMatch(src, /["'`]#[0-9a-fA-F]{3,8}["'`]/, `${rel} raw hex color literal`);
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/gi)) {
        assert.doesNotMatch(sm[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> raw hex`);
      }
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
        assert.doesNotMatch(sm[1], /["'`]#[0-9a-fA-F]{3,8}["'`]/, `${rel} <script> raw hex`);
      }
    }
  }

  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "ruri.css"), "utf8");
  assert.match(cssSrc, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(
    workerSrc,
    /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/,
    "no inline override",
  );
  assert.match(workerSrc, /AutoTokenizer\.from_pretrained\("cl-nagoya\/ruri-v3-30m"/);
  assert.match(workerSrc, /AutoModel\.from_pretrained\("onnx-community\/ruri-v3-30m-ONNX"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  const enqueueSites = [
    ...workerSrc.matchAll(
      /const reqDisposeEpoch = disposeEpoch;\s*(?:activeBatchJobId = msg\.id;\s*)?enqueueOp\(/g,
    ),
  ];
  assert.equal(
    enqueueSites.length,
    4,
    "load/embed/batchEmbed/tokenize capture reqDisposeEpoch synchronously",
  );
  assert.match(workerSrc, /disposeEpoch \+= 1;\s*loadEpoch \+= 1;/);
  assert.equal(
    [...workerSrc.matchAll(/disposeEpoch \+=/g)].length,
    1,
    "single disposeEpoch increment",
  );
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
});

test("all 5 routes: landmarks, loaders, Effortless Input UX, multi-model pack, and balanced Show the code bounds", () => {
  const fileLines = new Map();
  const linesOf = (abs) => {
    if (!fileLines.has(abs)) fileLines.set(abs, fs.readFileSync(abs, "utf8").split("\n"));
    return fileLines.get(abs);
  };

  for (const { rel, canonical } of ROUTES) {
    const abs = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(abs, "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical`);
    assert.match(html, /<main\b/, `${rel} <main>`);
    assert.match(html, /<nav class="crumbs"/, `${rel} crumbs`);
    assert.match(html, /<nav class="ladder-nav"/, `${rel} ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(html, /modelId: "onnx-community\/ruri-v3-30m-ONNX"/, `${rel} literal modelId`);
    assert.match(html, /ruri\.css/, `${rel} shared ruri.css`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} visible .status.err`);
    assert.match(html, /err\?\.isDisposed/, `${rel} isDisposed suppression`);
    assert.match(html, /onDispose:/, `${rel} onDispose`);
    assert.match(html, /pagehide/, `${rel} pagehide`);
    assert.match(html, /role="status"/, `${rel} role="status"`);
    assert.match(html, /type="file"/, `${rel} visible file input`);
    assert.match(html, /\.txt,\.md,\.csv,\.json/, `${rel} file types`);
    assert.match(html, /clearInputError/, `${rel} clearInputError`);

    const panels = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(panels.length >= 1, `${rel} Show the code`);
    for (const m of panels) {
      const target = path.resolve(path.dirname(abs), m[1]);
      assert.ok(fs.existsSync(target), `${rel} target ${m[1]} exists`);
      const lines = linesOf(target);
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.ok(end > start && end <= lines.length, `${rel} ${m[1]} bounds ${start}-${end}`);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?(?:function\s+\w+\(|class\s+\w+)/,
        `${rel} ${m[1]} start line ${start} is declaration`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${m[1]} end line ${end} is closing brace`);
      const slice = lines.slice(start - 1, end).join("\n");
      assert.equal(
        checkDelimiterBalance(slice),
        true,
        `${rel} ${m[1]} ${start}-${end} balanced delimiters`,
      );
    }
  }

  const mm = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.ok(
    mm.indexOf("data-model-pack") < mm.indexOf('class="stage-cards"'),
    "pack mounted above .stage-cards",
  );
  assert.equal([...mm.matchAll(/group: false/g)].length, 2, "group: false on both loaders");
  assert.match(mm, /id: "ruri-v3-30m-stage1"/);
  assert.match(mm, /id: "opus-mt-ja-en-stage2"/);
  assert.match(mm, /s1ReleasedAt = -Infinity/);
  assert.match(mm, /s2ReleasedAt = -Infinity/);
  assert.match(mm, /operation === "clearing"/);
  assert.match(mm, /modelId: "Xenova\/opus-mt-ja-en"/);
});

test("conformance.json and _questions.json (when authored) are schema-valid", () => {
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.id, "ruri-v3-30m");
  assert.equal(suite.identity.hfId, "cl-nagoya/ruri-v3-30m");
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const critique = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(critique), []);
    assert.equal(critique.id, "ruri-v3-30m");
    assert.ok(critique.guidanceConsulted.length >= 3);
  }
});
