// Unit, Matryoshka 1024->128 sweep, Arctic-L vs Arctic-M comparison, deterministic 2D PCA,
// RFC 4180 ragged CSV + column picker + JSONL parsing, OWASP formula-safe CSV/JSON/Markdown exports,
// lifecycle/FIFO worker clients, NON_LITERAL_STAGE_PATTERNS, design tokens, vm.Script-balanced
// show-code data-lines, and conformance/critique schema tests for models/snowflake-arctic-embed-l-v2-0/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  angularDistanceDeg,
  ARCHITECTURE,
  BASICS_PRESETS,
  CLS_TOKEN_ID,
  COMBINED_ONNX_MB,
  compareLvsM,
  computeMrlSweep,
  computeRetrievalMetrics,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  EMBEDDING_DIM,
  escapeCsvCell,
  estimateVectorStorage,
  euclideanDistance,
  extractPassagesFromCsvTable,
  fitPca2D,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  formatQuery,
  guessLanguageBadge,
  HF_PIPELINE_TAG,
  inspectCsvTable,
  INTERMEDIATE_SIZE,
  kendallTauBetweenRankings,
  l2Norm,
  l2Normalize,
  LICENSE,
  LICENSE_SPDX,
  MASK_TOKEN_ID,
  MAX_CONTEXT_TOKENS,
  MAX_POSITION_EMBEDDINGS,
  MRL_DIM,
  MRL_DIMS,
  MTEB_BENCHMARKS,
  MULTIMODEL_PRESETS,
  normalizeCsvRow,
  NUM_HEADS,
  NUM_LAYERS,
  ONNX_FILE,
  ONNX_REPO,
  ONNX_SIZE_MB,
  OVERVIEW_PRESETS,
  PAD_TOKEN_ID,
  PARAM_NON_EMB_M,
  PARAM_TOTAL_M,
  parseRfc4180Csv,
  parseUploadedPassages,
  POOLING,
  PRACTICAL_PRESETS,
  projectPca2D,
  QUERY_PREFIX,
  rankByQuery,
  SEP_TOKEN_ID,
  spearmanBetweenRankings,
  STAGE2_DIM,
  STAGE2_DTYPE,
  STAGE2_ONNX_BYTES,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  summarizeVector,
  TASK,
  TOKENIZER_BYTES,
  truncateMrl,
  UNK_TOKEN_ID,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WASM_TOTAL_BYTES,
  WILD_PROBES,
} from "../models/snowflake-arctic-embed-l-v2-0/arctic-l-core.mjs";
import {
  ArcticLV2Engine,
  ArcticMV2Stage2Client,
  computeLabelBoxes,
} from "../models/snowflake-arctic-embed-l-v2-0/arctic-l-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/snowflake-arctic-embed-l-v2-0");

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

function blankNonScript(src) {
  const keep = new Uint8Array(src.length);
  const re = /<script\b[^>]*>([\s\S]*?)<\/script\s*>/gi;
  let m;
  while ((m = re.exec(src))) {
    if (m[1].length === 0) continue;
    const start = m.index + m[0].indexOf(m[1]);
    for (let i = start; i < start + m[1].length; i++) keep[i] = 1;
  }
  return src.split("").map((ch, i) => (keep[i] || ch === "\n" ? ch : " ")).join("");
}

function blankStringsAndComments(src) {
  const out = src.split("");
  const n = src.length;
  let i = 0;
  while (i < n) {
    const ch = src[i];
    if (ch === "/" && src[i + 1] === "/") {
      while (i < n && src[i] !== "\n") out[i++] = " ";
    } else if (ch === "/" && src[i + 1] === "*") {
      while (i < n && !(src[i] === "*" && src[i + 1] === "/")) {
        if (src[i] !== "\n") out[i] = " ";
        i++;
      }
      for (let k = 0; k < 2 && i < n; k++, i++) if (src[i] !== "\n") out[i] = " ";
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const quote = ch;
      i++;
      while (i < n && src[i] !== quote) {
        if (quote !== "`" && src[i] === "\n") break;
        if (src[i] !== "\n") out[i] = " ";
        i++;
        if (src[i - 1] === "\\" && i < n) {
          if (src[i] !== "\n") out[i] = " ";
          i++;
        }
      }
      i++;
    } else {
      i++;
    }
  }
  return out.join("");
}

test("grounded metadata constants match HF Snowflake/snowflake-arctic-embed-l-v2.0 and Stage 2 M-v2.0", () => {
  assert.equal(UPSTREAM_MODEL, "Snowflake/snowflake-arctic-embed-l-v2.0");
  assert.equal(ONNX_REPO, "Snowflake/snowflake-arctic-embed-l-v2.0");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(WASM_BYTES, 569_721_975);
  assert.equal(TOKENIZER_BYTES, 17_083_074);
  assert.equal(WASM_TOTAL_BYTES, 586_807_206);
  assert.equal(ONNX_SIZE_MB, 569.72);
  assert.equal(WASM_SIZE_MB, 586.81);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(TASK, "feature-extraction");
  assert.equal(HF_PIPELINE_TAG, "sentence-similarity");
  assert.equal(LICENSE, "apache-2.0");
  assert.equal(LICENSE_SPDX, "Apache-2.0");
  assert.equal(NUM_LAYERS, 24);
  assert.equal(NUM_HEADS, 16);
  assert.equal(EMBEDDING_DIM, 1024);
  assert.equal(INTERMEDIATE_SIZE, 4096);
  assert.equal(VOCAB_SIZE, 250002);
  assert.equal(MAX_POSITION_EMBEDDINGS, 8194);
  assert.equal(MAX_CONTEXT_TOKENS, 8192);
  assert.equal(MRL_DIM, 256);
  assert.deepEqual(MRL_DIMS, [1024, 512, 256, 128]);
  assert.equal(POOLING, "cls");
  assert.equal(PARAM_TOTAL_M, 568);
  assert.equal(PARAM_NON_EMB_M, 303);
  assert.equal(CLS_TOKEN_ID, 0);
  assert.equal(PAD_TOKEN_ID, 1);
  assert.equal(SEP_TOKEN_ID, 2);
  assert.equal(UNK_TOKEN_ID, 3);
  assert.equal(MASK_TOKEN_ID, 250001);
  assert.equal(QUERY_PREFIX, "query: ");
  assert.equal(formatQuery("hello", true), "query: hello");
  assert.equal(formatQuery("query: hello", true), "query: hello");
  assert.equal(formatQuery("hello", false), "hello");
  assert.equal(MTEB_BENCHMARKS.beir15_1024, 55.6);
  assert.equal(MTEB_BENCHMARKS.beir15_256, 54.3);
  assert.match(ARCHITECTURE, /XLMRobertaModel.*24 layers.*1024 hidden/);

  assert.equal(STAGE2_REPO, "Snowflake/snowflake-arctic-embed-m-v2.0");
  assert.equal(STAGE2_DIM, 768);
  assert.equal(STAGE2_ONNX_BYTES, 310_916_060);
  assert.equal(STAGE2_SIZE_MB, 310);
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(COMBINED_ONNX_MB, 880.64);
});

test("vector math, MRL 1024->128 sweep, 2D PCA, and Arctic-L vs Arctic-M comparator are exact", () => {
  assert.ok(Math.abs(l2Norm([3, 4]) - 5) < 1e-12);
  const { vector, norm } = l2Normalize([3, 4]);
  assert.ok(Math.abs(norm - 5) < 1e-12);
  assert.ok(Math.abs(vector[0] - 0.6) < 1e-6);
  assert.equal(l2Normalize([0, 0, 0]).norm, 0);
  assert.equal(countNonFinite([0.1, NaN, Infinity, -Infinity, 0.2]), 3);

  const mrl = truncateMrl([3, 4, 10, 20], 2);
  assert.equal(mrl.length, 2);
  assert.ok(Math.abs(l2Norm(mrl) - 1) < 1e-6);

  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  assert.ok(Math.abs(euclideanDistance([1, 0], [0, 1]) - Math.SQRT2) < 1e-12);
  assert.ok(Math.abs(angularDistanceDeg(0) - 90) < 1e-12);

  // Matryoshka sweep across 1024 -> 512 -> 256 -> 128
  const qVec = new Float32Array(1024);
  const relVec = new Float32Array(1024);
  const distVec = new Float32Array(1024);
  qVec[0] = 0.9;
  qVec[10] = 0.2;
  relVec[0] = 0.85;
  relVec[10] = 0.3;
  distVec[300] = 0.95;
  const items = [
    { id: "R1", relevant: true, text: "Rel" },
    { id: "D1", relevant: false, text: "Dist" },
  ];
  const curve = computeMrlSweep(qVec, [relVec, distVec], items, null, MRL_DIMS);
  assert.equal(curve.length, 4);
  assert.equal(curve[0].dim, 1024);
  assert.equal(curve[2].dim, 256);
  assert.equal(curve[2].compressionRatio, 4);
  assert.equal(curve[2].top1Hit, true);
  assert.equal(curve[3].dim, 128);
  assert.equal(curve[3].compressionRatio, 8);

  // Stage 1 Arctic-L vs Stage 2 Arctic-M comparator
  const lQ = new Array(1024).fill(0);
  const lD1 = new Array(1024).fill(0);
  const lD2 = new Array(1024).fill(0);
  lQ[0] = 1;
  lD1[0] = 0.9;
  lD2[1] = 1;
  const mQ = new Array(768).fill(0);
  const mD1 = new Array(768).fill(0);
  const mD2 = new Array(768).fill(0);
  mQ[0] = 1;
  mD1[0] = 0.4;
  mD1[1] = 0.9;
  mD2[0] = 0.8;
  mD2[1] = 0.6;
  const cmp = compareLvsM(lQ, [lD1, lD2], mQ, [mD1, mD2], items, { lMs: 120, mMs: 60 });
  assert.equal(cmp.lTop1Id, "R1");
  assert.equal(cmp.mTop1Id, "D1");
  assert.equal(cmp.top1Agreed, false);
  assert.equal(cmp.lMrr5, 1);
  assert.equal(cmp.mMrr5, 0.5);
  assert.equal(cmp.speedRatio, 0.5);
  assert.equal(cmp.nanCount, 0);

  const vecs = [
    [1, 0, 0, 0],
    [0.9, 0.2, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0.9, 0.3],
  ];
  const pca = fitPca2D(vecs);
  assert.equal(pca.points.length, 4);
  const proj = projectPca2D(vecs[0], pca);
  assert.ok(Number.isFinite(proj.x) && Number.isFinite(proj.y));

  const sumVec = summarizeVector(
    new Array(1024).fill(0).map((_, i) => (i % 2 === 0 ? 0.03 : -0.03)),
  );
  assert.equal(sumVec.dim, 1024);
  assert.equal(sumVec.histogram.length, 16);

  const mat = cosineMatrix(vecs, 2);
  assert.equal(mat.length, 4);

  const st = estimateVectorStorage(100, 1024);
  assert.equal(st.fp32Bytes, 409600);
  assert.equal(st.mrl256Fp32Bytes, 102400);
  assert.equal(st.mrl256Int4Bytes, 12800);

  assert.equal(guessLanguageBadge("電池の膨張は内部ガスの蓄積").code, "ja");
  assert.equal(guessLanguageBadge("Wenn sich ein Akku aufbläht").code, "de");
  assert.equal(guessLanguageBadge("La batterie tient toute la journée").code, "fr");

  assert.equal(kendallTauBetweenRankings([0, 1, 2], [0, 1, 2]), 1);
  assert.equal(spearmanBetweenRankings([0, 1, 2], [2, 1, 0]), -1);

  const boxes = computeLabelBoxes(
    [
      { px: 100, py: 100, w: 48, h: 15 },
      { px: 102, py: 102, w: 48, h: 15 },
    ],
    400,
    240,
  );
  assert.equal(boxes.length, 2);
});

test("RFC 4180 ragged CSV, column picker, JSONL, and OWASP formula-safe exports work cleanly", () => {
  const raggedCsv = [
    "doc_id,locale,topic,passage,owner",
    'KB-1,de,auth,"Line one,\n""quoted"" text"',
    'KB-2,ja,db,"コネクションプールの設定",dba',
  ].join("\n");

  const rows = parseRfc4180Csv(raggedCsv);
  assert.equal(rows.length, 3);
  assert.deepEqual(normalizeCsvRow(rows[1], 5), [
    "KB-1",
    "de",
    "auth",
    'Line one,\n"quoted" text',
    "",
  ]);

  const table = inspectCsvTable(raggedCsv);
  assert.equal(table.suggestedTextIdx, 3);
  const extracted = extractPassagesFromCsvTable(table, 3);
  assert.equal(extracted.length, 2);
  assert.equal(extracted[0].id, "KB-1");
  assert.equal(extracted[0].lang, "de");
  assert.equal(extracted[1].text, "コネクションプールの設定");

  const topicCol = extractPassagesFromCsvTable(table, 2);
  assert.equal(topicCol[0].text, "auth");

  const jsonlItems = parseUploadedPassages(
    "batch.jsonl",
    '{"id":"J1","lang":"fr","text":"Renouvelez le certificat"}\n{"id":"J2","text":"Second line"}\n',
  );
  assert.equal(jsonlItems.length, 2);
  assert.equal(jsonlItems[0].lang, "fr");

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("+1+2"), "'+1+2");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@SUM(A1)"), "'@SUM(A1)");
  assert.equal(escapeCsvCell("  \t=1"), "'  \t=1");

  const outCsv = formatExportCsv([{ text: "=HYPERLINK()", score: 0.9 }], ["text", "score"]);
  assert.match(outCsv, /'=HYPERLINK\(\)/);

  const outJson = JSON.parse(formatExportJson({ route: "overview" }));
  assert.equal(outJson.upstreamModel, "Snowflake/snowflake-arctic-embed-l-v2.0");
  assert.equal(outJson.pooling, "cls");
  assert.equal(outJson.dim, 1024);
  assert.equal(outJson.mrlDim, 256);

  const outMd = formatExportMarkdown("Title", ["Meta 1"], ["col1", "col2"], [{
    col1: "a|b",
    col2: "ok",
  }]);
  assert.match(outMd, /a\\\|b/);
});

test("curated presets across all 5 routes are non-empty and well-formed", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 3);
  assert.ok(BASICS_PRESETS.length >= 3);
  assert.ok(PRACTICAL_PRESETS.length >= 3);
  assert.equal(WILD_PROBES.length, 6);
  assert.ok(MULTIMODEL_PRESETS.length >= 3);
  for (const p of OVERVIEW_PRESETS) {
    assert.ok(p.query.length > 0 && p.candidates.length >= 5);
  }
  for (const p of MULTIMODEL_PRESETS) {
    assert.ok(p.candidates.some((c) => c.relevant === true));
    assert.ok(p.candidates.some((c) => c.relevant === false));
  }
});

test("ArcticLV2Engine and ArcticMV2Stage2Client enforce FIFO, coalesced load, Retry teardown, and isDisposed", async () => {
  const createFakeWorker = () => {
    const listeners = new Map();
    return {
      posted: [],
      terminated: false,
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      postMessage(msg) {
        this.posted.push(msg);
      },
      terminate() {
        this.terminated = true;
      },
      emit(type, payload) {
        for (const fn of listeners.get(type) || []) fn(payload);
      },
    };
  };

  const lSpawned = [];
  const engine = new ArcticLV2Engine({
    workerFactory: () => {
      const w = createFakeWorker();
      lSpawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(lSpawned.length, 1);
  assert.equal(lSpawned[0].posted.filter((m) => m.type === "load").length, 1);

  lSpawned[0].emit("error", { message: "Fetch failed" });
  await assert.rejects(l1, /Fetch failed/);
  await assert.rejects(l2, /Fetch failed/);
  assert.equal(lSpawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(lSpawned.length, 2);
  lSpawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 586.81,
      pooling: "cls",
      dim: 1024,
      maxContextTokens: 8192,
    },
  });
  const info = await retry;
  assert.equal(info.dim, 1024);
  assert.equal(info.pooling, "cls");

  lSpawned[0].emit("error", { message: "stale worker error" });
  assert.equal(engine.ready, true);

  const e1 = engine.embed(["First sentence"]);
  const e2 = engine.embed(["Second sentence"]);
  const sentEmbeds = lSpawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sentEmbeds.length, 1);

  lSpawned[1].emit("message", {
    data: {
      type: "result",
      id: sentEmbeds[0].id,
      texts: ["First sentence"],
      embeddings: [[1, 0]],
      postNorms: [1],
      nanCount: 0,
      ms: 35,
    },
  });
  const r1 = await e1;
  assert.equal(r1.ms, 35);

  const e3 = engine.embed(["Third sentence"]);
  engine.dispose("User released model");
  await assert.rejects(e2, (err) => err?.isDisposed === true);
  await assert.rejects(e3, (err) => err?.isDisposed === true);
  assert.equal(lSpawned[1].terminated, true);

  // Stage 2 Arctic-Embed-M v2.0 sibling protocol (type: "run")
  const mSpawned = [];
  const stage2 = new ArcticMV2Stage2Client({
    workerFactory: () => {
      const w = createFakeWorker();
      mSpawned.push(w);
      return w;
    },
  });
  const ml = stage2.load();
  mSpawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await ml;
  const c1 = stage2.embed(["query: Hello", "World"]);
  const c2 = stage2.embed(["query: Two", "Doc"]);
  assert.equal(mSpawned[0].posted.filter((m) => m.type === "run").length, 1);
  stage2.dispose("Released");
  await assert.rejects(c1, (err) => err?.isDisposed === true);
  await assert.rejects(c2, (err) => err?.isDisposed === true);
  assert.equal(mSpawned[0].terminated, true);
});

test("all 5 routes, worker, client, design tokens, vm.Script show-code, NON_LITERAL_STAGE_PATTERNS, and schemas pass", () => {
  const walkFiles = (d) => {
    const out = [];
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, ent.name);
      if (ent.isDirectory()) out.push(...walkFiles(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walkFiles(MODEL_DIR);

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const pinRe =
    /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^\s"'<>`]*)/g;
  const extractedStages = new Set();

  for (const f of allFiles) {
    const rel = path.relative(ROOT, f);
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(
      src,
      /var\(--(?:ok|err)\b/,
      `${rel} must use --good/--bad, never --ok/--err`,
    );
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Invalid runtime pin "${m[0]}" in ${rel}`);
    }
    if (/\.(js|mjs|html)$/.test(f)) {
      const scan = blankStringsAndComments(f.endsWith(".html") ? blankNonScript(src) : src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const hit = re.exec(scan);
        assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${rel}`);
      }
      for (const re of STAGE_PATTERNS) {
        re.lastIndex = 0;
        let m;
        while ((m = re.exec(src))) extractedStages.add(m[1]);
      }
    }
  }

  assert.deepEqual(
    [...extractedStages].sort(),
    ["Snowflake/snowflake-arctic-embed-l-v2.0", "Snowflake/snowflake-arctic-embed-m-v2.0"],
  );

  for (const f of ["arctic-l-client.js", "arctic-l-core.mjs", "arctic-l.css"]) {
    assert.doesNotMatch(
      fs.readFileSync(path.join(MODEL_DIR, f), "utf8"),
      /#[0-9a-fA-F]{3,8}\b/,
      `${f} must not contain raw hex color literals`,
    );
  }
  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "arctic-l.css"), "utf8");
  assert.match(cssSrc, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);

  const wSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(wSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.ok(wSrc.includes('"Snowflake/snowflake-arctic-embed-l-v2.0"'));
  assert.match(wSrc, /pooling:\s*effectivePooling/);
  assert.match(wSrc, /normalize:\s*true/);
  assert.match(wSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(wSrc, /const reqDispose = disposeEpoch/);
  assert.match(wSrc, /disposeEpoch\s*\+=\s*1;\s*loadEpoch\s*\+=\s*1;/);
  assert.match(wSrc, /cancelledByEpoch/);
  assert.match(wSrc, /isDisposed = true/);
  assert.match(wSrc, /dispose\?\.\(\)/);
  const disposeBody = wSrc.match(/async function disposeLoaded\(\)\s*\{[\s\S]*?\n\}/)?.[0] || "";
  assert.doesNotMatch(disposeBody, /disposeEpoch\s*\+=/);

  const workerLines = wSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "arctic-l-core.mjs"), "utf8").split("\n");
  const clientLines = fs.readFileSync(path.join(MODEL_DIR, "arctic-l-client.js"), "utf8").split(
    "\n",
  );
  const siblingLines = fs.readFileSync(
    path.join(ROOT, "models/arctic-embed-v2/worker.js"),
    "utf8",
  ).split("\n");

  const routes = [
    {
      rel: "models/snowflake-arctic-embed-l-v2-0/index.html",
      canonical: "https://webai.show/models/snowflake-arctic-embed-l-v2-0/",
    },
    {
      rel: "models/snowflake-arctic-embed-l-v2-0/basics/index.html",
      canonical: "https://webai.show/models/snowflake-arctic-embed-l-v2-0/basics/",
    },
    {
      rel: "models/snowflake-arctic-embed-l-v2-0/practical/index.html",
      canonical: "https://webai.show/models/snowflake-arctic-embed-l-v2-0/practical/",
    },
    {
      rel: "models/snowflake-arctic-embed-l-v2-0/wild/index.html",
      canonical: "https://webai.show/models/snowflake-arctic-embed-l-v2-0/wild/",
    },
    {
      rel: "models/snowflake-arctic-embed-l-v2-0/multi-model/index.html",
      canonical: "https://webai.show/models/snowflake-arctic-embed-l-v2-0/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    const dir = path.dirname(path.join(ROOT, rel));
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main id="content" tabindex="-1">/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /class="crumbs"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"Snowflake\/snowflake-arctic-embed-l-v2\.0"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /arctic-l\.css/);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /hasInputError\s*=\s*false/);
    assert.match(html, /function clearInputError\(/);
    assert.match(html, /pagehide/);

    const panels = [
      ...html.matchAll(
        /<details[\s\S]*?class="show-code"[\s\S]*?data-src="([^"]+)"[\s\S]*?data-lines="(\d+)-(\d+)"[\s\S]*?>\s*<summary>/g,
      ),
    ];
    assert.ok(panels.length >= 2, `${rel} must expose >=2 Show-the-code panels`);
    for (const m of panels) {
      const target = path.resolve(dir, m[1]);
      const lines = target.endsWith("arctic-embed-v2/worker.js")
        ? siblingLines
        : target.endsWith("worker.js")
        ? workerLines
        : target.endsWith("arctic-l-client.js")
        ? clientLines
        : coreLines;
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?(?:function|class)\s+\w+/,
        `${rel} ${m[1]}:${start} must open a function or class`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${m[1]}:${end} must close with '}'`);
      const snippet = lines.slice(start - 1, end).join("\n").replace(/^export\s+/, "");
      new vm.Script(snippet);
    }
  }

  // Multi-model guards
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = multiHtml.indexOf("<div data-model-pack></div>");
  const loadersPos = multiHtml.indexOf('class="stage-cards"');
  assert.ok(
    packPos > 0 && loadersPos > packPos,
    "<div data-model-pack></div> must mount above .stage-cards",
  );
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.equal([...multiHtml.matchAll(/group:\s*false/g)].length, 2);
  assert.match(multiHtml, /id:\s*"stage1-arctic-l"/);
  assert.match(multiHtml, /id:\s*"stage2-arctic-m"/);
  assert.match(multiHtml, /createModelPack\(/);
  assert.match(multiHtml, /modelId:\s*"Snowflake\/snowflake-arctic-embed-m-v2\.0"/);
  assert.match(multiHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /loader2\?\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /loader1\?\.getSnapshot\?\.\(\)/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  assert.equal(conf.identity.hfId, "Snowflake/snowflake-arctic-embed-l-v2.0");
  assert.equal(conf.identity.task, "sentence-similarity");
  assert.equal(conf.identity.backend, "wasm");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  assert.ok(fs.existsSync(qPath), "_questions.json must exist");
  const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
  assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
});
