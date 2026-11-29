// Unit, IR metrics (MRR@5, nDCG@5, Top-1 Recall), cosine vs raw-dot ranking, 2D PCA,
// 768-d storage footprint, RFC 4180 CSV, OWASP formula-safe CSV/JSON/Markdown exports,
// Stage 1 -> Stage 2 rank-shift waterfall, lifecycle/FIFO worker clients,
// NON_LITERAL_STAGE_PATTERNS, design-token, Show-the-code, and conformance/critique schema
// tests for models/msmarco-distilbert-base-v4/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateBenchmarkMetrics,
  ARCHITECTURE,
  BASICS_PRESETS,
  CLS_TOKEN_ID,
  COMBINED_WEIGHTS_MB,
  computeQueryMetrics,
  computeRankShifts,
  computeSeparationMargin,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  DO_LOWER_CASE,
  dotProduct,
  EMBEDDING_DIM,
  escapeCsvCell,
  estimateVectorStorage,
  fitPca2D,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  HF_PIPELINE_TAG,
  kendallTauBetweenRankings,
  l2Norm,
  l2Normalize,
  lexicalOverlap,
  LICENSE,
  LICENSE_SPDX,
  MAX_POSITION_EMBEDDINGS,
  MODEL_TYPE,
  MULTIMODEL_PRESETS,
  NORMALIZE,
  ONNX_FILE,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  PARAM_COUNT_M,
  parseRfc4180Csv,
  parseUploadedCorpus,
  POOLING,
  PRACTICAL_BENCHMARK_PRESETS,
  projectPca2D,
  rankPassages,
  SEP_TOKEN_ID,
  spearmanBetweenRankings,
  STAGE2_DTYPE,
  STAGE2_ONNX_BYTES,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  summarizeVector,
  TASK,
  TOKENIZER_CLASS,
  UNK_TOKEN_ID,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WASM_TOTAL_BYTES,
  WILD_PROBES,
} from "../models/msmarco-distilbert-base-v4/msmarco-core.mjs";
import {
  computeLabelBoxes,
  CrossEncoderStage2Client,
  MsmarcoEngine,
} from "../models/msmarco-distilbert-base-v4/msmarco.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/msmarco-distilbert-base-v4");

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

test("grounded metadata constants match HF msmarco-distilbert-base-v4 and Stage 2 MiniLM-L12", () => {
  assert.equal(UPSTREAM_MODEL, "sentence-transformers/msmarco-distilbert-base-v4");
  assert.equal(ONNX_REPO, "Xenova/msmarco-distilbert-base-v4");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(WASM_BYTES, 66_946_080);
  assert.equal(WASM_TOTAL_BYTES, 67_658_717);
  assert.equal(WASM_SIZE_MB, 67.66);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(TASK, "feature-extraction");
  assert.equal(HF_PIPELINE_TAG, "sentence-similarity");
  assert.equal(LICENSE, "apache-2.0");
  assert.equal(LICENSE_SPDX, "Apache-2.0");
  assert.equal(MODEL_TYPE, "distilbert");
  assert.equal(TOKENIZER_CLASS, "DistilBertTokenizer");
  assert.equal(PARAM_COUNT_M, 66.4);
  assert.equal(EMBEDDING_DIM, 768);
  assert.equal(VOCAB_SIZE, 30522);
  assert.equal(MAX_POSITION_EMBEDDINGS, 512);
  assert.equal(POOLING, "mean");
  assert.equal(NORMALIZE, true);
  assert.equal(DO_LOWER_CASE, true);
  assert.equal(CLS_TOKEN_ID, 101);
  assert.equal(SEP_TOKEN_ID, 102);
  assert.equal(UNK_TOKEN_ID, 100);
  assert.match(ARCHITECTURE, /DistilBertModel.*6 layers.*12 heads.*768 hidden/);

  assert.equal(STAGE2_REPO, "Xenova/ms-marco-MiniLM-L-12-v2");
  assert.equal(STAGE2_ONNX_BYTES, 34_201_341);
  assert.equal(STAGE2_SIZE_MB, 34.20);
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(COMBINED_WEIGHTS_MB, 101.86);
});

test("vector math, cosine vs raw dot ranking, MRR@5/nDCG@5, rank shifts, and 2D PCA are exact", () => {
  assert.ok(Math.abs(l2Norm([3, 4]) - 5) < 1e-12);
  const { vector, norm } = l2Normalize([3, 4]);
  assert.ok(Math.abs(norm - 5) < 1e-12);
  assert.ok(Math.abs(vector[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(vector[1] - 0.8) < 1e-6);
  assert.equal(l2Normalize([0, 0, 0]).norm, 0);
  assert.equal(countNonFinite([0.1, NaN, Infinity, -Infinity, 0.2]), 3);
  assert.equal(cosineSimilarity([0, 0], [1, 0]), 0);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  assert.equal(dotProduct([2, 3], [4, 5]), 23);

  const qVec = [1, 0, 0];
  const pVecs = [
    [0.9, 0.2, 0], // cos = 0.976, dot = 0.9
    [0.5, 0, 0], // cos = 1.0, dot = 0.5 (short/low-norm vector)
    [0, 1, 0], // cos = 0, dot = 0
  ];
  const items = [
    { id: "P1", relevant: false, text: "Distractor high norm" },
    { id: "P2", relevant: true, text: "Relevant short" },
    { id: "P3", relevant: false, text: "Orthogonal" },
  ];
  const byCos = rankPassages(qVec, pVecs, items, { metric: "cosine" });
  assert.equal(byCos[0].item.id, "P2");
  const byDot = rankPassages(qVec, pVecs, items, { metric: "dot" });
  assert.equal(byDot[0].item.id, "P1");

  const qm = computeQueryMetrics(byCos, 5);
  assert.equal(qm.top1Hit, true);
  assert.equal(qm.bestRelevantRank, 1);
  assert.equal(qm.mrrAtK, 1);
  assert.equal(qm.ndcgAtK, 1);

  const qmMiss = computeQueryMetrics(byDot, 5);
  assert.equal(qmMiss.top1Hit, false);
  assert.equal(qmMiss.bestRelevantRank, 2);
  assert.equal(qmMiss.mrrAtK, 0.5);

  const agg = aggregateBenchmarkMetrics([
    { ranked: byCos, ms: 20, nanCount: 0 },
    { ranked: byDot, ms: 40, nanCount: 0 },
  ]);
  assert.equal(agg.queries, 2);
  assert.equal(agg.mrrAt5, 0.75);
  assert.equal(agg.top1Recall, 0.5);
  assert.equal(agg.meanMs, 30);

  assert.ok(computeSeparationMargin(byCos).margin > 0.4);
  assert.equal(kendallTauBetweenRankings([0, 1, 2], [0, 1, 2]), 1);
  assert.equal(spearmanBetweenRankings([0, 1, 2], [2, 1, 0]), -1);

  const shifts = computeRankShifts(
    [
      { item: { id: "D1", text: "Trap", relevant: false }, score: 0.72 },
      { item: { id: "D2", text: "Gold", relevant: true }, score: 0.65 },
    ],
    [
      { idx: 0, logit: -2.4, prob: 0.08 },
      { idx: 1, logit: 4.1, prob: 0.98 },
    ],
  );
  assert.equal(shifts.top1Changed, true);
  assert.equal(shifts.s2Top.id, "D2");
  assert.equal(shifts.rows[1].shift, 1);
  assert.equal(shifts.spearman, -1);

  assert.equal(lexicalOverlap("car black ice", "tires regain traction on frozen pavement"), 0);
  assert.equal(lexicalOverlap("car black ice", "black ice hockey"), 2 / 3);

  const pca = fitPca2D([qVec, ...pVecs]);
  const pts = projectPca2D([qVec, ...pVecs], pca);
  assert.equal(pts.length, 4);
  assert.ok(Number.isFinite(pts[0].x) && Number.isFinite(pts[0].y));

  const sumVec = summarizeVector(
    new Array(768).fill(0).map((_, i) => (i % 2 === 0 ? 0.036 : -0.036)),
  );
  assert.equal(sumVec.dim, 768);
  assert.equal(sumVec.histogram.length, 16);

  const st = estimateVectorStorage(1000, 768);
  assert.equal(st.fp32Bytes, 3_072_000);
  assert.equal(st.fp16Bytes, 1_536_000);
  assert.equal(st.int8Bytes, 768_000);
  assert.equal(st.binaryBytes, 96_000);

  const mat = cosineMatrix([qVec, ...pVecs]);
  assert.equal(mat.length, 4);
  assert.ok(Math.abs(mat[0][0] - 1) < 1e-12);

  const boxes = computeLabelBoxes(
    [
      { px: 100, py: 100, w: 48, h: 15 },
      { px: 102, py: 102, w: 48, h: 15 },
      { px: 104, py: 104, w: 48, h: 15 },
    ],
    420,
    268,
  );
  assert.equal(boxes.length, 3);
});

test("RFC 4180 ragged CSV, multi-format corpus uploads, and OWASP formula-safe exports", () => {
  const benchCsv =
    'query,passage,relevant\n"how fast is light","299,792 km/s in\n""vacuum""",true\n"how fast is light","sound travels slower",false\n"ragged row"\n';
  const rows = parseRfc4180Csv(benchCsv);
  assert.equal(rows.length, 4);
  assert.equal(rows[1][1], '299,792 km/s in\n"vacuum"');

  const parsedBench = parseUploadedCorpus("eval.csv", benchCsv);
  assert.equal(parsedBench.mode, "benchmark");
  assert.equal(parsedBench.queries.length, 1);
  assert.equal(parsedBench.queries[0].candidates[0].relevant, true);

  const parsedJsonBench = parseUploadedCorpus(
    "eval.json",
    JSON.stringify([{
      id: "Q1",
      query: "what is http 429",
      candidates: [
        { id: "P1", text: "Rate limit exceeded", relevant: true },
        { id: "P2", text: "Server error", relevant: false },
      ],
    }]),
  );
  assert.equal(parsedJsonBench.mode, "benchmark");
  assert.equal(parsedJsonBench.queries[0].candidates.length, 2);

  const parsedMd = parseUploadedCorpus("docs.md", "# Title\nFirst passage\n\nSecond passage\n");
  assert.equal(parsedMd.mode, "passages");
  assert.equal(parsedMd.passages.length, 2);

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("+1+2"), "'+1+2");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@SUM(A1)"), "'@SUM(A1)");

  const outCsv = formatExportCsv([{ text: "=HYPERLINK()", score: 0.9 }], ["text", "score"]);
  assert.match(outCsv, /'=HYPERLINK\(\)/);

  const outJson = JSON.parse(formatExportJson({ route: "overview" }));
  assert.equal(outJson.upstreamModel, "sentence-transformers/msmarco-distilbert-base-v4");
  assert.equal(outJson.onnxRepo, "Xenova/msmarco-distilbert-base-v4");

  const outMd = formatExportMarkdown("Title", ["Meta 1"], ["col1", "col2"], [{
    col1: "a|b",
    col2: "ok",
  }]);
  assert.match(outMd, /a\\\|b/);
});

test("curated presets across all 5 routes are non-empty and well-formed", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 4);
  assert.ok(BASICS_PRESETS.length >= 3);
  assert.ok(PRACTICAL_BENCHMARK_PRESETS.length >= 2);
  assert.equal(WILD_PROBES.length, 6);
  assert.ok(MULTIMODEL_PRESETS.length >= 4);
  for (const p of OVERVIEW_PRESETS) {
    assert.ok(p.query.length > 0 && p.passages.length >= 5);
    assert.ok(p.passages.some((x) => x.relevant));
  }
  for (const p of MULTIMODEL_PRESETS) {
    assert.ok(p.documents.some((d) => d.relevant));
    assert.ok(p.documents.some((d) => !d.relevant));
  }
});

test("MsmarcoEngine and CrossEncoderStage2Client enforce FIFO, coalesced load, Retry teardown, and isDisposed", async () => {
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

  const pSpawned = [];
  const engine = new MsmarcoEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      pSpawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(pSpawned.length, 1);
  assert.equal(pSpawned[0].posted.filter((m) => m.type === "load").length, 1);

  pSpawned[0].emit("error", { message: "Fetch failed" });
  await assert.rejects(l1, /Fetch failed/);
  await assert.rejects(l2, /Fetch failed/);
  assert.equal(pSpawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(pSpawned.length, 2);
  pSpawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 67.66,
      pooling: "mean",
      normalize: true,
      dim: 768,
      maxPositionEmbeddings: 512,
      modelType: "distilbert",
      tokenizerClass: "DistilBertTokenizer",
    },
  });
  const info = await retry;
  assert.equal(info.dim, 768);
  assert.equal(info.maxPositionEmbeddings, 512);

  // Stale message/error from dead worker[0] must be ignored.
  pSpawned[0].emit("error", { message: "stale worker error" });
  assert.equal(engine.ready, true);

  const e1 = engine.embed(["Query text"]);
  const e2 = engine.embed(["Passage text"]);
  const sentEmbeds = pSpawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sentEmbeds.length, 1);

  pSpawned[1].emit("message", {
    data: {
      type: "result",
      id: sentEmbeds[0].id,
      texts: ["Query text"],
      embeddings: [[1, 0]],
      postNorms: [1],
      nanCount: 0,
      ms: 19,
    },
  });
  const r1 = await e1;
  assert.equal(r1.ms, 19);

  const e3 = engine.embed(["Third text"]);
  engine.dispose("User released model");
  await assert.rejects(e2, (err) => err?.isDisposed === true);
  await assert.rejects(e3, (err) => err?.isDisposed === true);
  assert.equal(pSpawned[1].terminated, true);

  // Stage 2 Cross-Encoder worker client
  const s2Spawned = [];
  const reranker = new CrossEncoderStage2Client({
    workerFactory: () => {
      const w = createFakeWorker();
      s2Spawned.push(w);
      return w;
    },
  });
  const rl = reranker.load();
  s2Spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 34.20 },
  });
  await rl;
  const rr1 = reranker.rerank("Query", ["Passage A", "Passage B"]);
  const rr2 = reranker.rerank("Query 2", ["Passage C", "Passage D"]);
  assert.equal(s2Spawned[0].posted.filter((m) => m.type === "run").length, 1);
  reranker.dispose("Released");
  await assert.rejects(rr1, (err) => err?.isDisposed === true);
  await assert.rejects(rr2, (err) => err?.isDisposed === true);
  assert.equal(s2Spawned[0].terminated, true);
});

test("all 5 routes, worker, client, design tokens, Show-the-code, NON_LITERAL_STAGE_PATTERNS, and schemas pass static gates", () => {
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

  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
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
    ["Xenova/ms-marco-MiniLM-L-12-v2", "Xenova/msmarco-distilbert-base-v4"],
  );

  for (const f of ["msmarco.js", "msmarco-core.mjs", "msmarco.css"]) {
    assert.doesNotMatch(
      fs.readFileSync(path.join(MODEL_DIR, f), "utf8"),
      /#[0-9a-fA-F]{3,8}\b/,
      `${f} must not contain raw hex color literals`,
    );
  }

  const wSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(wSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.ok(wSrc.includes('"Xenova/msmarco-distilbert-base-v4"'));
  assert.match(wSrc, /pooling:\s*effectivePooling/);
  assert.match(wSrc, /normalize:\s*effectiveNorm/);
  assert.match(wSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(wSrc, /const reqDispose = disposeEpoch/);
  assert.match(wSrc, /cancelledByEpoch/);
  assert.match(wSrc, /dispose\?\.\(\)/);
  const disposeBody = wSrc.match(/async function disposeLoaded\(\)\s*\{[\s\S]*?\n\}/)?.[0] || "";
  assert.doesNotMatch(disposeBody, /disposeEpoch\s*\+=/);

  const workerLines = wSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "msmarco-core.mjs"), "utf8").split("\n");
  const clientLines = fs.readFileSync(path.join(MODEL_DIR, "msmarco.js"), "utf8").split("\n");
  const s2WorkerLines = fs.readFileSync(
    path.join(ROOT, "models/ms-marco-minilm-l12/worker.js"),
    "utf8",
  )
    .split("\n");

  const routes = [
    {
      rel: "models/msmarco-distilbert-base-v4/index.html",
      canonical: "https://webai.show/models/msmarco-distilbert-base-v4/",
    },
    {
      rel: "models/msmarco-distilbert-base-v4/basics/index.html",
      canonical: "https://webai.show/models/msmarco-distilbert-base-v4/basics/",
    },
    {
      rel: "models/msmarco-distilbert-base-v4/practical/index.html",
      canonical: "https://webai.show/models/msmarco-distilbert-base-v4/practical/",
    },
    {
      rel: "models/msmarco-distilbert-base-v4/wild/index.html",
      canonical: "https://webai.show/models/msmarco-distilbert-base-v4/wild/",
    },
    {
      rel: "models/msmarco-distilbert-base-v4/multi-model/index.html",
      canonical: "https://webai.show/models/msmarco-distilbert-base-v4/multi-model/",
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
    assert.match(html, /modelId:\s*"Xenova\/msmarco-distilbert-base-v4"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /msmarco\.css/);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /hasInputError\s*=\s*false/);
    assert.match(
      html,
      /addEventListener\("input",\s*(?:(?:\(\)\s*=>\s*\{?[\s\S]*?)?clearInputError|onInputEdit)/,
    );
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
      const lines = target.endsWith("ms-marco-minilm-l12/worker.js")
        ? s2WorkerLines
        : target.endsWith("worker.js")
        ? workerLines
        : target.endsWith("msmarco.js")
        ? clientLines
        : coreLines;
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?(?:function|class)\s+\w+/,
        `${rel} ${m[1]}:${start} must open a function or class`,
      );
      assert.equal(
        lines[end - 1],
        "}",
        `${rel} ${m[1]}:${end} must close at column-0 '}'`,
      );
      const snippet = blankStringsAndComments(lines.slice(start - 1, end).join("\n"));
      let depth = 0;
      for (const ch of snippet) {
        if (ch === "{") depth += 1;
        else if (ch === "}") depth -= 1;
      }
      assert.equal(depth, 0, `${rel} ${m[1]}:${start}-${end} must have balanced braces`);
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
  assert.match(multiHtml, /createModelPack\(/);
  assert.match(multiHtml, /modelId:\s*"Xenova\/ms-marco-MiniLM-L-12-v2"/);
  assert.match(multiHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /loader2\?\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /loader1\?\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /s2Snap\.operation === "clearing"/);
  assert.match(multiHtml, /s1Snap\.operation === "clearing"/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  assert.equal(conf.identity.hfId, "sentence-transformers/msmarco-distilbert-base-v4");
  assert.equal(conf.identity.task, "sentence-similarity");
  assert.equal(conf.identity.backend, "wasm");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
    for (const fg of q.followUpGoals || []) {
      assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind));
    }
  }
});
