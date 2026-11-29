// Unit, geometry (cosine / Euclidean L2 / geodesic angle / complex-pair phase), 2D PCA,
// storage footprint, RFC 4180 CSV, OWASP formula-safe CSV/JSON/Markdown exports,
// Stage 1 UAE-Large-V1 -> Stage 2 MS MARCO Cross-Encoder evaluation, lifecycle/FIFO worker
// clients, NON_LITERAL_STAGE_PATTERNS, design-token, Show-the-code, and conformance/critique
// schema tests for models/uae-large-v1/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  angularDistanceDeg,
  ARCHITECTURE,
  BASICS_PRESETS,
  CLS_TOKEN_ID,
  combineBiEncoderAndCrossEncoder,
  COMBINED_FIRST_VISIT_MB,
  COMBINED_WEIGHTS_MB,
  complexAngleMetrics,
  computeRetrievalStats,
  computeSeparationMargin,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  DO_LOWER_CASE,
  EMBEDDING_DIM,
  escapeCsvCell,
  estimateVectorStorage,
  euclideanDistance,
  fitPca2D,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  formatRetrievalQuery,
  HF_PIPELINE_TAG,
  INTERMEDIATE_SIZE,
  kendallTauBetweenRankings,
  l2Norm,
  l2Normalize,
  LICENSE,
  LICENSE_SPDX,
  MAX_POSITION_EMBEDDINGS,
  MULTIMODEL_PRESETS,
  NUM_HEADS,
  NUM_LAYERS,
  ONNX_FILE,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  parseRfc4180Csv,
  parseUploadedPassages,
  POOLING,
  PRACTICAL_PRESETS,
  projectPca2D,
  rankByReference,
  RETRIEVAL_QUERY_PREFIX,
  SENTENCE_TRANSFORMER_MAX_SEQ,
  SEP_TOKEN_ID,
  spearmanBetweenRankings,
  STAGE2_DTYPE,
  STAGE2_FIRST_VISIT_MB,
  STAGE2_ONNX_BYTES,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  summarizeVector,
  TASK,
  UNK_TOKEN_ID,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WASM_TOTAL_BYTES,
  WILD_PROBES,
} from "../models/uae-large-v1/uae-core.mjs";
import {
  computeLabelBoxes,
  MarcoStage2Client,
  UaeLargeEngine,
} from "../models/uae-large-v1/uae-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/uae-large-v1");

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

test("grounded metadata constants match HF WhereIsAI/UAE-Large-V1 and Stage 2 MS MARCO L12", () => {
  assert.equal(UPSTREAM_MODEL, "WhereIsAI/UAE-Large-V1");
  assert.equal(ONNX_REPO, "Xenova/UAE-Large-V1");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(WASM_BYTES, 336_983_164);
  assert.equal(WASM_TOTAL_BYTES, 337_697_217);
  assert.equal(WASM_SIZE_MB, 337.70);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(TASK, "feature-extraction");
  assert.equal(HF_PIPELINE_TAG, "feature-extraction");
  assert.equal(LICENSE, "mit");
  assert.equal(LICENSE_SPDX, "MIT");
  assert.equal(NUM_LAYERS, 24);
  assert.equal(NUM_HEADS, 16);
  assert.equal(EMBEDDING_DIM, 1024);
  assert.equal(INTERMEDIATE_SIZE, 4096);
  assert.equal(VOCAB_SIZE, 30522);
  assert.equal(MAX_POSITION_EMBEDDINGS, 512);
  assert.equal(SENTENCE_TRANSFORMER_MAX_SEQ, 512);
  assert.equal(POOLING, "cls");
  assert.equal(DO_LOWER_CASE, true);
  assert.equal(CLS_TOKEN_ID, 101);
  assert.equal(SEP_TOKEN_ID, 102);
  assert.equal(UNK_TOKEN_ID, 100);
  assert.equal(
    RETRIEVAL_QUERY_PREFIX,
    "Represent this sentence for searching relevant passages: ",
  );
  assert.equal(
    formatRetrievalQuery("test query", true),
    "Represent this sentence for searching relevant passages: test query",
  );
  assert.equal(formatRetrievalQuery("test query", false), "test query");
  assert.match(ARCHITECTURE, /24 layers.*16 heads.*1024 hidden/);

  assert.equal(STAGE2_REPO, "Xenova/ms-marco-MiniLM-L-12-v2");
  assert.equal(STAGE2_ONNX_BYTES, 34_201_341);
  assert.equal(STAGE2_SIZE_MB, 34.20);
  assert.equal(STAGE2_FIRST_VISIT_MB, 34.92);
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(COMBINED_WEIGHTS_MB, 371.18);
  assert.equal(COMBINED_FIRST_VISIT_MB, 372.62);
});

test("vector, Euclidean, angular, complex-phase, retrieval stats, and 2D PCA math are exact", () => {
  assert.ok(Math.abs(l2Norm([3, 4]) - 5) < 1e-12);
  const { vector, norm } = l2Normalize([3, 4]);
  assert.ok(Math.abs(norm - 5) < 1e-12);
  assert.ok(Math.abs(vector[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(vector[1] - 0.8) < 1e-6);
  assert.equal(l2Normalize([0, 0, 0]).norm, 0);
  assert.equal(countNonFinite([0.1, NaN, Infinity, -Infinity, 0.2]), 3);
  assert.equal(cosineSimilarity([0, 0], [1, 0]), 0);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  assert.ok(Math.abs(euclideanDistance([1, 0], [0, 1]) - Math.SQRT2) < 1e-12);
  assert.ok(Math.abs(angularDistanceDeg(0) - 90) < 1e-12);
  assert.ok(Math.abs(angularDistanceDeg(1) - 0) < 1e-12);

  const cplxSame = complexAngleMetrics([1, 0, 0, 1], [1, 0, 0, 1]);
  assert.ok(Math.abs(cplxSame.meanPhaseDeltaDeg) < 1e-9);
  assert.ok(Math.abs(cplxSame.complexCoherence - 1) < 1e-9);

  const vecs = [
    [1, 0, 0, 0],
    [0.98, 0.2, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0.96, 0.28],
  ];
  const ranked = rankByReference(vecs[0], vecs.slice(1), [
    { id: "P1", relevant: true },
    { id: "D1", relevant: false },
    { id: "D2", relevant: false },
  ]);
  assert.equal(ranked[0].item.id, "P1");
  const stats = computeRetrievalStats(ranked, 3);
  assert.equal(stats.top1Hit, true);
  assert.equal(stats.rr, 1);
  assert.ok(Math.abs(stats.ndcgAtK - 1) < 1e-12);
  assert.ok(computeSeparationMargin(ranked).margin > 0.7);

  assert.equal(kendallTauBetweenRankings([0, 1, 2], [0, 1, 2]), 1);
  assert.equal(spearmanBetweenRankings([0, 1, 2], [2, 1, 0]), -1);

  const pca = fitPca2D(vecs);
  const pts = projectPca2D(vecs, pca);
  assert.equal(pts.length, 4);
  assert.ok(Number.isFinite(pts[0].x) && Number.isFinite(pts[0].y));

  const sumVec = summarizeVector(
    new Array(1024).fill(0).map((_, i) => (i % 2 === 0 ? 0.03 : -0.03)),
  );
  assert.equal(sumVec.dim, 1024);
  assert.equal(sumVec.histogram.length, 16);

  const st = estimateVectorStorage(1000, 1024);
  assert.equal(st.fp32Bytes, 4_096_000);
  assert.equal(st.fp16Bytes, 2_048_000);
  assert.equal(st.int8Bytes, 1_024_000);
  assert.equal(st.binaryBytes, 128_000);

  const mat = cosineMatrix(vecs);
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

test("Stage 1 UAE-Large-V1 -> Stage 2 MS MARCO L12 Cross-Encoder rank shift evaluation works", () => {
  const s1Shortlist = [
    {
      idx: 1,
      rank: 1,
      score: 0.72,
      item: { id: "C2", role: "Keyword trap", relevant: false, text: "Trap" },
    },
    {
      idx: 0,
      rank: 2,
      score: 0.61,
      item: { id: "C1", role: "True answer", relevant: true, text: "True" },
    },
    {
      idx: 2,
      rank: 3,
      score: 0.41,
      item: { id: "C3", role: "Distractor", relevant: false, text: "Dist" },
    },
  ];
  const s2Results = [
    { idx: 0, logit: -2.4, prob: 0.083, lexical: 0.8, keptTokens: 20, droppedTokens: 0 },
    { idx: 1, logit: 4.1, prob: 0.984, lexical: 0.2, keptTokens: 22, droppedTokens: 0 },
    { idx: 2, logit: -5.2, prob: 0.005, lexical: 0.1, keptTokens: 18, droppedTokens: 0 },
  ];

  const cmp = combineBiEncoderAndCrossEncoder(s1Shortlist, s2Results, { s1Ms: 50, s2Ms: 100 });
  assert.equal(cmp.rows[0].id, "C1");
  assert.equal(cmp.rows[0].s2Rank, 1);
  assert.equal(cmp.rows[0].rankShift, 1);
  assert.equal(cmp.s1Mrr5, 0.5);
  assert.equal(cmp.s2Mrr5, 1);
  assert.equal(cmp.s1Top1Hit, false);
  assert.equal(cmp.s2Top1Hit, true);
  assert.equal(cmp.speedRatio, 2);
  assert.equal(cmp.nanCount, 0);
});

test("RFC 4180 ragged CSV, multi-format uploads, and OWASP formula-safe exports", () => {
  const csv = 'id,topic,passage\n"D1","Database","Line one,\n""quoted"" pool"\n"D2","Cache"\n';
  const rows = parseRfc4180Csv(csv);
  assert.equal(rows.length, 3);
  assert.equal(rows[1][2], 'Line one,\n"quoted" pool');

  const parsed = parseUploadedPassages("notes.csv", csv);
  assert.equal(parsed.length, 1);
  assert.equal(parsed[0].topic, "Database");

  const jsonItems = parseUploadedPassages(
    "passages.json",
    JSON.stringify([{ id: "J1", topic: "ops", passage: "PgBouncer pooling avoids exhaustion" }]),
  );
  assert.equal(jsonItems[0].id, "J1");

  const txtItems = parseUploadedPassages(
    "notes.txt",
    "db\tPool exhausted\nsso\tSAML cert expired\n",
  );
  assert.equal(txtItems.length, 2);
  assert.equal(txtItems[0].topic, "db");

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("+1+2"), "'+1+2");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@SUM(A1)"), "'@SUM(A1)");

  const outCsv = formatExportCsv([{ passage: "=HYPERLINK()", cosine: 0.9 }], ["passage", "cosine"]);
  assert.match(outCsv, /'=HYPERLINK\(\)/);

  const outJson = JSON.parse(formatExportJson({ route: "overview" }));
  assert.equal(outJson.upstreamModel, "WhereIsAI/UAE-Large-V1");
  assert.equal(outJson.onnxRepo, "Xenova/UAE-Large-V1");
  assert.equal(outJson.pooling, "cls");
  assert.equal(outJson.dim, 1024);
  assert.equal(outJson.layers, 24);

  const outMd = formatExportMarkdown("Title", ["Meta 1"], ["col1", "col2"], [{
    col1: "a|b",
    col2: "ok",
  }]);
  assert.match(outMd, /a\\\|b/);
});

test("curated presets across all 5 routes are non-empty and well-formed", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 4);
  assert.ok(BASICS_PRESETS.length >= 3);
  assert.ok(PRACTICAL_PRESETS.length >= 3);
  assert.ok(WILD_PROBES.length === 6);
  assert.ok(MULTIMODEL_PRESETS.length >= 4);
  for (const p of OVERVIEW_PRESETS) {
    assert.ok(p.query.length > 0 && p.candidates.length >= 5);
  }
  for (const p of MULTIMODEL_PRESETS) {
    assert.ok(p.candidates.some((c) => c.relevant === true));
    assert.ok(p.candidates.some((c) => c.relevant === false));
  }
});

test("UaeLargeEngine and MarcoStage2Client enforce FIFO, coalesced load, Retry teardown, and isDisposed", async () => {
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

  const uSpawned = [];
  const engine = new UaeLargeEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      uSpawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(uSpawned.length, 1);
  assert.equal(uSpawned[0].posted.filter((m) => m.type === "load").length, 1);

  uSpawned[0].emit("error", { message: "Fetch failed" });
  await assert.rejects(l1, /Fetch failed/);
  await assert.rejects(l2, /Fetch failed/);
  assert.equal(uSpawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(uSpawned.length, 2);
  uSpawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 337.70,
      pooling: "cls",
      dim: 1024,
      maxSeqLength: 512,
      maxPositionEmbeddings: 512,
    },
  });
  const info = await retry;
  assert.equal(info.dim, 1024);
  assert.equal(info.pooling, "cls");

  uSpawned[0].emit("error", { message: "stale worker error" });
  assert.equal(engine.ready, true);

  const e1 = engine.embed(["First sentence"]);
  const e2 = engine.embed(["Second sentence"]);
  const sentEmbeds = uSpawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sentEmbeds.length, 1);

  uSpawned[1].emit("message", {
    data: {
      type: "result",
      id: sentEmbeds[0].id,
      texts: ["First sentence"],
      embeddings: [[1, 0]],
      postNorms: [1],
      nanCount: 0,
      ms: 25,
    },
  });
  const r1 = await e1;
  assert.equal(r1.ms, 25);

  const e3 = engine.embed(["Third sentence"]);
  engine.dispose("User released model");
  await assert.rejects(e2, (err) => err?.isDisposed === true);
  await assert.rejects(e3, (err) => err?.isDisposed === true);
  assert.equal(uSpawned[1].terminated, true);

  // Stage 2 MS MARCO MiniLM-L-12-v2 worker client
  const mSpawned = [];
  const marco = new MarcoStage2Client({
    workerFactory: () => {
      const w = createFakeWorker();
      mSpawned.push(w);
      return w;
    },
  });
  const ml = marco.load();
  mSpawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 34.20, maxContextTokens: 512 },
  });
  await ml;
  const c1 = marco.rerank("Query", ["Passage 1", "Passage 2"]);
  const c2 = marco.rerank("Query 2", ["Passage 3"]);
  assert.equal(mSpawned[0].posted.filter((m) => m.type === "run").length, 1);
  marco.dispose("Released");
  await assert.rejects(c1, (err) => err?.isDisposed === true);
  await assert.rejects(c2, (err) => err?.isDisposed === true);
  assert.equal(mSpawned[0].terminated, true);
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
    ["Xenova/UAE-Large-V1", "Xenova/ms-marco-MiniLM-L-12-v2"],
  );

  for (const f of ["uae-client.js", "uae-core.mjs", "uae.css"]) {
    assert.doesNotMatch(
      fs.readFileSync(path.join(MODEL_DIR, f), "utf8"),
      /#[0-9a-fA-F]{3,8}\b/,
      `${f} must not contain raw hex color literals`,
    );
  }

  const wSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(wSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.ok(wSrc.includes('"Xenova/UAE-Large-V1"'));
  assert.match(wSrc, /pooling:\s*effectivePooling/);
  assert.match(wSrc, /normalize:\s*true/);
  assert.match(wSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(wSrc, /const reqDispose = disposeEpoch/);
  assert.match(wSrc, /cancelledByEpoch/);
  assert.match(wSrc, /isDisposed = true/);
  assert.match(wSrc, /dispose\?\.\(\)/);
  const disposeBody = wSrc.match(/async function disposeLoaded\(\)\s*\{[\s\S]*?\n\}/)?.[0] || "";
  assert.doesNotMatch(disposeBody, /disposeEpoch\s*\+=/);

  const workerLines = wSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "uae-core.mjs"), "utf8").split("\n");
  const clientLines = fs.readFileSync(path.join(MODEL_DIR, "uae-client.js"), "utf8").split("\n");
  const marcoLines = fs.readFileSync(
    path.join(ROOT, "models/ms-marco-minilm-l12/worker.js"),
    "utf8",
  )
    .split("\n");

  const routes = [
    {
      rel: "models/uae-large-v1/index.html",
      canonical: "https://webai.show/models/uae-large-v1/",
    },
    {
      rel: "models/uae-large-v1/basics/index.html",
      canonical: "https://webai.show/models/uae-large-v1/basics/",
    },
    {
      rel: "models/uae-large-v1/practical/index.html",
      canonical: "https://webai.show/models/uae-large-v1/practical/",
    },
    {
      rel: "models/uae-large-v1/wild/index.html",
      canonical: "https://webai.show/models/uae-large-v1/wild/",
    },
    {
      rel: "models/uae-large-v1/multi-model/index.html",
      canonical: "https://webai.show/models/uae-large-v1/multi-model/",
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
    assert.match(html, /modelId:\s*"Xenova\/UAE-Large-V1"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /uae\.css/);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /hasInputError\s*=\s*false/);
    assert.match(
      html,
      /addEventListener\("input",\s*(?:(?:\(\)\s*=>\s*\{?[\s\S]*?)?clearInputError|onEdit|onInputEdit)/,
    );
    assert.match(html, /function clearInputError\(/);
    assert.match(html, /pagehide/);

    // Verify all relative in-family links resolve on disk
    for (const m of html.matchAll(/\bhref="([^"]+)"/g)) {
      const href = m[1].split("#")[0].split("?")[0];
      if (!href || href.startsWith("http") || href.startsWith("data:") || href.startsWith("/")) {
        continue;
      }
      const resolved = path.resolve(dir, href);
      if (resolved.startsWith(MODEL_DIR)) {
        const target = fs.existsSync(resolved) && fs.statSync(resolved).isDirectory()
          ? path.join(resolved, "index.html")
          : resolved;
        assert.ok(fs.existsSync(target), `${rel} link href="${m[1]}" does not resolve`);
      }
    }

    const panels = [
      ...html.matchAll(
        /<details[\s\S]*?class="show-code"[\s\S]*?data-src="([^"]+)"[\s\S]*?data-lines="(\d+)-(\d+)"[\s\S]*?>\s*<summary>/g,
      ),
    ];
    assert.ok(panels.length >= 2, `${rel} must expose >=2 Show-the-code panels`);
    for (const m of panels) {
      const target = path.resolve(dir, m[1]);
      const lines = target.endsWith("ms-marco-minilm-l12/worker.js")
        ? marcoLines
        : target.endsWith("worker.js")
        ? workerLines
        : target.endsWith("uae-client.js")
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
  assert.equal(conf.identity.hfId, "WhereIsAI/UAE-Large-V1");
  assert.equal(conf.identity.task, "feature-extraction");
  assert.equal(conf.identity.backend, "wasm");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  assert.ok(fs.existsSync(qPath), "_questions.json must exist");
  const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
  assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
  for (const fg of q.followUpGoals || []) {
    assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind));
  }
});
