// Unit, 768-d vector math, Gram-matrix 2D PCA, Mean vs CLS vs Unnormalized pooling comparison,
// SentencePiece Unigram analysis, Greedy Leader & Connected Components duplicate ticket clustering,
// pairwise F1, Paraphrase Robustness Arena scoring, Stage 1 ALBERT -> Stage 2 MS MARCO rank-shift
// evaluation, RFC 4180 CSV & OWASP formula-safe exports, FIFO worker client lifecycle tests,
// static contract / NON_LITERAL_STAGE_PATTERNS / zero-.innerHTML / zero-raw-hex / zero-999px /
// exact show-code data-lines / conformance & critique schema tests for
// models/paraphrase-albert-small-v2/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeSentencePiecePieces,
  ARCHITECTURE_ROWS,
  ARCHITECTURES,
  BASICS_PRESETS,
  CLS_TOKEN_ID,
  clusterDuplicateTickets,
  COMBINED_SIZE_MB,
  combineRetrieveAndRerank,
  comparePoolingModes,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  DEVICE,
  dotProduct,
  DTYPE,
  EMBEDDING_DIM,
  EMBEDDING_SIZE,
  escapeCsvCell,
  evaluateClusterQuality,
  evaluateRobustnessProbe,
  EXACT_CONFIG_BYTES,
  EXACT_FIRST_VISIT_BYTES,
  EXACT_INT8_ONNX_BYTES,
  EXACT_SIZE_MB,
  EXACT_TOKENIZER_BYTES,
  fitPca2D,
  formatCsvExport,
  formatJsonExport,
  formatMarkdownExport,
  FP32_ONNX_BYTES,
  HF_PIPELINE_TAG,
  HIDDEN_SIZE,
  INT8_SAVINGS_MB,
  INTERMEDIATE_SIZE,
  kendallTauBetweenRankings,
  l2Norm,
  l2Normalize,
  LICENSE,
  LICENSE_SPDX,
  MASK_TOKEN_ID,
  MAX_POSITION_EMBEDDINGS,
  MODEL_TYPE,
  MULTIMODEL_PRESETS,
  NUM_ATTENTION_HEADS,
  NUM_HIDDEN_GROUPS,
  NUM_HIDDEN_LAYERS,
  ONNX_FILE,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  PAD_TOKEN_ID,
  parseRfc4180Csv,
  parseTicketUpload,
  POOLING,
  PRACTICAL_PRESETS,
  projectPca2D,
  Q8_QUANTIZED_ONNX_BYTES,
  rankByReference,
  SENTENCE_TRANSFORMER_MAX_SEQ,
  SEP_TOKEN_ID,
  SIZE_MB,
  SLUG,
  spearmanBetweenRankings,
  STAGE2_DTYPE,
  STAGE2_FIRST_VISIT_BYTES,
  STAGE2_ONNX_BYTES,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  STAGE2_SLUG,
  summarizeVector,
  TASK,
  UNK_TOKEN_ID,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WILD_PROBES,
} from "../models/paraphrase-albert-small-v2/albert-core.mjs";
import {
  AlbertParaphraseEngine,
  computeLabelBoxes,
  MarcoRerankStageClient,
} from "../models/paraphrase-albert-small-v2/albert.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", SLUG);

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

test("verified model metadata matches sentence-transformers/paraphrase-albert-small-v2 & Xenova int8 ONNX", () => {
  assert.equal(SLUG, "paraphrase-albert-small-v2");
  assert.equal(UPSTREAM_MODEL, "sentence-transformers/paraphrase-albert-small-v2");
  assert.equal(ONNX_REPO, "Xenova/paraphrase-albert-small-v2");
  assert.equal(ONNX_FILE, "onnx/model_int8.onnx");
  assert.equal(TASK, "feature-extraction");
  assert.equal(HF_PIPELINE_TAG, "sentence-similarity");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "int8");
  assert.equal(LICENSE, "apache-2.0");
  assert.equal(LICENSE_SPDX, "Apache-2.0");

  assert.equal(EXACT_INT8_ONNX_BYTES, 11_377_403);
  assert.equal(EXACT_TOKENIZER_BYTES, 2_272_525);
  assert.equal(EXACT_CONFIG_BYTES, 1_515);
  assert.equal(EXACT_INT8_ONNX_BYTES + EXACT_TOKENIZER_BYTES + EXACT_CONFIG_BYTES, EXACT_FIRST_VISIT_BYTES);
  assert.equal(EXACT_FIRST_VISIT_BYTES, 13_651_443);
  assert.equal(EXACT_SIZE_MB, 13.65);
  assert.equal(SIZE_MB, 13.7);
  assert.equal(Q8_QUANTIZED_ONNX_BYTES, 39_725_402);
  assert.equal(FP32_ONNX_BYTES, 44_551_185);
  assert.ok(INT8_SAVINGS_MB > 28);

  assert.equal(MODEL_TYPE, "albert");
  assert.deepEqual(ARCHITECTURES, ["AlbertModel"]);
  assert.equal(NUM_HIDDEN_LAYERS, 6);
  assert.equal(NUM_HIDDEN_GROUPS, 1);
  assert.equal(NUM_ATTENTION_HEADS, 12);
  assert.equal(EMBEDDING_SIZE, 128);
  assert.equal(HIDDEN_SIZE, 768);
  assert.equal(EMBEDDING_DIM, 768);
  assert.equal(INTERMEDIATE_SIZE, 3072);
  assert.equal(VOCAB_SIZE, 30_000);
  assert.equal(MAX_POSITION_EMBEDDINGS, 512);
  assert.equal(SENTENCE_TRANSFORMER_MAX_SEQ, 100);
  assert.equal(POOLING, "mean");
  assert.equal(PAD_TOKEN_ID, 0);
  assert.equal(UNK_TOKEN_ID, 1);
  assert.equal(CLS_TOKEN_ID, 2);
  assert.equal(SEP_TOKEN_ID, 3);
  assert.equal(MASK_TOKEN_ID, 4);
  assert.equal(ARCHITECTURE_ROWS.length, 5);

  assert.equal(STAGE2_SLUG, "ms-marco-reranker");
  assert.equal(STAGE2_REPO, "Xenova/ms-marco-MiniLM-L-6-v2");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_ONNX_BYTES, 23_143_499);
  assert.equal(STAGE2_FIRST_VISIT_BYTES, 23_856_961);
  assert.equal(STAGE2_SIZE_MB, 23.9);
  assert.equal(COMBINED_SIZE_MB, 37.6);
});

test("768-d vector math, cosine matrix, Gram-matrix 2D PCA, and label collision boxes are exact", () => {
  assert.ok(Math.abs(l2Norm([3, 4]) - 5) < 1e-12);
  const { vector, norm } = l2Normalize([3, 4]);
  assert.ok(Math.abs(norm - 5) < 1e-12);
  assert.ok(Math.abs(vector[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(vector[1] - 0.8) < 1e-6);
  assert.equal(l2Normalize([0, 0, 0]).norm, 0);
  assert.equal(countNonFinite([0.1, NaN, Infinity, -Infinity, 0.2]), 3);
  assert.equal(dotProduct([2, 3], [4, 5]), 23);
  assert.equal(cosineSimilarity([0, 0], [1, 0]), 0);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);

  const vecs = [
    [1, 0, 0],
    [0.95, 0.31, 0],
    [0, 1, 0],
    [0, 0.96, 0.28],
  ];
  const mat = cosineMatrix(vecs);
  assert.equal(mat.length, 4);
  assert.ok(Math.abs(mat[0][0] - 1) < 1e-12);
  assert.ok(Math.abs(mat[0][1] - mat[1][0]) < 1e-12);

  const ranked = rankByReference(vecs[0], vecs.slice(1), [
    { id: "C1" },
    { id: "C2" },
    { id: "C3" },
  ]);
  assert.equal(ranked[0].item.id, "C1");
  assert.equal(ranked[0].rank, 1);

  const pca = fitPca2D(vecs);
  assert.equal(pca.dim, 3);
  assert.ok(pca.ev1 >= pca.ev2 && pca.ev1 > 0.4);
  const pts = projectPca2D(vecs, pca);
  assert.equal(pts.length, 4);
  assert.ok(pts.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y)));

  const vec768 = Array.from({ length: 768 }, (_, i) => (i % 2 === 0 ? 0.04 : -0.04));
  const summary = summarizeVector(vec768);
  assert.equal(summary.dim, 768);
  assert.equal(summary.histogram.length, 16);
  assert.equal(summary.histogram.reduce((a, b) => a + b, 0), 768);
  assert.equal(summary.preview.length, 96);

  const boxes = computeLabelBoxes(
    [
      { px: 100, py: 100, w: 48, h: 14 },
      { px: 102, py: 102, w: 48, h: 14 },
      { px: 104, py: 104, w: 48, h: 14 },
    ],
    460,
    300,
  );
  assert.equal(boxes.length, 3);
});

test("comparePoolingModes and analyzeSentencePiecePieces quantify pooling margins and subword fertility", () => {
  const items = [
    { id: "REF", sameTopic: true, text: "Anchor" },
    { id: "P1", sameTopic: true, text: "Paraphrase" },
    { id: "D1", sameTopic: false, text: "Distractor" },
  ];
  const meanNorm = [[1, 0], [0.9, 0.4359], [0.1, 0.995]];
  const clsNorm = [[1, 0], [0.55, 0.835], [0.5, 0.866]];
  const meanUnnorm = [[10, 0], [5, 2], [2, 18]];

  const cmp = comparePoolingModes({
    meanNormVecs: meanNorm,
    clsNormVecs: clsNorm,
    meanUnnormVecs: meanUnnorm,
    items,
  });
  assert.ok(cmp.meanMargin > cmp.clsMargin);
  assert.ok(cmp.marginAdvantage > 0.5);
  assert.equal(cmp.rows.length, 2);
  assert.equal(cmp.tauMeanVsCls, 1);
  assert.equal(kendallTauBetweenRankings([1, 2, 3], [3, 2, 1]), -1);
  assert.equal(spearmanBetweenRankings([1, 2, 3], [1, 2, 3]), 1);

  const pieces = [
    { id: 2, piece: "[CLS]" },
    { id: 184, piece: "\u2581how" },
    { id: 272, piece: "\u2581c" },
    { id: 18, piece: "s" },
    { id: 710, piece: "v" },
    { id: 3, piece: "[SEP]" },
  ];
  const sp = analyzeSentencePiecePieces(pieces, "How CSV", 100);
  assert.equal(sp.totalTokens, 6);
  assert.equal(sp.contentTokens, 4);
  assert.equal(sp.wordStarts, 2);
  assert.equal(sp.subwords, 2);
  assert.equal(sp.fertility, 2);
  assert.equal(sp.exceedsSbertLimit, false);
});

test("clusterDuplicateTickets (greedy & connected), pairwise F1, and robustness probes work", () => {
  const items = [
    { id: "T1", group: "billing", text: "Charged twice on card" },
    { id: "T2", group: "billing", text: "Duplicate payment appeared" },
    { id: "T3", group: "sso", text: "Okta SAML error" },
    { id: "T4", group: "sso", text: "Single sign-on broken" },
  ];
  const vecs = [
    [1, 0, 0],
    [0.98, 0.2, 0],
    [0, 1, 0],
    [0, 0.96, 0.28],
  ];

  const greedy = clusterDuplicateTickets(items, vecs, 0.85, { mode: "greedy" });
  assert.equal(greedy.clusterCount, 2);
  assert.equal(greedy.duplicateCount, 2);
  assert.equal(greedy.reductionPct, 50);

  const connected = clusterDuplicateTickets(items, vecs, 0.85, { mode: "connected" });
  assert.equal(connected.clusterCount, 2);

  const quality = evaluateClusterQuality(items, greedy.assignments, greedy.matrix);
  assert.equal(quality.hasGroundTruth, true);
  assert.equal(quality.precision, 1);
  assert.equal(quality.recall, 1);
  assert.equal(quality.f1, 1);

  const negEval = evaluateRobustnessProbe(WILD_PROBES[1], {
    anchorVec: [1, 0],
    variantVec: [0.9, 0.435],
    distractorVec: [0.1, 0.995],
    anchorTokens: 15,
    variantTokens: 15,
  });
  assert.equal(negEval.verdict, "Meaning-flip blindspot");
  assert.equal(negEval.tone, "bad");

  const paraEval = evaluateRobustnessProbe(WILD_PROBES[3], {
    anchorVec: [1, 0],
    variantVec: [0.75, 0.66],
    distractorVec: [0.1, 0.995],
    anchorTokens: 16,
    variantTokens: 13,
  });
  assert.equal(paraEval.verdict, "Invariant paraphrase");
  assert.equal(paraEval.tone, "good");
});

test("Stage 1 ALBERT -> Stage 2 MS MARCO rank-shift evaluation computes exact shifts and MRR", () => {
  const shortlist = [
    {
      idx: 1,
      rank: 1,
      score: 0.68,
      item: { id: "P2", role: "Keyword trap", relevant: false, text: "Trap" },
    },
    {
      idx: 0,
      rank: 2,
      score: 0.61,
      item: { id: "P1", role: "True answer", relevant: true, text: "Answer" },
    },
    {
      idx: 2,
      rank: 3,
      score: 0.42,
      item: { id: "P3", role: "Distractor", relevant: false, text: "Noise" },
    },
  ];
  const s2Results = [
    { idx: 1, logit: 6.4, prob: 0.998, lexical: 0.35 },
    { idx: 0, logit: -2.1, prob: 0.109, lexical: 0.7 },
    { idx: 2, logit: -7.5, prob: 0.001, lexical: 0.1 },
  ];

  const cmp = combineRetrieveAndRerank(shortlist, s2Results, { s1Ms: 120, s2Ms: 90 });
  assert.equal(cmp.rows[0].id, "P1");
  assert.equal(cmp.rows[0].s2Rank, 1);
  assert.equal(cmp.rows[0].rankShift, 1);
  assert.equal(cmp.s1Mrr, 0.5);
  assert.equal(cmp.s2Mrr, 1);
  assert.equal(cmp.s1Top1Hit, false);
  assert.equal(cmp.s2Top1Hit, true);
  assert.equal(cmp.nanCount, 0);
});

test("RFC 4180 CSV, JSON/JSONL/TXT upload parsing, and OWASP formula-safe exports", () => {
  const csv = 'id,group,text\n"T1","billing","Line one,\n""quoted"" card"\n"T2","sso",""\n';
  const rows = parseRfc4180Csv(csv);
  assert.equal(rows.length, 3);
  assert.equal(rows[1][2], 'Line one,\n"quoted" card');

  const parsedCsv = parseTicketUpload("tickets.csv", csv);
  assert.equal(parsedCsv.length, 1);
  assert.equal(parsedCsv[0].group, "billing");

  const parsedJson = parseTicketUpload(
    "queue.json",
    JSON.stringify([{ id: "J1", intent: "auth", question: "SSO login failed" }]),
  );
  assert.equal(parsedJson[0].id, "J1");
  assert.equal(parsedJson[0].group, "auth");

  const parsedTxt = parseTicketUpload("notes.txt", "billing\tDouble charge\nsso\tOkta broken\n");
  assert.equal(parsedTxt.length, 2);

  assert.equal(escapeCsvCell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0");
  assert.equal(escapeCsvCell(" =SUM(A1:A2)"), "' =SUM(A1:A2)");
  assert.equal(escapeCsvCell("+1+2"), "'+1+2");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@HYPERLINK()"), "'@HYPERLINK()");

  const outCsv = formatCsvExport([{ text: "=IMPORTXML()", score: 0.91 }], ["text", "score"]);
  assert.match(outCsv, /'=IMPORTXML\(\)/);

  const outJson = JSON.parse(formatJsonExport({ route: "overview" }));
  assert.equal(outJson.upstreamModel, UPSTREAM_MODEL);
  assert.equal(outJson.onnxRepo, ONNX_REPO);
  assert.equal(outJson.dtype, "int8");

  const outMd = formatMarkdownExport("Report", ["Meta"], ["a", "b"], [{ a: "x|y", b: "ok" }]);
  assert.match(outMd, /x\\\|y/);
});

test("curated presets across all 5 routes are populated and well-formed", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 4);
  assert.ok(BASICS_PRESETS.length >= 3);
  assert.ok(PRACTICAL_PRESETS.length >= 3);
  assert.equal(WILD_PROBES.length, 6);
  assert.ok(MULTIMODEL_PRESETS.length >= 4);
  for (const p of MULTIMODEL_PRESETS) {
    assert.ok(p.passages.some((c) => c.relevant === true));
    assert.ok(p.passages.some((c) => c.relevant === false));
  }
});

test("AlbertParaphraseEngine and MarcoRerankStageClient enforce FIFO, load coalescing, Retry teardown, and isDisposed", async () => {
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

  const spawned = [];
  const engine = new AlbertParaphraseEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("error", { message: "Network offline" });
  await assert.rejects(l1, /Network offline/);
  await assert.rejects(l2, /Network offline/);
  assert.equal(spawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "int8",
      sizeMB: 13.7,
      pooling: "mean",
      dim: 768,
      maxSeqLength: 100,
      maxPositionEmbeddings: 512,
    },
  });
  const info = await retry;
  assert.equal(info.dim, 768);
  assert.equal(info.dtype, "int8");

  // Stale worker message must be ignored
  spawned[0].emit("error", { message: "stale error" });
  assert.equal(engine.ready, true);

  const e1 = engine.embed(["First sentence"]);
  const e2 = engine.embed(["Second sentence"], { pooling: "cls", normalize: false });
  const sent = spawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sent.length, 1);

  spawned[1].emit("message", {
    data: {
      type: "result",
      id: sent[0].id,
      texts: ["First sentence"],
      embeddings: [[1, 0]],
      postNorms: [1],
      nanCount: 0,
      ms: 14,
    },
  });
  const r1 = await e1;
  assert.equal(r1.ms, 14);

  engine.dispose("Released");
  await assert.rejects(e2, (err) => err?.isDisposed === true);
  assert.equal(spawned[1].terminated, true);

  // Stage 2 MS MARCO client
  const mSpawned = [];
  const marco = new MarcoRerankStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      mSpawned.push(w);
      return w;
    },
  });
  const ml = marco.load();
  mSpawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await ml;
  const c1 = marco.rerank("Query", ["Passage 1", "Passage 2"]);
  const c2 = marco.rerank("Query 2", ["Passage 3"]);
  assert.equal(mSpawned[0].posted.filter((m) => m.type === "run").length, 1);
  marco.dispose("Released");
  await assert.rejects(c1, (err) => err?.isDisposed === true);
  await assert.rejects(c2, (err) => err?.isDisposed === true);
  assert.equal(mSpawned[0].terminated, true);
});

test("all 5 routes, worker, client, CSS tokens, Show-the-code bounds, literal stage IDs, and schemas pass static gates", () => {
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

  const pinRe =
    /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^\s"'<>`]*)/g;
  const extractedStages = new Set();

  for (const f of allFiles) {
    const rel = path.relative(ROOT, f);
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad, never --ok/--err`);
    assert.doesNotMatch(src, /\b999px\b/, `${rel} must not contain 999px pills or offsets`);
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
    ["Xenova/ms-marco-MiniLM-L-6-v2", "Xenova/paraphrase-albert-small-v2"],
  );

  for (const f of ["albert.js", "albert-core.mjs", "albert.css"]) {
    assert.doesNotMatch(
      fs.readFileSync(path.join(MODEL_DIR, f), "utf8"),
      /#[0-9a-fA-F]{3,8}\b/,
      `${f} must not contain raw hex color literals`,
    );
  }

  const css = fs.readFileSync(path.join(MODEL_DIR, "albert.css"), "utf8");
  assert.match(
    css,
    /\[hidden\]\s*\{[^}]*display:\s*none\s*!important/i,
    "albert.css must enforce [hidden] { display: none !important; }",
  );

  const wSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(wSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.ok(wSrc.includes('"Xenova/paraphrase-albert-small-v2"'));
  assert.match(wSrc, /dtype:\s*"int8"/);
  assert.match(wSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(wSrc, /cancelledByEpoch/);
  assert.match(wSrc, /dispose\?\.\(\)/);
  const disposeBody = wSrc.match(/async function disposeLoaded\(\)\s*\{[\s\S]*?\n\}/)?.[0] || "";
  assert.doesNotMatch(disposeBody, /disposeEpoch\s*\+=/);

  const routes = [
    {
      rel: "models/paraphrase-albert-small-v2/index.html",
      canonical: "https://webai.show/models/paraphrase-albert-small-v2/",
    },
    {
      rel: "models/paraphrase-albert-small-v2/basics/index.html",
      canonical: "https://webai.show/models/paraphrase-albert-small-v2/basics/",
    },
    {
      rel: "models/paraphrase-albert-small-v2/practical/index.html",
      canonical: "https://webai.show/models/paraphrase-albert-small-v2/practical/",
    },
    {
      rel: "models/paraphrase-albert-small-v2/wild/index.html",
      canonical: "https://webai.show/models/paraphrase-albert-small-v2/wild/",
    },
    {
      rel: "models/paraphrase-albert-small-v2/multi-model/index.html",
      canonical: "https://webai.show/models/paraphrase-albert-small-v2/multi-model/",
    },
  ];

  let totalShowCode = 0;
  for (const { rel, canonical } of routes) {
    const fullPath = path.join(ROOT, rel);
    const html = fs.readFileSync(fullPath, "utf8");
    const dir = path.dirname(fullPath);
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main id="content" tabindex="-1">/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /class="crumbs"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"Xenova\/paraphrase-albert-small-v2"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /albert\.css/);
    assert.match(html, /role="status"[^>]*aria-live="polite"/);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /function clearInputError\(/);
    assert.match(html, /pagehide/);

    const panels = [
      ...html.matchAll(
        /<details[\s\S]*?class="show-code"[\s\S]*?data-src="([^"]+)"[\s\S]*?data-lines="(\d+)-(\d+)"[\s\S]*?>\s*<summary>/g,
      ),
    ];
    assert.ok(panels.length >= 2, `${rel} must expose >=2 Show-the-code panels`);
    for (const m of panels) {
      totalShowCode += 1;
      const target = path.resolve(dir, m[1]);
      const lines = fs.readFileSync(target, "utf8").split("\n");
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
  assert.equal(totalShowCode, 10, "expected 10 exact show-code slices across the 5 routes");

  // Multi-model Pack Bar contract
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = mmHtml.indexOf("<div data-model-pack></div>");
  const stripPos = mmHtml.indexOf('class="loaders-strip"');
  assert.ok(packPos > 0 && stripPos > packPos, "<div data-model-pack></div> must precede .loaders-strip");
  assert.equal([...mmHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.equal([...mmHtml.matchAll(/group:\s*false/g)].length, 2);
  assert.match(mmHtml, /tuckIndividual:\s*true/);
  assert.match(mmHtml, /modelId:\s*"Xenova\/ms-marco-MiniLM-L-6-v2"/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  assert.equal(conf.identity.hfId, "sentence-transformers/paraphrase-albert-small-v2");
  assert.equal(conf.identity.task, "sentence-similarity");
  assert.equal(conf.identity.backend, "wasm");

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
