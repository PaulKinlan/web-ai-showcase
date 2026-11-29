// Unit, clustering, pairwise F1, 2D PCA, storage footprint, RFC 4180 CSV,
// OWASP formula-safe CSV/JSON/Markdown exports, Stage 2 NLI paraphrase vs contradiction
// evaluation, lifecycle/FIFO worker clients, NON_LITERAL_STAGE_PATTERNS, design-token,
// Show-the-code, and conformance/critique schema tests for models/paraphrase-mpnet-base-v2/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  BASICS_PRESETS,
  BOS_TOKEN_ID,
  buildParaphraseNliClaim,
  clusterParaphrases,
  COMBINED_FIRST_VISIT_MB,
  COMBINED_WEIGHTS_MB,
  computeParaphraseRetrievalStats,
  computeSeparationMargin,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  DO_LOWER_CASE,
  EMBEDDING_DIM,
  EOS_TOKEN_ID,
  escapeCsvCell,
  estimateVectorStorage,
  evaluateClusteringQuality,
  evaluateParaphraseNli,
  fitPca2D,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  HF_PIPELINE_TAG,
  kendallTauBetweenRankings,
  l2Norm,
  l2Normalize,
  LICENSE,
  LICENSE_SPDX,
  MASK_TOKEN_ID,
  MAX_POSITION_EMBEDDINGS,
  MULTIMODEL_PRESETS,
  ONNX_FILE,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  PAD_TOKEN_ID,
  PARAM_COUNT_M,
  parseRfc4180Csv,
  parseUploadedSentences,
  POOLING,
  PRACTICAL_PRESETS,
  projectPca2D,
  rankByReference,
  SENTENCE_TRANSFORMER_MAX_SEQ,
  SHORT_WINDOW_MAX_SEQ,
  spearmanBetweenRankings,
  STAGE2_DTYPE,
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
} from "../models/paraphrase-mpnet-base-v2/paraphrase-mpnet-core.mjs";
import {
  computeLabelBoxes,
  NliStage2Client,
  ParaphraseMpnetEngine,
} from "../models/paraphrase-mpnet-base-v2/paraphrase-mpnet.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/paraphrase-mpnet-base-v2");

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

test("grounded metadata constants match HF paraphrase-mpnet-base-v2 and Stage 2 NLI", () => {
  assert.equal(UPSTREAM_MODEL, "sentence-transformers/paraphrase-mpnet-base-v2");
  assert.equal(ONNX_REPO, "Xenova/paraphrase-mpnet-base-v2");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(WASM_BYTES, 110_086_122);
  assert.equal(WASM_TOTAL_BYTES, 110_799_687);
  assert.equal(WASM_SIZE_MB, 110.8);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(TASK, "feature-extraction");
  assert.equal(HF_PIPELINE_TAG, "sentence-similarity");
  assert.equal(LICENSE, "apache-2.0");
  assert.equal(LICENSE_SPDX, "Apache-2.0");
  assert.equal(PARAM_COUNT_M, 109.5);
  assert.equal(EMBEDDING_DIM, 768);
  assert.equal(VOCAB_SIZE, 30527);
  assert.equal(MAX_POSITION_EMBEDDINGS, 514);
  assert.equal(SENTENCE_TRANSFORMER_MAX_SEQ, 512);
  assert.equal(SHORT_WINDOW_MAX_SEQ, 128);
  assert.equal(POOLING, "mean");
  assert.equal(DO_LOWER_CASE, true);
  assert.equal(BOS_TOKEN_ID, 0);
  assert.equal(PAD_TOKEN_ID, 1);
  assert.equal(EOS_TOKEN_ID, 2);
  assert.equal(UNK_TOKEN_ID, 104);
  assert.equal(MASK_TOKEN_ID, 30526);
  assert.match(ARCHITECTURE, /12 layers.*12 heads.*768 hidden/);

  assert.equal(STAGE2_REPO, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_ONNX_BYTES, 87_246_587);
  assert.equal(STAGE2_SIZE_MB, 87.25);
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(COMBINED_WEIGHTS_MB, 198.05);
  assert.equal(COMBINED_FIRST_VISIT_MB, 209.17);
});

test("vector math, cosine matrix, clustering, pairwise F1, and 2D PCA are exact", () => {
  assert.ok(Math.abs(l2Norm([3, 4]) - 5) < 1e-12);
  const { vector, norm } = l2Normalize([3, 4]);
  assert.ok(Math.abs(norm - 5) < 1e-12);
  assert.ok(Math.abs(vector[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(vector[1] - 0.8) < 1e-6);
  assert.equal(l2Normalize([0, 0, 0]).norm, 0);
  assert.equal(countNonFinite([0.1, NaN, Infinity, -Infinity, 0.2]), 3);
  assert.equal(cosineSimilarity([0, 0], [1, 0]), 0);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);

  const items = [
    { id: "A1", cluster: "billing", text: "Update credit card" },
    { id: "A2", cluster: "billing", text: "Change card on file" },
    { id: "B1", cluster: "sso", text: "SAML Okta login failed" },
    { id: "B2", cluster: "sso", text: "Single sign-on broken" },
  ];
  const vecs = [
    [1, 0, 0],
    [0.98, 0.2, 0],
    [0, 1, 0],
    [0, 0.96, 0.28],
  ];
  const clustered = clusterParaphrases(items, vecs, 0.85, { mode: "greedy" });
  assert.equal(clustered.clusters.length, 2);
  assert.equal(clustered.duplicateCount, 2);
  assert.equal(clustered.reductionPct, 50);

  const quality = evaluateClusteringQuality(items, clustered.assignments, clustered.matrix);
  assert.equal(quality.hasGroundTruth, true);
  assert.equal(quality.precision, 1);
  assert.equal(quality.recall, 1);
  assert.equal(quality.f1, 1);
  assert.ok(quality.margin > 0.7);

  const ranked = rankByReference(vecs[0], vecs.slice(1), [
    { id: "P1", paraphrase: true },
    { id: "D1", paraphrase: false },
    { id: "D2", paraphrase: false },
  ]);
  assert.equal(ranked[0].item.id, "P1");
  const stats = computeParaphraseRetrievalStats(ranked, 3);
  assert.equal(stats.top1Hit, true);
  assert.equal(stats.rr, 1);
  assert.ok(computeSeparationMargin(ranked).margin > 0.7);

  assert.equal(kendallTauBetweenRankings([0, 1, 2], [0, 1, 2]), 1);
  assert.equal(spearmanBetweenRankings([0, 1, 2], [2, 1, 0]), -1);

  const pca = fitPca2D(vecs);
  const pts = projectPca2D(vecs, pca);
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

test("Stage 2 NLI paraphrase vs contradiction trap evaluation works cleanly", () => {
  const claim = buildParaphraseNliClaim(
    "Database migration completed with zero downtime.",
    "Database migration failed and caused 40 minutes of downtime.",
  );
  assert.equal(claim.labels.length, 3);

  const trapEval = evaluateParaphraseNli(
    0.84,
    {
      classNames: ["contradiction", "neutral", "entailment"],
      scored: [
        { label: claim.contradictLabel, score: 0.91 },
        { label: claim.paraphraseLabel, score: 0.06 },
        { label: claim.unrelatedLabel, score: 0.03 },
      ],
      nli: [
        { label: claim.paraphraseLabel, probs: [0.88, 0.08, 0.04] },
        { label: claim.contradictLabel, probs: [0.02, 0.05, 0.93] },
      ],
    },
    claim,
  );
  assert.equal(trapEval.tone, "bad");
  assert.equal(trapEval.verdict, "CONTRADICTION TRAP (HIGH COSINE)");
  assert.equal(trapEval.nanCount, 0);

  const paraEval = evaluateParaphraseNli(
    0.86,
    {
      classNames: ["contradiction", "neutral", "entailment"],
      scored: [
        { label: claim.paraphraseLabel, score: 0.94 },
        { label: claim.contradictLabel, score: 0.03 },
        { label: claim.unrelatedLabel, score: 0.03 },
      ],
      nli: [
        { label: claim.paraphraseLabel, probs: [0.01, 0.05, 0.94] },
        { label: claim.contradictLabel, probs: [0.92, 0.06, 0.02] },
      ],
    },
    claim,
  );
  assert.equal(paraEval.tone, "good");
  assert.equal(paraEval.verdict, "TRUE PARAPHRASE");
});

test("RFC 4180 ragged CSV, multi-format uploads, and OWASP formula-safe exports", () => {
  const csv = 'id,cluster,text\n"T1","billing","Line one,\n""quoted"" card"\n"T2","sso"\n';
  const rows = parseRfc4180Csv(csv);
  assert.equal(rows.length, 3);
  assert.equal(rows[1][2], 'Line one,\n"quoted" card');

  const parsed = parseUploadedSentences("tickets.csv", csv);
  assert.equal(parsed.length, 1);
  assert.equal(parsed[0].cluster, "billing");

  const jsonItems = parseUploadedSentences(
    "items.json",
    JSON.stringify([{ id: "J1", cluster: "ops", text: "Server restart required" }]),
  );
  assert.equal(jsonItems[0].id, "J1");

  const txtItems = parseUploadedSentences("notes.txt", "billing\tUpdate card\nsso\tOkta broken\n");
  assert.equal(txtItems.length, 2);
  assert.equal(txtItems[0].cluster, "billing");

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("+1+2"), "'+1+2");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@SUM(A1)"), "'@SUM(A1)");

  const outCsv = formatExportCsv([{ text: "=HYPERLINK()", score: 0.9 }], ["text", "score"]);
  assert.match(outCsv, /'=HYPERLINK\(\)/);

  const outJson = JSON.parse(formatExportJson({ route: "overview" }));
  assert.equal(outJson.upstreamModel, "sentence-transformers/paraphrase-mpnet-base-v2");
  assert.equal(outJson.onnxRepo, "Xenova/paraphrase-mpnet-base-v2");
  assert.equal(outJson.dim, 768);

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
    assert.ok(p.candidates.some((c) => c.truth === "paraphrase"));
    assert.ok(p.candidates.some((c) => c.truth === "contradiction"));
  }
});

test("ParaphraseMpnetEngine and NliStage2Client enforce FIFO, coalesced load, Retry teardown, and isDisposed", async () => {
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
  const engine = new ParaphraseMpnetEngine({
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
      sizeMB: 110.8,
      pooling: "mean",
      dim: 768,
      maxSeqLength: 512,
      maxPositionEmbeddings: 514,
    },
  });
  const info = await retry;
  assert.equal(info.dim, 768);
  assert.equal(info.maxSeqLength, 512);

  // Stale message/error from dead worker[0] must be ignored.
  pSpawned[0].emit("error", { message: "stale worker error" });
  assert.equal(engine.ready, true);

  const e1 = engine.embed(["First sentence"]);
  const e2 = engine.embed(["Second sentence"]);
  const sentEmbeds = pSpawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sentEmbeds.length, 1);

  pSpawned[1].emit("message", {
    data: {
      type: "result",
      id: sentEmbeds[0].id,
      texts: ["First sentence"],
      embeddings: [[1, 0]],
      postNorms: [1],
      nanCount: 0,
      ms: 14,
    },
  });
  const r1 = await e1;
  assert.equal(r1.ms, 14);

  const e3 = engine.embed(["Third sentence"]);
  engine.dispose("User released model");
  await assert.rejects(e2, (err) => err?.isDisposed === true);
  await assert.rejects(e3, (err) => err?.isDisposed === true);
  assert.equal(pSpawned[1].terminated, true);

  // Stage 2 NLI worker client
  const nSpawned = [];
  const nli = new NliStage2Client({
    workerFactory: () => {
      const w = createFakeWorker();
      nSpawned.push(w);
      return w;
    },
  });
  const nl = nli.load();
  nSpawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await nl;
  const c1 = nli.classify("Ref", ["para", "contra"], false);
  const c2 = nli.classify("Ref2", ["para", "contra"], false);
  assert.equal(nSpawned[0].posted.filter((m) => m.type === "run").length, 1);
  nli.dispose("Released");
  await assert.rejects(c1, (err) => err?.isDisposed === true);
  await assert.rejects(c2, (err) => err?.isDisposed === true);
  assert.equal(nSpawned[0].terminated, true);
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
    ["Xenova/nli-deberta-v3-xsmall", "Xenova/paraphrase-mpnet-base-v2"],
  );

  for (const f of ["paraphrase-mpnet.js", "paraphrase-mpnet-core.mjs", "paraphrase-mpnet.css"]) {
    assert.doesNotMatch(
      fs.readFileSync(path.join(MODEL_DIR, f), "utf8"),
      /#[0-9a-fA-F]{3,8}\b/,
      `${f} must not contain raw hex color literals`,
    );
  }

  const wSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(wSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.ok(wSrc.includes('"Xenova/paraphrase-mpnet-base-v2"'));
  assert.match(wSrc, /pooling:\s*effectivePooling/);
  assert.match(wSrc, /normalize:\s*true/);
  assert.match(wSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(wSrc, /const reqDispose = disposeEpoch/);
  assert.match(wSrc, /cancelledByEpoch/);
  assert.match(wSrc, /dispose\?\.\(\)/);
  const disposeBody = wSrc.match(/async function disposeLoaded\(\)\s*\{[\s\S]*?\n\}/)?.[0] || "";
  assert.doesNotMatch(disposeBody, /disposeEpoch\s*\+=/);

  const workerLines = wSrc.split("\n");
  const coreLines = fs.readFileSync(
    path.join(MODEL_DIR, "paraphrase-mpnet-core.mjs"),
    "utf8",
  ).split("\n");
  const clientLines = fs.readFileSync(
    path.join(MODEL_DIR, "paraphrase-mpnet.js"),
    "utf8",
  ).split("\n");
  const nliLines = fs.readFileSync(path.join(ROOT, "models/zero-shot-text/worker.js"), "utf8")
    .split("\n");

  const routes = [
    {
      rel: "models/paraphrase-mpnet-base-v2/index.html",
      canonical: "https://webai.show/models/paraphrase-mpnet-base-v2/",
    },
    {
      rel: "models/paraphrase-mpnet-base-v2/basics/index.html",
      canonical: "https://webai.show/models/paraphrase-mpnet-base-v2/basics/",
    },
    {
      rel: "models/paraphrase-mpnet-base-v2/practical/index.html",
      canonical: "https://webai.show/models/paraphrase-mpnet-base-v2/practical/",
    },
    {
      rel: "models/paraphrase-mpnet-base-v2/wild/index.html",
      canonical: "https://webai.show/models/paraphrase-mpnet-base-v2/wild/",
    },
    {
      rel: "models/paraphrase-mpnet-base-v2/multi-model/index.html",
      canonical: "https://webai.show/models/paraphrase-mpnet-base-v2/multi-model/",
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
    assert.match(html, /modelId:\s*"Xenova\/paraphrase-mpnet-base-v2"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /paraphrase-mpnet\.css/);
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
      const lines = target.endsWith("zero-shot-text/worker.js")
        ? nliLines
        : target.endsWith("worker.js")
        ? workerLines
        : target.endsWith("paraphrase-mpnet.js")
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
  assert.match(multiHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(multiHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /loader2\?\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /loader1\?\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /s2Snap\.operation === "clearing"/);
  assert.match(multiHtml, /s1Snap\.operation === "clearing"/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  assert.equal(conf.identity.hfId, "sentence-transformers/paraphrase-mpnet-base-v2");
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
