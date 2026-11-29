// Unit, multilingual clustering, pairwise F1, 2D PCA, storage footprint, RFC 4180 CSV,
// OWASP formula-safe CSV/JSON/Markdown exports, Stage 2 mDeBERTa-v3 cross-lingual NLI
// evaluation, lifecycle/FIFO worker clients, NON_LITERAL_STAGE_PATTERNS, design-token,
// Show-the-code, and conformance/critique schema tests for:
// models/distiluse-base-multilingual-cased-v2/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  BASICS_PRESETS,
  CLS_TOKEN_ID,
  clusterMultilingualSentences,
  COMBINED_FIRST_VISIT_MB,
  COMBINED_WEIGHTS_MB,
  computeCrossLingualRetrievalStats,
  computeSeparationMargin,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  detectScriptLabel,
  DO_LOWER_CASE,
  EMBEDDING_DIM,
  escapeCsvCell,
  estimateVectorStorage,
  evaluateClusteringQuality,
  evaluateCrossLingualNli,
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
  MAX_POSITION_EMBEDDINGS,
  MULTIMODEL_PRESETS,
  ONNX_FILE,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  PARAM_COUNT_M,
  parseRfc4180Csv,
  parseUploadedSentences,
  POOLING,
  PRACTICAL_PRESETS,
  projectPca2D,
  rankByReference,
  resolveNliClassIndices,
  SENTENCE_TRANSFORMER_MAX_SEQ,
  SEP_TOKEN_ID,
  spearmanBetweenRankings,
  STAGE2_DTYPE,
  STAGE2_ONNX_BYTES,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM,
  summarizeVector,
  SUPPORTED_LANGUAGES,
  TASK,
  UNK_TOKEN_ID,
  UPSTREAM_DENSE_DIM,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WASM_TOTAL_BYTES,
  WILD_PROBES,
} from "../models/distiluse-base-multilingual-cased-v2/distiluse-core.mjs";
import {
  computeLabelBoxes,
  DistiluseEngine,
  isDisposedError,
  MDebertaNliClient,
} from "../models/distiluse-base-multilingual-cased-v2/distiluse.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/distiluse-base-multilingual-cased-v2");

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

test("grounded metadata constants match HF distiluse-base-multilingual-cased-v2 and Stage 2 mDeBERTa", () => {
  assert.equal(UPSTREAM_MODEL, "sentence-transformers/distiluse-base-multilingual-cased-v2");
  assert.equal(ONNX_REPO, "Xenova/distiluse-base-multilingual-cased-v2");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(WASM_BYTES, 135_317_281);
  assert.equal(WASM_TOTAL_BYTES, 138_237_674);
  assert.equal(WASM_SIZE_MB, 138.24);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(TASK, "feature-extraction");
  assert.equal(HF_PIPELINE_TAG, "sentence-similarity");
  assert.equal(LICENSE, "apache-2.0");
  assert.equal(LICENSE_SPDX, "Apache-2.0");
  assert.equal(PARAM_COUNT_M, 134.7);
  assert.equal(EMBEDDING_DIM, 768);
  assert.equal(UPSTREAM_DENSE_DIM, 512);
  assert.equal(VOCAB_SIZE, 119547);
  assert.equal(MAX_POSITION_EMBEDDINGS, 512);
  assert.equal(SENTENCE_TRANSFORMER_MAX_SEQ, 128);
  assert.equal(POOLING, "mean");
  assert.equal(DO_LOWER_CASE, false);
  assert.equal(CLS_TOKEN_ID, 101);
  assert.equal(SEP_TOKEN_ID, 102);
  assert.equal(UNK_TOKEN_ID, 100);
  assert.ok(ARCHITECTURE.includes("DistilBertModel"));
  assert.ok(SUPPORTED_LANGUAGES.length >= 15);
  assert.equal(STAGE2_UPSTREAM, "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7");
  assert.equal(STAGE2_REPO, "Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7");
  assert.equal(STAGE2_ONNX_BYTES, 338_679_132);
  assert.equal(STAGE2_SIZE_MB, 355.0);
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(COMBINED_WEIGHTS_MB, 474.0);
  assert.equal(COMBINED_FIRST_VISIT_MB, 493.24);
});

test("vector math, cosine matrix, summarizeVector, script detection, and rank correlations", () => {
  const { vector, norm } = l2Normalize([3, 4, 0]);
  assert.equal(norm, 5);
  assert.ok(Math.abs(l2Norm(vector) - 1) < 1e-6);
  assert.equal(cosineSimilarity([0, 0], [1, 2]), 0);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-9);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [-1, 0]) + 1) < 1e-9);

  const mat = cosineMatrix([[1, 0], [0, 1], [1, 1]]);
  assert.equal(mat.length, 3);
  assert.equal(mat[0][0], 1);
  assert.equal(mat[0][1], 0);
  assert.ok(Math.abs(mat[0][2] - Math.SQRT1_2) < 1e-6);

  const summary = summarizeVector(
    new Array(768).fill(0).map((_, i) => (i % 2 === 0 ? 0.04 : -0.04)),
  );
  assert.equal(summary.dim, 768);
  assert.equal(summary.histogram.length, 16);
  assert.equal(countNonFinite([1, NaN, Infinity, 0]), 2);

  assert.equal(detectScriptLabel("パスワード"), "Japanese");
  assert.equal(detectScriptLabel("كيف حالك"), "Arabic");
  assert.equal(detectScriptLabel("비밀번호"), "Korean");
  assert.equal(detectScriptLabel("如何清除"), "CJK");
  assert.equal(detectScriptLabel("Центральные банки"), "Cyrillic");

  assert.equal(kendallTauBetweenRankings([0, 1, 2], [0, 1, 2]), 1);
  assert.equal(kendallTauBetweenRankings([0, 1, 2], [2, 1, 0]), -1);
  assert.equal(spearmanBetweenRankings([0, 1, 2], [0, 1, 2]), 1);
  assert.equal(spearmanBetweenRankings([0, 1, 2], [2, 1, 0]), -1);
});

test("multilingual clustering, F1 quality evaluation, 2D PCA, and 768-d storage estimator", () => {
  const items = [
    { id: "T1", cluster: "auth", lang: "EN", text: "reset password" },
    { id: "T2", cluster: "auth", lang: "ES", text: "restablecer contraseña" },
    { id: "T3", cluster: "bill", lang: "DE", text: "doppelt belastet" },
    { id: "T4", cluster: "bill", lang: "FR", text: "débitée deux fois" },
  ];
  const vecs = [
    [1, 0, 0, 0],
    [0.98, 0.2, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0.97, 0.24],
  ];
  const greedy = clusterMultilingualSentences(items, vecs, 0.8, { mode: "greedy" });
  const comps = clusterMultilingualSentences(items, vecs, 0.8, { mode: "components" });
  assert.equal(greedy.clusters.length, 2);
  assert.equal(comps.clusters.length, 2);
  assert.equal(greedy.reductionPct, 50);

  const q = evaluateClusteringQuality(items, greedy.assignments, greedy.matrix);
  assert.equal(q.hasGroundTruth, true);
  assert.equal(q.f1, 1);
  assert.ok(q.margin > 0.9);

  const pca = fitPca2D(vecs);
  const coords = projectPca2D(vecs, pca);
  assert.equal(coords.length, 4);
  assert.equal(countNonFinite(coords.flatMap((c) => [c.x, c.y])), 0);

  const boxes = computeLabelBoxes(
    coords.map((c, idx) => ({ px: 100 + idx * 2, py: 100 + idx * 2, w: 48, h: 15 })),
    320,
    240,
  );
  assert.equal(boxes.length, 4);

  const storage = estimateVectorStorage(1000, 768);
  assert.equal(storage.dim, 768);
  assert.equal(storage.fp32Bytes, 3_072_000);
  assert.equal(storage.int8Bytes, 768_000);
});

test("Stage 2 evaluateCrossLingualNli respects dynamic id2label and catches high-cosine traps", () => {
  const idxA = resolveNliClassIndices(["entailment", "neutral", "contradiction"]);
  assert.deepEqual(idxA, { entailmentIdx: 0, neutralIdx: 1, contradictionIdx: 2 });

  const idxB = resolveNliClassIndices(["contradiction", "neutral", "entailment"]);
  assert.deepEqual(idxB, { entailmentIdx: 2, neutralIdx: 1, contradictionIdx: 0 });

  const trapEval = evaluateCrossLingualNli(0.79, {
    classNames: ["entailment", "neutral", "contradiction"],
    nli: [{ entailmentProb: 0.08, neutralProb: 0.13, contradictionProb: 0.79, logits: [-1, 0, 2] }],
  });
  assert.equal(trapEval.verdict, "CONTRADICTION TRAP (HIGH COSINE)");
  assert.equal(trapEval.tone, "bad");
  assert.equal(trapEval.nanCount, 0);

  const entailEval = evaluateCrossLingualNli(0.84, {
    classNames: ["contradiction", "neutral", "entailment"],
    nli: [{ probs: [0.02, 0.31, 0.67], logits: [-2, 0, 1.5] }],
  });
  assert.equal(entailEval.verdict, "CROSS-LINGUAL ENTAILMENT");
  assert.equal(entailEval.tone, "good");

  const offEval = evaluateCrossLingualNli(0.12, {
    classNames: ["entailment", "neutral", "contradiction"],
    nli: [{
      entailmentProb: 0.01,
      neutralProb: 0.98,
      contradictionProb: 0.01,
      logits: [-3, 3, -3],
    }],
  });
  assert.equal(offEval.verdict, "UNRELATED");
  assert.equal(offEval.tone, "warn");
});

test("RFC 4180 ragged CSV, multi-format uploads, and OWASP formula-safe exports", () => {
  const csv = 'cluster,text\r\nauth,"Reset ""password"", please\nnow"\r\nbill,Refund\r\n';
  const rows = parseRfc4180Csv(csv);
  assert.equal(rows.length, 3);
  assert.equal(rows[1][1], 'Reset "password", please\nnow');

  const fromCsv = parseUploadedSentences("tickets.csv", csv);
  assert.equal(fromCsv.length, 2);
  assert.equal(fromCsv[0].cluster, "auth");

  const fromJson = parseUploadedSentences(
    "q.json",
    JSON.stringify([{ id: "X1", cluster: "c1", lang: "DE", text: "Hallo Welt" }]),
  );
  assert.equal(fromJson[0].lang, "DE");

  const fromTxt = parseUploadedSentences("notes.txt", "auth\tReset password\n1. Refund needed");
  assert.equal(fromTxt.length, 2);
  assert.equal(fromTxt[0].cluster, "auth");

  assert.throws(() => parseUploadedSentences("empty.txt", "   "), /empty/);

  assert.equal(escapeCsvCell("=cmd|'/C calc'!A0"), "'=cmd|'/C calc'!A0");
  assert.equal(escapeCsvCell("+123"), "'+123");
  assert.equal(escapeCsvCell("-123"), "'-123");
  assert.equal(escapeCsvCell("@SUM(A1)"), "'@SUM(A1)");
  assert.equal(escapeCsvCell(" \t=1+1"), "' \t=1+1");

  const csvOut = formatExportCsv([{ text: "=1+1", cos: "0.91" }], ["text", "cos"]);
  assert.ok(csvOut.includes("'=1+1,0.91"));

  const jsonOut = JSON.parse(formatExportJson({ route: "overview" }));
  assert.equal(jsonOut.upstreamModel, UPSTREAM_MODEL);
  assert.equal(jsonOut.model, ONNX_REPO);
  assert.equal(jsonOut.dim, 768);

  const mdOut = formatExportMarkdown("Audit", ["One"], ["id", "text"], [{ id: "1", text: "a|b" }]);
  assert.ok(mdOut.includes("a\\|b"));
});

test("presets across all 5 routes are non-empty and structurally valid", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 4);
  assert.ok(BASICS_PRESETS.length >= 3);
  assert.ok(PRACTICAL_PRESETS.length >= 3);
  assert.equal(WILD_PROBES.length, 6);
  assert.ok(MULTIMODEL_PRESETS.length >= 3);

  const ranked = rankByReference([1, 0], [[0.9, 0.1], [0.1, 0.9]], [
    { id: "A", paraphrase: true },
    { id: "B", paraphrase: false },
  ]);
  const margin = computeSeparationMargin(ranked);
  const stats = computeCrossLingualRetrievalStats(ranked, 5);
  assert.ok(margin.margin > 0.5);
  assert.equal(stats.top1Hit, true);
  assert.equal(stats.rr, 1);
});

test("DistiluseEngine and MDebertaNliClient enforce FIFO queue, coalesced load, and isDisposed teardown", async () => {
  class FakeWorker {
    constructor() {
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
    }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    emit(type, payload) {
      for (const fn of this.listeners.get(type) || []) fn(payload);
    }
    postMessage(msg) {
      this.posted.push(msg);
      if (msg.type === "load") {
        setTimeout(() => {
          if (!this.terminated) {
            this.emit("message", { data: { type: "ready", device: "wasm", dim: 768 } });
          }
        }, 5);
      } else if (msg.type === "embed") {
        setTimeout(() => {
          if (!this.terminated) {
            this.emit("message", {
              data: {
                type: "result",
                id: msg.id,
                texts: msg.texts,
                embeddings: msg.texts.map(() => new Array(768).fill(0.01)),
                postNorms: msg.texts.map(() => 1),
                tokenCounts: msg.texts.map(() => 6),
                truncatedAtLimit: msg.texts.map(() => false),
                truncatedAt512: msg.texts.map(() => false),
                clsIds: msg.texts.map(() => 101),
                sepIds: msg.texts.map(() => 102),
                unkCounts: msg.texts.map(() => 0),
                samplePieces: msg.texts.map(() => []),
                nanCount: 0,
                dim: 768,
                ms: 12,
              },
            });
          }
        }, 10);
      } else if (msg.type === "classify") {
        setTimeout(() => {
          if (!this.terminated) {
            this.emit("message", {
              data: {
                type: "result",
                id: msg.id,
                classNames: ["entailment", "neutral", "contradiction"],
                nli: [{
                  entailmentProb: 0.7,
                  neutralProb: 0.25,
                  contradictionProb: 0.05,
                  logits: [1, 0, -1],
                }],
                ms: 15,
              },
            });
          }
        }, 10);
      }
    }
    terminate() {
      this.terminated = true;
    }
  }

  let w1;
  const engine = new DistiluseEngine({ workerFactory: () => (w1 = new FakeWorker()) });
  const [infoA, infoB] = await Promise.all([engine.load(), engine.load()]);
  assert.equal(infoA.dim, 768);
  assert.equal(infoB.dim, 768);
  assert.equal(w1.posted.filter((m) => m.type === "load").length, 1);

  const p1 = engine.embed(["one"]);
  const p2 = engine.embed(["two"]);
  assert.equal(w1.posted.filter((m) => m.type === "embed").length, 1);
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.texts[0], "one");
  assert.equal(r2.texts[0], "two");
  assert.equal(w1.posted.filter((m) => m.type === "embed").length, 2);

  const inflight = engine.embed(["three"]);
  engine.dispose("released");
  assert.equal(w1.terminated, true);
  assert.ok(w1.posted.some((m) => m.type === "dispose"));
  await assert.rejects(inflight, (err) => isDisposedError(err));

  let w2;
  const nli = new MDebertaNliClient({ workerFactory: () => (w2 = new FakeWorker()) });
  await nli.load();
  const nliRes = await nli.classifyPair("Hola", "Hello");
  assert.equal(nliRes.classNames[0], "entailment");
  nli.dispose("done");
  assert.equal(w2.terminated, true);
});

test("worker.js enforces shared lib/webai.js, literal stage ID, FIFO opQueue, and single disposeEpoch", () => {
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.ok(workerSrc.includes('from "../../lib/webai.js"'));
  assert.ok(!/@huggingface\/transformers@/.test(workerSrc));
  assert.ok(workerSrc.includes('"Xenova/distiluse-base-multilingual-cased-v2"'));
  assert.ok(workerSrc.includes("let opQueue = Promise.resolve()"));
  assert.ok(workerSrc.includes("const reqDispose = disposeEpoch;"));
  assert.equal((workerSrc.match(/disposeEpoch\s*\+=\s*1/g) || []).length, 1);
  assert.ok(workerSrc.includes("err.cancelledByEpoch = true"));
  assert.ok(workerSrc.includes("err.isDisposed = true"));
  assert.ok(workerSrc.includes("prevPipe.dispose?.()"));

  const stripped = blankStringsAndComments(workerSrc);
  for (const pat of NON_LITERAL_STAGE_PATTERNS) {
    assert.equal(pat.test(stripped), false, `worker.js matched non-literal pattern ${pat}`);
  }
});

test("all 5 routes satisfy static stage contracts, design tokens, clearInputError, and show-code bounds", () => {
  const routes = [
    "index.html",
    "basics/index.html",
    "practical/index.html",
    "wild/index.html",
    "multi-model/index.html",
  ];
  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "distiluse.css"), "utf8");
  const jsSrc = fs.readFileSync(path.join(MODEL_DIR, "distiluse.js"), "utf8");

  assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(cssSrc), false, "No raw hex in distiluse.css");
  assert.equal(/var\(--(?:ok|err)\b/.test(cssSrc), false, "No --ok/--err in distiluse.css");
  assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(jsSrc), false, "No raw hex in distiluse.js");
  assert.equal(/\.innerHTML\b/.test(jsSrc), false, "No innerHTML in distiluse.js");
  assert.equal(/stopPropagation\(\)/.test(jsSrc), false, "No stopPropagation in distiluse.js");

  for (const rel of routes) {
    const html = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.equal(/\.innerHTML\b/.test(html), false, `No innerHTML in ${rel}`);
    assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(html), false, `No raw hex in ${rel}`);
    assert.ok(html.includes('id="content" tabindex="-1"'), `${rel} missing #content landmark`);
    assert.ok(html.includes("createModelLoader("), `${rel} missing createModelLoader`);
    assert.ok(html.includes("clearInputError"), `${rel} missing clearInputError`);
    assert.ok(
      html.includes("hasInputError = false"),
      `${rel} missing onDispose hasInputError reset`,
    );
    assert.ok(html.includes("pagehide"), `${rel} missing pagehide teardown`);

    const scriptOnly = blankNonScript(html);
    const stripped = blankStringsAndComments(scriptOnly);
    for (const pat of NON_LITERAL_STAGE_PATTERNS) {
      assert.equal(pat.test(stripped), false, `${rel} matched non-literal pattern ${pat}`);
    }

    const foundModels = new Set();
    for (const pat of STAGE_PATTERNS) {
      for (const m of html.matchAll(pat)) foundModels.add(m[1]);
    }
    assert.ok(
      foundModels.has("Xenova/distiluse-base-multilingual-cased-v2"),
      `${rel} must declare literal Xenova/distiluse-base-multilingual-cased-v2`,
    );
    if (rel === "multi-model/index.html") {
      assert.ok(
        foundModels.has("Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"),
        "multi-model must declare literal Stage 2 modelId",
      );
      const packIdx = html.indexOf("<div data-model-pack></div>");
      const cardsIdx = html.indexOf('<div class="stage-cards">');
      assert.ok(
        packIdx > 0 && cardsIdx > packIdx,
        "<div data-model-pack></div> must sit above .stage-cards",
      );
      assert.ok(html.includes("group: false"), "multi-model loaders must set group: false");
      assert.ok(
        html.includes("s1ReleasedAt = -Infinity") && html.includes("s2ReleasedAt = -Infinity"),
      );
      assert.ok(html.includes("getSnapshot?.()"));
    }

    const detailsMatches = [...html.matchAll(/<details\s+class="show-code"([^>]*)>/g)];
    assert.ok(detailsMatches.length >= 2, `${rel} must include >=2 show-code blocks`);
    for (const dm of detailsMatches) {
      const attrs = dm[1];
      const srcM = attrs.match(/data-src="([^"]+)"/);
      const linesM = attrs.match(/data-lines="(\d+)-(\d+)"/);
      assert.ok(srcM && linesM, `${rel} show-code missing data-src/data-lines`);
      const targetPath = path.resolve(MODEL_DIR, path.dirname(rel), srcM[1]);
      assert.ok(fs.existsSync(targetPath), `${rel} show-code target missing: ${targetPath}`);
      const lineCount = fs.readFileSync(targetPath, "utf8").split("\n").length;
      const sLine = Number(linesM[1]);
      const eLine = Number(linesM[2]);
      assert.ok(
        sLine >= 1 && eLine >= sLine && eLine <= lineCount,
        `${rel} data-lines out of range`,
      );
    }
  }
});

test("conformance.json and _questions.json validate cleanly against repo schemas", () => {
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const critiquePath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(critiquePath)) {
    const critique = JSON.parse(fs.readFileSync(critiquePath, "utf8"));
    assert.deepEqual(validateCritique(critique), []);
  }
});
