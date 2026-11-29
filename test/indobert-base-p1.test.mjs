// Unit, Indonesian morphology/fertility, clustering, pairwise F1, 2D PCA, storage footprint,
// RFC 4180 CSV, OWASP formula-safe CSV/JSON/Markdown exports, Stage 2 FLORES-200 Nusantara Scope
// Guard evaluation, lifecycle/FIFO worker clients, NON_LITERAL_STAGE_PATTERNS, design-token,
// balanced-brace Show-the-code, and conformance/critique schema tests for:
// models/indobert-base-p1/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeWordPieceFertility,
  ARCHITECTURE,
  BASICS_PRESETS,
  CLS_TOKEN_ID,
  clusterIndonesianSentences,
  COMBINED_FIRST_VISIT_MB,
  COMBINED_WEIGHTS_MB,
  computeRetrievalStats,
  computeSeparationMargin,
  CONFIG_VOCAB_SIZE,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  detectIndonesianRegister,
  DO_LOWER_CASE,
  EMBEDDING_DIM,
  escapeCsvCell,
  estimateVectorStorage,
  evaluateClusteringQuality,
  fitPca2D,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  HAS_MLM_HEAD,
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
  reconcileIndoBertWithLanguageId,
  SEP_TOKEN_ID,
  SHORT_SEQ_LIMIT,
  spearmanBetweenRankings,
  STAGE2_DTYPE,
  STAGE2_ONNX_BYTES,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM,
  summarizeVector,
  TASK,
  TOKENIZER_VOCAB_SIZE,
  UNK_TOKEN_ID,
  UPSTREAM_MODEL,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WASM_TOTAL_BYTES,
  WILD_PROBES,
} from "../models/indobert-base-p1/indobert-core.mjs";
import {
  computeLabelBoxes,
  IndobertEngine,
  isDisposedError,
  MbertLanguageClient,
} from "../models/indobert-base-p1/indobert.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/indobert-base-p1");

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

test("grounded metadata constants match HF indobert-base-p1 and Stage 2 mBERT Language Detection", () => {
  assert.equal(UPSTREAM_MODEL, "indobenchmark/indobert-base-p1");
  assert.equal(ONNX_REPO, "Xenova/indobert-base-p1");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(WASM_BYTES, 125_042_382);
  assert.equal(WASM_TOTAL_BYTES, 125_753_000);
  assert.equal(WASM_SIZE_MB, 125.75);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(TASK, "feature-extraction");
  assert.equal(HF_PIPELINE_TAG, "feature-extraction");
  assert.equal(HAS_MLM_HEAD, false);
  assert.equal(LICENSE, "mit");
  assert.equal(LICENSE_SPDX, "MIT");
  assert.equal(PARAM_COUNT_M, 124.5);
  assert.equal(EMBEDDING_DIM, 768);
  assert.equal(CONFIG_VOCAB_SIZE, 50000);
  assert.equal(TOKENIZER_VOCAB_SIZE, 30521);
  assert.equal(MAX_POSITION_EMBEDDINGS, 512);
  assert.equal(SHORT_SEQ_LIMIT, 128);
  assert.equal(POOLING, "mean");
  assert.equal(DO_LOWER_CASE, true);
  assert.equal(PAD_TOKEN_ID, 0);
  assert.equal(UNK_TOKEN_ID, 1);
  assert.equal(CLS_TOKEN_ID, 2);
  assert.equal(SEP_TOKEN_ID, 3);
  assert.equal(MASK_TOKEN_ID, 4);
  assert.ok(ARCHITECTURE.includes("BertModel"));
  assert.equal(STAGE2_UPSTREAM, "alexneakameni/language_detection");
  assert.equal(STAGE2_REPO, "onnx-community/language_detection-ONNX");
  assert.equal(STAGE2_ONNX_BYTES, 24_714_523);
  assert.equal(STAGE2_SIZE_MB, 25.84);
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(COMBINED_WEIGHTS_MB, 149.76);
  assert.equal(COMBINED_FIRST_VISIT_MB, 151.59);
});

test("vector math, Indonesian register tagging, WordPiece fertility, and rank correlations", () => {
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

  assert.equal(detectIndonesianRegister("Matur nuwun sanget sampun dugi"), "Jawa");
  assert.equal(detectIndonesianRegister("Hatur nuhun pisan akang"), "Sunda");
  assert.equal(detectIndonesianRegister("Gak bisa login nih gue"), "Gaul");
  assert.equal(detectIndonesianRegister("Pembayaran tagihan listrik gagal"), "ID");

  const fert = analyzeWordPieceFertility("mempertanggungjawabkan keberlanjutan", [
    { id: 2, piece: "[CLS]" },
    { id: 3247, piece: "mempert" },
    { id: 15547, piece: "##anggungjawabkan" },
    { id: 12000, piece: "keberlanjutan" },
    { id: 3, piece: "[SEP]" },
  ]);
  assert.equal(fert.wordCount, 2);
  assert.equal(fert.pieceCount, 3);
  assert.equal(fert.continuationCount, 1);
  assert.equal(fert.fertility, 1.5);
  assert.ok(fert.affixTags.includes("meN-"));
  assert.ok(fert.affixTags.includes("-kan"));

  assert.equal(kendallTauBetweenRankings([0, 1, 2], [0, 1, 2]), 1);
  assert.equal(kendallTauBetweenRankings([0, 1, 2], [2, 1, 0]), -1);
  assert.equal(spearmanBetweenRankings([0, 1, 2], [0, 1, 2]), 1);
  assert.equal(spearmanBetweenRankings([0, 1, 2], [2, 1, 0]), -1);
});

test("Indonesian clustering, F1 quality evaluation, 2D PCA, and 768-d storage estimator", () => {
  const items = [
    { id: "T1", cluster: "akun", lang: "ID", text: "Lupa kata sandi akun" },
    { id: "T2", cluster: "akun", lang: "Gaul", text: "Gak bisa login lupa password" },
    { id: "T3", cluster: "qris", lang: "ID", text: "Saldo QRIS terpotong ganda" },
    { id: "T4", cluster: "qris", lang: "ID", text: "Pembayaran QR terdebit dua kali" },
  ];
  const vecs = [
    [1, 0, 0, 0],
    [0.98, 0.2, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0.97, 0.24],
  ];
  const greedy = clusterIndonesianSentences(items, vecs, 0.8, { mode: "greedy" });
  const comps = clusterIndonesianSentences(items, vecs, 0.8, { mode: "components" });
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
    coords.map((_, idx) => ({ px: 100 + idx * 2, py: 100 + idx * 2, w: 48, h: 15 })),
    320,
    240,
  );
  assert.equal(boxes.length, 4);

  const storage = estimateVectorStorage(1000, 768);
  assert.equal(storage.dim, 768);
  assert.equal(storage.fp32Bytes, 3_072_000);
  assert.equal(storage.int8Bytes, 768_000);
});

test("Stage 2 reconcileIndoBertWithLanguageId classifies ind_Latn, regional Nusantara, gaul split, and English", () => {
  const idMatch = reconcileIndoBertWithLanguageId(0.84, [
    { label: "ind_Latn", score: 0.98 },
    { label: "zsm_Latn", score: 0.01 },
  ]);
  assert.equal(idMatch.scopeVerdict, "STANDARD INDONESIAN MATCH");
  assert.equal(idMatch.tone, "good");
  assert.equal(idMatch.nanCount, 0);

  const javMatch = reconcileIndoBertWithLanguageId(0.62, [
    { label: "jav_Latn", score: 0.99 },
    { label: "ind_Latn", score: 0.002 },
  ]);
  assert.equal(javMatch.scopeVerdict, "REGIONAL / MALAY (jav_Latn)");
  assert.equal(javMatch.tone, "warn");

  const gaulSplit = reconcileIndoBertWithLanguageId(0.71, [
    { label: "jav_Latn", score: 0.31 },
    { label: "ind_Latn", score: 0.26 },
    { label: "lug_Latn", score: 0.15 },
  ]);
  assert.equal(gaulSplit.scopeVerdict, "CODE-SWITCH / BAHASA GAUL");
  assert.equal(gaulSplit.tone, "warn");

  const enOut = reconcileIndoBertWithLanguageId(0.45, [
    { label: "eng_Latn", score: 0.999 },
    { label: "ind_Latn", score: 0.0001 },
  ]);
  assert.equal(enOut.scopeVerdict, "NON-INDONESIAN (eng_Latn)");
  assert.equal(enOut.tone, "bad");
});

test("RFC 4180 ragged CSV, multi-format uploads, and OWASP formula-safe exports", () => {
  const csv = 'cluster,text\r\nakun,"Reset ""kata sandi"", sekarang\ntolong"\r\nqris,Refund\r\n';
  const rows = parseRfc4180Csv(csv);
  assert.equal(rows.length, 3);
  assert.equal(rows[1][1], 'Reset "kata sandi", sekarang\ntolong');

  const fromCsv = parseUploadedSentences("tickets.csv", csv);
  assert.equal(fromCsv.length, 2);
  assert.equal(fromCsv[0].cluster, "akun");

  const fromJson = parseUploadedSentences(
    "q.json",
    JSON.stringify([{ id: "X1", cluster: "c1", lang: "ID", text: "Pembayaran berhasil" }]),
  );
  assert.equal(fromJson[0].lang, "ID");

  const fromTxt = parseUploadedSentences("notes.txt", "akun\tReset kata sandi\n1. Refund QRIS");
  assert.equal(fromTxt.length, 2);
  assert.equal(fromTxt[0].cluster, "akun");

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
  const stats = computeRetrievalStats(ranked, 5);
  assert.ok(margin.margin > 0.5);
  assert.equal(stats.top1Hit, true);
  assert.equal(stats.rr, 1);
});

test("IndobertEngine and MbertLanguageClient enforce FIFO queue, coalesced load, and isDisposed teardown", async () => {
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
                clsIds: msg.texts.map(() => CLS_TOKEN_ID),
                sepIds: msg.texts.map(() => SEP_TOKEN_ID),
                unkCounts: msg.texts.map(() => 0),
                samplePieces: msg.texts.map(() => []),
                nanCount: 0,
                dim: 768,
                ms: 12,
              },
            });
          }
        }, 10);
      } else if (msg.type === "run") {
        setTimeout(() => {
          if (!this.terminated) {
            this.emit("message", {
              data: {
                type: "result",
                id: msg.id,
                text: msg.text,
                scores: [{ label: "ind_Latn", score: 0.99 }, { label: "zsm_Latn", score: 0.01 }],
                ms: 8,
                device: "wasm",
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
  const engine = new IndobertEngine({ workerFactory: () => (w1 = new FakeWorker()) });
  const [infoA, infoB] = await Promise.all([engine.load(), engine.load()]);
  assert.equal(infoA.dim, 768);
  assert.equal(infoB.dim, 768);
  assert.equal(w1.posted.filter((m) => m.type === "load").length, 1);

  const p1 = engine.embed(["satu"]);
  const p2 = engine.embed(["dua"]);
  assert.equal(w1.posted.filter((m) => m.type === "embed").length, 1);
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.texts[0], "satu");
  assert.equal(r2.texts[0], "dua");
  assert.equal(w1.posted.filter((m) => m.type === "embed").length, 2);

  const inflight = engine.embed(["tiga"]);
  engine.dispose("released");
  assert.equal(w1.terminated, true);
  assert.ok(w1.posted.some((m) => m.type === "dispose"));
  await assert.rejects(inflight, (err) => isDisposedError(err));

  let w2;
  const lid = new MbertLanguageClient({ workerFactory: () => (w2 = new FakeWorker()) });
  await lid.load();
  const lidRes = await lid.detect("Pembayaran berhasil");
  assert.equal(lidRes.scores[0].label, "ind_Latn");
  lid.dispose("done");
  assert.equal(w2.terminated, true);
});

test("worker.js enforces shared lib/webai.js, literal stage ID, FIFO opQueue, and single disposeEpoch", () => {
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.ok(workerSrc.includes('from "../../lib/webai.js"'));
  assert.ok(!/@huggingface\/transformers@/.test(workerSrc));
  assert.ok(workerSrc.includes('"Xenova/indobert-base-p1"'));
  assert.ok(!workerSrc.includes('"fill-mask"'));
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

test("all 5 routes satisfy static stage contracts, design tokens, clearInputError, and balanced show-code bounds", () => {
  const routes = [
    "index.html",
    "basics/index.html",
    "practical/index.html",
    "wild/index.html",
    "multi-model/index.html",
  ];
  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "indobert.css"), "utf8");
  const jsSrc = fs.readFileSync(path.join(MODEL_DIR, "indobert.js"), "utf8");

  assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(cssSrc), false, "No raw hex in indobert.css");
  assert.equal(/var\(--(?:ok|err)\b/.test(cssSrc), false, "No --ok/--err in indobert.css");
  assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(jsSrc), false, "No raw hex in indobert.js");
  assert.equal(/\.innerHTML\b/.test(jsSrc), false, "No innerHTML in indobert.js");
  assert.equal(/stopPropagation\(\)/.test(jsSrc), false, "No stopPropagation in indobert.js");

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
      foundModels.has("Xenova/indobert-base-p1"),
      `${rel} must declare literal Xenova/indobert-base-p1`,
    );
    if (rel === "multi-model/index.html") {
      assert.ok(
        foundModels.has("onnx-community/language_detection-ONNX"),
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
      const allLines = fs.readFileSync(targetPath, "utf8").split("\n");
      const sLine = Number(linesM[1]);
      const eLine = Number(linesM[2]);
      assert.ok(
        sLine >= 1 && eLine >= sLine && eLine <= allLines.length,
        `${rel} data-lines out of range`,
      );
      const sliceLines = allLines.slice(sLine - 1, eLine);
      assert.equal(
        sliceLines[sliceLines.length - 1],
        "}",
        `${rel} show-code slice ${srcM[1]}:${sLine}-${eLine} must end at column-0 '}'`,
      );
      const sliceClean = blankStringsAndComments(sliceLines.join("\n"));
      let depth = 0;
      for (const ch of sliceClean) {
        if (ch === "{") depth += 1;
        else if (ch === "}") depth -= 1;
      }
      assert.equal(
        depth,
        0,
        `${rel} show-code slice ${srcM[1]}:${sLine}-${eLine} has unbalanced braces`,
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
