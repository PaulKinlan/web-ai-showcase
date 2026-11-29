// Unit, UMLS entity-linking, MRR/Top-1 evaluation, 2D PCA, storage footprint, RFC 4180 CSV,
// OWASP formula-safe CSV/JSON/Markdown exports, Stage 1 Biomedical NER + Stage 2 SapBERT UMLS
// linking, lifecycle/FIFO worker clients, NON_LITERAL_STAGE_PATTERNS, design-token, Show-the-code,
// and conformance/critique schema tests for models/sapbert-from-pubmedbert-fulltext/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  BASICS_PRESETS,
  classifyUmlsLinkVerdict,
  CLS_TOKEN_ID,
  COMBINED_FIRST_VISIT_MB,
  COMBINED_WEIGHTS_MB,
  computeSeparationMargin,
  computeSynonymRetrievalStats,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  DO_LOWER_CASE,
  EMBEDDING_DIM,
  ENTITY_MAX_SEQ,
  escapeCsvCell,
  estimateVectorStorage,
  evaluateEntityLinkingBatch,
  fitPca2D,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  FULL_MAX_SEQ,
  HF_PIPELINE_TAG,
  kendallTauBetweenRankings,
  l2Norm,
  l2Normalize,
  LICENSE,
  LICENSE_SPDX,
  linkMentionToConcepts,
  MASK_TOKEN_ID,
  MAX_POSITION_EMBEDDINGS,
  MULTIMODEL_PRESETS,
  ONNX_FILE,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  PAD_TOKEN_ID,
  PARAM_COUNT_M,
  parseRfc4180Csv,
  parseUploadedMentions,
  POOLING,
  PRACTICAL_PRESETS,
  projectPca2D,
  rankByReference,
  selectLinkableNerSpans,
  SEP_TOKEN_ID,
  spearmanBetweenRankings,
  STAGE1_DTYPE,
  STAGE1_ONNX_BYTES,
  STAGE1_REPO,
  STAGE1_SIZE_MB,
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
} from "../models/sapbert-from-pubmedbert-fulltext/sapbert-core.mjs";
import {
  BiomedNerStageClient,
  computeLabelBoxes,
  SapBertEngine,
} from "../models/sapbert-from-pubmedbert-fulltext/sapbert-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/sapbert-from-pubmedbert-fulltext");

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

test("grounded metadata constants match HF SapBERT-from-PubMedBERT-fulltext and Stage 1 BioNER", () => {
  assert.equal(UPSTREAM_MODEL, "cambridgeltl/SapBERT-from-PubMedBERT-fulltext");
  assert.equal(ONNX_REPO, "Xenova/SapBERT-from-PubMedBERT-fulltext");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(WASM_BYTES, 110_083_279);
  assert.equal(WASM_TOTAL_BYTES, 110_790_511);
  assert.equal(WASM_SIZE_MB, 110.79);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(TASK, "feature-extraction");
  assert.equal(HF_PIPELINE_TAG, "feature-extraction");
  assert.equal(LICENSE, "apache-2.0");
  assert.equal(LICENSE_SPDX, "Apache-2.0");
  assert.equal(PARAM_COUNT_M, 109.5);
  assert.equal(EMBEDDING_DIM, 768);
  assert.equal(VOCAB_SIZE, 30522);
  assert.equal(MAX_POSITION_EMBEDDINGS, 512);
  assert.equal(ENTITY_MAX_SEQ, 25);
  assert.equal(FULL_MAX_SEQ, 512);
  assert.equal(POOLING, "cls");
  assert.equal(DO_LOWER_CASE, true);
  assert.equal(PAD_TOKEN_ID, 0);
  assert.equal(UNK_TOKEN_ID, 1);
  assert.equal(CLS_TOKEN_ID, 2);
  assert.equal(SEP_TOKEN_ID, 3);
  assert.equal(MASK_TOKEN_ID, 4);
  assert.match(ARCHITECTURE, /12 layers.*12 heads.*768 hidden.*30,522/);

  assert.equal(STAGE1_REPO, "onnx-community/biomedical-ner-all-ONNX");
  assert.equal(STAGE1_ONNX_BYTES, 67_002_983);
  assert.equal(STAGE1_SIZE_MB, 67.0);
  assert.equal(STAGE1_DTYPE, "q8");
  assert.equal(COMBINED_WEIGHTS_MB, 177.09);
  assert.equal(COMBINED_FIRST_VISIT_MB, 178.51);
});

test("vector math, UMLS concept linking, MRR/Acc evaluation, PCA, and NER span selection are exact", () => {
  assert.ok(Math.abs(l2Norm([3, 4]) - 5) < 1e-12);
  const { vector, norm } = l2Normalize([3, 4]);
  assert.ok(Math.abs(norm - 5) < 1e-12);
  assert.ok(Math.abs(vector[0] - 0.6) < 1e-6);
  assert.equal(countNonFinite([0.1, NaN, Infinity, 0.2]), 2);
  assert.equal(cosineSimilarity([0, 0], [1, 0]), 0);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);

  const concepts = [
    { cui: "C0027051", term: "Myocardial Infarction" },
    { cui: "C0025598", term: "Metformin" },
    { cui: "C0034065", term: "Pulmonary Embolism" },
  ];
  const conceptVecs = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];

  const l1 = linkMentionToConcepts([0.97, 0.24, 0], conceptVecs, concepts, 2);
  assert.equal(l1.top1.item.cui, "C0027051");
  assert.ok(l1.margin > 0.7);
  const l2 = linkMentionToConcepts([0, 0.99, 0.14], conceptVecs, concepts, 2);
  assert.equal(l2.top1.item.cui, "C0025598");

  const batchSummary = evaluateEntityLinkingBatch(
    [
      { goldCui: "C0027051", ...l1 },
      { goldCui: "C0025598", ...l2 },
    ],
    0.7,
  );
  assert.equal(batchSummary.top1Acc, 100);
  assert.equal(batchSummary.mrr, 1);
  assert.equal(batchSummary.matchedCount, 2);

  const ranked = rankByReference([1, 0, 0], conceptVecs, [
    { id: "S1", synonym: true },
    { id: "D1", synonym: false },
    { id: "D2", synonym: false },
  ]);
  const stats = computeSynonymRetrievalStats(ranked, 3);
  assert.equal(stats.top1Hit, true);
  assert.equal(stats.rr, 1);
  assert.ok(computeSeparationMargin(ranked).margin > 0.9);

  assert.equal(kendallTauBetweenRankings([0, 1, 2], [0, 1, 2]), 1);
  assert.equal(spearmanBetweenRankings([0, 1, 2], [2, 1, 0]), -1);

  const pca = fitPca2D(conceptVecs);
  const pts = projectPca2D(conceptVecs, pca);
  assert.equal(pts.length, 3);
  assert.ok(Number.isFinite(pts[0].x) && Number.isFinite(pts[0].y));

  const sumVec = summarizeVector(
    new Array(768).fill(0).map((_, i) => (i % 2 === 0 ? 0.036 : -0.036)),
  );
  assert.equal(sumVec.dim, 768);
  assert.equal(sumVec.histogram.length, 16);

  const st = estimateVectorStorage(1000, 768);
  assert.equal(st.fp32Bytes, 3_072_000);
  assert.equal(st.int8Bytes, 768_000);

  const mat = cosineMatrix(conceptVecs);
  assert.equal(mat.length, 3);
  assert.ok(Math.abs(mat[0][0] - 1) < 1e-12);

  const linkable = selectLinkableNerSpans([
    { type: "Age", text: "63-year-old", score: 0.99 },
    { type: "Disease_disorder", text: "myocardial infarction", score: 0.95 },
    { type: "Disease_disorder", text: "Myocardial Infarction", score: 0.92 },
    { type: "Medication", text: "Glucophage", score: 0.88 },
  ]);
  assert.equal(linkable.length, 2);
  assert.equal(classifyUmlsLinkVerdict(0.81, 0.14, 0.55).tone, "good");
  assert.equal(classifyUmlsLinkVerdict(0.62, 0.02, 0.55).tone, "warn");
  assert.equal(classifyUmlsLinkVerdict(0.41, 0.02, 0.55).tone, "bad");

  const boxes = computeLabelBoxes(
    [
      { px: 100, py: 100, w: 48, h: 15 },
      { px: 102, py: 102, w: 48, h: 15 },
    ],
    420,
    268,
  );
  assert.equal(boxes.length, 2);
});

test("RFC 4180 ragged CSV, multi-format uploads, and OWASP formula-safe exports", () => {
  const csv = 'id,cui,mention\n"M1","C0027051","Acute ""heart"" attack,\nSTEMI"\n"M2","C0025598"\n';
  const rows = parseRfc4180Csv(csv);
  assert.equal(rows.length, 3);
  assert.equal(rows[1][2], 'Acute "heart" attack,\nSTEMI');

  const parsed = parseUploadedMentions("mentions.csv", csv);
  assert.equal(parsed.length, 1);
  assert.equal(parsed[0].goldCui, "C0027051");

  const jsonItems = parseUploadedMentions(
    "mentions.json",
    JSON.stringify([{ id: "J1", cui: "C0286651", mention: "Lipitor 40mg" }]),
  );
  assert.equal(jsonItems[0].goldCui, "C0286651");

  const txtItems = parseUploadedMentions("notes.txt", "C0025598\tGlucophage\nLipitor\n");
  assert.equal(txtItems.length, 2);
  assert.equal(txtItems[0].goldCui, "C0025598");

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("+1+2"), "'+1+2");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@SUM(A1)"), "'@SUM(A1)");

  const outCsv = formatExportCsv([{ mention: "=HYPERLINK()", score: 0.9 }], ["mention", "score"]);
  assert.match(outCsv, /'=HYPERLINK\(\)/);

  const outJson = JSON.parse(formatExportJson({ route: "overview" }));
  assert.equal(outJson.upstreamModel, "cambridgeltl/SapBERT-from-PubMedBERT-fulltext");
  assert.equal(outJson.onnxRepo, "Xenova/SapBERT-from-PubMedBERT-fulltext");
  assert.equal(outJson.pooling, "cls");
  assert.equal(outJson.dim, 768);

  const outMd = formatExportMarkdown("Title", ["Meta"], ["col1", "col2"], [{
    col1: "a|b",
    col2: "ok",
  }]);
  assert.match(outMd, /a\\\|b/);
});

test("curated presets across all 5 routes are non-empty and well-formed", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 4);
  assert.ok(BASICS_PRESETS.length >= 3);
  assert.ok(PRACTICAL_PRESETS.length >= 3);
  assert.equal(WILD_PROBES.length, 6);
  assert.ok(MULTIMODEL_PRESETS.length >= 4);
  for (const p of OVERVIEW_PRESETS) {
    assert.ok(p.query.length > 0 && p.candidates.length >= 5);
  }
  for (const p of MULTIMODEL_PRESETS) {
    assert.ok(p.note.length > 20 && p.concepts.length >= 6);
  }
});

test("SapBertEngine and BiomedNerStageClient enforce FIFO, coalesced load, Retry teardown, and isDisposed", async () => {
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

  const sSpawned = [];
  const engine = new SapBertEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      sSpawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(sSpawned.length, 1);
  assert.equal(sSpawned[0].posted.filter((m) => m.type === "load").length, 1);

  sSpawned[0].emit("error", { message: "Fetch failed" });
  await assert.rejects(l1, /Fetch failed/);
  await assert.rejects(l2, /Fetch failed/);
  assert.equal(sSpawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(sSpawned.length, 2);
  sSpawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 110.79,
      pooling: "cls",
      dim: 768,
      maxSeqLength: 512,
      maxPositionEmbeddings: 512,
    },
  });
  const info = await retry;
  assert.equal(info.pooling, "cls");
  assert.equal(info.dim, 768);

  sSpawned[0].emit("error", { message: "stale worker error" });
  assert.equal(engine.ready, true);

  const e1 = engine.embed(["myocardial infarction"]);
  const e2 = engine.embed(["heart attack"]);
  const sentEmbeds = sSpawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sentEmbeds.length, 1);

  sSpawned[1].emit("message", {
    data: {
      type: "result",
      id: sentEmbeds[0].id,
      texts: ["myocardial infarction"],
      embeddings: [[1, 0]],
      postNorms: [1],
      nanCount: 0,
      ms: 12,
    },
  });
  const r1 = await e1;
  assert.equal(r1.ms, 12);

  const e3 = engine.embed(["Glucophage"]);
  engine.dispose("User released");
  await assert.rejects(e2, (err) => err?.isDisposed === true);
  await assert.rejects(e3, (err) => err?.isDisposed === true);
  assert.equal(sSpawned[1].terminated, true);

  const nSpawned = [];
  const bioNer = new BiomedNerStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      nSpawned.push(w);
      return w;
    },
  });
  const nl = bioNer.load();
  nSpawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await nl;
  const c1 = bioNer.extract("Patient had acute myocardial infarction.");
  const c2 = bioNer.extract("Started Lipitor 40mg.");
  assert.equal(nSpawned[0].posted.filter((m) => m.type === "ner").length, 1);
  bioNer.dispose("Released");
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
    ["Xenova/SapBERT-from-PubMedBERT-fulltext", "onnx-community/biomedical-ner-all-ONNX"],
  );

  for (const f of ["sapbert-client.js", "sapbert-core.mjs", "sapbert.css"]) {
    assert.doesNotMatch(
      fs.readFileSync(path.join(MODEL_DIR, f), "utf8"),
      /#[0-9a-fA-F]{3,8}\b/,
      `${f} must not contain raw hex color literals`,
    );
  }

  const wSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(wSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.ok(wSrc.includes('"Xenova/SapBERT-from-PubMedBERT-fulltext"'));
  assert.match(wSrc, /pooling:\s*effectivePooling/);
  assert.match(wSrc, /normalize:\s*true/);
  assert.match(wSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(wSrc, /const reqDispose = disposeEpoch/);
  assert.match(wSrc, /cancelledByEpoch/);
  assert.match(wSrc, /dispose\?\.\(\)/);
  const disposeBody = wSrc.match(/async function disposeLoaded\(\)\s*\{[\s\S]*?\n\}/)?.[0] || "";
  assert.doesNotMatch(disposeBody, /disposeEpoch\s*\+=/);

  const workerLines = wSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "sapbert-core.mjs"), "utf8").split("\n");
  const clientLines = fs.readFileSync(path.join(MODEL_DIR, "sapbert-client.js"), "utf8").split(
    "\n",
  );
  const nerLines = fs.readFileSync(path.join(ROOT, "models/biomedical-ner/worker.js"), "utf8")
    .split("\n");

  const routes = [
    {
      rel: "models/sapbert-from-pubmedbert-fulltext/index.html",
      canonical: "https://webai.show/models/sapbert-from-pubmedbert-fulltext/",
    },
    {
      rel: "models/sapbert-from-pubmedbert-fulltext/basics/index.html",
      canonical: "https://webai.show/models/sapbert-from-pubmedbert-fulltext/basics/",
    },
    {
      rel: "models/sapbert-from-pubmedbert-fulltext/practical/index.html",
      canonical: "https://webai.show/models/sapbert-from-pubmedbert-fulltext/practical/",
    },
    {
      rel: "models/sapbert-from-pubmedbert-fulltext/wild/index.html",
      canonical: "https://webai.show/models/sapbert-from-pubmedbert-fulltext/wild/",
    },
    {
      rel: "models/sapbert-from-pubmedbert-fulltext/multi-model/index.html",
      canonical: "https://webai.show/models/sapbert-from-pubmedbert-fulltext/multi-model/",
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
    assert.match(html, /modelId:\s*"Xenova\/SapBERT-from-PubMedBERT-fulltext"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /sapbert\.css/);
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
      const lines = target.endsWith("biomedical-ner/worker.js")
        ? nerLines
        : target.endsWith("worker.js")
        ? workerLines
        : target.endsWith("sapbert-client.js")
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
  assert.match(multiHtml, /modelId:\s*"onnx-community\/biomedical-ner-all-ONNX"/);
  assert.match(multiHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /loader2\?\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /loader1\?\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /s2Snap\.operation === "clearing"/);
  assert.match(multiHtml, /s1Snap\.operation === "clearing"/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  assert.equal(conf.identity.hfId, "cambridgeltl/SapBERT-from-PubMedBERT-fulltext");
  assert.equal(conf.identity.task, "feature-extraction");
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
