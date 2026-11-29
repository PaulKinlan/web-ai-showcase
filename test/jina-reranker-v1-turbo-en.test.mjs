// Unit, IR evaluation (MRR@5, nDCG@5), RFC 4180 CSV, lifecycle/FIFO, NON_LITERAL_STAGE_PATTERNS,
// design-token, Show-the-code, and static-contract tests for models/jina-reranker-v1-turbo-en/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  BASICS_PRESETS,
  buildNeedleContext,
  COMBINED_PIPELINE_MB,
  computeRetrievalMetrics,
  computeSpearmanAndShifts,
  cosineSimilarity,
  countNonFinite,
  escapeCsvCell,
  formatExportCsv,
  formatExportJson,
  HIDDEN_SIZE,
  INTERMEDIATE_SIZE,
  LICENSE,
  MAX_CONTEXT_TOKENS,
  MULTIMODEL_PRESETS,
  NUM_HEADS,
  NUM_LAYERS,
  ONNX_FILE,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  PARAM_COUNT_M,
  parseRfc4180Csv,
  parseUploadedEvalCorpus,
  parseUploadedPassages,
  PRACTICAL_EVAL_PRESETS,
  rankByEmbedding,
  rankScoredPassages,
  sigmoid,
  softmaxShares,
  STAGE1_DTYPE,
  STAGE1_MODEL,
  STAGE1_SIZE_MB,
  TASK,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_MEASURED_CEILING,
  WASM_SIZE_MB,
  WILD_ADVERSARIAL_PROBES,
} from "../models/jina-reranker-v1-turbo-en/turbo-core.mjs";
import {
  JinaEmbedStageClient,
  TurboRerankerClient,
} from "../models/jina-reranker-v1-turbo-en/turbo.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/jina-reranker-v1-turbo-en");

// Exact STAGE_PATTERNS & NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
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

test("sigmoid, softmaxShares, countNonFinite, rankScoredPassages, MRR@5/nDCG@5, and Spearman shifts are exact", () => {
  assert.ok(Math.abs(sigmoid(0) - 0.5) < 1e-12);
  assert.ok(sigmoid(500) <= 1 && sigmoid(500) > 0.9999);
  assert.ok(sigmoid(-500) >= 0 && sigmoid(-500) < 1e-12);
  assert.equal(countNonFinite([0.1, NaN, Infinity, -Infinity]), 3);
  assert.equal(countNonFinite([0.1, -0.2, 0]), 0);

  const shares = softmaxShares([2.0, 0.0, -2.0]);
  assert.ok(Math.abs(shares.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  assert.ok(shares[0] > shares[1] && shares[1] > shares[2]);

  const rankedOut = rankScoredPassages(
    "quorum fencing",
    [
      { id: "D1", title: "Irrelevant", text: "cdn cache purge", relevant: false },
      { id: "D2", title: "Fencing", text: "quorum fencing epoch", relevant: true },
      { id: "D3", title: "Minority", text: "read-only partition", relevant: true },
    ],
    [-1.5, 3.2, 0.8],
    [12, 18, 15],
  );
  assert.equal(rankedOut.nanCount, 0);
  assert.equal(rankedOut.ranked[0].id, "D2");
  assert.equal(rankedOut.ranked[0].rank, 1);
  assert.equal(rankedOut.ranked[0].rankDelta, 1);
  assert.ok(Math.abs(rankedOut.top1MarginVs2 - 2.4) < 1e-9);

  const metrics = computeRetrievalMetrics(rankedOut.ranked, null, 5);
  assert.equal(metrics.top1Hit, true);
  assert.equal(metrics.mrr, 1);
  assert.equal(metrics.ndcg, 1);

  const missedTop = computeRetrievalMetrics(
    [
      { id: "A", relevant: false },
      { id: "B", relevant: true },
    ],
    null,
    5,
  );
  assert.equal(missedTop.top1Hit, false);
  assert.equal(missedTop.mrr, 0.5);

  const shortlist = [
    { index: 0, rank: 1, score: 0.82, item: { id: "A", title: "Doc A", relevant: false } },
    { index: 1, rank: 2, score: 0.77, item: { id: "B", title: "Doc B", relevant: true } },
  ];
  const shifts = computeSpearmanAndShifts(shortlist, [
    { idx: 1, logit: 2.8, prob: sigmoid(2.8), tokens: 42 },
    { idx: 0, logit: -0.9, prob: sigmoid(-0.9), tokens: 38 },
  ]);
  assert.equal(shifts.top1Changed, true);
  assert.equal(shifts.rows[0].id, "B");
  assert.equal(shifts.rows[0].rankDelta, 1);
  assert.equal(shifts.spearman, -1);

  const needleDoc = buildNeedleContext(["S1.", "S2.", "S3.", "S4."], "NEEDLE.", 0.75);
  assert.ok(needleDoc.text.includes("NEEDLE."));
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  const embRanked = rankByEmbedding([1, 0], [[0, 1], [0.9, 0.435]], [{ id: "X" }, { id: "Y" }]);
  assert.equal(embRanked[0].item.id, "Y");
});

test("parseRfc4180Csv, parseUploadedPassages, parseUploadedEvalCorpus, formula-safe CSV, and JSON export", () => {
  const raggedCsv = [
    "query,id,title,text,relevant",
    '"How to rotate?","R1","Rotation, ""Dual""","Line 1\nLine 2",true',
    '"How to rotate?","R2","Short row"',
    '"How to rotate?","R3","Third","Final, with comma",false,extraCol',
  ].join("\r\n");

  const rows = parseRfc4180Csv(raggedCsv);
  assert.equal(rows.length, 4);
  assert.equal(rows[1][2], 'Rotation, "Dual"');
  assert.equal(rows[1][3], "Line 1\nLine 2");
  assert.equal(rows[2].length, 3);

  const uploaded = parseUploadedPassages(raggedCsv, "corpus.csv");
  assert.equal(uploaded.query, "How to rotate?");
  assert.equal(uploaded.items.length, 3);
  assert.equal(uploaded.items[0].relevant, true);
  assert.equal(uploaded.items[1].text, "Short row");

  const evalCases = parseUploadedEvalCorpus(raggedCsv, "eval.csv");
  assert.equal(evalCases.length, 1);
  assert.equal(evalCases[0].passages.length, 3);
  assert.equal(evalCases[0].passages[0].relevant, true);

  const jsonEval = parseUploadedEvalCorpus(
    JSON.stringify([
      {
        id: "Q1",
        query: "Test query?",
        passages: [{ id: "P1", title: "A", text: "Body A", relevant: true }, "Body B"],
      },
    ]),
    "eval.json",
  );
  assert.equal(jsonEval.length, 1);
  assert.equal(jsonEval[0].passages[0].relevant, true);
  assert.throws(() => parseUploadedPassages("", "empty.csv"), /no rows/i);

  // OWASP formula-safe escaping per /^[ \t\r\n]*[=+\-@\t\r]/
  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t+1"), "'\t+1");
  assert.equal(escapeCsvCell(" -2"), "' -2");
  assert.equal(escapeCsvCell("@user"), "'@user");
  assert.equal(escapeCsvCell("\rformula"), '"\'\rformula"');
  assert.equal(escapeCsvCell('a, "b"'), '"a, ""b"""');

  assert.equal(formatExportCsv([], ["rank", "logit"]), "rank,logit\r\n");
  assert.match(
    formatExportCsv([{ a: " =1+1", b: "ok, yes" }], ["a", "b"]),
    /^a,b\r\n' =1\+1,"ok, yes"\r\n$/,
  );

  const exported = JSON.parse(formatExportJson({ query: "test" }));
  assert.equal(exported.upstreamModel, UPSTREAM_MODEL);
  assert.equal(exported.onnxRepo, ONNX_REPO);
  assert.equal(exported.task, "text-ranking");
  assert.equal(exported.sizeMB, 38.30);
});

test("metadata constants and presets match grounded HF model card and config", () => {
  assert.equal(UPSTREAM_MODEL, "jinaai/jina-reranker-v1-turbo-en");
  assert.equal(ONNX_REPO, "jinaai/jina-reranker-v1-turbo-en");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(TASK, "text-ranking");
  assert.equal(LICENSE, "apache-2.0");
  assert.match(ARCHITECTURE, /6 layers, 12 heads/);
  assert.equal(PARAM_COUNT_M, 37.8);
  assert.equal(NUM_LAYERS, 6);
  assert.equal(NUM_HEADS, 12);
  assert.equal(HIDDEN_SIZE, 384);
  assert.equal(INTERMEDIATE_SIZE, 1536);
  assert.equal(VOCAB_SIZE, 61056);
  assert.equal(MAX_CONTEXT_TOKENS, 8192);
  assert.equal(WASM_MEASURED_CEILING, 4096);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_BYTES, 38_295_104);
  assert.equal(WASM_SIZE_MB, 38.30);
  assert.equal(STAGE1_MODEL, "Xenova/jina-embeddings-v2-small-en");
  assert.equal(STAGE1_DTYPE, "q8");
  assert.equal(STAGE1_SIZE_MB, 32.77);
  assert.equal(COMBINED_PIPELINE_MB, 71.1);

  assert.equal(OVERVIEW_PRESETS.length, 4);
  assert.ok(BASICS_PRESETS.length >= 2);
  assert.ok(PRACTICAL_EVAL_PRESETS.length >= 2);
  assert.equal(WILD_ADVERSARIAL_PROBES.length, 6);
  assert.ok(MULTIMODEL_PRESETS.length >= 2);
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

test("TurboRerankerClient and JinaEmbedStageClient enforce FIFO, coalesced load(), identity guards, and err.isDisposed", async () => {
  const tSpawned = [];
  const client = new TurboRerankerClient({
    workerFactory: () => {
      const w = createFakeWorker();
      tSpawned.push(w);
      return w;
    },
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(tSpawned.length, 1);
  assert.equal(tSpawned[0].posted.filter((m) => m.type === "load").length, 1);

  tSpawned[0].emit("message", { data: { type: "error", id: null, message: "Load error" } });
  await assert.rejects(l1, /Load error/);
  await assert.rejects(l2, /Load error/);
  assert.equal(tSpawned[0].terminated, true);

  const retry = client.load();
  assert.equal(tSpawned.length, 2);
  tSpawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 38.30, maxContextTokens: 8192 },
  });
  const info = await retry;
  assert.equal(info.sizeMB, 38.30);

  // Stale worker #1 error ignored
  tSpawned[0].emit("error", { message: "stale" });
  assert.equal(client.ready, true);

  // Strict outbound FIFO
  const r1 = client.rerank("q1", ["a", "b"]);
  const r2 = client.rerank("q2", ["c"]);
  const runs = tSpawned[1].posted.filter((m) => m.type === "run");
  assert.equal(runs.length, 1);

  tSpawned[1].emit("message", {
    data: {
      type: "result",
      id: runs[0].id,
      query: "q1",
      results: [],
      ranked: [],
      nanCount: 0,
      ms: 21,
    },
  });
  const res1 = await r1;
  assert.equal(res1.ms, 21);

  const r3 = client.rerank("q3", ["d"]);
  client.dispose("Released");
  await assert.rejects(r2, (err) => err.isDisposed === true);
  await assert.rejects(r3, (err) => err.isDisposed === true);
  assert.equal(tSpawned[1].terminated, true);

  // Stage 1 JinaEmbedStageClient lifecycle
  const eSpawned = [];
  const embedder = new JinaEmbedStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      eSpawned.push(w);
      return w;
    },
  });
  const el = embedder.load();
  eSpawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 32.77, dim: 512 },
  });
  await el;
  const em1 = embedder.embed(["a"]);
  const em2 = embedder.embed(["b"]);
  assert.equal(eSpawned[0].posted.filter((m) => m.type === "embed").length, 1);
  embedder.dispose("Released");
  await assert.rejects(em1, (err) => err.isDisposed === true);
  await assert.rejects(em2, (err) => err.isDisposed === true);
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
    ["Xenova/jina-embeddings-v2-small-en", "jinaai/jina-reranker-v1-turbo-en"],
  );

  // Zero raw hex in turbo.js and turbo-core.mjs
  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "turbo.js"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );
  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "turbo-core.mjs"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );

  // Worker invariants
  const wSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(wSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.ok(wSrc.includes('"jinaai/jina-reranker-v1-turbo-en"'));
  assert.match(wSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(wSrc, /const reqDispose = disposeEpoch/);
  assert.match(wSrc, /cancelledByEpoch/);
  assert.match(wSrc, /dispose\?\.\(\)/);
  assert.match(wSrc, /AutoTokenizer\.from_pretrained/);
  assert.match(wSrc, /AutoModelForSequenceClassification\.from_pretrained/);
  const disposeBody = wSrc.match(/async function disposeLoaded\(\)\s*\{[\s\S]*?\n\}/)?.[0] || "";
  assert.doesNotMatch(disposeBody, /disposeEpoch\s*\+=/);

  // Check exact Show-the-code function boundaries
  const workerLines = wSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "turbo-core.mjs"), "utf8").split("\n");

  const routes = [
    {
      rel: "models/jina-reranker-v1-turbo-en/index.html",
      canonical: "https://webai.show/models/jina-reranker-v1-turbo-en/",
    },
    {
      rel: "models/jina-reranker-v1-turbo-en/basics/index.html",
      canonical: "https://webai.show/models/jina-reranker-v1-turbo-en/basics/",
    },
    {
      rel: "models/jina-reranker-v1-turbo-en/practical/index.html",
      canonical: "https://webai.show/models/jina-reranker-v1-turbo-en/practical/",
    },
    {
      rel: "models/jina-reranker-v1-turbo-en/wild/index.html",
      canonical: "https://webai.show/models/jina-reranker-v1-turbo-en/wild/",
    },
    {
      rel: "models/jina-reranker-v1-turbo-en/multi-model/index.html",
      canonical: "https://webai.show/models/jina-reranker-v1-turbo-en/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    const dir = path.dirname(path.join(ROOT, rel));
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main\s+id="content"\s+tabindex="-1">/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /class="crumbs"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"jinaai\/jina-reranker-v1-turbo-en"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /min-block-size:\s*44px/);
    assert.match(html, /min-inline-size:\s*44px/);
    assert.match(html, /footer\.byline a/);
    assert.match(html, /\.crumbs a/);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> has raw hex`);
    }

    const panels = [
      ...html.matchAll(
        /<details[\s\S]*?class="show-code"[\s\S]*?data-src="([^"]+)"[\s\S]*?data-lines="(\d+)-(\d+)"[\s\S]*?>\s*<summary>/g,
      ),
    ];
    assert.ok(
      panels.length >= 2,
      `${rel} must expose >=2 Show-the-code panels with explicit <summary>`,
    );
    for (const m of panels) {
      const target = path.resolve(dir, m[1]);
      const lines = target.endsWith("worker.js") ? workerLines : coreLines;
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?function\s+\w+\(/,
        `${rel} ${m[1]}:${start} must open a function`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${m[1]}:${end} must close with '}'`);
    }
  }

  // Practical guards
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /uploadSeq/);
  assert.match(practicalHtml, /readingFile/);
  assert.match(practicalHtml, /hasInputError/);
  assert.match(practicalHtml, /id="cancelBtn"/);
  assert.doesNotMatch(practicalHtml, /id="fileUpload"[^>]*class="[^"]*sr-only/);

  // Multi-model checks
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = multiHtml.indexOf("<div data-model-pack></div>");
  const loadersPos = multiHtml.indexOf('class="mm-loaders"');
  assert.ok(
    packPos > 0 && loadersPos > packPos,
    "<div data-model-pack></div> must mount above stage cards",
  );
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.equal([...multiHtml.matchAll(/group:\s*false/g)].length, 2);
  assert.match(multiHtml, /label:\s*"Jina v2 Small EN"/);
  assert.match(multiHtml, /label:\s*"Jina Reranker v1 Turbo EN"/);
  assert.match(multiHtml, /createModelPack\(/);
  assert.match(multiHtml, /modelId:\s*"Xenova\/jina-embeddings-v2-small-en"/);
  assert.match(multiHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /let s2ReleasedAt = -Infinity;/);

  // Schemas: conformance.json + optional _questions.json
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  assert.equal(conf.identity.hfId, "jinaai/jina-reranker-v1-turbo-en");
  assert.equal(conf.identity.task, "text-ranking");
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
