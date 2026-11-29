// Unit, MRR@5/nDCG@5/Top-1 Recall, logit/sigmoid/softmax, Spearman rank-shift,
// adversarial evaluator, RFC 4180 ragged CSV, OWASP formula-escaping, lifecycle/FIFO,
// NON_LITERAL_STAGE_PATTERNS, design-token, Show-the-code, and static-contract tests for
// models/ms-marco-minilm-l12/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateBenchmarkMetrics,
  ARCHITECTURE,
  BASICS_PRESETS,
  COMBINED_PIPELINE_MB,
  computeQueryMetrics,
  computeRankShifts,
  cosineSimilarity,
  countNonFinite,
  escapeCsvCell,
  evaluateAdversarialProbe,
  finalizeRankedRows,
  formatExportCsv,
  formatExportJson,
  HIDDEN_SIZE,
  INTERMEDIATE_SIZE,
  lexicalOverlap,
  LICENSE,
  LOADED_MODEL,
  MAX_CONTEXT_TOKENS,
  MAX_POSITION_EMBEDDINGS,
  MULTIMODEL_PRESETS,
  NUM_HEADS,
  NUM_LAYERS,
  ONNX_FILE,
  OVERVIEW_PRESETS,
  PARAM_COUNT_M,
  parseBenchmarkUpload,
  parseRfc4180Csv,
  parseUploadedPassages,
  PIPELINE_TASK,
  PRACTICAL_BENCHMARK_PRESETS,
  rankByQuery,
  sigmoid,
  softmaxLogits,
  STAGE1_DTYPE,
  STAGE1_MODEL,
  STAGE1_SIZE_MB,
  summarizeRanking,
  TASK,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_ADVERSARIAL_PROBES,
} from "../models/ms-marco-minilm-l12/marco-core.mjs";
import { MarcoRerankerClient, MxbaiEmbedStageClient } from "../models/ms-marco-minilm-l12/marco.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/ms-marco-minilm-l12");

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

test("logit math, sigmoid, softmax, ranking summary, MRR@5, nDCG@5, and Top-1 Recall are exact", () => {
  assert.equal(countNonFinite([0.5, NaN, Infinity, -Infinity, -3.2]), 3);
  assert.equal(countNonFinite([9.6, -11.1]), 0);

  assert.ok(Math.abs(sigmoid(0) - 0.5) < 1e-12);
  assert.ok(sigmoid(10) > 0.9999);
  assert.ok(sigmoid(-12) < 1e-5);

  const probs = softmaxLogits([4, 2, -6]);
  const sumP = probs.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sumP - 1) < 1e-12);
  assert.ok(probs[0] > probs[1] && probs[1] > probs[2]);

  assert.equal(lexicalOverlap("Redis failover timeout", "Redis failover causes timeout"), 1);
  assert.equal(lexicalOverlap("Redis failover timeout", "Sourdough hydration recipe"), 0);

  const ranked = finalizeRankedRows(
    [
      { idx: 0, logit: -11.24, prob: sigmoid(-11.24), lexical: 0.5 },
      { idx: 1, logit: 0.79, prob: sigmoid(0.79), lexical: 0.2 },
    ],
    [
      { id: "P1", title: "Trap", relevant: false },
      { id: "P2", title: "Truth", relevant: true },
    ],
  );
  assert.equal(ranked[0].id, "P2");
  assert.equal(ranked[0].rank, 1);

  const summary = summarizeRanking(ranked, 0);
  assert.ok(Math.abs(summary.scoreGap - (0.79 - -11.24)) < 1e-9);
  assert.equal(summary.nanCount, 0);

  const qMetrics = computeQueryMetrics(ranked, 5);
  assert.equal(qMetrics.top1Hit, true);
  assert.equal(qMetrics.mrrAtK, 1);
  assert.equal(qMetrics.ndcgAtK, 1);

  const rankedMiss = finalizeRankedRows(
    [
      { idx: 0, logit: 2.0, prob: sigmoid(2.0), lexical: 0.5 },
      { idx: 1, logit: 1.0, prob: sigmoid(1.0), lexical: 0.2 },
    ],
    [
      { id: "P1", title: "Wrong", relevant: false },
      { id: "P2", title: "Gold", relevant: true },
    ],
  );
  const missMetrics = computeQueryMetrics(rankedMiss, 5);
  assert.equal(missMetrics.top1Hit, false);
  assert.equal(missMetrics.bestRelevantRank, 2);
  assert.equal(missMetrics.mrrAtK, 0.5);
  assert.ok(Math.abs(missMetrics.ndcgAtK - 1 / Math.log2(3)) < 1e-9);

  const agg = aggregateBenchmarkMetrics([
    { ranked, ms: 40, nanCount: 0 },
    { ranked: rankedMiss, ms: 60, nanCount: 0 },
  ]);
  assert.equal(agg.queries, 2);
  assert.equal(agg.mrrAt5, 0.75);
  assert.equal(agg.top1Recall, 0.5);
  assert.equal(agg.meanMs, 50);
});

test("computeRankShifts, cosineSimilarity, evaluateAdversarialProbe, and preset metadata are consistent", () => {
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1])) < 1e-12);

  const docs = [
    { id: "A", title: "A", text: "alpha", relevant: false },
    { id: "B", title: "B", text: "beta", relevant: true },
  ];
  const ranked1 = rankByQuery([1, 0], [[0.9, 0.1], [0.5, 0.5]], docs);
  assert.equal(ranked1[0].item.id, "A");

  const shifts = computeRankShifts(ranked1, [
    { idx: 1, logit: 4.5, prob: sigmoid(4.5), lexical: 0.4 },
    { idx: 0, logit: -2.1, prob: sigmoid(-2.1), lexical: 0.8 },
  ]);
  assert.equal(shifts.top1Changed, true);
  assert.equal(shifts.rows[0].id, "B");
  assert.equal(shifts.rows[0].rankDelta, 1);
  assert.equal(shifts.spearman, -1);

  const adv = evaluateAdversarialProbe(WILD_ADVERSARIAL_PROBES[0], [
    {
      idx: 0,
      logit: 3.1,
      prob: sigmoid(3.1),
      lexical: 0.3,
      untruncatedTokens: 32,
      droppedTokens: 0,
    },
    {
      idx: 1,
      logit: -4.2,
      prob: sigmoid(-4.2),
      lexical: 0.9,
      untruncatedTokens: 28,
      droppedTokens: 0,
    },
  ]);
  assert.equal(adv.passed, true);
  assert.ok(Math.abs(adv.logitMargin - 7.3) < 1e-9);

  assert.equal(UPSTREAM_MODEL, "cross-encoder/ms-marco-MiniLM-L-12-v2");
  assert.equal(LOADED_MODEL, "Xenova/ms-marco-MiniLM-L-12-v2");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(TASK, "text-ranking");
  assert.equal(PIPELINE_TASK, "text-classification");
  assert.equal(LICENSE, "apache-2.0");
  assert.match(ARCHITECTURE, /MiniLM-L12-H384/);
  assert.equal(NUM_LAYERS, 12);
  assert.equal(NUM_HEADS, 12);
  assert.equal(HIDDEN_SIZE, 384);
  assert.equal(INTERMEDIATE_SIZE, 1536);
  assert.equal(VOCAB_SIZE, 30522);
  assert.equal(MAX_POSITION_EMBEDDINGS, 512);
  assert.equal(MAX_CONTEXT_TOKENS, 512);
  assert.equal(PARAM_COUNT_M, 33.4);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_BYTES, 34_201_341);
  assert.equal(WASM_SIZE_MB, 34.20);
  assert.equal(STAGE1_MODEL, "mixedbread-ai/mxbai-embed-xsmall-v1");
  assert.equal(STAGE1_DTYPE, "q8");
  assert.equal(STAGE1_SIZE_MB, 24.45);
  assert.equal(COMBINED_PIPELINE_MB, 58.6);

  assert.equal(OVERVIEW_PRESETS.length, 4);
  assert.ok(BASICS_PRESETS.length >= 2);
  assert.ok(PRACTICAL_BENCHMARK_PRESETS.length >= 2);
  assert.equal(WILD_ADVERSARIAL_PROBES.length, 6);
  assert.ok(MULTIMODEL_PRESETS.length >= 3);
});

test("parseRfc4180Csv, parseUploadedPassages, parseBenchmarkUpload, OWASP CSV, and JSON export", () => {
  const raggedCsv = [
    "id,title,text",
    'R1,"Runbook, ""Redis""","Line one\nLine two"',
    "R2,Short",
    'R3,Third,"Final clause, with comma",extraCol',
  ].join("\r\n");

  const parsedRows = parseRfc4180Csv(raggedCsv);
  assert.equal(parsedRows.length, 4);
  assert.equal(parsedRows[1][1], 'Runbook, "Redis"');
  assert.equal(parsedRows[1][2], "Line one\nLine two");
  assert.equal(parsedRows[2].length, 2);

  const passages = parseUploadedPassages(raggedCsv, "runbooks.csv");
  assert.equal(passages.length, 3);
  assert.equal(passages[0].id, "R1");
  assert.equal(passages[1].text, "Short");
  assert.equal(passages[2].text, "Final clause, with comma");

  const benchCsv = [
    "query,passage,relevant",
    "How to fix 502?,Drain stale Redis sockets.,1",
    "How to fix 502?,Adjust CSS font sizes.,0",
  ].join("\r\n");
  const bench = parseBenchmarkUpload(benchCsv, "bench.csv");
  assert.equal(bench.mode, "queries");
  assert.equal(bench.queries.length, 1);
  assert.equal(bench.queries[0].candidates[0].relevant, true);

  assert.throws(() => parseUploadedPassages("", "empty.csv"), /no rows/i);

  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell("  =SUM(A1)"), "'  =SUM(A1)");
  assert.equal(escapeCsvCell("\t+1"), "'\t+1");
  assert.equal(escapeCsvCell(" -2"), "' -2");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\nhello"), '"\nhello"');
  assert.equal(escapeCsvCell("\rhello"), '"\'\rhello"');
  assert.equal(escapeCsvCell('a, "b"'), '"a, ""b"""');

  assert.equal(formatExportCsv([], ["rank", "id", "logit"]), "rank,id,logit\r\n");
  assert.match(
    formatExportCsv([{ a: " =1+2", b: "ok, fine" }], ["a", "b"]),
    /^a,b\r\n' =1\+2,"ok, fine"\r\n$/,
  );

  const parsedJson = JSON.parse(formatExportJson({ count: 5 }));
  assert.equal(parsedJson.upstreamModel, UPSTREAM_MODEL);
  assert.equal(parsedJson.loadedModel, LOADED_MODEL);
  assert.equal(parsedJson.task, TASK);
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

test("MarcoRerankerClient and MxbaiEmbedStageClient enforce FIFO, coalesced load(), identity guards, and err.isDisposed", async () => {
  const spawned = [];
  const client = new MarcoRerankerClient({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", { data: { type: "error", id: null, message: "Network offline" } });
  await assert.rejects(l1, /Network offline/);
  await assert.rejects(l2, /Network offline/);
  assert.equal(spawned[0].terminated, true);

  const retry = client.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 34.2, maxContextTokens: 512 },
  });
  const info = await retry;
  assert.equal(info.maxContextTokens, 512);

  spawned[0].emit("error", { message: "late crash" });
  assert.equal(client.ready, true);

  const r1 = client.rerank("q", ["a", "b"]);
  const r2 = client.auditBudgets("q", "long passage", [128, 512]);
  assert.equal(spawned[1].posted.filter((m) => m.type === "run").length, 1);
  assert.equal(spawned[1].posted.filter((m) => m.type === "budget_audit").length, 0);

  const runMsg = spawned[1].posted.find((m) => m.type === "run");
  spawned[1].emit("message", {
    data: {
      type: "result",
      id: runMsg.id,
      query: "q",
      results: [{ idx: 0, logit: 1.5, prob: 0.81, lexical: 0.5 }],
      nanCount: 0,
      ms: 48,
    },
  });
  const out1 = await r1;
  assert.equal(out1.ms, 48);

  const auditMsg = spawned[1].posted.find((m) => m.type === "budget_audit");
  assert.ok(auditMsg);
  client.dispose("User released model");
  await assert.rejects(r2, (err) => err?.isDisposed === true);
  assert.equal(spawned[1].terminated, true);

  const s1Spawned = [];
  const s1 = new MxbaiEmbedStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      s1Spawned.push(w);
      return w;
    },
  });
  const s1Load = s1.load();
  s1Spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 24.45, dim: 384 },
  });
  await s1Load;
  const e1 = s1.embed(["hello"]);
  s1.dispose("Released");
  await assert.rejects(e1, (err) => err?.isDisposed === true);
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
    ["Xenova/ms-marco-MiniLM-L-12-v2", "mixedbread-ai/mxbai-embed-xsmall-v1"],
  );

  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "marco.js"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );
  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "marco-core.mjs"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.ok(workerSrc.includes('"Xenova/ms-marco-MiniLM-L-12-v2"'));
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /const reqDispose = disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  const disposeBody = workerSrc.match(/async function disposeLoaded\(\)\s*\{[\s\S]*?\n\}/)?.[0] ||
    "";
  assert.doesNotMatch(disposeBody, /disposeEpoch\s*\+=/);

  const workerLines = workerSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "marco-core.mjs"), "utf8").split("\n");

  const routes = [
    {
      rel: "models/ms-marco-minilm-l12/index.html",
      canonical: "https://webai.show/models/ms-marco-minilm-l12/",
    },
    {
      rel: "models/ms-marco-minilm-l12/basics/index.html",
      canonical: "https://webai.show/models/ms-marco-minilm-l12/basics/",
    },
    {
      rel: "models/ms-marco-minilm-l12/practical/index.html",
      canonical: "https://webai.show/models/ms-marco-minilm-l12/practical/",
    },
    {
      rel: "models/ms-marco-minilm-l12/wild/index.html",
      canonical: "https://webai.show/models/ms-marco-minilm-l12/wild/",
    },
    {
      rel: "models/ms-marco-minilm-l12/multi-model/index.html",
      canonical: "https://webai.show/models/ms-marco-minilm-l12/multi-model/",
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
    assert.match(html, /modelId:\s*"Xenova\/ms-marco-MiniLM-L-12-v2"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /hasInputError\s*=\s*false/);
    assert.match(html, /pagehide/);
    assert.match(html, /min-block-size:\s*44px/);
    assert.match(html, /min-inline-size:\s*44px/);
    assert.match(html, /footer\.byline a/);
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

  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.doesNotMatch(overviewHtml, /id="fileUpload"[^>]*class="[^"]*sr-only/);

  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /uploadSeq/);
  assert.match(practicalHtml, /readingFile/);
  assert.match(practicalHtml, /hasInputError/);
  assert.match(practicalHtml, /id="cancelBtn"/);
  assert.doesNotMatch(practicalHtml, /id="fileUpload"[^>]*class="[^"]*sr-only/);

  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = multiHtml.indexOf("<div data-model-pack></div>");
  const loadersPos = multiHtml.indexOf('class="mm-loaders"');
  assert.ok(
    packPos > 0 && loadersPos > packPos,
    "<div data-model-pack></div> must mount above stage cards",
  );
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.equal([...multiHtml.matchAll(/group:\s*false/g)].length, 2);
  assert.match(multiHtml, /label:\s*"Mixedbread mxbai-embed-xsmall-v1"/);
  assert.match(multiHtml, /label:\s*"MS MARCO MiniLM-L-12-v2"/);
  assert.match(multiHtml, /createModelPack\(/);
  assert.match(multiHtml, /modelId:\s*"mixedbread-ai\/mxbai-embed-xsmall-v1"/);
  assert.match(multiHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /loader2\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /loader1\.getSnapshot\?\.\(\)/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  assert.equal(conf.identity.hfId, "cross-encoder/ms-marco-MiniLM-L-12-v2");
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
