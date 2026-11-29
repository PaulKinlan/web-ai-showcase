// Unit, BPE/logit/entropy/branching/repetition diagnostics, ragged CSV & JSONL parsing,
// OWASP formula-safe export, mocked FIFO/lifecycle worker clients, NON_LITERAL_STAGE_PATTERNS,
// and static-contract tests for models/opt-125m/ (facebook/opt-125m -> Xenova/opt-125m).

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  ACTIVATION_FN,
  analyzeRepetition,
  ARCHITECTURE,
  BASICS_CONTEXT_PAIRS,
  BASICS_DECODING_PRESETS,
  BOS_TOKEN,
  BOS_TOKEN_ID,
  calcTokensPerSec,
  clampMaxNewTokens,
  clampRepetitionPenalty,
  clampTemperature,
  clampTopK,
  classifyBpePieces,
  COMBINED_MULTI_MB,
  COMMERCIAL_USE,
  computeBranchingFactor,
  computeEntropyBits,
  computeTokenStats,
  computeTopKFromLogits,
  CONFIG_BYTES,
  DEBERTA_BYTES,
  DEBERTA_LICENSE,
  DEBERTA_ONNX_REPO,
  DEBERTA_SIZE_MB,
  DEFAULT_AUDIT_LABELS,
  detectPromptColumnIndex,
  DEVICE,
  DTYPE,
  EOS_TOKEN,
  EOS_TOKEN_ID,
  escapeCsvCell,
  FFN_DIM,
  formatBatchMarkdown,
  formatBpeTokenDisplay,
  formatCsvMatrix,
  formatDurationMs,
  formatExportCsv,
  formatExportJson,
  GEN_CONFIG_BYTES,
  HIDDEN_SIZE,
  LICENSE_NAME,
  LICENSE_TAG,
  mapNliDistribution,
  MAX_POSITION_EMBEDDINGS,
  MODEL_SIZE_MB,
  MODEL_TYPE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  NUM_HEADS,
  NUM_LAYERS,
  ONNX_BYTES,
  ONNX_FILE,
  ONNX_REPO,
  ONNX_SIZE_MB,
  OVERVIEW_PRESETS,
  PAD_TOKEN,
  PAD_TOKEN_ID,
  PARAMS_MILLIONS,
  parseCsvRows,
  parseJsonBatch,
  parsePlainLines,
  PRACTICAL_STARTER_MODES,
  Q8_INT8_BYTES,
  Q8_INT8_FILE,
  TASK,
  TOK_CONFIG_BYTES,
  TOKENIZER_JSON_BYTES,
  TOTAL_DOWNLOAD_BYTES,
  UNK_TOKEN_ID,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WILD_PROBES,
} from "../models/opt-125m/opt-core.mjs";
import { Opt125mEngine, ZeroShotStageClient } from "../models/opt-125m/opt.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "opt-125m");

// ── 1. Grounded Model Metadata & Presets ─────────────────────────────────────

test("model metadata matches live facebook/opt-125m, Xenova/opt-125m, and Stage 2 DeBERTa-v3", () => {
  assert.equal(UPSTREAM_MODEL, "facebook/opt-125m");
  assert.equal(ONNX_REPO, "Xenova/opt-125m");
  assert.equal(TASK, "text-generation");
  assert.equal(ARCHITECTURE, "OPTForCausalLM");
  assert.equal(MODEL_TYPE, "opt");
  assert.equal(LICENSE_TAG, "other");
  assert.equal(COMMERCIAL_USE, false);
  assert.match(LICENSE_NAME, /Non-Commercial/);
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q4");

  assert.equal(PARAMS_MILLIONS, 125);
  assert.equal(NUM_LAYERS, 12);
  assert.equal(HIDDEN_SIZE, 768);
  assert.equal(FFN_DIM, 3072);
  assert.equal(NUM_HEADS, 12);
  assert.equal(MAX_POSITION_EMBEDDINGS, 2048);
  assert.equal(VOCAB_SIZE, 50272);
  assert.equal(ACTIVATION_FN, "relu");
  assert.equal(BOS_TOKEN, "</s>");
  assert.equal(EOS_TOKEN, "</s>");
  assert.equal(PAD_TOKEN, "<pad>");
  assert.equal(BOS_TOKEN_ID, 2);
  assert.equal(EOS_TOKEN_ID, 2);
  assert.equal(PAD_TOKEN_ID, 1);
  assert.equal(UNK_TOKEN_ID, 2);

  assert.equal(ONNX_FILE, "onnx/model_q4.onnx");
  assert.equal(ONNX_BYTES, 406_079_335);
  assert.equal(Q8_INT8_FILE, "onnx/model_int8.onnx");
  assert.equal(Q8_INT8_BYTES, 126_660_547);
  assert.equal(TOKENIZER_JSON_BYTES, 2_108_630);
  assert.equal(CONFIG_BYTES, 724);
  assert.equal(GEN_CONFIG_BYTES, 137);
  assert.equal(TOK_CONFIG_BYTES, 870);
  assert.equal(TOTAL_DOWNLOAD_BYTES, 408_189_696);
  assert.equal(ONNX_SIZE_MB, 406.08);
  assert.equal(MODEL_SIZE_MB, 408.19);

  assert.equal(DEBERTA_ONNX_REPO, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(DEBERTA_BYTES, 87_246_587);
  assert.equal(DEBERTA_SIZE_MB, 87.25);
  assert.equal(DEBERTA_LICENSE, "MIT");
  assert.equal(COMBINED_MULTI_MB, 495.44);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_DECODING_PRESETS.length, 4);
  assert.equal(BASICS_CONTEXT_PAIRS.length, 4);
  assert.equal(PRACTICAL_STARTER_MODES.length, 4);
  assert.equal(WILD_PROBES.length, 7);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
  assert.equal(DEFAULT_AUDIT_LABELS.length, 5);

  assert.equal(clampMaxNewTokens(2), 8);
  assert.equal(clampMaxNewTokens(999), 160);
  assert.equal(clampTemperature(-1), 0);
  assert.equal(clampTemperature(3.5), 1.5);
  assert.equal(clampTopK(0), 1);
  assert.equal(clampTopK(500), 100);
  assert.equal(clampRepetitionPenalty(0.5), 1.0);
  assert.equal(clampRepetitionPenalty(2.5), 1.5);
  assert.equal(calcTokensPerSec(40, 1000), 40);
  assert.equal(formatDurationMs(420), "420 ms");
  assert.equal(formatDurationMs(1350), "1.35 s");
});

// ── 2. BPE Token Inspector, Softmax/Entropy/Branching & Repetition Detector ──

test("classifyBpePieces, computeTopKFromLogits, branching factor, and analyzeRepetition work cleanly", () => {
  const bpe = classifyBpePieces(
    ["</s>", "Hello", "\u0120world", "ing", "\u010A", "<pad>"],
    [2, 31414, 232, 154, 50118, 1],
    ["</s>", "Hello", " world", "ing", "\n", "<pad>"],
    3,
  );
  assert.equal(bpe.totalTokens, 6);
  assert.equal(bpe.promptTokens, 3);
  assert.equal(bpe.generatedTokens, 3);
  assert.equal(bpe.specialCount, 2);
  assert.equal(bpe.spaceWordCount, 1);
  assert.equal(bpe.continuationCount, 2);
  assert.equal(bpe.newlineCount, 1);
  assert.equal(bpe.pieces[0].kind, "special");
  assert.equal(bpe.pieces[2].display, "Ġworld");
  assert.equal(bpe.pieces[2].kind, "space-word");
  assert.equal(bpe.pieces[3].kind, "continuation");
  assert.equal(bpe.pieces[4].display, "Ċ");
  assert.equal(bpe.pieces[4].kind, "newline");
  assert.equal(bpe.pieces[5].kind, "special");
  assert.equal(formatBpeTokenDisplay("", " a\nb"), "ĠaĊb");

  assert.ok(Math.abs(computeEntropyBits([0.5, 0.5]) - 1.0) < 1e-9);
  assert.equal(computeBranchingFactor(1.0), 2);
  assert.equal(computeBranchingFactor(2.0), 4);

  const logits = new Float32Array([1.0, 6.0, Number.NaN, 2.0, 5.0]);
  const topRes = computeTopKFromLogits(logits, 3, {
    temperature: 1.0,
    decodeToken: (i) => `t${i}`,
    formatPiece: (i) => (i === 1 ? "\u0120best" : `t${i}`),
    includeProbs: true,
  });
  assert.equal(topRes.totalVocab, 5);
  assert.equal(topRes.nanCount, 1);
  assert.equal(topRes.topK.length, 3);
  assert.equal(topRes.topK[0].display, "Ġbest");
  assert.ok(topRes.branchingFactor >= 1);

  const stats = computeTokenStats({
    tokenCount: 11,
    ttftMs: 120,
    totalMs: 1120,
    tokenTimestamps: [120, 220, 320, 420, 520, 620, 720, 820, 920, 1020, 1120],
  });
  assert.equal(stats.tokens, 11);
  assert.equal(stats.ttftMs, 120);
  assert.equal(stats.decodeTokensPerSec, 10);
  assert.equal(stats.medianItlMs, 100);

  const loop = analyzeRepetition("one two three one two three one two three one two three");
  assert.equal(loop.isDegenerateLoop, true);
  assert.ok(loop.repeatedTrigramRatio > 0.5);
  assert.equal(loop.topRepeatedTrigram, "one two three");
});

// ── 3. Ragged CSV, JSONL, OWASP Formula Neutralization & Exports ─────────────

test("parsers (incl. JSONL & ragged CSV), OWASP CSV neutralization, and exports follow contracts", () => {
  const lines = parsePlainLines("First prompt\n\nSecond prompt\n");
  assert.equal(lines.length, 2);
  assert.equal(lines[0].key, "Line 1");

  const ragged = 'id,category,prompt\r\nD1,email\r\nD2,code,"const x = ""a,b""\n",EXTRA\r\n';
  const parsed = parseCsvRows(ragged);
  const norm = parsed.slice(1).map((r) => normalizeCsvRow(r, parsed[0].length));
  assert.deepEqual(norm, [
    ["D1", "email", ""],
    ["D2", "code", 'const x = "a,b"\n'],
  ]);
  assert.equal(detectPromptColumnIndex(["id", "category", "prompt"]), 2);
  assert.equal(detectPromptColumnIndex(["row", "headline", "notes"]), 1);

  const jsonItems = parseJsonBatch('[{"id":"a","prompt":"Hello"},{"prompt":"World"}]');
  assert.deepEqual(jsonItems, [
    { key: "a", prompt: "Hello" },
    { key: "Item 2", prompt: "World" },
  ]);

  const jsonlItems = parseJsonBatch('{"id":"L1","prompt":"Alpha"}\n{"id":"L2","text":"Beta"}');
  assert.deepEqual(jsonlItems, [
    { key: "L1", prompt: "Alpha" },
    { key: "L2", prompt: "Beta" },
  ]);

  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell("+1+2"), "'+1+2");
  assert.equal(escapeCsvCell("-SUM(A1:A2)"), "'-SUM(A1:A2)");
  assert.equal(escapeCsvCell("@evil"), "'@evil");

  assert.equal(
    formatExportCsv([], ["key", "prompt", "opt125m_continuation"]),
    "key,prompt,opt125m_continuation\r\n",
  );
  assert.equal(
    formatCsvMatrix([["h1", "h2"], ["=1+1", "safe, cell"]]),
    'h1,h2\r\n\'=1+1,"safe, cell"\r\n',
  );

  const md = formatBatchMarkdown(
    [{
      key: "D1",
      prompt: "Hello",
      continuation: " world",
      outTokens: 1,
      ms: 40,
      tokPerSec: 25,
      nanCount: 0,
    }],
    { temperature: 0.7, maxNewTokens: 28 },
  );
  assert.match(md, /# OPT-125M Batch Continuations/);
  assert.match(md, /`facebook\/opt-125m`/);

  const json = JSON.parse(formatExportJson({ sample: 1 }));
  assert.equal(json.upstreamModel, "facebook/opt-125m");
  assert.equal(json.onnxRepo, "Xenova/opt-125m");
  assert.equal(json.dtype, "q4");

  const mapped = mapNliDistribution(
    ["contradiction", "entailment", "neutral"],
    [-2.0, 3.1, 0.2],
    [0.01, 0.94, 0.05],
  );
  assert.equal(mapped.entailment.prob, 0.94);
  assert.equal(mapped.contradiction.logit, -2.0);
  assert.equal(mapped.neutral.prob, 0.05);
});

// ── 4. Mocked Worker Clients: FIFO, Coalesced Load, Mid-Batch Cancel & Dispose ──

function createMockWorkerFactory() {
  const spawned = [];
  const factory = () => {
    const listeners = { message: [], error: [], messageerror: [] };
    const w = {
      posted: [],
      terminated: false,
      addEventListener(type, fn) {
        listeners[type]?.push(fn);
      },
      postMessage(msg) {
        this.posted.push(msg);
      },
      terminate() {
        this.terminated = true;
      },
      emit(type, payload) {
        for (const fn of listeners[type] || []) fn(payload);
      },
    };
    spawned.push(w);
    return w;
  };
  return { spawned, factory };
}

test("Opt125mEngine enforces coalesced load, FIFO serialization, mid-batch cancel, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new Opt125mEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", { data: { type: "error", id: null, message: "WASM fetch 404" } });
  await assert.rejects(l1, /WASM fetch 404/);
  await assert.rejects(l2, /WASM fetch 404/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.worker, null);

  const retryP = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q4", sizeMB: 408.19 },
  });
  const info = await retryP;
  assert.equal(info.device, "wasm");
  assert.equal(info.dtype, "q4");
  assert.equal(info.sizeMB, 408.19);

  const g1 = engine.generate({ prompt: "First" });
  const g2 = engine.generate({ prompt: "Second" });
  assert.equal(spawned[1].posted.filter((m) => m.type === "generate").length, 1);

  spawned[1].emit("message", {
    data: {
      type: "done",
      id: g1.jobId,
      continuation: " token",
      outTokens: 1,
      ms: 25,
      tokensPerSec: 40,
      nanCount: 0,
    },
  });
  const r1 = await g1.promise;
  assert.equal(r1.continuation, " token");
  assert.equal(spawned[1].posted.filter((m) => m.type === "generate").length, 2);

  const batch = engine.generateBatch({ items: [{ key: "1", prompt: "A" }] });
  engine.cancel(batch.jobId);
  const bRes = await batch.promise;
  assert.equal(bRes.cancelled, true);
  assert.equal(bRes.completed, 0);

  engine.dispose("Released");
  await assert.rejects(g2.promise, (err) => err?.isDisposed === true);
  assert.equal(spawned[1].terminated, true);
  assert.ok(spawned[1].posted.some((m) => m.type === "dispose"));
});

test("ZeroShotStageClient enforces FIFO serialization, dynamic classNames, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new ZeroShotStageClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  const c1 = client.classify("First text", ["prose", "risk"]);
  const c2 = client.classify("Second text", ["prose", "risk"]);
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "run").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: id1,
      text: "First text",
      multiLabel: true,
      scored: [{ label: "prose", score: 0.91 }, { label: "risk", score: 0.08 }],
      nli: [{ label: "prose", logits: [-2, 3, 0], probs: [0.01, 0.94, 0.05] }],
      classNames: ["contradiction", "entailment", "neutral"],
      ms: 48,
    },
  });
  const res1 = await c1;
  assert.equal(res1.scored[0].label, "prose");
  assert.equal(res1.nli[0].mapped.entailment.prob, 0.94);
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 2);

  client.dispose("Released");
  await assert.rejects(c2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
});

// ── 5. Static Contracts, NON_LITERAL_STAGE_PATTERNS & Show-the-Code Boundaries ─

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function stripCommentsAndStringsForStageScan(src) {
  let out = "";
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    const nxt = src[i + 1];
    if (ch === "/" && nxt === "/") {
      while (i < src.length && src[i] !== "\n") {
        out += " ";
        i++;
      }
    } else if (ch === "/" && nxt === "*") {
      out += "  ";
      i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) {
        out += "  ";
        i += 2;
      }
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const q = ch;
      out += q;
      i++;
      while (i < src.length && src[i] !== q) {
        if (src[i] === "\\") {
          out += "  ";
          i += 2;
        } else {
          out += src[i] === "\n" ? "\n" : " ";
          i++;
        }
      }
      if (i < src.length) {
        out += q;
        i++;
      }
    } else {
      out += ch;
      i++;
    }
  }
  return out;
}

test("all 5 routes, worker, client, CSS, and schemas satisfy strict static contracts", () => {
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
    /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(
      src,
      /var\(--(?:ok|err)\b/,
      `${rel} must use --good/--bad, never --ok/--err`,
    );
    if (f.endsWith(".css") || f.endsWith(".js") || f.endsWith(".mjs") || f.endsWith(".html")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} must contain zero raw hex colors`);
    }
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Non-semver runtime pin "${m[0]}" in ${rel}`);
    }

    if (f.endsWith(".js") || f.endsWith(".mjs")) {
      const scan = stripCommentsAndStringsForStageScan(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(m, null, `Non-literal stage load in ${rel}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStringsForStageScan(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(m, null, `Non-literal stage load in ${rel}`);
        }
      }
    }
  }

  // Worker invariants
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(workerSrc, /pipeline\(\s*"text-generation",\s*"Xenova\/opt-125m"/);
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q4"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.equal((workerSrc.match(/disposeEpoch\s*\+=\s*1/g) || []).length, 1);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);

  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "opt.js"), "utf8");
  assert.match(clientSrc, /\.\.\/zero-shot-text\/worker\.js/);
  assert.doesNotMatch(clientSrc, /stopPropagation\(/);

  const routes = [
    { rel: "models/opt-125m/index.html", canonical: "https://webai.show/models/opt-125m/" },
    {
      rel: "models/opt-125m/basics/index.html",
      canonical: "https://webai.show/models/opt-125m/basics/",
    },
    {
      rel: "models/opt-125m/practical/index.html",
      canonical: "https://webai.show/models/opt-125m/practical/",
    },
    {
      rel: "models/opt-125m/wild/index.html",
      canonical: "https://webai.show/models/opt-125m/wild/",
    },
    {
      rel: "models/opt-125m/multi-model/index.html",
      canonical: "https://webai.show/models/opt-125m/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing <nav class="crumbs">`);
    assert.match(html, /createModelLoader\(/, `${rel} missing createModelLoader`);
    assert.match(html, /label:\s*"OPT-125M"/, `${rel} missing explicit label`);
    assert.match(
      html,
      /modelId:\s*"Xenova\/opt-125m"/,
      `${rel} missing literal OPT-125M modelId`,
    );
    assert.match(
      html,
      /Non-Commercial/,
      `${rel} must disclose OPT Non-Commercial Research license`,
    );
    assert.match(html, /details class="show-code"/, `${rel} missing Show the code`);
    assert.match(html, /<summary>Show the code — /, `${rel} must use Show the code — summary`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
  }

  // Overview
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(overviewHtml, /facebook\/opt-125m/);
  assert.match(overviewHtml, /\btext-generation\b/);
  assert.doesNotMatch(overviewHtml, /stopPropagation\(/);

  // Wild: EVERY textarea must carry aria-labelledby
  const wildHtml = fs.readFileSync(path.join(MODEL_DIR, "wild", "index.html"), "utf8");
  const wildTextareas = [...wildHtml.matchAll(/<textarea\b[^>]*>/g)];
  assert.equal(wildTextareas.length, 1);
  for (const m of wildTextareas) {
    assert.match(m[0], /\baria-labelledby="[^"]+"/);
  }

  // Practical: monotonic renderSeq, ragged CSV alignment, no stopPropagation
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(practicalHtml, /let renderSeq = 0;/);
  assert.match(practicalHtml, /const myRender = \+\+renderSeq;/);
  assert.match(practicalHtml, /if \(myRender !== renderSeq\) return false;/);
  assert.match(practicalHtml, /normalizeCsvRow\(grid\[r\], header\.length\)/);
  assert.doesNotMatch(practicalHtml, /stopPropagation\(/);

  // CSS focus rings & >= 44px targets
  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "opt.css"), "utf8");
  assert.match(cssSrc, /:focus-within/);
  assert.match(cssSrc, /:has\(input:focus-visible\)/);
  assert.match(cssSrc, /footer\.byline a/);

  // Multi-model: Pack Bar above stage cards, group: false, literal IDs, s1ReleasedAt/s2ReleasedAt, getSnapshot
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.ok(mmHtml.indexOf("data-model-pack") < mmHtml.indexOf('id="loader-1"'));
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(mmHtml, /label:\s*"DeBERTa-v3 Zero-Shot"/);
  assert.match(mmHtml, /s1ReleasedAt = -Infinity/);
  assert.match(mmHtml, /s2ReleasedAt = -Infinity/);
  assert.match(mmHtml, /getSnapshot\?\./);

  // Exact Show the code data-lines boundaries across all 5 HTML routes
  let totalShowCode = 0;
  for (const { rel } of routes) {
    const routePath = path.join(ROOT, rel);
    const html = fs.readFileSync(routePath, "utf8");
    const dir = path.dirname(routePath);
    for (
      const m of html.matchAll(
        /<details\s+class="show-code"\s+data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g,
      )
    ) {
      totalShowCode += 1;
      const srcPath = path.resolve(dir, m[1]);
      const startLine = Number(m[2]);
      const endLine = Number(m[3]);
      assert.ok(fs.existsSync(srcPath), `${rel}: missing show-code target ${m[1]}`);
      const lines = fs.readFileSync(srcPath, "utf8").split("\n");
      assert.ok(
        startLine >= 1 && endLine <= lines.length && startLine < endLine,
        `${rel}: bad range ${startLine}-${endLine}`,
      );
      const first = lines[startLine - 1];
      const last = lines[endLine - 1];
      assert.match(
        first,
        /^(?:export\s+)?(?:async\s+)?(?:function|class|const)\s+/,
        `${rel} ${m[1]}:${startLine} must start on declaration, got: "${first}"`,
      );
      assert.equal(
        last,
        "}",
        `${rel} ${m[1]}:${endLine} must end cleanly on closing "}", got: "${last}"`,
      );
    }
  }
  assert.equal(totalShowCode, 10, "Expected 10 Show the code disclosures across all 5 routes");

  // Verify ID extraction patterns only extract loaded ONNX IDs
  const idExtractPatterns = [
    /from_pretrained\(\s*["'`]([^"'`]+)["'`]/g,
    /\bmodelId\s*:\s*["'`]([^"'`]+)["'`]/g,
    /\bmodel_id\s*[:=]\s*["'`]([^"'`]+)["'`]/g,
    /\bmodel\s*:\s*["'`]([^"'`]+)["'`]/g,
    /\bpipeline\(\s*["'`][^"'`]+["'`]\s*,\s*["'`]([^"'`]+)["'`]/g,
  ];
  const extractedIds = new Set();
  for (const f of allFiles) {
    if (!/\.(html|js|mjs)$/.test(f)) continue;
    const src = fs.readFileSync(f, "utf8");
    for (const re of idExtractPatterns) {
      for (const m of src.matchAll(re)) extractedIds.add(m[1]);
    }
  }
  assert.deepEqual(
    [...extractedIds].sort(),
    ["Xenova/nli-deberta-v3-xsmall", "Xenova/opt-125m"],
  );

  // Schema validation for conformance.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must pass validateSuite()");
  assert.deepEqual(suite.identity, {
    hfId: "facebook/opt-125m",
    task: "text-generation",
    backend: "wasm",
  });

  // Schema validation for _questions.json
  const critiquePath = path.join(MODEL_DIR, "_questions.json");
  assert.ok(fs.existsSync(critiquePath), "_questions.json must exist");
  const critique = JSON.parse(fs.readFileSync(critiquePath, "utf8"));
  assert.deepEqual(
    validateCritique(critique),
    [],
    "_questions.json must pass validateCritique()",
  );
  assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length > 0);
  for (const g of critique.followUpGoals) {
    assert.ok(
      ["additive-demo", "targeted-fix"].includes(g.kind),
      `Invalid followUpGoal kind: ${g.kind}`,
    );
  }
});
