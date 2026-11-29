// Unit, worker-lifecycle, KL divergence, formula-safe export, static-invariant,
// NON_LITERAL_STAGE_PATTERNS, vm.Script-balanced Show-the-code bounds, and conformance/critique tests
// for models/modernbert-large/.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  ALT_MASK_TOKEN,
  BASICS_LENGTH_SCENARIOS,
  buildFilledSegments,
  buildLongContextNeedleProbe,
  CLS_TOKEN_ID,
  COMBINED_PACK_SIZE_MB,
  compareModelDistributions,
  computeLogOddsRatio,
  computeProbabilityMetrics,
  countNonFinite,
  decodeBpeDisplayToken,
  ENDOFTEXT_TOKEN_ID,
  escapeCsvCell,
  formatBpePieceLabel,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  getArchitectureTelemetry,
  GLOBAL_ATTN_EVERY_N_LAYERS,
  GLOBAL_ROPE_THETA,
  HIDDEN_SIZE,
  INTERMEDIATE_SIZE,
  LICENSE_SPDX,
  LOCAL_ATTENTION_WINDOW,
  LOCAL_ROPE_THETA,
  MASK_TOKEN,
  MASK_TOKEN_ID,
  MAX_POSITION_EMBEDDINGS,
  MODEL_ARCH,
  MODEL_FILE,
  MODEL_ID,
  MODEL_TASK,
  MULTIMODEL_PRESETS,
  normalizeClozeInput,
  NUM_HEADS,
  NUM_LAYERS,
  OVERVIEW_PRESETS,
  PAD_TOKEN_ID,
  PARAM_COUNT,
  parseRaggedCsv,
  parseUploadedDocuments,
  PRACTICAL_STARTER_QUEUE,
  SEP_TOKEN_ID,
  softmax,
  STAGE2_DTYPE,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM_MODEL,
  UNK_TOKEN_ID,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_CONFIG_BYTES,
  WASM_DTYPE,
  WASM_ONNX_BYTES,
  WASM_SIZE_MB,
  WASM_TOKENIZER_BYTES,
  WASM_TOTAL_BYTES,
  WILD_STRESS_PROBES,
} from "../models/modernbert-large/modernbert-large-core.mjs";
import {
  ModernBertBasePeerClient,
  ModernBertLargeEngine,
} from "../models/modernbert-large/modernbert-large.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "modernbert-large");

test("metadata constants match verified HF Hub blobs and config.json", () => {
  assert.equal(UPSTREAM_MODEL, "answerdotai/ModernBERT-large");
  assert.equal(MODEL_ID, "onnx-community/ModernBERT-large-ONNX");
  assert.equal(MODEL_FILE, "onnx/model_quantized.onnx");
  assert.equal(MODEL_TASK, "fill-mask");
  assert.equal(MODEL_ARCH, "ModernBertForMaskedLM");
  assert.equal(LICENSE_SPDX, "Apache-2.0");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_ONNX_BYTES, 448_957_636);
  assert.equal(WASM_TOKENIZER_BYTES, 3_583_228);
  assert.equal(WASM_CONFIG_BYTES, 22_749);
  assert.equal(WASM_TOTAL_BYTES, 452_563_613);
  assert.equal(Math.round(WASM_TOTAL_BYTES / 1e4) / 100, WASM_SIZE_MB);

  assert.equal(NUM_LAYERS, 28);
  assert.equal(NUM_HEADS, 16);
  assert.equal(HIDDEN_SIZE, 1024);
  assert.equal(INTERMEDIATE_SIZE, 2624);
  assert.equal(PARAM_COUNT, 395_881_664);
  assert.equal(VOCAB_SIZE, 50_368);
  assert.equal(MAX_POSITION_EMBEDDINGS, 8192);
  assert.equal(LOCAL_ATTENTION_WINDOW, 128);
  assert.equal(GLOBAL_ATTN_EVERY_N_LAYERS, 3);
  assert.equal(GLOBAL_ROPE_THETA, 160_000);
  assert.equal(LOCAL_ROPE_THETA, 10_000);
  assert.equal(MASK_TOKEN, "[MASK]");
  assert.equal(ALT_MASK_TOKEN, "<|mask|>");
  assert.equal(MASK_TOKEN_ID, 50284);
  assert.equal(CLS_TOKEN_ID, 50281);
  assert.equal(SEP_TOKEN_ID, 50282);
  assert.equal(PAD_TOKEN_ID, 50283);
  assert.equal(UNK_TOKEN_ID, 50280);
  assert.equal(ENDOFTEXT_TOKEN_ID, 50279);

  assert.equal(STAGE2_MODEL_ID, "onnx-community/ModernBERT-base-ONNX");
  assert.equal(STAGE2_UPSTREAM_MODEL, "answerdotai/ModernBERT-base");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_SIZE_MB, 154.68);
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(COMBINED_PACK_SIZE_MB, 607.24);
});

test("BPE decoding, probability metrics, 28-layer RoPE telemetry, and needle builder", () => {
  const bpe = decodeBpeDisplayToken("ĠReykjavik");
  assert.equal(bpe.clean, "Reykjavik");
  assert.equal(bpe.wordInitial, true);
  assert.equal(bpe.isPunctuation, false);
  assert.equal(formatBpePieceLabel(" Paris"), "ĠParis");
  assert.equal(formatBpePieceLabel("\nreturn"), "Ċreturn");
  assert.equal(formatBpePieceLabel("[MASK]"), "[MASK]");

  const probs = softmax([10, 10, -Infinity, NaN]);
  assert.ok(Math.abs(probs[0] - 0.5) < 1e-9);
  assert.ok(Math.abs(probs[1] - 0.5) < 1e-9);
  assert.equal(probs[2], 0);
  assert.equal(probs[3], 0);
  assert.equal(countNonFinite([1, NaN, Infinity]), 2);

  const metrics = computeProbabilityMetrics([{ prob: 0.5 }, { prob: 0.5 }]);
  assert.ok(Math.abs(metrics.entropyBits - 1) < 1e-9);
  assert.ok(Math.abs(metrics.normalizedEntropy - 1) < 1e-9);
  assert.ok(Math.abs(metrics.topkMass - 1) < 1e-9);

  const tel = getArchitectureTelemetry(1280, [1270]);
  assert.equal(tel.globalLayers, 10);
  assert.equal(tel.localLayers, 18);
  assert.equal(tel.beyondLocalWindow, true);
  assert.equal(tel.beyondBert512, true);
  assert.equal(tel.maskPastBert512, true);
  assert.ok(tel.attnReductionPct > 50);

  const needle = buildLongContextNeedleProbe({
    needle: "FACT: Reykjavik.",
    fillerUnit: "Log {n}.",
    query: "Where? [MASK].",
    fillerRepeats: 10,
    needlePosition: 0.2,
  });
  assert.equal(needle.insertIdx, 2);
  assert.ok(needle.text.includes("FACT: Reykjavik."));
  assert.ok(needle.text.endsWith("Where? [MASK]."));

  const segs = buildFilledSegments("A [MASK] C [MASK].", [
    { predictions: [{ token: "B", prob: 0.8 }] },
    { predictions: [{ token: "D", prob: 0.9 }] },
  ]);
  assert.deepEqual(
    segs.map((s) => `${s.isMask ? "*" : ""}${s.text}`),
    ["A ", "*B", " C ", "*D", "."],
  );
});

test("<|mask|>, <mask>, [REDACTED], and ___ normalization + KL divergence comparison", () => {
  assert.equal(
    normalizeClozeInput("The capital is <|mask|>.").text,
    "The capital is [MASK].",
  );
  assert.equal(
    normalizeClozeInput("The capital is <|mask|>.").normalizedFrom,
    "<|mask|>",
  );
  assert.equal(
    normalizeClozeInput("The capital is <mask>.").text,
    "The capital is [MASK].",
  );
  assert.equal(
    normalizeClozeInput("A ___ test.").text,
    "A [MASK] test.",
  );
  assert.equal(
    normalizeClozeInput("Caller [REDACTED] confirmed.", { normalizeRedacted: true }).text,
    "Caller [MASK] confirmed.",
  );

  // Identical distributions => ~0 KL and 0 JS divergence, top-1 agreement true
  const same = compareModelDistributions(
    [{ word: "await", prob: 0.8, logit: 20 }, { word: "return", prob: 0.1, logit: 17 }],
    [{ word: "await", prob: 0.8, logit: 19 }, { word: "return", prob: 0.1, logit: 16 }],
    "await",
    "await",
  );
  assert.equal(same.top1Agreement, true);
  assert.ok(same.klLargeToBaseBits < 1e-6);
  assert.ok(same.jsDivergenceBits < 1e-6);
  assert.equal(same.nanCount, 0);

  // Divergent distributions => positive KL + JS divergence, top-1 agreement false
  const diff = compareModelDistributions(
    [{ word: "await", prob: 0.85, logit: 21 }, { word: "yield", prob: 0.05, logit: 15 }],
    [{ word: "await", prob: 0.15, logit: 16 }, { word: "yield", prob: 0.75, logit: 20 }],
    "await",
    "yield",
  );
  assert.equal(diff.top1Agreement, false);
  assert.ok(diff.klLargeToBaseBits > 0.5);
  assert.ok(diff.jsDivergenceBits > 0.2);
  assert.equal(diff.rows[0].token, "await");
  assert.ok(diff.rows[0].probDelta > 0);

  const lor = computeLogOddsRatio(0.8, 0.2);
  assert.ok(Math.abs(lor - 4.0) < 1e-6);
});

test("RFC 4180 ragged CSV, document upload parsing, and formula-safe CSV/JSON/Markdown exports", () => {
  const ragged = parseRaggedCsv(
    'id,title,text\n"1","Alpha","Fill [MASK], ""please""\nline2"\n2,"Short"\n',
  );
  assert.equal(ragged.length, 3);
  assert.equal(ragged[1][2], 'Fill [MASK], "please"\nline2');
  assert.deepEqual(ragged[2], ["2", "Short"]);

  const docsCsv = parseUploadedDocuments(
    'id,title,prompt\nD1,Note,"The [MASK] passed."\nD2,Short,"Done"',
    "queue.csv",
  );
  assert.equal(docsCsv.length, 2);
  assert.equal(docsCsv[0].text, "The [MASK] passed.");

  const docsJson = parseUploadedDocuments(
    JSON.stringify({ items: [{ id: "J1", text: "Test [MASK] JSON." }, "Second [MASK] item."] }),
    "items.json",
  );
  assert.equal(docsJson.length, 2);
  assert.equal(docsJson[1].text, "Second [MASK] item.");

  const docsMd = parseUploadedDocuments(
    "# Heading\nBody [MASK].\n## Second\nMore [MASK].",
    "doc.md",
  );
  assert.deepEqual(docsMd.map((d) => d.title), ["Heading", "Second"]);

  assert.throws(() => parseUploadedDocuments("{bad", "bad.json"), /invalid JSON/);

  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell(" +cmd"), "' +cmd");
  assert.equal(escapeCsvCell("\t-1"), "'\t-1");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(formatExportCsv([], ["a", "b"]), "a,b\r\n");
  assert.equal(
    formatExportCsv([{ a: "=1", b: 'x,"y"' }], ["a", "b"]),
    'a,b\r\n\'=1,"x,""y"""\r\n',
  );

  const json = JSON.parse(formatExportJson({ route: "overview" }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, MODEL_ID);
  assert.equal(json.license, LICENSE_SPDX);

  const md = formatExportMarkdown({
    rows: [{
      id: "P1",
      snippet: "Test [MASK]",
      topToken: "word",
      topProbPct: "85.00",
      topLogit: "18.1000",
      entropyBits: "0.7500",
      tokens: 8,
      ms: 42,
    }],
  });
  assert.match(md, /answerdotai\/ModernBERT-large/);
  assert.match(md, /\| P1 \| Test \[MASK\] \| word \|/);
});

test("presets across all 5 routes are populated and valid", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 5);
  assert.ok(BASICS_LENGTH_SCENARIOS.length >= 2);
  assert.ok(PRACTICAL_STARTER_QUEUE.length >= 6);
  assert.ok(WILD_STRESS_PROBES.length >= 6);
  assert.ok(MULTIMODEL_PRESETS.length >= 4);
  for (const p of OVERVIEW_PRESETS) {
    assert.ok(p.text.includes(MASK_TOKEN) || p.text.includes(ALT_MASK_TOKEN));
  }
  for (const p of PRACTICAL_STARTER_QUEUE) {
    assert.ok(p.text.includes(MASK_TOKEN) || p.text.includes("[REDACTED]"));
  }
  for (const p of WILD_STRESS_PROBES) {
    assert.ok((p.fixedText || p.text).includes(MASK_TOKEN));
  }
  for (const p of MULTIMODEL_PRESETS) assert.ok(p.maskedText.includes(MASK_TOKEN));
});

// ── Fake worker helper for FIFO + lifecycle tests ────────────────────────────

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

test("ModernBertLargeEngine & ModernBertBasePeerClient: coalesced load, FIFO, error teardown, and err.isDisposed", async () => {
  const spawned = [];
  const engine = new ModernBertLargeEngine({
    workerFactory: (url) => {
      assert.match(String(url), /modernbert-large\/worker\.js$/);
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  spawned[0].emit("message", { data: { type: "error", id: null, message: "Offline" } });
  await assert.rejects(l1, /Offline/);
  await assert.rejects(l2, /Offline/);
  assert.equal(spawned[0].terminated, true);

  const l3 = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: WASM_SIZE_MB,
      maskTokenId: MASK_TOKEN_ID,
    },
  });
  const info = await l3;
  assert.equal(info.dtype, "q8");

  const f1 = engine.fill("The capital of France is [MASK].");
  const f2 = engine.fill("The capital of Japan is [MASK].");
  const fills = () => spawned[1].posted.filter((m) => m.type === "fill");
  assert.equal(fills().length, 1);
  spawned[1].emit("message", {
    data: {
      type: "fill",
      id: fills()[0].id,
      masks: [{ pos: 6, predictions: [{ token: "Paris", prob: 0.91, logit: 21.4 }] }],
      maskCount: 1,
      tokenCount: 9,
      nanCount: 0,
      ms: 140,
    },
  });
  assert.equal((await f1).masks[0].predictions[0].token, "Paris");
  assert.equal(fills().length, 2);

  engine.dispose("Released");
  await assert.rejects(f2, (err) => err?.isDisposed === true);
  assert.equal(spawned[1].terminated, true);

  const baseSpawned = [];
  const peer = new ModernBertBasePeerClient({
    workerFactory: (url) => {
      assert.match(String(url), /modernbert-base\/worker\.js$/);
      const w = createFakeWorker();
      baseSpawned.push(w);
      return w;
    },
  });
  const bl = peer.load();
  baseSpawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: STAGE2_SIZE_MB },
  });
  await bl;
  const sc = peer.scoreCandidates("async function f() { return [MASK] fetch('/'); }", ["await"]);
  const scMsg = baseSpawned[0].posted.find((m) => m.type === "scoreCandidates");
  baseSpawned[0].emit("message", {
    data: {
      type: "scores",
      id: scMsg.id,
      scores: [{ word: "await", tokenId: 1234, logit: 18.5, prob: 0.88 }],
      tokenCount: 14,
      nanCount: 0,
      ms: 62,
    },
  });
  assert.equal((await sc).scores[0].word, "await");
  peer.dispose("Done");
  assert.equal(baseSpawned[0].terminated, true);
});

// ── Static invariants ────────────────────────────────────────────────────────

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function stripCommentsAndStrings(src) {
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

function walkFiles(d) {
  const out = [];
  for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
    const full = path.join(d, ent.name);
    if (ent.isDirectory()) out.push(...walkFiles(full));
    else out.push(full);
  }
  return out;
}

const ROUTES = [
  { rel: "index.html", canonical: "https://webai.show/models/modernbert-large/", upload: true },
  {
    rel: "basics/index.html",
    canonical: "https://webai.show/models/modernbert-large/basics/",
    upload: false,
  },
  {
    rel: "practical/index.html",
    canonical: "https://webai.show/models/modernbert-large/practical/",
    upload: true,
  },
  {
    rel: "wild/index.html",
    canonical: "https://webai.show/models/modernbert-large/wild/",
    upload: false,
  },
  {
    rel: "multi-model/index.html",
    canonical: "https://webai.show/models/modernbert-large/multi-model/",
    upload: true,
  },
];

test("every file: zero .innerHTML, --good/--bad tokens only, semver-only pins, literal stage IDs, no acceptance.json", () => {
  const allFiles = walkFiles(MODEL_DIR);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);
  for (const f of ROUTES) assert.ok(fs.existsSync(path.join(MODEL_DIR, f.rel)), `missing ${f.rel}`);

  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "modernbert-large.css"), "utf8");
  assert.match(cssSrc, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);

  const auditTransformersRe = /@huggingface\/transformers@([^/ \t"'<>`]+)/g;
  const auditOrtRe = /onnxruntime-web@([^/ \t"'<>`]+)/g;

  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    for (const m of src.matchAll(auditTransformersRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `non-semver pin token in ${rel}: ${m[0]}`);
    }
    for (const m of src.matchAll(auditOrtRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `non-semver ORT token in ${rel}: ${m[0]}`);
    }
    if (f.endsWith(".json")) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad`);
    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} CSS raw hex`);
    } else if (f.endsWith(".js") || f.endsWith(".mjs")) {
      assert.doesNotMatch(src, /["'`]#[0-9a-fA-F]{3,8}["'`]/, `${rel} raw hex`);
      const scan = stripCommentsAndStrings(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(m, null, `non-literal stage load in ${rel}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/gi)) {
        assert.doesNotMatch(sm[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> raw hex`);
      }
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
        const scan = stripCommentsAndStrings(sm[1]);
        assert.doesNotMatch(sm[1], /["'`]#[0-9a-fA-F]{3,8}["'`]/, `${rel} <script> raw hex`);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(m, null, `non-literal stage load in ${rel}`);
        }
      }
    }
  }
});

test("worker lifecycle invariants and shared Transformers.js pin", () => {
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/);
  assert.match(workerSrc, /"onnx-community\/ModernBERT-large-ONNX"/);
  assert.match(workerSrc, /dtype: "q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.equal(
    [...workerSrc.matchAll(/const reqDisposeEpoch = disposeEpoch;\s*(?:await\s+)?enqueueOp\(/g)]
      .length,
    4,
  );
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /disposeEpoch \+= 1;\s*loadEpoch \+= 1;/);
});

test("all 5 routes: landmarks, loaders, literal IDs, uploads, Pack Bar, and vm.Script-balanced Show the code bounds", () => {
  const fileLines = new Map();
  const linesOf = (abs) => {
    if (!fileLines.has(abs)) fileLines.set(abs, fs.readFileSync(abs, "utf8").split("\n"));
    return fileLines.get(abs);
  };
  for (const { rel, canonical, upload } of ROUTES) {
    const abs = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(abs, "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical`);
    assert.match(html, /<main id="content" tabindex="-1">/, `${rel} <main>`);
    assert.match(html, /<nav class="crumbs"/, `${rel} nav.crumbs`);
    assert.match(html, /<nav class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(
      html,
      /modelId: "onnx-community\/ModernBERT-large-ONNX"/,
      `${rel} literal modelId`,
    );
    assert.match(html, /classList\.toggle\("err"/, `${rel} visible .status.err`);
    assert.match(html, /err\?\.isDisposed/, `${rel} isDisposed suppression`);
    assert.match(html, /function clearInputError\(\)/, `${rel} clearInputError()`);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /role="status"/);
    if (upload) {
      assert.match(html, /type="file"/, `${rel} file input`);
      assert.match(html, /wireFileAndDrop\(/, `${rel} wireFileAndDrop`);
      assert.match(html, /wireWindowPaste\(/, `${rel} wireWindowPaste`);
    }
    const panels = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(panels.length >= 2, `${rel} must have >= 2 show-code panels`);
    for (const m of panels) {
      const target = path.resolve(path.dirname(abs), m[1]);
      assert.ok(fs.existsSync(target), `${rel} Show the code target ${m[1]} exists`);
      const lines = linesOf(target);
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.ok(end > start && end <= lines.length, `${rel} ${m[1]} range ${start}-${end}`);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?(?:function\s+\w+|class\s+\w+)/,
        `${rel} ${m[1]} start ${start} must be a declaration: ${lines[start - 1]}`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${m[1]} end ${end} must be closing brace`);
      const slice = lines.slice(start - 1, end).join("\n").replace(/^export\s+/, "");
      new vm.Script(slice);
    }
  }

  const mm = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.ok(mm.includes("<div data-model-pack></div>"), "multi-model has [data-model-pack]");
  assert.ok(
    mm.indexOf("data-model-pack") < mm.indexOf("stage-cards"),
    "Pack Bar placed ABOVE stage cards",
  );
  assert.match(
    mm,
    /createModelPack\(\{\s*mount:\s*document\.querySelector\("\[data-model-pack\]"\)/,
  );
  assert.doesNotMatch(mm, /\bpackMount\b/);
  assert.match(mm, /id:\s*"modernbert-large"/);
  assert.match(mm, /id:\s*"modernbert-base"/);
  assert.match(mm, /label:\s*"ModernBERT-Large \(395M\)"/);
  assert.match(mm, /label:\s*"ModernBERT-Base \(149M\)"/);
  assert.match(mm, /let s1ReleasedAt = -Infinity/);
  assert.match(mm, /let s2ReleasedAt = -Infinity/);
  assert.match(mm, /siblingLoader\?\.getSnapshot\?\.\(\)/);
  assert.equal([...mm.matchAll(/group: false/g)].length, 2, "both stage loaders pass group: false");
  assert.match(mm, /modelId: "onnx-community\/ModernBERT-large-ONNX"/);
  assert.match(mm, /modelId: "onnx-community\/ModernBERT-base-ONNX"/);
  assert.match(mm, /lastCompare\?\.bothRan === true/);
  assert.match(mm, /maskedPrompt:\s*lastCompare\.promptText/);

  const ov = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ov, /textInput\.addEventListener\("input"/);
  assert.match(ov, /!hasInputError && !runStatus\.classList\.contains\("err"\)/);

  const bs = fs.readFileSync(path.join(MODEL_DIR, "basics/index.html"), "utf8");
  assert.match(bs, /function resetAuditDisplay\(\)/);
  assert.match(bs, /function resetCalibrationDisplay\(\)/);

  const pr = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(pr, /buildExportRows\(\)\.length > 0/);
  assert.match(pr, /let nextCsvPayload = null;/);

  const wd = fs.readFileSync(path.join(MODEL_DIR, "wild/index.html"), "utf8");
  assert.match(wd, /id="cancelSuiteBtn"/);
  assert.match(wd, /if \(mySeq !== suiteSeq\) return;\s*if \(suiteCancelled\) \{/);
  assert.match(wd, /const myPair = \+\+pairSeq;/);
});

test("conformance.json and _questions.json are schema-valid", () => {
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.id, "modernbert-large");
  assert.equal(suite.identity.hfId, "onnx-community/ModernBERT-large-ONNX");
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const critique = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(critique), []);
    assert.equal(critique.id, "modernbert-large");
    assert.ok(critique.guidanceConsulted.length >= 2);
  }
});
