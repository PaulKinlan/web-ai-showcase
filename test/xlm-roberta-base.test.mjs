// Unit, SentencePiece ▁ token-piece, distribution entropy & nanCount, 6-script agreement,
// subword sensitivity, RFC 4180 ragged CSV (auto-column picker), OWASP formula-safe CSV +
// Markdown exports, multilingual edge perturbations, Stage 2 cross-lingual cosine reranking,
// mocked worker FIFO/dispose, NON_LITERAL_STAGE_PATTERNS, and static-contract tests for
// models/xlm-roberta-base/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  analyzeCrossScriptAgreement,
  analyzeSubwordSensitivity,
  applyFillMaskSlot,
  applyWildPerturbation,
  BASICS_PARALLEL_FAMILIES,
  BASICS_SPLIT_PROBES,
  buildSubwordChips,
  COMBINED_SIZE_MB,
  computeDistributionMetrics,
  countMaskTokens,
  csvCell,
  formatBatchMarkdownReport,
  formatExportCsv,
  formatSentencePieceDisplay,
  inspectCsvTable,
  LANGUAGES_COUNT,
  MASK_TOKEN,
  MASK_TOKEN_ID,
  MAX_SEQ_LEN,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  ONNX_MODEL_ID,
  ONNX_SIZE_BYTES,
  OVERVIEW_PRESETS,
  parseBatchInput,
  parseCsvRows,
  rankClozeSemanticQuality,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  summarizeBatchResults,
  TOKENIZER_SIZE_BYTES,
  TOTAL_SIZE_BYTES,
  UPSTREAM_MODEL_ID,
  validateClozeText,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_STRESS_GROUPS,
} from "../models/xlm-roberta-base/xlmr-core.mjs";
import { MultilingualEmbedClient, XlmrBaseEngine } from "../models/xlm-roberta-base/xlmr-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "xlm-roberta-base");

// ── 1. Model Metadata & HF ?blobs=true Artifact Grounding ────────────────────

test("model metadata and ?blobs=true artifact sizes match Xenova/xlm-roberta-base", () => {
  assert.equal(UPSTREAM_MODEL_ID, "FacebookAI/xlm-roberta-base");
  assert.equal(ONNX_MODEL_ID, "Xenova/xlm-roberta-base");
  assert.equal(MODEL_LICENSE, "MIT");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(ONNX_SIZE_BYTES, 280_308_773);
  assert.equal(TOKENIZER_SIZE_BYTES, 17_082_660);
  assert.equal(TOTAL_SIZE_BYTES, 297_392_535);
  assert.equal(WASM_SIZE_MB, 297.4);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(VOCAB_SIZE, 250_002);
  assert.equal(LANGUAGES_COUNT, 100);
  assert.equal(MASK_TOKEN, "<mask>");
  assert.equal(MASK_TOKEN_ID, 250_001);
  assert.equal(STAGE2_MODEL_ID, "Xenova/paraphrase-multilingual-MiniLM-L12-v2");
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(STAGE2_SIZE_MB, 118);
  assert.equal(COMBINED_SIZE_MB, 415.4);
  assert.equal(OVERVIEW_PRESETS.length, 9);
  assert.equal(BASICS_PARALLEL_FAMILIES.length, 3);
  assert.equal(BASICS_SPLIT_PROBES.length, 3);
  assert.equal(WILD_STRESS_GROUPS.length, 4);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

// ── 2. SentencePiece ▁ Display, Mask Validation, Entropy & Real nanCount ─────

test("mask validation, SentencePiece display, subword chips, and distribution metrics work accurately", () => {
  assert.equal(countMaskTokens("Paris is <mask>."), 1);
  assert.equal(countMaskTokens("In <mask>, speak <mask>."), 2);
  assert.equal(validateClozeText("No mask here").ok, false);
  assert.equal(validateClozeText("Two <mask> and <mask>", { requireSingle: true }).ok, false);
  assert.equal(validateClozeText("Two <mask> and <mask>", { requireSingle: false }).ok, true);
  assert.equal(validateClozeText("One <mask> token", { requireSingle: true }).ok, true);

  const spaceTok = formatSentencePieceDisplay("", "\u2581");
  assert.equal(spaceTok.display, "▁ (space)");
  assert.equal(spaceTok.isSpaceMarker, true);
  assert.equal(spaceTok.isWordStart, true);

  const wordTok = formatSentencePieceDisplay("Paris", "\u2581Paris");
  assert.equal(wordTok.display, "Paris");
  assert.equal(wordTok.isWordStart, true);
  assert.equal(wordTok.isSpaceMarker, false);

  const chips = buildSubwordChips([
    { id: 0, piece: "<s>" },
    { id: 35378, piece: "\u2581Hello" },
    { id: 250001, piece: "<mask>" },
    { id: 8999, piece: "world" },
    { id: 2, piece: "</s>" },
  ]);
  assert.equal(chips[0].isSpecial, true);
  assert.equal(chips[1].isWordStart, true);
  assert.equal(chips[2].isMask, true);
  assert.equal(chips[3].isContinuation, true);

  const metrics = computeDistributionMetrics([
    { token: 7270, token_str: "Paris", rawPiece: "\u2581Paris", prob: 0.72, rawLogit: 14.2 },
    { token: 6, token_str: "", rawPiece: "\u2581", prob: Number.NaN, rawLogit: 8.1 },
  ], 3.15);
  assert.equal(metrics.nanCount, 1);
  assert.equal(metrics.topToken, "Paris");
  assert.equal(metrics.entropyBits, 3.15);
  assert.equal(metrics.predictions[1].token, "▁ (space)");

  assert.equal(
    applyFillMaskSlot("La capitale de la France est <mask>.", "Paris"),
    "La capitale de la France est Paris.",
  );
});

// ── 3. Cross-Script Agreement & Subword Sensitivity Analyzers ────────────────

test("analyzeCrossScriptAgreement and analyzeSubwordSensitivity compute honest aggregates", () => {
  const agg = analyzeCrossScriptAgreement([
    { predictions: [{ token: "Japan", prob: 0.42 }], entropyBits: 3.1, ms: 160, nanCount: 0 },
    { predictions: [{ token: "Japan", prob: 0.38 }], entropyBits: 3.5, ms: 170, nanCount: 0 },
    { predictions: [{ token: "Tokyo", prob: 0.29 }], entropyBits: 4.1, ms: 180, nanCount: 1 },
  ]);
  assert.equal(agg.count, 3);
  assert.equal(agg.modalToken, "japan");
  assert.equal(agg.modalCount, 2);
  assert.equal(agg.totalMs, 510);
  assert.equal(agg.totalNan, 1);

  const sens = analyzeSubwordSensitivity(
    { predictions: [{ token: "cup", prob: 0.25 }], entropyBits: 4.5, nanCount: 0 },
    { predictions: [{ token: "maker", prob: 0.55 }], entropyBits: 2.1, nanCount: 0 },
  );
  assert.equal(sens.wholeTopToken, "cup");
  assert.equal(sens.splitTopToken, "maker");
  assert.ok(Math.abs(sens.probShift - 0.3) < 1e-6);
  assert.ok(Math.abs(sens.entropyDeltaBits - -2.4) < 1e-6);
});

// ── 4. RFC 4180 Ragged CSV, Batch Parser, OWASP CSV & Markdown Reports ───────

test("parseCsvRows, inspectCsvTable, parseBatchInput, and OWASP formula-safe exports work accurately", () => {
  const raggedCsv = [
    "id,locale,masked_sentence,note",
    'TM-1,fr-FR,"Votre paiement a été <mask>.",ok',
    'TM-2,es-ES,"Arrastra ""CSV"" o <mask> aquí"', // ragged: missing 4th cell
  ].join("\n");

  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 3);
  assert.deepEqual(normalizeCsvRow(rows[2], 4), [
    "TM-2",
    "es-ES",
    'Arrastra "CSV" o <mask> aquí',
    "",
  ]);

  const inspected = inspectCsvTable(raggedCsv);
  assert.equal(inspected.suggestedColIndex, 2);
  assert.equal(inspected.localeColIndex, 1);

  const parsedCsv = parseBatchInput(raggedCsv, "csv");
  assert.equal(parsedCsv.items.length, 2);
  assert.equal(parsedCsv.items[0].locale, "fr-FR");
  assert.equal(parsedCsv.items[1].text, 'Arrastra "CSV" o <mask> aquí');

  const parsedJson = parseBatchInput(
    JSON.stringify([{ id: "J1", locale: "de", masked_sentence: "Das ist ein <mask>." }]),
    "json",
  );
  assert.equal(parsedJson.items[0].text, "Das ist ein <mask>.");
  assert.throws(() => parseBatchInput("{bad-json", "json"), /Invalid JSON/);
  assert.throws(() => parseBatchInput("only_header", "csv"), /at least 1 data row/);

  assert.equal(csvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(csvCell("+12%"), "'+12%");
  assert.equal(csvCell("-45%"), "'-45%");
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(csvCell("  \t=1+1"), "'  \t=1+1");

  const emptyCsv = formatExportCsv([], ["upstreamModel", "rowNumber", "text"]);
  assert.equal(emptyCsv, "upstreamModel,rowNumber,text\r\n");

  const populatedCsv = formatExportCsv(
    [{ upstreamModel: "FacebookAI/xlm-roberta-base", rowNumber: 1, text: '=HYPERLINK("x")' }],
    ["upstreamModel", "rowNumber", "text"],
  );
  assert.equal(
    populatedCsv,
    'upstreamModel,rowNumber,text\r\nFacebookAI/xlm-roberta-base,1,"\'=HYPERLINK(""x"")"\r\n',
  );

  const summary = summarizeBatchResults([
    { status: "ok", topProb: 0.6, entropyBits: 2.2, ms: 150, nanCount: 0 },
    { status: "missing-mask", topProb: 0, entropyBits: 0, ms: 0, nanCount: 0 },
  ]);
  assert.equal(summary.validMasks, 1);
  assert.equal(summary.skippedNoMask, 1);

  const md = formatBatchMarkdownReport(summary, [
    {
      rowNumber: 1,
      sourceLabel: "TM-1",
      locale: "fr-FR",
      status: "ok",
      topToken: "validé",
      topProb: 0.6,
      entropyBits: 2.2,
      completedText: "Test | pipe",
    },
  ]);
  assert.match(md, /FacebookAI\/xlm-roberta-base/);
  assert.match(md, /Test \\\| pipe/);
});

// ── 5. Wild Perturbations & Stage 2 Cross-Lingual Semantic Reranking ─────────

test("applyWildPerturbation and rankClozeSemanticQuality rerank candidates faithfully", () => {
  assert.equal(
    applyWildPerturbation("Le café du matin est très <mask>.", "strip-diacritics"),
    "Le cafe du matin est tres <mask>.",
  );
  assert.equal(
    applyWildPerturbation("عاصمة فرنسا هي <mask>.", "drop-final-punct"),
    "عاصمة فرنسا هي <mask>",
  );
  assert.equal(
    applyWildPerturbation("Hello <mask>.", "double-mask"),
    "Hello <mask> <mask>.",
  );

  const ranked = rankClozeSemanticQuality(
    [
      { token: "la", rawPiece: "\u2581la", prob: 0.18, logit: 12.1 },
      { token: "Paris", rawPiece: "\u2581Paris", prob: 0.12, logit: 11.7 },
    ],
    [
      { code: "cand-1", cosine: 0.42 },
      { code: "cand-2", cosine: 0.89 },
    ],
    "La capitale de la France est <mask>.",
    "The capital of France is Paris.",
  );
  assert.equal(ranked.nanCount, 0);
  assert.equal(ranked.topSemantic.token, "Paris");
  assert.equal(ranked.topSemantic.s1Rank, 2);
  assert.equal(ranked.topSemantic.s2Rank, 1);
  assert.equal(ranked.topSemantic.rankDelta, 1);
  assert.equal(ranked.topSemantic.qualityLabel, "Semantically Faithful");
});

// ── 6. Mocked Worker Clients: FIFO, Coalesced Load, Dispose & err.isDisposed ─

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

test("XlmrBaseEngine enforces coalesced load, strict FIFO serialization, fatal teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new XlmrBaseEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 297.4,
      maskToken: "<mask>",
      vocabSize: 250002,
    },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 297.4);

  const p1 = engine.fill("Paris is the capital of <mask>.");
  const p2 = engine.fill("Tokyo is the capital of <mask>.");
  assert.equal(spawned[0].posted.filter((m) => m.type === "fill").length, 1);

  const firstId = spawned[0].posted.find((m) => m.type === "fill").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: firstId,
      text: "Paris is the capital of <mask>.",
      completedText: "Paris is the capital of France.",
      maskCount: 1,
      tokenCount: 9,
      truncated: false,
      subwordChips: [],
      slots: [],
      predictions: [{ rank: 1, token: "France", prob: 0.35, logit: 13.1 }],
      topToken: "France",
      topProb: 0.35,
      topLogit: 13.1,
      entropyBits: 3.1,
      topkMass: 0.65,
      nanCount: 0,
      ms: 170,
    },
  });
  await p1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "fill").length, 2);

  engine.dispose("Released");
  await assert.rejects(p2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.type === "dispose"));

  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(engine.ready, false);

  const failLoad = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("error", { message: "WASM init failed" });
  await assert.rejects(failLoad, /WASM init failed/);
  assert.equal(spawned[1].terminated, true);
});

test("MultilingualEmbedClient enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new MultilingualEmbedClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 118, dim: 384 },
  });
  await loadP;

  const r1 = client.scoreFidelity("Ref 1", [{ code: "cand-1", translation: "Cand 1" }]);
  const r2 = client.scoreFidelity("Ref 2", [{ code: "cand-1", translation: "Cand 2" }]);
  assert.equal(spawned[0].posted.filter((m) => m.type === "scoreFidelity").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "scoreFidelity").id;
  spawned[0].emit("message", {
    data: {
      type: "fidelityResult",
      id: id1,
      dim: 384,
      scores: [{ code: "cand-1", cosine: 0.88 }],
      nanCount: 0,
      ms: 65,
    },
  });
  await r1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "scoreFidelity").length, 2);

  client.dispose("Released");
  await assert.rejects(r2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.equal(client.ready, false);
});

// ── 7. Static Contracts, NON_LITERAL_STAGE_PATTERNS, Show-Code & Schemas ─────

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

test("all 5 routes, worker, client, CSS, and schemas satisfy static contracts and NON_LITERAL_STAGE_PATTERNS", () => {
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
  assert.deepEqual(
    allFiles.filter((f) => mediaExt.test(f)),
    [],
    "Zero bundled raster/audio files allowed",
  );
  assert.equal(
    fs.existsSync(path.join(MODEL_DIR, "acceptance.json")),
    false,
    "Must not create acceptance.json",
  );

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
        assert.equal(
          m,
          null,
          `Non-literal stage load in ${rel}: ${m ? src.slice(m.index, m.index + 80) : ""}`,
        );
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStringsForStageScan(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(
            m,
            null,
            `Non-literal stage load in ${rel}: ${m ? sm[1].slice(m.index, m.index + 80) : ""}`,
          );
        }
      }
    }
  }

  // Worker invariants
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(
    workerSrc,
    /pipeline\(\s*"fill-mask",\s*"Xenova\/xlm-roberta-base"/,
  );
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;[\s\S]*?enqueueOp/);
  assert.match(workerSrc, /disposeEpoch \+= 1;/);
  assert.match(workerSrc, /await ensureLoaded\([\s\S]*?const myLoadEpoch = loadEpoch;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);

  // Client invariants
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "xlmr-client.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\("\.\.\/opus-mt-en-romance\/embed-worker\.js",\s*import\.meta\.url\)/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    {
      rel: "models/xlm-roberta-base/index.html",
      canonical: "https://webai.show/models/xlm-roberta-base/",
    },
    {
      rel: "models/xlm-roberta-base/basics/index.html",
      canonical: "https://webai.show/models/xlm-roberta-base/basics/",
    },
    {
      rel: "models/xlm-roberta-base/practical/index.html",
      canonical: "https://webai.show/models/xlm-roberta-base/practical/",
    },
    {
      rel: "models/xlm-roberta-base/wild/index.html",
      canonical: "https://webai.show/models/xlm-roberta-base/wild/",
    },
    {
      rel: "models/xlm-roberta-base/multi-model/index.html",
      canonical: "https://webai.show/models/xlm-roberta-base/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    const canonEsc = canonical.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    assert.match(
      html,
      new RegExp(`<link\\s+rel="canonical"\\s+href="${canonEsc}"`),
      `${rel} missing canonical URL`,
    );
    assert.match(html, /<main[\s>]/, `${rel} missing <main>`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing <nav class="crumbs">`);
    assert.match(html, /createModelLoader\(/, `${rel} missing createModelLoader`);
    assert.match(
      html,
      /modelId:\s*"Xenova\/xlm-roberta-base"/,
      `${rel} missing literal ONNX modelId`,
    );
    assert.match(html, /MIT/, `${rel} must disclose MIT license`);
    assert.match(
      html,
      /FacebookAI\/xlm-roberta-base/,
      `${rel} must link/cite upstream FacebookAI repo`,
    );
    assert.match(html, /details class="show-code"/, `${rel} missing Show the code`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
  }

  // Overview drag/drop + paste + readingFile + onDispose checks
  const ovHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ovHtml, /e\.preventDefault\(\)/);
  assert.doesNotMatch(ovHtml, /\.stopPropagation\s*\(/);
  assert.match(ovHtml, /if \(e\.defaultPrevented \|\| busy\) return;/);
  assert.match(ovHtml, /let readingFile = false;/);
  assert.match(ovHtml, /readingFile = false;\s*syncControls\(\);\s*if \(modelReady\)/);
  assert.match(ovHtml, /if \(!hasInputError && !readingFile\) void runCloze\(\);/);
  assert.match(ovHtml, /if \(!dropzone\.contains\(e\.relatedTarget\)\)/);
  assert.match(ovHtml, /window\.addEventListener\("drop", clearDragHover, true\)/);
  assert.match(ovHtml, /window\.addEventListener\("dragend", clearDragHover, true\)/);
  assert.match(
    ovHtml,
    /dispose:\s*async\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?setStatus\(""\);/,
  );

  // Basics independent busy flags
  const baHtml = fs.readFileSync(path.join(MODEL_DIR, "basics", "index.html"), "utf8");
  assert.match(baHtml, /let scriptBusy = false;/);
  assert.match(baHtml, /let splitBusy = false;/);

  // Practical cancel + multiple files + uploadSeq + renderSeq + readingFile checks
  const prHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(prHtml, /id="bulkFile"[\s\S]*?multiple/);
  assert.match(prHtml, /let uploadSeq = 0;/);
  assert.match(prHtml, /let renderSeq = 0;/);
  assert.match(prHtml, /let readingFile = false;/);
  assert.match(prHtml, /cancelBtn/);
  assert.match(prHtml, /csvColSelect/);
  assert.match(prHtml, /window\.addEventListener\("drop", clearBatchDragHover, true\)/);
  assert.match(prHtml, /window\.addEventListener\("dragend", clearBatchDragHover, true\)/);
  assert.match(
    prHtml,
    /dispose:\s*async\s*\(\)\s*=>\s*\{[\s\S]*?hasUploadError = false;[\s\S]*?onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?hasUploadError = false;[\s\S]*?setStatus\(""\);/,
  );
  assert.match(prHtml, /if \(!hasUploadError && !readingFile\) void runSequentialBatch\(\);/);

  // Wild mid-suite Cancel button + clean reset checks
  const wiHtml = fs.readFileSync(path.join(MODEL_DIR, "wild", "index.html"), "utf8");
  assert.match(wiHtml, /id="cancelSuiteBtn"/);
  assert.match(wiHtml, /cancelSuiteBtn\.disabled\s*=\s*!suiteBusy;/);
  assert.match(wiHtml, /exportWildBtn\.disabled\s*=\s*!wildSnapshot\s*\|\|\s*suiteBusy;/);
  assert.match(
    wiHtml,
    /cancelSuiteBtn\.addEventListener\("click",\s*\(\)\s*=>\s*\{[\s\S]*?suiteSeq \+= 1;[\s\S]*?suiteBusy = false;[\s\S]*?wildSnapshot = null;[\s\S]*?resetSuiteDisplay\(\);[\s\S]*?setStatus\([^,]+,\s*false\);/,
  );

  // Multi-model pack + group: false + label + Stage 2 literal modelId + s1ReleasedAt + getSnapshot
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/label:\s*"Stage [12]\s*·/g) || []).length, 2);
  assert.match(mmHtml, /modelId:\s*"Xenova\/paraphrase-multilingual-MiniLM-L12-v2"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /rankClozeSemanticQuality\(/);
  assert.match(mmHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /getSnapshot\?\.\(\)/);
  assert.match(mmHtml, /pendingStage2Run/);

  // Exact Show the code data-lines boundaries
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
        `${rel} ${m[1]}:${startLine} must start on declaration`,
      );
      assert.equal(last, "}", `${rel} ${m[1]}:${endLine} must end on "}"`);
    }
  }
  assert.equal(totalShowCode, 10, "Expected 10 Show the code disclosures across all 5 routes");

  // Schema validation for conformance.json & _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must pass validateSuite()");
  assert.deepEqual(suite.identity, {
    hfId: "FacebookAI/xlm-roberta-base",
    task: "fill-mask",
    backend: "wasm",
  });

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique()");
  for (const g of critique.followUpGoals) {
    assert.ok(
      ["additive-demo", "targeted-fix"].includes(g.kind),
      `Invalid followUpGoal kind: ${g.kind}`,
    );
  }
});
