// Unit, 2-class RAID AI-vs-Human schema, stylometry, prefix scaling & paragraph chunking,
// RFC 4180 ragged CSV (auto-column picker), OWASP formula-safe CSV + Markdown exports,
// adversarial perturbations, dynamic res.classNames NLI mapping, mocked worker FIFO/dispose,
// NON_LITERAL_STAGE_PATTERNS, and static-contract tests for models/tmr-ai-text-detector/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  applyTextPerturbation,
  BASE_MODEL_ID,
  BASICS_PRESETS,
  buildPrefixScalingSteps,
  buildProvenanceRegisterDiagnosis,
  buildSlidingParagraphChunks,
  classifyTriageBand,
  COMBINED_SIZE_MB,
  computeStylometricStats,
  csvCell,
  formatExportCsv,
  formatSignedPts,
  formatTriageMarkdownReport,
  ID2LABEL,
  inspectCsvTable,
  LABEL_ORDER,
  mapNliClassProbabilities,
  MAX_SEQ_LEN,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  normalizeScores,
  ONNX_MODEL_ID,
  OVERVIEW_PRESETS,
  parseBatchInput,
  parseCsvRows,
  REGISTER_LABELS,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  summarizeBatchTriage,
  tokenizeWords,
  UPSTREAM_MODEL_ID,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
  WILD_STRESS_GROUPS,
} from "../models/tmr-ai-text-detector/tmr-detector-core.mjs";
import {
  TmrDetectorEngine,
  ZeroShotRegisterClient,
} from "../models/tmr-ai-text-detector/tmr-detector.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "tmr-ai-text-detector");

// ── 1. Model Metadata & Exact RAID RoBERTa-base Schema ───────────────────────

test("model metadata and 2-class id2label schema match Hugging Face config.json", () => {
  assert.equal(UPSTREAM_MODEL_ID, "Oxidane/tmr-ai-text-detector");
  assert.equal(ONNX_MODEL_ID, "onnx-community/tmr-ai-text-detector-ONNX");
  assert.equal(BASE_MODEL_ID, "roberta-base");
  assert.equal(MODEL_LICENSE, "MIT");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_BYTES, 125_855_418);
  assert.equal(WASM_SIZE_MB, 125.86);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(STAGE2_MODEL_ID, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_LICENSE, "MIT");
  assert.equal(STAGE2_SIZE_MB, 87.3);
  assert.equal(COMBINED_SIZE_MB, 213.16);
  assert.deepEqual(ID2LABEL, { 0: "human", 1: "ai" });
  assert.deepEqual(LABEL_ORDER, ["human", "ai"]);
  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 3);
  assert.equal(WILD_STRESS_GROUPS.length, 4);
  assert.equal(REGISTER_LABELS.length, 5);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

// ── 2. Score Normalization, Real nanCount & Stylometry Telemetry ─────────────

test("normalizeScores computes AI margin, Shannon entropy (0-1 bit), LABEL_n mapping, and real nanCount", () => {
  const clean = normalizeScores([
    { label: "ai", score: 0.92 },
    { label: "human", score: 0.08 },
  ]);
  assert.equal(clean.nanCount, 0);
  assert.equal(clean.topLabel, "ai");
  assert.ok(Math.abs(clean.aiMargin - 0.84) < 1e-6);
  assert.ok(clean.entropyBits > 0.3 && clean.entropyBits < 0.5);

  const mapped = normalizeScores([
    { label: "LABEL_0", score: 0.78 },
    { label: "LABEL_1", score: Number.NaN },
  ]);
  assert.equal(mapped.nanCount, 1);
  assert.equal(mapped.topLabel, "human");
  assert.equal(mapped.byLabel.ai, 0);

  const stats = computeStylometricStats(
    "Short note. However, this second sentence carries twelve distinct words for testing burstiness.",
  );
  assert.equal(stats.sentenceCount, 2);
  assert.ok(stats.wordCount >= 13);
  assert.ok(stats.burstinessCV > 0.5);
  assert.ok(stats.lexicalDiversityTTR > 0.7 && stats.lexicalDiversityTTR <= 1);
});

// ── 3. Prefix Scaling Curve & Sliding Paragraph Chunks ───────────────────────

test("buildPrefixScalingSteps and buildSlidingParagraphChunks calibrate lengths cleanly", () => {
  const words = Array.from({ length: 140 }, (_, i) => `word${i + 1}`).join(" ");
  const steps = buildPrefixScalingSteps(words);
  assert.deepEqual(
    steps.map((s) => s.wordCount),
    [16, 32, 64, 128, 140],
  );
  assert.equal(steps.at(-1).isFullText, true);

  const multiPara = [
    "Paragraph one introduces the field study in plain human detail.",
    "Paragraph two switches abruptly into formulaic transition prose.",
    "Paragraph three summarizes concrete repair measurements from the dock.",
  ].join("\n\n");
  const paraChunks = buildSlidingParagraphChunks(multiPara);
  assert.equal(paraChunks.length, 3);
  assert.equal(paraChunks[0].mode, "paragraph");

  const winChunks = buildSlidingParagraphChunks(words, { windowWords: 60, strideWords: 30 });
  assert.ok(winChunks.length >= 3);
  assert.equal(winChunks[0].mode, "window");
  assert.equal(tokenizeWords(winChunks[0].text).length, 60);
});

// ── 4. RFC 4180 Ragged CSV, Triage Bands, OWASP CSV & Markdown Reports ───────

test("parseCsvRows, inspectCsvTable, parseBatchInput, triage bands, and formula-safe exports work accurately", () => {
  const raggedCsv = [
    "id,author,submission_text,note",
    'S1,alice,"In today\'s landscape, synergy drives efficiency.",check',
    'S2,bob,"Our ferry stalled ""twice"" outside Dover"', // ragged: missing 4th cell
  ].join("\n");

  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 3);
  assert.deepEqual(normalizeCsvRow(rows[2], 4), [
    "S2",
    "bob",
    'Our ferry stalled "twice" outside Dover',
    "",
  ]);

  const inspected = inspectCsvTable(raggedCsv);
  assert.equal(inspected.suggestedColIndex, 2);

  const parsedCsv = parseBatchInput(raggedCsv, "csv");
  assert.equal(parsedCsv.items.length, 2);
  assert.equal(parsedCsv.items[0].text, "In today's landscape, synergy drives efficiency.");
  assert.equal(parsedCsv.items[1].text, 'Our ferry stalled "twice" outside Dover');

  const parsedJson = parseBatchInput(
    JSON.stringify([{ id: "D1", text: "Local draft verification sample." }]),
    "json",
  );
  assert.equal(parsedJson.items[0].text, "Local draft verification sample.");
  assert.throws(() => parseBatchInput("{bad-json", "json"), /Invalid JSON/);
  assert.throws(() => parseBatchInput("only_header", "csv"), /at least 1 data row/);

  assert.equal(
    classifyTriageBand(0.92, { reviewThreshold: 0.65, flagThreshold: 0.85 }).band,
    "review-high",
  );
  assert.equal(
    classifyTriageBand(0.72, { reviewThreshold: 0.65, flagThreshold: 0.85 }).band,
    "review-mid",
  );
  assert.equal(
    classifyTriageBand(0.25, { reviewThreshold: 0.65, flagThreshold: 0.85 }).band,
    "pass",
  );

  const summary = summarizeBatchTriage(
    [
      { byLabel: { ai: 0.91, human: 0.09 }, entropyBits: 0.43, nanCount: 0 },
      { byLabel: { ai: 0.74, human: 0.26 }, entropyBits: 0.82, nanCount: 0 },
      { byLabel: { ai: 0.12, human: 0.88 }, entropyBits: 0.52, nanCount: 0 },
    ],
    { reviewThreshold: 0.65, flagThreshold: 0.85 },
  );
  assert.equal(summary.count, 3);
  assert.equal(summary.passCount, 1);
  assert.equal(summary.midReviewCount, 1);
  assert.equal(summary.highReviewCount, 1);

  assert.equal(csvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(csvCell("+12%"), "'+12%");
  assert.equal(csvCell("-45%"), "'-45%");
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(csvCell("  \t=1+1"), "'  \t=1+1");

  const emptyCsv = formatExportCsv([], ["rowNumber", "triageBand", "text"]);
  assert.equal(emptyCsv, "rowNumber,triageBand,text\r\n");

  const populatedCsv = formatExportCsv(
    [{ rowNumber: 1, triageBand: "Human Review", text: '=HYPERLINK("x")' }],
    ["rowNumber", "triageBand", "text"],
  );
  assert.equal(
    populatedCsv,
    'rowNumber,triageBand,text\r\n1,Human Review,"\'=HYPERLINK(""x"")"\r\n',
  );

  const md = formatTriageMarkdownReport(
    summary,
    [{
      rowNumber: 1,
      sourceLabel: "S1",
      aiProb: 0.91,
      humanProb: 0.09,
      wordCount: 8,
      text: "Test | pipe",
    }],
    { reviewThreshold: 0.65, flagThreshold: 0.85 },
  );
  assert.match(md, /Oxidane\/tmr-ai-text-detector/);
  assert.match(md, /Test \\\| pipe/);
});

// ── 5. Perturbations, Dynamic res.classNames NLI & Register Caveat Diagnosis ─

test("applyTextPerturbation, mapNliClassProbabilities, and buildProvenanceRegisterDiagnosis work accurately", () => {
  const md = "### Heading\n- **Bold:** Item one\n- Item two";
  assert.equal(applyTextPerturbation(md, "strip-markdown"), "Heading Bold: Item one Item two");
  assert.match(
    applyTextPerturbation("Organization streamlines efficiency", "inject-typos"),
    /[a-z]/,
  );
  assert.match(applyTextPerturbation("Short sentence.", "repetition-loop"), /clarity matters\./);

  const mapped = mapNliClassProbabilities(
    [
      {
        label: "Legal / Policy Boilerplate",
        logits: [-2.0, 3.1, -0.3],
        probs: [0.005, 0.96, 0.035],
      },
      { label: "Casual Conversational", logits: [1.4, -1.1, 0.2], probs: [0.74, 0.06, 0.2] },
    ],
    ["contradiction", "entailment", "neutral"],
  );
  assert.equal(mapped.indices.entailment, 1);
  assert.equal(mapped.indices.neutral, 2);
  assert.equal(mapped.indices.contradiction, 0);
  assert.equal(mapped.rows[0].entailment, 0.96);

  const s1High = normalizeScores([
    { label: "ai", score: 0.94 },
    { label: "human", score: 0.06 },
  ]);
  const diagLegal = buildProvenanceRegisterDiagnosis(s1High, [
    { label: "Legal / Policy Boilerplate", score: 0.91 },
  ]);
  assert.equal(diagLegal.riskLevel, "warn");
  assert.match(diagLegal.headline, /False-Positive Risk/i);

  const diagCorp = buildProvenanceRegisterDiagnosis(s1High, [
    { label: "Formulaic Corporate / Marketing", score: 0.88 },
  ]);
  assert.equal(diagCorp.riskLevel, "bad");
  assert.equal(formatSignedPts(-0.0001), "0.0 pts");
  assert.equal(formatSignedPts(0.84), "+84.0 pts");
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

test("TmrDetectorEngine enforces coalesced load, strict FIFO serialization, fatal teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new TmrDetectorEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 125.86 },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 125.86);

  const p1 = engine.classify("Passage one.");
  const p2 = engine.classify("Passage two.");
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 1);

  const firstId = spawned[0].posted.find((m) => m.type === "classify").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: firstId,
      topLabel: "human",
      topScore: 0.94,
      byLabel: { human: 0.94, ai: 0.06 },
      aiMargin: -0.88,
      entropyBits: 0.33,
      nanCount: 0,
      tokenCount: 4,
      ms: 52,
    },
  });
  await p1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 2);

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

test("ZeroShotRegisterClient enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new ZeroShotRegisterClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  const r1 = client.classify("Text 1", REGISTER_LABELS, false);
  const r2 = client.classify("Text 2", REGISTER_LABELS, false);
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "run").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: id1,
      scored: [{ label: "Formal Academic / Technical", score: 0.88 }],
      nli: [],
      classNames: ["contradiction", "entailment", "neutral"],
      ms: 110,
    },
  });
  await r1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 2);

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
    /pipeline\(\s*"text-classification",\s*"onnx-community\/tmr-ai-text-detector-ONNX"/,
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
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "tmr-detector.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\("\.\.\/zero-shot-text\/worker\.js",\s*import\.meta\.url\)/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    {
      rel: "models/tmr-ai-text-detector/index.html",
      canonical: "https://webai.show/models/tmr-ai-text-detector/",
    },
    {
      rel: "models/tmr-ai-text-detector/basics/index.html",
      canonical: "https://webai.show/models/tmr-ai-text-detector/basics/",
    },
    {
      rel: "models/tmr-ai-text-detector/practical/index.html",
      canonical: "https://webai.show/models/tmr-ai-text-detector/practical/",
    },
    {
      rel: "models/tmr-ai-text-detector/wild/index.html",
      canonical: "https://webai.show/models/tmr-ai-text-detector/wild/",
    },
    {
      rel: "models/tmr-ai-text-detector/multi-model/index.html",
      canonical: "https://webai.show/models/tmr-ai-text-detector/multi-model/",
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
      /modelId:\s*"onnx-community\/tmr-ai-text-detector-ONNX"/,
      `${rel} missing literal ONNX modelId`,
    );
    assert.match(html, /MIT/, `${rel} must disclose MIT license`);
    assert.match(
      html,
      /Oxidane\/tmr-ai-text-detector/,
      `${rel} must link/cite upstream Oxidane repo`,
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
  assert.match(ovHtml, /if \(!hasUploadError && !readingFile\) runClassify\(\);/);
  assert.match(ovHtml, /if \(!dropzone\.contains\(e\.relatedTarget\)\)/);
  assert.match(ovHtml, /window\.addEventListener\("drop", clearDragHover, true\)/);
  assert.match(ovHtml, /window\.addEventListener\("dragend", clearDragHover, true\)/);
  assert.match(
    ovHtml,
    /dispose:\s*async\s*\(\)\s*=>\s*\{[\s\S]*?hasUploadError = false;[\s\S]*?onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?hasUploadError = false;[\s\S]*?setStatus\(""\);/,
  );

  // Basics independent busy flags
  const baHtml = fs.readFileSync(path.join(MODEL_DIR, "basics", "index.html"), "utf8");
  assert.match(baHtml, /let chunkBusy = false;/);
  assert.match(baHtml, /let curveBusy = false;/);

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

  // Multi-model pack + group: false + label + Stage 2 literal modelId + s1ReleasedAt + getSnapshot
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/label:\s*"Stage [12]\s*·/g) || []).length, 2);
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /mapNliClassProbabilities\(/);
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
    hfId: "onnx-community/tmr-ai-text-detector-ONNX",
    task: "text-classification",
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
