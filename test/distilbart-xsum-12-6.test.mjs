// Unit, XSum compression & novel n-gram abstractiveness, ROUGE-1/2 overlap,
// hallucinated-entity & numeric-claim detector, RFC 4180 ragged-safe CSV + JSON/MD/TXT batch
// parsers, OWASP formula-safe CSV + Markdown digest export, dynamic res.classNames NLI mapping,
// mocked worker FIFO/dispose, NON_LITERAL_STAGE_PATTERNS, and static-contract tests for
// models/distilbart-xsum-12-6/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  ARCH_NAME,
  ATTENTION_HEADS,
  BASICS_PRESETS,
  buildFactualAuditHypotheses,
  buildHeadlineAuditVerdict,
  COMBINED_SIZE_MB,
  computeAbstractivenessMetrics,
  computeCompressionMetrics,
  computeRougeOverlap,
  csvCell,
  D_MODEL,
  DECODER_LAYERS,
  DEFAULT_GENERATION_CONFIG,
  detectPotentialHallucinations,
  ENCODER_LAYERS,
  extractLeadSentence,
  FFN_DIM,
  formatBatchMarkdownDigest,
  formatExportCsv,
  formatExportJson,
  inspectCsvTable,
  mapNliClassProbabilities,
  MAX_POSITION_EMBEDDINGS,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  ONNX_MODEL_ID,
  OVERVIEW_PRESETS,
  parseBatchInput,
  parseCsvRows,
  PIPELINE_TASK,
  PRACTICAL_PRESETS,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_ONNX_BYTES,
  STAGE2_SIZE_MB,
  UPSTREAM_MODEL_ID,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_ONNX_BYTES,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
  WILD_PROBES,
} from "../models/distilbart-xsum-12-6/xsum-core.mjs";
import { XSumEngine, ZeroShotNliAuditClient } from "../models/distilbart-xsum-12-6/xsum-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "distilbart-xsum-12-6");

// ── 1. Grounded Model Metadata & Exact config.json Schema ────────────────────

test("model metadata and config.json constants match HF Xenova/distilbart-xsum-12-6", () => {
  assert.equal(UPSTREAM_MODEL_ID, "sshleifer/distilbart-xsum-12-6");
  assert.equal(ONNX_MODEL_ID, "Xenova/distilbart-xsum-12-6");
  assert.equal(MODEL_LICENSE, "Apache-2.0");
  assert.equal(PIPELINE_TASK, "summarization");
  assert.equal(ARCH_NAME, "BartForConditionalGeneration");
  assert.equal(ENCODER_LAYERS, 12);
  assert.equal(DECODER_LAYERS, 6);
  assert.equal(D_MODEL, 1024);
  assert.equal(ATTENTION_HEADS, 16);
  assert.equal(FFN_DIM, 4096);
  assert.equal(VOCAB_SIZE, 50_264);
  assert.equal(MAX_POSITION_EMBEDDINGS, 1024);
  assert.equal(DEFAULT_GENERATION_CONFIG.min_length, 11);
  assert.equal(DEFAULT_GENERATION_CONFIG.max_length, 62);
  assert.equal(DEFAULT_GENERATION_CONFIG.length_penalty, 0.5);
  assert.equal(DEFAULT_GENERATION_CONFIG.num_beams, 6);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_ONNX_BYTES, 360_202_259);
  assert.equal(WASM_SIZE_BYTES, 362_315_140);
  assert.equal(WASM_SIZE_MB, 362.32);
  assert.equal(STAGE2_MODEL_ID, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(STAGE2_ONNX_BYTES, 87_246_587);
  assert.equal(STAGE2_SIZE_MB, 87.25);
  assert.equal(COMBINED_SIZE_MB, 449.57);
  assert.equal(OVERVIEW_PRESETS.length, 6);
  assert.equal(BASICS_PRESETS.length, 3);
  assert.equal(Object.keys(PRACTICAL_PRESETS).length, 3);
  assert.equal(WILD_PROBES.length, 6);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

// ── 2. Compression, Abstractiveness, ROUGE & Hallucination Detection ─────────

test("computeCompressionMetrics and computeAbstractivenessMetrics score XSum 1-sentence style", () => {
  const src = OVERVIEW_PRESETS[0].text;
  const xsumOut =
    "The Eiffel Tower in Paris has been officially opened, 60 years after it was built.";
  const comp = computeCompressionMetrics(src, xsumOut, 171, 20);
  assert.equal(comp.sentenceCount, 1);
  assert.equal(comp.isSingleSentence, true);
  assert.ok(comp.tokenCompressionRatio > 8);
  assert.ok(comp.charReductionPct > 80);

  const abst = computeAbstractivenessMetrics(src, xsumOut);
  assert.ok(abst.novelBigramPct > 40, "XSum paraphrase should have high novel bigram %");
  assert.equal(abst.styleBand, "Extreme XSum abstractive");

  const lead = extractLeadSentence(src);
  const leadAbst = computeAbstractivenessMetrics(src, lead);
  assert.equal(leadAbst.novelBigramPct, 0);
  assert.equal(leadAbst.styleBand, "Extractive-leaning");
});

test("computeRougeOverlap and detectPotentialHallucinations catch ungrounded entities & numbers", () => {
  const r = computeRougeOverlap(
    "The Eiffel Tower is the tallest structure in Paris.",
    "The Eiffel Tower in Paris is famous.",
  );
  assert.ok(r.rouge1.f1 > 60);
  assert.ok(r.rouge2.f1 > 30);

  // Real observed XSum hallucination on 1-line input:
  const hall = detectPotentialHallucinations(
    "The local library will close at 4pm on Friday for electrical maintenance.",
    "The National Library of Ireland in Belfast is to close for the weekend.",
  );
  assert.ok(hall.ungroundedEntities.includes("National Library"));
  assert.ok(hall.ungroundedEntities.includes("Ireland"));
  assert.ok(hall.ungroundedEntities.includes("Belfast"));
  assert.equal(hall.riskTier, "high");

  const hallNum = detectPotentialHallucinations(
    "The tower was built in 1889.",
    "The Eiffel Tower opened 60 years later in Paris.",
  );
  assert.ok(hallNum.ungroundedNumbers.includes("60 years"));
  assert.equal(hallNum.riskTier, "high");
});

// ── 3. RFC 4180 CSV, JSON, MD/TXT Parsers & OWASP Formula-Safe Exports ───────

test("parseCsvRows, inspectCsvTable, parseBatchInput, OWASP csvCell, and Markdown deck", () => {
  const raggedCsv = [
    "id,desk,article",
    '1,Sci,"Quoted, with comma"',
    "2,Policy",
    '3,Tech,"Line one\nLine two"',
  ].join("\n");
  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 4);
  assert.deepEqual(normalizeCsvRow(rows[2], 3), ["2", "Policy", ""]);

  const table = inspectCsvTable(raggedCsv);
  assert.equal(table.suggestedColIndex, 2);

  const parsedCsv = parseBatchInput(PRACTICAL_PRESETS.newsCsv.content, "csv");
  assert.equal(parsedCsv.items.length, 6);
  assert.equal(parsedCsv.selectedColIndex, 2);

  const parsedJson = parseBatchInput(PRACTICAL_PRESETS.briefDeckJson.content, "json");
  assert.equal(parsedJson.items.length, 4);

  const parsedMd = parseBatchInput(
    "# Heading\nFirst brief paragraph.\n\nSecond brief paragraph.",
    "lines",
  );
  assert.equal(parsedMd.items.length, 2);
  assert.equal(parsedMd.items[0].text, "First brief paragraph.");

  // OWASP formula neutralization
  assert.equal(csvCell("=CMD()"), "'=CMD()");
  assert.equal(csvCell(" +SUM(A1)"), "' +SUM(A1)");
  assert.equal(csvCell("-1+1"), "'-1+1");
  assert.equal(csvCell("@alert"), "'@alert");

  const emptyCsv = formatExportCsv([], ["rowNumber", "headline"]);
  assert.equal(emptyCsv, "rowNumber,headline\r\n");

  const md = formatBatchMarkdownDigest({
    summary: {
      count: 1,
      singleSentenceCount: 1,
      meanRatio: 8.5,
      meanNovelBigramPct: 44.0,
      flaggedHallucinationCount: 0,
    },
    rows: [
      {
        rowNumber: 1,
        sourceLabel: "wire-01",
        tokenCompressionRatio: 8.5,
        novelBigramPct: 44.0,
        riskTier: "low",
        headline: "Deep coral reef mapped off the Azores.",
      },
    ],
  });
  assert.match(md, /sshleifer\/distilbart-xsum-12-6/);
  assert.match(md, /Deep coral reef mapped off the Azores\./);
});

// ── 4. Dynamic res.classNames NLI Mapping & Verdict Builder ──────────────────

test("mapNliClassProbabilities maps dynamic classNames and buildHeadlineAuditVerdict scores risk", () => {
  const hyps = buildFactualAuditHypotheses('A train company "denied" cuts.');
  assert.equal(hyps.length, 3);

  const mapped = mapNliClassProbabilities(
    [
      { label: hyps[0], probs: [0.05, 0.85, 0.1], logits: [-1.2, 2.3, -0.4] },
      { label: hyps[1], probs: [0.08, 0.79, 0.13], logits: [-0.9, 1.9, -0.2] },
      { label: hyps[2], probs: [0.82, 0.06, 0.12], logits: [2.1, -1.1, -0.3] },
    ],
    ["contradiction", "entailment", "neutral"],
  );
  assert.deepEqual(mapped.classNames, ["contradiction", "entailment", "neutral"]);
  assert.ok(Math.abs(mapped.rows[0].entailment - 0.85) < 1e-9);
  assert.ok(Math.abs(mapped.rows[0].contradiction - 0.05) < 1e-9);
  assert.ok(Math.abs(mapped.rows[0].neutral - 0.1) < 1e-9);

  const goodVerdict = buildHeadlineAuditVerdict(
    { abstractiveness: { novelBigramPct: 38.0 }, compression: { tokenCompressionRatio: 7.2 } },
    mapped,
    { ungroundedCount: 0, ungroundedNumbers: [] },
    [{ label: hyps[1], score: 0.9 }, { label: hyps[2], score: 0.05 }],
  );
  assert.equal(goodVerdict.severity, "good");
  assert.equal(goodVerdict.tier, "Grounded Synthesis");

  const badVerdict = buildHeadlineAuditVerdict(
    { abstractiveness: { novelBigramPct: 60.0 }, compression: { tokenCompressionRatio: 4.0 } },
    mapped,
    { ungroundedCount: 3, ungroundedNumbers: ["£1.5m"] },
    [{ label: hyps[1], score: 0.3 }, { label: hyps[2], score: 0.5 }],
  );
  assert.equal(badVerdict.severity, "bad");
});

// ── 5. Mocked Worker Lifecycle, FIFO Serialization & err.isDisposed ──────────

function createMockWorkerFactory() {
  const spawned = [];
  const factory = (url) => {
    const listeners = { message: [], error: [], messageerror: [] };
    const w = {
      url: String(url),
      posted: [],
      terminated: false,
      addEventListener(type, fn) {
        if (!listeners[type]) listeners[type] = [];
        listeners[type].push(fn);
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

test("XSumEngine enforces coalesced load, strict FIFO, streaming, fatal teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new XSumEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 362.32 },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 362.32);

  const streamed = [];
  const p1 = engine.summarize("Article one.", { numBeams: 1 }, (txt) => streamed.push(txt));
  const p2 = engine.summarize("Article two.", { numBeams: 1 });
  assert.equal(spawned[0].posted.filter((m) => m.type === "summarize").length, 1);

  const firstId = spawned[0].posted.find((m) => m.type === "summarize").id;
  spawned[0].emit("message", { data: { type: "stream", id: firstId, text: "Headline" } });
  assert.deepEqual(streamed, ["Headline"]);

  spawned[0].emit("message", {
    data: {
      type: "result",
      id: firstId,
      summary: "Headline one.",
      inTokens: 12,
      outTokens: 4,
      ms: 85,
    },
  });
  await p1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "summarize").length, 2);

  engine.dispose("Released");
  await assert.rejects(p2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.type === "dispose"));

  const failLoad = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("error", { message: "WASM failed" });
  await assert.rejects(failLoad, /WASM failed/);
  assert.equal(spawned[1].terminated, true);
});

test("ZeroShotNliAuditClient enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new ZeroShotNliAuditClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  const r1 = client.classify("Source 1", ["consistent", "contradicted"], true);
  const r2 = client.classify("Source 2", ["consistent", "contradicted"], true);
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "run").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: id1,
      scored: [{ label: "consistent", score: 0.9 }],
      nli: [],
      classNames: ["contradiction", "entailment", "neutral"],
      ms: 72,
    },
  });
  await r1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 2);

  client.dispose("Released");
  await assert.rejects(r2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.equal(client.ready, false);
});

// ── 6. Static Contracts, NON_LITERAL_STAGE_PATTERNS, Show-Code & Schemas ─────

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
    /pipeline\(\s*"summarization",\s*"Xenova\/distilbart-xsum-12-6"/,
  );
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;[\s\S]*?enqueueOp/);
  assert.match(workerSrc, /await ensureLoaded\([\s\S]*?const myLoadEpoch = loadEpoch;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch \|\| err\?\.isDisposed\) return;/);

  // Client invariants
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "xsum-client.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\("\.\.\/zero-shot-text\/worker\.js",\s*import\.meta\.url\)/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    {
      rel: "models/distilbart-xsum-12-6/index.html",
      canonical: "https://webai.show/models/distilbart-xsum-12-6/",
    },
    {
      rel: "models/distilbart-xsum-12-6/basics/index.html",
      canonical: "https://webai.show/models/distilbart-xsum-12-6/basics/",
    },
    {
      rel: "models/distilbart-xsum-12-6/practical/index.html",
      canonical: "https://webai.show/models/distilbart-xsum-12-6/practical/",
    },
    {
      rel: "models/distilbart-xsum-12-6/wild/index.html",
      canonical: "https://webai.show/models/distilbart-xsum-12-6/wild/",
    },
    {
      rel: "models/distilbart-xsum-12-6/multi-model/index.html",
      canonical: "https://webai.show/models/distilbart-xsum-12-6/multi-model/",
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
      /modelId:\s*"Xenova\/distilbart-xsum-12-6"/,
      `${rel} missing literal ONNX modelId`,
    );
    assert.match(html, /Apache-2\.0/, `${rel} must disclose Apache-2.0`);
    assert.match(html, /details class="show-code"/, `${rel} missing Show the code`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
  }

  // Overview drag/drop + paste + readingFile + clearInputError + onDispose checks
  const ovHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ovHtml, /e\.preventDefault\(\)/);
  assert.doesNotMatch(ovHtml, /\.stopPropagation\s*\(/);
  assert.match(ovHtml, /if \(e\.defaultPrevented \|\| busy\) return;/);
  assert.match(ovHtml, /isEditableTarget/);
  assert.match(ovHtml, /let readingFile = false;/);
  assert.match(ovHtml, /function clearInputError\(\)/);
  assert.match(
    ovHtml,
    /finally\s*\{\s*if\s*\(myUpload === uploadSeq\)\s*\{\s*readingFile = false;\s*syncControls\(\);/,
  );
  assert.match(
    ovHtml,
    /if \(!hasInputError && !readingFile && inputText\.value\.trim\(\)\) runSummarize\(\);/,
  );
  assert.match(ovHtml, /if \(!dropzone\.contains\(e\.relatedTarget\)\)/);
  assert.match(ovHtml, /window\.addEventListener\("drop", clearDragHover, true\)/);
  assert.match(ovHtml, /window\.addEventListener\("dragend", clearDragHover, true\)/);
  assert.match(ovHtml, /accept="\.txt,\.md,\.csv,\.json,text\/plain"/);
  assert.match(
    ovHtml,
    /dispose:\s*async\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?setStatus\(""\);/,
  );

  // Basics independent busy flags + clearInputError
  const baHtml = fs.readFileSync(path.join(MODEL_DIR, "basics", "index.html"), "utf8");
  assert.match(baHtml, /let leadBusy = false;/);
  assert.match(baHtml, /let ablationBusy = false;/);
  assert.match(baHtml, /function clearInputError\(\)/);
  assert.match(baHtml, /basicsInput\.addEventListener\("input",[\s\S]*?clearInputError\(\)/);

  // Practical multiple upload + cancel + uploadSeq + renderSeq + readingFile + clearInputError + MD brief
  const prHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(prHtml, /multiple/);
  assert.match(prHtml, /let uploadSeq = 0;/);
  assert.match(prHtml, /let renderSeq = 0;/);
  assert.match(prHtml, /let readingFile = false;/);
  assert.match(prHtml, /function clearInputError\(\)/);
  assert.match(
    prHtml,
    /finally\s*\{\s*if\s*\(myUpload === uploadSeq\)\s*\{\s*readingFile = false;\s*syncControls\(\);/,
  );
  assert.match(prHtml, /cancelBtn/);
  assert.match(prHtml, /csvColSelect/);
  assert.match(prHtml, /formatBatchMarkdownDigest/);
  assert.match(prHtml, /window\.addEventListener\("drop", clearBatchDragHover, true\)/);
  assert.match(prHtml, /window\.addEventListener\("dragend", clearBatchDragHover, true\)/);
  assert.match(
    prHtml,
    /dispose:\s*async\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?setStatus\(""\);/,
  );

  // Wild mid-suite Cancel + clearInputError
  const wiHtml = fs.readFileSync(path.join(MODEL_DIR, "wild", "index.html"), "utf8");
  assert.match(wiHtml, /cancelSuiteBtn/);
  assert.match(wiHtml, /suiteSeq \+= 1/);
  assert.match(wiHtml, /wildSnapshot = null/);
  assert.match(wiHtml, /function clearInputError\(\)/);
  assert.match(wiHtml, /sandboxInput\.addEventListener\("input",[\s\S]*?clearInputError\(\)/);

  // Multi-model pack + group: false + label + Stage 2 literal modelId + getSnapshot() + state === "released" + clearInputError
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.match(mmHtml, /class="stage-cards"/);
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/label:\s*"Stage [12]\s*·/g) || []).length, 2);
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /mapNliClassProbabilities\(/);
  assert.match(mmHtml, /function clearInputError\(\)/);
  assert.match(mmHtml, /mmHeadline\.addEventListener\("input",[\s\S]*?clearInputError\(\)/);
  assert.match(mmHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /stage2Loader\.getSnapshot\?\.\(\)/);
  assert.match(mmHtml, /stage1Loader\.getSnapshot\?\.\(\)/);
  assert.equal((mmHtml.match(/\.state === "released"/g) || []).length, 2);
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
    hfId: "sshleifer/distilbart-xsum-12-6",
    task: "summarization",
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
