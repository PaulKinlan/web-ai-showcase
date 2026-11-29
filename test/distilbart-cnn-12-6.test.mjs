// Unit, length/beam validator, ROUGE-L / extractive overlap / faithfulness heuristic,
// BPE piece & 1024-token truncation audit, TXT/MD/JSON/OWASP-CSV parsers & exporters,
// mocked worker FIFO/lifecycle, NON_LITERAL_STAGE_PATTERNS, and static-contract tests
// for models/distilbart-cnn-12-6/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  alignNliResultsToSentences,
  ARCHITECTURE_NAME,
  ARCHITECTURE_STAGES,
  BASICS_PRESETS,
  buildSummaryFaithfulnessHypothesis,
  calcCompressionStats,
  calcTokensPerSec,
  clampMaxLength,
  clampMinLength,
  clampNumBeams,
  COMBINED_SIZE_MB,
  computeExtractiveOverlap,
  computeFaithfulnessHeuristics,
  computeRougeL,
  computeTruncationAudit,
  computeWordDiff,
  csvCell,
  DECODER_LAYERS,
  DECODER_SIZE_BYTES,
  ENCODER_LAYERS,
  ENCODER_SIZE_BYTES,
  extractLeadK,
  formatBpePieces,
  formatCsvMatrix,
  formatDurationMs,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  HF_TASK,
  MAX_POSITION_EMBEDDINGS,
  MODEL_ID,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  normalizeLengthRange,
  OVERVIEW_PRESETS,
  parseBatchJson,
  parseBatchTextBriefs,
  parseCsvRows,
  parseMarkdownSections,
  PIPELINE_TASK,
  PRACTICAL_CSV_PRESET,
  PRACTICAL_JSON_PRESET,
  PRACTICAL_MD_PRESET,
  PRACTICAL_TXT_PRESET,
  splitSummaryIntoBullets,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_BYTES,
  STAGE2_SIZE_MB,
  summarizeNliEntailment,
  SUPPORT_FILES_BYTES,
  UPSTREAM_MODEL_ID,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
  WILD_STRESS_PROBES,
} from "../models/distilbart-cnn-12-6/distilbart-core.mjs";
import {
  DistilBartEngine,
  ZeroShotEntailmentClient,
} from "../models/distilbart-cnn-12-6/distilbart-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "distilbart-cnn-12-6");

// ── 1. Model Metadata & Parameter Validators ──────────────────────────────────

test("model metadata and validators match live sshleifer/distilbart-cnn-12-6 and Xenova/distilbart-cnn-12-6", () => {
  assert.equal(UPSTREAM_MODEL_ID, "sshleifer/distilbart-cnn-12-6");
  assert.equal(MODEL_ID, "Xenova/distilbart-cnn-12-6");
  assert.equal(MODEL_LICENSE, "apache-2.0");
  assert.equal(HF_TASK, "summarization");
  assert.equal(PIPELINE_TASK, "summarization");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(ARCHITECTURE_NAME, "BartForConditionalGeneration");
  assert.equal(ENCODER_LAYERS, 12);
  assert.equal(DECODER_LAYERS, 6);
  assert.equal(MAX_POSITION_EMBEDDINGS, 1024);
  assert.equal(VOCAB_SIZE, 50_264);

  assert.equal(ENCODER_SIZE_BYTES, 205_100_092);
  assert.equal(DECODER_SIZE_BYTES, 155_102_167);
  assert.equal(SUPPORT_FILES_BYTES, 2_112_167);
  assert.equal(WASM_SIZE_BYTES, 362_314_426);
  assert.equal(WASM_SIZE_MB, 362.31);

  assert.equal(STAGE2_MODEL_ID, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_SIZE_BYTES, 87_246_587);
  assert.equal(STAGE2_SIZE_MB, 87.25);
  assert.equal(COMBINED_SIZE_MB, 449.56);

  assert.equal(clampNumBeams(0), 1);
  assert.equal(clampNumBeams(9), 4);
  assert.equal(clampMaxLength(5), 20);
  assert.equal(clampMaxLength(500), 220);
  assert.equal(clampMinLength(2, 90), 8);
  assert.equal(clampMinLength(120, 60), 56);
  assert.deepEqual(normalizeLengthRange(80, 40), { minLength: 36, maxLength: 40 });
  assert.equal(calcTokensPerSec(30, 500), 60);
  assert.equal(formatDurationMs(420), "420 ms");
  assert.equal(formatDurationMs(1970), "1.97 s");

  assert.equal(OVERVIEW_PRESETS.length, 4);
  assert.equal(BASICS_PRESETS.length, 3);
  assert.equal(WILD_STRESS_PROBES.length, 6);
  assert.equal(MULTI_MODEL_PRESETS.length, 3);
  assert.equal(ARCHITECTURE_STAGES.length, 4);
});

// ── 2. Compression, ROUGE-L, Overlap, Faithfulness, BPE & Truncation ──────────

test("compression, ROUGE-L, overlap, faithfulness heuristics, Lead-3, and BPE pieces", () => {
  const src =
    "Port engineers in Rotterdam opened a 4.2-kilometer electric rail link on Tuesday. It replaces 1,400 truck trips daily. The city council did NOT approve extra highway tolls.";
  const sum = "Rotterdam opened a 4.2-kilometer electric rail link replacing 1,400 truck trips.";

  const lead = extractLeadK(src, 2);
  assert.ok(lead.includes("Port engineers in Rotterdam"));
  assert.ok(!lead.includes("city council"));

  const comp = calcCompressionStats({
    inTokens: 171,
    outTokens: 39,
    inChars: 750,
    outChars: 185,
    inWords: 120,
    outWords: 30,
  });
  assert.equal(comp.tokenRatio, 4.38);
  assert.equal(comp.charReductionPct, 75.3);
  assert.equal(comp.wordReductionPct, 75);

  const rouge = computeRougeL(src, sum);
  assert.ok(rouge.f1 > 0.4 && rouge.f1 <= 1);
  assert.ok(rouge.precision > rouge.recall);

  const overlap = computeExtractiveOverlap(src, sum);
  assert.ok(overlap.copiedUnigramRate > 0.8);
  assert.ok(overlap.novelBigramRate >= 0 && overlap.novelBigramRate <= 1);

  const faithWarn = computeFaithfulnessHeuristics(src, sum);
  assert.equal(faithWarn.status, "warn");
  assert.equal(faithWarn.negationDropped, true);

  const faithBad = computeFaithfulnessHeuristics(src, "Rotterdam spent 999 million euros.");
  assert.equal(faithBad.status, "bad");
  assert.deepEqual(faithBad.novelNumbers, ["999"]);

  const diff = computeWordDiff("The red fox jumped", "The blue fox leaped");
  assert.equal(diff.identical, false);
  assert.ok(diff.tokens.some((t) => t.kind === "removed" && t.text === "red"));
  assert.ok(diff.tokens.some((t) => t.kind === "added" && t.text === "blue"));

  const truncOk = computeTruncationAudit(171);
  assert.equal(truncOk.truncated, false);
  assert.equal(truncOk.truncatedTokens, 0);

  const truncOver = computeTruncationAudit(1280);
  assert.equal(truncOver.truncated, true);
  assert.equal(truncOver.retainedTokens, 1024);
  assert.equal(truncOver.truncatedTokens, 256);

  const bpe = formatBpePieces(["<s>", "The", "ĠEiffel", "ĠTower", "ing", "</s>"], [
    0,
    133,
    412,
    513,
    154,
    2,
  ]);
  assert.equal(bpe.specialCount, 2);
  assert.equal(bpe.wordCount, 3);
  assert.equal(bpe.subwordCount, 1);
  assert.equal(bpe.pieces[0].kind, "special");
  assert.equal(bpe.pieces[2].kind, "start");
  assert.equal(bpe.pieces[4].kind, "subword");
});

// ── 3. Batch Parsers, Formula-Safe CSV, Markdown/JSON & NLI Audit ─────────────

test("TXT/MD/CSV/JSON parsers, OWASP formula-safe CSV, exports, and NLI summary", () => {
  const txtDocs = parseBatchTextBriefs(PRACTICAL_TXT_PRESET);
  assert.equal(txtDocs.length, 3);

  const mdDocs = parseMarkdownSections(PRACTICAL_MD_PRESET);
  assert.equal(mdDocs.length, 3);
  assert.equal(mdDocs[0].title, "Q4 Infrastructure Budget Memo");

  const jsonDocs = parseBatchJson("\uFEFF" + PRACTICAL_JSON_PRESET);
  assert.equal(jsonDocs.length, 3);
  assert.equal(jsonDocs[0].id, "legal-01");

  const csvRows = parseCsvRows(PRACTICAL_CSV_PRESET);
  assert.equal(csvRows.length, 4);
  assert.deepEqual(normalizeCsvRow(["a", "b"], 3), ["a", "b", ""]);

  assert.equal(csvCell("=SUM(A1:A3)"), "'=SUM(A1:A3)");
  assert.equal(csvCell("  +cmd"), "'  +cmd");
  assert.equal(csvCell("-10"), "'-10");
  assert.equal(csvCell("@evil"), "'@evil");
  assert.equal(csvCell("\t=1"), "'\t=1");

  assert.equal(formatExportCsv([], ["a", "b"]), "a,b\r\n");
  assert.equal(
    formatCsvMatrix([["h1", "h2"], ["=1+1", "safe, ok"]]),
    'h1,h2\r\n\'=1+1,"safe, ok"\r\n',
  );
  assert.ok(formatExportJson({ upstreamModel: UPSTREAM_MODEL_ID }).endsWith("\n"));
  const mdOut = formatExportMarkdown([
    {
      title: "Doc 1",
      summary: "Short.",
      inTokens: 100,
      outTokens: 20,
      tokenRatio: "5.00",
      rougeLF1: "0.500",
      ms: 250,
    },
  ]);
  assert.ok(mdOut.includes("sshleifer/distilbart-cnn-12-6"));

  assert.equal(splitSummaryIntoBullets("First sentence. Second sentence.").length, 2);
  assert.equal(
    buildSummaryFaithfulnessHypothesis("The tower is tall."),
    "stating that The tower is tall",
  );

  const nliAudit = summarizeNliEntailment(
    [
      { label: "stating that A", probs: [0.05, 0.85, 0.10] },
      { label: "stating that B", probs: [0.78, 0.12, 0.10] },
    ],
    ["contradiction", "entailment", "neutral"],
  );
  assert.equal(nliAudit.supportedCount, 1);
  assert.equal(nliAudit.contradictedCount, 1);
  assert.equal(nliAudit.overallTier, "bad");

  // Stage 2 zero-shot-text/worker.js sorts res.nli descending by score; verify
  // alignNliResultsToSentences & summarizeNliEntailment re-align 1:1 to caller sentence order,
  // including duplicate hypothesis strings via FIFO queue buckets and safe fallback when missing.
  const outOfOrderSentences = [
    "First claim failed.",
    "Second claim passed.",
    "First claim failed.",
    "Missing fallback.",
  ];
  const mockReorderedNli = [
    { label: "stating that Second claim passed", probs: [0.02, 0.94, 0.04] },
    { label: "stating that First claim failed", probs: [0.81, 0.09, 0.10] },
    { label: "stating that First claim failed", probs: [0.15, 0.65, 0.20] },
  ];
  const alignedRaw = alignNliResultsToSentences(mockReorderedNli, outOfOrderSentences);
  assert.equal(alignedRaw.length, 4);
  assert.equal(alignedRaw[0].sentence, "First claim failed.");
  assert.equal(alignedRaw[0].probs[0], 0.81);
  assert.equal(alignedRaw[1].sentence, "Second claim passed.");
  assert.equal(alignedRaw[1].probs[1], 0.94);
  assert.equal(alignedRaw[2].sentence, "First claim failed.");
  assert.equal(alignedRaw[2].probs[1], 0.65);
  assert.equal(alignedRaw[3].missing, true);

  const alignedAudit = summarizeNliEntailment(
    [mockReorderedNli[0], mockReorderedNli[1], mockReorderedNli[2]],
    ["contradiction", "entailment", "neutral"],
    outOfOrderSentences.slice(0, 3),
  );
  assert.equal(alignedAudit.rows[0].sentence, "First claim failed.");
  assert.equal(alignedAudit.rows[0].verdict, "Contradicts Source");
  assert.equal(alignedAudit.rows[0].contradiction, 0.81);
  assert.equal(alignedAudit.rows[1].sentence, "Second claim passed.");
  assert.equal(alignedAudit.rows[1].verdict, "Entailed by Source");
  assert.equal(alignedAudit.rows[1].entailment, 0.94);
  assert.equal(alignedAudit.rows[2].sentence, "First claim failed.");
  assert.equal(alignedAudit.rows[2].verdict, "Entailed by Source");
  assert.equal(alignedAudit.rows[2].entailment, 0.65);
});

// ── 4. Mocked Worker Clients: Coalesced Load, FIFO & err.isDisposed ───────────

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

test("DistilBartEngine enforces coalesced load, FIFO serialization, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new DistilBartEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 362.31 },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 362.31);

  const s1 = engine.summarize("Article one.", { minLength: 20, maxLength: 60 });
  const s2 = engine.compareLengths("Article two.", []);
  assert.equal(spawned[0].posted.filter((m) => m.type === "summarize").length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "compareLengths").length, 0);

  const firstId = spawned[0].posted.find((m) => m.type === "summarize").id;
  spawned[0].emit("message", {
    data: { type: "summaryResult", id: firstId, summary: "Summary one.", ms: 150, nanCount: 0 },
  });
  const r1 = await s1;
  assert.equal(r1.summary, "Summary one.");
  assert.equal(spawned[0].posted.filter((m) => m.type === "compareLengths").length, 1);

  engine.dispose("Released");
  await assert.rejects(s2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.type === "dispose"));
});

test("ZeroShotEntailmentClient enforces FIFO serialization and terminate-only dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new ZeroShotEntailmentClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  const c1 = client.classify("Source text.", ["stating that Claim 1"], true);
  const c2 = client.classify("Source text.", ["stating that Claim 2"], true);
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "run").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: id1,
      classNames: ["contradiction", "entailment", "neutral"],
      nli: [],
    },
  });
  await c1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 2);

  client.dispose("Released");
  await assert.rejects(c2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.equal(spawned[0].posted.some((m) => m.type === "dispose"), false);
});

// ── 5. Static Contract, NON_LITERAL_STAGE_PATTERNS & Show-the-Code Boundaries ─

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
  assert.match(workerSrc, /pipeline\(\s*"summarization",\s*"Xenova\/distilbart-cnn-12-6"/);
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);

  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "distilbart-client.js"), "utf8");
  assert.match(clientSrc, /\.\.\/\.\.\/models\/zero-shot-text\/worker\.js/);

  const routes = [
    {
      rel: "models/distilbart-cnn-12-6/index.html",
      canonical: "https://webai.show/models/distilbart-cnn-12-6/",
    },
    {
      rel: "models/distilbart-cnn-12-6/basics/index.html",
      canonical: "https://webai.show/models/distilbart-cnn-12-6/basics/",
    },
    {
      rel: "models/distilbart-cnn-12-6/practical/index.html",
      canonical: "https://webai.show/models/distilbart-cnn-12-6/practical/",
    },
    {
      rel: "models/distilbart-cnn-12-6/wild/index.html",
      canonical: "https://webai.show/models/distilbart-cnn-12-6/wild/",
    },
    {
      rel: "models/distilbart-cnn-12-6/multi-model/index.html",
      canonical: "https://webai.show/models/distilbart-cnn-12-6/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing <nav class="crumbs">`);
    assert.match(html, /createModelLoader\(/, `${rel} missing createModelLoader`);
    assert.match(html, /label:\s*"DistilBART CNN 12-6"/, `${rel} missing explicit label`);
    assert.match(
      html,
      /modelId:\s*"Xenova\/distilbart-cnn-12-6"/,
      `${rel} missing literal modelId`,
    );
    assert.match(html, /Apache-2\.0/, `${rel} must disclose Apache-2.0`);
    assert.match(html, /details class="show-code"/, `${rel} missing Show the code`);
    assert.match(html, /<summary>Show the code — /, `${rel} must use Show the code — summary`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
  }

  // Overview checks
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(overviewHtml, /sshleifer\/distilbart-cnn-12-6/);
  assert.match(overviewHtml, /Xenova\/distilbart-cnn-12-6/);
  assert.match(overviewHtml, /\bsummarization\b/);
  assert.doesNotMatch(overviewHtml, /stopPropagation\(/);

  // Wild: EVERY textarea must carry aria-labelledby
  const wildHtml = fs.readFileSync(path.join(MODEL_DIR, "wild", "index.html"), "utf8");
  const wildTextareas = [...wildHtml.matchAll(/<textarea\b[^>]*>/g)];
  assert.equal(wildTextareas.length, 1);
  for (const m of wildTextareas) {
    assert.match(m[0], /\baria-labelledby="[^"]+"/);
  }

  // Practical: multiple file input, monotonic renderSeq, ragged CSV alignment, no stopPropagation
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(practicalHtml, /<input[\s\S]*?type="file"[\s\S]*?\bmultiple\b/);
  assert.match(practicalHtml, /let renderSeq = 0;/);
  assert.match(practicalHtml, /const myRender = \+\+renderSeq;/);
  assert.match(practicalHtml, /if \(myRender !== renderSeq\) return false;/);
  assert.match(practicalHtml, /normalizeCsvRow\(cellGrid\[r\], header\.length\)/);
  assert.doesNotMatch(practicalHtml, /stopPropagation\(/);

  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "distilbart.css"), "utf8");
  assert.match(cssSrc, /:focus-within/);
  assert.match(cssSrc, /:has\(input:focus-visible\)/);

  // Multi-model: Pack Bar above stage cards, group: false x2, literal IDs, getSnapshot()
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.ok(mmHtml.indexOf("data-model-pack") < mmHtml.indexOf('id="loader-1"'));
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(mmHtml, /label:\s*"DeBERTa-v3 Zero-Shot NLI"/);
  assert.match(mmHtml, /getSnapshot/);
  assert.match(mmHtml, /clearStage2\(/);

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

  // Verify ID extraction patterns only extract loaded ONNX IDs (never upstreamModel)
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
    ["Xenova/distilbart-cnn-12-6", "Xenova/nli-deberta-v3-xsmall"],
  );

  // Schema validation for conformance.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must pass validateSuite()");
  assert.deepEqual(suite.identity, {
    hfId: "sshleifer/distilbart-cnn-12-6",
    task: "summarization",
    backend: "wasm",
  });

  // Schema validation for _questions.json if present
  const critiquePath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(critiquePath)) {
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
  }
});
