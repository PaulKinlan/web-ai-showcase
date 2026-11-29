// Unit, bioinformatics, 33-vocab tokenization & truncation, RFC 4180 ragged CSV, OWASP formula-safe
// CSV/Markdown/JSON exports, 8M vs 150M capacity comparison, mocked worker FIFO/dispose/cancel,
// NON_LITERAL_STAGE_PATTERNS, and static-contract tests for models/esm2-t30-150m-ur50d/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  AMINO_BY_GROUP,
  AMINO_LIST,
  buildDmsMatrix,
  buildEsmTokenChips,
  buildMaskedSequenceString,
  classifyVariantEffect,
  COMBINED_SIZE_MB,
  computeCapacityComparison,
  computeConservationIndex,
  computeDistributionMetrics,
  computeEntropy,
  computeEsmTokenDiagnostics,
  computeKlDivergence,
  computeLlr,
  computeLlrFromProbs,
  computePearson,
  computeSequenceProfile,
  computeSpearman,
  CONFIG_SIZE_BYTES,
  countMaskTokens,
  csvCell,
  ESM2_SCALING_TIERS,
  ESM_VOCAB,
  formatBatchMarkdownReport,
  formatExportCsv,
  formatExportJson,
  HIDDEN_SIZE,
  inspectCsvTable,
  INTERMEDIATE_SIZE,
  MASK_TOKEN,
  MASK_TOKEN_ID,
  MAX_POSITION_EMBEDDINGS,
  MAX_RESIDUE_TOKENS,
  MODEL_ARCH,
  MODEL_LICENSE,
  MODEL_TYPE,
  MULTI_MODEL_PRESETS,
  NUM_HEADS,
  NUM_LAYERS,
  ONNX_MODEL_ID,
  ONNX_SIZE_BYTES,
  OVERVIEW_PRESETS,
  parseBatchScanInput,
  parseFastaRecords,
  parseProteinInput,
  SPECIAL_TOKENS_MAP_SIZE_BYTES,
  STAGE1_MODEL_ID,
  STAGE1_SIZE_MB,
  TOKENIZER_CONFIG_SIZE_BYTES,
  TOKENIZER_SIZE_BYTES,
  TOTAL_PARAMS_M,
  TOTAL_SIZE_BYTES,
  UNK_TOKEN_ID,
  UPSTREAM_MODEL_ID,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_PROBE_GROUPS,
} from "../models/esm2-t30-150m-ur50d/esm2-150m-core.mjs";
import {
  Esm2150mEngine,
  Esm28mStage1Client,
} from "../models/esm2-t30-150m-ur50d/esm2-150m-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "esm2-t30-150m-ur50d");

// ── 1. Model Metadata & HF ?blobs=true Artifact Grounding ────────────────────

test("model metadata and ?blobs=true artifact sizes match Xenova/esm2_t30_150M_UR50D", () => {
  assert.equal(UPSTREAM_MODEL_ID, "facebook/esm2_t30_150M_UR50D");
  assert.equal(ONNX_MODEL_ID, "Xenova/esm2_t30_150M_UR50D");
  assert.equal(MODEL_LICENSE, "mit");
  assert.equal(MODEL_TYPE, "esm");
  assert.equal(MODEL_ARCH, "EsmForMaskedLM");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(ONNX_SIZE_BYTES, 151_633_416);
  assert.equal(TOKENIZER_SIZE_BYTES, 7_818);
  assert.equal(TOKENIZER_CONFIG_SIZE_BYTES, 135);
  assert.equal(CONFIG_SIZE_BYTES, 741);
  assert.equal(SPECIAL_TOKENS_MAP_SIZE_BYTES, 125);
  assert.equal(TOTAL_SIZE_BYTES, 151_642_235);
  assert.equal(WASM_SIZE_MB, 151.64);
  assert.equal(NUM_LAYERS, 30);
  assert.equal(NUM_HEADS, 20);
  assert.equal(HIDDEN_SIZE, 640);
  assert.equal(INTERMEDIATE_SIZE, 2560);
  assert.equal(TOTAL_PARAMS_M, 150);
  assert.equal(VOCAB_SIZE, 33);
  assert.equal(ESM_VOCAB.length, 33);
  assert.equal(MAX_POSITION_EMBEDDINGS, 1026);
  assert.equal(MAX_RESIDUE_TOKENS, 1024);
  assert.equal(MASK_TOKEN, "<mask>");
  assert.equal(MASK_TOKEN_ID, 32);
  assert.equal(UNK_TOKEN_ID, 3);
  assert.equal(STAGE1_MODEL_ID, "Xenova/esm2_t6_8M_UR50D");
  assert.equal(STAGE1_SIZE_MB, 8.06);
  assert.equal(COMBINED_SIZE_MB, 159.7);
  assert.equal(ESM2_SCALING_TIERS.length, 3);
  assert.equal(OVERVIEW_PRESETS.length, 6);
  assert.equal(WILD_PROBE_GROUPS.length, 4);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

// ── 2. Sequence, FASTA, <mask>, Truncation & 33-Token Diagnostics ────────────

test("FASTA parsing, <mask> extraction, 1024-residue truncation, and 33-vocab token chips work accurately", () => {
  const hfWidget = OVERVIEW_PRESETS[0].seq;
  assert.equal(countMaskTokens(hfWidget), 1);

  const parsed = parseProteinInput(`>sp|P0CG48|UBB\n${hfWidget}`);
  assert.equal(parsed.header, "sp|P0CG48|UBB");
  assert.equal(parsed.hasExplicitMask, true);
  assert.equal(parsed.maskPos, 20);
  assert.equal(parsed.length, 75);
  assert.equal(parsed.truncated, false);
  assert.equal(parsed.maskDroppedByTruncation, false);

  const longWithTrailingMask = `${"A".repeat(1030)}<mask>LLL`;
  const trunc = parseProteinInput(longWithTrailingMask);
  assert.equal(trunc.truncated, true);
  assert.equal(trunc.length, 1024);
  assert.equal(trunc.maskDroppedByTruncation, true);

  assert.equal(buildMaskedSequenceString("ACDE", 1, { insertMask: false }), "A<mask>DE");
  assert.equal(buildMaskedSequenceString("ACDE", 1, { insertMask: true }), "A<mask>CDE");

  const fastaMulti = parseFastaRecords(">seqA\nMQIFV\nKTLTG\n>seqB\nFVNQHLC");
  assert.equal(fastaMulti.length, 2);
  assert.equal(fastaMulti[0].id, "seqA");
  assert.equal(fastaMulti[0].sequence, "MQIFVKTLTG");
  assert.equal(fastaMulti[1].sequence, "FVNQHLC");

  const chips = buildEsmTokenChips([
    { id: 0, piece: "<cls>" },
    { id: 20, piece: "M" },
    { id: 26, piece: "U" },
    { id: 3, piece: "<unk>" },
    { id: 32, piece: "<mask>" },
    { id: 2, piece: "<eos>" },
  ]);
  assert.equal(chips[0].isSpecial, true);
  assert.equal(chips[1].isCanonicalAA, true);
  assert.equal(chips[2].isNonCanonical, true);
  assert.equal(chips[3].isUnknown, true);
  assert.equal(chips[4].isMask, true);

  const diag = computeEsmTokenDiagnostics(chips);
  assert.equal(diag.tokenCount, 6);
  assert.equal(diag.specialCount, 2);
  assert.equal(diag.canonicalCount, 1);
  assert.equal(diag.nonCanonicalCount, 1);
  assert.equal(diag.unkCount, 1);
  assert.equal(diag.maskCount, 1);
});

// ── 3. Bioinformatics Math, DMS Matrix & 8M vs 150M Capacity Comparison ──────

test("LLR, entropy, KL, Spearman, DMS matrix, and 8M vs 150M capacity comparison compute accurately", () => {
  assert.ok(Math.abs(computeLlr(-2.5, -0.5) - (-2.0)) < 1e-9);
  assert.ok(Math.abs(computeLlrFromProbs(0.1, 0.5) - Math.log(0.2)) < 1e-9);

  const uniform = Object.fromEntries(AMINO_LIST.map((a) => [a, 0.05]));
  assert.ok(Math.abs(computeEntropy(uniform) - Math.log2(20)) < 1e-6);
  assert.ok(computeConservationIndex(uniform) < 1e-6);

  const sharp = Object.fromEntries(AMINO_LIST.map((a) => [a, a === "C" ? 1 : 0]));
  assert.equal(computeEntropy(sharp), 0);
  assert.equal(computeConservationIndex(sharp), 1);

  const dist = computeDistributionMetrics([1, 2, Number.NaN, 3], 33);
  assert.equal(dist.nanCount, 1);
  assert.ok(Number.isFinite(dist.fullEntropyBits));

  assert.equal(classifyVariantEffect(0, true).tier, "wild-type");
  assert.equal(classifyVariantEffect(0.2, false).tier, "favorable");
  assert.equal(classifyVariantEffect(-1.2, false).tier, "tolerated");
  assert.equal(classifyVariantEffect(-3.5, false).tier, "ambiguous");
  assert.equal(classifyVariantEffect(-6.2, false).tier, "damaging");

  const prof = computeSequenceProfile("ACDEF");
  assert.equal(prof.length, 5);
  assert.ok(prof.mwDa > 500);

  const row0Probs = Object.fromEntries(AMINO_LIST.map((a) => [a, a === "E" ? 0.7 : 0.3 / 19]));
  const row1Probs = Object.fromEntries(AMINO_LIST.map((a) => [a, a === "C" ? 0.9 : 0.1 / 19]));
  const matrix = buildDmsMatrix(
    "EC",
    [
      { pos: 0, wt: "E", probs: row0Probs },
      { pos: 1, wt: "C", probs: row1Probs },
    ],
    AMINO_BY_GROUP,
  );
  assert.equal(matrix.length, 2);
  assert.equal(matrix.summary.variantCount, 38);
  assert.equal(matrix.summary.nanCount, 0);
  assert.equal(matrix.summary.mostConserved.wt, "C");

  const p8 = Object.fromEntries(
    AMINO_LIST.map((a, i) => [a, a === "E" ? 0.45 : a === "V" ? 0.05 : 0.01 + i * 0.002]),
  );
  const p150 = Object.fromEntries(
    AMINO_LIST.map((a, i) => [a, a === "E" ? 0.82 : a === "V" ? 0.005 : 0.004 + i * 0.001]),
  );
  const cmp = computeCapacityComparison({
    seq: "VHLTPE",
    pos: 5,
    mutAA: "V",
    s1: { probs: p8, nanCount: 0 },
    s2: { probs: p150, nanCount: 0 },
  });
  assert.equal(cmp.wt, "E");
  assert.equal(cmp.mut, "V");
  assert.ok(cmp.llr150 < cmp.llr8);
  assert.ok(cmp.klBits > 0);
  assert.ok(computeSpearman(p8, p150) > 0.5);
  assert.ok(computePearson(p8, p150) > 0.9);
  assert.ok(computeKlDivergence(p150, p8) > 0);
});

// ── 4. Ragged RFC 4180 CSV & OWASP Formula-Safe Exports ──────────────────────

test("ragged RFC 4180 CSV auto-column picker and OWASP formula-safe exports neutralize triggers", () => {
  const raggedCsv = [
    "target_id,gene,protein_sequence,clinical_note",
    'HBB_1,HBB,VHLTPEEKSAVTALWGKVNV,"Note, quoted"',
    "INS_B,INS,FVNQHLCGSHLVEALYLVC",
  ].join("\n");

  const table = inspectCsvTable(raggedCsv);
  assert.equal(table.headers[table.suggestedColIndex], "protein_sequence");
  assert.equal(table.rows[1].length, 4);

  const parsed = parseBatchScanInput(raggedCsv, "csv");
  assert.equal(parsed.items.length, 2);
  assert.equal(parsed.items[0].id, "HBB_1");
  assert.equal(parsed.items[1].sequence, "FVNQHLCGSHLVEALYLVC");

  assert.equal(csvCell("=CMD('calc')"), "'=CMD('calc')");
  assert.equal(csvCell("+1+1"), "'+1+1");
  assert.equal(csvCell("-2"), "'-2");
  assert.equal(csvCell("@SUM(A1)"), "'@SUM(A1)");
  assert.equal(csvCell("\t1+1"), "'\t1+1");

  const csvOut = formatExportCsv(
    [{ upstreamModel: UPSTREAM_MODEL_ID, note: "=1+1" }],
    ["upstreamModel", "note"],
  );
  assert.match(csvOut, /^upstreamModel,note\r\nfacebook\/esm2_t30_150M_UR50D,'=1\+1\r\n$/);

  const jsonOut = formatExportJson({ upstreamModel: UPSTREAM_MODEL_ID, count: 1 });
  assert.match(jsonOut, /"upstreamModel": "facebook\/esm2_t30_150M_UR50D"/);

  const mdOut = formatBatchMarkdownReport(
    {
      length: 0,
      rows: [],
      summary: { variantCount: 0, minLlr: 0, maxLlr: 0, nanCount: 0 },
    },
    { header: "test" },
  );
  assert.match(mdOut, /facebook\/esm2_t30_150M_UR50D/);
});

// ── 5. Mocked Web Worker FIFO, Cancel, Error Teardown & Dispose Tests ────────

function makeMockWorkerFactory() {
  const spawned = [];
  const factory = () => {
    const listeners = new Map();
    const posted = [];
    const w = {
      posted,
      terminated: false,
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      postMessage(msg) {
        posted.push(msg);
      },
      terminate() {
        w.terminated = true;
      },
      emit(type, evt) {
        for (const fn of listeners.get(type) || []) fn(evt);
      },
    };
    spawned.push(w);
    return w;
  };
  return { spawned, factory };
}

test("Esm2150mEngine enforces coalesced load, FIFO queue, cancelScan, and isDisposed rejection", async () => {
  const { spawned, factory } = makeMockWorkerFactory();
  const engine = new Esm2150mEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 151.64, vocabSize: 33 },
  });
  await Promise.all([l1, l2]);

  const p1 = engine.predict("MQIFVKTL", 2);
  const p2 = engine.predict("MQIFVKTL", 4);
  assert.equal(spawned[0].posted.filter((m) => m.type === "predict").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "predict").id;
  spawned[0].emit("message", { data: { type: "predict", id: id1, top: [{ aa: "I", prob: 0.9 }] } });
  const r1 = await p1;
  assert.equal(r1.top[0].aa, "I");
  assert.equal(spawned[0].posted.filter((m) => m.type === "predict").length, 2);

  engine.dispose("Released");
  await assert.rejects(p2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.ready, false);

  // Fatal worker error tears down and allows clean retry on next load().
  const l3 = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("error", { message: "boom" });
  await assert.rejects(l3, /boom/);
  assert.equal(spawned[1].terminated, true);

  const l4 = engine.load();
  assert.equal(spawned.length, 3);
  spawned[2].emit("message", { data: { type: "ready", device: "wasm" } });
  await l4;
  assert.equal(engine.ready, true);
});

test("Esm28mStage1Client enforces FIFO queue and isDisposed rejection", async () => {
  const { spawned, factory } = makeMockWorkerFactory();
  const client = new Esm28mStage1Client({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  const p1 = client.predict("VHLTPE", 5);
  const p2 = client.predict("VHLTPE", 3);
  assert.equal(spawned[0].posted.filter((m) => m.type === "predict").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "predict").id;
  spawned[0].emit("message", { data: { type: "predict", id: id1, probs: { E: 0.8 }, ms: 15 } });
  const r1 = await p1;
  assert.equal(r1.probs.E, 0.8);
  assert.equal(spawned[0].posted.filter((m) => m.type === "predict").length, 2);

  client.dispose("Released");
  await assert.rejects(p2, (err) => err?.isDisposed === true);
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
    /AutoTokenizer\.from_pretrained\(\s*"Xenova\/esm2_t30_150M_UR50D"/,
  );
  assert.match(
    workerSrc,
    /AutoModelForMaskedLM\.from_pretrained\(\s*"Xenova\/esm2_t30_150M_UR50D"/,
  );
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;[\s\S]*?enqueueOp/);
  assert.match(workerSrc, /disposeEpoch \+= 1;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch \|\| err\?\.isDisposed\) return;/);

  // Client invariants
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "esm2-150m-client.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\(\s*"\.\.\/esm-protein\/worker\.js",\s*import\.meta\.url,?\s*\)/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    {
      rel: "models/esm2-t30-150m-ur50d/index.html",
      canonical: "https://webai.show/models/esm2-t30-150m-ur50d/",
    },
    {
      rel: "models/esm2-t30-150m-ur50d/basics/index.html",
      canonical: "https://webai.show/models/esm2-t30-150m-ur50d/basics/",
    },
    {
      rel: "models/esm2-t30-150m-ur50d/practical/index.html",
      canonical: "https://webai.show/models/esm2-t30-150m-ur50d/practical/",
    },
    {
      rel: "models/esm2-t30-150m-ur50d/wild/index.html",
      canonical: "https://webai.show/models/esm2-t30-150m-ur50d/wild/",
    },
    {
      rel: "models/esm2-t30-150m-ur50d/multi-model/index.html",
      canonical: "https://webai.show/models/esm2-t30-150m-ur50d/multi-model/",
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
      /modelId:\s*"Xenova\/esm2_t30_150M_UR50D"/,
      `${rel} missing literal ONNX modelId`,
    );
    assert.match(html, /MIT/, `${rel} must disclose MIT license`);
    assert.match(
      html,
      /facebook\/esm2_t30_150M_UR50D/,
      `${rel} must link/cite upstream ESM-2 150M repo`,
    );
    assert.match(html, /details class="show-code"/, `${rel} missing Show the code`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
    assert.match(html, /function clearInputError\(\)/, `${rel} missing clearInputError()`);
    assert.match(
      html,
      /\.classList\.contains\("err"\)/,
      `${rel} must clear active .status.err on input edit`,
    );
  }

  // Overview drag/drop + paste + handleFiles + readingFile checks
  const ovHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ovHtml, /e\.preventDefault\(\)/);
  assert.doesNotMatch(ovHtml, /\.stopPropagation\s*\(/);
  assert.match(ovHtml, /if \(e\.defaultPrevented \|\| busy\) return;/);
  assert.match(ovHtml, /isEditableTarget/);
  assert.match(ovHtml, /async function handleFiles\(/);
  assert.match(ovHtml, /let readingFile = false;/);
  assert.match(
    ovHtml,
    /readingFile = false;\s*syncControls\(\);\s*if \(modelReady && !hasInputError && !readingFile\)/,
  );
  assert.match(ovHtml, /window\.addEventListener\("drop", clearDragHover, true\)/);
  assert.match(ovHtml, /window\.addEventListener\("dragend", clearDragHover, true\)/);

  // Practical cancel + multiple files + handleFiles + uploadSeq + renderSeq + readingFile checks
  const prHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(prHtml, /id="bulkFile"[\s\S]*?multiple/);
  assert.match(prHtml, /async function handleFiles\(/);
  assert.match(prHtml, /let uploadSeq = 0;/);
  assert.match(prHtml, /let renderSeq = 0;/);
  assert.match(prHtml, /let readingFile = false;/);
  assert.match(prHtml, /cancelBtn/);
  assert.match(prHtml, /csvColSelect/);
  assert.match(prHtml, /window\.addEventListener\("drop", clearBatchDragHover, true\)/);
  assert.match(prHtml, /window\.addEventListener\("dragend", clearBatchDragHover, true\)/);

  // Multi-model pack + group: false + label + Stage 1 literal modelId + s1ReleasedAt + getSnapshot
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.ok(
    mmHtml.indexOf("<div data-model-pack></div>") < mmHtml.indexOf('<div class="stage-cards">'),
  );
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/label:\s*"Stage [12]\s*·/g) || []).length, 2);
  assert.match(mmHtml, /modelId:\s*"Xenova\/esm2_t6_8M_UR50D"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /computeCapacityComparison\(/);
  assert.match(mmHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /getSnapshot\?\.\(\)/);
  assert.equal(
    (
      mmHtml.match(
        /siblingSnap\?\.isReleased\s*\|\|\s*siblingSnap\?\.operation\s*===\s*"releasing"\s*\|\|\s*siblingSnap\?\.operation\s*===\s*"clearing"/g,
      ) || []
    ).length,
    2,
  );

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
    hfId: "facebook/esm2_t30_150M_UR50D",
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
