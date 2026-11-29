// Unit, 49-label BIO schema, Unicode offset alignment, 3-mode redaction, zero-PII handoff,
// 8-point precision/recall sweep, RFC 4180 formula-safe CSV, mocked worker FIFO/dispose,
// NON_LITERAL_STAGE_PATTERNS, and static-contract tests for models/bert-small-pii-detection/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  alignTokensToText,
  BASICS_GROUND_TRUTH_SAMPLE,
  buildNormalizedIndexMap,
  COMBINED_SIZE_MB,
  cosineSimilarity,
  csvCell,
  ENTITY_TYPES,
  evaluateSpansAgainstGroundTruth,
  evaluateThresholdSweep,
  formatCsvMatrix,
  formatExportCsv,
  ID2LABEL,
  mergeBioSpans,
  MODEL_LICENSE,
  normalizeCsvRow,
  NUM_ENTITY_TYPES,
  NUM_LABELS,
  ONNX_MODEL_ID,
  parseBatchRecords,
  parseBioLabel,
  parseCsvRows,
  rankScrubbedTickets,
  redactText,
  RISK_TIERS,
  STAGE2_MODEL_ID,
  summarizeRiskPosture,
  UPSTREAM_MODEL_ID,
  verifyZeroPiiHandoff,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
  WILD_BENCHMARK_CASES,
} from "../models/bert-small-pii-detection/bert-pii-core.mjs";
import {
  ArcticEmbedClient,
  BertSmallPiiEngine,
} from "../models/bert-small-pii-detection/bert-pii.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "bert-small-pii-detection");

// ── 1. Model Metadata & Exact 49-Label BIO Schema ────────────────────────────

test("model metadata and exact 49-label BIO schema match live config.json", () => {
  assert.equal(UPSTREAM_MODEL_ID, "gravitee-io/bert-small-pii-detection");
  assert.equal(ONNX_MODEL_ID, "onnx-community/bert-small-pii-detection-ONNX");
  assert.equal(MODEL_LICENSE, "Apache-2.0");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_BYTES, 28_748_527);
  assert.equal(WASM_SIZE_MB, 28.75);
  assert.equal(STAGE2_MODEL_ID, "Snowflake/snowflake-arctic-embed-xs");
  assert.equal(COMBINED_SIZE_MB, 51.72);
  assert.equal(Object.keys(ID2LABEL).length, NUM_LABELS);
  assert.equal(NUM_LABELS, 49);
  assert.equal(ENTITY_TYPES.length, NUM_ENTITY_TYPES);
  assert.equal(NUM_ENTITY_TYPES, 24);
  assert.equal(ID2LABEL[0], "O");

  assert.deepEqual(Object.keys(RISK_TIERS).sort(), [
    "contact",
    "financial",
    "identity",
    "network",
    "temporal",
  ]);

  for (const item of ENTITY_TYPES) {
    assert.ok(RISK_TIERS[item.tier], `Unknown tier ${item.tier} for ${item.type}`);
    const [bId, iId] = item.bioIds;
    assert.equal(ID2LABEL[bId], `B-${item.type}`);
    assert.equal(ID2LABEL[iId], `I-${item.type}`);
  }
});

// ── 2. Unicode Alignment, BIO Span Merger & Real nanCount ────────────────────

test("buildNormalizedIndexMap, alignTokensToText, and mergeBioSpans handle WordPiece ## subwords & structured bridges", () => {
  const text = "User José Álvarez (jose@example.org) from 198.51.100.42 MAC 00:00:5E:00:53:AF.";
  const map = buildNormalizedIndexMap(text);
  assert.ok(map.norm.includes("jose alvarez"));

  const rawTokens = [
    { index: 1, word: "user", entity: "O", score: 0.99 },
    { index: 2, word: "jose", entity: "B-PERSON", score: 0.96 },
    { index: 3, word: "alva", entity: "I-PERSON", score: 0.95 },
    { index: 4, word: "##rez", entity: "B-PERSON", score: 0.92 },
    { index: 5, word: "(", entity: "O", score: 0.99 },
    { index: 6, word: "jose", entity: "B-EMAIL_ADDRESS", score: 0.97 },
    { index: 7, word: "@", entity: "O", score: 0.52 },
    { index: 8, word: "example", entity: "I-EMAIL_ADDRESS", score: 0.96 },
    { index: 9, word: ".", entity: "O", score: 0.51 },
    { index: 10, word: "org", entity: "I-EMAIL_ADDRESS", score: 0.95 },
    { index: 11, word: ")", entity: "O", score: 0.99 },
    { index: 12, word: "from", entity: "O", score: 0.99 },
    { index: 13, word: "198", entity: "B-IP_ADDRESS", score: 0.98 },
    { index: 14, word: ".", entity: "O", score: 0.6 },
    { index: 15, word: "51", entity: "I-IP_ADDRESS", score: 0.98 },
    { index: 16, word: ".", entity: "I-IP_ADDRESS", score: 0.97 },
    { index: 17, word: "100", entity: "I-IP_ADDRESS", score: 0.97 },
    { index: 18, word: ".", entity: "I-IP_ADDRESS", score: 0.97 },
    { index: 19, word: "42", entity: "I-IP_ADDRESS", score: 0.98 },
    { index: 20, word: "mac", entity: "O", score: 0.99 },
    { index: 21, word: "00", entity: "B-MAC_ADDRESS", score: 0.94 },
    { index: 22, word: ":", entity: "O", score: 0.55 },
    { index: 23, word: "00", entity: "I-MAC_ADDRESS", score: 0.94 },
    { index: 24, word: ":", entity: "I-MAC_ADDRESS", score: 0.94 },
    { index: 25, word: "5e", entity: "I-MAC_ADDRESS", score: 0.93 },
    { index: 26, word: ":", entity: "I-MAC_ADDRESS", score: 0.93 },
    { index: 27, word: "00", entity: "I-MAC_ADDRESS", score: 0.94 },
    { index: 28, word: ":", entity: "I-MAC_ADDRESS", score: 0.94 },
    { index: 29, word: "53", entity: "I-MAC_ADDRESS", score: 0.93 },
    { index: 30, word: ":", entity: "I-MAC_ADDRESS", score: 0.94 },
    { index: 31, word: "af", entity: "I-MAC_ADDRESS", score: 0.92 },
  ];

  const merged = mergeBioSpans(rawTokens, text, { minScore: 0.5 });
  assert.equal(merged.nanCount, 0);
  assert.deepEqual(
    merged.spans.map((s) => [s.type, s.text]),
    [
      ["PERSON", "José Álvarez"],
      ["EMAIL_ADDRESS", "jose@example.org"],
      ["IP_ADDRESS", "198.51.100.42"],
      ["MAC_ADDRESS", "00:00:5E:00:53:AF"],
    ],
  );

  // Leading O WordPiece root token before ##subword entity token is rescued as part of the same word
  const cardRes = mergeBioSpans(
    [
      { index: 1, word: "card", entity: "O", score: 0.99 },
      { index: 2, word: "411", entity: "O", score: 0.65 },
      { index: 3, word: "##1", entity: "B-CREDIT_CARD", score: 0.94 },
      { index: 4, word: "-", entity: "I-CREDIT_CARD", score: 0.92 },
      { index: 5, word: "1111", entity: "I-CREDIT_CARD", score: 0.95 },
    ],
    "card 4111-1111",
  );
  assert.deepEqual(
    cardRes.spans.map((s) => [s.type, s.text]),
    [["CREDIT_CARD", "4111-1111"]],
  );
});

test("parseBioLabel and real nanCount diagnostics", () => {
  assert.deepEqual(parseBioLabel("O"), { raw: "O", bioTag: "O", entityType: "O" });
  assert.deepEqual(parseBioLabel("B-IP_ADDRESS"), {
    raw: "B-IP_ADDRESS",
    bioTag: "B",
    entityType: "IP_ADDRESS",
  });
  assert.deepEqual(parseBioLabel("I-CREDIT_CARD"), {
    raw: "I-CREDIT_CARD",
    bioTag: "I",
    entityType: "CREDIT_CARD",
  });

  const { nanCount, tokens } = alignTokensToText(
    [
      { index: 1, word: "jordan", entity: "B-PERSON", score: Number.NaN },
      { index: 2, word: "vance", entity: "I-PERSON", score: 0.95 },
    ],
    "Jordan Vance",
  );
  assert.equal(nanCount, 1);
  assert.equal(tokens[0].score, 0);
  assert.equal(tokens[1].score, 0.95);
});

// ── 3. 3-Mode Redaction & Honest Zero-PII Handoff Verification ───────────────

test("redactText and verifyZeroPiiHandoff detect clean handoff and real overlaps honestly", () => {
  const text = "Jordan Vance emailed jordan.vance@example.org; notify Jordan Vance.";
  const spans = [
    { type: "PERSON", tier: "identity", start: 0, end: 12, score: 0.98 },
    { type: "EMAIL_ADDRESS", tier: "contact", start: 21, end: 45, score: 0.97 },
    { type: "PERSON", tier: "identity", start: 54, end: 66, score: 0.96 },
  ];

  const tagged = redactText(text, spans, { mode: "tag" });
  assert.equal(tagged.redactedText, "[PERSON_1] emailed [EMAIL_ADDRESS_1]; notify [PERSON_1].");
  assert.equal(tagged.redactedCount, 3);
  const cleanProof = verifyZeroPiiHandoff(tagged.redactedText, tagged.replacements);
  assert.equal(cleanProof.clean, true);
  assert.equal(cleanProof.checkedCount, 2);
  assert.equal(cleanProof.leakedCount, 0);

  // If a partial string still exists unredacted, verifyZeroPiiHandoff reports it honestly
  const partialProof = verifyZeroPiiHandoff(
    "Jordan Vance emailed [EMAIL_ADDRESS_1].",
    tagged.replacements,
  );
  assert.equal(partialProof.clean, false);
  assert.equal(partialProof.leakedCount, 1);
  assert.equal(partialProof.leakedItems[0].original, "Jordan Vance");

  const blocked = redactText(text, spans, { mode: "block" });
  assert.ok(!blocked.redactedText.includes("Jordan Vance"));
  assert.ok(blocked.redactedText.includes("████████████"));

  const surrogate = redactText(text, spans, { mode: "pseudonym" });
  assert.equal(
    surrogate.redactedText,
    "Alex Mercer emailed user1@example.invalid; notify Alex Mercer.",
  );

  const risk = summarizeRiskPosture([{ type: "PASSWORD", tier: "network" }]);
  assert.equal(risk.severity, "bad");
});

// ── 4. 8-Point Precision/Recall/F1 Threshold Sweep ───────────────────────────

test("evaluateThresholdSweep computes 8-point precision/recall/F1 metrics across thresholds", () => {
  const gt = BASICS_GROUND_TRUTH_SAMPLE.groundTruth;
  const allSpans = [
    { text: "Jordan Vance", type: "PERSON", score: 0.95 },
    { text: "jordan.vance@example.org", type: "EMAIL_ADDRESS", score: 0.91 },
    { text: "+1-415-555-0192", type: "PHONE_NUMBER", score: 0.82 },
    { text: "198.51.100.42", type: "IP_ADDRESS", score: 0.72 },
    { text: "4111-1111-1111-0192", type: "CREDIT_CARD", score: 0.61 },
    { text: "2026-04-12", type: "DATE_TIME", score: 0.44 },
    { text: "Customer", type: "TITLE", score: 0.25 }, // low-conf FP at 0.20
  ];

  const sweep = evaluateThresholdSweep(allSpans, gt);
  assert.equal(sweep.length, 8);
  const at02 = sweep.find((r) => r.threshold === 0.2);
  const at05 = sweep.find((r) => r.threshold === 0.5);
  const at09 = sweep.find((r) => r.threshold === 0.9);
  assert.equal(at02.tp, 6);
  assert.equal(at02.fp, 1);
  assert.equal(at05.tp, 5);
  assert.equal(at05.fn, 1);
  assert.equal(at09.tp, 2);
  assert.ok(at05.precision > at02.precision);
  assert.ok(at05.recall > at09.recall);
  assert.equal(WILD_BENCHMARK_CASES.length, 5);
});

// ── 5. Formula-Safe RFC 4180 CSV (incl. 0 rows) & Batch Parsers ──────────────

test("csvCell, formatExportCsv (explicit header on 0 rows), and parseBatchRecords handle CSV/JSON/NDJSON", () => {
  assert.equal(csvCell("=CMD()"), "'=CMD()");
  assert.equal(csvCell("+1-415-555-0192"), "'+1-415-555-0192");
  assert.equal(csvCell("-42"), "'-42");
  assert.equal(csvCell("@evil"), "'@evil");
  assert.equal(csvCell("  \t=1+1"), "'  \t=1+1");

  // Explicit header row emitted even on 0 rows
  const zeroCsv = formatExportCsv([], ["rowNumber", "riskLevel", "scrubbedText"]);
  assert.equal(zeroCsv, "rowNumber,riskLevel,scrubbedText\r\n");

  const oneCsv = formatExportCsv([{ rowNumber: 1, riskLevel: "bad", scrubbedText: "=bad" }], [
    "rowNumber",
    "riskLevel",
    "scrubbedText",
  ]);
  assert.equal(oneCsv, "rowNumber,riskLevel,scrubbedText\r\n1,bad,'=bad\r\n");

  const mat = formatCsvMatrix([
    ["colA", "colB"],
    ["+ok", 'hello, "world"'],
  ]);
  assert.equal(mat, 'colA,colB\r\n\'+ok,"hello, ""world"""\r\n');

  const csvParsed = parseBatchRecords('id,note\n1,"a, b"\n2,c', "csv");
  assert.equal(csvParsed.texts.length, 4);
  assert.deepEqual(normalizeCsvRow(["1"], 3), ["1", "", ""]);
  assert.equal(parseCsvRows('a,b\n1,"x""y"').length, 2);

  const ndjsonParsed = parseBatchRecords('{"a":1}\n{"b":2}', "ndjson");
  assert.equal(ndjsonParsed.texts.length, 2);
  assert.throws(() => parseBatchRecords('{"a":1}\nnot-json', "ndjson"), /Invalid NDJSON at line 2/);

  const jsonParsed = parseBatchRecords('[{"id":1},{"id":2}]', "json");
  assert.equal(jsonParsed.texts.length, 2);

  // Cosine ranking
  const ranked = rankScrubbedTickets([1, 0], [[0.2, 0.9], [0.95, 0.05]], [{ id: "a" }, {
    id: "b",
  }]);
  assert.equal(ranked[0].record.id, "b");
  assert.ok(cosineSimilarity([1, 0], [1, 0]) > 0.99);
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

test("BertSmallPiiEngine enforces coalesced load, strict FIFO serialization, fatal teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new BertSmallPiiEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 28.75 },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 28.75);

  const p1 = engine.analyze("First");
  const p2 = engine.analyze("Second");
  assert.equal(spawned[0].posted.filter((m) => m.type === "analyze").length, 1);

  const firstId = spawned[0].posted.find((m) => m.type === "analyze").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: firstId,
      spans: [],
      tokens: [],
      nanCount: 0,
      ms: 14,
      charsPerSec: 350,
    },
  });
  await p1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "analyze").length, 2);

  engine.dispose("Released");
  await assert.rejects(p2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.type === "dispose"));

  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(engine.ready, false);

  const failLoad = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("error", { message: "WASM failed" });
  await assert.rejects(failLoad, /WASM failed/);
  assert.equal(spawned[1].terminated, true);
});

test("ArcticEmbedClient enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new ArcticEmbedClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 22.97 },
  });
  await loadP;

  const e1 = client.embed(["q", "sanitized doc"]);
  const e2 = client.embed(["q2", "sanitized doc 2"]);
  assert.equal(spawned[0].posted.filter((m) => m.type === "embed").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "embed").id;
  spawned[0].emit("message", {
    data: { type: "result", id: id1, embeddings: [[1, 0], [0.8, 0.6]], nanCount: 0, ms: 19 },
  });
  const r1 = await e1;
  assert.equal(r1.embeddings.length, 2);
  assert.equal(spawned[0].posted.filter((m) => m.type === "embed").length, 2);

  client.dispose("Released");
  await assert.rejects(e2, (err) => err?.isDisposed === true);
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
    /pipeline\(\s*"token-classification",\s*"onnx-community\/bert-small-pii-detection-ONNX"/,
  );
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;[\s\S]*?enqueueOp/);
  assert.match(workerSrc, /await ensureLoaded\([\s\S]*?const myLoadEpoch = loadEpoch;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);

  // Client invariants
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "bert-pii.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\("\.\.\/snowflake-arctic-embed-xs\/worker\.js",\s*import\.meta\.url\)/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    {
      rel: "models/bert-small-pii-detection/index.html",
      canonical: "https://webai.show/models/bert-small-pii-detection/",
    },
    {
      rel: "models/bert-small-pii-detection/basics/index.html",
      canonical: "https://webai.show/models/bert-small-pii-detection/basics/",
    },
    {
      rel: "models/bert-small-pii-detection/practical/index.html",
      canonical: "https://webai.show/models/bert-small-pii-detection/practical/",
    },
    {
      rel: "models/bert-small-pii-detection/wild/index.html",
      canonical: "https://webai.show/models/bert-small-pii-detection/wild/",
    },
    {
      rel: "models/bert-small-pii-detection/multi-model/index.html",
      canonical: "https://webai.show/models/bert-small-pii-detection/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main>`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing <nav class="crumbs">`);
    assert.match(html, /createModelLoader\(/, `${rel} missing createModelLoader`);
    assert.match(
      html,
      /modelId:\s*"onnx-community\/bert-small-pii-detection-ONNX"/,
      `${rel} missing literal ONNX modelId`,
    );
    assert.match(html, /Apache-2\.0/, `${rel} must disclose Apache-2.0`);
    assert.match(html, /details class="show-code"/, `${rel} missing Show the code`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
  }

  // Overview drag/drop + paste + readingFile + onDispose preservation checks
  const ovHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ovHtml, /e\.preventDefault\(\)/);
  assert.doesNotMatch(ovHtml, /stopPropagation/);
  assert.match(ovHtml, /if \(e\.defaultPrevented \|\| busy\) return;/);
  assert.match(ovHtml, /let readingFile = false;/);
  assert.match(ovHtml, /if \(!hasUploadError && !readingFile\) runScan\(\);/);
  assert.match(ovHtml, /if \(!dropzone\.contains\(e\.relatedTarget\)\)/);
  assert.match(ovHtml, /window\.addEventListener\("drop", clearDragHover, true\)/);
  assert.match(ovHtml, /if \(!hasUploadError\) setStatus\(""\);/);

  // Practical cancel + uploadSeq + renderSeq + readingFile + capture cleanup checks
  const prHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(prHtml, /let uploadSeq = 0;/);
  assert.match(prHtml, /let renderSeq = 0;/);
  assert.match(prHtml, /let readingFile = false;/);
  assert.match(prHtml, /cancelBtn/);
  assert.match(prHtml, /window\.addEventListener\("drop", clearBatchDragHover, true\)/);
  assert.match(prHtml, /if \(!hasUploadError && !readingFile\) runSequentialBatch\(\);/);

  // Multi-model pack + group: false + label + Stage 2 literal modelId + race/release checks
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/label:\s*"Stage [12]\s*·/g) || []).length, 2);
  assert.match(mmHtml, /modelId:\s*"Snowflake\/snowflake-arctic-embed-xs"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /verifyZeroPiiHandoff\(/);
  assert.match(mmHtml, /let stage1Released = false;/);
  assert.match(mmHtml, /let stage2Released = false;/);
  assert.match(mmHtml, /pendingStage2Run/);
  assert.match(mmHtml, /ticketsInputEl\.value !== rawTicketsText/);
  assert.match(
    mmHtml,
    /ticketsInputEl\.addEventListener\("input",[\s\S]*?stage1Busy = false;[\s\S]*?stage2Busy = false;/,
  );
  assert.match(
    mmHtml,
    /searchQueryEl\.addEventListener\("input",[\s\S]*?stage2Busy = false;/,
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
  assert.equal(totalShowCode, 11, "Expected 11 Show the code disclosures across all 5 routes");

  // Schema validation for conformance.json & _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must pass validateSuite()");
  assert.deepEqual(suite.identity, {
    hfId: "gravitee-io/bert-small-pii-detection",
    task: "token-classification",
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
