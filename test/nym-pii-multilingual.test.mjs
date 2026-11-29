// Unit, lifecycle, concurrency, and static-contract tests for models/nym-pii-multilingual/
// (onnx-community/nym-pii-multilingual-ONNX + Xenova/nli-deberta-v3-xsmall Stage 2).
// Browser-free and network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  AGGREGATION_STRATEGIES,
  alignTokensToText,
  ALL_ENTITY_TYPES,
  ALL_PRIVACY_GROUPS,
  allowedTypesForGroups,
  AUDIT_CSV_COLUMNS,
  BASE_MODEL,
  BASICS_GOLD_BENCHMARK,
  BASICS_SAMPLES,
  BERT_LEGACY_WINDOW,
  buildBatchAuditRows,
  buildLongContextProbe,
  csvCell,
  DEFAULT_CONFIDENCE_THRESHOLD,
  detectCsvTextColumn,
  ENTITY_TYPES,
  evaluatePiiGold,
  formatBatchMarkdownBundle,
  formatExportCsv,
  formatExportJson,
  ID2LABEL,
  LICENSE,
  mapNliClassProbabilities,
  MAX_TOKENS,
  mergeBioSpans,
  MODEL_BYTES,
  MULTI_MODEL_PRESETS,
  NUM_ENTITY_TYPES,
  NUM_LABELS,
  OVERVIEW_PRESETS,
  parseBioLabel,
  parseCsvRows,
  parseUploadedDocuments,
  POLICY_TEMPLATES,
  PRACTICAL_PRESETS,
  PRIVACY_GROUPS,
  redactText,
  STAGE2_DTYPE,
  STAGE2_LICENSE,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  summarizeComplianceRisk,
  sweepConfidenceThresholds,
  TASK,
  THRESHOLD_SWEEP_GRID,
  UPSTREAM_MODEL,
  verifyZeroPhiHandoff,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_PROBES,
} from "../models/nym-pii-multilingual/nym-core.mjs";
import { NymPiiEngine, ZeroShotComplianceClient } from "../models/nym-pii-multilingual/nym.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const DIR = path.join(ROOT, "models/nym-pii-multilingual");
const read = (rel) => fs.readFileSync(path.join(DIR, rel), "utf8");
const ROUTES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];
const CODE = [...ROUTES, "nym-core.mjs", "nym.js", "worker.js", "nym.css"];

test("grounded metadata, 81 BIO labels across 40 entity types, 5 groups, and presets", () => {
  assert.equal(UPSTREAM_MODEL, "onnx-community/nym-pii-multilingual-ONNX");
  assert.equal(BASE_MODEL, "Wismut/nym-pii-multilingual");
  assert.equal(TASK, "token-classification");
  assert.equal(LICENSE, "MIT");
  assert.equal(WASM_DTYPE, "q4");
  assert.equal(MODEL_BYTES, 195_266_654);
  assert.equal(WASM_SIZE_MB, 195.27);
  assert.equal(MAX_TOKENS, 8192);
  assert.equal(BERT_LEGACY_WINDOW, 512);
  assert.equal(VOCAB_SIZE, 256_000);
  assert.equal(NUM_LABELS, 81);
  assert.equal(NUM_ENTITY_TYPES, 40);
  assert.equal(Object.keys(ID2LABEL).length, 81);
  assert.equal(ID2LABEL[0], "O");
  assert.equal(ID2LABEL[39], "B-IBAN");
  assert.equal(ID2LABEL[80], "I-ZIP_CODE");
  assert.equal(ENTITY_TYPES.length, 40);
  assert.equal(ALL_ENTITY_TYPES.length, 40);
  assert.equal(ALL_PRIVACY_GROUPS.length, 5);
  assert.equal(Object.keys(PRIVACY_GROUPS).length, 5);

  assert.equal(STAGE2_REPO, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_SIZE_MB, 87.3);
  assert.equal(STAGE2_LICENSE, "MIT");

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.ok(BASICS_SAMPLES.length >= 3);
  assert.ok(BASICS_GOLD_BENCHMARK.gold.length >= 12);
  assert.equal(AGGREGATION_STRATEGIES.length, 3);
  assert.equal(PRACTICAL_PRESETS.length, 3);
  assert.equal(POLICY_TEMPLATES.length, 3);
  assert.equal(WILD_PROBES.length, 5);
  assert.equal(MULTI_MODEL_PRESETS.length, 4);

  const longProbe = buildLongContextProbe(46);
  assert.ok(longProbe.text.length > 3500);
  assert.ok(longProbe.tailTargets.includes("Wolfgang"));
});

test("SentencePiece offset alignment, BIO merging, and aggregation_strategy (none vs simple vs max)", () => {
  assert.deepEqual(parseBioLabel("O"), { raw: "O", bioTag: "O", entityType: "O" });
  assert.deepEqual(parseBioLabel("B-IBAN"), { raw: "B-IBAN", bioTag: "B", entityType: "IBAN" });
  assert.deepEqual(parseBioLabel("I-EMAIL"), { raw: "I-EMAIL", bioTag: "I", entityType: "EMAIL" });

  const text = "Contact Clara Bennett, email clara.bennett@example.org, key sk_live_99.";
  const raw = [
    { index: 1, word: "Contact", entity: "O", score: 1.0 },
    { index: 2, word: " Clara", entity: "B-GIVEN_NAME", score: 1.0 },
    { index: 3, word: " Bennett", entity: "B-SURNAME", score: 1.0 },
    { index: 4, word: ",", entity: "O", score: 1.0 },
    { index: 5, word: " email", entity: "O", score: 1.0 },
    { index: 6, word: " clara", entity: "B-EMAIL", score: 0.99 },
    { index: 7, word: ".", entity: "I-EMAIL", score: 1.0 },
    { index: 8, word: "bennett", entity: "I-EMAIL", score: 1.0 },
    { index: 9, word: "@", entity: "I-EMAIL", score: 1.0 },
    { index: 10, word: "example", entity: "I-EMAIL", score: 1.0 },
    { index: 11, word: ".", entity: "I-EMAIL", score: 1.0 },
    { index: 12, word: "org", entity: "I-EMAIL", score: 1.0 },
    { index: 13, word: ",", entity: "O", score: 1.0 },
    { index: 14, word: " key", entity: "O", score: 1.0 },
    { index: 15, word: " sk", entity: "B-API_KEY", score: 0.85 },
    { index: 16, word: "_live_", entity: "I-API_KEY", score: 0.55 },
    { index: 17, word: "99", entity: "I-API_KEY", score: 0.4 },
    { index: 18, word: ".", entity: "O", score: 1.0 },
  ];

  const aligned = alignTokensToText(raw, text);
  assert.equal(aligned.nanCount, 0);
  // Leading space in SentencePiece " Clara" must NOT be included in entity start offset!
  assert.equal(text.slice(aligned.tokens[1].start, aligned.tokens[1].end), "Clara");

  const noneOut = mergeBioSpans(raw, text, { minScore: 0.5, aggregationStrategy: "none" });
  const simpleOut = mergeBioSpans(raw, text, { minScore: 0.5, aggregationStrategy: "simple" });
  const maxOut = mergeBioSpans(raw, text, { minScore: 0.7, aggregationStrategy: "max" });

  assert.ok(noneOut.spans.length > simpleOut.spans.length);
  assert.deepEqual(
    simpleOut.spans.map((s) => [s.type, s.text]),
    [
      ["GIVEN_NAME", "Clara"],
      ["SURNAME", "Bennett"],
      ["EMAIL", "clara.bennett@example.org"],
      ["API_KEY", "sk_live_99"],
    ],
  );
  // Mean score of sk_live_99 is (0.85+0.55+0.4)/3 = 0.60, max is 0.85 -> passes 0.70 only under max!
  assert.equal(maxOut.spans.some((s) => s.type === "API_KEY"), true);
  assert.equal(
    mergeBioSpans(raw, text, { minScore: 0.7, aggregationStrategy: "simple" }).spans.some((s) =>
      s.type === "API_KEY"
    ),
    false,
  );

  // NaN detection
  const withNan = mergeBioSpans(
    [{ index: 1, word: "Clara", entity: "B-GIVEN_NAME", score: NaN }],
    "Clara",
  );
  assert.equal(withNan.nanCount, 1);
  assert.equal(withNan.spans.length, 0);
});

test("Multilingual CJK/accents alignment, redaction modes, zero-PII handoff, and NLI mapping", () => {
  const jaText = "田中太郎さんのメールはtaro@example.jpです。";
  const jaRaw = [
    { index: 1, word: "田中", entity: "B-SURNAME", score: 0.99 },
    { index: 2, word: "太郎", entity: "B-GIVEN_NAME", score: 0.99 },
    { index: 3, word: "さんの", entity: "O", score: 0.98 },
    { index: 4, word: "メール", entity: "O", score: 0.97 },
    { index: 5, word: "は", entity: "O", score: 0.97 },
    { index: 6, word: "taro", entity: "B-EMAIL", score: 1.0 },
    { index: 7, word: "@", entity: "I-EMAIL", score: 1.0 },
    { index: 8, word: "example", entity: "I-EMAIL", score: 1.0 },
    { index: 9, word: ".", entity: "I-EMAIL", score: 1.0 },
    { index: 10, word: "jp", entity: "I-EMAIL", score: 1.0 },
    { index: 11, word: "です。", entity: "O", score: 0.99 },
  ];
  const merged = mergeBioSpans(jaRaw, jaText, { minScore: 0.5 });
  assert.deepEqual(
    merged.spans.map((s) => [s.type, s.text]),
    [
      ["SURNAME", "田中"],
      ["GIVEN_NAME", "太郎"],
      ["EMAIL", "taro@example.jp"],
    ],
  );

  const tagRed = redactText(jaText, merged.spans, { mode: "tag" });
  assert.equal(tagRed.redactedText, "[SURNAME_1][GIVEN_NAME_1]さんのメールは[EMAIL_1]です。");
  assert.equal(verifyZeroPhiHandoff(tagRed.redactedText, tagRed.replacements).clean, true);
  assert.equal(
    verifyZeroPhiHandoff("taro@example.jp leaked", tagRed.replacements).clean,
    false,
  );

  const blockRed = redactText(jaText, merged.spans, { mode: "block" });
  assert.ok(!blockRed.redactedText.includes("taro@example.jp"));
  assert.ok(blockRed.redactedText.includes("████"));

  const allowedSecrets = allowedTypesForGroups(["secrets"]);
  assert.equal(allowedSecrets.has("API_KEY"), true);
  assert.equal(allowedSecrets.has("GIVEN_NAME"), false);

  const risk = summarizeComplianceRisk([{ type: "API_KEY" }, { type: "IBAN" }]);
  assert.equal(risk.severity, "bad");

  const evalRes = evaluatePiiGold(
    merged.spans,
    [
      { text: "田中", type: "SURNAME", bucket: "personAddress" },
      { text: "taro@example.jp", type: "EMAIL", bucket: "structured" },
    ],
    jaText,
  );
  assert.equal(evalRes.recall, 1);

  const sweep = sweepConfidenceThresholds(
    merged.allSpans,
    [{ text: "taro@example.jp", type: "EMAIL", bucket: "structured" }],
    jaText,
    [0.3, 0.9],
  );
  assert.equal(sweep.length, 2);

  // Dynamic res.classNames mapping
  const mapped = mapNliClassProbabilities(
    [{ label: "GDPR", probs: [0.81, 0.12, 0.07], logits: [2.4, 0.3, -0.5] }],
    ["entailment", "neutral", "contradiction"],
  );
  assert.equal(mapped.indices.entailment, 0);
  assert.equal(mapped.indices.contradiction, 2);
  assert.equal(mapped.rows[0].entailment, 0.81);
});

test("Ragged RFC 4180 CSV auto-column detection and OWASP formula-safe exports", () => {
  const raggedCsv = [
    "ticket_id,channel,customer_note,region",
    'CASE-1,email,"Call Clara Bennett at +1-415-555-0192."',
    'CASE-2,web,"=SUM(A1) Wire DE89 3704 0044 0532 0130 00",EU',
    "CASE-3,chat,",
  ].join("\n");

  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 4);
  const detected = detectCsvTextColumn(rows[0], rows.slice(1));
  assert.equal(rows[0][detected.textCol], "customer_note");

  const parsed = parseUploadedDocuments(raggedCsv, "queue.csv");
  assert.equal(parsed.format, "csv");
  assert.equal(parsed.textColumn, "customer_note");
  assert.equal(parsed.docs.length, 2);
  assert.match(parsed.warnings[0], /1 empty/);

  assert.equal(csvCell("=CMD()"), "'=CMD()");
  assert.equal(csvCell("+49 30 555"), "'+49 30 555");
  assert.equal(csvCell("-123"), "'-123");
  assert.equal(csvCell("@alice"), "'@alice");

  const zeroRowCsv = formatExportCsv([], AUDIT_CSV_COLUMNS);
  assert.ok(
    zeroRowCsv.startsWith(
      "docId,docTitle,spanIndex,entityType,group,score,start,end,originalText,replacement,mode\r\n",
    ),
  );

  const auditRows = buildBatchAuditRows([
    {
      id: "CASE-2",
      title: "customer_note · row 2",
      redacted: {
        mode: "tag",
        replacements: [
          {
            index: 1,
            type: "IBAN",
            group: "financial",
            score: 1,
            start: 15,
            end: 42,
            original: "=DE89",
            replacement: "[IBAN_1]",
          },
        ],
      },
    },
  ]);
  assert.ok(formatExportCsv(auditRows, AUDIT_CSV_COLUMNS).includes("'=DE89"));
  assert.ok(
    formatBatchMarkdownBundle([{ id: "D1", title: "T", redacted: { redactedText: "clean" } }])
      .includes("## D1 — T"),
  );
  const jsonOut = JSON.parse(formatExportJson({ count: 1 }));
  assert.equal(jsonOut.upstreamModel, UPSTREAM_MODEL);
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

test("NymPiiEngine & ZeroShotComplianceClient: coalesced load, crash teardown + Retry, FIFO queue, isDisposed", async () => {
  const spawned = [];
  const urls = [];
  const engine = new NymPiiEngine({
    workerFactory: (url) => {
      urls.push(String(url));
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  await assert.rejects(engine.analyze("x"), /not initialised/);
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.match(urls[0], /nym-pii-multilingual\/worker\.js$/);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", { data: { type: "error", id: null, message: "WASM init failed" } });
  await assert.rejects(l1, /WASM init failed/);
  await assert.rejects(l2, /WASM init failed/);
  assert.equal(spawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q4", sizeMB: 195.27 },
  });
  await retry;

  // Late message from dead worker ignored
  spawned[0].emit("message", { data: { type: "result", id: 1 } });
  assert.equal(engine.ready, true);

  const a1 = engine.analyze("doc 1", { minScore: 0.4 });
  const a2 = engine.analyzeBatch(["doc 2"], { minScore: 0.5 });
  let sent = spawned[1].posted.filter((m) => m.type === "analyze" || m.type === "analyzeBatch");
  assert.equal(sent.length, 1, "strict FIFO: <= 1 in-flight op");
  spawned[1].emit("message", { data: { type: "result", id: sent[0].id, spans: [], ms: 120 } });
  assert.equal((await a1).ms, 120);

  sent = spawned[1].posted.filter((m) => m.type === "analyze" || m.type === "analyzeBatch");
  assert.equal(sent.length, 2);
  assert.equal(sent[1].type, "analyzeBatch");

  engine.dispose("Released by user");
  const err2 = await a2.catch((e) => e);
  assert.equal(err2.isDisposed, true);
  assert.ok(spawned[1].posted.some((m) => m.type === "dispose"));
  assert.equal(spawned[1].terminated, true);

  const nliSpawned = [];
  const nli = new ZeroShotComplianceClient({
    workerFactory: (url) => {
      assert.match(String(url), /zero-shot-text\/worker\.js$/);
      const w = createFakeWorker();
      nliSpawned.push(w);
      return w;
    },
  });
  const nl = nli.load();
  nliSpawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await nl;
  const c1 = nli.classify("redacted", ["GDPR", "PCI-DSS"], true);
  const cSent = nliSpawned[0].posted.filter((m) => m.type === "run");
  assert.deepEqual(cSent[0].labels, ["GDPR", "PCI-DSS"]);
  nliSpawned[0].emit("message", {
    data: { type: "result", id: cSent[0].id, scored: [{ label: "GDPR", score: 0.91 }] },
  });
  assert.equal((await c1).scored[0].label, "GDPR");
});

test("all 5 routes, worker, client, and CSS satisfy static, lifecycle, and design-system contracts", () => {
  for (const rel of ROUTES) {
    const html = read(rel);
    assert.ok(/<main\b/.test(html), `${rel}: <main>`);
    assert.ok(html.includes('<nav class="crumbs"'), `${rel}: crumbs`);
    assert.ok(html.includes('<nav class="ladder-nav"'), `${rel}: ladder-nav`);
    assert.equal(
      (html.match(/aria-current="page"/g) || []).length,
      2,
      `${rel}: crumbs + ladder current`,
    );
    assert.ok(
      html.includes('modelId: "onnx-community/nym-pii-multilingual-ONNX"'),
      `${rel}: literal modelId`,
    );
    assert.ok(html.includes('label: "'), `${rel}: explicit loader label`);
    assert.ok(
      html.includes("createModelLoader") && html.includes("onDispose"),
      `${rel}: shared loader + onDispose`,
    );
    assert.ok(html.includes("err?.isDisposed"), `${rel}: suppress isDisposed`);
    assert.ok(
      html.includes('role="status"') && html.includes('aria-live="polite"'),
      `${rel}: live status`,
    );
    assert.ok(!/<button(?![^>]*type=)/.test(html), `${rel}: explicit button type`);

    const panels = [
      ...html.matchAll(
        /<details class="show-code" data-src="([^"]+)" data-lines="(\d+)-(\d+)" data-label="[^"]*—\s*([A-Za-z0-9_]+)[^"]*">\s*<summary>([^<]+)<\/summary>/g,
      ),
    ];
    assert.ok(panels.length >= 2, `${rel}: at least 2 show-code panels`);
    for (const [, src, a, b, name, summary] of panels) {
      assert.match(summary, /^Show the code — \S/, `${rel}: descriptive summary`);
      const lines = fs.readFileSync(path.resolve(path.dirname(path.join(DIR, rel)), src), "utf8")
        .split("\n");
      assert.match(
        lines[Number(a) - 1],
        new RegExp(`(function|class)\\s+${name}\\b`),
        `${rel}: ${name} starts at ${a}`,
      );
      assert.equal(lines[Number(b) - 1].trimEnd(), "}", `${rel}: ${name} closes at ${b}`);
      assert.ok(
        lines.slice(Number(a), Number(b) - 1).every((l) => l.trimEnd() !== "}"),
        `${rel}: ${name} no earlier close`,
      );
    }
  }

  const mm = read("multi-model/index.html");
  assert.ok(mm.includes('modelId: "Xenova/nli-deberta-v3-xsmall"'), "Stage 2 literal modelId");
  assert.equal((mm.match(/createModelLoader\(\{/g) || []).length, 2);
  assert.equal((mm.match(/group:\s*false/g) || []).length, 2, "group: false on both stage loaders");
  assert.ok(
    mm.includes("s1ReleasedAt = -Infinity") && mm.includes("s2ReleasedAt = -Infinity"),
    "release timestamps initialized to -Infinity",
  );
  assert.ok(
    mm.includes("loader1.getSnapshot?.()") && mm.includes("loader2.getSnapshot?.()"),
    "sibling getSnapshot() checks",
  );
  const packAt = mm.indexOf("<div data-model-pack></div>");
  assert.ok(
    packAt > 0 && packAt < mm.indexOf('id="s1-loader"') && packAt < mm.indexOf('id="s2-loader"'),
    "pack above stage cards",
  );
  assert.ok(
    mm.indexOf('id="pipeStatus"') > mm.indexOf('id="s2-loader"'),
    ".status outside stage cards",
  );

  const practical = read("practical/index.html");
  assert.ok(practical.includes("multiple"), "practical supports multiple upload");
  assert.ok(
    practical.includes("readingFile = false;\n          syncControls();") ||
      practical.includes("readingFile = false;\n            syncControls();"),
    "readingFile reset before auto-run",
  );

  const overview = read("index.html");
  assert.ok(overview.includes('id="clearBtn"'), "overview #clearBtn");

  const css = read("nym.css");
  assert.ok(
    css.includes(".ny-upload-label:focus-within") &&
      css.includes(".ny-upload-label:has(input:focus-visible)"),
    "upload focus ring",
  );
  assert.ok(
    /\.ny-upload-label input\[type="file"\][^}]*inset: 0/s.test(css),
    "full-hitbox file input",
  );

  for (const rel of CODE) {
    const src = read(rel);
    assert.ok(!/\.innerHTML\b/.test(src), `${rel}: zero .innerHTML`);
    assert.ok(!/var\(--(?:ok|err)\b/.test(src), `${rel}: --good/--bad only`);
    assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(src), `${rel}: zero raw hex colors`);
    for (const m of src.match(/@huggingface\/transformers@[^\s"'`<>]*/g) || []) {
      assert.equal(m, "@huggingface/transformers@3.7.5", `${rel}: clean pin token`);
    }
  }
});

test("worker uses shared runtime, literal repo id, q4/wasm, synchronous disposeEpoch, and FIFO queue", () => {
  const w = read("worker.js");
  assert.ok(w.includes('import { TRANSFORMERS_URL } from "../../lib/webai.js"'));
  assert.ok(w.includes('"onnx-community/nym-pii-multilingual-ONNX"'));
  assert.ok(w.includes('device: "wasm"') && w.includes('dtype: "q4"'));
  assert.ok(w.includes("ignore_labels: []"));
  assert.match(
    w,
    /if \(type === "dispose"\) \{\s*\/\/[^\n]*\n\s*disposeEpoch \+= 1;\s*loadEpoch \+= 1;/,
  );
  for (const token of ["reqDispose", "cancelledByEpoch", "enqueueOp", "dispose?.()", "nanCount"]) {
    assert.ok(w.includes(token), `worker.js: ${token}`);
  }
});

test("conformance.json and _questions.json are schema-valid and no acceptance.json is committed", () => {
  const conf = JSON.parse(read("conformance.json"));
  assert.deepEqual(validateSuite(conf), []);
  assert.equal(conf.id, "nym-pii-multilingual");
  assert.equal(conf.identity.hfId, UPSTREAM_MODEL);
  assert.equal(conf.identity.task, "token-classification");
  assert.equal(conf.identity.backend, "wasm");
  assert.equal(conf.suiteHash, computeSuiteHash(conf.assertions));
  assert.equal(fs.existsSync(path.join(DIR, "acceptance.json")), false);

  const q = JSON.parse(read("_questions.json"));
  assert.deepEqual(validateCritique(q), []);
  assert.equal(q.id, "nym-pii-multilingual");
  assert.equal(q.frontend, true);
  assert.ok(q.rubric.length >= 10);
  assert.ok(q.guidanceConsulted.length >= 3);
});
