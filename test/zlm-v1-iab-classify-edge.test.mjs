// Comprehensive unit, multi-label sigmoid decoding, IAB Content 3.0 + Audience 1.1 parsing,
// threshold sweep, perturbation delta, 2-stage brand-suitability matrix, CSV/JSON/TXT feed parsing,
// OWASP formula-safe export, mocked worker FIFO/dispose lifecycle, show-code line-range balance,
// calm-UI CSS/DOM hygiene (zero .innerHTML, zero raw hex, [hidden], zero dashed borders,
// tuckIndividual: true + data-model-pack), and conformance/critique schema tests for
// models/zlm-v1-iab-classify-edge/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

import {
  AUDIENCE_BRANCHES,
  AUDIENCE_LABEL_COUNT,
  BASICS_PRESETS,
  buildLabelCatalog,
  COMBINED_SIZE_MB,
  combineIabAndSentiment,
  computeTaxonomyDelta,
  CONTENT_LABEL_COUNT,
  csvCell,
  decodeIabLogits,
  DEFAULT_MAX_PER_HEAD,
  DEFAULT_MAX_TOKENS,
  DEFAULT_THRESHOLD,
  detectTextColumn,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  LOADED_MODEL_ID,
  mdCell,
  MODEL_LICENSE,
  MODEL_MAX_TOKENS,
  MULTI_MODEL_PRESETS,
  OVERVIEW_PRESETS,
  parseCsvRows,
  parseFeedInput,
  parseIabLabel,
  PIPELINE_TASK,
  PRACTICAL_PRESETS,
  refilterDecoded,
  SENSITIVE_CONTENT_LABELS,
  sigmoid,
  STAGE2_DTYPE,
  STAGE2_LICENSE,
  STAGE2_LOADED_ID,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM_ID,
  summarizeBatchAudit,
  TOTAL_LABELS,
  UPSTREAM_MODEL_ID,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WASM_WEIGHTS_BYTES,
  WASM_WEIGHTS_MB,
  WILD_ADJACENCY_PAIRS,
  WILD_PERTURBATION_PRESETS,
} from "../models/zlm-v1-iab-classify-edge/iab-core.mjs";
import {
  SiblingSst2Client,
  ZlmIabEngine,
} from "../models/zlm-v1-iab-classify-edge/iab-client.js";
import {
  computeSuiteHash,
  validateCritique,
  validateSuite,
} from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "zlm-v1-iab-classify-edge");

// ── 1. Model Metadata & Exact Contract ───────────────────────────────────────

test("model metadata and Stage 2 companion constants match verified HF artifacts", () => {
  assert.equal(UPSTREAM_MODEL_ID, "zgpu-ai/zlm-v1-iab-classify-edge");
  assert.equal(LOADED_MODEL_ID, "zgpu-ai/zlm-v1-iab-classify-edge");
  assert.equal(PIPELINE_TASK, "text-classification");
  assert.equal(MODEL_LICENSE, "Apache-2.0");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_WEIGHTS_BYTES, 24_756_065);
  assert.equal(WASM_WEIGHTS_MB, 24.76);
  assert.equal(WASM_SIZE_MB, 25.73);
  assert.equal(DEFAULT_MAX_TOKENS, 128);
  assert.equal(MODEL_MAX_TOKENS, 512);
  assert.equal(TOTAL_LABELS, 2271);
  assert.equal(CONTENT_LABEL_COUNT, 704);
  assert.equal(AUDIENCE_LABEL_COUNT, 1567);
  assert.equal(CONTENT_LABEL_COUNT + AUDIENCE_LABEL_COUNT, TOTAL_LABELS);

  assert.equal(STAGE2_UPSTREAM_ID, "distilbert/distilbert-base-uncased-finetuned-sst-2-english");
  assert.equal(STAGE2_LOADED_ID, "Xenova/distilbert-base-uncased-finetuned-sst-2-english");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_SIZE_MB, 68.29);
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(COMBINED_SIZE_MB, 94.02);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 3);
  assert.equal(PRACTICAL_PRESETS.length, 3);
  assert.equal(WILD_PERTURBATION_PRESETS.length, 3);
  assert.equal(WILD_ADJACENCY_PAIRS.length, 4);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
  assert.deepEqual(AUDIENCE_BRANCHES, ["Interest", "Purchase Intent", "Demographic", "General"]);
});

// ── 2. IAB Taxonomy Label Parsing ────────────────────────────────────────────

test("parseIabLabel parses Content 3.0 and all 4 Audience 1.1 taxonomy branches cleanly", () => {
  const c1 = parseIabLabel("content|Home Financing", 250);
  assert.equal(c1.head, "content");
  assert.equal(c1.displayName, "Home Financing");
  assert.equal(c1.isSensitive, false);
  assert.equal(c1.isDemographic, false);

  const cSens = parseIabLabel("content|Illegal Drugs, Tobacco, eCigarettes, Vaping, Alcohol", 280);
  assert.equal(cSens.head, "content");
  assert.equal(cSens.isSensitive, true);
  assert.equal(cSens.isHighSeverity, true);

  const aInt = parseIabLabel("audience|Interest | Sports | Soccer |", 1020);
  assert.equal(aInt.head, "audience");
  assert.equal(aInt.branch, "Interest");
  assert.equal(aInt.displayName, "Soccer");
  assert.equal(aInt.hierarchyPath, "Interest › Sports › Soccer");
  assert.equal(aInt.isDemographic, false);

  const aBuy = parseIabLabel("audience|Purchase Intent* | Automotive | Electric Vehicles |", 1420);
  assert.equal(aBuy.head, "audience");
  assert.equal(aBuy.branch, "Purchase Intent");
  assert.equal(aBuy.displayName, "Electric Vehicles");
  assert.equal(aBuy.hierarchyPath, "Purchase Intent › Automotive › Electric Vehicles");

  const aDemo = parseIabLabel("audience|Demographic | Age Range | 25-29 |", 833);
  assert.equal(aDemo.head, "audience");
  assert.equal(aDemo.branch, "Demographic");
  assert.equal(aDemo.displayName, "25-29");
  assert.equal(aDemo.isDemographic, true);

  const aFlat = parseIabLabel("audience|Home Owners", 2100);
  assert.equal(aFlat.head, "audience");
  assert.equal(aFlat.branch, "General");
  assert.equal(aFlat.displayName, "Home Owners");
  assert.equal(aFlat.isDemographic, false);
});

// ── 3. Multi-Label Sigmoid Decoding (NOT Softmax!) ───────────────────────────

test("decodeIabLogits uses independent sigmoid (allowing multiple labels > 0.8 simultaneously)", () => {
  assert.ok(Math.abs(sigmoid(0) - 0.5) < 1e-12);
  assert.ok(sigmoid(10) > 0.9999);
  assert.ok(sigmoid(-10) < 0.0001);
  assert.ok(Number.isNaN(sigmoid(Number.NaN)));

  const catalog = buildLabelCatalog({
    0: "content|Home Financing",
    1: "content|Housing Market",
    2: "content|Disasters",
    3: "audience|Home Owners",
    4: "audience|Demographic | Household Income (USD) |",
    5: "audience|Interest | Personal Finance |",
  });
  // Two content labels BOTH have logit +3.0 (~0.9526 each) — impossible under softmax!
  const logits = [3.0, 2.5, -4.0, 2.2, 0.8, 1.5];
  const decoded = decodeIabLogits(logits, catalog, { threshold: 0.5, maxPerHead: 6 });

  assert.equal(decoded.nanCount, 0);
  assert.equal(decoded.content.length, 2);
  assert.equal(decoded.content[0].displayName, "Home Financing");
  assert.ok(decoded.content[0].score > 0.95);
  assert.ok(decoded.content[1].score > 0.92);
  assert.ok(decoded.content[0].score + decoded.content[1].score > 1.85); // proves independent sigmoid!
  assert.equal(decoded.audience.length, 3);
  assert.equal(decoded.hasDemographicTags, true);
  assert.equal(decoded.brandSafetyStatus, "brand-safe");

  // Live threshold refilter without re-running ONNX
  const strict = refilterDecoded(decoded, { threshold: 0.85, maxPerHead: 6 });
  assert.equal(strict.content.length, 2);
  assert.equal(strict.audience.length, 1);
  assert.equal(strict.audience[0].displayName, "Home Owners");
});

test("decodeIabLogits flags sensitive IAB categories accurately and counts NaNs", () => {
  const catalog = buildLabelCatalog({
    0: "content|Air Travel",
    1: "content|Disasters",
    2: "audience|Interest | Travel |",
  });
  const decoded = decodeIabLogits([1.2, 1.8, Number.NaN], catalog, { threshold: 0.5 });
  assert.equal(decoded.nanCount, 1);
  assert.equal(decoded.brandSafetyStatus, "sensitive-flagged");
  assert.equal(decoded.sensitiveMatches.length, 1);
  assert.equal(decoded.sensitiveMatches[0].displayName, "Disasters");
  assert.ok(SENSITIVE_CONTENT_LABELS.has("Disasters"));
});

// ── 4. Perturbation Delta & 2-Stage Brand-Suitability Matrix ─────────────────

test("computeTaxonomyDelta tracks risers, fallers, added/dropped tags, and safety shifts", () => {
  const catalog = buildLabelCatalog({
    0: "content|Air Travel",
    1: "content|Disasters",
    2: "audience|Interest | Travel |",
  });
  const base = decodeIabLogits([2.0, -3.0, 1.5], catalog, { threshold: 0.5 });
  const edit = decodeIabLogits([1.2, 2.2, -1.0], catalog, { threshold: 0.5 });
  const delta = computeTaxonomyDelta(base, edit, { threshold: 0.5 });

  assert.equal(delta.baselineSafety, "brand-safe");
  assert.equal(delta.editedSafety, "sensitive-flagged");
  assert.equal(delta.safetyChanged, true);
  assert.ok(delta.sensitiveDelta > 0.8);
  assert.equal(delta.content.added.length, 1);
  assert.equal(delta.content.added[0].displayName, "Disasters");
  assert.equal(delta.audience.dropped.length, 1);
  assert.equal(delta.audience.dropped[0].displayName, "Travel");
});

test("combineIabAndSentiment maps all 3x2 brand-suitability cells cleanly", () => {
  const safeIab = { brandSafetyStatus: "brand-safe", topContent: { displayName: "Air Travel", score: 0.9 }, topAudience: { displayName: "Travel", score: 0.8 }, sensitiveMatches: [] };
  const sensIab = { brandSafetyStatus: "sensitive-flagged", topContent: { displayName: "Alcoholic Beverages", score: 0.85 }, topAudience: null, sensitiveMatches: [{ displayName: "Alcoholic Beverages", score: 0.85 }] };

  const prem = combineIabAndSentiment(safeIab, { topLabel: "POSITIVE", topScore: 0.98 });
  assert.equal(prem.verdict, "Premium Placement");
  assert.equal(prem.tone, "good");

  const rev = combineIabAndSentiment(safeIab, { topLabel: "NEGATIVE", topScore: 0.96 });
  assert.equal(rev.verdict, "Contextual Review (Negative Framing)");
  assert.equal(rev.tone, "warn");

  const gated = combineIabAndSentiment(sensIab, { topLabel: "POSITIVE", topScore: 0.94 });
  assert.equal(gated.verdict, "Restricted / Category-Gated");
  assert.equal(gated.tone, "warn");

  const excl = combineIabAndSentiment(sensIab, { topLabel: "NEGATIVE", topScore: 0.97 });
  assert.equal(excl.verdict, "Brand-Unsafe Exclusion");
  assert.equal(excl.tone, "bad");
});

// ── 5. Feed Parsing & OWASP Formula-Safe Export ──────────────────────────────

test("parseFeedInput parses CSV, JSON, TXT, detects text column, and rejects broken JSON", () => {
  const csvParsed = parseFeedInput(PRACTICAL_PRESETS[0].content);
  assert.equal(csvParsed.format, "csv");
  assert.equal(csvParsed.error, null);
  assert.equal(csvParsed.items.length, 8);
  assert.equal(csvParsed.textColIndex, 3);
  assert.equal(detectTextColumn(["id", "desk", "headline", "article_text"], []), 3);

  const jsonParsed = parseFeedInput(PRACTICAL_PRESETS[1].content);
  assert.equal(jsonParsed.format, "json");
  assert.equal(jsonParsed.error, null);
  assert.equal(jsonParsed.items.length, 5);

  const txtParsed = parseFeedInput(PRACTICAL_PRESETS[2].content);
  assert.equal(txtParsed.format, "txt");
  assert.equal(txtParsed.error, null);
  assert.equal(txtParsed.items.length, 5);

  const badJson = parseFeedInput('{"broken": [}');
  assert.ok(badJson.error);
  assert.equal(badJson.items.length, 0);

  const ragged = parseCsvRows('a,b\n"hello, ""world""",2\nonly_one');
  assert.equal(ragged.length, 3);
  assert.equal(ragged[1][0], 'hello, "world"');
});

test("csvCell and mdCell neutralize OWASP spreadsheet formula injection", () => {
  assert.equal(csvCell('=HYPERLINK("https://evil.test","click")'), `"'=HYPERLINK(""https://evil.test"",""click"")"`);
  assert.equal(csvCell("+SUM(A1:A2)"), "'+SUM(A1:A2)");
  assert.equal(csvCell("-2+3"), "'-2+3");
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(mdCell("=1+1 | pipe"), "'=1+1 \\| pipe");

  const csv = formatExportCsv(["title"], [["=CMD()"]]);
  assert.ok(csv.includes("'=CMD()"));
  const md = formatExportMarkdown(["title"], [["+2+2"]]);
  assert.ok(md.includes("'+2+2"));
  const json = formatExportJson({ ok: true });
  assert.ok(JSON.parse(json).ok === true);

  const summary = summarizeBatchAudit([
    { decoded: { brandSafetyStatus: "brand-safe", content: [{ displayName: "Finance" }], audience: [{ displayName: "Investors" }], nanCount: 0 }, ms: 12 },
    { decoded: { brandSafetyStatus: "sensitive-flagged", content: [{ displayName: "Disasters" }], audience: [], nanCount: 0 }, ms: 18 },
  ]);
  assert.equal(summary.total, 2);
  assert.equal(summary.safeCount, 1);
  assert.equal(summary.sensitiveCount, 1);
  assert.equal(summary.meanMs, 15);
});

// ── 6. Mocked Worker Client Lifecycle & FIFO Serialization ───────────────────

test("ZlmIabEngine and SiblingSst2Client serialize ops FIFO and tag dispose errors with isDisposed", async () => {
  class FakeWorker {
    constructor() {
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
    }
    addEventListener(type, fn) {
      const list = this.listeners.get(type) || [];
      list.push(fn);
      this.listeners.set(type, list);
    }
    emit(type, data) {
      for (const fn of this.listeners.get(type) || []) fn({ data });
    }
    postMessage(msg) {
      this.posted.push(msg);
      if (msg.type === "load") {
        queueMicrotask(() => this.emit("message", { type: "ready", device: "wasm", dtype: "q8", sizeMB: 25.73, labelCount: 2271 }));
      }
    }
    terminate() {
      this.terminated = true;
    }
  }

  let workerRef = null;
  const engine = new ZlmIabEngine({
    workerFactory: () => {
      workerRef = new FakeWorker();
      return workerRef;
    },
  });
  const info = await engine.load();
  assert.equal(info.labelCount, 2271);

  const p1 = engine.classify("first");
  const p2 = engine.classify("second");
  // Strictly FIFO: only first classify is sent until resolved
  const classifyMsgs = workerRef.posted.filter((m) => m.type === "classify");
  assert.equal(classifyMsgs.length, 1);

  workerRef.emit("message", { type: "result", id: classifyMsgs[0].id, ms: 5, decoded: { content: [] } });
  const r1 = await p1;
  assert.equal(r1.ms, 5);

  const afterFirst = workerRef.posted.filter((m) => m.type === "classify");
  assert.equal(afterFirst.length, 2);

  // Dispose mid-flight must reject p2 with isDisposed=true
  await engine.dispose();
  assert.equal(workerRef.terminated, true);
  await assert.rejects(p2, (err) => err && err.isDisposed === true);

  // SiblingSst2Client smoke check
  let s2Worker = null;
  const s2 = new SiblingSst2Client({
    workerFactory: () => {
      s2Worker = new FakeWorker();
      return s2Worker;
    },
  });
  await s2.load();
  const s2p = s2.classify("great");
  await s2.dispose();
  await assert.rejects(s2p, (err) => err && err.isDisposed === true);
});

// ── 7. Static Hygiene, Calm UI Rules, Show-Code Balance & Conformance Schema ─

const HTML_ROUTES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];

test("all 5 routes enforce zero .innerHTML, createModelLoader adoption, literal model IDs, and balanced show-code slices", () => {
  const allJsFiles = ["worker.js", "iab-core.mjs", "iab-client.js"];
  for (const rel of [...HTML_ROUTES, ...allJsFiles]) {
    const full = path.join(MODEL_DIR, rel);
    assert.ok(fs.existsSync(full), `Missing file: ${rel}`);
    const src = fs.readFileSync(full, "utf8");
    assert.equal(src.includes(".innerHTML"), false, `Forbidden .innerHTML found in ${rel}`);
    assert.equal(src.includes("insertAdjacentHTML"), false, `Forbidden insertAdjacentHTML found in ${rel}`);
  }

  for (const rel of HTML_ROUTES) {
    const full = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(full, "utf8");
    assert.match(html, /createModelLoader/, `${rel} must adopt createModelLoader`);
    assert.match(html, /modelId:\s*["']zgpu-ai\/zlm-v1-iab-classify-edge["']/, `${rel} must use literal modelId`);

    // Verify every <details class="show-code" data-src="..." data-lines="A-B"> resolves to valid JS
    const scMatches = [...html.matchAll(/<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g)];
    assert.ok(scMatches.length >= 1, `${rel} must expose at least one show-code disclosure`);
    for (const [, srcRel, startStr, endStr] of scMatches) {
      const targetPath = path.resolve(path.dirname(full), srcRel);
      assert.ok(fs.existsSync(targetPath), `show-code target missing: ${srcRel} from ${rel}`);
      const lines = fs.readFileSync(targetPath, "utf8").split("\n");
      const start = Number(startStr);
      const end = Number(endStr);
      assert.ok(start >= 1 && end >= start && end <= lines.length, `Invalid line range ${start}-${end} for ${srcRel}`);
      const slice = lines.slice(start - 1, end).join("\n").replace(/^\s*export\s+/gm, "");
      // Confirm syntactic balance via vm.Script (wrap in async function in case of top-level structure)
      assert.doesNotThrow(() => new vm.Script(`(async () => {\n${slice}\n})`), `Unbalanced show-code slice ${srcRel}:${start}-${end}`);
    }
  }

  // Multi-model specific requirements: <div data-model-pack></div> before .stage-cards + tuckIndividual: true
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = mmHtml.indexOf("<div data-model-pack></div>");
  const cardsPos = mmHtml.indexOf('class="stage-cards"');
  assert.ok(packPos > 0 && cardsPos > packPos, "multi-model must place <div data-model-pack></div> before .stage-cards");
  assert.match(mmHtml, /tuckIndividual:\s*true/, "multi-model must pass tuckIndividual: true to createModelPack");
  assert.match(mmHtml, /modelId:\s*["']Xenova\/distilbert-base-uncased-finetuned-sst-2-english["']/, "multi-model Stage 2 must use literal modelId");
});

test("iab.css enforces calm design-system hygiene (zero raw hex, [hidden], zero dashed borders, >=44px targets)", () => {
  const css = fs.readFileSync(path.join(MODEL_DIR, "iab.css"), "utf8");
  assert.equal(/#[0-9a-f]{3,8}\b/i.test(css), false, "iab.css must contain zero raw hex literals");
  assert.equal(/var\(--(?:ok|err)\b/.test(css), false, "iab.css must use --good/--bad, never --ok/--err");
  assert.equal(/border[^;]*dashed/i.test(css), false, "iab.css must not use dashed borders/buttons");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/, "iab.css must declare [hidden] { display: none !important; }");
  assert.match(css, /min-block-size:\s*44px/, "iab.css must enforce >=44px tap targets");
});

test("conformance.json and _questions.json validate cleanly with exact suiteHash", () => {
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  assert.equal(conf.suiteHash, computeSuiteHash(conf.assertions));

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const critique = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(critique), []);
    assert.ok(Array.isArray(critique.guidanceConsulted) && critique.guidanceConsulted.length >= 3);
  }
});
