// Unit, worker-lifecycle, and static-contract tests for models/bert-base-ner-uncased/
// (dslim/bert-base-NER-uncased -> Xenova/bert-base-NER-uncased, MIT, 110.84 MB WASM q8).
// Network-free and browser-free: test inputs reflect real raw outputs captured live in Chrome.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  alignTokensToText,
  analyzeCaseInvariance,
  AUDIO_PRESETS,
  BASICS_PRESETS,
  bioMerge,
  buildEntityIndex,
  buildKnowledgeGraph,
  CASE_VARIANTS,
  chunkText,
  COMBINED_SIZE_MB,
  countByType,
  csvCell,
  DEFAULT_STRATEGY,
  DEFAULT_THRESHOLD,
  DEVICE,
  DO_LOWER_CASE,
  ENTITY_CSV_COLUMNS,
  ENTITY_META,
  ENTITY_TYPES,
  filterSpans,
  formatExportJson,
  groupWordPieces,
  ID2LABEL,
  LABEL_DESCRIPTIONS,
  LICENSE_NAME,
  makeCaseVariant,
  mergeEntities,
  NUM_LABELS,
  ONNX_FILE,
  ONNX_MODEL_ID,
  OVERVIEW_PRESETS,
  parseBatchUpload,
  parseBioLabel,
  parseRfc4180Csv,
  PRACTICAL_CORPUS,
  redactEntities,
  regroupEntities,
  SLUG,
  softmax,
  TASK,
  toCsv,
  toEntityCsv,
  typeMassFromProbs,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_DOWNLOAD_BYTES,
  WASM_DTYPE,
  WASM_ONNX_BYTES,
  WASM_SIZE_MB,
  WHISPER_DTYPE,
  WHISPER_MODEL_ID,
  WHISPER_SIZE_MB,
  WILD_PROBE_PAIRS,
} from "../models/bert-base-ner-uncased/bert-ner-core.mjs";
import { BertNerEngine, makeDisposedError } from "../models/bert-base-ner-uncased/bert-ner.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/bert-base-ner-uncased");

const STAGE_PATTERNS = [
  /\bmodelId\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bmodel\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bpipeline\(\s*["'`][^"'`]*["'`]\s*,\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bfrom_?pretrained\(\s*["'`][^"'`]*["'`]\s*,\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/gi,
];
const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

// Live-captured raw pipeline outputs from Xenova/bert-base-NER-uncased in headless Chrome (3.7.5 q8).
const T = (word, entity, score, index) => ({ word, entity, score, index });
const CURIE_TEXT = "Marie Curie worked at the Sorbonne in Paris, France.";
const CURIE_UPPER = "MARIE CURIE WORKED AT THE SORBONNE IN PARIS, FRANCE.";
const CURIE_RAW = [
  T("marie", "B-PER", 0.9491, 1),
  T("cu", "I-PER", 0.9476, 2),
  T("##rie", "I-PER", 0.8391, 3),
  T("worked", "O", 0.9953, 4),
  T("at", "O", 0.9895, 5),
  T("the", "O", 0.8650, 6),
  T("sorbonne", "B-ORG", 0.8786, 7),
  T("in", "O", 0.9946, 8),
  T("paris", "B-LOC", 0.9845, 9),
  T(",", "O", 0.9953, 10),
  T("france", "B-LOC", 0.9903, 11),
  T(".", "O", 0.9960, 12),
];

const CUPERTINO_TEXT = "apple announced a new silicon chip in cupertino california.";
const CUPERTINO_RAW = [
  T("apple", "B-ORG", 0.9835, 1),
  T("announced", "O", 0.998, 2),
  T("a", "O", 0.999, 3),
  T("new", "O", 0.998, 4),
  T("silicon", "O", 0.995, 5),
  T("chip", "O", 0.998, 6),
  T("in", "O", 0.999, 7),
  T("cup", "B-LOC", 0.9406, 8),
  T("##ert", "B-LOC", 0.8808, 9),
  T("##ino", "I-LOC", 0.8948, 10),
  T("california", "B-LOC", 0.7008, 11),
  T(".", "O", 0.999, 12),
];

function probsFor(label, p) {
  const entries = Object.entries(ID2LABEL);
  const rest = (1 - p) / (entries.length - 1);
  return entries.map(([, l]) => (l === label ? p : rest));
}

test("grounded metadata constants match Xenova/bert-base-NER-uncased config & blobs", () => {
  assert.equal(SLUG, "bert-base-ner-uncased");
  assert.equal(UPSTREAM_MODEL, "dslim/bert-base-NER-uncased");
  assert.equal(ONNX_MODEL_ID, "Xenova/bert-base-NER-uncased");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(TASK, "token-classification");
  assert.equal(DEVICE, "wasm");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_ONNX_BYTES, 110124223);
  assert.equal(WASM_DOWNLOAD_BYTES, 110837015);
  assert.equal(WASM_SIZE_MB, 110.84);
  assert.equal(Math.round(WASM_DOWNLOAD_BYTES / 1e4) / 100, WASM_SIZE_MB);
  assert.equal(LICENSE_NAME, "MIT");
  assert.equal(DO_LOWER_CASE, true);
  assert.equal(VOCAB_SIZE, 30522);
  assert.equal(NUM_LABELS, 9);
  assert.deepEqual(Object.values(ID2LABEL), [
    "O",
    "B-MISC",
    "I-MISC",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
  ]);
  assert.equal(LABEL_DESCRIPTIONS.length, 9);
  assert.deepEqual(ENTITY_TYPES, ["PER", "ORG", "LOC", "MISC"]);
  for (const t of ENTITY_TYPES) assert.ok(ENTITY_META[t].label && ENTITY_META[t].cls);
  assert.equal(WHISPER_MODEL_ID, "Xenova/whisper-tiny.en");
  assert.equal(WHISPER_DTYPE, "q8");
  assert.equal(WHISPER_SIZE_MB, 40.85);
  assert.equal(COMBINED_SIZE_MB, 151.69);
  assert.equal(DEFAULT_THRESHOLD, 0.5);
  assert.equal(DEFAULT_STRATEGY, "simple");
  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.ok(BASICS_PRESETS.length >= 4);
  assert.ok(PRACTICAL_CORPUS.length >= 5);
  assert.equal(WILD_PROBE_PAIRS.length, 6);
  assert.ok(AUDIO_PRESETS.some((p) => /whisper-speech-to-text\/jfk\.wav$/.test(p.url)));
});

test("parseBioLabel, softmax, and typeMassFromProbs handle 9-tag CoNLL-2003 BIO", () => {
  assert.deepEqual(parseBioLabel("B-MISC"), { raw: "B-MISC", bioTag: "B", entityType: "MISC" });
  assert.deepEqual(parseBioLabel("I-PER"), { raw: "I-PER", bioTag: "I", entityType: "PER" });
  assert.equal(parseBioLabel("O").entityType, "O");
  assert.equal(parseBioLabel(undefined).bioTag, "O");
  const s = softmax([100, 100, 100]);
  assert.ok(s.every((x) => Math.abs(x - 1 / 3) < 1e-9));
  const mass = typeMassFromProbs(probsFor("B-ORG", 0.82));
  assert.ok(Math.abs(mass.ORG - 0.82) < 0.05);
});

test("alignTokensToText maps uncased lowercase WordPieces back onto cased & ALL-CAPS strings", () => {
  for (const text of [CURIE_TEXT, CURIE_UPPER, CURIE_TEXT.toLowerCase()]) {
    const { tokens, nanCount } = alignTokensToText(CURIE_RAW, text);
    assert.equal(nanCount, 0);
    assert.equal(tokens.filter((t) => t.start == null).length, 0);
    for (const tok of tokens) {
      assert.equal(text.slice(tok.start, tok.end), tok.surface);
    }
    assert.equal(tokens[0].surface, text.slice(0, 5));
    assert.equal(tokens[2].isSubword, true);
  }
});

test("aggregation strategies (none vs simple vs first vs average) produce expected spans", () => {
  const noneRes = mergeEntities(CUPERTINO_RAW, CUPERTINO_TEXT, { strategy: "none" });
  // In "none" mode, cup / ##ert / ##ino stay 3 separate subword units
  assert.equal(noneRes.spans.filter((s) => s.type === "LOC").length, 4);
  assert.deepEqual(
    noneRes.spans.map((s) => s.text),
    ["apple", "cup", "ert", "ino", "california"],
  );

  const simpleRes = mergeEntities(CUPERTINO_RAW, CUPERTINO_TEXT, { strategy: "simple" });
  assert.deepEqual(
    simpleRes.spans.map((s) => `${s.type}:${s.text}`),
    ["ORG:apple", "LOC:cupertino", "LOC:california"],
  );

  // Check regroupEntities switching between none and simple without re-running inference
  const regNone = regroupEntities(simpleRes.tokens, CUPERTINO_TEXT, { strategy: "none" });
  assert.equal(regNone.allSpans.length, 5);

  // Average softmax path
  const withProbs = CURIE_RAW.map((t) => ({ ...t, probs: probsFor(t.entity, t.score) }));
  const avgRes = mergeEntities(withProbs, CURIE_TEXT, { strategy: "average" });
  assert.deepEqual(
    avgRes.spans.map((s) => `${s.type}:${s.text}`),
    ["PER:Marie Curie", "ORG:Sorbonne", "LOC:Paris", "LOC:France"],
  );
  assert.deepEqual(countByType(avgRes.spans), { PER: 1, ORG: 1, LOC: 2, MISC: 0 });
  assert.equal(filterSpans(avgRes.allSpans, { minScore: 0.96 }).length, 2);
  assert.equal(bioMerge([], "").length, 0);
  assert.equal(chunkText("short text").length, 1);
  assert.ok(chunkText("word ".repeat(500), { maxChars: 200 }).length > 5);
});

test("analyzeCaseInvariance verifies identical input_ids, 0 logit diff, and span parity", () => {
  assert.equal(makeCaseVariant("Marie Curie", "lower"), "marie curie");
  assert.equal(makeCaseVariant("Marie Curie", "upper"), "MARIE CURIE");
  assert.equal(makeCaseVariant("Marie Curie", "original"), "Marie Curie");
  assert.equal(CASE_VARIANTS.length, 3);

  const spans = mergeEntities(CURIE_RAW, CURIE_TEXT, { strategy: "simple" }).spans;
  const ids = [101, 5032, 12731, 102];
  const logits = [0.1, -2.3, 4.5, 0.9];
  const rows = analyzeCaseInvariance({
    original: { inputIds: ids, headLogits: logits, spans, ms: 20 },
    lower: { inputIds: ids, headLogits: logits, spans, ms: 18 },
    upper: { inputIds: ids, headLogits: logits, spans, ms: 19 },
  });
  assert.equal(rows.length, 3);
  for (const r of rows) {
    assert.equal(r.idsIdentical, true);
    assert.equal(r.spansIdentical, true);
    assert.equal(r.maxLogitDiff, 0);
  }
});

test("redactEntities, buildEntityIndex, and buildKnowledgeGraph", () => {
  const spans = mergeEntities(CURIE_RAW, CURIE_TEXT, { strategy: "simple" }).spans;
  const tagRed = redactEntities(CURIE_TEXT, spans, { enabledTypes: ["PER", "LOC"], mode: "tag" });
  assert.equal(tagRed.redactedText, "[PER] worked at the Sorbonne in [LOC], [LOC].");
  assert.equal(tagRed.redactedCount, 3);

  const pseudoRed = redactEntities(CURIE_TEXT, spans, {
    enabledTypes: ["PER", "LOC"],
    mode: "pseudonym",
  });
  assert.equal(pseudoRed.redactedText, "[PER_1] worked at the Sorbonne in [LOC_1], [LOC_2].");

  const idx = buildEntityIndex([
    { id: "d1", spans },
    { id: "d2", spans: [{ type: "LOC", text: "paris", score: 0.95, start: 0, end: 5 }] },
  ]);
  const paris = idx.find((e) => e.text.toLowerCase() === "paris");
  assert.equal(paris.mentions, 2);
  assert.equal(paris.docCount, 2);

  const graph = buildKnowledgeGraph(CURIE_TEXT, spans);
  assert.equal(graph.nodes.length, 4);
  assert.equal(graph.edges.length, 6);
  for (const n of graph.nodes) {
    assert.ok(n.x >= 0 && n.x <= 1 && n.y >= 0 && n.y <= 1);
  }
});

test("ragged-safe RFC 4180 CSV parser & OWASP formula-safe exports w/ explicit 0-row headers", () => {
  const csvSample =
    '\uFEFFid,transcript,extra\r\n1,"hello ""world""\nline2",tag1,ragged_extra\r\n2,"paris is nice"\r\n';
  const rows = parseRfc4180Csv(csvSample);
  assert.equal(rows.length, 3);
  assert.equal(rows[1][1], 'hello "world"\nline2');
  assert.equal(rows[1].length, 4);
  assert.equal(rows[2].length, 2);

  const parsed = parseBatchUpload(csvSample, "calls.csv");
  assert.equal(parsed.format, "csv");
  assert.equal(parsed.detectedColumn, "transcript");
  assert.equal(parsed.docs.length, 2);

  // OWASP CSV injection prevention
  assert.equal(csvCell("=CMD()"), "'=CMD()");
  assert.equal(csvCell("+1234"), "'+1234");
  assert.equal(csvCell("-evil"), "'-evil");
  assert.equal(csvCell("@sum"), "'@sum");
  assert.equal(csvCell("\ttab"), "'\ttab");

  // Explicit 0-row headers
  const emptyEntityCsv = toEntityCsv([{ id: "d1", title: "empty", spans: [] }]);
  assert.equal(emptyEntityCsv, `${ENTITY_CSV_COLUMNS.join(",")}\r\n`);
  assert.equal(toCsv([], ["a", "b"]), "a,b\r\n");

  const json = JSON.parse(formatExportJson({ entities: [] }));
  assert.equal(json.upstreamModel, "dslim/bert-base-NER-uncased");
  assert.equal(json.onnxModel, "Xenova/bert-base-NER-uncased");
});

// ── Worker client lifecycle tests ────────────────────────────────────────────

class FakeWorker extends EventTarget {
  constructor(url) {
    super();
    this.url = String(url);
    this.sent = [];
    this.terminated = false;
  }
  postMessage(msg) {
    this.sent.push(msg);
  }
  terminate() {
    this.terminated = true;
  }
  emit(data) {
    this.dispatchEvent(new MessageEvent("message", { data }));
  }
}

test("BertNerEngine: coalesced load, strict FIFO extract, disposeEpoch/isDisposed, error recovery", async () => {
  const made = [];
  const engine = new BertNerEngine({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      made.push(w);
      return w;
    },
  });

  // Coalesced concurrent load() sends only one { type: "load" }
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(made.length, 1);
  assert.match(made[0].url, /bert-base-ner-uncased\/worker\.js$/);
  assert.equal(made[0].sent.filter((m) => m.type === "load").length, 1);
  made[0].emit({ type: "ready", device: "wasm", dtype: "q8", sizeMB: 110.84 });
  await Promise.all([l1, l2]);
  assert.equal(engine.ready, true);

  // Strict FIFO serialization: second extract queues behind first
  const p1 = engine.extract("first text");
  const p2 = engine.extract("second text");
  assert.equal(made[0].sent.filter((m) => m.type === "extract").length, 1);
  const firstId = made[0].sent.find((m) => m.type === "extract").id;
  made[0].emit({ type: "result", id: firstId, tokens: [], pipelineMs: 12, nanCount: 0 });
  await p1;
  assert.equal(made[0].sent.filter((m) => m.type === "extract").length, 2);

  // dispose rejects queued work with err.isDisposed = true and ignores late messages
  engine.dispose("released");
  await assert.rejects(p2, (err) => err.isDisposed === true);
  assert.equal(made[0].terminated, true);
  assert.deepEqual(made[0].sent.at(-1), { type: "dispose" });
  made[0].emit({ type: "ready" });
  assert.equal(engine.ready, false);

  // Load-phase failure tears down so Retry creates a fresh worker
  const lp = engine.load();
  made[1].emit({ type: "error", message: "network down" });
  await assert.rejects(lp, /network down/);
  assert.equal(made[1].terminated, true);

  const retry = engine.load();
  assert.equal(made.length, 3);
  made[2].emit({ type: "ready", device: "wasm" });
  await retry;
  assert.equal(makeDisposedError().isDisposed, true);
});

// ── Static contracts across all 5 routes, worker, css, and manifests ─────────

test("all 5 routes, worker, controller, css, and manifests satisfy static invariants", () => {
  const walk = (d) =>
    fs.readdirSync(d, { withFileTypes: true }).flatMap((e) =>
      e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]
    );
  const files = walk(MODEL_DIR);

  assert.equal(
    fs.existsSync(path.join(MODEL_DIR, "acceptance.json")),
    false,
    "must not ship acceptance.json",
  );
  assert.deepEqual(
    files.filter((f) => /\.(png|jpe?g|webp|gif|wav|mp3|ogg|webm|mp4)$/i.test(f)),
    [],
    "must not bundle raster/audio media inside models/bert-base-ner-uncased/",
  );

  for (const f of files) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@3\.7\.5[^\s/"'`<>]/,
      `${rel} punctuation after package marker`,
    );
    if (/\.(html|js|mjs|css)$/.test(f)) {
      assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
      assert.doesNotMatch(src, /var\(--(?:ok|err)\)/, `${rel} must use --good/--bad`);
      assert.doesNotMatch(
        src.replace(/<link[^>]*rel="icon"[^>]*>/g, ""),
        /#[0-9a-fA-F]{3,8}\b(?![\w-])/,
        `${rel} contains a raw hex colour`,
      );
    }
    if (/\.(html|js|mjs)$/.test(f)) {
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        assert.doesNotMatch(src, re, `Non-literal stage pattern ${re} in ${rel}`);
      }
      assert.doesNotMatch(src, /ted\.wav/i, `${rel} must never reference ted.wav`);
      assert.doesNotMatch(
        src,
        /stopPropagation\s*\(/,
        `${rel} must not call stopPropagation() on dropzone`,
      );
    }
  }

  // Exact STAGE_PATTERNS extraction
  const extractedStages = new Set();
  for (const f of files) {
    if (!/\.(js|mjs|html)$/.test(f)) continue;
    const src = fs.readFileSync(f, "utf8");
    for (const re of STAGE_PATTERNS) {
      re.lastIndex = 0;
      let m;
      while ((m = re.exec(src))) extractedStages.add(m[1]);
    }
  }
  assert.deepEqual([...extractedStages].sort(), [
    "Xenova/bert-base-NER-uncased",
    "Xenova/whisper-tiny.en",
  ]);

  // Worker invariants
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /@huggingface\/transformers@/, "worker.js must use shared pin");
  assert.match(workerSrc, /pipeline\(\s*"token-classification",\s*"Xenova\/bert-base-NER-uncased"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\);/);
  assert.match(workerSrc, /disposeEpoch \+= 1;/);
  assert.match(workerSrc, /const reqDispose = disposeEpoch;\s*await enqueueOp/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /cancelledByEpoch/);

  // CSS invariants
  const css = fs.readFileSync(path.join(MODEL_DIR, "bert-ner.css"), "utf8");
  assert.match(css, /\.bn-upload input\[type="file"\][\s\S]*?inset: 0/);
  assert.match(css, /\.bn-upload:focus-within,\s*\.bn-upload:has\(input:focus-visible\)/);
  assert.match(css, /min-block-size: 44px/);
  assert.match(css, /min-inline-size: 44px/);

  // All 5 HTML routes + show-code line accuracy
  const routes = ["", "basics/", "practical/", "wild/", "multi-model/"];
  const lineCache = new Map();
  for (const r of routes) {
    const rel = `models/bert-base-ner-uncased/${r}index.html`;
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(
      html,
      new RegExp(
        `<link rel="canonical" href="https://webai\\.show/models/bert-base-ner-uncased/${r}" />`,
      ),
    );
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /<nav class="ladder-nav"/);
    assert.match(html, /<main id="content"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /bert-ner\.css/);
    assert.match(html, /MIT/);
    assert.match(html, /dslim\/bert-base-NER-uncased/);
    assert.match(html, /q8/);
    assert.match(html, /role="status"/);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /isDisposedError/);
    assert.match(html, /onDispose:/);
    assert.match(html, /hasInputError = false/);
    assert.match(html, /pagehide/);
    assert.match(html, /modelId: "Xenova\/bert-base-NER-uncased"/);
    assert.equal(
      (html.match(/aria-current="page"/g) || []).length,
      2,
      `${rel} crumbs + ladder aria-current`,
    );

    const panels = [
      ...html.matchAll(
        /<details class="show-code" data-src="([^"]+)" data-lines="(\d+)-(\d+)">\s*<summary>([\s\S]*?)<\/summary>/g,
      ),
    ];
    assert.ok(panels.length >= 2, `${rel} has show-code panels`);
    assert.equal(panels.length, (html.match(/<details class="show-code"/g) || []).length);
    for (const [, src, a, b, summary] of panels) {
      const file = path.resolve(path.dirname(path.join(ROOT, rel)), src);
      if (!lineCache.has(file)) lineCache.set(file, fs.readFileSync(file, "utf8").split("\n"));
      const lines = lineCache.get(file);
      const fn = /: (\w+)\(\)/.exec(summary.trim())?.[1];
      assert.ok(fn, `${rel} summary names function: ${summary}`);
      assert.match(
        lines[Number(a) - 1],
        new RegExp(`^(?:export\\s+)?(?:async\\s+)?function\\s+${fn}\\(`),
        `${rel} ${src}:${a} starts ${fn}()`,
      );
      assert.equal(lines[Number(b) - 1], "}", `${rel} ${src}:${b} closes ${fn}()`);
    }
  }

  // Multi-model Pack Bar & stage-card layout checks
  const multi = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packIdx = multi.indexOf("<div data-model-pack></div>");
  const cardsIdx = multi.indexOf('<div class="bn-stage-cards">');
  assert.ok(packIdx > 0 && packIdx < cardsIdx, "data-model-pack sits above stage cards");
  const cardsBlock = multi.slice(cardsIdx, multi.indexOf("</section>", cardsIdx));
  assert.doesNotMatch(cardsBlock, /class="status"/, "status must stay outside stage cards");
  assert.match(multi, /group: false/);
  assert.match(multi, /s1ReleasedAt = -Infinity/);
  assert.match(multi, /s2ReleasedAt = -Infinity/);
  assert.match(multi, /getSnapshot\?\.\(\)/);
  assert.match(multi, /whisper-tiny-en\/whisper-tiny-en\.js/);

  // Schema validation for conformance.json and _questions.json
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  const q = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(q), []);
});
