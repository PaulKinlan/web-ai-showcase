// Unit + worker-lifecycle + static-contract tests for
// models/distilbert-base-multilingual-cased-ner-hrl/ (10 HRL NER + MiniLM cross-lingual linking).
// Browser-free and network-free: inputs below use real raw outputs captured live from
// Xenova/distilbert-base-multilingual-cased-ner-hrl in Chrome.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  alignTokensToText,
  ALL_ENTITY_TYPES,
  analyzePerturbations,
  argmax,
  bioMerge,
  buildCooccurrence,
  buildEntityContexts,
  buildEntityIndex,
  chunkText,
  clusterCrossLingualEntities,
  CODESWITCH_PRESETS,
  computeFertility,
  cosineSimilarity,
  countByType,
  csvCell,
  DEFAULT_STRATEGY,
  DEFAULT_THRESHOLD,
  detectScriptTags,
  detectTextDir,
  DEVICE,
  ENTITY_META,
  ENTITY_TYPES,
  filterSpans,
  formatExportJson,
  groupWordPieces,
  hitTestNode,
  HRL_LANGUAGES,
  ID2LABEL,
  layoutGraph,
  LICENSE_NAME,
  makePerturbationVariant,
  mergeEntities,
  MULTI_MODEL_PRESETS,
  MULTILINGUAL_CORPUS,
  naiveTokenSpans,
  neighborsOf,
  normalizeEntityKey,
  NUM_LABELS,
  ONNX_FILE,
  ONNX_MODEL_ID,
  OVERVIEW_PRESETS,
  PARALLEL_EVENTS,
  parseBatchInput,
  parseBioLabel,
  parseDelimited,
  parseFiniteThreshold,
  redactEntities,
  regroupEntities,
  shiftOffsets,
  SLUG,
  softmax,
  splitSentences,
  STAGE2_BYTES,
  STAGE2_DIM,
  STAGE2_DTYPE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  stripDiacritics,
  TASK,
  toConllBio,
  toCsv,
  toEntityCsv,
  toIndexCsv,
  typeMassFromProbs,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
  wordTokenize,
} from "../models/distilbert-base-multilingual-cased-ner-hrl/mner-core.mjs";
import {
  makeDisposedError,
  MnerEngine,
  MultiEmbedClient,
  placeGraphLabels,
} from "../models/distilbert-base-multilingual-cased-ner-hrl/mner.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/distilbert-base-multilingual-cased-ner-hrl");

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

const T = (word, entity, score, index) => ({ word, entity, score, index });

// Live-captured outputs from Xenova/distilbert-base-multilingual-cased-ner-hrl in Chrome
const ZH_TEXT = "玛丽·居里曾在法国巴黎的索邦大学工作，后来联合国教科文组织在巴黎设立总部。";
const ZH_RAW = [
  T("玛", "B-PER", 1.0, 1), T("丽", "I-PER", 1.0, 2), T("·", "I-PER", 1.0, 3), T("居", "I-PER", 1.0, 4), T("里", "I-PER", 1.0, 5),
  T("曾", "O", 1.0, 6), T("在", "O", 1.0, 7),
  T("法", "B-LOC", 1.0, 8), T("国", "I-LOC", 1.0, 9),
  T("巴", "B-LOC", 1.0, 10), T("黎", "I-LOC", 1.0, 11),
  T("的", "O", 1.0, 12),
  T("索", "B-ORG", 1.0, 13), T("邦", "I-ORG", 1.0, 14), T("大", "I-ORG", 1.0, 15), T("学", "I-ORG", 1.0, 16),
  T("工", "O", 1.0, 17), T("作", "O", 1.0, 18), T("，", "O", 1.0, 19), T("后", "O", 1.0, 20), T("来", "O", 1.0, 21),
  T("联", "B-ORG", 1.0, 22), T("合", "I-ORG", 1.0, 23), T("国", "I-ORG", 1.0, 24), T("教", "I-ORG", 1.0, 25),
  T("科", "I-ORG", 1.0, 26), T("文", "I-ORG", 1.0, 27), T("组", "I-ORG", 1.0, 28), T("织", "I-ORG", 1.0, 29),
  T("在", "O", 1.0, 30), T("巴", "B-LOC", 1.0, 31), T("黎", "I-LOC", 1.0, 32),
  T("设", "O", 1.0, 33), T("立", "O", 1.0, 34), T("总", "O", 1.0, 35), T("部", "O", 1.0, 36), T("。", "O", 1.0, 37),
];

const AR_TEXT = "التقى أنطونيو غوتيريش بممثلين عن الأمم المتحدة في باريس وجنيف عام 2023.";
const AR_RAW = [
  T("ال", "O", 1.0, 1), T("##ت", "O", 1.0, 2), T("##قى", "O", 1.0, 3),
  T("أن", "B-PER", 1.0, 4), T("##ط", "I-PER", 1.0, 5), T("##وني", "I-PER", 1.0, 6), T("##و", "I-PER", 1.0, 7),
  T("غ", "I-PER", 1.0, 8), T("##وت", "I-PER", 1.0, 9), T("##يري", "I-PER", 1.0, 10), T("##ش", "I-PER", 1.0, 11),
  T("ب", "O", 1.0, 12), T("##م", "O", 1.0, 13), T("##مثل", "O", 1.0, 14), T("##ين", "O", 1.0, 15), T("عن", "O", 1.0, 16),
  T("الأمم", "B-ORG", 1.0, 17), T("المتحدة", "I-ORG", 1.0, 18), T("في", "O", 1.0, 19),
  T("باريس", "B-LOC", 1.0, 20), T("و", "O", 1.0, 21), T("##جن", "B-LOC", 0.6, 22), T("##يف", "O", 0.9, 23),
  T("عام", "O", 1.0, 24), T("202", "O", 1.0, 25), T("##3", "O", 1.0, 26), T(".", "O", 1.0, 27),
];

const LV_TEXT = "Egils Levits tikās Rīgā ar Eiropas Savienības pārstāvjiem Latvijā.";
const LV_RAW = [
  T("E", "B-PER", 1.0, 1), T("##gil", "I-PER", 0.98, 2), T("##s", "I-PER", 1.0, 3),
  T("Levi", "I-PER", 1.0, 4), T("##ts", "I-PER", 1.0, 5),
  T("tik", "O", 1.0, 6), T("##ās", "O", 1.0, 7),
  T("Rīgā", "B-LOC", 1.0, 8), T("ar", "O", 1.0, 9),
  T("Eiropas", "B-LOC", 0.99, 10), T("Sa", "I-LOC", 0.98, 11), T("##vien", "I-LOC", 0.92, 12), T("##ības", "I-LOC", 0.96, 13),
  T("p", "O", 1.0, 14), T("##ār", "O", 1.0, 15), T("##stāv", "O", 1.0, 16), T("##jiem", "O", 1.0, 17),
  T("Latvijā", "B-LOC", 1.0, 18), T(".", "O", 1.0, 19),
];

function probsFor(label, p, second = null, p2 = 0) {
  const ids = Object.entries(ID2LABEL);
  const rest = (1 - p - p2) / (ids.length - (second ? 2 : 1));
  return ids.map(([, l]) => (l === label ? p : l === second ? p2 : rest));
}

test("grounded metadata constants match HF API & live config.json", () => {
  assert.equal(SLUG, "distilbert-base-multilingual-cased-ner-hrl");
  assert.equal(UPSTREAM_MODEL, "Davlan/distilbert-base-multilingual-cased-ner-hrl");
  assert.equal(ONNX_MODEL_ID, "Xenova/distilbert-base-multilingual-cased-ner-hrl");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(TASK, "token-classification");
  assert.equal(DEVICE, "wasm");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_BYTES, 135359829);
  assert.equal(WASM_SIZE_MB, 135.36);
  assert.equal(Math.round(WASM_BYTES / 1e4) / 100, WASM_SIZE_MB);
  assert.equal(VOCAB_SIZE, 119547);
  assert.equal(LICENSE_NAME, "AFL-3.0");
  assert.equal(NUM_LABELS, 9);
  assert.deepEqual(Object.values(ID2LABEL), ["O", "B-DATE", "I-DATE", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]);
  assert.deepEqual(ENTITY_TYPES, ["PER", "ORG", "LOC"]);
  assert.deepEqual(ALL_ENTITY_TYPES, ["PER", "ORG", "LOC", "DATE"]);
  assert.equal(HRL_LANGUAGES.length, 10);
  assert.equal(OVERVIEW_PRESETS.length, 10);
  assert.equal(STAGE2_MODEL_ID, "Xenova/paraphrase-multilingual-MiniLM-L12-v2");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_BYTES, 118308126);
  assert.equal(STAGE2_SIZE_MB, 118.31);
  assert.equal(STAGE2_DIM, 384);
  for (const list of [OVERVIEW_PRESETS, PARALLEL_EVENTS, MULTILINGUAL_CORPUS, CODESWITCH_PRESETS, MULTI_MODEL_PRESETS]) {
    assert.ok(list.length >= 3);
    assert.equal(new Set(list.map((p) => p.id)).size, list.length);
  }
});

test("parseBioLabel, softmax, parseFiniteThreshold, detectTextDir, detectScriptTags", () => {
  assert.deepEqual(parseBioLabel("B-PER"), { raw: "B-PER", bioTag: "B", entityType: "PER" });
  assert.deepEqual(parseBioLabel("B-DATE"), { raw: "B-DATE", bioTag: "B", entityType: "DATE" });
  assert.equal(parseBioLabel("O").entityType, "O");
  assert.equal(parseFiniteThreshold("0.00", 0.5), 0);
  assert.equal(parseFiniteThreshold("invalid", 0.5), 0.5);
  assert.equal(detectTextDir(AR_TEXT), "rtl");
  assert.equal(detectTextDir(ZH_TEXT), "ltr");
  assert.deepEqual(detectScriptTags("Tim Cook visited 北京"), ["Latin", "CJK"]);
  assert.deepEqual(detectScriptTags("UNESCO في جنيف"), ["Latin", "Arabic"]);
  const s = softmax([1000, 1000, 1000]);
  assert.ok(s.every((x) => Math.abs(x - 1 / 3) < 1e-9));
  const mass = typeMassFromProbs(probsFor("B-LOC", 0.7, "I-LOC", 0.2));
  assert.ok(Math.abs(mass.LOC - 0.9) < 1e-9);
});

test("alignTokensToText and bioMerge handle CJK non-spacing boundaries, Arabic RTL & Latvian diacritics", () => {
  const zh = mergeEntities(ZH_RAW, ZH_TEXT, { strategy: "first" });
  assert.equal(zh.unaligned, 0);
  assert.equal(zh.nanCount, 0);
  // Critical CJK test: 法国 (B-LOC I-LOC) and 巴黎 (B-LOC I-LOC) at zero gap MUST stay 2 separate LOC entities!
  assert.deepEqual(
    zh.allSpans.map((s) => `${s.type}:${s.text}`),
    ["PER:玛丽·居里", "LOC:法国", "LOC:巴黎", "ORG:索邦大学", "ORG:联合国教科文组织", "LOC:巴黎"],
  );

  const ar = mergeEntities(AR_RAW, AR_TEXT, { strategy: "first" });
  assert.equal(ar.unaligned, 0);
  assert.deepEqual(
    ar.allSpans.map((s) => `${s.type}:${s.text}`),
    ["PER:أنطونيو غوتيريش", "ORG:الأمم المتحدة", "LOC:باريس"],
  );
  // Under max strategy, ##جن (0.60 B-LOC) vs و (1.0 O) → O wins; if ##جن has higher prob, word is LOC
  const arWord = ar.words.find((w) => w.text === "وجنيف");
  assert.equal(arWord.disagreement, true);

  // Vocalized Arabic tashkeel fallback aligns to the immediate vocalized token, not a later unvocalized occurrence
  const voc = alignTokensToText([T("باريس", "B-LOC", 0.99, 1)], "فِي بَارِيسَ");
  assert.equal(voc.tokens[0].start, 4);
  assert.equal(voc.tokens[0].end, 12);

  const vocOrder = alignTokensToText(
    [T("باريس", "B-LOC", 0.99, 1), T("ثم", "O", 1.0, 2), T("باريس", "B-LOC", 0.99, 3)],
    "فِي بَارِيسَ ثم باريس",
  );
  assert.deepEqual(
    vocOrder.tokens.map((t) => [t.start, t.end]),
    [[4, 12], [13, 15], [16, 21]],
  );

  // Astral UTF-16 surrogate pairs (e.g. 🌍) keep exact downstream offsets
  const astral = alignTokensToText([T("🌍", "O", 1.0, 1), T("Paris", "B-LOC", 0.99, 2)], "🌍 Paris");
  assert.deepEqual(
    astral.tokens.map((t) => [t.start, t.end]),
    [[0, 2], [3, 8]],
  );

  const lv = mergeEntities(LV_RAW, LV_TEXT, { strategy: "first" });
  assert.equal(lv.unaligned, 0);
  assert.deepEqual(lv.allSpans.map((s) => `${s.type}:${s.text}`), ["PER:Egils Levits", "LOC:Rīgā", "LOC:Eiropas Savienības", "LOC:Latvijā"]);

  // COVID-19 non-CJK hyphenated zero-gap still merges
  const covid = bioMerge(
    [
      { start: 0, end: 5, bioTag: "B", entityType: "ORG", score: 0.9, label: "B-ORG" },
      { start: 5, end: 6, bioTag: "B", entityType: "ORG", score: 0.8, label: "B-ORG" },
      { start: 6, end: 8, bioTag: "B", entityType: "ORG", score: 0.85, label: "B-ORG" },
    ],
    "ACME-42",
  );
  assert.deepEqual(covid.map((s) => s.text), ["ACME-42"]);
});

test("computeFertility, splitSentences, chunkText, wordTokenize & CoNLL CJK export", () => {
  const fZh = computeFertility(alignTokensToText(ZH_RAW, ZH_TEXT).tokens, ZH_TEXT);
  assert.equal(fZh.tokenCount, 37);
  assert.equal(fZh.subwordCount, 0);
  const fAr = computeFertility(alignTokensToText(AR_RAW, AR_TEXT).tokens, AR_TEXT);
  assert.ok(fAr.fertility > 1.5, `Arabic fertility expected > 1.5, got ${fAr.fertility}`);

  const sents = splitSentences("玛丽·居里工作。联合国会议。");
  assert.equal(sents.length, 2);
  const zhChunks = chunkText("北".repeat(900));
  assert.ok(zhChunks.every((c) => c.text.length <= 400));

  const zhResult = mergeEntities(ZH_RAW, ZH_TEXT);
  const conll = toConllBio([{ id: "zh-1", text: ZH_TEXT, spans: zhResult.allSpans }]);
  assert.match(conll, /法\tB-LOC\n国\tI-LOC\n巴\tB-LOC\n黎\tI-LOC/);
});

test("parseBatchInput (ragged CSV, TSV, JSON, MD) + formula-safe CSV + upstreamModel JSON export", () => {
  const csv = 'title,lang,text\n"Eq",en,"=HYPERLINK(""http://x"",""y"")"\n"LeadSpace",en," +cmd"\n"Ragged"\n';
  const docs = parseBatchInput("test.csv", csv);
  assert.equal(docs.length, 2);
  assert.equal(docs[0].lang, "en");
  const outCsv = toEntityCsv([{ id: "d1", title: "T", lang: "en", spans: [{ type: "ORG", text: " =1+1", start: 0, end: 5, score: 0.9 }] }]);
  assert.match(outCsv, /,' =1\+1,/);
  const idxCsv = toIndexCsv(buildEntityIndex([{ id: "d1", lang: "zh", spans: [{ type: "LOC", text: "巴黎", score: 0.99 }] }]));
  assert.match(idxCsv, /zh/);
  const emptyLinksCsv = toCsv([], ["type_a", "entity_a", "scripts_a", "type_b", "entity_b", "scripts_b", "cosine_similarity", "cross_script"]);
  assert.equal(emptyLinksCsv, "type_a,entity_a,scripts_a,type_b,entity_b,scripts_b,cosine_similarity,cross_script\r\n");

  const json = JSON.parse(formatExportJson({ stage2Model: STAGE2_MODEL_ID }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.model, undefined);
});

test("perturbation analysis, co-occurrence graph, collision-free labels & selective redaction", () => {
  assert.equal(stripDiacritics("Élysée Rīgā García بَارِيس"), "Elysee Riga Garcia باريس");
  assert.equal(makePerturbationVariant("Élysée", "strip-diacritics"), "Elysee");
  const pert = analyzePerturbations({
    original: [{ type: "LOC", text: "Élysée", score: 0.95 }],
    "strip-diacritics": [{ type: "LOC", text: "Elysee", score: 0.85 }],
    lower: [],
    upper: [{ type: "ORG", text: "ELYSEE", score: 0.5 }],
  });
  assert.equal(pert[1].recall, 1);
  assert.equal(pert[2].recall, 0);
  assert.equal(pert[3].typeFlips, 1);

  const story = "Tim Cook visited 北京. Marie Curie worked in 巴黎 with Albert Einstein.";
  const spans = [
    { type: "PER", start: 0, end: 8, text: "Tim Cook", score: 0.99 },
    { type: "LOC", start: 17, end: 19, text: "北京", score: 0.99 },
    { type: "PER", start: 21, end: 32, text: "Marie Curie", score: 0.99 },
    { type: "LOC", start: 43, end: 45, text: "巴黎", score: 0.99 },
    { type: "PER", start: 51, end: 66, text: "Albert Einstein", score: 0.99 },
  ];
  const g = buildCooccurrence(story, spans);
  assert.equal(g.nodes.length, 5);
  assert.equal(g.edges.length, 4);
  const pos = layoutGraph(g, { mode: "force" });
  const placed = placeGraphLabels(g.nodes, pos, 320, 360, (s) => s.length * 7);
  for (let i = 0; i < placed.length; i++) {
    for (let j = i + 1; j < placed.length; j++) {
      const A = placed[i], B = placed[j];
      const overlap = A.x < B.x + B.w && A.x + A.w > B.x && A.y < B.y + B.h && A.y + A.h > B.y;
      assert.equal(overlap, false);
    }
  }
  assert.ok(neighborsOf(g, normalizeEntityKey("PER", "Marie Curie")).length === 2);
  const red = redactEntities(story, spans, { types: ["PER"], mode: "pseudonym" });
  assert.match(red.redactedText, /\[PER_1\] visited 北京/);
});

test("Stage 2 cross-lingual entity context & cosine clustering", () => {
  const text = "Paris is in France.\nباريس مدينة جميلة.\n巴黎是法国首都。";
  const spans = [
    { type: "LOC", start: 0, end: 5, text: "Paris", score: 0.99 },
    { type: "LOC", start: 12, end: 18, text: "France", score: 0.99 },
    { type: "LOC", start: 20, end: 25, text: "باريس", score: 0.99 },
    { type: "LOC", start: 39, end: 41, text: "巴黎", score: 0.99 },
  ];
  const { items } = buildEntityContexts(text, spans);
  assert.equal(items.length, 4);
  const vecs = [
    [1, 0, 0], // Paris
    [0, 1, 0], // France
    [0.95, 0.31, 0], // باريس (~0.95 with Paris)
    [0.93, 0.36, 0], // 巴黎 (~0.93 with Paris)
  ];
  assert.ok(cosineSimilarity(vecs[0], vecs[2]) > 0.9);
  const { clusters, pairs } = clusterCrossLingualEntities(items, vecs, { threshold: 0.75, sameTypeOnly: true });
  assert.equal(clusters[0].size, 3);
  assert.equal(clusters[0].crossScript, true);
  assert.ok(pairs.some((p) => p.crossScript && p.sim > 0.9));
});

// ── Worker client lifecycle (fake workers) ────────────────────────────────────

class FakeWorker extends EventTarget {
  constructor(url) {
    super();
    this.url = String(url);
    this.sent = [];
    this.terminated = false;
  }
  postMessage(m) {
    this.sent.push(m);
  }
  terminate() {
    this.terminated = true;
  }
  emit(data) {
    this.dispatchEvent(new MessageEvent("message", { data }));
  }
}

test("MnerEngine & MultiEmbedClient: coalesced load, FIFO requests, load-error teardown, isDisposed", async () => {
  const made = [];
  const engine = new MnerEngine({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      made.push(w);
      return w;
    },
  });
  await assert.rejects(engine.extract("x"), /not initialised/);
  const p1 = engine.load();
  const p2 = engine.load();
  assert.equal(made.length, 1);
  assert.match(made[0].url, /distilbert-base-multilingual-cased-ner-hrl\/worker\.js$/);
  made[0].emit({ type: "ready", device: "wasm", dtype: "q8", sizeMB: 135.36, numLabels: 9, id2label: ID2LABEL });
  await Promise.all([p1, p2]);

  const e1 = engine.extract("Paris");
  const e2 = engine.extract("باريس", { withProbs: false, strategy: "first" });
  assert.equal(made[0].sent.length, 2);
  made[0].emit({ type: "result", id: 1, text: "Paris" });
  assert.equal((await e1).text, "Paris");
  made[0].emit({ type: "error", id: 2, message: "boom" });
  await assert.rejects(e2, /boom/);

  const q = engine.extract("巴黎");
  engine.dispose("bye");
  await assert.rejects(q, (err) => err.isDisposed === true && /bye/.test(err.message));
  assert.equal(made[0].terminated, true);
  assert.equal(makeDisposedError().isDisposed, true);

  const embMade = [];
  const emb = new MultiEmbedClient({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      embMade.push(w);
      return w;
    },
  });
  const ep = emb.load();
  assert.match(embMade[0].url, /distilbert-base-multilingual-cased-ner-hrl\/embed-worker\.js$/);
  embMade[0].emit({ type: "ready", device: "wasm", dim: 384 });
  assert.equal((await ep).dim, 384);
  await assert.rejects(emb.embedBatch([]), /at least one/);
  const b1 = emb.embedBatch(["Paris", "باريس"]);
  embMade[0].emit({ type: "result", id: 1, vectors: [[1], [1]], dim: 1, nanCount: 0 });
  assert.equal((await b1).vectors.length, 2);
  emb.dispose();
});

// ── Static contracts across all 5 routes ──────────────────────────────────────

test("all 5 routes, workers, controller and manifests satisfy static invariants", () => {
  const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]));
  const files = walk(MODEL_DIR);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false, "no acceptance.json");

  for (const f of files) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    assert.doesNotMatch(src, /@huggingface\/transformers@3\.7\.5[^\s/"'`<>]/, `${rel} punctuation after package marker`);
    assert.doesNotMatch(src, /@huggingface\/transformers@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/, `${rel} non-semver marker`);
    if (/\.(html|js|mjs|css)$/.test(f)) {
      assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
      assert.doesNotMatch(src, /var\(--(?:ok|err)\)/, `${rel} must use --good/--bad`);
      assert.doesNotMatch(src.replace(/<link[^>]*rel="icon"[^>]*>/g, ""), /#[0-9a-fA-F]{3,8}\b(?![\w-])/, `${rel} contains a raw hex colour`);
    }
    if (/\.(html|js|mjs)$/.test(f)) {
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        assert.doesNotMatch(src, re, `Non-literal stage pattern ${re} in ${rel}`);
      }
    }
  }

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
    "Xenova/distilbert-base-multilingual-cased-ner-hrl",
    "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
  ]);

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(workerSrc, /pipeline\("token-classification", "Xenova\/distilbert-base-multilingual-cased-ner-hrl", \{\s*device: "wasm",\s*dtype: "q8"/);
  assert.match(workerSrc, /ignore_labels: \[\]/);

  const embedSrc = fs.readFileSync(path.join(MODEL_DIR, "embed-worker.js"), "utf8");
  assert.match(embedSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(embedSrc, /pipeline\("feature-extraction", "Xenova\/paraphrase-multilingual-MiniLM-L12-v2", \{\s*device: "wasm",\s*dtype: "q8"/);
  assert.match(embedSrc, /pooling: "mean",\s*normalize: true/);

  const routes = ["", "basics/", "practical/", "wild/", "multi-model/"];
  const lineCache = new Map();
  for (const r of routes) {
    const rel = `models/distilbert-base-multilingual-cased-ner-hrl/${r}index.html`;
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, new RegExp(`<link rel="canonical" href="https://webai\\.show/models/distilbert-base-multilingual-cased-ner-hrl/${r}" />`));
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /<nav class="ladder-nav"/);
    assert.match(html, /<main id="content"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /mner\.css/);
    assert.match(html, /AFL-3\.0/);
    assert.match(html, /Davlan\/distilbert-base-multilingual-cased-ner-hrl/);
    assert.match(html, /q8/);
    assert.match(html, /role="status"/);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /err\?\.isDisposed/);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /label: "/);
    assert.match(html, /modelId: "Xenova\/distilbert-base-multilingual-cased-ner-hrl"/);
    assert.equal((html.match(/aria-current="page"/g) || []).length, 2, `${rel} crumbs + ladder current`);

    const panels = [...html.matchAll(/<details class="show-code" data-src="([^"]+)" data-lines="(\d+)-(\d+)">\s*<summary>([\s\S]*?)<\/summary>/g)];
    assert.ok(panels.length >= 1, `${rel} has show-code panels`);
    const summaries = panels.map((p) => p[4].trim());
    for (const s of summaries) assert.match(s, /^Show the code — [\w.-]+: \w+\(\)/);
    assert.equal(new Set(summaries).size, summaries.length);
    for (const [, src, a, b, summary] of panels) {
      const file = path.resolve(path.dirname(path.join(ROOT, rel)), src);
      if (!lineCache.has(file)) lineCache.set(file, fs.readFileSync(file, "utf8").split("\n"));
      const lines = lineCache.get(file);
      const fn = /: (\w+)\(\)/.exec(summary)[1];
      assert.match(lines[Number(a) - 1], new RegExp(`^(?:export\\s+)?(?:async\\s+)?function\\s+${fn}\\(`), `${rel} ${src}:${a} starts ${fn}()`);
      assert.equal(lines[Number(b) - 1], "}", `${rel} ${src}:${b} closes ${fn}()`);
    }
  }

  const multi = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packIdx = multi.indexOf("<div data-model-pack></div>");
  const cardsIdx = multi.indexOf('<div class="mn-stage-cards">');
  assert.ok(packIdx > 0 && packIdx < cardsIdx);
  const cardsBlock = multi.slice(cardsIdx, multi.indexOf('<p class="status" id="stage1Status"'));
  assert.doesNotMatch(cardsBlock, /class="status"/);
  assert.match(multi, /label: "Stage 1 · Multilingual DistilBERT-NER"/);
  assert.match(multi, /label: "Stage 2 · Multilingual MiniLM-L12-v2"/);
  assert.match(multi, /modelId: "Xenova\/paraphrase-multilingual-MiniLM-L12-v2"/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  assert.equal(conf.identity.hfId, "Davlan/distilbert-base-multilingual-cased-ner-hrl");
  const q = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(q), []);
  assert.ok(q.guidanceConsulted.length >= 4);
  for (const fg of q.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind));
    assert.ok(["low", "medium", "high"].includes(fg.priority));
  }
});
