// Unit + worker-lifecycle + static-contract tests for models/distilbert-ner/ (DistilBERT-NER +
// paired DeBERTa-v3-xsmall NLI). Browser-free and network-free: inputs below are the REAL raw
// token-classification outputs captured live from onnx-community/distilbert-NER-ONNX in Chrome.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  alignTokensToText,
  analyzeCaseFragility,
  assembleStage2,
  bioMerge,
  buildCooccurrence,
  buildEntityIndex,
  buildStage2Jobs,
  CARD_METRICS,
  chunkText,
  countByType,
  csvCell,
  DEFAULT_STRATEGY,
  DEFAULT_THRESHOLD,
  DEVICE,
  ENTITY_META,
  ENTITY_TYPES,
  filterSpans,
  formatExportJson,
  groupWordPieces,
  hitTestNode,
  ID2LABEL,
  layoutGraph,
  LICENSE_NAME,
  makeCaseVariant,
  mergeEntities,
  MULTI_MODEL_PRESETS,
  naiveTokenSpans,
  neighborsOf,
  NEWS_CORPUS,
  normalizeEntityKey,
  NUM_LABELS,
  ONNX_FILE,
  ONNX_MODEL_ID,
  OVERVIEW_PRESETS,
  parseBatchInput,
  parseBioLabel,
  parseDelimited,
  redactEntities,
  regroupEntities,
  ROLE_LABELS,
  roleTemplate,
  sanitizeEntityForTemplate,
  seededRandom,
  sentimentTemplate,
  shiftOffsets,
  SLUG,
  softmax,
  splitSentences,
  STAGE2_BYTES,
  STAGE2_DTYPE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  STORY_PRESETS,
  TASK,
  toConllBio,
  toCsv,
  toEntityCsv,
  toIndexCsv,
  TOPIC_TEMPLATE,
  typeMassFromProbs,
  UPSTREAM_MODEL,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
  wordTokenize,
} from "../models/distilbert-ner/ner-core.mjs";
import { makeDisposedError, NerEngine, NliStageClient, placeGraphLabels } from "../models/distilbert-ner/ner.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/distilbert-ner");

// Exact STAGE_PATTERNS & NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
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

// ── Live-captured raw pipeline outputs (Chrome, Transformers.js 3.7.5, WASM q8) ───────────────
const T = (word, entity, score, index) => ({ word, entity, score, index });
const CURIE_TEXT = "Marie Curie worked at the Sorbonne in Paris, France.";
const CURIE_RAW = [
  T("Marie", "B-PER", 0.9966, 1), T("C", "I-PER", 0.9951, 2), T("##uri", "I-PER", 0.9933, 3), T("##e", "I-PER", 0.9959, 4),
  T("worked", "O", 0.9996, 5), T("at", "O", 0.9995, 6), T("the", "O", 0.9819, 7), T("So", "B-LOC", 0.7296, 8),
  T("##rbonne", "B-ORG", 0.4652, 9), T("in", "O", 0.9992, 10), T("Paris", "B-LOC", 0.9976, 11), T(",", "O", 0.9962, 12),
  T("France", "B-LOC", 0.9971, 13), T(".", "O", 0.9996, 14),
];
const UPPER_TEXT = "MARIE CURIE WORKED AT THE SORBONNE IN PARIS, FRANCE.";
const UPPER_RAW = [
  T("MA", "B-PER", 0.5735, 1), T("##RI", "B-PER", 0.6873, 2), T("##E", "B-PER", 0.6931, 3), T("C", "I-ORG", 0.3364, 4),
  T("##UR", "O", 0.4131, 5), T("##IE", "O", 0.6031, 6), T("W", "O", 0.988, 7), T("##OR", "O", 0.9546, 8),
  T("##KE", "O", 0.9822, 9), T("##D", "O", 0.9846, 10), T("AT", "O", 0.9976, 11), T("THE", "O", 0.81, 12),
  T("S", "B-LOC", 0.705, 13), T("##OR", "B-LOC", 0.6678, 14), T("##BO", "B-LOC", 0.7277, 15), T("##N", "B-LOC", 0.5885, 16),
  T("##NE", "B-LOC", 0.3321, 17), T("IN", "O", 0.9165, 18), T("PA", "B-LOC", 0.4287, 19), T("##RI", "O", 0.4777, 20),
  T("##S", "B-LOC", 0.5828, 21), T(",", "O", 0.9989, 22), T("F", "O", 0.8213, 23), T("##RA", "O", 0.7868, 24),
  T("##NC", "O", 0.6695, 25), T("##E", "O", 0.4427, 26), T(".", "O", 0.9992, 27),
];
const LOWER_TEXT = "marie curie worked at the sorbonne in paris, france.";
const LOWER_RAW = [
  T("ma", "O", 0.9645, 1), T("##rie", "O", 0.9802, 2), T("cu", "O", 0.9825, 3), T("##rie", "O", 0.9779, 4),
  T("worked", "O", 0.9998, 5), T("at", "O", 0.9999, 6), T("the", "O", 0.9998, 7), T("so", "O", 0.9355, 8),
  T("##rbonne", "O", 0.972, 9), T("in", "O", 0.9998, 10), T("par", "O", 0.998, 11), T("##is", "O", 0.9743, 12),
  T(",", "O", 0.9994, 13), T("f", "O", 0.9995, 14), T("##rance", "O", 0.9985, 15), T(".", "O", 0.9997, 16),
];
const MERKEL_TEXT = "Angela Merkel met Emmanuel Macron at the Élysée Palace to discuss Volkswagen and the Bundesliga.";
const MERKEL_RAW = [
  T("Angela", "B-PER", 0.999, 1), T("Me", "I-PER", 0.9989, 2), T("##rk", "I-PER", 0.9986, 3), T("##el", "I-PER", 0.9988, 4),
  T("met", "O", 0.9996, 5), T("Emmanuel", "B-PER", 0.9986, 6), T("Mac", "I-PER", 0.9989, 7), T("##ron", "I-PER", 0.9987, 8),
  T("at", "O", 0.9995, 9), T("the", "O", 0.9966, 10), T("É", "B-LOC", 0.8399, 11), T("##ly", "B-LOC", 0.8407, 12),
  T("##s", "B-LOC", 0.7342, 13), T("##ée", "B-LOC", 0.9269, 14), T("Palace", "I-LOC", 0.9593, 15), T("to", "O", 0.9998, 16),
  T("discuss", "O", 0.9997, 17), T("Volkswagen", "B-ORG", 0.5702, 18), T("and", "O", 0.9964, 19), T("the", "O", 0.9974, 20),
  T("Bundesliga", "B-MISC", 0.617, 21), T(".", "O", 0.9997, 22),
];

/** One-hot-ish 9-way distribution with `p` on `label` and the rest spread evenly. */
function probsFor(label, p, second = null, p2 = 0) {
  const ids = Object.entries(ID2LABEL);
  const rest = (1 - p - p2) / (ids.length - (second ? 2 : 1));
  return ids.map(([, l]) => (l === label ? p : l === second ? p2 : rest));
}

test("grounded metadata constants match the live-verified artifacts", () => {
  assert.equal(SLUG, "distilbert-ner");
  assert.equal(UPSTREAM_MODEL, "dslim/distilbert-NER");
  assert.equal(ONNX_MODEL_ID, "onnx-community/distilbert-NER-ONNX");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(TASK, "token-classification");
  assert.equal(DEVICE, "wasm");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_BYTES, 65772734);
  assert.equal(WASM_SIZE_MB, 65.77);
  assert.equal(Math.round(WASM_BYTES / 1e4) / 100, WASM_SIZE_MB);
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(NUM_LABELS, 9);
  assert.deepEqual(Object.values(ID2LABEL), ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]);
  assert.deepEqual(ENTITY_TYPES, ["PER", "ORG", "LOC", "MISC"]);
  for (const t of ENTITY_TYPES) assert.ok(ENTITY_META[t].label && ENTITY_META[t].cls);
  assert.equal(STAGE2_MODEL_ID, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_BYTES, 87246587);
  assert.equal(STAGE2_SIZE_MB, 87.25);
  assert.equal(CARD_METRICS.f1, 0.9217);
  assert.equal(DEFAULT_THRESHOLD, 0.5);
  assert.equal(DEFAULT_STRATEGY, "average");
  for (const list of [OVERVIEW_PRESETS, NEWS_CORPUS, STORY_PRESETS, MULTI_MODEL_PRESETS]) {
    assert.ok(list.length >= 3);
    assert.equal(new Set(list.map((p) => p.id)).size, list.length);
    for (const p of list) assert.ok(p.text.length > 20);
  }
});

test("parseBioLabel, softmax, typeMassFromProbs", () => {
  assert.deepEqual(parseBioLabel("B-PER"), { raw: "B-PER", bioTag: "B", entityType: "PER" });
  assert.deepEqual(parseBioLabel("I-MISC"), { raw: "I-MISC", bioTag: "I", entityType: "MISC" });
  assert.equal(parseBioLabel("O").entityType, "O");
  assert.equal(parseBioLabel("B-DATE").entityType, "O");
  assert.equal(parseBioLabel(undefined).bioTag, "O");
  const s = softmax([1000, 1000, 1000]);
  assert.ok(s.every((x) => Math.abs(x - 1 / 3) < 1e-9));
  assert.deepEqual(softmax([]), []);
  const mass = typeMassFromProbs(probsFor("B-LOC", 0.6, "I-LOC", 0.2));
  assert.ok(Math.abs(mass.LOC - 0.8) < 1e-9);
  assert.ok(Math.abs(mass.O + mass.PER + mass.ORG + mass.LOC + mass.MISC - 1) < 1e-9);
});

test("alignTokensToText recovers exact offsets for cased, ALL-CAPS, lowercase and accented WordPieces", () => {
  const a = alignTokensToText(CURIE_RAW, CURIE_TEXT);
  assert.equal(a.nanCount, 0);
  assert.ok(a.tokens.every((t) => t.start != null));
  assert.deepEqual(a.tokens.slice(0, 4).map((t) => [t.start, t.end]), [[0, 5], [6, 7], [7, 10], [10, 11]]);
  assert.equal(a.tokens[2].isSubword, true);
  assert.equal(a.tokens[8].surface, "rbonne");
  for (const [raw, text] of [[UPPER_RAW, UPPER_TEXT], [LOWER_RAW, LOWER_TEXT], [MERKEL_RAW, MERKEL_TEXT]]) {
    const r = alignTokensToText(raw, text);
    assert.equal(r.tokens.filter((t) => t.start == null).length, 0, `unaligned in ${text}`);
    for (const t of r.tokens) assert.equal(text.slice(t.start, t.end), t.piece);
  }
  // [UNK] consumes one non-space run; NaN scores are counted, never propagated.
  const unk = alignTokensToText([T("Hi", "O", 0.9, 1), T("[UNK]", "O", Number.NaN, 2), T("Bob", "B-PER", 0.9, 3)], "Hi 🙂🙂 Bob");
  assert.equal(unk.nanCount, 1);
  assert.equal(unk.tokens[1].surface, "🙂🙂");
  assert.equal(unk.tokens[2].start, 8);
  // Accent-insensitive fallback when the decode drops the accent.
  const acc = alignTokensToText([T("Elysee", "B-LOC", 0.9, 1)], "the Élysée");
  assert.equal(acc.tokens[0].start, 4);
  assert.equal(acc.tokens[0].end, 10);
});

test("groupWordPieces: first / max / average strategies and sub-token disagreement flags", () => {
  const aligned = alignTokensToText(CURIE_RAW, CURIE_TEXT).tokens;
  const first = groupWordPieces(aligned, { strategy: "first" });
  const words = first.map((w) => w.text);
  assert.deepEqual(words, ["Marie", "Curie", "worked", "at", "the", "Sorbonne", "in", "Paris", ",", "France", "."]);
  const sorbonne = first.find((w) => w.text === "Sorbonne");
  assert.equal(sorbonne.disagreement, true);
  assert.equal(sorbonne.entityType, "LOC");
  // average without probs falls back to first (honestly reported)
  assert.equal(groupWordPieces(aligned, { strategy: "average" })[5].strategy, "first");
  // average with probs: ORG mass wins when the ##rbonne row is confident enough
  const withProbs = aligned.map((t) =>
    t.word === "So" ? { ...t, probs: probsFor("B-LOC", 0.5, "B-ORG", 0.4) }
    : t.word === "##rbonne" ? { ...t, probs: probsFor("B-ORG", 0.8, "B-LOC", 0.1) }
    : { ...t, probs: probsFor(t.entity, 0.9) }
  );
  const avg = groupWordPieces(withProbs, { strategy: "average" });
  const s2 = avg.find((w) => w.text === "Sorbonne");
  assert.equal(s2.strategy, "average");
  assert.equal(s2.label, "B-ORG");
  assert.ok(Math.abs(s2.score - 0.6) < 1e-9);
  // max picks the most confident piece
  const upper = groupWordPieces(alignTokensToText(UPPER_RAW, UPPER_TEXT).tokens, { strategy: "max" });
  const curie = upper.find((w) => w.text === "CURIE");
  assert.equal(curie.label, "O");
  assert.equal(curie.disagreement, true);
});

test("mergeEntities reproduces the live Chrome entities; naive token merge fragments ALL CAPS", () => {
  const r = mergeEntities(CURIE_RAW, CURIE_TEXT, { strategy: "first" });
  assert.deepEqual(r.allSpans.map((s) => `${s.type}:${s.text}`), ["PER:Marie Curie", "LOC:Sorbonne", "LOC:Paris", "LOC:France"]);
  assert.ok(r.allSpans[0].score > 0.99);
  assert.equal(r.allSpans[0].unitCount, 2);
  assert.equal(r.allSpans[0].pieceCount, 4);
  assert.equal(r.disagreements, 1);
  assert.equal(r.unaligned, 0);
  assert.deepEqual(r.counts, { PER: 1, ORG: 0, LOC: 3, MISC: 0 });

  const m = mergeEntities(MERKEL_RAW, MERKEL_TEXT, { strategy: "first" });
  assert.deepEqual(m.allSpans.map((s) => `${s.type}:${s.text}`), [
    "PER:Angela Merkel", "PER:Emmanuel Macron", "LOC:Élysée Palace", "ORG:Volkswagen", "MISC:Bundesliga",
  ]);
  // threshold + type filters
  assert.deepEqual(mergeEntities(MERKEL_RAW, MERKEL_TEXT, { minScore: 0.6 }).spans.map((s) => s.type), ["PER", "PER", "LOC", "MISC"]);
  assert.deepEqual(mergeEntities(MERKEL_RAW, MERKEL_TEXT, { types: ["ORG"] }).spans.map((s) => s.text), ["Volkswagen"]);

  assert.equal(mergeEntities(LOWER_RAW, LOWER_TEXT).allSpans.length, 0);
  const naive = naiveTokenSpans(alignTokensToText(UPPER_RAW, UPPER_TEXT).tokens, UPPER_TEXT);
  assert.ok(naive.length >= 8, `naive ALL-CAPS fragments: ${naive.length}`);
  assert.deepEqual(naive.slice(0, 3).map((s) => s.text), ["MA", "RI", "E"]);
  const word = mergeEntities(UPPER_RAW, UPPER_TEXT, { strategy: "first" });
  assert.deepEqual(word.allSpans.map((s) => `${s.type}:${s.text}`), ["PER:MARIE", "ORG:CURIE", "LOC:SORBONNE", "LOC:PARIS"]);

  // regroupEntities gives the same answer from returned tokens without inference
  const re = regroupEntities(r.tokens, CURIE_TEXT, { strategy: "first" });
  assert.deepEqual(re.allSpans.map((s) => s.text), r.allSpans.map((s) => s.text));
});

test("bioMerge rules: B opens, I continues, orphan I opens, O and type change close", () => {
  const text = "Ann Lee met Bob at ACME Corp";
  const u = (s, e, label, score = 0.9) => ({ start: s, end: e, label, score, ...parseBioLabel(label) });
  const spans = bioMerge([
    u(0, 3, "B-PER"), u(4, 7, "I-PER"), u(8, 11, "O"), u(12, 15, "I-PER"), u(16, 18, "O"), u(19, 23, "B-ORG"), u(24, 28, "I-LOC"),
  ], text);
  assert.deepEqual(spans.map((s) => `${s.type}:${s.text}`), ["PER:Ann Lee", "PER:Bob", "ORG:ACME", "LOC:Corp"]);
  // zero-gap same-type B- pieces inside one orthographic word stay merged (live: COVID / - / 19 all B-MISC)
  const covidText = "a COVID-19 vaccine";
  const covid = bioMerge([u(2, 7, "B-MISC", 0.8), u(7, 8, "B-MISC", 0.6), u(8, 10, "B-MISC", 0.7), u(11, 18, "O")], covidText);
  assert.deepEqual(covid.map((s) => s.text), ["COVID-19"]);
  assert.equal(covid[0].unitCount, 3);
  // back-to-back B- of the same type split (CoNLL semantics)
  const two = bioMerge([u(0, 3, "B-PER"), u(4, 7, "B-PER")], text);
  assert.equal(two.length, 2);
  // filterSpans drops overlaps deterministically
  const f = filterSpans([{ start: 0, end: 5, score: 0.9, type: "PER" }, { start: 2, end: 4, score: 0.9, type: "ORG" }]);
  assert.equal(f.length, 1);
  assert.deepEqual(countByType(f), { PER: 1, ORG: 0, LOC: 0, MISC: 0 });
  assert.deepEqual(shiftOffsets([{ start: 1, end: 2 }, { start: null, end: null }], 10), [{ start: 11, end: 12 }, { start: null, end: null }]);
});

test("splitSentences + chunkText keep exact offsets and stay inside the 512-token window", () => {
  const story = STORY_PRESETS[0].text;
  const sents = splitSentences(story);
  assert.equal(sents.length, 5);
  for (const s of sents) assert.equal(story.slice(s.start, s.end), s.text);
  const chunks = chunkText(story, { maxChars: 150 });
  assert.ok(chunks.length >= 3);
  for (const c of chunks) {
    assert.equal(story.slice(c.start, c.start + c.text.length), c.text);
    assert.ok(c.text.length <= 150 || !c.text.includes(". "));
  }
  const long = "word ".repeat(1000).trim();
  const lc = chunkText(long, { maxChars: 1400 });
  assert.ok(lc.every((c) => c.text.length <= 1400));
  assert.equal(lc.map((c) => c.text).join(" "), long);
  assert.deepEqual(chunkText(""), []);
});

test("buildEntityIndex dedups across documents with casefold + punctuation trimming", () => {
  const docs = [
    { id: "a", spans: [{ type: "PER", text: "Lionel Messi", score: 0.99 }, { type: "LOC", text: "Qatar", score: 0.98 }] },
    { id: "b", spans: [{ type: "PER", text: "Lionel  Messi", score: 0.95 }, { type: "PER", text: "lionel messi.", score: 0.7 }, { type: "ORG", text: "Qatar", score: 0.6 }] },
  ];
  const idx = buildEntityIndex(docs);
  const messi = idx.find((e) => e.key === "PER::lionel messi");
  assert.equal(messi.mentions, 3);
  assert.equal(messi.docCount, 2);
  assert.deepEqual(messi.docs, ["a", "b"]);
  assert.equal(messi.maxScore, 0.99);
  assert.equal(idx[0].key, "PER::lionel messi");
  // same surface, different type → separate entries
  assert.equal(idx.filter((e) => e.text === "Qatar").length, 2);
  assert.equal(normalizeEntityKey("ORG", ' "NASA". '), "ORG::nasa");
});

test("case variants + analyzeCaseFragility score recall vs the cased run", () => {
  assert.equal(makeCaseVariant("Marie in Paris", "upper"), "MARIE IN PARIS");
  assert.equal(makeCaseVariant("Marie in Paris", "lower"), "marie in paris");
  assert.equal(makeCaseVariant("marie IN paris", "title"), "Marie In Paris");
  const runs = {
    original: mergeEntities(CURIE_RAW, CURIE_TEXT, { strategy: "first" }).allSpans,
    upper: mergeEntities(UPPER_RAW, UPPER_TEXT, { strategy: "first" }).allSpans,
    lower: mergeEntities(LOWER_RAW, LOWER_TEXT, { strategy: "first" }).allSpans,
  };
  const rows = analyzeCaseFragility(runs);
  const by = Object.fromEntries(rows.map((r) => [r.variant, r]));
  assert.equal(by.original.recall, 1);
  assert.equal(by.lower.count, 0);
  assert.equal(by.lower.recall, 0);
  assert.deepEqual(by.lower.missed, ["Marie Curie", "Sorbonne", "Paris", "France"]);
  assert.equal(by.upper.matched, 2); // SORBONNE + PARIS
  assert.ok(by.upper.recall > 0 && by.upper.recall < 1);
  assert.ok(by.upper.spurious.includes("MARIE"));
});

test("RFC 4180 parsing + parseBatchInput across CSV / TSV / JSON / TXT / Markdown", () => {
  assert.deepEqual(parseDelimited('a,b\r\n"x, y","he said ""hi""\nnext"\n'), [["a", "b"], ["x, y", 'he said "hi"\nnext']]);
  const csv = parseBatchInput("news.csv", 'headline,body\n"One","Tim Cook visited Paris."\nTwo,"NASA, ESA"\n');
  assert.deepEqual(csv.map((d) => [d.id, d.title, d.text]), [["news-1", "One", "Tim Cook visited Paris."], ["news-2", "Two", "NASA, ESA"]]);
  const tsv = parseBatchInput("x.tsv", "title\ttext\nA\tAngela Merkel\n");
  assert.equal(tsv[0].text, "Angela Merkel");
  const headerless = parseBatchInput("raw.csv", "1,This is a long sentence about Berlin and Munich in Germany.\n2,Another long sentence that mentions London.\n");
  assert.equal(headerless.length, 2);
  assert.match(headerless[0].text, /Berlin/);
  // 1-row headerless CSV (all cells < 40 chars) must keep its single row and not swallow it as a header
  const oneRow = parseBatchInput("one.csv", "name,Paris\n");
  assert.equal(oneRow.length, 1);
  assert.equal(oneRow[0].text, "Paris");
  assert.equal(oneRow[0].title, "one · row 1");
  // Large ragged CSV (12,000 rows, varying column counts) must not overflow the call stack
  const raggedLines = Array.from({ length: 12000 }, (_, i) =>
    i % 3 === 0 ? `a,b,Marie Curie ${i}` : i % 3 === 1 ? `x` : `k,l,m,n,Paris ${i}`
  ).join("\n");
  const raggedDocs = parseBatchInput("ragged.csv", raggedLines, { maxDocs: 200 });
  assert.equal(raggedDocs.length, 200);
  const json = parseBatchInput("d.json", JSON.stringify({ documents: [{ title: "T", content: "Lionel Messi" }, "Plain string doc", { other: 1 }] }));
  assert.deepEqual(json.map((d) => d.text), ["Lionel Messi", "Plain string doc"]);
  assert.throws(() => parseBatchInput("bad.json", "{oops"), /Invalid JSON in bad\.json/);
  const txt = parseBatchInput("a.txt", "First doc line one\nline two\n---\nSecond doc");
  assert.deepEqual(txt.map((d) => d.text), ["First doc line one line two", "Second doc"]);
  const para = parseBatchInput("b.txt", "Para one.\n\nPara two.");
  assert.equal(para.length, 2);
  const md = parseBatchInput("c.md", "# Space\nNASA launched **Webb** from [Kourou](https://x).\n# Sport\n- Messi won.");
  assert.deepEqual(md.map((d) => [d.title, d.text]), [["Space", "NASA launched Webb from Kourou."], ["Sport", "Messi won."]]);
  assert.equal(parseBatchInput("many.txt", Array.from({ length: 300 }, (_, i) => `Doc ${i}`).join("\n\n")).length, 200);
});

test("formula-safe CSV, entity/index CSV, CoNLL BIO and JSON exports align to the snapshot", () => {
  assert.equal(csvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(csvCell("+1"), "'+1");
  assert.equal(csvCell("-x"), "'-x");
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(csvCell("a,b"), '"a,b"');
  assert.equal(csvCell('say "hi"'), '"say ""hi"""');
  assert.equal(csvCell("line\nbreak"), '"line\nbreak"');
  assert.equal(csvCell(null), "");
  assert.equal(toCsv([{ a: 1, b: "=x" }], ["a", "b"]), "a,b\r\n1,'=x\r\n");

  const docs = [{
    id: "d1",
    title: "=Title",
    text: "Marie Curie lives in Paris. She met Pierre Curie.",
    spans: [
      { type: "PER", start: 0, end: 11, text: "Marie Curie", score: 0.99 },
      { type: "LOC", start: 21, end: 26, text: "Paris", score: 0.98 },
      { type: "PER", start: 36, end: 48, text: "Pierre Curie", score: 0.97 },
    ],
  }];
  const csv = toEntityCsv(docs);
  assert.match(csv, /^doc_id,doc_title,type,entity,start,end,score\r\n/);
  assert.match(csv, /d1,'=Title,PER,Marie Curie,0,11,0\.9900/);
  assert.equal(csv.trim().split("\r\n").length, 4);
  const idxCsv = toIndexCsv(buildEntityIndex(docs));
  assert.match(idxCsv, /PER,Marie Curie,1,1,d1/);
  const conll = toConllBio(docs);
  const lines = conll.split("\n");
  assert.equal(lines[0], "-DOCSTART-\tO");
  assert.ok(lines.includes("Marie\tB-PER"));
  assert.ok(lines.includes("Curie\tI-PER"));
  assert.ok(lines.includes("Paris\tB-LOC"));
  assert.ok(lines.includes("Pierre\tB-PER"));
  assert.ok(lines.includes("She\tO"));
  // blank line between the two sentences
  const parisIdx = lines.indexOf(".\tO");
  assert.equal(lines[parisIdx + 1], "");
  assert.deepEqual(wordTokenize("Don't stop, Élysée!").map((t) => t.text), ["Don't", "stop", ",", "Élysée", "!"]);
  const json = JSON.parse(formatExportJson({ docs }));
  assert.equal(json.upstreamModel, "dslim/distilbert-NER");
  assert.equal(json.model, undefined);
  assert.equal(json.onnx, "onnx-community/distilbert-NER-ONNX");
  assert.equal(json.license, "Apache-2.0");
  assert.equal(json.docs[0].spans.length, 3);
});

test("buildCooccurrence links entities sharing a sentence; layouts are deterministic and in-frame", () => {
  const text = "Neil Armstrong and Buzz Aldrin flew for NASA. Armstrong later taught in Cincinnati. Aldrin met NASA staff.";
  const span = (t, s, type) => ({ type, text: s, start: text.indexOf(s, t), end: text.indexOf(s, t) + s.length, score: 0.95 });
  const spans = [
    span(0, "Neil Armstrong", "PER"), span(0, "Buzz Aldrin", "PER"), span(0, "NASA", "ORG"),
    span(46, "Armstrong", "PER"), span(46, "Cincinnati", "LOC"), span(84, "Aldrin", "PER"), span(84, "NASA", "ORG"),
  ];
  const g = buildCooccurrence(text, spans);
  assert.equal(g.sentences.length, 3);
  const nasa = g.nodes.find((n) => n.id === "ORG::nasa");
  assert.equal(nasa.mentions, 2);
  assert.deepEqual(nasa.sentences, [0, 2]);
  assert.equal(g.edges.length, 5);
  assert.ok(g.edges.every((e) => e.weight >= 1));
  const nb = neighborsOf(g, "ORG::nasa").map((x) => x.id);
  assert.ok(nb.includes("PER::buzz aldrin") && nb.includes("PER::aldrin"));
  assert.equal(buildCooccurrence(text, spans, { types: ["PER"] }).nodes.every((n) => n.type === "PER"), true);
  const p1 = layoutGraph(g, { mode: "force", seed: 3 });
  const p2 = layoutGraph(g, { mode: "force", seed: 3 });
  assert.deepEqual([...p1.entries()], [...p2.entries()]);
  for (const p of p1.values()) assert.ok(p.x >= 0.1 - 1e-9 && p.x <= 0.9 + 1e-9 && p.y >= 0.1 - 1e-9 && p.y <= 0.9 + 1e-9);
  const circle = layoutGraph(g, { mode: "circle" });
  assert.equal(circle.size, g.nodes.length);
  const [firstId, firstPos] = [...circle.entries()][0];
  assert.equal(hitTestNode(circle, firstPos.x + 0.01, firstPos.y, 0.05), firstId);
  assert.equal(hitTestNode(circle, -5, -5, 0.05), null);
  const rnd = seededRandom(42);
  const a = [rnd(), rnd()];
  assert.ok(a.every((x) => x >= 0 && x < 1));
  assert.equal(layoutGraph({ nodes: [], edges: [] }).size, 0);

  // 19-node Apollo-style graph on narrow 294x300 mobile canvas: 0 label rect overlaps, prioritized hubs/selected
  const apollo19 = Array.from({ length: 19 }, (_, i) => ({
    id: `N::e${i}`,
    type: ENTITY_TYPES[i % 4],
    text: i === 0 ? "Neil Armstrong" : i === 1 ? "Manned Spacecraft Center" : `Entity ${i} Long Name`,
    mentions: i < 3 ? 3 : 1,
    degree: 19 - i,
  }));
  const apolloGraph = { nodes: apollo19, edges: [] };
  const apolloPos = layoutGraph(apolloGraph, { mode: "force", seed: 7 });
  const placed = placeGraphLabels(apollo19, apolloPos, 294, 300, (s) => s.length * 6.5, {
    selectedId: "N::e10",
    focusedId: "N::e11",
    neighborIds: new Set(["N::e12"]),
  });
  assert.ok(placed.length >= 4);
  assert.ok(placed.some((p) => p.id === "N::e10"), "selected node keeps its label");
  assert.ok(placed.some((p) => p.id === "N::e11"), "focused node keeps its label");
  assert.ok(placed.every((p) => p.label.length <= 14), "narrow canvas truncates long labels");
  for (let i = 0; i < placed.length; i++) {
    for (let j = i + 1; j < placed.length; j++) {
      const A = placed[i], B = placed[j];
      const overlap = A.x < B.x + B.w && A.x + A.w > B.x && A.y < B.y + B.h && A.y + A.h > B.y;
      assert.equal(overlap, false, `Label overlap between ${A.id} and ${B.id} at 294x300`);
    }
  }
});

test("redactEntities: selective classes, tag / block / consistent pseudonyms with offsets", () => {
  const text = "Tim Cook of Apple met Tim Cook fans in Cupertino.";
  const spans = [
    { type: "PER", start: 0, end: 8, text: "Tim Cook", score: 0.99 },
    { type: "ORG", start: 12, end: 17, text: "Apple", score: 0.9 },
    { type: "PER", start: 22, end: 30, text: "Tim Cook", score: 0.97 },
    { type: "LOC", start: 39, end: 48, text: "Cupertino", score: 0.95 },
  ];
  const tag = redactEntities(text, spans, { types: ["PER"], mode: "tag" });
  assert.equal(tag.redactedText, "[PER] of Apple met [PER] fans in Cupertino.");
  assert.equal(tag.count, 2);
  assert.equal(tag.keptCount, 2);
  for (const r of tag.replacements) assert.equal(tag.redactedText.slice(r.redactedStart, r.redactedEnd), r.replacement);
  const ps = redactEntities(text, spans, { types: new Set(["PER", "ORG", "LOC"]), mode: "pseudonym" });
  assert.equal(ps.redactedText, "[PER_1] of [ORG_1] met [PER_1] fans in [LOC_1].");
  const block = redactEntities(text, spans, { types: ["LOC"], mode: "block" });
  assert.equal(block.redactedText, "Tim Cook of Apple met Tim Cook fans in █████████.");
  assert.equal(redactEntities(text, spans, { types: [] }).redactedText, text);
});

test("Stage 2 job builder uses entity-conditioned templates and assembles per-entity rows", () => {
  assert.equal(sanitizeEntityForTemplate("Evil {} Corp"), "Evil Corp");
  assert.equal(roleTemplate("Marie Curie"), "In this sentence, Marie Curie is {}.");
  assert.equal(sentimentTemplate("FIFA"), "The sentence is {} about FIFA.");
  assert.equal(TOPIC_TEMPLATE, "This sentence is about {}.");
  for (const t of ENTITY_TYPES) assert.ok(ROLE_LABELS[t].length >= 4);
  const text = MULTI_MODEL_PRESETS[0].text;
  const spans = [
    { type: "PER", start: 0, end: 11, text: "Marie Curie", score: 0.99 },
    { type: "MISC", start: 16, end: 27, text: "Nobel Prize", score: 0.9 },
    { type: "PER", start: text.indexOf("Albert"), end: text.indexOf("Albert") + 15, text: "Albert Einstein", score: 0.99 },
  ];
  const { jobs, entities, sentences } = buildStage2Jobs(text, spans);
  assert.equal(entities.length, 3);
  assert.equal(jobs.filter((j) => j.kind === "role").length, 3);
  assert.equal(jobs.filter((j) => j.kind === "sentiment").length, 3);
  assert.equal(jobs.filter((j) => j.kind === "topic").length, 2); // sentences 0 and 2
  for (const j of jobs) assert.ok(j.template.includes("{}"));
  assert.deepEqual(jobs[0].labels, ROLE_LABELS.PER);
  assert.equal(jobs[0].text, sentences[0].text);
  const roleOnly = buildStage2Jobs(text, spans, { sentiment: false, topic: false });
  assert.equal(roleOnly.jobs.length, 3);
  const results = jobs.map((j) => ({ ...j, labels: [...j.labels], scores: j.labels.map((_, i) => (i === 0 ? 0.7 : 0.3 / (j.labels.length - 1))) }));
  const assembled = assembleStage2(entities, sentences, results);
  assert.equal(assembled.rows.length, 3);
  assert.equal(assembled.rows[0].role.label, "a scientist");
  assert.equal(assembled.rows[0].sentiment.label, "positive");
  assert.equal(assembled.rows[0].topic.label, "science");
  assert.equal(assembled.rows[2].sentenceIndex, 2);
  assert.equal(assembled.topics.length, 2);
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

test("NerEngine: coalesced load, strict FIFO extract, batch progress, load-error teardown, isDisposed dispose", async () => {
  const made = [];
  const engine = new NerEngine({ workerFactory: (url) => {
    const w = new FakeWorker(url);
    made.push(w);
    return w;
  } });
  await assert.rejects(engine.extract("x"), /not initialised/);
  const p1 = engine.load();
  const p2 = engine.load();
  assert.equal(made.length, 1);
  assert.match(made[0].url, /distilbert-ner\/worker\.js$/);
  assert.deepEqual(made[0].sent, [{ type: "load" }]);
  made[0].emit({ type: "ready", device: "wasm", dtype: "q8", sizeMB: 65.77, numLabels: 9, id2label: ID2LABEL });
  const [i1, i2] = await Promise.all([p1, p2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.numLabels, 9);

  const e1 = engine.extract("A", { withProbs: true });
  const e2 = engine.extract("B", { withProbs: false, strategy: "first" });
  assert.equal(made[0].sent.length, 2, "only one request in flight");
  assert.deepEqual(made[0].sent[1], { type: "extract", text: "A", withProbs: true, strategy: "average", id: 1 });
  made[0].emit({ type: "result", id: 99 }); // unknown id ignored
  made[0].emit({ type: "result", id: 1, text: "A" });
  assert.equal((await e1).text, "A");
  assert.deepEqual(made[0].sent[2], { type: "extract", text: "B", withProbs: false, strategy: "first", id: 2 });
  made[0].emit({ type: "error", id: 2, message: "boom" });
  await assert.rejects(e2, /boom/);

  const progress = [];
  const b = engine.extractBatch([{ id: "x", text: "T" }, { text: "U" }], { onProgress: (d, t) => progress.push(`${d}/${t}`) });
  const sent = made[0].sent.at(-1);
  assert.equal(sent.type, "extractBatch");
  assert.deepEqual(sent.docs.map((d) => d.id), ["x", "doc-2"]);
  made[0].emit({ type: "batchProgress", id: sent.id, done: 1, total: 2 });
  made[0].emit({ type: "batchResult", id: sent.id, results: [] });
  await b;
  assert.deepEqual(progress, ["1/2"]);

  // dispose rejects queued + in-flight with isDisposed and terminates
  const q1 = engine.extract("C");
  const q2 = engine.extract("D");
  engine.dispose("bye");
  for (const q of [q1, q2]) {
    await assert.rejects(q, (err) => err.isDisposed === true && /bye/.test(err.message));
  }
  assert.equal(made[0].terminated, true);
  assert.deepEqual(made[0].sent.at(-1), { type: "dispose" });
  // late message from the terminated worker is ignored
  made[0].emit({ type: "ready" });
  assert.equal(engine.ready, false);

  // load-phase error tears down so Retry spawns a fresh worker
  const lp = engine.load();
  assert.equal(made.length, 2);
  made[1].emit({ type: "error", message: "fetch failed" });
  await assert.rejects(lp, /fetch failed/);
  assert.equal(made[1].terminated, true);
  const retry = engine.load();
  assert.equal(made.length, 3);
  made[2].emit({ type: "ready", device: "wasm" });
  await retry;
  // crash (error event) tears down + rejects in-flight
  const crashJob = engine.extract("E");
  made[2].dispatchEvent(Object.assign(new Event("error"), { message: "worker crashed" }));
  await assert.rejects(crashJob, /worker crashed/);
  assert.equal(engine.worker, null);
  assert.equal(makeDisposedError().isDisposed, true);
});

test("NliStageClient: literal stage-2 worker URL, template validation, FIFO classify + dispose", async () => {
  const made = [];
  const nli = new NliStageClient({ workerFactory: (url) => {
    const w = new FakeWorker(url);
    made.push(w);
    return w;
  } });
  const lp = nli.load();
  assert.match(made[0].url, /distilbert-ner\/nli-worker\.js$/);
  made[0].emit({ type: "ready", device: "wasm", id2label: { 0: "contradiction", 1: "entailment", 2: "neutral" } });
  const info = await lp;
  assert.equal(info.sizeMB, 87.25);
  await assert.rejects(nli.classify("t", []), /at least one/);
  await assert.rejects(nli.classify("t", ["a"], { template: "no slot" }), /must contain/);
  const c1 = nli.classify("Marie Curie won.", ["a scientist", " "], { template: "In this sentence, Marie Curie is {}." });
  const c2 = nli.classify("Second", ["x"]);
  assert.equal(made[0].sent.length, 2);
  assert.deepEqual(made[0].sent[1], { type: "classify", text: "Marie Curie won.", labels: ["a scientist"], template: "In this sentence, Marie Curie is {}.", multiLabel: false, id: 1 });
  made[0].emit({ type: "result", id: 1, labels: ["a scientist"], scores: [1] });
  assert.deepEqual((await c1).labels, ["a scientist"]);
  nli.dispose();
  await assert.rejects(c2, (e) => e.isDisposed === true);
});

// ── Static contracts across all 5 routes ──────────────────────────────────────

test("all 5 routes, workers, controller and manifests satisfy static invariants", () => {
  const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]));
  const files = walk(MODEL_DIR);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false, "no acceptance.json");
  assert.deepEqual(files.filter((f) => /\.(png|jpe?g|webp|gif|wav|mp3|ogg|webm|mp4)$/i.test(f)), []);

  for (const f of files) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    // Stage 9 currency trap: never punctuation right after the versioned package marker.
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

  // Verify exact STAGE_PATTERNS extraction across the family (zero phantom stages)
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
    "Xenova/nli-deberta-v3-xsmall",
    "onnx-community/distilbert-NER-ONNX",
  ]);

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /@huggingface\/transformers@/, "worker.js must use the shared pin");
  assert.match(workerSrc, /pipeline\("token-classification", "onnx-community\/distilbert-NER-ONNX", \{\s*device: "wasm",\s*dtype: "q8"/);
  assert.match(workerSrc, /ignore_labels: \[\]/);
  for (const re of [/let opQueue = Promise\.resolve\(\)/, /let loadEpoch = 0/, /let disposeEpoch = 0/, /cancelledByEpoch/, /dispose\?\.\(\)/, /loadingPromise/]) {
    assert.match(workerSrc, re);
  }
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;\s*await enqueueOp\(\(\) => extract\(data, reqDisposeEpoch\)\)/);
  assert.match(workerSrc, /await ensureLoaded\([\s\S]*?const myLoadEpoch = loadEpoch;/);
  assert.match(workerSrc, /disposeEpoch \+= 1;\s*loadEpoch \+= 1;\s*await enqueueOp/);

  const nliSrc = fs.readFileSync(path.join(MODEL_DIR, "nli-worker.js"), "utf8");
  assert.match(nliSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(nliSrc, /pipeline\("zero-shot-classification", "Xenova\/nli-deberta-v3-xsmall", \{\s*device: "wasm",\s*dtype: "q8"/);
  assert.match(nliSrc, /hypothesis_template: template/);
  assert.match(nliSrc, /const reqDisposeEpoch = disposeEpoch;\s*await enqueueOp\(\(\) => classify\(data, reqDisposeEpoch\)\)/);

  const controller = fs.readFileSync(path.join(MODEL_DIR, "ner.js"), "utf8");
  assert.match(controller, /new URL\("\.\/worker\.js", import\.meta\.url\)/);
  assert.match(controller, /new URL\("\.\/nli-worker\.js", import\.meta\.url\)/);
  assert.match(controller, /err\.isDisposed = true/);

  const css = fs.readFileSync(path.join(MODEL_DIR, "ner.css"), "utf8");
  assert.match(css, /\.dn-upload input\[type="file"\][\s\S]*?inset: 0/);
  assert.match(css, /\.dn-upload:focus-within,\s*\.dn-upload:has\(input:focus-visible\)/);

  const routes = ["", "basics/", "practical/", "wild/", "multi-model/"];
  const lineCache = new Map();
  for (const r of routes) {
    const rel = `models/distilbert-ner/${r}index.html`;
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, new RegExp(`<link rel="canonical" href="https://webai\\.show/models/distilbert-ner/${r}" />`));
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /<nav class="ladder-nav"/);
    assert.match(html, /<main id="content"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /ner\.css/);
    assert.match(html, /Apache-2\.0/);
    assert.match(html, /dslim\/distilbert-NER/);
    assert.match(html, /q8/);
    assert.match(html, /min-block-size: 44px/);
    assert.match(html, /min-inline-size: 44px/);
    assert.match(html, /input\[type="file"\][\s\S]*?inset: 0/);
    assert.match(html, /:focus-within[\s\S]*?:has\(input:focus-visible\)/);
    assert.match(html, /type="file"/);
    assert.match(html, /role="status"/);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /err\?\.isDisposed/);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /label: "/, `${rel} passes an explicit loader label`);
    assert.match(html, /modelId: "onnx-community\/distilbert-NER-ONNX"/);
    assert.match(html, /Seq/);
    assert.equal((html.match(/aria-current="page"/g) || []).length, 2, `${rel} crumbs + ladder current`);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/);

    const panels = [...html.matchAll(/<details class="show-code" data-src="([^"]+)" data-lines="(\d+)-(\d+)">\s*<summary>([\s\S]*?)<\/summary>/g)];
    assert.ok(panels.length >= 1, `${rel} has show-code panels`);
    assert.equal(panels.length, (html.match(/<details class="show-code"/g) || []).length);
    const summaries = panels.map((p) => p[4].trim());
    for (const s of summaries) assert.match(s, /^Show the code — [\w.-]+: \w+\(\)/);
    assert.equal(new Set(summaries).size, summaries.length, `${rel} distinct summaries`);
    for (const [, src, a, b, summary] of panels) {
      const file = path.resolve(path.dirname(path.join(ROOT, rel)), src);
      if (!lineCache.has(file)) lineCache.set(file, fs.readFileSync(file, "utf8").split("\n"));
      const lines = lineCache.get(file);
      const fn = /: (\w+)\(\)/.exec(summary)[1];
      assert.match(lines[Number(a) - 1], new RegExp(`^(?:export\\s+)?(?:async\\s+)?function\\s+${fn}\\(`), `${rel} ${src}:${a} starts ${fn}()`);
      assert.equal(lines[Number(b) - 1], "}", `${rel} ${src}:${b} closes ${fn}()`);
    }
  }

  // Concurrency hygiene per route
  const page = (r) => fs.readFileSync(path.join(MODEL_DIR, r, "index.html"), "utf8");
  for (const r of ["", "basics", "practical", "wild"]) {
    const html = page(r);
    assert.match(html, /let runSeq = 0;/);
    assert.match(html, /let uploadSeq = 0;/);
    assert.match(html, /let busy = false;/);
    assert.match(html, /b\.disabled = (?:busy|locked);|for \(const b of presetsEl\.querySelectorAll\("button"\)\) b\.disabled = (?:busy|locked);|dropZone\.classList\.toggle\("is-disabled", (?:busy|locked)\)/);
  }
  assert.match(page("practical"), /let renderSeq = 0;[\s\S]*await yieldToMain\(\);\s*if \(mySeq !== renderSeq\) return;/);
  assert.match(page("practical"), /function setDocs\([\s\S]*?renderSeq \+= 1;/);
  assert.match(page("practical"), /await renderResults\(\);\s*if \(seq !== runSeq\) return;/);
  assert.match(page("practical"), /const snapshotDocs = docs\.map/);
  assert.match(page("practical"), /exportSnapshot = \{ threshold: minScore/);
  assert.match(page("practical"), /addEventListener\("drop"/);
  assert.match(page(""), /regroupEntities\(lastResult\.tokens/);
  assert.match(page("basics"), /analyzeCaseFragility\(spanRuns\)/);
  assert.match(page("wild"), /role="application"/);
  assert.match(page("wild"), /addEventListener\("keydown"/);
  assert.match(page("wild"), /focusedIdx <= 0 \? vis\.length - 1 : focusedIdx - 1/);
  assert.match(page("wild"), /new ResizeObserver/);

  const multi = page("multi-model");
  assert.equal((multi.match(/createModelLoader\(/g) || []).length, 2);
  assert.match(multi, /label: "Stage 1 · DistilBERT-NER"/);
  assert.match(multi, /label: "Stage 2 · DeBERTa-v3-xsmall NLI"/);
  assert.match(multi, /modelId: "Xenova\/nli-deberta-v3-xsmall"/);
  // Model pack mount sits above the stage cards; status lines live OUTSIDE the cards.
  const packIdx = multi.indexOf("<div data-model-pack></div>");
  const cardsIdx = multi.indexOf('<div class="dn-stage-cards">');
  assert.ok(packIdx > 0 && packIdx < cardsIdx);
  const cardsBlock = multi.slice(cardsIdx, multi.indexOf('<p class="status" id="stage1Status"'));
  assert.doesNotMatch(cardsBlock, /class="status"/);
  assert.match(multi, /let s1Seq = 0;/);
  assert.match(multi, /let s2Seq = 0;/);
  assert.match(multi, /let uploadSeq = 0;/);
  assert.match(multi, /function clearStage1\(\)\s*\{\s*s1Seq \+= 1;\s*s1Busy = false;/);
  assert.match(multi, /function clearStage2\([\s\S]*?s2Seq \+= 1;\s*s2Busy = false;/);
  assert.match(multi, /if \(!tasks\.size\)/);
  assert.match(multi, /snapshot\.nanCount \+ nanCount/);
  assert.match(multi, /if \(s1Busy \|\| s2Busy \|\| \(s1Snap && s1Snap\.sourceText !== mmText\.value\)\) \{\s*clearStage1\(\);\s*clearStage2\(/);
  assert.match(multi, /s2Snap\.complete && s2Snap\.sourceText === s1Snap\.sourceText/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  assert.equal(conf.identity.hfId, "dslim/distilbert-NER");
  assert.equal(conf.identity.task, "token-classification");
  assert.equal(conf.identity.backend, "wasm");
  const q = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(q), []);
  assert.ok(q.guidanceConsulted.length >= 3);
  for (const fg of q.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind));
    assert.ok(["low", "medium", "high"].includes(fg.priority));
  }
});
