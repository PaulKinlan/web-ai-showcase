import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeIpaFeatures,
  ARTICULATORY_GROUPS,
  ARTICULATORY_ORDER,
  BASICS_PRESETS,
  compareIpaTranscripts,
  CROSS_ACCENT_PRESETS,
  EOS_ID,
  escapeCsvCell,
  escapeXml,
  extractRhymeTail,
  formatG2pPrompt,
  formatLexiconCsv,
  formatLexiconJson,
  formatLexiconTxt,
  formatMultiModelCsv,
  formatSsmlDocument,
  formatSsmlPhonemeTag,
  G2P_LANGUAGES,
  getLanguageMeta,
  idsToText,
  inspectUtf8Bytes,
  KITTEN_MODEL_ID,
  KITTEN_VOICES,
  LANG_ALIASES,
  LEGACY_OVERVIEW_LANGUAGES,
  MODEL_ID,
  MULTI_MODEL_PRESETS,
  parseBatchEntries,
  phonemeEditDistance,
  PRACTICAL_PRESETS,
  rankRhymeCandidates,
  resolveLangCode,
  scorePhoneticSimilarity,
  textToIds,
  tokenizeIpa,
  WILD_FALSE_FRIENDS,
  WILD_OUGH_WORDS,
  WILD_RHYME_PRESETS,
  WILD_STRESS_GROUPS,
} from "../models/grapheme-to-phoneme/g2p-core.mjs";

import {
  articulatoryStyleCSS,
  G2P_CSS,
  G2pEngine,
  KittenTtsStageClient,
  LANGUAGES,
} from "../models/grapheme-to-phoneme/g2p.js";

const ROOT = path.resolve(import.meta.dirname, "..");

test("language catalog, ISO/BCP-47 alias resolution, and design-system-only articulatory tokens", () => {
  assert.equal(MODEL_ID, "Santyyy/g2p_multilingual_byT5_tiny_16_layers_100-onnx");
  assert.equal(KITTEN_MODEL_ID, "KittenML/kitten-tts-nano-0.8-int8");
  assert.equal(KITTEN_VOICES.length, 8);
  assert.equal(LEGACY_OVERVIEW_LANGUAGES.length, 18);
  assert.deepEqual(LANGUAGES, LEGACY_OVERVIEW_LANGUAGES);
  assert.ok(G2P_LANGUAGES.length >= 24);

  // CharsiuG2P prefix codes & ISO 639-3 / BCP-47 alias mapping
  assert.equal(resolveLangCode("eng-us"), "eng-us");
  assert.equal(resolveLangCode("eng-uk"), "eng-uk");
  assert.equal(resolveLangCode("deu"), "ger");
  assert.equal(resolveLangCode("ell"), "gre");
  assert.equal(resolveLangCode("nld"), "dut");
  assert.equal(resolveLangCode("cmn"), "zho-s");
  assert.equal(resolveLangCode("pt-BR"), "por-bz");
  assert.equal(resolveLangCode("en-GB"), "eng-uk");
  assert.equal(resolveLangCode("<fra>"), "fra");
  assert.equal(resolveLangCode("unknown-xx", "spa"), "spa");
  assert.ok(Object.keys(LANG_ALIASES).length >= 20);

  const gerMeta = getLanguageMeta("deu");
  assert.equal(gerMeta.code, "ger");
  assert.equal(gerMeta.iso639_3, "deu");
  assert.equal(gerMeta.bcp47, "de");

  assert.equal(formatG2pPrompt("eng-us", "hello"), "<eng-us>: hello");
  assert.equal(formatG2pPrompt("<ger>", "Straße"), "<ger>: Straße");

  for (const id of ARTICULATORY_ORDER) {
    const grp = ARTICULATORY_GROUPS[id];
    assert.ok(grp, `missing articulatory group ${id}`);
    assert.doesNotMatch(grp.color, /#[0-9a-fA-F]{3,8}\b/, `${id} uses zero raw hex`);
    assert.match(grp.color, /var\(--/, `${id} references design-system CSS token`);
  }
});

test("byT5 byte encoding, decoding, and multi-script UTF-8 inspector (1/2/3-byte scripts)", () => {
  // ASCII: "hello" -> 5 bytes (add_special_tokens=False per upstream CharsiuG2P); optional addEos supported
  const helloIds = textToIds("hello");
  assert.deepEqual(helloIds, [104 + 3, 101 + 3, 108 + 3, 108 + 3, 111 + 3]);
  assert.deepEqual(textToIds("hello", { addEos: true }), [107, 104, 111, 111, 114, EOS_ID]);
  assert.equal(idsToText([0, ...helloIds, EOS_ID, 2, 999]), "hello");

  // German ß = 0xC3 0x9F (195, 159) -> byT5 IDs [198, 162]
  const gerInfo = inspectUtf8Bytes("ger", "Straße");
  assert.equal(gerInfo.prompt, "<ger>: Straße");
  assert.equal(gerInfo.wordCharCount, 6);
  assert.equal(gerInfo.wordByteCount, 7);
  assert.equal(gerInfo.maxBytesPerChar, 2);
  const szGroup = gerInfo.graphemeGroups.find((g) => g.char === "ß");
  assert.ok(szGroup);
  assert.deepEqual(szGroup.bytes.map((b) => b.hex), ["C3", "9F"]);
  assert.deepEqual(szGroup.bytes.map((b) => b.byt5Id), [198, 162]);
  assert.equal(gerInfo.tokenCount, gerInfo.totalByteCount);
  assert.deepEqual(gerInfo.rawIds, textToIds("<ger>: Straße"));

  // Japanese Hiragana: 5 chars -> 15 bytes (3 bytes/kana)
  const jpnInfo = inspectUtf8Bytes("jpn", "ありがとう");
  assert.equal(jpnInfo.wordCharCount, 5);
  assert.equal(jpnInfo.wordByteCount, 15);
  assert.equal(jpnInfo.maxBytesPerChar, 3);
  assert.deepEqual(jpnInfo.rawIds, textToIds("<jpn>: ありがとう"));

  // Cyrillic: 7 chars -> 14 bytes (2 bytes/char)
  const rusInfo = inspectUtf8Bytes("rus", "спасибо");
  assert.equal(rusInfo.wordCharCount, 7);
  assert.equal(rusInfo.wordByteCount, 14);
  assert.equal(rusInfo.maxBytesPerChar, 2);

  // Devanagari & Arabic round-trip cleanly
  assert.equal(idsToText(textToIds("नमस्ते")), "नमस्ते");
  assert.equal(idsToText(textToIds("مرحبا")), "مرحبا");
});

test("IPA phoneme tokenizer & articulatory feature analyzer handle stress, nasalization, affricates, length, and diphthongs", () => {
  // English "hello" -> ˈhɛɫoʊ (2 syllables: ɛ + diphthong oʊ)
  const en = analyzeIpaFeatures("ˈhɛɫoʊ");
  assert.equal(en.hasPrimaryStress, true);
  assert.equal(en.hasSecondaryStress, false);
  assert.equal(en.syllableEstimate, 2);
  assert.equal(en.phonemeCount, 5);
  assert.equal(en.vowelCount, 3); // ɛ, o, ʊ
  assert.equal(en.consonantCount, 2); // h, ɫ

  // French "bonjour" -> bɔ̃ʒuʁ (nasalized vowel ɔ̃)
  const fr = analyzeIpaFeatures("bɔ̃ʒuʁ");
  assert.equal(fr.hasNasalization, true);
  assert.equal(fr.syllableEstimate, 2);
  assert.equal(fr.segments[1].symbol, "ɔ̃");
  assert.equal(fr.segments[1].category, "vowel");
  assert.equal(fr.segments[1].features.nasalized, true);

  // German "Straße" -> ˈʃtʁaːsə (length mark ː)
  const de = analyzeIpaFeatures("ˈʃtʁaːsə");
  assert.equal(de.hasLength, true);
  assert.equal(de.hasPrimaryStress, true);
  assert.equal(de.syllableEstimate, 2);

  // Russian palatalized sʲ + Thai aspirated pʰ
  const ruSegs = tokenizeIpa("spɐsʲibə");
  const palS = ruSegs.find((s) => s.symbol === "sʲ");
  assert.ok(palS, "keeps palatalization modifier attached to host consonant");
  assert.equal(palS.features.palatalized, true);
  assert.equal(palS.category, "fricative");

  // Affricate tʃ kept as one plosive/affricate segment
  const chSegs = tokenizeIpa("ˈtʃɜɹtʃ");
  assert.equal(chSegs.filter((s) => s.symbol === "tʃ").length, 2);
  assert.equal(chSegs[1].category, "plosive");
});

test("rhyme-tail extraction, phonetic Levenshtein distance, rhyme ranker, and G2P vs eSpeak comparison", () => {
  assert.equal(extractRhymeTail("ˈkɔf"), "ɔf");
  assert.equal(extractRhymeTail("ˈtʌf"), "ʌf");
  assert.equal(extractRhymeTail("ˈdoʊ"), "oʊ");
  assert.equal(extractRhymeTail("ˈθɹu"), "u");

  // Exact rhyme vs distinct -ough decoys
  const coughVsOff = scorePhoneticSimilarity("ˈkɔf", "ˈɔf");
  const coughVsTough = scorePhoneticSimilarity("ˈkɔf", "ˈtʌf");
  const coughVsDough = scorePhoneticSimilarity("ˈkɔf", "ˈdoʊ");
  assert.equal(coughVsOff.isExactRhyme, true);
  assert.equal(coughVsOff.rhymeVerdict, "exact");
  assert.ok(coughVsOff.tailSimilarity > coughVsTough.tailSimilarity);
  assert.ok(coughVsOff.tailSimilarity > coughVsDough.tailSimilarity);

  const ranked = rankRhymeCandidates("cough", "ˈkɔf", [
    { word: "dough", ipa: "ˈdoʊ" },
    { word: "scoff", ipa: "ˈskɔf" },
    { word: "tough", ipa: "ˈtʌf" },
    { word: "off", ipa: "ˈɔf" },
  ]);
  assert.ok(["off", "scoff"].includes(ranked[0].word));
  assert.ok(["off", "scoff"].includes(ranked[1].word));
  assert.equal(ranked.at(-1).word, "dough");

  // Allophonic dark-L ɫ vs clear l has low edit distance (0.5)
  assert.equal(phonemeEditDistance("ˈhɛɫoʊ", "hɛloʊ"), 0.5);

  const cmp = compareIpaTranscripts("ˈhɛɫoʊ", "həloʊː");
  assert.ok(cmp.similarityPct > 50);
  assert.ok(cmp.notes.some((n) => n.includes("dark-L")));
  assert.ok(cmp.notes.some((n) => n.includes("vowel length")));
});

test("batch parsers (.txt, .csv, .json), W3C SSML 1.1 builder, and formula-safe CSV exporters", () => {
  // Preset sanity
  assert.ok(BASICS_PRESETS.length >= 6);
  assert.ok(CROSS_ACCENT_PRESETS.length >= 5);
  assert.ok(PRACTICAL_PRESETS.length >= 4);
  assert.equal(WILD_OUGH_WORDS.length, 9);
  assert.ok(WILD_RHYME_PRESETS.length >= 3);
  assert.ok(WILD_FALSE_FRIENDS.length >= 4);
  assert.ok(WILD_STRESS_GROUPS.length >= 3);
  assert.ok(MULTI_MODEL_PRESETS.length >= 5);

  // TXT with <lang>: word, tab, comma, and comments
  const txtParsed = parseBatchEntries(
    "# comment\ncolonel\n<fra>: bonjour\nStraße\tdeu\tGerman street\ngracias, es",
    { defaultLang: "eng-us" },
  );
  assert.equal(txtParsed.format, "txt");
  assert.equal(txtParsed.entries.length, 4);
  assert.equal(txtParsed.entries[0].code, "eng-us");
  assert.equal(txtParsed.entries[1].code, "fra");
  assert.equal(txtParsed.entries[2].code, "ger");
  assert.equal(txtParsed.entries[2].note, "German street");
  assert.equal(txtParsed.entries[3].code, "spa");

  // CSV with quoted fields + ISO-639-3 aliases
  const csvParsed = parseBatchEntries(
    'word,lang,note\n"ευχαριστώ",ell,"Greek, thank you"\n"ありがとう",ja,"Japanese"',
    { filename: "glossary.csv" },
  );
  assert.equal(csvParsed.format, "csv");
  assert.equal(csvParsed.entries.length, 2);
  assert.equal(csvParsed.entries[0].code, "gre");
  assert.equal(csvParsed.entries[0].note, "Greek, thank you");
  assert.equal(csvParsed.entries[1].code, "jpn");

  // JSON array + truncation cap
  const jsonParsed = parseBatchEntries(
    JSON.stringify([
      { word: "pneumonia", language: "en-US" },
      { word: "你好", language: "cmn" },
      "extra1",
      "extra2",
    ]),
    { filename: "terms.json", maxEntries: 2 },
  );
  assert.equal(jsonParsed.format, "json");
  assert.equal(jsonParsed.entries.length, 2);
  assert.equal(jsonParsed.truncatedCount, 2);
  assert.equal(jsonParsed.entries[1].code, "zho-s");

  // Tab-delimited prototype-key safety (constructor / toString are NOT language aliases!)
  const protoParsed = parseBatchEntries("constructor\teng-us\ntoString\tfra", { defaultLang: "eng-us" });
  assert.equal(protoParsed.entries.length, 2);
  assert.equal(protoParsed.entries[0].word, "constructor");
  assert.equal(protoParsed.entries[0].code, "eng-us");
  assert.equal(protoParsed.entries[1].word, "toString");
  assert.equal(protoParsed.entries[1].code, "fra");

  // Formula-injection neutralization on every trigger prefix
  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell("+123"), "'+123");
  assert.equal(escapeCsvCell("-foo"), "'-foo");
  assert.equal(escapeCsvCell("@cmd"), "'@cmd");
  assert.equal(escapeCsvCell("\t=1+1"), "'\t=1+1");
  assert.equal(escapeCsvCell("  =1+1,x"), "\"'  =1+1,x\"");
  assert.equal(escapeCsvCell("\r=1+1"), "\"'\r=1+1\"");
  assert.equal(escapeCsvCell('a,"b"\nc'), '"a,""b""\nc"');

  // XML escaping + W3C SSML 1.1
  assert.equal(escapeXml('a&b<"c">\'d\''), "a&amp;b&lt;&quot;c&quot;&gt;&apos;d&apos;");
  assert.equal(
    formatSsmlPhonemeTag("colonel", "ˈkɜɹnəɫ"),
    '<phoneme alphabet="ipa" ph="ˈkɜɹnəɫ">colonel</phoneme>',
  );
  const ssml = formatSsmlDocument(
    [
      { word: "colonel", code: "eng-us", ipa: "ˈkɜɹnəɫ" },
      { word: "bonjour", code: "fra", ipa: "bɔ̃ʒuʁ" },
    ],
    { defaultLang: "eng-us", includeBreakMs: 200 },
  );
  assert.match(ssml, /<speak version="1\.1" xmlns="http:\/\/www\.w3\.org\/2001\/10\/synthesis" xml:lang="en-US">/);
  assert.match(ssml, /<phoneme alphabet="ipa" ph="ˈkɜɹnəɫ">colonel<\/phoneme> <break time="200ms"\/>/);
  assert.match(ssml, /<lang xml:lang="fr"><phoneme alphabet="ipa" ph="bɔ̃ʒuʁ">bonjour<\/phoneme><\/lang>/);

  const lexCsv = formatLexiconCsv([
    { id: "TERM-1", word: "=evil", code: "eng-us", ipa: "ˈivəɫ", syllables: 2, phonemes: 4, utf8Bytes: 5, ms: 40, note: "+note" },
  ]);
  assert.ok(lexCsv.includes("'=evil"));
  assert.ok(lexCsv.includes("'+note"));

  const tsv = formatLexiconTxt([{ word: "colonel", ipa: "ˈkɜɹnəɫ", code: "eng-us" }]);
  assert.equal(tsv, "colonel\tˈkɜɹnəɫ\teng-us\n");

  const mmCsv = formatMultiModelCsv([
    {
      preset: "@Preset",
      lang: "eng-us",
      charsiuIpa: "ˈhɛɫoʊ",
      charsiuUkIpa: "həˈləʊ",
      espeakIpa: "həloʊ",
      similarityPct: "85.0",
      voice: "Bella",
      speed: "1.00",
      durSec: "1.20",
      rtf: "0.31",
      stage1Ms: 110,
      stage2Ms: 370,
    },
  ]);
  assert.ok(mmCsv.includes("'@Preset,eng-us,"));
  assert.deepEqual(JSON.parse(formatLexiconJson({ ok: true })).ok, true);
});

test("G2pEngine and KittenTtsStageClient enforce coalesced load, FIFO serialization, error/messageerror + load-error teardown, unmatched id isolation, and immediate-reject dispose", async () => {
  class MockWorker {
    constructor(url) {
      this.url = String(url);
      this.listeners = new Map();
      this.posted = [];
      this.terminated = 0;
    }
    addEventListener(type, fn) {
      this.listeners.set(type, fn);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated++;
    }
    emit(type, evt) {
      this.listeners.get(type)?.(evt);
    }
  }

  // --- 1) G2pEngine lifecycle ---
  const g2pWorkers = [];
  const g2p = new G2pEngine({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      g2pWorkers.push(w);
      return w;
    },
  });

  // Coalesced load()
  const l1 = g2p.load();
  const l2 = g2p.load();
  assert.equal(g2pWorkers.length, 1);
  assert.equal(g2pWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  // Fatal "error" terminates & nulls worker
  g2pWorkers[0].emit("error", { message: "WASM OOM" });
  await assert.rejects(l1, /WASM OOM/);
  await assert.rejects(l2, /WASM OOM/);
  assert.equal(g2pWorkers[0].terminated, 1);
  assert.equal(g2p.worker, null);

  // Load-phase { type: "error" } ALSO terminates & nulls worker for clean Retry
  const l3 = g2p.load();
  assert.equal(g2pWorkers.length, 2);
  g2pWorkers[0].emit("message", { data: { type: "ready", device: "stale" } });
  assert.equal(g2p.ready, false);

  g2pWorkers[1].emit("message", { data: { type: "error", message: "HTTP 503 ONNX" } });
  await assert.rejects(l3, /HTTP 503/);
  assert.equal(g2pWorkers[1].terminated, 1);
  assert.equal(g2p.worker, null);

  // Retry succeeds on fresh worker #3
  const l4 = g2p.load();
  assert.equal(g2pWorkers.length, 3);
  g2pWorkers[2].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(await l4, "wasm");
  assert.equal(g2p.ready, true);

  // Strict FIFO serialization + unmatched msg.id isolation
  const r1 = g2p.phonemize("eng-us", "colonel");
  const r2 = g2p.phonemize("fra", "bonjour");
  const r3 = g2p.phonemize("rus", "спасибо");
  const runs1 = g2pWorkers[2].posted.filter((m) => m.type === "run");
  assert.equal(runs1.length, 1, "strictly one run request in flight at a time");
  assert.equal(runs1[0].text, "colonel");

  g2pWorkers[2].emit("message", { data: { type: "result", id: 99999, ipa: "stale", words: [], ms: 1 } });
  g2pWorkers[2].emit("message", { data: { type: "error", id: 88888, message: "stale" } });
  assert.equal(g2pWorkers[2].posted.filter((m) => m.type === "run").length, 1);

  g2pWorkers[2].emit("message", {
    data: { type: "result", id: runs1[0].id, ipa: "ˈkɜɹnəɫ", words: [{ word: "colonel", ipa: "ˈkɜɹnəɫ" }], ms: 55 },
  });
  assert.equal((await r1).ipa, "ˈkɜɹnəɫ");

  const runs2 = g2pWorkers[2].posted.filter((m) => m.type === "run");
  assert.equal(runs2.length, 2);
  assert.equal(runs2[1].text, "bonjour");

  // Fatal "messageerror" rejects in-flight + queued and terminates worker
  g2pWorkers[2].emit("messageerror", {});
  await assert.rejects(r2, /deserialization/i);
  await assert.rejects(r3, /deserialization/i);
  assert.equal(g2pWorkers[2].terminated, 1);
  assert.equal(g2p.worker, null);

  // Reload + dispose mid-flight rejects in-flight & queued immediately
  const l5 = g2p.load();
  g2pWorkers[3].emit("message", { data: { type: "ready", device: "wasm" } });
  await l5;
  const r4 = g2p.phonemize("eng-us", "hello");
  const r5 = g2p.phonemize("ger", "Straße");
  g2p.dispose("Released mid-batch");
  await assert.rejects(r4, /Released mid-batch/);
  await assert.rejects(r5, /Released mid-batch/);
  assert.equal(g2pWorkers[3].terminated, 1);
  assert.equal(g2p.worker, null);
  assert.ok(g2pWorkers[3].posted.some((m) => m.type === "dispose"));

  // --- 2) KittenTtsStageClient lifecycle (outbound FIFO over unqueued kitten-tts-nano-0-8/worker.js) ---
  const kWorkers = [];
  const tts = new KittenTtsStageClient({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      kWorkers.push(w);
      return w;
    },
  });

  const k1 = tts.load();
  const k2 = tts.load();
  assert.equal(kWorkers.length, 1);
  assert.match(kWorkers[0].url, /kitten-tts-nano-0-8\/worker\.js$/);
  assert.equal(kWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  kWorkers[0].emit("message", { data: { type: "error", message: "Kitten ONNX fetch failed" } });
  await assert.rejects(k1, /Kitten ONNX fetch failed/);
  await assert.rejects(k2, /Kitten ONNX fetch failed/);
  assert.equal(kWorkers[0].terminated, 1);
  assert.equal(tts.worker, null);

  const k3 = tts.load();
  assert.equal(kWorkers.length, 2);
  kWorkers[1].emit("message", { data: { type: "ready", device: "wasm", voiceKeys: ["expr-voice-2-f"] } });
  await k3;

  const s1 = tts.synthesize("First phrase", { voice: "Bella", speed: 1.0 });
  const s2 = tts.synthesize("Second phrase", { voice: "Jasper", speed: 1.1 });
  const synthPosts1 = kWorkers[1].posted.filter((m) => m.type === "synthesize");
  assert.equal(synthPosts1.length, 1, "KittenTtsStageClient must post strictly 1 synthesize at a time FIFO");
  assert.equal(synthPosts1[0].text, "First phrase");

  kWorkers[1].emit("message", {
    data: { type: "result", id: synthPosts1[0].id, durSec: 1.1, ms: 320, rtf: 0.29, inspection: { ipaFull: "fɜːst" } },
  });
  assert.equal((await s1).inspection.ipaFull, "fɜːst");

  const synthPosts2 = kWorkers[1].posted.filter((m) => m.type === "synthesize");
  assert.equal(synthPosts2.length, 2);
  assert.equal(synthPosts2[1].text, "Second phrase");

  tts.dispose("Stage 2 released mid-run");
  await assert.rejects(s2, /Stage 2 released mid-run/);
  assert.equal(kWorkers[1].terminated, 1);
  assert.equal(tts.worker, null);
  assert.ok(kWorkers[1].posted.some((m) => m.type === "dispose"));
});

test("all 5 G2P routes satisfy design tokens, zero hex, zero innerHTML, Show-the-code line ranges, pin hygiene, ladder-nav, and worker invariants", () => {
  const routes = [
    { rel: "models/grapheme-to-phoneme/index.html", rung: null },
    { rel: "models/grapheme-to-phoneme/basics/index.html", rung: "basics" },
    { rel: "models/grapheme-to-phoneme/practical/index.html", rung: "practical" },
    { rel: "models/grapheme-to-phoneme/wild/index.html", rung: "wild" },
    { rel: "models/grapheme-to-phoneme/multi-model/index.html", rung: "multi-model" },
  ];

  // Zero raw hex in G2P_CSS, articulatoryStyleCSS(), g2p.js, g2p-core.mjs
  assert.doesNotMatch(G2P_CSS, /#[0-9a-fA-F]{3,8}\b/, "G2P_CSS must contain zero raw hex");
  assert.doesNotMatch(articulatoryStyleCSS(), /#[0-9a-fA-F]{3,8}\b/, "articulatoryStyleCSS() must contain zero raw hex");

  const g2pJs = fs.readFileSync(path.join(ROOT, "models/grapheme-to-phoneme/g2p.js"), "utf8");
  assert.doesNotMatch(g2pJs, /\.innerHTML\s*=/, "g2p.js must never assign innerHTML");
  assert.doesNotMatch(g2pJs, /#[0-9a-fA-F]{3,8}\b/, "g2p.js must contain zero raw hex");

  const g2pCore = fs.readFileSync(path.join(ROOT, "models/grapheme-to-phoneme/g2p-core.mjs"), "utf8");
  assert.doesNotMatch(g2pCore, /#[0-9a-fA-F]{3,8}\b/, "g2p-core.mjs must contain zero raw hex");

  // Worker preserves literal repo ID, shared lib/webai.js, FIFO opQueue, separated loadEpoch + disposeEpoch, dispose, cancel suppression
  const workerJs = fs.readFileSync(path.join(ROOT, "models/grapheme-to-phoneme/worker.js"), "utf8");
  assert.ok(workerJs.includes('"Santyyy/g2p_multilingual_byT5_tiny_16_layers_100-onnx"'), "worker preserves literal repo ID");
  assert.match(workerJs, /\/web-ai-showcase\/lib\/webai\.js/, "worker uses shared lib/webai.js");
  assert.match(workerJs, /let opQueue = Promise\.resolve\(\);/);
  assert.match(workerJs, /enqueueOp\(/);
  assert.match(workerJs, /let loadEpoch = 0;/);
  assert.match(workerJs, /let disposeEpoch = 0;/);
  assert.match(workerJs, /reqDisposeEpoch !== disposeEpoch/);
  assert.match(workerJs, /dispose\?\.\(\)/);
  assert.match(workerJs, /cancelledByEpoch/);

  for (const { rel, rung } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /\/web-ai-showcase\/public\/styles\.css/, `${rel} links styles.css`);
    assert.match(html, /createModelLoader/, `${rel} uses createModelLoader`);
    assert.match(html, /<main[\s>][\s\S]*<\/main>/, `${rel} includes <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} includes 5-route .ladder-nav`);
    assert.match(html, /role="status"/, `${rel} exposes polite status live region`);
    assert.match(html, /pagehide/, `${rel} disposes worker on pagehide`);
    assert.match(html, /onDispose:/, `${rel} hooks createModelLoader onDispose`);
    assert.doesNotMatch(html, /\.innerHTML\s*=/, `${rel} must never assign innerHTML`);

    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens only (zero raw hex)`,
      );
    }

    if (rung) {
      assert.match(
        html,
        new RegExp(`<link rel="canonical" href="https://webai\\.show/models/grapheme-to-phoneme/${rung}/" />`),
        `${rel} declares canonical URL`,
      );
      assert.match(html, /class="status err"/, `${rel} exposes visible .status.err`);
      assert.match(html, /min-block-size:\s*44px/, `${rel} enforces >=44px interactive targets`);
      assert.ok(html.includes('href="../"'), `${rel} .ladder-nav links overview`);
    } else {
      // Overview preserves durable IDs & links all 4 rungs
      for (const id of ["glance-h", "run-h", "model-loader", "word", "lang", "chips", "out", "words", "status"]) {
        assert.match(html, new RegExp(`id="${id}"`), `overview preserves id="${id}"`);
      }
      for (const href of ["./basics/", "./practical/", "./wild/", "./multi-model/"]) {
        assert.ok(html.includes(`href="${href}"`), `overview links ${href}`);
      }
    }
  }

  // Exact complete-function data-lines verification in basics/index.html
  const basicsHtml = fs.readFileSync(path.join(ROOT, "models/grapheme-to-phoneme/basics/index.html"), "utf8");
  assert.match(basicsHtml, /lib\/show-code\.js/);
  const showCodeMatches = [
    ...basicsHtml.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(showCodeMatches.length >= 3, "basics/ includes >= 3 Show the code panels");
  for (const [, src, sStr, eStr] of showCodeMatches) {
    const start = Number(sStr);
    const end = Number(eStr);
    const resolved = path.resolve(ROOT, "models/grapheme-to-phoneme/basics", src);
    const lines = fs.readFileSync(resolved, "utf8").split("\n");
    assert.ok(start >= 1 && end >= start && end <= lines.length, `${src} ${start}-${end} within bounds`);
    const firstLine = lines[start - 1];
    const lastLine = lines[end - 1];
    assert.match(
      firstLine,
      /^(export\s+)?(async\s+)?function\s+\w+/,
      `${src}:${start} starts at function header: ${firstLine}`,
    );
    assert.equal(lastLine, "}", `${src}:${end} ends at exact closing brace: ${lastLine}`);
  }

  // Overview regression guard: chip click cancels pending debounced phonemize
  const overviewHtml = fs.readFileSync(path.join(ROOT, "models/grapheme-to-phoneme/index.html"), "utf8");
  assert.match(overviewHtml, /btn\.addEventListener\("click", \(\) => \{\s*schedulePhonemize\.cancel\(\);/);

  // Basics regression guards: invalidate lastResult on word input & lang change, empty word honesty, greedy fallback || 1
  assert.match(basicsHtml, /if \(!word\) \{\s*\$\("hero-prompt"\)/);
  assert.doesNotMatch(basicsHtml, /\$\("word-input"\)\.value\.trim\(\) \|\| "colonel"/);
  assert.match(basicsHtml, /\$\("word-input"\)\.addEventListener\("input", \(\) => \{[\s\S]*?lastResult = null;[\s\S]*?renderFromSnapshot\(\);/);
  assert.match(basicsHtml, /\$\("lang-sel"\)\.addEventListener\("change", \(\) => \{[\s\S]*?lastResult = null;[\s\S]*?renderFromSnapshot\(\);/);
  assert.doesNotMatch(basicsHtml, /Number\(\$\("beam-sel"\)\.value\) \|\| 3/);

  // Practical rung regression guards: queuedRun + greedy beam default + revokePendingDownloads
  const practicalHtml = fs.readFileSync(path.join(ROOT, "models/grapheme-to-phoneme/practical/index.html"), "utf8");
  assert.match(practicalHtml, /let queuedRun = false;/);
  assert.match(practicalHtml, /if \(queuedRun && ready\)/);
  assert.match(practicalHtml, /numBeams: 1/);
  assert.doesNotMatch(practicalHtml, /Number\(\$\("beam-sel"\)\.value\) \|\| 3/);
  assert.match(practicalHtml, /revokePendingDownloads\(\)/);

  // Wild rung regression guard: empty input resets busy = false cleanly before returning
  const wildHtml = fs.readFileSync(path.join(ROOT, "models/grapheme-to-phoneme/wild/index.html"), "utf8");
  assert.match(
    wildHtml,
    /if \(!target \|\| !candidates\.length\) \{\s*busy = false;/,
    "wild/ must reset busy = false when target/candidates are empty",
  );

  // Multi-model regression guards: decoupled seqs + pipelineBusy/pipelineSeq re-entrancy guard, a11y roles, Promise.allSettled, KittenTTS worker reuse, snapshot exports
  const multiHtml = fs.readFileSync(path.join(ROOT, "models/grapheme-to-phoneme/multi-model/index.html"), "utf8");
  assert.match(multiHtml, /let g2pSeq = 0;/);
  assert.match(multiHtml, /let ttsSeq = 0;/);
  assert.match(multiHtml, /let pipelineSeq = 0;/);
  assert.match(multiHtml, /let benchSeq = 0;/);
  assert.match(multiHtml, /let g2pBusy = false;/);
  assert.match(multiHtml, /let ttsBusy = false;/);
  assert.match(multiHtml, /let pipelineBusy = false;/);
  assert.match(multiHtml, /return g2pBusy \|\| ttsBusy \|\| pipelineBusy \|\| benchBusy;/);
  assert.match(multiHtml, /\$\("btn-stage1"\)\.disabled = !g2pReady \|\| g2pBusy \|\| pipelineBusy \|\| benchBusy/);
  assert.match(multiHtml, /\$\("btn-stage2"\)\.disabled = !ttsReady \|\| ttsBusy \|\| pipelineBusy \|\| benchBusy/);
  assert.match(multiHtml, /role="img" aria-label="Synthesized 24 kHz speech waveform"/);
  assert.match(multiHtml, /id="audio-player"[^>]*aria-label=/);
  assert.match(multiHtml, /Promise\.allSettled\(/);
  assert.match(multiHtml, /KittenTtsStageClient/);
  assert.match(multiHtml, /kitten-tts-nano-0-8\/worker\.js/);
  assert.match(multiHtml, /revokeAudioUrl\(\)/);
  assert.match(multiHtml, /revokePendingDownloads\(\)/);

  // Pin hygiene & zero bundled media across every file in models/grapheme-to-phoneme/
  const semverRe = /^\d+\.\d+\.\d+$/;
  const walk = (dir) => {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) {
        walk(full);
      } else {
        assert.doesNotMatch(
          ent.name,
          /\.(wav|mp3|ogg|webm|flac|m4a|aac|opus|mp4|mkv|mov|png|jpe?g|webp|avif|gif)$/i,
          `no bundled media allowed under models/grapheme-to-phoneme: ${full}`,
        );
        const content = fs.readFileSync(full, "utf8");
        for (const m of content.matchAll(/@huggingface\/transformers@([^/\s"'<>`]*)/g)) {
          assert.match(m[1], semverRe, `non-semver @huggingface/transformers@ pin in ${full}: ${m[0]}`);
        }
        for (const m of content.matchAll(/onnxruntime-web@([^/\s"'<>`]*)/g)) {
          assert.match(m[1], semverRe, `non-semver onnxruntime-web@ pin in ${full}: ${m[0]}`);
        }
      }
    }
  };
  walk(path.join(ROOT, "models/grapheme-to-phoneme"));
});
