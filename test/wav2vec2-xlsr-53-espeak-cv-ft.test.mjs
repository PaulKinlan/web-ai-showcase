import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import {
  applyAudioPerturbation,
  AUDIO_PRESETS,
  classifyIpaPhone,
  computePhonemeDiff,
  decodeCtcLogits,
  escapeCsvCell,
  formatPhonemeCsv,
  formatPhonemeJson,
  formatPraatTextGrid,
  formatPronunciationDiffCsv,
  MODEL_ID,
  normalizeIpaForComparison,
  parseVocabJson,
  PERTURBATION_PRESETS,
  redecodeFrames,
  SAMPLE_RATE,
  slicePcmWindow,
  summarizeArticulatoryInventory,
  UPSTREAM_ID,
} from "../models/wav2vec2-xlsr-53-espeak-cv-ft/phoneme-core.mjs";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const MODEL_DIR = join(process.cwd(), "models", "wav2vec2-xlsr-53-espeak-cv-ft");
const ROUTES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];

test("parseVocabJson validates blank token 0 and maps symbol ids cleanly", () => {
  const vocab = { "<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "n": 4, "s": 5, "aɪ": 6 };
  const idToToken = parseVocabJson(vocab);
  assert.equal(idToToken.length, 7);
  assert.equal(idToToken[0], "<pad>");
  assert.equal(idToToken[4], "n");
  assert.equal(idToToken[6], "aɪ");

  assert.throws(() => parseVocabJson({ "n": 0 }), /Unexpected CTC blank/);
  assert.throws(() => parseVocabJson({}), /empty/);
});

test("decodeCtcLogits collapses repeats, drops blanks & specials, and computes entropy/timings", () => {
  const idToToken = ["<pad>", "<s>", "</s>", "<unk>", "k", "æ", "t"];
  const V = idToToken.length;
  // Frames: [blank, k, k, blank, æ, t, t, </s>, k]
  const seq = [0, 4, 4, 0, 5, 6, 6, 2, 4];
  const T = seq.length;
  const logits = new Float32Array(T * V);
  for (let t = 0; t < T; t++) {
    for (let v = 0; v < V; v++) logits[t * V + v] = -4;
    logits[t * V + seq[t]] = 6;
  }

  const res = decodeCtcLogits(logits, T, V, idToToken, 0.18, { topK: 3 });
  assert.equal(res.ipa, "k æ t k");
  assert.equal(res.phonemes.length, 4);
  assert.equal(res.phonemes[0].symbol, "k");
  assert.equal(res.phonemes[0].frameCount, 2);
  assert.equal(res.phonemes[0].startFrame, 1);
  assert.equal(res.phonemes[0].endFrame, 2);
  assert.equal(res.stats.blankFrames, 2);
  assert.equal(res.stats.nanCount, 0);
  assert.ok(res.stats.meanConfidence > 0.99);

  // Unmerged mode keeps duplicate non-blank frames separate
  const unmerged = redecodeFrames(res.frames, 0.18, { mergeDuplicates: false });
  assert.equal(unmerged.ipa, "k k æ t t k");
});

test("decodeCtcLogits confidence threshold filters low-confidence frames cleanly", () => {
  const idToToken = ["<pad>", "<s>", "</s>", "<unk>", "s", "t"];
  const V = idToToken.length;
  // Frame 0: sharp 's' (~0.99); Frame 1: uncertain 't' (~0.32)
  const logits = new Float32Array([
    -5, -5, -5, -5, 5, -5,
    0, 0, 0, 0, 0, 0.9,
  ]);
  const full = decodeCtcLogits(logits, 2, V, idToToken, 0.04, { confidenceThreshold: 0 });
  assert.equal(full.ipa, "s t");
  const filtered = redecodeFrames(full.frames, 0.04, { confidenceThreshold: 0.6 });
  assert.equal(filtered.ipa, "s");
});

test("classifyIpaPhone covers major IPA articulatory classes", () => {
  assert.equal(classifyIpaPhone("ə"), "vowel");
  assert.equal(classifyIpaPhone("iː"), "vowel");
  assert.equal(classifyIpaPhone("aɪ"), "diphthong");
  assert.equal(classifyIpaPhone("ɑːɹ"), "diphthong");
  assert.equal(classifyIpaPhone("k"), "plosive");
  assert.equal(classifyIpaPhone("ʃ"), "fricative");
  assert.equal(classifyIpaPhone("dʒ"), "affricate");
  assert.equal(classifyIpaPhone("ŋ"), "nasal");
  assert.equal(classifyIpaPhone("ɹ"), "approximant");
  assert.equal(classifyIpaPhone("<pad>"), "other");

  const summary = summarizeArticulatoryInventory([
    { symbol: "k" },
    { symbol: "æ" },
    { symbol: "t" },
  ]);
  const plosives = summary.find((x) => x.id === "plosive");
  assert.equal(plosives.count, 2);
});

test("slicePcmWindow and applyAudioPerturbation are deterministic and bounded", () => {
  const pcm = new Float32Array(SAMPLE_RATE * 2);
  for (let i = 0; i < pcm.length; i++) pcm[i] = Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE) * 0.4;

  const sliced = slicePcmWindow(pcm, SAMPLE_RATE, 0.5, 1.5);
  assert.equal(sliced.length, SAMPLE_RATE);

  for (const preset of PERTURBATION_PRESETS) {
    const a = applyAudioPerturbation(sliced, SAMPLE_RATE, preset.id);
    const b = applyAudioPerturbation(sliced, SAMPLE_RATE, preset.id);
    assert.deepEqual(a, b, `Perturbation ${preset.id} must be deterministic`);
    assert.ok(a.length > 0);
  }
  const padded = applyAudioPerturbation(sliced, SAMPLE_RATE, "pad-silence");
  assert.equal(padded.length, sliced.length + SAMPLE_RATE * 0.5);
});

test("normalizeIpaForComparison and computePhonemeDiff compute exact Levenshtein PER", () => {
  const ref = normalizeIpaForComparison("ˈhɛɫoʊ", { stripStress: true, broadAllophones: true });
  assert.deepEqual(ref, ["h", "ɛ", "l", "oʊ"]);

  const exact = computePhonemeDiff(ref, ["h", "ɛ", "l", "oʊ"]);
  assert.equal(exact.per, 0);
  assert.equal(exact.accuracy, 1);
  assert.equal(exact.matches, 4);

  const diff = computePhonemeDiff(["æ", "s", "k", "n", "ɑ", "t"], ["ɛ", "s", "k", "n", "t"]);
  // 1 substitution (æ->ɛ) + 1 deletion (ɑ) = distance 2 over 6 ref phones
  assert.equal(diff.distance, 2);
  assert.equal(diff.substitutions, 1);
  assert.equal(diff.deletions, 1);
  assert.equal(diff.insertions, 0);
  assert.ok(Math.abs(diff.per - 2 / 6) < 1e-9);
});

test("OWASP-safe CSV, Praat TextGrid, and JSON formatters escape dangerous inputs", () => {
  assert.equal(escapeCsvCell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-2+3"), "'-2+3");
  assert.equal(escapeCsvCell("@SUM(A1:A2)"), "'@SUM(A1:A2)");

  const csv = formatPhonemeCsv(
    [
      {
        symbol: "aɪ",
        category: "diphthong",
        startSec: 0.1,
        endSec: 0.24,
        confidence: 0.91,
        meanEntropy: 0.42,
        topAlternatives: [{ symbol: "=EVIL", prob: 0.04 }],
      },
    ],
    { clipLabel: "=MaliciousClip" },
  );
  assert.ok(csv.includes("'=MaliciousClip"));
  assert.ok(csv.includes("'=EVIL (4.0%)"));

  const tg = formatPraatTextGrid(
    [
      { symbol: 'a"b', startSec: 0.1, endSec: 0.25 },
      { symbol: "t", startSec: 0.3, endSec: 0.4 },
    ],
    0.5,
    'Tier"1',
  );
  assert.ok(tg.includes('File type = "ooTextFile"'));
  assert.ok(tg.includes('Object class = "TextGrid"'));
  assert.ok(tg.includes('name = "Tier""1"'));
  assert.ok(tg.includes('text = "a""b"'));
  assert.ok(tg.includes("xmax = 0.5000"));

  const diffCsv = formatPronunciationDiffCsv(
    computePhonemeDiff(["k", "æ"], ["ɡ", "æ"]),
    { referenceText: "+dangerous" },
  );
  assert.ok(diffCsv.includes("'+dangerous"));

  const json = JSON.parse(formatPhonemeJson({ ipa: "k æ t" }));
  assert.equal(json.model, MODEL_ID);
  assert.equal(json.upstream, UPSTREAM_ID);
  assert.equal(AUDIO_PRESETS.length, 4);
});

test("Static security, design-system, audio-provenance & multi-model contracts across all 5 routes", () => {
  // Zero new audio files bundled under models/wav2vec2-xlsr-53-espeak-cv-ft/
  const walk = (dir) => {
    const out = [];
    for (const ent of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, ent.name);
      if (ent.isDirectory()) out.push(...walk(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walk(MODEL_DIR);
  const audioFiles = allFiles.filter((f) => /\.(wav|mp3|ogg|flac|webm|m4a|opus)$/i.test(f));
  assert.deepEqual(audioFiles, [], "Must NOT bundle any new audio files (reuses rights-cleared jfk.wav)");

  const css = readFileSync(join(MODEL_DIR, "phoneme.css"), "utf8");
  const cssNoComments = css.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.ok(!/#[0-9a-f]{3,8}\b/i.test(cssNoComments), "phoneme.css must contain zero raw hex colors");
  assert.ok(cssNoComments.includes("[hidden]") && cssNoComments.includes("display: none !important"), "phoneme.css must declare [hidden]");
  assert.ok(!/border[^:]*:[^;]*\bdashed\b/i.test(cssNoComments), "phoneme.css must have zero dashed upload/action buttons");
  assert.ok(!/border-radius:\s*999px/i.test(cssNoComments), "phoneme.css must have zero 999px pastel pill stickers");

  for (const rel of ROUTES) {
    const html = readFileSync(join(MODEL_DIR, rel), "utf8");
    assert.ok(!html.includes(".innerHTML"), `${rel} must not use .innerHTML`);
    assert.ok(!/#[0-9a-f]{6}\b/i.test(html), `${rel} must not contain raw hex colors`);
    assert.ok(html.includes("createModelLoader"), `${rel} must adopt shared createModelLoader`);
    assert.ok(html.includes("air-air/xlsr-53-espeak-student-ONNX"), `${rel} must cite literal ONNX modelId`);
    assert.ok(html.includes("wav2vec2-asr/jfk.wav"), `${rel} must reuse rights-cleared jfk.wav`);
    assert.ok(html.includes("data-no-media-enhance"), `${rel} must suppress dashed .mie-bar injection via data-no-media-enhance`);
  }

  // Overview must present interactive studio BEFORE At a glance
  const overview = readFileSync(join(MODEL_DIR, "index.html"), "utf8");
  assert.ok(overview.indexOf("IPA Phoneme Studio") < overview.indexOf("At a glance"));

  // Multi-model must place <div data-model-pack></div> before .ph-stage-cards and use tuckIndividual: true
  const mm = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.ok(mm.includes("<div data-model-pack></div>"));
  assert.ok(mm.indexOf("<div data-model-pack></div>") < mm.indexOf("ph-stage-cards"));
  assert.ok(mm.includes("tuckIndividual: true"));
  assert.ok(mm.includes("Santyyy/g2p_multilingual_byT5_tiny_16_layers_100-onnx"));
  assert.ok(mm.includes("grapheme-to-phoneme/worker.js"));

  // Worker must use shared lib/webai.js (no local pin override) and AutoFeatureExtractor + AutoModelForCTC
  const workerSrc = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
  assert.ok(workerSrc.includes('from "../../lib/webai.js"'));
  assert.ok(workerSrc.includes("AutoFeatureExtractor"));
  assert.ok(workerSrc.includes("AutoModelForCTC"));
  assert.ok(workerSrc.includes("vocab.json"));

  // Critique artifact must pass validateCritique cleanly if present
  const qPath = join(MODEL_DIR, "_questions.json");
  if (existsSync(qPath)) {
    const critique = JSON.parse(readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(critique), []);
  }
});

test("Every show-code data-lines range aligns to exact function/class boundaries with balanced braces", () => {
  const showCodeRe = /<details\s+class="show-code"\s+data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)">/g;
  let checked = 0;
  for (const rel of ROUTES) {
    const routePath = join(MODEL_DIR, rel);
    const html = readFileSync(routePath, "utf8");
    const routeDir = join(routePath, "..");
    for (const m of html.matchAll(showCodeRe)) {
      const [, srcRel, startStr, endStr] = m;
      const start = Number(startStr);
      const end = Number(endStr);
      const srcPath = join(routeDir, srcRel);
      const lines = readFileSync(srcPath, "utf8").split("\n");
      assert.ok(start >= 1 && end <= lines.length && start < end, `${rel}: invalid range ${start}-${end} on ${srcRel}`);
      const firstLine = lines[start - 1];
      const lastLine = lines[end - 1];
      assert.match(
        firstLine,
        /^(?:export\s+)?(?:async\s+)?(?:function|class)\s+/,
        `${rel}: ${srcRel}:${start} must start on a function/class declaration (got "${firstLine}")`,
      );
      assert.equal(
        lastLine.trim(),
        "}",
        `${rel}: ${srcRel}:${end} must end on an exact closing brace "}" (got "${lastLine}")`,
      );
      const snippet = lines.slice(start - 1, end).join("\n");
      const openCount = (snippet.match(/\{/g) || []).length;
      const closeCount = (snippet.match(/\}/g) || []).length;
      assert.equal(openCount, closeCount, `${rel}: ${srcRel}:${start}-${end} must have balanced braces`);
      checked += 1;
    }
  }
  assert.equal(checked, 10, "Expected 10 show-code panels across all 5 routes");
});
