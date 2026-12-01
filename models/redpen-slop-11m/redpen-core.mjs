// Pure zero-DOM domain core for Redpen Slop 11M (dempfi/redpen-slop-11m).
// Browser-free, network-free, zero external dependencies — imported directly by Node 22
// unit tests, the off-main-thread Web Worker, and all 5 ladder routes.
//
// Verified Hugging Face metadata (dempfi/redpen-slop-11m @ 6e272b5611be78135b2b932682a4d701eb50eaae):
//   - Architecture: BertForTokenClassification (google/bert_uncased_L-4_H-256_A-4, 4 layers, 256 hidden, 4 heads, 11.1M params)
//   - Labels:       id2label { 0: "clean", 1: "slop" }
//   - Catalogue:    slug "redpen-slop-11m", task "text-classification" (sentence/document slop classification via per-token span head)
//   - Weights:      onnx/model.onnx 44,516,835 B (44.52 MB fp32 / 42.45 MiB) + tokenizer/config 712,487 B = 45,229,322 B (45.23 MB decimal, 45.2 MB catalog)
//   - License:      cc-by-nc-4.0 (CC BY-NC 4.0 — non-commercial research & personal use with credit)
//   - Multi-model:  Paired with built Stage 2 DistilBERT SST-2 (Xenova/distilbert-base-uncased-finetuned-sst-2-english, 68.3 MB q8 WASM, Apache-2.0)

export const SLUG = "redpen-slop-11m";
export const NAME = "Redpen Slop 11M";
export const HF_ID = "dempfi/redpen-slop-11m";
export const REVISION = "6e272b5611be78135b2b932682a4d701eb50eaae";
export const TASK = "text-classification";
export const HF_PIPELINE_TAG = "token-classification";
export const MODALITY = "text";
export const FAMILY = "redpen-slop-11m";
export const DEVICE = "wasm";
export const DTYPE = "fp32";
export const RUNTIME = "transformers.js";
export const LICENSE = "cc-by-nc-4.0";
export const LICENSE_DISPLAY = "CC-BY-NC-4.0";
export const BASE_MODEL = "google/bert_uncased_L-4_H-256_A-4";

export const ONNX_BYTES = 44_516_835; // onnx/model.onnx (?blobs=true)
export const TOKENIZER_CONFIG_BYTES = 711_396 + 791 + 300; // tokenizer.json + config.json + tokenizer_config.json
export const VERIFIED_TOTAL_BYTES = ONNX_BYTES + TOKENIZER_CONFIG_BYTES; // 45,229,322 B
export const ONNX_SIZE_MB = 44.52;
export const VERIFIED_SIZE_MB = 45.23;
export const SIZE_MB = 45.2;
export const MAX_TOKENS = 128;
export const MAX_BATCH_DOCS = 80;
export const MAX_UPLOAD_BYTES = 512 * 1024; // 512 KB plain-text upload guard

// Verified Stage 2 built model for multi-model/ (reuses ../distilbert-base-uncased-finetuned-sst-2-english/worker.js)
export const STAGE2_SLUG = "distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_NAME = "DistilBERT SST-2 Tone Classifier";
export const STAGE2_UPSTREAM_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_MODEL_ID = "Xenova/distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_TASK = "text-classification";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 68.3;
export const STAGE2_VERIFIED_BYTES = 68_293_825;
export const STAGE2_LICENSE = "apache-2.0";
export const COMBINED_MULTI_SIZE_MB = 113.5;

export const ID2LABEL = Object.freeze({
  0: "clean",
  1: "slop",
});

export const ARCHITECTURE_SPEC = Object.freeze({
  modelClass: "BertForTokenClassification",
  modelType: "bert",
  baseModel: BASE_MODEL,
  numHiddenLayers: 4,
  numAttentionHeads: 4,
  hiddenSize: 256,
  intermediateSize: 1024,
  vocabSize: 30_522,
  maxPositionEmbeddings: 512,
  recommendedSentenceTokens: MAX_TOKENS,
  doLowerCase: true,
  numLabels: 2,
  approxParams: "11.1M",
  rocAuc: 0.901,
  averagePrecision: 0.91,
  f1At05: 0.802,
});

// Official thresholds & held-out human-verdict benchmarks published on dempfi/redpen-slop-11m README
export const THRESHOLD_PRESETS = Object.freeze([
  Object.freeze({
    id: "wide",
    label: "Wide",
    value: 0.5,
    precisionPct: 86,
    recallPct: 75,
    cleanPreservedPct: 87,
    note: "86% precision · 75% recall · 87% clean left alone",
  }),
  Object.freeze({
    id: "default",
    label: "Default",
    value: 0.7,
    precisionPct: 87,
    recallPct: 71,
    cleanPreservedPct: 89,
    note: "87% precision · 71% recall · 89% clean left alone",
  }),
  Object.freeze({
    id: "high",
    label: "High",
    value: 0.95,
    precisionPct: 92,
    recallPct: 61,
    cleanPreservedPct: 94,
    note: "92% precision · 61% recall · 94% clean left alone",
  }),
  Object.freeze({
    id: "strict",
    label: "Strict",
    value: 0.99,
    precisionPct: 97,
    recallPct: 49,
    cleanPreservedPct: 98,
    note: "97% precision · 49% recall · 98% clean left alone",
  }),
  Object.freeze({
    id: "tightest",
    label: "Tightest",
    value: 0.999,
    precisionPct: 100,
    recallPct: 8,
    cleanPreservedPct: 100,
    note: "100% precision · 8% recall · 100% clean left alone",
  }),
]);

export const DEFAULT_THRESHOLD = 0.7;

export const OVERVIEW_PRESETS = Object.freeze([
  Object.freeze({
    id: "noir-galley",
    label: "LLM Fiction Slop",
    blurb: "Classic LLM reaction beats, stock faces, and voice clichés interleaved with crisp craft.",
    text: [
      "He lets out a breath he didn't know he was holding. She crosses the room and stays there, chest heaving.",
      "A shiver runs down her spine as a smirk plays on his lips. His voice drops to a whisper, barely audible over the rain.",
      "He sets the cup down and opens the window. She ties off the bandage, watching your hands.",
    ].join("\n\n"),
  }),
  Object.freeze({
    id: "minimal-pairs",
    label: "Model-Card Pairs",
    blurb: "Exact paired sentences from the dempfi/redpen-slop-11m card showing pattern sensitivity beyond wordlists.",
    text: [
      "He sets the cup down, jaw tight.",
      "He sets the cup down.",
      "She crosses the room and stays there, chest heaving.",
      "She crosses the room and takes the glass out of your hand.",
      "She meets your gaze and holds it.",
      "She ties off the bandage, watching your hands.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "clean-craft",
    label: "Clean Human Prose",
    blurb: "Concrete physical detail and plain reporting that stays quiet across every threshold.",
    text: [
      "The harbor clerk stamped the manifest twice and slid the carbon copy across the oak counter.",
      "Rain tapped the tin roof while Mara loosened the rusted brass latch with a pocket knife.",
      "By seven o'clock the ferry resumed normal service between the north pier and the freight yard.",
    ].join("\n\n"),
  }),
  Object.freeze({
    id: "reaction-beats",
    label: "Dense Reaction Beats",
    blurb: "Roleplay reaction clichés: breath hitches, pounding heart, cold dread, feathered jaw.",
    text: [
      "Her breath hitches. Her heart pounds in her chest as silence stretches between them.",
      "A cold dread settles in the pit of his stomach. Every muscle in his body tenses, a muscle feathering in his jaw while time seems to slow to a crawl.",
    ].join("\n\n"),
  }),
  Object.freeze({
    id: "essay-ood",
    label: "Essay OOD Limit",
    blurb: "Demonstrates the model card's explicit limit: trained on fiction/RP, not essay words like 'delve' or 'rich tapestry'.",
    text: [
      "In today's fast-paced landscape, it is crucial to delve into the rich tapestry of multifaceted governance.",
      "This nuanced synergy underscores a pivotal paradigm shift across modern organizational ecosystems.",
      "Meanwhile, his voice drops to a whisper and a slow smirk spreads across his face.",
    ].join("\n\n"),
  }),
]);

// Rung 2 (Basics): Three contrasting editorial registers scored side-by-side across thresholds
export const STYLE_COMPARATOR_PRESETS = Object.freeze([
  Object.freeze({
    id: "human",
    title: "Human Craft Prose",
    subtitle: "Concrete nouns & plain verbs",
    badge: "Clean control",
    text: [
      "He sets the cup down and opens the window.",
      "She crosses the room and takes the glass out of your hand.",
      "She ties off the bandage, watching your hands.",
      "The mechanic wiped grease from the torque wrench and checked the brass flange.",
      "Cold salt air cleared the lamp smoke from the stairwell.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "slop",
    title: "LLM Fiction Slop",
    subtitle: "Reaction beats, stock faces, voice drops",
    badge: "In-domain target",
    text: [
      "He lets out a breath he didn't know he was holding.",
      "She crosses the room and stays there, chest heaving.",
      "A shiver runs down her spine as a smirk plays on his lips.",
      "His voice drops to a whisper, barely audible in the dim hallway.",
      "Her heart pounds in her chest as she meets your gaze and holds it.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "academic",
    title: "Academic & Essay Jargon",
    subtitle: "Corporate/essay buzzwords (OOD check)",
    badge: "Model-card OOD limit",
    text: [
      "We delve into the rich tapestry of sociotechnical alignment across heterogeneous institutions.",
      "Furthermore, this multifaceted framework underscores a pivotal paradigm shift in epistemic rigor.",
      "The empirical findings illuminate an intricate interplay between statutory incentives and compliance.",
      "Consequently, leveraging synergistic methodologies fosters robust longitudinal resilience.",
      "A comprehensive synthesis reveals nuanced dynamics that transcend conventional taxonomies.",
    ].join("\n"),
  }),
]);

// Rung 3 (Practical): Batch editorial copy-desk queues
export const PRACTICAL_CORPORA = Object.freeze([
  Object.freeze({
    id: "galley-chapters",
    label: "Fiction Galley Queue (6 Excerpts)",
    format: "paragraphs",
    text: [
      "Chapter 1: The harbor clerk stamped the customs ledger in blue ink and walked back to the rain-slicked quay. He checked the latch on the steel gate before locking the shed.",
      "Chapter 2: He lets out a breath he didn't know he was holding. A shiver runs down her spine as a slow smirk spreads across his face, his voice dropping to a whisper.",
      "Chapter 3: Mara set the brass lantern on the oak sill and trimmed the wick. She ties off the bandage, watching your hands while the radiator knocks in the corner.",
      "Chapter 4: Her breath hitches. Her heart pounds in her chest as she meets your gaze and holds it. Silence stretches between them while every muscle in his body tenses.",
      "Chapter 5: He sets the cup down, jaw tight. Then he sets the cup down and opens the window to let the cold salt air clear the room.",
      "Chapter 6: A cold dread settles in the pit of his stomach as shadows lengthen across the empty quay. A dark chuckle rumbles in his chest while time seems to slow to a crawl.",
    ].join("\n\n"),
  }),
  Object.freeze({
    id: "submissions-csv",
    label: "Editorial Submissions CSV (6 Rows · OWASP Check)",
    format: "csv",
    text: [
      "submission_id,desk,author_note,excerpt",
      'SUB-101,Fiction,"Chapter 1 draft","He lets out a breath he didn\'t know he was holding as her heart pounds in her chest."',
      'SUB-102,Metro,"Field dispatch","City engineers inspected the north floodgate at dawn and posted revised tide tables."',
      'SUB-103,Serial,"Dialogue pass","=SUM(A1:A2) Her breath hitches and his voice drops to a whisper in the dark corridor."',
      'SUB-104,Features,"Profile lead","She crosses the room and takes the glass out of your hand without waking the dog."',
      'SUB-105,Fiction,"Scene beat","A smirk plays on his lips while a shiver runs down her spine and silence stretches between them."',
      'SUB-106,Essay,"Op-ed OOD","We must delve into the rich tapestry of municipal transit zoning before the winter budget."',
    ].join("\n"),
  }),
  Object.freeze({
    id: "chapters-jsonl",
    label: "Manuscript Feed JSONL (5 Drafts)",
    format: "jsonl",
    text: [
      JSON.stringify({
        id: "DRAFT-01",
        text: "She crosses the room and stays there, chest heaving. A dark chuckle rumbles in his chest.",
      }),
      JSON.stringify({
        id: "DRAFT-02",
        text: "The inspector weighed the brass valve on the bench scale and logged the serial number.",
      }),
      JSON.stringify({
        id: "DRAFT-03",
        text: "He sets the cup down, jaw tight. Every muscle in his body tenses as she meets your gaze and holds it.",
      }),
      JSON.stringify({
        id: "DRAFT-04",
        text: "By midday the fog lifted off the breakwater and the pilot boat returned to berth four.",
      }),
      JSON.stringify({
        id: "DRAFT-05",
        text: "A cold dread settles in the pit of his stomach. His voice drops to a whisper, barely audible.",
      }),
    ].join("\n"),
  }),
]);

// Rung 4 (Wild): Style-Rewrite Stress Matrix (5 adversarial rewrites)
export const WILD_BASELINE_PRESETS = Object.freeze([
  Object.freeze({
    id: "noir-beats",
    label: "Noir Reaction Beats",
    text: "He lets out a breath he didn't know he was holding — a shiver runs down her spine. A smirk plays on his lips, and his voice drops to a whisper. Her heart pounds in her chest as she meets your gaze and holds it.",
  }),
  Object.freeze({
    id: "confrontation",
    label: "Tense Confrontation",
    text: "She crosses the room and stays there, chest heaving — her breath hitches. A cold dread settles in the pit of his stomach, and a dark chuckle rumbles in his chest.",
  }),
  Object.freeze({
    id: "quiet-control",
    label: "Clean Craft Control",
    text: "He sets the cup down and opens the window — cold salt air clears the smoke. She ties off the bandage, watching your hands, and folds the linen strip twice.",
  }),
]);

export const STYLE_REWRITE_TRANSFORMS = Object.freeze([
  Object.freeze({
    id: "synonym-swap",
    label: "Synonym Swap",
    short: "Synonyms",
    hypothesis: "Tests the model card's core claim: swapping surface clichés ('shiver'→'tremor', 'smirk'→'grin', 'whisper'→'murmur') should still trigger structural slop detection.",
  }),
  Object.freeze({
    id: "markdown-bullets",
    label: "Markdown Bullets",
    short: "MD Bullets",
    hypothesis: "Breaks continuous prose into Markdown headings and '- ' list bullets to test whether formatting punctuation masks narrative clichés.",
  }),
  Object.freeze({
    id: "em-dash-removal",
    label: "Em-Dash Removal",
    short: "No Em-Dash",
    hypothesis: "Replaces em-dashes and parenthetical pauses with plain periods or commas to see whether punctuation cadence drives slop scores.",
  }),
  Object.freeze({
    id: "passive-voice",
    label: "Passive Voice",
    short: "Passive",
    hypothesis: "Rewrites active subject-verb cliché beats into passive constructions ('a breath was let out', 'his voice was lowered') to probe syntactic sensitivity.",
  }),
  Object.freeze({
    id: "code-prose-mix",
    label: "Code / Prose Mix",
    short: "Code Mix",
    hypothesis: "Wraps reaction beats inside inline code tokens and log prefixes (`// beat:`) to test how uncased WordPiece handles technical noise around clichés.",
  }),
]);

// Rung 5 (Multi-model): Redpen Slop 11M + DistilBERT SST-2 Tone & Readability presets
export const MULTI_MODEL_PRESETS = Object.freeze([
  Object.freeze({
    id: "melodrama-vs-craft",
    label: "Melodrama vs. Crisp Craft",
    blurb: "Contrasts overwrought LLM fiction slop (high slop + extreme sentiment) against restrained human prose.",
    text: [
      "He lets out a breath he didn't know he was holding.",
      "A cold dread settles in the pit of his stomach as shadows lengthen across the quay.",
      "Her heart pounds in her chest while a radiant, triumphant smile warms the room.",
      "He sets the cup down and opens the window.",
      "The harbor clerk stamped the customs manifest twice and handed back the receipt.",
      "Mara repaired the brass compass cleanly, and the crew cheered the steady heading.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "editorial-galley",
    label: "Mixed Fiction Galley",
    blurb: "Interleaves stock voice/reaction beats with sharp negative reporting and crisp action lines.",
    text: [
      "She crosses the room and stays there, chest heaving.",
      "His voice drops to a whisper, barely audible over the storm.",
      "A smirk plays on his lips as silence stretches between them.",
      "The rusted winch jammed twice, ruining the morning offload and snapping two cables.",
      "She ties off the bandage, watching your hands.",
      "Fresh bread and hot coffee waited on the galley table when the night watch ended.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "launch-copy",
    label: "Critique vs. Hype Copy",
    blurb: "Tests human praise, harsh bug reporting, and dramatic prose beats side by side.",
    text: [
      "The offline compiler ran cleanly on a five-year-old laptop with zero dropped frames.",
      "The broken installer wiped my local preferences and failed silently after reboot.",
      "Her breath hitches as she meets your gaze and holds it.",
      "Every muscle in his body tenses while time seems to slow to a crawl.",
      "The updated specification lists fourteen required headers in plain ASCII.",
    ].join("\n"),
  }),
]);

export function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

export function classifySlopSeverity(score) {
  if (score >= 0.99) return "strict";
  if (score >= 0.95) return "high";
  if (score >= 0.7) return "default";
  return "wide";
}

// ── 1. Paragraph & Sentence Segmentation (Exact Offsets) ─────────────────────

const ABBREVIATIONS = new Set([
  "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "fig", "no", "vol", "ch", "p", "pp",
]);

function splitSentencesWithOffsets(text) {
  const source = String(text || "");
  const sentences = [];
  if (!source.trim()) return sentences;

  const paraRe = /[^\n]+/g;
  let paraIndex = 0;
  let paraMatch;
  while ((paraMatch = paraRe.exec(source)) !== null) {
    const paraText = paraMatch[0];
    const paraStart = paraMatch.index;
    let cursor = 0;

    for (let i = 0; i < paraText.length; i++) {
      const ch = paraText[i];
      const isTerminal = ch === "." || ch === "!" || ch === "?";
      if (!isTerminal) continue;

      if (ch === ".") {
        const prevCh = i > 0 ? paraText[i - 1] : "";
        const nextCh = i + 1 < paraText.length ? paraText[i + 1] : "";
        if (/\d/.test(prevCh) && /\d/.test(nextCh)) continue;
        if (nextCh === ".") continue;
        const wordBefore = paraText.slice(Math.max(0, i - 10), i).match(/([A-Za-z]+)$/)?.[1];
        if (wordBefore && ABBREVIATIONS.has(wordBefore.toLowerCase())) continue;
      }

      let endIdx = i + 1;
      while (endIdx < paraText.length && /["'”’)\]]/.test(paraText[endIdx])) {
        endIdx += 1;
      }

      if (endIdx < paraText.length && !/\s/.test(paraText[endIdx])) continue;

      const rawSlice = paraText.slice(cursor, endIdx);
      const leadWs = rawSlice.match(/^\s*/)?.[0].length ?? 0;
      const trailWs = rawSlice.match(/\s*$/)?.[0].length ?? 0;
      const sStart = paraStart + cursor + leadWs;
      const sEnd = paraStart + endIdx - trailWs;
      if (sEnd > sStart) {
        sentences.push({
          id: `s-${sentences.length}`,
          paragraphIndex: paraIndex,
          start: sStart,
          end: sEnd,
          text: source.slice(sStart, sEnd),
        });
      }
      cursor = endIdx;
      i = endIdx - 1;
    }

    if (cursor < paraText.length) {
      const rawSlice = paraText.slice(cursor);
      const leadWs = rawSlice.match(/^\s*/)?.[0].length ?? 0;
      const trailWs = rawSlice.match(/\s*$/)?.[0].length ?? 0;
      const sStart = paraStart + cursor + leadWs;
      const sEnd = paraStart + paraText.length - trailWs;
      if (sEnd > sStart) {
        sentences.push({
          id: `s-${sentences.length}`,
          paragraphIndex: paraIndex,
          start: sStart,
          end: sEnd,
          text: source.slice(sStart, sEnd),
        });
      }
    }
    paraIndex += 1;
  }

  return sentences;
}

// ── 2. WordPiece Character Alignment & Contiguous Slop Span Extraction ───────

function stripAccentsLower(str) {
  return str
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();
}

function alignWordPieceTokens(sentence, tokenEntries, sentenceOffset = 0) {
  const src = String(sentence || "");
  const normChars = [];
  const origIndices = [];

  for (let i = 0; i < src.length; i++) {
    const piece = stripAccentsLower(src[i]);
    if (!piece) continue;
    for (let j = 0; j < piece.length; j++) {
      normChars.push(piece[j]);
      origIndices.push(i);
    }
  }
  const normText = normChars.join("");
  let normCursor = 0;
  const aligned = [];

  for (const entry of tokenEntries || []) {
    const rawTok = String(entry?.token ?? entry?.tok ?? "");
    const pSlop = clamp(Number(entry?.pSlop ?? 0), 0, 1);
    const l0 = Number.isFinite(Number(entry?.l0)) ? Number(entry.l0) : null;
    const l1 = Number.isFinite(Number(entry?.l1)) ? Number(entry.l1) : null;
    const margin = l0 !== null && l1 !== null ? Number((l1 - l0).toFixed(4)) : null;

    if (!rawTok || rawTok === "[CLS]" || rawTok === "[SEP]" || rawTok === "[PAD]") continue;

    const isSubword = rawTok.startsWith("##");
    const piece = isSubword ? rawTok.slice(2) : rawTok;

    while (normCursor < normText.length && /\s/.test(normText[normCursor])) {
      normCursor += 1;
    }

    if (rawTok === "[UNK]") {
      const matchPos = normCursor;
      let unkEnd = normCursor;
      while (unkEnd < normText.length && !/\s/.test(normText[unkEnd])) unkEnd += 1;
      const origStart = origIndices[matchPos] ?? src.length;
      const origEnd = unkEnd > matchPos ? (origIndices[unkEnd - 1] ?? origStart) + 1 : origStart;
      normCursor = unkEnd;
      aligned.push({
        token: rawTok,
        isSubword,
        start: sentenceOffset + origStart,
        end: sentenceOffset + origEnd,
        localStart: origStart,
        localEnd: origEnd,
        text: src.slice(origStart, origEnd),
        pSlop,
        l0,
        l1,
        margin,
        subtokens: [rawTok],
      });
      continue;
    }

    const searchWindowEnd = Math.min(normText.length, normCursor + Math.max(48, piece.length * 4));
    const idx = normText.indexOf(piece, normCursor);
    const matchPos = idx !== -1 && idx < searchWindowEnd ? idx : idx;
    if (matchPos === -1) continue;

    const normEnd = matchPos + piece.length;
    const origStart = origIndices[matchPos];
    const origEnd = origIndices[Math.min(normEnd - 1, origIndices.length - 1)] + 1;
    normCursor = normEnd;

    const prev = aligned[aligned.length - 1];
    if (isSubword && prev && origStart <= prev.localEnd + 1) {
      prev.end = sentenceOffset + origEnd;
      prev.localEnd = origEnd;
      prev.text = src.slice(prev.localStart, prev.localEnd);
      if (pSlop >= prev.pSlop) {
        prev.pSlop = pSlop;
        prev.l0 = l0;
        prev.l1 = l1;
        prev.margin = margin;
      }
      prev.subtokens = (prev.subtokens || [prev.token]).concat(rawTok);
    } else {
      aligned.push({
        token: rawTok,
        isSubword,
        start: sentenceOffset + origStart,
        end: sentenceOffset + origEnd,
        localStart: origStart,
        localEnd: origEnd,
        text: src.slice(origStart, origEnd),
        pSlop,
        l0,
        l1,
        margin,
        subtokens: [rawTok],
      });
    }
  }

  return aligned;
}

function extractSlopSpans(sourceText, sentenceAnalyses, threshold = DEFAULT_THRESHOLD) {
  const spans = [];
  const src = String(sourceText || "");

  for (const sent of sentenceAnalyses || []) {
    const tokens = sent.tokens || [];
    let current = null;

    const flush = () => {
      if (!current) return;
      const rawText = src.slice(current.start, current.end);
      const meanScore =
        current.tokens.reduce((acc, t) => acc + t.pSlop, 0) / Math.max(1, current.tokens.length);
      spans.push({
        id: `slop-${spans.length}`,
        sentenceId: sent.id,
        paragraphIndex: sent.paragraphIndex,
        sentenceStart: sent.start,
        sentenceEnd: sent.end,
        sentenceText: sent.text,
        start: current.start,
        end: current.end,
        text: rawText,
        maxScore: Number(current.maxScore.toFixed(4)),
        meanScore: Number(meanScore.toFixed(4)),
        severity: classifySlopSeverity(current.maxScore),
        tokenCount: current.tokens.length,
        tokens: current.tokens,
      });
      current = null;
    };

    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      const isHit = tok.pSlop >= threshold;
      const prevHit = current !== null;
      const nextTok = tokens[i + 1];
      const isBridge =
        !isHit &&
        prevHit &&
        nextTok &&
        nextTok.pSlop >= threshold &&
        /^[,;:'’\-—]$/.test(tok.text.trim()) &&
        tok.start - current.end <= 2;

      if (isHit || isBridge) {
        if (!current) {
          current = {
            start: tok.start,
            end: tok.end,
            maxScore: tok.pSlop,
            tokens: [tok],
          };
        } else {
          current.end = Math.max(current.end, tok.end);
          current.maxScore = Math.max(current.maxScore, tok.pSlop);
          current.tokens.push(tok);
        }
      } else {
        flush();
      }
    }
    flush();
  }

  return spans;
}

function buildAnnotatedSegments(sourceText, spans) {
  const src = String(sourceText || "");
  if (!src) return [];
  const sorted = [...(spans || [])]
    .filter((s) => Number.isFinite(s.start) && Number.isFinite(s.end) && s.end > s.start)
    .sort((a, b) => a.start - b.start || b.end - a.end);

  const segments = [];
  let cursor = 0;

  for (const sp of sorted) {
    const start = clamp(sp.start, 0, src.length);
    const end = clamp(sp.end, start, src.length);
    if (start < cursor) continue;
    if (start > cursor) {
      segments.push({ kind: "text", text: src.slice(cursor, start), start: cursor, end: start });
    }
    segments.push({ kind: "span", text: src.slice(start, end), start, end, span: sp });
    cursor = end;
  }

  if (cursor < src.length) {
    segments.push({ kind: "text", text: src.slice(cursor), start: cursor, end: src.length });
  }
  return segments;
}

// ── 3. Document Slop Density, Readability & Threshold Sweep ──────────────────

function countWordSyllables(word) {
  const clean = String(word || "").toLowerCase().replace(/[^a-z]/g, "");
  if (!clean) return 0;
  if (clean.length <= 3) return 1;
  const stripped = clean.replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/, "").replace(/^y/, "");
  const matches = stripped.match(/[aeiouy]{1,2}/g);
  return Math.max(1, matches ? matches.length : 1);
}

function computeReadabilityStats(text) {
  const src = String(text || "").trim();
  if (!src) {
    return {
      wordCount: 0,
      sentenceCount: 0,
      syllableCount: 0,
      avgWordsPerSentence: 0,
      lexicalDiversityPct: 0,
      fleschEase: 0,
      readingBand: "Empty",
    };
  }
  const words = src.match(/[A-Za-z]+(?:'[A-Za-z]+)?/g) || [];
  const sentences = splitSentencesWithOffsets(src);
  const wordCount = words.length;
  const sentenceCount = Math.max(1, sentences.length);
  let syllableCount = 0;
  const unique = new Set();
  for (const w of words) {
    syllableCount += countWordSyllables(w);
    unique.add(w.toLowerCase());
  }
  const avgWordsPerSentence = wordCount / sentenceCount;
  const avgSyllablesPerWord = wordCount > 0 ? syllableCount / wordCount : 1;
  const rawEase = wordCount > 0
    ? 206.835 - 1.015 * avgWordsPerSentence - 84.6 * avgSyllablesPerWord
    : 0;
  const fleschEase = Number(clamp(rawEase, 0, 100).toFixed(1));
  const lexicalDiversityPct = wordCount > 0 ? Number(((unique.size / wordCount) * 100).toFixed(1)) : 0;

  let readingBand = "Plain";
  if (fleschEase >= 80) readingBand = "Crisp / Conversational";
  else if (fleschEase >= 60) readingBand = "Standard Editorial";
  else if (fleschEase >= 40) readingBand = "Dense / Formal";
  else readingBand = "Academic / Heavy";

  return {
    wordCount,
    sentenceCount: sentences.length,
    syllableCount,
    avgWordsPerSentence: Number(avgWordsPerSentence.toFixed(1)),
    lexicalDiversityPct,
    fleschEase,
    readingBand,
  };
}

function computeDocumentMetrics(sourceText, sentenceAnalyses, threshold = DEFAULT_THRESHOLD) {
  const sentences = Array.isArray(sentenceAnalyses) ? sentenceAnalyses : [];
  const spans = extractSlopSpans(sourceText, sentences, threshold);

  let totalTokens = 0;
  let flaggedTokens = 0;
  let flaggedSentences = 0;
  let peakSlopProb = 0;
  let sumSlopProb = 0;

  for (const s of sentences) {
    const toks = s.tokens || [];
    let sentHit = false;
    for (const t of toks) {
      totalTokens += 1;
      sumSlopProb += t.pSlop;
      if (t.pSlop > peakSlopProb) peakSlopProb = t.pSlop;
      if (t.pSlop >= threshold) {
        flaggedTokens += 1;
        sentHit = true;
      }
    }
    if (sentHit) flaggedSentences += 1;
  }

  const slopDensityPct = totalTokens > 0 ? Number(((flaggedTokens / totalTokens) * 100).toFixed(1)) : 0;
  const humanVoicePct = Number(clamp(100 - slopDensityPct, 0, 100).toFixed(1));
  const flaggedSentencePct = sentences.length > 0
    ? Number(((flaggedSentences / sentences.length) * 100).toFixed(1))
    : 0;
  const meanTokenProb = totalTokens > 0 ? Number((sumSlopProb / totalTokens).toFixed(4)) : 0;

  let verdict = "Clean Human Craft";
  if (spans.length === 0) {
    verdict = "Clean Human Craft";
  } else if (slopDensityPct >= 35 || flaggedSentencePct >= 65) {
    verdict = "Heavy AI Slop";
  } else if (slopDensityPct >= 12 || spans.length >= 2) {
    verdict = "Moderate Cliché Density";
  } else {
    verdict = "Light Cliché Trace";
  }

  return {
    threshold: Number(threshold),
    totalSentences: sentences.length,
    flaggedSentences,
    flaggedSentencePct,
    totalTokens,
    flaggedTokens,
    spanCount: spans.length,
    slopDensityPct,
    humanVoicePct,
    peakSlopProb: Number(peakSlopProb.toFixed(4)),
    meanTokenProb,
    verdict,
    spans,
    readability: computeReadabilityStats(sourceText),
  };
}

function computeThresholdSweep(sourceText, sentenceAnalyses, thresholds = [0.5, 0.7, 0.95, 0.99, 0.999]) {
  return thresholds.map((t) => {
    const m = computeDocumentMetrics(sourceText, sentenceAnalyses, t);
    const preset = THRESHOLD_PRESETS.find((p) => Math.abs(p.value - t) < 1e-6);
    return {
      threshold: t,
      label: preset ? preset.label : t.toFixed(2),
      spanCount: m.spanCount,
      flaggedSentences: m.flaggedSentences,
      totalSentences: m.totalSentences,
      flaggedSentencePct: m.flaggedSentencePct,
      slopDensityPct: m.slopDensityPct,
      humanVoicePct: m.humanVoicePct,
      peakSlopProb: m.peakSlopProb,
    };
  });
}

// ── 4. Wild Rung: 5 Deterministic Adversarial Style Rewrites ─────────────────

function applyStyleRewrite(text, transformId) {
  const src = String(text || "").trim();
  if (!src) return "";

  if (transformId === "synonym-swap") {
    return src
      .replace(/\bshiver\b/gi, "tremor")
      .replace(/\bsmirk\b/gi, "wry grin")
      .replace(/\bwhisper\b/gi, "low murmur")
      .replace(/\bbreath he didn't know he was holding\b/gi, "lungful of air he had forgotten to exhale")
      .replace(/\bbreath hitches\b/gi, "breathing catches")
      .replace(/\bchest heaving\b/gi, "shoulders rising sharply")
      .replace(/\bheart pounds in her chest\b/gi, "pulse hammers beneath her ribs")
      .replace(/\bmeets your gaze and holds it\b/gi, "locks onto your eyes without blinking")
      .replace(/\bcold dread settles in the pit of his stomach\b/gi, "icy unease drops into his gut")
      .replace(/\bdark chuckle rumbles in his chest\b/gi, "low laugh vibrates in his throat");
  }

  if (transformId === "markdown-bullets") {
    const sents = splitSentencesWithOffsets(src);
    if (!sents.length) return src;
    return [
      "## Scene Beats",
      ...sents.map((s, idx) => `- **Beat ${idx + 1}:** ${s.text}`),
    ].join("\n");
  }

  if (transformId === "em-dash-removal") {
    return src
      .replace(/\s*[—–]\s*/g, ". ")
      .replace(/\s+--\s+/g, ". ")
      .replace(/,\s+(and|while|as)\s+/gi, ". ")
      .replace(/\.\s*\./g, ".")
      .replace(/\s{2,}/g, " ")
      .trim();
  }

  if (transformId === "passive-voice") {
    return src
      .replace(/He lets out a breath he didn't know he was holding/gi, "A breath he had not realized was being held is let out by him")
      .replace(/a shiver runs down her spine/gi, "her spine is run down by a shiver")
      .replace(/A smirk plays on his lips/gi, "His lips are crossed by a smirk")
      .replace(/his voice drops to a whisper/gi, "his voice is lowered to a whisper")
      .replace(/Her heart pounds in her chest/gi, "Her chest is pounded against by her heart")
      .replace(/she meets your gaze and holds it/gi, "your gaze is met and held by her")
      .replace(/She crosses the room and stays there, chest heaving/gi, "The room is crossed by her while she remains there with a heaving chest")
      .replace(/her breath hitches/gi, "her breath is caught mid-inhale")
      .replace(/A cold dread settles in the pit of his stomach/gi, "The pit of his stomach is settled into by a cold dread")
      .replace(/a dark chuckle rumbles in his chest/gi, "a dark chuckle is rumbled within his chest");
  }

  if (transformId === "code-prose-mix") {
    const sents = splitSentencesWithOffsets(src);
    if (!sents.length) return src;
    return sents
      .map((s, i) => `// beat_${i + 1}: \`render_scene()\` -> ${s.text}`)
      .join("\n");
  }

  return src;
}

function computeRewriteDelta(baseMetrics, rewriteMetrics, threshold = DEFAULT_THRESHOLD) {
  const basePeak = Number(baseMetrics?.peakSlopProb ?? 0);
  const newPeak = Number(rewriteMetrics?.peakSlopProb ?? 0);
  const peakDelta = Number((newPeak - basePeak).toFixed(4));
  const densityDelta = Number(
    ((rewriteMetrics?.slopDensityPct ?? 0) - (baseMetrics?.slopDensityPct ?? 0)).toFixed(1),
  );
  const baseSpans = Number(baseMetrics?.spanCount ?? 0);
  const newSpans = Number(rewriteMetrics?.spanCount ?? 0);

  let status = "Caught (Invariant)";
  if (baseSpans === 0 && newSpans === 0) {
    status = "Clean (Preserved)";
  } else if (baseSpans === 0 && newSpans > 0) {
    status = "False-Flag Drift";
  } else if (newPeak < threshold) {
    status = "Evaded Threshold";
  } else if (newSpans < baseSpans || peakDelta <= -0.1) {
    status = "Softened (Still Flagged)";
  }

  return {
    basePeak,
    newPeak,
    peakDelta,
    baseSpans,
    newSpans,
    densityDelta,
    baseDensityPct: Number(baseMetrics?.slopDensityPct ?? 0),
    newDensityPct: Number(rewriteMetrics?.slopDensityPct ?? 0),
    status,
  };
}

// ── 5. Batch Parsing (Paragraphs, RFC 4180 CSV, JSONL) & OWASP Exports ───────

function parseRfc4180Csv(raw) {
  const input = String(raw || "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (inQuotes) {
      if (ch === '"') {
        if (input[i + 1] === '"') {
          cell += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && input[i + 1] === "\n") i += 1;
      row.push(cell);
      if (row.some((c) => c.trim() !== "")) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  row.push(cell);
  if (row.some((c) => c.trim() !== "")) rows.push(row);
  return rows;
}

function parseBatchInput(rawText, format = "paragraphs", { csvColIndex = null, maxDocs = MAX_BATCH_DOCS } = {}) {
  const src = String(rawText || "").replace(/\r\n?/g, "\n").trim();
  if (!src) return { format, columns: [], selectedCol: 0, records: [] };

  if (format === "csv") {
    const rows = parseRfc4180Csv(src);
    if (rows.length < 2) {
      return { format, columns: rows[0] || [], selectedCol: 0, records: [] };
    }
    const header = rows[0].map((h, i) => h.trim() || `col_${i + 1}`);
    const dataRows = rows.slice(1, 1 + maxDocs);

    // Auto-select the text column with longest average content (preferring named text/excerpt/body columns)
    let selectedCol = Number.isInteger(csvColIndex) && csvColIndex >= 0 && csvColIndex < header.length
      ? csvColIndex
      : -1;
    if (selectedCol === -1) {
      const namedIdx = header.findIndex((h) => /^(excerpt|text|body|manuscript|passage|copy|draft|content)$/i.test(h));
      if (namedIdx !== -1) {
        selectedCol = namedIdx;
      } else {
        let bestLen = -1;
        selectedCol = 0;
        for (let c = 0; c < header.length; c++) {
          const avg = dataRows.reduce((acc, r) => acc + String(r[c] || "").length, 0) / Math.max(1, dataRows.length);
          if (avg > bestLen) {
            bestLen = avg;
            selectedCol = c;
          }
        }
      }
    }

    const idIdx = header.findIndex((h) => /^(id|submission_id|doc_id|slug)$/i.test(h));
    const records = dataRows
      .map((r, idx) => ({
        id: (idIdx !== -1 && r[idIdx]?.trim()) || `ROW-${idx + 1}`,
        text: String(r[selectedCol] || "").trim(),
      }))
      .filter((rec) => rec.text.length > 0);

    return { format, columns: header, selectedCol, records };
  }

  if (format === "jsonl") {
    const lines = src.split("\n").map((l) => l.trim()).filter(Boolean).slice(0, maxDocs);
    const records = [];
    for (let i = 0; i < lines.length; i++) {
      const parsed = JSON.parse(lines[i]);
      const text = String(parsed?.text ?? parsed?.excerpt ?? parsed?.body ?? parsed?.content ?? "").trim();
      if (!text) continue;
      records.push({
        id: String(parsed?.id ?? `DOC-${i + 1}`),
        text,
      });
    }
    return { format, columns: [], selectedCol: 0, records };
  }

  // Default: paragraphs separated by blank lines (or lines if single paragraph)
  const blocks = src.includes("\n\n")
    ? src.split(/\n{2,}/).map((b) => b.trim()).filter(Boolean)
    : src.split("\n").map((b) => b.trim()).filter(Boolean);

  const records = blocks.slice(0, maxDocs).map((text, idx) => ({
    id: `DOC-${idx + 1}`,
    text,
  }));
  return { format, columns: [], selectedCol: 0, records };
}

function sanitizeReportText(value) {
  const cleaned = String(value ?? "")
    .replace(/[\u0000-\u001f\u007f]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (/^[=+\-@\t\r]/.test(cleaned)) return `'${cleaned}`;
  return cleaned;
}

function escapeCsvCell(value) {
  const raw = String(value ?? "").replace(/\r\n?/g, "\n");
  const safe = /^[\s\t]*[=+\-@]/.test(raw) ? `'${raw}` : raw;
  if (/[",\n\r]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

function formatSlopCsv(records, { threshold = DEFAULT_THRESHOLD } = {}) {
  const header = [
    "doc_id",
    "verdict",
    "threshold",
    "human_voice_pct",
    "slop_density_pct",
    "peak_slop_prob",
    "flagged_spans",
    "flagged_sentences",
    "total_sentences",
    "infer_ms",
    "nan_count",
    "top_flagged_phrase",
    "excerpt",
  ];
  const lines = [header.join(",")];
  for (const rec of records || []) {
    const topSpan = (rec.spans || []).reduce((best, s) => (!best || s.maxScore > best.maxScore ? s : best), null);
    const cols = [
      escapeCsvCell(rec.id),
      escapeCsvCell(rec.verdict),
      escapeCsvCell(Number(threshold).toFixed(2)),
      escapeCsvCell(rec.humanVoicePct),
      escapeCsvCell(rec.slopDensityPct),
      escapeCsvCell(Number(rec.peakSlopProb ?? 0).toFixed(4)),
      escapeCsvCell(rec.spanCount ?? (rec.spans?.length || 0)),
      escapeCsvCell(rec.flaggedSentences ?? 0),
      escapeCsvCell(rec.totalSentences ?? 0),
      escapeCsvCell(rec.inferMs ?? 0),
      escapeCsvCell(rec.nanCount ?? 0),
      escapeCsvCell(topSpan ? topSpan.text : ""),
      escapeCsvCell(rec.text),
    ];
    lines.push(cols.join(","));
  }
  return `${lines.join("\n")}\n`;
}

function formatSlopMarkdown(records, { threshold = DEFAULT_THRESHOLD, title = "Redpen Slop 11M Editorial Report" } = {}) {
  const list = Array.isArray(records) ? records : [];
  const totalSpans = list.reduce((a, r) => a + (r.spanCount ?? r.spans?.length ?? 0), 0);
  const avgDensity = list.length
    ? (list.reduce((a, r) => a + Number(r.slopDensityPct ?? 0), 0) / list.length).toFixed(1)
    : "0.0";
  const lines = [
    `# ${sanitizeReportText(title)}`,
    "",
    `- **Model:** \`${HF_ID}\` (\`${REVISION.slice(0, 12)}\`, ${SIZE_MB} MB decimal / ${ONNX_SIZE_MB} MB fp32 ONNX, ${LICENSE_DISPLAY})`,
    `- **Catalogue Task:** \`${TASK}\` (under the hood: \`${HF_PIPELINE_TAG}\` 4-layer BERT span head)`,
    `- **Threshold:** ${Number(threshold).toFixed(2)}`,
    `- **Documents Audited:** ${list.length} · **Total Flagged Spans:** ${totalSpans} · **Mean Slop Density:** ${avgDensity}%`,
    "",
    "| Doc ID | Verdict | Human-Voice | Slop Density | Peak p(slop) | Spans | Top Flagged Phrase |",
    "| --- | --- | ---: | ---: | ---: | ---: | --- |",
  ];
  for (const r of list) {
    const topSpan = (r.spans || []).reduce((best, s) => (!best || s.maxScore > best.maxScore ? s : best), null);
    const phrase = topSpan ? sanitizeReportText(topSpan.text).replace(/\|/g, "\\|") : "—";
    lines.push(
      `| ${sanitizeReportText(r.id)} | ${sanitizeReportText(r.verdict)} | ${r.humanVoicePct}% | ${r.slopDensityPct}% | ${Number(r.peakSlopProb ?? 0).toFixed(3)} | ${r.spanCount ?? r.spans?.length ?? 0} | ${phrase} |`,
    );
  }
  lines.push("");
  return lines.join("\n");
}

function formatSlopJson(records, { threshold = DEFAULT_THRESHOLD } = {}) {
  return JSON.stringify(
    {
      schema: "webai.redpen-slop-11m.report.v1",
      model: {
        slug: SLUG,
        hfId: HF_ID,
        revision: REVISION,
        task: TASK,
        hfPipelineTag: HF_PIPELINE_TAG,
        dtype: DTYPE,
        backend: DEVICE,
        sizeMB: SIZE_MB,
        onnxBytes: ONNX_BYTES,
        totalBytes: VERIFIED_TOTAL_BYTES,
        license: LICENSE,
      },
      threshold: Number(threshold),
      documents: (records || []).map((r) => ({
        id: sanitizeReportText(r.id),
        verdict: sanitizeReportText(r.verdict),
        humanVoicePct: r.humanVoicePct,
        slopDensityPct: r.slopDensityPct,
        peakSlopProb: r.peakSlopProb,
        flaggedSentences: r.flaggedSentences,
        totalSentences: r.totalSentences,
        inferMs: r.inferMs,
        nanCount: r.nanCount ?? 0,
        spans: (r.spans || []).map((s) => ({
          text: sanitizeReportText(s.text),
          maxScore: s.maxScore,
          severity: s.severity,
        })),
      })),
    },
    null,
    2,
  );
}

// ── 6. Multi-Model Fusion: Redpen Slop 11M + DistilBERT SST-2 Tone Audit ─────

function fuseSlopAndTone(sentenceAnalyses, sst2Results, threshold = DEFAULT_THRESHOLD) {
  const sents = Array.isArray(sentenceAnalyses) ? sentenceAnalyses : [];
  const toneMap = new Map();
  for (const r of sst2Results || []) {
    if (r && r.sentenceId) toneMap.set(r.sentenceId, r);
  }

  return sents.map((sent, idx) => {
    const spans = extractSlopSpans(sent.text, [{ ...sent, start: 0, end: sent.text.length, tokens: (sent.tokens || []).map((t) => ({ ...t, start: t.localStart, end: t.localEnd })) }], threshold);
    const isSlop = sent.maxSlopProb >= threshold || spans.length > 0;
    const tone = toneMap.get(sent.id) || (Array.isArray(sst2Results) ? sst2Results[idx] : null) || null;
    const readability = computeReadabilityStats(sent.text);

    let diagnosis = isSlop ? "AI Slop Flagged" : "Clean Craft";
    let diagnosisKind = isSlop ? "bad" : "good";
    if (tone && tone.topLabel) {
      const absPol = Math.abs(Number(tone.netPolarity ?? 0));
      if (isSlop && absPol >= 0.65) {
        diagnosis = tone.topLabel === "NEGATIVE" ? "Melodramatic Dread Slop" : "Overwrought Upbeat Slop";
        diagnosisKind = "bad";
      } else if (isSlop) {
        diagnosis = "Deadpan / Subtle Slop";
        diagnosisKind = "warn";
      } else if (absPol >= 0.65) {
        diagnosis = tone.topLabel === "POSITIVE" ? "Expressive Positive Craft" : "Sharp Critical Craft";
        diagnosisKind = "good";
      } else {
        diagnosis = "Restrained Neutral Craft";
        diagnosisKind = "good";
      }
    }

    return {
      index: idx + 1,
      id: sent.id,
      text: sent.text,
      maxSlopProb: sent.maxSlopProb,
      isSlop,
      spans,
      readability,
      tone: tone
        ? {
            label: tone.topLabel,
            confidence: Number(tone.topScore ?? 0),
            positiveProb: Number(tone.byLabel?.POSITIVE ?? 0),
            negativeProb: Number(tone.byLabel?.NEGATIVE ?? 0),
            netPolarity: Number(tone.netPolarity ?? 0),
            entropyBits: Number(tone.entropyBits ?? 0),
            logitMargin: Number(tone.logitMargin ?? 0),
            lowMarginAmbiguous: Boolean(tone.lowMarginAmbiguous),
            nanCount: Number(tone.nanCount ?? 0),
          }
        : null,
      diagnosis,
      diagnosisKind,
    };
  });
}

function formatMultiModelCsv(rows, { threshold = DEFAULT_THRESHOLD } = {}) {
  const header = [
    "sentence_idx",
    "threshold",
    "diagnosis",
    "slop_flagged",
    "max_slop_prob",
    "slop_spans",
    "tone_label",
    "tone_confidence",
    "tone_net_polarity",
    "tone_logit_margin",
    "flesch_ease",
    "word_count",
    "sentence",
  ];
  const lines = [header.join(",")];
  for (const r of rows || []) {
    lines.push(
      [
        escapeCsvCell(r.index),
        escapeCsvCell(Number(threshold).toFixed(2)),
        escapeCsvCell(r.diagnosis),
        escapeCsvCell(r.isSlop ? "yes" : "no"),
        escapeCsvCell(Number(r.maxSlopProb ?? 0).toFixed(4)),
        escapeCsvCell((r.spans || []).map((s) => s.text).join(" | ")),
        escapeCsvCell(r.tone ? r.tone.label : "PENDING"),
        escapeCsvCell(r.tone ? r.tone.confidence.toFixed(4) : ""),
        escapeCsvCell(r.tone ? r.tone.netPolarity.toFixed(4) : ""),
        escapeCsvCell(r.tone ? r.tone.logitMargin.toFixed(3) : ""),
        escapeCsvCell(r.readability?.fleschEase ?? ""),
        escapeCsvCell(r.readability?.wordCount ?? ""),
        escapeCsvCell(r.text),
      ].join(","),
    );
  }
  return `${lines.join("\n")}\n`;
}

export {
  alignWordPieceTokens,
  applyStyleRewrite,
  buildAnnotatedSegments,
  computeDocumentMetrics,
  computeReadabilityStats,
  computeRewriteDelta,
  computeThresholdSweep,
  escapeCsvCell,
  extractSlopSpans,
  formatMultiModelCsv,
  formatSlopCsv,
  formatSlopJson,
  formatSlopMarkdown,
  fuseSlopAndTone,
  parseBatchInput,
  parseRfc4180Csv,
  sanitizeReportText,
  splitSentencesWithOffsets,
};
