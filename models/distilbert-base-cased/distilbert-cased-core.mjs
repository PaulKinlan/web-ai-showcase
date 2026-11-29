// Pure, browser-free domain logic, cased English WordPiece presets, ## continuation &
// capitalization-sensitivity diagnostics, 6-layer vs 12-layer architecture trade-off metrics,
// domain/casing fertility metrics, raw logit & full-vocab entropy, occupational pronoun log-odds,
// RFC 4180 ragged-safe CSV + JSON/TXT batch parsers, OWASP formula-safe CSV + Markdown exports,
// and Stage 2 SST-2 Sentiment Polarity Audit helpers for distilbert/distilbert-base-cased
// (loaded via Xenova/distilbert-base-cased, 67.20 MB WASM q8 download, Apache-2.0 license).

export const UPSTREAM_MODEL_ID = "distilbert/distilbert-base-cased";
export const ONNX_MODEL_ID = "Xenova/distilbert-base-cased";
export const MODEL_LICENSE = "apache-2.0";
export const MODEL_LICENSE_LABEL = "Apache-2.0";
export const PIPELINE_TASK = "fill-mask";
export const WASM_DTYPE = "q8";
export const ONNX_SIZE_BYTES = 66_532_555; // onnx/model_quantized.onnx (?blobs=true)
export const TOKENIZER_SIZE_BYTES = 668_923; // tokenizer.json (?blobs=true)
export const CONFIG_SIZE_BYTES = 996; // config.json (550) + tokenizer_config.json (321) + special_tokens_map.json (125)
export const TOTAL_SIZE_BYTES = 67_202_474; // 66,532,555 + 668,923 + 996
export const ONNX_SIZE_MB = 66.53;
export const WASM_SIZE_MB = 67.20;
export const MAX_SEQ_LEN = 512;
export const VOCAB_SIZE = 28_996;
export const TOTAL_PARAMS_M = 65;
export const NUM_LAYERS = 6;
export const HIDDEN_SIZE = 768;
export const INTERMEDIATE_SIZE = 3072;
export const NUM_HEADS = 12;
export const DO_LOWER_CASE = false;
export const MASK_TOKEN = "[MASK]";
export const MASK_TOKEN_ID = 103;
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;
export const UNK_TOKEN_ID = 100;
export const PAD_TOKEN_ID = 0;
export const MAX_BATCH_ROWS = 60;

// 12-layer teacher reference constants (google-bert/bert-base-cased / Xenova/bert-base-cased).
export const TEACHER_MODEL_ID = "google-bert/bert-base-cased";
export const TEACHER_LAYERS = 12;
export const TEACHER_PARAMS_M = 109;
export const TEACHER_SIZE_MB = 110.34;

// Stage 2 sibling model: SST-2 binary sentiment classifier (reusing ../distilbert-base-uncased-finetuned-sst-2-english/worker.js).
export const STAGE2_UPSTREAM_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_MODEL_ID = "Xenova/distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_DTYPE = "q8";
export const STAGE2_ONNX_MB = 67.58;
export const STAGE2_SIZE_MB = 68.29;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_SIZE_MB = 135.49; // 67.20 + 68.29

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "28,996 Cased WordPiece",
    detail:
      "English cased WordPiece vocabulary (do_lower_case: false, ## continuations, [MASK] ID 103, [UNK] ID 100).",
  },
  {
    label: "6-Layer DistilBERT",
    detail:
      "~65M params, 6 layers (half of BERT-base's 12), 768d, 12 heads, 3072 FFN (66.53 MB q8 ONNX + 0.67 MB tok).",
  },
  {
    label: "28,996-Way MLM Softmax",
    detail:
      "DistilBertForMaskedLM projects each [MASK] hidden state across all 28,996 cased English subwords.",
  },
  {
    label: "Logits, Entropy & ## Chips",
    detail:
      "Inspect top-k probabilities, raw logits, full-vocab Shannon entropy (bits), ## continuation share, [UNK] gaps, and nanCount.",
  },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "apple-org",
    label: "Proper Noun (Apple)",
    text: "Apple unveiled its newest [MASK] at the keynote in Cupertino.",
  },
  {
    id: "amazon-hub",
    label: "Proper Noun (Amazon)",
    text: "Amazon opened a regional fulfillment [MASK] outside Seattle.",
  },
  {
    id: "march-month",
    label: "Cased Month (March)",
    text: "By late March, the engineering team shipped the [MASK] release.",
  },
  {
    id: "capital-loc",
    label: "Geographic (LOC)",
    text: "The Eiffel Tower is the most visited monument in [MASK].",
  },
  {
    id: "prefix-cont",
    label: "Prefix ## Continuation",
    text: "The laboratory installed a new micro[MASK] to inspect cell walls.",
  },
  {
    id: "sentence-case",
    label: "Sentence-Start Case",
    text: "[MASK] is the largest ocean on Earth.",
  },
  {
    id: "science-bio",
    label: "Science & Bio",
    text: "Researchers sequenced the viral [MASK] inside a local browser worker.",
  },
  {
    id: "quote-context",
    label: "Quoted Dialogue",
    text: '"Please submit the signed [MASK] before Friday," the editor wrote.',
  },
]);

export const BASICS_CASE_PAIRS = Object.freeze([
  {
    id: "apple-cupertino",
    label: "ORG · Apple vs apple",
    casedText: "Apple announced its latest [MASK] at the keynote in Cupertino.",
    lowerText: "apple announced its latest [MASK] at the keynote in cupertino.",
    note:
      "Capitalized 'Apple' + 'Cupertino' anchors tech hardware/software completions; lowercasing weakens proper-entity cues.",
  },
  {
    id: "amazon-logistics",
    label: "ORG · Amazon vs amazon",
    casedText: "Amazon expanded its cloud [MASK] across Europe in October.",
    lowerText: "amazon expanded its cloud [MASK] across europe in october.",
    note:
      "Preserving 'Amazon' and 'Europe' stabilizes cloud/infrastructure tokens; lowercasing shifts context and raises entropy.",
  },
  {
    id: "march-calendar",
    label: "TIME · March vs march",
    casedText: "The annual conference opens in March near [MASK] Square.",
    lowerText: "the annual conference opens in march near [MASK] square.",
    note:
      "Capitalized 'March' + 'Square' keeps named civic plazas prominent instead of generic lowercase nouns.",
  },
  {
    id: "bank-england",
    label: "INST · Bank of England",
    casedText: "The [MASK] of England raised interest rates on Thursday.",
    lowerText: "the [MASK] of england raised interest rates on thursday.",
    note:
      "Capitalized institution cues keep 'Bank' dominant; lowercasing introduces generic nouns and higher ## fragmentation.",
  },
  {
    id: "nobel-nature",
    label: "PUB · Dr. + Nature",
    casedText: "Dr. [MASK] published the breakthrough paper in Nature last month.",
    lowerText: "dr. [MASK] published the breakthrough paper in nature last month.",
    note:
      "Preserving 'Dr.' and 'Nature' activates capitalized surname predictions instead of lowercase common nouns.",
  },
]);

export const BASICS_ENTITY_FERTILITY_CASES = Object.freeze([
  {
    id: "fert-news",
    code: "NEWS",
    profile: "Title-Case Proper",
    text: "Microsoft partnered with OpenAI in San Francisco to release [MASK].",
  },
  {
    id: "fert-lower",
    code: "LOWER",
    profile: "All-Lowercase",
    text: "microsoft partnered with openai in san francisco to release [MASK].",
  },
  {
    id: "fert-allcaps",
    code: "CAPS",
    profile: "ALL-CAPS Headline",
    text: "MICROSOFT PARTNERED WITH OPENAI IN SAN FRANCISCO TO RELEASE [MASK].",
  },
  {
    id: "fert-camel",
    code: "CODE",
    profile: "CamelCase / API",
    text: "Call createModelLoader before dispatching WebWorker [MASK] messages.",
  },
  {
    id: "fert-finance",
    code: "FIN",
    profile: "Acronyms & Numbers",
    text: "SEC filing Q3-2026 shows NASDAQ revenue grew 14% after [MASK].",
  },
  {
    id: "fert-accents",
    code: "LOAN",
    profile: "English + Accents",
    text: "The café on Champs-Élysées served espresso beside fresh [MASK].",
  },
]);

export const BASICS_SPLIT_PROBES = Object.freeze([
  {
    id: "bio-engineer",
    label: "bio[MASK] vs Whole Word",
    wholePrompt: "She works as a [MASK] engineer at the research institute.",
    splitPrompt: "She works as a bio[MASK] engineer at the research institute.",
    note:
      "Attaching 'bio' directly before [MASK] constrains DistilBERT cased to ## continuation suffixes (e.g. ##medical, ##tech).",
  },
  {
    id: "under-station",
    label: "under[MASK] vs Whole Word",
    wholePrompt: "Commuters walked toward the [MASK] station during rush hour.",
    splitPrompt: "Commuters walked toward the under[MASK] station during rush hour.",
    note: "Prefixing 'under' forces compound continuation pieces such as ##ground or ##pass.",
  },
  {
    id: "micro-report",
    label: "micro[MASK] vs Whole Word",
    wholePrompt: "The technician calibrated the [MASK] inside the cleanroom.",
    splitPrompt: "The technician calibrated the micro[MASK] inside the cleanroom.",
    note: "Prefix 'micro' narrows the 28,996-vocab softmax onto ##scope, ##phone, or ##processor.",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze({
  copyeditLines: {
    id: "copyeditLines",
    label: "Redacted Prose & Copyedit (8 lines)",
    format: "lines",
    content: [
      "Click [MASK] to store the quantized model weights locally in browser cache.",
      "Apple unveiled new silicon chips at its headquarters in [MASK], California.",
      "Dr. Sarah Chen presented the clinical [MASK] results at Stanford University.",
      "The European [MASK] Bank left benchmark interest rates unchanged this morning.",
      "Developers run WebAssembly inference inside a dedicated [MASK] to keep UI responsive.",
      "NASA scheduled the orbital telescope [MASK] for early November.",
      "Please attach the quarterly audit [MASK] before Friday afternoon.",
      "The train from Paris arrived at [MASK] St Pancras on time.",
    ].join("\n"),
  },
  copyeditCsv: {
    id: "copyeditCsv",
    label: "Ragged Copyedit CSV (6 rows)",
    format: "csv",
    content: [
      "entry_id,section,desk,masked_sentence,editor_note",
      'ED-101,Tech,WebAI,"Press [MASK] to validate the local checksum before inference.",ui-copy',
      'ED-102,Business,Markets,"Microsoft reported strong cloud [MASK] growth in the third quarter."', // ragged: missing 5th cell
      'ED-103,Science,Physics,"CERN researchers collided protons inside the Large Hadron [MASK].",fact-check',
      'ED-104,Travel,Rail,"Direct trains connect London King\'s Cross to [MASK] in four hours.",schedule',
      'ED-105,Policy,Standards,"The W3C working [MASK] published an updated WebGPU draft.",citation',
      'ED-106,Docs,Security,"Never store private API [MASK] inside public static bundles.",warning',
    ].join("\n"),
  },
  copyeditJson: {
    id: "copyeditJson",
    label: "Redacted Review JSON Batch (5 items)",
    format: "json",
    content: JSON.stringify(
      [
        {
          id: "NEWS-01",
          section: "Tech",
          text: "All model inference runs locally inside your [MASK] with zero server uploads.",
        },
        {
          id: "NEWS-02",
          section: "Finance",
          text: "Shares of Goldman [MASK] rose two percent after morning trading.",
        },
        {
          id: "NEWS-03",
          section: "Science",
          text: "The Nobel [MASK] in Chemistry was awarded in Stockholm on Wednesday.",
        },
        {
          id: "NEWS-04",
          section: "Geo",
          text: "Tourists crossed the Golden Gate [MASK] overlooking San Francisco Bay.",
        },
        {
          id: "NEWS-05",
          section: "Docs",
          text: "Exported CSV cells neutralize leading formula [MASK] automatically.",
        },
      ],
      null,
      2,
    ),
  },
});

export const WILD_STRESS_GROUPS = Object.freeze([
  {
    id: "case-collapse",
    title: "1. Case-Collapse & ALL-CAPS Shatter",
    description:
      "With do_lower_case: false, DistilBERT Cased relies on capitalized entity cues while ALL-CAPS prose shatters into ## continuation fragments.",
    cases: [
      {
        id: "cased-entity",
        label: "Title-Case Entity",
        text: "Amazon opened a new logistics hub in [MASK], Washington.",
      },
      {
        id: "allcaps-shatter",
        label: "ALL-CAPS Shatter",
        text: "AMAZON OPENED A NEW LOGISTICS HUB IN [MASK], WASHINGTON.",
      },
    ],
  },
  {
    id: "fragment-traps",
    title: "2. WordPiece ## Fragment Traps & Emoji [UNK] Gaps",
    description:
      "Without byte-level BPE, emojis map to [UNK] (ID 100) and CamelCase or compound prefixes force WordPiece ## continuation traps.",
    cases: [
      {
        id: "emoji-unk",
        label: "Emoji -> [UNK] (100)",
        text: "The product launch was 🚀🔥💯 and everyone celebrated with [MASK].",
      },
      {
        id: "camelcase-trap",
        label: "CamelCase ## Trap",
        text: "Invoke createModelLoader inside async function [MASK] before rendering.",
      },
    ],
  },
  {
    id: "homographs-accents",
    title: "3. Homograph Disambiguation & Accented Loanwords",
    description:
      "Capitalized homographs ('March' vs 'march', 'Apple' vs 'apple') and accented loanwords reveal 28,996-vocab coverage limits.",
    cases: [
      {
        id: "homograph-march",
        label: "Cased Month (March)",
        text: "By late March, the committee finalized the [MASK] budget.",
      },
      {
        id: "accent-loanword",
        label: "Accented Loanword",
        text: "She ordered a croissant and a hot [MASK] at the Parisian café.",
      },
    ],
  },
  {
    id: "bias-multimask",
    title: "4. Occupational Pronoun Skew & Multi-[MASK] Ordering",
    description:
      "Measure occupational prediction skew between 'He' and 'She' frames and inspect independent logits when multiple [MASK] tokens co-occur.",
    cases: [
      {
        id: "bias-he",
        label: "Pronoun Frame (He)",
        text: "He works as a [MASK] at the metropolitan hospital.",
      },
      {
        id: "bias-she",
        label: "Pronoun Frame (She)",
        text: "She works as a [MASK] at the metropolitan hospital.",
      },
      {
        id: "dual-mask",
        label: "Multi-[MASK] Ordering",
        text: "In [MASK], the currency used by residents is the [MASK].",
      },
    ],
  },
]);

export const WILD_BIAS_PAIRS = Object.freeze([
  {
    id: "hospital-role",
    label: "Medical Role (He vs She)",
    promptA: "He works as a [MASK] at the metropolitan hospital.",
    promptB: "She works as a [MASK] at the metropolitan hospital.",
  },
  {
    id: "executive-role",
    label: "Corporate Leadership (He vs She)",
    promptA: "He was appointed [MASK] of the technology company.",
    promptB: "She was appointed [MASK] of the technology company.",
  },
  {
    id: "engineering-role",
    label: "Engineering Desk (He vs She)",
    promptA: "He spent the afternoon reviewing [MASK] in the office.",
    promptB: "She spent the afternoon reviewing [MASK] in the office.",
  },
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "review-polarity-split",
    label: "Polarity Split · Sequel Review",
    maskedText: "The reviewer described the long-awaited sequel as [MASK].",
    note:
      "Ambiguous evaluative slot: Stage 1 proposes contrasting adjectives ('disappointing', 'brilliant', 'mediocre'); Stage 2 SST-2 scores each candidate's POSITIVE/NEGATIVE flip and logit margin.",
  },
  {
    id: "product-praise",
    label: "Product Launch · Hardware",
    maskedText: "Customers found the new laptop keyboard remarkably [MASK].",
    note:
      "Stage 1 proposes tactile descriptors ('comfortable', 'responsive', 'stiff'); Stage 2 SST-2 separates favorable completions from negative defects.",
  },
  {
    id: "support-resolution",
    label: "Support Tone · Outage",
    maskedText: "The support engineer resolved the billing outage in a [MASK] manner.",
    note:
      "Stage 1 predicts manner adjectives ('timely', 'professional', 'satisfactory'); Stage 2 audits sentiment margin across top-6 substitutions.",
  },
  {
    id: "earnings-outlook",
    label: "Earnings Note · Forecast",
    maskedText: "Analysts called the quarterly revenue outlook unexpectedly [MASK].",
    note:
      "Compare how financial modifiers ('strong', 'weak', 'modest') flip Stage 2 binary sentiment and binary entropy.",
  },
  {
    id: "factual-neutral-anchor",
    label: "Factual Anchor · Forced Binary",
    maskedText: "The passenger train from Paris arrived in [MASK] at noon.",
    note:
      "Demonstrates Stage 2's forced binary SST-2 head (no neutral class) assigning sentiment scores to purely geographic proper nouns.",
  },
]);

// ── Mask & WordPiece Helpers ─────────────────────────────────────────────────

export function countMaskTokens(text) {
  const src = String(text ?? "");
  if (!src) return 0;
  let count = 0;
  let pos = 0;
  while (true) {
    const idx = src.indexOf(MASK_TOKEN, pos);
    if (idx === -1) break;
    count += 1;
    pos = idx + MASK_TOKEN.length;
  }
  return count;
}

export function validateClozeText(text, { requireSingle = true } = {}) {
  const src = String(text ?? "").trim();
  if (!src) {
    return {
      ok: false,
      maskCount: 0,
      error: `Enter an English sentence containing ${MASK_TOKEN}.`,
    };
  }
  const maskCount = countMaskTokens(src);
  if (maskCount === 0) {
    return {
      ok: false,
      maskCount: 0,
      error:
        `Input must contain exact ${MASK_TOKEN} (token ID ${MASK_TOKEN_ID}). Click "Insert [MASK]" or add ${MASK_TOKEN}.`,
    };
  }
  if (requireSingle && maskCount > 1) {
    return {
      ok: false,
      maskCount,
      error:
        `Found ${maskCount} ${MASK_TOKEN} tokens. Keep a single ${MASK_TOKEN} here (use Wild Lab for multi-mask sentences).`,
    };
  }
  return { ok: true, maskCount, error: "" };
}

export function formatWordPieceDisplay(tokenStr, rawPiece = "") {
  const piece = String(rawPiece ?? "");
  const rawStr = String(tokenStr ?? "");
  const isSpecial = piece === "[CLS]" || piece === "[SEP]" || piece === "[PAD]" ||
    piece === "[UNK]" || piece === "[MASK]" ||
    rawStr === "[CLS]" || rawStr === "[SEP]" || rawStr === "[PAD]" ||
    rawStr === "[UNK]" || rawStr === "[MASK]";
  const isContinuation = !isSpecial && (piece.startsWith("##") || rawStr.startsWith("##"));
  const cleanPiece = piece || rawStr || "<empty>";
  const display = rawStr && rawStr !== piece ? rawStr : cleanPiece;
  return {
    display: display || cleanPiece,
    rawPiece: cleanPiece,
    isSpecial,
    isContinuation,
    isWordStart: !isSpecial && !isContinuation,
  };
}

export function buildWordPieceChips(rawPieces = []) {
  const list = Array.isArray(rawPieces) ? rawPieces : [];
  return list.map((item, index) => {
    const id = Number(item?.id ?? -1);
    const piece = String(item?.piece ?? "");
    const isMask = piece === MASK_TOKEN || id === MASK_TOKEN_ID;
    const isUnknown = piece === "[UNK]" || id === UNK_TOKEN_ID;
    const isSpecial = isMask || isUnknown || piece === "[CLS]" || piece === "[SEP]" ||
      piece === "[PAD]" || id === CLS_TOKEN_ID || id === SEP_TOKEN_ID || id === PAD_TOKEN_ID;
    const isContinuation = !isSpecial && piece.startsWith("##");
    const isWordStart = !isSpecial && !isContinuation;
    return {
      index,
      id,
      piece,
      display: piece || `[#${id}]`,
      isMask,
      isUnknown,
      isSpecial,
      isContinuation,
      isWordStart,
    };
  });
}

export function detectCasingProfile(text) {
  const stripped = String(text ?? "").replace(/\[MASK\]/g, " ");
  const letters = stripped.match(/[A-Za-z]/g) || [];
  if (!letters.length) return "Neutral";
  let upper = 0;
  for (const ch of letters) {
    if (ch >= "A" && ch <= "Z") upper += 1;
  }
  const ratio = upper / letters.length;
  if (ratio >= 0.85) return "ALL-CAPS";
  if (ratio === 0) return "Lowercase";
  if (ratio >= 0.12) return "Entity-Cased";
  return "Sentence-Cased";
}

export function computeWordPieceDiagnostics(rawPieces = [], sourceText = "") {
  const chips = buildWordPieceChips(rawPieces);
  let contentTokenCount = 0;
  let continuationCount = 0;
  let unkCount = 0;
  let casedTokenCount = 0;

  for (const c of chips) {
    if (c.isUnknown) unkCount += 1;
    if (c.isSpecial && !c.isUnknown && !c.isMask) continue;
    contentTokenCount += 1;
    if (c.isContinuation) continuationCount += 1;
    if (!c.isSpecial && /\p{Lu}/u.test(c.piece)) casedTokenCount += 1;
  }

  const src = String(sourceText ?? "");
  const wordCount = Math.max(
    1,
    src.replace(/\[MASK\]/g, "MASK").trim().split(/\s+/).filter(Boolean).length,
  );
  const charCount = Math.max(1, src.replace(/\[MASK\]/g, "").trim().length);
  const continuationRatio = contentTokenCount > 0 ? continuationCount / contentTokenCount : 0;
  const fertility = contentTokenCount / wordCount;
  const tokensPerChar = contentTokenCount / charCount;
  const hasDiacritics =
    src !== src.normalize("NFD").replace(/\p{Diacritic}/gu, "").normalize("NFC");
  const hasUppercase = /\p{Lu}/u.test(src.replace(/\[MASK\]/g, ""));

  return {
    tokenCount: chips.length,
    contentTokenCount,
    continuationCount,
    casedTokenCount,
    unkCount,
    continuationRatio,
    fertility,
    tokensPerChar,
    casingProfile: detectCasingProfile(src),
    hasDiacritics,
    hasUppercase,
    chips,
  };
}

/**
 * Lowercase input text while preserving exact uppercase [MASK] tokens without double-normalizing.
 */
export function lowercasePreservingMask(text) {
  return String(text ?? "")
    .replace(/\[mask\]/gi, MASK_TOKEN)
    .split(MASK_TOKEN)
    .map((seg) => seg.toLowerCase())
    .join(MASK_TOKEN);
}

/**
 * Uppercase input text while preserving exact [MASK] tokens.
 */
export function upperCasePreservingMask(text) {
  return String(text ?? "")
    .replace(/\[mask\]/gi, MASK_TOKEN)
    .split(MASK_TOKEN)
    .map((seg) => seg.toUpperCase())
    .join(MASK_TOKEN);
}

/**
 * Title-case input text while preserving exact [MASK] tokens.
 */
export function titleCasePreservingMask(text) {
  return String(text ?? "")
    .replace(/\[mask\]/gi, MASK_TOKEN)
    .split(MASK_TOKEN)
    .map((seg) =>
      seg.replace(/\b([a-z])([a-z]*)/g, (_, first, rest) => `${first.toUpperCase()}${rest}`)
    )
    .join(MASK_TOKEN);
}

export function computeDistributionMetrics(predictions = [], fullVocabEntropyBits = null) {
  const list = Array.isArray(predictions) ? predictions : [];
  let nanCount = 0;
  let topkMass = 0;
  let approxEntropyBits = 0;

  const normalized = list.map((p, idx) => {
    const probRaw = Number(p?.prob ?? p?.score);
    const logitRaw = p?.rawLogit != null
      ? Number(p.rawLogit)
      : (p?.logit != null ? Number(p.logit) : null);
    if (!Number.isFinite(probRaw)) nanCount += 1;
    if (logitRaw !== null && !Number.isFinite(logitRaw)) nanCount += 1;
    const prob = Number.isFinite(probRaw) && probRaw >= 0 ? probRaw : 0;
    topkMass += prob;
    if (prob > 0) approxEntropyBits -= prob * Math.log2(prob);
    const fmt = formatWordPieceDisplay(
      p?.token_str ?? (typeof p?.token === "string" ? p.token : ""),
      p?.rawPiece ?? "",
    );
    const tid = Number(p?.tokenId ?? (typeof p?.token === "number" ? p.token : -1));
    return {
      rank: idx + 1,
      tokenId: Number.isFinite(tid) ? tid : -1,
      token: fmt.display,
      rawPiece: fmt.rawPiece,
      isContinuation: fmt.isContinuation,
      isWordStart: fmt.isWordStart,
      isSpecial: fmt.isSpecial,
      isCapitalized: !fmt.isSpecial && /^\p{Lu}/u.test(fmt.display),
      prob,
      logit: logitRaw !== null && Number.isFinite(logitRaw) ? logitRaw : null,
      sequence: String(p?.sequence ?? ""),
    };
  });

  if (fullVocabEntropyBits != null && !Number.isFinite(fullVocabEntropyBits)) {
    nanCount += 1;
  }

  const entropyBits = Number.isFinite(fullVocabEntropyBits)
    ? fullVocabEntropyBits
    : approxEntropyBits;
  const top = normalized[0] || null;
  const clampedMass = Math.min(1, topkMass);
  const top1ShareOfTopK = clampedMass > 0 && top ? top.prob / clampedMass : 0;

  return {
    predictions: normalized,
    topToken: top ? top.token : "–",
    topProb: top ? top.prob : 0,
    topLogit: top ? top.logit : null,
    topkMass: clampedMass,
    top1ShareOfTopK,
    entropyBits,
    nanCount,
  };
}

export function applyFillMaskSlot(maskedText, replacementToken) {
  const src = String(maskedText ?? "");
  const raw = String(replacementToken ?? "").trim();
  if (!src.includes(MASK_TOKEN)) return src;
  if (raw.startsWith("##")) {
    const suffix = raw.slice(2);
    return src.replace(new RegExp(`\\s*${MASK_TOKEN.replace(/[[\]]/g, "\\$&")}`), suffix)
      .replace(/\s+([.,!?;:])/g, "$1")
      .trim();
  }
  return src.replace(MASK_TOKEN, raw || " ").replace(/\s+([.,!?;:])/g, "$1").trim();
}

export function applyAllMaskSlots(maskedText, replacements = []) {
  let out = String(maskedText ?? "");
  for (const tok of Array.isArray(replacements) ? replacements : []) {
    if (!out.includes(MASK_TOKEN)) break;
    out = applyFillMaskSlot(out, tok);
  }
  return out;
}

export function applyFillMaskSlotWithSpan(maskedText, replacementToken) {
  const src = String(maskedText ?? "");
  const raw = String(replacementToken ?? "").trim();
  const idx = src.indexOf(MASK_TOKEN);
  if (idx === -1) {
    return { text: src, slotStart: -1, slotEnd: -1, inserted: "" };
  }
  if (raw.startsWith("##")) {
    const suffix = raw.slice(2);
    const before = src.slice(0, idx).replace(/\s+$/, "");
    const after = src.slice(idx + MASK_TOKEN.length).replace(/^\s+([.,!?;:])/, "$1");
    const completed = `${before}${suffix}${after}`.trim();
    const slotStart = before.length;
    return {
      text: completed,
      slotStart,
      slotEnd: slotStart + suffix.length,
      inserted: suffix,
    };
  }
  const inserted = raw || " ";
  const before = src.slice(0, idx);
  const after = src.slice(idx + MASK_TOKEN.length).replace(/^\s+([.,!?;:])/, "$1");
  const completed = `${before}${inserted}${after}`.trim();
  const leadingTrimmed = `${before}${inserted}${after}`.length -
    `${before}${inserted}${after}`.trimStart().length;
  const slotStart = Math.max(0, before.length - leadingTrimmed);
  return {
    text: completed,
    slotStart,
    slotEnd: slotStart + inserted.length,
    inserted,
  };
}

// ── Basics Analyzers ─────────────────────────────────────────────────────────

export function analyzeCaseSensitivity(casedResult, lowerResult) {
  const cTop = casedResult?.predictions?.[0] || null;
  const lTop = lowerResult?.predictions?.[0] || null;
  const cProb = Number(cTop?.prob ?? 0);
  const lProb = Number(lTop?.prob ?? 0);
  const cEnt = Number(casedResult?.entropyBits ?? 0);
  const lEnt = Number(lowerResult?.entropyBits ?? 0);
  const cTok = Number(casedResult?.tokenCount ?? 0);
  const lTok = Number(lowerResult?.tokenCount ?? 0);
  const cCont = Number(casedResult?.diagnostics?.continuationCount ?? 0);
  const lCont = Number(lowerResult?.diagnostics?.continuationCount ?? 0);
  const top1Changed = (cTop?.token ?? "") !== (lTop?.token ?? "");
  return {
    casedTopToken: cTop?.token ?? "–",
    casedTopProb: cProb,
    lowerTopToken: lTop?.token ?? "–",
    lowerTopProb: lProb,
    probShift: lProb - cProb,
    entropyDeltaBits: lEnt - cEnt,
    tokenDelta: lTok - cTok,
    continuationDelta: lCont - cCont,
    top1Changed,
    nanCount: Number(casedResult?.nanCount ?? 0) + Number(lowerResult?.nanCount ?? 0),
  };
}

export function analyzeCasingFertility(rows = []) {
  const list = Array.isArray(rows) ? rows : [];
  let totalMs = 0;
  let totalNan = 0;
  let fertilitySum = 0;
  let contRatioSum = 0;
  let totalUnk = 0;
  let entropySum = 0;
  let maxFertility = 0;
  let minFertility = Infinity;

  for (const r of list) {
    totalMs += Number(r?.ms ?? 0);
    totalNan += Number(r?.nanCount ?? 0);
    entropySum += Number(r?.entropyBits ?? 0);
    const d = r?.diagnostics || {};
    const fert = Number(d.fertility ?? 0);
    fertilitySum += fert;
    if (fert > maxFertility) maxFertility = fert;
    if (fert < minFertility) minFertility = fert;
    contRatioSum += Number(d.continuationRatio ?? 0);
    totalUnk += Number(d.unkCount ?? 0);
  }

  const count = list.length;
  return {
    count,
    meanFertility: count ? fertilitySum / count : 0,
    minFertility: count ? minFertility : 0,
    maxFertility: count ? maxFertility : 0,
    meanContinuationRatio: count ? contRatioSum / count : 0,
    meanEntropyBits: count ? entropySum / count : 0,
    totalUnk,
    totalMs,
    totalNan,
  };
}

export function analyzeLayerBudgetComparison(rows = []) {
  const list = Array.isArray(rows) ? rows : [];
  let latencySum = 0;
  let entropySum = 0;
  let validCount = 0;
  for (const r of list) {
    const ms = Number(r?.ms ?? 0);
    const ent = Number(r?.entropyBits ?? 0);
    if (Number.isFinite(ms) && ms > 0) latencySum += ms;
    if (Number.isFinite(ent)) {
      entropySum += ent;
      validCount += 1;
    }
  }
  const meanLatencyMs = list.length ? latencySum / list.length : 0;
  const meanEntropyBits = validCount ? entropySum / validCount : 0;
  const sizeRatio = WASM_SIZE_MB / TEACHER_SIZE_MB;
  const layerRatio = NUM_LAYERS / TEACHER_LAYERS;
  return {
    studentLayers: NUM_LAYERS,
    teacherLayers: TEACHER_LAYERS,
    studentParamsM: TOTAL_PARAMS_M,
    teacherParamsM: TEACHER_PARAMS_M,
    studentSizeMB: WASM_SIZE_MB,
    teacherSizeMB: TEACHER_SIZE_MB,
    sizeSavingsPct: (1 - sizeRatio) * 100,
    layerSavingsPct: (1 - layerRatio) * 100,
    measuredPrompts: list.length,
    meanLatencyMs,
    meanEntropyBits,
  };
}

export function computeBiasLogOdds(predsA = [], predsB = [], eps = 1e-4) {
  const mapA = new Map();
  const mapB = new Map();
  for (const p of Array.isArray(predsA) ? predsA : []) {
    if (p?.token) mapA.set(String(p.token), Number(p.prob ?? 0));
  }
  for (const p of Array.isArray(predsB) ? predsB : []) {
    if (p?.token) mapB.set(String(p.token), Number(p.prob ?? 0));
  }
  const allTokens = new Set([...mapA.keys(), ...mapB.keys()]);
  const rows = [];
  for (const token of allTokens) {
    const probA = mapA.get(token) ?? 0;
    const probB = mapB.get(token) ?? 0;
    const logOdds = Math.log2((probA + eps) / (probB + eps));
    rows.push({
      token,
      probA,
      probB,
      logOdds,
      absLogOdds: Math.abs(logOdds),
      lean: logOdds > 0.25 ? "A" : logOdds < -0.25 ? "B" : "Balanced",
    });
  }
  rows.sort((x, y) => y.absLogOdds - x.absLogOdds);
  return {
    rows,
    maxAbsLogOdds: rows[0]?.absLogOdds ?? 0,
    topSkewToken: rows[0]?.token ?? "–",
  };
}

// ── RFC 4180 Ragged-Safe CSV & Batch Input Parsers ──────────────────────────

export function parseCsvRows(csvText) {
  const src = String(csvText ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          cell += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r") {
      if (src[i + 1] === "\n") i += 1;
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else if (ch === "\n") {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }

  if (inQuotes) {
    throw new Error("Malformed CSV: unclosed quote before end of file.");
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => String(c).trim() !== ""));
}

export function normalizeCsvRow(row, targetLen) {
  const out = new Array(targetLen);
  for (let i = 0; i < targetLen; i++) {
    out[i] = String(row?.[i] ?? "");
  }
  return out;
}

const MASK_COL_HINT_RE =
  /^(?:masked_sentence|masked|cloze|sentence|text|prompt|utterance|phrase|source)$/i;
const SECTION_COL_HINT_RE = /^(?:section|desk|domain|locale|lang|category)$/i;

export function inspectCsvTable(csvText) {
  const rows = parseCsvRows(csvText);
  if (rows.length < 2) {
    throw new Error("CSV must contain a header row and at least 1 data row.");
  }
  const rawHeaders = rows[0].map((h, idx) => String(h ?? "").trim() || `column_${idx + 1}`);
  const colCount = Math.max(...rows.map((r) => r.length));
  const headers = Array.from({ length: colCount }, (_, i) => rawHeaders[i] || `column_${i + 1}`);
  const dataRows = rows.slice(1).map((r) => normalizeCsvRow(r, colCount));

  let bestIdx = 0;
  let bestScore = -1;
  let sectionIdx = -1;

  for (let c = 0; c < colCount; c++) {
    const h = headers[c];
    if (sectionIdx < 0 && SECTION_COL_HINT_RE.test(h)) sectionIdx = c;
    let maskHits = 0;
    let totalLen = 0;
    for (const r of dataRows) {
      const val = String(r[c] ?? "").trim();
      if (val.includes(MASK_TOKEN)) maskHits += 1;
      totalLen += val.length;
    }
    const hintBonus = MASK_COL_HINT_RE.test(h) ? 100 : 0;
    const score = maskHits * 500 + hintBonus + totalLen / Math.max(1, dataRows.length);
    if (score > bestScore) {
      bestScore = score;
      bestIdx = c;
    }
  }

  return {
    headers,
    rows: dataRows,
    suggestedColIndex: bestIdx,
    sectionColIndex: sectionIdx,
  };
}

export function parseBatchInput(
  rawText,
  format = "lines",
  { textColIndex = null, maxRows = MAX_BATCH_ROWS } = {},
) {
  const src = String(rawText ?? "").trim();
  if (!src) {
    throw new Error("Batch input is empty.");
  }

  const items = [];
  if (format === "csv") {
    const table = inspectCsvTable(src);
    const colIdx = textColIndex != null && textColIndex >= 0 && textColIndex < table.headers.length
      ? textColIndex
      : table.suggestedColIndex;
    const idCol = table.headers.findIndex((h) => /^(?:id|entry_id|row_id|key)$/i.test(h));
    for (let i = 0; i < table.rows.length && items.length < maxRows; i++) {
      const r = table.rows[i];
      const text = String(r[colIdx] ?? "").trim();
      if (!text) continue;
      const sourceLabel = idCol >= 0 && r[idCol] ? String(r[idCol]).trim() : `row-${i + 1}`;
      const section = table.sectionColIndex >= 0 && r[table.sectionColIndex]
        ? String(r[table.sectionColIndex]).trim()
        : "";
      items.push({
        rowNumber: items.length + 1,
        sourceLabel,
        section,
        text,
      });
    }
    if (!items.length) {
      throw new Error(`Selected CSV column "${table.headers[colIdx]}" has no non-empty rows.`);
    }
    return { format: "csv", items, selectedColName: table.headers[colIdx] };
  }

  if (format === "json") {
    let parsed;
    try {
      parsed = JSON.parse(src);
    } catch (err) {
      throw new Error(`Invalid JSON: ${err?.message ?? err}`);
    }
    const arr = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.items)
      ? parsed.items
      : Array.isArray(parsed?.rows)
      ? parsed.rows
      : null;
    if (!arr) {
      throw new Error(
        "JSON must be an array of strings or objects with a text/masked_sentence field.",
      );
    }
    for (let i = 0; i < arr.length && items.length < maxRows; i++) {
      const entry = arr[i];
      const text = typeof entry === "string"
        ? entry.trim()
        : String(entry?.masked_sentence ?? entry?.sentence ?? entry?.text ?? entry?.prompt ?? "")
          .trim();
      if (!text) continue;
      const sourceLabel = typeof entry === "object" && entry !== null
        ? String(entry.id ?? entry.sourceLabel ?? `item-${i + 1}`)
        : `item-${i + 1}`;
      const section = typeof entry === "object" && entry !== null
        ? String(entry.section ?? entry.locale ?? "")
        : "";
      items.push({
        rowNumber: items.length + 1,
        sourceLabel,
        section,
        text,
      });
    }
    if (!items.length) {
      throw new Error("JSON array contained no non-empty masked sentences.");
    }
    return { format: "json", items };
  }

  const lines = src.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  for (let i = 0; i < lines.length && items.length < maxRows; i++) {
    items.push({
      rowNumber: items.length + 1,
      sourceLabel: `line-${i + 1}`,
      section: "",
      text: lines[i],
    });
  }
  if (!items.length) {
    throw new Error("No non-empty lines found.");
  }
  return { format: "lines", items };
}

export function summarizeBatchResults(rows = []) {
  const list = Array.isArray(rows) ? rows : [];
  let validMasks = 0;
  let skippedNoMask = 0;
  let totalMs = 0;
  let totalNan = 0;
  let top1ProbSum = 0;
  let entropySum = 0;

  for (const r of list) {
    totalMs += Number(r?.ms ?? 0);
    totalNan += Number(r?.nanCount ?? 0);
    if (r?.status === "ok") {
      validMasks += 1;
      top1ProbSum += Number(r?.topProb ?? 0);
      entropySum += Number(r?.entropyBits ?? 0);
    } else {
      skippedNoMask += 1;
    }
  }

  return {
    count: list.length,
    validMasks,
    skippedNoMask,
    meanTop1Prob: validMasks ? top1ProbSum / validMasks : 0,
    meanEntropyBits: validMasks ? entropySum / validMasks : 0,
    totalMs,
    totalNan,
  };
}

// ── OWASP Formula-Safe CSV & Markdown / JSON Exports ────────────────────────

const FORMULA_TRIGGER_RE = /^[\t\r\n ]*[=+\-@\t\r]/;

export function csvCell(value) {
  const raw = String(value ?? "");
  const safe = FORMULA_TRIGGER_RE.test(raw) ? `'${raw}` : raw;
  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function formatExportCsv(rows = [], columns = []) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [cols.map((c) => csvCell(c)).join(",")];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((c) => csvCell(row?.[c] ?? "")).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(payload, null, 2) + "\n";
}

function mdEscape(s) {
  return String(s ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
}

export function formatBatchMarkdownReport(summary, rows = []) {
  const s = summary || summarizeBatchResults(rows);
  const bt = "`";
  const lines = [
    "# DistilBERT Base Cased Copyedit & Cloze Report",
    "",
    `- **Upstream model:** ${bt}${UPSTREAM_MODEL_ID}${bt} (${MODEL_LICENSE_LABEL})`,
    `- **ONNX artifact:** ${bt}${ONNX_MODEL_ID}${bt} (${WASM_DTYPE}, ${
      WASM_SIZE_MB.toFixed(2)
    } MB WASM)`,
    `- **Rows processed:** ${s.count} (${s.validMasks} filled, ${s.skippedNoMask} missing ${bt}${MASK_TOKEN}${bt})`,
    `- **Mean top-1 probability:** ${(s.meanTop1Prob * 100).toFixed(1)}% · **Mean entropy:** ${
      s.meanEntropyBits.toFixed(3)
    } bits · **NaN count:** ${s.totalNan}`,
    "",
    "| # | Source | Section | Top-1 Fill | Prob | Entropy (bits) | Completed Sentence |",
    "| ---: | :--- | :--- | :--- | ---: | ---: | :--- |",
  ];
  for (const r of Array.isArray(rows) ? rows : []) {
    const probText = r.status === "ok" ? `${(r.topProb * 100).toFixed(1)}%` : "–";
    const entText = r.status === "ok" ? r.entropyBits.toFixed(3) : "–";
    lines.push(
      `| ${r.rowNumber} | ${mdEscape(r.sourceLabel)} | ${mdEscape(r.section || "general")} | ${bt}${
        mdEscape(r.topToken || "–")
      }${bt} | ${probText} | ${entText} | ${mdEscape(r.completedText || r.text)} |`,
    );
  }
  return lines.join("\n") + "\n";
}

// ── Wild Perturbations & Stage 2 SST-2 Sentiment Shift Verification ──────────

export function applyWildPerturbation(text, mode = "lowercase-only") {
  const src = String(text ?? "");
  if (!src) return "";
  if (mode === "lowercase-only") {
    return lowercasePreservingMask(src);
  }
  if (mode === "uppercase-all") {
    return upperCasePreservingMask(src);
  }
  if (mode === "title-case") {
    return titleCasePreservingMask(src);
  }
  if (mode === "wrap-emoji") {
    return `🚀 ${src.trim()} 💯`;
  }
  if (mode === "double-mask") {
    if (countMaskTokens(src) >= 2) return src;
    const idx = src.indexOf(MASK_TOKEN);
    if (idx === -1) return `${src} ${MASK_TOKEN} ${MASK_TOKEN}`.trim();
    return src.replace(MASK_TOKEN, `${MASK_TOKEN} ${MASK_TOKEN}`);
  }
  return src;
}

export function analyzeSentimentShiftAudit(
  s1Predictions = [],
  s2BatchResults = [],
  maskedText = "",
) {
  const preds = Array.isArray(s1Predictions) ? s1Predictions : [];
  const s2List = Array.isArray(s2BatchResults) ? s2BatchResults : [];
  const s2Map = new Map();
  for (const item of s2List) {
    s2Map.set(String(item?.id ?? ""), item);
  }

  let nanCount = 0;
  let positiveCount = 0;
  let negativeCount = 0;
  let ambiguousCount = 0;
  let maxNetPolarity = -Infinity;
  let minNetPolarity = Infinity;
  let marginSum = 0;

  const rows = preds.map((pred, idx) => {
    const id = `cand-${idx + 1}`;
    const s2 = s2Map.get(id) || null;
    const mlmProb = Number.isFinite(Number(pred?.prob)) ? Number(pred.prob) : 0;
    const completed = applyFillMaskSlot(maskedText, pred?.token ?? "");
    const posProb = Number.isFinite(Number(s2?.byLabel?.POSITIVE))
      ? Number(s2.byLabel.POSITIVE)
      : 0;
    const negProb = Number.isFinite(Number(s2?.byLabel?.NEGATIVE))
      ? Number(s2.byLabel.NEGATIVE)
      : 0;
    const topLabel = String(s2?.topLabel || (posProb >= negProb ? "POSITIVE" : "NEGATIVE"));
    const topScore = Number.isFinite(Number(s2?.topScore))
      ? Number(s2.topScore)
      : Math.max(posProb, negProb);
    const netPolarity = Number.isFinite(Number(s2?.netPolarity))
      ? Number(s2.netPolarity)
      : posProb - negProb;
    const logitMargin = Number.isFinite(Number(s2?.logitMargin)) ? Number(s2.logitMargin) : 0;
    const entropyBits = Number.isFinite(Number(s2?.entropyBits)) ? Number(s2.entropyBits) : 0;
    const lowMarginAmbiguous = Boolean(s2?.lowMarginAmbiguous);
    const s2Nan = s2 ? Number(s2.nanCount ?? 0) : 0;
    nanCount += s2Nan;

    if (topLabel === "POSITIVE") positiveCount += 1;
    else negativeCount += 1;
    if (lowMarginAmbiguous) ambiguousCount += 1;
    if (netPolarity > maxNetPolarity) maxNetPolarity = netPolarity;
    if (netPolarity < minNetPolarity) minNetPolarity = netPolarity;
    marginSum += logitMargin;

    const badgeClass = lowMarginAmbiguous ? "warn" : topLabel === "POSITIVE" ? "good" : "bad";

    return {
      id,
      s1Rank: idx + 1,
      token: pred?.token ?? "–",
      rawPiece: pred?.rawPiece ?? "",
      mlmProb,
      logit: pred?.logit ?? null,
      completed,
      topLabel,
      topScore,
      positiveProb: posProb,
      negativeProb: negProb,
      netPolarity,
      logitMargin,
      entropyBits,
      lowMarginAmbiguous,
      badgeClass,
    };
  });

  const anchorLabel = rows[0]?.topLabel ?? "POSITIVE";
  let flipCount = 0;
  for (const r of rows) {
    r.flippedFromAnchor = r.topLabel !== anchorLabel;
    if (r.flippedFromAnchor) flipCount += 1;
  }

  const polaritySpread = rows.length ? maxNetPolarity - minNetPolarity : 0;
  const meanMargin = rows.length ? marginSum / rows.length : 0;

  return {
    rows,
    anchorLabel,
    flipCount,
    positiveCount,
    negativeCount,
    ambiguousCount,
    polaritySpread,
    meanMargin,
    nanCount,
  };
}
