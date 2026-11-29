// Pure, browser-free domain logic, English cased WordPiece presets, ## continuation &
// capitalization-sensitivity diagnostics, domain/casing fertility metrics, raw logit & full-vocab
// entropy / top-k concentration, gender/occupation log-odds bias helpers, RFC 4180 ragged-safe CSV
// + JSON/TXT batch parsers, OWASP formula-safe CSV + Markdown exports, and Stage 2 Cased NER
// Entity Verification helpers for google-bert/bert-base-cased (loaded via Xenova/bert-base-cased,
// 110.34 MB WASM q8 download, Apache-2.0 license).

export const UPSTREAM_MODEL_ID = "google-bert/bert-base-cased";
export const ONNX_MODEL_ID = "Xenova/bert-base-cased";
export const MODEL_LICENSE = "apache-2.0";
export const MODEL_LICENSE_LABEL = "Apache-2.0";
export const PIPELINE_TASK = "fill-mask";
export const WASM_DTYPE = "q8";
export const ONNX_SIZE_BYTES = 109_670_507; // onnx/model_quantized.onnx (?blobs=true)
export const TOKENIZER_SIZE_BYTES = 668_923; // tokenizer.json (?blobs=true)
export const CONFIG_SIZE_BYTES = 954; // config.json (639) + tokenizer_config.json (315)
export const TOTAL_SIZE_BYTES = 110_340_384; // 109,670,507 + 668,923 + 639 + 315
export const ONNX_SIZE_MB = 109.67;
export const WASM_SIZE_MB = 110.34;
export const MAX_SEQ_LEN = 512;
export const VOCAB_SIZE = 28_996;
export const TOTAL_PARAMS_M = 109;
export const NUM_LAYERS = 12;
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

// Stage 2 sibling model: cased English CoNLL-2003 NER (reusing ../distilbert-ner/worker.js).
export const STAGE2_UPSTREAM_ID = "dslim/distilbert-NER";
export const STAGE2_MODEL_ID = "onnx-community/distilbert-NER-ONNX";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 65.77;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_SIZE_MB = 176.11; // 110.34 + 65.77

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "28,996 Cased WordPiece",
    detail:
      "English cased WordPiece vocabulary (do_lower_case: false, ## continuations, [MASK] ID 103, [UNK] ID 100).",
  },
  {
    label: "12-Layer BERT Encoder",
    detail:
      "109M params, 768 hidden dim, 12 attention heads, 3072 FFN, 512 max tokens (109.67 MB q8 ONNX + 0.67 MB tokenizer).",
  },
  {
    label: "28,996-Way MLM Softmax",
    detail:
      "BertForMaskedLM projects each [MASK] hidden state across all 28,996 cased English subwords.",
  },
  {
    label: "Logits, Entropy & ## Chips",
    detail:
      "Inspect top-k probabilities, raw logits, full-vocab Shannon entropy (bits), ## continuation share, [UNK] gaps, and nanCount.",
  },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "proper-org",
    label: "Proper Noun (ORG)",
    text: "Tim Cook serves as chief executive of [MASK] in Cupertino.",
  },
  {
    id: "capital-loc",
    label: "Geographic (LOC)",
    text: "The Eiffel Tower is the most visited monument in [MASK].",
  },
  {
    id: "title-person",
    label: "Title + Person",
    text: "Albert [MASK] published the theory of general relativity in 1915.",
  },
  {
    id: "sentence-case",
    label: "Sentence-Start Case",
    text: "[MASK] is the largest ocean on Earth.",
  },
  {
    id: "prefix-cont",
    label: "Prefix ## Continuation",
    text: "The laboratory installed a new micro[MASK] to inspect cell walls.",
  },
  {
    id: "finance-headline",
    label: "Financial Headline",
    text: "The Federal [MASK] raised benchmark interest rates by 25 basis points.",
  },
  {
    id: "science-journal",
    label: "Science & Medicine",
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
      "Capitalized 'Apple' + 'Cupertino' anchors corporate product tokens; lowercasing shifts the context toward fruit/agriculture.",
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
  {
    id: "un-council",
    label: "POL · United Nations",
    casedText: "The United [MASK] Security Council met in New York yesterday.",
    lowerText: "the united [MASK] security council met in new york yesterday.",
    note:
      "Title-cased proper noun phrases rely on exact capitalized WordPiece entries across 28,996 tokens.",
  },
  {
    id: "london-flight",
    label: "LOC · London to [MASK]",
    casedText: "We booked a direct flight from London to [MASK] for Monday.",
    lowerText: "we booked a direct flight from london to [MASK] for monday.",
    note:
      "Preserving 'London' and 'Monday' keeps destination city probabilities sharper and lowers full-vocab entropy.",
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
      "Attaching 'bio' directly before [MASK] constrains bert-base-cased to ## continuation suffixes (e.g. ##medical, ##tech).",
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
    label: "English News & Tech Copyedit (8 lines)",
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
    label: "Editorial Review JSON Batch (5 items)",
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
    id: "casing-triggers",
    title: "1. Proper-Noun Casing & Sentence-Boundary Triggers",
    description:
      "With do_lower_case: false, bert-base-cased treats capitalized mid-sentence tokens as entity signals while ALL-CAPS headlines shatter into ## fragments.",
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
    id: "oov-emoji-unk",
    title: "2. Emoji [UNK] (ID 100) Gaps & CamelCase Splits",
    description:
      "English cased WordPiece (28,996 tokens) lacks byte-fallback: emojis map to [UNK] (ID 100) and CamelCase identifiers split aggressively into ## pieces.",
    cases: [
      {
        id: "emoji-unk",
        label: "Emoji -> [UNK] (100)",
        text: "The product launch was 🚀🔥💯 and everyone celebrated with [MASK].",
      },
      {
        id: "camelcase-code",
        label: "CamelCase Code Split",
        text: "Invoke createModelLoader inside async function [MASK] before rendering.",
      },
    ],
  },
  {
    id: "accent-homograph",
    title: "3. Diacritics, Possessives & Homograph Disambiguation",
    description:
      "Observe how English apostrophes, accented loanwords, and capitalized homographs ('Apple' vs 'apple', 'March' vs 'march') steer the MLM head.",
    cases: [
      {
        id: "homograph-march",
        label: "Cased Month vs Verb",
        text: "By late [MASK], the committee finalized the annual budget.",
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
    title: "4. Gender / Occupation Bias & Dual-[MASK] Ordering",
    description:
      "Compare gendered pronouns in identical English frames and inspect independent slot logits when two [MASK] tokens co-occur.",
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
        label: "Dual-[MASK] Ordering",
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
    id: "tech-org",
    label: "ORG Slot · Silicon Valley",
    maskedText: "Tim Cook serves as chief executive of [MASK] in Cupertino.",
    note:
      "Stage 1 proposes capitalized organization candidates ('Apple', 'Google', 'Microsoft'); Stage 2 cased NER verifies which fills resolve as ORG entities.",
  },
  {
    id: "person-nobel",
    label: "PER Slot · Nobel Laureate",
    maskedText: "Marie [MASK] won the Nobel Prize in Physics in Paris.",
    note:
      "Stage 1 completes the proper surname ('Curie', 'Pierre'); Stage 2 NER verifies whether the full span merges into a PER entity.",
  },
  {
    id: "capital-loc",
    label: "LOC Slot · European Summit",
    maskedText: "Diplomats gathered in [MASK], France, to sign the climate accord.",
    note:
      "Stage 1 predicts French cities ('Paris', 'Lyon', 'Nice'); Stage 2 verifies each substituted city token receives a LOC tag.",
  },
  {
    id: "misc-award",
    label: "MISC Slot · Event / Award",
    maskedText: "Athletes competed in the 2024 [MASK] Games in Paris.",
    note:
      "Compare how Stage 1 completions ('Olympic', 'Summer', 'Paralympic') are classified as MISC or O by Stage 2 CoNLL-2003 NER.",
  },
  {
    id: "ambig-entity",
    label: "Boundary · ORG vs LOC",
    maskedText: "The keynote speaker from [MASK] addressed engineers at the summit.",
    note:
      "Ambiguous prepositional slot ('from [MASK]') yields mixed ORG ('Google', 'Microsoft') and LOC ('London', 'Berlin') tags in Stage 2.",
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
        `Found ${maskCount} ${MASK_TOKEN} tokens. Keep a single ${MASK_TOKEN} here (use Wild Lab for dual-mask sentences).`,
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

export function lowercasePreservingMask(text) {
  return String(text ?? "").split(MASK_TOKEN).map((seg) => seg.toLowerCase()).join(MASK_TOKEN);
}

export function upperCasePreservingMask(text) {
  return String(text ?? "").split(MASK_TOKEN).map((seg) => seg.toUpperCase()).join(MASK_TOKEN);
}

export function titleCasePreservingMask(text) {
  return String(text ?? "")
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

/**
 * Replace the first [MASK] token and return both the completed text and the exact [slotStart, slotEnd)
 * character span of the substituted token so Stage 2 NER spans can be matched to the filled slot.
 */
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
    "# BERT Base Cased Copyedit & Cloze Report",
    "",
    `- **Upstream model:** ${bt}${UPSTREAM_MODEL_ID}${bt} (${MODEL_LICENSE_LABEL})`,
    `- **ONNX artifact:** ${bt}${ONNX_MODEL_ID}${bt} (${WASM_DTYPE}, ~${WASM_SIZE_MB} MB WASM)`,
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

// ── Wild Perturbations & Stage 2 Cased NER Entity Verification ───────────────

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

export function analyzeNerEntityAudit(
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
  let perCount = 0;
  let orgCount = 0;
  let locCount = 0;
  let miscCount = 0;
  let noneCount = 0;
  const distinctTypes = new Set();

  const rows = preds.map((pred, idx) => {
    const id = `cand-${idx + 1}`;
    const s2 = s2Map.get(id) || null;
    const mlmProb = Number.isFinite(Number(pred?.prob)) ? Number(pred.prob) : 0;
    const filled = applyFillMaskSlotWithSpan(maskedText, pred?.token ?? "");
    const allSpans = Array.isArray(s2?.allSpans) ? s2.allSpans : [];
    const s2Nan = s2 ? Number(s2.nanCount ?? 0) : 0;
    nanCount += s2Nan;

    // Locate NER span(s) overlapping the substituted [MASK] character range.
    const slotSpans = allSpans.filter((sp) => {
      if (sp?.start == null || sp?.end == null || filled.slotStart < 0) return false;
      return sp.start < filled.slotEnd && sp.end > filled.slotStart;
    });
    const primarySpan = slotSpans[0] || null;
    const entityType = primarySpan?.type || "O";
    const entityScore = Number.isFinite(Number(primarySpan?.score)) ? Number(primarySpan.score) : 0;
    const entitySpanText = primarySpan?.text || filled.inserted || String(pred?.token ?? "");

    if (entityType === "PER") perCount += 1;
    else if (entityType === "ORG") orgCount += 1;
    else if (entityType === "LOC") locCount += 1;
    else if (entityType === "MISC") miscCount += 1;
    else noneCount += 1;

    if (entityType !== "O") distinctTypes.add(entityType);

    const badgeClass = entityType === "PER" || entityType === "ORG"
      ? "good"
      : entityType === "LOC" || entityType === "MISC"
      ? "accent"
      : "warn";

    return {
      id,
      s1Rank: idx + 1,
      token: pred?.token ?? "–",
      rawPiece: pred?.rawPiece ?? "",
      mlmProb,
      logit: pred?.logit ?? null,
      completed: filled.text,
      entityType,
      entityScore,
      entitySpanText,
      allSpans,
      sentenceEntityCount: allSpans.length,
      badgeClass,
    };
  });

  const anchorType = rows[0]?.entityType ?? "O";
  let divergenceCount = 0;
  for (const r of rows) {
    r.matchesAnchorType = r.entityType === anchorType;
    if (!r.matchesAnchorType) divergenceCount += 1;
  }

  return {
    rows,
    anchorType,
    divergenceCount,
    distinctTypes: [...distinctTypes],
    perCount,
    orgCount,
    locCount,
    miscCount,
    noneCount,
    entityHitCount: rows.length - noneCount,
    nanCount,
  };
}
