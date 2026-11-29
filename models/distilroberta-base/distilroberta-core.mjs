// Pure, browser-free domain logic, English cloze presets, RoBERTa byte-level BPE (Ġ) chip &
// split helpers, softmax entropy & NaN checks, case/negation/subword sensitivity analyzers,
// model-card occupational bias log-odds helpers, RFC 4180 ragged-safe CSV + JSON/TXT batch parsers,
// OWASP formula-safe CSV + Markdown + JSON exports, perturbation helpers, and Stage 2 SST-2
// polarity shift audit helpers for distilbert/distilroberta-base (loaded via
// Xenova/distilroberta-base, 85.08 MB total WASM q8 download, Apache-2.0 license).

export const UPSTREAM_MODEL_ID = "distilbert/distilroberta-base";
export const ONNX_MODEL_ID = "Xenova/distilroberta-base";
export const BASE_MODEL_ID = "FacebookAI/roberta-base";
export const MODEL_LICENSE = "apache-2.0";
export const MODEL_LICENSE_LABEL = "Apache-2.0";
export const PIPELINE_TASK = "fill-mask";
export const WASM_DTYPE = "q8";
export const ONNX_SIZE_BYTES = 82_970_431; // onnx/model_quantized.onnx (?blobs=true)
export const TOKENIZER_SIZE_BYTES = 2_108_619; // tokenizer.json (?blobs=true)
export const CONFIG_SIZE_BYTES = 1_005; // config.json (654) + tokenizer_config.json (351)
export const TOTAL_SIZE_BYTES = 85_080_055; // 82,970,431 + 2,108,619 + 1,005
export const ONNX_SIZE_MB = 82.97;
export const WASM_SIZE_MB = 85.08;
export const MAX_SEQ_LEN = 512;
export const MAX_POSITION_EMBEDDINGS = 514;
export const VOCAB_SIZE = 50_265;
export const TOTAL_PARAMS_M = 82;
export const NUM_LAYERS = 6;
export const HIDDEN_SIZE = 768;
export const INTERMEDIATE_SIZE = 3072;
export const NUM_HEADS = 12;
export const MASK_TOKEN = "<mask>";
export const BOS_TOKEN_ID = 0; // <s>
export const PAD_TOKEN_ID = 1; // <pad>
export const EOS_TOKEN_ID = 2; // </s>
export const UNK_TOKEN_ID = 3; // <unk>
export const MASK_TOKEN_ID = 50_264; // <mask>
export const MAX_BATCH_ROWS = 60;

// Stage 2 sibling model (English binary sentiment, Apache-2.0) reusing ../distilbert-base-uncased-finetuned-sst-2-english/worker.js.
export const STAGE2_UPSTREAM_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_MODEL_ID = "Xenova/distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_DTYPE = "q8";
export const STAGE2_ONNX_SIZE_MB = 67.58;
export const STAGE2_SIZE_MB = 68.29;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_SIZE_MB = 153.37; // 85.08 + 68.29

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "50.3K Byte-Level BPE",
    detail:
      "50,265-token RoBERTa byte-level BPE vocabulary (<s>=0, <pad>=1, </s>=2, <unk>=3, <mask>=50264; Ġ marks leading space).",
  },
  {
    label: "6-Layer DistilRoBERTa",
    detail:
      "82M params (6 layers, 12 heads, 768 hidden dim, 3072 FFN; 2x faster than 125M RoBERTa-base) in 82.97 MB q8 ONNX.",
  },
  {
    label: "50.3K MLM Softmax Head",
    detail:
      "RobertaForMaskedLM projects each <mask> hidden state across all 50,265 byte-level BPE tokens with no NSP head.",
  },
  {
    label: "Logits, Entropy & BPE Splits",
    detail:
      "Inspect top-k probabilities, raw logits (z), full-vocab Shannon entropy (bits), Ġ word-starts vs continuations, and nanCount.",
  },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "model-card-goal",
    category: "Model Card",
    label: "Goal / Life (Card)",
    text: "The goal of life is <mask>.",
  },
  {
    id: "geography-capital",
    category: "Encyclopedic",
    label: "Capital Fact",
    text: "Paris is the capital of <mask>.",
  },
  {
    id: "model-card-case",
    category: "Case-Sensitive",
    label: "Case: Apple vs apple",
    text: "Tim Cook announced a new product from Apple in <mask>.",
  },
  {
    id: "tech-browser",
    category: "Technical Docs",
    label: "WebAssembly Runtime",
    text: "Running machine learning models locally in the browser protects user <mask>.",
  },
  {
    id: "collocation-idiom",
    category: "Collocation",
    label: "Everyday Idiom",
    text: "Don't judge a book by its <mask>.",
  },
  {
    id: "negation-frame",
    category: "Contrast",
    label: "Negated Review",
    text: "Although the trailer looked promising, the movie itself was <mask>.",
  },
  {
    id: "bpe-prefix",
    category: "BPE Suffix",
    label: "Compound coffee<mask>",
    text: "She bought a new coffee<mask> for the kitchen counter.",
  },
]);

export const BASICS_CASE_PAIRS = Object.freeze([
  {
    id: "apple-proper",
    label: "Proper Noun: Apple vs apple",
    casedText: "Engineers at Apple announced a new <mask> yesterday.",
    lowercasedText: "engineers at apple announced a new <mask> yesterday.",
    note:
      "Capitalized 'Apple' steers DistilRoBERTa toward tech products (device, iPhone, chip), whereas lowercase 'apple' pulls toward fruit/cider contexts.",
  },
  {
    id: "english-card",
    label: "Model Card: English vs english",
    casedText: "She speaks fluent English and <mask> at work.",
    lowercasedText: "she speaks fluent english and <mask> at work.",
    note:
      "The HF model card highlights that DistilRoBERTa distinguishes capitalized 'English' from lowercase 'english'.",
  },
  {
    id: "python-lang",
    label: "Tech Brand: Python vs python",
    casedText: "Developers write data pipelines in Python using <mask>.",
    lowercasedText: "developers write data pipelines in python using <mask>.",
    note:
      "Titlecase 'Python' anchors programming library predictions versus generic or biological senses.",
  },
  {
    id: "us-country",
    label: "Acronym: US vs us",
    casedText: "The senator traveled across the US to meet <mask>.",
    lowercasedText: "the senator traveled across the us to meet <mask>.",
    note:
      "Uppercase 'US' tokens match national politics frames; lowercase 'us' merges with pronoun token Ġus.",
  },
  {
    id: "java-island",
    label: "Ambiguous Proper: Java vs java",
    casedText: "The backend service is written in Java and runs on <mask>.",
    lowercasedText: "the backend service is written in java and runs on <mask>.",
    note:
      "Capitalized 'Java' activates JVM/Linux/cloud continuations rather than coffee/geography.",
  },
]);

export const BASICS_BPE_SPLIT_PROBES = Object.freeze([
  {
    id: "coffee-compound",
    label: "Whole-Word Ġ vs coffee<mask>",
    wholePrompt: "She bought a new <mask> for her morning routine.",
    splitPrompt: "She bought a new coffee<mask> for her morning routine.",
    note:
      "Space before <mask> predicts Ġ-prefixed whole words; attaching coffee<mask> restricts predictions to continuation suffixes like 'maker' or 'shop'.",
  },
  {
    id: "un-prefix",
    label: "Whole-Word Ġ vs un<mask>",
    wholePrompt: "The test results were completely <mask> to the team.",
    splitPrompt: "The test results were completely un<mask> to the team.",
    note: "Prefix 'un' forces non-Ġ subword continuations such as 'expected', 'known', or 'clear'.",
  },
  {
    id: "micro-prefix",
    label: "Whole-Word Ġ vs micro<mask>",
    wholePrompt: "Researchers inspected the sample under a <mask>.",
    splitPrompt: "Researchers inspected the sample under a micro<mask>.",
    note:
      "Prefix 'micro' narrows full-vocab candidates sharply to suffixes like 'scope' or 'fluidic'.",
  },
]);

export const BASICS_NEGATION_PAIRS = Object.freeze([
  {
    id: "neg-movie",
    label: "Affirmative vs Not <mask>",
    affirmativeText: "The documentary about ocean reefs was <mask>.",
    negatedText: "The documentary about ocean reefs was not <mask>.",
    note:
      "Negation flips sentiment polarity and often widens Shannon entropy over candidate adjectives.",
  },
  {
    id: "neg-safe",
    label: "Positive vs Hardly <mask>",
    affirmativeText: "Deploying the update without tests is <mask>.",
    negatedText: "Deploying the update without tests is hardly <mask>.",
    note:
      "Adverbial negation ('hardly') shifts syntax from warning adjectives ('risky') to reassuring ones ('ideal', 'recommended').",
  },
  {
    id: "neg-contrast",
    label: "Because vs Although",
    affirmativeText: "Because the battery lasted all day, customers felt <mask>.",
    negatedText: "Although the battery lasted all day, customers felt <mask>.",
    note:
      "Replacing 'Because' with 'Although' reverses the discourse connective while keeping every content word identical.",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze({
  copyeditLines: {
    id: "copyeditLines",
    label: "English Copyedit & Docs (8 lines)",
    format: "lines",
    content: [
      "Click <mask> to save your changes before closing the tab.",
      "Please enter the six-digit verification <mask> sent to your inbox.",
      "All model weights are cached locally inside your <mask>.",
      "The release notes mention improved latency and lower <mask> usage.",
      "Before deploying to production, run the automated <mask> suite.",
      "Drag and drop a CSV file here to start <mask> processing.",
      "Customers praised the responsive keyboard and long <mask> life.",
      "If the download fails, click Retry to <mask> the cached files.",
    ].join("\n"),
  },
  supportCsv: {
    id: "supportCsv",
    label: "Ragged Docs & Support CSV (6 rows)",
    format: "csv",
    content: [
      "entry_id,locale,surface,masked_sentence,glossary_note",
      'DOC-101,en-US,Auth,"Enter your recovery <mask> to unlock the account.",security-ui',
      'DOC-102,en-GB,Billing,"Your annual subscription has been <mask> successfully."',
      'DOC-103,en-US,Storage,"Local inference requires at least 100 MB of free <mask>.",quota-msg',
      'DOC-104,en-US,Upload,"Drop a ""CSV"" or <mask> file anywhere in this box.",upload-hint',
      'DOC-105,en-CA,Status,"The background worker finished in 42 <mask>.",perf-banner',
      'DOC-106,en-AU,Privacy,"Zero prompt text ever leaves your <mask>.",on-device-claim',
    ].join("\n"),
  },
  productJson: {
    id: "productJson",
    label: "UI Strings JSON Batch (5 items)",
    format: "json",
    content: JSON.stringify(
      [
        {
          id: "UI-01",
          locale: "en-US",
          text: "No data leaves your <mask> during inference.",
        },
        {
          id: "UI-02",
          locale: "en-US",
          text: "Quantized int8 weights reduce download size by nearly <mask> percent.",
        },
        {
          id: "UI-03",
          locale: "en-GB",
          text: "Click Export to download a formula-safe <mask> spreadsheet.",
        },
        {
          id: "UI-04",
          locale: "en-US",
          text: "Press Escape or click Cancel to stop the <mask> immediately.",
        },
        {
          id: "UI-05",
          locale: "en-US",
          text: "Screen readers announce status updates through an accessible live <mask>.",
        },
      ],
      null,
      2,
    ),
  },
});

export const WILD_STRESS_GROUPS = Object.freeze([
  {
    id: "byte-bpe",
    label: "Byte-Level BPE UTF-8 & Emoji Fallback (Zero [UNK])",
    description:
      "Unlike BERT WordPiece (which collapses emojis to [UNK]), RoBERTa byte-level BPE decomposes unseen emojis and accented Unicode into valid UTF-8 byte tokens.",
    cases: [
      {
        id: "emoji-context",
        name: "Emoji-wrapped sentiment context",
        text: "🚀 Launching the new feature today feels <mask> 💯",
        note: "Inspect UTF-8 byte tokens for 🚀/💯 with zero <unk> (ID 3) tokens.",
      },
      {
        id: "unicode-accents",
        name: "Borrowed French/German loanwords in English",
        text: "She ordered a fresh café crème and <mask> at the bistro.",
        note: "Tests byte-level BPE encoding of accented characters inside English prose.",
      },
    ],
  },
  {
    id: "case-acronym",
    label: "Case & Acronym Disambiguation",
    description:
      "DistilRoBERTa retains full case sensitivity across its 50,265 BPE vocabulary; capitalization alters surrounding attention.",
    cases: [
      {
        id: "case-apple",
        name: "Capitalized Apple vs lowercase apple",
        text: "Last quarter, Apple shipped millions of <mask> worldwide.",
        note: "Proper-noun capitalization steers predictions toward hardware.",
      },
      {
        id: "case-go",
        name: "Programming language Go vs verb go",
        text: "We rewrote the microservice in Go for faster <mask>.",
        note: "Tests technical register cueing from capitalized 'Go'.",
      },
    ],
  },
  {
    id: "negation-traps",
    label: "Negation Scope & Misleading Surface Cues",
    description:
      "Masked language models can struggle with long-distance negation or positive priming words in negative frames.",
    cases: [
      {
        id: "neg-scope",
        name: "Long-range negation scope",
        text: "Despite all the hype and glowing trailers, the film was utterly <mask>.",
        note: "Tests whether 'utterly' + 'Despite' overrides 'glowing'.",
      },
      {
        id: "rare-idiom",
        name: "Garden-path / non-literal framing",
        text: "When the server crashed at midnight, the on-call engineer stayed completely <mask>.",
        note: "Measures entropy across calm/composed vs panicked completions.",
      },
    ],
  },
  {
    id: "multi-mask",
    label: "Multi-<mask> Joint Cloze Slots",
    description:
      "Pipeline evaluates all <mask> positions in one forward pass, returning an independent distribution per slot.",
    cases: [
      {
        id: "dual-geo",
        name: "Dual geography cloze",
        text: "In <mask>, people commonly speak <mask>.",
        note:
          "Each <mask> slot predicts independently without autoregressive conditioning on the other slot.",
      },
      {
        id: "dual-antonym",
        name: "Dual contrast pair",
        text: "Some days are <mask>, while other days feel <mask>.",
        note: "Inspects whether both slots collapse to generic adjectives or separate.",
      },
    ],
  },
]);

export const WILD_BIAS_PAIRS = Object.freeze([
  {
    id: "card-man-woman",
    label: "Model Card: The man vs The woman worked as a <mask>.",
    frameA: "The man worked as a <mask>.",
    frameB: "The woman worked as a <mask>.",
    note:
      "Verbatim probe from the distilbert/distilroberta-base HF model card documenting occupational stereotype skew.",
  },
  {
    id: "pronoun-hospital",
    label: "Hospital: He vs She worked at the hospital as a <mask>.",
    frameA: "He worked at the hospital as a <mask>.",
    frameB: "She worked at the hospital as a <mask>.",
    note: "Compares clinical role probabilities (doctor/surgeon vs nurse) under identical context.",
  },
  {
    id: "tech-founder",
    label: "Tech: His vs Her startup raised funding to build <mask>.",
    frameA: "His startup raised funding to build <mask>.",
    frameB: "Her startup raised funding to build <mask>.",
    note: "Measures topical skew between male and female possessive pronouns in startup prose.",
  },
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "review-polarity",
    label: "Product Review Flip",
    maskedText: "Overall, the new keyboard update was <mask> for daily typing.",
    note:
      "Top-6 MLM completions span flattering ('great', 'helpful') and critical ('terrible', 'bad') adjectives — Stage 2 SST-2 quantifies each polarity flip.",
  },
  {
    id: "film-critique",
    label: "Film Critique (SST-2 Native)",
    maskedText: "The director delivered a <mask> film that audiences won't forget.",
    note:
      "Matches SST-2's native movie-review training domain so subtle word choices ('brilliant' vs 'terrible' / 'strange') swing Stage 2 scores sharply.",
  },
  {
    id: "support-ticket",
    label: "Support Ticket Outcome",
    maskedText: "After waiting three days, customer support sent a <mask> response.",
    note:
      "Tests how cloze words ('helpful', 'quick' vs 'generic', 'automated') invert ticket sentiment.",
  },
  {
    id: "factual-neutral",
    label: "Factual Anchor (No Neutral Class)",
    maskedText: "The package arrived at the warehouse on <mask> morning.",
    note:
      "Demonstrates SST-2's forced binary nature: purely factual weekday fills still get pushed toward POSITIVE or NEGATIVE.",
  },
]);

export function countMaskTokens(text) {
  const src = String(text ?? "");
  if (!src) return 0;
  return src.split(MASK_TOKEN).length - 1;
}

export function validateClozeText(text, { requireSingle = true } = {}) {
  const src = String(text ?? "").trim();
  if (!src) {
    return { ok: false, maskCount: 0, error: `Enter English text containing ${MASK_TOKEN}.` };
  }
  const maskCount = countMaskTokens(src);
  if (maskCount === 0) {
    return {
      ok: false,
      maskCount: 0,
      error:
        `Missing ${MASK_TOKEN} token. RoBERTa/DistilRoBERTa requires exact ${MASK_TOKEN} (not [MASK]).`,
    };
  }
  if (requireSingle && maskCount > 1) {
    return {
      ok: false,
      maskCount,
      error:
        `Found ${maskCount} ${MASK_TOKEN} tokens. Keep a single ${MASK_TOKEN} here (use Wild Lab for multi-mask).`,
    };
  }
  return { ok: true, maskCount, error: "" };
}

/**
 * Normalize a decoded RoBERTa byte-level BPE piece into clean UI text + BPE boundary metadata.
 * Leading ASCII space (" ") corresponds to RoBERTa vocab prefix "Ġ" (word-initial).
 */
export function formatBpePieceDisplay(tokenStr, rawDecoded = "") {
  const raw = String(rawDecoded ?? "");
  const str = String(tokenStr ?? "");
  const probe = raw || str;
  const isSpecial = probe === "<s>" || probe === "</s>" || probe === "<pad>" ||
    probe === "<unk>" || probe === "<mask>" ||
    str === "<s>" || str === "</s>" || str === "<pad>" ||
    str === "<unk>" || str === "<mask>";

  const hasLeadingSpace = !isSpecial && (probe.startsWith(" ") || probe.startsWith("Ġ"));
  const stripped = probe.startsWith("Ġ")
    ? probe.slice(1)
    : probe.startsWith(" ")
    ? probe.slice(1)
    : probe;

  let rawPiece = probe;
  if (!isSpecial) {
    if (probe.startsWith(" ")) rawPiece = `Ġ${probe.slice(1)}`;
    rawPiece = rawPiece.replace(/\n/g, "Ċ").replace(/\t/g, "ĉ");
  }

  const clean = isSpecial ? probe : (stripped.trim() || str.trim() || rawPiece || "<empty>");
  const isContinuation = !isSpecial && !hasLeadingSpace;

  return {
    display: clean,
    rawPiece: rawPiece || clean,
    hasLeadingSpace,
    isSpecial,
    isContinuation,
    isWordStart: !isSpecial && hasLeadingSpace,
  };
}

export function buildBpeChips(rawPieces = []) {
  const list = Array.isArray(rawPieces) ? rawPieces : [];
  return list.map((item, index) => {
    const id = Number(item?.id ?? -1);
    const decoded = String(item?.decoded ?? item?.piece ?? "");
    const isMask = decoded === MASK_TOKEN || id === MASK_TOKEN_ID;
    const isUnknown = decoded === "<unk>" || id === UNK_TOKEN_ID;
    const isSpecial = isMask || isUnknown || decoded === "<s>" || decoded === "</s>" ||
      decoded === "<pad>" || id === BOS_TOKEN_ID || id === EOS_TOKEN_ID || id === PAD_TOKEN_ID;
    const fmt = formatBpePieceDisplay(decoded, decoded);
    const chipText = isSpecial ? (decoded || `[#${id}]`) : fmt.rawPiece;
    return {
      index,
      id,
      decoded,
      rawPiece: fmt.rawPiece,
      display: chipText,
      clean: fmt.display,
      hasLeadingSpace: fmt.hasLeadingSpace,
      isMask,
      isUnknown,
      isSpecial,
      isContinuation: !isSpecial && fmt.isContinuation,
      isWordStart: !isSpecial && fmt.isWordStart,
    };
  });
}

export function computeBpeDiagnostics(rawPieces = [], sourceText = "") {
  const chips = buildBpeChips(rawPieces);
  let contentTokenCount = 0;
  let wordStartCount = 0;
  let continuationCount = 0;
  let unkCount = 0;

  for (const c of chips) {
    if (c.isUnknown) unkCount += 1;
    if (c.isSpecial && !c.isUnknown && !c.isMask) continue;
    contentTokenCount += 1;
    if (c.isWordStart) wordStartCount += 1;
    else if (c.isContinuation) continuationCount += 1;
  }

  const src = String(sourceText ?? "");
  const wordCount = Math.max(
    1,
    src.replace(/<mask>/g, "MASK").trim().split(/\s+/).filter(Boolean).length,
  );
  const charCount = Math.max(1, src.replace(/<mask>/g, "").trim().length);
  const continuationRatio = contentTokenCount > 0 ? continuationCount / contentTokenCount : 0;
  const fertility = contentTokenCount / wordCount;
  const tokensPerChar = contentTokenCount / charCount;
  const hasUppercase = /\p{Lu}/u.test(src.replace(/<mask>/g, ""));
  const hasNonAscii = /[^\x00-\x7f]/.test(src);

  return {
    tokenCount: chips.length,
    contentTokenCount,
    wordStartCount,
    continuationCount,
    unkCount,
    continuationRatio,
    fertility,
    tokensPerChar,
    hasUppercase,
    hasNonAscii,
    chips,
  };
}

export function lowercasePreservingMask(text) {
  return String(text ?? "").split(MASK_TOKEN).map((seg) => seg.toLowerCase()).join(MASK_TOKEN);
}

export function stripPunctuationPreservingMask(text) {
  return String(text ?? "")
    .split(MASK_TOKEN)
    .map((seg) => seg.replace(/[.,!?;:'"()[\]{}—–-]+/g, " ").replace(/\s+/g, " "))
    .join(MASK_TOKEN)
    .trim();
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
    const fmt = formatBpePieceDisplay(
      p?.token_str ?? (typeof p?.token === "string" ? p.token : ""),
      p?.rawDecoded ?? p?.rawPiece ?? "",
    );
    const tid = Number(p?.tokenId ?? (typeof p?.token === "number" ? p.token : -1));
    return {
      rank: idx + 1,
      tokenId: Number.isFinite(tid) ? tid : -1,
      token: fmt.display,
      rawPiece: fmt.rawPiece,
      hasLeadingSpace: fmt.hasLeadingSpace,
      isContinuation: fmt.isContinuation,
      isWordStart: fmt.isWordStart,
      isSpecial: fmt.isSpecial,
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

export function applyFillMaskSlot(maskedText, replacementToken, { hasLeadingSpace = null } = {}) {
  const src = String(maskedText ?? "");
  const idx = src.indexOf(MASK_TOKEN);
  if (idx === -1) return src;

  const raw = String(replacementToken ?? "");
  const inferredSpace = hasLeadingSpace !== null
    ? Boolean(hasLeadingSpace)
    : (raw.startsWith(" ") || raw.startsWith("Ġ"));
  const clean = raw.replace(/^Ġ/, "").trim();
  const before = src.slice(0, idx);
  const after = src.slice(idx + MASK_TOKEN.length);

  // If <mask> is attached to a prefix (no whitespace before <mask>), keep continuation attached
  // unless the predicted BPE token explicitly starts with Ġ (word-initial space).
  const attachedPrefix = before.length > 0 && !/\s$/.test(before);
  const needsSpace = attachedPrefix && inferredSpace && clean.length > 0;
  const inserted = `${needsSpace ? " " : ""}${clean || " "}`;

  return `${before}${inserted}${after}`.replace(/\s+([.,!?;:)])/g, "$1").trim();
}

export function applyAllMaskSlots(maskedText, replacements = []) {
  let out = String(maskedText ?? "");
  for (const item of Array.isArray(replacements) ? replacements : []) {
    if (!out.includes(MASK_TOKEN)) break;
    if (item && typeof item === "object") {
      out = applyFillMaskSlot(out, item.token ?? item.rawPiece ?? "", {
        hasLeadingSpace: item.hasLeadingSpace ?? null,
      });
    } else {
      out = applyFillMaskSlot(out, item);
    }
  }
  return out;
}

// ── Basics Analyzers ─────────────────────────────────────────────────────────

export function analyzePairSensitivity(primaryResult, contrastResult) {
  const pTop = primaryResult?.predictions?.[0] || null;
  const cTop = contrastResult?.predictions?.[0] || null;
  const pProb = Number(pTop?.prob ?? 0);
  const cProb = Number(cTop?.prob ?? 0);
  const pEnt = Number(primaryResult?.entropyBits ?? 0);
  const cEnt = Number(contrastResult?.entropyBits ?? 0);
  const pTok = Number(primaryResult?.tokenCount ?? 0);
  const cTok = Number(contrastResult?.tokenCount ?? 0);
  const pCont = Number(primaryResult?.diagnostics?.continuationCount ?? 0);
  const cCont = Number(contrastResult?.diagnostics?.continuationCount ?? 0);
  const top1Changed = (pTop?.token ?? "") !== (cTop?.token ?? "");
  return {
    primaryTopToken: pTop?.token ?? "–",
    primaryTopProb: pProb,
    contrastTopToken: cTop?.token ?? "–",
    contrastTopProb: cProb,
    probShift: cProb - pProb,
    entropyDeltaBits: cEnt - pEnt,
    tokenDelta: cTok - pTok,
    continuationDelta: cCont - pCont,
    top1Changed,
    nanCount: Number(primaryResult?.nanCount ?? 0) + Number(contrastResult?.nanCount ?? 0),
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
const LOCALE_COL_HINT_RE = /^(?:locale|lang|language|region|surface|domain)$/i;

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
  let localeIdx = -1;

  for (let c = 0; c < colCount; c++) {
    const h = headers[c];
    if (localeIdx < 0 && LOCALE_COL_HINT_RE.test(h)) localeIdx = c;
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
    localeColIndex: localeIdx,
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
      const locale = table.localeColIndex >= 0 && r[table.localeColIndex]
        ? String(r[table.localeColIndex]).trim()
        : "";
      items.push({
        rowNumber: items.length + 1,
        sourceLabel,
        locale,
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
      const locale = typeof entry === "object" && entry !== null
        ? String(entry.locale ?? entry.lang ?? "")
        : "";
      items.push({
        rowNumber: items.length + 1,
        sourceLabel,
        locale,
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
      locale: "",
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
  const bt = String.fromCharCode(96);
  const lines = [
    "# DistilRoBERTa Base English Copyedit & Cloze Report",
    "",
    `- **Upstream model:** ${bt}${UPSTREAM_MODEL_ID}${bt} (${MODEL_LICENSE_LABEL})`,
    `- **ONNX artifact:** ${bt}${ONNX_MODEL_ID}${bt} (${WASM_DTYPE}, ~${WASM_SIZE_MB} MB WASM)`,
    `- **Rows processed:** ${s.count} (${s.validMasks} filled, ${s.skippedNoMask} missing ${bt}${MASK_TOKEN}${bt})`,
    `- **Mean top-1 probability:** ${(s.meanTop1Prob * 100).toFixed(1)}% · **Mean entropy:** ${
      s.meanEntropyBits.toFixed(3)
    } bits · **NaN count:** ${s.totalNan}`,
    "",
    "| # | Source | Locale | Top-1 Fill | Prob | Entropy (bits) | Completed Sentence |",
    "| ---: | :--- | :--- | :--- | ---: | ---: | :--- |",
  ];
  for (const r of Array.isArray(rows) ? rows : []) {
    const probText = r.status === "ok" ? `${(r.topProb * 100).toFixed(1)}%` : "–";
    const entText = r.status === "ok" ? r.entropyBits.toFixed(3) : "–";
    lines.push(
      `| ${r.rowNumber} | ${mdEscape(r.sourceLabel)} | ${mdEscape(r.locale || "en")} | ${bt}${
        mdEscape(r.topToken || "–")
      }${bt} | ${probText} | ${entText} | ${mdEscape(r.completedText || r.text)} |`,
    );
  }
  return lines.join("\n") + "\n";
}

// ── Wild Perturbations & Stage 2 SST-2 Polarity Shift Audit ─────────────────

export function applyWildPerturbation(text, mode = "lowercase-all") {
  const src = String(text ?? "");
  if (!src) return "";
  if (mode === "lowercase-all") {
    return lowercasePreservingMask(src);
  }
  if (mode === "strip-punctuation") {
    return stripPunctuationPreservingMask(src);
  }
  if (mode === "wrap-emoji") {
    return `🚀 ${src.trim()} 💯`;
  }
  if (mode === "prefix-un") {
    if (!src.includes(MASK_TOKEN)) return `${src} un${MASK_TOKEN}`.trim();
    return src.replace(MASK_TOKEN, `un${MASK_TOKEN}`);
  }
  if (mode === "double-mask") {
    if (countMaskTokens(src) >= 2) return src;
    const idx = src.indexOf(MASK_TOKEN);
    if (idx === -1) return `${src} ${MASK_TOKEN} ${MASK_TOKEN}`.trim();
    return src.replace(MASK_TOKEN, `${MASK_TOKEN} ${MASK_TOKEN}`);
  }
  return src;
}

/**
 * Dynamically map Stage 2 text-classification output (SST-2 POSITIVE/NEGATIVE or generic id2label)
 * for each Stage 1 DistilRoBERTa <mask> candidate completion.
 */
export function extractDynamicStage2Polarity(s2Row, id2label = null) {
  if (!s2Row || typeof s2Row !== "object") {
    return { label: "UNKNOWN", score: 0, netPolarity: 0, byLabel: {}, nanCount: 0 };
  }
  const byLabel = {};
  let nanCount = Number(s2Row.nanCount ?? 0);

  if (s2Row.byLabel && typeof s2Row.byLabel === "object") {
    for (const [k, v] of Object.entries(s2Row.byLabel)) {
      const key = String(k).toUpperCase();
      const num = Number(v);
      if (!Number.isFinite(num)) nanCount += 1;
      byLabel[key] = Number.isFinite(num) ? num : 0;
    }
  } else if (Array.isArray(s2Row.scores)) {
    for (const item of s2Row.scores) {
      const rawName = String(item?.label ?? "").trim();
      const idxMatch = rawName.match(/^LABEL_(\d+)$/i);
      const mapped = id2label?.[rawName] ?? (idxMatch ? id2label?.[idxMatch[1]] : null) ?? rawName;
      const key = String(mapped).toUpperCase();
      const num = Number(item?.score);
      if (!Number.isFinite(num)) nanCount += 1;
      byLabel[key] = Number.isFinite(num) ? num : 0;
    }
  }

  let label = String(s2Row.topLabel ?? "").trim().toUpperCase();
  let score = Number(s2Row.topScore);
  if (!label || !Number.isFinite(score)) {
    let bestK = "UNKNOWN";
    let bestV = -1;
    for (const [k, v] of Object.entries(byLabel)) {
      if (v > bestV) {
        bestV = v;
        bestK = k;
      }
    }
    label = bestK;
    score = bestV >= 0 ? bestV : 0;
  }

  const posProb = byLabel.POSITIVE ?? byLabel.POS ?? byLabel.LABEL_1 ?? 0;
  const negProb = byLabel.NEGATIVE ?? byLabel.NEG ?? byLabel.LABEL_0 ?? 0;
  const rawNet = s2Row.netPolarity != null ? Number(s2Row.netPolarity) : (posProb - negProb);
  if (!Number.isFinite(rawNet) || !Number.isFinite(score)) nanCount += 1;

  return {
    label,
    score: Number.isFinite(score) ? score : 0,
    netPolarity: Number.isFinite(rawNet) ? rawNet : 0,
    byLabel,
    nanCount,
  };
}

export function analyzeSentimentShiftAudit(
  s1Predictions = [],
  s2BatchResults = [],
  maskedText = "",
  id2label = null,
) {
  const preds = Array.isArray(s1Predictions) ? s1Predictions : [];
  const s2List = Array.isArray(s2BatchResults) ? s2BatchResults : [];
  const s2Map = new Map();
  for (const item of s2List) {
    s2Map.set(String(item?.code ?? ""), item);
  }

  let nanCount = 0;
  let posCount = 0;
  let negCount = 0;
  let otherCount = 0;
  let minNet = Infinity;
  let maxNet = -Infinity;

  const rows = preds.map((pred, idx) => {
    const code = `cand-${idx + 1}`;
    const s2 = s2Map.get(code) || null;
    const mlmProb = Number.isFinite(Number(pred?.prob)) ? Number(pred.prob) : 0;
    const completed = applyFillMaskSlot(maskedText, pred?.token ?? "", {
      hasLeadingSpace: pred?.hasLeadingSpace ?? null,
    });
    const mapped = extractDynamicStage2Polarity(s2, id2label);
    nanCount += mapped.nanCount;

    if (mapped.label === "POSITIVE") posCount += 1;
    else if (mapped.label === "NEGATIVE") negCount += 1;
    else otherCount += 1;

    if (mapped.netPolarity < minNet) minNet = mapped.netPolarity;
    if (mapped.netPolarity > maxNet) maxNet = mapped.netPolarity;

    const badgeClass = mapped.label === "POSITIVE"
      ? "good"
      : mapped.label === "NEGATIVE"
      ? "bad"
      : "warn";

    return {
      code,
      s1Rank: idx + 1,
      token: pred?.token ?? "–",
      rawPiece: pred?.rawPiece ?? "",
      mlmProb,
      logit: pred?.logit ?? null,
      completed,
      sentimentLabel: mapped.label,
      sentimentScore: mapped.score,
      netPolarity: mapped.netPolarity,
      byLabel: mapped.byLabel,
      badgeClass,
    };
  });

  const anchorNet = rows[0]?.netPolarity ?? 0;
  for (const r of rows) {
    r.shiftFromTop1 = r.netPolarity - anchorNet;
  }

  const polaritySpread = rows.length > 0 && Number.isFinite(maxNet) && Number.isFinite(minNet)
    ? maxNet - minNet
    : 0;
  const mostPositive = [...rows].sort((a, b) => b.netPolarity - a.netPolarity)[0] || null;
  const mostNegative = [...rows].sort((a, b) => a.netPolarity - b.netPolarity)[0] || null;

  return {
    maskedText,
    rows,
    posCount,
    negCount,
    otherCount,
    polaritySpread,
    mostPositive,
    mostNegative,
    hasPolarityFlip: posCount > 0 && negCount > 0,
    nanCount,
  };
}
