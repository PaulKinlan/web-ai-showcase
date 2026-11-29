// Pure, browser-free domain logic, SST-2 presets, raw logit margin & temperature-scaled
// softmax calibration, binary forced-choice diagnostics, WordPiece tokenization diagnostics,
// RFC 4180 ragged-safe CSV + JSON/TXT batch parsers, OWASP formula-safe CSV + JSON + Markdown
// export, and Stage 2 DeBERTa-v3 NLI Neutrality & Entailment Verification helpers for
// distilbert/distilbert-base-uncased-finetuned-sst-2-english (Xenova ONNX, 67.58 MB q8 WASM).

export const UPSTREAM_MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english";
export const ONNX_MODEL_ID = "Xenova/distilbert-base-uncased-finetuned-sst-2-english";
export const BASE_MODEL_ID = "distilbert/distilbert-base-uncased";
export const MODEL_LICENSE = "apache-2.0";
export const MODEL_LICENSE_DISPLAY = "Apache-2.0";
export const PIPELINE_TASK = "text-classification";
export const PARAM_COUNT = "67M";
export const WASM_DTYPE = "q8";
export const WASM_SIZE_BYTES = 67_581_197; // onnx/model_quantized.onnx (?blobs=true)
export const WASM_SIZE_MB = 67.58;
export const WASM_TOKENIZER_BYTES = 712_628; // tokenizer.json + config.json + tokenizer_config.json + special_tokens_map.json
export const WASM_TOTAL_BYTES = 68_293_825; // first-visit total download (weights + tokenizer/configs)
export const WASM_TOTAL_MB = 68.29;
export const MAX_SEQ_LEN = 512;
export const VOCAB_SIZE = 30_522;
export const DO_LOWER_CASE = true;
export const MAX_BATCH_ROWS = 60;

export const STAGE2_MODEL_ID = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_BYTES = 87_246_587; // onnx/model_quantized.onnx (?blobs=true)
export const STAGE2_SIZE_MB = 87.25;
export const STAGE2_LICENSE = "MIT";
export const COMBINED_SIZE_MB = 154.83; // 67.58 + 87.25

// Exact id2label verified from Xenova/distilbert-base-uncased-finetuned-sst-2-english/config.json.
export const ID2LABEL = Object.freeze({
  0: "NEGATIVE",
  1: "POSITIVE",
});

export const LABEL_ORDER = Object.freeze(["POSITIVE", "NEGATIVE"]);

export const LABEL_META = Object.freeze({
  POSITIVE: {
    id: 1,
    label: "POSITIVE",
    short: "Positive",
    badgeClass: "good",
    description: "Favorable sentiment, approval, praise, or positive SST-2 movie/review polarity.",
  },
  NEGATIVE: {
    id: 0,
    label: "NEGATIVE",
    short: "Negative",
    badgeClass: "bad",
    description: "Unfavorable sentiment, complaints, defects, or negative SST-2 polarity.",
  },
});

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "Uncased WordPiece",
    detail:
      "30,522-token uncased BERT vocabulary (do_lower_case: true, [CLS]=101, [SEP]=102, max 512).",
  },
  {
    label: "6-Layer DistilBERT",
    detail: "67M params (6 layers, 12 heads, 768 hidden dim, 3072 FFN) in 67.58 MB q8 WASM ONNX.",
  },
  {
    label: "SST-2 Binary Head",
    detail:
      "2-way sequence classification head fine-tuned on Stanford Sentiment Treebank v2 (no neutral class).",
  },
  {
    label: "Logits, Margin & Entropy",
    detail:
      "Outputs {0: NEGATIVE, 1: POSITIVE} logits, |z_pos - z_neg| margin, binary entropy (0-1 bit), and NaN check.",
  },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "movie-pos",
    domain: "Movie Review",
    label: "Movie · Praise",
    text: "This movie was surprisingly wonderful, witty, and deeply moving from start to finish.",
  },
  {
    id: "movie-neg",
    domain: "Movie Review",
    label: "Movie · Pan",
    text: "A total waste of two hours; wooden acting, flat dialogue, and a predictable plot.",
  },
  {
    id: "product-pos",
    domain: "Product Feedback",
    label: "Product · Delight",
    text:
      "The keyboard feels solid, connects instantly over Bluetooth, and lasts weeks per charge.",
  },
  {
    id: "support-neg",
    domain: "Support Ticket",
    label: "Support · Bug",
    text: "Checkout crashed twice with a 500 error and support closed my ticket without replying.",
  },
  {
    id: "factual-trap",
    domain: "Factual / Neutral",
    label: "Factual · Forced Choice",
    text: "The package arrived on Tuesday at 2:15 PM.",
  },
  {
    id: "litotes-pos",
    domain: "Understatement",
    label: "Double Negation",
    text: "Not bad at all; I actually ended up liking the final act.",
  },
]);

export const BASICS_CALIBRATION_SCENARIOS = Object.freeze([
  {
    id: "factual-vs-polarized",
    label: "Factual / Neutral vs Polarized (6 Sentences)",
    description:
      "Compare clear emotional movie/product sentences against purely factual sentences that have no SST-2 neutral class.",
    items: [
      {
        id: "f1",
        group: "Factual",
        expectedTone: "Neutral",
        text: "The package arrived on Tuesday at 2:15 PM.",
      },
      {
        id: "f2",
        group: "Factual",
        expectedTone: "Neutral",
        text: "The meeting is scheduled for Room 4B on the third floor.",
      },
      {
        id: "f3",
        group: "Factual",
        expectedTone: "Neutral",
        text: "The monitor weighs 4.2 kilograms and includes one DisplayPort cable.",
      },
      {
        id: "p1",
        group: "Polarized",
        expectedTone: "Positive",
        text: "An exhilarating triumph with luminous performances and razor-sharp writing.",
      },
      {
        id: "p2",
        group: "Polarized",
        expectedTone: "Negative",
        text: "Dreadful pacing and incoherent editing ruined an otherwise promising premise.",
      },
      {
        id: "p3",
        group: "Hedged",
        expectedTone: "Mixed",
        text: "The display is crisp, though the speakers sound thin at high volume.",
      },
    ],
  },
  {
    id: "movie-vs-support",
    label: "SST-2 Movie vs Product & Support (6 Sentences)",
    description:
      "Measure how logit margins separate native SST-2 movie reviews from out-of-domain support and product remarks.",
    items: [
      {
        id: "m1",
        group: "Movie",
        expectedTone: "Positive",
        text: "One of the sharpest, funniest comedies of the decade.",
      },
      {
        id: "m2",
        group: "Movie",
        expectedTone: "Negative",
        text: "Tedious, self-indulgent, and completely devoid of charm.",
      },
      {
        id: "s1",
        group: "Product",
        expectedTone: "Positive",
        text: "Setup took ninety seconds and battery life easily clears twelve hours.",
      },
      {
        id: "s2",
        group: "Support",
        expectedTone: "Negative",
        text: "My invoice was charged twice and the cancellation link returns 404.",
      },
      {
        id: "n1",
        group: "Factual",
        expectedTone: "Neutral",
        text: "Firmware version 2.4.1 ships with updated USB-C power tables.",
      },
      {
        id: "n2",
        group: "Country Bias Check",
        expectedTone: "Neutral",
        text: "This film was filmed in France.",
      },
    ],
  },
]);

export const BASICS_TEMPERATURE_PRESETS = Object.freeze([
  {
    id: "temp-neutral",
    label: "Factual Neutral",
    text: "The package arrived on Tuesday at 2:15 PM.",
  },
  {
    id: "temp-sarcasm",
    label: "Sarcastic Delay",
    text: "Yeah right, another two-hour delay, just what I needed today.",
  },
  {
    id: "temp-strong-pos",
    label: "Strong Praise",
    text: "This movie was surprisingly wonderful and deeply moving.",
  },
  {
    id: "temp-strong-neg",
    label: "Strong Criticism",
    text: "Total waste of two hours; wooden acting and a flat script.",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze({
  supportCsv: {
    id: "supportCsv",
    label: "Support & Product Triage CSV (8 Rows)",
    format: "csv",
    content: [
      "ticket_id,channel,priority,review,region_note",
      'TKT-101,AppStore,normal,"Fast sync, clean layout, and zero crashes after the update.",US',
      'TKT-102,Zendesk,high,"Export crashed twice and wiped my unsaved edits, completely unusable.","EU, escalated"',
      'TKT-103,Email,low,"Account statement Ref-4419 generated on May 3 at 09:00 UTC."',
      'TKT-104,Trustpilot,normal,"Battery lasts all week and pairing took less than ten seconds.",UK',
      'TKT-105,Zendesk,high,"Charged twice on renewal and nobody answered my ticket for five days.",US',
      'TKT-106,ProductReview,normal,"Crisp 4K screen, though the stand wobbles slightly on glass desks.",CA',
      'TKT-107,StatusLog,low,"Scheduled maintenance window runs Sunday 02:00 to 03:00 UTC."',
      'TKT-108,AppStore,normal,"Not bad at all — offline mode saved my whole flight.",AU',
    ].join("\n"),
  },
  movieLines: {
    id: "movieLines",
    label: "Movie & Product Review Queue (6 Lines)",
    format: "lines",
    content: [
      "Luminous cinematography and an unforgettable lead performance.",
      "Plodding, cliché-ridden, and an hour too long.",
      "The film runs 118 minutes and premiered in October.",
      "Whisper-quiet fan and rock-solid thermal throttling under load.",
      "Broken firmware update bricked the dock after reboot.",
      "The tripod thread fits standard quarter-inch mounting plates.",
    ].join("\n"),
  },
  productJson: {
    id: "productJson",
    label: "Customer Feedback JSON Feed (6 Items)",
    format: "json",
    content: JSON.stringify(
      [
        {
          id: "FB-201",
          channel: "web",
          review: "Noise cancellation silences the entire train commute effortlessly.",
        },
        {
          id: "FB-202",
          channel: "ios",
          review: "The login loop keeps kicking me back to onboarding every morning.",
        },
        {
          id: "FB-203",
          channel: "docs",
          review: "The enclosure measures 142 mm by 71 mm and ships in matte grey.",
        },
        {
          id: "FB-204",
          channel: "web",
          review: "Responsive support team resolved my license transfer in under an hour.",
        },
        {
          id: "FB-205",
          channel: "android",
          review: "Cheap plastic hinge snapped after three days of normal desk use.",
        },
        {
          id: "FB-206",
          channel: "web",
          review: "Great build quality, though the proprietary charger is frustrating.",
        },
      ],
      null,
      2,
    ),
  },
});

export const WILD_PROBES = Object.freeze([
  {
    id: "neutral-forced-trap",
    category: "Forced Binary Trap",
    title: "1. Neutral Factual Sentence Trap",
    hypothesis:
      "With only {NEGATIVE, POSITIVE}, purely factual statements cannot abstain and get forced onto one side.",
    text: "The package arrived on Tuesday at 2:15 PM.",
  },
  {
    id: "double-negation-litotes",
    category: "Double Negation",
    title: "2. Double Negation & Litotes",
    hypothesis:
      "Negating a negative adjective ('not bad', 'didn't dislike') tests compositional scope over lexical priors.",
    text: "Not bad at all — I honestly didn't dislike a single scene in the finale.",
  },
  {
    id: "sarcasm-irony",
    category: "Sarcasm & Irony",
    title: "3. Positive-Lexicon Sarcasm Trap",
    hypothesis:
      "Surface cues like 'just what I needed' often pull a 6-layer SST-2 encoder toward POSITIVE despite frustration.",
    text: "Yeah right, another two-hour delay, just what I needed today.",
  },
  {
    id: "mixed-clauses",
    category: "Mixed Polarity",
    title: "4. Balanced Positive + Negative Clauses",
    hypothesis:
      "Two opposing clauses in one sentence compress the logit margin |z_pos - z_neg| and raise binary entropy.",
    text: "The camera lens is remarkably sharp, yet the autofocus hunts constantly in dim light.",
  },
  {
    id: "domain-shift-fin-med",
    category: "Domain Shift",
    title: "5. Finance & Medical Domain Shift",
    hypothesis:
      "SST-2 movie-review training often misreads clinical 'negative/benign' or financial 'margin compression' jargon.",
    text:
      "Operating margins compressed 180 bps after the guidance cut, though the biopsy returned negative for malignancy.",
  },
  {
    id: "negation-flip-base",
    category: "Negation Flip (Pos)",
    title: "6a. Negation Sensitivity · Affirmative",
    hypothesis:
      "Baseline affirmative sentence paired with Probe 6b to measure exact logit-margin flip under 'did not'.",
    text: "I loved every minute of this performance and would recommend it.",
  },
  {
    id: "negation-flip-negated",
    category: "Negation Flip (Neg)",
    title: "6b. Negation Sensitivity · Negated",
    hypothesis:
      "Adding 'did not' flips SST-2 polarity from strongly POSITIVE to strongly NEGATIVE despite 'loved/recommend'.",
    text: "I did not love a single minute of this performance and would not recommend it.",
  },
]);

export const NLI_VERIFICATION_LABELS = Object.freeze([
  "neutral factual statement",
  "positive sentiment",
  "negative sentiment",
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "factual-delivery",
    label: "Factual · Package Arrival",
    text: "The package arrived at the warehouse on Tuesday at 2:15 PM.",
  },
  {
    id: "factual-release",
    label: "Factual · Release Notes",
    text: "Firmware version 2.4.1 contains 384 KB of compiled WebAssembly and supports USB-C.",
  },
  {
    id: "genuine-praise",
    label: "Positive · Movie Praise",
    text: "This movie was surprisingly wonderful, sharp, and deeply moving.",
  },
  {
    id: "genuine-complaint",
    label: "Negative · Billing Bug",
    text: "Checkout crashed twice and support closed my refund ticket without reading it.",
  },
  {
    id: "sarcasm-trap",
    label: "Sarcasm · Delay Trap",
    text: "Yeah right, another two-hour delay, just what I needed today.",
  },
]);

function clampProb(p) {
  const n = Number(p);
  if (!Number.isFinite(n)) return 0;
  return Math.min(Math.max(n, 0), 1);
}

/**
 * Compute temperature-scaled softmax probabilities from raw class logits.
 */
export function softmaxLogits(logits, temperature = 1) {
  const arr = Array.isArray(logits) ? logits.map(Number) : [];
  if (!arr.length || arr.some((x) => !Number.isFinite(x))) {
    return arr.map(() => 0);
  }
  const t = Math.max(0.05, Number(temperature) || 1);
  const scaled = arr.map((z) => z / t);
  const maxZ = Math.max(...scaled);
  const exps = scaled.map((z) => Math.exp(z - maxZ));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

/**
 * Inspect raw SST-2 logits [z_neg, z_pos] (per id2label {0: NEGATIVE, 1: POSITIVE}).
 */
export function computeLogitStats(rawLogits) {
  const arr = Array.isArray(rawLogits) ? rawLogits.map(Number) : [];
  const valid = arr.length === 2 && arr.every((v) => Number.isFinite(v));
  if (!valid) {
    return {
      logits: [0, 0],
      byLabel: { NEGATIVE: 0, POSITIVE: 0 },
      logitMargin: 0,
      signedLogitMargin: 0,
      topLogit: 0,
      secondLogit: 0,
      nanCount: arr.filter((v) => !Number.isFinite(v)).length,
    };
  }
  const byLabel = {
    NEGATIVE: arr[0],
    POSITIVE: arr[1],
  };
  const signedLogitMargin = arr[1] - arr[0];
  const logitMargin = Math.abs(signedLogitMargin);
  return {
    logits: arr,
    byLabel,
    logitMargin,
    signedLogitMargin,
    topLogit: Math.max(arr[0], arr[1]),
    secondLogit: Math.min(arr[0], arr[1]),
    nanCount: 0,
  };
}

/**
 * Normalize transformers.js SST-2 text-classification output ({ top_k: 2 }) into canonical
 * { POSITIVE, NEGATIVE } probabilities, net polarity, binary Shannon entropy (0..1 bit),
 * raw logit margin |z_pos - z_neg|, forced-choice ambiguity signal, and real NaN count.
 * Note: Xenova/distilbert-base-uncased-finetuned-sst-2-english id2label is {0: NEGATIVE, 1: POSITIVE}.
 */
export function normalizeScores(rawRows, rawLogits = null) {
  const arr = Array.isArray(rawRows) ? rawRows : rawRows ? [rawRows] : [];
  const byLabel = { POSITIVE: 0, NEGATIVE: 0 };
  let nanCount = 0;

  for (const row of arr) {
    if (!row || typeof row !== "object") continue;
    const rawNum = Number(row.score);
    if (!Number.isFinite(rawNum)) {
      nanCount += 1;
    }
    const label = String(row.label ?? "").trim().toUpperCase();
    const mappedLabel = label === "LABEL_0" ? "NEGATIVE" : label === "LABEL_1" ? "POSITIVE" : label;
    if (mappedLabel in byLabel) {
      byLabel[mappedLabel] = clampProb(rawNum);
    }
  }

  let topLabel = "POSITIVE";
  let topScore = -1;
  for (const k of LABEL_ORDER) {
    if (byLabel[k] > topScore) {
      topScore = byLabel[k];
      topLabel = k;
    }
  }
  if (topScore < 0) topScore = 0;

  const sum = byLabel.POSITIVE + byLabel.NEGATIVE;
  let entropyBits = 0;
  if (sum > 0) {
    for (const k of LABEL_ORDER) {
      const p = byLabel[k] / sum;
      if (p > 1e-12) entropyBits -= p * Math.log2(p);
    }
  }
  const normalizedEntropy = entropyBits; // binary max entropy is log2(2) = 1.0 bit
  const netPolarity = byLabel.POSITIVE - byLabel.NEGATIVE;
  const logitStats = rawLogits ? computeLogitStats(rawLogits) : null;
  if (logitStats) {
    nanCount += logitStats.nanCount;
  }

  const logitMargin = logitStats ? logitStats.logitMargin : 0;
  const lowMarginAmbiguous = Boolean(
    entropyBits >= 0.65 || (logitStats && logitMargin < 1.5),
  );

  return {
    byLabel,
    nanCount,
    topLabel,
    topScore,
    netPolarity,
    entropyBits,
    normalizedEntropy,
    rawLogits: logitStats ? logitStats.byLabel : null,
    logitsArray: logitStats ? logitStats.logits : null,
    logitMargin,
    signedLogitMargin: logitStats ? logitStats.signedLogitMargin : 0,
    lowMarginAmbiguous,
  };
}

/**
 * Summarize WordPiece tokenization telemetry from worker pieces.
 */
export function analyzeWordPieceTokens(pieces, tokenCount = 0) {
  const list = Array.isArray(pieces) ? pieces : [];
  const total = Math.max(Number(tokenCount) || 0, list.length);
  let specialCount = 0;
  let subwordCount = 0;
  let unkCount = 0;
  for (const p of list) {
    if (p?.isSpecial) specialCount += 1;
    else {
      if (p?.isSubword) subwordCount += 1;
      if (p?.isUnknown) unkCount += 1;
    }
  }
  const contentCount = Math.max(0, list.length - specialCount);
  const subwordRatio = contentCount > 0 ? subwordCount / contentCount : 0;
  return {
    tokenCount: total,
    previewCount: list.length,
    specialCount,
    contentCount,
    subwordCount,
    unkCount,
    subwordRatio,
    truncated: total > MAX_SEQ_LEN,
  };
}

/**
 * Summarize binary forced-choice calibration across Factual/Neutral vs Polarized groups.
 */
export function summarizeCalibrationBatch(items) {
  const list = Array.isArray(items) ? items : [];
  if (!list.length) {
    return {
      count: 0,
      meanConfidence: 0,
      meanMargin: 0,
      meanEntropyBits: 0,
      ambiguousCount: 0,
      factualCount: 0,
      factualMeanConfidence: 0,
      polarizedMeanConfidence: 0,
      totalNanCount: 0,
    };
  }
  let confSum = 0;
  let marginSum = 0;
  let entSum = 0;
  let ambiguousCount = 0;
  let factualCount = 0;
  let factualConfSum = 0;
  let polarizedCount = 0;
  let polarizedConfSum = 0;
  let totalNanCount = 0;

  for (const it of list) {
    const score = Number(it.topScore ?? 0);
    const margin = Number(it.logitMargin ?? 0);
    const ent = Number(it.entropyBits ?? 0);
    confSum += score;
    marginSum += margin;
    entSum += ent;
    if (it.lowMarginAmbiguous) ambiguousCount += 1;
    if (String(it.expectedTone || "").toLowerCase() === "neutral") {
      factualCount += 1;
      factualConfSum += score;
    } else {
      polarizedCount += 1;
      polarizedConfSum += score;
    }
    totalNanCount += Number(it.nanCount ?? 0);
  }

  return {
    count: list.length,
    meanConfidence: confSum / list.length,
    meanMargin: marginSum / list.length,
    meanEntropyBits: entSum / list.length,
    ambiguousCount,
    factualCount,
    factualMeanConfidence: factualCount > 0 ? factualConfSum / factualCount : 0,
    polarizedMeanConfidence: polarizedCount > 0 ? polarizedConfSum / polarizedCount : 0,
    totalNanCount,
  };
}

/**
 * Summarize batch sentiment triage metrics for Practical route.
 */
export function summarizeBatchTriage(rows) {
  const list = Array.isArray(rows) ? rows : [];
  let positiveCount = 0;
  let negativeCount = 0;
  let lowMarginCount = 0;
  let netSum = 0;
  let entropySum = 0;
  let totalNanCount = 0;

  for (const r of list) {
    if (r.topLabel === "POSITIVE") positiveCount += 1;
    else negativeCount += 1;
    if (r.lowMarginAmbiguous) lowMarginCount += 1;
    netSum += Number(r.netPolarity ?? 0);
    entropySum += Number(r.entropyBits ?? 0);
    totalNanCount += Number(r.nanCount ?? 0);
  }

  const count = list.length;
  const meanNetPolarity = count > 0 ? netSum / count : 0;
  const meanEntropyBits = count > 0 ? entropySum / count : 0;
  const positivityIndex = Math.round(((meanNetPolarity + 1) / 2) * 1000) / 10;

  return {
    count,
    positiveCount,
    negativeCount,
    lowMarginCount,
    meanNetPolarity,
    meanEntropyBits,
    positivityIndex,
    totalNanCount,
  };
}

/**
 * Full RFC 4180 CSV parser supporting quoted fields, embedded commas/newlines, and "" escapes.
 */
export function parseCsvRows(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\r") {
      if (src[i + 1] === "\n") i += 1;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }

  if (inQuotes) {
    throw new Error("Malformed CSV: unterminated quoted field.");
  }

  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }

  return rows.filter((r) => r.some((cell) => cell.trim() !== ""));
}

/**
 * Pad or truncate a ragged CSV row to exact column width.
 */
export function normalizeCsvRow(row, width) {
  const out = [];
  for (let i = 0; i < width; i++) {
    out.push(String(row?.[i] ?? ""));
  }
  return out;
}

/**
 * Inspect CSV headers, normalized rows, and the auto-detected review text column index.
 */
export function inspectCsvTable(text) {
  const rawRows = parseCsvRows(text);
  if (rawRows.length < 2) {
    throw new Error("CSV must contain a header row and at least 1 data row.");
  }
  const width = rawRows.reduce((max, r) => Math.max(max, r.length), 0);
  const headers = normalizeCsvRow(rawRows[0], width).map((h, i) => h.trim() || `col_${i + 1}`);
  const rows = rawRows.slice(1).map((r) => normalizeCsvRow(r, width));

  let suggestedColIndex = 0;
  let bestScore = -1;
  const preferredHeaderRe =
    /\b(review|comment|feedback|text|body|message|content|headline|sentence|title|quote)\b/i;

  for (let c = 0; c < width; c++) {
    const headerBonus = preferredHeaderRe.test(headers[c]) ? 1000 : 0;
    const avgLen = rows.reduce((sum, r) => sum + String(r[c] || "").trim().length, 0) /
      Math.max(1, rows.length);
    const score = headerBonus + avgLen;
    if (score > bestScore) {
      bestScore = score;
      suggestedColIndex = c;
    }
  }

  return { headers, rows, suggestedColIndex };
}

/**
 * Parse lines, RFC 4180 CSV (with column auto-picker), or JSON array into batch items.
 */
export function parseBatchInput(
  rawText,
  format = "lines",
  { textColIndex = null, maxRows = MAX_BATCH_ROWS } = {},
) {
  const src = String(rawText ?? "").trim();
  if (!src) {
    throw new Error("Input queue is empty.");
  }

  if (format === "csv") {
    const table = inspectCsvTable(src);
    const colIdx =
      Number.isInteger(textColIndex) && textColIndex >= 0 && textColIndex < table.headers.length
        ? textColIndex
        : table.suggestedColIndex;

    const items = [];
    for (let r = 0; r < table.rows.length; r++) {
      const text = String(table.rows[r][colIdx] ?? "").trim();
      if (!text) continue;
      const metaParts = [];
      for (let c = 0; c < table.headers.length; c++) {
        if (c === colIdx) continue;
        const val = String(table.rows[r][c] ?? "").trim();
        if (val) metaParts.push(`${table.headers[c]}: ${val}`);
      }
      items.push({
        rowNumber: items.length + 1,
        sourceLabel: metaParts.slice(0, 2).join(" · ") || `Row ${r + 1}`,
        text,
      });
      if (items.length >= maxRows) break;
    }
    if (!items.length) {
      throw new Error(
        `Selected CSV column "${table.headers[colIdx]}" has no non-empty text cells.`,
      );
    }
    return {
      format: "csv",
      csvHeaders: table.headers,
      selectedColIndex: colIdx,
      items,
    };
  }

  if (format === "json") {
    let parsed;
    try {
      parsed = JSON.parse(src);
    } catch (err) {
      throw new Error(`Invalid JSON: ${err.message}`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.records)
      ? parsed.records
      : Array.isArray(parsed?.reviews)
      ? parsed.reviews
      : Array.isArray(parsed?.items)
      ? parsed.items
      : null;
    if (!list || !list.length) {
      throw new Error("JSON must be a non-empty array (or { records / reviews / items } array).");
    }

    const items = [];
    for (let i = 0; i < list.length; i++) {
      const entry = list[i];
      let text = "";
      let sourceLabel = `Item ${i + 1}`;
      if (typeof entry === "string") {
        text = entry.trim();
      } else if (entry && typeof entry === "object") {
        const candidate = entry.review ??
          entry.comment ??
          entry.feedback ??
          entry.text ??
          entry.body ??
          entry.message ??
          entry.headline ??
          entry.title ??
          "";
        text = String(candidate).trim();
        if (!text) {
          const firstStr = Object.values(entry).find((v) => typeof v === "string" && v.trim());
          text = firstStr ? firstStr.trim() : JSON.stringify(entry);
        }
        const labelParts = [entry.id, entry.channel, entry.source, entry.priority]
          .filter((v) => v != null && String(v).trim() !== "")
          .map(String);
        if (labelParts.length) sourceLabel = labelParts.slice(0, 2).join(" · ");
      }
      if (!text) continue;
      items.push({
        rowNumber: items.length + 1,
        sourceLabel,
        text,
      });
      if (items.length >= maxRows) break;
    }
    if (!items.length) {
      throw new Error("JSON array contained zero non-empty text records.");
    }
    return { format: "json", csvHeaders: null, selectedColIndex: null, items };
  }

  const lines = src
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .slice(0, maxRows);
  if (!lines.length) {
    throw new Error("No non-empty lines found.");
  }
  return {
    format: "lines",
    csvHeaders: null,
    selectedColIndex: null,
    items: lines.map((text, idx) => ({
      rowNumber: idx + 1,
      sourceLabel: `Line ${idx + 1}`,
      text,
    })),
  };
}

/**
 * OWASP formula-safe RFC 4180 CSV cell encoder: neutralizes leading = + - @ \t \r (even after whitespace).
 */
export function csvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/**
 * Format rows with explicit column headers (emits explicit header row even when rows.length === 0).
 */
export function formatExportCsv(rows, columns) {
  const headerLine = columns.map(csvCell).join(",");
  const bodyLines = (Array.isArray(rows) ? rows : []).map((row) =>
    columns.map((col) => csvCell(row?.[col] ?? "")).join(",")
  );
  return `${[headerLine, ...bodyLines].join("\r\n")}\r\n`;
}

export function formatExportJson(payload) {
  return `${JSON.stringify(payload, null, 2)}\n`;
}

/**
 * Format a clean Markdown digest summarizing SST-2 batch review triage results.
 */
export function formatBatchMarkdownDigest(snapshot) {
  const s = snapshot?.summary || summarizeBatchTriage([]);
  const rows = Array.isArray(snapshot?.rows) ? snapshot.rows : [];
  const lines = [
    "# DistilBERT SST-2 English Batch Triage Digest",
    "",
    `- **Upstream Model:** \`${UPSTREAM_MODEL_ID}\` (${MODEL_LICENSE_DISPLAY})`,
    `- **ONNX Artifact:** \`${ONNX_MODEL_ID}\` (${WASM_SIZE_MB} MB WASM ${WASM_DTYPE})`,
    `- **Items Scored:** ${s.count} (${s.positiveCount} POSITIVE / ${s.negativeCount} NEGATIVE · ${s.lowMarginCount} low-margin / neutral-suspect)`,
    `- **Positivity Index:** ${s.positivityIndex.toFixed(1)} / 100 · **Mean Net Polarity:** ${
      formatSignedPts(s.meanNetPolarity)
    } · **Mean Entropy:** ${s.meanEntropyBits.toFixed(3)} bits · **NaN Count:** ${s.totalNanCount}`,
    "",
    "## Scored Reviews",
    "",
    "| # | Source | Verdict | Confidence | Net Polarity | Margin / Entropy | Text |",
    "| ---: | --- | --- | ---: | ---: | ---: | --- |",
    ...rows.slice(0, 20).map((r) => {
      const conf = Number(r[r.topLabel] ?? 0) * 100;
      const cleanText = String(r.text ?? "").replace(/[\r\n|]+/g, " ");
      return `| ${r.rowNumber} | ${
        String(r.sourceLabel ?? "").replace(/\|/g, "/")
      } | ${r.topLabel} | ${conf.toFixed(1)}% | ${formatSignedPts(r.netPolarity)} | ${
        Number(r.logitMargin ?? 0).toFixed(2)
      } / ${Number(r.entropyBits ?? 0).toFixed(2)}b | ${cleanText} |`;
    }),
    "",
  ];
  return lines.join("\n");
}

/**
 * Map raw NLI 3-way probabilities dynamically from live `res.classNames` order
 * (Xenova/nli-deberta-v3-xsmall emits ["contradiction", "entailment", "neutral"]).
 */
export function mapNliClassProbabilities(nliRows, classNames) {
  const names = (
    Array.isArray(classNames) && classNames.length
      ? classNames
      : ["contradiction", "neutral", "entailment"]
  ).map((n) => String(n ?? "").trim().toLowerCase());

  const idxOf = (target, fallback) => {
    const exact = names.findIndex((n) => n === target);
    if (exact >= 0) return exact;
    const prefix = names.findIndex((n) => n.startsWith(target.slice(0, 4)));
    return prefix >= 0 ? prefix : fallback;
  };

  const indices = {
    contradiction: idxOf("contradiction", 0),
    neutral: idxOf("neutral", 1),
    entailment: idxOf("entailment", 2),
  };

  const rows = (Array.isArray(nliRows) ? nliRows : []).map((row) => {
    const probs = Array.isArray(row?.probs) ? row.probs : [];
    const logits = Array.isArray(row?.logits) ? row.logits : [];
    return {
      label: String(row?.label ?? ""),
      entailment: Number(probs[indices.entailment] ?? 0),
      neutral: Number(probs[indices.neutral] ?? 0),
      contradiction: Number(probs[indices.contradiction] ?? 0),
      entailmentLogit: Number(logits[indices.entailment] ?? 0),
      neutralLogit: Number(logits[indices.neutral] ?? 0),
      contradictionLogit: Number(logits[indices.contradiction] ?? 0),
    };
  });

  return { classNames: names, indices, rows };
}

/**
 * Reconcile Stage 1 binary SST-2 polarity ({POSITIVE, NEGATIVE} with no neutral class)
 * against Stage 2 DeBERTa-v3 Zero-Shot NLI verification hypotheses.
 */
export function reconcileBinaryWithNli(stage1Result, stage2Result, mappedNli) {
  const s1Label = stage1Result?.topLabel === "NEGATIVE" ? "NEGATIVE" : "POSITIVE";
  const s1Score = Number(stage1Result?.topScore ?? 0);
  const scored = Array.isArray(stage2Result?.scored) ? stage2Result.scored : [];
  const topNli = scored[0] || { label: "neutral factual statement", score: 0 };

  const findScore = (re) => scored.find((x) => re.test(String(x?.label ?? "")))?.score ?? 0;
  const neutralScore = findScore(/neutral|factual/i);
  const posScore = findScore(/positive/i);
  const negScore = findScore(/negative/i);

  const mappedRows = Array.isArray(mappedNli?.rows) ? mappedNli.rows : [];
  const topMapped = mappedRows.find((r) => r.label === topNli.label) || mappedRows[0] || {
    entailment: 0,
    neutral: 0,
    contradiction: 0,
  };

  const topIsNeutral = /neutral|factual/i.test(String(topNli.label || ""));
  const nliPolarity = posScore >= negScore ? "POSITIVE" : "NEGATIVE";

  let status = "Verified Polarity";
  let severity = s1Label === "POSITIVE" ? "good" : "bad";
  let effectiveTone = s1Label;
  let rationale = `Stage 2 NLI confirms ${s1Label} (${(topNli.score * 100).toFixed(1)}% score, ${
    (topMapped.entailment * 100).toFixed(1)
  }% raw entailment).`;

  if (topIsNeutral || neutralScore >= 0.45) {
    status = "Neutral Override";
    severity = "warn";
    effectiveTone = "NEUTRAL";
    rationale = `SST-2 forced ${s1Label} (${
      (s1Score * 100).toFixed(1)
    }%), but Stage 2 NLI flagged "${topNli.label}" at ${
      (Math.max(topIsNeutral ? topNli.score : 0, neutralScore) * 100).toFixed(1)
    }% — no sentiment action needed.`;
  } else if (nliPolarity !== s1Label && Math.max(posScore, negScore) >= 0.45) {
    status = "Polarity Disagreement";
    severity = "warn";
    effectiveTone = `CONTESTED (${s1Label} vs ${nliPolarity})`;
    rationale = `SST-2 predicted ${s1Label} (${
      (s1Score * 100).toFixed(1)
    }%), whereas Stage 2 NLI leaned ${nliPolarity} (${
      (Math.max(posScore, negScore) * 100).toFixed(1)
    }%) — review for sarcasm or domain shift.`;
  }

  return {
    stage1Label: s1Label,
    stage1Score: s1Score,
    stage2TopLabel: String(topNli.label || ""),
    stage2TopScore: Number(topNli.score ?? 0),
    topEntailment: Number(topMapped.entailment ?? 0),
    neutralScore,
    status,
    severity,
    effectiveTone,
    rationale,
  };
}

/**
 * Format a [-1, +1] net polarity delta in percentage points without "-0.0" artifacts.
 */
export function formatSignedPts(netValue) {
  const pts = Number(netValue ?? 0) * 100;
  const clean = !Number.isFinite(pts) || Math.abs(pts) < 0.05 ? 0 : pts;
  return `${clean > 0 ? "+" : ""}${clean.toFixed(1)} pts`;
}
