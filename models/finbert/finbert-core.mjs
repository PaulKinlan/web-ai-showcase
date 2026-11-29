// Pure, browser-free domain logic, Financial PhraseBank & SEC/earnings presets,
// raw logit / temperature calibration, financial lexicon polarity drift metrics,
// RFC 4180 ragged-safe CSV + JSON/TXT batch parsers, ticker/issuer rollup,
// OWASP formula-safe CSV + JSON + Markdown digest export, and Stage 2 NLI materiality audit helpers
// for ProsusAI/finbert (Xenova/finbert ONNX, 110.72 MB q8 WASM, CC-BY-NC-SA-4.0).

export const UPSTREAM_MODEL_ID = "ProsusAI/finbert";
export const ONNX_MODEL_ID = "Xenova/finbert";
export const BASE_MODEL_ID = "bert-base-uncased";
export const MODEL_LICENSE = "CC-BY-NC-SA-4.0";
export const PIPELINE_TASK = "text-classification";
export const WASM_DTYPE = "q8";
export const WASM_SIZE_BYTES = 110_717_965; // onnx/model_quantized.onnx (?blobs=true)
export const WASM_SIZE_MB = 110.72;
export const MAX_SEQ_LEN = 512;
export const VOCAB_SIZE = 30_522;
export const MAX_BATCH_ROWS = 60;

export const STAGE2_MODEL_ID = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 87.3;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_SIZE_MB = 198.02;

// Exact id2label verified live from Xenova/finbert/config.json:
// { "0": "positive", "1": "negative", "2": "neutral" }.
export const ID2LABEL = Object.freeze({
  0: "positive",
  1: "negative",
  2: "neutral",
});

export const LABEL_ORDER = Object.freeze(["positive", "neutral", "negative"]);

export const LABEL_META = Object.freeze({
  positive: {
    id: 0,
    label: "positive",
    title: "Positive / Bullish",
    badgeClass: "good",
    description:
      "Favorable financial performance, revenue growth, profit expansion, or upbeat guidance.",
  },
  neutral: {
    id: 2,
    label: "neutral",
    title: "Neutral / Factual",
    badgeClass: "neutral",
    description:
      "Routine SEC filings, factual disclosures, procedural announcements, or balanced prose.",
  },
  negative: {
    id: 1,
    label: "negative",
    title: "Negative / Bearish",
    badgeClass: "bad",
    description:
      "Revenue contraction, rising leverage, margin pressure, losses, or lowered guidance.",
  },
});

export const DISCLAIMER_TEXT =
  "Educational NLP demonstration of ProsusAI/finbert (CC-BY-NC-SA-4.0 non-commercial, fine-tuned on Financial PhraseBank) — NOT financial, trading, or investment advice.";

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "BERT Uncased WordPiece",
    detail:
      "30,522-token uncased WordPiece vocabulary (do_lower_case: true, max_position_embeddings: 512).",
  },
  {
    label: "12-Layer BERT Encoder",
    detail:
      "768-dim full BERT-base encoder (12 heads, ~110M params, 110.72 MB q8 ONNX on CPU WASM).",
  },
  {
    label: "FinBERT Sentiment Head",
    detail:
      "3-way softmax over {0: positive, 1: negative, 2: neutral} trained on TRC2-financial + Financial PhraseBank.",
  },
  {
    label: "Logits, Drift & Calibration",
    detail:
      "Exposes unnormalized raw logits, logit margin z1 - z2, Shannon entropy, lexicon drift, and NaN checks.",
  },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "rally-positive",
    label: "Market Rally (HF Widget)",
    text: "Stocks rallied and the British pound gained.",
  },
  {
    id: "earnings-beat",
    label: "Earnings & Margin Beat",
    text:
      "Fourth-quarter adjusted operating profit increased 18% and gross margin expanded to 74.2% on strong cloud demand.",
  },
  {
    id: "leverage-negative",
    label: "Debt & Cash-Flow Drop",
    text: "Net debt surged 40% after the leveraged buyout while free cash flow declined.",
  },
  {
    id: "sec-10q-neutral",
    label: "Routine SEC 10-Q",
    text: "The company filed its quarterly Form 10-Q with the SEC on Thursday.",
  },
  {
    id: "earnings-call-mixed",
    label: "Earnings Call Hedged",
    text:
      "Consolidated net sales rose 6% in North America, though foreign-exchange headwinds weighed on European operating margins.",
  },
]);

export const BASICS_CALIBRATION_PRESETS = Object.freeze([
  {
    id: "cal-rally",
    label: "Moderate Positive",
    text: "Stocks rallied and the British pound gained.",
  },
  {
    id: "cal-beat",
    label: "Strong Earnings Beat",
    text:
      "Operating profit rose 22% year-over-year and management raised full-year cash flow guidance.",
  },
  {
    id: "cal-debt",
    label: "Bearish Leverage",
    text: "Net debt surged 40% after the leveraged buyout while free cash flow declined.",
  },
  {
    id: "cal-10q",
    label: "SEC Filing Neutral",
    text: "The company filed its quarterly Form 10-Q with the SEC on Thursday.",
  },
  {
    id: "cal-cost-trap",
    label: "Cost-Decline Trap",
    text: "Operating costs declined 12% year-over-year while recurring gross margin expanded.",
  },
]);

export const BASICS_REGISTER_PAIRS = Object.freeze([
  {
    id: "reg-earnings",
    title: "1. Revenue & Margin Expansion",
    headlineLabel: "PhraseBank Wire Headline",
    headlineText: "Net profit jumped 19% on stronger software sales.",
    proseLabel: "SEC / Earnings-Call Prose",
    proseText:
      "During the three months ended September 30, net income increased 19% compared with the prior-year period, primarily driven by higher enterprise subscription renewals and disciplined operating expense management.",
  },
  {
    id: "reg-credit",
    title: "2. Leverage & Covenant Pressure",
    headlineLabel: "PhraseBank Wire Headline",
    headlineText: "Net debt jumped while free cash flow dropped sharply.",
    proseLabel: "SEC / Earnings-Call Prose",
    proseText:
      "Total principal indebtedness rose materially following the bridge facility draw, whereas cash provided by operating activities declined relative to the comparative quarter due to working capital outflows.",
  },
  {
    id: "reg-procedural",
    title: "3. Dividend & Routine Governance",
    headlineLabel: "PhraseBank Wire Headline",
    headlineText: "The board declared a quarterly dividend payable June 15.",
    proseLabel: "SEC / Earnings-Call Prose",
    proseText:
      "On May 2, the Board of Directors authorized a regular quarterly cash distribution of $0.24 per common share, payable on June 15 to shareholders of record at the close of business on May 25.",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze({
  transcript: {
    id: "transcript",
    label: "Earnings Call & Wire (10 lines)",
    format: "lines",
    content: [
      "$NVDA Total revenue rose 24% year-over-year to $14.8 billion, beating prior guidance.",
      "$NVDA Gross margin expanded 210 basis points to 73.6% on stronger data-center mix.",
      "$MSFT Cloud bookings grew 18% while capital expenditures remained disciplined.",
      "$AAPL Foreign-exchange headwinds reduced international revenue growth by 3 percentage points.",
      "$INTC Management lowered fourth-quarter margin guidance citing factory underutilization.",
      "$BA Net debt increased 18% after drawing on the revolving credit facility for working capital.",
      "$JPM Net interest income increased 7% as credit loss provisions remained stable.",
      "$UTIL The utility filed its quarterly Form 10-Q with the SEC on Thursday morning.",
      "$AMZN Free cash flow improved to $11.4 billion compared with $6.2 billion a year earlier.",
      "$TSLA Automotive deliveries fell 5% amid planned retooling across European assembly lines.",
    ].join("\n"),
  },
  csvFeed: {
    id: "csvFeed",
    label: "Issuer Feed CSV (Ragged-Safe)",
    format: "csv",
    content: [
      "ticker,quarter,headline,desk_note",
      'AAPL,Q3,"Services revenue climbed 14% to a quarterly record as gross margin expanded.",growth',
      'F,Q3,"Warranty recall expenses and supplier delays weighed on third-quarter operating profit.",credit watch',
      'JNJ,Q3,"The company filed its Form 10-Q and set the annual shareholder meeting for April 24."',
      'MSFT,Q3,"Azure cloud revenue jumped 29% and operating income beat consensus estimates.",cloud',
      'BA,Q3,"Net debt surged 40% while commercial aircraft deliveries declined.",leverage',
      'NVDA,Q3,"Backlog surged 35% on multi-year AI accelerator supply agreements.",compute',
    ].join("\n"),
  },
  jsonWire: {
    id: "jsonWire",
    label: "JSON Ticker Wire (6 items)",
    format: "json",
    content: JSON.stringify(
      [
        {
          ticker: "AAPL",
          quarter: "Q4",
          headline: "Operating profit rose 15% as services mix lifted gross margin.",
        },
        {
          ticker: "INTC",
          quarter: "Q4",
          headline: "Quarterly revenue missed estimates and gross margin contracted 180 bps.",
        },
        {
          ticker: "UTIL",
          quarter: "Q4",
          headline: "The board scheduled its annual general meeting for June 18.",
        },
        {
          ticker: "NVDA",
          quarter: "Q4",
          headline: "Order backlog surged 35% on multi-year enterprise supply contracts.",
        },
        {
          ticker: "FDX",
          quarter: "Q4",
          headline: "Freight volumes slowed amid port congestion and higher fuel expenses.",
        },
        {
          ticker: "JPM",
          quarter: "Q4",
          headline: "Net interest income grew 7% while credit loss provisions remained stable.",
        },
      ],
      null,
      2,
    ),
  },
});

// 6 empirical stress probe groups covering all required financial edge-cases.
export const WILD_STRESS_GROUPS = Object.freeze([
  {
    id: "double-neg-guidance",
    title: "1. Double Negatives & Beats-Lowered-Guidance Traps",
    description:
      "Contradictory clauses ('beat lowered consensus despite a 4% drop', 'not unprofitable', 'loss narrowed') test whether FinBERT follows syntactic negation or surface bearish words.",
    cases: [
      {
        id: "dn-beat-lowered",
        label: "Beat Lowered Bar",
        text:
          "Operating profit beat lowered consensus estimates despite a 4% drop in organic revenue.",
      },
      {
        id: "dn-not-unprof",
        label: "Double Negative",
        text: "The industrial division is not unprofitable this quarter.",
      },
      {
        id: "dn-loss-narrowed",
        label: "Loss Narrowed",
        text: "Quarterly operating loss narrowed sharply as unit economics improved.",
      },
    ],
  },
  {
    id: "ma-litigation",
    title: "2. M&A & Litigation Legalese",
    description:
      "Legal and corporate-action prose blends neutral procedural boilerplate with high-stakes settlement or merger risk cues.",
    cases: [
      {
        id: "ma-definitive",
        label: "HSR Merger Terms",
        text:
          "The company entered into a definitive merger agreement subject to customary HSR regulatory closing conditions.",
      },
      {
        id: "ma-litigation-settle",
        label: "Litigation Reserve",
        text:
          "Management recorded a $45M litigation reserve without admitting liability to settle the shareholder class action.",
      },
    ],
  },
  {
    id: "forward-hedging",
    title: "3. Forward-Looking Hedging & Safe-Harbor Boilerplate",
    description:
      "SEC safe-harbor disclosures pack risk nouns ('risks', 'uncertainties') into routine legal disclaimers.",
    cases: [
      {
        id: "fw-safe-harbor",
        label: "Safe-Harbor Clause",
        text:
          "Forward-looking statements involve risks and uncertainties that could cause actual results to differ materially.",
      },
      {
        id: "fw-cautious-h2",
        label: "Hedged H2 Outlook",
        text:
          "While near-term visibility remains cautious, management expects sequential margin stabilization in the second half.",
      },
    ],
  },
  {
    id: "numeric-bps-yoy",
    title: "4. Numeric BPS / YoY Ambiguity",
    description:
      "Mixed basis-point contractions paired with YoY EPS gains or leverage shifts probe numeric sensitivity.",
    cases: [
      {
        id: "num-bps-mixed",
        label: "-180 bps vs +14% EPS",
        text: "Gross margin contracted 180 bps YoY while adjusted EPS rose 14% YoY.",
      },
      {
        id: "num-leverage-bps",
        label: "+250 bps Leverage",
        text: "Net leverage moved +250 bps to 3.4x EBITDA versus -50 bps a year ago.",
      },
    ],
  },
  {
    id: "cost-vs-rev-inversion",
    title: "5. Cost-Decline vs Revenue-Decline Inversion",
    description:
      "Accounting inversion test: compare how ProsusAI/finbert scores 'costs declined' vs 'revenue declined' and inspect lexicon drift.",
    cases: [
      {
        id: "inv-cost-decline",
        label: "Costs Declined",
        text: "Operating costs declined 12% year-over-year while recurring gross margin expanded.",
      },
      {
        id: "inv-rev-decline",
        label: "Revenue Declined",
        text: "Operating revenue declined 12% year-over-year while customer churn expanded.",
      },
    ],
  },
  {
    id: "social-domain-shift",
    title: "6. General-Sentiment Mismatch vs Twitter / Social",
    description:
      "FinBERT was trained on formal analyst/news prose, not emojis, retail slang, or casual restaurant reviews.",
    cases: [
      {
        id: "soc-retail-slang",
        label: "FinTwit Slang",
        text: "OMG this earnings dip is brutal lol buying more calls anyway to the moon!",
      },
      {
        id: "soc-coffee-review",
        label: "Non-Financial Praise",
        text: "Great little coffee shop, loved the espresso and friendly staff!",
      },
    ],
  },
]);

export const RISK_MATERIALITY_LABELS = Object.freeze([
  "Earnings & Guidance",
  "Credit & Liquidity Risk",
  "M&A & Restructuring",
  "Regulatory & Litigation",
  "Routine Disclosure",
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "mm-earnings-beat",
    label: "Earnings Beat",
    text:
      "Operating profit rose 18% and gross margin expanded 190 bps in Q3 as cloud subscription revenue beat consensus.",
  },
  {
    id: "mm-credit-risk",
    label: "Credit & Liquidity Alert",
    text:
      "Net debt surged 40% after drawing on the revolving credit facility while free cash flow declined sharply.",
  },
  {
    id: "mm-ma-restruct",
    label: "M&A & Restructuring",
    text:
      "The company agreed to acquire its European payments rival for $1.4 billion and announced facility consolidation.",
  },
  {
    id: "mm-litigation",
    label: "Regulatory & Litigation",
    text:
      "Management recorded a $45 million reserve to resolve an antitrust investigation and updated regulatory disclosures.",
  },
  {
    id: "mm-routine-10q",
    label: "Routine 10-Q Filing",
    text:
      "The company filed its quarterly Form 10-Q with the SEC on Thursday and scheduled its annual meeting.",
  },
]);

const POSITIVE_FIN_LEXICON = new Set([
  "rallied",
  "gained",
  "gain",
  "gains",
  "expanded",
  "expand",
  "beat",
  "beats",
  "outperformed",
  "rose",
  "climb",
  "climbed",
  "jumped",
  "profit",
  "profitable",
  "growth",
  "grew",
  "raised",
  "improved",
  "strong",
  "stronger",
  "record",
  "stabilization",
  "surged",
]);

const NEGATIVE_FIN_LEXICON = new Set([
  "declined",
  "decline",
  "fell",
  "drop",
  "dropped",
  "debt",
  "loss",
  "losses",
  "missed",
  "lowered",
  "litigation",
  "reserve",
  "antitrust",
  "impairment",
  "downgrade",
  "headwinds",
  "contracted",
  "slowed",
  "risks",
  "uncertainties",
  "unprofitable",
  "delay",
  "delays",
  "brutal",
  "dip",
  "churn",
  "weighed",
]);

const INVERSION_NOUNS = new Set([
  "cost",
  "costs",
  "expense",
  "expenses",
  "loss",
  "losses",
  "debt",
  "leverage",
  "churn",
]);

function clampProb(p) {
  const n = Number(p);
  if (!Number.isFinite(n)) return 0;
  return Math.min(Math.max(n, 0), 1);
}

function logit(p) {
  const c = Math.min(Math.max(p, 1e-6), 1 - 1e-6);
  return Math.log(c / (1 - c));
}

function resolveRawLogitsObject(rawLogits) {
  if (!rawLogits) return null;
  if (Array.isArray(rawLogits) && rawLogits.length >= 3) {
    const z0 = Number(rawLogits[0]);
    const z1 = Number(rawLogits[1]);
    const z2 = Number(rawLogits[2]);
    if (Number.isFinite(z0) && Number.isFinite(z1) && Number.isFinite(z2)) {
      return {
        [ID2LABEL[0]]: z0,
        [ID2LABEL[1]]: z1,
        [ID2LABEL[2]]: z2,
      };
    }
    return null;
  }
  if (typeof rawLogits === "object") {
    const pos = Number(rawLogits.positive);
    const neg = Number(rawLogits.negative);
    const neu = Number(rawLogits.neutral);
    if (Number.isFinite(pos) && Number.isFinite(neg) && Number.isFinite(neu)) {
      return { positive: pos, negative: neg, neutral: neu };
    }
  }
  return null;
}

/**
 * Compute margin between top-1 and top-2 unnormalized logits (z1 - z2).
 */
export function computeLogitMargin(rawLogits) {
  const obj = resolveRawLogitsObject(rawLogits);
  if (!obj) return null;
  const vals = [obj.positive, obj.negative, obj.neutral].sort((a, b) => b - a);
  return vals[0] - vals[1];
}

/**
 * Compute temperature-scaled softmax probabilities from FinBERT raw logits
 * (accepts either [z_pos, z_neg, z_neu] per id2label {0: positive, 1: negative, 2: neutral}
 * or a { positive, negative, neutral } object).
 */
export function softmaxLogits(rawLogits, temperature = 1.0) {
  const obj = resolveRawLogitsObject(rawLogits);
  if (!obj) {
    return {
      temperature: 1.0,
      byLabel: { positive: 0, neutral: 0, negative: 0 },
      topLabel: "neutral",
      topScore: 0,
      netPolarity: 0,
      entropyBits: 0,
      normalizedEntropy: 0,
      logitMargin: null,
    };
  }
  const T = Math.min(Math.max(Number(temperature) || 1.0, 0.1), 5.0);
  const scaled = {
    positive: obj.positive / T,
    negative: obj.negative / T,
    neutral: obj.neutral / T,
  };
  const maxZ = Math.max(scaled.positive, scaled.negative, scaled.neutral);
  const expPos = Math.exp(scaled.positive - maxZ);
  const expNeg = Math.exp(scaled.negative - maxZ);
  const expNeu = Math.exp(scaled.neutral - maxZ);
  const sum = expPos + expNeg + expNeu || 1;

  const byLabel = {
    positive: expPos / sum,
    neutral: expNeu / sum,
    negative: expNeg / sum,
  };

  let topLabel = "neutral";
  let topScore = -1;
  for (const k of LABEL_ORDER) {
    if (byLabel[k] > topScore) {
      topScore = byLabel[k];
      topLabel = k;
    }
  }

  let entropyBits = 0;
  for (const k of LABEL_ORDER) {
    const p = byLabel[k];
    if (p > 1e-12) entropyBits -= p * Math.log2(p);
  }

  return {
    temperature: T,
    byLabel,
    topLabel,
    topScore: Math.max(0, topScore),
    netPolarity: byLabel.positive - byLabel.negative,
    entropyBits,
    normalizedEntropy: entropyBits / Math.log2(3),
    logitMargin: computeLogitMargin(obj),
  };
}

/**
 * Normalize transformers.js text-classification output ({ top_k: 3 }) into canonical
 * { positive, negative, neutral } probabilities per Xenova/finbert config.json
 * (id2label: {0: positive, 1: negative, 2: neutral}), plus rawLogits, logitMargin, and nanCount.
 */
export function normalizeScores(rawRows, rawLogits = null) {
  const arr = Array.isArray(rawRows) ? rawRows : rawRows ? [rawRows] : [];
  const byLabel = { positive: 0, neutral: 0, negative: 0 };
  let nanCount = 0;

  for (const row of arr) {
    if (!row || typeof row !== "object") continue;
    const rawNum = Number(row.score);
    if (!Number.isFinite(rawNum)) {
      nanCount += 1;
    }
    const label = String(row.label ?? "").trim().toLowerCase();
    const mappedLabel = label === "label_0"
      ? ID2LABEL[0]
      : label === "label_1"
      ? ID2LABEL[1]
      : label === "label_2"
      ? ID2LABEL[2]
      : label;
    if (mappedLabel in byLabel) {
      byLabel[mappedLabel] = clampProb(rawNum);
    }
  }

  let topLabel = "neutral";
  let topScore = -1;
  for (const k of LABEL_ORDER) {
    if (byLabel[k] > topScore) {
      topScore = byLabel[k];
      topLabel = k;
    }
  }
  if (topScore < 0) topScore = 0;

  const sum = byLabel.positive + byLabel.neutral + byLabel.negative;
  let entropyBits = 0;
  if (sum > 0) {
    for (const k of LABEL_ORDER) {
      const p = byLabel[k] / sum;
      if (p > 1e-12) entropyBits -= p * Math.log2(p);
    }
  }

  const normalizedEntropy = entropyBits / Math.log2(3);
  const netPolarity = byLabel.positive - byLabel.negative;
  const logOddsNet = logit(byLabel.positive) - logit(byLabel.negative);

  const logitsObj = resolveRawLogitsObject(rawLogits);
  const logitMargin = computeLogitMargin(logitsObj);

  if (logitsObj) {
    for (const v of Object.values(logitsObj)) {
      if (!Number.isFinite(v)) nanCount += 1;
    }
  }

  return {
    byLabel,
    rawLogits: logitsObj,
    logitMargin,
    nanCount,
    topLabel,
    topScore,
    netPolarity,
    logOddsNet,
    entropyBits,
    normalizedEntropy,
  };
}

/**
 * Measure divergence between naive financial lexicon counts and contextual FinBERT polarity.
 * Exposes polarity drift when negation, hedging, or accounting inversions override surface cues.
 */
export function computeFinancialLexiconDrift(text, normResult) {
  const words = String(text ?? "").toLowerCase().match(/[a-z0-9]+/g) || [];
  const matchedPositive = [];
  const matchedNegative = [];
  const matchedInversionNouns = [];

  for (const w of words) {
    if (POSITIVE_FIN_LEXICON.has(w)) matchedPositive.push(w);
    if (NEGATIVE_FIN_LEXICON.has(w)) matchedNegative.push(w);
    if (INVERSION_NOUNS.has(w)) matchedInversionNouns.push(w);
  }

  const hits = matchedPositive.length + matchedNegative.length;
  const lexiconNet = hits > 0 ? (matchedPositive.length - matchedNegative.length) / hits : 0;
  const modelNet = Number(normResult?.netPolarity ?? 0);
  const polarityDrift = modelNet - lexiconNet;
  const divergenceFlag = Math.abs(polarityDrift) >= 0.45 ||
    (lexiconNet > 0.2 && modelNet < -0.2) ||
    (lexiconNet < -0.2 && modelNet > 0.2);

  return {
    lexiconNet,
    modelNet,
    polarityDrift,
    matchedPositive,
    matchedNegative,
    matchedInversionNouns,
    divergenceFlag,
  };
}

/**
 * Split headline into non-whitespace tokens preserving order for Leave-One-Out occlusion.
 */
export function tokenizeWords(text) {
  return String(text ?? "").match(/\S+/g) || [];
}

/**
 * Build baseline + N leave-one-out masked variants for live token attribution.
 */
export function buildLeaveOneOutVariants(text) {
  const words = tokenizeWords(text);
  const variants = [words.join(" ")];
  for (let i = 0; i < words.length; i++) {
    const without = words.filter((_, j) => j !== i).join(" ");
    variants.push(without || " ");
  }
  return { words, variants };
}

/**
 * Compute Leave-One-Out word attribution deltas from live baseline + per-word variant scores.
 */
export function computeLeaveOneOutAttribution(words, baselineNorm, variantNorms) {
  const items = words.map((word, idx) => {
    const without = variantNorms[idx] || normalizeScores([]);
    const deltaNet = baselineNorm.netPolarity - without.netPolarity;
    const deltaLogOdds = baselineNorm.logOddsNet - without.logOddsNet;
    const direction = deltaNet > 0.015 ? "positive" : deltaNet < -0.015 ? "negative" : "neutral";
    return {
      index: idx,
      word,
      deltaNet,
      deltaLogOdds,
      absImpact: Math.abs(deltaNet),
      withoutLabel: without.topLabel,
      withoutNet: without.netPolarity,
      direction,
    };
  });

  const maxAbsDelta = items.reduce((m, x) => Math.max(m, x.absImpact), 0);
  const sortedPos = items.filter((x) => x.deltaNet > 0).sort((a, b) => b.deltaNet - a.deltaNet);
  const sortedNeg = items.filter((x) => x.deltaNet < 0).sort((a, b) => a.deltaNet - b.deltaNet);

  return {
    items,
    maxAbsDelta,
    topPositive: sortedPos[0] || null,
    topNegative: sortedNeg[0] || null,
  };
}

/**
 * Extract ticker/issuer identifier from explicit metadata or text tags like $AAPL / (NASDAQ: MSFT).
 */
export function extractTickerTag(text, explicitTicker = "") {
  const cleanExplicit = String(explicitTicker ?? "").trim().toUpperCase().replace(
    /[^A-Z0-9.\-]/g,
    "",
  );
  if (cleanExplicit) return cleanExplicit;
  const src = String(text ?? "");
  const cashtag = src.match(/\$([A-Z]{1,6}(?:\.[A-Z]{1,2})?)\b/);
  if (cashtag) return cashtag[1];
  const exchangeTag = src.match(/\b(?:NASDAQ|NYSE|AMEX|LSE)\s*:\s*([A-Z]{1,6})\b/);
  if (exchangeTag) return exchangeTag[1];
  return "GENERAL";
}

/**
 * Summarize scored batch items by ticker / issuer symbol for Practical rollup.
 */
export function summarizeTickerRollup(rows) {
  const list = Array.isArray(rows) ? rows : [];
  const groups = new Map();

  for (const r of list) {
    const key = extractTickerTag(r.text, r.ticker);
    let g = groups.get(key);
    if (!g) {
      g = {
        ticker: key,
        count: 0,
        positiveCount: 0,
        neutralCount: 0,
        negativeCount: 0,
        netSum: 0,
        marginSum: 0,
        marginCount: 0,
        nanCount: 0,
      };
      groups.set(key, g);
    }
    g.count += 1;
    if (r.topLabel === "positive") g.positiveCount += 1;
    else if (r.topLabel === "negative") g.negativeCount += 1;
    else g.neutralCount += 1;
    g.netSum += Number(r.netPolarity ?? 0);
    if (Number.isFinite(r.logitMargin)) {
      g.marginSum += Number(r.logitMargin);
      g.marginCount += 1;
    }
    g.nanCount += Number(r.nanCount ?? 0);
  }

  return [...groups.values()]
    .map((g) => ({
      ticker: g.ticker,
      count: g.count,
      positiveCount: g.positiveCount,
      neutralCount: g.neutralCount,
      negativeCount: g.negativeCount,
      meanNetPolarity: g.count > 0 ? g.netSum / g.count : 0,
      meanLogitMargin: g.marginCount > 0 ? g.marginSum / g.marginCount : null,
      nanCount: g.nanCount,
    }))
    .sort((a, b) => b.count - a.count || a.ticker.localeCompare(b.ticker));
}

/**
 * Summarize a batch of scored financial headlines/transcript lines into an aggregate Sentiment Index.
 */
export function summarizeSentimentIndex(rows) {
  const list = Array.isArray(rows) ? rows : [];
  let positiveCount = 0;
  let neutralCount = 0;
  let negativeCount = 0;
  let netSum = 0;
  let entropySum = 0;
  let totalNanCount = 0;

  for (const r of list) {
    if (r.topLabel === "positive") positiveCount += 1;
    else if (r.topLabel === "negative") negativeCount += 1;
    else neutralCount += 1;
    netSum += Number(r.netPolarity ?? 0);
    entropySum += Number(r.entropyBits ?? 0);
    totalNanCount += Number(r.nanCount ?? 0);
  }

  const count = list.length;
  const meanNetPolarity = count > 0 ? netSum / count : 0;
  const meanEntropyBits = count > 0 ? entropySum / count : 0;
  const sentimentIndex = Math.round(((meanNetPolarity + 1) / 2) * 1000) / 10;

  return {
    count,
    positiveCount,
    neutralCount,
    negativeCount,
    meanNetPolarity,
    meanEntropyBits,
    sentimentIndex,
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
 * Pad/truncate a ragged CSV row to exact column width.
 */
export function normalizeCsvRow(row, width) {
  const out = [];
  for (let i = 0; i < width; i++) {
    out.push(String(row?.[i] ?? ""));
  }
  return out;
}

/**
 * Inspect CSV headers, normalized rows, and the auto-detected text column index.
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
    /\b(headline|text|transcript|sentence|news|summary|body|comment|title|quote|filing)\b/i;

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
 * Parse lines, RFC 4180 CSV (with column picker support), or JSON array into batch items.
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
    const tickerColIdx = table.headers.findIndex((h) =>
      /\b(ticker|symbol|issuer|company)\b/i.test(h)
    );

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
      const explicitTicker = tickerColIdx >= 0
        ? String(table.rows[r][tickerColIdx] ?? "").trim()
        : "";
      items.push({
        rowNumber: items.length + 1,
        ticker: extractTickerTag(text, explicitTicker),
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
      : Array.isArray(parsed?.items)
      ? parsed.items
      : Array.isArray(parsed?.headlines)
      ? parsed.headlines
      : null;
    if (!list || !list.length) {
      throw new Error("JSON must be a non-empty array (or { records / items / headlines } array).");
    }

    const items = [];
    for (let i = 0; i < list.length; i++) {
      const entry = list[i];
      let text = "";
      let explicitTicker = "";
      let sourceLabel = `Item ${i + 1}`;
      if (typeof entry === "string") {
        text = entry.trim();
      } else if (entry && typeof entry === "object") {
        const candidate = entry.headline ??
          entry.text ??
          entry.transcript ??
          entry.sentence ??
          entry.body ??
          entry.message ??
          entry.title ??
          "";
        text = String(candidate).trim();
        if (!text) {
          const firstStr = Object.values(entry).find((v) => typeof v === "string" && v.trim());
          text = firstStr ? firstStr.trim() : JSON.stringify(entry);
        }
        explicitTicker = String(entry.ticker ?? entry.symbol ?? entry.issuer ?? "").trim();
        const labelParts = [entry.ticker, entry.source, entry.quarter, entry.id]
          .filter((v) => v != null && String(v).trim() !== "")
          .map(String);
        if (labelParts.length) sourceLabel = labelParts.slice(0, 2).join(" · ");
      }
      if (!text) continue;
      items.push({
        rowNumber: items.length + 1,
        ticker: extractTickerTag(text, explicitTicker),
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
      ticker: extractTickerTag(text),
      sourceLabel: `Line ${idx + 1}`,
      text,
    })),
  };
}

/**
 * OWASP formula-safe RFC 4180 CSV cell encoder: neutralizes leading = + - @ \t \r (even after whitespace)
 * to prevent spreadsheet CSV/DDE formula injection.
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
 * Format a clean Markdown digest summarizing scored batch financial lines and ticker/issuer rollup.
 */
export function formatBatchMarkdownDigest(snapshot) {
  const s = snapshot?.summary || summarizeSentimentIndex([]);
  const rollups = Array.isArray(snapshot?.tickerRollup) ? snapshot.tickerRollup : [];
  const rows = Array.isArray(snapshot?.rows) ? snapshot.rows : [];
  const lines = [
    "# FinBERT Earnings & Market Sentiment Digest",
    "",
    `- **Upstream Model:** \`${UPSTREAM_MODEL_ID}\` (${MODEL_LICENSE})`,
    `- **ONNX Artifact:** \`${ONNX_MODEL_ID}\` (${WASM_SIZE_MB} MB WASM ${WASM_DTYPE})`,
    `- **Items Scored:** ${s.count} (${s.positiveCount} positive / ${s.neutralCount} neutral / ${s.negativeCount} negative)`,
    `- **Sentiment Index:** ${s.sentimentIndex.toFixed(1)} / 100 · **Mean Net Polarity:** ${
      formatSignedPts(s.meanNetPolarity)
    } · **NaN Count:** ${s.totalNanCount}`,
    "",
    "## Ticker / Issuer Rollup",
    "",
    "| Ticker / Issuer | Items | Pos / Neu / Neg | Mean Net Polarity | NaN |",
    "| --- | ---: | ---: | ---: | ---: |",
    ...rollups.map((g) =>
      `| ${g.ticker} | ${g.count} | ${g.positiveCount} / ${g.neutralCount} / ${g.negativeCount} | ${
        formatSignedPts(g.meanNetPolarity)
      } | ${g.nanCount} |`
    ),
    "",
    "## Scored Headlines",
    "",
    ...rows.slice(0, 20).map((r) =>
      `- **#${r.rowNumber} [${r.ticker || "GENERAL"}] ${r.topLabel.toUpperCase()} (${
        (Number(r[r.topLabel] ?? 0) * 100).toFixed(1)
      }%)**: ${String(r.text ?? "").replace(/\r?\n+/g, " ")}`
    ),
    "",
    `> ${DISCLAIMER_TEXT}`,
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
 * Combine Stage 1 (ProsusAI/finbert) + Stage 2 (DeBERTa-v3 Zero-Shot Earnings Risk / Materiality NLI)
 * into a 2D Earnings Risk & Materiality Audit Verdict.
 */
export function buildMaterialityAuditVerdict(sentimentNorm, stage2Scored) {
  const polarity = sentimentNorm?.topLabel || "neutral";
  const net = Number(sentimentNorm?.netPolarity ?? 0);
  const topTopic = Array.isArray(stage2Scored) && stage2Scored.length
    ? stage2Scored[0]
    : { label: "Earnings & Guidance", score: 0 };

  const isRoutine = /routine/i.test(String(topTopic.label));
  const materialityTier = polarity === "negative" && !isRoutine
    ? "High Risk / Material"
    : polarity === "positive" && !isRoutine
    ? "Positive Material Catalyst"
    : isRoutine && polarity === "neutral"
    ? "Low-Materiality Procedural"
    : "Watch / Mixed Materiality";

  const deskAction = polarity === "negative"
    ? `Bearish ${topTopic.label} signal (${
      (net * 100).toFixed(1)
    } pts) — escalate to ${topTopic.label} materiality review.`
    : polarity === "positive"
    ? `Bullish ${topTopic.label} catalyst (+${
      (net * 100).toFixed(1)
    } pts) — log in positive ${topTopic.label} audit digest.`
    : `Neutral / Factual ${topTopic.label} disclosure — file under compliance & routine monitoring.`;

  return {
    polarity,
    netPolarity: net,
    riskCategory: String(topTopic.label || "Earnings & Guidance"),
    riskScore: Number(topTopic.score ?? 0),
    materialityTier,
    severity: polarity === "positive" ? "good" : polarity === "negative" ? "bad" : "accent",
    deskAction,
  };
}

/**
 * Format a [-1, +1] net polarity delta in percentage points without "-0.0" or "+-0.0" artifacts.
 */
export function formatSignedPts(netValue) {
  const pts = Number(netValue ?? 0) * 100;
  const clean = !Number.isFinite(pts) || Math.abs(pts) < 0.05 ? 0 : pts;
  return `${clean > 0 ? "+" : ""}${clean.toFixed(1)} pts`;
}
