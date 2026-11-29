// Pure, browser-free domain logic, Financial PhraseBank presets, Leave-One-Out attribution math,
// RFC 4180 ragged-safe CSV + JSON/TXT batch parsers, formula-safe CSV export, and Stage 2 NLI mapping
// for mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis (Xenova ONNX, 82.76 MB q8 WASM).

export const UPSTREAM_MODEL_ID =
  "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis";
export const ONNX_MODEL_ID = "Xenova/distilroberta-finetuned-financial-news-sentiment-analysis";
export const BASE_MODEL_ID = "distilroberta-base";
export const MODEL_LICENSE = "Apache-2.0";
export const WASM_DTYPE = "q8";
export const WASM_SIZE_BYTES = 82_763_251;
export const WASM_SIZE_MB = 82.76;
export const MAX_SEQ_LEN = 512;
export const MAX_BATCH_ROWS = 60;

export const STAGE2_MODEL_ID = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 87.3;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_SIZE_MB = 170.06;

export const ID2LABEL = Object.freeze({
  0: "negative",
  1: "neutral",
  2: "positive",
});

export const LABEL_ORDER = Object.freeze(["positive", "neutral", "negative"]);

export const LABEL_META = Object.freeze({
  positive: {
    label: "positive",
    title: "Positive / Bullish",
    badgeClass: "good",
    description: "Favorable earnings, margin expansion, cost reductions, or guidance raises.",
  },
  neutral: {
    label: "neutral",
    title: "Neutral / Factual",
    badgeClass: "neutral",
    description: "Routine regulatory filings, factual disclosures, or balanced statements.",
  },
  negative: {
    label: "negative",
    title: "Negative / Bearish",
    badgeClass: "bad",
    description: "Margin compression, guidance cuts, rising debt burden, or revenue misses.",
  },
});

export const DISCLAIMER_TEXT =
  "Educational NLP sentiment demonstration fine-tuned on Financial PhraseBank — NOT financial, trading, or investment advice.";

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "RoBERTa BPE Tokenizer",
    detail: "Byte-level BPE (50,265 vocab, model_max_length 512, max_position_embeddings 514).",
  },
  {
    label: "6-Layer DistilRoBERTa",
    detail: "768-dim distilled encoder (82M params, ~56 ms WASM q8, 82.76 MB quantized graph).",
  },
  {
    label: "Financial PhraseBank Head",
    detail:
      "3-way softmax over {0: negative, 1: neutral, 2: positive} trained on analyst-agreed sentences.",
  },
  {
    label: "Polarity & Uncertainty Readout",
    detail: "Computes Net Polarity P(pos) - P(neg), Shannon entropy, and real NaN score checks.",
  },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "cost-decline",
    label: "Cost Decline = Positive",
    text:
      "Operating costs declined 12% year-over-year while recurring SaaS gross margin expanded to 74.2%.",
  },
  {
    id: "margin-beat",
    label: "Margin Beat",
    text:
      "Fourth-quarter adjusted EBITDA margin beat consensus estimates as cloud infrastructure utilization rose.",
  },
  {
    id: "guidance-cut",
    label: "Guidance Cut",
    text:
      "Management lowered full-year revenue guidance by 8% citing prolonged enterprise deal cycles and rising debt service costs.",
  },
  {
    id: "regulatory-filing",
    label: "Neutral Filing",
    text:
      "The company filed its quarterly Form 10-Q with the SEC on Thursday and scheduled its annual shareholder meeting for May 14.",
  },
  {
    id: "mixed-headline",
    label: "Mixed Revenue / Margin",
    text:
      "Consolidated net sales edged down 1.5% on foreign-exchange headwinds, though operating profit increased 9% after restructuring.",
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "costs-margin",
    label: "Costs Fell + Margin Expanded",
    text: "Operating costs fell 12% while gross margin expanded",
  },
  {
    id: "debt-surged",
    label: "Debt Surged 40%",
    text: "Net debt surged 40% after the leveraged buyout while free cash flow declined",
  },
  {
    id: "loss-narrowed",
    label: "Loss Narrowed",
    text: "Quarterly operating loss narrowed sharply as unit economics improved",
  },
  {
    id: "routine-filing",
    label: "Routine 10-Q Filing",
    text: "The board declared a routine quarterly dividend and filed its Form 10-Q",
  },
]);

export const POLARITY_INVERSION_PAIRS = Object.freeze([
  {
    id: "costs-vs-revenue",
    title: "Cost Decline vs Revenue Decline",
    verb: "fell 12%",
    aLabel: "Cost side (expected Positive)",
    aText: "Operating costs fell 12% this quarter.",
    bLabel: "Revenue side (expected Negative)",
    bText: "Operating revenue fell 12% this quarter.",
  },
  {
    id: "expenses-vs-orders",
    title: "Expense Drop vs Order Drop",
    verb: "declined sharply",
    aLabel: "Expense side (expected Positive)",
    aText: "Interest expenses declined sharply in the third quarter.",
    bLabel: "Demand side (expected Negative)",
    bText: "Customer orders declined sharply in the third quarter.",
  },
  {
    id: "debt-vs-backlog",
    title: "Debt Surge vs Backlog Surge",
    verb: "surged 40%",
    aLabel: "Liability side (expected Negative)",
    aText: "Short-term debt surged 40% ahead of refinancing.",
    bLabel: "Demand side (expected Positive)",
    bText: "Contracted backlog surged 40% ahead of the fourth quarter.",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze({
  transcript: {
    id: "transcript",
    label: "Earnings Call Transcript (10 lines)",
    format: "lines",
    content: [
      "Good afternoon everyone and welcome to our third-quarter earnings call.",
      "Total revenue rose 14% year-over-year to $412 million, ahead of our prior outlook.",
      "Operating costs declined 9% following data-center consolidation across Europe.",
      "Gross margin expanded 210 basis points to 68.4% on stronger software mix.",
      "However, foreign-exchange volatility reduced international billings by 3%.",
      "Management lowered fourth-quarter hardware shipment guidance due to component delays.",
      "Net debt rose 18% after drawing on our revolving credit facility for inventory.",
      "The company filed its quarterly Form 10-Q with the SEC earlier this morning.",
      "Free cash flow increased to $64 million compared with $49 million a year ago.",
      "We will now open the line for analyst questions.",
    ].join("\n"),
  },
  csvFeed: {
    id: "csvFeed",
    label: "Market Wire CSV (Ragged-Safe)",
    format: "csv",
    content: [
      "ticker,quarter,headline,desk_note",
      'ACME,Q3,"Operating costs fell 12% while gross margin expanded to 71%",industrial',
      'FINX,Q3,"Net debt surged 40% after convertible note issuance","credit watch, high leverage"',
      'UTIL,Q3,"The utility filed its routine quarterly Form 10-Q with the SEC"',
      'CLDX,Q3,"Cloud ARR climbed 26% and operating loss narrowed ahead of plan",software',
      'RETL,Q3,"Same-store sales dropped 6% as promotional discounting compressed margins",consumer',
      'MEDI,Q3,"Management raised full-year operating profit guidance by 11%",healthcare',
    ].join("\n"),
  },
  jsonWire: {
    id: "jsonWire",
    label: "Wire JSON Feed (6 items)",
    format: "json",
    content: JSON.stringify(
      [
        { ticker: "NOVA", headline: "Operating profit jumped 22% as raw material costs declined." },
        {
          ticker: "BRDG",
          headline: "Quarterly revenue missed estimates and gross margin contracted 180 bps.",
        },
        { ticker: "PORT", headline: "The board scheduled its annual general meeting for June 18." },
        {
          ticker: "CHIP",
          headline: "Backlog surged 35% on multi-year AI accelerator supply agreements.",
        },
        {
          ticker: "CARG",
          headline: "Freight volumes slowed amid port congestion and rising fuel expenses.",
        },
        {
          ticker: "BANK",
          headline: "Net interest income grew 7% while credit loss provisions remained stable.",
        },
      ],
      null,
      2,
    ),
  },
});

export const WILD_STRESS_GROUPS = Object.freeze([
  {
    id: "numeric-magnitude",
    title: "1. Numeric Magnitude & Sign Flips",
    description:
      "Does the 6-layer encoder distinguish +1% from +45%, or flip sharply when the sign changes to -1% / -45%?",
    cases: [
      {
        id: "num-p1",
        label: "Margin +1%",
        text: "Operating margin changed by +1% year-over-year.",
      },
      {
        id: "num-p45",
        label: "Margin +45%",
        text: "Operating margin changed by +45% year-over-year.",
      },
      {
        id: "num-m1",
        label: "Margin -1%",
        text: "Operating margin changed by -1% year-over-year.",
      },
      {
        id: "num-m45",
        label: "Margin -45%",
        text: "Operating margin changed by -45% year-over-year.",
      },
    ],
  },
  {
    id: "double-negative",
    title: "2. Double-Negative Hedging & Narrowed Losses",
    description:
      "Analyst euphemisms like 'not unprofitable' and 'loss narrowed' invert surface negative words ('unprofitable', 'loss').",
    cases: [
      { id: "dn-pos", label: "Direct Positive", text: "The division is profitable this quarter." },
      {
        id: "dn-hedge",
        label: "Double Negative",
        text: "The division is not unprofitable this quarter.",
      },
      {
        id: "dn-widen",
        label: "Loss Widened",
        text: "Operating loss widened significantly this quarter.",
      },
      {
        id: "dn-narrow",
        label: "Loss Narrowed",
        text: "Operating loss narrowed significantly this quarter.",
      },
    ],
  },
  {
    id: "inversion-traps",
    title: "3. Cost-vs-Revenue Inversion Traps",
    description:
      "Same verb ('fell', 'surged'), opposite financial noun ('costs' vs 'revenue', 'debt' vs 'backlog').",
    cases: [
      {
        id: "inv-cost-fell",
        label: "Costs Fell",
        text: "Operating costs fell 12% in the third quarter.",
      },
      {
        id: "inv-rev-fell",
        label: "Revenue Fell",
        text: "Operating revenue fell 12% in the third quarter.",
      },
      {
        id: "inv-debt-surge",
        label: "Debt Surged",
        text: "Total debt surged 40% in the third quarter.",
      },
      {
        id: "inv-back-surge",
        label: "Backlog Surged",
        text: "Order backlog surged 40% in the third quarter.",
      },
    ],
  },
  {
    id: "domain-shift",
    title: "4. Domain Shift: Casual Non-Financial Text",
    description:
      "Financial PhraseBank never trained on product reviews or transit notices — watch how confidence and entropy shift.",
    cases: [
      {
        id: "ds-bad-review",
        label: "Gadget Complaint",
        text: "The battery life is terrible and the hinge creaks, total waste of money.",
      },
      {
        id: "ds-good-review",
        label: "Cafe Praise",
        text: "Great little coffee shop, loved the espresso and friendly staff!",
      },
      {
        id: "ds-transit",
        label: "Train Notice",
        text: "The regional train departed from platform four at eight fifteen.",
      },
    ],
  },
]);

export const EVENT_CATEGORIES = Object.freeze([
  "Earnings",
  "M&A",
  "Guidance",
  "Regulatory",
  "Supply Chain",
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "earnings-beat",
    label: "Earnings Beat",
    text:
      "Operating profit rose 18% and gross margin expanded 190 bps in Q3 as cloud subscription revenue beat consensus.",
  },
  {
    id: "guidance-cut",
    label: "Guidance Cut",
    text:
      "Management lowered full-year revenue and EPS guidance by 7% citing slower enterprise renewals.",
  },
  {
    id: "ma-deal",
    label: "M&A Acquisition",
    text:
      "The firm agreed to acquire its European payments rival for $1.4 billion in cash and stock, sending debt leverage higher.",
  },
  {
    id: "regulatory-10q",
    label: "Regulatory Filing",
    text:
      "The company filed its quarterly Form 10-Q report with the SEC and updated its risk-factor disclosures.",
  },
  {
    id: "supply-chain",
    label: "Supply Chain Bottleneck",
    text:
      "Semiconductor wafer shortages and port congestion cut factory utilization and raised freight expenses.",
  },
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

/**
 * Normalize transformers.js text-classification output ({ top_k: 3 }) into canonical
 * { positive, neutral, negative } probabilities, net polarity, Shannon entropy, and real nanCount.
 */
export function normalizeScores(rawRows) {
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
      ? "negative"
      : label === "label_1"
      ? "neutral"
      : label === "label_2"
      ? "positive"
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

  return {
    byLabel,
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
 * Split headline into non-whitespace tokens preserving order for Leave-One-Out occlusion.
 */
export function tokenizeWords(text) {
  return String(text ?? "").match(/\S+/g) || [];
}

/**
 * Build baseline + N leave-one-out masked/dropped variants for live token attribution.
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
 * Positive deltaNet means removing word i dropped Net Polarity -> word i pushes sentiment POSITIVE.
 * Negative deltaNet means removing word i raised Net Polarity -> word i pushes sentiment NEGATIVE.
 */
export function computeLeaveOneOutAttribution(words, baselineNorm, variantNorms) {
  const items = words.map((word, idx) => {
    const without = variantNorms[idx] || normalizeScores([]);
    const deltaNet = baselineNorm.netPolarity - without.netPolarity;
    const deltaLogOdds = baselineNorm.logOddsNet - without.logOddsNet;
    const deltaPos = baselineNorm.byLabel.positive - without.byLabel.positive;
    const deltaNeg = baselineNorm.byLabel.negative - without.byLabel.negative;
    const direction = deltaNet > 0.015 ? "positive" : deltaNet < -0.015 ? "negative" : "neutral";
    return {
      index: idx,
      word,
      deltaNet,
      deltaLogOdds,
      deltaPos,
      deltaNeg,
      absImpact: Math.abs(deltaNet),
      withoutLabel: without.topLabel,
      withoutNet: without.netPolarity,
      direction,
    };
  });

  const maxAbsDelta = items.reduce((m, x) => Math.max(m, x.absImpact), 0);
  const sortedPos = items
    .filter((x) => x.deltaNet > 0)
    .sort((a, b) => b.deltaNet - a.deltaNet);
  const sortedNeg = items
    .filter((x) => x.deltaNet < 0)
    .sort((a, b) => a.deltaNet - b.deltaNet);

  return {
    items,
    maxAbsDelta,
    topPositive: sortedPos[0] || null,
    topNegative: sortedNeg[0] || null,
  };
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
 * Inspect a CSV string for headers, normalized rows, and the best auto-detected text column index.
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
    /\b(headline|text|transcript|sentence|news|summary|body|comment|title|quote)\b/i;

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
        const labelParts = [entry.ticker, entry.source, entry.quarter, entry.id]
          .filter((v) => v != null && String(v).trim() !== "")
          .map(String);
        if (labelParts.length) sourceLabel = labelParts.slice(0, 2).join(" · ");
      }
      if (!text) continue;
      items.push({ rowNumber: items.length + 1, sourceLabel, text });
      if (items.length >= maxRows) break;
    }
    if (!items.length) {
      throw new Error("JSON array contained zero non-empty text records.");
    }
    return { format: "json", csvHeaders: null, selectedColIndex: null, items };
  }

  // Default: line-by-line (.txt, .md, transcript lines)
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
 * Formula-safe RFC 4180 CSV cell encoder: neutralizes leading = + - @ \t \r (even after whitespace)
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
 * Map raw NLI 3-way probabilities dynamically from live `res.classNames` order
 * (Xenova/nli-deberta-v3-xsmall emits ["contradiction", "entailment", "neutral"] -> entailment is index 1!).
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
 * Combine Stage 1 (Financial News Sentiment) + Stage 2 (DeBERTa-v3 Zero-Shot Event Category)
 * into a 2D Financial Polarity x Event Sector triage decision.
 */
export function buildTriageVerdict(sentimentNorm, stage2Scored) {
  const polarity = sentimentNorm?.topLabel || "neutral";
  const net = Number(sentimentNorm?.netPolarity ?? 0);
  const topEvent = Array.isArray(stage2Scored) && stage2Scored.length
    ? stage2Scored[0]
    : { label: "Earnings", score: 0 };

  const deskAction = polarity === "positive"
    ? `Bullish ${topEvent.label} signal (net ${
      (net * 100).toFixed(1)
    } pts) — route to positive ${topEvent.label} digest.`
    : polarity === "negative"
    ? `Bearish ${topEvent.label} risk signal (net ${
      (net * 100).toFixed(1)
    } pts) — flag for ${topEvent.label} risk review.`
    : `Factual / Neutral ${topEvent.label} disclosure — log in compliance & corporate-events feed.`;

  return {
    polarity,
    netPolarity: net,
    eventCategory: String(topEvent.label || "Earnings"),
    eventScore: Number(topEvent.score ?? 0),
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
