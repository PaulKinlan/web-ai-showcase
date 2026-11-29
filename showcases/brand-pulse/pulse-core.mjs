// Pure, Node-testable domain core for Brand Pulse (/showcases/brand-pulse/, pulse.webai.show).
// Zero DOM or browser globals: runs identically in browsers, Web Workers, and Node unit tests.

export const STAGE1_UPSTREAM = "cardiffnlp/twitter-roberta-base-sentiment-latest";
export const STAGE1_REPO = "Xenova/twitter-roberta-base-sentiment-latest";
export const STAGE1_TASK = "text-classification";
export const STAGE1_DTYPE = "q8";
export const STAGE1_SIZE_MB = 125.91;
export const STAGE1_LICENSE = "CC-BY-4.0";

export const STAGE2_UPSTREAM = "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis";
export const STAGE2_REPO = "Xenova/distilroberta-finetuned-financial-news-sentiment-analysis";
export const STAGE2_TASK = "text-classification";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 82.76;
export const STAGE2_LICENSE = "Apache-2.0";

export const STAGE3_UPSTREAM = "MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary";
export const STAGE3_REPO = "Xenova/nli-deberta-v3-xsmall";
export const STAGE3_TASK = "zero-shot-classification";
export const STAGE3_DTYPE = "q8";
export const STAGE3_SIZE_MB = 87.25;
export const STAGE3_LICENSE = "MIT";

export const TOTAL_PACK_SIZE_MB = 295.9;
export const MAX_UPLOAD_BYTES = 2 * 1024 * 1024;
export const MAX_BATCH_ITEMS = 40;
export const MAX_TOPICS = 8;
export const MIN_TOPICS = 2;

export const SENTIMENT_LABELS = Object.freeze(["negative", "neutral", "positive"]);

export const DEFAULT_TOPICS = Object.freeze([
  "Product & Launch",
  "Earnings & Margin",
  "Outage & Incident",
  "Pricing & Churn",
  "Praise & Advocacy",
]);

export const DISCLAIMER_TEXT =
  "Educational multi-model NLP demonstration (Twitter-RoBERTa TweetEval + DistilRoBERTa Financial PhraseBank + DeBERTa-v3 NLI) — NOT financial, trading, or investment advice.";

export const DEFAULT_SIMULATOR_TEXT =
  "Costs slashed 18% after cloud consolidation, headcount frozen while gross margin expanded 220 bps 🚀";

// ── 4 Curated Multi-Signal Feeds ─────────────────────────────────────────────

const PRESET_SAAS_LAUNCH_CSV = [
  "author,channel,handle,post_text",
  'Maya,social,@maya_dev,"Just tried @webai_team v3 offline in Chrome — zero API bills and unreal speed! 🔥🚀 https://webai.show/launch"',
  'AnalystWire,earnings,@street_desk,"Operating costs slashed 18% and headcount frozen as recurring SaaS gross margin expanded 220 bps."',
  'Liam,support,@liam_ops,"@webai_team checkout webhook threw 503 errors for 35 mins right after deploy 😡 https://status.example.com/11"',
  'Priya,community,@priya_pm,"Does the Pro team tier include unlimited local seats or per-seat pricing? https://webai.show/pricing"',
  'Sora,social,@sora_ux,"Oh wonderful, another broken upload button before our board demo, love this for us 🙄 #bug"',
  'Elena,social,@elena_ml,"Huge shoutout to @webai_team — 3 models running locally in WebAssembly feels magical ❤️"',
].join("\n");

const PRESET_EARNINGS_JSON = JSON.stringify(
  [
    {
      author: "CFO Remarks",
      channel: "earnings-call",
      text: "Costs slashed 18% and headcount frozen while Q3 gross margin expanded to 74.2%.",
    },
    {
      author: "Market Desk",
      channel: "analyst-wire",
      text: "Fourth-quarter adjusted EBITDA beat estimates as contracted AI backlog surged 35%.",
    },
    {
      author: "Retail Investor",
      channel: "social-thread",
      text: "@corp_ir Great, another round of layoffs dressed up as 'efficiency gains' 🙄",
    },
    {
      author: "Guidance Desk",
      channel: "press-release",
      text:
        "Management lowered full-year hardware revenue guidance by 7% citing slower enterprise renewals.",
    },
    {
      author: "Compliance Bot",
      channel: "sec-filing",
      text:
        "The company filed its quarterly Form 10-Q with the SEC and scheduled its annual meeting for May 14.",
    },
    {
      author: "Partner Ops",
      channel: "developer-forum",
      text:
        "Cloud infrastructure utilization jumped 24% after migrating batch jobs onto local edge workers 🔥",
    },
  ],
  null,
  2,
);

const PRESET_OUTAGE_CSV = [
  "ticket_id,channel,customer,message",
  'INC-401,status,@ops_lead,"US-East API gateway is experiencing elevated HTTP 503 errors; mitigation in progress."',
  'INC-402,social,@dev_kyle,"@cloudhost 3 hours of downtime on checkout and zero incident updates. Unacceptable 😡 https://status.example/42"',
  'INC-403,social,@nina_sre,"Love spending Friday night watching dashboards turn red 🙄 thanks @cloudhost"',
  'INC-404,billing,@fin_ops,"Enterprise SLA credit and invoice adjustment requested following Thursday gateway outage."',
  'INC-405,status,@ops_lead,"Incident resolved: error rates returned to 0.01% and all queued webhooks drained cleanly."',
  'INC-406,social,@dan_cto,"Appreciate the transparent postmortem and instant SLA credit turnaround from @cloudhost 🙏"',
].join("\n");

const PRESET_OSS_DEBATE_TXT = [
  "Running three quantized ONNX models directly in the browser with zero server bills is a massive win 🚀🔥",
  "Breaking changes in v4 removed legacy sync hooks without a migration guide — frustrating upgrade experience 😡",
  "Enterprise support pricing doubled for self-hosted teams while community tier limits stayed unchanged.",
  "Memory footprint dropped 28% after switching to 8-bit WASM graphs, cutting cloud inference spend to zero.",
  "Maintainers published the full benchmark methodology and Apache-2.0 weights at https://example.org/bench",
].join("\n");

export const BRAND_PRESETS = Object.freeze([
  Object.freeze({
    id: "saas-launch",
    label: "SaaS Launch Day Thread",
    badge: "CSV · 6 signals",
    summary: "Launch praise, outage rant, cost freeze & pricing",
    formatHint: "csv",
    fileName: "saas-launch-signals.csv",
    rawText: PRESET_SAAS_LAUNCH_CSV,
  }),
  Object.freeze({
    id: "earnings-analyst",
    label: "Earnings Call & Headlines",
    badge: "JSON · 6 signals",
    summary: "Margin beats, layoffs divergence & SEC 10-Q",
    formatHint: "json",
    fileName: "earnings-analyst-feed.json",
    rawText: PRESET_EARNINGS_JSON,
  }),
  Object.freeze({
    id: "outage-tickets",
    label: "Outage Status & Tickets",
    badge: "CSV · 6 signals",
    summary: "HTTP 503 panic, sarcasm, SLA credits & recovery",
    formatHint: "csv",
    fileName: "outage-tickets.csv",
    rawText: PRESET_OUTAGE_CSV,
  }),
  Object.freeze({
    id: "oss-release",
    label: "OSS Release Debate",
    badge: "TXT · 5 signals",
    summary: "WASM speed hype, breaking changes & pricing",
    formatHint: "txt",
    fileName: "oss-release-debate.txt",
    rawText: PRESET_OSS_DEBATE_TXT,
  }),
]);

export function getPresetById(id) {
  return BRAND_PRESETS.find((p) => p.id === id) || null;
}

// ── CardiffNLP Preprocessing & Score Normalization ───────────────────────────

/**
 * CardiffNLP Twitter-RoBERTa preprocessing: replaces @handle (>1 char) with `@user`
 * and `http://` / `https://` URLs with `http`.
 */
export function preprocessSocialText(text) {
  const rawText = String(text ?? "");
  if (!rawText) {
    return { rawText: "", normalizedText: "", mentionCount: 0, urlCount: 0, changed: false };
  }
  const parts = rawText.split(/(\s+)/);
  let mentionCount = 0;
  let urlCount = 0;
  const out = parts.map((part) => {
    if (!part || /^\s+$/.test(part)) return part;
    if (part.startsWith("@") && part.length > 1) {
      mentionCount += 1;
      return "@user";
    }
    if (/^https?:\/\//i.test(part) || /^http$/i.test(part)) {
      urlCount += 1;
      return "http";
    }
    return part;
  });
  const normalizedText = out.join("");
  return {
    rawText,
    normalizedText,
    mentionCount,
    urlCount,
    changed: normalizedText !== rawText,
  };
}

function canonicalSentimentLabel(raw) {
  const s = String(raw ?? "").trim().toLowerCase();
  if (s === "negative" || s === "label_0" || s === "0") return "negative";
  if (s === "neutral" || s === "label_1" || s === "1") return "neutral";
  if (s === "positive" || s === "label_2" || s === "2") return "positive";
  return s;
}

/**
 * Normalize 3-class sentiment output ({ byLabel } or raw array) into canonical probabilities,
 * netPolarity = P(pos) - P(neg) in [-1, +1], Shannon entropy (bits), topLabel, and real nanCount.
 */
export function normalizeThreeClassSentiment(input) {
  if (input && typeof input === "object" && !Array.isArray(input) && input.byLabel) {
    const b = input.byLabel;
    const neg = Number(b.negative);
    const neu = Number(b.neutral);
    const pos = Number(b.positive);
    let nanCount = Number.isFinite(Number(input.nanCount)) ? Number(input.nanCount) : 0;
    const safe = {
      negative: Number.isFinite(neg) ? Math.max(0, Math.min(1, neg)) : (nanCount += 1, 0),
      neutral: Number.isFinite(neu) ? Math.max(0, Math.min(1, neu)) : (nanCount += 1, 0),
      positive: Number.isFinite(pos) ? Math.max(0, Math.min(1, pos)) : (nanCount += 1, 0),
    };
    return finalizeThreeClass(safe, nanCount);
  }

  const arr = Array.isArray(input) ? input : input ? [input] : [];
  const safe = { negative: 0, neutral: 0, positive: 0 };
  let nanCount = 0;

  for (const row of arr) {
    if (!row || typeof row !== "object") continue;
    const label = canonicalSentimentLabel(row.label);
    const val = Number(row.score);
    if (!Number.isFinite(val)) {
      nanCount += 1;
      continue;
    }
    if (label in safe) {
      safe[label] = Math.max(0, Math.min(1, val));
    }
  }
  return finalizeThreeClass(safe, nanCount);
}

function finalizeThreeClass(byLabel, nanCount) {
  let topLabel = "neutral";
  let topScore = -1;
  for (const lbl of ["positive", "neutral", "negative"]) {
    if (byLabel[lbl] > topScore) {
      topScore = byLabel[lbl];
      topLabel = lbl;
    }
  }
  if (topScore < 0) topScore = 0;

  const netPolarity = byLabel.positive - byLabel.negative;
  const sum = byLabel.negative + byLabel.neutral + byLabel.positive;
  let entropyBits = 0;
  if (sum > 0) {
    for (const lbl of SENTIMENT_LABELS) {
      const p = byLabel[lbl] / sum;
      if (p > 1e-12) entropyBits -= p * Math.log2(p);
    }
  }
  return {
    byLabel,
    topLabel,
    topScore,
    netPolarity,
    entropyBits,
    nanCount,
  };
}

// ── Dynamic res.classNames NLI Mapping ───────────────────────────────────────

/**
 * Dynamically map DeBERTa-v3 NLI 3-way probabilities/logits using live `res.classNames`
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

  let nanCount = 0;
  const rows = (Array.isArray(nliRows) ? nliRows : []).map((row) => {
    const probs = Array.isArray(row?.probs) ? row.probs : [];
    const logits = Array.isArray(row?.logits) ? row.logits : [];
    const ent = Number(probs[indices.entailment] ?? 0);
    const neu = Number(probs[indices.neutral] ?? 0);
    const con = Number(probs[indices.contradiction] ?? 0);
    if (!Number.isFinite(ent) || !Number.isFinite(neu) || !Number.isFinite(con)) nanCount += 1;
    return {
      label: String(row?.label ?? ""),
      entailment: Number.isFinite(ent) ? ent : 0,
      neutral: Number.isFinite(neu) ? neu : 0,
      contradiction: Number.isFinite(con) ? con : 0,
      entailmentLogit: Number(logits[indices.entailment] ?? 0) || 0,
      neutralLogit: Number(logits[indices.neutral] ?? 0) || 0,
      contradictionLogit: Number(logits[indices.contradiction] ?? 0) || 0,
    };
  });

  return { classNames: names, indices, rows, nanCount };
}

// ── Signal Divergence & Topic × Sentiment Matrix ─────────────────────────────

/**
 * Compare Social Sentiment (Twitter-RoBERTa) against Financial Sentiment (DistilRoBERTa PhraseBank)
 * to surface market-vs-social framing divergence.
 */
export function computeSignalDivergence(social, financial) {
  if (!social || !financial) {
    return {
      ready: false,
      tier: "pending",
      deltaFinMinusSocial: 0,
      absDelta: 0,
      polarityFlip: false,
      badge: "Awaiting both sentiment stages",
      framing: "Run Social + Financial stages to measure divergence.",
    };
  }

  const sNet = Number(social.netPolarity ?? 0);
  const fNet = Number(financial.netPolarity ?? 0);
  const delta = fNet - sNet;
  const absDelta = Math.abs(delta);
  const polarityFlip = social.topLabel !== financial.topLabel &&
    ((sNet > 0.12 && fNet < -0.12) || (fNet > 0.12 && sNet < -0.12));

  let tier = "aligned";
  if (polarityFlip || absDelta >= 0.65) {
    tier = "divergent";
  } else if (social.topLabel !== financial.topLabel || absDelta >= 0.35) {
    tier = "shift";
  }

  let badge = "Aligned";
  let framing = `Both Social (${social.topLabel}) and Financial (${financial.topLabel}) agree.`;

  if (tier === "divergent") {
    if (delta >= 0) {
      badge = "Fin Bullish ≠ Social";
      framing = `Financial +${(fNet * 100).toFixed(0)} pts vs Social ${
        (sNet * 100).toFixed(0)
      } pts — analyst/margin framing beats social tone.`;
    } else {
      badge = "Social Hype ≠ Fin";
      framing = `Social ${(sNet * 100).toFixed(0)} pts vs Financial ${
        (fNet * 100).toFixed(0)
      } pts — social enthusiasm meets financial skepticism.`;
    }
  } else if (tier === "shift") {
    badge = delta >= 0 ? "Mild Fin Tilt" : "Mild Social Tilt";
    framing = `Social (${social.topLabel}) shifts toward Financial (${financial.topLabel}) by Δ ${
      (absDelta * 100).toFixed(0)
    } pts.`;
  }

  return {
    ready: true,
    tier,
    deltaFinMinusSocial: Math.round(delta * 1000) / 1000,
    absDelta: Math.round(absDelta * 1000) / 1000,
    polarityFlip,
    badge,
    framing,
  };
}

/**
 * Normalize topic taxonomy array (trim, dedupe case-insensitively, enforce MIN_TOPICS..MAX_TOPICS).
 */
export function normalizeTopics(topics) {
  const list = Array.isArray(topics) ? topics : [];
  const seen = new Set();
  const out = [];
  for (const raw of list) {
    const label = String(raw ?? "").trim().replace(/\s+/g, " ");
    if (!label) continue;
    const key = label.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(label);
    if (out.length >= MAX_TOPICS) break;
  }
  return out.length >= MIN_TOPICS ? out : [...DEFAULT_TOPICS];
}

/**
 * Build a Topic × Sentiment matrix across all scored rows for heatmap display and click-to-filter.
 */
export function buildTopicSentimentHeatmap(rows, topics) {
  const topicList = normalizeTopics(topics);
  const grid = topicList.map((topic) => ({
    topic,
    total: 0,
    negative: 0,
    neutral: 0,
    positive: 0,
    divergent: 0,
    meanSocialNet: 0,
    meanFinancialNet: 0,
    _socialSum: 0,
    _socialCount: 0,
    _finSum: 0,
    _finCount: 0,
  }));

  const byTopic = new Map(grid.map((g) => [g.topic, g]));
  let totalScored = 0;
  let divergentTotal = 0;

  for (const row of Array.isArray(rows) ? rows : []) {
    const topTopic = row?.topic?.topLabel;
    const sent = row?.social?.topLabel || row?.financial?.topLabel || null;
    if (row?.divergence?.tier === "divergent") divergentTotal += 1;
    if (!topTopic || !byTopic.has(topTopic)) continue;

    const bucket = byTopic.get(topTopic);
    bucket.total += 1;
    if (sent && sent in bucket) {
      bucket[sent] += 1;
      totalScored += 1;
    }
    if (row?.divergence?.tier === "divergent") bucket.divergent += 1;
    if (row?.social) {
      bucket._socialSum += Number(row.social.netPolarity ?? 0);
      bucket._socialCount += 1;
    }
    if (row?.financial) {
      bucket._finSum += Number(row.financial.netPolarity ?? 0);
      bucket._finCount += 1;
    }
  }

  for (const cell of grid) {
    cell.meanSocialNet = cell._socialCount > 0 ? cell._socialSum / cell._socialCount : 0;
    cell.meanFinancialNet = cell._finCount > 0 ? cell._finSum / cell._finCount : 0;
    delete cell._socialSum;
    delete cell._socialCount;
    delete cell._finSum;
    delete cell._finCount;
  }

  const maxCount = Math.max(
    1,
    ...grid.flatMap((g) => [g.negative, g.neutral, g.positive, g.divergent]),
  );

  return { topics: topicList, rows: grid, totalScored, divergentTotal, maxCount };
}

/**
 * Filter signal rows by an active heatmap filter ({ topic, sentiment } where sentiment may be
 * "all" | "negative" | "neutral" | "positive" | "divergent").
 */
export function filterSignalRows(rows, filter = null) {
  const list = Array.isArray(rows) ? rows : [];
  if (!filter || (!filter.topic && (!filter.sentiment || filter.sentiment === "all"))) {
    return list;
  }
  return list.filter((row) => {
    if (filter.topic && row?.topic?.topLabel !== filter.topic) return false;
    if (filter.sentiment && filter.sentiment !== "all") {
      if (filter.sentiment === "divergent") {
        return row?.divergence?.tier === "divergent";
      }
      const sLabel = row?.social?.topLabel || row?.financial?.topLabel;
      return sLabel === filter.sentiment;
    }
    return true;
  });
}

export function summarizePulseMetrics(rows) {
  const list = Array.isArray(rows) ? rows : [];
  let socialCount = 0;
  let socialSum = 0;
  let finCount = 0;
  let finSum = 0;
  let topicCount = 0;
  let divergentCount = 0;
  let shiftCount = 0;
  let nanTotal = 0;

  for (const row of list) {
    if (row?.social) {
      socialCount += 1;
      socialSum += Number(row.social.netPolarity ?? 0);
      nanTotal += Number(row.social.nanCount ?? 0);
    }
    if (row?.financial) {
      finCount += 1;
      finSum += Number(row.financial.netPolarity ?? 0);
      nanTotal += Number(row.financial.nanCount ?? 0);
    }
    if (row?.topic) {
      topicCount += 1;
      nanTotal += Number(row.topic.nanCount ?? 0);
    }
    if (row?.divergence?.tier === "divergent") divergentCount += 1;
    else if (row?.divergence?.tier === "shift") shiftCount += 1;
  }

  return {
    totalItems: list.length,
    socialCount,
    finCount,
    topicCount,
    meanSocialPolarity: socialCount > 0 ? socialSum / socialCount : null,
    meanFinancialPolarity: finCount > 0 ? finSum / finCount : null,
    divergentCount,
    shiftCount,
    nanTotal,
  };
}

// ── RFC 4180 Ragged-Safe CSV & Multi-Format Ingestion ────────────────────────

/**
 * Full RFC 4180 CSV parser supporting quoted commas, embedded newlines, "" escapes, and BOM.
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
      if (field.length === 0) inQuotes = true;
      else field += ch;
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
  return rows.filter((r) => r.some((c) => String(c).trim().length > 0));
}

export function normalizeCsvRow(row, width) {
  const out = new Array(width);
  const src = Array.isArray(row) ? row : [];
  for (let i = 0; i < width; i++) {
    out[i] = i < src.length ? String(src[i] ?? "") : "";
  }
  return out;
}

const PREFERRED_SIGNAL_HEADERS = [
  "post_text",
  "headline",
  "tweet",
  "post",
  "message",
  "text",
  "body",
  "comment",
  "content",
  "summary",
  "title",
  "review",
  "feedback",
];

/**
 * Automatically pick the best post/headline column in a parsed CSV table.
 */
export function detectSignalColumn(header, bodyRows) {
  const lower = (Array.isArray(header) ? header : []).map((h) =>
    String(h ?? "").trim().toLowerCase()
  );
  for (const preferred of PREFERRED_SIGNAL_HEADERS) {
    const idx = lower.indexOf(preferred);
    if (idx >= 0) return idx;
  }
  const width = Math.max(1, lower.length);
  let bestIdx = 0;
  let bestAvg = -1;
  for (let c = 0; c < width; c++) {
    let total = 0;
    let count = 0;
    for (const row of (bodyRows || []).slice(0, 30)) {
      const val = String(row?.[c] ?? "").trim();
      if (val) {
        total += val.length;
        count += 1;
      }
    }
    const avg = count > 0 ? total / count : 0;
    if (avg > bestAvg) {
      bestAvg = avg;
      bestIdx = c;
    }
  }
  return bestIdx;
}

/**
 * Parse .csv, .json, .txt, or .md feed inputs into normalized signal items plus CSV column metadata.
 */
export function parseBrandPulseInput(
  rawText,
  fileName = "",
  { selectedColumn = null, maxItems = MAX_BATCH_ITEMS } = {},
) {
  const raw = String(rawText ?? "");
  const cleanName = String(fileName ?? "").trim();
  const lower = cleanName.toLowerCase();

  if (
    /\.(png|jpe?g|webp|gif|avif|bmp|ico|pdf|zip|gz|tar|mp3|wav|ogg|mp4|webm|wasm|onnx|bin)$/i.test(
      lower,
    )
  ) {
    throw new Error(
      `Unsupported binary file "${cleanName}". Upload a .csv, .json, .txt, or .md signal feed.`,
    );
  }
  if (raw.includes("\u0000")) {
    throw new Error(
      `File "${cleanName || "input"}" contains binary NUL bytes and cannot be parsed as text.`,
    );
  }
  if (!raw.trim()) {
    throw new Error(
      "Signal feed is empty. Pick a preset, paste text, or upload a .csv/.json/.txt/.md file.",
    );
  }

  const ext = lower.includes(".") ? lower.split(".").pop() : "";
  const trimmed = raw.trim();
  const looksJson = ext === "json" || (!ext && (/^[\[{]/.test(trimmed)));

  if (looksJson) {
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      throw new Error(`Invalid JSON signal feed: ${err.message}`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.posts)
      ? parsed.posts
      : Array.isArray(parsed?.items)
      ? parsed.items
      : Array.isArray(parsed?.headlines)
      ? parsed.headlines
      : Array.isArray(parsed?.records)
      ? parsed.records
      : Array.isArray(parsed?.data)
      ? parsed.data
      : null;
    if (!list) {
      throw new Error(
        "JSON feed must be an array of strings/objects or contain posts, items, headlines, or records.",
      );
    }
    const items = [];
    for (let i = 0; i < list.length && items.length < maxItems; i++) {
      const entry = list[i];
      if (typeof entry === "string") {
        const txt = entry.trim();
        if (!txt) continue;
        items.push({
          id: `sig-${items.length + 1}`,
          index: items.length + 1,
          author: `Signal ${items.length + 1}`,
          channel: "json",
          text: txt,
        });
      } else if (entry && typeof entry === "object") {
        const txt = String(
          entry.post_text ??
            entry.headline ??
            entry.text ??
            entry.tweet ??
            entry.post ??
            entry.message ??
            entry.body ??
            entry.content ??
            entry.summary ??
            entry.title ??
            "",
        ).trim();
        if (!txt) continue;
        items.push({
          id: `sig-${items.length + 1}`,
          index: items.length + 1,
          author: String(
            entry.author ?? entry.user ?? entry.handle ?? entry.ticker ??
              `Signal ${items.length + 1}`,
          ).trim(),
          channel: String(entry.channel ?? entry.source ?? entry.quarter ?? "json").trim(),
          text: txt,
        });
      }
    }
    if (!items.length) {
      throw new Error("JSON signal feed contains zero non-empty text/headline entries.");
    }
    return { format: "json", columns: [], selectedColumn: 0, items };
  }

  const firstLine = trimmed.split(/\r?\n/)[0] || "";
  const looksCsv = ext === "csv" ||
    (!ext && firstLine.includes(",") && (parseCsvRows(firstLine)[0]?.length ?? 0) >= 2);

  if (looksCsv) {
    const rows = parseCsvRows(trimmed);
    if (rows.length < 2) {
      throw new Error("CSV feed must contain a header row and at least 1 signal row.");
    }
    const width = rows.reduce((m, r) => Math.max(m, r.length), 0);
    const header = normalizeCsvRow(rows[0], width).map((h, idx) => h.trim() || `Column ${idx + 1}`);
    const bodyRows = rows.slice(1).map((r) => normalizeCsvRow(r, width));
    const autoCol = detectSignalColumn(header, bodyRows);
    const colIdx = Number.isInteger(selectedColumn) && selectedColumn >= 0 && selectedColumn < width
      ? selectedColumn
      : autoCol;

    const lowerCols = header.map((h) => h.toLowerCase());
    const authorIdx = lowerCols.findIndex((h) =>
      ["author", "user", "handle", "customer", "ticker", "sender", "name"].includes(h)
    );
    const channelIdx = lowerCols.findIndex((h) =>
      ["channel", "source", "quarter", "platform", "queue"].includes(h)
    );

    const items = [];
    for (let r = 0; r < bodyRows.length && items.length < maxItems; r++) {
      const row = bodyRows[r];
      const text = String(row[colIdx] ?? "").trim();
      if (!text) continue;
      items.push({
        id: `sig-${items.length + 1}`,
        index: items.length + 1,
        author: authorIdx >= 0 && authorIdx !== colIdx && row[authorIdx].trim()
          ? row[authorIdx].trim()
          : `Row ${r + 1}`,
        channel: channelIdx >= 0 && channelIdx !== colIdx && row[channelIdx].trim()
          ? row[channelIdx].trim()
          : "csv",
        text,
      });
    }
    if (!items.length) {
      throw new Error(`Selected CSV column "${header[colIdx]}" contains zero non-empty signals.`);
    }
    return {
      format: "csv",
      columns: header.map((name, index) => ({ index, name })),
      selectedColumn: colIdx,
      items,
    };
  }

  const format = ext === "md" || ext === "markdown" ? "md" : "txt";
  const lines = trimmed
    .split(/\r?\n/)
    .map((line) => line.replace(/^\s*(?:#{1,6}\s+|[-*+]\s+|\d+\.\s+)/, "").trim())
    .filter(Boolean)
    .slice(0, maxItems);

  if (!lines.length) {
    throw new Error("No non-empty signal lines found.");
  }

  return {
    format,
    columns: [],
    selectedColumn: 0,
    items: lines.map((text, idx) => ({
      id: `sig-${idx + 1}`,
      index: idx + 1,
      author: `Signal ${idx + 1}`,
      channel: format,
      text,
    })),
  };
}

// ── Formula-Safe CSV, Escaped Markdown, & Telemetry JSON Exports ─────────────

/**
 * OWASP formula-safe RFC 4180 CSV cell formatter: neutralizes leading = + - @ \t \r
 * (even after leading spaces/tabs/newlines) to prevent spreadsheet formula injection.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[ \t\r\n]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function escapeMarkdownInline(value) {
  return String(value ?? "")
    .replace(/\r?\n/g, " ")
    .replace(/([\\|`*_#[\]()])/g, "\\$1");
}

export const EXPORT_CSV_COLUMNS = Object.freeze([
  "index",
  "author",
  "channel",
  "socialLabel",
  "socialPolarity",
  "financialLabel",
  "financialPolarity",
  "divergenceTier",
  "divergenceDelta",
  "topTopic",
  "topTopicScore",
  "signalText",
]);

/**
 * Export scored signals as OWASP formula-safe RFC 4180 CSV (explicit header even for 0 rows).
 */
export function formatPulseCsv(rows) {
  const headerLine = EXPORT_CSV_COLUMNS.map(escapeCsvCell).join(",");
  const bodyLines = (Array.isArray(rows) ? rows : []).map((row) => {
    const cells = [
      row?.index ?? "",
      row?.author ?? "",
      row?.channel ?? "",
      row?.social?.topLabel ?? "pending",
      row?.social ? row.social.netPolarity.toFixed(3) : "",
      row?.financial?.topLabel ?? "pending",
      row?.financial ? row.financial.netPolarity.toFixed(3) : "",
      row?.divergence?.tier ?? "pending",
      row?.divergence?.ready ? row.divergence.deltaFinMinusSocial.toFixed(3) : "",
      row?.topic?.topLabel ?? "pending",
      row?.topic ? row.topic.topScore.toFixed(3) : "",
      row?.text ?? "",
    ];
    return cells.map(escapeCsvCell).join(",");
  });
  return `${[headerLine, ...bodyLines].join("\r\n")}\r\n`;
}

/**
 * Export an escaped Markdown Executive Signal Brief summarizing Social vs Financial divergence.
 */
export function formatPulseMarkdown({
  feedTitle,
  format,
  rows,
  topics,
  timings = {},
  preprocess = true,
}) {
  const list = Array.isArray(rows) ? rows : [];
  const summary = summarizePulseMetrics(list);
  const heatmap = buildTopicSentimentHeatmap(list, topics);
  const divergentRows = list.filter((r) => r?.divergence?.tier === "divergent");

  const lines = [
    `# Brand Pulse — Executive Signal Brief`,
    "",
    `- **Feed:** ${escapeMarkdownInline(feedTitle || "Custom Signal Feed")} (${
      escapeMarkdownInline(String(format || "txt").toUpperCase())
    })`,
    `- **Signals analyzed:** ${summary.totalItems} (${summary.divergentCount} high divergence, ${summary.shiftCount} mild shift)`,
    `- **CardiffNLP \`@user\` / \`http\` preprocess:** ${preprocess ? "enabled" : "raw"}`,
    `- **Mean Social Polarity:** ${
      summary.meanSocialPolarity != null ? summary.meanSocialPolarity.toFixed(3) : "n/a"
    } · **Mean Financial Polarity:** ${
      summary.meanFinancialPolarity != null ? summary.meanFinancialPolarity.toFixed(3) : "n/a"
    }`,
    `- **Latency / Health:** S1 ${timings.stage1Ms ?? "–"} ms · S2 ${
      timings.stage2Ms ?? "–"
    } ms · S3 ${timings.stage3Ms ?? "–"} ms · ${summary.nanTotal} NaN`,
    "",
    `> ${escapeMarkdownInline(DISCLAIMER_TEXT)}`,
    "",
    "## Topic × Sentiment Heatmap",
    "",
    "| Topic | Neg | Neu | Pos | Divergent | Total |",
    "| --- | ---: | ---: | ---: | ---: | ---: |",
    ...heatmap.rows.map(
      (r) =>
        `| ${
          escapeMarkdownInline(r.topic)
        } | ${r.negative} | ${r.neutral} | ${r.positive} | ${r.divergent} | ${r.total} |`,
    ),
    "",
    "## Signal Divergence Alerts",
    "",
  ];

  if (!divergentRows.length) {
    lines.push("No high-divergence signals detected in this batch.");
  } else {
    lines.push("| # | Author | Social | Financial | Δ (Fin−Soc) | Topic | Signal |");
    lines.push("| ---: | --- | --- | --- | ---: | --- | --- |");
    for (const r of divergentRows) {
      lines.push(
        `| ${r.index} | ${escapeMarkdownInline(r.author)} | ${
          escapeMarkdownInline(r.social?.topLabel || "–")
        } | ${escapeMarkdownInline(r.financial?.topLabel || "–")} | ${
          r.divergence.deltaFinMinusSocial.toFixed(2)
        } | ${escapeMarkdownInline(r.topic?.topLabel || "–")} | ${escapeMarkdownInline(r.text)} |`,
      );
    }
  }

  lines.push("");
  return lines.join("\n");
}

/**
 * Export full session telemetry JSON using `upstreamModel:` (never bare `model:`).
 */
export function formatPulseJson({
  feedTitle,
  format,
  preprocess,
  topics,
  rows,
  timings = {},
  stageInfo = {},
}) {
  const list = Array.isArray(rows) ? rows : [];
  const summary = summarizePulseMetrics(list);
  const heatmap = buildTopicSentimentHeatmap(list, topics);

  return `${
    JSON.stringify(
      {
        showcase: "brand-pulse",
        disclaimer: DISCLAIMER_TEXT,
        feedTitle: String(feedTitle || ""),
        format: String(format || "txt"),
        preprocess: Boolean(preprocess),
        topics: heatmap.topics,
        summary,
        heatmap: heatmap.rows,
        pipeline: {
          stage1: {
            upstreamModel: STAGE1_UPSTREAM,
            repoId: STAGE1_REPO,
            dtype: STAGE1_DTYPE,
            sizeMB: STAGE1_SIZE_MB,
            license: STAGE1_LICENSE,
            device: stageInfo.stage1?.device || "wasm",
            ms: timings.stage1Ms ?? null,
          },
          stage2: {
            upstreamModel: STAGE2_UPSTREAM,
            repoId: STAGE2_REPO,
            dtype: STAGE2_DTYPE,
            sizeMB: STAGE2_SIZE_MB,
            license: STAGE2_LICENSE,
            device: stageInfo.stage2?.device || "wasm",
            ms: timings.stage2Ms ?? null,
          },
          stage3: {
            upstreamModel: STAGE3_UPSTREAM,
            repoId: STAGE3_REPO,
            dtype: STAGE3_DTYPE,
            sizeMB: STAGE3_SIZE_MB,
            license: STAGE3_LICENSE,
            device: stageInfo.stage3?.device || "wasm",
            ms: timings.stage3Ms ?? null,
          },
        },
        signals: list.map((r) => ({
          index: r.index,
          author: r.author,
          channel: r.channel,
          text: r.text,
          social: r.social || null,
          financial: r.financial || null,
          divergence: r.divergence || null,
          topic: r.topic || null,
        })),
      },
      null,
      2,
    )
  }\n`;
}
