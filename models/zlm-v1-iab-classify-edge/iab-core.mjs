// Pure, side-effect-free core logic for ZLM v1 IAB Classify Edge
// (zgpu-ai/zlm-v1-iab-classify-edge, Apache-2.0, 25.73 MB q8 WASM on Transformers.js 3.7.5).
//
// Shared by worker.js, browser UI pages, and test/zlm-v1-iab-classify-edge.test.mjs.
// Handles:
//   • Exact model metadata & 2,271-label IAB taxonomy parsing (704 Content 3.0 + 1,567 Audience 1.1)
//   • Numerically stable multi-label sigmoid decoding (NEVER softmax)
//   • Probability distribution histograms & threshold sweep curves
//   • Redaction / perturbation taxonomy delta analysis (wild/)
//   • 2-stage Contextual IAB × SST-2 Sentiment Brand-Suitability Matrix (multi-model/)
//   • Ragged CSV / JSON / TXT feed parsing + OWASP formula-safe CSV/Markdown/JSON export

export const UPSTREAM_MODEL_ID = "zgpu-ai/zlm-v1-iab-classify-edge";
export const LOADED_MODEL_ID = "zgpu-ai/zlm-v1-iab-classify-edge";
export const PIPELINE_TASK = "text-classification";
export const MODEL_LICENSE = "Apache-2.0";
export const WASM_DTYPE = "q8";
export const WASM_WEIGHTS_BYTES = 24_756_065;
export const WASM_WEIGHTS_MB = 24.76;
export const WASM_TOTAL_BYTES = 25_729_034; // model_quantized.onnx + tokenizer.json + config.json + tokenizer_config.json
export const WASM_SIZE_MB = 25.73;

export const DEFAULT_MAX_TOKENS = 128; // Production serving window per model card
export const MODEL_MAX_TOKENS = 512; // Max position embeddings / training window
export const TOTAL_LABELS = 2271;
export const CONTENT_LABEL_COUNT = 704;
export const AUDIENCE_LABEL_COUNT = 1567;
export const DEFAULT_THRESHOLD = 0.5;
export const DEFAULT_MAX_PER_HEAD = 6;

// Stage 2 companion for multi-model/ (already built in catalogue, Apache-2.0, CPU WASM q8)
export const STAGE2_SLUG = "distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_UPSTREAM_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_LOADED_ID = "Xenova/distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 68.29;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_SIZE_MB = Number((WASM_SIZE_MB + STAGE2_SIZE_MB).toFixed(2)); // 94.02 MB

export const THRESHOLD_SWEEP_POINTS = Object.freeze([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]);

// Exact IAB Content Taxonomy 3.0 Sensitive / Brand-Suitability categories verified verbatim in config.json.
export const SENSITIVE_CONTENT_LABELS = Object.freeze(new Set([
  "Adult & Explicit Sexual Content",
  "Alcoholic Beverages",
  "Arms & Ammunition",
  "Casino and Gambling Video Games",
  "Casinos & Gambling",
  "Celebrity Deaths",
  "Crime",
  "Crime & Harmful Acts to Individuals, Society & Human Right Violations",
  "Death, Injury, or Military Conflict",
  "Debated Sensitive Social Issues",
  "Disasters",
  "Hate Speech and Acts of Aggression",
  "Illegal Drugs, Tobacco, eCigarettes, Vaping, Alcohol",
  "Obscenity and Profanity",
  "Online Piracy",
  "Poker and Professional Gambling",
  "Sensitive Topics",
  "Spam or Harmful Content",
  "Terrorism",
  "True Crime",
  "War and Conflicts",
]));

// Higher-severity subset treated as hard exclusion when paired with negative framing or >= 0.50 confidence.
export const HIGH_SEVERITY_SENSITIVE_LABELS = Object.freeze(new Set([
  "Adult & Explicit Sexual Content",
  "Arms & Ammunition",
  "Crime & Harmful Acts to Individuals, Society & Human Right Violations",
  "Death, Injury, or Military Conflict",
  "Hate Speech and Acts of Aggression",
  "Illegal Drugs, Tobacco, eCigarettes, Vaping, Alcohol",
  "Obscenity and Profanity",
  "Online Piracy",
  "Spam or Harmful Content",
  "Terrorism",
  "War and Conflicts",
]));

export const AUDIENCE_BRANCHES = Object.freeze([
  "Interest",
  "Purchase Intent",
  "Demographic",
  "General",
]);

/** Numerically stable sigmoid 1 / (1 + exp(-z)). Returns NaN for non-finite inputs. */
export function sigmoid(z) {
  if (!Number.isFinite(z)) return Number.NaN;
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

/**
 * Parse a raw config.json id2label string such as:
 *   "content|Home Financing"
 *   "audience|Interest | Sports | Soccer |"
 *   "audience|Purchase Intent* | Automotive | SUV |"
 *   "audience|Demographic | Age Range | 25-29 |"
 *   "audience|Home Owners"
 */
export function parseIabLabel(rawLabel, index = -1) {
  const raw = String(rawLabel ?? "").trim();
  const firstPipe = raw.indexOf("|");
  let head = index >= CONTENT_LABEL_COUNT ? "audience" : "content";
  let rest = raw;
  if (firstPipe !== -1) {
    const prefix = raw.slice(0, firstPipe).trim().toLowerCase();
    if (prefix === "content" || prefix === "audience") {
      head = prefix;
      rest = raw.slice(firstPipe + 1);
    }
  }

  const rawSegments = rest
    .split("|")
    .map((s) => s.trim())
    .filter(Boolean);

  const segments = rawSegments.map((s) => s.replace(/\*$/, "").trim());
  const displayName = segments.at(-1) || rest.trim() || `Label #${index}`;

  let branch = head === "content" ? "Content 3.0" : "General";
  if (head === "audience" && segments.length > 1) {
    const root = segments[0];
    if (root === "Interest" || root === "Purchase Intent" || root === "Demographic") {
      branch = root;
    }
  }

  const hierarchyPath = segments.join(" › ");
  const isDemographic = head === "audience" && branch === "Demographic";
  const isSensitive = head === "content" && SENSITIVE_CONTENT_LABELS.has(displayName);
  const isHighSeverity = head === "content" && HIGH_SEVERITY_SENSITIVE_LABELS.has(displayName);

  return {
    index,
    rawLabel: raw,
    head,
    branch,
    segments,
    displayName,
    hierarchyPath,
    isDemographic,
    isSensitive,
    isHighSeverity,
  };
}

/** Build a dense metadata array of length N from config.json's id2label object. */
export function buildLabelCatalog(id2label) {
  if (!id2label || typeof id2label !== "object") return [];
  const entries = Object.entries(id2label);
  const out = new Array(entries.length);
  for (const [k, v] of entries) {
    const idx = Number(k);
    if (!Number.isInteger(idx) || idx < 0) continue;
    out[idx] = parseIabLabel(v, idx);
  }
  return out;
}

/**
 * Decode a raw 2,271-element logits array using independent sigmoid probabilities (multi-label).
 * Never applies softmax. Computes:
 *   - threshold-filtered top Content & Audience labels (capped at maxPerHead)
 *   - top-N candidate pools (default 25 per head) so threshold sliders update live without re-running
 *   - 10-bin probability histograms for both heads
 *   - threshold sweep counts across [0.1 .. 0.9]
 *   - brand-safety sensitive hits & audience branch rollups
 */
export function decodeIabLogits(
  logits,
  labelCatalog,
  {
    threshold = DEFAULT_THRESHOLD,
    maxPerHead = DEFAULT_MAX_PER_HEAD,
    poolSize = 25,
    sensitiveAlertThreshold = 0.25,
  } = {},
) {
  const minScore = Number.isFinite(Number(threshold))
    ? Math.min(0.99, Math.max(0.01, Number(threshold)))
    : DEFAULT_THRESHOLD;
  const maxItems = Number.isFinite(Number(maxPerHead))
    ? Math.min(50, Math.max(1, Math.round(Number(maxPerHead))))
    : DEFAULT_MAX_PER_HEAD;
  const keepPool = Math.max(maxItems, poolSize);

  const n = logits?.length ?? 0;
  const contentHist = new Array(10).fill(0);
  const audienceHist = new Array(10).fill(0);
  const contentSweep = new Array(THRESHOLD_SWEEP_POINTS.length).fill(0);
  const audienceSweep = new Array(THRESHOLD_SWEEP_POINTS.length).fill(0);

  const contentAll = [];
  const audienceAll = [];
  const sensitiveMatches = [];

  let nanCount = 0;
  let contentAboveThreshold = 0;
  let audienceAboveThreshold = 0;
  let maxLogit = -Infinity;
  let minLogit = Infinity;

  const branchCounts = {
    Interest: 0,
    "Purchase Intent": 0,
    Demographic: 0,
    General: 0,
  };

  for (let i = 0; i < n; i++) {
    const z = Number(logits[i]);
    if (!Number.isFinite(z)) {
      nanCount += 1;
      continue;
    }
    if (z > maxLogit) maxLogit = z;
    if (z < minLogit) minLogit = z;

    const score = sigmoid(z);
    const meta = Array.isArray(labelCatalog) && labelCatalog[i]
      ? labelCatalog[i]
      : parseIabLabel(labelCatalog?.[String(i)] ?? labelCatalog?.[i] ?? "", i);

    const bin = Math.min(9, Math.max(0, Math.floor(score * 10)));
    const isContent = meta.head === "content";

    if (isContent) {
      contentHist[bin] += 1;
      for (let s = 0; s < THRESHOLD_SWEEP_POINTS.length; s++) {
        if (score >= THRESHOLD_SWEEP_POINTS[s]) contentSweep[s] += 1;
      }
      if (score >= minScore) contentAboveThreshold += 1;
    } else {
      audienceHist[bin] += 1;
      for (let s = 0; s < THRESHOLD_SWEEP_POINTS.length; s++) {
        if (score >= THRESHOLD_SWEEP_POINTS[s]) audienceSweep[s] += 1;
      }
      if (score >= minScore) {
        audienceAboveThreshold += 1;
        if (branchCounts[meta.branch] !== undefined) branchCounts[meta.branch] += 1;
      }
    }

    const item = {
      index: i,
      rawLabel: meta.rawLabel,
      head: meta.head,
      branch: meta.branch,
      displayName: meta.displayName,
      hierarchyPath: meta.hierarchyPath,
      segments: meta.segments,
      isDemographic: meta.isDemographic,
      isSensitive: meta.isSensitive,
      isHighSeverity: meta.isHighSeverity,
      logit: Number(z.toFixed(4)),
      score: Number(score.toFixed(4)),
    };

    if (isContent) {
      contentAll.push(item);
      if (meta.isSensitive && score >= sensitiveAlertThreshold) {
        sensitiveMatches.push(item);
      }
    } else {
      audienceAll.push(item);
    }
  }

  contentAll.sort((a, b) => b.score - a.score || b.logit - a.logit || a.index - b.index);
  audienceAll.sort((a, b) => b.score - a.score || b.logit - a.logit || a.index - b.index);
  sensitiveMatches.sort((a, b) => b.score - a.score || a.index - b.index);

  const contentPool = contentAll.slice(0, keepPool);
  const audiencePool = audienceAll.slice(0, keepPool);

  const content = contentPool.filter((x) => x.score >= minScore).slice(0, maxItems);
  const audience = audiencePool.filter((x) => x.score >= minScore).slice(0, maxItems);

  const maxSensitiveScore = sensitiveMatches.length ? sensitiveMatches[0].score : 0;
  const hasHighSeverity = sensitiveMatches.some((x) => x.isHighSeverity && x.score >= 0.4);
  let brandSafetyStatus = "brand-safe";
  if (maxSensitiveScore >= 0.5 || hasHighSeverity) {
    brandSafetyStatus = "sensitive-flagged";
  } else if (maxSensitiveScore >= sensitiveAlertThreshold) {
    brandSafetyStatus = "review";
  }

  return {
    threshold: minScore,
    maxPerHead: maxItems,
    totalLabels: n,
    contentCount: contentAll.length,
    audienceCount: audienceAll.length,
    contentAboveThreshold,
    audienceAboveThreshold,
    content,
    audience,
    contentPool,
    audiencePool,
    topContent: contentAll[0] || null,
    topAudience: audienceAll[0] || null,
    sensitiveMatches: sensitiveMatches.slice(0, 10),
    maxSensitiveScore: Number(maxSensitiveScore.toFixed(4)),
    brandSafetyStatus,
    branchCounts,
    hasDemographicTags: audience.some((x) => x.isDemographic),
    histogram: {
      bins: ["0.0–0.1", "0.1–0.2", "0.2–0.3", "0.3–0.4", "0.4–0.5", "0.5–0.6", "0.6–0.7", "0.7–0.8", "0.8–0.9", "0.9–1.0"],
      content: contentHist,
      audience: audienceHist,
    },
    thresholdSweep: THRESHOLD_SWEEP_POINTS.map((t, idx) => ({
      threshold: t,
      content: contentSweep[idx],
      audience: audienceSweep[idx],
      total: contentSweep[idx] + audienceSweep[idx],
    })),
    logitRange: {
      min: Number.isFinite(minLogit) ? Number(minLogit.toFixed(3)) : null,
      max: Number.isFinite(maxLogit) ? Number(maxLogit.toFixed(3)) : null,
    },
    nanCount,
  };
}

/**
 * Re-filter a decoded payload's candidate pools for a new threshold/maxPerHead without re-running ONNX.
 */
export function refilterDecoded(decoded, { threshold = DEFAULT_THRESHOLD, maxPerHead = DEFAULT_MAX_PER_HEAD } = {}) {
  if (!decoded) return null;
  const minScore = Math.min(0.99, Math.max(0.01, Number(threshold) || DEFAULT_THRESHOLD));
  const maxItems = Math.min(50, Math.max(1, Math.round(Number(maxPerHead) || DEFAULT_MAX_PER_HEAD)));
  const contentPool = decoded.contentPool || [];
  const audiencePool = decoded.audiencePool || [];

  const content = contentPool.filter((x) => x.score >= minScore).slice(0, maxItems);
  const audience = audiencePool.filter((x) => x.score >= minScore).slice(0, maxItems);

  const branchCounts = {
    Interest: 0,
    "Purchase Intent": 0,
    Demographic: 0,
    General: 0,
  };
  for (const item of audience) {
    if (branchCounts[item.branch] !== undefined) branchCounts[item.branch] += 1;
  }

  return {
    ...decoded,
    threshold: minScore,
    maxPerHead: maxItems,
    content,
    audience,
    branchCounts,
    hasDemographicTags: audience.some((x) => x.isDemographic),
  };
}

/**
 * Compare two decoded runs (baseline vs edited/redacted) to compute taxonomy shifts and sensitivity deltas.
 */
export function computeTaxonomyDelta(baseline, edited, { threshold = DEFAULT_THRESHOLD } = {}) {
  if (!baseline || !edited) return null;
  const minScore = Number(threshold) || DEFAULT_THRESHOLD;

  const comparePools = (basePool, editPool) => {
    const baseMap = new Map((basePool || []).map((x) => [x.index, x]));
    const editMap = new Map((editPool || []).map((x) => [x.index, x]));
    const allIds = new Set([...baseMap.keys(), ...editMap.keys()]);
    const diffs = [];

    for (const id of allIds) {
      const b = baseMap.get(id);
      const e = editMap.get(id);
      const meta = e || b;
      const baseScore = b ? b.score : 0;
      const editScore = e ? e.score : 0;
      const delta = Number((editScore - baseScore).toFixed(4));
      const wasActive = baseScore >= minScore;
      const isActive = editScore >= minScore;
      diffs.push({
        index: id,
        head: meta.head,
        branch: meta.branch,
        displayName: meta.displayName,
        hierarchyPath: meta.hierarchyPath,
        isSensitive: meta.isSensitive,
        baseScore,
        editScore,
        delta,
        status: !wasActive && isActive
          ? "added"
          : wasActive && !isActive
            ? "dropped"
            : isActive
              ? "retained"
              : "subthreshold",
      });
    }

    diffs.sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta) || b.editScore - a.editScore);
    return {
      all: diffs,
      risers: diffs.filter((d) => d.delta > 0.015).sort((a, b) => b.delta - a.delta).slice(0, 8),
      fallers: diffs.filter((d) => d.delta < -0.015).sort((a, b) => a.delta - b.delta).slice(0, 8),
      added: diffs.filter((d) => d.status === "added"),
      dropped: diffs.filter((d) => d.status === "dropped"),
      maxAbsDelta: diffs.length ? Math.max(...diffs.map((d) => Math.abs(d.delta))) : 0,
    };
  };

  const contentDelta = comparePools(baseline.contentPool, edited.contentPool);
  const audienceDelta = comparePools(baseline.audiencePool, edited.audiencePool);
  const sensitiveDelta = Number(((edited.maxSensitiveScore || 0) - (baseline.maxSensitiveScore || 0)).toFixed(4));

  return {
    threshold: minScore,
    content: contentDelta,
    audience: audienceDelta,
    sensitiveDelta,
    baselineSafety: baseline.brandSafetyStatus,
    editedSafety: edited.brandSafetyStatus,
    safetyChanged: baseline.brandSafetyStatus !== edited.brandSafetyStatus,
  };
}

/**
 * 2-Stage Contextual Brand-Suitability Matrix:
 * Stage 1: ZLM v1 IAB Classify Edge (brandSafetyStatus + Content 3.0 + Audience 1.1)
 * Stage 2: DistilBERT SST-2 English (POSITIVE vs NEGATIVE sentiment + confidence)
 */
export function combineIabAndSentiment(iabDecoded, sentimentResult) {
  if (!iabDecoded || !sentimentResult) return null;

  const polarity = String(sentimentResult.topLabel || "").toUpperCase() === "NEGATIVE"
    ? "NEGATIVE"
    : "POSITIVE";
  const sentimentScore = Number(sentimentResult.topScore ?? 0);
  const safetyTier = iabDecoded.brandSafetyStatus || "brand-safe";

  const rowKey = safetyTier === "sensitive-flagged"
    ? "sensitive"
    : safetyTier === "review"
      ? "caution"
      : "safe";
  const colKey = polarity === "NEGATIVE" ? "negative" : "positive";

  const matrix = {
    safe: {
      positive: {
        verdict: "Premium Placement",
        tone: "good",
        summary: "Non-sensitive IAB taxonomy with positive editorial framing — eligible for standard & premium contextual inventory.",
      },
      negative: {
        verdict: "Contextual Review (Negative Framing)",
        tone: "warn",
        summary: "Benign IAB topic, but Stage 2 flags negative sentiment — review before placing brand-sensitive sponsorships.",
      },
    },
    caution: {
      positive: {
        verdict: "Moderate Suitability (Contextual Check)",
        tone: "warn",
        summary: "Borderline sensitive IAB signal (0.25–0.49) paired with positive framing — suitable for broad tiers with advertiser opt-in.",
      },
      negative: {
        verdict: "Adjacency Hold",
        tone: "bad",
        summary: "Borderline sensitive IAB signal combined with negative sentiment — hold from standard brand-safe placements.",
      },
    },
    sensitive: {
      positive: {
        verdict: "Restricted / Category-Gated",
        tone: "warn",
        summary: "Sensitive IAB category (≥ 0.50) despite constructive/positive tone — gate to age-verified or category-approved buyers.",
      },
      negative: {
        verdict: "Brand-Unsafe Exclusion",
        tone: "bad",
        summary: "Sensitive IAB category reinforced by negative framing — exclude from standard contextual ad bidding.",
      },
    },
  };

  const cell = matrix[rowKey][colKey];
  return {
    rowKey,
    colKey,
    polarity,
    sentimentScore: Number(sentimentScore.toFixed(4)),
    safetyTier,
    topContent: iabDecoded.topContent?.displayName || "None above threshold",
    topContentScore: iabDecoded.topContent?.score ?? 0,
    topAudience: iabDecoded.topAudience?.displayName || "None above threshold",
    topAudienceScore: iabDecoded.topAudience?.score ?? 0,
    sensitiveMatches: iabDecoded.sensitiveMatches || [],
    verdict: cell.verdict,
    tone: cell.tone,
    summary: cell.summary,
  };
}

// ── Feed Parsing (CSV / JSON / TXT) & OWASP-Safe Export ──────────────────────

const FORMULA_LEAD_RE = /^[\t\r\n ]*[=+\-@\t\r]/;

/** OWASP formula-injection safe RFC 4180 CSV cell formatter. */
export function csvCell(value) {
  let str = value == null ? "" : String(value);
  if (FORMULA_LEAD_RE.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** OWASP formula-injection safe Markdown table cell formatter. */
export function mdCell(value) {
  let str = value == null ? "" : String(value);
  if (FORMULA_LEAD_RE.test(str)) {
    str = `'${str}`;
  }
  return str.replace(/\\/g, "\\\\").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
}

/** RFC 4180 CSV parser supporting quoted newlines, escaped quotes, and ragged rows. */
export function parseCsvRows(rawText) {
  const src = String(rawText ?? "").replace(/^\uFEFF/, "");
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
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && src[i + 1] === "\n") i += 1;
      row.push(field);
      if (row.some((cell) => cell.trim() !== "")) rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  row.push(field);
  if (row.some((cell) => cell.trim() !== "")) rows.push(row);
  return rows;
}

/** Detect the best text column index from a CSV header + sample rows. */
export function detectTextColumn(headers, dataRows = []) {
  const primary = /^(text|body|article|article_text|post_text|content|summary|description|copy|message|excerpt)$/i;
  for (let i = 0; i < headers.length; i++) {
    if (primary.test(String(headers[i] ?? "").trim())) return i;
  }
  const secondary = /^(headline|title)$/i;
  for (let i = 0; i < headers.length; i++) {
    if (secondary.test(String(headers[i] ?? "").trim())) return i;
  }
  // Fallback: pick column with highest average character length in sample rows.
  let bestIdx = 0;
  let bestAvg = -1;
  const sample = dataRows.slice(0, 12);
  for (let col = 0; col < headers.length; col++) {
    let sum = 0;
    for (const r of sample) sum += String(r[col] ?? "").length;
    const avg = sample.length ? sum / sample.length : 0;
    if (avg > bestAvg) {
      bestAvg = avg;
      bestIdx = col;
    }
  }
  return bestIdx;
}

/**
 * Parse a user-supplied CSV, JSON, or newline TXT feed into normalized items:
 *   { format, headers, textColIndex, items: [{ rowIndex, id, title, text, rawRow }], error }
 */
export function parseFeedInput(rawText, { formatHint = "auto", textColIndex = null } = {}) {
  const text = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!text) {
    return { format: "txt", headers: [], textColIndex: 0, items: [], error: "Feed input is empty." };
  }

  let fmt = formatHint;
  if (fmt === "auto") {
    if (text.startsWith("[") || text.startsWith("{")) fmt = "json";
    else if (text.includes(",") && text.split(/\r?\n/).length >= 2) fmt = "csv";
    else fmt = "txt";
  }

  if (fmt === "json") {
    try {
      const parsed = JSON.parse(text);
      const arr = Array.isArray(parsed)
        ? parsed
        : Array.isArray(parsed?.items)
          ? parsed.items
          : Array.isArray(parsed?.articles)
            ? parsed.articles
            : Array.isArray(parsed?.rows)
              ? parsed.rows
              : null;
      if (!arr) {
        return {
          format: "json",
          headers: [],
          textColIndex: 0,
          items: [],
          error: "JSON feed must be an array of strings/objects or an object containing items/articles/rows.",
        };
      }
      const items = [];
      for (let i = 0; i < arr.length; i++) {
        const entry = arr[i];
        if (typeof entry === "string") {
          const clean = entry.trim();
          if (clean) items.push({ rowIndex: i + 1, id: `doc-${i + 1}`, title: `Item ${i + 1}`, text: clean });
        } else if (entry && typeof entry === "object") {
          const body = String(
            entry.text ?? entry.body ?? entry.content ?? entry.summary ?? entry.article ?? entry.headline ?? entry.title ?? "",
          ).trim();
          if (!body) continue;
          items.push({
            rowIndex: i + 1,
            id: String(entry.id ?? `doc-${i + 1}`),
            title: String(entry.title ?? entry.headline ?? entry.id ?? `Item ${i + 1}`),
            text: body,
          });
        }
      }
      if (!items.length) {
        return { format: "json", headers: [], textColIndex: 0, items: [], error: "No classifiable text fields found in JSON array." };
      }
      return { format: "json", headers: ["id", "title", "text"], textColIndex: 2, items, error: null };
    } catch (err) {
      return {
        format: "json",
        headers: [],
        textColIndex: 0,
        items: [],
        error: `Invalid JSON feed: ${err?.message ?? err}`,
      };
    }
  }

  if (fmt === "csv") {
    const rows = parseCsvRows(text);
    if (rows.length < 2) {
      return { format: "csv", headers: rows[0] || [], textColIndex: 0, items: [], error: "CSV must include a header row and at least one data row." };
    }
    const headers = rows[0].map((h, i) => String(h ?? "").trim() || `col_${i + 1}`);
    const dataRows = rows.slice(1);
    const chosenCol = Number.isInteger(textColIndex) && textColIndex >= 0 && textColIndex < headers.length
      ? textColIndex
      : detectTextColumn(headers, dataRows);
    const idCol = headers.findIndex((h) => /^(id|slug|url|sku|item_id)$/i.test(h));
    const titleCol = headers.findIndex((h, idx) => idx !== chosenCol && /^(title|headline|section|desk|source)$/i.test(h));

    const items = [];
    for (let i = 0; i < dataRows.length; i++) {
      const r = dataRows[i];
      const body = String(r[chosenCol] ?? "").trim();
      if (!body) continue;
      items.push({
        rowIndex: i + 1,
        id: idCol >= 0 && r[idCol] ? String(r[idCol]).trim() : `row-${i + 1}`,
        title: titleCol >= 0 && r[titleCol] ? String(r[titleCol]).trim() : `Row ${i + 1}`,
        text: body,
        rawRow: r,
      });
    }
    if (!items.length) {
      return { format: "csv", headers, textColIndex: chosenCol, items: [], error: `Column "${headers[chosenCol]}" has no non-empty rows.` };
    }
    return { format: "csv", headers, textColIndex: chosenCol, items, error: null };
  }

  // Plain newline-delimited TXT
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const items = lines.map((line, i) => ({
    rowIndex: i + 1,
    id: `line-${i + 1}`,
    title: `Line ${i + 1}`,
    text: line,
  }));
  return { format: "txt", headers: ["text"], textColIndex: 0, items, error: null };
}

/** Summarize a completed/partial batch audit for executive metrics. */
export function summarizeBatchAudit(rows) {
  const list = Array.isArray(rows) ? rows : [];
  let safeCount = 0;
  let reviewCount = 0;
  let sensitiveCount = 0;
  let totalMs = 0;
  let totalNan = 0;
  const contentFreq = new Map();
  const audienceFreq = new Map();

  for (const r of list) {
    const status = r.decoded?.brandSafetyStatus || "brand-safe";
    if (status === "sensitive-flagged") sensitiveCount += 1;
    else if (status === "review") reviewCount += 1;
    else safeCount += 1;

    totalMs += Number(r.ms || 0);
    totalNan += Number(r.decoded?.nanCount || 0);

    for (const c of r.decoded?.content || []) {
      contentFreq.set(c.displayName, (contentFreq.get(c.displayName) || 0) + 1);
    }
    for (const a of r.decoded?.audience || []) {
      audienceFreq.set(a.displayName, (audienceFreq.get(a.displayName) || 0) + 1);
    }
  }

  const topCategories = [...contentFreq.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, 6)
    .map(([name, count]) => ({ name, count }));

  const topAudiences = [...audienceFreq.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, 6)
    .map(([name, count]) => ({ name, count }));

  return {
    total: list.length,
    safeCount,
    reviewCount,
    sensitiveCount,
    meanMs: list.length ? Math.round(totalMs / list.length) : 0,
    totalNan,
    topCategories,
    topAudiences,
  };
}

export function formatExportCsv(headers, rows) {
  const lines = [headers.map(csvCell).join(",")];
  for (const row of rows) {
    lines.push(row.map(csvCell).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatExportMarkdown(headers, rows) {
  const headerLine = `| ${headers.map(mdCell).join(" | ")} |`;
  const sepLine = `| ${headers.map(() => "---").join(" | ")} |`;
  const bodyLines = rows.map((r) => `| ${r.map(mdCell).join(" | ")} |`);
  return `${[headerLine, sepLine, ...bodyLines].join("\n")}\n`;
}

export function formatExportJson(payload) {
  return `${JSON.stringify(payload, null, 2)}\n`;
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "mortgage-card",
    label: "Mortgage Rates",
    note: "Model-card reference example",
    text: "Mortgage rates fell to a six-month low this week, giving first-time buyers some relief.",
  },
  {
    id: "ev-roadtest",
    label: "EV Road Test",
    note: "Automotive + purchase intent",
    text: "Our 600-mile highway range test of the new dual-motor electric SUV showed 10–80% DC fast charging in 24 minutes and strong cargo room for family road trips.",
  },
  {
    id: "premier-league",
    label: "Football Match",
    note: "Sports hierarchy + fan audience",
    text: "Arsenal reclaimed top spot in the Premier League after a stoppage-time header from a corner kick sealed a 2-1 victory at Emirates Stadium.",
  },
  {
    id: "cloud-security",
    label: "Cloud Security",
    note: "Enterprise tech + B2B audience",
    text: "DevOps teams migrating Kubernetes clusters to zero-trust service meshes are adopting hardware-backed passkeys and automated container vulnerability scanning.",
  },
  {
    id: "craft-travel",
    label: "Kyoto Itinerary",
    note: "Travel + dining audience",
    text: "A five-day autumn itinerary through Kyoto covering boutique ryokan stays, Uji matcha tasting rooms, JR Rail Pass tips, and early-morning temple walks.",
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "basics-mortgage",
    label: "Mortgage Reference (Short)",
    text: "Mortgage rates fell to a six-month low this week, giving first-time buyers some relief.",
  },
  {
    id: "basics-long-shift",
    label: "Long Feature (>128 Tokens)",
    text: "Central banks across Europe held benchmark interest rates steady on Thursday as headline inflation cooled toward two percent, lifting government bond prices and easing borrowing costs for small businesses. Commercial mortgage lenders immediately trimmed five-year fixed home loan rates, spurring renewed refinancing applications from young families entering the residential housing market for the first time. Economists noted that household savings accounts, retirement index funds, and municipal credit markets all strengthened throughout the second quarter as core consumer prices stabilized across major metropolitan regions and regional banks expanded small-business credit lines for local contractors and retail merchants. Meanwhile, in the second half of this long editorial briefing—well past the 128-token serving cutoff—attention shifts completely to winter alpine skiing resorts in Switzerland, backcountry avalanche gear reviews, Gore-Tex shell layering guides, and direct sleeper trains connecting Zurich to Zermatt for weekend snowboarders booking ski passes.",
  },
  {
    id: "basics-sports-gaming",
    label: "Soccer & Esports Overlap",
    text: "Manchester City unveiled its new tactical midfield signings ahead of the Champions League quarterfinal while launching an official esports tournament for football simulation fans.",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze([
  {
    id: "feed-publisher-csv",
    label: "Newsroom Ad Inventory (CSV · 8 articles)",
    format: "csv",
    content: [
      "id,desk,headline,article_text",
      'art-101,Finance,"Mortgage Relief","Mortgage rates fell to a six-month low this week, giving first-time buyers some relief as lenders cut fixed-rate home loan fees."',
      'art-102,Autos,"Electric SUV Comparison","We compared three midsize electric SUVs on real-world highway range, child-seat latch access, and home Level 2 charger installation costs."',
      'art-103,Travel,"Lisbon Weekend Guide","Direct flights to Lisbon are cheaper this shoulder season, with boutique hotels in Alfama and fresh pastel de nata bakeries near every tram stop."',
      'art-104,Breaking,"Wildfire Evacuation","Fast-moving wildfires forced emergency evacuations across three northern counties overnight, destroying dozens of homes and blanketing the valley in smoke."',
      'art-105,Lifestyle,"Single-Malt Whisky Tasting","Distillers in Speyside are finishing small-batch single-malt Scotch whisky in sherry casks for holiday cocktail enthusiasts and spirits collectors."',
      'art-106,Tech,"Local AI Browsers","WebGPU and quantized ONNX runtimes let developers run private speech recognition and semantic search directly inside Chrome without cloud API bills."',
      'art-107,Sports,"Marathon Fueling","Endurance runners preparing for autumn marathons are testing high-carb hydration gels, carbon-plated racing shoes, and heart-rate zone training plans."',
      'art-108,Security,"=HYPERLINK(""https://example.invalid"",""Ransomware Breach"")","Federal prosecutors indicted an international cybercrime ring accused of deploying ransomware malware and stealing payment credentials from hospital networks."',
    ].join("\n"),
  },
  {
    id: "feed-commerce-json",
    label: "Commerce & Product Reviews (JSON · 5 items)",
    format: "json",
    content: JSON.stringify([
      {
        id: "rev-01",
        title: "Espresso Grinder Review",
        text: "This flat-burr home espresso grinder delivers uniform particle size for light-roast specialty coffee beans with whisper-quiet operation on kitchen counters.",
      },
      {
        id: "rev-02",
        title: "4K Gaming Monitor",
        text: "The 32-inch 240Hz OLED monitor pairs crisp 4K HDR contrast with DisplayPort 2.1 and adaptive sync for competitive PC shooters and console RPGs.",
      },
      {
        id: "rev-03",
        title: "Puppy Nutrition Guide",
        text: "Veterinarians recommend balanced DHA-rich puppy kibble, gradual crate training, and early socialization classes for golden retriever and labradoodle owners.",
      },
      {
        id: "rev-04",
        title: "Poker Strategy Book",
        text: "High-stakes Texas Hold'em casino players analyze pot odds, bluff frequency, and sportsbook bankroll management before the Las Vegas tournament series.",
      },
      {
        id: "rev-05",
        title: "Solar Battery Backup",
        text: "Homeowners pairing rooftop solar panels with lithium iron phosphate home batteries are cutting peak utility bills and qualifying for clean-energy tax credits.",
      },
    ], null, 2),
  },
  {
    id: "feed-lines-txt",
    label: "Headline Stream (TXT · 5 lines)",
    format: "txt",
    content: [
      "FDA approves next-generation continuous glucose monitor for adults managing type 2 diabetes.",
      "Indie studio reveals cozy farming RPG with co-op multiplayer launching on Switch and Steam.",
      "Police arrest suspects after armed robbery and high-speed chase through downtown freeway.",
      "Minimalist Scandinavian capsule wardrobe staples for transitional spring office wear.",
      "Index ETF inflows hit record highs as retail investors rebalance retirement IRAs.",
    ].join("\n"),
  },
]);

export const WILD_PERTURBATION_PRESETS = Object.freeze([
  {
    id: "wild-travel-framing",
    label: "Air Travel: Review → Crisis",
    baseline: "Direct transatlantic flights on the new Dreamliner cabin offer wider seats, fast satellite Wi-Fi, and complimentary regional dining for leisure travelers.",
    edits: [
      {
        label: "Swap to mechanical emergency",
        text: "A transatlantic Dreamliner flight declared an emergency after engine failure forced an urgent evacuation on the runway, injuring twelve passengers.",
      },
      {
        label: "Add business-class loyalty focus",
        text: "Direct transatlantic flights on the new Dreamliner business class offer lie-flat suites, lounge access, and corporate frequent-flyer mile redemptions.",
      },
      {
        label: "Redact airline terms",
        text: "The new cabin layout offers wider seats, fast satellite Wi-Fi, and complimentary regional dining for comfortable long-distance journeys.",
      },
    ],
  },
  {
    id: "wild-finance-gambling",
    label: "Finance → Sports Betting",
    baseline: "Retail investors are comparing low-fee S&P 500 index funds and high-yield treasury bills to build diversified long-term retirement portfolios.",
    edits: [
      {
        label: "Shift to casino & poker betting",
        text: "Online gamblers are comparing live casino blackjack tables, high-stakes poker rooms, and parlay sportsbook odds ahead of the weekend championship.",
      },
      {
        label: "Add crypto & ransomware angle",
        text: "Investigators tracked stolen cryptocurrency wallets tied to an illegal darknet ransomware gang laundering funds through unregulated exchanges.",
      },
      {
        label: "Shift to first-time homebuyers",
        text: "Young families are comparing 30-year fixed mortgage rates, FHA down-payment grants, and starter townhomes in suburban school districts.",
      },
    ],
  },
  {
    id: "wild-beverage-shift",
    label: "Dining: Coffee → Spirits",
    baseline: "Local cafés in Portland are serving single-origin pour-over coffee, ceremonial oat matcha lattes, and house-baked sourdough croissants every morning.",
    edits: [
      {
        label: "Swap to craft cocktails & spirits",
        text: "Local bars in Portland are serving barrel-aged bourbon cocktails, hazy IPA craft beer flights, and small-batch gin tastings every evening.",
      },
      {
        label: "Add underage vaping warning",
        text: "Health regulators issued enforcement warnings against illicit flavored e-cigarettes, nicotine vaping pods, and illegal drug sales near campuses.",
      },
    ],
  },
]);

export const WILD_ADJACENCY_PAIRS = Object.freeze([
  {
    id: "pair-travel",
    title: "Aviation: Cabin Review vs Emergency Landing",
    safeText: "Passengers praised the quiet Airbus A350 cabin, generous legroom, and smooth on-time arrival into Tokyo Haneda.",
    riskText: "Emergency crews surrounded the Airbus A350 after a runway fire forced passengers down inflatable evacuation slides with multiple injuries.",
  },
  {
    id: "pair-tech",
    title: "Software: Cloud Engineering vs Cybercrime",
    safeText: "Frontend engineers use WebAssembly, static site generators, and automated accessibility testing to ship fast progressive web apps.",
    riskText: "Hackers distributed trojan spyware and pirated software cracks through spam phishing links to compromise corporate credentials.",
  },
  {
    id: "pair-drink",
    title: "Beverage: Sparkling Tea vs Spirits Bar",
    safeText: "Botanical sparkling green tea and zero-proof citrus mocktails are leading summer grocery beverage launches.",
    riskText: "Small-batch rye whiskey, vodka martinis, and high-ABV imperial stouts anchor the distillery's autumn tasting menu.",
  },
  {
    id: "pair-finance",
    title: "Money: Retirement Savings vs Casino Wagering",
    safeText: "Certified financial planners advise automating monthly 401(k) contributions and building a six-month emergency savings account.",
    riskText: "Online sportsbook apps and slot-machine casinos report surging weekend gambling wagers and high-roller poker buy-ins.",
  },
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "mm-ev-review",
    label: "EV Launch Praise (Safe × Positive)",
    text: "The new compact electric hatchback delivers crisp handling, intuitive charging software, and genuinely affordable monthly lease payments for city commuters.",
  },
  {
    id: "mm-laptop-refund",
    label: "Laptop Review Frustration (Safe × Negative)",
    text: "After the latest firmware update this laptop battery drains in two hours, the trackpad freezes constantly, and technical support refused to honor the warranty.",
  },
  {
    id: "mm-brewery-praise",
    label: "Craft Brewery Award (Sensitive × Positive)",
    text: "This independent family distillery won gold for its crisp dry-hopped pale ale and warm, welcoming tasting room overlooking the river.",
  },
  {
    id: "mm-disaster-crisis",
    label: "Wildfire Crisis (Sensitive × Negative)",
    text: "Devastating wildfires tore through coastal neighborhoods overnight, leaving hundreds homeless and overwhelming emergency responders in hazardous smoke.",
  },
  {
    id: "mm-mortgage-relief",
    label: "Mortgage Relief (Safe × Positive)",
    text: "Mortgage rates fell to a six-month low this week, giving first-time homebuyers welcome relief and making monthly payments much more manageable.",
  },
]);
