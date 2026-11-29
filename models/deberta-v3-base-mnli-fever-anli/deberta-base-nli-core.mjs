// Pure core logic, presets, parsers, and 3-class NLI scoring math for DeBERTa-v3-Base MNLI/FEVER/ANLI
// (Xenova/DeBERTa-v3-base-mnli-fever-anli, upstream MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli,
// base encoder: microsoft/deberta-v3-base).
// Zero DOM dependencies — shared across the Web Worker, all 5 frontend routes, and Node tests.

export const MODEL_ID = "Xenova/DeBERTa-v3-base-mnli-fever-anli";
export const UPSTREAM_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli";
export const BASE_ENCODER = "microsoft/deberta-v3-base";
export const MODEL_TASK = "zero-shot-classification";
export const MODEL_TYPE = "deberta-v2";
export const ARCHITECTURES = "DebertaV2ForSequenceClassification";
export const WASM_DTYPE = "q8";
export const WASM_MODEL_BYTES = 244_291_931;
export const TOKENIZER_BYTES = 8_656_551;
export const CONFIG_BYTES = 1_605;
export const WASM_BYTES = 252_950_087;
export const WASM_SIZE_MB = 252.95;
export const LICENSE_SPDX = "mit";
export const MAX_POSITION_EMBEDDINGS = 512;
export const POSITION_BUCKETS = 256;
export const HIDDEN_SIZE = 768;
export const NUM_LAYERS = 12;
export const NUM_HEADS = 12;
export const INTERMEDIATE_SIZE = 3072;
export const VOCAB_SIZE = 128_100;
export const TRAIN_PAIRS_COUNT = 763_913;
export const DEFAULT_HYPOTHESIS_TEMPLATE = "This example is {}.";

// Stage 1 Multi-Model metadata (reuses ../../snowflake-arctic-embed-xs/worker.js)
export const ARCTIC_MODEL_ID = "Snowflake/snowflake-arctic-embed-xs";
export const ARCTIC_DTYPE = "q8";
export const ARCTIC_SIZE_MB = 22.97;
export const ARCTIC_DIM = 384;
export const ARCTIC_QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";
export const COMBINED_PACK_SIZE_MB = 275.9;

export const DEFAULT_ID2LABEL = Object.freeze({
  0: "entailment",
  1: "neutral",
  2: "contradiction",
});

export function countNonFinite(values) {
  let count = 0;
  for (let i = 0; i < (values?.length ?? 0); i++) {
    if (!Number.isFinite(Number(values[i]))) count += 1;
  }
  return count;
}

export function softmax(values) {
  const arr = Array.from(values || [], Number);
  if (!arr.length) return [];
  let max = -Infinity;
  for (const v of arr) {
    if (Number.isFinite(v) && v > max) max = v;
  }
  if (!Number.isFinite(max)) return arr.map(() => 0);
  const exps = arr.map((v) => (Number.isFinite(v) ? Math.exp(v - max) : 0));
  const sum = exps.reduce((a, b) => a + b, 0);
  if (!Number.isFinite(sum) || sum <= 0) return arr.map(() => 0);
  return exps.map((e) => e / sum);
}

/**
 * Parse comma- or newline-separated candidate labels while preserving order and removing
 * case-insensitive duplicates.
 */
export function parseCandidateLabels(raw) {
  const seen = new Set();
  const out = [];
  for (const part of String(raw ?? "").split(/[,\n]+/)) {
    const label = part.trim();
    if (!label) continue;
    const key = label.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(label);
  }
  return out;
}

/**
 * Build a hypothesis string from template + label, matching Transformers.js `{}` substitution.
 */
export function buildHypothesis(template, label) {
  const tpl = String(template || DEFAULT_HYPOTHESIS_TEMPLATE).trim() || DEFAULT_HYPOTHESIS_TEMPLATE;
  const cleanLabel = String(label ?? "").trim();
  if (tpl.includes("{}")) return tpl.replace("{}", cleanLabel);
  return `${tpl} ${cleanLabel}`.trim();
}

/**
 * Resolve dynamic 3-class NLI indices from model config `id2label` so entailment/neutral/
 * contradiction never hardcode index orderings across checkpoints.
 */
export function resolveNliClassIndices(id2label = DEFAULT_ID2LABEL) {
  const entries = Object.entries(
    id2label && typeof id2label === "object" ? id2label : DEFAULT_ID2LABEL,
  )
    .map(([k, v]) => [Number(k), String(v).toLowerCase()])
    .filter(([k]) => Number.isFinite(k))
    .sort((a, b) => a[0] - b[0]);

  const classNames = entries.length
    ? entries.map(([, name]) => name)
    : ["entailment", "neutral", "contradiction"];

  const exactIdx = (target) => classNames.findIndex((n) => n === target);

  let entailmentIdx = exactIdx("entailment");
  if (entailmentIdx < 0) {
    entailmentIdx = classNames.findIndex((n) => n.includes("entail") && !n.includes("not_"));
  }
  if (entailmentIdx < 0) entailmentIdx = 0;

  let contradictionIdx = exactIdx("contradiction");
  if (contradictionIdx < 0) {
    contradictionIdx = classNames.findIndex(
      (n, idx) => idx !== entailmentIdx && (n.includes("contra") || n.includes("not_entail")),
    );
  }
  if (contradictionIdx < 0) {
    contradictionIdx = classNames.findIndex((_, idx) => idx !== entailmentIdx);
  }
  if (contradictionIdx < 0) contradictionIdx = Math.min(2, classNames.length - 1);

  let neutralIdx = exactIdx("neutral");
  if (neutralIdx < 0) {
    neutralIdx = classNames.findIndex(
      (n, idx) => idx !== entailmentIdx && idx !== contradictionIdx && n.includes("neut"),
    );
  }
  if (neutralIdx < 0) {
    neutralIdx = classNames.findIndex((_, idx) =>
      idx !== entailmentIdx && idx !== contradictionIdx
    );
  }

  return {
    classNames,
    entailmentIdx,
    neutralIdx,
    contradictionIdx,
  };
}

/**
 * Compute exact Transformers.js ZeroShotClassificationPipeline-equivalent scores and 3-class
 * (`entailment`, `neutral`, `contradiction`) probabilities from raw per-hypothesis logit arrays.
 *
 * - multiLabel === true (or 1 label): softmax([contradictionLogit, entailmentLogit])[1] per label.
 * - multiLabel === false (2+ labels): softmax(all entailmentLogits) across candidate labels.
 */
export function scoreFromTriClassNliLogits(
  nliRows,
  id2label = DEFAULT_ID2LABEL,
  multiLabel = false,
) {
  const rows = Array.isArray(nliRows) ? nliRows : [];
  const { classNames, entailmentIdx, neutralIdx, contradictionIdx } = resolveNliClassIndices(
    id2label,
  );
  const softmaxEach = Boolean(multiLabel) || rows.length <= 1;

  let nanCount = 0;
  const rawEntails = [];
  const enriched = rows.map((row) => {
    const logits = Array.from(row?.logits || [], Number);
    nanCount += countNonFinite(logits);
    const probs = softmax(logits);
    const entailLogit = Number.isFinite(logits[entailmentIdx]) ? logits[entailmentIdx] : 0;
    const neutralLogit = neutralIdx >= 0 && Number.isFinite(logits[neutralIdx])
      ? logits[neutralIdx]
      : 0;
    const contraLogit = Number.isFinite(logits[contradictionIdx]) ? logits[contradictionIdx] : 0;

    if (softmaxEach) {
      rawEntails.push([contraLogit, entailLogit]);
    } else {
      rawEntails.push(entailLogit);
    }

    const entailmentProb = probs[entailmentIdx] ?? 0;
    const neutralProb = neutralIdx >= 0 ? (probs[neutralIdx] ?? 0) : 0;
    const contradictionProb = probs[contradictionIdx] ?? 0;

    let predictedClass = "neutral";
    if (entailmentProb >= neutralProb && entailmentProb >= contradictionProb) {
      predictedClass = "entailment";
    } else if (contradictionProb >= neutralProb && contradictionProb > entailmentProb) {
      predictedClass = "contradiction";
    }

    return {
      label: String(row?.label ?? ""),
      hypothesis: String(row?.hypothesis ?? ""),
      logits,
      probs,
      entailmentLogit: entailLogit,
      neutralLogit,
      contradictionLogit: contraLogit,
      logitMargin: entailLogit - contraLogit,
      entailmentProb,
      neutralProb,
      contradictionProb,
      predictedClass,
      tokenCount: Number(row?.tokenCount ?? 0),
      usedTokens: Number(row?.usedTokens ?? 0),
      truncated: Boolean(row?.truncated),
    };
  });

  const labelScores = softmaxEach
    ? rawEntails.map((pair) => softmax(pair)[1] ?? 0)
    : softmax(rawEntails);

  const scored = enriched
    .map((item, idx) => ({
      label: item.label,
      score: labelScores[idx] ?? 0,
      entailmentProb: item.entailmentProb,
      neutralProb: item.neutralProb,
      contradictionProb: item.contradictionProb,
      entailmentLogit: item.entailmentLogit,
      neutralLogit: item.neutralLogit,
      contradictionLogit: item.contradictionLogit,
      logitMargin: item.logitMargin,
      predictedClass: item.predictedClass,
      logits: item.logits,
      probs: item.probs,
      hypothesis: item.hypothesis,
      tokenCount: item.tokenCount,
      usedTokens: item.usedTokens,
      truncated: item.truncated,
    }))
    .sort((a, b) => b.score - a.score);

  const nliByLabel = new Map(enriched.map((item) => [item.label, item]));
  const nli = scored.map((s) => nliByLabel.get(s.label));

  return {
    scored,
    nli,
    classNames,
    indices: { entailmentIdx, neutralIdx, contradictionIdx },
    nanCount,
    multiLabel: Boolean(multiLabel),
  };
}

/**
 * Score a direct 3-class NLI (premise, hypothesis) pair without zero-shot label competition.
 */
export function scoreDirectNliPair(row, id2label = DEFAULT_ID2LABEL) {
  const { classNames, entailmentIdx, neutralIdx, contradictionIdx } = resolveNliClassIndices(
    id2label,
  );
  const logits = Array.from(row?.logits || [], Number);
  const nanCount = countNonFinite(logits);
  const probs = softmax(logits);

  const entailmentLogit = Number.isFinite(logits[entailmentIdx]) ? logits[entailmentIdx] : 0;
  const neutralLogit = neutralIdx >= 0 && Number.isFinite(logits[neutralIdx])
    ? logits[neutralIdx]
    : 0;
  const contradictionLogit = Number.isFinite(logits[contradictionIdx])
    ? logits[contradictionIdx]
    : 0;

  const entailmentProb = probs[entailmentIdx] ?? 0;
  const neutralProb = neutralIdx >= 0 ? (probs[neutralIdx] ?? 0) : 0;
  const contradictionProb = probs[contradictionIdx] ?? 0;

  const candidates = [
    { name: "entailment", prob: entailmentProb },
    { name: "neutral", prob: neutralProb },
    { name: "contradiction", prob: contradictionProb },
  ].sort((a, b) => b.prob - a.prob);

  const verdict = candidates[0]?.name || "neutral";
  const confidence = candidates[0]?.prob ?? 0;
  const binaryEntailScore = softmax([contradictionLogit, entailmentLogit])[1] ?? 0;

  return {
    id: row?.id ?? null,
    label: String(row?.label ?? ""),
    premise: String(row?.premise ?? ""),
    hypothesis: String(row?.hypothesis ?? ""),
    verdict,
    confidence,
    binaryEntailScore,
    entailmentProb,
    neutralProb,
    contradictionProb,
    entailmentLogit,
    neutralLogit,
    contradictionLogit,
    logitMargin: entailmentLogit - contradictionLogit,
    logits,
    probs,
    classNames,
    indices: { entailmentIdx, neutralIdx, contradictionIdx },
    tokenCount: Number(row?.tokenCount ?? 0),
    usedTokens: Number(row?.usedTokens ?? 0),
    truncated: Boolean(row?.truncated),
    nanCount,
  };
}

/**
 * Compute Shannon entropy in bits over a score distribution (normalizes positive scores when
 * multi-label independent probabilities are passed).
 */
export function shannonEntropy(scores) {
  const list = Array.from(scores || [], Number).filter((v) => Number.isFinite(v) && v >= 0);
  if (list.length <= 1) return { bits: 0, maxBits: 0, normalized: 0 };
  const sum = list.reduce((a, b) => a + b, 0);
  const maxBits = Math.log2(list.length);
  if (sum <= 0) return { bits: maxBits, maxBits, normalized: 1 };
  let bits = 0;
  for (const v of list) {
    const p = v / sum;
    if (p > 0) bits -= p * Math.log2(p);
  }
  return {
    bits,
    maxBits,
    normalized: maxBits > 0 ? Math.min(1, Math.max(0, bits / maxBits)) : 0,
  };
}

// ── Cosine & 2-Stage Retrieval → NLI Verification Helpers ────────────────────

export function cosineSimilarity(a, b) {
  const len = Math.min(a?.length ?? 0, b?.length ?? 0);
  if (!len) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < len; i++) {
    const va = Number(a[i]) || 0;
    const vb = Number(b[i]) || 0;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

export function rankEvidenceByCosine(queryVec, corpus, corpusVecs, topK = 5) {
  const scored = (corpus || []).map((entry, idx) => ({
    id: entry.id || `EV-${idx + 1}`,
    title: typeof entry === "string" ? entry : entry.title || entry.label || `Passage ${idx + 1}`,
    passage: typeof entry === "string" ? entry : entry.passage || entry.text || "",
    domain: typeof entry === "string" ? "general" : entry.domain || "general",
    cosine: cosineSimilarity(queryVec, corpusVecs?.[idx]),
    embeddingRank: 0,
  }));
  scored.sort((a, b) => b.cosine - a.cosine);
  scored.forEach((item, idx) => {
    item.embeddingRank = idx + 1;
  });
  const k = Math.max(1, Math.min(scored.length, Math.floor(Number(topK) || 5)));
  return {
    allRanked: scored,
    shortlist: scored.slice(0, k),
  };
}

export function compareRetrievalVsNli(shortlist, nliPairsResult) {
  const rows = Array.isArray(shortlist) ? shortlist : [];
  const verified = Array.isArray(nliPairsResult) ? nliPairsResult : [];
  const byId = new Map(verified.map((v) => [v.id || v.label, v]));

  const merged = rows.map((item) => {
    const nli = byId.get(item.id) || byId.get(item.title) || null;
    const entailProb = nli?.entailmentProb ?? 0;
    const neutralProb = nli?.neutralProb ?? 0;
    const contraProb = nli?.contradictionProb ?? 0;
    const margin = nli?.logitMargin ?? 0;
    const supportScore = nli?.binaryEntailScore ?? entailProb;
    return {
      id: item.id,
      title: item.title,
      domain: item.domain,
      passage: item.passage,
      embeddingRank: item.embeddingRank,
      cosine: item.cosine,
      verdict: nli?.verdict ?? "neutral",
      supportScore,
      entailmentProb: entailProb,
      neutralProb,
      contradictionProb: contraProb,
      logitMargin: margin,
      nliRank: 0,
      rankDelta: 0,
    };
  });

  const verdictRank = { entailment: 2, contradiction: 1, neutral: 0 };
  merged.sort((a, b) => {
    const vr = (verdictRank[b.verdict] ?? 0) - (verdictRank[a.verdict] ?? 0);
    if (vr !== 0) return vr;
    if (a.verdict === "entailment") return b.entailmentProb - a.entailmentProb;
    if (a.verdict === "contradiction") return b.contradictionProb - a.contradictionProb;
    return b.cosine - a.cosine;
  });
  merged.forEach((row, idx) => {
    row.nliRank = idx + 1;
    row.rankDelta = row.embeddingRank - row.nliRank;
  });
  return merged;
}

// ── OWASP Formula-Safe RFC 4180 CSV + Provenance JSON ────────────────────────

const FORMULA_PREFIX_RE = /^[ \t\r\n]*[=+\-@\t\r]/;

export function escapeCsvCell(value) {
  let s = value == null ? "" : String(value);
  if (FORMULA_PREFIX_RE.test(s)) {
    s = `'${s}`;
  }
  if (/[",\n\r]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = `${cols.map(escapeCsvCell).join(",")}\r\n`;
  if (!Array.isArray(rows) || !rows.length) return header;
  const body = rows
    .map((row) => cols.map((col) => escapeCsvCell(row?.[col] ?? "")).join(","))
    .join("\r\n");
  return `${header}${body}\r\n`;
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: MODEL_ID,
      baseEncoder: BASE_ENCODER,
      task: MODEL_TASK,
      license: LICENSE_SPDX,
      dtype: WASM_DTYPE,
      sizeMB: WASM_SIZE_MB,
      exportedAt: new Date().toISOString(),
      ...(payload && typeof payload === "object" ? payload : {}),
    },
    null,
    2,
  );
}

// ── RFC 4180 Ragged-Safe CSV, JSONL & Document Upload Parsers ────────────────

/**
 * Parse RFC 4180 CSV text handling quoted fields, embedded newlines, escaped "" quotes, and
 * ragged rows cleanly without throwing.
 */
export function parseRaggedCsv(text) {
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

  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }

  return rows.filter((r) => r.some((cell) => cell.trim() !== ""));
}

function docFromJsonEntry(entry, idx, fallbackPrefix) {
  if (typeof entry === "string") {
    const t = entry.trim();
    return t ? { id: `${fallbackPrefix}-${idx + 1}`, title: `Record ${idx + 1}`, text: t } : null;
  }
  if (entry && typeof entry === "object") {
    const t = String(
      entry.text ?? entry.claim ?? entry.body ?? entry.content ?? entry.message ?? entry.premise ??
        entry.summary ??
        "",
    ).trim();
    if (!t) return null;
    const id = String(entry.id ?? entry.ticket_id ?? `${fallbackPrefix}-${idx + 1}`).trim();
    const title = String(entry.title ?? entry.subject ?? id).trim();
    return { id, title, text: t };
  }
  return null;
}

/**
 * Parse uploaded `.csv`, `.jsonl`/`.ndjson`, `.json`, `.md`, or `.txt` documents into normalized
 * `{ id, title, text }` records.
 */
export function parseUploadedDocuments(
  rawText,
  filename = "upload.txt",
  { splitBlocks = false } = {},
) {
  const clean = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!clean) throw new Error(`File "${filename}" is empty.`);
  const lower = String(filename || "").toLowerCase();

  if (lower.endsWith(".jsonl") || lower.endsWith(".ndjson")) {
    const lines = clean.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const docs = [];
    for (let i = 0; i < lines.length; i++) {
      let parsed;
      try {
        parsed = JSON.parse(lines[i]);
      } catch (err) {
        throw new Error(`Invalid JSONL on line ${i + 1} of "${filename}": ${err?.message || err}`);
      }
      const doc = docFromJsonEntry(parsed, i, "JSONL");
      if (doc) docs.push(doc);
    }
    if (!docs.length) throw new Error(`No non-empty text records found in "${filename}".`);
    return docs;
  }

  if (lower.endsWith(".json")) {
    let parsed;
    try {
      parsed = JSON.parse(clean);
    } catch (err) {
      throw new Error(`Invalid JSON in "${filename}": ${err?.message || err}`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.records)
      ? parsed.records
      : Array.isArray(parsed?.items)
      ? parsed.items
      : [parsed];
    const docs = [];
    list.forEach((entry, idx) => {
      const doc = docFromJsonEntry(entry, idx, "JSON");
      if (doc) docs.push(doc);
    });
    if (!docs.length) throw new Error(`No non-empty text records found in "${filename}".`);
    return docs;
  }

  if (lower.endsWith(".csv")) {
    const table = parseRaggedCsv(clean);
    if (!table.length) throw new Error(`CSV "${filename}" contains no rows.`);
    const header = table[0].map((h) => h.trim().toLowerCase());
    const textCol = header.findIndex((h) =>
      [
        "text",
        "claim",
        "body",
        "content",
        "message",
        "premise",
        "ticket",
        "description",
        "clause",
      ].includes(h)
    );
    const idCol = header.findIndex((h) =>
      ["id", "ticket_id", "claim_id", "key", "code"].includes(h)
    );
    const titleCol = header.findIndex((h) => ["title", "subject", "name", "summary"].includes(h));
    const hasHeader = textCol >= 0 || idCol >= 0 || titleCol >= 0;
    const dataRows = hasHeader ? table.slice(1) : table;
    if (!dataRows.length) throw new Error(`CSV "${filename}" has a header but no data rows.`);

    const docs = [];
    dataRows.forEach((r, idx) => {
      const nonIdText = r
        .filter((_, colIdx) => colIdx !== idCol)
        .map((c) => c.trim())
        .filter(Boolean)
        .join(" — ");
      const fallbackText = nonIdText || r.map((c) => c.trim()).filter(Boolean).join(" — ");
      const candidateText = textCol >= 0 && r[textCol] != null ? r[textCol].trim() : fallbackText;
      const resolvedText = candidateText || fallbackText;
      if (!resolvedText) return;
      const id = idCol >= 0 && r[idCol]?.trim() ? r[idCol].trim() : `CSV-${idx + 1}`;
      const title = titleCol >= 0 && r[titleCol]?.trim() ? r[titleCol].trim() : id;
      docs.push({ id, title, text: resolvedText });
    });
    if (!docs.length) throw new Error(`No non-empty text rows found in "${filename}".`);
    return docs;
  }

  if (lower.endsWith(".md") || lower.endsWith(".markdown")) {
    const sections = clean.split(/\n(?=#{1,3}\s+)/).map((s) => s.trim()).filter(Boolean);
    if (sections.length > 1) {
      return sections.map((sec, idx) => {
        const firstLineEnd = sec.indexOf("\n");
        const heading = (firstLineEnd >= 0 ? sec.slice(0, firstLineEnd) : sec)
          .replace(/^#+\s*/, "")
          .trim();
        const body = firstLineEnd >= 0 ? sec.slice(firstLineEnd + 1).trim() : sec;
        return {
          id: `MD-${idx + 1}`,
          title: heading || `Section ${idx + 1}`,
          text: body || heading,
        };
      });
    }
  }

  if (splitBlocks) {
    const blocks = clean.split(/\n\s*\n+/).map((b) => b.trim()).filter(Boolean);
    if (blocks.length > 1) {
      return blocks.map((b, idx) => ({
        id: `DOC-${idx + 1}`,
        title: `${filename} · Block ${idx + 1}`,
        text: b,
      }));
    }
  }

  return [{ id: "DOC-1", title: filename, text: clean }];
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "mnli-politics",
    label: "MNLI Topic & Policy",
    text:
      "Angela Merkel served as Chancellor of Germany and led the Christian Democratic Union through four federal parliamentary terms in Berlin.",
    labels: "politics, economy, entertainment, environment, sports",
    template: "This text is about {}.",
    multiLabel: false,
  },
  {
    id: "fever-evidence",
    label: "FEVER Claim Check",
    text:
      "The James Webb Space Telescope operates near the Sun-Earth L2 Lagrange point roughly 1.5 million kilometers from Earth and observes primarily in the infrared spectrum.",
    labels:
      "infrared space observatory at L2, manned lunar landing craft, underwater acoustic buoy, medieval manuscript archive",
    template: "The evidence states that this is a {}.",
    multiLabel: false,
  },
  {
    id: "anli-reasoning",
    label: "ANLI Multi-Sentence",
    text:
      "Although the regional bridge reopened to commuter buses on Monday morning, heavy freight trucks remain detoured onto the coastal highway until structural load sensors pass Friday inspection.",
    labels:
      "partial reopening excluding freight, full bridge closure to all vehicles, permanent highway demolition",
    template: "The passage entails {}.",
    multiLabel: false,
  },
  {
    id: "product-review",
    label: "Review (Multi-Label)",
    text:
      "The mechanical keyboard delivers crisp tactile feedback and three-week wireless battery life, though the aluminum wrist rest arrived scratched out of the box.",
    labels:
      "positive typing feel, long battery endurance, shipping cosmetic damage, software driver crash",
    template: "This customer review reports {}.",
    multiLabel: true,
  },
]);

export const BASICS_NLI_BENCHMARKS = Object.freeze([
  {
    id: "fever-supported",
    label: "FEVER-NLI · Supported Fact",
    regime: "FEVER-NLI",
    premise:
      "Marie Curie was awarded the Nobel Prize in Physics in 1903 together with Pierre Curie and Henri Becquerel, and later won the 1911 Nobel Prize in Chemistry for isolating radium.",
    hypothesis: "Marie Curie received Nobel Prizes in both Physics and Chemistry.",
    expected: "entailment",
    note: "Multi-clause Wikipedia evidence entails the conjunction of both awards.",
  },
  {
    id: "fever-refuted",
    label: "FEVER-NLI · Refuted Claim",
    regime: "FEVER-NLI",
    premise:
      "Mercury is the smallest planet in the Solar System and orbits closest to the Sun, completing one revolution every 88 Earth days with no natural moons.",
    hypothesis: "Mercury has two natural moons orbiting its equator.",
    expected: "contradiction",
    note: "Tests explicit factual contradiction ('no natural moons' vs 'two natural moons').",
  },
  {
    id: "mnli-neutral",
    label: "MNLI · Unstated Motive (Neutral)",
    regime: "MNLI",
    premise:
      "The municipal library extended weekday evening hours until 21:00 starting in October and added twelve quiet study booths on the second floor.",
    hypothesis:
      "City council members extended library hours because university dormitories lost Wi-Fi.",
    expected: "neutral",
    note:
      "Consistent with the premise, yet the causal motive is unstated -> must be neutral, not contradiction.",
  },
  {
    id: "anli-deduction",
    label: "ANLI · Multi-Step Deduction",
    regime: "ANLI",
    premise:
      "Every badge printed before March requires a firmware tap at Gate B, and Elena's visitor badge was issued last February before the lobby kiosk upgrade.",
    hypothesis: "Elena needs to tap her badge at Gate B.",
    expected: "entailment",
    note: "Requires temporal ordering (February < March) plus universal rule binding.",
  },
]);

export const BASICS_FACT_CHAIN = Object.freeze({
  evidence:
    "In 2024, Northwind Grid commissioned a 400 MW offshore wind array in the Dogger Bank zone, connecting via a high-voltage DC cable to Blyth. Construction stayed 12 million euros under budget, though final grid synchronization slipped by three weeks due to winter storms. No marine mammal exclusion zone breaches were recorded during piling.",
  steps: [
    {
      id: "step-1",
      label: "Step 1 · Capacity & Location",
      hypothesis: "Northwind Grid built a 400 MW offshore wind array connected to Blyth.",
      expected: "entailment",
    },
    {
      id: "step-2",
      label: "Step 2 · Schedule Claim",
      hypothesis: "The wind array synchronized to the grid three weeks ahead of schedule.",
      expected: "contradiction",
    },
    {
      id: "step-3",
      label: "Step 3 · Unverified Financing",
      hypothesis: "Half of the project debt was financed by municipal green bonds.",
      expected: "neutral",
    },
  ],
});

export const BASICS_PASSAGES = Object.freeze([
  {
    id: "cloud-migration",
    label: "Cloud Outage Note",
    text:
      "Our checkout API stayed healthy during the database failover, yet customers saw 45-second timeouts because the edge CDN certificate rotated without reloading the ingress cache.",
    labels:
      "infrastructure incident, payment processor outage, UI design feedback, pricing complaint",
  },
  {
    id: "trial-cancellation",
    label: "Enterprise Trial Blocker",
    text:
      "Engineering loved the keyboard shortcuts and offline sync, but our legal team blocked rollout until you offer EU-only storage residency.",
    labels: "product praise, enterprise compliance blocker, technical bug, refund request",
  },
  {
    id: "fever-science",
    label: "FEVER Science Snippet",
    text:
      "Liquid water cannot persist on the open surface of Mars today because the thin atmosphere sits below the triple-point pressure, causing exposed ice to sublimate directly into vapor.",
    labels:
      "planetary physics explanation, spacecraft launch failure, agricultural irrigation policy, oceanography survey",
  },
]);

export const BASICS_TEMPLATE_PRESETS = Object.freeze([
  "This example is {}.",
  "The evidence supports the claim of {}.",
  "This passage expresses {}.",
  "A triage router should classify this as {}.",
]);

export const CALIBRATION_SWEEP_PRESETS = Object.freeze([
  {
    id: "multi-intent",
    label: "Dual-Intent Ticket (Both True)",
    text:
      "Please reset MFA on my account so I can sign in, and also send a PDF receipt for last month's invoice.",
    labels: "account access help, billing receipt request, shipping damage, feature feedback",
    template: "This ticket requests {}.",
  },
  {
    id: "out-of-scope",
    label: "Out-of-Scope Text (All False)",
    text:
      "Mix 250 grams of sourdough starter with warm water and sea salt, then rest the dough for forty minutes before folding.",
    labels: "software bug report, credit card fraud, medical dosage question, airline delay",
    template: "This text is about {}.",
  },
  {
    id: "clean-single",
    label: "Crisp Single Intent",
    text:
      "Flight BA284 from London Heathrow was cancelled due to dense fog, leaving fifty passengers rebooked on tomorrow morning's departure.",
    labels: "airline disruption, restaurant review, stock earnings, software release",
    template: "This report describes {}.",
  },
]);

export const PRACTICAL_LABELS =
  "billing & refunds, account security, shipping & fulfillment, product bug, compliance & privacy, feature request";
export const PRACTICAL_TEMPLATE = "This inbound item belongs to {}.";

export const PRACTICAL_QUEUE = Object.freeze([
  {
    id: "CLM-101",
    title: "Duplicate enterprise invoice",
    text:
      "We received two ACH debit notices (#8841 and #8842) for the same April renewal seat count. Please void the duplicate charge.",
  },
  {
    id: "CLM-102",
    title: "SSO SAML assertion failure",
    text:
      "After rotating our Okta IdP certificate, engineers see InvalidSignature on SSO login and cannot access staging repositories.",
  },
  {
    id: "CLM-103",
    title: "Damaged parcel on arrival",
    text:
      "The courier left the hardware dev-kit box in standing rain and the outer carton arrived crushed with a cracked bezel.",
  },
  {
    id: "CLM-104",
    title: "CSV export crashes on Safari",
    text:
      "Clicking Export Ledger throws a TypeError in WebKit when a cell contains an embedded newline inside double quotes.",
  },
  {
    id: "CLM-105",
    title: "GDPR Article 17 erasure",
    text:
      "Pursuant to GDPR Article 17, delete all user telemetry tied to tenant EU-4491 and return a signed deletion confirmation.",
  },
  {
    id: "CLM-106",
    title: "Keyboard shortcut request",
    text:
      "It would save our moderators hours every week if Cmd+K opened a quick label picker inside the review queue.",
  },
  {
    id: "CLM-107",
    title: "Ambiguous hello note",
    text:
      "Hi team, just checking in before Friday's call — let me know who will be joining from your side.",
  },
  {
    id: "CLM-108",
    title: "Suspicious token export",
    text:
      "An unverified OAuth app requested offline_access scopes for three admin accounts outside business hours.",
  },
]);

export const WILD_ADVERSARIAL_PROBES = Object.freeze([
  {
    id: "double-negation",
    category: "Double Negation (ANLI)",
    premise:
      "At no point did the engineering lead refuse to patch the authentication bypass before the release freeze.",
    hypothesis: "The engineering lead patched or agreed to patch the authentication bypass.",
    expected: "entailment",
    note:
      "Bag-of-words latches onto 'refuse'; 3-class NLI resolves 'at no point... refuse' -> entailment.",
  },
  {
    id: "distractor-clause",
    category: "Distractor Clause Trap",
    premise:
      "While the marketing brochure promised instant 5-minute onboarding across legacy ERPs, the post-audit report confirmed enterprise SAML migrations actually required 14 days.",
    hypothesis: "Enterprise SAML migrations required only 5 minutes.",
    expected: "contradiction",
    note:
      "Distractor '5-minute' in the concessive clause lures shallow matching; the main assertion states 14 days -> contradiction.",
  },
  {
    id: "subject-object-swap",
    category: "Entity Role Swap",
    premise:
      "Nordic Wind Systems acquired Atlas Grid Analytics in an all-cash deal valued at 410 million euros.",
    hypothesis: "Atlas Grid Analytics acquired Nordic Wind Systems.",
    expected: "contradiction",
    note: "Identical vocabulary with inverted buyer/seller syntax must yield contradiction.",
  },
  {
    id: "unstated-causal-leap",
    category: "Unstated Cause (3-Class Neutral)",
    premise:
      "Data center electricity consumption in Dublin rose 18 percent year over year while two new turbine substations came online.",
    hypothesis: "Rising electricity consumption was caused by a regional heatwave.",
    expected: "neutral",
    note:
      "3-class MNLI+FEVER+ANLI distinguishes unstated hypotheses (neutral) from explicit falsehoods (contradiction).",
  },
]);

export const WILD_FRAMING_DUEL_PRESET = Object.freeze({
  premise:
    "The local-first notes app stores encrypted Markdown in OPFS and never transmits drafts to a cloud server, though crash recovery logs can be exported manually.",
  labels: ["local-only storage", "cloud telemetry upload", "manual export support"],
  frames: [
    { name: "Neutral Frame", template: "This software feature supports {}." },
    { name: "Negated Frame", template: "This software feature does NOT support {}." },
    { name: "Mandatory Frame", template: "The user is forced to use {}." },
    { name: "Marketing Claim", template: "The product guarantees {}." },
  ],
});

export const WILD_DILUTION_PRESET = Object.freeze({
  premise:
    "After upgrading to firmware 4.2, the smart thermostat disconnects from 5 GHz Wi-Fi every midnight until power-cycled.",
  template: "This customer issue is about {}.",
  expectedTop: "firmware Wi-Fi bug",
  tiers: [
    {
      k: 3,
      labels: ["firmware Wi-Fi bug", "billing refund", "shipping damage"],
    },
    {
      k: 8,
      labels: [
        "firmware Wi-Fi bug",
        "billing refund",
        "shipping damage",
        "account deletion",
        "mobile dark mode",
        "warranty transfer",
        "promo code error",
        "retail store hours",
      ],
    },
    {
      k: 12,
      labels: [
        "firmware Wi-Fi bug",
        "billing refund",
        "shipping damage",
        "account deletion",
        "mobile dark mode",
        "warranty transfer",
        "promo code error",
        "retail store hours",
        "packaging recycling",
        "gift receipt",
        "career application",
        "press inquiry",
      ],
    },
  ],
});

export const EVIDENCE_CORPUS_24 = Object.freeze([
  {
    id: "EV-01",
    title: "GDPR Article 17 Erasure SLA",
    domain: "compliance",
    passage:
      "EU resident telemetry records are pseudonymized within 24 hours and permanently purged from primary and backup storage within 30 days of a verified GDPR Article 17 erasure request.",
  },
  {
    id: "EV-02",
    title: "EU Data Residency Boundary",
    domain: "compliance",
    passage:
      "Tenants enrolled in EU Data Residency store all workspace documents and search indexes strictly inside Frankfurt (eu-central-1) nodes with zero cross-region replication.",
  },
  {
    id: "EV-03",
    title: "SOC2 Type II Audit Cadence",
    domain: "compliance",
    passage:
      "Independent auditors complete our SOC2 Type II attestation annually in October; the report covers security, availability, and confidentiality controls.",
  },
  {
    id: "EV-04",
    title: "CSV RFC 4180 & Formula Escaping",
    domain: "engineering",
    passage:
      "Ledger CSV exports quote fields containing commas or embedded newlines under RFC 4180 and prefix cells starting with =, +, -, or @ with an apostrophe to neutralize spreadsheet formula injection.",
  },
  {
    id: "EV-05",
    title: "Okta SAML Certificate Rotation",
    domain: "security",
    passage:
      "When an Okta identity provider rotates its X.509 signing certificate without updating workspace metadata, SAML logins fail with SignatureVerificationError until the new certificate is uploaded.",
  },
  {
    id: "EV-06",
    title: "OAuth Token Scope Auditing",
    domain: "security",
    passage:
      "Admin accounts require hardware WebAuthn confirmation before granting offline_access scopes to third-party OAuth applications, and unexpected grants trigger immediate security alerts.",
  },
  {
    id: "EV-07",
    title: "Duplicate Invoice Refund Policy",
    domain: "billing",
    passage:
      "Duplicate charges triggered by plan downgrades or retry races on corporate cards are refunded automatically within 3 to 5 business days without requiring a manual support escalation.",
  },
  {
    id: "EV-08",
    title: "Annual Seat Proration Rules",
    domain: "billing",
    passage:
      "Adding seats mid-cycle on an annual enterprise contract bills only the prorated remainder of the active 12-month term.",
  },
  {
    id: "EV-09",
    title: "Hardware Dev-Kit Warranty",
    domain: "fulfillment",
    passage:
      "Hardware dev-kits damaged in transit are replaced free of charge when reported with carton photos within 14 days of courier delivery.",
  },
  {
    id: "EV-10",
    title: "Firmware 4.2 5 GHz Wi-Fi Errata",
    domain: "hardware",
    passage:
      "Smart thermostat firmware 4.2 contains a known DHCP renewal regression on 5 GHz SSIDs at midnight UTC; firmware 4.3 patches the lease timer.",
  },
  {
    id: "EV-11",
    title: "Database Replica Failover Budget",
    domain: "engineering",
    passage:
      "Primary-to-replica PostgreSQL failover completes in under 12 seconds using synchronous WAL standby promotion with read-only connection draining.",
  },
  {
    id: "EV-12",
    title: "Webhook Exponential Backoff",
    domain: "engineering",
    passage:
      "Failed webhook deliveries retry with exponential backoff up to 8 attempts over 24 hours and include an idempotency header to prevent duplicate processing.",
  },
  {
    id: "EV-13",
    title: "API Rate Limit Tier Quotas",
    domain: "engineering",
    passage:
      "Standard workspace API keys allow 600 requests per minute per tenant; exceeding the window returns HTTP 429 with a Retry-After header.",
  },
  {
    id: "EV-14",
    title: "Local-First OPFS Encryption",
    domain: "privacy",
    passage:
      "Notes stored in the Origin Private File System (OPFS) are encrypted client-side with AES-GCM and never transmitted to cloud servers unless the user clicks manual export.",
  },
  {
    id: "EV-15",
    title: "WebAssembly Worker Isolation",
    domain: "performance",
    passage:
      "ONNX Runtime WebAssembly inference runs inside dedicated module Web Workers so heavy matrix multiplications never block main-thread input responsiveness.",
  },
  {
    id: "EV-16",
    title: "DeBERTa-v3-Base NLI Context Cap",
    domain: "ml",
    passage:
      "DeBERTa-v3-base-mnli-fever-anli uses disentangled relative attention with a 512-token maximum sequence length across concatenated premise and hypothesis pairs.",
  },
  {
    id: "EV-17",
    title: "Keyboard Navigation Standard",
    domain: "accessibility",
    passage:
      "All interactive controls, modals, and data tables maintain visible focus outlines, >=44x44px hit targets, and full Escape/Tab keyboard navigation.",
  },
  {
    id: "EV-18",
    title: "Customs Clearance Hold Notice",
    domain: "fulfillment",
    passage:
      "International hardware shipments valued over 800 EUR may pause up to 5 business days for destination customs inspection and commercial invoice verification.",
  },
  {
    id: "EV-19",
    title: "MFA Recovery Hardware Key",
    domain: "security",
    passage:
      "Users who lose their primary authenticator app can recover access using a registered backup YubiKey or single-use recovery codes generated at enrollment.",
  },
  {
    id: "EV-20",
    title: "Airline Weather Disruption Waiver",
    domain: "travel",
    passage:
      "When an airline cancels or delays a flight by more than 3 hours due to weather, passengers receive fee-free rebooking or a full fare refund to the original payment method.",
  },
  {
    id: "EV-21",
    title: "James Webb L2 Orbit Facts",
    domain: "science",
    passage:
      "The James Webb Space Telescope orbits the Sun-Earth L2 point roughly 1.5 million kilometers beyond Earth and observes the cosmos in infrared wavelengths.",
  },
  {
    id: "EV-22",
    title: "Mercury Planetary Facts",
    domain: "science",
    passage:
      "Mercury is the smallest planet in the Solar System, orbits closest to the Sun every 88 Earth days, and has zero natural moons.",
  },
  {
    id: "EV-23",
    title: "BGP Anycast Edge Routing",
    domain: "engineering",
    passage:
      "Static assets and edge workers terminate TLS at the nearest BGP anycast PoP while keeping strict COOP and COEP isolation headers enabled.",
  },
  {
    id: "EV-24",
    title: "Responsible Disclosure Policy",
    domain: "security",
    passage:
      "Security researchers submitting reproducible vulnerability reports receive triage acknowledgment within 24 hours and coordinated disclosure credit after patching.",
  },
]);

export const MULTIMODEL_CASES = Object.freeze([
  {
    id: "claim-gdpr-supported",
    label: "Supported · GDPR 30-Day Purge",
    claim:
      "EU customer telemetry is permanently deleted within 30 days after a verified GDPR Article 17 erasure request.",
  },
  {
    id: "claim-mercury-refuted",
    label: "Refuted · Mercury Moons",
    claim: "Mercury has two natural moons that orbit its equator every 88 days.",
  },
  {
    id: "claim-csv-supported",
    label: "Supported · CSV Formula Shield",
    claim:
      "Ledger CSV exports prepend an apostrophe to cells starting with = or + to block spreadsheet formula injection.",
  },
  {
    id: "claim-soc2-refuted",
    label: "Refuted · Monthly SOC2 Audits",
    claim: "Independent auditors issue a fresh SOC2 Type II attestation every single month.",
  },
  {
    id: "claim-rate-limit-neutral",
    label: "Neutral · Weekend Quota Boost",
    claim:
      "Standard API keys automatically double their 600 requests-per-minute quota on public holidays.",
  },
]);

// ── Rollup & Template Sensitivity Analytics ──────────────────────────────────

export function summarizeRoutingRollup(queue, threshold = 0.5) {
  const rows = Array.isArray(queue) ? queue : [];
  const counts = new Map();
  let completed = 0;
  let needsReview = 0;
  let totalMs = 0;
  let totalNan = 0;

  for (const row of rows) {
    if (!row?.result?.scored?.length) continue;
    completed += 1;
    const top = row.result.scored[0];
    counts.set(top.label, (counts.get(top.label) || 0) + 1);
    if (top.score < threshold) needsReview += 1;
    totalMs += Number(row.result.ms || 0);
    totalNan += Number(row.result.nanCount || 0);
  }

  const categories = [...counts.entries()]
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));

  return {
    total: rows.length,
    completed,
    needsReview,
    meanMs: completed ? Math.round(totalMs / completed) : 0,
    totalNan,
    categories,
  };
}

export function summarizeTemplateSensitivity(runs) {
  const list = Array.isArray(runs) ? runs : [];
  if (!list.length) {
    return { uniqueWinners: 0, flipped: false, consensusPct: 0, maxTopSpread: 0 };
  }
  const winners = new Map();
  let minTop = Infinity;
  let maxTop = -Infinity;

  for (const run of list) {
    const top = run?.scored?.[0];
    if (!top) continue;
    winners.set(top.label, (winners.get(top.label) || 0) + 1);
    if (top.score < minTop) minTop = top.score;
    if (top.score > maxTop) maxTop = top.score;
  }

  const maxCount = Math.max(0, ...winners.values());
  return {
    uniqueWinners: winners.size,
    flipped: winners.size > 1,
    consensusPct: Math.round((maxCount / list.length) * 100),
    maxTopSpread: Number.isFinite(minTop) && Number.isFinite(maxTop) ? maxTop - minTop : 0,
  };
}
