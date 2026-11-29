// Pure, browser-free math, sigmoid/softmax calibration, IR metrics (MRR@5, nDCG@5),
// Spearman rank shift analysis, RFC 4180 ragged-safe CSV parsing, OWASP formula-safe
// CSV/JSON export, and grounded presets for jinaai/jina-reranker-v1-turbo-en.
//
// Grounding (HF config.json + tokenizer_config.json + live Chrome WASM verification):
// - Model:        jinaai/jina-reranker-v1-turbo-en (Apache-2.0)
// - ONNX file:    onnx/model_quantized.onnx (38,295,104 bytes = 38.30 MB, q8 WASM)
// - Task:         text-ranking (AutoModelForSequenceClassification, num_labels = 1)
// - Topology:     JinaBERT (6 layers, 12 heads, hidden 384, GEGLU 1536, ALiBi, 61,056 vocab, 37.8M params)
// - Context:      8,192 trained via ALiBi (tokenizer_config defaults to 512; worker raises model_max_length to 8192)
// - Measured:     128..4,096 tokens execute cleanly in Chrome CPU WASM q8 with 0 NaN (62 ms @ 128t -> 6,728 ms @ 4,096t)

export const UPSTREAM_MODEL = "jinaai/jina-reranker-v1-turbo-en";
export const ONNX_REPO = "jinaai/jina-reranker-v1-turbo-en";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "text-ranking";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE =
  "JinaBertForSequenceClassification (6 layers, 12 heads, hidden 384, GEGLU 1536, ALiBi)";
export const PARAM_COUNT_M = 37.8;
export const NUM_LAYERS = 6;
export const NUM_HEADS = 12;
export const HIDDEN_SIZE = 384;
export const INTERMEDIATE_SIZE = 1536;
export const VOCAB_SIZE = 61056;
export const MAX_CONTEXT_TOKENS = 8192;
export const WASM_MEASURED_CEILING = 4096;
export const BERT_BASELINE_TOKENS = 512;
export const WASM_DTYPE = "q8";
export const WASM_BYTES = 38_295_104;
export const WASM_SIZE_MB = 38.30;

// Multi-model Stage 1 retriever partner: Jina Embeddings v2 Small EN (32.77 MB q8 WASM).
export const STAGE1_MODEL = "Xenova/jina-embeddings-v2-small-en";
export const STAGE1_UPSTREAM = "jinaai/jina-embeddings-v2-small-en";
export const STAGE1_DTYPE = "q8";
export const STAGE1_SIZE_MB = 32.77;
export const COMBINED_PIPELINE_MB = 71.1;

// Live headless Chrome CPU WASM q8 measurements collected during build verification.
export const MEASURED_PAIR_MS = 35;
export const MEASURED_SCALING_MS = {
  128: 62,
  256: 125,
  512: 278,
  1024: 735,
  2048: 2087,
  4096: 6728,
};

/** Count non-finite values (NaN / +/-Infinity) in a numeric sequence. */
export function countNonFinite(values) {
  let bad = 0;
  if (!values) return 0;
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) bad += 1;
  }
  return bad;
}

/** Numerically stable logistic sigmoid converting an unbounded relevance logit to (0, 1). */
export function sigmoid(x) {
  const z = Number(x);
  if (!Number.isFinite(z)) return 0;
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

/** Numerically stable softmax shares across candidate logits (sum to 1 when non-empty). */
export function softmaxShares(logits) {
  const arr = Array.isArray(logits) ? logits : [];
  if (arr.length === 0) return [];
  const finite = arr.map((v) => (Number.isFinite(Number(v)) ? Number(v) : -50));
  const maxLogit = Math.max(...finite);
  const exps = finite.map((v) => Math.exp(Math.max(-60, Math.min(60, v - maxLogit))));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

const STOP_WORDS = new Set(
  (
    "the a an of to in on and or is are was were be been being for with as at by from this that " +
    "it its into their his her our your how what when where why who which do does did can could " +
    "should would will may might if then than so such"
  ).split(" "),
);

function contentTokens(text) {
  return new Set(
    String(text ?? "")
      .toLowerCase()
      .replace(/[^a-z0-9\s-]/g, " ")
      .split(/\s+/)
      .filter((w) => w.length > 1 && !STOP_WORDS.has(w)),
  );
}

/** Naive query-term recall baseline (contrast only, never used for neural ranking). */
export function lexicalOverlap(query, passage) {
  const q = contentTokens(query);
  if (q.size === 0) return 0;
  const p = contentTokens(passage);
  let hits = 0;
  for (const w of q) {
    if (p.has(w)) hits += 1;
  }
  return hits / q.size;
}

/**
 * Rank passages by descending raw cross-encoder logit, computing calibrated sigmoid probabilities,
 * softmax shares, rank margin vs the next candidate, lexical contrast, and NaN count.
 */
export function rankScoredPassages(query, items, rawLogits, pairTokens = []) {
  const list = Array.isArray(items) ? items : [];
  const logits = Array.isArray(rawLogits) ? rawLogits : [];
  const nanCount = countNonFinite(logits);
  const safeLogits = list.map((
    _,
    i,
  ) => (Number.isFinite(Number(logits[i])) ? Number(logits[i]) : 0));
  const shares = softmaxShares(safeLogits);

  const rows = list.map((item, idx) => {
    const obj = typeof item === "string"
      ? { id: `P-${idx + 1}`, title: `Passage ${idx + 1}`, text: item, relevant: false }
      : {
        id: String(item.id || `P-${idx + 1}`),
        title: String(item.title || `Passage ${idx + 1}`),
        text: String(item.text ?? ""),
        relevant: Boolean(item.relevant),
      };
    const logit = safeLogits[idx];
    return {
      idx,
      originalRank: idx + 1,
      id: obj.id,
      title: obj.title,
      passage: obj.text,
      relevant: obj.relevant,
      logit,
      prob: sigmoid(logit),
      softmaxShare: shares[idx] ?? 0,
      lexical: lexicalOverlap(query, obj.text),
      tokens: Number(pairTokens[idx]) || 0,
    };
  });

  rows.sort((a, b) => (b.logit - a.logit) || (a.idx - b.idx));
  const ranked = rows.map((row, pos) => {
    const next = rows[pos + 1];
    return {
      ...row,
      rank: pos + 1,
      rankDelta: row.originalRank - (pos + 1),
      marginVsNext: next ? row.logit - next.logit : null,
    };
  });

  const top1MarginVs2 = ranked.length >= 2 ? ranked[0].logit - ranked[1].logit : 0;
  return { ranked, top1MarginVs2, nanCount };
}

/**
 * Compute standard IR metrics (MRR@K, nDCG@K, Top-1 hit, Recall@K) from ranked results
 * carrying `relevant: true|false` (or matched against `relevantIds`).
 */
export function computeRetrievalMetrics(ranked, relevantIds = null, k = 5) {
  const list = Array.isArray(ranked) ? ranked : [];
  const topK = list.slice(0, Math.max(1, k));
  const relSet = relevantIds instanceof Set
    ? relevantIds
    : Array.isArray(relevantIds)
    ? new Set(relevantIds)
    : null;
  const isRel = (item) => (relSet ? relSet.has(item.id) : Boolean(item?.relevant));

  const totalRelevant = list.filter(isRel).length;
  let firstRelRank = 0;
  for (let i = 0; i < topK.length; i++) {
    if (isRel(topK[i])) {
      firstRelRank = i + 1;
      break;
    }
  }
  const mrr = firstRelRank > 0 ? 1 / firstRelRank : 0;
  const top1Hit = list.length > 0 && isRel(list[0]);

  let dcg = 0;
  let hitsInK = 0;
  for (let i = 0; i < topK.length; i++) {
    if (isRel(topK[i])) {
      hitsInK += 1;
      dcg += 1 / Math.log2(i + 2);
    }
  }
  const idealHits = Math.min(k, totalRelevant);
  let idcg = 0;
  for (let i = 0; i < idealHits; i++) {
    idcg += 1 / Math.log2(i + 2);
  }
  const ndcg = idcg > 0 ? dcg / idcg : 0;
  const recallAtK = totalRelevant > 0 ? hitsInK / totalRelevant : 0;

  return {
    mrr,
    ndcg,
    top1Hit,
    firstRelevantRank: firstRelRank,
    recallAtK,
    totalRelevant,
    hitsInK,
  };
}

/**
 * Compute Stage 1 (bi-encoder) vs Stage 2 (cross-encoder) rank shifts and Spearman rho.
 */
export function computeSpearmanAndShifts(stage1Shortlist, stage2Results) {
  const s1 = Array.isArray(stage1Shortlist) ? stage1Shortlist : [];
  const s2 = Array.isArray(stage2Results) ? stage2Results : [];
  const n = s1.length;
  if (n === 0 || s2.length === 0) {
    return { rows: [], spearman: 0, top1Changed: false, maxPromotion: 0, maxDemotion: 0 };
  }

  const s2Sorted = [...s2].sort((a, b) => (b.logit - a.logit) || (a.idx - b.idx));
  const rows = s2Sorted.map((res, s2Idx) => {
    const s1Entry = s1[res.idx];
    const stage1Rank = s1Entry?.rank ?? res.idx + 1;
    const stage2Rank = s2Idx + 1;
    const rankDelta = stage1Rank - stage2Rank;
    return {
      id: s1Entry?.item?.id ?? `D-${res.idx + 1}`,
      title: s1Entry?.item?.title ?? `Candidate ${res.idx + 1}`,
      relevant: Boolean(s1Entry?.item?.relevant),
      stage1Rank,
      stage1Score: s1Entry?.score ?? 0,
      stage2Rank,
      stage2Logit: res.logit,
      stage2Prob: res.prob,
      tokens: res.tokens ?? 0,
      rankDelta,
    };
  });

  let sumD2 = 0;
  let maxPromotion = 0;
  let maxDemotion = 0;
  for (const r of rows) {
    const d = r.stage1Rank - r.stage2Rank;
    sumD2 += d * d;
    if (d > maxPromotion) maxPromotion = d;
    if (-d > maxDemotion) maxDemotion = -d;
  }
  const spearman = n > 1 ? 1 - (6 * sumD2) / (n * (n * n - 1)) : 1;
  const top1Changed = rows[0]?.stage1Rank !== 1;
  return { rows, spearman, top1Changed, maxPromotion, maxDemotion };
}

/** Insert a needle paragraph into a filler sentence list at fractional depth (0..1). */
export function buildNeedleContext(fillerSentences, needleSentence, positionFrac = 0.75) {
  const filler = (fillerSentences || []).map((s) => String(s).trim()).filter(Boolean);
  const cleanNeedle = String(needleSentence ?? "").trim();
  const frac = Math.max(0, Math.min(1, Number(positionFrac)));
  const insertAt = Math.max(0, Math.min(filler.length, Math.round(frac * filler.length)));
  const parts = [...filler.slice(0, insertAt), cleanNeedle, ...filler.slice(insertAt)].filter(
    Boolean,
  );
  const before = filler.slice(0, insertAt).join(" ");
  return {
    text: parts.join(" "),
    insertAt,
    charOffset: before ? before.length + 1 : 0,
    positionFrac: frac,
  };
}

/**
 * Ragged-safe RFC 4180 CSV parser.
 * Handles quoted commas, escaped quotes (""), embedded CR/LF inside quotes, and ragged row lengths.
 */
export function parseRfc4180Csv(rawText) {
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

/**
 * Parse uploaded .csv (RFC 4180 ragged-safe), .json, .md, or .txt into normalized
 * `{ id, title, text, relevant }` candidate passages. Throws an explicit error on empty input.
 */
export function parseUploadedPassages(rawText, filename = "upload.txt") {
  const name = String(filename || "upload.txt");
  const lower = name.toLowerCase();
  const baseName = name.replace(/\.[^.]+$/, "") || "upload";

  if (lower.endsWith(".json")) {
    const parsed = JSON.parse(rawText);
    const arr = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.passages)
      ? parsed.passages
      : Array.isArray(parsed?.documents)
      ? parsed.documents
      : Array.isArray(parsed?.items)
      ? parsed.items
      : null;
    if (!arr) {
      throw new Error(
        "JSON must be an array of strings/objects or contain a passages/documents/items array.",
      );
    }
    const query = typeof parsed?.query === "string" ? parsed.query.trim() : "";
    const items = [];
    arr.forEach((entry, idx) => {
      if (typeof entry === "string") {
        const clean = entry.trim();
        if (clean) {
          items.push({
            id: `JSON-${idx + 1}`,
            title: `${baseName} #${idx + 1}`,
            text: clean,
            relevant: false,
          });
        }
      } else if (entry && typeof entry === "object") {
        const body = String(
          entry.text ?? entry.passage ?? entry.body ?? entry.content ?? entry.document ?? "",
        ).trim();
        if (body) {
          items.push({
            id: String(entry.id || `JSON-${idx + 1}`),
            title: String(entry.title || entry.name || `${baseName} #${idx + 1}`),
            text: body,
            relevant: Boolean(entry.relevant),
          });
        }
      }
    });
    if (!items.length) throw new Error(`No non-empty passages found in ${name}.`);
    return { query, items };
  }

  if (lower.endsWith(".csv")) {
    const rows = parseRfc4180Csv(rawText);
    if (rows.length === 0) throw new Error(`CSV file ${name} has no rows.`);
    const first = rows[0].map((c) => c.trim().toLowerCase());
    const textColNames = new Set([
      "text",
      "passage",
      "body",
      "content",
      "document",
      "clause",
      "description",
    ]);
    const titleColNames = new Set(["title", "name", "heading", "subject", "label"]);
    const idColNames = new Set(["id", "key", "doc_id"]);
    const relColNames = new Set(["relevant", "is_relevant", "label_relevant", "gold"]);
    const queryColNames = new Set(["query", "question"]);

    const hasHeader = first.some((h) =>
      textColNames.has(h) || titleColNames.has(h) || idColNames.has(h) || queryColNames.has(h)
    );
    const dataRows = hasHeader ? rows.slice(1) : rows;
    if (dataRows.length === 0) {
      throw new Error(`CSV file ${name} has a header row but zero data rows.`);
    }

    const textIdx = hasHeader ? first.findIndex((h) => textColNames.has(h)) : -1;
    const titleIdx = hasHeader ? first.findIndex((h) => titleColNames.has(h)) : -1;
    const idIdx = hasHeader ? first.findIndex((h) => idColNames.has(h)) : -1;
    const relIdx = hasHeader ? first.findIndex((h) => relColNames.has(h)) : -1;
    const queryIdx = hasHeader ? first.findIndex((h) => queryColNames.has(h)) : -1;

    let detectedQuery = "";
    const items = [];
    dataRows.forEach((cols, rIdx) => {
      const safeGet = (idx) => (idx >= 0 && idx < cols.length ? cols[idx].trim() : "");
      if (!detectedQuery && queryIdx >= 0) detectedQuery = safeGet(queryIdx);
      let text = textIdx >= 0 ? safeGet(textIdx) : "";
      if (!text) {
        const fallbackCols = cols
          .map((c, cIdx) =>
            cIdx === idIdx || cIdx === titleIdx || cIdx === relIdx || cIdx === queryIdx
              ? ""
              : c.trim()
          )
          .filter(Boolean);
        text = fallbackCols.join(" — ") || (titleIdx >= 0 ? safeGet(titleIdx) : "") || safeGet(0);
      }
      if (!text) return;
      const relRaw = relIdx >= 0 ? safeGet(relIdx).toLowerCase() : "";
      const relevant = relRaw === "1" || relRaw === "true" || relRaw === "yes";
      items.push({
        id: (idIdx >= 0 ? safeGet(idIdx) : "") || `CSV-${rIdx + 1}`,
        title: (titleIdx >= 0 ? safeGet(titleIdx) : "") || `${baseName} row ${rIdx + 1}`,
        text,
        relevant,
      });
    });
    if (!items.length) throw new Error(`No non-empty text cells found in ${name}.`);
    return { query: detectedQuery, items };
  }

  if (lower.endsWith(".md") || lower.endsWith(".markdown")) {
    const sections = String(rawText ?? "").replace(/\r\n/g, "\n").split(/(?=^#{1,3}\s+)/m);
    const items = [];
    let counter = 1;
    for (const sec of sections) {
      const trimmed = sec.trim();
      if (!trimmed) continue;
      const headingMatch = trimmed.match(/^#{1,3}\s+(.+)$/m);
      const heading = headingMatch ? headingMatch[1].trim() : `${baseName} §${counter}`;
      const body = headingMatch ? trimmed.slice(headingMatch[0].length).trim() : trimmed;
      items.push({ id: `MD-${counter}`, title: heading, text: body || heading, relevant: false });
      counter += 1;
    }
    if (!items.length) throw new Error(`No non-empty sections found in ${name}.`);
    return { query: "", items };
  }

  const text = String(rawText ?? "").replace(/\r\n/g, "\n").trim();
  if (!text) throw new Error(`File ${name} is empty.`);
  const blocks = text.split(/\n{2,}(?=\S)/).map((b) => b.trim()).filter(Boolean);
  const parts = blocks.length > 1 ? blocks : text.split(/\n+/).map((b) => b.trim()).filter(Boolean);
  if (!parts.length) throw new Error(`File ${name} has no passages.`);
  return {
    query: "",
    items: parts.map((block, idx) => ({
      id: `TXT-${idx + 1}`,
      title: `${baseName} §${idx + 1}`,
      text: block,
      relevant: false,
    })),
  };
}

/**
 * Parse uploaded multi-query RAG evaluation corpus (.json, .csv, .md, or .txt) into
 * `{ id, label, query, passages: [{ id, title, text, relevant }] }` evaluation cases.
 */
export function parseUploadedEvalCorpus(rawText, filename = "eval.json") {
  const name = String(filename || "eval.json");
  const lower = name.toLowerCase();

  if (lower.endsWith(".json")) {
    const parsed = JSON.parse(rawText);
    const rawCases = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.cases)
      ? parsed.cases
      : Array.isArray(parsed?.queries)
      ? parsed.queries
      : null;
    if (!rawCases) {
      // Fallback: single-query passages object -> wrap as 1 eval case
      const single = parseUploadedPassages(rawText, name);
      if (!single.query) {
        throw new Error(
          "Eval JSON must provide an array of { query, passages } cases (or { query, passages }).",
        );
      }
      return [{
        id: "Q-1",
        label: single.query.slice(0, 48),
        query: single.query,
        passages: single.items,
      }];
    }
    const cases = [];
    rawCases.forEach((c, idx) => {
      if (!c || typeof c !== "object") return;
      const query = String(c.query ?? c.question ?? "").trim();
      const rawPassages = Array.isArray(c.passages)
        ? c.passages
        : Array.isArray(c.documents)
        ? c.documents
        : [];
      const passages = rawPassages.map((p, pIdx) => {
        if (typeof p === "string") {
          return {
            id: `Q${idx + 1}-P${pIdx + 1}`,
            title: `Passage ${pIdx + 1}`,
            text: p.trim(),
            relevant: false,
          };
        }
        return {
          id: String(p?.id || `Q${idx + 1}-P${pIdx + 1}`),
          title: String(p?.title || `Passage ${pIdx + 1}`),
          text: String(p?.text ?? p?.passage ?? p?.body ?? "").trim(),
          relevant: Boolean(p?.relevant),
        };
      }).filter((p) => p.text);
      if (query && passages.length > 0) {
        cases.push({
          id: String(c.id || `Q-${idx + 1}`),
          label: String(c.label || query.slice(0, 48)),
          query,
          passages,
        });
      }
    });
    if (!cases.length) {
      throw new Error(`No valid { query, passages } evaluation cases found in ${name}.`);
    }
    return cases;
  }

  if (lower.endsWith(".csv")) {
    const rows = parseRfc4180Csv(rawText);
    if (rows.length < 2) {
      throw new Error(`Eval CSV ${name} must include a header row and data rows.`);
    }
    const header = rows[0].map((c) => c.trim().toLowerCase());
    const qIdx = header.findIndex((h) => h === "query" || h === "question");
    const tIdx = header.findIndex((h) => ["text", "passage", "body", "document"].includes(h));
    const titleIdx = header.findIndex((h) => ["title", "doc_title", "name"].includes(h));
    const idIdx = header.findIndex((h) => ["doc_id", "id"].includes(h));
    const relIdx = header.findIndex((h) => ["relevant", "is_relevant", "gold"].includes(h));
    if (qIdx < 0 || tIdx < 0) {
      throw new Error(`Eval CSV ${name} requires "query" and "text" (or "passage") columns.`);
    }
    const grouped = new Map();
    rows.slice(1).forEach((cols, rIdx) => {
      const safe = (idx) => (idx >= 0 && idx < cols.length ? cols[idx].trim() : "");
      const query = safe(qIdx);
      const text = safe(tIdx) || safe(titleIdx);
      if (!query || !text) return;
      if (!grouped.has(query)) grouped.set(query, []);
      const relRaw = safe(relIdx).toLowerCase();
      grouped.get(query).push({
        id: safe(idIdx) || `DOC-${rIdx + 1}`,
        title: safe(titleIdx) || `Passage ${grouped.get(query).length + 1}`,
        text,
        relevant: relRaw === "1" || relRaw === "true" || relRaw === "yes",
      });
    });
    const cases = [];
    let qNum = 1;
    for (const [query, passages] of grouped.entries()) {
      cases.push({ id: `Q-${qNum}`, label: query.slice(0, 48), query, passages });
      qNum += 1;
    }
    if (!cases.length) throw new Error(`No non-empty query/passage pairs found in ${name}.`);
    return cases;
  }

  // Markdown / TXT: blocks starting with "Q:" / "## Query:" or first line as query, remaining paragraphs as passages
  const parsed = parseUploadedPassages(rawText, name);
  if (parsed.items.length < 2) {
    throw new Error(`Provide at least a query line and one passage in ${name}.`);
  }
  const [first, ...rest] = parsed.items;
  return [{
    id: "Q-1",
    label: first.text.slice(0, 48),
    query: first.text.replace(/^(?:query|q)\s*:\s*/i, ""),
    passages: rest,
  }];
}

/**
 * OWASP formula-safe RFC 4180 CSV cell escaping.
 * Neutralizes leading formula characters (=, +, -, @, tab, CR) even after leading whitespace.
 */
export function escapeCsvCell(value) {
  let str = value == null ? "" : String(value);
  if (/^[ \t\r\n]*[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Format row objects into formula-safe RFC 4180 CSV with explicit headers even on 0 rows. */
export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = cols.map((c) => escapeCsvCell(c)).join(",");
  const lines = [header];
  for (const row of rows || []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c])).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

/** Format structured JSON export payload with upstreamModel provenance (STAGE_PATTERNS safe). */
export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      onnxFile: ONNX_FILE,
      license: LICENSE_SPDX,
      task: TASK,
      architecture: ARCHITECTURE,
      dtype: WASM_DTYPE,
      sizeMB: WASM_SIZE_MB,
      maxContextTokens: MAX_CONTEXT_TOKENS,
      ...payload,
    },
    null,
    2,
  );
}

// ── Curated Grounded Presets ─────────────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "arch-adrs",
    label: "Software Architecture ADRs",
    query: "How do we prevent split-brain writes when a primary region loses Raft quorum?",
    passages: [
      {
        id: "ADR-04",
        title: "ADR-04 · Edge CDN Cache Invalidation",
        relevant: false,
        text:
          "Surrogate-key headers purge edge POP cache entries within 150 ms after product catalog price updates without dropping stale-while-revalidate fallbacks.",
      },
      {
        id: "ADR-19",
        title: "ADR-19 · Fencing Tokens & Lease Epochs",
        relevant: true,
        text:
          "When a primary database loses quorum during a network partition, storage nodes reject stale writes by enforcing monotonically increasing fencing tokens issued by the consensus lease coordinator.",
      },
      {
        id: "ADR-11",
        title: "ADR-11 · Read Replica Sticky LSN Routing",
        relevant: false,
        text:
          "Client session cookies carry the last committed log sequence number (LSN) so read-your-writes dashboard queries hit caught-up regional replicas.",
      },
      {
        id: "ADR-22",
        title: "ADR-22 · Partition Read-Only Fencing",
        relevant: true,
        text:
          "Isolated minority nodes automatically transition into read-only fenced mode after missing two heartbeat elections while the majority partition elects a new term leader.",
      },
      {
        id: "ADR-08",
        title: "ADR-08 · Salted Tenant Partition Keys",
        relevant: false,
        text:
          "Append a deterministic 4-bit hash salt to hot tenant keys to distribute write IOPS evenly across storage shards.",
      },
      {
        id: "ADR-27",
        title: "ADR-27 · OPFS Worker SQLite WAL",
        relevant: false,
        text:
          "Browser workers open Origin Private File System sync access handles to persist local SQLite write-ahead logs with zero main-thread jank.",
      },
    ],
  },
  {
    id: "clinical",
    label: "Clinical Guidelines",
    query:
      "What is the first-line antihypertensive choice for a pregnant patient with chronic hypertension?",
    passages: [
      {
        id: "CLN-01",
        title: "ACE Inhibitors Contraindication",
        relevant: false,
        text:
          "ACE inhibitors and angiotensin receptor blockers (ARBs) are strictly contraindicated throughout pregnancy due to fetal renal dysplasia and oligohydramnios risk.",
      },
      {
        id: "CLN-02",
        title: "Pregnancy First-Line Therapy",
        relevant: true,
        text:
          "Labetalol (combined alpha/beta-blocker) or extended-release nifedipine are recommended first-line oral agents for managing chronic hypertension during pregnancy, with methyldopa as an established alternative.",
      },
      {
        id: "CLN-03",
        title: "Thiazide Maintenance in Elderly",
        relevant: false,
        text:
          "Chlorthalidone lowers systolic blood pressure and stroke incidence in non-pregnant older adults with isolated systolic hypertension.",
      },
      {
        id: "CLN-04",
        title: "Hypertensive Emergency IV Protocol",
        relevant: false,
        text:
          "Acute severe hypertension (>=160/110 mmHg) requires monitored intravenous labetalol or hydralazine boluses to lower blood pressure gradually without compromising uteroplacental perfusion.",
      },
      {
        id: "CLN-05",
        title: "Home Cuff Calibration",
        relevant: false,
        text:
          "Validated upper-arm oscillometric monitors with properly sized cuffs improve ambulatory blood pressure tracking between prenatal visits.",
      },
    ],
  },
  {
    id: "legal",
    label: "Legal Contract Clauses",
    query:
      "Under what notice period can either party terminate this SaaS agreement for convenience?",
    passages: [
      {
        id: "LEG-01",
        title: "Section 4.2 · Data Processing Addendum",
        relevant: false,
        text:
          "Processor shall notify Controller without undue delay and within 48 hours after becoming aware of any confirmed personal data breach.",
      },
      {
        id: "LEG-02",
        title: "Section 9.1 · Confidentiality Survival",
        relevant: false,
        text:
          "Mutual confidentiality obligations regarding proprietary source code and pricing schedules survive expiration of the Order Form for five (5) years.",
      },
      {
        id: "LEG-03",
        title: "Section 11.3 · Termination for Convenience",
        relevant: true,
        text:
          "Either party may terminate this Master Subscription Agreement without cause upon sixty (60) days prior written notice before the end of the current annual billing term, with prepaid unused fees refunded pro rata.",
      },
      {
        id: "LEG-04",
        title: "Section 11.1 · Termination for Material Breach",
        relevant: false,
        text:
          "A non-breaching party may terminate for cause if a material breach remains uncured thirty (30) days after written notice specifying the default.",
      },
      {
        id: "LEG-05",
        title: "Section 12.4 · Limitation of Liability",
        relevant: false,
        text:
          "Except for indemnification obligations, aggregate liability under this Agreement is capped at fees paid during the preceding twelve months.",
      },
    ],
  },
  {
    id: "api-triage",
    label: "API Error Triage",
    query: "Why is my WebAssembly ONNX worker throwing Module.MountedFiles is not available?",
    passages: [
      {
        id: "ERR-01",
        title: "CORS Missing on CDN Fetch",
        relevant: false,
        text:
          "Cross-origin model requests fail with TypeError: Failed to fetch when the hosting bucket omits Access-Control-Allow-Origin headers.",
      },
      {
        id: "ERR-02",
        title: "External Tensor Sidecar Limitation",
        relevant: true,
        text:
          "ONNX Runtime Web's WASM execution provider throws 'Module.MountedFiles is not available' when a model splits weights into an external .onnx_data sidecar file that WASM cannot mount unless passed via externalData or exported as a single self-contained ONNX graph.",
      },
      {
        id: "ERR-03",
        title: "SharedArrayBuffer COOP/COEP",
        relevant: false,
        text:
          "Multi-threaded WASM SIMD pools require Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp headers.",
      },
      {
        id: "ERR-04",
        title: "WebGPU Adapter Null in Headless",
        relevant: false,
        text:
          "Always await navigator.gpu.requestAdapter() before selecting the WebGPU backend because navigator.gpu may exist without an active GPU adapter.",
      },
      {
        id: "ERR-05",
        title: "IndexedDB Quota Eviction",
        relevant: false,
        text:
          "Origin storage eviction under disk pressure removes partial model chunks; re-verify cached blob lengths before reporting a model ready.",
      },
    ],
  },
];

const LONG_FILLER_PARAGRAPHS = [
  "During quarterly infrastructure reviews, platform teams reconcile container base image digests, TLS certificate rotation timers, Prometheus scrape intervals, and cold-start metrics across regional staging clusters.",
  "Observability dashboards track p50, p95, and p99 tail latencies separately for read-only catalog queries, authentication handshakes, and background webhook delivery workers.",
  "Automated canary gates inspect error budgets over rolling 15-minute windows before promoting stateless edge workers to 100 percent production traffic.",
  "Archive retention jobs compact Parquet partitions overnight in object storage while keeping hot operational indexes isolated on NVMe-backed volumes.",
  "Security auditors verify hardware-backed SSH certificates, ephemeral CI runner tokens, and dependency provenance attestations on every release tag.",
  "Load-testing harnesses replay anonymized production request distributions to validate autoscaler cooldown windows and connection-pool saturation thresholds.",
  "Build caches pin deterministic compiler toolchains and verify SHA-256 content digests prior to publishing signed artifact manifests.",
  "Incident commanders rotate weekly on-call handoffs with updated escalation trees, pager silence schedules, and postmortem action-item tracking.",
  "Browser compatibility suites exercise light and dark color schemes, keyboard focus traversal, and narrow mobile viewport geometry without horizontal overflow.",
  "Capacity planners forecast seasonal traffic bursts and pre-warm regional edge caches ahead of scheduled developer conferences and product launches.",
  "Database migration playbooks require backward-compatible additive schema changes before backfilling nullable columns in throttled batches.",
  "Compliance checklists archive signed change-management tickets alongside automated regression test summaries for annual SOC 2 audits.",
];

const LONG_HEAD_ALPHA = [
  ...LONG_FILLER_PARAGRAPHS,
  ...LONG_FILLER_PARAGRAPHS.slice(0, 8),
];
const LONG_HEAD_BETA = [
  ...LONG_FILLER_PARAGRAPHS.slice(2),
  ...LONG_FILLER_PARAGRAPHS.slice(0, 10),
];
const LONG_WILD_NEEDLE = [
  ...LONG_FILLER_PARAGRAPHS,
  ...LONG_FILLER_PARAGRAPHS,
  ...LONG_FILLER_PARAGRAPHS.slice(0, 6),
];

export const BASICS_PRESETS = [
  {
    id: "alibi-runbook",
    label: "Tail Clause in >600-tok Runbook",
    query: "How do I safely force-failover the standby PostgreSQL primary without data loss?",
    targetTitle: "PostgreSQL Disaster Recovery Handbook (>600 tok)",
    targetHead: LONG_HEAD_ALPHA.join("\n\n"),
    targetTail:
      "Section 14 · Zero-Data-Loss Manual PostgreSQL Failover Procedure: Fence the unresponsive primary PostgreSQL host with STONITH, verify standby WAL replay LSN matches the synchronous replica quorum commit log, promote the standby PostgreSQL primary via pg_ctl promote with zero data loss, and update PgBouncer DNS endpoints.",
    distractorText: LONG_HEAD_ALPHA.join("\n\n") +
      "\n\nSection 14 · Physical Lobby Badge Audit: Visitor reception passes expire automatically at 18:00 local time and must be returned to security.",
  },
  {
    id: "alibi-rfc",
    label: "Tail Spec in >600-tok RFC",
    query:
      "How should the browser cache verify downloaded ONNX weight integrity before activation?",
    targetTitle: "Browser Model Loader Architecture RFC (>600 tok)",
    targetHead: LONG_HEAD_BETA.join("\n\n"),
    targetTail:
      "Appendix C · Cryptographic ONNX Weight Integrity Gate: Stream downloaded ONNX model chunks into IndexedDB, compute WebCrypto SHA-256 over the assembled weights before activation, compare against the immutable Git-LFS OID digest, and purge corrupted partials cleanly on mismatch.",
    distractorText: LONG_HEAD_BETA.join("\n\n") +
      "\n\nAppendix C · Visual Color Tokens: The web interface uses warm off-white surfaces with indigo accents and meets WCAG AA contrast in light and dark modes.",
  },
];

export const PRACTICAL_EVAL_PRESETS = [
  {
    id: "eng-runbooks",
    label: "Engineering Runbooks Eval (5 queries)",
    description:
      "5 production operations queries scored sequentially against a shared 7-passage runbook corpus to measure real MRR@5, nDCG@5, and Top-1 accuracy.",
    cases: [
      {
        id: "Q-1",
        label: "Split-brain Raft quorum fencing",
        query: "How do storage nodes stop stale writes when a primary region loses Raft quorum?",
        passages: [
          {
            id: "RB-1",
            title: "RB-1 · Epoch Fencing Tokens",
            relevant: true,
            text:
              "Storage nodes reject stale writes from isolated primaries by verifying monotonically increasing epoch fencing tokens issued by the consensus lease coordinator.",
          },
          {
            id: "RB-2",
            title: "RB-2 · Read Replica Sticky LSN",
            relevant: false,
            text:
              "Clients send their last committed LSN cookie so dashboard reads route to caught-up asynchronous replicas.",
          },
          {
            id: "RB-3",
            title: "RB-3 · Edge CDN Purging",
            relevant: false,
            text:
              "Surrogate cache keys invalidate regional CDN nodes in under 150 ms on catalog updates.",
          },
          {
            id: "RB-4",
            title: "RB-4 · Connection Pool Sizing",
            relevant: false,
            text:
              "PgBouncer transaction pooling multiplexes thousands of app sockets across 120 PostgreSQL connections.",
          },
          {
            id: "RB-5",
            title: "RB-5 · Minority Read-Only Fence",
            relevant: true,
            text:
              "Partitioned minority nodes enter read-only fencing mode after missing two heartbeat intervals until log catch-up finishes.",
          },
          {
            id: "RB-6",
            title: "RB-6 · Canary Rollback Gate",
            relevant: false,
            text:
              "Canary deployments halt automatically if 5xx error rates exceed 0.5 percent over ten minutes.",
          },
        ],
      },
      {
        id: "Q-2",
        label: "Zero-downtime secret rotation",
        query:
          "How do we rotate a leaked API signing secret without dropping active user sessions?",
        passages: [
          {
            id: "RB-1",
            title: "RB-1 · Dual-Key JWT Verification",
            relevant: true,
            text:
              "Publish a new signing key alongside the previous public key in JWKS, switch token issuers to the new kid, wait one full token TTL, then retire the leaked key.",
          },
          {
            id: "RB-2",
            title: "RB-2 · Rate Limiter Burst Window",
            relevant: false,
            text:
              "Token-bucket rate limiters allow 50 burst requests per minute per API client key.",
          },
          {
            id: "RB-3",
            title: "RB-3 · TLS Certificate Renewal",
            relevant: false,
            text: "ACME systemd timers renew edge TLS certificates 30 days prior to expiry.",
          },
          {
            id: "RB-4",
            title: "RB-4 · Epoch Fencing Tokens",
            relevant: false,
            text:
              "Storage nodes reject stale writes from isolated primaries by verifying monotonically increasing epoch fencing tokens.",
          },
          {
            id: "RB-5",
            title: "RB-5 · Audit Log Retention",
            relevant: false,
            text:
              "Immutable security audit events stream to write-once object buckets for seven years.",
          },
          {
            id: "RB-6",
            title: "RB-6 · Canary Rollback Gate",
            relevant: false,
            text:
              "Canary deployments halt automatically if 5xx error rates exceed 0.5 percent over ten minutes.",
          },
        ],
      },
      {
        id: "Q-3",
        label: "Browser WASM external data error",
        query: "Why does ONNX Runtime Web fail with Module.MountedFiles is not available?",
        passages: [
          {
            id: "RB-1",
            title: "RB-1 · SharedArrayBuffer Headers",
            relevant: false,
            text:
              "Enable COOP same-origin and COEP require-corp headers to unlock multi-threaded WASM pools.",
          },
          {
            id: "RB-2",
            title: "RB-2 · External .onnx_data Sidecar",
            relevant: true,
            text:
              "ORT-Web WASM throws Module.MountedFiles is not available when weights live in an unmounted .onnx_data external sidecar instead of a single self-contained ONNX file.",
          },
          {
            id: "RB-3",
            title: "RB-3 · WebGPU Adapter Probe",
            relevant: false,
            text:
              "Always await navigator.gpu.requestAdapter() before selecting WebGPU because headless browsers may expose navigator.gpu with a null adapter.",
          },
          {
            id: "RB-4",
            title: "RB-4 · IndexedDB Eviction Check",
            relevant: false,
            text: "Verify cached byte lengths before claiming a model is ready locally.",
          },
          {
            id: "RB-5",
            title: "RB-5 · Service Worker Cache Sharing",
            relevant: false,
            text:
              "Serve model blobs from transformers-cache via caches.match() without duplicating weights in app-shell storage.",
          },
          {
            id: "RB-6",
            title: "RB-6 · Worker FIFO Queue",
            relevant: false,
            text:
              "Serialize inference calls in a strict FIFO promise queue with monotonic disposeEpoch guards.",
          },
        ],
      },
      {
        id: "Q-4",
        label: "Double-caching eviction bug",
        query: "Why should a service worker never copy ONNX weights into its own cache?",
        passages: [
          {
            id: "RB-1",
            title: "RB-1 · External .onnx_data Sidecar",
            relevant: false,
            text:
              "ORT-Web WASM throws Module.MountedFiles is not available when weights live in an unmounted .onnx_data sidecar.",
          },
          {
            id: "RB-2",
            title: "RB-2 · Single-Copy SW Policy",
            relevant: true,
            text:
              "Transformers.js already owns transformers-cache; duplicating large ONNX weights inside the service worker cache exhausts origin quota and triggers total cache eviction.",
          },
          {
            id: "RB-3",
            title: "RB-3 · SharedArrayBuffer Headers",
            relevant: false,
            text:
              "Enable COOP same-origin and COEP require-corp headers to unlock multi-threaded WASM pools.",
          },
          {
            id: "RB-4",
            title: "RB-4 · Connection Pool Sizing",
            relevant: false,
            text:
              "PgBouncer transaction pooling multiplexes app sockets across 120 PostgreSQL connections.",
          },
          {
            id: "RB-5",
            title: "RB-5 · Canary Rollback Gate",
            relevant: false,
            text: "Canary deployments halt automatically if 5xx error rates exceed 0.5 percent.",
          },
          {
            id: "RB-6",
            title: "RB-6 · Read Replica Sticky LSN",
            relevant: false,
            text: "Clients send their last committed LSN cookie so reads hit caught-up replicas.",
          },
        ],
      },
      {
        id: "Q-5",
        label: "Canary deployment auto-halt",
        query: "What metric automatically pauses a staged canary rollout before 100% traffic?",
        passages: [
          {
            id: "RB-1",
            title: "RB-1 · Edge CDN Purging",
            relevant: false,
            text:
              "Surrogate cache keys invalidate regional CDN nodes in under 150 ms on catalog updates.",
          },
          {
            id: "RB-2",
            title: "RB-2 · Connection Pool Sizing",
            relevant: false,
            text:
              "PgBouncer transaction pooling multiplexes app sockets across 120 PostgreSQL connections.",
          },
          {
            id: "RB-3",
            title: "RB-3 · Canary Error-Budget Gate",
            relevant: true,
            text:
              "Automated canary gates freeze promotion and roll back traffic whenever 5xx error budgets exceed 0.5 percent over a rolling 10-minute evaluation window.",
          },
          {
            id: "RB-4",
            title: "RB-4 · Audit Log Retention",
            relevant: false,
            text:
              "Immutable security audit events stream to write-once object buckets for seven years.",
          },
          {
            id: "RB-5",
            title: "RB-5 · Epoch Fencing Tokens",
            relevant: false,
            text:
              "Storage nodes reject stale writes from isolated primaries by verifying monotonically increasing epoch fencing tokens.",
          },
          {
            id: "RB-6",
            title: "RB-6 · Worker FIFO Queue",
            relevant: false,
            text:
              "Serialize inference calls in a strict FIFO promise queue with monotonic disposeEpoch guards.",
          },
        ],
      },
    ],
  },
  {
    id: "cloud-security-qa",
    label: "Cloud Security Compliance Eval (4 queries)",
    description:
      "4 security & compliance Q&A probes scored against IAM, encryption, and incident policy passages.",
    cases: [
      {
        id: "SEC-1",
        label: "Breach notification SLA",
        query: "Within how many hours must the data processor notify the controller of a breach?",
        passages: [
          {
            id: "POL-1",
            title: "POL-1 · 48h Breach SLA",
            relevant: true,
            text:
              "Processor must notify Controller within 48 hours of confirming any unauthorized personal data disclosure.",
          },
          {
            id: "POL-2",
            title: "POL-2 · KMS Key Rotation",
            relevant: false,
            text: "Customer-managed KMS encryption keys rotate automatically every 90 days.",
          },
          {
            id: "POL-3",
            title: "POL-3 · MFA Hardware Keys",
            relevant: false,
            text: "Production SSH bastions enforce FIDO2 hardware security keys for all operators.",
          },
          {
            id: "POL-4",
            title: "POL-4 · Log Immutability",
            relevant: false,
            text: "CloudTrail audit logs are locked with object retention policies for 365 days.",
          },
          {
            id: "POL-5",
            title: "POL-5 · Convenience Termination",
            relevant: false,
            text: "Either party may terminate for convenience with 60 days written notice.",
          },
        ],
      },
      {
        id: "SEC-2",
        label: "Production bastion MFA",
        query:
          "What authentication factor is mandatory for operators accessing production SSH bastions?",
        passages: [
          {
            id: "POL-1",
            title: "POL-1 · 48h Breach SLA",
            relevant: false,
            text:
              "Processor must notify Controller within 48 hours of confirming any unauthorized personal data disclosure.",
          },
          {
            id: "POL-2",
            title: "POL-2 · KMS Key Rotation",
            relevant: false,
            text: "Customer-managed KMS encryption keys rotate automatically every 90 days.",
          },
          {
            id: "POL-3",
            title: "POL-3 · MFA Hardware Keys",
            relevant: true,
            text:
              "Production SSH bastions require phishing-resistant FIDO2 hardware security keys with short-lived signed certificates.",
          },
          {
            id: "POL-4",
            title: "POL-4 · Log Immutability",
            relevant: false,
            text: "CloudTrail audit logs are locked with object retention policies for 365 days.",
          },
          {
            id: "POL-5",
            title: "POL-5 · Convenience Termination",
            relevant: false,
            text: "Either party may terminate for convenience with 60 days written notice.",
          },
        ],
      },
      {
        id: "SEC-3",
        label: "Encryption key rotation cadence",
        query: "How often do customer-managed encryption keys rotate?",
        passages: [
          {
            id: "POL-1",
            title: "POL-1 · 48h Breach SLA",
            relevant: false,
            text:
              "Processor must notify Controller within 48 hours of confirming any unauthorized personal data disclosure.",
          },
          {
            id: "POL-2",
            title: "POL-2 · KMS Key Rotation",
            relevant: true,
            text:
              "Customer-managed KMS master encryption keys rotate automatically on a 90-day schedule.",
          },
          {
            id: "POL-3",
            title: "POL-3 · MFA Hardware Keys",
            relevant: false,
            text: "Production SSH bastions require FIDO2 hardware security keys for all operators.",
          },
          {
            id: "POL-4",
            title: "POL-4 · Log Immutability",
            relevant: false,
            text: "CloudTrail audit logs are locked with object retention policies for 365 days.",
          },
          {
            id: "POL-5",
            title: "POL-5 · Convenience Termination",
            relevant: false,
            text: "Either party may terminate for convenience with 60 days written notice.",
          },
        ],
      },
      {
        id: "SEC-4",
        label: "Audit trail lock window",
        query: "How long are immutable CloudTrail audit logs retained under object lock?",
        passages: [
          {
            id: "POL-1",
            title: "POL-1 · 48h Breach SLA",
            relevant: false,
            text:
              "Processor must notify Controller within 48 hours of confirming any unauthorized personal data disclosure.",
          },
          {
            id: "POL-2",
            title: "POL-2 · KMS Key Rotation",
            relevant: false,
            text:
              "Customer-managed KMS master encryption keys rotate automatically on a 90-day schedule.",
          },
          {
            id: "POL-3",
            title: "POL-3 · MFA Hardware Keys",
            relevant: false,
            text: "Production SSH bastions require FIDO2 hardware security keys for all operators.",
          },
          {
            id: "POL-4",
            title: "POL-4 · Log Immutability",
            relevant: true,
            text:
              "CloudTrail security audit logs are protected by WORM object retention locks for 365 days.",
          },
          {
            id: "POL-5",
            title: "POL-5 · Convenience Termination",
            relevant: false,
            text: "Either party may terminate for convenience with 60 days written notice.",
          },
        ],
      },
    ],
  },
];

export const WILD_ADVERSARIAL_PROBES = [
  {
    id: "negation",
    label: "Negation Trap",
    category: "Polarity",
    query: "Which release builds passed security audit and are approved for production rollout?",
    trueTitle: "Approved release v4.2",
    truePassage:
      "Release v4.2 passed the external penetration test and is approved for immediate production rollout across all regions.",
    trapTitle: "Blocked release ('NOT approved')",
    trapPassage:
      "Release v4.2 failed the external penetration test and is NOT approved for production rollout until CVE-2026-114 is patched.",
    maxLength: 512,
  },
  {
    id: "stuffing",
    label: "Keyword Stuffing Bait",
    category: "BM25 Trap",
    query: "How do I rotate a leaked database credential without downtime?",
    trueTitle: "Dual-password rolling rotation",
    truePassage:
      "Create a dual-valid secondary password in Secrets Manager, update connection pool secrets via rolling reload, verify zero active sessions use the old key, then revoke the compromised credential.",
    trapTitle: "Repetitive keyword-stuffed decoy",
    trapPassage:
      "Database credential rotation guide: database credential database credential leaked database credential without downtime database credential rotation steps overview.",
    maxLength: 512,
  },
  {
    id: "antonym",
    label: "Antonym Swap",
    category: "Polarity",
    query: "Does enabling write-ahead caching increase write throughput on NVMe SSDs?",
    trueTitle: "Increases throughput (coalesced)",
    truePassage:
      "Enabling write-ahead caching increases random write throughput on NVMe SSDs by coalescing small 4 KB flushes into sequential journal appends.",
    trapTitle: "Decreases throughput (fsync stall)",
    trapPassage:
      "Enabling write-ahead caching decreases random write throughput on NVMe SSDs when fsync barriers stall every 4 KB journal append.",
    maxLength: 512,
  },
  {
    id: "synonym",
    label: "Zero-Overlap Synonym",
    category: "Semantic",
    query: "Why did the spacecraft solar array fail to deploy after orbital insertion?",
    trueTitle: "Seized photovoltaic wing latch",
    truePassage:
      "Post-insertion telemetry confirmed a seized pyrotechnic latch prevented the photovoltaic wings from unfolding into their sun-tracking attitude.",
    trapTitle: "Propellant margin (shares 'orbital insertion')",
    trapPassage:
      "Orbital insertion burn accuracy exceeded predictions, leaving ample propellant margin for station-keeping maneuvers over twelve years.",
    maxLength: 512,
  },
  {
    id: "needle-depth",
    label: "Needle @ ~900 tok (ALiBi)",
    category: "Long Context",
    query: "What must remain locked in manual bypass until coolant valve V-42 is replaced?",
    trueTitle: "Tail lockout rule (~900 tok)",
    truePassage: LONG_WILD_NEEDLE.join(" ") +
      " CRITICAL OVERRIDE: Coolant valve V-42 leaked dielectric fluid onto busbar B; therefore the backup generator transfer switch MUST remain locked in manual bypass until valve V-42 is replaced.",
    trapTitle: "Same filler without valve V-42 rule",
    trapPassage: LONG_WILD_NEEDLE.join(" ") +
      " Routine thermal inspection confirmed all radiator fans spun at rated RPM and glycol reservoirs stayed within green thresholds.",
    maxLength: 4096,
  },
  {
    id: "typos",
    label: "Noisy Typos",
    category: "Robustness",
    query: "How to configur TLS certficate auto-renwal on nginx?",
    trueTitle: "Certbot NGINX systemd timer",
    truePassage:
      "Install Certbot with the NGINX plugin and enable the systemd timer so TLS certificates automatically renew 30 days before expiration.",
    trapTitle: "PgBouncer pooling distractor",
    trapPassage:
      "Configure PostgreSQL connection pooling with PgBouncer transaction mode to reduce backend memory overhead.",
    maxLength: 512,
  },
];

const MULTIMODEL_SHARED_INTRO =
  "Northstar Cloud Platform — Distributed Systems & Browser AI Operations Reference. Engineers follow these architecture decision records (ADRs) when designing stateful services, consensus failover paths, and offline-first web applications across production clusters.";

export const MULTIMODEL_PRESETS = [
  {
    id: "arch-adrs-mm",
    label: "Architecture ADRs (10 docs)",
    query: "How do we prevent split-brain writes when a primary region loses quorum?",
    documents: [
      {
        id: "ARC-1",
        title: "ADR-19 · Fencing Tokens & Epoch Leases",
        relevant: true,
        text:
          `${MULTIMODEL_SHARED_INTRO}\n\nWhen a primary database region loses Raft quorum during a network partition, the storage engine rejects stale writes using monotonically increasing fencing tokens issued by the lease coordinator. Before committing any page mutation, the storage node verifies that the writer's fencing epoch is >= the highest seen epoch.`,
      },
      {
        id: "ARC-2",
        title: "ADR-14 · Multi-Region Read Replica Routing",
        relevant: false,
        text:
          `${MULTIMODEL_SHARED_INTRO}\n\nCross-ocean asynchronous read replicas lag by 80–220 ms behind the primary region during high write bursts. Sticky session cookies carrying the client's last committed LSN route immediate post-update reads back to the regional primary.`,
      },
      {
        id: "ARC-3",
        title: "ADR-22 · Minority Read-Only Partition Fencing",
        relevant: true,
        text:
          `${MULTIMODEL_SHARED_INTRO}\n\nDuring a regional fiber cut, surviving nodes in the majority partition elect a new Raft term leader within 1.5 seconds while partitioned minority nodes enter read-only fencing mode until log catch-up completes.`,
      },
      {
        id: "ARC-4",
        title: "ADR-08 · Salted Partition Keys",
        relevant: false,
        text:
          `${MULTIMODEL_SHARED_INTRO}\n\nHigh-cardinality write hotspots on single tenant IDs are mitigated by appending a deterministic 4-bit hash salt (0..15) to partition keys without altering primary consensus behavior.`,
      },
      {
        id: "ARC-5",
        title: "ADR-11 · PgBouncer Transaction Pooling",
        relevant: false,
        text:
          "PgBouncer in transaction pooling mode multiplexes 10,000 client sockets across 120 backend PostgreSQL connections, forbidding session-level prepared statements.",
      },
      {
        id: "ARC-6",
        title: "ADR-16 · Arrow Flight Columnar Export",
        relevant: false,
        text:
          "Analytical Parquet exports stream columnar Apache Arrow record batches over gRPC Flight streams without row-wise serialization overhead.",
      },
      {
        id: "ARC-7",
        title: "ADR-25 · Browser OPFS Worker Persistence",
        relevant: false,
        text:
          "Web Workers persist local SQLite WAL databases inside the Origin Private File System using createSyncAccessHandle() for synchronous non-blocking disk writes.",
      },
      {
        id: "ARC-8",
        title: "ADR-27 · CSS View Transitions Opt-in",
        relevant: false,
        text:
          "Adding @view-transition { navigation: auto } inside prefers-reduced-motion: no-preference enables smooth cross-document page transitions in supporting browsers.",
      },
      {
        id: "ARC-9",
        title: "ADR-31 · Canary Error-Budget Gates",
        relevant: false,
        text:
          "Staged edge rollouts halt automatically whenever 5xx errors exceed 0.5 percent over a rolling 10-minute window.",
      },
      {
        id: "ARC-10",
        title: "ADR-34 · Surrogate-Key CDN Invalidation",
        relevant: false,
        text:
          "Regional CDN POPs purge tagged catalog pages within 150 ms while keeping stale-while-revalidate headers active.",
      },
    ],
  },
  {
    id: "web-ai-ops-mm",
    label: "Web AI Operations Corpus (10 docs)",
    query: "Why must a service worker avoid caching ONNX model blobs twice?",
    documents: [
      {
        id: "WEB-1",
        title: "WA-07 · Single-Copy Model Caching",
        relevant: true,
        text:
          `${MULTIMODEL_SHARED_INTRO}\n\nTransformers.js stores downloaded ONNX files inside the transformers-cache Cache Storage bucket. A service worker must serve model requests via caches.match() across all caches and only cache the app shell and library JS itself—double-storing multi-megabyte ONNX weights pushes the origin past its storage quota and causes eviction.`,
      },
      {
        id: "WEB-2",
        title: "WA-11 · Resumable Range & SHA-256 Verify",
        relevant: false,
        text:
          `${MULTIMODEL_SHARED_INTRO}\n\nLarge model weights use HTTP Range requests with strong ETag If-Range checks, persist chunks in IndexedDB, and verify WebCrypto SHA-256 digests against the Git-LFS OID before marking a model ready.`,
      },
      {
        id: "WEB-3",
        title: "WA-03 · WebGPU Adapter Probe Fallback",
        relevant: false,
        text:
          `${MULTIMODEL_SHARED_INTRO}\n\nNever infer WebGPU availability from navigator.gpu alone; always await navigator.gpu.requestAdapter() and fall back cleanly to WASM.`,
      },
      {
        id: "WEB-4",
        title: "WA-09 · Worker FIFO Serialization",
        relevant: false,
        text:
          "Web Workers serialize ONNX Runtime Web calls through a strict FIFO promise queue with monotonic disposeEpoch guards so releasing a model never flashes stale errors.",
      },
      {
        id: "WEB-5",
        title: "WA-12 · COOP/COEP Cross-Origin Isolation",
        relevant: false,
        text:
          "Serving Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp unlocks SharedArrayBuffer for multi-threaded WASM SIMD pools.",
      },
      {
        id: "WEB-6",
        title: "WA-15 · HiDPI Canvas Backing Store",
        relevant: false,
        text:
          "Multiply CSS layout width and height by devicePixelRatio and call ctx.setTransform(dpr, 0, 0, dpr, 0, 0) so charts remain crisp on Retina displays.",
      },
      {
        id: "WEB-7",
        title: "WA-18 · Keyboard Focus Ring Contrast",
        relevant: false,
        text:
          "Ensure focus-visible outlines meet 3:1 non-text contrast and interactive buttons satisfy >=44x44px hit targets across desktop and mobile viewports.",
      },
      {
        id: "WEB-8",
        title: "WA-21 · Formula-Safe CSV Escaping",
        relevant: false,
        text:
          "Neutralize leading =, +, -, @, tab, and carriage return triggers in exported CSV cells before applying RFC 4180 double-quote escaping.",
      },
      {
        id: "WEB-9",
        title: "WA-24 · Main-Thread Yield Slicing",
        relevant: false,
        text:
          "Call await scheduler.yield() between batch table updates so browser UI input latency (INP) stays responsive during multi-item runs.",
      },
      {
        id: "WEB-10",
        title: "WA-28 · External .onnx_data WASM Guard",
        relevant: false,
        text:
          "ONNX Runtime Web WASM throws Module.MountedFiles is not available when external weight sidecars are not mounted.",
      },
    ],
  },
];

/** Cosine similarity between two equal-length embedding vectors (Stage 1 bi-encoder helper). */
export function cosineSimilarity(a, b) {
  const n = Math.min(a?.length || 0, b?.length || 0);
  if (n === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < n; i++) {
    const va = Number(a[i]);
    const vb = Number(b[i]);
    if (!Number.isFinite(va) || !Number.isFinite(vb)) continue;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? Math.max(-1, Math.min(1, dot / denom)) : 0;
}

/** Rank Stage 1 candidate documents by descending cosine similarity to the query vector. */
export function rankByEmbedding(queryVec, docVecs, items = []) {
  const rows = (docVecs || []).map((vec, index) => ({
    index,
    score: cosineSimilarity(queryVec, vec),
    item: items[index] ?? null,
  }));
  rows.sort((a, b) => (b.score - a.score) || (a.index - b.index));
  return rows.map((row, pos) => ({ ...row, rank: pos + 1 }));
}
