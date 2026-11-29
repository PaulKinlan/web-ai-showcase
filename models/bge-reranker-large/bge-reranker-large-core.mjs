// Pure, browser-free math, evaluation metrics (MRR@5, nDCG@5, Top-1 Recall),
// Spearman rank correlation, SentencePiece budget utilities, RFC 4180 ragged-safe CSV parsing,
// OWASP formula-safe exports, and bilingual/multilingual presets for BAAI/bge-reranker-large.

export const UPSTREAM_MODEL = "BAAI/bge-reranker-large";
export const MODEL_ID = "Xenova/bge-reranker-large";
export const BASE_BACKBONE = "FacebookAI/xlm-roberta-large";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "text-ranking";
export const PIPELINE_TASK = "text-classification";
export const LICENSE = "mit";
export const LICENSE_SPDX = "MIT";
export const ARCHITECTURE =
  "XLMRobertaForSequenceClassification (24 layers, 16 heads, 1024 hidden)";
export const PARAM_COUNT_M = 560;
export const NUM_LAYERS = 24;
export const NUM_HEADS = 16;
export const HIDDEN_SIZE = 1024;
export const INTERMEDIATE_SIZE = 4096;
export const MAX_POSITION_EMBEDDINGS = 514;
export const MAX_CONTEXT_TOKENS = 512;
export const VOCAB_SIZE = 250_002;
export const DEFAULT_ID2LABEL = { 0: "LABEL_0" };

// Verified live via Hugging Face API (?blobs=true) on Xenova/bge-reranker-large:
// onnx/model_quantized.onnx (562,938,749 B) + tokenizer.json (17,098,079 B)
// + config.json (883 B) + tokenizer_config.json (443 B) = 580,038,154 B (580.04 MB decimal).
export const WASM_DTYPE = "q8";
export const WASM_ONNX_BYTES = 562_938_749;
export const WASM_TOKENIZER_BYTES = 17_098_079;
export const WASM_CONFIG_BYTES = 883 + 443;
export const WASM_TOTAL_BYTES = 580_038_154;
export const WASM_SIZE_MB = 580.04;

// Stage 1 Multi-Model partner: intfloat/multilingual-e5-small -> Xenova/multilingual-e5-small (q8 WASM).
export const STAGE1_UPSTREAM_MODEL = "intfloat/multilingual-e5-small";
export const STAGE1_MODEL_ID = "Xenova/multilingual-e5-small";
export const STAGE1_DTYPE = "q8";
export const STAGE1_SIZE_MB = 118.43;
export const COMBINED_PACK_SIZE_MB = 698.47;

/** Count non-finite values (NaN / Infinity) in an array or typed array. */
export function countNonFinite(values) {
  let bad = 0;
  if (!values) return 0;
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) bad += 1;
  }
  return bad;
}

/** Resolve ordered class names from dynamic model config.id2label. */
export function resolveId2LabelNames(id2label = DEFAULT_ID2LABEL) {
  if (!id2label || typeof id2label !== "object") return ["LABEL_0"];
  const entries = Object.entries(id2label)
    .map(([k, v]) => [Number(k), String(v)])
    .filter(([k]) => Number.isFinite(k))
    .sort((a, b) => a[0] - b[0]);
  return entries.length ? entries.map(([, v]) => v) : ["LABEL_0"];
}

/** Numerically stable logistic sigmoid sigma(z) = 1 / (1 + exp(-z)). */
export function sigmoid(z) {
  const x = Number(z);
  if (!Number.isFinite(x)) return 0.5;
  if (x >= 0) {
    const e = Math.exp(-x);
    return 1 / (1 + e);
  }
  const e = Math.exp(x);
  return e / (1 + e);
}

/** Numerically stable softmax across a list of raw relevance logits. */
export function softmaxLogits(logits) {
  const n = logits?.length || 0;
  if (n === 0) return [];
  let maxZ = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = Number(logits[i]);
    if (Number.isFinite(v) && v > maxZ) maxZ = v;
  }
  if (!Number.isFinite(maxZ)) return new Array(n).fill(1 / n);
  const exps = new Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = Number(logits[i]);
    const e = Number.isFinite(v) ? Math.exp(v - maxZ) : 0;
    exps[i] = e;
    sum += e;
  }
  if (sum <= 0) return new Array(n).fill(1 / n);
  return exps.map((e) => e / sum);
}

const STOP_WORDS = new Set(
  (
    "the a an of to in on and or is are was were be been being for with as at by from this that it its into their his her our your how what when where why who which do does did can could would should not no " +
    "el la los las un una de a en y o que es son con por para del al lo se su " +
    "le les de la des un une et ou que est sont dans pour par sur au aux ce cette " +
    "der die das den und oder ist sind mit für von im auf zu ein eine"
  ).split(" "),
);

function contentUnits(str) {
  const text = String(str ?? "").toLowerCase();
  const units = new Set();
  for (const w of text.replace(/[^\p{L}\p{N}\s]/gu, " ").split(/\s+/)) {
    if (w.length > 1 && !STOP_WORDS.has(w)) {
      units.add(w);
    }
  }
  // Add CJK character bigrams so lexical overlap also measures surface match on Chinese/Japanese text.
  const cjk = text.match(/[\u4e00-\u9fff\u3040-\u30ff]/g);
  if (cjk && cjk.length >= 2) {
    for (let i = 0; i < cjk.length - 1; i++) {
      units.add(cjk[i] + cjk[i + 1]);
    }
  }
  return units;
}

/** Naive query-unit coverage ratio in [0, 1] used strictly as the lexical contrast baseline. */
export function lexicalOverlap(query, passage) {
  const qUnits = contentUnits(query);
  if (qUnits.size === 0) return 0;
  const pUnits = contentUnits(passage);
  let hits = 0;
  for (const u of qUnits) {
    if (pUnits.has(u)) hits += 1;
  }
  return hits / qUnits.size;
}

/** Detect dominant script family for honest multilingual telemetry. */
export function detectScriptFamily(text) {
  const s = String(text ?? "");
  const hasCjk = /[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]/.test(s);
  const hasLatin = /[A-Za-z\u00c0-\u024f]/.test(s);
  const hasArabic = /[\u0600-\u06ff]/.test(s);
  const hasCyrillic = /[\u0400-\u04ff]/.test(s);
  if (hasCjk && hasLatin) return "Mixed EN+CJK";
  if (hasCjk) return "CJK";
  if (hasArabic) return "Arabic";
  if (hasCyrillic) return "Cyrillic";
  return "Latin";
}

/** Parse unique non-empty candidate lines from a textarea. */
export function parsePassages(text) {
  const seen = new Set();
  const out = [];
  for (const raw of String(text ?? "").split(/\r?\n/)) {
    const trimmed = raw.trim();
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    out.push(trimmed);
  }
  return out;
}

/** Attach listwise softmax probabilities and 1-based ranks to scored reranker outputs. */
export function finalizeRankedRows(rawRows, items = null) {
  const list = Array.isArray(rawRows) ? rawRows : [];
  if (list.length === 0) return [];
  const sorted = [...list].sort((a, b) => (b.logit - a.logit) || (a.idx - b.idx));
  const probs = softmaxLogits(sorted.map((r) => r.logit));
  return sorted.map((r, rankIdx) => {
    const meta = items?.[r.idx] || {};
    return {
      ...r,
      rank: rankIdx + 1,
      softmaxProb: probs[rankIdx],
      id: meta.id ?? r.id ?? `P-${r.idx + 1}`,
      title: meta.title ?? r.title ?? `Passage ${r.idx + 1}`,
      relevant: Boolean(meta.relevant ?? r.relevant),
    };
  });
}

/** Summarize top-1 vs runner-up score gap and spread for a ranked list. */
export function summarizeRanking(ranked, nanCount = 0) {
  if (!ranked || ranked.length === 0) {
    return {
      topLogit: 0,
      runnerUpLogit: 0,
      scoreGap: 0,
      topProb: 0,
      topSoftmax: 0,
      marginVsWorst: 0,
      nanCount,
    };
  }
  const top = ranked[0];
  const second = ranked[1] ?? top;
  const last = ranked[ranked.length - 1];
  return {
    topLogit: top.logit,
    runnerUpLogit: second.logit,
    scoreGap: ranked.length > 1 ? top.logit - second.logit : 0,
    topProb: top.prob,
    topSoftmax: top.softmaxProb ?? 1,
    marginVsWorst: top.logit - last.logit,
    nanCount,
  };
}

/** Compute MRR@k, nDCG@k, and Top-1 Recall for one ranked query result. */
export function computeQueryMetrics(ranked, k = 5) {
  const list = Array.isArray(ranked) ? ranked : [];
  const cutoff = Math.max(1, Math.min(k, list.length));
  const totalRelevant = list.filter((r) => r.relevant).length;
  if (list.length === 0 || totalRelevant === 0) {
    return {
      mrrAtK: 0,
      ndcgAtK: 0,
      top1Hit: false,
      bestRelevantRank: null,
      totalRelevant,
    };
  }

  let bestRelevantRank = null;
  let dcg = 0;
  for (let i = 0; i < cutoff; i++) {
    if (list[i].relevant) {
      const rank = i + 1;
      if (bestRelevantRank === null) bestRelevantRank = rank;
      dcg += 1 / Math.log2(rank + 1);
    }
  }
  const mrrAtK = bestRelevantRank !== null ? 1 / bestRelevantRank : 0;

  const idealHits = Math.min(totalRelevant, cutoff);
  let idcg = 0;
  for (let i = 0; i < idealHits; i++) {
    idcg += 1 / Math.log2(i + 2);
  }
  const ndcgAtK = idcg > 0 ? dcg / idcg : 0;

  return {
    mrrAtK,
    ndcgAtK,
    top1Hit: Boolean(list[0]?.relevant),
    bestRelevantRank,
    totalRelevant,
  };
}

/** Aggregate MRR@5, nDCG@5, Top-1 Recall, latency, and NaN count across benchmark queries. */
export function aggregateBenchmarkMetrics(queryRuns, k = 5) {
  const list = Array.isArray(queryRuns) ? queryRuns : [];
  if (list.length === 0) {
    return {
      queries: 0,
      mrrAt5: 0,
      ndcgAt5: 0,
      top1Recall: 0,
      meanMs: 0,
      totalMs: 0,
      nanCount: 0,
    };
  }
  let mrrSum = 0;
  let ndcgSum = 0;
  let top1Hits = 0;
  let totalMs = 0;
  let nanCount = 0;
  for (const run of list) {
    const m = computeQueryMetrics(run.ranked, k);
    mrrSum += m.mrrAtK;
    ndcgSum += m.ndcgAtK;
    if (m.top1Hit) top1Hits += 1;
    totalMs += Number(run.ms) || 0;
    nanCount += Number(run.nanCount) || 0;
  }
  return {
    queries: list.length,
    mrrAt5: mrrSum / list.length,
    ndcgAt5: ndcgSum / list.length,
    top1Recall: top1Hits / list.length,
    meanMs: totalMs / list.length,
    totalMs,
    nanCount,
  };
}

/** Cosine similarity between two equal-length vectors (Stage 1 bi-encoder shortlist). */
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
  if (denom <= 0 || !Number.isFinite(denom)) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

/** Rank candidate items by bi-encoder cosine similarity descending. */
export function rankByQuery(queryVec, docVecs, items = null) {
  const rows = docVecs.map((vec, index) => ({
    index,
    score: cosineSimilarity(queryVec, vec),
    item: items ? items[index] : null,
  }));
  rows.sort((a, b) => (b.score - a.score) || (a.index - b.index));
  return rows.map((row, idx) => ({ ...row, rank: idx + 1 }));
}

/**
 * Compute Stage 1 (multilingual-e5-small) -> Stage 2 (bge-reranker-large) rank shifts & Spearman rho.
 */
export function computeRankShifts(shortlist, stage2SortedResults) {
  const k = shortlist.length;
  const byIdx = new Map();
  stage2SortedResults.forEach((res, s2Idx) => {
    byIdx.set(res.idx, {
      stage2Rank: s2Idx + 1,
      logit: res.logit,
      prob: res.prob,
      lexical: res.lexical,
      usedTokens: res.keptTokens ?? res.usedTokens ?? 0,
    });
  });

  const rows = shortlist.map((cand, s1Idx) => {
    const s1Rank = s1Idx + 1;
    const s2 = byIdx.get(s1Idx) || {
      stage2Rank: s1Rank,
      logit: 0,
      prob: 0.5,
      lexical: 0,
      usedTokens: 0,
    };
    const rankDelta = s1Rank - s2.stage2Rank;
    return {
      id: cand.item?.id ?? `C${s1Rank}`,
      title: cand.item?.title ?? `Candidate ${s1Rank}`,
      text: cand.item?.text ?? "",
      lang: cand.item?.lang ?? detectScriptFamily(cand.item?.text ?? ""),
      relevant: Boolean(cand.item?.relevant),
      stage1Rank: s1Rank,
      stage1Score: cand.score,
      stage2Rank: s2.stage2Rank,
      stage2Logit: s2.logit,
      stage2Prob: s2.prob,
      lexicalOverlap: s2.lexical,
      usedTokens: s2.usedTokens,
      rankDelta,
    };
  });

  let dSq = 0;
  for (const r of rows) {
    const d = r.stage1Rank - r.stage2Rank;
    dSq += d * d;
  }
  const spearman = k > 1 ? 1 - (6 * dSq) / (k * (k * k - 1)) : 1;
  const byStage2 = [...rows].sort((a, b) => a.stage2Rank - b.stage2Rank);
  const top1Changed = Boolean(byStage2[0] && byStage2[0].stage1Rank !== 1);
  const topPromotion = rows.reduce((best, r) => (r.rankDelta > best ? r.rankDelta : best), 0);

  return {
    rows: byStage2,
    byStage1: rows,
    spearman,
    top1Changed,
    topPromotion,
  };
}

/**
 * RFC 4180 CSV parser tolerating ragged row widths, embedded quotes, and newlines inside quoted cells.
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
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && src[i + 1] === "\n") i += 1;
      row.push(field);
      if (row.length > 1 || row[0] !== "") rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    if (row.length > 1 || row[0] !== "") rows.push(row);
  }
  return rows;
}

/**
 * Parse uploaded .txt / .md / .csv / .json documents into { query, passages } or query-benchmark items.
 * Throws descriptive errors when an upload is empty or malformed so callers surface .status.err.
 */
export function parseUploadedCorpus(text, filename = "") {
  const raw = String(text ?? "").trim();
  if (!raw) throw new Error(`Uploaded file "${filename || "document"}" is empty.`);
  const lower = String(filename || "").toLowerCase();

  if (lower.endsWith(".json") || (!lower && (raw.startsWith("{") || raw.startsWith("[")))) {
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (err) {
      throw new Error(`Invalid JSON upload: ${err.message}`);
    }
    if (Array.isArray(parsed)) {
      const passages = parsed
        .map((item) =>
          typeof item === "string"
            ? item.trim()
            : String(item?.text ?? item?.passage ?? item?.body ?? "").trim()
        )
        .filter(Boolean);
      if (passages.length >= 2) {
        return {
          query: typeof parsed[0] === "object" && parsed[0]?.query ? String(parsed[0].query) : "",
          passages,
          items: parsed
            .filter((x) => typeof x === "object" && x && (x.text || x.passage || x.body))
            .map((x, i) => ({
              id: String(x.id || `U-${i + 1}`),
              title: String(x.title || `Passage ${i + 1}`),
              text: String(x.text || x.passage || x.body).trim(),
              relevant: Boolean(x.relevant),
            })),
        };
      }
      throw new Error("JSON array must contain at least 2 passage strings or { text } objects.");
    }
    if (parsed && typeof parsed === "object") {
      if (Array.isArray(parsed.passages) || Array.isArray(parsed.documents)) {
        const arr = parsed.passages || parsed.documents;
        const passages = arr
          .map((item) =>
            typeof item === "string"
              ? item.trim()
              : String(item?.text ?? item?.passage ?? item?.body ?? "").trim()
          )
          .filter(Boolean);
        if (passages.length < 2) {
          throw new Error("JSON object must include at least 2 candidate passages.");
        }
        return {
          query: String(parsed.query ?? "").trim(),
          passages,
          items: arr.map((x, i) =>
            typeof x === "string"
              ? { id: `U-${i + 1}`, title: `Passage ${i + 1}`, text: x.trim(), relevant: false }
              : {
                id: String(x.id || `U-${i + 1}`),
                title: String(x.title || `Passage ${i + 1}`),
                text: String(x.text || x.passage || x.body || "").trim(),
                relevant: Boolean(x.relevant),
              }
          ),
        };
      }
    }
    throw new Error("JSON upload must be { query?, passages: [...] } or an array of passages.");
  }

  if (lower.endsWith(".csv")) {
    const rows = parseRaggedCsv(raw);
    if (rows.length < 2) throw new Error("CSV upload needs a header row and at least 2 rows.");
    const header = rows[0].map((h) => h.trim().toLowerCase());
    const textIdx = header.findIndex((h) =>
      ["text", "passage", "body", "content", "doc"].includes(h)
    );
    const queryIdx = header.findIndex((h) => ["query", "question", "prompt"].includes(h));
    const titleIdx = header.findIndex((h) => ["title", "name", "heading"].includes(h));
    const relIdx = header.findIndex((h) => ["relevant", "label", "gold", "match"].includes(h));
    const col = textIdx >= 0 ? textIdx : rows[0].length - 1;
    const items = [];
    let query = "";
    for (let r = 1; r < rows.length; r++) {
      const cells = rows[r];
      if (!query && queryIdx >= 0 && cells[queryIdx]?.trim()) {
        query = cells[queryIdx].trim();
      }
      const txt = String(cells[col] ?? "").trim();
      if (!txt) continue;
      const relRaw = relIdx >= 0 ? String(cells[relIdx] ?? "").trim().toLowerCase() : "";
      items.push({
        id: `CSV-${r}`,
        title: titleIdx >= 0 && cells[titleIdx]?.trim() ? cells[titleIdx].trim() : `Row ${r}`,
        text: txt,
        relevant: relRaw === "1" || relRaw === "true" || relRaw === "yes",
      });
    }
    if (items.length < 2) {
      throw new Error("CSV upload yielded fewer than 2 non-empty candidate passages.");
    }
    return {
      query,
      passages: items.map((it) => it.text),
      items,
    };
  }

  // Plain text or Markdown: first line starting with "Query:" sets the query; remaining non-empty lines/paragraphs are passages.
  const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  let query = "";
  const passages = [];
  for (const line of lines) {
    if (!query && /^query\s*:/i.test(line)) {
      query = line.replace(/^query\s*:\s*/i, "").trim();
    } else {
      passages.push(line.replace(/^[-*]\s+/, "").trim());
    }
  }
  const unique = [...new Set(passages)].filter(Boolean);
  if (unique.length < 2) {
    throw new Error("Text/Markdown upload must contain at least 2 candidate lines.");
  }
  return {
    query,
    passages: unique,
    items: unique.map((t, i) => ({
      id: `TXT-${i + 1}`,
      title: `Line ${i + 1}`,
      text: t,
      relevant: false,
    })),
  };
}

/** OWASP formula-safe CSV cell serializer neutralizing =, +, -, @, \t, \r prefixes. */
export function escapeCsvCell(value) {
  const str = String(value ?? "");
  const safe = /^[=+\-@\t\r]/.test(str) ? `'${str}` : str;
  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replaceAll('"', '""')}"`;
  }
  return safe;
}

/** Format array of objects into an OWASP formula-safe RFC 4180 CSV string. */
export function formatExportCsv(rows, columns) {
  const header = columns.map(escapeCsvCell).join(",");
  const body = (Array.isArray(rows) ? rows : []).map((row) =>
    columns.map((col) => escapeCsvCell(row?.[col])).join(",")
  );
  return [header, ...body].join("\r\n") + "\r\n";
}

/** Format JSON export carrying grounded upstreamModel + onnxRepo (never bare `model`). */
export function formatExportJson(payload) {
  return JSON.stringify(
    {
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: MODEL_ID,
      task: TASK,
      pipelineTask: PIPELINE_TASK,
      dtype: WASM_DTYPE,
      license: LICENSE_SPDX,
      ...payload,
    },
    null,
    2,
  );
}

/** Escape Markdown table cell delimiters safely. */
export function escapeMdCell(value) {
  return String(value ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
}

/** Format a clean Markdown report table with grounded model provenance. */
export function formatExportMarkdown(title, notes = [], columns = [], rows = []) {
  const lines = [
    `# ${title}`,
    "",
    `- **Upstream model:** \`${UPSTREAM_MODEL}\` (${LICENSE_SPDX})`,
    `- **Loaded ONNX repo:** \`${MODEL_ID}\` (${WASM_DTYPE}, ${WASM_SIZE_MB} MB WASM)`,
    ...notes.map((n) => `- ${n}`),
    "",
    `| ${columns.map(escapeMdCell).join(" | ")} |`,
    `| ${columns.map(() => "---").join(" | ")} |`,
    ...(Array.isArray(rows) ? rows : []).map(
      (r) => `| ${columns.map((c) => escapeMdCell(r?.[c])).join(" | ")} |`,
    ),
    "",
  ];
  return lines.join("\n");
}

// ── Curated Bilingual & Cross-Lingual Presets Grounded in BAAI/bge-reranker-large ──

export const OVERVIEW_PRESETS = [
  {
    id: "bilingual-rag",
    label: "Bilingual EN↔ZH RAG",
    query: "How do I prevent vector embeddings from drifting after a model upgrade?",
    passages: [
      "The quarterly cloud infrastructure invoice increased by 14% due to higher object-storage egress fees.",
      "在升级嵌入模型后，应保留旧向量索引并双写新模型向量，再通过影子流量评估召回率并执行全量重算重建索引。",
      "Vector databases support HNSW and IVF-PQ index types to trade off recall against RAM footprint.",
      "Re-embed the entire corpus into a versioned shadow index before switching search traffic, because vectors from different models live in incompatible coordinate spaces.",
      "Embedding models map sentences into dense vectors where cosine similarity approximates semantic closeness.",
    ],
  },
  {
    id: "negation-qualifier",
    label: "Negation & Policy Nuance",
    query: "Which plans allow offline caching of patient medical records without HIPAA BAA?",
    passages: [
      "Patient medical records may be cached locally for 24 hours on Enterprise plans once a signed HIPAA BAA is active.",
      "Standard and Pro plans include HIPAA compliance add-ons and local storage options for clinical teams.",
      "No plan permits unencrypted or offline caching of protected patient records without an executed HIPAA Business Associate Agreement.",
      "HIPAA Business Associate Agreements govern how covered entities and vendors handle electronic protected health information.",
    ],
  },
  {
    id: "zh-medical-qa",
    label: "Chinese Clinical QA",
    query: "为什么糖尿病患者出现低血糖时需要立即补充快速吸收的碳水化合物？",
    passages: [
      "糖尿病患者平时需要控制精制糖摄入，优先选择低升糖指数的全谷物和蔬菜。",
      "当血糖低于3.9 mmol/L时，大脑等重要器官能量供应迅速下降，立即摄入葡萄糖片或果汁等单糖可在10至15分钟内快速升糖，避免意识丧失。",
      "长期高血糖会增加视网膜病变与肾脏微血管并发症的风险，需定期监测糖化血红蛋白。",
      "胰岛素注射部位应规律轮换，以防止局部皮下脂肪增生影响药物吸收。",
    ],
  },
  {
    id: "code-incident",
    label: "Incident Runbook Triage",
    query: "Redis cluster OOM errors during Lua script bursts on read replicas",
    passages: [
      "Increase client connection timeouts when Redis latency spikes above 50 milliseconds across availability zones.",
      "Lua scripts execute atomically on the primary and replicate commands to replicas; pinning heavy scripts to ephemeral key prefixes or reducing lua-time-limit prevents replica output-buffer OOM kills.",
      "Redis Persistence uses RDB snapshots and AOF append logs to recover state after process restarts.",
      "Out-of-memory alerts on Kubernetes pods can be mitigated by raising container memory limits in the deployment spec.",
    ],
  },
];

export const BASICS_SCENARIOS = [
  {
    id: "cross-lingual-paraphrase",
    label: "Cross-Lingual EN→ZH",
    description:
      "English query paired against a true Chinese answer (zero shared English words) vs an English keyword distractor.",
    query: "Why do cross-encoders outperform bi-encoders on subtle search queries?",
    passages: [
      "交叉编码器将查询与文档拼接在同一注意力窗口内联合编码，使每个词元都能直接关注另一侧语义，从而捕捉细粒度的语义交互。",
      "Bi-encoders precompute search query vectors and passage vectors independently for fast approximate nearest-neighbor retrieval.",
      "Cross-encoders are neural networks used in information retrieval pipelines after initial candidate generation.",
    ],
  },
  {
    id: "qualifier-contrast",
    label: "Exact-Word Distractor vs Paraphrase",
    description:
      "Demonstrates how 24-layer XLM-RoBERTa-large cross-attention separates surface word overlap from true answer intent.",
    query: "How can I keep my houseplants alive while travelling for two weeks?",
    passages: [
      "Travelling for two weeks requires checking passport validity, booking flights, and arranging airport transfers.",
      "Group potted greenery away from direct afternoon sun and insert slow-drip terracotta watering spikes before leaving home.",
      "Houseplants need regular fertilizer during spring growth spurts and occasional pruning of yellow leaves.",
    ],
  },
  {
    id: "long-tail-truncation",
    label: "512-Token Tail-Drop Budget",
    description:
      "Places the crucial answer at the end of a long boilerplate preamble so 128-token truncation misses it while 512 tokens recover it.",
    query: "What is the exact rollback command when schema migration v42 fails?",
    passages: [
      "Release Checklist Preamble: " +
      "Verify staging database backups, confirm on-call rotation coverage, notify support leads in the release channel, audit feature flags, check disk headroom on primary shards, inspect replication lag dashboards, confirm CDN cache purge keys, review rate-limiter thresholds, archive previous container tags, validate TLS certificate expiry dates, record deployment timestamps in the change log, verify read-replica health probes, inspect connection pool utilization across all regional worker fleets, confirm observability alert silences are scoped, validate synthetic checkout probes, and verify queue consumer backpressure metrics before beginning. "
        .repeat(
          2,
        ) +
      "Also confirm canary error budgets, check dead-letter queue depths, rotate ephemeral staging tokens, verify object-storage lifecycle policies, and review post-deploy smoke-test dashboards before proceeding. " +
      "If schema migration v42 fails mid-flight, immediately run `bin/migrate --rollback-to=41 --verify-checksum` from the bastion host.",
      "Schema migrations run during scheduled maintenance windows and log progress to stdout.",
    ],
  },
];

export const PRACTICAL_BENCHMARK = [
  {
    id: "Q1",
    name: "Bilingual RAG Index Cutover",
    lang: "EN+ZH",
    query: "How should teams migrate a production vector index without downtime?",
    items: [
      {
        id: "D1-1",
        title: "Cosine vs Dot Product",
        relevant: false,
        text:
          "Cosine similarity normalizes vector length whereas dot product preserves embedding magnitude.",
      },
      {
        id: "D1-2",
        title: "Dual-Write Shadow Index (ZH)",
        relevant: true,
        text:
          "生产环境迁移向量索引应采用双写与影子索引策略：先用新模型全量回填新索引并并行比对召回质量，确认无误后再原子切换查询别名，实现零停机切换。",
      },
      {
        id: "D1-3",
        title: "HNSW Tuning",
        relevant: false,
        text:
          "Increasing efConstruction in HNSW improves graph quality at the expense of slower indexing.",
      },
      {
        id: "D1-4",
        title: "Database Backup Retention",
        relevant: false,
        text:
          "Production relational databases retain automated daily snapshots for 30 days across regions.",
      },
      {
        id: "D1-5",
        title: "Zero-Downtime Alias Cutover",
        relevant: true,
        text:
          "Backfill a new blue/green collection with updated embeddings, dual-write incoming updates, and atomically swap the read alias once parity checks pass.",
      },
    ],
  },
  {
    id: "Q2",
    name: "Kubernetes Pod Eviction Root Cause",
    lang: "EN",
    query: "Why are worker pods evicted with DiskPressure even though CPU is low?",
    items: [
      {
        id: "D2-1",
        title: "CPU Throttling Limits",
        relevant: false,
        text: "Pods hit CFS CPU quota throttling when bursty workloads exceed spec.limits.cpu.",
      },
      {
        id: "D2-2",
        title: "Ephemeral Storage & Unrotated Logs",
        relevant: true,
        text:
          "Kubelet triggers DiskPressure eviction when node rootfs or ephemeral-storage exceeds evictionHard thresholds, commonly caused by unrotated container stdout logs or /tmp scratch artifacts regardless of CPU usage.",
      },
      {
        id: "D2-3",
        title: "Horizontal Pod Autoscaler",
        relevant: false,
        text:
          "HPA scales replica counts up and down based on target CPU or custom request-rate metrics.",
      },
      {
        id: "D2-4",
        title: "Node Affinity Rules",
        relevant: false,
        text:
          "RequiredDuringSchedulingIgnoredDuringExecution constrains where new pods can be placed.",
      },
      {
        id: "D2-5",
        title: "Memory OOMKill",
        relevant: false,
        text:
          "Exit code 137 indicates the Linux kernel OOM killer terminated a container exceeding memory limits.",
      },
    ],
  },
  {
    id: "Q3",
    name: "Cross-Lingual GDPR Data Erasure",
    lang: "ZH→EN",
    query: "欧洲用户在要求删除个人数据时，系统必须在多少天内完成响应？",
    items: [
      {
        id: "D3-1",
        title: "SOC 2 Annual Audit",
        relevant: false,
        text:
          "SOC 2 Type II audits evaluate security and availability controls over a 12-month observation window.",
      },
      {
        id: "D3-2",
        title: "GDPR Article 17 Erasure SLA",
        relevant: true,
        text:
          "Under GDPR Article 12(3) and Article 17, controllers must erase personal data and respond to a data subject's deletion request without undue delay and within one calendar month (30 days).",
      },
      {
        id: "D3-3",
        title: "Cookie Consent Banner",
        relevant: false,
        text:
          "EU ePrivacy rules require explicit opt-in consent before setting non-essential analytics cookies.",
      },
      {
        id: "D3-4",
        title: "Data Retention Policy",
        relevant: false,
        text:
          "Financial invoices are archived for seven years to satisfy statutory tax accounting laws.",
      },
      {
        id: "D3-5",
        title: "Encryption at Rest",
        relevant: false,
        text:
          "All customer volumes are encrypted using AES-256-GCM with rotating KMS envelope keys.",
      },
    ],
  },
  {
    id: "Q4",
    name: "HTTP/2 Head-of-Line Blocking",
    lang: "EN",
    query: "Why can a single lost TCP packet stall every HTTP/2 stream on one connection?",
    items: [
      {
        id: "D4-1",
        title: "TLS 1.3 Zero-RTT",
        relevant: false,
        text:
          "TLS 1.3 reduces handshake round trips to 1-RTT for new sessions and 0-RTT for resumed connections.",
      },
      {
        id: "D4-2",
        title: "HTTP/2 Multiplexing Over One TCP Stream",
        relevant: true,
        text:
          "HTTP/2 multiplexes all logical streams over a single TCP connection; because TCP enforces strict byte-stream ordering in the kernel, one dropped packet stalls delivery of every multiplexed stream until retransmission arrives.",
      },
      {
        id: "D4-3",
        title: "QUIC Independent Streams",
        relevant: false,
        text:
          "HTTP/3 runs over QUIC/UDP so packet loss on one stream does not block unrelated streams.",
      },
      {
        id: "D4-4",
        title: "Brotli Content Compression",
        relevant: false,
        text:
          "Brotli achieves higher compression ratios than gzip for static HTML, CSS, and JavaScript bundles.",
      },
      {
        id: "D4-5",
        title: "CDN Edge Caching",
        relevant: false,
        text:
          "Cache-Control max-age headers let edge PoPs serve repeat GET responses without origin round trips.",
      },
    ],
  },
  {
    id: "Q5",
    name: "Chinese Financial Compliance",
    lang: "ZH",
    query: "什么是机器学习模型监控中的概念漂移（Concept Drift）？",
    items: [
      {
        id: "D5-1",
        title: "Data Normalization",
        relevant: false,
        text: "特征标准化将数值特征缩放到零均值和单位方差，有助于加速梯度下降收敛。",
      },
      {
        id: "D5-2",
        title: "Concept Drift Definition",
        relevant: true,
        text:
          "概念漂移指输入特征与目标变量之间的真实统计映射关系随时间发生变化（P(y|X)改变），导致已上线模型的预测准确率逐步下降。",
      },
      {
        id: "D5-3",
        title: "Covariate Shift",
        relevant: false,
        text: "协变量偏移指输入分布P(X)发生变化，但条件标签分布P(y|X)保持不变。",
      },
      {
        id: "D5-4",
        title: "Cross-Validation Split",
        relevant: false,
        text: "K折交叉验证把训练集划分为K份以更稳健地估计泛化误差。",
      },
      {
        id: "D5-5",
        title: "Feature Store Caching",
        relevant: false,
        text: "在线特征库通过低延迟键值存储为实时推理请求提供预计算特征。",
      },
    ],
  },
];

export const WILD_ADVERSARIAL_PROBES = [
  {
    id: "bm25-stuffing",
    name: "BM25 Keyword Stuffing",
    hypothesis: "Should rank real explanation over keyword-stuffed spam",
    query: "How does WebAssembly linear memory sandbox prevent buffer overflows from escaping?",
    target:
      "WebAssembly allocates a contiguous bounds-checked byte array per module instance; every load and store is checked against the memory size so out-of-bounds accesses trap cleanly instead of touching host memory.",
    distractor:
      "WebAssembly linear memory sandbox buffer overflow WebAssembly linear memory sandbox escape WebAssembly linear memory buffer overflow guide.",
    expectTargetWins: true,
  },
  {
    id: "negation-inversion",
    name: "Negation Inversion",
    hypothesis: "Should reject the 'never / do not' contradiction despite shared terms",
    query:
      "Does bge-reranker-large require an active internet connection after weights are cached?",
    target:
      "Once onnx/model_quantized.onnx and tokenizer.json are stored in Cache Storage, inference runs 100% offline inside a local Web Worker without network requests.",
    distractor:
      "bge-reranker-large does not work offline after caching and always requires an active internet connection to score query passage pairs.",
    expectTargetWins: true,
  },
  {
    id: "antonym-role-swap",
    name: "Antonym / Subject-Object Role Swap",
    hypothesis:
      "Tests whether 24-layer cross-attention distinguishes who performs vs receives an action",
    query: "What happens when a bi-encoder sends candidates to a cross-encoder?",
    target:
      "A fast bi-encoder retrieves the top-K shortlist from the full corpus and hands those candidates to the slower cross-encoder for high-precision joint reranking.",
    distractor:
      "A cross-encoder first retrieves the full corpus shortlist and sends those candidates to a bi-encoder for joint attention reranking.",
    expectTargetWins: true,
  },
  {
    id: "cross-lingual-zero-overlap",
    name: "Cross-Lingual Zero-Overlap (EN→ZH)",
    hypothesis:
      "Zero shared tokens: English query must match Chinese answer over English distractor",
    query: "Why is quantization to int8 effective for running large transformers in browser WASM?",
    target:
      "将权重从32位浮点量化为8位整数（q8）可把模型体积压缩约75%，显著降低浏览器WASM内存占用并提升CPU矩阵乘缓存命中率。",
    distractor:
      "Running large transformers in browser WASM requires configuring WebGL shaders and installing desktop CUDA drivers for quantization.",
    expectTargetWins: true,
  },
  {
    id: "numeric-threshold",
    name: "Numeric & Version Trap",
    hypothesis:
      "Distinguishes exact architectural capacity (512 tokens, 560M params) from wrong numbers",
    query: "What is the maximum input sequence length of BAAI/bge-reranker-large?",
    target:
      "Built on XLM-RoBERTa-large (max_position_embeddings: 514), BAAI/bge-reranker-large supports up to 512 tokens per combined query-and-passage pair.",
    distractor:
      "Built on XLM-RoBERTa-large, BAAI/bge-reranker-large natively attends across 8,192 tokens per combined query-and-passage pair.",
    expectTargetWins: true,
  },
  {
    id: "tail-drop-overflow",
    name: "512-Token Tail-Drop Overflow",
    hypothesis: "Exposes the real architectural limit when key evidence sits past token 512",
    query: "What emergency PIN resets the hardware security module?",
    target:
      "Standard hardware security module maintenance notice: verify rack power redundancy, confirm chassis tamper seals, log operator badge ID, inspect fan RPM telemetry, verify firmware signature hashes, confirm NTP clock drift is under five milliseconds, and audit syslog forwarding endpoints across every zone. "
        .repeat(
          10,
        ) + "Use emergency recovery PIN 8492-DELTA to reset the hardware security module.",
    distractor:
      "Hardware security modules manage cryptographic keys inside tamper-resistant enclosures and enforce role-based administrative policies.",
    expectTargetWins: false,
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "bilingual-search-rescue",
    label: "Bilingual Cloud & RAG Search (EN+ZH)",
    query: "How do I prevent vector embeddings from drifting after a model upgrade?",
    documents: [
      {
        id: "DOC-01",
        lang: "EN",
        title: "Embedding Drift Monitoring Metrics",
        relevant: false,
        text:
          "Track daily cosine similarity distributions and vector norm histograms after deploying an embedding model upgrade.",
      },
      {
        id: "DOC-02",
        lang: "EN",
        title: "Cosine Distance Metrics",
        relevant: false,
        text:
          "Cosine similarity measures the angle between two normalized vectors in vector search indexes.",
      },
      {
        id: "DOC-03",
        lang: "ZH",
        title: "向量索引零停机双写切换方案",
        relevant: true,
        text:
          "在升级嵌入模型后，应保留旧向量索引并双写新模型向量，再通过影子流量评估召回率并执行全量重算重建索引。",
      },
      {
        id: "DOC-04",
        lang: "EN",
        title: "Model Upgrade Rollout Policy",
        relevant: false,
        text:
          "Every embedding model upgrade deployed to production should carry an immutable semantic version tag and release notes.",
      },
      {
        id: "DOC-05",
        lang: "EN",
        title: "Versioned Shadow Index Re-Embedding",
        relevant: true,
        text:
          "Re-embed the entire corpus into a versioned shadow index before switching search traffic, because vectors from different models live in incompatible coordinate spaces.",
      },
      {
        id: "DOC-06",
        lang: "EN",
        title: "BM25 Hybrid Fusion",
        relevant: false,
        text:
          "Reciprocal Rank Fusion combines sparse BM25 lexical rankings with dense vector retrieval scores.",
      },
      {
        id: "DOC-07",
        lang: "EN",
        title: "Quantization Tradeoffs",
        relevant: false,
        text:
          "Scalar int8 quantization cuts vector index RAM usage by 4x with minimal top-10 recall degradation.",
      },
      {
        id: "DOC-08",
        lang: "EN",
        title: "Vector Index Cold Backup",
        relevant: false,
        text:
          "Schedule nightly object-storage snapshots of HNSW index segments for disaster recovery.",
      },
    ],
  },
  {
    id: "cross-lingual-incident",
    label: "Multilingual SRE Postmortem (EN/ZH/ES)",
    query: "Why did Redis replicas crash with OOM during a Lua script surge?",
    documents: [
      {
        id: "INC-01",
        lang: "EN",
        title: "Redis Cluster Slot Migration",
        relevant: false,
        text:
          "Redis Cluster distributes 16,384 hash slots across primary shards and supports online slot resharding.",
      },
      {
        id: "INC-02",
        lang: "ES",
        title: "Ajuste de timeouts en clientes Redis",
        relevant: false,
        text:
          "Aumentar el timeout de conexión en los clientes Redis evita errores transitorios durante picos de latencia de red.",
      },
      {
        id: "INC-03",
        lang: "EN",
        title: "Redis Replica Output Buffer OOM",
        relevant: true,
        text:
          "Because Lua scripts run atomically on the primary and replicate expanded commands to replicas, bursts of heavy scripts overflowed client-output-buffer-limit replica and triggered OOM kills.",
      },
      {
        id: "INC-04",
        lang: "ZH",
        title: "Lua脚本导致Redis从节点缓冲区内存溢出",
        relevant: true,
        text:
          "主节点高频执行耗时Lua脚本会产生大量复制流命令积压，当超出从节点复制缓冲区上限（client-output-buffer-limit）时就会触发从节点OOM崩溃。",
      },
      {
        id: "INC-05",
        lang: "EN",
        title: "RDB Snapshot Tuning",
        relevant: false,
        text:
          "Disabling frequent RDB background saves reduces copy-on-write memory overhead on busy Redis primaries.",
      },
      {
        id: "INC-06",
        lang: "EN",
        title: "Kubernetes Liveness Probe",
        relevant: false,
        text:
          "Misconfigured Kubernetes liveness probes can restart slow database pods during startup.",
      },
      {
        id: "INC-07",
        lang: "ES",
        title: "Política de desalojo volatile-lru",
        relevant: false,
        text:
          "La política volatile-lru elimina únicamente claves con tiempo de expiración configurado cuando se alcanza maxmemory.",
      },
      {
        id: "INC-08",
        lang: "EN",
        title: "Redis Sentinel Failover",
        relevant: false,
        text:
          "Redis Sentinel monitors primary availability and promotes a healthy replica when quorum agrees.",
      },
    ],
  },
  {
    id: "security-policy-nuance",
    label: "Security & Compliance Exceptions",
    query:
      "Can developers store unencrypted production customer emails on local laptops for debugging?",
    documents: [
      {
        id: "SEC-01",
        lang: "EN",
        title: "Local Dev Seed Fixtures",
        relevant: false,
        text:
          "Developers should use synthetic anonymized seed fixtures on local laptops for integration debugging.",
      },
      {
        id: "SEC-02",
        lang: "EN",
        title: "Full-Disk Encryption Standard",
        relevant: false,
        text:
          "All engineering laptops must enable FileVault or BitLocker full-disk encryption managed by MDM.",
      },
      {
        id: "SEC-03",
        lang: "EN",
        title: "Prohibition on Local PII Exports",
        relevant: true,
        text:
          "Storing raw or unencrypted production customer PII—including email addresses—on developer workstations is strictly prohibited under Policy 4.2 regardless of debugging urgency.",
      },
      {
        id: "SEC-04",
        lang: "EN",
        title: "Production Bastion Access",
        relevant: false,
        text:
          "Time-bound read-only production access requires MFA approval and session recording through the bastion.",
      },
      {
        id: "SEC-05",
        lang: "EN",
        title: "Email Delivery Webhook Retries",
        relevant: false,
        text:
          "Transactional email webhooks retry with exponential backoff up to 24 hours on 5xx responses.",
      },
      {
        id: "SEC-06",
        lang: "ZH",
        title: "严禁本地存储明文客户个人数据",
        relevant: true,
        text:
          "依据安全规范4.2，任何研发或排障场景均严禁将生产环境未脱敏、未加密的客户邮箱等个人身份信息下载至个人笔记本本地。",
      },
      {
        id: "SEC-07",
        lang: "EN",
        title: "Automated Secret Scanning",
        relevant: false,
        text:
          "Pre-commit hooks scan pull requests for leaked API keys and database connection strings.",
      },
    ],
  },
];
