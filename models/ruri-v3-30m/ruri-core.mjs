// Pure, browser-free math, Ruri v3 1+3 task prefix helpers, Japanese script analysis,
// masked mean pooling, L2 normalization, retrieval ranking/margins, corpus parsing,
// OWASP formula-safe CSV/JSON exports, and curated presets for cl-nagoya/ruri-v3-30m.
//
// Grounded contract (verified via HF ?blobs=true, config.json, 1_Pooling/config.json, README.md):
//   Upstream: cl-nagoya/ruri-v3-30m (Apache-2.0, 37M params total / 10M w/o embeddings, ModernBertModel)
//   ONNX:     onnx-community/ruri-v3-30m-ONNX (onnx/model_quantized.onnx q8: 37,048,575 B + config.json 1,183 B)
//   Tokenizer:cl-nagoya/ruri-v3-30m SentencePiece (tokenizer.json 6,724,873 B + tokenizer_config.json 3,779 B)
//   Total first-visit transfer: 43,778,410 B = 43.78 MB decimal
//   Architecture: hidden_size=256, num_hidden_layers=10, num_attention_heads=4, intermediate_size=1024,
//     vocab_size=102400, max_position_embeddings=8192, local_attention=128, global_attn_every_n_layers=3,
//     local_rope_theta=10000.0, global_rope_theta=160000.0
//   Pooling: mean over token embeddings + L2 normalization -> [N, 256] unit float32 vectors
//   1+3 Task Prefixes: "" (bare STS), "トピック: ", "検索クエリ: ", "検索文書: "

export const UPSTREAM_MODEL = "cl-nagoya/ruri-v3-30m";
export const ONNX_REPO = "onnx-community/ruri-v3-30m-ONNX";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const CATALOGUE_TASK = "sentence-similarity";
export const PIPELINE_TASK = "feature-extraction";
export const LICENSE_ID = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE =
  "ModernBertModel (ModernBERT-Ja, 10 layers, 4 heads, RoPE local/global)";
export const POOLING = "mean";
export const EMBEDDING_DIM = 256;
export const NUM_LAYERS = 10;
export const NUM_HEADS = 4;
export const INTERMEDIATE_SIZE = 1024;
export const VOCAB_SIZE = 102400;
export const MAX_CONTEXT_TOKENS = 8192;
export const LOCAL_ATTENTION_WINDOW = 128;
export const GLOBAL_ATTN_EVERY_N_LAYERS = 3;
export const PARAM_COUNT_M = 37;
export const NON_EMB_PARAM_COUNT_M = 10;
export const DEFAULT_CONTEXT_CAP = 2048;
export const CLIP_BASELINE_TOKENS = 128;
export const CONTEXT_CAP_OPTIONS = [128, 512, 1024, 2048, 4096];
export const WASM_DTYPE = "q8";
export const ONNX_MODEL_BYTES = 37_048_575;
export const ONNX_CONFIG_BYTES = 1_183;
export const TOKENIZER_JSON_BYTES = 6_724_873;
export const TOKENIZER_CONFIG_BYTES = 3_779;
export const TOTAL_DOWNLOAD_BYTES = ONNX_MODEL_BYTES + ONNX_CONFIG_BYTES + TOKENIZER_JSON_BYTES +
  TOKENIZER_CONFIG_BYTES;
export const MODEL_SIZE_MB = 43.78;
export const ONNX_SIZE_MB = 37.05;

export const JMTEB_SCORES = Object.freeze({
  average: 74.51,
  retrieval: 78.08,
  sts: 82.48,
  classification: 74.80,
  reranking: 93.00,
  clustering: 52.12,
  pairClassification: 62.40,
});

// Stage 2 Multi-Model partner (reusing ../opus-mt-ja-en/worker.js)
export const STAGE2_UPSTREAM = "Helsinki-NLP/opus-mt-ja-en";
export const STAGE2_MODEL = "Xenova/opus-mt-ja-en";
export const STAGE2_TASK = "translation";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 108.71;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_MULTI_MB = 152.49;

export const RURI_PREFIXES = Object.freeze({
  bare: "",
  topic: "トピック: ",
  query: "検索クエリ: ",
  document: "検索文書: ",
});

export const RURI_PREFIX_LIST = Object.freeze([
  { id: "query", prefix: RURI_PREFIXES.query, label: "検索クエリ: (Query)" },
  { id: "document", prefix: RURI_PREFIXES.document, label: "検索文書: (Document)" },
  { id: "topic", prefix: RURI_PREFIXES.topic, label: "トピック: (Topic / Classification)" },
  { id: "bare", prefix: RURI_PREFIXES.bare, label: 'Bare "" (General STS)' },
]);

/** Remove any leading Ruri v3 task prefix so prefixes are never doubled. */
export function stripRuriPrefix(text) {
  return String(text ?? "")
    .trim()
    .replace(/^(?:検索クエリ|検索文書|トピック|クエリ|文書|passage|query)\s*[:：]\s*/i, "")
    .trim();
}

/** Apply a named Ruri v3 prefix ("query" | "document" | "topic" | "bare") idempotently. */
export function formatRuriText(text, mode = "bare") {
  const clean = stripRuriPrefix(text);
  if (!clean) return "";
  const prefix = RURI_PREFIXES[mode] ?? "";
  return prefix ? `${prefix}${clean}` : clean;
}

/** Count non-finite values (NaN / Infinity) in an array or typed array. */
export function countNonFinite(vec) {
  let bad = 0;
  if (!vec) return 0;
  for (let i = 0; i < vec.length; i++) {
    if (!Number.isFinite(vec[i])) bad += 1;
  }
  return bad;
}

/** Compute Euclidean L2 norm of a numeric vector. */
export function l2Norm(vec) {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]) || 0;
    sum += v * v;
  }
  return Math.sqrt(sum);
}

/** Return unit-length L2-normalized Float32Array copy plus the pre-normalization norm. */
export function l2Normalize(vec) {
  const n = vec.length;
  const out = new Float32Array(n);
  const norm = l2Norm(vec);
  if (norm <= 0 || !Number.isFinite(norm)) {
    return { vector: out, norm: 0 };
  }
  for (let i = 0; i < n; i++) {
    out[i] = (Number(vec[i]) || 0) / norm;
  }
  return { vector: out, norm };
}

/**
 * Masked mean pooling over a [1, T, D] hidden-state tensor + L2 normalization.
 * Counts non-finite hidden-state/pooled elements before l2Normalize zeroes them.
 * Matches cl-nagoya/ruri-v3-30m 1_Pooling/config.json (pooling_mode_mean_tokens: true).
 */
export function meanPoolHidden(data, dims, mask = null) {
  const T = dims[dims.length - 2];
  const D = dims[dims.length - 1];
  const acc = new Float64Array(D);
  let count = 0;
  let rawNanCount = 0;
  for (let t = 0; t < T; t++) {
    const m = mask ? Number(mask[t]) : 1;
    if (!m) continue;
    count += 1;
    const base = t * D;
    for (let k = 0; k < D; k++) {
      const val = Number(data[base + k]);
      if (!Number.isFinite(val)) rawNanCount += 1;
      acc[k] += val;
    }
  }
  const denom = Math.max(1, count);
  const pooled = new Float32Array(D);
  for (let k = 0; k < D; k++) pooled[k] = acc[k] / denom;
  const nanCount = Math.max(rawNanCount, countNonFinite(pooled));
  const { vector, norm } = l2Normalize(pooled);
  return { pooled, norm, vector, tokens: count, nanCount };
}

/** Compute cosine similarity between two equal-length vectors, clamped to [-1, 1]. */
export function cosineSimilarity(a, b) {
  const n = Math.min(a.length, b.length);
  if (n === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < n; i++) {
    const x = Number(a[i]) || 0;
    const y = Number(b[i]) || 0;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  if (denom <= 0 || !Number.isFinite(denom)) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

/** Compute symmetric N x N pairwise cosine similarity matrix. */
export function cosineMatrix(vectors) {
  const n = vectors.length;
  const mat = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    mat[i][i] = 1;
    for (let j = i + 1; j < n; j++) {
      const c = cosineSimilarity(vectors[i], vectors[j]);
      mat[i][j] = c;
      mat[j][i] = c;
    }
  }
  return mat;
}

/** Summarize an embedding vector with L2 norm, min/max, NaN count, and top magnitude dims. */
export function summarizeVector(vec, topN = 6) {
  const n = vec?.length ?? 0;
  let min = Infinity;
  let max = -Infinity;
  let nanCount = 0;
  const entries = [];
  for (let i = 0; i < n; i++) {
    const v = Number(vec[i]);
    if (!Number.isFinite(v)) {
      nanCount += 1;
      continue;
    }
    if (v < min) min = v;
    if (v > max) max = v;
    entries.push({ index: i, value: v, abs: Math.abs(v) });
  }
  entries.sort((a, b) => b.abs - a.abs);
  return {
    dim: n,
    l2: l2Norm(vec || []),
    min: Number.isFinite(min) ? min : 0,
    max: Number.isFinite(max) ? max : 0,
    nanCount,
    topDims: entries.slice(0, topN).map(({ index, value }) => ({ index, value })),
  };
}

/** Rank candidate documents against a query vector by cosine similarity descending. */
export function rankByQuery(queryVec, docVecs, items = []) {
  return docVecs
    .map((vec, index) => ({
      index,
      score: cosineSimilarity(queryVec, vec),
      item: items[index] ?? { id: `D${index + 1}`, text: "" },
    }))
    .sort((a, b) => b.score - a.score)
    .map((row, rank) => ({ ...row, rank: rank + 1 }));
}

/** Compute retrieval margin: best relevant cosine minus best non-relevant cosine. */
export function computeRetrievalMargin(ranked, relevantIndices = null) {
  if (!ranked.length) return { bestPos: 0, bestNeg: 0, margin: 0, top1Relevant: false };
  const relSet = new Set(
    Array.isArray(relevantIndices) && relevantIndices.length ? relevantIndices : [0],
  );
  const pos = ranked.filter((r) => relSet.has(r.index));
  const neg = ranked.filter((r) => !relSet.has(r.index));
  const bestPos = pos.length ? pos[0].score : ranked[0].score;
  const bestNeg = neg.length ? neg[0].score : ranked.at(-1).score;
  return {
    bestPos,
    bestNeg,
    margin: bestPos - bestNeg,
    top1Relevant: relSet.has(ranked[0].index),
  };
}

/** Default relevant indices for small ablation passages (single index for N<=2). */
export function defaultRelevantIndices(nDocs) {
  return nDocs <= 2 ? [0] : [0, 1];
}

/** Analyze Japanese script character composition (Kanji, Hiragana, Katakana, ASCII, other). */
export function analyzeJapaneseText(text) {
  const str = String(text ?? "");
  let kanji = 0;
  let hiragana = 0;
  let katakana = 0;
  let ascii = 0;
  let other = 0;
  for (const ch of str) {
    if (/[\u4E00-\u9FFF\u3400-\u4DBF々]/.test(ch)) kanji += 1;
    else if (/[\u3040-\u309F]/.test(ch)) hiragana += 1;
    else if (/[\u30A0-\u30FF]/.test(ch)) katakana += 1;
    else if (/[A-Za-z0-9]/.test(ch)) ascii += 1;
    else if (!/\s/.test(ch)) other += 1;
  }
  const totalChars = [...str].length;
  const nonSpaceChars = kanji + hiragana + katakana + ascii + other;
  let scriptHint = "Mixed";
  if (nonSpaceChars === 0) scriptHint = "Empty";
  else if (kanji === 0 && katakana === 0 && hiragana > 0) scriptHint = "Hiragana-only";
  else if (kanji === 0 && hiragana === 0 && katakana > 0) scriptHint = "Katakana-only";
  else if (kanji + hiragana + katakana === 0 && ascii > 0) scriptHint = "Latin / ASCII";
  else if (kanji > 0 && hiragana > 0 && katakana > 0) scriptHint = "Kanji + Hiragana + Katakana";
  else if (kanji > 0 && hiragana > 0) scriptHint = "Kanji + Hiragana";
  return {
    totalChars,
    nonSpaceChars,
    kanji,
    hiragana,
    katakana,
    ascii,
    other,
    scriptHint,
  };
}

/** Classify a decoded SentencePiece token piece by dominant script or special marker. */
export function classifyTokenScript(piece) {
  const raw = String(piece ?? "");
  if (raw === "<s>" || raw === "</s>" || raw === "<pad>" || raw === "<cls>" || raw === "<sep>") {
    return "special";
  }
  const clean = raw.replace(/^▁+/, "").trim();
  if (!clean) return "space";
  if (/[\u4E00-\u9FFF\u3400-\u4DBF々]/.test(clean)) return "kanji";
  if (/[\u3040-\u309F]/.test(clean)) return "hiragana";
  if (/[\u30A0-\u30FF]/.test(clean)) return "katakana";
  if (/[A-Za-z0-9]/.test(clean)) return "ascii";
  return "punct";
}

/** Summarize SentencePiece token pieces and fertility (tokens per non-space char). */
export function summarizeTokens(text, tokens = []) {
  const counts = { special: 0, kanji: 0, hiragana: 0, katakana: 0, ascii: 0, punct: 0, space: 0 };
  for (const t of tokens) {
    const k = t.script || classifyTokenScript(t.piece);
    counts[k] = (counts[k] || 0) + 1;
  }
  const nonSpecial = tokens.length - counts.special;
  const stats = analyzeJapaneseText(text);
  const fertility = stats.nonSpaceChars > 0 ? nonSpecial / stats.nonSpaceChars : 0;
  return {
    totalTokens: tokens.length,
    contentTokens: nonSpecial,
    chars: stats.nonSpaceChars,
    fertility,
    counts,
    scriptHint: stats.scriptHint,
  };
}

/** Parse RFC 4180 CSV text into rows of cells. */
export function parseCsv(text) {
  const input = String(text ?? "").replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;
  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (inQuotes) {
      if (ch === '"') {
        if (input[i + 1] === '"') {
          cell += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\n") {
      row.push(cell);
      if (row.some((c) => c.trim().length > 0)) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    if (row.some((c) => c.trim().length > 0)) rows.push(row);
  }
  return rows;
}

/**
 * Parse uploaded .txt, .md, .csv, or .json content into corpus document records
 * [{ id, title, text, category? }]. Throws on malformed JSON or empty input.
 */
export function parseCorpusFile(rawText, filename = "upload.txt", { maxDocs = 24 } = {}) {
  const ext = String(filename || "").toLowerCase().split(".").pop();
  const text = String(rawText ?? "").trim();
  if (!text) return [];

  if (ext === "json") {
    const parsed = JSON.parse(text);
    const arr = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.documents)
      ? parsed.documents
      : Array.isArray(parsed?.passages)
      ? parsed.passages
      : null;
    if (!arr) {
      throw new Error("JSON upload must be an array or an object with a documents/passages array.");
    }
    return arr
      .slice(0, maxDocs)
      .map((entry, idx) => {
        if (typeof entry === "string") {
          return {
            id: `DOC-${idx + 1}`,
            title: entry.trim().slice(0, 48) || `Document ${idx + 1}`,
            text: entry.trim(),
            category: "Uploaded",
          };
        }
        const body = String(entry?.text ?? entry?.content ?? entry?.body ?? "").trim();
        return {
          id: String(entry?.id || `DOC-${idx + 1}`),
          title: String(entry?.title || body.slice(0, 48) || `Document ${idx + 1}`),
          text: body,
          category: String(entry?.category || "Uploaded"),
        };
      })
      .filter((d) => d.text.length > 0);
  }

  if (ext === "csv") {
    const rows = parseCsv(text);
    if (rows.length === 0) return [];
    const header = rows[0].map((h) => h.trim().toLowerCase());
    const hasHeader = header.some((h) =>
      ["text", "content", "body", "document", "title", "id"].includes(h)
    );
    const dataRows = hasHeader ? rows.slice(1) : rows;
    const textCol = hasHeader
      ? Math.max(
        0,
        header.findIndex((h) => ["text", "content", "body", "document", "passage"].includes(h)),
      )
      : (rows[0].length > 1 ? 1 : 0);
    const titleCol = hasHeader
      ? header.findIndex((h) => ["title", "name", "subject"].includes(h))
      : -1;
    const idCol = hasHeader ? header.findIndex((h) => h === "id") : -1;
    return dataRows
      .slice(0, maxDocs)
      .map((cols, idx) => {
        const body = String(cols[textCol] ?? cols[0] ?? "").trim();
        const title = titleCol >= 0 && cols[titleCol]
          ? cols[titleCol].trim()
          : body.slice(0, 48) || `Row ${idx + 1}`;
        const id = idCol >= 0 && cols[idCol] ? cols[idCol].trim() : `CSV-${idx + 1}`;
        return { id, title, text: body, category: "CSV Upload" };
      })
      .filter((d) => d.text.length > 0);
  }

  if (ext === "md") {
    const sections = text.split(/(?=^#{1,3}\s+)/m).map((s) => s.trim()).filter(Boolean);
    const blocks = sections.length > 1
      ? sections
      : text.split(/\n{2,}/).map((s) => s.trim()).filter(Boolean);
    return blocks.slice(0, maxDocs).map((sec, idx) => {
      const lines = sec.split("\n");
      const heading = lines[0].startsWith("#")
        ? lines[0].replace(/^#+\s*/, "").trim()
        : lines[0].slice(0, 48).trim();
      return {
        id: `MD-${idx + 1}`,
        title: heading || `Section ${idx + 1}`,
        text: sec,
        category: "Markdown",
      };
    });
  }

  // Default .txt: split on --- separator or double newlines, else treat as 1 document
  const byRule = text.split(/^\s*-{3,}\s*$/m).map((s) => s.trim()).filter(Boolean);
  const chunks = byRule.length > 1
    ? byRule
    : text.split(/\n{2,}/).map((s) => s.trim()).filter((s) => s.length >= 4);
  const list = chunks.length > 0 ? chunks : [text];
  const baseName = String(filename || "upload").replace(/\.[^.]+$/, "");
  return list.slice(0, maxDocs).map((chunk, idx) => ({
    id: `TXT-${idx + 1}`,
    title: list.length === 1 ? baseName : chunk.split("\n")[0].slice(0, 48),
    text: chunk,
    category: "Text Upload",
  }));
}

/** OWASP CWE-1236 formula-safe RFC 4180 CSV cell escaping. */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^\s*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/** Format an array of row objects into a formula-safe RFC 4180 CSV string. */
export function formatExportCsv(rows, columns) {
  const header = columns.map(escapeCsvCell).join(",");
  const lines = rows.map((row) => columns.map((col) => escapeCsvCell(row[col])).join(","));
  return `${[header, ...lines].join("\r\n")}\r\n`;
}

/** Format a JSON export payload including grounded upstreamModel provenance. */
export function formatExportJson(payload) {
  return `${
    JSON.stringify(
      {
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        license: LICENSE_SPDX,
        architecture: ARCHITECTURE,
        dim: EMBEDDING_DIM,
        dtype: WASM_DTYPE,
        modelSizeMB: MODEL_SIZE_MB,
        prefixes: RURI_PREFIXES,
        ...payload,
      },
      null,
      2,
    )
  }\n`;
}

// ── Curated Japanese & Bilingual Presets for All 5 Routes ───────────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "ruri-card-example",
    label: "Official Ruri Card (瑠璃色 / サーファー)",
    queryMode: "query",
    docMode: "document",
    query: "瑠璃色はどんな色？",
    documents: [
      {
        id: "D1",
        title: "瑠璃色の定義 (Wikipedia)",
        relevant: true,
        text:
          "瑠璃色（るりいろ）は、紫みを帯びた濃い青。名は、半貴石の瑠璃（ラピスラズリ、英: lapis lazuli）による。JIS慣用色名では「こい紫みの青」（略号 dp-pB）と定義している。",
      },
      {
        id: "D2",
        title: "川辺のサーファー (1)",
        relevant: false,
        text: "川べりでサーフボードを持った人たちがいます。",
      },
      {
        id: "D3",
        title: "川辺のサーファー (2)",
        relevant: false,
        text: "サーファーたちが川べりに立っています。",
      },
      {
        id: "D4",
        title: "トピック見出し",
        relevant: false,
        text: "瑠璃色のサーファーが夕暮れの海岸を歩いている。",
      },
    ],
  },
  {
    id: "web-ai-wasm",
    label: "Browser WASM & WebGPU Engineering",
    queryMode: "query",
    docMode: "document",
    query: "ブラウザ上で外部サーバーに送信せず日本語ベクトル検索を動かす利点は？",
    documents: [
      {
        id: "D1",
        title: "ローカル推論とプライバシー",
        relevant: true,
        text:
          "WebAssemblyとONNX Runtime Webを使えば、顧客の機密文書をサーバーにアップロードせずにブラウザ内で埋め込み生成と類似検索を完結できる。",
      },
      {
        id: "D2",
        title: "オフライン動作とレイテンシ",
        relevant: true,
        text:
          "一度Cache Storageにモデルを保存すると、ネットワーク遮断時でも37MB級の軽量埋め込みモデルが数十ミリ秒で応答する。",
      },
      {
        id: "D3",
        title: "新幹線グリーン車予約",
        relevant: false,
        text:
          "東海道新幹線の指定席予約は出発時刻の1か月前午前10時からオンライン窓口で受け付けています。",
      },
      {
        id: "D4",
        title: "抹茶スイーツのレシピ",
        relevant: false,
        text:
          "宇治抹茶と生クリームを混ぜて冷やすだけで、濃厚な抹茶ティラミスが家庭で簡単に作れます。",
      },
    ],
  },
  {
    id: "kyoto-travel",
    label: "Kyoto Transit & IC Cards (Bilingual)",
    queryMode: "query",
    docMode: "document",
    query: "京都駅から嵐山まで電車で一番早く行く方法は？",
    documents: [
      {
        id: "D1",
        title: "JR嵯峨野線快速",
        relevant: true,
        text:
          "京都駅からJR嵯峨野線（山陰本線）に乗車すると、快速で約16分で嵯峨嵐山駅に到着します。ICOCAやSuicaもそのまま利用できます。",
      },
      {
        id: "D2",
        title: "嵐電（京福電気鉄道）",
        relevant: false,
        text:
          "嵐電は四条大宮駅から嵐山を結ぶ路面電車で、沿線には龍安寺や仁和寺などの世界遺産が点在しています。",
      },
      {
        id: "D3",
        title: "English Summary: Kyoto Transit",
        relevant: true,
        text:
          "Take the JR Sagano Line rapid train from Kyoto Station directly to Saga-Arashiyama Station in roughly 16 minutes using a standard IC transit card.",
      },
      {
        id: "D4",
        title: "東京スカイツリー展望台",
        relevant: false,
        text:
          "東京スカイツリーの天望デッキは地上350メートルに位置し、晴れた日には富士山まで一望できます。",
      },
    ],
  },
]);

export const BASICS_LONG_PASSAGES = Object.freeze({
  query: "プライバシー保護のためブラウザのローカル端末からデータを一切外部送信しない仕組みは？",
  documents: [
    {
      id: "L1",
      title: "共通規約 + 末尾にローカル推論条項 (Target past 128 tok)",
      relevant: true,
      text:
        "第1章 総則および適用範囲。本標準仕様書は、企業向けWebアプリケーションにおけるUI応答性、キャッシュ設計、アクセシビリティ基準、キーボード操作、ダークモード配色、および状態遷移の監査手順を統一的に定義するものである。すべての開発チームは公開前にWCAG AAのコントラスト要件と44ピクセル以上のタップ領域を確認し、エラー表示をコンソールだけでなく画面上のステータス領域へ明示しなければならない。さらに、アプリケーションは初期化処理において設定ファイルとUIシェルを先に描画し、重い計算処理はメインスレッドを遮断しないように分離して実装することが求められる。" +
        "第2章 セキュリティおよびローカル完結処理。本システムの検索エンジンはすべての埋め込み計算をユーザーのブラウザ内Web Workerで実行し、入力された機密テキストやファイル内容を外部クラウドAPIへ一切送信しないゼロ送信アーキテクチャを採用している。",
    },
    {
      id: "L2",
      title: "共通規約 + 末尾にクラウド送信条項 (Distractor past 128 tok)",
      relevant: false,
      text:
        "第1章 総則および適用範囲。本標準仕様書は、企業向けWebアプリケーションにおけるUI応答性、キャッシュ設計、アクセシビリティ基準、キーボード操作、ダークモード配色、および状態遷移の監査手順を統一的に定義するものである。すべての開発チームは公開前にWCAG AAのコントラスト要件と44ピクセル以上のタップ領域を確認し、エラー表示をコンソールだけでなく画面上のステータス領域へ明示しなければならない。さらに、アプリケーションは初期化処理において設定ファイルとUIシェルを先に描画し、重い計算処理はメインスレッドを遮断しないように分離して実装することが求められる。" +
        "第2章 クラウド連携および請求処理。本システムの課金バッチは毎月末に東京リージョンの管理サーバーへ集計ログを送信し、請求書PDFを生成して経理担当者のメールアドレスへ自動配信する。",
    },
    {
      id: "L3",
      title: "短文対照: ローカルキャッシュ設計",
      relevant: false,
      text:
        "Service WorkerはHTMLとCSSのアプリシェルのみをキャッシュし、モデルの重複保存を避けます。",
    },
  ],
});

export const TOKENIZATION_SAMPLES = Object.freeze([
  {
    id: "mixed-ja",
    label: "漢字・ひらがな・カタカナ混在",
    text: "検索クエリ: 最新のブラウザで日本語埋め込みモデルRuri-v3を実行する。",
  },
  {
    id: "kanji-compound",
    label: "学術・技術複合語 (ModernBERT-Ja)",
    text: "検索文書: 名古屋大学が公開したSentencePiece語彙102,400語の対照学習エンコーダ。",
  },
  {
    id: "kana-heavy",
    label: "ひらがな・外来語カタカナ文",
    text: "トピック: オンラインショッピングのクレジットカードけっさいエラーについて",
  },
]);

export const PRACTICAL_CORPUS_PRESETS = Object.freeze([
  {
    id: "ja-engineering-kb",
    label: "Japanese Web & AI Engineering KB (10 docs)",
    defaultQuery: "Web Workerで推論を実行してUIのフリーズを防ぐ設計は？",
    documents: [
      {
        id: "KB-01",
        title: "Web Worker オフスレッド推論",
        category: "Performance",
        relevant: true,
        text:
          "ONNX Runtime Webの計算を専用Web Workerへ分離し、FIFOキューで直列実行することで、推論中もボタン操作やスクロールのINPを低く保てます。",
      },
      {
        id: "KB-02",
        title: "Service Worker キャッシュ分離原則",
        category: "Storage",
        relevant: false,
        text:
          "Transformers.js自身がtransformers-cacheを管理するため、Service Worker側でモデルバイナリを二重保存するとストレージ上限による強制削除を招きます。",
      },
      {
        id: "KB-03",
        title: "ModernBERT 交互アテンション",
        category: "Architecture",
        relevant: false,
        text:
          "ModernBERTは3層ごとにグローバルRoPEアテンション（theta=160000）を配置し、残りの層を128トークンの局所ウィンドウに限定して8192長文を高速処理します。",
      },
      {
        id: "KB-04",
        title: "Ruri v3 の 1+3 タスク接頭辞",
        category: "Retrieval",
        relevant: false,
        text:
          "Ruri v3は検索クエリに「検索クエリ: 」、検索対象文書に「検索文書: 」、分類やクラスタリングに「トピック: 」、通常の意味類似度には接頭辞なしを使い分けます。",
      },
      {
        id: "KB-05",
        title: "CSV 数式インジェクション対策 (OWASP)",
        category: "Security",
        relevant: false,
        text:
          "表計算ソフト向けCSV出力では、先頭が = や + や - や @ で始まるセルにシングルクォートを前置して数式実行を無害化します。",
      },
      {
        id: "KB-06",
        title: "WCAG AA 配色とダークモード",
        category: "Accessibility",
        relevant: false,
        text:
          "すべてのテキストと背景のコントラスト比は4.5:1以上を確保し、ボタンやリンクなど操作要素のタップ領域は44×44ピクセル以上を維持します。",
      },
      {
        id: "KB-07",
        title: "IME 変換確定時の Enter 誤送信防止",
        category: "Forms",
        relevant: false,
        text:
          "日本語入力の漢字変換確定で押されたEnterキーを送信と誤認しないよう、keydownイベントで !e.isComposing を必ず確認します。",
      },
      {
        id: "KB-08",
        title: "エポック番号による安全なメモリ解放",
        category: "Lifecycle",
        relevant: false,
        text:
          "Release押下時にdisposeEpochとloadEpochを同期的にインクリメントし、進行中の古い非同期処理が後からエラーバナーを表示しないよう抑制します。",
      },
      {
        id: "KB-09",
        title: "SentencePiece 102,400語彙トークナイザ",
        category: "Tokenization",
        relevant: false,
        text:
          "Ruri v3はMeCabやSudachiなどの外部形態素解析器を必要とせず、単一のSentencePieceモデルだけで日本語と英語を直接サブワード分割できます。",
      },
      {
        id: "KB-10",
        title: "scheduler.yield によるメインスレッド分割",
        category: "Performance",
        relevant: true,
        text:
          "メインスレッドで大量のDOM更新や行列計算を行う場合は、50ミリ秒ごとに scheduler.yield() または setTimeout(0) で制御を返し画面の固まりを防ぎます。",
      },
    ],
  },
  {
    id: "ja-support-kb",
    label: "Japanese SaaS & EC Support FAQ (10 docs)",
    defaultQuery: "領収書をインボイス制度対応のPDFで再発行したい",
    documents: [
      {
        id: "FAQ-01",
        title: "適格請求書（インボイス）PDF発行手順",
        category: "Billing",
        relevant: true,
        text:
          "管理画面の「お支払い履歴」から対象月の明細を開き、「適格請求書兼領収書（PDF）」ボタンを押すと登録番号記載のPDFを何度でも再ダウンロードできます。",
      },
      {
        id: "FAQ-02",
        title: "クレジットカード決済エラー時の確認事項",
        category: "Billing",
        relevant: false,
        text:
          "3Dセキュア認証のタイムアウトまたは利用限度額超過により決済が保留されました。別のカードへ変更するかカード会社へお問い合わせください。",
      },
      {
        id: "FAQ-03",
        title: "二段階認証（TOTP）デバイスの紛失",
        category: "Security",
        relevant: false,
        text:
          "スマートフォンを機種変更または紛失した場合は、発行済みのリカバリーコードを入力するか管理者へ認証リセットを依頼してください。",
      },
      {
        id: "FAQ-04",
        title: "配送先住所の出荷後変更",
        category: "Shipping",
        relevant: false,
        text:
          "発送完了メールに記載された配送業者の追跡番号を使い、営業所の転送受付窓口から届け先変更の手続きを行えます。",
      },
      {
        id: "FAQ-05",
        title: "不良品・破損商品の交換ポリシー",
        category: "Returns",
        relevant: false,
        text:
          "商品到着後7日以内に破損箇所の写真を添付してご連絡いただければ、送料当社負担で良品と交換いたします。",
      },
      {
        id: "FAQ-06",
        title: "法人年間契約の請求書払い（銀行振込）",
        category: "Billing",
        relevant: false,
        text:
          "年間プランをご契約の法人様は、与信審査通過後に月末締め翌月末払いの請求書発行（銀行振込）へ切り替え可能です。",
      },
      {
        id: "FAQ-07",
        title: "APIキーのローテーションと権限設定",
        category: "Developer",
        relevant: false,
        text:
          "本番環境用トークンには最小権限スコープを付与し、90日ごとに新しいシークレットキーを発行して旧キーを無効化することを推奨します。",
      },
      {
        id: "FAQ-08",
        title: "アカウント解約後のデータ保持期間",
        category: "Account",
        relevant: false,
        text:
          "解約手続き完了から30日間はエクスポート用アーカイブが保持され、期間経過後にすべてのユーザーデータが完全消去されます。",
      },
      {
        id: "FAQ-09",
        title: "領収書宛名変更の注意点",
        category: "Billing",
        relevant: true,
        text:
          "法人名義の宛名に変更して領収書PDFを出力したい場合は、請求先情報設定で会社名・部署名を更新した後に再発行を実行してください。",
      },
      {
        id: "FAQ-10",
        title: "シングルサインオン（SAML 2.0）設定",
        category: "Security",
        relevant: false,
        text:
          "IdPのメタデータXMLとACS URLを管理コンソールに登録することで、従業員は社内IDでパスワードレスログインできるようになります。",
      },
    ],
  },
]);

export const WILD_STRESS_SUITES = Object.freeze([
  {
    id: "script-shift",
    label: "1 · Kanji / Hiragana / Katakana Script Shift",
    description:
      "Measures how stable Ruri v3 30M remains when the same Japanese word is written in Kanji, Hiragana, or Katakana.",
    anchorLabel: "Query (Kanji)",
    anchor: "検索クエリ: 瑠璃色の宝石や図書館での機械学習の本について知りたい",
    pairs: [
      {
        id: "S1",
        label: "Exact Kanji Match",
        expected: "positive",
        text: "検索文書: 図書館で機械学習の入門書を探し、瑠璃色の表紙の本を見つけた。",
      },
      {
        id: "S2",
        label: "Hiragana-Only Shift (るりいろ・としょかん・きかいがくしゅう)",
        expected: "positive",
        text:
          "検索文書: としょかんで きかいがくしゅうの にゅうもんしょを さがし、るりいろの ほんを みつけた。",
      },
      {
        id: "S3",
        label: "Katakana Phonetic Shift (ルリイロ・トショカン・キカイガクシュウ)",
        expected: "positive",
        text:
          "検索文書: トショカンデ キカイガクシュウノ ニュウモンショヲ サガシ、ルリイロノ ホンヲ ミツケタ。",
      },
      {
        id: "S4",
        label: "Unrelated Topic Distractor",
        expected: "negative",
        text: "検索文書: 今日の晩御飯は生姜焼きと味噌汁とほうれん草のおひたしを作る予定です。",
      },
    ],
  },
  {
    id: "register-shift",
    label: "2 · Polite (敬語) vs Casual (タメ口) Register Shift",
    description:
      "Tests whether formal business Keigo and casual spoken Japanese map to the same semantic neighborhood despite completely different verb endings.",
    anchorLabel: "Polite Keigo Request",
    anchor: "検索クエリ: 明日の会議資料の内容をご確認いただけますでしょうか。",
    pairs: [
      {
        id: "R1",
        label: "Casual Spoken Equivalent (タメ口)",
        expected: "positive",
        text: "検索文書: あしたの打ち合わせで使うスライド、ちょっと目を通してもらえる？",
      },
      {
        id: "R2",
        label: "Formal Written Business Confirmation",
        expected: "positive",
        text:
          "検索文書: 翌日実施予定のミーティング用アジェンダおよび配布資料の事前確認をお願いいたします。",
      },
      {
        id: "R3",
        label: "Polite Surface Trap (会議室予約キャンセル)",
        expected: "negative",
        text:
          "検索文書: 恐れ入りますが、来週の会議室Bのご予約は都合によりキャンセルさせていただきます。",
      },
      {
        id: "R4",
        label: "Casual Unrelated",
        expected: "negative",
        text: "検索文書: 駅前のラーメン屋、昨日から新しい限定メニュー始めたらしいよ。",
      },
    ],
  },
  {
    id: "adversarial-overlap",
    label: "3 · Lexical-Overlap Traps vs Zero-Overlap Paraphrases",
    description:
      "Adversarial test: passages sharing exact Kanji tokens ('銀行', '金利', '無料') with opposite meaning vs paraphrases with almost no shared surface characters.",
    anchorLabel: "User Intent",
    anchor: "検索クエリ: 音声ファイルをサーバーに送らず端末内だけで文字起こししたい",
    pairs: [
      {
        id: "A1",
        label: "Zero-Overlap True Paraphrase",
        expected: "positive",
        text:
          "検索文書: 録音データを外部クラウドへアップロードせず、手元のブラウザだけで自動テキスト化できるツール。",
      },
      {
        id: "A2",
        label: "High-Lexical-Overlap Opposite Trap (外部サーバー送信あり)",
        expected: "negative",
        text:
          "検索文書: 音声ファイルを高速な外部サーバーへ必ず送信し、クラウドGPUクラスタで文字起こしする有料サービス。",
      },
      {
        id: "A3",
        label: "Keyword Stuffing Trap (端末・音声・無料)",
        expected: "negative",
        text:
          "検索文書: 端末の音量を上げて音楽を再生するだけで、音声ガイドが無料で駅構内を案内します。",
      },
      {
        id: "A4",
        label: "Semantic Match (オンデバイス音声認識)",
        expected: "positive",
        text:
          "検索文書: オフライン環境下でもマイク入力の会話をローカルWhisperモデルでリアルタイムに書き起こします。",
      },
    ],
  },
  {
    id: "cross-lingual",
    label: "4 · English ↔ Japanese Cross-Lingual Gap",
    description:
      "Probes how a Japanese-centric ModernBERT-Ja embedding model handles pure English queries against Japanese passages vs Japanese-English bilingual matches.",
    anchorLabel: "English Query",
    anchor:
      "検索クエリ: How do I prevent CSV formula injection when exporting spreadsheet reports?",
    pairs: [
      {
        id: "C1",
        label: "Japanese Technical Answer (CSV数式インジェクション対策)",
        expected: "positive",
        text:
          "検索文書: スプレッドシート向けCSVエクスポートで先頭が = や + や - や @ のセルにシングルクォートを付与し数式インジェクションを防ぎます。",
      },
      {
        id: "C2",
        label: "Bilingual JA+EN Technical Answer",
        expected: "positive",
        text:
          "検索文書: CSV formula injection（数式インジェクション）対策として、RFC 4180エスケープに加えて先頭記号の無害化を行います。",
      },
      {
        id: "C3",
        label: "English Unrelated Distractor (Weather)",
        expected: "negative",
        text:
          "検索文書: Cherry blossoms in Tokyo usually reach full bloom between late March and early April.",
      },
      {
        id: "C4",
        label: "Japanese Unrelated Distractor (桜の開花)",
        expected: "negative",
        text: "検索文書: 東京のソメイヨシノは例年3月下旬から4月上旬にかけて満開を迎えます。",
      },
    ],
  },
]);

export const MULTIMODEL_PRESETS = Object.freeze([
  {
    id: "ja-incidents",
    label: "Incident Runbooks & Alerts (8 JA docs)",
    query: "データベースの接続プールが枯渇してAPIがタイムアウトしている時の対処法は？",
    documents: [
      {
        id: "RUN-01",
        title: "DB接続プール枯渇時の緊急対応",
        relevant: true,
        text:
          "データベースの接続プールが上限に達してAPIが504タイムアウトを返す場合は、長時間待機中のアイドル接続を終了し、バックエンドの最大同時接続数とタイムアウト値を引き下げてください。",
      },
      {
        id: "RUN-02",
        title: "スロークエリとインデックス欠落の調査",
        relevant: true,
        text:
          "注文検索テーブルでフルテーブルスキャンが発生するとCPU使用率が急上昇し後続の接続待ちが連鎖します。実行計画を確認して複合インデックスを追加してください。",
      },
      {
        id: "RUN-03",
        title: "TLS証明書の自動更新失敗",
        relevant: false,
        text:
          "エッジプロキシのLet's Encrypt証明書更新ジョブがDNS検証に失敗しました。TXTレコードの伝播遅延を確認してください。",
      },
      {
        id: "RUN-04",
        title: "CDNキャッシュパージ手順",
        relevant: false,
        text:
          "静的アセットの古いバージョンが残っている場合は、管理画面から対象パスのエッジキャッシュを即時無効化してください。",
      },
      {
        id: "RUN-05",
        title: "メール送信キューの遅延",
        relevant: false,
        text: "確認メールの送信レート制限に達したため一部の通知が再試行キューに滞留しています。",
      },
      {
        id: "RUN-06",
        title: "Redis メモリ上限とLRU退避",
        relevant: false,
        text:
          "セッションストアのメモリ使用率が95%を超えました。TTLの短い一時キーの削除ポリシーを確認してください。",
      },
      {
        id: "RUN-07",
        title: "定期メンテナンス案内",
        relevant: false,
        text:
          "今週末の日曜日午前2時から4時まで、請求システムのデータバックアップ作業を実施します。",
      },
      {
        id: "RUN-08",
        title: "画像アップロードサイズ制限",
        relevant: false,
        text: "添付画像は1ファイルあたり10MB以下のPNGまたはWebP形式のみ受け付けています。",
      },
    ],
  },
  {
    id: "ja-research-notes",
    label: "Japanese AI Research & Travel Notes (8 JA docs)",
    query: "名古屋大学が開発したRuri v3の最大コンテキスト長と特徴は？",
    documents: [
      {
        id: "NOTE-01",
        title: "Ruri v3 アーキテクチャ概要",
        relevant: true,
        text:
          "名古屋大学の研究チームが公開したRuri v3はModernBERT-Jaを基盤とし、最大8192トークンの長文コンテキストと10万語のSentencePiece語彙を備えています。",
      },
      {
        id: "NOTE-02",
        title: "Ruri v3 30Mの軽量性とJMTEB精度",
        relevant: true,
        text:
          "Ruri-v3-30mは総パラメータ数37M・256次元の小型モデルでありながら、日本語ベンチマークJMTEBで平均74.51点の高い検索精度を達成しています。",
      },
      {
        id: "NOTE-03",
        title: "京都・嵐山の紅葉シーズン",
        relevant: false,
        text:
          "天龍寺や渡月橋周辺のモミジは毎年11月中旬から下旬にかけて見頃を迎え、早朝の時間帯が比較的空いています。",
      },
      {
        id: "NOTE-04",
        title: "ブラウザ内WebAssemblyのSIMD最適化",
        relevant: false,
        text:
          "最新のブラウザはWebAssembly SIMD命令に対応しており、CPU上でも高速な行列積を実行できます。",
      },
      {
        id: "NOTE-05",
        title: "美味しいドリップコーヒーの淹れ方",
        relevant: false,
        text:
          "中挽きの豆15グラムに対して92度のお湯を250ミリリットル、3回に分けてゆっくり注ぎます。",
      },
      {
        id: "NOTE-06",
        title: "新幹線の車内Wi-Fi接続方法",
        relevant: false,
        text:
          "SSID「Shinkansen_Free_Wi-Fi」を選択し、利用規約に同意すると30分単位でインターネットに接続できます。",
      },
      {
        id: "NOTE-07",
        title: "岐阜県・白川郷の合掌造り集落",
        relevant: false,
        text:
          "急勾配の茅葺き屋根は豪雪に耐えるための伝統的な建築様式で、世界文化遺産に登録されています。",
      },
      {
        id: "NOTE-08",
        title: "スマートフォンのバッテリー長持ち設定",
        relevant: false,
        text:
          "画面の自動輝度調整を有効にし、バックグラウンドの位置情報更新を制限すると消費電力を抑えられます。",
      },
    ],
  },
]);
