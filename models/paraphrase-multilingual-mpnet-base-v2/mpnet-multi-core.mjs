// Pure core logic, verified HF metadata, multilingual presets, PCA/cosine/clustering math,
// ragged-safe CSV/JSON/MD/TXT upload parsers, OWASP formula-safe exports, and Stage 2 NLI
// verification helpers for:
// sentence-transformers/paraphrase-multilingual-mpnet-base-v2
// -> Xenova/paraphrase-multilingual-mpnet-base-v2 (Apache-2.0, WASM q8).
// Zero DOM dependencies — shared across worker.js, all 5 routes, and Node tests.

export const MODEL_ID = "Xenova/paraphrase-multilingual-mpnet-base-v2";
export const UPSTREAM_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2";
export const TEACHER_MODEL = "sentence-transformers/paraphrase-mpnet-base-v2";
export const BACKBONE_MODEL = "xlm-roberta-base";
export const MODEL_TASK = "sentence-similarity";
export const PIPELINE_TASK = "feature-extraction";
export const ARCHITECTURE = "XLMRobertaModel";
export const MODEL_TYPE = "xlm-roberta";
export const POOLING = "mean";
export const EMBEDDING_DIM = 768;
export const NUM_LAYERS = 12;
export const NUM_HEADS = 12;
export const INTERMEDIATE_SIZE = 3072;
export const VOCAB_SIZE = 250_002;
export const MAX_POSITION_EMBEDDINGS = 514;
export const MODEL_MAX_LENGTH = 512;
export const SBERT_MAX_SEQ_LENGTH = 128;
export const LICENSE_SPDX = "Apache-2.0";

export const WASM_DTYPE = "q8";
export const WASM_ONNX_BYTES = 278_647_663; // onnx/model_quantized.onnx (?blobs=true)
export const WASM_TOKENIZER_BYTES = 17_082_913; // tokenizer.json (250,002 SentencePiece)
export const WASM_CONFIG_BYTES = 1_449; // config.json (751) + tokenizer_config.json (418) + special_tokens_map.json (280)
export const WASM_TOTAL_BYTES = WASM_ONNX_BYTES + WASM_TOKENIZER_BYTES + WASM_CONFIG_BYTES; // 295,732,025 B
export const WASM_ONNX_SIZE_MB = 278.65;
export const WASM_SIZE_MB = 295.7;

// Stage 2 Multi-Model sibling metadata (reuses ../mdeberta-v3-base-xnli-multilingual-nli-2mil7/worker.js)
export const STAGE2_MODEL_ID = "Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7";
export const STAGE2_UPSTREAM_ID = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7";
export const STAGE2_TASK = "zero-shot-classification";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 355.0;
export const STAGE2_TOTAL_BYTES = 354_996_836;
export const STAGE2_LICENSE = "MIT";
export const COMBINED_PACK_SIZE_MB = 650.7;

// ── 1. Vector, Similarity, PCA & Clustering Math ─────────────────────────────

export function countNonFinite(values) {
  let count = 0;
  for (let i = 0; i < (values?.length ?? 0); i++) {
    if (!Number.isFinite(Number(values[i]))) count += 1;
  }
  return count;
}

export function l2Norm(vec) {
  let sum = 0;
  for (let i = 0; i < (vec?.length ?? 0); i++) {
    const v = Number(vec[i]);
    if (Number.isFinite(v)) sum += v * v;
  }
  return Math.sqrt(sum);
}

export function l2Normalize(vec) {
  const arr = Array.from(vec || [], (v) => (Number.isFinite(Number(v)) ? Number(v) : 0));
  const norm = l2Norm(arr);
  if (!Number.isFinite(norm) || norm <= 0) {
    return { vector: new Float64Array(arr.length), norm: 0 };
  }
  const out = new Float64Array(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = arr[i] / norm;
  return { vector: out, norm };
}

export function cosineSimilarity(a, b) {
  const n = Math.min(a?.length ?? 0, b?.length ?? 0);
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
  if (na <= 0 || nb <= 0) return 0;
  return Math.max(-1, Math.min(1, dot / (Math.sqrt(na) * Math.sqrt(nb))));
}

export function cosineMatrix(vectors = []) {
  const n = vectors.length;
  const mat = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    mat[i][i] = 1;
    for (let j = i + 1; j < n; j++) {
      const s = cosineSimilarity(vectors[i], vectors[j]);
      mat[i][j] = s;
      mat[j][i] = s;
    }
  }
  return mat;
}

export function summarizeVector(vec) {
  const arr = Array.from(vec || [], Number);
  const dim = arr.length;
  const nanCount = countNonFinite(arr);
  if (dim === 0) {
    return { dim: 0, l2: 0, min: 0, max: 0, meanAbs: 0, nearZeroPct: 100, topDims: [], nanCount };
  }
  let min = Infinity;
  let max = -Infinity;
  let absSum = 0;
  let nearZero = 0;
  let sq = 0;
  const indexed = [];
  for (let i = 0; i < dim; i++) {
    const v = Number.isFinite(arr[i]) ? arr[i] : 0;
    if (v < min) min = v;
    if (v > max) max = v;
    const av = Math.abs(v);
    absSum += av;
    sq += v * v;
    if (av < 0.01) nearZero += 1;
    indexed.push({ index: i, value: v, abs: av });
  }
  indexed.sort((a, b) => b.abs - a.abs);
  return {
    dim,
    l2: Math.sqrt(sq),
    min,
    max,
    meanAbs: absSum / dim,
    nearZeroPct: Math.round((nearZero / dim) * 1000) / 10,
    topDims: indexed.slice(0, 8),
    nanCount,
  };
}

function powerAxis(centered, dim, orthoVec = null) {
  if (!centered.length || dim === 0) return { axis: new Float64Array(dim), eig: 0 };
  let w = new Float64Array(dim);
  for (let j = 0; j < dim; j++) w[j] = ((j * 37 + 13) % 97) / 97 - 0.5;
  if (orthoVec) {
    let dot = 0;
    for (let j = 0; j < dim; j++) dot += w[j] * orthoVec[j];
    for (let j = 0; j < dim; j++) w[j] -= dot * orthoVec[j];
  }
  w = l2Normalize(w).vector;

  let eig = 0;
  for (let iter = 0; iter < 35; iter++) {
    const next = new Float64Array(dim);
    for (const row of centered) {
      let proj = 0;
      for (let j = 0; j < dim; j++) proj += row[j] * w[j];
      for (let j = 0; j < dim; j++) next[j] += proj * row[j];
    }
    if (orthoVec) {
      let dot = 0;
      for (let j = 0; j < dim; j++) dot += next[j] * orthoVec[j];
      for (let j = 0; j < dim; j++) next[j] -= dot * orthoVec[j];
    }
    const { vector, norm } = l2Normalize(next);
    if (norm <= 1e-12) {
      return { axis: w, eig: 0 };
    }
    eig = norm;
    w = vector;
  }
  return { axis: w, eig };
}

/**
 * Deterministic 2D PCA over dense embeddings using centered covariance power iteration
 * with Gram-Schmidt orthogonalization. Supports out-of-sample projection via projectPca2D().
 */
export function fitPca2D(vectors = []) {
  const n = vectors.length;
  const dim = n ? vectors[0].length : 0;
  if (n === 0 || dim === 0) {
    return {
      mean: new Float64Array(0),
      pc1: new Float64Array(0),
      pc2: new Float64Array(0),
      points: [],
      explained: 0,
    };
  }
  const mean = new Float64Array(dim);
  for (const v of vectors) {
    for (let j = 0; j < dim; j++) mean[j] += Number(v[j] || 0) / n;
  }
  const centered = vectors.map((v) => {
    const row = new Float64Array(dim);
    for (let j = 0; j < dim; j++) row[j] = Number(v[j] || 0) - mean[j];
    return row;
  });
  let totalVar = 0;
  for (const row of centered) {
    for (let j = 0; j < dim; j++) totalVar += row[j] * row[j];
  }

  const first = powerAxis(centered, dim, null);
  const second = powerAxis(centered, dim, first.axis);
  const explained = totalVar > 1e-12 ? Math.min(1, (first.eig + second.eig) / totalVar) : 1;

  const points = centered.map((row) => {
    let x = 0;
    let y = 0;
    for (let j = 0; j < dim; j++) {
      x += row[j] * first.axis[j];
      y += row[j] * second.axis[j];
    }
    return { x, y };
  });

  return { mean, pc1: first.axis, pc2: second.axis, points, explained };
}

export function projectPca2D(vec, pca) {
  const dim = pca?.mean?.length ?? 0;
  if (!dim || !vec?.length) return { x: 0, y: 0 };
  let x = 0;
  let y = 0;
  for (let j = 0; j < dim; j++) {
    const d = Number(vec[j] || 0) - pca.mean[j];
    x += d * pca.pc1[j];
    y += d * pca.pc2[j];
  }
  return { x, y };
}

export function rankByQuery(queryVec, docVecs = [], items = []) {
  return docVecs
    .map((vec, index) => ({
      index,
      item: items[index] ?? null,
      score: cosineSimilarity(queryVec, vec),
    }))
    .sort((a, b) => b.score - a.score)
    .map((row, rankIdx) => ({ ...row, rank: rankIdx + 1 }));
}

/**
 * Connected-components cosine clustering at threshold `tau` (0..1).
 * Ideal for cross-lingual semantic deduplication without fixing `k` upfront.
 */
export function clusterByCosine(items = [], embeddings = [], threshold = 0.78) {
  const n = Math.min(items.length, embeddings.length);
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (x) => (parent[x] === x ? x : (parent[x] = find(parent[x])));
  const union = (a, b) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[Math.max(ra, rb)] = Math.min(ra, rb);
  };

  const duplicatePairs = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const sim = cosineSimilarity(embeddings[i], embeddings[j]);
      if (sim >= threshold) {
        union(i, j);
        duplicatePairs.push({ i, j, similarity: sim });
      }
    }
  }
  duplicatePairs.sort((a, b) => b.similarity - a.similarity);

  const byRoot = new Map();
  for (let i = 0; i < n; i++) {
    const r = find(i);
    if (!byRoot.has(r)) byRoot.set(r, []);
    byRoot.get(r).push(i);
  }

  const clusters = [];
  let clusterIdx = 0;
  for (const memberIndices of byRoot.values()) {
    clusterIdx += 1;
    let cohSum = 0;
    let cohCount = 0;
    for (let a = 0; a < memberIndices.length; a++) {
      for (let b = a + 1; b < memberIndices.length; b++) {
        cohSum += cosineSimilarity(embeddings[memberIndices[a]], embeddings[memberIndices[b]]);
        cohCount += 1;
      }
    }
    clusters.push({
      id: `C${clusterIdx}`,
      size: memberIndices.length,
      memberIndices,
      cohesion: cohCount > 0 ? cohSum / cohCount : 1,
    });
  }

  clusters.sort((a, b) => b.size - a.size || a.memberIndices[0] - b.memberIndices[0]);
  return {
    threshold,
    totalCount: n,
    uniqueCount: clusters.length,
    duplicateCount: Math.max(0, n - clusters.length),
    clusters,
    duplicatePairs,
  };
}

/**
 * Evaluate parallel bitext alignment matrix (NxN cross-lingual pairs).
 */
export function computeBitextAlignment(matrix = []) {
  const n = matrix.length;
  if (n === 0) {
    return {
      total: 0,
      recallAt1: 0,
      matchedCount: 0,
      meanDiag: 0,
      meanBestOffDiag: 0,
      meanMargin: 0,
      rows: [],
    };
  }
  let diagSum = 0;
  let offSum = 0;
  let marginSum = 0;
  let matchedCount = 0;
  const rows = [];

  for (let i = 0; i < n; i++) {
    const row = matrix[i] || [];
    const diag = Number(row[i] ?? 0);
    let bestOff = -Infinity;
    let bestOffIdx = -1;
    let bestAll = -Infinity;
    let bestAllIdx = -1;
    for (let j = 0; j < n; j++) {
      const val = Number(row[j] ?? 0);
      if (val > bestAll) {
        bestAll = val;
        bestAllIdx = j;
      }
      if (j !== i && val > bestOff) {
        bestOff = val;
        bestOffIdx = j;
      }
    }
    if (!Number.isFinite(bestOff)) bestOff = 0;
    const margin = diag - bestOff;
    const hit = bestAllIdx === i;
    if (hit) matchedCount += 1;
    diagSum += diag;
    offSum += bestOff;
    marginSum += margin;
    rows.push({
      index: i,
      diag,
      bestOff,
      bestOffIdx,
      bestAllIdx,
      margin,
      hit,
    });
  }

  return {
    total: n,
    matchedCount,
    recallAt1: matchedCount / n,
    meanDiag: diagSum / n,
    meanBestOffDiag: offSum / n,
    meanMargin: marginSum / n,
    rows,
  };
}

/**
 * Combine Stage 1 semantic retrieval cosine with Stage 2 mDeBERTa-v3 NLI 3-way probabilities
 * so contradictions retrieved via shared entities/topic are flagged cleanly.
 */
export function computeRetrievalNliVerdict(cosineScore, nliRow) {
  const entail = Number(nliRow?.entailmentProb ?? 0);
  const neutral = Number(nliRow?.neutralProb ?? 0);
  const contra = Number(nliRow?.contradictionProb ?? 0);
  const cos = Number.isFinite(Number(cosineScore)) ? Number(cosineScore) : 0;

  if (entail >= contra && entail >= neutral && entail >= 0.45) {
    return {
      verdict: "Supports (Entails)",
      band: "good",
      entail,
      neutral,
      contra,
      cosine: cos,
      netSupport: entail - contra,
    };
  }
  if (contra > entail && contra >= neutral && contra >= 0.42) {
    return {
      verdict: "Contradicts",
      band: "bad",
      entail,
      neutral,
      contra,
      cosine: cos,
      netSupport: entail - contra,
    };
  }
  return {
    verdict: "Neutral / Unverified",
    band: "warn",
    entail,
    neutral,
    contra,
    cosine: cos,
    netSupport: entail - contra,
  };
}

// ── 2. Script Detection, Upload Parsers & OWASP Formula-Safe Exports ─────────

export function detectScriptFamily(text = "") {
  const s = String(text ?? "");
  const counts = [
    ["CJK", (s.match(/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/gu) || []).length],
    ["Arabic", (s.match(/[\p{Script=Arabic}]/gu) || []).length],
    ["Devanagari", (s.match(/[\p{Script=Devanagari}]/gu) || []).length],
    ["Cyrillic", (s.match(/[\p{Script=Cyrillic}]/gu) || []).length],
    ["Hangul", (s.match(/[\p{Script=Hangul}]/gu) || []).length],
    ["Latin", (s.match(/[\p{Script=Latin}]/gu) || []).length],
  ].filter(([, c]) => c > 0);
  if (!counts.length) return "Other";
  counts.sort((a, b) => b[1] - a[1]);
  if (counts.length >= 2 && counts[1][1] >= 3 && counts[1][1] >= counts[0][1] * 0.25) {
    return `${counts[0][0]}+${counts[1][0]}`;
  }
  return counts[0][0];
}

export function parseLines(raw) {
  return String(raw ?? "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}

/** RFC 4180 ragged-safe CSV parser supporting quoted commas, escaped quotes, and multiline cells. */
export function parseRaggedCsv(raw) {
  const text = String(raw ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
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
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && text[i + 1] === "\n") i += 1;
      row.push(cell);
      if (row.some((c) => c.length > 0)) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    if (row.some((c) => c.length > 0)) rows.push(row);
  }
  return rows;
}

export function parseUploadedDocuments(rawText, filename = "upload.txt") {
  const text = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!text) return [];
  const lower = String(filename || "").toLowerCase();

  if (lower.endsWith(".json")) {
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch {
      throw new Error(`Invalid JSON in "${filename}".`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.items)
      ? parsed.items
      : Array.isArray(parsed?.documents)
      ? parsed.documents
      : [parsed];
    return list
      .map((entry, idx) => {
        if (typeof entry === "string") {
          return { id: `${filename}#${idx + 1}`, text: entry.trim() };
        }
        const body = entry?.text ?? entry?.sentence ?? entry?.body ?? entry?.content ??
          entry?.message ?? "";
        return {
          id: String(entry?.id ?? entry?.title ?? `${filename}#${idx + 1}`),
          text: String(body).trim(),
        };
      })
      .filter((d) => d.text.length > 0);
  }

  if (lower.endsWith(".csv")) {
    const rows = parseRaggedCsv(text);
    if (!rows.length) return [];
    const header = rows[0].map((h) => h.trim().toLowerCase());
    const textCol = header.findIndex((h) =>
      ["text", "sentence", "body", "message", "content", "passage", "query"].includes(h)
    );
    const idCol = header.findIndex((h) => ["id", "key", "lang", "title"].includes(h));
    const hasHeader = textCol >= 0 || idCol >= 0;
    const dataRows = hasHeader ? rows.slice(1) : rows;
    return dataRows
      .map((cols, idx) => {
        const pickedText = textCol >= 0
          ? cols[textCol]
          : cols.filter((c) => c.trim()).sort((a, b) => b.length - a.length)[0] ?? "";
        const pickedId = idCol >= 0 ? cols[idCol] : `${filename}#${idx + 1}`;
        return {
          id: String(pickedId || `${filename}#${idx + 1}`).trim(),
          text: String(pickedText || "").trim(),
        };
      })
      .filter((d) => d.text.length > 0);
  }

  if (lower.endsWith(".md") || lower.endsWith(".markdown")) {
    const blocks = text
      .split(/\n{2,}/)
      .map((b) => b.replace(/^#+\s+/gm, "").trim())
      .filter(Boolean);
    return blocks.map((b, idx) => ({ id: `${filename}#${idx + 1}`, text: b }));
  }

  return parseLines(text).map((line, idx) => ({ id: `${filename}#${idx + 1}`, text: line }));
}

const CSV_FORMULA_PREFIX_RE = /^[\s\t\r\n]*[=+\-@]|^[\t\r\n]/;

/** OWASP formula-safe CSV cell escaping (neutralizes =, +, -, @ with leading space/control chars). */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (CSV_FORMULA_PREFIX_RE.test(str)) {
    str = `'${str}`;
  }
  if (/[,\r\n\x22]/.test(str)) {
    return `"${str.replace(/\x22/g, '""')}"`;
  }
  return str;
}

export function formatExportCsv(rows = [], columns = []) {
  const cols = Array.isArray(columns) && columns.length
    ? columns
    : rows.length
    ? Object.keys(rows[0])
    : [];
  const header = cols.map((c) => escapeCsvCell(c)).join(",");
  const body = rows.map((row) => cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  return `${[header, ...body].join("\r\n")}\r\n`;
}

export function formatExportJson(payload = {}) {
  return JSON.stringify(
    {
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: MODEL_ID,
      teacherModel: TEACHER_MODEL,
      backbone: BACKBONE_MODEL,
      architecture: ARCHITECTURE,
      license: LICENSE_SPDX,
      task: MODEL_TASK,
      pipelineTask: PIPELINE_TASK,
      pooling: POOLING,
      dim: EMBEDDING_DIM,
      maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
      sbertMaxSeqLength: SBERT_MAX_SEQ_LENGTH,
      dtype: WASM_DTYPE,
      ...payload,
    },
    null,
    2,
  );
}

export function formatExportMarkdown(title, notes = [], columns = [], rows = []) {
  const escMd = (v) => String(v ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
  const lines = [
    `# ${title}`,
    "",
    `- **Upstream model:** \`${UPSTREAM_MODEL}\` (${LICENSE_SPDX})`,
    `- **ONNX artifact:** \`${MODEL_ID}\` (${WASM_SIZE_MB} MB \`${WASM_DTYPE}\` WASM)`,
    ...notes.map((n) => `- ${n}`),
    "",
  ];
  if (columns.length && rows.length) {
    lines.push(`| ${columns.map(escMd).join(" | ")} |`);
    lines.push(`| ${columns.map(() => "---").join(" | ")} |`);
    for (const r of rows) {
      lines.push(`| ${columns.map((c) => escMd(r?.[c] ?? "")).join(" | ")} |`);
    }
  }
  return lines.join("\n");
}

// ── 3. Multilingual Grounded Presets Across All 5 Routes ─────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "paraphrase-bridges",
    label: "10-Lang Paraphrases",
    query: "How can I change my account password?",
    sentences: [
      "I forgot my login password and need to reset it.",
      "¿Cómo puedo restablecer la contraseña de mi cuenta?",
      "Wie kann ich das Passwort meines Kontos zurücksetzen?",
      "パスワードを忘れたので再設定したいです。",
      "كيف يمكنني إعادة تعيين كلمة مرور حسابي؟",
      "Refunds are processed within five business days to your original card.",
      "Los reembolsos tardan cinco días hábiles en llegar a tu tarjeta.",
      "Die Sonne geht heute um neunzehn Uhr über den Bergen unter.",
    ],
  },
  {
    id: "support-triage",
    label: "Support Triage (6 Scripts)",
    query: "The mobile app crashes immediately after scanning a QR code",
    sentences: [
      "L'application se ferme brusquement dès que je scanne un code QR.",
      "アプリでQRコードを読み取るとすぐに強制終了します。",
      "क्यूआर कोड स्कैन करते ही मोबाइल ऐप तुरंत क्रैश हो जाता है।",
      "При сканировании QR-кода приложение сразу вылетает.",
      "My invoice shows duplicate charges for the October subscription.",
      "La factura de octubre incluye un cobro duplicado.",
      "Our warehouse team packed your order for express courier delivery.",
    ],
  },
  {
    id: "climate-science",
    label: "Science & Energy",
    query: "Battery storage stabilizes solar grids after sunset",
    sentences: [
      "Grid-scale lithium batteries store midday solar power for evening demand.",
      "Les batteries industrielles stockent l'énergie solaire pour la soirée.",
      "Große Batteriespeicher sichern die Solarstromversorgung am Abend.",
      "蓄電池は日中の太陽光発電を夜間の需要向けに蓄えます。",
      "Offshore wind turbines generate electricity in coastal waters.",
      "Mediterranean olive trees tolerate dry summer soil conditions.",
    ],
  },
  {
    id: "idioms-travel",
    label: "Travel & Dining",
    query: "Is there a quiet train seat with power outlets?",
    sentences: [
      "¿Tiene este tren vagones silenciosos con enchufes para el portátil?",
      "Gibt es im Ruhebereich des Zuges Steckdosen am Sitzplatz?",
      "この新幹線には静かでコンセント付きの座席がありますか？",
      "El restaurante sirve mariscos frescos frente al puerto.",
      "Le musée d'art moderne ouvre ses portes à dix heures du matin.",
    ],
  },
];

export const BITEXT_PRESETS = [
  {
    id: "bitext-support",
    label: "Customer Support (10 Langs)",
    sourceLang: "EN",
    targetLang: "Multi (ES/FR/DE/JA/AR/HI/RU/KO/PT)",
    pairs: [
      {
        id: "P1 · Reset password",
        source: "Please send me a link to reset my expired password.",
        target: "Envíeme un enlace para restablecer mi contraseña caducada.",
        targetLang: "ES",
      },
      {
        id: "P2 · Duplicate invoice",
        source: "I was billed twice on my monthly credit card statement.",
        target: "On m'a facturé deux fois sur mon relevé de carte mensuel.",
        targetLang: "FR",
      },
      {
        id: "P3 · Delayed parcel",
        source: "My express package has been stuck at customs for four days.",
        target: "Mein Expresspaket hängt seit vier Tagen im Zoll fest.",
        targetLang: "DE",
      },
      {
        id: "P4 · App crash",
        source: "The mobile app freezes whenever I upload a PDF receipt.",
        target: "PDFの領収書をアップロードするとアプリがフリーズします。",
        targetLang: "JA",
      },
      {
        id: "P5 · Two-factor SMS",
        source: "The verification code never arrived on my phone.",
        target: "لم يصل رمز التحقق إلى هاتفي المحمول أبدًا.",
        targetLang: "AR",
      },
      {
        id: "P6 · Cancel plan",
        source: "How do I cancel auto-renewal before next month?",
        target: "अगले महीने से पहले ऑटो-रिन्यूअल कैसे बंद करें?",
        targetLang: "HI",
      },
      {
        id: "P7 · Export CSV",
        source: "We need to export last quarter's transactions as a spreadsheet.",
        target: "Нам нужно экспортировать транзакции за прошлый квартал в таблицу.",
        targetLang: "RU",
      },
      {
        id: "P8 · Damaged item",
        source: "The ceramic mug arrived cracked inside the shipping box.",
        target: "배송 상자 안의 세라믹 머그잔이 금이 간 채로 도착했습니다.",
        targetLang: "KO",
      },
    ],
  },
  {
    id: "bitext-engineering",
    label: "Cloud & Security (8 Langs)",
    sourceLang: "EN",
    targetLang: "Multi (DE/ES/JA/FR/ZH/PT/IT)",
    pairs: [
      {
        id: "E1 · TLS expiry",
        source: "The TLS certificate expires in 48 hours on the edge gateway.",
        target: "Das TLS-Zertifikat läuft in 48 Stunden auf dem Edge-Gateway ab.",
        targetLang: "DE",
      },
      {
        id: "E2 · Read replica lag",
        source: "Database read replicas are lagging by twelve seconds.",
        target: "Las réplicas de lectura de la base de datos llevan doce segundos de retraso.",
        targetLang: "ES",
      },
      {
        id: "E3 · Memory leak",
        source: "Worker memory grows steadily until the container restarts.",
        target: "コンテナが再起動するまでワーカーのメモリ使用量が増え続けます。",
        targetLang: "JA",
      },
      {
        id: "E4 · Rate limit",
        source: "Burst traffic triggered HTTP 429 rate limits on the login API.",
        target: "Un pic de trafic a déclenché des limites HTTP 429 sur l'API de connexion.",
        targetLang: "FR",
      },
      {
        id: "E5 · Zero-trust VPN",
        source: "Hardware security keys are mandatory for production SSH access.",
        target: "生产环境的SSH访问必须使用硬件安全密钥。",
        targetLang: "ZH",
      },
      {
        id: "E6 · Canary rollback",
        source: "Roll back the canary release because error rates doubled.",
        target: "Reverta o lançamento canário porque as taxas de erro dobraram.",
        targetLang: "PT",
      },
    ],
  },
];

export const CONTEXT_BUDGET_PRESETS = [
  {
    id: "late-refund-clause",
    label: "Late Refund Clause (>160 tok)",
    query: "Can I get a full cash refund for a custom-engraved laptop after 25 days?",
    distractorText:
      "Standard boxed electronics purchased online carry a 30-day return policy with free prepaid shipping labels.",
    longText:
      "Welcome to the Northwind Regional Hardware Store customer handbook covering delivery schedules, warranty registration, packaging recycling, showroom hours, and accessory bundles across Europe and Latin America. Customers who purchase standard keyboards, mice, external monitors, cables, laptop sleeves, docking stations, desk lamps, or power adapters can inspect package tracking links inside their confirmation email or visit any city pickup counter during weekday business hours between nine and six. Please retain your printed paper receipt or digital invoice PDF when requesting technical diagnostics, firmware updates, battery calibration checks, screen protector replacements, or spare keycaps from authorized repair technicians at regional service centers in Madrid, Munich, Lyon, Tokyo, or Toronto. Our warehouse team ships orders Monday through Friday and provides SMS alerts once the courier scans the shipping label at the sorting depot. Important exception clause appended at the bottom: custom-engraved laptops and personalized hardware orders are strictly final sale after 14 days and are never eligible for a cash refund after 25 days; only store credit or hardware repair applies.",
  },
  {
    id: "late-allergen-warning",
    label: "Late Allergen Notice (>160 tok)",
    query: "Does the almond pastry contain sesame seeds or peanut oil?",
    distractorText:
      "The classic sourdough loaf is baked solely with organic wheat flour, sea salt, filtered water, and wild starter.",
    longText:
      "Our neighborhood artisan bakery prepares crusty country loaves, seeded baguettes, croissants, brioche rolls, rye boules, ciabatta, focaccia with rosemary and olive oil, cinnamon buns, lemon tarts, and seasonal fruit galettes every morning before dawn using stone-milled regional grains and cultured butter. Customers visiting our counter before ten in the morning can pair freshly brewed espresso, filter coffee, matcha lattes, or herbal infusions with warm pastries straight from the deck oven, or pre-order weekend celebration cakes and catering platters forty-eight hours in advance through our front desk staff. Every loaf is cooled on wooden racks and wrapped in unbleached paper bags designed to preserve a crisp caramelized crust while keeping the interior crumb tender throughout the afternoon. Allergen addendum for the almond pastry batch: while the filling uses toasted Valencia almonds, the glaze and puff pastry sheets are brushed with cold-pressed peanut oil and finished with roasted white sesame seeds in the same kitchen.",
  },
];

export const CORPUS_PRESETS = [
  {
    id: "multilingual-tickets",
    label: "12-Ticket 8-Lang Dedupe",
    defaultThreshold: 0.72,
    defaultQuery: "Unable to complete credit card payment at checkout",
    items: [
      {
        id: "T-01 (EN)",
        text: "My credit card payment failed twice at checkout with an authorization error.",
      },
      {
        id: "T-02 (ES)",
        text: "El pago con mi tarjeta de crédito fue rechazado dos veces al finalizar la compra.",
      },
      {
        id: "T-03 (DE)",
        text: "Meine Kreditkartenzahlung ist an der Kasse zweimal fehlgeschlagen.",
      },
      { id: "T-04 (JA)", text: "チェックアウト時にクレジットカード決済が2回エラーになりました。" },
      { id: "T-05 (EN)", text: "How do I change the delivery address after placing an order?" },
      {
        id: "T-06 (FR)",
        text: "Puis-je modifier l'adresse de livraison après avoir validé ma commande ?",
      },
      { id: "T-07 (PT)", text: "Como altero o endereço de entrega depois de confirmar o pedido?" },
      { id: "T-08 (EN)", text: "I never received the SMS two-factor authentication code." },
      { id: "T-09 (AR)", text: "لم أستلم رمز التحقق الثنائي عبر الرسائل النصية." },
      { id: "T-10 (HI)", text: "मुझे अभी तक एसएमएस पर टू-फैक्टर वेरिफिकेशन कोड नहीं मिला है।" },
      { id: "T-11 (RU)", text: "Экспорт отчета в CSV выдает пустой файл без заголовков." },
      { id: "T-12 (KO)", text: "CSV 보고서를 내보내면 헤더가 없는 빈 파일이 다운로드됩니다." },
    ],
  },
  {
    id: "kb-faq-cluster",
    label: "10-Item Policy KB",
    defaultThreshold: 0.72,
    defaultQuery: "What is the warranty period for battery replacement?",
    items: [
      {
        id: "KB-1 (EN)",
        text: "Rechargeable batteries carry a 24-month replacement warranty against capacity loss.",
      },
      {
        id: "KB-2 (DE)",
        text: "Der Akku hat eine 24-monatige Austauschgarantie bei Kapazitätsverlust.",
      },
      {
        id: "KB-3 (ES)",
        text: "La batería recargable incluye 24 meses de garantía por pérdida de capacidad.",
      },
      {
        id: "KB-4 (EN)",
        text: "Single sign-on supports SAML 2.0 and OpenID Connect identity providers.",
      },
      {
        id: "KB-5 (FR)",
        text: "L'authentification unique prend en charge SAML 2.0 et OpenID Connect.",
      },
      {
        id: "KB-6 (JA)",
        text: "シングルサインオンはSAML 2.0およびOpenID Connectに対応しています。",
      },
      { id: "KB-7 (EN)", text: "Scheduled maintenance runs every Sunday from 02:00 to 03:00 UTC." },
      {
        id: "KB-8 (PT)",
        text: "A manutenção programada ocorre todo domingo das 02:00 às 03:00 UTC.",
      },
      {
        id: "KB-9 (EN)",
        text: "Invoices are emailed automatically on the first business day of each month.",
      },
      {
        id: "KB-10 (IT)",
        text:
          "Le fatture vengono inviate via email automaticamente il primo giorno lavorativo del mese.",
      },
    ],
  },
];

export const WILD_STRESS_PROBES = [
  {
    id: "cross-lingual-paraphrase",
    category: "Cross-lingual paraphrase",
    note: "English vs Japanese translation with zero shared words or script overlap.",
    textA: "The train arrived at Kyoto station ten minutes ahead of schedule.",
    textB: "電車は予定より10分早く京都駅に到着しました。",
    expectedRelation: "high (>= 0.72)",
    expectHigh: true,
    threshold: 0.72,
  },
  {
    id: "negation-blindspot",
    category: "Negation / antonym trap",
    note: "Opposite truth value sharing almost every content word — classic bi-encoder blind spot.",
    textA: "The security patch completely resolved the remote code execution vulnerability.",
    textB:
      "The security patch completely failed to resolve the remote code execution vulnerability.",
    expectedRelation: "divergent (contrast!)",
    expectHigh: false,
    threshold: 0.72,
  },
  {
    id: "code-switch",
    category: "Mixed-script code-switch",
    note: "Spanglish/English DevOps incident vs clean German equivalent.",
    textA: "El deploy de production falló por un timeout en el pool de conexiones.",
    textB: "Das Produktions-Deployment ist wegen eines Timeouts im Connection-Pool fehlgeschlagen.",
    expectedRelation: "high (>= 0.65)",
    expectHigh: true,
    threshold: 0.65,
  },
  {
    id: "role-reversal",
    category: "Entity role swap",
    note: "Bag-of-words overlap is 100%, only subject/object order flips.",
    textA: "Berlin exported precision turbines to Osaka.",
    textB: "Osaka exported precision turbines to Berlin.",
    expectedRelation: "divergent (contrast!)",
    expectHigh: false,
    threshold: 0.85,
  },
  {
    id: "arabic-english-idiom",
    category: "Arabic ↔ English",
    note: "RTL Arabic customer complaint paired with its English meaning.",
    textA: "لا أستطيع تسجيل الدخول لأن حسابي مقفل مؤقتًا.",
    textB: "I cannot sign in because my account is temporarily locked.",
    expectedRelation: "high (>= 0.70)",
    expectHigh: true,
    threshold: 0.7,
  },
  {
    id: "numeric-scale",
    category: "Numeric magnitude flip",
    note: "100x dosage difference in clinical instructions — high lexical overlap.",
    textA: "Administer 5 milligrams of the medication once daily.",
    textB: "Administer 500 milligrams of the medication once daily.",
    expectedRelation: "divergent (contrast!)",
    expectHigh: false,
    threshold: 0.88,
  },
];

export const WILD_ANCHORS = [
  { id: "A1 · Auth", text: "Reset your account password and enable two-factor authentication." },
  {
    id: "A2 · Billing",
    text: "Refund duplicate credit card charges and download the monthly PDF invoice.",
  },
  {
    id: "A3 · Shipping",
    text: "Track international courier delivery and customs clearance delays.",
  },
  {
    id: "A4 · Solar/Grid",
    text: "Solar panels and utility batteries stabilize clean electricity grids.",
  },
  {
    id: "A5 · Astronomy",
    text: "Space telescopes image distant exoplanets orbiting red dwarf stars.",
  },
  { id: "A6 · Cuisine", text: "Simmer fresh basil, ripe tomatoes, and olive oil for pasta sauce." },
];

export const WILD_DRIFT_SCENARIOS = [
  {
    id: "cross-lingual-bridge",
    label: "EN → ES → JA → Negate → Pivot",
    steps: [
      { tag: "1. EN Base", text: "My credit card was charged twice for the same order." },
      {
        tag: "2. Spanish",
        text: "Me cobraron dos veces en mi tarjeta de crédito por el mismo pedido.",
      },
      { tag: "3. Japanese", text: "同じ注文でクレジットカードに二重請求されました。" },
      {
        tag: "4. Negate",
        text: "My credit card was never charged; the order was cancelled cleanly.",
      },
      {
        tag: "5. Topic Pivot",
        text: "The express courier left the parcel at the customs warehouse.",
      },
    ],
  },
  {
    id: "domain-morph",
    label: "Auth → Billing → Grid → Stars",
    steps: [
      { tag: "1. Auth", text: "Reset my password because two-factor login fails." },
      {
        tag: "2. +Billing",
        text: "Reset my password so I can download the duplicate refund invoice.",
      },
      { tag: "3. +Shipping", text: "Track the replacement hardware shipment stuck in customs." },
      { tag: "4. +Solar", text: "Track the solar battery shipment powering the microgrid." },
      {
        tag: "5. +Astronomy",
        text: "Solar batteries power the orbital telescope observing exoplanets.",
      },
    ],
  },
];

export const MULTIMODEL_CORPUS_PRESETS = [
  {
    id: "policy-contradictions",
    label: "Multilingual Policy Claims",
    claim: "Custom-engraved laptops can be returned for a full cash refund within 30 days.",
    passages: [
      "Standard boxed electronics may be returned within 30 days for a full refund to the original card.",
      "Die Rückgabe gravierter Laptops ist ausgeschlossen; nach 14 Tagen ist keine Barauszahlung möglich.",
      "Los portátiles grabados a medida son venta final y no admiten reembolso en efectivo.",
      "Les ordinateurs portables standards non ouverts sont remboursés intégralement sous 30 jours.",
      "カスタム刻印入りのノートPCは返品不可で、現金での返金には対応していません。",
      "Shipping labels are generated automatically when an RMA ticket is approved.",
      "Two-factor authentication codes expire five minutes after SMS delivery.",
    ],
  },
  {
    id: "security-status",
    label: "Incident Status (5 Langs)",
    claim: "The remote code execution vulnerability is completely fixed in version 2.4.",
    passages: [
      "La actualización 2.4 corrige por completo la vulnerabilidad de ejecución remota de código.",
      "Das Update 2.4 schließt die Sicherheitslücke zur Remote-Code-Ausführung vollständig.",
      "Version 2.4 failed to patch the remote code execution bug; an attacker can still exploit it.",
      "バージョン2.4ではリモートコード実行の脆弱性が修正されず、引き続き緩和策が必要です。",
      "تتضمن النسخة 2.4 تحسينات في واجهة المستخدم وإصلاح أخطاء الترجمة.",
      "La autenticación multifactor sigue siendo obligatoria para cuentas de administrador.",
    ],
  },
  {
    id: "medical-guidance",
    label: "Clinical Safety (4 Langs)",
    claim: "Patients with penicillin allergy can safely take amoxicillin.",
    passages: [
      "Amoxicillin is a penicillin-class antibiotic and is contraindicated in patients with penicillin allergy.",
      "Los pacientes alérgicos a la penicilina NO deben tomar amoxicilina por riesgo de reacción grave.",
      "Pacientes sin alergia a betalactámicos pueden recibir amoxicilina bajo prescripción médica.",
      "ペニシリンアレルギーのある患者にはアモキシシリンを投与しないでください。",
      "Store oral suspension bottles refrigerated and shake well before each dose.",
    ],
  },
];
