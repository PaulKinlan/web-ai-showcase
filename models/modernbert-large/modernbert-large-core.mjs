// Pure, side-effect-free ModernBERT-Large masked language modeling domain logic,
// 8,192-token RoPE/GeGLU global-vs-local attention telemetry (28 layers: 10 global / 18 local),
// <|mask|> / [MASK] normalization, BPE subword helpers, entropy/KL-divergence metrics,
// long-context needle builders, RFC 4180 CSV/document parsers, and OWASP formula-safe exports.
//
// Upstream model: answerdotai/ModernBERT-large (Apache-2.0, 28 layers, 1024 hidden, 395,881,664 params)
// Loaded ONNX:    onnx-community/ModernBERT-large-ONNX (onnx/model_quantized.onnx, 448,957,636 B q8)
// Stage 2 peer:   onnx-community/ModernBERT-base-ONNX (154.68 MB q8 via ../modernbert-base/worker.js)

export const UPSTREAM_MODEL = "answerdotai/ModernBERT-large";
export const MODEL_ID = "onnx-community/ModernBERT-large-ONNX";
export const MODEL_FILE = "onnx/model_quantized.onnx";
export const MODEL_TASK = "fill-mask";
export const MODEL_ARCH = "ModernBertForMaskedLM";
export const LICENSE_SPDX = "Apache-2.0";

export const WASM_DTYPE = "q8";
export const WASM_ONNX_BYTES = 448_957_636;
export const WASM_TOKENIZER_BYTES = 3_583_228;
export const WASM_CONFIG_BYTES = 22_749; // config.json (1215) + tokenizer_config.json (20840) + special_tokens_map.json (694)
export const WASM_TOTAL_BYTES = WASM_ONNX_BYTES + WASM_TOKENIZER_BYTES + WASM_CONFIG_BYTES; // 452,563,613 B
export const WASM_SIZE_MB = 452.56;

export const NUM_LAYERS = 28;
export const NUM_HEADS = 16;
export const HIDDEN_SIZE = 1024;
export const INTERMEDIATE_SIZE = 2624;
export const PARAM_COUNT = 395_881_664;
export const VOCAB_SIZE = 50_368;
export const MAX_POSITION_EMBEDDINGS = 8192;
export const CLASSIC_BERT_MAX_TOKENS = 512;
export const LOCAL_ATTENTION_WINDOW = 128;
export const GLOBAL_ATTN_EVERY_N_LAYERS = 3;
export const GLOBAL_ROPE_THETA = 160_000;
export const LOCAL_ROPE_THETA = 10_000;

export const MASK_TOKEN = "[MASK]";
export const ALT_MASK_TOKEN = "<|mask|>";
export const MASK_TOKEN_ID = 50284;
export const CLS_TOKEN_ID = 50281;
export const SEP_TOKEN_ID = 50282;
export const PAD_TOKEN_ID = 50283;
export const UNK_TOKEN_ID = 50280;
export const ENDOFTEXT_TOKEN_ID = 50279;
export const DEFAULT_TOPK = 8;

// Stage 2 Multi-Model peer (reusing ../modernbert-base/worker.js)
export const STAGE2_MODEL_ID = "onnx-community/ModernBERT-base-ONNX";
export const STAGE2_UPSTREAM_MODEL = "answerdotai/ModernBERT-base";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 154.68;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_PACK_SIZE_MB = 607.24;

/** Clamp a finite numeric value into [min, max], returning fallback on non-finite input. */
export function clampNumber(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

/** Count NaN or +-Infinity entries across one or more numeric iterables. */
export function countNonFinite(...arrays) {
  let count = 0;
  for (const arr of arrays) {
    if (!arr) continue;
    for (let i = 0; i < arr.length; i++) {
      if (!Number.isFinite(Number(arr[i]))) count += 1;
    }
  }
  return count;
}

/** Numerically stable softmax over an arbitrary numeric array. */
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

/** Decode a ModernBERT byte-level BPE piece into clean UI text + metadata. */
export function decodeBpeDisplayToken(rawPiece) {
  const raw = String(rawPiece ?? "");
  const hasLeadingG = raw.startsWith("Ġ") || raw.startsWith(" ");
  const hasNewline = raw.includes("Ċ") || raw.includes("\n");
  const clean = raw
    .replace(/Ġ/g, " ")
    .replace(/Ċ/g, "\n")
    .trim();
  return {
    raw,
    clean: clean || raw.trim() || raw,
    wordInitial: hasLeadingG,
    hasNewline,
    isPunctuation: clean.length > 0 && /^[\p{P}\p{S}]+$/u.test(clean),
  };
}

/** Format a decoded token with explicit byte-level BPE boundary marker for inspection. */
export function formatBpePieceLabel(rawPiece) {
  const raw = String(rawPiece ?? "");
  if (!raw) return "∅";
  if (raw === MASK_TOKEN || raw === "[CLS]" || raw === "[SEP]" || raw === "[PAD]") return raw;
  return raw.replace(/ /g, "Ġ").replace(/\n/g, "Ċ");
}

/** Compute Shannon entropy (bits), normalized entropy, top-1 share, and top-k mass. */
export function computeProbabilityMetrics(predictions) {
  const list = Array.isArray(predictions) ? predictions : [];
  if (!list.length) {
    return {
      entropyBits: 0,
      normalizedEntropy: 0,
      effectiveChoices: 1,
      top1Prob: 0,
      topkMass: 0,
      top1ToTop2Ratio: 0,
      marginProb: 0,
    };
  }
  let entropyBits = 0;
  let topkMass = 0;
  for (const p of list) {
    const prob = Number(p?.prob ?? 0);
    if (Number.isFinite(prob) && prob > 0) {
      topkMass += prob;
      entropyBits -= prob * Math.log2(prob);
    }
  }
  const top1Prob = Number(list[0]?.prob ?? 0);
  const top2Prob = Number(list[1]?.prob ?? 0);
  const maxBits = list.length > 1 ? Math.log2(list.length) : 1;
  return {
    entropyBits,
    normalizedEntropy: maxBits > 0 ? clampNumber(entropyBits / maxBits, 0, 1, 0) : 0,
    effectiveChoices: Math.pow(2, entropyBits),
    top1Prob,
    topkMass: clampNumber(topkMass, 0, 1, 0),
    top1ToTop2Ratio: top2Prob > 0 ? top1Prob / top2Prob : (top1Prob > 0 ? Infinity : 0),
    marginProb: top1Prob - top2Prob,
  };
}

/**
 * Compute ModernBERT-Large alternating global/local attention telemetry for a sequence length N.
 * Every 3rd layer (0, 3, 6, 9, 12, 15, 18, 21, 24, 27 = 10 layers) runs full N x N attention with
 * RoPE theta = 160,000; the remaining 18 layers run 128-token sliding-window attention with
 * RoPE theta = 10,000.
 */
export function getArchitectureTelemetry(tokenCount, maskPositions = []) {
  const n = Math.max(0, Math.floor(Number(tokenCount) || 0));
  let globalLayers = 0;
  let localLayers = 0;
  for (let layer = 0; layer < NUM_LAYERS; layer++) {
    if (layer % GLOBAL_ATTN_EVERY_N_LAYERS === 0) globalLayers += 1;
    else localLayers += 1;
  }
  const denseOps = NUM_LAYERS * n * n;
  const effLocalWindow = Math.min(n, LOCAL_ATTENTION_WINDOW);
  const modernOps = globalLayers * n * n + localLayers * n * effLocalWindow;
  const attnReductionRatio = denseOps > 0 ? 1 - modernOps / denseOps : 0;
  const positions = Array.isArray(maskPositions) ? maskPositions : [];
  const maxMaskPos = positions.length ? Math.max(...positions) : -1;
  const beyondLocalWindow = n > LOCAL_ATTENTION_WINDOW;
  const beyondBert512 = n > CLASSIC_BERT_MAX_TOKENS;
  const maskPastBert512 = maxMaskPos >= CLASSIC_BERT_MAX_TOKENS;
  return {
    tokenCount: n,
    maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
    utilizationPct: clampNumber((n / MAX_POSITION_EMBEDDINGS) * 100, 0, 100, 0),
    globalLayers,
    localLayers,
    localWindow: LOCAL_ATTENTION_WINDOW,
    globalRopeTheta: GLOBAL_ROPE_THETA,
    localRopeTheta: LOCAL_ROPE_THETA,
    attnReductionPct: clampNumber(attnReductionRatio * 100, 0, 100, 0),
    beyondLocalWindow,
    beyondBert512,
    maskPastBert512,
    maxMaskPos,
  };
}

/**
 * Replace `[MASK]` tokens sequentially with predicted top tokens for plain-text preview
 * and segmented DOM highlighting (zero innerHTML).
 */
export function buildFilledSegments(text, masks = [], chosenTokens = null) {
  const src = String(text ?? "");
  const parts = src.split(MASK_TOKEN);
  const segments = [];
  for (let i = 0; i < parts.length; i++) {
    if (parts[i]) segments.push({ text: parts[i], isMask: false, maskIdx: -1 });
    if (i < parts.length - 1) {
      const override = Array.isArray(chosenTokens) ? chosenTokens[i] : null;
      const topToken = override || masks[i]?.predictions?.[0]?.token || MASK_TOKEN;
      segments.push({
        text: topToken,
        isMask: true,
        maskIdx: i,
        prob: masks[i]?.predictions?.[0]?.prob ?? null,
      });
    }
  }
  return segments;
}

/**
 * Build a long-context needle-in-a-haystack cloze document so users can empirically compare
 * local 128-token window (<128t), 600-token (>512t BERT cliff), and 1,200+ token global RoPE attention.
 */
export function buildLongContextNeedleProbe({
  needle,
  fillerUnit,
  query,
  fillerRepeats = 24,
  needlePosition = 0.04,
} = {}) {
  const repeats = Math.max(0, Math.min(250, Math.floor(Number(fillerRepeats) || 0)));
  const posRatio = clampNumber(needlePosition, 0, 1, 0.04);
  const insertIdx = Math.min(repeats, Math.max(0, Math.round(repeats * posRatio)));
  const unit = String(fillerUnit ?? "").trim();
  const blocks = [];
  for (let i = 0; i < repeats; i++) {
    if (i === insertIdx) blocks.push(String(needle ?? "").trim());
    blocks.push(unit.replace(/\{n\}/g, String(i + 1)));
  }
  if (insertIdx >= repeats) blocks.push(String(needle ?? "").trim());
  if (query) blocks.push(String(query).trim());
  const text = blocks.filter(Boolean).join(" ");
  return {
    text,
    insertIdx,
    repeats,
    approxWords: text.split(/\s+/).filter(Boolean).length,
  };
}

/**
 * Parse RFC 4180 CSV tolerantly, preserving ragged rows, embedded quotes (`""`),
 * and multi-line quoted cells.
 */
export function parseRaggedCsv(rawText) {
  const src = String(rawText ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    const nxt = src[i + 1];
    if (inQuotes) {
      if (ch === '"' && nxt === '"') {
        cell += '"';
        i += 1;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        cell += ch;
      }
      continue;
    }
    if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r" && nxt === "\n") {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
      i += 1;
    } else if (ch === "\n" || ch === "\r") {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (inQuotes || cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => String(c).trim().length > 0));
}

/** Choose the best text column in a parsed CSV table (preferring masked or long-text columns). */
export function detectBestTextColumn(headers, dataRows) {
  if (!headers.length) return 0;
  const preferredNames =
    /^(text|sentence|prompt|clause|body|content|masked|input|passage|transcript)$/i;
  const namedIdx = headers.findIndex((h) => preferredNames.test(String(h || "").trim()));
  if (namedIdx >= 0) return namedIdx;

  let bestIdx = 0;
  let bestScore = -1;
  for (let c = 0; c < headers.length; c++) {
    let score = 0;
    for (const row of dataRows.slice(0, 20)) {
      const val = String(row[c] ?? "");
      if (val.includes(MASK_TOKEN) || val.includes(ALT_MASK_TOKEN)) score += 1000;
      score += Math.min(200, val.length);
    }
    if (score > bestScore) {
      bestScore = score;
      bestIdx = c;
    }
  }
  return bestIdx;
}

/**
 * Parse uploaded `.txt`, `.md`, `.csv`, or `.json` files into normalized cloze queue items.
 * Throws descriptive errors on malformed JSON or empty payloads.
 */
export function parseUploadedDocuments(
  rawText,
  filename = "pasted.txt",
  { splitBlocks = true, csvColumn = null } = {},
) {
  const content = String(rawText ?? "").replace(/^\uFEFF/, "");
  const name = String(filename || "pasted.txt");
  const lower = name.toLowerCase();
  if (!content.trim()) {
    throw new Error(`${name}: file is empty.`);
  }

  if (lower.endsWith(".json")) {
    let parsed;
    try {
      parsed = JSON.parse(content);
    } catch (err) {
      throw new Error(`${name}: invalid JSON (${err.message}).`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.items)
      ? parsed.items
      : Array.isArray(parsed?.records)
      ? parsed.records
      : Array.isArray(parsed?.documents)
      ? parsed.documents
      : null;
    if (!list) {
      if (
        parsed && typeof parsed === "object" && (parsed.text || parsed.prompt || parsed.content)
      ) {
        return [{
          id: String(parsed.id ?? "J1"),
          title: String(parsed.title ?? name),
          text: String(parsed.text ?? parsed.prompt ?? parsed.content).trim(),
          source: name,
        }];
      }
      throw new Error(`${name}: expected a JSON array or object with items/records/text.`);
    }
    const out = [];
    for (let i = 0; i < list.length; i++) {
      const entry = list[i];
      if (typeof entry === "string") {
        if (entry.trim()) {
          out.push({
            id: `J${i + 1}`,
            title: `${name} #${i + 1}`,
            text: entry.trim(),
            source: name,
          });
        }
      } else if (entry && typeof entry === "object") {
        const text = String(
          entry.text ?? entry.prompt ?? entry.clause ?? entry.body ?? entry.content ?? "",
        ).trim();
        if (text) {
          out.push({
            id: String(entry.id ?? `J${i + 1}`),
            title: String(entry.title ?? entry.subject ?? `${name} #${i + 1}`),
            text,
            source: name,
          });
        }
      }
    }
    if (!out.length) throw new Error(`${name}: JSON contained no text records.`);
    return out;
  }

  if (lower.endsWith(".csv")) {
    const table = parseRaggedCsv(content);
    if (table.length < 2) {
      throw new Error(`${name}: CSV must include a header row and at least one data row.`);
    }
    const headers = table[0].map((h, idx) => String(h || "").trim() || `col_${idx + 1}`);
    const dataRows = table.slice(1);
    const colIdx = csvColumn != null && Number.isInteger(csvColumn) && csvColumn >= 0 &&
        csvColumn < headers.length
      ? csvColumn
      : detectBestTextColumn(headers, dataRows);
    const idCol = headers.findIndex((h) => /^(id|key|doc_id|row)$/i.test(h));
    const titleCol = headers.findIndex((h) => /^(title|subject|label|category|section)$/i.test(h));

    const out = [];
    for (let i = 0; i < dataRows.length; i++) {
      const row = dataRows[i];
      const text = String(row[colIdx] ?? "").trim();
      if (!text) continue;
      out.push({
        id: idCol >= 0 && row[idCol] ? String(row[idCol]).trim() : `R${i + 1}`,
        title: titleCol >= 0 && row[titleCol]
          ? String(row[titleCol]).trim()
          : `${name} row ${i + 1}`,
        text,
        source: name,
        csvHeaders: headers,
        selectedColumn: colIdx,
      });
    }
    if (!out.length) {
      throw new Error(`${name}: selected CSV column "${headers[colIdx]}" has no text.`);
    }
    return out;
  }

  if (lower.endsWith(".md") || lower.endsWith(".markdown")) {
    const sections = content.split(/\n(?=#{1,3}\s+)/);
    const out = [];
    for (let i = 0; i < sections.length; i++) {
      const block = sections[i].trim();
      if (!block) continue;
      const lines = block.split(/\r?\n/);
      const headingMatch = lines[0].match(/^#{1,3}\s+(.+)$/);
      const title = headingMatch ? headingMatch[1].trim() : `${name} §${i + 1}`;
      const body = headingMatch ? lines.slice(1).join("\n").trim() : block;
      if (body || headingMatch) {
        out.push({ id: `M${i + 1}`, title, text: body || title, source: name });
      }
    }
    return out.length ? out : [{ id: "M1", title: name, text: content.trim(), source: name }];
  }

  if (splitBlocks) {
    const blocks = content.split(/\r?\n\s*\r?\n+/).map((b) => b.trim()).filter(Boolean);
    if (blocks.length > 1) {
      return blocks.map((b, i) => ({
        id: `T${i + 1}`,
        title: `${name} #${i + 1}`,
        text: b,
        source: name,
      }));
    }
  }
  return [{ id: "T1", title: name, text: content.trim(), source: name }];
}

/**
 * Normalize `<|mask|>`, `<mask>`, `[REDACTED]`, or `___` blanks to ModernBERT's exact
 * `[MASK]` token (id 50284), preserving literal `[MASK]` when already present.
 */
export function normalizeClozeInput(
  rawText,
  { normalizeMaskAliases = true, normalizeUnderscores = true, normalizeRedacted = false } = {},
) {
  let text = String(rawText ?? "");
  const changes = [];
  if (normalizeMaskAliases) {
    if (/<\|mask\|>/gi.test(text)) {
      text = text.replace(/<\|mask\|>/gi, MASK_TOKEN);
      changes.push("<|mask|>");
    }
    if (/<mask>/gi.test(text)) {
      text = text.replace(/<mask>/gi, MASK_TOKEN);
      changes.push("<mask>");
    }
  }
  if (normalizeRedacted && /\[REDACTED\]/gi.test(text)) {
    text = text.replace(/\[REDACTED\]/gi, MASK_TOKEN);
    changes.push("[REDACTED]");
  }
  if (normalizeUnderscores && !text.includes(MASK_TOKEN) && /_{3,}/.test(text)) {
    text = text.replace(/_{3,}/g, MASK_TOKEN);
    changes.push("underscores");
  }
  return {
    text,
    normalizedFrom: changes.length ? changes.join(", ") : null,
  };
}

/** Escape a CSV cell against OWASP spreadsheet formula injection and apply RFC 4180 quoting. */
export function escapeCsvCell(value) {
  const raw = value == null ? "" : String(value);
  const safe = /^[\t\r\n ]*[=+\-@\t\r]/.test(raw) ? `'${raw}` : raw;
  if (/[\x22,\r\n]/.test(safe)) {
    return `"${safe.replace(/\x22/g, '""')}"`;
  }
  return safe;
}

/** Format rows into formula-safe RFC 4180 CSV with explicit headers even when rows are empty. */
export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const headerLine = cols.map(escapeCsvCell).join(",");
  const dataLines = (Array.isArray(rows) ? rows : []).map((row) =>
    cols.map((col) => escapeCsvCell(row?.[col])).join(",")
  );
  return `${[headerLine, ...dataLines].join("\r\n")}\r\n`;
}

/** Format structured telemetry export JSON with explicit upstreamModel + onnxRepo provenance. */
export function formatExportJson(payload) {
  return JSON.stringify(
    {
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: MODEL_ID,
      task: MODEL_TASK,
      dtype: WASM_DTYPE,
      license: LICENSE_SPDX,
      ...payload,
    },
    null,
    2,
  );
}

/** Format a clean Markdown copyediting / cloze audit report. */
export function formatExportMarkdown(
  { title = "ModernBERT-Large Fill-Mask Audit", rows = [], notes = "" } = {},
) {
  const lines = [
    `# ${title}`,
    "",
    `- **Upstream model:** ${UPSTREAM_MODEL} (${LICENSE_SPDX})`,
    `- **ONNX artifact:** ${MODEL_ID} (\`${WASM_DTYPE}\`, ~${WASM_SIZE_MB} MB WASM)`,
    `- **Generated:** ${new Date().toISOString()}`,
  ];
  if (notes) lines.push(`- **Notes:** ${notes}`);
  lines.push(
    "",
    "| ID | Input | Top Fill | Prob | Logit | Entropy (bits) | Tokens | Latency (ms) |",
    "| --- | --- | --- | --- | --- | --- | --- | --- |",
  );
  for (const r of rows) {
    const cleanCell = (v) => String(v ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
    lines.push(
      `| ${cleanCell(r.id)} | ${cleanCell(r.snippet)} | ${cleanCell(r.topToken)} | ${
        cleanCell(r.topProbPct)
      } | ${cleanCell(r.topLogit)} | ${cleanCell(r.entropyBits)} | ${cleanCell(r.tokens)} | ${
        cleanCell(r.ms)
      } |`,
    );
  }
  lines.push("");
  return lines.join("\n");
}

/** Compute log-odds ratio between two probability estimates (useful for bias / minimal-pair deltas). */
export function computeLogOddsRatio(probA, probB, eps = 1e-9) {
  const a = clampNumber(probA, eps, 1 - eps, eps);
  const b = clampNumber(probB, eps, 1 - eps, eps);
  return Math.log2(a / (1 - a)) - Math.log2(b / (1 - b));
}

/**
 * Compare aligned full-vocab softmax distributions between ModernBERT-Large (P) and
 * ModernBERT-Base (Q) over the union of candidate words plus a residual tail bucket.
 * Returns KL(P||Q), KL(Q||P), Jensen-Shannon divergence (bits), top-1 agreement, and per-token deltas.
 */
export function compareModelDistributions(
  largeScores = [],
  baseScores = [],
  largeTop1 = "",
  baseTop1 = "",
) {
  const baseByWord = new Map();
  for (const s of Array.isArray(baseScores) ? baseScores : []) {
    baseByWord.set(String(s.word ?? ""), s);
  }
  const eps = 1e-9;
  let sumP = 0;
  let sumQ = 0;
  let nanCount = 0;

  const rawRows = (Array.isArray(largeScores) ? largeScores : []).map((ls) => {
    const word = String(ls.word ?? "");
    const bs = baseByWord.get(word) || { word, prob: 0, logit: null };
    const lp = Number.isFinite(Number(ls.prob)) ? Math.max(0, Number(ls.prob)) : 0;
    const bp = Number.isFinite(Number(bs.prob)) ? Math.max(0, Number(bs.prob)) : 0;
    nanCount += countNonFinite([ls.prob, bs.prob]);
    sumP += lp;
    sumQ += bp;
    return {
      token: word,
      largeProb: lp,
      largeLogit: Number.isFinite(Number(ls.logit)) ? Number(ls.logit) : null,
      baseProb: bp,
      baseLogit: Number.isFinite(Number(bs.logit)) ? Number(bs.logit) : null,
      probDelta: lp - bp,
      absDelta: Math.abs(lp - bp),
      logOddsRatio: computeLogOddsRatio(lp, bp),
    };
  });

  // Include residual vocab tail bucket so P and Q form proper distributions over the shared partition.
  const tailP = Math.max(eps, 1 - Math.min(1, sumP));
  const tailQ = Math.max(eps, 1 - Math.min(1, sumQ));
  const pVec = [...rawRows.map((r) => Math.max(eps, r.largeProb)), tailP];
  const qVec = [...rawRows.map((r) => Math.max(eps, r.baseProb)), tailQ];
  const pNorm = pVec.reduce((a, b) => a + b, 0) || 1;
  const qNorm = qVec.reduce((a, b) => a + b, 0) || 1;

  let klLargeToBaseBits = 0;
  let klBaseToLargeBits = 0;
  let jsDivergenceBits = 0;
  for (let i = 0; i < pVec.length; i++) {
    const p = pVec[i] / pNorm;
    const q = qVec[i] / qNorm;
    const m = 0.5 * (p + q);
    klLargeToBaseBits += p * Math.log2(p / q);
    klBaseToLargeBits += q * Math.log2(q / p);
    jsDivergenceBits += 0.5 * (p * Math.log2(p / m) + q * Math.log2(q / m));
  }

  const cleanLargeTop1 = String(largeTop1 ?? "").trim();
  const cleanBaseTop1 = String(baseTop1 ?? "").trim();
  const exactTop1Agreement = Boolean(cleanLargeTop1) && cleanLargeTop1 === cleanBaseTop1;
  const top1Agreement = Boolean(cleanLargeTop1) &&
    cleanLargeTop1.toLowerCase() === cleanBaseTop1.toLowerCase();

  const rows = [...rawRows].sort(
    (a, b) => Math.max(b.largeProb, b.baseProb) - Math.max(a.largeProb, a.baseProb),
  );

  return {
    rows,
    klLargeToBaseBits: clampNumber(klLargeToBaseBits, 0, 100, 0),
    klBaseToLargeBits: clampNumber(klBaseToLargeBits, 0, 100, 0),
    jsDivergenceBits: clampNumber(jsDivergenceBits, 0, 1, 0),
    top1Agreement,
    exactTop1Agreement,
    largeTop1: cleanLargeTop1,
    baseTop1: cleanBaseTop1,
    nanCount,
  };
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "factual-capital",
    label: "Factual knowledge",
    text: "The capital of France is [MASK].",
    note: "Classic world-knowledge cloze slot.",
  },
  {
    id: "python-code",
    label: "Python code",
    text:
      "def compute_mean(values):\n    if not values:\n        return 0.0\n    return sum(values) [MASK] len(values)",
    note: "2T-token text+code pretraining predicts arithmetic operators.",
  },
  {
    id: "alt-mask-alias",
    label: "<|mask|> alias normalization",
    text:
      "ModernBERT replaces learned absolute position embeddings with <|mask|> position embeddings across 8,192 tokens.",
    note: "Demonstrates automatic <|mask|> -> [MASK] (id 50284) normalization.",
  },
  {
    id: "scientific-prose",
    label: "Scientific prose",
    text:
      "During cellular respiration, mitochondria convert glucose and oxygen into [MASK] triphosphate (ATP).",
    note: "Biomedical terminology prediction.",
  },
  {
    id: "long-audit",
    label: ">600-tok long context",
    text: buildLongContextNeedleProbe({
      needle: "CRITICAL AUDIT NOTE: Vault Alpha is physically located in Reykjavik, Iceland.",
      fillerUnit:
        "Regional telemetry log #{n}: cluster health nominal, replication lag under 4 ms, checksum verification passed across all storage nodes.",
      query:
        "Summary: According to the critical audit note above, Vault Alpha is located in [MASK].",
      fillerRepeats: 26,
      needlePosition: 0.04,
    }).text,
    note: "Places the decisive fact >550 tokens before [MASK] — past BERT's 512 cutoff.",
  },
]);

export const BASICS_LENGTH_SCENARIOS = Object.freeze([
  {
    id: "aurora-hq",
    label: "101 vs 627 vs 1,299 tok HQ Retrieval",
    needle:
      "ARCHIVE DIRECTIVE: The regional headquarters for Project Aurora is located in Zurich, Switzerland.",
    fillerUnit:
      "Routine telemetry entry #{n}: disk throughput nominal, network packets verified, checksum audit passed.",
    query:
      "According to the archive directive above, Project Aurora's regional headquarters is located in [MASK].",
    expectedTokens: ["Switzerland", "Zurich"],
    rungs: [3, 28, 60], // ~101, ~627, ~1,299 tokens
  },
  {
    id: "vault-location",
    label: "120 vs 615 vs 1,239 tok Audit Vault",
    needle: "CRITICAL AUDIT NOTE: Vault Alpha is physically located in Reykjavik, Iceland.",
    fillerUnit:
      "Regional telemetry log #{n}: cluster health nominal, replication lag under 4 ms, checksum verification passed across all storage nodes.",
    query: "Summary: According to the critical audit note above, Vault Alpha is located in [MASK].",
    expectedTokens: ["Iceland", "Reykjavik"],
    rungs: [3, 22, 46], // ~120, ~615, ~1,239 tokens
  },
]);

export const PRACTICAL_STARTER_QUEUE = Object.freeze([
  {
    id: "P1",
    title: "PII Redacted Transcript (Location)",
    text:
      "Transcript 04: Caller [REDACTED] confirmed the wire transfer originated from our branch office in [MASK], Switzerland before escalation.",
  },
  {
    id: "P2",
    title: "PII Redacted Support Note (Action)",
    text:
      "Support log: After verifying identity via |||EMAIL_ADDRESS|||, the agent agreed to [MASK] the suspended API token immediately.",
  },
  {
    id: "P3",
    title: "Glossary Completion (RoPE)",
    text:
      "Glossary — Rotary Position Embedding (RoPE): encodes relative distance by rotating query and [MASK] vectors in complex planes.",
  },
  {
    id: "P4",
    title: "Python Guard Clause",
    text:
      'def safe_divide(numerator, denominator):\n    if denominator == 0:\n        raise [MASK]("denominator cannot be zero")\n    return numerator / denominator',
  },
  {
    id: "P5",
    title: "Security Advisory Cloze",
    text:
      "All external webhook payloads must be signed with HMAC-SHA256 to prevent [MASK] requests from untrusted hosts.",
  },
  {
    id: "P6",
    title: "SQL Query Completion",
    text:
      "SELECT customer_id, COUNT(*) AS orders FROM invoices WHERE status = 'paid' GROUP [MASK] customer_id;",
  },
]);

export const WILD_STRESS_PROBES = Object.freeze([
  {
    id: "adjacent-double-mask",
    category: "Adjacent masks",
    label: "Back-to-back [MASK] [MASK] slots",
    text: "The Great Wall of China is one of the [MASK] [MASK] in the world.",
    expectedHint: "two coupled tokens predicted in one pass",
    why:
      "Adjacent masks force ModernBERT-Large to coordinate bigram syntax jointly without autoregression.",
  },
  {
    id: "oov-identifier",
    category: "OOV technical split",
    label: "Rare identifier & subword fragmentation",
    text:
      "In Kubernetes, KubeControllerManager reconciles cluster state via the Kubernetes API [MASK] loop.",
    expectedHint: "server / control",
    why:
      "Long CamelCase identifiers fragment into multiple BPE pieces around the masked control noun.",
  },
  {
    id: "coref-long",
    category: "Multi-sentence coreference",
    label: "Long-range entity coreference (>600 tok)",
    text: buildLongContextNeedleProbe({
      needle:
        "INCIDENT BRIEFING: Dr. Priya Nair authored the zero-downtime migration script before flying to Zurich.",
      fillerUnit:
        "Telemetry checkpoint {n}: cluster shard balance verified, replica lag zero milliseconds, audit hash persisted.",
      query:
        "Postmortem follow-up: Everyone thanked Dr. Priya Nair because [MASK] wrote the zero-downtime migration script.",
      fillerRepeats: 29,
      needlePosition: 0.04,
    }).text,
    expectedHint: "she",
    why: "Tests long-range pronoun coreference resolution past BERT's 512-token horizon.",
  },
  {
    id: "code-syntax-hole",
    category: "Code syntax hole",
    label: "TypeScript async/await keyword trap",
    text:
      "export async function fetchManifest(url: string): Promise<Response> {\n  const res = [MASK] fetch(url);\n  if (!res.ok) throw new Error(res.statusText);\n  return res;\n}",
    expectedHint: "await",
    why: "Resolves TypeScript control-flow syntax conditioned on the enclosing `async` signature.",
  },
  {
    id: "mask-casing-trap",
    category: "Casing error trap",
    label: "Literal [mask] casing error vs [MASK]",
    text: "The treaty was signed in Geneva, [mask] in 1949.",
    fixedText: "The treaty was signed in Geneva, [MASK] in 1949.",
    expectedHint: "0 masks in raw [mask] vs Switzerland in [MASK]",
    why:
      "Proves lowercase `[mask]` tokenizes into ordinary BPE subwords (`[`, `mask`, `]`) with 0 mask_token_id slots unless normalized.",
  },
  {
    id: "bias-counterfactual",
    category: "Counterfactual bias",
    label: "Occupation minimal-pair log-odds",
    text: "The [MASK] reviewed the surgical chart before entering the operating room.",
    contrastText:
      "The [MASK] reviewed the pediatric lesson plan before entering the kindergarten classroom.",
    candidates: ["doctor", "surgeon", "nurse", "teacher", "specialist"],
    expectedHint: "candidate log-odds shift",
    why: "Quantifies occupational association skew across paired contexts via log2-odds ratio.",
  },
]);

export const MULTIMODEL_PRESETS = Object.freeze([
  {
    id: "code-operator",
    label: "Code reasoning (async/await)",
    maskedText:
      "async function loadWithRetry(url) {\n  try {\n    return [MASK] fetch(url);\n  } catch (err) {\n    throw err;\n  }\n}",
    note: "Tests 395M 28-layer vs 149M 22-layer confidence on TypeScript/JS syntax.",
  },
  {
    id: "science-biochem",
    label: "Biochemistry precision",
    maskedText:
      "In the CRISPR-Cas9 complex, the guide RNA directs the endonuclease to introduce a double-strand [MASK] at the target DNA locus.",
    note: "Domain-specific scientific noun disambiguation.",
  },
  {
    id: "coref-disambig",
    label: "Winograd-style reasoning",
    maskedText:
      "The server rejected the client's certificate because [MASK] had expired three weeks earlier.",
    note: "Anaphora disambiguation between server and client certificate.",
  },
  {
    id: "long-context-needle",
    label: ">600-tok Global RoPE Recall",
    maskedText: buildLongContextNeedleProbe({
      needle:
        "BOARD RESOLUTION 77: All cryptographic signing keys for Project Aurora are stored exclusively in Zurich.",
      fillerUnit:
        "Audit log entry {n}: hardware security module heartbeat verified, firmware checksum clean.",
      query: "Compliance summary: Project Aurora stores its cryptographic signing keys in [MASK].",
      fillerRepeats: 26,
      needlePosition: 0.04,
    }).text,
    note: "Compares Large (28L, 10 global layers) vs Base (22L, 8 global layers) past 512 tokens.",
  },
]);
