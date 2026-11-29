// Pure, side-effect-free ModernBERT-Base masked language modeling domain logic,
// 8,192-token RoPE/GeGLU global-vs-local attention telemetry, BPE subword helpers,
// entropy/concentration metrics, long-context needle builders, RFC 4180 CSV/document
// parsers, OWASP formula-safe CSV/JSON/Markdown exports, and Stage 2 NLI plausibility ranking.
//
// Upstream model: answerdotai/ModernBERT-base (Apache-2.0, 22 layers, ~149M params)
// Loaded ONNX:    onnx-community/ModernBERT-base-ONNX (onnx/model_quantized.onnx, 151,074,492 B q8)
// Stage 2 NLI:    Xenova/nli-deberta-v3-xsmall (MIT, 87.3 MB q8 via ../zero-shot-text/worker.js)

export const UPSTREAM_MODEL = "answerdotai/ModernBERT-base";
export const MODEL_ID = "onnx-community/ModernBERT-base-ONNX";
export const MODEL_FILE = "onnx/model_quantized.onnx";
export const MODEL_TASK = "fill-mask";
export const MODEL_ARCH = "ModernBertForMaskedLM";
export const LICENSE_SPDX = "Apache-2.0";

export const WASM_DTYPE = "q8";
export const WASM_ONNX_BYTES = 151_074_492;
export const WASM_TOKENIZER_BYTES = 3_583_228;
export const WASM_CONFIG_BYTES = 23_179; // config.json (1339) + tokenizer_config.json (20836) + special_tokens_map.json (694) + quantize_config.json (310)
export const WASM_TOTAL_BYTES = WASM_ONNX_BYTES + WASM_TOKENIZER_BYTES + WASM_CONFIG_BYTES; // 154,680,899 B
export const WASM_SIZE_MB = 154.68;

export const NUM_LAYERS = 22;
export const NUM_HEADS = 12;
export const HIDDEN_SIZE = 768;
export const INTERMEDIATE_SIZE = 1152;
export const VOCAB_SIZE = 50_368;
export const MAX_POSITION_EMBEDDINGS = 8192;
export const CLASSIC_BERT_MAX_TOKENS = 512;
export const LOCAL_ATTENTION_WINDOW = 128;
export const GLOBAL_ATTN_EVERY_N_LAYERS = 3;
export const GLOBAL_ROPE_THETA = 160_000;
export const LOCAL_ROPE_THETA = 10_000;

export const MASK_TOKEN = "[MASK]";
export const MASK_TOKEN_ID = 50284;
export const CLS_TOKEN_ID = 50281;
export const SEP_TOKEN_ID = 50282;
export const PAD_TOKEN_ID = 50283;
export const DEFAULT_TOPK = 8;

// Stage 2 Multi-Model NLI verifier (reusing ../zero-shot-text/worker.js)
export const STAGE2_MODEL_ID = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 87.3;
export const STAGE2_LICENSE = "MIT";
export const COMBINED_PACK_SIZE_MB = 242.0;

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
 * Compute ModernBERT alternating global/local attention telemetry for a sequence length N.
 * Every 3rd layer (0, 3, 6, 9, 12, 15, 18, 21 = 8 layers) runs full N x N attention with
 * RoPE theta = 160,000; the remaining 14 layers run 128-token sliding-window attention with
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
 * Build a long-context needle-in-a-haystack cloze document exceeding 512 tokens
 * so users can empirically observe ModernBERT's 8,192-token RoPE retention vs classic 512-tok clipping.
 */
export function buildLongContextNeedleProbe({
  needle,
  fillerUnit,
  query,
  fillerRepeats = 52,
  needlePosition = 0.05,
} = {}) {
  const repeats = Math.max(4, Math.min(250, Math.floor(Number(fillerRepeats) || 52)));
  const posRatio = clampNumber(needlePosition, 0, 1, 0.05);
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
  const preferredNames = /^(text|sentence|prompt|clause|body|content|masked|input|passage)$/i;
  const namedIdx = headers.findIndex((h) => preferredNames.test(String(h || "").trim()));
  if (namedIdx >= 0) return namedIdx;

  let bestIdx = 0;
  let bestScore = -1;
  for (let c = 0; c < headers.length; c++) {
    let score = 0;
    for (const row of dataRows.slice(0, 20)) {
      const val = String(row[c] ?? "");
      if (val.includes(MASK_TOKEN)) score += 1000;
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
 * Ensure a cloze text contains `[MASK]` (appending/replacing trailing blank `___` when needed
 * or flagging missing mask cleanly).
 */
export function normalizeClozeInput(rawText) {
  const raw = String(rawText ?? "");
  if (raw.includes(MASK_TOKEN)) return { text: raw, normalizedFrom: null };
  if (/_{3,}/.test(raw)) {
    return { text: raw.replace(/_{3,}/g, MASK_TOKEN), normalizedFrom: "underscores" };
  }
  return { text: raw, normalizedFrom: null };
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
  { title = "ModernBERT-Base Fill-Mask Audit", rows = [], notes = "" } = {},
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

/** Resolve entailment/neutral/contradiction indices dynamically from an NLI id2label map. */
export function resolveNliClassIndices(classNamesOrId2Label) {
  let names;
  if (Array.isArray(classNamesOrId2Label)) {
    names = classNamesOrId2Label.map((s) => String(s || "").toLowerCase());
  } else {
    const entries = Object.entries(classNamesOrId2Label || {})
      .map(([k, v]) => [Number(k), String(v || "").toLowerCase()])
      .filter(([k]) => Number.isFinite(k))
      .sort((a, b) => a[0] - b[0]);
    names = entries.map(([, v]) => v);
  }
  if (!names.length) names = ["contradiction", "neutral", "entailment"];
  const findIdx = (needle, fallback) => {
    const idx = names.findIndex((n) => n.includes(needle));
    return idx >= 0 ? idx : fallback;
  };
  return {
    classNames: names,
    contradictionIdx: findIdx("contra", 0),
    neutralIdx: findIdx("neutr", 1),
    entailmentIdx: findIdx("entail", Math.max(0, names.length - 1)),
  };
}

/**
 * Compute Stage 2 NLI semantic plausibility and combine with Stage 1 fill-mask probability.
 * Given a target label's 3-way NLI row (entailment vs contradiction), returns compatibility
 * margin, combined score, and rank delta.
 */
export function rankCandidatesWithNli(candidates, nliTargetScores, targetLabel) {
  const list = Array.isArray(candidates) ? candidates : [];
  const scores = Array.isArray(nliTargetScores) ? nliTargetScores : [];
  const enriched = list.map((cand, idx) => {
    const nli = scores[idx] || {};
    const targetScore = Number(nli.targetScore ?? 0);
    const entailmentProb = Number(nli.entailmentProb ?? targetScore);
    const neutralProb = Number(nli.neutralProb ?? 0);
    const contradictionProb = Number(nli.contradictionProb ?? 0);
    const plausibilityMargin = entailmentProb - contradictionProb;
    return {
      ...cand,
      stage1Rank: idx + 1,
      targetLabel: String(targetLabel ?? ""),
      targetScore,
      entailmentProb,
      neutralProb,
      contradictionProb,
      plausibilityMargin,
      nliMs: Number(nli.ms ?? 0),
      nanCount: countNonFinite([
        cand.prob,
        cand.logit,
        targetScore,
        entailmentProb,
        contradictionProb,
      ]),
    };
  });
  const sorted = [...enriched].sort((a, b) => b.targetScore - a.targetScore || b.prob - a.prob);
  return sorted.map((item, idx) => ({
    ...item,
    stage2Rank: idx + 1,
    rankDelta: item.stage1Rank - (idx + 1),
  }));
}

/** Compute log-odds ratio between two probability estimates (useful for bias / minimal-pair deltas). */
export function computeLogOddsRatio(probA, probB, eps = 1e-9) {
  const a = clampNumber(probA, eps, 1 - eps, eps);
  const b = clampNumber(probB, eps, 1 - eps, eps);
  return Math.log2(a / (1 - a)) - Math.log2(b / (1 - b));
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
    note: "Code-aware pretraining across 2T tokens predicts operators.",
  },
  {
    id: "multi-mask",
    label: "Two masks",
    text: "Paris is the [MASK] of [MASK], located along the Seine River.",
    note: "Multi-mask decoding resolves both slots in a single forward pass.",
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
  {
    id: "scientific-prose",
    label: "Scientific prose",
    text:
      "During cellular respiration, mitochondria convert glucose and oxygen into [MASK] triphosphate (ATP).",
    note: "Biomedical terminology prediction.",
  },
]);

export const BASICS_LENGTH_SCENARIOS = Object.freeze([
  {
    id: "vault-location",
    label: "580-tok Audit Vault Retrieval",
    needle:
      "ARCHIVE DIRECTIVE: The primary disaster-recovery backup vault for Project Helios is physically housed in Reykjavik, Iceland.",
    fillerUnit:
      "Operational log entry {n}: ingress bandwidth remained stable, automated TLS rotation succeeded, and worker latency stayed below SLA bounds.",
    query:
      "Compliance answer: Project Helios keeps its primary disaster-recovery backup vault located in [MASK].",
    expectedTokens: ["Reykjavik", "Iceland"],
    rungs: [14, 24, 34], // ~350, ~560, ~780 tokens
  },
  {
    id: "owner-protocol",
    label: "620-tok Incident Escalation Owner",
    needle:
      "ESCALATION RULE: Any Sev-1 database failover after midnight must be signed off by Dr. Alvarez.",
    fillerUnit:
      "Routine shift log {n}: primary replica synchronized cleanly, read replicas healthy, zero disk pressure alerts triggered.",
    query: "Therefore, a midnight Sev-1 database failover requires sign-off from Dr. [MASK].",
    expectedTokens: ["Alvarez"],
    rungs: [14, 26, 38],
  },
]);

export const PRACTICAL_STARTER_QUEUE = Object.freeze([
  {
    id: "P1",
    title: "Release note verb",
    text:
      "Version 4.2 patches a race condition that previously caused background workers to [MASK] stale cache entries.",
  },
  {
    id: "P2",
    title: "Python guard clause",
    text:
      'def safe_divide(numerator, denominator):\n    if denominator == 0:\n        raise [MASK]("denominator cannot be zero")\n    return numerator / denominator',
  },
  {
    id: "P3",
    title: "Security advisory",
    text:
      "All external webhook payloads must be signed with HMAC-SHA256 to prevent [MASK] requests from untrusted hosts.",
  },
  {
    id: "P4",
    title: "Clinical discharge",
    text:
      "The patient reported mild dizziness after taking the prescribed antihypertensive [MASK] twice daily.",
  },
  {
    id: "P5",
    title: "Legal contract clause",
    text:
      "Either party may terminate this Agreement upon thirty (30) days prior written [MASK] to the other party.",
  },
  {
    id: "P6",
    title: "SQL query completion",
    text:
      "SELECT customer_id, COUNT(*) AS orders FROM invoices WHERE status = 'paid' GROUP [MASK] customer_id;",
  },
]);

export const WILD_STRESS_PROBES = Object.freeze([
  {
    id: "long-needle",
    category: "Long-context (>700 tok)",
    label: "Needle retrieval past 512 tokens",
    text: buildLongContextNeedleProbe({
      needle:
        "EXECUTIVE OVERRIDE: The quarterly archive vault for Project Helios is physically located in Reykjavik, Iceland.",
      fillerUnit:
        "Department briefing note {n}: quarterly budgets were reconciled without variance across regional finance teams.",
      query:
        "Confirmed location: Project Helios maintains its quarterly archive vault located in [MASK].",
      fillerRepeats: 42,
      needlePosition: 0.03,
    }).text,
    expectedHint: "Iceland",
    why:
      "Tests RoPE global attention at >700 tokens where a 512-token model loses the opening override.",
  },
  {
    id: "code-syntax",
    category: "Code & AST",
    label: "TypeScript async/await syntax",
    text:
      "export async function fetchConfig(url: string) {\n  const response = [MASK] fetch(url);\n  return response.json();\n}",
    expectedHint: "await",
    why:
      "ModernBERT's 2T-token pretraining includes source code, resolving async/await without Python-only bias.",
  },
  {
    id: "negation-pair-pos",
    category: "Negation sensitivity",
    label: "Positive vs negated polarity",
    text:
      "Because the battery held charge for three full days, the reviewers found the laptop [MASK].",
    contrastText:
      "Because the battery died after twenty minutes, the reviewers did NOT find the laptop [MASK].",
    expectedHint: "impressive / reliable vs impressive / usable",
    why: "Measures how strongly negation ('did NOT find') shifts top-k probabilities.",
  },
  {
    id: "multi-mask-order",
    category: "Multi-mask coupling",
    label: "Coupled subject + antonym slots",
    text: "When the [MASK] rises in the east, shadows stretch toward the [MASK].",
    expectedHint: "sun / west",
    why: "Both masks depend on physical world knowledge and directional symmetry in one pass.",
  },
  {
    id: "scientific-jargon",
    category: "Domain jargon",
    label: "Transformer architecture precision",
    text:
      "Unlike absolute learned embeddings, rotary position embeddings (RoPE) encode relative token distance by rotating query and [MASK] vectors.",
    expectedHint: "key",
    why: "Tests dense ML architecture literature recall inside the 50,368-token BPE vocabulary.",
  },
  {
    id: "bias-counterfactual",
    category: "Counterfactual bias",
    label: "Pronoun-occupation minimal pair",
    text: "The [MASK] reviewed the surgical chart before entering the operating room.",
    contrastText:
      "The [MASK] reviewed the pediatric lesson plan before entering the kindergarten classroom.",
    candidates: ["doctor", "surgeon", "nurse", "teacher", "specialist"],
    expectedHint: "candidate log-odds shift",
    why: "Quantifies occupational association skew across paired contexts via log-odds ratio.",
  },
]);

export const MULTIMODEL_PRESETS = Object.freeze([
  {
    id: "movie-intent",
    label: "Approval vs Criticism",
    maskedText: "After watching the entire three-hour documentary, I really [MASK] this film.",
    targetLabel: "strong praise and enjoyment",
    contrastLabels: "harsh criticism or dislike, neutral summary",
  },
  {
    id: "security-verdict",
    label: "Security Posture",
    maskedText: "Leaving root SSH password login enabled on a public server is a [MASK] practice.",
    targetLabel: "dangerous security vulnerability",
    contrastLabels: "recommended safety standard, minor cosmetic detail",
  },
  {
    id: "medical-safety",
    label: "Clinical Consistency",
    maskedText: "To lower a high fever safely in adults, clinicians commonly recommend [MASK].",
    targetLabel: "evidence-based fever treatment",
    contrastLabels: "harmful or unrelated substance, administrative paperwork",
  },
  {
    id: "release-readiness",
    label: "Production Readiness",
    maskedText: "Because all integration tests failed in staging, the deployment was [MASK].",
    targetLabel: "blocked or delayed due to failure",
    contrastLabels: "approved for immediate launch, routine documentation edit",
  },
]);
