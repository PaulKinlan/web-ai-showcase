// Pure, side-effect-free logic, model metadata, Intl.Segmenter("ja") wakati-gaki
// preprocessing, SentencePiece display, distribution metrics, finite IME candidate
// scoring, RFC 4180 ragged CSV parser, OWASP formula-safe exports, and Stage 2
// cross-lingual semantic reranking for models/deberta-v2-tiny-japanese-ime-web/.

// ── 1. Grounded Model Metadata & ?blobs=true Artifact Sizes ──────────────────

export const UPSTREAM_MODEL_ID = "ku-nlp/deberta-v2-tiny-japanese";
export const UPSTREAM_REVISION = "0427645e8cf44ee83b4a0b5f4498274d89e02adb";
export const ONNX_MODEL_ID = "limoXD/deberta-v2-tiny-japanese-ime-web";
export const MODEL_LICENSE = "CC BY-SA 4.0";
export const PIPELINE_TASK = "fill-mask";
export const RUNTIME_PIN = "4.3.0";

export const WASM_DTYPE = "q8";
export const ONNX_SIZE_BYTES = 15_601_952;
export const TOKENIZER_SIZE_BYTES = 2_407_023;
export const CONFIG_BYTES = 940 + 1_375 + 1_022 + 797;
export const TOTAL_SIZE_BYTES = ONNX_SIZE_BYTES + TOKENIZER_SIZE_BYTES + CONFIG_BYTES;
export const WASM_SIZE_MB = 18.01;

export const NUM_LAYERS = 3;
export const HIDDEN_SIZE = 192;
export const NUM_HEADS = 3;
export const INTERMEDIATE_SIZE = 768;
export const VOCAB_SIZE = 32_000;
export const MAX_SEQ_LEN = 512;

export const MASK_TOKEN = "[MASK]";
export const PAD_TOKEN_ID = 0;
export const CLS_TOKEN_ID = 1;
export const SEP_TOKEN_ID = 2;
export const UNK_TOKEN_ID = 3;
export const MASK_TOKEN_ID = 4;

export const STAGE2_UPSTREAM_ID = "intfloat/multilingual-e5-small";
export const STAGE2_MODEL_ID = "Xenova/multilingual-e5-small";
export const STAGE2_LICENSE = "MIT";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 118;
export const STAGE2_DIM = 384;
export const COMBINED_SIZE_MB = 136.01;

export const MAX_BATCH_ROWS = 60;

// ── 2. Native Browser Intl.Segmenter("ja") Wakati-gaki Preprocessing ─────────

let cachedJaSegmenter = null;

function getJaWordSegmenter() {
  if (cachedJaSegmenter !== null) return cachedJaSegmenter;
  if (typeof Intl !== "undefined" && typeof Intl.Segmenter === "function") {
    try {
      cachedJaSegmenter = new Intl.Segmenter("ja", { granularity: "word" });
      return cachedJaSegmenter;
    } catch {
      cachedJaSegmenter = false;
      return null;
    }
  }
  cachedJaSegmenter = false;
  return null;
}

/**
 * Segment unsegmented Japanese text into space-delimited wakati-gaki tokens using
 * the browser's native Intl.Segmenter("ja", { granularity: "word" }) while keeping
 * every [MASK] sentinel intact.
 */
export function segmentJapaneseWakati(text, { enabled = true } = {}) {
  const original = String(text ?? "");
  const trimmed = original.trim();
  if (!trimmed) {
    return {
      original,
      segmented: "",
      changed: false,
      segmentCount: 0,
      segments: [],
      usedSegmenter: false,
    };
  }
  if (!enabled) {
    const rawParts = trimmed.split(/\s+/).filter(Boolean);
    return {
      original,
      segmented: trimmed,
      changed: false,
      segmentCount: rawParts.length,
      segments: rawParts,
      usedSegmenter: false,
    };
  }

  const segmenter = getJaWordSegmenter();
  const parts = trimmed.split(/(\[MASK\])/g);
  const outTokens = [];

  for (const part of parts) {
    if (!part) continue;
    if (part === MASK_TOKEN) {
      outTokens.push(MASK_TOKEN);
      continue;
    }
    if (segmenter) {
      for (const seg of segmenter.segment(part)) {
        const token = seg.segment.trim();
        if (token) outTokens.push(token);
      }
    } else {
      for (const piece of part.trim().split(/\s+/)) {
        if (piece) outTokens.push(piece);
      }
    }
  }

  const segmented = outTokens.join(" ");
  return {
    original,
    segmented,
    changed: segmented !== trimmed,
    segmentCount: outTokens.length,
    segments: outTokens,
    usedSegmenter: Boolean(segmenter),
  };
}

const CJK_OR_KANA_RE = /[\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff01-\uff60]/;

/**
 * Collapse wakati-gaki spaces between Japanese characters for natural display
 * while preserving spaces between ASCII/Latin words.
 */
export function unsegmentJapanese(text) {
  const src = String(text ?? "").trim();
  if (!src) return "";
  const parts = src.split(/\s+/);
  let out = "";
  for (let i = 0; i < parts.length; i++) {
    const cur = parts[i];
    if (!cur) continue;
    if (i === 0 || !out) {
      out = cur;
      continue;
    }
    const prevLast = out[out.length - 1];
    const curFirst = cur[0];
    const keepSpace = !CJK_OR_KANA_RE.test(prevLast) && !CJK_OR_KANA_RE.test(curFirst);
    out += (keepSpace ? " " : "") + cur;
  }
  return out;
}

// ── 3. Mask Validation & SentencePiece Helpers ───────────────────────────────

export function countMaskTokens(text) {
  const src = String(text ?? "");
  let count = 0;
  let pos = 0;
  while (true) {
    const idx = src.indexOf(MASK_TOKEN, pos);
    if (idx === -1) break;
    count += 1;
    pos = idx + MASK_TOKEN.length;
  }
  return count;
}

export function validateClozeText(text, { requireSingle = true } = {}) {
  const src = String(text ?? "").trim();
  if (!src) {
    return { ok: false, maskCount: 0, error: "Enter a Japanese sentence containing [MASK]." };
  }
  const maskCount = countMaskTokens(src);
  if (maskCount === 0) {
    return {
      ok: false,
      maskCount: 0,
      error: "No [MASK] token found. Insert [MASK] where you want DeBERTa-v2 to predict.",
    };
  }
  if (requireSingle && maskCount > 1) {
    return {
      ok: false,
      maskCount,
      error: `Found ${maskCount} [MASK] tokens. This view expects exactly one [MASK] (use Wild Lab for multi-mask).`,
    };
  }
  return { ok: true, maskCount, error: null };
}

export function applyFillMaskSlot(text, replacement, { slotIndex = 0 } = {}) {
  const src = String(text ?? "");
  const fill = String(replacement ?? "").trim();
  let seen = 0;
  return src.replace(/\[MASK\]/g, (match) => {
    const cur = seen++;
    return cur === slotIndex ? fill : match;
  });
}

export function applyFillMaskSlots(text, replacements = []) {
  const src = String(text ?? "");
  let seen = 0;
  return src.replace(/\[MASK\]/g, (match) => {
    const rep = replacements[seen++];
    return typeof rep === "string" && rep.length > 0 ? rep.trim() : match;
  });
}

const SPECIAL_TOKENS = new Set(["[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]"]);

export function formatSentencePieceDisplay(tokenStr, rawPiece = "") {
  const piece = String(rawPiece || tokenStr || "");
  const isSpecial = SPECIAL_TOKENS.has(piece) || SPECIAL_TOKENS.has(String(tokenStr || ""));
  const isMask = piece === MASK_TOKEN || tokenStr === MASK_TOKEN;
  const isWordStart = !isSpecial && piece.startsWith("\u2581");
  const isSpaceMarker = piece === "\u2581";
  const cleaned = isSpecial
    ? piece
    : String(tokenStr || piece).replace(/^\u2581/, "").trim();
  const display = isSpaceMarker ? "\u2581 (space)" : (cleaned || piece || "(empty)");
  return {
    display,
    rawPiece: piece,
    isSpecial,
    isMask,
    isWordStart,
    isContinuation: !isSpecial && !isWordStart,
    isSpaceMarker,
  };
}

export function buildSubwordChips(tokens = []) {
  return tokens.map((tok, index) => {
    const id = Number(tok?.id ?? -1);
    const piece = String(tok?.piece ?? "");
    const info = formatSentencePieceDisplay(piece, piece);
    return {
      index,
      id,
      ...info,
    };
  });
}

// ── 4. Distribution Metrics & Finite IME Candidate Scoring ───────────────────

export function computeDistributionMetrics(predictions = [], fullEntropyBits = null) {
  let nanCount = 0;
  const clean = predictions.map((p, idx) => {
    const prob = Number(p?.prob ?? p?.score ?? 0);
    const rawLogit = p?.rawLogit == null ? null : Number(p.rawLogit);
    if (!Number.isFinite(prob)) nanCount += 1;
    if (rawLogit !== null && !Number.isFinite(rawLogit)) nanCount += 1;
    const fmt = formatSentencePieceDisplay(p?.token_str ?? "", p?.rawPiece ?? "");
    return {
      rank: idx + 1,
      token: Number(p?.token ?? -1),
      token_str: fmt.display,
      rawPiece: fmt.rawPiece,
      isWordStart: fmt.isWordStart,
      prob: Number.isFinite(prob) ? prob : 0,
      rawLogit: rawLogit !== null && Number.isFinite(rawLogit) ? rawLogit : null,
      sequence: String(p?.sequence ?? ""),
    };
  });

  const top = clean[0] || null;
  const topkMass = clean.reduce((acc, item) => acc + item.prob, 0);

  let entropyBits = Number.isFinite(fullEntropyBits) ? Number(fullEntropyBits) : 0;
  if (!Number.isFinite(fullEntropyBits)) {
    let h = 0;
    for (const item of clean) {
      if (item.prob > 0) h -= item.prob * Math.log2(item.prob);
    }
    entropyBits = h;
  }

  return {
    predictions: clean,
    topToken: top ? top.token_str : "–",
    topProb: top ? top.prob : 0,
    topLogit: top ? top.rawLogit : null,
    entropyBits,
    topkMass,
    nanCount,
  };
}

/**
 * Normalize raw logits across a finite set of IME candidate entries
 * ({ text, tokenId, rawLogit, vocabProb, multiToken, pieceCount }) so the UI
 * displays honest relative candidate probability alongside full-vocab probability.
 */
export function normalizeFiniteCandidateScores(entries = []) {
  const scored = entries.filter((e) => e && Number.isFinite(e.rawLogit));
  let maxLogit = -Infinity;
  for (const e of scored) {
    if (e.rawLogit > maxLogit) maxLogit = e.rawLogit;
  }
  let sumExp = 0;
  for (const e of scored) {
    sumExp += Math.exp(e.rawLogit - maxLogit);
  }
  if (!(sumExp > 0)) sumExp = 1;

  const enriched = entries.map((e) => {
    const finite = Number.isFinite(e?.rawLogit);
    const relativeProb = finite ? Math.exp(e.rawLogit - maxLogit) / sumExp : 0;
    return {
      text: String(e?.text ?? ""),
      tokenId: e?.tokenId ?? null,
      rawPiece: String(e?.rawPiece ?? ""),
      rawLogit: finite ? Number(e.rawLogit) : null,
      vocabProb: Number.isFinite(e?.vocabProb) ? Number(e.vocabProb) : null,
      relativeProb,
      multiToken: Boolean(e?.multiToken),
      pieceCount: Number(e?.pieceCount ?? 0),
      foundInVocab: finite,
    };
  });

  enriched.sort((a, b) => {
    if (a.foundInVocab !== b.foundInVocab) return a.foundInVocab ? -1 : 1;
    return (b.rawLogit ?? -Infinity) - (a.rawLogit ?? -Infinity);
  });

  return enriched.map((item, idx) => ({ ...item, rank: idx + 1 }));
}

export function parseCandidateList(raw) {
  return [...new Set(
    String(raw ?? "")
      .split(/[,、，\n]+/)
      .map((s) => s.trim())
      .filter(Boolean),
  )].slice(0, 12);
}

// ── 5. Wakati Comparison & Perturbation Helpers ──────────────────────────────

export function analyzeWakatiDelta(rawResult, segResult) {
  const rawTop = rawResult?.topToken || "–";
  const segTop = segResult?.topToken || "–";
  const rawProb = Number(rawResult?.topProb ?? 0);
  const segProb = Number(segResult?.topProb ?? 0);
  const rawEnt = Number(rawResult?.entropyBits ?? 0);
  const segEnt = Number(segResult?.entropyBits ?? 0);
  const rawToks = Number(rawResult?.tokenCount ?? 0);
  const segToks = Number(segResult?.tokenCount ?? 0);
  return {
    rawTop,
    segTop,
    topChanged: rawTop !== segTop,
    probDeltaPts: (segProb - rawProb) * 100,
    entropyDeltaBits: segEnt - rawEnt,
    tokenDelta: segToks - rawToks,
    nanCount: Number(rawResult?.nanCount ?? 0) + Number(segResult?.nanCount ?? 0),
  };
}

export const WILD_PERTURBATION_MODES = [
  { id: "strip-spaces", label: "Strip all spaces (raw unsegmented)" },
  { id: "fullwidth-punct", label: "Swap ASCII punctuation -> full-width (。！？)" },
  { id: "drop-period", label: "Drop trailing sentence punctuation (。)" },
  { id: "inject-emoji", label: "Prefix casual chat emoji (✨)" },
  { id: "polite-desu", label: "Swap casual end -> polite です。" },
];

export function applyWildPerturbation(text, mode = "strip-spaces") {
  const src = String(text ?? "").trim();
  if (mode === "strip-spaces") {
    return src.replace(/[ \u3000]+/g, "");
  }
  if (mode === "fullwidth-punct") {
    return src
      .replace(/\./g, "。")
      .replace(/,/g, "、")
      .replace(/!/g, "！")
      .replace(/\?/g, "？");
  }
  if (mode === "drop-period") {
    return src.replace(/[。．.!?！？]+$/g, "").trim();
  }
  if (mode === "inject-emoji") {
    return `✨ ${src}`;
  }
  if (mode === "polite-desu") {
    if (src.endsWith("する。") || src.endsWith("する 。")) {
      return src.replace(/する\s*。$/, "します。");
    }
    return src.endsWith("。") ? src.replace(/。$/, "ですね。") : `${src}ですね。`;
  }
  return src;
}

// ── 6. RFC 4180 Ragged CSV Parser & OWASP Formula-Safe Exports ───────────────

export function parseCsvRows(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          cell += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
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
    } else if (ch === "\r") {
      if (src[i + 1] === "\n") i += 1;
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else if (ch === "\n") {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => c.trim().length > 0));
}

export function normalizeCsvRow(row, width) {
  const out = new Array(width).fill("");
  for (let i = 0; i < Math.min(width, row.length); i++) {
    out[i] = String(row[i] ?? "");
  }
  return out;
}

export function inspectCsvTable(text) {
  const rawRows = parseCsvRows(text);
  if (rawRows.length === 0) {
    return { headers: [], rows: [], recommendedCol: 0, raggedRows: 0 };
  }
  const width = Math.max(...rawRows.map((r) => r.length));
  const rawHeader = normalizeCsvRow(rawRows[0], width);
  const headers = rawHeader.map((h, i) => h.trim() || `col_${i + 1}`);
  let raggedRows = 0;
  const rows = rawRows.slice(1).map((r) => {
    if (r.length !== rawRows[0].length) raggedRows += 1;
    return normalizeCsvRow(r, width);
  });

  let bestCol = 0;
  let bestScore = -1;
  for (let c = 0; c < headers.length; c++) {
    let score = 0;
    const h = headers[c].toLowerCase();
    if (/mask|cloze|sentence|text|ja|japanese|prompt/.test(h)) score += 3;
    for (const r of rows) {
      if (countMaskTokens(r[c]) > 0) score += 10;
    }
    if (score > bestScore) {
      bestScore = score;
      bestCol = c;
    }
  }

  return { headers, rows, recommendedCol: bestCol, raggedRows };
}

export function parseBatchInput(rawText, { format = "lines", csvColumn = null, sourceLabel = "input" } = {}) {
  const src = String(rawText ?? "").trim();
  if (!src) return { items: [], headers: [], selectedCol: 0, error: "Input is empty." };

  if (format === "csv") {
    const tbl = inspectCsvTable(src);
    if (!tbl.rows.length) {
      return { items: [], headers: tbl.headers, selectedCol: 0, error: "CSV has no data rows." };
    }
    const col = Number.isInteger(csvColumn) && csvColumn >= 0 && csvColumn < tbl.headers.length
      ? csvColumn
      : tbl.recommendedCol;
    const labelCol = tbl.headers.findIndex((h, idx) => idx !== col && /id|tag|category|level|locale|source/i.test(h));
    const items = tbl.rows.slice(0, MAX_BATCH_ROWS).map((r, i) => ({
      index: i + 1,
      source: labelCol >= 0 && r[labelCol].trim() ? r[labelCol].trim() : `row-${i + 1}`,
      text: String(r[col] ?? "").trim(),
    })).filter((it) => it.text.length > 0);
    return { items, headers: tbl.headers, selectedCol: col, raggedRows: tbl.raggedRows, error: null };
  }

  if (format === "json") {
    let parsed;
    try {
      parsed = JSON.parse(src);
    } catch (err) {
      return { items: [], headers: [], selectedCol: 0, error: `Invalid JSON: ${err.message}` };
    }
    const list = Array.isArray(parsed)
      ? parsed
      : (Array.isArray(parsed?.items) ? parsed.items : (Array.isArray(parsed?.sentences) ? parsed.sentences : null));
    if (!list) {
      return {
        items: [],
        headers: [],
        selectedCol: 0,
        error: "JSON must be an array of strings/objects (or { items: [...] }).",
      };
    }
    const items = list.slice(0, MAX_BATCH_ROWS).map((entry, i) => {
      if (typeof entry === "string") {
        return { index: i + 1, source: `${sourceLabel}#${i + 1}`, text: entry.trim() };
      }
      const text = String(entry?.text ?? entry?.sentence ?? entry?.prompt ?? entry?.masked ?? "").trim();
      const label = String(entry?.source ?? entry?.id ?? entry?.category ?? `${sourceLabel}#${i + 1}`).trim();
      return { index: i + 1, source: label, text };
    }).filter((it) => it.text.length > 0);
    if (!items.length) {
      return { items: [], headers: [], selectedCol: 0, error: "No non-empty sentences found in JSON." };
    }
    return { items, headers: [], selectedCol: 0, error: null };
  }

  const lines = src
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith("#"))
    .slice(0, MAX_BATCH_ROWS);

  const items = lines.map((line, i) => ({
    index: i + 1,
    source: `${sourceLabel}#${i + 1}`,
    text: line,
  }));
  return { items, headers: [], selectedCol: 0, error: items.length ? null : "No non-empty lines found." };
}

export function summarizeBatchResults(rows = []) {
  const filled = rows.filter((r) => r.status === "filled");
  const skipped = rows.length - filled.length;
  const meanProb = filled.length
    ? filled.reduce((acc, r) => acc + Number(r.topProb || 0), 0) / filled.length
    : 0;
  const meanEntropy = filled.length
    ? filled.reduce((acc, r) => acc + Number(r.entropyBits || 0), 0) / filled.length
    : 0;
  const totalMs = rows.reduce((acc, r) => acc + Number(r.ms || 0), 0);
  const nanCount = rows.reduce((acc, r) => acc + Number(r.nanCount || 0), 0);
  return {
    totalRows: rows.length,
    filledCount: filled.length,
    skippedCount: skipped,
    meanProb,
    meanEntropy,
    totalMs,
    nanCount,
  };
}

/**
 * OWASP formula-injection neutralization + RFC 4180 CSV cell quoting.
 * Prefixes any cell starting with optional whitespace + [=+\-@\t\r] with a single quote.
 */
export function csvCell(value) {
  let str = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatExportCsv(headers = [], rows = []) {
  const headerLine = headers.map(csvCell).join(",");
  const dataLines = rows.map((r) => headers.map((_, idx) => csvCell(r[idx] ?? "")).join(","));
  return [headerLine, ...dataLines].join("\r\n") + "\r\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(payload, null, 2) + "\n";
}

export function formatBatchMarkdownReport(summary, rows = []) {
  const lines = [
    "# DeBERTa-v2 Tiny Japanese Batch Cloze Report",
    "",
    `- Model: \`${UPSTREAM_MODEL_ID}\` (ONNX \`${ONNX_MODEL_ID}\`, \`${WASM_DTYPE}\` WASM, ${WASM_SIZE_MB} MB, ${MODEL_LICENSE})`,
    `- Rows completed: ${summary.totalRows} (${summary.filledCount} filled, ${summary.skippedCount} skipped)`,
    `- Mean top-1 probability: ${(summary.meanProb * 100).toFixed(1)}%`,
    `- Mean full-vocab entropy: ${summary.meanEntropy.toFixed(2)} bits`,
    `- Total inference time: ${summary.totalMs} ms · NaN checks: ${summary.nanCount}`,
    "",
    "| # | Source | Top-1 | Prob | Entropy | Completed Japanese |",
    "|---:|---|---|---:|---:|---|",
  ];
  for (const r of rows) {
    const esc = (s) => String(s ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
    lines.push(
      `| ${r.index} | ${esc(r.source)} | ${esc(r.topToken || "–")} | ${
        r.status === "filled" ? `${(r.topProb * 100).toFixed(1)}%` : "–"
      } | ${r.status === "filled" ? `${r.entropyBits.toFixed(2)} b` : "–"} | ${esc(r.naturalCompleted || r.text)} |`,
    );
  }
  return lines.join("\n") + "\n";
}

// ── 7. Stage 2 Cross-Lingual Semantic Reranking (Multilingual E5-Small) ──────

export function cosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const va = Number(a[i]);
    const vb = Number(b[i]);
    if (!Number.isFinite(va) || !Number.isFinite(vb)) return NaN;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

export function classifySemanticAlignment(cos) {
  if (!Number.isFinite(cos)) return { label: "Invalid", tone: "bad" };
  if (cos >= 0.85) return { label: "Strong match", tone: "good" };
  if (cos >= 0.78) return { label: "Plausible", tone: "accent" };
  if (cos >= 0.70) return { label: "Loose fit", tone: "warn" };
  return { label: "Semantic drift", tone: "bad" };
}

export function rankClozeSemanticQuality(candidates = [], cosines = []) {
  const rows = candidates.map((cand, idx) => {
    const cos = Number(cosines[idx]);
    const cls = classifySemanticAlignment(cos);
    return {
      s1Rank: idx + 1,
      token_str: cand.token_str,
      prob: Number(cand.prob || 0),
      rawLogit: cand.rawLogit ?? null,
      completedSentence: cand.completedSentence || "",
      naturalSentence: cand.naturalSentence || "",
      cosine: Number.isFinite(cos) ? cos : NaN,
      qualityLabel: cls.label,
      qualityTone: cls.tone,
    };
  });

  rows.sort((a, b) => {
    const ca = Number.isFinite(a.cosine) ? a.cosine : -Infinity;
    const cb = Number.isFinite(b.cosine) ? b.cosine : -Infinity;
    if (cb !== ca) return cb - ca;
    return b.prob - a.prob;
  });

  return rows.map((r, idx) => ({
    ...r,
    s2Rank: idx + 1,
    rankDelta: r.s1Rank - (idx + 1),
  }));
}

// ── 8. Curated Presets Across All 5 Routes ───────────────────────────────────

export const ARCHITECTURE_STAGES = [
  {
    step: "1",
    title: "Intl.Segmenter(\"ja\")",
    detail: "Native browser wakati-gaki inserts word spaces while preserving [MASK]",
  },
  {
    step: "2",
    title: "SentencePiece 32K",
    detail: "DebertaV2TokenizerFast (JumanDIC + Unigram, [MASK] = ID 4, 4.3.0 pin)",
  },
  {
    step: "3",
    title: "3-Layer DeBERTa-v2",
    detail: "192-d hidden · 3 heads · disentangled p2c/c2p relative attention + conv",
  },
  {
    step: "4",
    title: "32K MLM Softmax",
    detail: "[1, seq, 32000] q8 WASM logits -> top-K fills, entropy & IME ranking",
  },
];

export const OVERVIEW_PRESETS = [
  {
    id: "kyoto-nlp",
    label: "Kyoto NLP card",
    text: "京都大学で自然言語処理を[MASK]する。",
    candidates: "専攻, 研究, 勉強, 実施",
    note: "Official ku-nlp model card benchmark — predicts 専攻 / 実施 / 勉強 after wakati-gaki.",
  },
  {
    id: "weather",
    label: "Everyday weather",
    text: "今日は天気が[MASK]ですね。",
    candidates: "いい, 良い, 悪い, 寒い",
    note: "Conversational adjective completion — top-1 いい with high confidence.",
  },
  {
    id: "tokyo-food",
    label: "Tokyo dining",
    text: "東京で美味しい[MASK]を食べました。",
    candidates: "ラーメン, 寿司, 料理, もの",
    note: "Object noun prediction with finite IME food candidates.",
  },
  {
    id: "homophone-kisha",
    label: "IME きしゃ (記者/汽車)",
    text: "新聞社の[MASK]が現場で取材した。",
    candidates: "記者, 汽車, 貴社, 帰社",
    note: "Finite-candidate homophone disambiguation for reading きしゃ.",
  },
  {
    id: "commute",
    label: "Daily commute",
    text: "毎朝電車で[MASK]に通っています。",
    candidates: "会社, 学校, 大学, 病院",
    note: "Destination noun disambiguation in daily-life context.",
  },
  {
    id: "keigo",
    label: "Business keigo",
    text: "お忙しいところ、[MASK]ありがとうございます。",
    candidates: "本当に, ご連絡, ご参加, ご協力",
    note: "Polite business Japanese phrase completion.",
  },
];

export const BASICS_WAKATI_PRESETS = [
  {
    id: "kyoto",
    label: "Kyoto NLP",
    text: "京都大学で自然言語処理を[MASK]する。",
    note: "Without spaces, DeBERTa-v2 sees fewer Juman++-aligned word boundaries.",
  },
  {
    id: "weather",
    label: "Weather",
    text: "今日は天気が[MASK]ですね。",
    note: "Short conversational sentence comparing raw vs Intl.Segmenter(\"ja\") boundaries.",
  },
  {
    id: "tokyo",
    label: "Tokyo dining",
    text: "東京で美味しい[MASK]を食べました。",
    note: "Watch how 食べました splits into verb + auxiliary chunks matching Juman++.",
  },
  {
    id: "economy",
    label: "News / Economy",
    text: "日本銀行は来月の会合で新しい[MASK]を発表する見通しだ。",
    note: "Longer newspaper-style Japanese where compound kanji segmentation shifts logits.",
  },
];

export const BASICS_HOMOPHONE_PROBES = [
  {
    id: "kisha",
    reading: "きしゃ",
    candidates: ["記者", "汽車", "貴社"],
    contextA: { label: "Journalism context", text: "新聞の[MASK]が記者会見で質問した。", expected: "記者" },
    contextB: { label: "Railway context", text: "煙を吐きながら古い[MASK]が駅を出発した。", expected: "汽車" },
  },
  {
    id: "igai",
    reading: "いがい",
    candidates: ["以外", "意外"],
    contextA: { label: "Exclusion context", text: "田中さん[MASK]は全員会議に出席した。", expected: "以外" },
    contextB: { label: "Surprise context", text: "試合は[MASK]な展開になり観客が沸いた。", expected: "意外" },
  },
  {
    id: "kouen",
    reading: "こうえん",
    candidates: ["公園", "講演", "公演"],
    contextA: { label: "Park context", text: "休日に子どもたちが[MASK]で元気に遊んでいる。", expected: "公園" },
    contextB: { label: "Lecture context", text: "大学のホールで有名な教授の[MASK]を聴いた。", expected: "講演" },
  },
  {
    id: "kagaku",
    reading: "かがく",
    candidates: ["科学", "化学", "価格"],
    contextA: { label: "Science context", text: "宇宙の謎を解き明かす現代の[MASK]技術。", expected: "科学" },
    contextB: { label: "Price context", text: "原油高の影響でガソリンの[MASK]が上昇した。", expected: "価格" },
  },
];

export const PRACTICAL_PRESETS = [
  {
    id: "jlpt-lines",
    label: "JLPT Cloze Drill (8 lines)",
    format: "lines",
    content: [
      "京都大学で自然言語処理を[MASK]する。",
      "今日は天気が[MASK]ですね。",
      "東京で美味しい[MASK]を食べました。",
      "毎朝電車で[MASK]に通っています。",
      "図書館で日本語の[MASK]を借りました。",
      "雨が降ってきたので[MASK]をさした。",
      "明日の会議は午前十時に[MASK]します。",
      "新しいアプリをスマートフォンに[MASK]した。",
    ].join("\n"),
  },
  {
    id: "loc-csv",
    label: "Ragged Localization CSV (6 rows)",
    format: "csv",
    content: [
      "id,domain,masked_ja,notes",
      "ui_01,settings,\"画面の明るさを[MASK]してください。\",Display prompt",
      "ui_02,network,\"インターネットに[MASK]できませんでした。\"",
      "ui_03,search,\"検索条件に一致する[MASK]が見つかりません。\",Empty state,extra_col",
      "ui_04,account,\"新しい[MASK]を入力してください。\",Auth flow",
      "ui_05,export,\"ファイルをローカルに[MASK]しました。\",Save confirmation",
      "ui_06,formula,\"=SUM(A1:A2) 今日の[MASK]を確認する。\",Formula-injection test",
    ].join("\n"),
  },
  {
    id: "email-json",
    label: "Business Email JSON (5 items)",
    format: "json",
    content: JSON.stringify(
      [
        { id: "mail-1", text: "お世話になっております。先日の[MASK]をお送りします。" },
        { id: "mail-2", text: "ご多忙の折、[MASK]いただきありがとうございます。" },
        { id: "mail-3", text: "来週の打ち合わせの[MASK]をご確認いただけますでしょうか。" },
        { id: "mail-4", text: "添付の[MASK]に修正点をまとめました。" },
        { id: "mail-5", text: "引き続きどうぞよろしく[MASK]いたします。" },
      ],
      null,
      2,
    ),
  },
];

export const WILD_STRESS_GROUPS = [
  {
    id: "script-mix",
    title: "Script Mix & Loanwords",
    cases: [
      { id: "sm-1", label: "Katakana tech loanword", text: "ブラウザ上で[MASK]を実行する。" },
      { id: "sm-2", label: "ASCII + Japanese mix", text: "WebAssembly を使ってローカルで[MASK]を動かす。" },
      { id: "sm-3", label: "Kanji compound boundary", text: "機械学習モデルの[MASK]精度を改善する。" },
    ],
  },
  {
    id: "multi-mask",
    title: "Multi-Mask Simultaneous Slots",
    cases: [
      { id: "mm-1", label: "2-mask weather & mood", text: "今日は[MASK]が良くて気分も[MASK]です。" },
      { id: "mm-2", label: "2-mask travel pair", text: "[MASK]から新幹線で[MASK]へ向かった。" },
      { id: "mm-3", label: "3-mask daily routine", text: "朝[MASK]を飲んで[MASK]に乗り[MASK]へ行く。" },
    ],
  },
  {
    id: "punctuation",
    title: "Full-Width vs Half-Width",
    cases: [
      { id: "fw-1", label: "Full-width question", text: "明日の予定は[MASK]ですか？" },
      { id: "fw-2", label: "Half-width ASCII punct", text: "明日の予定は[MASK]ですか?" },
      { id: "fw-3", label: "Full-width ideographic space", text: "東京　[MASK]　天気予報" },
    ],
  },
  {
    id: "edge-oov",
    title: "Hiragana-Only, Emoji & Long Context",
    cases: [
      { id: "eo-1", label: "Hiragana-only sentence", text: "きょうはてんきが[MASK]ですね。" },
      { id: "eo-2", label: "Emoji chat noise", text: "やったー！🎉 試験に[MASK]したよ！✨" },
      {
        id: "eo-3",
        label: "Long Japanese paragraph",
        text: "京都大学の研究室では長年にわたり日本語の形態素解析や構文解析の研究が進められており、近年は深層学習を活用した大規模言語モデルの[MASK]が急速に進展している。",
      },
    ],
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "tokyo-ramen",
    label: "Tokyo ramen (EN -> JA)",
    reference: "I ate delicious ramen in Tokyo.",
    masked: "東京で美味しい[MASK]を食べました。",
    note: "Stage 1 favors generic もの first; Stage 2 E5-small promotes dish/food completions (such as 料理) above generic nouns by matching the English dining intent.",
  },
  {
    id: "kyoto-research",
    label: "NLP research (EN -> JA)",
    reference: "I study and research natural language processing at Kyoto University.",
    masked: "京都大学で自然言語処理を[MASK]する。",
    note: "Cross-lingual intent check between English study/research reference and Kyoto NLP cloze fills.",
  },
  {
    id: "commute-school",
    label: "School commute (EN -> JA)",
    reference: "Every morning I commute to school by train.",
    masked: "毎朝電車で[MASK]に通っています。",
    note: "Stage 1 may favor 会社 (work); Stage 2 uses the English reference to promote 学校 (school).",
  },
  {
    id: "weather-good",
    label: "Sunny weather (JA -> JA)",
    reference: "今日は晴れて気持ちのよい天気ですね。",
    masked: "今日は天気が[MASK]ですね。",
    note: "Monolingual Japanese paraphrase check verifying positive weather adjectives over negative ones.",
  },
  {
    id: "library-book",
    label: "Borrow a book (EN -> JA)",
    reference: "I borrowed a Japanese book from the library.",
    masked: "図書館で日本語の[MASK]を借りました。",
    note: "Verifies 本 (book) against alternative library media candidates using 384-d E5-small cosine.",
  },
];
