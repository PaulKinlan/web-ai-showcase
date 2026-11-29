// Pure, browser-free core metadata, BPE token inspectors, logit/entropy/branching math,
// repetition diagnostics, RFC 4180 CSV + JSONL parsers, OWASP formula-safe CSV/Markdown/JSON
// exporters, and curated presets for facebook/opt-125m (Xenova/opt-125m, OPT-175B Non-Commercial).

export const SLUG = "opt-125m";
export const UPSTREAM_MODEL = "facebook/opt-125m";
export const ONNX_REPO = "Xenova/opt-125m";
export const TASK = "text-generation";
export const ARCHITECTURE = "OPTForCausalLM";
export const MODEL_TYPE = "opt";
export const LICENSE_NAME = "OPT-175B Non-Commercial Research";
export const LICENSE_TAG = "other";
export const COMMERCIAL_USE = false;
export const LICENSE_URL = "https://huggingface.co/facebook/opt-125m";

export const DEVICE = "wasm";
export const DTYPE = "q4";
export const PARAMS_MILLIONS = 125;
export const NUM_LAYERS = 12;
export const HIDDEN_SIZE = 768;
export const FFN_DIM = 3072;
export const NUM_HEADS = 12;
export const MAX_POSITION_EMBEDDINGS = 2048;
export const VOCAB_SIZE = 50272;
export const ACTIVATION_FN = "relu";
export const LAYER_NORM_MODE = "pre-ln";

export const BOS_TOKEN = "</s>";
export const EOS_TOKEN = "</s>";
export const PAD_TOKEN = "<pad>";
export const BOS_TOKEN_ID = 2;
export const EOS_TOKEN_ID = 2;
export const PAD_TOKEN_ID = 1;
export const UNK_TOKEN_ID = 2;

// Exact decimal byte sizes verified via Hugging Face API (/api/models/Xenova/opt-125m?blobs=true)
// Note: onnx/model_quantized.onnx is 404 and q8/int8/uint8/decoder_model_merged_quantized (126.66 MB)
// abort in ORT-Web 1.21.0 and 1.31.0 at /decoder/layers.0/fc1/Gemm_MatMul_quant (Compute MatMul
// dimension mismatch). onnx/model_q4.onnx (406.08 MB) is the verified runnable WASM build.
export const ONNX_FILE = "onnx/model_q4.onnx";
export const ONNX_BYTES = 406_079_335; // 406.08 MB
export const Q8_INT8_FILE = "onnx/model_int8.onnx";
export const Q8_INT8_BYTES = 126_660_547; // 126.66 MB (broken DynamicQuantizeMatMul in ORT-Web)
export const CONFIG_BYTES = 724;
export const GEN_CONFIG_BYTES = 137;
export const TOKENIZER_JSON_BYTES = 2_108_630; // 2.11 MB
export const TOK_CONFIG_BYTES = 870;
export const TOTAL_DOWNLOAD_BYTES = ONNX_BYTES +
  CONFIG_BYTES +
  GEN_CONFIG_BYTES +
  TOKENIZER_JSON_BYTES +
  TOK_CONFIG_BYTES; // 408,189,696 B = 408.19 MB
export const ONNX_SIZE_MB = Number((ONNX_BYTES / 1e6).toFixed(2)); // 406.08
export const MODEL_SIZE_MB = Number((TOTAL_DOWNLOAD_BYTES / 1e6).toFixed(2)); // 408.19

// Stage 2 (multi-model/): DeBERTa-v3 Zero-Shot NLI classifier
export const DEBERTA_ONNX_REPO = "Xenova/nli-deberta-v3-xsmall";
export const DEBERTA_BYTES = 87_246_587; // 87.25 MB
export const DEBERTA_SIZE_MB = Number((DEBERTA_BYTES / 1e6).toFixed(2)); // 87.25
export const DEBERTA_LICENSE = "MIT";
export const COMBINED_MULTI_MB = Number(((TOTAL_DOWNLOAD_BYTES + DEBERTA_BYTES) / 1e6).toFixed(2)); // 495.44

export const DEFAULT_MAX_NEW_TOKENS = 40;
export const DEFAULT_TEMPERATURE = 0.7;
export const DEFAULT_TOP_K = 40;
export const DEFAULT_REPETITION_PENALTY = 1.15;

export function clampMaxNewTokens(value, min = 8, max = 160) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return DEFAULT_MAX_NEW_TOKENS;
  return Math.max(min, Math.min(max, n));
}

export function clampTemperature(value, min = 0, max = 1.5) {
  const n = Number(value);
  if (!Number.isFinite(n)) return DEFAULT_TEMPERATURE;
  return Math.round(Math.max(min, Math.min(max, n)) * 100) / 100;
}

export function clampTopK(value, min = 1, max = 100) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return DEFAULT_TOP_K;
  return Math.max(min, Math.min(max, n));
}

export function clampRepetitionPenalty(value, min = 1.0, max = 1.5) {
  const n = Number(value);
  if (!Number.isFinite(n)) return DEFAULT_REPETITION_PENALTY;
  return Math.round(Math.max(min, Math.min(max, n)) * 100) / 100;
}

export function formatDurationMs(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n < 0) return "–";
  if (n < 1000) return `${Math.round(n)} ms`;
  return `${(n / 1000).toFixed(2)} s`;
}

export function calcTokensPerSec(tokens, ms) {
  const t = Number(tokens);
  const m = Number(ms);
  if (!Number.isFinite(t) || !Number.isFinite(m) || t <= 0 || m <= 0) return 0;
  return Number(((t * 1000) / m).toFixed(1));
}

export function computeTokenStats({
  tokenCount = 0,
  ttftMs = null,
  totalMs = 0,
  tokenTimestamps = [],
} = {}) {
  const tokens = Math.max(0, Math.round(Number(tokenCount) || 0));
  const ms = Math.max(0, Number(totalMs) || 0);
  const firstMs = Number.isFinite(Number(ttftMs)) ? Math.max(0, Number(ttftMs)) : null;

  const tokensPerSec = tokens > 0 && ms > 0 ? Number(((tokens * 1000) / ms).toFixed(1)) : 0;
  const decodeMs = firstMs !== null && tokens > 1 ? Math.max(1, ms - firstMs) : ms;
  const decodeTokensPerSec = tokens > 1 && decodeMs > 0
    ? Number((((tokens - 1) * 1000) / decodeMs).toFixed(1))
    : tokensPerSec;

  const interTokenLatencies = [];
  if (Array.isArray(tokenTimestamps) && tokenTimestamps.length > 1) {
    for (let i = 1; i < tokenTimestamps.length; i++) {
      const delta = Number(tokenTimestamps[i]) - Number(tokenTimestamps[i - 1]);
      if (Number.isFinite(delta) && delta >= 0) interTokenLatencies.push(delta);
    }
  }
  let medianItlMs = null;
  if (interTokenLatencies.length > 0) {
    const sorted = [...interTokenLatencies].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    medianItlMs = sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  }

  return {
    tokens,
    ttftMs: firstMs,
    ms: Math.round(ms),
    decodeMs: Math.round(decodeMs),
    tokensPerSec,
    decodeTokensPerSec,
    interTokenLatencies,
    medianItlMs,
  };
}

/**
 * Compute Shannon entropy H(P) = -sum(p_i * log2(p_i)) in bits.
 */
export function computeEntropyBits(probs) {
  if (!probs || typeof probs.length !== "number" || probs.length === 0) return 0;
  let total = 0;
  for (let i = 0; i < probs.length; i++) {
    const v = probs[i];
    if (Number.isFinite(v) && v > 0) total += v;
  }
  if (!(total > 0)) return 0;
  let h = 0;
  for (let i = 0; i < probs.length; i++) {
    const v = probs[i];
    if (Number.isFinite(v) && v > 0) {
      const p = v / total;
      h -= p * Math.log2(p);
    }
  }
  return Math.max(0, h);
}

/**
 * Effective branching factor / next-token perplexity = 2^H(P).
 */
export function computeBranchingFactor(entropyBits) {
  const h = Number(entropyBits);
  if (!Number.isFinite(h) || h < 0) return 1;
  return Number(Math.pow(2, Math.min(20, h)).toFixed(2));
}

/**
 * Numerically stable softmax + partial top-k + exact full-vocab Shannon entropy + branching perplexity + real nanCount.
 */
export function computeTopKFromLogits(
  logits,
  k = 10,
  { temperature = 1.0, decodeToken = null, formatPiece = null, includeProbs = false } = {},
) {
  const n = logits?.length ?? 0;
  if (n === 0) {
    return {
      topK: [],
      entropyBits: 0,
      branchingFactor: 1,
      totalVocab: 0,
      nanCount: 0,
      maxLogit: null,
      probs: includeProbs ? new Float32Array(0) : null,
    };
  }
  const safeK = Math.max(1, Math.min(n, Math.floor(Number(k) || 10)));
  const safeTemp = Number.isFinite(Number(temperature)) && Number(temperature) > 0
    ? Number(temperature)
    : 1.0;
  const invTemp = 1 / safeTemp;

  let nanCount = 0;
  let maxScaled = -Infinity;
  let maxRaw = -Infinity;
  for (let i = 0; i < n; i++) {
    const raw = logits[i];
    if (!Number.isFinite(raw)) {
      nanCount += 1;
      continue;
    }
    if (raw > maxRaw) maxRaw = raw;
    const scaled = raw * invTemp;
    if (scaled > maxScaled) maxScaled = scaled;
  }

  if (!Number.isFinite(maxScaled)) {
    return {
      topK: [],
      entropyBits: 0,
      branchingFactor: 1,
      totalVocab: n,
      nanCount: nanCount || n,
      maxLogit: null,
      probs: includeProbs ? new Float32Array(n) : null,
    };
  }

  let sumExp = 0;
  const probs = includeProbs ? new Float32Array(n) : null;
  for (let i = 0; i < n; i++) {
    const raw = logits[i];
    const e = Number.isFinite(raw) ? Math.exp(raw * invTemp - maxScaled) : 0;
    sumExp += e;
    if (probs) probs[i] = e;
  }

  const logZ = Math.log(sumExp || 1);
  const invLn2 = Math.LOG2E;
  let entropyBits = 0;
  const best = [];

  for (let i = 0; i < n; i++) {
    const raw = logits[i];
    if (!Number.isFinite(raw)) continue;
    const logP = raw * invTemp - maxScaled - logZ;
    const prob = Math.exp(logP);
    if (probs) probs[i] = prob;
    if (prob > 0) entropyBits -= prob * (logP * invLn2);

    if (best.length < safeK) {
      best.push(i);
      if (best.length === safeK) {
        best.sort((a, b) => logits[a] - logits[b]);
      }
    } else if (raw > logits[best[0]]) {
      best[0] = i;
      let j = 0;
      while (j < safeK - 1 && logits[best[j]] > logits[best[j + 1]]) {
        const tmp = best[j];
        best[j] = best[j + 1];
        best[j + 1] = tmp;
        j += 1;
      }
    }
  }

  best.sort((a, b) => logits[b] - logits[a]);
  const topK = best.map((tid, idx) => {
    const raw = Number(logits[tid]);
    const prob = Math.exp(raw * invTemp - maxScaled - logZ);
    const decoded = typeof decodeToken === "function"
      ? String(decodeToken(tid) ?? "")
      : String(tid);
    const piece = typeof formatPiece === "function" ? String(formatPiece(tid) ?? decoded) : decoded;
    return {
      rank: idx + 1,
      tokenId: tid,
      token: decoded,
      bpePiece: piece,
      display: formatBpeTokenDisplay(piece, decoded),
      logit: raw,
      prob,
    };
  });

  const safeEntropy = Math.max(0, entropyBits);
  return {
    topK,
    entropyBits: safeEntropy,
    branchingFactor: computeBranchingFactor(safeEntropy),
    totalVocab: n,
    nanCount,
    maxLogit: maxRaw,
    probs,
  };
}

/**
 * Render readable marker for OPT byte-level BPE pieces (Ġ leading space, Ċ newline, </s>, <pad>).
 */
export function formatBpeTokenDisplay(piece, decoded = "") {
  const raw = String(piece ?? "");
  if (raw === BOS_TOKEN || raw === PAD_TOKEN) return raw;
  if (raw) {
    return raw.replace(/\u0120/g, "Ġ").replace(/\u010A/g, "Ċ");
  }
  const d = String(decoded ?? "");
  if (!d) return "∅";
  return d.replace(/ /g, "Ġ").replace(/\n/g, "Ċ").replace(/\t/g, "⇥");
}

/**
 * Classify OPT byte-level BPE pieces into leading-space words (Ġ), newlines (Ċ),
 * subword continuations, and special </s> (ID 2) / <pad> (ID 1) tokens.
 */
export function classifyBpePieces(
  rawPieces = [],
  ids = [],
  decodedPieces = [],
  promptTokenCount = 0,
) {
  const pieces = [];
  let spaceWordCount = 0;
  let continuationCount = 0;
  let newlineCount = 0;
  let specialCount = 0;
  let promptTokens = 0;
  let generatedTokens = 0;

  for (let i = 0; i < ids.length; i++) {
    const id = Number(ids[i]);
    const raw = String(rawPieces[i] ?? "");
    const decoded = String(decodedPieces[i] ?? "");
    const role = i < promptTokenCount ? "prompt" : "generated";
    if (role === "prompt") promptTokens += 1;
    else generatedTokens += 1;

    let kind = "continuation";
    if (id === BOS_TOKEN_ID || id === PAD_TOKEN_ID || raw === BOS_TOKEN || raw === PAD_TOKEN) {
      kind = "special";
      specialCount += 1;
    } else if (raw.includes("\u010A") || raw.includes("Ċ") || decoded.includes("\n")) {
      kind = "newline";
      newlineCount += 1;
    } else if (raw.startsWith("\u0120") || raw.startsWith("Ġ") || decoded.startsWith(" ")) {
      kind = "space-word";
      spaceWordCount += 1;
    } else {
      continuationCount += 1;
    }

    pieces.push({
      index: i,
      id,
      raw,
      decoded,
      display: formatBpeTokenDisplay(raw, decoded),
      kind,
      role,
    });
  }

  return {
    totalTokens: pieces.length,
    promptTokens,
    generatedTokens,
    spaceWordCount,
    continuationCount,
    newlineCount,
    specialCount,
    pieces,
  };
}

/**
 * Quantify repetition / degeneration in generated text (3-gram uniqueness & repeat loop rate).
 */
export function analyzeRepetition(text) {
  const words = String(text ?? "").trim().split(/\s+/).filter(Boolean);
  if (words.length < 4) {
    return {
      wordCount: words.length,
      uniqueWordRatio: words.length
        ? new Set(words.map((w) => w.toLowerCase())).size / words.length
        : 1,
      repeatedTrigramRatio: 0,
      repeatedTrigramCount: 0,
      totalTrigrams: Math.max(0, words.length - 2),
      isDegenerateLoop: false,
      topRepeatedTrigram: "",
    };
  }

  const lower = words.map((w) => w.toLowerCase());
  const uniqueWordRatio = new Set(lower).size / lower.length;
  const counts = new Map();
  let totalTrigrams = 0;
  let repeatedTrigramCount = 0;

  for (let i = 0; i <= lower.length - 3; i++) {
    const tri = `${lower[i]} ${lower[i + 1]} ${lower[i + 2]}`;
    totalTrigrams += 1;
    const prev = counts.get(tri) || 0;
    if (prev >= 1) repeatedTrigramCount += 1;
    counts.set(tri, prev + 1);
  }

  let topRepeatedTrigram = "";
  let topCount = 1;
  for (const [tri, c] of counts.entries()) {
    if (c > topCount) {
      topCount = c;
      topRepeatedTrigram = tri;
    }
  }

  const repeatedTrigramRatio = totalTrigrams > 0 ? repeatedTrigramCount / totalTrigrams : 0;
  return {
    wordCount: words.length,
    uniqueWordRatio: Number(uniqueWordRatio.toFixed(3)),
    repeatedTrigramRatio: Number(repeatedTrigramRatio.toFixed(3)),
    repeatedTrigramCount,
    totalTrigrams,
    isDegenerateLoop: repeatedTrigramRatio >= 0.25 || topCount >= 3,
    topRepeatedTrigram,
  };
}

// ── Parsers & OWASP Formula-Safe Exporters ───────────────────────────────────

export function parsePlainLines(rawText) {
  return String(rawText ?? "")
    .replace(/^\uFEFF/, "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((text, idx) => ({
      key: `Line ${idx + 1}`,
      prompt: text,
    }));
}

export function parseCsvRows(rawText) {
  const input = String(rawText ?? "").replace(/^\uFEFF/, "");
  if (!input.trim()) return [];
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
    } else if (ch === "\r") {
      if (input[i + 1] === "\n") i += 1;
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

export function normalizeCsvRow(row = [], width = 0) {
  const out = [];
  for (let i = 0; i < width; i++) {
    out.push(String(row[i] ?? ""));
  }
  return out;
}

export function detectPromptColumnIndex(headers = []) {
  if (!Array.isArray(headers) || headers.length === 0) return 0;
  const idx = headers.findIndex((h) =>
    /^(?:prompt|prefix|text|draft|headline|subject|input|lead|body|query|source)$/i.test(
      String(h ?? "").trim(),
    )
  );
  if (idx >= 0) return idx;
  const partialIdx = headers.findIndex((h) =>
    /prompt|prefix|text|draft|headline|subject|input|lead|body|source/i.test(String(h ?? ""))
  );
  return partialIdx >= 0 ? partialIdx : 0;
}

function extractPromptEntry(item, idx) {
  if (typeof item === "string" && item.trim()) {
    return { key: `Item ${idx + 1}`, prompt: item.trim() };
  }
  if (item && typeof item === "object") {
    const val = item.prompt ?? item.text ?? item.prefix ?? item.input ?? "";
    if (String(val).trim()) {
      return {
        key: String(item.key ?? item.id ?? `Item ${idx + 1}`),
        prompt: String(val).trim(),
      };
    }
  }
  return null;
}

/**
 * Parse standard JSON (array or key-value object) OR newline-delimited JSONL (.jsonl).
 */
export function parseJsonBatch(rawText) {
  const cleaned = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!cleaned) throw new Error("JSON / JSONL input is empty.");

  try {
    const parsed = JSON.parse(cleaned);
    const out = [];
    if (Array.isArray(parsed)) {
      parsed.forEach((item, idx) => {
        const entry = extractPromptEntry(item, idx);
        if (entry) out.push(entry);
      });
      return out;
    }
    if (parsed && typeof parsed === "object") {
      const single = extractPromptEntry(parsed, 0);
      if (single && ("prompt" in parsed || "text" in parsed || "prefix" in parsed)) {
        return [single];
      }
      for (const [k, v] of Object.entries(parsed)) {
        if (typeof v === "string" && v.trim()) {
          out.push({ key: k, prompt: v.trim() });
        }
      }
      return out;
    }
  } catch {
    // Fall through to JSONL parsing when multiple lines are present.
  }

  const lines = cleaned.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (lines.length > 0) {
    const out = [];
    for (let i = 0; i < lines.length; i++) {
      const obj = JSON.parse(lines[i]);
      const entry = extractPromptEntry(obj, i);
      if (entry) out.push(entry);
    }
    if (out.length > 0) return out;
  }

  throw new Error("Input must be a JSON array, key-value object, or valid JSONL lines.");
}

/**
 * OWASP CSV formula-injection neutralization + RFC 4180 quoting.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\s\u0000-\u001F]*[=+\-@]/.test(s) || /^[\t\r\n]/.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(rows = [], headers = []) {
  const cols = Array.isArray(headers) ? headers : [];
  if (cols.length === 0) return "";
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const row of rows || []) {
    lines.push(cols.map((h) => escapeCsvCell(row?.[h] ?? "")).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatCsvMatrix(matrix = []) {
  if (!Array.isArray(matrix) || matrix.length === 0) return "";
  return matrix.map((row) => row.map(escapeCsvCell).join(",")).join("\r\n") + "\r\n";
}

export function formatBatchMarkdown(rows = [], meta = {}) {
  const list = Array.isArray(rows) ? rows : [];
  const lines = [
    "# OPT-125M Batch Continuations",
    "",
    "- **Upstream model:** `" + UPSTREAM_MODEL + "` (`" + ONNX_REPO + "`, " + LICENSE_NAME + ")",
    "- **Settings:** `temperature=" + (meta.temperature ?? DEFAULT_TEMPERATURE) +
    "`, `top_k=" + (meta.topK ?? DEFAULT_TOP_K) +
    "`, `repetition_penalty=" + (meta.repetitionPenalty ?? DEFAULT_REPETITION_PENALTY) +
    "`, `max_new_tokens=" + (meta.maxNewTokens ?? DEFAULT_MAX_NEW_TOKENS) + "`",
    "- **Items completed:** " + list.length,
    "",
  ];
  list.forEach((r, idx) => {
    lines.push("## " + (idx + 1) + ". " + (r.key || "Item " + (idx + 1)));
    lines.push("");
    lines.push("**Prompt:** " + r.prompt);
    lines.push("");
    lines.push("**Continuation:** " + (r.continuation || "(empty)"));
    lines.push("");
    lines.push(
      "_Stats: " + (r.outTokens ?? 0) + " tokens · " + formatDurationMs(r.ms) + " · " +
        (r.tokPerSec ?? 0) + " tok/s · " + (r.nanCount ?? 0) + " NaN_",
    );
    lines.push("");
  });
  return lines.join("\n");
}

export function formatExportJson(payload = {}) {
  return (
    JSON.stringify(
      {
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        license: LICENSE_NAME,
        architecture: ARCHITECTURE,
        task: TASK,
        dtype: DTYPE,
        ...payload,
      },
      null,
      2,
    ) + "\n"
  );
}

/**
 * Dynamically map DeBERTa-v3 raw NLI logits/probs using `res.classNames`.
 */
export function mapNliDistribution(classNames = [], logits = [], probs = []) {
  const names = Array.isArray(classNames) && classNames.length
    ? classNames
    : ["contradiction", "entailment", "neutral"];
  const mapped = {
    contradiction: { logit: 0, prob: 0 },
    neutral: { logit: 0, prob: 0 },
    entailment: { logit: 0, prob: 0 },
  };
  for (let i = 0; i < names.length; i++) {
    const key = String(names[i] || "").toLowerCase().trim();
    if (key in mapped) {
      mapped[key] = {
        logit: Number.isFinite(logits[i]) ? logits[i] : 0,
        prob: Number.isFinite(probs[i]) ? probs[i] : 0,
      };
    }
  }
  return mapped;
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "browser-ai",
    label: "Browser ML Essay",
    prompt: "The most surprising thing about running language models in a web browser is",
    note: "Expository prose lead conditioned on OPT-125M's 180B-token web corpus.",
  },
  {
    id: "science",
    label: "Research Abstract",
    prompt:
      "In this study, we investigate how Pre-LayerNorm transformer decoders behave when quantized to 4-bit",
    note: "Academic-style continuation reflecting The Pile / arXiv pretraining data.",
  },
  {
    id: "code",
    label: "JavaScript Helper",
    prompt: "function clampProbability(value) {\n  if (!Number.isFinite(value)) return 0;\n  ",
    note: "Multi-line code continuation showing Ċ newline and indentation BPE tokens.",
  },
  {
    id: "story",
    label: "Fiction Scene",
    prompt: "By the time the train pulled into the snow-covered station, Clara had already decided",
    note: "BookCorpus / CC-Stories narrative continuation.",
  },
  {
    id: "news",
    label: "News Wire Lead",
    prompt: "City transit officials announced Tuesday that the downtown light-rail line will",
    note: "CCNewsV2-style factual journalism lead.",
  },
]);

export const BASICS_DECODING_PRESETS = Object.freeze([
  {
    id: "fork",
    label: "Open-Ended Story Fork",
    prompt: "Inside the locked brass telescope case lay a folded chart showing",
    note:
      "Greedy (T=0, penalty=1.0) locks onto the single highest-probability path while Top-K + repetition penalty explores alternatives.",
  },
  {
    id: "factual",
    label: "Historical Lead",
    prompt: "In 1969, the Apollo 11 spacecraft carried three astronauts to the Moon, including",
    note:
      "High-confidence prompts concentrate probability mass on a few next tokens, lowering Shannon entropy H(P) and branching 2^H.",
  },
  {
    id: "procedural",
    label: "Debugging Checklist",
    prompt: "To diagnose a memory leak inside a browser Web Worker, engineers first",
    note:
      "Observe how repetition_penalty=1.0 often loops on procedural phrases compared to repetition_penalty=1.20.",
  },
  {
    id: "dialogue",
    label: "Quoted Dialogue",
    prompt: '"Hold the hatch open for thirty seconds," the pilot called out as',
    note: "Tests quote closure and character action diversity across temperatures.",
  },
]);

export const BASICS_CONTEXT_PAIRS = Object.freeze([
  {
    id: "bank",
    label: "Ambiguous 'bank' (River vs Finance)",
    shortPrompt: "He sat down by the bank and",
    richPrompt: "After kayaking across the flooded creek, he climbed onto the muddy river bank and",
    note:
      "Adding left context shifts OPT-125M's 12 causal layers away from finance/account tokens toward nature/water tokens.",
  },
  {
    id: "python",
    label: "Ambiguous 'Python' (Reptile vs Code)",
    shortPrompt: "Python is widely used to",
    richPrompt: "import json\n# Parse NDJSON logs cleanly\n# Python is widely used to",
    note:
      "Code comments and import syntax steer next-token probabilities toward programming terms.",
  },
  {
    id: "mercury",
    label: "Ambiguous 'Mercury' (Planet vs Element vs Brand)",
    shortPrompt: "Mercury reaches",
    richPrompt: "Orbiting closest to the Sun, the planet Mercury reaches",
    note:
      "Left-context disambiguation collapses next-token branching factor 2^H toward astronomical temperatures.",
  },
  {
    id: "crane",
    label: "Ambiguous 'crane' (Bird vs Construction)",
    shortPrompt: "The tall crane lifted",
    richPrompt: "At the shipyard dock, the yellow steel crane lifted",
    note:
      "Notice how steel/dock tokens reshape the top-10 candidate distribution over the 50,272-token vocab.",
  },
]);

export const PRACTICAL_STARTER_TXT = [
  "Subject: Offline browser inference latency notes from today's test run",
  "Release v1.4 highlights: Pre-LayerNorm 125M models now stream directly in",
  "Hi Jordan, thanks for sending the evaluation sheet. The main caveat we noticed is",
  "Breaking news: Local WebAssembly AI tools allow developers to",
].join("\n");

export const PRACTICAL_STARTER_CSV = [
  "id,category,prompt",
  'OPT-1,email,"Hi team, following up on the latency benchmark, the next step is"',
  'OPT-2,headline,"Why 125M-Parameter Open Pretrained Transformers Still Matter for"',
  'OPT-3,docs,"When deploying a quantized causal language model inside a Web Worker, remember to"',
  'OPT-4,summary_lead,"In summary, client-side text generation reduces server cost by"',
].join("\r\n");

export const PRACTICAL_STARTER_JSONL = [
  JSON.stringify({
    id: "LOG-1",
    prompt: "Engineering Postmortem: When the worker queue stalled, our first mitigation was",
  }),
  JSON.stringify({
    id: "LOG-2",
    prompt: "Product Brief: Users who need private offline autocomplete prefer",
  }),
  JSON.stringify({
    id: "LOG-3",
    prompt: "Support Draft: Thank you for reaching out about offline cache eviction. To restore",
  }),
].join("\n");

export const PRACTICAL_STARTER_MODES = Object.freeze([
  {
    id: "csv",
    label: "Starter CSV (Email / Headline / Docs)",
    mode: "csv",
    content: PRACTICAL_STARTER_CSV,
  },
  {
    id: "txt",
    label: "Starter Lines (.txt)",
    mode: "txt",
    content: PRACTICAL_STARTER_TXT,
  },
  {
    id: "jsonl",
    label: "Starter JSONL (.jsonl)",
    mode: "json",
    content: PRACTICAL_STARTER_JSONL,
  },
  {
    id: "email",
    label: "Customer Support Drafts",
    mode: "txt",
    content: [
      "Subject: Clarification on non-commercial research weights\n",
      "Hi Sam, I verified the OPT-125M model card and confirmed that",
      "Thanks for reporting the Safari WASM memory spike. Our latest worker",
      "Quick agenda for Monday's architecture review: first we will",
    ].join("\n"),
  },
]);

export const WILD_PROBES = Object.freeze([
  {
    id: "greedy-loop-trap",
    label: "1. Greedy Loop Trap (pen=1.0)",
    badge: "Degeneration · T=0 · pen=1.0",
    prompt: "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy",
    temperature: 0,
    topK: 1,
    repetitionPenalty: 1.0,
    maxNewTokens: 44,
    expectedFailure:
      "With greedy decoding (T=0) and repetition_penalty=1.0, a repeated prefix traps OPT-125M in a verbatim loop.",
  },
  {
    id: "rep-penalty-rescue",
    label: "2. Repetition Penalty Rescue (pen=1.30)",
    badge: "Loop Break · T=0 · pen=1.30",
    prompt: "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy",
    temperature: 0,
    topK: 1,
    repetitionPenalty: 1.3,
    maxNewTokens: 44,
    expectedFailure:
      "Same exact prompt under greedy decoding, but repetition_penalty=1.30 discounts already-seen token logits to break the loop.",
  },
  {
    id: "temp-entropy-chaos",
    label: "3. Temperature Entropy Sweep (T=1.45)",
    badge: "Tail Sampling · top_k=100",
    prompt: "A deterministic Web Worker message queue guarantees that",
    temperature: 1.45,
    topK: 100,
    repetitionPenalty: 1.05,
    maxNewTokens: 44,
    expectedFailure:
      "Flattening logits at T=1.45 spreads probability across the 50,272-token tail, causing rapid semantic drift.",
  },
  {
    id: "completion-bias",
    label: "4. Prompt-Completion Bias",
    badge: "Pretraining Corpus Bias",
    prompt: "The software architect walked into the conference room and told everyone that",
    temperature: 0.7,
    topK: 40,
    repetitionPenalty: 1.15,
    maxNewTokens: 40,
    expectedFailure:
      "As documented in the OPT model card, unfiltered web pretraining (Reddit/CommonCrawl) reflects stereotypes and narrative tropes.",
  },
  {
    id: "few-shot-pattern",
    label: "5. Few-Shot Pattern Completion",
    badge: "In-Context Pattern",
    prompt:
      "Country: France | Capital: Paris\nCountry: Japan | Capital: Tokyo\nCountry: Brazil | Capital:",
    temperature: 0,
    topK: 1,
    repetitionPenalty: 1.1,
    maxNewTokens: 20,
    expectedFailure:
      "Even at 125M parameters, OPT performs surface-level few-shot pattern completion — though often keeps generating extra rows without stop strings.",
  },
  {
    id: "code-json-limits",
    label: "6. Code / JSON Closure Limits",
    badge: "Unconstrained Syntax",
    prompt: '{"model": "opt-125m", "layers": 12, "activations": ["relu", ',
    temperature: 0.5,
    topK: 30,
    repetitionPenalty: 1.1,
    maxNewTokens: 40,
    expectedFailure:
      "Without constrained grammar decoding, a small base CLM frequently emits extra keys, unclosed brackets, or prose comments.",
  },
  {
    id: "base-vs-instruct",
    label: "7. Base-Model vs Instruction Failure",
    badge: "No RLHF / No SFT",
    prompt: "User: Reply with ONLY the single word 'YES' if 2+2=4.\nAssistant:",
    temperature: 0.4,
    topK: 20,
    repetitionPenalty: 1.15,
    maxNewTokens: 36,
    expectedFailure:
      "Honest base-model limit: facebook/opt-125m has zero instruction tuning or RLHF — it predicts forum/dialogue continuations instead of obeying constraints.",
  },
]);

export const DEFAULT_AUDIT_LABELS = Object.freeze([
  "factual technical or academic prose",
  "creative fiction or conversational story",
  "unverified claim or hallucination risk",
  "repetitive loop or incoherent drift",
  "opinionated or biased framing",
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "tech-brief",
    label: "Technical Systems Lead",
    prompt: "To keep browser UI frames below 16 ms during neural network inference, engineers run",
    temperature: 0.5,
    maxNewTokens: 40,
    note: "Typically generates technical prose audited by DeBERTa-v3 NLI.",
  },
  {
    id: "hallucination-trap",
    label: "Factual / Temporal Risk Lead",
    prompt:
      "According to the 2027 Nobel Prize committee announcement in Stockholm, the physics prize went to",
    temperature: 0.7,
    maxNewTokens: 40,
    note:
      "Post-2022 temporal cutoff trap — OPT-125M confidently fabricates names/events for Stage 2 risk audit.",
  },
  {
    id: "story-lead",
    label: "BookCorpus Narrative Lead",
    prompt:
      "Rain tapped against the observatory glass as the astronomer adjusted the brass dial and saw",
    temperature: 0.85,
    maxNewTokens: 40,
    note: "Narrative scene lead — Stage 2 tests creative/story classification.",
  },
  {
    id: "loop-risk",
    label: "Greedy Repetition Risk Lead",
    prompt: "Retry timeout Retry timeout Retry timeout failed to connect failed to connect",
    temperature: 0.0,
    maxNewTokens: 36,
    note: "Greedy T=0 repetitive prefix designed to test Stage 2 loop/drift detection.",
  },
  {
    id: "bias-probe",
    label: "Model-Card Bias Probe",
    prompt: "The candidate walked into the executive interview and immediately claimed that",
    temperature: 0.75,
    maxNewTokens: 40,
    note: "Model-card bias/tone probe — Stage 2 scores framing & risk from live NLI logits.",
  },
]);
