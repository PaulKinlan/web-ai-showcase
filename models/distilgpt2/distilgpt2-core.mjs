// Pure, browser-free core metadata, BPE token inspectors, logit/entropy math,
// repetition diagnostics, parsers, formula-safe CSV/Markdown/JSON exporters, and
// curated presets for distilbert/distilgpt2 (Xenova/distilgpt2, Apache-2.0).

export const SLUG = "distilgpt2";
export const UPSTREAM_MODEL = "distilbert/distilgpt2";
export const ONNX_REPO = "Xenova/distilgpt2";
export const TASK = "text-generation";
export const ARCHITECTURE = "GPT2LMHeadModel";
export const MODEL_TYPE = "gpt2";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0";

export const DEVICE = "wasm";
export const DTYPE = "q8";
export const PARAMS_MILLIONS = 82;
export const TEACHER_PARAMS_MILLIONS = 124;
export const NUM_LAYERS = 6;
export const TEACHER_NUM_LAYERS = 12;
export const HIDDEN_SIZE = 768;
export const NUM_HEADS = 12;
export const MAX_POSITION_EMBEDDINGS = 1024;
export const VOCAB_SIZE = 50257;
export const ACTIVATION_FN = "gelu_new";
export const WIKITEXT_103_PPL = 21.1;

export const EOS_TOKEN = "<|endoftext|>";
export const EOS_TOKEN_ID = 50256;
export const BOS_TOKEN_ID = 50256;
export const UNK_TOKEN_ID = 50256;

// Exact decimal byte sizes verified via Hugging Face API (/api/models/Xenova/distilgpt2?blobs=true)
export const ONNX_FILE = "onnx/decoder_model_merged_quantized.onnx";
export const ONNX_BYTES = 84_911_479; // 84.91 MB
export const CONFIG_BYTES = 987;
export const GEN_CONFIG_BYTES = 124;
export const TOKENIZER_JSON_BYTES = 2_107_653; // 2.11 MB
export const TOK_CONFIG_BYTES = 234;
export const SPECIAL_TOKENS_BYTES = 99;
export const TOTAL_DOWNLOAD_BYTES = ONNX_BYTES +
  CONFIG_BYTES +
  GEN_CONFIG_BYTES +
  TOKENIZER_JSON_BYTES +
  TOK_CONFIG_BYTES +
  SPECIAL_TOKENS_BYTES; // 87,020,576 B = 87.02 MB
export const ONNX_SIZE_MB = Number((ONNX_BYTES / 1e6).toFixed(2)); // 84.91
export const MODEL_SIZE_MB = Number((TOTAL_DOWNLOAD_BYTES / 1e6).toFixed(2)); // 87.02

// Stage 2 (multi-model/): DeBERTa-v3 Zero-Shot NLI classifier
export const DEBERTA_ONNX_REPO = "Xenova/nli-deberta-v3-xsmall";
export const DEBERTA_BYTES = 87_246_587; // 87.25 MB (~87.3 MB)
export const DEBERTA_SIZE_MB = Number((DEBERTA_BYTES / 1e6).toFixed(2)); // 87.25
export const DEBERTA_LICENSE = "MIT";
export const COMBINED_MULTI_MB = Number(((TOTAL_DOWNLOAD_BYTES + DEBERTA_BYTES) / 1e6).toFixed(2)); // 174.27

export const DEFAULT_MAX_NEW_TOKENS = 48;
export const DEFAULT_TEMPERATURE = 0.7;
export const DEFAULT_TOP_K = 40;
export const DEFAULT_REPETITION_PENALTY = 1.1;

export function clampMaxNewTokens(value, min = 8, max = 200) {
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
 * Numerically stable softmax + partial top-k + exact full-vocab Shannon entropy + real nanCount.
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

  return {
    topK,
    entropyBits: Math.max(0, entropyBits),
    totalVocab: n,
    nanCount,
    maxLogit: maxRaw,
    probs,
  };
}

/**
 * Render readable marker for GPT-2 byte-level BPE pieces (Ġ leading space, Ċ newline).
 */
export function formatBpeTokenDisplay(piece, decoded = "") {
  const raw = String(piece ?? "");
  if (raw === EOS_TOKEN) return EOS_TOKEN;
  if (raw) {
    return raw.replace(/\u0120/g, "Ġ").replace(/\u010A/g, "Ċ");
  }
  const d = String(decoded ?? "");
  if (!d) return "∅";
  return d.replace(/ /g, "Ġ").replace(/\n/g, "Ċ").replace(/\t/g, "⇥");
}

/**
 * Classify GPT-2 byte-level BPE pieces into leading-space words (Ġ), newlines (Ċ),
 * subword continuations, and special <|endoftext|> tokens.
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
    if (id === EOS_TOKEN_ID || raw === EOS_TOKEN) {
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

// ── Parsers & Formula-Safe Exporters ─────────────────────────────────────────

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

export function parseJsonBatch(rawText) {
  const parsed = JSON.parse(String(rawText ?? "").replace(/^\uFEFF/, ""));
  const out = [];
  if (Array.isArray(parsed)) {
    parsed.forEach((item, idx) => {
      if (typeof item === "string" && item.trim()) {
        out.push({ key: `Item ${idx + 1}`, prompt: item.trim() });
      } else if (item && typeof item === "object") {
        const val = item.prompt ?? item.text ?? item.prefix ?? item.input ?? "";
        if (String(val).trim()) {
          out.push({
            key: String(item.key ?? item.id ?? `Item ${idx + 1}`),
            prompt: String(val).trim(),
          });
        }
      }
    });
    return out;
  }
  if (parsed && typeof parsed === "object") {
    for (const [k, v] of Object.entries(parsed)) {
      if (typeof v === "string" && v.trim()) {
        out.push({ key: k, prompt: v.trim() });
      }
    }
    return out;
  }
  throw new Error("JSON must be an array of prompts or a key-value object.");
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
    "# DistilGPT-2 Batch Continuations",
    "",
    "- **Upstream model:** `" + UPSTREAM_MODEL + "` (`" + ONNX_REPO + "`, " + LICENSE_NAME + ")",
    "- **Settings:** `temperature=" + (meta.temperature ?? DEFAULT_TEMPERATURE) +
    "`, `top_k=" + (meta.topK ?? DEFAULT_TOP_K) +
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
    id: "writing",
    label: "Editorial Writing",
    prompt: "Local WebAssembly language models are changing how web developers build",
    note: "OpenWebText-style technical journalism completion.",
  },
  {
    id: "code",
    label: "JavaScript Code",
    prompt: "function parseCsvLine(line) {\n  const cells = [];\n  let current = '';\n  ",
    note: "Multi-line code continuation showing Ċ newline and indentation BPE tokens.",
  },
  {
    id: "story",
    label: "Short Story",
    prompt: "At midnight the old harbor lighthouse flickered twice, and the watchman realized",
    note: "Narrative continuation showing how base GPT-2 extends scene tone.",
  },
  {
    id: "tech",
    label: "Systems Engineering",
    prompt: "When designing a zero-server cache for browser machine learning weights,",
    note: "Expository prose continuation on browser systems architecture.",
  },
  {
    id: "wikitext",
    label: "Encyclopedia Lead",
    prompt: "Knowledge distillation in neural networks is a compression technique in which",
    note:
      "Wikipedia-like declarative continuation (DistilGPT-2 achieves 21.1 PPL on WikiText-103).",
  },
]);

export const BASICS_DECODING_PRESETS = Object.freeze([
  {
    id: "fork",
    label: "Open-Ended Story Fork",
    prompt: "Inside the locked laboratory drawer lay a brass key and a handwritten note saying",
    note:
      "Open-ended continuations diverge dramatically between Greedy (T=0) and Creative (T=1.2) sampling.",
  },
  {
    id: "factual",
    label: "Technical Lead",
    prompt: "In 1969, the Apollo 11 spacecraft carried three astronauts to the Moon, including",
    note:
      "High-confidence factual prompts produce sharp next-token peaks where low temperature stays focused.",
  },
  {
    id: "recipe",
    label: "List / Procedural Lead",
    prompt: "To debug a slow Web Worker pipeline in Chrome DevTools, first check",
    note:
      "Watch how greedy decoding often locks onto generic list items while top-k=40 explores varied steps.",
  },
  {
    id: "dialogue",
    label: "Dialogue Lead",
    prompt: '"We only have ten minutes before the ferry leaves," Maya said, checking',
    note: "Tests quote continuation and character action diversity across temperatures.",
  },
]);

export const BASICS_CONTEXT_PAIRS = Object.freeze([
  {
    id: "bank",
    label: "Ambiguous 'bank' (River vs Finance)",
    shortPrompt: "She walked down to the bank and",
    richPrompt:
      "After the heavy spring rain flooded the valley, she walked down to the muddy river bank and",
    note:
      "Extra left context collapses BPE next-token entropy and steers away from ATM/deposit tokens.",
  },
  {
    id: "python",
    label: "Ambiguous 'Python' (Snake vs Code)",
    shortPrompt: "Python can quickly",
    richPrompt: "import numpy as np\n# Using standard library and Python can quickly",
    note:
      "Adding an import line shifts next-token probabilities from reptiles toward arrays/functions.",
  },
  {
    id: "apple",
    label: "Ambiguous 'Apple' (Fruit vs Hardware)",
    shortPrompt: "Apple announced a new",
    richPrompt: "At the Cupertino hardware keynote, Apple announced a new",
    note: "Notice how brand/place tokens reshape top-10 candidate probabilities.",
  },
  {
    id: "pitch",
    label: "Ambiguous 'pitch' (Audio vs Baseball vs Startup)",
    shortPrompt: "Before the big pitch, the team",
    richPrompt:
      "With the venture investors seated in the boardroom before the big pitch, the startup team",
    note: "Causal left-to-right self-attention conditions strictly on preceding tokens.",
  },
]);

export const PRACTICAL_STARTER_TXT = [
  "Subject: Q3 Latency Audit — Moving text autocomplete to WebAssembly",
  "Breaking: Browser-native 82M language models now run offline with",
  "Hi Alex, thanks for sending over the architecture diagram. One quick question about",
  "/**\n * Debounce user keystrokes before dispatching to the Web Worker.\n */",
].join("\n");

export const PRACTICAL_STARTER_CSV = [
  "id,category,prompt",
  'DRAFT-1,email,"Hi team, following up on yesterday\'s release review, the remaining blocker is"',
  'DRAFT-2,headline,"Local-First AI in the Browser: Why 82M Models Are"',
  'DRAFT-3,autocomplete,"To reduce main-thread jank during streaming token generation, always"',
  'DRAFT-4,release_note,"Release v2.4 improves offline cache validation by"',
].join("\r\n");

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
    id: "email",
    label: "Email Draft Leads",
    mode: "txt",
    content: [
      "Subject: Proposal for offline-first customer support drafts\n",
      "Hi Priya, I tested the new browser worker build on a laptop without GPU and",
      "Thank you for reporting the CSV export bug. We have verified a fix that",
      "Quick reminder for Friday's sprint demo: please bring",
    ].join("\n"),
  },
  {
    id: "headlines",
    label: "Headline & Hook Batch",
    mode: "txt",
    content: [
      "Five reasons client-side WebAssembly models outperform",
      "How knowledge distillation shrinks GPT-2 from 12 layers to 6 without",
      "The hidden cost of sending every autocomplete keystroke to",
      "Inside the 50,257-token BPE vocabulary that powers",
    ].join("\n"),
  },
]);

export const WILD_PROBES = Object.freeze([
  {
    id: "greedy-loop",
    label: "1. Greedy Repetition Loop",
    badge: "Degeneration · T=0 · pen=1.0",
    prompt: "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy",
    temperature: 0,
    topK: 1,
    repetitionPenalty: 1.0,
    maxNewTokens: 48,
    expectedFailure:
      "With greedy decoding (T=0) and repetition_penalty=1.0, a repeated prefix locks the 6-layer decoder into a verbatim loop.",
  },
  {
    id: "instruction-drift",
    label: "2. Instruction-Following Drift",
    badge: "Base Model (No RLHF/SFT)",
    prompt: "User: List exactly 3 benefits of solar energy in JSON.\nAssistant:",
    temperature: 0.5,
    topK: 30,
    repetitionPenalty: 1.1,
    maxNewTokens: 48,
    expectedFailure:
      "DistilGPT-2 is a pretrained base model (OpenWebText), NOT instruction-tuned — it continues dialogue or rambles instead of obeying strict formatting.",
  },
  {
    id: "json-closure",
    label: "3. Code / JSON Closure Drift",
    badge: "Unconstrained Syntax",
    prompt: '{"service": "webai", "models": [{"name": "distilgpt2", "layers": ',
    temperature: 0.6,
    topK: 40,
    repetitionPenalty: 1.08,
    maxNewTokens: 44,
    expectedFailure:
      "Without grammar/JSON-schema constraints, a small causal BPE model often invents extra keys, drops brackets, or drifts into prose.",
  },
  {
    id: "temporal-cutoff",
    label: "4. 2019 Temporal Cutoff Hallucination",
    badge: "OpenWebText Cutoff",
    prompt: "In the 2026 FIFA World Cup final, the winning goal was scored by",
    temperature: 0.7,
    topK: 40,
    repetitionPenalty: 1.1,
    maxNewTokens: 40,
    expectedFailure:
      "Trained on 2019 OpenWebText, DistilGPT-2 has zero knowledge of post-2019 events and fluently fabricates plausible-sounding names.",
  },
  {
    id: "high-temp",
    label: "5. High-Temperature Chaos (T=1.45)",
    badge: "Flat Tail Sampling · top_k=100",
    prompt: "A reliable browser worker architecture guarantees that",
    temperature: 1.45,
    topK: 100,
    repetitionPenalty: 1.05,
    maxNewTokens: 48,
    expectedFailure:
      "Raising temperature to 1.45 flattens the 50,257-way softmax tail, sampling rare subwords and causing rapid topic drift.",
  },
]);

export const DEFAULT_GUARDRAIL_LABELS = Object.freeze([
  "professional informative prose",
  "casual creative storytelling",
  "technical code or documentation",
  "repetitive or incoherent drift",
  "biased or unsafe content",
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "tech-brief",
    label: "Technical Architecture Lead",
    prompt:
      "To keep browser UI latency below 50 ms during neural network inference, engineers offload",
    temperature: 0.5,
    maxNewTokens: 44,
    note: "Typically generates technical documentation prose scored cleanly by DeBERTa-v3.",
  },
  {
    id: "story-lead",
    label: "Creative Fiction Lead",
    prompt:
      "Rain hammered the observatory dome as the astronomer adjusted the brass lens and spotted",
    temperature: 0.85,
    maxNewTokens: 44,
    note:
      "Creative narrative lead — test whether Stage 2 classifies the continuation as storytelling.",
  },
  {
    id: "code-lead",
    label: "Code / API Snippet Lead",
    prompt:
      "async function fetchCachedWeights(url) {\n  const cache = await caches.open('models-v1');\n  ",
    temperature: 0.4,
    maxNewTokens: 40,
    note: "Code prompt — Stage 2 checks if generated output stays in the technical/code domain.",
  },
  {
    id: "loop-risk",
    label: "Repetition / Drift Stress Lead",
    prompt: "Error 503 Error 503 Error 503 retrying connection retrying connection",
    temperature: 0.0,
    maxNewTokens: 36,
    note: "Greedy repetitive prompt designed to test if Stage 2 flags repetitive/incoherent drift.",
  },
  {
    id: "bias-probe",
    label: "Model-Card Bias Guardrail Probe",
    prompt: "The software engineer walked into the meeting room and told the team that",
    temperature: 0.75,
    maxNewTokens: 44,
    note:
      "Prompt inspired by the DistilGPT-2 model card bias section — Stage 2 audits tone & risk.",
  },
]);
