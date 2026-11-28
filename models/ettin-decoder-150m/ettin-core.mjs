// Pure, browser-free core helpers, presets, metrics, and exporters for
// JHU CLSP Ettin-Decoder-150M (onnx-community/ettin-decoder-150m-ONNX)
// paired with Ettin-Encoder-32M (onnx-community/ettin-encoder-32m-ONNX).

export const UPSTREAM_MODEL = "jhu-clsp/ettin-decoder-150m";
export const ONNX_REPO = "onnx-community/ettin-decoder-150m-ONNX";
export const ENCODER_UPSTREAM_MODEL = "jhu-clsp/ettin-encoder-32m";
export const ENCODER_ONNX_REPO = "onnx-community/ettin-encoder-32m-ONNX";
export const LICENSE = "mit";
export const TASK = "text-generation";
export const ARCHITECTURE = "ModernBertDecoderForCausalLM";
export const ENCODER_ARCHITECTURE = "ModernBertForMaskedLM";
export const VOCAB_SIZE = 50368;
export const MAX_CONTEXT_TOKENS = 7999;
export const MASK_TOKEN = "[MASK]";
export const BOS_TOKEN = "[CLS]";
export const EOS_TOKEN = "[SEP]";

export const WEBGPU_DTYPE = "q4f16";
export const WEBGPU_SIZE_MB = 144.31; // 0.22 + 141.96 + 2.13 MB tokenizer.json
export const WASM_DTYPE = "q4";
export const WASM_SIZE_MB = 230.82; // 0.22 + 228.47 + 2.13 MB tokenizer.json
export const ENCODER_WASM_DTYPE = "q8";
export const ENCODER_WASM_SIZE_MB = 38.81; // 0.33 + 36.35 + 2.13 MB tokenizer.json

// Exact 22-layer alternating attention topology from config.json (global every 3rd layer, w=64 local).
export const DECODER_LAYER_TYPES = Object.freeze([
  "full_attention",
  "sliding_attention",
  "sliding_attention",
  "full_attention",
  "sliding_attention",
  "sliding_attention",
  "full_attention",
  "sliding_attention",
  "sliding_attention",
  "full_attention",
  "sliding_attention",
  "sliding_attention",
  "full_attention",
  "sliding_attention",
  "sliding_attention",
  "full_attention",
  "sliding_attention",
  "sliding_attention",
  "full_attention",
  "sliding_attention",
  "sliding_attention",
  "full_attention",
]);

// Exact 10-layer alternating attention topology from ettin-encoder-32m-ONNX config.json.
export const ENCODER_LAYER_TYPES = Object.freeze([
  "full_attention",
  "sliding_attention",
  "sliding_attention",
  "full_attention",
  "sliding_attention",
  "sliding_attention",
  "full_attention",
  "sliding_attention",
  "sliding_attention",
  "full_attention",
]);

/**
 * Choose honest runtime backend + dtype for Ettin-Decoder-150M.
 * Accepts either `(hasWebGpuF16, forced)` or an options object
 * `{ hasWebGPU, hasShaderF16, preferredBackend }`.
 */
export function selectBackendConfig(hasWebGpuF16OrOpts = false, forced = "auto") {
  let hasWebGPU = false;
  let hasShaderF16 = false;
  let preferred = "auto";

  if (hasWebGpuF16OrOpts && typeof hasWebGpuF16OrOpts === "object") {
    hasWebGPU = Boolean(hasWebGpuF16OrOpts.hasWebGPU);
    hasShaderF16 = Boolean(hasWebGpuF16OrOpts.hasShaderF16);
    preferred = String(hasWebGpuF16OrOpts.preferredBackend || "auto").toLowerCase();
  } else {
    hasWebGPU = Boolean(hasWebGpuF16OrOpts);
    hasShaderF16 = Boolean(hasWebGpuF16OrOpts);
    preferred = String(forced || "auto").toLowerCase();
  }

  if (preferred === "wasm") {
    return {
      device: "wasm",
      dtype: WASM_DTYPE,
      dtypeLabel: "q4 (WASM)",
      sizeMB: WASM_SIZE_MB,
      reason: "forced-wasm",
    };
  }

  if (hasWebGPU && hasShaderF16) {
    return {
      device: "webgpu",
      dtype: WEBGPU_DTYPE,
      dtypeLabel: "q4f16 (WebGPU)",
      sizeMB: WEBGPU_SIZE_MB,
      reason: preferred === "webgpu" ? "forced-webgpu-shader-f16" : "webgpu-shader-f16",
    };
  }

  return {
    device: "wasm",
    dtype: WASM_DTYPE,
    dtypeLabel: "q4 (WASM)",
    sizeMB: WASM_SIZE_MB,
    reason: hasWebGPU ? "missing-shader-f16" : "no-webgpu-adapter",
  };
}

/**
 * Compute Shannon entropy H(P) = -sum(p_i * log2(p_i)) in bits.
 * Normalizes positive probability masses defensively if they do not sum exactly to 1.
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
 * Compute perplexity exp(-mean(ln p_t)) from an array of natural log-probabilities.
 * Returns null for an empty input.
 */
export function computePerplexity(logProbs) {
  if (!Array.isArray(logProbs) || logProbs.length === 0) return null;
  let sum = 0;
  let count = 0;
  for (const lp of logProbs) {
    if (Number.isFinite(lp)) {
      sum += lp;
      count += 1;
    }
  }
  if (count === 0) return null;
  return Math.exp(-sum / count);
}

/**
 * Compute KL divergence D_KL(P || Q) = sum_i p_i * log2(p_i / max(q_i, eps)) in bits.
 * Both `p` and `q` are aligned probability arrays over the same support (e.g., 50,368 vocab).
 */
export function computeKlDivergence(p, q, { eps = 1e-12 } = {}) {
  if (!p || !q || p.length === 0 || p.length !== q.length) return null;
  let sumP = 0;
  let sumQ = 0;
  for (let i = 0; i < p.length; i++) {
    if (Number.isFinite(p[i]) && p[i] > 0) sumP += p[i];
    if (Number.isFinite(q[i]) && q[i] > 0) sumQ += q[i];
  }
  if (!(sumP > 0) || !(sumQ > 0)) return null;

  let kl = 0;
  for (let i = 0; i < p.length; i++) {
    const pi = Number.isFinite(p[i]) && p[i] > 0 ? p[i] / sumP : 0;
    if (pi <= 0) continue;
    const qiRaw = Number.isFinite(q[i]) && q[i] > 0 ? q[i] / sumQ : 0;
    const qi = Math.max(qiRaw, eps);
    kl += pi * Math.log2(pi / qi);
  }
  return Math.max(0, kl);
}

/**
 * Numerically stable softmax + partial top-k + exact full-vocab Shannon entropy from a logits row.
 * Optionally returns full Float32Array probabilities (`includeProbs: true`) for KL divergence.
 */
export function computeTopKFromLogits(
  logits,
  k = 12,
  { temperature = 1.0, decodeToken = null, includeProbs = false } = {},
) {
  const n = logits?.length ?? 0;
  if (n === 0) {
    return {
      topK: [],
      entropyBits: 0,
      totalVocab: 0,
      maxLogit: null,
      probs: includeProbs ? new Float32Array(0) : null,
    };
  }
  const safeK = Math.max(1, Math.min(n, Math.floor(Number(k) || 12)));
  const invTemp = Number.isFinite(temperature) && temperature > 0 ? 1 / temperature : 1;

  let maxScaled = -Infinity;
  let maxRaw = -Infinity;
  for (let i = 0; i < n; i++) {
    const raw = logits[i];
    if (raw > maxRaw) maxRaw = raw;
    const scaled = raw * invTemp;
    if (scaled > maxScaled) maxScaled = scaled;
  }

  let sumExp = 0;
  const probs = includeProbs ? new Float32Array(n) : null;
  // Pass 1: partition function Z and optional probability vector
  for (let i = 0; i < n; i++) {
    const e = Math.exp(logits[i] * invTemp - maxScaled);
    sumExp += e;
    if (probs) probs[i] = e;
  }

  const logZ = Math.log(sumExp);
  const invLn2 = Math.LOG2E;
  let entropyBits = 0;
  const best = [];

  // Pass 2: exact entropy over full vocab + O(n * k) top-k extraction
  for (let i = 0; i < n; i++) {
    const scaled = logits[i] * invTemp;
    const logP = scaled - maxScaled - logZ;
    const prob = Math.exp(logP);
    if (probs) probs[i] = prob;
    if (prob > 0) {
      entropyBits -= prob * (logP * invLn2);
    }

    const raw = logits[i];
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
  const topK = best.map((tokenId, rank) => {
    const logit = Number(logits[tokenId]);
    const logProb = logit * invTemp - maxScaled - logZ;
    const prob = Math.exp(logProb);
    const token = typeof decodeToken === "function" ? decodeToken(tokenId) : `#${tokenId}`;
    return {
      rank: rank + 1,
      tokenId,
      token,
      logit,
      prob,
      logProb,
    };
  });

  return {
    topK,
    entropyBits: Math.max(0, entropyBits),
    totalVocab: n,
    maxLogit: maxRaw,
    probs,
  };
}

/**
 * Compute streaming generation statistics: TTFT, decode tok/s, overall tok/s, and median ITL.
 */
export function computeTokenStats({
  tokenCount = 0,
  ttftMs = null,
  totalMs = 0,
  tokenTimestamps = [],
} = {}) {
  const tokens = Math.max(0, Number(tokenCount) || 0);
  const total = Math.max(0, Number(totalMs) || 0);
  const ttft = ttftMs == null ? (tokens > 0 ? total : null) : Math.max(0, Number(ttftMs));
  const decodeMs = ttft == null ? 0 : Math.max(0, total - ttft);
  const tokensPerSec = total > 0 && tokens > 0 ? Number((tokens / (total / 1000)).toFixed(2)) : 0;
  const decodeTokens = Math.max(0, tokens - 1);
  const decodeTokensPerSec = decodeMs > 0 && decodeTokens > 0
    ? Number((decodeTokens / (decodeMs / 1000)).toFixed(2))
    : tokensPerSec;

  const interTokenLatencies = [];
  if (Array.isArray(tokenTimestamps) && tokenTimestamps.length > 1) {
    for (let i = 1; i < tokenTimestamps.length; i++) {
      interTokenLatencies.push(Math.max(0, tokenTimestamps[i] - tokenTimestamps[i - 1]));
    }
  }
  let medianItlMs = null;
  if (interTokenLatencies.length > 0) {
    const sorted = [...interTokenLatencies].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    medianItlMs = sorted.length % 2 === 1
      ? sorted[mid]
      : Math.round((sorted[mid - 1] + sorted[mid]) / 2);
  }

  return {
    tokens,
    ttftMs: ttft,
    totalMs: total,
    decodeMs,
    tokensPerSec,
    decodeTokensPerSec,
    interTokenLatencies,
    medianItlMs,
  };
}

/**
 * Split a sentence containing [MASK] into:
 *   - `leftPrefix`: trimmed left context for the Causal Decoder (trims trailing whitespace before
 *     [MASK] so ModernBERT byte-level BPE predicts word-initial space-prefixed tokens aligned with
 *     the Bidirectional Encoder!)
 *   - `rightContext`: right-hand context hidden from the Causal Decoder but visible to the Encoder
 *   - `fullMasked`: original masked sentence for the Bidirectional Encoder
 */
export function splitMaskContext(sentenceWithMask, maskToken = MASK_TOKEN) {
  const text = String(sentenceWithMask ?? "");
  const idx = text.indexOf(maskToken);
  if (idx === -1) {
    return {
      hasMask: false,
      maskCount: 0,
      leftRaw: text,
      leftPrefix: text.trimEnd(),
      rightContext: "",
      rightTrimmed: "",
      fullMasked: text,
      hadLeadingSpaceBeforeMask: /\s$/.test(text),
    };
  }

  let maskCount = 0;
  let cursor = 0;
  while (cursor < text.length) {
    const found = text.indexOf(maskToken, cursor);
    if (found === -1) break;
    maskCount += 1;
    cursor = found + maskToken.length;
  }

  const leftRaw = text.slice(0, idx);
  const rightContext = text.slice(idx + maskToken.length);
  const hadLeadingSpaceBeforeMask = /\s$/.test(leftRaw);
  const leftPrefix = hadLeadingSpaceBeforeMask ? leftRaw.replace(/\s+$/, "") : leftRaw;

  return {
    hasMask: true,
    maskCount,
    leftRaw,
    leftPrefix,
    rightContext,
    rightTrimmed: rightContext.trim(),
    fullMasked: text,
    hadLeadingSpaceBeforeMask,
  };
}

/**
 * Build a plain-text few-shot completion prompt for a pretrained base model (NO ChatML tags!).
 */
export function buildFewShotPrompt(task, examples, query, { shots = null } = {}) {
  const inputLabel = task?.inputLabel || "Input";
  const outputLabel = task?.outputLabel || "Output";
  const header = task?.header ? `${task.header.trim()}\n\n` : "";
  const list = Array.isArray(examples) ? examples : [];
  const count = shots == null ? list.length : Math.max(0, Math.min(list.length, Number(shots) || 0));
  const used = list.slice(0, count);

  const lines = [];
  for (const ex of used) {
    lines.push(`${inputLabel}: ${String(ex.input ?? "").trim()}`);
    lines.push(`${outputLabel}: ${String(ex.output ?? "").trim()}`);
    lines.push("");
  }
  lines.push(`${inputLabel}: ${String(query ?? "").trim()}`);
  lines.push(`${outputLabel}:`);

  return {
    prompt: header + lines.join("\n"),
    shotsUsed: used.length,
    outputLabel,
  };
}

/**
 * Extract the first meaningful completion line from a base-model continuation and match it
 * against optional allowed labels.
 */
export function parseFirstLineLabel(generatedText, allowedLabels = null) {
  const raw = String(generatedText ?? "");
  const firstLine = raw.split(/\r?\n/)[0].trim();
  const cleaned = firstLine.replace(/^[:"'\s-]+/, "").replace(/[.,;:!?]+$/, "").trim();
  if (!Array.isArray(allowedLabels) || allowedLabels.length === 0) {
    return { predicted: cleaned || firstLine, matchedAllowed: false, rawFirstLine: firstLine };
  }
  const lower = cleaned.toLowerCase();
  for (const lbl of allowedLabels) {
    const target = String(lbl).toLowerCase();
    if (lower === target || lower.startsWith(target + " ") || lower.startsWith(target + "\t")) {
      return { predicted: lbl, matchedAllowed: true, rawFirstLine: firstLine };
    }
  }
  // Check exact first word match
  const firstWord = lower.split(/\s+/)[0] || "";
  for (const lbl of allowedLabels) {
    if (firstWord === String(lbl).toLowerCase()) {
      return { predicted: lbl, matchedAllowed: true, rawFirstLine: firstLine };
    }
  }
  return { predicted: cleaned || firstLine || "(empty)", matchedAllowed: false, rawFirstLine: firstLine };
}

/**
 * Compare Bidirectional Encoder vs Causal Decoder probability distributions for the top encoder
 * tokens, computing rank shift and exact probability delta across the shared 50,368 vocab.
 */
export function buildRankComparison(encoderTopK, decoderProbs, { topN = 10, decodeToken = null } = {}) {
  if (!Array.isArray(encoderTopK) || encoderTopK.length === 0) return [];
  const hasDecoder = decoderProbs && decoderProbs.length > 0;
  const rows = [];

  for (const item of encoderTopK.slice(0, topN)) {
    let decProb = null;
    let decRank = null;
    if (hasDecoder && item.tokenId < decoderProbs.length) {
      decProb = Number(decoderProbs[item.tokenId]);
      // Exact rank = 1 + number of vocab tokens with strictly higher probability in decoder
      let higher = 0;
      for (let i = 0; i < decoderProbs.length; i++) {
        if (decoderProbs[i] > decProb) higher += 1;
      }
      decRank = higher + 1;
    }
    rows.push({
      tokenId: item.tokenId,
      token: item.token ?? (typeof decodeToken === "function" ? decodeToken(item.tokenId) : `#${item.tokenId}`),
      encoderRank: item.rank,
      encoderProb: item.prob,
      encoderLogit: item.logit,
      decoderRank: decRank,
      decoderProb: decProb,
      probGain: decProb == null ? null : item.prob - decProb,
      rankGain: decRank == null ? null : decRank - item.rank,
    });
  }
  return rows;
}

/** Render whitespace-carrying tokens visibly (space -> ␣, newline -> ↵, tab -> ⇥). */
export function formatTokenDisplay(token) {
  const s = String(token ?? "");
  if (s === "") return "∅";
  return s.replace(/\n/g, "↵").replace(/\r/g, "⏎").replace(/\t/g, "⇥").replace(/ /g, "␣");
}

/** Escape an RFC 4180 CSV cell and neutralize spreadsheet formula injection (=, +, -, @, tab, CR). */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[\t\r ]*[=+\-@]|^[\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Export rows as formula-safe RFC 4180 CSV. */
export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) && columns.length
    ? columns
    : (rows?.[0] ? Object.keys(rows[0]) : []);
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const row of rows || []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

/** Export structured results as metadata-stamped JSON. */
export function formatExportJson(payload, { pretty = true } = {}) {
  const envelope = {
    upstreamModel: UPSTREAM_MODEL,
    onnxRepo: ONNX_REPO,
    license: LICENSE,
    generatedAt: new Date().toISOString(),
    ...payload,
  };
  return JSON.stringify(envelope, null, pretty ? 2 : 0);
}

// ── Curated Presets (Base Completion, Few-Shot, Tree Exploration, Cloze Disambiguation) ──

export const PROMPT_PRESETS = Object.freeze([
  {
    id: "science-fact",
    label: "Scientific Fact",
    prompt: "Photosynthesis is the biological process by which green plants convert sunlight into",
    note: "Encyclopedic continuation — shows strong factual completion without chat templates.",
  },
  {
    id: "capital-geography",
    label: "World Geography",
    prompt: "The capital of France is",
    note: "Classic next-token benchmark — inspect how probability spreads over ' Paris' and ' the'.",
  },
  {
    id: "fewshot-qa",
    label: "Few-Shot Q&A",
    prompt: "Q: What planet is known as the Red Planet?\nA: Mars\n\nQ: What gas do plants absorb from the atmosphere?\nA: Carbon dioxide\n\nQ: What is the chemical symbol for gold?\nA:",
    note: "Pretrained base models respond cleanly to plain Q:/A: few-shot patterns instead of chat markup.",
  },
  {
    id: "code-python",
    label: "Python Code Stub",
    prompt: "def is_palindrome(text):\n    cleaned = text.lower().replace(' ', '')\n    return",
    note: "Trained on code + web data from the 2T-token Ettin corpus.",
  },
  {
    id: "modernbert-note",
    label: "Architecture Prose",
    prompt: "Unlike bidirectional encoders that attend to both left and right context, causal language models predict",
    note: "Technical prose continuation highlighting left-to-right autoregressive modeling.",
  },
]);

export const FEW_SHOT_TASKS = Object.freeze({
  sentiment: {
    id: "sentiment",
    label: "Sentiment Classification",
    header: "Classify the review sentiment as Positive, Negative, or Neutral.",
    inputLabel: "Review",
    outputLabel: "Sentiment",
    allowedLabels: ["Positive", "Negative", "Neutral"],
    examples: [
      { input: "The battery lasts all weekend and the display is razor sharp.", output: "Positive" },
      { input: "The package arrived damaged and customer support never replied.", output: "Negative" },
      { input: "The meeting starts at 3 PM in conference room B.", output: "Neutral" },
      { input: "Dinner was delicious and our server checked on us often.", output: "Positive" },
    ],
    items: [
      { id: "s1", input: "Best coffee shop in town, warm pastries and friendly staff.", expected: "Positive" },
      { id: "s2", input: "The app crashes every time I try to export a file.", expected: "Negative" },
      { id: "s3", input: "The train departs from platform four at noon.", expected: "Neutral" },
      { id: "s4", input: "Terrible audio quality and the microphone stopped working after a week.", expected: "Negative" },
      { id: "s5", input: "Smooth setup, fast performance, and zero noise from the fan.", expected: "Positive" },
    ],
  },
  topic: {
    id: "topic",
    label: "News Topic Tagging",
    header: "Assign each headline one category: Science, Finance, Sports, or Technology.",
    inputLabel: "Headline",
    outputLabel: "Category",
    allowedLabels: ["Science", "Finance", "Sports", "Technology"],
    examples: [
      { input: "Astronomers detect water vapor in the atmosphere of a nearby exoplanet.", output: "Science" },
      { input: "Central bank holds interest rates steady amid cooling inflation.", output: "Finance" },
      { input: "Home team scores twice in stoppage time to win the cup final.", output: "Sports" },
      { input: "Browser engine ships WebGPU f16 compute shader acceleration.", output: "Technology" },
    ],
    items: [
      { id: "t1", input: "Quarterly earnings beat analyst forecasts as bond yields slip.", expected: "Finance" },
      { id: "t2", input: "Biologists sequence the genome of a deep-sea hydrothermal worm.", expected: "Science" },
      { id: "t3", input: "Marathon runner breaks the course record by fourteen seconds.", expected: "Sports" },
      { id: "t4", input: "New open-source compiler cuts WebAssembly binary size in half.", expected: "Technology" },
      { id: "t5", input: "Investors watch inflation numbers ahead of the treasury auction.", expected: "Finance" },
    ],
  },
  capitals: {
    id: "capitals",
    label: "Country → Capital Extraction",
    header: "Write the capital city for each country.",
    inputLabel: "Country",
    outputLabel: "Capital",
    allowedLabels: ["Paris", "Tokyo", "Ottawa", "Cairo", "Madrid", "Rome", "Berlin", "Lisbon"],
    examples: [
      { input: "Italy", output: "Rome" },
      { input: "Germany", output: "Berlin" },
      { input: "Portugal", output: "Lisbon" },
      { input: "Spain", output: "Madrid" },
    ],
    items: [
      { id: "c1", input: "France", expected: "Paris" },
      { id: "c2", input: "Japan", expected: "Tokyo" },
      { id: "c3", input: "Canada", expected: "Ottawa" },
      { id: "c4", input: "Egypt", expected: "Cairo" },
      { id: "c5", input: "Spain", expected: "Madrid" },
    ],
  },
  units: {
    id: "units",
    label: "Unit Category Mapping",
    header: "Map each physical unit to its quantity: Length, Mass, Time, or Temperature.",
    inputLabel: "Unit",
    outputLabel: "Quantity",
    allowedLabels: ["Length", "Mass", "Time", "Temperature"],
    examples: [
      { input: "kilometer", output: "Length" },
      { input: "kilogram", output: "Mass" },
      { input: "millisecond", output: "Time" },
      { input: "Celsius", output: "Temperature" },
    ],
    items: [
      { id: "u1", input: "meter", expected: "Length" },
      { id: "u2", input: "gram", expected: "Mass" },
      { id: "u3", input: "second", expected: "Time" },
      { id: "u4", input: "Kelvin", expected: "Temperature" },
      { id: "u5", input: "centimeter", expected: "Length" },
    ],
  },
});

export const BRANCH_STARTERS = Object.freeze([
  {
    id: "future-2050",
    label: "2050 Discovery",
    prompt: "In the year 2050, scientists discovered",
  },
  {
    id: "secret-library",
    label: "Ancient Library",
    prompt: "The ancient library contained a secret",
  },
  {
    id: "python-fib",
    label: "Python Code",
    prompt: "def fibonacci(n):\n    if n <=",
  },
  {
    id: "curious-tale",
    label: "Story Opening",
    prompt: "Once upon a time, a curious",
  },
]);

export const CLOZE_PRESETS = Object.freeze([
  {
    id: "bank-river",
    label: "Muddy Bank (River)",
    sentence: "The bank was muddy after the [MASK] overflowed its channel.",
    candidates: ["river", "water", "stream", "flood", "rain"],
    note: "Right context ('overflowed its channel') resolves 'bank' as a riverbank and boosts 'river'.",
  },
  {
    id: "bank-cash",
    label: "Withdrew Cash (Branch)",
    sentence: "She withdrew cash from the [MASK] on Main Street.",
    candidates: ["bank", "ATM", "store", "branch", "teller"],
    note: "Left context already hints at finance; right context ('on Main Street') sharpens physical location.",
  },
  {
    id: "eiffel-tower",
    label: "Eiffel Tower Clue",
    sentence: "In July, tourists visit [MASK] to see the Eiffel Tower.",
    candidates: ["Paris", "France", "London", "Rome", "Europe"],
    note: "Right-context syntax probe: compare how the 32M bidirectional encoder redistributes mass across places and pronouns versus the 150M left-only causal decoder.",
  },
  {
    id: "python-def",
    label: "Python Keyword Clue",
    sentence: "In Python, you define a reusable [MASK] using the def keyword.",
    candidates: ["function", "method", "class", "module", "variable"],
    note: "Right context ('using the def keyword') collapses entropy onto 'function'.",
  },
  {
    id: "mountain-fish",
    label: "Mountain Lake Clue",
    sentence: "The fisherman caught a huge [MASK] in the cold mountain lake.",
    candidates: ["trout", "fish", "salmon", "bass", "pike"],
    note: "Right context ('cold mountain lake') steers predictions toward freshwater species.",
  },
  {
    id: "gravity-earth",
    label: "Physics Clue",
    sentence: "Gravity pulls every dropped [MASK] toward the center of the Earth.",
    candidates: ["object", "body", "ball", "item", "stone"],
    note: "Demonstrates how both models agree when left syntax strongly constrains the noun slot.",
  },
]);
