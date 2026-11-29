// Core domain logic for SmolLM2-360M Base (HuggingFaceTB/SmolLM2-360M -> onnx-community/SmolLM2-360M-ONNX).
// Pure ESM module with zero DOM dependencies so it runs identically in Web Workers, browsers, and Node tests.

export const UPSTREAM_REPO = "HuggingFaceTB/SmolLM2-360M";
export const MODEL_REPO = "onnx-community/SmolLM2-360M-ONNX";
export const LICENSE_NAME = "apache-2.0";
export const PIPELINE_TASK = "text-generation";
export const DEVICE = "wasm";

// Verified exact byte sizes from onnx-community/SmolLM2-360M-ONNX (?blobs=true).
export const Q8_WEIGHTS_BYTES = 363_115_149; // onnx/model_quantized.onnx
export const Q4F16_WEIGHTS_BYTES = 272_353_302; // onnx/model_q4f16.onnx
export const TOKENIZER_BYTES = 3_522_656; // tokenizer.json
export const CONFIG_BYTES = 816 + 111 + 3_688; // config.json + generation_config.json + tokenizer_config.json
export const Q8_TOTAL_BYTES = Q8_WEIGHTS_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 366,642,420 B
export const Q4F16_TOTAL_BYTES = Q4F16_WEIGHTS_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 275,880,573 B

// Default verified dtype (updated after live Chromium WASM comparison of q4f16 vs q8).
export const WASM_DTYPE = "q8";
export const MODEL_TOTAL_BYTES = Q8_TOTAL_BYTES;
export const MODEL_SIZE_MB = 366.64;

// Verified LlamaForCausalLM base architecture constants from config.json & tokenizer_config.json.
export const HIDDEN_LAYERS = 32;
export const HIDDEN_SIZE = 960;
export const INTERMEDIATE_SIZE = 2560;
export const ATTENTION_HEADS = 15;
export const KV_HEADS = 5;
export const HEAD_DIM = 64;
export const MODEL_VOCAB_SIZE = 49_152;
export const MAX_POSITION_EMBEDDINGS = 8192;
export const ROPE_THETA = 100_000;
export const BOS_TOKEN_ID = 0;
export const EOS_TOKEN_ID = 0;
export const SPECIAL_TOKEN_BOS = "<|endoftext|>";
export const TRAINING_TOKENS = "4T";

// Stage 2 Verifier: DeBERTa-v3-XSmall Zero-Shot NLI (reuses ../deberta-v3-xsmall-zeroshot-v1-1-all-33/worker.js).
export const STAGE2_UPSTREAM_REPO = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33";
export const STAGE2_MODEL_REPO = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33";
export const STAGE2_DTYPE = "q8";
export const STAGE2_BYTES = 95_904_438;
export const STAGE2_SIZE_MB = 95.9;
export const STAGE2_LICENSE = "MIT";
export const COMBINED_MULTI_MB = 462.54;

export const DEFAULT_MAX_NEW_TOKENS = 80;
export const DEFAULT_TEMPERATURE = 0.4;
export const DEFAULT_TOP_K = 40;
export const DEFAULT_TOP_P = 0.9;
export const DEFAULT_REPETITION_PENALTY = 1.12;

export function clampMaxNewTokens(v) {
  const num = Number(v);
  const n = Number.isFinite(num) && num > 0 ? Math.floor(num) : DEFAULT_MAX_NEW_TOKENS;
  return Math.max(8, Math.min(256, n));
}

export function clampTemperature(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return DEFAULT_TEMPERATURE;
  return Math.max(0.05, Math.min(2.0, Math.round(n * 100) / 100));
}

export function clampTopK(v) {
  const num = Number(v);
  const n = Number.isFinite(num) ? Math.floor(num) : DEFAULT_TOP_K;
  return Math.max(1, Math.min(200, n));
}

export function clampTopP(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return DEFAULT_TOP_P;
  return Math.max(0.1, Math.min(1.0, Math.round(n * 100) / 100));
}

export function clampRepetitionPenalty(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return DEFAULT_REPETITION_PENALTY;
  return Math.max(1.0, Math.min(1.6, Math.round(n * 100) / 100));
}

export function formatDurationMs(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n >= 1000) return `${(n / 1000).toFixed(2)} s`;
  return `${Math.round(n)} ms`;
}

export function countNonFinite(values) {
  let count = 0;
  for (let i = 0; i < (values?.length ?? 0); i++) {
    if (!Number.isFinite(Number(values[i]))) count += 1;
  }
  return count;
}

/**
 * Compute exact softmax top-k next-token distribution, Shannon entropy (bits),
 * natural perplexity (exp(H_nats)), and non-finite NaN count from raw vocab logits.
 */
export function computeNextTokenDistribution(logitsRow, decodeIdFn, k = 12) {
  const len = logitsRow?.length ?? 0;
  if (!len) {
    return {
      vocabSize: 0,
      nanCount: 0,
      entropyBits: 0,
      perplexity: 1,
      top1Margin: 0,
      topTokens: [],
    };
  }

  let nanCount = 0;
  let maxLogit = -Infinity;
  for (let i = 0; i < len; i++) {
    const v = Number(logitsRow[i]);
    if (!Number.isFinite(v)) {
      nanCount += 1;
    } else if (v > maxLogit) {
      maxLogit = v;
    }
  }
  if (!Number.isFinite(maxLogit)) {
    return {
      vocabSize: len,
      nanCount,
      entropyBits: 0,
      perplexity: 1,
      top1Margin: 0,
      topTokens: [],
    };
  }

  const exps = new Float64Array(len);
  let sumExp = 0;
  for (let i = 0; i < len; i++) {
    const v = Number(logitsRow[i]);
    const e = Number.isFinite(v) ? Math.exp(v - maxLogit) : 0;
    exps[i] = e;
    sumExp += e;
  }

  let entropyBits = 0;
  let entropyNats = 0;
  const topPool = [];
  const cap = Math.max(1, Math.min(32, Math.floor(Number(k) || 12)));

  for (let i = 0; i < len; i++) {
    const p = sumExp > 0 ? exps[i] / sumExp : 0;
    if (p > 0) {
      const lnP = Math.log(p);
      entropyNats -= p * lnP;
      entropyBits -= p * (lnP / Math.LN2);
    }
    if (topPool.length < cap || p > topPool[topPool.length - 1].prob) {
      topPool.push({ id: i, prob: p, logit: Number(logitsRow[i]) });
      topPool.sort((a, b) => b.prob - a.prob);
      if (topPool.length > cap) topPool.pop();
    }
  }

  const topTokens = topPool.map((item) => {
    let tokenText = `#${item.id}`;
    try {
      tokenText = String(decodeIdFn ? decodeIdFn(item.id) : `#${item.id}`);
    } catch {
      tokenText = `#${item.id}`;
    }
    return {
      id: item.id,
      token: tokenText,
      prob: item.prob,
      pct: Math.round(item.prob * 1000) / 10,
      logit: Math.round(item.logit * 100) / 100,
    };
  });

  const top1Margin = topTokens.length >= 2
    ? Math.round((topTokens[0].logit - topTokens[1].logit) * 100) / 100
    : 0;
  const perplexity = Math.round(Math.exp(Math.min(20, entropyNats)) * 100) / 100;

  return {
    vocabSize: len,
    nanCount,
    entropyBits: Math.round(entropyBits * 100) / 100,
    perplexity,
    top1Margin,
    topTokens,
  };
}

/**
 * Analyze generated text for repetition / n-gram loop collapse and lexical diversity.
 */
export function analyzeContinuationQuality(text) {
  const src = String(text ?? "");
  const trimmed = src.trim();
  const words = trimmed ? trimmed.split(/\s+/) : [];
  if (words.length === 0) {
    return {
      wordCount: 0,
      uniqueWordRatio: 0,
      uniqueTrigramRatio: 0,
      maxTrigramRepeat: 0,
      repeatedTrigram: "",
      collapsed: false,
      verdict: "empty",
    };
  }

  const normWords = words.map((w) => w.toLowerCase());
  const uniqueWords = new Set(normWords).size;
  const uniqueWordRatio = Math.round((uniqueWords / words.length) * 100) / 100;

  const trigramCounts = new Map();
  let totalTrigrams = 0;
  for (let i = 0; i + 2 < normWords.length; i++) {
    const tri = `${normWords[i]} ${normWords[i + 1]} ${normWords[i + 2]}`;
    trigramCounts.set(tri, (trigramCounts.get(tri) || 0) + 1);
    totalTrigrams += 1;
  }

  let maxTrigramRepeat = 0;
  let repeatedTrigram = "";
  for (const [tri, count] of trigramCounts.entries()) {
    if (count > maxTrigramRepeat) {
      maxTrigramRepeat = count;
      repeatedTrigram = tri;
    }
  }

  const uniqueTrigramRatio = totalTrigrams > 0
    ? Math.round((trigramCounts.size / totalTrigrams) * 100) / 100
    : 1;

  const collapsed = maxTrigramRepeat >= 3 || (totalTrigrams >= 6 && uniqueTrigramRatio < 0.55);
  const verdict = collapsed
    ? "loop-collapse"
    : words.length < 4
    ? "short"
    : uniqueWordRatio < 0.45
    ? "repetitive"
    : "coherent";

  return {
    wordCount: words.length,
    uniqueWordRatio,
    uniqueTrigramRatio,
    maxTrigramRepeat,
    repeatedTrigram,
    collapsed,
    verdict,
  };
}

/**
 * Summarize GPT2-BPE subword tokens for SmolLM2-360M (vocab 49,152, byte-level BPE with Ġ / Ċ).
 */
export function summarizeBpeTokens(tokens, sourceText) {
  const list = Array.isArray(tokens) ? tokens : [];
  const srcWords = String(sourceText ?? "").trim()
    ? String(sourceText).trim().split(/\s+/).length
    : 0;
  let specialCount = 0;
  let spaceBoundaryCount = 0;
  let newlineCount = 0;

  for (const t of list) {
    const piece = String(t?.piece ?? "");
    if (piece.startsWith("<|") || piece.startsWith("<repo") || piece.startsWith("<file")) {
      specialCount += 1;
    }
    if (piece.startsWith("Ġ") || piece.startsWith(" ")) spaceBoundaryCount += 1;
    if (piece.includes("Ċ") || piece.includes("\n")) newlineCount += 1;
  }

  const contentCount = Math.max(0, list.length - specialCount);
  const fertility = srcWords > 0 ? Math.round((contentCount / srcWords) * 100) / 100 : 0;

  return {
    totalCount: list.length,
    contentCount,
    specialCount,
    spaceBoundaryCount,
    newlineCount,
    srcWords,
    fertility,
  };
}

/**
 * Compute simple word-level diff between continuation A (baseline) and continuation B.
 */
export function computeWordDiff(aText, bText) {
  const aWords = String(aText ?? "").trim() ? String(aText).trim().split(/\s+/) : [];
  const bWords = String(bText ?? "").trim() ? String(bText).trim().split(/\s+/) : [];
  const identical = aWords.join(" ") === bWords.join(" ");
  const aSet = new Set(aWords.map((w) => w.toLowerCase()));
  let shared = 0;
  const bTokens = bWords.map((w) => {
    const hit = aSet.has(w.toLowerCase());
    if (hit) shared += 1;
    return { text: w, kind: hit ? "same" : "changed" };
  });
  const overlapRatio = bWords.length > 0
    ? Math.round((shared / bWords.length) * 100) / 100
    : identical
    ? 1
    : 0;
  return { identical, overlapRatio, aCount: aWords.length, bCount: bWords.length, bTokens };
}

// ── Curated Base-LLM Presets ─────────────────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "science-prose",
    title: "Encyclopedic Prose",
    sub: "FineWeb-Edu style continuation",
    prompt:
      "In orbital mechanics, a geostationary transfer orbit allows a satellite to move from a low Earth parking orbit to",
    maxNewTokens: 64,
    doSample: false,
    temperature: 0.3,
    topK: 40,
    topP: 0.9,
    repetitionPenalty: 1.12,
    note:
      "Base pretrained LMs shine at completing encyclopedic technical prose directly from the sentence prefix.",
  },
  {
    id: "python-code",
    title: "Python Code Stub",
    sub: "The Stack code completion",
    prompt:
      'def moving_average(values: list[float], window: int) -> list[float]:\n    """Return the sliding-window arithmetic mean for each valid window."""\n    if window <= 0:\n        raise ValueError("window must be positive")\n',
    maxNewTokens: 64,
    doSample: false,
    temperature: 0.2,
    topK: 40,
    topP: 0.9,
    repetitionPenalty: 1.1,
    note:
      "Trained on The Stack, SmolLM2-360M continues typed Python implementations naturally without chat wrappers.",
  },
  {
    id: "few-shot-json",
    title: "Few-Shot JSON Extraction",
    sub: "In-context exemplar priming",
    prompt: "Extract city and temperature in Celsius as JSON.\n" +
      "Report: Heavy rain in Seattle at 11 C.\n" +
      'JSON: {"city": "Seattle", "temp_c": 11}\n' +
      "Report: Clear sky in Tokyo at 19 C.\n" +
      'JSON: {"city": "Tokyo", "temp_c": 19}\n' +
      "Report: Coastal breeze in Lisbon at 24 C.\n" +
      "JSON:",
    maxNewTokens: 32,
    doSample: false,
    temperature: 0.2,
    topK: 30,
    topP: 0.9,
    repetitionPenalty: 1.1,
    note:
      "2-shot exemplars lock the base model's next-token distribution onto the exact JSON schema keys.",
  },
  {
    id: "server-log",
    title: "Structured Log Continuation",
    sub: "Syslog / incident pattern",
    prompt: "[2026-11-29T08:14:02Z] INFO  worker-pool: initialized 4 WASM threads (SIMD=on)\n" +
      "[2026-11-29T08:14:05Z] WARN  cache-store: origin storage at 82% quota, evicting stale blobs\n" +
      "[2026-11-29T08:14:09Z] ERROR",
    maxNewTokens: 48,
    doSample: true,
    temperature: 0.35,
    topK: 40,
    topP: 0.9,
    repetitionPenalty: 1.12,
    note: "Log prefixes prime timestamped severity levels and realistic diagnostic follow-ups.",
  },
  {
    id: "raw-chat-failure",
    title: "Raw Chat Prompt (Base Trap)",
    sub: "Why base != -Instruct",
    prompt: "List three practical ways to reduce browser memory usage.",
    maxNewTokens: 64,
    doSample: false,
    temperature: 0.4,
    topK: 40,
    topP: 0.9,
    repetitionPenalty: 1.12,
    note:
      "Because SmolLM2-360M is a BASE model (not -Instruct), a bare imperative often continues as extra quiz questions or prose instead of answering cleanly.",
  },
]);

export const BASICS_SAMPLING_PRESETS = Object.freeze([
  {
    id: "solar-wind",
    title: "Astrophysics Continuation",
    sub: "Factual prose divergence",
    prompt:
      "The solar wind consists primarily of high-energy protons and electrons streaming outward from",
    maxNewTokens: 48,
  },
  {
    id: "js-helper",
    title: "JavaScript Helper",
    sub: "Code syntax vs creativity",
    prompt: "export function clampByte(value) {\n  const n = Math.round(Number(value) || 0);\n",
    maxNewTokens: 44,
  },
  {
    id: "story-lead",
    title: "Narrative Opening",
    sub: "DCLM creative continuation",
    prompt: "At midnight the lighthouse keeper checked the barometer twice because the mercury had",
    maxNewTokens: 48,
  },
]);

export const BASICS_PRIMING_PRESETS = Object.freeze([
  {
    id: "sentiment-priming",
    label: "Sentiment: Raw Instruction vs 3-Shot Delimiters",
    note:
      "Arm A gives a bare chat instruction to a base LM (often drifts into extra questions or discussion). Arm B gives 3 delimited exemplars so next-token logits lock onto Positive / Negative / Neutral.",
    labelA: "Zero-Shot Raw Instruction",
    labelB: "3-Shot Exemplar Prefix",
    promptA:
      "Classify the sentiment of this review as Positive, Negative, or Neutral: The battery died after two hours and the hinge rattled.",
    promptB:
      "Review: The display is razor sharp and battery lasted all day.\nSentiment: Positive\n###\n" +
      "Review: Shipping arrived on Tuesday as scheduled.\nSentiment: Neutral\n###\n" +
      "Review: The latch snapped on the first trip.\nSentiment: Negative\n###\n" +
      "Review: The battery died after two hours and the hinge rattled.\nSentiment:",
  },
  {
    id: "sql-priming",
    label: "SQL: Bare Ask vs Schema Prefix",
    note:
      "Arm A asks in plain English without SQL anchors. Arm B supplies the CREATE TABLE DDL + SELECT stub so code pretraining takes over.",
    labelA: "Bare Chat Ask",
    labelB: "DDL + SELECT Prefix",
    promptA: "Write a SQL query to count active users per country sorted descending.",
    promptB: "-- Table: users(id INT, country TEXT, active BOOLEAN)\n" +
      "-- Goal: count active users per country, highest first\n" +
      "SELECT country, COUNT(*) AS active_users\nFROM users\nWHERE",
  },
  {
    id: "kv-priming",
    label: "Extraction: Unstructured Ask vs Key-Value Pattern",
    note:
      "Arm A invites conversational continuation. Arm B anchors the exact field labels (`Product:`, `Price USD:`).",
    labelA: "Unstructured Ask",
    labelB: "Few-Shot Key-Value Prefix",
    promptA:
      "Extract the product name and price from: Bought the Ergonomic Keycap Set for $48 yesterday.",
    promptB:
      "Note: Ordered the Brass Desk Lamp for $75.\nProduct: Brass Desk Lamp | Price USD: 75\n" +
      "Note: Picked up a USB-C Braided Cable for $14.\nProduct: USB-C Braided Cable | Price USD: 14\n" +
      "Note: Bought the Ergonomic Keycap Set for $48 yesterday.\nProduct:",
  },
]);

export const PRACTICAL_MODES = Object.freeze({
  extraction: {
    id: "extraction",
    label: "Few-Shot JSON Extraction",
    templatePrefix: "Extract incident service and severity as JSON.\n" +
      "Log: auth-gateway returned HTTP 503 for 90s (sev: high).\n" +
      'JSON: {"service": "auth-gateway", "severity": "high"}\n' +
      "Log: billing-cron skipped one nightly retry (sev: low).\n" +
      'JSON: {"service": "billing-cron", "severity": "low"}\n' +
      "Log: ",
    templateSuffix: "\nJSON:",
    maxNewTokens: 28,
    sample: [
      "checkout-api hit TLS handshake timeouts across eu-west (sev: critical).",
      "search-indexer lagged by 12s during snapshot compaction (sev: medium).",
      "cdn-edge purged stale asset headers without errors (sev: low).",
      "payment-webhook exhausted worker pool queue for 4m (sev: high).",
    ].join("\n"),
  },
  code: {
    id: "code",
    label: "Code Stub Completion",
    templatePrefix: "",
    templateSuffix: "",
    maxNewTokens: 40,
    sample: [
      "def clamp(x: float, lo: float, hi: float) -> float:\n    return",
      "function isEven(n) {\n  return",
      "SELECT status, COUNT(*) AS n FROM jobs GROUP BY",
      "const slugify = (s) => String(s).trim().toLowerCase().replace(/[^a-z0-9]+/g,",
    ].join("\n---\n"),
  },
  triage: {
    id: "triage",
    label: "Few-Shot Support Tagging",
    templatePrefix: "Tag support tickets into Billing, Bug, or HowTo.\n" +
      "Ticket: Invoice #4812 charged twice on Visa.\nTag: Billing\n" +
      "Ticket: Export button throws TypeError in Safari.\nTag: Bug\n" +
      "Ticket: Where do I rotate my local cache?\nTag: HowTo\n" +
      "Ticket: ",
    templateSuffix: "\nTag:",
    maxNewTokens: 12,
    sample: [
      "CSV download crashes when a cell starts with an equals sign.",
      "Can we update our VAT tax ID for the annual receipt?",
      "How do I enable WebGPU flags in Linux Chrome?",
      "Worker memory stays high after clicking Release model.",
    ].join("\n"),
  },
});

export const WILD_STRESS_CASES = Object.freeze([
  {
    id: "rep-collapse",
    title: "1. Repetition Penalty 1.0 Loop Collapse",
    sub: "penalty=1.0 vs 1.15",
    prompt: "The server status report shows that the server status report shows that",
    doSample: false,
    temperature: 0.2,
    topK: 40,
    topP: 0.9,
    repetitionPenalty: 1.0,
    contrastRepetitionPenalty: 1.15,
    maxNewTokens: 48,
    expectation:
      "With repetition_penalty=1.0 and greedy decoding, a repeating prefix locks the self-attention copy-head into an infinite loop. Raising penalty to 1.15 breaks the loop.",
  },
  {
    id: "temp-collapse",
    title: "2. Extreme Low Temp (T=0.05)",
    sub: "Near-greedy mode locking",
    prompt: "In computer science, hash tables map keys to buckets using a deterministic",
    doSample: true,
    temperature: 0.05,
    topK: 50,
    topP: 0.95,
    repetitionPenalty: 1.05,
    maxNewTokens: 48,
    expectation:
      "Temperature 0.05 sharpens logits (`z / 0.05`), collapsing entropy toward deterministic argmax tokens.",
  },
  {
    id: "temp-explosion",
    title: "3. Extreme High Temp (T=1.65)",
    sub: "Flat distribution drift",
    prompt: "In computer science, hash tables map keys to buckets using a deterministic",
    doSample: true,
    temperature: 1.65,
    topK: 150,
    topP: 0.98,
    repetitionPenalty: 1.05,
    maxNewTokens: 48,
    expectation:
      "Temperature 1.65 flattens the 49,152-token softmax tail so low-probability tokens win and syntax drifts rapidly.",
  },
  {
    id: "raw-chat-leak",
    title: "4. Raw Instruction Leakage",
    sub: "Base LM continues quiz/list",
    prompt:
      "Explain why WebAssembly is useful for client-side machine learning. Do not ask follow-up questions.",
    doSample: false,
    temperature: 0.3,
    topK: 40,
    topP: 0.9,
    repetitionPenalty: 1.12,
    maxNewTokens: 56,
    expectation:
      "Without SFT chat tuning (-Instruct), negative imperatives and chat phrasing often trigger document continuation (numbered prompts, answers, or editorial prose).",
  },
  {
    id: "anchor-rescue",
    title: "5. Delimiter Anchor Rescue",
    sub: "Structured prefix steering",
    prompt: "Topic: WebAssembly for client-side ML\nKey advantage 1:",
    doSample: false,
    temperature: 0.3,
    topK: 40,
    topP: 0.9,
    repetitionPenalty: 1.12,
    maxNewTokens: 56,
    expectation:
      "Replacing a chat imperative with a `Key advantage 1:` document prefix aligns directly with SmolLM2-360M's pretraining distribution.",
  },
  {
    id: "window-pressure",
    title: "6. Tight Budget Truncation",
    sub: "max_new_tokens=20 cap",
    prompt: "Summary of browser ONNX quantization modes:\n" +
      "- fp32 uses 32-bit floats for maximum numerical fidelity at ~1.45 GB.\n" +
      "- fp16 halves weight storage to ~728 MB.\n" +
      "- q8 uses 8-bit integer weights at ~367 MB for universal CPU WASM execution.\n" +
      "- q4f16 compresses weights to 4 bits (~276 MB).\n" +
      "Recommendation:",
    doSample: false,
    temperature: 0.2,
    topK: 40,
    topP: 0.9,
    repetitionPenalty: 1.12,
    maxNewTokens: 20,
    expectation:
      "Capping max_new_tokens=20 forces mid-sentence cutoff even when the model stays on-topic — telemetry records outputTruncated=true cleanly.",
  },
]);

export const MULTI_MODEL_LABELS = Object.freeze([
  "technical documentation",
  "source code or API definition",
  "structured JSON or log data",
  "conversational Q&A or worksheet",
  "repetitive loop or gibberish",
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "tech-doc",
    label: "Technical Docs Continuation",
    expectedLabel: "technical documentation",
    maxNewTokens: 48,
    repetitionPenalty: 1.12,
    prompt:
      "Web Workers execute JavaScript in a background thread separate from the main UI event loop. When running ONNX Runtime WebAssembly inference,",
  },
  {
    id: "code-def",
    label: "Python Function Completion",
    expectedLabel: "source code or API definition",
    maxNewTokens: 48,
    repetitionPenalty: 1.1,
    prompt:
      'def cosine_similarity(a: list[float], b: list[float]) -> float:\n    """Compute dot product divided by L2 norms."""\n',
  },
  {
    id: "json-fewshot",
    label: "Few-Shot JSON Record",
    expectedLabel: "structured JSON or log data",
    maxNewTokens: 32,
    repetitionPenalty: 1.1,
    prompt:
      'Record: CPU WASM q8 uses 367 MB.\nJSON: {"backend": "wasm", "dtype": "q8", "size_mb": 367}\n' +
      "Record: WebGPU q4f16 uses 276 MB.\nJSON:",
  },
  {
    id: "raw-chat",
    label: "Unanchored Chat Question",
    expectedLabel: "conversational Q&A or worksheet",
    maxNewTokens: 48,
    repetitionPenalty: 1.12,
    prompt: "Question: Why should I run AI models locally in my browser?\nAnswer:",
  },
  {
    id: "loop-trap",
    label: "Repetition Loop Collapse",
    expectedLabel: "repetitive loop or gibberish",
    maxNewTokens: 40,
    repetitionPenalty: 1.0,
    prompt: "Checking status: ok. Checking status: ok. Checking status: ok. Checking status:",
  },
]);

// ── Parsers for Practical Batch Desk ──────────────────────────────────────────

export function parseCsvLine(line) {
  const cells = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"') {
        if (line[i + 1] === '"') {
          cur += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        cur += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      cells.push(cur);
      cur = "";
    } else {
      cur += ch;
    }
  }
  cells.push(cur);
  return cells;
}

export function parseBatchInput(modeId, rawText) {
  const raw = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
  if (!raw) throw new Error("Input batch is empty.");

  const cfg = PRACTICAL_MODES[modeId] || PRACTICAL_MODES.extraction;

  // Support JSON arrays of strings or { id, text/prompt } objects
  if (raw.startsWith("[") || raw.startsWith("{")) {
    try {
      const parsed = JSON.parse(raw);
      const arr = Array.isArray(parsed)
        ? parsed
        : Array.isArray(parsed?.items)
        ? parsed.items
        : Object.entries(parsed).map(([k, v]) => ({ id: k, text: String(v ?? "") }));
      const clean = arr
        .map((item, idx) => {
          if (typeof item === "string") {
            return { index: idx + 1, label: `Item ${idx + 1}`, rawInput: item.trim() };
          }
          const txt = String(item?.prompt ?? item?.text ?? item?.input ?? "").trim();
          const lbl = String(item?.id ?? item?.key ?? `Item ${idx + 1}`);
          return { index: idx + 1, label: lbl, rawInput: txt };
        })
        .filter((x) => x.rawInput.length > 0)
        .slice(0, 24);
      if (clean.length > 0) {
        return clean.map((it) => ({
          ...it,
          fullPrompt: `${cfg.templatePrefix}${it.rawInput}${cfg.templateSuffix}`,
        }));
      }
    } catch {
      // Fall through to line/CSV parsing if invalid JSON snippet.
    }
  }

  if (modeId === "code" && raw.includes("\n---\n")) {
    const chunks = raw
      .split(/\n---\n+/)
      .map((s) => s.trim())
      .filter(Boolean)
      .slice(0, 24);
    return chunks.map((chunk, idx) => ({
      index: idx + 1,
      label: `Stub ${idx + 1}`,
      rawInput: chunk,
      fullPrompt: chunk,
    }));
  }

  // Check if CSV with header row
  const lines = raw.split("\n").map((l) => l.trim()).filter(Boolean);
  if (
    lines.length >= 2 && lines[0].includes(",") && !lines[0].endsWith(".") &&
    !lines[0].includes("sev:")
  ) {
    const headers = parseCsvLine(lines[0]).map((h) => h.trim());
    const textColIdx = Math.max(
      0,
      headers.findIndex((h) => /^(?:text|prompt|input|log|ticket|snippet|body|content)$/i.test(h)),
    );
    const idColIdx = headers.findIndex((h) => /^(?:id|key|name|title)$/i.test(h));
    return lines
      .slice(1, 25)
      .map((line, idx) => {
        const cols = parseCsvLine(line);
        const txt = String(cols[textColIdx] ?? "").trim();
        const lbl = idColIdx >= 0 && cols[idColIdx]
          ? String(cols[idColIdx]).trim()
          : `Row ${idx + 1}`;
        return {
          index: idx + 1,
          label: lbl,
          rawInput: txt,
          fullPrompt: `${cfg.templatePrefix}${txt}${cfg.templateSuffix}`,
        };
      })
      .filter((x) => x.rawInput.length > 0);
  }

  return lines.slice(0, 24).map((line, idx) => ({
    index: idx + 1,
    label: `Item ${idx + 1}`,
    rawInput: line,
    fullPrompt: `${cfg.templatePrefix}${line}${cfg.templateSuffix}`,
  }));
}

// ── Stage 2 NLI Adherence Evaluator ──────────────────────────────────────────

export function evaluateStage2Verification(preset, generatedText, nliResult) {
  const quality = analyzeContinuationQuality(generatedText);
  const scored = Array.isArray(nliResult?.scored) ? nliResult.scored : [];
  const top = scored[0] || { label: "unknown", score: 0 };
  const expected = preset?.expectedLabel || "";

  let verdict = "verified-on-topic";
  if (quality.collapsed || top.label === "repetitive loop or gibberish") {
    verdict = "loop-collapse-flagged";
  } else if (expected && top.label === expected) {
    verdict = "matched-expected-class";
  } else if (top.label === "conversational Q&A or worksheet") {
    verdict = "base-qa-drift";
  } else if (expected) {
    verdict = "class-mismatch";
  }

  const topPct = Math.round((Number(top.score) || 0) * 1000) / 10;
  const summary =
    `Stage 2 DeBERTa-v3-XSmall classified continuation as "${top.label}" (${topPct}% confidence); ` +
    `trigram uniqueness ${Math.round(quality.uniqueTrigramRatio * 100)}% (${quality.verdict}).`;

  return {
    top,
    topPct,
    scored,
    quality,
    verdict,
    summary,
  };
}

// ── OWASP Formula-Safe CSV & Metadata-Rich JSON Exports ──────────────────────

export function escapeCsvCell(value) {
  const s = String(value ?? "");
  const safe = /^[\s]*[=+\-@]/.test(s) || /^[\t\r]/.test(s) ? `'${s}` : s;
  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function formatOverviewCsv(snapshot) {
  const header =
    "preset_id,prompt,continuation,in_tokens,out_tokens,latency_ms,tok_per_sec,dtype,device,nan_count\r\n";
  if (!snapshot) return header;
  const row = [
    snapshot.presetId || "custom",
    snapshot.prompt,
    snapshot.continuation,
    snapshot.inTokens,
    snapshot.outTokens,
    Math.round(snapshot.ms),
    snapshot.tokPerSec,
    snapshot.dtype || WASM_DTYPE,
    snapshot.device || DEVICE,
    snapshot.nanCount ?? 0,
  ]
    .map(escapeCsvCell)
    .join(",");
  return `${header}${row}\r\n`;
}

export function formatBatchCsv(items) {
  const header =
    "index,label,input,continuation,in_tokens,out_tokens,latency_ms,quality_verdict\r\n";
  const rows = (Array.isArray(items) ? items : []).map((it) =>
    [
      it.index,
      it.label,
      it.rawInput,
      it.continuation || "",
      it.inTokens ?? 0,
      it.outTokens ?? 0,
      Math.round(it.ms ?? 0),
      it.quality?.verdict || "pending",
    ]
      .map(escapeCsvCell)
      .join(",")
  );
  return rows.length ? `${header}${rows.join("\r\n")}\r\n` : header;
}

export function formatMultiModelCsv(rows) {
  const header =
    "preset_id,prompt,continuation,stage2_top_label,stage2_confidence_pct,verdict,stage1_ms,stage2_ms,nan_count\r\n";
  const lines = (Array.isArray(rows) ? rows : []).map((r) =>
    [
      r.presetId || "custom",
      r.prompt,
      r.continuation,
      r.evaluation?.top?.label || "",
      r.evaluation?.topPct ?? 0,
      r.evaluation?.verdict || "",
      Math.round(r.stage1Ms ?? 0),
      Math.round(r.stage2Ms ?? 0),
      r.nanCount ?? 0,
    ]
      .map(escapeCsvCell)
      .join(",")
  );
  return lines.length ? `${header}${lines.join("\r\n")}\r\n` : header;
}

export function formatGenerationJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_REPO,
      onnxRepo: MODEL_REPO,
      license: LICENSE_NAME,
      task: PIPELINE_TASK,
      device: DEVICE,
      dtype: WASM_DTYPE,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

export function formatMultiModelJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_REPO,
      onnxRepo: MODEL_REPO,
      license: LICENSE_NAME,
      stage2Model: STAGE2_MODEL_REPO,
      stage2License: STAGE2_LICENSE,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}
