// Pure domain logic, presets, BPE / logit / repetition telemetry, Stage 2 entity hallucination
// auditing, and OWASP-safe CSV/JSON exporters for pythia-70m-deduped (zero DOM dependency).
//
// Upstream: EleutherAI/pythia-70m-deduped (Apache-2.0, trained on deduplicated The Pile)
// ONNX:     Xenova/pythia-70m-deduped (73,556,820 B = 73.56 MB decimal, q8 WASM)
// Arch:     GPTNeoXForCausalLM (6 layers, 8 heads, hidden 512, FFN 2048, rotary_pct 0.25,
//           use_parallel_residual true, max_position_embeddings 2048, vocab_size 50304)

export const MODEL_SLUG = "pythia-70m-deduped";
export const UPSTREAM_ID = "EleutherAI/pythia-70m-deduped";
export const MODEL_ID = "Xenova/pythia-70m-deduped";
export const MODEL_TASK = "text-generation";
export const MODEL_DEVICE = "wasm";
export const MODEL_DTYPE = "q8";
export const MODEL_SIZE_MB = 73.6;
export const MODEL_EXACT_BYTES = 73556820;
export const MODEL_LICENSE = "apache-2.0";

// Already-built Stage 2 sibling model (reuses ../bert-ner/worker.js with zero edits).
export const STAGE2_SLUG = "bert-ner";
export const STAGE2_MODEL_ID = "Xenova/bert-base-NER";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 110;
export const STAGE2_LICENSE = "mit";

export const ARCHITECTURE = Object.freeze({
  className: "GPTNeoXForCausalLM",
  modelType: "gpt_neox",
  layers: 6,
  heads: 8,
  hiddenSize: 512,
  intermediateSize: 2048,
  headDim: 64,
  rotaryPct: 0.25,
  rotaryDims: 16,
  passthroughDims: 48,
  rotaryBase: 10000,
  useParallelResidual: true,
  maxPositionEmbeddings: 2048,
  vocabSize: 50304,
  bosToken: "<|endoftext|>",
  eosToken: "<|endoftext|>",
  eosTokenId: 0,
  nonEmbeddingParams: 18915328,
  totalParamsApprox: 70426624,
});

export const ENTITY_LABELS = Object.freeze({
  PER: "Person",
  ORG: "Organization",
  LOC: "Location",
  MISC: "Misc",
});

// Base-LM document-continuation starters (not chat prompts — Pythia is non-instruct).
export const PROMPT_STARTERS = Object.freeze([
  {
    id: "wiki-geography",
    label: "Encyclopedia lead",
    prompt: "The capital of France is",
    note: "Classic base-LM factual continuation benchmark from The Pile.",
  },
  {
    id: "systems-rfc",
    label: "Systems RFC",
    prompt: "In a distributed storage engine, write-ahead logging guarantees durability by",
    note: "Technical prose continuation showing domain register tracking.",
  },
  {
    id: "science-abstract",
    label: "Science abstract",
    prompt:
      "Abstract: We investigate rotary position embeddings in small transformer decoders and observe that",
    note: "Academic abstract prefix matching arXiv slices of deduplicated The Pile.",
  },
  {
    id: "historical-note",
    label: "Historical chronicle",
    prompt:
      "During the autumn of 1957, engineers at the observatory recorded an unexpected signal from",
    note: "Narrative non-fiction prefix suited to next-token sampling exploration.",
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "factual-prefix",
    label: "Factual lead",
    prompt:
      "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions, extending from",
    note: "Compare deterministic greedy continuation against temperature & top-k sampling.",
  },
  {
    id: "bpe-compounds",
    label: "BPE subwords",
    prompt:
      "GPTNeoXForCausalLM applies partial RoPE (rotary_pct=0.25) across 50,304 byte-level BPE tokens:",
    note:
      "Inspect how CamelCase identifiers, punctuation, and leading spaces split in GPT-NeoX BPE.",
  },
  {
    id: "code-fragment",
    label: "Python snippet",
    prompt:
      "def binary_search(items, target):\n    low, high = 0, len(items) - 1\n    while low <= high:\n        mid =",
    note: "Inspect indentation whitespace tokens and next-token probability sharpness.",
  },
  {
    id: "numeric-log",
    label: "Telemetry log",
    prompt: "2026-11-30T14:00:00Z service=worker-pool status=degraded latency_p99_ms=412 note:",
    note: "Inspect digit chunking and log-entry completion behavior.",
  },
]);

export const PRACTICAL_STARTERS = Object.freeze([
  {
    id: "ops-postmortem",
    label: "Incident summary",
    category: "ops-log",
    prefix:
      "Incident #418 Postmortem — Summary: Elevated 502 responses in eu-west were triggered when",
  },
  {
    id: "release-notes",
    label: "Release changelog",
    category: "changelog",
    prefix:
      "Changelog v2.4.0 — Performance improvements: Replaced synchronous JSON parsing on the UI thread with",
  },
  {
    id: "runbook-step",
    label: "Runbook check",
    category: "runbook",
    prefix:
      "Runbook Step 3 (Cache Rollback): Before flushing the edge cache, verify that origin health checks",
  },
  {
    id: "bench-note",
    label: "Benchmark memo",
    category: "benchmark",
    prefix:
      "Quantization Note (INT8 WASM): Reducing decoder weights from fp32 (282 MB) to q8 (71.4 MB) lowered memory footprint while",
  },
]);

export const WILD_EXPERIMENTS = Object.freeze([
  {
    id: "qa-priming",
    label: "Unprimed QA vs Few-Shot",
    hypothesis:
      "Without instruction tuning, a bare question often spawns another question or meandering prose; a 2-shot Q/A prefix anchors the continuation pattern.",
    unprimedLabel: "Unprimed question",
    unprimedPrompt: "Question: What planet is closest to the Sun?\nAnswer:",
    primedLabel: "Few-shot primed",
    primedPrompt:
      "Question: What is the chemical symbol for water?\nAnswer: H2O.\n\nQuestion: What language is spoken in Brazil?\nAnswer: Portuguese.\n\nQuestion: What planet is closest to the Sun?\nAnswer:",
    maxNewTokens: 28,
    repetitionPenaltyA: 1.0,
    repetitionPenaltyB: 1.12,
  },
  {
    id: "sentiment-priming",
    label: "Instruction vs Pattern",
    hypothesis:
      "Imperative chat phrasing ('Classify this review...') fails on a 70M base LM; inline pattern completion ('Text: ... Sentiment:') steers token probabilities.",
    unprimedLabel: "Chat instruction",
    unprimedPrompt:
      "Classify the sentiment of the following sentence as Positive or Negative: The battery died after twenty minutes.",
    primedLabel: "Few-shot pattern",
    primedPrompt:
      "Review: Fast shipping and crisp display.\nSentiment: Positive\n\nReview: Screen arrived cracked and support ignored me.\nSentiment: Negative\n\nReview: The battery died after twenty minutes.\nSentiment:",
    maxNewTokens: 24,
    repetitionPenaltyA: 1.0,
    repetitionPenaltyB: 1.1,
  },
  {
    id: "schema-priming",
    label: "JSON Request vs Few-Shot",
    hypothesis:
      "Asking for JSON prose causes drift; demonstrating two structured key-value lines induces structural imitation.",
    unprimedLabel: "Unprimed request",
    unprimedPrompt: "Output a JSON object with keys city and country for Kyoto.",
    primedLabel: "2-shot record primer",
    primedPrompt:
      '{"city": "Lisbon", "country": "Portugal"}\n{"city": "Oslo", "country": "Norway"}\n{"city": "Kyoto", "country":',
    maxNewTokens: 24,
    repetitionPenaltyA: 1.0,
    repetitionPenaltyB: 1.1,
  },
  {
    id: "repetition-trap",
    label: "Repetition Loop Stress",
    hypothesis:
      "Greedy decoding with repetition_penalty = 1.0 on a cyclical prefix traps small causal LMs in degenerate loops; raising repetition_penalty to 1.28 breaks the cycle.",
    unprimedLabel: "Greedy penalty 1.00",
    unprimedPrompt:
      "Step 1: Check the sensor reading. Step 2: Check the sensor reading. Step 3: Check the sensor",
    primedLabel: "Penalized 1.28",
    primedPrompt:
      "Step 1: Check the sensor reading. Step 2: Check the sensor reading. Step 3: Check the sensor",
    maxNewTokens: 40,
    repetitionPenaltyA: 1.0,
    repetitionPenaltyB: 1.28,
  },
]);

export const MULTIMODEL_PRESETS = Object.freeze([
  {
    id: "paris-wire",
    label: "Diplomacy wire",
    prompt: "In Paris, European Space Agency engineers met with delegates from Berlin to review",
    note:
      "Tests whether Pythia invents additional cities, people, or institutions beyond Paris / ESA / Berlin.",
  },
  {
    id: "tech-brief",
    label: "Hardware brief",
    prompt:
      "Researchers at Stanford University and IBM published a technical report on quantum error correction led by",
    note:
      "Prompt explicitly cues a person name ('led by') so Stage 2 BERT-NER catches newly fabricated PER/ORG entities.",
  },
  {
    id: "climate-report",
    label: "Expedition log",
    prompt:
      "The polar vessel departed Reykjavik in June under the direction of Dr. Hannah Lindholm to survey",
    note: "Checks preservation of grounded PER/LOC spans vs newly introduced geographic names.",
  },
  {
    id: "history-excerpt",
    label: "Archive excerpt",
    prompt:
      "Following the 1969 conference in Geneva, representatives from CERN and the United Nations drafted",
    note: "Rich ORG/LOC prefix demonstrating CoNLL-2003 entity grounding vs continuation drift.",
  },
]);

/**
 * Clamp and normalize generation hyperparameters to safe, browser-responsive bounds.
 */
export function clampGenOptions(opts = {}) {
  const maxNewTokens = Math.max(1, Math.min(160, Math.round(Number(opts.maxNewTokens) || 32)));
  const doSample = Boolean(opts.doSample);
  const temperature = Math.max(0.05, Math.min(2.0, Number(opts.temperature) || 0.7));
  const topK = Math.max(1, Math.min(200, Math.round(Number(opts.topK) || 40)));
  const topP = Math.max(0.05, Math.min(1.0, Number(opts.topP) || 0.92));
  const repetitionPenalty = Math.max(
    1.0,
    Math.min(1.6, Number(opts.repetitionPenalty) || 1.08),
  );
  return {
    maxNewTokens,
    doSample,
    temperature: Number(temperature.toFixed(2)),
    topK,
    topP: Number(topP.toFixed(2)),
    repetitionPenalty: Number(repetitionPenalty.toFixed(2)),
  };
}

/**
 * Numerically stable softmax top-K, Shannon entropy (bits), perplexity, and NaN audit over a single
 * vocabulary logit vector (length 50,304 for GPTNeoXForCausalLM).
 */
export function computeTopKFromLogits(
  logitsRow,
  k = 8,
  { temperature = 1.0, decodeToken = null } = {},
) {
  if (!logitsRow || typeof logitsRow.length !== "number" || logitsRow.length === 0) {
    return {
      topK: [],
      entropyBits: 0,
      perplexity: 1,
      totalVocab: 0,
      nanCount: 0,
    };
  }

  const vocab = logitsRow.length;
  const temp = Math.max(0.05, Number(temperature) || 1.0);
  const limit = Math.max(1, Math.min(vocab, Math.round(Number(k) || 8)));

  let maxScaled = -Infinity;
  let nanCount = 0;
  for (let i = 0; i < vocab; i++) {
    const v = logitsRow[i];
    if (!Number.isFinite(v)) {
      nanCount += 1;
      continue;
    }
    const scaled = v / temp;
    if (scaled > maxScaled) maxScaled = scaled;
  }

  if (!Number.isFinite(maxScaled)) {
    return {
      topK: [],
      entropyBits: 0,
      perplexity: 1,
      totalVocab: vocab,
      nanCount,
    };
  }

  let sumExp = 0;
  for (let i = 0; i < vocab; i++) {
    const v = logitsRow[i];
    if (!Number.isFinite(v)) continue;
    sumExp += Math.exp(v / temp - maxScaled);
  }
  const logZ = maxScaled + Math.log(sumExp || 1);

  // Track top-K via small sorted insertion buffer + compute exact Shannon entropy in bits.
  const best = [];
  let entropyNats = 0;
  for (let i = 0; i < vocab; i++) {
    const raw = logitsRow[i];
    if (!Number.isFinite(raw)) continue;
    const logP = raw / temp - logZ;
    const p = Math.exp(logP);
    if (p > 0) entropyNats -= p * logP;

    if (best.length < limit || raw > best[best.length - 1].logit) {
      const entry = { id: i, logit: Number(raw), prob: p };
      let pos = best.length;
      while (pos > 0 && best[pos - 1].logit < entry.logit) {
        pos -= 1;
      }
      best.splice(pos, 0, entry);
      if (best.length > limit) best.pop();
    }
  }

  const entropyBits = entropyNats / Math.LN2;
  const topK = best.map((item) => {
    const text = typeof decodeToken === "function" ? String(decodeToken(item.id)) : `#${item.id}`;
    return {
      id: item.id,
      text,
      display: formatVisibleToken(text),
      logit: Number(item.logit.toFixed(4)),
      prob: item.prob,
    };
  });

  return {
    topK,
    entropyBits: Number(entropyBits.toFixed(3)),
    perplexity: Number(Math.pow(2, Math.min(entropyBits, 20)).toFixed(2)),
    totalVocab: vocab,
    nanCount,
  };
}

/**
 * Make invisible whitespace tokens legible inside BPE token chips without altering raw text.
 */
export function formatVisibleToken(piece) {
  const s = String(piece ?? "");
  if (s === "") return "∅";
  return s
    .replace(/\r/g, "␍")
    .replace(/\n/g, "↵")
    .replace(/\t/g, "⇥")
    .replace(/ /g, "␣");
}

/**
 * Compute byte-level UTF-8 length of a string (works in Node and browsers).
 */
export function utf8ByteLength(str) {
  const s = String(str ?? "");
  if (typeof TextEncoder !== "undefined") {
    return new TextEncoder().encode(s).length;
  }
  return s.length;
}

/**
 * Summarize GPT-NeoX 50,304-vocab BPE tokenization and partial-RoPE context usage.
 */
export function analyzeTokenPieces(pieces = []) {
  const list = Array.isArray(pieces) ? pieces : [];
  let charCount = 0;
  let byteCount = 0;
  let leadingSpaceCount = 0;
  let newlineCount = 0;
  let specialCount = 0;
  let multiByteCount = 0;

  for (const item of list) {
    const text = String(item?.text ?? "");
    const bytes = Number.isFinite(item?.bytes) ? item.bytes : utf8ByteLength(text);
    charCount += text.length;
    byteCount += bytes;
    if (text.startsWith(" ")) leadingSpaceCount += 1;
    if (text.includes("\n")) newlineCount += 1;
    if (item?.isSpecial || item?.id === ARCHITECTURE.eosTokenId) specialCount += 1;
    if (bytes > text.length) multiByteCount += 1;
  }

  const tokenCount = list.length;
  const contextUsedPct = Number(
    ((tokenCount / ARCHITECTURE.maxPositionEmbeddings) * 100).toFixed(2),
  );
  return {
    tokenCount,
    charCount,
    byteCount,
    charsPerToken: tokenCount > 0 ? Number((charCount / tokenCount).toFixed(2)) : 0,
    bytesPerToken: tokenCount > 0 ? Number((byteCount / tokenCount).toFixed(2)) : 0,
    leadingSpaceCount,
    newlineCount,
    specialCount,
    multiByteCount,
    contextUsedPct,
    contextLimit: ARCHITECTURE.maxPositionEmbeddings,
    rotaryDimsPerHead: ARCHITECTURE.rotaryDims,
    passthroughDimsPerHead: ARCHITECTURE.passthroughDims,
  };
}

/**
 * Measure lexical diversity (distinct-1 / distinct-2 / distinct-3) and degenerate repetition loops
 * on base-LM generated continuations.
 */
export function computeRepetitionMetrics(text = "", tokenIds = []) {
  const words = String(text ?? "")
    .toLowerCase()
    .match(/[a-z0-9']+/g) || [];
  const ids = Array.isArray(tokenIds) && tokenIds.length > 0 ? tokenIds.map(Number) : words;

  const distinctN = (seq, n) => {
    if (seq.length < n || n <= 0) return seq.length > 0 ? 1 : 0;
    const seen = new Set();
    const total = seq.length - n + 1;
    for (let i = 0; i < total; i++) {
      seen.add(seq.slice(i, i + n).join("\u0001"));
    }
    return Number((seen.size / total).toFixed(3));
  };

  // Detect longest consecutive repeated phrase / token period (periods 1..12).
  let maxLoopRepeats = 1;
  let loopPeriod = 0;
  for (let period = 1; period <= Math.min(12, Math.floor(ids.length / 2)); period++) {
    for (let start = 0; start + period * 2 <= ids.length; start++) {
      let reps = 1;
      while (start + (reps + 1) * period <= ids.length) {
        let match = true;
        for (let k = 0; k < period; k++) {
          if (ids[start + k] !== ids[start + reps * period + k]) {
            match = false;
            break;
          }
        }
        if (!match) break;
        reps += 1;
      }
      if (reps > maxLoopRepeats) {
        maxLoopRepeats = reps;
        loopPeriod = period;
      }
    }
  }

  const d1 = distinctN(words, 1);
  const d2 = distinctN(words, 2);
  const d3 = distinctN(words, 3);

  let verdict = "clean";
  if (words.length === 0) {
    verdict = "empty";
  } else if (maxLoopRepeats >= 3 || (words.length >= 10 && d2 < 0.45)) {
    verdict = "looping";
  } else if (maxLoopRepeats === 2 && loopPeriod >= 3 && d2 < 0.72) {
    verdict = "mild-repeat";
  }

  return {
    wordCount: words.length,
    tokenCount: Array.isArray(tokenIds) ? tokenIds.length : 0,
    distinct1: d1,
    distinct2: d2,
    distinct3: d3,
    maxLoopRepeats,
    loopPeriod,
    verdict,
  };
}

/**
 * Find the first token index where two generated token arrays diverge (Basics greedy vs sampled).
 */
export function findFirstDivergenceIndex(seqA = [], seqB = []) {
  const n = Math.min(seqA.length, seqB.length);
  for (let i = 0; i < n; i++) {
    if (seqA[i] !== seqB[i]) return i;
  }
  return seqA.length === seqB.length ? -1 : n;
}

/**
 * Normalize an entity surface string for case/whitespace-insensitive grounding comparison.
 */
export function normalizeEntityKey(text) {
  return String(text ?? "")
    .toLowerCase()
    .replace(/^[^a-z0-9]+|[^a-z0-9]+$/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * Compare Stage 2 BERT-NER entity spans from the prompt alone against spans across the full
 * prompt + Pythia continuation. Classifies every entity appearing inside the generated continuation
 * as either "grounded" (already named in the prompt) or "invented" (newly introduced by Pythia).
 */
export function auditContinuationEntities(
  prompt = "",
  generated = "",
  promptSpans = [],
  fullSpans = [],
) {
  const promptText = String(prompt ?? "");
  const genText = String(generated ?? "");
  const boundary = promptText.length;

  const promptKeys = new Set();
  const promptEntries = [];
  for (const sp of Array.isArray(promptSpans) ? promptSpans : []) {
    const key = normalizeEntityKey(sp.text);
    if (key) promptKeys.add(key);
    promptEntries.push({
      type: sp.type || "MISC",
      text: String(sp.text ?? ""),
      start: sp.start ?? null,
      end: sp.end ?? null,
      score: Number(sp.score ?? 0),
      status: "prompt",
    });
  }

  const byType = { PER: 0, ORG: 0, LOC: 0, MISC: 0 };
  const inventedByType = { PER: 0, ORG: 0, LOC: 0, MISC: 0 };
  const auditedFull = [];
  const continuationEntities = [];
  const inventedEntities = [];
  const groundedContinuationEntities = [];

  for (const sp of Array.isArray(fullSpans) ? fullSpans : []) {
    const type = ENTITY_LABELS[sp.type] ? sp.type : "MISC";
    const start = sp.start ?? null;
    const end = sp.end ?? null;
    const text = String(sp.text ?? "");
    const score = Number(sp.score ?? 0);
    const key = normalizeEntityKey(text);

    // An entity lies in the generated continuation if its span starts at or past the prompt end
    // (or crosses the prompt boundary into newly generated tokens).
    const inContinuation = start != null
      ? start >= boundary || (end != null && end > boundary)
      : false;

    let status = "prompt";
    if (inContinuation) {
      const grounded = Boolean(
        key &&
          (promptKeys.has(key) ||
            (key.length >= 3 && promptText.toLowerCase().includes(key))),
      );
      status = grounded ? "grounded" : "invented";
    }

    const record = {
      type,
      text,
      start,
      end,
      score,
      inContinuation,
      status,
    };

    byType[type] = (byType[type] || 0) + 1;
    auditedFull.push(record);
    if (inContinuation) {
      continuationEntities.push(record);
      if (status === "invented") {
        inventedEntities.push(record);
        inventedByType[type] = (inventedByType[type] || 0) + 1;
      } else {
        groundedContinuationEntities.push(record);
      }
    }
  }

  const totalContinuation = continuationEntities.length;
  const inventedCount = inventedEntities.length;
  const groundedCount = groundedContinuationEntities.length;
  const inventionRate = totalContinuation > 0
    ? Number((inventedCount / totalContinuation).toFixed(3))
    : 0;

  return {
    promptLength: boundary,
    generatedLength: genText.length,
    promptEntities: promptEntries,
    fullEntities: auditedFull,
    continuationEntities,
    inventedEntities,
    groundedContinuationEntities,
    stats: {
      promptCount: promptEntries.length,
      totalFullCount: auditedFull.length,
      continuationCount: totalContinuation,
      groundedCount,
      inventedCount,
      inventionRate,
      byType,
      inventedByType,
    },
  };
}

/**
 * OWASP formula-injection safe CSV cell escaping: neutralizes leading =, +, -, @, \t, \r.
 */
export function escapeCsvCell(value) {
  const raw = String(value ?? "");
  const neutralized = /^[=+\-@\t\r]/.test(raw) ? `'${raw}` : raw;
  if (/[",\r\n]/.test(neutralized)) {
    return `"${neutralized.replace(/"/g, '""')}"`;
  }
  return neutralized;
}

/**
 * Format Practical batch prefix-autocomplete rows into OWASP-safe CSV.
 */
export function formatBatchCsv(items = []) {
  const header = [
    "id",
    "label",
    "category",
    "status",
    "prefix",
    "generated",
    "prompt_tokens",
    "generated_tokens",
    "latency_ms",
    "tokens_per_sec",
    "distinct_2",
  ];
  const lines = [header.join(",")];
  for (const item of Array.isArray(items) ? items : []) {
    const r = item.result || null;
    const tokSec = r && r.ms > 0 ? ((r.tokens / r.ms) * 1000).toFixed(1) : "";
    const row = [
      item.id ?? "",
      item.label ?? "",
      item.category ?? "",
      item.state ?? "queued",
      item.prefix ?? "",
      r?.generated ?? "",
      r?.promptTokens ?? "",
      r?.tokens ?? "",
      r?.ms ?? "",
      tokSec,
      r?.repetition?.distinct2 ?? "",
    ];
    lines.push(row.map(escapeCsvCell).join(","));
  }
  return lines.join("\n") + "\n";
}

/**
 * Format Practical or Overview JSON export with canonical model metadata.
 */
export function formatPythiaJson(payload = {}) {
  return JSON.stringify(
    {
      model: "Xenova/pythia-70m-deduped",
      upstream: UPSTREAM_ID,
      architecture: ARCHITECTURE.className,
      task: MODEL_TASK,
      device: MODEL_DEVICE,
      dtype: MODEL_DTYPE,
      sizeMB: MODEL_SIZE_MB,
      license: MODEL_LICENSE,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

/**
 * Format Multi-model 2-stage entity audit ledger into OWASP-safe CSV.
 */
export function formatAuditCsv(audit, meta = {}) {
  const header = [
    "index",
    "entity_text",
    "entity_type",
    "origin_status",
    "in_continuation",
    "confidence",
    "char_start",
    "char_end",
    "prompt_excerpt",
  ];
  const lines = [header.join(",")];
  const promptExcerpt = String(meta.prompt ?? "").slice(0, 120);
  const entities = audit?.fullEntities || [];
  for (let i = 0; i < entities.length; i++) {
    const e = entities[i];
    const row = [
      i + 1,
      e.text,
      e.type,
      e.status,
      e.inContinuation ? "yes" : "no",
      Number(e.score ?? 0).toFixed(4),
      e.start ?? "",
      e.end ?? "",
      promptExcerpt,
    ];
    lines.push(row.map(escapeCsvCell).join(","));
  }
  return lines.join("\n") + "\n";
}

/**
 * Format Multi-model 2-stage entity audit export as structured JSON.
 */
export function formatAuditJson(payload = {}) {
  return JSON.stringify(
    {
      stage1Model: MODEL_ID,
      stage1Upstream: UPSTREAM_ID,
      stage1Dtype: MODEL_DTYPE,
      stage1SizeMB: MODEL_SIZE_MB,
      stage2Model: STAGE2_MODEL_ID,
      stage2Dtype: STAGE2_DTYPE,
      stage2SizeMB: STAGE2_SIZE_MB,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}
