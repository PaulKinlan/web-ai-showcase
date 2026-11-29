// Pure constants, T5 task-prefix builders, SentencePiece token classifier, word diff,
// lossless .SRT, formula-safe RFC 4180 CSV, JSON export, and vector cosine math for Google T5-Small.
// Zero DOM or Worker dependencies so Node unit tests and browser workers share one source of truth.

export const UPSTREAM_MODEL_ID = "google-t5/t5-small";
export const MODEL_ID = "Xenova/t5-small";
export const MODEL_LICENSE = "Apache-2.0";
export const HF_TASK = "translation";
export const PIPELINE_TASK = "text2text-generation";
export const WASM_DTYPE = "q8";
export const ENCODER_SIZE_BYTES = 35_640_019;
export const DECODER_SIZE_BYTES = 42_431_407;
export const WASM_SIZE_BYTES = ENCODER_SIZE_BYTES + DECODER_SIZE_BYTES; // 78,071,426 B
export const WASM_SIZE_MB = 78.07;

export const VOCAB_SIZE = 32_128;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const D_FF = 2048;
export const NUM_HEADS = 8;
export const MAX_POSITIONS = 512;
export const PARAM_COUNT = "60M";

export const STAGE2_MODEL_ID = "Xenova/paraphrase-multilingual-MiniLM-L12-v2";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_BYTES = 118_308_126;
export const STAGE2_SIZE_MB = 118.31;
export const STAGE2_DIM = 384;
export const COMBINED_SIZE_MB = 196.38;

export const DEFAULT_NUM_BEAMS = 1;
export const DEFAULT_MAX_NEW_TOKENS = 128;

export const T5_TASKS = [
  {
    id: "en-fr",
    label: "EN → FR",
    name: "Translate English → French",
    langName: "French",
    prefix: "translate English to French: ",
    bcp47: "fr",
    category: "WMT Translation",
    badge: "WMT14",
    defaultText:
      "Local browser models translate sensitive documents on-device with zero server round-trips.",
  },
  {
    id: "en-de",
    label: "EN → DE",
    name: "Translate English → German",
    langName: "German",
    prefix: "translate English to German: ",
    bcp47: "de",
    category: "WMT Translation",
    badge: "WMT14",
    defaultText:
      "The 60-million-parameter T5 encoder-decoder switches tasks purely through natural-language text prefixes.",
  },
  {
    id: "en-ro",
    label: "EN → RO",
    name: "Translate English → Romanian",
    langName: "Romanian",
    prefix: "translate English to Romanian: ",
    bcp47: "ro",
    category: "WMT Translation",
    badge: "WMT16",
    defaultText:
      "Every prediction stays private inside WebAssembly memory on the visitor's own computer.",
  },
  {
    id: "summarize",
    label: "Summarize",
    name: "Summarize (CNN/DailyMail)",
    langName: "English",
    prefix: "summarize: ",
    bcp47: "en",
    category: "Summarization",
    badge: "CNN/DM",
    defaultText:
      "Google researchers introduced the Text-to-Text Transfer Transformer (T5) in 2020 to unify every NLP task under a single encoder-decoder framework. Instead of attaching separate classification or regression heads for translation, summarization, and GLUE benchmarks, T5 prepends a short task prefix directly to the input string. The 60M-parameter T5-Small variant uses six encoder layers, six decoder layers, and a 32,128-token SentencePiece vocabulary, allowing quantized ONNX weights of 78.07 MB to execute entirely inside a browser Web Worker.",
  },
  {
    id: "cola",
    label: "Grammar (CoLA)",
    name: "CoLA Grammatical Acceptability",
    langName: "English",
    prefix: "cola sentence: ",
    bcp47: "en",
    category: "GLUE",
    badge: "CoLA",
    defaultText: "The engineers quantized the neural network so it runs smoothly in WebAssembly.",
  },
  {
    id: "mnli",
    label: "Entailment (MNLI)",
    name: "MNLI Natural Language Inference",
    langName: "English",
    prefix: "mnli ",
    bcp47: "en",
    category: "GLUE",
    badge: "MNLI",
    defaultText: "The quantized T5 model runs locally in the browser without uploading text.",
    defaultHypothesis: "User documents stay on the local device during inference.",
  },
];

export const TRANSLATION_TARGETS = [
  {
    code: "fr",
    taskId: "en-fr",
    name: "French",
    nativeName: "Français",
    bcp47: "fr",
    prefix: "translate English to French: ",
  },
  {
    code: "de",
    taskId: "en-de",
    name: "German",
    nativeName: "Deutsch",
    bcp47: "de",
    prefix: "translate English to German: ",
  },
  {
    code: "ro",
    taskId: "en-ro",
    name: "Romanian",
    nativeName: "Română",
    bcp47: "ro",
    prefix: "translate English to Romanian: ",
  },
];

export const ALL_TRANSLATION_CODES = TRANSLATION_TARGETS.map((t) => t.code);

export const OVERVIEW_PRESETS = [
  {
    id: "privacy-note",
    label: "Privacy Translation",
    taskId: "en-fr",
    text:
      "Local browser models translate sensitive documents on-device with zero server round-trips.",
  },
  {
    id: "architecture-de",
    label: "T5 Architecture (DE)",
    taskId: "en-de",
    text: "The 60-million-parameter encoder-decoder switches tasks purely through text prefixes.",
  },
  {
    id: "romanian-civic",
    label: "Civic Notice (RO)",
    taskId: "en-ro",
    text: "Public libraries now offer offline digital literacy workshops every Tuesday afternoon.",
  },
  {
    id: "t5-paper-summary",
    label: "Paper Abstract Summary",
    taskId: "summarize",
    text:
      "Google researchers introduced the Text-to-Text Transfer Transformer (T5) in 2020 to unify every NLP task under a single encoder-decoder framework. Instead of attaching separate classification or regression heads for translation, summarization, and GLUE benchmarks, T5 prepends a short task prefix directly to the input string. The 60M-parameter T5-Small variant uses six encoder layers, six decoder layers, and a 32,128-token SentencePiece vocabulary, allowing quantized ONNX weights of 78.07 MB to execute entirely inside a browser Web Worker.",
  },
  {
    id: "cola-ungrammatical",
    label: "CoLA Ungrammatical Probe",
    taskId: "cola",
    text: "The books is sitting on the engineer desk yesterday.",
  },
  {
    id: "mnli-contradiction",
    label: "MNLI Entailment Pair",
    taskId: "mnli",
    text: "The quantized T5 model runs locally in the browser without uploading text.",
    hypothesis: "Every sentence is sent to a remote cloud API before translation.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "tech-brief",
    label: "Technical Release",
    targetCode: "fr",
    text:
      "WebAssembly workers keep the user interface responsive while running local neural networks.",
    note:
      "Exact C4 prefix ('translate English to French: ') triggers WMT translation; casual phrasing or missing prefix often echoes or degrades.",
  },
  {
    id: "weather-travel",
    label: "Travel Advisory",
    targetCode: "de",
    text:
      "High-speed trains between Berlin and Munich will depart fifteen minutes earlier tomorrow morning.",
    note:
      "Base T5-Small was pre-trained on C4 spans plus supervised WMT prefixes — not conversational instructions.",
  },
  {
    id: "museum-guide",
    label: "Museum Guide",
    targetCode: "ro",
    text: "Visitors may photograph all medieval manuscripts in the east wing without flash.",
    note:
      "Observe how beam search (num_beams = 1 vs 2 vs 4) changes phrasing and agreement on Romanian output.",
  },
  {
    id: "short-idiom",
    label: "Compact Clause",
    targetCode: "fr",
    text: "Time flies when you build software that runs directly in the browser.",
    note: "Compare beam 1 greedy decoding against beam 4 search on an idiomatic English sentence.",
  },
];

export const PRACTICAL_TASKS = [
  { id: "en-fr", label: "EN → FR (French)", prefix: "translate English to French: ", bcp47: "fr" },
  { id: "en-de", label: "EN → DE (German)", prefix: "translate English to German: ", bcp47: "de" },
  {
    id: "en-ro",
    label: "EN → RO (Romanian)",
    prefix: "translate English to Romanian: ",
    bcp47: "ro",
  },
  { id: "summarize", label: "Summarize (EN)", prefix: "summarize: ", bcp47: "en" },
];

export const PRACTICAL_TXT_PRESET = [
  "Local-first software keeps customer records inside browser storage.",
  "Quantizing encoder and decoder weights reduces download size to 78.07 MB.",
  "Always verify translations of legal or medical notices with a human reviewer.",
  "Beam search explores multiple candidate sequences before emitting the final text.",
].join("\n");

export const PRACTICAL_CSV_PRESET = [
  "id,surface,english_copy",
  'UI-101,cta_button,"Save draft locally"',
  'UI-102,banner,"Offline mode active: changes stay on this device"',
  'UI-103,tooltip,"Export subtitles with original timecodes"',
  'UI-104,dialog,"Clear cached model weights from browser storage"',
].join("\n");

export const PRACTICAL_SRT_PRESET = [
  "1",
  "00:00:01,000 --> 00:00:04,200",
  "Welcome to our local browser AI workshop.",
  "",
  "2",
  "00:00:04,600 --> 00:00:08,100",
  "Every word in this video is processed on your own device.",
  "",
  "3",
  "00:00:08,500 --> 00:00:12,400",
  "No audio or text ever leaves the browser tab.",
  "",
  "4",
  "00:00:12,900 --> 00:00:16,800",
  "Notice how the exact timecodes stay untouched after export.",
].join("\n");

export const PRACTICAL_JSON_PRESET = JSON.stringify(
  {
    nav: {
      home: "Home",
      docs: "Documentation",
    },
    actions: {
      saveLocal: "Save draft on this device",
      clearCache: "Clear cached model",
      exportFile: "Download subtitle track",
    },
    status: {
      offlineReady: "Ready for offline translation without internet access.",
    },
  },
  null,
  2,
);

export const WILD_BENCHMARK_SUITE = [
  {
    id: "wmt-de",
    taskId: "en-de",
    title: "WMT EN → DE",
    expectedBehavior: "Accurate German translation via 'translate English to German: '",
    input:
      "New solar panels on the library roof generate enough electricity for all reading rooms.",
  },
  {
    id: "wmt-fr",
    taskId: "en-fr",
    title: "WMT EN → FR",
    expectedBehavior: "Accurate French translation via 'translate English to French: '",
    input: "The coastal train arrives at platform four every thirty minutes during summer.",
  },
  {
    id: "wmt-ro",
    taskId: "en-ro",
    title: "WMT EN → RO",
    expectedBehavior: "Accurate Romanian translation via 'translate English to Romanian: '",
    input: "Clean mountain air and quiet trails attract hikers throughout autumn.",
  },
  {
    id: "cnndm-sum",
    taskId: "summarize",
    title: "CNN/DM Summarize",
    expectedBehavior: "Condenses multi-sentence report into 1–2 concise sentences",
    input:
      "City transit engineers completed a six-month upgrade of the northern tram line on Friday. Crews replaced twelve kilometers of steel track, installed digital arrival displays at eighteen stops, and added low-floor boarding ramps for wheelchair access. Service resumes at full frequency on Monday morning with zero fare increases.",
  },
  {
    id: "glue-cola",
    taskId: "cola",
    title: "GLUE CoLA Acceptability",
    expectedBehavior: "Emits 'acceptable' or 'unacceptable' grammaticality judgment",
    input: "The scientist carefully calibrated the sensor before recording the final reading.",
  },
  {
    id: "glue-mnli",
    taskId: "mnli",
    title: "GLUE MNLI Entailment",
    expectedBehavior: "Emits 'entailment', 'neutral', or 'contradiction'",
    input: "A child in a yellow raincoat is jumping over a puddle on the sidewalk.",
    hypothesis: "Someone is outdoors wearing waterproof clothing.",
  },
];

export const WILD_TYPO_PROBES = [
  {
    id: "canonical-control",
    label: "Canonical Prefix (Control)",
    category: "Baseline",
    prefix: "translate English to French: ",
    text: "The lighthouse guides ships safely through the dense evening fog.",
    note: "Exact C4/WMT prefix with capital 'English' and 'French' plus trailing colon and space.",
  },
  {
    id: "lowercase-lang",
    label: "Lowercase Language Names",
    category: "Case Drift",
    prefix: "translate english to french: ",
    text: "The lighthouse guides ships safely through the dense evening fog.",
    note:
      "Lowercasing 'english' and 'french' alters SentencePiece tokenization at the start of the prompt.",
  },
  {
    id: "missing-colon",
    label: "Missing Colon Separator",
    category: "Syntax Drift",
    prefix: "translate English to French ",
    text: "The lighthouse guides ships safely through the dense evening fog.",
    note: "Omitting the ':' delimiter blurs the boundary between task instruction and source text.",
  },
  {
    id: "flan-instruction",
    label: "Flan-Style Conversational Prompt",
    category: "Instruction Mismatch",
    prefix: "Could you please translate the following sentence into French? ",
    text: "The lighthouse guides ships safely through the dense evening fog.",
    note:
      "Instruction-tuned Flan-T5 handles conversational prompts; base T5-Small often echoes or truncates.",
  },
  {
    id: "wrong-target-prefix",
    label: "Swapped Prefix ('summarize:' on short line)",
    category: "Task Confusion",
    prefix: "summarize: ",
    text: "The lighthouse guides ships safely through the dense evening fog.",
    note:
      "Forcing 'summarize:' on a single short clause shows extractive compression artifacts vs translation.",
  },
  {
    id: "long-context-stress",
    label: "512-Token Context Pressure",
    category: "Length Stress",
    prefix: "summarize: ",
    text:
      "Engineers tested browser-based neural translation across desktop and mobile hardware over twelve weeks. " +
      "Each test measured cold download times, IndexedDB and Cache Storage persistence, Web Worker message latency, and beam search memory pressure. " +
      "When documents exceed the 512-token relative position limit of T5-Small, trailing clauses are truncated before encoding while the decoder still attends over the first 512 subword pieces. " +
      "Keeping chunks concise around 180 to 300 words avoids silent tail truncation and preserves key facts in the generated summary. " +
      "Teams deploying client-side summarization should monitor input token counts directly from the SentencePiece tokenizer.",
    note:
      "Demonstrates how T5-Small (n_positions = 512) tokenizes longer prose and compresses it into a concise summary.",
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "browser-ai-brief",
    label: "On-Device Web AI Brief",
    note:
      "Summarizes a technical brief into English first, translates the summary into FR/DE/RO, then audits cross-lingual semantic fidelity.",
    text:
      "Modern browsers can now execute quantized neural networks directly on user devices using WebAssembly and WebGPU. " +
      "By running inference inside dedicated Web Workers, web applications keep user interactions responsive while avoiding cloud server round-trips. " +
      "Models under one hundred megabytes load quickly over standard broadband and remain cached offline in browser Cache Storage. " +
      "This local-first architecture protects private documents, eliminates per-token server costs, and works reliably on airplanes or restricted networks.",
  },
  {
    id: "energy-grid-report",
    label: "Grid Storage Report",
    note:
      "Technical infrastructure report testing factual retention across 2-step compression + translation.",
    text:
      "Regional utility operators connected three hundred megawatts of grid-scale battery storage to the coastal transmission network this quarter. " +
      "During evening peak demand, the automated dispatch system released stored solar power in under two seconds to stabilize frequency. " +
      "Grid engineers reported a twenty-two percent drop in gas peaker usage compared with the previous autumn. " +
      "Two additional substations will receive modular lithium-iron-phosphate containers before winter storms arrive.",
  },
  {
    id: "civic-transit-update",
    label: "Civic Rail Advisory",
    note:
      "Public transit announcement testing dates, numbers, and multilingual semantic preservation.",
    text:
      "Regional rail maintenance between the central terminal and harbor station begins on Saturday at six in the morning. " +
      "Express shuttle buses will depart every ten minutes from the north plaza at no extra charge for valid ticket holders. " +
      "Crews are replacing overhead signaling cables and upgrading platform accessibility ramps along four suburban stops. " +
      "Regular electric train service is scheduled to resume on Monday before the morning commute.",
  },
  {
    id: "open-science-archive",
    label: "Open Science Archive",
    note:
      "Scientific publishing workflow testing multi-sentence compression before Romance/Germanic translation.",
    text:
      "Marine biologists published an open dataset containing forty thousand underwater acoustic recordings from temperate reefs. " +
      "Volunteers helped verify species tags for snapping shrimp, damselfish, and passing cetaceans across twelve coastal sanctuaries. " +
      "Researchers found that reefs recovering from thermal stress regained acoustic diversity within three years when fishing pressure stayed low. " +
      "The complete archive is available under an open license for conservation monitoring teams worldwide.",
  },
];

export const ARCHITECTURE_STAGES = [
  {
    step: "1 · Unified Text-to-Text Prefix",
    detail:
      "Every task is cast as text-in → text-out: 'translate English to French: ', 'summarize: ', 'cola sentence: ', or 'mnli hypothesis: ... premise: ...'.",
  },
  {
    step: "2 · 32,128-Piece SentencePiece",
    detail:
      "Unigram subword tokenizer with ▁ word-boundary markers, pad/decoder_start ID 0, eos ID 1, and 100 sentinel tokens (<extra_id_0..99>).",
  },
  {
    step: "3 · 6+6 Relative-Attention T5",
    detail:
      "6 encoder + 6 decoder blocks (d_model=512, d_ff=2048, 8 heads, 60M params) using 32 relative position buckets instead of absolute embeddings.",
  },
  {
    step: "4 · Merged KV-Cached ONNX (78.07 MB)",
    detail:
      "encoder_model_quantized.onnx (35.64 MB) + decoder_model_merged_quantized.onnx (42.43 MB) run off-main-thread via WASM q8.",
  },
];

export function getTaskMeta(taskId) {
  return T5_TASKS.find((t) => t.id === taskId) || T5_TASKS[0];
}

export function getTranslationTarget(code) {
  const norm = String(code || "").toLowerCase();
  return TRANSLATION_TARGETS.find((t) => t.code === norm) || TRANSLATION_TARGETS[0];
}

export function normalizeTranslationCodes(codes) {
  const allowed = new Set(ALL_TRANSLATION_CODES);
  const out = [];
  for (const raw of Array.isArray(codes) ? codes : []) {
    const c = String(raw || "").trim().toLowerCase();
    if (allowed.has(c) && !out.includes(c)) out.push(c);
  }
  return out;
}

export function clampNumBeams(value) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return DEFAULT_NUM_BEAMS;
  return Math.max(1, Math.min(4, n));
}

export function clampMaxNewTokens(value) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return DEFAULT_MAX_NEW_TOKENS;
  return Math.max(16, Math.min(256, n));
}

export function calcTokensPerSec(outTokens, ms) {
  if (!Number.isFinite(outTokens) || !Number.isFinite(ms) || ms <= 0 || outTokens <= 0) return 0;
  return Math.round((outTokens / (ms / 1000)) * 10) / 10;
}

export function formatDurationMs(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n < 0) return "–";
  if (n < 1000) return `${Math.round(n)} ms`;
  return `${(n / 1000).toFixed(2)} s`;
}

/**
 * Build the exact encoder prompt expected by Google T5-Small.
 * Handles canonical prefixes, MNLI premise/hypothesis ordering, and raw/custom prefixes.
 */
export function buildT5Input(taskId, text, { hypothesis = "", customPrefix = null } = {}) {
  const cleanText = String(text ?? "").trim();
  if (!cleanText) return { prompt: "", prefixText: "" };

  if (customPrefix !== null && customPrefix !== undefined) {
    const p = String(customPrefix);
    return { prompt: p ? `${p}${cleanText}` : cleanText, prefixText: p };
  }

  const meta = getTaskMeta(taskId);
  if (meta.id === "mnli") {
    const hyp = String(hypothesis ?? "").trim();
    if (hyp) {
      return {
        prompt: `mnli hypothesis: ${hyp} premise: ${cleanText}`,
        prefixText: "mnli hypothesis: ",
      };
    }
    if (/^mnli\b/i.test(cleanText)) {
      return { prompt: cleanText, prefixText: "mnli " };
    }
    return {
      prompt: `mnli hypothesis: ${cleanText} premise: ${cleanText}`,
      prefixText: "mnli hypothesis: ",
    };
  }

  return {
    prompt: `${meta.prefix}${cleanText}`,
    prefixText: meta.prefix,
  };
}

/**
 * Classify T5 SentencePiece subword tokens into prefix, word-start (▁), continuation subword, or special.
 */
export function formatT5SubwordPieces(rawTokens, ids = [], prefixTokenCount = 0) {
  const tokens = Array.isArray(rawTokens) ? rawTokens : [];
  const prefixBoundary = Math.max(
    0,
    Math.min(tokens.length, Math.floor(Number(prefixTokenCount) || 0)),
  );
  const pieces = [];
  let contentPieces = 0;
  let prefixPieces = 0;
  let wordCount = 0;
  let subwordCount = 0;

  for (let i = 0; i < tokens.length; i++) {
    const raw = String(tokens[i] ?? "");
    const id = Number.isFinite(ids[i]) ? Number(ids[i]) : null;
    const isSpecial = raw === "</s>" ||
      raw === "<pad>" ||
      raw === "<unk>" ||
      /^<extra_id_\d+>$/.test(raw);

    let kind = "subword";
    if (isSpecial) {
      kind = "special";
    } else if (i < prefixBoundary) {
      kind = "prefix";
      prefixPieces += 1;
    } else if (raw.startsWith("▁")) {
      kind = "start";
      contentPieces += 1;
      wordCount += 1;
    } else {
      kind = "subword";
      contentPieces += 1;
      subwordCount += 1;
    }

    const display = raw.startsWith("▁") ? (raw.slice(1) || "▁") : raw;
    pieces.push({ index: i, raw, display, kind, id });
  }

  const effectiveWords = Math.max(wordCount, contentPieces > 0 ? 1 : 0);
  const fertility = effectiveWords > 0
    ? Math.round((contentPieces / effectiveWords) * 100) / 100
    : 0;

  return {
    pieces,
    prefixPieces,
    contentPieces,
    wordCount: effectiveWords,
    subwordCount,
    fertility,
    totalTokens: pieces.length,
  };
}

/**
 * Deterministic word-level LCS diff between a baseline output (e.g. Beam 1) and a candidate (e.g. Beam 4).
 */
export function computeWordDiff(baseText, compareText) {
  const tokenizeWords = (s) =>
    String(s ?? "")
      .trim()
      .split(/\s+/)
      .filter(Boolean);

  const a = tokenizeWords(baseText);
  const b = tokenizeWords(compareText);
  const m = a.length;
  const n = b.length;

  if (m === 0 && n === 0) {
    return { tokens: [], identical: true, changedCount: 0, similarity: 1 };
  }

  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (a[i] === b[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
      else dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }

  const tokens = [];
  let i = 0;
  let j = 0;
  let sameCount = 0;
  let changedCount = 0;

  while (i < m && j < n) {
    if (a[i] === b[j]) {
      tokens.push({ text: a[i], kind: "same" });
      sameCount += 1;
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      tokens.push({ text: a[i], kind: "removed" });
      changedCount += 1;
      i += 1;
    } else {
      tokens.push({ text: b[j], kind: "added" });
      changedCount += 1;
      j += 1;
    }
  }
  while (i < m) {
    tokens.push({ text: a[i], kind: "removed" });
    changedCount += 1;
    i += 1;
  }
  while (j < n) {
    tokens.push({ text: b[j], kind: "added" });
    changedCount += 1;
    j += 1;
  }

  const unionCount = sameCount + changedCount;
  const similarity = unionCount > 0 ? Math.round((sameCount / unionCount) * 1000) / 1000 : 1;
  return {
    tokens,
    identical: changedCount === 0,
    changedCount,
    similarity,
  };
}

// ── Batch File Parsers & Lossless Exporters (TXT / JSON / SRT / RFC 4180 CSV) ──

export function parsePlainLines(raw) {
  const clean = String(raw ?? "").replace(/^\uFEFF/, "");
  return clean
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((text, idx) => ({ key: `Line ${idx + 1}`, index: String(idx + 1), text }));
}

export function parseI18nJson(raw) {
  const clean = String(raw ?? "").replace(/^\uFEFF/, "").trim();
  if (!clean) return [];
  const parsed = JSON.parse(clean);
  if (Array.isArray(parsed)) {
    return parsed
      .map((item, idx) => {
        if (typeof item === "string") return { key: `Item ${idx + 1}`, text: item.trim() };
        if (item && typeof item === "object") {
          const text = String(item.text ?? item.source ?? item.value ?? "").trim();
          const key = String(item.key ?? item.id ?? `Item ${idx + 1}`);
          return text ? { key, text } : null;
        }
        return null;
      })
      .filter(Boolean);
  }
  if (!parsed || typeof parsed !== "object") {
    throw new Error("JSON input must be an object or array of strings.");
  }

  const out = [];
  const walk = (node, prefix) => {
    for (const [k, v] of Object.entries(node)) {
      const pathKey = prefix ? `${prefix}.${k}` : k;
      if (typeof v === "string") {
        if (v.trim()) out.push({ key: pathKey, text: v.trim() });
      } else if (v && typeof v === "object" && !Array.isArray(v)) {
        walk(v, pathKey);
      }
    }
  };
  walk(parsed, "");
  return out;
}

export function parseSrt(raw) {
  const text = String(raw ?? "").replace(/^\uFEFF/, "").replace(/\r\n/g, "\n").replace(/\r/g, "\n")
    .trim();
  if (!text) return [];
  const blocks = text.split(/\n{2,}/);
  const cues = [];
  for (const block of blocks) {
    const lines = block.split("\n").map((l) => l.trimEnd());
    if (lines.length < 2) continue;
    let timeIdx = 0;
    let indexLabel = String(cues.length + 1);
    if (/^\d+$/.test(lines[0].trim()) && lines[1] && lines[1].includes("-->")) {
      indexLabel = lines[0].trim();
      timeIdx = 1;
    } else if (!lines[0].includes("-->")) {
      continue;
    }
    const timecode = lines[timeIdx].trim();
    if (!/\d{2}:\d{2}:\d{2}[,.]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[,.]\d{3}/.test(timecode)) {
      continue;
    }
    const cueText = lines.slice(timeIdx + 1).join(" ").trim();
    if (!cueText) continue;
    cues.push({ index: indexLabel, timecode, text: cueText });
  }
  return cues;
}

export function formatSrt(cues) {
  const list = Array.isArray(cues) ? cues : [];
  if (!list.length) return "";
  return (
    list
      .map((cue, idx) => {
        const num = String(cue.index ?? idx + 1).trim() || String(idx + 1);
        const timecode = String(cue.timecode ?? "").trim();
        const body = String(cue.translatedText ?? cue.output ?? cue.text ?? "")
          .replace(/\r\n?/g, "\n")
          .split("\n")
          .map((line) => line.trim())
          .filter(Boolean)
          .join("\n")
          .replace(/-{2,}>/g, "->");
        return `${num}\n${timecode}\n${body}`;
      })
      .join("\n\n") + "\n"
  );
}

export function parseCsvRows(raw) {
  const input = String(raw ?? "").replace(/^\uFEFF/, "");
  if (!input.trim()) return [];
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (inQuotes) {
      if (ch === '"') {
        if (input[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\r") {
      if (input[i + 1] === "\n") i += 1;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  row.push(field);
  if (row.length > 1 || row[0] !== "") rows.push(row);
  return rows;
}

export function normalizeCsvRow(row, expectedLen) {
  const len = Math.max(0, Math.floor(Number(expectedLen) || 0));
  const out = new Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = String(row?.[i] ?? "");
  }
  return out;
}

const CSV_FORMULA_PREFIX_RE = /^[\t\r\n ]*[=+\-@\t\r]/;

export function csvCell(value) {
  let s = String(value ?? "");
  if (CSV_FORMULA_PREFIX_RE.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatCsvMatrix(matrix) {
  const rows = Array.isArray(matrix) ? matrix : [];
  if (!rows.length) return "";
  return rows.map((row) => row.map((cell) => csvCell(cell)).join(",")).join("\r\n") + "\r\n";
}

export function formatExportCsv(rows, headers) {
  const cols = Array.isArray(headers) ? headers : [];
  if (!cols.length) return "";
  const list = Array.isArray(rows) ? rows : [];
  const matrix = [cols, ...list.map((row) => cols.map((h) => row?.[h] ?? ""))];
  return formatCsvMatrix(matrix);
}

export function formatExportJson(obj) {
  return JSON.stringify(obj, null, 2) + "\n";
}

// ── Cross-Lingual Vector Cosine Math (Stage 2 Fidelity Audit) ─────────────────

export function l2Normalize(vec) {
  const arr = Array.from(vec || [], Number);
  let sumSq = 0;
  for (const v of arr) {
    if (Number.isFinite(v)) sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (!norm) return arr.map(() => 0);
  return arr.map((v) => (Number.isFinite(v) ? v / norm : 0));
}

export function cosineSimilarity(a, b) {
  const va = Array.isArray(a) ? a : Array.from(a || [], Number);
  const vb = Array.isArray(b) ? b : Array.from(b || [], Number);
  const len = Math.min(va.length, vb.length);
  if (!len) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < len; i++) {
    const x = Number.isFinite(va[i]) ? va[i] : 0;
    const y = Number.isFinite(vb[i]) ? vb[i] : 0;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? Math.round((dot / denom) * 1_000_000) / 1_000_000 : 0;
}

export function classifyFidelityScore(cos) {
  const n = Number(cos);
  if (!Number.isFinite(n)) return { tier: "bad", label: "Invalid" };
  if (n >= 0.8) return { tier: "good", label: "High fidelity" };
  if (n >= 0.65) return { tier: "warn", label: "Moderate drift" };
  return { tier: "bad", label: "Semantic shift" };
}
