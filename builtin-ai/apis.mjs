// Chrome Built-in AI API registry, honest capability probing, session lifecycle, and streaming helpers.
// Pure ES module (browser-free) so both builtin-ai/builtin-ai.js and test/builtin-ai.test.mjs share it.

export const AVAILABILITY_STATES = Object.freeze([
  "available",
  "downloadable",
  "downloading",
  "unavailable",
]);

export const LANGUAGE_OPTIONS = Object.freeze([
  { code: "en", label: "English (en)" },
  { code: "es", label: "Spanish (es)" },
  { code: "fr", label: "French (fr)" },
  { code: "de", label: "German (de)" },
  { code: "ja", label: "Japanese (ja)" },
  { code: "zh", label: "Chinese (zh)" },
  { code: "pt", label: "Portuguese (pt)" },
  { code: "it", label: "Italian (it)" },
  { code: "ko", label: "Korean (ko)" },
  { code: "hi", label: "Hindi (hi)" },
  { code: "ar", label: "Arabic (ar)" },
  { code: "nl", label: "Dutch (nl)" },
]);

export const CHROME_GENERAL_REQUIREMENTS = Object.freeze([
  "Desktop Google Chrome (Chrome 138+ for stable APIs; newer Chrome/Canary for origin-trial or flag-gated APIs).",
  "Supported OS: Windows 10/11, macOS 13+ (Ventura+), Linux, or Chromebook Plus.",
  "At least 22 GB free disk space on the Chrome profile volume for Gemini Nano model storage.",
  "GPU with >4 GB VRAM (or 16+ GB system RAM with 4+ CPU cores for CPU-eligible builds) and an unmetered connection for first download.",
  "Inspect component status in chrome://on-device-internals and chrome://components (Optimization Guide On Device Model).",
]);

export const BUILTIN_AI_APIS = Object.freeze([
  Object.freeze({
    id: "prompt",
    name: "Prompt API",
    shortName: "Prompt",
    globalName: "LanguageModel",
    legacyKey: "languageModel",
    modelClass: "Gemini Nano (general-purpose on-device LLM)",
    summary:
      "Free-form prompting and multi-turn conversation directly against the browser's built-in language model.",
    streamingMethod: "promptStreaming",
    singleMethod: "prompt",
    chromeFlag: "chrome://flags/#prompt-api-for-gemini-nano",
    secondaryFlags: Object.freeze([
      "chrome://flags/#optimization-guide-on-device-model",
    ]),
    chromeStatus: "Origin trial / Chrome Extensions & flag-enabled desktop Chrome",
    docsUrl: "https://developer.chrome.com/docs/ai/prompt-api",
    defaultProbeOptions: Object.freeze({
      expectedInputs: Object.freeze([
        Object.freeze({ type: "text", languages: Object.freeze(["en"]) }),
      ]),
      expectedOutputs: Object.freeze([
        Object.freeze({ type: "text", languages: Object.freeze(["en"]) }),
      ]),
    }),
    sampleInputs: Object.freeze([
      {
        label: "Explain WebGPU vs WASM",
        text:
          "Explain the difference between WebGPU and WebAssembly for running AI models in a browser in three short bullet points.",
        systemPrompt: "You are a concise, technically accurate web platform engineer.",
      },
      {
        label: "Extract JSON checklist",
        text:
          "Turn this note into a 3-item checklist: 'Ship offline cache test, verify 390px mobile layout, and measure first-token latency.'",
        systemPrompt: "Respond with plain, crisp action items.",
      },
    ]),
    fallbacks: Object.freeze([
      Object.freeze({
        slug: "qwen3-0-6b-wasm",
        name: "Qwen3-0.6B (reasoning LLM on WASM)",
        task: "text-generation",
        backend: "wasm",
        sizeMB: 618,
        why: "Runs on any browser CPU via WebAssembly — no WebGPU or Chrome flags required.",
      }),
      Object.freeze({
        slug: "gemma-3-webllm",
        name: "Gemma 3 1B (WebLLM chat)",
        task: "text-generation",
        backend: "webgpu",
        sizeMB: 900,
        why: "GPU-accelerated 1B chat model via WebLLM for browsers with WebGPU.",
      }),
      Object.freeze({
        slug: "smollm2-chat",
        name: "SmolLM2 360M (chat LLM)",
        task: "text-generation",
        backend: "webgpu",
        sizeMB: 360,
        why: "Smaller 360M chat model for faster first download on WebGPU devices.",
      }),
    ]),
    snippet: `const availability = await LanguageModel.availability({
  expectedInputs: [{ type: "text", languages: ["en"] }],
  expectedOutputs: [{ type: "text", languages: ["en"] }],
});
if (availability === "unavailable") throw new Error("Prompt API unavailable");

const session = await LanguageModel.create({
  initialPrompts: [{ role: "system", content: "You are concise and accurate." }],
  monitor(m) {
    m.addEventListener("downloadprogress", (e) => {
      console.log(\`Download: \${Math.round(e.loaded * 100)}%\`);
    });
  },
});

const stream = session.promptStreaming("Explain on-device Web AI in two sentences.");
for await (const chunk of stream) {
  outputEl.append(chunk);
}
session.destroy();`,
  }),
  Object.freeze({
    id: "summarizer",
    name: "Summarizer API",
    shortName: "Summarizer",
    globalName: "Summarizer",
    legacyKey: "summarizer",
    modelClass: "Gemini Nano (task-tuned summarization)",
    summary:
      "Condense long articles, notes, or transcripts into key points, TL;DRs, teasers, or headlines on-device.",
    streamingMethod: "summarizeStreaming",
    singleMethod: "summarize",
    chromeFlag: "chrome://flags/#summarization-api-for-gemini-nano",
    secondaryFlags: Object.freeze([
      "chrome://flags/#optimization-guide-on-device-model",
    ]),
    chromeStatus: "Stable in Chrome 138+ desktop (hardware & disk requirements apply)",
    docsUrl: "https://developer.chrome.com/docs/ai/summarizer-api",
    defaultProbeOptions: Object.freeze({
      type: "key-points",
      format: "markdown",
      length: "short",
    }),
    sampleInputs: Object.freeze([
      {
        label: "Browser AI release note",
        text:
          "Running machine learning models locally inside the web browser shifts inference from remote API servers to the visitor's own CPU or GPU. That eliminates per-token cloud bills, keeps sensitive text and media on the device, and allows apps to keep working offline once weights are cached. The trade-off is delivery: shipping ONNX or WebLLM weights can cost tens to hundreds of megabytes per origin, whereas browser-managed built-in models are shared across sites by Chrome when device hardware qualifies.",
        sharedContext: "Technical blog post for web developers.",
      },
      {
        label: "Meeting notes",
        text:
          "Engineering sync summary: We confirmed that Cache Storage eviction happened when the service worker duplicated Hugging Face blobs already stored in transformers-cache. Moving model fetches to read-through caches.match() cut origin storage usage in half. Next week we will audit mobile tap targets at 360px width and verify streaming abort handlers.",
        sharedContext: "Weekly engineering status update.",
      },
    ]),
    fallbacks: Object.freeze([
      Object.freeze({
        slug: "distilbart-summarization",
        name: "DistilBART CNN (summarization)",
        task: "summarization",
        backend: "wasm",
        sizeMB: 250,
        why: "Dedicated cross-browser abstractive summarizer running in WASM.",
      }),
      Object.freeze({
        slug: "longt5-summarization",
        name: "LongT5 TGlobal base (summarization)",
        task: "summarization",
        backend: "wasm",
        sizeMB: 335,
        why: "Handles longer documents locally via block-sparse attention.",
      }),
      Object.freeze({
        slug: "bart-large-cnn-summarization",
        name: "BART-large-CNN (summarization)",
        task: "summarization",
        backend: "wasm",
        sizeMB: 460,
        why: "Higher-capacity cross-browser news/article summarization model.",
      }),
    ]),
    snippet: `const availability = await Summarizer.availability();
if (availability === "unavailable") throw new Error("Summarizer unavailable");

const summarizer = await Summarizer.create({
  type: "key-points", // "key-points" | "tldr" | "teaser" | "headline"
  format: "markdown", // "markdown" | "plain-text"
  length: "short",    // "short" | "medium" | "long"
  monitor(m) {
    m.addEventListener("downloadprogress", (e) => {
      console.log(\`Download: \${Math.round(e.loaded * 100)}%\`);
    });
  },
});

const stream = summarizer.summarizeStreaming(articleText);
for await (const chunk of stream) {
  outputEl.append(chunk);
}
summarizer.destroy();`,
  }),
  Object.freeze({
    id: "translator",
    name: "Translator API",
    shortName: "Translator",
    globalName: "Translator",
    legacyKey: "translator",
    modelClass: "Browser-managed on-device neural translation pack",
    summary:
      "Translate text locally between BCP-47 language pairs using browser-managed language packs.",
    streamingMethod: "translateStreaming",
    singleMethod: "translate",
    chromeFlag: "chrome://flags/#translation-api",
    secondaryFlags: Object.freeze([]),
    chromeStatus: "Stable in Chrome 138+ desktop (language-pack download per pair)",
    docsUrl: "https://developer.chrome.com/docs/ai/translator-api",
    defaultProbeOptions: Object.freeze({
      sourceLanguage: "en",
      targetLanguage: "es",
    }),
    sampleInputs: Object.freeze([
      {
        label: "Privacy notice (EN → ES)",
        text:
          "Your notes stay on this device. Translation runs locally inside your browser without sending text to a server.",
        sourceLanguage: "en",
        targetLanguage: "es",
      },
      {
        label: "Travel greeting (FR → EN)",
        text: "Bonjour ! Pouvez-vous m'indiquer le chemin vers la gare la plus proche ?",
        sourceLanguage: "fr",
        targetLanguage: "en",
      },
    ]),
    fallbacks: Object.freeze([
      Object.freeze({
        slug: "nllb-200-translation",
        name: "NLLB-200 distilled 600M (translation)",
        task: "translation",
        backend: "wasm",
        sizeMB: 900,
        why: "200-language cross-browser neural translation running in WASM.",
      }),
      Object.freeze({
        slug: "m2m100-translation",
        name: "M2M100 418M (translation)",
        task: "translation",
        backend: "wasm",
        sizeMB: 470,
        why: "100-language direct translation without pivoting through English.",
      }),
      Object.freeze({
        slug: "marianmt-translation",
        name: "MarianMT (OPUS-MT translation)",
        task: "translation",
        backend: "wasm",
        sizeMB: 105,
        why: "Compact ~105 MB language-pair translator for fast cross-browser loads.",
      }),
    ]),
    snippet: `const pair = { sourceLanguage: "en", targetLanguage: "es" };
const availability = await Translator.availability(pair);
if (availability === "unavailable") throw new Error("Language pair unavailable");

const translator = await Translator.create({
  ...pair,
  monitor(m) {
    m.addEventListener("downloadprogress", (e) => {
      console.log(\`Language pack: \${Math.round(e.loaded * 100)}%\`);
    });
  },
});

const translated = await translator.translate("Hello from on-device browser AI!");
translator.destroy();`,
  }),
  Object.freeze({
    id: "language-detector",
    name: "Language Detector API",
    shortName: "Language Detector",
    globalName: "LanguageDetector",
    legacyKey: "languageDetector",
    modelClass: "Browser-managed on-device language identification model",
    summary:
      "Identify the natural language of user text and return ranked BCP-47 language tags with confidence scores.",
    streamingMethod: null,
    singleMethod: "detect",
    chromeFlag: "chrome://flags/#language-detection-api",
    secondaryFlags: Object.freeze([]),
    chromeStatus: "Stable in Chrome 138+ desktop",
    docsUrl: "https://developer.chrome.com/docs/ai/language-detection",
    defaultProbeOptions: Object.freeze({}),
    sampleInputs: Object.freeze([
      {
        label: "Japanese sentence",
        text:
          "ブラウザの中でローカルに動作するAIモデルは、プライバシーを守りながら高速に応答できます。",
      },
      {
        label: "German sentence",
        text:
          "Dieses Modell läuft vollständig lokal im Browser, ohne Daten an einen Server zu senden.",
      },
      {
        label: "Spanish sentence",
        text: "La detección de idioma funciona directamente en tu dispositivo con latencia mínima.",
      },
    ]),
    fallbacks: Object.freeze([
      Object.freeze({
        slug: "mbert-language-detection",
        name: "mBERT language detection (201 languages)",
        task: "text-classification",
        backend: "wasm",
        sizeMB: 28,
        why: "Lightweight 28 MB cross-browser detector covering 201 languages in WASM.",
      }),
      Object.freeze({
        slug: "language-identification",
        name: "XLM-RoBERTa language identification",
        task: "text-classification",
        backend: "wasm",
        sizeMB: 270,
        why: "Cross-browser XLM-RoBERTa classifier with full probability distribution.",
      }),
    ]),
    snippet: `const availability = await LanguageDetector.availability();
if (availability === "unavailable") throw new Error("LanguageDetector unavailable");

const detector = await LanguageDetector.create({
  monitor(m) {
    m.addEventListener("downloadprogress", (e) => {
      console.log(\`Download: \${Math.round(e.loaded * 100)}%\`);
    });
  },
});

const results = await detector.detect("Bonjour tout le monde !");
// [{ detectedLanguage: "fr", confidence: 0.99 }, ...]
detector.destroy();`,
  }),
  Object.freeze({
    id: "writer",
    name: "Writer API",
    shortName: "Writer",
    globalName: "Writer",
    legacyKey: "writer",
    modelClass: "Gemini Nano (task-tuned drafting)",
    summary:
      "Draft new copy — emails, release notes, outlines, or replies — with structured tone, format, and length controls.",
    streamingMethod: "writeStreaming",
    singleMethod: "write",
    chromeFlag: "chrome://flags/#writer-api-for-gemini-nano",
    secondaryFlags: Object.freeze([
      "chrome://flags/#optimization-guide-on-device-model",
    ]),
    chromeStatus: "Origin trial / flag-enabled desktop Chrome",
    docsUrl: "https://developer.chrome.com/docs/ai/writer-api",
    defaultProbeOptions: Object.freeze({
      tone: "neutral",
      format: "plain-text",
      length: "short",
    }),
    sampleInputs: Object.freeze([
      {
        label: "Bug-fix release note",
        text:
          "Write a short changelog entry announcing that offline model caching now verifies file integrity before starting.",
        sharedContext: "Developer-facing changelog for an open-source web app.",
      },
      {
        label: "Support reply",
        text: "Draft a helpful reply explaining how to check whether WebGPU is enabled in Chrome.",
        sharedContext: "Friendly technical support reply.",
      },
    ]),
    fallbacks: Object.freeze([
      Object.freeze({
        slug: "qwen3-0-6b-wasm",
        name: "Qwen3-0.6B (reasoning LLM on WASM)",
        task: "text-generation",
        backend: "wasm",
        sizeMB: 618,
        why: "Cross-browser WASM LLM for local drafting without Chrome-only flags.",
      }),
      Object.freeze({
        slug: "flan-t5-instruct",
        name: "FLAN-T5-small (instruction seq2seq)",
        task: "text2text-generation",
        backend: "wasm",
        sizeMB: 100,
        why: "Compact 100 MB instruction-following seq2seq model on WASM.",
      }),
      Object.freeze({
        slug: "gemma-3-webllm",
        name: "Gemma 3 1B (WebLLM chat)",
        task: "text-generation",
        backend: "webgpu",
        sizeMB: 900,
        why: "WebGPU-accelerated 1B generator for fluent longer drafts.",
      }),
    ]),
    snippet: `const availability = await Writer.availability();
if (availability === "unavailable") throw new Error("Writer API unavailable");

const writer = await Writer.create({
  tone: "neutral",       // "formal" | "neutral" | "casual"
  format: "plain-text",  // "markdown" | "plain-text"
  length: "short",       // "short" | "medium" | "long"
  sharedContext: "Developer release notes.",
});

const stream = writer.writeStreaming("Announce zero-download built-in AI support.");
for await (const chunk of stream) {
  outputEl.append(chunk);
}
writer.destroy();`,
  }),
  Object.freeze({
    id: "rewriter",
    name: "Rewriter API",
    shortName: "Rewriter",
    globalName: "Rewriter",
    legacyKey: "rewriter",
    modelClass: "Gemini Nano (task-tuned editing & tone shift)",
    summary:
      "Rephrase, tighten, expand, or adjust the tone of existing text directly inside the browser.",
    streamingMethod: "rewriteStreaming",
    singleMethod: "rewrite",
    chromeFlag: "chrome://flags/#rewriter-api-for-gemini-nano",
    secondaryFlags: Object.freeze([
      "chrome://flags/#optimization-guide-on-device-model",
    ]),
    chromeStatus: "Origin trial / flag-enabled desktop Chrome",
    docsUrl: "https://developer.chrome.com/docs/ai/rewriter-api",
    defaultProbeOptions: Object.freeze({
      tone: "as-is",
      format: "as-is",
      length: "as-is",
    }),
    sampleInputs: Object.freeze([
      {
        label: "Polish casual note",
        text:
          "hey team just fyi the build broke cuz a cache key changed, gonna push a quick fix in like 10 mins sorry!",
        sharedContext: "Update for an engineering incident channel.",
      },
      {
        label: "Tighten wordy copy",
        text:
          "In order to make sure that every single visitor has the ability to understand what is currently happening with the model download, we have made the decision to show real progress updates on the page itself.",
        sharedContext: "Product documentation paragraph.",
      },
    ]),
    fallbacks: Object.freeze([
      Object.freeze({
        slug: "paraphrase-generation",
        name: "Paraphrase generation (T5)",
        task: "text2text-generation",
        backend: "wasm",
        sizeMB: 235,
        why: "Dedicated cross-browser T5 paraphrasing model running in WASM.",
      }),
      Object.freeze({
        slug: "grammar-correction",
        name: "Grammar correction (grammar-synthesis-small)",
        task: "text2text-generation",
        backend: "wasm",
        sizeMB: 95,
        why: "Compact 95 MB cross-browser grammar and copy cleaner.",
      }),
      Object.freeze({
        slug: "text-simplification",
        name: "Text simplification (FLAN-T5 simplifier)",
        task: "text2text-generation",
        backend: "wasm",
        sizeMB: 98,
        why: "Cross-browser model tuned to make dense prose clearer and shorter.",
      }),
    ]),
    snippet: `const availability = await Rewriter.availability();
if (availability === "unavailable") throw new Error("Rewriter API unavailable");

const rewriter = await Rewriter.create({
  tone: "more-formal", // "more-formal" | "as-is" | "more-casual"
  format: "as-is",     // "as-is" | "markdown" | "plain-text"
  length: "shorter",   // "shorter" | "as-is" | "longer"
});

const stream = rewriter.rewriteStreaming(draftText, {
  context: "Keep technical terms intact.",
});
for await (const chunk of stream) {
  outputEl.append(chunk);
}
rewriter.destroy();`,
  }),
]);

export const COMPARISON_ROWS = Object.freeze([
  Object.freeze({
    dimension: "App download size",
    builtin:
      "0 MB shipped by your origin. Chrome downloads and shares Gemini Nano / task packs across sites.",
    bundled: "Tens of MB to ~2+ GB per model cached in your origin's Cache Storage / IndexedDB.",
  }),
  Object.freeze({
    dimension: "Cold start & caching",
    builtin:
      "Near-instant once the browser's shared model is present; first-time download requires a user gesture and ~22 GB free disk.",
    bundled:
      "First visit downloads ONNX / MLC shards over HTTPS; repeat visits auto-initialise from local cache.",
  }),
  Object.freeze({
    dimension: "Cross-browser & device reach",
    builtin:
      "Desktop Chrome only (specific versions, OS, VRAM/RAM, and flags for preview APIs); unavailable on Safari, Firefox, and most mobile.",
    bundled:
      "Works across Chrome, Edge, Firefox, Safari, and mobile (WASM everywhere; WebGPU where supported).",
  }),
  Object.freeze({
    dimension: "Model control & reproducibility",
    builtin:
      "Browser owns model weights, version updates, and safety tuning — you cannot pin an exact checkpoint or custom fine-tune.",
    bundled:
      "Full control: choose exact architecture, quantization (q4/q8/fp16), LoRA/fine-tune, and tokenizer.",
  }),
  Object.freeze({
    dimension: "Privacy & offline execution",
    builtin:
      "100% on-device after browser download — zero prompts leave the machine and works offline.",
    bundled:
      "100% on-device after origin cache — zero prompts leave the machine and works offline.",
  }),
  Object.freeze({
    dimension: "Best architectural strategy",
    builtin:
      "Use as a progressive-enhancement fast path when availability() returns 'available' or 'downloadable'.",
    bundled:
      "Use as the universal baseline or honest fallback when Built-in AI is unavailable or you need a specialized model.",
  }),
]);

const API_MAP = new Map(BUILTIN_AI_APIS.map((spec) => [spec.id, spec]));

export function getApiSpec(idOrSpec) {
  if (idOrSpec && typeof idOrSpec === "object" && idOrSpec.id) {
    return API_MAP.get(idOrSpec.id) || idOrSpec;
  }
  return API_MAP.get(String(idOrSpec || "")) || null;
}

export function collectAllFallbackSlugs() {
  const seen = new Set();
  for (const api of BUILTIN_AI_APIS) {
    for (const fb of api.fallbacks) seen.add(fb.slug);
  }
  return [...seen];
}

/**
 * Normalize Chrome Built-in AI availability values while keeping legacy aliases honest.
 * Current spec values: "available" | "downloadable" | "downloading" | "unavailable".
 */
export function normalizeAvailability(raw) {
  if (raw == null) return "unavailable";
  const value = String(raw).trim().toLowerCase();
  if (value === "available" || value === "readily") return "available";
  if (value === "downloadable" || value === "after-download") return "downloadable";
  if (value === "downloading") return "downloading";
  if (value === "unavailable" || value === "no") return "unavailable";
  return "unavailable";
}

/**
 * Inspect whether the current global constructor (e.g. globalThis.LanguageModel) is exposed.
 * Also reports whether obsolete globalThis.ai.<legacyKey> exists so diagnostics stay transparent.
 */
export function detectApiGlobal(idOrSpec, env = globalThis) {
  const spec = getApiSpec(idOrSpec);
  if (!spec) {
    throw new Error(`Unknown Built-in AI API: ${String(idOrSpec)}`);
  }
  const ctor = env && typeof env === "object" ? env[spec.globalName] : undefined;
  const present = Boolean(ctor && (typeof ctor === "function" || typeof ctor === "object"));
  const legacyNs = env && typeof env === "object" ? env.ai : undefined;
  const legacyPresent = Boolean(
    legacyNs && typeof legacyNs === "object" && legacyNs[spec.legacyKey],
  );
  return {
    id: spec.id,
    globalName: spec.globalName,
    present,
    ctor: present ? ctor : null,
    namespace: present ? `globalThis.${spec.globalName}` : null,
    legacyPresent,
    hasAvailability: Boolean(present && typeof ctor.availability === "function"),
    hasCreate: Boolean(present && typeof ctor.create === "function"),
    hasParams: Boolean(present && typeof ctor.params === "function"),
  };
}

/**
 * Probe one Built-in AI API using its real `.availability()` method (never triggers a download).
 */
export async function probeApi(idOrSpec, { env = globalThis, options, now = defaultNow } = {}) {
  const spec = getApiSpec(idOrSpec);
  if (!spec) {
    throw new Error(`Unknown Built-in AI API: ${String(idOrSpec)}`);
  }
  const started = now();
  const detected = detectApiGlobal(spec, env);
  const probeOptions = options ?? spec.defaultProbeOptions ?? {};

  if (!detected.present) {
    return {
      id: spec.id,
      name: spec.name,
      globalName: spec.globalName,
      present: false,
      legacyPresent: detected.legacyPresent,
      availability: "missing",
      rawAvailability: null,
      canCreate: false,
      needsUserActivation: false,
      params: null,
      probeOptions,
      probedAt: new Date().toISOString(),
      durationMs: roundMs(now() - started),
      error: detected.legacyPresent
        ? `Current global ${spec.globalName} is missing (only legacy window.ai.${spec.legacyKey} was found; update Chrome to use the current standard surface).`
        : `Global ${spec.globalName} is not exposed in this browser.`,
    };
  }

  if (!detected.hasAvailability || !detected.hasCreate) {
    return {
      id: spec.id,
      name: spec.name,
      globalName: spec.globalName,
      present: true,
      legacyPresent: detected.legacyPresent,
      availability: "error",
      rawAvailability: null,
      canCreate: false,
      needsUserActivation: false,
      params: null,
      probeOptions,
      probedAt: new Date().toISOString(),
      durationMs: roundMs(now() - started),
      error:
        `${spec.globalName} is defined, but missing expected availability() or create() methods.`,
    };
  }

  let rawAvailability = null;
  let availability = "unavailable";
  let error = null;
  let params = null;

  try {
    const hasOpts = probeOptions && Object.keys(probeOptions).length > 0;
    rawAvailability = hasOpts
      ? await detected.ctor.availability(probeOptions)
      : await detected.ctor.availability();
    availability = normalizeAvailability(rawAvailability);
  } catch (err) {
    availability = "error";
    error = formatError(err);
  }

  if (detected.hasParams && availability !== "error") {
    try {
      const p = await detected.ctor.params();
      if (p && typeof p === "object") {
        params = {
          defaultTopK: numOrNull(p.defaultTopK),
          maxTopK: numOrNull(p.maxTopK),
          defaultTemperature: numOrNull(p.defaultTemperature),
          maxTemperature: numOrNull(p.maxTemperature),
        };
      }
    } catch {
      // Optional diagnostic — never break availability probing if params() rejects.
      params = null;
    }
  }

  return {
    id: spec.id,
    name: spec.name,
    globalName: spec.globalName,
    present: true,
    legacyPresent: detected.legacyPresent,
    availability,
    rawAvailability,
    canCreate: availability === "available" ||
      availability === "downloadable" ||
      availability === "downloading",
    needsUserActivation: availability === "downloadable",
    params,
    probeOptions,
    probedAt: new Date().toISOString(),
    durationMs: roundMs(now() - started),
    error,
  };
}

/**
 * Probe all 6 Built-in AI APIs concurrently without triggering any downloads.
 */
export async function probeAllApis({ env = globalThis, translatorPair, now = defaultNow } = {}) {
  const results = await Promise.all(
    BUILTIN_AI_APIS.map((spec) => {
      const options = spec.id === "translator" && translatorPair
        ? {
          sourceLanguage: translatorPair.sourceLanguage,
          targetLanguage: translatorPair.targetLanguage,
        }
        : spec.defaultProbeOptions;
      return probeApi(spec, { env, options, now });
    }),
  );

  const summary = {
    total: results.length,
    available: 0,
    downloadable: 0,
    downloading: 0,
    unavailable: 0,
    missing: 0,
    error: 0,
  };
  for (const r of results) {
    if (r.availability in summary) summary[r.availability] += 1;
  }
  return { results, summary };
}

/**
 * Read safe diagnostic properties from an active Built-in AI session.
 * Supports both inputQuota/inputUsage and newer contextWindow/contextUsage names.
 */
export function readSessionDiagnostics(session) {
  if (!session || typeof session !== "object") return null;
  const inputUsage = firstFinite(session.inputUsage, session.contextUsage, session.tokensSoFar);
  const inputQuota = firstFinite(session.inputQuota, session.contextWindow, session.maxTokens);
  const usageRatio = inputUsage !== null && inputQuota !== null && inputQuota > 0
    ? Math.min(1, Math.max(0, inputUsage / inputQuota))
    : null;

  return {
    inputUsage,
    inputQuota,
    usageRatio,
    topK: firstFinite(session.topK),
    temperature: firstFinite(session.temperature),
    type: strOrNull(session.type),
    format: strOrNull(session.format),
    length: strOrNull(session.length),
    tone: strOrNull(session.tone),
    sourceLanguage: strOrNull(session.sourceLanguage),
    targetLanguage: strOrNull(session.targetLanguage),
    hasDestroy: typeof session.destroy === "function",
    hasMeasureInputUsage: typeof session.measureInputUsage === "function",
  };
}

/**
 * Create a live Built-in AI session with monitor(m) downloadprogress tracking and AbortSignal support.
 */
export async function createManagedSession(
  idOrSpec,
  {
    env = globalThis,
    createOptions = {},
    signal,
    onDownloadProgress,
    now = defaultNow,
  } = {},
) {
  const spec = getApiSpec(idOrSpec);
  if (!spec) throw new Error(`Unknown Built-in AI API: ${String(idOrSpec)}`);

  const detected = detectApiGlobal(spec, env);
  if (!detected.present || !detected.hasCreate) {
    throw new Error(`${spec.globalName}.create() is not available in this browser.`);
  }
  if (signal?.aborted) {
    throw createAbortError();
  }

  const downloadEvents = [];
  const started = now();
  const options = {
    ...stripUndefined(createOptions),
    monitor(monitorTarget) {
      if (!monitorTarget || typeof monitorTarget.addEventListener !== "function") return;
      monitorTarget.addEventListener("downloadprogress", (event) => {
        const loaded = Number.isFinite(event?.loaded) ? event.loaded : 0;
        const total = Number.isFinite(event?.total) && event.total > 0 ? event.total : 1;
        const ratio = Math.min(1, Math.max(0, loaded / total));
        const record = {
          loaded,
          total,
          ratio,
          percent: Math.round(ratio * 1000) / 10,
          elapsedMs: roundMs(now() - started),
          timestamp: new Date().toISOString(),
        };
        downloadEvents.push(record);
        if (typeof onDownloadProgress === "function") {
          onDownloadProgress(record);
        }
      });
    },
  };
  if (signal) options.signal = signal;

  const session = await detected.ctor.create(options);
  if (signal?.aborted) {
    destroySession(session);
    throw createAbortError();
  }
  return {
    id: spec.id,
    globalName: spec.globalName,
    session,
    createdMs: roundMs(now() - started),
    downloadEvents,
    diagnostics: readSessionDiagnostics(session),
  };
}

/**
 * Resolve LanguageModel sampling options safely: Chrome's Prompt API throws NotSupportedError if
 * only one of `temperature` or `topK` is passed to `LanguageModel.create()`. When one is provided,
 * auto-populate its partner from `LanguageModel.params()` defaults (falling back to spec defaults).
 */
export function resolveLanguageModelSampling({ temperature, topK, params } = {}) {
  const hasTemp = temperature !== "" && temperature !== null && temperature !== undefined &&
    Number.isFinite(Number(temperature));
  const hasTopK = topK !== "" && topK !== null && topK !== undefined &&
    Number.isFinite(Number(topK));

  if (!hasTemp && !hasTopK) return {};

  const resolvedTemp = hasTemp
    ? Number(temperature)
    : (Number.isFinite(params?.defaultTemperature) ? params.defaultTemperature : 1);
  const resolvedTopK = hasTopK
    ? Math.round(Number(topK))
    : (Number.isFinite(params?.defaultTopK) ? Math.round(params.defaultTopK) : 3);

  return {
    temperature: resolvedTemp,
    topK: resolvedTopK,
  };
}

/**
 * Execute a prompt / summarize / translate / detect / write / rewrite request on an active session.
 * Streams incrementally whenever the session exposes its `*Streaming` method, tracking chunk timing
 * and supporting AbortSignal cancellation cleanly.
 */
export async function runApiSession(
  idOrSpec,
  session,
  {
    input,
    runOptions = {},
    signal,
    onChunk,
    now = defaultNow,
    yieldFrame = defaultYield,
  } = {},
) {
  const spec = getApiSpec(idOrSpec);
  if (!spec) throw new Error(`Unknown Built-in AI API: ${String(idOrSpec)}`);
  if (!session || typeof session !== "object") {
    throw new Error(`No active ${spec.globalName} session.`);
  }
  if (signal?.aborted) {
    throw createAbortError();
  }

  const started = now();
  const callOptions = stripUndefined({
    ...runOptions,
    signal,
  });
  const hasCallOptions = Object.keys(callOptions).length > 0;

  if (spec.id === "language-detector") {
    if (typeof session.detect !== "function") {
      throw new Error("Active LanguageDetector session is missing detect().");
    }
    const rawDetections = hasCallOptions
      ? await session.detect(input, callOptions)
      : await session.detect(input);
    if (signal?.aborted) throw createAbortError();
    const elapsedMs = roundMs(now() - started);
    const detections = Array.isArray(rawDetections)
      ? rawDetections
        .filter((d) => d && typeof d.detectedLanguage === "string")
        .map((d) => ({
          detectedLanguage: d.detectedLanguage,
          confidence: Number.isFinite(d.confidence) ? d.confidence : 0,
        }))
      : [];
    return {
      kind: "detections",
      streamed: false,
      detections,
      text: "",
      elapsedMs,
      firstChunkMs: elapsedMs,
      chunkCount: 1,
      chunkTimings: [{ index: 0, deltaChars: 0, elapsedMs }],
      totalChars: 0,
      estTokens: 0,
      charsPerSec: null,
      estTokensPerSec: null,
      diagnostics: readSessionDiagnostics(session),
    };
  }

  const streamFnName = spec.streamingMethod;
  const singleFnName = spec.singleMethod;
  const canStream = Boolean(streamFnName && typeof session[streamFnName] === "function");

  let text = "";
  let firstChunkMs = null;
  let chunkCount = 0;
  const chunkTimings = [];

  if (canStream) {
    const streamOrPromise = hasCallOptions
      ? session[streamFnName](input, callOptions)
      : session[streamFnName](input);
    const stream = await streamOrPromise;
    let lastYield = now();

    for await (const rawChunk of stream) {
      if (signal?.aborted) {
        throw createAbortError();
      }
      const chunk = typeof rawChunk === "string" ? rawChunk : String(rawChunk ?? "");
      const elapsedMs = roundMs(now() - started);
      if (firstChunkMs === null) firstChunkMs = elapsedMs;
      text += chunk;
      chunkCount += 1;
      if (chunkTimings.length < 200) {
        chunkTimings.push({
          index: chunkCount - 1,
          deltaChars: chunk.length,
          elapsedMs,
        });
      }
      if (typeof onChunk === "function") {
        onChunk({
          chunk,
          text,
          chunkIndex: chunkCount - 1,
          elapsedMs,
          firstChunkMs,
        });
      }
      // Keep main-thread INP responsive if a stream delivers rapid synchronous bursts.
      if (now() - lastYield >= 40) {
        await yieldFrame();
        lastYield = now();
      }
    }
  } else {
    if (typeof session[singleFnName] !== "function") {
      throw new Error(`Active ${spec.globalName} session is missing ${singleFnName}().`);
    }
    const result = hasCallOptions
      ? await session[singleFnName](input, callOptions)
      : await session[singleFnName](input);
    if (signal?.aborted) throw createAbortError();
    text = typeof result === "string" ? result : String(result ?? "");
    const elapsedMs = roundMs(now() - started);
    firstChunkMs = elapsedMs;
    chunkCount = 1;
    chunkTimings.push({ index: 0, deltaChars: text.length, elapsedMs });
    if (typeof onChunk === "function") {
      onChunk({ chunk: text, text, chunkIndex: 0, elapsedMs, firstChunkMs });
    }
  }

  const elapsedMs = roundMs(now() - started);
  const seconds = elapsedMs > 0 ? elapsedMs / 1000 : 0;
  const totalChars = text.length;
  const estTokens = totalChars > 0 ? Math.max(1, Math.round(totalChars / 4)) : 0;
  const charsPerSec = seconds > 0 ? Math.round((totalChars / seconds) * 10) / 10 : null;
  const estTokensPerSec = seconds > 0 ? Math.round((estTokens / seconds) * 10) / 10 : null;

  return {
    kind: "text",
    streamed: canStream,
    text,
    detections: null,
    elapsedMs,
    firstChunkMs: firstChunkMs ?? elapsedMs,
    chunkCount,
    chunkTimings,
    totalChars,
    estTokens,
    charsPerSec,
    estTokensPerSec,
    diagnostics: readSessionDiagnostics(session),
  };
}

/**
 * Safely destroy an active session to free on-device model memory.
 */
export function destroySession(session) {
  if (!session || typeof session.destroy !== "function") {
    return { destroyed: false, error: null };
  }
  try {
    session.destroy();
    return { destroyed: true, error: null };
  } catch (err) {
    return { destroyed: false, error: formatError(err) };
  }
}

export function isAbortError(err) {
  if (!err) return false;
  if (err.name === "AbortError") return true;
  if (
    typeof DOMException !== "undefined" && err instanceof DOMException && err.name === "AbortError"
  ) {
    return true;
  }
  return false;
}

export function formatError(err) {
  if (!err) return "Unknown error";
  if (typeof err === "string") return err;
  const name = err.name && err.name !== "Error" ? `${err.name}: ` : "";
  return `${name}${err.message || String(err)}`;
}

function createAbortError() {
  const err = new Error("The operation was aborted.");
  err.name = "AbortError";
  return err;
}

function defaultNow() {
  return typeof performance !== "undefined" && typeof performance.now === "function"
    ? performance.now()
    : Date.now();
}

async function defaultYield() {
  if (
    typeof globalThis !== "undefined" &&
    globalThis.scheduler &&
    typeof globalThis.scheduler.yield === "function"
  ) {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

function roundMs(value) {
  return Math.max(0, Math.round(Number(value || 0) * 10) / 10);
}

function numOrNull(v) {
  return Number.isFinite(v) ? v : null;
}

function firstFinite(...values) {
  for (const v of values) {
    if (Number.isFinite(v)) return v;
  }
  return null;
}

function strOrNull(v) {
  return typeof v === "string" && v.length > 0 ? v : null;
}

function stripUndefined(obj) {
  const out = {};
  for (const [k, v] of Object.entries(obj || {})) {
    if (v !== undefined && v !== null && v !== "") out[k] = v;
  }
  return out;
}
