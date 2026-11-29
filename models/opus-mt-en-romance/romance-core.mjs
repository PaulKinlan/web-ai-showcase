// Pure, Node-testable domain core for OPUS-MT EN→Romance (1→Many)
// (Helsinki-NLP/opus-mt-en-ROMANCE → Xenova/opus-mt-en-ROMANCE).
// Zero DOM or browser globals: runs identically in Web Workers, browser pages, and Node tests.

export const UPSTREAM_MODEL_ID = "Helsinki-NLP/opus-mt-en-ROMANCE";
export const MODEL_ID = "Xenova/opus-mt-en-ROMANCE";
export const MODEL_LICENSE = "Apache-2.0";
export const PIPELINE_TASK = "translation";
export const WASM_DTYPE = "q8";
export const ENCODER_SIZE_BYTES = 52_899_742;
export const DECODER_SIZE_BYTES = 60_212_804;
export const WASM_SIZE_BYTES = ENCODER_SIZE_BYTES + DECODER_SIZE_BYTES; // 113,112,546 B (113.11 MB)
export const WASM_SIZE_MB = 113.1;
export const VOCAB_SIZE = 65_001;
export const MAX_POSITION_EMBEDDINGS = 512;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;
export const DECODER_START_TOKEN_ID = 65_000;
export const EOS_TOKEN_ID = 0;
export const PAD_TOKEN_ID = 65_000;

export const STAGE2_UPSTREAM_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2";
export const STAGE2_MODEL_ID = "Xenova/paraphrase-multilingual-MiniLM-L12-v2";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 118;
export const STAGE2_LICENSE = "Apache-2.0";
export const STAGE2_DIM = 384;

export const DEFAULT_NUM_BEAMS = 1;
export const MIN_NUM_BEAMS = 1;
export const MAX_NUM_BEAMS = 4;
export const DEFAULT_MAX_NEW_TOKENS = 256;
export const MIN_MAX_NEW_TOKENS = 32;
export const MAX_MAX_NEW_TOKENS = 512;

// ── Target Language Tags (verified in live Xenova/opus-mt-en-ROMANCE vocab.json) ─

export const TARGET_LANGUAGES = [
  {
    code: "fr",
    tag: ">>fr<<",
    tokenId: 14,
    name: "French",
    nativeName: "Français",
    bcp47: "fr",
    sampleNote: "Primary Romance target · inline control token ID 14",
  },
  {
    code: "es",
    tag: ">>es<<",
    tokenId: 16,
    name: "Spanish",
    nativeName: "Español",
    bcp47: "es",
    sampleNote: "Primary Romance target · inline control token ID 16",
  },
  {
    code: "it",
    tag: ">>it<<",
    tokenId: 41,
    name: "Italian",
    nativeName: "Italiano",
    bcp47: "it",
    sampleNote: "Primary Romance target · inline control token ID 41",
  },
  {
    code: "pt",
    tag: ">>pt<<",
    tokenId: 45,
    name: "Portuguese",
    nativeName: "Português",
    bcp47: "pt",
    sampleNote: "Primary Romance target · inline control token ID 45",
  },
  {
    code: "ro",
    tag: ">>ro<<",
    tokenId: 54,
    name: "Romanian",
    nativeName: "Română",
    bcp47: "ro",
    sampleNote: "Primary Romance target · inline control token ID 54",
  },
];

// Additional Romance & regional tags verified in Xenova/opus-mt-en-ROMANCE vocab.json (47 total).
export const EXTRA_ROMANCE_TAGS = [
  { code: "pt_br", tag: ">>pt_br<<", tokenId: 51, name: "Brazilian Portuguese", bcp47: "pt-BR" },
  { code: "ca", tag: ">>ca<<", tokenId: 5888, name: "Catalan", bcp47: "ca" },
  { code: "gl", tag: ">>gl<<", tokenId: 12720, name: "Galician", bcp47: "gl" },
  { code: "la", tag: ">>la<<", tokenId: 29105, name: "Latin", bcp47: "la" },
  { code: "oc", tag: ">>oc<<", tokenId: 51361, name: "Occitan", bcp47: "oc" },
  { code: "fr_CA", tag: ">>fr_CA<<", tokenId: 51442, name: "Canadian French", bcp47: "fr-CA" },
  { code: "es_MX", tag: ">>es_MX<<", tokenId: 51471, name: "Mexican Spanish", bcp47: "es-MX" },
  { code: "pt_PT", tag: ">>pt_PT<<", tokenId: 52119, name: "European Portuguese", bcp47: "pt-PT" },
];

export const ALL_TARGET_CODES = TARGET_LANGUAGES.map((l) => l.code);

const LANGUAGE_MAP = new Map([
  ...TARGET_LANGUAGES.map((l) => [l.code, l]),
  ...EXTRA_ROMANCE_TAGS.map((l) => [l.code, { ...l, nativeName: l.name, sampleNote: "Extended tag in vocab.json" }]),
]);

export function getLanguageMeta(code) {
  const key = String(code ?? "").trim();
  return LANGUAGE_MAP.get(key) || TARGET_LANGUAGES[0];
}

export function normalizeTargetCodes(codes) {
  const list = Array.isArray(codes) ? codes : [codes];
  const seen = new Set();
  const out = [];
  for (const raw of list) {
    const code = String(raw ?? "").trim();
    if (!LANGUAGE_MAP.has(code) || seen.has(code)) continue;
    seen.add(code);
    out.push(code);
  }
  return out.length ? out : ["fr"];
}

/**
 * Strip any pre-existing `>>...<<` tag prefix and prepend the exact MarianMT target control tag.
 * Example: buildTaggedInput("Hello world.", "es") -> ">>es<< Hello world."
 */
export function buildTaggedInput(text, langCode) {
  const clean = String(text ?? "")
    .trim()
    .replace(/^(?:>>[A-Za-z0-9_+-]+<<\s*)+/, "");
  if (!clean) return "";
  if (!langCode) return clean;
  const meta = getLanguageMeta(langCode);
  return `${meta.tag} ${clean}`;
}

// ── Architecture pipeline strip metadata ─────────────────────────────────────

export const ARCHITECTURE_STAGES = [
  {
    step: "1. Inline >>lang<< Control Token",
    detail: "Prepending >>fr<< (14), >>es<< (16), >>it<< (41), >>pt<< (45), or >>ro<< (54) steers one shared model across 47 Romance targets.",
  },
  {
    step: "2. Shared 65,001-Piece SentencePiece",
    detail: "Unified English + Romance subword vocabulary (vocab_size=65,001) handles cognates and inflectional endings without <unk>.",
  },
  {
    step: "3. 6-Layer Encoder & Decoder",
    detail: "encoder_model_quantized.onnx (52.90 MB) + decoder_model_merged_quantized.onnx (60.21 MB) = 113.11 MB q8 with KV cache.",
  },
  {
    step: "4. 1→Many Simultaneous Fan-Out",
    detail: "One cached 113.11 MB download translates an English source into FR, ES, IT, PT, and RO locally off the main thread.",
  },
];

// ── Overview Presets (5 English registers) ────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "browser-ai",
    label: "Browser AI",
    register: "Product announcement · verified live EN→FR/ES/IT/PT/RO",
    text: "Artificial intelligence is now running directly in your browser. All model weights stay cached locally on your device, so sensitive drafts never leave your laptop.",
  },
  {
    id: "saas-checkout",
    label: "SaaS Checkout UI",
    register: "Short UI microcopy & billing notice",
    text: "Save changes before leaving this page. Your annual subscription renews automatically on Friday, and you can cancel anytime from billing settings.",
  },
  {
    id: "travel-guide",
    label: "Travel & Hospitality",
    register: "Concierge instructions · times & places",
    text: "Welcome to the central station. Please keep your boarding pass ready, follow the blue signs to Platform 4, and arrive ten minutes before departure.",
  },
  {
    id: "privacy-notice",
    label: "Legal / Privacy",
    register: "GDPR & local-first data notice",
    text: "We process your documents strictly on your device. Under Article 17, you may export or permanently delete your local workspace cache at any time.",
  },
  {
    id: "tech-docs",
    label: "Technical Docs",
    register: "Engineering documentation · numbers & code terms",
    text: "Dr. Elena Vance updated the WebAssembly worker pipeline to quantize weights to 8-bit integers, reducing download size to 113.1 MB with zero server round-trips.",
  },
];

// ── Basics Presets (Target-Tag Steering & Missing-Tag Ablation) ───────────────

export const BASICS_PRESETS = [
  {
    id: "cognates",
    label: "Shared Latin Cognates",
    note: "Classic Romance cognate sentence: compare how >>fr<<, >>es<<, >>it<<, >>pt<<, and >>ro<< steer identical English input into five distinct outputs, while omitting the tag collapses target control.",
    text: "The international communication infrastructure requires transparent documentation and local privacy protection.",
  },
  {
    id: "modal-tense",
    label: "Conditional & Imperative",
    note: "Shows how target-language verbs inflect across French, Spanish, Italian, Portuguese, and Romanian — and how beam width 2–4 refines word order.",
    text: "If you want to protect your files, you should verify the local checksum before uploading anything to the cloud.",
  },
  {
    id: "ui-action",
    label: "Compact UI Action",
    note: "Short imperative software strings are especially sensitive to missing >>lang<< tags because MarianMT receives almost no target context without the prefix token.",
    text: "Download offline language pack and synchronize local workspace settings.",
  },
  {
    id: "numbers-abbr",
    label: "Abbreviations & Numbers",
    note: "Tests handling of English titles (Dr., e.g.) and numerals across all 5 Romance languages and extended tags like >>ca<< or >>pt_br<<.",
    text: "Dr. Silva reviewed 3 privacy protocols, e.g., local encryption, client-side inference, and zero-retention logs.",
  },
];

// ── Practical Presets (i18n JSON String Table, .SRT Subtitles, UI CSV) ───────

export const PRACTICAL_JSON_PRESET = JSON.stringify(
  {
    "nav.home": "Home",
    "auth.sign_in": "Sign in to your workspace",
    "billing.trial_cta": "Start 14-day free trial",
    "billing.cancel_anytime": "Cancel anytime with zero fees.",
    "editor.save_changes": "Save changes & publish draft",
    "editor.discard_warning": "Unsaved edits will be lost permanently.",
    "privacy.local_badge": "Processed 100% locally in your browser.",
    "status.offline_ready": "Offline cache ready — works without internet.",
  },
  null,
  2,
);

export const PRACTICAL_SRT_PRESET = `1
00:00:01,200 --> 00:00:04,500
Welcome to our quick walkthrough of
local AI models running in your browser.

2
00:00:04,800 --> 00:00:08,900
One 113 MB model translates your script
into five Romance languages simultaneously.

3
00:00:09,300 --> 00:00:13,400
Every subtitle line stays on your device
without sending drafts to external servers.

4
00:00:13,800 --> 00:00:17,600
Cue numbers and timestamps remain untouched
so you can drop the file straight into video tools.

5
00:00:18,000 --> 00:00:21,500
Thank you for watching, and enjoy building
private multilingual experiences!
`;

export const PRACTICAL_CSV_PRESET = `string_id,surface,english_text,max_chars
UI-101,primary_cta,"Save changes & publish",24
UI-102,nav_banner,"Offline language cache ready",36
UI-103,billing_note,"Your annual plan renews on Friday.",48
UI-104,privacy_tip,"All documents stay on your device.",45
UI-105,error_msg,"Could not open file. Please choose a smaller document.",64
`;

// ── Wild Presets (5-Way Idiom Divergence, UI Layout Budgets, Pronouns, Quotes)

export const WILD_PROBES = [
  {
    id: "ui-save-discard",
    category: "Technical UI String",
    label: "Save & Discard CTA",
    budgetChars: 28,
    note: "Compact button copy often expands +25% to +45% in French/Spanish/Portuguese, risking button wrapping or truncation.",
    text: "Save changes & discard draft",
  },
  {
    id: "ui-trial-cta",
    category: "UI Layout Budget",
    label: "14-Day Free Trial",
    budgetChars: 30,
    note: "Compact English marketing CTAs frequently expand past fixed-width navigation pills in Romance languages.",
    text: "Sign up free — 14-day trial",
  },
  {
    id: "idiom-break-leg",
    category: "English Idiom",
    label: "Break a leg",
    budgetChars: 42,
    note: "Literal vs idiomatic divergence: watch which Romance targets translate 'break a leg' literally vs figuratively.",
    text: "Break a leg at your presentation this morning!",
  },
  {
    id: "idiom-bite-bullet",
    category: "English Idiom",
    label: "Bite the bullet",
    budgetChars: 54,
    note: "Tests whether MarianMT preserves the figurative meaning ('face a difficult task') across FR, ES, IT, PT, and RO.",
    text: "We decided to bite the bullet and migrate the legacy database tonight.",
  },
  {
    id: "gender-they",
    category: "Gender-Neutral Pronoun",
    label: "Singular They/Their",
    budgetChars: 58,
    note: "Romance languages assign grammatical gender to nouns/pronouns — singular English 'they/themselves' forces gendered choices.",
    text: "They forgot their password and locked themselves out of the admin panel.",
  },
  {
    id: "curly-quotes",
    category: "Curly Quotes & Symbols",
    label: "Nested Curly Quotes + →",
    budgetChars: 56,
    note: "Tests how SentencePiece handles typographic curly quotes (“ ” ‘ ’) and arrow symbols (→) across 5 Romance conventions.",
    text: "“Click ‘Settings’ → ‘Privacy’ before exiting the app.”",
  },
];

// ── Multi-Model Presets (EN→Romance Stage 1 → Multilingual MiniLM Stage 2) ───

export const MULTI_MODEL_PRESETS = [
  {
    id: "browser-ai-launch",
    label: "Browser AI Launch",
    note: "Clear technical prose: high cross-lingual cosine fidelity (typically 0.85+) across all 5 Romance targets.",
    text: "Artificial intelligence is now running directly in your browser without sending personal data to any external cloud server.",
  },
  {
    id: "privacy-gdpr",
    label: "Medical & Privacy Notice",
    note: "Formal clinical/GDPR statement testing exact preservation of obligations, numbers, and negation across languages.",
    text: "Patients may download or permanently delete their encrypted diagnostic records locally at any time without contacting support.",
  },
  {
    id: "idiom-drift",
    label: "Idiomatic Copy (Drift Probe)",
    note: "Figurative English idioms often translate literally in some Romance languages, creating measurable cross-lingual cosine drops.",
    text: "Once in a blue moon, we bite the bullet and ship the release before dawn so nobody misses the boat.",
  },
  {
    id: "support-escalation",
    label: "Urgent Support Ticket",
    note: "Tests preservation of error codes, monetary amounts, and urgent action items across FR, ES, IT, PT, and RO.",
    text: "Urgent issue: invoice 4082 charged 149 dollars twice after cancellation, and the export button fails with error 503.",
  },
];

// ── Pure Utilities ───────────────────────────────────────────────────────────

export function clampNumBeams(value) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return DEFAULT_NUM_BEAMS;
  return Math.max(MIN_NUM_BEAMS, Math.min(MAX_NUM_BEAMS, n));
}

export function clampMaxNewTokens(value) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return DEFAULT_MAX_NEW_TOKENS;
  return Math.max(MIN_MAX_NEW_TOKENS, Math.min(MAX_MAX_NEW_TOKENS, n));
}

export function calcTokensPerSec(tokenCount, ms) {
  const toks = Number(tokenCount);
  const dur = Number(ms);
  if (!Number.isFinite(toks) || !Number.isFinite(dur) || toks <= 0 || dur <= 0) return 0;
  return Math.round((toks / (dur / 1000)) * 10) / 10;
}

export function formatDurationMs(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n < 0) return "–";
  if (n < 1000) return `${Math.round(n)} ms`;
  return `${(n / 1000).toFixed(2)} s`;
}

// Common English abbreviations that end in a period and should NOT split a sentence.
const ENGLISH_ABBREVIATIONS = new Set([
  "dr",
  "mr",
  "mrs",
  "ms",
  "prof",
  "sr",
  "jr",
  "st",
  "vs",
  "v",
  "e.g",
  "i.e",
  "etc",
  "fig",
  "no",
  "vol",
  "inc",
  "ltd",
  "u.s",
  "u.k",
  "approx",
]);

/**
 * Split English text into sentences while respecting English abbreviations (Dr., e.g., i.e., vs.)
 * and decimal numbers (113.1 MB).
 */
export function splitEnglishSentences(text) {
  const raw = String(text ?? "").trim();
  if (!raw) return [];

  const sentences = [];
  const paragraphs = raw.split(/\r?\n+/).map((p) => p.trim()).filter(Boolean);

  for (const para of paragraphs) {
    let start = 0;
    for (let i = 0; i < para.length; i++) {
      const ch = para[i];
      if (ch !== "." && ch !== "!" && ch !== "?") continue;

      let end = i + 1;
      while (end < para.length && /["'”’)\]]/.test(para[end])) {
        end += 1;
      }

      if (end < para.length && !/\s/.test(para[end])) continue;

      if (ch === ".") {
        const before = para.slice(start, i);
        const tokenMatch = before.match(/([A-Za-z0-9.]+)$/);
        const prevToken = tokenMatch ? tokenMatch[1] : "";
        const lower = prevToken.toLowerCase();

        if (ENGLISH_ABBREVIATIONS.has(lower) || /^[A-Za-z]$/.test(prevToken)) {
          continue;
        }
      }

      const chunk = para.slice(start, end).trim();
      if (chunk) sentences.push(chunk);
      start = end;
      while (start < para.length && /\s/.test(para[start])) start += 1;
      i = start - 1;
    }

    const tail = para.slice(start).trim();
    if (tail) sentences.push(tail);
  }

  return sentences;
}

/**
 * Classify SentencePiece subword tokens for visualization, highlighting inline `>>lang<<` control
 * tags (`langtag`), `▁` word starts (`start`), continuation pieces (`subword`), and specials.
 */
export function formatSubwordPieces(tokens, ids = [], sourceText = "") {
  const list = Array.isArray(tokens) ? tokens : [];
  const idList = Array.isArray(ids) ? ids : [];
  let langTagToken = null;
  let langTagId = null;

  const pieces = list.map((raw, idx) => {
    const token = String(raw ?? "");
    const tokenId = Number.isFinite(Number(idList[idx])) ? Number(idList[idx]) : null;
    const isLangTag = /^>>.+<<$/.test(token);
    const isSpecial =
      !isLangTag &&
      (token === "</s>" ||
        token === "<pad>" ||
        token === "<unk>" ||
        /^<.*>$/.test(token));
    const isWordStart = !isLangTag && !isSpecial && token.startsWith("▁");
    const display = isWordStart ? token.slice(1) || "▁" : token;

    if (isLangTag && langTagToken === null) {
      langTagToken = token;
      langTagId = tokenId;
    }

    return {
      index: idx,
      raw: token,
      id: tokenId,
      display,
      kind: isLangTag ? "langtag" : isSpecial ? "special" : isWordStart ? "start" : "subword",
    };
  });

  const contentPieces = pieces.filter((p) => p.kind === "start" || p.kind === "subword");
  const subwordCount = contentPieces.filter((p) => p.kind === "subword").length;
  const cleanSource = String(sourceText || "")
    .replace(/^(?:>>[A-Za-z0-9_+-]+<<\s*)+/, "")
    .trim();
  const wordCount = cleanSource ? cleanSource.split(/\s+/).filter(Boolean).length : 0;
  const fertility = wordCount > 0 ? Math.round((contentPieces.length / wordCount) * 100) / 100 : 0;

  return {
    pieces,
    langTagToken,
    langTagId,
    totalPieces: pieces.length,
    contentPieces: contentPieces.length,
    subwordCount,
    wordCount,
    fertility,
  };
}

/**
 * Compute character/word expansion ratio and UI layout budget risk for a translated Romance string.
 */
export function computeExpansionMetrics(sourceText, translatedText, budgetChars = null) {
  const src = String(sourceText ?? "").trim();
  const tgt = String(translatedText ?? "").trim();
  const srcChars = src.length;
  const tgtChars = tgt.length;
  const deltaChars = tgtChars - srcChars;
  const expansionPct = srcChars > 0 ? Math.round((deltaChars / srcChars) * 1000) / 10 : 0;
  const srcWords = src ? src.split(/\s+/).filter(Boolean).length : 0;
  const tgtWords = tgt ? tgt.split(/\s+/).filter(Boolean).length : 0;

  let risk = "ok";
  let riskLabel = "Fits budget";
  if (budgetChars && Number.isFinite(Number(budgetChars)) && tgtChars > Number(budgetChars)) {
    risk = "overflow";
    riskLabel = `+${tgtChars - Number(budgetChars)} chars over ${budgetChars}-char UI budget`;
  } else if (expansionPct > 30) {
    risk = "overflow";
    riskLabel = `High expansion (+${expansionPct.toFixed(1)}%) — button overflow risk`;
  } else if (expansionPct > 15) {
    risk = "warn";
    riskLabel = `Moderate expansion (+${expansionPct.toFixed(1)}%)`;
  }

  return {
    srcChars,
    tgtChars,
    deltaChars,
    expansionPct,
    srcWords,
    tgtWords,
    risk,
    riskLabel,
  };
}

/**
 * Compute L2-normalized vector and cosine similarity (pure math for Stage 2 cross-lingual audit).
 */
export function l2Normalize(vec) {
  const arr = Array.from(vec || [], (v) => (Number.isFinite(Number(v)) ? Number(v) : 0));
  let sumSq = 0;
  for (const v of arr) sumSq += v * v;
  const norm = Math.sqrt(sumSq);
  if (norm <= 0) return arr;
  return arr.map((v) => v / norm);
}

export function cosineSimilarity(a, b) {
  const len = Math.min(a?.length || 0, b?.length || 0);
  if (!len) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < len; i++) {
    const va = Number(a[i]) || 0;
    const vb = Number(b[i]) || 0;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  if (denom <= 0) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

export function classifyFidelityScore(cos) {
  const score = Number(cos);
  if (!Number.isFinite(score)) return { tier: "bad", label: "Invalid" };
  if (score >= 0.8) return { tier: "good", label: "High semantic match" };
  if (score >= 0.65) return { tier: "warn", label: "Moderate drift" };
  return { tier: "bad", label: "High drift / literal loss" };
}

// ── i18n JSON String-Table Parser & Bundler ──────────────────────────────────

/**
 * Flatten a flat or nested JSON i18n object into [{ key, text }] string entries.
 */
export function parseI18nJson(raw) {
  const clean = String(raw ?? "").replace(/^\uFEFF/, "");
  const parsed = JSON.parse(clean);
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("i18n JSON must be a plain key/value object.");
  }
  const entries = [];
  const walk = (obj, prefix) => {
    for (const [k, v] of Object.entries(obj)) {
      const path = prefix ? `${prefix}.${k}` : k;
      if (typeof v === "string") {
        entries.push({ key: path, text: v });
      } else if (v && typeof v === "object" && !Array.isArray(v)) {
        walk(v, path);
      }
    }
  };
  walk(parsed, "");
  return entries;
}

/**
 * Build a multi-language i18n JSON bundle ({ en: {...}, fr: {...}, ... }) from translated rows.
 */
export function formatI18nBundle(rows, langCodes) {
  const langs = normalizeTargetCodes(langCodes);
  const bundle = { en: {} };
  for (const code of langs) bundle[code] = {};
  for (const row of Array.isArray(rows) ? rows : []) {
    const key = String(row?.key ?? "").trim();
    if (!key) continue;
    bundle.en[key] = String(row?.source ?? "");
    for (const code of langs) {
      bundle[code][key] = String(row?.translations?.[code]?.translation ?? "");
    }
  }
  return JSON.stringify(bundle, null, 2) + "\n";
}

// ── Lossless .SRT Subtitle Parser & Serializer ───────────────────────────────

const SRT_TIMECODE_RE =
  /^\d{1,2}:\d{2}:\d{2}[,.]\d{3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[,.]\d{3}(?:.*)?$/;

export function parseSrt(input) {
  const normalized = String(input ?? "")
    .replace(/^\uFEFF/, "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .trim();
  if (!normalized) return [];

  const blocks = normalized.split(/\n{2,}/);
  const cues = [];
  let fallbackIndex = 1;

  for (const block of blocks) {
    const lines = block.split("\n").map((l) => l.trimEnd());
    if (!lines.length) continue;

    let timeIdx = -1;
    for (let i = 0; i < Math.min(lines.length, 3); i++) {
      if (SRT_TIMECODE_RE.test(lines[i].trim())) {
        timeIdx = i;
        break;
      }
    }
    if (timeIdx === -1) continue;

    const rawIndex = timeIdx > 0 ? lines[timeIdx - 1].trim() : String(fallbackIndex);
    const timecode = lines[timeIdx].trim();
    const textLines = lines.slice(timeIdx + 1).filter((l) => l.trim().length > 0);
    const text = textLines.join("\n");

    cues.push({
      index: rawIndex || String(fallbackIndex),
      timecode,
      lines: textLines,
      text,
    });
    fallbackIndex += 1;
  }

  return cues;
}

export function formatSrt(cues) {
  if (!Array.isArray(cues) || cues.length === 0) return "";
  return (
    cues
      .map((cue, idx) => {
        const num = String(cue.index ?? idx + 1).trim();
        const tc = String(cue.timecode ?? "").trim();
        const body = String(cue.translatedText ?? cue.text ?? "").trim();
        return `${num}\n${tc}\n${body}`;
      })
      .join("\n\n") + "\n"
  );
}

// ── RFC 4180 CSV Parsing, Ragged-Row Normalization & Formula-Safe Export ─────

export function parseCsvRows(input) {
  const src = String(input ?? "").replace(/^\uFEFF/, "");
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
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && src[i + 1] === "\n") i += 1;
      row.push(cell);
      cell = "";
      if (row.some((c) => c.length > 0)) rows.push(row);
      row = [];
    } else {
      cell += ch;
    }
  }

  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    if (row.some((c) => c.length > 0)) rows.push(row);
  }

  return rows;
}

export function normalizeCsvRow(row, colCount) {
  const count = Math.max(0, Math.floor(Number(colCount) || 0));
  const out = new Array(count);
  const src = Array.isArray(row) ? row : [];
  for (let c = 0; c < count; c++) {
    out[c] = c < src.length ? String(src[c] ?? "") : "";
  }
  return out;
}

/**
 * Formula-injection-safe RFC 4180 CSV cell encoding.
 * Neutralizes leading =, +, -, @, tab, or CR (even after leading spaces) with a leading single quote.
 */
export function csvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(rows, headers) {
  const cols = Array.isArray(headers) ? headers : [];
  const lines = [cols.map(csvCell).join(",")];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((k) => csvCell(row?.[k] ?? "")).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatCsvMatrix(matrix) {
  const lines = [];
  for (const row of Array.isArray(matrix) ? matrix : []) {
    lines.push((Array.isArray(row) ? row : []).map(csvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(payload, null, 2) + "\n";
}
