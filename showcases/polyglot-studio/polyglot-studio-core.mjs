// Pure, Node-testable domain core for Polyglot Localization & Subtitle Studio
// (/showcases/polyglot-studio/, standalone PWA: translate.webai.show).
// Zero DOM or browser globals: runs identically in browsers and Node unit tests.

export const STAGE1_MODEL_ID = "Xenova/opus-mt-en-ROMANCE";
export const STAGE1_DTYPE = "q8";
export const STAGE1_SIZE_MB = 113.11;
export const STAGE1_LICENSE = "Apache-2.0";

export const STAGE2_MODEL_ID = "Xenova/paraphrase-multilingual-MiniLM-L12-v2";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 118;
export const STAGE2_LICENSE = "Apache-2.0";
export const STAGE2_DIM = 384;

export const STAGE3_MODEL_ID = "Xenova/opus-mt-fr-en";
export const STAGE3_DTYPE = "q8";
export const STAGE3_SIZE_MB = 107.47;
export const STAGE3_LICENSE = "Apache-2.0";

export const MAX_SOURCE_BYTES = 2 * 1024 * 1024;
export const SUBTITLE_CPS_LIMIT = 21;
export const SUBTITLE_LINE_CHARS = 42;
export const SUBTITLE_MAX_LINES = 2;

export const TARGET_LANGUAGES = Object.freeze([
  Object.freeze({ code: "fr", tag: ">>fr<<", name: "French", nativeName: "Français", bcp47: "fr" }),
  Object.freeze({ code: "es", tag: ">>es<<", name: "Spanish", nativeName: "Español", bcp47: "es" }),
  Object.freeze({ code: "it", tag: ">>it<<", name: "Italian", nativeName: "Italiano", bcp47: "it" }),
  Object.freeze({ code: "pt", tag: ">>pt<<", name: "Portuguese", nativeName: "Português", bcp47: "pt" }),
  Object.freeze({ code: "ro", tag: ">>ro<<", name: "Romanian", nativeName: "Română", bcp47: "ro" }),
]);

export const ALL_TARGET_CODES = Object.freeze(TARGET_LANGUAGES.map((l) => l.code));
const TARGET_LANG_MAP = new Map(TARGET_LANGUAGES.map((l) => [l.code, l]));

export function getLanguageMeta(code) {
  return TARGET_LANG_MAP.get(String(code ?? "").trim().toLowerCase()) || TARGET_LANGUAGES[0];
}

export function normalizeTargetCodes(codes) {
  const list = Array.isArray(codes) ? codes : [codes];
  const seen = new Set();
  const out = [];
  for (const raw of list) {
    const code = String(raw ?? "").trim().toLowerCase();
    if (!TARGET_LANG_MAP.has(code) || seen.has(code)) continue;
    seen.add(code);
    out.push(code);
  }
  return out.length ? out : ["fr"];
}

// ── Curated Presets (4 Complete Real-World Localization Workloads) ───────────

export const PRESET_SAAS_JSON = JSON.stringify(
  {
    "nav.workspace": { text: "Open workspace", budget: 20, surface: "nav" },
    "nav.billing": { text: "Billing & Plans", budget: 24, surface: "nav" },
    "cta.save_publish": { text: "Save changes & publish", budget: 28, surface: "button" },
    "cta.start_trial": { text: "Start 14-day free trial", budget: 30, surface: "button" },
    "toast.saved_local": { text: "All changes saved locally in your browser.", budget: 52, surface: "toast" },
    "empty.no_projects": { text: "No localized projects yet. Drop a file to begin.", budget: 60, surface: "empty" },
    "modal.delete_title": { text: "Delete local workspace?", budget: 32, surface: "modal-title" },
    "modal.delete_body": { text: "This permanently removes cached drafts from your device.", budget: 68, surface: "modal-body" },
  },
  null,
  2,
);

export const PRESET_LAUNCH_SRT = `1
00:00:01,200 --> 00:00:03,800
Welcome to Polyglot Studio running locally
with zero data leaving your device.

2
00:00:04,100 --> 00:00:07,200
One 113 MB model translates every cue
into five Romance languages simultaneously.

3
00:00:07,600 --> 00:00:10,400
MiniLM audits cross-lingual meaning live
as you refine each subtitle line.

4
00:00:10,800 --> 00:00:14,100
Check reading speed and 42-character wraps
before exporting lossless SRT or WebVTT.

5
00:00:14,500 --> 00:00:17,400
Ship private multilingual releases faster
straight from your browser!
`;

export const PRESET_SUPPORT_CSV = `macro_id,channel,english_copy,char_budget
SUP-101,email,"Hi {{name}}, your order {order_id} has shipped and arrives in {eta_days} days.",96
SUP-102,chat,"We refunded {amount} to your card for order {order_id}.",72
SUP-103,toast,"Verification code {code} expires in 10 minutes.",58
SUP-104,banner,"Hi {{name}}, update your billing address before {renewal_date}.",76
SUP-105,email,"Reply with {ticket_id} if you still need help with your workspace.",78
`;

export const PRESET_RELEASE_NOTES = `Release Notes v2.4 — Local-First Localization Engine

Local WebAssembly Inference Engine: Version 2.4 brings 8-bit quantized MarianMT translation directly into a background Web Worker, keeping the user interface responsive at 60 frames per second.

Cross-Lingual Quality Verification: Every localized string is embedded into a shared 384-dimensional vector space so teams can catch idiomatic drift before shipping to production.

Zero-Upload Privacy Guarantee: All source JSON bundles, subtitle tracks, and customer support macros remain on your laptop with zero external API calls.

Instant Lossless Exports: Export merged multi-locale JSON bundles, formula-safe CSV matrices, sanitized SRT or WebVTT subtitles, and QA audit reports in one click.`;

export const CURATED_PRESETS = Object.freeze([
  Object.freeze({
    id: "saas-ui",
    label: "SaaS UI Microcopy Kit",
    formatBadge: "i18n JSON",
    summary: "8 keys · tight 16–68 char UI budgets",
    formatHint: "json",
    fileName: "saas-ui-microcopy.json",
    sentenceAlign: false,
    rawText: PRESET_SAAS_JSON,
  }),
  Object.freeze({
    id: "launch-srt",
    label: "Product Launch Subtitles",
    formatBadge: ".SRT Cues",
    summary: "5 timed cues · CPS & 42-char wrap QA",
    formatHint: "srt",
    fileName: "product-launch.srt",
    sentenceAlign: false,
    rawText: PRESET_LAUNCH_SRT,
  }),
  Object.freeze({
    id: "support-csv",
    label: "Support Macros",
    formatBadge: "CSV Sheet",
    summary: "5 rows · {order_id} & {{name}} checks",
    formatHint: "csv",
    fileName: "support-macros.csv",
    sentenceAlign: false,
    rawText: PRESET_SUPPORT_CSV,
  }),
  Object.freeze({
    id: "release-notes",
    label: "Release Notes & Changelog",
    formatBadge: "Paragraphs",
    summary: "5 blocks · multi-sentence alignment",
    formatHint: "text",
    fileName: "release-notes.md",
    sentenceAlign: true,
    rawText: PRESET_RELEASE_NOTES,
  }),
]);

export function getPresetById(id) {
  return CURATED_PRESETS.find((p) => p.id === id) || null;
}

// ── Placeholder Extraction & Integrity Checking ──────────────────────────────

const PLACEHOLDER_RE = /\{\{[^{}\r\n]+\}\}|\{[A-Za-z0-9_.:-]+\}|\$\{[A-Za-z0-9_.:-]+\}|%\{[A-Za-z0-9_.:-]+\}|%(?:\d+\$)?[sdifux]/g;

/**
 * Extract template placeholders ({var}, {{name}}, ${var}, %{var}, %s, {0}) in order.
 */
export function extractPlaceholders(text) {
  const src = String(text ?? "");
  const matches = src.match(PLACEHOLDER_RE);
  return matches ? [...matches] : [];
}

/**
 * Verify whether a localized string preserves every template placeholder from the English source.
 */
export function checkPlaceholderIntegrity(sourceText, translatedText) {
  const expected = extractPlaceholders(sourceText);
  if (!expected.length) {
    return { expected: [], preserved: [], missing: [], extra: [], status: "none" };
  }
  const tgt = String(translatedText ?? "");
  const actual = extractPlaceholders(tgt);
  const actualCounts = new Map();
  for (const tok of actual) {
    actualCounts.set(tok, (actualCounts.get(tok) || 0) + 1);
  }
  const preserved = [];
  const missing = [];
  for (const tok of expected) {
    const count = actualCounts.get(tok) || 0;
    if (count > 0) {
      preserved.push(tok);
      actualCounts.set(tok, count - 1);
    } else {
      missing.push(tok);
    }
  }
  const extra = [];
  for (const [tok, count] of actualCounts.entries()) {
    for (let i = 0; i < count; i++) extra.push(tok);
  }
  return {
    expected,
    preserved,
    missing,
    extra,
    status: missing.length === 0 ? "ok" : "missing",
  };
}

// ── Expansion, Subtitle CPS & Line-Wrap Metrics ──────────────────────────────

export function computeExpansionMetrics(sourceText, translatedText, budgetChars = null) {
  const src = String(sourceText ?? "").trim();
  const tgt = String(translatedText ?? "").trim();
  const srcChars = src.length;
  const tgtChars = tgt.length;
  const deltaChars = tgtChars - srcChars;
  const expansionPct = srcChars > 0 ? Math.round((deltaChars / srcChars) * 1000) / 10 : 0;
  const hasBudget = Number.isFinite(Number(budgetChars)) && Number(budgetChars) > 0;
  const budget = hasBudget ? Math.round(Number(budgetChars)) : null;
  const overBudget = Boolean(budget && tgtChars > budget);

  let risk = "ok";
  if (overBudget || (!budget && expansionPct > 30)) risk = "overflow";
  else if ((budget && tgtChars >= budget * 0.9) || expansionPct > 15) risk = "warn";

  return {
    srcChars,
    tgtChars,
    deltaChars,
    expansionPct,
    budgetChars: budget,
    overBudget,
    overBy: budget ? Math.max(0, tgtChars - budget) : 0,
    risk,
  };
}

export function wrapSubtitleLines(text, maxLineChars = SUBTITLE_LINE_CHARS) {
  const clean = String(text ?? "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .trim();
  if (!clean) return [];
  const limit = Math.max(12, Math.floor(Number(maxLineChars) || SUBTITLE_LINE_CHARS));
  const out = [];
  const paragraphs = clean.split(/\n+/);
  for (const para of paragraphs) {
    const words = para.trim().split(/\s+/).filter(Boolean);
    if (!words.length) continue;
    let line = "";
    for (const word of words) {
      if (!line) {
        line = word;
      } else if (line.length + 1 + word.length <= limit) {
        line += ` ${word}`;
      } else {
        out.push(line);
        line = word;
      }
    }
    if (line) out.push(line);
  }
  return out;
}

export function computeSubtitleMetrics(text, durationSec, { cpsLimit = SUBTITLE_CPS_LIMIT, maxLineChars = SUBTITLE_LINE_CHARS } = {}) {
  const clean = String(text ?? "").replace(/\s+/g, " ").trim();
  const chars = clean.length;
  const dur = Number(durationSec);
  const validDur = Number.isFinite(dur) && dur > 0 ? dur : null;
  const cps = validDur ? Math.round((chars / validDur) * 10) / 10 : null;
  const wrappedLines = wrapSubtitleLines(text, maxLineChars);
  const rawLines = String(text ?? "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);
  const longestRawLine = rawLines.reduce((m, l) => Math.max(m, l.length), 0);
  const longestWrappedLine = wrappedLines.reduce((m, l) => Math.max(m, l.length), 0);
  const lineCount = wrappedLines.length;
  const cpsOver = cps !== null && cps > cpsLimit;
  const wrapOver = lineCount > SUBTITLE_MAX_LINES || longestWrappedLine > maxLineChars;

  return {
    chars,
    durationSec: validDur,
    cps,
    cpsOver,
    wrappedLines,
    lineCount,
    longestRawLine,
    longestWrappedLine,
    wrapOver,
    status: cpsOver || wrapOver ? "warn" : "ok",
  };
}

// ── Cross-Lingual MiniLM Fidelity Classification ─────────────────────────────

/**
 * Classify MiniLM cross-lingual cosine similarity using Studio QA thresholds:
 *   >= 0.85 High fidelity | 0.72-0.84 Drift watch | < 0.72 Review needed
 */
export function classifyStudioFidelity(cos) {
  if (cos === null || cos === undefined || cos === "") {
    return { tier: "neutral", label: "Unscored", short: "–" };
  }
  const score = Number(cos);
  if (!Number.isFinite(score)) {
    return { tier: "neutral", label: "Unscored", short: "–" };
  }
  if (score >= 0.85) {
    return { tier: "good", label: "High fidelity", short: "High" };
  }
  if (score >= 0.72) {
    return { tier: "warn", label: "Drift watch", short: "Drift" };
  }
  return { tier: "bad", label: "Review needed", short: "Review" };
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

// ── Subtitle Timestamp Parsing & Source Ingestion ────────────────────────────

const TIMECODE_ARROW_RE =
  /^((?:\d{1,2}:)?\d{2}:\d{2}[,.]\d{3})\s*-->\s*((?:\d{1,2}:)?\d{2}:\d{2}[,.]\d{3})(.*)$/;

export function parseTimestampSeconds(ts) {
  const m = /^(?:(\d{1,2}):)?(\d{2}):(\d{2})[,.](\d{3})$/.exec(String(ts ?? "").trim());
  if (!m) return null;
  const hrs = m[1] ? Number(m[1]) : 0;
  const mins = Number(m[2]);
  const secs = Number(m[3]);
  const ms = Number(m[4]);
  if (![hrs, mins, secs, ms].every(Number.isFinite)) return null;
  return hrs * 3600 + mins * 60 + secs + ms / 1000;
}

export function formatSrtTimestamp(ts) {
  const clean = String(ts ?? "").trim().replace(".", ",");
  return /^\d{2}:\d{2},\d{3}$/.test(clean) ? `00:${clean}` : clean;
}

export function formatVttTimestamp(ts) {
  const clean = String(ts ?? "").trim().replace(",", ".");
  return /^\d{2}:\d{2}\.\d{3}$/.test(clean) ? `00:${clean}` : clean;
}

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

export function parseSrtOrVtt(input, { kind = "srt" } = {}) {
  const normalized = String(input ?? "")
    .replace(/^\uFEFF/, "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .trim();
  if (!normalized) return [];

  const linesAll = normalized.split("\n");
  let startLine = 0;
  if (kind === "vtt" || /^WEBVTT(?:\s|$)/i.test(linesAll[0] || "")) {
    kind = "vtt";
    startLine = 1;
    while (startLine < linesAll.length && linesAll[startLine].trim() !== "") {
      startLine += 1;
    }
  }

  const body = linesAll.slice(startLine).join("\n").trim();
  if (!body) return [];

  const blocks = body.split(/\n{2,}/);
  const cues = [];
  let seq = 1;

  for (const block of blocks) {
    const lines = block.split("\n").map((l) => l.trimEnd());
    if (!lines.length) continue;
    if (/^(?:NOTE|STYLE|REGION)(?:\s|$)/.test(lines[0].trim())) continue;

    let timeIdx = -1;
    let timeMatch = null;
    for (let i = 0; i < Math.min(lines.length, 3); i++) {
      const m = TIMECODE_ARROW_RE.exec(lines[i].trim());
      if (m) {
        timeIdx = i;
        timeMatch = m;
        break;
      }
    }
    if (timeIdx === -1 || !timeMatch) continue;

    const cueId = timeIdx > 0 ? lines[timeIdx - 1].trim() : String(seq);
    const startTs = timeMatch[1];
    const endTs = timeMatch[2];
    const settings = (timeMatch[3] || "").trim();
    const startSec = parseTimestampSeconds(startTs);
    const endSec = parseTimestampSeconds(endTs);
    const durationSec =
      startSec !== null && endSec !== null && endSec > startSec
        ? Math.round((endSec - startSec) * 1000) / 1000
        : null;
    const textLines = lines.slice(timeIdx + 1).map((l) => l.trim()).filter(Boolean);
    const text = textLines.join("\n").trim();
    if (!text) continue;

    cues.push({
      id: `cue-${seq}`,
      key: cueId || String(seq),
      cueNumber: String(seq),
      startTs,
      endTs,
      settings,
      timecodeSrt: `${formatSrtTimestamp(startTs)} --> ${formatSrtTimestamp(endTs)}`,
      timecodeVtt: `${formatVttTimestamp(startTs)} --> ${formatVttTimestamp(endTs)}${settings ? " " + settings : ""}`,
      startSec,
      endSec,
      durationSec,
      source: text,
      surface: "subtitle",
      budgetChars: SUBTITLE_LINE_CHARS * SUBTITLE_MAX_LINES,
    });
    seq += 1;
  }
  return cues;
}

const DISALLOWED_BINARY_EXT_RE = /\.(png|jpe?g|webp|gif|avif|bmp|ico|pdf|zip|gz|tar|mp3|wav|ogg|mp4|webm|wasm|onnx|bin|exe|dmg)$/i;

const METADATA_LEAF_KEYS = new Set(["text", "budget", "maxChars", "max_chars", "surface"]);

function isMetadataLeafObject(obj) {
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) return false;
  if (typeof obj.text !== "string") return false;
  const keys = Object.keys(obj);
  return keys.length > 0 && keys.every((k) => METADATA_LEAF_KEYS.has(k));
}

/**
 * Auto-detect and parse an uploaded, pasted, or preset source document into structured localization rows.
 * Throws descriptive errors for binary, malformed, empty, or non-localizable files.
 */
export function detectAndParseSource(rawText, fileName = "", formatHint = "") {
  const name = String(fileName || "").trim();
  if (name && DISALLOWED_BINARY_EXT_RE.test(name)) {
    throw new Error(`Unsupported binary file "${name}". Upload .json, .srt, .vtt, .csv, .txt, or .md text.`);
  }
  if (typeof rawText !== "string") {
    throw new Error("Source content must be UTF-8 text.");
  }
  if (/\u0000/.test(rawText)) {
    throw new Error(`File "${name || "upload"}" appears to be binary (contains NUL bytes).`);
  }
  if (rawText.length > MAX_SOURCE_BYTES) {
    throw new Error(`File exceeds ${Math.round(MAX_SOURCE_BYTES / (1024 * 1024))} MB text limit.`);
  }

  const clean = rawText.replace(/^\uFEFF/, "").trim();
  if (!clean) {
    throw new Error("Source is empty. Provide i18n JSON, .SRT/.VTT cues, CSV rows, or English text.");
  }

  const lowerName = name.toLowerCase();
  const hint = String(formatHint || "").toLowerCase();

  let format = hint;
  if (!format) {
    if (lowerName.endsWith(".json")) format = "json";
    else if (lowerName.endsWith(".vtt")) format = "vtt";
    else if (lowerName.endsWith(".srt")) format = "srt";
    else if (lowerName.endsWith(".csv")) format = "csv";
    else if (/^WEBVTT(?:\s|$)/i.test(clean)) format = "vtt";
    else if (clean.startsWith("{") || clean.startsWith("[")) format = "json";
    else if (/(?:^|\n)(?:\d{1,2}:)?\d{2}:\d{2}[,.]\d{3}\s*-->\s*/.test(clean)) {
      format = /\d{2}\.\d{3}\s*-->/.test(clean) && !/\d{2},\d{3}\s*-->/.test(clean) ? "vtt" : "srt";
    } else if (lowerName.endsWith(".txt") || lowerName.endsWith(".md")) {
      format = "text";
    } else {
      const firstLine = clean.split(/\r?\n/)[0] || "";
      const csvLines = clean.split(/\r?\n/).filter((l) => l.trim().length > 0);
      if (csvLines.length >= 2 && firstLine.includes(",") && !firstLine.endsWith(".")) {
        const parsedPreview = parseCsvRows(clean);
        if (parsedPreview.length >= 2 && parsedPreview[0].length >= 2) format = "csv";
      }
      if (!format) format = "text";
    }
  }

  if (format === "json") {
    let parsed;
    try {
      parsed = JSON.parse(clean);
    } catch (err) {
      throw new Error(`Invalid JSON syntax: ${err.message}`);
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("i18n JSON must be a plain object mapping keys to English strings.");
    }
    const items = [];
    const walk = (obj, prefix) => {
      for (const [k, v] of Object.entries(obj)) {
        const key = prefix ? `${prefix}.${k}` : k;
        if (typeof v === "string") {
          const text = v.trim();
          if (text) {
            items.push({
              id: `row-${items.length + 1}`,
              key,
              source: text,
              surface: guessSurfaceFromKey(key),
              budgetChars: null,
            });
          }
        } else if (v && typeof v === "object" && !Array.isArray(v)) {
          if (isMetadataLeafObject(v) && v.text.trim()) {
            const budget = Number(v.budget ?? v.maxChars ?? v.max_chars);
            items.push({
              id: `row-${items.length + 1}`,
              key,
              source: v.text.trim(),
              surface: String(v.surface || guessSurfaceFromKey(key)),
              budgetChars: Number.isFinite(budget) && budget > 0 ? Math.round(budget) : null,
            });
          } else {
            walk(v, key);
          }
        }
      }
    };
    walk(parsed, "");
    if (!items.length) {
      throw new Error("JSON contains zero non-empty string values to localize.");
    }
    return { format: "json", items, meta: { totalRows: items.length } };
  }

  if (format === "srt" || format === "vtt") {
    const cues = parseSrtOrVtt(clean, { kind: format });
    if (!cues.length) {
      const sep = format === "vtt" ? "." : ",";
      throw new Error(`No valid ${format.toUpperCase()} timestamp cues found (expected HH:MM:SS${sep}mmm --> ...).`);
    }
    return { format, items: cues, meta: { totalRows: cues.length } };
  }

  if (format === "csv") {
    const rows = parseCsvRows(clean);
    if (rows.length < 2) {
      throw new Error("CSV must include a header row and at least one data row.");
    }
    const headers = rows[0].map((h) => String(h || "").trim());
    const colCount = headers.length;
    const textColIdx = pickCsvTextColumn(headers, rows.slice(1));
    const keyColIdx = headers.findIndex((h) => /^(?:id|key|macro_id|string_id|slug|name)$/i.test(h));
    const surfaceColIdx = headers.findIndex((h) => /^(?:surface|channel|type|context|component)$/i.test(h));
    const budgetColIdx = headers.findIndex((h) => /^(?:max_chars|char_budget|budget|limit)$/i.test(h));

    const items = [];
    for (let r = 1; r < rows.length; r++) {
      const cells = rows[r];
      const text = String(cells[textColIdx] ?? "").trim();
      if (!text) continue;
      const key =
        keyColIdx >= 0 && String(cells[keyColIdx] ?? "").trim()
          ? String(cells[keyColIdx]).trim()
          : `ROW-${items.length + 1}`;
      const surface =
        surfaceColIdx >= 0 && String(cells[surfaceColIdx] ?? "").trim()
          ? String(cells[surfaceColIdx]).trim()
          : "csv-row";
      const rawBudget = budgetColIdx >= 0 ? Number(cells[budgetColIdx]) : Number.NaN;
      items.push({
        id: `row-${items.length + 1}`,
        key,
        source: text,
        surface,
        budgetChars: Number.isFinite(rawBudget) && rawBudget > 0 ? Math.round(rawBudget) : null,
        extraColumns: headers.reduce((acc, h, idx) => {
          if (idx < colCount) acc[h || `col_${idx + 1}`] = String(cells[idx] ?? "");
          return acc;
        }, {}),
      });
    }
    if (!items.length) {
      throw new Error("CSV contains zero non-empty text rows to localize.");
    }
    return {
      format: "csv",
      items,
      meta: { totalRows: items.length, textColumn: headers[textColIdx] || `col_${textColIdx + 1}` },
    };
  }

  const blocks = clean
    .replace(/\r\n/g, "\n")
    .split(/\n{2,}/)
    .map((b) => b.trim())
    .filter(Boolean);
  if (!blocks.length) {
    throw new Error("No localizable text blocks found.");
  }
  const items = blocks.map((block, idx) => ({
    id: `row-${idx + 1}`,
    key: `P${idx + 1}`,
    source: block.replace(/\n+/g, " ").trim(),
    surface: block.length <= 64 ? "heading" : "paragraph",
    budgetChars: null,
  }));
  return { format: "text", items, meta: { totalRows: items.length } };
}

function guessSurfaceFromKey(key) {
  const k = String(key || "").toLowerCase();
  if (/nav|menu|tab/.test(k)) return "nav";
  if (/cta|btn|button|action/.test(k)) return "button";
  if (/toast|banner|alert|status/.test(k)) return "toast";
  if (/modal|dialog/.test(k)) return /title|head/.test(k) ? "modal-title" : "modal-body";
  if (/empty/.test(k)) return "empty";
  return "ui-copy";
}

function pickCsvTextColumn(headers, dataRows) {
  const preferred = /^(?:english_text|english_copy|english|source|text|copy|message|en|body|prompt)$/i;
  const exactIdx = headers.findIndex((h) => preferred.test(h));
  if (exactIdx >= 0) return exactIdx;

  let bestIdx = 0;
  let bestScore = -1;
  for (let c = 0; c < headers.length; c++) {
    let totalLen = 0;
    let nonNumeric = 0;
    for (const r of dataRows) {
      const val = String(r[c] ?? "").trim();
      if (!val) continue;
      if (!/^-?\d+(?:\.\d+)?$/.test(val)) nonNumeric += 1;
      totalLen += val.length;
    }
    const score = nonNumeric * 100 + totalLen;
    if (score > bestScore) {
      bestScore = score;
      bestIdx = c;
    }
  }
  return bestIdx;
}

// ── Sanitized Lossless Exports (JSON, .SRT, .VTT, Formula-Safe CSV, MD) ──────

/**
 * Sanitize subtitle cue body so blank lines cannot split cues and `-->` cannot forge cue headers.
 */
export function sanitizeSrtCueText(text) {
  const lines = String(text ?? "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .split("\n")
    .map((line) => line.replace(/-->/g, "->").trim())
    .filter(Boolean);
  return lines.join("\n") || "[empty]";
}

/**
 * Sanitize WebVTT cue text: collapse blank lines, guard `-->`, and escape &, <, >.
 */
export function sanitizeVttCueText(text) {
  const lines = String(text ?? "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .split("\n")
    .map((line) =>
      line
        .replace(/-->/g, "->")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .trim(),
    )
    .filter(Boolean);
  return lines.join("\n") || "[empty]";
}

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

export function formatLocalizedSrt(rows, langCode) {
  const code = String(langCode || "fr").toLowerCase();
  const blocks = [];
  let idx = 1;
  for (const row of Array.isArray(rows) ? rows : []) {
    const tc = row?.timecodeSrt || `${formatSrtTimestamp(row?.startTs || "00:00:00,000")} --> ${formatSrtTimestamp(row?.endTs || "00:00:03,000")}`;
    const rawText = code === "en" ? row?.source : row?.translations?.[code]?.translation || row?.source || "";
    const body = sanitizeSrtCueText(rawText);
    const num = String(row?.cueNumber || idx).replace(/[\r\n]+/g, " ").trim();
    blocks.push(`${num}\n${tc}\n${body}`);
    idx += 1;
  }
  return blocks.length ? blocks.join("\n\n") + "\n" : "";
}

export function formatLocalizedVtt(rows, langCode) {
  const code = String(langCode || "fr").toLowerCase();
  const blocks = ["WEBVTT"];
  let idx = 1;
  for (const row of Array.isArray(rows) ? rows : []) {
    const tc = row?.timecodeVtt || `${formatVttTimestamp(row?.startTs || "00:00:00.000")} --> ${formatVttTimestamp(row?.endTs || "00:00:03.000")}`;
    const rawText = code === "en" ? row?.source : row?.translations?.[code]?.translation || row?.source || "";
    const body = sanitizeVttCueText(rawText);
    const cueId = String(row?.cueNumber || row?.key || idx).replace(/[\r\n]+/g, " ").replace(/-->/g, "->").trim();
    blocks.push(`${cueId}\n${tc}\n${body}`);
    idx += 1;
  }
  return blocks.join("\n\n") + "\n";
}

/**
 * Formula-injection-safe RFC 4180 CSV cell encoder.
 * Neutralizes leading =, +, -, @, tab, or CR (even after whitespace) with a single quote.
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

export function formatMatrixCsv(rows, langCodes) {
  const langs = normalizeTargetCodes(langCodes);
  const headers = ["key", "surface", "budget_chars", "english_source"];
  for (const code of langs) {
    const upper = code.toUpperCase();
    headers.push(`${upper}_translation`, `${upper}_expansion_pct`, `${upper}_cosine`, `${upper}_placeholders`);
  }
  headers.push("fr_en_back_translation", "back_en_cosine");

  const lines = [headers.map(csvCell).join(",")];
  for (const row of Array.isArray(rows) ? rows : []) {
    const vals = [
      row?.key ?? "",
      row?.surface ?? "",
      row?.budgetChars ?? "",
      row?.source ?? "",
    ];
    for (const code of langs) {
      const cell = row?.translations?.[code];
      const text = cell?.translation ?? "";
      const exp = computeExpansionMetrics(row?.source ?? "", text, row?.budgetChars);
      const ph = checkPlaceholderIntegrity(row?.source ?? "", text);
      const cos = Number.isFinite(cell?.cosine) ? cell.cosine.toFixed(4) : "";
      const phLabel =
        ph.status === "none" ? "none" : ph.status === "ok" ? "preserved" : `missing:${ph.missing.join("|")}`;
      vals.push(text, exp.expansionPct.toFixed(1), cos, phLabel);
    }
    const bt = row?.backTranslation;
    vals.push(
      bt?.translation ?? "",
      Number.isFinite(bt?.cosine) ? bt.cosine.toFixed(4) : "",
    );
    lines.push(vals.map(csvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function computeLocaleStats(rows, langCodes, format = "json") {
  const langs = normalizeTargetCodes(langCodes);
  const list = Array.isArray(rows) ? rows : [];
  return langs.map((code) => {
    const meta = getLanguageMeta(code);
    let expSum = 0;
    let expCount = 0;
    let cosSum = 0;
    let cosCount = 0;
    let overflowCount = 0;
    let placeholderIssues = 0;
    let cpsAlerts = 0;

    for (const row of list) {
      const cell = row?.translations?.[code];
      if (!cell || !cell.translation) continue;
      const exp = computeExpansionMetrics(row.source, cell.translation, row.budgetChars);
      expSum += exp.expansionPct;
      expCount += 1;
      if (exp.overBudget || exp.risk === "overflow") overflowCount += 1;
      const ph = checkPlaceholderIntegrity(row.source, cell.translation);
      if (ph.status === "missing") placeholderIssues += 1;
      if (Number.isFinite(cell.cosine)) {
        cosSum += cell.cosine;
        cosCount += 1;
      }
      if (format === "srt" || format === "vtt") {
        const sub = computeSubtitleMetrics(cell.translation, row.durationSec);
        if (sub.cpsOver || sub.wrapOver) cpsAlerts += 1;
      }
    }

    const meanExpansionPct = expCount ? Math.round((expSum / expCount) * 10) / 10 : 0;
    const meanCosine = cosCount ? Math.round((cosSum / cosCount) * 1000) / 1000 : null;
    const fidelityClass = classifyStudioFidelity(meanCosine);

    return {
      code,
      name: meta.name,
      nativeName: meta.nativeName,
      translatedCount: expCount,
      meanExpansionPct,
      meanCosine,
      fidelityTier: fidelityClass.tier,
      fidelityLabel: fidelityClass.label,
      overflowCount,
      placeholderIssues,
      cpsAlerts,
    };
  });
}

/**
 * Escape Markdown inline syntax and normalize line breaks for QA Audit Markdown cells and prose.
 */
export function escapeMarkdownInline(value) {
  return String(value ?? "")
    .replace(/\r\n|\r|\n/g, " ")
    .replace(/[\\`*_[\]()|<>#]/g, "\\$&");
}

function formatMarkdownInlineCode(value) {
  const clean = String(value ?? "").replace(/\r\n|\r|\n/g, " ");
  let maxRun = 0;
  for (const m of clean.matchAll(/`+/g)) {
    if (m[0].length > maxRun) maxRun = m[0].length;
  }
  const fence = "`".repeat(maxRun + 1);
  const pad = clean.startsWith("`") || clean.endsWith("`") ? " " : "";
  return `${fence}${pad}${clean}${pad}${fence}`;
}

export function formatQaAuditMarkdown({
  sourceTitle = "Localization Project",
  format = "json",
  rows = [],
  langCodes = ALL_TARGET_CODES,
  stageInfo = {},
} = {}) {
  const langs = normalizeTargetCodes(langCodes);
  const stats = computeLocaleStats(rows, langs, format);
  const lines = [
    `# Polyglot Localization QA Audit — ${escapeMarkdownInline(sourceTitle)}`,
    "",
    `- **Format:** \`${format}\` · **Items:** ${rows.length} · **Locales:** ${langs.map((c) => c.toUpperCase()).join(", ")}`,
    `- **Stage 1 Translator:** \`${STAGE1_MODEL_ID}\` (${STAGE1_DTYPE}, ${stageInfo?.stage1?.device || "wasm"})`,
    `- **Stage 2 Fidelity Auditor:** \`${STAGE2_MODEL_ID}\` (${STAGE2_DTYPE}, ${stageInfo?.stage2?.device || "wasm"})`,
    `- **Stage 3 Back-Translator:** \`${STAGE3_MODEL_ID}\` (${stageInfo?.stage3?.ready ? `ready · ${stageInfo.stage3.device || "wasm"}` : "not loaded"})`,
    "",
    "## Locale Summary",
    "",
    "| Locale | Translated | Mean Expansion | Mean MiniLM Cosine | Fidelity Band | Overflows / Alerts | Placeholder Issues |",
    "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
  ];
  for (const s of stats) {
    const expStr = `${s.meanExpansionPct >= 0 ? "+" : ""}${s.meanExpansionPct.toFixed(1)}%`;
    const cosStr = s.meanCosine !== null ? s.meanCosine.toFixed(3) : "–";
    const alerts = s.overflowCount + s.cpsAlerts;
    lines.push(
      `| ${s.code.toUpperCase()} (${escapeMarkdownInline(s.name)}) | ${s.translatedCount}/${rows.length} | ${expStr} | ${cosStr} | ${s.fidelityLabel} | ${alerts} | ${s.placeholderIssues} |`,
    );
  }
  lines.push("", "## Item Matrix", "");
  for (const row of rows) {
    lines.push(`### ${formatMarkdownInlineCode(row.key)}`, "", `- **EN:** ${escapeMarkdownInline(row.source)}`);
    for (const code of langs) {
      const cell = row?.translations?.[code];
      if (!cell?.translation) continue;
      const exp = computeExpansionMetrics(row.source, cell.translation, row.budgetChars);
      const cos = Number.isFinite(cell.cosine) ? cell.cosine.toFixed(3) : "–";
      const ph = checkPlaceholderIntegrity(row.source, cell.translation);
      const phNote = ph.status === "missing" ? ` · Missing placeholders: ${escapeMarkdownInline(ph.missing.join(", "))}` : "";
      lines.push(
        `- **${code.toUpperCase()}:** ${escapeMarkdownInline(cell.translation)} _(${exp.expansionPct >= 0 ? "+" : ""}${exp.expansionPct.toFixed(1)}% · cos ${cos}${phNote})_`,
      );
    }
    if (row?.backTranslation?.translation) {
      const btCos = Number.isFinite(row.backTranslation.cosine)
        ? ` · cos ${row.backTranslation.cosine.toFixed(3)}`
        : "";
      lines.push(`- **FR→EN Back-Translation:** ${escapeMarkdownInline(row.backTranslation.translation)}${btCos}`);
    }
    lines.push("");
  }
  return lines.join("\n");
}

// ── Word-Level Diff for Stage 3 EN <-> FR->EN Round-Trip Verification ────────

function tokenizeWordsForDiff(text) {
  return String(text ?? "")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

/**
 * Compute LCS word-level diff between original English and FR→EN back-translated English.
 */
export function computeWordDiff(originalText, backText) {
  const a = tokenizeWordsForDiff(originalText);
  const b = tokenizeWordsForDiff(backText);
  const norm = (w) => w.toLowerCase().replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");
  const m = a.length;
  const n = b.length;
  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));

  for (let i = m - 1; i >= 0; i--) {
    const ai = norm(a[i]);
    for (let j = n - 1; j >= 0; j--) {
      if (ai && ai === norm(b[j])) dp[i][j] = dp[i + 1][j + 1] + 1;
      else dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }

  const tokens = [];
  let i = 0;
  let j = 0;
  let matched = 0;
  while (i < m && j < n) {
    if (norm(a[i]) && norm(a[i]) === norm(b[j])) {
      tokens.push({ kind: "same", text: b[j] });
      matched += 1;
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      tokens.push({ kind: "del", text: a[i] });
      i += 1;
    } else {
      tokens.push({ kind: "add", text: b[j] });
      j += 1;
    }
  }
  while (i < m) {
    tokens.push({ kind: "del", text: a[i] });
    i += 1;
  }
  while (j < n) {
    tokens.push({ kind: "add", text: b[j] });
    j += 1;
  }

  const union = m + n - matched;
  const jaccard = union > 0 ? Math.round((matched / union) * 1000) / 1000 : 1;
  return { tokens, matched, origWords: m, backWords: n, jaccard };
}
