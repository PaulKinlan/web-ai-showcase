// Pure core logic, multilingual presets, calibration/entropy math, template localization,
// ragged-safe CSV/JSON/MD/TXT upload parsers, OWASP formula-safe CSV/JSON/Markdown exports,
// and Stage 2 Multilingual Sentiment Priority Matrix helpers for:
// MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
// -> Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (MIT, WASM q8).
// Zero DOM dependencies — shared across worker.js, all 5 routes, and Node tests.

export const MODEL_ID = "Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7";
export const UPSTREAM_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7";
export const BASE_ENCODER = "microsoft/mdeberta-v3-base";
export const MODEL_TASK = "zero-shot-classification";
export const WASM_DTYPE = "q8";
export const WASM_ONNX_BYTES = 338_679_132; // onnx/model_quantized.onnx (?blobs=true)
export const WASM_TOKENIZER_BYTES = 16_316_151; // tokenizer.json (251k SentencePiece)
export const WASM_CONFIG_BYTES = 1_553; // config.json (1061) + tokenizer_config.json (492)
export const WASM_TOTAL_BYTES = WASM_ONNX_BYTES + WASM_TOKENIZER_BYTES + WASM_CONFIG_BYTES; // 354,996,836 B
export const WASM_ONNX_SIZE_MB = 338.68;
export const WASM_SIZE_MB = 355.0;
export const LICENSE_SPDX = "MIT";
export const MAX_POSITION_EMBEDDINGS = 512;
export const VOCAB_SIZE = 251_000;
export const TRAINING_PAIRS = 2_730_000;
export const TRAINING_LANGUAGES = 27;
export const PRETRAIN_LANGUAGES = 100;
export const PIPELINE_DEFAULT_TEMPLATE = "This example is {}.";
export const DEFAULT_HYPOTHESIS_TEMPLATE = "This text is about {}.";

// Stage 2 Multi-Model metadata (reuses ../distilbert-base-multilingual-cased-sentiments-student/worker.js)
export const STAGE2_MODEL_ID = "Xenova/distilbert-base-multilingual-cased-sentiments-student";
export const STAGE2_UPSTREAM_ID = "lxyuan/distilbert-base-multilingual-cased-sentiments-student";
export const STAGE2_TASK = "text-classification";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 135.95;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_PACK_SIZE_MB = 491.0;

export const DEFAULT_ID2LABEL = Object.freeze({
  0: "entailment",
  1: "neutral",
  2: "contradiction",
});

export function countNonFinite(values) {
  let count = 0;
  for (let i = 0; i < (values?.length ?? 0); i++) {
    if (!Number.isFinite(Number(values[i]))) count += 1;
  }
  return count;
}

export function softmax(values) {
  const arr = Array.from(values || [], Number);
  if (!arr.length) return [];
  let max = -Infinity;
  for (const v of arr) {
    if (Number.isFinite(v) && v > max) max = v;
  }
  if (!Number.isFinite(max)) return arr.map(() => 0);
  const exps = arr.map((v) => (Number.isFinite(v) ? Math.exp(v - max) : 0));
  const sum = exps.reduce((a, b) => a + b, 0);
  if (!Number.isFinite(sum) || sum <= 0) return arr.map(() => 0);
  return exps.map((e) => e / sum);
}

/**
 * Parse comma- or newline-separated candidate labels (Unicode-aware, preserves script casing
 * while removing case-insensitive duplicates).
 */
export function parseCandidateLabels(raw) {
  const seen = new Set();
  const out = [];
  for (const part of String(raw ?? "").split(/[,\n،、]+/)) {
    const label = part.trim();
    if (!label) continue;
    const key = label.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(label);
  }
  return out;
}

/**
 * Build a hypothesis string from template + label matching Transformers.js `{}` substitution.
 */
export function buildHypothesis(template, label) {
  const tpl = String(template || DEFAULT_HYPOTHESIS_TEMPLATE).trim() || DEFAULT_HYPOTHESIS_TEMPLATE;
  const cleanLabel = String(label ?? "").trim();
  if (tpl.includes("{}")) return tpl.replace("{}", cleanLabel);
  return `${tpl} ${cleanLabel}`.trim();
}

/**
 * Resolve dynamic NLI class indices from model config `id2label` so entailment/neutral/contradiction
 * never rely on hardcoded index assumptions across checkpoints.
 */
export function resolveNliClassIndices(id2label = DEFAULT_ID2LABEL) {
  const entries = Object.entries(
    id2label && typeof id2label === "object" ? id2label : DEFAULT_ID2LABEL,
  )
    .map(([k, v]) => [Number(k), String(v).toLowerCase()])
    .filter(([k]) => Number.isFinite(k))
    .sort((a, b) => a[0] - b[0]);

  const classNames = entries.length
    ? entries.map(([, name]) => name)
    : ["entailment", "neutral", "contradiction"];

  const findIdx = (needle, fallback) => {
    const idx = classNames.findIndex((n) => n.includes(needle));
    return idx >= 0 ? idx : fallback;
  };

  const entailmentIdx = findIdx("entail", 0);
  const contradictionIdx = findIdx(
    "contra",
    findIdx("not_entail", Math.min(2, classNames.length - 1)),
  );
  const neutralIdx = findIdx(
    "neutr",
    [0, 1, 2].find((i) => i !== entailmentIdx && i !== contradictionIdx && i < classNames.length) ??
      1,
  );

  return {
    classNames,
    entailmentIdx,
    neutralIdx,
    contradictionIdx,
  };
}

/**
 * Compute exact ZeroShotClassificationPipeline-equivalent label scores and 3-way NLI distributions
 * from raw per-hypothesis logit arrays.
 *
 * - multiLabel === true (or 1 label): softmax([contradictionLogit, entailmentLogit])[1] per label.
 * - multiLabel === false (2+ labels): softmax(all entailmentLogits) across candidate labels.
 */
export function scoreFromNliLogits(nliRows, id2label = DEFAULT_ID2LABEL, multiLabel = false) {
  const rows = Array.isArray(nliRows) ? nliRows : [];
  const { classNames, entailmentIdx, neutralIdx, contradictionIdx } = resolveNliClassIndices(
    id2label,
  );
  const softmaxEach = Boolean(multiLabel) || rows.length <= 1;

  let nanCount = 0;
  const rawEntails = [];
  const enriched = rows.map((row) => {
    const logits = Array.from(row?.logits || [], Number);
    nanCount += countNonFinite(logits);
    const probs = softmax(logits);
    const entailLogit = Number.isFinite(logits[entailmentIdx]) ? logits[entailmentIdx] : 0;
    const neutralLogit = Number.isFinite(logits[neutralIdx]) ? logits[neutralIdx] : 0;
    const contraLogit = Number.isFinite(logits[contradictionIdx]) ? logits[contradictionIdx] : 0;

    if (softmaxEach) {
      rawEntails.push([contraLogit, entailLogit]);
    } else {
      rawEntails.push(entailLogit);
    }

    return {
      label: String(row?.label ?? ""),
      hypothesis: String(row?.hypothesis ?? ""),
      logits,
      probs,
      entailmentProb: probs[entailmentIdx] ?? 0,
      neutralProb: probs[neutralIdx] ?? 0,
      contradictionProb: probs[contradictionIdx] ?? 0,
      entailMinusContra: entailLogit - contraLogit,
      tokenCount: Number(row?.tokenCount ?? 0),
      usedTokens: Number(row?.usedTokens ?? 0),
      truncated: Boolean(row?.truncated),
    };
  });

  const labelScores = softmaxEach
    ? rawEntails.map((pair) => softmax(pair)[1] ?? 0)
    : softmax(rawEntails);

  const scored = enriched
    .map((item, idx) => ({
      label: item.label,
      score: labelScores[idx] ?? 0,
      entailmentProb: item.entailmentProb,
      neutralProb: item.neutralProb,
      contradictionProb: item.contradictionProb,
      entailMinusContra: item.entailMinusContra,
      logits: item.logits,
      probs: item.probs,
      hypothesis: item.hypothesis,
      tokenCount: item.tokenCount,
      usedTokens: item.usedTokens,
      truncated: item.truncated,
    }))
    .sort((a, b) => b.score - a.score);

  const nliByLabel = new Map(enriched.map((item) => [item.label, item]));
  const nli = scored.map((s) => nliByLabel.get(s.label));

  return {
    scored,
    nli,
    classNames,
    indices: { entailmentIdx, neutralIdx, contradictionIdx },
    nanCount,
    multiLabel: Boolean(multiLabel),
  };
}

/**
 * Compute Shannon entropy in bits over a score distribution (normalizes positive scores when
 * multi-label independent probabilities are passed).
 */
export function shannonEntropy(scores) {
  const list = Array.from(scores || [], Number).filter((v) => Number.isFinite(v) && v >= 0);
  if (list.length <= 1) return { bits: 0, maxBits: 0, normalized: 0 };
  const sum = list.reduce((a, b) => a + b, 0);
  const maxBits = Math.log2(list.length);
  if (sum <= 0) return { bits: maxBits, maxBits, normalized: 1 };
  let bits = 0;
  for (const v of list) {
    const p = v / sum;
    if (p > 0) bits -= p * Math.log2(p);
  }
  return {
    bits,
    maxBits,
    normalized: maxBits > 0 ? Math.min(1, Math.max(0, bits / maxBits)) : 0,
  };
}

/**
 * Summarize top-1 vs top-2 margin, peak entailment, and calibration band for NLI diagnostics.
 */
export function calibrationConfidenceMetrics(scored = []) {
  const list = Array.isArray(scored) ? scored : [];
  if (!list.length) {
    return {
      top1: 0,
      top2: 0,
      margin: 0,
      maxEntailment: 0,
      maxContradiction: 0,
      band: "none",
    };
  }
  const top1 = Number(list[0]?.score ?? 0);
  const top2 = Number(list[1]?.score ?? 0);
  const margin = list.length > 1 ? top1 - top2 : top1;
  const maxEntailment = list.reduce((m, r) => Math.max(m, Number(r?.entailmentProb ?? 0)), 0);
  const maxContradiction = list.reduce(
    (m, r) => Math.max(m, Number(r?.contradictionProb ?? 0)),
    0,
  );
  const band = margin >= 0.25 && top1 >= 0.55
    ? "decisive"
    : margin >= 0.1
    ? "moderate"
    : "uncertain";
  return { top1, top2, margin, maxEntailment, maxContradiction, band };
}

/**
 * Detect dominant Unicode script family for multilingual telemetry.
 */
export function detectScriptFamily(text) {
  const s = String(text ?? "");
  const counts = {
    Arabic: (s.match(/[\u0600-\u06FF]/g) || []).length,
    CJK: (s.match(/[\u3040-\u30FF\u4E00-\u9FFF]/g) || []).length,
    Hangul: (s.match(/[\uAC00-\uD7AF]/g) || []).length,
    Devanagari: (s.match(/[\u0900-\u097F]/g) || []).length,
    Cyrillic: (s.match(/[\u0400-\u04FF]/g) || []).length,
    Latin: (s.match(/[A-Za-z\u00C0-\u024F]/g) || []).length,
  };
  const nonZero = Object.entries(counts).filter(([, c]) => c > 0).sort((a, b) => b[1] - a[1]);
  if (!nonZero.length) return "Neutral";
  if (nonZero.length >= 2 && nonZero[1][1] >= 2 && nonZero[1][1] / nonZero[0][1] >= 0.2) {
    return `Mixed (${nonZero[0][0]}+${nonZero[1][0]})`;
  }
  return nonZero[0][0];
}

/**
 * Summarize hypothesis_template localization impact across multiple template variants on the same text.
 */
export function summarizeTemplateLocalization(runs) {
  const list = Array.isArray(runs) ? runs.filter((r) => r?.scored?.length) : [];
  if (!list.length) {
    return {
      winners: [],
      uniqueWinners: 0,
      consensusPct: 0,
      maxTopSpread: 0,
      flipped: false,
      enVsNativeDelta: 0,
    };
  }
  const winners = list.map((r) => r.scored[0].label);
  const counts = new Map();
  for (const w of winners) counts.set(w, (counts.get(w) || 0) + 1);
  const maxVotes = Math.max(...counts.values());
  const topScores = list.map((r) => r.scored[0].score);
  const maxTopSpread = Math.max(...topScores) - Math.min(...topScores);
  const enRun = list.find((r) => r.kind === "english");
  const nativeRun = list.find((r) => r.kind === "native");
  const enVsNativeDelta = enRun && nativeRun
    ? (nativeRun.scored[0]?.score ?? 0) - (enRun.scored[0]?.score ?? 0)
    : 0;
  return {
    winners,
    uniqueWinners: counts.size,
    consensusPct: Math.round((maxVotes / list.length) * 100),
    maxTopSpread,
    flipped: counts.size > 1,
    enVsNativeDelta,
  };
}

// ── OWASP Formula-Safe RFC 4180 CSV + Provenance JSON + Markdown Export ──────

const FORMULA_PREFIX_RE = /^[ \t\r\n]*[=+\-@\t\r]/;

export function escapeCsvCell(value) {
  let s = value == null ? "" : String(value);
  if (FORMULA_PREFIX_RE.test(s)) {
    s = "'" + s;
  }
  if (s.includes('"') || s.includes(",") || s.includes("\n") || s.includes("\r")) {
    return '"' + s.replaceAll('"', '""') + '"';
  }
  return s;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = `${cols.map(escapeCsvCell).join(",")}\r\n`;
  if (!Array.isArray(rows) || !rows.length) return header;
  const body = rows
    .map((row) => cols.map((col) => escapeCsvCell(row?.[col] ?? "")).join(","))
    .join("\r\n");
  return `${header}${body}\r\n`;
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: MODEL_ID,
      baseEncoder: BASE_ENCODER,
      task: MODEL_TASK,
      license: LICENSE_SPDX,
      dtype: WASM_DTYPE,
      sizeMB: WASM_SIZE_MB,
      exportedAt: new Date().toISOString(),
      ...(payload && typeof payload === "object" ? payload : {}),
    },
    null,
    2,
  );
}

function escapeMdCell(value) {
  return String(value ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ").trim();
}

export function formatExportMarkdown(title, metaLines = [], columns = [], rows = []) {
  const lines = [
    "# " + (title || "mDeBERTa-v3 Multilingual XNLI Export"),
    "",
    "- **Upstream model:** `" + UPSTREAM_MODEL + "`",
    "- **ONNX artifact:** `" + MODEL_ID + "` (" + WASM_DTYPE + ", " + WASM_SIZE_MB + " MB WASM, " +
    LICENSE_SPDX + ")",
    ...metaLines.map((line) => `- ${line}`),
    "",
  ];
  if (columns.length) {
    lines.push(`| ${columns.map(escapeMdCell).join(" | ")} |`);
    lines.push(`| ${columns.map(() => "---").join(" | ")} |`);
    for (const row of rows) {
      lines.push(`| ${columns.map((c) => escapeMdCell(row?.[c] ?? "")).join(" | ")} |`);
    }
    lines.push("");
  }
  return lines.join("\n");
}

// ── RFC 4180 Ragged-Safe CSV + Document Upload Parsers ───────────────────────

export function parseRaggedCsv(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\r") {
      if (src[i + 1] === "\n") i += 1;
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

  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((r) => r.some((cell) => cell.trim() !== ""));
}

const TEXT_COL_CANDIDATES = [
  "text",
  "body",
  "message",
  "comment",
  "ticket",
  "premise",
  "content",
  "description",
  "clause",
  "prompt",
];
const TITLE_COL_CANDIDATES = ["title", "subject", "summary", "headline", "name", "lang"];
const ID_COL_CANDIDATES = ["id", "ticket_id", "row_id", "key"];

function pickCsvColumn(headers, candidates) {
  const lower = headers.map((h) => h.trim().toLowerCase());
  for (const cand of candidates) {
    const idx = lower.indexOf(cand);
    if (idx >= 0) return idx;
  }
  return -1;
}

export function parseUploadedDocuments(
  rawText,
  filename = "upload.txt",
  { splitBlocks = false } = {},
) {
  const ext = String(filename || "").split(".").pop().toLowerCase();
  const clean = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!clean) throw new Error(`File "${filename}" is empty.`);

  if (ext === "csv") {
    const rows = parseRaggedCsv(clean);
    if (rows.length < 2) {
      return rows.map((r, i) => ({
        id: `CSV-${i + 1}`,
        lang: "AUTO",
        title: filename,
        text: r.map((c) => c.trim()).filter(Boolean).join(" — "),
      })).filter((d) => d.text);
    }
    const headers = rows[0];
    const textIdx = pickCsvColumn(headers, TEXT_COL_CANDIDATES);
    const titleIdx = pickCsvColumn(headers, TITLE_COL_CANDIDATES);
    const idIdx = pickCsvColumn(headers, ID_COL_CANDIDATES);

    const out = [];
    for (let r = 1; r < rows.length; r++) {
      const cells = rows[r];
      let textVal = textIdx >= 0 ? String(cells[textIdx] ?? "").trim() : "";
      if (!textVal) {
        const fallback = cells
          .filter((_, ci) => ci !== idIdx)
          .map((c) => c.trim())
          .filter(Boolean);
        textVal = fallback.join(" — ");
      }
      if (!textVal) continue;
      out.push({
        id: idIdx >= 0 && cells[idIdx]?.trim() ? cells[idIdx].trim() : `ROW-${r}`,
        lang: detectScriptFamily(textVal),
        title: titleIdx >= 0 && cells[titleIdx]?.trim() ? cells[titleIdx].trim() : `Row ${r}`,
        text: textVal,
      });
    }
    if (!out.length) throw new Error(`No non-empty rows found in "${filename}".`);
    return out;
  }

  if (ext === "json") {
    let parsed;
    try {
      parsed = JSON.parse(clean);
    } catch (err) {
      throw new Error(`Invalid JSON in "${filename}": ${err.message}`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.records)
      ? parsed.records
      : Array.isArray(parsed?.items)
      ? parsed.items
      : [parsed];
    const out = [];
    list.forEach((item, idx) => {
      if (typeof item === "string" && item.trim()) {
        out.push({
          id: `JSON-${idx + 1}`,
          lang: detectScriptFamily(item),
          title: filename,
          text: item.trim(),
        });
      } else if (item && typeof item === "object") {
        const textVal = String(
          item.text ?? item.body ?? item.message ?? item.premise ?? item.content ?? "",
        ).trim();
        if (!textVal) return;
        out.push({
          id: String(item.id ?? `JSON-${idx + 1}`),
          lang: String(item.lang || detectScriptFamily(textVal)),
          title: String(item.title ?? item.subject ?? filename),
          text: textVal,
        });
      }
    });
    if (!out.length) throw new Error(`No text fields found in "${filename}".`);
    return out;
  }

  if (ext === "md" || ext === "markdown") {
    const sections = clean.split(/\n(?=#+\s)/g).map((s) => s.trim()).filter(Boolean);
    if (sections.length > 1) {
      return sections.map((sec, idx) => {
        const lines = sec.split(/\r?\n/);
        const heading = lines[0].replace(/^#+\s*/, "").trim();
        const body = lines.slice(1).join(" ").trim() || heading;
        return {
          id: `SEC-${idx + 1}`,
          lang: detectScriptFamily(body),
          title: heading || `Section ${idx + 1}`,
          text: body,
        };
      });
    }
  }

  if (splitBlocks) {
    const blocks = clean.split(/\r?\n\s*\r?\n+/).map((b) => b.trim()).filter(Boolean);
    if (blocks.length > 1) {
      return blocks.map((b, idx) => ({
        id: `TXT-${idx + 1}`,
        lang: detectScriptFamily(b),
        title: `${filename} #${idx + 1}`,
        text: b,
      }));
    }
  }

  return [{
    id: filename.replace(/\.[^.]+$/, "") || "DOC-1",
    lang: detectScriptFamily(clean),
    title: filename,
    text: clean,
  }];
}

// ── Grounded 10+ Language Presets across Latin, CJK, Arabic, Devanagari, Cyrillic, Hangul ──

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "de-privacy",
    lang: "DE",
    label: "DE · Datenschutz",
    text:
      "Die neue Datenschutzverordnung verpflichtet Unternehmen, Nutzerdaten nach dreißig Tagen automatisch zu löschen.",
    labels: "data privacy & regulation, sports results, travel booking, entertainment news",
    template: "This text is about {}.",
    multiLabel: false,
  },
  {
    id: "ja-bug",
    lang: "JA",
    label: "JA · 決済障害",
    text: "新しいソフトウェアのアップデート後、決済ページが読み込めなくなりました。",
    labels: "technical software bug, checkout & payment issue, positive product review, sports",
    template: "This text is about {}.",
    multiLabel: true,
  },
  {
    id: "ar-payment",
    lang: "AR",
    label: "AR · الدفع",
    text: "تواجه بوابة الدفع خطأً متكرراً عند إتمام الطلب عبر البطاقة الائتمانية.",
    labels: "payment processing issue, shipping delay, account security, sports news",
    template: "This text is about {}.",
    multiLabel: false,
  },
  {
    id: "es-multi",
    lang: "ES",
    label: "ES · Reseña mixta",
    text:
      "El nuevo teléfono tiene una cámara increíble, pero la batería dura muy poco y se calienta.",
    labels: "smartphone hardware, battery complaint, photography praise, cooking recipe",
    template: "This text is about {}.",
    multiLabel: true,
  },
  {
    id: "zh-refund",
    lang: "ZH",
    label: "ZH · 退款申请",
    text: "我上周取消了年度订阅，但系统今天仍然扣除了续费金额，请帮我办理退款。",
    labels: "billing & refund request, shipping tracking, software feature request, travel",
    template: "This text is about {}.",
    multiLabel: false,
  },
  {
    id: "hi-app",
    lang: "HI",
    label: "HI · लॉगिन समस्या",
    text: "पासवर्ड रीसेट करने के बाद भी दो-चरणीय सत्यापन कोड मेरे फ़ोन पर नहीं आ रहा है।",
    labels: "authentication & login issue, delivery delay, pricing feedback, entertainment",
    template: "This text is about {}.",
    multiLabel: false,
  },
  {
    id: "fr-transit",
    lang: "FR",
    label: "FR · Transport",
    text:
      "Le train de 18h30 à destination de Lyon est retardé de quarante minutes en raison d'un incident de signalisation.",
    labels: "public transit delay, financial earnings, culinary recipe, cybersecurity",
    template: "This text is about {}.",
    multiLabel: false,
  },
  {
    id: "ru-sec",
    lang: "RU",
    label: "RU · Безопасность",
    text:
      "Мы обнаружили попытку входа в вашу учётную запись с нового устройства и временно заблокировали доступ.",
    labels: "account security alert, product discount, weather forecast, sports tournament",
    template: "This text is about {}.",
    multiLabel: false,
  },
  {
    id: "ko-ship",
    lang: "KO",
    label: "KO · 배송 지연",
    text: "지난주 월요일에 주문한 노트북이 아직도 배송 준비 중 상태에 머물러 있습니다.",
    labels: "shipping & delivery delay, software crash, refund approved, music festival",
    template: "This text is about {}.",
    multiLabel: false,
  },
  {
    id: "en-climate",
    lang: "EN",
    label: "EN · Renewable grid",
    text:
      "Utility-scale lithium-iron-phosphate batteries cut peak evening gas turbine dispatch by 38% across the regional grid.",
    labels: "clean energy & grid storage, consumer banking, movie review, food safety",
    template: "This text is about {}.",
    multiLabel: false,
  },
]);

export const BASICS_LOCALIZATION_SCENARIOS = Object.freeze([
  {
    id: "en-topic",
    lang: "EN",
    name: "English",
    text: "The cloud database migration cut query latency by half without any customer downtime.",
    labels: "software infrastructure, sports results, culinary arts, retail fashion",
    enTemplate: "This text is about {}.",
    nativeTemplate: "This passage discusses {}.",
    nativeLabel: "Alt EN framing",
    expected: "software infrastructure",
  },
  {
    id: "de-privacy",
    lang: "DE",
    name: "Deutsch",
    text:
      "Die neue Datenschutzverordnung verpflichtet Firmen, Nutzerdaten nach 30 Tagen zu löschen.",
    labels: "Datenschutz, Sport, Unterhaltung, Wetter",
    enTemplate: "This text is about {}.",
    nativeTemplate: "Dieser Text handelt von {}.",
    nativeLabel: "German native template",
    expected: "Datenschutz",
  },
  {
    id: "fr-transit",
    lang: "FR",
    name: "Français",
    text: "Le train à grande vitesse pour Lyon accuse un retard de quarante minutes.",
    labels: "transport ferroviaire, finance, cuisine, sport",
    enTemplate: "This text is about {}.",
    nativeTemplate: "Ce texte porte sur {}.",
    nativeLabel: "French native template",
    expected: "transport ferroviaire",
  },
  {
    id: "es-billing",
    lang: "ES",
    name: "Español",
    text: "Me cobraron dos veces la suscripción mensual en mi tarjeta de crédito.",
    labels: "facturación y pagos, deportes, música, turismo",
    enTemplate: "This text is about {}.",
    nativeTemplate: "Este texto trata sobre {}.",
    nativeLabel: "Spanish native template",
    expected: "facturación y pagos",
  },
  {
    id: "pt-health",
    lang: "PT",
    name: "Português",
    text:
      "A vacinação gratuita contra a gripe começa na próxima segunda-feira nos postos municipais.",
    labels: "saúde pública, futebol, economia, cinema",
    enTemplate: "This text is about {}.",
    nativeTemplate: "Este texto trata de {}.",
    nativeLabel: "Portuguese native template",
    expected: "saúde pública",
  },
  {
    id: "ja-bug",
    lang: "JA",
    name: "日本語",
    text: "最新のアップデート後、決済画面がフリーズして注文を完了できません。",
    labels: "ソフトウェアの不具合, スポーツニュース, 料理レシピ, 旅行案内",
    enTemplate: "This text is about {}.",
    nativeTemplate: "この文章は{}に関するものです。",
    nativeLabel: "Japanese native template",
    expected: "ソフトウェアの不具合",
  },
  {
    id: "zh-energy",
    lang: "ZH",
    name: "中文",
    text: "新的太阳能发电站每年可为十万户家庭提供清洁电力。",
    labels: "清洁能源, 体育赛事, 美食烹饪, 电影评论",
    enTemplate: "This text is about {}.",
    nativeTemplate: "这段文字的内容是关于{}。",
    nativeLabel: "Chinese native template",
    expected: "清洁能源",
  },
  {
    id: "ar-security",
    lang: "AR",
    name: "العربية",
    text: "تم رصد محاولة تسجيل دخول مشبوهة من جهاز غير معروف إلى حسابك المصرفي.",
    labels: "أمن الحسابات, الرياضة, السياحة, الطهي",
    enTemplate: "This text is about {}.",
    nativeTemplate: "يتحدث هذا النص عن {}.",
    nativeLabel: "Arabic native template",
    expected: "أمن الحسابات",
  },
  {
    id: "hi-delivery",
    lang: "HI",
    name: "हिन्दी",
    text: "मेरा पार्सल पिछले पांच दिनों से कूरियर गोदाम में रुका हुआ है और अभी तक डिलीवर नहीं हुआ।",
    labels: "डिलीवरी में देरी, क्रिकेट समाचार, फिल्म समीक्षा, मौसम",
    enTemplate: "This text is about {}.",
    nativeTemplate: "यह पाठ {} के बारे में है।",
    nativeLabel: "Hindi native template",
    expected: "डिलीवरी में देरी",
  },
  {
    id: "ru-finance",
    lang: "RU",
    name: "Русский",
    text: "Центральный банк сохранил ключевую ставку на прежнем уровне по итогам заседания.",
    labels: "экономика и финансы, футбол, кулинария, театр",
    enTemplate: "This text is about {}.",
    nativeTemplate: "Этот текст о {}.",
    nativeLabel: "Russian native template",
    expected: "экономика и финансы",
  },
  {
    id: "ko-support",
    lang: "KO",
    name: "한국어",
    text: "비밀번호 재설정 링크가 만료되어 계정에 로그인할 수 없습니다.",
    labels: "계정 로그인 문제, 스포츠 경기, 요리법, 음악 공연",
    enTemplate: "This text is about {}.",
    nativeTemplate: "이 글은 {}에 관한 것입니다.",
    nativeLabel: "Korean native template",
    expected: "계정 로그인 문제",
  },
]);

export const PRACTICAL_LABELS =
  "billing & refund, technical outage, account security & abuse, shipping & logistics, privacy & compliance, feature feedback";

export const PRACTICAL_QUEUE = Object.freeze([
  {
    id: "TKT-EN-01",
    lang: "EN",
    title: "Duplicate Stripe invoice",
    text:
      "We were charged twice for our team seat renewal on May 2 and need an immediate refund for the duplicate invoice.",
  },
  {
    id: "TKT-ES-02",
    lang: "ES",
    title: "Error 502 en API",
    text:
      "Desde hace veinte minutos la API de producción devuelve errores 502 en todos los endpoints de Europa.",
  },
  {
    id: "TKT-FR-03",
    lang: "FR",
    title: "Suppression RGPD",
    text:
      "Conformément à l'article 17 du RGPD, merci de supprimer l'ensemble de mes données personnelles sous 30 jours.",
  },
  {
    id: "TKT-DE-04",
    lang: "DE",
    title: "Verdächtiger Login",
    text:
      "Jemand hat sich um 03:14 Uhr aus einem unbekannten Land in mein Konto eingeloggt und meine E-Mail geändert.",
  },
  {
    id: "TKT-JA-05",
    lang: "JA",
    title: "配送追跡が停止",
    text: "先週発送されたはずの荷物の追跡番号が4日間ずっと更新されていません。",
  },
  {
    id: "TKT-ZH-06",
    lang: "ZH",
    title: "导出功能建议",
    text: "希望在报表页面增加一键导出 Markdown 摘要和筛选标签的功能，这样团队周报会方便很多。",
  },
  {
    id: "TKT-AR-07",
    lang: "AR",
    title: "رسالة احتيالية",
    text: "وصلني رابط مشبوه يطلب كلمة المرور الخاصة بحسابي باسم فريق الدعم، أرجو حظر المرسل فوراً.",
  },
  {
    id: "TKT-HI-08",
    lang: "HI",
    title: "पेमेंट कट गया",
    text: "मेरे बैंक खाते से पैसे कट गए हैं लेकिन ऑर्डर अभी भी असफल दिखा रहा है, कृपया रिफंड करें।",
  },
  {
    id: "TKT-RU-09",
    lang: "RU",
    title: "Сбой мобильного приложения",
    text: "После вчерашнего обновления приложение закрывается сразу при открытии настроек профиля.",
  },
  {
    id: "TKT-KO-10",
    lang: "KO",
    title: "다크 모드 개선 요청",
    text: "표의 대비를 조금 더 높여 주시면 야간 작업 시 가독성이 훨씬 좋아질 것 같습니다.",
  },
]);

export const WILD_STRESS_PROBES = Object.freeze([
  {
    id: "cross-lingual-swap",
    category: "Cross-lingual premise ↔ label swap",
    premise: "新しいソフトウェアのアップデート後、決済ページが読み込めなくなりました。",
    labels: ["technical software failure", "sports match", "cooking recipe"],
    template: "This text is about {}.",
    multiLabel: false,
    expected: "technical software failure",
    note: "Japanese premise scored purely against English candidate labels without translation.",
  },
  {
    id: "negation-reversal",
    category: "Multilingual negation reversal",
    premise:
      "Das Produkt war keineswegs billig, und der Kundenservice hat das Problem überhaupt nicht gelöst.",
    labels: ["customer dissatisfaction", "budget bargain praise", "resolved support ticket"],
    template: "This text expresses {}.",
    multiLabel: false,
    expected: "customer dissatisfaction",
    note:
      "German double/strong negation ('keineswegs billig', 'überhaupt nicht gelöst') must reject praise.",
  },
  {
    id: "numeric-contradiction",
    category: "Numeric contradiction",
    premise:
      "All production backups run strictly every 12 hours, and retention never exceeds 14 days.",
    labels: [
      "backups retained for 14 days maximum",
      "backups stored for 90 days",
      "daily backup skipped on weekends",
    ],
    template: "This policy states that {}.",
    multiLabel: false,
    expected: "backups retained for 14 days maximum",
    note: "Tests quantitative boundary discrimination (14 days vs contradictory 90 days).",
  },
  {
    id: "code-switching",
    category: "Mixed-script code-switching",
    premise:
      "El deploy de Kubernetes falló con OOMKilled en us-east después del PR #482, please rollback ya!",
    labels: ["cloud deployment incident", "financial audit", "restaurant review"],
    template: "This message reports {}.",
    multiLabel: false,
    expected: "cloud deployment incident",
    note: "Spanglish + English DevOps jargon ('deploy', 'OOMKilled', 'rollback') in one utterance.",
  },
  {
    id: "ambiguous-short-labels",
    category: "Ambiguous short labels vs descriptive",
    premise: "The flight from Zurich to Tokyo was delayed by four hours due to dense fog.",
    labels: ["travel", "flight", "weather", "delay"],
    template: "This event involves {}.",
    multiLabel: true,
    expected: "delay",
    note:
      "Overlapping short nouns under multi-label mode: model should entail multiple facets simultaneously.",
  },
  {
    id: "template-sensitivity",
    category: "Hypothesis template sensitivity",
    premise: "La batterie tient deux jours entiers, même avec le GPS activé.",
    labels: ["satisfaction client", "panne matérielle", "facturation"],
    template: "L'auteur exprime {}.",
    multiLabel: false,
    expected: "satisfaction client",
    note:
      "French affective template ('L'auteur exprime {}') sharpens entailment over generic topic framing.",
  },
]);

export const MULTIMODEL_TOPIC_LABELS =
  "Billing & Refund, Technical Bug, Shipping & Delivery, Account Security, Product Praise";

export const MULTIMODEL_TEMPLATE = "This customer message is about {}.";

export const MULTIMODEL_PRESETS = Object.freeze([
  {
    id: "mm-ar-billing",
    lang: "AR",
    label: "AR · خصم مكرر",
    text: "تم خصم مبلغ الاشتراك مرتين من بطاقتي اليوم ولم أسترد المبلغ الإضافي بعد.",
  },
  {
    id: "mm-ja-bug",
    lang: "JA",
    label: "JA · アプリ不具合",
    text: "最新のアップデート後にアプリが毎回クラッシュして作業データが保存できません。",
  },
  {
    id: "mm-fr-praise",
    lang: "FR",
    label: "FR · Satisfaction",
    text: "Interface fluide, livraison en 24 heures et qualité audio vraiment impressionnante !",
  },
  {
    id: "mm-de-sec",
    lang: "DE",
    label: "DE · Sicherheitswarnung",
    text: "Unbekannter Login aus dem Ausland — bitte sperren Sie mein Konto sofort!",
  },
  {
    id: "mm-es-ship",
    lang: "ES",
    label: "ES · Envío retrasado",
    text: "El paquete lleva diez días retenido en tránsito y nadie responde a mis correos.",
  },
  {
    id: "mm-hi-praise",
    lang: "HI",
    label: "HI · सकारात्मक",
    text: "ग्राहक सहायता टीम ने पांच मिनट में मेरी समस्या हल कर दी, बहुत बढ़िया सेवा है।",
  },
]);

/**
 * Derive an actionable desk priority from Stage 1 Multilingual Topic + Stage 2 Multilingual Sentiment.
 */
export function computeTopicSentimentPriority(topicScored = [], sentimentResult = null) {
  const topTopic = topicScored?.[0]?.label || "General";
  const topicScore = Number(topicScored?.[0]?.score ?? 0);
  const sentiment = String(sentimentResult?.topLabel || "neutral").toLowerCase();
  const sentimentScore = Number(sentimentResult?.topScore ?? 0);
  const netPolarity = Number(sentimentResult?.netPolarity ?? 0);

  const lowerTopic = topTopic.toLowerCase();
  const isSecurity = lowerTopic.includes("security") || lowerTopic.includes("abuse") ||
    lowerTopic.includes("fraud");
  const isBillingOrBug = lowerTopic.includes("billing") || lowerTopic.includes("refund") ||
    lowerTopic.includes("bug") || lowerTopic.includes("outage");

  let priority = "P3 · Standard";
  let band = "good";
  let action = "Standard queue handling.";

  if (isSecurity && sentiment === "negative") {
    priority = "P0 · Critical";
    band = "bad";
    action = "Immediate security lock & incident response.";
  } else if (isSecurity || (isBillingOrBug && sentiment === "negative")) {
    priority = "P1 · High";
    band = "bad";
    action = "Escalate to specialist desk with urgent SLA.";
  } else if (sentiment === "negative") {
    priority = "P2 · Escalate";
    band = "warn";
    action = "Prioritize empathetic recovery reply.";
  } else if (sentiment === "positive") {
    priority = "P3 · Advocate";
    band = "good";
    action = "Route positive feedback to product & CX digest.";
  } else {
    priority = "P2 · Triage";
    band = "warn";
    action = "Assign to category owner for standard review.";
  }

  return {
    topTopic,
    topicScore,
    sentiment,
    sentimentScore,
    netPolarity,
    priority,
    band,
    action,
  };
}

/**
 * Summarize Practical batch queue metrics & category counts for escalation threshold `threshold`.
 */
export function summarizeRoutingRollup(rows, threshold = 0.5) {
  const list = Array.isArray(rows) ? rows : [];
  const thr = Math.max(0, Math.min(1, Number(threshold) || 0));
  const counts = new Map();
  let completed = 0;
  let needsReview = 0;
  let totalMs = 0;
  let totalNan = 0;

  for (const row of list) {
    if (!row?.result?.scored?.length) continue;
    completed += 1;
    totalMs += Number(row.result.ms || 0);
    totalNan += Number(row.result.nanCount || 0);
    const top = row.result.scored[0];
    counts.set(top.label, (counts.get(top.label) || 0) + 1);
    if (top.score < thr) needsReview += 1;
  }

  const categories = [...counts.entries()]
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));

  return {
    total: list.length,
    completed,
    needsReview,
    meanMs: completed ? Math.round(totalMs / completed) : 0,
    totalNan,
    categories,
  };
}
