// Pure core logic, presets, RFC 4180 CSV column-picker & multi-format upload parsers,
// OWASP formula-safe exports, and 2-class NLI scoring math for DeBERTa-v3-Large Zero-Shot v2.0
// (MoritzLaurer/deberta-v3-large-zeroshot-v2.0 -> onnx-community/deberta-v3-large-zeroshot-v2.0-ONNX).
// Zero DOM dependencies — shared across the Web Worker, all 5 frontend routes, and Node tests.

export const MODEL_ID = "onnx-community/deberta-v3-large-zeroshot-v2.0-ONNX";
export const UPSTREAM_MODEL = "MoritzLaurer/deberta-v3-large-zeroshot-v2.0";
export const BASE_ENCODER = "microsoft/deberta-v3-large";
export const MODEL_TASK = "zero-shot-classification";
export const WASM_DTYPE = "int8";
export const WASM_MODEL_BYTES = 538_833_918;
export const TOKENIZER_BYTES = 8_648_864;
export const CONFIG_BYTES = 3_350; // config.json (1094) + tokenizer_config.json (1286) + special_tokens_map.json (970)
export const WASM_BYTES = WASM_MODEL_BYTES + TOKENIZER_BYTES + CONFIG_BYTES;
export const WASM_SIZE_MB = 538.8;
export const WASM_TOTAL_MB = 547.5;
export const LICENSE_SPDX = "mit";
export const MAX_POSITION_EMBEDDINGS = 512;
export const POSITION_BUCKETS = 256;
export const HIDDEN_SIZE = 1024;
export const INTERMEDIATE_SIZE = 4096;
export const NUM_LAYERS = 24;
export const NUM_HEADS = 16;
export const VOCAB_SIZE = 128_100;
export const BACKBONE_PARAMS_M = 304;
export const TOTAL_PARAMS_M = 435;
export const DEFAULT_HYPOTHESIS_TEMPLATE = "This example is {}.";

// Sibling Stage 1 metadata for Multi-Model head-to-head comparison
// (reuses ../deberta-v3-xsmall-zeroshot-v1-1-all-33/worker.js)
export const SIBLING_XSMALL_MODEL_ID = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33";
export const SIBLING_XSMALL_DTYPE = "q8";
export const SIBLING_XSMALL_SIZE_MB = 95.9;
export const COMBINED_PACK_SIZE_MB = 634.7;

export const DEFAULT_ID2LABEL = Object.freeze({
  0: "entailment",
  1: "not_entailment",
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
 * Parse comma- or newline-separated candidate labels while preserving order and removing
 * case-insensitive duplicates.
 */
export function parseCandidateLabels(raw) {
  const seen = new Set();
  const out = [];
  for (const part of String(raw ?? "").split(/[,\n]+/)) {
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
 * Build a hypothesis string from template + label, matching Transformers.js `{}` substitution.
 */
export function buildHypothesis(template, label) {
  const tpl = String(template || DEFAULT_HYPOTHESIS_TEMPLATE).trim() || DEFAULT_HYPOTHESIS_TEMPLATE;
  const cleanLabel = String(label ?? "").trim();
  if (tpl.includes("{}")) return tpl.replace("{}", cleanLabel);
  return `${tpl} ${cleanLabel}`.trim();
}

/**
 * Resolve dynamic NLI class indices from model config `id2label` so 2-class
 * (`entailment` / `not_entailment`) and 3-class checkpoints never hardcode indices.
 */
export function resolveBinaryNliIndices(id2label = DEFAULT_ID2LABEL) {
  const entries = Object.entries(
    id2label && typeof id2label === "object" ? id2label : DEFAULT_ID2LABEL,
  )
    .map(([k, v]) => [Number(k), String(v).toLowerCase()])
    .filter(([k]) => Number.isFinite(k))
    .sort((a, b) => a[0] - b[0]);

  const classNames = entries.length
    ? entries.map(([, name]) => name)
    : ["entailment", "not_entailment"];

  const exactIdx = (target) => classNames.findIndex((n) => n === target);
  let entailmentIdx = exactIdx("entailment");
  if (entailmentIdx < 0) {
    entailmentIdx = classNames.findIndex((n) => n.includes("entail") && !n.includes("not_"));
  }
  if (entailmentIdx < 0) entailmentIdx = 0;

  let notEntailmentIdx = exactIdx("not_entailment");
  if (notEntailmentIdx < 0) notEntailmentIdx = exactIdx("contradiction");
  if (notEntailmentIdx < 0) {
    notEntailmentIdx = classNames.findIndex(
      (n, idx) => idx !== entailmentIdx && (n.includes("not_entail") || n.includes("contra")),
    );
  }
  if (notEntailmentIdx < 0) {
    notEntailmentIdx = classNames.findIndex((_, idx) => idx !== entailmentIdx);
  }
  if (notEntailmentIdx < 0) notEntailmentIdx = Math.min(1, classNames.length - 1);

  return {
    classNames,
    entailmentIdx,
    notEntailmentIdx,
  };
}

/**
 * Compute exact Transformers.js ZeroShotClassificationPipeline-equivalent scores and 2-class
 * (`entailment` vs `not_entailment`) probabilities from raw per-hypothesis logit arrays.
 *
 * - multiLabel === true (or 1 label): softmax([notEntailmentLogit, entailmentLogit])[1] per label.
 * - multiLabel === false (2+ labels): softmax(all entailmentLogits) across candidate labels.
 */
export function scoreFromBinaryNliLogits(nliRows, id2label = DEFAULT_ID2LABEL, multiLabel = false) {
  const rows = Array.isArray(nliRows) ? nliRows : [];
  const { classNames, entailmentIdx, notEntailmentIdx } = resolveBinaryNliIndices(id2label);
  const softmaxEach = Boolean(multiLabel) || rows.length <= 1;

  let nanCount = 0;
  const rawEntails = [];
  const enriched = rows.map((row) => {
    const logits = Array.from(row?.logits || [], Number);
    nanCount += countNonFinite(logits);
    const probs = softmax(logits);
    const entailLogit = Number.isFinite(logits[entailmentIdx]) ? logits[entailmentIdx] : 0;
    const notEntailLogit = Number.isFinite(logits[notEntailmentIdx]) ? logits[notEntailmentIdx] : 0;

    if (softmaxEach) {
      rawEntails.push([notEntailLogit, entailLogit]);
    } else {
      rawEntails.push(entailLogit);
    }

    const entailmentProb = probs[entailmentIdx] ?? 0;
    const notEntailmentProb = probs[notEntailmentIdx] ?? 0;

    return {
      label: String(row?.label ?? ""),
      hypothesis: String(row?.hypothesis ?? ""),
      logits,
      probs,
      entailmentLogit: entailLogit,
      notEntailmentLogit: notEntailLogit,
      logitMargin: entailLogit - notEntailLogit,
      entailmentProb,
      notEntailmentProb,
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
      notEntailmentProb: item.notEntailmentProb,
      entailmentLogit: item.entailmentLogit,
      notEntailmentLogit: item.notEntailmentLogit,
      logitMargin: item.logitMargin,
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
    indices: { entailmentIdx, notEntailmentIdx },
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
 * Compare DeBERTa-v3-XSmall (95.9 MB) vs DeBERTa-v3-Large v2.0 (538.8 MB) zero-shot outputs on
 * the same premise and candidate taxonomy.
 */
export function compareHeadToHeadModels(xsmallResult, largeResult) {
  const xsScored = Array.isArray(xsmallResult?.scored) ? xsmallResult.scored : [];
  const lgScored = Array.isArray(largeResult?.scored) ? largeResult.scored : [];
  const xsMap = new Map(xsScored.map((s, idx) => [s.label, { rank: idx + 1, ...s }]));
  const lgMap = new Map(lgScored.map((s, idx) => [s.label, { rank: idx + 1, ...s }]));
  const orderedLabels = lgScored.length
    ? lgScored.map((s) => s.label)
    : xsScored.map((s) => s.label);

  const rows = orderedLabels.map((label) => {
    const xs = xsMap.get(label) || null;
    const lg = lgMap.get(label) || null;
    const xsScore = xs?.score ?? 0;
    const lgScore = lg?.score ?? 0;
    const xsMargin = xs?.logitMargin ?? 0;
    const lgMargin = lg?.logitMargin ?? 0;
    return {
      label,
      xsmallRank: xs?.rank ?? null,
      xsmallScore: xsScore,
      xsmallEntailProb: xs?.entailmentProb ?? 0,
      xsmallMargin: xsMargin,
      largeRank: lg?.rank ?? null,
      largeScore: lgScore,
      largeEntailProb: lg?.entailmentProb ?? 0,
      largeMargin: lgMargin,
      scoreDelta: lgScore - xsScore,
      marginDelta: lgMargin - xsMargin,
      rankShift: xs?.rank && lg?.rank ? xs.rank - lg.rank : 0,
    };
  });

  const xsTop = xsScored[0]?.label || null;
  const lgTop = lgScored[0]?.label || null;
  return {
    rows,
    xsmallTop: xsTop,
    largeTop: lgTop,
    agreed: Boolean(xsTop && lgTop && xsTop === lgTop),
  };
}

// ── OWASP Formula-Safe RFC 4180 CSV, Markdown & Provenance JSON ─────────────

const FORMULA_PREFIX_RE = /^[ \t\r\n]*[=+\-@\t\r]/;

export function escapeCsvCell(value) {
  let s = value == null ? "" : String(value);
  if (FORMULA_PREFIX_RE.test(s)) {
    s = `'${s}`;
  }
  if (/[\x22,\n\r]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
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

export function escapeMarkdownCell(value) {
  return String(value ?? "")
    .replace(/\r?\n/g, " ")
    .replace(/\|/g, "\\|")
    .trim();
}

export function formatExportMarkdown(
  rows,
  columns,
  title = "DeBERTa-v3-Large Zero-Shot v2.0 Export",
) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [
    `# ${title}`,
    "",
    `- Upstream model: \`${UPSTREAM_MODEL}\` (${LICENSE_SPDX.toUpperCase()})`,
    `- ONNX repo: \`${MODEL_ID}\` (${WASM_DTYPE}, ~${WASM_SIZE_MB} MB WASM)`,
    "",
  ];
  if (!cols.length) return lines.join("\n");
  lines.push(`| ${cols.map(escapeMarkdownCell).join(" | ")} |`);
  lines.push(`| ${cols.map(() => "---").join(" | ")} |`);
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(`| ${cols.map((c) => escapeMarkdownCell(row?.[c] ?? "")).join(" | ")} |`);
  }
  lines.push("");
  return lines.join("\n");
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

// ── RFC 4180 Ragged-Safe CSV (with Column Picker), JSONL & Document Parsers ──

/**
 * Parse RFC 4180 CSV text handling quoted fields, embedded newlines, escaped "" quotes, and
 * ragged rows cleanly without throwing.
 */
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

/**
 * Inspect an RFC 4180 CSV table and return column metadata + suggested text/id/title indices
 * for the Practical CSV column picker.
 */
export function inspectCsvColumns(rawCsv) {
  const table = parseRaggedCsv(rawCsv);
  if (!table.length) {
    return { headers: [], rowCount: 0, textCol: 0, idCol: -1, titleCol: -1, table: [] };
  }
  const width = table.reduce((max, r) => Math.max(max, r.length), 0);
  const rawFirst = table[0];
  const lower = rawFirst.map((h) => h.trim().toLowerCase());
  const hasKnownHeader = lower.some((h) =>
    [
      "text",
      "body",
      "content",
      "message",
      "premise",
      "ticket",
      "description",
      "clause",
      "notes",
      "comment",
      "id",
      "ticket_id",
      "key",
      "code",
      "title",
      "subject",
      "name",
      "summary",
    ].includes(h)
  );
  const headers = Array.from({ length: width }, (_, idx) => {
    const h = rawFirst[idx]?.trim();
    return hasKnownHeader && h ? h : `Column ${idx + 1}`;
  });
  const dataRows = hasKnownHeader ? table.slice(1) : table;
  const textIdx = lower.findIndex((h) =>
    [
      "text",
      "body",
      "content",
      "message",
      "premise",
      "ticket",
      "description",
      "clause",
      "notes",
      "comment",
    ].includes(
      h,
    )
  );
  const idIdx = lower.findIndex((h) => ["id", "ticket_id", "key", "code"].includes(h));
  const titleIdx = lower.findIndex((h) => ["title", "subject", "name", "summary"].includes(h));
  const fallbackTextCol = idIdx === 0 && width > 1 ? 1 : 0;
  return {
    headers,
    hasHeader: hasKnownHeader,
    rowCount: dataRows.length,
    textCol: textIdx >= 0 ? textIdx : fallbackTextCol,
    idCol: idIdx,
    titleCol: titleIdx,
    table,
  };
}

/**
 * Extract normalized `{ id, title, text }` documents from a parsed CSV using explicit column
 * indices selected in the CSV column picker.
 */
export function extractCsvDocuments(
  rawCsv,
  { textCol = null, idCol = null, titleCol = null } = {},
) {
  const info = inspectCsvColumns(rawCsv);
  if (!info.table.length) throw new Error("CSV contains no rows.");
  const dataRows = info.hasHeader ? info.table.slice(1) : info.table;
  if (!dataRows.length) throw new Error("CSV has a header row but no data rows.");

  const resolvedTextCol = Number.isInteger(textCol) && textCol >= 0 ? textCol : info.textCol;
  const resolvedIdCol = Number.isInteger(idCol) ? idCol : info.idCol;
  const resolvedTitleCol = Number.isInteger(titleCol) ? titleCol : info.titleCol;

  const docs = [];
  dataRows.forEach((r, idx) => {
    const picked = r[resolvedTextCol] != null ? String(r[resolvedTextCol]).trim() : "";
    const fallback = r
      .filter((_, colIdx) => colIdx !== resolvedIdCol)
      .map((c) => c.trim())
      .filter(Boolean)
      .join(" — ");
    const text = picked || fallback;
    if (!text) return;
    const id = resolvedIdCol >= 0 && r[resolvedIdCol]?.trim()
      ? r[resolvedIdCol].trim()
      : `CSV-${idx + 1}`;
    const title = resolvedTitleCol >= 0 && r[resolvedTitleCol]?.trim()
      ? r[resolvedTitleCol].trim()
      : id;
    docs.push({ id, title, text });
  });
  if (!docs.length) throw new Error("Selected CSV column produced zero non-empty rows.");
  return docs;
}

function docFromJsonEntry(entry, idx, fallbackPrefix) {
  if (typeof entry === "string") {
    const t = entry.trim();
    return t ? { id: `${fallbackPrefix}-${idx + 1}`, title: `Record ${idx + 1}`, text: t } : null;
  }
  if (entry && typeof entry === "object") {
    const t = String(
      entry.text ?? entry.body ?? entry.content ?? entry.message ?? entry.premise ??
        entry.summary ??
        "",
    ).trim();
    if (!t) return null;
    const id = String(entry.id ?? entry.ticket_id ?? `${fallbackPrefix}-${idx + 1}`).trim();
    const title = String(entry.title ?? entry.subject ?? id).trim();
    return { id, title, text: t };
  }
  return null;
}

/**
 * Parse uploaded `.csv`, `.jsonl`/`.ndjson`, `.json`, `.md`, or `.txt` documents into normalized
 * `{ id, title, text }` records.
 */
export function parseUploadedDocuments(
  rawText,
  filename = "upload.txt",
  { splitBlocks = false, csvColumns = null } = {},
) {
  const clean = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!clean) throw new Error(`File "${filename}" is empty.`);
  const lower = String(filename || "").toLowerCase();

  if (lower.endsWith(".jsonl") || lower.endsWith(".ndjson")) {
    const lines = clean.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const docs = [];
    for (let i = 0; i < lines.length; i++) {
      let parsed;
      try {
        parsed = JSON.parse(lines[i]);
      } catch (err) {
        throw new Error(`Invalid JSONL on line ${i + 1} of "${filename}": ${err?.message || err}`);
      }
      const doc = docFromJsonEntry(parsed, i, "JSONL");
      if (doc) docs.push(doc);
    }
    if (!docs.length) throw new Error(`No non-empty text records found in "${filename}".`);
    return docs;
  }

  if (lower.endsWith(".json")) {
    let parsed;
    try {
      parsed = JSON.parse(clean);
    } catch (err) {
      throw new Error(`Invalid JSON in "${filename}": ${err?.message || err}`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.records)
      ? parsed.records
      : Array.isArray(parsed?.items)
      ? parsed.items
      : [parsed];
    const docs = [];
    list.forEach((entry, idx) => {
      const doc = docFromJsonEntry(entry, idx, "JSON");
      if (doc) docs.push(doc);
    });
    if (!docs.length) throw new Error(`No non-empty text records found in "${filename}".`);
    return docs;
  }

  if (lower.endsWith(".csv")) {
    return extractCsvDocuments(clean, csvColumns || {});
  }

  if (lower.endsWith(".md") || lower.endsWith(".markdown")) {
    const sections = clean.split(/\n(?=#{1,3}\s+)/).map((s) => s.trim()).filter(Boolean);
    if (sections.length > 1) {
      return sections.map((sec, idx) => {
        const firstLineEnd = sec.indexOf("\n");
        const heading = (firstLineEnd >= 0 ? sec.slice(0, firstLineEnd) : sec)
          .replace(/^#+\s*/, "")
          .trim();
        const body = firstLineEnd >= 0 ? sec.slice(firstLineEnd + 1).trim() : sec;
        return {
          id: `MD-${idx + 1}`,
          title: heading || `Section ${idx + 1}`,
          text: body || heading,
        };
      });
    }
  }

  if (splitBlocks) {
    const blocks = clean.split(/\n\s*\n+/).map((b) => b.trim()).filter(Boolean);
    if (blocks.length > 1) {
      return blocks.map((b, idx) => ({
        id: `DOC-${idx + 1}`,
        title: `${filename} · Block ${idx + 1}`,
        text: b,
      }));
    }
  }

  return [{ id: "DOC-1", title: filename, text: clean }];
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "model-card-ios",
    label: "iOS Overheating Ticket",
    text:
      "Last week I upgraded my iOS version and ever since then my phone has been overheating whenever I use your app.",
    labels: "mobile, website, billing, account access",
    template: "This customer support message is about {}.",
    multiLabel: false,
  },
  {
    id: "model-card-europa",
    label: "Caltech Astrophysics (Multi-Label)",
    text:
      "Dr. Batygin and Alessandro Morbidelli published a paper in the Astrophysical Journal showing how millimeter-sized grains of hail became trapped around gas giants like Jupiter and Saturn, forming potentially habitable moons like Europa.",
    labels: "space & cosmos, scientific discovery, microbiology, robots, archeology",
    template: "This article is about {}.",
    multiLabel: true,
  },
  {
    id: "legal-retention",
    label: "Data Retention Clause",
    text:
      "Customer voice transcripts are scrubbed of payment digits on-device and purged automatically within 30 days unless an active legal hold applies.",
    labels:
      "time-bounded data deletion, indefinite data selling, biometric profiling, marketing opt-in",
    template: "This privacy policy clause describes {}.",
    multiLabel: false,
  },
  {
    id: "security-escalation",
    label: "Security Token Escalation",
    text:
      "Automated login detected from an unrecognized ASN in Frankfurt three minutes after an API token scope escalation for production secrets.",
    labels: "credential compromise, routine maintenance, billing inquiry, marketing campaign",
    template: "This security event indicates {}.",
    multiLabel: false,
  },
]);

export const BASICS_PASSAGES = Object.freeze([
  {
    id: "cloud-cdn",
    label: "Edge CDN Rotation",
    text:
      "Our checkout API stayed healthy during the database failover, yet customers saw 45-second timeouts because the edge CDN certificate rotated without reloading the ingress cache.",
    labels:
      "infrastructure incident, payment processor outage, UI design feedback, pricing complaint",
  },
  {
    id: "compliance-blocker",
    label: "EU Data Residency",
    text:
      "We loved the keyboard shortcuts and offline sync, but our legal team blocked rollout until an EU-only storage region is certified.",
    labels: "product praise, enterprise compliance blocker, technical bug, refund request",
  },
  {
    id: "clinical-dizziness",
    label: "Medication Triage",
    text:
      "The patient reports mild dizziness two hours after starting the new blood-pressure dose and asks whether to skip tonight's tablet.",
    labels: "urgent medical question, appointment scheduling, insurance billing, lab result praise",
  },
]);

export const BASICS_TEMPLATE_PRESETS = Object.freeze([
  "This example is {}.",
  "The primary reason for this message is {}.",
  "This passage expresses {}.",
  "A triage router should tag this as {}.",
]);

export const CALIBRATION_SWEEP_PRESETS = Object.freeze([
  {
    id: "dual-intent",
    label: "Dual-Intent Ticket (Both True)",
    text:
      "Please reset MFA on my account so I can sign in, and also send a PDF receipt for last month's invoice.",
    labels: "account access help, billing receipt request, shipping damage, feature feedback",
    template: "This ticket requests {}.",
  },
  {
    id: "out-of-scope",
    label: "Out-of-Scope Text (All False)",
    text:
      "Mix 250 grams of sourdough starter with warm water and sea salt, then rest the dough for forty minutes before folding.",
    labels: "software bug report, credit card fraud, medical dosage question, airline delay",
    template: "This text is about {}.",
  },
  {
    id: "crisp-single",
    label: "Crisp Single Intent",
    text:
      "Flight BA284 from London Heathrow was cancelled due to fog, leaving fifty passengers rebooked on tomorrow morning's departure.",
    labels: "airline disruption, restaurant review, stock earnings, software release",
    template: "This report describes {}.",
  },
]);

export const PRACTICAL_LABELS =
  "billing & refunds, account security, shipping & fulfillment, product bug, compliance & privacy, feature request";
export const PRACTICAL_TEMPLATE = "This inbound item belongs to {}.";

export const PRACTICAL_SAMPLE_CSV = [
  "ticket_id,channel,customer_subject,message_body",
  'OPS-201,email,"Duplicate ACH debit","We received two ACH debit notices (#8841 and #8842) for the same April renewal seat count. Please void the duplicate charge."',
  'OPS-202,slack,"Okta SAML outage","After rotating our Okta IdP certificate, engineers see InvalidSignature on SSO login and cannot access staging repositories."',
  'OPS-203,portal,"Crushed dev-kit parcel","The courier left the hardware dev-kit box in standing rain and the outer carton arrived crushed with a cracked bezel."',
  'OPS-204,github,"Safari CSV newline crash","Clicking Export Ledger throws a TypeError in WebKit when a cell contains an embedded newline inside double quotes."',
  'OPS-205,legal,"GDPR Article 17 erasure","Pursuant to GDPR Article 17, delete all user telemetry tied to tenant EU-4491 and return a signed deletion confirmation."',
  'OPS-206,feedback,"Cmd+K label shortcut","It would save our moderators hours every week if Cmd+K opened a quick label picker inside the review queue."',
  'OPS-207,email,"Friday check-in","Hi team, just checking in before Friday\'s call — let me know who will be joining from your side."',
  'OPS-208,siem,"Admin OAuth offline_access","An unverified OAuth app requested offline_access scopes for three admin accounts outside business hours."',
].join("\n");

export const PRACTICAL_QUEUE = Object.freeze([
  {
    id: "OPS-201",
    title: "Duplicate ACH debit",
    text:
      "We received two ACH debit notices (#8841 and #8842) for the same April renewal seat count. Please void the duplicate charge.",
  },
  {
    id: "OPS-202",
    title: "Okta SAML outage",
    text:
      "After rotating our Okta IdP certificate, engineers see InvalidSignature on SSO login and cannot access staging repositories.",
  },
  {
    id: "OPS-203",
    title: "Crushed dev-kit parcel",
    text:
      "The courier left the hardware dev-kit box in standing rain and the outer carton arrived crushed with a cracked bezel.",
  },
  {
    id: "OPS-204",
    title: "Safari CSV newline crash",
    text:
      "Clicking Export Ledger throws a TypeError in WebKit when a cell contains an embedded newline inside double quotes.",
  },
  {
    id: "OPS-205",
    title: "GDPR Article 17 erasure",
    text:
      "Pursuant to GDPR Article 17, delete all user telemetry tied to tenant EU-4491 and return a signed deletion confirmation.",
  },
  {
    id: "OPS-206",
    title: "Cmd+K label shortcut",
    text:
      "It would save our moderators hours every week if Cmd+K opened a quick label picker inside the review queue.",
  },
  {
    id: "OPS-207",
    title: "Friday check-in",
    text:
      "Hi team, just checking in before Friday's call — let me know who will be joining from your side.",
  },
  {
    id: "OPS-208",
    title: "Admin OAuth offline_access",
    text:
      "An unverified OAuth app requested offline_access scopes for three admin accounts outside business hours.",
  },
]);

export const WILD_NEGATION_PROBES = Object.freeze([
  {
    id: "double-negation",
    category: "Double Negation",
    premise:
      "At no point did the engineering lead refuse to patch the authentication bypass before the release freeze.",
    labels: ["patched the bypass", "refused to patch"],
    template: "The statement entails that the lead {}.",
    expected: "patched the bypass",
    note: "Resolves 'at no point... refuse' instead of matching surface lexical tokens.",
  },
  {
    id: "unless-conditional",
    category: "Conditional If / Unless",
    premise:
      "Refunds are strictly non-transferable unless the itinerary was disrupted by an airline-initiated schedule change exceeding three hours, which occurred on flight 409.",
    labels: ["eligible for refund", "ineligible for refund"],
    template: "Under this policy, the passenger is {}.",
    expected: "eligible for refund",
    note: "Binds the 'unless' exception clause to the tail fact on flight 409.",
  },
  {
    id: "negation-flip",
    category: "Hypothesis Polarity Flip",
    premise: "The battery pack passed drop testing without thermal runaway or cell swelling.",
    labels: ["safe mechanical performance", "thermal runaway failure"],
    template: "The test shows {}.",
    expected: "safe mechanical performance",
    note: "Tests whether 'without thermal runaway' pushes failure to not_entailment.",
  },
  {
    id: "quant-boundary",
    category: "Quantitative SLA Boundary",
    premise:
      "End-to-end p99 inference latency measured 64 ms on desktop WASM, staying under the 100 ms interactive budget.",
    labels: ["meets latency SLA", "violates latency SLA"],
    template: "This benchmark {}.",
    expected: "meets latency SLA",
    note: "Tests numeric inequality reasoning (64 ms < 100 ms).",
  },
]);

export const WILD_OVERLAP_LAB_PRESET = Object.freeze({
  premise:
    "Our EU healthcare customer was double-billed on their annual invoice after rotating SSO keys, and their privacy officer is demanding an Article 17 GDPR purge confirmation plus a refund receipt.",
  template: "This customer escalation involves {}.",
  labels: [
    "billing refund",
    "duplicate invoice dispute",
    "SSO security incident",
    "GDPR data deletion",
    "shipping carrier delay",
    "hardware warranty repair",
  ],
});

export const WILD_CROSSDOMAIN_POLYGLOT_PROBES = Object.freeze([
  {
    id: "en-canonical",
    language: "English (In-Domain)",
    premise:
      "The quarterly financial audit confirmed zero unauthorized wire transfers and approved the new treasury controls.",
    labels: ["financial compliance clearance", "wire fraud alert", "software outage"],
    template: "This audit report indicates {}.",
    expected: "financial compliance clearance",
    note: "Canonical English baseline inside the DeBERTa-v3 training distribution.",
  },
  {
    id: "en-code-switch",
    language: "English + German Code-Switch",
    premise:
      "Our Frankfurt team reported a Rechnung duplicate charge on the corporate Visa card; please issue a Gutschrift refund.",
    labels: ["billing refund request", "server hardware failure", "hiring inquiry"],
    template: "This support ticket asks for {}.",
    expected: "billing refund request",
    note: "English structure with German lexical nouns ('Rechnung', 'Gutschrift').",
  },
  {
    id: "fr-non-english",
    language: "French (Out-of-Distribution)",
    premise: "Le colis est arrivé endommagé sous la pluie et l'écran de la tablette est fissuré.",
    labels: ["damaged delivery parcel", "billing subscription renewal", "password reset"],
    template: "This customer complaint describes {}.",
    expected: "damaged delivery parcel",
    note:
      "English-only model probed on French text — tests honest cross-lingual transfer limits (card recommends bge-m3-zeroshot-v2.0 for non-English).",
  },
  {
    id: "es-non-english",
    language: "Spanish (Out-of-Distribution)",
    premise:
      "Detectamos un inicio de sesión sospechoso desde una dirección IP desconocida después de cambiar la clave API.",
    labels: ["suspicious account login", "shipping address update", "feature suggestion"],
    template: "This security log shows {}.",
    expected: "suspicious account login",
    note:
      "English-only model probed on Spanish text — measures confidence drop when leaving English.",
  },
]);

export const MULTIMODEL_AMBIGUOUS_CASES = Object.freeze([
  {
    id: "ambig-double-neg",
    label: "Double-Negation Security Policy",
    text:
      "While the vendor never explicitly prohibited offline export, at no point did the security addendum authorize unencrypted CSV downloads of patient identifiers.",
    labels:
      "unencrypted CSV download unauthorized, unencrypted CSV download authorized, encrypted backup approved, billing invoice error",
    template: "Under the security addendum, {}.",
  },
  {
    id: "ambig-exception-clause",
    label: "Nested Exception Contract Clause",
    text:
      "Enterprise seats renew automatically for twelve months unless written notice is filed thirty days prior, except during pilot trials where cancellation takes effect immediately upon email confirmation.",
    labels:
      "immediate cancellation during pilot trial, mandatory 12-month lock-in during pilot, hardware shipping delay, SSO certificate expiry",
    template: "This contract term establishes {}.",
  },
  {
    id: "ambig-subtle-rootcause",
    label: "Subtle Root Cause vs Symptom",
    text:
      "Dashboard charts appeared frozen for users, not because the browser tab leaked memory, but because the reverse proxy buffered Server-Sent Events until the 60-second idle timeout.",
    labels:
      "reverse proxy SSE buffering, client browser memory leak, CSS grid layout bug, database disk full",
    template: "The true root cause of this outage is {}.",
  },
  {
    id: "ambig-fintech-dispute",
    label: "Pending Hold vs Settled Fraud",
    text:
      "The cardholder saw two $180 authorizations at the hotel kiosk, yet the settlement ledger confirms the first was an automatic pre-authorization hold that already voided before posting.",
    labels:
      "temporary pre-authorization hold voided, confirmed duplicate settled charge, stolen physical card fraud, loyalty points redemption",
    template: "This payment ledger note explains {}.",
  },
  {
    id: "ambig-clinical-negation",
    label: "Clinical Contraindication Negation",
    text:
      "Imaging ruled out acute pulmonary embolism and pneumothorax, though mild bibasilar atelectasis persists without fever or hypoxia.",
    labels:
      "no acute embolism or pneumothorax, confirmed acute pulmonary embolism, severe hypoxic respiratory failure, orthopedic fracture",
    template: "The radiology impression indicates {}.",
  },
]);

// ── Rollup & Template Sensitivity Analytics ──────────────────────────────────

export function summarizeRoutingRollup(queue, threshold = 0.5) {
  const rows = Array.isArray(queue) ? queue : [];
  const counts = new Map();
  let completed = 0;
  let needsReview = 0;
  let totalMs = 0;
  let totalNan = 0;

  for (const row of rows) {
    if (!row?.result?.scored?.length) continue;
    completed += 1;
    const top = row.result.scored[0];
    counts.set(top.label, (counts.get(top.label) || 0) + 1);
    if (top.score < threshold) needsReview += 1;
    totalMs += Number(row.result.ms || 0);
    totalNan += Number(row.result.nanCount || 0);
  }

  const categories = [...counts.entries()]
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));

  return {
    total: rows.length,
    completed,
    needsReview,
    meanMs: completed ? Math.round(totalMs / completed) : 0,
    totalNan,
    categories,
  };
}

export function summarizeTemplateSensitivity(runs) {
  const list = Array.isArray(runs) ? runs : [];
  if (!list.length) {
    return { uniqueWinners: 0, flipped: false, consensusPct: 0, maxTopSpread: 0 };
  }
  const winners = new Map();
  let minTop = Infinity;
  let maxTop = -Infinity;

  for (const run of list) {
    const top = run?.scored?.[0];
    if (!top) continue;
    winners.set(top.label, (winners.get(top.label) || 0) + 1);
    if (top.score < minTop) minTop = top.score;
    if (top.score > maxTop) maxTop = top.score;
  }

  const maxCount = Math.max(0, ...winners.values());
  return {
    uniqueWinners: winners.size,
    flipped: winners.size > 1,
    consensusPct: Math.round((maxCount / list.length) * 100),
    maxTopSpread: Number.isFinite(minTop) && Number.isFinite(maxTop) ? maxTop - minTop : 0,
  };
}
