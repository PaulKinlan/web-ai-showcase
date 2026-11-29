// Pure core logic, presets, parsers, and 2-class NLI scoring math for DeBERTa-v3-XSmall Zero-Shot
// (MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33, base: microsoft/deberta-v3-xsmall).
// Zero DOM dependencies — shared across the Web Worker, all 5 frontend routes, and Node tests.

export const MODEL_ID = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33";
export const UPSTREAM_MODEL = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33";
export const BASE_ENCODER = "microsoft/deberta-v3-xsmall";
export const MODEL_TASK = "zero-shot-classification";
export const WASM_DTYPE = "q8";
export const WASM_MODEL_BYTES = 87_246_195;
export const TOKENIZER_BYTES = 8_656_646;
export const CONFIG_BYTES = 1_597;
export const WASM_BYTES = 95_904_438;
export const WASM_SIZE_MB = 95.9;
export const LICENSE_SPDX = "mit";
export const MAX_POSITION_EMBEDDINGS = 512;
export const POSITION_BUCKETS = 256;
export const HIDDEN_SIZE = 384;
export const NUM_LAYERS = 12;
export const NUM_HEADS = 6;
export const VOCAB_SIZE = 128_100;
export const BACKBONE_PARAMS_M = 22;
export const VOCAB_PARAMS_M = 128;
export const TRAIN_DATASETS_COUNT = 33;
export const DEFAULT_HYPOTHESIS_TEMPLATE = "This example is {}.";

// Stage 1 Multi-Model metadata (reuses ../../snowflake-arctic-embed-xs/worker.js)
export const ARCTIC_MODEL_ID = "Snowflake/snowflake-arctic-embed-xs";
export const ARCTIC_DTYPE = "q8";
export const ARCTIC_SIZE_MB = 22.97;
export const ARCTIC_DIM = 384;
export const ARCTIC_QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";
export const COMBINED_PACK_SIZE_MB = 118.9;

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

// ── Cosine & 2-Stage Embedding Shortlist Helpers ─────────────────────────────

export function cosineSimilarity(a, b) {
  const len = Math.min(a?.length ?? 0, b?.length ?? 0);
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
  return denom > 0 ? dot / denom : 0;
}

export function rankTaxonomyByCosine(queryVec, categories, categoryVecs, topK = 5) {
  const scored = (categories || []).map((cat, idx) => ({
    label: typeof cat === "string" ? cat : cat.label,
    description: typeof cat === "string" ? cat : cat.description || cat.label,
    cosine: cosineSimilarity(queryVec, categoryVecs?.[idx]),
    embeddingRank: 0,
  }));
  scored.sort((a, b) => b.cosine - a.cosine);
  scored.forEach((item, idx) => {
    item.embeddingRank = idx + 1;
  });
  const k = Math.max(1, Math.min(scored.length, Math.floor(Number(topK) || 5)));
  return {
    allRanked: scored,
    shortlist: scored.slice(0, k),
  };
}

export function compareShortlistVsNli(shortlist, nliResult) {
  const rows = Array.isArray(shortlist) ? shortlist : [];
  const scored = Array.isArray(nliResult?.scored) ? nliResult.scored : [];
  const nliMap = new Map(
    scored.map((s, idx) => [s.label, { nliRank: idx + 1, ...s }]),
  );
  return rows
    .map((item) => {
      const nli = nliMap.get(item.label) || null;
      const nliRank = nli?.nliRank ?? item.embeddingRank;
      return {
        label: item.label,
        embeddingRank: item.embeddingRank,
        cosine: item.cosine,
        nliRank,
        nliScore: nli?.score ?? 0,
        entailmentProb: nli?.entailmentProb ?? 0,
        notEntailmentProb: nli?.notEntailmentProb ?? 0,
        logitMargin: nli?.logitMargin ?? 0,
        rankDelta: item.embeddingRank - nliRank,
      };
    })
    .sort((a, b) => a.nliRank - b.nliRank);
}

// ── OWASP Formula-Safe RFC 4180 CSV + Provenance JSON ────────────────────────

const FORMULA_PREFIX_RE = /^[ \t\r\n]*[=+\-@\t\r]/;

export function escapeCsvCell(value) {
  let s = value == null ? "" : String(value);
  if (FORMULA_PREFIX_RE.test(s)) {
    s = `'${s}`;
  }
  if (/[",\n\r]/.test(s)) {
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

// ── RFC 4180 Ragged-Safe CSV, JSONL & Document Upload Parsers ────────────────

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
  { splitBlocks = false } = {},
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
    const table = parseRaggedCsv(clean);
    if (!table.length) throw new Error(`CSV "${filename}" contains no rows.`);
    const header = table[0].map((h) => h.trim().toLowerCase());
    const textCol = header.findIndex((h) =>
      ["text", "body", "content", "message", "premise", "ticket", "description", "clause"].includes(
        h,
      )
    );
    const idCol = header.findIndex((h) => ["id", "ticket_id", "key", "code"].includes(h));
    const titleCol = header.findIndex((h) => ["title", "subject", "name", "summary"].includes(h));
    const hasHeader = textCol >= 0 || idCol >= 0 || titleCol >= 0;
    const dataRows = hasHeader ? table.slice(1) : table;
    if (!dataRows.length) throw new Error(`CSV "${filename}" has a header but no data rows.`);

    const docs = [];
    dataRows.forEach((r, idx) => {
      const nonIdText = r
        .filter((_, colIdx) => colIdx !== idCol)
        .map((c) => c.trim())
        .filter(Boolean)
        .join(" — ");
      const fallbackText = nonIdText || r.map((c) => c.trim()).filter(Boolean).join(" — ");
      const candidateText = textCol >= 0 && r[textCol] != null ? r[textCol].trim() : fallbackText;
      const resolvedText = candidateText || fallbackText;
      if (!resolvedText) return;
      const id = idCol >= 0 && r[idCol]?.trim() ? r[idCol].trim() : `CSV-${idx + 1}`;
      const title = titleCol >= 0 && r[titleCol]?.trim() ? r[titleCol].trim() : id;
      docs.push({ id, title, text: resolvedText });
    });
    if (!docs.length) throw new Error(`No non-empty text rows found in "${filename}".`);
    return docs;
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
    id: "support-billing",
    label: "Support Ticket",
    text:
      "My annual workspace invoice charged twice after we downgraded from Pro to Starter on Tuesday, and the duplicate $240 charge is still pending on our corporate card.",
    labels: "billing dispute, shipping delay, account security, bug report, feature request",
    template: "This customer support message is about {}.",
    multiLabel: false,
  },
  {
    id: "product-review",
    label: "Product Review (Multi-Label)",
    text:
      "The noise-canceling headphones sound crisp on long flights and pair instantly over Bluetooth, though the USB-C charging port feels loose after three weeks.",
    labels:
      "positive audio quality, hardware durability concern, battery complaint, shipping praise",
    template: "This product review mentions {}.",
    multiLabel: true,
  },
  {
    id: "security-phish",
    label: "Security Alert",
    text:
      "Automated login detected from an unrecognized ASN in Frankfurt three minutes after an API token scope escalation for production secrets.",
    labels: "credential compromise, routine maintenance, billing inquiry, marketing campaign",
    template: "This security event indicates {}.",
    multiLabel: false,
  },
  {
    id: "policy-clause",
    label: "Data Retention Clause",
    text:
      "Customer voice transcripts are scrubbed of payment digits on-device and purged automatically within 30 days unless an active legal hold applies.",
    labels:
      "time-bounded data deletion, indefinite data selling, biometric profiling, marketing opt-in",
    template: "This privacy policy clause describes {}.",
    multiLabel: false,
  },
]);

export const BASICS_PASSAGES = Object.freeze([
  {
    id: "cloud-migration",
    label: "Cloud Outage Note",
    text:
      "Our checkout API stayed healthy during the database failover, yet customers saw 45-second timeouts because the edge CDN certificate rotated without reloading the ingress cache.",
    labels:
      "infrastructure incident, payment processor outage, UI design feedback, pricing complaint",
  },
  {
    id: "trial-cancellation",
    label: "Trial Feedback",
    text:
      "I loved the keyboard shortcuts and offline sync, but our compliance team blocked adoption until you publish an EU data residency option.",
    labels: "product praise, enterprise compliance blocker, technical bug, refund request",
  },
  {
    id: "clinical-triage",
    label: "Medication Question",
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
    id: "multi-intent",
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
    id: "clean-single",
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

export const PRACTICAL_QUEUE = Object.freeze([
  {
    id: "OPS-101",
    title: "Duplicate enterprise invoice",
    text:
      "We received two ACH debit notices (#8841 and #8842) for the same April renewal seat count. Please void the duplicate charge.",
  },
  {
    id: "OPS-102",
    title: "SSO SAML assertion failure",
    text:
      "After rotating our Okta IdP certificate, engineers see InvalidSignature on SSO login and cannot access staging repositories.",
  },
  {
    id: "OPS-103",
    title: "Damaged parcel on arrival",
    text:
      "The courier left the hardware dev-kit box in standing rain and the outer carton arrived crushed with a cracked bezel.",
  },
  {
    id: "OPS-104",
    title: "CSV export crashes on Safari",
    text:
      "Clicking Export Ledger throws a TypeError in WebKit when a cell contains an embedded newline inside double quotes.",
  },
  {
    id: "OPS-105",
    title: "GDPR Article 17 erasure",
    text:
      "Pursuant to GDPR Article 17, delete all user telemetry tied to tenant EU-4491 and return a signed deletion confirmation.",
  },
  {
    id: "OPS-106",
    title: "Keyboard shortcut request",
    text:
      "It would save our moderators hours every week if Cmd+K opened a quick label picker inside the review queue.",
  },
  {
    id: "OPS-107",
    title: "Ambiguous hello note",
    text:
      "Hi team, just checking in before Friday's call — let me know who will be joining from your side.",
  },
  {
    id: "OPS-108",
    title: "Suspicious token export",
    text:
      "An unverified OAuth app requested offline_access scopes for three admin accounts outside business hours.",
  },
]);

export const WILD_ADVERSARIAL_PROBES = Object.freeze([
  {
    id: "double-negation",
    category: "Double Negation",
    premise:
      "At no point did the engineering lead refuse to patch the authentication bypass before the release freeze.",
    labels: ["patched the bypass", "refused to patch"],
    template: "The statement entails that the lead {}.",
    expected: "patched the bypass",
    note:
      "Lexical overlap lures bag-of-words toward 'refuse to patch'; NLI resolves 'at no point... refuse'.",
  },
  {
    id: "unless-conditional",
    category: "Conditional If / Unless",
    premise:
      "Refunds are strictly non-transferable unless the itinerary was disrupted by an airline-initiated schedule change exceeding three hours, which occurred on flight 409.",
    labels: ["eligible for refund", "ineligible for refund"],
    template: "Under this policy, the passenger is {}.",
    expected: "eligible for refund",
    note: "Requires binding the 'unless' exception to the tail fact on flight 409.",
  },
  {
    id: "negation-flip",
    category: "Hypothesis Polarity Flip",
    premise: "The battery pack passed drop testing without thermal runaway or cell swelling.",
    labels: ["safe mechanical performance", "thermal runaway failure"],
    template: "The test shows {}.",
    expected: "safe mechanical performance",
    note: "Tests whether 'without thermal runaway' yields not_entailment for failure.",
  },
  {
    id: "quant-boundary",
    category: "Quantitative SLA Boundary",
    premise:
      "End-to-end p99 inference latency measured 64 ms on desktop WASM, staying under the 100 ms interactive budget.",
    labels: ["meets latency SLA", "violates latency SLA"],
    template: "This benchmark {}.",
    expected: "meets latency SLA",
    note: "Tests numeric inequality grounding (64 ms < 100 ms).",
  },
]);

export const WILD_FRAMING_DUEL_PRESET = Object.freeze({
  premise:
    "The local-first notes app stores encrypted Markdown in OPFS and never transmits drafts to a cloud server, though crash recovery logs can be exported manually.",
  labels: ["local-only storage", "cloud telemetry upload", "manual export support"],
  frames: [
    { name: "Neutral Frame", template: "This software feature supports {}." },
    { name: "Negated Frame", template: "This software feature does NOT support {}." },
    { name: "Mandatory Frame", template: "The user is forced to use {}." },
    { name: "Marketing Claim", template: "The product guarantees {}." },
  ],
});

export const WILD_DILUTION_PRESET = Object.freeze({
  premise:
    "After upgrading to firmware 4.2, the smart thermostat disconnects from 5 GHz Wi-Fi every midnight until power-cycled.",
  template: "This customer issue is about {}.",
  expectedTop: "firmware Wi-Fi bug",
  tiers: [
    {
      k: 3,
      labels: ["firmware Wi-Fi bug", "billing refund", "shipping damage"],
    },
    {
      k: 8,
      labels: [
        "firmware Wi-Fi bug",
        "billing refund",
        "shipping damage",
        "account deletion",
        "mobile dark mode",
        "warranty transfer",
        "promo code error",
        "retail store hours",
      ],
    },
    {
      k: 12,
      labels: [
        "firmware Wi-Fi bug",
        "billing refund",
        "shipping damage",
        "account deletion",
        "mobile dark mode",
        "warranty transfer",
        "promo code error",
        "retail store hours",
        "packaging recycling",
        "gift receipt",
        "career application",
        "press inquiry",
      ],
    },
  ],
});

export const LARGE_TAXONOMY_24 = Object.freeze([
  { label: "duplicate billing charge", description: "duplicate invoice or double payment charge" },
  { label: "subscription cancellation", description: "cancel recurring SaaS plan or renewal" },
  { label: "refund eligibility", description: "request money back or credit memo" },
  { label: "SSO SAML outage", description: "enterprise single sign-on certificate failure" },
  { label: "MFA lockout", description: "two-factor authentication recovery or lost device" },
  { label: "API token compromise", description: "leaked secret key or suspicious token access" },
  {
    label: "shipment physical damage",
    description: "crushed parcel or broken hardware on delivery",
  },
  {
    label: "customs clearance hold",
    description: "international package stuck in customs inspection",
  },
  {
    label: "missing delivery package",
    description: "tracking marked delivered but parcel missing",
  },
  { label: "GDPR erasure request", description: "right to be forgotten personal data deletion" },
  { label: "data residency compliance", description: "EU regional storage and DPA obligations" },
  {
    label: "SOC2 security audit",
    description: "vendor security questionnaire and compliance attestation",
  },
  { label: "browser memory leak", description: "tab crash or rising heap usage in browser" },
  {
    label: "CSV export escaping bug",
    description: "broken quotes or newline formatting in exports",
  },
  { label: "firmware connectivity drop", description: "IoT hardware losing Wi-Fi after update" },
  {
    label: "database failover latency",
    description: "elevated query latency during replica switch",
  },
  { label: "webhook retry storm", description: "duplicate webhook deliveries causing backoff" },
  { label: "rate limit throttling", description: "HTTP 429 quota exceeded on API endpoint" },
  { label: "accessibility keyboard trap", description: "focus navigation or screen reader issue" },
  {
    label: "localization translation typo",
    description: "incorrect UI text in non-English locale",
  },
  { label: "enterprise seat upgrade", description: "adding licenses or moving to annual tier" },
  { label: "partner referral inquiry", description: "reseller program or agency partnership" },
  { label: "press media interview", description: "journalist inquiry or analyst briefing" },
  { label: "security vulnerability disclosure", description: "responsible bug bounty report" },
]);

export const MULTIMODEL_CASES = Object.freeze([
  {
    id: "case-csv-bug",
    label: "Safari CSV Export Regression",
    text:
      "When downloading our weekly audit log as CSV, rows containing multi-line notes split across cells in Excel unless formula prefixes and embedded quotes are escaped.",
    template: "This engineering ticket reports {}.",
  },
  {
    id: "case-gdpr-dpa",
    label: "EU Erasure & Residency",
    text:
      "Our Frankfurt legal team needs confirmation that all customer telemetry is purged within 30 days of an Article 17 request and never leaves EU storage nodes.",
    template: "This compliance request concerns {}.",
  },
  {
    id: "case-sso-cert",
    label: "Expired Okta SAML Cert",
    text:
      "Employees cannot sign in since 08:00 UTC because the identity provider metadata throws SignatureVerificationError on every SAML assertion.",
    template: "This incident involves {}.",
  },
  {
    id: "case-token-leak",
    label: "Exposed Production Token",
    text:
      "A contributor accidentally pushed an active bearer token into a public fork and our audit feed just logged calls from an unknown IP block.",
    template: "This security alert indicates {}.",
  },
  {
    id: "case-wifi-firmware",
    label: "Smart Sensor Midnight Drop",
    text:
      "After flashing firmware v2.9, all warehouse temperature sensors disconnect from 5 GHz access points at 00:05 until manually rebooted.",
    template: "This hardware report describes {}.",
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
