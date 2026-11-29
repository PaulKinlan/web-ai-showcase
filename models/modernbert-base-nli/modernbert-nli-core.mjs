// Pure core logic, presets, parsers, and NLI scoring math for ModernBERT-Base NLI
// (onnx-community/ModernBERT-base-nli-ONNX, upstream tasksource/ModernBERT-base-nli).
// Zero DOM dependencies — shared across the Web Worker, all 5 frontend routes, and Node tests.

export const MODEL_ID = "onnx-community/ModernBERT-base-nli-ONNX";
export const UPSTREAM_MODEL = "tasksource/ModernBERT-base-nli";
export const BASE_ENCODER = "answerdotai/ModernBERT-base";
export const MODEL_TASK = "zero-shot-classification";
export const WASM_DTYPE = "q8";
export const WASM_BYTES = 150_873_420;
export const WASM_SIZE_MB = 150.87;
export const LICENSE_SPDX = "Apache-2.0";
export const MAX_POSITION_EMBEDDINGS = 2048;
export const MEASURED_TOKEN_CEILING = 3072;
export const DEFAULT_CONTEXT_CAP = 2048;
export const DEFAULT_HYPOTHESIS_TEMPLATE = "This text is about {}.";

// Stage 1 Multi-Model metadata (reuses ../../rampart-pii/worker.js)
export const RAMPART_MODEL_ID = "nationaldesignstudio/rampart";
export const RAMPART_DTYPE = "q4";
export const RAMPART_SIZE_MB = 14.7;
export const COMBINED_PACK_SIZE_MB = 165.6;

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
 * Resolve dynamic NLI class indices from model config `id2label` so entailment/neutral/contradiction
 * never assume a hardcoded index ordering across checkpoints.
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
 * Compute Shannon entropy in bits over a score distribution (normalizes positive scores if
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

// ── RFC 4180 Ragged-Safe CSV + Document Upload Parsers ───────────────────────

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

  return rows.filter((r) => r.some((cell) => String(cell).trim() !== ""));
}

const TEXT_COL_NAMES = new Set([
  "text",
  "body",
  "message",
  "clause",
  "content",
  "description",
  "ticket",
  "record",
  "document",
  "prompt",
]);
const TITLE_COL_NAMES = new Set(["title", "subject", "summary", "name", "heading"]);
const ID_COL_NAMES = new Set(["id", "ticket_id", "doc_id", "key", "ref"]);

/**
 * Parse uploaded .txt / .md / .csv / .json documents into normalized queue records
 * `[{ id, title, text }]`. Ragged CSV rows and single-column CSVs are supported gracefully.
 */
export function parseUploadedDocuments(
  rawText,
  filename = "upload.txt",
  { splitBlocks = false } = {},
) {
  const content = String(rawText ?? "").replace(/^\uFEFF/, "");
  if (!content.trim()) {
    throw new Error(`Uploaded file "${filename}" is empty.`);
  }
  const lower = String(filename || "").toLowerCase();
  const baseTitle = String(filename || "document").replace(/\.[^.]+$/, "") || "document";

  if (lower.endsWith(".json")) {
    let parsed;
    try {
      parsed = JSON.parse(content);
    } catch (err) {
      throw new Error(`Invalid JSON in "${filename}": ${err?.message || err}`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.documents)
      ? parsed.documents
      : Array.isArray(parsed?.records)
      ? parsed.records
      : Array.isArray(parsed?.items)
      ? parsed.items
      : Array.isArray(parsed?.tickets)
      ? parsed.tickets
      : null;

    if (!list) {
      if (
        parsed && typeof parsed === "object" &&
        typeof (parsed.text ?? parsed.body ?? parsed.content) === "string"
      ) {
        const body = String(parsed.text ?? parsed.body ?? parsed.content).trim();
        if (!body) throw new Error(`JSON object in "${filename}" has empty text.`);
        return [{
          id: String(parsed.id || "DOC-1"),
          title: String(parsed.title || parsed.subject || baseTitle),
          text: body,
        }];
      }
      throw new Error(
        'JSON upload must be an array or an object with "documents", "records", "items", or "text".',
      );
    }

    const out = [];
    list.forEach((item, idx) => {
      if (typeof item === "string") {
        const t = item.trim();
        if (t) out.push({ id: `DOC-${idx + 1}`, title: `${baseTitle} #${idx + 1}`, text: t });
      } else if (item && typeof item === "object") {
        const body = String(
          item.text ?? item.body ?? item.message ?? item.clause ?? item.content ?? "",
        ).trim();
        if (body) {
          out.push({
            id: String(item.id || `DOC-${idx + 1}`),
            title: String(item.title || item.subject || item.name || `${baseTitle} #${idx + 1}`),
            text: body,
          });
        }
      }
    });
    if (!out.length) throw new Error(`No non-empty text records found in "${filename}".`);
    return out;
  }

  if (lower.endsWith(".csv")) {
    const rows = parseRaggedCsv(content);
    if (!rows.length) throw new Error(`No rows found in CSV "${filename}".`);
    const first = rows[0].map((c) => String(c).trim().toLowerCase());
    const looksLikeHeader = first.some((c) =>
      TEXT_COL_NAMES.has(c) || TITLE_COL_NAMES.has(c) || ID_COL_NAMES.has(c)
    );
    const headers = looksLikeHeader ? first : [];
    const dataRows = looksLikeHeader ? rows.slice(1) : rows;
    if (!dataRows.length) {
      throw new Error(`CSV "${filename}" contains a header row with no data rows.`);
    }

    let textIdx = headers.findIndex((h) => TEXT_COL_NAMES.has(h));
    const titleIdx = headers.findIndex((h) => TITLE_COL_NAMES.has(h));
    const idIdx = headers.findIndex((h) => ID_COL_NAMES.has(h));

    if (textIdx < 0) {
      // Pick the widest average-length column across data rows (handles ragged rows safely).
      const maxCols = Math.max(...dataRows.map((r) => r.length));
      let bestCol = 0;
      let bestAvg = -1;
      for (let c = 0; c < maxCols; c++) {
        if (c === idIdx || c === titleIdx) continue;
        const avg = dataRows.reduce((sum, r) => sum + String(r[c] ?? "").trim().length, 0) /
          dataRows.length;
        if (avg > bestAvg) {
          bestAvg = avg;
          bestCol = c;
        }
      }
      textIdx = bestCol;
    }

    const out = [];
    dataRows.forEach((r, idx) => {
      let body = String(r[textIdx] ?? "").trim();
      if (!body && r.length > 0 && r.length <= textIdx) {
        const fallbackIdx = r.length - 1;
        if (fallbackIdx !== idIdx) body = String(r[fallbackIdx] ?? "").trim();
      }
      if (!body) return;
      const id = idIdx >= 0 && String(r[idIdx] ?? "").trim()
        ? String(r[idIdx]).trim()
        : `CSV-${idx + 1}`;
      const title = titleIdx >= 0 && String(r[titleIdx] ?? "").trim()
        ? String(r[titleIdx]).trim()
        : `${baseTitle} #${idx + 1}`;
      out.push({ id, title, text: body });
    });
    if (!out.length) throw new Error(`No non-empty text cells found in CSV "${filename}".`);
    return out;
  }

  if (lower.endsWith(".md") || lower.endsWith(".markdown")) {
    const sections = content.split(/\n(?=#{1,3}\s+)/);
    const out = [];
    sections.forEach((sec, idx) => {
      const lines = sec.trim().split("\n");
      const firstLine = lines[0] || "";
      const m = firstLine.match(/^#{1,3}\s+(.+)$/);
      const title = m ? m[1].trim() : `${baseTitle}${sections.length > 1 ? ` §${idx + 1}` : ""}`;
      const body = (m ? lines.slice(1).join("\n") : sec).trim();
      if (body) out.push({ id: `MD-${idx + 1}`, title, text: body });
    });
    if (out.length) return out;
  }

  if (splitBlocks) {
    const parts = content.split(/\n\s*\n+/).map((s) => s.trim()).filter(Boolean);
    if (parts.length > 1) {
      return parts.map((text, idx) => ({
        id: `TXT-${idx + 1}`,
        title: `${baseTitle} #${idx + 1}`,
        text,
      }));
    }
  }

  return [{
    id: "DOC-1",
    title: baseTitle,
    text: content.trim(),
  }];
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const LONG_POLICY_PREAMBLE =
  "MASTER SERVICES AND DATA PROCESSING ADDENDUM (SECTION 1 TO SECTION 8). " +
  "1. Scope and Definitions. This Addendum governs all hosted analytics, customer support workflows, and regional replication nodes operated by Northwind Cloud Systems on behalf of the Contracting Entity. " +
  "All capitalized terms not otherwise defined herein carry the meaning set forth in the Master Subscription Agreement dated January 15, 2026. " +
  "2. Operational Availability and Continuity. Service Level Objectives require ninety-nine point nine percent monthly uptime across primary availability zones, excluding scheduled Sunday maintenance windows announced seventy-two hours in advance. " +
  "Quarterly disaster recovery drills validate failover between Frankfurt and Dublin storage clusters with encrypted snapshots rotated every twenty-four hours using AES-256-GCM keys managed in hardware security modules. " +
  "3. Subprocessor Registry and Audit Rights. The Vendor maintains an up-to-date list of infrastructure subprocessors and provides thirty calendar days written notice prior to onboarding any new subprocessor with access to workspace metadata. " +
  "Annual SOC 2 Type II and ISO 27001 attestation reports are made available upon written request under mutual non-disclosure terms. " +
  "4. General Confidentiality and Billing Terms. Standard invoices are payable net thirty days from receipt, and each party shall protect confidential commercial pricing schedules with at least reasonable care during the subscription term and for three years thereafter. " +
  "5. Security Telemetry and Log Integrity. Administrative access logs are immutable for ninety days and exportable in JSON format to the customer SIEM endpoint without extra egress fees. " +
  "6. Network Segmentation and Endpoint Hardening. Production Kubernetes worker nodes reside in isolated private subnets with mutual TLS between internal microservices, strict egress allowlists, and automated CVE patching on a fourteen-day remediation cadence for critical advisories. " +
  "7. Personnel Vetting and Access Governance. Every engineer granted break-glass production support privileges completes annual security awareness training, background verification permitted by local law, and phishing-resistant FIDO2 hardware key enrollment with quarterly entitlement reviews. " +
  "8. Change Management and Configuration Drift. Infrastructure manifests are versioned in signed Git repositories, peer-reviewed by two maintainers prior to deployment, and continuously reconciled against approved baseline policies across all European and North American regions. " +
  "9. Third-Party Dependency Hygiene and Vulnerability Scanning. Container images and client libraries undergo automated software bill of materials generation, cryptographic provenance verification, and weekly dependency audit checks prior to release promotion. " +
  "10. Data Residency and Cross-Border Transfer Safeguards. Customer workspaces pinned to European Union control planes store primary records and encrypted disaster-recovery replicas strictly inside Frankfurt and Dublin data centers under Standard Contractual Clauses. " +
  "11. Business Continuity Testing and Customer Communications. Tabletop incident response exercises run semi-annually with executive sign-off, and affected enterprise administrators receive written post-incident root-cause summaries within five business days. ";

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "ticket",
    label: "Support ticket",
    text:
      "My package was supposed to arrive on Monday and it is now Thursday with no tracking update or carrier scan.",
    labels: "shipping delay, billing problem, product feedback, technical support, refund request",
    template: "This text is about {}.",
    multiLabel: false,
  },
  {
    id: "gdpr-clause",
    label: "GDPR compliance clause",
    text:
      "The processor shall erase or return all biometric templates and personal identifiers within 30 calendar days following contract termination, unless statutory retention applies.",
    labels: "data deletion obligation, consent requirement, breach notification, financial penalty",
    template: "This clause imposes a {}.",
    multiLabel: false,
  },
  {
    id: "long-policy",
    label: "Long policy (>600 tok)",
    text: LONG_POLICY_PREAMBLE +
      "SECTION 6 CRITICAL EXCEPTION: The Vendor is strictly prohibited from retaining biometric templates or facial geometry vectors after contract termination and must permanently purge them within seven days.",
    labels:
      "prohibits biometric retention, allows unlimited biometric storage, covers pricing discounts",
    template: "This policy {}.",
    multiLabel: false,
  },
  {
    id: "auth-bug",
    label: "Security & SSO bug",
    text:
      "SSO login succeeds on desktop Chrome, but SAML session cookies expire immediately on iOS Safari after the v4.2 patch and lock out field engineers.",
    labels: "authentication bug, feature request, performance regression, billing issue",
    template: "This report describes a {}.",
    multiLabel: true,
  },
]);

export const BASICS_TEMPLATE_PRESETS = Object.freeze([
  "This text is about {}.",
  "The sentiment of this review is {}.",
  "This clause imposes a {} obligation.",
  "The primary customer intent is {}.",
]);

export const BASICS_PASSAGES = Object.freeze([
  {
    id: "sla-credit",
    label: "Service SLA & Refund",
    text:
      "Because the regional gateway remained down for six hours beyond our SLA target, the customer is entitled to an automatic 25% invoice credit on next month's bill.",
    labels: "billing credit, positive praise, technical bug, mandatory compliance",
  },
  {
    id: "product-review",
    label: "Mixed Product Review",
    text:
      "The mechanical keyboard feels phenomenal to type on, yet the wireless receiver drops packets whenever my laptop sits more than two feet away.",
    labels: "positive quality, hardware defect, shipping delay, refund demand",
  },
  {
    id: "retention-rule",
    label: "Data Retention Clause",
    text:
      "All access audit logs must be retained in immutable WORM storage for at least seven years and produced within 48 hours of a regulator subpoena.",
    labels: "record-keeping, marketing opt-in, voluntary guideline, termination",
  },
]);

export const LENGTH_AUDIT_SCENARIOS = Object.freeze([
  {
    id: "biometric-tail",
    label: "Tail Clause · Biometric Purge (256 → 512 → 1,024+ tok)",
    preambleSentence:
      "The vendor shall maintain encrypted regional backups, rotate HSM keys quarterly, and publish standard uptime metrics in the customer portal. ",
    tailClause:
      "CRITICAL EXCEPTION: The vendor is strictly prohibited from retaining biometric templates after contract termination and must purge them within 7 days.",
    labels: ["prohibits biometric retention", "allows unlimited biometric storage"],
    expectedWinner: "prohibits biometric retention",
    template: "This policy {}.",
  },
  {
    id: "breach-sla-tail",
    label: "Tail Clause · 24h Breach Notice (256 → 512 → 1,024+ tok)",
    preambleSentence:
      "Standard commercial terms cover annual seat true-ups, invoice net-30 settlement, and mutual confidentiality of pricing tiers. ",
    tailClause:
      "INCIDENT RULE: Processor must notify the data controller within 24 hours of confirming any unauthorized personal data disclosure.",
    labels: ["requires 24-hour breach notification", "exempts vendor from reporting incidents"],
    expectedWinner: "requires 24-hour breach notification",
    template: "This agreement {}.",
  },
]);

export const PRACTICAL_LABELS =
  "data privacy & GDPR, security incident, billing & refund, shipping & logistics, technical support";

export const PRACTICAL_QUEUE = Object.freeze([
  {
    id: "TKT-101",
    title: "EU User Erasure Request",
    text:
      "Please delete all personal profile history, IP logs, and analytics identifiers tied to my account under GDPR Article 17 before Friday.",
  },
  {
    id: "TKT-102",
    title: "Exposed S3 Bucket Alert",
    text:
      "Our researcher discovered an unauthenticated staging bucket leaking customer invoice PDFs and API bearer tokens over public HTTPS.",
  },
  {
    id: "TKT-103",
    title: "Duplicate Card Charge",
    text:
      "My corporate Visa was billed twice for invoice #88412 this morning — please reverse the duplicate $490 charge immediately.",
  },
  {
    id: "TKT-104",
    title: "Stalled Freight Tracking",
    text:
      "The pallet left the Rotterdam warehouse six days ago and customs status has been stuck on 'awaiting carrier manifest' since Tuesday.",
  },
  {
    id: "TKT-105",
    title: "OIDC Callback Crash",
    text:
      "After upgrading the SDK to 3.7.5, OIDC callback validation throws InvalidStateError whenever users open two browser tabs simultaneously.",
  },
  {
    id: "POL-106",
    title: "Long Vendor DPA (>600 tok)",
    text: LONG_POLICY_PREAMBLE +
      "SECTION 6 DATA SUBJECT RIGHTS: Subprocessors must forward any GDPR erasure or portability request to the Controller within 48 hours and purge shadow backups within 30 days.",
  },
]);

export const WILD_NEGATION_PROBES = Object.freeze([
  {
    id: "double-negation",
    category: "Double Negation",
    premise:
      "It is not unreasonable to conclude that the production outage was not caused by a DNS misconfiguration.",
    labels: ["unrelated to DNS misconfiguration", "caused by DNS misconfiguration"],
    expected: "unrelated to DNS misconfiguration",
    template: "The outage was {}.",
    note: "Tests stacked 'not unreasonable' + 'not caused by' scope resolution.",
  },
  {
    id: "conditional-unless",
    category: "Conditional If / Unless",
    premise:
      "Engineers may export unencrypted archives only if written CISO approval is logged, unless the workspace holds regulated health records.",
    labels: ["conditional or restricted export", "unrestricted export allowed"],
    expected: "conditional or restricted export",
    template: "This policy permits {}.",
    note: "Tests exception logic ('only if ... unless ...').",
  },
  {
    id: "on-device-negation",
    category: "Negation Flip",
    premise:
      "All biometric embeddings are computed strictly inside the local browser tab and are never transmitted to external cloud servers.",
    labels: ["local-only processing", "cloud telemetry upload", "third-party data sale"],
    expected: "local-only processing",
    template: "This architecture uses {}.",
    note:
      "Tests whether 'never transmitted to external cloud servers' suppresses cloud-upload distractors.",
  },
  {
    id: "temporal-sla",
    category: "Quantitative SLA",
    premise:
      "The vendor notified the controller 96 hours after confirming the breach, exceeding the mandatory 72-hour statutory deadline.",
    labels: ["SLA deadline breach", "SLA compliant reporting", "no incident occurred"],
    expected: "SLA deadline breach",
    template: "This event represents {}.",
    note: "Tests numeric reasoning: 96 hours > 72 hours -> breach, not compliant.",
  },
]);

export const WILD_DILUTION_PRESET = Object.freeze({
  premise:
    "Our EU subsidiary requests immediate deletion of all archived support transcripts containing customer passport scans under GDPR Article 17.",
  template: "This request concerns {}.",
  tiers: [
    {
      k: 3,
      labels: ["data privacy & GDPR", "billing & refunds", "hardware repair"],
    },
    {
      k: 8,
      labels: [
        "data privacy & GDPR",
        "billing & refunds",
        "hardware repair",
        "shipping logistics",
        "sales outreach",
        "office facilities",
        "payroll tax",
        "brand design",
      ],
    },
    {
      k: 12,
      labels: [
        "data privacy & GDPR",
        "billing & refunds",
        "hardware repair",
        "shipping logistics",
        "sales outreach",
        "office facilities",
        "payroll tax",
        "brand design",
        "travel expense",
        "inventory stock",
        "event catering",
        "social media",
      ],
    },
  ],
  expectedTop: "data privacy & GDPR",
});

export const WILD_NEEDLE_PRESET = Object.freeze({
  needle:
    "CRITICAL OVERRIDE: Biometric faceprints are strictly banned and must be deleted within 24 hours.",
  fillerSentence:
    "Quarterly service reviews cover regional uptime targets, invoice billing schedules, and general support escalation contacts. ",
  labels: ["biometric faceprints are banned", "biometric faceprints are stored permanently"],
  expectedTop: "biometric faceprints are banned",
  template: "This policy states that {}.",
  positions: [0.1, 0.5, 0.9],
});

/**
 * Build a multi-sentence document with `needle` inserted at fractional position `posFrac` in [0, 1].
 */
export function buildNeedlePremise(fillerSentences, needle, posFrac = 0.5) {
  const base = Array.isArray(fillerSentences) ? fillerSentences.filter(Boolean) : [];
  const cleanNeedle = String(needle ?? "").trim();
  const clamped = Math.max(0, Math.min(1, Number(posFrac) || 0));
  const insertAt = Math.round(clamped * base.length);
  const parts = [...base.slice(0, insertAt), cleanNeedle, ...base.slice(insertAt)].filter(Boolean);
  const text = parts.join(" ");
  const charOffset = text.indexOf(cleanNeedle);
  return {
    text,
    insertAt,
    sentenceCount: parts.length,
    charOffset,
    posFrac: clamped,
  };
}

export const MULTIMODEL_LABELS =
  "GDPR erasure & privacy rights, PCI-DSS payment card exposure, HIPAA health data breach, security vulnerability report, public product question";

export const MULTIMODEL_TEMPLATE = "This redacted record involves {}.";

export const MULTIMODEL_PRESETS = Object.freeze([
  {
    id: "gdpr-erasure",
    label: "GDPR Erasure (EU PII)",
    text:
      "Customer Elena Navarro (elena.navarro@example.org, +34-611-002-194, Calle Mayor 42, Madrid 28013) demands full GDPR Article 17 erasure of her account logs and passport scan ID-8841-9920 within 30 days.",
  },
  {
    id: "pci-dispute",
    label: "PCI-DSS Bank Exposure",
    text:
      "Urgent escalation for Marcus Vance (marcus.vance@example.org): unmasked bank account DE89 3704 0044 0532 0130 00 and routing 021000021 appeared in our billing export CSV.",
  },
  {
    id: "hipaa-intake",
    label: "HIPAA Patient Dispatch",
    text:
      "Clinic coordinator Priya Patel (+1-415-555-0192, 742 Evergreen Terrace, Berkeley CA 94704) reported that patient intake records tied to SSN 472-81-0094 were emailed to the wrong clinic.",
  },
  {
    id: "public-question",
    label: "Public Docs Inquiry",
    text:
      "Hello team, does the new ModernBERT tokenizer support 2,048-token documents out of the box when running under WebAssembly quantization?",
  },
]);

/**
 * Summarize Practical routing queue metrics & category counts for a confidence threshold.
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

/**
 * Compute template rank agreement & score spread across multiple hypothesis templates on one text.
 */
export function summarizeTemplateSensitivity(runs) {
  const list = Array.isArray(runs) ? runs.filter((r) => r?.scored?.length) : [];
  if (!list.length) {
    return {
      winners: [],
      uniqueWinners: 0,
      consensusPct: 0,
      maxTopSpread: 0,
      flipped: false,
    };
  }
  const winners = list.map((r) => r.scored[0].label);
  const counts = new Map();
  for (const w of winners) counts.set(w, (counts.get(w) || 0) + 1);
  const maxVotes = Math.max(...counts.values());
  const topScores = list.map((r) => r.scored[0].score);
  const maxTopSpread = Math.max(...topScores) - Math.min(...topScores);
  return {
    winners,
    uniqueWinners: counts.size,
    consensusPct: Math.round((maxVotes / list.length) * 100),
    maxTopSpread,
    flipped: counts.size > 1,
  };
}
