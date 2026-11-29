// Pure, Node-testable domain core for Contract Desk (/showcases/contract-desk/, contract.webai.show).
// Zero DOM or browser globals: runs identically in browsers, Web Workers, and Node unit tests.

export const STAGE1_UPSTREAM = "dslim/distilbert-NER";
export const STAGE1_REPO = "onnx-community/distilbert-NER-ONNX";
export const STAGE1_TASK = "token-classification";
export const STAGE1_DTYPE = "q8";
export const STAGE1_SIZE_MB = 65.77;
export const STAGE1_LICENSE = "Apache-2.0";

export const STAGE2_UPSTREAM = "MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary";
export const STAGE2_REPO = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_TASK = "zero-shot-classification";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 87.25;
export const STAGE2_LICENSE = "MIT";

export const STAGE3_UPSTREAM = "distilbert/distilbert-base-uncased-distilled-squad";
export const STAGE3_REPO = "Xenova/distilbert-base-uncased-distilled-squad";
export const STAGE3_TASK = "question-answering";
export const STAGE3_DTYPE = "q8";
export const STAGE3_SIZE_MB = 66.98;
export const STAGE3_LICENSE = "Apache-2.0";

export const TOTAL_PACK_SIZE_MB = 220;
export const MAX_UPLOAD_BYTES = 2 * 1024 * 1024;
export const MAX_CLAUSES = 40;
export const DEFAULT_RISK_THRESHOLD = 0.5;
export const DEFAULT_QA_TOPK = 5;
export const DEFAULT_QA_MAX_ANSWER_LEN = 18;

export const DISCLAIMER_TEXT =
  "Educational multi-model legal-NLP demonstration (DistilBERT-NER + DeBERTa-v3 NLI + DistilBERT SQuAD) — NOT legal advice or a substitute for qualified counsel.";

export const CLAUSE_RISK_SPECS = Object.freeze([
  Object.freeze({
    label: "Uncapped Liability",
    shortLabel: "Liability",
    weight: 1.35,
    redlineHint:
      "Cap aggregate liability at 12 months of fees and require mutual consequential-damage waivers.",
  }),
  Object.freeze({
    label: "Auto-Renewal Lock-In",
    shortLabel: "Auto-Renew",
    weight: 1.05,
    redlineHint:
      "Shorten non-renewal notice window to 30 days and require written renewal reminder.",
  }),
  Object.freeze({
    label: "Broad IP Assignment",
    shortLabel: "IP Scope",
    weight: 1.25,
    redlineHint:
      "Restrict license grants strictly to service delivery and exclude pre-existing customer IP.",
  }),
  Object.freeze({
    label: "Unilateral Amendment",
    shortLabel: "Unilateral",
    weight: 1.15,
    redlineHint:
      "Require mutual written amendment signed by both parties for material commercial changes.",
  }),
  Object.freeze({
    label: "Mandatory Arbitration",
    shortLabel: "Arbitration",
    weight: 0.9,
    redlineHint:
      "Allow court relief for IP/confidentiality injunctions or mutually select neutral venue.",
  }),
  Object.freeze({
    label: "Third-Party Data Sharing",
    shortLabel: "Data Share",
    weight: 1.2,
    redlineHint:
      "Prohibit external model training and restrict sharing to vetted subprocessors under NDA.",
  }),
  Object.freeze({
    label: "Termination Asymmetry",
    shortLabel: "Termination",
    weight: 1.1,
    redlineHint:
      "Align termination-for-convenience notice and cure windows bilaterally with pro-rata refunds.",
  }),
]);

export const CLAUSE_RISK_LABELS = Object.freeze(CLAUSE_RISK_SPECS.map((s) => s.label));

export const RISK_POSTURE_MODES = Object.freeze([
  Object.freeze({ id: "strict", label: "Strict 0.35", threshold: 0.35 }),
  Object.freeze({ id: "balanced", label: "Balanced 0.50", threshold: 0.5 }),
  Object.freeze({ id: "permissive", label: "Permissive 0.70", threshold: 0.7 }),
]);

export const DEFAULT_QA_QUESTIONS = Object.freeze([
  Object.freeze({
    id: "notice-period",
    label: "Non-renewal notice",
    question: "Notice period for non-renewal?",
  }),
  Object.freeze({
    id: "liability-cap",
    label: "Maximum liability cap",
    question: "Maximum liability cap?",
  }),
  Object.freeze({
    id: "governing-law",
    label: "Governing law & venue",
    question: "Governing law and venue?",
  }),
  Object.freeze({
    id: "ip-ownership",
    label: "IP ownership & license",
    question: "Who owns newly created intellectual property?",
  }),
  Object.freeze({
    id: "data-sharing",
    label: "Data sharing & subprocessors",
    question: "How is customer data shared with third parties?",
  }),
  Object.freeze({
    id: "termination-rights",
    label: "Termination & cure window",
    question: "How may a party terminate for cause or convenience?",
  }),
]);

// ── 4 Realistic Preset Contracts with Contrasting Risk Traps ─────────────────

const PRESET_SAAS_MSA = [
  "1. Parties & Scope. This Master Subscription Agreement is entered into between Northstar Cloud Inc., a Delaware corporation in Austin, Texas, and Meridian Logistics Corp. General Counsel Elena Navarro signed on behalf of Meridian Logistics Corp.",
  "2. Term & Auto-Renewal Lock-In. The initial subscription term is thirty-six (36) months and shall automatically renew for successive twenty-four (24) month periods unless Meridian Logistics Corp. delivers certified written non-renewal notice at least ninety (90) days prior to expiration.",
  "3. Limitation of Liability & Carveouts. Northstar Cloud Inc.'s maximum aggregate liability under this Agreement is capped at fees paid during the preceding one (1) month, whereas Customer indemnification obligations for data claims, feedback, and security incidents remain completely uncapped without dollar limit.",
  "4. Intellectual Property & Telemetry License. Customer grants Northstar Cloud Inc. a perpetual, irrevocable, royalty-free, worldwide license to use, modify, commercialize, and train machine learning models on Customer inputs, usage telemetry, and derivative works, and Customer waives moral rights in any submitted suggestions.",
  "5. Unilateral Terms Modification & Data Sharing. Northstar Cloud Inc. may amend pricing, service level credits, and acceptable use policies at any time by posting revised terms to its website, and may share aggregated or pseudonymous workspace records with third-party marketing partners and external analytics vendors without prior consent.",
  "6. Asymmetric Termination, Arbitration & Governing Law. Northstar Cloud Inc. may suspend or terminate this Agreement for convenience upon five (5) days email notice with no fee refund, while Customer may only terminate for uncured material breach after a sixty (60) day cure period. All disputes shall be resolved exclusively by mandatory binding arbitration before the American Arbitration Association in Wilmington, Delaware under Delaware law.",
].join("\n\n");

const PRESET_MUTUAL_NDA = [
  "1. Parties & Purpose. This Mutual Non-Disclosure Agreement is entered into between Cascade Robotics Ltd., headquartered in Seattle, Washington, and Solace Semiconductors GmbH, located in Munich, Germany, represented by Marcus Lindqvist, to evaluate a joint hardware prototyping partnership.",
  "2. Definition & Standard Exclusions. Confidential Information excludes information that is publicly available without breach, independently developed without reference to the Disclosing Party's materials, or rightfully obtained from a third party without confidentiality restrictions.",
  "3. Mutual Confidentiality & Zero External Sharing. Neither party may disclose Confidential Information to third-party marketing firms or unauthorized subcontractors, and each party shall apply at least reasonable care and restrict access strictly to employees bound by written confidentiality obligations.",
  "4. No IP Transfer & Bilateral Termination. Each party retains sole ownership of all pre-existing and newly developed intellectual property, and no license or assignment is granted by implication. Either party may terminate this Agreement upon thirty (30) days written notice, while confidentiality duties survive for two (2) years.",
  "5. Liability Cap, Remedies & Governing Law. Direct damages for breach are capped at five hundred thousand dollars ($500,000) except for intentional misappropriation, and either party may seek injunctive relief in court. This Agreement is governed by the laws of the State of New York with exclusive venue in Manhattan, New York.",
].join("\n\n");

const PRESET_ENTERPRISE_DPA = [
  "1. Controller, Processor & Subcontractors. This Data Processing Addendum binds Helvetia BioSystems AG in Zurich, Switzerland (Controller) and Harborline AI Systems Ltd. in London, United Kingdom (Processor), overseen by Data Protection Officer Clara Lindholm.",
  "2. Third-Party Subprocessors & Secondary Training. Harborline AI Systems Ltd. may transfer personal records and diagnostic logs to unaffiliated third-party cloud subprocessors, enrichment brokers, and AI research affiliates across international regions for service optimization and foundation model tuning without prior written approval.",
  "3. Unilateral Subprocessor & Security Updates. Harborline AI Systems Ltd. may unilaterally update its authorized subprocessor list and security safeguards upon ten (10) days notice via an online portal, and continued API usage constitutes irrevocable acceptance of the modified processing terms.",
  "4. Uncapped Indemnity & Liability Allocation. Helvetia BioSystems AG agrees to indemnify Harborline AI Systems Ltd. without any monetary cap for regulatory fines, third-party claims, and data subject demands arising from Controller instructions, whereas Harborline's maximum liability cap is limited to fifty thousand dollars ($50,000).",
  "5. Breach Notification, Termination & Venue. Processor shall notify Controller within forty-eight (48) hours of confirming a personal data breach. Only Harborline AI Systems Ltd. may terminate for convenience on fifteen (15) days notice, and disputes are governed by the laws of England and Wales in the courts of London, United Kingdom.",
].join("\n\n");

const PRESET_CREATOR_LICENSE = [
  "1. Contracting Parties. This Creator Content & Likeness Agreement is executed between Apex Studio Media LLC in Los Angeles, California, and independent filmmaker Sofia Castellanos residing in Toronto, Canada.",
  "2. Broad Perpetual IP Assignment. Creator irrevocably assigns to Apex Studio Media LLC all worldwide copyright, moral rights, voice and likeness rights, raw project files, and future derivative adaptations in perpetuity across all media formats now known or hereafter devised.",
  "3. Auto-Renewal Lock-In & Exclusivity. This Agreement remains active for an initial term of two (2) years and automatically renews for consecutive three (3) year exclusivity terms unless Creator sends notarized written non-renewal notice at least one hundred twenty (120) days before term end.",
  "4. Unilateral Royalty Changes & Third-Party Syndication. Apex Studio Media LLC may unilaterally revise revenue-share tiers and payout thresholds upon seven (7) days portal posting, and may sublicense Creator analytics, contact details, and audience behavioral profiles to third-party ad networks.",
  "5. Asymmetric Termination, Arbitration & Governing Law. Apex Studio Media LLC may terminate this Agreement immediately for any reason without severance, whereas Creator has no early exit right and forfeits accrued royalties upon dispute. All claims are subject to mandatory binding arbitration in Los Angeles under California law.",
].join("\n\n");

export const CONTRACT_PRESETS = Object.freeze([
  Object.freeze({
    id: "saas-msa",
    label: "SaaS Enterprise MSA",
    badge: "Multi-Trap",
    summary: "6 clauses · Auto-renew, uncapped indemnity, IP & unilateral terms",
    fileName: "northstar-meridian-msa.txt",
    rawText: PRESET_SAAS_MSA,
  }),
  Object.freeze({
    id: "mutual-nda",
    label: "Mutual Hardware NDA",
    badge: "Balanced",
    summary: "5 clauses · Clean bilateral IP, $500K cap, 30-day exit control",
    fileName: "cascade-solace-nda.txt",
    rawText: PRESET_MUTUAL_NDA,
  }),
  Object.freeze({
    id: "enterprise-dpa",
    label: "Enterprise AI DPA",
    badge: "Data Risk",
    summary: "5 clauses · Subprocessor data sharing, $50K cap vs uncapped indemnity",
    fileName: "helvetia-harborline-dpa.txt",
    rawText: PRESET_ENTERPRISE_DPA,
  }),
  Object.freeze({
    id: "creator-license",
    label: "Creator IP & Likeness",
    badge: "IP Trap",
    summary: "5 clauses · Perpetual assignment, 120-day lock-in, unilateral royalties",
    fileName: "apex-castellanos-license.txt",
    rawText: PRESET_CREATOR_LICENSE,
  }),
]);

export function getContractPresetById(id) {
  return CONTRACT_PRESETS.find((p) => p.id === id) || null;
}

// ── RFC 4180 CSV & Multi-Format Ingestion ────────────────────────────────────

function parseRfc4180Csv(rawText) {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;
  let i = 0;
  const s = String(rawText ?? "");

  while (i < s.length) {
    const ch = s[i];
    if (inQuotes) {
      if (ch === '"') {
        if (s[i + 1] === '"') {
          field += '"';
          i += 2;
        } else {
          inQuotes = false;
          i += 1;
        }
      } else {
        field += ch;
        i += 1;
      }
    } else if (ch === '"') {
      if (field.length > 0) {
        throw new Error("Malformed CSV: unexpected quote inside unquoted field.");
      }
      inQuotes = true;
      i += 1;
    } else if (ch === ",") {
      row.push(field);
      field = "";
      i += 1;
    } else if (ch === "\r" || ch === "\n") {
      row.push(field);
      field = "";
      if (row.some((cell) => cell.trim() !== "")) rows.push(row);
      row = [];
      if (ch === "\r" && s[i + 1] === "\n") i += 2;
      else i += 1;
    } else {
      field += ch;
      i += 1;
    }
  }

  if (inQuotes) throw new Error("Malformed CSV: unterminated quoted field.");
  row.push(field);
  if (row.some((cell) => cell.trim() !== "")) rows.push(row);
  return rows;
}

function chooseCsvClauseColumn(headerRow, dataRows) {
  const preferred = /^(clause|clause_text|text|body|provision|content|section_text|paragraph)$/i;
  for (let c = 0; c < headerRow.length; c++) {
    if (preferred.test(String(headerRow[c] || "").trim())) return c;
  }
  let bestIdx = 0;
  let bestScore = -1;
  for (let c = 0; c < headerRow.length; c++) {
    let totalLen = 0;
    for (const r of dataRows) totalLen += String(r[c] ?? "").trim().length;
    if (totalLen > bestScore) {
      bestScore = totalLen;
      bestIdx = c;
    }
  }
  return bestIdx;
}

function stripMarkdownHeadingPrefix(line) {
  return String(line ?? "").replace(/^#{1,6}\s+/, "").trim();
}

/**
 * Validate and normalize an uploaded or pasted contract (.txt, .md, .markdown, .csv, .json).
 */
export function parseContractUpload(rawText, fileName = "") {
  const raw = String(rawText ?? "");
  if (raw.includes("\u0000")) {
    throw new Error("Input contains invalid NUL bytes.");
  }
  const lower = String(fileName || "").toLowerCase();
  if (
    /\.(png|jpe?g|webp|gif|avif|bmp|ico|pdf|zip|gz|tar|mp3|wav|ogg|mp4|webm|wasm|onnx|bin|docx?)$/i
      .test(lower)
  ) {
    throw new Error(
      `Unsupported binary file "${fileName}". Upload a .txt, .md, .markdown, .csv, or .json contract.`,
    );
  }
  const trimmed = raw.trim();
  if (!trimmed) {
    throw new Error("Contract input is empty.");
  }

  let format = "txt";
  if (lower.endsWith(".json")) format = "json";
  else if (lower.endsWith(".csv")) format = "csv";
  else if (lower.endsWith(".md") || lower.endsWith(".markdown")) format = "md";
  else if (trimmed.startsWith("{") || trimmed.startsWith("[")) format = "json";

  if (format === "json") {
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      throw new Error("Invalid JSON contract payload.");
    }
    if (typeof parsed === "string") {
      return { format: "json", text: parsed.trim() };
    }
    if (Array.isArray(parsed)) {
      const parts = parsed
        .map((item, idx) => {
          if (typeof item === "string") return item.trim();
          if (item && typeof item === "object") {
            const num = item.clauseNumber || item.section || `${idx + 1}.`;
            const head = item.heading || item.title ? `${item.heading || item.title}. ` : "";
            const body = item.text || item.clause || item.body || item.content || "";
            return body ? `${num} ${head}${String(body).trim()}`.trim() : "";
          }
          return "";
        })
        .filter(Boolean);
      if (!parts.length) throw new Error("JSON array contained zero contract clauses.");
      return { format: "json", text: parts.join("\n\n") };
    }
    if (parsed && typeof parsed === "object") {
      if (Array.isArray(parsed.clauses)) {
        const parts = parsed.clauses
          .map((c, idx) => {
            if (typeof c === "string") return c.trim();
            if (c && typeof c === "object") {
              const num = c.clauseNumber || c.section || `${idx + 1}.`;
              const head = c.heading || c.title ? `${c.heading || c.title}. ` : "";
              const body = c.text || c.clause || c.body || c.content || "";
              return body ? `${num} ${head}${String(body).trim()}`.trim() : "";
            }
            return "";
          })
          .filter(Boolean);
        if (!parts.length) throw new Error("JSON clauses array is empty.");
        return { format: "json", text: parts.join("\n\n") };
      }
      const single = parsed.text || parsed.contract || parsed.body || parsed.content;
      if (typeof single === "string" && single.trim()) {
        return { format: "json", text: single.trim() };
      }
    }
    throw new Error("JSON object must contain contract text or a clauses array.");
  }

  if (format === "csv") {
    const rows = parseRfc4180Csv(trimmed);
    if (rows.length < 2) {
      throw new Error("CSV contains zero contract clause rows.");
    }
    const headers = rows[0];
    const dataRows = rows.slice(1);
    const colIdx = chooseCsvClauseColumn(headers, dataRows);
    const titleIdx = headers.findIndex((h) =>
      /^(section|clause_id|title|heading|number)$/i.test(h)
    );
    const lines = dataRows
      .map((r, idx) => {
        const body = String(r[colIdx] ?? "").trim();
        if (!body) return "";
        const prefix = titleIdx >= 0 && r[titleIdx]
          ? `${String(r[titleIdx]).trim()} `
          : `${idx + 1}. `;
        return /^\d+\.|^section\s+\d+/i.test(body) ? body : `${prefix}${body}`;
      })
      .filter(Boolean);
    if (!lines.length) throw new Error("CSV clause column contained no text.");
    return { format: "csv", text: lines.join("\n\n") };
  }

  if (format === "md") {
    const normalized = trimmed
      .split(/\r?\n/)
      .map((line) => stripMarkdownHeadingPrefix(line))
      .join("\n");
    return { format: "md", text: normalized };
  }

  return { format: "txt", text: trimmed };
}

// ── Deterministic Clause Segmentation & Numbering ────────────────────────────

const CLAUSE_HEAD_RE =
  /^(?:(?:Section|Article|Clause)\s+([0-9]+(?:\.[0-9]+)*|[IVX]+)|([0-9]+(?:\.[0-9]+)*)\.)\s*(.*)$/i;

function extractClauseHeading(bodyText, fallbackIndex) {
  const clean = String(bodyText || "").trim();
  const m = CLAUSE_HEAD_RE.exec(clean);
  if (m) {
    const rawNum = m[1] || m[2] || String(fallbackIndex);
    const rest = (m[3] || "").trim();
    const dotSplit = /^([^.:\n]{3,64})[.:]\s+([\s\S]+)$/.exec(rest);
    if (dotSplit) {
      return {
        clauseNumber: `§${rawNum}`,
        heading: dotSplit[1].trim(),
        body: dotSplit[2].trim(),
      };
    }
    return {
      clauseNumber: `§${rawNum}`,
      heading: `Clause ${rawNum}`,
      body: rest || clean,
    };
  }
  const titleLead = /^([^.:\n]{3,60})[.:]\s+([\s\S]+)$/.exec(clean);
  if (titleLead && /^[A-Z]/.test(titleLead[1])) {
    return {
      clauseNumber: `§${fallbackIndex}`,
      heading: titleLead[1].trim(),
      body: titleLead[2].trim(),
    };
  }
  return {
    clauseNumber: `§${fallbackIndex}`,
    heading: `Clause ${fallbackIndex}`,
    body: clean,
  };
}

/**
 * Segment contract text deterministically into numbered clauses with source offsets.
 */
export function segmentContractClauses(rawText, { maxClauses = MAX_CLAUSES } = {}) {
  const src = String(rawText ?? "").replace(/\r\n/g, "\n").trim();
  if (!src) return [];

  // Prefer paragraph blocks separated by blank lines; fall back to numbered-line splits.
  let blocks = src
    .split(/\n{2,}/)
    .map((b) => b.trim())
    .filter(Boolean);

  if (blocks.length === 1 && /\n(?:Section|Article|\d+\.)\s+/i.test(src)) {
    blocks = src
      .split(/\n(?=(?:Section|Article|\d+\.)\s+)/i)
      .map((b) => b.trim())
      .filter(Boolean);
  }

  const sliced = blocks.slice(0, maxClauses);
  const clauses = [];
  let cursor = 0;

  for (let i = 0; i < sliced.length; i++) {
    const rawBlock = sliced[i];
    const startOffset = src.indexOf(rawBlock, cursor);
    const safeStart = startOffset >= 0 ? startOffset : cursor;
    const endOffset = safeStart + rawBlock.length;
    cursor = endOffset;

    const meta = extractClauseHeading(rawBlock, i + 1);
    const words = rawBlock.split(/\s+/).filter(Boolean).length;
    clauses.push({
      id: `clause-${i + 1}`,
      index: i + 1,
      clauseNumber: meta.clauseNumber,
      heading: meta.heading,
      body: meta.body,
      text: rawBlock,
      startOffset: safeStart,
      endOffset,
      charCount: rawBlock.length,
      wordCount: words,
    });
  }

  return clauses;
}

// ── Dynamic NLI Class Mapping & Risk Posture Scoring ─────────────────────────

/**
 * Map DeBERTa-v3 NLI output dynamically via `res.classNames` rather than hardcoded indices.
 */
export function mapNliClassProbabilities(nliRows, classNames = []) {
  const names = Array.isArray(classNames) && classNames.length
    ? classNames.map((n) => String(n || "").toLowerCase())
    : ["contradiction", "neutral", "entailment"];

  const idxContradiction = names.findIndex((n) => n.includes("contra"));
  const idxNeutral = names.findIndex((n) => n.includes("neut"));
  const idxEntailment = names.findIndex((n) => n.includes("entail"));

  const cIdx = idxContradiction >= 0 ? idxContradiction : 0;
  const nIdx = idxNeutral >= 0 ? idxNeutral : 1;
  const eIdx = idxEntailment >= 0 ? idxEntailment : 2;

  let nanCount = 0;
  const rows = (Array.isArray(nliRows) ? nliRows : []).map((row) => {
    const probs = Array.isArray(row?.probs) ? row.probs : [];
    const safe = (idx) => {
      const v = Number(probs[idx]);
      if (!Number.isFinite(v)) {
        nanCount += 1;
        return 0;
      }
      return Math.max(0, Math.min(1, v));
    };
    const logits = Array.isArray(row?.logits) ? row.logits.map(Number) : [];
    for (const l of logits) {
      if (!Number.isFinite(l)) nanCount += 1;
    }
    return {
      label: String(row?.label || ""),
      entailment: safe(eIdx),
      neutral: safe(nIdx),
      contradiction: safe(cIdx),
      logits,
    };
  });

  return {
    classNames: names,
    indices: { contradiction: cIdx, neutral: nIdx, entailment: eIdx },
    rows,
    nanCount,
  };
}

/**
 * Compute per-clause risk posture and weighted risk score (0-100) from Stage 2 NLI output.
 */
export function computeClausePosture(riskScores, threshold = DEFAULT_RISK_THRESHOLD) {
  const thr = Number.isFinite(Number(threshold)) ? Number(threshold) : DEFAULT_RISK_THRESHOLD;
  const scoreMap = new Map();
  let nanCount = 0;

  if (Array.isArray(riskScores)) {
    for (const item of riskScores) {
      const lbl = String(item?.label || "");
      const val = Number(item?.score);
      if (!Number.isFinite(val)) {
        nanCount += 1;
        scoreMap.set(lbl, 0);
      } else {
        scoreMap.set(lbl, Math.max(0, Math.min(1, val)));
      }
    }
  } else if (riskScores && typeof riskScores === "object") {
    for (const [lbl, raw] of Object.entries(riskScores)) {
      const val = Number(raw);
      if (!Number.isFinite(val)) {
        nanCount += 1;
        scoreMap.set(lbl, 0);
      } else {
        scoreMap.set(lbl, Math.max(0, Math.min(1, val)));
      }
    }
  }

  let peakLabel = CLAUSE_RISK_LABELS[0];
  let peakScore = -1;
  let weightedSum = 0;
  let totalWeight = 0;
  const flagged = [];
  const entries = [];

  for (const spec of CLAUSE_RISK_SPECS) {
    const score = scoreMap.get(spec.label) ?? 0;
    const isFlagged = score >= thr;
    if (score > peakScore) {
      peakScore = score;
      peakLabel = spec.label;
    }
    weightedSum += score * spec.weight;
    totalWeight += spec.weight;
    if (isFlagged) {
      flagged.push({
        label: spec.label,
        shortLabel: spec.shortLabel,
        score,
        weight: spec.weight,
        redlineHint: spec.redlineHint,
      });
    }
    entries.push({
      label: spec.label,
      shortLabel: spec.shortLabel,
      score,
      flagged: isFlagged,
      weight: spec.weight,
      redlineHint: spec.redlineHint,
    });
  }

  flagged.sort((a, b) => b.score - a.score);
  const safePeak = Math.max(0, peakScore);
  const avgWeighted = totalWeight > 0 ? weightedSum / totalWeight : 0;
  // Blend peak risk exposure (70%) + multi-trap density (30%) onto 0-100.
  const clauseRiskScore = Math.round(
    Math.max(0, Math.min(100, (safePeak * 0.72 + Math.min(1, avgWeighted * 1.45) * 0.28) * 100)),
  );

  let tier = "low";
  if (flagged.length >= 2 || safePeak >= Math.max(thr + 0.18, 0.75)) tier = "high";
  else if (flagged.length >= 1) tier = "elevated";
  else if (safePeak >= Math.max(0.2, thr - 0.15)) tier = "guarded";

  return {
    clauseRiskScore,
    tier,
    peakLabel,
    peakScore: safePeak,
    flaggedCount: flagged.length,
    flagged,
    entries,
    scoreByLabel: Object.fromEntries(entries.map((e) => [e.label, e.score])),
    nanCount,
  };
}

/**
 * Build interactive Clause x Risk Posture Matrix across all clauses & 7 risk labels.
 */
export function buildClauseRiskMatrix(clauses, threshold = DEFAULT_RISK_THRESHOLD) {
  const list = Array.isArray(clauses) ? clauses : [];
  const labelTotals = new Map(
    CLAUSE_RISK_LABELS.map((
      lbl,
    ) => [lbl, { label: lbl, flaggedCount: 0, maxScore: 0, sumScore: 0 }]),
  );

  const rows = list.map((clause) => {
    const scored = clause?.risk?.scored || null;
    const posture = scored ? computeClausePosture(scored, threshold) : null;
    if (posture) {
      for (const entry of posture.entries) {
        const agg = labelTotals.get(entry.label);
        if (agg) {
          if (entry.flagged) agg.flaggedCount += 1;
          if (entry.score > agg.maxScore) agg.maxScore = entry.score;
          agg.sumScore += entry.score;
        }
      }
    }
    return {
      clauseId: clause.id,
      clauseIndex: clause.index,
      clauseNumber: clause.clauseNumber,
      heading: clause.heading,
      scored: Boolean(posture),
      status: clause.riskStatus || "pending",
      posture,
    };
  });

  const scoredCount = rows.filter((r) => r.scored).length;
  const columns = CLAUSE_RISK_SPECS.map((spec) => {
    const agg = labelTotals.get(spec.label);
    return {
      label: spec.label,
      shortLabel: spec.shortLabel,
      flaggedCount: agg?.flaggedCount ?? 0,
      maxScore: agg?.maxScore ?? 0,
      meanScore: scoredCount > 0 ? (agg?.sumScore ?? 0) / scoredCount : 0,
    };
  });

  return {
    threshold,
    totalClauses: list.length,
    scoredCount,
    columns,
    rows,
  };
}

/**
 * Compute aggregate Contract Risk Score (0-100) and top risk traps for the Risk Dial & memo.
 */
export function computeContractRiskScore(clauses, threshold = DEFAULT_RISK_THRESHOLD) {
  const matrix = buildClauseRiskMatrix(clauses, threshold);
  const scoredRows = matrix.rows.filter((r) => r.scored && r.posture);
  if (!scoredRows.length) {
    return {
      ready: false,
      score: 0,
      tier: "pending",
      label: "Awaiting NLI Audit",
      totalClauses: matrix.totalClauses,
      scoredClauses: 0,
      highRiskClauses: 0,
      elevatedClauses: 0,
      flaggedCells: 0,
      topRisks: [],
      nanTotal: 0,
    };
  }

  let scoreSum = 0;
  let peakClauseScore = 0;
  let highRiskClauses = 0;
  let elevatedClauses = 0;
  let flaggedCells = 0;
  let nanTotal = 0;

  for (const row of scoredRows) {
    const p = row.posture;
    scoreSum += p.clauseRiskScore;
    if (p.clauseRiskScore > peakClauseScore) peakClauseScore = p.clauseRiskScore;
    if (p.tier === "high") highRiskClauses += 1;
    else if (p.tier === "elevated") elevatedClauses += 1;
    flaggedCells += p.flaggedCount;
    nanTotal += p.nanCount;
  }

  for (const clause of clauses) {
    if (clause?.entities?.nanCount) nanTotal += clause.entities.nanCount;
    if (clause?.qa?.nanCount) nanTotal += clause.qa.nanCount;
  }

  const meanClauseScore = scoreSum / scoredRows.length;
  const flagDensityBonus = Math.min(18, flaggedCells * 2.5);
  const overall = Math.round(
    Math.max(0, Math.min(100, meanClauseScore * 0.55 + peakClauseScore * 0.35 + flagDensityBonus)),
  );

  let tier = "low";
  let label = "Low Risk Posture";
  if (overall >= 70 || highRiskClauses >= 2) {
    tier = "high";
    label = "High Negotiation Risk";
  } else if (overall >= 45 || flaggedCells >= 2) {
    tier = "elevated";
    label = "Elevated Review Needed";
  } else if (overall >= 25) {
    tier = "guarded";
    label = "Guarded / Standard";
  }

  const topRisks = [...matrix.columns]
    .filter((c) => c.flaggedCount > 0 || c.maxScore >= threshold * 0.85)
    .sort((a, b) => b.flaggedCount - a.flaggedCount || b.maxScore - a.maxScore)
    .slice(0, 4);

  return {
    ready: true,
    score: overall,
    tier,
    label,
    totalClauses: matrix.totalClauses,
    scoredClauses: scoredRows.length,
    highRiskClauses,
    elevatedClauses,
    flaggedCells,
    topRisks,
    nanTotal,
  };
}

// ── Party & Jurisdiction Entity Aggregation (Stage 1 DistilBERT-NER) ─────────

const ENTITY_TYPE_ORDER = Object.freeze(["ORG", "PER", "LOC", "MISC"]);

/**
 * Aggregate DistilBERT-NER entities across clauses into Counterparties, Signatories, Jurisdictions & Refs.
 */
export function aggregatePartiesAndJurisdictions(clauses, minScore = 0.55) {
  const list = Array.isArray(clauses) ? clauses : [];
  const byKey = new Map();

  for (const clause of list) {
    const spans = clause?.entities?.spans || [];
    for (const sp of spans) {
      const score = Number(sp?.score ?? 0);
      if (!Number.isFinite(score) || score < minScore) continue;
      const type = ENTITY_TYPE_ORDER.includes(sp?.type) ? sp.type : "MISC";
      const cleanText = String(sp?.text || "").replace(/\s+/g, " ").trim();
      if (!cleanText || cleanText.length < 2) continue;

      const key = `${type}:${cleanText.toLowerCase()}`;
      let entry = byKey.get(key);
      if (!entry) {
        entry = {
          key,
          type,
          text: cleanText,
          mentions: 0,
          maxScore: 0,
          clauseIds: [],
          clauseNumbers: [],
        };
        byKey.set(key, entry);
      }
      entry.mentions += 1;
      if (score > entry.maxScore) entry.maxScore = score;
      if (!entry.clauseIds.includes(clause.id)) {
        entry.clauseIds.push(clause.id);
        entry.clauseNumbers.push(clause.clauseNumber);
      }
    }
  }

  const all = [...byKey.values()].sort(
    (a, b) =>
      ENTITY_TYPE_ORDER.indexOf(a.type) - ENTITY_TYPE_ORDER.indexOf(b.type) ||
      b.mentions - a.mentions ||
      b.maxScore - a.maxScore ||
      a.text.localeCompare(b.text),
  );

  return {
    all,
    orgs: all.filter((e) => e.type === "ORG"),
    people: all.filter((e) => e.type === "PER"),
    locations: all.filter((e) => e.type === "LOC"),
    misc: all.filter((e) => e.type === "MISC"),
    totalUnique: all.length,
    totalMentions: all.reduce((n, e) => n + e.mentions, 0),
  };
}

/**
 * Lightweight lexical term-overlap score [0..1] between a due-diligence question and a clause,
 * used strictly to break SQuAD v1.1 forced-span ties across unrelated clauses.
 */
export function scoreClauseQuestionRelevance(question, clauseText) {
  const stop = new Set([
    "what",
    "which",
    "who",
    "how",
    "when",
    "where",
    "why",
    "the",
    "for",
    "and",
    "are",
    "any",
    "with",
    "from",
    "under",
    "this",
    "that",
    "may",
    "can",
    "does",
  ]);
  const qTokens = String(question || "")
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((w) => w.length >= 3 && !stop.has(w));
  if (!qTokens.length) return 0;
  const haystack = String(clauseText || "").toLowerCase();
  let hits = 0;
  for (const tok of qTokens) {
    if (haystack.includes(tok)) hits += 1;
  }
  return hits / qTokens.length;
}

// ── CSS Custom Highlight & Accessible <mark> Fallback Span Locator Math ──────

/**
 * Normalize and clamp highlight spans (entities + optional QA answer) within clause text.
 * Preserves priority: QA answer ("qa") > entity spans ("ner-org", "ner-per", "ner-loc", "ner-misc").
 */
export function buildClauseHighlightSpans(clauseText, entitySpans = [], qaSpan = null) {
  const src = String(clauseText ?? "");
  const len = src.length;
  const out = [];

  for (const sp of Array.isArray(entitySpans) ? entitySpans : []) {
    const start = Math.max(0, Math.min(len, Number(sp?.start ?? -1)));
    const end = Math.max(0, Math.min(len, Number(sp?.end ?? -1)));
    if (!Number.isInteger(start) || !Number.isInteger(end) || end <= start) continue;
    const type = ENTITY_TYPE_ORDER.includes(sp?.type) ? sp.type : "MISC";
    out.push({
      kind: `ner-${type.toLowerCase()}`,
      category: type,
      start,
      end,
      text: src.slice(start, end),
      score: Number(sp?.score ?? 0),
      priority: 1,
    });
  }

  if (
    qaSpan &&
    Number.isInteger(qaSpan.start) &&
    Number.isInteger(qaSpan.end) &&
    qaSpan.end > qaSpan.start &&
    qaSpan.start >= 0 &&
    qaSpan.end <= len
  ) {
    out.push({
      kind: "qa-answer",
      category: "QA",
      start: qaSpan.start,
      end: qaSpan.end,
      text: src.slice(qaSpan.start, qaSpan.end),
      score: Number(qaSpan.score ?? 1),
      priority: 2,
    });
  }

  out.sort((a, b) => a.start - b.start || b.priority - a.priority || b.end - a.end);
  return out;
}

/**
 * Convert highlight spans into non-overlapping DOM segments for accessible <mark> fallback rendering.
 * Higher-priority spans (QA answer) split/claim overlap cleanly without dropping text.
 */
export function segmentTextByHighlights(clauseText, highlightSpans) {
  const src = String(clauseText ?? "");
  if (!src) return [];
  const spans = Array.isArray(highlightSpans) ? highlightSpans : [];
  if (!spans.length) return [{ text: src, kind: null, category: null, start: 0, end: src.length }];

  const resolved = [];
  const sorted = [...spans].sort(
    (a, b) => b.priority - a.priority || a.start - b.start || b.end - a.end,
  );
  for (const sp of sorted) {
    if (sp.start < 0 || sp.end > src.length || sp.end <= sp.start) continue;
    const overlaps = resolved.some((r) => !(sp.end <= r.start || sp.start >= r.end));
    if (!overlaps) resolved.push(sp);
  }
  resolved.sort((a, b) => a.start - b.start);

  const segments = [];
  let cursor = 0;
  for (const sp of resolved) {
    if (sp.start > cursor) {
      segments.push({
        text: src.slice(cursor, sp.start),
        kind: null,
        category: null,
        start: cursor,
        end: sp.start,
      });
    }
    segments.push({
      text: src.slice(sp.start, sp.end),
      kind: sp.kind,
      category: sp.category,
      score: sp.score,
      start: sp.start,
      end: sp.end,
    });
    cursor = sp.end;
  }
  if (cursor < src.length) {
    segments.push({
      text: src.slice(cursor),
      kind: null,
      category: null,
      start: cursor,
      end: src.length,
    });
  }
  return segments;
}

// ── OWASP Formula-Safe CSV, Markdown Redline Memo & JSON Snapshot Exports ────

/**
 * OWASP formula-safe RFC 4180 CSV cell formatter: neutralizes leading = + - @ \t \r
 * (even after leading spaces/tabs/newlines) to prevent spreadsheet formula injection.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function escapeMarkdownInline(value) {
  return String(value ?? "")
    .replace(/\r?\n/g, " ")
    .replace(/([\\|`*_#[\]()])/g, "\\$1");
}

export const EXPORT_CSV_COLUMNS = Object.freeze([
  "clauseIndex",
  "clauseNumber",
  "heading",
  "riskTier",
  "clauseRiskScore",
  "flaggedRisks",
  "peakRiskLabel",
  "peakRiskScore",
  "namedEntities",
  "clauseText",
]);

/**
 * Export Clause x Risk Matrix as OWASP formula-safe RFC 4180 CSV (explicit header on 0 rows).
 */
export function formatContractRiskCsv(clauses, threshold = DEFAULT_RISK_THRESHOLD) {
  const header = EXPORT_CSV_COLUMNS.map(escapeCsvCell).join(",");
  const list = Array.isArray(clauses) ? clauses : [];
  const rows = list.map((clause) => {
    const posture = clause?.risk?.scored
      ? computeClausePosture(clause.risk.scored, threshold)
      : null;
    const entitiesText = (clause?.entities?.spans || [])
      .map((s) => `${s.type}:${s.text}`)
      .join("; ");
    const flaggedText = posture
      ? posture.flagged.map((f) => `${f.label} (${(f.score * 100).toFixed(0)}%)`).join("; ")
      : "pending";
    const cells = [
      clause?.index ?? "",
      clause?.clauseNumber ?? "",
      clause?.heading ?? "",
      posture?.tier ?? "pending",
      posture ? posture.clauseRiskScore : "",
      flaggedText || "none",
      posture?.peakLabel ?? "pending",
      posture ? posture.peakScore.toFixed(3) : "",
      entitiesText || "none",
      clause?.text ?? "",
    ];
    return cells.map(escapeCsvCell).join(",");
  });
  return `${[header, ...rows].join("\r\n")}\r\n`;
}

/**
 * Export a Negotiation Redline Memo in escaped Markdown with Risk Score, Entities, Redlines & Q&A.
 */
export function formatRedlineMemoMarkdown({
  contractTitle,
  format = "txt",
  clauses = [],
  qaFindings = [],
  threshold = DEFAULT_RISK_THRESHOLD,
  timings = {},
}) {
  const list = Array.isArray(clauses) ? clauses : [];
  const riskSummary = computeContractRiskScore(list, threshold);
  const entities = aggregatePartiesAndJurisdictions(list);
  const flaggedClauses = list
    .map((c) => ({
      clause: c,
      posture: c?.risk?.scored ? computeClausePosture(c.risk.scored, threshold) : null,
    }))
    .filter((item) => item.posture && item.posture.flaggedCount > 0);

  const lines = [
    "# Contract Desk — Negotiation Redline Memo",
    "",
    `- **Document:** ${escapeMarkdownInline(contractTitle || "Custom Contract")} (${
      escapeMarkdownInline(String(format || "txt").toUpperCase())
    })`,
    `- **Clauses Segmented:** ${list.length} (${riskSummary.scoredClauses} NLI-audited)`,
    `- **Overall Risk Posture:** ${
      riskSummary.ready
        ? `${riskSummary.score}/100 (${escapeMarkdownInline(riskSummary.label)})`
        : "Pending audit"
    } · Threshold τ = ${Number(threshold).toFixed(2)}`,
    `- **Extracted Entities:** ${entities.orgs.length} orgs · ${entities.people.length} people · ${entities.locations.length} jurisdictions`,
    `- **Pipeline Latency / Health:** S1 ${timings.stage1Ms ?? "–"} ms · S2 ${
      timings.stage2Ms ?? "–"
    } ms · S3 ${timings.stage3Ms ?? "–"} ms · ${riskSummary.nanTotal} NaN`,
    "",
    `> ${escapeMarkdownInline(DISCLAIMER_TEXT)}`,
    "",
    "## Parties, Signatories & Governing Jurisdictions",
    "",
  ];

  if (!entities.all.length) {
    lines.push("No entities extracted above confidence threshold yet.");
  } else {
    lines.push("| Type | Entity | Mentions | Clauses |");
    lines.push("| --- | --- | ---: | --- |");
    for (const ent of entities.all.slice(0, 20)) {
      lines.push(
        `| ${escapeMarkdownInline(ent.type)} | ${
          escapeMarkdownInline(ent.text)
        } | ${ent.mentions} | ${escapeMarkdownInline(ent.clauseNumbers.join(", "))} |`,
      );
    }
  }

  lines.push("", "## Flagged Clauses & Negotiation Redlines", "");
  if (!flaggedClauses.length) {
    lines.push(`No clauses exceeded risk threshold τ = ${Number(threshold).toFixed(2)}.`);
  } else {
    for (const { clause, posture } of flaggedClauses) {
      lines.push(
        `### ${escapeMarkdownInline(clause.clauseNumber)} ${
          escapeMarkdownInline(clause.heading)
        } — Risk ${posture.clauseRiskScore}/100`,
      );
      lines.push("");
      for (const flag of posture.flagged) {
        lines.push(
          `- **${escapeMarkdownInline(flag.label)}** (${(flag.score * 100).toFixed(0)}%): ${
            escapeMarkdownInline(flag.redlineHint)
          }`,
        );
      }
      lines.push("");
    }
  }

  lines.push("## Due-Diligence Extractive Q&A", "");
  const qaList = Array.isArray(qaFindings) ? qaFindings : [];
  if (!qaList.length) {
    lines.push("No extractive Q&A queries run yet.");
  } else {
    lines.push("| Question | Clause | Extracted Answer | Score | Logit Margin |");
    lines.push("| --- | --- | --- | ---: | ---: |");
    for (const q of qaList) {
      lines.push(
        `| ${escapeMarkdownInline(q.question)} | ${escapeMarkdownInline(q.clauseNumber || "–")} | ${
          escapeMarkdownInline(q.answer || "–")
        } | ${Number.isFinite(q.score) ? `${(q.score * 100).toFixed(1)}%` : "–"} | ${
          Number.isFinite(q.logitMargin) ? q.logitMargin.toFixed(2) : "–"
        } |`,
      );
    }
  }

  lines.push("");
  return lines.join("\n");
}

/**
 * Export full Contract Desk telemetry snapshot JSON using `upstreamModel:` (never bare `model:`).
 */
export function formatContractAuditJson({
  contractTitle,
  format = "txt",
  threshold = DEFAULT_RISK_THRESHOLD,
  clauses = [],
  qaFindings = [],
  timings = {},
  stageInfo = {},
}) {
  const list = Array.isArray(clauses) ? clauses : [];
  const riskSummary = computeContractRiskScore(list, threshold);
  const entities = aggregatePartiesAndJurisdictions(list);
  const matrix = buildClauseRiskMatrix(list, threshold);

  return `${
    JSON.stringify(
      {
        showcase: "contract-desk",
        disclaimer: DISCLAIMER_TEXT,
        contractTitle: String(contractTitle || ""),
        format: String(format || "txt"),
        threshold: Number(threshold),
        riskSummary,
        entities,
        matrix,
        qaFindings,
        pipeline: {
          stage1: {
            upstreamModel: STAGE1_UPSTREAM,
            repoId: STAGE1_REPO,
            task: STAGE1_TASK,
            dtype: STAGE1_DTYPE,
            sizeMB: STAGE1_SIZE_MB,
            license: STAGE1_LICENSE,
            device: stageInfo.stage1?.device || "wasm",
            ms: timings.stage1Ms ?? null,
          },
          stage2: {
            upstreamModel: STAGE2_UPSTREAM,
            repoId: STAGE2_REPO,
            task: STAGE2_TASK,
            dtype: STAGE2_DTYPE,
            sizeMB: STAGE2_SIZE_MB,
            license: STAGE2_LICENSE,
            device: stageInfo.stage2?.device || "wasm",
            ms: timings.stage2Ms ?? null,
          },
          stage3: {
            upstreamModel: STAGE3_UPSTREAM,
            repoId: STAGE3_REPO,
            task: STAGE3_TASK,
            dtype: STAGE3_DTYPE,
            sizeMB: STAGE3_SIZE_MB,
            license: STAGE3_LICENSE,
            device: stageInfo.stage3?.device || "wasm",
            ms: timings.stage3Ms ?? null,
          },
        },
        clauses: list.map((c) => ({
          id: c.id,
          index: c.index,
          clauseNumber: c.clauseNumber,
          heading: c.heading,
          text: c.text,
          entities: c.entities || null,
          risk: c.risk || null,
          qa: c.qa || null,
        })),
      },
      null,
      2,
    )
  }\n`;
}
