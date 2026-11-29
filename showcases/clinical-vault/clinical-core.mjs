// Pure, side-effect-free domain core for Clinical Vault
// (/showcases/clinical-vault/, standalone PWA: clinic.webai.show).
// Zero DOM or browser globals — shared identically across browser UI and Node unit tests.

export const STAGE1_UPSTREAM = "obi/deid_bert_i2b2";
export const STAGE1_REPO = "onnx-community/deid_bert_i2b2-ONNX";
export const STAGE1_DTYPE = "q8";
export const STAGE1_SIZE_MB = 108.51;
export const STAGE1_LICENSE = "MIT";

export const STAGE2_UPSTREAM = "csarron/mobilebert-uncased-squad-v2";
export const STAGE2_REPO = "onnx-community/mobilebert-uncased-squad-v2-ONNX";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 26.9;
export const STAGE2_LICENSE = "MIT";

export const TOTAL_PACK_SIZE_MB = 135.4;
export const MAX_UPLOAD_BYTES = 2 * 1024 * 1024;
export const DEFAULT_QA_THRESHOLD = 0.25;
export const DEFAULT_QA_TOPK = 5;

export const SAFETY_NOTICE =
  "Demonstration only — not a medical device and not a certified HIPAA Safe Harbor compliance product. " +
  "All sample clinical notes are 100% synthetic (zero real patient records). Automated PHI redaction and extractive " +
  "chart Q&A require qualified human review before clinical or regulatory use.";

export const HIPAA_CATEGORIES = Object.freeze([
  Object.freeze({
    id: "PATIENT",
    label: "Patient Name",
    shortLabel: "PATIENT",
    hipaaRef: "HIPAA #1 · Names",
    group: "identity",
    i2b2Types: Object.freeze(["PATIENT"]),
  }),
  Object.freeze({
    id: "DOCTOR",
    label: "Doctor / Staff",
    shortLabel: "DOCTOR",
    hipaaRef: "Provider / Staff",
    group: "identity",
    i2b2Types: Object.freeze(["STAFF"]),
  }),
  Object.freeze({
    id: "HOSPITAL",
    label: "Hospital / Clinic",
    shortLabel: "HOSPITAL",
    hipaaRef: "Facility Name",
    group: "org",
    i2b2Types: Object.freeze(["HOSP"]),
  }),
  Object.freeze({
    id: "DATE",
    label: "Date / Year",
    shortLabel: "DATE",
    hipaaRef: "HIPAA #3 · Dates",
    group: "temporal",
    i2b2Types: Object.freeze(["DATE"]),
  }),
  Object.freeze({
    id: "AGE",
    label: "Age",
    shortLabel: "AGE",
    hipaaRef: "HIPAA #3 · Ages (>89)",
    group: "identity",
    i2b2Types: Object.freeze(["AGE"]),
  }),
  Object.freeze({
    id: "LOCATION",
    label: "Location / Address",
    shortLabel: "LOCATION",
    hipaaRef: "HIPAA #2 · Geographic",
    group: "temporal",
    i2b2Types: Object.freeze(["LOC"]),
  }),
  Object.freeze({
    id: "CONTACT",
    label: "Contact (Phone / Email)",
    shortLabel: "CONTACT",
    hipaaRef: "HIPAA #4/#6 · Phone & Email",
    group: "contact",
    i2b2Types: Object.freeze(["PHONE", "EMAIL"]),
  }),
  Object.freeze({
    id: "ID",
    label: "MRN / Account ID",
    shortLabel: "ID",
    hipaaRef: "HIPAA #8/#9 · MRN & IDs",
    group: "contact",
    i2b2Types: Object.freeze(["ID", "OTHERPHI"]),
  }),
  Object.freeze({
    id: "PROFESSION",
    label: "Profession / Employer",
    shortLabel: "PROFESSION",
    hipaaRef: "Employer / Org",
    group: "org",
    i2b2Types: Object.freeze(["PATORG"]),
  }),
]);

export const ALL_HIPAA_CATEGORY_IDS = Object.freeze(HIPAA_CATEGORIES.map((c) => c.id));

const HIPAA_BY_ID = new Map(HIPAA_CATEGORIES.map((c) => [c.id, c]));
const I2B2_TO_HIPAA = new Map();
for (const cat of HIPAA_CATEGORIES) {
  for (const t of cat.i2b2Types) {
    I2B2_TO_HIPAA.set(t, cat);
  }
}

export function getHipaaCategoryMeta(id) {
  const norm = String(id ?? "").trim().toUpperCase();
  return HIPAA_BY_ID.get(norm) || I2B2_TO_HIPAA.get(norm) || HIPAA_BY_ID.get("ID");
}

export function hipaaCategoryForI2b2(i2b2Type) {
  const norm = String(i2b2Type ?? "").trim().toUpperCase();
  return I2B2_TO_HIPAA.get(norm)?.id || "ID";
}

export const REDACTION_MODES = Object.freeze([
  Object.freeze({
    id: "pseudonym",
    label: "Consistent Pseudonyms",
    hint: "[PATIENT_1], [HOSPITAL_1], [DATE_1]",
  }),
  Object.freeze({
    id: "opaque",
    label: "Opaque Masks",
    hint: "[REDACTED]",
  }),
  Object.freeze({
    id: "audit",
    label: "Audit Highlight Only",
    hint: "Original text highlighted (Stage 2 stays de-identified)",
  }),
]);

export const DEFAULT_QUICK_QUESTIONS = Object.freeze([
  Object.freeze({
    id: "medications",
    label: "What medications were prescribed?",
    question: "What medications were prescribed?",
    expectUnanswerable: false,
  }),
  Object.freeze({
    id: "followup",
    label: "What is the follow-up plan?",
    question: "What is the follow-up plan?",
    expectUnanswerable: false,
  }),
  Object.freeze({
    id: "diagnosis",
    label: "What is the primary diagnosis?",
    question: "What is the primary diagnosis?",
    expectUnanswerable: false,
  }),
  Object.freeze({
    id: "blood-type",
    label: "What is the patient's blood type? (Unanswerable)",
    question: "What is the patient's blood type?",
    expectUnanswerable: true,
  }),
]);

// ── 4 Rich 100% Synthetic Clinical Presets (<= ~240 words each; zero blood type) ─

export const CLINICAL_PRESETS = Object.freeze([
  Object.freeze({
    id: "cardiology-discharge",
    label: "Cardiology Discharge Summary",
    badge: "Inpatient",
    summary: "Elena Vance · 67 y.o. · NSTEMI & AFib",
    text: "CARDIOLOGY DISCHARGE SUMMARY (Synthetic Note)\n" +
      "Patient: Elena Vance, 67-year-old female (DOB: 04/18/1959, MRN-4829103). " +
      "Admitted to Harborview Medical Center on 03/12/2026 and discharged on 03/17/2026. " +
      "Attending Physician: Dr. Sarah Jenkins, MD (pager 555-867-5309). " +
      "Home Address: 742 Oakridge Drive, Portland, OR 97205. Contact: elena.vance@example.invalid. " +
      "Occupation/Employer: Logistics Coordinator at Pacific Freight Solutions.\n\n" +
      "Primary Diagnosis: Non-ST-elevation myocardial infarction (NSTEMI) with paroxysmal atrial fibrillation.\n" +
      "Hospital Course: Coronary angiography revealed single-vessel stenosis treated with a drug-eluting stent; troponin normalized and heart rate stabilized without recurrent chest pain.\n" +
      "Discharge Medications: Prescribed oral metoprolol succinate 50 mg daily, apixaban 5 mg twice daily, atorvastatin 80 mg nightly, and low-dose aspirin 81 mg daily.\n" +
      "Follow-up Plan: Schedule an outpatient cardiology visit in 14 days for repeat echocardiogram and lipid panel, and begin supervised cardiac rehabilitation next month.",
  }),
  Object.freeze({
    id: "er-triage",
    label: "Emergency Room Triage Note",
    badge: "ED Triage",
    summary: "Robert Miller · 91 y.o. · Pneumonia",
    text: "EMERGENCY DEPARTMENT TRIAGE NOTE (Synthetic Note)\n" +
      "Patient: Robert Miller, 91 y.o. male (DOB: 11/09/1934, Encounter ID ED-774920). " +
      "Arrived at St. Jude Regional Hospital on 11/02/2025 from 18 Maple Avenue, Austin, TX 78701. " +
      "Emergency Contact: (512) 555-0147. Triage Clinician: Nurse Carlos Vega, RN and Dr. Hannah Brooks, MD.\n\n" +
      "Primary Diagnosis: Community-acquired right lower lobe pneumonia with mild dehydration.\n" +
      "Assessment: Oxygen saturation 94% on 2L nasal cannula, temperature 38.4 C, and mild crackles at the right lung base. Chest radiograph confirmed a focal right lower lobe infiltrate.\n" +
      "Medications Prescribed: Initiated intravenous ceftriaxone 1 g, oral azithromycin 500 mg, acetaminophen 650 mg for fever, and isotonic saline hydration.\n" +
      "Follow-up Plan: Admit to the inpatient medical telemetry unit for 48 hours of monitored antibiotics and repeat pulse oximetry prior to safe home discharge.",
  }),
  Object.freeze({
    id: "oncology-pathology",
    label: "Oncology Pathology & Follow-Up",
    badge: "Oncology",
    summary: "Marcus Chen · 49 y.o. · Colon Adenocarcinoma",
    text: "ONCOLOGY PATHOLOGY & FOLLOW-UP NOTE (Synthetic Note)\n" +
      "Patient: Marcus Chen, 49 y.o. male (DOB: 07/22/1976, Case ID ONC-99182). " +
      "Biopsy performed on 06/04/2026 at Northgate Cancer Institute, Seattle, WA 98101. " +
      "Pathologist: Dr. Priya Nair, MD. Medical Oncologist: Dr. David Patel, MD (clinic phone 206-555-0194). " +
      "Employer: Cascade BioEngineering.\n\n" +
      "Primary Diagnosis: Stage II moderately differentiated sigmoid colon adenocarcinoma with intact mismatch repair proteins.\n" +
      "Pathology Summary: Surgical margins are negative (R0 resection) and 18 sampled regional lymph nodes are free of metastatic carcinoma.\n" +
      "Medications Prescribed: Prescribed oral capecitabine 1250 mg twice daily on a 14-day cycle, ondansetron 8 mg as needed for nausea, and daily vitamin D3 supplementation.\n" +
      "Follow-up Plan: Repeat CEA tumor marker lab test and diagnostic CT chest/abdomen/pelvis in 12 weeks, with oncology clinic review after cycle two.",
  }),
  Object.freeze({
    id: "pediatric-referral",
    label: "Pediatric Referral Letter",
    badge: "Pediatrics",
    summary: "Leo Alvarez · 8 y.o. · Persistent Asthma",
    text: "PEDIATRIC PULMONOLOGY REFERRAL LETTER (Synthetic Note)\n" +
      "Patient: Leo Alvarez, 8-year-old male (DOB: 02/14/2018, MRN-3304812). " +
      "Referral Date: 05/19/2026 to Mercy Children's Clinic, 405 Lincoln Street, Chicago, IL 60614. " +
      "Referring Pediatrician: Dr. Kevin Park, MD. Specialist: Dr. Amira Hassan, MD (direct line 312-555-0188). " +
      "Guardian Email: alvarez.family@example.invalid.\n\n" +
      "Primary Diagnosis: Moderate persistent pediatric bronchial asthma with exercise-induced bronchospasm.\n" +
      "Clinical Summary: Patient experienced three nocturnal wheezing episodes over the past month despite rescue inhaler use during school recess.\n" +
      "Medications Prescribed: Prescribed budesonide-formoterol 80/4.5 mcg inhaler twice daily via valved holding chamber and albuterol sulfate HFA rescue inhaler prior to exercise.\n" +
      "Follow-up Plan: Return to pediatric pulmonology clinic in 4 weeks for spirometry testing, spacer technique check, and an updated school asthma action plan.",
  }),
]);

export function getClinicalPresetById(id) {
  return CLINICAL_PRESETS.find((p) => p.id === id) || null;
}

// ── File Upload Parsing & Validation (.txt, .md, .json, .csv) ─────────────────

function parseCsvRecords(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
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
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
      continue;
    }
    if (ch === '"') {
      if (cell.length === 0) inQuotes = true;
      else cell += ch;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r" && src[i + 1] === "\n") {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
      i++;
    } else if (ch === "\n" || ch === "\r") {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (inQuotes) throw new Error("Malformed CSV: unterminated quoted field.");
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => c.trim().length > 0));
}

export function parseUploadedClinicalInput(rawText, fileName = "") {
  const raw = String(rawText ?? "");
  const cleanName = String(fileName ?? "").trim();
  const lower = cleanName.toLowerCase();

  if (
    /\.(png|jpe?g|webp|gif|avif|bmp|ico|pdf|zip|gz|tar|mp3|wav|ogg|mp4|webm|wasm|onnx|bin)$/i.test(
      lower,
    )
  ) {
    throw new Error(
      `Unsupported binary file "${cleanName}". Upload a .txt, .md, .json, or .csv clinical note.`,
    );
  }
  if (raw.includes("\u0000")) {
    throw new Error(
      `File "${
        cleanName || "input"
      }" contains binary NUL bytes and cannot be parsed as clinical text.`,
    );
  }
  if (!raw.trim()) {
    throw new Error(
      "Clinical note is empty. Paste text, upload a non-empty file, or pick a preset.",
    );
  }

  const ext = lower.includes(".") ? lower.split(".").pop() : "";
  const looksJson = ext === "json" || (!ext && /^\s*[\[{]/.test(raw));

  if (looksJson) {
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (err) {
      throw new Error(`Invalid JSON clinical file: ${err.message}`);
    }
    if (typeof parsed === "string") {
      if (!parsed.trim()) throw new Error("JSON clinical string is empty.");
      return { format: "json", text: parsed.trim(), noteCount: 1 };
    }
    if (Array.isArray(parsed)) {
      const texts = parsed
        .map((item) => {
          if (typeof item === "string") return item.trim();
          if (item && typeof item === "object") {
            return String(
              item.text ?? item.note ?? item.clinical_note ?? item.body ?? item.content ?? "",
            ).trim();
          }
          return "";
        })
        .filter(Boolean);
      if (!texts.length) throw new Error("JSON array contains zero non-empty clinical notes.");
      return { format: "json", text: texts.join("\n\n"), noteCount: texts.length };
    }
    if (parsed && typeof parsed === "object") {
      const list = parsed.notes || parsed.records || parsed.documents;
      if (Array.isArray(list)) {
        const texts = list
          .map((item) =>
            typeof item === "string" ? item.trim() : String(
              item?.text ?? item?.note ?? item?.clinical_note ?? item?.body ?? item?.content ??
                "",
            ).trim()
          )
          .filter(Boolean);
        if (!texts.length) {
          throw new Error("JSON notes array contains zero non-empty clinical notes.");
        }
        return { format: "json", text: texts.join("\n\n"), noteCount: texts.length };
      }
      const single = String(
        parsed.text ?? parsed.note ?? parsed.clinical_note ?? parsed.body ?? parsed.content ?? "",
      ).trim();
      if (!single) {
        throw new Error(
          'JSON object must include a non-empty "text", "note", "body", or "notes" field.',
        );
      }
      return { format: "json", text: single, noteCount: 1 };
    }
    throw new Error("JSON clinical file must be a string, object, or array of notes.");
  }

  if (ext === "csv") {
    const rows = parseCsvRecords(raw);
    if (!rows.length) throw new Error("CSV clinical file contains no rows.");
    const header = rows[0].map((c) => c.trim().toLowerCase());
    const textCols = ["text", "note", "clinical_note", "note_text", "body", "content", "summary"];
    const idCols = ["id", "note_id", "encounter_id", "case_id"];
    const hasHeader = header.some((h) => textCols.includes(h) || idCols.includes(h));
    const dataRows = hasHeader ? rows.slice(1) : rows;
    if (!dataRows.length) {
      throw new Error("CSV clinical file contains a header row but zero clinical note data rows.");
    }
    let textCol = hasHeader ? header.findIndex((h) => textCols.includes(h)) : -1;
    if (textCol < 0) {
      const maxCols = Math.max(...dataRows.map((r) => r.length));
      let bestCol = 0;
      let bestAvg = -1;
      for (let c = 0; c < maxCols; c++) {
        const avg = dataRows.reduce((acc, r) => acc + String(r[c] ?? "").length, 0) /
          dataRows.length;
        if (avg > bestAvg) {
          bestAvg = avg;
          bestCol = c;
        }
      }
      textCol = bestCol;
    }
    const texts = dataRows.map((r) => String(r[textCol] ?? "").trim()).filter(Boolean);
    if (!texts.length) throw new Error("CSV clinical file contains zero non-empty text cells.");
    return { format: "csv", text: texts.join("\n\n"), noteCount: texts.length };
  }

  const format = ext === "md" || ext === "markdown" ? "md" : "txt";
  return { format, text: raw.replace(/\r\n/g, "\n").replace(/\r/g, "\n").trim(), noteCount: 1 };
}

// ── Span Normalization & Interactive Redaction Policy ─────────────────────────

export function normalizeDetectedSpans(rawSpans, sourceText) {
  const src = String(sourceText ?? "");
  const list = Array.isArray(rawSpans) ? rawSpans : [];
  const valid = [];
  for (const s of list) {
    if (!s || typeof s.start !== "number" || typeof s.end !== "number") continue;
    if (s.start < 0 || s.end <= s.start || s.end > src.length) continue;
    const i2b2Type = String(s.type || s.entityType || "OTHERPHI").toUpperCase();
    const hipaaCategory = hipaaCategoryForI2b2(i2b2Type);
    const meta = getHipaaCategoryMeta(hipaaCategory);
    valid.push({
      start: s.start,
      end: s.end,
      i2b2Type,
      hipaaCategory,
      hipaaLabel: meta.label,
      group: meta.group,
      original: src.slice(s.start, s.end),
      score: Number.isFinite(Number(s.score)) ? Number(s.score) : 0,
      bilouPattern: String(s.bilouPattern || ""),
    });
  }
  valid.sort((a, b) => a.start - b.start || b.end - a.end);

  const deduped = [];
  let cursor = 0;
  for (const s of valid) {
    if (s.start < cursor) continue;
    deduped.push({
      ...s,
      spanId: `span-${deduped.length}`,
    });
    cursor = s.end;
  }
  return deduped;
}

export function verifyZeroPhiHandoff(cleanText, replacements) {
  const target = String(cleanText ?? "").toLowerCase();
  const leakedItems = [];
  const seen = new Set();

  for (const rep of replacements || []) {
    const orig = String(rep?.original ?? "").trim();
    if (orig.length < 3) continue;
    const key = orig.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    if (target.includes(key)) {
      leakedItems.push({ hipaaCategory: rep.hipaaCategory, original: orig });
    }
  }

  return {
    clean: leakedItems.length === 0,
    leakedCount: leakedItems.length,
    leakedItems,
    checkedCount: seen.size,
  };
}

/**
 * Derive both the interactive workbench segments + display text AND the strictly de-identified
 * Stage 2 Q&A context from detected PHI spans, category toggles, and per-span manual overrides.
 *
 * Guarantee: even in "audit" (Audit Highlight Only) display mode, `stage2ContextText` ALWAYS replaces
 * every active-redacted PHI span with its consistent pseudonym (e.g. [PATIENT_1], [HOSPITAL_1], [DATE_1]),
 * so raw PHI never enters Stage 2 MobileBERT Q&A.
 */
export function applyRedactionPolicy(
  sourceText,
  normalizedSpans,
  {
    mode = "pseudonym",
    enabledCategories = ALL_HIPAA_CATEGORY_IDS,
    spanOverrides = new Map(),
  } = {},
) {
  const src = String(sourceText ?? "");
  const validMode = mode === "opaque" || mode === "audit" ? mode : "pseudonym";
  const enabledSet = enabledCategories instanceof Set
    ? enabledCategories
    : new Set(Array.isArray(enabledCategories) ? enabledCategories : ALL_HIPAA_CATEGORY_IDS);
  const overrideMap = spanOverrides instanceof Map
    ? spanOverrides
    : new Map(Object.entries(spanOverrides || {}));

  const spans = Array.isArray(normalizedSpans) ? normalizedSpans : [];
  const counters = new Map();
  const valueMap = new Map();

  let displayText = "";
  let stage2ContextText = "";
  let cursor = 0;

  const segments = [];
  const ledger = [];
  const stage2Replacements = [];
  const categoryCounts = {};
  let redactedSpans = 0;
  let keptSpans = 0;
  let maskedChars = 0;

  for (let i = 0; i < spans.length; i++) {
    const sp = spans[i];
    if (!sp || sp.start < cursor || sp.end > src.length) continue;

    if (sp.start > cursor) {
      const plain = src.slice(cursor, sp.start);
      displayText += plain;
      stage2ContextText += plain;
      segments.push({ kind: "text", text: plain });
    }

    const original = src.slice(sp.start, sp.end);
    const override = overrideMap.get(sp.spanId);
    const activeRedacted = override === "redact"
      ? true
      : override === "keep"
      ? false
      : enabledSet.has(sp.hipaaCategory);

    let pseudonymTag = "";
    if (activeRedacted) {
      const normKey = `${sp.hipaaCategory}\0${original.trim().toLowerCase()}`;
      if (valueMap.has(normKey)) {
        pseudonymTag = valueMap.get(normKey);
      } else {
        const nextIdx = (counters.get(sp.hipaaCategory) || 0) + 1;
        counters.set(sp.hipaaCategory, nextIdx);
        pseudonymTag = `[${sp.hipaaCategory}_${nextIdx}]`;
        valueMap.set(normKey, pseudonymTag);
      }
    }

    const stage2Token = activeRedacted
      ? (validMode === "opaque" ? "[REDACTED]" : pseudonymTag)
      : original;

    const displayToken = activeRedacted
      ? (validMode === "opaque" ? "[REDACTED]" : validMode === "audit" ? original : pseudonymTag)
      : original;

    const redactedStart = stage2ContextText.length;
    stage2ContextText += stage2Token;
    const redactedEnd = stage2ContextText.length;
    displayText += displayToken;

    if (activeRedacted) {
      redactedSpans += 1;
      maskedChars += original.length;
      stage2Replacements.push({
        hipaaCategory: sp.hipaaCategory,
        original,
        replacement: stage2Token,
      });
    } else {
      keptSpans += 1;
    }

    categoryCounts[sp.hipaaCategory] = (categoryCounts[sp.hipaaCategory] || 0) + 1;

    segments.push({
      kind: "span",
      spanId: sp.spanId,
      hipaaCategory: sp.hipaaCategory,
      hipaaLabel: sp.hipaaLabel,
      i2b2Type: sp.i2b2Type,
      group: sp.group,
      score: sp.score,
      bilouPattern: sp.bilouPattern,
      original,
      replacement: stage2Token,
      displayText: displayToken,
      activeRedacted,
      overridden: override === "redact" || override === "keep",
    });

    ledger.push({
      index: ledger.length + 1,
      spanId: sp.spanId,
      hipaaCategory: sp.hipaaCategory,
      i2b2Type: sp.i2b2Type,
      group: sp.group,
      score: sp.score,
      bilouPattern: sp.bilouPattern,
      start: sp.start,
      end: sp.end,
      redactedStart,
      redactedEnd,
      original,
      replacement: activeRedacted ? stage2Token : "(Kept)",
      status: activeRedacted ? "redacted" : "kept",
    });

    cursor = sp.end;
  }

  if (cursor < src.length) {
    const tail = src.slice(cursor);
    displayText += tail;
    stage2ContextText += tail;
    segments.push({ kind: "text", text: tail });
  }

  const totalSpans = spans.length;
  const coveragePct = totalSpans > 0 ? Math.round((redactedSpans / totalSpans) * 1000) / 10 : 100;

  return {
    mode: validMode,
    sourceText: src,
    displayText,
    stage2ContextText,
    segments,
    ledger,
    replacements: stage2Replacements,
    stats: {
      totalSpans,
      redactedSpans,
      keptSpans,
      coveragePct,
      maskedChars,
      totalChars: src.length,
      categoryCounts,
    },
    zeroPhiCheck: verifyZeroPhiHandoff(stage2ContextText, stage2Replacements),
  };
}

/**
 * Split a Stage 2 context string into plain vs highlighted segments for zero-innerHTML <mark> rendering.
 */
export function segmentContextBySpan(context, start, end) {
  const text = String(context ?? "");
  if (!text) return [];
  if (
    !Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start ||
    end > text.length
  ) {
    return [{ text, highlighted: false }];
  }
  const segments = [];
  if (start > 0) segments.push({ text: text.slice(0, start), highlighted: false });
  segments.push({ text: text.slice(start, end), highlighted: true });
  if (end < text.length) segments.push({ text: text.slice(end), highlighted: false });
  return segments;
}

// ── Exports: Clean .txt, OWASP Formula-Safe RFC 4180 .csv, Escaped .md, .json ─

const OWASP_FORMULA_PREFIX_RE = /^[\t\r\n ]*[=+\-@\t\r]/;

export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (OWASP_FORMULA_PREFIX_RE.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export const LEDGER_CSV_COLUMNS = Object.freeze([
  "spanIndex",
  "spanId",
  "hipaaCategory",
  "i2b2Type",
  "status",
  "confidence",
  "bilouPattern",
  "startOffset",
  "endOffset",
  "originalText",
  "replacement",
]);

export function formatPhiLedgerCsv(ledger) {
  const header = LEDGER_CSV_COLUMNS.map((c) => escapeCsvCell(c)).join(",");
  const rows = Array.isArray(ledger) ? ledger : [];
  const lines = rows.map((row) =>
    [
      row.index,
      row.spanId,
      row.hipaaCategory,
      row.i2b2Type,
      row.status,
      Number.isFinite(Number(row.score)) ? Number(row.score).toFixed(4) : "",
      row.bilouPattern,
      row.start,
      row.end,
      row.original,
      row.replacement,
    ]
      .map((v) => escapeCsvCell(v))
      .join(",")
  );
  return [header, ...lines].join("\r\n") + "\r\n";
}

export function formatCleanNoteTxt(redactionResult) {
  return String(redactionResult?.stage2ContextText ?? "");
}

export function escapeMarkdownInline(text) {
  return String(text ?? "")
    .replace(/\\/g, "\\\\")
    .replace(/\r?\n/g, " ")
    .replace(/([|*_`[\]()<>#])/g, "\\$1");
}

export function formatClinicalAuditMarkdown({
  presetTitle = "Clinical Note",
  redactionResult,
  qaResult = null,
  stage1Meta = null,
  stage2Meta = null,
  exportedAt = new Date().toISOString(),
} = {}) {
  const stats = redactionResult?.stats ||
    { totalSpans: 0, redactedSpans: 0, keptSpans: 0, coveragePct: 100 };
  const zeroPhi = redactionResult?.zeroPhiCheck || { clean: true, leakedCount: 0 };
  const lines = [
    `# Clinical Vault De-ID & Zero-PHI Q&A Audit — ${escapeMarkdownInline(presetTitle)}`,
    "",
    `- **Exported:** ${escapeMarkdownInline(exportedAt)}`,
    `- **Stage 1 (De-ID):** ${STAGE1_UPSTREAM} (\`${STAGE1_REPO}\`, ${STAGE1_SIZE_MB} MB ${STAGE1_DTYPE}, ${
      stage1Meta?.ms ?? "–"
    } ms, nanCount=${stage1Meta?.nanCount ?? "–"})`,
    `- **Stage 2 (Chart Q&A):** ${STAGE2_UPSTREAM} (\`${STAGE2_REPO}\`, ${STAGE2_SIZE_MB} MB ${STAGE2_DTYPE}, ${
      stage2Meta?.ms ?? "–"
    } ms, nanCount=${stage2Meta?.nanCount ?? "–"})`,
    `- **PHI Summary:** ${stats.redactedSpans} redacted / ${stats.totalSpans} detected (${stats.coveragePct}% coverage, ${stats.keptSpans} kept)`,
    `- **Zero-PHI Stage 2 Handoff:** ${
      zeroPhi.clean ? "Verified clean (0 leaked spans)" : `Warning (${zeroPhi.leakedCount} overlap)`
    }`,
    "",
    "## De-Identified Note (Stage 2 Input)",
    "",
    "```text",
    String(redactionResult?.stage2ContextText ?? "").replace(/```/g, "` ` `"),
    "```",
    "",
    "## Zero-PHI Clinical Q&A Result",
    "",
  ];

  if (qaResult && qaResult.question) {
    const answerTxt = qaResult.abstained
      ? "Not documented in chart (unanswerable)"
      : qaResult.topAnswer || "–";
    lines.push(`- **Question:** ${escapeMarkdownInline(qaResult.question)}`);
    lines.push(`- **Answer:** ${escapeMarkdownInline(answerTxt)}`);
    lines.push(
      `- **Confidence / Null Margin:** score ${
        ((qaResult.topScore ?? 0) * 100).toFixed(1)
      }% · null P([CLS]) ${((qaResult.nullProb ?? 0) * 100).toFixed(1)}% · logit margin ${
        (qaResult.logitMargin ?? 0).toFixed(2)
      }`,
    );
  } else {
    lines.push("- No Stage 2 chart question executed yet.");
  }

  lines.push(
    "",
    "## PHI Span Audit Ledger",
    "",
    "| # | Category | i2b2 Tag | Confidence | Status | Original | Replacement |",
    "| ---: | --- | --- | ---: | --- | --- | --- |",
  );

  for (const row of redactionResult?.ledger || []) {
    const conf = Number.isFinite(Number(row.score))
      ? `${(Number(row.score) * 100).toFixed(1)}%`
      : "–";
    lines.push(
      `| ${row.index} | ${escapeMarkdownInline(row.hipaaCategory)} | ${
        escapeMarkdownInline(row.i2b2Type)
      } | ${conf} | ${escapeMarkdownInline(row.status)} | ${escapeMarkdownInline(row.original)} | ${
        escapeMarkdownInline(row.replacement)
      } |`,
    );
  }

  lines.push("", `> ${escapeMarkdownInline(SAFETY_NOTICE)}`, "");
  return lines.join("\n");
}

export function formatClinicalAuditJson({
  presetTitle = "Clinical Note",
  redactionResult,
  qaResult = null,
  stage1Meta = null,
  stage2Meta = null,
  exportedAt = new Date().toISOString(),
} = {}) {
  return JSON.stringify(
    {
      schema: "webai.clinical-vault.audit.v1",
      sourceTitle: presetTitle,
      exportedAt,
      safetyNotice: SAFETY_NOTICE,
      pipeline: {
        stage1: {
          upstreamModel: STAGE1_UPSTREAM,
          onnxRepo: STAGE1_REPO,
          dtype: STAGE1_DTYPE,
          sizeMB: STAGE1_SIZE_MB,
          license: STAGE1_LICENSE,
          device: stage1Meta?.device || "wasm",
          ms: stage1Meta?.ms ?? null,
          nanCount: stage1Meta?.nanCount ?? null,
          truncated: Boolean(stage1Meta?.truncated),
        },
        stage2: {
          upstreamModel: STAGE2_UPSTREAM,
          onnxRepo: STAGE2_REPO,
          dtype: STAGE2_DTYPE,
          sizeMB: STAGE2_SIZE_MB,
          license: STAGE2_LICENSE,
          device: stage2Meta?.device || "wasm",
          ms: stage2Meta?.ms ?? null,
          nanCount: stage2Meta?.nanCount ?? null,
          truncated: Boolean(stage2Meta?.truncated),
        },
      },
      redaction: {
        mode: redactionResult?.mode || "pseudonym",
        stats: redactionResult?.stats || null,
        zeroPhiCheck: redactionResult?.zeroPhiCheck || null,
        cleanNote: redactionResult?.stage2ContextText || "",
        ledger: redactionResult?.ledger || [],
      },
      qa: qaResult
        ? {
          question: qaResult.question,
          abstained: Boolean(qaResult.abstained),
          answer: qaResult.abstained
            ? "Not documented in chart (unanswerable)"
            : qaResult.topAnswer,
          topScore: qaResult.topScore ?? null,
          nullProb: qaResult.nullProb ?? null,
          logitMargin: qaResult.logitMargin ?? null,
          threshold: qaResult.threshold ?? DEFAULT_QA_THRESHOLD,
          ms: qaResult.ms ?? null,
          nanCount: qaResult.nanCount ?? null,
        }
        : null,
    },
    null,
    2,
  );
}
