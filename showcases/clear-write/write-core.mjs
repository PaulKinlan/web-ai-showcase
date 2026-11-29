// Pure, Node-testable domain core for Clear Write (/showcases/clear-write/, write.webai.show).
// Zero DOM or browser globals: runs identically in browsers, Web Workers, and Node unit tests.

export const STAGE1_UPSTREAM = "pszemraj/grammar-synthesis-small";
export const STAGE1_REPO = "Xenova/grammar-synthesis-small";
export const STAGE1_TASK = "text2text-generation";
export const STAGE1_DTYPE = "q8";
export const STAGE1_SIZE_MB = 95;
export const STAGE1_LICENSE = "cc-by-nc-sa-4.0, apache-2.0";

export const STAGE2_UPSTREAM = "KittenML/kitten-tts-nano-0.8-int8";
export const STAGE2_REPO = "KittenML/kitten-tts-nano-0.8-int8";
export const STAGE2_TASK = "text-to-speech";
export const STAGE2_DTYPE = "int8";
export const STAGE2_SIZE_MB = 27.6;
export const STAGE2_EXACT_MB = 27.65;
export const STAGE2_LICENSE = "apache-2.0";

export const STAGE3_UPSTREAM = "agentlans/flan-t5-small-simplifier";
export const STAGE3_REPO = "grazh/agentlans-flan-t5-small-simplifier-onnx-v2";
export const STAGE3_TASK = "text2text-generation";
export const STAGE3_DTYPE = "q8";
export const STAGE3_SIZE_MB = 98;
export const STAGE3_LICENSE = "apache-2.0";

export const TOTAL_CORE_PACK_SIZE_MB = 122.6;
export const TOTAL_FULL_PACK_SIZE_MB = 220.6;
export const SAMPLE_RATE = 24000;
export const MAX_UPLOAD_BYTES = 2 * 1024 * 1024;
export const MAX_CLAUSES = 24;

export const DISCLAIMER_TEXT =
  "Zero-egress on-device reading & writing studio (Xenova/grammar-synthesis-small + KittenTTS Nano 0.8 + lazy FLAN-T5 Simplifier) — all proofing, simplification, and speech synthesis happen locally in your browser.";

export const KITTEN_VOICES = Object.freeze([
  Object.freeze({
    alias: "Bella",
    key: "expr-voice-2-f",
    gender: "Female",
    speedPrior: 0.8,
    tone: "Warm expressive narrator",
  }),
  Object.freeze({
    alias: "Jasper",
    key: "expr-voice-2-m",
    gender: "Male",
    speedPrior: 0.8,
    tone: "Clear resonant studio host",
  }),
  Object.freeze({
    alias: "Luna",
    key: "expr-voice-3-f",
    gender: "Female",
    speedPrior: 0.8,
    tone: "Bright nimble storyteller",
  }),
  Object.freeze({
    alias: "Bruno",
    key: "expr-voice-3-m",
    gender: "Male",
    speedPrior: 0.8,
    tone: "Grounded baritone reader",
  }),
  Object.freeze({
    alias: "Rosie",
    key: "expr-voice-4-f",
    gender: "Female",
    speedPrior: 0.8,
    tone: "Lively conversational guide",
  }),
  Object.freeze({
    alias: "Hugo",
    key: "expr-voice-4-m",
    gender: "Male",
    speedPrior: 0.9,
    tone: "Brisk authoritative anchor",
  }),
  Object.freeze({
    alias: "Kiki",
    key: "expr-voice-5-f",
    gender: "Female",
    speedPrior: 0.8,
    tone: "Crisp energetic announcer",
  }),
  Object.freeze({
    alias: "Leo",
    key: "expr-voice-5-m",
    gender: "Male",
    speedPrior: 0.8,
    tone: "Calm natural narrator",
  }),
]);

export const READER_MEASURES = Object.freeze([
  Object.freeze({ id: "narrow", label: "Focus 48ch", ch: 48 }),
  Object.freeze({ id: "medium", label: "Balanced 62ch", ch: 62 }),
  Object.freeze({ id: "wide", label: "Full 76ch", ch: 76 }),
]);

export const READER_LEADINGS = Object.freeze([
  Object.freeze({ id: "compact", label: "1.5×", value: 1.5 }),
  Object.freeze({ id: "relaxed", label: "1.85×", value: 1.85 }),
  Object.freeze({ id: "airy", label: "2.15×", value: 2.15 }),
]);

export const READER_TRACKINGS = Object.freeze([
  Object.freeze({ id: "normal", label: "Standard", letterEm: 0, wordEm: 0 }),
  Object.freeze({ id: "wide", label: "Dyslexia +", letterEm: 0.035, wordEm: 0.12 }),
  Object.freeze({ id: "extra", label: "Wide ++", letterEm: 0.065, wordEm: 0.22 }),
]);

export const READER_TINTS = Object.freeze([
  Object.freeze({ id: "paper", label: "Paper" }),
  Object.freeze({ id: "warm", label: "Warm Buff" }),
  Object.freeze({ id: "cool", label: "Soft Slate" }),
  Object.freeze({ id: "contrast", label: "High Contrast" }),
]);

export const DOCUMENT_PRESETS = Object.freeze([
  Object.freeze({
    id: "esl-email",
    label: "Noisy ESL Email",
    badge: "ESL Draft",
    summary: "Agreement, tense & typo fixes · clear read-aloud",
    title: "Project Delivery Update — Draft Email",
    rawText: [
      "Yesterday i has went to the client office and buyed three extra monitor for the team.",
      "The vendor did not sent the invoice yet, so our finance lead are waiting for confirmation.",
      "If everybody agree on the new schedule, we can delivers the final report before Friday afternoon.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "legal-clause",
    label: "Dense Legal Clause",
    badge: "Legal",
    summary: "Indemnification & notice · plain-language rewrite",
    title: "Master Services Agreement — Clause 14.2",
    rawText: [
      "Notwithstanding anything to the contrary herein, the Lessee shall remit all undisputed remuneration prior to occupancy.",
      "The utilization of proprietary instrumentation without prior written authorization constitute a material breach of this covenant.",
      "In the event of termination, both parties must return any confidential materials within fourteen calendar days.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "medical-consent",
    label: "Medical Consent Form",
    badge: "Medical",
    summary: "Clinical terminology · accessible Focus Reader",
    title: "Outpatient Diagnostic Procedure — Informed Consent",
    rawText: [
      "The administration of this diagnostic contrast agent facilitates the visualization of vascular structures during imaging.",
      "Patients who experiences acute shortness of breath or dizziness should notify the attending clinician immediately.",
      "Temporary localized soreness at the venipuncture site typically resolves without pharmacological intervention within two days.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "academic-abstract",
    label: "Academic Abstract",
    badge: "Academic",
    summary: "Nominalizations & passive voice · simplification + TTS",
    title: "On-Device Sequence Models for Reading Accessibility",
    rawText: [
      "The utilization of compact encoder-decoder architectures facilitates the amelioration of reading comprehension among individuals with cognitive fatigue.",
      "Although large cloud models exhibits strong fluency, local WebAssembly execution preserve strict user privacy for sensitive drafts.",
      "Experimental evaluation demonstrate that pairing sentence simplification with neural speech synthesis improves recall accuracy.",
    ].join("\n"),
  }),
]);

export function getPresetById(id) {
  return DOCUMENT_PRESETS.find((p) => p.id === id) || null;
}

const HTML_ENTITY_MAP = Object.freeze({
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
  nbsp: " ",
  ndash: "–",
  mdash: "—",
  lsquo: "‘",
  rsquo: "’",
  ldquo: "“",
  rdquo: "”",
  hellip: "…",
});

function decodeHtmlEntities(str) {
  return String(str ?? "").replace(
    /&(#x[0-9a-fA-F]+|#\d+|[a-zA-Z]+);/g,
    (full, ent) => {
      if (ent.startsWith("#x") || ent.startsWith("#X")) {
        const cp = Number.parseInt(ent.slice(2), 16);
        return Number.isFinite(cp) && cp > 0 && cp <= 0x10ffff ? String.fromCodePoint(cp) : full;
      }
      if (ent.startsWith("#")) {
        const cp = Number.parseInt(ent.slice(1), 10);
        return Number.isFinite(cp) && cp > 0 && cp <= 0x10ffff ? String.fromCodePoint(cp) : full;
      }
      return HTML_ENTITY_MAP[ent.toLowerCase()] ?? full;
    },
  );
}

/**
 * Strip untrusted HTML tags, scripts, styles, and event payloads purely in JS without ever
 * touching DOMParser/innerHTML, returning normalized plain prose.
 */
export function extractTextFromUntrustedHtml(html) {
  let s = String(html ?? "");
  // Remove dangerous/non-content blocks completely before stripping remaining markup tags.
  s = s.replace(/<!--[\s\S]*?-->/g, " ");
  s = s.replace(
    /<(script|style|noscript|iframe|object|embed|svg|template)\b[^>]*>[\s\S]*?<\/\1>/gi,
    " ",
  );
  // Preserve structural breaks across paragraphs, headings, and list items.
  s = s.replace(/<\/(p|div|h[1-6]|li|blockquote|section|article|tr|header|footer)>/gi, "\n");
  s = s.replace(/<br\s*\/?>/gi, "\n");
  s = s.replace(/<[^>]+>/g, " ");
  s = decodeHtmlEntities(s);
  return s
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map((line) => line.replace(/[ \t]+/g, " ").trim())
    .filter(Boolean)
    .join("\n");
}

function stripMarkdownSyntax(md) {
  return String(md ?? "")
    .replace(/\r\n?/g, "\n")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/```[\s\S]*?```/g, (block) => block.replace(/```[^\n]*\n?/g, "").trim())
    .replace(/`([^`]+)`/g, "$1")
    .replace(/(\*\*|__)(.*?)\1/g, "$2")
    .replace(/(\*|_)(.*?)\1/g, "$2")
    .replace(/^\s*[-*+]\s+/gm, "")
    .replace(/^\s*>\s?/gm, "")
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .join("\n");
}

function detectBinarySignature(raw) {
  const s = String(raw ?? "");
  if (s.includes("\u0000")) return "NUL bytes detected — binary files cannot be proofread.";
  if (s.startsWith("%PDF-")) {
    return "Unsupported binary PDF header — export or paste plain text, Markdown, or HTML.";
  }
  if (s.startsWith("PK\u0003\u0004")) {
    return "Unsupported binary ZIP/DOCX archive — paste text or upload .txt, .md, or .html.";
  }
  if (s.startsWith("\u0089PNG") || s.startsWith("RIFF") || s.startsWith("ID3")) {
    return "Unsupported binary media file — upload .txt, .md, or .html.";
  }
  return null;
}

/**
 * Validate and extract clean prose from uploaded .txt, .md, or .html content.
 * Throws descriptive errors for empty, oversized, binary, or non-text payloads.
 */
export function parseDocumentUpload(rawContent, fileName = "document.txt") {
  const name = String(fileName || "document.txt");
  const textInput = String(rawContent ?? "");
  if (textInput.length > MAX_UPLOAD_BYTES) {
    throw new Error(`File exceeds ${Math.round(MAX_UPLOAD_BYTES / 1e6)} MB plain-text limit.`);
  }
  const binaryErr = detectBinarySignature(textInput);
  if (binaryErr) throw new Error(binaryErr);

  const lower = name.toLowerCase();
  let format = "txt";
  let title = name.replace(/\.[^.]+$/, "") || "Uploaded Draft";
  let cleanText = "";

  if (
    lower.endsWith(".html") || lower.endsWith(".htm") ||
    /<!doctype\s+html|<html[\s>]/i.test(textInput)
  ) {
    format = "html";
    const titleMatch = textInput.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
    if (titleMatch?.[1]?.trim()) {
      title = decodeHtmlEntities(titleMatch[1].replace(/<[^>]+>/g, "").trim());
    }
    cleanText = extractTextFromUntrustedHtml(textInput);
  } else if (lower.endsWith(".md") || lower.endsWith(".markdown")) {
    format = "md";
    const headingMatch = textInput.match(/^#\s+(.+)$/m);
    if (headingMatch?.[1]?.trim()) {
      title = headingMatch[1].trim();
    }
    cleanText = stripMarkdownSyntax(textInput);
  } else {
    format = "txt";
    cleanText = textInput
      .replace(/\r\n?/g, "\n")
      .split("\n")
      .map((line) => line.replace(/[ \t]+/g, " ").trim())
      .filter(Boolean)
      .join("\n");
  }

  if (!cleanText.trim()) {
    throw new Error(`"${name}" contains no readable text after formatting cleanup.`);
  }

  return {
    title,
    format,
    fileName: name,
    text: cleanText,
    byteLength: new TextEncoder().encode(cleanText).length,
  };
}

/**
 * Segment document prose into deterministic sentence/clause units for per-clause proofing,
 * plain-language simplification, and synchronized audio playback.
 */
export function segmentDocumentClauses(rawText, maxClauses = MAX_CLAUSES) {
  const normalized = String(rawText ?? "")
    .replace(/\r\n?/g, "\n")
    .trim();
  if (!normalized) return [];

  const paragraphs = normalized.split(/\n+/).map((p) => p.trim()).filter(Boolean);
  const clauses = [];
  let cursor = 0;

  for (let pIdx = 0; pIdx < paragraphs.length; pIdx++) {
    const para = paragraphs[pIdx];
    const rawSentences = para
      .split(/(?<=[.!?])\s+(?=[A-Z0-9“"'(a-z])/)
      .map((s) => s.trim())
      .filter(Boolean);

    for (const sentence of rawSentences) {
      if (clauses.length >= maxClauses) break;
      const idx = clauses.length;
      const words = sentence.split(/\s+/).filter(Boolean);
      const startOffset = cursor;
      const endOffset = startOffset + sentence.length;
      clauses.push({
        id: `c${idx + 1}`,
        clauseNumber: `C${idx + 1}`,
        paragraphIndex: pIdx,
        text: sentence,
        wordCount: words.length,
        startOffset,
        endOffset,
      });
      cursor = endOffset + 1;
    }
    if (clauses.length >= maxClauses) break;
  }

  return clauses;
}

/** Estimate English syllable count for Flesch Reading Ease & Flesch–Kincaid Grade Level. */
export function countSyllables(word) {
  const clean = String(word ?? "").toLowerCase().replace(/[^a-z]/g, "");
  if (!clean) return 0;
  if (clean.length <= 3) return 1;
  const trimmed = clean
    .replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/, "")
    .replace(/^y/, "");
  const groups = trimmed.match(/[aeiouy]{1,2}/g);
  return Math.max(1, groups ? groups.length : 1);
}

/** Compute deterministic readability telemetry (Flesch Reading Ease, FK Grade, complex words, WPM time). */
export function computeReadabilityMetrics(text) {
  const s = String(text ?? "").trim();
  if (!s) {
    return {
      words: 0,
      sentences: 0,
      syllables: 0,
      complexWords: 0,
      avgSentenceWords: 0,
      fleschEase: 0,
      fkGrade: 0,
      band: "Empty",
      readSeconds: 0,
    };
  }

  const words = s.match(/[\p{L}\p{N}'’-]+/gu) || [];
  const sentenceMatches = s.split(/[.!?]+(?:\s|$)|\n+/).map((x) => x.trim()).filter(Boolean);
  const sentenceCount = Math.max(1, sentenceMatches.length);
  const wordCount = Math.max(1, words.length);

  let syllables = 0;
  let complexWords = 0;
  for (const w of words) {
    const syl = countSyllables(w);
    syllables += syl;
    if (syl >= 3) complexWords += 1;
  }

  const asl = wordCount / sentenceCount;
  const asw = syllables / wordCount;
  const fleschEaseRaw = 206.835 - 1.015 * asl - 84.6 * asw;
  const fkGradeRaw = 0.39 * asl + 11.8 * asw - 15.59;
  const fleschEase = Math.round(Math.max(0, Math.min(100, fleschEaseRaw)) * 10) / 10;
  const fkGrade = Math.round(Math.max(0, Math.min(20, fkGradeRaw)) * 10) / 10;

  let band = "College Graduate";
  if (fleschEase >= 80) band = "Easy (Grade 5–6)";
  else if (fleschEase >= 65) band = "Plain English";
  else if (fleschEase >= 50) band = "Standard";
  else if (fleschEase >= 30) band = "Dense / Academic";
  else band = "Very Dense / Legal";

  return {
    words: words.length,
    sentences: sentenceCount,
    syllables,
    complexWords,
    avgSentenceWords: Math.round(asl * 10) / 10,
    fleschEase,
    fkGrade,
    band,
    readSeconds: Math.max(1, Math.round((words.length / 200) * 60)),
  };
}

/** Word-level LCS diff -> [{ type: 'equal' | 'del' | 'ins', text }]. */
export function diffTokens(beforeText, afterText) {
  const a = String(beforeText ?? "").trim().split(/\s+/).filter(Boolean);
  const b = String(afterText ?? "").trim().split(/\s+/).filter(Boolean);
  const n = a.length;
  const m = b.length;
  const dp = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));

  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }

  const ops = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      ops.push({ type: "equal", text: a[i] });
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      ops.push({ type: "del", text: a[i++] });
    } else {
      ops.push({ type: "ins", text: b[j++] });
    }
  }
  while (i < n) ops.push({ type: "del", text: a[i++] });
  while (j < m) ops.push({ type: "ins", text: b[j++] });
  return ops;
}

/**
 * Group contiguous word-level deletions/insertions into actionable Accept/Reject rewrite hunks.
 * Each hunk preserves exact original vs proposed spans and defaults to "pending".
 */
export function buildClauseDiffHunks(
  clauseId,
  originalText,
  proposedText,
  sourceStage = "grammar",
) {
  const ops = diffTokens(originalText, proposedText);
  const hunks = [];
  let idx = 0;
  let hunkNum = 0;

  while (idx < ops.length) {
    if (ops[idx].type === "equal") {
      idx += 1;
      continue;
    }
    const delTokens = [];
    const insTokens = [];
    while (idx < ops.length && ops[idx].type !== "equal") {
      if (ops[idx].type === "del") delTokens.push(ops[idx].text);
      else insTokens.push(ops[idx].text);
      idx += 1;
    }
    hunkNum += 1;
    const kind = delTokens.length && insTokens.length
      ? "replace"
      : insTokens.length
      ? "insert"
      : "delete";
    hunks.push({
      id: `${clauseId}-${sourceStage}-h${hunkNum}`,
      clauseId,
      sourceStage,
      kind,
      originalText: delTokens.join(" "),
      proposedText: insTokens.join(" "),
      status: "pending",
    });
  }

  return { ops, hunks };
}

/**
 * Apply per-hunk Accept/Reject decisions on top of a clause's word diff so individual
 * edits can be cherry-picked without destroying surrounding prose.
 */
export function applyHunkDecisionsToClause(
  originalText,
  proposedText,
  hunks,
  { acceptPending = false } = {},
) {
  const ops = diffTokens(originalText, proposedText);
  const out = [];
  let idx = 0;
  let hunkIdx = 0;

  while (idx < ops.length) {
    if (ops[idx].type === "equal") {
      out.push(ops[idx].text);
      idx += 1;
      continue;
    }
    const delTokens = [];
    const insTokens = [];
    while (idx < ops.length && ops[idx].type !== "equal") {
      if (ops[idx].type === "del") delTokens.push(ops[idx].text);
      else insTokens.push(ops[idx].text);
      idx += 1;
    }
    const hunk = hunks?.[hunkIdx];
    hunkIdx += 1;
    const useProposed = hunk
      ? hunk.status === "accepted" || (acceptPending && hunk.status === "pending")
      : acceptPending;
    if (useProposed) {
      out.push(...insTokens);
    } else {
      out.push(...delTokens);
    }
  }

  return out.join(" ").trim();
}

/**
 * Compose the full working document from segmented clauses + active grammar/simplifier outputs
 * and per-hunk Accept/Reject decisions.
 */
export function composeAcceptedDocument(
  clauses,
  clauseStates,
  { activeLayer = "grammar", acceptPending = false } = {},
) {
  if (!Array.isArray(clauses) || !clauses.length) return "";
  const parts = [];

  for (const clause of clauses) {
    const cs = clauseStates?.[clause.id];
    if (!cs) {
      parts.push(clause.text);
      continue;
    }
    if (activeLayer === "simplify" && cs.simplifiedText) {
      const resolved = cs.simplifyHunks?.length
        ? applyHunkDecisionsToClause(
          cs.grammarAcceptedText || clause.text,
          cs.simplifiedText,
          cs.simplifyHunks,
          { acceptPending },
        )
        : cs.simplifiedText;
      parts.push(resolved || clause.text);
    } else if (cs.grammarText) {
      const resolved = cs.grammarHunks?.length
        ? applyHunkDecisionsToClause(clause.text, cs.grammarText, cs.grammarHunks, {
          acceptPending,
        })
        : cs.grammarText;
      parts.push(resolved || clause.text);
    } else {
      parts.push(clause.text);
    }
  }

  return parts.join("\n");
}

/**
 * Build non-overlapping character highlight spans inside the displayed reader surface text
 * for CSS.highlights (`cw-grammar-edit`, `cw-simplify-edit`, `cw-spoken-active`) and `<mark>` fallback.
 */
export function buildReaderHighlightSpans(
  displayText,
  {
    clauses = [],
    clauseStates = {},
    activeSpokenText = "",
  } = {},
) {
  const text = String(displayText ?? "");
  if (!text) return [];
  const candidates = [];

  const pushMatch = (needle, kind, priority) => {
    const q = String(needle ?? "").trim();
    if (!q || q.length < 2) return;
    let from = 0;
    while (from < text.length) {
      const idx = text.indexOf(q, from);
      if (idx < 0) break;
      candidates.push({ start: idx, end: idx + q.length, kind, priority, text: q });
      from = idx + q.length;
      if (kind === "spoken-active") break;
    }
  };

  if (activeSpokenText) {
    pushMatch(activeSpokenText, "spoken-active", 30);
  }

  for (const clause of clauses) {
    const cs = clauseStates?.[clause.id];
    if (!cs) continue;
    for (const h of cs.grammarHunks || []) {
      if (h.status === "accepted" && h.proposedText) {
        pushMatch(h.proposedText, "grammar-edit", 20);
      } else if (h.status === "pending" && h.originalText) {
        pushMatch(h.originalText, "grammar-pending", 15);
      }
    }
    for (const h of cs.simplifyHunks || []) {
      if (h.status === "accepted" && h.proposedText) {
        pushMatch(h.proposedText, "simplify-edit", 18);
      } else if (h.status === "pending" && h.originalText) {
        pushMatch(h.originalText, "simplify-pending", 12);
      }
    }
  }

  candidates.sort((a, b) => (a.start - b.start) || (b.priority - a.priority));
  const accepted = [];
  let lastEnd = 0;
  for (const sp of candidates) {
    if (sp.start < lastEnd) continue;
    accepted.push(sp);
    lastEnd = sp.end;
  }
  return accepted;
}

/** Partition a text string into plain and highlighted segments for `<mark>` DOM fallback. */
export function segmentTextByHighlights(text, spans) {
  const s = String(text ?? "");
  if (!s) return [];
  const ordered = [...(spans || [])].sort((a, b) => a.start - b.start);
  const segments = [];
  let cursor = 0;
  for (const sp of ordered) {
    if (sp.start > cursor) {
      segments.push({ kind: null, text: s.slice(cursor, sp.start) });
    }
    if (sp.end > sp.start) {
      segments.push({ kind: sp.kind, text: s.slice(sp.start, sp.end) });
      cursor = sp.end;
    }
  }
  if (cursor < s.length) {
    segments.push({ kind: null, text: s.slice(cursor) });
  }
  return segments;
}

/**
 * Convert KittenTTS `inspection.chunks` (`{ text, samples }`) into cumulative audio playback
 * timestamps (seconds) at 24,000 Hz so `<audio>` timeupdate tracks the active spoken clause.
 */
export function buildSpokenClauseTimeline(chunks, sampleRate = SAMPLE_RATE) {
  if (!Array.isArray(chunks) || !chunks.length || !Number.isFinite(sampleRate) || sampleRate <= 0) {
    return [];
  }
  const timeline = [];
  let cursorSec = 0;
  for (let i = 0; i < chunks.length; i++) {
    const c = chunks[i];
    const samples = Math.max(0, Number(c?.samples ?? 0));
    const durationSec = samples / sampleRate;
    const startSec = cursorSec;
    const endSec = startSec + durationSec;
    timeline.push({
      index: i,
      text: String(c?.text ?? "").trim(),
      ipa: String(c?.ipa ?? "").trim(),
      tokenCount: Number(c?.tokenCount ?? 0),
      samples,
      startSec,
      endSec,
      durationSec,
    });
    cursorSec = endSec;
  }
  return timeline;
}

/** Locate the active spoken chunk in `timeline` for the current `<audio>.currentTime`. */
export function findActiveSpokenClause(timeline, currentTimeSec) {
  if (!Array.isArray(timeline) || !timeline.length) return null;
  const t = Math.max(0, Number(currentTimeSec) || 0);
  for (const item of timeline) {
    if (t >= item.startSec && t < item.endSec) return item;
  }
  const last = timeline[timeline.length - 1];
  if (t >= last.startSec && t <= last.endSec + 0.05) return last;
  return null;
}

// ── OWASP-Safe CSV, Escaped Markdown, Plain Text & JSON Exports ──────────────

export const EXPORT_CSV_COLUMNS = Object.freeze([
  "clause_id",
  "original_text",
  "grammar_text",
  "simplified_text",
  "accepted_hunks",
  "rejected_hunks",
  "pending_hunks",
  "before_fk_grade",
  "after_fk_grade",
]);

/** Neutralize spreadsheet formula triggers (=, +, -, @, TAB, CR) per OWASP CSV Injection guidance. */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\s]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  return `"${s.replace(/"/g, '""')}"`;
}

/** Escape Markdown special table/formatting characters for safe Markdown export. */
export function escapeMarkdownInline(text) {
  return String(text ?? "")
    .replace(/\r?\n/g, " ")
    .replace(/([\\|*`#[\]_])/g, "\\$1");
}

export function formatWritingReportCsv({ clauses = [], clauseStates = {} } = {}) {
  const rows = [EXPORT_CSV_COLUMNS.join(",")];
  for (const clause of clauses) {
    const cs = clauseStates?.[clause.id] || {};
    const allHunks = [...(cs.grammarHunks || []), ...(cs.simplifyHunks || [])];
    const accepted = allHunks.filter((h) => h.status === "accepted").length;
    const rejected = allHunks.filter((h) => h.status === "rejected").length;
    const pending = allHunks.filter((h) => h.status === "pending").length;
    const afterText = cs.simplifiedText || cs.grammarText || clause.text;
    const mBefore = computeReadabilityMetrics(clause.text);
    const mAfter = computeReadabilityMetrics(afterText);
    rows.push(
      [
        clause.clauseNumber,
        clause.text,
        cs.grammarText || "",
        cs.simplifiedText || "",
        accepted,
        rejected,
        pending,
        mBefore.fkGrade,
        mAfter.fkGrade,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return `${rows.join("\r\n")}\r\n`;
}

export function formatWritingMarkdown({
  title = "Clear Write Draft",
  format = "txt",
  acceptedText = "",
  beforeMetrics = null,
  afterMetrics = null,
  clauses = [],
  clauseStates = {},
  audioMeta = null,
  timings = {},
} = {}) {
  const b = beforeMetrics || computeReadabilityMetrics("");
  const a = afterMetrics || b;
  const lines = [
    `# Clear Write Studio Report — ${escapeMarkdownInline(title)}`,
    "",
    `- **Source Format:** \`${escapeMarkdownInline(format)}\``,
    `- **Before Readability:** Flesch Ease ${b.fleschEase} (${b.band}) · FK Grade ${b.fkGrade} · ${b.words} words`,
    `- **After Readability:** Flesch Ease ${a.fleschEase} (${a.band}) · FK Grade ${a.fkGrade} · ${a.words} words`,
    `- **Stage 1 Latency (Grammar):** ${
      timings.stage1Ms != null ? `${timings.stage1Ms} ms` : "not run"
    }`,
    `- **Stage 2 Latency (KittenTTS 24 kHz):** ${
      timings.stage2Ms != null ? `${timings.stage2Ms} ms` : "not run"
    }`,
    `- **Stage 3 Latency (FLAN-T5 Simplifier):** ${
      timings.stage3Ms != null ? `${timings.stage3Ms} ms` : "not run"
    }`,
  ];
  if (audioMeta?.durSec) {
    lines.push(
      `- **Audio Narration:** ${audioMeta.voice} · ${
        audioMeta.durSec.toFixed(2)
      } s (${audioMeta.rtf}× RTF)`,
    );
  }
  lines.push("", "## Final Composed Prose", "", acceptedText || "(empty)", "", "## Clause Audit");
  lines.push("| Clause | Original | Proofed / Simplified |");
  lines.push("| --- | --- | --- |");
  for (const clause of clauses) {
    const cs = clauseStates?.[clause.id] || {};
    const out = cs.simplifiedText || cs.grammarText || clause.text;
    lines.push(
      `| ${escapeMarkdownInline(clause.clauseNumber)} | ${escapeMarkdownInline(clause.text)} | ${
        escapeMarkdownInline(out)
      } |`,
    );
  }
  lines.push("", `> ${DISCLAIMER_TEXT}`, "");
  return lines.join("\n");
}

export function formatWritingJson({
  title = "Clear Write Draft",
  format = "txt",
  originalText = "",
  acceptedText = "",
  beforeMetrics = null,
  afterMetrics = null,
  clauses = [],
  clauseStates = {},
  audioMeta = null,
  builtInAi = null,
  timings = {},
} = {}) {
  return JSON.stringify(
    {
      schema: "webai.show/clear-write/v1",
      generatedAt: new Date().toISOString(),
      title,
      format,
      pipeline: {
        stage1: {
          repo: STAGE1_REPO,
          upstreamModel: STAGE1_UPSTREAM,
          task: STAGE1_TASK,
          dtype: STAGE1_DTYPE,
          sizeMB: STAGE1_SIZE_MB,
          license: STAGE1_LICENSE,
          latencyMs: timings.stage1Ms ?? null,
        },
        stage2: {
          repo: STAGE2_REPO,
          upstreamModel: STAGE2_UPSTREAM,
          task: STAGE2_TASK,
          dtype: STAGE2_DTYPE,
          sizeMB: STAGE2_SIZE_MB,
          license: STAGE2_LICENSE,
          latencyMs: timings.stage2Ms ?? null,
        },
        stage3: {
          repo: STAGE3_REPO,
          upstreamModel: STAGE3_UPSTREAM,
          task: STAGE3_TASK,
          dtype: STAGE3_DTYPE,
          sizeMB: STAGE3_SIZE_MB,
          license: STAGE3_LICENSE,
          latencyMs: timings.stage3Ms ?? null,
        },
      },
      builtInAi: builtInAi || { available: false },
      readability: {
        before: beforeMetrics,
        after: afterMetrics,
      },
      audio: audioMeta || null,
      originalText,
      acceptedText,
      clauses: clauses.map((c) => ({
        ...c,
        ...(clauseStates?.[c.id] || {}),
      })),
    },
    null,
    2,
  );
}
