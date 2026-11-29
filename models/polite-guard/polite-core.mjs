// Pure deterministic domain logic, presets, CSV/JSON formatters, clause ablation,
// word-level diff, Politeness Index, and 2x2 Tone x Urgency matrix for Intel/polite-guard.
// Zero DOM dependencies — shared by browser routes, worker.js, and Node tests.

export const MODEL_ID = "Intel/polite-guard";
export const MODEL_LICENSE = "Apache-2.0";
export const BASE_MODEL_ID = "google-bert/bert-base-uncased";
export const PIPELINE_TASK = "text-classification";
export const WASM_DTYPE = "q8";
export const WASM_SIZE_BYTES = 110_300_605;
export const WASM_SIZE_MB = 110.3;
export const MAX_SEQ_LEN = 512;

export const STAGE2_MODEL_ID = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_LICENSE = "MIT";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 70;

export const DEFAULT_ESCALATION_THRESHOLD = 0.5;

// Exact id2label mapping verified from Intel/polite-guard/config.json.
export const ID2LABEL = Object.freeze({
  0: "polite",
  1: "somewhat polite",
  2: "neutral",
  3: "impolite",
});

export const LABEL_ORDER = Object.freeze([
  "polite",
  "somewhat polite",
  "neutral",
  "impolite",
]);

export const LABEL_META = Object.freeze({
  polite: {
    id: 0,
    label: "polite",
    title: "Polite",
    short: "Polite",
    weight: 100,
    tone: "good",
    description:
      "Considerate, respectful, and warm; uses courteous framing and collaborative phrasing.",
  },
  "somewhat polite": {
    id: 1,
    label: "somewhat polite",
    title: "Somewhat Polite",
    short: "Somewhat Polite",
    weight: 68,
    tone: "accent",
    description:
      "Generally respectful and civil, though lighter on warmth or explicit courtesy markers.",
  },
  neutral: {
    id: 2,
    label: "neutral",
    title: "Neutral",
    short: "Neutral",
    weight: 42,
    tone: "warn",
    description:
      "Straightforward and factual without explicit warmth or hostility.",
  },
  impolite: {
    id: 3,
    label: "impolite",
    title: "Impolite",
    short: "Impolite",
    weight: 0,
    tone: "bad",
    description:
      "Blunt, dismissive, hostile, or disrespectful toward the recipient.",
  },
});

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    step: "1",
    title: "WordPiece Tokenizer",
    detail: "Uncased BERT vocab (30,522 tokens), max 512 tokens with [CLS] / [SEP].",
  },
  {
    step: "2",
    title: "BERT-base Encoder (q8)",
    detail: "12 transformer layers, 12 heads, 768 hidden dim (110.30 MB INT8 WASM).",
  },
  {
    step: "3",
    title: "4-Class Sequence Head",
    detail: "Pooled [CLS] projection into 4 logits: polite, somewhat polite, neutral, impolite.",
  },
  {
    step: "4",
    title: "Softmax + Index",
    detail: "top_k: null returns all 4 probabilities + composite 0-100 Politeness Index.",
  },
]);

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "pr-polite",
    label: "PR Review · Polite",
    expectedTier: "polite",
    context: "Code Review",
    text: "Thank you so much for putting this pull request together! The worker cleanup looks very clean. When you have a moment, could we please add a brief unit test for the empty-input edge case? Happy to pair if helpful.",
  },
  {
    id: "support-somewhat",
    label: "Support · Somewhat Polite",
    expectedTier: "somewhat polite",
    context: "Customer Support",
    text: "Hi team, thanks for looking into ticket 4821. Could you share an update on when the invoice PDF export will be fixed? Let me know if you need any extra logs from our account.",
  },
  {
    id: "status-neutral",
    label: "Ops Update · Neutral",
    expectedTier: "neutral",
    context: "Operations",
    text: "Deployment v2.14.0 completed at 14:30 UTC across us-east and eu-west regions. Database migration 041 ran in 3.2 seconds with zero failed health checks.",
  },
  {
    id: "email-impolite",
    label: "Escalation · Impolite",
    expectedTier: "impolite",
    context: "Workplace Email",
    text: "This release is completely useless and you clearly did not test a single thing before shipping. Stop wasting my time with excuses and fix this broken garbage right now.",
  },
  {
    id: "mixed-thread",
    label: "Mixed Multi-Sentence",
    expectedTier: "mixed",
    context: "Mixed Thread",
    text: "Thank you for sending over the draft roadmap earlier today. The Q3 timeline section lists twelve milestones across four teams. However, this budget estimate is sloppy and honestly ridiculous to put in front of leadership. Could we please revise the staffing table before Friday?",
  },
]);

export const ABLATION_PRESETS = Object.freeze([
  {
    id: "ablate-polite",
    label: "Polite Request (Courtesy Markers)",
    text: "Could you please review this pull request when you have a moment? Thank you so much for your help!",
  },
  {
    id: "ablate-impolite",
    label: "Harsh Demand (Hostility Triggers)",
    text: "This code is completely useless and you clearly did not read the spec. Fix this mess right now and stop wasting my time.",
  },
  {
    id: "ablate-mixed",
    label: "Polite Wrapper + Blunt Core",
    text: "Hi team, I appreciate your quick reply, but this workaround is terrible and totally unacceptable. Please send a real fix today.",
  },
]);

export const CALIBRATION_LADDER = Object.freeze([
  {
    step: 1,
    rung: "Hostile Demand",
    text: "This API is garbage and you clearly have no idea what you are doing. Fix it now.",
  },
  {
    step: 2,
    rung: "Impatient Blunt",
    text: "This endpoint is still broken. Stop delaying and push a fix immediately.",
  },
  {
    step: 3,
    rung: "Terse Command",
    text: "Fix the 500 error on the /v2/orders endpoint before the release.",
  },
  {
    step: 4,
    rung: "Factual Report",
    text: "The /v2/orders endpoint returns HTTP 500 when the discount field is null.",
  },
  {
    step: 5,
    rung: "Direct Ask",
    text: "Can you take a look at the /v2/orders 500 error when discount is null?",
  },
  {
    step: 6,
    rung: "Courteous Ask",
    text: "Hi, could you please check the /v2/orders 500 error when you get a chance?",
  },
  {
    step: 7,
    rung: "Warm Collaborative",
    text: "Thanks for maintaining the orders service! Could you please look into a 500 error we saw when discount is null?",
  },
  {
    step: 8,
    rung: "Gracious Appreciation",
    text: "Thank you so much for all your help on the orders service! Whenever you have a moment, would you mind checking a small 500 error when discount is null? I really appreciate your time.",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze([
  {
    id: "support-queue",
    label: "Customer Support Queue (CSV)",
    format: "csv",
    content: [
      "author,channel,message",
      'Maya Chen,billing,"Thank you so much for resolving our duplicate invoice so quickly! We really appreciate your help."',
      'Derek Vance,outage,"Your dashboard is completely useless and your support team is incompetent. Cancel this trash immediately!"',
      'Priya Patel,api,"The webhook retry header is missing X-Attempt-Count in version 3.1."',
      'Derek Vance,outage,"Stop sending canned apologies and fix the broken checkout before we walk away."',
      'Liam OConnor,onboarding,"Hi team, could you please enable SSO for our staging workspace when you have a moment? Thanks!"',
      'Sora Takahashi,billing,"Invoice 9041 was paid via ACH on Tuesday morning."',
    ].join("\n"),
  },
  {
    id: "pr-review",
    label: "PR Review Thread (Chat Log)",
    format: "chat",
    content: [
      "Elena: Thank you for cleaning up the worker queue! The FIFO serialization is super clear.",
      "Marcus: Why on earth did you write this ugly hack? Did you even read the codebase before opening a PR?",
      "Elena: Good catch on the edge case — could we please extract the epoch check into a helper?",
      "Devon: Unit tests pass locally on Node 25 with 0 failures.",
      "Marcus: This is sloppy garbage and a waste of reviewer time. Rewrite the whole module.",
      "Aisha: Appreciate the fast turnaround! Happy to approve once the boundary test lands.",
    ].join("\n"),
  },
  {
    id: "community-csv",
    label: "Community Forum Export (Ragged CSV Safe)",
    format: "csv",
    content: [
      "author,topic,message",
      'Noah,docs,"Thanks for publishing the WebGPU guide! One quick suggestion: could you add an example for WASM fallback?"',
      'Rory,bug,"This project is pathetic and broken. Nobody cares about users anymore."',
      'Keiko,release,"v4.2 changelog lists 14 bug fixes and 3 performance improvements."',
      'Sam,help,"=SUM(A1:A2) Why does my build fail? Please help if you have time, thank you!"',
    ].join("\n"),
  },
]);

export const WILD_DRAFTS = Object.freeze([
  {
    id: "pr-harsh",
    label: "Abrasive PR Review",
    harsh:
      "This pull request is completely sloppy and you obviously did not bother testing the mobile layout. Stop wasting my time and rewrite this mess immediately.",
    suggestion:
      "Thank you for putting this pull request together! I noticed a few mobile layout issues during testing. Could we please tighten the responsive grid before merging? Happy to pair if helpful.",
  },
  {
    id: "outage-angry",
    label: "Angry Outage Email",
    harsh:
      "Your service is absolute garbage and goes down every single week. Your engineers are clueless. Fix our production login right now or we are done.",
    suggestion:
      "Hi support team, our production login is currently returning 503 errors and blocking our customers. Could you please escalate this to the on-call engineer and share an ETA? Thank you for your urgent help.",
  },
  {
    id: "stakeholder-blunt",
    label: "Blunt Stakeholder Note",
    harsh:
      "Your forecast makes no sense at all and it is ridiculous that you sent this to the exec team without checking the numbers.",
    suggestion:
      "Thanks for sharing the Q4 forecast draft! Before we send it to leadership, could we please double-check the regional retention numbers together? I appreciate the work you put into pulling this together.",
  },
  {
    id: "support-dismissive",
    label: "Dismissive Support Reply",
    harsh:
      "If you actually bothered reading the manual you would not be opening useless tickets like this. Figure it out yourself.",
    suggestion:
      "Thank you for reaching out! That setting is tucked away in the workspace configuration guide — here is the direct link and exact steps, and please let me know if I can walk through it with you.",
  },
]);

export const DEESCALATION_CHIPS = Object.freeze([
  { label: "+ Thank you for...", snippet: "Thank you for your time on this. " },
  { label: "+ Could you please...", snippet: " Could you please help us take a look when you have a moment?" },
  { label: "+ Happy to pair", snippet: " Happy to pair or share extra context if helpful." },
  { label: "+ Appreciate your help", snippet: " I really appreciate your help!" },
]);

export const URGENCY_CANDIDATE_LABELS = Object.freeze([
  "urgent production outage",
  "security or billing incident",
  "routine support question",
  "minor feature request",
]);

export const URGENT_LABEL_SET = new Set([
  "urgent production outage",
  "security or billing incident",
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "polite-urgent",
    label: "Polite Urgent Escalation",
    expectedQuadrant: "polite-urgent",
    text: "Hello team, thank you so much for your help as always! Unfortunately our production payment checkout just started returning HTTP 503 for all customers across North America. Could you please page the on-call engineer right away? We really appreciate any quick update.",
  },
  {
    id: "abrasive-low",
    label: "Abrasive Low-Priority Rant",
    expectedQuadrant: "impolite-low",
    text: "Whoever designed the sidebar icon spacing is completely clueless and lazy. This ugly 2-pixel alignment looks pathetic and you clearly have zero taste. Add a dark-purple theme toggle already!",
  },
  {
    id: "hostile-urgent",
    label: "Hostile Urgent Outage",
    expectedQuadrant: "impolite-urgent",
    text: "Your pathetic authentication service is completely down right now and locking out our entire 400-person hospital staff! Stop making useless excuses and get an engineer on this outage immediately!",
  },
  {
    id: "polite-routine",
    label: "Polite Routine Question",
    expectedQuadrant: "polite-low",
    text: "Hi there, thank you for building such a helpful tool! Whenever someone has a free moment next week, could you please let me know if we can export reports in Markdown format too? No rush at all.",
  },
]);

// ── Score Normalization & Politeness Index ───────────────────────────────────

/**
 * Normalize raw pipeline("text-classification", ..., { top_k: null }) output into
 * a deterministic 4-class distribution, composite Politeness Index (0..100),
 * dominant class, and NaN count.
 */
export function normalizePolitenessScores(rawScores) {
  const list = Array.isArray(rawScores) ? rawScores : [];
  const scoreMap = new Map();
  let nanCount = 0;

  for (const item of list) {
    if (!item || typeof item !== "object") continue;
    const rawLabel = String(item.label ?? "").trim().toLowerCase();
    const numeric = Number(item.score);
    if (!Number.isFinite(numeric)) {
      nanCount += 1;
      if (rawLabel) scoreMap.set(rawLabel, 0);
    } else if (rawLabel) {
      scoreMap.set(rawLabel, Math.max(0, Math.min(1, numeric)));
    }
  }

  const ordered = LABEL_ORDER.map((label) => {
    const score = scoreMap.has(label) ? scoreMap.get(label) : 0;
    const meta = LABEL_META[label];
    return {
      label,
      title: meta.title,
      tone: meta.tone,
      score,
    };
  });

  const ranked = ordered.slice().sort((a, b) => b.score - a.score);
  const top = ranked[0] || { label: "neutral", title: "Neutral", tone: "warn", score: 0 };

  let weighted = 0;
  let totalProb = 0;
  for (const entry of ordered) {
    weighted += entry.score * LABEL_META[entry.label].weight;
    totalProb += entry.score;
  }
  const politenessIndex =
    totalProb > 0 ? Math.round((weighted / totalProb) * 10) / 10 : 50;

  const byLabel = {
    polite: scoreMap.get("polite") ?? 0,
    "somewhat polite": scoreMap.get("somewhat polite") ?? 0,
    neutral: scoreMap.get("neutral") ?? 0,
    impolite: scoreMap.get("impolite") ?? 0,
  };

  return {
    ordered,
    ranked,
    byLabel,
    topLabel: top.label,
    topTitle: top.title,
    topTone: top.tone,
    topScore: top.score,
    politenessIndex,
    nanCount,
  };
}

/**
 * Split text into meaningful sentences for sentence-level breakdown while preserving order.
 */
export function splitSentences(text, maxSentences = 16) {
  const src = String(text ?? "").trim();
  if (!src) return [];
  const raw = src
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.trim())
    .filter(Boolean);
  return raw.slice(0, maxSentences);
}

// ── Basics: Leave-One-Phrase-Out Sensitivity Ablation ────────────────────────

/**
 * Build deterministic leave-one-phrase-out (word or 2-word courtesy/hostility phrase)
 * ablation candidates from an input string.
 */
export function buildAblationCandidates(text, maxCandidates = 18) {
  const src = String(text ?? "").trim();
  if (!src) return [];

  const tokens = [];
  const wordRe = /[A-Za-z0-9']+(?:[-'][A-Za-z0-9']+)?/g;
  for (const m of src.matchAll(wordRe)) {
    tokens.push({
      word: m[0],
      start: m.index,
      end: m.index + m[0].length,
    });
  }
  if (!tokens.length) return [];

  // Group common 2-word politeness/hostility phrases when adjacent, otherwise single words.
  const PHRASE_PAIRS = new Set([
    "thank you",
    "could you",
    "would you",
    "so much",
    "right now",
    "my time",
    "did not",
    "stop wasting",
    "no idea",
    "totally unacceptable",
    "completely useless",
    "a moment",
  ]);

  const spans = [];
  let i = 0;
  while (i < tokens.length) {
    if (i + 1 < tokens.length) {
      const pairKey = `${tokens[i].word.toLowerCase()} ${tokens[i + 1].word.toLowerCase()}`;
      if (PHRASE_PAIRS.has(pairKey)) {
        spans.push({
          phrase: src.slice(tokens[i].start, tokens[i + 1].end),
          start: tokens[i].start,
          end: tokens[i + 1].end,
        });
        i += 2;
        continue;
      }
    }
    spans.push({
      phrase: tokens[i].word,
      start: tokens[i].start,
      end: tokens[i].end,
    });
    i += 1;
  }

  const STOP_WORDS = new Set([
    "a",
    "an",
    "the",
    "to",
    "of",
    "in",
    "on",
    "at",
    "is",
    "it",
    "for",
    "and",
    "or",
    "with",
    "this",
    "that",
  ]);

  const prioritized = spans.filter((sp) => {
    const low = sp.phrase.toLowerCase();
    return low.includes(" ") || (low.length >= 3 && !STOP_WORDS.has(low));
  });
  const chosen = (prioritized.length ? prioritized : spans).slice(0, maxCandidates);

  return chosen.map((sp, idx) => {
    const before = src.slice(0, sp.start);
    const after = src.slice(sp.end);
    const ablatedText = `${before} ${after}`
      .replace(/\s+/g, " ")
      .replace(/\s+([,.!?;:])/g, "$1")
      .trim();
    return {
      index: idx,
      phrase: sp.phrase,
      start: sp.start,
      end: sp.end,
      ablatedText: ablatedText || ".",
    };
  });
}

/**
 * Compute per-phrase ablation impact: positive indexContribution means the phrase
 * MAKES the message MORE polite (removing it drops the Politeness Index).
 * Negative indexContribution means the phrase MAKES the message MORE impolite.
 */
export function computeAblationImpacts(baseline, candidates, ablatedResults) {
  const rows = [];
  for (let i = 0; i < candidates.length; i++) {
    const cand = candidates[i];
    const abl = ablatedResults[i];
    if (!abl) continue;
    const indexContribution =
      Math.round((baseline.politenessIndex - abl.politenessIndex) * 10) / 10;
    const politeDelta =
      Math.round(((baseline.byLabel.polite ?? 0) - (abl.byLabel.polite ?? 0)) * 1000) / 10;
    const impoliteDelta =
      Math.round(((baseline.byLabel.impolite ?? 0) - (abl.byLabel.impolite ?? 0)) * 1000) / 10;
    rows.push({
      phrase: cand.phrase,
      ablatedText: cand.ablatedText,
      ablatedTopLabel: abl.topLabel,
      ablatedIndex: abl.politenessIndex,
      indexContribution,
      politeDeltaPct: politeDelta,
      impoliteDeltaPct: impoliteDelta,
      direction:
        indexContribution >= 2
          ? "pushes-polite"
          : indexContribution <= -2
            ? "pushes-impolite"
            : "minimal",
    });
  }
  return rows.sort((a, b) => Math.abs(b.indexContribution) - Math.abs(a.indexContribution));
}

// ── Practical: RFC 4180 CSV Parser, Ragged-Row Normalization & Formula-Safe Export ──

export function parseCsvRows(text) {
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
    } else if (ch === '"') {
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

  return rows.filter((r) => r.some((cell) => String(cell).trim().length > 0));
}

/**
 * Pad or truncate any ragged CSV row to exact columnCount so row indices stay 1:1 aligned.
 */
export function normalizeCsvRow(row, columnCount) {
  const out = new Array(columnCount);
  const src = Array.isArray(row) ? row : [];
  for (let c = 0; c < columnCount; c++) {
    out[c] = c < src.length ? String(src[c] ?? "") : "";
  }
  return out;
}

/**
 * Parse either CSV (`author,channel,message` or generic CSV) OR chat logs (`Author: message`)
 * into normalized audit records `{ id, author, channel, message }`.
 */
export function parseAuditRecords(rawText, mode = "auto") {
  const src = String(rawText ?? "").trim();
  if (!src) return [];

  const looksCsv =
    mode === "csv" ||
    (mode === "auto" &&
      src.includes(",") &&
      /^(?:author|user|sender|speaker|name|id|channel|topic|message|text|comment)\s*,/i.test(
        src.split(/\r?\n/)[0] || "",
      ));

  if (looksCsv) {
    const rows = parseCsvRows(src);
    if (rows.length < 2) {
      return rows.map((r, idx) => ({
        id: idx + 1,
        author: "Unknown",
        channel: "row",
        message: r.join(" ").trim(),
      }));
    }
    const header = rows[0].map((h) => String(h ?? "").trim().toLowerCase());
    const colCount = Math.max(1, header.length);
    const authorIdx = header.findIndex((h) =>
      ["author", "user", "sender", "speaker", "name"].includes(h),
    );
    const channelIdx = header.findIndex((h) =>
      ["channel", "topic", "thread", "queue", "team", "source"].includes(h),
    );
    let msgIdx = header.findIndex((h) =>
      ["message", "text", "comment", "body", "note", "content"].includes(h),
    );
    if (msgIdx < 0) msgIdx = colCount - 1;

    const records = [];
    for (let r = 1; r < rows.length; r++) {
      const norm = normalizeCsvRow(rows[r], colCount);
      const message = norm[msgIdx].trim();
      if (!message) continue;
      records.push({
        id: records.length + 1,
        author: authorIdx >= 0 && norm[authorIdx].trim() ? norm[authorIdx].trim() : `Author ${r}`,
        channel: channelIdx >= 0 && norm[channelIdx].trim() ? norm[channelIdx].trim() : "general",
        message,
      });
    }
    return records;
  }

  // Chat / line log parser (`Author: message` or plain line)
  const lines = src
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  return lines.map((line, idx) => {
    const colon = line.match(/^([^:]{1,40}):\s+(.+)$/);
    if (colon) {
      return {
        id: idx + 1,
        author: colon[1].trim(),
        channel: "thread",
        message: colon[2].trim(),
      };
    }
    return {
      id: idx + 1,
      author: `Message ${idx + 1}`,
      channel: "thread",
      message: line,
    };
  });
}

/**
 * Aggregate per-author tone metrics from scored audit rows.
 */
export function summarizeByAuthor(scoredRows, escalationThreshold = DEFAULT_ESCALATION_THRESHOLD) {
  const map = new Map();
  for (const row of scoredRows) {
    const author = row.author || "Unknown";
    let agg = map.get(author);
    if (!agg) {
      agg = {
        author,
        messages: 0,
        escalated: 0,
        indexSum: 0,
        maxImpolite: 0,
        tierCounts: { polite: 0, "somewhat polite": 0, neutral: 0, impolite: 0 },
      };
      map.set(author, agg);
    }
    agg.messages += 1;
    agg.indexSum += row.politenessIndex;
    const imp = row.byLabel?.impolite ?? 0;
    if (imp > agg.maxImpolite) agg.maxImpolite = imp;
    if (imp >= escalationThreshold) agg.escalated += 1;
    if (row.topLabel in agg.tierCounts) {
      agg.tierCounts[row.topLabel] += 1;
    }
  }

  return [...map.values()]
    .map((agg) => {
      const avgIndex = Math.round((agg.indexSum / Math.max(1, agg.messages)) * 10) / 10;
      const dominantTone = LABEL_ORDER.slice().sort(
        (a, b) => agg.tierCounts[b] - agg.tierCounts[a],
      )[0];
      return {
        author: agg.author,
        messages: agg.messages,
        escalated: agg.escalated,
        avgIndex,
        maxImpolite: agg.maxImpolite,
        dominantTone,
        tierCounts: agg.tierCounts,
      };
    })
    .sort((a, b) => b.escalated - a.escalated || a.avgIndex - b.avgIndex);
}

/**
 * Formula-safe RFC 4180 CSV cell formatter: neutralizes leading = + - @ \t \r (even after spaces)
 * to prevent spreadsheet formula injection (CSV/DDE injection).
 */
export function csvCell(value) {
  let s = String(value ?? "");
  if (/^\s*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(rows, columns) {
  const headerLine = columns.map(csvCell).join(",");
  const bodyLines = rows.map((row) => columns.map((col) => csvCell(row?.[col] ?? "")).join(","));
  return `${[headerLine, ...bodyLines].join("\r\n")}\r\n`;
}

export function formatExportJson(payload) {
  return `${JSON.stringify(payload, null, 2)}\n`;
}

// ── Wild: Word-Level Before/After Diff (LCS) ─────────────────────────────────

/**
 * Deterministic word-level LCS diff between original harsh draft and live edited text.
 * Returns ops: Array<{ type: "equal" | "del" | "ins", text: string }>.
 */
export function computeWordDiff(beforeText, afterText) {
  const tokenize = (s) => String(s ?? "").match(/\S+|\s+/g) || [];
  const a = tokenize(beforeText);
  const b = tokenize(afterText);

  // Guard pathological lengths
  if (a.length * b.length > 90_000) {
    return [
      ...(beforeText ? [{ type: "del", text: String(beforeText) }] : []),
      ...(afterText ? [{ type: "ins", text: String(afterText) }] : []),
    ];
  }

  const m = a.length;
  const n = b.length;
  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));

  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (a[i] === b[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
      else dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
    }
  }

  const rawOps = [];
  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (a[i] === b[j]) {
      rawOps.push({ type: "equal", text: a[i] });
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      rawOps.push({ type: "del", text: a[i] });
      i += 1;
    } else {
      rawOps.push({ type: "ins", text: b[j] });
      j += 1;
    }
  }
  while (i < m) rawOps.push({ type: "del", text: a[i++] });
  while (j < n) rawOps.push({ type: "ins", text: b[j++] });

  // Merge adjacent ops of the same type
  const merged = [];
  for (const op of rawOps) {
    const prev = merged[merged.length - 1];
    if (prev && prev.type === op.type) prev.text += op.text;
    else merged.push({ ...op });
  }
  return merged;
}

// ── Multi-Model: Dynamic res.classNames NLI Mapping & 2x2 Tone x Urgency Matrix ──

/**
 * Map raw NLI 3-way probabilities using the model's live `res.classNames` order
 * (DeBERTa-v3 emits [contradiction, entailment, neutral] — entailment is index 1, NOT 2!).
 */
export function mapNliClassProbabilities(nliRows, classNames) {
  const names = (Array.isArray(classNames) && classNames.length
    ? classNames
    : ["contradiction", "neutral", "entailment"]
  ).map((n) => String(n ?? "").trim().toLowerCase());

  const idxOf = (target, fallback) => {
    const found = names.findIndex((n) => n === target || n.startsWith(target.slice(0, 4)));
    return found >= 0 ? found : fallback;
  };

  const indices = {
    contradiction: idxOf("contradiction", 0),
    neutral: idxOf("neutral", 1),
    entailment: idxOf("entailment", 2),
  };

  const rows = (Array.isArray(nliRows) ? nliRows : []).map((row) => {
    const probs = Array.isArray(row?.probs) ? row.probs : [];
    const logits = Array.isArray(row?.logits) ? row.logits : [];
    return {
      label: String(row?.label ?? ""),
      entailment: Number(probs[indices.entailment] ?? 0),
      neutral: Number(probs[indices.neutral] ?? 0),
      contradiction: Number(probs[indices.contradiction] ?? 0),
      entailmentLogit: Number(logits[indices.entailment] ?? 0),
      neutralLogit: Number(logits[indices.neutral] ?? 0),
      contradictionLogit: Number(logits[indices.contradiction] ?? 0),
    };
  });

  return { classNames: names, indices, rows };
}

/**
 * Combine Stage 1 (Intel/polite-guard 4-class tone) + Stage 2 (DeBERTa-v3 Zero-Shot Urgency NLI)
 * into a 2x2 Tone x Urgency Support Escalation Guardrail decision.
 */
export function classifyToneUrgencyMatrix(stage1Result, stage2Scored, { urgencyThreshold = 0.5 } = {}) {
  const impoliteProb = stage1Result?.byLabel?.impolite ?? 0;
  const politeIndex = stage1Result?.politenessIndex ?? 50;
  const isAbrasive = stage1Result?.topLabel === "impolite" || impoliteProb >= 0.45;

  const scoredList = Array.isArray(stage2Scored) ? stage2Scored : [];
  let maxUrgentScore = 0;
  let topUrgentLabel = "";
  for (const item of scoredList) {
    const lbl = String(item?.label ?? "").toLowerCase();
    const isUrgentCandidate =
      URGENT_LABEL_SET.has(lbl) || /\b(urgent|outage|incident|security|down|critical|billing|p0|p1)\b/i.test(lbl);
    if (isUrgentCandidate && Number(item.score) > maxUrgentScore) {
      maxUrgentScore = Number(item.score);
      topUrgentLabel = item.label;
    }
  }

  const topStage2 = scoredList[0] || { label: "routine support question", score: 0 };
  const isUrgent = maxUrgentScore >= urgencyThreshold;

  if (!isAbrasive && isUrgent) {
    return {
      quadrant: "polite-urgent",
      title: "Polite Urgent Escalation",
      toneAxis: "Constructive / Polite",
      urgencyAxis: "High Urgency",
      severity: "warn",
      routingAction: "Page on-call immediately — genuine incident reported courteously. Do not let polite tone hide P1 urgency.",
      politenessIndex: politeIndex,
      urgencyScore: maxUrgentScore,
      topUrgentLabel: topUrgentLabel || topStage2.label,
    };
  }
  if (isAbrasive && isUrgent) {
    return {
      quadrant: "impolite-urgent",
      title: "Hostile Urgent Escalation",
      toneAxis: "Abrasive / Impolite",
      urgencyAxis: "High Urgency",
      severity: "bad",
      routingAction: "Page on-call + assign senior support lead for de-escalation — real outage paired with high emotional friction.",
      politenessIndex: politeIndex,
      urgencyScore: maxUrgentScore,
      topUrgentLabel: topUrgentLabel || topStage2.label,
    };
  }
  if (isAbrasive && !isUrgent) {
    return {
      quadrant: "impolite-low",
      title: "Abrasive Low-Priority Rant",
      toneAxis: "Abrasive / Impolite",
      urgencyAxis: "Low Urgency",
      severity: "accent",
      routingAction: "Route to cool-down / standard feedback queue — abrasive tone without a live outage must NOT wake on-call.",
      politenessIndex: politeIndex,
      urgencyScore: maxUrgentScore,
      topUrgentLabel: topStage2.label,
    };
  }
  return {
    quadrant: "polite-low",
    title: "Polite Routine Request",
    toneAxis: "Constructive / Polite",
    urgencyAxis: "Low Urgency",
    severity: "good",
    routingAction: "Standard SLA queue — constructive non-urgent inquiry handled in normal business hours.",
    politenessIndex: politeIndex,
    urgencyScore: maxUrgentScore,
    topUrgentLabel: topStage2.label,
  };
}

/**
 * Determine whether a zero-shot NLI hypothesis label represents an urgent escalation trigger.
 */
export function isUrgentCandidateLabel(label) {
  const lbl = String(label ?? "").trim().toLowerCase();
  return (
    URGENT_LABEL_SET.has(lbl) ||
    /\b(urgent|outage|incident|security|down|critical|billing|p0|p1)\b/i.test(lbl)
  );
}

/**
 * Return the highest-scoring urgent-candidate hypothesis from Stage 2 NLI output (or null).
 */
export function findPeakUrgentCandidate(scoredList) {
  const list = Array.isArray(scoredList) ? scoredList : [];
  let best = null;
  for (const item of list) {
    if (!item || !isUrgentCandidateLabel(item.label)) continue;
    const score = Number(item.score ?? 0);
    if (!best || score > best.score) {
      best = { label: String(item.label), score };
    }
  }
  return best;
}
