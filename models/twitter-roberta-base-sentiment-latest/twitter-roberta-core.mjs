// Pure deterministic domain logic, CardiffNLP @user/http preprocessing, 3-class sentiment
// normalization, barycentric simplex geometry, CSV/JSON/TXT feed parsing, formula-safe export,
// sarcasm/emoji/negation/slang suites, and 3x5 Sentiment x Topic triage matrix.
// Zero DOM dependencies — shared by browser routes, worker.js, and Node tests.

export const UPSTREAM_MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest";
export const LOADED_MODEL_ID = "Xenova/twitter-roberta-base-sentiment-latest";
export const MODEL_LICENSE = "CC-BY-4.0";
export const PIPELINE_TASK = "text-classification";
export const WASM_DTYPE = "q8";
export const WASM_SIZE_BYTES = 125_905_426; // onnx/model_quantized.onnx (?blobs=true)
export const WASM_SIZE_MB = 125.91;
export const MAX_SEQ_LEN = 512; // max_position_embeddings: 514 incl. <s> and </s>

export const STAGE2_MODEL_ID = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_LICENSE = "MIT";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_BYTES = 87_246_587; // onnx/model_quantized.onnx (?blobs=true)
export const STAGE2_SIZE_MB = 87.3;
export const COMBINED_SIZE_MB = 213.21;

// Exact id2label mapping verified from Xenova/twitter-roberta-base-sentiment-latest/config.json.
export const ID2LABEL = Object.freeze({
  0: "negative",
  1: "neutral",
  2: "positive",
});

export const LABEL_ORDER = Object.freeze(["negative", "neutral", "positive"]);

export const LABEL_META = Object.freeze({
  negative: {
    id: 0,
    label: "negative",
    title: "Negative",
    short: "Neg",
    tone: "bad",
    description: "Frustration, complaints, sarcasm, negative emojis, or critical reactions.",
  },
  neutral: {
    id: 1,
    label: "neutral",
    title: "Neutral",
    short: "Neu",
    tone: "warn",
    description:
      "Factual updates, questions, announcements, or balanced statements without strong polarity.",
  },
  positive: {
    id: 2,
    label: "positive",
    title: "Positive",
    short: "Pos",
    tone: "good",
    description: "Enthusiasm, praise, celebratory emojis, gratitude, or strong endorsement.",
  },
});

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    step: "1",
    title: "CardiffNLP Preprocess",
    detail: "Optional @handle -> @user and https://... -> http token normalization.",
  },
  {
    step: "2",
    title: "Byte-Level BPE Tokenizer",
    detail: "RoBERTa 50,265-token BPE vocab preserving emojis, slang, casing, and hashtags.",
  },
  {
    step: "3",
    title: "RoBERTa-Base Encoder (q8)",
    detail: "12 layers, 768 hidden dim, trained on ~124M tweets (2018-2021) (125.91 MB WASM).",
  },
  {
    step: "4",
    title: "3-Class TweetEval Head",
    detail:
      "top_k: 3 returns full negative / neutral / positive distribution + polarity & entropy.",
  },
]);

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "launch-hype",
    label: "Product Launch Hype",
    expected: "positive",
    text:
      "@devteam just shipped v3.0 and the offline browser speed is unreal!! 🔥🚀 Check https://webai.show/launch #WebAI",
  },
  {
    id: "support-outage",
    label: "Customer Support Outage",
    expected: "negative",
    text:
      "@acme_support 3 hours of HTTP 503 errors on checkout and zero status updates. Customers are furious 😡 https://status.acme.example/inc/42",
  },
  {
    id: "neutral-status",
    label: "Neutral Status Update",
    expected: "neutral",
    text:
      "@ops_bot Scheduled maintenance for eu-west cluster starts at 02:00 UTC. Release notes at https://docs.acme.example/v3",
  },
  {
    id: "sarcastic-praise",
    label: "Sarcastic Praise",
    expected: "negative",
    text:
      "Oh great, another 4-hour outage right before our demo, love this for us 🙄 thanks @cloudhost",
  },
  {
    id: "emoji-reaction",
    label: "Emoji-Heavy Reaction",
    expected: "positive",
    text: "Wait this actually runs 100% locally in my browser?! 🤯🔥❤️😭",
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "basics-mixed-social",
    label: "Launch Mention w/ @handle + URL + Emoji",
    text:
      "@webai_team tested the local sentiment model today — zero server calls and fast startup! 🔥 #WebAI https://webai.show/models",
  },
  {
    id: "basics-ambiguous",
    label: "Borderline Update (Emoji Sensitive)",
    text:
      "@release_bot Version 2.4 just rolled out to production servers https://status.example.org/24 #deploy",
  },
  {
    id: "basics-support-rant",
    label: "Support Ticket w/ Hashtags & URL",
    text:
      "@support_desk Been waiting 45 minutes for password reset emails to arrive 😡 #broken #fail https://help.example.org/ticket/91",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze([
  {
    id: "launch-feed-csv",
    label: "Product Launch Social Feed (CSV)",
    format: "csv",
    content: [
      "author,channel,handle,post_text",
      'Maya,@webai_launch,@maya_dev,"Just tried @webai_team v3 offline in Chrome — blazing fast inference with zero cloud bills! 🔥🚀 https://webai.show"',
      'Liam,@support,@liam_ops,"@webai_team checkout webhook threw 502 errors for 20 mins after deploy. Urgent outage on eu-west 😡 https://status.example.com/11"',
      'Priya,@product,@priya_pm,"@webai_team Can we export batch mentions to CSV and share team workspace pricing tiers? https://webai.show/pricing"',
      'Noah,@community,@noah_js,"Release notes for v3.0.2 list 12 WebGPU fixes and updated tokenizer configs. https://github.com/example/releases"',
      'Sora,@launch,@sora_ux,"Oh wonderful, another broken Safari upload button, love debugging this at midnight 🙄 #bug"',
      'Elena,@praise,@elena_ml,"Huge shoutout to @webai_team — 125 MB quantized WASM sentiment running locally feels magical ❤️"',
      'Dev,@security,@dev_sec,"=HYPERLINK(""https://evil.example"",""Free Credits"") Please verify formula-safe CSV exports for @webai_team!"',
      'Koji,@feature,@koji_ai,"Would love dark-mode ternary plots and Slack webhook alerts in the next release 🙏 #FeatureRequest"',
    ].join("\n"),
  },
  {
    id: "brand-mentions-txt",
    label: "Brand Mention Stream (TXT Lines)",
    format: "txt",
    content: [
      "@brand_hq Your mobile app keeps crashing whenever I open notifications 😡",
      "@brand_hq Love the new offline mode — saved me on a 9-hour flight! ✈️❤️",
      "@brand_hq Is there an annual billing discount for student teams? https://brand.example/pricing",
      "Scheduled API v2 deprecation happens on October 15 at 00:00 UTC.",
      "Yeah sure, waiting 40 minutes on hold is definitely my favorite way to spend Friday 🙄",
    ].join("\n"),
  },
  {
    id: "json-mentions",
    label: "Structured Mention Export (JSON)",
    format: "json",
    content: JSON.stringify(
      [
        {
          author: "Tessa",
          channel: "x",
          text: "@product_team The new keyboard shortcuts feel super snappy! 🔥",
        },
        {
          author: "Marcus",
          channel: "discord",
          text: "@product_team Audio export is failing with OutOfMemoryError on 45MB files 😭",
        },
        {
          author: "Amina",
          channel: "mastodon",
          text: "Docs updated for v3.1 API schema at https://docs.example.org/api",
        },
      ],
      null,
      2,
    ),
  },
]);

export const WILD_SARCASM_PRESETS = Object.freeze([
  {
    id: "sarcasm-outage",
    label: "Sarcastic Outage Praise",
    category: "Sarcasm",
    text: "Oh great, another 4-hour outage, love this for us 🙄",
    baselineHint: "Positive surface words ('great', 'love') inverted by irony + 🙄",
  },
  {
    id: "sarcasm-monday",
    label: "Deadpan Irony",
    category: "Sarcasm",
    text:
      "Nothing says 'enterprise reliability' quite like losing all user sessions on a Monday morning 👏🔥",
    baselineHint: "Quoted praise juxtaposed with failure",
  },
  {
    id: "slang-praise",
    label: "Internet Slang Praise",
    category: "Slang",
    text: "ngl this local model lowkey slaps fr 🔥 no cap",
    baselineHint: "Colloquial social slang strongly positive despite zero formal praise words",
  },
  {
    id: "slang-cry",
    label: "Positive Cry-Laughing",
    category: "Emoji Paradox",
    text: "why is this so good 😭😭😭 I'm obsessed",
    baselineHint: "😭 flips to joyful emphasis in social media vernacular",
  },
]);

export const WILD_EMOJI_BASE_TEXT = "The new update just landed on my phone";

export const WILD_EMOJI_FLIP_VARIANTS = Object.freeze([
  { id: "emoji-none", label: "Baseline (No Emoji)", emoji: "", suffix: "" },
  { id: "emoji-fire", label: "+ 🔥 Fire", emoji: "🔥", suffix: " 🔥" },
  { id: "emoji-heart", label: "+ ❤️ Heart", emoji: "❤️", suffix: " ❤️" },
  { id: "emoji-cry", label: "+ 😭 Sob", emoji: "😭", suffix: " 😭" },
  { id: "emoji-eyeroll", label: "+ 🙄 Eye-roll", emoji: "🙄", suffix: " 🙄" },
  { id: "emoji-angry", label: "+ 😡 Angry", emoji: "😡", suffix: " 😡" },
  { id: "emoji-shrug", label: "+ 🤷 Shrug", emoji: "🤷", suffix: " 🤷" },
]);

export const WILD_NEGATION_PAIRS = Object.freeze([
  {
    id: "neg-bad",
    label: "Not bad at all",
    plain: "The offline performance is bad.",
    transformed: "The offline performance is not bad at all.",
    mechanism: "Litotes / double-negative softening",
  },
  {
    id: "neg-happy",
    label: "Not happy with delay",
    plain: "I am happy with how fast support replied.",
    transformed: "I am not happy with how slow support replied.",
    mechanism: "Explicit negation reversal",
  },
  {
    id: "caps-hype",
    label: "ALL-CAPS Emphasis",
    plain: "this release is awesome",
    transformed: "THIS RELEASE IS AWESOME!!!",
    mechanism: "ALL-CAPS + triple punctuation amplification",
  },
  {
    id: "hashtag-only",
    label: "Hashtag-Only Reaction",
    plain: "Checking out the new release.",
    transformed: "#broken #outage #unusable #refund",
    mechanism: "Zero prose — pure hashtag sentiment signal",
  },
]);

export const TOPIC_CANDIDATE_LABELS = Object.freeze([
  "Bug Report",
  "Feature Request",
  "Pricing",
  "Praise",
  "Outage",
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "mm-outage",
    label: "Negative · Outage",
    text:
      "@acme_cloud Total service outage in US-East! Our production API is completely down with HTTP 503 errors 😡 https://status.acme.example",
  },
  {
    id: "mm-bug",
    label: "Negative · Bug Report",
    text:
      "Uploading a CSV with quoted commas breaks the column preview and throws TypeError in Safari 18 🐛",
  },
  {
    id: "mm-feature",
    label: "Neutral/Pos · Feature Request",
    text:
      "@team Would be super helpful if we could add custom Slack webhook notifications and dark-mode PNG exports in v3.2 🙏",
  },
  {
    id: "mm-pricing",
    label: "Neutral · Pricing Inquiry",
    text:
      "Does the Pro tier include unlimited team seats or is pricing billed per active reviewer? https://acme.example/pricing",
  },
  {
    id: "mm-praise",
    label: "Positive · Praise",
    text:
      "@devteam Running the entire sentiment pipeline offline in WASM with zero latency spikes is incredible!! 🔥❤️",
  },
]);

// ── CardiffNLP Official Preprocessing ────────────────────────────────────────

/**
 * CardiffNLP official Twitter-RoBERTa preprocess recipe:
 * replaces @mentions (`token.startsWith("@") && token.length > 1`) with `@user`
 * and `http://` / `https://` URLs (`token.startsWith("http")`) with `http`.
 * Preserves whitespace structure while counting every replacement.
 */
export function preprocessTwitterText(text) {
  const rawText = String(text ?? "");
  if (!rawText) {
    return {
      rawText: "",
      normalizedText: "",
      mentionCount: 0,
      urlCount: 0,
      changed: false,
    };
  }

  const parts = rawText.split(/(\s+)/);
  let mentionCount = 0;
  let urlCount = 0;

  const out = parts.map((part) => {
    if (!part || /^\s+$/.test(part)) return part;
    if (part.startsWith("@") && part.length > 1) {
      mentionCount += 1;
      return "@user";
    }
    if (/^https?:\/\//i.test(part) || /^http$/i.test(part)) {
      urlCount += 1;
      return "http";
    }
    return part;
  });

  const normalizedText = out.join("");
  return {
    rawText,
    normalizedText,
    mentionCount,
    urlCount,
    changed: normalizedText !== rawText,
  };
}

// ── 3-Class Score Normalization, Polarity & Shannon Entropy ──────────────────

function canonicalLabel(raw) {
  const s = String(raw ?? "").trim().toLowerCase();
  if (s === "negative" || s === "label_0" || s === "0") return "negative";
  if (s === "neutral" || s === "label_1" || s === "1") return "neutral";
  if (s === "positive" || s === "label_2" || s === "2") return "positive";
  return s;
}

/**
 * Normalize raw pipeline("text-classification", ..., { top_k: 3 }) output into
 * exact 3-class probabilities, net polarity (P(pos) - P(neg)), Shannon entropy (bits),
 * dominant class, and REAL finite/NaN diagnostics.
 */
export function normalizeSentimentScores(rawScores) {
  const list = Array.isArray(rawScores) ? rawScores : [];
  const scoreMap = new Map();
  let nanCount = 0;

  for (const item of list) {
    if (!item || typeof item !== "object") continue;
    const label = canonicalLabel(item.label);
    const numeric = Number(item.score);
    if (!Number.isFinite(numeric)) {
      nanCount += 1;
      if (label) scoreMap.set(label, 0);
    } else if (label) {
      scoreMap.set(label, Math.max(0, Math.min(1, numeric)));
    }
  }

  const ordered = LABEL_ORDER.map((label) => {
    const score = scoreMap.has(label) ? scoreMap.get(label) : 0;
    const meta = LABEL_META[label];
    return {
      label,
      title: meta.title,
      short: meta.short,
      tone: meta.tone,
      score,
    };
  });

  const ranked = ordered.slice().sort((a, b) => b.score - a.score);
  const top = ranked[0] || {
    label: "neutral",
    title: "Neutral",
    short: "Neu",
    tone: "warn",
    score: 0,
  };

  const byLabel = {
    negative: scoreMap.get("negative") ?? 0,
    neutral: scoreMap.get("neutral") ?? 0,
    positive: scoreMap.get("positive") ?? 0,
  };

  // Net polarity in [-1, +1]
  const netPolarity = byLabel.positive - byLabel.negative;

  // Shannon entropy in bits (0 = completely certain, log2(3) ≈ 1.585 = uniform 3-way uncertainty)
  const totalProb = byLabel.negative + byLabel.neutral + byLabel.positive;
  let entropyBits = 0;
  if (totalProb > 0) {
    for (const pRaw of [byLabel.negative, byLabel.neutral, byLabel.positive]) {
      const p = pRaw / totalProb;
      if (p > 1e-12) {
        entropyBits -= p * Math.log2(p);
      }
    }
  }
  const maxEntropyBits = Math.log2(3);
  const entropyNorm = maxEntropyBits > 0 ? entropyBits / maxEntropyBits : 0;

  return {
    ordered,
    ranked,
    byLabel,
    topLabel: top.label,
    topTitle: top.title,
    topTone: top.tone,
    topScore: top.score,
    netPolarity,
    netPolarityPct: Math.round(netPolarity * 1000) / 10,
    entropyBits,
    entropyNorm,
    nanCount,
  };
}

// ── Basics: Emoji/Hashtag/Normalize Ablation & Barycentric Coordinates ───────

const EMOJI_STRIP_RE = /\p{Extended_Pictographic}(?:\uFE0F|\u200D\p{Extended_Pictographic})*/gu;
const HASHTAG_RE = /(^|\s)#([A-Za-z0-9_]+)/g;

/**
 * Strip emojis, hashtags, or apply CardiffNLP normalization to build clean ablation variants
 * on the Basics simplex lab.
 */
export function buildAblationVariants(rawText) {
  const raw = String(rawText ?? "").trim();
  if (!raw) return [];
  const norm = preprocessTwitterText(raw).normalizedText;
  const noEmoji = norm.replace(EMOJI_STRIP_RE, "").replace(/\s{2,}/g, " ").trim() || ".";
  const noHashtag = norm.replace(HASHTAG_RE, "$1").replace(/\s{2,}/g, " ").trim() || ".";
  const bareProse = norm
    .replace(EMOJI_STRIP_RE, "")
    .replace(HASHTAG_RE, "$1")
    .replace(/\s{2,}/g, " ")
    .trim() || ".";

  return [
    {
      id: "raw",
      label: "Raw Input",
      detail: "Exact unmodified text",
      text: raw,
    },
    {
      id: "normalized",
      label: "CardiffNLP Normalized",
      detail: "@handle -> @user · URL -> http",
      text: norm,
    },
    {
      id: "no-emoji",
      label: "Strip Emojis",
      detail: "Normalized text minus pictographic emojis",
      text: noEmoji,
    },
    {
      id: "no-hashtag",
      label: "Strip Hashtags",
      detail: "Normalized text minus #tags",
      text: noHashtag,
    },
    {
      id: "bare-prose",
      label: "Bare Prose Only",
      detail: "Normalized minus both emojis & hashtags",
      text: bareProse,
    },
  ];
}

/**
 * Map a 3-class simplex distribution (negative, neutral, positive) onto 2D triangle coordinates.
 * Vertices: Top = Neutral, Bottom-Left = Negative, Bottom-Right = Positive.
 */
export function simplexToBarycentric(byLabel, width = 320, height = 280, padding = 34) {
  const neg = Math.max(0, Number(byLabel?.negative ?? 0));
  const neu = Math.max(0, Number(byLabel?.neutral ?? 0));
  const pos = Math.max(0, Number(byLabel?.positive ?? 0));
  const sum = neg + neu + pos || 1;
  const wNeg = neg / sum;
  const wNeu = neu / sum;
  const wPos = pos / sum;

  const usableW = Math.max(80, width - padding * 2);
  const usableH = Math.max(80, height - padding * 2);
  const triH = Math.min(usableH, usableW * (Math.sqrt(3) / 2));
  const halfBase = triH / Math.sqrt(3);
  const cx = width / 2;
  const topY = (height - triH) / 2;
  const botY = topY + triH;

  const vNeutral = { x: cx, y: topY, label: "Neutral" };
  const vNegative = { x: cx - halfBase, y: botY, label: "Negative" };
  const vPositive = { x: cx + halfBase, y: botY, label: "Positive" };

  return {
    x: wNeu * vNeutral.x + wNeg * vNegative.x + wPos * vPositive.x,
    y: wNeu * vNeutral.y + wNeg * vNegative.y + wPos * vPositive.y,
    weights: { negative: wNeg, neutral: wNeu, positive: wPos },
    vertices: { neutral: vNeutral, negative: vNegative, positive: vPositive },
  };
}

// ── Practical: RFC 4180 CSV, Auto-Column Detection, JSON/TXT & Formula-Safe Export ──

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

export function normalizeCsvRow(row, columnCount) {
  const out = new Array(columnCount);
  const src = Array.isArray(row) ? row : [];
  for (let c = 0; c < columnCount; c++) {
    out[c] = c < src.length ? String(src[c] ?? "") : "";
  }
  return out;
}

const PREFERRED_TEXT_HEADERS = [
  "post_text",
  "tweet",
  "post",
  "message",
  "text",
  "comment",
  "body",
  "content",
  "mention",
  "review",
  "feedback",
];

/**
 * Automatically pick the most likely text column index in a parsed CSV header + rows.
 */
export function detectTextColumn(header, bodyRows) {
  const lower = (Array.isArray(header) ? header : []).map((h) =>
    String(h ?? "").trim().toLowerCase()
  );
  for (const name of PREFERRED_TEXT_HEADERS) {
    const idx = lower.indexOf(name);
    if (idx >= 0) return idx;
  }
  const colCount = Math.max(1, lower.length);
  let bestIdx = colCount - 1;
  let bestAvgLen = -1;
  for (let c = 0; c < colCount; c++) {
    let total = 0;
    let count = 0;
    for (const r of bodyRows.slice(0, 25)) {
      const val = String(r[c] ?? "").trim();
      if (val) {
        total += val.length;
        count += 1;
      }
    }
    const avg = count > 0 ? total / count : 0;
    if (avg > bestAvgLen) {
      bestAvgLen = avg;
      bestIdx = c;
    }
  }
  return bestIdx;
}

/**
 * Parse CSV (with optional explicit selectedColumnIndex), JSON (array of strings/objects),
 * or line-delimited TXT into normalized feed records + available CSV columns metadata.
 */
export function parseFeedInput(rawText, { format = "auto", selectedColumn = null } = {}) {
  const src = String(rawText ?? "").trim();
  if (!src) {
    return { format: "txt", columns: [], selectedColumn: 0, records: [] };
  }

  const wantJson = format === "json" ||
    (format === "auto" && (src.startsWith("[") || src.startsWith("{")));
  if (wantJson) {
    let parsed;
    try {
      parsed = JSON.parse(src);
    } catch (err) {
      throw new Error(`Invalid JSON feed: ${err?.message ?? err}`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.posts)
      ? parsed.posts
      : Array.isArray(parsed?.items)
      ? parsed.items
      : Array.isArray(parsed?.data)
      ? parsed.data
      : null;
    if (!list) {
      throw new Error(
        "JSON feed must be an array of strings/objects or contain a posts/items/data array.",
      );
    }
    const records = [];
    for (let i = 0; i < list.length; i++) {
      const item = list[i];
      if (typeof item === "string") {
        const txt = item.trim();
        if (txt) {
          records.push({
            id: records.length + 1,
            author: `Post ${records.length + 1}`,
            channel: "json",
            text: txt,
          });
        }
      } else if (item && typeof item === "object") {
        const textVal = String(
          item.post_text ??
            item.text ??
            item.tweet ??
            item.post ??
            item.message ??
            item.content ??
            item.body ??
            item.comment ??
            "",
        ).trim();
        if (!textVal) continue;
        records.push({
          id: records.length + 1,
          author: String(item.author ?? item.user ?? item.handle ?? `Post ${records.length + 1}`)
            .trim(),
          channel: String(item.channel ?? item.source ?? item.topic ?? "json").trim(),
          text: textVal,
        });
      }
    }
    if (!records.length) {
      throw new Error("JSON feed contained no non-empty text/post/message entries.");
    }
    return { format: "json", columns: [], selectedColumn: 0, records };
  }

  const firstLine = src.split(/\r?\n/)[0] || "";
  const looksCsv = format === "csv" ||
    (format === "auto" &&
      firstLine.includes(",") &&
      (parseCsvRows(firstLine)[0]?.length ?? 0) >= 2);

  if (looksCsv) {
    const rows = parseCsvRows(src);
    if (!rows.length) {
      return { format: "csv", columns: [], selectedColumn: 0, records: [] };
    }
    if (rows.length === 1) {
      return {
        format: "csv",
        columns: rows[0].map((c, idx) => ({
          index: idx,
          name: String(c || `Column ${idx + 1}`).trim(),
        })),
        selectedColumn: 0,
        records: rows[0]
          .map((cell, idx) => ({
            id: idx + 1,
            author: `Row ${idx + 1}`,
            channel: "csv",
            text: String(cell ?? "").trim(),
          }))
          .filter((r) => r.text),
      };
    }

    const header = rows[0].map((h, i) => String(h ?? "").trim() || `Column ${i + 1}`);
    const colCount = header.length;
    const normRows = rows.slice(1).map((r) => normalizeCsvRow(r, colCount));
    const autoCol = detectTextColumn(header, normRows);
    const colIdx = selectedColumn != null &&
        Number.isInteger(selectedColumn) &&
        selectedColumn >= 0 &&
        selectedColumn < colCount
      ? selectedColumn
      : autoCol;

    const lower = header.map((h) => h.toLowerCase());
    const authorIdx = lower.findIndex((h) =>
      ["author", "user", "handle", "sender", "name"].includes(h)
    );
    const channelIdx = lower.findIndex((h) =>
      ["channel", "topic", "source", "platform"].includes(h)
    );

    const records = [];
    for (let r = 0; r < normRows.length; r++) {
      const row = normRows[r];
      const text = row[colIdx].trim();
      if (!text) continue;
      records.push({
        id: records.length + 1,
        author: authorIdx >= 0 && authorIdx !== colIdx && row[authorIdx].trim()
          ? row[authorIdx].trim()
          : `Row ${r + 1}`,
        channel: channelIdx >= 0 && channelIdx !== colIdx && row[channelIdx].trim()
          ? row[channelIdx].trim()
          : "csv",
        text,
      });
    }

    return {
      format: "csv",
      columns: header.map((name, index) => ({ index, name })),
      selectedColumn: colIdx,
      records,
    };
  }

  // Plain TXT lines
  const lines = src
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  const records = lines.map((line, idx) => ({
    id: idx + 1,
    author: `Post ${idx + 1}`,
    channel: "txt",
    text: line,
  }));
  return { format: "txt", columns: [], selectedColumn: 0, records };
}

/**
 * Aggregate feed-level sentiment distribution and Net Sentiment Score (-100 to +100).
 */
export function summarizeFeed(scoredRows) {
  const list = Array.isArray(scoredRows) ? scoredRows : [];
  const counts = { negative: 0, neutral: 0, positive: 0 };
  let polaritySum = 0;
  let nanTotal = 0;

  for (const row of list) {
    if (row?.topLabel in counts) counts[row.topLabel] += 1;
    polaritySum += Number(row?.netPolarity ?? 0);
    nanTotal += Number(row?.nanCount ?? 0);
  }

  const total = list.length;
  const pct = (n) => (total > 0 ? Math.round((n / total) * 1000) / 10 : 0);
  // Standard Net Sentiment Score: (% Positive - % Negative) in [-100, +100]
  const netSentimentScore = total > 0
    ? Math.round(((counts.positive - counts.negative) / total) * 1000) / 10
    : 0;
  const meanPolarity = total > 0 ? Math.round((polaritySum / total) * 1000) / 1000 : 0;

  return {
    total,
    counts,
    percentages: {
      negative: pct(counts.negative),
      neutral: pct(counts.neutral),
      positive: pct(counts.positive),
    },
    netSentimentScore,
    meanPolarity,
    nanTotal,
  };
}

/**
 * Formula-safe RFC 4180 CSV cell formatter: neutralizes leading = + - @ \t \r (even after
 * leading spaces/tabs/newlines) to prevent spreadsheet formula / DDE injection.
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

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const list = Array.isArray(rows) ? rows : [];
  const headerLine = cols.map(csvCell).join(",");
  const bodyLines = list.map((row) => cols.map((col) => csvCell(row?.[col] ?? "")).join(","));
  return `${[headerLine, ...bodyLines].join("\r\n")}\r\n`;
}

export function formatExportJson(payload) {
  return `${JSON.stringify(payload, null, 2)}\n`;
}

// ── Multi-Model: Dynamic res.classNames NLI Mapping & 3x5 Sentiment x Topic Matrix ──

/**
 * Map raw NLI 3-way probabilities using the model's live `res.classNames` order
 * (DeBERTa-v3 emits [contradiction, entailment, neutral] — entailment is index 1, NOT 2!).
 */
export function mapNliClassProbabilities(nliRows, classNames) {
  const names = (
    Array.isArray(classNames) && classNames.length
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
 * Combine Stage 1 (Twitter-RoBERTa 3-class sentiment) + Stage 2 (DeBERTa-v3 Zero-Shot Topic NLI)
 * into an actionable Sentiment x Topic triage verdict on the 3x5 matrix.
 */
export function classifySentimentTopicMatrix(stage1Result, stage2Scored) {
  const sentiment = stage1Result?.topLabel || "neutral";
  const scoredList = Array.isArray(stage2Scored) ? stage2Scored : [];
  const topTopicItem = scoredList[0] || { label: "Bug Report", score: 0 };
  const topic = String(topTopicItem.label || "Bug Report");
  const topicScore = Number(topTopicItem.score ?? 0);
  const netPolarity = Number(stage1Result?.netPolarity ?? 0);

  const topicLower = topic.toLowerCase();
  let action = "Route to community triage queue for standard review.";
  let severity = "accent";

  if (topicLower.includes("outage")) {
    if (sentiment === "negative") {
      action = "Page on-call SRE immediately + post incident banner update.";
      severity = "bad";
    } else {
      action = "Verify status-page link and route to incident monitoring desk.";
      severity = "warn";
    }
  } else if (topicLower.includes("bug")) {
    if (sentiment === "negative") {
      action = "Create high-priority engineering ticket with reproduction logs.";
      severity = "bad";
    } else {
      action = "Log reproducible bug report in product backlog.";
      severity = "warn";
    }
  } else if (topicLower.includes("pricing")) {
    if (sentiment === "negative") {
      action = "Escalate pricing objection to revenue & customer success.";
      severity = "warn";
    } else {
      action = "Reply with tier comparison link and self-serve calculator.";
      severity = "accent";
    }
  } else if (topicLower.includes("feature")) {
    action = sentiment === "positive"
      ? "Tag high-enthusiasm feature request for roadmap upvote tally."
      : "Capture feature gap in product feedback board.";
    severity = sentiment === "positive" ? "good" : "accent";
  } else if (topicLower.includes("praise")) {
    if (sentiment === "negative") {
      action = "Possible sarcastic praise — flag for human review before amplifying!";
      severity = "warn";
    } else {
      action = "Queue for social amplification & community thank-you reply.";
      severity = "good";
    }
  } else {
    severity = sentiment === "negative" ? "bad" : sentiment === "positive" ? "good" : "accent";
  }

  return {
    sentiment,
    topic,
    topicScore,
    netPolarity,
    severity,
    action,
    cellKey: `${sentiment}::${topic}`,
  };
}
