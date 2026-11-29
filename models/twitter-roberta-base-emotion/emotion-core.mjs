// Pure deterministic domain logic for cardiffnlp/twitter-roberta-base-emotion:
// CardiffNLP @user/http preprocessing, 4-class TweetEval emotion normalization
// (joy, optimism, anger, sadness), softmax margin & Shannon entropy, temperature calibration,
// 2D Affective Circumplex geometry, RFC 4180 CSV/JSON/TXT parsing, OWASP formula-safe export,
// adversarial stress fixtures, and Emotion x Sentiment alignment/divergence matrix.
// Zero DOM dependencies — shared by browser routes, worker.js, and Node tests.

export const UPSTREAM_MODEL_ID = "cardiffnlp/twitter-roberta-base-emotion";
export const LOADED_MODEL_ID = "onnx-community/twitter-roberta-base-emotion-ONNX";
// Upstream cardiffnlp/twitter-roberta-base-emotion and cardiffnlp/tweeteval omit an explicit SPDX license field.
export const MODEL_LICENSE = "Unspecified upstream (TweetEval / arXiv:2010.12421)";
export const PIPELINE_TASK = "text-classification";
export const WASM_DTYPE = "q8";
// Exact ?blobs=true byte sizes from onnx-community/twitter-roberta-base-emotion-ONNX:
// onnx/model_quantized.onnx: 125,425,873 B; tokenizer.json: 3,558,643 B;
// vocab.json: 798,293 B; merges.txt: 456,318 B; config.json: 862 B;
// tokenizer_config.json: 1,274 B; special_tokens_map.json: 958 B.
export const WASM_WEIGHTS_BYTES = 125_425_873;
export const WASM_WEIGHTS_MB = 125.43;
export const WASM_TOKENIZER_BYTES = 3_558_643;
export const WASM_CONFIG_BYTES = 862 + 1_274 + 958;
export const WASM_TRANSFER_BYTES = WASM_WEIGHTS_BYTES + WASM_TOKENIZER_BYTES + WASM_CONFIG_BYTES;
export const WASM_SIZE_MB = 128.99;
export const MAX_SEQ_LEN = 512; // max_position_embeddings: 514 incl. <s> and </s>

export const STAGE2_UPSTREAM_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest";
export const STAGE2_LOADED_ID = "Xenova/twitter-roberta-base-sentiment-latest";
export const STAGE2_LICENSE = "CC-BY-4.0";
export const STAGE2_DTYPE = "q8";
export const STAGE2_WEIGHTS_BYTES = 125_905_426;
export const STAGE2_SIZE_MB = 125.91;
export const COMBINED_SIZE_MB = 254.90;

// Exact canonical TweetEval mapping.txt order used by cardiffnlp/twitter-roberta-base-emotion's
// model card README Python script (https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/emotion/mapping.txt).
export const TWEETEVAL_ID2LABEL = Object.freeze({
  0: "anger",
  1: "joy",
  2: "optimism",
  3: "sadness",
});

export const ID2LABEL = TWEETEVAL_ID2LABEL;

// Upstream cardiffnlp/twitter-roberta-base-emotion commit dff452c4 (2022-03-23) erroneously wrote
// this scrambled permutation into config.json (HF Discussion #1), and onnx-community/twitter-roberta-base-emotion-ONNX
// inherited it. The classifier weights still use TWEETEVAL_ID2LABEL (0:anger, 1:joy, 2:optimism, 3:sadness).
export const SCRAMBLED_CONFIG_ID2LABEL = Object.freeze({
  0: "joy",
  1: "optimism",
  2: "anger",
  3: "sadness",
});

export const LABEL_ORDER = Object.freeze(["joy", "optimism", "anger", "sadness"]);

export const LABEL_META = Object.freeze({
  joy: {
    id: 1,
    label: "joy",
    title: "Joy",
    short: "Joy",
    tone: "good",
    valence: 1,
    activation: 1,
    description: "Celebration, delight, relief, humor, or enthusiastic appreciation.",
  },
  optimism: {
    id: 2,
    label: "optimism",
    title: "Optimism",
    short: "Opt",
    tone: "accent",
    valence: 1,
    activation: -1,
    description:
      "Hope, encouragement, resilience, constructive plans, or forward-looking confidence.",
  },
  anger: {
    id: 0,
    label: "anger",
    title: "Anger",
    short: "Ang",
    tone: "bad",
    valence: -1,
    activation: 1,
    description: "Frustration, outrage, sarcasm-laced complaints, blame, or hostility.",
  },
  sadness: {
    id: 3,
    label: "sadness",
    title: "Sadness",
    short: "Sad",
    tone: "warn",
    valence: -1,
    activation: -1,
    description: "Disappointment, grief, exhaustion, empathy for loss, or discouraged resignation.",
  },
});

export const SENTIMENT_ORDER = Object.freeze(["negative", "neutral", "positive"]);

export const SENTIMENT_META = Object.freeze({
  negative: { label: "negative", title: "Negative", tone: "bad" },
  neutral: { label: "neutral", title: "Neutral", tone: "warn" },
  positive: { label: "positive", title: "Positive", tone: "good" },
});

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    step: "1",
    title: "CardiffNLP Preprocess",
    detail:
      "Optional @handle -> @user and https://... -> http token placeholders matching ~58M tweet pretraining.",
  },
  {
    step: "2",
    title: "RoBERTa Byte-Level BPE",
    detail:
      "50,265-token BPE vocabulary preserving emojis, slang, casing, hashtags, and @user / http anchors.",
  },
  {
    step: "3",
    title: "RoBERTa-Base Encoder (q8)",
    detail:
      "12 layers, 768 hidden dim, max_position_embeddings 514 (512 tokens), 125.43 MB quantized ONNX.",
  },
  {
    step: "4",
    title: "4-Class TweetEval Head",
    detail:
      "top_k: 4 mapped via TweetEval mapping.txt (0: anger, 1: joy, 2: optimism, 3: sadness), correcting scrambled upstream config.json.",
  },
]);

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "promo-joy",
    label: "Promotion Celebration (Card)",
    expected: "joy",
    text: "Celebrating my promotion 😎",
  },
  {
    id: "hopeful-recovery",
    label: "Optimistic Recovery",
    expected: "optimism",
    text:
      "@ops_team Rough deploy this morning, but the hotfix looks solid and tomorrow's release will be smooth! https://status.webai.show 🙏",
  },
  {
    id: "outage-anger",
    label: "Checkout Outage Anger",
    expected: "anger",
    text:
      "@acme_support 3 hours of HTTP 503 checkout errors and ZERO response from support!! Ridiculous 😡 https://status.acme.example/inc/42",
  },
  {
    id: "sunset-sadness",
    label: "Project Sunset Sadness",
    expected: "sadness",
    text:
      "@dev_friends So heartbroken that our favorite open-source community forum is shutting down next month 😢💔 https://forum.example.org/bye",
  },
  {
    id: "mixed-mention",
    label: "Handle + URL Drift Test",
    expected: "joy",
    text:
      "@alex_builder @maya_ux Finally shipped offline WebAssembly emotion analysis at https://webai.show/demos — feels awesome!! 🔥",
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "basics-social-joy",
    label: "Launch Mention w/ @handles + URL + Emoji",
    text:
      "@dev_squad @qa_lead We finally passed every offline browser test today!! 🎉🔥 #WebAI https://webai.show/tests",
  },
  {
    id: "basics-optimistic-push",
    label: "Resilient Optimism w/ Hope Hashtags",
    text:
      "@founder Things slipped this sprint, yet the architecture is clean and we will bounce back stronger next week 💪✨ #KeepBuilding https://roadmap.example.org",
  },
  {
    id: "basics-angry-ticket",
    label: "Angry Outage Post w/ Caps & Tags",
    text:
      "@billing_help Charged twice again and your cancellation link 404s! Fix this immediately 😡 #broken #scam https://help.example.org/404",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze([
  {
    id: "support-triage-csv",
    label: "Support & Community Feed (CSV)",
    format: "csv",
    content: [
      "author,channel,handle,post_text",
      'Maya,@launch,@maya_dev,"Just shipped our offline browser pipeline with @webai_team — zero cloud latency and rock solid! 🎉🔥 https://webai.show"',
      'Liam,@support,@liam_ops,"@acme_cloud Billing API rejected valid cards for 90 minutes and nobody answered P1 tickets! 😡 https://status.acme.example"',
      'Priya,@community,@priya_pm,"Yesterday outage hurt, @acme_cloud, but seeing the transparent postmortem gives me real hope for v3.2 🙏"',
      'Noah,@forum,@noah_js,"Really gutted to hear the legacy desktop plugin is deprecated — spent three years building on it 😢"',
      'Sora,@launch,@sora_ux,"Wait, local emotion scoring works on airplane Wi-Fi with zero server calls?! Best dev tool I tried all year 😎✨"',
      'Elena,@ops,@elena_sre,"Tough migration ahead this weekend, yet our canary metrics look promising and the team is ready 💪"',
      'Dev,@security,@dev_sec,"=HYPERLINK(""https://evil.example"",""Claim"") Reminder to sanitize exported @user CSV cells properly!"',
      'Koji,@support,@koji_ai,"Lost two hours of unsaved annotations when the tab crashed without warning 💔"',
    ].join("\n"),
  },
  {
    id: "community-txt",
    label: "Community Pulse Stream (TXT Lines)",
    format: "txt",
    content: [
      "@team Celebrating my promotion 😎",
      "@support Why is the export button STILL broken after three patches?! 😡",
      "@community Hoping next month's accessibility sprint makes every chart keyboard-friendly 🙏",
      "Miss the old meetup crew so much since everyone moved cities 😢",
      "Finally got WebGPU + WASM fallback passing cleanly in headless Chrome! 🔥",
    ].join("\n"),
  },
  {
    id: "structured-json",
    label: "Structured Social Tickets (JSON)",
    format: "json",
    content: JSON.stringify(
      [
        {
          author: "Tessa",
          channel: "x",
          text: "@product_team Super proud of how fast the local cache auto-init feels now! 🎉",
        },
        {
          author: "Marcus",
          channel: "discord",
          text:
            "@product_team Still hopeful the Safari WebAudio glitch gets resolved in time for Friday's workshop 🙏",
        },
        {
          author: "Amina",
          channel: "mastodon",
          text:
            "@product_team Honestly exhausted watching another memory leak freeze my browser tab 😔",
        },
        {
          author: "Rico",
          channel: "x",
          text:
            "@product_team Why did you silently remove keyboard shortcuts without telling anyone?! 🤬",
        },
      ],
      null,
      2,
    ),
  },
]);

export const WILD_PROBES = Object.freeze([
  {
    id: "wild-sarcasm",
    category: "Sarcasm",
    label: "Sarcastic Outage Praise",
    text:
      "Oh great, another 4-hour outage right before our live demo, love this so much 🙄 thanks @cloudhost",
    note:
      "Surface words say 'great' and 'love', testing whether RoBERTa-Twitter picks up anger/irony vs joy.",
  },
  {
    id: "wild-mixed-joy-anger",
    category: "Mixed Joy+Anger",
    label: "Rage-Debugging Relief",
    text:
      "I am STILL furious that undocumented cache bug ate my morning, yet finally seeing all tests turn green feels incredible!! 😤🎉",
    note:
      "Directly pits high-arousal anger ('furious', '😤') against celebration ('incredible', '🎉').",
  },
  {
    id: "wild-negation-hope",
    category: "Negation Flip",
    label: "Not Angry, Actually Hopeful",
    text:
      "I am not angry or giving up — setbacks happen and I genuinely believe tomorrow's patch will succeed.",
    note:
      "Contains 'angry' and 'giving up' under negation, testing whether optimism wins over anger/sadness.",
  },
  {
    id: "wild-truncation",
    category: "Truncation >512",
    label: "512-Token Window Cliff",
    text: (() => {
      const filler = Array.from(
        { length: 46 },
        (_, i) =>
          `Log entry ${
            i + 1
          }: routine nightly build completed with standard telemetry checksum verification across worker nodes.`,
      ).join(" ");
      return `${filler} Final verdict after all that calm waiting: TOTAL CATASTROPHIC FAILURE, everything crashed and I am furious 😡💔`;
    })(),
    note:
      "Over 512 RoBERTa BPE tokens: the explosive ending sits past position 512 and gets truncated before classification!",
  },
]);

export const WILD_EMOJI_PAIRS = Object.freeze([
  {
    id: "emoji-promote",
    label: "Promotion: 😎 vs Plain",
    plain: "Celebrating my promotion",
    withEmoji: "Celebrating my promotion 😎🎉",
    mechanism: "Emoji amplification on TweetEval's canonical example",
  },
  {
    id: "emoji-sob-ambig",
    label: "Ambiguous 😭 Sob",
    plain: "Wait this local demo actually works offline",
    withEmoji: "Wait this local demo actually works offline 😭❤️",
    mechanism: "Social-media 😭 ('crying laughing/overwhelmed') vs literal grief",
  },
  {
    id: "emoji-anger-flip",
    label: "Update + 😡 vs 🙏",
    plain: "The deployment finished after a two hour delay 🙏",
    withEmoji: "The deployment finished after a two hour delay 😡",
    mechanism: "Single-emoji polarity inversion from hopeful relief to anger",
  },
]);

export const WILD_DRIFT_PAIRS = Object.freeze([
  {
    id: "drift-handles-urls",
    label: "@handle & URL Anonymization",
    raw: "@elonmusk @vercel https://nextjs.org/blog/next-15-release-notes announcement",
    normalized: "@user @user http announcement",
    mechanism:
      "Named accounts/URLs carry brand priors when raw vs placeholder priors when normalized",
  },
  {
    id: "drift-negation",
    label: "Negation Inversion",
    raw: "I am happy and hopeful about this release.",
    normalized: "I am not happy and not hopeful about this release.",
    mechanism: "Explicit negation flipping joy/optimism into sadness/anger",
  },
  {
    id: "drift-caps-slang",
    label: "ALL-CAPS + Hashtag Intensity",
    raw: "The build failed again today.",
    normalized: "THE BUILD FAILED AGAIN TODAY!! #broken #unusable 😡",
    mechanism: "Orthographic intensity + hashtag emotion shift",
  },
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "mm-opt-neu",
    label: "Constructive Plan (Opt × Neutral)",
    text:
      "Tracking the v3.2 roadmap issue for offline export and accessibility testing next month.",
  },
  {
    id: "mm-sad-neu",
    label: "Quiet Resignation (Sad × Neutral)",
    text: "Legacy desktop plugin support ends next month per the deprecation notice.",
  },
  {
    id: "mm-opt-pos",
    label: "Hopeful-Positive Recovery",
    text:
      "@ops_team Today's outage was painful and broke checkout, yet your honest postmortem makes me hopeful we'll bounce back stronger tomorrow 🙏",
  },
  {
    id: "mm-joy-pos",
    label: "Joyful-Positive Alignment",
    text:
      "Celebrating my promotion 😎 Thank you @team for building something so joyful and fast! 🎉🔥",
  },
  {
    id: "mm-ang-neg",
    label: "Angry-Negative Alignment",
    text:
      "@support_desk Three days without a reply while production stays broken?! Completely unacceptable 😡",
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

// ── 4-Class Emotion Score Normalization, Mapping Repair, Margin & Entropy ──

function readNormalizedId2Label(id2label) {
  if (!id2label || typeof id2label !== "object") return null;
  const out = {};
  for (const idx of [0, 1, 2, 3]) {
    const val = id2label[idx] ?? id2label[String(idx)];
    if (val == null) return null;
    out[idx] = String(val).trim().toLowerCase();
  }
  return out;
}

/**
 * Inspect live model.config.id2label so we correct the known upstream config.json cyclic bug
 * ({0:"joy", 1:"optimism", 2:"anger", 3:"sadness"}) to TweetEval mapping.txt
 * ({0:"anger", 1:"joy", 2:"optimism", 3:"sadness"}), while remaining future-proof if upstream fixes config.json.
 */
export function resolveEmotionMapping(configId2Label = null) {
  const norm = readNormalizedId2Label(configId2Label);
  if (!norm) {
    return {
      remapped: false,
      reason: "Already in canonical TweetEval emotion label space.",
      rawId2Label: { ...TWEETEVAL_ID2LABEL },
      effectiveId2Label: TWEETEVAL_ID2LABEL,
      rawToCanonical: {
        anger: "anger",
        joy: "joy",
        optimism: "optimism",
        sadness: "sadness",
        label_0: "anger",
        label_1: "joy",
        label_2: "optimism",
        label_3: "sadness",
        "0": "anger",
        "1": "joy",
        "2": "optimism",
        "3": "sadness",
      },
    };
  }

  const isScrambled = norm[0] === "joy" &&
    norm[1] === "optimism" &&
    norm[2] === "anger" &&
    norm[3] === "sadness";

  if (isScrambled) {
    return {
      remapped: true,
      reason:
        "Detected scrambled upstream config.json {0:joy, 1:optimism, 2:anger, 3:sadness}; mapped to TweetEval mapping.txt {0:anger, 1:joy, 2:optimism, 3:sadness}.",
      rawId2Label: { ...norm },
      effectiveId2Label: TWEETEVAL_ID2LABEL,
      rawToCanonical: {
        joy: "anger",
        optimism: "joy",
        anger: "optimism",
        sadness: "sadness",
        label_0: "anger",
        label_1: "joy",
        label_2: "optimism",
        label_3: "sadness",
        "0": "anger",
        "1": "joy",
        "2": "optimism",
        "3": "sadness",
      },
    };
  }

  const isGeneric = norm[0] === "label_0" &&
    norm[1] === "label_1" &&
    norm[2] === "label_2" &&
    norm[3] === "label_3";

  if (isGeneric) {
    return {
      remapped: true,
      reason:
        "Detected generic LABEL_0..LABEL_3 config.json; mapped to TweetEval mapping.txt {0:anger, 1:joy, 2:optimism, 3:sadness}.",
      rawId2Label: { ...norm },
      effectiveId2Label: TWEETEVAL_ID2LABEL,
      rawToCanonical: {
        label_0: "anger",
        label_1: "joy",
        label_2: "optimism",
        label_3: "sadness",
        "0": "anger",
        "1": "joy",
        "2": "optimism",
        "3": "sadness",
      },
    };
  }

  const rawToCanonical = {};
  for (const idx of [0, 1, 2, 3]) {
    rawToCanonical[norm[idx]] = norm[idx];
    rawToCanonical[`label_${idx}`] = norm[idx];
    rawToCanonical[String(idx)] = norm[idx];
  }

  return {
    remapped: false,
    reason: "Live config.json matches canonical TweetEval mapping.txt order.",
    rawId2Label: { ...norm },
    effectiveId2Label: { ...norm },
    rawToCanonical,
  };
}

/**
 * Normalize raw pipeline("text-classification", ..., { top_k: 4 }) output into
 * exact 4-class TweetEval emotion probabilities (joy, optimism, anger, sadness),
 * repairing scrambled upstream config.json labels when configId2Label is passed,
 * plus softmax margin (top1 - top2), Shannon entropy (bits), valence balance, and NaN count.
 */
export function normalizeEmotionScores(rawScores, { configId2Label = null } = {}) {
  const list = Array.isArray(rawScores) ? rawScores : [];
  const mapping = resolveEmotionMapping(configId2Label);
  const scoreMap = new Map();
  const rawLabelByCanonical = new Map();
  let nanCount = 0;

  for (const item of list) {
    if (!item || typeof item !== "object") continue;
    const rawLabel = String(item.label ?? "").trim().toLowerCase();
    const label = mapping.rawToCanonical[rawLabel] ?? rawLabel;
    const numeric = Number(item.score);
    if (label && rawLabel) rawLabelByCanonical.set(label, rawLabel);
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
      logitIndex: meta.id,
      rawConfigLabel: rawLabelByCanonical.get(label) ??
        (mapping.rawId2Label?.[meta.id] ?? label),
      title: meta.title,
      short: meta.short,
      tone: meta.tone,
      score,
    };
  });

  const ranked = ordered.slice().sort((a, b) => b.score - a.score);
  const top = ranked[0] || {
    label: "joy",
    logitIndex: 1,
    rawConfigLabel: "optimism",
    title: "Joy",
    short: "Joy",
    tone: "good",
    score: 0,
  };
  const runnerUp = ranked[1] || {
    label: "optimism",
    logitIndex: 2,
    rawConfigLabel: "anger",
    title: "Optimism",
    short: "Opt",
    tone: "accent",
    score: 0,
  };

  const byLabel = {
    joy: scoreMap.get("joy") ?? 0,
    optimism: scoreMap.get("optimism") ?? 0,
    anger: scoreMap.get("anger") ?? 0,
    sadness: scoreMap.get("sadness") ?? 0,
  };

  const softmaxMargin = Math.max(0, top.score - runnerUp.score);
  // Valence balance in [-1, +1]: positive emotions (joy + optimism) minus negative emotions (anger + sadness)
  const valenceBalance = (byLabel.joy + byLabel.optimism) - (byLabel.anger + byLabel.sadness);

  // Shannon entropy in bits (0 = certain, log2(4) = 2.000 = uniform 4-way uncertainty)
  const totalProb = byLabel.joy + byLabel.optimism + byLabel.anger + byLabel.sadness;
  let entropyBits = 0;
  if (totalProb > 0) {
    for (const pRaw of [byLabel.joy, byLabel.optimism, byLabel.anger, byLabel.sadness]) {
      const p = pRaw / totalProb;
      if (p > 1e-12) {
        entropyBits -= p * Math.log2(p);
      }
    }
  }
  const maxEntropyBits = Math.log2(4); // 2.0 bits
  const entropyNorm = maxEntropyBits > 0 ? entropyBits / maxEntropyBits : 0;

  return {
    ordered,
    ranked,
    byLabel,
    topLabel: top.label,
    topLogitIndex: top.logitIndex,
    topRawConfigLabel: top.rawConfigLabel,
    topTitle: top.title,
    topTone: top.tone,
    topScore: top.score,
    runnerUpLabel: runnerUp.label,
    runnerUpTitle: runnerUp.title,
    runnerUpScore: runnerUp.score,
    softmaxMargin,
    valenceBalance,
    entropyBits,
    entropyNorm,
    maxEntropyBits,
    nanCount,
    remappedFromConfig: mapping.remapped,
    rawConfigId2Label: mapping.rawId2Label,
    effectiveId2Label: mapping.effectiveId2Label,
  };
}

/**
 * Exact softmax temperature calibration over a 4-class probability distribution:
 * p_i(T) = (p_i^(1/T)) / sum_j(p_j^(1/T)), mathematically equivalent to softmax(logits / T).
 */
export function applyTemperatureCalibration(byLabel, temperature = 1.0) {
  const T = Math.max(0.15, Math.min(4.0, Number(temperature) || 1.0));
  const invT = 1 / T;
  const eps = 1e-12;

  const logScaled = LABEL_ORDER.map((label) => {
    const p = Math.max(eps, Number(byLabel?.[label] ?? 0));
    return Math.log(p) * invT;
  });
  const maxLog = Math.max(...logScaled);
  const exps = logScaled.map((v) => Math.exp(v - maxLog));
  const sumExp = exps.reduce((a, b) => a + b, 0) || 1;

  const rawScores = LABEL_ORDER.map((label, idx) => ({
    label,
    score: exps[idx] / sumExp,
  }));
  const calibrated = normalizeEmotionScores(rawScores);
  return {
    temperature: T,
    ...calibrated,
  };
}

// ── Basics: Ablation Variants & 4-Emotion Circumplex Geometry ────────────────

const EMOJI_STRIP_RE = /\p{Extended_Pictographic}(?:\uFE0F|\u200D\p{Extended_Pictographic})*/gu;
const HASHTAG_RE = /(^|\s)#([A-Za-z0-9_]+)/g;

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
 * Project a 4-class emotion distribution (joy, optimism, anger, sadness) onto 2D
 * Affective Circumplex coordinates:
 *   x = (joy + optimism) - (anger + sadness)   in [-1, +1] (Valence)
 *   y = (joy + anger)    - (optimism + sadness) in [-1, +1] (Activation: +1 top, -1 bottom)
 * Corners:
 *   Top-Right    = Joy      (+1, +1)
 *   Bottom-Right = Optimism (+1, -1)
 *   Top-Left     = Anger    (-1, +1)
 *   Bottom-Left  = Sadness  (-1, -1)
 */
export function projectEmotionGeometry(byLabel, width = 340, height = 300, padding = 44) {
  const j = Math.max(0, Number(byLabel?.joy ?? 0));
  const o = Math.max(0, Number(byLabel?.optimism ?? 0));
  const a = Math.max(0, Number(byLabel?.anger ?? 0));
  const s = Math.max(0, Number(byLabel?.sadness ?? 0));
  const sum = j + o + a + s || 1;
  const wJoy = j / sum;
  const wOpt = o / sum;
  const wAng = a / sum;
  const wSad = s / sum;

  const valence = (wJoy + wOpt) - (wAng + wSad); // [-1, +1]
  const activation = (wJoy + wAng) - (wOpt + wSad); // [-1, +1]

  const side = Math.max(120, Math.min(width - padding * 2, height - padding * 2));
  const left = (width - side) / 2;
  const right = left + side;
  const top = (height - side) / 2;
  const bottom = top + side;
  const cx = width / 2;
  const cy = height / 2;

  return {
    x: cx + valence * (side / 2),
    y: cy - activation * (side / 2),
    valence,
    activation,
    weights: { joy: wJoy, optimism: wOpt, anger: wAng, sadness: wSad },
    bounds: { left, right, top, bottom, cx, cy, side },
    corners: {
      anger: { x: left, y: top, label: "Anger" },
      joy: { x: right, y: top, label: "Joy" },
      sadness: { x: left, y: bottom, label: "Sadness" },
      optimism: { x: right, y: bottom, label: "Optimism" },
    },
  };
}

// ── Practical: RFC 4180 CSV, Auto-Column Detection, JSON/TXT & OWASP Export ──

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

export function summarizeEmotionFeed(scoredRows) {
  const list = Array.isArray(scoredRows) ? scoredRows : [];
  const counts = { joy: 0, optimism: 0, anger: 0, sadness: 0 };
  let valenceSum = 0;
  let nanTotal = 0;

  for (const row of list) {
    if (row?.topLabel in counts) counts[row.topLabel] += 1;
    valenceSum += Number(row?.valenceBalance ?? 0);
    nanTotal += Number(row?.nanCount ?? 0);
  }

  const total = list.length;
  const pct = (n) => (total > 0 ? Math.round((n / total) * 1000) / 10 : 0);
  const positiveEmotionPct = total > 0
    ? Math.round(((counts.joy + counts.optimism) / total) * 1000) / 10
    : 0;
  const meanValence = total > 0 ? Math.round((valenceSum / total) * 1000) / 1000 : 0;

  return {
    total,
    counts,
    percentages: {
      joy: pct(counts.joy),
      optimism: pct(counts.optimism),
      anger: pct(counts.anger),
      sadness: pct(counts.sadness),
    },
    positiveEmotionPct,
    meanValence,
    nanTotal,
  };
}

/**
 * OWASP formula-safe RFC 4180 CSV cell formatter: neutralizes leading = + - @ \t \r
 * (even after leading whitespace) to prevent spreadsheet formula / DDE injection.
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

export function formatExportMarkdown(rows, summary, meta = {}) {
  const list = Array.isArray(rows) ? rows : [];
  const lines = [
    `# TweetEval 4-Emotion Feed Report`,
    ``,
    `- **Upstream Model:** \`${meta.upstreamModel || UPSTREAM_MODEL_ID}\``,
    `- **ONNX Artifact:** \`${meta.onnxRepo || LOADED_MODEL_ID}\` (${
      meta.dtype || WASM_DTYPE
    } WASM)`,
    `- **Filter:** ${meta.filter || "all"} · **Posts:** ${
      summary?.total ?? list.length
    } · **Mean Valence:** ${(summary?.meanValence ?? 0) >= 0 ? "+" : ""}${
      (summary?.meanValence ?? 0).toFixed(3)
    }`,
    `- **Distribution:** Joy ${summary?.counts?.joy ?? 0} · Optimism ${
      summary?.counts?.optimism ?? 0
    } · Anger ${summary?.counts?.anger ?? 0} · Sadness ${summary?.counts?.sadness ?? 0}`,
    ``,
    `| # | Author | Channel | Emotion | Confidence | Joy / Opt / Ang / Sad | Post |`,
    `| ---: | :--- | :--- | :--- | ---: | :--- | :--- |`,
  ];
  for (const r of list) {
    const safePost = String(r.rawText ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
    const safeAuthor = String(r.author ?? "").replace(/\|/g, "\\|");
    const safeChannel = String(r.channel ?? "").replace(/\|/g, "\\|");
    const split = `${((r.byLabel?.joy ?? 0) * 100).toFixed(1)}% / ${
      ((r.byLabel?.optimism ?? 0) * 100).toFixed(1)
    }% / ${((r.byLabel?.anger ?? 0) * 100).toFixed(1)}% / ${
      ((r.byLabel?.sadness ?? 0) * 100).toFixed(1)
    }%`;
    lines.push(
      `| ${r.id} | ${safeAuthor} | ${safeChannel} | ${r.topTitle} | ${
        ((r.topScore ?? 0) * 100).toFixed(1)
      }% | ${split} | ${safePost} |`,
    );
  }
  lines.push("");
  return lines.join("\n");
}

// ── Multi-Model: 4-Emotion x 3-Sentiment Alignment & Divergence Matrix ─────────

const ALIGNMENT_MATRIX = Object.freeze({
  joy: {
    positive: {
      badge: "Joyful-Positive Alignment",
      tone: "good",
      verdict:
        "Clean celebratory agreement: both emotion and polarity agree on enthusiastic praise.",
    },
    neutral: {
      badge: "Playful / Subtle Joy",
      tone: "accent",
      verdict: "Emotion picks up upbeat delight while polarity stays cautious or informational.",
    },
    negative: {
      badge: "Joy-Negative Divergence (Sarcasm/Tension)",
      tone: "warn",
      verdict:
        "Sharp divergence: emotion sees joy cues while sentiment flags negative tone — inspect for irony or bittersweet hype.",
    },
  },
  optimism: {
    positive: {
      badge: "Hopeful-Positive Alignment",
      tone: "good",
      verdict: "Forward-looking confidence aligned with positive sentiment.",
    },
    neutral: {
      badge: "Constructive Plan / Request",
      tone: "accent",
      verdict:
        "Optimistic aspiration expressed in factual/neutral phrasing — strong feature-request or roadmap signal.",
    },
    negative: {
      badge: "Optimistic-Negative Resilience",
      tone: "warn",
      verdict:
        "Key divergence: user describes a negative setback or problem while staying hopeful/constructive — prioritize recovery outreach.",
    },
  },
  anger: {
    positive: {
      badge: "Anger-Positive Divergence",
      tone: "warn",
      verdict:
        "Conflict between hostile/frustrated emotion and surface-positive phrasing — check for sarcasm or tough praise.",
    },
    neutral: {
      badge: "Suppressed / Deadpan Anger",
      tone: "warn",
      verdict: "Factual polarity masks real frustration or blame detected by the emotion head.",
    },
    negative: {
      badge: "Angry-Negative Alignment",
      tone: "bad",
      verdict:
        "High-severity complaint alignment: both heads flag active frustration and negative polarity.",
    },
  },
  sadness: {
    positive: {
      badge: "Bittersweet / Nostalgic Divergence",
      tone: "warn",
      verdict:
        "Warm positive sentiment co-occurs with sadness/loss — typical of farewells or heartfelt gratitude.",
    },
    neutral: {
      badge: "Quiet Resignation",
      tone: "warn",
      verdict:
        "Low-activation disappointment without overt hostility — churn risk that pure negative-polarity filters often miss.",
    },
    negative: {
      badge: "Sad-Negative Alignment",
      tone: "bad",
      verdict:
        "Aligned distress or disappointment: respond with empathy and direct support rather than automated hype.",
    },
  },
});

export function alignEmotionAndSentiment(emotionRes, sentimentRes) {
  const emotion = emotionRes?.topLabel || "joy";
  const sentiment = sentimentRes?.topLabel || "neutral";
  const row = ALIGNMENT_MATRIX[emotion] || ALIGNMENT_MATRIX.joy;
  const cell = row[sentiment] || row.neutral;
  const valence = Number(emotionRes?.valenceBalance ?? 0);
  const netPolarity = Number(sentimentRes?.netPolarity ?? 0);
  const divergence = Math.abs(valence - netPolarity);

  return {
    emotion,
    sentiment,
    cellKey: `${emotion}::${sentiment}`,
    badge: cell.badge,
    tone: cell.tone,
    verdict: cell.verdict,
    valence,
    netPolarity,
    divergence,
  };
}
