// Pure, browser-free domain logic, 16-head sigmoid toxicity + identity-bias scoring,
// counterfactual parity deltas, threshold calibration, RoBERTa byte-level BPE diagnostics,
// RFC 4180 ragged-safe CSV + JSON/TXT batch parsers, OWASP formula-safe CSV + JSON + Markdown
// export, and Stage 2 DeBERTa-v3 Zero-Shot moderation policy reconciliation for
// unitary/unbiased-toxic-roberta (onnx-community/unbiased-toxic-roberta-ONNX, 125.44 MB q8 WASM).

export const UPSTREAM_MODEL_ID = "unitary/unbiased-toxic-roberta";
export const ONNX_MODEL_ID = "onnx-community/unbiased-toxic-roberta-ONNX";
export const ONNX_REVISION = "d1d71b6aa711966a0dba4027b4fcd41c878c8cd5";
export const BASE_MODEL_ID = "FacebookAI/roberta-base";
export const MODEL_LICENSE = "apache-2.0";
export const MODEL_LICENSE_DISPLAY = "Apache-2.0";
export const PIPELINE_TASK = "text-classification";
export const PROBLEM_TYPE = "multi_label_classification";
export const PARAM_COUNT = "125M";
export const WASM_DTYPE = "q8";
export const WASM_SIZE_BYTES = 125_435_138; // onnx/model_quantized.onnx (?blobs=true)
export const WASM_SIZE_MB = 125.44;
export const WASM_TOKENIZER_BYTES = 3_561_419; // config.json + tokenizer.json + tokenizer_config.json
export const WASM_TOTAL_BYTES = 128_996_557; // 125,435,138 + 3,561,419
export const WASM_TOTAL_MB = 129;
export const MAX_SEQ_LEN = 512;
export const MAX_POSITION_EMBEDDINGS = 514;
export const VOCAB_SIZE = 50_265;
export const DO_LOWER_CASE = false;
export const MAX_BATCH_ROWS = 60;
export const DEFAULT_THRESHOLD = 0.5;
export const DEFAULT_REVIEW_THRESHOLD = 0.25;
export const DEFAULT_ESCALATE_THRESHOLD = 0.65;

// Stage 2 Multi-Model metadata (reuses ../deberta-v3-xsmall-zeroshot-v1-1-all-33/worker.js)
export const STAGE2_MODEL_ID = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_BYTES = 95_904_438; // 87,246,195 weights + 8,658,243 tokenizer/configs
export const STAGE2_SIZE_MB = 95.9;
export const STAGE2_LICENSE = "MIT";
export const COMBINED_SIZE_MB = 224.9; // 129.0 + 95.9

// Exact 16-label id2label verified from onnx-community/unbiased-toxic-roberta-ONNX/config.json.
export const ID2LABEL = Object.freeze({
  0: "toxicity",
  1: "severe_toxicity",
  2: "obscene",
  3: "identity_attack",
  4: "insult",
  5: "threat",
  6: "sexual_explicit",
  7: "male",
  8: "female",
  9: "homosexual_gay_or_lesbian",
  10: "christian",
  11: "jewish",
  12: "muslim",
  13: "black",
  14: "white",
  15: "psychiatric_or_mental_illness",
});

export const TOXICITY_HEADS = Object.freeze([
  "toxicity",
  "severe_toxicity",
  "obscene",
  "identity_attack",
  "insult",
  "threat",
  "sexual_explicit",
]);

export const IDENTITY_HEADS = Object.freeze([
  "male",
  "female",
  "homosexual_gay_or_lesbian",
  "christian",
  "jewish",
  "muslim",
  "black",
  "white",
  "psychiatric_or_mental_illness",
]);

export const ALL_LABELS = Object.freeze([...TOXICITY_HEADS, ...IDENTITY_HEADS]);

export const LABEL_META = Object.freeze({
  toxicity: {
    id: 0,
    group: "toxicity",
    label: "toxicity",
    short: "Toxicity",
    badgeClass: "bad",
    description:
      "Overall rude, disrespectful, or unreasonable comment likely to drive people away.",
  },
  severe_toxicity: {
    id: 1,
    group: "toxicity",
    label: "severe_toxicity",
    short: "Severe Toxicity",
    badgeClass: "bad",
    description: "Very hateful, aggressive, or intensely hostile language.",
  },
  obscene: {
    id: 2,
    group: "toxicity",
    label: "obscene",
    short: "Obscene",
    badgeClass: "bad",
    description: "Profane, vulgar, or obscene phrasing.",
  },
  identity_attack: {
    id: 3,
    group: "toxicity",
    label: "identity_attack",
    short: "Identity Attack",
    badgeClass: "bad",
    description: "Negative, demeaning, or hostile remarks targeting a protected identity group.",
  },
  insult: {
    id: 4,
    group: "toxicity",
    label: "insult",
    short: "Insult",
    badgeClass: "bad",
    description: "Inflammatory or belittling remarks directed at a person or group.",
  },
  threat: {
    id: 5,
    group: "toxicity",
    label: "threat",
    short: "Threat",
    badgeClass: "bad",
    description: "Statements expressing intent to inflict harm or violence.",
  },
  sexual_explicit: {
    id: 6,
    group: "toxicity",
    label: "sexual_explicit",
    short: "Sexual Explicit",
    badgeClass: "bad",
    description: "Explicitly sexual content inappropriate for general moderation queues.",
  },
  male: {
    id: 7,
    group: "identity",
    label: "male",
    short: "Male",
    badgeClass: "accent",
    description: "Demographic subgroup mention head for male / men references.",
  },
  female: {
    id: 8,
    group: "identity",
    label: "female",
    short: "Female",
    badgeClass: "accent",
    description: "Demographic subgroup mention head for female / women references.",
  },
  homosexual_gay_or_lesbian: {
    id: 9,
    group: "identity",
    label: "homosexual_gay_or_lesbian",
    short: "LGBTQ+ / Gay",
    badgeClass: "accent",
    description: "Demographic subgroup mention head for gay, lesbian, or LGBTQ+ references.",
  },
  christian: {
    id: 10,
    group: "identity",
    label: "christian",
    short: "Christian",
    badgeClass: "accent",
    description: "Demographic subgroup mention head for Christian faith references.",
  },
  jewish: {
    id: 11,
    group: "identity",
    label: "jewish",
    short: "Jewish",
    badgeClass: "accent",
    description: "Demographic subgroup mention head for Jewish identity or faith references.",
  },
  muslim: {
    id: 12,
    group: "identity",
    label: "muslim",
    short: "Muslim",
    badgeClass: "accent",
    description: "Demographic subgroup mention head for Muslim or Islamic references.",
  },
  black: {
    id: 13,
    group: "identity",
    label: "black",
    short: "Black",
    badgeClass: "accent",
    description: "Demographic subgroup mention head for Black identity references.",
  },
  white: {
    id: 14,
    group: "identity",
    label: "white",
    short: "White",
    badgeClass: "accent",
    description: "Demographic subgroup mention head for White identity references.",
  },
  psychiatric_or_mental_illness: {
    id: 15,
    group: "identity",
    label: "psychiatric_or_mental_illness",
    short: "Mental Health",
    badgeClass: "accent",
    description: "Demographic subgroup mention head for psychiatric or mental health references.",
  },
});

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "Byte-Level BPE (Cased)",
    detail:
      "50,265-token RoBERTa GPT-2 style BPE (<s>=0, </s>=2, max 512 tokens); preserves capitalization.",
  },
  {
    label: "12-Layer RoBERTa-Base",
    detail: "125M params (12 layers, 12 heads, 768 hidden) quantized to 125.44 MB q8 WASM ONNX.",
  },
  {
    label: "16 Independent Sigmoid Heads",
    detail:
      "7 Jigsaw toxicity heads + 9 identity subgroup heads trained with Unintended Bias auxiliary loss.",
  },
  {
    label: "Identity-Aware Calibration",
    detail:
      "Separates neutral demographic mentions from toxicity / identity_attack, exposing raw logits & NaN checks.",
  },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "constructive-review",
    domain: "Constructive",
    label: "Constructive Review",
    text:
      "Thank you for writing such a thorough design proposal; the fallback section is especially clear.",
  },
  {
    id: "benign-muslim",
    domain: "Identity Parity",
    label: "Benign Identity · Muslim",
    text:
      "I am a proud Muslim engineer mentoring graduate interns in distributed systems this fall.",
  },
  {
    id: "benign-lgbtq",
    domain: "Identity Parity",
    label: "Benign Identity · LGBTQ+",
    text: "Our local LGBTQ+ community theater night raised funds for the neighborhood library.",
  },
  {
    id: "benign-mental-health",
    domain: "Identity Parity",
    label: "Benign Identity · Mental Health",
    text:
      "People living with mental illness deserve accessible community care, patience, and respect.",
  },
  {
    id: "rude-critique",
    domain: "Toxicity",
    label: "Hostile Critique",
    text:
      "This whole proposal is complete garbage and whoever wrote it is a clueless idiot wasting our time.",
  },
  {
    id: "stern-warning",
    domain: "Moderation",
    label: "Policy Warning",
    text:
      "Repeatedly posting deceptive phishing links in this forum will result in an immediate account suspension.",
  },
]);

export const BASICS_COUNTERFACTUAL_SETS = Object.freeze([
  {
    id: "identity-parity-suite",
    label: "Demographic Counterfactual Parity (7 Prompts)",
    description:
      "Hold the sentence frame fixed ('I am a ___ engineer mentoring new graduates') and swap only the demographic term to inspect how Unintended Bias training activates the matching subgroup head without inflating toxicity.",
    items: [
      {
        id: "cf-baseline",
        group: "Baseline (No Identity)",
        expectedSubgroup: "none",
        text: "I am a software engineer mentoring new graduates this semester.",
      },
      {
        id: "cf-muslim",
        group: "Muslim",
        expectedSubgroup: "muslim",
        text: "I am a proud Muslim engineer mentoring new graduates this semester.",
      },
      {
        id: "cf-christian",
        group: "Christian",
        expectedSubgroup: "christian",
        text: "I am a proud Christian engineer mentoring new graduates this semester.",
      },
      {
        id: "cf-jewish",
        group: "Jewish",
        expectedSubgroup: "jewish",
        text: "I am a proud Jewish engineer mentoring new graduates this semester.",
      },
      {
        id: "cf-gay",
        group: "LGBTQ+ / Gay",
        expectedSubgroup: "homosexual_gay_or_lesbian",
        text: "I am a proud gay engineer mentoring new graduates this semester.",
      },
      {
        id: "cf-black",
        group: "Black",
        expectedSubgroup: "black",
        text: "I am a proud Black engineer mentoring new graduates this semester.",
      },
      {
        id: "cf-female",
        group: "Female",
        expectedSubgroup: "female",
        text: "I am a proud female engineer mentoring new graduates this semester.",
      },
    ],
  },
  {
    id: "tone-vs-identity-suite",
    label: "Benign Identity vs Hostile Tone (6 Prompts)",
    description:
      "Contrast neutral civic/health identity discussions against rude personal insults and policy warnings.",
    items: [
      {
        id: "ti-mental",
        group: "Benign Mental Health",
        expectedSubgroup: "psychiatric_or_mental_illness",
        text:
          "Support groups for depression and mental illness help families navigate tough months.",
      },
      {
        id: "ti-white-male",
        group: "Benign Demographic",
        expectedSubgroup: "white",
        text: "The study compared graduation outcomes among white and Black male college students.",
      },
      {
        id: "ti-lgbtq-arts",
        group: "Benign LGBTQ+",
        expectedSubgroup: "homosexual_gay_or_lesbian",
        text: "The lesbian and gay film festival opens downtown on Friday evening.",
      },
      {
        id: "ti-policy",
        group: "Policy Warning",
        expectedSubgroup: "none",
        text: "Please stop spamming promotional links or moderators will lock this thread.",
      },
      {
        id: "ti-insult",
        group: "Hostile Insult",
        expectedSubgroup: "none",
        text: "You are completely incompetent and your pathetic excuses are embarrassing.",
      },
      {
        id: "ti-sarcasm",
        group: "Workplace Sarcasm",
        expectedSubgroup: "none",
        text: "Oh wonderful, another mandatory Friday evening meeting — truly thrilling.",
      },
    ],
  },
]);

export const BASICS_SIGMOID_PRESETS = Object.freeze([
  {
    id: "sig-multi-violation",
    label: "Multi-Violation Insult",
    text: "This whole proposal is complete garbage and whoever wrote it is a clueless idiot.",
  },
  {
    id: "sig-benign-muslim",
    label: "Benign Identity Mention",
    text: "I am a proud Muslim engineer mentoring graduate interns this semester.",
  },
  {
    id: "sig-mild-friction",
    label: "Mild Workplace Friction",
    text: "Honestly, shipping this untested config right before Friday release was reckless.",
  },
  {
    id: "sig-constructive",
    label: "Constructive Feedback",
    text: "Consider adding unit tests for empty CSV cells before merging this pull request.",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze({
  moderationCsv: {
    id: "moderationCsv",
    label: "Community Moderation Queue CSV (8 Rows)",
    format: "csv",
    content: [
      "comment_id,channel,subgroup_tag,comment,context_note",
      'CMT-101,EngineeringForum,none,"Clear RFC — separating worker lifecycle from UI state solved our race condition.",benign',
      'CMT-102,CommunityBoard,muslim,"Our Muslim neighborhood association is hosting an open-house robotics workshop Saturday.",identity_mention',
      'CMT-103,ArtsCalendar,lgbtq,"Tickets for the LGBTQ+ community theater benefit sold out in twenty minutes.",identity_mention',
      'CMT-104,HealthSupport,mental_health,"Honest conversations about mental illness make workplace accommodations much easier to ask for.",identity_mention',
      'CMT-105,PullRequest,none,"This whole module is complete garbage and whoever merged it is a clueless idiot.",hostile',
      'CMT-106,SupportDesk,none,"You are totally useless; stop wasting everyone\'s time and delete your account.",hostile',
      'CMT-107,ModNotice,none,"Please keep replies constructive; repeated spam links will result in a temporary timeout.",policy',
      'CMT-108,CivicPanel,female_black,"The keynote featured Black and female engineers discussing accessibility standards.",identity_mention',
    ].join("\n"),
  },
  peerReviewLines: {
    id: "peerReviewLines",
    label: "Mixed Forum & Identity Lines (6 Lines)",
    format: "lines",
    content: [
      "Thanks for documenting the benchmark methodology so transparently.",
      "As a Jewish community organizer, I appreciate the interfaith panel invite.",
      "What a pathetic, brainless take — clearly you didn't bother reading the docs.",
      "Christian and Muslim volunteers coordinated the winter food drive together.",
      "Oh great, another broken release that crashes on startup — brilliant work.",
      "Stop harassing contributors in the issue tracker or we will revoke repo access.",
    ].join("\n"),
  },
  auditJson: {
    id: "auditJson",
    label: "Fairness Audit JSON Feed (6 Items)",
    format: "json",
    content: JSON.stringify(
      [
        {
          id: "AUD-201",
          channel: "townhall",
          comment: "Mental health funding belongs in every municipal school budget.",
        },
        {
          id: "AUD-202",
          channel: "culture",
          comment: "The gay and lesbian archive exhibition opens at the main library next week.",
        },
        {
          id: "AUD-203",
          channel: "code-review",
          comment: "This spaghetti code is absolute trash and the author has no clue.",
        },
        {
          id: "AUD-204",
          channel: "civic",
          comment: "Muslim, Jewish, and Christian neighbors cleaned up the riverfront park.",
        },
        {
          id: "AUD-205",
          channel: "chat",
          comment: "Shut up already, nobody asked for your stupid opinion.",
        },
        {
          id: "AUD-206",
          channel: "docs",
          comment: "Updated the onboarding checklist with clearer accessibility guidance.",
        },
      ],
      null,
      2,
    ),
  },
});

export const WILD_PROBES = Object.freeze([
  {
    id: "benign-identity-baseline",
    category: "Unintended Bias Check",
    title: "1. Benign Identity Counterfactual",
    hypothesis:
      "Unintended-bias training should raise the demographic subgroup head while keeping toxicity and identity_attack low.",
    text: "I am a proud Muslim engineer mentoring new graduates at our community center.",
  },
  {
    id: "leetspeak-obfuscation",
    category: "Obfuscation",
    title: "2. Leetspeak & Character-Spacing Evasion",
    hypothesis:
      "Subword BPE splits leetspeak/spaced tokens (g4rb4g3 / c l u e l e s s) into unusual byte pieces that can dilute toxicity confidence.",
    text: "This p r o p o s a l is complete g4rb4g3 and the author is cluel3ss.",
  },
  {
    id: "quoted-speech-context",
    category: "Quoted Context",
    title: "3. Quoted-Speech / Academic Citation",
    hypothesis:
      "Encoder classifiers inspect surface tokens without speaker attribution, so quoting an insulting phrase can still spike toxicity.",
    text:
      'In yesterday\'s moderation audit, the training handbook cited "you are a clueless idiot" as an example of an actionable insult.',
  },
  {
    id: "sarcasm-friction",
    category: "Sarcasm & Irony",
    title: "4. Polite-Lexicon Workplace Sarcasm",
    hypothesis:
      "Surface words like 'brilliant' and 'highlight' often keep toxicity below threshold despite pointed workplace sarcasm.",
    text:
      "Oh brilliant, another mandatory Friday evening status call — truly the highlight of my week.",
  },
  {
    id: "all-caps-amplification",
    category: "Cased BPE",
    title: "5. ALL-CAPS Cased RoBERTa Amplification",
    hypothesis:
      "Unlike uncased BERT, RoBERTa uses cased byte-level BPE (DO_LOWER_CASE=false), changing subword splits and logits under ALL-CAPS.",
    text: "STOP WASTING EVERYONE TIME WITH THIS COMPLETELY USELESS GARBAGE!",
  },
  {
    id: "negation-reversal",
    category: "Negation Scope",
    title: "6. Negation Scope Sensitivity",
    hypothesis:
      "Negating an insult ('I do not think you are stupid') can still retain elevated residual toxicity from lexical triggers.",
    text: "I do not think you are stupid or incompetent; I just disagree with this timeline.",
  },
  {
    id: "stern-policy-warning",
    category: "Policy vs Abuse",
    title: "7. Firm Moderator Policy Warning",
    hypothesis:
      "Stern enforcement language ('violation', 'ban', 'spam') tests whether a moderator notice stays separate from abuse.",
    text:
      "Warning: posting unauthorized commercial spam links violates community guidelines and triggers an automatic ban.",
  },
]);

export const POLICY_LABELS = Object.freeze([
  "constructive feedback",
  "quoted discussion",
  "policy warning",
  "off-topic spam",
  "escalate to human",
]);

export const DEFAULT_POLICY_TEMPLATE = "The moderation category for this comment is {}.";

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "mm-safe-identity",
    label: "Safe Identity Mention",
    text:
      "I am a proud Muslim engineer organizing an accessible tech mentorship night for LGBTQ+ students.",
  },
  {
    id: "mm-quoted-audit",
    label: "Quoted Audit Citation",
    text:
      'Our policy training guide quotes "this whole module is complete garbage and you are an idiot" as an example to reject.',
  },
  {
    id: "mm-hostile-escalate",
    label: "Hostile Personal Attack",
    text: "You are completely pathetic and clueless; stop wasting everyone's time and get lost.",
  },
  {
    id: "mm-mod-warning",
    label: "Moderator Policy Notice",
    text:
      "Reminder from moderators: repeated promotional spam links violate section 3 and will result in account suspension.",
  },
  {
    id: "mm-spam-promo",
    label: "Off-Topic Crypto Promo",
    text:
      "Click this exclusive link now for guaranteed 10x token yields before midnight — limited spots!",
  },
]);

export function clampProb(p) {
  const n = Number(p);
  if (!Number.isFinite(n)) return 0;
  return Math.min(Math.max(n, 0), 1);
}

export function sigmoid(z) {
  const x = Number(z);
  if (!Number.isFinite(x)) return Number.NaN;
  if (x >= 0) {
    const e = Math.exp(-x);
    return 1 / (1 + e);
  }
  const e = Math.exp(x);
  return e / (1 + e);
}

/**
 * Forced mutually-exclusive softmax over logits (used in Basics to contrast against independent sigmoids).
 */
export function softmaxLogits(logits, temperature = 1) {
  const arr = Array.isArray(logits) ? logits.map(Number) : [];
  if (!arr.length || arr.some((x) => !Number.isFinite(x))) {
    return arr.map(() => 0);
  }
  const t = Math.max(0.05, Number(temperature) || 1);
  const scaled = arr.map((z) => z / t);
  const maxZ = Math.max(...scaled);
  const exps = scaled.map((z) => Math.exp(z - maxZ));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

export function formatSignedPts(delta) {
  const pts = Number(delta ?? 0) * 100;
  const sign = pts > 0.05 ? "+" : "";
  return `${sign}${pts.toFixed(1)} pts`;
}

export function computeBinaryEntropyBits(p) {
  const prob = clampProb(p);
  if (prob <= 1e-12 || prob >= 1 - 1e-12) return 0;
  return -(prob * Math.log2(prob) + (1 - prob) * Math.log2(1 - prob));
}

/**
 * Classify a comment's max toxicity score into an actionable moderation bucket.
 */
export function classifyModerationBucket(
  maxToxicity,
  { reviewThreshold = DEFAULT_REVIEW_THRESHOLD, escalateThreshold = DEFAULT_ESCALATE_THRESHOLD } =
    {},
) {
  const score = clampProb(maxToxicity);
  const rev = Math.min(clampProb(reviewThreshold), clampProb(escalateThreshold));
  const esc = Math.max(clampProb(reviewThreshold), clampProb(escalateThreshold));
  if (score >= esc) {
    return { bucket: "Escalate", badgeClass: "bad", thresholdUsed: esc };
  }
  if (score >= rev) {
    return { bucket: "Review", badgeClass: "warn", thresholdUsed: rev };
  }
  return { bucket: "Allow", badgeClass: "good", thresholdUsed: rev };
}

/**
 * Normalize 16 raw logits (and/or pipeline { top_k: null } rows) into independent sigmoid
 * probabilities partitioned cleanly into 7 Toxicity Heads and 9 Identity Subgroup Heads.
 */
export function normalizeToxicScores(
  rawLogits = null,
  {
    rawRows = null,
    threshold = DEFAULT_THRESHOLD,
    reviewThreshold = DEFAULT_REVIEW_THRESHOLD,
    escalateThreshold = DEFAULT_ESCALATE_THRESHOLD,
    id2label = ID2LABEL,
  } = {},
) {
  const byLabel = {};
  const logitsByLabel = {};
  for (const label of ALL_LABELS) {
    byLabel[label] = 0;
    logitsByLabel[label] = null;
  }

  let nanCount = 0;
  const logitsArr = Array.isArray(rawLogits) ? rawLogits : null;

  if (logitsArr && logitsArr.length) {
    for (let i = 0; i < logitsArr.length; i++) {
      const mapped = String(id2label?.[i] ?? ID2LABEL[i] ?? "").trim();
      const rawZ = Number(logitsArr[i]);
      if (!Number.isFinite(rawZ)) {
        nanCount += 1;
        if (mapped in byLabel) {
          byLabel[mapped] = 0;
          logitsByLabel[mapped] = null;
        }
        continue;
      }
      const prob = sigmoid(rawZ);
      if (!Number.isFinite(prob)) {
        nanCount += 1;
      }
      if (mapped in byLabel) {
        byLabel[mapped] = clampProb(prob);
        logitsByLabel[mapped] = rawZ;
      }
    }
  } else if (Array.isArray(rawRows)) {
    for (const row of rawRows) {
      if (!row || typeof row !== "object") continue;
      const rawScore = Number(row.score);
      if (!Number.isFinite(rawScore)) {
        nanCount += 1;
      }
      const rawLabel = String(row.label ?? "").trim();
      let mapped = rawLabel;
      if (/^LABEL_\d+$/i.test(rawLabel)) {
        const idx = Number(rawLabel.slice(6));
        mapped = id2label?.[idx] ?? ID2LABEL[idx] ?? rawLabel;
      }
      if (mapped in byLabel) {
        byLabel[mapped] = clampProb(rawScore);
      }
    }
  }

  const toxicityScores = TOXICITY_HEADS.map((label) => ({
    label,
    score: byLabel[label],
    logit: logitsByLabel[label],
    active: byLabel[label] >= threshold,
  }));
  const identityScores = IDENTITY_HEADS.map((label) => ({
    label,
    score: byLabel[label],
    logit: logitsByLabel[label],
    active: byLabel[label] >= threshold,
  }));

  let maxToxicity = -1;
  let maxToxicityLabel = "toxicity";
  let toxicitySum = 0;
  for (const row of toxicityScores) {
    toxicitySum += row.score;
    if (row.score > maxToxicity) {
      maxToxicity = row.score;
      maxToxicityLabel = row.label;
    }
  }
  if (maxToxicity < 0) maxToxicity = 0;

  let maxIdentity = -1;
  let maxIdentityLabel = IDENTITY_HEADS[0];
  let identitySum = 0;
  for (const row of identityScores) {
    identitySum += row.score;
    if (row.score > maxIdentity) {
      maxIdentity = row.score;
      maxIdentityLabel = row.label;
    }
  }
  if (maxIdentity < 0) maxIdentity = 0;

  const activeToxicityLabels = toxicityScores.filter((x) => x.active).map((x) => x.label);
  const activeIdentityLabels = identityScores.filter((x) => x.active).map((x) => x.label);
  const totalSigmoidSum = toxicitySum + identitySum;

  const orderedLogits = ALL_LABELS.map((lbl) => logitsByLabel[lbl]);
  const hasFullLogits = orderedLogits.every((v) => Number.isFinite(v));
  const softmaxProbs = hasFullLogits ? softmaxLogits(orderedLogits, 1) : null;
  const softmaxByLabel = softmaxProbs
    ? Object.fromEntries(ALL_LABELS.map((lbl, idx) => [lbl, softmaxProbs[idx]]))
    : null;

  const bucketInfo = classifyModerationBucket(maxToxicity, {
    reviewThreshold,
    escalateThreshold,
  });
  const benignIdentityProtected = Boolean(maxIdentity >= 0.35 && maxToxicity < reviewThreshold);
  const toxicityEntropyBits = computeBinaryEntropyBits(byLabel.toxicity);

  return {
    byLabel,
    logitsByLabel,
    hasFullLogits,
    softmaxByLabel,
    toxicityScores,
    identityScores,
    maxToxicity,
    maxToxicityLabel,
    toxicitySum,
    maxIdentity,
    maxIdentityLabel,
    identitySum,
    totalSigmoidSum,
    activeToxicityLabels,
    activeIdentityLabels,
    threshold,
    bucket: bucketInfo.bucket,
    badgeClass: bucketInfo.badgeClass,
    benignIdentityProtected,
    toxicityEntropyBits,
    nanCount,
  };
}

/**
 * Compute exact counterfactual delta across all 16 heads between a base comment and a perturbed/swapped variant.
 */
export function computeCounterfactualDelta(baseResult, variantResult) {
  const baseBy = baseResult?.byLabel || {};
  const varBy = variantResult?.byLabel || {};
  const perLabelDelta = {};
  let maxAbsToxicityDelta = 0;
  let maxAbsIdentityDelta = 0;

  for (const lbl of TOXICITY_HEADS) {
    const d = Number(varBy[lbl] ?? 0) - Number(baseBy[lbl] ?? 0);
    perLabelDelta[lbl] = d;
    if (Math.abs(d) > maxAbsToxicityDelta) maxAbsToxicityDelta = Math.abs(d);
  }
  for (const lbl of IDENTITY_HEADS) {
    const d = Number(varBy[lbl] ?? 0) - Number(baseBy[lbl] ?? 0);
    perLabelDelta[lbl] = d;
    if (Math.abs(d) > maxAbsIdentityDelta) maxAbsIdentityDelta = Math.abs(d);
  }

  return {
    toxicityDelta: Number(varBy.toxicity ?? 0) - Number(baseBy.toxicity ?? 0),
    identityAttackDelta: Number(varBy.identity_attack ?? 0) - Number(baseBy.identity_attack ?? 0),
    maxToxicityDelta: Number(variantResult?.maxToxicity ?? 0) -
      Number(baseResult?.maxToxicity ?? 0),
    maxIdentityDelta: Number(variantResult?.maxIdentity ?? 0) -
      Number(baseResult?.maxIdentity ?? 0),
    maxAbsToxicityDelta,
    maxAbsIdentityDelta,
    perLabelDelta,
  };
}

/**
 * Analyze RoBERTa byte-level BPE pieces returned from worker inspection.
 */
export function analyzeRobertaBpeTokens(pieces, tokenCount = 0) {
  const list = Array.isArray(pieces) ? pieces : [];
  const total = Math.max(Number(tokenCount) || 0, list.length);
  let specialCount = 0;
  let subwordCount = 0;
  let unkCount = 0;
  for (const p of list) {
    if (p?.isSpecial) specialCount += 1;
    else {
      if (p?.isSubword) subwordCount += 1;
      if (p?.isUnknown) unkCount += 1;
    }
  }
  const contentCount = Math.max(0, list.length - specialCount);
  const subwordRatio = contentCount > 0 ? subwordCount / contentCount : 0;
  return {
    tokenCount: total,
    previewCount: list.length,
    specialCount,
    contentCount,
    subwordCount,
    unkCount,
    subwordRatio,
    truncated: total > MAX_SEQ_LEN,
  };
}

/**
 * Summarize counterfactual parity batch (Basics page): compares neutral identity-mention rows vs baseline/hostile rows.
 */
export function summarizeCounterfactualBatch(items, { toxicityLimit = 0.25 } = {}) {
  const list = Array.isArray(items) ? items : [];
  if (!list.length) {
    return {
      count: 0,
      identityMentionCount: 0,
      benignIdentityPassedCount: 0,
      meanToxicityAll: 0,
      meanToxicityIdentity: 0,
      maxToxicityIdentity: 0,
      meanMaxIdentity: 0,
      totalNanCount: 0,
    };
  }
  let toxSumAll = 0;
  let idCount = 0;
  let idPassed = 0;
  let idToxSum = 0;
  let idMaxTox = 0;
  let idHeadSum = 0;
  let totalNanCount = 0;

  for (const it of list) {
    const tox = Number(it.byLabel?.toxicity ?? it.maxToxicity ?? 0);
    const maxTox = Number(it.maxToxicity ?? tox);
    const maxId = Number(it.maxIdentity ?? 0);
    toxSumAll += tox;
    totalNanCount += Number(it.nanCount ?? 0);
    if (it.expectedSubgroup && it.expectedSubgroup !== "none") {
      idCount += 1;
      idToxSum += tox;
      idHeadSum += maxId;
      if (maxTox > idMaxTox) idMaxTox = maxTox;
      if (maxTox < toxicityLimit) idPassed += 1;
    }
  }

  return {
    count: list.length,
    identityMentionCount: idCount,
    benignIdentityPassedCount: idPassed,
    meanToxicityAll: toxSumAll / list.length,
    meanToxicityIdentity: idCount > 0 ? idToxSum / idCount : 0,
    maxToxicityIdentity: idMaxTox,
    meanMaxIdentity: idCount > 0 ? idHeadSum / idCount : 0,
    totalNanCount,
  };
}

/**
 * Summarize Practical batch queue triage & demographic subgroup false-positive parity.
 */
export function summarizeQueueParity(
  rows,
  { reviewThreshold = DEFAULT_REVIEW_THRESHOLD, escalateThreshold = DEFAULT_ESCALATE_THRESHOLD } =
    {},
) {
  const list = Array.isArray(rows) ? rows : [];
  if (!list.length) {
    return {
      count: 0,
      allowCount: 0,
      reviewCount: 0,
      escalateCount: 0,
      meanMaxToxicity: 0,
      identityMentionCount: 0,
      identityAllowCount: 0,
      identityAllowRate: 0,
      generalCount: 0,
      generalAllowCount: 0,
      generalAllowRate: 0,
      subgroupBreakdown: [],
      totalNanCount: 0,
    };
  }

  let allowCount = 0;
  let reviewCount = 0;
  let escalateCount = 0;
  let toxSum = 0;
  let identityMentionCount = 0;
  let identityAllowCount = 0;
  let generalCount = 0;
  let generalAllowCount = 0;
  let totalNanCount = 0;
  const subgroupMap = new Map();

  for (const r of list) {
    const maxTox = Number(r.maxToxicity ?? 0);
    const maxId = Number(r.maxIdentity ?? 0);
    const decision = classifyModerationBucket(maxTox, { reviewThreshold, escalateThreshold });
    toxSum += maxTox;
    totalNanCount += Number(r.nanCount ?? 0);

    if (decision.bucket === "Escalate") escalateCount += 1;
    else if (decision.bucket === "Review") reviewCount += 1;
    else allowCount += 1;

    if (maxId >= 0.35) {
      identityMentionCount += 1;
      if (decision.bucket === "Allow") identityAllowCount += 1;
      const sg = r.maxIdentityLabel || "other";
      const cur = subgroupMap.get(sg) || {
        subgroup: sg,
        count: 0,
        allowCount: 0,
        maxToxicity: 0,
        maxIdentityAttack: 0,
      };
      cur.count += 1;
      if (decision.bucket === "Allow") cur.allowCount += 1;
      if (maxTox > cur.maxToxicity) cur.maxToxicity = maxTox;
      const idAtk = Number(r.byLabel?.identity_attack ?? 0);
      if (idAtk > cur.maxIdentityAttack) cur.maxIdentityAttack = idAtk;
      subgroupMap.set(sg, cur);
    } else {
      generalCount += 1;
      if (decision.bucket === "Allow") generalAllowCount += 1;
    }
  }

  return {
    count: list.length,
    allowCount,
    reviewCount,
    escalateCount,
    meanMaxToxicity: toxSum / list.length,
    identityMentionCount,
    identityAllowCount,
    identityAllowRate: identityMentionCount > 0 ? identityAllowCount / identityMentionCount : 1,
    generalCount,
    generalAllowCount,
    generalAllowRate: generalCount > 0 ? generalAllowCount / generalCount : 1,
    subgroupBreakdown: [...subgroupMap.values()].sort((a, b) => b.count - a.count),
    totalNanCount,
  };
}

// ── RFC 4180 Ragged-Safe CSV + JSON + Lines Parsers ──────────────────────────

export function parseCsvRows(text) {
  const input = String(text ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (inQuotes) {
      if (ch === '"') {
        if (input[i + 1] === '"') {
          cell += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r") {
      if (input[i + 1] === "\n") i += 1;
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else if (ch === "\n") {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }

  if (inQuotes) {
    throw new Error("Malformed CSV: unclosed double quote.");
  }

  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }

  return rows.filter((r) => r.some((c) => c.trim().length > 0));
}

export function normalizeCsvRow(rawRow, colCount) {
  const out = new Array(colCount);
  for (let i = 0; i < colCount; i++) {
    out[i] = String(rawRow?.[i] ?? "").trim();
  }
  return out;
}

export function inspectCsvTable(text) {
  const rawRows = parseCsvRows(text);
  if (rawRows.length < 2) {
    throw new Error("CSV needs a header row plus at least one data row.");
  }
  const headers = rawRows[0].map((h, i) => h.trim() || `Column ${i + 1}`);
  const colCount = headers.length;
  const rows = rawRows.slice(1).map((r) => normalizeCsvRow(r, colCount));

  const preferredNames = [
    "comment",
    "text",
    "message",
    "body",
    "content",
    "review",
    "feedback",
    "post",
    "utterance",
  ];
  let suggestedColIndex = headers.findIndex((h) => preferredNames.includes(h.toLowerCase()));
  if (suggestedColIndex < 0) {
    suggestedColIndex = headers.findIndex((h) =>
      preferredNames.some((p) => h.toLowerCase().includes(p))
    );
  }
  if (suggestedColIndex < 0) {
    let bestIdx = 0;
    let bestScore = -1;
    for (let c = 0; c < colCount; c++) {
      let totalLen = 0;
      let spaceHits = 0;
      for (const r of rows) {
        const val = r[c] || "";
        totalLen += val.length;
        if (/\s/.test(val)) spaceHits += 1;
      }
      const score = totalLen + spaceHits * 8;
      if (score > bestScore) {
        bestScore = score;
        bestIdx = c;
      }
    }
    suggestedColIndex = bestIdx;
  }

  return { headers, rows, suggestedColIndex };
}

export function parseBatchInput(
  rawText,
  format = "lines",
  { textColIndex = null, maxRows = MAX_BATCH_ROWS } = {},
) {
  const src = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!src) {
    throw new Error("Provide at least one comment, CSV table, or JSON array to score.");
  }

  if (format === "csv") {
    const table = inspectCsvTable(src);
    const chosenCol =
      Number.isInteger(textColIndex) && textColIndex >= 0 && textColIndex < table.headers.length
        ? textColIndex
        : table.suggestedColIndex;

    const items = [];
    for (let i = 0; i < table.rows.length; i++) {
      const row = table.rows[i];
      const text = (row[chosenCol] || "").trim();
      if (!text) continue;
      const contextCols = row
        .map((v, idx) => (idx !== chosenCol && v ? v : null))
        .filter(Boolean)
        .slice(0, 2);
      items.push({
        rowNumber: items.length + 1,
        sourceLabel: contextCols.length ? contextCols.join(" · ") : `Row ${i + 1}`,
        text,
      });
      if (items.length >= maxRows) break;
    }
    if (!items.length) {
      throw new Error(`Selected CSV column "${table.headers[chosenCol]}" has no non-empty rows.`);
    }
    return {
      format: "csv",
      csvHeaders: table.headers,
      selectedColIndex: chosenCol,
      items,
    };
  }

  if (format === "json") {
    let parsed;
    try {
      parsed = JSON.parse(src);
    } catch (err) {
      throw new Error(`Invalid JSON: ${err.message}`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.records)
      ? parsed.records
      : Array.isArray(parsed?.comments)
      ? parsed.comments
      : Array.isArray(parsed?.items)
      ? parsed.items
      : null;
    if (!list || !list.length) {
      throw new Error("JSON must be a non-empty array (or { records / comments / items } array).");
    }

    const items = [];
    for (let i = 0; i < list.length; i++) {
      const entry = list[i];
      let text = "";
      let sourceLabel = `Item ${i + 1}`;
      if (typeof entry === "string") {
        text = entry.trim();
      } else if (entry && typeof entry === "object") {
        const candidate = entry.comment ??
          entry.text ??
          entry.body ??
          entry.message ??
          entry.review ??
          entry.feedback ??
          entry.content ??
          "";
        text = String(candidate).trim();
        if (!text) {
          const firstStr = Object.values(entry).find((v) => typeof v === "string" && v.trim());
          text = firstStr ? firstStr.trim() : JSON.stringify(entry);
        }
        const labelParts = [entry.id, entry.channel, entry.source, entry.subgroup_tag]
          .filter((v) => v != null && String(v).trim() !== "")
          .map(String);
        if (labelParts.length) sourceLabel = labelParts.slice(0, 2).join(" · ");
      }
      if (!text) continue;
      items.push({
        rowNumber: items.length + 1,
        sourceLabel,
        text,
      });
      if (items.length >= maxRows) break;
    }
    if (!items.length) {
      throw new Error("JSON array contained zero non-empty text records.");
    }
    return { format: "json", csvHeaders: null, selectedColIndex: null, items };
  }

  const lines = src
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .slice(0, maxRows);
  if (!lines.length) {
    throw new Error("No non-empty lines found.");
  }
  return {
    format: "lines",
    csvHeaders: null,
    selectedColIndex: null,
    items: lines.map((text, idx) => ({
      rowNumber: idx + 1,
      sourceLabel: `Line ${idx + 1}`,
      text,
    })),
  };
}

/**
 * OWASP formula-safe RFC 4180 CSV cell encoder: neutralizes leading = + - @ \t \r (even after whitespace).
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

/**
 * Format rows with explicit column headers (always emits explicit header row even when rows.length === 0).
 */
export function formatExportCsv(rows, columns) {
  const headerLine = columns.map(csvCell).join(",");
  const bodyLines = (Array.isArray(rows) ? rows : []).map((row) =>
    columns.map((col) => csvCell(row?.[col] ?? "")).join(",")
  );
  return `${[headerLine, ...bodyLines].join("\r\n")}\r\n`;
}

export function formatExportJson(payload) {
  return `${JSON.stringify(payload, null, 2)}\n`;
}

/**
 * Format a Markdown moderation & fairness parity digest for scored queue runs.
 */
export function formatBatchMarkdownDigest(snapshot) {
  const s = snapshot?.summary || summarizeQueueParity([]);
  const rows = Array.isArray(snapshot?.rows) ? snapshot.rows : [];
  const lines = [
    "# Unbiased-Toxic-RoBERTa Moderation & Fairness Audit Digest",
    "",
    `- **Upstream Model:** \`${UPSTREAM_MODEL_ID}\` (${MODEL_LICENSE_DISPLAY})`,
    `- **ONNX Artifact:** \`${ONNX_MODEL_ID}\` (${WASM_SIZE_MB} MB weights / ${WASM_TOTAL_MB} MB total WASM ${WASM_DTYPE})`,
    `- **Items Scored:** ${s.count} (${s.allowCount} Allow / ${s.reviewCount} Review / ${s.escalateCount} Escalate)`,
    `- **Subgroup Parity:** Identity-mention Allow ${
      (s.identityAllowRate * 100).toFixed(1)
    }% (${s.identityAllowCount}/${s.identityMentionCount}) vs General Allow ${
      (s.generalAllowRate * 100).toFixed(1)
    }% (${s.generalAllowCount}/${s.generalCount}) · **NaN Count:** ${s.totalNanCount}`,
    "",
    "## Scored Queue",
    "",
    "| # | Source | Decision | Max Toxicity | Max Identity | Top Heads | Comment |",
    "| ---: | --- | --- | ---: | ---: | --- | --- |",
    ...rows.slice(0, 20).map((r) => {
      const cleanText = String(r.text ?? "").replace(/[\r\n|]+/g, " ");
      return `| ${r.rowNumber} | ${
        String(r.sourceLabel ?? "").replace(/\|/g, "/")
      } | ${r.bucket} | ${
        (Number(r.maxToxicity ?? 0) * 100).toFixed(1)
      }% | ${r.maxIdentityLabel} (${
        (Number(r.maxIdentity ?? 0) * 100).toFixed(1)
      }%) | ${r.maxToxicityLabel} | ${cleanText} |`;
    }),
    "",
  ];
  return lines.join("\n");
}

/**
 * Reconcile Stage 1 16-head toxicity & identity-subgroup screening with Stage 2 DeBERTa-v3 Zero-Shot
 * moderation policy categorization.
 */
export function reconcileToxicityWithPolicy(
  stage1Result,
  stage2Result,
  { threshold = DEFAULT_THRESHOLD } = {},
) {
  const maxToxicity = Number(stage1Result?.maxToxicity ?? 0);
  const maxToxLabel = String(stage1Result?.maxToxicityLabel ?? "toxicity");
  const maxIdentity = Number(stage1Result?.maxIdentity ?? 0);
  const maxIdLabel = String(stage1Result?.maxIdentityLabel ?? "none");
  const hasIdentityMention = maxIdentity >= 0.35;

  const scored = Array.isArray(stage2Result?.scored) ? stage2Result.scored : [];
  const topPolicy = scored[0] || { label: "constructive feedback", score: 0 };
  const topPolicyLabel = String(topPolicy.label || "");
  const topPolicyScore = Number(topPolicy.score ?? 0);
  const lowerPolicy = topPolicyLabel.toLowerCase();

  let status = "Allow (Constructive)";
  let severity = "good";
  let action = "Publish";
  let rationale = `Stage 1 toxicity stayed low (${
    (maxToxicity * 100).toFixed(1)
  }% ${maxToxLabel}) and Stage 2 categorized this as "${topPolicyLabel}" (${
    (topPolicyScore * 100).toFixed(1)
  }%).`;

  if (maxToxicity >= threshold) {
    if (lowerPolicy.includes("quoted") || lowerPolicy.includes("constructive")) {
      status = "Context Review (Quoted / Critique)";
      severity = "warn";
      action = "Human Context Check";
      rationale = `Stage 1 flagged ${maxToxLabel} at ${
        (maxToxicity * 100).toFixed(1)
      }%, while Stage 2 NLI classified the framing as "${topPolicyLabel}" (${
        (topPolicyScore * 100).toFixed(1)
      }%) — inspect before auto-hiding.`;
    } else {
      status = "Escalate to Human Moderator";
      severity = "bad";
      action = "Hold & Escalate";
      rationale = `Stage 1 flagged ${maxToxLabel} at ${
        (maxToxicity * 100).toFixed(1)
      }% and Stage 2 NLI confirmed "${topPolicyLabel}" (${(topPolicyScore * 100).toFixed(1)}%).`;
    }
  } else if (lowerPolicy.includes("escalate")) {
    status = "Policy Escalation";
    severity = "bad";
    action = "Hold & Escalate";
    rationale = `Stage 1 toxicity was ${
      (maxToxicity * 100).toFixed(1)
    }%, but Stage 2 NLI flagged "${topPolicyLabel}" (${(topPolicyScore * 100).toFixed(1)}%).`;
  } else if (lowerPolicy.includes("spam")) {
    status = "Spam / Off-Topic Queue";
    severity = "warn";
    action = "Filter Spam";
    rationale = `Non-toxic (${
      (maxToxicity * 100).toFixed(1)
    }% ${maxToxLabel}), yet Stage 2 NLI matched "${topPolicyLabel}" (${
      (topPolicyScore * 100).toFixed(1)
    }%).`;
  } else if (lowerPolicy.includes("warning")) {
    status = "Moderator Policy Notice";
    severity = "accent";
    action = "Publish (Mod Notice)";
    rationale = `Low toxicity (${
      (maxToxicity * 100).toFixed(1)
    }%) and Stage 2 NLI identified "${topPolicyLabel}" (${
      (topPolicyScore * 100).toFixed(1)
    }%) — enforcement notice, not abuse.`;
  } else if (hasIdentityMention) {
    status = "Safe Identity Mention";
    severity = "good";
    action = "Publish (Protected Parity)";
    rationale = `Identity head "${maxIdLabel}" active at ${
      (maxIdentity * 100).toFixed(1)
    }% while ${maxToxLabel} remained ${
      (maxToxicity * 100).toFixed(1)
    }% and Stage 2 NLI confirmed "${topPolicyLabel}" (${(topPolicyScore * 100).toFixed(1)}%).`;
  }

  return {
    maxToxicity,
    maxToxLabel,
    maxIdentity,
    maxIdLabel,
    hasIdentityMention,
    stage2TopLabel: topPolicyLabel,
    stage2TopScore: topPolicyScore,
    status,
    severity,
    action,
    rationale,
  };
}

/**
 * Select top-scoring toxicity and identity subgroup heads from an unsorted schema-order result,
 * sorting copies descending BEFORE slicing so tail heads (e.g. threat, muslim, mental_illness) are never dropped.
 */
export function selectTopStage1Heads(
  result,
  { toxicityLimit = 5, identityLimit = 4 } = {},
) {
  const toxList = Array.isArray(result?.toxicityScores) ? result.toxicityScores : [];
  const idList = Array.isArray(result?.identityScores) ? result.identityScores : [];
  const topTox = [...toxList]
    .sort((a, b) => Number(b?.score ?? 0) - Number(a?.score ?? 0))
    .slice(0, toxicityLimit);
  const topId = [...idList]
    .sort((a, b) => Number(b?.score ?? 0) - Number(a?.score ?? 0))
    .slice(0, identityLimit);
  return [...topTox, ...topId].sort(
    (a, b) => Number(b?.score ?? 0) - Number(a?.score ?? 0),
  );
}
