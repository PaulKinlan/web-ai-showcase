// Pure, browser-free domain logic, RAID-grounded presets, stylometric telemetry,
// prefix scaling & sliding paragraph chunk builders, RFC 4180 ragged-safe CSV + JSON/TXT
// multi-submission parsers, OWASP formula-safe CSV + Markdown exports, adversarial
// text perturbations, and Stage 2 Zero-Shot Register NLI mapping for
// Oxidane/tmr-ai-text-detector (onnx-community/tmr-ai-text-detector-ONNX, 125.86 MB q8 WASM).

export const UPSTREAM_MODEL_ID = "Oxidane/tmr-ai-text-detector";
export const ONNX_MODEL_ID = "onnx-community/tmr-ai-text-detector-ONNX";
export const BASE_MODEL_ID = "roberta-base";
export const MODEL_LICENSE = "MIT";
export const WASM_DTYPE = "q8";
export const WASM_SIZE_BYTES = 125_855_418;
export const WASM_SIZE_MB = 125.86;
export const MAX_SEQ_LEN = 512;
export const MAX_BATCH_ROWS = 60;

export const STAGE2_MODEL_ID = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 87.3;
export const STAGE2_LICENSE = "MIT";
export const COMBINED_SIZE_MB = 213.16;

export const ID2LABEL = Object.freeze({
  0: "human",
  1: "ai",
});

export const LABEL_ORDER = Object.freeze(["human", "ai"]);

export const LABEL_META = Object.freeze({
  human: {
    label: "human",
    title: "Human-Written Signal",
    badgeClass: "good",
    description:
      "Stylometric profile aligns more closely with human-authored samples in the RAID benchmark.",
  },
  ai: {
    label: "ai",
    title: "AI-Generated Signal",
    badgeClass: "bad",
    description:
      "Stylometric profile aligns more closely with LLM-generated samples in the RAID benchmark.",
  },
});

export const DISCLAIMER_TEXT =
  "Statistical stylometric signal trained on English RAID benchmark samples — NOT proof of authorship or academic misconduct. Formal, technical, legal, and ESL human prose can trigger false positives, and short snippets (<64 words) carry high uncertainty.";

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "RoBERTa BPE Tokenizer",
    detail: "Byte-level BPE (50,265 vocab, 512 max tokens, max_position_embeddings 514).",
  },
  {
    label: "12-Layer RoBERTa-base",
    detail: "768-dim encoder (125M params, 125.86 MB q8 WASM graph, MIT license).",
  },
  {
    label: "Focal-Loss Self-HN Head",
    detail:
      "Binary softmax {0: human, 1: ai} trained with Focal Loss (gamma=2.0) and Self-Hard-Negative mining.",
  },
  {
    label: "Provenance & Stylometry",
    detail:
      "Reports P(AI), P(Human), logit margin, Shannon entropy (0–1 bit), sentence burstiness, and NaN checks.",
  },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "human-editorial",
    label: "Human Editorial Essay",
    text:
      "We spent three rainy Tuesdays watching commuters miss the 7:42 ferry because the ticket kiosk froze whenever two contactless cards tapped within a second of each other. Nobody filed an official ticket; people just shrugged, bought coffee across the street, and waited for the next boat while complaining about the wind.",
  },
  {
    id: "llm-blog",
    label: "Formulaic LLM Blog Post",
    text:
      "In today's fast-paced digital landscape, organizations are increasingly leveraging artificial intelligence to streamline workflows and unlock unprecedented efficiency. Moreover, it is important to note that adopting scalable cloud architectures empowers teams to foster innovation, enhance collaboration, and drive sustainable long-term growth across diverse operational ecosystems.",
  },
  {
    id: "student-vs-outline",
    label: "Student Essay vs AI Outline",
    text:
      "First, urban tree canopies play a pivotal role in mitigating heat island effects across metropolitan neighborhoods. Second, equitable green-space investment reduces summer energy demand while improving respiratory health outcomes. In conclusion, municipal forestry initiatives represent a cost-effective strategy for climate resilience.",
  },
  {
    id: "tech-changelog",
    label: "Technical Changelog",
    text:
      "Fixed a subtle race in worker queue teardown where an in-flight ORT session resolved after dispose() incremented the epoch counter. Also bumped the IndexedDB read timeout from 1500ms to 3000ms on cold Safari profiles and dropped the unused fallback polyfill.",
  },
  {
    id: "mixed-edited",
    label: "Mixed Human-Edited AI Draft",
    text:
      "Remote work offers substantial benefits for distributed engineering teams, including reduced commute times and broader hiring reach. That said, our own team still blew two whole sprints arguing over timezone handoffs until we banned status meetings before noon and switched to written RFCs.",
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "llm-essay-long",
    label: "Formulaic AI Multi-Paragraph",
    text: [
      "In today's rapidly evolving technological landscape, generative models have transformed how businesses communicate with global audiences. By automating routine drafting tasks, organizations can allocate human creativity toward higher-order strategic initiatives and long-term planning.",
      "Furthermore, maintaining a consistent editorial voice across multiple digital channels requires structured governance and clear quality assurance standards. Organizations that establish transparent review workflows are better positioned to uphold accuracy, build reader trust, and sustain measurable productivity gains.",
      "Ultimately, the successful integration of automated writing tools depends on thoughtful human oversight, domain expertise, and continuous evaluation of real-world outcomes across diverse stakeholder groups.",
    ].join("\n\n"),
  },
  {
    id: "human-feature-long",
    label: "Human Feature Narrative",
    text: [
      "The municipal archive in Leeds keeps forty years of bus timetables in cardboard banana boxes on the third floor, right beside a radiator that clicks loudly every forty seconds. When I asked the archivist why nobody had digitized the 1984 route maps, she laughed and pulled out a folder warped from a leaky skylight.",
      "Half the ink on the express routes had bled into pale violet clouds, yet you could still make out handwritten margin notes from drivers complaining about tight turnarounds at the old textile mill. Those tiny pencil scratches tell you more about how the town actually moved than any transit committee report ever filed.",
      "Spending an afternoon with damp paper slows down your assumptions. Every route change marked a factory closing or a new housing estate, scribbled down in shorthand by someone trying to finish a shift before dark.",
    ].join("\n\n"),
  },
  {
    id: "hybrid-draft-long",
    label: "Mixed Human + AI Draft",
    text: [
      "Urban transit electrification represents a critical milestone in reducing municipal carbon emissions and improving local air quality. Modern battery-electric buses offer lower maintenance overhead, quieter street operation, and predictable overnight depot charging schedules.",
      "On paper the depot math looked spotless, except the contractor forgot that February sleet knocks thirty percent off range when drivers crank the cabin heaters at 5 a.m. Our maintenance chief ended up bolting diesel auxiliary heaters back onto twelve coaches just so the early airport shuttle would make it up Oak Hill.",
      "Consequently, balancing ambitious decarbonization targets with practical operational resilience remains an essential priority for regional transit authorities navigating seasonal weather extremes.",
    ].join("\n\n"),
  },
]);

export const PRACTICAL_PRESETS = Object.freeze({
  submissions: {
    id: "submissions",
    label: "Editorial & Student Queue (8 items)",
    format: "lines",
    content: [
      "In today's interconnected world, fostering a culture of continuous learning is essential for empowering teams to navigate complex challenges effectively.",
      "We tried testing the soil sensor in our backyard planter after Tuesday's hailstorm, and the waterproof casing leaked right around the battery gasket.",
      "Moreover, leveraging data-driven insights enables modern enterprises to optimize resource allocation and deliver personalized customer experiences at scale.",
      "My grandmother still refuses to use a digital kitchen timer because she trusts the whistle of her battered aluminum kettle more than any screen.",
      "Furthermore, it is imperative to recognize that ethical AI governance frameworks play a pivotal role in mitigating algorithmic bias and ensuring accountability.",
      "I missed the lab deadline by twelve minutes because the campus Wi-Fi dropped right as I hit upload on the ZIP archive.",
      "In conclusion, implementing comprehensive sustainability measures yields significant environmental benefits while bolstering long-term corporate resilience.",
      "The plumber showed up forty minutes early, tapped the cast-iron elbow twice with a wrench, and told us the banging was just trapped air.",
    ].join("\n"),
  },
  csvQueue: {
    id: "csvQueue",
    label: "Ragged Submission CSV (6 rows)",
    format: "csv",
    content: [
      "submission_id,author,section,submission_text,reviewer_note",
      'SUB-101,a_patel,Opinion,"In today\'s fast-paced digital era, cultivating resilience is paramount for unlocking sustainable organizational success.",template-heavy',
      'SUB-102,m_chen,FieldNotes,"The ferry deckhand tossed a wet hemp rope over the bollard and yelled that the foghorn relay had tripped again."', // ragged: missing 5th cell
      'SUB-103,s_okafor,Policy,"Pursuant to Section 4(b), the Licensee shall maintain commercially reasonable safeguards with respect to Confidential Information.",legal-boilerplate',
      'SUB-104,j_rivera,DevLog,"Reverted commit 8f3a1c after Safari 18 threw QuotaExceededError during cache hydration on 2 GB devices.",eng-note',
      'SUB-105,k_tanaka,Essay,"Moreover, integrating holistic wellness initiatives fosters employee engagement, boosts morale, and enhances overall workplace productivity.",check-draft',
      'SUB-106,l_dubois,Letters,"If you ever visit the lighthouse in November, bring wool socks and ignore the sign warning about the geese near the gate.",personal',
    ].join("\n"),
  },
  jsonFeed: {
    id: "jsonFeed",
    label: "JSON Audit Batch (5 items)",
    format: "json",
    content: JSON.stringify(
      [
        {
          id: "DOC-01",
          author: "cms-draft",
          text:
            "Artificial intelligence continues to reshape industries by automating repetitive processes and unlocking innovative avenues for strategic value creation.",
        },
        {
          id: "DOC-02",
          author: "reporter-14",
          text:
            "By 6:15 a.m. the bakery alley smelled of burnt cardamom and wet cardboard while delivery vans idled outside the loading dock.",
        },
        {
          id: "DOC-03",
          author: "esl-applicant",
          text:
            "Dear Hiring Committee, I am writing to express my sincere interest in the Research Fellow position. Having completed three years of laboratory investigation, I remain committed to rigorous empirical inquiry.",
        },
        {
          id: "DOC-04",
          author: "ai-summary",
          text:
            "Overall, prioritizing cross-functional collaboration and transparent communication empowers teams to achieve measurable milestones efficiently.",
        },
        {
          id: "DOC-05",
          author: "patch-note",
          text:
            "Moved the canvas resize observer out of the pointermove handler so dragging sliders on narrow Android screens no longer drops frames.",
        },
      ],
      null,
      2,
    ),
  },
});

export const WILD_STRESS_GROUPS = Object.freeze([
  {
    id: "esl-formal-fp",
    title: "1. Formal Legal, Academic & ESL Prose (False-Positive Risk)",
    description:
      "Well-structured human legal boilerplate, formal ESL applications, and clinical abstracts share low burstiness with LLM text — watch for false-positive P(AI) spikes.",
    cases: [
      {
        id: "fp-legal",
        label: "Legal Boilerplate",
        text:
          "Except as otherwise expressly provided herein, neither party shall be liable to the other for any indirect, incidental, consequential, or punitive damages arising out of or relating to this Agreement.",
      },
      {
        id: "fp-esl-letter",
        label: "Formal ESL Cover Letter",
        text:
          "Dear Admissions Committee, I am writing to formally submit my application for the graduate fellowship. Throughout my undergraduate studies, I have cultivated a strong foundation in quantitative methodology and remain deeply committed to contributing meaningfully to your department.",
      },
      {
        id: "fp-clinical",
        label: "Structured Medical Abstract",
        text:
          "Background: Randomized controlled trials assessing ambulatory blood pressure telemetry remain limited in rural cohorts. Methods: We enrolled 312 adult participants across four clinics and measured systolic variance over twelve weeks. Results: Adherence improved significantly without adverse device events.",
      },
    ],
  },
  {
    id: "prompted-casual-fn",
    title: "2. Casual / Imperfect Prompted AI Style (False-Negative Risk)",
    description:
      "When synthetic text mimics casual first-person quirks, contractions, or colloquial fragments, stylometric detectors can drop sharply toward Human.",
    cases: [
      {
        id: "fn-casual-ai",
        label: "Casual Prompted Note",
        text:
          "Honestly I didn't expect the sourdough starter to wake up after sitting in the back of the fridge for two weeks, haha. Looked kinda gray on top so I scraped that off, fed it warm water and rye flour, and boom — doubled by dinner.",
      },
      {
        id: "fn-short-fragment",
        label: "Ultra-Short Snippet (9 words)",
        text: "AI systems transform workflows rapidly across modern enterprises today.",
      },
      {
        id: "fn-conversational-ai",
        label: "Hedged Chatty Reply",
        text:
          "Wait, are you sure the hinge isn't just loose? Mine rattled like crazy last winter till I wedged a tiny piece of cardstock behind the top bracket — total hack, zero tools needed.",
      },
    ],
  },
  {
    id: "formatting-transforms",
    title: "3. Formatting, Markdown & Bullet Perturbations",
    description:
      "Stripping Markdown syntax or flattening bulleted lists alters punctuation density and BPE token boundaries without changing a single claim.",
    cases: [
      {
        id: "fmt-markdown",
        label: "Markdown Bulleted AI",
        text:
          "### Key Takeaways\n- **Scalable Architecture:** Modular components reduce coupling.\n- **Operational Efficiency:** Automated pipelines minimize manual errors.\n- **Strategic Alignment:** Clear metrics foster cross-team accountability.",
      },
      {
        id: "fmt-stripped",
        label: "Same Text Stripped Flat",
        text:
          "Key Takeaways. Scalable Architecture: Modular components reduce coupling. Operational Efficiency: Automated pipelines minimize manual errors. Strategic Alignment: Clear metrics foster cross-team accountability.",
      },
      {
        id: "fmt-all-lower",
        label: "Lowercase No Punctuation",
        text:
          "in todays fast paced digital landscape organizations are increasingly leveraging artificial intelligence to streamline workflows and unlock efficiency",
      },
    ],
  },
  {
    id: "repetition-typo-edge",
    title: "4. Typo Noise & Repetition Loops",
    description:
      "Minor spelling noise can swing BPE subwords away from LLM patterns, whereas degenerate repetition loops shift logits unpredictably.",
    cases: [
      {
        id: "edge-typos",
        label: "LLM Text + Typo Noise",
        text:
          "In tdays fast-paced digtal landscape, organiztions are increasngly leverging artifical intellgence to streamlne workflws and unlck effciency.",
      },
      {
        id: "edge-repeat",
        label: "Repetitive Boilerplate Loop",
        text:
          "It is important to note that clarity matters. It is important to note that clarity matters. It is important to note that clarity matters. It is important to note that clarity matters.",
      },
      {
        id: "edge-human-clean",
        label: "Clean Human Baseline",
        text:
          "Our neighbor borrowed the post-hole digger in April and returned it in October with fresh yellow paint on the handles and a jar of pickled green tomatoes.",
      },
    ],
  },
]);

export const REGISTER_LABELS = Object.freeze([
  "Formal Academic / Technical",
  "Formulaic Corporate / Marketing",
  "Legal / Policy Boilerplate",
  "Casual Conversational",
  "Narrative / Personal Journalism",
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "mm-llm-corp",
    label: "Formulaic LLM Corporate",
    text:
      "In today's dynamic business environment, leveraging AI-driven synergies empowers organizations to foster innovation, streamline cross-functional workflows, and achieve sustainable long-term growth.",
  },
  {
    id: "mm-esl-formal",
    label: "Human ESL Formal Letter",
    text:
      "Dear Selection Committee, I am honored to submit my application for the postdoctoral research fellowship. During my doctoral training, I designed reproducible field protocols and published four peer-reviewed datasets.",
  },
  {
    id: "mm-legal-clause",
    label: "Human Legal Boilerplate",
    text:
      "Notwithstanding anything to the contrary contained herein, the indemnification obligations set forth in Section 8 shall survive expiration or earlier termination of this Master Services Agreement for a period of twenty-four months.",
  },
  {
    id: "mm-casual-note",
    label: "Casual Conversational",
    text:
      "Forgot my umbrella on the train again, so I sprinted three blocks in a neon poncho I bought from a vending machine outside the station.",
  },
  {
    id: "mm-journalism",
    label: "Field Reporting Narrative",
    text:
      "At dawn, harbor pilots climbed the swaying rope ladder off Felixstowe while container cranes stacked bright orange boxes against a bruised Atlantic sky.",
  },
]);

function clampProb(p) {
  const n = Number(p);
  if (!Number.isFinite(n)) return 0;
  return Math.min(Math.max(n, 0), 1);
}

function logit(p) {
  const c = Math.min(Math.max(p, 1e-6), 1 - 1e-6);
  return Math.log(c / (1 - c));
}

/**
 * Normalize transformers.js text-classification output ({ top_k: 2 }) into canonical
 * { human, ai } probabilities, AI margin, log-odds, Shannon entropy (0–1 bit), and real nanCount.
 */
export function normalizeScores(rawRows) {
  const arr = Array.isArray(rawRows) ? rawRows : rawRows ? [rawRows] : [];
  const byLabel = { human: 0, ai: 0 };
  let nanCount = 0;

  for (const row of arr) {
    if (!row || typeof row !== "object") continue;
    const rawNum = Number(row.score);
    if (!Number.isFinite(rawNum)) {
      nanCount += 1;
    }
    const label = String(row.label ?? "").trim().toLowerCase();
    const mappedLabel = label === "label_0" || label === "0"
      ? "human"
      : label === "label_1" || label === "1"
      ? "ai"
      : label;
    if (mappedLabel in byLabel) {
      byLabel[mappedLabel] = clampProb(rawNum);
    }
  }

  // If only one class was returned (e.g., top_k: 1 fallback), fill complement cleanly when finite.
  if (arr.length === 1 && nanCount === 0) {
    if (byLabel.ai > 0 && byLabel.human === 0) byLabel.human = clampProb(1 - byLabel.ai);
    else if (byLabel.human > 0 && byLabel.ai === 0) byLabel.ai = clampProb(1 - byLabel.human);
  }

  let topLabel = "human";
  let topScore = -1;
  for (const k of LABEL_ORDER) {
    if (byLabel[k] > topScore) {
      topScore = byLabel[k];
      topLabel = k;
    }
  }
  if (topScore < 0) topScore = 0;

  const sum = byLabel.human + byLabel.ai;
  let entropyBits = 0;
  if (sum > 0) {
    for (const k of LABEL_ORDER) {
      const p = byLabel[k] / sum;
      if (p > 1e-12) entropyBits -= p * Math.log2(p);
    }
  }
  const normalizedEntropy = entropyBits; // Binary log2(2) === 1.0
  const aiMargin = byLabel.ai - byLabel.human;
  const logOddsAi = logit(byLabel.ai) - logit(byLabel.human);

  return {
    byLabel,
    nanCount,
    topLabel,
    topScore,
    aiMargin,
    logOddsAi,
    entropyBits,
    normalizedEntropy,
  };
}

/**
 * Compute lightweight stylometric telemetry (word count, sentence burstiness CV,
 * lexical diversity TTR, and punctuation density) purely on the prose string.
 */
export function computeStylometricStats(text) {
  const src = String(text ?? "").trim();
  if (!src) {
    return {
      charCount: 0,
      wordCount: 0,
      sentenceCount: 0,
      avgSentenceWords: 0,
      sentenceLengthStdDev: 0,
      burstinessCV: 0,
      lexicalDiversityTTR: 0,
      meanWordLength: 0,
      punctuationDensity: 0,
    };
  }

  const words = src.match(/[\p{L}\p{N}'’-]+/gu) || [];
  const wordCount = words.length;
  const lowerWords = words.map((w) => w.toLowerCase());
  const uniqueWords = new Set(lowerWords);
  const lexicalDiversityTTR = wordCount > 0 ? uniqueWords.size / wordCount : 0;
  const meanWordLength = wordCount > 0 ? words.reduce((s, w) => s + w.length, 0) / wordCount : 0;

  const sentences = src
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.trim())
    .filter(Boolean);
  const sentenceWordCounts = sentences.map((s) => (s.match(/[\p{L}\p{N}'’-]+/gu) || []).length);
  const sentenceCount = sentenceWordCounts.length;
  const avgSentenceWords = sentenceCount > 0
    ? sentenceWordCounts.reduce((a, b) => a + b, 0) / sentenceCount
    : 0;

  let variance = 0;
  if (sentenceCount > 1) {
    variance = sentenceWordCounts.reduce((acc, len) => acc + (len - avgSentenceWords) ** 2, 0) /
      sentenceCount;
  }
  const sentenceLengthStdDev = Math.sqrt(variance);
  const burstinessCV = avgSentenceWords > 0 ? sentenceLengthStdDev / avgSentenceWords : 0;
  const punctMatches = src.match(/[.,;:!?—–\-()\[\]"'“”‘’]/g) || [];
  const punctuationDensity = src.length > 0 ? punctMatches.length / src.length : 0;

  return {
    charCount: src.length,
    wordCount,
    sentenceCount,
    avgSentenceWords,
    sentenceLengthStdDev,
    burstinessCV,
    lexicalDiversityTTR,
    meanWordLength,
    punctuationDensity,
  };
}

/**
 * Split input into whitespace word tokens while preserving spans for prefix scaling.
 */
export function tokenizeWords(text) {
  return String(text ?? "").match(/\S+/g) || [];
}

/**
 * Build cumulative word-prefix samples (default: 16 -> 32 -> 64 -> 128 -> 256 -> full)
 * to calibrate detector confidence and Shannon entropy as context length grows.
 */
export function buildPrefixScalingSteps(text, wordCounts = [16, 32, 64, 128, 256]) {
  const words = tokenizeWords(text);
  if (!words.length) return [];

  const steps = [];
  const seenCounts = new Set();
  for (const target of wordCounts) {
    const n = Math.min(words.length, Math.max(1, Math.floor(target)));
    if (seenCounts.has(n)) continue;
    seenCounts.add(n);
    const slice = words.slice(0, n).join(" ");
    steps.push({
      stepIndex: steps.length + 1,
      wordCount: n,
      charCount: slice.length,
      isFullText: n === words.length,
      label: n === words.length ? `${n}w (full)` : `${n}w`,
      text: slice,
    });
  }

  if (!seenCounts.has(words.length)) {
    const full = words.join(" ");
    steps.push({
      stepIndex: steps.length + 1,
      wordCount: words.length,
      charCount: full.length,
      isFullText: true,
      label: `${words.length}w (full)`,
      text: full,
    });
  }

  return steps;
}

/**
 * Build paragraph chunks (when >= 2 paragraphs exist) OR overlapping sliding word windows
 * so longer multi-paragraph submissions can be inspected section by section.
 */
export function buildSlidingParagraphChunks(
  text,
  { windowWords = 80, strideWords = 40, maxChunks = 16 } = {},
) {
  const src = String(text ?? "").trim();
  if (!src) return [];

  const paragraphs = src
    .split(/\n\s*\n+/)
    .map((p) => p.trim())
    .filter(Boolean);

  if (paragraphs.length >= 2) {
    return paragraphs.slice(0, maxChunks).map((p, idx) => ({
      index: idx + 1,
      mode: "paragraph",
      label: `Paragraph ${idx + 1}`,
      wordCount: tokenizeWords(p).length,
      charCount: p.length,
      text: p,
    }));
  }

  const words = tokenizeWords(src);
  if (words.length <= windowWords) {
    return [
      {
        index: 1,
        mode: "window",
        label: `Window 1 (words 1–${words.length})`,
        wordCount: words.length,
        charCount: src.length,
        text: src,
      },
    ];
  }

  const step = Math.max(10, Math.floor(strideWords));
  const win = Math.max(20, Math.floor(windowWords));
  const chunks = [];
  for (let start = 0; start < words.length && chunks.length < maxChunks; start += step) {
    const end = Math.min(words.length, start + win);
    const slice = words.slice(start, end).join(" ");
    chunks.push({
      index: chunks.length + 1,
      mode: "window",
      label: `Window ${chunks.length + 1} (words ${start + 1}–${end})`,
      wordCount: end - start,
      charCount: slice.length,
      text: slice,
    });
    if (end >= words.length) break;
  }
  return chunks;
}

/**
 * Non-punitive 3-band triage classifier based on P(AI) and user-tunable thresholds.
 */
export function classifyTriageBand(
  aiProb,
  { reviewThreshold = 0.65, flagThreshold = 0.85 } = {},
) {
  const p = clampProb(aiProb);
  const lowCut = Math.min(0.95, Math.max(0.05, Number(reviewThreshold) || 0.65));
  const highCut = Math.min(0.99, Math.max(lowCut, Number(flagThreshold) || 0.85));

  if (p >= highCut) {
    return {
      band: "review-high",
      label: "High-Confidence AI Signal (Human Review)",
      shortLabel: "Human Review",
      badgeClass: "bad",
      reviewThreshold: lowCut,
      flagThreshold: highCut,
    };
  }
  if (p >= lowCut) {
    return {
      band: "review-mid",
      label: "Uncertain / Mixed Signal (Check Draft History)",
      shortLabel: "Check History",
      badgeClass: "warn",
      reviewThreshold: lowCut,
      flagThreshold: highCut,
    };
  }
  return {
    band: "pass",
    label: "Low AI Signal (Auto-Pass)",
    shortLabel: "Auto-Pass",
    badgeClass: "good",
    reviewThreshold: lowCut,
    flagThreshold: highCut,
  };
}

/**
 * Summarize a batch of scored submissions across the 3 triage bands and uncertainty stats.
 */
export function summarizeBatchTriage(
  rows,
  { reviewThreshold = 0.65, flagThreshold = 0.85 } = {},
) {
  const list = Array.isArray(rows) ? rows : [];
  let passCount = 0;
  let midReviewCount = 0;
  let highReviewCount = 0;
  let aiSum = 0;
  let entropySum = 0;
  let totalNanCount = 0;

  for (const r of list) {
    const pAi = Number(r?.byLabel?.ai ?? 0);
    const band = classifyTriageBand(pAi, { reviewThreshold, flagThreshold });
    if (band.band === "review-high") highReviewCount += 1;
    else if (band.band === "review-mid") midReviewCount += 1;
    else passCount += 1;
    aiSum += pAi;
    entropySum += Number(r?.entropyBits ?? 0);
    totalNanCount += Number(r?.nanCount ?? 0);
  }

  const count = list.length;
  return {
    count,
    passCount,
    midReviewCount,
    highReviewCount,
    meanAiProb: count > 0 ? aiSum / count : 0,
    meanEntropyBits: count > 0 ? entropySum / count : 0,
    totalNanCount,
  };
}

/**
 * Full RFC 4180 CSV parser supporting quoted fields, embedded commas/newlines, and "" escapes.
 */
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

  if (inQuotes) {
    throw new Error("Malformed CSV: unterminated quoted field.");
  }

  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }

  return rows.filter((r) => r.some((cell) => cell.trim() !== ""));
}

/**
 * Pad/truncate a ragged CSV row to exact column width.
 */
export function normalizeCsvRow(row, width) {
  const out = [];
  for (let i = 0; i < width; i++) {
    out.push(String(row?.[i] ?? ""));
  }
  return out;
}

/**
 * Inspect a CSV string for headers, normalized ragged-safe rows, and auto-detected text column.
 */
export function inspectCsvTable(text) {
  const rawRows = parseCsvRows(text);
  if (rawRows.length < 2) {
    throw new Error("CSV must contain a header row and at least 1 data row.");
  }
  const width = rawRows.reduce((max, r) => Math.max(max, r.length), 0);
  const headers = normalizeCsvRow(rawRows[0], width).map((h, i) => h.trim() || `col_${i + 1}`);
  const rows = rawRows.slice(1).map((r) => normalizeCsvRow(r, width));

  let suggestedColIndex = 0;
  let bestScore = -1;
  const preferredHeaderRe =
    /\b(submission_text|submission|essay|prose|draft|text|body|content|paragraph|excerpt|article|response)\b/i;

  for (let c = 0; c < width; c++) {
    const headerBonus = preferredHeaderRe.test(headers[c]) ? 1000 : 0;
    const avgLen = rows.reduce((sum, r) => sum + String(r[c] || "").trim().length, 0) /
      Math.max(1, rows.length);
    const score = headerBonus + avgLen;
    if (score > bestScore) {
      bestScore = score;
      suggestedColIndex = c;
    }
  }

  return { headers, rows, suggestedColIndex };
}

/**
 * Parse lines, RFC 4180 CSV (with ragged-row safety & column picker), or JSON array into batch items.
 */
export function parseBatchInput(
  rawText,
  format = "lines",
  { textColIndex = null, maxRows = MAX_BATCH_ROWS } = {},
) {
  const src = String(rawText ?? "").trim();
  if (!src) {
    throw new Error("Submission queue is empty.");
  }

  if (format === "csv") {
    const table = inspectCsvTable(src);
    const colIdx =
      Number.isInteger(textColIndex) && textColIndex >= 0 && textColIndex < table.headers.length
        ? textColIndex
        : table.suggestedColIndex;

    const items = [];
    for (let r = 0; r < table.rows.length; r++) {
      const text = String(table.rows[r][colIdx] ?? "").trim();
      if (!text) continue;
      const metaParts = [];
      for (let c = 0; c < table.headers.length; c++) {
        if (c === colIdx) continue;
        const val = String(table.rows[r][c] ?? "").trim();
        if (val) metaParts.push(`${table.headers[c]}: ${val}`);
      }
      items.push({
        rowNumber: items.length + 1,
        sourceLabel: metaParts.slice(0, 2).join(" · ") || `Row ${r + 1}`,
        text,
      });
      if (items.length >= maxRows) break;
    }
    if (!items.length) {
      throw new Error(
        `Selected CSV column "${table.headers[colIdx]}" has no non-empty text cells.`,
      );
    }
    return {
      format: "csv",
      csvHeaders: table.headers,
      selectedColIndex: colIdx,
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
      : Array.isArray(parsed?.items)
      ? parsed.items
      : Array.isArray(parsed?.submissions)
      ? parsed.submissions
      : null;
    if (!list || !list.length) {
      throw new Error(
        "JSON must be a non-empty array (or { records / items / submissions } array).",
      );
    }

    const items = [];
    for (let i = 0; i < list.length; i++) {
      const entry = list[i];
      let text = "";
      let sourceLabel = `Submission ${i + 1}`;
      if (typeof entry === "string") {
        text = entry.trim();
      } else if (entry && typeof entry === "object") {
        const candidate = entry.submission_text ??
          entry.text ??
          entry.essay ??
          entry.prose ??
          entry.body ??
          entry.content ??
          entry.draft ??
          "";
        text = String(candidate).trim();
        if (!text) {
          const firstStr = Object.values(entry).find((v) => typeof v === "string" && v.trim());
          text = firstStr ? firstStr.trim() : JSON.stringify(entry);
        }
        const labelParts = [entry.id, entry.author, entry.section, entry.source]
          .filter((v) => v != null && String(v).trim() !== "")
          .map(String);
        if (labelParts.length) sourceLabel = labelParts.slice(0, 2).join(" · ");
      }
      if (!text) continue;
      items.push({ rowNumber: items.length + 1, sourceLabel, text });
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
    throw new Error("No non-empty submissions found.");
  }
  return {
    format: "lines",
    csvHeaders: null,
    selectedColIndex: null,
    items: lines.map((text, idx) => ({
      rowNumber: idx + 1,
      sourceLabel: `Submission ${idx + 1}`,
      text,
    })),
  };
}

/**
 * Formula-safe RFC 4180 CSV cell encoder: neutralizes leading = + - @ \t \r (even after whitespace)
 * to prevent spreadsheet CSV/DDE formula injection (OWASP).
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
 * Format rows with explicit column headers (emits explicit header row even when rows.length === 0).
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
 * Format a clean Markdown triage audit report for editorial/educator review workflows.
 */
export function formatTriageMarkdownReport(
  summary,
  rows,
  { reviewThreshold = 0.65, flagThreshold = 0.85 } = {},
) {
  const lines = [
    "# TMR AI-Text Detector — Corpus Triage Report",
    "",
    `- **Upstream model:** \`${UPSTREAM_MODEL_ID}\` (ONNX: \`${ONNX_MODEL_ID}\`, \`${WASM_DTYPE}\` WASM, \`${MODEL_LICENSE}\`)`,
    `- **Triage thresholds:** Check Draft History >= ${
      (reviewThreshold * 100).toFixed(0)
    }% P(AI) · Human Review >= ${(flagThreshold * 100).toFixed(0)}% P(AI)`,
    `- **Submissions scored:** ${summary?.count ?? 0} (${summary?.passCount ?? 0} Auto-Pass · ${
      summary?.midReviewCount ?? 0
    } Check History · ${summary?.highReviewCount ?? 0} Human Review)`,
    `- **Mean P(AI):** ${((summary?.meanAiProb ?? 0) * 100).toFixed(1)}% · **Mean Entropy:** ${
      (summary?.meanEntropyBits ?? 0).toFixed(3)
    } bits · **NaN count:** ${summary?.totalNanCount ?? 0}`,
    "",
    "> **Caveat:** Automated detector scores are probabilistic stylometry only — never standalone proof of authorship or misconduct.",
    "",
    "| # | Source | Triage Band | P(AI) | P(Human) | Words | Excerpt |",
    "| ---: | --- | --- | ---: | ---: | ---: | --- |",
  ];

  for (const r of rows || []) {
    const excerpt = String(r.text || "")
      .replace(/\|/g, "\\|")
      .replace(/\s+/g, " ")
      .slice(0, 96);
    const band = classifyTriageBand(r.aiProb ?? r.byLabel?.ai ?? 0, {
      reviewThreshold,
      flagThreshold,
    });
    lines.push(
      `| ${r.rowNumber} | ${
        String(r.sourceLabel || "").replace(/\|/g, "\\|")
      } | ${band.shortLabel} | ${((r.aiProb ?? r.byLabel?.ai ?? 0) * 100).toFixed(1)}% | ${
        ((r.humanProb ?? r.byLabel?.human ?? 0) * 100).toFixed(1)
      }% | ${r.wordCount ?? 0} | ${excerpt} |`,
    );
  }
  return `${lines.join("\n")}\n`;
}

/**
 * Deterministic adversarial text perturbations for Wild Stress Lab sandbox.
 */
export function applyTextPerturbation(text, mode = "original") {
  const src = String(text ?? "");
  if (!src.trim() || mode === "original") return src;

  if (mode === "strip-markdown") {
    return src
      .replace(/^#{1,6}\s+/gm, "")
      .replace(/^\s*[-*+]\s+/gm, "")
      .replace(/^\s*\d+\.\s+/gm, "")
      .replace(/[*_`~]/g, "")
      .replace(/\n{2,}/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  if (mode === "flatten-bullets") {
    return src
      .replace(/^\s*[-*•]\s*/gm, "")
      .split(/\r?\n+/)
      .map((s) => s.trim())
      .filter(Boolean)
      .join(" ");
  }

  if (mode === "lowercase-no-punct") {
    return src
      .toLowerCase()
      .replace(/[.,;:!?—–\-()\[\]"'“”‘’#*`]/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  if (mode === "inject-typos") {
    let idx = 0;
    return src.replace(/\b([A-Za-z]{6,})\b/g, (word) => {
      idx += 1;
      if (idx % 3 !== 1) return word;
      const mid = Math.floor(word.length / 2);
      return word.slice(0, mid - 1) + word[mid] + word[mid - 1] + word.slice(mid + 1);
    });
  }

  if (mode === "repetition-loop") {
    const clean = src.trim();
    const tail = "It is important to note that clarity matters.";
    return `${clean} ${tail} ${tail} ${tail}`;
  }

  return src;
}

/**
 * Map raw NLI 3-way probabilities dynamically from live `res.classNames` order
 * (Xenova/nli-deberta-v3-xsmall emits ["contradiction", "entailment", "neutral"]).
 */
export function mapNliClassProbabilities(nliRows, classNames) {
  const names = (
    Array.isArray(classNames) && classNames.length
      ? classNames
      : ["contradiction", "neutral", "entailment"]
  ).map((n) => String(n ?? "").trim().toLowerCase());

  const idxOf = (target, fallback) => {
    const exact = names.findIndex((n) => n === target);
    if (exact >= 0) return exact;
    const prefix = names.findIndex((n) => n.startsWith(target.slice(0, 4)));
    return prefix >= 0 ? prefix : fallback;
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
 * Combine Stage 1 (TMR AI-Text Detector) + Stage 2 (DeBERTa-v3 Zero-Shot Register NLI)
 * to separate stylistic formality/register from synthetic likelihood.
 */
export function buildProvenanceRegisterDiagnosis(detectorNorm, stage2Scored) {
  const aiProb = Number(detectorNorm?.byLabel?.ai ?? 0);
  const humanProb = Number(detectorNorm?.byLabel?.human ?? 0);
  const topLabel = detectorNorm?.topLabel || "human";
  const topReg = Array.isArray(stage2Scored) && stage2Scored.length
    ? stage2Scored[0]
    : { label: "Formal Academic / Technical", score: 0 };

  const regName = String(topReg.label || "Formal Academic / Technical");
  const isFormalTrap = /legal|boilerplate|academic|technical|policy/i.test(regName);
  const isFormulaicCorp = /corporate|marketing|formulaic/i.test(regName);

  let riskLevel = "good";
  let headline = "";
  let guidance = "";

  if (aiProb >= 0.7 && isFormalTrap) {
    riskLevel = "warn";
    headline = `Elevated False-Positive Risk: High AI Signal (${
      (aiProb * 100).toFixed(1)
    }%) in ${regName}`;
    guidance =
      "Formal legal, policy, and academic prose naturally exhibits low sentence burstiness and standardized phrasing — verify draft history rather than trusting detector confidence alone.";
  } else if (aiProb >= 0.7 && isFormulaicCorp) {
    riskLevel = "bad";
    headline = `Strong Synthetic Stylometry (${(aiProb * 100).toFixed(1)}%) × ${regName}`;
    guidance =
      "Both the RoBERTa RAID classifier and zero-shot register NLI converge on formulaic transition-heavy prose; route for editorial provenance review.";
  } else if (aiProb >= 0.5) {
    riskLevel = "warn";
    headline = `Borderline / Mixed AI Signal (${(aiProb * 100).toFixed(1)}%) × ${regName}`;
    guidance =
      "Scores sit near the decision boundary — check sentence-by-sentence length calibration or inspect whether light copy-editing mixed registers.";
  } else {
    riskLevel = "good";
    headline = `Low Synthetic Signal (${(humanProb * 100).toFixed(1)}% Human) × ${regName}`;
    guidance =
      "Stylometric burstiness and register align with organic authorship; note that casually prompted synthetic text can still score low.";
  }

  return {
    topLabel,
    aiProb,
    humanProb,
    registerLabel: regName,
    registerScore: Number(topReg.score ?? 0),
    riskLevel,
    headline,
    guidance,
  };
}

/**
 * Format a [-1, +1] AI margin delta in percentage points without "-0.0" or "+-0.0" artifacts.
 */
export function formatSignedPts(val) {
  const pts = Number(val ?? 0) * 100;
  const clean = !Number.isFinite(pts) || Math.abs(pts) < 0.05 ? 0 : pts;
  return `${clean > 0 ? "+" : ""}${clean.toFixed(1)} pts`;
}
