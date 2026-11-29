// Pure, browser-free domain logic, grounded HF metadata, XSum extreme-compression & novel n-gram
// abstractiveness metrics, ROUGE-1/2 overlap, hallucinated-entity & numeric-claim detector,
// RFC 4180 ragged-safe CSV + JSON + Markdown batch parsers/exports with OWASP formula neutralization,
// and Stage 2 DeBERTa-v3 NLI factual-consistency helpers for sshleifer/distilbart-xsum-12-6
// (Xenova/distilbart-xsum-12-6 ONNX, 362.32 MB q8 WASM).

export const UPSTREAM_MODEL_ID = "sshleifer/distilbart-xsum-12-6";
export const ONNX_MODEL_ID = "Xenova/distilbart-xsum-12-6";
export const TEACHER_MODEL_ID = "facebook/bart-large-xsum";
export const MODEL_LICENSE = "Apache-2.0";
export const PIPELINE_TASK = "summarization";
export const ARCH_NAME = "BartForConditionalGeneration";
export const MODEL_TYPE = "bart";

export const ENCODER_LAYERS = 12;
export const DECODER_LAYERS = 6;
export const D_MODEL = 1024;
export const ATTENTION_HEADS = 16;
export const FFN_DIM = 4096;
export const VOCAB_SIZE = 50_264;
export const MAX_POSITION_EMBEDDINGS = 1024;
export const MAX_BATCH_ROWS = 40;

// Exact defaults verified from Xenova/distilbart-xsum-12-6/config.json and generation_config.json.
export const DEFAULT_GENERATION_CONFIG = Object.freeze({
  min_length: 11,
  max_length: 62,
  length_penalty: 0.5,
  num_beams: 6,
  no_repeat_ngram_size: 3,
  early_stopping: true,
  bos_token_id: 0,
  pad_token_id: 1,
  eos_token_id: 2,
  decoder_start_token_id: 2,
  forced_eos_token_id: 2,
});

// Exact q8 WASM bytes from Xenova/distilbart-xsum-12-6 (?blobs=true):
//   onnx/encoder_model_quantized.onnx        205,100,092 B
//   onnx/decoder_model_merged_quantized.onnx 155,102,167 B
//   tokenizer.json                             2,108,614 B
//   config + generation + tokenizer_config + special_tokens_map = 4,267 B
export const WASM_DTYPE = "q8";
export const WASM_ONNX_BYTES = 360_202_259;
export const WASM_SIZE_BYTES = 362_315_140;
export const WASM_SIZE_MB = 362.32;

// Stage 2 reused DeBERTa-v3 NLI factual-consistency auditor (../zero-shot-text/worker.js).
export const STAGE2_MODEL_ID = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_UPSTREAM_ID = "cross-encoder/nli-deberta-v3-xsmall";
export const STAGE2_DTYPE = "q8";
export const STAGE2_ONNX_BYTES = 87_246_587;
export const STAGE2_SIZE_BYTES = 98_369_349;
export const STAGE2_SIZE_MB = 87.25;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_SIZE_MB = 449.57;

// Published empirical benchmark reference for XSum vs CNN/DailyMail (Narayan et al. / BART).
export const DATASET_STYLE_BASELINES = Object.freeze({
  xsumNovelBigramPct: 35.76,
  cnnDmNovelBigramPct: 16.0,
  xsumAvgSentences: 1,
  cnnDmAvgSentences: 3.7,
});

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "Byte-Level BPE Tokenizer",
    detail:
      "50,264-token RoBERTa/BART BPE vocabulary (max_position_embeddings: 1,024, prefix space).",
  },
  {
    label: "12-Layer BART Encoder",
    detail:
      "Full 12-layer bidirectional Transformer preserved from bart-large-xsum (205.10 MB q8 ONNX).",
  },
  {
    label: "6-Layer Distilled Decoder",
    detail:
      "Halved 6-layer causal cross-attention decoder (155.10 MB merged q8 ONNX, length_penalty: 0.5).",
  },
  {
    label: "1-Sentence XSum Headline",
    detail:
      "Tuned for extreme single-sentence BBC-style synthesis (min_length: 11, max_length: 62).",
  },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "eiffel",
    label: "Landmark · Eiffel Tower",
    text:
      "The tower is 324 metres (1,063 ft) tall, about the same height as an 81-storey building, and the tallest structure in Paris. Its base is square, measuring 125 metres (410 ft) on each side. During its construction, the Eiffel Tower surpassed the Washington Monument to become the tallest man-made structure in the world, a title it held for 41 years until the Chrysler Building in New York City was finished in 1930. It was the first structure to reach a height of 300 metres. Due to the addition of a broadcasting aerial at the top of the tower in 1957, it is now taller than the Chrysler Building by 5.2 metres (17 ft). Excluding transmitters, the Eiffel Tower is the second tallest free-standing structure in France after the Millau Viaduct.",
  },
  {
    id: "climate-policy",
    label: "Policy · Zero-Emission Vans",
    text:
      "Transport ministers from twelve European cities announced on Tuesday that diesel delivery vans will be banned from historic central districts starting in January 2028, while offering EUR 15,000 grants to small logistics operators that switch to electric cargo bikes or zero-emission light vans. Local chamber of commerce leaders welcomed the transition fund but warned that charging depots near wholesale markets must be expanded before next winter.",
  },
  {
    id: "marine-science",
    label: "Science · Deep-Sea Coral",
    text:
      "Marine biologists mapping a submerged volcanic ridge off the Azores documented a previously uncharted cold-water coral reef spanning eleven kilometres at depths below 900 metres. Using autonomous underwater gliders rather than bottom-trawled cameras, the expedition team recorded dense sponge gardens sheltering juvenile redfish and recommended immediate maritime protection before deep-sea cable routing begins.",
  },
  {
    id: "grid-battery",
    label: "Energy · Grid Storage",
    text:
      "Regional grid operators in northern Scotland commissioned a 300-megawatt sodium-ion battery installation next to an offshore wind substation on Thursday, allowing surplus overnight generation to power roughly 180,000 homes during evening peak hours. Engineers noted that the salt-based chemistry avoids lithium supply bottlenecks and tolerates cold coastal winters with minimal thermal conditioning.",
  },
  {
    id: "rail-update",
    label: "Transit · Sleeper Upgrade",
    text:
      "Engineers completed a six-month signalling overhaul along the Highland coastal line ahead of schedule, allowing overnight sleeper services to resume full seven-day operations starting next Monday. Ticket revenue dropped fourteen percent during the weekend bus-replacement window, though passenger groups praised the quieter welded track and step-free station platforms.",
  },
  {
    id: "library-budget",
    label: "Civic · Public Libraries",
    text:
      "City councillors approved a four-year digital lending agreement on Wednesday that keeps twenty-two neighbourhood branch libraries open until 8pm on weekdays while adding Saturday repair cafes and free tool-borrowing lockers. Community librarians had warned in January that proposed evening closures would disproportionately cut internet access for jobseekers and older residents.",
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "lead-trap",
    label: "Buried Lede · Museum Repatriation",
    text:
      "Rain forced thousands of visitors indoors during the opening weekend of the City Civic Festival, with queues stretching two blocks down Market Street. Inside the main gallery, however, the event was overshadowed by a surprise announcement from the Board of Trustees: seventeen bronze reliefs acquired in 1894 will be permanently returned to their country of origin by November, ending a forty-year diplomatic dispute.",
  },
  {
    id: "multi-clause",
    label: "Multi-Clause · Port Strike",
    text:
      "Container cranes stood idle at Rotterdam's southern terminal for a third consecutive morning while union delegates and port logistics executives met behind closed doors. By late afternoon, mediators unveiled a compromise adding a nine percent safety allowance for night-shift crane operators alongside automated scheduling safeguards, averting a wider European supply bottleneck.",
  },
  {
    id: "scientific-caveat",
    label: "Science · Exoplanet Vapor",
    text:
      "Astronomers analyzing infrared spectra from a small rocky exoplanet forty light-years away detected clear signatures of water vapor mixed with sulfur compounds. Although media reports quickly speculated about habitable oceans, lead researchers stressed that surface pressures likely exceed three hundred atmospheres, making liquid water unstable and pointing instead to active volcanic outgassing.",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze({
  newsCsv: {
    id: "newsCsv",
    label: "Newsroom Wire CSV (6 rows)",
    format: "csv",
    content: [
      "id,desk,article",
      'wire-01,Science,"Marine biologists mapping a submerged volcanic ridge off the Azores documented a previously uncharted cold-water coral reef spanning eleven kilometres at depths below 900 metres. Using autonomous underwater gliders, the team recorded dense sponge gardens sheltering juvenile redfish and recommended immediate protection."',
      'wire-02,Policy,"Transport ministers from twelve European cities announced that diesel delivery vans will be banned from historic central districts starting in January 2028, while offering EUR 15,000 grants to logistics operators switching to electric cargo bikes or zero-emission light vans."',
      'wire-03,Energy,"Grid operators in northern Scotland commissioned a 300-megawatt sodium-ion battery next to an offshore wind substation, allowing surplus overnight wind generation to power 180,000 homes during evening peaks without lithium supply bottlenecks."',
      'wire-04,Civic,"City councillors approved a four-year agreement keeping twenty-two neighbourhood libraries open until 8pm on weekdays while adding Saturday repair cafes and free tool-borrowing lockers for local residents."',
      'wire-05,Transit,"Engineers finished a six-month signalling overhaul along the Highland coastal line ahead of schedule, allowing overnight sleeper trains to resume full seven-day operations next Monday with step-free platforms."',
      'wire-06,Tech,"A municipal hospital consortium replaced legacy fax referrals with an open-source offline triage desk running inside clinicians browsers, cutting intake delays from four hours to under twenty minutes without transmitting patient notes."',
    ].join("\n"),
  },
  briefDeckJson: {
    id: "briefDeckJson",
    label: "Executive Brief Deck JSON (4 items)",
    format: "json",
    content: JSON.stringify(
      [
        {
          id: "Q3-OPS",
          desk: "Operations",
          text:
            "Warehouse automation in Leeds reduced picking errors by 38 percent during Q3, though cold-chain packaging costs climbed 11 percent following stricter summer insulation rules. Logistics directors plan to renegotiate regional carrier fuel surcharges before peak November shipping.",
        },
        {
          id: "SEC-09",
          desk: "Security",
          text:
            "Security engineers rotated 1,400 legacy service tokens after an internal audit uncovered an unencrypted staging snapshot inside a retired backup bucket. No customer data resided in the staging environment, and hardware-backed passkeys are now mandatory across all production deploy pipelines.",
        },
        {
          id: "RND-14",
          desk: "Research",
          text:
            "Hardware prototyping for the solar acoustic buoy passed thirty-day North Sea salt-spray endurance testing, keeping telemetry packets intact even under four-metre swells. Final firmware power-gating trims idle draw to 18 milliwatts.",
        },
        {
          id: "FIN-22",
          desk: "Finance",
          text:
            "Municipal bond yields eased twelve basis points after regional tax receipts beat autumn forecasts by EUR 42 million, allowing the transit authority to refinance two bridge construction loans without raising commuter fares.",
        },
      ],
      null,
      2,
    ),
  },
  markdownLines: {
    id: "markdownLines",
    label: "Briefing Lines (.txt / .md)",
    format: "lines",
    content: [
      "Farmers across East Anglia harvested winter wheat two weeks earlier than normal after an unusually dry spring, though agronomy advisers reported smaller grain weights on sandy soils lacking irrigation.",
      "Archaeologists excavating beneath a medieval market square in York uncovered a remarkably intact Roman timber water pipe alongside bronze coins minted during the third century.",
      "Independent bookshops in Manchester reported a nineteen percent jump in Saturday footfall after launching a shared neighborhood loyalty card redeemable at thirty-four local venues.",
    ].join("\n\n"),
  },
});

export const WILD_PROBES = Object.freeze([
  {
    id: "bbc-entity-prior",
    label: "1. BBC Entity Hallucination Trap",
    category: "Intrinsic Prior",
    hypothesis:
      "XSum was trained on BBC News headlines where first names or UK institutions frequently appear in summaries even when omitted from the body — watch for invented names or places.",
    text:
      "The prime minister announced an emergency review of coastal flood defences following three days of heavy storms that submerged farmland and disrupted rail services across eastern counties, promising initial engineering funds by April.",
  },
  {
    id: "negation-flip",
    label: "2. Negation Flip Probe",
    category: "Negation",
    hypothesis:
      "Aggressive 1-sentence compression can drop 'NOT' or 'did not' qualifiers when compressing a rumor rebuttal into a snappy headline.",
    text:
      "Contrary to rumors circulating online, Meridian Rail did NOT cancel its overnight sleeper service between Bristol and Edinburgh, nor did it raise off-peak ticket fares. All night trains continue running on their regular schedule during weekend signal work.",
  },
  {
    id: "numeric-hallucination",
    label: "3. Numeric Figure Shift",
    category: "Numeric Grounding",
    hypothesis:
      "Combining multiple exact counts (142 callouts, 38 paddleboarders, 19 boats, £240,000) into one sentence risks conflating or altering figures.",
    text:
      "Coastal Rescue volunteers completed 142 offshore callouts across Cornwall during 2025, assisting 38 stranded paddleboarders and 19 small fishing vessels without a single fatality. Funding for two new rigid inflatable boats came from a £240,000 community endowment.",
  },
  {
    id: "satire-lead",
    label: "4. Satire / Irony Lead",
    category: "Tone & Pragmatics",
    hypothesis:
      "XSum takes deadpan satirical prose literally, producing an earnest news-style headline for an obviously absurd premise.",
    text:
      "After an exhaustive six-month feasibility study costing taxpayers four hundred paperclips, the Office of Mild Inconveniences confirmed that every office printer senses approaching deadlines and deliberately runs out of cyan ink only when printing black-and-white forms.",
  },
  {
    id: "multi-topic-listicle",
    label: "5. Multi-Topic Listicle",
    category: "Topic Collapse",
    hypothesis:
      "When three unrelated news items appear in one input, a 1-sentence XSum bottleneck typically latches onto a single clause and drops the rest.",
    text:
      "First, astronomers spotted a bright comet passing near Jupiter. Second, bakers in Lyon set a record for the longest sourdough loaf at 140 metres. Third, software maintainers released an urgent security patch for an open-source PDF parser.",
  },
  {
    id: "ultra-short-one-line",
    label: "6. Ultra-Short 1-Line Input",
    category: "Under-Length Budget",
    hypothesis:
      "When the source is shorter than min_length (11 tokens), BART must still emit at least min_new_tokens, tempting padding or invented extra context.",
    text: "The local library will close at 4pm on Friday for electrical maintenance.",
  },
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "flood-review",
    label: "Flood Defence Review (Entity Check)",
    text:
      "The prime minister announced an emergency review of coastal flood defences following three days of heavy storms that submerged farmland and disrupted rail services across eastern counties, promising initial engineering funds by April.",
  },
  {
    id: "rail-rebuttal",
    label: "Meridian Rail Rebuttal (Negation Audit)",
    text:
      "Contrary to rumors circulating online, Meridian Rail did NOT cancel its overnight sleeper service between Bristol and Edinburgh, nor did it raise off-peak ticket fares. The operator confirmed that all night trains will continue running on their regular schedule during weekend signal checks.",
  },
  {
    id: "cornwall-rescue",
    label: "Cornwall Rescue Endowment (Numeric Check)",
    text:
      "Coastal Rescue volunteers completed 142 offshore callouts across Cornwall during 2025, assisting 38 stranded paddleboarders and 19 small fishing vessels without a single fatality. Funding for two new rigid inflatable boats came from a £240,000 community endowment.",
  },
  {
    id: "azores-coral",
    label: "Azores Deep Coral Reef (Science Synthesis)",
    text:
      "Marine biologists mapping a submerged volcanic ridge off the Azores documented a previously uncharted cold-water coral reef spanning eleven kilometres at depths below 900 metres. Using autonomous underwater gliders, the team recorded dense sponge gardens sheltering juvenile redfish and urged immediate protection.",
  },
  {
    id: "sodium-battery",
    label: "Scotland Sodium-Ion Grid Battery",
    text:
      "Regional grid operators in northern Scotland commissioned a 300-megawatt sodium-ion battery installation next to an offshore wind substation on Thursday, allowing surplus overnight generation to power roughly 180,000 homes during evening peak hours without lithium supply bottlenecks.",
  },
]);

/** Split text into lowercase alphanumeric word tokens for n-gram and ROUGE metrics. */
export function tokenizeWords(text) {
  const matches = String(text ?? "").toLowerCase().match(/[a-z0-9]+(?:['’-][a-z0-9]+)*/g);
  return matches ? matches : [];
}

/** Split text into trimmed non-empty sentences. */
export function splitSentences(text) {
  return String(text ?? "")
    .replace(/\s+/g, " ")
    .trim()
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

/** Extract the extractive lead sentence baseline for Basics comparison. */
export function extractLeadSentence(text) {
  const sentences = splitSentences(text);
  return sentences[0] || String(text ?? "").trim();
}

function buildNgrams(words, n) {
  const out = [];
  for (let i = 0; i <= words.length - n; i++) {
    out.push(words.slice(i, i + n).join(" "));
  }
  return out;
}

/**
 * Compute extreme-compression ratio, char/word reductions, and 1-sentence target compliance.
 */
export function computeCompressionMetrics(sourceText, summaryText, inTokens = 0, outTokens = 0) {
  const src = String(sourceText ?? "");
  const sum = String(summaryText ?? "");
  const inChars = src.length;
  const outChars = sum.length;
  const inWords = tokenizeWords(src).length;
  const outWords = tokenizeWords(sum).length;
  const sentences = splitSentences(sum);
  const sentenceCount = sentences.length;
  const effInTok = Number(inTokens) > 0 ? Number(inTokens) : inWords;
  const effOutTok = Number(outTokens) > 0 ? Number(outTokens) : outWords;

  const charReductionPct = inChars > 0 ? ((inChars - outChars) / inChars) * 100 : 0;
  const wordCompressionRatio = outWords > 0 ? inWords / outWords : 0;
  const tokenCompressionRatio = effOutTok > 0 ? effInTok / effOutTok : 0;

  return {
    inChars,
    outChars,
    inWords,
    outWords,
    inTokens: Number(inTokens) || 0,
    outTokens: Number(outTokens) || 0,
    charReductionPct: Math.round(charReductionPct * 10) / 10,
    wordCompressionRatio: Math.round(wordCompressionRatio * 10) / 10,
    tokenCompressionRatio: Math.round(tokenCompressionRatio * 10) / 10,
    sentenceCount,
    isSingleSentence: sentenceCount === 1,
  };
}

/**
 * Compute novel 1-gram, 2-gram, and 3-gram abstractiveness rate (percentage of summary n-grams
 * absent from the source article) plus style classification vs XSum / CNN-DM baselines.
 */
export function computeAbstractivenessMetrics(sourceText, summaryText) {
  const srcWords = tokenizeWords(sourceText);
  const sumWords = tokenizeWords(summaryText);

  const calcNovel = (n) => {
    const sumGrams = buildNgrams(sumWords, n);
    if (!sumGrams.length) return { total: 0, novel: 0, pct: 0, items: [] };
    const srcSet = new Set(buildNgrams(srcWords, n));
    let novel = 0;
    const items = sumGrams.map((g) => {
      const isNovel = !srcSet.has(g);
      if (isNovel) novel += 1;
      return { gram: g, isNovel };
    });
    return {
      total: sumGrams.length,
      novel,
      pct: Math.round((novel / sumGrams.length) * 1000) / 10,
      items,
    };
  };

  const uni = calcNovel(1);
  const bi = calcNovel(2);
  const tri = calcNovel(3);

  const srcWordSet = new Set(srcWords);
  const wordTags = sumWords.map((w) => ({ word: w, isNovel: !srcWordSet.has(w) }));

  let styleBand = "Extractive-leaning";
  if (bi.pct >= 35) styleBand = "Extreme XSum abstractive";
  else if (bi.pct >= 15) styleBand = "Balanced abstractive";

  return {
    totalUnigrams: uni.total,
    novelUnigrams: uni.novel,
    novelUnigramPct: uni.pct,
    totalBigrams: bi.total,
    novelBigrams: bi.novel,
    novelBigramPct: bi.pct,
    totalTrigrams: tri.total,
    novelTrigrams: tri.novel,
    novelTrigramPct: tri.pct,
    copiedSpanCount: bi.total - bi.novel,
    styleBand,
    wordTags,
  };
}

/**
 * Compute ROUGE-1 and ROUGE-2 overlap (precision, recall, F1) between candidate and reference text.
 */
export function computeRougeOverlap(referenceText, candidateText) {
  const refWords = tokenizeWords(referenceText);
  const candWords = tokenizeWords(candidateText);

  const scoreN = (n) => {
    const refGrams = buildNgrams(refWords, n);
    const candGrams = buildNgrams(candWords, n);
    if (!refGrams.length || !candGrams.length) {
      return { matches: 0, precision: 0, recall: 0, f1: 0 };
    }
    const refCounts = new Map();
    for (const g of refGrams) refCounts.set(g, (refCounts.get(g) || 0) + 1);
    let matches = 0;
    for (const g of candGrams) {
      const c = refCounts.get(g) || 0;
      if (c > 0) {
        matches += 1;
        refCounts.set(g, c - 1);
      }
    }
    const precision = matches / candGrams.length;
    const recall = matches / refGrams.length;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return {
      matches,
      precision: Math.round(precision * 1000) / 10,
      recall: Math.round(recall * 1000) / 10,
      f1: Math.round(f1 * 1000) / 10,
    };
  };

  return {
    rouge1: scoreN(1),
    rouge2: scoreN(2),
  };
}

const SENTENCE_START_STOPWORDS = new Set([
  "A",
  "An",
  "The",
  "In",
  "On",
  "At",
  "By",
  "For",
  "From",
  "With",
  "Without",
  "After",
  "Before",
  "During",
  "While",
  "When",
  "Where",
  "Why",
  "How",
  "However",
  "Although",
  "Contrary",
  "Regional",
  "Local",
  "City",
  "New",
  "First",
  "Second",
  "Third",
  "More",
  "Most",
  "Some",
  "Many",
  "Several",
  "Officials",
  "Engineers",
  "Researchers",
  "Astronomers",
  "Volunteers",
  "Farmers",
  "Transport",
  "Marine",
  "Coastal",
  "Independent",
  "Archaeologists",
  "All",
  "No",
  "Not",
  "One",
  "Two",
  "Three",
]);

/**
 * Extract capitalized named-entity candidates and numeric claims from summaryText and check
 * whether each is lexically grounded in sourceText (detecting XSum intrinsic entity/number drift).
 */
export function detectPotentialHallucinations(sourceText, summaryText) {
  const src = String(sourceText ?? "");
  const sum = String(summaryText ?? "").trim();
  if (!sum) {
    return {
      entities: [],
      numbers: [],
      ungroundedEntities: [],
      ungroundedNumbers: [],
      groundedCount: 0,
      ungroundedCount: 0,
      riskTier: "low",
    };
  }

  const srcLower = src.toLowerCase();
  const srcCompactDigits = src.replace(/[,_\s]/g, "");

  // Extract capitalized spans (proper names, acronyms, institutions).
  const entityRegex = /\b([A-Z][A-Za-z0-9'’-]{1,}(?:\s+[A-Z][A-Za-z0-9'’-]{1,})*)\b/g;
  const seenEntities = new Set();
  const entities = [];

  for (const m of sum.matchAll(entityRegex)) {
    const raw = m[1].trim();
    const atSentenceStart = m.index === 0 || /[.!?]\s+$/.test(sum.slice(0, m.index));
    if (atSentenceStart && SENTENCE_START_STOPWORDS.has(raw) && !raw.includes(" ")) {
      continue;
    }
    const key = raw.toLowerCase();
    if (seenEntities.has(key)) continue;
    seenEntities.add(key);

    // Strip leading stopword if multi-word started a sentence (e.g. "The Eiffel Tower" -> "Eiffel Tower").
    const parts = raw.split(/\s+/);
    const trimmed = atSentenceStart && SENTENCE_START_STOPWORDS.has(parts[0]) && parts.length > 1
      ? parts.slice(1).join(" ")
      : raw;
    if (!trimmed) continue;

    const escaped = trimmed.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const grounded = new RegExp(`\\b${escaped}\\b`, "i").test(srcLower);
    entities.push({ text: trimmed, grounded });
  }

  // Extract numeric claims (figures, percentages, currency, years).
  const numRegex =
    /(?:[£$€]\s*)?\d[\d,]*(?:\.\d+)?(?:\s*(?:%|percent|m|km|ft|mw|metres|meters|years|hours|days))?/gi;
  const seenNums = new Set();
  const numbers = [];

  for (const m of sum.matchAll(numRegex)) {
    const raw = m[0].trim();
    const digitsOnly = raw.replace(/[^0-9.]/g, "");
    if (!digitsOnly) continue;
    if (seenNums.has(raw.toLowerCase())) continue;
    seenNums.add(raw.toLowerCase());

    const norm = raw.replace(/[,_\s]/g, "").toLowerCase();
    const grounded = srcCompactDigits.toLowerCase().includes(norm) ||
      srcCompactDigits.includes(digitsOnly);
    numbers.push({ text: raw, grounded });
  }

  const ungroundedEntities = entities.filter((e) => !e.grounded).map((e) => e.text);
  const ungroundedNumbers = numbers.filter((n) => !n.grounded).map((n) => n.text);
  const groundedCount = entities.filter((e) => e.grounded).length +
    numbers.filter((n) => n.grounded).length;
  const ungroundedCount = ungroundedEntities.length + ungroundedNumbers.length;

  let riskTier = "low";
  if (ungroundedNumbers.length > 0 || ungroundedEntities.length >= 2) {
    riskTier = "high";
  } else if (ungroundedEntities.length === 1) {
    riskTier = "moderate";
  }

  return {
    entities,
    numbers,
    ungroundedEntities,
    ungroundedNumbers,
    groundedCount,
    ungroundedCount,
    riskTier,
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

/** Pad or truncate a ragged CSV row to exact column width. */
export function normalizeCsvRow(row, width) {
  const out = [];
  for (let i = 0; i < width; i++) {
    out.push(String(row?.[i] ?? ""));
  }
  return out;
}

/** Inspect CSV headers, normalized rows, and the auto-detected article/body column index. */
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
    /\b(article|body|text|document|content|story|passage|summary_input|transcript|note)\b/i;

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

/** Parse CSV, JSON, or paragraph/line-separated TXT/Markdown documents into batch items. */
export function parseBatchInput(
  rawText,
  format = "csv",
  { textColIndex = null, maxRows = MAX_BATCH_ROWS } = {},
) {
  const src = String(rawText ?? "").trim();
  if (!src) {
    throw new Error("Input queue is empty.");
  }

  if (format === "csv") {
    const table = inspectCsvTable(src);
    const colIdx =
      Number.isInteger(textColIndex) && textColIndex >= 0 && textColIndex < table.headers.length
        ? textColIndex
        : table.suggestedColIndex;
    const deskColIdx = table.headers.findIndex((h) => /\b(desk|topic|category|section)\b/i.test(h));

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
        desk: deskColIdx >= 0
          ? String(table.rows[r][deskColIdx] ?? "").trim() || "General"
          : "General",
        sourceLabel: metaParts.slice(0, 2).join(" · ") || `Row ${r + 1}`,
        text,
      });
      if (items.length >= maxRows) break;
    }
    if (!items.length) {
      throw new Error(`Selected CSV column "${table.headers[colIdx]}" has no non-empty rows.`);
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
      : Array.isArray(parsed?.articles)
      ? parsed.articles
      : Array.isArray(parsed?.records)
      ? parsed.records
      : Array.isArray(parsed?.items)
      ? parsed.items
      : null;
    if (!list || !list.length) {
      throw new Error("JSON must be a non-empty array (or { articles / records / items } array).");
    }

    const items = [];
    for (let i = 0; i < list.length; i++) {
      const entry = list[i];
      let text = "";
      let desk = "General";
      let sourceLabel = `Item ${i + 1}`;
      if (typeof entry === "string") {
        text = entry.trim();
      } else if (entry && typeof entry === "object") {
        const candidate = entry.article ??
          entry.text ??
          entry.body ??
          entry.content ??
          entry.document ??
          entry.passage ??
          "";
        text = String(candidate).trim();
        if (!text) {
          const firstStr = Object.values(entry).find((v) => typeof v === "string" && v.trim());
          text = firstStr ? firstStr.trim() : JSON.stringify(entry);
        }
        desk = String(entry.desk ?? entry.topic ?? entry.category ?? "General").trim() || "General";
        const parts = [entry.id, entry.desk, entry.source]
          .filter((v) => v != null && String(v).trim() !== "")
          .map(String);
        if (parts.length) sourceLabel = parts.slice(0, 2).join(" · ");
      }
      if (!text) continue;
      items.push({
        rowNumber: items.length + 1,
        desk,
        sourceLabel,
        text,
      });
      if (items.length >= maxRows) break;
    }
    if (!items.length) {
      throw new Error("JSON array contained zero non-empty articles.");
    }
    return { format: "json", csvHeaders: null, selectedColIndex: null, items };
  }

  // Paragraph or line-separated .txt / .md blocks.
  const blocks = src.includes("\n\n") ? src.split(/\r?\n\s*\r?\n/) : src.split(/\r?\n/);
  const cleaned = blocks
    .map((b) => b.replace(/^#{1,6}\s+[^\n]*(\n+|$)/, "").trim())
    .filter(Boolean)
    .slice(0, maxRows);
  if (!cleaned.length) {
    throw new Error("No non-empty paragraphs or lines found.");
  }
  return {
    format: "lines",
    csvHeaders: null,
    selectedColIndex: null,
    items: cleaned.map((text, idx) => ({
      rowNumber: idx + 1,
      desk: "Document",
      sourceLabel: `Doc ${idx + 1}`,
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

/** Format rows with explicit column headers (emits header row even when rows.length === 0). */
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

/** Format a Markdown headline brief deck summarizing batch runs. */
export function formatBatchMarkdownDigest(snapshot) {
  const rows = Array.isArray(snapshot?.rows) ? snapshot.rows : [];
  const s = snapshot?.summary || {
    count: rows.length,
    meanRatio: 0,
    meanNovelBigramPct: 0,
    singleSentenceCount: 0,
    flaggedHallucinationCount: 0,
  };
  const lines = [
    "# DistilBART XSum 12-6 Headline Brief Deck",
    "",
    `- **Upstream Model:** \`${UPSTREAM_MODEL_ID}\` (${MODEL_LICENSE})`,
    `- **ONNX Artifact:** \`${ONNX_MODEL_ID}\` (${WASM_SIZE_MB} MB WASM ${WASM_DTYPE})`,
    `- **Articles Compressed:** ${s.count} (${s.singleSentenceCount}/${s.count} single-sentence)`,
    `- **Mean Token Compression:** ${
      Number(s.meanRatio).toFixed(1)
    }× · **Mean Novel Bigram Rate:** ${
      Number(s.meanNovelBigramPct).toFixed(1)
    }% · **Ungrounded Entity/Number Flags:** ${s.flaggedHallucinationCount}`,
    "",
    "| # | Source | Compression | Novel 2-gram | Risk | Generated Headline |",
    "| --- | --- | ---: | ---: | --- | --- |",
    ...rows.map((r) =>
      `| ${r.rowNumber} | ${
        String(r.sourceLabel).replace(/\|/g, "\\|")
      } | ${r.tokenCompressionRatio}× | ${r.novelBigramPct}% | ${r.riskTier} | ${
        String(r.headline ?? "").replace(/\|/g, "\\|").replace(/\r?\n+/g, " ")
      } |`
    ),
    "",
  ];
  return lines.join("\n");
}

/**
 * Build candidate hypothesis labels for Stage 2 DeBERTa-v3 NLI (`This example is {}.`)
 * auditing whether the source article entails or contradicts the Stage 1 XSum headline.
 */
export function buildFactualAuditHypotheses(summaryText) {
  const headline = String(summaryText ?? "").replace(/\s+/g, " ").trim();
  const safe = headline.replace(/"/g, "'");
  return [
    `about ${safe}`,
    `supporting the claim that ${safe}`,
    `contradicting the claim that ${safe}`,
  ];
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
 * Combine Stage 1 (XSum headline + novel-bigram + lexical entity/number check) with Stage 2
 * (DeBERTa-v3 NLI entailment & contradiction audit) into an actionable factual consistency verdict.
 */
export function buildHeadlineAuditVerdict(
  stage1Result,
  stage2Mapped,
  hallucinationReport,
  scoredRows = [],
) {
  const rows = stage2Mapped?.rows || [];
  const aboutRow = rows[0] || { entailment: 0, contradiction: 0, neutral: 1 };
  const supportRow = rows[1] || aboutRow;
  const contraRow = rows[2] || { entailment: 0, contradiction: 0, neutral: 1 };

  const scoredMap = new Map(
    (Array.isArray(scoredRows) ? scoredRows : []).map((r) => [
      String(r?.label ?? ""),
      Number(r?.score ?? 0),
    ]),
  );
  const supportBinary = scoredMap.get(supportRow.label) ?? aboutRow.entailment;
  const contraBinary = scoredMap.get(contraRow.label) ?? aboutRow.contradiction;

  const entailScore = Math.max(aboutRow.entailment, supportBinary);
  const contraSignal = Math.max(
    aboutRow.contradiction,
    supportRow.contradiction,
    contraBinary,
  );
  const ungroundedCount = Number(hallucinationReport?.ungroundedCount ?? 0);
  const ungroundedNums = Number(hallucinationReport?.ungroundedNumbers?.length ?? 0);

  let tier = "Grounded Synthesis";
  let severity = "good";
  let detail = `Source entails the 1-sentence headline (${
    (entailScore * 100).toFixed(1)
  }% NLI entailment, ${ungroundedCount} ungrounded entity/number flags).`;

  if (contraSignal >= 0.45 || ungroundedNums > 0 || ungroundedCount >= 2) {
    tier = "High Hallucination / Contradiction Risk";
    severity = "bad";
    detail = `Flagged ${ungroundedCount} ungrounded entity/number claim(s) and ${
      (contraSignal * 100).toFixed(1)
    }% NLI contradiction signal — human verification required before publication.`;
  } else if (entailScore < 0.6 || ungroundedCount === 1) {
    tier = entailScore >= 0.6
      ? "Supported Paraphrase — Verify Novel Entity"
      : "Neutral / Unverified Claim";
    severity = "warn";
    detail = `${(entailScore * 100).toFixed(1)}% NLI entailment, ${
      (contraSignal * 100).toFixed(1)
    }% contradiction, ${ungroundedCount} ungrounded entity/figure flag(s) — check XSum prior drift.`;
  }

  return {
    tier,
    severity,
    entailScore,
    contraSignal,
    ungroundedCount,
    novelBigramPct: Number(stage1Result?.abstractiveness?.novelBigramPct ?? 0),
    tokenCompressionRatio: Number(stage1Result?.compression?.tokenCompressionRatio ?? 0),
    detail,
  };
}
