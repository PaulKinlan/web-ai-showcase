// Pure, browser-free domain logic, 6-language product review presets, 5-star ordinal
// expected-rating calibration (E[S], variance/stdDev, 5-class Shannon entropy), raw logit
// margin & temperature-scaled softmax, uncased WordPiece diagnostics, RFC 4180 ragged-safe
// CSV + JSON/TXT batch parsers, OWASP formula-safe CSV + JSON + Markdown digest export, and
// Stage 2 FLORES-200 Language ID x 5-Star Sentiment reconciliation helpers for
// nlptown/bert-base-multilingual-uncased-sentiment (Xenova ONNX, 168.59 MB weights / 171.16 MB total q8 WASM).

export const UPSTREAM_MODEL_ID = "nlptown/bert-base-multilingual-uncased-sentiment";
export const ONNX_MODEL_ID = "Xenova/bert-base-multilingual-uncased-sentiment";
export const BASE_MODEL_ID = "google-bert/bert-base-multilingual-uncased";
export const MODEL_LICENSE = "mit";
export const MODEL_LICENSE_DISPLAY = "MIT";
export const PIPELINE_TASK = "text-classification";
export const PARAM_COUNT = "167M";
export const WASM_DTYPE = "q8";
export const WASM_SIZE_BYTES = 168_593_695; // onnx/model_quantized.onnx (?blobs=true)
export const WASM_SIZE_MB = 168.59;
export const WASM_TOKENIZER_BYTES = 2_565_031; // tokenizer.json + config.json + tokenizer_config.json + special_tokens_map.json
export const WASM_TOTAL_BYTES = 171_158_726; // first-visit total download (weights + tokenizer/configs)
export const WASM_TOTAL_MB = 171.16;
export const MAX_SEQ_LEN = 512;
export const VOCAB_SIZE = 105_879;
export const DO_LOWER_CASE = true;
export const MAX_BATCH_ROWS = 60;

export const STAGE2_MODEL_ID = "onnx-community/language_detection-ONNX";
export const STAGE2_DTYPE = "q8";
export const STAGE2_WEIGHTS_BYTES = 24_714_523; // onnx/model_quantized.onnx (?blobs=true)
export const STAGE2_SIZE_BYTES = 25_835_310; // model_quantized.onnx + tokenizer.json + configs
export const STAGE2_SIZE_MB = 25.84;
export const STAGE2_LICENSE = "MIT";
export const COMBINED_SIZE_MB = 197.0; // 171.16 + 25.84

// Exact id2label verified from Xenova/bert-base-multilingual-uncased-sentiment/config.json.
export const ID2LABEL = Object.freeze({
  0: "1 star",
  1: "2 stars",
  2: "3 stars",
  3: "4 stars",
  4: "5 stars",
});

export const STAR_ORDER = Object.freeze([
  "1 star",
  "2 stars",
  "3 stars",
  "4 stars",
  "5 stars",
]);

export const STAR_META = Object.freeze({
  "1 star": {
    id: 0,
    stars: 1,
    label: "1 star",
    short: "1 ★",
    badgeClass: "bad",
    tone: "Strong Negative",
    description: "Severe dissatisfaction, product defects, or strong negative review.",
  },
  "2 stars": {
    id: 1,
    stars: 2,
    label: "2 stars",
    short: "2 ★",
    badgeClass: "bad",
    tone: "Negative",
    description: "Disappointed review with clear complaints outweighing positives.",
  },
  "3 stars": {
    id: 2,
    stars: 3,
    label: "3 stars",
    short: "3 ★",
    badgeClass: "warn",
    tone: "Mixed / Neutral",
    description: "Balanced praise and criticism, lukewarm review, or neutral description.",
  },
  "4 stars": {
    id: 3,
    stars: 4,
    label: "4 stars",
    short: "4 ★",
    badgeClass: "good",
    tone: "Positive",
    description: "Favorable product review with minor caveats or solid satisfaction.",
  },
  "5 stars": {
    id: 4,
    stars: 5,
    label: "5 stars",
    short: "5 ★",
    badgeClass: "good",
    tone: "Strong Positive",
    description: "Enthusiastic recommendation, high praise, or delight across the review.",
  },
});

export const TRAINED_LANGUAGES = Object.freeze([
  {
    code: "en",
    flores: "eng_Latn",
    name: "English",
    reviews: "150k",
    exactAcc: 0.67,
    offByOneAcc: 0.95,
  },
  {
    code: "nl",
    flores: "nld_Latn",
    name: "Dutch",
    reviews: "80k",
    exactAcc: 0.57,
    offByOneAcc: 0.93,
  },
  {
    code: "de",
    flores: "deu_Latn",
    name: "German",
    reviews: "137k",
    exactAcc: 0.61,
    offByOneAcc: 0.94,
  },
  {
    code: "fr",
    flores: "fra_Latn",
    name: "French",
    reviews: "140k",
    exactAcc: 0.59,
    offByOneAcc: 0.94,
  },
  {
    code: "it",
    flores: "ita_Latn",
    name: "Italian",
    reviews: "72k",
    exactAcc: 0.59,
    offByOneAcc: 0.95,
  },
  {
    code: "es",
    flores: "spa_Latn",
    name: "Spanish",
    reviews: "50k",
    exactAcc: 0.58,
    offByOneAcc: 0.95,
  },
]);

export const TRAINED_FLORES_SET = new Set(TRAINED_LANGUAGES.map((l) => l.flores));

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "105,879-Vocab Uncased WordPiece",
    detail:
      "Multilingual BERT tokenizer (do_lower_case: true, strip_accents: null, [CLS]=101, [SEP]=102, max 512).",
  },
  {
    label: "12-Layer mBERT Backbone",
    detail:
      "167M params (12 layers, 12 heads, 768 hidden dim, 3072 FFN) in 168.59 MB q8 WASM ONNX (171.16 MB total).",
  },
  {
    label: "5-Star Review Head",
    detail:
      "BertForSequenceClassification fine-tuned on 629k product reviews across EN, NL, DE, FR, IT, and ES.",
  },
  {
    label: "Ordinal E[S] & Entropy",
    detail:
      "Computes expected rating E[S] = Σ k·P(k), spread σ, 5-way Shannon entropy (0–2.322 bits), and NaN checks.",
  },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "en-5",
    lang: "EN",
    label: "EN · 5★ Delight",
    text:
      "Absolutely love this espresso grinder — quiet motor, consistent grind, and solid steel burrs.",
  },
  {
    id: "de-4",
    lang: "DE",
    label: "DE · 4★ Gut",
    text:
      "Die Tastatur tippt sich sehr angenehm und leise, nur das Ladekabel könnte etwas länger sein.",
  },
  {
    id: "fr-1",
    lang: "FR",
    label: "FR · 1★ Panne",
    text:
      "Produit défectueux dès le premier jour, le bouton d'alimentation ne répond plus et le SAV est absent.",
  },
  {
    id: "nl-3",
    lang: "NL",
    label: "NL · 3★ Gemengd",
    text: "Het scherm is scherp en helder, maar de batterij gaat korter mee dan ik had gehoopt.",
  },
  {
    id: "es-5",
    lang: "ES",
    label: "ES · 5★ Genial",
    text: "Excelente calidad de sonido, entrega rápida y muy cómoda para usarla durante horas.",
  },
  {
    id: "it-2",
    lang: "IT",
    label: "IT · 2★ Deluso",
    text: "Materiali troppo leggeri e istruzioni poco chiare, non vale il prezzo richiesto.",
  },
]);

export const BASICS_CALIBRATION_SCENARIOS = Object.freeze([
  {
    id: "cross-lingual-stars",
    label: "6-Language Star Calibration (EN · NL · DE · FR · ES · IT)",
    description:
      "Measure how one shared 105,879-token mBERT encoder maps six product-review languages onto calibrated 1..5 star probabilities and expected rating E[S].",
    items: [
      {
        id: "c-en",
        group: "English (150k)",
        expectedTone: "5 stars",
        text: "Fantastic build quality, instant setup, and worth every penny.",
      },
      {
        id: "c-nl",
        group: "Dutch (80k)",
        expectedTone: "4 stars",
        text: "Prima koptelefoon met helder geluid, alleen het doosje krast wat snel.",
      },
      {
        id: "c-de",
        group: "German (137k)",
        expectedTone: "2 stars",
        text: "Die Verarbeitung wirkt billig und der Deckel schließt nicht richtig.",
      },
      {
        id: "c-fr",
        group: "French (140k)",
        expectedTone: "1 star",
        text: "Une catastrophe complète, cassé après deux utilisations et impossible à réparer.",
      },
      {
        id: "c-it",
        group: "Italian (72k)",
        expectedTone: "3 stars",
        text: "Prodotto discreto: fa il suo lavoro senza sorprendere, spedizione nella media.",
      },
      {
        id: "c-es",
        group: "Spanish (50k)",
        expectedTone: "5 stars",
        text: "Maravillosa compra, funciona a la perfección y llegó antes de lo previsto.",
      },
    ],
  },
  {
    id: "unimodal-vs-bimodal",
    label: "Expected Rating E[S] vs Argmax & Bimodal Spread (6 Reviews)",
    description:
      "Contrast concentrated unimodal 1★/3★/5★ reviews against bimodal mixed reviews where E[S]≈3.0 hides polarized 1★ + 5★ mass.",
    items: [
      {
        id: "u-5",
        group: "Unimodal 5★",
        expectedTone: "5 stars",
        text: "Best purchase of the year; reliable, fast, and thoughtfully designed.",
      },
      {
        id: "u-3",
        group: "Unimodal 3★",
        expectedTone: "3 stars",
        text: "It works fine for basic tasks, nothing special but no major flaws either.",
      },
      {
        id: "u-1",
        group: "Unimodal 1★",
        expectedTone: "1 star",
        text: "Completely broken on arrival and customer support refused a refund.",
      },
      {
        id: "b-mixed-en",
        group: "Mixed Clauses",
        expectedTone: "Mixed",
        text:
          "The camera optics are breathtaking, yet the battery dies in ninety minutes and the app crashes.",
      },
      {
        id: "b-mixed-de",
        group: "Mixed (DE)",
        expectedTone: "Mixed",
        text: "Das Design ist wunderschön, allerdings stürzt die Software ständig ab.",
      },
      {
        id: "b-factual",
        group: "Factual Spec",
        expectedTone: "Neutral",
        text: "The adapter weighs 180 grams and measures 65 by 42 millimeters.",
      },
    ],
  },
]);

export const BASICS_TEMPERATURE_PRESETS = Object.freeze([
  {
    id: "temp-mixed",
    label: "Mixed 3★ vs 4★",
    text: "Great screen and keyboard, though the fan gets noisy under load.",
  },
  {
    id: "temp-fr-sarcasm",
    label: "FR · Sarcasm",
    text: "Bravo pour la livraison avec dix jours de retard, exactement ce dont j'avais besoin.",
  },
  {
    id: "temp-de-strong",
    label: "DE · 5★ Praise",
    text: "Hervorragende Qualität, kinderleichte Einrichtung und sehr leiser Betrieb.",
  },
  {
    id: "temp-es-bad",
    label: "ES · 1★ Defect",
    text: "Pésimo servicio y el cargador dejó de funcionar en menos de una hora.",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze({
  multilingualCsv: {
    id: "multilingualCsv",
    label: "6-Language Product Review CSV (8 Rows)",
    format: "csv",
    content: [
      "review_id,locale,channel,review,sku_note",
      'REV-101,en,Web,"Solid aluminum chassis and effortless setup right out of the box.",KB-84',
      'REV-102,de,AmazonDE,"Leider kam das Paket beschädigt an und der Schalter klemmt.","EU, fragile"',
      'REV-103,fr,Fnac,"Très bonne autonomie mais la notice en français manque de détails.",BT-20',
      'REV-104,nl,Bol,"Precies wat ik zocht: snel geleverd en werkt zonder gedoe.",HUB-4',
      'REV-105,es,Web,"Se desconecta cada diez minutos y el soporte nunca contestó."',
      'REV-106,it,AmazonIT,"Ottimo rapporto qualità-prezzo, comodo da usare ogni giorno.",PAD-9',
      'REV-107,en,Trustpilot,"Decent sound for the price, though bass response feels flat.",SPK-2',
      'REV-108,de,Support,"Der Artikel entspricht der Beschreibung, erfüllt seinen Zweck ohne Highlights.",CBL-1',
    ].join("\n"),
  },
  reviewLines: {
    id: "reviewLines",
    label: "Cross-Lingual Review Queue (6 Lines)",
    format: "lines",
    content: [
      "Crisp OLED display and silent keys — zero regrets.",
      "Die Akkulaufzeit ist enttäuschend kurz für diesen Preis.",
      "Produit correct sans plus, livraison dans les temps.",
      "Heel tevreden met de snelle bezorging en het stevige materiaal.",
      "Noisy motor and cheap plastic latch broke within a week.",
      "Muy buena compra, fácil de montar y muy estable.",
    ].join("\n"),
  },
  feedbackJson: {
    id: "feedbackJson",
    label: "Multilingual Storefront JSON Feed (6 Items)",
    format: "json",
    content: JSON.stringify(
      [
        {
          id: "ORD-301",
          locale: "en-US",
          review: "Quiet pump, heats water quickly, and cleans easily.",
        },
        {
          id: "ORD-302",
          locale: "fr-FR",
          review: "Fuite d'eau dès le deuxième café, je demande un remboursement.",
        },
        {
          id: "ORD-303",
          locale: "de-DE",
          review: "Solide Verarbeitung, allerdings etwas groß für kleine Küchen.",
        },
        {
          id: "ORD-304",
          locale: "nl-NL",
          review: "Mooi design en precies op tijd bezorgd, aanrader!",
        },
        {
          id: "ORD-305",
          locale: "es-ES",
          review: "Cumple su función aunque los botones se sienten algo flojos.",
        },
        {
          id: "ORD-306",
          locale: "it-IT",
          review: "Pessima esperienza, arrivato graffiato e senza cavo.",
        },
      ],
      null,
      2,
    ),
  },
});

export const WILD_PROBES = Object.freeze([
  {
    id: "bimodal-vs-lukewarm",
    category: "Bimodal Spread",
    title: "1. Polarized Mixed Clauses (E[S] ≈ 3.0 Trap)",
    hypothesis:
      "Combining extreme praise and extreme defect forces probability mass onto both 1★/2★ and 4★/5★, raising distribution σ and entropy even if E[S] looks lukewarm.",
    text:
      "The optics are genuinely breathtaking, yet the hinge snapped on day one and firmware updates brick the sensor.",
  },
  {
    id: "sarcasm-en",
    category: "Sarcasm & Irony",
    title: "2. Positive-Lexicon Sarcasm Trap",
    hypothesis:
      "Surface praise tokens like 'fantastic' and 'just what I wanted' can pull a BERT sequence classifier toward 4★/5★ despite clear frustration.",
    text:
      "Fantastic, another cracked screen and a three-week wait for support — just what I wanted!",
  },
  {
    id: "litotes-fr",
    category: "Double Negation (FR)",
    title: "3. French Litotes & Understatement",
    hypothesis:
      "Tests compositional negation ('pas mal du tout', 'aucun regret') where surface negative words yield 4★ rather than 1★/2★.",
    text: "Pas mal du tout finalement, je ne regrette pas cet achat même si le carton était abîmé.",
  },
  {
    id: "code-switch",
    category: "Code-Switching",
    title: "4. EN + DE + FR Mixed-Language Review",
    hypothesis:
      "Because all 6 training languages share one 105,879-token mBERT WordPiece table, mixed-language clauses stay coherent without separate routers.",
    text: "Great battery life und sehr leise im Betrieb, mais le prix reste un peu élevé.",
  },
  {
    id: "factual-spec",
    category: "Factual / No Opinion",
    title: "5. Pure Hardware Specification (Forced Stars)",
    hypothesis:
      "Without a 'no-sentiment' class, neutral product specs settle near 3★–5★ depending on surface quality cues in training reviews.",
    text: "Weight 420 grams, USB-C input 20V 3.25A, matte anodized aluminum enclosure.",
  },
  {
    id: "negation-flip-base",
    category: "Negation Flip (Pos)",
    title: "6a. Negation Sensitivity · Affirmative",
    hypothesis: "Paired with Probe 6b to measure exact E[S] star drop when negating praise verbs.",
    text: "I loved this coffee maker and would happily buy another one.",
  },
  {
    id: "negation-flip-neg",
    category: "Negation Flip (Neg)",
    title: "6b. Negation Sensitivity · Negated",
    hypothesis:
      "Inserting explicit negation flips expected rating E[S] by multiple stars despite identical topic nouns.",
    text: "I did not love this coffee maker and would never buy another one.",
  },
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "mm-en-5",
    label: "EN · 5★ Verified",
    text: "Super crisp webcam image, reliable autofocus, and zero driver issues on Linux or macOS.",
  },
  {
    id: "mm-de-2",
    label: "DE · 2★ Verified",
    text:
      "Die App verliert ständig die Verbindung und die Einrichtung hat fast eine Stunde gedauert.",
  },
  {
    id: "mm-fr-5",
    label: "FR · 5★ Verified",
    text:
      "Livraison ultra rapide, emballage soigné et qualité sonore exceptionnelle pour ce tarif.",
  },
  {
    id: "mm-nl-mixed",
    label: "NL · Mixed Entropy",
    text:
      "Het ontwerp is prachtig en het geluid is geweldig, maar de microfoon valt steeds weg tijdens vergaderingen.",
  },
  {
    id: "mm-es-1",
    label: "ES · 1★ Verified",
    text:
      "Producto inútil, llegó con la pantalla rota y nadie responde a los correos de devolución.",
  },
  {
    id: "mm-jp-oos",
    label: "JP · Out-of-Scope Guard",
    text: "デザインはとても綺麗ですが、バッテリーの持ちが少し短いと感じました。",
  },
]);

const FLORES_NAMES = Object.freeze({
  eng_Latn: "English",
  nld_Latn: "Dutch",
  deu_Latn: "German",
  fra_Latn: "French",
  ita_Latn: "Italian",
  spa_Latn: "Spanish",
  por_Latn: "Portuguese",
  pol_Latn: "Polish",
  jpn_Jpan: "Japanese",
  zho_Hans: "Chinese (Simplified)",
  zho_Hant: "Chinese (Traditional)",
  kor_Hang: "Korean",
  arb_Arab: "Arabic",
  rus_Cyrl: "Russian",
  tur_Latn: "Turkish",
  hin_Deva: "Hindi",
  vie_Latn: "Vietnamese",
  swe_Latn: "Swedish",
  dan_Latn: "Danish",
  nob_Latn: "Norwegian",
  fin_Latn: "Finnish",
  ces_Latn: "Czech",
  ron_Latn: "Romanian",
  ukr_Cyrl: "Ukrainian",
  ell_Grek: "Greek",
  ind_Latn: "Indonesian",
});

export function formatFloresLanguage(code) {
  const clean = String(code ?? "").trim();
  if (!clean) return "Unknown";
  const name = FLORES_NAMES[clean];
  return name ? `${name} (${clean})` : clean;
}

function clampProb(p) {
  const n = Number(p);
  if (!Number.isFinite(n)) return 0;
  return Math.min(Math.max(n, 0), 1);
}

/**
 * Compute temperature-scaled softmax probabilities from raw class logits.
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

/**
 * Inspect raw 5-star logits [z1, z2, z3, z4, z5] (per id2label {0:"1 star"..4:"5 stars"}).
 */
export function computeLogitStats(rawLogits) {
  const arr = Array.isArray(rawLogits) ? rawLogits.map(Number) : [];
  const valid = arr.length === 5 && arr.every((v) => Number.isFinite(v));
  if (!valid) {
    return {
      logits: [0, 0, 0, 0, 0],
      byLabel: {
        "1 star": 0,
        "2 stars": 0,
        "3 stars": 0,
        "4 stars": 0,
        "5 stars": 0,
      },
      logitMargin: 0,
      topLogit: 0,
      secondLogit: 0,
      nanCount: arr.filter((v) => !Number.isFinite(v)).length,
    };
  }
  const byLabel = {
    "1 star": arr[0],
    "2 stars": arr[1],
    "3 stars": arr[2],
    "4 stars": arr[3],
    "5 stars": arr[4],
  };
  const sorted = [...arr].sort((a, b) => b - a);
  const topLogit = sorted[0];
  const secondLogit = sorted[1];
  return {
    logits: arr,
    byLabel,
    logitMargin: Math.max(0, topLogit - secondLogit),
    topLogit,
    secondLogit,
    nanCount: 0,
  };
}

function mapRawStarLabel(label) {
  const raw = String(label ?? "").trim();
  const lower = raw.toLowerCase();
  if (lower === "label_0" || lower === "1 star" || lower === "1") return "1 star";
  if (lower === "label_1" || lower === "2 stars" || lower === "2") return "2 stars";
  if (lower === "label_2" || lower === "3 stars" || lower === "3") return "3 stars";
  if (lower === "label_3" || lower === "4 stars" || lower === "4") return "4 stars";
  if (lower === "label_4" || lower === "5 stars" || lower === "5") return "5 stars";
  return null;
}

/**
 * Normalize transformers.js 5-star text-classification output ({ top_k: 5 }) into canonical
 * {"1 star".."5 stars"} probabilities, expected rating E[S] (1..5), distribution stdDev σ,
 * 5-way Shannon entropy (0..log2(5) bits), raw logit margin (z_top1 - z_top2), and nanCount.
 */
export function normalizeStarScores(rawRows, rawLogits = null) {
  const arr = Array.isArray(rawRows) ? rawRows : rawRows ? [rawRows] : [];
  const byLabel = {
    "1 star": 0,
    "2 stars": 0,
    "3 stars": 0,
    "4 stars": 0,
    "5 stars": 0,
  };
  let nanCount = 0;

  for (const row of arr) {
    if (!row || typeof row !== "object") continue;
    const rawNum = Number(row.score);
    if (!Number.isFinite(rawNum)) {
      nanCount += 1;
    }
    const mapped = mapRawStarLabel(row.label);
    if (mapped) {
      byLabel[mapped] = clampProb(rawNum);
    }
  }

  let topLabel = "3 stars";
  let topScore = -1;
  for (const label of STAR_ORDER) {
    if (byLabel[label] > topScore) {
      topScore = byLabel[label];
      topLabel = label;
    }
  }
  if (topScore < 0) topScore = 0;
  const topStar = STAR_META[topLabel].stars;

  const sum = STAR_ORDER.reduce((acc, k) => acc + byLabel[k], 0);
  const probs = STAR_ORDER.map((k) => (sum > 0 ? byLabel[k] / sum : 0));

  let expectedRating = 0;
  let entropyBits = 0;
  if (sum > 0) {
    for (let i = 0; i < STAR_ORDER.length; i++) {
      const p = probs[i];
      expectedRating += (i + 1) * p;
      if (p > 1e-12) entropyBits -= p * Math.log2(p);
    }
  } else {
    expectedRating = 3;
  }

  let variance = 0;
  if (sum > 0) {
    for (let i = 0; i < STAR_ORDER.length; i++) {
      const diff = (i + 1) - expectedRating;
      variance += probs[i] * diff * diff;
    }
  }
  const stdDev = Math.sqrt(Math.max(0, variance));
  const maxEntropyBits = Math.log2(5);
  const normalizedEntropy = entropyBits / maxEntropyBits;
  const netPolarity = (expectedRating - 3) / 2;

  const logitStats = rawLogits ? computeLogitStats(rawLogits) : null;
  if (logitStats) {
    nanCount += logitStats.nanCount;
  }
  const logitMargin = logitStats ? logitStats.logitMargin : 0;
  const mixedOrUncertain = Boolean(
    entropyBits >= 1.65 || stdDev >= 1.15 || (logitStats && logitMargin < 0.75),
  );

  return {
    byLabel,
    probs,
    nanCount,
    topLabel,
    topStar,
    topScore,
    expectedRating,
    variance,
    stdDev,
    netPolarity,
    entropyBits,
    normalizedEntropy,
    rawLogits: logitStats ? logitStats.byLabel : null,
    logitsArray: logitStats ? logitStats.logits : null,
    logitMargin,
    mixedOrUncertain,
  };
}

/**
 * Summarize uncased multilingual WordPiece tokenization telemetry from worker pieces.
 */
export function analyzeWordPieceTokens(pieces, tokenCount = 0) {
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
 * Summarize 5-star ordinal calibration metrics across a 6-item comparison batch.
 */
export function summarizeCalibrationBatch(items) {
  const list = Array.isArray(items) ? items : [];
  if (!list.length) {
    return {
      count: 0,
      meanExpectedRating: 0,
      meanTopConfidence: 0,
      meanMargin: 0,
      meanEntropyBits: 0,
      meanStdDev: 0,
      mixedOrUncertainCount: 0,
      totalNanCount: 0,
    };
  }
  let ratingSum = 0;
  let confSum = 0;
  let marginSum = 0;
  let entSum = 0;
  let stdSum = 0;
  let mixedOrUncertainCount = 0;
  let totalNanCount = 0;

  for (const it of list) {
    ratingSum += Number(it.expectedRating ?? 3);
    confSum += Number(it.topScore ?? 0);
    marginSum += Number(it.logitMargin ?? 0);
    entSum += Number(it.entropyBits ?? 0);
    stdSum += Number(it.stdDev ?? 0);
    if (it.mixedOrUncertain) mixedOrUncertainCount += 1;
    totalNanCount += Number(it.nanCount ?? 0);
  }

  return {
    count: list.length,
    meanExpectedRating: ratingSum / list.length,
    meanTopConfidence: confSum / list.length,
    meanMargin: marginSum / list.length,
    meanEntropyBits: entSum / list.length,
    meanStdDev: stdSum / list.length,
    mixedOrUncertainCount,
    totalNanCount,
  };
}

/**
 * Summarize 5-star batch review triage metrics for the Practical route.
 */
export function summarizeBatchTriage(rows) {
  const list = Array.isArray(rows) ? rows : [];
  const starCounts = { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0 };
  let ratingSum = 0;
  let entropySum = 0;
  let mixedCount = 0;
  let totalNanCount = 0;

  for (const r of list) {
    const star = Math.min(5, Math.max(1, Math.round(Number(r.topStar ?? 3))));
    starCounts[star] += 1;
    ratingSum += Number(r.expectedRating ?? star);
    entropySum += Number(r.entropyBits ?? 0);
    if (r.mixedOrUncertain) mixedCount += 1;
    totalNanCount += Number(r.nanCount ?? 0);
  }

  const count = list.length;
  const meanExpectedRating = count > 0 ? ratingSum / count : 0;
  const meanEntropyBits = count > 0 ? entropySum / count : 0;
  const negativeCount = starCounts[1] + starCounts[2];
  const neutralCount = starCounts[3];
  const positiveCount = starCounts[4] + starCounts[5];

  return {
    count,
    starCounts,
    negativeCount,
    neutralCount,
    positiveCount,
    mixedCount,
    meanExpectedRating,
    meanEntropyBits,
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
 * Pad or truncate a ragged CSV row to exact column width.
 */
export function normalizeCsvRow(row, width) {
  const out = [];
  for (let i = 0; i < width; i++) {
    out.push(String(row?.[i] ?? ""));
  }
  return out;
}

/**
 * Inspect CSV headers, normalized rows, and the auto-detected review text column index.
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
    /\b(review|comment|feedback|text|body|message|content|headline|sentence|title|quote)\b/i;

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
 * Parse lines, RFC 4180 CSV (with column auto-picker), or JSON array into batch items.
 */
export function parseBatchInput(
  rawText,
  format = "lines",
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
      : Array.isArray(parsed?.reviews)
      ? parsed.reviews
      : Array.isArray(parsed?.items)
      ? parsed.items
      : null;
    if (!list || !list.length) {
      throw new Error("JSON must be a non-empty array (or { records / reviews / items } array).");
    }

    const items = [];
    for (let i = 0; i < list.length; i++) {
      const entry = list[i];
      let text = "";
      let sourceLabel = `Item ${i + 1}`;
      if (typeof entry === "string") {
        text = entry.trim();
      } else if (entry && typeof entry === "object") {
        const candidate = entry.review ??
          entry.comment ??
          entry.feedback ??
          entry.text ??
          entry.body ??
          entry.message ??
          entry.headline ??
          entry.title ??
          "";
        text = String(candidate).trim();
        if (!text) {
          const firstStr = Object.values(entry).find((v) => typeof v === "string" && v.trim());
          text = firstStr ? firstStr.trim() : JSON.stringify(entry);
        }
        const labelParts = [entry.id, entry.locale, entry.channel, entry.source]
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
 * Format a clean Markdown digest summarizing 5-star multilingual batch review triage results.
 */
export function formatBatchMarkdownDigest(snapshot) {
  const s = snapshot?.summary || summarizeBatchTriage([]);
  const rows = Array.isArray(snapshot?.rows) ? snapshot.rows : [];
  const lines = [
    "# Multilingual BERT 5-Star Sentiment Batch Triage Digest",
    "",
    `- **Upstream Model:** \`${UPSTREAM_MODEL_ID}\` (${MODEL_LICENSE_DISPLAY})`,
    `- **ONNX Artifact:** \`${ONNX_MODEL_ID}\` (${WASM_SIZE_MB} MB weights / ${WASM_TOTAL_MB} MB total WASM ${WASM_DTYPE})`,
    `- **Items Scored:** ${s.count} (${s.positiveCount} positive 4–5★ · ${s.neutralCount} neutral 3★ · ${s.negativeCount} negative 1–2★ · ${s.mixedCount} high-entropy/mixed)`,
    `- **Mean Expected Rating:** ${s.meanExpectedRating.toFixed(2)} / 5.00 · **Mean Entropy:** ${
      s.meanEntropyBits.toFixed(3)
    } bits · **NaN Count:** ${s.totalNanCount}`,
    "",
    "## Scored Reviews",
    "",
    "| # | Source | Argmax | E[S] | Margin / Entropy | Text |",
    "| ---: | --- | --- | ---: | ---: | --- |",
    ...rows.slice(0, 20).map((r) => {
      const cleanText = String(r.text ?? "").replace(/[\r\n|]+/g, " ");
      return `| ${r.rowNumber} | ${
        String(r.sourceLabel ?? "").replace(/\|/g, "/")
      } | ${r.topLabel} (${(Number(r.topScore ?? 0) * 100).toFixed(1)}%) | ${
        Number(r.expectedRating ?? 0).toFixed(2)
      }★ | ${Number(r.logitMargin ?? 0).toFixed(2)} / ${
        Number(r.entropyBits ?? 0).toFixed(2)
      }b | ${cleanText} |`;
    }),
    "",
  ];
  return lines.join("\n");
}

/**
 * Reconcile Stage 1 5-star multilingual review sentiment with Stage 2 FLORES-200
 * language identification (201 languages via onnx-community/language_detection-ONNX).
 * nlptown/bert-base-multilingual-uncased-sentiment was fine-tuned on EN/NL/DE/FR/IT/ES only.
 */
export function reconcileStarsWithLanguage(stage1Result, stage2Result) {
  const scores = Array.isArray(stage2Result?.scores) ? stage2Result.scores : [];
  const topLang = scores[0] || { label: "und", score: 0 };
  const detectedCode = String(topLang.label ?? "und").trim();
  const detectedScore = Number(topLang.score ?? 0);
  const inTrainedScope = TRAINED_FLORES_SET.has(detectedCode);

  const expectedRating = Number(stage1Result?.expectedRating ?? 3);
  const topLabel = String(stage1Result?.topLabel ?? "3 stars");
  const topStar = Number(stage1Result?.topStar ?? 3);
  const topScore = Number(stage1Result?.topScore ?? 0);
  const entropyBits = Number(stage1Result?.entropyBits ?? 0);
  const stdDev = Number(stage1Result?.stdDev ?? 0);
  const mixedOrUncertain = Boolean(stage1Result?.mixedOrUncertain);

  let status = "Verified In-Scope";
  let severity = topStar >= 4 ? "good" : topStar <= 2 ? "bad" : "warn";
  let routingAction = topStar <= 2
    ? "Escalate Negative Review"
    : topStar >= 4
    ? "Publish / Thank Reviewer"
    : "Route to Standard Queue";
  let rationale = `Stage 2 detected ${formatFloresLanguage(detectedCode)} (${
    (detectedScore * 100).toFixed(1)
  }%), which is one of nlptown's 6 trained review languages. Stage 1 predicts ${topLabel} (${
    (topScore * 100).toFixed(1)
  }%, E[S]=${expectedRating.toFixed(2)}★).`;

  if (!inTrainedScope) {
    status = "Out-of-Scope Language";
    severity = "warn";
    routingAction = "Hold / Route to Native Model";
    rationale = `Stage 2 detected ${formatFloresLanguage(detectedCode)} (${
      (detectedScore * 100).toFixed(1)
    }%), outside nlptown's 6 fine-tuned languages (EN/NL/DE/FR/IT/ES). Even though Stage 1 returned ${topLabel} (E[S]=${
      expectedRating.toFixed(2)
    }★), do not trust out-of-domain predictions without validation.`;
  } else if (mixedOrUncertain || entropyBits >= 1.65 || stdDev >= 1.15) {
    status = "In-Scope · High Spread";
    severity = "warn";
    routingAction = "Human Triage (Mixed / Ambiguous)";
    rationale = `Language ${
      formatFloresLanguage(detectedCode)
    } is in-scope, but Stage 1 shows high uncertainty/bimodality (entropy ${
      entropyBits.toFixed(2)
    } bits, σ=${stdDev.toFixed(2)}, E[S]=${
      expectedRating.toFixed(2)
    }★). Review for mixed clauses or sarcasm.`;
  }

  return {
    detectedCode,
    detectedLabel: formatFloresLanguage(detectedCode),
    detectedScore,
    inTrainedScope,
    topLabel,
    topStar,
    topScore,
    expectedRating,
    entropyBits,
    stdDev,
    status,
    severity,
    routingAction,
    rationale,
  };
}
