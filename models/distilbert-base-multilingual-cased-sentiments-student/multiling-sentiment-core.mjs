// Pure, browser-free domain logic, 104-language mBERT presets, raw logit / temperature calibration,
// cross-lingual alignment metrics, Unicode script detection, RFC 4180 ragged-safe CSV + JSON/TXT
// batch parsers, OWASP formula-safe CSV + Markdown digest export, and Stage 2 NLI VoC mapping for
// lxyuan/distilbert-base-multilingual-cased-sentiments-student (Xenova ONNX, 135.95 MB q8 WASM).

export const UPSTREAM_MODEL_ID = "lxyuan/distilbert-base-multilingual-cased-sentiments-student";
export const ONNX_MODEL_ID = "Xenova/distilbert-base-multilingual-cased-sentiments-student";
export const BASE_MODEL_ID = "distilbert-base-multilingual-cased";
export const TEACHER_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli";
export const MODEL_LICENSE = "Apache-2.0";
export const PIPELINE_TASK = "text-classification";
export const WASM_DTYPE = "q8";
export const WASM_SIZE_BYTES = 135_953_840; // onnx/model_quantized.onnx (?blobs=true)
export const WASM_SIZE_MB = 135.95;
export const MAX_SEQ_LEN = 512;
export const VOCAB_SIZE = 119_547;
export const MAX_BATCH_ROWS = 60;

export const STAGE2_MODEL_ID = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 87.3;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_SIZE_MB = 223.25;

// Exact id2label verified from Xenova/distilbert-base-multilingual-cased-sentiments-student/config.json.
export const ID2LABEL = Object.freeze({
  0: "positive",
  1: "neutral",
  2: "negative",
});

export const LABEL_ORDER = Object.freeze(["positive", "neutral", "negative"]);

export const LABEL_META = Object.freeze({
  positive: {
    id: 0,
    label: "positive",
    title: "Positive",
    badgeClass: "good",
    description:
      "Favorable customer feedback, praise, satisfaction, or enthusiastic recommendation.",
  },
  neutral: {
    id: 1,
    label: "neutral",
    title: "Neutral",
    badgeClass: "neutral",
    description: "Factual product specs, delivery updates, balanced remarks, or mixed tradeoffs.",
  },
  negative: {
    id: 2,
    label: "negative",
    title: "Negative",
    badgeClass: "bad",
    description: "Complaints, defects, crashes, billing frustration, or strong dissatisfaction.",
  },
});

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "mBERT Cased WordPiece",
    detail:
      "119,547-token multilingual cased vocabulary (do_lower_case: false, tokenize_chinese_chars: true, max 512).",
  },
  {
    label: "6-Layer DistilBERT",
    detail: "768-dim distilled student (12 heads, ~135M params, 135.95 MB q8 ONNX on CPU WASM).",
  },
  {
    label: "Zero-Shot Distilled Head",
    detail:
      "Trained via mDeBERTa-v3-base-mnli-xnli teacher ('The sentiment of this text is {}.') on multilingual-sentiments.",
  },
  {
    label: "3-Class Softmax & Diagnostics",
    detail:
      "Outputs {0: positive, 1: neutral, 2: negative}, raw logits, Shannon entropy, WordPiece count, and NaN check.",
  },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "en-pos",
    lang: "EN",
    label: "EN · Praise",
    text: "I love this compact camera and the battery easily lasts all weekend!",
  },
  {
    id: "es-neg",
    lang: "ES",
    label: "ES · Complaint",
    text: "El paquete llegó roto y el soporte técnico nunca respondió a mi correo.",
  },
  {
    id: "fr-pos",
    lang: "FR",
    label: "FR · Satisfaction",
    text: "J'adore cette application, l'interface est rapide et très claire au quotidien.",
  },
  {
    id: "de-neu",
    lang: "DE",
    label: "DE · Factual Spec",
    text: "Das Paket wurde am Dienstag um vierzehn Uhr im Lager in Frankfurt zugestellt.",
  },
  {
    id: "ja-pos",
    lang: "JA",
    label: "JA · 高評価",
    text: "この映画が大好きで、映像も音楽も本当に素晴らしいと思います！",
  },
  {
    id: "zh-neg",
    lang: "ZH",
    label: "ZH · 差评",
    text: "这次更新之后软件经常闪退，而且客服一直没有解决问题。",
  },
  {
    id: "ar-pos",
    lang: "AR",
    label: "AR · إيجابي",
    text: "الخدمة ممتازة والتوصيل كان سريعًا جدًا وجودة المنتج رائعة.",
  },
  {
    id: "hi-neg",
    lang: "HI",
    label: "HI · नकारात्मक",
    text: "यह ऐप बहुत धीमा चलता है और भुगतान करते समय बार-बार क्रैश हो जाता है।",
  },
]);

export const BASICS_PARALLEL_SCENARIOS = Object.freeze([
  {
    id: "app-praise",
    label: "Positive · App Praise (5 Langs)",
    expected: "positive",
    items: [
      {
        lang: "EN",
        name: "English",
        text: "This travel app is super fast, reliable, and makes booking effortless.",
      },
      {
        lang: "FR",
        name: "Français",
        text: "Cette application de voyage est ultra rapide, fiable et rend la réservation facile.",
      },
      {
        lang: "ES",
        name: "Español",
        text: "Esta aplicación de viajes es muy rápida, fiable y hace que reservar sea fácil.",
      },
      {
        lang: "DE",
        name: "Deutsch",
        text: "Diese Reise-App ist super schnell, zuverlässig und macht die Buchung mühelos.",
      },
      {
        lang: "JA",
        name: "日本語",
        text: "この旅行アプリはとても速くて信頼でき、予約が驚くほど簡単です。",
      },
    ],
  },
  {
    id: "delivery-delay",
    label: "Negative · Delivery Failure (5 Langs)",
    expected: "negative",
    items: [
      {
        lang: "EN",
        name: "English",
        text: "The order arrived two weeks late and the box was completely damaged.",
      },
      {
        lang: "FR",
        name: "Français",
        text: "La commande est arrivée avec deux semaines de retard et le carton était abîmé.",
      },
      {
        lang: "ES",
        name: "Español",
        text: "El pedido llegó con dos semanas de retraso y la caja estaba totalmente dañada.",
      },
      {
        lang: "DE",
        name: "Deutsch",
        text: "Die Bestellung kam zwei Wochen zu spät und der Karton war völlig beschädigt.",
      },
      {
        lang: "JA",
        name: "日本語",
        text: "注文は2週間遅れて届き、箱もひどく破損していました。",
      },
    ],
  },
  {
    id: "factual-spec",
    label: "Neutral · Order Dispatch (5 Langs)",
    expected: "neutral",
    items: [
      {
        lang: "EN",
        name: "English",
        text: "The parcel weighs 420 grams and shipped from the central warehouse on Tuesday.",
      },
      {
        lang: "FR",
        name: "Français",
        text: "Le colis pèse 420 grammes et a été expédié mardi depuis l'entrepôt central.",
      },
      {
        lang: "ES",
        name: "Español",
        text: "El paquete pesa 420 gramos y se envió el martes desde el almacén central.",
      },
      {
        lang: "DE",
        name: "Deutsch",
        text: "Das Paket wiegt 420 Gramm und wurde am Dienstag aus dem Zentrallager versandt.",
      },
      {
        lang: "JA",
        name: "日本語",
        text: "荷物の重さは420グラムで、火曜日に中央倉庫から発送されました。",
      },
    ],
  },
]);

export const BASICS_CALIBRATION_PRESETS = Object.freeze([
  {
    id: "cal-fr-accent",
    label: "FR Accented",
    text: "Expérience géniale ! Qualité irréprochable et livraison très rapide.",
  },
  {
    id: "cal-fr-plain",
    label: "FR Unaccented Lower",
    text: "experience geniale ! qualite irreprochable et livraison tres rapide.",
  },
  {
    id: "cal-de-cased",
    label: "DE Cased Nouns",
    text: "Der Kundenservice war katastrophal und das Gerät funktioniert überhaupt nicht.",
  },
  {
    id: "cal-mixed",
    label: "Mixed Hedge (EN)",
    text: "The screen looks crisp, though battery life is shorter than advertised.",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze({
  multilingualCsv: {
    id: "multilingualCsv",
    label: "Global App-Store CSV (Ragged-Safe · 8 Langs)",
    format: "csv",
    content: [
      "review_id,lang,channel,review,region_note",
      'REV-101,en,iOS,"Battery lasts two full days and sync is instant!",US',
      'REV-102,es,Android,"El envío tardó diez días y la caja venía abierta","LATAM, priority"',
      'REV-103,fr,Web,"Service client réactif, remboursement reçu en 24 heures."',
      'REV-104,de,iOS,"Nach dem Update stürzt die Anmeldung jedes Mal ab.",DACH',
      'REV-105,ja,Android,"画面がとても見やすく、毎日の記録が楽しくなりました。",JP',
      'REV-106,zh,Web,"客服态度敷衍，退款流程拖了一个星期还没到账。",CN',
      'REV-107,ar,iOS,"المنتج ممتاز والسعر مناسب مقارنة بالمنافسين.",MENA',
      'REV-108,hi,Android,"ऐप का नया डिज़ाइन साफ़ है लेकिन ऑफ़लाइन मोड काम नहीं करता।",IN',
    ].join("\n"),
  },
  globalLines: {
    id: "globalLines",
    label: "Multilingual Support Queue (8 Lines)",
    format: "lines",
    content: [
      "Setup took three minutes and audio quality is crystal clear.",
      "La aplicación se cierra sola cada vez que intento pagar con tarjeta.",
      "Livraison conforme aux délais annoncés, emballage standard.",
      "Hervorragende Verarbeitung und sehr leiser Lüfter unter Last.",
      "説明書が分かりにくく、初期設定にとても時間がかかりました。",
      "物流很快，第二天早上就收到了，非常满意！",
      "التطبيق يتوقف عن العمل عند فتح صفحة الدفع.",
      "डिलीवरी समय पर हुई और पैकिंग भी सुरक्षित थी।",
    ].join("\n"),
  },
  globalJson: {
    id: "globalJson",
    label: "E-Commerce JSON Feed (6 Items)",
    format: "json",
    content: JSON.stringify(
      [
        {
          id: "ORD-501",
          lang: "en",
          review: "Noise cancellation blocks the entire subway commute effortlessly.",
        },
        {
          id: "ORD-502",
          lang: "es",
          review: "Excelente relación calidad-precio, volvería a comprarlo sin dudar.",
        },
        {
          id: "ORD-503",
          lang: "fr",
          review: "Le colis contenait le mauvais câble et personne ne répond au téléphone.",
        },
        {
          id: "ORD-504",
          lang: "de",
          review: "Die Bedienungsanleitung liegt in vier Sprachen bei.",
        },
        {
          id: "ORD-505",
          lang: "ja",
          review: "期待していたほど軽くなく、充電も少し遅いです。",
        },
        {
          id: "ORD-506",
          lang: "ar",
          review: "جودة الصوت ضعيفة والبطارية تنفد بسرعة كبيرة.",
        },
      ],
      null,
      2,
    ),
  },
});

export const WILD_PROBES = Object.freeze([
  {
    id: "sarcasm-irony",
    category: "Sarcasm & Irony",
    title: "1. Positive Lexicon + Irony Trap",
    hypothesis:
      "Surface words like 'great' and '5 stars' often fool distilled encoders despite obvious frustration.",
    text: "Oh great, another 3-hour outage right before checkout — 5 stars for wasting my evening!",
  },
  {
    id: "spanglish-switch",
    category: "Code-Switching (ES+EN)",
    title: "2. Spanglish Mixed-Grammar Review",
    hypothesis:
      "mBERT WordPiece shares subwords across Spanish and English, testing mid-clause sentiment fusion.",
    text:
      "El delivery estuvo super fast pero el packaging arrived completely roto, qué disappointment.",
  },
  {
    id: "franglais-switch",
    category: "Code-Switching (FR+EN)",
    title: "3. Franglais Positive-with-Caveat",
    hypothesis:
      "Mixed French/English tokens test whether the positive clause outweighs a mild bug caveat.",
    text: "Franchement cette update est really smooth, mais le checkout lag encore un peu parfois.",
  },
  {
    id: "romaji-japanese",
    category: "Transliteration (Romaji)",
    title: "4. Latinized Japanese (Romaji)",
    hypothesis:
      "mBERT saw far more Kana/Kanji than Romaji; compare whether Latinized Japanese loses polarity confidence.",
    text: "Kono apuri wa totemo benri de saikou desu! Maiban tsukatte imasu.",
  },
  {
    id: "negation-scope",
    category: "Negation Scope",
    title: "5. Double Negation & Litotes (ES)",
    hypothesis:
      "Negating a negative adjective ('no es malo') tests compositional polarity beyond bag-of-words.",
    text: "El hotel no es malo en absoluto, aunque tampoco diría que sea inolvidable.",
  },
  {
    id: "low-resource-script",
    category: "Non-Latin Script (HI)",
    title: "6. Devanagari Complaint (Hindi)",
    hypothesis:
      "Tests non-Latin WordPiece density and logit margin sharpness on Hindi Devanagari text.",
    text: "यह उत्पाद बिल्कुल बेकार है, दो दिन में ही काम करना बंद कर दिया।",
  },
]);

export const VOC_TOPIC_LABELS = Object.freeze([
  "Shipping & Delivery",
  "Product Quality",
  "Pricing & Billing",
  "Customer Support",
  "App & UX",
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "es-shipping",
    lang: "ES",
    label: "ES · Broken Delivery",
    text:
      "The courier left my package in the rain and the outer box arrived torn — El paquete llegó mojado y la caja rota.",
  },
  {
    id: "fr-ux",
    lang: "FR",
    label: "FR · Smooth App UX",
    text:
      "The mobile app checkout is super fast and intuitive — Cette application mobile est fluide, rapide et très intuitive.",
  },
  {
    id: "de-billing",
    lang: "DE",
    label: "DE · Billing Charge",
    text:
      "I was billed twice on my monthly subscription invoice — Mir wurde das monatliche Abo zweimal berechnet.",
  },
  {
    id: "ja-quality",
    lang: "JA",
    label: "JA · Build Quality",
    text:
      "Solid aluminum build quality and crisp headphones sound — アルミ筐体の品質が高く、音質も非常にクリアです。",
  },
  {
    id: "en-support",
    lang: "EN",
    label: "EN · Support Ticket",
    text:
      "Support closed my refund ticket three times without reading the attachment or calling back.",
  },
]);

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
 * Inspect raw class logits [z_pos, z_neu, z_neg] for margin, spread, and NaN count.
 */
export function computeLogitStats(rawLogits) {
  const arr = Array.isArray(rawLogits) ? rawLogits.map(Number) : [];
  const valid = arr.length === 3 && arr.every((v) => Number.isFinite(v));
  if (!valid) {
    return {
      logits: [0, 0, 0],
      byLabel: { positive: 0, neutral: 0, negative: 0 },
      logitMargin: 0,
      topLogit: 0,
      secondLogit: 0,
      nanCount: arr.filter((v) => !Number.isFinite(v)).length,
    };
  }
  const byLabel = {
    positive: arr[0],
    neutral: arr[1],
    negative: arr[2],
  };
  const sorted = [...arr].sort((a, b) => b - a);
  return {
    logits: arr,
    byLabel,
    logitMargin: sorted[0] - sorted[1],
    topLogit: sorted[0],
    secondLogit: sorted[1],
    nanCount: 0,
  };
}

/**
 * Normalize transformers.js text-classification output ({ top_k: 3 }) into canonical
 * { positive, neutral, negative } probabilities, net polarity, Shannon entropy, raw logit margin,
 * and real NaN score count.
 * Note: DistilBERT Multilingual Cased id2label is {0: positive, 1: neutral, 2: negative}.
 */
export function normalizeScores(rawRows, rawLogits = null) {
  const arr = Array.isArray(rawRows) ? rawRows : rawRows ? [rawRows] : [];
  const byLabel = { positive: 0, neutral: 0, negative: 0 };
  let nanCount = 0;

  for (const row of arr) {
    if (!row || typeof row !== "object") continue;
    const rawNum = Number(row.score);
    if (!Number.isFinite(rawNum)) {
      nanCount += 1;
    }
    const label = String(row.label ?? "").trim().toLowerCase();
    const mappedLabel = label === "label_0"
      ? "positive"
      : label === "label_1"
      ? "neutral"
      : label === "label_2"
      ? "negative"
      : label;
    if (mappedLabel in byLabel) {
      byLabel[mappedLabel] = clampProb(rawNum);
    }
  }

  let topLabel = "neutral";
  let topScore = -1;
  for (const k of LABEL_ORDER) {
    if (byLabel[k] > topScore) {
      topScore = byLabel[k];
      topLabel = k;
    }
  }
  if (topScore < 0) topScore = 0;

  const sum = byLabel.positive + byLabel.neutral + byLabel.negative;
  let entropyBits = 0;
  if (sum > 0) {
    for (const k of LABEL_ORDER) {
      const p = byLabel[k] / sum;
      if (p > 1e-12) entropyBits -= p * Math.log2(p);
    }
  }
  const normalizedEntropy = entropyBits / Math.log2(3);
  const netPolarity = byLabel.positive - byLabel.negative;
  const logitStats = rawLogits ? computeLogitStats(rawLogits) : null;
  if (logitStats) {
    nanCount += logitStats.nanCount;
  }

  return {
    byLabel,
    nanCount,
    topLabel,
    topScore,
    netPolarity,
    entropyBits,
    normalizedEntropy,
    rawLogits: logitStats ? logitStats.byLabel : null,
    logitsArray: logitStats ? logitStats.logits : null,
    logitMargin: logitStats ? logitStats.logitMargin : 0,
  };
}

/**
 * Compute cross-lingual polarity consistency across parallel translations of the same review.
 */
export function computeCrossLingualAlignment(scoredItems) {
  const list = Array.isArray(scoredItems) ? scoredItems : [];
  if (!list.length) {
    return {
      count: 0,
      dominantLabel: "neutral",
      agreementCount: 0,
      agreementPct: 0,
      meanNetPolarity: 0,
      spread: 0,
      totalNanCount: 0,
    };
  }

  const counts = { positive: 0, neutral: 0, negative: 0 };
  let minNet = Infinity;
  let maxNet = -Infinity;
  let netSum = 0;
  let totalNanCount = 0;

  for (const item of list) {
    const lbl = item.topLabel in counts ? item.topLabel : "neutral";
    counts[lbl] += 1;
    const net = Number(item.netPolarity ?? 0);
    netSum += net;
    if (net < minNet) minNet = net;
    if (net > maxNet) maxNet = net;
    totalNanCount += Number(item.nanCount ?? 0);
  }

  let dominantLabel = "neutral";
  let agreementCount = -1;
  for (const k of LABEL_ORDER) {
    if (counts[k] > agreementCount) {
      agreementCount = counts[k];
      dominantLabel = k;
    }
  }

  return {
    count: list.length,
    dominantLabel,
    agreementCount,
    agreementPct: Math.round((agreementCount / list.length) * 1000) / 10,
    meanNetPolarity: netSum / list.length,
    spread: Math.max(0, maxNet - minNet),
    totalNanCount,
  };
}

/**
 * Lightweight Unicode-script tagger for grouping unknown batch review lines without hardcoding text.
 */
export function detectScriptTag(text, explicitLang = "") {
  const lang = String(explicitLang ?? "").trim().toUpperCase();
  if (lang) return lang;
  const s = String(text ?? "");
  if (/[\u3040-\u30ff]/.test(s)) return "JA";
  if (/[\u4e00-\u9fff]/.test(s)) return "ZH";
  if (/[\u0600-\u06ff]/.test(s)) return "AR";
  if (/[\u0900-\u097f]/.test(s)) return "HI";
  if (/[\uac00-\ud7af]/.test(s)) return "KO";
  if (/[\u0400-\u04ff]/.test(s)) return "CYR";
  return "LATIN";
}

/**
 * Summarize scored batch reviews across languages/scripts for the Practical rollup table.
 */
export function summarizeLanguageRollup(rows) {
  const list = Array.isArray(rows) ? rows : [];
  const groups = new Map();

  for (const r of list) {
    const key = detectScriptTag(r.text, r.lang);
    let g = groups.get(key);
    if (!g) {
      g = {
        lang: key,
        count: 0,
        positiveCount: 0,
        neutralCount: 0,
        negativeCount: 0,
        netSum: 0,
        nanCount: 0,
      };
      groups.set(key, g);
    }
    g.count += 1;
    if (r.topLabel === "positive") g.positiveCount += 1;
    else if (r.topLabel === "negative") g.negativeCount += 1;
    else g.neutralCount += 1;
    g.netSum += Number(r.netPolarity ?? 0);
    g.nanCount += Number(r.nanCount ?? 0);
  }

  return [...groups.values()]
    .map((g) => ({
      lang: g.lang,
      count: g.count,
      positiveCount: g.positiveCount,
      neutralCount: g.neutralCount,
      negativeCount: g.negativeCount,
      meanNetPolarity: g.count > 0 ? g.netSum / g.count : 0,
      nanCount: g.nanCount,
    }))
    .sort((a, b) => b.count - a.count || a.lang.localeCompare(b.lang));
}

export function summarizeSentimentIndex(rows) {
  const list = Array.isArray(rows) ? rows : [];
  let positiveCount = 0;
  let neutralCount = 0;
  let negativeCount = 0;
  let netSum = 0;
  let entropySum = 0;
  let totalNanCount = 0;

  for (const r of list) {
    if (r.topLabel === "positive") positiveCount += 1;
    else if (r.topLabel === "negative") negativeCount += 1;
    else neutralCount += 1;
    netSum += Number(r.netPolarity ?? 0);
    entropySum += Number(r.entropyBits ?? 0);
    totalNanCount += Number(r.nanCount ?? 0);
  }

  const count = list.length;
  const meanNetPolarity = count > 0 ? netSum / count : 0;
  const meanEntropyBits = count > 0 ? entropySum / count : 0;
  const sentimentIndex = Math.round(((meanNetPolarity + 1) / 2) * 1000) / 10;

  return {
    count,
    positiveCount,
    neutralCount,
    negativeCount,
    meanNetPolarity,
    meanEntropyBits,
    sentimentIndex,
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
 * Parse lines, RFC 4180 CSV (with review column auto-picker), or JSON array into batch items.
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
    const langColIdx = table.headers.findIndex((h) => /\b(lang|language|locale)\b/i.test(h));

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
      const explicitLang = langColIdx >= 0 ? String(table.rows[r][langColIdx] ?? "").trim() : "";
      items.push({
        rowNumber: items.length + 1,
        lang: detectScriptTag(text, explicitLang),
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
      let explicitLang = "";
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
        explicitLang = String(entry.lang ?? entry.language ?? entry.locale ?? "").trim();
        const labelParts = [entry.id, entry.lang, entry.channel, entry.source]
          .filter((v) => v != null && String(v).trim() !== "")
          .map(String);
        if (labelParts.length) sourceLabel = labelParts.slice(0, 2).join(" · ");
      }
      if (!text) continue;
      items.push({
        rowNumber: items.length + 1,
        lang: detectScriptTag(text, explicitLang),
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
      lang: detectScriptTag(text),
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
 * Format a clean Markdown digest summarizing scored batch reviews and per-language sentiment rollup.
 */
export function formatBatchMarkdownDigest(snapshot) {
  const s = snapshot?.summary || summarizeSentimentIndex([]);
  const rollups = Array.isArray(snapshot?.langRollup) ? snapshot.langRollup : [];
  const rows = Array.isArray(snapshot?.rows) ? snapshot.rows : [];
  const lines = [
    "# Multilingual Review Sentiment Digest",
    "",
    `- **Upstream Model:** \`${UPSTREAM_MODEL_ID}\` (${MODEL_LICENSE})`,
    `- **ONNX Artifact:** \`${ONNX_MODEL_ID}\` (${WASM_SIZE_MB} MB WASM ${WASM_DTYPE})`,
    `- **Items Scored:** ${s.count} (${s.positiveCount} positive / ${s.neutralCount} neutral / ${s.negativeCount} negative)`,
    `- **Sentiment Index:** ${s.sentimentIndex.toFixed(1)} / 100 · **Mean Net Polarity:** ${
      formatSignedPts(s.meanNetPolarity)
    } · **NaN Count:** ${s.totalNanCount}`,
    "",
    "## Per-Language / Script Rollup",
    "",
    "| Language / Script | Reviews | Pos / Neu / Neg | Mean Net Polarity | NaN |",
    "| --- | ---: | ---: | ---: | ---: |",
    ...rollups.map((g) =>
      `| ${g.lang} | ${g.count} | ${g.positiveCount} / ${g.neutralCount} / ${g.negativeCount} | ${
        formatSignedPts(g.meanNetPolarity)
      } | ${g.nanCount} |`
    ),
    "",
    "## Sample Scored Reviews",
    "",
    ...rows.slice(0, 12).map((r) =>
      `- **#${r.rowNumber} [${r.lang}] ${r.topLabel.toUpperCase()} (${
        (Number(r[r.topLabel] ?? 0) * 100).toFixed(1)
      }%)**: ${String(r.text ?? "").replace(/\r?\n+/g, " ")}`
    ),
    "",
  ];
  return lines.join("\n");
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
 * Combine Stage 1 (Multilingual Sentiment) + Stage 2 (DeBERTa-v3 Zero-Shot VoC Issue Topic)
 * into a 2D Global Voice-of-Customer routing verdict.
 */
export function buildVocTriageVerdict(sentimentNorm, stage2Scored) {
  const polarity = sentimentNorm?.topLabel || "neutral";
  const net = Number(sentimentNorm?.netPolarity ?? 0);
  const topTopic = Array.isArray(stage2Scored) && stage2Scored.length
    ? stage2Scored[0]
    : { label: "App & UX", score: 0 };

  const deskAction = polarity === "negative"
    ? `Escalate negative ${topTopic.label} ticket (${
      (net * 100).toFixed(1)
    } pts) to priority regional queue.`
    : polarity === "positive"
    ? `Positive ${topTopic.label} feedback (+${
      (net * 100).toFixed(1)
    } pts) — tag for customer advocacy & product scorecard.`
    : `Neutral / factual ${topTopic.label} signal — log in global VoC telemetry.`;

  return {
    polarity,
    netPolarity: net,
    topicLabel: String(topTopic.label || "App & UX"),
    topicScore: Number(topTopic.score ?? 0),
    severity: polarity === "positive" ? "good" : polarity === "negative" ? "bad" : "accent",
    deskAction,
  };
}

/**
 * Format a [-1, +1] net polarity delta in percentage points without "-0.0" artifacts.
 */
export function formatSignedPts(netValue) {
  const pts = Number(netValue ?? 0) * 100;
  const clean = !Number.isFinite(pts) || Math.abs(pts) < 0.05 ? 0 : pts;
  return `${clean > 0 ? "+" : ""}${clean.toFixed(1)} pts`;
}
