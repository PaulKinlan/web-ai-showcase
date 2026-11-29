// Pure, browser-free domain logic, multilingual presets across 10+ languages and 6 scripts,
// SentencePiece ▁ token-piece helpers, softmax entropy & NaN checks, RFC 4180 ragged-safe CSV +
// JSON/TXT batch parsers, OWASP formula-safe CSV + Markdown exports, multilingual edge perturbations,
// and Stage 2 cross-lingual cosine semantic quality ranking for FacebookAI/xlm-roberta-base
// (loaded via Xenova/xlm-roberta-base, 297.4 MB total WASM q8 download, MIT license).

export const UPSTREAM_MODEL_ID = "FacebookAI/xlm-roberta-base";
export const ONNX_MODEL_ID = "Xenova/xlm-roberta-base";
export const MODEL_LICENSE = "MIT";
export const WASM_DTYPE = "q8";
export const ONNX_SIZE_BYTES = 280_308_773;
export const TOKENIZER_SIZE_BYTES = 17_082_660;
export const CONFIG_SIZE_BYTES = 1_102;
export const TOTAL_SIZE_BYTES = 297_392_535;
export const ONNX_SIZE_MB = 280.31;
export const WASM_SIZE_MB = 297.4;
export const MAX_SEQ_LEN = 512;
export const MAX_POSITION_EMBEDDINGS = 514;
export const VOCAB_SIZE = 250_002;
export const TOTAL_PARAMS_M = 278;
export const NUM_LAYERS = 12;
export const HIDDEN_SIZE = 768;
export const NUM_HEADS = 12;
export const LANGUAGES_COUNT = 100;
export const MASK_TOKEN = "<mask>";
export const MASK_TOKEN_ID = 250_001;
export const MAX_BATCH_ROWS = 60;

export const STAGE2_MODEL_ID = "Xenova/paraphrase-multilingual-MiniLM-L12-v2";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 118;
export const STAGE2_DIM = 384;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_SIZE_MB = 415.4;

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "250K SentencePiece Unigram",
    detail:
      "Shared 250,002-piece multilingual vocabulary across 100 languages (▁ marks word boundaries; mask_token = <mask>).",
  },
  {
    label: "12-Layer XLM-RoBERTa Base",
    detail:
      "278M total params (192M in embeddings), 768 hidden dim, 12 attention heads, 512 max tokens (280.31 MB q8 ONNX + 17.08 MB tokenizer).",
  },
  {
    label: "250K-Way MLM Softmax Head",
    detail:
      "Projects masked position hidden state over all 250,002 shared tokens simultaneously with no language-id flag.",
  },
  {
    label: "Cloze Telemetry & Entropy",
    detail:
      "Inspect top-k probabilities, raw logits, full-vocab Shannon entropy (bits), SentencePiece ▁ splits, and real nanCount.",
  },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "en-capital",
    lang: "en",
    label: "English (Latin)",
    script: "Latin",
    text: "Paris is the capital of <mask>.",
  },
  {
    id: "fr-capital",
    lang: "fr",
    label: "Français (Latin)",
    script: "Latin",
    text: "La capitale de la France est <mask>.",
  },
  {
    id: "es-sky",
    lang: "es",
    label: "Español (Latin)",
    script: "Latin",
    text: "El cielo durante el día es de color <mask>.",
  },
  {
    id: "de-capital",
    lang: "de",
    label: "Deutsch (Latin)",
    script: "Latin",
    text: "Die Hauptstadt von Deutschland ist <mask>.",
  },
  {
    id: "ja-capital",
    lang: "ja",
    label: "日本語 (Kanji/Kana)",
    script: "CJK / Kana",
    text: "日本の首都は<mask>です。",
  },
  {
    id: "zh-capital",
    lang: "zh",
    label: "中文 (Hanzi)",
    script: "Hanzi",
    text: "中国的首都是<mask>。",
  },
  {
    id: "ar-capital",
    lang: "ar",
    label: "العربية (Arabic RTL)",
    script: "Arabic",
    text: "عاصمة فرنسا هي <mask>.",
  },
  {
    id: "hi-capital",
    lang: "hi",
    label: "हिन्दी (Devanagari)",
    script: "Devanagari",
    text: "भारत की राजधानी <mask> है।",
  },
  {
    id: "ru-capital",
    lang: "ru",
    label: "Русский (Cyrillic)",
    script: "Cyrillic",
    text: "Москва — столица <mask>.",
  },
]);

export const BASICS_PARALLEL_FAMILIES = Object.freeze([
  {
    id: "geography",
    label: "Capital City Fact (EN / FR / DE / ES / JA / AR)",
    prompts: [
      { code: "EN", lang: "en", script: "Latin", text: "Tokyo is the capital of <mask>." },
      { code: "FR", lang: "fr", script: "Latin", text: "Tokyo est la capitale du <mask>." },
      { code: "DE", lang: "de", script: "Latin", text: "Tokio ist die Hauptstadt von <mask>." },
      { code: "ES", lang: "es", script: "Latin", text: "Tokio es la capital de <mask>." },
      { code: "JA", lang: "ja", script: "CJK/Kana", text: "日本の首都は<mask>です。" },
      { code: "AR", lang: "ar", script: "Arabic", text: "طوكيو هي عاصمة <mask>." },
    ],
  },
  {
    id: "weather",
    label: "Everyday Cloze Verb (EN / FR / DE / ES / JA / AR)",
    prompts: [
      { code: "EN", lang: "en", script: "Latin", text: "In summer the weather is very <mask>." },
      { code: "FR", lang: "fr", script: "Latin", text: "En été, il fait très <mask>." },
      { code: "DE", lang: "de", script: "Latin", text: "Im Sommer ist das Wetter sehr <mask>." },
      { code: "ES", lang: "es", script: "Latin", text: "En verano el clima es muy <mask>." },
      { code: "JA", lang: "ja", script: "CJK/Kana", text: "夏はとても<mask>です。" },
      { code: "AR", lang: "ar", script: "Arabic", text: "في الصيف يكون الطقس <mask> جداً." },
    ],
  },
  {
    id: "science",
    label: "Science Knowledge (EN / FR / DE / ES / JA / AR)",
    prompts: [
      { code: "EN", lang: "en", script: "Latin", text: "The Earth revolves around the <mask>." },
      { code: "FR", lang: "fr", script: "Latin", text: "La Terre tourne autour du <mask>." },
      { code: "DE", lang: "de", script: "Latin", text: "Die Erde dreht sich um die <mask>." },
      { code: "ES", lang: "es", script: "Latin", text: "La Tierra gira alrededor del <mask>." },
      { code: "JA", lang: "ja", script: "CJK/Kana", text: "地球は<mask>の周りを回っています。" },
      { code: "AR", lang: "ar", script: "Arabic", text: "تدور الأرض حول <mask>." },
    ],
  },
]);

export const BASICS_SPLIT_PROBES = Object.freeze([
  {
    id: "en-compound",
    label: "English Whole-Word vs Prefix-Split",
    wholePrompt: "She bought a new <mask> for her morning coffee.",
    splitPrompt: "She bought a new coffee<mask> for her desk.",
    note:
      "Whole-word slots expect a ▁-prefixed word token, whereas suffix slots constrain candidates to continuation subwords without ▁.",
  },
  {
    id: "de-compound",
    label: "German Compound Word Sensitivity",
    wholePrompt: "Der Fahrer wartet vor dem <mask> in Berlin.",
    splitPrompt: "Der Fahrer wartet vor dem Haupt<mask> in Berlin.",
    note:
      "German compounds split across SentencePiece pieces; giving 'Haupt' narrows the <mask> sharply to '-bahnhof' / '-eingang'.",
  },
  {
    id: "fr-elision",
    label: "French Apostrophe Boundary vs Full Word",
    wholePrompt: "Nous avons visité <mask> pendant les vacances.",
    splitPrompt: "Nous avons visité l'<mask> pendant les vacances.",
    note:
      "French elision l' forces vowel-initial nouns (hôtel, île, exposition) into the top predictions.",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze({
  tmLines: {
    id: "tmLines",
    label: "Multilingual TM Blank-Fill (8 languages)",
    format: "lines",
    content: [
      "Click <mask> to save your changes before closing the browser tab.",
      "Veuillez vérifier votre adresse <mask> avant de continuer.",
      "Bitte geben Sie Ihr <mask> ein, um sich anzumelden.",
      "El archivo seleccionado supera el tamaño <mask> permitido.",
      "パスワードを<mask>した場合は、管理者にお問い合わせください。",
      "يرجى إدخال رمز <mask> المرسل إلى هاتفك.",
      "अपना खाता सुरक्षित रखने के लिए मजबूत <mask> चुनें।",
      "Пожалуйста, проверьте подключение к <mask> и повторите попытку.",
    ].join("\n"),
  },
  tmCsv: {
    id: "tmCsv",
    label: "Ragged Localization CSV (6 rows)",
    format: "csv",
    content: [
      "entry_id,locale,domain,masked_sentence,glossary_note",
      'TM-101,en-US,Auth,"Enter the six-digit verification <mask> sent to your email.",security-ui',
      'TM-102,fr-FR,Billing,"Votre paiement a été <mask> avec succès."', // ragged: missing 5th cell
      'TM-103,de-DE,Storage,"Der lokale Cache benötigt mindestens 300 MB freien <mask>.",quota-msg',
      'TM-104,es-ES,Editor,"Arrastra un archivo ""CSV"" o <mask> aquí para comenzar.",upload-hint',
      'TM-105,ja-JP,Status,"モデルのダウンロードが<mask>しました。",toast-banner',
      'TM-106,ar-EG,Privacy,"تتم معالجة جميع البيانات محلياً داخل <mask>.",on-device-claim',
    ].join("\n"),
  },
  tmJson: {
    id: "tmJson",
    label: "i18n JSON Glossary Batch (5 items)",
    format: "json",
    content: JSON.stringify(
      [
        {
          id: "I18N-01",
          locale: "en",
          text: "No data leaves your <mask> during inference.",
        },
        {
          id: "I18N-02",
          locale: "fr",
          text: "Les modèles sont stockés dans le <mask> du navigateur.",
        },
        {
          id: "I18N-03",
          locale: "de",
          text: "Wählen Sie eine Sprache aus dem <mask> aus.",
        },
        {
          id: "I18N-04",
          locale: "es",
          text: "Puedes cancelar el proceso en cualquier <mask>.",
        },
        {
          id: "I18N-05",
          locale: "ru",
          text: "Все вычисления выполняются локально в вашем <mask>.",
        },
      ],
      null,
      2,
    ),
  },
});

export const WILD_STRESS_GROUPS = Object.freeze([
  {
    id: "code-switching",
    title: "1. Multilingual Code-Switching & Mixed Scripts",
    description:
      "Because all 100 languages share one 250,002-piece SentencePiece space, mixed-script sentences activate cross-lingual predictions without any language tag.",
    cases: [
      {
        id: "cs-en-ja",
        label: "EN + Kanji Switch",
        text: "Last spring I flew to 東京 and ate fresh <mask> at Tsukiji.",
      },
      {
        id: "cs-es-en",
        label: "Spanglish Tech Switch",
        text: "El equipo desplegó un <mask> fix para el servidor en producción.",
      },
      {
        id: "cs-fr-en",
        label: "FR + English Loan",
        text: "J'ai envoyé le <mask> final sur Slack avant la réunion.",
      },
    ],
  },
  {
    id: "rtl-diacritics",
    title: "2. RTL Punctuation & Diacritic Sensitivity",
    description:
      "Test how Arabic right-to-left punctuation spacing and stripped Latin diacritics shift SentencePiece tokenization and top-1 predictions.",
    cases: [
      {
        id: "rtl-period",
        label: "Arabic RTL With Period",
        text: "عاصمة فرنسا هي <mask>.",
      },
      {
        id: "rtl-bare",
        label: "Arabic RTL Without Period",
        text: "عاصمة فرنسا هي <mask>",
      },
      {
        id: "fr-accented",
        label: "French Accented (café / très)",
        text: "Le café du matin est très <mask>.",
      },
      {
        id: "fr-stripped",
        label: "French Stripped (cafe / tres)",
        text: "Le cafe du matin est tres <mask>.",
      },
    ],
  },
  {
    id: "numbers-emoji",
    title: "3. Numbers, Units & Rare / Unsupported Emojis",
    description:
      "Probe structured digits/units and emojis (SentencePiece maps unseen emojis to <unk> or byte-fallback-free unknown tokens).",
    cases: [
      {
        id: "num-time",
        label: "24h Time Slot",
        text: "The express train departs at 14:<mask> every weekday.",
      },
      {
        id: "num-unit",
        label: "Temperature Unit",
        text: "Pure water boils at 100 degrees <mask> at sea level.",
      },
      {
        id: "emoji-food",
        label: "Emoji Context Cloze",
        text: "Tonight we ordered hot pizza 🍕 and cold <mask> 🥤.",
      },
    ],
  },
  {
    id: "multi-mask",
    title: "4. Multiple <mask> Tokens in One Sentence",
    description:
      "XLM-RoBERTa predicts each <mask> position conditionally from the unmasked context in a single encoder pass (independent per-slot softmax).",
    cases: [
      {
        id: "mm-country-lang",
        label: "Dual-Mask Country & Language",
        text: "In <mask>, most people speak <mask> at home.",
      },
      {
        id: "mm-capitals",
        label: "Dual-Mask Capitals",
        text: "Paris is in <mask> and Berlin is in <mask>.",
      },
    ],
  },
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "mm-fr-capital",
    label: "FR Capital vs EN Reference",
    lang: "fr",
    script: "Latin",
    referenceText: "The capital of France is Paris.",
    maskedText: "La capitale de la France est <mask>.",
    note:
      "Stage 1 often ranks grammatical 'la' above factual 'Paris'; Stage 2 cross-lingual MiniLM cosine reranks 'Paris' to #1.",
  },
  {
    id: "mm-ar-capital",
    label: "AR Capital vs EN Reference",
    lang: "ar",
    script: "Arabic RTL",
    referenceText: "The capital of France is Paris.",
    maskedText: "عاصمة فرنسا هي <mask>.",
    note:
      "Tests cross-script Arabic RTL cloze completion verified against an English semantic reference in 384-d MiniLM space.",
  },
  {
    id: "mm-ja-capital",
    label: "JA Capital vs EN Reference",
    lang: "ja",
    script: "CJK/Kana",
    referenceText: "The capital of Japan is Tokyo.",
    maskedText: "日本の首都は<mask>です。",
    note:
      "Compares cross-script Japanese completion candidates against the English semantic reference.",
  },
  {
    id: "mm-de-science",
    label: "DE Astronomy vs EN Reference",
    lang: "de",
    script: "Latin",
    referenceText: "The Earth orbits around the Sun.",
    maskedText: "Die Erde dreht sich um die <mask>.",
    note:
      "Verifies whether Stage 1's top German noun preserves the astronomical meaning of the English reference.",
  },
  {
    id: "mm-es-climate",
    label: "ES Summer Weather vs EN Reference",
    lang: "es",
    script: "Latin",
    referenceText: "In summer the weather is very hot and sunny.",
    maskedText: "En verano el clima es muy <mask>.",
    note:
      "Evaluates adjective candidates ('caluroso', 'cálido', 'frío') by semantic proximity to the English reference.",
  },
]);

// ── Mask & SentencePiece Helpers ────────────────────────────────────────────

export function countMaskTokens(text) {
  const s = String(text ?? "");
  let count = 0;
  let idx = 0;
  while ((idx = s.indexOf(MASK_TOKEN, idx)) !== -1) {
    count += 1;
    idx += MASK_TOKEN.length;
  }
  return count;
}

export function validateClozeText(text, { requireSingle = false } = {}) {
  const src = String(text ?? "");
  const trimmed = src.trim();
  if (!trimmed) {
    return { ok: false, maskCount: 0, error: "Enter a sentence containing <mask>." };
  }
  const maskCount = countMaskTokens(src);
  if (maskCount === 0) {
    return {
      ok: false,
      maskCount: 0,
      error: "Include at least one exact <mask> token (XLM-RoBERTa uses <mask>, not [MASK]).",
    };
  }
  if (requireSingle && maskCount > 1) {
    return {
      ok: false,
      maskCount,
      error:
        `Found ${maskCount} <mask> tokens — keep exactly 1 <mask> token on this workbench (use Wild Lab for multi-<mask>).`,
    };
  }
  return { ok: true, maskCount, error: "" };
}

export function formatSentencePieceDisplay(tokenStr, rawPiece = "") {
  const piece = String(rawPiece ?? "");
  const rawStr = String(tokenStr ?? "");
  const cleaned = (rawStr || piece.replace(/\u2581/g, " ")).trim();
  const isWordStart = piece.startsWith("\u2581");
  if (!cleaned) {
    if (piece === "\u2581" || rawStr === "\u2581") {
      return {
        display: "▁ (space)",
        isWordStart: true,
        isSpaceMarker: true,
        rawPiece: piece || "\u2581",
      };
    }
    return { display: piece || "<empty>", isWordStart, isSpaceMarker: false, rawPiece: piece };
  }
  return {
    display: cleaned,
    isWordStart,
    isSpaceMarker: false,
    rawPiece: piece || cleaned,
  };
}

export function buildSubwordChips(rawPieces = []) {
  const list = Array.isArray(rawPieces) ? rawPieces : [];
  return list.map((item, index) => {
    const id = Number(item?.id ?? -1);
    const piece = String(item?.piece ?? "");
    const isMask = piece === MASK_TOKEN || id === MASK_TOKEN_ID;
    const isSpecial = piece === "<s>" || piece === "</s>" || piece === "<pad>" ||
      piece === "<unk>" || isMask;
    const isWordStart = !isSpecial && piece.startsWith("\u2581");
    const display = isSpecial ? piece : piece === "\u2581" ? "▁" : piece;
    return {
      index,
      id,
      piece,
      display,
      isMask,
      isSpecial,
      isWordStart,
      isContinuation: !isSpecial && !isWordStart,
    };
  });
}

export function computeDistributionMetrics(predictions = [], fullVocabEntropyBits = null) {
  const list = Array.isArray(predictions) ? predictions : [];
  let nanCount = 0;
  let topkMass = 0;
  let approxEntropyBits = 0;
  const normalized = list.map((p, idx) => {
    const probRaw = Number(p?.prob ?? p?.score);
    const logitRaw = p?.rawLogit != null
      ? Number(p.rawLogit)
      : (p?.logit != null ? Number(p.logit) : null);
    if (!Number.isFinite(probRaw)) nanCount += 1;
    if (logitRaw !== null && !Number.isFinite(logitRaw)) nanCount += 1;
    const prob = Number.isFinite(probRaw) && probRaw >= 0 ? probRaw : 0;
    topkMass += prob;
    if (prob > 0) approxEntropyBits -= prob * Math.log2(prob);
    const fmt = formatSentencePieceDisplay(
      p?.token_str ?? (typeof p?.token === "string" ? p.token : ""),
      p?.rawPiece ?? "",
    );
    const tid = Number(p?.tokenId ?? (typeof p?.token === "number" ? p.token : -1));
    return {
      rank: idx + 1,
      tokenId: Number.isFinite(tid) ? tid : -1,
      token: fmt.display,
      rawPiece: fmt.rawPiece,
      isWordStart: fmt.isWordStart,
      isSpaceMarker: fmt.isSpaceMarker,
      prob,
      logit: logitRaw !== null && Number.isFinite(logitRaw) ? logitRaw : null,
      sequence: String(p?.sequence ?? ""),
    };
  });

  if (fullVocabEntropyBits != null && !Number.isFinite(fullVocabEntropyBits)) {
    nanCount += 1;
  }

  const entropyBits = Number.isFinite(fullVocabEntropyBits)
    ? fullVocabEntropyBits
    : approxEntropyBits;
  const top = normalized[0] || null;
  return {
    predictions: normalized,
    topToken: top ? top.token : "–",
    topProb: top ? top.prob : 0,
    topLogit: top ? top.logit : null,
    topkMass: Math.min(1, topkMass),
    entropyBits,
    nanCount,
  };
}

export function applyFillMaskSlot(maskedText, replacementToken) {
  const src = String(maskedText ?? "");
  const tok = String(replacementToken ?? "").replace(/\u2581/g, " ").trim();
  if (!src.includes(MASK_TOKEN)) return src;
  return src.replace(MASK_TOKEN, tok || " ").replace(/\s+([.,!?;:。、])/g, "$1").trim();
}

export function analyzeCrossScriptAgreement(rows = []) {
  const list = Array.isArray(rows) ? rows : [];
  let totalMs = 0;
  let totalNan = 0;
  let entropySum = 0;
  let top1MassSum = 0;
  const topTokens = new Map();

  for (const r of list) {
    totalMs += Number(r?.ms ?? 0);
    totalNan += Number(r?.nanCount ?? 0);
    entropySum += Number(r?.entropyBits ?? 0);
    const p1 = r?.predictions?.[0];
    if (p1) {
      top1MassSum += Number(p1.prob ?? 0);
      const key = String(p1.token || "").toLowerCase();
      topTokens.set(key, (topTokens.get(key) || 0) + 1);
    }
  }

  let modalToken = "–";
  let modalCount = 0;
  for (const [tok, cnt] of topTokens.entries()) {
    if (cnt > modalCount) {
      modalToken = tok;
      modalCount = cnt;
    }
  }

  const count = list.length;
  return {
    count,
    meanTop1Prob: count ? top1MassSum / count : 0,
    meanEntropyBits: count ? entropySum / count : 0,
    totalMs,
    totalNan,
    modalToken,
    modalCount,
  };
}

export function analyzeSubwordSensitivity(wholeResult, splitResult) {
  const wTop = wholeResult?.predictions?.[0] || null;
  const sTop = splitResult?.predictions?.[0] || null;
  const wProb = Number(wTop?.prob ?? 0);
  const sProb = Number(sTop?.prob ?? 0);
  const wEnt = Number(wholeResult?.entropyBits ?? 0);
  const sEnt = Number(splitResult?.entropyBits ?? 0);
  return {
    wholeTopToken: wTop?.token ?? "–",
    wholeTopProb: wProb,
    splitTopToken: sTop?.token ?? "–",
    splitTopProb: sProb,
    probShift: sProb - wProb,
    entropyDeltaBits: sEnt - wEnt,
    nanCount: Number(wholeResult?.nanCount ?? 0) + Number(splitResult?.nanCount ?? 0),
  };
}

// ── RFC 4180 Ragged-Safe CSV & Batch Input Parsers ──────────────────────────

export function parseCsvRows(csvText) {
  const src = String(csvText ?? "").replace(/^\uFEFF/, "");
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
      if (src[i + 1] === "\n") i += 1;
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
    throw new Error("Malformed CSV: unclosed quote before end of file.");
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => String(c).trim() !== ""));
}

export function normalizeCsvRow(row, targetLen) {
  const out = new Array(targetLen);
  for (let i = 0; i < targetLen; i++) {
    out[i] = String(row?.[i] ?? "");
  }
  return out;
}

const MASK_COL_HINT_RE =
  /^(?:masked_sentence|masked|cloze|sentence|text|prompt|utterance|phrase|source)$/i;
const LOCALE_COL_HINT_RE = /^(?:locale|lang|language|region|domain)$/i;

export function inspectCsvTable(csvText) {
  const rows = parseCsvRows(csvText);
  if (rows.length < 2) {
    throw new Error("CSV must contain a header row and at least 1 data row.");
  }
  const rawHeaders = rows[0].map((h, idx) => String(h ?? "").trim() || `column_${idx + 1}`);
  const colCount = Math.max(...rows.map((r) => r.length));
  const headers = Array.from({ length: colCount }, (_, i) => rawHeaders[i] || `column_${i + 1}`);
  const dataRows = rows.slice(1).map((r) => normalizeCsvRow(r, colCount));

  let bestIdx = 0;
  let bestScore = -1;
  let localeIdx = -1;

  for (let c = 0; c < colCount; c++) {
    const h = headers[c];
    if (localeIdx < 0 && LOCALE_COL_HINT_RE.test(h)) localeIdx = c;
    let maskHits = 0;
    let totalLen = 0;
    for (const r of dataRows) {
      const val = String(r[c] ?? "").trim();
      if (val.includes(MASK_TOKEN)) maskHits += 1;
      totalLen += val.length;
    }
    const hintBonus = MASK_COL_HINT_RE.test(h) ? 100 : 0;
    const score = maskHits * 500 + hintBonus + totalLen / Math.max(1, dataRows.length);
    if (score > bestScore) {
      bestScore = score;
      bestIdx = c;
    }
  }

  return {
    headers,
    rows: dataRows,
    suggestedColIndex: bestIdx,
    localeColIndex: localeIdx,
  };
}

export function parseBatchInput(
  rawText,
  format = "lines",
  { textColIndex = null, maxRows = MAX_BATCH_ROWS } = {},
) {
  const src = String(rawText ?? "").trim();
  if (!src) {
    throw new Error("Batch input is empty.");
  }

  const items = [];
  if (format === "csv") {
    const table = inspectCsvTable(src);
    const colIdx = textColIndex != null && textColIndex >= 0 && textColIndex < table.headers.length
      ? textColIndex
      : table.suggestedColIndex;
    const idCol = table.headers.findIndex((h) => /^(?:id|entry_id|row_id|key)$/i.test(h));
    for (let i = 0; i < table.rows.length && items.length < maxRows; i++) {
      const r = table.rows[i];
      const text = String(r[colIdx] ?? "").trim();
      if (!text) continue;
      const sourceLabel = idCol >= 0 && r[idCol] ? String(r[idCol]).trim() : `row-${i + 1}`;
      const locale = table.localeColIndex >= 0 && r[table.localeColIndex]
        ? String(r[table.localeColIndex]).trim()
        : "";
      items.push({
        rowNumber: items.length + 1,
        sourceLabel,
        locale,
        text,
      });
    }
    if (!items.length) {
      throw new Error(`Selected CSV column "${table.headers[colIdx]}" has no non-empty rows.`);
    }
    return { format: "csv", items, selectedColName: table.headers[colIdx] };
  }

  if (format === "json") {
    let parsed;
    try {
      parsed = JSON.parse(src);
    } catch (err) {
      throw new Error(`Invalid JSON: ${err?.message ?? err}`);
    }
    const arr = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.items)
      ? parsed.items
      : Array.isArray(parsed?.rows)
      ? parsed.rows
      : null;
    if (!arr) {
      throw new Error(
        "JSON must be an array of strings or objects with a text/masked_sentence field.",
      );
    }
    for (let i = 0; i < arr.length && items.length < maxRows; i++) {
      const entry = arr[i];
      const text = typeof entry === "string"
        ? entry.trim()
        : String(entry?.masked_sentence ?? entry?.sentence ?? entry?.text ?? entry?.prompt ?? "")
          .trim();
      if (!text) continue;
      const sourceLabel = typeof entry === "object" && entry !== null
        ? String(entry.id ?? entry.sourceLabel ?? `item-${i + 1}`)
        : `item-${i + 1}`;
      const locale = typeof entry === "object" && entry !== null
        ? String(entry.locale ?? entry.lang ?? "")
        : "";
      items.push({
        rowNumber: items.length + 1,
        sourceLabel,
        locale,
        text,
      });
    }
    if (!items.length) {
      throw new Error("JSON array contained no non-empty masked sentences.");
    }
    return { format: "json", items };
  }

  const lines = src.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  for (let i = 0; i < lines.length && items.length < maxRows; i++) {
    items.push({
      rowNumber: items.length + 1,
      sourceLabel: `line-${i + 1}`,
      locale: "",
      text: lines[i],
    });
  }
  if (!items.length) {
    throw new Error("No non-empty lines found.");
  }
  return { format: "lines", items };
}

export function summarizeBatchResults(rows = []) {
  const list = Array.isArray(rows) ? rows : [];
  let validMasks = 0;
  let skippedNoMask = 0;
  let totalMs = 0;
  let totalNan = 0;
  let top1ProbSum = 0;
  let entropySum = 0;

  for (const r of list) {
    totalMs += Number(r?.ms ?? 0);
    totalNan += Number(r?.nanCount ?? 0);
    if (r?.status === "ok") {
      validMasks += 1;
      top1ProbSum += Number(r?.topProb ?? 0);
      entropySum += Number(r?.entropyBits ?? 0);
    } else {
      skippedNoMask += 1;
    }
  }

  return {
    count: list.length,
    validMasks,
    skippedNoMask,
    meanTop1Prob: validMasks ? top1ProbSum / validMasks : 0,
    meanEntropyBits: validMasks ? entropySum / validMasks : 0,
    totalMs,
    totalNan,
  };
}

// ── OWASP Formula-Safe CSV & Markdown / JSON Exports ────────────────────────

const FORMULA_TRIGGER_RE = /^[\t\r\n ]*[=+\-@\t\r]/;

export function csvCell(value) {
  const raw = String(value ?? "");
  const safe = FORMULA_TRIGGER_RE.test(raw) ? `'${raw}` : raw;
  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function formatExportCsv(rows = [], columns = []) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [cols.map((c) => csvCell(c)).join(",")];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((c) => csvCell(row?.[c] ?? "")).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(payload, null, 2) + "\n";
}

function mdEscape(s) {
  return String(s ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
}

export function formatBatchMarkdownReport(summary, rows = []) {
  const s = summary || summarizeBatchResults(rows);
  const bt = "`";
  const lines = [
    "# XLM-RoBERTa Base Multilingual Cloze Report",
    "",
    `- **Upstream model:** ${bt}${UPSTREAM_MODEL_ID}${bt} (${MODEL_LICENSE})`,
    `- **ONNX artifact:** ${bt}${ONNX_MODEL_ID}${bt} (${WASM_DTYPE}, ~${WASM_SIZE_MB} MB WASM)`,
    `- **Rows processed:** ${s.count} (${s.validMasks} filled, ${s.skippedNoMask} missing ${bt}<mask>${bt})`,
    `- **Mean top-1 probability:** ${(s.meanTop1Prob * 100).toFixed(1)}% · **Mean entropy:** ${
      s.meanEntropyBits.toFixed(3)
    } bits · **NaN count:** ${s.totalNan}`,
    "",
    "| # | Source | Locale | Top-1 Fill | Prob | Entropy (bits) | Completed Sentence |",
    "| ---: | :--- | :--- | :--- | ---: | ---: | :--- |",
  ];
  for (const r of Array.isArray(rows) ? rows : []) {
    const probText = r.status === "ok" ? `${(r.topProb * 100).toFixed(1)}%` : "–";
    const entText = r.status === "ok" ? r.entropyBits.toFixed(3) : "–";
    lines.push(
      `| ${r.rowNumber} | ${mdEscape(r.sourceLabel)} | ${mdEscape(r.locale || "auto")} | ${bt}${
        mdEscape(r.topToken || "–")
      }${bt} | ${probText} | ${entText} | ${mdEscape(r.completedText || r.text)} |`,
    );
  }
  return lines.join("\n") + "\n";
}

// ── Wild Multilingual Perturbations & Stage 2 Quality Ranking ───────────────

export function applyWildPerturbation(text, mode = "strip-diacritics") {
  const src = String(text ?? "");
  if (!src) return "";
  if (mode === "strip-diacritics") {
    return src.normalize("NFD").replace(/\p{Diacritic}/gu, "").normalize("NFC");
  }
  if (mode === "drop-final-punct") {
    return src.replace(/[.!?。؟]+$/u, "").trim();
  }
  if (mode === "wrap-emoji") {
    return `✨ ${src.trim()} 🔥`;
  }
  if (mode === "double-mask") {
    if (countMaskTokens(src) >= 2) return src;
    const idx = src.indexOf(MASK_TOKEN);
    if (idx === -1) return `${src} ${MASK_TOKEN} ${MASK_TOKEN}`.trim();
    return src.replace(MASK_TOKEN, `${MASK_TOKEN} ${MASK_TOKEN}`);
  }
  if (mode === "ascii-digits-to-words") {
    return src.replace(/\b100\b/g, "hundred").replace(/\b14:00\b/g, "fourteen");
  }
  return src;
}

export function rankClozeSemanticQuality(
  s1Predictions = [],
  s2Scores = [],
  maskedText = "",
  referenceText = "",
) {
  const scoreMap = new Map();
  for (const sc of Array.isArray(s2Scores) ? s2Scores : []) {
    scoreMap.set(String(sc?.code ?? ""), sc);
  }

  let nanCount = 0;
  const rows = (Array.isArray(s1Predictions) ? s1Predictions : []).map((pred, idx) => {
    const code = `cand-${idx + 1}`;
    const s2 = scoreMap.get(code) || null;
    const mlmProb = Number.isFinite(Number(pred?.prob)) ? Number(pred.prob) : 0;
    const rawCos = s2 ? Number(s2.cosine) : null;
    if (rawCos !== null && !Number.isFinite(rawCos)) nanCount += 1;
    const cosine = rawCos !== null && Number.isFinite(rawCos) ? rawCos : 0;
    const combinedScore = s2 ? (0.45 * mlmProb + 0.55 * Math.max(0, cosine)) : mlmProb;
    const completed = applyFillMaskSlot(maskedText, pred?.token ?? "");
    let qualityLabel = "Low Semantic Match";
    let badgeClass = "bad";
    if (cosine >= 0.72) {
      qualityLabel = "Semantically Faithful";
      badgeClass = "good";
    } else if (cosine >= 0.48) {
      qualityLabel = "Partial / Grammatical";
      badgeClass = "warn";
    }
    return {
      code,
      s1Rank: idx + 1,
      token: pred?.token ?? "–",
      rawPiece: pred?.rawPiece ?? "",
      mlmProb,
      logit: pred?.logit ?? null,
      cosine,
      combinedScore,
      completed,
      qualityLabel,
      badgeClass,
    };
  });

  const reranked = [...rows].sort((a, b) => b.combinedScore - a.combinedScore);
  reranked.forEach((r, idx) => {
    r.s2Rank = idx + 1;
    r.rankDelta = r.s1Rank - r.s2Rank;
  });

  return {
    maskedText,
    referenceText,
    rows: reranked,
    topSemantic: reranked[0] || null,
    nanCount,
  };
}
