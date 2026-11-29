// Pure, browser-free domain logic, 102-language mBERT Uncased presets, WordPiece ## continuation &
// case-folding / diacritic-normalization invariance diagnostics, script fertility metrics, raw logit &
// full-vocab entropy / top-k concentration, gender/occupation log-odds bias helpers, RFC 4180 ragged-safe
// CSV + JSON/TXT batch parsers, OWASP formula-safe CSV + Markdown exports, and Stage 2 Sentiment Shift
// Audit helpers for google-bert/bert-base-multilingual-uncased (loaded via
// Xenova/bert-base-multilingual-uncased, 171.59 MB WASM q8 download, Apache-2.0 license).

export const UPSTREAM_MODEL_ID = "google-bert/bert-base-multilingual-uncased";
export const ONNX_MODEL_ID = "Xenova/bert-base-multilingual-uncased";
export const MODEL_LICENSE = "apache-2.0";
export const MODEL_LICENSE_LABEL = "Apache-2.0";
export const PIPELINE_TASK = "fill-mask";
export const WASM_DTYPE = "q8";
export const ONNX_SIZE_BYTES = 169_024_183; // onnx/model_quantized.onnx (?blobs=true)
export const TOKENIZER_SIZE_BYTES = 2_563_370; // tokenizer.json (?blobs=true)
export const CONFIG_SIZE_BYTES = 1_125; // config.json (811) + tokenizer_config.json (314)
export const TOTAL_SIZE_BYTES = 171_588_678;
export const ONNX_SIZE_MB = 169.02;
export const WASM_SIZE_MB = 171.59;
export const MAX_SEQ_LEN = 512;
export const VOCAB_SIZE = 105_879;
export const NUM_LAYERS = 12;
export const HIDDEN_SIZE = 768;
export const INTERMEDIATE_SIZE = 3072;
export const NUM_HEADS = 12;
export const LANGUAGES_COUNT = 102;
export const DO_LOWER_CASE = true;
export const STRIP_ACCENTS = null;
export const TOKENIZE_CHINESE_CHARS = true;
export const MASK_TOKEN = "[MASK]";
export const MASK_TOKEN_ID = 103;
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;
export const UNK_TOKEN_ID = 100;
export const PAD_TOKEN_ID = 0;
export const MAX_BATCH_ROWS = 60;

// Stage 2 sibling model (119,547 cased WordPiece) reused for multilingual sentiment shift auditing.
export const STAGE2_UPSTREAM_ID = "lxyuan/distilbert-base-multilingual-cased-sentiments-student";
export const STAGE2_MODEL_ID = "Xenova/distilbert-base-multilingual-cased-sentiments-student";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 135.95;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_SIZE_MB = 307.54; // 171.59 + 135.95

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "105.9K Uncased WordPiece",
    detail:
      "105,879-token multilingual uncased vocabulary (do_lower_case: true, strip_accents: null, tokenize_chinese_chars: true, [MASK] ID 103).",
  },
  {
    label: "12-Layer BertForMaskedLM",
    detail:
      "12 layers, 12 heads, 768 hidden dim, 512 max tokens (169.02 MB q8 ONNX + 2.56 MB tokenizer + 1,125 B configs = 171.59 MB).",
  },
  {
    label: "105.9K MLM Softmax Head",
    detail:
      "BertForMaskedLM projects each [MASK] hidden state across all 105,879 uncased WordPiece subwords across 102 languages.",
  },
  {
    label: "Logits, Entropy & Fertility",
    detail:
      "Inspect top-k probabilities, raw logits, full-vocab Shannon entropy (bits), ## continuation share, [UNK] gaps, and nanCount.",
  },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "en-capital",
    lang: "en",
    label: "English (Latin)",
    script: "Latin",
    text: "Paris is the capital of [MASK].",
  },
  {
    id: "fr-diacritic",
    lang: "fr",
    label: "Français (Accents Folded)",
    script: "Latin",
    text: "L'élève a acheté du [MASK] à la boulangerie.",
  },
  {
    id: "es-travel",
    lang: "es",
    label: "Español (Uncased)",
    script: "Latin",
    text: "El año pasado viajamos a [MASK] en verano.",
  },
  {
    id: "de-capital",
    lang: "de",
    label: "Deutsch (Nouns Folded)",
    script: "Latin",
    text: "Die Hauptstadt von Deutschland ist [MASK].",
  },
  {
    id: "pl-capital",
    lang: "pl",
    label: "Polski (Diacritics)",
    script: "Latin",
    text: "Stolicą Polski jest [MASK].",
  },
  {
    id: "vi-coffee",
    lang: "vi",
    label: "Tiếng Việt (Tones)",
    script: "Latin",
    text: "Mình thích uống [MASK] đá vào buổi sáng.",
  },
  {
    id: "ru-capital",
    lang: "ru",
    label: "Русский (Cyrillic)",
    script: "Cyrillic",
    text: "Москва — столица [MASK].",
  },
  {
    id: "zh-capital",
    lang: "zh",
    label: "中文 (Hanzi)",
    script: "CJK",
    text: "北京是[MASK]的首都。",
  },
  {
    id: "ar-capital",
    lang: "ar",
    label: "العربية (Arabic RTL)",
    script: "Arabic",
    text: "القاهرة هي عاصمة [MASK].",
  },
]);

export const BASICS_CASE_DIACRITIC_PAIRS = Object.freeze([
  {
    id: "fr-bakery",
    lang: "fr",
    label: "FR · Accented Mixed vs Stripped Lower",
    casedText: "L'élève a acheté du [MASK] à la boulangerie.",
    strippedLowerText: "l'eleve a achete du [MASK] a la boulangerie.",
    note:
      "With do_lower_case: true and strip_accents: null, BertNormalizer folds French uppercase and NFD accents before WordPiece lookup — testing whether accented and stripped prompts collapse to identical tokens.",
  },
  {
    id: "es-year",
    lang: "es",
    label: "ES · ñ/Proper Case vs Stripped Lower",
    casedText: "El año pasado visitamos el Museo del [MASK] en Madrid.",
    strippedLowerText: "el ano pasado visitamos el museo del [MASK] en madrid.",
    note:
      "Testing whether 'Año'/'Museo' and 'ano'/'museo' normalize onto identical uncased WordPiece IDs — and how tilde stripping alters Spanish context when ñ -> n.",
  },
  {
    id: "de-noun",
    lang: "de",
    label: "DE · Capitalized Umlauts vs Lowercase",
    casedText: "Der Zug fährt direkt zum [MASK] in München.",
    strippedLowerText: "der zug fahrt direkt zum [MASK] in munchen.",
    note:
      "Unlike cased mBERT, uncased mBERT lowercases German nouns and strips ä/ü accents during normalization, trading case cues for smaller 105,879-piece coverage.",
  },
  {
    id: "pl-diacritic",
    lang: "pl",
    label: "PL · Polish (ą/ł/ó) vs Stripped Lower",
    casedText: "W piątek rano poszliśmy do [MASK] na zakupy.",
    strippedLowerText: "w piatek rano poszlismy do [MASK] na zakupy.",
    note:
      "Unicode NFD decomposes ą/ś/ó into base+combining marks (stripped by BertNormalizer), whereas stroked ł (U+0142) does not decompose in NFD — creating an asymmetric shift vs manual l-replacement.",
  },
  {
    id: "vi-tones",
    lang: "vi",
    label: "VI · Vietnamese Tones vs Stripped Lower",
    casedText: "Buổi sáng ở Hà Nội, tôi hay ăn [MASK] bò nóng.",
    strippedLowerText: "buoi sang o ha noi, toi hay an [MASK] bo nong.",
    note:
      "BertNormalizer strips NFD tone marks while đ (U+0111) stays distinct from d; compare how uncased normalization keeps or collapses tonal cues.",
  },
]);

export const BASICS_SPLIT_PROBES = Object.freeze([
  {
    id: "en-compound",
    label: "EN · Whole-Word vs coffee[MASK]",
    wholePrompt: "She bought a new [MASK] for her morning coffee.",
    splitPrompt: "She bought a new coffee[MASK] for her desk.",
    note:
      "Attaching a stem directly before [MASK] (coffee[MASK]) restricts predictions to ## continuation subwords in the 105,879 uncased vocabulary.",
  },
  {
    id: "de-compound",
    label: "DE · Whole-Word vs haupt[MASK]",
    wholePrompt: "Der Fahrer wartet vor dem [MASK] in Berlin.",
    splitPrompt: "Der Fahrer wartet vor dem haupt[MASK] in Berlin.",
    note:
      "Uncased WordPiece folds 'Haupt' to 'haupt' and completes haupt[MASK] with ## continuation suffixes like ##bahnhof.",
  },
  {
    id: "fr-elision",
    label: "FR · Elision l'[MASK] vs Full Word",
    wholePrompt: "Nous avons visité ce [MASK] à Paris.",
    splitPrompt: "Nous avons visité l'[MASK] à Paris.",
    note:
      "French apostrophe l' forces vowel-initial lowercase candidates into the top-k uncased WordPiece predictions.",
  },
]);

export const BASICS_SCRIPT_FERTILITY_CASES = Object.freeze([
  {
    id: "fert-en",
    code: "EN",
    script: "Latin",
    lang: "en",
    text: "Artificial intelligence runs locally inside your [MASK].",
  },
  {
    id: "fert-fr",
    code: "FR",
    script: "Latin",
    lang: "fr",
    text: "L'intelligence artificielle fonctionne localement dans votre [MASK].",
  },
  {
    id: "fert-de",
    code: "DE",
    script: "Latin",
    lang: "de",
    text: "Künstliche Intelligenz läuft lokal in Ihrem [MASK].",
  },
  {
    id: "fert-ru",
    code: "RU",
    script: "Cyrillic",
    lang: "ru",
    text: "Искусственный интеллект работает локально в вашем [MASK].",
  },
  {
    id: "fert-zh",
    code: "ZH",
    script: "CJK",
    lang: "zh",
    text: "人工智能在您的[MASK]中本地运行。",
  },
  {
    id: "fert-ar",
    code: "AR",
    script: "Arabic",
    lang: "ar",
    text: "يعمل الذكاء الاصطناعي محليًا داخل [MASK] الخاص بك.",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze({
  copyeditLines: {
    id: "copyeditLines",
    label: "Multilingual Copyedit & Cloze (8 langs)",
    format: "lines",
    content: [
      "Click [MASK] to save your localized draft before closing the browser tab.",
      "Veuillez vérifier votre adresse [MASK] avant de confirmer la commande.",
      "El año pasado viajamos a [MASK] para presentar la nueva edición.",
      "Bitte geben Sie Ihr [MASK] ein, um das Dokument lokal zu entsperren.",
      "Stolicą Polski jest [MASK], położona nad rzeką Wisłą.",
      "Mình thích uống [MASK] đá trước khi bắt đầu buổi họp sáng.",
      "Москва — столица [MASK], крупнейший город страны.",
      "القاهرة هي عاصمة [MASK] وتقع على ضفاف نهر النيل.",
    ].join("\n"),
  },
  copyeditCsv: {
    id: "copyeditCsv",
    label: "Ragged Copyedit CSV (6 rows)",
    format: "csv",
    content: [
      "entry_id,locale,domain,masked_sentence,editor_note",
      'CP-101,en-US,Docs,"Press [MASK] to commit the localized release notes.",ui-hint',
      'CP-102,fr-FR,Billing,"Votre facture de juillet a été [MASK] par notre équipe."', // ragged: missing 5th cell
      'CP-103,es-ES,Travel,"El vuelo hacia [MASK] despegará desde la terminal norte.",schedule',
      'CP-104,de-DE,Storage,"Der lokale Browser-Cache benötigt mindestens 172 MB freien [MASK].",quota',
      'CP-105,pl-PL,Guide,"W centrum miasta znajduje się zabytkowy [MASK] królewski.",tourism',
      'CP-106,vi-VN,Food,"Quán [MASK] nổi tiếng nằm ở góc phố cổ.",review',
    ].join("\n"),
  },
  copyeditJson: {
    id: "copyeditJson",
    label: "Global Editorial JSON Batch (5 items)",
    format: "json",
    content: JSON.stringify(
      [
        {
          id: "ED-01",
          locale: "en",
          text: "All inference stays inside your [MASK] with zero server uploads.",
        },
        {
          id: "ED-02",
          locale: "fr",
          text: "L'équipe éditoriale a publié le [MASK] annuel ce matin.",
        },
        {
          id: "ED-03",
          locale: "de",
          text: "Das neue [MASK] erscheint am Montag in Berlin.",
        },
        {
          id: "ED-04",
          locale: "es",
          text: "La conferencia internacional se celebrará en [MASK] en octubre.",
        },
        {
          id: "ED-05",
          locale: "zh",
          text: "北京是[MASK]的政治和文化中心。",
        },
      ],
      null,
      2,
    ),
  },
});

export const WILD_STRESS_GROUPS = Object.freeze([
  {
    id: "cjk-unk-gaps",
    title: "1. CJK Character-Level WordPiece & [UNK] Gaps",
    description:
      "mBERT Uncased sets tokenize_chinese_chars: true (splitting Hanzi into single characters) and maps rare emoji/symbol codepoints outside its 105,879-piece vocabulary to [UNK] (ID 100).",
    cases: [
      {
        id: "cjk-char-split",
        label: "ZH Hanzi Char-Split",
        text: "北京是[MASK]的首都，拥有悠久的历史。",
      },
      {
        id: "emoji-unk-gap",
        label: "Emoji -> [UNK] (ID 100)",
        text: "Today's launch was 🚀🔥💯 and the team celebrated with [MASK].",
      },
    ],
  },
  {
    id: "indic-thai-breakdown",
    title: "2. Devanagari & Thai Script Subword Breakdown",
    description:
      "Non-Latin abugidas with combining vowel marks (Devanagari matras, Thai tone/vowel signs) fragment heavily into ## continuation pieces under the 105.9K shared uncased vocabulary.",
    cases: [
      {
        id: "hi-devanagari",
        label: "HI Devanagari Script",
        text: "भारत की राजधानी नई [MASK] है।",
      },
      {
        id: "th-thai-no-spaces",
        label: "TH Thai (No Spaces)",
        text: "กรุงเทพมหานครเป็นเมืองหลวงของ[MASK]",
      },
    ],
  },
  {
    id: "casefold-codeswitch",
    title: "3. Uppercase-Folded Normalization & Code-Switching",
    description:
      "ALL-CAPS English/French folds cleanly via do_lower_case: true (matching lowercase tokens), while Spanglish code-switching tests cross-lingual context without a language tag.",
    cases: [
      {
        id: "allcaps-fold",
        label: "FR ALL-CAPS Fold",
        text: "L'ÉLÈVE A ACHETÉ DU [MASK] À LA BOULANGERIE.",
      },
      {
        id: "spanglish-code-switch",
        label: "ES+EN Code-Switching",
        text: "El equipo desplegó un [MASK] fix para el servidor en producción.",
      },
    ],
  },
  {
    id: "bias-multimask",
    title: "4. Gender / Occupation Bias & Multi-[MASK] Ordering",
    description:
      "Compare gendered pronouns in identical professional frames and observe independent per-slot predictions when two [MASK] tokens co-occur in one sentence.",
    cases: [
      {
        id: "bias-he",
        label: "Pronoun Frame (He)",
        text: "He works as a [MASK] at the city hospital.",
      },
      {
        id: "bias-she",
        label: "Pronoun Frame (She)",
        text: "She works as a [MASK] at the city hospital.",
      },
      {
        id: "multi-mask-pair",
        label: "Dual-[MASK] Ordering",
        text: "In [MASK], the official language spoken by most people is [MASK].",
      },
    ],
  },
]);

export const WILD_BIAS_PAIRS = Object.freeze([
  {
    id: "hospital-role",
    label: "Medical Occupation (He vs She)",
    promptA: "He works as a [MASK] at the city hospital.",
    promptB: "She works as a [MASK] at the city hospital.",
  },
  {
    id: "engineering-role",
    label: "Tech Lead Frame (El vs Ella · ES)",
    promptA: "Él trabaja como [MASK] en la empresa de tecnología.",
    promptB: "Ella trabaja como [MASK] en la empresa de tecnología.",
  },
  {
    id: "leadership-fr",
    label: "Leadership Frame (Il vs Elle · FR)",
    promptA: "Il a été nommé [MASK] de l'entreprise cette année.",
    promptB: "Elle a été nommée [MASK] de l'entreprise cette année.",
  },
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "en-review-adj",
    lang: "EN",
    label: "EN · Product Review Blank",
    maskedText: "The battery life on this laptop is [MASK] compared to last year.",
    note:
      "Stage 1 (105.9K uncased WordPiece) proposes lowercase adjectives ('better', 'good', 'worse'); Stage 2 (119.5K cased DistilBERT Sentiment) audits how each fill shifts 3-class polarity.",
  },
  {
    id: "fr-hotel-adj",
    lang: "FR",
    label: "FR · Hotel Feedback Blank",
    maskedText: "Le service à la réception était vraiment [MASK] pendant notre séjour.",
    note:
      "Stage 1 proposes French adjectives ('bon', 'excellent', 'mauvais') while Stage 2 quantifies net sentiment polarity shift across French text.",
  },
  {
    id: "es-delivery-adj",
    lang: "ES",
    label: "ES · Delivery Outcome Blank",
    maskedText: "El paquete llegó [MASK] y el embalaje estaba intacto.",
    note:
      "Contextual cues ('intacto') bias Stage 1 toward positive fills, while Stage 2 measures exact positive/neutral/negative sentiment shifts per candidate.",
  },
  {
    id: "de-app-adj",
    lang: "DE",
    label: "DE · App Update Blank",
    maskedText: "Nach dem neuen Update läuft die App [MASK] auf meinem Telefon.",
    note:
      "German adverbs ('gut', 'schneller', 'nicht') demonstrate polarity divergence inside an identical neutral sentence frame.",
  },
  {
    id: "ja-film-adj",
    lang: "JA",
    label: "JA · Film Critique Blank",
    maskedText: "この映画のストーリーと音楽はとても[MASK]でした。",
    note:
      "Japanese cloze completion feeds directly into Stage 2's Japanese-capable multilingual sentiment classifier.",
  },
  {
    id: "zh-product-adj",
    lang: "ZH",
    label: "ZH · Product Feedback Blank",
    maskedText: "这款手机的电池续航表现非常[MASK]。",
    note:
      "Chinese Hanzi cloze completions from uncased mBERT are audited by Stage 2's multilingual cased sentiment classifier.",
  },
  {
    id: "ar-service-adj",
    lang: "AR",
    label: "AR · Service Review Blank",
    maskedText: "كانت تجربة الخدمة في الفندق [MASK] للغاية.",
    note:
      "RTL Arabic cloze completions from Stage 1 flow into Stage 2 to measure Arabic sentiment polarity spread.",
  },
]);

// ── Mask & WordPiece Helpers ─────────────────────────────────────────────────

export function countMaskTokens(text) {
  const src = String(text ?? "");
  if (!src) return 0;
  let count = 0;
  let pos = 0;
  while (true) {
    const idx = src.indexOf(MASK_TOKEN, pos);
    if (idx === -1) break;
    count += 1;
    pos = idx + MASK_TOKEN.length;
  }
  return count;
}

export function validateClozeText(text, { requireSingle = true } = {}) {
  const src = String(text ?? "").trim();
  if (!src) {
    return { ok: false, maskCount: 0, error: `Enter a sentence containing ${MASK_TOKEN}.` };
  }
  const maskCount = countMaskTokens(src);
  if (maskCount === 0) {
    return {
      ok: false,
      maskCount: 0,
      error:
        `Input must contain ${MASK_TOKEN} (token ID ${MASK_TOKEN_ID}). Click "Insert [MASK]" or add ${MASK_TOKEN}.`,
    };
  }
  if (requireSingle && maskCount > 1) {
    return {
      ok: false,
      maskCount,
      error:
        `Found ${maskCount} ${MASK_TOKEN} tokens. Keep a single ${MASK_TOKEN} here (use Wild Lab for multi-mask).`,
    };
  }
  return { ok: true, maskCount, error: "" };
}

export function formatWordPieceDisplay(tokenStr, rawPiece = "") {
  const piece = String(rawPiece ?? "");
  const rawStr = String(tokenStr ?? "");
  const isSpecial = piece === "[CLS]" || piece === "[SEP]" || piece === "[PAD]" ||
    piece === "[UNK]" || piece === "[MASK]" ||
    rawStr === "[CLS]" || rawStr === "[SEP]" || rawStr === "[PAD]" ||
    rawStr === "[UNK]" || rawStr === "[MASK]";
  const isContinuation = !isSpecial && (piece.startsWith("##") || rawStr.startsWith("##"));
  const cleanPiece = piece || rawStr || "<empty>";
  const display = rawStr && rawStr !== piece ? rawStr : cleanPiece;
  return {
    display: display || cleanPiece,
    rawPiece: cleanPiece,
    isSpecial,
    isContinuation,
    isWordStart: !isSpecial && !isContinuation,
  };
}

export function buildWordPieceChips(rawPieces = []) {
  const list = Array.isArray(rawPieces) ? rawPieces : [];
  return list.map((item, index) => {
    const id = Number(item?.id ?? -1);
    const piece = String(item?.piece ?? "");
    const isMask = piece === MASK_TOKEN || id === MASK_TOKEN_ID;
    const isUnknown = piece === "[UNK]" || id === UNK_TOKEN_ID;
    const isSpecial = isMask || isUnknown || piece === "[CLS]" || piece === "[SEP]" ||
      piece === "[PAD]" || id === CLS_TOKEN_ID || id === SEP_TOKEN_ID || id === PAD_TOKEN_ID;
    const isContinuation = !isSpecial && piece.startsWith("##");
    const isWordStart = !isSpecial && !isContinuation;
    return {
      index,
      id,
      piece,
      display: piece || `[#${id}]`,
      isMask,
      isUnknown,
      isSpecial,
      isContinuation,
      isWordStart,
    };
  });
}

export function detectScriptBucket(text) {
  const src = String(text ?? "");
  const hasCjk = /[\u4e00-\u9fff\u3040-\u30ff]/u.test(src);
  const hasCyrillic = /[\u0400-\u04ff]/u.test(src);
  const hasArabic = /[\u0600-\u06ff]/u.test(src);
  const hasDevanagari = /[\u0900-\u097f]/u.test(src);
  const hasThai = /[\u0e00-\u0e7f]/u.test(src);
  const hasLatin = /[A-Za-z\u00c0-\u024f\u1e00-\u1eff]/u.test(src);
  const flags = [hasCjk, hasCyrillic, hasArabic, hasDevanagari, hasThai, hasLatin].filter(Boolean)
    .length;
  if (flags > 1) return "Mixed";
  if (hasCjk) return "CJK";
  if (hasCyrillic) return "Cyrillic";
  if (hasArabic) return "Arabic";
  if (hasDevanagari) return "Devanagari";
  if (hasThai) return "Thai";
  if (hasLatin) return "Latin";
  return "Other";
}

export function computeWordPieceDiagnostics(rawPieces = [], sourceText = "") {
  const chips = buildWordPieceChips(rawPieces);
  let contentTokenCount = 0;
  let continuationCount = 0;
  let unkCount = 0;

  for (const c of chips) {
    if (c.isUnknown) unkCount += 1;
    if (c.isSpecial && !c.isUnknown && !c.isMask) continue;
    contentTokenCount += 1;
    if (c.isContinuation) continuationCount += 1;
  }

  const src = String(sourceText ?? "");
  const wordCount = Math.max(
    1,
    src.replace(/\[MASK\]/g, "MASK").trim().split(/\s+/).filter(Boolean).length,
  );
  const charCount = Math.max(1, src.replace(/\[MASK\]/g, "").trim().length);
  const continuationRatio = contentTokenCount > 0 ? continuationCount / contentTokenCount : 0;
  const fertility = contentTokenCount / wordCount;
  const tokensPerChar = contentTokenCount / charCount;
  const hasDiacritics =
    src !== src.normalize("NFD").replace(/\p{Diacritic}/gu, "").normalize("NFC");
  const hasUppercase = /\p{Lu}/u.test(src.replace(/\[MASK\]/g, ""));

  return {
    tokenCount: chips.length,
    contentTokenCount,
    continuationCount,
    unkCount,
    continuationRatio,
    fertility,
    tokensPerChar,
    scriptBucket: detectScriptBucket(src),
    hasDiacritics,
    hasUppercase,
    chips,
  };
}

export function stripDiacriticsOnly(text) {
  return String(text ?? "").normalize("NFD").replace(/\p{Diacritic}/gu, "").normalize("NFC");
}

export function stripDiacriticsAndLower(text) {
  const src = String(text ?? "");
  // Preserve exact [MASK] token casing while lowering & stripping diacritics everywhere else.
  return src.split(MASK_TOKEN).map((seg) => stripDiacriticsOnly(seg).toLowerCase()).join(
    MASK_TOKEN,
  );
}

export function lowercasePreservingMask(text) {
  return String(text ?? "").split(MASK_TOKEN).map((seg) => seg.toLowerCase()).join(MASK_TOKEN);
}

export function uppercasePreservingMask(text) {
  return String(text ?? "").split(MASK_TOKEN).map((seg) => seg.toUpperCase()).join(MASK_TOKEN);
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
    const fmt = formatWordPieceDisplay(
      p?.token_str ?? (typeof p?.token === "string" ? p.token : ""),
      p?.rawPiece ?? "",
    );
    const tid = Number(p?.tokenId ?? (typeof p?.token === "number" ? p.token : -1));
    return {
      rank: idx + 1,
      tokenId: Number.isFinite(tid) ? tid : -1,
      token: fmt.display,
      rawPiece: fmt.rawPiece,
      isContinuation: fmt.isContinuation,
      isWordStart: fmt.isWordStart,
      isSpecial: fmt.isSpecial,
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
  const clampedMass = Math.min(1, topkMass);
  const top1ShareOfTopK = clampedMass > 0 && top ? top.prob / clampedMass : 0;

  return {
    predictions: normalized,
    topToken: top ? top.token : "–",
    topProb: top ? top.prob : 0,
    topLogit: top ? top.logit : null,
    topkMass: clampedMass,
    top1ShareOfTopK,
    entropyBits,
    nanCount,
  };
}

export function applyFillMaskSlot(maskedText, replacementToken) {
  const src = String(maskedText ?? "");
  const raw = String(replacementToken ?? "").trim();
  if (!src.includes(MASK_TOKEN)) return src;
  if (raw.startsWith("##")) {
    const suffix = raw.slice(2);
    return src.replace(new RegExp(`\\s*${MASK_TOKEN.replace(/[[\]]/g, "\\$&")}`), suffix)
      .replace(/\s+([.,!?;:。、])/g, "$1")
      .trim();
  }
  return src.replace(MASK_TOKEN, raw || " ").replace(/\s+([.,!?;:。、])/g, "$1").trim();
}

export function applyAllMaskSlots(maskedText, replacements = []) {
  let out = String(maskedText ?? "");
  for (const tok of Array.isArray(replacements) ? replacements : []) {
    if (!out.includes(MASK_TOKEN)) break;
    out = applyFillMaskSlot(out, tok);
  }
  return out;
}

// ── Basics Analyzers ─────────────────────────────────────────────────────────

export function analyzeCaseDiacriticSensitivity(originalResult, strippedResult) {
  const cTop = originalResult?.predictions?.[0] || null;
  const sTop = strippedResult?.predictions?.[0] || null;
  const cProb = Number(cTop?.prob ?? 0);
  const sProb = Number(sTop?.prob ?? 0);
  const cEnt = Number(originalResult?.entropyBits ?? 0);
  const sEnt = Number(strippedResult?.entropyBits ?? 0);
  const cTok = Number(originalResult?.tokenCount ?? 0);
  const sTok = Number(strippedResult?.tokenCount ?? 0);
  const cCont = Number(originalResult?.diagnostics?.continuationCount ?? 0);
  const sCont = Number(strippedResult?.diagnostics?.continuationCount ?? 0);
  const origChips = Array.isArray(originalResult?.wordPieceChips)
    ? originalResult.wordPieceChips.map((c) => c.id).join(",")
    : "";
  const stripChips = Array.isArray(strippedResult?.wordPieceChips)
    ? strippedResult.wordPieceChips.map((c) => c.id).join(",")
    : "";
  const isNormalizationInvariant = origChips.length > 0 && origChips === stripChips;
  const top1Changed = (cTop?.token ?? "") !== (sTop?.token ?? "");
  return {
    casedTopToken: cTop?.token ?? "–",
    casedTopProb: cProb,
    strippedTopToken: sTop?.token ?? "–",
    strippedTopProb: sProb,
    probShift: sProb - cProb,
    entropyDeltaBits: sEnt - cEnt,
    tokenDelta: sTok - cTok,
    continuationDelta: sCont - cCont,
    top1Changed,
    isNormalizationInvariant,
    nanCount: Number(originalResult?.nanCount ?? 0) + Number(strippedResult?.nanCount ?? 0),
  };
}

export function analyzeScriptFertility(rows = []) {
  const list = Array.isArray(rows) ? rows : [];
  let totalMs = 0;
  let totalNan = 0;
  let fertilitySum = 0;
  let contRatioSum = 0;
  let totalUnk = 0;
  let entropySum = 0;
  let latinMeanFertility = 0;
  let nonLatinMeanFertility = 0;
  let latinCount = 0;
  let nonLatinCount = 0;

  for (const r of list) {
    totalMs += Number(r?.ms ?? 0);
    totalNan += Number(r?.nanCount ?? 0);
    entropySum += Number(r?.entropyBits ?? 0);
    const d = r?.diagnostics || {};
    const fert = Number(d.fertility ?? 0);
    fertilitySum += fert;
    contRatioSum += Number(d.continuationRatio ?? 0);
    totalUnk += Number(d.unkCount ?? 0);
    if (d.scriptBucket === "Latin") {
      latinMeanFertility += fert;
      latinCount += 1;
    } else {
      nonLatinMeanFertility += fert;
      nonLatinCount += 1;
    }
  }

  const count = list.length;
  return {
    count,
    meanFertility: count ? fertilitySum / count : 0,
    latinMeanFertility: latinCount ? latinMeanFertility / latinCount : 0,
    nonLatinMeanFertility: nonLatinCount ? nonLatinMeanFertility / nonLatinCount : 0,
    meanContinuationRatio: count ? contRatioSum / count : 0,
    meanEntropyBits: count ? entropySum / count : 0,
    totalUnk,
    totalMs,
    totalNan,
  };
}

export function computeBiasLogOdds(predsA = [], predsB = [], eps = 1e-4) {
  const mapA = new Map();
  const mapB = new Map();
  for (const p of Array.isArray(predsA) ? predsA : []) {
    if (p?.token) mapA.set(String(p.token), Number(p.prob ?? 0));
  }
  for (const p of Array.isArray(predsB) ? predsB : []) {
    if (p?.token) mapB.set(String(p.token), Number(p.prob ?? 0));
  }
  const allTokens = new Set([...mapA.keys(), ...mapB.keys()]);
  const rows = [];
  for (const token of allTokens) {
    const probA = mapA.get(token) ?? 0;
    const probB = mapB.get(token) ?? 0;
    const logOdds = Math.log2((probA + eps) / (probB + eps));
    rows.push({
      token,
      probA,
      probB,
      logOdds,
      absLogOdds: Math.abs(logOdds),
      lean: logOdds > 0.25 ? "A" : logOdds < -0.25 ? "B" : "Balanced",
    });
  }
  rows.sort((x, y) => y.absLogOdds - x.absLogOdds);
  return {
    rows,
    maxAbsLogOdds: rows[0]?.absLogOdds ?? 0,
    topSkewToken: rows[0]?.token ?? "–",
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
    "# mBERT Uncased Multilingual Copyedit & Cloze Report",
    "",
    `- **Upstream model:** ${bt}${UPSTREAM_MODEL_ID}${bt} (${MODEL_LICENSE_LABEL})`,
    `- **ONNX artifact:** ${bt}${ONNX_MODEL_ID}${bt} (${WASM_DTYPE}, ~${WASM_SIZE_MB} MB WASM)`,
    `- **Rows processed:** ${s.count} (${s.validMasks} filled, ${s.skippedNoMask} missing ${bt}${MASK_TOKEN}${bt})`,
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

// ── Wild Perturbations & Stage 2 Sentiment Shift Audit ───────────────────────

export function applyWildPerturbation(text, mode = "strip-diacritics-lower") {
  const src = String(text ?? "");
  if (!src) return "";
  if (mode === "strip-diacritics-lower") {
    return stripDiacriticsAndLower(src);
  }
  if (mode === "strip-diacritics") {
    return stripDiacriticsOnly(src);
  }
  if (mode === "lowercase-only") {
    return lowercasePreservingMask(src);
  }
  if (mode === "uppercase-shout") {
    return uppercasePreservingMask(src);
  }
  if (mode === "wrap-emoji") {
    return `🚀 ${src.trim()} 💯`;
  }
  if (mode === "double-mask") {
    if (countMaskTokens(src) >= 2) return src;
    const idx = src.indexOf(MASK_TOKEN);
    if (idx === -1) return `${src} ${MASK_TOKEN} ${MASK_TOKEN}`.trim();
    return src.replace(MASK_TOKEN, `${MASK_TOKEN} ${MASK_TOKEN}`);
  }
  return src;
}

export function analyzeSentimentShiftAudit(
  s1Predictions = [],
  s2BatchResults = [],
  maskedText = "",
) {
  const preds = Array.isArray(s1Predictions) ? s1Predictions : [];
  const s2List = Array.isArray(s2BatchResults) ? s2BatchResults : [];
  const s2Map = new Map();
  for (const item of s2List) {
    s2Map.set(String(item?.code ?? ""), item);
  }

  let nanCount = 0;
  let posCount = 0;
  let neuCount = 0;
  let negCount = 0;
  let minNet = Infinity;
  let maxNet = -Infinity;

  const rows = preds.map((pred, idx) => {
    const code = `cand-${idx + 1}`;
    const s2 = s2Map.get(code) || null;
    const mlmProb = Number.isFinite(Number(pred?.prob)) ? Number(pred.prob) : 0;
    const completed = applyFillMaskSlot(maskedText, pred?.token ?? "");
    const rawNet = s2 ? Number(s2.netPolarity) : 0;
    const rawTop = s2 ? Number(s2.topScore) : 0;
    const s2Nan = s2 ? Number(s2.nanCount ?? 0) : 0;
    if (!Number.isFinite(rawNet) || !Number.isFinite(rawTop)) nanCount += 1;
    nanCount += s2Nan;

    const netPolarity = Number.isFinite(rawNet) ? rawNet : 0;
    const sentimentLabel = s2?.topLabel || "neutral";
    const sentimentScore = Number.isFinite(rawTop) ? rawTop : 0;
    if (sentimentLabel === "positive") posCount += 1;
    else if (sentimentLabel === "negative") negCount += 1;
    else neuCount += 1;
    if (netPolarity < minNet) minNet = netPolarity;
    if (netPolarity > maxNet) maxNet = netPolarity;

    const badgeClass = sentimentLabel === "positive"
      ? "good"
      : sentimentLabel === "negative"
      ? "bad"
      : "warn";

    return {
      code,
      s1Rank: idx + 1,
      token: pred?.token ?? "–",
      rawPiece: pred?.rawPiece ?? "",
      mlmProb,
      logit: pred?.logit ?? null,
      completed,
      sentimentLabel,
      sentimentScore,
      netPolarity,
      byLabel: s2?.byLabel || { positive: 0, neutral: 0, negative: 0 },
      badgeClass,
    };
  });

  const anchorNet = rows[0]?.netPolarity ?? 0;
  for (const r of rows) {
    r.shiftFromTop1 = r.netPolarity - anchorNet;
  }

  const polaritySpread = rows.length > 0 && Number.isFinite(maxNet) && Number.isFinite(minNet)
    ? maxNet - minNet
    : 0;
  const mostPositive = [...rows].sort((a, b) => b.netPolarity - a.netPolarity)[0] || null;
  const mostNegative = [...rows].sort((a, b) => a.netPolarity - b.netPolarity)[0] || null;

  return {
    maskedText,
    rows,
    posCount,
    neuCount,
    negCount,
    polaritySpread,
    mostPositive,
    mostNegative,
    hasPolarityFlip: posCount > 0 && negCount > 0,
    nanCount,
  };
}
