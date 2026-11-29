// Pure, browser-free domain logic, 104-language DistilmBERT presets, WordPiece ## continuation &
// diacritic/case-preservation diagnostics, script fertility metrics, raw logit & full-vocab
// entropy / top-k concentration, gender/occupation log-odds bias helpers, RFC 4180 ragged-safe CSV
// + JSON/TXT batch parsers, OWASP formula-safe CSV + Markdown exports, and Stage 2 FLORES-200
// Language Identification Shift Audit helpers for distilbert/distilbert-base-multilingual-cased
// (loaded via onnx-community/distilbert-base-multilingual-cased-ONNX, 139.32 MB WASM q8 download,
// Apache-2.0 license).

export const UPSTREAM_MODEL_ID = "distilbert/distilbert-base-multilingual-cased";
export const ONNX_MODEL_ID = "onnx-community/distilbert-base-multilingual-cased-ONNX";
export const MODEL_LICENSE = "apache-2.0";
export const MODEL_LICENSE_LABEL = "Apache-2.0";
export const PIPELINE_TASK = "fill-mask";
export const WASM_DTYPE = "q8";
export const ONNX_SIZE_BYTES = 136_394_091; // onnx/model_quantized.onnx (fetched by transformers.js@3.7.5 q8)
export const TOKENIZER_SIZE_BYTES = 2_919_362; // tokenizer.json (?blobs=true)
export const CONFIG_SIZE_BYTES = 1_866; // config.json (638) + tokenizer_config.json (1,228)
export const TOTAL_SIZE_BYTES = 139_315_319;
export const ONNX_SIZE_MB = 136.39;
export const WASM_SIZE_MB = 139.32;
export const MAX_SEQ_LEN = 512;
export const VOCAB_SIZE = 119_547;
export const TOTAL_PARAMS_M = 134;
export const NUM_LAYERS = 6; // Half the depth of 12-layer mBERT (179M params)
export const HIDDEN_SIZE = 768;
export const INTERMEDIATE_SIZE = 3072;
export const NUM_HEADS = 12;
export const LANGUAGES_COUNT = 104;
export const DO_LOWER_CASE = false;
export const TOKENIZE_CHINESE_CHARS = true;
export const MASK_TOKEN = "[MASK]";
export const MASK_TOKEN_ID = 103;
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;
export const UNK_TOKEN_ID = 100;
export const PAD_TOKEN_ID = 0;
export const MAX_BATCH_ROWS = 60;

// Stage 2 sibling model: mBERT Language Detection (201 FLORES-200 languages, MIT, 25.83 MB q8 WASM).
export const STAGE2_UPSTREAM_ID = "alexneakameni/language_detection";
export const STAGE2_MODEL_ID = "onnx-community/language_detection-ONNX";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 25.83;
export const STAGE2_LICENSE = "MIT";
export const STAGE2_LABELS_COUNT = 201;
export const COMBINED_SIZE_MB = 165.15; // 139.32 + 25.83

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "119.5K Cased WordPiece",
    detail:
      "119,547-token multilingual cased vocabulary (do_lower_case: false, ## continuations, tokenize_chinese_chars: true, [MASK] ID 103).",
  },
  {
    label: "6-Layer DistilBERT Encoder",
    detail:
      "134M total params, n_layers: 6 (half the depth of 12-layer mBERT), dim: 768, hidden_dim: 3072, 12 heads, 136.39 MB q8 ONNX.",
  },
  {
    label: "119.5K DistilBertForMaskedLM",
    detail:
      "Distilled MLM head projects each [MASK] hidden state across all 119,547 cased WordPiece subwords across 104 languages.",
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
    label: "English (Capital)",
    script: "Latin",
    text: "Paris is the capital of [MASK].",
  },
  {
    id: "en-card",
    lang: "en",
    label: "HF Card Prompt",
    script: "Latin",
    text: "Hello I'm a [MASK] model.",
  },
  {
    id: "fr-diacritic",
    lang: "fr",
    label: "Français (Accents)",
    script: "Latin",
    text: "L'élève a acheté du [MASK] à la boulangerie.",
  },
  {
    id: "es-travel",
    lang: "es",
    label: "Español (Cased)",
    script: "Latin",
    text: "El año pasado viajamos a [MASK] en verano.",
  },
  {
    id: "de-capital",
    lang: "de",
    label: "Deutsch (Nouns)",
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
    label: "FR · Accented Cased vs Stripped Lower",
    casedText: "L'élève a acheté du [MASK] à la boulangerie.",
    strippedLowerText: "l'eleve a achete du [MASK] a la boulangerie.",
    note:
      "DistilmBERT inherits mBERT's do_lower_case: false tokenizer; stripping French accents shifts WordPiece boundaries and top-k probabilities.",
  },
  {
    id: "es-year",
    lang: "es",
    label: "ES · ñ/Cased Proper vs Stripped Lower",
    casedText: "El año pasado visitamos el Museo del [MASK] en Madrid.",
    strippedLowerText: "el ano pasado visitamos el museo del [MASK] en madrid.",
    note:
      "Preserving 'año' and capitalized 'Museo' anchors Spanish entity predictions vs unaccented lowercase.",
  },
  {
    id: "de-noun",
    lang: "de",
    label: "DE · Capitalized Nouns vs Lowercase",
    casedText: "Der Zug fährt direkt zum [MASK] in München.",
    strippedLowerText: "der zug fahrt direkt zum [MASK] in munchen.",
    note:
      "German noun capitalization + umlauts (ä/ü) remain primary syntactic cues even in the 6-layer distilled encoder.",
  },
  {
    id: "pl-diacritic",
    lang: "pl",
    label: "PL · Polish Diacritics (ą/ł/ó) vs Stripped",
    casedText: "W piątek rano poszliśmy do [MASK] na zakupy.",
    strippedLowerText: "w piatek rano poszlismy do [MASK] na zakupy.",
    note:
      "Polish ą/ę/ś/ł distinguish case endings and lexical stems that fragment when diacritics are stripped.",
  },
  {
    id: "vi-tones",
    lang: "vi",
    label: "VI · Vietnamese Tonal Diacritics vs Stripped",
    casedText: "Buổi sáng ở Hà Nội, tôi hay ăn [MASK] bò nóng.",
    strippedLowerText: "buoi sang o ha noi, toi hay an [MASK] bo nong.",
    note:
      "Vietnamese tone marks carry lexical identity; stripping tones causes high-entropy uncertainty across the 119.5K vocab.",
  },
]);

export const BASICS_SPLIT_PROBES = Object.freeze([
  {
    id: "en-compound",
    label: "EN · Whole-Word vs Prefix##[MASK]",
    wholePrompt: "She bought a new [MASK] for her morning coffee.",
    splitPrompt: "She bought a new coffee##[MASK] for her desk.",
    note:
      "Attaching a prefix right before [MASK] constrains DistilmBERT to ## continuation suffixes.",
  },
  {
    id: "de-compound",
    label: "DE · Whole-Word vs Haupt[MASK]",
    wholePrompt: "Der Fahrer wartet vor dem [MASK] in Berlin.",
    splitPrompt: "Der Fahrer wartet vor dem Haupt[MASK] in Berlin.",
    note:
      "WordPiece prefixes continuation pieces with ##; Haupt[MASK] narrows predictions to continuation suffixes like ##bahnhof.",
  },
  {
    id: "fr-elision",
    label: "FR · Elision l'[MASK] vs Full Word",
    wholePrompt: "Nous avons visité ce [MASK] à Paris.",
    splitPrompt: "Nous avons visité l'[MASK] à Paris.",
    note:
      "French apostrophe l' shifts the [MASK] distribution toward vowel-initial nouns and elided complements.",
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
      'DM-101,en-US,Docs,"Press [MASK] to commit the localized release notes.",ui-hint',
      'DM-102,fr-FR,Billing,"Votre facture de juillet a été [MASK] par notre équipe."',
      'DM-103,es-ES,Travel,"El vuelo hacia [MASK] despegará desde la terminal norte.",schedule',
      'DM-104,de-DE,Storage,"Der lokale Browser-Cache benötigt mindestens 140 MB freien [MASK].",quota',
      'DM-105,pl-PL,Guide,"W centrum miasta znajduje się zabytkowy [MASK] królewski.",tourism',
      'DM-106,vi-VN,Food,"Quán [MASK] nổi tiếng nằm ở góc phố cổ.",review',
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
      "DistilmBERT shares mBERT's tokenize_chinese_chars: true behavior and maps unseen emojis/symbols outside its 119,547-piece vocabulary to [UNK] (ID 100).",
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
      "6-layer distilled encoders under-allocate capacity to abugida scripts with combining vowel marks, surfacing cross-script leakage and high entropy.",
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
    id: "diacritic-codeswitch",
    title: "3. Diacritic-Stripped Ambiguity & Code-Switching",
    description:
      "Compare stripped diacritics against live code-switching (ES+EN / FR+EN) without any explicit language tag.",
    cases: [
      {
        id: "fr-stripped-ambig",
        label: "FR Stripped Diacritics",
        text: "L'eleve a achete du [MASK] a la boulangerie.",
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
      "Probe pronoun-conditioned occupational skew in the 6-layer distilled head and inspect independent slot distributions for dual-[MASK] inputs.",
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
    id: "fr-en-codeswitch",
    lang: "MIX",
    label: "FR+EN · Code-Switch Boundary",
    maskedText: "I love this café, c'est vraiment [MASK] and unforgettable.",
    note:
      "Stage 1 proposes English or French adjectives at the code-switch seam; Stage 2 (201-language FLORES-200) measures whether the fill tips detection toward eng_Latn or fra_Latn.",
  },
  {
    id: "es-en-devops",
    lang: "MIX",
    label: "ES+EN · Bilingual Ops Release",
    maskedText: "El equipo desplegó un [MASK] fix para el servidor en producción.",
    note:
      "Watch how English vs Spanish candidate fills shift Stage 2 confidence between spa_Latn and eng_Latn.",
  },
  {
    id: "en-capital-check",
    lang: "EN",
    label: "EN · High-Confidence Anchoring",
    maskedText: "Paris is the capital of [MASK].",
    note:
      "Verify that Stage 1's top geographic fills keep Stage 2 anchored cleanly on eng_Latn with low FLORES-200 entropy.",
  },
  {
    id: "de-capital-check",
    lang: "DE",
    label: "DE · Cross-Script Leakage Audit",
    maskedText: "Die Hauptstadt von Deutschland ist [MASK].",
    note:
      "Because 6-layer q8 DistilmBERT occasionally ranks non-German tokens in high-entropy slots, Stage 2 flags if any candidate shifts language away from deu_Latn.",
  },
  {
    id: "ar-capital-check",
    lang: "AR",
    label: "AR · RTL Script Consistency",
    maskedText: "القاهرة هي عاصمة [MASK].",
    note:
      "Check whether Stage 1 completions remain inside Arabic (arb_Arab / arz_Arab) or drift when foreign-script candidates appear in top-k.",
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

export function analyzeCaseDiacriticSensitivity(casedResult, strippedResult) {
  const cTop = casedResult?.predictions?.[0] || null;
  const sTop = strippedResult?.predictions?.[0] || null;
  const cProb = Number(cTop?.prob ?? 0);
  const sProb = Number(sTop?.prob ?? 0);
  const cEnt = Number(casedResult?.entropyBits ?? 0);
  const sEnt = Number(strippedResult?.entropyBits ?? 0);
  const cTok = Number(casedResult?.tokenCount ?? 0);
  const sTok = Number(strippedResult?.tokenCount ?? 0);
  const cCont = Number(casedResult?.diagnostics?.continuationCount ?? 0);
  const sCont = Number(strippedResult?.diagnostics?.continuationCount ?? 0);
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
    nanCount: Number(casedResult?.nanCount ?? 0) + Number(strippedResult?.nanCount ?? 0),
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
    "# DistilBERT Multilingual Cased Copyedit & Cloze Report",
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

// ── Wild Perturbations & Stage 2 FLORES-200 Language Identification Audit ─────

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

const FLORES_LANG_NAMES = {
  eng_Latn: "English",
  fra_Latn: "French",
  deu_Latn: "German",
  spa_Latn: "Spanish",
  ita_Latn: "Italian",
  por_Latn: "Portuguese",
  nld_Latn: "Dutch",
  pol_Latn: "Polish",
  vie_Latn: "Vietnamese",
  rus_Cyrl: "Russian",
  ukr_Cyrl: "Ukrainian",
  arb_Arab: "Arabic (MSA)",
  arz_Arab: "Arabic (Egyptian)",
  ary_Arab: "Arabic (Moroccan)",
  hin_Deva: "Hindi",
  tha_Thai: "Thai",
  zho_Hans: "Chinese (Simp.)",
  zho_Hant: "Chinese (Trad.)",
  jpn_Jpan: "Japanese",
  kor_Hang: "Korean",
  tur_Latn: "Turkish",
  ind_Latn: "Indonesian",
  ron_Latn: "Romanian",
  ces_Latn: "Czech",
  swe_Latn: "Swedish",
  dan_Latn: "Danish",
  nob_Latn: "Norwegian",
  fin_Latn: "Finnish",
  ell_Grek: "Greek",
  heb_Hebr: "Hebrew",
  pes_Arab: "Persian",
  urd_Arab: "Urdu",
};

export function formatFloresLang(code) {
  const c = String(code ?? "").trim();
  if (!c) return "Unknown";
  if (FLORES_LANG_NAMES[c]) return FLORES_LANG_NAMES[c];
  const [iso, script] = c.split("_");
  return script ? `${iso} (${script})` : iso;
}

export function analyzeLanguageShiftAudit(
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
  let minConf = Infinity;
  let maxConf = -Infinity;
  let confSum = 0;
  const seenLangs = new Set();

  const preliminary = preds.map((pred, idx) => {
    const code = `cand-${idx + 1}`;
    const s2 = s2Map.get(code) || null;
    const mlmProb = Number.isFinite(Number(pred?.prob)) ? Number(pred.prob) : 0;
    const completed = applyFillMaskSlot(maskedText, pred?.token ?? "");
    const scores = Array.isArray(s2?.scores) ? s2.scores : [];

    let topCode = "";
    let topScore = 0;
    let runnerUpCode = "";
    let runnerUpScore = 0;
    let langEntropyBits = 0;

    for (let i = 0; i < scores.length; i++) {
      const sc = Number(scores[i]?.score);
      if (!Number.isFinite(sc)) {
        nanCount += 1;
        continue;
      }
      if (i === 0) {
        topCode = String(scores[i]?.label ?? "");
        topScore = sc;
      } else if (i === 1) {
        runnerUpCode = String(scores[i]?.label ?? "");
        runnerUpScore = sc;
      }
      if (sc > 0) langEntropyBits -= sc * Math.log2(sc);
    }

    if (!topCode) {
      topCode = "und_Zyyy";
      topScore = 0;
    }
    if (!Number.isFinite(topScore)) {
      nanCount += 1;
      topScore = 0;
    }

    seenLangs.add(topCode);
    confSum += topScore;
    if (topScore < minConf) minConf = topScore;
    if (topScore > maxConf) maxConf = topScore;

    return {
      code,
      s1Rank: idx + 1,
      token: pred?.token ?? "–",
      rawPiece: pred?.rawPiece ?? "",
      mlmProb,
      logit: pred?.logit ?? null,
      completed,
      topCode,
      topName: formatFloresLang(topCode),
      topScore,
      runnerUpCode,
      runnerUpName: runnerUpCode ? formatFloresLang(runnerUpCode) : "",
      runnerUpScore,
      langEntropyBits,
      s2Ms: Number(s2?.ms ?? 0),
    };
  });

  const anchor = preliminary[0] || null;
  const anchorCode = anchor?.topCode || "und_Zyyy";
  const anchorScore = anchor?.topScore ?? 0;
  let shiftCount = 0;

  const rows = preliminary.map((r) => {
    const shifted = r.topCode !== anchorCode;
    if (shifted) shiftCount += 1;
    const scoreDeltaFromTop1 = r.topScore - anchorScore;
    const badgeClass = shifted ? "accent" : r.topScore < 0.6 ? "warn" : "good";
    return {
      ...r,
      shifted,
      scoreDeltaFromTop1,
      badgeClass,
    };
  });

  const confidenceSpread = rows.length > 0 && Number.isFinite(maxConf) && Number.isFinite(minConf)
    ? maxConf - minConf
    : 0;

  return {
    maskedText,
    rows,
    anchorCode,
    anchorName: formatFloresLang(anchorCode),
    distinctLangCount: seenLangs.size,
    shiftCount,
    meanConfidence: rows.length ? confSum / rows.length : 0,
    minConfidence: Number.isFinite(minConf) ? minConf : 0,
    maxConfidence: Number.isFinite(maxConf) ? maxConf : 0,
    confidenceSpread,
    nanCount,
  };
}
