// Multilingual DistilBERT-NER (10 High-Resource Languages) pure helpers — browser-free, DOM-free.
//
// Stage 1: Davlan/distilbert-base-multilingual-cased-ner-hrl (AFL-3.0)
//   ONNX:  Xenova/distilbert-base-multilingual-cased-ner-hrl · onnx/model_quantized.onnx (135,359,829 B, WASM q8)
//   Labels: config.id2label has 9 BIO tags (O, B-/I-DATE, B-/I-PER, B-/I-ORG, B-/I-LOC);
//           the 10 HRL news corpora annotate PER, ORG, LOC.
// Stage 2 (multi-model): Xenova/paraphrase-multilingual-MiniLM-L12-v2 (Apache-2.0, 118,308,126 B, WASM q8)
//   384-dim mean-pooled embeddings for cross-lingual entity linking across scripts.

// ── 0. Grounded model facts ──────────────────────────────────────────────────

export const SLUG = "distilbert-base-multilingual-cased-ner-hrl";
export const UPSTREAM_MODEL = "Davlan/distilbert-base-multilingual-cased-ner-hrl";
export const ONNX_MODEL_ID = "Xenova/distilbert-base-multilingual-cased-ner-hrl";
export const BASE_MODEL = "distilbert-base-multilingual-cased";
export const TASK = "token-classification";
export const DEVICE = "wasm";
export const WASM_DTYPE = "q8";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const WASM_BYTES = 135359829;
export const WASM_SIZE_MB = 135.36;
export const PARAMS = "135M";
export const VOCAB_SIZE = 119547;
export const LICENSE_NAME = "AFL-3.0";
export const MAX_SEQ_LEN = 512;
export const DEFAULT_THRESHOLD = 0.5;
export const DEFAULT_STRATEGY = "average";
export const STRATEGIES = Object.freeze(["first", "max", "average"]);

export const STAGE2_MODEL_ID = "Xenova/paraphrase-multilingual-MiniLM-L12-v2";
export const STAGE2_UPSTREAM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2";
export const STAGE2_DTYPE = "q8";
export const STAGE2_BYTES = 118308126;
export const STAGE2_SIZE_MB = 118.31;
export const STAGE2_LICENSE = "Apache-2.0";
export const STAGE2_DIM = 384;

export const ID2LABEL = Object.freeze({
  0: "O",
  1: "B-DATE",
  2: "I-DATE",
  3: "B-PER",
  4: "I-PER",
  5: "B-ORG",
  6: "I-ORG",
  7: "B-LOC",
  8: "I-LOC",
});
export const NUM_LABELS = 9;

export const ENTITY_TYPES = Object.freeze(["PER", "ORG", "LOC"]);
export const ALL_ENTITY_TYPES = Object.freeze(["PER", "ORG", "LOC", "DATE"]);
export const ENTITY_META = Object.freeze({
  PER: { type: "PER", label: "Person", cls: "per", hint: "Named people across all 10 HRL scripts" },
  ORG: { type: "ORG", label: "Organization", cls: "org", hint: "Companies, institutions, agencies, clubs" },
  LOC: { type: "LOC", label: "Location", cls: "loc", hint: "Cities, countries, regions, landmarks" },
  DATE: { type: "DATE", label: "Date (untrained slot)", cls: "date", hint: "Defined in config.id2label (slots 1–2); unannotated in the 10 HRL corpora" },
});

export const HRL_LANGUAGES = Object.freeze([
  { code: "en", name: "English", native: "English", script: "Latin", dir: "ltr", dataset: "CoNLL-2003" },
  { code: "fr", name: "French", native: "Français", script: "Latin", dir: "ltr", dataset: "Europeana Newspapers" },
  { code: "de", name: "German", native: "Deutsch", script: "Latin", dir: "ltr", dataset: "CoNLL-2003" },
  { code: "es", name: "Spanish", native: "Español", script: "Latin", dir: "ltr", dataset: "CoNLL-2002" },
  { code: "it", name: "Italian", native: "Italiano", script: "Latin", dir: "ltr", dataset: "Italian I-CAB" },
  { code: "nl", name: "Dutch", native: "Nederlands", script: "Latin", dir: "ltr", dataset: "CoNLL-2002" },
  { code: "pt", name: "Portuguese", native: "Português", script: "Latin", dir: "ltr", dataset: "Paramopama + Second HAREM" },
  { code: "lv", name: "Latvian", native: "Latviešu", script: "Latin", dir: "ltr", dataset: "Latvian NER" },
  { code: "ar", name: "Arabic", native: "العربية", script: "Arabic", dir: "rtl", dataset: "ANERcorp" },
  { code: "zh", name: "Chinese", native: "中文", script: "Han (CJK)", dir: "ltr", dataset: "MSRA" },
]);

// ── 1. Grounded presets across all 10 HRL languages ──────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "en",
    lang: "en",
    label: "EN · English",
    script: "Latin",
    dir: "ltr",
    dataset: "CoNLL-2003",
    text: "Marie Curie worked at the Sorbonne in Paris, France, and visited the United Nations in Geneva.",
  },
  {
    id: "fr",
    lang: "fr",
    label: "FR · Français",
    script: "Latin",
    dir: "ltr",
    dataset: "Europeana Newspapers",
    text: "Emmanuel Macron a rencontré Angela Merkel à Paris pour parler des Nations Unies et de Airbus.",
  },
  {
    id: "de",
    lang: "de",
    label: "DE · Deutsch",
    script: "Latin",
    dir: "ltr",
    dataset: "CoNLL-2003",
    text: "Angela Merkel traf Emmanuel Macron in Berlin, um über die Vereinten Nationen und Siemens zu sprechen.",
  },
  {
    id: "es",
    lang: "es",
    label: "ES · Español",
    script: "Latin",
    dir: "ltr",
    dataset: "CoNLL-2002",
    text: "Gabriel García Márquez nació en Aracataca, Colombia, y trabajó en Ciudad de México para El Espectador.",
  },
  {
    id: "it",
    lang: "it",
    label: "IT · Italiano",
    script: "Latin",
    dir: "ltr",
    dataset: "Italian I-CAB",
    text: "Sergio Mattarella ha incontrato Ursula von der Leyen a Roma presso il Quirinale e la Banca d'Italia.",
  },
  {
    id: "nl",
    lang: "nl",
    label: "NL · Nederlands",
    script: "Latin",
    dir: "ltr",
    dataset: "CoNLL-2002",
    text: "Mark Rutte sprak in Den Haag over de Europese Unie en Philips uit Eindhoven.",
  },
  {
    id: "pt",
    lang: "pt",
    label: "PT · Português",
    script: "Latin",
    dir: "ltr",
    dataset: "Paramopama + HAREM",
    text: "António Guterres discursou nas Nações Unidas em Nova Iorque após deixar Lisboa, Portugal.",
  },
  {
    id: "lv",
    lang: "lv",
    label: "LV · Latviešu",
    script: "Latin",
    dir: "ltr",
    dataset: "Latvian NER",
    text: "Egils Levits tikās Rīgā ar Eiropas Savienības pārstāvjiem un Latvijas Universitātes pētniekiem Latvijā.",
  },
  {
    id: "ar",
    lang: "ar",
    label: "AR · العربية",
    script: "Arabic",
    dir: "rtl",
    dataset: "ANERcorp",
    text: "التقى أنطونيو غوتيريش بممثلين عن الأمم المتحدة في باريس وفي جنيف بسويسرا.",
  },
  {
    id: "zh",
    lang: "zh",
    label: "ZH · 中文",
    script: "Han (CJK)",
    dir: "ltr",
    dataset: "MSRA",
    text: "玛丽·居里曾在法国巴黎的索邦大学工作，后来联合国教科文组织在巴黎设立总部。",
  },
]);

export const PARALLEL_EVENTS = Object.freeze([
  {
    id: "solvay",
    label: "Solvay Conference (1927)",
    texts: {
      en: "Marie Curie and Albert Einstein met in Brussels in October 1927 for the Solvay Conference.",
      fr: "Marie Curie et Albert Einstein se sont rencontrés à Bruxelles en octobre 1927 pour le Congrès Solvay.",
      de: "Marie Curie und Albert Einstein trafen sich im Oktober 1927 in Brüssel zur Solvay-Konferenz.",
      es: "Marie Curie y Albert Einstein se reunieron en Bruselas en octubre de 1927 para el Congreso Solvay.",
      ar: "التقت ماري كوري وألبرت أينشتاين في بروكسل في أكتوبر 1927 لحضور مؤتمر سولفاي.",
      zh: "玛丽·居里与阿尔伯特·爱因斯坦于1927年10月在布鲁塞尔参加了索尔维会议。",
    },
  },
  {
    id: "geneva",
    label: "UN Geneva Briefing",
    texts: {
      en: "António Guterres addressed the United Nations in Geneva before traveling to Paris and Berlin.",
      fr: "António Guterres s'est adressé aux Nations Unies à Genève avant de se rendre à Paris et Berlin.",
      de: "António Guterres sprach vor den Vereinten Nationen in Genf, bevor er nach Paris und Berlin reiste.",
      es: "António Guterres se dirigió a las Naciones Unidas en Ginebra antes de viajar a París y Berlín.",
      ar: "خاطب أنطونيو غوتيريش الأمم المتحدة في جنيف قبل سفره إلى باريس وبرلين.",
      zh: "安东尼奥·古特雷斯在日内瓦向联合国发表讲话，随后前往巴黎和柏林。",
    },
  },
  {
    id: "cern",
    label: "CERN & World Wide Web",
    texts: {
      en: "Tim Berners-Lee created the World Wide Web at CERN near Geneva, Switzerland.",
      fr: "Tim Berners-Lee a créé le World Wide Web au CERN près de Genève, en Suisse.",
      de: "Tim Berners-Lee entwickelte das World Wide Web am CERN bei Genf in der Schweiz.",
      es: "Tim Berners-Lee creó la World Wide Web en el CERN cerca de Ginebra, Suiza.",
      ar: "ابتكر تيم بيرنرز لي شبكة الويب العالمية في سيرن قرب جنيف في سويسرا.",
      zh: "蒂姆·伯纳斯-李在瑞士日内瓦附近的欧洲核子研究中心发明了万维网。",
    },
  },
]);

export const MULTILINGUAL_CORPUS = Object.freeze([
  {
    id: "brief-en",
    lang: "en",
    dir: "ltr",
    title: "EN · CERN & Geneva briefing",
    text: "Tim Berners-Lee presented new Web standards at CERN in Geneva, Switzerland, joined by researchers from Oxford.",
  },
  {
    id: "brief-fr",
    lang: "fr",
    dir: "ltr",
    title: "FR · Sommet de Paris",
    text: "Emmanuel Macron a accueilli António Guterres à Paris pour une réunion de l'UNESCO et des Nations Unies.",
  },
  {
    id: "brief-de",
    lang: "de",
    dir: "ltr",
    title: "DE · Berliner Gipfel",
    text: "Olaf Scholz traf Ursula von der Leyen in Berlin, um mit Siemens über europäische Forschung zu sprechen.",
  },
  {
    id: "brief-es",
    lang: "es",
    dir: "ltr",
    title: "ES · Cumbre en Madrid",
    text: "Pedro Sánchez recibió a representantes de las Naciones Unidas en Madrid antes de viajar a Bruselas.",
  },
  {
    id: "brief-lv",
    lang: "lv",
    dir: "ltr",
    title: "LV · Rīgas tikšanās",
    text: "Egils Levits tikās Rīgā ar Eiropas Savienības un Latvijas Universitātes delegāciju.",
  },
  {
    id: "brief-pt",
    lang: "pt",
    dir: "ltr",
    title: "PT · Lisboa e Nova Iorque",
    text: "António Guterres partiu de Lisboa, Portugal, rumo à sede das Nações Unidas em Nova Iorque.",
  },
  {
    id: "brief-ar",
    lang: "ar",
    dir: "rtl",
    title: "AR · إحاطة الأمم المتحدة",
    text: "التقى أنطونيو غوتيريش بمسؤولي الأمم المتحدة في جنيف ثم توجه إلى باريس لحضور مؤتمر اليونسكو.",
  },
  {
    id: "brief-zh",
    lang: "zh",
    dir: "ltr",
    title: "ZH · 日内瓦与巴黎简报",
    text: "安东尼奥·古特雷斯在日内瓦出席联合国会议后，前往法国巴黎访问联合国教科文组织总部。",
  },
]);

export const CODESWITCH_PRESETS = Object.freeze([
  {
    id: "en-zh",
    label: "EN + 中文 · Tech & Science",
    text:
      "Tim Cook visited 北京 and met engineers in Shanghai before flying to Paris. Marie Curie worked at the Sorbonne in 巴黎 and collaborated with Albert Einstein in Geneva. Later, António Guterres addressed 联合国 delegates in New York.",
  },
  {
    id: "en-ar",
    label: "EN + العربية · Diplomacy",
    text:
      "António Guterres addressed الأمم المتحدة delegates in جنيف alongside UNESCO. Angela Merkel later met Emmanuel Macron in باريس to discuss European policy. Ursula von der Leyen joined the summit from Brussels.",
  },
  {
    id: "fr-de",
    label: "FR + DE · European Rail & Summit",
    text:
      "Emmanuel Macron a visité Berlin avec Olaf Scholz avant de retourner à Paris. Ursula von der Leyen und Siemens sprachen in Brüssel über die Deutsche Bahn und Airbus. Marie Curie hatte zuvor in Paris und Brüssel geforscht.",
  },
  {
    id: "eu-lv-pt",
    label: "LV + PT + ES · Multi-European",
    text:
      "Egils Levits tikās Rīgā ar António Guterres un Pedro Sánchez no Madrides. António Guterres discursou nas Nações Unidas em Lisboa antes de visitar Bruxelas. Gabriel García Márquez escreveu sobre Bogotá e Madrid.",
  },
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "un-paris-geneva",
    label: "UN · Paris · Geneva (6 languages)",
    text: [
      "António Guterres addressed the United Nations in Geneva before visiting Paris.",
      "Emmanuel Macron a accueilli António Guterres aux Nations Unies à Paris.",
      "Angela Merkel sprach bei den Vereinten Nationen in Genf und in Berlin.",
      "António Guterres discursou nas Nações Unidas em Nova Iorque e Lisboa.",
      "التقى أنطونيو غوتيريش بممثلي الأمم المتحدة في باريس وفي جنيف.",
      "安东尼奥·古特雷斯在日内瓦向联合国发表讲话，随后访问巴黎。",
    ].join("\n"),
  },
  {
    id: "curie-einstein-brussels",
    label: "Curie · Einstein · Brussels (5 languages)",
    text: [
      "Marie Curie and Albert Einstein met in Brussels after working in Paris.",
      "Marie Curie et Albert Einstein ont collaboré à Paris et à Bruxelles.",
      "Marie Curie und Albert Einstein trafen sich in Brüssel und Berlin.",
      "التقت ماري كوري وألبرت أينشتاين في بروكسل بعد أبحاث في باريس.",
      "玛丽·居里与阿尔伯特·爱因斯坦曾在布鲁塞尔会面，此前她在巴黎工作。",
    ].join("\n"),
  },
  {
    id: "europe-hubs",
    label: "EU Capitals · CERN · Airbus (5 languages)",
    text: [
      "Ursula von der Leyen met Mark Rutte in Brussels and visited CERN near Geneva.",
      "Emmanuel Macron a visité Airbus à Toulouse avec Olaf Scholz.",
      "Egils Levits tikās Rīgā ar Eiropas Komisiju un devās uz Briseli.",
      "Pedro Sánchez recibió a Ursula von der Leyen en Madrid y viajó a Bruselas.",
      "أرسولا فون دير لاين التقت إيمانويل ماكرون في بروكسل وباريس.",
    ].join("\n"),
  },
]);

// ── 2. Label parsing + numeric helpers ───────────────────────────────────────

/** Parse a BIO label into { raw, bioTag: "B"|"I"|"O", entityType }. Unknown → O. */
export function parseBioLabel(label) {
  const raw = String(label ?? "O").trim();
  const m = /^([BI])-(PER|ORG|LOC|DATE|MISC)$/.exec(raw);
  if (m) return { raw, bioTag: m[1], entityType: m[2] };
  return { raw: raw === "O" ? "O" : raw, bioTag: "O", entityType: "O" };
}

/** Numerically stable softmax over a finite numeric array. */
export function softmax(values) {
  const arr = Array.from(values ?? [], Number);
  if (!arr.length) return [];
  let max = -Infinity;
  for (const v of arr) if (v > max) max = v;
  const exps = arr.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((v) => v / sum);
}

export function argmax(values) {
  let best = -1;
  let bestVal = -Infinity;
  const arr = Array.from(values ?? []);
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] > bestVal) {
      bestVal = arr[i];
      best = i;
    }
  }
  return best;
}

function clamp01(x) {
  const n = Number(x);
  if (!Number.isFinite(n)) return 0;
  return Math.min(1, Math.max(0, n));
}

export function parseFiniteThreshold(raw, fallback = DEFAULT_THRESHOLD) {
  if (raw === "" || raw == null) return fallback;
  const n = Number(raw);
  return Number.isFinite(n) ? clamp01(n) : fallback;
}

/** Map a token-level softmax row to per-entity-type probability mass (B+I summed). */
export function typeMassFromProbs(probs, id2label = ID2LABEL) {
  const out = { O: 0, PER: 0, ORG: 0, LOC: 0, DATE: 0 };
  const arr = Array.isArray(probs) ? probs : [];
  for (let i = 0; i < arr.length; i++) {
    const { entityType } = parseBioLabel(id2label[i]);
    out[entityType] = (out[entityType] || 0) + (Number.isFinite(arr[i]) ? arr[i] : 0);
  }
  return out;
}

// ── 3. Script & direction detection ──────────────────────────────────────────

const RE_RTL = /[\u0591-\u07FF\uFB1D-\uFDFD\uFE70-\uFEFC]/;
const RE_CJK = /\p{Script=Han}|\p{Script=Hiragana}|\p{Script=Katakana}|\p{Script=Hangul}/u;
const RE_ARABIC = /\p{Script=Arabic}/u;
const RE_LATIN = /\p{Script=Latin}/u;

export function detectTextDir(text) {
  const s = String(text ?? "");
  let rtl = 0;
  let ltr = 0;
  for (const ch of s) {
    if (RE_RTL.test(ch)) rtl += 1;
    else if (/\p{L}/u.test(ch)) ltr += 1;
  }
  if (!rtl && !ltr) return "ltr";
  return rtl > ltr ? "rtl" : "ltr";
}

export function detectScriptTags(text) {
  const s = String(text ?? "");
  const tags = [];
  if (RE_LATIN.test(s)) tags.push("Latin");
  if (RE_ARABIC.test(s)) tags.push("Arabic");
  if (RE_CJK.test(s)) tags.push("CJK");
  return tags.length ? tags : ["Other"];
}

// ── 4. WordPiece → character offset alignment ────────────────────────────────

/** Strip Latin combining marks AND Arabic tashkeel/tatweel for accent-tolerant alignment. */
export function stripDiacritics(s) {
  return String(s ?? "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f\u064B-\u065F\u0670\u0640]/g, "")
    .replace(/[أإآٱ]/g, "ا")
    .replace(/ى/g, "ي")
    .normalize("NFC");
}

function buildNormMap(src) {
  let norm = "";
  const starts = [];
  const ends = [];
  let i = 0;
  for (const ch of src) {
    const len = ch.length;
    const stripped = ch
      .normalize("NFD")
      .replace(/[\u0300-\u036f\u064B-\u065F\u0670\u0640]/g, "")
      .replace(/[أإآٱ]/g, "ا")
      .replace(/ى/g, "ي");
    if (!stripped.length) {
      if (ends.length) ends[ends.length - 1] = i + len;
    } else {
      for (const c of stripped) {
        norm += c;
        for (let u = 0; u < c.length; u++) {
          starts.push(i);
          ends.push(i + len);
        }
      }
    }
    i += len;
  }
  return { norm, starts, ends };
}

/**
 * Align raw token-classification output (`{ entity, score, index, word }`) to exact source-text
 * character offsets across Latin, accented European, Latvian, Arabic RTL, and CJK scripts.
 */
export function alignTokensToText(rawTokens, text) {
  const src = String(text ?? "");
  const list = Array.isArray(rawTokens) ? rawTokens : [];
  const norm = buildNormMap(src);
  const lowerSrc = src.toLowerCase();
  const tokens = [];
  let cursor = 0;
  let nanCount = 0;

  for (let k = 0; k < list.length; k++) {
    const t = list[k] || {};
    const word = String(t.word ?? "");
    const isSubword = word.startsWith("##");
    const piece = isSubword ? word.slice(2) : word;
    const parsed = parseBioLabel(t.entity);
    let score = Number(t.score);
    if (!Number.isFinite(score)) {
      nanCount += 1;
      score = 0;
    }
    let probs = null;
    if (Array.isArray(t.probs)) {
      probs = t.probs.map((p) => {
        const n = Number(p);
        if (!Number.isFinite(n)) {
          nanCount += 1;
          return 0;
        }
        return n;
      });
    }

    let start = null;
    let end = null;
    if (word === "[UNK]") {
      while (cursor < src.length && /\s/.test(src[cursor])) cursor += 1;
      if (cursor < src.length) {
        start = cursor;
        while (cursor < src.length && !/\s/.test(src[cursor])) cursor += 1;
        end = cursor;
      }
    } else if (piece.length) {
      let at = -1;
      if (src.startsWith(piece, cursor)) at = cursor;
      else if (!isSubword) {
        let j = cursor;
        while (j < src.length && /\s/.test(src[j])) j += 1;
        if (src.startsWith(piece, j)) at = j;
        else at = src.indexOf(piece, cursor);
      } else {
        at = src.indexOf(piece, cursor);
      }

      const normPiece = stripDiacritics(piece);
      let normCursor = norm.starts.findIndex((s) => s >= cursor);
      if (normCursor < 0) normCursor = norm.norm.length;
      const nAt = normPiece.length ? norm.norm.indexOf(normPiece, normCursor) : -1;
      const normStart = nAt >= 0 ? norm.starts[nAt] : -1;
      const normEnd = nAt >= 0 ? norm.ends[nAt + normPiece.length - 1] : -1;

      if (at >= 0 && (normStart < 0 || at <= normStart)) {
        start = at;
        end = at + piece.length;
      } else if (normStart >= 0) {
        start = normStart;
        end = normEnd;
      } else {
        const lAt = lowerSrc.indexOf(piece.toLowerCase(), cursor);
        if (lAt >= 0) {
          start = lAt;
          end = lAt + piece.length;
        }
      }
      if (end != null) cursor = end;
    }

    tokens.push({
      index: Number.isFinite(Number(t.index)) ? Number(t.index) : k + 1,
      word,
      piece,
      isSubword,
      entity: parsed.raw,
      bioTag: parsed.bioTag,
      entityType: parsed.entityType,
      score,
      probs,
      start,
      end,
      surface: start != null && end != null ? src.slice(start, end) : piece,
    });
  }
  return { tokens, nanCount };
}

// ── 5. WordPiece → word grouping + BIO span merging ──────────────────────────

function labelFromProbs(probs, id2label) {
  const idx = argmax(probs);
  return { label: id2label[idx] ?? "O", score: probs[idx] ?? 0 };
}

/**
 * Fold `##` continuation pieces into whole orthographic words and assign each word ONE BIO label.
 * For CJK characters (each character is emitted as an unprefixed token), each character stays its
 * own unit and is joined in `bioMerge()`.
 */
export function groupWordPieces(alignedTokens, { strategy = DEFAULT_STRATEGY, id2label = ID2LABEL } = {}) {
  const words = [];
  let cur = null;
  const flush = () => {
    if (cur) words.push(cur);
    cur = null;
  };
  for (const t of Array.isArray(alignedTokens) ? alignedTokens : []) {
    const attaches = cur && t.isSubword && (t.start == null || cur.end == null || t.start === cur.end);
    if (attaches) {
      cur.pieces.push(t);
      if (t.end != null) cur.end = t.end;
    } else {
      flush();
      cur = { pieces: [t], start: t.start, end: t.end };
    }
  }
  flush();

  return words.map((w, wi) => {
    const pieces = w.pieces;
    const first = pieces[0];
    let label = first.entity;
    let score = first.score;
    let usedStrategy = strategy;
    if (strategy === "max") {
      let best = first;
      for (const p of pieces) if (p.score > best.score) best = p;
      label = best.entity;
      score = best.score;
    } else if (strategy === "average") {
      const withProbs = pieces.every((p) => Array.isArray(p.probs) && p.probs.length);
      if (withProbs) {
        const n = pieces[0].probs.length;
        const avg = new Array(n).fill(0);
        for (const p of pieces) for (let i = 0; i < n; i++) avg[i] += p.probs[i] / pieces.length;
        const r = labelFromProbs(avg, id2label);
        label = r.label;
        score = r.score;
      } else {
        usedStrategy = "first";
      }
    }
    const parsed = parseBioLabel(label);
    const types = new Set(pieces.map((p) => p.entityType));
    return {
      wordIndex: wi,
      start: w.start,
      end: w.end,
      text: pieces.map((p) => p.piece).join(""),
      pieces,
      label: parsed.raw,
      bioTag: parsed.bioTag,
      entityType: parsed.entityType,
      score: clamp01(score),
      strategy: usedStrategy,
      disagreement: types.size > 1,
    };
  });
}

function finalizeSpan(cur, src) {
  const scores = cur.units.map((u) => u.score);
  const mean = scores.reduce((a, b) => a + b, 0) / (scores.length || 1);
  return {
    type: cur.type,
    label: ENTITY_META[cur.type]?.label ?? cur.type,
    start: cur.start,
    end: cur.end,
    text: src.slice(cur.start, cur.end),
    score: mean,
    minScore: Math.min(...scores),
    maxScore: Math.max(...scores),
    unitCount: cur.units.length,
    pieceCount: cur.units.reduce((n, u) => n + (u.pieces ? u.pieces.length : 1), 0),
    labels: cur.units.map((u) => u.label ?? u.entity),
  };
}

/**
 * BIO-merge labelled units into entity spans:
 * - B-X opens a new X span; I-X continues an open X span with <= 1 whitespace char (or 0 gap for CJK/hyphen)
 * - Same-type zero-gap continuation for B- is allowed ONLY for non-CJK intra-word splits (e.g. hyphenated
 *   compounds like `COVID-19` or `SNCF-TGV`), NEVER across adjacent CJK characters so `法国` + `巴黎`
 *   remain two separate LOC entities!
 * - An orphan I-X opens a new span so no entity is silently dropped.
 */
export function bioMerge(units, text, { joinZeroGap = true } = {}) {
  const src = String(text ?? "");
  const spans = [];
  let cur = null;
  const close = () => {
    if (cur) spans.push(finalizeSpan(cur, src));
    cur = null;
  };
  for (const u of Array.isArray(units) ? units : []) {
    if (u.start == null || u.end == null || u.entityType === "O") {
      close();
      continue;
    }
    const gap = cur ? src.slice(cur.end, u.start) : "";
    const tight = cur && u.start >= cur.end && gap.length <= 1 && /^\s*$/.test(gap);
    const prevSlice = cur ? src.slice(Math.max(cur.start, cur.end - 1), cur.end) : "";
    const nextSlice = src.slice(u.start, Math.min(u.end, u.start + 1));
    const isCjkBoundary = RE_CJK.test(prevSlice) || RE_CJK.test(nextSlice);
    const zeroGap = joinZeroGap && cur && u.start === cur.end && !isCjkBoundary;
    if (cur && cur.type === u.entityType && ((u.bioTag === "I" && tight) || zeroGap)) {
      cur.units.push(u);
      cur.end = u.end;
    } else {
      close();
      cur = { type: u.entityType, start: u.start, end: u.end, units: [u] };
    }
  }
  close();
  return spans;
}

export function naiveTokenSpans(alignedTokens, text) {
  return bioMerge(
    (Array.isArray(alignedTokens) ? alignedTokens : []).map((t) => ({ ...t, label: t.entity })),
    text,
    { joinZeroGap: false },
  );
}

export function mergeEntities(rawTokens, text, options = {}) {
  const {
    minScore = 0,
    types = null,
    strategy = DEFAULT_STRATEGY,
    id2label = ID2LABEL,
  } = options;
  const src = String(text ?? "");
  const { tokens, nanCount } = alignTokensToText(rawTokens, src);
  const words = groupWordPieces(tokens, { strategy, id2label });
  const allSpans = bioMerge(words, src);
  const spans = filterSpans(allSpans, { minScore, types });
  const counts = countByType(spans);
  return {
    tokens,
    words,
    allSpans,
    spans,
    counts,
    nanCount,
    unaligned: tokens.filter((t) => t.start == null).length,
    disagreements: words.filter((w) => w.disagreement).length,
  };
}

export function regroupEntities(alignedTokens, text, { strategy = DEFAULT_STRATEGY, id2label = ID2LABEL } = {}) {
  const words = groupWordPieces(alignedTokens, { strategy, id2label });
  const allSpans = bioMerge(words, text);
  return { words, allSpans, disagreements: words.filter((w) => w.disagreement).length };
}

export function filterSpans(spans, { minScore = 0, types = null } = {}) {
  const allow = types instanceof Set ? types : Array.isArray(types) ? new Set(types) : null;
  const kept = (Array.isArray(spans) ? spans : [])
    .filter((s) => s && s.score >= minScore && (!allow || allow.has(s.type)))
    .slice()
    .sort((a, b) => a.start - b.start || b.end - a.end);
  const out = [];
  let lastEnd = -1;
  for (const s of kept) {
    if (s.start < lastEnd) continue;
    out.push(s);
    lastEnd = s.end;
  }
  return out;
}

export function countByType(spans) {
  const counts = { PER: 0, ORG: 0, LOC: 0, DATE: 0 };
  for (const s of Array.isArray(spans) ? spans : []) {
    if (s && counts[s.type] != null) counts[s.type] += 1;
  }
  return counts;
}

export function shiftOffsets(items, offset) {
  return (Array.isArray(items) ? items : []).map((x) => ({
    ...x,
    start: x.start == null ? null : x.start + offset,
    end: x.end == null ? null : x.end + offset,
  }));
}

// ── 6. Multilingual sentence splitting + script-aware chunking ───────────────

export function splitSentences(text) {
  const src = String(text ?? "");
  const out = [];
  const push = (start, end) => {
    let s = start;
    let e = end;
    while (s < e && /\s/.test(src[s])) s += 1;
    while (e > s && /\s/.test(src[e - 1])) e -= 1;
    if (e > s) out.push({ index: out.length, start: s, end: e, text: src.slice(s, e) });
  };
  if (typeof Intl !== "undefined" && typeof Intl.Segmenter === "function") {
    const seg = new Intl.Segmenter("und", { granularity: "sentence" });
    for (const part of seg.segment(src)) push(part.index, part.index + part.segment.length);
    return out;
  }
  const re = /[^.!?\u06D4\u061F\u3002\uFF01\uFF1F\n]+(?:[.!?\u06D4\u061F\u3002\uFF01\uFF1F]+|\n+|$)/g;
  let m;
  while ((m = re.exec(src)) !== null) {
    if (!m[0].length) {
      re.lastIndex += 1;
      continue;
    }
    push(m.index, m.index + m[0].length);
  }
  return out;
}

/**
 * Chunk long text on sentence boundaries so each pass stays safely inside DistilBERT's 512-token
 * window. CJK text averages ~1 char per WordPiece (limit 400 chars); Latin/Arabic defaults to 1000.
 */
export function chunkText(text, { maxChars = null } = {}) {
  const src = String(text ?? "");
  const limit = maxChars ?? (RE_CJK.test(src) ? 400 : 1000);
  if (src.length <= limit) return src.length ? [{ start: 0, text: src }] : [];
  const sentences = splitSentences(src);
  const chunks = [];
  let curStart = null;
  let curEnd = null;
  const flush = () => {
    if (curStart != null) chunks.push({ start: curStart, text: src.slice(curStart, curEnd) });
    curStart = null;
    curEnd = null;
  };
  for (const s of sentences) {
    if (s.end - s.start > limit) {
      flush();
      let pos = s.start;
      while (pos < s.end) {
        let cut = Math.min(s.end, pos + limit);
        if (cut < s.end) {
          const ws = src.lastIndexOf(" ", cut);
          if (ws > pos) cut = ws;
        }
        chunks.push({ start: pos, text: src.slice(pos, cut) });
        pos = cut;
        while (pos < s.end && /\s/.test(src[pos])) pos += 1;
      }
      continue;
    }
    if (curStart == null) {
      curStart = s.start;
      curEnd = s.end;
    } else if (s.end - curStart <= limit) {
      curEnd = s.end;
    } else {
      flush();
      curStart = s.start;
      curEnd = s.end;
    }
  }
  flush();
  return chunks;
}

// ── 7. Basics: Subword fertility & parallel language comparison ──────────────

/**
 * Measure WordPiece fertility for a tokenized run:
 * - `tokens`: total WordPieces emitted
 * - `units`: orthographic units (CJK chars individually + whitespace-separated Latin/Arabic words)
 * - `fertility`: WordPieces per orthographic unit
 * - `continuationPct`: percentage of WordPieces carrying `##`
 */
export function computeFertility(tokens, text) {
  const list = Array.isArray(tokens) ? tokens : [];
  const units = wordTokenize(text).filter((u) => /[\p{L}\p{N}]/u.test(u.text));
  const subwords = list.filter((t) => t.isSubword).length;
  const entityTokens = list.filter((t) => t.entityType !== "O").length;
  const unitCount = Math.max(1, units.length);
  return {
    tokenCount: list.length,
    unitCount: units.length,
    subwordCount: subwords,
    entityTokenCount: entityTokens,
    fertility: list.length ? list.length / unitCount : 0,
    continuationPct: list.length ? (subwords / list.length) * 100 : 0,
  };
}

// ── 8. Corpus-level multilingual entity index ────────────────────────────────

export function normalizeEntityKey(type, text) {
  const t = String(text ?? "")
    .normalize("NFC")
    .replace(/\s+/g, " ")
    .replace(/^[\s"'“”‘’«»「」『』([{]+|[\s"'“”‘’«»「」『』)\]}.,;:!?،؛。！？]+$/g, "")
    .toLocaleLowerCase();
  return `${type}::${t}`;
}

export function buildEntityIndex(docs) {
  const map = new Map();
  for (const d of Array.isArray(docs) ? docs : []) {
    const docLang = d?.lang || detectScriptTags(d?.text || "").join("+");
    for (const s of Array.isArray(d?.spans) ? d.spans : []) {
      const key = normalizeEntityKey(s.type, s.text);
      if (key.endsWith("::")) continue;
      let e = map.get(key);
      if (!e) {
        e = {
          key,
          type: s.type,
          variants: new Map(),
          docs: new Set(),
          langs: new Set(),
          mentions: 0,
          scoreSum: 0,
          maxScore: 0,
        };
        map.set(key, e);
      }
      e.mentions += 1;
      e.scoreSum += s.score;
      e.maxScore = Math.max(e.maxScore, s.score);
      e.docs.add(d.id);
      if (docLang) e.langs.add(docLang);
      e.variants.set(s.text, (e.variants.get(s.text) || 0) + 1);
    }
  }
  const out = [];
  for (const e of map.values()) {
    const variants = [...e.variants.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    out.push({
      key: e.key,
      type: e.type,
      text: variants[0][0],
      variants: variants.map((v) => v[0]),
      mentions: e.mentions,
      docCount: e.docs.size,
      docs: [...e.docs],
      langs: [...e.langs],
      maxScore: e.maxScore,
      meanScore: e.scoreSum / e.mentions,
    });
  }
  out.sort((a, b) => b.mentions - a.mentions || b.docCount - a.docCount || a.text.localeCompare(b.text));
  return out;
}

// ── 9. Perturbation & stress-test analysis (Wild) ────────────────────────────

export const PERTURBATION_VARIANTS = Object.freeze([
  { id: "original", label: "As written (cased + accents)" },
  { id: "strip-diacritics", label: "Diacritics stripped (Élysée→Elysee, Rīgā→Riga)" },
  { id: "lower", label: "all lowercase" },
  { id: "upper", label: "ALL CAPS" },
]);

export function makePerturbationVariant(text, id) {
  const src = String(text ?? "");
  if (id === "strip-diacritics") return stripDiacritics(src);
  if (id === "lower") return src.toLowerCase();
  if (id === "upper") return src.toUpperCase();
  return src;
}

export function analyzePerturbations(runs) {
  const keyOf = (s) => normalizeEntityKey("", stripDiacritics(s.text)).slice(2);
  const ref = Array.isArray(runs?.original) ? runs.original : [];
  const refMap = new Map();
  for (const s of ref) refMap.set(keyOf(s), s);
  const rows = [];
  for (const v of PERTURBATION_VARIANTS) {
    const spans = Array.isArray(runs?.[v.id]) ? runs[v.id] : null;
    if (!spans) continue;
    const got = new Map();
    for (const s of spans) got.set(keyOf(s), s);
    let matched = 0;
    let typeFlips = 0;
    const missed = [];
    for (const [k, s] of refMap) {
      const g = got.get(k);
      if (g) {
        matched += 1;
        if (g.type !== s.type) typeFlips += 1;
      } else missed.push(s.text);
    }
    const spurious = [...got.entries()].filter(([k]) => !refMap.has(k)).map(([, s]) => s.text);
    const meanScore = spans.length ? spans.reduce((a, s) => a + s.score, 0) / spans.length : 0;
    rows.push({
      variant: v.id,
      label: v.label,
      count: spans.length,
      matched,
      exactTypeMatches: matched - typeFlips,
      typeFlips,
      missed,
      spurious,
      recall: refMap.size ? (matched - typeFlips) / refMap.size : spans.length ? 0 : 1,
      meanScore,
    });
  }
  return rows;
}

// ── 10. Batch input parsing (RFC 4180 CSV/TSV, JSON, TXT, Markdown) ──────────

export function parseDelimited(text, delimiter = ",") {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          field += '"';
          i += 2;
          continue;
        }
        inQuotes = false;
        i += 1;
        continue;
      }
      field += ch;
      i += 1;
      continue;
    }
    if (ch === '"' && field === "") {
      inQuotes = true;
      i += 1;
      continue;
    }
    if (ch === delimiter) {
      row.push(field);
      field = "";
      i += 1;
      continue;
    }
    if (ch === "\r" || ch === "\n") {
      row.push(field);
      field = "";
      rows.push(row);
      row = [];
      if (ch === "\r" && src[i + 1] === "\n") i += 1;
      i += 1;
      continue;
    }
    field += ch;
    i += 1;
  }
  if (field !== "" || row.length) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((r) => !(r.length === 1 && r[0].trim() === ""));
}

const TEXT_COLUMNS = ["text", "body", "content", "article", "description", "summary", "message", "abstract"];
const TITLE_COLUMNS = ["title", "headline", "name", "subject", "id"];
const LANG_COLUMNS = ["lang", "language", "locale"];

function docsFromRows(rows, baseName) {
  if (!rows.length) return [];
  const header = rows[0].map((h) => String(h ?? "").trim().toLowerCase());
  let textCol = header.findIndex((h) => TEXT_COLUMNS.includes(h));
  let titleCol = header.findIndex((h) => TITLE_COLUMNS.includes(h));
  let langCol = header.findIndex((h) => LANG_COLUMNS.includes(h));
  let body = rows.slice(1);
  if (textCol < 0) {
    const looksLikeHeader = rows.length > 1 && rows[0].every((c) => String(c ?? "").length < 40);
    if (!looksLikeHeader) {
      body = rows;
      titleCol = -1;
      langCol = -1;
    }
    let maxCols = 0;
    for (const r of rows) if (r.length > maxCols) maxCols = r.length;
    const widths = new Array(maxCols).fill(0);
    for (const r of body) {
      for (let i = 0; i < r.length; i++) widths[i] += String(r[i] ?? "").length;
    }
    textCol = argmax(widths);
  }
  return body
    .map((r, i) => {
      const text = String(r[textCol] ?? "").trim();
      const title = titleCol >= 0 && r[titleCol] ? String(r[titleCol] ?? "").trim() : `${baseName} · row ${i + 1}`;
      const lang = langCol >= 0 && r[langCol] ? String(r[langCol] ?? "").trim() : "";
      return {
        id: `${baseName}-${i + 1}`,
        title,
        lang: lang || detectScriptTags(text).join("+"),
        dir: detectTextDir(text),
        text,
      };
    })
    .filter((d) => d.text);
}

function docsFromJson(value, baseName) {
  const pick = (obj) => {
    if (typeof obj === "string") return obj;
    if (!obj || typeof obj !== "object") return "";
    for (const k of TEXT_COLUMNS) if (typeof obj[k] === "string") return obj[k];
    return "";
  };
  const titleOf = (obj, i) => {
    if (obj && typeof obj === "object") {
      for (const k of TITLE_COLUMNS) if (obj[k] != null && String(obj[k]).trim()) return String(obj[k]).trim();
    }
    return `${baseName} · item ${i + 1}`;
  };
  const langOf = (obj, text) => {
    if (obj && typeof obj === "object") {
      for (const k of LANG_COLUMNS) if (obj[k] != null && String(obj[k]).trim()) return String(obj[k]).trim();
    }
    return detectScriptTags(text).join("+");
  };
  let list = value;
  if (!Array.isArray(list) && list && typeof list === "object") {
    list = Array.isArray(list.documents) ? list.documents
      : Array.isArray(list.articles) ? list.articles
      : Array.isArray(list.items) ? list.items
      : Array.isArray(list.data) ? list.data
      : [list];
  }
  if (!Array.isArray(list)) list = [list];
  return list
    .map((obj, i) => {
      const text = String(pick(obj)).trim();
      return {
        id: `${baseName}-${i + 1}`,
        title: titleOf(obj, i),
        lang: langOf(obj, text),
        dir: detectTextDir(text),
        text,
      };
    })
    .filter((d) => d.text);
}

function docsFromPlain(text, baseName, isMarkdown) {
  const src = String(text ?? "").replace(/\r\n?/g, "\n");
  let parts;
  if (isMarkdown && /^#{1,3}\s/m.test(src)) {
    parts = [];
    let cur = null;
    for (const line of src.split("\n")) {
      const h = /^#{1,3}\s+(.*)$/.exec(line);
      if (h) {
        if (cur && cur.text.trim()) parts.push(cur);
        cur = { title: h[1].trim(), text: "" };
      } else {
        if (!cur) cur = { title: "", text: "" };
        cur.text += line + "\n";
      }
    }
    if (cur && cur.text.trim()) parts.push(cur);
  } else if (/^\s*-{3,}\s*$/m.test(src)) {
    parts = src.split(/^\s*-{3,}\s*$/m).map((t) => ({ title: "", text: t }));
  } else {
    parts = src.split(/\n\s*\n/).map((t) => ({ title: "", text: t }));
  }
  const clean = (t) =>
    t
      .replace(/^\s*[-*+]\s+/gm, "")
      .replace(/[*_`]{1,3}([^*_`]+)[*_`]{1,3}/g, "$1")
      .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
      .replace(/\s*\n\s*/g, " ")
      .trim();
  return parts
    .map((p, i) => {
      const body = isMarkdown ? clean(p.text) : p.text.replace(/\s*\n\s*/g, " ").trim();
      return {
        id: `${baseName}-${i + 1}`,
        title: p.title || `${baseName} · part ${i + 1}`,
        lang: detectScriptTags(body).join("+"),
        dir: detectTextDir(body),
        text: body,
      };
    })
    .filter((d) => d.text);
}

export function parseBatchInput(filename, content, { maxDocs = 200 } = {}) {
  const name = String(filename ?? "upload.txt");
  const ext = (/\.([a-z0-9]+)$/i.exec(name)?.[1] || "txt").toLowerCase();
  const baseName = name.replace(/\.[^.]+$/, "").replace(/[^\w.-]+/g, "-").slice(0, 40) || "upload";
  let docs;
  if (ext === "csv") docs = docsFromRows(parseDelimited(content, ","), baseName);
  else if (ext === "tsv" || ext === "tab") docs = docsFromRows(parseDelimited(content, "\t"), baseName);
  else if (ext === "json") {
    let parsed;
    try {
      parsed = JSON.parse(String(content ?? ""));
    } catch (err) {
      throw new Error(`Invalid JSON in ${name}: ${err?.message ?? err}`);
    }
    docs = docsFromJson(parsed, baseName);
  } else if (ext === "md" || ext === "markdown") docs = docsFromPlain(content, baseName, true);
  else docs = docsFromPlain(content, baseName, false);
  return docs.slice(0, maxDocs);
}

// ── 11. Formula-safe exports aligned to rendered snapshot ────────────────────

/** RFC 4180 + OWASP CSV-injection-safe cell (handles leading whitespace before = + - @ TAB CR). */
export function csvCell(value) {
  let s = value == null ? "" : String(value);
  if (/^\s*[=+\-@\t\r]/.test(s)) s = `'${s}`;
  if (/[",\r\n]/.test(s) || /^\s|\s$/.test(s)) s = `"${s.replace(/"/g, '""')}"`;
  return s;
}

export function toCsv(rows, columns) {
  const cols = Array.isArray(columns) && columns.length ? columns : Object.keys(rows?.[0] ?? {});
  const lines = [cols.map(csvCell).join(",")];
  for (const r of Array.isArray(rows) ? rows : []) lines.push(cols.map((c) => csvCell(r?.[c])).join(","));
  return lines.join("\r\n") + "\r\n";
}

export function toEntityCsv(docs) {
  const rows = [];
  for (const d of Array.isArray(docs) ? docs : []) {
    for (const s of Array.isArray(d.spans) ? d.spans : []) {
      rows.push({
        doc_id: d.id,
        doc_title: d.title ?? "",
        lang: d.lang ?? "",
        type: s.type,
        entity: s.text,
        start: s.start,
        end: s.end,
        score: Number(s.score).toFixed(4),
      });
    }
  }
  return toCsv(rows, ["doc_id", "doc_title", "lang", "type", "entity", "start", "end", "score"]);
}

export function toIndexCsv(index) {
  return toCsv(
    (Array.isArray(index) ? index : []).map((e) => ({
      type: e.type,
      entity: e.text,
      mentions: e.mentions,
      doc_count: e.docCount,
      langs: (e.langs || []).join(" "),
      docs: e.docs.join(" "),
      variants: e.variants.join(" | "),
      max_score: Number(e.maxScore).toFixed(4),
      mean_score: Number(e.meanScore).toFixed(4),
    })),
    ["type", "entity", "mentions", "doc_count", "langs", "docs", "variants", "max_score", "mean_score"],
  );
}

/**
 * CJK-aware word/character tokenizer with exact offsets (for fertility + CoNLL BIO export).
 * Splits CJK Han/Kana/Hangul characters individually so `法国巴黎` becomes `法`, `国`, `巴`, `黎`.
 */
export function wordTokenize(text) {
  const src = String(text ?? "");
  const out = [];
  const re =
    /\p{Script=Han}|\p{Script=Hiragana}|\p{Script=Katakana}|\p{Script=Hangul}|(?:(?!\p{Script=Han}|\p{Script=Hiragana}|\p{Script=Katakana}|\p{Script=Hangul})[\p{L}\p{M}\p{N}])+(?:['’](?:(?!\p{Script=Han})[\p{L}\p{M}])+)*|[^\s\p{L}\p{M}\p{N}]/gu;
  let m;
  while ((m = re.exec(src)) !== null) out.push({ text: m[0], start: m.index, end: m.index + m[0].length });
  return out;
}

export function toConllBio(docs) {
  const lines = [];
  for (const d of Array.isArray(docs) ? docs : []) {
    lines.push("-DOCSTART-\tO", "");
    const spans = (Array.isArray(d.spans) ? d.spans : []).slice().sort((a, b) => a.start - b.start);
    const sentences = splitSentences(d.text);
    for (const sent of sentences) {
      const toks = wordTokenize(sent.text).map((t) => ({ ...t, start: t.start + sent.start, end: t.end + sent.start }));
      if (!toks.length) continue;
      let prevSpan = null;
      for (const t of toks) {
        const span = spans.find((s) => t.start < s.end && t.end > s.start) || null;
        let tag = "O";
        if (span) tag = `${span === prevSpan ? "I" : "B"}-${span.type}`;
        prevSpan = span;
        lines.push(`${t.text}\t${tag}`);
      }
      lines.push("");
    }
  }
  return lines.join("\n");
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      generator: "webai.show · Multilingual DistilBERT-NER (10 HRL)",
      upstreamModel: UPSTREAM_MODEL,
      onnx: ONNX_MODEL_ID,
      license: LICENSE_NAME,
      runtime: "Transformers.js 3.7.5 · WASM q8",
      ...payload,
    },
    null,
    2,
  );
}

// ── 12. Sentence co-occurrence network + layouts (Wild) ──────────────────────

export function buildCooccurrence(text, spans, { types = null } = {}) {
  const src = String(text ?? "");
  const sentences = splitSentences(src);
  const allow = types instanceof Set ? types : Array.isArray(types) ? new Set(types) : null;
  const nodes = new Map();
  const edges = new Map();
  const sentenceEntities = sentences.map(() => new Set());
  for (const s of Array.isArray(spans) ? spans : []) {
    if (allow && !allow.has(s.type)) continue;
    const key = normalizeEntityKey(s.type, s.text);
    if (key.endsWith("::")) continue;
    let n = nodes.get(key);
    if (!n) {
      n = {
        id: key,
        type: s.type,
        text: s.text,
        scripts: detectScriptTags(s.text),
        mentions: 0,
        sentences: new Set(),
        maxScore: 0,
      };
      nodes.set(key, n);
    }
    n.mentions += 1;
    n.maxScore = Math.max(n.maxScore, s.score ?? 0);
    const si = sentences.findIndex((x) => s.start >= x.start && s.start < x.end);
    if (si >= 0) {
      n.sentences.add(si);
      sentenceEntities[si].add(key);
    }
  }
  sentenceEntities.forEach((set, si) => {
    const ids = [...set].sort();
    for (let a = 0; a < ids.length; a++) {
      for (let b = a + 1; b < ids.length; b++) {
        const k = `${ids[a]}|${ids[b]}`;
        let e = edges.get(k);
        if (!e) {
          e = { id: k, source: ids[a], target: ids[b], weight: 0, sentences: [] };
          edges.set(k, e);
        }
        e.weight += 1;
        e.sentences.push(si);
      }
    }
  });
  const nodeList = [...nodes.values()].map((n) => ({ ...n, sentences: [...n.sentences].sort((a, b) => a - b) }));
  const degree = new Map(nodeList.map((n) => [n.id, 0]));
  for (const e of edges.values()) {
    degree.set(e.source, degree.get(e.source) + e.weight);
    degree.set(e.target, degree.get(e.target) + e.weight);
  }
  for (const n of nodeList) n.degree = degree.get(n.id) || 0;
  nodeList.sort((a, b) => ALL_ENTITY_TYPES.indexOf(a.type) - ALL_ENTITY_TYPES.indexOf(b.type) || b.mentions - a.mentions || a.text.localeCompare(b.text));
  return { sentences, nodes: nodeList, edges: [...edges.values()] };
}

export function neighborsOf(graph, id) {
  const out = [];
  for (const e of graph?.edges ?? []) {
    if (e.source === id) out.push({ id: e.target, weight: e.weight, sentences: e.sentences });
    else if (e.target === id) out.push({ id: e.source, weight: e.weight, sentences: e.sentences });
  }
  return out.sort((a, b) => b.weight - a.weight || a.id.localeCompare(b.id));
}

export function seededRandom(seed = 1) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function layoutGraph(graph, { mode = "force", iterations = 220, seed = 7, margin = 0.1 } = {}) {
  const nodes = graph?.nodes ?? [];
  const edges = graph?.edges ?? [];
  const pos = new Map();
  const n = nodes.length;
  if (!n) return pos;
  nodes.forEach((node, i) => {
    const ang = (2 * Math.PI * i) / n - Math.PI / 2;
    pos.set(node.id, { x: 0.5 + 0.38 * Math.cos(ang), y: 0.5 + 0.38 * Math.sin(ang) });
  });
  if (mode === "force" && n > 1) {
    const rnd = seededRandom(seed);
    for (const p of pos.values()) {
      p.x += (rnd() - 0.5) * 0.05;
      p.y += (rnd() - 0.5) * 0.05;
    }
    const k = Math.sqrt(1 / n) * 0.75;
    let temp = 0.1;
    for (let it = 0; it < iterations; it++) {
      const disp = new Map(nodes.map((nd) => [nd.id, { x: 0, y: 0 }]));
      for (let a = 0; a < n; a++) {
        for (let b = a + 1; b < n; b++) {
          const pa = pos.get(nodes[a].id);
          const pb = pos.get(nodes[b].id);
          let dx = pa.x - pb.x;
          let dy = pa.y - pb.y;
          let d = Math.hypot(dx, dy);
          if (d < 1e-4) {
            dx = 1e-3;
            dy = 0;
            d = 1e-3;
          }
          const f = (k * k) / d;
          const da = disp.get(nodes[a].id);
          const db = disp.get(nodes[b].id);
          da.x += (dx / d) * f;
          da.y += (dy / d) * f;
          db.x -= (dx / d) * f;
          db.y -= (dy / d) * f;
        }
      }
      for (const e of edges) {
        const pa = pos.get(e.source);
        const pb = pos.get(e.target);
        if (!pa || !pb) continue;
        const dx = pa.x - pb.x;
        const dy = pa.y - pb.y;
        const d = Math.max(1e-4, Math.hypot(dx, dy));
        const f = ((d * d) / k) * Math.min(3, 1 + 0.35 * (e.weight - 1));
        const da = disp.get(e.source);
        const db = disp.get(e.target);
        da.x -= (dx / d) * f;
        da.y -= (dy / d) * f;
        db.x += (dx / d) * f;
        db.y += (dy / d) * f;
      }
      for (const nd of nodes) {
        const p = pos.get(nd.id);
        const dsp = disp.get(nd.id);
        dsp.x += (0.5 - p.x) * 0.6 * k;
        dsp.y += (0.5 - p.y) * 0.6 * k;
        const len = Math.max(1e-6, Math.hypot(dsp.x, dsp.y));
        p.x += (dsp.x / len) * Math.min(len, temp);
        p.y += (dsp.y / len) * Math.min(len, temp);
      }
      temp = Math.max(0.004, temp * 0.97);
    }
  }
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of pos.values()) {
    minX = Math.min(minX, p.x);
    minY = Math.min(minY, p.y);
    maxX = Math.max(maxX, p.x);
    maxY = Math.max(maxY, p.y);
  }
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;
  for (const p of pos.values()) {
    p.x = n === 1 ? 0.5 : margin + ((p.x - minX) / spanX) * (1 - 2 * margin);
    p.y = n === 1 ? 0.5 : margin + ((p.y - minY) / spanY) * (1 - 2 * margin);
  }
  return pos;
}

export function hitTestNode(positions, x, y, radius = 0.05) {
  let best = null;
  let bestD = radius;
  for (const [id, p] of positions ?? []) {
    const d = Math.hypot(p.x - x, p.y - y);
    if (d <= bestD) {
      bestD = d;
      best = id;
    }
  }
  return best;
}

// ── 13. Selective redaction by entity class (Wild) ───────────────────────────

export const REDACTION_MODES = Object.freeze(["tag", "block", "pseudonym"]);

export function redactEntities(text, spans, { types = ENTITY_TYPES, mode = "tag" } = {}) {
  const src = String(text ?? "");
  const allow = types instanceof Set ? types : new Set(types ?? []);
  const sorted = filterSpans(spans, {});
  const pseudo = new Map();
  const perTypeCounter = { PER: 0, ORG: 0, LOC: 0, DATE: 0 };
  let out = "";
  let cursor = 0;
  const replacements = [];
  let keptCount = 0;
  for (const s of sorted) {
    if (!allow.has(s.type)) {
      keptCount += 1;
      continue;
    }
    out += src.slice(cursor, s.start);
    let rep;
    if (mode === "block") rep = "█".repeat(Math.max(1, [...s.text].length));
    else if (mode === "pseudonym") {
      const key = normalizeEntityKey(s.type, s.text);
      if (!pseudo.has(key)) {
        perTypeCounter[s.type] = (perTypeCounter[s.type] || 0) + 1;
        pseudo.set(key, `[${s.type}_${perTypeCounter[s.type]}]`);
      }
      rep = pseudo.get(key);
    } else rep = `[${s.type}]`;
    const redactedStart = out.length;
    out += rep;
    replacements.push({
      type: s.type,
      original: s.text,
      replacement: rep,
      start: s.start,
      end: s.end,
      redactedStart,
      redactedEnd: out.length,
      score: s.score,
    });
    cursor = s.end;
  }
  out += src.slice(cursor);
  return { redactedText: out, replacements, count: replacements.length, keptCount };
}

// ── 14. Stage 2 (multi-model) — Cross-Lingual Entity Linking & Clustering ────

/**
 * Deduplicate identical surface forms within the same type and retain each mention's source
 * sentence for inspection/export while setting `embedInput` to the entity surface text (`s.text`).
 */
export function buildEntityContexts(text, spans, { maxMentions = 32 } = {}) {
  const sentences = splitSentences(text);
  const seen = new Map();
  const items = [];
  const list = filterSpans(spans, {});
  for (const s of list) {
    const key = normalizeEntityKey(s.type, s.text);
    if (key.endsWith("::") || seen.has(key)) continue;
    const si = sentences.findIndex((x) => s.start >= x.start && s.start < x.end);
    const sentence = si >= 0 ? sentences[si].text : String(text ?? "");
    const item = {
      index: items.length,
      key,
      type: s.type,
      entity: s.text,
      score: s.score,
      scripts: detectScriptTags(s.text),
      dir: detectTextDir(s.text),
      sentenceIndex: si,
      sentence,
      embedInput: s.text,
    };
    seen.set(key, item);
    items.push(item);
    if (items.length >= maxMentions) break;
  }
  return { items, sentences };
}

export function cosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length || !a.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = Number(a[i]);
    const y = Number(b[i]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

/**
 * Link and cluster cross-lingual entity mentions from their 384-d MiniLM embeddings.
 * Uses connected components over pairs with cosine similarity >= `threshold` (optionally
 * constrained to matching entity types `sameTypeOnly`).
 */
export function clusterCrossLingualEntities(items, vectors, { threshold = 0.78, sameTypeOnly = true } = {}) {
  const list = Array.isArray(items) ? items : [];
  const vecs = Array.isArray(vectors) ? vectors : [];
  const n = Math.min(list.length, vecs.length);
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (x) => (parent[x] === x ? x : (parent[x] = find(parent[x])));
  const unite = (a, b) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[rb] = ra;
  };

  const pairs = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (sameTypeOnly && list[i].type !== list[j].type) continue;
      const sim = cosineSimilarity(vecs[i], vecs[j]);
      const crossScript = list[i].scripts.join("+") !== list[j].scripts.join("+");
      if (sim >= threshold) {
        unite(i, j);
        pairs.push({
          aIndex: i,
          bIndex: j,
          a: list[i],
          b: list[j],
          sim,
          crossScript,
        });
      }
    }
  }
  pairs.sort((x, y) => y.sim - x.sim);

  const groups = new Map();
  for (let i = 0; i < n; i++) {
    const root = find(i);
    if (!groups.has(root)) groups.set(root, []);
    groups.get(root).push(list[i]);
  }

  const clusters = [];
  for (const members of groups.values()) {
    const scripts = [...new Set(members.flatMap((m) => m.scripts))];
    const types = [...new Set(members.map((m) => m.type))];
    const clusterPairs = [];
    for (let a = 0; a < members.length; a++) {
      for (let b = a + 1; b < members.length; b++) {
        clusterPairs.push(cosineSimilarity(vecs[members[a].index], vecs[members[b].index]));
      }
    }
    const meanSim = clusterPairs.length ? clusterPairs.reduce((s, v) => s + v, 0) / clusterPairs.length : 1;
    const minSim = clusterPairs.length ? Math.min(...clusterPairs) : 1;
    clusters.push({
      id: `cluster-${clusters.length + 1}`,
      canonical: members[0].entity,
      type: types[0],
      types,
      members,
      size: members.length,
      scripts,
      crossScript: scripts.length > 1,
      meanSim,
      minSim,
    });
  }
  clusters.sort((a, b) => b.size - a.size || Number(b.crossScript) - Number(a.crossScript) || a.canonical.localeCompare(b.canonical));
  return { clusters, pairs };
}

// ── 15. Pipeline explainer strip ─────────────────────────────────────────────

export const ARCHITECTURE_STAGES = Object.freeze([
  { label: "mBERT WordPiece (119.5K)", detail: "Cased 119,547-entry multilingual vocabulary splits Latin, Arabic & CJK (Paris→Paris, باريس→باريس, 巴黎→巴+黎)." },
  { label: "Multilingual DistilBERT", detail: "6 transformer layers, 768-d hidden states, ~135M params (119.5K embedding matrix), int8 q8 weights." },
  { label: "9-slot BIO head", detail: "Linear head → 9 logits per WordPiece: O, B-/I-DATE (untrained), B-/I-PER, B-/I-ORG, B-/I-LOC." },
  { label: "Script-aware BIO merge", detail: "Folds ##pieces into words, respects CJK non-spacing boundaries, and preserves RTL spans." },
]);
