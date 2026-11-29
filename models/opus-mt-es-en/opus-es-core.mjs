// Pure, Node-testable domain core for OPUS-MT ES→EN (Helsinki-NLP/opus-mt-es-en → Xenova/opus-mt-es-en).
// Zero DOM or browser globals: runs identically in the Web Worker, browser pages, and Node unit tests.

export const UPSTREAM_MODEL_ID = "Helsinki-NLP/opus-mt-es-en";
export const MODEL_ID = "Xenova/opus-mt-es-en";
export const MODEL_LICENSE = "Apache-2.0";
export const PIPELINE_TASK = "translation";
export const WASM_DTYPE = "q8";
export const ENCODER_SIZE_BYTES = 52_899_742;
export const DECODER_SIZE_BYTES = 60_212_804;
export const WASM_SIZE_BYTES = ENCODER_SIZE_BYTES + DECODER_SIZE_BYTES; // 113,112,546 B (113.11 MB)
export const WASM_SIZE_MB = 113.11;
export const VOCAB_SIZE = 65_001;
export const MAX_POSITION_EMBEDDINGS = 512;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;

export const STAGE2_MODEL_ID = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 70;
export const STAGE2_LICENSE = "MIT";

export const DEFAULT_NUM_BEAMS = 1;
export const MIN_NUM_BEAMS = 1;
export const MAX_NUM_BEAMS = 4;
export const DEFAULT_MAX_NEW_TOKENS = 256;
export const MIN_MAX_NEW_TOKENS = 32;
export const MAX_MAX_NEW_TOKENS = 512;

// ── Architecture pipeline strip metadata ─────────────────────────────────────

export const ARCHITECTURE_STAGES = [
  {
    step: "1. SentencePiece",
    detail: "Shared 65,001-piece ES/EN vocabulary keeps accents (á é í ó ú ñ ü) intact and splits enclitic verbs (dí + melo) without OOV loss.",
  },
  {
    step: "2. 6-Layer Encoder",
    detail: "encoder_model_quantized.onnx (52.90 MB q8): d_model=512, 8 heads, Swish FFN=2048, static sinusoidal positions (512 max).",
  },
  {
    step: "3. 6-Layer Decoder",
    detail: "decoder_model_merged_quantized.onnx (60.21 MB q8): KV-cached autoregressive cross-attention that restores the subjects Spanish drops (pro-drop).",
  },
  {
    step: "4. Greedy / Beam Search",
    detail: "num_beams=1 for snappy real-time output or num_beams=2..4 (config default 4) to search clitic and adjective-noun reordering globally.",
  },
];

// ── Overview Presets (5 curated Spanish registers) ───────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "news-tech",
    label: "News / Tech",
    register: "Spanish technology press · accents & pro-drop subjects",
    text: "¡Buenos días! Hoy hace sol en Madrid. Investigadores de la Universidad de Barcelona han publicado un nuevo modelo de lenguaje que se ejecuta por completo en el navegador, porque todos los pesos se guardan en la memoria local del dispositivo.",
  },
  {
    id: "formal-letter",
    label: "Formal Letter (usted)",
    register: "Formal usted register · abbreviations Sr., Dra., p. ej.",
    text: "Estimado Sr. Martínez: le escribo en nombre de la Dra. Ruiz para confirmar la reunión del próximo lunes. Le rogamos que traiga la documentación pendiente, p. ej. el contrato firmado y las facturas de marzo. ¿Podría usted confirmarnos su asistencia antes del viernes? Atentamente, Lic. Ana Gómez.",
  },
  {
    id: "cinema-dialogue",
    label: "Cinema Dialogue",
    register: "Castilian film dialogue · inverted ¿ ¡ punctuation",
    text: "¿De verdad crees que vendrá esta noche? ¡No me lo puedo creer! Llevamos tres años esperándolo y ahora, de repente, nos llama desde Sevilla. Dímelo con sinceridad: ¿tú confías en él?",
  },
  {
    id: "latam-support",
    label: "LatAm Customer Email",
    register: "Latin American Spanish · computadora, celular, carro",
    text: "Hola, buenas tardes. Compré una computadora portátil en su tienda en línea y desde ayer no enciende. También intenté conectar mi celular, pero el cargador se calienta mucho. ¿Me pueden ayudar? Necesito la computadora para trabajar el lunes.",
  },
  {
    id: "recipe-imperative",
    label: "Recipe (Imperatives)",
    register: "Instructional imperatives with enclitic pronouns",
    text: "Pela las patatas y córtalas en rodajas finas. Calienta el aceite en una sartén grande y fríelas a fuego medio durante diez minutos. Bate los huevos, añádelos a la sartén y dale la vuelta a la tortilla con cuidado.",
  },
];

// ── Basics Presets (Greedy vs Beam Search, Clitics & Subword Fertility) ──────

export const BASICS_PRESETS = [
  {
    id: "enclitic-imperative",
    label: "Enclitic Imperatives",
    note: "Spanish glues object pronouns onto imperatives and gerunds (dímelo = di + me + lo, enviándoselo = enviando + se + lo). MarianMT must unpack one orthographic word into a three-word English phrase.",
    text: "Dímelo ahora mismo y no se lo cuentes a nadie; cuando termines el informe, envíaselo al director antes de las cinco.",
  },
  {
    id: "pro-drop",
    label: "Pro-Drop Subjects",
    note: "Spanish routinely omits subject pronouns because the verb ending encodes person (llegamos = we arrived). The decoder must recover the English subject from morphology alone.",
    text: "Llegamos tarde porque perdimos el tren, pero ya hemos hablado con el cliente y mañana le enviaremos el presupuesto definitivo.",
  },
  {
    id: "subjunctive",
    label: "Subjunctive Mood",
    note: "The subjunctive (que vengas, si tuviera) has no direct English morphology; beam search often picks a more natural modal or conditional construction than greedy decoding.",
    text: "Espero que vengas a la fiesta, aunque llueva; si tuviera más tiempo, te ayudaría a preparar la presentación.",
  },
  {
    id: "adjective-order",
    label: "Noun-Adjective Order",
    note: "Spanish places most adjectives after the noun (la casa blanca vieja). Watch how greedy vs beam decoding reorders stacked modifiers into English adjective-noun order.",
    text: "El gobierno español aprobó ayer una ley ambiental muy ambiciosa para proteger los bosques mediterráneos más antiguos del país.",
  },
];

// Single-word clitic / accent / conjugation probes for the live SentencePiece explorer.
export const CLITIC_PROBES = [
  { word: "dímelo", morphology: "di (tell, tú imperative) + me (to me) + lo (it)", kind: "enclitic" },
  { word: "enviándoselo", morphology: "enviando (sending) + se (to him/her/them) + lo (it)", kind: "enclitic" },
  { word: "cómpratelo", morphology: "compra (buy) + te (for yourself) + lo (it)", kind: "enclitic" },
  { word: "explicándonoslo", morphology: "explicando (explaining) + nos (to us) + lo (it)", kind: "enclitic" },
  { word: "levantarse", morphology: "levantar (to raise) + se (reflexive) = to get up", kind: "reflexive" },
  { word: "hablaríamos", morphology: "habl- + -aría- (conditional) + -mos (we) = we would speak", kind: "conjugation" },
  { word: "pidiéramos", morphology: "pid- + -iéra- (imperfect subjunctive) + -mos (we) = (if) we asked", kind: "conjugation" },
  { word: "desafortunadamente", morphology: "des- + afortunada + -mente = unfortunately", kind: "derivation" },
  { word: "pingüino", morphology: "diaeresis ü keeps the 'u' pronounced = penguin", kind: "accent" },
  { word: "año", morphology: "ñ is a distinct letter: año (year) vs ano (anus)", kind: "accent" },
];

// ── Practical Presets (.SRT Cinema, Support CSV, News TXT) ───────────────────

export const PRACTICAL_SRT_PRESET = `1
00:00:01,200 --> 00:00:04,300
¿Dónde estabas anoche?
Te llamé cinco veces.

2
00:00:04,600 --> 00:00:07,900
Estaba en casa de mi abuela,
en Toledo. No tenía cobertura.

3
00:00:08,200 --> 00:00:11,800
¡No me mientas! Tu hermana
me dijo que te vio en el centro.

4
00:00:12,100 --> 00:00:15,600
Vale, vale... Fui a comprarte
un regalo para tu cumpleaños.

5
00:00:15,900 --> 00:00:19,400
Lo siento mucho. Prometo
que no volveré a dudar de ti.
`;

export const PRACTICAL_CSV_PRESET = `ticket_id,category,spanish_text,priority
ES-2041,Facturación,"Me cobraron dos veces la suscripción anual después de cancelarla. Por favor, devuélvanme el importe lo antes posible.",alta
ES-2042,Técnico,"Desde la última actualización, la aplicación se cierra cuando el nombre del archivo contiene la letra ñ o tildes como á, é, í.",alta
ES-2043,Privacidad,"Solicito la eliminación completa de mi cuenta y de todos mis datos personales, según el Reglamento General de Protección de Datos.",media
ES-2044,Envíos,"El seguimiento del paquete no se actualiza desde hace cuatro días, aunque la confirmación decía que llegaría ayer.",media
ES-2045,Comentarios,"La nueva búsqueda sin conexión funciona rapidísimo y le ahorró a nuestro equipo de soporte en Monterrey varias horas esta semana.",baja
`;

export const PRACTICAL_TXT_PRESET = `El Ayuntamiento de Valencia ha presentado hoy un plan para reducir el tráfico en el centro histórico. Según la alcaldesa, la medida entrará en vigor el 1 de marzo y afectará a unos 20.000 vehículos diarios.

Los comerciantes de la zona se muestran divididos. Algunos temen perder clientes, mientras que otros creen que las calles peatonales atraerán a más turistas. La Sra. López, dueña de una librería, afirma que «la clave será el transporte público».

El plan incluye nuevas líneas de autobús eléctrico y 15 km de carriles bici. ¿Será suficiente? Los expertos recuerdan que medidas similares en Pontevedra redujeron las emisiones un 60 % en una década.`;

// ── Wild Presets (False Friends, Regional Dialects, tú vs usted) ─────────────

export const FALSE_FRIENDS = [
  {
    id: "embarazada",
    term: "embarazada",
    trap: "embarrassed",
    meaning: "pregnant",
    sentence: "Mi hermana está embarazada de cinco meses y no puede viajar en avión.",
    trapRe: "embarrass",
    correctRe: "pregnan",
  },
  {
    id: "actualmente",
    term: "actualmente",
    trap: "actually",
    meaning: "currently / nowadays",
    sentence: "Actualmente trabajo en una empresa de software en Bogotá.",
    trapRe: "\\bactually\\b",
    correctRe: "current|now|present|today",
  },
  {
    id: "sensible",
    term: "sensible",
    trap: "sensible",
    meaning: "sensitive",
    sentence: "Tengo la piel muy sensible y me quemo con el sol enseguida.",
    trapRe: "\\bsensible\\b",
    correctRe: "sensitiv",
  },
  {
    id: "exito",
    term: "éxito",
    trap: "exit",
    meaning: "success / hit",
    sentence: "La película fue un éxito enorme en toda Latinoamérica.",
    trapRe: "\\bexit",
    correctRe: "success|hit|smash",
  },
  {
    id: "asistir",
    term: "asistir",
    trap: "assist",
    meaning: "to attend",
    sentence: "No pude asistir a la reunión del martes porque estaba enfermo.",
    trapRe: "\\bassist",
    correctRe: "attend|make it|go to|be at",
  },
  {
    id: "constipado",
    term: "constipado",
    trap: "constipated",
    meaning: "having a cold",
    sentence: "Hoy no voy a la oficina porque estoy constipado y tengo fiebre.",
    trapRe: "constipat",
    correctRe: "\\bcold\\b|flu|sick|ill",
  },
  {
    id: "libreria",
    term: "librería",
    trap: "library",
    meaning: "bookshop / bookstore",
    sentence: "Compré tres novelas en la librería de la esquina.",
    trapRe: "librar",
    correctRe: "book ?(shop|store)|bookseller",
  },
  {
    id: "carpeta",
    term: "carpeta",
    trap: "carpet",
    meaning: "folder",
    sentence: "Guarda todos los documentos en la carpeta azul del escritorio.",
    trapRe: "carpet",
    correctRe: "folder|binder|file",
  },
];

export const DIALECT_SETS = [
  {
    id: "transport",
    label: "Car, bus & computer",
    gloss: "Spain coche/autobús/ordenador · Mexico carro/camión/computadora · Rioplatense auto/colectivo/computadora",
    spain: "Cogí el autobús porque mi coche está en el taller y tengo que llevar el ordenador a la oficina.",
    mexico: "Tomé el camión porque mi carro está en el taller y tengo que llevar la computadora a la oficina.",
    rioplatense: "Me tomé el colectivo porque mi auto está en el taller y tengo que llevar la computadora a la oficina.",
  },
  {
    id: "slang-cool",
    label: "“Cool!” slang",
    gloss: "Spain ¡Qué guay! · Mexico ¡Qué padre! · Rioplatense ¡Qué copado! — all mean 'How cool!'",
    spain: "¡Qué guay! Mañana vamos a la playa con mis amigos.",
    mexico: "¡Qué padre! Mañana vamos a la playa con mis amigos.",
    rioplatense: "¡Qué copado! Mañana vamos a la playa con mis amigos.",
  },
  {
    id: "voseo",
    label: "vosotros / tú / vos (voseo)",
    gloss: "Spain plural vosotros queréis · Mexico tú quieres · Rioplatense voseo vos querés — 'Do you want to come?'",
    spain: "¿Vosotros queréis venir a cenar conmigo esta noche?",
    mexico: "¿Tú quieres venir a cenar conmigo esta noche?",
    rioplatense: "¿Vos querés venir a cenar conmigo esta noche?",
  },
  {
    id: "phone-money",
    label: "Phone, money & juice",
    gloss: "Spain móvil/pasta/zumo · Mexico celular/lana/jugo · Rioplatense celular/guita/jugo",
    spain: "Se me ha roto el móvil y no tengo pasta para comprar otro; ¿me invitas a un zumo?",
    mexico: "Se me rompió el celular y no tengo lana para comprar otro; ¿me invitas un jugo?",
    rioplatense: "Se me rompió el celular y no tengo guita para comprar otro; ¿me invitás un jugo?",
  },
];

export const REGISTER_PAIRS = [
  {
    id: "help",
    label: "Asking for help",
    formal: "¿Podría usted ayudarme con este formulario, por favor? Le agradecería mucho su paciencia.",
    casual: "¿Puedes ayudarme con este formulario? Te lo agradecería mucho, de verdad.",
  },
  {
    id: "complaint",
    label: "Customer complaint",
    formal: "Lamentamos informarle de que su pedido ha sido retrasado. Le rogamos que disculpe las molestias.",
    casual: "Oye, siento decirte que tu pedido se ha retrasado. Perdona el lío.",
  },
  {
    id: "invitation",
    label: "Dinner invitation",
    formal: "Señora García, ¿le gustaría acompañarnos a cenar el sábado? Sería un honor contar con usted.",
    casual: "Oye, Lucía, ¿te apetece venir a cenar el sábado? Nos encantaría que vinieras.",
  },
];

// ── Multi-Model Presets (Spanish Ticket → EN Translation → Zero-Shot NLI) ────

export const DEFAULT_ROUTING_LABELS =
  "billing dispute and refund, technical bug or outage, data privacy request, positive customer feedback, shipping and delivery issue";

export const MULTI_MODEL_PRESETS = [
  {
    id: "billing-refund",
    label: "Billing Dispute (ES)",
    expectedTopic: "billing dispute and refund",
    text: "Buenas tardes. En el extracto de mi tarjeta de crédito de noviembre aparece dos veces el cargo anual de 149 euros, aunque cancelé mi suscripción el 2 de octubre dentro del plazo. Les ruego que me devuelvan el importe cobrado de más en un plazo de cinco días hábiles.",
  },
  {
    id: "tech-outage",
    label: "Technical Outage (MX)",
    expectedTopic: "technical bug or outage",
    text: "Aviso urgente: desde las 8:30 todos nuestros empleados reciben el error 503 al llamar a la API. La sincronización automática de la base de datos se corta a los diez segundos y bloquea todo nuestro sistema de inventario en Guadalajara.",
  },
  {
    id: "privacy-request",
    label: "Privacy Request (ES)",
    expectedTopic: "data privacy request",
    text: "Por medio de la presente ejerzo mi derecho de acceso y supresión de datos personales. Les solicito que me envíen una copia de toda la información que tienen almacenada sobre mí y que eliminen mi perfil de forma definitiva.",
  },
  {
    id: "shipping-delay",
    label: "Shipping Delay (AR)",
    expectedTopic: "shipping and delivery issue",
    text: "Hola, compré una impresora hace dos semanas y el envío sigue retrasado. La empresa de mensajería dice que el paquete está en el depósito de Córdoba desde el lunes. ¿Me podés confirmar cuándo lo van a entregar?",
  },
  {
    id: "positive-praise",
    label: "Positive Feedback (CO)",
    expectedTopic: "positive customer feedback",
    text: "¡Muchísimas gracias a todo su equipo! La nueva herramienta de traducción sin conexión funciona de maravilla en nuestros portátiles, nos ahorra muchísimo tiempo cada semana y a todos en la redacción de Medellín les encanta.",
  },
];

// ── Pure Utilities ───────────────────────────────────────────────────────────

export function clampNumBeams(value) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return DEFAULT_NUM_BEAMS;
  return Math.max(MIN_NUM_BEAMS, Math.min(MAX_NUM_BEAMS, n));
}

export function clampMaxNewTokens(value) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return DEFAULT_MAX_NEW_TOKENS;
  return Math.max(MIN_MAX_NEW_TOKENS, Math.min(MAX_MAX_NEW_TOKENS, n));
}

export function calcTokensPerSec(tokenCount, ms) {
  const toks = Number(tokenCount);
  const dur = Number(ms);
  if (!Number.isFinite(toks) || !Number.isFinite(dur) || toks <= 0 || dur <= 0) return 0;
  return Math.round((toks / (dur / 1000)) * 10) / 10;
}

export function formatDurationMs(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n < 0) return "–";
  if (n < 1000) return `${Math.round(n)} ms`;
  return `${(n / 1000).toFixed(2)} s`;
}

// Common Spanish abbreviations that carry a trailing period and must NOT end a sentence.
const SPANISH_ABBREVIATIONS = new Set([
  "sr",
  "sra",
  "srta",
  "sres",
  "dr",
  "dra",
  "lic",
  "ing",
  "prof",
  "d",
  "dña",
  "ud",
  "uds",
  "vd",
  "vds",
  "ej",
  "etc",
  "pág",
  "págs",
  "núm",
  "n.º",
  "aprox",
  "av",
  "avda",
  "tel",
  "telf",
  "dpto",
  "depto",
  "admón",
  "cía",
  "vol",
  "cap",
  "art",
  "fig",
  "ee.uu",
  "s.a",
  "s.l",
  "a.c",
  "d.c",
]);

const SPANISH_LETTER = "A-Za-zÁÉÍÓÚÜÑáéíóúüñ";

/**
 * Split Spanish text into sentences. Respects inverted ¿…? / ¡…! pairs (a "?" or "!" only ends a
 * sentence once its matching opener is closed), abbreviations (Sr., Sra., Dr., p. ej., EE.UU.),
 * single-letter initials, ordinals (1.º, 2.ª), and only splits a period when the next sentence
 * starts with an uppercase letter, digit, inverted mark, or opening quote/dash.
 */
export function splitSpanishSentences(text) {
  const raw = String(text ?? "").trim();
  if (!raw) return [];

  const sentences = [];
  const paragraphs = raw.split(/\r?\n+/).map((p) => p.trim()).filter(Boolean);
  const tokenRe = new RegExp(`([${SPANISH_LETTER}0-9.ºª]+)$`);
  const initialRe = new RegExp(`^[${SPANISH_LETTER}]$`);
  const startRe = new RegExp(`^[A-ZÁÉÍÓÚÜÑ0-9¿¡«"“'(—–-]`);

  for (const para of paragraphs) {
    let start = 0;
    let openQuestion = 0;
    let openExclaim = 0;
    for (let i = 0; i < para.length; i++) {
      const ch = para[i];
      if (ch === "¿") openQuestion += 1;
      else if (ch === "¡") openExclaim += 1;
      if (ch !== "." && ch !== "!" && ch !== "?" && ch !== "…") continue;

      if (ch === "?") openQuestion = Math.max(0, openQuestion - 1);
      if (ch === "!") openExclaim = Math.max(0, openExclaim - 1);

      // Absorb runs of terminal punctuation ("?!", "...", "!!") and closing quotes/brackets.
      let end = i + 1;
      while (end < para.length && /[.!?…]/.test(para[end])) {
        if (para[end] === "?") openQuestion = Math.max(0, openQuestion - 1);
        if (para[end] === "!") openExclaim = Math.max(0, openExclaim - 1);
        end += 1;
      }
      while (end < para.length && /["'»”)\]]/.test(para[end])) end += 1;

      // Must be followed by whitespace or end-of-paragraph to split.
      if (end < para.length && !/\s/.test(para[end])) {
        i = end - 1;
        continue;
      }
      // Still inside an open ¿…? or ¡…! pair (e.g. "¡Hola! ¿qué tal?" nested inside quotes): keep going.
      if (openQuestion > 0 || openExclaim > 0) {
        i = end - 1;
        continue;
      }

      const after = para.slice(end).trimStart();
      if (after && !startRe.test(after)) {
        // Next word starts lowercase: abbreviation, ellipsis mid-sentence, or "—dijo" style continuation.
        i = end - 1;
        continue;
      }

      if (ch === "." && end === i + 1) {
        const before = para.slice(start, i);
        const tokenMatch = before.match(tokenRe);
        const prevToken = tokenMatch ? tokenMatch[1] : "";
        const lower = prevToken.toLowerCase();
        if (SPANISH_ABBREVIATIONS.has(lower) || initialRe.test(prevToken)) {
          continue;
        }
      }

      const chunk = para.slice(start, end).trim();
      if (chunk) sentences.push(chunk);
      start = end;
      while (start < para.length && /\s/.test(para[start])) start += 1;
      i = start - 1;
    }

    const tail = para.slice(start).trim();
    if (tail) sentences.push(tail);
  }

  return sentences;
}

/**
 * Classify SentencePiece subword tokens for visualization.
 * SentencePiece marks word starts with U+2581 ('▁').
 */
export function formatSubwordPieces(tokens, sourceText = "") {
  const list = Array.isArray(tokens) ? tokens : [];
  const pieces = list.map((raw, idx) => {
    const token = String(raw ?? "");
    const isSpecial =
      token === "</s>" ||
      token === "<pad>" ||
      token === "<unk>" ||
      /^<.*>$/.test(token);
    const isWordStart = !isSpecial && token.startsWith("▁");
    const display = isWordStart ? token.slice(1) || "▁" : token;
    return {
      index: idx,
      raw: token,
      display,
      kind: isSpecial ? "special" : isWordStart ? "start" : "subword",
    };
  });

  const contentPieces = pieces.filter((p) => p.kind !== "special");
  const subwordCount = contentPieces.filter((p) => p.kind === "subword").length;
  const wordCount = String(sourceText || "")
    .trim()
    .split(/\s+/)
    .filter(Boolean).length;
  const fertility = wordCount > 0 ? Math.round((contentPieces.length / wordCount) * 100) / 100 : 0;

  return {
    pieces,
    totalPieces: pieces.length,
    contentPieces: contentPieces.length,
    subwordCount,
    wordCount,
    fertility,
  };
}

/**
 * Group SentencePiece pieces into whole source words (each '▁' word-start opens a new group) so the
 * UI can show per-word subword fertility — e.g. "enviándoselo" → [▁envi, ándo, selo] = 3 pieces.
 * Punctuation pieces that SentencePiece emits as separate word starts (e.g. "▁¿") stay as their own group.
 */
export function groupPiecesByWord(formatted) {
  const pieces = Array.isArray(formatted?.pieces) ? formatted.pieces : [];
  const groups = [];
  for (const p of pieces) {
    if (p.kind === "special") continue;
    if (p.kind === "start" || !groups.length) {
      groups.push({ word: p.display === "▁" ? "" : p.display, pieces: [p.display] });
    } else {
      const g = groups[groups.length - 1];
      g.word += p.display;
      g.pieces.push(p.display);
    }
  }
  return groups
    .filter((g) => g.word.length > 0)
    .map((g) => ({ word: g.word, pieces: g.pieces, count: g.pieces.length }));
}

/**
 * Deterministic word-level LCS diff between two English outputs (Greedy vs Beam, Spain vs Mexico,
 * usted vs tú) so pages can visually highlight lexical and reordering differences.
 */
export function computeWordDiff(greedyText, beamText) {
  const a = String(greedyText ?? "").trim().split(/\s+/).filter(Boolean);
  const b = String(beamText ?? "").trim().split(/\s+/).filter(Boolean);
  const m = a.length;
  const n = b.length;

  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (a[i] === b[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
      else dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
    }
  }

  const ops = [];
  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (a[i] === b[j]) {
      ops.push({ kind: "same", word: a[i] });
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      ops.push({ kind: "removed", word: a[i] });
      i += 1;
    } else {
      ops.push({ kind: "added", word: b[j] });
      j += 1;
    }
  }
  while (i < m) ops.push({ kind: "removed", word: a[i++] });
  while (j < n) ops.push({ kind: "added", word: b[j++] });

  const changedWords = ops.filter((o) => o.kind !== "same").length;
  return {
    ops,
    identical: changedWords === 0 && a.join(" ") === b.join(" "),
    changedWords,
    greedyWords: m,
    beamWords: n,
  };
}

/**
 * Score a LIVE English translation of a false-friend sentence: did the model fall into the
 * look-alike trap (e.g. embarazada → "embarrassed") or produce the true meaning ("pregnant")?
 * Pure regex over the model's actual output — never a canned answer.
 */
export function judgeFalseFriend(translation, item) {
  const out = String(translation ?? "");
  const trapHit = item?.trapRe ? new RegExp(item.trapRe, "i").test(out) : false;
  const correctHit = item?.correctRe ? new RegExp(item.correctRe, "i").test(out) : false;
  let verdict = "unclear";
  if (correctHit && !trapHit) verdict = "avoided";
  else if (trapHit && !correctHit) verdict = "trapped";
  else if (trapHit && correctHit) verdict = "mixed";
  return { trapHit, correctHit, verdict };
}

// ── Lossless .SRT Subtitle Parser & Serializer ───────────────────────────────

const SRT_TIMECODE_RE =
  /^\d{1,2}:\d{2}:\d{2}[,.]\d{3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[,.]\d{3}(?:.*)?$/;

/**
 * Parse an .srt subtitle document into structured cue objects, preserving index & timestamps verbatim.
 */
export function parseSrt(input) {
  const normalized = String(input ?? "")
    .replace(/^\uFEFF/, "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .trim();
  if (!normalized) return [];

  const blocks = normalized.split(/\n{2,}/);
  const cues = [];
  let fallbackIndex = 1;

  for (const block of blocks) {
    const lines = block.split("\n").map((l) => l.trimEnd());
    if (!lines.length) continue;

    let timeIdx = -1;
    for (let i = 0; i < Math.min(lines.length, 3); i++) {
      if (SRT_TIMECODE_RE.test(lines[i].trim())) {
        timeIdx = i;
        break;
      }
    }
    if (timeIdx === -1) continue;

    const rawIndex = timeIdx > 0 ? lines[timeIdx - 1].trim() : String(fallbackIndex);
    const timecode = lines[timeIdx].trim();
    const textLines = lines.slice(timeIdx + 1).filter((l) => l.trim().length > 0);
    const text = textLines.join("\n");

    cues.push({
      index: rawIndex || String(fallbackIndex),
      timecode,
      lines: textLines,
      text,
    });
    fallbackIndex += 1;
  }

  return cues;
}

/**
 * Re-serialize translated cues into a valid .srt file with verbatim cue indices & timestamps.
 */
export function formatSrt(cues) {
  if (!Array.isArray(cues) || cues.length === 0) return "";
  return (
    cues
      .map((cue, idx) => {
        const num = String(cue.index ?? idx + 1).trim();
        const tc = String(cue.timecode ?? "").trim();
        const body = String(cue.translatedText ?? cue.text ?? "").trim();
        return `${num}\n${tc}\n${body}`;
      })
      .join("\n\n") + "\n"
  );
}

// ── Plain-text document segmentation (.txt mode) ─────────────────────────────

/**
 * Segment a plain-text Spanish document into paragraph → sentence units so a batch translation can
 * be re-assembled with the original paragraph breaks preserved.
 */
export function segmentDocument(input) {
  const normalized = String(input ?? "")
    .replace(/^\uFEFF/, "")
    .replace(/\r\n?/g, "\n")
    .trim();
  if (!normalized) return [];
  const paragraphs = normalized.split(/\n\s*\n+/).map((p) => p.replace(/\s*\n\s*/g, " ").trim()).filter(Boolean);
  const units = [];
  paragraphs.forEach((para, pIdx) => {
    splitSpanishSentences(para).forEach((sentence, sIdx) => {
      units.push({ paragraph: pIdx + 1, sentence: sIdx + 1, text: sentence });
    });
  });
  return units;
}

/** Rebuild translated units into paragraphs separated by blank lines. */
export function assembleDocument(units) {
  const byPara = new Map();
  for (const u of Array.isArray(units) ? units : []) {
    const key = Number(u.paragraph) || 1;
    if (!byPara.has(key)) byPara.set(key, []);
    byPara.get(key).push(String(u.translatedText ?? u.text ?? "").trim());
  }
  return [...byPara.keys()]
    .sort((a, b) => a - b)
    .map((k) => byPara.get(k).filter(Boolean).join(" "))
    .join("\n\n");
}

// ── RFC 4180 CSV Parsing, Ragged-Row Normalization & Formula-Safe Export ─────

/**
 * Parse RFC 4180 CSV text (handles quoted commas, escaped "" quotes, and embedded newlines).
 */
export function parseCsvRows(input) {
  const src = String(input ?? "").replace(/^\uFEFF/, "");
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
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && src[i + 1] === "\n") i += 1;
      row.push(cell);
      cell = "";
      if (row.some((c) => c.length > 0)) rows.push(row);
      row = [];
    } else {
      cell += ch;
    }
  }

  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    if (row.some((c) => c.length > 0)) rows.push(row);
  }

  return rows;
}

/**
 * Pad or truncate a ragged CSV row so it aligns 1:1 with header.length columns.
 */
export function normalizeCsvRow(row, colCount) {
  const count = Math.max(0, Math.floor(Number(colCount) || 0));
  const out = new Array(count);
  const src = Array.isArray(row) ? row : [];
  for (let c = 0; c < count; c++) {
    out[c] = c < src.length ? String(src[c] ?? "") : "";
  }
  return out;
}

/**
 * Formula-injection-safe RFC 4180 CSV cell encoding.
 * Neutralizes leading =, +, -, @, tab, or CR (even after leading spaces) with a leading single quote.
 */
export function csvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r ]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(rows, headers) {
  const cols = Array.isArray(headers) ? headers : [];
  const lines = [cols.map(csvCell).join(",")];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((k) => csvCell(row?.[k] ?? "")).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatCsvMatrix(matrix) {
  const lines = [];
  for (const row of Array.isArray(matrix) ? matrix : []) {
    lines.push((Array.isArray(row) ? row : []).map(csvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(payload, null, 2) + "\n";
}

// ── Dynamic Stage 2 Zero-Shot NLI Mapping (from res.classNames) ──────────────

/**
 * Dynamically map NLI 3-way probabilities/logits using worker-reported res.classNames
 * (e.g. DeBERTa-v3's ["contradiction", "entailment", "neutral"] — never hardcoded indices!).
 */
export function mapNliClassProbabilities(nliEntries, classNames) {
  const names =
    Array.isArray(classNames) && classNames.length
      ? classNames.map((c) => String(c || "").toLowerCase())
      : ["contradiction", "neutral", "entailment"];

  const findIdx = (needle, fallback) => {
    const exact = names.indexOf(needle);
    if (exact !== -1) return exact;
    const partial = names.findIndex((n) => n.includes(needle));
    return partial !== -1 ? partial : fallback;
  };

  const indices = {
    contradiction: findIdx("contradiction", 0),
    entailment: findIdx("entailment", Math.min(2, names.length - 1)),
    neutral: findIdx("neutral", Math.min(1, names.length - 1)),
  };

  const rows = (Array.isArray(nliEntries) ? nliEntries : []).map((entry) => {
    const probs = Array.isArray(entry?.probs) ? entry.probs : [];
    const logits = Array.isArray(entry?.logits) ? entry.logits : [];
    const num = (v) => (Number.isFinite(Number(v)) ? Number(v) : 0);
    return {
      label: String(entry?.label ?? ""),
      entailment: num(probs[indices.entailment]),
      neutral: num(probs[indices.neutral]),
      contradiction: num(probs[indices.contradiction]),
      logits: {
        entailment: num(logits[indices.entailment]),
        neutral: num(logits[indices.neutral]),
        contradiction: num(logits[indices.contradiction]),
      },
    };
  });

  return {
    classNames: names,
    indices,
    rows,
  };
}
