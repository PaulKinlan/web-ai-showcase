// Pure, Node-testable domain core for Opus-MT DE→EN (Helsinki-NLP/opus-mt-de-en → Xenova/opus-mt-de-en).
// Zero DOM or browser globals: runs identically in the Web Worker, browser pages, and Node unit tests.

export const UPSTREAM_MODEL_ID = "Helsinki-NLP/opus-mt-de-en";
export const MODEL_ID = "Xenova/opus-mt-de-en";
export const MODEL_LICENSE = "Apache-2.0";
export const PIPELINE_TASK = "translation";
export const WASM_DTYPE = "q8";
export const ENCODER_SIZE_BYTES = 49_366_942;
export const DECODER_SIZE_BYTES = 56_652_404;
export const WASM_SIZE_BYTES = ENCODER_SIZE_BYTES + DECODER_SIZE_BYTES; // 106,019,346 B (106.02 MB)
export const WASM_SIZE_MB = 106.0;
export const VOCAB_SIZE = 58_101;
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
    detail: "Shared 58,101-piece DE/EN vocabulary splits long German compounds (▁Donau + dampf + schiff…) without OOV loss.",
  },
  {
    step: "2. 6-Layer Encoder",
    detail: "encoder_model_quantized.onnx (49.37 MB q8): d_model=512, 8 heads, Swish FFN=2048, static sinusoidal positions (512 max).",
  },
  {
    step: "3. 6-Layer Decoder",
    detail: "decoder_model_merged_quantized.onnx (56.65 MB q8): KV-cached autoregressive cross-attention reordering DE verb-final clauses.",
  },
  {
    step: "4. Greedy / Beam Search",
    detail: "num_beams=1 for snappy real-time output or num_beams=2..4 to search global English word order across long clauses.",
  },
];

// ── Overview Presets (5 curated German registers) ────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "news-tech",
    label: "News / Tech",
    register: "German technology press · verb-final clauses & umlauts",
    text: "Guten Morgen! Das Wetter in Berlin ist heute sonnig und warm. Forscher an der Technischen Universität München haben ein neues Sprachmodell veröffentlicht, das vollständig im Browser ausgeführt werden kann, weil alle Gewichte lokal zwischengespeichert werden.",
  },
  {
    id: "compound-nouns",
    label: "Compound Nouns",
    register: "Long German nominal compounds & legal terms",
    text: "Die Donaudampfschifffahrtsgesellschaft prüft derzeit die neue Datenschutzgrundverordnung für ihre Onlinebuchungsplattform. Gleichzeitig gilt auf der Autobahn wegen der Baustellenabsicherung eine strenge Geschwindigkeitsbegrenzung.",
  },
  {
    id: "business-email",
    label: "Formal Business Email",
    register: "Polite Sie-register · Konjunktiv II & ß/ä/ö/ü",
    text: "Sehr geehrte Damen und Herren, vielen Dank für Ihre rasche Rückmeldung zu unserem Angebot. Könnten Sie uns bitte bis Freitag eine verbindliche Bestätigung der Lieferfrist zukommen lassen, damit wir die Produktionsplanung rechtzeitig abschließen können? Mit freundlichen Grüßen, Dr. Anna Schäfer.",
  },
  {
    id: "swiss-austrian",
    label: "Swiss / Austrian German",
    register: "DACH regional vocabulary (Helvetisms & Austriacisms)",
    text: "Grüezi aus Zürich! Im Jänner fahre ich trotz Kälte jeden Morgen mit dem Velo über das Trottoir bis zum Bahnhof. Nach der Matura möchten viele Studierende in Wien ein Semester im Ausland verbringen und am Nachmittag einen Kaffee mit Schlagobers genießen.",
  },
  {
    id: "tech-manual",
    label: "Technical Manual",
    register: "Industrial safety notice · compound machinery terms",
    text: "Achtung: Vor dem Öffnen des Wartungsgehäuses unbedingt die Hauptstromversorgung trennen und die Notabschaltungsvorrichtung verriegeln. Überprüfen Sie anschließend das Druckausgleichsventil auf sichtbare Verschleißerscheinungen.",
  },
];

// ── Basics Presets (Greedy vs Beam Search & Verb-Final Reordering) ───────────

export const BASICS_PRESETS = [
  {
    id: "verb-final",
    label: "Verb-Final Subordinate Clause",
    note: "German pushes finite verbs ('hat', 'konnte') to the very end of 'weil/obwohl' clauses — MarianMT's cross-attention must pull them forward into English SVO order.",
    text: "Obwohl die Ingenieurin den Fehler im Kühlsystem bereits gestern Abend entdeckt hat, konnte die Anlage erst nach dem vollständigen Austausch des Drucksensors wieder sicher in Betrieb genommen werden.",
  },
  {
    id: "separable-verb",
    label: "Separable Prefix Verb (Klammer)",
    note: "German splits separable verbs ('ab-schließen', 'ein-reichen') across the entire sentence bracket (Satzklammer); beam search helps align the distant prefix.",
    text: "Der Projektleiter reichte den überarbeiteten Sicherheitsbericht für das gesamte Rechenzentrum trotz der knappen Frist pünktlich am Montagmorgen beim Vorstand ein.",
  },
  {
    id: "legal-compound",
    label: "Compound Noun Chain",
    note: "Shows SentencePiece splitting rare 30+ character German compounds into recognizable morpheme subwords and reassembling them into English prepositional phrases.",
    text: "Die Rechtsschutzversicherungsgesellschaften beraten Verbraucher bei Streitigkeiten rund um die Kraftfahrzeughaftpflichtversicherung und die Straßenverkehrsordnung.",
  },
  {
    id: "nested-relative",
    label: "Nested Relative Clause",
    note: "Multiple embedded clauses test whether num_beams=3 resolves coreference and clause boundaries more cleanly than num_beams=1.",
    text: "Das Werkzeug, das das Team, welches seit drei Jahren an der Browser-Engine arbeitet, letzte Woche vorgestellt hat, verkürzt die Ladezeit erheblich.",
  },
];

// ── Practical Presets (.SRT Subtitles & Support-Ticket / Product CSV) ────────

export const PRACTICAL_SRT_PRESET = `1
00:00:01,200 --> 00:00:04,500
Willkommen zu unserer kurzen Einführung
in lokale KI-Modelle im Webbrowser.

2
00:00:04,800 --> 00:00:08,900
Alle Übersetzungen laufen direkt auf Ihrem Gerät,
ohne dass Texte an einen externen Server gesendet werden.

3
00:00:09,300 --> 00:00:13,400
Das schützt vertrauliche Kundendaten und erfüllt
strenge europäische Datenschutzanforderungen.

4
00:00:13,800 --> 00:00:17,600
Selbst ohne Internetverbindung bleiben die zwischengespeicherten
Gewichte sofort einsatzbereit.

5
00:00:18,000 --> 00:00:21,500
Vielen Dank fürs Zuschauen und viel Erfolg
bei Ihren eigenen Projekten!
`;

export const PRACTICAL_CSV_PRESET = `ticket_id,category,german_text,priority
DE-1041,Rechnung,"Meine Kreditkarte wurde nach der Kündigung unseres Abonnements doppelt belastet. Bitte erstatten Sie den Betrag umgehend zurück.",hoch
DE-1042,Technik,"Seit dem letzten Update stürzt die Exportfunktion ab, sobald Umlaute wie ä, ö, ü oder ß im Dateinamen vorkommen.",hoch
DE-1043,Datenschutz,"Gemäß Artikel 17 der Datenschutzgrundverordnung beantrage ich die vollständige Löschung meines Benutzerkontos und aller gespeicherten Protokolle.",mittel
DE-1044,Versand,"Die Sendungsverfolgung zeigt seit vier Tagen keine Aktualisierung mehr an, obwohl das Paket laut Bestätigung bereits gestern ankommen sollte.",mittel
DE-1045,Feedback,"Die neue Offline-Suche funktioniert blitzschnell und hat unserem Support-Team in München diese Woche mehrere Stunden Arbeit gespart.",niedrig
`;

// ── Wild Presets (Extreme Compounds, Idioms Isolated vs Context, Long Text) ──

export const WILD_COMPOUNDS = [
  {
    id: "rechtsschutz",
    kind: "compound",
    label: "Rechtsschutzversicherungsgesellschaften",
    gloss: "Legal protection insurance companies (39 letters)",
    isolated: "Rechtsschutzversicherungsgesellschaften",
    inContext: "Viele Rechtsschutzversicherungsgesellschaften bieten inzwischen auch eine schnelle telefonische Erstberatung an.",
  },
  {
    id: "donaudampf",
    kind: "compound",
    label: "Donaudampfschifffahrtsgesellschaft",
    gloss: "Danube steamship company (34 letters, triple 'f')",
    isolated: "Donaudampfschifffahrtsgesellschaft",
    inContext: "Die historische Donaudampfschifffahrtsgesellschaft prägte den Güterverkehr entlang der Donau im 19. Jahrhundert.",
  },
  {
    id: "waldeinsamkeit",
    kind: "compound",
    label: "Waldeinsamkeit",
    gloss: "Solitude/serenity felt when alone in the woods",
    isolated: "Waldeinsamkeit",
    inContext: "Auf seiner langen Wanderung durch den Schwarzwald genoss er die stille Waldeinsamkeit fernab der Großstadt.",
  },
  {
    id: "schadenfreude",
    kind: "compound",
    label: "Schadenfreude",
    gloss: "Pleasure derived from another's misfortune (English loanword)",
    isolated: "Schadenfreude",
    inContext: "Trotz der harten Rivalität empfand niemand im Team echte Schadenfreude über das unerwartete Ausscheiden des Gegners.",
  },
  {
    id: "bahnhof",
    kind: "idiom",
    label: "Ich verstehe nur Bahnhof.",
    gloss: "Idiom: 'It's all Greek to me' (lit. 'I only understand train station')",
    isolated: "Ich verstehe nur Bahnhof.",
    inContext: "Als der Steuerberater die neuen Abschreibungsregeln erklärte, sagte Lukas lachend: Tut mir leid, ich verstehe nur Bahnhof.",
  },
  {
    id: "hund-begraben",
    kind: "idiom",
    label: "Da liegt der Hund begraben.",
    gloss: "Idiom: 'That's the crux of the matter' (lit. 'There lies the dog buried')",
    isolated: "Da liegt der Hund begraben.",
    inContext: "Der Speicherverbrauch steigt nur bei großen Bildern sprunghaft an — genau da liegt der Hund begraben.",
  },
  {
    id: "kirche-dorf",
    kind: "idiom",
    label: "Man sollte die Kirche im Dorf lassen.",
    gloss: "Idiom: 'Don't get carried away / keep things in proportion'",
    isolated: "Man sollte die Kirche im Dorf lassen.",
    inContext: "Eine Verzögerung von zwei Minuten ist ärgerlich, aber man sollte die Kirche im Dorf lassen und das gesamte Release nicht stoppen.",
  },
];

export const WILD_LONG_PARAGRAPH =
  "Die Entwicklung moderner Webanwendungen hat sich in den letzten Jahren grundlegend gewandelt, weil leistungsfähige Laufzeitumgebungen wie WebAssembly heute komplexe neuronale Netze direkt auf dem Endgerät der Nutzer ausführen können. Früher musste jeder Satz, der übersetzt oder klassifiziert werden sollte, zunächst über das Internet an ein entferntes Rechenzentrum geschickt werden, was sowohl die Latenz erhöhte als auch sensible Fragen zum Datenschutz aufwarf. Heute hingegen lädt der Browser die quantisierten Gewichte eines kompakten MarianMT-Modells einmalig in den lokalen Cache, sodass nachfolgende Übersetzungen selbst im Flugzeugmodus innerhalb weniger hundert Millisekunden gelingen. Gleichzeitig stößt ein einzelner Aufruf bei sehr langen Absätzen an das Positionslimit von 512 Tokens oder verliert am Ende des Textes einzelne Nebensätze, weshalb das satzweise Aufteilen vor der Übersetzung in der Praxis oft deutlich zuverlässigere Ergebnisse liefert.";

// ── Multi-Model Presets (German Ticket/News → EN Translation → Zero-Shot NLI) ─

export const DEFAULT_ROUTING_LABELS =
  "billing dispute and refund, technical bug or outage, data privacy and GDPR request, positive customer feedback, shipping and delivery issue";

export const MULTI_MODEL_PRESETS = [
  {
    id: "billing-refund",
    label: "Billing Dispute (DE)",
    expectedTopic: "billing dispute and refund",
    text: "Sehr geehrtes Support-Team, auf meiner Kreditkartenabrechnung für November wurde der Jahresbeitrag von 149 Euro zweimal abgebucht, obwohl ich mein Abonnement bereits am 2. Oktober fristgerecht gekündigt habe. Bitte erstatten Sie den zu viel bezahlten Betrag innerhalb von fünf Werktagen zurück.",
  },
  {
    id: "tech-outage",
    label: "Technical Outage (DE)",
    expectedTopic: "technical bug or outage",
    text: "Dringende Störungsmeldung: Seit 08:30 Uhr erhalten alle unsere Mitarbeiter beim Aufruf der API den Fehlercode 503. Der automatische Datenbank-Sync bricht nach zehn Sekunden ab und blockiert unsere gesamte Lagerverwaltung.",
  },
  {
    id: "gdpr-privacy",
    label: "GDPR Privacy Request (DE)",
    expectedTopic: "data privacy and GDPR request",
    text: "Hiermit mache ich von meinem Auskunfts- und Löschrecht nach Artikel 15 und 17 der Datenschutzgrundverordnung Gebrauch. Bitte senden Sie mir eine Kopie aller über mich gespeicherten personenbezogenen Daten und löschen Sie mein Profil dauerhaft.",
  },
  {
    id: "positive-praise",
    label: "Positive Feedback (DE)",
    expectedTopic: "positive customer feedback",
    text: "Ein großes Lob an Ihr gesamtes Entwicklerteam! Das neue Offline-Übersetzungswerkzeug läuft auf unseren Firmenlaptops absolut stabil, spart uns jede Woche enorm viel Zeit und begeistert alle Kollegen in der Redaktion.",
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

// Common German abbreviations that contain a trailing period and should NOT split a sentence.
const GERMAN_ABBREVIATIONS = new Set([
  "dr",
  "prof",
  "mr",
  "mrs",
  "ms",
  "hr",
  "fr",
  "nr",
  "str",
  "ca",
  "bzw",
  "usw",
  "etc",
  "vgl",
  "abs",
  "art",
  "mio",
  "mrd",
  "std",
  "min",
  "sek",
  "z.b",
  "d.h",
  "u.a",
  "o.ä",
  "s.o",
  "u.s.w",
]);

/**
 * Split German text into sentences while respecting German abbreviations (z.B., Dr., Nr., usw.),
 * German ordinal dates (19. Jahrhundert, 2. Oktober), and line breaks.
 */
export function splitGermanSentences(text) {
  const raw = String(text ?? "").trim();
  if (!raw) return [];

  const sentences = [];
  const paragraphs = raw.split(/\r?\n+/).map((p) => p.trim()).filter(Boolean);

  for (const para of paragraphs) {
    let start = 0;
    for (let i = 0; i < para.length; i++) {
      const ch = para[i];
      if (ch !== "." && ch !== "!" && ch !== "?") continue;

      // Include any immediate closing quotes/brackets after punctuation
      let end = i + 1;
      while (end < para.length && /["'»“”)\]]/.test(para[end])) {
        end += 1;
      }

      // Must be followed by whitespace or end-of-string to split
      if (end < para.length && !/\s/.test(para[end])) continue;

      if (ch === ".") {
        // Grab the token immediately preceding the period
        const before = para.slice(start, i);
        const tokenMatch = before.match(/([A-Za-zÄÖÜäöüß0-9.]+)$/);
        const prevToken = tokenMatch ? tokenMatch[1] : "";
        const lower = prevToken.toLowerCase();

        // Don't split on known abbreviations or single-letter initials (e.g. "A.")
        if (GERMAN_ABBREVIATIONS.has(lower) || /^[A-Za-zÄÖÜäöüß]$/.test(prevToken)) {
          continue;
        }
        // Don't split on German ordinals followed by a capitalized month/noun (e.g. "2. Oktober", "19. Jahrhundert")
        if (/^\d{1,2}$/.test(prevToken)) {
          const after = para.slice(end).trimStart();
          if (/^[A-ZÄÖÜ]/.test(after)) {
            continue;
          }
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
 * Deterministic word-level LCS diff between Greedy (num_beams=1) and Beam Search (num_beams=k)
 * translations so Basics can visually highlight lexical and reordering differences.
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
