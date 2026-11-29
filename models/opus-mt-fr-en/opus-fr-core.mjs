// Pure, Node-testable domain core for OPUS-MT FR→EN (Helsinki-NLP/opus-mt-fr-en → Xenova/opus-mt-fr-en).
// Zero DOM or browser globals: runs identically in the Web Worker, browser pages, and Node unit tests.

export const UPSTREAM_MODEL_ID = "Helsinki-NLP/opus-mt-fr-en";
export const MODEL_ID = "Xenova/opus-mt-fr-en";
export const MODEL_LICENSE = "Apache-2.0";
export const PIPELINE_TASK = "translation";
export const WASM_DTYPE = "q8";
export const ENCODER_SIZE_BYTES = 50_090_398;
export const DECODER_SIZE_BYTES = 57_381_512;
export const WASM_SIZE_BYTES = ENCODER_SIZE_BYTES + DECODER_SIZE_BYTES; // 107,471,910 B (107.47 MB)
export const WASM_SIZE_MB = 107.47;
export const VOCAB_SIZE = 59_514;
export const MAX_POSITION_EMBEDDINGS = 512;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;

export const STAGE2_MODEL_ID = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 87.25; // onnx/model_quantized.onnx = 87,246,587 B (HF tree API)
export const STAGE2_LICENSE = "MIT";

export const DEFAULT_NUM_BEAMS = 1;
export const MIN_NUM_BEAMS = 1;
export const MAX_NUM_BEAMS = 4;
export const DEFAULT_MAX_NEW_TOKENS = 256;
export const MIN_MAX_NEW_TOKENS = 32;
export const MAX_MAX_NEW_TOKENS = 512;
export const BEAM_LADDER = [1, 2, 4];

// ── Architecture pipeline strip metadata ─────────────────────────────────────

export const ARCHITECTURE_STAGES = [
  {
    step: "1. SentencePiece",
    detail:
      "Shared 59,514-piece FR/EN vocabulary keeps elisions (l' · qu' · d') and accented forms (é, è, ç, œ) as real subwords — no <unk> on French diacritics.",
  },
  {
    step: "2. 6-Layer Encoder",
    detail:
      "encoder_model_quantized.onnx (50.09 MB q8): d_model=512, 8 heads, Swish FFN=2048, static sinusoidal positions (512 max).",
  },
  {
    step: "3. 6-Layer Decoder",
    detail:
      "decoder_model_merged_quantized.onnx (57.38 MB q8): KV-cached cross-attention re-orders French noun–adjective pairs and clitic pronouns (je le lui ai donné → I gave it to him).",
  },
  {
    step: "4. Greedy / Beam Search",
    detail:
      "num_beams=1 for snappy greedy output, or 2–4 (the model card default is 4) to search whole-sentence English phrasing.",
  },
];

// ── Overview Presets (5 curated French registers) ────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "news-tech",
    label: "Actualité tech",
    register: "French technology press · elisions & accents",
    text:
      "Bonjour ! L'intelligence artificielle fonctionne désormais directement dans votre navigateur. Des chercheurs à Paris ont publié un nouveau modèle de traduction qui s'exécute entièrement sur l'appareil, sans envoyer vos données à un serveur distant.",
  },
  {
    id: "business-vous",
    label: "Courriel d'affaires (vous)",
    register: "Formal vous-register business email · conditional mood",
    text:
      "Madame, Monsieur, nous vous remercions de votre réponse rapide concernant notre offre. Pourriez-vous nous confirmer le délai de livraison d'ici vendredi ? M. Dupont et Mme Lefèvre restent à votre disposition pour toute question. Veuillez agréer nos salutations distinguées.",
  },
  {
    id: "abbreviations",
    label: "Abréviations & guillemets",
    register: "M. / Mme. / etc. / 1er + « guillemets » + spaced ! ?",
    text:
      "M. Martin arrive à 9 h. Mme. Bernard, le Dr Leroy, etc. l'attendent au 1er étage. Avez-vous reçu le colis ? Oui ! « C'est parfait », a-t-elle répondu.",
  },
  {
    id: "quebec",
    label: "Français québécois",
    register: "Canadian (Québec) French vocabulary",
    text:
      "Salut! Je vais magasiner au centre-ville en fin de semaine avec ma blonde. Il fait frette ce matin, alors je prends mon char pour aller travailler. C'est correct, on va se texter plus tard.",
  },
  {
    id: "literary",
    label: "Littéraire (Proust, 1913)",
    register: "Literary register · public-domain opening of Du côté de chez Swann",
    text:
      "Longtemps, je me suis couché de bonne heure. Parfois, à peine ma bougie éteinte, mes yeux se fermaient si vite que je n'avais pas le temps de me dire : « Je m'endors. »",
  },
];

// ── Basics Presets (Elision, Accents, Compounds & Clitics) ───────────────────

export const BASICS_PRESETS = [
  {
    id: "elisions",
    label: "Elision chain (l' · qu' · n' · d')",
    note:
      "French drops the vowel of le/que/ne/de/si before another vowel (l'avocat, qu'elle, n'a, d'une, s'agissait, jusqu'à). Watch whether SentencePiece keeps the apostrophe attached to the clitic or the host word.",
    text:
      "L'avocat qu'elle a choisi n'a jamais dit qu'il s'agissait d'une erreur, jusqu'à ce que l'enquête l'ait prouvé.",
  },
  {
    id: "accents",
    label: "Accented vocabulary (é · è · ê · ç)",
    note:
      "Accents are distinct code points: élu, électeurs, déçus and préoccupés each need dedicated SentencePiece pieces — a byte-naive tokenizer would fragment them.",
    text:
      "Le député a été élu à l'unanimité après une élection très disputée ; les électeurs étaient pourtant déçus et préoccupés.",
  },
  {
    id: "compounds",
    label: "Compound nouns (porte-monnaie · N de N)",
    note:
      "French compounds are hyphenated (porte-monnaie, sèche-cheveux) or prepositional (salle de bains, machine à laver) — the decoder must collapse them into single English nouns.",
    text:
      "Mon porte-monnaie est resté dans la salle de bains, à côté du sèche-cheveux et de la machine à laver.",
  },
  {
    id: "clitics",
    label: "Clitic cluster & ne … pas",
    note:
      "Pre-verbal pronoun clusters (le lui, vous le) and split negation (ne … pas encore) force English word-order inversion; beam search often resolves 'it to him' more cleanly.",
    text: "Je ne le lui ai pas encore donné, mais je vous le promets : vous l'aurez demain matin.",
  },
];

// ── Practical Presets (Cinema .SRT · Support CSV · Business TXT) ─────────────

export const PRACTICAL_SRT_PRESET = `1
00:00:01,000 --> 00:00:03,800
Attends ! Tu as oublié ton parapluie
sur la table du café.

2
00:00:04,200 --> 00:00:07,600
Merci, c'est gentil. Il pleut des cordes
depuis ce matin.

3
00:00:08,100 --> 00:00:11,900
On se retrouve devant le cinéma à vingt heures ?
Le film commence à vingt heures et quart.

4
00:00:12,300 --> 00:00:15,700
D'accord. Je réserve les places en ligne
et je t'envoie les billets.

5
00:00:16,200 --> 00:00:19,500
À tout à l'heure, et surtout,
ne sois pas en retard cette fois !
`;

export const PRACTICAL_CSV_PRESET = `ticket_id,category,french_text,priority
FR-2041,Facturation,"Mon abonnement a été prélevé deux fois ce mois-ci. Pourriez-vous me rembourser la somme de 29,90 € au plus vite ?",haute
FR-2042,Technique,"Depuis la dernière mise à jour, l'application plante dès que j'ouvre un fichier dont le nom contient des accents (é, è, ç).",haute
FR-2043,Compte,"Je n'arrive plus à me connecter : le lien de réinitialisation du mot de passe a expiré avant que je puisse l'utiliser.",moyenne
FR-2044,Livraison,"Le suivi indique que le colis a été livré, mais je ne l'ai jamais reçu. Mon voisin ne l'a pas vu non plus.",moyenne
FR-2045,Commentaire,"Bravo à toute l'équipe : la recherche hors ligne est très rapide et nous fait gagner un temps précieux."
`;

export const PRACTICAL_TXT_PRESET = `Objet : Lancement du nouveau portail client

Madame, Monsieur,

Nous avons le plaisir de vous annoncer le lancement de notre nouveau portail client le 3 mars prochain. Grâce à cette plateforme, vous pourrez suivre l’état de vos commandes en temps réel, télécharger l’ensemble de vos factures et contacter notre service après-vente jusqu’à 20 h.

Les données de vos comptes actuels seront transférées automatiquement. Aucune action de votre part n’est nécessaire, mais nous vous recommandons de vérifier vos coordonnées dès votre première connexion.

Nous restons à votre entière disposition pour toute question d’ici là.

Cordialement,
Mme. Claire Rousseau, directrice du service clients`;

// ── Wild Presets (Faux Amis · Register & Regional Pairs) ─────────────────────

export const FAUX_AMIS = [
  {
    id: "actuellement",
    word: "actuellement",
    trapGloss: "actually",
    correctGloss: "currently / at the moment",
    sentence: "Actuellement, je travaille à Lyon pour une petite entreprise.",
    correct: ["currently", "now", "at the moment", "at present", "presently"],
    trap: ["actually"],
  },
  {
    id: "assister",
    word: "assister à",
    trapGloss: "to assist",
    correctGloss: "to attend / to witness",
    sentence: "Hier soir, nous avons assisté à un concert magnifique à l'Olympia.",
    correct: ["attended", "attend", "went to", "saw", "watched", "witnessed"],
    trap: ["assisted", "assist"],
  },
  {
    id: "sensible",
    word: "sensible",
    trapGloss: "sensible",
    correctGloss: "sensitive",
    sentence: "Mon frère est très sensible, il pleure devant tous les films tristes.",
    correct: ["sensitive", "emotional"],
    trap: ["sensible"],
  },
  {
    id: "blesse",
    word: "blessé",
    trapGloss: "blessed",
    correctGloss: "injured / wounded",
    sentence: "Le joueur blessé a quitté le terrain avant la fin du match.",
    correct: ["injured", "wounded", "hurt"],
    trap: ["blessed"],
  },
  {
    id: "librairie",
    word: "librairie",
    trapGloss: "library",
    correctGloss: "bookshop / bookstore",
    sentence: "J'ai acheté ce roman dans une petite librairie du Quartier latin.",
    correct: ["bookstore", "bookshop", "book shop", "book store"],
    trap: ["library"],
  },
  {
    id: "eventuellement",
    word: "éventuellement",
    trapGloss: "eventually",
    correctGloss: "possibly / if need be",
    sentence: "Nous pourrions éventuellement repousser la réunion à jeudi.",
    correct: ["possibly", "perhaps", "maybe", "potentially", "if necessary", "if need be"],
    trap: ["eventually"],
  },
  {
    id: "location",
    word: "location",
    trapGloss: "location",
    correctGloss: "rental / renting",
    sentence: "La location de cet appartement coûte mille euros par mois.",
    correct: ["rent", "rental", "renting", "hire", "lease"],
    trap: ["location"],
  },
  {
    id: "coin",
    word: "coin",
    trapGloss: "coin",
    correctGloss: "corner",
    sentence: "Il y a une boulangerie au coin de la rue, juste à côté de la pharmacie.",
    correct: ["corner"],
    trap: ["coin"],
  },
];

export const REGISTER_PAIRS = [
  {
    id: "tu-vous",
    label: "tu ↔ vous register",
    aLabel: "Informal tu (colleague chat)",
    bLabel: "Formal vous (client email)",
    note:
      "English has a single 'you'. The French tu/vous distinction must resurface as tone instead: contractions and slang vs could you / thank you very much.",
    a: "Tu peux m'envoyer le dossier avant ce soir ? Merci, t'es génial.",
    b: "Pourriez-vous m'envoyer le dossier avant ce soir ? Je vous remercie infiniment.",
  },
  {
    id: "quebec-paris",
    label: "Québec ↔ Paris vocabulary",
    aLabel: "Québécois (magasiner · fin de semaine · frette)",
    bLabel: "Parisian (faire du shopping · week-end · froid)",
    note:
      "Canadian French keeps native words where France borrows English (magasiner vs faire du shopping, fin de semaine vs week-end) and uses regional slang (frette = very cold).",
    a: "Je vais magasiner en fin de semaine, mais il fait frette dehors.",
    b: "Je vais faire du shopping ce week-end, mais il fait très froid dehors.",
  },
  {
    id: "quebec-idiom",
    label: "Québec ↔ France idiom",
    aLabel: "Québec idiom: « Lâche pas la patate »",
    bLabel: "France idiom: « Ne baisse pas les bras »",
    note:
      "Both mean 'don't give up'. A literal decoder may produce 'don't let go of the potato' for the Québec form — compare whether the sense survives.",
    a: "Lâche pas la patate, t'es presque arrivé !",
    b: "Ne baisse pas les bras, tu y es presque !",
  },
  {
    id: "colloquial-formal",
    label: "Colloquial / verlan ↔ standard",
    aLabel: "Colloquial (relou · flemme · bosser · dropped ne)",
    bLabel: "Standard written French",
    note:
      "Spoken French drops the ne of negation (j'ai pas) and uses verlan/slang (relou = lourd, bosser = travailler). Subword pieces for slang are rarer, so expect more fragmentation.",
    a: "Franchement, ce truc est relou, j'ai la flemme de bosser aujourd'hui.",
    b: "Franchement, cette tâche est pénible, je n'ai pas envie de travailler aujourd'hui.",
  },
  {
    id: "idiom-literal",
    label: "Idiom ↔ literal paraphrase",
    aLabel: "Idiom: « Il pleut des cordes »",
    bLabel: "Literal paraphrase",
    note:
      "« Il pleut des cordes » (lit. 'it is raining ropes') ≈ 'it is pouring'. Compare whether MarianMT maps the idiom or keeps 'ropes'.",
    a: "Il pleut des cordes, on reste à la maison.",
    b: "Il pleut énormément, nous restons à la maison.",
  },
];

// ── Multi-Model Presets (French Ticket → EN Translation → Zero-Shot NLI) ─────

export const DEFAULT_ROUTING_LABELS =
  "billing dispute and refund, technical bug or outage, account access and password, data privacy request, shipping and delivery issue";

export const DEFAULT_TONE_LABELS =
  "angry or frustrated customer, satisfied or grateful customer, neutral information request";

export const MULTI_MODEL_PRESETS = [
  {
    id: "billing-fr",
    label: "Facturation (France)",
    variety: "European French · vous",
    expectedTopic: "billing dispute and refund",
    text:
      "Bonjour, je constate avec agacement que vous m'avez facturé deux fois l'abonnement annuel de 149 euros, alors que j'ai résilié mon contrat le 2 octobre. Je vous demande de me rembourser la somme indûment prélevée sous cinq jours ouvrés.",
  },
  {
    id: "outage-fr",
    label: "Panne technique (France)",
    variety: "European French · urgent",
    expectedTopic: "technical bug or outage",
    text:
      "Urgent : depuis 8 h 30, toute notre équipe reçoit l'erreur 503 en appelant l'API. La synchronisation de la base de données s'interrompt au bout de dix secondes et bloque complètement notre gestion des stocks.",
  },
  {
    id: "account-qc",
    label: "Accès au compte (Québec)",
    variety: "Canadian French · tu",
    expectedTopic: "account access and password",
    text:
      "Allô, je suis pu capable de me connecter à mon compte depuis à matin. Le courriel pour changer mon mot de passe arrive jamais, pis j'ai essayé trois fois. Peux-tu m'aider?",
  },
  {
    id: "shipping-be",
    label: "Livraison (Belgique)",
    variety: "Belgian French · septante / nonante",
    expectedTopic: "shipping and delivery issue",
    text:
      "Bonjour, j'ai commandé un vélo il y a septante-deux heures avec livraison express, mais le suivi indique toujours « en préparation ». Le transporteur ne répond pas et j'ai déjà payé nonante euros de frais de port.",
  },
  {
    id: "praise-fr",
    label: "Remerciements (France)",
    variety: "European French · positive",
    expectedTopic: "",
    text:
      "Un grand merci à votre équipe ! Le nouvel outil de traduction hors ligne fonctionne parfaitement sur nos ordinateurs portables et nous fait gagner un temps fou chaque semaine.",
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

export function normalizeBeamLadder(widths) {
  const list = Array.isArray(widths) ? widths : BEAM_LADDER;
  const out = [];
  for (const w of list) {
    const n = clampNumBeams(w);
    if (!out.includes(n)) out.push(n);
  }
  if (!out.includes(1)) out.unshift(1);
  return out.sort((a, b) => a - b);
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

// French abbreviations whose trailing period must NOT end a sentence (compared lower-case, without the final dot).
const FRENCH_ABBREVIATIONS = new Set([
  "m",
  "mm",
  "mme",
  "mmes",
  "mlle",
  "mlles",
  "dr",
  "pr",
  "me",
  "mgr",
  "st",
  "ste",
  "etc",
  "cf",
  "p",
  "pp",
  "vol",
  "chap",
  "art",
  "av",
  "bd",
  "fig",
  "env",
  "max",
  "min",
  "tél",
  "tel",
  "réf",
  "ref",
  "n°",
  "no",
  "c.-à-d",
  "p.ex",
  "ex",
  "j.-c",
]);

const CLOSERS_RE = /["'»”’)\]]/;
const SPACE_RE = /[\s\u00A0\u202F]/;

/**
 * Split French text into sentences while respecting French abbreviations (M., Mme., Dr., etc., p. ex.,
 * c.-à-d.), typographic spaces before ! ? (Bonjour !), « guillemets », ellipses, clock times (9 h.)
 * and line breaks.
 */
export function splitFrenchSentences(text) {
  const raw = String(text ?? "").trim();
  if (!raw) return [];

  const sentences = [];
  const paragraphs = raw.split(/\r?\n+/).map((p) => p.trim()).filter(Boolean);

  for (const para of paragraphs) {
    let start = 0;
    for (let i = 0; i < para.length; i++) {
      const ch = para[i];
      if (ch !== "." && ch !== "!" && ch !== "?" && ch !== "…") continue;

      // Absorb runs of terminal punctuation (?!, ..., !!).
      let end = i + 1;
      while (end < para.length && /[.!?…]/.test(para[end])) end += 1;

      // Absorb closing quotes/brackets, including French-style « … » with an inner (narrow) space.
      let probe = end;
      while (probe < para.length && SPACE_RE.test(para[probe]) && probe - end < 2) probe += 1;
      if (probe < para.length && para[probe] === "»") {
        end = probe + 1;
      }
      while (end < para.length && CLOSERS_RE.test(para[end])) end += 1;

      // Must be followed by whitespace or end-of-string to split.
      if (end < para.length && !SPACE_RE.test(para[end])) continue;

      if (ch === "." && end === i + 1) {
        const before = para.slice(start, i);
        const lastWord = (before.match(/([\p{L}\p{N}°.\-]+)$/u) || [])[1] || "";
        const lowerWord = lastWord.toLowerCase();
        const after = para.slice(end).replace(/^[\s\u00A0\u202F]+/, "");

        // Known abbreviations (M., Mme., c.-à-d., p. ex.) and upper-case initials (J. Dupont) never split.
        // "etc." is the exception: it may close a sentence when an upper-case word follows.
        const isEtcBoundary = lowerWord === "etc" && /^[\p{Lu}«]/u.test(after);
        if ((FRENCH_ABBREVIATIONS.has(lowerWord) || /^\p{Lu}$/u.test(lastWord)) && !isEtcBoundary) {
          continue;
        }
        // Ordinals/numbers followed by a lower-case continuation (e.g. "à 9 h. le train" stays joined).
        if (/^\d+$/.test(lastWord) && /^\p{Ll}/u.test(after)) {
          continue;
        }
      }

      const chunk = para.slice(start, end).trim();
      if (chunk) sentences.push(chunk);
      start = end;
      while (start < para.length && SPACE_RE.test(para[start])) start += 1;
      i = start - 1;
    }

    const tail = para.slice(start).trim();
    if (tail) sentences.push(tail);
  }

  return sentences;
}

/**
 * Map typographic apostrophes (’ ‘ ʼ) to the ASCII apostrophe. The Xenova/opus-mt-fr-en tokenizer.json
 * has no ’ piece and its Unigram unk_id is 2 (the "," piece), so l’avocat would otherwise reach the
 * encoder as "l , avocat".
 */
export function normalizeTypographicApostrophes(text) {
  return String(text ?? "").replace(/[\u2019\u2018\u02BC]/g, "'");
}

/**
 * Split a plain-text document into paragraphs (blank-line separated), preserving each paragraph's
 * internal single line breaks so letters/headers keep their shape after translation.
 */
export function splitParagraphs(text) {
  const normalized = String(text ?? "")
    .replace(/^\uFEFF/, "")
    .replace(/\r\n?/g, "\n")
    .trim();
  if (!normalized) return [];
  return normalized
    .split(/\n[ \t]*\n+/)
    .map((p) => p.trim())
    .filter(Boolean);
}

/**
 * Classify SentencePiece subword tokens for visualization.
 * SentencePiece marks word starts with U+2581 ('▁').
 */
export function formatSubwordPieces(tokens, sourceText = "") {
  const list = Array.isArray(tokens) ? tokens : [];
  const pieces = list.map((raw, idx) => {
    const token = String(raw ?? "");
    const isSpecial = token === "</s>" ||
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
  // Count only lexical words: French typography puts spaces before ! ? : ; » which are not words.
  const wordCount = String(sourceText || "")
    .trim()
    .split(/[\s\u00A0\u202F]+/)
    .filter((w) => /[\p{L}\p{N}]/u.test(w)).length;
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
 * Regroup SentencePiece pieces into surface words (a ▁-start piece plus its continuation pieces)
 * so each French word can be shown with its own subword fertility (pieces per word).
 */
export function groupPiecesIntoWords(formatted) {
  const pieces = (formatted?.pieces || []).filter((p) => p.kind !== "special");
  const groups = [];
  for (const p of pieces) {
    if (p.kind === "start" || groups.length === 0) {
      groups.push({ text: p.display === "▁" ? "" : p.display, pieces: [p.display], count: 1 });
    } else {
      const g = groups[groups.length - 1];
      g.text += p.display;
      g.pieces.push(p.display);
      g.count += 1;
    }
  }
  return groups.filter((g) => g.text.length > 0 || g.count > 1);
}

const ELISION_RE =
  /(?<!\p{L})(jusqu|lorsqu|puisqu|quoiqu|presqu|qu|[ldjmnstc])['’](\p{L}[\p{L}\-]*)/giu;
const ACCENT_RE = /[àâäçéèêëîïôöùûüÿœæ]/iu;

/**
 * Detect French-specific orthography that stresses a subword tokenizer: elided clitics (l', d', qu',
 * jusqu'), accented words, and hyphenated compounds/inversions (porte-monnaie, a-t-elle).
 */
export function analyzeFrenchText(text) {
  const src = String(text ?? "");
  const elisions = [];
  for (const m of src.matchAll(ELISION_RE)) {
    elisions.push({ form: m[0], clitic: `${m[1]}'`, host: m[2], curly: m[0].includes("’") });
  }
  const words = src.match(/[\p{L}][\p{L}'’\-]*/gu) || [];
  const accented = [];
  const hyphenated = [];
  for (const w of words) {
    const clean = w.replace(/^[ldjmnstc]['’]|^(?:jusqu|lorsqu|puisqu|quoiqu|presqu|qu)['’]/iu, "");
    if (ACCENT_RE.test(clean) && !accented.includes(clean)) accented.push(clean);
    if (/\p{L}-\p{L}/u.test(clean) && !hyphenated.includes(clean)) hyphenated.push(clean);
  }
  return {
    elisions,
    accented,
    hyphenated,
    curlyApostrophes: (src.match(/’/g) || []).length,
    straightApostrophes: (src.match(/'/g) || []).length,
  };
}

/** Unique, order-preserving list of inspection targets for the elision/accent/compound tokenizer panel. */
export function collectInspectionWords(text, limit = 14) {
  const a = analyzeFrenchText(text);
  const items = [];
  const push = (word, kind) => {
    if (!word || items.some((i) => i.word === word)) return;
    items.push({ word, kind });
  };
  for (const e of a.elisions) push(e.form, "elision");
  for (const w of a.hyphenated) push(w, "compound");
  for (const w of a.accented) push(w, "accent");
  return items.slice(0, Math.max(0, limit));
}

function escapeRegExp(s) {
  return String(s).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function containsTerm(haystack, term) {
  const re = new RegExp(`(?<![\\p{L}])${escapeRegExp(term)}(?![\\p{L}])`, "iu");
  return re.test(haystack);
}

/**
 * Grade a live English translation of a faux-ami sentence: did MarianMT pick the correct sense
 * ("avoided"), the false-friend cognate ("trapped"), both ("mixed"), or neither ("unclear")?
 */
export function gradeFalseFriend(translation, item) {
  const out = String(translation ?? "");
  const correctHits = (item?.correct || []).filter((t) => containsTerm(out, t));
  const trapHits = (item?.trap || []).filter((t) => containsTerm(out, t));
  let verdict = "unclear";
  if (correctHits.length && !trapHits.length) verdict = "avoided";
  else if (!correctHits.length && trapHits.length) verdict = "trapped";
  else if (correctHits.length && trapHits.length) verdict = "mixed";
  return { verdict, correctHits, trapHits };
}

/**
 * Deterministic word-level LCS diff between two English outputs (Greedy vs Beam, or register A vs B)
 * so pages can visually highlight lexical and reordering differences.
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
  const names = Array.isArray(classNames) && classNames.length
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
