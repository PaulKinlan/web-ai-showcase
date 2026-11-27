// Pure bioinformatics, sequence-parsing, statistical, and DMS export helpers for ESM-2 protein demos.
// Zero browser/DOM/Worker dependencies so Node unit tests and browser ES modules share identical math.

export const AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY";
export const AMINO_LIST = Object.freeze(AMINO_ACIDS.split(""));
export const MAX_AA_ENTROPY = Math.log2(AMINO_LIST.length); // log2(20) ≈ 4.321928 bits

export const AA_GROUPS = Object.freeze([
  { id: "hydrophobic", label: "Hydrophobic", short: "Hydro", members: ["A", "V", "I", "L", "M"] },
  { id: "aromatic", label: "Aromatic", short: "Arom", members: ["F", "W", "Y"] },
  { id: "polar", label: "Polar uncharged", short: "Polar", members: ["S", "T", "N", "Q", "C"] },
  { id: "positive", label: "Positive (basic)", short: "Basic", members: ["K", "R", "H"] },
  { id: "negative", label: "Negative (acidic)", short: "Acidic", members: ["D", "E"] },
  { id: "special", label: "Special (Gly / Pro)", short: "Spec", members: ["G", "P"] },
]);

// Canonical 20 amino acids ordered by biochemical group (useful for DMS heatmaps).
export const AMINO_BY_GROUP = Object.freeze(AA_GROUPS.flatMap((g) => g.members));

// Canonical 20 amino acid metadata:
// - hydropathy: Kyte-Doolittle (1982) hydropathy index
// - mw: average free amino acid molecular weight in Daltons (water loss applied at chain level)
// - charge: nominal side-chain net charge at physiological pH 7.4 (His pKa ~6.0 → +0.1)
export const AA_META = Object.freeze({
  A: Object.freeze({ code: "A", code3: "Ala", name: "Alanine", group: "hydrophobic", hydropathy: 1.8, mw: 89.09, charge: 0 }),
  C: Object.freeze({ code: "C", code3: "Cys", name: "Cysteine", group: "polar", hydropathy: 2.5, mw: 121.16, charge: 0 }),
  D: Object.freeze({ code: "D", code3: "Asp", name: "Aspartate", group: "negative", hydropathy: -3.5, mw: 133.10, charge: -1 }),
  E: Object.freeze({ code: "E", code3: "Glu", name: "Glutamate", group: "negative", hydropathy: -3.5, mw: 147.13, charge: -1 }),
  F: Object.freeze({ code: "F", code3: "Phe", name: "Phenylalanine", group: "aromatic", hydropathy: 2.8, mw: 165.19, charge: 0 }),
  G: Object.freeze({ code: "G", code3: "Gly", name: "Glycine", group: "special", hydropathy: -0.4, mw: 75.07, charge: 0 }),
  H: Object.freeze({ code: "H", code3: "His", name: "Histidine", group: "positive", hydropathy: -3.2, mw: 155.16, charge: 0.1 }),
  I: Object.freeze({ code: "I", code3: "Ile", name: "Isoleucine", group: "hydrophobic", hydropathy: 4.5, mw: 131.17, charge: 0 }),
  K: Object.freeze({ code: "K", code3: "Lys", name: "Lysine", group: "positive", hydropathy: -3.9, mw: 146.19, charge: 1 }),
  L: Object.freeze({ code: "L", code3: "Leu", name: "Leucine", group: "hydrophobic", hydropathy: 3.8, mw: 131.17, charge: 0 }),
  M: Object.freeze({ code: "M", code3: "Met", name: "Methionine", group: "hydrophobic", hydropathy: 1.9, mw: 149.21, charge: 0 }),
  N: Object.freeze({ code: "N", code3: "Asn", name: "Asparagine", group: "polar", hydropathy: -3.5, mw: 132.12, charge: 0 }),
  P: Object.freeze({ code: "P", code3: "Pro", name: "Proline", group: "special", hydropathy: -1.6, mw: 115.13, charge: 0 }),
  Q: Object.freeze({ code: "Q", code3: "Gln", name: "Glutamine", group: "polar", hydropathy: -3.5, mw: 146.15, charge: 0 }),
  R: Object.freeze({ code: "R", code3: "Arg", name: "Arginine", group: "positive", hydropathy: -4.5, mw: 174.20, charge: 1 }),
  S: Object.freeze({ code: "S", code3: "Ser", name: "Serine", group: "polar", hydropathy: -0.8, mw: 105.09, charge: 0 }),
  T: Object.freeze({ code: "T", code3: "Thr", name: "Threonine", group: "polar", hydropathy: -0.7, mw: 119.12, charge: 0 }),
  V: Object.freeze({ code: "V", code3: "Val", name: "Valine", group: "hydrophobic", hydropathy: 4.2, mw: 117.15, charge: 0 }),
  W: Object.freeze({ code: "W", code3: "Trp", name: "Tryptophan", group: "aromatic", hydropathy: -0.9, mw: 204.23, charge: 0 }),
  Y: Object.freeze({ code: "Y", code3: "Tyr", name: "Tyrosine", group: "aromatic", hydropathy: -1.3, mw: 181.19, charge: 0 }),
});

const WATER_MW_DA = 18.01528;

// Well-known real protein presets (UniProt reference sequences — factual sequence data).
export const PROTEIN_PRESETS = Object.freeze([
  Object.freeze({
    id: "hbb",
    name: "Hemoglobin β (HBB N-term)",
    shortName: "Hemoglobin β (E6V)",
    uniprot: "P68871",
    summary: "Mature human β-globin N-terminus (positions 1–50). Position 6 (E→V) is the classic sickle-cell variant.",
    seq: "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLST",
    defaultPos: 5, // 1-based pos 6 = E
    featuredMutation: Object.freeze({ pos: 5, wt: "E", mut: "V", label: "E6V (Sickle-cell HbS)" }),
    defaultWindow: Object.freeze({ start: 0, length: 16 }),
  }),
  Object.freeze({
    id: "insulin-b",
    name: "Insulin B-chain (human)",
    shortName: "Insulin B-chain",
    uniprot: "P01308",
    summary: "Mature 30-residue human insulin B-chain. Conserved cysteines C7 and C19 anchor inter-chain disulfide bonds.",
    seq: "FVNQHLCGSHLVEALYLVCGERGFFYTPKT",
    defaultPos: 6, // 1-based pos 7 = C
    featuredMutation: Object.freeze({ pos: 6, wt: "C", mut: "S", label: "C7S (Disulfide bond loss)" }),
    defaultWindow: Object.freeze({ start: 2, length: 18 }),
  }),
  Object.freeze({
    id: "gfp-loop",
    name: "GFP chromophore loop (SYG)",
    shortName: "GFP chromophore (SYG)",
    uniprot: "P42212",
    summary: "Aequorea victoria GFP residues 51–90 surrounding the SYG chromophore triad (S15-Y16-G17 here; 65–67 in full GFP).",
    seq: "GKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPE",
    defaultPos: 16, // G of SYG triad
    featuredMutation: Object.freeze({ pos: 15, wt: "Y", mut: "A", label: "Y16A (Chromophore Tyr66 ablation)" }),
    defaultWindow: Object.freeze({ start: 8, length: 16 }),
  }),
  Object.freeze({
    id: "ubiquitin",
    name: "Ubiquitin N-term (human UBB)",
    shortName: "Ubiquitin N-term",
    uniprot: "P0CG48",
    summary: "Ultra-conserved eukaryotic signaling protein N-terminus (positions 1–40); K6 and the β1–β2 hairpin are tightly constrained.",
    seq: "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQ",
    defaultPos: 5, // K6
    featuredMutation: Object.freeze({ pos: 5, wt: "K", mut: "P", label: "K6P (β-strand proline breaker)" }),
    defaultWindow: Object.freeze({ start: 0, length: 16 }),
  }),
]);

// Starting seeds for the Wild directed-evolution & sequence-optimizer rung.
export const EVOLUTION_SEEDS = Object.freeze([
  Object.freeze({
    id: "ubi-damaged",
    name: "Corrupted Ubiquitin N-term",
    summary: "Human Ubiquitin residues 1–24 with 4 deliberate disruptive mutations (K6P, G10W, T14P, E18W).",
    wildType: "MQIFVKTLTGKTITLEVEPSDTIE",
    seq: "MQIFVPTLTWKTIPLEVWPSDTIE",
    mutatedSites: Object.freeze([5, 9, 13, 17]),
  }),
  Object.freeze({
    id: "ins-damaged",
    name: "Mutated Insulin B-chain",
    summary: "Insulin B-chain (30 aa) with 4 damaging substitutions across the C7/G8 disulfide turn and C19 (C7W, G8P, L15P, C19W).",
    wildType: "FVNQHLCGSHLVEALYLVCGERGFFYTPKT",
    seq: "FVNQHLWPSHLVEAPYLVWGERGFFYTPKT",
    mutatedSites: Object.freeze([6, 7, 14, 18]),
  }),
  Object.freeze({
    id: "hbb-damaged",
    name: "Disrupted Hemoglobin β (HbS+)",
    summary: "Hemoglobin β N-term (26 aa) containing E6V plus 3 helix-breaking substitutions (A10P, G16W, V20P).",
    wildType: "VHLTPEEKSAVTALWGKVNVDEVGGE",
    seq: "VHLTPVEKSPVTALWWKVNPDEVGGE",
    mutatedSites: Object.freeze([5, 9, 15, 19]),
  }),
  Object.freeze({
    id: "gfp-damaged",
    name: "Damaged GFP Chromophore",
    summary: "GFP chromophore region (24 aa) with 3 mutations disrupting the SYG motif and flanking turn (W7P, Y16P, G17W).",
    wildType: "GKLPVPWPTLVTTFSYGVQCFSRY",
    seq: "GKLPVPPPTLVTTFSPWVQCFSRY",
    mutatedSites: Object.freeze([6, 15, 16]),
  }),
]);

/**
 * Parse a raw sequence or FASTA block into a clean canonical 20-AA protein sequence.
 * Strips FASTA header lines (`>...`), whitespace, and non-amino-acid characters, and tracks an
 * explicit `<mask>` marker if present (or clamps an optional `maskPos`).
 */
export function parseProteinSequence(raw, { maxLength = 150, maskPos = null } = {}) {
  const text = String(raw ?? "");
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  let header = "";
  const bodyLines = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    if (trimmed.startsWith(">")) {
      if (!header) header = trimmed.slice(1).trim();
      continue;
    }
    bodyLines.push(trimmed);
  }

  const joined = bodyLines.join("");
  const maskMatch = /<mask>/i.exec(joined);
  let hasExplicitMask = false;
  let explicitMaskPos = null;
  let cleaned = "";
  let droppedCount = 0;

  const cleanChunk = (chunk) => {
    const noWs = chunk.replace(/\s+/g, "").toUpperCase();
    let out = "";
    for (let i = 0; i < noWs.length; i++) {
      const ch = noWs[i];
      if (AA_META[ch]) out += ch;
      else droppedCount++;
    }
    return out;
  };

  if (maskMatch) {
    hasExplicitMask = true;
    const before = cleanChunk(joined.slice(0, maskMatch.index));
    const afterRaw = joined.slice(maskMatch.index + maskMatch[0].length).replace(/<mask>/gi, "");
    const after = cleanChunk(afterRaw);
    explicitMaskPos = before.length;
    cleaned = before + after;
  } else {
    cleaned = cleanChunk(joined);
  }

  const limit = Math.max(1, Number.isFinite(maxLength) ? Math.floor(maxLength) : 150);
  const truncated = cleaned.length > limit;
  const sequence = truncated ? cleaned.slice(0, limit) : cleaned;

  let resolvedMaskPos = null;
  if (hasExplicitMask) {
    resolvedMaskPos = Math.min(explicitMaskPos, sequence.length);
  } else if (sequence.length > 0 && Number.isFinite(maskPos)) {
    resolvedMaskPos = Math.max(0, Math.min(sequence.length - 1, Math.floor(maskPos)));
  }

  return {
    header,
    sequence,
    length: sequence.length,
    maskPos: resolvedMaskPos,
    hasExplicitMask,
    droppedCount,
    truncated,
  };
}

/**
 * Compute masked-marginal log-likelihood ratio: LLR = ln P(mut) - ln P(wt).
 * Negative values indicate the substitution is less evolutionarily plausible than wild-type;
 * positive values indicate the model considers the substitution at least as plausible.
 */
export function computeLlr(mutLogProb, wtLogProb) {
  if (!Number.isFinite(mutLogProb) || !Number.isFinite(wtLogProb)) return 0;
  return mutLogProb - wtLogProb;
}

/** Compute log-likelihood ratio directly from probability values (natural log, floor-clamped). */
export function computeLlrFromProbs(mutProb, wtProb, eps = 1e-12) {
  const m = Number.isFinite(mutProb) ? Math.max(mutProb, eps) : eps;
  const w = Number.isFinite(wtProb) ? Math.max(wtProb, eps) : eps;
  return computeLlr(Math.log(m), Math.log(w));
}

/**
 * Compute Shannon entropy H(P) in bits over a probability array or { AA: prob } map.
 * Ranges from 0 bits (complete certainty) to log2(20) ≈ 4.32 bits (uniform uncertainty).
 */
export function computeEntropy(probs) {
  const vals = extractProbVector(probs);
  if (!vals.length) return 0;
  let sum = 0;
  for (let i = 0; i < vals.length; i++) {
    const v = vals[i];
    if (Number.isFinite(v) && v > 0) sum += v;
  }
  if (sum <= 0) return 0;
  let h = 0;
  for (let i = 0; i < vals.length; i++) {
    const v = vals[i];
    if (Number.isFinite(v) && v > 0) {
      const p = v / sum;
      h -= p * Math.log2(p);
    }
  }
  return Math.max(0, h);
}

/** Normalized conservation score in [0, 1]: 1 = zero entropy (fully conserved), 0 = uniform over 20 AAs. */
export function computeConservationIndex(probs) {
  const h = computeEntropy(probs);
  return Math.max(0, Math.min(1, 1 - h / MAX_AA_ENTROPY));
}

function extractProbVector(input) {
  if (Array.isArray(input) || ArrayBuffer.isView(input)) {
    return Array.from(input, Number);
  }
  if (input && typeof input === "object") {
    return AMINO_LIST.map((aa) => Number(input[aa] ?? 0));
  }
  return [];
}

/**
 * Compute Kullback-Leibler divergence D_KL(P || Q) in bits (default) or nats.
 * Accepts either aligned numeric arrays or { A: p, ... } maps over the 20 standard amino acids.
 */
export function computeKlDivergence(pInput, qInput, { unit = "bits", eps = 1e-12 } = {}) {
  const pRaw = extractProbVector(pInput);
  const qRaw = extractProbVector(qInput);
  const n = Math.min(pRaw.length, qRaw.length);
  if (n === 0) return 0;

  let pSum = 0;
  let qSum = 0;
  for (let i = 0; i < n; i++) {
    if (Number.isFinite(pRaw[i]) && pRaw[i] > 0) pSum += pRaw[i];
    if (Number.isFinite(qRaw[i]) && qRaw[i] > 0) qSum += qRaw[i];
  }
  if (pSum <= 0 || qSum <= 0) return 0;

  const logFn = unit === "nats" ? Math.log : Math.log2;
  let kl = 0;
  for (let i = 0; i < n; i++) {
    const pi = Number.isFinite(pRaw[i]) && pRaw[i] > 0 ? pRaw[i] / pSum : 0;
    if (pi <= 0) continue;
    const qi = Number.isFinite(qRaw[i]) && qRaw[i] > 0 ? qRaw[i] / qSum : 0;
    const denom = Math.max(qi, eps);
    kl += pi * logFn(pi / denom);
  }
  return Math.max(0, kl);
}

/** Compute Pearson correlation coefficient r in [-1, 1] between two aligned arrays or AA maps. */
export function computePearson(xInput, yInput) {
  const xs = extractProbVector(xInput);
  const ys = extractProbVector(yInput);
  const n = Math.min(xs.length, ys.length);
  if (n < 2) return 0;

  let mx = 0;
  let my = 0;
  let valid = 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(xs[i]) || !Number.isFinite(ys[i])) return 0;
    mx += xs[i];
    my += ys[i];
    valid++;
  }
  mx /= valid;
  my /= valid;

  let num = 0;
  let dx2 = 0;
  let dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  const denom = Math.sqrt(dx2 * dy2);
  if (denom <= 0) return 0;
  return Math.max(-1, Math.min(1, num / denom));
}

function averageRanks(values) {
  const indexed = values.map((v, idx) => ({ v, idx }));
  indexed.sort((a, b) => a.v - b.v);
  const ranks = new Array(values.length);
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j + 1 < indexed.length && indexed[j + 1].v === indexed[i].v) j++;
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[indexed[k].idx] = avgRank;
    i = j + 1;
  }
  return ranks;
}

/** Compute Spearman rank correlation ρ in [-1, 1] with exact average-rank tie handling. */
export function computeSpearman(xInput, yInput) {
  const xs = extractProbVector(xInput);
  const ys = extractProbVector(yInput);
  const n = Math.min(xs.length, ys.length);
  if (n < 2) return 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(xs[i]) || !Number.isFinite(ys[i])) return 0;
  }
  const rx = averageRanks(xs.slice(0, n));
  const ry = averageRanks(ys.slice(0, n));
  return computePearson(rx, ry);
}

/** Map a zero-shot masked-marginal LLR into an interpretable qualitative tier (not a clinical verdict). */
export function classifyVariantEffect(llr, isWildType = false) {
  if (isWildType) {
    return { tier: "wild-type", label: "Wild-type reference", tone: "neutral" };
  }
  if (!Number.isFinite(llr)) {
    return { tier: "ambiguous", label: "Indeterminate", tone: "warn" };
  }
  if (llr >= 0) {
    return { tier: "favorable", label: "Favorable / Benign-leaning", tone: "good" };
  }
  if (llr >= -2.0) {
    return { tier: "tolerated", label: "Likely tolerated", tone: "neutral" };
  }
  if (llr >= -5.0) {
    return { tier: "ambiguous", label: "Moderate / Uncertain impact", tone: "warn" };
  }
  return { tier: "damaging", label: "Likely damaging (strong constraint)", tone: "bad" };
}

/**
 * Compute biochemical sequence profile: molecular weight (Da & kDa), net side-chain charge at
 * pH 7.4, Kyte-Doolittle GRAVY hydropathy, and per-group composition.
 */
export function computeSequenceProfile(rawSeq) {
  const { sequence } = parseProteinSequence(rawSeq, { maxLength: 10000 });
  const length = sequence.length;
  const groupCounts = {
    hydrophobic: 0,
    aromatic: 0,
    polar: 0,
    positive: 0,
    negative: 0,
    special: 0,
  };
  const composition = Object.fromEntries(AMINO_LIST.map((aa) => [aa, 0]));

  if (length === 0) {
    return {
      length: 0,
      mwDa: 0,
      mwKda: 0,
      netCharge: 0,
      gravy: 0,
      groupCounts,
      groupFractions: { ...groupCounts },
      composition,
    };
  }

  let mwSum = 0;
  let chargeSum = 0;
  let hydroSum = 0;
  for (let i = 0; i < length; i++) {
    const aa = sequence[i];
    const meta = AA_META[aa];
    mwSum += meta.mw;
    chargeSum += meta.charge;
    hydroSum += meta.hydropathy;
    groupCounts[meta.group]++;
    composition[aa]++;
  }

  const mwDa = Math.max(0, mwSum - (length - 1) * WATER_MW_DA);
  const groupFractions = Object.fromEntries(
    Object.entries(groupCounts).map(([k, v]) => [k, v / length]),
  );

  return {
    length,
    mwDa: Number(mwDa.toFixed(2)),
    mwKda: Number((mwDa / 1000).toFixed(3)),
    netCharge: Number(chargeSum.toFixed(2)),
    gravy: Number((hydroSum / length).toFixed(3)),
    groupCounts,
    groupFractions,
    composition,
  };
}

/**
 * Build a structured L × 20 Deep Mutational Scanning (DMS) matrix from masked-marginal scan rows.
 * Each input row is `{ pos, wt, probs, logProbs? }`.
 */
export function buildDmsMatrix(sequence, rows, aaOrder = AMINO_BY_GROUP) {
  let minLlr = Infinity;
  let maxLlr = -Infinity;
  let sumLlr = 0;
  let variantCount = 0;
  let mostDamaging = null;
  let mostConserved = null;
  let mostVariable = null;

  const builtRows = rows.map((row) => {
    const wt = row.wt || sequence[row.pos];
    const wtProb = Number(row.probs?.[wt] ?? 0);
    const wtLog = Number.isFinite(row.logProbs?.[wt])
      ? row.logProbs[wt]
      : Math.log(Math.max(wtProb, 1e-12));
    const entropy = computeEntropy(row.probs);
    let rowMin = Infinity;
    let rowMax = -Infinity;
    let rowSum = 0;

    const cells = aaOrder.map((aa) => {
      const prob = Number(row.probs?.[aa] ?? 0);
      const isWt = aa === wt;
      const mutLog = Number.isFinite(row.logProbs?.[aa])
        ? row.logProbs[aa]
        : Math.log(Math.max(prob, 1e-12));
      const llr = isWt ? 0 : computeLlr(mutLog, wtLog);
      const effect = classifyVariantEffect(llr, isWt);

      if (!isWt) {
        if (llr < minLlr) minLlr = llr;
        if (llr > maxLlr) maxLlr = llr;
        if (llr < rowMin) rowMin = llr;
        if (llr > rowMax) rowMax = llr;
        rowSum += llr;
        sumLlr += llr;
        variantCount++;
        if (!mostDamaging || llr < mostDamaging.llr) {
          mostDamaging = {
            pos: row.pos,
            pos1: row.pos + 1,
            wt,
            mut: aa,
            variant: `${wt}${row.pos + 1}${aa}`,
            llr,
          };
        }
      }

      return {
        aa,
        prob,
        llr,
        isWt,
        tier: effect.tier,
        tierLabel: effect.label,
        tone: effect.tone,
      };
    });

    const summaryRow = {
      pos: row.pos,
      pos1: row.pos + 1,
      wt,
      wtProb,
      entropy,
      minLlr: Number.isFinite(rowMin) ? rowMin : 0,
      maxLlr: Number.isFinite(rowMax) ? rowMax : 0,
      meanLlr: rowSum / Math.max(1, aaOrder.length - 1),
      cells,
    };

    if (!mostConserved || entropy < mostConserved.entropy) {
      mostConserved = { pos: row.pos, pos1: row.pos + 1, wt, entropy, wtProb };
    }
    if (!mostVariable || entropy > mostVariable.entropy) {
      mostVariable = { pos: row.pos, pos1: row.pos + 1, wt, entropy, wtProb };
    }
    return summaryRow;
  });

  return {
    sequence,
    aaOrder: [...aaOrder],
    start: builtRows.length ? builtRows[0].pos : 0,
    length: builtRows.length,
    rows: builtRows,
    summary: {
      variantCount,
      minLlr: Number.isFinite(minLlr) ? minLlr : 0,
      maxLlr: Number.isFinite(maxLlr) ? maxLlr : 0,
      meanLlr: variantCount > 0 ? sumLlr / variantCount : 0,
      mostDamaging,
      mostConserved,
      mostVariable,
    },
  };
}

function csvCell(v) {
  const s = String(v ?? "");
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

/** Export a DMS matrix as a clean RFC 4180 CSV string (one row per (position, amino acid) cell). */
export function formatDmsCsv(matrix) {
  const header = [
    "position",
    "wild_type",
    "mutant",
    "variant",
    "prob_mut",
    "prob_wt",
    "llr",
    "entropy_bits",
    "effect_tier",
  ];
  const lines = [header.join(",")];
  for (const row of matrix?.rows || []) {
    for (const cell of row.cells) {
      lines.push(
        [
          row.pos1,
          row.wt,
          cell.aa,
          `${row.wt}${row.pos1}${cell.aa}`,
          cell.prob.toFixed(6),
          row.wtProb.toFixed(6),
          cell.llr.toFixed(4),
          row.entropy.toFixed(4),
          cell.tier,
        ]
          .map(csvCell)
          .join(","),
      );
    }
  }
  return `${lines.join("\n")}\n`;
}

/** Export a DMS matrix + metadata as a formatted JSON report. */
export function formatDmsJson(matrix, meta = {}) {
  const payload = {
    schema: "web-ai-showcase.esm2-dms.v1",
    model: meta.model || "facebook/esm2_t6_8M_UR50D",
    quantization: meta.quantization || "q8",
    backend: meta.backend || "wasm",
    disclaimer:
      "Zero-shot masked-marginal ESM-2 log-likelihood ratios estimate evolutionary sequence plausibility, not clinical pathogenicity.",
    sequence: matrix?.sequence || "",
    windowStart1Based: (matrix?.start ?? 0) + 1,
    windowLength: matrix?.length ?? 0,
    latencyMs: meta.ms ?? null,
    summary: matrix?.summary || null,
    positions: (matrix?.rows || []).map((row) => ({
      position: row.pos1,
      wildType: row.wt,
      wtProb: Number(row.wtProb.toFixed(6)),
      entropyBits: Number(row.entropy.toFixed(4)),
      meanLlr: Number(row.meanLlr.toFixed(4)),
      variants: row.cells.map((c) => ({
        aa: c.aa,
        variant: `${row.wt}${row.pos1}${c.aa}`,
        prob: Number(c.prob.toFixed(6)),
        llr: Number(c.llr.toFixed(4)),
        tier: c.tier,
      })),
    })),
  };
  return `${JSON.stringify(payload, null, 2)}\n`;
}

/** Compute sequence pseudo-log-likelihood (PLL) and pseudo-perplexity from per-position masked rows. */
export function computePseudoLogLikelihood(sequence, scanRows) {
  if (!sequence || !scanRows?.length) {
    return { totalPll: 0, meanPll: 0, perplexity: 1 };
  }
  let totalPll = 0;
  let count = 0;
  for (const row of scanRows) {
    const wt = row.wt || sequence[row.pos];
    if (!wt) continue;
    const lp = Number.isFinite(row.logProbs?.[wt])
      ? row.logProbs[wt]
      : Math.log(Math.max(Number(row.probs?.[wt] ?? 0), 1e-12));
    totalPll += lp;
    count++;
  }
  const meanPll = count > 0 ? totalPll / count : 0;
  return {
    totalPll,
    meanPll,
    perplexity: Math.exp(-meanPll),
  };
}

/**
 * Choose one in-silico directed-evolution mutation from a full masked scan of `sequence`.
 * Finds the unlocked position with highest improvement opportunity (lowest wild-type fit relative
 * to ESM-2's preferred substitution), then applies either greedy argmax or temperature-scaled sampling.
 */
export function pickEvolutionCandidate(
  sequence,
  scanRows,
  { mode = "greedy", temperature = 0.8, lockedPositions = null, rng = Math.random } = {},
) {
  const locked = lockedPositions instanceof Set ? lockedPositions : new Set(lockedPositions || []);
  const pllStats = computePseudoLogLikelihood(sequence, scanRows);
  const candidates = [];

  for (const row of scanRows || []) {
    if (locked.has(row.pos)) continue;
    const wt = row.wt || sequence[row.pos];
    const wtLog = Number.isFinite(row.logProbs?.[wt])
      ? row.logProbs[wt]
      : Math.log(Math.max(Number(row.probs?.[wt] ?? 0), 1e-12));

    let bestAA = wt;
    let bestGain = -Infinity;
    const alts = [];
    for (const aa of AMINO_LIST) {
      if (aa === wt) continue;
      const lp = Number.isFinite(row.logProbs?.[aa])
        ? row.logProbs[aa]
        : Math.log(Math.max(Number(row.probs?.[aa] ?? 0), 1e-12));
      const gain = computeLlr(lp, wtLog);
      alts.push({ aa, logProb: lp, prob: Number(row.probs?.[aa] ?? 0), gain });
      if (gain > bestGain) {
        bestGain = gain;
        bestAA = aa;
      }
    }
    alts.sort((a, b) => b.gain - a.gain);
    if (bestGain > 0.02) {
      candidates.push({
        pos: row.pos,
        wt,
        bestAA,
        bestGain,
        wtProb: Number(row.probs?.[wt] ?? 0),
        alts,
      });
    }
  }

  candidates.sort((a, b) => b.bestGain - a.bestGain);
  if (!candidates.length) {
    return {
      mutated: false,
      pos: -1,
      fromAA: "",
      toAA: "",
      llrGain: 0,
      newSeq: sequence,
      ...pllStats,
    };
  }

  let chosenSite = candidates[0];
  let chosenAA = chosenSite.bestAA;
  let chosenGain = chosenSite.bestGain;

  if (mode === "sample") {
    const T = Math.max(0.15, Math.min(2.5, Number(temperature) || 0.8));
    // Sample among top-3 most improvable sites weighted by softmax(bestGain / T)
    const topSites = candidates.slice(0, Math.min(3, candidates.length));
    const maxSiteScore = Math.max(...topSites.map((s) => s.bestGain / T));
    const siteWeights = topSites.map((s) => Math.exp(s.bestGain / T - maxSiteScore));
    const siteTotal = siteWeights.reduce((a, b) => a + b, 0);
    let rSite = rng() * siteTotal;
    chosenSite = topSites[topSites.length - 1];
    for (let i = 0; i < topSites.length; i++) {
      rSite -= siteWeights[i];
      if (rSite <= 0) {
        chosenSite = topSites[i];
        break;
      }
    }

    // Sample among positive-gain (or top-4) substitutions at chosenSite via temperature scaling
    const pool = chosenSite.alts.filter((a) => a.gain > 0).slice(0, 5);
    const activePool = pool.length ? pool : chosenSite.alts.slice(0, 3);
    const maxLog = Math.max(...activePool.map((a) => a.logProb / T));
    const aaWeights = activePool.map((a) => Math.exp(a.logProb / T - maxLog));
    const aaTotal = aaWeights.reduce((a, b) => a + b, 0);
    let rAa = rng() * aaTotal;
    let pick = activePool[activePool.length - 1];
    for (let i = 0; i < activePool.length; i++) {
      rAa -= aaWeights[i];
      if (rAa <= 0) {
        pick = activePool[i];
        break;
      }
    }
    chosenAA = pick.aa;
    chosenGain = pick.gain;
  }

  const chars = sequence.split("");
  chars[chosenSite.pos] = chosenAA;
  return {
    mutated: true,
    pos: chosenSite.pos,
    pos1: chosenSite.pos + 1,
    fromAA: chosenSite.wt,
    toAA: chosenAA,
    mutationLabel: `${chosenSite.wt}${chosenSite.pos + 1}${chosenAA}`,
    llrGain: chosenGain,
    newSeq: chars.join(""),
    ...pllStats,
  };
}
