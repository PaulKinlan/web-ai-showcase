// FairFace Age Classifier (ViT) — pure, DOM-free math + manifest helpers shared by all 5 routes,
// the Web Worker, and the Node test suite.
//
// Upstream: dima806/fairface_age_image_detection (Apache-2.0) — ViTForImageClassification
//           (ViT-Base/16, 224×224, mean/std 0.5) fine-tuned on the race-balanced FairFace dataset.
// ONNX:     onnx-community/fairface_age_image_detection-ONNX (onnx/model_quantized.onnx, 87,339,068 B q8)
// Labels:   id2label read live from config.json — 9 apparent-age brackets:
//           "0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "more than 70".
//
// Everything here is deterministic and side-effect free so it can be unit-tested in Node.

export const SLUG = "fairface-age-image-detection";
export const UPSTREAM_MODEL = "dima806/fairface_age_image_detection";
export const ONNX_REPO = "onnx-community/fairface_age_image_detection-ONNX";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "image-classification";
export const MODALITY = "vision";
export const FAMILY = "fairface-age-image-detection";
export const ARCHITECTURE = "ViTForImageClassification (ViT-Base/16, 12 layers, 768-d, 224×224)";
export const IMAGE_PROCESSOR = "ViTFeatureExtractor (resize 224×224, rescale 1/255, normalize mean 0.5 / std 0.5)";
export const LICENSE_NAME = "Apache-2.0";
export const DTYPE = "q8";
export const DEVICE = "wasm";
export const Q8_BYTES = 87339068;
export const Q8_SIZE_MB = 87.34;
export const INPUT_SIZE = 224;
export const MAX_PREP_EDGE = 448;

// Stage 1 of multi-model/: OpenCV YuNet face detector (reused worker, raw onnxruntime-web).
export const YUNET_MODEL_ID = "opencv/face_detection_yunet";
export const YUNET_SIZE_MB = 0.23;
export const YUNET_LICENSE = "MIT";
export const PIPELINE_SIZE_MB = 87.57;

/** Exact id2label order from the live config.json (index → label). */
export const ID2LABEL = Object.freeze([
  "0-2",
  "3-9",
  "10-19",
  "20-29",
  "30-39",
  "40-49",
  "50-59",
  "60-69",
  "more than 70",
]);
export const NUM_BRACKETS = ID2LABEL.length;

/**
 * The open-ended "more than 70" bracket has no upper bound in the dataset taxonomy. For midpoint /
 * interval maths we ASSUME a 15-year-wide [70, 85) span — an explicit, documented modelling choice,
 * not something the model predicts.
 */
export const OPEN_BRACKET_SPAN = 15;

// Uncertainty thresholds on normalised Shannon entropy H / log2(9) ∈ [0, 1].
export const LOW_UNCERTAINTY = 0.45;
export const HIGH_UNCERTAINTY = 0.7;
// A top-1 probability below this is also flagged as "not a confident single bracket".
export const WEAK_TOP1 = 0.35;

export function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.min(max, Math.max(min, n));
}

/**
 * Parse a FairFace bracket label dynamically. "20-29" → [20, 30); "more than 70" → [70, 85).
 * Returns null for anything unrecognised so callers never invent a bracket.
 */
export function parseBracketLabel(label) {
  const s = String(label ?? "").trim().toLowerCase();
  let m = s.match(/^(\d{1,3})\s*[-–]\s*(\d{1,3})$/);
  if (m) {
    const lo = Number(m[1]);
    const hiInclusive = Number(m[2]);
    if (hiInclusive < lo) return null;
    const hi = hiInclusive + 1;
    return { label: String(label).trim(), lo, hi, mid: (lo + hi) / 2, open: false };
  }
  m = s.match(/^(?:more than|over|above|>)\s*(\d{1,3})\+?$/) || s.match(/^(\d{1,3})\s*\+$/);
  if (m) {
    const lo = Number(m[1]);
    const hi = lo + OPEN_BRACKET_SPAN;
    return { label: String(label).trim(), lo, hi, mid: (lo + hi) / 2, open: true };
  }
  return null;
}

/** Ordered bracket metadata (by lower bound), derived from labels — never hard-coded midpoints. */
export function buildBrackets(labels = ID2LABEL) {
  const out = [];
  for (const label of labels) {
    const b = parseBracketLabel(label);
    if (b) out.push(b);
  }
  out.sort((a, b) => a.lo - b.lo);
  return out.map((b, index) => ({ ...b, index }));
}

export const BRACKETS = Object.freeze(buildBrackets(ID2LABEL).map((b) => Object.freeze(b)));

/**
 * Turn raw pipeline output ([{ label, score }] in ANY order, possibly top-k-truncated) into a
 * complete, age-ordered, renormalised 9-bracket distribution. Non-finite scores are counted and
 * dropped; missing brackets get 0; unknown labels are reported (never silently mapped).
 */
export function orderDistribution(raw, brackets = BRACKETS) {
  const byLabel = new Map(brackets.map((b) => [b.label.toLowerCase(), b]));
  const probs = new Array(brackets.length).fill(0);
  let nanCount = 0;
  const unknownLabels = [];
  let seen = 0;
  for (const item of Array.isArray(raw) ? raw : []) {
    const label = String(item?.label ?? "").trim().toLowerCase();
    const score = Number(item?.score);
    if (!Number.isFinite(score)) {
      nanCount += 1;
      continue;
    }
    const b = byLabel.get(label);
    if (!b) {
      unknownLabels.push(String(item?.label ?? ""));
      continue;
    }
    probs[b.index] += Math.max(0, score);
    seen += 1;
  }
  const rawSum = probs.reduce((a, b) => a + b, 0);
  const normalized = rawSum > 0 ? probs.map((p) => p / rawSum) : probs.slice();
  return {
    brackets: brackets.map((b, i) => ({ label: b.label, lo: b.lo, hi: b.hi, mid: b.mid, open: b.open, p: normalized[i] })),
    probs: normalized,
    rawSum,
    covered: seen,
    complete: seen === brackets.length,
    nanCount,
    unknownLabels,
  };
}

function probsOf(distOrProbs) {
  if (Array.isArray(distOrProbs)) return distOrProbs.map((p) => (Number.isFinite(Number(p)) ? Number(p) : 0));
  if (distOrProbs && Array.isArray(distOrProbs.probs)) return probsOf(distOrProbs.probs);
  return new Array(NUM_BRACKETS).fill(0);
}

/** Shannon entropy in bits of a probability vector (0·log0 = 0). */
export function shannonEntropyBits(distOrProbs) {
  let h = 0;
  for (const p of probsOf(distOrProbs)) {
    if (p > 0) h -= p * Math.log2(p);
  }
  return h;
}

/** Age (years) at cumulative probability q, treating each bracket as uniform over [lo, hi). */
export function quantileAge(distOrProbs, q, brackets = BRACKETS) {
  const probs = probsOf(distOrProbs);
  const total = probs.reduce((a, b) => a + b, 0);
  if (!(total > 0)) return null;
  const target = clamp(q, 0, 1) * total;
  let cum = 0;
  for (let i = 0; i < brackets.length; i++) {
    const p = probs[i] || 0;
    if (p > 0 && cum + p >= target) {
      const frac = (target - cum) / p;
      return brackets[i].lo + frac * (brackets[i].hi - brackets[i].lo);
    }
    cum += p;
  }
  return brackets[brackets.length - 1].hi;
}

export function classifyUncertainty(normEntropy, top1 = 1) {
  if (normEntropy >= HIGH_UNCERTAINTY || top1 < WEAK_TOP1) return "high";
  if (normEntropy >= LOW_UNCERTAINTY) return "moderate";
  return "low";
}

/**
 * Full uncertainty summary of a 9-bracket distribution:
 * expected midpoint age, spread (SD), 80% interval (10th–90th percentile), median, Shannon entropy
 * (bits + normalised), top-3 brackets, top-1/top-2 margin, adjacent-bracket mass, and a flag.
 */
export function computeAgeStats(distOrProbs, brackets = BRACKETS) {
  const probs = probsOf(distOrProbs);
  const total = probs.reduce((a, b) => a + b, 0);
  if (!(total > 0)) {
    return {
      valid: false,
      expectedAge: null,
      sd: null,
      median: null,
      interval80: null,
      entropyBits: null,
      normEntropy: null,
      top: [],
      top1: null,
      margin: null,
      adjacentMass: null,
      uncertainty: "high",
      flagged: true,
    };
  }
  const p = probs.map((x) => x / total);
  let expectedAge = 0;
  for (let i = 0; i < brackets.length; i++) expectedAge += p[i] * brackets[i].mid;
  let variance = 0;
  for (let i = 0; i < brackets.length; i++) variance += p[i] * (brackets[i].mid - expectedAge) ** 2;
  const entropyBits = shannonEntropyBits(p);
  const normEntropy = entropyBits / Math.log2(brackets.length);
  const top = brackets
    .map((b, i) => ({ label: b.label, index: i, p: p[i] }))
    .sort((a, b) => b.p - a.p || a.index - b.index)
    .slice(0, 3);
  const t1 = top[0];
  const adjacentMass = (p[t1.index - 1] || 0) + p[t1.index] + (p[t1.index + 1] || 0);
  const uncertainty = classifyUncertainty(normEntropy, t1.p);
  return {
    valid: true,
    expectedAge,
    sd: Math.sqrt(variance),
    median: quantileAge(p, 0.5, brackets),
    interval80: { lo: quantileAge(p, 0.1, brackets), hi: quantileAge(p, 0.9, brackets) },
    entropyBits,
    normEntropy,
    top,
    top1: t1,
    margin: t1.p - (top[1]?.p || 0),
    adjacentMass,
    uncertainty,
    flagged: uncertainty === "high",
  };
}

/** Jensen–Shannon divergence in bits (0 = identical, 1 = disjoint). */
export function jsDivergenceBits(a, b) {
  const pa = probsOf(a);
  const pb = probsOf(b);
  const n = Math.max(pa.length, pb.length);
  let js = 0;
  for (let i = 0; i < n; i++) {
    const x = pa[i] || 0;
    const y = pb[i] || 0;
    const m = (x + y) / 2;
    if (x > 0) js += 0.5 * x * Math.log2(x / m);
    if (y > 0) js += 0.5 * y * Math.log2(y / m);
  }
  return Math.max(0, js);
}

/** How far did a distribution move? Used for crop-framing sensitivity and perturbation drift. */
export function distributionShift(baseline, current) {
  const pa = probsOf(baseline);
  const pb = probsOf(current);
  const sa = computeAgeStats(pa);
  const sb = computeAgeStats(pb);
  let l1 = 0;
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) l1 += Math.abs((pa[i] || 0) - (pb[i] || 0));
  return {
    expectedDelta: sa.valid && sb.valid ? sb.expectedAge - sa.expectedAge : null,
    entropyDelta: sa.valid && sb.valid ? sb.entropyBits - sa.entropyBits : null,
    top1Changed: Boolean(sa.valid && sb.valid && sa.top1.label !== sb.top1.label),
    from: sa.top1?.label ?? null,
    to: sb.top1?.label ?? null,
    totalVariation: l1 / 2,
    jsBits: jsDivergenceBits(pa, pb),
  };
}

// ── Crop-framing sensitivity (Basics) ─────────────────────────────────────────

export const FRAMING_IDS = Object.freeze(["full", "medium", "tight"]);
export const FRAMING_LABELS = Object.freeze({
  full: "Full scene",
  medium: "Medium portrait (head + shoulders)",
  tight: "Tight face",
});
export const MEDIUM_FACTOR = 2.6;
export const TIGHT_FACTOR = 1.15;

function clampSquare(cx, cy, side, imgW, imgH) {
  const s = Math.max(1, Math.min(Math.round(side), imgW, imgH));
  const x = Math.round(clamp(cx - s / 2, 0, imgW - s));
  const y = Math.round(clamp(cy - s / 2, 0, imgH - s));
  return { x, y, w: s, h: s };
}

/**
 * Three crops of the SAME image: the full frame, a head-and-shoulders square, and a tight face
 * square. `anchor` = { cx, cy } face centre (normalised 0..1) + faceH (face height as a fraction of
 * image height). Squares are clamped (shifted, never squashed) inside the image.
 */
export function computeFramingCrops(imgW, imgH, anchor = {}) {
  const dims = validateImageDimensions(imgW, imgH);
  if (!dims.ok) throw new Error(dims.error);
  const W = dims.width;
  const H = dims.height;
  const cx = clamp(anchor.cx ?? 0.5, 0, 1) * W;
  const cy = clamp(anchor.cy ?? 0.4, 0, 1) * H;
  const facePx = Math.max(16, clamp(anchor.faceH ?? 0.35, 0.03, 1) * H);
  const medium = clampSquare(cx, cy + facePx * 0.35, facePx * MEDIUM_FACTOR, W, H);
  const tight = clampSquare(cx, cy, Math.max(24, facePx * TIGHT_FACTOR), W, H);
  return {
    full: { x: 0, y: 0, w: W, h: H },
    medium,
    tight,
  };
}

/** Summarise how much the prediction depends on framing across full / medium / tight. */
export function framingSensitivity(resultsById) {
  const ids = FRAMING_IDS.filter((id) => resultsById?.[id]);
  const stats = ids.map((id) => ({ id, stats: computeAgeStats(resultsById[id]) })).filter((x) => x.stats.valid);
  if (stats.length < 2) return { valid: false, pairs: [], spread: null, top1Agree: null, maxJsBits: null };
  const pairs = [];
  for (let i = 0; i < stats.length; i++) {
    for (let j = i + 1; j < stats.length; j++) {
      pairs.push({ a: stats[i].id, b: stats[j].id, ...distributionShift(resultsById[stats[i].id], resultsById[stats[j].id]) });
    }
  }
  const ages = stats.map((s) => s.stats.expectedAge);
  const labels = new Set(stats.map((s) => s.stats.top1.label));
  return {
    valid: true,
    pairs,
    spread: Math.max(...ages) - Math.min(...ages),
    top1Agree: labels.size === 1,
    distinctTop1: [...labels],
    maxJsBits: Math.max(...pairs.map((p) => p.jsBits)),
  };
}

// ── Multi-face crop geometry (Multi-model) ───────────────────────────────────

/** Square crop around a YuNet box {x,y,w,h} (pixels), enlarged by `margin`, clamped in-image. */
export function expandFaceBox(box, imgW, imgH, margin = 1.6) {
  const dims = validateImageDimensions(imgW, imgH);
  if (!dims.ok || !box) return null;
  const bw = Math.max(1, Number(box.w) || 0);
  const bh = Math.max(1, Number(box.h) || 0);
  const cx = (Number(box.x) || 0) + bw / 2;
  const cy = (Number(box.y) || 0) + bh / 2;
  const side = Math.max(bw, bh) * clamp(margin, 1, 3);
  return clampSquare(cx, cy, side, dims.width, dims.height);
}

// ── Perturbations (Wild) ─────────────────────────────────────────────────────

export const DEFAULT_PERTURBATION = Object.freeze({ brightness: 100, contrast: 100, blur: 0, grayscale: 0 });

export const PERTURBATION_PRESETS = Object.freeze([
  { id: "clean", label: "Clean", values: { brightness: 100, contrast: 100, blur: 0, grayscale: 0 } },
  { id: "dim", label: "Dim room", values: { brightness: 45, contrast: 85, blur: 0, grayscale: 0 } },
  { id: "overexposed", label: "Overexposed", values: { brightness: 175, contrast: 80, blur: 0, grayscale: 0 } },
  { id: "flat", label: "Washed-out contrast", values: { brightness: 110, contrast: 40, blur: 0, grayscale: 0 } },
  { id: "soft", label: "Out of focus", values: { brightness: 100, contrast: 100, blur: 4, grayscale: 0 } },
  { id: "archive", label: "Archival B&W", values: { brightness: 95, contrast: 130, blur: 1, grayscale: 100 } },
]);

/** Normalise slider values into safe ranges. */
export function normalizePerturbation(values = {}) {
  return {
    brightness: Math.round(clamp(values.brightness ?? 100, 20, 200)),
    contrast: Math.round(clamp(values.contrast ?? 100, 20, 200)),
    blur: Math.round(clamp(values.blur ?? 0, 0, 12) * 2) / 2,
    grayscale: Math.round(clamp(values.grayscale ?? 0, 0, 100)),
  };
}

/** CanvasRenderingContext2D.filter string for real client-side pixel perturbation. */
export function buildCanvasFilter(values = {}) {
  const v = normalizePerturbation(values);
  const parts = [];
  if (v.brightness !== 100) parts.push(`brightness(${v.brightness}%)`);
  if (v.contrast !== 100) parts.push(`contrast(${v.contrast}%)`);
  if (v.blur > 0) parts.push(`blur(${v.blur}px)`);
  if (v.grayscale > 0) parts.push(`grayscale(${v.grayscale}%)`);
  return parts.length ? parts.join(" ") : "none";
}

export function isCleanPerturbation(values = {}) {
  return buildCanvasFilter(values) === "none";
}

/** Rolling monitor of entropy/expected-age over a live stream; flags spikes vs the running median. */
export function summarizeTimeline(points = [], { spikeBits = 0.35 } = {}) {
  const valid = points.filter((p) => Number.isFinite(p?.entropyBits) && Number.isFinite(p?.expectedAge));
  if (!valid.length) return { count: 0, meanEntropy: null, meanAge: null, ageRange: null, spikes: 0, top1Switches: 0 };
  const ents = valid.map((p) => p.entropyBits).sort((a, b) => a - b);
  const median = ents[Math.floor(ents.length / 2)];
  let switches = 0;
  for (let i = 1; i < valid.length; i++) if (valid[i].top1 !== valid[i - 1].top1) switches += 1;
  const ages = valid.map((p) => p.expectedAge);
  return {
    count: valid.length,
    meanEntropy: valid.reduce((a, p) => a + p.entropyBits, 0) / valid.length,
    meanAge: ages.reduce((a, b) => a + b, 0) / ages.length,
    ageRange: Math.max(...ages) - Math.min(...ages),
    spikes: valid.filter((p) => p.entropyBits - median >= spikeBits).length,
    top1Switches: switches,
  };
}

// ── Batch aggregation (Practical) ─────────────────────────────────────────────

/**
 * Aggregate many photos into (a) the SOFT distribution (mean of probability vectors — keeps the
 * model's uncertainty) and (b) the HARD top-1 histogram (what a naive auditor would count).
 */
export function aggregateBatch(items = []) {
  const ok = items.filter((it) => it && Array.isArray(it.probs) && it.probs.some((p) => p > 0));
  const soft = new Array(NUM_BRACKETS).fill(0);
  const hard = new Array(NUM_BRACKETS).fill(0);
  let flagged = 0;
  let ageSum = 0;
  let entSum = 0;
  for (const it of ok) {
    const s = computeAgeStats(it.probs);
    for (let i = 0; i < NUM_BRACKETS; i++) soft[i] += it.probs[i] || 0;
    hard[s.top1.index] += 1;
    if (s.flagged) flagged += 1;
    ageSum += s.expectedAge;
    entSum += s.entropyBits;
  }
  const n = ok.length;
  const softMean = n ? soft.map((x) => x / n) : soft;
  return {
    count: n,
    failed: items.length - n,
    softProbs: softMean,
    hardCounts: hard,
    hardProbs: n ? hard.map((c) => c / n) : hard.slice(),
    flagged,
    flaggedPct: n ? (flagged / n) * 100 : 0,
    meanExpectedAge: n ? ageSum / n : null,
    meanEntropyBits: n ? entSum / n : null,
    softVsHardTv: n ? distributionShift(softMean, hard.map((c) => c / n)).totalVariation : null,
  };
}

// ── Formula-safe CSV / JSON export (RFC 4180) ────────────────────────────────

export function escapeCsvCell(value) {
  let s = value == null ? "" : String(value);
  if (/^[\s]*[=+\-@]/.test(s) || /^[\t\r]/.test(s)) s = `'${s}`;
  if (/[",\r\n]/.test(s)) s = `"${s.replace(/"/g, '""')}"`;
  return s;
}

export function formatExportCsv(rows = [], columns = []) {
  const lines = [columns.map(escapeCsvCell).join(",")];
  for (const row of rows) lines.push(columns.map((c) => escapeCsvCell(row?.[c])).join(","));
  return `${lines.join("\r\n")}\r\n`;
}

export const BATCH_CSV_COLUMNS = Object.freeze([
  "photo",
  "source",
  "top1",
  "top1_prob",
  "expected_age",
  "interval80_lo",
  "interval80_hi",
  "entropy_bits",
  "uncertainty",
  "flagged",
  ...ID2LABEL.map((l) => `p_${l.replace(/\s+/g, "_")}`),
  "ms",
]);

const fx = (n, d) => (Number.isFinite(n) ? Number(n.toFixed(d)) : "");

/** One CSV row per analysed photo, aligned exactly with the rendered results table snapshot. */
export function buildBatchCsvRows(items = []) {
  const rows = [];
  for (const it of items) {
    if (!it || !Array.isArray(it.probs)) continue;
    const s = computeAgeStats(it.probs);
    if (!s.valid) continue;
    const row = {
      photo: it.name,
      source: it.source || "",
      top1: s.top1.label,
      top1_prob: fx(s.top1.p, 4),
      expected_age: fx(s.expectedAge, 1),
      interval80_lo: fx(s.interval80.lo, 1),
      interval80_hi: fx(s.interval80.hi, 1),
      entropy_bits: fx(s.entropyBits, 3),
      uncertainty: s.uncertainty,
      flagged: s.flagged ? "yes" : "no",
      ms: Number.isFinite(it.ms) ? Math.round(it.ms) : "",
    };
    ID2LABEL.forEach((l, i) => {
      row[`p_${l.replace(/\s+/g, "_")}`] = fx(it.probs[i] || 0, 4);
    });
    rows.push(row);
  }
  return rows;
}

export const RESPONSIBLE_USE_NOTE =
  "Apparent visual age only: noisy, lighting/crop-sensitive, reflects the FairFace dataset taxonomy; " +
  "never use for age-gating, identity, eligibility, or any automated decision about a person.";

export function formatExportJson(payload = {}) {
  return JSON.stringify(
    {
      model: "fairface-age-image-detection",
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      task: TASK,
      dtype: DTYPE,
      device: DEVICE,
      license: LICENSE_NAME,
      labels: [...ID2LABEL],
      openBracketAssumption: `"more than 70" treated as [70, ${70 + OPEN_BRACKET_SPAN}) for midpoint maths`,
      responsibleUse: RESPONSIBLE_USE_NOTE,
      ...payload,
    },
    null,
    2,
  );
}

// ── Image dimension helpers ──────────────────────────────────────────────────

export function validateImageDimensions(width, height) {
  const w = Math.floor(Number(width));
  const h = Math.floor(Number(height));
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return { ok: false, width: 0, height: 0, error: `Image has invalid dimensions (${width}×${height}); it may be empty or still decoding.` };
  }
  if (w > 16384 || h > 16384) {
    return { ok: false, width: w, height: h, error: `Image is too large (${w}×${h}); maximum edge is 16384 px.` };
  }
  return { ok: true, width: w, height: h, error: null };
}

export function computeBoundedDimensions(width, height, maxEdge = MAX_PREP_EDGE) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const scale = Math.min(1, maxEdge / Math.max(check.width, check.height));
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

/** Composite RGBA over opaque white → packed RGB (alpha-safe input for the ViT). */
export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const n = check.width * check.height;
  if (!rgba || rgba.length < n * 4) throw new Error(`RGBA buffer too short (${rgba?.length ?? 0} < ${n * 4}).`);
  const out = new Uint8ClampedArray(n * 3);
  for (let i = 0, j = 0; i < n; i++, j += 3) {
    const o = i * 4;
    const a = rgba[o + 3] / 255;
    out[j] = Math.round(rgba[o] * a + 255 * (1 - a));
    out[j + 1] = Math.round(rgba[o + 1] * a + 255 * (1 - a));
    out[j + 2] = Math.round(rgba[o + 2] * a + 255 * (1 - a));
  }
  return out;
}

// ── Verified, ledgered preset manifest (image-provenance/ledger.json, rightsCleared: true) ──
// anchor = approximate face centre (normalised) + face height fraction, used ONLY to frame the
// Basics medium/tight crops; users can re-anchor by clicking the face on the canvas.

export const PRESET_IMAGES = Object.freeze([
  {
    id: "face-young-woman",
    label: "Outdoor smile",
    repoPath: "media/assets/face-young-woman.jpg",
    width: 1280,
    height: 850,
    alt: "Smiling woman with curly hair photographed outdoors against green foliage",
    credit: "Graham Crumb — Smiling Woman (Imagicity 852) — CC BY-SA 3.0",
    license: "CC-BY-SA-3.0",
    anchor: { cx: 0.57, cy: 0.52, faceH: 0.55 },
  },
  {
    id: "face-old-woman",
    label: "Floral blouse",
    repoPath: "media/assets/face-old-woman.jpg",
    width: 1280,
    height: 850,
    alt: "Smiling woman with short grey hair in a floral blouse in front of a corrugated wall",
    credit: "Graham Crumb — Smiling Old Woman (Imagicity 1180) — CC BY-SA 3.0",
    license: "CC-BY-SA-3.0",
    anchor: { cx: 0.43, cy: 0.46, faceH: 0.45 },
  },
  {
    id: "face-woman-paan",
    label: "Market portrait",
    repoPath: "media/assets/face-woman-paan.jpg",
    width: 1280,
    height: 853,
    alt: "Woman with dark hair pulled back smiling broadly in front of a market stall",
    credit: "Basile Morin — Lao woman chewing paan — CC BY-SA 4.0",
    license: "CC-BY-SA-4.0",
    anchor: { cx: 0.54, cy: 0.45, faceH: 0.75 },
  },
  {
    id: "face-man-delhi",
    label: "Orange turban",
    repoPath: "media/assets/face-man-delhi.jpg",
    width: 1067,
    height: 1600,
    alt: "Close-up portrait of a man with a grey moustache and stubble wearing an orange turban",
    credit: "Jorge Royan — India - Delhi man - 4579 — CC BY-SA 3.0",
    license: "CC-BY-SA-3.0",
    anchor: { cx: 0.5, cy: 0.5, faceH: 0.7 },
  },
  {
    id: "face-colombia",
    label: "Cap & sunglasses",
    repoPath: "media/assets/face-colombia.jpg",
    width: 1191,
    height: 1459,
    alt: "Laughing man wearing round sunglasses and a backwards cap in front of a red wall",
    credit: "RForster — Portrait Colombia 40a (cropped) — CC BY-SA 4.0",
    license: "CC-BY-SA-4.0",
    anchor: { cx: 0.5, cy: 0.5, faceH: 0.6 },
  },
  {
    id: "face-morocco",
    label: "White headwrap",
    repoPath: "media/assets/face-morocco.jpg",
    width: 1280,
    height: 1102,
    alt: "Smiling man with a short beard wearing a white headwrap",
    credit: "RForster — Portrait Moroco 48a (cropped) — CC BY-SA 4.0",
    license: "CC-BY-SA-4.0",
    anchor: { cx: 0.53, cy: 0.58, faceH: 0.6 },
  },
  {
    id: "face-woman-cup",
    label: "Orange T-shirt",
    repoPath: "media/assets/face-woman-cup.jpg",
    width: 1280,
    height: 1280,
    alt: "Smiling woman in an orange T-shirt holding up a glass cup outdoors",
    credit: "Basile Morin — Smiling woman holding a cup of beer — CC BY-SA 4.0",
    license: "CC-BY-SA-4.0",
    anchor: { cx: 0.47, cy: 0.3, faceH: 0.32 },
  },
  {
    id: "portrait-person",
    label: "Studio full-body (1940s)",
    repoPath: "media/assets/portrait-person.jpg",
    width: 1000,
    height: 722,
    alt: "Black-and-white studio photo of a woman in a skirt and striped cardigan reclining on a chair",
    credit: "Jones, W. A. — State Library of Queensland — Public domain",
    license: "Public-Domain",
    anchor: { cx: 0.8, cy: 0.11, faceH: 0.16 },
  },
]);

export const GROUP_PRESETS = Object.freeze([
  {
    id: "faces-crowd",
    label: "8-portrait montage",
    repoPath: "media/assets/faces-crowd.jpg",
    width: 1356,
    height: 674,
    alt: "A montage of eight licensed portrait photos arranged in two rows of four",
    credit: "Composite of Graham Crumb, Jorge Royan, RForster, Basile Morin portraits — CC BY-SA 4.0",
    license: "CC-BY-SA-4.0",
  },
  {
    id: "people-marathon",
    label: "Marathon runners",
    repoPath: "media/assets/people-marathon.jpg",
    width: 1280,
    height: 855,
    alt: "A pack of elite women runners racing down a city street with spectators behind barriers",
    credit: "JULIAN MASON — London Marathon 2014 Elite Women — CC BY 2.0",
    license: "CC-BY-2.0",
  },
  {
    id: "people-group-hike",
    label: "Group hike",
    repoPath: "media/assets/people-group-hike.jpg",
    width: 1280,
    height: 853,
    alt: "A group of friends walking together on a casual hike outdoors",
    credit: "Altitonantis — A group of friends on a casual hike — CC0",
    license: "CC0-1.0",
  },
]);

export function findPreset(id) {
  return [...PRESET_IMAGES, ...GROUP_PRESETS].find((p) => p.id === id) || null;
}

// ── Display formatting ───────────────────────────────────────────────────────

export function formatPct(p, digits = 1) {
  return Number.isFinite(p) ? `${(p * 100).toFixed(digits)}%` : "–";
}

export function formatAge(a) {
  return Number.isFinite(a) ? `${a.toFixed(1)} y` : "–";
}

export function formatInterval(iv) {
  if (!iv || !Number.isFinite(iv.lo) || !Number.isFinite(iv.hi)) return "–";
  return `${Math.round(iv.lo)}–${Math.round(iv.hi)} y`;
}

export function uncertaintyLabel(level) {
  return level === "low" ? "Low uncertainty" : level === "moderate" ? "Moderate uncertainty" : "High uncertainty";
}
