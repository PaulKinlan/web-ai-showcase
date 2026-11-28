// Pure, browser-free domain logic for WeSpeaker ResNet34-LM (256-d speaker voiceprints).
// Covers L2 normalization, cosine similarity & matrices, centroid enrollment, EER/threshold
// decisions, agglomerative speaker clustering, deterministic 16 kHz audio DSP disguises,
// conversation stitching, and formula-safe RFC 4180 CSV / JSON exports.

export const UPSTREAM_MODEL = "Wespeaker/wespeaker-voxceleb-resnet34-LM";
export const ONNX_REPO = "onnx-community/wespeaker-voxceleb-resnet34-LM";
export const DIARIZATION_ONNX_REPO = "onnx-community/pyannote-segmentation-3.0";
export const TASK = "audio-feature-extraction";
export const LICENSE = "cc-by-4.0";
export const ARCHITECTURE = "WeSpeaker ResNet34-LM";
export const FEATURE_EXTRACTOR = "WeSpeakerFeatureExtractor";
export const EMBEDDING_DIM = 256;
export const SAMPLE_RATE = 16000;
export const FBANK_BINS = 80;
export const MIN_SAMPLES = 3200; // 0.20s @ 16 kHz (satisfies min_num_frames: 9)
export const WASM_DTYPE = "q8";
export const WASM_SIZE_MB = 6.69;
export const FP16_SIZE_MB = 13.28;
export const FP32_SIZE_MB = 26.54;
export const DIARIZATION_DTYPE = "fp32";
export const DIARIZATION_SIZE_MB = 6.0;
export const COMBINED_MULTI_MB = 12.69;
export const DEFAULT_THRESHOLD = 0.50;
export const DEFAULT_CLUSTER_THRESHOLD = 0.48;

export const ARCHITECTURE_STAGES = Object.freeze([
  { id: "pcm", label: "16 kHz Mono PCM", detail: "Resampled waveform (min 0.2s / 3,200 samples)" },
  { id: "fbank", label: "80-Bin Hamming Fbank", detail: "25 ms frame, 10 ms hop, CMN mean subtraction" },
  { id: "resnet34", label: "ResNet34-LM Backbone", detail: "4 residual stages [3,4,6,3] · Large-Margin AAM-Softmax" },
  { id: "tstp", label: "TSTP Stats Pooling", detail: "Temporal mean + std across variable-length frames" },
  { id: "xvector", label: "256-d Unit Voiceprint", detail: "Linear projection → L2-normalized x-vector on S^255" },
]);

// ── 1. Vector Math & Voiceprint Diagnostics ──────────────────────────────────

/** Compute Euclidean L2 norm of a numeric vector (ignores non-finite entries safely). */
export function l2Norm(vec) {
  if (!vec || !vec.length) return 0;
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]);
    if (Number.isFinite(v)) sum += v * v;
  }
  return Math.sqrt(sum);
}

/** L2-normalize a numeric vector to unit length without producing NaNs on zero vectors. */
export function l2Normalize(vec) {
  const n = vec?.length || 0;
  const out = new Float32Array(n);
  const norm = l2Norm(vec);
  if (norm === 0) return { vector: out, norm: 0 };
  for (let i = 0; i < n; i++) {
    const v = Number(vec[i]);
    out[i] = Number.isFinite(v) ? v / norm : 0;
  }
  return { vector: out, norm };
}

/** Compute cosine similarity between two equal-length vectors, clamped to [-1, 1]. */
export function cosineSimilarity(a, b) {
  if (!a || !b || a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const va = Number(a[i]);
    const vb = Number(b[i]);
    if (!Number.isFinite(va) || !Number.isFinite(vb)) continue;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  if (denom === 0) return 0;
  const cos = dot / denom;
  return Math.max(-1, Math.min(1, cos));
}

/** Build a symmetric N x N cosine similarity matrix with exact 1.0 diagonal. */
export function cosineMatrix(vectors) {
  const n = vectors?.length || 0;
  const mat = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    mat[i][i] = 1;
    for (let j = i + 1; j < n; j++) {
      const c = cosineSimilarity(vectors[i], vectors[j]);
      mat[i][j] = c;
      mat[j][i] = c;
    }
  }
  return mat;
}

/** Summarize a 256-d voiceprint vector for the Inside the Model inspector. */
export function summarizeVoiceprint(vec) {
  const n = vec?.length || 0;
  if (n === 0) {
    return {
      dim: 0,
      l2: 0,
      min: 0,
      max: 0,
      meanAbs: 0,
      nearZeroPct: 0,
      positivePct: 0,
      finiteCount: 0,
      topDims: [],
    };
  }
  let min = Infinity;
  let max = -Infinity;
  let sumAbs = 0;
  let nearZero = 0;
  let positive = 0;
  let finiteCount = 0;
  const indexed = [];
  for (let i = 0; i < n; i++) {
    const v = Number(vec[i]);
    if (!Number.isFinite(v)) continue;
    finiteCount += 1;
    if (v < min) min = v;
    if (v > max) max = v;
    const av = Math.abs(v);
    sumAbs += av;
    if (av < 0.01) nearZero += 1;
    if (v > 0) positive += 1;
    indexed.push({ index: i, value: v, abs: av });
  }
  indexed.sort((a, b) => b.abs - a.abs);
  return {
    dim: n,
    l2: l2Norm(vec),
    min: finiteCount ? min : 0,
    max: finiteCount ? max : 0,
    meanAbs: finiteCount ? sumAbs / finiteCount : 0,
    nearZeroPct: finiteCount ? (nearZero / finiteCount) * 100 : 0,
    positivePct: finiteCount ? (positive / finiteCount) * 100 : 0,
    finiteCount,
    topDims: indexed.slice(0, 8),
  };
}

/** Elementwise product and agreement diagnostics for comparing two unit voiceprints. */
export function barcodeDiff(vecA, vecB) {
  const n = Math.min(vecA?.length || 0, vecB?.length || 0);
  const products = new Float32Array(n);
  const absDiffs = new Float32Array(n);
  const rows = [];
  let sumProd = 0;
  let sameSign = 0;
  for (let i = 0; i < n; i++) {
    const a = Number(vecA[i]) || 0;
    const b = Number(vecB[i]) || 0;
    const prod = a * b;
    const diff = Math.abs(a - b);
    products[i] = prod;
    absDiffs[i] = diff;
    sumProd += prod;
    if ((a >= 0 && b >= 0) || (a < 0 && b < 0)) sameSign += 1;
    rows.push({ index: i, a, b, product: prod, absDiff: diff });
  }
  const byAgree = [...rows].sort((x, y) => y.product - x.product);
  const byDisagree = [...rows].sort((x, y) => x.product - y.product);
  return {
    dim: n,
    dot: sumProd,
    sameSignPct: n ? (sameSign / n) * 100 : 0,
    products,
    absDiffs,
    topAgree: byAgree.slice(0, 6),
    topDisagree: byDisagree.slice(0, 6),
  };
}

// ── 2. Verification Threshold, Centroid Enrollment & EER Logic ───────────────

/** Classify a cosine similarity score against an operating verification threshold. */
export function decideVerification(cosine, threshold = DEFAULT_THRESHOLD) {
  const cos = Number.isFinite(cosine) ? Math.max(-1, Math.min(1, cosine)) : 0;
  const thr = Number.isFinite(threshold) ? Math.max(-1, Math.min(1, threshold)) : DEFAULT_THRESHOLD;
  const margin = cos - thr;
  const match = cos >= thr;
  let confidenceBand = "non-match";
  let label = "Different speaker";
  if (cos >= thr + 0.14) {
    confidenceBand = "strong-match";
    label = "Strong same-speaker match";
  } else if (match) {
    confidenceBand = "match";
    label = "Same-speaker match";
  } else if (cos >= thr - 0.08) {
    confidenceBand = "borderline";
    label = "Borderline (below threshold)";
  }
  const scorePct = Math.round(((cos + 1) / 2) * 100);
  return {
    cosine: cos,
    threshold: thr,
    margin,
    match,
    confidenceBand,
    label,
    scorePct,
  };
}

/** Average and L2-normalize multiple enrollment embeddings into a single speaker centroid. */
export function computeCentroid(vectors) {
  if (!Array.isArray(vectors) || vectors.length === 0) {
    return { vector: new Float32Array(0), count: 0, intraMeanCosine: 0 };
  }
  const dim = vectors[0]?.length || 0;
  const acc = new Float64Array(dim);
  let valid = 0;
  for (const vec of vectors) {
    if (!vec || vec.length !== dim) continue;
    const { vector: unit, norm } = l2Normalize(vec);
    if (norm === 0) continue;
    for (let i = 0; i < dim; i++) acc[i] += unit[i];
    valid += 1;
  }
  if (valid === 0) {
    return { vector: new Float32Array(dim), count: 0, intraMeanCosine: 0 };
  }
  for (let i = 0; i < dim; i++) acc[i] /= valid;
  const { vector: centroid } = l2Normalize(acc);
  let intraSum = 0;
  let pairs = 0;
  for (let i = 0; i < vectors.length; i++) {
    for (let j = i + 1; j < vectors.length; j++) {
      intraSum += cosineSimilarity(vectors[i], vectors[j]);
      pairs += 1;
    }
  }
  return {
    vector: centroid,
    count: valid,
    intraMeanCosine: pairs > 0 ? intraSum / pairs : 1,
  };
}

/** Rank enrolled speaker centroids against a probe voiceprint. */
export function identifySpeaker(probeVec, profiles, threshold = DEFAULT_THRESHOLD) {
  if (!probeVec || !Array.isArray(profiles) || profiles.length === 0) {
    return { ranked: [], best: null, secondBest: null, separationMargin: 0, accepted: false };
  }
  const ranked = profiles
    .map((profile, idx) => {
      const cos = cosineSimilarity(probeVec, profile.centroid || profile.embedding);
      const decision = decideVerification(cos, threshold);
      return {
        id: profile.id ?? `spk-${idx + 1}`,
        label: profile.label ?? `Speaker ${idx + 1}`,
        utteranceCount: profile.utteranceCount ?? 1,
        cosine: cos,
        match: decision.match,
        margin: decision.margin,
        confidenceBand: decision.confidenceBand,
        rank: 0,
      };
    })
    .sort((a, b) => b.cosine - a.cosine);

  for (let i = 0; i < ranked.length; i++) ranked[i].rank = i + 1;
  const best = ranked[0] || null;
  const secondBest = ranked[1] || null;
  const separationMargin = best && secondBest ? best.cosine - secondBest.cosine : best ? best.cosine : 0;
  return {
    ranked,
    best,
    secondBest,
    separationMargin,
    accepted: Boolean(best && best.match),
  };
}

/** Estimate Equal Error Rate (EER) and optimal threshold from genuine vs impostor score sets. */
export function estimateEerSummary(sameScores, diffScores) {
  const genuine = (sameScores || []).filter(Number.isFinite);
  const impostor = (diffScores || []).filter(Number.isFinite);
  if (!genuine.length || !impostor.length) {
    return { eer: 0, threshold: DEFAULT_THRESHOLD, far: 0, frr: 0, separation: 0 };
  }
  const meanGen = genuine.reduce((a, b) => a + b, 0) / genuine.length;
  const meanImp = impostor.reduce((a, b) => a + b, 0) / impostor.length;
  let bestGap = Infinity;
  let bestThr = DEFAULT_THRESHOLD;
  let bestFar = 0;
  let bestFrr = 0;
  for (let step = 0; step <= 200; step++) {
    const t = -0.2 + (step / 200) * 1.2;
    const frr = genuine.filter((s) => s < t).length / genuine.length;
    const far = impostor.filter((s) => s >= t).length / impostor.length;
    const gap = Math.abs(far - frr);
    if (gap < bestGap || (gap === bestGap && Math.abs(t - (meanGen + meanImp) / 2) < Math.abs(bestThr - (meanGen + meanImp) / 2))) {
      bestGap = gap;
      bestThr = t;
      bestFar = far;
      bestFrr = frr;
    }
  }
  return {
    eer: (bestFar + bestFrr) / 2,
    threshold: Number(bestThr.toFixed(3)),
    far: bestFar,
    frr: bestFrr,
    separation: meanGen - meanImp,
  };
}

// ── 3. Agglomerative Speaker Clustering (Multi-model Diarization + WeSpeaker) ─

/**
 * Deterministic average-linkage agglomerative clustering of 256-d x-vectors.
 * Merges the closest cluster pair while their average pairwise cosine >= threshold
 * (or until cluster count <= maxClusters when forced). Assigns labels in first-appearance order.
 */
export function agglomerativeCluster(
  embeddings,
  { threshold = DEFAULT_CLUSTER_THRESHOLD, maxClusters = 8 } = {},
) {
  const n = embeddings?.length || 0;
  if (n === 0) {
    return {
      labels: [],
      clusterCount: 0,
      centroids: [],
      mergeHistory: [],
      intraClusterCosine: 0,
    };
  }
  const sim = cosineMatrix(embeddings);
  const clusters = Array.from({ length: n }, (_, i) => [i]);
  const mergeHistory = [];

  const avgLinkage = (a, b) => {
    let sum = 0;
    for (const i of a) {
      for (const j of b) sum += sim[i][j];
    }
    return sum / (a.length * b.length);
  };

  while (clusters.length > 1) {
    let bestI = -1;
    let bestJ = -1;
    let bestSim = -Infinity;
    for (let i = 0; i < clusters.length; i++) {
      for (let j = i + 1; j < clusters.length; j++) {
        const s = avgLinkage(clusters[i], clusters[j]);
        if (s > bestSim) {
          bestSim = s;
          bestI = i;
          bestJ = j;
        }
      }
    }
    const mustForceMerge = clusters.length > Math.max(1, maxClusters);
    if (bestSim < threshold && !mustForceMerge) break;
    const merged = [...clusters[bestI], ...clusters[bestJ]].sort((a, b) => a - b);
    mergeHistory.push({
      left: [...clusters[bestI]],
      right: [...clusters[bestJ]],
      cosine: bestSim,
      forced: bestSim < threshold,
    });
    clusters.splice(bestJ, 1);
    clusters[bestI] = merged;
  }

  // Canonicalize cluster ordering by earliest member index for stable Speaker A, B, C... labels.
  clusters.sort((a, b) => a[0] - b[0]);
  const labels = new Array(n).fill(0);
  const centroids = [];
  let intraSum = 0;
  let intraCount = 0;

  for (let c = 0; c < clusters.length; c++) {
    const members = clusters[c];
    const memberVecs = members.map((idx) => embeddings[idx]);
    const cent = computeCentroid(memberVecs);
    centroids.push(cent.vector);
    for (const idx of members) {
      labels[idx] = c;
      intraSum += cosineSimilarity(embeddings[idx], cent.vector);
      intraCount += 1;
    }
  }

  return {
    labels,
    clusterCount: clusters.length,
    centroids,
    mergeHistory,
    intraClusterCosine: intraCount ? intraSum / intraCount : 0,
  };
}

/**
 * Normalize PyAnnote diarization segments into clean turn windows ready for WeSpeaker embedding.
 * Drops ultra-short glitches (< minDurationSec) and merges adjacent fragments from the same
 * PyAnnote local id separated by <= maxGapSec.
 */
export function mergeDiarizationTurns(
  segments,
  { minDurationSec = 0.35, maxGapSec = 0.25, totalDurationSec = 0, sampleRate = SAMPLE_RATE } = {},
) {
  if (!Array.isArray(segments) || segments.length === 0) return [];
  const sorted = segments
    .filter((s) => Number.isFinite(s?.start) && Number.isFinite(s?.end) && s.end > s.start)
    .map((s) => ({
      pyannoteId: s.id ?? 0,
      start: Math.max(0, Number(s.start)),
      end: totalDurationSec > 0 ? Math.min(totalDurationSec, Number(s.end)) : Number(s.end),
      confidence: Number.isFinite(s.confidence) ? Number(s.confidence) : 1,
    }))
    .sort((a, b) => a.start - b.start || a.end - b.end);

  const merged = [];
  for (const seg of sorted) {
    const prev = merged[merged.length - 1];
    if (prev && prev.pyannoteId === seg.pyannoteId && seg.start - prev.end <= maxGapSec) {
      const prevDur = prev.end - prev.start;
      const segDur = seg.end - seg.start;
      prev.confidence = (prev.confidence * prevDur + seg.confidence * segDur) / Math.max(1e-6, prevDur + segDur);
      prev.end = Math.max(prev.end, seg.end);
    } else {
      merged.push({ ...seg });
    }
  }

  const kept = merged.filter((m) => m.end - m.start >= minDurationSec);
  const chosen = kept.length > 0 ? kept : merged;
  return chosen.map((turn, idx) => {
    const startSample = Math.max(0, Math.floor(turn.start * sampleRate));
    const endSample = Math.max(startSample + 1, Math.ceil(turn.end * sampleRate));
    return {
      turnIndex: idx,
      pyannoteId: turn.pyannoteId,
      start: turn.start,
      end: turn.end,
      durationSec: turn.end - turn.start,
      confidence: turn.confidence,
      startSample,
      endSample,
    };
  });
}

/** Combine PyAnnote turns + WeSpeaker 256-d embeddings into globally clustered speaker identities. */
export function buildClusteredTimeline(
  turns,
  embeddings,
  { threshold = DEFAULT_CLUSTER_THRESHOLD, maxClusters = 6 } = {},
) {
  const clustering = agglomerativeCluster(embeddings, { threshold, maxClusters });
  const alphabet = "ABCDEFGH";
  const labelFor = (idx) => `Speaker ${alphabet[idx] || idx + 1}`;

  const annotatedTurns = turns.map((t, i) => {
    const clusterId = clustering.labels[i] ?? 0;
    const centroid = clustering.centroids[clusterId];
    const centroidCosine = centroid ? cosineSimilarity(embeddings[i], centroid) : 1;
    return {
      ...t,
      clusterId,
      speakerLabel: labelFor(clusterId),
      centroidCosine,
    };
  });

  const speakerMap = new Map();
  for (const turn of annotatedTurns) {
    if (!speakerMap.has(turn.clusterId)) {
      speakerMap.set(turn.clusterId, {
        clusterId: turn.clusterId,
        speakerLabel: turn.speakerLabel,
        turnCount: 0,
        totalDurationSec: 0,
        meanCentroidCosine: 0,
        _cosSum: 0,
      });
    }
    const entry = speakerMap.get(turn.clusterId);
    entry.turnCount += 1;
    entry.totalDurationSec += turn.durationSec;
    entry._cosSum += turn.centroidCosine;
  }

  const speakers = [...speakerMap.values()]
    .sort((a, b) => a.clusterId - b.clusterId)
    .map((s) => ({
      clusterId: s.clusterId,
      speakerLabel: s.speakerLabel,
      turnCount: s.turnCount,
      totalDurationSec: s.totalDurationSec,
      meanCentroidCosine: s.turnCount ? s._cosSum / s.turnCount : 0,
    }));

  const centroidMatrix = cosineMatrix(clustering.centroids);
  let crossSum = 0;
  let crossCount = 0;
  for (let i = 0; i < centroidMatrix.length; i++) {
    for (let j = i + 1; j < centroidMatrix.length; j++) {
      crossSum += centroidMatrix[i][j];
      crossCount += 1;
    }
  }

  return {
    turns: annotatedTurns,
    speakers,
    clusterCount: clustering.clusterCount,
    centroids: clustering.centroids,
    centroidMatrix,
    intraClusterCosine: clustering.intraClusterCosine,
    meanCrossSpeakerCosine: crossCount ? crossSum / crossCount : null,
    mergeHistory: clustering.mergeHistory,
    threshold,
  };
}

// ── 4. Deterministic Pure-JS Audio Signals & DSP Disguises ───────────────────

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Linear mono resampler to target sample rate (16 kHz for WeSpeaker & PyAnnote). */
export function resampleLinear(samples, fromRate, toRate = SAMPLE_RATE) {
  if (!samples || !samples.length) return new Float32Array(0);
  if (!Number.isFinite(fromRate) || fromRate <= 0 || fromRate === toRate) {
    return samples instanceof Float32Array ? new Float32Array(samples) : Float32Array.from(samples);
  }
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLen);
  const last = samples.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = samples[Math.min(last, idx)];
    const s1 = samples[Math.min(last, idx + 1)];
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

/** Normalize peak amplitude safely to targetPeak (avoids clipping). */
export function normalizePeak(samples, targetPeak = 0.9) {
  const out = new Float32Array(samples.length);
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > peak) peak = a;
  }
  if (peak < 1e-7) return out;
  const gain = targetPeak / peak;
  for (let i = 0; i < samples.length; i++) out[i] = samples[i] * gain;
  return out;
}

/** Slice a 16 kHz waveform cleanly with 10 ms raised-cosine edge fades. */
export function sliceAudio(samples, startSec, endSec, sampleRate = SAMPLE_RATE) {
  const start = Math.max(0, Math.floor(startSec * sampleRate));
  const end = Math.min(samples.length, Math.max(start, Math.ceil(endSec * sampleRate)));
  const out = new Float32Array(end - start);
  out.set(samples.subarray(start, end));
  const fade = Math.min(Math.floor(sampleRate * 0.01), Math.floor(out.length / 4));
  for (let i = 0; i < fade; i++) {
    const w = 0.5 * (1 - Math.cos((Math.PI * i) / fade));
    out[i] *= w;
    out[out.length - 1 - i] *= w;
  }
  return out;
}

/** Compute compact audio diagnostics (duration, RMS dB, peak, zero-crossing rate). */
export function computeAudioStats(samples, sampleRate = SAMPLE_RATE) {
  const n = samples?.length || 0;
  if (n === 0) return { samples: 0, durationSec: 0, rmsDb: -Infinity, peak: 0, zeroCrossRate: 0 };
  let sumSq = 0;
  let peak = 0;
  let zcr = 0;
  for (let i = 0; i < n; i++) {
    const v = samples[i];
    sumSq += v * v;
    const av = Math.abs(v);
    if (av > peak) peak = av;
    if (i > 0 && ((samples[i - 1] >= 0 && v < 0) || (samples[i - 1] < 0 && v >= 0))) zcr += 1;
  }
  const rms = Math.sqrt(sumSq / n);
  return {
    samples: n,
    durationSec: n / sampleRate,
    rmsDb: rms > 1e-9 ? 20 * Math.log10(rms) : -96,
    peak,
    zeroCrossRate: n > 1 ? zcr / (n - 1) : 0,
  };
}

/** Pure-JS 440 Hz reference sine tone (non-speech contrast control). */
export function generateSineTone({ durationSec = 2.0, freqHz = 440, amplitude = 0.45, sampleRate = SAMPLE_RATE } = {}) {
  const len = Math.max(MIN_SAMPLES, Math.round(durationSec * sampleRate));
  const out = new Float32Array(len);
  const fade = Math.min(Math.floor(sampleRate * 0.02), Math.floor(len / 4));
  for (let i = 0; i < len; i++) {
    const t = i / sampleRate;
    let env = 1;
    if (i < fade) env = i / fade;
    else if (i > len - fade) env = (len - i) / fade;
    out[i] = Math.sin(2 * Math.PI * freqHz * t) * amplitude * env;
  }
  return out;
}

/** Deterministic formant-filtered glottal voice synthesizer (zero external audio files). */
export function generateFormantVoice({
  durationSec = 2.4,
  f0 = 128,
  formants = [660, 1120, 2450],
  bandwidths = [75, 110, 180],
  vibratoHz = 4.8,
  seed = 42,
  sampleRate = SAMPLE_RATE,
} = {}) {
  const len = Math.max(MIN_SAMPLES, Math.round(durationSec * sampleRate));
  const rand = mulberry32(seed);
  const excitation = new Float32Array(len);
  let phase = 0;
  for (let i = 0; i < len; i++) {
    const t = i / sampleRate;
    // Syllable rhythm + gentle prosodic pitch contour
    const syl = 0.55 + 0.45 * Math.sin(2 * Math.PI * 3.1 * t + seed * 0.3);
    const gate = syl > 0.22 ? Math.min(1, (syl - 0.22) * 2.2) : 0.04;
    const f = f0 * (1 + 0.09 * Math.sin(2 * Math.PI * 0.85 * t) + 0.018 * Math.sin(2 * Math.PI * vibratoHz * t));
    phase += f / sampleRate;
    if (phase >= 1) phase -= 1;
    // Soft sawtooth glottal pulse + slight aspiration
    const pulse = (2 * phase - 1) - 0.35 * Math.sin(2 * Math.PI * phase);
    const asp = (rand() * 2 - 1) * 0.08;
    excitation[i] = (pulse + asp) * gate;
  }

  // Parallel 2nd-order resonant formant filters
  const out = new Float32Array(len);
  for (let k = 0; k < formants.length; k++) {
    const fc = formants[k];
    const bw = bandwidths[k] || 100;
    const r = Math.exp((-Math.PI * bw) / sampleRate);
    const a1 = -2 * r * Math.cos((2 * Math.PI * fc) / sampleRate);
    const a2 = r * r;
    const gain = (1 - r) * (k === 0 ? 0.65 : k === 1 ? 0.45 : 0.25);
    let y1 = 0;
    let y2 = 0;
    for (let i = 0; i < len; i++) {
      const y = gain * excitation[i] - a1 * y1 - a2 * y2;
      y2 = y1;
      y1 = y;
      out[i] += y;
    }
  }
  return normalizePeak(out, 0.85);
}

/** Stitch multiple speaker clips with silence gaps into one multi-turn conversation buffer. */
export function stitchConversation(turns, { gapSec = 0.45, sampleRate = SAMPLE_RATE } = {}) {
  const gapSamples = Math.max(0, Math.round(gapSec * sampleRate));
  const leadSamples = Math.round(0.25 * sampleRate);
  let totalLen = leadSamples;
  for (let i = 0; i < turns.length; i++) {
    totalLen += turns[i].samples.length;
    totalLen += i < turns.length - 1 ? gapSamples : leadSamples;
  }
  const audio = new Float32Array(totalLen);
  const groundTruth = [];
  let cursor = leadSamples;
  for (let i = 0; i < turns.length; i++) {
    const seg = turns[i];
    const norm = normalizePeak(seg.samples, 0.85);
    audio.set(norm, cursor);
    const startSec = cursor / sampleRate;
    const endSec = (cursor + norm.length) / sampleRate;
    groundTruth.push({
      turnIndex: i,
      speakerKey: seg.speakerKey,
      speakerName: seg.speakerName,
      clipLabel: seg.clipLabel,
      startSec,
      endSec,
      durationSec: endSec - startSec,
    });
    cursor += norm.length + (i < turns.length - 1 ? gapSamples : leadSamples);
  }
  return {
    audio,
    sampleRate,
    durationSec: audio.length / sampleRate,
    groundTruth,
  };
}

// ── 5. Acoustic Perturbation / Disguise DSP (Wild Route) ─────────────────────

/** Simple 2nd-order biquad filter processor. */
function runBiquad(input, b0, b1, b2, a1, a2) {
  const out = new Float32Array(input.length);
  let x1 = 0;
  let x2 = 0;
  let y1 = 0;
  let y2 = 0;
  for (let i = 0; i < input.length; i++) {
    const x0 = input[i];
    const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
    out[i] = y0;
  }
  return out;
}

function makeHighPassCoeffs(fc, sampleRate, q = Math.SQRT1_2) {
  const w0 = (2 * Math.PI * fc) / sampleRate;
  const c = Math.cos(w0);
  const s = Math.sin(w0);
  const alpha = s / (2 * q);
  const a0 = 1 + alpha;
  return [(1 + c) / (2 * a0), -(1 + c) / a0, (1 + c) / (2 * a0), (-2 * c) / a0, (1 - alpha) / a0];
}

function makeLowPassCoeffs(fc, sampleRate, q = Math.SQRT1_2) {
  const w0 = (2 * Math.PI * fc) / sampleRate;
  const c = Math.cos(w0);
  const s = Math.sin(w0);
  const alpha = s / (2 * q);
  const a0 = 1 + alpha;
  return [(1 - c) / (2 * a0), (1 - c) / a0, (1 - c) / (2 * a0), (-2 * c) / a0, (1 - alpha) / a0];
}

/**
 * Duration-preserving granular OLA pitch shift (semitones in [-8, +8]).
 * Shifts fundamental pitch & harmonic spacing while keeping exact clip length.
 */
export function applyPitchShift(samples, semitones = 0, sampleRate = SAMPLE_RATE) {
  if (!samples || !samples.length || Math.abs(semitones) < 0.05) {
    return new Float32Array(samples || 0);
  }
  const factor = Math.pow(2, semitones / 12);
  const winLen = Math.round(sampleRate * 0.04); // 40 ms Hann grain
  const hopOut = Math.round(winLen / 4);
  const hopIn = Math.max(1, Math.round(hopOut / factor));

  // Stretch first, then resample back to original length
  const stretchedLen = Math.max(winLen, Math.round(samples.length * factor));
  const stretched = new Float32Array(stretchedLen);
  const weight = new Float32Array(stretchedLen);
  const hann = new Float32Array(winLen);
  for (let i = 0; i < winLen; i++) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (winLen - 1)));
  }

  let inPos = 0;
  let outPos = 0;
  while (outPos + winLen < stretchedLen && inPos + winLen < samples.length) {
    for (let i = 0; i < winLen; i++) {
      const w = hann[i];
      stretched[outPos + i] += samples[inPos + i] * w;
      weight[outPos + i] += w;
    }
    inPos += hopIn;
    outPos += hopOut;
  }
  for (let i = 0; i < stretchedLen; i++) {
    if (weight[i] > 1e-4) stretched[i] /= weight[i];
  }

  // Resample stretched buffer back to samples.length -> pitch shifted by `factor`
  const out = new Float32Array(samples.length);
  const scale = (stretchedLen - 1) / Math.max(1, samples.length - 1);
  for (let i = 0; i < samples.length; i++) {
    const pos = i * scale;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = stretched[Math.min(stretchedLen - 1, idx)];
    const s1 = stretched[Math.min(stretchedLen - 1, idx + 1)];
    out[i] = s0 + (s1 - s0) * frac;
  }
  return normalizePeak(out, 0.88);
}

/** Speed & formant warp by resampling (rate > 1 = faster/higher formants; rate < 1 = slower/deeper). */
export function applySpeedWarp(samples, rate = 1.0) {
  if (!samples || !samples.length || Math.abs(rate - 1) < 0.01) {
    return new Float32Array(samples || 0);
  }
  const safeRate = Math.max(0.6, Math.min(1.5, rate));
  const outLen = Math.max(MIN_SAMPLES, Math.round(samples.length / safeRate));
  const out = new Float32Array(outLen);
  const last = samples.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * safeRate;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = samples[Math.min(last, idx)];
    const s1 = samples[Math.min(last, idx + 1)];
    out[i] = s0 + (s1 - s0) * frac;
  }
  return normalizePeak(out, 0.88);
}

/** Narrowband PSTN telephone bandpass (300 Hz - 3,400 Hz) + mild codec companding. */
export function applyTelephoneBandpass(samples, sampleRate = SAMPLE_RATE) {
  if (!samples || !samples.length) return new Float32Array(0);
  let y = runBiquad(samples, ...makeHighPassCoeffs(320, sampleRate, 0.8));
  y = runBiquad(y, ...makeLowPassCoeffs(3200, sampleRate, 0.8));
  // Mild μ-law-style soft saturation
  for (let i = 0; i < y.length; i++) {
    y[i] = Math.tanh(y[i] * 2.2) / Math.tanh(2.2);
  }
  return normalizePeak(y, 0.86);
}

/** Inject deterministic pink-tilted cafeteria noise at an exact target SNR (dB). */
export function applyRoomNoise(samples, snrDb = 8, seed = 1337) {
  if (!samples || !samples.length) return new Float32Array(0);
  const rand = mulberry32(seed);
  const noise = new Float32Array(samples.length);
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  let sigSq = 0;
  let noiseSq = 0;
  for (let i = 0; i < samples.length; i++) {
    const white = rand() * 2 - 1;
    b0 = 0.997 * b0 + white * 0.029;
    b1 = 0.985 * b1 + white * 0.032;
    b2 = 0.950 * b2 + white * 0.048;
    const pink = b0 + b1 + b2 + white * 0.12;
    noise[i] = pink;
    sigSq += samples[i] * samples[i];
    noiseSq += pink * pink;
  }
  const sigRms = Math.sqrt(sigSq / samples.length);
  const noiseRms = Math.sqrt(noiseSq / samples.length);
  if (sigRms < 1e-7 || noiseRms < 1e-7) return new Float32Array(samples);
  const targetNoiseRms = sigRms / Math.pow(10, snrDb / 20);
  const scale = targetNoiseRms / noiseRms;
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    out[i] = samples[i] + noise[i] * scale;
  }
  return normalizePeak(out, 0.88);
}

/**
 * Simulate whispered speech: strips periodic glottal pitch by replacing vocal-fold
 * excitation with envelope-modulated high-pass breath noise mixed with high-passed formants.
 */
export function applyWhisperSim(samples, mix = 0.85, sampleRate = SAMPLE_RATE, seed = 9001) {
  if (!samples || !samples.length || mix <= 0.01) return new Float32Array(samples || 0);
  const rand = mulberry32(seed);
  // Extract smoothed short-time amplitude envelope (20 ms)
  const alpha = Math.exp(-1 / (sampleRate * 0.015));
  const env = new Float32Array(samples.length);
  let e = 0;
  for (let i = 0; i < samples.length; i++) {
    e = alpha * e + (1 - alpha) * Math.abs(samples[i]);
    env[i] = e;
  }
  const breath = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    breath[i] = (rand() * 2 - 1) * env[i] * 3.2;
  }
  const highBreath = runBiquad(breath, ...makeHighPassCoeffs(750, sampleRate, 0.7));
  const highVoice = runBiquad(samples, ...makeHighPassCoeffs(900, sampleRate, 0.7));
  const out = new Float32Array(samples.length);
  const m = Math.max(0, Math.min(1, mix));
  for (let i = 0; i < samples.length; i++) {
    const whispered = highBreath[i] * 0.75 + highVoice[i] * 0.35;
    out[i] = samples[i] * (1 - m) + whispered * m;
  }
  return normalizePeak(out, 0.86);
}

export const DISGUISE_PRESETS = Object.freeze([
  {
    id: "clean",
    label: "Clean (Original)",
    shortLabel: "Clean",
    params: { semitones: 0, speedRate: 1.0, telephone: false, snrDb: 40, whisperMix: 0 },
  },
  {
    id: "telephone",
    label: "Telephone (300–3400 Hz)",
    shortLabel: "Phone",
    params: { semitones: 0, speedRate: 1.0, telephone: true, snrDb: 40, whisperMix: 0 },
  },
  {
    id: "noise-6db",
    label: "Cafeteria Noise (6 dB SNR)",
    shortLabel: "Noise 6dB",
    params: { semitones: 0, speedRate: 1.0, telephone: false, snrDb: 6, whisperMix: 0 },
  },
  {
    id: "pitch-down-3",
    label: "Pitch −3 Semitones",
    shortLabel: "Pitch −3",
    params: { semitones: -3, speedRate: 1.0, telephone: false, snrDb: 40, whisperMix: 0 },
  },
  {
    id: "pitch-up-4",
    label: "Pitch +4 Semitones",
    shortLabel: "Pitch +4",
    params: { semitones: 4, speedRate: 1.0, telephone: false, snrDb: 40, whisperMix: 0 },
  },
  {
    id: "speed-deep",
    label: "Slow/Deep (0.82× Formant)",
    shortLabel: "0.82× Deep",
    params: { semitones: 0, speedRate: 0.82, telephone: false, snrDb: 40, whisperMix: 0 },
  },
  {
    id: "speed-fast",
    label: "Fast/High (1.22× Formant)",
    shortLabel: "1.22× High",
    params: { semitones: 0, speedRate: 1.22, telephone: false, snrDb: 40, whisperMix: 0 },
  },
  {
    id: "whisper",
    label: "Whisper Simulation",
    shortLabel: "Whisper",
    params: { semitones: 0, speedRate: 1.0, telephone: false, snrDb: 40, whisperMix: 0.85 },
  },
]);

/** Apply a chain of acoustic disguises deterministically and return samples + effect summary. */
export function applyDisguise(
  samples,
  { semitones = 0, speedRate = 1.0, telephone = false, snrDb = 40, whisperMix = 0, sampleRate = SAMPLE_RATE } = {},
) {
  let buf = new Float32Array(samples || 0);
  const effects = [];

  if (Math.abs(speedRate - 1) >= 0.01) {
    buf = applySpeedWarp(buf, speedRate);
    effects.push(`speed ${speedRate.toFixed(2)}×`);
  }
  if (Math.abs(semitones) >= 0.05) {
    buf = applyPitchShift(buf, semitones, sampleRate);
    effects.push(`pitch ${semitones > 0 ? "+" : ""}${semitones.toFixed(1)} st`);
  }
  if (whisperMix >= 0.05) {
    buf = applyWhisperSim(buf, whisperMix, sampleRate);
    effects.push(`whisper ${Math.round(whisperMix * 100)}%`);
  }
  if (telephone) {
    buf = applyTelephoneBandpass(buf, sampleRate);
    effects.push("telephone 300–3400 Hz");
  }
  if (Number.isFinite(snrDb) && snrDb < 35) {
    buf = applyRoomNoise(buf, snrDb);
    effects.push(`noise ${snrDb.toFixed(0)} dB SNR`);
  }

  return {
    samples: buf,
    appliedEffects: effects,
    description: effects.length ? effects.join(" · ") : "Clean unmodified audio",
  };
}

// ── 6. Formula-Safe RFC 4180 CSV & JSON Exporters ────────────────────────────

// Neutralize spreadsheet formula triggers even with leading spaces/tabs/CR/LF.
export const FORMULA_CELL_RE = /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/;

/** Escape one CSV cell per RFC 4180 while neutralizing Excel/Sheets formula injection. */
export function escapeCsvCell(value) {
  let str = value == null ? "" : String(value);
  if (FORMULA_CELL_RE.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Format an array of row objects into a formula-safe RFC 4180 CSV string with CRLF line endings. */
export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) && columns.length
    ? columns
    : rows.length
      ? Object.keys(rows[0])
      : [];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const row of rows || []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c])).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

/** Wrap export payloads with canonical WeSpeaker ResNet34-LM provenance metadata. */
export function formatExportJson(payload) {
  return `${JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE,
      architecture: ARCHITECTURE,
      task: TASK,
      embeddingDim: EMBEDDING_DIM,
      sampleRate: SAMPLE_RATE,
      dtype: WASM_DTYPE,
      sizeMB: WASM_SIZE_MB,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  )}\n`;
}
