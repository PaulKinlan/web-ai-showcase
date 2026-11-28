// Pure, testable core math, pre/post-processing, presets, metrics, and exporters for
// Mistral Timestral-5M (mistralai/Timestral-5M -> onnx-community/Timestral-5M-ONNX).
//
// Pre/post-processing ported faithfully from upstream reference/prep.ts (timestral a534bdb):
//   - Causal float64 Welford per-patch loc/scale (cast to float32 via Math.fround)
//   - Masked asinh((x - loc) / scale) normalization over fixed 512-step (16 x 32 patch) context
//   - Symmetric sign-flip ensembling: row 0 = +x, row 1 = -x -> average mirrored 21 quantiles
//   - sinh(z) * scale + loc denormalization, non-finite clamp, +/- 1e4 * scale cap, non-negative clip
//
// License disclosure for weights: Mistral Modified MIT License ($20M/month global consolidated
// revenue cap; attribution notice: 2026 - Mistral AI). Upstream code: Apache-2.0.

export const UPSTREAM_REPO = "mistralai/Timestral-5M";
export const MODEL_REPO = "onnx-community/Timestral-5M-ONNX";
export const MODEL_FILE = "onnx/model.onnx";
export const MODEL_SIZE_MB = 21.2;
export const LICENSE_NAME = "Mistral Modified MIT License";
export const LICENSE_ATTRIBUTION = "2026 - Mistral AI";
export const LICENSE_REVENUE_CAP = "$20 million/month global consolidated company revenue";

export const CONTEXT = 512;
export const PATCH = 32;
export const HORIZON = 32;
export const NP = CONTEXT / PATCH; // 16 context patches
export const TOKENS = NP + 1; // 16 context tokens + 1 forecast token = 17
export const NQ = 21;
export const MIN_SCALE = 1e-6;
export const EPS32 = 1.1920928955078125e-7;
export const CAP_K = 1e4;

export const QUANTILE_KNOTS = Object.freeze([
  0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
  0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99,
]);

export const QUANTILE_INDEX = Object.freeze({
  p01: 0,
  p05: 1,
  p10: 2,
  p25: 5,
  p50: 10,
  p75: 15,
  p90: 18,
  p95: 19,
  p99: 20,
});

const f32 = Math.fround;

// ── Exact Timestral causal Welford + asinh pre-processing & sinh sign-flip post-processing ──

/** Right-align up to 512 steps into a Float64Array left-padded with NaN. */
export function padContext(context) {
  const out = new Float64Array(CONTEXT);
  out.fill(Number.NaN);
  if (!context || !context.length) return out;
  const n = Math.min(context.length, CONTEXT);
  const startSrc = context.length - n;
  const startDst = CONTEXT - n;
  for (let i = 0; i < n; i++) {
    const raw = context[startSrc + i];
    const v = raw == null || raw === "" ? Number.NaN : Number(raw);
    out[startDst + i] = Number.isFinite(v) ? v : Number.NaN;
  }
  return out;
}

/**
 * Compute causal per-patch loc/scale via float64 Welford (cast to float32) and write
 * asinh((x - loc) / scale) into `out` starting at `offset`. Mirrors reference/prep.ts exactly.
 */
function scaleRow(x, obs, out, offset, recordPatches = false) {
  const locs = new Float64Array(CONTEXT);
  const scales = new Float64Array(CONTEXT);
  let cumW = 0;
  let cumX = 0;
  let m2 = 0;
  let prev = 0;

  for (let t = 0; t < CONTEXT; t++) {
    const w = obs[t] ? 1 : 0;
    const v = obs[t] ? x[t] : 0;
    cumW += w;
    cumX += w * v;
    const den = Math.max(cumW, 1);
    const mean = cumX / den;
    m2 += (v - prev) * (v - mean) * w;
    const variance = m2 / Math.max(den - 1, 1);
    locs[t] = f32(mean);
    scales[t] = f32(Math.max(Math.sqrt(variance), MIN_SCALE));
    prev = mean;
  }

  const patchStats = recordPatches ? [] : null;
  for (let p = 0; p < NP; p++) {
    const end = p * PATCH + PATCH - 1;
    const loc = locs[end];
    const sc = Math.max(scales[end], EPS32);
    let obsCount = 0;
    for (let k = 0; k < PATCH; k++) {
      const t = p * PATCH + k;
      if (obs[t]) {
        obsCount++;
        out[offset + t] = f32(Math.asinh(f32(f32(f32(x[t]) - loc) / sc)));
      } else {
        out[offset + t] = 0;
      }
    }
    if (patchStats) {
      patchStats.push({
        patch: p,
        startStep: p * PATCH,
        endStep: end,
        loc,
        scale: scales[end],
        observedCount: obsCount,
        missingCount: PATCH - obsCount,
      });
    }
  }
  return { loc: locs[CONTEXT - 1], scale: scales[CONTEXT - 1], patchStats };
}

/**
 * Prepare the exact 5 ONNX input tensors for Timestral-5M (R=2 symmetric sign-flip batch):
 *   scaled [2, 512] float32, missing [2, 512] float32, timeMask [2, 1, 17, 17] bool (Uint8Array),
 *   variateMask [17, 1, 2, 2] bool (Uint8Array), positions [2, 17] int64 (BigInt64Array).
 */
export function prepareRows(context) {
  const x = padContext(context);
  const obs = Array.from(x, (v) => Number.isFinite(v));
  const scaled = new Float32Array(2 * CONTEXT);
  const missing = new Float32Array(2 * CONTEXT);
  const loc = [0, 0];
  const scale = [0, 0];
  const ctxMin = [0, 0];
  const ctxMax = [0, 0];
  let any = false;
  let nonneg = true;
  let observedTotal = 0;
  let patchStats = [];

  for (let r = 0; r < 2; r++) {
    const row = Float64Array.from(x, (v) => (Number.isFinite(v) ? (r === 0 ? f32(v) : -f32(v)) : 0));
    const s = scaleRow(row, obs, scaled, r * CONTEXT, r === 0);
    loc[r] = s.loc;
    scale[r] = s.scale;
    if (r === 0 && s.patchStats) patchStats = s.patchStats;

    let lo = Infinity;
    let hi = -Infinity;
    for (let t = 0; t < CONTEXT; t++) {
      missing[r * CONTEXT + t] = obs[t] ? 0 : 1;
      if (!obs[t]) continue;
      lo = Math.min(lo, row[t]);
      hi = Math.max(hi, row[t]);
      if (r === 0) {
        any = true;
        observedTotal++;
        if (row[t] < 0) nonneg = false;
      }
    }
    ctxMin[r] = Number.isFinite(lo) ? lo : 0;
    ctxMax[r] = Number.isFinite(hi) ? hi : 0;
  }

  const obsPatch = Array.from({ length: NP }, (_, p) =>
    obs.slice(p * PATCH, (p + 1) * PATCH).some(Boolean),
  );
  let started = false;
  const keyValid = obsPatch.map((o) => (started = started || o));
  const firstObsIdx = obsPatch.indexOf(true);
  const firstObs = firstObsIdx >= 0 ? firstObsIdx : 0;

  for (let p = 0; p < NP; p++) {
    if (patchStats[p]) {
      patchStats[p].hasObserved = obsPatch[p];
      patchStats[p].keyValid = keyValid[p];
      patchStats[p].position = p - firstObs;
    }
  }

  const timeMask = new Uint8Array(2 * TOKENS * TOKENS);
  const positions = new BigInt64Array(2 * TOKENS);
  for (let r = 0; r < 2; r++) {
    for (let q = 0; q < TOKENS; q++) {
      positions[r * TOKENS + q] = BigInt(q - firstObs);
      for (let k = 0; k < TOKENS; k++) {
        let v;
        if (q < NP && k < NP) v = (k <= q && keyValid[k]) || q === k;
        else if (q < NP) v = false;
        else if (k < NP) v = keyValid[k];
        else v = true;
        timeMask[(r * TOKENS + q) * TOKENS + k] = v ? 1 : 0;
      }
    }
  }

  const variateMask = new Uint8Array(TOKENS * 4);
  for (let s = 0; s < TOKENS; s++) {
    variateMask.set([1, 0, 0, 1], s * 4);
  }

  return {
    scaled,
    missing,
    timeMask,
    variateMask,
    positions,
    loc,
    scale,
    ctxMin,
    ctxMax,
    nonnegative: any && nonneg,
    observedCount: observedTotal,
    missingCount: CONTEXT - observedTotal,
    validPatchCount: keyValid.filter(Boolean).length,
    firstObservedPatch: firstObs,
    patchStats,
  };
}

/** Clamp +Inf / -Inf along the 21-quantile axis to the largest/smallest finite knot (or 0). */
function clampNonfinite(v, offset) {
  let lo = Infinity;
  let hi = -Infinity;
  for (let j = 0; j < NQ; j++) {
    const x = v[offset + j];
    if (Number.isFinite(x)) {
      lo = Math.min(lo, x);
      hi = Math.max(hi, x);
    }
  }
  for (let j = 0; j < NQ; j++) {
    const x = v[offset + j];
    if (x === Infinity) v[offset + j] = Number.isFinite(hi) ? hi : 0;
    else if (x === -Infinity) v[offset + j] = Number.isFinite(lo) ? lo : 0;
  }
}

/**
 * Denormalize raw ONNX `preds [2, 32, 21]` back to original data scale with symmetric
 * sign-flip averaging and optional non-negative clipping. Matches reference/prep.ts exactly.
 */
export function finishForecastDetailed(preds, prepared, { symmetric = true, clipNonnegative = true } = {}) {
  const rows = [0, 1].map((r) => {
    const out = new Float64Array(HORIZON * NQ);
    const cap = prepared.scale[r] * CAP_K;
    for (let h = 0; h < HORIZON; h++) {
      for (let j = 0; j < NQ; j++) {
        const z = preds[(r * HORIZON + h) * NQ + j];
        if (Number.isNaN(z)) {
          throw new Error("Forecast produced NaN values; the input series is degenerate.");
        }
        out[h * NQ + j] = f32(f32(Math.sinh(z)) * prepared.scale[r] + prepared.loc[r]);
      }
      clampNonfinite(out, h * NQ);
      for (let j = 0; j < NQ; j++) {
        const v = out[h * NQ + j];
        out[h * NQ + j] = Math.min(Math.max(v, prepared.ctxMin[r] - cap), prepared.ctxMax[r] + cap);
      }
    }
    return out;
  });

  const posQuantiles = new Float64Array(HORIZON * NQ);
  const negQuantiles = new Float64Array(HORIZON * NQ);
  const quantiles = new Float64Array(HORIZON * NQ);
  const applyClip = Boolean(prepared.nonnegative && clipNonnegative);

  let sumAbsMedianDiff = 0;
  let maxAbsMedianDiff = 0;
  let sumPosWidth80 = 0;
  let sumSymWidth80 = 0;

  for (let h = 0; h < HORIZON; h++) {
    for (let j = 0; j < NQ; j++) {
      let posV = rows[0][h * NQ + j];
      let negV = -rows[1][h * NQ + (NQ - 1 - j)];
      let symV = 0.5 * (posV + negV);
      if (applyClip) {
        posV = Math.max(posV, 0);
        negV = Math.max(negV, 0);
        symV = Math.max(symV, 0);
      }
      posQuantiles[h * NQ + j] = posV;
      negQuantiles[h * NQ + j] = negV;
      quantiles[h * NQ + j] = symmetric ? symV : posV;
    }
    const diff50 = Math.abs(posQuantiles[h * NQ + QUANTILE_INDEX.p50] - negQuantiles[h * NQ + QUANTILE_INDEX.p50]);
    sumAbsMedianDiff += diff50;
    if (diff50 > maxAbsMedianDiff) maxAbsMedianDiff = diff50;
    sumPosWidth80 += posQuantiles[h * NQ + QUANTILE_INDEX.p90] - posQuantiles[h * NQ + QUANTILE_INDEX.p10];
    sumSymWidth80 += quantiles[h * NQ + QUANTILE_INDEX.p90] - quantiles[h * NQ + QUANTILE_INDEX.p10];
  }

  return {
    quantiles,
    posQuantiles,
    negQuantiles,
    signFlipDivergence: {
      meanAbsMedianDiff: sumAbsMedianDiff / HORIZON,
      maxAbsMedianDiff,
      meanPosWidth80: sumPosWidth80 / HORIZON,
      meanSymWidth80: sumSymWidth80 / HORIZON,
    },
  };
}

/** Exact compatibility wrapper returning the Float64Array(32 * 21) quantile table. */
export function finishForecast(preds, prepared, opts = {}) {
  return finishForecastDetailed(preds, prepared, opts).quantiles;
}

// ── Horizon summaries, backtest evaluation, anomaly detection, and game scoring ──

export function extractHorizonSummary(quantiles, { horizon = HORIZON } = {}) {
  const H = Math.max(1, Math.min(HORIZON, Math.round(Number(horizon) || HORIZON)));
  const steps = [];
  let nanCount = 0;
  let sumW50 = 0;
  let sumW80 = 0;
  let sumW95 = 0;

  for (let h = 0; h < H; h++) {
    const base = h * NQ;
    const allQuantiles = [];
    for (let j = 0; j < NQ; j++) {
      const val = quantiles[base + j];
      if (!Number.isFinite(val)) nanCount++;
      allQuantiles.push(val);
    }
    const p01 = quantiles[base + QUANTILE_INDEX.p01];
    const p05 = quantiles[base + QUANTILE_INDEX.p05];
    const p10 = quantiles[base + QUANTILE_INDEX.p10];
    const p25 = quantiles[base + QUANTILE_INDEX.p25];
    const p50 = quantiles[base + QUANTILE_INDEX.p50];
    const p75 = quantiles[base + QUANTILE_INDEX.p75];
    const p90 = quantiles[base + QUANTILE_INDEX.p90];
    const p95 = quantiles[base + QUANTILE_INDEX.p95];
    const p99 = quantiles[base + QUANTILE_INDEX.p99];
    const width50 = Math.max(0, p75 - p25);
    const width80 = Math.max(0, p90 - p10);
    const width95 = Math.max(0, p95 - p05);
    sumW50 += width50;
    sumW80 += width80;
    sumW95 += width95;
    steps.push({
      step: h + 1,
      p01, p05, p10, p25, p50, p75, p90, p95, p99,
      width50,
      width80,
      width95,
      allQuantiles,
    });
  }

  const first = steps[0];
  const last = steps[steps.length - 1];
  const delta = last.p50 - first.p50;
  const pctChange = Math.abs(first.p50) > 1e-6 ? (delta / Math.abs(first.p50)) * 100 : 0;
  const widthGrowthRatio = first.width80 > 1e-6 ? last.width80 / first.width80 : 1;

  return {
    horizon: H,
    steps,
    startMedian: first.p50,
    endMedian: last.p50,
    delta,
    pctChange,
    meanWidth50: sumW50 / H,
    meanWidth80: sumW80 / H,
    meanWidth95: sumW95 / H,
    widthGrowthRatio,
    nanCount,
  };
}

/**
 * Evaluate quantile forecast against held-out ground truth:
 *   MAE, RMSE, MAPE, 21-knot CRPS pinball approximation, empirical 50%/80%/95% coverage,
 *   and naive persistence baseline comparison.
 */
export function evaluateBacktest(actual, quantiles, lastContextValue = null) {
  if (!actual || !actual.length || !quantiles || quantiles.length < NQ) return null;
  const H = Math.min(actual.length, HORIZON);
  let n = 0;
  let absErr = 0;
  let sqErr = 0;
  let apeSum = 0;
  let apeCount = 0;
  let crpsSum = 0;
  let in50 = 0;
  let in80 = 0;
  let in95 = 0;
  let naiveAbsErr = 0;
  const hasNaive = Number.isFinite(lastContextValue);

  for (let h = 0; h < H; h++) {
    const y = Number(actual[h]);
    if (!Number.isFinite(y)) continue;
    n++;
    const base = h * NQ;
    const p50 = quantiles[base + QUANTILE_INDEX.p50];
    const err = y - p50;
    absErr += Math.abs(err);
    sqErr += err * err;
    if (Math.abs(y) > 1e-6) {
      apeSum += Math.abs(err) / Math.abs(y);
      apeCount++;
    }
    if (hasNaive) {
      naiveAbsErr += Math.abs(y - lastContextValue);
    }

    if (y >= quantiles[base + QUANTILE_INDEX.p25] && y <= quantiles[base + QUANTILE_INDEX.p75]) in50++;
    if (y >= quantiles[base + QUANTILE_INDEX.p10] && y <= quantiles[base + QUANTILE_INDEX.p90]) in80++;
    if (y >= quantiles[base + QUANTILE_INDEX.p05] && y <= quantiles[base + QUANTILE_INDEX.p95]) in95++;

    let stepPinball = 0;
    for (let j = 0; j < NQ; j++) {
      const tau = QUANTILE_KNOTS[j];
      const diff = y - quantiles[base + j];
      stepPinball += diff >= 0 ? tau * diff : (tau - 1) * diff;
    }
    crpsSum += (2 * stepPinball) / NQ;
  }

  if (n === 0) return null;
  const mae = absErr / n;
  const rmse = Math.sqrt(sqErr / n);
  const mape = apeCount > 0 ? (apeSum / apeCount) * 100 : null;
  const crps = crpsSum / n;
  const naiveMae = hasNaive ? naiveAbsErr / n : null;
  const skillMultiplier = naiveMae != null && mae > 1e-9 ? naiveMae / mae : null;
  const skillPct = naiveMae != null && naiveMae > 1e-9 ? (1 - mae / naiveMae) * 100 : null;

  return {
    evaluatedSteps: n,
    mae,
    rmse,
    mape,
    crps,
    coverage50: in50 / n,
    coverage80: in80 / n,
    coverage95: in95 / n,
    naiveMae,
    skillMultiplier,
    skillPct,
  };
}

/**
 * Detect actuals that breach Timestral's 80% ([p10, p90]) or 95% ([p05, p95]) prediction bands,
 * scoring each step with a robust quantile z-score (p90 - p10) / 2.5631.
 */
export function detectQuantileAnomalies(actual, quantiles) {
  if (!actual || !actual.length || !quantiles || quantiles.length < NQ) {
    return { breaches80: 0, breaches95: 0, maxAbsZ: 0, anomalies: [] };
  }
  const H = Math.min(actual.length, HORIZON);
  let breaches80 = 0;
  let breaches95 = 0;
  let maxAbsZ = 0;
  const anomalies = [];

  for (let h = 0; h < H; h++) {
    const y = Number(actual[h]);
    if (!Number.isFinite(y)) continue;
    const base = h * NQ;
    const p05 = quantiles[base + QUANTILE_INDEX.p05];
    const p10 = quantiles[base + QUANTILE_INDEX.p10];
    const p50 = quantiles[base + QUANTILE_INDEX.p50];
    const p90 = quantiles[base + QUANTILE_INDEX.p90];
    const p95 = quantiles[base + QUANTILE_INDEX.p95];
    const sigma = Math.max((p90 - p10) / 2.563103131, 1e-6);
    const zScore = (y - p50) / sigma;
    if (Math.abs(zScore) > maxAbsZ) maxAbsZ = Math.abs(zScore);

    const out95 = y < p05 || y > p95;
    const out80 = y < p10 || y > p90;
    if (out80) breaches80++;
    if (out95) breaches95++;

    if (out80 || out95) {
      const direction = y > p50 ? "high" : "low";
      const bandEdge = out95 ? (y > p95 ? p95 : p05) : (y > p90 ? p90 : p10);
      anomalies.push({
        step: h + 1,
        actual: y,
        p50,
        p10,
        p90,
        p05,
        p95,
        zScore,
        severity: out95 ? "critical-95" : "warning-80",
        direction,
        excess: y - bandEdge,
      });
    }
  }

  return { breaches80, breaches95, maxAbsZ, anomalies };
}

/**
 * Score the "Outsmart the Forecaster" live drawing game by measuring how many of the player's
 * drawn future points escape Timestral-5M's 80% ([p10, p90]) and 95% ([p05, p95]) prediction bands.
 */
export function scoreUnpredictabilityGame(drawnFuture, quantiles) {
  if (!drawnFuture || !drawnFuture.length || !quantiles || quantiles.length < NQ) {
    return {
      steps: 0,
      escaped80: 0,
      escaped95: 0,
      escapeRate80: 0,
      escapeRate95: 0,
      meanSurprise: 0,
      score: 0,
      rank: "Ready",
    };
  }
  const H = Math.min(drawnFuture.length, HORIZON);
  let count = 0;
  let escaped80 = 0;
  let escaped95 = 0;
  let surpriseSum = 0;

  for (let h = 0; h < H; h++) {
    const y = Number(drawnFuture[h]);
    if (!Number.isFinite(y)) continue;
    count++;
    const base = h * NQ;
    const p05 = quantiles[base + QUANTILE_INDEX.p05];
    const p10 = quantiles[base + QUANTILE_INDEX.p10];
    const p50 = quantiles[base + QUANTILE_INDEX.p50];
    const p90 = quantiles[base + QUANTILE_INDEX.p90];
    const p95 = quantiles[base + QUANTILE_INDEX.p95];
    const half80 = Math.max((p90 - p10) * 0.5, 1e-4);
    const surprise = Math.abs(y - p50) / half80;
    surpriseSum += Math.min(surprise, 8);
    if (y < p10 || y > p90) escaped80++;
    if (y < p05 || y > p95) escaped95++;
  }

  if (count === 0) {
    return { steps: 0, escaped80: 0, escaped95: 0, escapeRate80: 0, escapeRate95: 0, meanSurprise: 0, score: 0, rank: "Ready" };
  }

  const escapeRate80 = escaped80 / count;
  const escapeRate95 = escaped95 / count;
  const meanSurprise = surpriseSum / count;
  // Calibrated 0..100 unpredictability score: 20% escape is expected baseline; >75% escape is elite
  const raw = escapeRate80 * 60 + escapeRate95 * 25 + Math.min(meanSurprise / 3, 1) * 15;
  const score = Math.round(Math.max(0, Math.min(100, raw)));
  let rank = "Clockwork";
  if (score >= 82) rank = "Uncatchable";
  else if (score >= 65) rank = "Elusive";
  else if (score >= 45) rank = "Cagey";
  else if (score >= 25) rank = "Readable";

  return {
    steps: count,
    escaped80,
    escaped95,
    escapeRate80,
    escapeRate95,
    meanSurprise,
    score,
    rank,
  };
}

/**
 * Assemble a strictly factual, live-telemetry text brief from Stage 1 Timestral-5M outputs for
 * Stage 2 DeBERTa-v3 Zero-Shot NLI risk posture classification on multi-model/.
 */
export function buildExecutiveTelemetryBrief({
  presetLabel = "KPI Series",
  unit = "units",
  context = [],
  summary,
  anomalyInfo = null,
  backtest = null,
} = {}) {
  const finiteCtx = Array.from(context || []).filter(Number.isFinite);
  const lastObs = finiteCtx.length ? finiteCtx[finiteCtx.length - 1] : 0;
  const meanObs = finiteCtx.length
    ? finiteCtx.reduce((a, b) => a + b, 0) / finiteCtx.length
    : 0;
  const s = summary;
  if (!s) return `Time series "${presetLabel}" awaiting Timestral-5M forecast.`;

  const endVsLast = lastObs !== 0 ? ((s.endMedian - lastObs) / Math.abs(lastObs)) * 100 : 0;
  const peakStep = s.steps.reduce((best, cur) => (cur.p50 > best.p50 ? cur : best), s.steps[0]);
  const troughStep = s.steps.reduce((best, cur) => (cur.p50 < best.p50 ? cur : best), s.steps[0]);
  const relSpread = Math.abs(meanObs) > 1e-6 ? (s.meanWidth80 / Math.abs(meanObs)) * 100 : 0;

  let trendPhrase = "remains steady within historical range";
  if (endVsLast >= 12) trendPhrase = `surges upward by +${endVsLast.toFixed(1)}%, threatening capacity limits`;
  else if (endVsLast >= 4) trendPhrase = `trends upward by +${endVsLast.toFixed(1)}%`;
  else if (endVsLast <= -12) trendPhrase = `contracts sharply by ${endVsLast.toFixed(1)}%, signaling sustained decline`;
  else if (endVsLast <= -4) trendPhrase = `drifts downward by ${endVsLast.toFixed(1)}%`;

  const uncPhrase =
    s.widthGrowthRatio >= 1.8 || relSpread >= 35
      ? `Forecast uncertainty widens ${s.widthGrowthRatio.toFixed(1)}x across the horizon (mean 80% fan ${relSpread.toFixed(1)}% of baseline), indicating volatile regime risk.`
      : `Forecast uncertainty remains well-contained (80% fan averages ${relSpread.toFixed(1)}% of baseline, ${s.widthGrowthRatio.toFixed(1)}x widening).`;

  let anomPhrase = "No quantile-band breach anomalies detected in the evaluation window.";
  if (anomalyInfo && anomalyInfo.breaches95 > 0) {
    anomPhrase = `Detected ${anomalyInfo.breaches95} critical 95%-band shock breaches and ${anomalyInfo.breaches80} 80%-band breaches (peak |z| = ${anomalyInfo.maxAbsZ.toFixed(2)}), requiring immediate incident review.`;
  } else if (anomalyInfo && anomalyInfo.breaches80 > 0) {
    anomPhrase = `Detected ${anomalyInfo.breaches80} mild 80%-band excursions (peak |z| = ${anomalyInfo.maxAbsZ.toFixed(2)}) with zero 95% critical breaches.`;
  }

  const btPhrase = backtest
    ? ` Holdout backtest achieved MAE ${backtest.mae.toFixed(2)} ${unit} (${backtest.skillMultiplier ? backtest.skillMultiplier.toFixed(1) + "x better than naive persistence" : "calibrated"}, ${(backtest.coverage80 * 100).toFixed(0)}% empirical 80%-interval coverage).`
    : "";

  return (
    `Metric "${presetLabel}" (${unit}): latest observed value is ${lastObs.toFixed(1)} ${unit}. ` +
    `Over the next ${s.horizon} steps, Timestral-5M median forecast ${trendPhrase}, ` +
    `ranging from trough ${troughStep.p50.toFixed(1)} (step +${troughStep.step}) to peak ${peakStep.p50.toFixed(1)} (step +${peakStep.step}) ` +
    `and ending at ${s.endMedian.toFixed(1)} ${unit}. ${uncPhrase} ${anomPhrase}${btPhrase}`
  );
}

// ── Deterministic realistic time-series presets & missing-data mask generator ──

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildGridEnergy() {
  const rng = mulberry32(101);
  const total = 288; // 256 context + 32 holdout (12 days hourly)
  const values = [];
  for (let t = 0; t < total; t++) {
    const diurnal = 18 * Math.sin((2 * Math.PI * (t - 6)) / 24);
    const harmonic = 6.5 * Math.sin((4 * Math.PI * (t - 4)) / 24);
    const trend = 0.08 * t;
    const noise = (rng() - 0.5) * 1.4;
    values.push(Number((110 + trend + diurnal + harmonic + noise).toFixed(2)));
  }
  return {
    id: "grid-energy",
    title: "Grid Energy Demand",
    subtitle: "24h diurnal cycle · MW",
    unit: "MW",
    cadence: "hourly",
    description: "Regional electrical load over 12 days with strong 24-hour morning/evening dual peaks and steady seasonal load growth.",
    context: values.slice(0, 256),
    truth: values.slice(256, 288),
  };
}

function buildWebTrafficLaunch() {
  const rng = mulberry32(202);
  const total = 288;
  const values = [];
  for (let t = 0; t < total; t++) {
    const daily = 140 * Math.sin((2 * Math.PI * (t - 8)) / 24);
    const growth = 0.75 * t;
    const launchBoost = t >= 196 ? 195 * (1 - Math.exp(-(t - 196) / 14)) : 0;
    // Inject a genuine viral traffic shock in the holdout window (steps +11..+17) so anomaly detection fires honestly
    const holdoutSpike = t >= 266 && t <= 272 ? 210 * Math.sin((Math.PI * (t - 265)) / 8) : 0;
    const noise = (rng() - 0.5) * 18;
    values.push(Number(Math.max(40, 420 + growth + daily + launchBoost + holdoutSpike + noise).toFixed(1)));
  }
  return {
    id: "web-traffic",
    title: "Web Traffic + Launch Spike",
    subtitle: "Diurnal surge & shock · req/s",
    unit: "req/s",
    cadence: "hourly",
    description: "API request volume showing daily user waves, a sustained product-launch step-up, plus an unpredicted viral surge in the holdout window.",
    context: values.slice(0, 256),
    truth: values.slice(256, 288),
  };
}

function buildRetailWeekly() {
  const rng = mulberry32(303);
  const total = 224; // 192 context + 32 holdout (daily)
  const values = [];
  for (let t = 0; t < total; t++) {
    const dow = t % 7;
    const weekendLift = dow === 5 ? 95 : dow === 6 ? 120 : dow === 0 ? -35 : 0;
    const wave = 24 * Math.sin((2 * Math.PI * t) / 7);
    const ramp = 0.65 * t;
    const noise = (rng() - 0.5) * 12;
    values.push(Number(Math.max(50, 260 + ramp + weekendLift + wave + noise).toFixed(1)));
  }
  return {
    id: "retail-weekly",
    title: "Retail Weekly Seasonality",
    subtitle: "7-day weekend peaks · orders/d",
    unit: "orders/d",
    cadence: "daily",
    description: "E-commerce order cadence with crisp Friday–Saturday peaks, Monday troughs, and steady quarter-over-quarter growth.",
    context: values.slice(0, 192),
    truth: values.slice(192, 224),
  };
}

function buildSensorThermalDrift() {
  const rng = mulberry32(404);
  const total = 256; // 224 context + 32 holdout (15-min telemetry)
  const values = [];
  for (let t = 0; t < total; t++) {
    const cycle = 3.2 * Math.sin((2 * Math.PI * t) / 16);
    const drift = 0.055 * t;
    // Genuine cooling-fault thermal excursion in holdout steps +18..+32
    const fault = t >= 242 ? 1.15 * (t - 241) : 0;
    const noise = (rng() - 0.5) * 0.45;
    values.push(Number((42 + drift + cycle + fault + noise).toFixed(2)));
  }
  return {
    id: "sensor-thermal",
    title: "Sensor Thermal Drift",
    subtitle: "HVAC cycle + fault · °C",
    unit: "°C",
    cadence: "15-min",
    description: "Data-center rack inlet temperature with 4-hour chiller cycles, gradual upward drift, and an overheating fault in the evaluation horizon.",
    context: values.slice(0, 224),
    truth: values.slice(224, 256),
  };
}

function buildMissingDataGap() {
  const rng = mulberry32(505);
  const total = 256; // 224 context + 32 holdout
  const full = [];
  for (let t = 0; t < total; t++) {
    const seasonal = 32 * Math.sin((2 * Math.PI * t) / 24) + 12 * Math.cos((2 * Math.PI * t) / 12);
    const level = 150 + 0.12 * t + seasonal + (rng() - 0.5) * 3.0;
    full.push(Number(level.toFixed(2)));
  }
  const ctx = full.slice(0, 224);
  // Contiguous 18-step telemetry outage + scattered NaN sensor drops
  for (let t = 132; t < 150; t++) ctx[t] = Number.NaN;
  for (let t = 20; t < 216; t += 19) ctx[t] = Number.NaN;

  return {
    id: "missing-gap",
    title: "Missing-Data Gap Recovery",
    subtitle: "12% NaN telemetry outages · kWh",
    unit: "kWh",
    cadence: "hourly",
    description: "Smart-meter energy series with an 18-hour telemetry blackout and scattered sensor dropouts — handled natively via Timestral's missing mask.",
    context: ctx,
    truth: full.slice(224, 256),
  };
}

export const SIGNAL_PRESETS = Object.freeze([
  buildGridEnergy(),
  buildWebTrafficLaunch(),
  buildRetailWeekly(),
  buildSensorThermalDrift(),
  buildMissingDataGap(),
]);

export function getPresetById(id) {
  return SIGNAL_PRESETS.find((p) => p.id === id) || SIGNAL_PRESETS[0];
}

/**
 * Apply controlled missing-value (NaN) dropout masks to a context array without mutating the input.
 * Always preserves at least 1 finite observation so Welford stats remain well-defined.
 */
export function applyMissingDropout(series, mode = "none", seed = 1337) {
  const out = Array.from(series || [], (raw) => {
    const v = raw == null || raw === "" ? Number.NaN : Number(raw);
    return Number.isFinite(v) ? v : Number.NaN;
  });
  if (!out.length || mode === "none") return out;
  const rng = mulberry32(seed);
  const n = out.length;

  if (mode === "random-15" || mode === "random-30") {
    const rate = mode === "random-30" ? 0.3 : 0.15;
    for (let i = 0; i < n; i++) {
      if (rng() < rate) out[i] = Number.NaN;
    }
  } else if (mode === "block-32") {
    const start = Math.max(0, n - 96);
    const end = Math.min(n - 16, start + 32);
    for (let i = start; i < end; i++) out[i] = Number.NaN;
  } else if (mode === "tail-8") {
    const start = Math.max(1, n - 8);
    for (let i = start; i < n; i++) out[i] = Number.NaN;
  }

  // Guarantee at least one finite observation survives
  if (!out.some(Number.isFinite)) {
    const firstFinite = Array.from(series || []).findIndex((v) => Number.isFinite(Number(v)));
    out[firstFinite >= 0 ? firstFinite : 0] = firstFinite >= 0 ? Number(series[firstFinite]) : 0;
  }
  return out;
}

// ── CSV / JSON time-series parser ──

/**
 * Parse a user-supplied CSV, TSV, newline-separated numbers, or JSON array into a numeric series
 * (preserving explicit missing markers like "", "NaN", "null", "NA" as NaN for Timestral's mask).
 */
export function parseSeriesInput(rawText) {
  const text = String(rawText ?? "").trim();
  if (!text) throw new Error("Input is empty — paste numbers, CSV rows, or a JSON array.");

  // 1) JSON array support: [10, 12, null, 15] or [{ timestamp, value }]
  if (text.startsWith("[")) {
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (err) {
      throw new Error(`Invalid JSON array: ${err.message}`);
    }
    if (!Array.isArray(parsed) || parsed.length === 0) {
      throw new Error("JSON input must be a non-empty array of numbers or objects.");
    }
    const values = [];
    let label = "Uploaded JSON series";
    for (const item of parsed) {
      if (item === null || item === "" || item === undefined) {
        values.push(Number.NaN);
      } else if (typeof item === "number") {
        values.push(Number.isFinite(item) ? item : Number.NaN);
      } else if (typeof item === "string") {
        const num = Number(item.trim());
        values.push(Number.isFinite(num) ? num : Number.NaN);
      } else if (typeof item === "object") {
        const key = ["value", "y", "val", "metric", "demand", "close", "count"].find((k) => k in item) ||
          Object.keys(item).find((k) => typeof item[k] === "number" || item[k] === null);
        if (key) {
          label = key;
          const v = item[key];
          values.push(v === null || v === "" ? Number.NaN : (Number.isFinite(Number(v)) ? Number(v) : Number.NaN));
        }
      }
    }
    const finiteCount = values.filter(Number.isFinite).length;
    if (finiteCount < 8) throw new Error(`Need at least 8 finite numeric points (found ${finiteCount}).`);
    return { values, label, missingCount: values.length - finiteCount };
  }

  // 2) Delimited CSV / TSV / plain numeric lines
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (lines.length === 1 && /[,;\t ]/.test(lines[0])) {
    // Single line of comma/space-separated numbers
    const tokens = lines[0].split(/[,;\t ]+/).filter((t) => t.length > 0);
    const values = tokens.map((tok) => {
      if (/^(nan|null|na|n\/a|-)$/i.test(tok)) return Number.NaN;
      const n = Number(tok);
      return Number.isFinite(n) ? n : Number.NaN;
    });
    const finiteCount = values.filter(Number.isFinite).length;
    if (finiteCount < 8) throw new Error(`Need at least 8 finite numeric points (found ${finiteCount}).`);
    return { values, label: "Pasted series", missingCount: values.length - finiteCount };
  }

  const sep = lines[0].includes("\t") ? "\t" : (lines[0].includes(";") && !lines[0].includes(",") ? ";" : ",");
  const rows = lines.map((l) => l.split(sep).map((c) => c.trim().replace(/^"|"$/g, "")));
  const firstRowNums = rows[0].map((c) => (c === "" ? Number.NaN : Number(c)));
  const hasHeader = firstRowNums.every((n) => !Number.isFinite(n));
  const header = hasHeader ? rows[0] : null;
  const dataRows = hasHeader ? rows.slice(1) : rows;
  if (!dataRows.length) throw new Error("CSV contains a header row but no numeric data rows.");

  // Pick the best numeric column (prefer the last mostly-numeric column when timestamp,value)
  const colCount = Math.max(...dataRows.map((r) => r.length));
  let bestCol = 0;
  let bestCount = -1;
  for (let c = 0; c < colCount; c++) {
    let finite = 0;
    for (const r of dataRows) {
      const cell = r[c] ?? "";
      if (cell !== "" && Number.isFinite(Number(cell))) finite++;
    }
    if (finite >= bestCount) {
      bestCount = finite;
      bestCol = c;
    }
  }

  if (bestCount < 8) {
    throw new Error(`Need at least 8 finite numeric values in a column (found ${bestCount}).`);
  }

  const values = dataRows.map((r) => {
    const cell = (r[bestCol] ?? "").trim();
    if (!cell || /^(nan|null|na|n\/a)$/i.test(cell)) return Number.NaN;
    const n = Number(cell);
    return Number.isFinite(n) ? n : Number.NaN;
  });

  const label = header && header[bestCol] ? header[bestCol] : `Column ${bestCol + 1}`;
  const finiteCount = values.filter(Number.isFinite).length;
  return { values, label, missingCount: values.length - finiteCount };
}

// ── Formula-safe RFC 4180 CSV & JSON exporters ──

const FORMULA_TRIGGER = /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/;

/** Escape one CSV cell per RFC 4180 with OWASP spreadsheet formula-injection neutralization. */
export function escapeCsvCell(value) {
  let s = value == null ? "" : String(value);
  if (FORMULA_TRIGGER.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatForecastCsv(steps, { seriesLabel = "series", actual = null } = {}) {
  const header = [
    "step",
    "series",
    "actual",
    "p01",
    "p05",
    "p10",
    "p25",
    "p50",
    "p75",
    "p90",
    "p95",
    "p99",
    "width_80",
    "width_95",
  ];
  const rows = [header.map(escapeCsvCell).join(",")];
  for (let i = 0; i < (steps || []).length; i++) {
    const st = steps[i];
    const act = actual && i < actual.length && Number.isFinite(Number(actual[i]))
      ? Number(actual[i]).toFixed(4)
      : "";
    rows.push(
      [
        st.step,
        seriesLabel,
        act,
        st.p01.toFixed(4),
        st.p05.toFixed(4),
        st.p10.toFixed(4),
        st.p25.toFixed(4),
        st.p50.toFixed(4),
        st.p75.toFixed(4),
        st.p90.toFixed(4),
        st.p95.toFixed(4),
        st.p99.toFixed(4),
        st.width80.toFixed(4),
        st.width95.toFixed(4),
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return rows.join("\r\n") + "\r\n";
}

export function formatForecastJson({
  seriesLabel = "series",
  unit = "",
  summary,
  backtest = null,
  anomalyInfo = null,
  latencyMs = null,
  device = "wasm",
} = {}) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_REPO,
      model: "onnx-community/Timestral-5M-ONNX",
      onnxRepo: MODEL_REPO,
      license: `${LICENSE_NAME} (${LICENSE_REVENUE_CAP}; ${LICENSE_ATTRIBUTION})`,
      runtime: "onnxruntime-web@1.21.0",
      device,
      dtype: "fp32",
      series: seriesLabel,
      unit,
      latencyMs,
      quantileKnots: QUANTILE_KNOTS,
      summary: summary
        ? {
            horizon: summary.horizon,
            startMedian: summary.startMedian,
            endMedian: summary.endMedian,
            delta: summary.delta,
            pctChange: summary.pctChange,
            meanWidth50: summary.meanWidth50,
            meanWidth80: summary.meanWidth80,
            meanWidth95: summary.meanWidth95,
            widthGrowthRatio: summary.widthGrowthRatio,
            nanCount: summary.nanCount,
          }
        : null,
      backtest,
      anomalies: anomalyInfo,
      steps: (summary?.steps || []).map((st) => ({
        step: st.step,
        p05: st.p05,
        p10: st.p10,
        p25: st.p25,
        p50: st.p50,
        p75: st.p75,
        p90: st.p90,
        p95: st.p95,
      })),
    },
    null,
    2,
  );
}
