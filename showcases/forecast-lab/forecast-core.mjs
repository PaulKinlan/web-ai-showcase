// Time-Series Forecast Lab — Pure, zero-DOM forecasting core, presets, RFC 4180 CSV/JSON parser,
// direct-manipulation perturbation math, walk-forward backtest metrics, residual anomaly detection,
// and OWASP formula-safe CSV / standalone SVG / JSON exporters.
//
// Models (all CPU WebAssembly, ~22.3 MB combined):
//   Stage 1: onnx-community/Timestral-5M-ONNX (21.2 MB fp32, ORT Web 1.21.0, Mistral Modified MIT)
//   Stage 2: onnx-community/granite-timeseries-patchtst (0.77 MB q8, Transformers.js 3.7.5, Apache-2.0)
//   Stage 3: onnx-community/granite-timeseries-patchtsmixer (0.29 MB int8, Transformers.js 3.7.5, Apache-2.0)

export const CONTEXT_LENGTH = 512;
export const PREDICTION_LENGTH = 96;
export const TIMESTRAL_CHUNK = 32;
export const TIMESTRAL_NQ = 21;
export const NUM_CHANNELS = 7;

export const PATCHTST_PATCH_LENGTH = 12;
export const PATCHTST_PATCH_STRIDE = 12;
export const PATCHTST_NUM_PATCHES = 42;

export const PATCHTSMIXER_PATCH_LENGTH = 16;
export const PATCHTSMIXER_PATCH_STRIDE = 16;
export const PATCHTSMIXER_NUM_PATCHES = 32;

export const TIMESTRAL_MODEL_ID = "onnx-community/Timestral-5M-ONNX";
export const TIMESTRAL_UPSTREAM_ID = "mistralai/Timestral-5M";
export const TIMESTRAL_SIZE_MB = 21.2;
export const TIMESTRAL_RUNTIME = "onnxruntime-web";
export const TIMESTRAL_DTYPE = "fp32";
export const TIMESTRAL_LICENSE = "Mistral Modified MIT ($20M/mo cap; 2026 - Mistral AI; code Apache-2.0)";

export const PATCHTST_MODEL_ID = "onnx-community/granite-timeseries-patchtst";
export const PATCHTST_UPSTREAM_ID = "ibm-granite/granite-timeseries-patchtst";
export const PATCHTST_SIZE_MB = 0.77;
export const PATCHTST_RUNTIME = "transformers";
export const PATCHTST_DTYPE = "q8";
export const PATCHTST_LICENSE = "Apache-2.0";

export const PATCHTSMIXER_MODEL_ID = "onnx-community/granite-timeseries-patchtsmixer";
export const PATCHTSMIXER_UPSTREAM_ID = "ibm-granite/granite-timeseries-patchtsmixer";
export const PATCHTSMIXER_SIZE_MB = 0.29;
export const PATCHTSMIXER_RUNTIME = "transformers";
export const PATCHTSMIXER_DTYPE = "int8";
export const PATCHTSMIXER_LICENSE = "Apache-2.0";

export const COMBINED_PACK_SIZE_MB = Number(
  (TIMESTRAL_SIZE_MB + PATCHTST_SIZE_MB + PATCHTSMIXER_SIZE_MB).toFixed(2),
); // 22.26 MB

export const MAX_UPLOAD_BYTES = 2 * 1024 * 1024; // 2 MB CSV/JSON guard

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

// ── Deterministic PRNG for Reproducible Domain Presets ───────────────────────

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng) {
  const u1 = Math.max(1e-9, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// ── 4 Domain Presets (704 steps = 96 extra history + 512 context + 96 holdout) ──

function buildWebTrafficPreset() {
  const N = 704; // split at 608 -> 512 ctx [96..607], 96 holdout [608..703], plus rolling origins at 512, 560, 608
  const rng = mulberry32(280401);
  const channels = [
    { name: "RPS", label: "Web Traffic RPS", unit: "req/s", values: new Float64Array(N) },
    { name: "USERS", label: "Active Sessions", unit: "k", values: new Float64Array(N) },
    { name: "CDN", label: "CDN Cache Hit", unit: "%", values: new Float64Array(N) },
    { name: "CPU", label: "Edge CPU", unit: "%", values: new Float64Array(N) },
    { name: "QPS", label: "Checkout QPS", unit: "q/s", values: new Float64Array(N) },
    { name: "ERR", label: "5xx Errors", unit: "/min", values: new Float64Array(N) },
    { name: "BOT", label: "Crawler Share", unit: "%", values: new Float64Array(N) },
  ];

  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const d = Math.floor(t / 24) % 7;
    const wknd = d >= 5 ? 0.84 : 1.0;
    const diurnal = 190 * Math.sin((2 * Math.PI * (h - 7)) / 24);
    const evening = 68 * Math.sin((4 * Math.PI * (h - 13)) / 24);
    const growth = 0.24 * t;
    // Genuine unforecasted viral launch surge during holdout steps +18..+30 (t = 626..638)
    const viralShock = t >= 626 && t <= 638 ? 275 * Math.sin(((t - 626) / 12) * Math.PI) : 0;

    const rps = Math.max(95, (520 + growth + diurnal + evening) * wknd + viralShock + gaussian(rng) * 14);
    const users = Math.max(4, rps * 0.048 + 3.2 * Math.sin((2 * Math.PI * t) / 168) + gaussian(rng) * 0.6);
    const cdn = Math.min(99, Math.max(76, 94.5 - 0.008 * Math.max(0, rps - 550) - (viralShock > 0 ? 4.2 : 0) + gaussian(rng) * 0.5));
    const cpu = Math.min(96, Math.max(12, 16 + 0.072 * rps + gaussian(rng) * 1.4));
    const qps = Math.max(2, rps * 0.115 * (d >= 5 ? 1.08 : 1.0) + gaussian(rng) * 2.1);
    const err = Math.max(0, 1.4 + 0.04 * Math.max(0, cpu - 58) + (viralShock > 90 ? 11 : 0) + gaussian(rng) * 0.45);
    const bot = Math.max(4, 14 + 4.5 * Math.cos((2 * Math.PI * h) / 24) + gaussian(rng) * 0.8);

    channels[0].values[t] = Number(rps.toFixed(2));
    channels[1].values[t] = Number(users.toFixed(2));
    channels[2].values[t] = Number(cdn.toFixed(2));
    channels[3].values[t] = Number(cpu.toFixed(2));
    channels[4].values[t] = Number(qps.toFixed(2));
    channels[5].values[t] = Number(err.toFixed(2));
    channels[6].values[t] = Number(bot.toFixed(2));
  }

  return {
    id: "web-traffic",
    title: "Web Traffic RPS",
    shortTitle: "Web Traffic",
    subtitle: "Hourly edge · req/s",
    unit: "req/s",
    cadence: "1h",
    seasonPeriod: 24,
    nonnegative: true,
    description:
      "Production CDN edge request rate with 24-hour diurnal waves, weekday/weekend modulation, organic growth, and a viral spike in the holdout window.",
    channels,
  };
}

function buildApiLatencyPreset() {
  const N = 704;
  const rng = mulberry32(280402);
  const channels = [
    { name: "P99", label: "API p99 Latency", unit: "ms", values: new Float64Array(N) },
    { name: "P50", label: "API p50 Latency", unit: "ms", values: new Float64Array(N) },
    { name: "DB", label: "DB Pool Sat.", unit: "%", values: new Float64Array(N) },
    { name: "QUE", label: "Queue Depth", unit: "jobs", values: new Float64Array(N) },
    { name: "CPU", label: "API CPU", unit: "%", values: new Float64Array(N) },
    { name: "MISS", label: "Cache Miss", unit: "%", values: new Float64Array(N) },
    { name: "RPS", label: "API RPS", unit: "req/s", values: new Float64Array(N) },
  ];

  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const loadWave = 0.5 + 0.5 * Math.sin((2 * Math.PI * (h - 8)) / 24);
    const batchPulse = t % 24 === 2 || t % 24 === 3 ? 28 : 0;
    const weekly = 8 * Math.sin((2 * Math.PI * t) / 168);
    // Real lock-contention latency tail regression in holdout steps +40..+64 (t = 648..672)
    const contention = t >= 648 && t <= 672 ? 64 * Math.sin(((t - 648) / 24) * Math.PI) : 0;

    const rps = Math.max(80, 260 + 210 * loadWave + weekly * 4 + gaussian(rng) * 11);
    const db = Math.min(98, Math.max(18, 34 + 34 * loadWave + (contention > 0 ? 22 : 0) + gaussian(rng) * 2.0));
    const que = Math.max(0, 6 + 18 * loadWave + (batchPulse > 0 ? 15 : 0) + contention * 0.45 + gaussian(rng) * 1.5);
    const cpu = Math.min(97, Math.max(14, 24 + 38 * loadWave + gaussian(rng) * 1.8));
    const miss = Math.min(35, Math.max(2, 6.5 + 4.2 * loadWave + (batchPulse > 0 ? 4 : 0) + gaussian(rng) * 0.5));
    const p50 = Math.max(8, 18 + 11 * loadWave + 0.14 * db + gaussian(rng) * 0.9);
    const p99 = Math.max(28, 62 + 44 * loadWave + 0.36 * batchPulse + 0.48 * weekly + contention + gaussian(rng) * 3.1);

    channels[0].values[t] = Number(p99.toFixed(2));
    channels[1].values[t] = Number(p50.toFixed(2));
    channels[2].values[t] = Number(db.toFixed(2));
    channels[3].values[t] = Number(que.toFixed(2));
    channels[4].values[t] = Number(cpu.toFixed(2));
    channels[5].values[t] = Number(miss.toFixed(2));
    channels[6].values[t] = Number(rps.toFixed(2));
  }

  return {
    id: "api-latency",
    title: "API p99 Latency",
    shortTitle: "API p99",
    subtitle: "Tail SLA · ms",
    unit: "ms",
    cadence: "1h",
    seasonPeriod: 24,
    nonnegative: true,
    description:
      "Microservice p99 tail latency driven by diurnal load, nightly batch-job pulses, and a database lock-contention spike inside the holdout horizon.",
    channels,
  };
}

function buildSolarOutputPreset() {
  const N = 704;
  const rng = mulberry32(280403);
  const channels = [
    { name: "SOL", label: "Solar MW Output", unit: "MW", values: new Float64Array(N) },
    { name: "IRR", label: "Irradiance", unit: "W/m²", values: new Float64Array(N) },
    { name: "CLD", label: "Cloud Cover", unit: "%", values: new Float64Array(N) },
    { name: "TMP", label: "Ambient Temp", unit: "°C", values: new Float64Array(N) },
    { name: "PNL", label: "Panel Temp", unit: "°C", values: new Float64Array(N) },
    { name: "WND", label: "Wind Speed", unit: "m/s", values: new Float64Array(N) },
    { name: "DEM", label: "Grid Demand", unit: "MW", values: new Float64Array(N) },
  ];

  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const synoptic = 0.84 + 0.16 * Math.cos((2 * Math.PI * t) / 120);
    const dayArc = h >= 6 && h <= 18 ? Math.max(0, Math.sin((Math.PI * (h - 6)) / 12)) : 0;
    // Unforecasted dense storm cloud-bank sag during holdout day 2 midday (t = 632..642)
    const stormDip = t >= 632 && t <= 642 ? 0.34 : 1.0;

    const cloud = Math.min(100, Math.max(5, (1 - synoptic * stormDip) * 115 + gaussian(rng) * 3.5));
    const irr = dayArc > 0 ? Math.max(0, 880 * dayArc * synoptic * stormDip + gaussian(rng) * 14) : 0;
    const tmp = 18.5 + 6.5 * Math.sin((2 * Math.PI * (h - 9)) / 24) + 2.0 * Math.cos((2 * Math.PI * t) / 144) + gaussian(rng) * 0.35;
    const pnl = tmp + irr * 0.028;
    const wnd = Math.max(1.0, 5.4 + 2.2 * Math.sin((2 * Math.PI * (h - 14)) / 24) + gaussian(rng) * 0.45);
    const mw = dayArc > 0
      ? Math.max(0, irr * 0.168 * (1 - Math.max(0, pnl - 25) * 0.0035) + gaussian(rng) * 1.4)
      : 0;
    const dem = 220 + 62 * Math.sin((2 * Math.PI * (h - 8)) / 24) + 18 * Math.sin((4 * Math.PI * h) / 24) + gaussian(rng) * 4;

    channels[0].values[t] = Number(mw.toFixed(2));
    channels[1].values[t] = Number(irr.toFixed(1));
    channels[2].values[t] = Number(cloud.toFixed(1));
    channels[3].values[t] = Number(tmp.toFixed(2));
    channels[4].values[t] = Number(pnl.toFixed(2));
    channels[5].values[t] = Number(wnd.toFixed(2));
    channels[6].values[t] = Number(dem.toFixed(1));
  }

  return {
    id: "solar-mw",
    title: "Solar MW Output",
    shortTitle: "Solar MW",
    subtitle: "PV curve · MW",
    unit: "MW",
    cadence: "1h",
    seasonPeriod: 24,
    nonnegative: true,
    description:
      "Utility-scale photovoltaic generation with zero-floor nighttime troughs, sharp midday solar arcs, synoptic cloud modulation, and an unforecasted storm sag.",
    channels,
  };
}

function buildRetailDemandPreset() {
  const N = 704;
  const rng = mulberry32(280404);
  const channels = [
    { name: "ORD", label: "Retail Basket Demand", unit: "orders/h", values: new Float64Array(N) },
    { name: "AOV", label: "Avg Basket $", unit: "USD", values: new Float64Array(N) },
    { name: "SES", label: "Store Sessions", unit: "k/h", values: new Float64Array(N) },
    { name: "CVR", label: "Conversion Rate", unit: "%", values: new Float64Array(N) },
    { name: "PRM", label: "Promo Intensity", unit: "idx", values: new Float64Array(N) },
    { name: "INV", label: "In-Stock Ratio", unit: "%", values: new Float64Array(N) },
    { name: "RET", label: "Return Claims", unit: "/h", values: new Float64Array(N) },
  ];

  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const d = Math.floor(t / 24) % 7;
    const wkndLift = d === 4 ? 1.18 : d === 5 ? 1.26 : d === 6 ? 1.14 : 1.0;
    const shopArc = Math.exp(-0.5 * ((h - 15) / 4.2) ** 2) + 0.55 * Math.exp(-0.5 * ((h - 20) / 2.6) ** 2);
    const ramp = 0.14 * t;
    // Flash-promotion demand surge in holdout steps +10..+24 (t = 618..632)
    const flashPromo = t >= 618 && t <= 632 ? 155 * Math.sin(((t - 618) / 14) * Math.PI) : 0;

    const orders = Math.max(18, (85 + ramp + 195 * shopArc) * wkndLift + flashPromo + gaussian(rng) * 7.5);
    const aov = Math.max(32, 68 + 9 * (d >= 4 ? 1 : 0) - (flashPromo > 0 ? 6.5 : 0) + gaussian(rng) * 1.8);
    const ses = Math.max(1.2, orders * 0.032 + gaussian(rng) * 0.25);
    const cvr = Math.min(9.5, Math.max(1.5, 3.1 + 0.9 * shopArc + (flashPromo > 0 ? 1.4 : 0) + gaussian(rng) * 0.14));
    const prm = Math.max(0, 12 + (d === 5 ? 18 : 0) + (flashPromo > 0 ? 55 : 0) + gaussian(rng) * 1.2);
    const inv = Math.min(99, Math.max(72, 95.5 - 0.015 * Math.max(0, orders - 260) + gaussian(rng) * 0.4));
    const ret = Math.max(0, orders * 0.042 + gaussian(rng) * 0.7);

    channels[0].values[t] = Number(orders.toFixed(1));
    channels[1].values[t] = Number(aov.toFixed(2));
    channels[2].values[t] = Number(ses.toFixed(2));
    channels[3].values[t] = Number(cvr.toFixed(2));
    channels[4].values[t] = Number(prm.toFixed(1));
    channels[5].values[t] = Number(inv.toFixed(1));
    channels[6].values[t] = Number(ret.toFixed(1));
  }

  return {
    id: "retail-demand",
    title: "Retail Basket Demand",
    shortTitle: "Retail Demand",
    subtitle: "Weekend rush · ord/h",
    unit: "orders/h",
    cadence: "1h",
    seasonPeriod: 24,
    nonnegative: true,
    description:
      "Omnichannel e-commerce basket volume with double afternoon/evening shopping humps, Friday–Saturday lift, and a flash-promotion demand spike.",
    channels,
  };
}

export const FORECAST_PRESETS = Object.freeze([
  buildWebTrafficPreset(),
  buildApiLatencyPreset(),
  buildSolarOutputPreset(),
  buildRetailDemandPreset(),
]);

export function getPresetById(id) {
  return FORECAST_PRESETS.find((p) => p.id === id) || FORECAST_PRESETS[0];
}

/**
 * Split a dataset into the active 512-step context and up to 96-step holdout truth,
 * plus 3 staggered walk-forward backtest origins when sufficient history exists.
 */
export function buildDatasetSplit(channels, { splitIndex = null, horizon = PREDICTION_LENGTH } = {}) {
  const totalLen = channels?.[0]?.values?.length || 0;
  const clampedHorizon = Math.max(1, Math.min(PREDICTION_LENGTH, Math.round(horizon || PREDICTION_LENGTH)));
  const defaultSplit = totalLen > CONTEXT_LENGTH + 16
    ? Math.max(CONTEXT_LENGTH, totalLen - clampedHorizon)
    : Math.max(16, totalLen - Math.min(clampedHorizon, Math.floor(totalLen * 0.25)));

  const split = splitIndex == null
    ? defaultSplit
    : Math.max(16, Math.min(totalLen, Math.round(splitIndex)));
  const start = Math.max(0, split - CONTEXT_LENGTH);
  const actualHorizon = Math.min(clampedHorizon, Math.max(0, totalLen - split));

  const contextByChannel = channels.map((ch) => Float64Array.from(ch.values.slice(start, split)));
  const holdoutByChannel = channels.map((ch) => Float64Array.from(ch.values.slice(split, split + actualHorizon)));

  // Build up to 3 walk-forward evaluation splits spaced cleanly across available history
  const walkForwardOrigins = [];
  const candidateOffsets = [96, 48, 0];
  for (const offset of candidateOffsets) {
    const orig = split - offset;
    if (orig >= 64 && orig + Math.min(32, clampedHorizon) <= totalLen) {
      walkForwardOrigins.push({
        splitIndex: orig,
        horizon: Math.min(clampedHorizon, totalLen - orig),
      });
    }
  }
  if (walkForwardOrigins.length === 0 && split >= 16 && actualHorizon > 0) {
    walkForwardOrigins.push({ splitIndex: split, horizon: actualHorizon });
  }

  return {
    totalLen,
    startIndex: start,
    splitIndex: split,
    horizon: clampedHorizon,
    holdoutLen: actualHorizon,
    contextByChannel,
    holdoutByChannel,
    walkForwardOrigins,
  };
}

// ── Tensor Packing & Imputation for Granite PatchTST / PatchTSMixer [1, 512, 7] ─

export function computeSeriesStats(arr) {
  let sum = 0;
  let count = 0;
  let missing = 0;
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < (arr?.length || 0); i++) {
    const v = Number(arr[i]);
    if (!Number.isFinite(v)) {
      missing++;
      continue;
    }
    sum += v;
    count++;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (count === 0) return { mean: 0, std: 1, min: 0, max: 0, count: 0, missing };
  const mean = sum / count;
  let sq = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = Number(arr[i]);
    if (!Number.isFinite(v)) continue;
    sq += (v - mean) ** 2;
  }
  const std = Math.sqrt(sq / count) || 1e-4;
  return { mean, std, min, max, count, missing };
}

/**
 * Linearly impute non-finite entries in a 1D series (with edge clamping).
 * Granite PatchTST & PatchTSMixer require dense float32 tensors, whereas Timestral-5M consumes
 * NaN natively through its missing-value mask. We disclose imputedCount explicitly in telemetry.
 */
export function imputeLinear(input) {
  const n = input?.length || 0;
  const out = new Float64Array(n);
  let imputedCount = 0;
  let firstFinite = -1;

  for (let i = 0; i < n; i++) {
    const v = input[i] == null || input[i] === "" ? Number.NaN : Number(input[i]);
    if (Number.isFinite(v)) {
      out[i] = v;
      if (firstFinite < 0) firstFinite = i;
    } else {
      out[i] = Number.NaN;
      imputedCount++;
    }
  }

  if (firstFinite < 0) {
    out.fill(0);
    return { values: out, imputedCount: n };
  }

  for (let i = 0; i < firstFinite; i++) out[i] = out[firstFinite];

  let prev = firstFinite;
  for (let i = firstFinite + 1; i < n; i++) {
    if (Number.isFinite(out[i])) {
      const gap = i - prev;
      if (gap > 1) {
        const v0 = out[prev];
        const v1 = out[i];
        for (let k = 1; k < gap; k++) {
          out[prev + k] = v0 + ((v1 - v0) * k) / gap;
        }
      }
      prev = i;
    }
  }
  for (let i = prev + 1; i < n; i++) out[i] = out[prev];
  return { values: out, imputedCount };
}

export function fitContextLength(arr, targetLen = CONTEXT_LENGTH) {
  const n = arr.length;
  if (n === targetLen) return { values: Float64Array.from(arr), paddedSteps: 0 };
  if (n > targetLen) return { values: Float64Array.from(arr.slice(n - targetLen)), paddedSteps: 0 };
  const out = new Float64Array(targetLen);
  const pad = targetLen - n;
  for (let i = 0; i < pad; i++) {
    const dist = pad - i;
    const src = (n - (dist % Math.max(1, n))) % Math.max(1, n);
    out[i] = arr[src];
  }
  out.set(arr, pad);
  return { values: out, paddedSteps: pad };
}

/**
 * Pack 1..7 channels into row-major Float32Array([1, 512, 7]) for Granite PatchTST & PatchTSMixer.
 */
export function packGranitePastValues(channelsInput) {
  if (!Array.isArray(channelsInput) || channelsInput.length === 0) {
    throw new Error("Expected at least 1 numeric time-series channel.");
  }
  const activeChannelCount = Math.min(NUM_CHANNELS, channelsInput.length);
  const fitted = [];
  let imputedCount = 0;
  let paddedSteps = 0;

  for (let c = 0; c < activeChannelCount; c++) {
    const raw = channelsInput[c];
    if (!raw || raw.length === 0) throw new Error(`Channel ${c + 1} is empty.`);
    const imp = imputeLinear(raw);
    const fit = fitContextLength(imp.values, CONTEXT_LENGTH);
    imputedCount += imp.imputedCount;
    paddedSteps = Math.max(paddedSteps, fit.paddedSteps);
    fitted.push(fit.values);
  }

  const full7 = new Array(NUM_CHANNELS);
  for (let c = 0; c < NUM_CHANNELS; c++) {
    full7[c] = c < activeChannelCount ? fitted[c] : fitted[c % activeChannelCount];
  }

  const pastValues = new Float32Array(CONTEXT_LENGTH * NUM_CHANNELS);
  for (let t = 0; t < CONTEXT_LENGTH; t++) {
    const off = t * NUM_CHANNELS;
    for (let c = 0; c < NUM_CHANNELS; c++) {
      pastValues[off + c] = full7[c][t];
    }
  }

  return {
    pastValues,
    dims: [1, CONTEXT_LENGTH, NUM_CHANNELS],
    activeChannelCount,
    imputedCount,
    paddedSteps,
  };
}

/**
 * Unpack row-major [1, 96, 7] prediction_outputs into 7 Float32Arrays of length 96.
 */
export function unpackGranitePredictions(flatPreds, horizon = PREDICTION_LENGTH, numChannels = NUM_CHANNELS) {
  const expected = horizon * numChannels;
  if (!flatPreds || flatPreds.length < expected) {
    throw new Error(`Expected ${expected} prediction values, got ${flatPreds?.length ?? 0}.`);
  }
  const byChannel = Array.from({ length: numChannels }, () => new Float32Array(horizon));
  let nanCount = 0;
  for (let h = 0; h < horizon; h++) {
    const off = h * numChannels;
    for (let c = 0; c < numChannels; c++) {
      const v = flatPreds[off + c];
      if (!Number.isFinite(v)) nanCount++;
      byChannel[c][h] = v;
    }
  }
  return { byChannel, nanCount };
}

/**
 * Stitch 1..3 Timestral-5M 32-step x 21-quantile chunks into a unified horizon table
 * (up to 96 steps: steps 1..32 direct single-shot, steps 33..96 autoregressive 3x32 rollout).
 */
export function stitchTimestralChunks(chunks, targetHorizon = PREDICTION_LENGTH) {
  const validChunks = (chunks || []).filter((c) => c && c.length >= TIMESTRAL_NQ);
  const totalAvailable = validChunks.reduce((acc, c) => acc + Math.floor(c.length / TIMESTRAL_NQ), 0);
  const H = Math.min(targetHorizon, totalAvailable);
  const quantiles = new Float64Array(H * TIMESTRAL_NQ);
  const p05 = new Float64Array(H);
  const p10 = new Float64Array(H);
  const p25 = new Float64Array(H);
  const p50 = new Float64Array(H);
  const p75 = new Float64Array(H);
  const p90 = new Float64Array(H);
  const p95 = new Float64Array(H);

  let nanCount = 0;
  let outStep = 0;
  for (const chunk of validChunks) {
    const stepsInChunk = Math.floor(chunk.length / TIMESTRAL_NQ);
    for (let s = 0; s < stepsInChunk && outStep < H; s++) {
      const srcBase = s * TIMESTRAL_NQ;
      const dstBase = outStep * TIMESTRAL_NQ;
      // Enforce non-crossing monotonicity across quantile knots
      let prevVal = -Infinity;
      for (let q = 0; q < TIMESTRAL_NQ; q++) {
        let v = chunk[srcBase + q];
        if (!Number.isFinite(v)) {
          nanCount++;
          v = Number.isFinite(prevVal) ? prevVal : 0;
        }
        if (q > 0 && v < prevVal) v = prevVal;
        quantiles[dstBase + q] = v;
        prevVal = v;
      }
      p05[outStep] = quantiles[dstBase + QUANTILE_INDEX.p05];
      p10[outStep] = quantiles[dstBase + QUANTILE_INDEX.p10];
      p25[outStep] = quantiles[dstBase + QUANTILE_INDEX.p25];
      p50[outStep] = quantiles[dstBase + QUANTILE_INDEX.p50];
      p75[outStep] = quantiles[dstBase + QUANTILE_INDEX.p75];
      p90[outStep] = quantiles[dstBase + QUANTILE_INDEX.p90];
      p95[outStep] = quantiles[dstBase + QUANTILE_INDEX.p95];
      outStep++;
    }
  }

  return {
    horizon: H,
    directSteps: Math.min(TIMESTRAL_CHUNK, H),
    rolledSteps: Math.max(0, H - TIMESTRAL_CHUNK),
    quantiles,
    p05,
    p10,
    p25,
    p50,
    p75,
    p90,
    p95,
    nanCount,
  };
}

// ── Direct-Manipulation Perturbation Operators (Immutable for Undo/Reset) ────

/**
 * Edit a point on the context series with optional smooth raised-cosine brush radius.
 * Preserves existing NaN dropout slots unless radius === 0 (exact point restore).
 */
export function applyPointEdit(series, index, targetValue, { radius = 2, nonnegative = false } = {}) {
  const out = Float64Array.from(series || []);
  const n = out.length;
  if (n === 0) return out;
  const idx = Math.max(0, Math.min(n - 1, Math.round(index)));
  const clampedTarget = nonnegative ? Math.max(0, targetValue) : targetValue;
  const current = Number.isFinite(out[idx]) ? out[idx] : clampedTarget;
  const delta = clampedTarget - current;

  if (radius <= 0 || !Number.isFinite(out[idx])) {
    out[idx] = clampedTarget;
    return out;
  }

  const r = Math.max(1, Math.round(radius));
  for (let offset = -r; offset <= r; offset++) {
    const j = idx + offset;
    if (j < 0 || j >= n || !Number.isFinite(out[j])) continue;
    const weight = 0.5 * (1 + Math.cos((Math.PI * offset) / (r + 1)));
    const next = out[j] + delta * weight;
    out[j] = nonnegative ? Math.max(0, next) : next;
  }
  return out;
}

/**
 * Inject a smooth localized shock pulse (positive spike or negative dip) centered at centerIndex.
 */
export function applyShockPulse(
  series,
  centerIndex,
  { sigma = 2.6, width = 12, direction = 1, nonnegative = false } = {},
) {
  const out = Float64Array.from(series || []);
  const n = out.length;
  if (n === 0) return out;
  const stats = computeSeriesStats(out);
  const amp = direction * sigma * Math.max(stats.std, 1e-3);
  const center = Math.max(0, Math.min(n - 1, Math.round(centerIndex)));
  const half = Math.max(2, Math.round(width / 2));

  for (let i = Math.max(0, center - half); i <= Math.min(n - 1, center + half); i++) {
    if (!Number.isFinite(out[i])) continue;
    const u = (i - center) / half;
    const bell = 0.5 * (1 + Math.cos(Math.PI * u));
    const next = out[i] + amp * bell;
    out[i] = nonnegative ? Math.max(0, next) : next;
  }
  return out;
}

/**
 * Apply a persistent level/trend regime shift starting at startIndex through the end of the context.
 */
export function applyTrendShift(
  series,
  startIndex,
  { sigma = 1.35, rampSteps = 14, direction = 1, nonnegative = false } = {},
) {
  const out = Float64Array.from(series || []);
  const n = out.length;
  if (n === 0) return out;
  const stats = computeSeriesStats(out);
  const shift = direction * sigma * Math.max(stats.std, 1e-3);
  const start = Math.max(0, Math.min(n - 1, Math.round(startIndex)));
  const ramp = Math.max(1, Math.round(rampSteps));

  for (let i = start; i < n; i++) {
    if (!Number.isFinite(out[i])) continue;
    const t = Math.min(1, (i - start + 1) / ramp);
    const next = out[i] + shift * t;
    out[i] = nonnegative ? Math.max(0, next) : next;
  }
  return out;
}

/**
 * Carve a missing-value (NaN) dropout window starting at startIndex.
 * Guarantees at least 8 finite observations remain so model scaling stays valid.
 */
export function applyDropoutMask(series, startIndex, { length = 16 } = {}) {
  const out = Float64Array.from(series || []);
  const n = out.length;
  if (n <= 8) return out;

  const start = Math.max(0, Math.min(n - 1, Math.round(startIndex)));
  const end = Math.min(n, start + Math.max(1, Math.round(length)));

  let finiteCount = 0;
  for (let i = 0; i < n; i++) {
    if (Number.isFinite(out[i])) finiteCount++;
  }

  for (let i = start; i < end && finiteCount > 8; i++) {
    if (Number.isFinite(out[i])) {
      out[i] = Number.NaN;
      finiteCount--;
    }
  }
  return out;
}

// ── Seasonal Naive Baseline, Evaluation Metrics, Leaderboard & Anomaly Flags ─

export function computeSeasonalNaive(contextArr, horizon = PREDICTION_LENGTH, seasonPeriod = 24) {
  const { values } = imputeLinear(contextArr || []);
  const n = values.length;
  const out = new Float64Array(horizon);
  if (n === 0) return out;
  const period = Math.max(1, Math.min(seasonPeriod, n));
  for (let h = 0; h < horizon; h++) {
    const srcIdx = n - period + (h % period);
    out[h] = values[srcIdx];
  }
  return out;
}

/**
 * Compute MAE, RMSE, sMAPE (%), Bias, and Skill vs Seasonal Naive over the overlapping horizon.
 */
export function evaluateForecastMetrics(actual, predicted, { naivePred = null, quantiles = null } = {}) {
  const n = Math.min(actual?.length || 0, predicted?.length || 0);
  if (n === 0) return null;

  let count = 0;
  let absErr = 0;
  let sqErr = 0;
  let smapeSum = 0;
  let biasSum = 0;
  let naiveAbs = 0;
  let naiveCount = 0;
  let in80 = 0;
  let in95 = 0;
  let qCount = 0;

  for (let i = 0; i < n; i++) {
    const a = Number(actual[i]);
    const p = Number(predicted[i]);
    if (!Number.isFinite(a) || !Number.isFinite(p)) continue;
    const diff = p - a;
    absErr += Math.abs(diff);
    sqErr += diff * diff;
    biasSum += diff;
    const denom = Math.abs(a) + Math.abs(p);
    smapeSum += denom > 1e-9 ? (2 * Math.abs(diff)) / denom : 0;
    if (naivePred && i < naivePred.length && Number.isFinite(Number(naivePred[i]))) {
      naiveAbs += Math.abs(Number(naivePred[i]) - a);
      naiveCount++;
    }
    if (quantiles && quantiles.p10 && i < quantiles.p10.length) {
      qCount++;
      if (a >= quantiles.p10[i] && a <= quantiles.p90[i]) in80++;
      if (a >= quantiles.p05[i] && a <= quantiles.p95[i]) in95++;
    }
    count++;
  }

  if (count === 0) return null;
  const mae = absErr / count;
  const rmse = Math.sqrt(sqErr / count);
  const smape = (smapeSum / count) * 100;
  const bias = biasSum / count;
  const naiveMae = naiveCount > 0 ? naiveAbs / naiveCount : null;
  const skillPct = naiveMae != null && naiveMae > 1e-9 ? ((naiveMae - mae) / naiveMae) * 100 : null;

  return {
    evaluatedSteps: count,
    mae,
    rmse,
    smape,
    bias,
    naiveMae,
    skillPct,
    coverage80: qCount > 0 ? in80 / qCount : null,
    coverage95: qCount > 0 ? in95 / qCount : null,
  };
}

/**
 * Compute equal-weight consensus curve across all available live neural forecasters.
 */
export function computeConsensusForecast({ timestralP50 = null, patchtst = null, patchtsmixer = null, horizon = PREDICTION_LENGTH } = {}) {
  const sources = [timestralP50, patchtst, patchtsmixer].filter((s) => s && s.length > 0);
  if (sources.length === 0) return null;
  const H = Math.min(horizon, Math.max(...sources.map((s) => s.length)));
  const out = new Float64Array(H);
  for (let h = 0; h < H; h++) {
    let sum = 0;
    let cnt = 0;
    for (const s of sources) {
      if (h < s.length && Number.isFinite(s[h])) {
        sum += s[h];
        cnt++;
      }
    }
    out[h] = cnt > 0 ? sum / cnt : Number.NaN;
  }
  return out;
}

/**
 * Aggregate walk-forward backtest rows across 1..N origins into a sorted leaderboard (lowest MAE first).
 */
export function buildLeaderboard(entries) {
  const rows = (entries || [])
    .filter((e) => e && e.metrics)
    .map((e) => ({
      id: e.id,
      name: e.name,
      architecture: e.architecture,
      sizeLabel: e.sizeLabel,
      inferMs: e.inferMs ?? null,
      nanCount: e.nanCount ?? 0,
      originsCount: e.originsCount ?? 1,
      ...e.metrics,
    }));

  rows.sort((a, b) => a.mae - b.mae);
  rows.forEach((row, idx) => {
    row.rank = idx + 1;
  });
  return rows;
}

/**
 * Detect residual anomalies across the holdout horizon combining Timestral's probabilistic
 * 80%/95% quantile bands and MAD-scaled consensus residual z-scores.
 */
export function detectForecastAnomalies({
  actual,
  consensus,
  timestral = null,
  contextStd = 1,
  warnZ = 2.0,
  critZ = 3.0,
} = {}) {
  const H = Math.min(actual?.length || 0, consensus?.length || 0);
  if (H === 0) {
    return { sigma: 0, critCount: 0, warnCount: 0, breach80Count: 0, breach95Count: 0, flags: [] };
  }

  const residuals = [];
  for (let i = 0; i < H; i++) {
    const a = Number(actual[i]);
    const p = Number(consensus[i]);
    if (Number.isFinite(a) && Number.isFinite(p)) residuals.push(a - p);
  }
  const sorted = [...residuals].sort((a, b) => a - b);
  const med = sorted.length ? sorted[Math.floor(sorted.length / 2)] : 0;
  const absDev = sorted.map((r) => Math.abs(r - med)).sort((a, b) => a - b);
  const mad = absDev.length ? absDev[Math.floor(absDev.length / 2)] : 0;
  const sigma = Math.max(1.4826 * mad, Math.abs(contextStd) * 0.14, 1e-4);

  const flags = [];
  let critCount = 0;
  let warnCount = 0;
  let breach80Count = 0;
  let breach95Count = 0;

  for (let i = 0; i < H; i++) {
    const a = Number(actual[i]);
    const p = Number(consensus[i]);
    if (!Number.isFinite(a) || !Number.isFinite(p)) continue;

    const residual = a - p;
    const zScore = residual / sigma;
    const absZ = Math.abs(zScore);

    let out80 = false;
    let out95 = false;
    let p10 = null;
    let p90 = null;
    if (timestral && timestral.p05 && i < timestral.p05.length) {
      p10 = timestral.p10[i];
      p90 = timestral.p90[i];
      out80 = a < p10 || a > p90;
      out95 = a < timestral.p05[i] || a > timestral.p95[i];
      if (out80) breach80Count++;
      if (out95) breach95Count++;
    }

    const isCrit = absZ >= critZ || (out95 && absZ >= 1.65);
    const isWarn = !isCrit && (absZ >= warnZ || out95 || (out80 && absZ >= 1.4));
    if (isCrit || isWarn) {
      const severity = isCrit ? "critical" : "warning";
      if (isCrit) critCount++;
      else warnCount++;
      const reasons = [];
      if (out95) reasons.push("95% fan breach");
      else if (out80) reasons.push("80% fan breach");
      if (absZ >= warnZ) reasons.push(`${zScore >= 0 ? "+" : ""}${zScore.toFixed(1)}σ residual`);
      flags.push({
        step: i + 1,
        actual: a,
        predicted: p,
        residual,
        zScore,
        absZ,
        p10,
        p90,
        out80,
        out95,
        severity,
        direction: residual >= 0 ? "high" : "low",
        reason: reasons.join(" · "),
      });
    }
  }

  flags.sort((a, b) => b.absZ - a.absZ);
  return { sigma, critCount, warnCount, breach80Count, breach95Count, flags };
}

// ── RFC 4180 CSV & JSON Time-Series Parser ───────────────────────────────────

/**
 * Strict RFC 4180 CSV / TSV parser supporting quoted strings, escaped double quotes (""),
 * embedded commas/newlines inside quotes, BOM removal, and CRLF/LF normalization.
 */
export function parseCsvRfc4180(text, delimiter = null) {
  const clean = String(text ?? "").replace(/^\uFEFF/, "");
  if (!clean.trim()) return [];

  // Auto-detect tab vs comma on first line when delimiter omitted
  const firstLine = clean.split(/\r?\n/, 1)[0] || "";
  const sep = delimiter || (firstLine.includes("\t") && !firstLine.includes(",") ? "\t" : ",");

  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    if (inQuotes) {
      if (ch === '"') {
        if (clean[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === sep) {
      row.push(field);
      field = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && clean[i + 1] === "\n") i++;
      row.push(field);
      field = "";
      if (row.some((c) => c.trim() !== "")) rows.push(row);
      row = [];
    } else {
      field += ch;
    }
  }
  row.push(field);
  if (row.some((c) => c.trim() !== "")) rows.push(row);
  return rows;
}

function parseMaybeNumber(raw) {
  if (raw == null) return Number.NaN;
  if (typeof raw === "number") return Number.isFinite(raw) ? raw : Number.NaN;
  const s = String(raw).trim();
  if (!s || /^(?:na|n\/a|nan|null|none|-|--)$/i.test(s)) return Number.NaN;
  const num = Number(s.replace(/,/g, ""));
  return Number.isFinite(num) ? num : Number.NaN;
}

/**
 * Parse uploaded RFC 4180 CSV/TSV or JSON time-series text into normalized Forecast Lab channels.
 */
export function parseTimeSeriesText(text, fileName = "uploaded.csv") {
  const raw = String(text ?? "").replace(/^\uFEFF/, "").trim();
  if (!raw) throw new Error("The uploaded file is empty.");
  if (raw.length > MAX_UPLOAD_BYTES) {
    throw new Error(`File exceeds the ${(MAX_UPLOAD_BYTES / (1024 * 1024)).toFixed(0)} MB client-side upload limit.`);
  }

  const lowerName = String(fileName || "").toLowerCase();
  const looksJson = lowerName.endsWith(".json") || raw.startsWith("[") || raw.startsWith("{");

  if (looksJson) {
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (err) {
      throw new Error(`Invalid JSON time-series file: ${err.message}`);
    }

    // Format A: plain array of numbers
    if (Array.isArray(parsed) && parsed.length > 0 && typeof parsed[0] !== "object") {
      const vals = Float64Array.from(parsed, parseMaybeNumber);
      if (vals.length < 24) throw new Error("Provide at least 24 numeric time-series observations.");
      const stats = computeSeriesStats(vals);
      return {
        id: "uploaded-json",
        title: fileName.replace(/\.[^.]+$/, ""),
        shortTitle: "Uploaded JSON",
        subtitle: `${vals.length} steps · 1 channel`,
        unit: "",
        cadence: "step",
        seasonPeriod: 24,
        nonnegative: stats.min >= 0,
        description: `Local JSON numeric array (${vals.length} observations).`,
        channels: [{ name: "VALUE", label: "Primary Series", unit: "", values: vals }],
      };
    }

    // Format B: array of row objects [{ timestamp, rps, latency, ... }]
    if (Array.isArray(parsed) && parsed.length > 0 && typeof parsed[0] === "object" && parsed[0] !== null) {
      const keys = Object.keys(parsed[0]);
      const channels = [];
      for (const k of keys) {
        if (channels.length >= NUM_CHANNELS) break;
        const vals = Float64Array.from(parsed, (r) => parseMaybeNumber(r?.[k]));
        const stats = computeSeriesStats(vals);
        if (stats.count >= Math.max(8, Math.floor(parsed.length * 0.5))) {
          channels.push({ name: k.slice(0, 10).toUpperCase(), label: k, unit: "", values: vals });
        }
      }
      if (channels.length === 0 || parsed.length < 24) {
        throw new Error("JSON array must contain at least 24 rows with at least one numeric property.");
      }
      const stats0 = computeSeriesStats(channels[0].values);
      return {
        id: "uploaded-json",
        title: fileName.replace(/\.[^.]+$/, ""),
        shortTitle: "Uploaded JSON",
        subtitle: `${parsed.length} rows · ${channels.length} ch`,
        unit: "",
        cadence: "step",
        seasonPeriod: 24,
        nonnegative: stats0.min >= 0,
        description: `Local JSON dataset (${parsed.length} rows across ${channels.length} numeric channel(s)).`,
        channels,
      };
    }

    // Format C: { values: [...] } or { series: [...] } or { channels: [{ name, values }] }
    if (parsed && typeof parsed === "object") {
      if (Array.isArray(parsed.channels) && parsed.channels.length > 0) {
        const channels = parsed.channels.slice(0, NUM_CHANNELS).map((c, idx) => ({
          name: String(c.name || `CH${idx + 1}`).slice(0, 10),
          label: String(c.label || c.name || `Channel ${idx + 1}`),
          unit: String(c.unit || ""),
          values: Float64Array.from(c.values || [], parseMaybeNumber),
        }));
        if (channels[0].values.length < 24) {
          throw new Error("Uploaded JSON channels must contain at least 24 steps.");
        }
        const stats0 = computeSeriesStats(channels[0].values);
        return {
          id: "uploaded-json",
          title: String(parsed.title || fileName.replace(/\.[^.]+$/, "")),
          shortTitle: "Uploaded JSON",
          subtitle: `${channels[0].values.length} steps · ${channels.length} ch`,
          unit: channels[0].unit,
          cadence: String(parsed.cadence || "step"),
          seasonPeriod: Number(parsed.seasonPeriod) || 24,
          nonnegative: stats0.min >= 0,
          description: `Local JSON multi-channel series (${channels[0].values.length} steps).`,
          channels,
        };
      }
      const list = parsed.values || parsed.series || parsed.data;
      if (Array.isArray(list) && list.length >= 24) {
        const vals = Float64Array.from(list, parseMaybeNumber);
        const stats0 = computeSeriesStats(vals);
        return {
          id: "uploaded-json",
          title: String(parsed.title || fileName.replace(/\.[^.]+$/, "")),
          shortTitle: "Uploaded JSON",
          subtitle: `${vals.length} steps · 1 ch`,
          unit: String(parsed.unit || ""),
          cadence: String(parsed.cadence || "step"),
          seasonPeriod: Number(parsed.seasonPeriod) || 24,
          nonnegative: stats0.min >= 0,
          description: `Local JSON series (${vals.length} observations).`,
          channels: [{ name: "VALUE", label: String(parsed.label || "Series"), unit: String(parsed.unit || ""), values: vals }],
        };
      }
    }
    throw new Error("Unrecognized JSON shape. Expected number[], object[], or { values: number[] }.");
  }

  // RFC 4180 CSV / TSV parsing
  const rows = parseCsvRfc4180(raw);
  if (rows.length < 24) {
    throw new Error("CSV must contain at least 24 rows of numeric time-series observations.");
  }

  const firstRowNums = rows[0].filter((cell) => Number.isFinite(parseMaybeNumber(cell))).length;
  const hasHeader = firstRowNums < Math.ceil(rows[0].length * 0.5);
  const headers = hasHeader ? rows[0].map((h, i) => h.trim() || `Col ${i + 1}`) : rows[0].map((_, i) => `Col ${i + 1}`);
  const dataRows = hasHeader ? rows.slice(1) : rows;
  if (dataRows.length < 24) {
    throw new Error("CSV must contain at least 24 data rows after the header.");
  }

  const colCount = Math.max(...dataRows.map((r) => r.length));
  const channels = [];
  for (let c = 0; c < colCount && channels.length < NUM_CHANNELS; c++) {
    const vals = new Float64Array(dataRows.length);
    for (let r = 0; r < dataRows.length; r++) {
      vals[r] = parseMaybeNumber(dataRows[r][c]);
    }
    const stats = computeSeriesStats(vals);
    if (stats.count >= Math.max(8, Math.floor(dataRows.length * 0.5))) {
      // Skip monotonic index columns named exactly "index"/"step"/"t" if another numeric column follows
      const hName = (headers[c] || `Col ${c + 1}`).trim();
      channels.push({
        name: hName.slice(0, 12),
        label: hName,
        unit: "",
        values: vals,
      });
    }
  }

  if (channels.length === 0) {
    throw new Error("No numeric columns detected in the uploaded CSV.");
  }
  // If first detected numeric column looks like a pure 0..N step counter and there's a second column, drop it
  if (channels.length > 1 && /^(?:t|step|idx|index|id|row)$/i.test(channels[0].label)) {
    channels.shift();
  }

  const stats0 = computeSeriesStats(channels[0].values);
  return {
    id: "uploaded-csv",
    title: fileName.replace(/\.[^.]+$/, ""),
    shortTitle: "Uploaded CSV",
    subtitle: `${dataRows.length} rows · ${channels.length} ch`,
    unit: "",
    cadence: "step",
    seasonPeriod: 24,
    nonnegative: stats0.min >= 0,
    description: `Local RFC 4180 CSV (${dataRows.length} rows, ${channels.length} numeric channel(s), ${stats0.missing} missing value(s)).`,
    channels,
  };
}

// ── OWASP Formula-Safe CSV, Standalone SVG & JSON Benchmark Exporters ────────

const FORMULA_PREFIX_RE = /^[\t\r]*[=+@\t\r]/;
const NUMERIC_LITERAL_RE = /^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/;

/**
 * Neutralize OWASP spreadsheet formula injection (=, +, @, tab, CR, or non-numeric leading -).
 */
export function sanitizeReportText(value) {
  const s = String(value ?? "");
  if (!s) return "";
  if (FORMULA_PREFIX_RE.test(s)) return `'${s}`;
  if (/^[\t\r]*-/.test(s) && !NUMERIC_LITERAL_RE.test(s.trim())) return `'${s}`;
  return s;
}

export function sanitizeCsvCell(value) {
  if (value == null || (typeof value === "number" && !Number.isFinite(value))) return "";
  const safe = typeof value === "number" ? String(value) : sanitizeReportText(value);
  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function buildForecastCsv({
  datasetTitle = "Forecast Lab",
  channelLabel = "Primary Series",
  unit = "",
  horizon = PREDICTION_LENGTH,
  actual = null,
  timestral = null,
  patchtst = null,
  patchtsmixer = null,
  consensus = null,
  naive = null,
  anomalies = null,
} = {}) {
  const flagByStep = new Map((anomalies?.flags || []).map((f) => [f.step, f]));
  const lines = [
    [
      "dataset",
      "channel",
      "unit",
      "step",
      "actual_holdout",
      "timestral_p05",
      "timestral_p10",
      "timestral_p50",
      "timestral_p90",
      "timestral_p95",
      "patchtst_pred",
      "patchtsmixer_pred",
      "consensus_pred",
      "seasonal_naive",
      "anomaly_severity",
      "anomaly_reason",
    ].join(","),
  ];

  const fmt = (v) => (v != null && Number.isFinite(Number(v)) ? Number(v).toFixed(4) : "");
  for (let h = 0; h < horizon; h++) {
    const flag = flagByStep.get(h + 1);
    lines.push(
      [
        sanitizeCsvCell(datasetTitle),
        sanitizeCsvCell(channelLabel),
        sanitizeCsvCell(unit),
        h + 1,
        fmt(actual?.[h]),
        fmt(timestral?.p05?.[h]),
        fmt(timestral?.p10?.[h]),
        fmt(timestral?.p50?.[h]),
        fmt(timestral?.p90?.[h]),
        fmt(timestral?.p95?.[h]),
        fmt(patchtst?.[h]),
        fmt(patchtsmixer?.[h]),
        fmt(consensus?.[h]),
        fmt(naive?.[h]),
        sanitizeCsvCell(flag ? flag.severity : ""),
        sanitizeCsvCell(flag ? flag.reason : ""),
      ].join(","),
    );
  }
  return lines.join("\n") + "\n";
}

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

/**
 * Generate a self-contained, crisp standalone vector SVG chart matching the live Forecast Lab plot.
 */
export function buildStandaloneSvg({
  title = "Time-Series Forecast Lab",
  channelLabel = "Primary Series",
  unit = "",
  context = [],
  holdout = [],
  timestral = null,
  patchtst = null,
  patchtsmixer = null,
  anomalies = null,
  contextVisible = 160,
  horizon = PREDICTION_LENGTH,
} = {}) {
  const W = 1080;
  const H = 560;
  const padL = 72;
  const padR = 28;
  const padT = 56;
  const padB = 72;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const ctxLen = context?.length || 0;
  const visCtx = Math.min(ctxLen, Math.max(32, contextVisible));
  const ctxSlice = Array.from(context || []).slice(ctxLen - visCtx);
  const totalSteps = visCtx + horizon;

  let lo = Infinity;
  let hi = -Infinity;
  const visit = (arr, limit = Infinity) => {
    if (!arr) return;
    for (let i = 0; i < Math.min(arr.length, limit); i++) {
      const v = Number(arr[i]);
      if (Number.isFinite(v)) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
  };
  visit(ctxSlice);
  visit(holdout, horizon);
  visit(timestral?.p05, horizon);
  visit(timestral?.p95, horizon);
  visit(patchtst, horizon);
  visit(patchtsmixer, horizon);
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
    lo = 0;
    hi = 100;
  }
  const span = Math.max(hi - lo, 1e-3);
  lo -= span * 0.08;
  hi += span * 0.08;

  const xAt = (idx) => padL + (idx / Math.max(1, totalSteps - 1)) * plotW;
  const yAt = (val) => padT + (1 - (val - lo) / (hi - lo)) * plotH;

  const buildPolyline = (arr, startIdx, limit) => {
    if (!arr) return [];
    const segs = [];
    let cur = [];
    for (let i = 0; i < Math.min(arr.length, limit); i++) {
      const v = Number(arr[i]);
      if (Number.isFinite(v)) {
        cur.push(`${xAt(startIdx + i).toFixed(1)},${yAt(v).toFixed(1)}`);
      } else if (cur.length > 0) {
        segs.push(cur.join(" "));
        cur = [];
      }
    }
    if (cur.length > 0) segs.push(cur.join(" "));
    return segs;
  };

  const buildBand = (lowArr, highArr, limit) => {
    if (!lowArr || !highArr) return "";
    const n = Math.min(lowArr.length, highArr.length, limit);
    if (n < 2) return "";
    const top = [];
    const bot = [];
    for (let i = 0; i < n; i++) {
      const x = xAt(visCtx + i).toFixed(1);
      top.push(`${x},${yAt(highArr[i]).toFixed(1)}`);
      bot.unshift(`${x},${yAt(lowArr[i]).toFixed(1)}`);
    }
    return `M ${top.join(" L ")} L ${bot.join(" L ")} Z`;
  };

  const splitX = xAt(visCtx - 1).toFixed(1);
  const gridLines = [];
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const y = (padT + frac * plotH).toFixed(1);
    const val = (hi - frac * (hi - lo)).toFixed(1);
    gridLines.push(
      `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgb(226 221 211)" stroke-width="1" />` +
        `<text x="${padL - 10}" y="${(Number(y) + 4).toFixed(1)}" text-anchor="end" font-family="ui-monospace, Menlo, monospace" font-size="11" fill="rgb(87 83 78)">${escapeXml(val)}</text>`,
    );
  }

  const fan95 = buildBand(timestral?.p05, timestral?.p95, horizon);
  const fan80 = buildBand(timestral?.p10, timestral?.p90, horizon);
  const ctxSegs = buildPolyline(ctxSlice, 0, visCtx);
  const truthSegs = buildPolyline(holdout, visCtx, horizon);
  const tmSegs = buildPolyline(timestral?.p50, visCtx, horizon);
  const ptSegs = buildPolyline(patchtst, visCtx, horizon);
  const mxSegs = buildPolyline(patchtsmixer, visCtx, horizon);

  const anomCircles = (anomalies?.flags || [])
    .filter((f) => f.step <= horizon)
    .slice(0, 24)
    .map((f) => {
      const cx = xAt(visCtx + f.step - 1).toFixed(1);
      const cy = yAt(f.actual).toFixed(1);
      const col = f.severity === "critical" ? "rgb(180 35 24)" : "rgb(138 90 0)";
      return `<circle cx="${cx}" cy="${cy}" r="5" fill="none" stroke="${col}" stroke-width="2" />`;
    });

  return [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${escapeXml(title)} forecast chart">`,
    `<rect width="${W}" height="${H}" fill="rgb(249 248 244)" />`,
    `<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="rgb(255 255 255)" stroke="rgb(226 221 211)" />`,
    `<rect x="${splitX}" y="${padT}" width="${(W - padR - Number(splitX)).toFixed(1)}" height="${plotH}" fill="rgb(63 53 232 / 0.04)" />`,
    ...gridLines,
    `<line x1="${splitX}" y1="${padT}" x2="${splitX}" y2="${H - padB}" stroke="rgb(133 126 116)" stroke-width="1.5" />`,
    fan95 ? `<path d="${fan95}" fill="rgb(138 90 0 / 0.14)" />` : "",
    fan80 ? `<path d="${fan80}" fill="rgb(138 90 0 / 0.24)" />` : "",
    ...ctxSegs.map((pts) => `<polyline fill="none" stroke="rgb(25 24 22)" stroke-width="2" points="${pts}" />`),
    ...truthSegs.map((pts) => `<polyline fill="none" stroke="rgb(21 108 50)" stroke-width="2" points="${pts}" />`),
    ...ptSegs.map((pts) => `<polyline fill="none" stroke="rgb(63 53 232)" stroke-width="2.2" points="${pts}" />`),
    ...mxSegs.map((pts) => `<polyline fill="none" stroke="rgb(180 35 24)" stroke-width="2" points="${pts}" />`),
    ...tmSegs.map((pts) => `<polyline fill="none" stroke="rgb(138 90 0)" stroke-width="2.2" points="${pts}" />`),
    ...anomCircles,
    `<text x="${padL}" y="30" font-family="Georgia, serif" font-size="18" fill="rgb(25 24 22)">${escapeXml(title)} — ${escapeXml(channelLabel)}${unit ? ` (${escapeXml(unit)})` : ""}</text>`,
    `<text x="${W - padR}" y="30" text-anchor="end" font-family="ui-monospace, Menlo, monospace" font-size="11" fill="rgb(87 83 78)">512 -> ${horizon} · Timestral-5M + Granite PatchTST + Granite PatchTSMixer · CPU WASM</text>`,
    `<text x="${padL}" y="${H - 24}" font-family="ui-monospace, Menlo, monospace" font-size="11" fill="rgb(87 83 78)">Observed (black) · Holdout Truth (green) · PatchTST (indigo) · PatchTSMixer (crimson) · Timestral p50 + 80%/95% fan (amber)</text>`,
    `</svg>`,
  ]
    .filter(Boolean)
    .join("\n");
}

export function buildBenchmarkReportJson({
  presetId,
  datasetTitle,
  channelLabel,
  unit,
  horizon,
  editCount = 0,
  missingCount = 0,
  leaderboard = [],
  anomalies = null,
  diagnostics = {},
  walkForwardMode = "single-origin",
} = {}) {
  const report = {
    schema: "webai.forecast-lab-report.v1",
    generatedAt: new Date().toISOString(),
    sourcePreset: sanitizeReportText(presetId),
    datasetTitle: sanitizeReportText(datasetTitle),
    channelLabel: sanitizeReportText(channelLabel),
    unit: sanitizeReportText(unit),
    contextLength: CONTEXT_LENGTH,
    horizon,
    walkForwardMode,
    userPerturbations: {
      editOperations: editCount,
      missingContextSteps: missingCount,
    },
    models: {
      timestral5m: {
        id: TIMESTRAL_MODEL_ID,
        upstream: TIMESTRAL_UPSTREAM_ID,
        sizeMB: TIMESTRAL_SIZE_MB,
        dtype: TIMESTRAL_DTYPE,
        runtime: TIMESTRAL_RUNTIME,
        license: TIMESTRAL_LICENSE,
        inferMs: diagnostics.timestralMs ?? null,
        nanCount: diagnostics.timestralNan ?? 0,
      },
      granitePatchTST: {
        id: PATCHTST_MODEL_ID,
        upstream: PATCHTST_UPSTREAM_ID,
        sizeMB: PATCHTST_SIZE_MB,
        dtype: PATCHTST_DTYPE,
        runtime: PATCHTST_RUNTIME,
        license: PATCHTST_LICENSE,
        inferMs: diagnostics.patchtstMs ?? null,
        nanCount: diagnostics.patchtstNan ?? 0,
      },
      granitePatchTSMixer: {
        id: PATCHTSMIXER_MODEL_ID,
        upstream: PATCHTSMIXER_UPSTREAM_ID,
        sizeMB: PATCHTSMIXER_SIZE_MB,
        dtype: PATCHTSMIXER_DTYPE,
        runtime: PATCHTSMIXER_RUNTIME,
        license: PATCHTSMIXER_LICENSE,
        inferMs: diagnostics.patchtsmixerMs ?? null,
        nanCount: diagnostics.patchtsmixerNan ?? 0,
      },
    },
    leaderboard: leaderboard.map((row) => ({
      rank: row.rank,
      id: row.id,
      name: sanitizeReportText(row.name),
      architecture: sanitizeReportText(row.architecture),
      mae: Number(row.mae.toFixed(4)),
      rmse: Number(row.rmse.toFixed(4)),
      smape: Number(row.smape.toFixed(2)),
      skillPct: row.skillPct != null ? Number(row.skillPct.toFixed(2)) : null,
      coverage80: row.coverage80 != null ? Number((row.coverage80 * 100).toFixed(1)) : null,
      coverage95: row.coverage95 != null ? Number((row.coverage95 * 100).toFixed(1)) : null,
      inferMs: row.inferMs,
      originsCount: row.originsCount,
    })),
    anomalies: {
      criticalCount: anomalies?.critCount ?? 0,
      warningCount: anomalies?.warnCount ?? 0,
      breach80Count: anomalies?.breach80Count ?? 0,
      breach95Count: anomalies?.breach95Count ?? 0,
      topFlags: (anomalies?.flags || []).slice(0, 12).map((f) => ({
        step: f.step,
        severity: f.severity,
        direction: f.direction,
        actual: Number(f.actual.toFixed(4)),
        predicted: Number(f.predicted.toFixed(4)),
        zScore: Number(f.zScore.toFixed(2)),
        reason: sanitizeReportText(f.reason),
      })),
    },
  };
  return JSON.stringify(report, null, 2);
}
