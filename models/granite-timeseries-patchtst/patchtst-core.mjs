// Pure, zero-DOM core logic for IBM Granite Time-Series PatchTST
// (ibm-granite/granite-timeseries-patchtst -> onnx-community/granite-timeseries-patchtst).
//
// Grounded directly in the live HF config.json:
//   context_length: 512, prediction_length: 96, num_input_channels: 7,
//   patch_length: 12, patch_stride: 12 -> floor((512 - 12) / 12) + 1 = 42 patches (+1 CLS = 43 tokens),
//   d_model: 128, ffn_dim: 512, num_hidden_layers: 3, num_attention_heads: 16,
//   channel_attention: false, share_embedding: true, share_projection: true, scaling: "std".

export const CONTEXT_LENGTH = 512;
export const PREDICTION_LENGTH = 96;
export const NUM_CHANNELS = 7;
export const PATCH_LENGTH = 12;
export const PATCH_STRIDE = 12;
export const NUM_PATCHES = Math.floor((CONTEXT_LENGTH - PATCH_LENGTH) / PATCH_STRIDE) + 1; // 42
export const NUM_TOKENS = NUM_PATCHES + 1; // 42 patches + 1 [CLS] token = 43
export const D_MODEL = 128;
export const FFN_DIM = 512;
export const NUM_LAYERS = 3;
export const NUM_HEADS = 16;

export const UPSTREAM_MODEL_ID = "ibm-granite/granite-timeseries-patchtst";
export const ONNX_MODEL_ID = "onnx-community/granite-timeseries-patchtst";
export const MODEL_FILE = "onnx/model_quantized.onnx";
export const MODEL_SIZE_BYTES = 773922;
export const MODEL_SIZE_MB = 0.77;

export const TIMESTRAL_HORIZON = 32;
export const TIMESTRAL_NQ = 21;
export const TIMESTRAL_Q_IDX = Object.freeze({
  p05: 1,
  p10: 2,
  p25: 5,
  p50: 10,
  p75: 15,
  p90: 18,
  p95: 19,
});

// ── Deterministic PRNG (Mulberry32) for reproducible telemetry scenarios ──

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

// ── 4 Curated 7-Channel Multivariate Telemetry Scenarios (720 steps each: 512 context + 96 holdout + extra history) ──

function buildEttGridScenario() {
  const N = 720; // 30 days hourly -> allows 3 rolling 96-step origins + 512+96 default split
  const rng = mulberry32(20260701);
  const channels = [
    { name: "HUFL", label: "High Useful Load", unit: "MW", values: new Float64Array(N) },
    { name: "HULL", label: "High Useless Load", unit: "MVAR", values: new Float64Array(N) },
    { name: "MUFL", label: "Mid Useful Load", unit: "MW", values: new Float64Array(N) },
    { name: "MULL", label: "Mid Useless Load", unit: "MVAR", values: new Float64Array(N) },
    { name: "LUFL", label: "Low Useful Load", unit: "MW", values: new Float64Array(N) },
    { name: "LULL", label: "Low Useless Load", unit: "MVAR", values: new Float64Array(N) },
    { name: "OT", label: "Oil Temperature", unit: "°C", values: new Float64Array(N) },
  ];

  let oilTemp = 26.5;
  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const d = Math.floor(t / 24) % 7;
    const wknd = d >= 5 ? 0.86 : 1.0;
    const diurnal = Math.sin((2 * Math.PI * (h - 7)) / 24);
    const evening = 0.55 * Math.sin((4 * Math.PI * (h - 14)) / 24);
    const slow = Math.sin((2 * Math.PI * t) / 168);

    const hufl = (14.2 + 5.8 * diurnal + 2.1 * evening + 1.4 * slow) * wknd + gaussian(rng) * 0.45;
    const hull = 3.2 + 1.15 * Math.cos((2 * Math.PI * (h - 5)) / 24) + 0.35 * slow + gaussian(rng) * 0.16;
    const mufl = 0.72 * hufl + 1.8 * Math.sin((2 * Math.PI * (h - 9)) / 24) + gaussian(rng) * 0.35;
    const mull = 1.9 + 0.65 * diurnal + 0.25 * Math.cos((2 * Math.PI * t) / 84) + gaussian(rng) * 0.12;
    const lufl = 4.6 + 1.7 * diurnal + 0.8 * evening + 0.5 * slow + gaussian(rng) * 0.2;
    const lull = 1.05 + 0.38 * Math.sin((2 * Math.PI * (h - 3)) / 24) + gaussian(rng) * 0.08;

    // Oil temperature integrates transformer load with thermal lag + ambient wave
    const targetTemp = 21.5 + 0.68 * hufl + 2.6 * Math.sin((2 * Math.PI * (h - 10)) / 24) + 1.8 * slow;
    oilTemp = oilTemp * 0.82 + targetTemp * 0.18 + gaussian(rng) * 0.22;

    channels[0].values[t] = hufl;
    channels[1].values[t] = hull;
    channels[2].values[t] = mufl;
    channels[3].values[t] = mull;
    channels[4].values[t] = lufl;
    channels[5].values[t] = lull;
    channels[6].values[t] = oilTemp;
  }

  return {
    id: "ett-grid",
    title: "Grid & Transformer Load (ETTh1-style)",
    subtitle: "7 hourly power-grid sensors · HUFL..OT",
    cadence: "1h",
    seasonPeriod: 24,
    defaultChannel: 6, // OT (Oil Temperature)
    description:
      "Mirrors IBM's ETTh1 pretraining schema: six electrical load channels (HUFL, HULL, MUFL, MULL, LUFL, LULL) coupled with thermal-lagged transformer Oil Temperature (OT).",
    channels,
  };
}

function buildServerFleetScenario() {
  const N = 720;
  const rng = mulberry32(20260702);
  const channels = [
    { name: "CPU", label: "CPU Utilization", unit: "%", values: new Float64Array(N) },
    { name: "RAM", label: "Memory Used", unit: "GB", values: new Float64Array(N) },
    { name: "LAT", label: "p95 Latency", unit: "ms", values: new Float64Array(N) },
    { name: "IOPS", label: "NVMe Disk IOPS", unit: "k/s", values: new Float64Array(N) },
    { name: "NET", label: "Network Egress", unit: "Mbps", values: new Float64Array(N) },
    { name: "RPS", label: "Request Rate", unit: "k/s", values: new Float64Array(N) },
    { name: "QUE", label: "Worker Queue", unit: "jobs", values: new Float64Array(N) },
  ];

  let ram = 46.0;
  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const d = Math.floor(t / 24) % 7;
    const biz = d < 5 ? 1.0 : 0.72;
    const wave = 0.5 + 0.5 * Math.sin((2 * Math.PI * (h - 8)) / 24);
    const noonBump = Math.exp(-0.5 * ((h - 14) / 3.2) ** 2);
    const drift = (t / N) * 4.5;

    // Include a clean release traffic surge in the final holdout window (around t = 655..668)
    // so the backtester & anomaly detector discover genuine live breaches!
    const surge = t >= 652 && t <= 666 ? Math.sin(((t - 652) / 14) * Math.PI) : 0;

    const rps = Math.max(1.2, (8.5 + 16.5 * wave + 6.2 * noonBump) * biz + drift * 0.4 + 14.0 * surge + gaussian(rng) * 0.55);
    const cpu = Math.min(98, Math.max(8, 18 + 2.15 * rps + 3.5 * Math.sin((2 * Math.PI * t) / 12) + gaussian(rng) * 1.1));
    // Sawtooth memory growth with periodic GC/deploy drops every 96 steps
    ram = ram + 0.14 + 0.015 * rps - (t % 96 === 0 ? 11.5 : 0);
    ram = Math.max(38, Math.min(78, ram + gaussian(rng) * 0.25));
    const lat = Math.max(6, 12 + 0.42 * cpu + 22 * Math.max(0, (cpu - 68) / 30) ** 2 + 24 * surge + gaussian(rng) * 0.9);
    const iops = Math.max(0.8, 3.4 + 0.48 * rps + 1.8 * Math.cos((2 * Math.PI * (h - 2)) / 24) + gaussian(rng) * 0.3);
    const net = Math.max(40, 140 + 18.5 * rps + 25 * Math.sin((2 * Math.PI * t) / 48) + gaussian(rng) * 7.5);
    const que = Math.max(0, 4 + 0.65 * Math.max(0, cpu - 32) + 36 * surge + gaussian(rng) * 1.4);

    channels[0].values[t] = cpu;
    channels[1].values[t] = ram;
    channels[2].values[t] = lat;
    channels[3].values[t] = iops;
    channels[4].values[t] = net;
    channels[5].values[t] = rps;
    channels[6].values[t] = que;
  }

  return {
    id: "server-fleet",
    title: "Server Fleet Telemetry",
    subtitle: "7 cluster metrics · CPU, RAM, p95, IOPS",
    cadence: "1h",
    seasonPeriod: 24,
    defaultChannel: 0, // CPU
    description:
      "Production microservices cluster across 7 synchronized SRE telemetry streams with business-hour peaks, periodic memory release cycles, and a release surge in the holdout tail.",
    channels,
  };
}

function buildWeatherArrayScenario() {
  const N = 720;
  const rng = mulberry32(20260703);
  const channels = [
    { name: "SOL", label: "Solar Irradiance", unit: "W/m²", values: new Float64Array(N) },
    { name: "WND", label: "Wind Speed", unit: "m/s", values: new Float64Array(N) },
    { name: "TMP", label: "Ambient Temp", unit: "°C", values: new Float64Array(N) },
    { name: "HUM", label: "Rel. Humidity", unit: "%", values: new Float64Array(N) },
    { name: "PRS", label: "Barometric Press.", unit: "hPa", values: new Float64Array(N) },
    { name: "PV", label: "Solar Array Out", unit: "kW", values: new Float64Array(N) },
    { name: "TRB", label: "Wind Turbine Gen", unit: "kW", values: new Float64Array(N) },
  ];

  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const front = Math.sin((2 * Math.PI * t) / 144);
    const cloud = 0.84 + 0.16 * Math.cos((2 * Math.PI * t) / 72);
    const dayArc = Math.max(0, Math.sin((Math.PI * (h - 6)) / 12));
    const sol = h >= 6 && h <= 18 ? Math.max(0, 820 * dayArc * cloud + gaussian(rng) * 18) : Math.max(0, gaussian(rng) * 1.5);
    const wnd = Math.max(1.2, 6.8 + 2.4 * Math.sin((2 * Math.PI * (h - 13)) / 24) + 1.9 * front + gaussian(rng) * 0.45);
    const tmp = 17.5 + 6.4 * Math.sin((2 * Math.PI * (h - 9)) / 24) + 2.1 * front + gaussian(rng) * 0.3;
    const hum = Math.min(96, Math.max(24, 68 - 18 * Math.sin((2 * Math.PI * (h - 9)) / 24) - 5 * front + gaussian(rng) * 1.4));
    const prs = 1013.2 - 5.4 * front + 0.9 * Math.cos((2 * Math.PI * h) / 12) + gaussian(rng) * 0.25;
    const pv = Math.max(0, sol * 0.145 * (1 - Math.max(0, tmp - 22) * 0.004) + gaussian(rng) * 1.2);
    const trb = Math.max(0, Math.min(180, 1.35 * Math.pow(Math.min(wnd, 12), 2.1) + gaussian(rng) * 2.4));

    channels[0].values[t] = sol;
    channels[1].values[t] = wnd;
    channels[2].values[t] = tmp;
    channels[3].values[t] = hum;
    channels[4].values[t] = prs;
    channels[5].values[t] = pv;
    channels[6].values[t] = trb;
  }

  return {
    id: "weather-array",
    title: "Solar & Wind Weather Array",
    subtitle: "7 renewable energy & meteorological feeds",
    cadence: "1h",
    seasonPeriod: 24,
    defaultChannel: 5, // PV
    description:
      "Co-located microgrid weather station and renewable generation telemetry: sharp daytime solar bell curves paired with synoptic wind-front waves and barometric drift.",
    channels,
  };
}

function buildBuildingHvacScenario() {
  const N = 720;
  const rng = mulberry32(20260704);
  const channels = [
    { name: "SUP", label: "Supply Air Temp", unit: "°C", values: new Float64Array(N) },
    { name: "RET", label: "Return Air Temp", unit: "°C", values: new Float64Array(N) },
    { name: "CO2", label: "Zone CO₂", unit: "ppm", values: new Float64Array(N) },
    { name: "CHL", label: "Chiller Power", unit: "kW", values: new Float64Array(N) },
    { name: "CFM", label: "Airflow Rate", unit: "CFM", values: new Float64Array(N) },
    { name: "OUT", label: "Outside Temp", unit: "°C", values: new Float64Array(N) },
    { name: "RH", label: "Indoor Humidity", unit: "%RH", values: new Float64Array(N) },
  ];

  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const d = Math.floor(t / 24) % 7;
    const occupied = d < 5 && h >= 8 && h <= 18 ? 1 : 0;
    const occSmooth = d < 5 ? Math.exp(-0.5 * ((h - 13) / 3.6) ** 2) : 0.12;
    const out = 21.0 + 7.2 * Math.sin((2 * Math.PI * (h - 9)) / 24) + 1.8 * Math.sin((2 * Math.PI * t) / 168) + gaussian(rng) * 0.35;

    // Cooling damper fault in final holdout window (t = 668..685)
    const fault = t >= 668 && t <= 685 ? Math.sin(((t - 668) / 17) * Math.PI) : 0;

    const co2 = 425 + 460 * occSmooth + 65 * occupied + 180 * fault + gaussian(rng) * 12;
    const cfm = 1200 + 2100 * occSmooth + 320 * Math.max(0, out - 24) / 6 + gaussian(rng) * 35;
    const sup = 13.8 - 1.4 * occSmooth + 3.2 * fault + gaussian(rng) * 0.18;
    const ret = 21.8 + 1.5 * occSmooth + 0.18 * (out - 21) + 2.8 * fault + gaussian(rng) * 0.16;
    const chl = Math.max(12, 24 + 52 * occSmooth + 3.8 * Math.max(0, out - 18) + 28 * fault + gaussian(rng) * 1.6);
    const rh = Math.min(72, Math.max(34, 48 + 7 * Math.sin((2 * Math.PI * (h - 5)) / 24) - 4 * occSmooth + gaussian(rng) * 0.8));

    channels[0].values[t] = sup;
    channels[1].values[t] = ret;
    channels[2].values[t] = co2;
    channels[3].values[t] = chl;
    channels[4].values[t] = cfm;
    channels[5].values[t] = out;
    channels[6].values[t] = rh;
  }

  return {
    id: "building-hvac",
    title: "Smart Building HVAC",
    subtitle: "7 zone sensors · CO₂, Chiller, Airflow",
    cadence: "1h",
    seasonPeriod: 24,
    defaultChannel: 3, // Chiller Power
    description:
      "Commercial smart-building air handler tracking occupancy-driven CO₂, supply/return temperatures, chiller kW, and an injected damper fault during the final holdout horizon.",
    channels,
  };
}

export const SCENARIOS = Object.freeze([
  buildEttGridScenario(),
  buildServerFleetScenario(),
  buildWeatherArrayScenario(),
  buildBuildingHvacScenario(),
]);

export function getScenarioById(id) {
  return SCENARIOS.find((s) => s.id === id) || SCENARIOS[0];
}

/**
 * Extract the default 512-step context + 96-step holdout split from a scenario (using its tail
 * so the holdout reflects the most recent 96 observations).
 */
export function splitScenarioWindow(scenario, splitIndex = null) {
  const totalLen = scenario.channels[0].values.length;
  const maxSplit = Math.max(CONTEXT_LENGTH, totalLen - PREDICTION_LENGTH);
  const split = splitIndex == null
    ? Math.min(maxSplit, totalLen - PREDICTION_LENGTH)
    : Math.max(16, Math.min(totalLen - 1, Math.round(splitIndex)));

  const start = Math.max(0, split - CONTEXT_LENGTH);
  const horizon = Math.min(PREDICTION_LENGTH, totalLen - split);

  const contextByChannel = scenario.channels.map((ch) => ch.values.slice(start, split));
  const holdoutByChannel = scenario.channels.map((ch) => ch.values.slice(split, split + horizon));

  return {
    splitIndex: split,
    startIndex: start,
    horizon,
    contextByChannel,
    holdoutByChannel,
  };
}

// ── Tensor Packing, Missing-Value Imputation & Padding (1..7 channels -> [1, 512, 7]) ──

/**
 * Impute non-finite entries in a 1D array using linear interpolation (with edge clamping).
 * Returns { values: Float64Array, imputedCount: number }.
 */
export function imputeChannelLinear(input) {
  const n = input.length;
  const out = new Float64Array(n);
  let imputedCount = 0;

  let firstFinite = -1;
  for (let i = 0; i < n; i++) {
    const v = Number(input[i]);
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

  let prevIdx = firstFinite;
  for (let i = firstFinite + 1; i < n; i++) {
    if (Number.isFinite(out[i])) {
      const gap = i - prevIdx;
      if (gap > 1) {
        const v0 = out[prevIdx];
        const v1 = out[i];
        for (let k = 1; k < gap; k++) {
          out[prevIdx + k] = v0 + ((v1 - v0) * k) / gap;
        }
      }
      prevIdx = i;
    }
  }
  for (let i = prevIdx + 1; i < n; i++) out[i] = out[prevIdx];

  return { values: out, imputedCount };
}

/**
 * Pad or slice a 1D channel to exactly targetLen (default 512).
 * Short series are left-padded via reflected/tiled prefix anchored cleanly at the start so
 * PatchTST's internal scaling:"std" preserves the true mean & variance.
 */
export function fitChannelLength(arr, targetLen = CONTEXT_LENGTH) {
  const n = arr.length;
  if (n === targetLen) {
    return { values: Float64Array.from(arr), paddedSteps: 0 };
  }
  if (n > targetLen) {
    return { values: Float64Array.from(arr.slice(n - targetLen)), paddedSteps: 0 };
  }
  const out = new Float64Array(targetLen);
  const pad = targetLen - n;
  // Left-pad by tiling backwards/forwards cyclically from the series to preserve seasonality & std
  for (let i = 0; i < pad; i++) {
    const distFromStart = pad - i;
    const srcIdx = ((n - (distFromStart % Math.max(1, n))) % Math.max(1, n));
    out[i] = arr[srcIdx];
  }
  out.set(arr, pad);
  return { values: out, paddedSteps: pad };
}

/**
 * Prepare 1..7 channels into a row-major Float32Array of shape [1, 512, 7] (`past_values`).
 * Discloses any channel padding (when <7 input channels), length left-padding (when <512 steps),
 * and missing-value imputation honestly.
 *
 * Unused channel slots (c >= activeChannelCount) mirror active channels `c % activeChannelCount`
 * so `scaling: "std"` always sees non-zero variance and `q8` dynamic activation range never distorts.
 */
export function packPastValues(channelsInput) {
  if (!Array.isArray(channelsInput) || channelsInput.length === 0) {
    throw new Error("Expected at least 1 channel of numeric time-series data.");
  }
  const activeChannelCount = Math.min(NUM_CHANNELS, channelsInput.length);
  const droppedChannelCount = Math.max(0, channelsInput.length - NUM_CHANNELS);

  const fittedActive = [];
  let totalImputed = 0;
  let maxPaddedSteps = 0;

  for (let c = 0; c < activeChannelCount; c++) {
    const raw = channelsInput[c];
    if (!raw || raw.length === 0) {
      throw new Error(`Channel ${c + 1} is empty.`);
    }
    const { values: clean, imputedCount } = imputeChannelLinear(raw);
    const { values: fitted, paddedSteps } = fitChannelLength(clean, CONTEXT_LENGTH);
    totalImputed += imputedCount;
    maxPaddedSteps = Math.max(maxPaddedSteps, paddedSteps);
    fittedActive.push(fitted);
  }

  const paddedChannelIndices = [];
  const full7 = new Array(NUM_CHANNELS);
  for (let c = 0; c < NUM_CHANNELS; c++) {
    if (c < activeChannelCount) {
      full7[c] = fittedActive[c];
    } else {
      paddedChannelIndices.push(c);
      full7[c] = fittedActive[c % activeChannelCount];
    }
  }

  // Row-major [1, 512, 7]: index = t * 7 + c
  const flat = new Float32Array(CONTEXT_LENGTH * NUM_CHANNELS);
  for (let t = 0; t < CONTEXT_LENGTH; t++) {
    const rowOff = t * NUM_CHANNELS;
    for (let c = 0; c < NUM_CHANNELS; c++) {
      flat[rowOff + c] = full7[c][t];
    }
  }

  const channelStats = full7.map((arr) => computeBasicStats(arr));

  return {
    pastValues: flat,
    dims: [1, CONTEXT_LENGTH, NUM_CHANNELS],
    activeChannelCount,
    droppedChannelCount,
    paddedChannelIndices,
    paddedSteps: maxPaddedSteps,
    imputedCount: totalImputed,
    context7: full7,
    channelStats,
  };
}

/**
 * Unpack row-major [1, 96, 7] prediction_outputs tensor into 7 Float32Arrays of length 96.
 */
export function unpackPredictions(flatPreds, horizon = PREDICTION_LENGTH, numChannels = NUM_CHANNELS) {
  const expected = horizon * numChannels;
  if (!flatPreds || flatPreds.length < expected) {
    throw new Error(`Expected at least ${expected} prediction values, got ${flatPreds?.length ?? 0}.`);
  }
  const byChannel = Array.from({ length: numChannels }, () => new Float32Array(horizon));
  let nanCount = 0;
  for (let h = 0; h < horizon; h++) {
    const rowOff = h * numChannels;
    for (let c = 0; c < numChannels; c++) {
      const v = flatPreds[rowOff + c];
      if (!Number.isFinite(v)) nanCount++;
      byChannel[c][h] = v;
    }
  }
  return { byChannel, nanCount };
}

export function computeBasicStats(arr) {
  let sum = 0;
  let count = 0;
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    const v = Number(arr[i]);
    if (!Number.isFinite(v)) continue;
    sum += v;
    count++;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (count === 0) return { mean: 0, std: 1, min: 0, max: 0, count: 0 };
  const mean = sum / count;
  let sq = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = Number(arr[i]);
    if (!Number.isFinite(v)) continue;
    sq += (v - mean) ** 2;
  }
  const std = Math.sqrt(sq / count) || 1e-5;
  return { mean, std, min, max, count };
}

// ── Patch-12 Tokenization Inspector (for Basics "Inside PatchTST") ──

/**
 * Compute the 42 non-overlapping Patch-12 tokens from a 512-step channel,
 * matching PatchTST's `patch_length: 12, patch_stride: 12, scaling: "std"` configuration.
 */
export function computePatchTokens(channel512) {
  const stats = computeBasicStats(channel512);
  const patches = [];
  for (let p = 0; p < NUM_PATCHES; p++) {
    const start = p * PATCH_STRIDE;
    const end = start + PATCH_LENGTH;
    let sum = 0;
    let sq = 0;
    let min = Infinity;
    let max = -Infinity;
    for (let t = start; t < end; t++) {
      const v = channel512[t] ?? 0;
      sum += v;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const mean = sum / PATCH_LENGTH;
    for (let t = start; t < end; t++) {
      const d = (channel512[t] ?? 0) - mean;
      sq += d * d;
    }
    const std = Math.sqrt(sq / PATCH_LENGTH);
    const zMean = (mean - stats.mean) / Math.max(stats.std, 1e-5);
    const energy = std / Math.max(stats.std, 1e-5);
    patches.push({ index: p, start, end: end - 1, mean, std, min, max, zMean, energy });
  }
  return {
    patchLength: PATCH_LENGTH,
    patchStride: PATCH_STRIDE,
    numPatches: NUM_PATCHES,
    numTokensWithCls: NUM_TOKENS,
    unusedTailSteps: CONTEXT_LENGTH - (NUM_PATCHES * PATCH_STRIDE),
    channelMean: stats.mean,
    channelStd: stats.std,
    patches,
  };
}

// ── Seasonal Naive Persistence Baseline & Forecast Metrics ──

/**
 * Seasonal persistence baseline: repeats the last `seasonPeriod` (default 24) observed steps
 * across the 96-step forecast horizon.
 */
export function seasonalNaiveChannel(contextArr, horizon = PREDICTION_LENGTH, seasonPeriod = 24) {
  const out = new Float32Array(horizon);
  const n = contextArr.length;
  const period = Math.max(1, Math.min(seasonPeriod, n));
  for (let h = 0; h < horizon; h++) {
    const srcIdx = n - period + (h % period);
    out[h] = Number(contextArr[srcIdx] ?? 0);
  }
  return out;
}

export function seasonalNaiveForecast(contextByChannel, horizon = PREDICTION_LENGTH, seasonPeriod = 24) {
  return contextByChannel.map((ch) => seasonalNaiveChannel(ch, horizon, seasonPeriod));
}

/**
 * Evaluate MAE, RMSE, sMAPE (%), Bias, Naive MAE, and Skill Gain for a single channel.
 */
export function evaluateChannelMetrics(actual, predicted, naivePred = null) {
  const n = Math.min(actual?.length ?? 0, predicted?.length ?? 0);
  if (n === 0) return null;

  let absErr = 0;
  let sqErr = 0;
  let smapeSum = 0;
  let biasSum = 0;
  let naiveAbs = 0;
  let naiveCount = 0;
  let count = 0;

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
    count++;
  }
  if (count === 0) return null;

  const mae = absErr / count;
  const rmse = Math.sqrt(sqErr / count);
  const smape = (smapeSum / count) * 100;
  const bias = biasSum / count;
  const naiveMae = naiveCount > 0 ? naiveAbs / naiveCount : null;
  const skillGain = naiveMae != null && mae > 1e-9 ? naiveMae / mae : null;

  return { count, mae, rmse, smape, bias, naiveMae, skillGain };
}

export function evaluateMultivariateMetrics(actualByCh, predByCh, naiveByCh = null, activeCount = NUM_CHANNELS) {
  const k = Math.min(activeCount, actualByCh.length, predByCh.length);
  const perChannel = [];
  let smapeSum = 0;
  let validCount = 0;
  let skillSum = 0;
  let skillCount = 0;
  let winCount = 0;

  for (let c = 0; c < k; c++) {
    const m = evaluateChannelMetrics(actualByCh[c], predByCh[c], naiveByCh ? naiveByCh[c] : null);
    perChannel.push(m);
    if (m) {
      smapeSum += m.smape;
      validCount++;
      if (m.skillGain != null && Number.isFinite(m.skillGain)) {
        skillSum += m.skillGain;
        skillCount++;
        if (m.skillGain >= 1.0) winCount++;
      }
    }
  }

  return {
    perChannel,
    meanSmape: validCount ? smapeSum / validCount : null,
    meanSkillGain: skillCount ? skillSum / skillCount : null,
    winsOverNaive: winCount,
    activeCount: k,
  };
}

// ── Channel Independence Measurement (Basics Lab) ──

/**
 * Inject a controlled perturbation into one channel of a packed [1, 512, 7] tensor (returns a copy).
 */
export function applyChannelShock(pastValues, channelIndex, {
  kind = "spike",
  sigma = 3.0,
  channelStd = 1.0,
  startStep = 464,
  endStep = 511,
} = {}) {
  const out = pastValues.slice();
  const s0 = Math.max(0, Math.min(CONTEXT_LENGTH - 1, Math.round(startStep)));
  const s1 = Math.max(s0, Math.min(CONTEXT_LENGTH - 1, Math.round(endStep)));
  const amp = sigma * Math.max(channelStd, 1e-4);
  const span = Math.max(1, s1 - s0);

  for (let t = s0; t <= s1; t++) {
    const idx = t * NUM_CHANNELS + channelIndex;
    const u = (t - s0) / span;
    if (kind === "spike") {
      out[idx] += amp * Math.sin(u * Math.PI);
    } else if (kind === "step") {
      out[idx] += amp;
    } else if (kind === "outage") {
      // Drop toward channel baseline minus shock
      out[idx] -= amp;
    } else if (kind === "oscillation") {
      out[idx] += amp * Math.sin(u * Math.PI * 6);
    }
  }
  return out;
}

/**
 * Compare baseline vs perturbed [1, 96, 7] forecasts to quantify channel independence.
 */
export function measureChannelIndependence(baseByCh, perturbedByCh, targetChannel, channelStats) {
  const perChannel = [];
  let maxOtherRatio = 0;
  let targetMaxDelta = 0;
  let targetNormDelta = 0;

  for (let c = 0; c < NUM_CHANNELS; c++) {
    let maxAbs = 0;
    let sumAbs = 0;
    const n = Math.min(baseByCh[c].length, perturbedByCh[c].length);
    for (let h = 0; h < n; h++) {
      const d = Math.abs(perturbedByCh[c][h] - baseByCh[c][h]);
      if (d > maxAbs) maxAbs = d;
      sumAbs += d;
    }
    const meanAbs = n ? sumAbs / n : 0;
    const std = Math.max(channelStats?.[c]?.std ?? 1, 1e-5);
    const normMaxPct = (maxAbs / std) * 100;
    const isTarget = c === targetChannel;
    if (isTarget) {
      targetMaxDelta = maxAbs;
      targetNormDelta = normMaxPct;
    } else if (normMaxPct > maxOtherRatio) {
      maxOtherRatio = normMaxPct;
    }
    perChannel.push({ channel: c, isTarget, maxAbs, meanAbs, normMaxPct });
  }

  return {
    targetChannel,
    targetMaxDelta,
    targetNormDelta,
    maxOtherNormPct: maxOtherRatio,
    isolationRatio: maxOtherRatio > 1e-9 ? targetNormDelta / maxOtherRatio : Infinity,
    perChannel,
  };
}

// ── Z-Score Residual Anomaly Detector (Practical Route) ──

/**
 * Detect residual anomalies where actuals diverge from PatchTST's point forecast.
 * Uses robust MAD-scaled residual sigma floored at 12% of context std so flat segments
 * don't produce spurious infinite z-scores.
 */
export function detectResidualAnomalies(actual, predicted, contextStd = 1.0, {
  warnZ = 2.0,
  critZ = 3.0,
} = {}) {
  const n = Math.min(actual?.length ?? 0, predicted?.length ?? 0);
  if (n === 0) return { sigma: 0, anomalies: [], warnCount: 0, critCount: 0 };

  const residuals = [];
  for (let i = 0; i < n; i++) {
    const a = Number(actual[i]);
    const p = Number(predicted[i]);
    if (Number.isFinite(a) && Number.isFinite(p)) {
      residuals.push(a - p);
    }
  }
  if (residuals.length === 0) return { sigma: 0, anomalies: [], warnCount: 0, critCount: 0 };

  const sorted = [...residuals].sort((a, b) => a - b);
  const med = sorted[Math.floor(sorted.length / 2)];
  const absDev = sorted.map((r) => Math.abs(r - med)).sort((a, b) => a - b);
  const mad = absDev[Math.floor(absDev.length / 2)];
  const madSigma = 1.4826 * mad;
  const sigma = Math.max(madSigma, Math.abs(contextStd) * 0.12, 1e-4);

  const anomalies = [];
  let warnCount = 0;
  let critCount = 0;

  for (let i = 0; i < n; i++) {
    const a = Number(actual[i]);
    const p = Number(predicted[i]);
    if (!Number.isFinite(a) || !Number.isFinite(p)) continue;
    const residual = a - p;
    const z = residual / sigma;
    const absZ = Math.abs(z);
    if (absZ >= warnZ) {
      const severity = absZ >= critZ ? "critical" : "warning";
      if (severity === "critical") critCount++;
      else warnCount++;
      anomalies.push({
        step: i + 1,
        actual: a,
        predicted: p,
        residual,
        zScore: z,
        absZ,
        severity,
      });
    }
  }

  anomalies.sort((a, b) => b.absZ - a.absZ);
  return { sigma, anomalies, warnCount, critCount };
}

// ── Multi-Model Ensemble Comparison: Granite PatchTST (96-step) vs Timestral-5M (32-step 21-quantile) ──

/**
 * Align the overlapping first `horizon` (default 32) steps of Granite PatchTST's forecast against
 * Mistral Timestral-5M's 21-quantile fan (`[32 * 21]` flat array), build a 50/50 ensemble,
 * and evaluate agreement / divergence + holdout MAE.
 */
export function computeEnsembleComparison(patchtstChannelPred, timestralQuantiles, actual = null, horizon = TIMESTRAL_HORIZON) {
  const H = Math.min(
    horizon,
    patchtstChannelPred?.length ?? 0,
    Math.floor((timestralQuantiles?.length ?? 0) / TIMESTRAL_NQ),
  );
  if (H === 0) return null;

  const steps = [];
  const ensemblePred = new Float32Array(H);
  const patchSlice = new Float32Array(H);
  const timP50 = new Float32Array(H);

  let divSum = 0;
  let maxDiv = 0;
  let in80 = 0;
  let in95 = 0;

  for (let i = 0; i < H; i++) {
    const base = i * TIMESTRAL_NQ;
    const pt = Number(patchtstChannelPred[i]);
    const p05 = Number(timestralQuantiles[base + TIMESTRAL_Q_IDX.p05]);
    const p10 = Number(timestralQuantiles[base + TIMESTRAL_Q_IDX.p10]);
    const p50 = Number(timestralQuantiles[base + TIMESTRAL_Q_IDX.p50]);
    const p90 = Number(timestralQuantiles[base + TIMESTRAL_Q_IDX.p90]);
    const p95 = Number(timestralQuantiles[base + TIMESTRAL_Q_IDX.p95]);
    const ens = 0.5 * (pt + p50);
    const diff = pt - p50;
    const absDiff = Math.abs(diff);

    patchSlice[i] = pt;
    timP50[i] = p50;
    ensemblePred[i] = ens;
    divSum += absDiff;
    if (absDiff > maxDiv) maxDiv = absDiff;
    const inside80 = pt >= p10 && pt <= p90;
    const inside95 = pt >= p05 && pt <= p95;
    if (inside80) in80++;
    if (inside95) in95++;

    const actVal = actual && i < actual.length && Number.isFinite(Number(actual[i]))
      ? Number(actual[i])
      : null;

    steps.push({
      step: i + 1,
      actual: actVal,
      patchtst: pt,
      timestralP50: p50,
      timestralP10: p10,
      timestralP90: p90,
      timestralP05: p05,
      timestralP95: p95,
      ensemble: ens,
      divergence: diff,
      inside80,
      inside95,
    });
  }

  const patchMetrics = actual ? evaluateChannelMetrics(actual.slice(0, H), patchSlice) : null;
  const timestralMetrics = actual ? evaluateChannelMetrics(actual.slice(0, H), timP50) : null;
  const ensembleMetrics = actual ? evaluateChannelMetrics(actual.slice(0, H), ensemblePred) : null;

  return {
    horizon: H,
    steps,
    ensemblePred,
    meanAbsDivergence: divSum / H,
    maxAbsDivergence: maxDiv,
    inside80Rate: in80 / H,
    inside95Rate: in95 / H,
    patchMetrics,
    timestralMetrics,
    ensembleMetrics,
  };
}

// ── Multivariate CSV / TSV / JSON Parser (1..7+ numeric columns) ──

function splitDelimitedLine(line, sep) {
  const out = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === sep && !inQuotes) {
      out.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out;
}

/**
 * Parse 1-to-7 (or more) numeric columns from CSV, TSV, or JSON (array of objects, 2D array,
 * or 1D array). Automatically skips non-numeric timestamp/label columns and maps up to 7 numeric
 * channels while disclosing dropped/padded channels cleanly.
 */
export function parseMultivariateInput(text, { fallbackTitle = "Uploaded telemetry" } = {}) {
  const raw = String(text ?? "").trim();
  if (!raw) throw new Error("Input is empty — provide CSV, TSV, or JSON telemetry rows.");

  // Try JSON first
  if (raw.startsWith("[") || raw.startsWith("{")) {
    try {
      const parsed = JSON.parse(raw);
      return parseMultivariateJson(parsed, fallbackTitle);
    } catch {
      // Fall through to delimited parser
    }
  }

  const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (lines.length < 16) {
    throw new Error(`Need at least 16 rows for forecasting (found ${lines.length}).`);
  }

  const sep = lines[0].includes("\t") ? "\t" : (lines[0].includes(",") ? "," : ";");
  const rows = lines.map((l) => splitDelimitedLine(l, sep));
  const firstRowNums = rows[0].filter((c) => c !== "" && Number.isFinite(Number(c))).length;
  const hasHeader = firstRowNums < Math.max(1, Math.ceil(rows[0].length * 0.4));
  const header = hasHeader ? rows[0] : null;
  const dataRows = hasHeader ? rows.slice(1) : rows;
  if (dataRows.length < 16) {
    throw new Error(`Need at least 16 data rows after the header (found ${dataRows.length}).`);
  }

  const colCount = Math.max(...dataRows.map((r) => r.length));
  const numericCols = [];
  for (let c = 0; c < colCount; c++) {
    let valid = 0;
    for (let r = 0; r < dataRows.length; r++) {
      const cell = (dataRows[r][c] ?? "").trim();
      if (cell !== "" && Number.isFinite(Number(cell))) valid++;
    }
    if (valid >= Math.max(12, Math.floor(dataRows.length * 0.5))) {
      numericCols.push(c);
    }
  }
  if (numericCols.length === 0) {
    throw new Error("No numeric telemetry columns detected in CSV/TSV input.");
  }

  const keptCols = numericCols.slice(0, NUM_CHANNELS);
  const droppedColumns = numericCols.slice(NUM_CHANNELS).map((c) => (header?.[c] || `Col ${c + 1}`));
  const channels = keptCols.map((c, idx) => {
    const values = new Float64Array(dataRows.length);
    for (let r = 0; r < dataRows.length; r++) {
      const cell = (dataRows[r][c] ?? "").trim();
      if (!cell || /^(nan|null|na|n\/a)$/i.test(cell)) {
        values[r] = Number.NaN;
      } else {
        const v = Number(cell);
        values[r] = Number.isFinite(v) ? v : Number.NaN;
      }
    }
    const colLabel = (header?.[c] || `Channel ${idx + 1}`).trim();
    return {
      name: colLabel.slice(0, 12),
      label: colLabel,
      unit: "",
      values,
    };
  });

  return {
    title: fallbackTitle,
    rowCount: dataRows.length,
    activeChannelCount: channels.length,
    droppedColumns,
    channels,
  };
}

function parseMultivariateJson(parsed, fallbackTitle) {
  // Format A: { channels: [{ name, values }] }
  if (parsed && !Array.isArray(parsed) && Array.isArray(parsed.channels)) {
    const kept = parsed.channels.slice(0, NUM_CHANNELS);
    if (!kept.length) throw new Error("JSON channels array is empty.");
    const rowCount = Math.min(...kept.map((c) => (Array.isArray(c.values) ? c.values.length : 0)));
    if (rowCount < 16) throw new Error(`Need at least 16 timesteps per channel (found ${rowCount}).`);
    return {
      title: parsed.title || fallbackTitle,
      rowCount,
      activeChannelCount: kept.length,
      droppedColumns: parsed.channels.slice(NUM_CHANNELS).map((c, i) => c.name || `Ch ${NUM_CHANNELS + i + 1}`),
      channels: kept.map((c, idx) => ({
        name: String(c.name || `Ch ${idx + 1}`).slice(0, 12),
        label: String(c.label || c.name || `Channel ${idx + 1}`),
        unit: String(c.unit || ""),
        values: Float64Array.from(c.values.slice(0, rowCount), (v) => (v == null ? Number.NaN : Number(v))),
      })),
    };
  }

  if (!Array.isArray(parsed) || parsed.length < 16) {
    throw new Error("JSON input must be an array of at least 16 rows/numbers or { channels: [...] }.");
  }

  // Format B: 1D array of numbers
  if (typeof parsed[0] === "number") {
    return {
      title: fallbackTitle,
      rowCount: parsed.length,
      activeChannelCount: 1,
      droppedColumns: [],
      channels: [{
        name: "Value",
        label: "Value",
        unit: "",
        values: Float64Array.from(parsed, (v) => (v == null ? Number.NaN : Number(v))),
      }],
    };
  }

  // Format C: 2D array of rows [[c0, c1, ...], ...]
  if (Array.isArray(parsed[0])) {
    const colCount = Math.min(NUM_CHANNELS, parsed[0].length);
    const channels = Array.from({ length: colCount }, (_, c) => ({
      name: `Ch ${c + 1}`,
      label: `Channel ${c + 1}`,
      unit: "",
      values: Float64Array.from(parsed, (row) => (row?.[c] == null ? Number.NaN : Number(row[c]))),
    }));
    return {
      title: fallbackTitle,
      rowCount: parsed.length,
      activeChannelCount: channels.length,
      droppedColumns: [],
      channels,
    };
  }

  // Format D: Array of row objects [{ t, ch0, ch1, ... }]
  if (typeof parsed[0] === "object" && parsed[0] !== null) {
    const keys = Object.keys(parsed[0]).filter((k) => {
      let valid = 0;
      for (const row of parsed) {
        if (row?.[k] != null && row[k] !== "" && Number.isFinite(Number(row[k]))) valid++;
      }
      return valid >= Math.max(12, Math.floor(parsed.length * 0.5));
    });
    if (!keys.length) throw new Error("No numeric properties found in JSON object array.");
    const kept = keys.slice(0, NUM_CHANNELS);
    const channels = kept.map((k) => ({
      name: k.slice(0, 12),
      label: k,
      unit: "",
      values: Float64Array.from(parsed, (row) => (row?.[k] == null || row[k] === "" ? Number.NaN : Number(row[k]))),
    }));
    return {
      title: fallbackTitle,
      rowCount: parsed.length,
      activeChannelCount: channels.length,
      droppedColumns: keys.slice(NUM_CHANNELS),
      channels,
    };
  }

  throw new Error("Unsupported JSON telemetry shape.");
}

// ── Formula-Safe RFC 4180 CSV & JSON Exporters ──

const FORMULA_TRIGGER = /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/;

/**
 * Escape one CSV cell per RFC 4180 with OWASP spreadsheet formula-injection neutralization.
 * Preserves pure numeric literals (including negative floats like -12.34) while neutralizing
 * formulas or string cells starting with =, +, -, @, tab, or CR.
 */
export function escapeCsvCell(value) {
  if (typeof value === "number") {
    return Number.isFinite(value) ? String(value) : "";
  }
  let s = value == null ? "" : String(value);
  if (FORMULA_TRIGGER.test(s) && !/^-?\d+(?:\.\d+)?$/.test(s.trim())) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatMultivariateForecastCsv({
  channelNames,
  predByChannel,
  actualByChannel = null,
  horizon = PREDICTION_LENGTH,
  activeCount = NUM_CHANNELS,
  scenarioTitle = "Granite PatchTST",
}) {
  const k = Math.min(activeCount, channelNames.length, predByChannel.length);
  const header = ["step", "dataset"];
  for (let c = 0; c < k; c++) {
    header.push(`${channelNames[c]}_forecast`);
    if (actualByChannel?.[c]) header.push(`${channelNames[c]}_actual`);
  }
  const rows = [header.map(escapeCsvCell).join(",")];
  for (let h = 0; h < horizon; h++) {
    const row = [h + 1, scenarioTitle];
    for (let c = 0; c < k; c++) {
      row.push(Number(predByChannel[c][h]).toFixed(4));
      if (actualByChannel?.[c]) {
        const a = actualByChannel[c][h];
        row.push(Number.isFinite(Number(a)) ? Number(a).toFixed(4) : "");
      }
    }
    rows.push(row.map(escapeCsvCell).join(","));
  }
  return rows.join("\r\n") + "\r\n";
}

export function formatEnsembleCsv(comparison, {
  datasetTitle = "Granite PatchTST + Timestral-5M",
  channelLabel = "Channel 0",
} = {}) {
  const header = [
    "step",
    "dataset",
    "channel",
    "actual",
    "granite_patchtst",
    "timestral_p50",
    "ensemble_50_50",
    "timestral_p10",
    "timestral_p90",
    "timestral_p05",
    "timestral_p95",
    "divergence_pt_minus_tm",
    "inside_80_band",
  ];
  const rows = [header.map(escapeCsvCell).join(",")];
  for (const st of comparison?.steps || []) {
    rows.push(
      [
        st.step,
        datasetTitle,
        channelLabel,
        st.actual != null ? st.actual.toFixed(4) : "",
        st.patchtst.toFixed(4),
        st.timestralP50.toFixed(4),
        st.ensemble.toFixed(4),
        st.timestralP10.toFixed(4),
        st.timestralP90.toFixed(4),
        st.timestralP05.toFixed(4),
        st.timestralP95.toFixed(4),
        st.divergence.toFixed(4),
        st.inside80 ? "true" : "false",
      ].map(escapeCsvCell).join(","),
    );
  }
  return rows.join("\r\n") + "\r\n";
}

/**
 * Compute up to 3 walk-forward rolling origins guaranteed to stay strictly within [minOrigin, maxSplit]
 * with a non-empty holdout horizon even on short 16-40 row CSV uploads.
 */
export function buildRollingWindows(totalLen) {
  const n = Math.max(16, Math.floor(Number(totalLen) || 0));
  const horizon = Math.min(PREDICTION_LENGTH, Math.max(4, Math.floor(n * 0.2)));
  const maxSplit = Math.max(8, n - horizon);
  const minOrigin = Math.min(16, Math.max(4, maxSplit - 2));
  const targetStart = Math.max(minOrigin, Math.min(256, Math.floor(n * 0.45)));
  const stepGap = Math.max(1, Math.min(48, Math.floor((maxSplit - targetStart) / 2)));
  const clampOrigin = (v) => Math.max(minOrigin, Math.min(maxSplit, v));
  const origins = [
    clampOrigin(maxSplit - stepGap * 2),
    clampOrigin(maxSplit - stepGap),
    maxSplit,
  ].filter((v, i, a) => i === 0 || v > a[i - 1]);
  return origins.map((splitIndex) => ({
    splitIndex,
    horizon: Math.min(horizon, Math.max(1, n - splitIndex)),
  }));
}
