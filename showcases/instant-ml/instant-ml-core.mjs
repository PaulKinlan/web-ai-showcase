// Pure, deterministic, zero-DOM core engine for /showcases/instant-ml/
// (Instant ML Studio — Zero-Training Local Forecasting & Tabular Classification).
//
// Orchestrates pure data preparation, ragged-safe CSV/TSV/JSON ingestion, What-If shock
// synthesis, PatchTST [1,512,7] packing & [1,96,7] unpacking, Timestral 21-quantile fan
// extraction, telemetry-to-risk query projection, pipeline status resolution, and OWASP
// formula-safe RFC 4180 CSV + immutable JSON snapshot exporters.
//
// Zero DOM, Worker, or runtime version pin dependencies so every algorithm is unit-testable
// in Node and reusable across instant-ml.js and WebMCP tool handlers.

export const PATCHTST_MODEL_ID = "onnx-community/granite-timeseries-patchtst";
export const TIMESTRAL_MODEL_ID = "onnx-community/Timestral-5M-ONNX";
export const KUMO_MODEL_ID = "onnx-community/kumo-tabular-small-classifier-ONNX";

export const CONTEXT_LENGTH = 512;
export const PATCHTST_HORIZON = 96;
export const PATCHTST_CHANNELS = 7;
export const TIMESTRAL_HORIZON = 32;
export const TIMESTRAL_NQ = 21;
export const SHOCK_WINDOW_STEPS = 48;
export const MAX_KUMO_CONTEXT_ROWS = 144;
export const DISPLAY_HISTORY_STEPS = 128;

export const FORECAST_PACK_SIZE_MB = 22;
export const FULL_STUDIO_SIZE_MB = 138;

export const TIMESTRAL_Q_IDX = Object.freeze({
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

export const STUDIO_STAGES = Object.freeze([
  Object.freeze({
    id: "patchtst",
    order: 1,
    shortName: "Granite PatchTST",
    role: "Multivariate 96-step Forecaster",
    modelId: "onnx-community/granite-timeseries-patchtst",
    upstreamRepo: "ibm-granite/granite-timeseries-patchtst",
    runtime: "transformers",
    dtype: "q8",
    sizeMB: 0.77,
    license: "Apache-2.0",
    licenseNote: "Apache-2.0 (IBM Granite Time-Series PatchTST).",
    standalonePath: "../../models/granite-timeseries-patchtst/",
  }),
  Object.freeze({
    id: "timestral",
    order: 2,
    shortName: "Mistral Timestral-5M",
    role: "21-Quantile Uncertainty Fan",
    modelId: "onnx-community/Timestral-5M-ONNX",
    upstreamRepo: "mistralai/Timestral-5M",
    runtime: "onnxruntime-web",
    dtype: "fp32",
    sizeMB: 21.2,
    license: "Mistral Modified MIT ($20M/mo cap)",
    licenseNote:
      "Weights: Mistral Modified MIT License ($20M/month global consolidated revenue cap; attribution: 2026 - Mistral AI). Upstream code: Apache-2.0.",
    standalonePath: "../../models/timestral-5m/",
  }),
  Object.freeze({
    id: "kumo",
    order: 3,
    shortName: "NVIDIA Kumo Tabular",
    role: "Zero-Training In-Context Risk Classifier",
    modelId: "onnx-community/kumo-tabular-small-classifier-ONNX",
    upstreamRepo: "nvidia/Kumo-Tabular",
    runtime: "onnxruntime-web",
    dtype: "fp32",
    sizeMB: 115.8,
    license: "OpenMDW-1.1",
    licenseNote:
      "OpenMDW-1.1 (NVIDIA Open Model Data & Weights License Agreement, version 1.1; Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES).",
    standalonePath: "../../models/kumo-tabular-classifier/",
  }),
]);

export const STAGE_IDS = Object.freeze(["patchtst", "timestral", "kumo"]);
export const FORECAST_PACK_STAGE_IDS = Object.freeze(["patchtst", "timestral"]);
export const FULL_STUDIO_STAGE_IDS = Object.freeze(["patchtst", "timestral", "kumo"]);

export const STAGE_BY_ID = Object.freeze(
  Object.fromEntries(STUDIO_STAGES.map((stage) => [stage.id, stage])),
);

// ── Deterministic PRNG (Mulberry32) ──────────────────────────────────────────────────────────────

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng) {
  const u1 = Math.max(1e-10, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function clamp(v, lo, hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

function roundTo(v, decimals = 2) {
  const m = 10 ** decimals;
  return Math.round(v * m) / m;
}

// ── 3 Curated Rich Operational Datasets (7-Channel Time-Series + Labeled Tabular Risk Rows) ─────

function buildPowerGridDataset() {
  const N = CONTEXT_LENGTH;
  const rng = mulberry32(20261101);
  const channels = [
    { name: "OT", label: "Oil Temperature", unit: "°C", values: new Float64Array(N) },
    { name: "HUFL", label: "High Useful Load", unit: "MW", values: new Float64Array(N) },
    { name: "MUFL", label: "Mid Useful Load", unit: "MW", values: new Float64Array(N) },
    { name: "LUFL", label: "Low Useful Load", unit: "MW", values: new Float64Array(N) },
    { name: "HULL", label: "Reactive Load", unit: "MVAR", values: new Float64Array(N) },
    { name: "FREQ", label: "Freq Drift", unit: "mHz", values: new Float64Array(N) },
    { name: "AMB", label: "Ambient Temp", unit: "°C", values: new Float64Array(N) },
  ];

  let oilTemp = 54.0;
  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const d = Math.floor(t / 24) % 7;
    const wknd = d >= 5 ? 0.88 : 1.0;
    const diurnal = Math.sin((2 * Math.PI * (h - 7)) / 24);
    const eveningPeak = Math.exp(-0.5 * ((h - 18) / 2.8) ** 2);
    const heatwave = Math.max(0, (t - 400) / 112) * 5.2;

    const amb = 24.5 + 5.8 * Math.sin((2 * Math.PI * (h - 9)) / 24) + heatwave * 0.75 + gaussian(rng) * 0.4;
    const hufl = (14.6 + 4.4 * diurnal + 3.2 * eveningPeak) * wknd + heatwave * 0.45 + gaussian(rng) * 0.35;
    const mufl = 0.72 * hufl + 1.4 * diurnal + gaussian(rng) * 0.25;
    const lufl = 4.8 + 1.5 * diurnal + 0.9 * eveningPeak + gaussian(rng) * 0.16;
    const hull = 3.1 + 0.95 * eveningPeak + 0.6 * Math.cos((2 * Math.PI * (h - 4)) / 24) + gaussian(rng) * 0.14;
    const freq = -6.0 * eveningPeak + 4.5 * Math.sin((2 * Math.PI * t) / 12) - heatwave * 0.8 + gaussian(rng) * 1.4;

    const targetOt = 27.5 + 1.38 * hufl + 0.42 * amb + 0.8 * hull;
    oilTemp = oilTemp * 0.78 + targetOt * 0.22 + gaussian(rng) * 0.32;

    channels[0].values[t] = roundTo(oilTemp, 3);
    channels[1].values[t] = roundTo(hufl, 3);
    channels[2].values[t] = roundTo(mufl, 3);
    channels[3].values[t] = roundTo(lufl, 3);
    channels[4].values[t] = roundTo(hull, 3);
    channels[5].values[t] = roundTo(freq, 3);
    channels[6].values[t] = roundTo(amb, 3);
  }

  const tRng = mulberry32(20261111);
  const contextRows = [];
  const yContextLabels = [];
  const riskClasses = ["Normal", "Elevated", "Outage Risk"];
  const modes = ["Forced-Air", "Natural", "Degraded"];

  for (let i = 0; i < 72; i++) {
    const clsIdx = i % 3;
    const coolingMode = clsIdx === 0
      ? (tRng() < 0.75 ? "Forced-Air" : "Natural")
      : clsIdx === 1
      ? (tRng() < 0.5 ? "Natural" : tRng() < 0.85 ? "Forced-Air" : "Degraded")
      : (tRng() < 0.65 ? "Degraded" : "Natural");

    const oil = clsIdx === 0
      ? 51 + gaussian(tRng) * 3.8
      : clsIdx === 1
      ? 63.5 + gaussian(tRng) * 3.2
      : 76.5 + gaussian(tRng) * 4.0;
    const load = clsIdx === 0
      ? 14.0 + gaussian(tRng) * 2.1
      : clsIdx === 1
      ? 19.2 + gaussian(tRng) * 1.9
      : 24.4 + gaussian(tRng) * 2.2;
    const react = clsIdx === 0
      ? 0.16 + gaussian(tRng) * 0.03
      : clsIdx === 1
      ? 0.24 + gaussian(tRng) * 0.035
      : 0.34 + gaussian(tRng) * 0.04;
    const amb = clsIdx === 0
      ? 23.5 + gaussian(tRng) * 3.4
      : clsIdx === 1
      ? 31.0 + gaussian(tRng) * 3.0
      : 37.5 + gaussian(tRng) * 3.2;
    const age = clsIdx === 0
      ? 7 + gaussian(tRng) * 3.2
      : clsIdx === 1
      ? 14 + gaussian(tRng) * 3.5
      : 22 + gaussian(tRng) * 4.0;

    contextRows.push({
      oil_temp_c: roundTo(clamp(oil, 35, 98), 1),
      peak_load_mw: roundTo(clamp(load, 6, 35), 1),
      reactive_ratio: roundTo(clamp(react, 0.05, 0.55), 2),
      ambient_c: roundTo(clamp(amb, 8, 48), 1),
      feeder_age_yr: Math.round(clamp(age, 1, 35)),
      cooling_mode: coolingMode,
    });
    yContextLabels.push(riskClasses[clsIdx]);
  }

  return {
    id: "power-grid",
    title: "Power Grid & Outage Risk",
    shortTitle: "Power Grid",
    subtitle: "7 transformer sensors · 3-tier outage classifier",
    cadence: "1h",
    defaultChannelIndex: 0,
    description:
      "Hourly substation transformer telemetry (Oil Temp, 3 useful load bands, reactive load, frequency drift, ambient temp) paired with 72 labeled historical feeder inspection states.",
    channels,
    tabular: {
      targetCol: "outage_risk",
      riskClasses,
      classSeverity: { Normal: "good", Elevated: "warn", "Outage Risk": "bad" },
      featureSchema: [
        { name: "oil_temp_c", label: "Oil Temp (°C)", type: "numerical", min: 35, max: 98, step: 0.5 },
        { name: "peak_load_mw", label: "Peak Load (MW)", type: "numerical", min: 6, max: 35, step: 0.5 },
        { name: "reactive_ratio", label: "Reactive Ratio", type: "numerical", min: 0.05, max: 0.55, step: 0.01 },
        { name: "ambient_c", label: "Ambient (°C)", type: "numerical", min: 8, max: 48, step: 0.5 },
        { name: "feeder_age_yr", label: "Feeder Age (yr)", type: "numerical", min: 1, max: 35, step: 1 },
        { name: "cooling_mode", label: "Cooling Mode", type: "categorical", options: modes },
      ],
      contextRows,
      yContextLabels,
      defaultQueryRow: {
        oil_temp_c: 70.5,
        peak_load_mw: 20.4,
        reactive_ratio: 0.3,
        ambient_c: 33.5,
        feeder_age_yr: 18,
        cooling_mode: "Natural",
      },
      forecastBridge: {
        oil_temp_c: { channelIndex: 0, agg: "peak", decimals: 1, min: 35, max: 98 },
        peak_load_mw: { channelIndex: 1, agg: "peak", decimals: 1, min: 6, max: 35 },
        ambient_c: { channelIndex: 6, agg: "peak", decimals: 1, min: 8, max: 48 },
      },
    },
  };
}

function buildSaasFleetDataset() {
  const N = CONTEXT_LENGTH;
  const rng = mulberry32(20261102);
  const channels = [
    { name: "LAT", label: "p95 Latency", unit: "ms", values: new Float64Array(N) },
    { name: "CPU", label: "Cluster CPU", unit: "%", values: new Float64Array(N) },
    { name: "RPS", label: "Request Rate", unit: "k/s", values: new Float64Array(N) },
    { name: "ERR", label: "5xx Error Rate", unit: "%", values: new Float64Array(N) },
    { name: "QUE", label: "Worker Queue", unit: "jobs", values: new Float64Array(N) },
    { name: "RAM", label: "Heap Used", unit: "GB", values: new Float64Array(N) },
    { name: "IOPS", label: "NVMe IOPS", unit: "k/s", values: new Float64Array(N) },
  ];

  let ram = 42.0;
  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const d = Math.floor(t / 24) % 7;
    const biz = d < 5 ? 1.0 : 0.72;
    const wave = 0.5 + 0.5 * Math.sin((2 * Math.PI * (h - 8)) / 24);
    const noon = Math.exp(-0.5 * ((h - 14) / 3.0) ** 2);
    const recentRamp = Math.max(0, (t - 440) / 72) * 0.28;

    const rps = Math.max(2.0, (9.5 + 15.0 * wave + 6.5 * noon) * biz * (1 + recentRamp) + gaussian(rng) * 0.5);
    const cpu = clamp(20 + 2.05 * rps + 3.2 * Math.sin((2 * Math.PI * t) / 12) + gaussian(rng) * 1.1, 10, 97);
    const overload = Math.max(0, (cpu - 66) / 28);
    const lat = Math.max(18, 36 + 0.95 * cpu + 95 * overload * overload + gaussian(rng) * 2.6);
    const err = Math.max(0.05, 0.14 + 2.4 * overload * overload + gaussian(rng) * 0.08);
    const que = Math.max(2, 8 + 0.7 * Math.max(0, cpu - 36) + 55 * overload + gaussian(rng) * 1.8);
    ram = clamp(ram + 0.16 + 0.015 * rps - (t % 96 === 0 ? 11.0 : 0) + gaussian(rng) * 0.22, 34, 79);
    const iops = Math.max(1.2, 3.8 + 0.45 * rps + 1.6 * Math.cos((2 * Math.PI * (h - 3)) / 24) + gaussian(rng) * 0.25);

    channels[0].values[t] = roundTo(lat, 2);
    channels[1].values[t] = roundTo(cpu, 2);
    channels[2].values[t] = roundTo(rps, 2);
    channels[3].values[t] = roundTo(err, 3);
    channels[4].values[t] = roundTo(que, 1);
    channels[5].values[t] = roundTo(ram, 2);
    channels[6].values[t] = roundTo(iops, 2);
  }

  const tRng = mulberry32(20261112);
  const contextRows = [];
  const yContextLabels = [];
  const riskClasses = ["Healthy", "Degraded", "SLA Breach"];
  const tiers = ["Primary", "Burst", "Canary"];

  for (let i = 0; i < 72; i++) {
    const clsIdx = i % 3;
    const tier = clsIdx === 0
      ? (tRng() < 0.72 ? "Primary" : "Burst")
      : clsIdx === 1
      ? (tRng() < 0.5 ? "Burst" : tRng() < 0.8 ? "Canary" : "Primary")
      : (tRng() < 0.65 ? "Canary" : "Burst");

    const lat = clsIdx === 0
      ? 68 + gaussian(tRng) * 14
      : clsIdx === 1
      ? 148 + gaussian(tRng) * 20
      : 268 + gaussian(tRng) * 32;
    const cpu = clsIdx === 0
      ? 48 + gaussian(tRng) * 9
      : clsIdx === 1
      ? 74 + gaussian(tRng) * 7
      : 90 + gaussian(tRng) * 5;
    const err = clsIdx === 0
      ? 0.22 + gaussian(tRng) * 0.1
      : clsIdx === 1
      ? 1.35 + gaussian(tRng) * 0.35
      : 3.8 + gaussian(tRng) * 0.85;
    const que = clsIdx === 0
      ? 18 + gaussian(tRng) * 7
      : clsIdx === 1
      ? 54 + gaussian(tRng) * 12
      : 118 + gaussian(tRng) * 20;
    const deployAge = clsIdx === 0
      ? 34 + gaussian(tRng) * 12
      : clsIdx === 1
      ? 9 + gaussian(tRng) * 5
      : 1.8 + gaussian(tRng) * 1.4;

    contextRows.push({
      p95_latency_ms: Math.round(clamp(lat, 20, 480)),
      cpu_util_pct: roundTo(clamp(cpu, 10, 99), 1),
      error_rate_pct: roundTo(clamp(err, 0.02, 12), 2),
      queue_depth: Math.round(clamp(que, 1, 220)),
      deploy_age_hr: roundTo(clamp(deployAge, 0.2, 72), 1),
      region_tier: tier,
    });
    yContextLabels.push(riskClasses[clsIdx]);
  }

  return {
    id: "saas-fleet",
    title: "SaaS Fleet & SLA Risk",
    shortTitle: "SaaS Fleet",
    subtitle: "7 cluster SRE metrics · 3-tier SLA classifier",
    cadence: "1h",
    defaultChannelIndex: 0,
    description:
      "Production microservices fleet telemetry (p95 latency, CPU, request rate, 5xx rate, queue depth, heap sawtooth, NVMe IOPS) coupled with 72 labeled incident postmortem snapshots.",
    channels,
    tabular: {
      targetCol: "sla_status",
      riskClasses,
      classSeverity: { Healthy: "good", Degraded: "warn", "SLA Breach": "bad" },
      featureSchema: [
        { name: "p95_latency_ms", label: "p95 Latency (ms)", type: "numerical", min: 20, max: 480, step: 5 },
        { name: "cpu_util_pct", label: "CPU Util (%)", type: "numerical", min: 10, max: 99, step: 1 },
        { name: "error_rate_pct", label: "5xx Error (%)", type: "numerical", min: 0.02, max: 12, step: 0.1 },
        { name: "queue_depth", label: "Queue Depth", type: "numerical", min: 1, max: 220, step: 2 },
        { name: "deploy_age_hr", label: "Deploy Age (hr)", type: "numerical", min: 0.2, max: 72, step: 0.5 },
        { name: "region_tier", label: "Region Tier", type: "categorical", options: tiers },
      ],
      contextRows,
      yContextLabels,
      defaultQueryRow: {
        p95_latency_ms: 205,
        cpu_util_pct: 81,
        error_rate_pct: 2.4,
        queue_depth: 82,
        deploy_age_hr: 5.5,
        region_tier: "Canary",
      },
      forecastBridge: {
        p95_latency_ms: { channelIndex: 0, agg: "peak", decimals: 0, min: 20, max: 480 },
        cpu_util_pct: { channelIndex: 1, agg: "peak", decimals: 1, min: 10, max: 99 },
        error_rate_pct: { channelIndex: 3, agg: "peak", decimals: 2, min: 0.02, max: 12 },
        queue_depth: { channelIndex: 4, agg: "peak", decimals: 0, min: 1, max: 220 },
      },
    },
  };
}

function buildRetailDemandDataset() {
  const N = CONTEXT_LENGTH;
  const rng = mulberry32(20261103);
  const channels = [
    { name: "UNITS", label: "Unit Demand", unit: "u", values: new Float64Array(N) },
    { name: "INV", label: "On-Hand Stock", unit: "u", values: new Float64Array(N) },
    { name: "PRICE", label: "Effective Price", unit: "$", values: new Float64Array(N) },
    { name: "PROMO", label: "Promo Index", unit: "pts", values: new Float64Array(N) },
    { name: "LEAD", label: "Supplier Lead", unit: "d", values: new Float64Array(N) },
    { name: "FOOT", label: "Store Traffic", unit: "idx", values: new Float64Array(N) },
    { name: "BACK", label: "Backorders", unit: "u", values: new Float64Array(N) },
  ];

  let inv = 340;
  for (let t = 0; t < N; t++) {
    const slot = t % 28; // 7 days x 4 6h slots
    const dayPhase = Math.sin((2 * Math.PI * (t % 4)) / 4);
    const wkndBump = slot >= 20 ? 1.24 : 1.0;
    const promoPulse = (t % 56 >= 44 && t % 56 <= 52) ? 1 : 0;

    const promo = 10 + 48 * promoPulse + 6 * Math.sin((2 * Math.PI * t) / 56) + gaussian(rng) * 1.8;
    const price = 42.0 - 7.5 * promoPulse + 1.2 * Math.cos((2 * Math.PI * t) / 112) + gaussian(rng) * 0.35;
    const foot = (100 + 22 * dayPhase + 28 * promoPulse) * wkndBump + gaussian(rng) * 3.5;
    const units = Math.max(25, (118 + 30 * dayPhase + 56 * promoPulse) * wkndBump + (t / N) * 18 + gaussian(rng) * 6.5);
    const lead = clamp(4.5 + 1.8 * Math.sin((2 * Math.PI * t) / 140) + 1.4 * promoPulse + gaussian(rng) * 0.3, 2, 14);
    inv = inv - units * 0.14 + (t % 24 === 0 ? 310 : 0) + gaussian(rng) * 4;
    inv = clamp(inv, 45, 560);
    const back = Math.max(0, (units - inv * 0.55) * 0.18 + gaussian(rng) * 1.4);

    channels[0].values[t] = roundTo(units, 1);
    channels[1].values[t] = roundTo(inv, 1);
    channels[2].values[t] = roundTo(price, 2);
    channels[3].values[t] = roundTo(Math.max(0, promo), 1);
    channels[4].values[t] = roundTo(lead, 2);
    channels[5].values[t] = roundTo(Math.max(20, foot), 1);
    channels[6].values[t] = roundTo(back, 1);
  }

  const tRng = mulberry32(20261113);
  const contextRows = [];
  const yContextLabels = [];
  const riskClasses = ["Balanced", "Watch", "Stockout Risk"];
  const skuTiers = ["Core", "Seasonal", "Fast-Mover"];

  for (let i = 0; i < 72; i++) {
    const clsIdx = i % 3;
    const tier = clsIdx === 0
      ? (tRng() < 0.7 ? "Core" : "Seasonal")
      : clsIdx === 1
      ? (tRng() < 0.5 ? "Seasonal" : tRng() < 0.8 ? "Fast-Mover" : "Core")
      : (tRng() < 0.68 ? "Fast-Mover" : "Seasonal");

    const demand = clsIdx === 0
      ? 122 + gaussian(tRng) * 18
      : clsIdx === 1
      ? 198 + gaussian(tRng) * 22
      : 282 + gaussian(tRng) * 28;
    const onHand = clsIdx === 0
      ? 410 + gaussian(tRng) * 48
      : clsIdx === 1
      ? 245 + gaussian(tRng) * 32
      : 120 + gaussian(tRng) * 28;
    const lead = clsIdx === 0
      ? 3.8 + gaussian(tRng) * 1.0
      : clsIdx === 1
      ? 6.8 + gaussian(tRng) * 1.2
      : 10.6 + gaussian(tRng) * 1.6;
    const promoLift = clsIdx === 0
      ? 6 + gaussian(tRng) * 4
      : clsIdx === 1
      ? 26 + gaussian(tRng) * 6
      : 46 + gaussian(tRng) * 8;
    const backRate = clsIdx === 0
      ? 0.8 + gaussian(tRng) * 0.5
      : clsIdx === 1
      ? 4.4 + gaussian(tRng) * 1.1
      : 10.8 + gaussian(tRng) * 2.2;

    contextRows.push({
      forecast_demand: Math.round(clamp(demand, 30, 480)),
      on_hand_units: Math.round(clamp(onHand, 20, 680)),
      supplier_lead_days: roundTo(clamp(lead, 1, 21), 1),
      promo_lift_pct: Math.round(clamp(promoLift, 0, 80)),
      backorder_rate: roundTo(clamp(backRate, 0, 28), 1),
      sku_tier: tier,
    });
    yContextLabels.push(riskClasses[clsIdx]);
  }

  return {
    id: "retail-demand",
    title: "Retail Demand & Stockout Risk",
    shortTitle: "Retail Demand",
    subtitle: "7 store supply sensors · 3-tier stockout classifier",
    cadence: "6h",
    defaultChannelIndex: 0,
    description:
      "Multi-channel retail demand and inventory replenishment telemetry (units, on-hand stock, price, promo lift, lead time, store traffic, backorders) paired with 72 labeled SKU risk snapshots.",
    channels,
    tabular: {
      targetCol: "inventory_risk",
      riskClasses,
      classSeverity: { Balanced: "good", Watch: "warn", "Stockout Risk": "bad" },
      featureSchema: [
        { name: "forecast_demand", label: "Forecast Demand (u)", type: "numerical", min: 30, max: 480, step: 5 },
        { name: "on_hand_units", label: "On-Hand Stock (u)", type: "numerical", min: 20, max: 680, step: 10 },
        { name: "supplier_lead_days", label: "Supplier Lead (d)", type: "numerical", min: 1, max: 21, step: 0.5 },
        { name: "promo_lift_pct", label: "Promo Lift (%)", type: "numerical", min: 0, max: 80, step: 2 },
        { name: "backorder_rate", label: "Backorder Rate (%)", type: "numerical", min: 0, max: 28, step: 0.5 },
        { name: "sku_tier", label: "SKU Tier", type: "categorical", options: skuTiers },
      ],
      contextRows,
      yContextLabels,
      defaultQueryRow: {
        forecast_demand: 240,
        on_hand_units: 182,
        supplier_lead_days: 8.6,
        promo_lift_pct: 36,
        backorder_rate: 7.6,
        sku_tier: "Fast-Mover",
      },
      forecastBridge: {
        forecast_demand: { channelIndex: 0, agg: "peak", decimals: 0, min: 30, max: 480 },
        on_hand_units: { channelIndex: 1, agg: "min", decimals: 0, min: 20, max: 680 },
        supplier_lead_days: { channelIndex: 4, agg: "mean", decimals: 1, min: 1, max: 21 },
      },
    },
  };
}

export const OPERATIONAL_DATASETS = Object.freeze([
  buildPowerGridDataset(),
  buildSaasFleetDataset(),
  buildRetailDemandDataset(),
]);

export function getOperationalDatasetById(id) {
  return OPERATIONAL_DATASETS.find((d) => d.id === id) || OPERATIONAL_DATASETS[0];
}

// ── Ragged-Safe RFC 4180 CSV / TSV / JSON Parser & Dual Schema Detector ─────────────────────────

function detectDelimiter(text) {
  const firstLine = text.split(/\r\n|\n|\r/, 1)[0] || "";
  const counts = [
    { d: "\t", n: (firstLine.match(/\t/g) || []).length },
    { d: ",", n: (firstLine.match(/,/g) || []).length },
    { d: ";", n: (firstLine.match(/;/g) || []).length },
  ].sort((a, b) => b.n - a.n);
  return counts[0].n > 0 ? counts[0].d : ",";
}

/**
 * Parse RFC 4180 delimited text (CSV/TSV/semicolon) into rows of strings.
 * Handles UTF-8 BOM, quoted delimiters, escaped "" quotes, embedded newlines,
 * and ragged rows with shorter or longer cell counts than the header.
 */
export function parseDelimitedRows(rawText, delimiter = null) {
  const clean = String(rawText ?? "").replace(/^\uFEFF/, "");
  if (!clean.trim()) return [];
  const sep = delimiter || detectDelimiter(clean);
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    if (inQuotes) {
      if (ch === '"') {
        if (clean[i + 1] === '"') {
          cell += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === sep) {
      row.push(cell);
      cell = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && clean[i + 1] === "\n") i++;
      row.push(cell);
      if (row.some((c) => c.trim() !== "")) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  row.push(cell);
  if (row.some((c) => c.trim() !== "")) rows.push(row);
  return rows;
}

function isMissingToken(v) {
  if (v === null || v === undefined) return true;
  if (typeof v === "number") return !Number.isFinite(v);
  const s = String(v).trim().toLowerCase();
  return !s || s === "nan" || s === "null" || s === "none" || s === "na" || s === "n/a" || s === "?";
}

function toFiniteNumber(v) {
  if (isMissingToken(v)) return Number.NaN;
  const n = typeof v === "number" ? v : Number(String(v).trim());
  return Number.isFinite(n) ? n : Number.NaN;
}

function isLikelyIndexColumn(name, nums) {
  const low = String(name || "").toLowerCase();
  if (/^(id|index|row|step|timestamp|date|time|dt|t)$/.test(low)) return true;
  if (nums.length < 8) return false;
  let monotonicStep1 = true;
  for (let i = 1; i < nums.length; i++) {
    if (!Number.isFinite(nums[i]) || !Number.isFinite(nums[i - 1]) || Math.abs(nums[i] - nums[i - 1] - 1) > 1e-6) {
      monotonicStep1 = false;
      break;
    }
  }
  return monotonicStep1;
}

/**
 * Parse ANY user CSV, TSV, or JSON spreadsheet into a unified Instant ML Studio dataset
 * supporting PatchTST (up to 7 numeric channels), Timestral-5M (focused channel), and
 * Kumo Tabular (auto-detected or user-selectable 2..10 class target column).
 */
export function parseSpreadsheetDataset(rawText, { fileName = "uploaded.csv", preferredTargetCol = null } = {}) {
  const trimmed = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!trimmed) {
    throw new Error("File is empty. Drop a CSV, TSV, or JSON spreadsheet with numeric or labeled rows.");
  }

  let headers = [];
  let rowObjects = [];
  let raggedRowCount = 0;

  if (trimmed.startsWith("[") || trimmed.startsWith("{")) {
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      throw new Error(`Invalid JSON spreadsheet: ${err.message}`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.rows)
      ? parsed.rows
      : Array.isArray(parsed?.data)
      ? parsed.data
      : null;
    if (!list || list.length < 4) {
      throw new Error("JSON must contain an array of at least 4 row objects.");
    }
    const keySet = new Set();
    for (const item of list) {
      if (item && typeof item === "object" && !Array.isArray(item)) {
        for (const k of Object.keys(item)) keySet.add(String(k));
      }
    }
    headers = [...keySet];
    rowObjects = list
      .filter((item) => item && typeof item === "object" && !Array.isArray(item))
      .map((item) => {
        const out = {};
        for (const h of headers) out[h] = item[h] ?? "";
        return out;
      });
  } else {
    const rawRows = parseDelimitedRows(trimmed);
    if (rawRows.length < 5) {
      throw new Error("Spreadsheet needs a header row plus at least 4 data rows.");
    }
    const rawHeader = rawRows[0];
    let maxCols = rawHeader.length;
    for (let r = 1; r < rawRows.length; r++) {
      if (rawRows[r].length !== rawHeader.length) raggedRowCount++;
      if (rawRows[r].length > maxCols) maxCols = rawRows[r].length;
    }

    const usedNames = new Map();
    headers = [];
    for (let c = 0; c < maxCols; c++) {
      const base = String(rawHeader[c] ?? "").trim() || `col_${c + 1}`;
      const seen = usedNames.get(base) || 0;
      usedNames.set(base, seen + 1);
      headers.push(seen > 0 ? `${base}_${seen + 1}` : base);
    }

    for (let r = 1; r < rawRows.length; r++) {
      const cells = rawRows[r];
      const obj = {};
      for (let c = 0; c < headers.length; c++) {
        obj[headers[c]] = c < cells.length ? String(cells[c]).trim() : "";
      }
      rowObjects.push(obj);
    }
  }

  if (headers.length < 1 || rowObjects.length < 4) {
    throw new Error("Could not extract at least 1 column and 4 rows from the uploaded file.");
  }

  // Classify columns into numeric telemetry channels vs categorical target candidates
  const numericCandidates = [];
  const targetCandidates = [];
  const colMeta = {};

  for (const h of headers) {
    let nonMissing = 0;
    let numericCount = 0;
    const nums = new Float64Array(rowObjects.length);
    const distinct = new Map();

    for (let i = 0; i < rowObjects.length; i++) {
      const raw = rowObjects[i][h];
      if (isMissingToken(raw)) {
        nums[i] = Number.NaN;
        continue;
      }
      nonMissing++;
      const s = String(raw).trim();
      distinct.set(s, (distinct.get(s) || 0) + 1);
      const n = toFiniteNumber(raw);
      if (Number.isFinite(n)) {
        numericCount++;
        nums[i] = n;
      } else {
        nums[i] = Number.NaN;
      }
    }

    const isNumeric = nonMissing > 0 && numericCount / nonMissing >= 0.75;
    const uniqueCount = distinct.size;
    const minClassCount = uniqueCount > 0 ? Math.min(...distinct.values()) : 0;
    const validTarget = uniqueCount >= 2 && uniqueCount <= 10 && nonMissing >= 4 && minClassCount >= 1;

    colMeta[h] = {
      name: h,
      isNumeric,
      nonMissing,
      uniqueCount,
      distinctValues: [...distinct.keys()].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)),
      nums,
    };

    if (isNumeric) {
      numericCandidates.push({
        name: h,
        nums,
        isIndexLike: isLikelyIndexColumn(h, nums),
      });
    }
    // Numeric columns qualify as class targets only when they are small-cardinality integer codes
    // that genuinely repeat (e.g. 0/1 flags), never continuous telemetry or monotonic indices.
    let numericCodeTarget = false;
    if (isNumeric && uniqueCount <= 5 && uniqueCount * 2 <= nonMissing && !isLikelyIndexColumn(h, nums)) {
      numericCodeTarget = [...distinct.keys()].every((k) => Number.isInteger(Number(k)));
    }
    if (validTarget && (!isNumeric || numericCodeTarget)) {
      const nameScore = /(risk|status|label|target|class|outcome|state|severity|category|churn|fraud|grade)/i.test(h)
        ? 100
        : isNumeric
        ? 10
        : 50;
      targetCandidates.push({ name: h, score: nameScore, uniqueCount });
    }
  }

  const nonIndexNumeric = numericCandidates.filter((c) => !c.isIndexLike);
  const chosenNumeric = (nonIndexNumeric.length > 0 ? nonIndexNumeric : numericCandidates).slice(0, PATCHTST_CHANNELS);
  if (chosenNumeric.length === 0) {
    throw new Error("No numeric telemetry columns found. Include at least 1 numeric column for forecasting.");
  }

  const channels = chosenNumeric.map((c) => ({
    name: c.name.slice(0, 14),
    label: c.name,
    unit: "",
    values: c.nums,
  }));

  targetCandidates.sort((a, b) => b.score - a.score || a.uniqueCount - b.uniqueCount);
  const resolvedTarget = preferredTargetCol && targetCandidates.some((t) => t.name === preferredTargetCol)
    ? preferredTargetCol
    : targetCandidates[0]?.name || null;

  const tabular = buildTabularSpecFromRows(rowObjects, headers, colMeta, resolvedTarget);

  const cleanTitle = String(fileName || "Uploaded CSV")
    .replace(/\.[^.]+$/, "")
    .replace(/[_-]+/g, " ")
    .trim()
    .slice(0, 42) || "Uploaded Dataset";

  return {
    id: `upload-${cleanTitle.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "data"}`,
    title: cleanTitle,
    shortTitle: cleanTitle.slice(0, 18),
    subtitle: `${channels.length} numeric ch · ${rowObjects.length} rows${raggedRowCount ? ` · ${raggedRowCount} ragged fixed` : ""}`,
    cadence: "step",
    defaultChannelIndex: 0,
    isUploaded: true,
    raggedRowCount,
    totalRows: rowObjects.length,
    headers,
    targetCandidates: targetCandidates.map((t) => t.name),
    description: `User-imported local file (${fileName}): ${rowObjects.length} rows × ${headers.length} columns parsed 100% client-side with zero uploads.`,
    channels,
    tabular,
    rawRows: rowObjects,
    colMeta,
  };
}

export function buildTabularSpecFromRows(rowObjects, headers, colMeta, targetCol) {
  if (!targetCol || !colMeta[targetCol]) {
    return {
      available: false,
      unavailableReason:
        "No 2–10 class label column was detected in this file. PatchTST & Timestral forecasting work fully; add a categorical status/risk column to classify with Kumo.",
      targetCol: null,
      riskClasses: [],
      classSeverity: {},
      featureSchema: [],
      contextRows: [],
      yContextLabels: [],
      defaultQueryRow: {},
      forecastBridge: {},
    };
  }

  const labeled = rowObjects.filter((r) => !isMissingToken(r[targetCol]));
  if (labeled.length < 4) {
    return {
      available: false,
      unavailableReason: `Target column "${targetCol}" has fewer than 4 labeled rows.`,
      targetCol,
      riskClasses: [],
      classSeverity: {},
      featureSchema: [],
      contextRows: [],
      yContextLabels: [],
      defaultQueryRow: {},
      forecastBridge: {},
    };
  }

  const featureCols = headers.filter((h) => h !== targetCol && !(colMeta[h]?.isNumeric && isLikelyIndexColumn(h, colMeta[h].nums)));
  const usableFeatureCols = (featureCols.length > 0 ? featureCols : headers.filter((h) => h !== targetCol)).slice(0, 12);
  if (usableFeatureCols.length === 0) {
    return {
      available: false,
      unavailableReason: `No feature columns remain besides target "${targetCol}".`,
      targetCol,
      riskClasses: [],
      classSeverity: {},
      featureSchema: [],
      contextRows: [],
      yContextLabels: [],
      defaultQueryRow: {},
      forecastBridge: {},
    };
  }

  // Reserve the most recent labeled row as editable query row, up to MAX_KUMO_CONTEXT_ROWS as context
  const querySource = labeled[labeled.length - 1];
  const pool = labeled.slice(0, labeled.length - 1);
  const contextPool = pool.length > MAX_KUMO_CONTEXT_ROWS
    ? pool.slice(pool.length - MAX_KUMO_CONTEXT_ROWS)
    : pool;

  const yContextLabels = contextPool.map((r) => String(r[targetCol]).trim());
  const riskClasses = [...new Set(yContextLabels)].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  if (riskClasses.length < 2 || riskClasses.length > 10) {
    return {
      available: false,
      unavailableReason: `Target column "${targetCol}" has ${riskClasses.length} distinct classes in context rows (Kumo requires 2..10).`,
      targetCol,
      riskClasses,
      classSeverity: {},
      featureSchema: [],
      contextRows: [],
      yContextLabels: [],
      defaultQueryRow: {},
      forecastBridge: {},
    };
  }

  const contextRows = contextPool.map((r) => {
    const out = {};
    for (const col of usableFeatureCols) {
      out[col] = colMeta[col]?.isNumeric ? toFiniteNumber(r[col]) : String(r[col] ?? "").trim();
    }
    return out;
  });

  const defaultQueryRow = {};
  const featureSchema = usableFeatureCols.map((col) => {
    const meta = colMeta[col];
    if (meta?.isNumeric) {
      let lo = Infinity;
      let hi = -Infinity;
      for (const r of contextRows) {
        const v = Number(r[col]);
        if (Number.isFinite(v)) {
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
      if (!Number.isFinite(lo)) {
        lo = 0;
        hi = 100;
      }
      const span = Math.max(1e-3, hi - lo);
      const step = span > 100 ? 1 : span > 10 ? 0.5 : 0.05;
      const qv = toFiniteNumber(querySource[col]);
      defaultQueryRow[col] = Number.isFinite(qv) ? roundTo(qv, 3) : roundTo((lo + hi) / 2, 3);
      return {
        name: col,
        label: col,
        type: "numerical",
        min: roundTo(lo - span * 0.25, 3),
        max: roundTo(hi + span * 0.25, 3),
        step,
      };
    }
    const opts = meta?.distinctValues?.slice(0, 16) || [];
    const qv = String(querySource[col] ?? "").trim();
    defaultQueryRow[col] = qv || opts[0] || "";
    return {
      name: col,
      label: col,
      type: "categorical",
      options: opts.includes(defaultQueryRow[col]) || !defaultQueryRow[col] ? opts : [defaultQueryRow[col], ...opts],
    };
  });

  const classSeverity = {};
  for (let i = 0; i < riskClasses.length; i++) {
    const c = riskClasses[i];
    if (/normal|healthy|balanced|low|ok|safe|pass/i.test(c)) classSeverity[c] = "good";
    else if (/breach|outage|critical|high|fraud|fail|stockout|risk/i.test(c)) classSeverity[c] = "bad";
    else if (i === 0) classSeverity[c] = "good";
    else if (i === riskClasses.length - 1) classSeverity[c] = "bad";
    else classSeverity[c] = "warn";
  }

  return {
    available: true,
    unavailableReason: "",
    targetCol,
    riskClasses,
    classSeverity,
    featureSchema,
    contextRows,
    yContextLabels,
    defaultQueryRow,
    forecastBridge: {},
  };
}

// ── PatchTST [1, 512, 7] Packing, Unpacking, Timestral Bands & What-If Shock Synthesis ───────────

export function imputeChannelLinear(rawValues) {
  const n = rawValues?.length || 0;
  const out = new Float64Array(n);
  let imputedCount = 0;
  let firstValid = -1;

  for (let i = 0; i < n; i++) {
    const v = Number(rawValues[i]);
    if (Number.isFinite(v)) {
      out[i] = v;
      if (firstValid === -1) firstValid = i;
    } else {
      out[i] = Number.NaN;
      imputedCount++;
    }
  }
  if (firstValid === -1) {
    out.fill(0);
    return { values: out, imputedCount: n };
  }
  for (let i = 0; i < firstValid; i++) out[i] = out[firstValid];

  let prevIdx = firstValid;
  for (let i = firstValid + 1; i < n; i++) {
    if (!Number.isFinite(out[i])) continue;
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
  for (let i = prevIdx + 1; i < n; i++) out[i] = out[prevIdx];
  return { values: out, imputedCount };
}

export function fitChannelToLength(values, targetLen = CONTEXT_LENGTH) {
  const n = values.length;
  if (n === targetLen) return { values: Float64Array.from(values), paddedSteps: 0 };
  if (n > targetLen) return { values: Float64Array.from(values.slice(n - targetLen)), paddedSteps: 0 };
  const out = new Float64Array(targetLen);
  const pad = targetLen - n;
  for (let i = 0; i < pad; i++) {
    const distFromStart = pad - i;
    const srcIdx = (n - (distFromStart % Math.max(1, n))) % Math.max(1, n);
    out[i] = values[srcIdx];
  }
  out.set(values, pad);
  return { values: out, paddedSteps: pad };
}

export function computeSeriesStats(arr) {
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
  if (!count) return { mean: 0, std: 1, min: 0, max: 0, count: 0 };
  const mean = sum / count;
  let sq = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = Number(arr[i]);
    if (!Number.isFinite(v)) continue;
    sq += (v - mean) ** 2;
  }
  return { mean, std: Math.sqrt(sq / count) || 1e-5, min, max, count };
}

/**
 * Apply non-destructive What-If shock deltas to a 512-step base channel and return a fresh
 * Float64Array(512). Supports interactive direct-manipulation shock painting and preset shocks.
 */
export function applyShockDeltas(baseValues512, shockDeltas) {
  const out = Float64Array.from(baseValues512);
  if (!shockDeltas || !shockDeltas.length) return out;
  const len = Math.min(out.length, shockDeltas.length);
  for (let i = 0; i < len; i++) {
    const d = Number(shockDeltas[i]);
    if (Number.isFinite(d)) out[i] += d;
  }
  return out;
}

/**
 * Paint a smooth Gaussian-weighted What-If shock centered at `stepIndex` within the recent
 * shock window `[CONTEXT_LENGTH - SHOCK_WINDOW_STEPS .. CONTEXT_LENGTH - 1]`.
 * Mutates and returns a copy of `shockDeltas` (never mutates base history).
 */
export function paintWhatIfShock(baseValues512, currentDeltas, stepIndex, targetValue, { radius = 2 } = {}) {
  const out = currentDeltas ? Float64Array.from(currentDeltas) : new Float64Array(CONTEXT_LENGTH);
  const minStep = CONTEXT_LENGTH - SHOCK_WINDOW_STEPS;
  const clampedStep = clamp(Math.round(stepIndex), minStep, CONTEXT_LENGTH - 1);
  if (!Number.isFinite(targetValue)) return out;

  const baseAtCenter = baseValues512[clampedStep];
  const desiredDelta = targetValue - baseAtCenter;
  const rad = Math.max(0, Math.round(radius));

  for (let offset = -rad; offset <= rad; offset++) {
    const idx = clampedStep + offset;
    if (idx < minStep || idx >= CONTEXT_LENGTH) continue;
    const weight = rad === 0 ? 1 : Math.exp(-0.5 * (offset / (rad * 0.68)) ** 2);
    out[idx] = out[idx] * (1 - weight) + desiredDelta * weight;
  }
  return out;
}

/**
 * Inject a structured preset shock (+sigma surge or -sigma drop) into the final 16 observed steps
 * for keyboard / accessible What-If testing without a pointer.
 */
export function buildPresetShockDeltas(baseValues512, { sigma = 2.0, width = 16 } = {}) {
  const out = new Float64Array(CONTEXT_LENGTH);
  const stats = computeSeriesStats(baseValues512);
  const span = clamp(Math.round(width), 4, SHOCK_WINDOW_STEPS);
  const start = CONTEXT_LENGTH - span;
  for (let i = 0; i < span; i++) {
    const u = (i + 1) / span; // smooth ramp peaking near t=0
    const envelope = Math.sin(u * Math.PI * 0.85);
    out[start + i] = stats.std * sigma * envelope;
  }
  return out;
}

/**
 * Pack 1..7 channels (with optional per-channel What-If shock deltas) into IBM Granite PatchTST's
 * exact row-major Float32Array [1, 512, 7] tensor (`past_values`), plus the 512-step focused
 * Float64Array context for Mistral Timestral-5M.
 */
export function packMultivariatePastValues(channelsInput, shockMap = {}) {
  if (!Array.isArray(channelsInput) || channelsInput.length === 0) {
    throw new Error("Expected at least 1 numeric telemetry channel.");
  }
  const activeChannelCount = Math.min(PATCHTST_CHANNELS, channelsInput.length);
  const fittedBase = [];
  const fittedEffective = [];
  let totalImputed = 0;
  let maxPaddedSteps = 0;

  for (let c = 0; c < activeChannelCount; c++) {
    const ch = channelsInput[c];
    const raw = ch?.values ?? ch;
    const { values: clean, imputedCount } = imputeChannelLinear(raw);
    const { values: base512, paddedSteps } = fitChannelToLength(clean, CONTEXT_LENGTH);
    const eff512 = applyShockDeltas(base512, shockMap[c]);
    totalImputed += imputedCount;
    maxPaddedSteps = Math.max(maxPaddedSteps, paddedSteps);
    fittedBase.push(base512);
    fittedEffective.push(eff512);
  }

  const full7 = new Array(PATCHTST_CHANNELS);
  const paddedChannelIndices = [];
  for (let c = 0; c < PATCHTST_CHANNELS; c++) {
    if (c < activeChannelCount) {
      full7[c] = fittedEffective[c];
    } else {
      paddedChannelIndices.push(c);
      full7[c] = fittedEffective[c % activeChannelCount];
    }
  }

  const pastValues = new Float32Array(CONTEXT_LENGTH * PATCHTST_CHANNELS);
  for (let t = 0; t < CONTEXT_LENGTH; t++) {
    const rowOff = t * PATCHTST_CHANNELS;
    for (let c = 0; c < PATCHTST_CHANNELS; c++) {
      pastValues[rowOff + c] = full7[c][t];
    }
  }

  return {
    pastValues,
    dims: [1, CONTEXT_LENGTH, PATCHTST_CHANNELS],
    activeChannelCount,
    paddedChannelIndices,
    paddedSteps: maxPaddedSteps,
    imputedCount: totalImputed,
    baseChannels: fittedBase,
    effectiveChannels: fittedEffective,
  };
}

/**
 * Unpack row-major PatchTST `prediction_outputs` [1, 96, 7] into 7 Float32Arrays of length 96.
 */
export function unpackPatchTSTPredictions(flatPreds, horizon = PATCHTST_HORIZON, numChannels = PATCHTST_CHANNELS) {
  const expected = horizon * numChannels;
  if (!flatPreds || flatPreds.length < expected) {
    throw new Error(`Expected at least ${expected} PatchTST predictions, got ${flatPreds?.length ?? 0}.`);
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
 * Extract aligned p05, p25, p50, p75, p95 arrays (length 32) from Timestral-5M's Float64Array(32*21).
 */
export function extractTimestralBands(quantiles, horizon = TIMESTRAL_HORIZON) {
  if (!quantiles || quantiles.length < horizon * TIMESTRAL_NQ) {
    throw new Error(`Expected at least ${horizon * TIMESTRAL_NQ} Timestral quantiles.`);
  }
  const p05 = new Float64Array(horizon);
  const p25 = new Float64Array(horizon);
  const p50 = new Float64Array(horizon);
  const p75 = new Float64Array(horizon);
  const p95 = new Float64Array(horizon);
  let nanCount = 0;
  let width90Sum = 0;

  for (let h = 0; h < horizon; h++) {
    const base = h * TIMESTRAL_NQ;
    p05[h] = quantiles[base + TIMESTRAL_Q_IDX.p05];
    p25[h] = quantiles[base + TIMESTRAL_Q_IDX.p25];
    p50[h] = quantiles[base + TIMESTRAL_Q_IDX.p50];
    p75[h] = quantiles[base + TIMESTRAL_Q_IDX.p75];
    p95[h] = quantiles[base + TIMESTRAL_Q_IDX.p95];
    for (const v of [p05[h], p25[h], p50[h], p75[h], p95[h]]) {
      if (!Number.isFinite(v)) nanCount++;
    }
    width90Sum += Math.max(0, p95[h] - p05[h]);
  }

  return {
    horizon,
    p05,
    p25,
    p50,
    p75,
    p95,
    meanSpread90: width90Sum / horizon,
    nanCount,
  };
}

/**
 * Compute synchronized telemetry summary across PatchTST 96-step & Timestral 32-step outputs
 * for the currently focused channel.
 */
export function computeForecastTelemetry({ baseHistory512, effectiveHistory512, patchtstChannel, timestralBands }) {
  const lastObs = effectiveHistory512?.length ? effectiveHistory512[effectiveHistory512.length - 1] : 0;
  let maxShockAbs = 0;
  if (baseHistory512 && effectiveHistory512) {
    const len = Math.min(baseHistory512.length, effectiveHistory512.length);
    for (let i = 0; i < len; i++) {
      const diff = Math.abs(effectiveHistory512[i] - baseHistory512[i]);
      if (diff > maxShockAbs) maxShockAbs = diff;
    }
  }

  let ptPeak = null;
  let ptMin = null;
  let ptMean = null;
  let ptDeltaPct = null;
  if (patchtstChannel?.length) {
    let hi = -Infinity;
    let lo = Infinity;
    let sum = 0;
    for (let i = 0; i < patchtstChannel.length; i++) {
      const v = patchtstChannel[i];
      if (v > hi) hi = v;
      if (v < lo) lo = v;
      sum += v;
    }
    ptPeak = hi;
    ptMin = lo;
    ptMean = sum / patchtstChannel.length;
    ptDeltaPct = Math.abs(lastObs) > 1e-6 ? ((ptMean - lastObs) / Math.abs(lastObs)) * 100 : 0;
  }

  let agreementMae = null;
  let inside90Pct = null;
  if (patchtstChannel?.length && timestralBands?.p50?.length) {
    const n = Math.min(patchtstChannel.length, timestralBands.p50.length);
    let absErr = 0;
    let inside = 0;
    for (let i = 0; i < n; i++) {
      const pt = patchtstChannel[i];
      absErr += Math.abs(pt - timestralBands.p50[i]);
      if (pt >= timestralBands.p05[i] && pt <= timestralBands.p95[i]) inside++;
    }
    agreementMae = absErr / n;
    inside90Pct = (inside / n) * 100;
  }

  return {
    lastObserved: lastObs,
    maxShockAbs,
    patchtstPeak: ptPeak,
    patchtstMin: ptMin,
    patchtstMean: ptMean,
    patchtstDeltaPct: ptDeltaPct,
    timestralSpread90: timestralBands?.meanSpread90 ?? null,
    agreementMae,
    inside90Pct,
  };
}

/**
 * Project forecasted channel peaks/means from PatchTST (and Timestral p95 upside if available)
 * directly into the active dataset's Kumo tabular query row so a painted What-If shock cascades
 * end-to-end across all 3 models!
 */
export function deriveRiskQueryFromForecast(dataset, currentQueryRow, patchtstByChannel, timestralBands, focusChannelIdx) {
  const next = { ...(currentQueryRow || {}) };
  const bridge = dataset?.tabular?.forecastBridge;
  if (!bridge || !patchtstByChannel?.length) return { queryRow: next, updatedFields: [] };

  const updatedFields = [];
  for (const [field, spec] of Object.entries(bridge)) {
    const pred = patchtstByChannel[spec.channelIndex];
    if (!pred?.length) continue;

    let val;
    if (spec.agg === "peak") {
      val = Math.max(...pred);
      if (spec.channelIndex === focusChannelIdx && timestralBands?.p75?.length) {
        val = Math.max(val, ...timestralBands.p75);
      }
    } else if (spec.agg === "min") {
      val = Math.min(...pred);
      if (spec.channelIndex === focusChannelIdx && timestralBands?.p25?.length) {
        val = Math.min(val, ...timestralBands.p25);
      }
    } else {
      let s = 0;
      for (let i = 0; i < pred.length; i++) s += pred[i];
      val = s / pred.length;
    }

    const clamped = clamp(val, spec.min ?? -Infinity, spec.max ?? Infinity);
    next[field] = roundTo(clamped, spec.decimals ?? 2);
    updatedFields.push(field);
  }
  return { queryRow: next, updatedFields };
}

/**
 * Resolve the overall studio status bar state from per-stage run outcomes.
 * Guarantees that non-disposed stage warnings/errors are NEVER overwritten by `.status.ok`,
 * while user-initiated Release (`disposed`) stays calm & neutral (never flashes `.status.err`).
 */
export function resolvePipelineStatus(outcomes = []) {
  const nonDisposedErrors = outcomes.filter((o) => o.status === "error" && !o.disposed);
  const warnings = outcomes.filter((o) => o.status === "warn");
  const okItems = outcomes.filter((o) => o.status === "ok");
  const disposedItems = outcomes.filter((o) => o.status === "disposed" || o.disposed);

  if (nonDisposedErrors.length > 0 && okItems.length === 0) {
    const detail = nonDisposedErrors.map((e) => `${e.label}: ${e.message}`).join(" · ");
    return { tone: "err", text: `Model run failed — ${detail}` };
  }
  if (nonDisposedErrors.length > 0 || warnings.length > 0) {
    const okNames = okItems.map((x) => `${x.label} (${x.ms} ms)`).join(" + ");
    const issues = [...nonDisposedErrors, ...warnings].map((w) => `${w.label}: ${w.message}`).join(" · ");
    return {
      tone: "warn",
      text: okNames ? `${okNames} completed · Warning — ${issues}` : `Warning — ${issues}`,
    };
  }
  if (okItems.length > 0) {
    const summary = okItems.map((x) => `${x.label} ${x.ms} ms`).join(" · ");
    return { tone: "ok", text: `Live local inference complete — ${summary} (0 NaNs · 0 uploads).` };
  }
  if (disposedItems.length > 0) {
    return { tone: "", text: "Model released from memory. Cached weights stay on your device." };
  }
  return { tone: "", text: "Ready. Load the Forecast Pack (~22 MB) or Full Studio (~138 MB) to run locally." };
}

// ── Formula-Safe RFC 4180 CSV & Immutable Snapshot JSON Exporters ────────────────────────────────

const FORMULA_INJECTION_RE = /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/;
const PURE_SIGNED_NUMBER_RE = /^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/;

/**
 * Escape one CSV cell per RFC 4180 with OWASP spreadsheet formula-injection neutralization.
 * Preserves pure finite numbers (including negative floats like -12.34) while neutralizing
 * formulas or strings beginning with =, +, -, @, tab, or CR/LF (even after leading spaces).
 */
export function escapeCsvCell(value) {
  if (typeof value === "number") {
    return Number.isFinite(value) ? String(value) : "";
  }
  let s = value === null || value === undefined ? "" : String(value);
  if (FORMULA_INJECTION_RE.test(s) && !PURE_SIGNED_NUMBER_RE.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/**
 * Capture an immutable deep-cloned snapshot of the Studio's live inference results so
 * async export serialization cannot be torn by subsequent edits or re-runs.
 */
export function captureStudioSnapshot({
  dataset,
  focusChannelIndex = 0,
  patchtstResult = null,
  timestralResult = null,
  kumoResult = null,
  locoRanking = null,
  queryRow = null,
  telemetry = null,
  timingsMs = {},
  exportedAt = new Date().toISOString(),
}) {
  const focusCh = dataset?.channels?.[focusChannelIndex] || dataset?.channels?.[0] || { name: "CH0", label: "Channel 0", unit: "" };
  const channelNames = (dataset?.channels || []).slice(0, PATCHTST_CHANNELS).map((c) => c.name);
  const ptByChannel = patchtstResult?.byChannel
    ? patchtstResult.byChannel.slice(0, channelNames.length).map((arr) => Array.from(arr))
    : null;
  const tmAligned = timestralResult?.bands &&
    (timestralResult.channelIndex === undefined || timestralResult.channelIndex === focusChannelIndex);
  const tmBands = tmAligned
    ? {
        horizon: timestralResult.bands.horizon,
        p05: Array.from(timestralResult.bands.p05),
        p25: Array.from(timestralResult.bands.p25),
        p50: Array.from(timestralResult.bands.p50),
        p75: Array.from(timestralResult.bands.p75),
        p95: Array.from(timestralResult.bands.p95),
        meanSpread90: timestralResult.bands.meanSpread90,
      }
    : null;
  const kumoSnap = kumoResult?.predictions?.[0]
    ? {
        targetCol: dataset?.tabular?.targetCol || "target",
        classes: [...(kumoResult.classes || [])],
        contextCount: kumoResult.contextCount,
        prediction: {
          predLabel: kumoResult.predictions[0].predLabel,
          predIndex: kumoResult.predictions[0].predIndex,
          confidence: kumoResult.predictions[0].confidence,
          margin: kumoResult.predictions[0].margin,
          entropy: kumoResult.predictions[0].entropy,
          probs: [...(kumoResult.predictions[0].probs || [])],
        },
        queryRow: { ...(queryRow || {}) },
        locoRanking: Array.isArray(locoRanking)
          ? locoRanking.map((r) => ({
              column: r.column,
              value: r.value,
              tvDistance: r.tvDistance,
              targetProbDrop: r.targetProbDrop,
              flipped: Boolean(r.flipped),
              ablatedLabel: r.ablatedLabel,
            }))
          : [],
      }
    : null;

  return Object.freeze({
    schema: "webai.instant-ml-studio.v1",
    exportedAt,
    datasetId: dataset?.id || "custom",
    datasetTitle: dataset?.title || "Instant ML Dataset",
    cadence: dataset?.cadence || "step",
    focusChannelIndex,
    focusChannelName: focusCh.name,
    focusChannelLabel: focusCh.label || focusCh.name,
    focusChannelUnit: focusCh.unit || "",
    channelNames,
    patchtstByChannel: ptByChannel,
    timestralBands: tmBands,
    kumo: kumoSnap,
    telemetry: telemetry ? { ...telemetry } : null,
    timingsMs: { ...timingsMs },
    models: [
      {
        stage: "patchtst",
        modelId: "onnx-community/granite-timeseries-patchtst",
        dtype: "q8",
        sizeMB: 0.77,
        license: "Apache-2.0",
      },
      {
        stage: "timestral",
        modelId: "onnx-community/Timestral-5M-ONNX",
        dtype: "fp32",
        sizeMB: 21.2,
        license: "Mistral Modified MIT ($20M/mo cap; 2026 - Mistral AI)",
      },
      {
        stage: "kumo",
        modelId: "onnx-community/kumo-tabular-small-classifier-ONNX",
        dtype: "fp32",
        sizeMB: 115.8,
        license: "OpenMDW-1.1",
      },
    ],
  });
}

/**
 * Format an immutable Studio snapshot into formula-safe RFC 4180 CSV containing all 96 PatchTST
 * channel forecasts, 32-step Timestral 21-quantile bands, and Kumo risk summary metadata.
 */
export function formatStudioForecastCsv(snapshot) {
  const chNames = snapshot.channelNames || [];
  const pt = snapshot.patchtstByChannel;
  const tm = snapshot.timestralBands;
  const kumo = snapshot.kumo;

  const header = [
    "step",
    "dataset",
    "focus_channel",
    ...chNames.map((n) => `patchtst_${n}`),
    "timestral_p05",
    "timestral_p25",
    "timestral_p50",
    "timestral_p75",
    "timestral_p95",
    "kumo_risk_class",
    "kumo_confidence",
  ];
  const lines = [header.map(escapeCsvCell).join(",")];

  const horizon = pt?.[0]?.length || tm?.horizon || 0;
  for (let h = 0; h < horizon; h++) {
    const row = [
      h + 1,
      snapshot.datasetTitle,
      snapshot.focusChannelName,
      ...chNames.map((_, c) => (pt?.[c]?.[h] != null ? roundTo(pt[c][h], 4) : "")),
      h < (tm?.horizon || 0) ? roundTo(tm.p05[h], 4) : "",
      h < (tm?.horizon || 0) ? roundTo(tm.p25[h], 4) : "",
      h < (tm?.horizon || 0) ? roundTo(tm.p50[h], 4) : "",
      h < (tm?.horizon || 0) ? roundTo(tm.p75[h], 4) : "",
      h < (tm?.horizon || 0) ? roundTo(tm.p95[h], 4) : "",
      h === 0 && kumo ? kumo.prediction.predLabel : "",
      h === 0 && kumo ? roundTo(kumo.prediction.confidence, 4) : "",
    ];
    lines.push(row.map(escapeCsvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatStudioReportJson(snapshot) {
  return JSON.stringify(snapshot, null, 2) + "\n";
}

// ── Pure Studio Invariant Helpers (channel alignment, query parsing, LOCO invalidation, gating) ──

/**
 * Parse a raw numeric What-If query input value. An empty / whitespace-only field stays ""
 * so Kumo's preprocessing imputes it as a missing value (context mean) — never coerced to 0.
 */
export function parseQueryInputValue(raw) {
  const s = raw === null || raw === undefined ? "" : String(raw);
  if (s.trim() === "") return "";
  const n = Number(s);
  return Number.isFinite(n) ? n : "";
}

/**
 * Return Timestral-5M bands only when the univariate result was computed for the currently
 * focused channel; otherwise null so a stale channel's fan is never drawn, compared, or exported.
 */
export function alignedTimestralBands(timestralResult, focusChannelIndex) {
  if (!timestralResult?.bands) return null;
  return timestralResult.channelIndex === focusChannelIndex ? timestralResult.bands : null;
}

/**
 * Apply a field patch to the Kumo query row (only known feature keys). Returns the next row and
 * whether anything changed — callers MUST invalidate LOCO rankings when `changed` is true.
 */
export function applyQueryPatch(queryRow, patch = {}) {
  const next = { ...(queryRow || {}) };
  let changed = false;
  for (const [key, value] of Object.entries(patch || {})) {
    if (!(key in next)) continue;
    if (next[key] !== value) {
      next[key] = value;
      changed = true;
    }
  }
  return { queryRow: next, changed };
}

/** Validate a What-If shock sigma (finite, within [-4, 4]); never silently treat NaN as a reset. */
export function validateShockSigma(sigma) {
  const n = typeof sigma === "number" ? sigma : Number(sigma);
  if (sigma === null || sigma === undefined || sigma === "" || !Number.isFinite(n)) {
    return { ok: false, error: "sigma must be a finite number in [-4, 4]" };
  }
  if (n < -4 || n > 4) {
    return { ok: false, error: `sigma ${n} is outside the allowed range [-4, 4]` };
  }
  return { ok: true, sigma: n };
}

/** True only when no inference, pack download, file ingestion, or shock paint is in progress. */
export function isStudioIdle(state) {
  return Boolean(state) && !state.busy && !state.packing && !state.isPaintingShock;
}

/** Sanitize a channel/dataset token for safe download filenames. */
export function sanitizeFileToken(value, fallback = "data") {
  const s = String(value ?? "").replace(/[^a-z0-9_-]+/gi, "-").replace(/^-+|-+$/g, "").toLowerCase();
  return s || fallback;
}
