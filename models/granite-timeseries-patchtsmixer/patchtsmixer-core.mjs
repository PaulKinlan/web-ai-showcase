// Pure, zero-DOM core logic for IBM Granite Time-Series PatchTSMixer
// (onnx-community/granite-timeseries-patchtsmixer; upstream ibm-granite/granite-timeseries-patchtsmixer).
//
// Grounded directly in the live Hugging Face config.json (sha 598e9a6739ec5fa8b3134e82102d000ad8171bc5):
//   architectures: ["PatchTSMixerForPrediction"], model_type: "patchtsmixer",
//   context_length: 512, prediction_length: 96, num_input_channels: 7,
//   patch_length: 16, patch_stride: 16 -> 512 / 16 = 32 exact patches (0 remainder steps),
//   d_model: 48, expansion_factor: 3 (hidden 144), num_layers: 2, gated_attn: true,
//   self_attn: false, norm_mlp: "LayerNorm", head_aggregation: "max_pool",
//   mode: "common_channel", scaling: true, use_positional_encoding: false.

export const CONTEXT_LENGTH = 512;
export const PREDICTION_LENGTH = 96;
export const NUM_CHANNELS = 7;
export const PATCH_LENGTH = 16;
export const PATCH_STRIDE = 16;
export const NUM_PATCHES = Math.floor((CONTEXT_LENGTH - PATCH_LENGTH) / PATCH_STRIDE) + 1; // 32
export const REMAINDER_STEPS = CONTEXT_LENGTH - (NUM_PATCHES - 1) * PATCH_STRIDE - PATCH_LENGTH; // 0
export const D_MODEL = 48;
export const EXPANSION_FACTOR = 3;
export const NUM_LAYERS = 2;
export const GATED_ATTN = true;
export const MIXER_MODE = "common_channel";

export const HF_MODEL_ID = "onnx-community/granite-timeseries-patchtsmixer";
export const UPSTREAM_MODEL_ID = "ibm-granite/granite-timeseries-patchtsmixer";
export const REVISION_SHA = "598e9a6739ec5fa8b3134e82102d000ad8171bc5";
export const TASK = "time-series-forecasting";
export const MODALITY = "tabular";
export const FAMILY = "granite-timeseries-patchtsmixer";
export const LICENSE = "apache-2.0";
export const DTYPE = "int8";
export const MODEL_FILE = "onnx/model_int8.onnx";
export const WEIGHTS_BYTES = 293870;
export const CONFIG_BYTES = 1229;
export const TOTAL_BYTES = WEIGHTS_BYTES + CONFIG_BYTES; // 295,099 B
export const MODEL_SIZE_MB = 0.29;

export const STAGE2_HF_ID = "onnx-community/granite-timeseries-patchtst";
export const STAGE2_UPSTREAM_ID = "ibm-granite/granite-timeseries-patchtst";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 0.77;
export const COMBINED_MULTI_SIZE_MB = Number((MODEL_SIZE_MB + STAGE2_SIZE_MB).toFixed(2)); // 1.06

export const MAX_UPLOAD_BYTES = 2 * 1024 * 1024; // 2 MB CSV/JSON guard

// ── Deterministic PRNG (Mulberry32) for reproducible 7-channel telemetry ─────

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

// ── 4 Overview/Lab Presets + 2 Extended Batch Queue Assets (720 steps each) ──

function buildEttGridPreset() {
  const N = 720; // 30 days hourly -> 112 extra history + 512 context + 96 holdout truth
  const rng = mulberry32(20261201);
  const channels = [
    { name: "HUFL", label: "High Useful Load", unit: "MW", values: new Float64Array(N) },
    { name: "HULL", label: "High Useless Load", unit: "MVAR", values: new Float64Array(N) },
    { name: "MUFL", label: "Mid Useful Load", unit: "MW", values: new Float64Array(N) },
    { name: "MULL", label: "Mid Useless Load", unit: "MVAR", values: new Float64Array(N) },
    { name: "LUFL", label: "Low Useful Load", unit: "MW", values: new Float64Array(N) },
    { name: "LULL", label: "Low Useless Load", unit: "MVAR", values: new Float64Array(N) },
    { name: "OT", label: "Oil Temperature", unit: "°C", values: new Float64Array(N) },
  ];

  let oilTemp = 26.8;
  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const d = Math.floor(t / 24) % 7;
    const wknd = d >= 5 ? 0.87 : 1.0;
    const diurnal = Math.sin((2 * Math.PI * (h - 7)) / 24);
    const evening = 0.52 * Math.sin((4 * Math.PI * (h - 14)) / 24);
    const weekly = Math.sin((2 * Math.PI * t) / 168);

    const hufl = (14.4 + 5.6 * diurnal + 2.0 * evening + 1.3 * weekly) * wknd + gaussian(rng) * 0.42;
    const hull = 3.15 + 1.12 * Math.cos((2 * Math.PI * (h - 5)) / 24) + 0.34 * weekly + gaussian(rng) * 0.15;
    const mufl = 0.74 * hufl + 1.75 * Math.sin((2 * Math.PI * (h - 9)) / 24) + gaussian(rng) * 0.32;
    const mull = 1.95 + 0.62 * diurnal + 0.24 * Math.cos((2 * Math.PI * t) / 84) + gaussian(rng) * 0.11;
    const lufl = 4.5 + 1.65 * diurnal + 0.78 * evening + 0.48 * weekly + gaussian(rng) * 0.19;
    const lull = 1.08 + 0.36 * Math.sin((2 * Math.PI * (h - 3)) / 24) + gaussian(rng) * 0.08;

    const targetTemp = 21.8 + 0.66 * hufl + 2.5 * Math.sin((2 * Math.PI * (h - 10)) / 24) + 1.7 * weekly;
    oilTemp = oilTemp * 0.82 + targetTemp * 0.18 + gaussian(rng) * 0.2;

    channels[0].values[t] = Number(hufl.toFixed(3));
    channels[1].values[t] = Number(hull.toFixed(3));
    channels[2].values[t] = Number(mufl.toFixed(3));
    channels[3].values[t] = Number(mull.toFixed(3));
    channels[4].values[t] = Number(lufl.toFixed(3));
    channels[5].values[t] = Number(lull.toFixed(3));
    channels[6].values[t] = Number(oilTemp.toFixed(3));
  }

  return {
    id: "ett-grid",
    title: "ETT-like Grid Load & Thermal",
    shortTitle: "Grid Load & Thermal",
    subtitle: "7 hourly transformer sensors · HUFL..OT",
    cadence: "1h",
    seasonPeriod: 24,
    defaultChannel: 6, // OT
    assetGroup: "Substation Alpha",
    description:
      "Mirrors IBM's ETTh1 pretraining schema: six electrical transformer load channels (HUFL, HULL, MUFL, MULL, LUFL, LULL) coupled with thermal-lagged Oil Temperature (OT).",
    channels,
  };
}

function buildCloudServerPreset() {
  const N = 720;
  const rng = mulberry32(20261202);
  const channels = [
    { name: "CPU", label: "CPU Utilization", unit: "%", values: new Float64Array(N) },
    { name: "MEM", label: "Memory Used", unit: "GB", values: new Float64Array(N) },
    { name: "NET", label: "Network Egress", unit: "Mbps", values: new Float64Array(N) },
    { name: "LAT", label: "p95 Latency", unit: "ms", values: new Float64Array(N) },
    { name: "IOPS", label: "NVMe Disk IOPS", unit: "k/s", values: new Float64Array(N) },
    { name: "RPS", label: "Request Rate", unit: "k/s", values: new Float64Array(N) },
    { name: "ERR", label: "Error Rate", unit: "/min", values: new Float64Array(N) },
  ];

  let mem = 44.0;
  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const d = Math.floor(t / 24) % 7;
    const biz = d < 5 ? 1.0 : 0.74;
    const wave = 0.5 + 0.5 * Math.sin((2 * Math.PI * (h - 8)) / 24);
    const noonBump = Math.exp(-0.5 * ((h - 14) / 3.1) ** 2);
    const drift = (t / N) * 4.0;
    // Unforecasted traffic surge inside holdout tail (t = 650..666) for anomaly verification
    const surge = t >= 650 && t <= 666 ? Math.sin(((t - 650) / 16) * Math.PI) : 0;

    const rps = Math.max(1.5, (9.0 + 16.0 * wave + 5.8 * noonBump) * biz + drift * 0.35 + 15.5 * surge + gaussian(rng) * 0.5);
    const cpu = Math.min(97, Math.max(10, 17 + 2.1 * rps + 3.2 * Math.sin((2 * Math.PI * t) / 12) + gaussian(rng) * 1.0));
    mem = mem + 0.13 + 0.014 * rps - (t % 96 === 0 ? 11.0 : 0);
    mem = Math.max(36, Math.min(79, mem + gaussian(rng) * 0.24));
    const net = Math.max(50, 145 + 19.2 * rps + 24 * Math.sin((2 * Math.PI * t) / 48) + gaussian(rng) * 6.8);
    const lat = Math.max(7, 13 + 0.4 * cpu + 20 * Math.max(0, (cpu - 66) / 30) ** 2 + 26 * surge + gaussian(rng) * 0.85);
    const iops = Math.max(0.9, 3.2 + 0.46 * rps + 1.6 * Math.cos((2 * Math.PI * (h - 2)) / 24) + gaussian(rng) * 0.28);
    const err = Math.max(0, 1.1 + 0.035 * Math.max(0, cpu - 56) + 18.0 * surge + gaussian(rng) * 0.35);

    channels[0].values[t] = Number(cpu.toFixed(3));
    channels[1].values[t] = Number(mem.toFixed(3));
    channels[2].values[t] = Number(net.toFixed(3));
    channels[3].values[t] = Number(lat.toFixed(3));
    channels[4].values[t] = Number(iops.toFixed(3));
    channels[5].values[t] = Number(rps.toFixed(3));
    channels[6].values[t] = Number(err.toFixed(3));
  }

  return {
    id: "cloud-server",
    title: "Cloud Server CPU/Mem/Net",
    shortTitle: "Cloud Server Fleet",
    subtitle: "7 cluster metrics · CPU, MEM, NET, p95",
    cadence: "1h",
    seasonPeriod: 24,
    defaultChannel: 0, // CPU
    assetGroup: "us-east-prod-01",
    description:
      "Production cloud microservices telemetry across 7 synchronized SRE streams with diurnal business cycles, periodic memory releases, and a release surge in the holdout tail.",
    channels,
  };
}

function buildRetailTransitPreset() {
  const N = 720;
  const rng = mulberry32(20261203);
  const channels = [
    { name: "FOOT", label: "Store Footfall", unit: "ppl/h", values: new Float64Array(N) },
    { name: "ORD", label: "Checkout Orders", unit: "ord/h", values: new Float64Array(N) },
    { name: "BASK", label: "Basket Size", unit: "USD", values: new Float64Array(N) },
    { name: "RAIL", label: "Metro Riders", unit: "k/h", values: new Float64Array(N) },
    { name: "BUS", label: "Bus Boardings", unit: "k/h", values: new Float64Array(N) },
    { name: "WAIT", label: "Platform Wait", unit: "min", values: new Float64Array(N) },
    { name: "REV", label: "Hourly Revenue", unit: "kUSD", values: new Float64Array(N) },
  ];

  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const d = Math.floor(t / 24) % 7;
    const isWknd = d >= 5;
    const morningRush = Math.exp(-0.5 * ((h - 8.5) / 1.7) ** 2) * (isWknd ? 0.35 : 1.0);
    const eveningRush = Math.exp(-0.5 * ((h - 17.5) / 2.0) ** 2) * (isWknd ? 0.55 : 1.0);
    const shopArc = Math.exp(-0.5 * ((h - 14.5) / 3.8) ** 2) * (isWknd ? 1.28 : 0.94);
    const promo = t >= 662 && t <= 674 ? Math.sin(((t - 662) / 12) * Math.PI) : 0;

    const rail = Math.max(0.4, 2.2 + 11.8 * morningRush + 12.4 * eveningRush + 3.1 * shopArc + 4.8 * promo + gaussian(rng) * 0.38);
    const bus = Math.max(0.3, 1.5 + 6.4 * morningRush + 6.9 * eveningRush + 2.4 * shopArc + 2.1 * promo + gaussian(rng) * 0.25);
    const foot = Math.max(12, 42 + 245 * shopArc + 38 * eveningRush + 135 * promo + gaussian(rng) * 8.5);
    const ord = Math.max(4, foot * 0.34 + 6.5 * shopArc + gaussian(rng) * 2.8);
    const bask = Math.max(18, 36 + 11.5 * shopArc + (isWknd ? 6.2 : 0) + 4.5 * promo + gaussian(rng) * 1.4);
    const wait = Math.max(1.8, 3.6 + 0.22 * (rail + bus) + 2.8 * promo + gaussian(rng) * 0.22);
    const rev = Math.max(0.2, (ord * bask) / 1000 + gaussian(rng) * 0.14);

    channels[0].values[t] = Number(foot.toFixed(2));
    channels[1].values[t] = Number(ord.toFixed(2));
    channels[2].values[t] = Number(bask.toFixed(2));
    channels[3].values[t] = Number(rail.toFixed(3));
    channels[4].values[t] = Number(bus.toFixed(3));
    channels[5].values[t] = Number(wait.toFixed(3));
    channels[6].values[t] = Number(rev.toFixed(3));
  }

  return {
    id: "retail-transit",
    title: "Retail & Transit Demand",
    shortTitle: "Retail & Transit",
    subtitle: "7 demand feeds · Footfall, Orders, Rail, Rev",
    cadence: "1h",
    seasonPeriod: 24,
    defaultChannel: 0, // FOOT
    assetGroup: "Central Hub District",
    description:
      "Coupled urban mobility and retail demand telemetry: bimodal weekday commuter peaks on metro/bus lines feeding afternoon store footfall, checkout orders, and hourly revenue.",
    channels,
  };
}

function buildHvacTelemetryPreset() {
  const N = 720;
  const rng = mulberry32(20261204);
  const channels = [
    { name: "SUP", label: "Supply Air Temp", unit: "°C", values: new Float64Array(N) },
    { name: "RET", label: "Return Air Temp", unit: "°C", values: new Float64Array(N) },
    { name: "CO2", label: "Zone CO2", unit: "ppm", values: new Float64Array(N) },
    { name: "CHL", label: "Chiller Power", unit: "kW", values: new Float64Array(N) },
    { name: "CFM", label: "Airflow Rate", unit: "CFM", values: new Float64Array(N) },
    { name: "OUT", label: "Outside Temp", unit: "°C", values: new Float64Array(N) },
    { name: "RH", label: "Indoor Humidity", unit: "%RH", values: new Float64Array(N) },
  ];

  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const d = Math.floor(t / 24) % 7;
    const occupied = d < 5 && h >= 8 && h <= 18 ? 1 : 0;
    const occSmooth = d < 5 ? Math.exp(-0.5 * ((h - 13) / 3.5) ** 2) : 0.14;
    const out = 20.8 + 7.1 * Math.sin((2 * Math.PI * (h - 9)) / 24) + 1.9 * Math.sin((2 * Math.PI * t) / 168) + gaussian(rng) * 0.34;
    const fault = t >= 668 && t <= 686 ? Math.sin(((t - 668) / 18) * Math.PI) : 0;

    const co2 = 420 + 455 * occSmooth + 62 * occupied + 195 * fault + gaussian(rng) * 11;
    const cfm = 1220 + 2050 * occSmooth + (310 * Math.max(0, out - 24)) / 6 + gaussian(rng) * 32;
    const sup = 13.7 - 1.35 * occSmooth + 3.4 * fault + gaussian(rng) * 0.17;
    const ret = 21.7 + 1.45 * occSmooth + 0.19 * (out - 21) + 3.0 * fault + gaussian(rng) * 0.15;
    const chl = Math.max(12, 23 + 51 * occSmooth + 3.7 * Math.max(0, out - 18) + 29 * fault + gaussian(rng) * 1.5);
    const rh = Math.min(72, Math.max(34, 48 + 6.8 * Math.sin((2 * Math.PI * (h - 5)) / 24) - 4.1 * occSmooth + gaussian(rng) * 0.75));

    channels[0].values[t] = Number(sup.toFixed(3));
    channels[1].values[t] = Number(ret.toFixed(3));
    channels[2].values[t] = Number(co2.toFixed(2));
    channels[3].values[t] = Number(chl.toFixed(3));
    channels[4].values[t] = Number(cfm.toFixed(2));
    channels[5].values[t] = Number(out.toFixed(3));
    channels[6].values[t] = Number(rh.toFixed(3));
  }

  return {
    id: "hvac-telemetry",
    title: "HVAC Telemetry",
    shortTitle: "HVAC Telemetry",
    subtitle: "7 building sensors · Supply, CO2, Chiller, CFM",
    cadence: "1h",
    seasonPeriod: 24,
    defaultChannel: 3, // CHL
    assetGroup: "Tower West AHU-4",
    description:
      "Commercial HVAC air-handling telemetry combining outdoor weather forcing, weekday occupancy CO2 cycles, chiller electrical load, and a damper fault in the holdout tail.",
    channels,
  };
}

function buildSolarMicrogridAsset() {
  const N = 720;
  const rng = mulberry32(20261205);
  const channels = [
    { name: "PV", label: "Solar Array Out", unit: "kW", values: new Float64Array(N) },
    { name: "IRR", label: "Solar Irradiance", unit: "W/m²", values: new Float64Array(N) },
    { name: "WND", label: "Wind Speed", unit: "m/s", values: new Float64Array(N) },
    { name: "SOC", label: "Battery SoC", unit: "%", values: new Float64Array(N) },
    { name: "INV", label: "Inverter Temp", unit: "°C", values: new Float64Array(N) },
    { name: "LOAD", label: "Microgrid Load", unit: "kW", values: new Float64Array(N) },
    { name: "FREQ", label: "Grid Frequency", unit: "Hz", values: new Float64Array(N) },
  ];

  let soc = 62;
  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const cloud = 0.85 + 0.15 * Math.cos((2 * Math.PI * t) / 72);
    const dayArc = Math.max(0, Math.sin((Math.PI * (h - 6)) / 12));
    const irr = h >= 6 && h <= 18 ? Math.max(0, 810 * dayArc * cloud + gaussian(rng) * 16) : Math.max(0, gaussian(rng) * 1.2);
    const pv = Math.max(0, irr * 0.148 + gaussian(rng) * 1.1);
    const wnd = Math.max(1.1, 6.4 + 2.3 * Math.sin((2 * Math.PI * (h - 13)) / 24) + gaussian(rng) * 0.42);
    const load = Math.max(18, 52 + 24 * Math.sin((2 * Math.PI * (h - 9)) / 24) + gaussian(rng) * 1.8);
    soc = Math.max(15, Math.min(98, soc + (pv - load) * 0.12 + gaussian(rng) * 0.35));
    const inv = 26 + 0.24 * pv + 4.2 * Math.sin((2 * Math.PI * (h - 10)) / 24) + gaussian(rng) * 0.35;
    const freq = 60.0 + 0.018 * Math.sin((2 * Math.PI * t) / 24) + gaussian(rng) * 0.008;

    channels[0].values[t] = Number(pv.toFixed(3));
    channels[1].values[t] = Number(irr.toFixed(2));
    channels[2].values[t] = Number(wnd.toFixed(3));
    channels[3].values[t] = Number(soc.toFixed(3));
    channels[4].values[t] = Number(inv.toFixed(3));
    channels[5].values[t] = Number(load.toFixed(3));
    channels[6].values[t] = Number(freq.toFixed(4));
  }

  return {
    id: "solar-microgrid",
    title: "Solar Microgrid Inverter",
    shortTitle: "Solar Microgrid",
    subtitle: "7 inverter feeds · PV, Irradiance, SoC",
    cadence: "1h",
    seasonPeriod: 24,
    defaultChannel: 0,
    assetGroup: "Microgrid Array B",
    description: "Distributed solar PV, battery state-of-charge, inverter thermal state, and site load.",
    channels,
  };
}

function buildColdChainAsset() {
  const N = 720;
  const rng = mulberry32(20261206);
  const channels = [
    { name: "CORE", label: "Cold Room Temp", unit: "°C", values: new Float64Array(N) },
    { name: "EVAP", label: "Evaporator Temp", unit: "°C", values: new Float64Array(N) },
    { name: "COMP", label: "Compressor Amp", unit: "A", values: new Float64Array(N) },
    { name: "DOOR", label: "Door Openings", unit: "/h", values: new Float64Array(N) },
    { name: "AMB", label: "Dock Ambient", unit: "°C", values: new Float64Array(N) },
    { name: "HUM", label: "Vault Humidity", unit: "%RH", values: new Float64Array(N) },
    { name: "KWH", label: "Reefer Power", unit: "kW", values: new Float64Array(N) },
  ];

  for (let t = 0; t < N; t++) {
    const h = t % 24;
    const defrost = t % 24 === 3 ? 1.8 : 0;
    const dockShift = h >= 6 && h <= 16 ? Math.sin(((h - 6) / 10) * Math.PI) : 0;
    const doorStuck = t >= 644 && t <= 658 ? Math.sin(((t - 644) / 14) * Math.PI) : 0;
    const amb = 18.5 + 5.8 * Math.sin((2 * Math.PI * (h - 9)) / 24) + gaussian(rng) * 0.35;
    const door = Math.max(0, 1.5 + 14.0 * dockShift + 22.0 * doorStuck + gaussian(rng) * 0.9);
    const core = -18.2 + 0.65 * defrost + 0.08 * door + 4.9 * doorStuck + gaussian(rng) * 0.16;
    const evap = core - 4.2 - 0.5 * dockShift + 2.8 * doorStuck + gaussian(rng) * 0.18;
    const comp = Math.max(4, 14.5 + 2.8 * dockShift + 0.15 * amb + 6.8 * doorStuck + gaussian(rng) * 0.32);
    const hum = Math.min(92, Math.max(55, 68 + 4.5 * dockShift + 9.5 * doorStuck + gaussian(rng) * 0.9));
    const kwh = Math.max(1.5, comp * 0.42 + gaussian(rng) * 0.12);

    channels[0].values[t] = Number(core.toFixed(3));
    channels[1].values[t] = Number(evap.toFixed(3));
    channels[2].values[t] = Number(comp.toFixed(3));
    channels[3].values[t] = Number(door.toFixed(2));
    channels[4].values[t] = Number(amb.toFixed(3));
    channels[5].values[t] = Number(hum.toFixed(2));
    channels[6].values[t] = Number(kwh.toFixed(3));
  }

  return {
    id: "cold-chain",
    title: "Cold-Chain Logistics Vault",
    shortTitle: "Cold-Chain Vault",
    subtitle: "7 freezer sensors · Core Temp, Door, Comp",
    cadence: "1h",
    seasonPeriod: 24,
    defaultChannel: 0,
    assetGroup: "Pharma Depot #3",
    description: "Sub-zero cold storage telemetry with daily defrost pulses, loading-dock shifts, and a door-seal breach in the holdout tail.",
    channels,
  };
}

export const PRESETS = Object.freeze([
  buildEttGridPreset(),
  buildCloudServerPreset(),
  buildRetailTransitPreset(),
  buildHvacTelemetryPreset(),
]);

export const BATCH_ASSETS = Object.freeze([
  ...PRESETS,
  buildSolarMicrogridAsset(),
  buildColdChainAsset(),
]);

export function getPresetById(id) {
  return PRESETS.find((p) => p.id === id) || PRESETS[0];
}

export function getAssetById(id) {
  return BATCH_ASSETS.find((a) => a.id === id) || BATCH_ASSETS[0];
}

// ── Windowing, Imputation & [1, 512, 7] Tensor Packing ───────────────────────

export function splitSeriesWindow(source, { splitIndex = null } = {}) {
  const total = source.channels[0].values.length;
  const split = splitIndex != null
    ? Math.max(16, Math.min(total - 1, splitIndex))
    : total >= CONTEXT_LENGTH + PREDICTION_LENGTH
      ? total - PREDICTION_LENGTH
      : Math.max(16, total - Math.min(PREDICTION_LENGTH, Math.floor(total * 0.25)));
  const start = Math.max(0, split - CONTEXT_LENGTH);
  const horizon = Math.min(PREDICTION_LENGTH, Math.max(0, total - split));

  return {
    splitIndex: split,
    startIndex: start,
    horizon,
    contextByChannel: source.channels.map((ch) => ch.values.slice(start, split)),
    holdoutByChannel: horizon > 0
      ? source.channels.map((ch) => ch.values.slice(split, split + horizon))
      : null,
  };
}

export function computeBasicStats(arr) {
  let n = 0;
  let sum = 0;
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (!Number.isFinite(v)) continue;
    n++;
    sum += v;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (!n) return { count: 0, mean: 0, std: 1, min: 0, max: 0 };
  const mean = sum / n;
  let sq = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (!Number.isFinite(v)) continue;
    const d = v - mean;
    sq += d * d;
  }
  const std = Math.sqrt(sq / n) || 1;
  return { count: n, mean, std, min, max };
}

export function imputeChannelLinear(raw) {
  const n = raw.length;
  const out = new Float64Array(n);
  let imputedCount = 0;
  const validIdx = [];
  for (let i = 0; i < n; i++) {
    const v = Number(raw[i]);
    if (Number.isFinite(v)) {
      out[i] = v;
      validIdx.push(i);
    } else {
      out[i] = Number.NaN;
      imputedCount++;
    }
  }
  if (!validIdx.length) {
    out.fill(0);
    return { values: out, imputedCount: n };
  }
  if (!imputedCount) return { values: out, imputedCount: 0 };

  const first = validIdx[0];
  for (let i = 0; i < first; i++) out[i] = out[first];
  const last = validIdx[validIdx.length - 1];
  for (let i = last + 1; i < n; i++) out[i] = out[last];

  for (let k = 0; k < validIdx.length - 1; k++) {
    const a = validIdx[k];
    const b = validIdx[k + 1];
    if (b - a <= 1) continue;
    const va = out[a];
    const vb = out[b];
    for (let i = a + 1; i < b; i++) {
      out[i] = va + ((vb - va) * (i - a)) / (b - a);
    }
  }
  return { values: out, imputedCount };
}

export function fitChannelLength(values, targetLen = CONTEXT_LENGTH) {
  const n = values.length;
  const out = new Float64Array(targetLen);
  if (n >= targetLen) {
    out.set(values.subarray ? values.subarray(n - targetLen) : values.slice(n - targetLen));
    return { values: out, paddedSteps: 0 };
  }
  const pad = targetLen - n;
  const lead = n > 0 && Number.isFinite(values[0]) ? values[0] : 0;
  out.fill(lead, 0, pad);
  out.set(values, pad);
  return { values: out, paddedSteps: pad };
}

export function packPastValues(channelsRaw) {
  if (!Array.isArray(channelsRaw) || channelsRaw.length === 0) {
    throw new Error("At least 1 numeric time-series channel is required.");
  }
  const activeChannelCount = Math.min(NUM_CHANNELS, channelsRaw.length);
  const context7 = [];
  const channelStats = [];
  const paddedChannelIndices = [];
  let totalImputed = 0;
  let paddedSteps = 0;

  for (let c = 0; c < NUM_CHANNELS; c++) {
    const srcIdx = c < activeChannelCount ? c : c % activeChannelCount;
    if (c >= activeChannelCount) paddedChannelIndices.push(c);
    const imp = imputeChannelLinear(channelsRaw[srcIdx]);
    if (c < activeChannelCount) totalImputed += imp.imputedCount;
    const fitted = fitChannelLength(imp.values, CONTEXT_LENGTH);
    if (c === 0) paddedSteps = fitted.paddedSteps;
    context7.push(fitted.values);
    channelStats.push(computeBasicStats(fitted.values));
  }

  const pastValues = new Float32Array(CONTEXT_LENGTH * NUM_CHANNELS);
  for (let t = 0; t < CONTEXT_LENGTH; t++) {
    const row = t * NUM_CHANNELS;
    for (let c = 0; c < NUM_CHANNELS; c++) {
      pastValues[row + c] = context7[c][t];
    }
  }

  return {
    pastValues,
    dims: [1, CONTEXT_LENGTH, NUM_CHANNELS],
    context7,
    channelStats,
    activeChannelCount,
    paddedChannelIndices,
    totalImputed,
    paddedSteps,
  };
}

export function unpackPredictions(flatPred) {
  const expected = PREDICTION_LENGTH * NUM_CHANNELS;
  if (!flatPred || flatPred.length < expected) {
    throw new Error(`Expected at least ${expected} prediction values ([1, 96, 7]), got ${flatPred?.length ?? 0}.`);
  }
  const byChannel = Array.from({ length: NUM_CHANNELS }, () => new Float32Array(PREDICTION_LENGTH));
  let nanCount = 0;
  for (let h = 0; h < PREDICTION_LENGTH; h++) {
    const row = h * NUM_CHANNELS;
    for (let c = 0; c < NUM_CHANNELS; c++) {
      const v = flatPred[row + c];
      if (!Number.isFinite(v)) nanCount++;
      byChannel[c][h] = v;
    }
  }
  return { byChannel, nanCount };
}

// ── Forecast Baselines, Accuracy Metrics & Channel Stats ─────────────────────

export function seasonalNaiveForecast(context7, horizon = PREDICTION_LENGTH, period = 24) {
  const p = Math.max(1, Math.min(period, CONTEXT_LENGTH));
  return context7.map((ctx) => {
    const out = new Float32Array(horizon);
    for (let h = 0; h < horizon; h++) {
      out[h] = ctx[CONTEXT_LENGTH - p + (h % p)];
    }
    return out;
  });
}

export function evaluateChannelMetrics(actual, pred, naive = null) {
  const len = Math.min(actual?.length || 0, pred?.length || 0);
  if (!len) {
    return { count: 0, mae: null, rmse: null, smape: null, naiveMae: null, skillRatio: null };
  }
  let absSum = 0;
  let sqSum = 0;
  let smapeSum = 0;
  let naiveAbs = 0;
  let valid = 0;
  let naiveValid = 0;

  for (let i = 0; i < len; i++) {
    const a = actual[i];
    const p = pred[i];
    if (!Number.isFinite(a) || !Number.isFinite(p)) continue;
    const err = p - a;
    absSum += Math.abs(err);
    sqSum += err * err;
    const denom = Math.abs(a) + Math.abs(p);
    smapeSum += denom > 1e-8 ? (2 * Math.abs(err)) / denom : 0;
    valid++;
    if (naive && Number.isFinite(naive[i])) {
      naiveAbs += Math.abs(naive[i] - a);
      naiveValid++;
    }
  }
  if (!valid) {
    return { count: 0, mae: null, rmse: null, smape: null, naiveMae: null, skillRatio: null };
  }
  const mae = absSum / valid;
  const rmse = Math.sqrt(sqSum / valid);
  const smape = (smapeSum / valid) * 100;
  const naiveMae = naiveValid === valid ? naiveAbs / valid : null;
  const skillRatio = naiveMae != null && mae > 1e-9 ? naiveMae / mae : null;
  return { count: valid, mae, rmse, smape, naiveMae, skillRatio };
}

export function evaluateMultivariateMetrics(actualByCh, predByCh, naiveByCh = null, activeCount = NUM_CHANNELS) {
  const count = Math.min(activeCount, predByCh.length);
  const perChannel = [];
  let maeSum = 0;
  let rmseSum = 0;
  let smapeSum = 0;
  let skillSum = 0;
  let validCh = 0;
  let skillCh = 0;

  for (let c = 0; c < count; c++) {
    const predStats = computeBasicStats(predByCh[c]);
    const act = actualByCh?.[c] || null;
    const nve = naiveByCh?.[c] || null;
    const m = act ? evaluateChannelMetrics(act, predByCh[c], nve) : evaluateChannelMetrics([], predByCh[c], null);
    let chNan = 0;
    for (let i = 0; i < predByCh[c].length; i++) {
      if (!Number.isFinite(predByCh[c][i])) chNan++;
    }
    perChannel.push({ channelIndex: c, ...m, predStats, nanCount: chNan });
    if (m.mae != null) {
      maeSum += m.mae;
      rmseSum += m.rmse;
      smapeSum += m.smape;
      validCh++;
    }
    if (m.skillRatio != null) {
      skillSum += m.skillRatio;
      skillCh++;
    }
  }

  return {
    activeCount: count,
    perChannel,
    meanMae: validCh ? maeSum / validCh : null,
    meanRmse: validCh ? rmseSum / validCh : null,
    meanSmape: validCh ? smapeSum / validCh : null,
    meanSkillRatio: skillCh ? skillSum / skillCh : null,
  };
}

// ── Basics: Patch-16 × 32 Window Decomposition & Cross-Channel Ablation ──────

export function computePatch16Tokens(channel512) {
  const stats = computeBasicStats(channel512);
  const patches = [];
  let maxStd = 0;
  for (let p = 0; p < NUM_PATCHES; p++) {
    const start = p * PATCH_STRIDE;
    const end = start + PATCH_LENGTH - 1;
    const slice = channel512.slice(start, start + PATCH_LENGTH);
    const s = computeBasicStats(slice);
    if (s.std > maxStd) maxStd = s.std;
    const zMean = (s.mean - stats.mean) / (stats.std || 1);
    patches.push({
      index: p,
      start,
      end,
      mean: s.mean,
      std: s.std,
      min: s.min,
      max: s.max,
      zMean,
    });
  }
  return {
    contextLength: CONTEXT_LENGTH,
    patchLength: PATCH_LENGTH,
    patchStride: PATCH_STRIDE,
    numPatches: NUM_PATCHES,
    remainderSteps: REMAINDER_STEPS,
    maxPatchStd: maxStd || 1,
    patches,
  };
}

export function selectExogenousIndices(targetChannel, count = 1) {
  const k = Math.max(1, Math.min(NUM_CHANNELS - 1, Number(count) || 1));
  const out = [];
  for (let c = 0; c < NUM_CHANNELS && out.length < k; c++) {
    if (c !== targetChannel) out.push(c);
  }
  return out;
}

export function applyExogenousAblation(
  pastValues,
  exogenousIndices,
  channelStats,
  { mode = "flat", sigma = 3.5, windowSteps = 96 } = {},
) {
  const out = new Float32Array(pastValues);
  const start = Math.max(0, CONTEXT_LENGTH - Math.max(16, Math.min(CONTEXT_LENGTH, windowSteps)));
  for (const ch of exogenousIndices) {
    if (ch < 0 || ch >= NUM_CHANNELS) continue;
    const st = channelStats?.[ch] || { mean: 0, std: 1 };
    const amp = sigma * (st.std || 1);
    for (let t = 0; t < CONTEXT_LENGTH; t++) {
      const idx = t * NUM_CHANNELS + ch;
      if (mode === "flat") {
        out[idx] = st.mean;
      } else if (mode === "zero") {
        out[idx] = 0;
      } else if (mode === "corrupt") {
        if (t >= start) {
          const phase = ((t - start) / Math.max(1, CONTEXT_LENGTH - start)) * Math.PI;
          out[idx] = out[idx] + amp * (0.65 + 0.35 * Math.sin(phase * 3));
        }
      }
    }
  }
  return out;
}

export function measureAblationShift(baseByCh, ablatedByCh, exogenousIndices, targetChannel, channelStats) {
  const exogSet = new Set(exogenousIndices);
  const rows = [];
  let maxExogDelta = 0;
  let maxTargetOthersDelta = 0;
  let targetMaxDelta = 0;
  let targetMeanDelta = 0;
  let targetNormPct = 0;

  for (let c = 0; c < NUM_CHANNELS; c++) {
    const base = baseByCh[c];
    const pert = ablatedByCh[c];
    const std = channelStats?.[c]?.std || 1;
    let maxAbs = 0;
    let sumAbs = 0;
    let sqSum = 0;
    for (let h = 0; h < PREDICTION_LENGTH; h++) {
      const d = Math.abs(pert[h] - base[h]);
      if (d > maxAbs) maxAbs = d;
      sumAbs += d;
      sqSum += d * d;
    }
    const meanAbs = sumAbs / PREDICTION_LENGTH;
    const rmseDelta = Math.sqrt(sqSum / PREDICTION_LENGTH);
    const normPct = (maxAbs / std) * 100;
    const role = exogSet.has(c) ? "ablated" : (c === targetChannel ? "target" : "unperturbed");
    rows.push({
      channelIndex: c,
      role,
      maxAbs,
      meanAbs,
      rmseDelta,
      normPct,
    });
    if (role === "ablated") {
      if (maxAbs > maxExogDelta) maxExogDelta = maxAbs;
    } else {
      if (maxAbs > maxTargetOthersDelta) maxTargetOthersDelta = maxAbs;
      if (c === targetChannel) {
        targetMaxDelta = maxAbs;
        targetMeanDelta = meanAbs;
        targetNormPct = normPct;
      }
    }
  }

  return {
    rows,
    exogenousIndices: [...exogenousIndices],
    targetChannel,
    targetMaxDelta,
    targetMeanDelta,
    targetNormPct,
    maxExogDelta,
    maxTargetOthersDelta,
    isolationRatio: maxTargetOthersDelta > 1e-7 ? maxExogDelta / maxTargetOthersDelta : Infinity,
  };
}

// ── Practical: Residual Anomaly Alerting ─────────────────────────────────────

export function detectResidualAnomalies(actual, pred, baselineStd, { warnZ = 2.0, critZ = 3.0 } = {}) {
  const len = Math.min(actual?.length || 0, pred?.length || 0);
  const scale = Math.max(1e-6, baselineStd || 1);
  const anomalies = [];
  let warnCount = 0;
  let critCount = 0;
  let maxZ = 0;

  for (let i = 0; i < len; i++) {
    const a = actual[i];
    const p = pred[i];
    if (!Number.isFinite(a) || !Number.isFinite(p)) continue;
    const residual = a - p;
    const z = Math.abs(residual) / scale;
    if (z > maxZ) maxZ = z;
    if (z >= critZ) {
      critCount++;
      anomalies.push({ step: i + 1, actual: a, predicted: p, residual, z, severity: "critical" });
    } else if (z >= warnZ) {
      warnCount++;
      anomalies.push({ step: i + 1, actual: a, predicted: p, residual, z, severity: "warning" });
    }
  }

  anomalies.sort((a, b) => b.z - a.z);
  const tier = critCount > 0 ? "critical" : warnCount > 0 ? "warning" : "normal";
  return {
    tier,
    critCount,
    warnCount,
    totalCount: critCount + warnCount,
    maxZ,
    anomalies,
  };
}

// ── Wild: 5-Regime Multivariate Stress Suite ─────────────────────────────────

export const STRESS_REGIMES = Object.freeze([
  {
    id: "step-shock",
    label: "Step Shock",
    shortLabel: "Step Shock",
    summary: "+2.5σ sustained regime jump across the final 64 context steps.",
  },
  {
    id: "zero-dropout",
    label: "Missing-Value Zero-Dropouts",
    shortLabel: "Zero-Dropouts",
    summary: "25% intermittent sensor drop-to-zero gaps across the final 128 steps.",
  },
  {
    id: "gaussian-noise",
    label: "Gaussian Sensor Noise",
    shortLabel: "Gaussian Noise",
    summary: "0.85σ additive white Gaussian noise injected across all 512 context steps.",
  },
  {
    id: "phase-shift",
    label: "Phase Shift (+6h Lag)",
    shortLabel: "Phase Shift",
    summary: "6-step circular temporal shift misaligning diurnal phase at the forecast boundary.",
  },
  {
    id: "scale-spike",
    label: "Scale Spike (3.2× Gain)",
    shortLabel: "Scale Spike",
    summary: "3.2× transient sensor calibration gain spike over the final 48 steps.",
  },
]);

export function applyStressRegime(pastValues, channelStats, regimeId, { intensity = 1.0, seed = 202612 } = {}) {
  const out = new Float32Array(pastValues);
  const mult = Math.max(0.25, Math.min(2.5, Number(intensity) || 1.0));
  const rng = mulberry32(seed);

  if (regimeId === "step-shock") {
    const start = CONTEXT_LENGTH - 64;
    for (let t = start; t < CONTEXT_LENGTH; t++) {
      for (let c = 0; c < NUM_CHANNELS; c++) {
        const std = channelStats?.[c]?.std || 1;
        out[t * NUM_CHANNELS + c] += 2.5 * mult * std;
      }
    }
    return out;
  }

  if (regimeId === "zero-dropout") {
    const start = CONTEXT_LENGTH - 128;
    const dropProb = Math.min(0.65, 0.25 * mult);
    for (let t = start; t < CONTEXT_LENGTH; t++) {
      const drop = rng() < dropProb;
      if (!drop) continue;
      for (let c = 0; c < NUM_CHANNELS; c++) {
        out[t * NUM_CHANNELS + c] = 0;
      }
    }
    return out;
  }

  if (regimeId === "gaussian-noise") {
    for (let t = 0; t < CONTEXT_LENGTH; t++) {
      for (let c = 0; c < NUM_CHANNELS; c++) {
        const std = channelStats?.[c]?.std || 1;
        out[t * NUM_CHANNELS + c] += gaussian(rng) * 0.85 * mult * std;
      }
    }
    return out;
  }

  if (regimeId === "phase-shift") {
    const shift = Math.max(1, Math.min(24, Math.round(6 * mult)));
    const copy = new Float32Array(pastValues);
    for (let t = 0; t < CONTEXT_LENGTH; t++) {
      const srcT = (t - shift + CONTEXT_LENGTH) % CONTEXT_LENGTH;
      for (let c = 0; c < NUM_CHANNELS; c++) {
        out[t * NUM_CHANNELS + c] = copy[srcT * NUM_CHANNELS + c];
      }
    }
    return out;
  }

  if (regimeId === "scale-spike") {
    const start = CONTEXT_LENGTH - 48;
    const gain = 1 + 2.2 * mult; // 3.2x at intensity 1.0
    for (let t = start; t < CONTEXT_LENGTH; t++) {
      for (let c = 0; c < NUM_CHANNELS; c++) {
        const mean = channelStats?.[c]?.mean || 0;
        const idx = t * NUM_CHANNELS + c;
        out[idx] = mean + (out[idx] - mean) * gain;
      }
    }
    return out;
  }

  throw new Error(`Unknown stress regime: ${regimeId}`);
}

export function evaluateStressDelta(baseByCh, stressedByCh, holdoutByCh, channelIndex) {
  const baseM = evaluateChannelMetrics(holdoutByCh[channelIndex], baseByCh[channelIndex]);
  const stressM = evaluateChannelMetrics(holdoutByCh[channelIndex], stressedByCh[channelIndex]);
  const baseMv = evaluateMultivariateMetrics(holdoutByCh, baseByCh, null, NUM_CHANNELS);
  const stressMv = evaluateMultivariateMetrics(holdoutByCh, stressedByCh, null, NUM_CHANNELS);

  let maxShift = 0;
  let meanShift = 0;
  for (let h = 0; h < PREDICTION_LENGTH; h++) {
    const d = Math.abs(stressedByCh[channelIndex][h] - baseByCh[channelIndex][h]);
    if (d > maxShift) maxShift = d;
    meanShift += d;
  }
  meanShift /= PREDICTION_LENGTH;

  return {
    channelMae: stressM.mae,
    channelRmse: stressM.rmse,
    baseChannelMae: baseM.mae,
    baseChannelRmse: baseM.rmse,
    deltaMae: stressM.mae != null && baseM.mae != null ? stressM.mae - baseM.mae : null,
    deltaRmse: stressM.rmse != null && baseM.rmse != null ? stressM.rmse - baseM.rmse : null,
    all7Mae: stressMv.meanMae,
    all7Rmse: stressMv.meanRmse,
    deltaAll7Mae: stressMv.meanMae != null && baseMv.meanMae != null ? stressMv.meanMae - baseMv.meanMae : null,
    maxShift,
    meanShift,
  };
}

// ── Multi-Model: PatchTSMixer (Stage 1) vs PatchTST (Stage 2) + Ensemble ─────

export function computeModelComparison(tsmByCh, tstByCh, holdoutByCh, channelIndex, activeCount = NUM_CHANNELS) {
  const count = Math.min(activeCount, NUM_CHANNELS);
  const ensembleByCh = Array.from({ length: NUM_CHANNELS }, (_, c) => {
    const out = new Float32Array(PREDICTION_LENGTH);
    for (let h = 0; h < PREDICTION_LENGTH; h++) {
      out[h] = 0.5 * (tsmByCh[c][h] + tstByCh[c][h]);
    }
    return out;
  });

  const tsmMv = evaluateMultivariateMetrics(holdoutByCh, tsmByCh, null, count);
  const tstMv = evaluateMultivariateMetrics(holdoutByCh, tstByCh, null, count);
  const ensMv = evaluateMultivariateMetrics(holdoutByCh, ensembleByCh, null, count);

  const focusedTsm = tsmMv.perChannel[channelIndex];
  const focusedTst = tstMv.perChannel[channelIndex];
  const focusedEns = ensMv.perChannel[channelIndex];

  let divSum = 0;
  let maxDiv = 0;
  const steps = [];
  for (let h = 0; h < PREDICTION_LENGTH; h++) {
    const tsmVal = tsmByCh[channelIndex][h];
    const tstVal = tstByCh[channelIndex][h];
    const ensVal = ensembleByCh[channelIndex][h];
    const actualVal = holdoutByCh?.[channelIndex]?.[h] ?? null;
    const div = Math.abs(tsmVal - tstVal);
    divSum += div;
    if (div > maxDiv) maxDiv = div;
    steps.push({
      step: h + 1,
      actual: actualVal,
      patchtsmixer: tsmVal,
      patchtst: tstVal,
      ensemble: ensVal,
      divergence: tsmVal - tstVal,
    });
  }

  const perChannelWinners = [];
  let tsmWins = 0;
  let tstWins = 0;
  let ensWins = 0;
  for (let c = 0; c < count; c++) {
    const m1 = tsmMv.perChannel[c].mae;
    const m2 = tstMv.perChannel[c].mae;
    const mE = ensMv.perChannel[c].mae;
    let winner = "Tie";
    if (m1 != null && m2 != null && mE != null) {
      const best = Math.min(m1, m2, mE);
      if (best === mE && mE < Math.min(m1, m2)) {
        winner = "50/50 Ensemble";
        ensWins++;
      } else if (m1 <= m2) {
        winner = "PatchTSMixer";
        tsmWins++;
      } else {
        winner = "PatchTST";
        tstWins++;
      }
    }
    perChannelWinners.push({
      channelIndex: c,
      tsmMae: m1,
      tsmRmse: tsmMv.perChannel[c].rmse,
      tstMae: m2,
      tstRmse: tstMv.perChannel[c].rmse,
      ensMae: mE,
      ensRmse: ensMv.perChannel[c].rmse,
      winner,
    });
  }

  return {
    ensembleByCh,
    tsmMv,
    tstMv,
    ensMv,
    focusedTsm,
    focusedTst,
    focusedEns,
    meanAbsDivergence: divSum / PREDICTION_LENGTH,
    maxAbsDivergence: maxDiv,
    perChannelWinners,
    winCounts: { patchtsmixer: tsmWins, patchtst: tstWins, ensemble: ensWins },
    steps,
  };
}

// ── RFC 4180 CSV / TSV / JSON Parser with Binary & Corrupt File Rejection ────

function parseCsvRow(line, delimiter) {
  const cells = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"' && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        cur += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      cells.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  cells.push(cur.trim());
  return cells;
}

export function validateUploadFile({ name = "", size = 0, bytes = null } = {}) {
  const lower = String(name).toLowerCase();
  const badExt = /\.(exe|dll|bin|dmg|pkg|zip|tar|gz|png|jpe?g|webp|gif|pdf|mp3|wav|mp4|wasm|onnx)$/i;
  if (badExt.test(lower)) {
    throw new Error(`Unsupported binary/executable file “${name}”. Upload a .csv, .tsv, or .json time-series file.`);
  }
  if (size > MAX_UPLOAD_BYTES) {
    throw new Error(`File “${name}” exceeds the 2 MB browser upload limit.`);
  }
  if (bytes && bytes.length > 0) {
    // Reject PE/ELF/Mach-O headers or NUL bytes
    if (
      (bytes[0] === 0x4d && bytes[1] === 0x5a) || // MZ (.exe)
      (bytes[0] === 0x7f && bytes[1] === 0x45 && bytes[2] === 0x4c && bytes[3] === 0x46) // ELF
    ) {
      throw new Error(`Binary executable signature detected in “${name}”. Upload plain-text CSV, TSV, or JSON telemetry.`);
    }
    const sampleLen = Math.min(bytes.length, 4096);
    let controlCount = 0;
    for (let i = 0; i < sampleLen; i++) {
      const b = bytes[i];
      if (b === 0) {
        throw new Error(`Binary NUL byte detected in “${name}”. Upload plain-text CSV, TSV, or JSON telemetry.`);
      }
      if (b < 0x09 || (b > 0x0d && b < 0x20)) controlCount++;
    }
    if (controlCount / sampleLen > 0.05) {
      throw new Error(`Non-text control bytes detected in “${name}”. Upload valid CSV, TSV, or JSON telemetry.`);
    }
  }
}

export function parseMultivariateInput(text, { fallbackTitle = "Uploaded Telemetry" } = {}) {
  const raw = String(text ?? "").trim();
  if (!raw) throw new Error("Input file is empty.");
  if (raw.includes("\0")) throw new Error("Binary NUL bytes detected; expected plain-text CSV, TSV, or JSON.");

  if (raw.startsWith("{") || raw.startsWith("[")) {
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (err) {
      throw new Error(`Invalid JSON syntax: ${err.message}`);
    }
    let rows = null;
    if (Array.isArray(parsed)) {
      if (parsed.length && typeof parsed[0] === "number") {
        rows = parsed.map((v) => ({ value: v }));
      } else if (parsed.length && typeof parsed[0] === "object" && parsed[0] !== null) {
        rows = parsed;
      }
    } else if (parsed && typeof parsed === "object") {
      if (Array.isArray(parsed.channels)) {
        const chs = parsed.channels.slice(0, NUM_CHANNELS).map((c, idx) => ({
          name: String(c.name || `CH${idx + 1}`).slice(0, 14),
          label: String(c.label || c.name || `Channel ${idx + 1}`).slice(0, 32),
          unit: String(c.unit || ""),
          values: Float64Array.from(c.values || [], (v) => (v == null || v === "" ? Number.NaN : Number(v))),
        }));
        const rowCount = chs[0]?.values.length || 0;
        if (rowCount < 16) throw new Error("Need at least 16 rows of numeric telemetry.");
        return {
          title: String(parsed.title || fallbackTitle),
          rowCount,
          activeChannelCount: chs.length,
          droppedColumns: [],
          channels: chs,
        };
      }
      if (Array.isArray(parsed.rows)) rows = parsed.rows;
      else if (Array.isArray(parsed.data)) rows = parsed.data;
    }

    if (!rows || rows.length < 16) {
      throw new Error("JSON must contain an array of at least 16 numeric objects or a { channels: [...] } array.");
    }
    const keys = Object.keys(rows[0]);
    const numericKeys = keys.filter((k) => {
      let valid = 0;
      const sample = Math.min(rows.length, 30);
      for (let i = 0; i < sample; i++) {
        const v = rows[i]?.[k];
        if (typeof v === "number" && Number.isFinite(v)) valid++;
        else if (typeof v === "string" && v.trim() !== "" && Number.isFinite(Number(v))) valid++;
      }
      return valid >= Math.ceil(sample * 0.6);
    });
    if (!numericKeys.length) throw new Error("No numeric telemetry columns found in JSON payload.");
    const kept = numericKeys.slice(0, NUM_CHANNELS);
    const dropped = numericKeys.slice(NUM_CHANNELS);
    const channels = kept.map((k) => ({
      name: k.slice(0, 14),
      label: k.slice(0, 32),
      unit: "",
      values: Float64Array.from(rows, (r) => {
        const v = r?.[k];
        return v == null || v === "" ? Number.NaN : Number(v);
      }),
    }));
    return {
      title: fallbackTitle,
      rowCount: rows.length,
      activeChannelCount: channels.length,
      droppedColumns: dropped,
      channels,
    };
  }

  // CSV / TSV parsing
  const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (lines.length < 16) {
    throw new Error(`Need at least 16 telemetry rows (got ${lines.length}).`);
  }
  const delimiter = lines[0].includes("\t") ? "\t" : ",";
  const firstCells = parseCsvRow(lines[0], delimiter);
  const hasHeader = firstCells.some((cell) => cell !== "" && !Number.isFinite(Number(cell)));
  const header = hasHeader ? firstCells : firstCells.map((_, i) => `CH${i + 1}`);
  const dataLines = hasHeader ? lines.slice(1) : lines;
  if (dataLines.length < 16) {
    throw new Error(`Need at least 16 numeric data rows after the header (got ${dataLines.length}).`);
  }

  const parsedRows = dataLines.map((l) => parseCsvRow(l, delimiter));
  const numCols = header.length;
  const numericColIndices = [];
  const sampleN = Math.min(parsedRows.length, 32);
  for (let c = 0; c < numCols; c++) {
    let ok = 0;
    for (let r = 0; r < sampleN; r++) {
      const cell = parsedRows[r]?.[c];
      if (cell != null && cell !== "" && Number.isFinite(Number(cell))) ok++;
    }
    if (ok >= Math.ceil(sampleN * 0.6)) numericColIndices.push(c);
  }
  if (!numericColIndices.length) {
    throw new Error("No numeric columns detected in CSV/TSV file.");
  }

  const keptIdx = numericColIndices.slice(0, NUM_CHANNELS);
  const droppedColumns = numericColIndices.slice(NUM_CHANNELS).map((i) => header[i] || `CH${i + 1}`);
  const channels = keptIdx.map((colIdx, idx) => {
    const colName = (header[colIdx] || `CH${idx + 1}`).slice(0, 14);
    const vals = new Float64Array(parsedRows.length);
    for (let r = 0; r < parsedRows.length; r++) {
      const cell = parsedRows[r]?.[colIdx];
      vals[r] = cell == null || cell === "" ? Number.NaN : Number(cell);
    }
    return { name: colName, label: colName, unit: "", values: vals };
  });

  return {
    title: fallbackTitle,
    rowCount: parsedRows.length,
    activeChannelCount: channels.length,
    droppedColumns,
    channels,
  };
}

// ── OWASP Formula-Safe CSV Exporters ─────────────────────────────────────────

export function escapeCsvCell(value) {
  if (value == null) return "";
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "";
  let s = String(value);
  const isSignedNumber = /^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(s.trim());
  if (!isSignedNumber && /^[=+\-@\t\r]/.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replaceAll('"', '""')}"`;
  }
  return s;
}

export function formatOverviewForecastCsv({
  scenarioTitle,
  channelNames,
  predByChannel,
  actualByChannel = null,
  activeCount = NUM_CHANNELS,
  horizon = PREDICTION_LENGTH,
}) {
  const cols = ["scenario", "step"];
  for (let c = 0; c < activeCount; c++) {
    cols.push(`${channelNames[c]}_forecast`);
    if (actualByChannel?.[c]) cols.push(`${channelNames[c]}_actual`);
  }
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (let h = 0; h < horizon; h++) {
    const row = [scenarioTitle, h + 1];
    for (let c = 0; c < activeCount; c++) {
      row.push(Number(predByChannel[c][h].toFixed(4)));
      if (actualByChannel?.[c]) {
        const a = actualByChannel[c][h];
        row.push(Number.isFinite(a) ? Number(a.toFixed(4)) : "");
      }
    }
    lines.push(row.map(escapeCsvCell).join(","));
  }
  return lines.join("\n") + "\n";
}

export function formatBatchQueueCsv(items) {
  const header = [
    "asset_id",
    "asset_title",
    "asset_group",
    "status",
    "focus_channel",
    "infer_ms",
    "mae",
    "rmse",
    "smape_pct",
    "alert_tier",
    "critical_anomalies",
    "warning_anomalies",
    "max_z",
    "nan_count",
  ];
  const lines = [header.join(",")];
  for (const it of items) {
    lines.push(
      [
        it.id,
        it.title,
        it.assetGroup || "Uploaded",
        it.status,
        it.focusChannelName || "",
        it.inferMs ?? "",
        it.mae != null ? Number(it.mae.toFixed(4)) : "",
        it.rmse != null ? Number(it.rmse.toFixed(4)) : "",
        it.smape != null ? Number(it.smape.toFixed(2)) : "",
        it.anomaly?.tier || "",
        it.anomaly?.critCount ?? "",
        it.anomaly?.warnCount ?? "",
        it.anomaly?.maxZ != null ? Number(it.anomaly.maxZ.toFixed(2)) : "",
        it.nanCount ?? 0,
      ].map(escapeCsvCell).join(","),
    );
  }
  return lines.join("\n") + "\n";
}

export function formatStressAuditCsv(rows, { scenarioTitle, channelName, intensity }) {
  const header = [
    "scenario",
    "channel",
    "intensity",
    "regime_id",
    "regime_label",
    "infer_ms",
    "base_mae",
    "stressed_mae",
    "delta_mae",
    "base_rmse",
    "stressed_rmse",
    "delta_rmse",
    "max_forecast_shift",
    "nan_count",
  ];
  const lines = [header.join(",")];
  for (const r of rows) {
    lines.push(
      [
        scenarioTitle,
        channelName,
        intensity,
        r.id,
        r.label,
        r.inferMs,
        r.baseChannelMae != null ? Number(r.baseChannelMae.toFixed(4)) : "",
        r.channelMae != null ? Number(r.channelMae.toFixed(4)) : "",
        r.deltaMae != null ? Number(r.deltaMae.toFixed(4)) : "",
        r.baseChannelRmse != null ? Number(r.baseChannelRmse.toFixed(4)) : "",
        r.channelRmse != null ? Number(r.channelRmse.toFixed(4)) : "",
        r.deltaRmse != null ? Number(r.deltaRmse.toFixed(4)) : "",
        Number(r.maxShift.toFixed(4)),
        r.nanCount ?? 0,
      ].map(escapeCsvCell).join(","),
    );
  }
  return lines.join("\n") + "\n";
}

export function formatMultiModelCsv(comparison, { scenarioTitle, channelName }) {
  const header = [
    "scenario",
    "channel",
    "step",
    "actual",
    "patchtsmixer_int8",
    "patchtst_q8",
    "ensemble_50_50",
    "divergence_tsm_minus_tst",
  ];
  const lines = [header.join(",")];
  for (const s of comparison.steps) {
    lines.push(
      [
        scenarioTitle,
        channelName,
        s.step,
        s.actual != null ? Number(s.actual.toFixed(4)) : "",
        Number(s.patchtsmixer.toFixed(4)),
        Number(s.patchtst.toFixed(4)),
        Number(s.ensemble.toFixed(4)),
        Number(s.divergence.toFixed(4)),
      ].map(escapeCsvCell).join(","),
    );
  }
  return lines.join("\n") + "\n";
}
