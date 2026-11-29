// Unit, worker-lifecycle, MutationObserver pack-driver, WebMCP AbortController, and
// static/design-system contract tests for /showcases/instant-ml/
// (Instant ML Studio: IBM Granite PatchTST + Mistral Timestral-5M + NVIDIA Kumo Tabular Small).
// Browser-free, network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  alignedTimestralBands,
  applyQueryPatch,
  applyShockDeltas,
  buildPresetShockDeltas,
  buildTabularSpecFromRows,
  captureStudioSnapshot,
  computeForecastTelemetry,
  CONTEXT_LENGTH,
  deriveRiskQueryFromForecast,
  DISPLAY_HISTORY_STEPS,
  escapeCsvCell,
  extractTimestralBands,
  FORECAST_PACK_SIZE_MB,
  formatStudioForecastCsv,
  formatStudioReportJson,
  FULL_STUDIO_SIZE_MB,
  getOperationalDatasetById,
  isStudioIdle,
  KUMO_MODEL_ID,
  OPERATIONAL_DATASETS,
  packMultivariatePastValues,
  paintWhatIfShock,
  parseDelimitedRows,
  parseQueryInputValue,
  parseSpreadsheetDataset,
  PATCHTST_CHANNELS,
  PATCHTST_HORIZON,
  PATCHTST_MODEL_ID,
  resolvePipelineStatus,
  sanitizeFileToken,
  SHOCK_WINDOW_STEPS,
  STAGE_IDS,
  STUDIO_STAGES,
  TIMESTRAL_HORIZON,
  TIMESTRAL_MODEL_ID,
  TIMESTRAL_NQ,
  TIMESTRAL_Q_IDX,
  unpackPatchTSTPredictions,
  validateShockSigma,
} from "../showcases/instant-ml/instant-ml-core.mjs";
import { prepareKumoTensors } from "../models/kumo-tabular-classifier/kumo-core.mjs";

import {
  computeChartGeometry,
  driveLoaderElement,
  isDisposedError,
  projectPointerToChart,
  registerStudioWebMcpTools,
  STAGE_WORKER_URLS,
  StudioStageClient,
} from "../showcases/instant-ml/instant-ml.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg, transfer) {
      posted.push({ msg, transfer: transfer || [] });
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of [...(listeners.get(type) || [])]) fn(payload);
    },
  };
}

function createMockLoaderRoot(initialState, handlers = {}) {
  const observers = new Set();
  const clicks = [];
  const root = {
    dataset: { state: initialState },
    clicks,
    get observerCount() {
      return observers.size;
    },
    setState(next) {
      root.dataset.state = next;
      for (const cb of [...observers]) cb();
    },
    querySelector(sel) {
      const cur = root.dataset.state;
      const h = handlers[cur];
      if (!h) return null;
      const isPrimarySel = sel.includes(":not(.secondary)");
      if (isPrimarySel && h.primary) {
        return {
          click: () => {
            clicks.push(`${cur}:primary`);
            h.primary(root);
          },
        };
      }
      if (!isPrimarySel && (h.any || h.primary)) {
        const fn = h.any || h.primary;
        const kind = h.any ? "any" : "primary";
        return {
          click: () => {
            clicks.push(`${cur}:${kind}`);
            fn(root);
          },
        };
      }
      return null;
    },
  };

  class FakeObserver {
    constructor(cb) {
      this._cb = cb;
    }
    observe() {
      observers.add(this._cb);
    }
    disconnect() {
      observers.delete(this._cb);
    }
  }

  return { root, FakeObserver };
}

function parseWebpDimensions(buf) {
  assert.equal(buf.subarray(0, 4).toString("ascii"), "RIFF", "thumbnail must have RIFF header");
  assert.equal(buf.subarray(8, 12).toString("ascii"), "WEBP", "thumbnail must have WEBP signature");
  const chunk = buf.subarray(12, 16).toString("ascii");
  if (chunk === "VP8 ") {
    return {
      width: buf.readUInt16LE(26) & 0x3fff,
      height: buf.readUInt16LE(28) & 0x3fff,
    };
  }
  if (chunk === "VP8L") {
    const bits = buf.readUInt32LE(21);
    return {
      width: (bits & 0x3fff) + 1,
      height: ((bits >> 14) & 0x3fff) + 1,
    };
  }
  if (chunk === "VP8X") {
    return {
      width: (buf[24] | (buf[25] << 8) | (buf[26] << 16)) + 1,
      height: (buf[27] | (buf[28] << 8) | (buf[29] << 16)) + 1,
    };
  }
  throw new Error(`Unsupported WebP chunk type: ${chunk}`);
}

test("3 curated operational datasets & stage metadata match exact standalone cache contracts", () => {
  assert.equal(OPERATIONAL_DATASETS.length, 3);
  assert.equal(STUDIO_STAGES.length, 3);
  assert.equal(FORECAST_PACK_SIZE_MB, 22);
  assert.equal(FULL_STUDIO_SIZE_MB, 138);
  assert.equal(PATCHTST_MODEL_ID, "onnx-community/granite-timeseries-patchtst");
  assert.equal(TIMESTRAL_MODEL_ID, "onnx-community/Timestral-5M-ONNX");
  assert.equal(KUMO_MODEL_ID, "onnx-community/kumo-tabular-small-classifier-ONNX");

  for (const ds of OPERATIONAL_DATASETS) {
    assert.equal(ds.channels.length, PATCHTST_CHANNELS, `${ds.id} must have 7 telemetry channels`);
    for (const ch of ds.channels) {
      assert.equal(ch.values.length, CONTEXT_LENGTH, `${ds.id}.${ch.name} must have 512 steps`);
      assert.ok(ch.values.every((v) => Number.isFinite(v)), `${ds.id}.${ch.name} must be finite`);
    }
    assert.equal(ds.tabular.contextRows.length, 72);
    assert.equal(ds.tabular.yContextLabels.length, 72);
    assert.equal(ds.tabular.riskClasses.length, 3);
    assert.ok(ds.tabular.featureSchema.length >= 5);
    assert.equal(getOperationalDatasetById(ds.id).id, ds.id);
  }
  assert.equal(getOperationalDatasetById("unknown-id").id, OPERATIONAL_DATASETS[0].id);

  // All 3 reused standalone model workers exist on disk
  for (const sid of STAGE_IDS) {
    assert.ok(existsSync(STAGE_WORKER_URLS[sid]), `reused worker missing on disk for ${sid}`);
  }
});

test("ragged-safe CSV/TSV/JSON ingestion detects telemetry channels & categorical targets cleanly", () => {
  // Ragged CSV with BOM, quoted commas, escaped quotes, short row, and extra column row
  const raggedCsv = [
    '\uFEFFstep,temp,load,pressure,"risk,status"',
    '1,51.2,14.1,101.2,"Normal"',
    "2,53.4,15.3", // ragged short row
    '3,64.8,19.7,104.5,"Elevated",extra_cell', // ragged long row
    '4,78.1,24.6,109.2,"Outage ""High"""',
    '5,52.0,13.8,100.8,"Normal"',
    '6,79.4,25.1,110.0,"Outage ""High"""',
  ].join("\r\n");

  const rows = parseDelimitedRows(raggedCsv);
  assert.equal(rows.length, 7);
  assert.equal(rows[0][4], "risk,status");
  assert.equal(rows[4][4], 'Outage "High"');

  const parsed = parseSpreadsheetDataset(raggedCsv, { fileName: "substation_ragged.csv" });
  assert.equal(parsed.isUploaded, true);
  assert.equal(parsed.raggedRowCount, 2);
  assert.equal(parsed.channels.length, 3); // temp, load, pressure (step excluded as monotonic index!)
  assert.equal(parsed.tabular.available, true);
  assert.equal(parsed.tabular.targetCol, "risk,status");
  assert.ok(parsed.tabular.riskClasses.includes("Normal"));
  assert.ok(parsed.tabular.riskClasses.includes('Outage "High"'));

  // TSV pure-numeric series -> forecasts work, tabular honestly reports unavailable
  const pureNumericTsv = [
    "t\tsensor_a\tsensor_b",
    "1\t10.5\t20.1",
    "2\t11.2\t21.0",
    "3\t12.0\t22.3",
    "4\t13.4\t23.5",
    "5\t14.1\t24.9",
  ].join("\n");
  const tsvDs = parseSpreadsheetDataset(pureNumericTsv, { fileName: "sensors.tsv" });
  assert.equal(tsvDs.channels.length, 2);
  assert.equal(tsvDs.tabular.available, false);
  assert.match(tsvDs.tabular.unavailableReason, /No 2–10 class label column/i);

  // JSON array of objects
  const jsonText = JSON.stringify([
    { latency: 45, cpu: 30, tier: "Primary", status: "OK" },
    { latency: 52, cpu: 35, tier: "Primary", status: "OK" },
    { latency: 185, cpu: 88, tier: "Canary", status: "Alert" },
    { latency: 210, cpu: 92, tier: "Canary", status: "Alert" },
    { latency: 195, cpu: 89, tier: "Burst", status: "Alert" },
  ]);
  const jsonDs = parseSpreadsheetDataset(jsonText, { fileName: "fleet.json" });
  assert.equal(jsonDs.channels.length, 2);
  assert.equal(jsonDs.tabular.available, true);
  assert.equal(jsonDs.tabular.targetCol, "status");

  // Switching target column cleanly rebuilds tabular spec
  const switched = buildTabularSpecFromRows(jsonDs.rawRows, jsonDs.headers, jsonDs.colMeta, "tier");
  assert.equal(switched.available, true);
  assert.equal(switched.targetCol, "tier");

  assert.throws(() => parseSpreadsheetDataset(""), /empty/i);
  assert.throws(() => parseSpreadsheetDataset("a,b\n1,2"), /at least 4/i);
});

test("PatchTST packing, non-destructive What-If shocks, Timestral bands, and forecast-to-risk bridge", () => {
  const ds = OPERATIONAL_DATASETS[0];
  const base0 = ds.channels[0].values;
  const baseSnapshot = Float64Array.from(base0);

  // Paint shock near t=0 without mutating original base history
  const deltas = paintWhatIfShock(base0, null, CONTEXT_LENGTH - 5, base0[CONTEXT_LENGTH - 5] + 18, {
    radius: 2,
  });
  assert.deepEqual(
    [...base0],
    [...baseSnapshot],
    "paintWhatIfShock must never mutate base history",
  );
  assert.ok(deltas[CONTEXT_LENGTH - 5] > 17, "shock peak must match painted target delta");
  assert.equal(deltas[0], 0, "shock must stay strictly within recent shock window");

  const effective = applyShockDeltas(base0, deltas);
  assert.ok(effective[CONTEXT_LENGTH - 5] > base0[CONTEXT_LENGTH - 5] + 17);

  // Preset shock (+sigma)
  const presetDeltas = buildPresetShockDeltas(base0, { sigma: 2.2, width: 16 });
  assert.ok(presetDeltas[CONTEXT_LENGTH - 8] > 0);
  assert.equal(presetDeltas[0], 0);

  // Pack 2 short channels -> padded to 512 and mirrored across 7 slots
  const shortPacked = packMultivariatePastValues([
    { values: [10, 12, Number.NaN, 16, 18] },
    { values: [50, 52, 54, 56, 58] },
  ]);
  assert.equal(shortPacked.pastValues.length, CONTEXT_LENGTH * PATCHTST_CHANNELS);
  assert.deepEqual(shortPacked.dims, [1, 512, 7]);
  assert.equal(shortPacked.activeChannelCount, 2);
  assert.equal(shortPacked.imputedCount, 1);
  assert.equal(shortPacked.paddedSteps, CONTEXT_LENGTH - 5);
  assert.equal(shortPacked.paddedChannelIndices.length, 5);
  assert.ok(shortPacked.pastValues.every((v) => Number.isFinite(v)));

  // Unpack synthetic PatchTST [1, 96, 7]
  const flatPreds = new Float32Array(PATCHTST_HORIZON * PATCHTST_CHANNELS);
  for (let h = 0; h < PATCHTST_HORIZON; h++) {
    for (let c = 0; c < PATCHTST_CHANNELS; c++) {
      flatPreds[h * PATCHTST_CHANNELS + c] = 60 + c * 2 + h * 0.15;
    }
  }
  const unpacked = unpackPatchTSTPredictions(flatPreds);
  assert.equal(unpacked.nanCount, 0);
  assert.equal(unpacked.byChannel.length, 7);
  assert.equal(unpacked.byChannel[0].length, 96);
  assert.ok(Math.abs(unpacked.byChannel[0][95] - (60 + 95 * 0.15)) < 1e-3);

  // Extract Timestral 21-quantile bands
  const qFlat = new Float64Array(TIMESTRAL_HORIZON * TIMESTRAL_NQ);
  for (let h = 0; h < TIMESTRAL_HORIZON; h++) {
    for (let j = 0; j < TIMESTRAL_NQ; j++) {
      qFlat[h * TIMESTRAL_NQ + j] = 58 + h * 0.15 + (j - 10) * 0.5;
    }
  }
  const bands = extractTimestralBands(qFlat);
  assert.equal(bands.nanCount, 0);
  assert.equal(bands.horizon, 32);
  assert.ok(
    bands.p95[0] > bands.p75[0] && bands.p75[0] > bands.p50[0] && bands.p50[0] > bands.p05[0],
  );
  assert.ok(
    Math.abs(bands.meanSpread90 - (TIMESTRAL_Q_IDX.p95 - TIMESTRAL_Q_IDX.p05) * 0.5) < 1e-6,
  );

  // Telemetry & Forecast -> Risk Query Bridge
  const telem = computeForecastTelemetry({
    baseHistory512: base0,
    effectiveHistory512: effective,
    patchtstChannel: unpacked.byChannel[0],
    timestralBands: bands,
  });
  assert.ok(telem.maxShockAbs > 17);
  assert.ok(telem.patchtstPeak > 70);
  assert.ok(telem.agreementMae >= 0 && telem.agreementMae < 5);

  const bridged = deriveRiskQueryFromForecast(
    ds,
    ds.tabular.defaultQueryRow,
    unpacked.byChannel,
    bands,
    0,
  );
  assert.ok(bridged.updatedFields.includes("oil_temp_c"));
  assert.ok(bridged.queryRow.oil_temp_c >= 74);
});

test("resolvePipelineStatus never overwrites non-disposed warnings/errors with .status.ok and keeps Release calm", () => {
  // Stage 1 succeeds, Stage 2 errors -> MUST be warn (NEVER ok!)
  const partialErr = resolvePipelineStatus([
    { status: "ok", label: "PatchTST", ms: 14 },
    { status: "error", disposed: false, label: "Timestral-5M", message: "WASM OOM" },
  ]);
  assert.equal(partialErr.tone, "warn");
  assert.match(partialErr.text, /Timestral-5M: WASM OOM/);

  // All failed non-disposed -> err
  const allErr = resolvePipelineStatus([
    { status: "error", disposed: false, label: "Kumo Tabular", message: "bad tensor" },
  ]);
  assert.equal(allErr.tone, "err");

  // Intentional Release -> calm neutral tone "" (ZERO .status.err flash!)
  const released = resolvePipelineStatus([
    { status: "disposed", disposed: true, label: "Kumo Tabular", message: "released" },
  ]);
  assert.equal(released.tone, "");
  assert.match(released.text, /released from memory/i);

  // Clean success -> ok
  const ok = resolvePipelineStatus([
    { status: "ok", label: "PatchTST", ms: 12 },
    { status: "ok", label: "Timestral-5M", ms: 24 },
  ]);
  assert.equal(ok.tone, "ok");
  assert.match(ok.text, /0 NaNs/);
});

test("OWASP formula-safe CSV escaping & immutable snapshot JSON/CSV serialization", () => {
  assert.equal(escapeCsvCell("=SUM(A1:A9)"), "'=SUM(A1:A9)");
  assert.equal(escapeCsvCell("+CMD|' /C calc'!A0"), "'+CMD|' /C calc'!A0");
  assert.equal(escapeCsvCell("-cmd|x"), "'-cmd|x");
  assert.equal(escapeCsvCell('@HYPERLINK("http://x")'), '"\'@HYPERLINK(""http://x"")"');
  assert.equal(escapeCsvCell("  =1+1"), "'  =1+1");
  assert.equal(escapeCsvCell("\t=1+1"), "'\t=1+1");
  assert.equal(escapeCsvCell("-12.34"), "-12.34");
  assert.equal(escapeCsvCell(-42.5), "-42.5");
  assert.equal(escapeCsvCell('quoted, "cell"'), '"quoted, ""cell"""');

  const ds = OPERATIONAL_DATASETS[0];
  const ptByChannel = ds.channels.map(() => new Float32Array(PATCHTST_HORIZON).fill(62.5));
  const qFlat = new Float64Array(TIMESTRAL_HORIZON * TIMESTRAL_NQ).fill(61.0);
  const bands = extractTimestralBands(qFlat);
  const mutableQuery = { oil_temp_c: 68.5, cooling_mode: "=EVIL" };

  const snap = captureStudioSnapshot({
    dataset: { ...ds, title: "=GridFormula" },
    focusChannelIndex: 0,
    patchtstResult: { byChannel: ptByChannel },
    timestralResult: { bands },
    kumoResult: {
      classes: ds.tabular.riskClasses,
      contextCount: 72,
      predictions: [{
        predLabel: "Elevated",
        predIndex: 1,
        confidence: 0.84,
        margin: 0.68,
        entropy: 0.61,
        probs: [0.08, 0.84, 0.08],
      }],
    },
    locoRanking: [{
      column: "oil_temp_c",
      value: 68.5,
      tvDistance: 0.42,
      targetProbDrop: 0.38,
      flipped: true,
      ablatedLabel: "Normal",
    }],
    queryRow: mutableQuery,
    timingsMs: { patchtst: 14, timestral: 23, kumo: 145 },
    exportedAt: "2026-11-28T23:55:00.000Z",
  });

  // Mutate source arrays/objects AFTER snapshot capture to prove immutability
  ptByChannel[0][0] = 9999;
  mutableQuery.oil_temp_c = 9999;
  assert.equal(snap.patchtstByChannel[0][0], 62.5);
  assert.equal(snap.kumo.queryRow.oil_temp_c, 68.5);

  const csv = formatStudioForecastCsv(snap);
  assert.match(csv, /'=GridFormula/, "CSV must neutralize leading = in dataset title");
  assert.match(csv, /Elevated,0\.84/);
  const json = JSON.parse(formatStudioReportJson(snap));
  assert.equal(json.schema, "webai.instant-ml-studio.v1");
  assert.equal(json.models.length, 3);
  assert.equal(json.kumo.locoRanking[0].flipped, true);
});

test("StudioStageClient enforces FIFO serialization, coalesced load, retry teardown, and err.isDisposed suppression", async () => {
  const createdWorkers = [];
  const client = new StudioStageClient({
    stageId: "kumo",
    workerUrl: STAGE_WORKER_URLS.kumo,
    label: "Kumo Tabular",
    workerFactory: () => {
      const w = createFakeWorker();
      createdWorkers.push(w);
      return w;
    },
  });

  // Coalesced load() posts exactly one { type: "load" } and forwards loading progress only
  const progressEvents = [];
  const pLoad1 = client.load((p) => progressEvents.push(p));
  const pLoad2 = client.load();
  assert.equal(createdWorkers.length, 1);
  assert.equal(createdWorkers[0].posted.length, 1);
  assert.equal(createdWorkers[0].posted[0].msg.type, "load");

  createdWorkers[0].emit("message", {
    data: { type: "progress", p: { status: "progress", progress: 42 } },
  });
  assert.equal(progressEvents.length, 1);

  createdWorkers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await Promise.all([pLoad1, pLoad2]);
  assert.equal(client.ready, true);

  // Stray progress after ready must be ignored
  createdWorkers[0].emit("message", {
    data: { type: "progress", p: { status: "progress", progress: 99 } },
  });
  assert.equal(progressEvents.length, 1);

  // Strictly FIFO <= 1 in-flight queue
  const p1 = client.request((id) => ({ type: "classify", id, payload: { q: 1 } }));
  const p2 = client.request((id) => ({ type: "classify", id, payload: { q: 2 } }));
  assert.equal(
    createdWorkers[0].posted.length,
    2,
    "second request must stay queued until first settles",
  );
  const id1 = createdWorkers[0].posted[1].msg.id;
  createdWorkers[0].emit("message", { data: { type: "result", id: id1, val: "first" } });
  assert.equal((await p1).val, "first");
  assert.equal(
    createdWorkers[0].posted.length,
    3,
    "second request dequeues strictly after first completes",
  );
  const id2 = createdWorkers[0].posted[2].msg.id;

  // Dispose mid-flight rejects with err.isDisposed === true and terminates worker
  const seqBefore = client.disposeSeq;
  client.dispose("User released Kumo");
  assert.equal(client.disposeSeq, seqBefore + 1);
  assert.equal(createdWorkers[0].terminated, true);
  await assert.rejects(p2, (err) => isDisposedError(err) && err.isDisposed === true);

  // Stale message from old terminated worker is ignored
  createdWorkers[0].emit("message", { data: { type: "result", id: id2, val: "stale" } });
  assert.equal(client.ready, false);

  // Load-phase error tears down worker so subsequent Retry spawns a fresh worker
  const pFailLoad = client.load();
  assert.equal(createdWorkers.length, 2);
  createdWorkers[1].emit("message", { data: { type: "error", message: "network reset" } });
  await assert.rejects(pFailLoad, /network reset/);
  assert.equal(createdWorkers[1].terminated, true);

  const pRetryLoad = client.load();
  assert.equal(createdWorkers.length, 3);
  createdWorkers[2].emit("message", { data: { type: "ready", device: "wasm" } });
  await pRetryLoad;
  assert.equal(client.ready, true);
});

test("driveLoaderElement handles checking -> error -> Retry, check-timeout, partial, and mid-wait released cleanly", async () => {
  // 1. Already ready
  {
    const { root, FakeObserver } = createMockLoaderRoot("ready");
    assert.equal(await driveLoaderElement(root, { ObserverImpl: FakeObserver }), "ready");
    assert.equal(root.observerCount, 0);
  }

  // 2. download-required -> downloading -> ready
  {
    const { root, FakeObserver } = createMockLoaderRoot("download-required", {
      "download-required": {
        primary: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("ready"));
        },
      },
    });
    assert.equal(await driveLoaderElement(root, { ObserverImpl: FakeObserver }), "ready");
    assert.deepEqual(root.clicks, ["download-required:primary"]);
    assert.equal(root.observerCount, 0);
  }

  // 3. checking -> error -> single Retry -> ready
  {
    const { root, FakeObserver } = createMockLoaderRoot("checking", {
      error: {
        any: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("ready"));
        },
      },
    });
    const p = driveLoaderElement(root, { ObserverImpl: FakeObserver });
    root.setState("error");
    assert.equal(await p, "ready");
    assert.deepEqual(root.clicks, ["error:any"]);
    assert.equal(root.observerCount, 0);
  }

  // 4. checking -> error -> Retry -> error (bounded; never loops!)
  {
    const { root, FakeObserver } = createMockLoaderRoot("checking", {
      error: {
        any: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("error"));
        },
      },
    });
    const p = driveLoaderElement(root, { ObserverImpl: FakeObserver });
    root.setState("error");
    assert.equal(await p, "error");
    assert.equal(root.clicks.length, 1);
    assert.equal(root.observerCount, 0);
  }

  // 5. check-timeout -> primary Continue -> downloading -> ready
  {
    const { root, FakeObserver } = createMockLoaderRoot("check-timeout", {
      "check-timeout": {
        primary: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("ready"));
        },
      },
    });
    assert.equal(await driveLoaderElement(root, { ObserverImpl: FakeObserver }), "ready");
    assert.deepEqual(root.clicks, ["check-timeout:primary"]);
    assert.equal(root.observerCount, 0);
  }

  // 6. Mid-wait released during download settles cleanly (never hangs state.packing!)
  {
    const { root, FakeObserver } = createMockLoaderRoot("download-required", {
      "download-required": {
        primary: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("released"));
        },
      },
    });
    assert.equal(await driveLoaderElement(root, { ObserverImpl: FakeObserver }), "released");
    assert.equal(root.observerCount, 0);
  }
});

test("WebMCP registration wires AbortController signal and unregisters cleanly on cleanup/abort", async () => {
  const registered = [];
  const unregistered = [];
  const fakeNav = {
    modelContext: {
      registerTool(def, opts) {
        registered.push({ def, signal: opts?.signal });
      },
      unregisterTool(name) {
        unregistered.push(name);
      },
    },
  };

  const handle = registerStudioWebMcpTools(
    {
      getSnapshot: () => ({ schema: "webai.instant-ml-studio.v1" }),
      applyShockSigma: async (sigma) => ({ sigma }),
      classifyQueryPatch: async (patch) => ({ patch }),
    },
    { nav: fakeNav },
  );

  assert.equal(handle.registered.length, 3);
  assert.equal(registered.length, 3);
  assert.equal(registered[0].signal.aborted, false);
  assert.deepEqual(await registered[0].def.execute(), { schema: "webai.instant-ml-studio.v1" });
  assert.deepEqual(await registered[1].def.execute({ sigma: 2 }), { sigma: 2 });

  handle.cleanup();
  assert.equal(registered[0].signal.aborted, true);
  assert.deepEqual(unregistered, handle.registered);
});

test("chart geometry remains collision-free at 360px mobile and projects shock zone accurately", () => {
  const mobileGeom = computeChartGeometry(340, 260);
  assert.equal(mobileGeom.compact, true);
  assert.ok(mobileGeom.plotW > 200);
  assert.equal(mobileGeom.totalSteps, DISPLAY_HISTORY_STEPS + PATCHTST_HORIZON);

  const desktopGeom = computeChartGeometry(760, 320);
  assert.equal(desktopGeom.compact, false);

  // Mid-shock-zone point projects insideShockZone = true
  const shockMidX = desktopGeom.padLeft +
    ((desktopGeom.shockStartPlotIndex + Math.floor(SHOCK_WINDOW_STEPS / 2)) /
        (desktopGeom.totalSteps - 1)) * desktopGeom.plotW;
  const projShock = projectPointerToChart(shockMidX, desktopGeom.padTop + 40, desktopGeom, 40, 80);
  assert.equal(projShock.inShockZone, true);
  assert.equal(projShock.forecastStep, -1);

  // Forecast-side point projects insideShockZone = false and valid forecastStep >= 0
  const futureX = desktopGeom.padLeft +
    ((DISPLAY_HISTORY_STEPS + 10) / (desktopGeom.totalSteps - 1)) * desktopGeom.plotW;
  const projFuture = projectPointerToChart(futureX, desktopGeom.padTop + 80, desktopGeom, 40, 80);
  assert.equal(projFuture.inShockZone, false);
  assert.ok(projFuture.forecastStep >= 9 && projFuture.forecastStep <= 11);
});

test("showcases/instant-ml/ satisfies app-shell, studio-bar, zero hex, zero innerHTML, literal modelIds, exact data-lines, license disclosures, and 1080x720 WebP thumbnail", () => {
  const dir = join(ROOT, "showcases/instant-ml");
  const files = readdirSync(dir);
  assert.ok(
    !files.includes("worker.js"),
    "must reuse existing standalone workers rather than duplicating worker.js",
  );

  const html = readFileSync(join(dir, "index.html"), "utf8");
  const js = readFileSync(join(dir, "instant-ml.js"), "utf8");
  const core = readFileSync(join(dir, "instant-ml-core.mjs"), "utf8");

  // App-shell, studio-bar, initStudioBar, standalone popover & host-mode adaptation
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/instant-ml\/"/);
  assert.match(html, /<body class="app-shell">/);
  assert.match(html, /class="studio-bar" data-studio-bar/);
  assert.match(html, /href="#about-showcase"/);
  assert.match(html, /id="studio-app-popover"[^>]*popover="auto"/s);
  assert.match(html, /https:\/\/ml\.webai\.show/);
  assert.match(html, /data-studio-standalone-trigger/);
  assert.match(html, /data-studio-standalone-link/);
  assert.match(html, /initStudioBar\(\)/);
  assert.match(html, /id="about-showcase"/);
  assert.match(html, /class="skip-link/);
  assert.match(html, /min-block-size:\s*44px/);
  assert.match(html, /min-inline-size:\s*44px/);
  assert.match(html, /lib\/show-code\.js/);

  // Accessible full-hit-box file input (never hidden, never .sr-only) + :focus-within/:has focus ring
  assert.doesNotMatch(html, /type="file"[^>]*\bhidden\b/);
  assert.doesNotMatch(html, /type="file"[^>]*class="[^"]*sr-only/);
  assert.match(html, /:focus-within[\s\S]*:has\(input:focus-visible\)/);

  // Zero raw hex in HTML <style>, instant-ml.js, and instant-ml-core.mjs
  for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
    const css = m[1].replace(/\/\*[\s\S]*?\*\//g, "");
    assert.doesNotMatch(css, /#[0-9a-fA-F]{3,8}\b/, "index.html <style> must contain zero raw hex");
    assert.doesNotMatch(
      css,
      /var\(--(?:ok|err)\)/,
      "must use --good/--bad tokens, never --ok/--err",
    );
  }
  assert.doesNotMatch(js, /#[0-9a-fA-F]{3,8}\b/, "instant-ml.js must contain zero raw hex");
  assert.doesNotMatch(core, /#[0-9a-fA-F]{3,8}\b/, "instant-ml-core.mjs must contain zero raw hex");
  assert.doesNotMatch(js, /--(?:ok|err)\b/, "instant-ml.js must never reference --ok/--err tokens");

  // Zero .innerHTML assignments
  assert.doesNotMatch(html, /\.innerHTML\s*=/);
  assert.doesNotMatch(js, /\.innerHTML\s*=/);
  assert.doesNotMatch(core, /\.innerHTML\s*=/);
  assert.doesNotMatch(html, /999px/, "instant-ml must not use 999px pill radii");
  assert.doesNotMatch(html, /id="loadForecastPackBtn"[^>]*\bdisabled\b/);
  assert.doesNotMatch(html, /id="loadFullStudioBtn"[^>]*\bdisabled\b/);
  assert.doesNotMatch(html, /id="kumoClassifyBtn"[^>]*\bdisabled\b/);
  assert.doesNotMatch(html, /id="kumoLocoBtn"[^>]*\bdisabled\b/);
  assert.match(js, /triggerPrimaryAction/, "instant-ml.js must invoke triggerPrimaryAction()");
  assert.match(html, /id="kumoSampleTrays"/, "instant-ml must render live class sample trays");
  assert.match(html, /id="kumoGaugeTrack"/, "instant-ml must render real-time confidence gauge");
  assert.match(
    html,
    /id="exportClassifierBtn"/,
    "instant-ml must support exportable classifier state",
  );

  // Zero runtime version pins anywhere in showcase files
  assert.doesNotMatch(html, /@huggingface\/transformers@|onnxruntime-web@/);
  assert.doesNotMatch(js, /@huggingface\/transformers@|onnxruntime-web@/);
  assert.doesNotMatch(core, /@huggingface\/transformers@|onnxruntime-web@/);

  // Reused workers + literal modelIds + 1:1 standalone tuples + group: false on all 3 loaders
  assert.match(js, /\.\.\/\.\.\/models\/granite-timeseries-patchtst\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/timestral-5m\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/kumo-tabular-classifier\/worker\.js/);
  assert.match(js, /modelId:\s*"onnx-community\/granite-timeseries-patchtst"/);
  assert.match(js, /modelId:\s*"onnx-community\/Timestral-5M-ONNX"/);
  assert.match(js, /modelId:\s*"onnx-community\/kumo-tabular-small-classifier-ONNX"/);
  const nonLiteralModelIdRe =
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/;
  assert.doesNotMatch(
    js.replace(/\/\/.*$/gm, "").replace(/\/\*[\s\S]*?\*\//g, ""),
    nonLiteralModelIdRe,
  );
  assert.doesNotMatch(
    core.replace(/\/\/.*$/gm, "").replace(/\/\*[\s\S]*?\*\//g, ""),
    nonLiteralModelIdRe,
  );
  const groupFalseMatches = js.match(/group:\s*false/g) || [];
  assert.equal(groupFalseMatches.length, 3, "all 3 createModelLoader calls must set group: false");

  // Mandatory license disclosures in HTML
  assert.match(html, /Apache-2\.0/);
  assert.match(html, /Mistral Modified MIT/);
  assert.match(html, /\$20M\/month/);
  assert.match(html, /2026 - Mistral AI/);
  assert.match(html, /OpenMDW-1\.1/);

  // Verify exact Show the code data-lines boundaries on real exported declarations/braces
  const fileLineMap = {
    "./instant-ml-core.mjs": core.split("\n"),
    "./instant-ml.js": js.split("\n"),
  };
  const showCodeMatches = [
    ...html.matchAll(
      /<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/gs,
    ),
  ];
  assert.ok(
    showCodeMatches.length >= 4,
    "index.html must include >=4 Show the code disclosures with data-lines",
  );
  for (const [, src, startStr, endStr] of showCodeMatches) {
    const lines = fileLineMap[src];
    assert.ok(lines, `unexpected show-code data-src: ${src}`);
    const startIdx = Number(startStr) - 1;
    const endIdx = Number(endStr) - 1;
    assert.match(
      lines[startIdx],
      /^export (async )?(function|class) /,
      `${src}:${startStr} must start on exported function/class header`,
    );
    assert.equal(lines[endIdx].trim(), "}", `${src}:${endStr} must finish on closing brace`);
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches 3:2 contract
  const thumbPath = join(ROOT, "showcases/thumbs/instant-ml.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/instant-ml.webp must exist");
  const thumbBuf = readFileSync(thumbPath);
  const dims = parseWebpDimensions(thumbBuf);
  assert.equal(dims.width, 1080, `thumbnail width must be 1080px, got ${dims.width}`);
  assert.equal(dims.height, 720, `thumbnail height must be 720px, got ${dims.height}`);
  assert.ok(
    thumbBuf.byteLength > 8_000 && thumbBuf.byteLength < 350_000,
    `unexpected thumbnail size: ${thumbBuf.byteLength} bytes`,
  );
});

test("Timestral bands are channel-aligned: stale channel fans are never drawn, compared, or exported", () => {
  const qFlat = new Float64Array(TIMESTRAL_HORIZON * TIMESTRAL_NQ).fill(42);
  const bands = extractTimestralBands(qFlat);
  const result = { channelIndex: 2, bands };
  assert.equal(alignedTimestralBands(result, 2), bands);
  assert.equal(
    alignedTimestralBands(result, 0),
    null,
    "channel 2 bands must not render on channel 0",
  );
  assert.equal(alignedTimestralBands(null, 0), null);

  const ds = OPERATIONAL_DATASETS[0];
  const snapMis = captureStudioSnapshot({
    dataset: ds,
    focusChannelIndex: 0,
    timestralResult: result,
  });
  assert.equal(snapMis.timestralBands, null, "snapshot must drop misaligned Timestral bands");
  const snapOk = captureStudioSnapshot({
    dataset: ds,
    focusChannelIndex: 2,
    timestralResult: result,
  });
  assert.equal(snapOk.timestralBands.p50[0], 42);

  // Controller wiring: capture + verify channel before commit, clear on channel switch, gate switches
  const js = readFileSync(join(ROOT, "showcases/instant-ml/instant-ml.js"), "utf8");
  assert.match(js, /const capturedChannelIndex = state\.focusChannelIndex;/);
  assert.match(js, /capturedChannelIndex !== state\.focusChannelIndex/);
  assert.match(js, /channelIndex: capturedChannelIndex,/);
  assert.match(js, /function focusChannel\(i\) \{\s*if \(!isStudioIdle\(state\)/);
  assert.match(js, /function focusChannel[\s\S]{0,400}clearTimestralResult\(\);/);
  assert.doesNotMatch(
    js,
    /state\.timestralResult\?\.bands/,
    "all band reads must go through alignedTimestralBands",
  );
});

test("empty numeric query fields stay missing (never 0) and Kumo imputes them as context mean", () => {
  assert.equal(parseQueryInputValue(""), "");
  assert.equal(parseQueryInputValue("   "), "");
  assert.equal(parseQueryInputValue(null), "");
  assert.equal(parseQueryInputValue("abc"), "");
  assert.equal(parseQueryInputValue("0"), 0);
  assert.equal(parseQueryInputValue("-3.5"), -3.5);

  const tab = OPERATIONAL_DATASETS[0].tabular;
  const featureColumns = tab.featureSchema.map((f) => f.name);
  const columnTypes = Object.fromEntries(tab.featureSchema.map((f) => [f.name, f.type]));
  const run = (oil) =>
    prepareKumoTensors({
      contextRows: tab.contextRows,
      yContextLabels: tab.yContextLabels,
      queryRows: [{ ...tab.defaultQueryRow, oil_temp_c: oil }],
      featureColumns,
      columnTypes,
      classNames: tab.riskClasses,
    });
  const missing = run(parseQueryInputValue(""));
  const zero = run(0);
  const col = missing.keptColumns.indexOf("oil_temp_c");
  const qOff = missing.contextCount * missing.numFeatures + col;
  assert.equal(missing.x[qOff], 0, "missing value imputes to the standardized context mean (0.0)");
  assert.ok(
    zero.x[qOff] < -3.9,
    "a literal 0 °C would be a far out-of-distribution (sigma-clipped) value",
  );
});

test("query edits invalidate stale LOCO; WebMCP + controls are busy-gated with validated sigma", () => {
  const base = { oil_temp_c: 70.5, cooling_mode: "Natural" };
  const same = applyQueryPatch(base, { oil_temp_c: 70.5 });
  assert.equal(same.changed, false);
  const edited = applyQueryPatch(base, { oil_temp_c: 80, unknown_field: 1 });
  assert.equal(edited.changed, true);
  assert.equal(edited.queryRow.oil_temp_c, 80);
  assert.ok(!("unknown_field" in edited.queryRow), "unknown keys must be ignored");
  assert.equal(base.oil_temp_c, 70.5, "applyQueryPatch must not mutate its input");

  assert.equal(isStudioIdle({ busy: false, packing: false, isPaintingShock: false }), true);
  assert.equal(isStudioIdle({ busy: true, packing: false, isPaintingShock: false }), false);
  assert.equal(isStudioIdle({ busy: false, packing: true, isPaintingShock: false }), false);
  assert.equal(isStudioIdle({ busy: false, packing: false, isPaintingShock: true }), false);

  assert.deepEqual(validateShockSigma(2.2), { ok: true, sigma: 2.2 });
  assert.deepEqual(validateShockSigma(0), { ok: true, sigma: 0 });
  for (const bad of [Number.NaN, undefined, null, "", "x", 4.5, -9, Infinity]) {
    assert.equal(validateShockSigma(bad).ok, false, `sigma ${String(bad)} must be rejected`);
  }
  assert.equal(sanitizeFileToken("°C/../evil name"), "c-evil-name");
  assert.equal(sanitizeFileToken("///"), "data");

  const js = readFileSync(join(ROOT, "showcases/instant-ml/instant-ml.js"), "utf8");
  // LOCO invalidation on every query mutation path
  assert.match(js, /function onQueryFieldEdited[\s\S]{0,400}state\.locoRanking = null;/);
  assert.match(js, /kumoResetQueryBtn\.addEventListener[\s\S]{0,400}state\.locoRanking = null;/);
  assert.match(js, /classifyQueryPatch: async[\s\S]{0,500}state\.locoRanking = null;/);
  // Busy gating of WebMCP + query form + target select + pack buttons
  assert.match(
    js,
    /classifyQueryPatch: async \(patch\) => \{\s*if \(!isStudioIdle\(state\)\) return \{ busy: true \};/,
  );
  assert.match(
    js,
    /async function applyShockSigma\(rawSigma\) \{\s*if \(!isStudioIdle\(state\)\) return \{ busy: true \};\s*const checked = validateShockSigma\(rawSigma\);/,
  );
  assert.match(
    js,
    /execute: async \(\{ sigma \} = \{\}\) => api\.applyShockSigma\(sigma\)/,
    "WebMCP must not coerce sigma with Number()",
  );
  assert.match(js, /kumoTargetSelect\.disabled = busyOrPack;/);
  assert.match(js, /inp\.readOnly = busyOrPack;/);
  assert.match(js, /sel\.disabled = busyOrPack;/);
  assert.match(js, /loadForecastPackBtn\.disabled = busyOrPack \|\|/);
  assert.match(js, /loadFullStudioBtn\.disabled = busyOrPack \|\|/);
  assert.doesNotMatch(js, /Number\(inp\.value\)/, "numeric inputs must use parseQueryInputValue");
  // Ingestion holds busy across async parse; selectDataset resets timings/NaNs + cancels timers
  assert.match(
    js,
    /async function ingestUploadedFile[\s\S]{0,600}state\.busy = true;[\s\S]{0,600}finally \{\s*state\.busy = false;/,
  );
  assert.match(js, /function selectDataset\([^)]*\) \{\s*cancelPendingTimers\(\);/);
  assert.match(
    js,
    /state\.timingsMs = \{ patchtst: null, timestral: null, kumo: null, loco: null \};/,
  );
  assert.match(js, /state\.nanCounts = \{ patchtst: 0, timestral: 0, kumo: 0 \};/);
  // Shock painting cancels timers, freezes Y-domain, defers spark redraw; sanitized filenames; teardown
  assert.match(
    js,
    /cancelPendingTimers\(\);\s*state\.dragDomain = \{ yMin, yMax \};\s*state\.isPaintingShock = true;/,
  );
  assert.match(js, /frozenDomain: state\.isPaintingShock \? state\.dragDomain : null/);
  assert.match(js, /sanitizeFileToken\(snap\.focusChannelName\)/);
  assert.match(
    js,
    /function teardown\(\) \{\s*cancelPendingTimers\(\);[\s\S]{0,250}darkMq\?\.removeEventListener/,
  );
  assert.match(js, /cleanup: teardown,/);
  const html = readFileSync(join(ROOT, "showcases/instant-ml/index.html"), "utf8");
  assert.match(html, /\.file-btn input\[type="file"\]:disabled \{\s*cursor: not-allowed;/);
});
