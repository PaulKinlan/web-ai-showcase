// Unit, temperature-calibration, prompt-framing, sibling-comparison, album-triage,
// perturbation-delta, cam-guard, wireImageInput, worker-lifecycle, and static-invariant tests for
// models/clip-vit-large-patch14/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  aggregateAlbumTriage,
  ALBUM_TAXONOMY_CATEGORIES,
  analyzeZeroShotResult,
  applyPromptTemplate,
  ARCHITECTURE,
  buildPairwiseCosineMatrix,
  COMBINED_MULTI_Q8_SIZE_MB,
  comparePromptTemplateRuns,
  compareSiblingModels,
  computeBoundedDimensions,
  computeEntropyMetrics,
  computeTemperatureLadder,
  CONTEXT_LENGTH,
  cosineSimilarity,
  countNonFiniteValues,
  DEVICE,
  DOMAIN_LABEL_PRESETS,
  DTYPE,
  DTYPE_OPTIONS,
  escapeCsvCell,
  evaluatePerturbationDelta,
  FINE_DETAIL_CHALLENGES,
  fitLogitScale,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  FP16_BYTES,
  FP16_SIZE_MB,
  FP32_BYTES,
  FP32_SIZE_MB,
  getDtypeOption,
  getPromptTemplate,
  IMAGE_PROCESSOR,
  INPUT_SIZE,
  l2Norm,
  LICENSE_NAME,
  LOGIT_SCALE_INIT,
  LOGIT_SCALE_TRAINED,
  ONNX_REPO,
  parseCandidateLabels,
  PATCH_GRID_SIDE,
  PATCH_SIZE,
  PATCH_TOKEN_COUNT,
  PRESET_IMAGES,
  PROJECTION_DIM,
  PROMPT_TEMPLATES,
  Q4_BYTES,
  Q4_SIZE_MB,
  Q4F16_BYTES,
  Q4F16_SIZE_MB,
  Q8_BYTES,
  Q8_SIZE_MB,
  SIBLING_BASE_DIM,
  SIBLING_BASE_ONNX_REPO,
  SIBLING_BASE_PATCH_SIZE,
  SIBLING_BASE_PATCH_TOKENS,
  SIBLING_BASE_Q8_BYTES,
  SIBLING_BASE_Q8_SIZE_MB,
  SLUG,
  softmax,
  softmaxFromCosines,
  TASK,
  UPSTREAM_MODEL,
  validateImageDimensions,
  VISION_HEADS,
  VISION_HIDDEN,
  VISION_LAYERS,
  VISION_PARAMS_M,
} from "../models/clip-vit-large-patch14/clip-large-core.mjs";
import {
  ClipBaseStageClient,
  ClipLargeEngine,
  createCamGuard,
  wireImageInput,
} from "../models/clip-vit-large-patch14/clip-large.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/clip-vit-large-patch14");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

test("metadata constants, HF blob sizes, and verbatim image-provenance/ledger.json presets", () => {
  assert.equal(SLUG, "clip-vit-large-patch14");
  assert.equal(UPSTREAM_MODEL, "openai/clip-vit-large-patch14");
  assert.equal(ONNX_REPO, "Xenova/clip-vit-large-patch14");
  assert.equal(SIBLING_BASE_ONNX_REPO, "Xenova/clip-vit-base-patch16");
  assert.equal(TASK, "zero-shot-image-classification");
  assert.equal(ARCHITECTURE, "CLIPModel");
  assert.equal(IMAGE_PROCESSOR, "CLIPFeatureExtractor");
  assert.equal(LICENSE_NAME, "MIT");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(INPUT_SIZE, 224);
  assert.equal(PATCH_SIZE, 14);
  assert.equal(PATCH_GRID_SIDE, 16);
  assert.equal(PATCH_TOKEN_COUNT, 256);
  assert.equal(PROJECTION_DIM, 768);
  assert.equal(CONTEXT_LENGTH, 77);
  assert.equal(VISION_PARAMS_M, 304);
  assert.equal(VISION_LAYERS, 24);
  assert.equal(VISION_HIDDEN, 1024);
  assert.equal(VISION_HEADS, 16);
  assert.equal(LOGIT_SCALE_INIT, 2.6592);
  assert.equal(LOGIT_SCALE_TRAINED, 100.0);

  assert.equal(Q8_BYTES, 432090204);
  assert.equal(Q8_SIZE_MB, 432.09);
  assert.equal(Q4_BYTES, 400743308);
  assert.equal(Q4_SIZE_MB, 400.74);
  assert.equal(Q4F16_BYTES, 297843652);
  assert.equal(Q4F16_SIZE_MB, 297.84);
  assert.equal(FP16_BYTES, 856617110);
  assert.equal(FP16_SIZE_MB, 856.62);
  assert.equal(FP32_BYTES, 1711460353);
  assert.equal(FP32_SIZE_MB, 1711.46);

  assert.equal(SIBLING_BASE_PATCH_SIZE, 16);
  assert.equal(SIBLING_BASE_PATCH_TOKENS, 196);
  assert.equal(SIBLING_BASE_DIM, 512);
  assert.equal(SIBLING_BASE_Q8_BYTES, 152040303);
  assert.equal(SIBLING_BASE_Q8_SIZE_MB, 152.04);
  assert.equal(COMBINED_MULTI_Q8_SIZE_MB, 584.13);

  assert.equal(DTYPE_OPTIONS.length, 3);
  assert.equal(getDtypeOption("q4").sizeMB, 400.74);
  assert.equal(getDtypeOption("unknown").id, "q8");

  assert.ok(PROMPT_TEMPLATES.length >= 5);
  assert.ok(DOMAIN_LABEL_PRESETS.length >= 4);
  assert.ok(ALBUM_TAXONOMY_CATEGORIES.length >= 7);
  assert.ok(FINE_DETAIL_CHALLENGES.length >= 4);

  const ledger = JSON.parse(
    fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"),
  );
  const ledgerByPath = new Map();
  for (const entry of ledger.entries) {
    for (const p of entry.paths) ledgerByPath.set(p, entry);
  }
  const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, "media/manifest.json"), "utf8"));
  const manifestById = new Map(manifest.assets.map((a) => [a.id, a]));

  assert.equal(PRESET_IMAGES.length, 12);
  for (const p of PRESET_IMAGES) {
    assert.match(p.repoPath, /^media\/assets\/[a-z0-9-]+\.jpg$/);
    assert.equal(fs.existsSync(path.join(ROOT, p.repoPath)), true, `Missing asset ${p.repoPath}`);
    const m = manifestById.get(p.id);
    assert.ok(m, `Preset ${p.id} must exist in media/manifest.json`);
    const le = ledgerByPath.get(p.repoPath);
    assert.ok(le, `Preset ${p.repoPath} must exist in image-provenance/ledger.json`);
    assert.equal(le.depictsPeople, false, `Preset ${p.id} must be zero-person`);
    assert.equal(p.width, m.width);
    assert.equal(p.height, m.height);
    assert.equal(p.creator, le.provenance.creator);
    assert.equal(p.license, le.provenance.license);
  }
});

test("temperature ladder, pairwise 768-d cosine matrix, prompt framing, and sibling comparison", () => {
  assert.deepEqual(parseCandidateLabels("dog, cat\nDOG, , pizza"), ["dog", "cat", "pizza"]);
  assert.equal(applyPromptTemplate("dog", "a macro photograph of {}"), "a macro photograph of dog");
  assert.equal(applyPromptTemplate("dog", "{}"), "dog");
  assert.equal(getPromptTemplate("raw").template, "{}");

  const probs = softmax([21.5, 18.2, 14.0]);
  assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1) < 1e-9);
  assert.ok(probs[0] > 0.96);

  const t1 = softmaxFromCosines([0.28, 0.22, 0.16], 1.0);
  const t100 = softmaxFromCosines([0.28, 0.22, 0.16], 100.0);
  assert.ok(t1[0] < 0.4 && t100[0] > 0.99);

  assert.equal(l2Norm([3, 4]), 5);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-9);
  assert.equal(Number.isNaN(cosineSimilarity([1, Number.NaN], [1, 0])), true);
  assert.equal(countNonFiniteValues([1, Number.NaN, Infinity, 2]), 2);

  const pw = buildPairwiseCosineMatrix([[1, 0], [0, 1]], ["dog", "pizza"]);
  assert.deepEqual(pw.labels, ["dog", "pizza"]);
  assert.equal(pw.matrix[0][0], 1);
  assert.equal(pw.matrix[0][1], 0);

  const fit = fitLogitScale([0.2, 0.3], [15, 25]);
  assert.ok(fit && Math.abs(fit.scale - 100) < 1e-6);

  const ent = computeEntropyMetrics([0.5, 0.5]);
  assert.ok(Math.abs(ent.entropyBits - 1) < 1e-9);

  const res = analyzeZeroShotResult({
    labels: ["dog", "cat", "pizza"],
    logits: [25.0, 20.0, 15.0],
    cosines: [0.25, 0.2, 0.15],
    ms: 420,
    imageEmbedDim: 768,
  });
  assert.equal(res.nanCount, 0);
  assert.equal(res.imageEmbedDim, 768);
  assert.equal(res.ranked[0].label, "dog");

  const ladder = computeTemperatureLadder(res.items, 100.0);
  assert.equal(ladder.length, 3);
  assert.ok(ladder[2].top1Score > ladder[1].top1Score);
  assert.ok(ladder[1].top1Score > ladder[0].top1Score);
  assert.ok(ladder[2].entropyBits < ladder[0].entropyBits);

  const baseRes = analyzeZeroShotResult({
    labels: ["dog", "cat", "pizza"],
    logits: [22.0, 20.5, 16.0],
    cosines: [0.22, 0.205, 0.16],
    ms: 140,
    imageEmbedDim: 512,
  });
  const cmp = compareSiblingModels(res, baseRes);
  assert.equal(cmp.agrees, true);
  assert.ok(cmp.marginDelta > 0.15);
  assert.ok(cmp.cosineDelta > 0.02);
  assert.equal(cmp.speedRatio, 3);

  const runs = comparePromptTemplateRuns([
    { ...res, templateId: "photo", template: "a photo of {}" },
    { ...baseRes, templateId: "raw", template: "{}" },
  ]);
  assert.equal(runs.consensusLabel, "dog");
  assert.equal(runs.agreementRate, 1);

  const pert = evaluatePerturbationDelta(
    res.ranked,
    analyzeZeroShotResult({ labels: ["dog", "iPod"], logits: [17, 23] }).ranked,
  );
  assert.equal(pert.top1Flipped, true);
  assert.equal(pert.perturbedTop1, "iPod");

  const triage = aggregateAlbumTriage([
    { status: "done", result: res },
    { status: "done", result: baseRes },
    { status: "queued", result: null },
  ], 0.85);
  assert.equal(triage.totalItems, 3);
  assert.equal(triage.taggedCount, 2);
  assert.equal(triage.lowMarginCount, 1);
  assert.equal(triage.meanLatencyMs, 280);
});

test("0x0 guard, alpha white-flatten, OWASP formula-safe CSV, Markdown, and MIT JSON export", () => {
  assert.equal(validateImageDimensions(0, 0).ok, false);
  assert.equal(validateImageDimensions(224, 224).ok, true);
  assert.deepEqual(computeBoundedDimensions(1600, 800, 640), {
    width: 640,
    height: 320,
    scale: 0.4,
  });

  const rgb = flattenRgbaToWhiteRgb(new Uint8ClampedArray([0, 0, 0, 0, 200, 100, 50, 255]), 2, 1);
  assert.deepEqual(Array.from(rgb), [255, 255, 255, 200, 100, 50]);

  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell(" +cmd"), "' +cmd");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");

  const emptyCsv = formatExportCsv([], ["photo", "category"]);
  assert.equal(emptyCsv, "photo,category\r\n");

  const md = formatExportMarkdown([
    {
      photo: "Sneaker",
      category: "footwear",
      confidence: 0.96,
      margin: 0.9,
      runnerUp: "boot",
      ms: 410,
    },
  ], { taxonomy: ["footwear", "boot"] });
  assert.match(md, /openai\/clip-vit-large-patch14/);
  assert.match(md, /\| Sneaker \| footwear \| 96\.0% \| 90\.0% \| boot \| 410 ms \|/);

  const json = JSON.parse(formatExportJson({ ms: 410 }));
  assert.equal(json.slug, SLUG);
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, "MIT");
  assert.equal(json.projectionDim, 768);
  assert.equal(json.patchSize, 14);
});

test("wireImageInput calls drop preventDefault without stopPropagation and guards paste", () => {
  const inputListeners = new Map();
  const dropListeners = new Map();
  const winListeners = new Map();
  let locked = false;
  const fakeInput = {
    disabled: false,
    files: [],
    value: "",
    addEventListener: (t, fn) => inputListeners.set(t, fn),
    removeEventListener: (t) => inputListeners.delete(t),
  };
  let dragClassRemoved = false;
  const fakeDrop = {
    classList: {
      add() {},
      remove(cls) {
        if (cls === "is-drag") dragClassRemoved = true;
      },
    },
    addEventListener: (t, fn) => dropListeners.set(t, fn),
    removeEventListener: (t) => dropListeners.delete(t),
  };
  const fakeDoc = { activeElement: { tagName: "BODY" } };
  const fakeWin = {
    addEventListener: (t, fn, cap) => winListeners.set(`${t}:${Boolean(cap)}`, fn),
    removeEventListener: (t, fn, cap) => {
      const k = `${t}:${Boolean(cap)}`;
      if (winListeners.get(k) === fn) winListeners.delete(k);
    },
  };

  const received = [];
  const rejected = [];
  const detach = wireImageInput({
    input: fakeInput,
    dropZone: fakeDrop,
    doc: fakeDoc,
    win: fakeWin,
    isLocked: () => locked,
    onFiles: (files, src) => received.push({ count: files.length, src }),
    onReject: (msg) => rejected.push(msg),
  });

  let prevented = false;
  let stopped = false;
  dropListeners.get("drop")({
    preventDefault: () => {
      prevented = true;
    },
    stopPropagation: () => {
      stopped = true;
    },
    dataTransfer: { files: [{ name: "a.jpg", type: "image/jpeg" }] },
  });
  assert.equal(prevented, true);
  assert.equal(stopped, false);
  assert.deepEqual(received[0], { count: 1, src: "drop" });

  winListeners.get("paste:false")({
    defaultPrevented: true,
    target: { tagName: "BODY" },
    clipboardData: {
      items: [{
        kind: "file",
        type: "image/png",
        getAsFile: () => ({ name: "p.png", type: "image/png" }),
      }],
    },
    preventDefault() {},
  });
  assert.equal(received.length, 1);

  fakeDoc.activeElement = { tagName: "TEXTAREA" };
  winListeners.get("paste:false")({
    defaultPrevented: false,
    target: { tagName: "BODY" },
    clipboardData: {
      items: [{
        kind: "file",
        type: "image/png",
        getAsFile: () => ({ name: "p.png", type: "image/png" }),
      }],
    },
    preventDefault() {},
  });
  assert.equal(received.length, 1);
  fakeDoc.activeElement = { tagName: "BODY" };

  locked = true;
  dropListeners.get("drop")({
    preventDefault() {},
    dataTransfer: { files: [{ name: "notes.txt", type: "text/plain" }] },
  });
  assert.equal(rejected.length, 0);
  locked = false;

  dropListeners.get("drop")({
    preventDefault() {},
    dataTransfer: { files: [{ name: "notes.txt", type: "text/plain" }] },
  });
  assert.equal(rejected.length, 1);

  dragClassRemoved = false;
  winListeners.get("drop:true")({});
  assert.equal(dragClassRemoved, true);

  detach();
  assert.equal(winListeners.size, 0);
});

test("createCamGuard aborts stale getUserMedia, catches play() error, and stops tracks on pagehide", async () => {
  const listeners = new Map();
  const fakeWin = {
    addEventListener(type, fn) {
      listeners.set(type, fn);
    },
    removeEventListener(type) {
      listeners.delete(type);
    },
    fire(type) {
      listeners.get(type)?.();
    },
  };
  let resolveFirst;
  let seq = 0;
  const stopped = [];
  const makeStream = (id) => {
    let off = false;
    return {
      getTracks: () => [{
        stop() {
          if (!off) {
            off = true;
            stopped.push(id);
          }
        },
      }],
    };
  };
  const guard = createCamGuard({
    win: fakeWin,
    getUserMedia: () => {
      const id = `cam-${++seq}`;
      if (seq === 1) {
        return new Promise((r) => {
          resolveFirst = () => r(makeStream(id));
        });
      }
      return Promise.resolve(makeStream(id));
    },
  });
  const video = { srcObject: null, pause() {}, async play() {} };
  const p1 = guard.start(video);
  guard.stop();
  resolveFirst();
  assert.equal((await p1).aborted, true);
  assert.deepEqual(stopped, ["cam-1"]);

  assert.equal((await guard.start(video)).aborted, false);
  fakeWin.fire("pagehide");
  assert.equal(guard.isActive, false);
  assert.deepEqual(stopped, ["cam-1", "cam-2"]);

  const badVideo = {
    srcObject: null,
    pause() {},
    async play() {
      throw new Error("NotAllowedError");
    },
  };
  await assert.rejects(guard.start(badVideo), /NotAllowedError/);
  assert.equal(stopped.length, 3);
  guard.destroy();
});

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
      posted.push({ msg, transfer });
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of listeners.get(type) || []) fn(payload);
    },
  };
}

test("ClipLargeEngine and ClipBaseStageClient enforce FIFO, buffer cloning, coalesced load, and err.isDisposed", async () => {
  const spawned = [];
  const engine = new ClipLargeEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = engine.load(null, { dtype: "q8" });
  const l2 = engine.load(null, { dtype: "q8" });
  assert.equal(spawned.length, 1);
  spawned[0].emit("message", { data: { type: "error", id: null, message: "503" } });
  await assert.rejects(l1, /503/);
  await assert.rejects(l2, /503/);
  assert.equal(spawned[0].terminated, true);

  const retry = engine.load(null, { dtype: "q8" });
  const loadId = spawned[1].posted[0].msg.loadId;
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 432.09, loadId },
  });
  assert.equal((await retry).sizeMB, 432.09);

  const callerRgb = new Uint8ClampedArray([1, 2, 3, 4, 5, 6]);
  const c1 = engine.classify({ rgb: callerRgb, width: 2, height: 1, labels: ["dog", "cat"] });
  const c2 = engine.classify({ rgb: callerRgb, width: 2, height: 1, labels: ["dog", "cat"] });
  const sent = spawned[1].posted.filter((x) => x.msg.type === "classify");
  assert.equal(sent.length, 1);
  assert.notEqual(sent[0].msg.rgb.buffer, callerRgb.buffer);

  spawned[1].emit("message", {
    data: {
      type: "result",
      id: sent[0].msg.id,
      labels: ["dog", "cat"],
      prompts: ["a photo of dog", "a photo of cat"],
      logits: [24.0, 18.0],
      scores: [0.99, 0.01],
      cosines: [0.24, 0.18],
      imageEmbedDim: 768,
      nanCount: 0,
      ms: 410,
    },
  });
  const res1 = await c1;
  assert.equal(res1.ranked[0].label, "dog");
  assert.equal(res1.imageEmbedDim, 768);

  engine.dispose("Manual release");
  await assert.rejects(c2, (err) => err?.isDisposed === true && /Manual release/.test(err.message));
  assert.equal(spawned[1].terminated, true);

  const sibSpawned = [];
  const sibClient = new ClipBaseStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      sibSpawned.push(w);
      return w;
    },
  });
  const sl = sibClient.load();
  sibSpawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal((await sl).sizeMB, 152.04);

  const s1 = sibClient.classify({
    imageUrl: "data:image/jpeg;base64,AA==",
    labels: ["dog", "cat"],
  });
  const s2 = sibClient.classify({
    imageUrl: "data:image/jpeg;base64,AA==",
    labels: ["dog", "cat"],
  });
  assert.equal(sibSpawned[0].posted.filter((x) => x.msg.type === "run").length, 1);
  sibSpawned[0].emit("message", {
    data: {
      type: "result",
      id: sibSpawned[0].posted[1].msg.id,
      labels: ["dog", "cat"],
      probs: [0.88, 0.12],
      logits: [21.0, 19.0],
      cosines: [0.21, 0.19],
      imgDims: [1, 512],
      ms: 140,
    },
  });
  assert.equal((await s1).ranked[0].label, "dog");
  sibClient.dispose("Stage 2 released");
  await assert.rejects(s2, (err) => err?.isDisposed === true);
});

test("worker.js dispose followed immediately by load disposes pipe + model and resolves ready cleanly", async () => {
  const prevSelf = globalThis.self;
  const posted = [];
  let onMessage = null;
  globalThis.self = {
    addEventListener(type, fn) {
      if (type === "message") onMessage = fn;
    },
    postMessage(msg) {
      posted.push(msg);
    },
  };
  try {
    const workerMod = await import(
      `../models/clip-vit-large-patch14/worker.js?test=${Date.now()}`
    );
    let pipeLoads = 0;
    let pipeDisposes = 0;
    let modelDisposes = 0;
    let resolveBlockedLoad;
    workerMod.setImporterForTest(async () => ({
      env: { allowLocalModels: true },
      RawImage: class {},
      pipeline: async () => {
        pipeLoads += 1;
        if (pipeLoads === 3) {
          await new Promise((r) => {
            resolveBlockedLoad = r;
          });
        }
        return {
          dispose: async () => {
            pipeDisposes += 1;
          },
          model: {
            dispose: async () => {
              modelDisposes += 1;
            },
          },
        };
      },
    }));

    assert.equal(typeof onMessage, "function");
    await onMessage({ data: { type: "load", dtype: "q8", loadId: 1 } });
    assert.equal(posted.some((m) => m.type === "ready" && m.loadId === 1), true);

    const pDispose = onMessage({ data: { type: "dispose", id: 10 } });
    const pReload = onMessage({ data: { type: "load", dtype: "q8", loadId: 2 } });
    await Promise.all([pDispose, pReload]);

    assert.equal(pipeDisposes, 1);
    assert.equal(modelDisposes, 1);
    assert.equal(pipeLoads, 2);
    assert.equal(posted.some((m) => m.type === "disposed" && m.id === 10), true);
    assert.equal(posted.some((m) => m.type === "ready" && m.loadId === 2), true);

    // Direct ensureLoaded cancelled by dispose throws with cancelledByEpoch + isDisposed and disposes stale pipe+model
    const staleLoad = workerMod.ensureLoaded("q8", { emitReady: false, reqDisposeEpoch: 999 });
    await assert.rejects(
      staleLoad,
      (err) => err?.cancelledByEpoch === true && err?.isDisposed === true,
    );

    const inFlight = onMessage({ data: { type: "load", dtype: "q4", loadId: 3 } });
    while (!resolveBlockedLoad) await new Promise((r) => setTimeout(r, 5));
    const cancelDispose = onMessage({ data: { type: "dispose", id: 11 } });
    resolveBlockedLoad();
    await Promise.all([inFlight, cancelDispose]);
    assert.equal(pipeDisposes, 3);
    assert.equal(modelDisposes, 3);
  } finally {
    globalThis.self = prevSelf;
  }
});

test("all 5 routes, worker, controller, CSS, show-code vm.Script balance, and conformance pass invariants", () => {
  const walkFiles = (d) => {
    const out = [];
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, ent.name);
      if (ent.isDirectory()) out.push(...walkFiles(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walkFiles(MODEL_DIR);
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Non-semver @huggingface/transformers@ marker in ${path.relative(ROOT, f)}`,
    );
    if (/\.(html|js|mjs|css)$/.test(f)) {
      assert.doesNotMatch(
        src,
        /\.innerHTML\b/,
        `${path.relative(ROOT, f)} must not use .innerHTML`,
      );
      assert.doesNotMatch(
        src,
        /var\(--(?:ok|err)\)/,
        `${path.relative(ROOT, f)} must use --good/--bad`,
      );
    }
    if (/\.(html|js|mjs)$/.test(f)) {
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        assert.doesNotMatch(
          src,
          re,
          `Non-literal stage pattern ${re} in ${path.relative(ROOT, f)}`,
        );
      }
    }
  }

  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "clip-large.css"), "utf8");
  assert.doesNotMatch(cssSrc, /#[0-9a-fA-F]{3,8}\b/, "clip-large.css must contain zero raw hex");
  assert.match(cssSrc, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
  assert.match(cssSrc, /min-block-size:\s*44px/);
  assert.match(cssSrc, /min-inline-size:\s*44px/);
  assert.match(cssSrc, /input\[type="file"\][\s\S]*?inset:\s*0/);
  assert.match(cssSrc, /:focus-within[\s\S]*?:has\(input:focus-visible\)/);

  const controllerSrc = fs.readFileSync(path.join(MODEL_DIR, "clip-large.js"), "utf8");
  assert.doesNotMatch(
    controllerSrc,
    /#[0-9a-fA-F]{3,8}\b/,
    "clip-large.js must contain zero raw hex",
  );
  assert.match(
    controllerSrc,
    /new URL\("\.\.\/clip-zero-shot-image\/worker\.js",\s*import\.meta\.url\)/,
  );

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(
    workerSrc,
    /@huggingface\/transformers@/,
    "worker.js must use shared ../../lib/webai.js",
  );
  assert.match(
    workerSrc,
    /pipeline\(\s*"zero-shot-image-classification",\s*"Xenova\/clip-vit-large-patch14"/,
  );
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /loadEpoch/);
  assert.match(workerSrc, /disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /dispose\?\.\(\)/);

  const workerLines = workerSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "clip-large-core.mjs"), "utf8").split(
    "\n",
  );
  const controllerLines = controllerSrc.split("\n");

  const routes = [
    {
      rel: "models/clip-vit-large-patch14/index.html",
      canonical: "https://webai.show/models/clip-vit-large-patch14/",
    },
    {
      rel: "models/clip-vit-large-patch14/basics/index.html",
      canonical: "https://webai.show/models/clip-vit-large-patch14/basics/",
    },
    {
      rel: "models/clip-vit-large-patch14/practical/index.html",
      canonical: "https://webai.show/models/clip-vit-large-patch14/practical/",
    },
    {
      rel: "models/clip-vit-large-patch14/wild/index.html",
      canonical: "https://webai.show/models/clip-vit-large-patch14/wild/",
    },
    {
      rel: "models/clip-vit-large-patch14/multi-model/index.html",
      canonical: "https://webai.show/models/clip-vit-large-patch14/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing .crumbs`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main>`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} missing createModelLoader`);
    assert.match(
      html,
      /modelId:\s*"Xenova\/clip-vit-large-patch14"/,
      `${rel} missing literal CLIP ViT-L/14 modelId`,
    );
    assert.match(html, /public\/styles\.css/, `${rel} missing public/styles.css`);
    assert.match(html, /clip-large\.css/, `${rel} missing clip-large.css`);
    assert.equal(
      [...html.matchAll(/<script[^>]+public\/image-credit\.js/g)].length,
      1,
      `${rel} must include image-credit.js once`,
    );
    assert.match(html, /classList\.toggle\("err"/, `${rel} missing .status.err toggling`);
    assert.match(html, /err\?\.isDisposed/, `${rel} missing isDisposed suppression`);
    assert.match(html, /onDispose:/, `${rel} missing onDispose`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);

    const matches = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(matches.length >= 2, `${rel} must include Show the code panels`);
    const panels = [...html.matchAll(/<details class="show-code"[^>]*>([\s\S]*?)<\/details>/g)];
    assert.equal(panels.length, matches.length, `${rel} panel count mismatch`);
    const summaries = panels.map((p) =>
      (p[1].match(/<summary>([\s\S]*?)<\/summary>/) || [])[1]?.trim()
    );
    for (const s of summaries) {
      assert.ok(s && /^Show the code — /.test(s), `${rel} show-code summary invalid`);
    }
    assert.equal(
      new Set(summaries).size,
      summaries.length,
      `${rel} show-code summaries must be distinct`,
    );
    for (const m of matches) {
      const targetFile = m[1];
      const start = Number(m[2]);
      const end = Number(m[3]);
      const lines = targetFile.endsWith("worker.js")
        ? workerLines
        : targetFile.endsWith("clip-large.js")
        ? controllerLines
        : coreLines;
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?function\s+\w+\(/,
        `${rel} ${targetFile} L${start}`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${targetFile} L${end}`);
      const snippet = lines.slice(start - 1, end).join("\n").replace(/^export\s+/, "");
      new vm.Script(snippet);
    }
  }

  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /while\s*\(\s*\(\s*item\s*=\s*items\.find\(/);
  assert.match(practicalHtml, /removeBtn\.disabled\s*=\s*busy/);

  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /<div data-model-pack><\/div>/);
  assert.match(multiHtml, /class="stage-cards"/);
  assert.match(multiHtml, /createModelPack\(/);
  assert.equal([...multiHtml.matchAll(/group:\s*false/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"Xenova\/clip-vit-base-patch16"/);
  assert.match(multiHtml, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(multiHtml, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(multiHtml, /getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /Promise\.allSettled/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
  }
});
