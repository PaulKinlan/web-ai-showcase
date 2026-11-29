// Unit, prompt-lab, distractor-dilution, album-triage, perturbation-delta,
// cam-guard, wireImageInput, worker-lifecycle, and static-invariant tests for
// models/tinyclip-vit-8m-16-text-3m-yfcc15m/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateAlbumTriage,
  ALBUM_TAXONOMY_CATEGORIES,
  analyzeZeroShotResult,
  applyPromptTemplate,
  ARCHITECTURE,
  ATTRIBUTE_TAXONOMY_PRESETS,
  COMBINED_Q8_SIZE_MB,
  comparePromptTemplateRuns,
  computeBoundedDimensions,
  computeDistractorDilution,
  computeEntropyMetrics,
  CONTEXT_LENGTH,
  cosineSimilarity,
  countNonFiniteValues,
  DEVICE,
  DFINE_ONNX_REPO,
  DFINE_Q8_SIZE_MB,
  DOMAIN_LABEL_PRESETS,
  DTYPE,
  DTYPE_OPTIONS,
  escapeCsvCell,
  evaluatePerturbationDelta,
  EXTRA_MULTI_PRESETS,
  FAMILY,
  fitLogitScale,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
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
  ONNX_REPO,
  parseCandidateLabels,
  PATCH_SIZE,
  PRESET_IMAGES,
  PROJECTION_DIM,
  PROMPT_TEMPLATES,
  Q8_BYTES,
  Q8_SIZE_MB,
  SLUG,
  softmax,
  TASK,
  UPSTREAM_MODEL,
  validateImageDimensions,
} from "../models/tinyclip-vit-8m-16-text-3m-yfcc15m/tinyclip-core.mjs";
import {
  createCamGuard,
  DfineStageClient,
  TinyClipEngine,
  wireImageInput,
} from "../models/tinyclip-vit-8m-16-text-3m-yfcc15m/tinyclip.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/tinyclip-vit-8m-16-text-3m-yfcc15m");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

test("metadata constants, HF blob sizes, and verified media/manifest.json presets", () => {
  assert.equal(SLUG, "tinyclip-vit-8m-16-text-3m-yfcc15m");
  assert.equal(UPSTREAM_MODEL, "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M");
  assert.equal(ONNX_REPO, "onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX");
  assert.equal(DFINE_ONNX_REPO, "onnx-community/dfine_s_obj365-ONNX");
  assert.equal(TASK, "zero-shot-image-classification");
  assert.equal(FAMILY, "tinyclip-vit-8m-text-3m-yfcc15m");
  assert.equal(ARCHITECTURE, "CLIPModel");
  assert.equal(IMAGE_PROCESSOR, "CLIPFeatureExtractor");
  assert.equal(LICENSE_NAME, "MIT");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(INPUT_SIZE, 224);
  assert.equal(PATCH_SIZE, 16);
  assert.equal(PROJECTION_DIM, 512);
  assert.equal(CONTEXT_LENGTH, 77);
  assert.equal(Q8_BYTES, 24281512);
  assert.equal(Q8_SIZE_MB, 24.28);
  assert.equal(FP16_BYTES, 47180275);
  assert.equal(FP16_SIZE_MB, 47.18);
  assert.equal(FP32_BYTES, 94071688);
  assert.equal(FP32_SIZE_MB, 94.07);
  assert.equal(DFINE_Q8_SIZE_MB, 11.33);
  assert.equal(COMBINED_Q8_SIZE_MB, 35.61);
  assert.equal(DTYPE_OPTIONS.length, 3);
  assert.equal(getDtypeOption("fp16").sizeMB, 47.18);
  assert.equal(getDtypeOption("unknown").id, "q8");

  assert.ok(PROMPT_TEMPLATES.length >= 5);
  assert.ok(DOMAIN_LABEL_PRESETS.length >= 4);
  assert.ok(ALBUM_TAXONOMY_CATEGORIES.length >= 7);
  assert.ok(ATTRIBUTE_TAXONOMY_PRESETS.length >= 3);

  const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, "media/manifest.json"), "utf8"));
  const manifestById = new Map(manifest.assets.map((a) => [a.id, a]));
  for (const p of [...PRESET_IMAGES, ...EXTRA_MULTI_PRESETS]) {
    assert.match(p.repoPath, /^media\/assets\/[a-z0-9-]+\.jpg$/);
    assert.equal(fs.existsSync(path.join(ROOT, p.repoPath)), true, `Missing asset ${p.repoPath}`);
    const m = manifestById.get(p.id);
    assert.ok(m, `Preset ${p.id} must exist in media/manifest.json`);
    assert.equal(p.width, m.width);
    assert.equal(p.height, m.height);
    assert.equal(p.license, m.licenseName);
  }
});

test("prompt templates, candidate parsing, softmax, cosine, entropy, logit_scale, and NaN counting", () => {
  assert.deepEqual(parseCandidateLabels("dog, cat\nDOG, , pizza"), ["dog", "cat", "pizza"]);
  assert.equal(applyPromptTemplate("dog", "a photo of {}"), "a photo of dog");
  assert.equal(applyPromptTemplate("dog", "{}"), "dog");
  assert.equal(applyPromptTemplate("dog", "raw"), "dog");
  assert.equal(getPromptTemplate("raw").template, "{}");

  const probs = softmax([18.9377, 16.7822, 13.9755]);
  assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1) < 1e-9);
  assert.ok(probs[0] > 0.88 && probs[0] < 0.90);

  assert.equal(l2Norm([3, 4]), 5);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-9);
  assert.equal(Number.isNaN(cosineSimilarity([1, Number.NaN], [1, 0])), true);
  assert.equal(countNonFiniteValues([1, Number.NaN, Infinity, 2]), 2);

  const fit = fitLogitScale([0.2, 0.3], [15, 25]);
  assert.ok(fit && Math.abs(fit.scale - 100) < 1e-6);

  const ent = computeEntropyMetrics([0.5, 0.5]);
  assert.ok(Math.abs(ent.entropyBits - 1) < 1e-9);
  assert.equal(ent.top1Margin, 0);

  const res = analyzeZeroShotResult({
    labels: ["dog", "cat", "pizza"],
    logits: [18.9, 16.7, Number.NaN],
    cosines: [0.3, 0.25, 0.15],
    ms: 69,
  });
  assert.equal(res.nanCount, 1);
  assert.equal(res.ranked[0].label, "dog");
  assert.equal(res.ms, 69);

  // Explicit nanCount must remain authoritative (never double-count NaN logits)
  const resAuth = analyzeZeroShotResult({
    labels: ["dog", "cat", "pizza"],
    logits: [18.9, 16.7, Number.NaN],
    cosines: [0.3, 0.25, 0.15],
    nanCount: 1,
    ms: 69,
  });
  assert.equal(resAuth.nanCount, 1);
});

test("prompt-template comparison, distractor dilution, perturbation delta, and album triage", () => {
  const r1 = analyzeZeroShotResult({
    labels: ["dog", "cat"],
    logits: [20, 16],
    cosines: [0.3, 0.22],
    ms: 68,
  });
  const r2 = analyzeZeroShotResult({
    labels: ["dog", "cat"],
    logits: [19, 17],
    cosines: [0.28, 0.24],
    ms: 71,
  });
  const cmp = comparePromptTemplateRuns([
    { ...r1, templateId: "photo", template: "a photo of {}" },
    { ...r2, templateId: "raw", template: "{}" },
  ]);
  assert.equal(cmp.consensusLabel, "dog");
  assert.equal(cmp.agreementRate, 1);
  assert.equal(cmp.bestMarginTemplate, "a photo of {}");

  const baseRun = analyzeZeroShotResult({ labels: ["dog", "cat"], logits: [20, 16] });
  const nearRun = analyzeZeroShotResult({
    labels: ["dog", "wolf", "fox", "cat"],
    logits: [20, 19.8, 19.2, 16],
  });
  const farRun = analyzeZeroShotResult({
    labels: ["dog", "pizza", "bicycle", "cat"],
    logits: [20, 14, 13.5, 16],
  });
  const dil = computeDistractorDilution({ baseRun, nearRun, farRun, targetLabel: "dog" });
  assert.ok(dil.nearDrop > dil.farDrop);
  assert.ok(dil.nearPenaltyOverFar > 0.3);

  const pertRun = analyzeZeroShotResult({ labels: ["dog", "iPod"], logits: [17, 21] });
  const delta = evaluatePerturbationDelta(baseRun.ranked, pertRun.ranked);
  assert.equal(delta.top1Flipped, true);
  assert.equal(delta.baselineTop1, "dog");
  assert.equal(delta.perturbedTop1, "iPod");
  assert.ok(delta.targetScoreDelta < -0.5);
  // Union of keys must include labels present only in pertRun (iPod)
  assert.ok(delta.l1Shift > 0.9);

  const triage = aggregateAlbumTriage([
    { state: "done", result: r1 },
    { state: "done", result: r2 },
    { state: "queued", result: null },
  ], 0.80);
  assert.equal(triage.totalItems, 3);
  assert.equal(triage.taggedCount, 2);
  assert.equal(triage.meanLatencyMs, 70);
  assert.equal(triage.lowMarginCount, 1);
  assert.equal(triage.categories[0].count, 2);
});

test("0x0 guard, alpha white-flatten, formula-safe CSV (incl. 0-row headers), and MIT JSON export", () => {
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
  assert.equal(escapeCsvCell("\r=1"), '"\'\r=1"');

  const emptyCsv = formatExportCsv([], ["photo", "category"]);
  assert.equal(emptyCsv, "photo,category\r\n");

  const json = JSON.parse(formatExportJson({ ms: 69 }));
  assert.equal(json.slug, SLUG);
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, "MIT");
});

test("wireImageInput calls drop preventDefault without stopPropagation, handles locked/activeElement/win cleanup", () => {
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
  const fakeDoc = {
    activeElement: { tagName: "BODY" },
  };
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
  assert.equal(stopped, false, "drop must NOT call stopPropagation so .mie-drop-overlay dismisses");
  assert.deepEqual(received[0], { count: 1, src: "drop" });

  // Paste with defaultPrevented=true must be ignored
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

  // Paste while doc.activeElement is editable must be ignored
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

  // Locked non-image drop must NOT call onReject
  locked = true;
  dropListeners.get("drop")({
    preventDefault() {},
    dataTransfer: { files: [{ name: "notes.txt", type: "text/plain" }] },
  });
  assert.equal(rejected.length, 0);
  locked = false;

  // Non-image drop when unlocked triggers onReject
  dropListeners.get("drop")({
    preventDefault() {},
    dataTransfer: { files: [{ name: "notes.txt", type: "text/plain" }] },
  });
  assert.equal(rejected.length, 1);

  // Window capture drop clears drag highlight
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

  // Late getUserMedia rejection after stop() must resolve cleanly as { aborted: true }
  let rejectLate;
  const lateGuard = createCamGuard({
    win: fakeWin,
    getUserMedia: () =>
      new Promise((_, rej) => {
        rejectLate = rej;
      }),
  });
  const pLate = lateGuard.start(video);
  lateGuard.stop();
  rejectLate(new Error("NotAllowedError late"));
  assert.deepEqual(await pLate, { aborted: true, stream: null });
  lateGuard.destroy();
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

test("TinyClipEngine and DfineStageClient enforce FIFO, buffer cloning, coalesced load, and err.isDisposed", async () => {
  const spawned = [];
  const engine = new TinyClipEngine({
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
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 24.28, loadId },
  });
  assert.equal((await retry).sizeMB, 24.28);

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
      logits: [18.9, 16.7],
      scores: [0.9, 0.1],
      cosines: [0.3, 0.2],
      nanCount: 0,
      ms: 69,
    },
  });
  const res1 = await c1;
  assert.equal(res1.ranked[0].label, "dog");
  assert.equal(res1.nanCount, 0);
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "classify").length, 2);

  // Single NaN logit sent from worker must yield exact nanCount === 1 (not double-counted)
  // Resolve c2 first, then test cNan cleanly while queue is idle
  const sent2 = spawned[1].posted.filter((x) => x.msg.type === "classify").at(-1);
  spawned[1].emit("message", {
    data: {
      type: "result",
      id: sent2.msg.id,
      labels: ["dog", "cat"],
      prompts: ["a photo of dog", "a photo of cat"],
      logits: [18.9, Number.NaN],
      scores: [1, 0],
      cosines: [0.3, 0.2],
      nanCount: 1,
      ms: 65,
    },
  });
  assert.equal((await c2).nanCount, 1);

  const c3 = engine.classify({ rgb: callerRgb, width: 2, height: 1, labels: ["dog", "cat"] });
  engine.dispose("Manual release");
  await assert.rejects(c3, (err) => err?.isDisposed === true && /Manual release/.test(err.message));
  assert.equal(spawned[1].terminated, true);

  // DfineStageClient
  const dfSpawned = [];
  const dfClient = new DfineStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      dfSpawned.push(w);
      return w;
    },
  });
  const dl = dfClient.load();
  const dLoadId = dfSpawned[0].posted[0].msg.loadId;
  dfSpawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 11.33, loadId: dLoadId },
  });
  assert.equal((await dl).sizeMB, 11.33);
  const d1 = dfClient.detect({ rgb: callerRgb, width: 2, height: 1 });
  const d2 = dfClient.detect({ rgb: callerRgb, width: 2, height: 1 });
  // Untagged worker error rejects first pending job
  dfSpawned[0].emit("message", { data: { type: "error", id: null, message: "runtime oops" } });
  await assert.rejects(d1, /runtime oops/);
  dfClient.dispose("Stage 1 released");
  await assert.rejects(d2, (err) => err?.isDisposed === true);
});

test("worker.js dispose followed immediately by load resolves ready cleanly", async () => {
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
      `../models/tinyclip-vit-8m-16-text-3m-yfcc15m/worker.js?test=${Date.now()}`
    );
    let pipeLoads = 0;
    let pipeDisposes = 0;
    workerMod.setImporterForTest(async () => ({
      env: { allowLocalModels: true },
      RawImage: class {},
      pipeline: async () => {
        pipeLoads += 1;
        return {
          dispose: async () => {
            pipeDisposes += 1;
          },
        };
      },
    }));

    assert.equal(typeof onMessage, "function");
    await onMessage({ data: { type: "load", dtype: "q8", loadId: 1 } });
    assert.equal(posted.some((m) => m.type === "ready" && m.loadId === 1), true);

    // Fire dispose and immediately queue load before awaiting dispose
    const pDispose = onMessage({ data: { type: "dispose", id: 10 } });
    const pReload = onMessage({ data: { type: "load", dtype: "q8", loadId: 2 } });
    await Promise.all([pDispose, pReload]);

    assert.equal(pipeDisposes, 1);
    assert.equal(pipeLoads, 2);
    assert.equal(posted.some((m) => m.type === "disposed" && m.id === 10), true);
    assert.equal(posted.some((m) => m.type === "ready" && m.loadId === 2), true);
  } finally {
    globalThis.self = prevSelf;
  }
});

test("all 5 routes, worker, controller, CSS, and conformance satisfy static invariants", () => {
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

  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "tinyclip.css"), "utf8");
  assert.doesNotMatch(cssSrc, /#[0-9a-fA-F]{3,8}\b/, "tinyclip.css must contain zero raw hex");
  assert.match(cssSrc, /min-block-size:\s*44px/);
  assert.match(cssSrc, /min-inline-size:\s*44px/);
  assert.match(cssSrc, /input\[type="file"\][\s\S]*?inset:\s*0/);
  assert.match(cssSrc, /:focus-within[\s\S]*?:has\(input:focus-visible\)/);

  const controllerSrc = fs.readFileSync(path.join(MODEL_DIR, "tinyclip.js"), "utf8");
  assert.doesNotMatch(
    controllerSrc,
    /#[0-9a-fA-F]{3,8}\b/,
    "tinyclip.js must contain zero raw hex",
  );
  assert.match(
    controllerSrc,
    /new URL\("\.\.\/dfine-small-obj365\/worker\.js",\s*import\.meta\.url\)/,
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
    /pipeline\(\s*"zero-shot-image-classification",\s*"onnx-community\/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX"/,
  );
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /loadEpoch/);
  assert.match(workerSrc, /disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /dispose\?\.\(\)/);

  const workerLines = workerSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "tinyclip-core.mjs"), "utf8").split("\n");
  const controllerLines = controllerSrc.split("\n");

  const routes = [
    {
      rel: "models/tinyclip-vit-8m-16-text-3m-yfcc15m/index.html",
      canonical: "https://webai.show/models/tinyclip-vit-8m-16-text-3m-yfcc15m/",
    },
    {
      rel: "models/tinyclip-vit-8m-16-text-3m-yfcc15m/basics/index.html",
      canonical: "https://webai.show/models/tinyclip-vit-8m-16-text-3m-yfcc15m/basics/",
    },
    {
      rel: "models/tinyclip-vit-8m-16-text-3m-yfcc15m/practical/index.html",
      canonical: "https://webai.show/models/tinyclip-vit-8m-16-text-3m-yfcc15m/practical/",
    },
    {
      rel: "models/tinyclip-vit-8m-16-text-3m-yfcc15m/wild/index.html",
      canonical: "https://webai.show/models/tinyclip-vit-8m-16-text-3m-yfcc15m/wild/",
    },
    {
      rel: "models/tinyclip-vit-8m-16-text-3m-yfcc15m/multi-model/index.html",
      canonical: "https://webai.show/models/tinyclip-vit-8m-16-text-3m-yfcc15m/multi-model/",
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
      /modelId:\s*"onnx-community\/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX"/,
      `${rel} missing literal TinyCLIP modelId`,
    );
    assert.match(html, /public\/styles\.css/, `${rel} missing public/styles.css`);
    assert.match(html, /tinyclip\.css/, `${rel} missing tinyclip.css`);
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
        : targetFile.endsWith("tinyclip.js")
        ? controllerLines
        : coreLines;
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?function\s+\w+\(/,
        `${rel} ${targetFile} L${start}`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${targetFile} L${end}`);
    }
  }

  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /<div data-model-pack><\/div>/);
  assert.match(multiHtml, /createModelPack\(/);
  assert.equal([...multiHtml.matchAll(/group:\s*false/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/dfine_s_obj365-ONNX"/);
  assert.match(multiHtml, /Promise\.allSettled/);
  assert.match(
    multiHtml,
    /Both Stage 1 \(D-FINE\) and Stage 2 \(TinyCLIP\) released from memory\./,
  );

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
    for (const fg of q.followUpGoals || []) {
      assert.equal(typeof fg.goal, "string");
      assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind));
      assert.ok(["low", "medium", "high"].includes(fg.priority));
    }
  }
});
