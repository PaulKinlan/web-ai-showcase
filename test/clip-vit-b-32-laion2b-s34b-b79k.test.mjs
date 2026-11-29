// Unit, 7x7 patch, calibration, pairwise-matrix, perturbation-delta, NL-library,
// dual-CLIP comparison, cam-guard, wireImageInput, worker-lifecycle, and static-invariant tests for
// models/clip-vit-b-32-laion2b-s34b-b79k/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  aggregateLibrarySummary,
  analyzeZeroShotResult,
  applyPromptTemplate,
  ARCHITECTURE,
  calibrateRankedFromLogits,
  COMBINED_Q8_SIZE_MB,
  compareClipModels,
  comparePromptTemplateRuns,
  COMPARISON_LABEL_PRESETS,
  computeBoundedDimensions,
  computeEntropyMetrics,
  computePairwisePromptMatrix,
  CONTEXT_LENGTH,
  cosineSimilarity,
  countNonFiniteValues,
  describeVitB32Patch,
  DEVICE,
  DOMAIN_LABEL_PRESETS,
  DTYPE,
  escapeCsvCell,
  evaluatePerturbationDelta,
  FAMILY,
  fitLogitScale,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  FP16_BYTES,
  FP32_BYTES,
  getPromptTemplate,
  IMAGE_PROCESSOR,
  IMAGENET1K_TOP1_PCT,
  INPUT_SIZE,
  l2Norm,
  LIBRARY_TAXONOMY_CATEGORIES,
  LICENSE_NAME,
  ONNX_REPO,
  parseCandidateLabels,
  PATCH_COUNT,
  PATCH_GRID_SIDE,
  PATCH_SIZE,
  PRESET_IMAGES,
  PROJECTION_DIM,
  PROMPT_TEMPLATES,
  Q8_BYTES,
  Q8_SIZE_MB,
  SLUG,
  softmax,
  STAGE2_ONNX_REPO,
  STAGE2_Q8_SIZE_MB,
  TASK,
  TOKENIZER_BYTES,
  TOKENIZER_SIZE_MB,
  UPSTREAM_MODEL,
  validateImageDimensions,
} from "../models/clip-vit-b-32-laion2b-s34b-b79k/clip-b32-laion2b-core.mjs";
import {
  ClipLaionB32Engine,
  createCamGuard,
  OpenAiClipB16Client,
  wireImageInput,
} from "../models/clip-vit-b-32-laion2b-s34b-b79k/clip-b32-laion2b-client.js";
import { deriveSuite, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/clip-vit-b-32-laion2b-s34b-b79k");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

test("metadata constants, HF blob sizes, and zero-person provenance presets", () => {
  assert.equal(SLUG, "clip-vit-b-32-laion2b-s34b-b79k");
  assert.equal(UPSTREAM_MODEL, "laion/CLIP-ViT-B-32-laion2B-s34B-b79K");
  assert.equal(ONNX_REPO, "onnx-community/CLIP-ViT-B-32-laion2B-s34B-b79K-ONNX");
  assert.equal(STAGE2_ONNX_REPO, "Xenova/clip-vit-base-patch16");
  assert.equal(TASK, "zero-shot-image-classification");
  assert.equal(FAMILY, "clip-vit-b-laion2b-s34b-b79k");
  assert.equal(ARCHITECTURE, "CLIPModel");
  assert.equal(IMAGE_PROCESSOR, "CLIPImageProcessor");
  assert.equal(LICENSE_NAME, "MIT");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(INPUT_SIZE, 224);
  assert.equal(PATCH_SIZE, 32);
  assert.equal(PATCH_GRID_SIDE, 7);
  assert.equal(PATCH_COUNT, 49);
  assert.equal(PROJECTION_DIM, 512);
  assert.equal(CONTEXT_LENGTH, 77);
  assert.equal(IMAGENET1K_TOP1_PCT, 66.6);
  assert.equal(Q8_BYTES, 152708043);
  assert.equal(Q8_SIZE_MB, 152.71);
  assert.equal(TOKENIZER_BYTES, 3642073);
  assert.equal(TOKENIZER_SIZE_MB, 3.64);
  assert.equal(FP16_BYTES, 303174552);
  assert.equal(FP32_BYTES, 605554901);
  assert.equal(STAGE2_Q8_SIZE_MB, 152.04);
  assert.equal(COMBINED_Q8_SIZE_MB, 304.75);

  assert.ok(PROMPT_TEMPLATES.length >= 6);
  assert.ok(DOMAIN_LABEL_PRESETS.length >= 4);
  assert.ok(LIBRARY_TAXONOMY_CATEGORIES.length >= 7);
  assert.ok(COMPARISON_LABEL_PRESETS.length >= 3);

  const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, "media/manifest.json"), "utf8"));
  const ledger = JSON.parse(
    fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"),
  );
  const manifestById = new Map(manifest.assets.map((a) => [a.id, a]));
  const ledgerByPath = new Map();
  for (const e of ledger.entries) {
    for (const p of e.paths) ledgerByPath.set(p, e);
  }

  for (const p of PRESET_IMAGES) {
    assert.match(p.repoPath, /^media\/assets\/[a-z0-9-]+\.jpg$/);
    assert.equal(fs.existsSync(path.join(ROOT, p.repoPath)), true, `Missing asset ${p.repoPath}`);
    const m = manifestById.get(p.id);
    assert.ok(m, `Preset ${p.id} must exist in media/manifest.json`);
    assert.equal(p.width, m.width);
    assert.equal(p.height, m.height);
    assert.equal(p.creator, m.creator);
    assert.equal(p.license, m.licenseName);

    const le = ledgerByPath.get(p.repoPath);
    assert.ok(le, `Preset ${p.repoPath} must exist in image-provenance/ledger.json`);
    assert.equal(le.depictsPeople, false, `${p.repoPath} must be zero-person`);
    assert.equal(le.depictsIdentifiablePerson, false, `${p.repoPath} must be zero-person`);
    assert.equal(le.rightsCleared, true);
    assert.equal(p.creator, le.provenance.creator);
    assert.equal(p.license, le.provenance.licenseName);
  }
});

test("math, pairwise prompt matrix, 7x7 patch grid, calibration, and dual-CLIP comparison", () => {
  assert.deepEqual(parseCandidateLabels("dog, cat\nDOG, , pizza"), ["dog", "cat", "pizza"]);
  assert.equal(applyPromptTemplate("dog", "a photo of {}"), "a photo of dog");
  assert.equal(applyPromptTemplate("dog", "{}"), "dog");
  assert.equal(getPromptTemplate("raw").template, "{}");

  const probs = softmax([18.9, 16.7, 13.9]);
  assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1) < 1e-9);
  assert.ok(probs[0] > probs[1] && probs[1] > probs[2]);

  assert.equal(l2Norm([3, 4]), 5);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-9);
  assert.equal(Number.isNaN(cosineSimilarity([1, Number.NaN], [1, 0])), true);
  assert.equal(countNonFiniteValues([1, Number.NaN, Infinity, 2]), 2);

  const fit = fitLogitScale([0.2, 0.3], [15, 25]);
  assert.ok(fit && Math.abs(fit.scale - 100) < 1e-6);

  const pCenter = describeVitB32Patch(3, 3);
  assert.equal(pCenter.patchIndex, 24);
  assert.equal(pCenter.visionTokenIndex, 25);
  assert.equal(pCenter.xStart, 96);
  assert.equal(pCenter.xEnd, 128);
  assert.equal(pCenter.yStart, 96);
  assert.equal(pCenter.yEnd, 128);

  const matrix = computePairwisePromptMatrix(
    ["dog", "cat"],
    [1, 0, 0, 0, 1, 0],
    3,
  );
  assert.ok(matrix);
  assert.ok(Math.abs(matrix.matrix[0][0] - 1) < 1e-9);
  assert.ok(Math.abs(matrix.matrix[0][1] - 0) < 1e-9);

  const calSharp = calibrateRankedFromLogits(["dog", "cat"], [20, 18], 0.5);
  const calSoft = calibrateRankedFromLogits(["dog", "cat"], [20, 18], 2.0);
  assert.ok(calSharp.ranked[0].score > calSoft.ranked[0].score);
  assert.ok(calSharp.entropy.entropyBits < calSoft.entropy.entropyBits);

  const res = analyzeZeroShotResult({
    labels: ["dog", "cat", "pizza"],
    logits: [18.9, 16.7, Number.NaN],
    cosines: [0.3, 0.25, 0.15],
    textEmbeds: new Array(3 * 4).fill(0.5),
    imageEmbedDim: 4,
    ms: 82,
  });
  assert.equal(res.nanCount, 1);
  assert.equal(res.ranked[0].label, "dog");
  assert.ok(res.promptMatrix && res.promptMatrix.matrix.length === 3);

  const r1 = analyzeZeroShotResult({
    labels: ["dog", "cat"],
    logits: [20, 16],
    cosines: [0.3, 0.22],
    ms: 70,
  });
  const r2 = analyzeZeroShotResult({
    labels: ["dog", "cat"],
    logits: [17, 21],
    cosines: [0.24, 0.32],
    ms: 95,
  });

  const cmpTpl = comparePromptTemplateRuns([
    { ...r1, templateId: "photo", template: "a photo of {}" },
    { ...r1, templateId: "raw", template: "{}" },
  ]);
  assert.equal(cmpTpl.consensusLabel, "dog");
  assert.equal(cmpTpl.agreementRate, 1);

  const delta = evaluatePerturbationDelta(r1.ranked, r2.ranked);
  assert.equal(delta.top1Flipped, true);
  assert.ok(delta.l1Shift > 0.9);

  const cmpModels = compareClipModels(r1, r2);
  assert.ok(cmpModels);
  assert.equal(cmpModels.top1Agree, false);
  assert.equal(cmpModels.s1TopLabel, "dog");
  assert.equal(cmpModels.s2TopLabel, "cat");
  assert.ok(cmpModels.totalVariationDist > 0.9);

  const libSum = aggregateLibrarySummary([
    { status: "done", result: r1 },
    { status: "done", result: r2 },
    { status: "queued", result: null },
    { status: "cancelled", result: null },
  ]);
  assert.equal(libSum.totalItems, 4);
  assert.equal(libSum.doneCount, 2);
  assert.equal(libSum.queuedCount, 1);
  assert.equal(libSum.cancelledCount, 1);
  assert.equal(libSum.meanLatencyMs, 83);
});

test("0x0 guard, white-flatten, OWASP CSV, JSON upstreamModel, and Markdown export", () => {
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
  assert.equal(escapeCsvCell("\tcmd"), "'\tcmd");
  assert.equal(escapeCsvCell("\rcmd"), '"\'\rcmd"');

  assert.equal(formatExportCsv([], ["photo", "category"]), "photo,category\r\n");

  const json = JSON.parse(formatExportJson({ ms: 80 }));
  assert.equal(json.slug, SLUG);
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, "MIT");

  const md = formatExportMarkdown([
    {
      name: "Dog",
      status: "done",
      result: analyzeZeroShotResult({ labels: ["animal", "food"], logits: [20, 14], ms: 88 }),
    },
  ], { query: "dog on grass" });
  assert.match(md, /laion\/CLIP-ViT-B-32-laion2B-s34B-b79K/);
  assert.match(md, /dog on grass/);
  assert.match(md, /\| 1 \| Dog \| animal \|/);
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
  assert.equal(stopped, false, "drop must NOT call stopPropagation");
  assert.deepEqual(received[0], { count: 1, src: "drop" });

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
    dataTransfer: { files: [{ name: "bad.txt", type: "text/plain" }] },
  });
  assert.equal(rejected.length, 0);
  locked = false;

  dropListeners.get("drop")({
    preventDefault() {},
    dataTransfer: { files: [{ name: "bad.txt", type: "text/plain" }] },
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
    addEventListener: (t, fn) => listeners.set(t, fn),
    removeEventListener: (t) => listeners.delete(t),
    fire: (t) => listeners.get(t)?.(),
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

test("ClipLaionB32Engine and OpenAiClipB16Client enforce FIFO, Stage 2 protocol, and err.isDisposed", async () => {
  const spawned1 = [];
  const engine = new ClipLaionB32Engine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned1.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned1.length, 1);
  const loadId = spawned1[0].posted[0].msg.loadId;
  spawned1[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 152.71, loadId },
  });
  assert.equal((await l1).sizeMB, 152.71);
  assert.equal((await l2).sizeMB, 152.71);

  const callerRgb = new Uint8ClampedArray([1, 2, 3, 4, 5, 6]);
  const c1 = engine.classify({ rgb: callerRgb, width: 2, height: 1, labels: ["dog", "cat"] });
  const c2 = engine.classify({ rgb: callerRgb, width: 2, height: 1, labels: ["dog", "cat"] });
  const sent1 = spawned1[0].posted.filter((x) => x.msg.type === "classify");
  assert.equal(sent1.length, 1);
  assert.notEqual(sent1[0].msg.rgb.buffer, callerRgb.buffer);

  spawned1[0].emit("message", {
    data: {
      type: "result",
      id: sent1[0].msg.id,
      labels: ["dog", "cat"],
      prompts: ["a photo of dog", "a photo of cat"],
      logits: [18.9, 16.7],
      scores: [0.9, 0.1],
      cosines: [0.3, 0.2],
      nanCount: 0,
      ms: 84,
    },
  });
  assert.equal((await c1).ranked[0].label, "dog");
  engine.dispose("Manual release");
  await assert.rejects(c2, (err) => err?.isDisposed === true && /Manual release/.test(err.message));
  assert.equal(spawned1[0].terminated, true);

  // Stage 2 OpenAiClipB16Client ({ type: "load" } and { type: "run", id, image, labels })
  const spawned2 = [];
  const s2 = new OpenAiClipB16Client({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned2.push(w);
      return w;
    },
  });
  const s2Load = s2.load();
  assert.deepEqual(spawned2[0].posted[0].msg, { type: "load" });
  spawned2[0].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal((await s2Load).sizeMB, 152.04);

  const s2Run = s2.classify({ image: "data:image/jpeg;base64,abc", labels: ["cat", "dog"] });
  const runMsg = spawned2[0].posted.find((x) => x.msg.type === "run").msg;
  assert.equal(runMsg.image, "data:image/jpeg;base64,abc");
  spawned2[0].emit("message", {
    data: {
      type: "result",
      id: runMsg.id,
      labels: ["cat", "dog"],
      probs: [0.85, 0.15],
      logits: [19.2, 17.5],
      cosines: [0.29, 0.24],
      imgDims: [1, 512],
      txtDims: [2, 512],
      ms: 112,
      device: "wasm",
    },
  });
  const s2Out = await s2Run;
  assert.equal(s2Out.ranked[0].label, "cat");
  assert.ok(Math.abs(s2Out.ranked[0].score - 0.85) < 1e-9);
  s2.dispose("Stage 2 released");
  assert.equal(spawned2[0].terminated, true);
});

test("worker.js dispose followed immediately by load calls pipe.dispose() and model?.dispose?.()", async () => {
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
      `../models/clip-vit-b-32-laion2b-s34b-b79k/worker.js?test=${Date.now()}`
    );
    let pipeLoads = 0;
    let pipeDisposes = 0;
    let modelDisposes = 0;
    workerMod.setImporterForTest(async () => ({
      env: { allowLocalModels: true },
      RawImage: class {},
      pipeline: async () => {
        pipeLoads += 1;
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
  } finally {
    globalThis.self = prevSelf;
  }
});

test("all 5 routes, worker, client, CSS, and conformance satisfy static invariants", () => {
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
      `Trailing punctuation or non-semver @huggingface/transformers@ in ${path.relative(ROOT, f)}`,
    );
    if (/\.(html|js|mjs|css)$/.test(f)) {
      assert.doesNotMatch(
        src,
        /\.innerHTML\b/,
        `${path.relative(ROOT, f)} must not use .innerHTML`,
      );
      assert.doesNotMatch(
        src,
        /--(?:ok|err)\b/,
        `${path.relative(ROOT, f)} must use --good/--bad, never --ok/--err`,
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

  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "clip-b32-laion2b.css"), "utf8");
  assert.doesNotMatch(cssSrc, /#[0-9a-fA-F]{3,8}\b/, "CSS must contain zero raw hex");
  assert.match(cssSrc, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);
  assert.match(cssSrc, /min-block-size:\s*44px/);
  assert.match(cssSrc, /min-inline-size:\s*44px/);
  assert.match(cssSrc, /input\[type="file"\][\s\S]*?inset:\s*0/);
  assert.match(cssSrc, /:focus-within[\s\S]*?:has\(input:focus-visible\)/);

  const clientSrc = fs.readFileSync(
    path.join(MODEL_DIR, "clip-b32-laion2b-client.js"),
    "utf8",
  );
  assert.doesNotMatch(clientSrc, /#[0-9a-fA-F]{3,8}\b/, "Client JS must contain zero raw hex");
  assert.match(
    clientSrc,
    /new URL\("\.\.\/clip-zero-shot-image\/worker\.js",\s*import\.meta\.url\)/,
  );

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(
    workerSrc,
    /const TRANSFORMERS_URL = "https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@4\.3\.0";/,
    "worker.js must use local @huggingface/transformers@4.3.0 escape hatch",
  );
  assert.doesNotMatch(
    workerSrc,
    /from "\.\.\/\.\.\/lib\/webai\.js"/,
    "worker.js must not use shared 3.7.5 lib/webai.js (fails ConvInteger(10) in WASM)",
  );
  assert.match(
    workerSrc,
    /pipeline\(\s*"zero-shot-image-classification",\s*"onnx-community\/CLIP-ViT-B-32-laion2B-s34B-b79K-ONNX"/,
  );
  assert.equal(
    (workerSrc.match(/\bdisposeEpoch\s*\+=\s*1/g) || []).length,
    1,
    "worker.js must increment disposeEpoch in exactly one place",
  );
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /loadEpoch/);
  assert.match(workerSrc, /disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /instance\.dispose\?\.\(\)/);
  assert.match(workerSrc, /instance\.model\?\.dispose\?\.\(\)/);

  const routes = [
    {
      rel: "models/clip-vit-b-32-laion2b-s34b-b79k/index.html",
      canonical: "https://webai.show/models/clip-vit-b-32-laion2b-s34b-b79k/",
    },
    {
      rel: "models/clip-vit-b-32-laion2b-s34b-b79k/basics/index.html",
      canonical: "https://webai.show/models/clip-vit-b-32-laion2b-s34b-b79k/basics/",
    },
    {
      rel: "models/clip-vit-b-32-laion2b-s34b-b79k/practical/index.html",
      canonical: "https://webai.show/models/clip-vit-b-32-laion2b-s34b-b79k/practical/",
    },
    {
      rel: "models/clip-vit-b-32-laion2b-s34b-b79k/wild/index.html",
      canonical: "https://webai.show/models/clip-vit-b-32-laion2b-s34b-b79k/wild/",
    },
    {
      rel: "models/clip-vit-b-32-laion2b-s34b-b79k/multi-model/index.html",
      canonical: "https://webai.show/models/clip-vit-b-32-laion2b-s34b-b79k/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main id="content" tabindex="-1">/, `${rel} missing #content main`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing .crumbs`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /<footer class="byline">/, `${rel} missing footer.byline`);
    assert.match(html, /aria-current="page"/, `${rel} missing aria-current="page"`);
    assert.match(html, /createModelLoader\(/, `${rel} missing createModelLoader`);
    assert.match(
      html,
      /modelId:\s*"onnx-community\/CLIP-ViT-B-32-laion2B-s34B-b79K-ONNX"/,
      `${rel} missing literal ONNX modelId`,
    );
    assert.match(html, /public\/styles\.css/, `${rel} missing public/styles.css`);
    assert.match(html, /clip-b32-laion2b\.css/, `${rel} missing clip-b32-laion2b.css`);
    assert.equal(
      [...html.matchAll(/<script[^>]+public\/image-credit\.js/g)].length,
      1,
      `${rel} must include image-credit.js once`,
    );
    assert.match(html, /clearInputError/, `${rel} missing clearInputError`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} missing .status.err toggling`);
    assert.match(html, /err\?\.isDisposed/, `${rel} missing isDisposed suppression`);
    assert.match(html, /onDispose:/, `${rel} missing onDispose`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);

    const detailsMatches = [
      ...html.matchAll(/<details class="show-code"([^>]*)>([\s\S]*?)<\/details>/g),
    ];
    assert.ok(detailsMatches.length >= 2, `${rel} must include Show the code panels`);
    for (const [, attrs, inner] of detailsMatches) {
      assert.match(inner, /<summary>Show the code — [^<]+<\/summary>/, `${rel} bad summary`);
      const srcMatch = attrs.match(/data-src="([^"]+)"/);
      const linesMatch = attrs.match(/data-lines="(\d+)-(\d+)"/);
      assert.ok(srcMatch && linesMatch, `${rel} show-code missing data-src/data-lines`);
      const targetFile = path.resolve(path.dirname(path.join(ROOT, rel)), srcMatch[1]);
      const allLines = fs.readFileSync(targetFile, "utf8").split("\n");
      const start = Number(linesMatch[1]);
      const end = Number(linesMatch[2]);
      assert.ok(
        start >= 1 && end >= start && end <= allLines.length,
        `${rel} data-lines ${start}-${end} out of bounds (1..${allLines.length}) for ${
          srcMatch[1]
        }`,
      );
      const slice = allLines.slice(start - 1, end).join("\n");
      new vm.Script(slice.replace(/^\s*export\s+(default\s+)?/gm, ""));
    }
    assert.match(html, /data-no-media-enhance/, `${rel} must opt out of duplicate .mie-bar`);
  }

  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = mmHtml.indexOf("<div data-model-pack></div>");
  const stageCardsPos = mmHtml.indexOf('class="stage-cards"');
  assert.ok(packPos > 0 && stageCardsPos > packPos);
  assert.equal([...mmHtml.matchAll(/group:\s*false/g)].length, 2);
  assert.equal([...mmHtml.matchAll(/createModelPack\s*\(/g)].length, 1);
  assert.match(mmHtml, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(mmHtml, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(mmHtml, /getSnapshot\?\.\(\)/);
  assert.match(mmHtml, /modelId:\s*"Xenova\/clip-vit-base-patch16"/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  const derived = deriveSuite({
    slug: SLUG,
    hfId: UPSTREAM_MODEL,
    task: TASK,
    backend: "wasm",
    dtype: "q8",
  });
  assert.equal(conf.suiteHash, derived.suiteHash, "conformance.json must match deriveSuite hash");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
  }
});
