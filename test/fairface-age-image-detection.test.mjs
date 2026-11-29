// Unit, uncertainty-math, framing, batch-audit, perturbation, cam-guard, worker-lifecycle, and
// static-invariant tests for models/fairface-age-image-detection/ (FairFace ViT + reused YuNet).
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateBatch,
  BATCH_CSV_COLUMNS,
  BRACKETS,
  buildBatchCsvRows,
  buildCanvasFilter,
  classifyUncertainty,
  computeAgeStats,
  computeBoundedDimensions,
  computeFramingCrops,
  distributionShift,
  DTYPE,
  DEVICE,
  escapeCsvCell,
  expandFaceBox,
  findPreset,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  framingSensitivity,
  GROUP_PRESETS,
  ID2LABEL,
  isCleanPerturbation,
  jsDivergenceBits,
  LICENSE_NAME,
  NUM_BRACKETS,
  normalizePerturbation,
  ONNX_REPO,
  orderDistribution,
  parseBracketLabel,
  PERTURBATION_PRESETS,
  PRESET_IMAGES,
  Q8_BYTES,
  Q8_SIZE_MB,
  quantileAge,
  shannonEntropyBits,
  SLUG,
  summarizeTimeline,
  TASK,
  UPSTREAM_MODEL,
  validateImageDimensions,
  YUNET_MODEL_ID,
} from "../models/fairface-age-image-detection/age-core.mjs";
import { AgeEngine, createCamGuard, wireDropZone, YunetStageClient } from "../models/fairface-age-image-detection/age.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/fairface-age-image-detection");

// Exact NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

const close = (a, b, eps = 1e-6) => Math.abs(a - b) < eps;

test("model metadata, live id2label order, bracket parsing, and ledgered presets", () => {
  assert.equal(SLUG, "fairface-age-image-detection");
  assert.equal(UPSTREAM_MODEL, "dima806/fairface_age_image_detection");
  assert.equal(ONNX_REPO, "onnx-community/fairface_age_image_detection-ONNX");
  assert.equal(TASK, "image-classification");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(Q8_BYTES, 87339068);
  assert.equal(Q8_SIZE_MB, Number((Q8_BYTES / 1e6).toFixed(2)));
  assert.equal(YUNET_MODEL_ID, "opencv/face_detection_yunet");
  assert.deepEqual(ID2LABEL, ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "more than 70"]);
  assert.equal(NUM_BRACKETS, 9);
  assert.deepEqual(BRACKETS.map((b) => b.label), ID2LABEL);
  assert.deepEqual(parseBracketLabel("20-29"), { label: "20-29", lo: 20, hi: 30, mid: 25, open: false });
  assert.deepEqual(parseBracketLabel("0-2"), { label: "0-2", lo: 0, hi: 3, mid: 1.5, open: false });
  assert.deepEqual(parseBracketLabel("more than 70"), { label: "more than 70", lo: 70, hi: 85, mid: 77.5, open: true });
  assert.equal(parseBracketLabel("adult"), null);
  assert.equal(parseBracketLabel("30-20"), null);

  const ledger = JSON.parse(fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"));
  for (const p of [...PRESET_IMAGES, ...GROUP_PRESETS]) {
    assert.ok(fs.existsSync(path.join(ROOT, p.repoPath)), `${p.repoPath} must exist`);
    const entry = ledger.entries.find((e) => e.paths.includes(p.repoPath));
    assert.ok(entry, `${p.repoPath} must be recorded in image-provenance/ledger.json`);
    assert.equal(entry.rightsCleared, true, `${p.repoPath} must be rightsCleared`);
    assert.ok(p.alt && p.credit && p.license);
    assert.doesNotMatch(p.alt, /\b\d{1,2}\s*(?:years?|yo)\b|\bage[d]?\b/i, "alt text must not assert an age");
  }
  for (const p of PRESET_IMAGES) {
    assert.ok(p.anchor.cx >= 0 && p.anchor.cx <= 1 && p.anchor.cy >= 0 && p.anchor.cy <= 1 && p.anchor.faceH > 0);
  }
  assert.equal(findPreset("faces-crowd").label, "8-portrait montage");
  assert.equal(findPreset("nope"), null);
});

test("orderDistribution re-orders by age, renormalises, and reports NaN / unknown / missing labels", () => {
  const shuffled = [
    { label: "more than 70", score: 0.05 },
    { label: "20-29", score: 0.4 },
    { label: "0-2", score: 0.05 },
    { label: "30-39", score: 0.3 },
    { label: "3-9", score: 0.05 },
    { label: "10-19", score: 0.05 },
    { label: "40-49", score: 0.05 },
    { label: "50-59", score: 0.025 },
    { label: "60-69", score: 0.025 },
  ];
  const d = orderDistribution(shuffled);
  assert.equal(d.complete, true);
  assert.equal(d.covered, 9);
  assert.deepEqual(d.brackets.map((b) => b.label), ID2LABEL);
  assert.ok(close(d.probs[3], 0.4));
  assert.ok(close(d.probs.reduce((a, b) => a + b, 0), 1));

  const partial = orderDistribution([
    { label: "20-29", score: 0.6 },
    { label: "30-39", score: 0.2 },
    { label: "bogus", score: 0.1 },
    { label: "40-49", score: Number.NaN },
  ]);
  assert.equal(partial.complete, false);
  assert.equal(partial.nanCount, 1);
  assert.deepEqual(partial.unknownLabels, ["bogus"]);
  assert.ok(close(partial.probs[3], 0.75));
  assert.ok(close(partial.probs[4], 0.25));
  assert.equal(partial.probs[0], 0);

  const empty = orderDistribution([]);
  assert.equal(empty.rawSum, 0);
  assert.equal(computeAgeStats(empty.probs).valid, false);
});

test("computeAgeStats: expected midpoint, 80% interval, Shannon entropy, top-3, flags", () => {
  const oneHot = new Array(9).fill(0);
  oneHot[3] = 1;
  const s1 = computeAgeStats(oneHot);
  assert.equal(s1.valid, true);
  assert.equal(s1.expectedAge, 25);
  assert.equal(s1.entropyBits, 0);
  assert.equal(s1.normEntropy, 0);
  assert.equal(s1.uncertainty, "low");
  assert.equal(s1.flagged, false);
  assert.equal(s1.top1.label, "20-29");
  assert.ok(close(s1.interval80.lo, 21) && close(s1.interval80.hi, 29));
  assert.ok(close(s1.median, 25));

  const uniform = new Array(9).fill(1 / 9);
  const s2 = computeAgeStats(uniform);
  assert.ok(close(s2.entropyBits, Math.log2(9)));
  assert.ok(close(s2.normEntropy, 1));
  assert.equal(s2.uncertainty, "high");
  assert.equal(s2.flagged, true);

  const split = [0, 0, 0, 0.5, 0.5, 0, 0, 0, 0];
  const s3 = computeAgeStats(split);
  assert.equal(s3.expectedAge, 30);
  assert.ok(close(s3.entropyBits, 1));
  assert.equal(s3.margin, 0);
  assert.equal(s3.top.length, 3);
  assert.ok(close(s3.adjacentMass, 1));
  assert.ok(close(shannonEntropyBits(split), 1));
  assert.ok(close(quantileAge(split, 0.5), 30));
  assert.equal(quantileAge(new Array(9).fill(0), 0.5), null);

  assert.equal(classifyUncertainty(0.2, 0.9), "low");
  assert.equal(classifyUncertainty(0.5, 0.6), "moderate");
  assert.equal(classifyUncertainty(0.3, 0.2), "high");
  assert.equal(classifyUncertainty(0.8, 0.6), "high");
});

test("distributionShift / JS divergence, framing crops + sensitivity, and YuNet face-box expansion", () => {
  const a = [0, 0, 0, 1, 0, 0, 0, 0, 0];
  const b = [0, 0, 0, 0, 0, 0, 1, 0, 0];
  assert.ok(close(jsDivergenceBits(a, a), 0));
  assert.ok(close(jsDivergenceBits(a, b), 1));
  const sh = distributionShift(a, b);
  assert.equal(sh.expectedDelta, 30);
  assert.equal(sh.top1Changed, true);
  assert.equal(sh.from, "20-29");
  assert.equal(sh.to, "50-59");
  assert.ok(close(sh.totalVariation, 1));

  const crops = computeFramingCrops(1000, 722, { cx: 0.8, cy: 0.11, faceH: 0.16 });
  assert.deepEqual(crops.full, { x: 0, y: 0, w: 1000, h: 722 });
  for (const id of ["medium", "tight"]) {
    const c = crops[id];
    assert.equal(c.w, c.h, `${id} must be square`);
    assert.ok(c.x >= 0 && c.y >= 0 && c.x + c.w <= 1000 && c.y + c.h <= 722, `${id} must stay inside the image`);
  }
  assert.ok(crops.tight.w < crops.medium.w);
  assert.throws(() => computeFramingCrops(0, 0, {}), /invalid dimensions/);

  const sens = framingSensitivity({ full: b, medium: a, tight: a });
  assert.equal(sens.valid, true);
  assert.equal(sens.spread, 30);
  assert.equal(sens.top1Agree, false);
  assert.equal(sens.pairs.length, 3);
  assert.equal(framingSensitivity({ full: a }).valid, false);

  const box = expandFaceBox({ x: 100, y: 50, w: 40, h: 60 }, 640, 480, 1.5);
  assert.equal(box.w, 90);
  assert.equal(box.h, 90);
  assert.equal(box.x, 75);
  assert.equal(box.y, 35);
  const edge = expandFaceBox({ x: 0, y: 0, w: 50, h: 50 }, 200, 100, 3);
  assert.deepEqual(edge, { x: 0, y: 0, w: 100, h: 100 });
  assert.equal(expandFaceBox({ x: 0, y: 0, w: 5, h: 5 }, 0, 0), null);
});

test("perturbation filters are real canvas filter strings and the timeline flags entropy spikes", () => {
  assert.equal(buildCanvasFilter({}), "none");
  assert.equal(isCleanPerturbation({ brightness: 100, contrast: 100, blur: 0, grayscale: 0 }), true);
  assert.equal(
    buildCanvasFilter({ brightness: 45, contrast: 85, blur: 4, grayscale: 100 }),
    "brightness(45%) contrast(85%) blur(4px) grayscale(100%)",
  );
  assert.deepEqual(normalizePerturbation({ brightness: 999, contrast: -5, blur: 3.3, grayscale: 250 }), {
    brightness: 200,
    contrast: 20,
    blur: 3.5,
    grayscale: 100,
  });
  assert.equal(PERTURBATION_PRESETS[0].id, "clean");
  assert.equal(buildCanvasFilter(PERTURBATION_PRESETS[0].values), "none");
  for (const p of PERTURBATION_PRESETS.slice(1)) assert.notEqual(buildCanvasFilter(p.values), "none");

  const tl = summarizeTimeline([
    { entropyBits: 1.0, expectedAge: 30, top1: "20-29" },
    { entropyBits: 1.1, expectedAge: 31, top1: "20-29" },
    { entropyBits: 2.4, expectedAge: 40, top1: "30-39" },
    { entropyBits: 1.0, expectedAge: 29, top1: "20-29" },
  ]);
  assert.equal(tl.count, 4);
  assert.equal(tl.spikes, 1);
  assert.equal(tl.top1Switches, 2);
  assert.equal(tl.ageRange, 11);
  assert.equal(summarizeTimeline([]).count, 0);
});

test("batch aggregation (soft vs hard), formula-safe CSV rows, and Apache-2.0 JSON export", () => {
  const items = [
    { name: "a.jpg", source: "upload", probs: [0, 0, 0, 0.5, 0.5, 0, 0, 0, 0], ms: 500 },
    { name: "b.jpg", source: "upload", probs: [0, 0, 0, 1, 0, 0, 0, 0, 0], ms: 480 },
    { name: "broken", probs: null },
  ];
  const agg = aggregateBatch(items);
  assert.equal(agg.count, 2);
  assert.equal(agg.failed, 1);
  assert.ok(close(agg.softProbs[3], 0.75));
  assert.ok(close(agg.softProbs[4], 0.25));
  assert.deepEqual(agg.hardCounts, [0, 0, 0, 2, 0, 0, 0, 0, 0]);
  assert.ok(close(agg.softVsHardTv, 0.25));
  assert.equal(agg.meanExpectedAge, 27.5);

  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell(" +cmd"), "' +cmd");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');
  assert.equal(formatExportCsv([{ photo: "=x", n: 2 }], ["photo", "n"]), "photo,n\r\n'=x,2\r\n");

  const rows = buildBatchCsvRows([{ name: "=evil.jpg", source: "upload", probs: items[1].probs, ms: 480.4 }, items[2]]);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].top1, "20-29");
  assert.equal(rows[0].expected_age, 25);
  assert.equal(rows[0].flagged, "no");
  assert.equal(rows[0]["p_more_than_70"], 0);
  assert.equal(rows[0].ms, 480);
  assert.deepEqual(Object.keys(rows[0]).sort(), [...BATCH_CSV_COLUMNS].sort());
  const csv = formatExportCsv(rows, BATCH_CSV_COLUMNS);
  assert.match(csv.split("\r\n")[1], /^'=evil\.jpg,upload,20-29,/);

  const json = JSON.parse(formatExportJson({ photos: rows }));
  assert.equal(json.model, "fairface-age-image-detection");
  assert.equal(json.upstreamModel, "dima806/fairface_age_image_detection");
  assert.equal(json.onnxRepo, "onnx-community/fairface_age_image_detection-ONNX");
  assert.equal(json.license, "Apache-2.0");
  assert.match(json.responsibleUse, /never use for age-gating/);
  assert.equal(json.labels.length, 9);
});

test("0×0 guard, bounded dims, and alpha white-flatten", () => {
  assert.equal(validateImageDimensions(0, 0).ok, false);
  assert.equal(validateImageDimensions(Number.NaN, 4).ok, false);
  assert.equal(validateImageDimensions(640, 480).ok, true);
  assert.deepEqual(computeBoundedDimensions(1600, 800, 400), { width: 400, height: 200, scale: 0.25 });
  const rgb = flattenRgbaToWhiteRgb(new Uint8ClampedArray([0, 0, 0, 0, 255, 0, 0, 255]), 2, 1);
  assert.deepEqual(Array.from(rgb), [255, 255, 255, 255, 0, 0]);
  assert.throws(() => flattenRgbaToWhiteRgb(new Uint8ClampedArray(3), 2, 1), /too short/);
  assert.throws(() => flattenRgbaToWhiteRgb(new Uint8ClampedArray(4), 0, 1), /invalid dimensions/);
});

test("createCamGuard aborts stale getUserMedia via _startGen, catches play() failure, and stops tracks on pagehide", async () => {
  const listeners = new Map();
  const fakeWin = {
    addEventListener(type, fn) { listeners.set(type, fn); },
    removeEventListener(type) { listeners.delete(type); },
    fire(type) { listeners.get(type)?.(); },
  };
  let resolveFirst;
  let callCount = 0;
  const stoppedTracks = [];
  const makeStream = (id) => {
    let stopped = false;
    return { id, getTracks: () => [{ stop() { if (!stopped) { stopped = true; stoppedTracks.push(id); } } }] };
  };
  const guard = createCamGuard({
    win: fakeWin,
    getUserMedia: () => {
      callCount += 1;
      const sid = `stream-${callCount}`;
      if (callCount === 1) return new Promise((r) => { resolveFirst = () => r(makeStream(sid)); });
      return Promise.resolve(makeStream(sid));
    },
  });
  const fakeVideo = { srcObject: null, pause() {}, async play() {} };
  const p1 = guard.start(fakeVideo);
  guard.stop();
  resolveFirst();
  const r1 = await p1;
  assert.equal(r1.aborted, true);
  assert.deepEqual(stoppedTracks, ["stream-1"]);
  assert.equal(fakeVideo.srcObject, null);

  const r2 = await guard.start(fakeVideo);
  assert.equal(r2.aborted, false);
  assert.equal(guard.isActive, true);
  fakeWin.fire("pagehide");
  assert.equal(guard.isActive, false);
  assert.deepEqual(stoppedTracks, ["stream-1", "stream-2"]);

  const failingVideo = { srcObject: null, pause() {}, async play() { throw new Error("NotAllowedError: blocked"); } };
  await assert.rejects(guard.start(failingVideo), /NotAllowedError/);
  assert.equal(guard.isActive, false);
  assert.equal(failingVideo.srcObject, null);
  assert.equal(stoppedTracks.length, 3);
  guard.destroy();
  assert.equal(listeners.has("pagehide"), false);

  const noCam = createCamGuard({ getUserMedia: null, win: null });
  await assert.rejects(noCam.start(null), /unavailable/);
});

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() { return terminated; },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg, transfer) { posted.push({ msg, transfer }); },
    terminate() { terminated = true; },
    emit(type, payload) { for (const fn of listeners.get(type) || []) fn(payload); },
  };
}

test("AgeEngine: coalesced load, crash teardown + Retry, FIFO classify with cloned buffers, err.isDisposed dispose", async () => {
  const spawned = [];
  const engine = new AgeEngine({ workerFactory: () => { const w = createFakeWorker(); spawned.push(w); return w; } });

  const l1 = engine.load(null);
  const l2 = engine.load(null);
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "load").length, 1);
  spawned[0].emit("message", { data: { type: "error", id: null, message: "ONNX fetch 503" } });
  await assert.rejects(l1, /ONNX fetch 503/);
  await assert.rejects(l2, /ONNX fetch 503/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.worker, null);

  const retry = engine.load(null);
  assert.equal(spawned.length, 2);
  const loadId = spawned[1].posted[0].msg.loadId;
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 87.34, loadId } });
  const info = await retry;
  assert.equal(info.sizeMB, 87.34);
  assert.equal(info.dtype, "q8");

  await assert.rejects(engine.classify({ rgba: new Uint8ClampedArray(4), width: 0, height: 0 }), /invalid dimensions/);
  await assert.rejects(engine.classify({ rgba: new Uint8ClampedArray(3), width: 1, height: 1 }), /RGBA/);

  const caller = new Uint8ClampedArray([1, 2, 3, 255, 4, 5, 6, 255]);
  const c1 = engine.classify({ rgba: caller, width: 2, height: 1 });
  const c2 = engine.classify({ rgba: caller, width: 2, height: 1 });
  const sent = spawned[1].posted.filter((x) => x.msg.type === "classify");
  assert.equal(sent.length, 1, "second classify must wait (strict FIFO)");
  assert.notEqual(sent[0].msg.rgba.buffer, caller.buffer, "caller buffer must be cloned before transfer");
  assert.equal(sent[0].transfer[0], sent[0].msg.rgba.buffer);
  spawned[1].emit("message", {
    data: {
      type: "result",
      id: sent[0].msg.id,
      ms: 486,
      nanCount: 0,
      scores: [
        { label: "30-39", score: 0.2313 },
        { label: "20-29", score: 0.4121 },
        { label: "10-19", score: 0.1003 },
      ],
    },
  });
  const r1 = await c1;
  assert.equal(r1.stats.top1.label, "20-29");
  assert.equal(r1.dist.complete, false);
  assert.equal(r1.probs.length, 9);
  assert.equal(r1.ms, 486);
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "classify").length, 2);

  engine.dispose("Manual release");
  await assert.rejects(c2, (err) => err?.isDisposed === true && /Manual release/.test(err.message));
  assert.equal(spawned[1].terminated, true);
  assert.ok(spawned[1].posted.some((x) => x.msg.type === "dispose"));
  assert.equal(engine.worker, null);

  const l3 = engine.load(null);
  spawned[2].emit("messageerror", {});
  await assert.rejects(l3, /unreadable message/);
  assert.equal(spawned[2].terminated, true);
});

test("YunetStageClient reuses the YuNet worker protocol with FIFO detect and err.isDisposed dispose", async () => {
  const spawned = [];
  const urls = [];
  const client = new YunetStageClient({
    workerFactory: (url) => { urls.push(String(url)); const w = createFakeWorker(); spawned.push(w); return w; },
  });
  const lp = client.load(null);
  assert.match(urls[0], /yunet-face-detection\/worker\.js$/);
  spawned[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "fp32", sizeMB: 0.23 } });
  assert.equal((await lp).sizeMB, 0.23);

  const prep = { rgba: new Uint8ClampedArray(2 * 2 * 4), scaledW: 2, scaledH: 2, padW: 640, padH: 640, origW: 4, origH: 4, scaleX: 0.5, scaleY: 0.5 };
  const d1 = client.detect(prep, { scoreThreshold: 0.7 });
  const d2 = client.detect(prep);
  const sent = spawned[0].posted.filter((x) => x.msg.type === "detect");
  assert.equal(sent.length, 1);
  assert.equal(sent[0].msg.scoreThreshold, 0.7);
  assert.notEqual(sent[0].msg.rgba.buffer, prep.rgba.buffer);
  spawned[0].emit("message", { data: { type: "result", id: sent[0].msg.id, faces: [{ score: 0.9, box: { x: 1, y: 1, w: 2, h: 2 } }], ms: 35 } });
  const res = await d1;
  assert.equal(res.faces.length, 1);
  client.dispose("Stage 1 released");
  await assert.rejects(d2, (err) => err?.isDisposed === true && /Stage 1 released/.test(err.message));
  assert.equal(spawned[0].terminated, true);
});

test("all 5 routes, worker, client, and manifests satisfy static invariants and schemas", () => {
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
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), [], "no new unledgered raster/media files");
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  for (const f of allFiles) {
    const rel = path.relative(ROOT, f);
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /@huggingface\/transformers@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/, `currency trap in ${rel}`);
    assert.doesNotMatch(src, /onnxruntime-web@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/, `currency trap in ${rel}`);
    if (/\.(html|js|mjs|css)$/.test(f)) {
      assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
      assert.doesNotMatch(src, /var\(--(?:ok|err)\)/, `${rel} must use --good/--bad, never --ok/--err`);
    }
    if (/\.(js|mjs|css)$/.test(f)) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} must contain zero raw hex colours`);
    }
    if (/\.(html|js|mjs)$/.test(f)) {
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        assert.doesNotMatch(src, re, `Non-literal stage pattern ${re} in ${rel}`);
      }
    }
  }

  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "age.js"), "utf8");
  assert.match(clientSrc, /new URL\("\.\.\/yunet-face-detection\/worker\.js",\s*import\.meta\.url\)/);
  assert.match(clientSrc, /_startGen/);
  assert.match(clientSrc, /pagehide/);
  assert.match(clientSrc, /err\.isDisposed = true/);

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /@huggingface\/transformers@/, "worker.js must use the shared pin");
  assert.match(workerSrc, /pipeline\("image-classification", "onnx-community\/fairface_age_image_detection-ONNX"/);
  assert.match(workerSrc, /device: "wasm",\s*dtype: "q8"/);
  assert.match(workerSrc, /\{ top_k: null \}/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0;/);
  assert.match(workerSrc, /let disposeEpoch = 0;/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /validateImageDimensions\(width, height\)/);
  assert.match(workerSrc, /flattenRgbaToWhiteRgb\(rgba/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;\s*await enqueueOp\(\(\) => classifyImage\(data, reqDisposeEpoch\)\)/);
  assert.match(workerSrc, /async function disposeLoaded\(\) \{\s*loadingPromise = null;\s*await releaseCurrentPipe\(\);\s*\}/);
  assert.equal([...workerSrc.matchAll(/disposeEpoch \+= 1;/g)].length, 1, "disposeEpoch bumped only once synchronously on dispose receipt");

  const routes = ["", "basics/", "practical/", "wild/", "multi-model/"];
  const fileLines = new Map();
  const linesOf = (abs) => {
    if (!fileLines.has(abs)) fileLines.set(abs, fs.readFileSync(abs, "utf8").split("\n"));
    return fileLines.get(abs);
  };

  for (const r of routes) {
    const rel = `models/fairface-age-image-detection/${r}index.html`;
    const abs = path.join(ROOT, rel);
    const html = fs.readFileSync(abs, "utf8");
    assert.ok(html.includes(`rel="canonical" href="https://webai.show/models/fairface-age-image-detection/${r}"`), `${rel} canonical`);
    assert.match(html, /<nav class="crumbs"/, `${rel} .crumbs`);
    assert.match(html, /<main[\s>]/, `${rel} <main>`);
    assert.match(html, /class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.equal([...html.matchAll(/class="ladder-nav"[\s\S]*?<\/nav>/g)][0][0].match(/<a /g).length, 5, `${rel} ladder has 5 rungs`);
    assert.match(html, /createModelLoader\(/, `${rel} shared createModelLoader`);
    assert.match(html, /modelId:\s*"onnx-community\/fairface_age_image_detection-ONNX"/, `${rel} literal modelId`);
    assert.match(html, /label:\s*"/, `${rel} explicit loader label`);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /age\.css/);
    assert.equal([...html.matchAll(/<script[^>]+public\/image-credit\.js/g)].length, 1, `${rel} image-credit.js once`);
    assert.match(html, /Apache-2\.0/);
    assert.match(html, /min-block-size:\s*44px/);
    assert.match(html, /min-inline-size:\s*44px/);
    assert.match(html, /<input id="file-input" type="file" accept="image\/\*"/, `${rel} file input`);
    assert.match(html, /input\[type="file"\][\s\S]*?inset:\s*0/, `${rel} full-hitbox file input`);
    assert.match(html, /:focus-within[\s\S]*?:has\(input:focus-visible\)/, `${rel} file-input focus ring`);
    assert.match(html, /wireDropZone\(/, `${rel} drag-and-drop`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} .status.err`);
    assert.match(html, /err\?\.isDisposed/, `${rel} suppresses disposed errors on Release`);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /let imgSeq = 0/);
    assert.match(html, /class="ff-ethics"/, `${rel} responsible-use note`);
    assert.match(html, /age-gat/i, `${rel} must warn against age-gating`);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> zero raw hex`);
    }

    const matches = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(matches.length >= 3, `${rel} needs ≥3 Show the code panels`);
    const panels = [...html.matchAll(/<details class="show-code"[^>]*>([\s\S]*?)<\/details>/g)];
    assert.equal(panels.length, matches.length);
    const summaries = panels.map((p) => (p[1].match(/<summary>([\s\S]*?)<\/summary>/) || [])[1]?.trim());
    for (const s of summaries) assert.ok(s && /^Show the code — /.test(s), `${rel} descriptive <summary>`);
    assert.equal(new Set(summaries).size, summaries.length, `${rel} distinct summaries`);
    matches.forEach((m, i) => {
      const lines = linesOf(path.resolve(path.dirname(abs), m[1]));
      const start = Number(m[2]);
      const end = Number(m[3]);
      const fn = summaries[i].match(/: (\w+)\(\)/)[1];
      assert.match(lines[start - 1], new RegExp(`^(?:export\\s+)?(?:async\\s+)?function\\s+${fn}\\(`), `${rel} ${m[1]}:${start} must start ${fn}()`);
      assert.equal(lines[end - 1], "}", `${rel} ${m[1]}:${end} must close ${fn}()`);
      for (let k = start; k < end - 1; k++) assert.notEqual(lines[k], "}", `${rel} ${fn}() range must be exactly one function`);
    });
  }

  const indexHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(indexHtml, /async function adoptImage\([\s\S]*?runSeq \+= 1;\s*busy = false;/);

  const multi = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.equal([...multi.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multi, /modelId:\s*"opencv\/face_detection_yunet"/);
  assert.match(multi, /label:\s*"Stage 1 · OpenCV YuNet face detector"/);
  assert.match(multi, /label:\s*"Stage 2 · FairFace Age Classifier \(ViT\)"/);
  assert.match(multi, /<div data-model-pack><\/div>\s*<div class="ff-stage-cards">/, "pack mount above clean stage cards");
  assert.match(multi, /<\/div>\s*<p id="det-err" class="status"[^>]*hidden><\/p>\s*<p id="age-err" class="status"/, "stage errors outside cards");
  assert.match(multi, /function clearStage2\(\)/);
  assert.match(multi, /let s1Busy = false;\s*let s2Busy = false;\s*const isBusy = \(\) => s1Busy \|\| s2Busy;/);
  assert.match(multi, /await yieldToMain\(\);\s*if \(myAge !== ageSeq \|\| myDet !== detSeq \|\| !s2Ready\) return;/);
  assert.match(multi, /detSeq/);
  assert.match(multi, /ageSeq/);

  const wild = fs.readFileSync(path.join(MODEL_DIR, "wild/index.html"), "utf8");
  assert.match(wild, /let camInFlight = false;/);
  assert.match(wild, /let camStarting = false;/);
  assert.match(wild, /const camBusy = camRunning \|\| camStarting;/);
  assert.match(wild, /async function handleFiles\(files\) \{\s*const file = files\[0\];\s*if \(!file\) return;\s*stopCam\(\);/, "upload stops the webcam");
  assert.match(wild, /ctx\.filter = buildCanvasFilter\(values\)/);
  assert.match(wild, /await yieldToMain\(\);\s*if \(mySeq !== runSeq \|\| !modelReady\) return;/);

  const practical = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practical, /type="file" accept="image\/\*" multiple/);
  assert.match(practical, /lastSnapshot = \{ items, agg, rows: buildBatchCsvRows\(items\)/, "export aligned to rendered snapshot");
  assert.match(practical, /formatExportCsv\(lastSnapshot\.rows, BATCH_CSV_COLUMNS\)/);
  assert.match(practical, /const img = await loadImageElement\(it\.src\);\s*if \(mySeq !== runSeq \|\| !modelReady\) return;/);
  assert.match(practical, /await yieldToMain\(\);\s*if \(mySeq !== runSeq \|\| !modelReady\) return;/);

  const basics = fs.readFileSync(path.join(MODEL_DIR, "basics/index.html"), "utf8");
  assert.match(basics, /computeFramingCrops\(/);
  assert.match(basics, /framingSensitivity\(/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  assert.equal(conf.id, "fairface-age-image-detection");
  assert.equal(conf.identity.hfId, "dima806/fairface_age_image_detection");

  const q = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
  assert.ok(q.guidanceConsulted.length >= 3, "guidanceConsulted recorded");
  for (const fg of q.followUpGoals || []) {
    assert.equal(typeof fg.goal, "string");
    assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind));
    assert.ok(["low", "medium", "high"].includes(fg.priority));
  }
});

test("wireDropZone handles dropped images, rejects non-images via onReject, and ignores drops while disabled", () => {
  const makeTarget = () => {
    const map = new Map();
    return {
      classList: {
        set: new Set(),
        add(c) { this.set.add(c); },
        remove(c) { this.set.delete(c); },
        has(c) { return this.set.has(c); },
      },
      addEventListener(type, fn) { map.set(type, fn); },
      removeEventListener(type) { map.delete(type); },
      fire(type, evt) { map.get(type)?.(evt); },
    };
  };
  const zone = makeTarget();
  const input = { ...makeTarget(), disabled: false, multiple: false, files: [], value: "" };
  const accepted = [];
  const rejected = [];
  const off = wireDropZone(zone, input, (files) => accepted.push(files), {
    onReject: (msg) => rejected.push(msg),
  });

  zone.fire("drop", {
    preventDefault() {},
    dataTransfer: { files: [{ name: "notes.txt", type: "text/plain" }] },
  });
  assert.equal(accepted.length, 0);
  assert.match(rejected[0], /Unsupported file type "text\/plain"/);

  zone.fire("drop", {
    preventDefault() {},
    dataTransfer: { files: [{ name: "a.jpg", type: "image/jpeg" }, { name: "b.jpg", type: "image/jpeg" }] },
  });
  assert.equal(accepted.length, 1);
  assert.equal(accepted[0].length, 1);

  input.disabled = true;
  zone.fire("drop", {
    preventDefault() {},
    dataTransfer: { files: [{ name: "c.jpg", type: "image/jpeg" }] },
  });
  assert.equal(accepted.length, 1, "disabled drop zone ignores files");
  off();
});
