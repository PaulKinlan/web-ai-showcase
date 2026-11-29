// Unit, ADE20K class/category/histogram, resolution/threshold ablation, batch inventory,
// robustness probe agreement/IoU retention, B2-vs-B0 pixel IoU + tiny-object gain, cam-guard,
// worker lifecycle, drop/paste wiring, conformance hash parity, and static-invariant (including
// vm.Script-balanced show-code data-lines) tests for models/segformer-b2-finetuned-ade-512-512/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  ADE20K_LABELS,
  ade20kIdForLabel,
  aggregateBatchInventory,
  buildProbeFilter,
  categoryForLabel,
  colorForAdeClass,
  COMBINED_SIZE_MB,
  compareAdeLabelMaps,
  computeBoundedDimensions,
  decodeWorkerOverlayToAdeMap,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  filterClasses,
  flattenRgbaToWhiteRgb,
  formatBatchMarkdown,
  formatClassesCsv,
  formatComparisonJson,
  formatInventoryCsv,
  formatSegmentationJson,
  HIERARCHICAL_STAGES,
  INPUT_SIZE,
  LICENSE,
  MIT_B2_DECODER_DIM,
  MIT_B2_DEPTHS,
  MIT_B2_HIDDEN_SIZES,
  normalizeAdeLabelMap,
  normalizeClasses,
  normalizeLabel,
  NUM_CLASSES,
  ONNX_FILE,
  ONNX_REPO,
  PAPER_BENCHMARKS,
  SAMPLE_PHOTOS,
  SIZE_BYTES,
  SIZE_MB,
  SLUG,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM,
  summarizeBatchQueue,
  summarizeCategoryBreakdown,
  summarizePixelHistogram,
  TASK,
  thresholdCoverageSweep,
  UPSTREAM_MODEL,
  validateImageDimensions,
  WILD_DEGRADATION_PROBES,
} from "../models/segformer-b2-finetuned-ade-512-512/segformer-b2-core.mjs";
import {
  createCamGuard,
  SegformerB0StageClient,
  SegformerB2Engine,
  wireDropZone,
  wirePasteImage,
} from "../models/segformer-b2-finetuned-ade-512-512/segformer-b2-client.js";
import { deriveSuite, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/segformer-b2-finetuned-ade-512-512");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

const close = (a, b, eps = 1e-6) => Math.abs(a - b) < eps;

test("grounded metadata, MiT-B2 stages, paper benchmarks, 150 ADE20K labels, and zero-person ledgered samples", () => {
  assert.equal(SLUG, "segformer-b2-finetuned-ade-512-512");
  assert.equal(UPSTREAM_MODEL, "nvidia/segformer-b2-finetuned-ade-512-512");
  assert.equal(ONNX_REPO, "Xenova/segformer-b2-finetuned-ade-512-512");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(TASK, "image-segmentation");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(LICENSE, "other");
  assert.equal(SIZE_BYTES, 28_939_869);
  assert.equal(SIZE_MB, 28.94);
  assert.equal(INPUT_SIZE, 512);
  assert.deepEqual(MIT_B2_DEPTHS, [3, 4, 6, 3]);
  assert.deepEqual(MIT_B2_HIDDEN_SIZES, [64, 128, 320, 512]);
  assert.equal(MIT_B2_DECODER_DIM, 768);
  assert.equal(HIERARCHICAL_STAGES.length, 4);
  assert.equal(PAPER_BENCHMARKS.length, 2);
  assert.equal(PAPER_BENCHMARKS.find((b) => b.id === "b2")?.mIoUSS, 46.5);
  assert.equal(STAGE2_UPSTREAM, "nvidia/segformer-b0-finetuned-ade-512-512");
  assert.equal(STAGE2_REPO, "Xenova/segformer-b0-finetuned-ade-512-512");
  assert.equal(STAGE2_SIZE_MB, 4.42);
  assert.ok(close(COMBINED_SIZE_MB, 33.36));

  assert.equal(NUM_CLASSES, 150);
  assert.equal(ADE20K_LABELS.length, 150);
  assert.equal(normalizeLabel("bed "), "bed");
  assert.equal(ade20kIdForLabel("bed "), 7);
  assert.equal(ade20kIdForLabel("sky"), 2);
  assert.equal(categoryForLabel("sky"), "nature");
  assert.equal(categoryForLabel("bed"), "furniture");
  assert.equal(categoryForLabel("bicycle"), "mobility");
  assert.equal(colorForAdeClass(2).length, 3);

  const ledger = JSON.parse(
    fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"),
  );
  for (const s of SAMPLE_PHOTOS) {
    assert.ok(fs.existsSync(path.join(ROOT, s.path)), `${s.path} must exist on disk`);
    const entry = ledger.entries.find((e) => e.paths.includes(s.path));
    assert.ok(entry, `${s.path} must be in image-provenance/ledger.json`);
    assert.equal(entry.rightsCleared, true, `${s.path} must be rightsCleared`);
    assert.equal(entry.depictsPeople, false, `${s.path} must be zero-person (depictsPeople=false)`);
    assert.equal(
      s.creator,
      entry.provenance.creator,
      `${s.path} creator must match image-provenance/ledger.json verbatim`,
    );
    assert.equal(
      s.license,
      entry.provenance.license,
      `${s.path} license must match image-provenance/ledger.json verbatim`,
    );
    assert.ok(s.alt && s.creator && s.license);
  }
});

test("pixel prep, class filtering, category breakdown, histogram, threshold sweep, and B2-vs-B0 IoU", () => {
  assert.equal(validateImageDimensions(0, 100).ok, false);
  assert.equal(validateImageDimensions(640, 480).ok, true);
  assert.deepEqual(computeBoundedDimensions(1536, 768, 768), {
    width: 768,
    height: 384,
    scale: 0.5,
  });
  const rgb = flattenRgbaToWhiteRgb(new Uint8ClampedArray([0, 0, 0, 0, 10, 20, 30, 255]), 2, 1);
  assert.deepEqual([...rgb], [255, 255, 255, 10, 20, 30]);
  assert.equal(
    buildProbeFilter({ blurPx: 3.5, brightnessPct: 42, contrastPct: 92 }),
    "brightness(42%) contrast(92%) blur(3.5px)",
  );
  assert.equal(WILD_DEGRADATION_PROBES.length, 7);

  const classes = normalizeClasses(
    [
      { label: "wall", pixels: 600 },
      { label: "bed ", pixels: 300 },
      { label: "lamp", pixels: 10 },
      { label: "sky", pixels: 90 },
    ],
    1000,
  );
  assert.equal(classes.length, 4);
  assert.equal(classes[0].label, "wall");
  assert.equal(classes[1].label, "bed");
  assert.equal(classes[3].tier, "small");

  const filtered = filterClasses(classes, {
    minCoveragePct: 5,
    categories: new Set(["furniture"]),
  });
  assert.equal(filtered.length, 1);
  assert.equal(filtered[0].label, "bed");

  const cats = summarizeCategoryBreakdown(classes);
  assert.equal(cats[0].category, "architecture");
  assert.ok(close(cats[0].coverage, 0.6));

  const hist = summarizePixelHistogram(classes);
  assert.equal(hist.total, 4);
  assert.equal(hist.bins.find((b) => b.id === "dominant").count, 2);

  const sweep = thresholdCoverageSweep(classes, [0, 2, 10]);
  assert.equal(sweep[0].classCount, 4);
  assert.equal(sweep[1].classCount, 3);
  assert.equal(sweep[2].classCount, 2);

  // Decode Stage 2 RGBA overlay + compare against Stage 1 ADE20K label map
  const mapA = normalizeAdeLabelMap(new Uint8Array([0, 0, 2, 36]), 2, 2, 2, 2);
  const s2Overlay = new Uint8ClampedArray([
    10,
    20,
    30,
    255,
    10,
    20,
    30,
    255,
    40,
    50,
    60,
    255,
    10,
    20,
    30,
    255,
  ]);
  const s2Classes = [
    { label: "wall", r: 10, g: 20, b: 30, pixels: 3 },
    { label: "sky", r: 40, g: 50, b: 60, pixels: 1 },
  ];
  const mapB = decodeWorkerOverlayToAdeMap(s2Overlay, s2Classes, 2, 2, 2, 2);
  const cmp = compareAdeLabelMaps(mapA, mapB, 2, 2, { tinyThresholdPct: 30 });
  assert.ok(close(cmp.pixelAccuracy, 0.75));
  assert.equal(cmp.aOnlyCount, 1); // lamp (#36) only in A
  assert.equal(cmp.tinyCountA, 2); // sky & lamp each 25% < 30%
  assert.equal(cmp.tinyCountB, 1); // sky 25% < 30%
  assert.equal(cmp.tinyGain, 1);
});

test("batch queue inventory, target checklist, and OWASP-safe CSV / JSON / Markdown exports", () => {
  const queue = [
    {
      id: 1,
      name: "=SUM(A1:A2).jpg",
      width: 640,
      height: 480,
      status: "done",
      ms: 1400,
      classes: normalizeClasses(
        [{ label: "wall", pixels: 500 }, { label: "bed ", pixels: 300 }],
        1000,
      ),
    },
    {
      id: 2,
      name: "cancelled.jpg",
      width: 640,
      height: 480,
      status: "cancelled",
      ms: 0,
      classes: [],
    },
  ];
  const qsum = summarizeBatchQueue(queue);
  assert.equal(qsum.done, 1);
  assert.equal(qsum.cancelled, 1);
  assert.equal(qsum.meanMs, 1400);

  const inv = aggregateBatchInventory(queue, { minCoveragePct: 1, targets: ["wall", "sky"] });
  assert.equal(inv.doneCount, 1);
  assert.equal(inv.uniqueClasses, 2);
  assert.equal(inv.checklist.find((c) => c.label === "wall").found, true);
  assert.equal(inv.checklist.find((c) => c.label === "sky").found, false);

  const csv = formatClassesCsv(inv.perImage);
  assert.ok(csv.includes("'=SUM(A1:A2).jpg"));
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  const invCsv = formatInventoryCsv(inv);
  assert.ok(invCsv.includes("wall"));
  const json = JSON.parse(formatSegmentationJson(inv.perImage));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.model, ONNX_REPO);
  const md = formatBatchMarkdown(inv, qsum);
  assert.ok(md.includes(UPSTREAM_MODEL));
  const cmpJson = JSON.parse(formatComparisonJson({ image: "obj-room" }));
  assert.equal(cmpJson.upstreamModel, UPSTREAM_MODEL);
  assert.equal(cmpJson.stage2UpstreamModel, STAGE2_UPSTREAM);
});

test("createCamGuard aborts stale starts and cleans tracks on play error and pagehide", async () => {
  const listeners = new Map();
  const fakeWin = {
    addEventListener(t, fn) {
      listeners.set(t, fn);
    },
    removeEventListener(t) {
      listeners.delete(t);
    },
  };
  let stopped = 0;
  const makeStream = () => ({
    getTracks: () => [{
      stop: () => {
        stopped += 1;
      },
    }],
  });

  let resolveFirst;
  const cam = createCamGuard({
    win: fakeWin,
    getUserMedia: () =>
      new Promise((r) => {
        resolveFirst = () => r(makeStream());
      }),
  });
  const p = cam.start({ play: async () => {} });
  cam.stop();
  resolveFirst();
  assert.equal((await p).aborted, true);
  assert.equal(stopped, 1);

  const failCam = createCamGuard({ win: fakeWin, getUserMedia: async () => makeStream() });
  await assert.rejects(
    failCam.start({
      play: async () => {
        throw new Error("Autoplay blocked");
      },
    }),
    /Autoplay blocked/,
  );
  assert.equal(stopped, 2);

  const okCam = createCamGuard({ win: fakeWin, getUserMedia: async () => makeStream() });
  await okCam.start({ play: async () => {} });
  assert.equal(okCam.isActive, true);
  listeners.get("pagehide")();
  assert.equal(okCam.isActive, false);
  assert.equal(stopped, 3);
});

test("SegformerB2Engine & SegformerB0StageClient coalesce loads, enforce FIFO, and reject dispose with isDisposed", async () => {
  class FakeB2Worker {
    constructor() {
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
    }
    addEventListener(t, fn) {
      if (!this.listeners.has(t)) this.listeners.set(t, []);
      this.listeners.get(t).push(fn);
    }
    postMessage(msg) {
      this.posted.push(msg);
      if (msg.type === "load") {
        setTimeout(() => {
          this.emit("message", {
            data: { type: "ready", device: "wasm", dtype: "q8", loadId: msg.loadId },
          });
        }, 5);
      } else if (msg.type === "segment") {
        setTimeout(() => {
          const n = msg.width * msg.height;
          this.emit("message", {
            data: {
              type: "result",
              id: msg.id,
              width: msg.width,
              height: msg.height,
              overlay: new Uint8ClampedArray(n * 4).buffer,
              labelIds: new Uint8Array(n).fill(2).buffer,
              classes: [{ id: 2, label: "sky", r: 100, g: 150, b: 220, pixels: n, coverage: 1 }],
              nanCount: 0,
              ms: 111,
            },
          });
        }, 8);
      }
    }
    emit(t, evt) {
      for (const fn of this.listeners.get(t) || []) fn(evt);
    }
    terminate() {
      this.terminated = true;
    }
  }

  class FakeB0Worker {
    constructor() {
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
    }
    addEventListener(t, fn) {
      if (!this.listeners.has(t)) this.listeners.set(t, []);
      this.listeners.get(t).push(fn);
    }
    postMessage(msg) {
      this.posted.push(msg);
      if (msg.type === "load") {
        setTimeout(() => {
          this.emit("message", { data: { type: "ready", device: "wasm" } });
        }, 5);
      } else if (msg.type === "run") {
        setTimeout(() => {
          const overlay = new Uint8ClampedArray([
            20,
            40,
            60,
            255,
            20,
            40,
            60,
            255,
            20,
            40,
            60,
            255,
            20,
            40,
            60,
            255,
          ]);
          this.emit("message", {
            data: {
              type: "result",
              id: msg.id,
              width: 2,
              height: 2,
              overlay: overlay.buffer,
              classes: [{ label: "sky", r: 20, g: 40, b: 60, pixels: 4, coverage: 1 }],
              classCount: 1,
              ms: 42,
              device: "wasm",
            },
          });
        }, 8);
      }
    }
    emit(t, evt) {
      for (const fn of this.listeners.get(t) || []) fn(evt);
    }
    terminate() {
      this.terminated = true;
    }
  }

  let w1;
  const b2 = new SegformerB2Engine({
    workerFactory: () => {
      w1 = new FakeB2Worker();
      return w1;
    },
  });
  await Promise.all([b2.load(), b2.load()]);
  assert.equal(w1.posted.filter((m) => m.type === "load").length, 1);

  const rgb = new Uint8ClampedArray(2 * 2 * 3);
  const [a, b] = await Promise.all([
    b2.segment({ rgb, width: 2, height: 2 }),
    b2.segment({ rgb, width: 2, height: 2 }),
  ]);
  assert.equal(a.classes[0].label, "sky");
  assert.equal(b.ms, 111);

  const pending = b2.segment({ rgb, width: 2, height: 2 });
  b2.dispose("Release");
  await assert.rejects(pending, (err) => err?.isDisposed === true);
  assert.equal(w1.terminated, true);

  let w2;
  const b0 = new SegformerB0StageClient({
    workerFactory: () => {
      w2 = new FakeB0Worker();
      return w2;
    },
  });
  await b0.load();
  const b0Res = await b0.segment({ image: "data:image/jpeg;base64,AA==" });
  assert.equal(w2.posted[1].type, "run");
  assert.equal(b0Res.classes[0].label, "sky");
  assert.equal(b0Res.adeMap[0], 2);
  b0.dispose("done");
  assert.equal(w2.terminated, true);
});

test("wireDropZone & wirePasteImage handle lock rejection, capture cleanup, and defaultPrevented", () => {
  const zoneListeners = new Map();
  const inputListeners = new Map();
  const winListeners = new Map();
  const classes = new Set();
  const fakeWin = {
    addEventListener(t, fn, cap = false) {
      winListeners.set(`${t}:${Boolean(cap)}`, fn);
    },
    removeEventListener(t, _fn, cap = false) {
      winListeners.delete(`${t}:${Boolean(cap)}`);
    },
  };
  const zone = {
    classList: {
      add(c) {
        classes.add(c);
      },
      remove(c) {
        classes.delete(c);
      },
    },
    addEventListener(t, fn) {
      zoneListeners.set(t, fn);
    },
    removeEventListener(t) {
      zoneListeners.delete(t);
    },
  };
  const input = {
    disabled: false,
    multiple: false,
    files: [],
    value: "",
    addEventListener(t, fn) {
      inputListeners.set(t, fn);
    },
    removeEventListener(t) {
      inputListeners.delete(t);
    },
  };
  let locked = false;
  const got = [];
  const rej = [];
  const unwire = wireDropZone(zone, input, (f) => got.push(...f), {
    isLocked: () => locked,
    onReject: (msg, meta) => rej.push({ msg, ...meta }),
    win: fakeWin,
  });

  zoneListeners.get("dragover")({ preventDefault() {} });
  assert.equal(classes.has("is-drag"), true);
  winListeners.get("drop:true")({});
  assert.equal(classes.has("is-drag"), false);

  let stopped = false;
  zoneListeners.get("drop")({
    preventDefault() {},
    stopPropagation() {
      stopped = true;
    },
    dataTransfer: { files: [{ name: "x.jpg", type: "image/jpeg" }] },
  });
  assert.equal(stopped, false);
  assert.equal(got.length, 1);

  locked = true;
  zoneListeners.get("drop")({
    preventDefault() {},
    dataTransfer: { files: [{ name: "y.jpg", type: "image/jpeg" }] },
  });
  assert.equal(rej.at(-1).locked, true);
  unwire();

  const pasted = [];
  const pasteWinListeners = new Map();
  const pasteWin = {
    addEventListener(t, fn) {
      pasteWinListeners.set(t, fn);
    },
    removeEventListener(t) {
      pasteWinListeners.delete(t);
    },
  };
  const unwirePaste = wirePasteImage((f) => pasted.push(...f), {
    win: pasteWin,
    doc: { activeElement: null },
  });
  pasteWinListeners.get("paste")({
    defaultPrevented: true,
    preventDefault() {},
    clipboardData: {
      items: [{
        kind: "file",
        type: "image/png",
        getAsFile: () => ({ name: "skip.png", type: "image/png" }),
      }],
    },
  });
  assert.equal(pasted.length, 0);
  pasteWinListeners.get("paste")({
    defaultPrevented: false,
    preventDefault() {},
    clipboardData: {
      items: [{
        kind: "file",
        type: "image/png",
        getAsFile: () => ({ name: "ok.png", type: "image/png" }),
      }],
    },
  });
  assert.equal(pasted.length, 1);
  unwirePaste();
});

test("static invariants across all 5 routes: tokens, a11y, worker epochs, literal modelIds, vm.Script show-code lines, conformance", () => {
  const routes = [
    path.join(MODEL_DIR, "index.html"),
    path.join(MODEL_DIR, "basics/index.html"),
    path.join(MODEL_DIR, "practical/index.html"),
    path.join(MODEL_DIR, "wild/index.html"),
    path.join(MODEL_DIR, "multi-model/index.html"),
  ];

  const css = fs.readFileSync(path.join(MODEL_DIR, "segformer-b2.css"), "utf8");
  assert.doesNotMatch(css, /#[0-9a-f]{3,8}\b/i, "segformer-b2.css must have zero raw hex");
  assert.doesNotMatch(
    css,
    /--(?:ok|err)\b/,
    "segformer-b2.css must use --good/--bad, never --ok/--err",
  );
  assert.match(
    css,
    /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/,
    "segformer-b2.css must enforce [hidden] { display: none !important; }",
  );

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(
    workerSrc,
    /from "\.\.\/\.\.\/lib\/webai\.js"/,
    "worker.js must use shared lib/webai.js",
  );
  assert.doesNotMatch(
    workerSrc,
    /@huggingface\/transformers@/,
    "worker.js must not override shared pin",
  );
  assert.equal(
    (workerSrc.match(/\bdisposeEpoch\s*\+=\s*1/g) || []).length,
    1,
    "worker.js must increment disposeEpoch in exactly one place",
  );
  assert.match(workerSrc, /instance\.dispose\?\.\(\)/);
  assert.match(workerSrc, /instance\.model\?\.dispose\?\.\(\)/);

  for (const modFile of ["worker.js", "segformer-b2-client.js", "segformer-b2-core.mjs"]) {
    const src = fs.readFileSync(path.join(MODEL_DIR, modFile), "utf8");
    for (const pat of NON_LITERAL_STAGE_PATTERNS) {
      pat.lastIndex = 0;
      assert.equal(pat.test(src), false, `${modFile} matched non-literal stage pattern ${pat}`);
    }
  }

  for (const routePath of routes) {
    const html = fs.readFileSync(routePath, "utf8");
    const rel = path.relative(MODEL_DIR, routePath);
    assert.match(
      html,
      /<main id="content" tabindex="-1">/,
      `${rel} missing <main id="content" tabindex="-1">`,
    );
    assert.match(html, /<nav class="crumbs"/, `${rel} missing nav.crumbs`);
    assert.match(html, /<nav class="ladder-nav"/, `${rel} missing nav.ladder-nav`);
    assert.match(html, /<footer class="byline">/, `${rel} missing footer.byline`);
    assert.match(html, /aria-current="page"/, `${rel} missing aria-current="page"`);
    assert.match(html, /public\/styles\.css/, `${rel} missing public/styles.css`);
    assert.match(html, /segformer-b2\.css/, `${rel} missing segformer-b2.css`);
    assert.match(html, /public\/image-credit\.js/, `${rel} missing public/image-credit.js`);
    assert.match(html, /wireCameraCapture/, `${rel} missing wireCameraCapture`);
    assert.match(html, /wireDropZone/, `${rel} missing wireDropZone`);
    assert.match(html, /wirePasteImage/, `${rel} missing wirePasteImage`);
    assert.match(html, /clearInputError/, `${rel} missing clearInputError`);
    assert.match(html, /handleFiles/, `${rel} missing handleFiles`);
    assert.doesNotMatch(html, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(html, /--(?:ok|err)\b/, `${rel} must not use --ok/--err`);
    assert.doesNotMatch(
      html,
      /3\.7\.5[.,:;)\]]/,
      `${rel} must not place punctuation directly after 3.7.5`,
    );

    const scriptBlocks = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)]
      .map((m) => m[1])
      .join("\n");
    for (const pat of NON_LITERAL_STAGE_PATTERNS) {
      pat.lastIndex = 0;
      assert.equal(
        pat.test(scriptBlocks),
        false,
        `${rel} matched non-literal stage pattern ${pat}`,
      );
    }

    const detailsMatches = [
      ...html.matchAll(/<details class="show-code"([^>]*)>([\s\S]*?)<\/details>/g),
    ];
    assert.ok(detailsMatches.length >= 2, `${rel} must include Show-the-code blocks`);
    for (const [, attrs, inner] of detailsMatches) {
      assert.match(
        inner,
        /<summary>[^<]+<\/summary>/,
        `${rel} show-code must have explicit <summary>`,
      );
      const srcMatch = attrs.match(/data-src="([^"]+)"/);
      const linesMatch = attrs.match(/data-lines="(\d+)-(\d+)"/);
      assert.ok(srcMatch && linesMatch, `${rel} show-code must specify data-src and data-lines`);
      const targetFile = path.resolve(path.dirname(routePath), srcMatch[1]);
      const allLines = fs.readFileSync(targetFile, "utf8").split("\n");
      const start = Number(linesMatch[1]);
      const end = Number(linesMatch[2]);
      assert.ok(
        start >= 1 && end >= start && end <= allLines.length,
        `${rel} data-lines out of range`,
      );
      const slice = allLines.slice(start - 1, end).join("\n");
      let braces = 0;
      let parens = 0;
      let brackets = 0;
      for (const ch of slice) {
        if (ch === "{") braces += 1;
        else if (ch === "}") braces -= 1;
        else if (ch === "(") parens += 1;
        else if (ch === ")") parens -= 1;
        else if (ch === "[") brackets += 1;
        else if (ch === "]") brackets -= 1;
        assert.ok(
          braces >= 0 && parens >= 0 && brackets >= 0,
          `${rel} delimiter underflow in ${srcMatch[1]}:${start}-${end}`,
        );
      }
      assert.equal(braces, 0, `${rel} unbalanced braces in ${srcMatch[1]}:${start}-${end}`);
      assert.equal(parens, 0, `${rel} unbalanced parens in ${srcMatch[1]}:${start}-${end}`);
      assert.equal(brackets, 0, `${rel} unbalanced brackets in ${srcMatch[1]}:${start}-${end}`);
      assert.doesNotThrow(
        () => new vm.Script(slice.replace(/^\s*export\s+(default\s+)?/gm, "")),
        `${rel} vm.Script failed to parse ${srcMatch[1]}:${start}-${end}`,
      );
    }
  }

  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = mmHtml.indexOf("<div data-model-pack></div>");
  const stageCardsPos = mmHtml.indexOf('class="stage-cards"');
  assert.ok(
    packPos > 0 && stageCardsPos > packPos,
    "multi-model must mount <div data-model-pack></div> above .stage-cards",
  );
  assert.equal(
    (mmHtml.match(/group:\s*false/g) || []).length,
    2,
    "multi-model must set group: false on both loaders",
  );
  assert.equal(
    (mmHtml.match(/createModelPack\s*\(/g) || []).length,
    1,
    "multi-model must mount createModelPack",
  );
  assert.match(mmHtml, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(mmHtml, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(mmHtml, /getSnapshot\?\.\(\)/);
  assert.match(mmHtml, /(?:op|operation)\s*===\s*"clearing"/);
  assert.match(mmHtml, /"Xenova\/segformer-b2-finetuned-ade-512-512"/);
  assert.match(mmHtml, /"Xenova\/segformer-b0-finetuned-ade-512-512"/);

  const conformance = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conformance), []);
  const expectedSuite = deriveSuite({
    slug: SLUG,
    hfId: UPSTREAM_MODEL,
    task: TASK,
    backend: DEVICE,
    dtype: DTYPE,
  });
  assert.equal(conformance.suiteHash, expectedSuite.suiteHash);

  if (fs.existsSync(path.join(MODEL_DIR, "_questions.json"))) {
    const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
    assert.deepEqual(validateCritique(critique), []);
  }
  assert.equal(
    fs.existsSync(path.join(MODEL_DIR, "acceptance.json")),
    false,
    "must NOT commit acceptance.json",
  );
});
