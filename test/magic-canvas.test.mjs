// Unit, worker-lifecycle, camera-abort, WebMCP, and static/design-system contract tests for
// /showcases/magic-canvas/ (Magic Canvas: SAM 2.1 + Carve/LaMa-ONNX).

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  buildMaskTintRgba,
  buildWhiteOnBlackMaskRgba,
  canRedo,
  canUndo,
  combineMasks,
  compositeInpaintedRegion,
  computeMaskCoverage,
  computeWorkingDimensions,
  createHistoryState,
  dilateMask,
  EXPORT_FORMATS,
  formatByteSize,
  formatMagicCanvasJson,
  getSamplePlateById,
  LAMA_MODEL_ID,
  LAMA_SIZE_MB,
  LAMA_UPSTREAM_ID,
  MAX_WORKING_SIDE,
  normalizeBoxCoords,
  paintBrushSegment,
  projectClientToImage,
  pushHistoryState,
  resampleMaskNearest,
  SAM2_MODEL_ID,
  SAM2_SIZE_MB,
  SAM2_UPSTREAM_ID,
  SAMPLE_PLATES,
  stepRedo,
  stepUndo,
  TOTAL_PACK_SIZE_MB,
  validateImageDimensions,
} from "../showcases/magic-canvas/canvas-core.mjs";
import {
  CameraCaptureController,
  createCamGuard,
  encodeCanvasBlob,
  isDisposedError,
  registerMagicCanvasWebMcpTools,
  StageWorkerClient,
  wirePasteImage,
  WORKER_URLS,
} from "../showcases/magic-canvas/app.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/magic-canvas");
const read = (p) => readFileSync(join(ROOT, p), "utf8");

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
    emit(data) {
      for (const fn of [...(listeners.get("message") || [])]) fn({ data });
    },
    fail(message) {
      for (const fn of [...(listeners.get("error") || [])]) fn({ message });
    },
  };
}

function webpSize(buf) {
  assert.equal(buf.subarray(0, 4).toString(), "RIFF");
  assert.equal(buf.subarray(8, 12).toString(), "WEBP");
  const kind = buf.subarray(12, 16).toString();
  if (kind === "VP8X") return [1 + buf.readUIntLE(24, 3), 1 + buf.readUIntLE(27, 3)];
  if (kind === "VP8 ") return [buf.readUInt16LE(26) & 0x3fff, buf.readUInt16LE(28) & 0x3fff];
  if (kind === "VP8L") {
    const b = buf.readUInt32LE(21);
    return [1 + (b & 0x3fff), 1 + ((b >> 14) & 0x3fff)];
  }
  throw new Error(`unknown webp chunk ${kind}`);
}

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function stripCommentsAndStringsForStageScan(src) {
  let out = "";
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    const nxt = src[i + 1];
    if (ch === "/" && nxt === "/") {
      while (i < src.length && src[i] !== "\n") {
        out += " ";
        i++;
      }
    } else if (ch === "/" && nxt === "*") {
      out += "  ";
      i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) {
        out += "  ";
        i += 2;
      }
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const q = ch;
      out += q;
      i++;
      while (i < src.length && src[i] !== q) {
        if (src[i] === "\\") {
          out += "  ";
          i += 2;
          continue;
        }
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) {
        out += q;
        i++;
      }
    } else {
      out += ch;
      i++;
    }
  }
  return out;
}

function functionRange(src, name) {
  const lines = src.split("\n");
  const start = lines.findIndex((l) =>
    new RegExp(`^export (?:async )?(?:function|class) ${name}\\b`).test(l)
  );
  assert.ok(start >= 0, `${name} not found`);
  let end = start;
  while (end < lines.length && lines[end] !== "}") end++;
  return [start + 1, end + 1];
}

// ── 1. Sample Plates, Geometry, Mask Dilation & Brush Algebra ─────────────────

test("sample plates reference existing ledgered SAM 2.1 images and geometry helpers work", () => {
  assert.equal(SAMPLE_PLATES.length, 3);
  assert.equal(EXPORT_FORMATS.length, 2);
  assert.equal(SAM2_SIZE_MB, 90);
  assert.equal(LAMA_SIZE_MB, 208);
  assert.equal(TOTAL_PACK_SIZE_MB, 298);
  assert.equal(MAX_WORKING_SIDE, 896);

  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage1)), "SAM 2.1 worker must exist");
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage2)), "LaMa worker must exist");

  for (const plate of SAMPLE_PLATES) {
    assert.ok(plate.relSrc.startsWith("../../models/sam2-segmentation/sample-"));
    const abs = join(DIR, plate.relSrc);
    assert.ok(existsSync(abs), `Sample image missing: ${abs}`);
  }
  assert.equal(getSamplePlateById("sample-cats").id, "sample-cats");
  assert.equal(getSamplePlateById("nonexistent").id, "sample-river");

  assert.throws(() => validateImageDimensions(0, 100), /zero intrinsic dimensions/i);
  assert.throws(() => validateImageDimensions(100, 0), /zero intrinsic dimensions/i);
  assert.throws(() => validateImageDimensions(NaN, 100), /zero intrinsic dimensions/i);

  const dims = computeWorkingDimensions(1600, 1000, 896);
  assert.equal(dims.width, 896);
  assert.equal(dims.height, 560);

  const pt = projectClientToImage(
    250,
    150,
    { left: 50, top: 50, width: 400, height: 200 },
    800,
    400,
  );
  assert.equal(pt.nx, 0.5);
  assert.equal(pt.ny, 0.5);
  assert.equal(pt.x, 400);
  assert.equal(pt.y, 200);

  assert.deepEqual(normalizeBoxCoords(0.8, 0.9, 0.2, 0.1), [0.2, 0.1, 0.8, 0.9]);
});

test("mask resampling, combination, circular Euclidean dilation, brush stamping, and feathered LaMa composite work", () => {
  // Resample 2x2 -> 4x4
  const small = new Uint8Array([1, 0, 0, 1]);
  const big = resampleMaskNearest(small, 2, 2, 4, 4);
  assert.equal(big.length, 16);
  assert.equal(big[0], 1);
  assert.equal(big[3], 0);
  assert.equal(big[15], 1);

  // Combine SAM mask + brush overrides (+1 / -1)
  const sam = new Uint8Array([1, 1, 0, 0]);
  const brush = new Int8Array([0, -1, 1, 0]);
  const combined = combineMasks(sam, brush, 2, 2);
  assert.deepEqual([...combined], [1, 0, 1, 0]);

  // Exact Euclidean dilation: single pixel at center (5, 5) on 11x11 grid, radius 2
  const w = 11;
  const h = 11;
  const dot = new Uint8Array(w * h);
  dot[5 * w + 5] = 1;
  const dil = dilateMask(dot, w, h, 2);
  // Distance 2 cardinal neighbors ON, diagonal (3, 3) dist sqrt(8) > 2 OFF
  assert.equal(dil[5 * w + 7], 1);
  assert.equal(dil[3 * w + 5], 1);
  assert.equal(dil[4 * w + 4], 1); // dist sqrt(2) <= 2
  assert.equal(dil[3 * w + 3], 0); // dist sqrt(8) > 2

  // Brush segment stamping
  const stroke = new Int8Array(16 * 16);
  paintBrushSegment(stroke, 16, 16, 2, 8, 12, 8, 4, 1);
  assert.equal(stroke[8 * 16 + 2], 1);
  assert.equal(stroke[8 * 16 + 7], 1);
  assert.equal(stroke[8 * 16 + 12], 1);
  assert.equal(stroke[0], 0);

  const cov = computeMaskCoverage(dil);
  assert.equal(cov.count, 13); // 1 + 4 + 4 + 4 pixels in r=2 integer disk
  const wob = buildWhiteOnBlackMaskRgba(dil, w, h);
  assert.equal(wob[(5 * w + 5) * 4], 255);
  assert.equal(wob[0], 0);
  assert.equal(wob[3], 255);

  const tint = buildMaskTintRgba(dil, w, h);
  assert.equal(tint[(5 * w + 5) * 4 + 3], 128); // interior translucent
  assert.equal(tint[(5 * w + 7) * 4 + 3], 245); // boundary crisp

  // Feathered composite: pixels outside mask stay 100% identical to baseRgba
  const cw = 5;
  const ch = 5;
  const base = new Uint8ClampedArray(cw * ch * 4);
  const lama = new Uint8ClampedArray(cw * ch * 4);
  const mask = new Uint8Array(cw * ch);
  for (let i = 0; i < cw * ch; i++) {
    base[i * 4] = 20;
    base[i * 4 + 1] = 40;
    base[i * 4 + 2] = 60;
    base[i * 4 + 3] = 255;
    lama[i * 4] = 200;
    lama[i * 4 + 1] = 220;
    lama[i * 4 + 2] = 240;
    lama[i * 4 + 3] = 255;
  }
  for (let y = 1; y <= 3; y++) {
    for (let x = 1; x <= 3; x++) mask[y * cw + x] = 1;
  }
  const comp = compositeInpaintedRegion({
    baseRgba: base,
    lamaRgba: lama,
    mask,
    width: cw,
    height: ch,
    featherPx: 1,
  });
  // Unmasked corner (0,0) untouched
  assert.deepEqual([...comp.subarray(0, 4)], [20, 40, 60, 255]);
  // Interior center (2,2) takes full LaMa output
  const centerOff = (2 * cw + 2) * 4;
  assert.deepEqual([...comp.subarray(centerOff, centerOff + 4)], [200, 220, 240, 255]);
});

// ── 2. Undo/Redo History & JSON Metadata (upstreamModel) ─────────────────────

test("Undo/Redo history stack and JSON metadata with upstreamModel work cleanly", () => {
  let hist = createHistoryState({ label: "orig", rgba: new Uint8ClampedArray([1]) });
  assert.equal(canUndo(hist), false);
  assert.equal(canRedo(hist), false);

  hist = pushHistoryState(hist, { label: "erase1", rgba: new Uint8ClampedArray([2]) });
  hist = pushHistoryState(hist, { label: "erase2", rgba: new Uint8ClampedArray([3]) });
  assert.equal(canUndo(hist), true);
  assert.equal(canRedo(hist), false);
  assert.equal(hist.index, 2);

  hist = stepUndo(hist);
  assert.equal(hist.index, 1);
  assert.equal(canRedo(hist), true);

  // Pushing after undo truncates redo tail
  hist = pushHistoryState(hist, { label: "erase2b", rgba: new Uint8ClampedArray([4]) });
  assert.equal(hist.entries.length, 3);
  assert.equal(hist.entries[2].label, "erase2b");
  assert.equal(canRedo(hist), false);

  hist = stepUndo(hist);
  hist = stepRedo(hist);
  assert.equal(hist.index, 2);

  assert.equal(formatByteSize(512), "512 B");
  assert.equal(formatByteSize(2048), "2.0 KB");

  const meta = JSON.parse(
    formatMagicCanvasJson({
      sourceId: "sample-river",
      naturalWidth: 1200,
      naturalHeight: 800,
      workingWidth: 896,
      workingHeight: 597,
      samMetrics: { encodeMs: 412, segmentMs: 38, scores: [0.95, 0.88, 0.72], chosenCandidate: 0 },
      lamaMetrics: { infMs: 1850, ms: 1920, holeFraction: 0.11 },
    }),
  );
  assert.equal(meta.schema, "webai.magic-canvas.v1");
  assert.equal(meta.pipeline.stage1.modelId, SAM2_MODEL_ID);
  assert.equal(meta.pipeline.stage1.upstreamModel, SAM2_UPSTREAM_ID);
  assert.equal(meta.pipeline.stage2.modelId, LAMA_MODEL_ID);
  assert.equal(meta.pipeline.stage2.upstreamModel, LAMA_UPSTREAM_ID);
});

// ── 3. StageWorkerClient, createCamGuard, wirePasteImage & WebMCP ────────────

test("StageWorkerClient coalesces load, enforces FIFO queue, closes orphan bitmaps, and suppresses dispose errors", async () => {
  const spawned = [];
  const client = new StageWorkerClient({
    label: "Stage 1 SAM 2.1",
    workerUrl: "https://example.invalid/worker.js",
    resultTypes: ["embedded", "result"],
    supportsDispose: false,
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.msg.type === "load").length, 1);

  spawned[0].emit({ type: "ready", device: "wasm" });
  await Promise.all([l1, l2]);

  let closedQueued = 0;
  const p1 = client.request("embed", { image: "data:image/png;base64,AAA" });
  const p2 = client.request("segment", {
    points: [{ x: 0.5, y: 0.5, label: 1 }],
    imageBmp: {
      close: () => {
        closedQueued += 1;
      },
    },
  });
  assert.equal(spawned[0].posted.filter((m) => m.msg.type === "embed").length, 1);

  const req1 = spawned[0].posted.find((m) => m.msg.type === "embed").msg;
  spawned[0].emit({ type: "embedded", id: req1.id, ms: 120 });
  await p1;

  client.dispose("Released");
  await assert.rejects(p2, (err) => isDisposedError(err));
  assert.equal(closedQueued, 1);
  assert.equal(spawned[0].terminated, true);
  assert.equal(isDisposedError({ cancelledByEpoch: true }), true);
});

test("createCamGuard, wirePasteImage, encodeCanvasBlob, and WebMCP work cleanly", async () => {
  // Camera abort mid-getUserMedia stops late tracks
  let resolveGum;
  let stoppedLate = 0;
  const cam = createCamGuard({
    getUserMedia: () =>
      new Promise((res) => {
        resolveGum = res;
      }),
  });
  const startP = cam.start({ facingMode: "environment" });
  cam.stop();
  resolveGum({
    getTracks: () => [{
      stop: () => {
        stoppedLate += 1;
      },
    }],
  });
  assert.equal(await startP, null);
  assert.equal(stoppedLate, 1);
  assert.equal(CameraCaptureController.classifyError({ name: "NotAllowedError" }).state, "denied");

  // wirePasteImage respects e.defaultPrevented and editable inputs
  const listeners = {};
  const fakeWin = {
    addEventListener(type, fn) {
      listeners[type] = fn;
    },
    removeEventListener(type) {
      delete listeners[type];
    },
  };
  const fakeDoc = { activeElement: { tagName: "BODY" } };
  let gotFiles = null;
  const cleanupPaste = wirePasteImage((files) => {
    gotFiles = files;
  }, { win: fakeWin, doc: fakeDoc });

  listeners.paste({
    defaultPrevented: true,
    clipboardData: { files: [{ name: "a.png", type: "image/png" }] },
    preventDefault() {},
  });
  assert.equal(gotFiles, null);

  fakeDoc.activeElement = { tagName: "INPUT", type: "text" };
  listeners.paste({
    defaultPrevented: false,
    clipboardData: { files: [{ name: "a.png", type: "image/png" }] },
    preventDefault() {},
  });
  assert.equal(gotFiles, null);

  fakeDoc.activeElement = { tagName: "BODY" };
  listeners.paste({
    defaultPrevented: false,
    clipboardData: { files: [{ name: "a.png", type: "image/png" }] },
    preventDefault() {},
  });
  assert.equal(gotFiles.length, 1);
  cleanupPaste();

  // encodeCanvasBlob detects honest WebP fallback
  const enc = await encodeCanvasBlob(
    { toBlob: (cb) => cb(new Blob(["png"], { type: "image/png" })) },
    { mime: "image/webp", quality: 0.9 },
  );
  assert.equal(enc.supported, false);
  assert.equal(enc.actualMime, "image/png");

  // WebMCP 2-arg registerTool(def, { signal })
  const registeredNames = [];
  const unregisteredNames = [];
  const mcp = registerMagicCanvasWebMcpTools(
    {
      selectSample: async () => ({ ok: true }),
      segmentPoint: async () => ({ ok: true }),
      eraseSelection: async () => ({ ok: true }),
      getDiagnostics: () => ({ width: 800 }),
    },
    {
      doc: {},
      nav: {
        modelContext: {
          registerTool(def, opts) {
            assert.ok(opts?.signal);
            registeredNames.push(def.name);
          },
          unregisterTool(name) {
            unregisteredNames.push(name);
          },
        },
      },
    },
  );
  assert.equal(mcp.registered.length, 4);
  mcp.cleanup();
  assert.equal(mcp.controller.signal.aborted, true);
  assert.equal(unregisteredNames.length, 4);
});

// ── 4. Static, Design System, Provenance, Conformance & Thumbnail Contracts ───

test("magic-canvas satisfies app-shell, zero hex/innerHTML/pins, reused workers, conformance, and 1080x720 thumbnail", () => {
  const dirEntries = readdirSync(DIR);
  assert.ok(
    !dirEntries.includes("worker.js"),
    "must reuse existing workers, not create local worker.js",
  );
  assert.equal(
    dirEntries.some((f) => /\.(png|jpe?g|webp|avif|gif)$/i.test(f)),
    false,
    "must not duplicate raster images inside showcases/magic-canvas/",
  );

  const files = [
    "index.html",
    "styles.css",
    "app.js",
    "canvas-core.mjs",
    "manifest.webmanifest",
    "icon.svg",
  ].map((f) => [f, readFileSync(join(DIR, f), "utf8")]);

  for (const [name, src] of files) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex`);
    assert.doesNotMatch(
      src,
      /\.innerHTML\b|outerHTML\s*=|insertAdjacentHTML/,
      `${name} must not use innerHTML`,
    );
    assert.doesNotMatch(src, /--ok\b|--err\b/, `${name} must use --good/--bad tokens`);
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@/,
      `${name} must not pin transformers CDN`,
    );
    assert.doesNotMatch(src, /onnxruntime-web@/, `${name} must not pin ORT CDN`);

    if (name.endsWith(".js") || name.endsWith(".mjs")) {
      const scan = stripCommentsAndStringsForStageScan(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const hit = re.exec(scan);
        assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${name}: ${hit?.[0]}`);
      }
    }
  }

  const html = files.find(([n]) => n === "index.html")[1];
  for (const m of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
    const scan = stripCommentsAndStringsForStageScan(m[1]);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const hit = re.exec(scan);
      assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in inline script: ${hit?.[0]}`);
    }
  }

  assert.match(html, /<body class="app-shell">/);
  assert.match(html, /<header class="studio-bar" data-studio-bar>/);
  assert.match(html, /<main id="content" tabindex="-1">/);
  assert.match(html, /<div data-model-pack><\/div>/);
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf("mc-stage-cards"),
    "Pack Bar must sit above .mc-stage-cards",
  );
  assert.match(html, /<link rel="manifest" href="manifest\.webmanifest" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/magic-canvas\/" \/>/,
  );
  assert.match(html, /https:\/\/erase\.webai\.show/);
  assert.match(html, /closedby="any"/);
  assert.match(html, /accept="image\/\*"/);
  assert.doesNotMatch(html, /type="file"[^>]*\bhidden\b/);
  assert.equal((html.match(/public\/image-credit\.js/g) || []).length, 1);
  assert.match(html, /initStudioBar/);
  assert.match(html, /modern-web-guidance consulted/);

  const blocks = [
    ...html.matchAll(/<details\s+class="show-code"([\s\S]*?)>\s*<summary>([\s\S]*?)<\/summary>/g),
  ];
  assert.ok(blocks.length >= 4);
  for (const [, attrs, summary] of blocks) {
    assert.match(summary, /^Show the code — /);
    const src = /data-src="\.\/([^"]+)"/.exec(attrs)[1];
    const [a, b] = /data-lines="(\d+)-(\d+)"/.exec(attrs).slice(1).map(Number);
    const fnName = /— (\w+)(\(\))?"/.exec(/data-label="([^"]+)"/.exec(attrs)[0])[1];
    const file = readFileSync(join(DIR, src), "utf8");
    assert.deepEqual([a, b], functionRange(file, fnName), `${src} ${fnName} data-lines`);
  }

  const js = files.find(([n]) => n === "app.js")[1];
  assert.match(js, /modelId:\s*"onnx-community\/sam2\.1-hiera-tiny-ONNX"/);
  assert.match(js, /modelId:\s*"Carve\/LaMa-ONNX"/);
  assert.match(js, /\.\.\/\.\.\/models\/sam2-segmentation\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/lama-image-inpainting\/worker\.js/);
  assert.equal((js.match(/group: false/g) || []).length, 2);
  assert.match(js, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /getSnapshot\?\.\(\)/);
  assert.match(js, /function clearInputError\(\)/);
  assert.match(js, /finally\s*\{[\s\S]*state\.readingFile\s*=\s*false/);
  assert.match(js, /getCoalescedEvents/);

  const css = files.find(([n]) => n === "styles.css")[1];
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /@container studio/);
  assert.doesNotMatch(css, /object-fit:\s*contain/);
  assert.doesNotMatch(css, /999px/);
  assert.doesNotMatch(css, /\bdashed\b/i);

  // Fresh-visit primary CTAs start enabled and invoke triggerPrimaryAction()
  assert.doesNotMatch(html, /id="eraseBtn"[^>]*\bdisabled\b/);
  assert.doesNotMatch(html, /id="reEmbedBtn"[^>]*\bdisabled\b/);
  assert.match(js, /TOTAL_PACK_SIZE_MB/);
  assert.match(js, /triggerPrimaryAction/);
  assert.match(js, /tuckIndividual:\s*true/);

  const manifest = JSON.parse(read("showcases/magic-canvas/manifest.webmanifest"));
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.equal(manifest.icons?.[0]?.src, "icon.svg");
  assert.ok(manifest.file_handlers?.[0]?.accept?.["image/*"]?.includes(".png"));

  const suite = JSON.parse(read("showcases/magic-canvas/conformance.json"));
  assert.deepEqual(validateSuite(suite), []);

  const critique = JSON.parse(read("showcases/magic-canvas/_questions.json"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(critique.guidanceConsulted.length >= 3);

  const thumbPath = join(ROOT, "showcases/thumbs/magic-canvas.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/magic-canvas.webp missing");
  const [w, h] = webpSize(readFileSync(thumbPath));
  assert.equal(w, 1080, `Expected 1080px width, got ${w}`);
  assert.equal(h, 720, `Expected 720px height, got ${h}`);
  assert.ok(statSync(thumbPath).size < 150 * 1024, "Thumbnail must be < 150 KB");
});
