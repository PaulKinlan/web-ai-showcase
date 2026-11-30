// Unit, worker-lifecycle, camera-abort, WebMCP, and static/design-system contract tests for
// /showcases/sticker-forge/ (Sticker Forge: RT-DETRv2 + SAM ViT-Base).

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  BOARD_THEMES,
  buildStickerSvg,
  canRedoBoard,
  canUndoBoard,
  compositeDieCutSticker,
  computeMaskBounds,
  computeWorkingDimensions,
  createBoardHistory,
  createStickerItem,
  dilateMask,
  extractMarchingSquaresContours,
  filterAndRankProposals,
  formatByteSize,
  formatStickerRecipeJson,
  getSamplePlateById,
  hitTestProposal,
  hitTestSticker,
  MASK_LAYER_LABELS,
  MAX_WORKING_SIDE,
  projectClientToImage,
  pushBoardHistory,
  reorderSticker,
  RTDETR_MODEL_ID,
  RTDETR_SIZE_MB,
  RTDETR_UPSTREAM_ID,
  SAM_MODEL_ID,
  SAM_SIZE_MB,
  SAM_UPSTREAM_ID,
  SAMPLE_PLATES,
  stepRedoBoard,
  stepUndoBoard,
  TOTAL_PACK_SIZE_MB,
  updateStickerTransform,
  validateImageDimensions,
  VINYL_THEMES,
} from "../showcases/sticker-forge/sticker-core.mjs";
import {
  CameraCaptureController,
  createCamGuard,
  encodeCanvasBlob,
  isDisposedError,
  registerStickerForgeWebMcpTools,
  StageWorkerClient,
  wirePasteImage,
  WORKER_URLS,
} from "../showcases/sticker-forge/app.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/sticker-forge");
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

// ── 1. Tier 1 Model Budget, Verbatim Media Provenance & Geometry ─────────────

test("Tier 1 model budget, verbatim zero-person media provenance, and geometry helpers", () => {
  assert.equal(RTDETR_SIZE_MB, 21);
  assert.equal(SAM_SIZE_MB, 105.99);
  assert.equal(TOTAL_PACK_SIZE_MB, 127);
  assert.ok(RTDETR_SIZE_MB + SAM_SIZE_MB < 150, "Tier 1 total must stay < 150 MB");
  assert.equal(MAX_WORKING_SIDE, 960);
  assert.equal(VINYL_THEMES.length, 5);
  assert.equal(BOARD_THEMES.length, 4);
  assert.deepEqual([...MASK_LAYER_LABELS], ["Sub-part", "Part", "Whole"]);

  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage1)), "RT-DETRv2 worker must exist");
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage2)), "SAM ViT-Base worker must exist");

  const manifest = JSON.parse(read("media/manifest.json"));
  const manifestById = new Map(manifest.assets.map((a) => [a.id, a]));
  assert.equal(SAMPLE_PLATES.length, 4);

  for (const plate of SAMPLE_PLATES) {
    assert.ok(plate.relSrc.startsWith("../../media/assets/"));
    assert.ok(existsSync(join(DIR, plate.relSrc)), `Missing sample ${plate.relSrc}`);
    const entry = manifestById.get(plate.id);
    assert.ok(entry, `Missing manifest entry for ${plate.id}`);
    assert.equal(
      plate.attribution,
      entry.attribution,
      `Verbatim attribution mismatch for ${plate.id}`,
    );
    assert.equal(plate.license, entry.license);
    assert.doesNotMatch(plate.id, /portrait|face|people|crowd/i);
  }
  assert.equal(getSamplePlateById("food-pizza").id, "food-pizza");
  assert.equal(getSamplePlateById("unknown").id, "obj-cat");

  assert.throws(() => validateImageDimensions(0, 100), /zero intrinsic dimensions/i);
  assert.throws(() => validateImageDimensions(100, 0), /zero intrinsic dimensions/i);

  const dims = computeWorkingDimensions(1600, 1200, 960);
  assert.equal(dims.width, 960);
  assert.equal(dims.height, 720);

  const pt = projectClientToImage(
    250,
    150,
    { left: 50, top: 50, width: 400, height: 200 },
    800,
    400,
  );
  assert.equal(pt.nx, 0.5);
  assert.equal(pt.ny, 0.5);

  const ranked = filterAndRankProposals(
    [
      { label: "couch", score: 0.42, box: { xmin: 10, ymin: 10, xmax: 90, ymax: 90 } },
      { label: "cat", score: 0.94, box: { xmin: 30, ymin: 20, xmax: 70, ymax: 80 } },
      { label: "noise", score: 0.12, box: { xmin: 0, ymin: 0, xmax: 20, ymax: 20 } },
    ],
    0.35,
    100,
    100,
  );
  assert.equal(ranked.length, 2);
  assert.equal(ranked[0].label, "cat");
  assert.equal(hitTestProposal(ranked, 0.5, 0.5).label, "cat");
});

// ── 2. Euclidean Dilation, Marching Squares Contours, Die-Cut Vinyl & SVG ────

test("dilateMask, extractMarchingSquaresContours, compositeDieCutSticker, and buildStickerSvg", () => {
  // Exact Euclidean dilation
  const w = 15;
  const h = 15;
  const dot = new Uint8Array(w * h);
  dot[7 * w + 7] = 1;
  const dil = dilateMask(dot, w, h, 2);
  assert.equal(dil[7 * w + 9], 1);
  assert.equal(dil[5 * w + 7], 1);
  assert.equal(dil[5 * w + 5], 0); // sqrt(8) > 2

  const bounds = computeMaskBounds(dil, w, h, 0);
  assert.equal(bounds.empty, false);
  assert.equal(bounds.count, 13);

  // Marching Squares on a 24x24 mask with a 10x10 square
  const mw = 24;
  const mh = 24;
  const mask = new Uint8Array(mw * mh);
  const srcRgba = new Uint8ClampedArray(mw * mh * 4);
  for (let y = 0; y < mh; y++) {
    for (let x = 0; x < mw; x++) {
      const idx = y * mw + x;
      srcRgba[idx * 4] = 80;
      srcRgba[idx * 4 + 1] = 120;
      srcRgba[idx * 4 + 2] = 200;
      srcRgba[idx * 4 + 3] = 255;
      if (x >= 7 && x < 17 && y >= 7 && y < 17) mask[idx] = 1;
    }
  }

  const ms = extractMarchingSquaresContours(mask, mw, mh);
  assert.equal(ms.loops.length, 1);
  assert.ok(ms.vertexCount >= 4);
  assert.match(ms.pathD, /^M .+ L .+ Z$/);

  const sticker = compositeDieCutSticker({
    sourceRgba: srcRgba,
    mask,
    width: mw,
    height: mh,
    borderPx: 3,
    themeId: "warm-paper",
    glossySheen: true,
  });
  assert.ok(sticker);
  assert.ok(sticker.width > 10 && sticker.height > 10);
  assert.ok(sticker.contour.loops.length >= 1);
  assert.ok(sticker.contour.vertexCount >= 4);
  // Corner of cropped bounding box outside rounded die-cut must be transparent
  assert.equal(sticker.rgba[3], 0);

  const svg = buildStickerSvg({
    width: sticker.width,
    height: sticker.height,
    contourPathD: sticker.contour.pathD,
    imageDataUrl: "data:image/png;base64,AAA",
    themeId: "indigo",
    borderPx: 10,
    glossySheen: true,
    label: 'Cat <"test">',
  });
  assert.match(svg, /<clipPath id="die-cut-clip">/);
  assert.match(svg, /clip-path="url\(#die-cut-clip\)"/);
  assert.match(svg, /Cat &lt;&quot;test&quot;&gt;/);
});

// ── 3. Collage Board Transforms, Rotated Hit-Testing, Undo/Redo & Recipe JSON ─

test("collage board transforms, rotated hit-testing, undo/redo, and recipe JSON upstreamModels", () => {
  const s1 = createStickerItem({
    id: "stk-1",
    label: "Cat",
    width: 200,
    height: 100,
    x: 0.5,
    y: 0.5,
    scale: 1,
    rotationDeg: 90,
    zIndex: 1,
    contourPathD: "M 0 0 L 200 0 L 200 100 L 0 100 Z",
    vertexCount: 4,
  });
  const s2 = createStickerItem({
    id: "stk-2",
    label: "Pizza",
    width: 100,
    height: 100,
    x: 0.2,
    y: 0.2,
    scale: 1,
    rotationDeg: 0,
    zIndex: 2,
  });

  // Rotated 90 deg at center (600, 450) on 1200x900 board: vertical span is [-100..+100] -> (600, 530) hits
  assert.equal(hitTestSticker([s1, s2], 600, 530, 1200, 900)?.id, "stk-1");
  assert.equal(hitTestSticker([s1, s2], 680, 450, 1200, 900), null);

  let items = updateStickerTransform([s1, s2], "stk-1", { x: 0.7, scale: 1.5 });
  assert.equal(items[0].x, 0.7);
  assert.equal(items[0].scale, 1.5);

  items = reorderSticker(items, "stk-1", "front");
  assert.equal(items[1].id, "stk-1");
  assert.equal(items[1].zIndex, 2);

  let hist = createBoardHistory([]);
  assert.equal(canUndoBoard(hist), false);
  hist = pushBoardHistory(hist, [s1]);
  hist = pushBoardHistory(hist, items);
  assert.equal(canUndoBoard(hist), true);
  hist = stepUndoBoard(hist);
  assert.equal(hist.index, 1);
  assert.equal(canRedoBoard(hist), true);
  hist = stepRedoBoard(hist);
  assert.equal(hist.index, 2);

  const recipe = JSON.parse(
    formatStickerRecipeJson({
      sourceId: "obj-cat",
      sourceLabel: "Tuxedo Cat",
      sourceAttribution: SAMPLE_PLATES[0].attribution,
      imageWidth: 720,
      imageHeight: 960,
      boardTheme: "indigo-poster",
      rtdetrMetrics: { ms: 240, device: "wasm", totalRaw: 4 },
      samMetrics: { encodeMs: 1400, segmentMs: 32, scores: [0.8, 0.9, 0.96], chosenCandidate: 2 },
      stickers: items,
    }),
  );
  assert.equal(recipe.schema, "webai.sticker-forge.v1");
  assert.deepEqual(recipe.upstreamModels, [RTDETR_UPSTREAM_ID, SAM_UPSTREAM_ID]);
  assert.equal(recipe.pipeline.stage1.modelId, RTDETR_MODEL_ID);
  assert.equal(recipe.pipeline.stage2.modelId, SAM_MODEL_ID);
  assert.equal(recipe.board.stickerCount, 2);
});

// ── 4. StageWorkerClient, CameraGuard, Paste, Blob & WebMCP ──────────────────

test("StageWorkerClient, createCamGuard, wirePasteImage, encodeCanvasBlob & WebMCP", async () => {
  const spawned = [];
  const client = new StageWorkerClient({
    label: "Stage 2 SAM",
    workerUrl: "https://example.invalid/worker.js",
    resultTypes: ["embedded", "result"],
    supportsDispose: true,
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  spawned[0].emit({ type: "ready", device: "wasm" });
  await Promise.all([l1, l2]);

  const p1 = client.request("embed", { imageKey: "k1" });
  const p2 = client.request("segment", { points: [{ x: 0.5, y: 0.5, label: 1 }] });
  const req1 = spawned[0].posted.find((m) => m.msg.type === "embed").msg;
  spawned[0].emit({ type: "embedded", id: req1.id, ms: 90 });
  await p1;

  client.dispose("Released");
  await assert.rejects(p2, (err) => isDisposedError(err));
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.msg.type === "dispose"));

  // Camera abort stops late tracks
  let resolveGum;
  let stoppedLate = 0;
  const cam = createCamGuard({
    getUserMedia: () =>
      new Promise((res) => {
        resolveGum = res;
      }),
  });
  const startP = cam.start();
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

  // wirePasteImage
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
  listeners.paste({
    defaultPrevented: false,
    clipboardData: { files: [{ name: "a.png", type: "image/png" }] },
    preventDefault() {},
  });
  assert.equal(gotFiles.length, 1);
  cleanupPaste();

  const enc = await encodeCanvasBlob({
    toBlob: (cb) => cb(new Blob(["ok"], { type: "image/png" })),
  });
  assert.equal(enc.supported, true);

  const registered = [];
  const unregistered = [];
  const mcp = registerStickerForgeWebMcpTools(
    {
      selectSample: async () => ({ ok: true }),
      segmentPoint: async () => ({ ok: true }),
      stampSticker: () => ({ ok: true }),
      getDiagnostics: () => ({ ok: true }),
    },
    {
      doc: {},
      nav: {
        modelContext: {
          registerTool(def, opts) {
            assert.ok(opts?.signal);
            registered.push(def.name);
          },
          unregisterTool(name) {
            unregistered.push(name);
          },
        },
      },
    },
  );
  assert.equal(registered.length, 4);
  mcp.cleanup();
  assert.equal(unregistered.length, 4);
});

// ── 5. Static, Design System, Show-Code, Provenance & Thumbnail Contracts ────

test("sticker-forge satisfies app-shell, zero hex/innerHTML/pins, vm.Script show-code, conformance, and 1080x720 thumbnail", () => {
  const dirEntries = readdirSync(DIR);
  assert.ok(!dirEntries.includes("worker.js"), "must reuse existing workers");
  assert.equal(
    dirEntries.some((f) => /\.(png|jpe?g|webp|avif|gif)$/i.test(f)),
    false,
    "must not duplicate raster images inside showcases/sticker-forge/",
  );

  const files = [
    "index.html",
    "styles.css",
    "app.js",
    "sticker-core.mjs",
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
  assert.match(html, /<header class="studio-bar" id="top-nav" data-studio-bar>/);
  assert.match(html, /<main id="content" tabindex="-1">/);
  assert.match(html, /<div data-model-pack><\/div>/);
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf("sf-stage-cards"),
    "Pack Bar must sit above .sf-stage-cards",
  );
  assert.match(html, /<link rel="manifest" href="manifest\.webmanifest" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/sticker-forge\/" \/>/,
  );
  assert.match(html, /https:\/\/stickers\.webai\.show/);
  assert.match(html, /closedby="any"/);
  assert.match(html, /accept="image\/\*"/);
  assert.doesNotMatch(html, /type="file"[^>]*\bhidden\b/);
  assert.doesNotMatch(
    html,
    /public\/image-credit\.js/,
    "must not load image-credit.js alongside renderSampleCredit() to prevent duplicate .img-credit at root origin",
  );
  assert.match(html, /class="sf-sample-strip"/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /modern-web-guidance consulted/);

  const blocks = [
    ...html.matchAll(/<details\s+class="show-code"([\s\S]*?)>\s*<summary>([\s\S]*?)<\/summary>/g),
  ];
  assert.ok(blocks.length >= 4);
  for (const [, attrs, summary] of blocks) {
    assert.match(summary, /^Show the code — /);
    const srcName = /data-src="\.\/([^"]+)"/.exec(attrs)[1];
    const [a, b] = /data-lines="(\d+)-(\d+)"/.exec(attrs).slice(1).map(Number);
    const fnName = /— (\w+)(\(\))?"/.exec(/data-label="([^"]+)"/.exec(attrs)[0])[1];
    const file = readFileSync(join(DIR, srcName), "utf8");
    assert.deepEqual([a, b], functionRange(file, fnName), `${srcName} ${fnName} data-lines`);
    const slice = file.split("\n").slice(a - 1, b).join("\n");
    const wrapped = `async function __wrapper__() {\n${slice.replace(/^export\s+/gm, "")}\n}`;
    assert.doesNotThrow(() => new vm.Script(wrapped), `${srcName} ${fnName} vm.Script balanced`);
  }

  const js = files.find(([n]) => n === "app.js")[1];
  assert.match(js, /modelId:\s*"onnx-community\/rtdetr_v2_r18vd-ONNX"/);
  assert.match(js, /modelId:\s*"Xenova\/sam-vit-base"/);
  assert.match(js, /\.\.\/\.\.\/models\/rtdetr-v2-r18vd\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/sam-vit-base\/worker\.js/);
  assert.equal((js.match(/group: false/g) || []).length, 2);
  assert.match(js, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /getSnapshot\?\.\(\)/);
  assert.match(js, /function clearInputError\(\)/);
  assert.match(js, /title:\s*plate\.attribution/);
  assert.match(js, /!state\.busy\.detect/);
  assert.match(js, /function paintStickerCanvas\(/);

  const css = files.find(([n]) => n === "styles.css")[1];
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /@container studio/);
  assert.doesNotMatch(css, /object-fit:\s*contain/);
  assert.doesNotMatch(css, /999px/);
  assert.doesNotMatch(css, /\bdashed\b/i);

  // Fresh-visit primary CTAs start enabled and invoke triggerPrimaryAction()
  assert.doesNotMatch(html, /id="rescanBtn"[^>]*\bdisabled\b/);
  assert.doesNotMatch(html, /id="stampStickerBtn"[^>]*\bdisabled\b/);
  assert.match(js, /TOTAL_PACK_SIZE_MB/);
  assert.match(js, /triggerPrimaryAction/);
  assert.match(js, /tuckIndividual:\s*true/);

  const manifest = JSON.parse(read("showcases/sticker-forge/manifest.webmanifest"));
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.equal(manifest.icons?.[0]?.src, "icon.svg");
  assert.ok(manifest.file_handlers?.[0]?.accept?.["image/*"]?.includes(".png"));

  const suite = JSON.parse(read("showcases/sticker-forge/conformance.json"));
  assert.deepEqual(validateSuite(suite), []);

  const critique = JSON.parse(read("showcases/sticker-forge/_questions.json"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(critique.guidanceConsulted.length >= 3);

  const thumbPath = join(ROOT, "showcases/thumbs/sticker-forge.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/sticker-forge.webp missing");
  const [w, h] = webpSize(readFileSync(thumbPath));
  assert.equal(w, 1080, `Expected 1080px width, got ${w}`);
  assert.equal(h, 720, `Expected 720px height, got ${h}`);
  assert.ok(statSync(thumbPath).size < 150 * 1024, "Thumbnail must be < 150 KB");
});
