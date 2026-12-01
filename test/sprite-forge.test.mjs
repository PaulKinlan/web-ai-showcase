// Comprehensive browser-free unit & structural contract tests for
// /showcases/sprite-forge/ (Signature Showcase #31: Sprite Forge — Pixel-Art Cartridge Studio).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  buildCssBoxShadowArt,
  buildFaviconIcoBytes,
  buildPresetSilhouetteMask,
  buildTelemetryReportJson,
  computeSpriteSheetLayout,
  computeU2NetLayout,
  CORE_PACK_SIZE_MB,
  countSpriteStats,
  decodeBase64Float32,
  extractSilhouetteFromSaliency,
  extractUniqueColors,
  flipHorizontalPixels,
  floodFillPixels,
  FULL_PACK_SIZE_MB,
  getHardwarePalette,
  getPhotoPreset,
  HARDWARE_PALETTES,
  MINILM_MODEL_ID,
  MINILM_SIZE_MB,
  paintMaskBit,
  paintPixel,
  PHOTO_PRESETS,
  PIXELSPRITE_MODEL_ID,
  PIXELSPRITE_SIZE_MB,
  quantizeRgbaToPalette,
  renderSpriteSheet,
  resizeMaskNearest,
  rgbCss,
  rgbToOklab,
  sanitizeReportText,
  SILHOUETTE_PRESETS,
  U2NETP_MODEL_ID,
  U2NETP_SIZE_MB,
} from "../showcases/sprite-forge/sprite-core.mjs";
import { halfToFloatBytes } from "../showcases/sprite-forge/sprite-worker.js";
import {
  isDisposedError,
  registerSpriteForgeWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/sprite-forge/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/sprite-forge");
const read = (rel) => readFileSync(join(ROOT, rel), "utf8");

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
    postMessage(msg) {
      posted.push(msg);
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

// ── 1. Grounded Budgets, Rights-Cleared Photo Presets & 15 MiniLM Preset Vectors ──

test("grounded Tier 1 CPU WASM budgets (84.87 MB core pack), media/assets presets, and 15 MiniLM preset vectors", () => {
  assert.equal(PIXELSPRITE_MODEL_ID, "ihor-umanets/pixelsprite-canvas-v2");
  assert.equal(U2NETP_MODEL_ID, "BritishWerewolf/U-2-Netp");
  assert.equal(MINILM_MODEL_ID, "Xenova/paraphrase-multilingual-MiniLM-L12-v2");

  assert.equal(CORE_PACK_SIZE_MB, Number((PIXELSPRITE_SIZE_MB + U2NETP_SIZE_MB).toFixed(2)));
  assert.equal(CORE_PACK_SIZE_MB, 84.87);
  assert.equal(
    FULL_PACK_SIZE_MB,
    Number((CORE_PACK_SIZE_MB + MINILM_SIZE_MB).toFixed(2)),
  );
  assert.equal(FULL_PACK_SIZE_MB, 203.18);

  // All 5 object photo presets reuse rights-cleared media/assets/* (zero people, zero hotlinks)
  assert.equal(PHOTO_PRESETS.length, 5);
  for (const p of PHOTO_PRESETS) {
    assert.ok(p.src.startsWith("../../media/assets/"), `must reuse media/assets: ${p.src}`);
    assert.ok(existsSync(resolve(DIR, p.src)), `missing preset webp: ${p.src}`);
    assert.ok(existsSync(resolve(DIR, p.fallbackSrc)), `missing preset jpg: ${p.fallbackSrc}`);
    assert.ok(p.attribution.length > 10, `missing attribution for ${p.id}`);
    assert.ok(p.sourceUrl.startsWith("https://commons.wikimedia.org/"), `missing Commons URL for ${p.id}`);
  }
  assert.equal(getPhotoPreset("unknown").id, PHOTO_PRESETS[0].id);

  // Bundled Apache-2.0 presets.json contains 15 valid 384-d L2-normalized MiniLM vectors
  const presets = JSON.parse(read("showcases/sprite-forge/presets.json"));
  assert.equal(presets.license, "Apache-2.0");
  assert.equal(presets.dim, 384);
  assert.equal(presets.items.length, 15);
  for (const it of presets.items) {
    const vec = decodeBase64Float32(it.vector);
    assert.equal(vec.length, 384);
    let normSq = 0;
    for (let i = 0; i < vec.length; i++) {
      assert.ok(Number.isFinite(vec[i]), `non-finite preset float for ${it.text}`);
      normSq += vec[i] * vec[i];
    }
    const norm = Math.sqrt(normSq);
    assert.ok(Math.abs(norm - 1.0) < 0.02, `expected unit norm for ${it.text}, got ${norm}`);
  }
});

// ── 2. Hardware Palette Quantization (OKLab + Bayer 2x2) & Float16 LUT ───────

test("hardware palettes, OKLab quantization, Bayer 2x2 dithering, and float16 weight expansion", () => {
  assert.deepEqual(
    HARDWARE_PALETTES.map((p) => p.id),
    ["native", "gameboy", "pico8", "nes", "cga", "ink1bit"],
  );
  assert.equal(getHardwarePalette("unknown").id, "native");
  assert.equal(rgbCss([63, 53, 232]), "rgb(63 53 232)");

  const [Lwhite] = rgbToOklab(255, 255, 255);
  const [Lblack] = rgbToOklab(0, 0, 0);
  assert.ok(Lwhite > 0.99 && Lblack < 0.01);

  // Build synthetic 16x16 colorful gradient sprite with transparent border
  const size = 16;
  const rgba = new Uint8ClampedArray(size * size * 4);
  for (let y = 1; y < 15; y++) {
    for (let x = 1; x < 15; x++) {
      const off = (y * size + x) * 4;
      rgba[off] = x * 16;
      rgba[off + 1] = y * 16;
      rgba[off + 2] = 200 - x * 10;
      rgba[off + 3] = 255;
    }
  }

  for (const [palId, maxColors] of [
    ["gameboy", 4],
    ["pico8", 16],
    ["nes", 54],
    ["cga", 4],
    ["ink1bit", 2],
  ]) {
    const qNearest = quantizeRgbaToPalette(rgba, size, palId, "none");
    const qBayer = quantizeRgbaToPalette(rgba, size, palId, "bayer2x2");
    assert.equal(qNearest[3], 0, "transparent corner pixel must stay transparent");
    assert.equal(qBayer[3], 0, "transparent corner pixel must stay transparent under Bayer");
    const sN = countSpriteStats(qNearest, size);
    const sB = countSpriteStats(qBayer, size);
    assert.equal(sN.filledPixels, 14 * 14);
    assert.ok(sN.uniqueColors <= maxColors, `${palId} exceeded ${maxColors}: got ${sN.uniqueColors}`);
    assert.ok(sB.uniqueColors <= maxColors, `${palId} bayer exceeded ${maxColors}: got ${sB.uniqueColors}`);
  }

  // Verify float16 -> float32 LUT on known IEEE 754 half-precision patterns (0.0, 1.0, -2.5, 0.5)
  const u16 = new Uint16Array([0x0000, 0x3c00, 0xc100, 0x3800]);
  const f32Bytes = halfToFloatBytes(new Uint8Array(u16.buffer));
  const f32 = new Float32Array(f32Bytes.buffer);
  assert.deepEqual([...f32], [0, 1, -2.5, 0.5]);
});

// ── 3. Starter Silhouettes, U-2-Netp Saliency Masking & Pixel Grid Ops ──────

test("starter silhouettes, U-2-Netp saliency -> pixel mask, paint/mirror/fill/flip ops", () => {
  assert.equal(SILHOUETTE_PRESETS.length, 8);
  for (const p of SILHOUETTE_PRESETS) {
    const m16 = buildPresetSilhouetteMask(p.id, 16);
    const m24 = buildPresetSilhouetteMask(p.id, 24);
    const m32 = buildPresetSilhouetteMask(p.id, 32);
    assert.equal(m16.length, 256);
    assert.equal(m24.length, 576);
    assert.equal(m32.length, 1024);
    assert.ok(m16.reduce((a, b) => a + b, 0) >= 40, `silhouette ${p.id} should be populated`);
  }

  // U-2-Netp letterbox layout & centered binary silhouette extraction
  const layout = computeU2NetLayout(1200, 800, 320);
  assert.equal(layout.drawW, 320);
  assert.equal(layout.drawH, 213);
  assert.equal(layout.padBottom, 107);

  const sal = new Float32Array(320 * 320);
  for (let y = 40; y < 180; y++) {
    for (let x = 80; x < 240; x++) sal[y * 320 + x] = 0.92;
  }
  const ext = extractSilhouetteFromSaliency(sal, { drawW: 320, drawH: 213, maskSide: 320 }, 16, 0.45);
  assert.equal(ext.mask.length, 256);
  assert.ok(ext.filledPixels > 80 && ext.filledPixels < 220);
  assert.equal(ext.mask[0], 0, "1px outer safety margin must stay empty");
  assert.equal(ext.mask[8 * 16 + 8], 1, "center of object must be masked");

  // Empty saliency map yields 0 filled pixels cleanly
  const emptyExt = extractSilhouetteFromSaliency(new Float32Array(320 * 320), {}, 16, 0.5);
  assert.equal(emptyExt.filledPixels, 0);
  assert.equal(emptyExt.bbox, null);

  // Pixel-grid paint + X mirror + flood-fill + horizontal flip + mask resize
  const buf = new Uint8ClampedArray(16 * 16 * 4);
  const changed = paintPixel(buf, 16, 2, 3, [255, 0, 77, 255], { mirrorX: true });
  assert.equal(changed, 2);
  assert.deepEqual([...buf.slice((3 * 16 + 2) * 4, (3 * 16 + 2) * 4 + 4)], [255, 0, 77, 255]);
  assert.deepEqual([...buf.slice((3 * 16 + 13) * 4, (3 * 16 + 13) * 4 + 4)], [255, 0, 77, 255]);

  const filled = floodFillPixels(buf, 16, 0, 0, [41, 173, 255, 255]);
  assert.equal(filled, 254);

  const flipped = flipHorizontalPixels(buf, 16);
  assert.deepEqual([...flipped.slice((3 * 16 + 2) * 4, (3 * 16 + 2) * 4 + 4)], [255, 0, 77, 255]);

  const swatches = extractUniqueColors(buf, 8);
  assert.equal(swatches.length, 2);

  const mask = new Uint8Array(256);
  assert.equal(paintMaskBit(mask, 16, 1, 1, 1, { mirrorX: true }), 2);
  assert.equal(resizeMaskNearest(mask, 16, 32).length, 1024);
});

// ── 4. Real Exports (CSS box-shadow, Binary Multi-Size .ICO, Sprite Sheet & Telemetry JSON) ──

test("CSS box-shadow pixel art, binary multi-size .ICO favicon, multi-scale sprite sheet, and OWASP JSON", () => {
  const rgba = new Uint8ClampedArray(16 * 16 * 4);
  paintPixel(rgba, 16, 4, 5, [63, 53, 232, 255]);
  paintPixel(rgba, 16, 6, 7, [255, 163, 0, 255]);

  // Single-element CSS box-shadow export (modern rgb(), zero raw hex)
  const css = buildCssBoxShadowArt(rgba, 16, 8, "my-sword");
  assert.match(css, /\.my-sword::before/);
  assert.match(css, /box-shadow:/);
  assert.match(css, /rgb\(63 53 232\)/);
  assert.match(css, /rgb\(255 163 0\)/);
  assert.doesNotMatch(css, /#[0-9a-fA-F]{3,8}\b/);

  // Binary multi-frame .ICO packaging (16x16 + 32x32 PNG payloads)
  const fakePng16 = Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3, 4]);
  const fakePng32 = Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10, 5, 6, 7, 8, 9, 10]);
  const ico = buildFaviconIcoBytes([
    { size: 16, bytes: fakePng16 },
    { size: 32, bytes: fakePng32 },
  ]);
  const view = new DataView(ico.buffer);
  assert.equal(view.getUint16(0, true), 0); // reserved
  assert.equal(view.getUint16(2, true), 1); // type ICO
  assert.equal(view.getUint16(4, true), 2); // 2 frames
  assert.equal(view.getUint8(6), 16);
  assert.equal(view.getUint32(14, true), fakePng16.byteLength);
  assert.equal(view.getUint32(18, true), 6 + 32); // offset of frame 1
  assert.equal(view.getUint8(22), 32);
  assert.equal(view.getUint32(30, true), fakePng32.byteLength);
  assert.equal(view.getUint32(34, true), 6 + 32 + fakePng16.byteLength);

  // Sprite sheet layout & canvas rendering across 4 slots
  const layout = computeSpriteSheetLayout(4, 16);
  assert.equal(layout.slotCount, 4);
  assert.deepEqual(layout.scales, [1, 2, 4, 8]);
  assert.equal(layout.placements.length, 16);

  const ops = [];
  const fakeCtx = {
    save: () => ops.push("save"),
    restore: () => ops.push("restore"),
    fillRect: (...a) => ops.push(["fillRect", ...a]),
    strokeRect: (...a) => ops.push(["strokeRect", ...a]),
    beginPath: () => {},
    moveTo: () => {},
    lineTo: () => {},
    stroke: () => ops.push("stroke"),
    fillText: (...a) => ops.push(["fillText", ...a]),
  };
  renderSpriteSheet(
    fakeCtx,
    [{ size: 16, seed: 7, rgba }],
    { paletteLabel: "PICO-8", swatches: extractUniqueColors(rgba, 8) },
  );
  assert.ok(ops.some((o) => Array.isArray(o) && o[0] === "fillText" && o[1].includes("PICO-8")));

  // OWASP formula neutralization & telemetry report JSON
  assert.equal(sanitizeReportText('=CMD("calc")'), '\'=CMD("calc")');
  assert.equal(sanitizeReportText("+SUM(A1:A2)"), "'+SUM(A1:A2)");
  const report = JSON.parse(
    buildTelemetryReportJson({
      mode: "text",
      prompt: "=InjectedPrompt",
      size: 16,
      seed: 7,
      paletteId: "pico8",
      diagnostics: { pixelSpriteMs: 1200, u2netMs: 850, nanCount: 0, storageSource: "OPFS" },
    }),
  );
  assert.equal(report.schema, "webai.sprite-forge-report.v1");
  assert.equal(report.prompt, "'=InjectedPrompt");
  assert.equal(report.models.stage1SpriteGenerator.id, PIXELSPRITE_MODEL_ID);
  assert.equal(report.diagnostics.nanCount, 0);
});

// ── 5. StageWorkerClient FIFO, Live Row Streaming, Cancel/Dispose & WebMCP ──

test("StageWorkerClient handles load coalescing, streaming rows, cancel, dispose, and WebMCP registration", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "PixelSprite",
    workerUrl: WORKER_URLS.pixelsprite,
    workerFactory: () => fakeWorker,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent load calls must coalesce");
  fakeWorker.emit({ type: "ready", device: "wasm", storageSource: "OPFS" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.storageSource, "OPFS");
  assert.equal(r2.device, "wasm");

  const streamedRows = [];
  client.onStream = (ev) => streamedRows.push(ev.row);
  const req1 = client.request({ type: "generate", size: 16 });
  const req2 = client.request({ type: "generate", size: 16 });
  assert.equal(fakeWorker.posted.length, 2, "second request must queue behind first");

  fakeWorker.emit({ type: "pixelProgress", id: fakeWorker.posted[1].id, row: 1 });
  fakeWorker.emit({ type: "pixelProgress", id: fakeWorker.posted[1].id, row: 16 });
  assert.deepEqual(streamedRows, [1, 16]);

  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, sprites: [] });
  await req1;
  assert.equal(fakeWorker.posted.length, 3, "queued request dispatches after first resolves");

  client.cancel();
  fakeWorker.emit({ type: "cancelled", id: fakeWorker.posted[2].id });
  await assert.rejects(req2, (err) => isDisposedError(err));

  await client.dispose("released");
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  // WebMCP 2-arg registerTool + AbortController cleanup
  const tools = new Map();
  let aborted = false;
  const fakeContext = {
    registerTool(def, { signal }) {
      tools.set(def.name, def);
      signal.addEventListener("abort", () => { aborted = true; });
    },
  };
  const reg = registerSpriteForgeWebMcpTools(
    {
      getSnapshot: () => ({ mode: "text", size: 16, paletteId: "native" }),
      applySettings: ({ paletteId }) => ({ ok: true, paletteId }),
      exportCssAndReport: () => ({ css: ".sprite{}", report: "{}" }),
    },
    fakeContext,
  );
  assert.deepEqual(reg.registered, [
    "inspect_sprite_forge_state",
    "set_sprite_palette_and_size",
    "export_sprite_css_and_report",
  ]);
  assert.equal((await tools.get("set_sprite_palette_and_size").execute({ paletteId: "pico8" })).ok, true);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, License, Show-Code, Thumbnail & Wiring Gates ────

test("showcases/sprite-forge static invariants: app-first layout, zero raw hex, zero innerHTML, exact show-code, thumb & wiring", () => {
  const html = read("showcases/sprite-forge/index.html");
  const css = read("showcases/sprite-forge/styles.css");
  const appJs = read("showcases/sprite-forge/app.js");
  const coreJs = read("showcases/sprite-forge/sprite-core.mjs");
  const workerJs = read("showcases/sprite-forge/sprite-worker.js");
  const manifest = read("showcases/sprite-forge/manifest.webmanifest");
  const iconSvg = read("showcases/sprite-forge/icon.svg");

  // App-first ordering: workspace precedes tucked #engine-models and #about-code
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover, ?standalone=1, declarative dialogs, CC BY-NC 4.0 notice
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/sprite-forge\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/sprites\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="sheetDialog"[^>]*closedby="any"/);
  assert.match(html, /id="cssExportDialog"[^>]*closedby="any"/);
  assert.match(html, /CC BY-NC 4\.0/);

  // Zero camera/mic APIs
  for (const [name, src] of [["index.html", html], ["app.js", appJs], ["sprite-core.mjs", coreJs], ["sprite-worker.js", workerJs]]) {
    assert.doesNotMatch(src, /getUserMedia|MediaRecorder|AudioWorklet/i, `${name} must stay zero camera/mic`);
  }

  // Exact ORT 1.21.0 pin only in sprite-worker.js (never in app.js or sprite-core.mjs)
  assert.match(
    workerJs,
    /const ORT_URL = "https:\/\/cdn\.jsdelivr\.net\/npm\/onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs";/,
  );
  for (const [name, src] of [["app.js", appJs], ["sprite-core.mjs", coreJs]]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not duplicate CDN URLs`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: tokens`);
  }
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // NON_LITERAL_STAGE_PATTERNS compliance
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [["app.js", appJs], ["sprite-core.mjs", coreJs], ["sprite-worker.js", workerJs]]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML anywhere
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["sprite-core.mjs", coreJs],
    ["sprite-worker.js", workerJs],
  ]) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
  }

  // Zero raw hex literals anywhere in CSS, HTML, manifest, SVG, or JS
  for (const [name, src] of [
    ["styles.css", css],
    ["index.html", html],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["sprite-core.mjs", coreJs],
    ["sprite-worker.js", workerJs],
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed borders, zero 999px pill soup, zero --ok/--err, mandatory [hidden] rule
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill soup");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest with image/* file_handlers & SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Sprite Forge");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["image/png"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file with valid data-lines bounds
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.ok(panels.length >= 5, `expected >= 5 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const totalLines = readFileSync(abs, "utf8").split("\n").length;
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(
      start >= 1 && end >= start && end <= totalLines,
      `invalid data-lines ${start}-${end} for ${src} (${totalLines} lines)`,
    );
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w27-sprite-forge-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/sprite-forge.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/sprite-forge.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000, "sprite-forge.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w27-sprite-forge-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w27-sprite-forge-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);
  assert.equal(
    wiring.workerSubdomainEntry.permissionsPolicy,
    "camera=(), microphone=(), geolocation=()",
  );
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "MAGIC_CANVAS_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "sprites.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/sprite-forge\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:sprite-forge");

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/sprite-forge/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
