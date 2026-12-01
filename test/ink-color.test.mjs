// Comprehensive browser-free unit & structural contract tests for
// /showcases/ink-color/ (Signature Showcase #42: Colorize & Manga Ink Studio).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  ANIMEGAN_MODEL_ID,
  ANIMEGAN_SIZE_MB,
  buildLayeredPresetJson,
  compositeMangaInk,
  compositeSplitWipe,
  computeScreentoneDot,
  DDCOLOR_MODEL_ID,
  DDCOLOR_SIZE_MB,
  desaturateToVintagePlate,
  FULL_PACK_SIZE_MB,
  getMangaFinish,
  getPlatePreset,
  getVintagePreset,
  gradeVintageColorize,
  labToRgb,
  LINEART_MODEL_ID,
  LINEART_SIZE_MB,
  MANGA_FINISHES,
  MANGA_PACK_SIZE_MB,
  parseLayeredPresetJson,
  PLATE_PRESETS,
  PRESET_SCHEMA,
  rgbToLab,
  sanitizePresetText,
  VINTAGE_PRESETS,
} from "../showcases/ink-color/ink-color-core.mjs";
import {
  isDisposedError,
  registerInkColorWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/ink-color/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/ink-color");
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
  };
}

// ── 1. Grounded Budgets & Zero-Person Starter Plates ─────────────────────────

test("grounded Tier 1 CPU WASM budgets (155 MB full / 25 MB manga) and 4 zero-person media/assets plates", () => {
  assert.equal(LINEART_MODEL_ID, "rocca/informative-drawings-line-art-onnx");
  assert.equal(DDCOLOR_MODEL_ID, "edgetools/ddcolor");
  assert.equal(ANIMEGAN_MODEL_ID, "vumichien/AnimeGANv2_Hayao");
  assert.equal(MANGA_PACK_SIZE_MB, LINEART_SIZE_MB + ANIMEGAN_SIZE_MB);
  assert.equal(MANGA_PACK_SIZE_MB, 25);
  assert.equal(FULL_PACK_SIZE_MB, LINEART_SIZE_MB + DDCOLOR_SIZE_MB + ANIMEGAN_SIZE_MB);
  assert.equal(FULL_PACK_SIZE_MB, 155);

  assert.equal(PLATE_PRESETS.length, 4);
  for (const p of PLATE_PRESETS) {
    assert.ok(p.src.startsWith("../../media/assets/"), `must reuse media/assets: ${p.src}`);
    assert.ok(existsSync(resolve(DIR, p.src)), `missing plate webp: ${p.src}`);
    assert.ok(existsSync(resolve(DIR, p.fallbackSrc)), `missing plate jpg: ${p.fallbackSrc}`);
    assert.ok(p.sourceUrl.startsWith("https://commons.wikimedia.org/"), `missing Commons URL for ${p.id}`);
    assert.ok(p.attribution.length > 10, `missing attribution for ${p.id}`);
  }
  assert.equal(getPlatePreset("unknown").id, PLATE_PRESETS[0].id);
  assert.equal(getVintagePreset("unknown").id, VINTAGE_PRESETS[0].id);
  assert.equal(getMangaFinish("unknown").id, MANGA_FINISHES[0].id);
});

// ── 2. CIE-Lab Vintage Photo Colorize Grading Math ───────────────────────────

test("CIE-Lab conversion, vintage grayscale desaturation, saturation/sepia/bwBlend grading (0 NaN)", () => {
  for (const [r, g, b] of [[0, 0, 0], [255, 255, 255], [63, 53, 232], [72, 165, 92], [218, 168, 72]]) {
    const [L, a, bb] = rgbToLab(r, g, b);
    const [r2, g2, b2] = labToRgb(L, a, bb);
    assert.ok(Math.abs(r - r2) <= 2 && Math.abs(g - g2) <= 2 && Math.abs(b - b2) <= 2);
  }

  const w = 16;
  const h = 16;
  const colorRgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    colorRgba[i * 4] = 80;
    colorRgba[i * 4 + 1] = 160;
    colorRgba[i * 4 + 2] = 95;
    colorRgba[i * 4 + 3] = 255;
  }
  const grayRgba = desaturateToVintagePlate(colorRgba, w, h);
  assert.equal(grayRgba[0], grayRgba[1]);
  assert.equal(grayRgba[1], grayRgba[2]);

  // Saturation = 0 collapses cleanly to neutral gray
  const sat0 = gradeVintageColorize(grayRgba, colorRgba, w, h, { saturation: 0, warmth: 0, bwBlend: 0 });
  assert.equal(sat0.nanCount, 0);
  assert.equal(sat0.meanChroma, 0);
  assert.ok(Math.abs(sat0.rgba[0] - sat0.rgba[1]) <= 1);

  // Full saturation > 0 preserves chroma, higher saturation boosts chroma
  const sat1 = gradeVintageColorize(grayRgba, colorRgba, w, h, { saturation: 1.0, warmth: 0, bwBlend: 0 });
  const sat16 = gradeVintageColorize(grayRgba, colorRgba, w, h, { saturation: 1.6, warmth: 0, bwBlend: 0 });
  assert.equal(sat1.nanCount, 0);
  assert.equal(sat16.nanCount, 0);
  assert.ok(sat16.meanChroma > sat1.meanChroma, "higher saturation must increase Lab chroma");

  // Warm sepia shifts red/yellow up; cool balance shifts blue up
  const warm = gradeVintageColorize(grayRgba, colorRgba, w, h, { saturation: 0, warmth: 70, bwBlend: 0 });
  const cool = gradeVintageColorize(grayRgba, colorRgba, w, h, { saturation: 0, warmth: -70, bwBlend: 0 });
  assert.ok(warm.rgba[0] > warm.rgba[2], "warm sepia should favor red over blue");
  assert.ok(cool.rgba[2] > cool.rgba[0], "cool silver-blue should favor blue over red");

  // bwBlend = 1.0 removes AI chrominance completely
  const bw1 = gradeVintageColorize(grayRgba, colorRgba, w, h, { saturation: 1.5, warmth: 0, bwBlend: 1.0 });
  assert.equal(bw1.meanChroma, 0);
});

// ── 3. Procedural 45° Screentone Halftone & Manga Ink / Cel-Paint Compositor ─

test("procedural 45-degree screentone halftone and cel-ink / screentone / coloring-sheet composites", () => {
  assert.equal(computeScreentoneDot(10, 10, 0.8, { scale: 7, density: 0 }), 0);
  let dotHits = 0;
  for (let y = 0; y < 24; y++) {
    for (let x = 0; x < 24; x++) {
      const v = computeScreentoneDot(x, y, 0.75, { scale: 6, density: 0.7 });
      assert.ok(v >= 0 && v <= 1 && Number.isFinite(v));
      if (v > 0.5) dotHits++;
    }
  }
  assert.ok(dotHits > 40 && dotHits < 540, `expected genuine halftone dot grid pattern, got ${dotHits} hits`);

  const w = 32;
  const h = 32;
  const lineRgba = new Uint8ClampedArray(w * h * 4);
  const celRgba = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      const isLine = x === 16 || y === 16;
      const lv = isLine ? 25 : 248;
      lineRgba[o] = lv;
      lineRgba[o + 1] = lv;
      lineRgba[o + 2] = lv;
      lineRgba[o + 3] = 255;

      celRgba[o] = y < 16 ? 120 : 60;
      celRgba[o + 1] = y < 16 ? 175 : 130;
      celRgba[o + 2] = y < 16 ? 235 : 70;
      celRgba[o + 3] = 255;
    }
  }

  const celInk = compositeMangaInk({
    lineRgba,
    celRgba,
    width: w,
    height: h,
    finish: "cel-ink",
    inkThreshold: 0.62,
    halftoneDensity: 0.35,
    halftoneScale: 6,
    celBlend: 0.9,
  });
  assert.equal(celInk.nanCount, 0);
  assert.ok(celInk.inkCoverage > 0.04 && celInk.inkCoverage < 0.25);
  assert.ok(celInk.halftoneCoverage > 0);
  // Ink line pixel at (16, 4) should be dark; cel sky pixel at (4, 4) should keep Hayao blue tint
  assert.ok(celInk.rgba[(4 * w + 16) * 4] < 45);
  assert.ok(celInk.rgba[(4 * w + 4) * 4 + 2] > celInk.rgba[(4 * w + 4) * 4]);

  const bwScreen = compositeMangaInk({
    lineRgba,
    celRgba,
    width: w,
    height: h,
    finish: "screentone",
    inkThreshold: 0.65,
    halftoneDensity: 0.65,
    halftoneScale: 6,
    celBlend: 0,
  });
  assert.equal(bwScreen.nanCount, 0);
  assert.ok(bwScreen.halftoneCoverage > 0.05);

  const sheet = compositeMangaInk({
    lineRgba,
    celRgba,
    width: w,
    height: h,
    finish: "coloring-sheet",
    inkThreshold: 0.68,
    halftoneDensity: 0.8, // forced to 0 inside coloring-sheet
    halftoneScale: 6,
    celBlend: 1.0, // forced to 0 inside coloring-sheet
  });
  assert.equal(sheet.nanCount, 0);
  assert.equal(sheet.halftoneCoverage, 0);
  // Paper background at (4,4) must be pure printable white 255,255,255
  assert.deepEqual([...sheet.rgba.slice((4 * w + 4) * 4, (4 * w + 4) * 4 + 3)], [255, 255, 255]);
  // Ink contour at (16,4) must be dark
  assert.ok(sheet.rgba[(4 * w + 16) * 4] < 30);

  // Split wipe composite
  const before = new Uint8ClampedArray(4 * 2 * 4).fill(50);
  const after = new Uint8ClampedArray(4 * 2 * 4).fill(210);
  const wiped = compositeSplitWipe(before, after, 4, 2, 0.5);
  assert.equal(wiped[0], 50);
  assert.equal(wiped[2 * 4], 210);
});

// ── 4. Layered JSON Preset Serialization & OWASP Formula Neutralization ──────

test("layered JSON preset serialization, OWASP neutralization, and validated parse round-trip", () => {
  assert.equal(sanitizePresetText('=HYPERLINK("http://evil")'), '\'=HYPERLINK("http://evil")');
  assert.equal(sanitizePresetText("+1+1"), "'+1+1");

  const json = buildLayeredPresetJson({
    mode: "manga",
    plateId: "mountain-landscape",
    plateLabel: "=FormulaLabel",
    width: 512,
    height: 288,
    splitPct: 64,
    vintage: { view: "split", saturation: 1.35, warmth: 25, bwBlend: 0.15 },
    manga: {
      finish: "screentone",
      view: "result",
      inkThreshold: 0.66,
      halftoneDensity: 0.58,
      halftoneScale: 6,
      celBlend: 0.25,
    },
    diagnostics: { ddcolorMs: 4400, lineartMs: 1840, animeganMs: 2520, nanCount: 0 },
  });

  const raw = JSON.parse(json);
  assert.equal(raw.schema, PRESET_SCHEMA);
  assert.equal(raw.plate.label, "'=FormulaLabel");
  assert.equal(raw.diagnostics.nanCount, 0);

  const restored = parseLayeredPresetJson(json);
  assert.equal(restored.mode, "manga");
  assert.equal(restored.splitPct, 64);
  assert.equal(restored.saturation, 1.35);
  assert.equal(restored.warmth, 25);
  assert.equal(restored.mangaFinish, "screentone");
  assert.equal(restored.halftoneScale, 6);
  assert.throws(() => parseLayeredPresetJson('{"schema":"wrong"}'));
});

// ── 5. StageWorkerClient FIFO, Dispose & WebMCP Tool Registration ────────────

test("StageWorkerClient worker URLs exist, load coalescing, FIFO requests, dispose, and WebMCP tools", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "DDColor",
    workerUrl: WORKER_URLS.ddcolor,
    workerFactory: () => fakeWorker,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent load() calls must coalesce");
  fakeWorker.emit({ type: "ready", device: "wasm" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "wasm");
  assert.equal(r2.device, "wasm");

  const req1 = client.request({ type: "run" });
  const req2 = client.request({ type: "run" });
  assert.equal(fakeWorker.posted.length, 2, "second request queues behind first");
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, ms: 42 });
  assert.equal((await req1).ms, 42);
  assert.equal(fakeWorker.posted.length, 3, "queued request dispatches after first resolves");

  const disposePromise = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposePromise;
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  // WebMCP 2-arg registerTool + AbortController cleanup
  const tools = new Map();
  let aborted = false;
  const fakeContext = {
    registerTool(def, { signal }) {
      tools.set(def.name, def);
      signal.addEventListener("abort", () => {
        aborted = true;
      });
    },
  };
  const reg = registerInkColorWebMcpTools(
    {
      getSnapshot: () => ({ mode: "vintage", splitPct: 50 }),
      applyControls: ({ mode }) => ({ ok: true, mode }),
      exportPresetJson: () => ({ presetJson: "{}" }),
    },
    fakeContext,
  );
  assert.deepEqual(reg.registered, [
    "inspect_ink_color_state",
    "set_ink_color_controls",
    "export_ink_color_preset",
  ]);
  assert.equal((await tools.get("set_ink_color_controls").execute({ mode: "manga" })).ok, true);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, vm.Script Show-Code, Thumbnail & Wiring Gates ───

test("showcases/ink-color static invariants: zero raw hex, zero innerHTML, vm.Script show-code, thumb & wiring", () => {
  const html = read("showcases/ink-color/index.html");
  const css = read("showcases/ink-color/styles.css");
  const appJs = read("showcases/ink-color/app.js");
  const coreJs = read("showcases/ink-color/ink-color-core.mjs");
  const compJs = read("showcases/ink-color/compositor-worker.js");
  const manifest = read("showcases/ink-color/manifest.webmanifest");
  const iconSvg = read("showcases/ink-color/icon.svg");

  // App-first layout order
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Required wiring hooks & declarative dialog
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/ink-color\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/ink\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Zero camera/mic/geolocation APIs
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["ink-color-core.mjs", coreJs],
    ["compositor-worker.js", compJs],
  ]) {
    assert.doesNotMatch(src, /getUserMedia|MediaRecorder|AudioWorklet|geolocation/i, `${name} must not use media/geo APIs`);
    assert.doesNotMatch(src, /\.(innerHTML|outerHTML)\b|insertAdjacentHTML\b/, `${name} must not use unsafe HTML sinks`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain @version: prose punctuation`);
  }

  // NON_LITERAL_STAGE_PATTERNS compliance
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [["app.js", appJs], ["ink-color-core.mjs", coreJs], ["compositor-worker.js", compJs]]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero raw hex literals in CSS, HTML, manifest, SVG, or JS
  for (const [name, src] of [
    ["styles.css", css],
    ["index.html", html],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["ink-color-core.mjs", coreJs],
    ["compositor-worker.js", compJs],
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // CSS guardrails: zero dashed borders, zero 999px/9999px pills, zero --ok/--err, mandatory [hidden] rule
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b9999?px\b/, "styles.css must not use 999px pill soup");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid standalone PWA manifest + local icon.svg
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Ink & Color");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["image/png"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file, valid bounds, AND parses cleanly in vm.Script
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.ok(panels.length >= 6, `expected >= 6 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const lines = readFileSync(abs, "utf8").split("\n");
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(start >= 1 && end >= start && end <= lines.length, `invalid data-lines ${start}-${end} for ${src}`);
    const slice = lines.slice(start - 1, end).join("\n").replace(/^\s*export\s+(default\s+)?/gm, "");
    assert.doesNotThrow(() => new vm.Script(slice), `show-code slice not balanced in vm.Script: ${src}:${start}-${end}`);
  }

  // Live-captured 1080x720 WebP thumbnail + reports/w28-ink-color-wiring.json match exact sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/ink-color.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/ink-color.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000, "ink-color.webp must be a real captured WebP image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w28-ink-color-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w28-ink-color-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.ok(wiring.imageProvenanceLedgerEntry.provenance.sourceUrl.startsWith("https://commons.wikimedia.org/"));
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 7);
  assert.equal(
    wiring.workerSubdomainEntry.permissionsPolicy,
    "camera=(), microphone=(), geolocation=()",
  );
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "MAGIC_CANVAS_FILE_HANDLERS");
  assert.equal(wiring.workerSubdomainEntry.themeColor, "#3f35e8");
  assert.equal(wiring.workerSubdomainEntry.backgroundColor, "#f9f8f4");
  assert.equal(wiring.wranglerRoute.pattern, "ink.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="vision"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/ink-color\.webp/);
  assert.doesNotMatch(wiring.showcasesIndexCardHtml, /@\d+\.\d+\.\d+:/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:ink-color");

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/ink-color/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
