// Comprehensive Node 22 unit & structural contract tests for
// /showcases/wardrobe-lab/ (Wave 28 Signature Showcase #43: Wardrobe & Outfit Stylist, outfit.webai.show).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  applyGarmentStylesToRgba,
  buildRadarPolygonPoints,
  buildWardrobeSpecJson,
  CAPSULE_RECIPES,
  CLOTHES_CLASSES,
  computeStyleShiftTable,
  countNonFinite,
  createDefaultZoneStyle,
  FABRIC_SWATCHES,
  FASHIONSIGLIP_MODEL_ID,
  FASHIONSIGLIP_WASM_SIZE_MB,
  FASHIONSIGLIP_WEBGPU_SIZE_MB,
  GARMENT_ZONES,
  getZoneById,
  getZoneForClassIndex,
  isLockedClassIndex,
  LOCKED_CLASS_INDICES,
  LOOKBOOK_HEIGHT,
  LOOKBOOK_WIDTH,
  oklchToCss,
  oklchToSrgb,
  polygonPointsAttr,
  renderLookbookCardCanvas,
  sanitizeSpecText,
  SEGFORMER_MODEL_ID,
  SEGFORMER_SIZE_MB,
  softmaxScaled,
  srgbToOklch,
  STYLE_TAGS,
  summarizeSegmentationZones,
  swatchPreviewRgb,
} from "../showcases/wardrobe-lab/wardrobe-core.mjs";
import {
  getOutfitPreset,
  OUTFIT_PRESETS,
} from "../showcases/wardrobe-lab/wardrobe-presets.mjs";
import {
  isDisposedError,
  registerWardrobeWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/wardrobe-lab/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/wardrobe-lab");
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

// ── 1. Grounded Model Metadata, 18-Class Schema, Locked Guards & Zero-Person Presets ──

test("grounded model constants, 18 SegFormer classes, strict locked guards, and zero-person presets", () => {
  assert.equal(SEGFORMER_MODEL_ID, "Xenova/segformer_b0_clothes");
  assert.equal(SEGFORMER_SIZE_MB, 4.4);
  assert.equal(FASHIONSIGLIP_MODEL_ID, "Marqo/marqo-fashionSigLIP");
  assert.equal(FASHIONSIGLIP_WEBGPU_SIZE_MB, 165.0);
  assert.equal(FASHIONSIGLIP_WASM_SIZE_MB, 207.5);

  assert.equal(CLOTHES_CLASSES.length, 18);
  assert.equal(CLOTHES_CLASSES[0], "Background");
  assert.equal(CLOTHES_CLASSES[4], "Upper-clothes");
  assert.equal(CLOTHES_CLASSES[17], "Scarf");

  // Background, Hair, Face, and all limbs MUST be strictly locked
  for (const lockedIdx of [0, 2, 11, 12, 13, 14, 15]) {
    assert.equal(LOCKED_CLASS_INDICES.has(lockedIdx), true);
    assert.equal(isLockedClassIndex(lockedIdx), true);
    assert.equal(getZoneForClassIndex(lockedIdx), null);
  }
  // Shoes unify Left-shoe (9) + Right-shoe (10)
  assert.equal(getZoneForClassIndex(9)?.id, "shoes");
  assert.equal(getZoneForClassIndex(10)?.id, "shoes");
  assert.equal(getZoneById("upper")?.label, "Top / Jacket");
  assert.equal(GARMENT_ZONES.length, 10);
  assert.equal(FABRIC_SWATCHES.length, 10);
  assert.equal(CAPSULE_RECIPES.length, 4);
  assert.equal(STYLE_TAGS.length, 6);

  // All 5 presets are zero-person; bundled media assets exist
  assert.equal(OUTFIT_PRESETS.length, 5);
  assert.equal(OUTFIT_PRESETS[0].kind, "procedural");
  for (const p of OUTFIT_PRESETS) {
    assert.equal(p.depictsPeople, false, `preset ${p.id} must be zero-person`);
    assert.equal(p.depictsIdentifiablePerson, false, `preset ${p.id} must have zero identifiable people`);
    if (p.kind === "asset") {
      assert.ok(p.src.startsWith("../../media/assets/"));
      assert.ok(existsSync(resolve(DIR, p.src)), `missing asset ${p.src}`);
      assert.ok(existsSync(resolve(DIR, p.fallbackSrc)), `missing fallback ${p.fallbackSrc}`);
      assert.ok(p.sourceUrl?.startsWith("https://commons.wikimedia.org/"));
    }
  }
  assert.equal(getOutfitPreset("nonexistent").id, "atelier-blazer");
});

// ── 2. Exact OKLCH Color-Space Math, Matte/Satin Sheen & Strict Skin/BG Lock ─

test("OKLCH round-trip accuracy, luminance-preserving garment dye, sheen finish, and strict skin/BG pixel lock", () => {
  // sRGB <-> OKLCH round-trip within <= 2/255 across key editorial colors
  for (const [r, g, b] of [
    [44, 68, 114],
    [188, 92, 58],
    [92, 104, 68],
    [235, 229, 217],
    [28, 28, 32],
  ]) {
    const { L, C, H } = srgbToOklch(r, g, b);
    assert.ok(Number.isFinite(L) && Number.isFinite(C) && Number.isFinite(H));
    const [r2, g2, b2] = oklchToSrgb(L, C, H);
    assert.ok(Math.abs(r - r2) <= 2 && Math.abs(g - g2) <= 2 && Math.abs(b - b2) <= 2);
  }
  assert.match(oklchToCss(0.55, 0.14, 262), /^oklch\(55\.0% 0\.140 262deg\)$/);
  assert.match(swatchPreviewRgb(FABRIC_SWATCHES[0]), /^rgb\(\d+ \d+ \d+\)$/);

  // 4x2 synthetic outfit buffer:
  // row 0: Background (0), Face (11), Hair (2), Left-arm (14) -> ALL STRICTLY LOCKED
  // row 1: Upper-clothes (4) dark fold + bright fold, Pants (6), Left-shoe (9) -> EDITABLE
  const width = 4;
  const height = 2;
  const src = new Uint8ClampedArray([
    240, 236, 228, 255, // Background (0)
    210, 168, 142, 255, // Face (11)
    52, 40, 32, 255,    // Hair (2)
    205, 164, 138, 255, // Left-arm (14)
    32, 52, 92, 255,    // Upper-clothes dark fold (4)
    78, 108, 162, 255,  // Upper-clothes light fold (4)
    88, 100, 66, 255,   // Pants (6)
    48, 34, 24, 255,    // Left-shoe (9)
  ]);
  const classMap = new Uint8Array([0, 11, 2, 14, 4, 4, 6, 9]);

  const summary = summarizeSegmentationZones(classMap, width, height, src);
  assert.equal(summary.editableZones.length, 3); // upper, pants, shoes
  assert.equal(summary.lockedZones.length, 4);   // Background, Face, Hair, Left-arm

  const styles = {
    upper: { ...createDefaultZoneStyle("upper"), enabled: true, hue: 38, chroma: 0.15, lightnessShift: 0.02, sheen: 0.5 },
    pants: { ...createDefaultZoneStyle("pants"), enabled: true, hue: 255, chroma: 0.03, lightnessShift: -0.1, sheen: -0.5 },
  };
  const { rgba, modifiedPixels, lockedPixelsPreserved } = applyGarmentStylesToRgba({
    sourceRgba: src,
    width,
    height,
    classMap,
    zoneStyles: styles,
    zoneStats: summary.zoneStats,
  });

  assert.equal(modifiedPixels, 3); // 2 upper + 1 pants (shoes untouched because disabled)
  assert.equal(lockedPixelsPreserved, 5); // 4 locked + 1 unstyled shoe

  // Verify EVERY locked pixel (Background, Face, Hair, Left-arm) and unstyled shoe is BIT-FOR-BIT IDENTICAL
  for (const pxIdx of [0, 1, 2, 3, 7]) {
    const o = pxIdx * 4;
    assert.deepEqual(
      Array.from(rgba.subarray(o, o + 4)),
      Array.from(src.subarray(o, o + 4)),
      `pixel ${pxIdx} (class ${classMap[pxIdx]}) must stay bit-locked`,
    );
  }

  // Verify Upper-clothes shifted toward warm terracotta (R > B) AND preserved fold contrast (bright fold > dark fold)
  assert.ok(rgba[4 * 4] > rgba[4 * 4 + 2], "terracotta upper garment must have R > B");
  assert.ok(rgba[5 * 4] > rgba[4 * 4], "bright cloth fold must stay brighter than shadow fold");
});

// ── 3. FashionSigLIP Style Shift Math, SVG Radar Geometry & Lookbook Spec ────

test("FashionSigLIP softmax, Before vs After shift table, SVG radar polygon, OWASP-safe JSON & Lookbook render", () => {
  assert.equal(countNonFinite(new Float32Array([0.1, -0.2, 0.3])), 0);
  assert.equal(countNonFinite(new Float32Array([0.1, Number.NaN, Infinity])), 2);

  const probs = softmaxScaled([0.08, 0.01, -0.02], 100.0);
  const sum = probs.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-6);
  assert.ok(probs[0] > 0.99);

  const before = STYLE_TAGS.map((t, i) => ({ id: t.id, probPct: i === 2 ? 86.5 : 2.7, cosine: i === 2 ? 0.065 : 0.01 }));
  const after = STYLE_TAGS.map((t, i) => ({ id: t.id, probPct: i === 4 ? 94.0 : 1.2, cosine: i === 4 ? 0.078 : 0.005 }));
  const shifts = computeStyleShiftTable(STYLE_TAGS, before, after);
  assert.equal(shifts.length, 6);
  const earthRow = shifts.find((r) => r.id === "earth-tones");
  assert.equal(earthRow.deltaPct, 91.3);

  const pts = buildRadarPolygonPoints(shifts.map((r) => r.afterPct));
  assert.equal(pts.length, 6);
  assert.ok(polygonPointsAttr(pts).split(" ").length === 6);

  // OWASP-safe sanitization strips control characters and angle brackets
  assert.equal(sanitizeSpecText("<script>alert(1)</script>\u0000Atelier"), "scriptalert(1)/scriptAtelier");

  const specStr = buildWardrobeSpecJson({
    outfitName: "Atelier <Blazer>",
    presetId: "atelier-blazer",
    width: 512,
    height: 640,
    editableZones: [{ id: "upper", label: "Top / Jacket", classLabels: ["Upper-clothes"], pct: 15.7, maskRgb: [63, 81, 214] }],
    lockedZones: [{ classIndex: 0, label: "Background", pct: 73.0 }],
    zoneStyles: { upper: { enabled: true, hue: 42, chroma: 0.135, lightnessShift: 0.04, sheen: -0.3 } },
    styleShift: shifts,
    diagnostics: { segformerMs: 504, recolorMs: 18, siglipDevice: "webgpu", siglipDtype: "q4f16", nanCount: 0 },
  });
  const parsed = JSON.parse(specStr);
  assert.equal(parsed.schema, "webai.wardrobe-lab-spec.v1");
  assert.equal(parsed.outfitName, "Atelier Blazer");
  assert.equal(parsed.garments[0].oklch.hueDeg, 42);
  assert.equal(parsed.protectedLockedZones[0].locked, true);

  // Lookbook 1200x760 canvas mock smoke test
  const ops = [];
  const fakeCtx = {
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    font: "",
    fillRect: (...a) => ops.push(["fillRect", ...a]),
    strokeRect: (...a) => ops.push(["strokeRect", ...a]),
    fillText: (...a) => ops.push(["fillText", ...a]),
    drawImage: (...a) => ops.push(["drawImage", ...a]),
    beginPath: () => {},
    moveTo: () => {},
    lineTo: () => {},
    stroke: () => {},
  };
  renderLookbookCardCanvas(fakeCtx, {
    originalSource: { width: 512, height: 640 },
    styledSource: { width: 512, height: 640 },
    outfitName: "Atelier Blazer",
    editableZones: [{ id: "upper", label: "Top / Jacket", pct: 15.7, maskRgb: [63, 81, 214] }],
    zoneStyles: { upper: { enabled: true, hue: 42, chroma: 0.135, lightnessShift: 0.04, sheen: -0.3 } },
    styleShift: shifts,
    siglipMeta: { device: "webgpu", dtype: "q4f16" },
  });
  assert.equal(LOOKBOOK_WIDTH, 1200);
  assert.equal(LOOKBOOK_HEIGHT, 760);
  assert.ok(ops.some((op) => op[0] === "fillText" && String(op[1]).includes("Wardrobe & Outfit Stylist")));
});

// ── 4. FIFO StageWorkerClient Lifecycle & WebMCP Imperative Tool Registration ─

test("StageWorkerClient FIFO queue, dispose teardown, yieldToMain, and WebMCP tool lifecycle", async () => {
  assert.ok(String(WORKER_URLS.segformer).endsWith("segformer-worker.js"));
  assert.ok(String(WORKER_URLS.fashionsiglip).endsWith("fashionsiglip-worker.js"));
  await yieldToMain();

  let fake = null;
  const client = new StageWorkerClient({
    label: "TestSeg",
    workerUrl: WORKER_URLS.segformer,
    resultTypes: ["segmented"],
    workerFactory: () => {
      fake = createFakeWorker();
      return fake;
    },
  });

  const loadP = client.load();
  fake.emit({ type: "ready", device: "wasm", dtype: "q8" });
  const readyInfo = await loadP;
  assert.equal(readyInfo.device, "wasm");

  const r1 = client.request({ type: "segment" });
  const r2 = client.request({ type: "segment" });
  assert.equal(fake.posted.filter((m) => m.type === "segment").length, 1, "FIFO sends one request at a time");
  fake.emit({ type: "segmented", id: fake.posted.at(-1).id, elapsedMs: 500 });
  assert.equal((await r1).elapsedMs, 500);
  assert.equal(fake.posted.filter((m) => m.type === "segment").length, 2);

  const disposeP = client.dispose("Released");
  await assert.rejects(r2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fake.terminated, true);

  // WebMCP tool registration & AbortController cleanup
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
  const reg = registerWardrobeWebMcpTools(
    {
      getState: () => ({
        outfitName: "Atelier Blazer",
        presetId: "atelier-blazer",
        classMap: new Uint8Array(4),
        activeZoneId: "upper",
        editableZones: [{ id: "upper", label: "Top / Jacket", pct: 15.7 }],
        lockedZones: [{ label: "Background", pct: 73.0 }],
        zoneStyles: { upper: { enabled: true } },
        styleShift: [],
      }),
      applyStylingAction: ({ capsuleId }) => ({ ok: true, capsuleId }),
      exportSpecJson: () => '{"schema":"webai.wardrobe-lab-spec.v1"}',
    },
    fakeContext,
  );
  assert.deepEqual(reg.registered, [
    "inspect_wardrobe_outfit",
    "style_garment_zone",
    "export_wardrobe_spec",
  ]);
  const info = await tools.get("inspect_wardrobe_outfit").execute();
  assert.equal(info.segmented, true);
  assert.equal(info.detectedZones[0].id, "upper");
  assert.equal((await tools.get("style_garment_zone").execute({ capsuleId: "earth-linen" })).ok, true);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 5. Static Design-System, Pin Hygiene, Show-Code vm.Script, Thumbnail & Wiring Gates ─

test("showcases/wardrobe-lab static invariants: zero .innerHTML, zero hex, zero 999px, zero dashed, vm.Script show-code, thumb & wiring", () => {
  const html = read("showcases/wardrobe-lab/index.html");
  const css = read("showcases/wardrobe-lab/styles.css");
  const appJs = read("showcases/wardrobe-lab/app.js");
  const coreJs = read("showcases/wardrobe-lab/wardrobe-core.mjs");
  const presetJs = read("showcases/wardrobe-lab/wardrobe-presets.mjs");
  const segWorker = read("showcases/wardrobe-lab/segformer-worker.js");
  const sigWorker = read("showcases/wardrobe-lab/fashionsiglip-worker.js");
  const manifest = read("showcases/wardrobe-lab/manifest.webmanifest");
  const iconSvg = read("showcases/wardrobe-lab/icon.svg");

  // App-first ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical route, standalone popover, ?standalone=1, shared loaders & dialogs
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/wardrobe-lab\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/outfit\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="lookbookDialog"[^>]*closedby="any"/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Local runtime pin scoped strictly to fashionsiglip-worker.js; Stage 1 uses shared ../../lib/webai.js
  assert.match(segWorker, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(sigWorker, /@huggingface\/transformers@4\.3\.2/);
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["wardrobe-core.mjs", coreJs],
    ["wardrobe-presets.mjs", presetJs],
    ["segformer-worker.js", segWorker],
  ]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not carry CDN URLs`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: tokens`);
  }
  assert.doesNotMatch(sigWorker, /@\d+\.\d+\.\d+:/, "fashionsiglip-worker.js must not contain prose @version: tokens");

  // Zero camera/mic/geolocation hardware APIs
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["wardrobe-core.mjs", coreJs],
    ["wardrobe-presets.mjs", presetJs],
  ]) {
    assert.doesNotMatch(src, /getUserMedia|MediaRecorder|AudioWorklet|navigator\.geolocation/i, `${name} must stay zero hardware permissions`);
  }

  // NON_LITERAL_STAGE_PATTERNS compliance
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [
    ["app.js", appJs],
    ["wardrobe-core.mjs", coreJs],
    ["segformer-worker.js", segWorker],
    ["fashionsiglip-worker.js", sigWorker],
  ]) {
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
    ["wardrobe-core.mjs", coreJs],
    ["wardrobe-presets.mjs", presetJs],
    ["segformer-worker.js", segWorker],
    ["fashionsiglip-worker.js", sigWorker],
  ]) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
  }

  // Zero raw hex literals anywhere in showcase files
  for (const [name, src] of [
    ["styles.css", css],
    ["index.html", html],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["wardrobe-core.mjs", coreJs],
    ["wardrobe-presets.mjs", presetJs],
    ["segformer-worker.js", segWorker],
    ["fashionsiglip-worker.js", sigWorker],
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed borders, zero 999px pill soup, zero --ok/--err, mandatory [hidden] rule & 44px range sliders
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill soup");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
  assert.match(css, /input:not\(\[type="hidden"\]\)/);

  // Valid PWA manifest & SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Wardrobe Lab");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["image/webp"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file with exact bounds & vm.Script-balanced JS
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.equal(panels.length, 5);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const lines = readFileSync(abs, "utf8").split("\n");
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(
      start >= 1 && end >= start && end <= lines.length,
      `invalid data-lines ${start}-${end} for ${src} (${lines.length} lines)`,
    );
    const snippet = lines.slice(start - 1, end).join("\n").replace(/^\s*export\s+/, "");
    assert.doesNotThrow(
      () => new vm.Script(snippet),
      `show-code snippet ${src}:${start}-${end} must be syntactically balanced`,
    );
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w28-wardrobe-lab-wiring.json
  const thumbPath = join(ROOT, "showcases/thumbs/wardrobe-lab.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/wardrobe-lab.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 10_000, "wardrobe-lab.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w28-wardrobe-lab-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w28-wardrobe-lab-wiring.json must exist");
  const wiringText = readFileSync(wiringPath, "utf8");
  assert.doesNotMatch(wiringText, /@\d+\.\d+\.\d+:/, "wiring report must not contain prose @version: tokens");
  const wiring = JSON.parse(wiringText);
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(
    wiring.workerSubdomainEntry.permissionsPolicy,
    "camera=(), microphone=(), geolocation=()",
  );
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "MAGIC_CANVAS_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "outfit.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/wardrobe-lab\.webp/);
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="vision"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:wardrobe-lab");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/wardrobe-lab/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
