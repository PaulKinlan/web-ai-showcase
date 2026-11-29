// Comprehensive browser-free unit & structural contract tests for
// /showcases/room-studio/ (Signature Showcase #29: Room & Scene Material Studio).

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  applyRoomMaterials,
  buildGuardMask,
  buildMaskOverlayRgba,
  buildMaterialSpecJson,
  chooseInitialSurface,
  computeAmbienceDeltas,
  DEFAULT_AMBIENCE_STYLES,
  DFINE_MODEL_ID,
  DFINE_SIZE_MB,
  hslToRgb,
  isDefaultGuardedObject,
  MODEL_DEVICE,
  MODEL_DTYPE,
  PAINT_SWATCHES,
  parseAmbienceQueries,
  parseCssColorToRgb,
  pickSurfaceAtPixel,
  rgbaToRgb,
  rgbCss,
  rgbToColorInputValue,
  rgbToHsl,
  sanitizeSpecText,
  SCENE_PRESETS,
  SEGFORMER_MODEL_ID,
  SEGFORMER_SIZE_MB,
  softmax,
  TINYCLIP_MODEL_ID,
  TINYCLIP_SIZE_MB,
  TOTAL_PACK_SIZE_MB,
} from "../showcases/room-studio/room-math.js";
import {
  registerRoomStudioWebMcpTools,
  renderProceduralLivingRoom,
  RoomWorkerClient,
} from "../showcases/room-studio/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/room-studio");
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

// ── 1. Model Metadata, Scene Presets & Paint Swatches ────────────────────────

test("grounded 3-model CPU WASM budget (~64.55 MB) and verified media/assets presets", () => {
  assert.equal(SEGFORMER_MODEL_ID, "Xenova/segformer-b2-finetuned-ade-512-512");
  assert.equal(DFINE_MODEL_ID, "onnx-community/dfine_s_obj365-ONNX");
  assert.equal(TINYCLIP_MODEL_ID, "onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX");
  assert.equal(MODEL_DEVICE, "wasm");
  assert.equal(MODEL_DTYPE, "q8");
  assert.equal(
    TOTAL_PACK_SIZE_MB,
    Number((SEGFORMER_SIZE_MB + DFINE_SIZE_MB + TINYCLIP_SIZE_MB).toFixed(2)),
  );
  assert.ok(TOTAL_PACK_SIZE_MB > 60 && TOTAL_PACK_SIZE_MB < 70);

  assert.equal(SCENE_PRESETS.length, 4);
  const photoPresets = SCENE_PRESETS.filter((p) => p.kind === "photo");
  assert.equal(photoPresets.length, 3);
  for (const p of photoPresets) {
    assert.ok(existsSync(resolve(DIR, p.src)), `missing scene asset: ${p.src}`);
    assert.ok(
      existsSync(resolve(DIR, p.fallbackSrc)),
      `missing fallback scene asset: ${p.fallbackSrc}`,
    );
    assert.ok(p.attribution.length > 5);
  }
  assert.ok(SCENE_PRESETS.some((p) => p.kind === "procedural"));

  assert.equal(PAINT_SWATCHES.length, 12);
  for (const sw of PAINT_SWATCHES) {
    assert.equal(sw.rgb.length, 3);
    assert.match(rgbCss(sw.rgb), /^rgb\(\d+ \d+ \d+\)$/);
    assert.deepEqual(parseCssColorToRgb(rgbToColorInputValue(sw.rgb)), [...sw.rgb]);
  }
});

// ── 2. Color Conversion, Guard Mask & Luminance-Preserving Paint Math ────────

test("HSL roundtrip, white-flattened rgbaToRgb, furniture guard protection, and luminance preservation", () => {
  const samples = [
    [220, 180, 140],
    [98, 134, 122],
    [66, 78, 128],
    [240, 240, 240],
    [35, 35, 35],
  ];
  for (const [r, g, b] of samples) {
    const [h, s, l] = rgbToHsl(r, g, b);
    const [r2, g2, b2] = hslToRgb(h, s, l);
    assert.ok(Math.abs(r - r2) <= 2 && Math.abs(g - g2) <= 2 && Math.abs(b - b2) <= 2);
  }

  // rgbaToRgb white-flattens semi-transparent pixels
  const flat = rgbaToRgb(new Uint8ClampedArray([0, 0, 0, 128, 100, 150, 200, 255]));
  assert.equal(flat.length, 6);
  assert.ok(flat[0] >= 126 && flat[0] <= 129);
  assert.deepEqual([...flat.slice(3)], [100, 150, 200]);

  // 4x4 image: top two rows are wall (class 0) with different luminance; bottom rows are floor (class 3)
  const w = 4;
  const h = 4;
  const src = new Uint8ClampedArray(w * h * 4);
  const labelIds = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const o = i * 4;
      labelIds[i] = y < 2 ? 0 : 3;
      const lum = y === 0 ? 210 : y === 1 ? 110 : 140;
      src[o] = lum;
      src[o + 1] = lum;
      src[o + 2] = lum;
      src[o + 3] = 255;
    }
  }

  // Guard box covers (0,0)-(1,0) -> 2 pixels protected from wall paint
  const detections = [
    { id: "obj-0", label: "Lamp", score: 0.85, box: { xmin: 0, ymin: 0, xmax: 1, ymax: 0 } },
    { id: "obj-1", label: "Pillow", score: 0.15, box: { xmin: 2, ymin: 0, xmax: 3, ymax: 0 } },
  ];
  const guardMask = buildGuardMask(w, h, detections, {
    enabledIds: new Set(["obj-0", "obj-1"]),
    paddingPx: 0,
    threshold: 0.25,
  });
  assert.equal(guardMask[0], 1);
  assert.equal(guardMask[1], 1);
  assert.equal(guardMask[2], 0, "below-threshold detection must not guard pixels");

  const edits = new Map([[0, { rgb: [98, 166, 122], opacity: 0.9, lightness: 0, saturation: 1 }]]);
  const res = applyRoomMaterials(src, w, h, {
    labelIds,
    surfaceEdits: edits,
    guardMask,
    guardEnabled: true,
    warmth: 0,
    contrast: 0,
  });

  assert.equal(res.pixelsGuarded, 2);
  assert.equal(res.pixelsModified, 6);
  // Guarded pixel (0,0) must remain strictly untouched (210, 210, 210)
  assert.deepEqual([...res.editedRgba.slice(0, 3)], [210, 210, 210]);
  // Unguarded wall pixel (2,0) must shift strongly green while staying brighter than darker wall row (2,1)
  const brightWallG = res.editedRgba[(0 * w + 2) * 4 + 1];
  const brightWallR = res.editedRgba[(0 * w + 2) * 4];
  const darkWallG = res.editedRgba[(1 * w + 2) * 4 + 1];
  assert.ok(brightWallG > brightWallR + 15, "wall pixel should take green paint hue");
  assert.ok(
    brightWallG > darkWallG + 20,
    "luminance-preserving blend must preserve shadow hierarchy",
  );
  // Floor pixel (0,2) must stay untouched
  assert.deepEqual([...res.editedRgba.slice((2 * w) * 4, (2 * w) * 4 + 3)], [140, 140, 140]);

  // Surface picking & mask overlay
  const classes = [
    { id: 0, label: "wall", coverage: 0.5, pixels: 8 },
    { id: 3, label: "floor", coverage: 0.5, pixels: 8 },
  ];
  assert.equal(chooseInitialSurface(classes).label, "wall");
  assert.equal(pickSurfaceAtPixel(labelIds, w, h, 3, 3, classes).label, "floor");
  assert.equal(isDefaultGuardedObject("Lamp"), true);
  assert.equal(isDefaultGuardedObject("UnknownThing"), false);

  const maskOverlay = buildMaskOverlayRgba(src, labelIds, w, h, 0);
  assert.equal(maskOverlay.length, src.length);
  assert.equal(maskOverlay[3], 255);
});

// ── 3. TinyCLIP Ambience Deltas & OWASP-Safe Material Spec JSON ──────────────

test("ambience query parsing, signed deltas, softmax, and OWASP-safe Material Spec JSON", () => {
  const queries = parseAmbienceQueries("Warm studio, warm studio; Coastal bright\nMinimalist");
  assert.deepEqual(queries, ["Warm studio", "Coastal bright", "Minimalist"]);
  assert.deepEqual(parseAmbienceQueries("   "), [...DEFAULT_AMBIENCE_STYLES]);

  const probs = softmax([2, 1, 0]);
  assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1) < 1e-6);
  assert.ok(probs[0] > probs[1] && probs[1] > probs[2]);

  const deltas = computeAmbienceDeltas(
    [
      { label: "Vintage heritage room", score: 0.62 },
      { label: "Scandinavian minimalist room", score: 0.18 },
    ],
    [
      { label: "Vintage heritage room", score: 0.41 },
      { label: "Scandinavian minimalist room", score: 0.39 },
    ],
  );
  assert.equal(deltas.length, 2);
  const scandi = deltas.find((d) => d.label === "Scandinavian minimalist room");
  const vintage = deltas.find((d) => d.label === "Vintage heritage room");
  assert.equal(scandi.direction, "up");
  assert.equal(scandi.deltaPct, 21.0);
  assert.equal(vintage.direction, "down");
  assert.equal(vintage.deltaPct, -21.0);

  // OWASP formula neutralization & control character stripping
  assert.equal(sanitizeSpecText('=HYPERLINK("http://evil")'), '\'=HYPERLINK("http://evil")');
  assert.equal(sanitizeSpecText("+cmd|' /C calc'!A0"), "'+cmd|' /C calc'!A0");
  assert.equal(sanitizeSpecText("Sage\u0000\nPlaster"), "Sage Plaster");

  const jsonStr = buildMaterialSpecJson({
    sceneName: "=MaliciousRoom",
    width: 768,
    height: 512,
    warmth: 12,
    contrast: 5,
    classes: [{ id: 0, label: "wall", coverage: 0.34, pixels: 133693 }],
    surfaceEdits: new Map([[0, {
      name: "Sage Plaster",
      finish: "Matte",
      rgb: [146, 166, 146],
      opacity: 0.85,
    }]]),
    detections: [{
      id: "obj-0",
      label: "@Lamp",
      score: 0.91,
      box: { xmin: 10, ymin: 20, xmax: 80, ymax: 120 },
    }],
    enabledGuardIds: new Set(["obj-0"]),
    ambienceDeltas: deltas,
    diagnostics: {
      segformerMs: 420,
      dfineMs: 310,
      tinyclipBeforeMs: 95,
      tinyclipAfterMs: 88,
      nanCount: 0,
    },
  });
  const parsed = JSON.parse(jsonStr);
  assert.equal(parsed.schema, "webai.room-material-spec.v1");
  assert.equal(parsed.scene.name, "'=MaliciousRoom");
  assert.equal(parsed.furnitureGuard.protectedObjects[0].label, "'@Lamp");
  assert.equal(parsed.models.segmentation.id, SEGFORMER_MODEL_ID);
  assert.equal(parsed.models.furnitureGuard.id, DFINE_MODEL_ID);
  assert.equal(parsed.models.ambienceScoring.id, TINYCLIP_MODEL_ID);
  assert.equal(parsed.appliedMaterials[0].swatchName, "Sage Plaster");
});

// ── 4. Procedural Living Room, Worker Client & WebMCP Tools ──────────────────

test("procedural living room renderer draws cleanly and RoomWorkerClient isolates stage disposal", async () => {
  const calls = [];
  const fakeGrad = { addColorStop: (...a) => calls.push(["stop", ...a]) };
  const fakeCtx = {
    createLinearGradient: () => fakeGrad,
    fillRect: (...a) => calls.push(["fillRect", ...a]),
    strokeRect: (...a) => calls.push(["strokeRect", ...a]),
    beginPath: () => calls.push(["beginPath"]),
    moveTo: () => {},
    lineTo: () => {},
    arc: () => {},
    ellipse: () => {},
    closePath: () => {},
    fill: () => calls.push(["fill"]),
    stroke: () => calls.push(["stroke"]),
  };
  renderProceduralLivingRoom(fakeCtx, 768, 512);
  assert.ok(calls.length > 20, "procedural renderer should emit architectural draw ops");

  // Worker client lifecycle & per-stage disposal
  const fakeWorker = createFakeWorker();
  const client = new RoomWorkerClient(() => fakeWorker);
  const progressEvents = [];
  const segLoad = client.loadStage("segformer", (p) => progressEvents.push(p));
  const dfineLoad = client.loadStage("dfine");
  assert.equal(fakeWorker.posted.length, 2);

  fakeWorker.emit({
    type: "progress",
    stage: "segformer",
    p: { status: "progress", loaded: 50, total: 100 },
  });
  assert.equal(progressEvents.length, 1);

  // Dispose segformer while dfine is still pending -> segformer rejects with disposed=true, dfine still resolves!
  const disposeP = client.disposeStage("segformer", "segformer released");
  await assert.rejects(segLoad, (err) => err.disposed === true);
  const disposeMsg = fakeWorker.posted.find((m) => m.type === "dispose-stage");
  fakeWorker.emit({ type: "disposed", stage: "segformer", id: disposeMsg.id });
  await disposeP;

  const dfineLoadMsg = fakeWorker.posted.find((m) => m.stage === "dfine");
  fakeWorker.emit({ type: "ready", stage: "dfine", loadId: dfineLoadMsg.loadId });
  const dfineReady = await dfineLoad;
  assert.equal(dfineReady.stage, "dfine");

  client.terminate();
  assert.equal(fakeWorker.terminated, true);
});

test("registerRoomStudioWebMcpTools registers 3 tools with AbortController cleanup", async () => {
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
  const reg = registerRoomStudioWebMcpTools(
    {
      getState: () => ({
        sceneName: "Bedroom Interior",
        width: 768,
        height: 512,
        classes: [{ id: 0, label: "wall", coverage: 0.35 }],
        detections: [{ id: "obj-0", label: "Lamp", score: 0.8 }],
        guardThreshold: 0.28,
        enabledGuardIds: new Set(["obj-0"]),
        ambienceDeltas: [],
      }),
      applyMaterial: ({ surface, swatchId }) => ({ ok: true, surface, swatchId }),
      exportSpec: () => '{"schema":"webai.room-material-spec.v1"}',
    },
    fakeContext,
  );

  assert.deepEqual(reg.registered, [
    "inspect_room_surfaces",
    "apply_surface_material",
    "export_material_spec",
  ]);
  const inspected = await tools.get("inspect_room_surfaces").execute();
  assert.equal(inspected.surfaces[0].label, "wall");
  const applied = await tools.get("apply_surface_material").execute({
    surface: "wall",
    swatchId: "sage-plaster",
  });
  assert.equal(applied.ok, true);
  const spec = await tools.get("export_material_spec").execute();
  assert.match(spec.spec, /room-material-spec/);

  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 5. Static Design-System, App-First Layout, Show-Code & Critique Contracts ──

test("showcases/room-studio static invariants: app-first layout, zero .innerHTML, zero hex, zero dashed, exact show-code", () => {
  const html = read("showcases/room-studio/index.html");
  const css = read("showcases/room-studio/styles.css");
  const appJs = read("showcases/room-studio/app.js");
  const workerJs = read("showcases/room-studio/worker.js");
  const mathJs = read("showcases/room-studio/room-math.js");
  const manifest = read("showcases/room-studio/manifest.webmanifest");
  const iconSvg = read("showcases/room-studio/icon.svg");

  // App-first ordering: primary studio workspace comes BEFORE tucked #engine-models
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(
    wsPos > 0 && engPos > wsPos && aboutPos > engPos,
    "workspace must precede #engine-models and #about-code",
  );

  // Standalone PWA target & canonical URL
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/room-studio\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/room\.webai\.show"/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /hydrateShowCode/);

  // Shared runtime pin + tucked pack + NON_LITERAL_STAGE_PATTERNS compliance
  assert.match(workerJs, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerJs, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/);
  assert.match(appJs, /tuckIndividual:\s*true/);

  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (
    const [name, src] of [
      ["app.js", appJs],
      ["worker.js", workerJs],
      ["room-math.js", mathJs],
    ]
  ) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }
  for (const sm of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(sm[1]);
      assert.equal(m, null, `non-literal stage load in index.html script: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML anywhere in showcase JS/HTML
  for (
    const [name, src] of [
      ["index.html", html],
      ["app.js", appJs],
      ["worker.js", workerJs],
      ["room-math.js", mathJs],
    ]
  ) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
  }

  // Zero raw hex literals anywhere in CSS, HTML, manifest, SVG, or JS
  for (
    const [name, src] of [
      ["styles.css", css],
      ["index.html", html],
      ["manifest.webmanifest", manifest],
      ["icon.svg", iconSvg],
      ["app.js", appJs],
      ["worker.js", workerJs],
      ["room-math.js", mathJs],
    ]
  ) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed buttons & mandatory [hidden] rule in styles.css
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");

  // Valid manifest JSON & SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Room Studio");
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file with valid data-lines range
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.ok(panels.length >= 4, `expected >= 4 show-code panels, got ${panels.length}`);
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

  // Thumbnail exists & is non-empty WebP
  const thumbPath = join(ROOT, "showcases/thumbs/room-studio.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/room-studio.webp must exist");
  assert.ok(statSync(thumbPath).size > 5000, "room-studio.webp must be a real captured image");

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/room-studio/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
