// Comprehensive browser-free unit & structural contract tests for
// /showcases/street-blur/ (Wave 28 Signature Showcase #45: Street & Dashcam Privacy Blur).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  applyRedactionsToRgba,
  boxContainmentRatio,
  boxIoU,
  buildPrivacyRegions,
  buildRedactionManifestJson,
  classifyOcrText,
  getRedactionMode,
  getScenePreset,
  parsePaddleCharacterDict,
  PPOCRV6_DET_MODEL_ID,
  PPOCRV6_DET_SIZE_MB,
  PPOCRV6_LICENSE,
  PPOCRV6_ORT_VERSION,
  PPOCRV6_REC_MODEL_ID,
  PPOCRV6_REC_SIZE_MB,
  PPOCRV6_TOTAL_SIZE_MB,
  REDACTION_MODES,
  RFDETR_LICENSE,
  RFDETR_MODEL_ID,
  RFDETR_TRANSFORMERS_VERSION,
  RFDETR_WASM_DTYPE,
  RFDETR_WASM_SIZE_MB,
  RFDETR_WEBGPU_DTYPE,
  RFDETR_WEBGPU_SIZE_MB,
  sanitizeManifestText,
  SCENE_PRESETS,
  STAGE_HEIGHT,
  STAGE_WIDTH,
  YUNET_LICENSE,
  YUNET_MODEL_ID,
  YUNET_SIZE_MB,
} from "../showcases/street-blur/street-core.mjs";
import {
  isDisposedError,
  registerStreetBlurWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/street-blur/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/street-blur");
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

// ── 1. Grounded Model Budgets & Zero-Identifiable-Person Starter Plates ──────

test("grounded RF-DETR + PP-OCRv6 + YuNet budgets and zero-identifiable-person scenes", () => {
  assert.equal(RFDETR_MODEL_ID, "onnx-community/rfdetr_nano-ONNX");
  assert.equal(RFDETR_TRANSFORMERS_VERSION, "4.3.2");
  assert.equal(RFDETR_WEBGPU_DTYPE, "q4");
  assert.equal(RFDETR_WASM_DTYPE, "int8");
  assert.equal(RFDETR_WEBGPU_SIZE_MB, 25.0);
  assert.equal(RFDETR_WASM_SIZE_MB, 28.8);
  assert.equal(RFDETR_LICENSE, "Apache-2.0");

  assert.equal(PPOCRV6_DET_MODEL_ID, "PaddlePaddle/PP-OCRv6_small_det_onnx");
  assert.equal(PPOCRV6_REC_MODEL_ID, "PaddlePaddle/PP-OCRv6_small_rec_onnx");
  assert.equal(PPOCRV6_ORT_VERSION, "1.21.0");
  assert.equal(PPOCRV6_DET_SIZE_MB, 9.88);
  assert.equal(PPOCRV6_REC_SIZE_MB, 21.16);
  assert.equal(PPOCRV6_TOTAL_SIZE_MB, 31.2);
  assert.equal(PPOCRV6_LICENSE, "Apache-2.0");

  assert.equal(YUNET_MODEL_ID, "opencv/face_detection_yunet");
  assert.equal(YUNET_SIZE_MB, 0.23);
  assert.equal(YUNET_LICENSE, "MIT");

  assert.equal(SCENE_PRESETS.length, 6);
  // First 3 scenes are procedural zero-person Canvas plates (default = dashcam-commute)
  for (let i = 0; i < 3; i++) {
    assert.equal(SCENE_PRESETS[i].kind, "procedural");
    assert.equal(SCENE_PRESETS[i].depictsPeople, false);
    assert.equal(SCENE_PRESETS[i].depictsIdentifiablePerson, false);
  }
  // Last 3 scenes reuse rights-cleared media/assets with zero identifiable people
  for (let i = 3; i < 6; i++) {
    const s = SCENE_PRESETS[i];
    assert.equal(s.kind, "asset");
    assert.equal(s.depictsIdentifiablePerson, false);
    assert.ok(s.src.startsWith("../../media/assets/"));
    assert.ok(existsSync(resolve(DIR, s.src)), `missing webp asset: ${s.src}`);
    assert.ok(existsSync(resolve(DIR, s.fallbackSrc)), `missing fallback jpg: ${s.fallbackSrc}`);
    assert.ok(s.sourceUrl.startsWith("https://commons.wikimedia.org/"));
  }

  assert.deepEqual(
    REDACTION_MODES.map((m) => m.id),
    ["pixelate", "blur", "bar", "none"],
  );
  assert.equal(getScenePreset("unknown").id, "dashcam-commute");
  assert.equal(getRedactionMode("unknown").id, "pixelate");
});

// ── 2. PP-OCRv6 Dictionary Parsing, Spatial Classification & Tri-Pass Fusion ─

test("PP-OCRv6 character_dict parser, spatial OCR classifier, and tri-pass region fusion", () => {
  const sampleYml = [
    "PostProcess:",
    "  name: CTCLabelDecode",
    "  character_dict:",
    "  - '!'",
    "  - ''''",
    "  - A",
    "  - '7'",
    "  - \"\\\"\"",
    "OtherKey: true",
  ].join("\n");
  const dict = parsePaddleCharacterDict(sampleYml);
  assert.equal(dict[0], "", "index 0 is CTC blank");
  assert.equal(dict[1], "!");
  assert.equal(dict[2], "'");
  assert.equal(dict[3], "A");
  assert.equal(dict[4], "7");
  assert.equal(dict[5], '"');
  assert.equal(dict[dict.length - 1], " ", "trailing space token");
  assert.throws(() => parsePaddleCharacterDict("Global:\n  model_name: empty"), /character_dict/);

  // Spatial containment & IoU
  const carBox = { x0: 100, y0: 300, x1: 420, y1: 520 };
  const plateBox = { x0: 210, y0: 420, x1: 310, y1: 455 };
  assert.equal(boxContainmentRatio(plateBox, carBox), 1);
  assert.ok(boxIoU(carBox, plateBox) > 0 && boxIoU(carBox, plateBox) < 0.1);

  // OCR classification rules
  assert.equal(classifyOcrText("7TRK492", plateBox, [carBox]).category, "plate");
  assert.equal(classifyOcrText("7TRK492", plateBox, [carBox]).defaultMode, "pixelate");
  assert.equal(classifyOcrText("LDN 64K", { x0: 600, y0: 400, x1: 700, y1: 430 }, []).category, "plate");
  assert.equal(classifyOcrText("418", { x0: 760, y0: 185, x1: 860, y1: 230 }, []).category, "address");
  assert.equal(classifyOcrText("APT 3B", { x0: 280, y0: 260, x1: 380, y1: 300 }, []).category, "address");
  assert.equal(classifyOcrText("OAK AVE", { x0: 20, y0: 120, x1: 190, y1: 165 }, []).category, "sign");
  assert.equal(classifyOcrText("OAK AVE", { x0: 20, y0: 120, x1: 190, y1: 165 }, []).defaultMode, "blur");
  assert.equal(classifyOcrText("STOP", { x0: 840, y0: 220, x1: 910, y1: 280 }, []).defaultMode, "none");

  // Full tri-pass fusion preserves manual zones & orders plates/faces first
  const regions = buildPrivacyRegions({
    imgW: STAGE_WIDTH,
    imgH: STAGE_HEIGHT,
    rfdetrDetections: [
      { label: "car", score: 0.94, box: { xmin: 100, ymin: 300, xmax: 420, ymax: 520 } },
      { label: "stop sign", score: 0.98, box: { xmin: 840, ymin: 210, xmax: 925, ymax: 295 } },
    ],
    ocrLines: [
      { text: "7TRK492", recScore: 0.99, detScore: 0.92, box: plateBox },
      { text: "418", recScore: 0.96, detScore: 0.85, box: { x0: 760, y0: 185, x1: 860, y1: 230 } },
    ],
    yunetFaces: [{ score: 0.88, box: { x: 40, y: 40, w: 60, h: 72 } }],
    existingManual: [
      {
        id: "manual-1",
        stage: "manual",
        category: "manual",
        label: "Manual zone #1",
        score: 1,
        box: { x0: 500, y0: 100, x1: 580, y1: 160 },
        mode: "bar",
      },
    ],
  });
  assert.equal(regions.length, 6);
  assert.equal(regions[0].category, "plate");
  assert.equal(regions[0].mode, "pixelate");
  assert.equal(regions[1].category, "face");
  assert.equal(regions[1].mode, "blur");
  assert.ok(regions.some((r) => r.category === "manual" && r.mode === "bar"));
  assert.ok(regions.some((r) => r.category === "vehicle" && r.mode === "none"));
});

// ── 3. Pixel Redaction Engine (Mosaic / Gaussian Blur / Solid Bar / Keep) ────

test("applyRedactionsToRgba applies pixelate, blur, bar, and keep non-destructively", () => {
  const W = 48;
  const H = 36;
  const src = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      const hi = (x + y) % 2 === 0;
      src[i] = hi ? 240 : 20;
      src[i + 1] = hi ? 200 : 40;
      src[i + 2] = hi ? 180 : 60;
      src[i + 3] = 255;
    }
  }
  const srcSnap = new Uint8ClampedArray(src);

  const res = applyRedactionsToRgba(
    src,
    W,
    H,
    [
      { id: "r1", mode: "pixelate", box: { x0: 4, y0: 4, x1: 16, y1: 16 } },
      { id: "r2", mode: "blur", box: { x0: 20, y0: 4, x1: 36, y1: 16 } },
      { id: "r3", mode: "bar", box: { x0: 4, y0: 20, x1: 18, y1: 30 } },
      { id: "r4", mode: "none", box: { x0: 24, y0: 20, x1: 40, y1: 30 } },
    ],
    { strength: 8, padPx: 0 },
  );

  assert.deepEqual(src, srcSnap, "source RGBA must never be mutated");
  assert.equal(res.appliedCount, 3);
  assert.ok(res.redactedCoveragePct > 10);

  // Pixelate block (4..11, 4..11) has uniform average color
  const pA = (4 * W + 4) * 4;
  const pB = (5 * W + 5) * 4;
  assert.equal(res.rgba[pA], res.rgba[pB]);
  assert.ok(res.rgba[pA] > 100 && res.rgba[pA] < 160);

  // Gaussian blur region smooths checkerboard extremes toward midtone
  const bIdx = (10 * W + 28) * 4;
  assert.ok(res.rgba[bIdx] > 80 && res.rgba[bIdx] < 180);

  // Solid black bar writes archival matte black (17, 19, 24)
  const barIdx = (24 * W + 10) * 4;
  assert.equal(res.rgba[barIdx], 17);
  assert.equal(res.rgba[barIdx + 1], 19);
  assert.equal(res.rgba[barIdx + 2], 24);

  // Unredacted region stays byte-identical to source
  const keepIdx = (24 * W + 30) * 4;
  assert.equal(res.rgba[keepIdx], src[keepIdx]);
});

// ── 4. OWASP-Safe Zero-EXIF Redaction Manifest JSON ──────────────────────────

test("OWASP formula neutralization and zero-EXIF redaction manifest privacy toggle", () => {
  assert.equal(sanitizeManifestText('=HYPERLINK("http://evil")'), '\'=HYPERLINK("http://evil")');
  assert.equal(sanitizeManifestText("+SUM(A1)"), "'+SUM(A1)");
  assert.equal(sanitizeManifestText("-1+2"), "'-1+2");
  assert.equal(sanitizeManifestText("@cmd"), "'@cmd");
  assert.equal(sanitizeManifestText("plate\u0000\n7TRK"), "plate 7TRK");

  const baseArgs = {
    sceneName: "=DashcamClip",
    sourceKind: "procedural",
    width: STAGE_WIDTH,
    height: STAGE_HEIGHT,
    strength: 14,
    padPx: 4,
    rfdetrMeta: { device: "webgpu", dtype: "q4", inferMs: 85 },
    ocrMeta: { detMs: 320, recMs: 140 },
    yunetMeta: { inferMs: 24 },
    regions: [
      { id: "ocr-1", stage: "pp-ocrv6", category: "plate", label: "+7TRK492", mode: "pixelate", score: 0.99, box: { x0: 10, y0: 20, x1: 90, y1: 50 } },
    ],
    nanCount: 0,
  };

  const privateManifest = JSON.parse(buildRedactionManifestJson({ ...baseArgs, includeOcrText: false }));
  assert.equal(privateManifest.schema, "webai.street-blur-redaction-manifest.v1");
  assert.equal(privateManifest.privacyGuarantees.exifStrippedByCanvasReencode, true);
  assert.equal(privateManifest.privacyGuarantees.ocrTextOmittedForPrivacy, true);
  assert.equal(privateManifest.image.name, "'=DashcamClip");
  assert.equal(privateManifest.regions[0].label, "[REDACTED PLATE]");
  assert.equal(privateManifest.integrity.nanCount, 0);

  const rawManifest = JSON.parse(buildRedactionManifestJson({ ...baseArgs, includeOcrText: true }));
  assert.equal(rawManifest.privacyGuarantees.ocrTextOmittedForPrivacy, false);
  assert.equal(rawManifest.regions[0].label, "'+7TRK492");
});

// ── 5. StageWorkerClient FIFO Queue & WebMCP Tool Registration ───────────────

test("StageWorkerClient FIFO queue, dispose teardown, and WebMCP tool registration", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "RfDetrTest",
    workerUrl: WORKER_URLS.rfdetr,
    workerFactory: () => fakeWorker,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent loads coalesce");
  fakeWorker.emit({ type: "ready", device: "webgpu", dtype: "q4" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "webgpu");
  assert.equal(r2.dtype, "q4");

  const req1 = client.request({ type: "detect" });
  const req2 = client.request({ type: "detect" });
  assert.equal(fakeWorker.posted.length, 2, "second request stays queued");
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, detections: [] });
  assert.deepEqual((await req1).detections, []);
  assert.equal(fakeWorker.posted.length, 3, "second request dispatches after first");

  const disposeP = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);

  await yieldToMain();

  const tools = new Map();
  let aborted = false;
  const reg = registerStreetBlurWebMcpTools(
    {
      getState: () => ({
        sceneId: "dashcam-commute",
        sceneName: "Dashcam Commute",
        width: STAGE_WIDTH,
        height: STAGE_HEIGHT,
        rfdetrReady: true,
        rfdetrDevice: "webgpu",
        rfdetrDtype: "q4",
        ocrReady: true,
        yunetReady: true,
        regions: [{ id: "ocr-1", mode: "pixelate" }],
        nanCount: 0,
      }),
      applySceneAndPolicy: async (args) => ({ ok: true, ...args }),
      exportManifestJson: () => '{"schema":"webai.street-blur-redaction-manifest.v1"}',
    },
    {
      registerTool(def, { signal }) {
        tools.set(def.name, def);
        signal.addEventListener("abort", () => { aborted = true; });
      },
    },
  );
  assert.deepEqual(reg.registered, [
    "inspect_street_blur_regions",
    "set_street_blur_scene_and_mode",
    "export_street_blur_manifest",
  ]);
  const info = await tools.get("inspect_street_blur_regions").execute();
  assert.equal(info.totalRegions, 1);
  assert.equal(info.redactedRegions, 1);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, Pin Scoping, vm.Script Show-Code, Thumb & Wiring ─

test("showcases/street-blur static invariants: zero .innerHTML, zero raw hex, isolated 4.3.2 pin, vm.Script show-code, thumb & wiring", () => {
  const html = read("showcases/street-blur/index.html");
  const css = read("showcases/street-blur/styles.css");
  const appJs = read("showcases/street-blur/app.js");
  const coreJs = read("showcases/street-blur/street-core.mjs");
  const scenesJs = read("showcases/street-blur/procedural-scenes.mjs");
  const rfWorkerJs = read("showcases/street-blur/rfdetr-worker.js");
  const ocrWorkerJs = read("showcases/street-blur/ppocrv6-worker.js");
  const redWorkerJs = read("showcases/street-blur/redactor-worker.js");
  const manifest = read("showcases/street-blur/manifest.webmanifest");
  const iconSvg = read("showcases/street-blur/icon.svg");

  // App-first section ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover, ?standalone=1, declarative dialog, shared loader + pack
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/street-blur\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/plates\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Local 4.3.2 pin strictly inside rfdetr-worker.js; ORT 1.21.0 in ppocrv6-worker.js; zero CDNs elsewhere
  assert.match(rfWorkerJs, /const TRANSFORMERS_URL = "https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@4\.3\.2";/);
  assert.match(ocrWorkerJs, /const ORT_URL = "https:\/\/cdn\.jsdelivr\.net\/npm\/onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs";/);
  for (const [name, src] of [
    ["app.js", appJs],
    ["street-core.mjs", coreJs],
    ["procedural-scenes.mjs", scenesJs],
    ["redactor-worker.js", redWorkerJs],
  ]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not hardcode CDN URLs`);
  }

  // Zero camera/mic/geolocation APIs
  for (const [name, src] of [["index.html", html], ["app.js", appJs], ["street-core.mjs", coreJs]]) {
    assert.doesNotMatch(src, /getUserMedia|AudioWorklet|navigator\.geolocation/i, `${name} must stay zero camera/mic/geo`);
  }

  // Literal quoted modelIds & pipeline calls (NON_LITERAL_STAGE_PATTERNS)
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [["app.js", appJs], ["rfdetr-worker.js", rfWorkerJs], ["ppocrv6-worker.js", ocrWorkerJs]]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML, zero raw hex literals across ALL files, zero @version: prose punctuation
  const allText = [
    ["index.html", html],
    ["styles.css", css],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["street-core.mjs", coreJs],
    ["procedural-scenes.mjs", scenesJs],
    ["rfdetr-worker.js", rfWorkerJs],
    ["ppocrv6-worker.js", ocrWorkerJs],
    ["redactor-worker.js", redWorkerJs],
  ];
  for (const [name, src] of allText) {
    assert.doesNotMatch(src, /\.innerHTML\b|outerHTML\b|insertAdjacentHTML\b/, `${name} must not use unsafe HTML sinks`);
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: tokens`);
  }

  // CSS discipline: zero dashed borders, zero 999px pills, zero --ok/--err, mandatory [hidden]
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill bloat");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest with image/* file_handlers & local SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Street Blur");
  assert.ok(parsedManifest.file_handlers[0].accept["image/png"]);
  assert.ok(parsedManifest.file_handlers[0].accept["image/jpeg"]);
  assert.ok(parsedManifest.file_handlers[0].accept["image/webp"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file, is brace-balanced, and parses cleanly in vm.Script
  const panels = [
    ...html.matchAll(/<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(panels.length >= 6, `expected >= 6 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const fileLines = readFileSync(abs, "utf8").split("\n");
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(start >= 1 && end >= start && end <= fileLines.length, `out-of-bounds ${start}-${end} for ${src}`);
    const slice = fileLines.slice(start - 1, end).join("\n");
    const opens = (slice.match(/\{/g) || []).length;
    const closes = (slice.match(/\}/g) || []).length;
    assert.equal(opens, closes, `unbalanced braces in show-code slice ${src}:${start}-${end} (${opens} { vs ${closes} })`);
    const scriptCheck = slice.replace(/^export\s+/gm, "").replace(/^import\s+.*$/gm, "");
    assert.doesNotThrow(() => new vm.Script(scriptCheck), `vm.Script failed on ${src}:${start}-${end}`);
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w28-street-blur-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/street-blur.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/street-blur.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 10000);
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringRaw = read("reports/w28-street-blur-wiring.json");
  assert.doesNotMatch(wiringRaw, /@\d+\.\d+\.\d+:/, "wiring JSON must not contain prose @version: tokens");
  const wiring = JSON.parse(wiringRaw);
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(wiring.workerSubdomainEntry.host, "plates.webai.show");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "MAGIC_CANVAS_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "plates.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="security"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/street-blur\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:street-blur");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/street-blur/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
