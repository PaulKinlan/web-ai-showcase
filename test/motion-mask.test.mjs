// Comprehensive browser-free unit & structural contract tests for
// /showcases/motion-mask/ (Wave 27 Signature Showcase #35: Motion Mask — SAM 3 Video Tracker & BiRefNet Studio).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  BIREFNET_DEVICE,
  BIREFNET_DTYPE,
  BIREFNET_INPUT_SIZE,
  BIREFNET_MODEL_ID,
  BIREFNET_SIZE_MB,
  boxBlurRgba,
  buildTelemetryReportJson,
  buildUncompressedZip,
  CLIP_PRESETS,
  compositeEffectFrame,
  computeBirefnetCropBox,
  computeBurstFrameRect,
  crc32Uint8,
  DEFAULT_BURST_FRAMES,
  derivePropagatedPrompts,
  dilateBinaryMask,
  EFFECT_MODES,
  estimateFrameMotionShift,
  extractMaskMetrics,
  featherMaskU8,
  fuseBirefnetAlphaIntoMask,
  getClipPreset,
  getEffectMode,
  rgbaToLumaUint8,
  SAM3_MODEL_ID,
  SAM3_TRANSFORMERS_VERSION,
  SAM3_WASM_DTYPE,
  SAM3_WASM_SIZE_MB,
  SAM3_WEBGPU_DTYPE,
  SAM3_WEBGPU_SIZE_MB,
  sanitizeReportText,
  STAGE_HEIGHT,
  STAGE_WIDTH,
} from "../showcases/motion-mask/motion-core.mjs";
import {
  isDisposedError,
  registerMotionMaskWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/motion-mask/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/motion-mask");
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

// ── 1. Grounded Model Budgets & Zero-Person Rights-Cleared Starter Bursts ────

test("grounded SAM 3 + BiRefNet budgets and zero-person rights-cleared starter clips", () => {
  assert.equal(SAM3_MODEL_ID, "onnx-community/sam3-tracker-ONNX");
  assert.equal(SAM3_TRANSFORMERS_VERSION, "4.3.2");
  assert.equal(SAM3_WEBGPU_DTYPE, "q4f16");
  assert.equal(SAM3_WASM_DTYPE, "q4");
  assert.equal(SAM3_WEBGPU_SIZE_MB, 302.3);
  assert.equal(SAM3_WASM_SIZE_MB, 378.8);

  assert.equal(BIREFNET_MODEL_ID, "studioludens/birefnet-lite-512");
  assert.equal(BIREFNET_DEVICE, "wasm");
  assert.equal(BIREFNET_DTYPE, "fp16");
  assert.equal(BIREFNET_SIZE_MB, 98.5);
  assert.equal(BIREFNET_INPUT_SIZE, 512);

  // All 4 starter clips reference verified zero-person assets under media/assets/
  assert.equal(CLIP_PRESETS.length, 4);
  for (const clip of CLIP_PRESETS) {
    assert.ok(clip.src.startsWith("../../media/assets/"), `clip must reuse media/assets: ${clip.src}`);
    assert.ok(existsSync(resolve(DIR, clip.src)), `missing clip webp: ${clip.src}`);
    assert.ok(existsSync(resolve(DIR, clip.fallbackSrc)), `missing clip jpg: ${clip.fallbackSrc}`);
    assert.doesNotMatch(clip.assetId, /face|person|people|portrait|crowd/i, "starter assets must stay zero-person");
    assert.ok(clip.attribution.length > 10);
    assert.ok(clip.sourceUrl.startsWith("https://commons.wikimedia.org/"));
    assert.ok(Array.isArray(clip.defaultPoints) && clip.defaultPoints.length >= 1);
  }

  assert.deepEqual(
    EFFECT_MODES.map((e) => e.id),
    ["color-pop", "privacy-blur", "cutout", "mask-overlay"],
  );
  assert.equal(getClipPreset("unknown").id, "snow-bike");
  assert.equal(getEffectMode("unknown").id, "color-pop");
});

// ── 2. Burst Framing, Optical Motion Tracker & SAM 3 Prompt Propagation ──────

test("deterministic burst framing, SAD optical shift tracking, mask metrics, and prompt propagation", () => {
  const preset = getClipPreset("snow-bike");
  const r0 = computeBurstFrameRect(0, DEFAULT_BURST_FRAMES, preset.motionProfile, 1600, 1200, STAGE_WIDTH, STAGE_HEIGHT);
  const r5 = computeBurstFrameRect(5, DEFAULT_BURST_FRAMES, preset.motionProfile, 1600, 1200, STAGE_WIDTH, STAGE_HEIGHT);
  assert.ok(r5.sw < r0.sw, "dolly zoom narrows source crop width");
  assert.ok(r5.sx > r0.sx, "pan moves source crop horizontally");
  assert.ok(r0.sx >= 0 && r0.sy >= 0 && r0.sx + r0.sw <= 1600.01 && r0.sy + r0.sh <= 1200.01);

  // Synthesize two 64x48 frames where a bright square shifts by (+8, -4) px
  const W = 64;
  const H = 48;
  const prevRgba = new Uint8ClampedArray(W * H * 4);
  const currRgba = new Uint8ClampedArray(W * H * 4);
  for (let i = 0; i < W * H; i++) {
    prevRgba[i * 4] = prevRgba[i * 4 + 1] = prevRgba[i * 4 + 2] = 30;
    prevRgba[i * 4 + 3] = 255;
    currRgba[i * 4] = currRgba[i * 4 + 1] = currRgba[i * 4 + 2] = 30;
    currRgba[i * 4 + 3] = 255;
  }
  for (let y = 16; y < 30; y++) {
    for (let x = 18; x < 34; x++) {
      const i1 = (y * W + x) * 4;
      prevRgba[i1] = prevRgba[i1 + 1] = prevRgba[i1 + 2] = 235;
      const i2 = ((y - 4) * W + (x + 8)) * 4;
      currRgba[i2] = currRgba[i2 + 1] = currRgba[i2 + 2] = 235;
    }
  }
  const shift = estimateFrameMotionShift(
    rgbaToLumaUint8(prevRgba, W, H),
    rgbaToLumaUint8(currRgba, W, H),
    W,
    H,
    [18, 16, 33, 29],
    18,
  );
  assert.equal(shift.dx, 8, "optical tracker recovers exact +8 px X shift");
  assert.equal(shift.dy, -4, "optical tracker recovers exact -4 px Y shift");

  // Extract mask metrics & propagate prompts forward
  const mask = new Uint8Array(W * H);
  for (let y = 16; y < 30; y++) {
    for (let x = 18; x < 34; x++) mask[y * W + x] = 255;
  }
  const metrics = extractMaskMetrics(mask, W, H, 128);
  assert.equal(metrics.areaPx, 14 * 16);
  assert.deepEqual(metrics.bbox, [18, 16, 33, 29]);
  assert.ok(metrics.anchors.length >= 1);

  const prop = derivePropagatedPrompts(metrics, W, H, shift.dx, shift.dy, 2);
  assert.ok(prop && prop.points.length >= 1 && prop.box.length === 4);
  assert.ok(prop.box[0] < prop.box[2] && prop.box[1] < prop.box[3]);
  assert.ok(prop.points[0].x > metrics.centroid[0] / W, "propagated point shifted right");
  assert.ok(prop.points[0].y < metrics.centroid[1] / H, "propagated point shifted up");
});

// ── 3. BiRefNet ROI Crop, Alpha Fusion & Pixel Compositor Modes ──────────────

test("BiRefNet ROI crop + gated alpha fusion, blur, feather, and all 4 effect modes", () => {
  const W = 40;
  const H = 32;
  const samMask = new Uint8Array(W * H);
  const srcRgba = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      srcRgba[i * 4] = 230;
      srcRgba[i * 4 + 1] = 190;
      srcRgba[i * 4 + 2] = 35;
      srcRgba[i * 4 + 3] = 255;
      if (x >= 10 && x < 30 && y >= 6 && y < 26) samMask[i] = 255;
    }
  }

  const crop = computeBirefnetCropBox([10, 6, 29, 25], W, H, 0.22);
  assert.ok(crop.x >= 0 && crop.y >= 0 && crop.x + crop.w <= W && crop.y + crop.h <= H);

  // Synthetic 16x16 BiRefNet matte with solid interior and zero corners
  const biSize = 16;
  const biAlpha = new Uint8Array(biSize * biSize);
  for (let y = 3; y < 13; y++) {
    for (let x = 3; x < 13; x++) biAlpha[y * biSize + x] = 240;
  }
  const fused = fuseBirefnetAlphaIntoMask(samMask, W, H, biAlpha, biSize, crop, 0.85);
  assert.equal(fused.length, W * H);
  assert.ok(fused[16 * W + 20] > 200, "center remains strong foreground");
  assert.equal(fused[0], 0, "far background outside SAM gate stays zero");

  const dilated = dilateBinaryMask(samMask, W, H, 2);
  assert.equal(dilated[6 * W + 8], 255);
  const feathered = featherMaskU8(samMask, W, H, 1);
  assert.equal(feathered[16 * W + 20], 255);
  const blurred = boxBlurRgba(srcRgba, W, H, 2);
  assert.equal(blurred.length, srcRgba.length);

  // Color Pop preserves yellow foreground & desaturates background
  const pop = compositeEffectFrame(srcRgba, samMask, W, H, { effect: "color-pop", featherPx: 0 });
  const bgJ = 0;
  const fgJ = (16 * W + 20) * 4;
  assert.ok(pop.displayRgba[fgJ] - pop.displayRgba[fgJ + 2] > 150, "subject stays colorful");
  assert.ok(Math.abs(pop.displayRgba[bgJ] - pop.displayRgba[bgJ + 2]) < 15, "background desaturated");

  // Transparent Cutout sets background alpha = 0 in exportRgba while keeping displayRgba opaque
  const cut = compositeEffectFrame(srcRgba, samMask, W, H, { effect: "cutout", featherPx: 0 });
  assert.equal(cut.displayRgba[bgJ + 3], 255);
  assert.equal(cut.exportRgba[bgJ + 3], 0);
  assert.equal(cut.exportRgba[fgJ + 3], 255);

  // Privacy Blur + Mask Overlay execute cleanly
  const pBlur = compositeEffectFrame(srcRgba, samMask, W, H, { effect: "privacy-blur", blurRadius: 4, featherPx: 0 });
  const mOv = compositeEffectFrame(srcRgba, samMask, W, H, { effect: "mask-overlay", featherPx: 0 });
  assert.equal(pBlur.displayRgba.length, srcRgba.length);
  assert.equal(mOv.displayRgba.length, srcRgba.length);
});

// ── 4. Store-Mode ZIP Archive Integrity & OWASP-Safe Telemetry JSON ──────────

test("pure-JS Store-mode ZIP builder CRC32/signatures and OWASP-safe telemetry JSON", () => {
  // Known IEEE 802.3 CRC-32 check vector: "123456789" === 0xcbf43926
  const check = crc32Uint8(new TextEncoder().encode("123456789"));
  assert.equal(check, 0xcbf43926);

  const zip = buildUncompressedZip([
    { name: "frame-01.png", data: new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]) },
    { name: "report.json", data: new TextEncoder().encode('{"ok":true}') },
  ]);
  const dv = new DataView(zip.buffer, zip.byteOffset, zip.byteLength);
  assert.equal(dv.getUint32(0, true), 0x04034b50, "PKZIP local header signature");
  assert.equal(dv.getUint32(zip.byteLength - 22, true), 0x06054b50, "PKZIP EOCD signature");
  assert.equal(dv.getUint16(zip.byteLength - 12, true), 2, "entry count = 2");

  // OWASP formula neutralization
  assert.equal(sanitizeReportText('=HYPERLINK("x")'), '\'=HYPERLINK("x")');
  assert.equal(sanitizeReportText("+SUM(A1)"), "'+SUM(A1)");
  assert.equal(sanitizeReportText("clip\u0000\nname"), "clip name");

  const report = JSON.parse(
    buildTelemetryReportJson({
      clipName: "=EvilClip",
      sourceKind: "starter-burst",
      frameCount: 6,
      width: 640,
      height: 400,
      effectId: "color-pop",
      invertMask: false,
      sam3Device: "webgpu",
      sam3Dtype: "q4f16",
      frames: [{ status: "keyframe", iou: 0.74, areaRatio: 0.202, encodeMs: 1682, decodeMs: 33, polishMs: 3132, polishedAlpha: new Uint8Array(1) }],
      birefnetPolishedCount: 1,
      nanCount: 0,
    }),
  );
  assert.equal(report.schema, "webai.motion-mask-report.v1");
  assert.equal(report.clip.name, "'=EvilClip");
  assert.equal(report.models.stage1Sam3Tracker.id, SAM3_MODEL_ID);
  assert.equal(report.models.stage2BirefnetPolish.id, BIREFNET_MODEL_ID);
  assert.equal(report.integrity.nanCount, 0);
});

// ── 5. StageWorkerClient FIFO Lifecycle & WebMCP Tool Registration ──────────

test("StageWorkerClient FIFO queue, dispose teardown, and WebMCP tool registration", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "SAM3Test",
    workerUrl: WORKER_URLS.sam3,
    workerFactory: () => fakeWorker,
    resultTypes: ["encoded", "segmented"],
    supportsDispose: true,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent loads coalesce");
  fakeWorker.emit({ type: "ready", device: "webgpu", dtype: "q4f16" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "webgpu");
  assert.equal(r2.dtype, "q4f16");

  const req1 = client.request({ type: "encode", frameKey: "f0" });
  const req2 = client.request({ type: "segment", frameKey: "f0" });
  assert.equal(fakeWorker.posted.length, 2, "second request stays queued");
  fakeWorker.emit({ type: "encoded", id: fakeWorker.posted[1].id, cached: false });
  assert.equal((await req1).cached, false);
  assert.equal(fakeWorker.posted.length, 3, "second request dispatches after first");

  const disposeP = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);

  await yieldToMain();

  const tools = new Map();
  let aborted = false;
  const reg = registerMotionMaskWebMcpTools(
    {
      getState: () => ({
        clipName: "Snow Bike Dolly",
        frames: [{ activeMask: new Uint8Array(4), polishedAlpha: new Uint8Array(4) }],
        activeIndex: 0,
        effectId: "color-pop",
        invertMask: false,
        sam3Ready: true,
        sam3Device: "webgpu",
        birefnetReady: true,
        nanCount: 0,
      }),
      applyClipAndEffect: async (args) => ({ ok: true, ...args }),
      exportReport: () => '{"schema":"webai.motion-mask-report.v1"}',
    },
    {
      registerTool(def, { signal }) {
        tools.set(def.name, def);
        signal.addEventListener("abort", () => { aborted = true; });
      },
    },
  );
  assert.deepEqual(reg.registered, [
    "inspect_motion_mask_timeline",
    "set_motion_mask_clip_and_effect",
    "export_motion_mask_report",
  ]);
  const info = await tools.get("inspect_motion_mask_timeline").execute();
  assert.equal(info.trackedFrames, 1);
  assert.equal(info.polishedFrames, 1);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, Pin Scoping, Show-Code, Thumbnail & Wiring Gates

test("showcases/motion-mask static invariants: zero .innerHTML, zero raw hex, local 4.3.2 pin only, balanced show-code, thumb & wiring", () => {
  const html = read("showcases/motion-mask/index.html");
  const css = read("showcases/motion-mask/styles.css");
  const appJs = read("showcases/motion-mask/app.js");
  const coreJs = read("showcases/motion-mask/motion-core.mjs");
  const samWorkerJs = read("showcases/motion-mask/worker.js");
  const biWorkerJs = read("showcases/motion-mask/birefnet-worker.js");
  const compWorkerJs = read("showcases/motion-mask/compositor-worker.js");
  const manifest = read("showcases/motion-mask/manifest.webmanifest");
  const iconSvg = read("showcases/motion-mask/icon.svg");

  // App-first section ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover, ?standalone=1, declarative dialog, shared loader + pack
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/motion-mask\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/sam3\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Local 4.3.2 pin strictly inside worker.js; Stage 2 birefnet-worker.js uses shared ../../lib/webai.js
  assert.match(samWorkerJs, /const TRANSFORMERS_URL = "https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@4\.3\.2";/);
  assert.match(biWorkerJs, /import \{ TRANSFORMERS_URL \} from "\.\.\/\.\.\/lib\/webai\.js";/);
  for (const [name, src] of [["app.js", appJs], ["motion-core.mjs", coreJs], ["birefnet-worker.js", biWorkerJs], ["compositor-worker.js", compWorkerJs]]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not hardcode CDN URLs`);
  }

  // Zero camera/mic capture APIs
  for (const [name, src] of [["index.html", html], ["app.js", appJs], ["motion-core.mjs", coreJs]]) {
    assert.doesNotMatch(src, /getUserMedia|AudioWorklet/i, `${name} must stay zero camera/mic`);
  }

  // Literal quoted modelIds & from_pretrained calls (NON_LITERAL_STAGE_PATTERNS)
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [["app.js", appJs], ["worker.js", samWorkerJs], ["birefnet-worker.js", biWorkerJs]]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML and zero raw hex anywhere
  const allText = [
    ["index.html", html],
    ["styles.css", css],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["motion-core.mjs", coreJs],
    ["worker.js", samWorkerJs],
    ["birefnet-worker.js", biWorkerJs],
    ["compositor-worker.js", compWorkerJs],
  ];
  for (const [name, src] of allText) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: tokens`);
  }

  // CSS discipline: zero dashed borders, zero 999px pills, zero --ok/--err, mandatory [hidden]
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill bloat");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest with video/* + image/* file_handlers & local SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Motion Mask");
  assert.ok(parsedManifest.file_handlers[0].accept["video/*"]);
  assert.ok(parsedManifest.file_handlers[0].accept["image/*"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file with valid, brace-balanced data-lines bounds
  const panels = [
    ...html.matchAll(/<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(panels.length >= 5, `expected >= 5 show-code panels, got ${panels.length}`);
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
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w27-motion-mask-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/motion-mask.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/motion-mask.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 10000);
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiring = JSON.parse(read("reports/w27-motion-mask-wiring.json"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.workerSubdomainEntry.host, "sam3.webai.show");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(), geolocation=()");
  assert.equal(wiring.wranglerRoute.pattern, "sam3.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/motion-mask\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:motion-mask");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/motion-mask/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
