// Comprehensive browser-free unit & structural contract tests for
// /showcases/geo-detective/ (Wave 27 Signature Showcase #38: Photo Geo-Detective, where.webai.show).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  GEO_GALLERY,
  getScenePreset,
  MAP_HEIGHT,
  MAP_WIDTH,
  projectLatLon,
  ringToSvgPath,
  SCENE_PRESETS,
  unprojectXY,
  WORLD_LANDMASSES,
} from "../showcases/geo-detective/geo-gallery.mjs";
import {
  applyPrivacyDefenseToRgba,
  AUDIT_CARD_HEIGHT,
  AUDIT_CARD_WIDTH,
  buildAuditReportJson,
  CLIP_IMAGE_SIZE,
  computeClipCropRect,
  countNonFinite,
  evaluateGeoPrivacyRisk,
  formatCoordinates,
  formatDistanceKm,
  GEOCLIP_LOCATION_SIZE_MB,
  GEOCLIP_LOGIT_SCALE,
  GEOCLIP_MODEL_ID,
  GEOCLIP_TOTAL_SIZE_MB,
  GEOCLIP_VISION_SIZE_MB,
  getPrivacyDefense,
  haversineKm,
  injectDemoExifJpeg,
  inspectImageMetadata,
  l2Normalize,
  PRIVACY_DEFENSES,
  QWEN35_MODEL_ID,
  QWEN35_SIZE_MB,
  rankGalleryMatches,
  renderAuditCardCanvas,
  rgbaToClipFloat32CHW,
  sanitizeReportText,
} from "../showcases/geo-detective/geo-core.mjs";
import {
  isDisposedError,
  registerGeoDetectiveWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/geo-detective/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/geo-detective");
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

// ── 1. Curated Global Coordinate Gallery, Vector Cartography & Rights-Cleared Scenes ──

test("curated 180-anchor global gallery, zero-network vector coastlines, and rights-cleared zero-person scenes", () => {
  assert.equal(GEOCLIP_MODEL_ID, "Xenova/geoclip-large-patch14");
  assert.equal(QWEN35_MODEL_ID, "onnx-community/Qwen3.5-0.8B-ONNX");
  assert.equal(
    GEOCLIP_TOTAL_SIZE_MB,
    Number((GEOCLIP_LOCATION_SIZE_MB + GEOCLIP_VISION_SIZE_MB).toFixed(1)),
  );
  assert.equal(GEOCLIP_TOTAL_SIZE_MB, 208.1);
  assert.equal(QWEN35_SIZE_MB, 666.1);

  assert.equal(GEO_GALLERY.length, 180);
  const continents = new Set();
  const ids = new Set();
  for (const pt of GEO_GALLERY) {
    assert.ok(!ids.has(pt.id), `duplicate gallery id: ${pt.id}`);
    ids.add(pt.id);
    assert.ok(pt.lat >= -90 && pt.lat <= 90, `invalid lat for ${pt.id}`);
    assert.ok(pt.lon >= -180 && pt.lon <= 180, `invalid lon for ${pt.id}`);
    continents.add(pt.continent);
  }
  assert.equal(continents.size, 6, "gallery must span all 6 inhabited continents");

  // Equirectangular projection round-trip + valid SVG paths
  const p = projectLatLon(37.7456, -119.5936, MAP_WIDTH, MAP_HEIGHT);
  const inv = unprojectXY(p.x, p.y, MAP_WIDTH, MAP_HEIGHT);
  assert.ok(Math.abs(inv.lat - 37.7456) < 0.01);
  assert.ok(Math.abs(inv.lon - -119.5936) < 0.01);
  assert.ok(WORLD_LANDMASSES.length >= 20);
  for (const land of WORLD_LANDMASSES) {
    const d = ringToSvgPath(land.ring);
    assert.ok(d.startsWith("M") && d.endsWith("Z"), `invalid SVG path for ${land.id}`);
  }

  // All 5 bundled outdoor scenes exist under media/assets/ with full Commons attributions
  assert.equal(SCENE_PRESETS.length, 5);
  for (const s of SCENE_PRESETS) {
    assert.ok(s.src.startsWith("../../media/assets/"), `scene must reuse media/assets: ${s.src}`);
    assert.ok(existsSync(resolve(DIR, s.src)), `missing scene webp: ${s.src}`);
    assert.ok(existsSync(resolve(DIR, s.fallbackSrc)), `missing scene jpg: ${s.fallbackSrc}`);
    assert.equal(s.depictsPeople, false, `scene must be zero-identifiable-person: ${s.id}`);
    assert.ok(s.attribution.length > 15, `missing attribution for ${s.id}`);
    assert.ok(s.sourceUrl.startsWith("https://commons.wikimedia.org/"), `missing Commons URL for ${s.id}`);
  }
  assert.equal(getScenePreset("unknown").id, "yosemite");
  assert.equal(getPrivacyDefense("unknown").id, "stripped");
  assert.equal(PRIVACY_DEFENSES.length, 4);
});

// ── 2. Binary JPEG/PNG/WebP EXIF & GPS Forensic Parser + Injector Round-Trip ─

test("binary EXIF/GPS forensic parser detects injected JPEG GPS headers and proves clean stripped output", () => {
  // Minimal valid 16-byte JFIF JPEG (SOI + APP0 JFIF + EOI)
  const cleanJpeg = new Uint8Array([
    0xff, 0xd8, 0xff, 0xe0, 0x00, 0x0a, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0xff, 0xd9,
  ]);
  const cleanReport = inspectImageMetadata(cleanJpeg);
  assert.equal(cleanReport.format, "JPEG");
  assert.equal(cleanReport.strippedClean, true);
  assert.equal(cleanReport.exifTagCount, 0);
  assert.equal(cleanReport.gpsTagCount, 0);
  assert.equal(cleanReport.gps, null);

  // Inject real little-endian TIFF APP1 EXIF + GPS DMS coordinates (Yosemite Valley)
  const tainted = injectDemoExifJpeg(cleanJpeg, {
    lat: 37.7456,
    lon: -119.5936,
    make: "PrivacyTest",
    model: "GPS Unit",
  });
  const taintedReport = inspectImageMetadata(tainted);
  assert.equal(taintedReport.format, "JPEG");
  assert.equal(taintedReport.strippedClean, false);
  assert.equal(taintedReport.exifTagCount, 4);
  assert.equal(taintedReport.gpsTagCount, 4);
  assert.ok(taintedReport.gps, "must parse GPS coordinates");
  assert.ok(Math.abs(taintedReport.gps.lat - 37.7456) < 0.001);
  assert.ok(Math.abs(taintedReport.gps.lon - -119.5936) < 0.001);
  assert.ok(taintedReport.tags.some((t) => t.name === "Make" && t.value === "PrivacyTest"));

  // Southern + Eastern hemisphere coordinates (Sydney)
  const sydneyJpeg = injectDemoExifJpeg(cleanJpeg, { lat: -33.8688, lon: 151.2093 });
  const sydneyReport = inspectImageMetadata(sydneyJpeg);
  assert.ok(Math.abs(sydneyReport.gps.lat - -33.8688) < 0.001);
  assert.ok(Math.abs(sydneyReport.gps.lon - 151.2093) < 0.001);

  // Real bundled media/assets/obj-river.webp parses cleanly as WebP
  const realWebp = readFileSync(join(ROOT, "media/assets/obj-river.webp"));
  const webpReport = inspectImageMetadata(realWebp);
  assert.equal(webpReport.format, "WebP");
  assert.equal(webpReport.strippedClean, true);

  // Synthetic PNG with tEXt metadata chunk is detected
  const pngWithText = new Uint8Array([
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
    0x00, 0x00, 0x00, 0x08, // length = 8
    0x74, 0x45, 0x58, 0x74, // "tEXt"
    0x41, 0x75, 0x74, 0x68, 0x6f, 0x72, 0x00, 0x58, // "Author\0X"
    0x00, 0x00, 0x00, 0x00, // CRC placeholder
  ]);
  const pngReport = inspectImageMetadata(pngWithText);
  assert.equal(pngReport.format, "PNG");
  assert.equal(pngReport.strippedClean, false);
  assert.equal(pngReport.commentCount, 1);
});

// ── 3. CLIP Preprocessing, Privacy Defense Transforms & GeoCLIP Risk Math ────

test("CLIP float32 normalization, privacy defense transforms, haversine math, ranking & risk verdicts", () => {
  const rgba = new Uint8ClampedArray(CLIP_IMAGE_SIZE * CLIP_IMAGE_SIZE * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = 200;
    rgba[i + 1] = 120;
    rgba[i + 2] = 60;
    rgba[i + 3] = 255;
  }
  const chw = rgbaToClipFloat32CHW(rgba, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE);
  assert.equal(chw.length, 3 * CLIP_IMAGE_SIZE * CLIP_IMAGE_SIZE);
  assert.equal(countNonFinite(chw), 0);

  const cropFull = computeClipCropRect(1600, 800, "stripped");
  assert.deepEqual(cropFull, { sx: 400, sy: 0, sw: 800, sh: 800 });
  const cropTight = computeClipCropRect(1600, 800, "center-crop");
  assert.equal(cropTight.sw, 440);

  const gray = applyPrivacyDefenseToRgba(rgba.subarray(0, 16 * 16 * 4), 16, 16, "grayscale");
  assert.equal(gray[0], gray[1]);
  assert.equal(gray[1], gray[2]);
  const blurred = applyPrivacyDefenseToRgba(rgba.subarray(0, 32 * 32 * 4), 32, 32, "border-blur");
  assert.equal(blurred.length, 32 * 32 * 4);

  // Haversine sanity: NYC -> London ~= 5,570 km
  const nycLon = haversineKm(40.7128, -74.006, 51.5074, -0.1278);
  assert.ok(nycLon > 5500 && nycLon < 5650, `unexpected NYC-London distance: ${nycLon}`);
  assert.equal(formatDistanceKm(0.45), "450 m");
  assert.equal(formatDistanceKm(42.3), "42.3 km");
  assert.equal(formatCoordinates(37.7456, -119.5936), "37.746° N, 119.594° W");

  // Ranking & privacy risk engine on synthetic normalized embeddings
  const dim = 4;
  const subGallery = GEO_GALLERY.slice(0, 5);
  const locMat = new Float32Array(subGallery.length * dim);
  locMat.set(l2Normalize([1, 0, 0, 0]), 0);
  locMat.set(l2Normalize([0.7, 0.7, 0, 0]), 4);
  locMat.set(l2Normalize([0, 1, 0, 0]), 8);
  locMat.set(l2Normalize([0, 0, 1, 0]), 12);
  locMat.set(l2Normalize([0, 0, 0, 1]), 16);

  const imgStrong = l2Normalize([0.99, 0.05, 0, 0]);
  const rankedStrong = rankGalleryMatches(imgStrong, locMat, subGallery, {
    topK: 5,
    logitScale: GEOCLIP_LOGIT_SCALE,
  });
  assert.equal(rankedStrong.ranked[0].id, subGallery[0].id);
  assert.ok(rankedStrong.ranked[0].probPct > 95);

  const riskHigh = evaluateGeoPrivacyRisk(rankedStrong.ranked, {
    entropyNorm: rankedStrong.entropyNorm,
    referenceGps: { lat: subGallery[0].lat, lon: subGallery[0].lon },
  });
  assert.equal(riskHigh.riskLevel, "high");
  assert.equal(riskHigh.riskTone, "bad");
  assert.equal(riskHigh.referenceErrorKm, 0);

  // Weak / uniform similarity -> Low / Ambiguous Signal
  const lowRanked = subGallery.map((g, i) => ({
    rank: i + 1,
    ...g,
    probability: 0.12,
    probPct: 12,
    cosine: 0.11,
    logit: 4.3,
    distanceFromTop1Km: i * 1500,
  }));
  const riskLow = evaluateGeoPrivacyRisk(lowRanked, { entropyNorm: 0.95 });
  assert.equal(riskLow.riskLevel, "low");
  assert.equal(riskLow.riskTone, "good");
});

// ── 4. OWASP-Safe JSON Report & 1200x760 Audit Card Canvas Renderer ──────────

test("OWASP formula-safe JSON audit report and 1200x760 PNG audit card canvas renderer", () => {
  assert.equal(sanitizeReportText('=HYPERLINK("http://evil")'), '\'=HYPERLINK("http://evil")');
  assert.equal(sanitizeReportText("+SUM(A1:A2)"), "'+SUM(A1:A2)");
  assert.equal(sanitizeReportText("Line1\u0000\nLine2"), "Line1 Line2");

  const json = JSON.parse(
    buildAuditReportJson({
      photoName: "=InjectedPhoto",
      defenseId: "grayscale",
      originalMeta: { format: "JPEG", byteLength: 50000, exifTagCount: 4, gpsTagCount: 4, xmpPresent: false, iptcPresent: false, gps: { lat: 37.7456, lon: -119.5936 } },
      strippedMeta: { format: "JPEG", byteLength: 48000, exifTagCount: 0, gpsTagCount: 0, xmpPresent: false, strippedClean: true },
      ranked: [
        { rank: 1, name: "Yosemite Valley", region: "California", country: "USA", continent: "North America", lat: 37.7456, lon: -119.5936, probPct: 88.7, cosine: 0.321, distanceFromTop1Km: 0 },
      ],
      risk: { riskLevel: "high", riskLabel: "High Location Leak", top1Prob: 0.887, top1Cos: 0.321, top3Mass: 0.98, dispersionKm: 120, referenceErrorKm: 0, summary: "Granite lock" },
      vlmClues: "Granite cliffs and pine trees.",
      diagnostics: { visionMs: 3200, locationMs: 57, vlmMs: 8500, nanCount: 0 },
    }),
  );
  assert.equal(json.schema, "webai.geo-detective-report.v1");
  assert.equal(json.photo.name, "'=InjectedPhoto");
  assert.equal(json.photo.strippedVerification.strippedClean, true);
  assert.equal(json.models.stage1GeoClip.id, GEOCLIP_MODEL_ID);
  assert.equal(json.models.stage2OptionalVlm.id, QWEN35_MODEL_ID);
  assert.equal(json.models.stage2OptionalVlm.ran, true);

  const ops = [];
  const fakeCtx = {
    save: () => ops.push("save"),
    restore: () => ops.push("restore"),
    fillRect: (...a) => ops.push(["fillRect", ...a]),
    strokeRect: (...a) => ops.push(["strokeRect", ...a]),
    drawImage: (...a) => ops.push(["drawImage", ...a]),
    beginPath: () => ops.push("beginPath"),
    moveTo: () => {},
    lineTo: () => {},
    closePath: () => {},
    arc: (...a) => ops.push(["arc", ...a]),
    fill: () => ops.push("fill"),
    stroke: () => ops.push("stroke"),
    fillText: (...a) => ops.push(["fillText", ...a]),
  };
  const rendered = renderAuditCardCanvas(fakeCtx, {
    photoSource: { width: 640, height: 480 },
    photoName: "Yosemite Valley",
    strippedMeta: { strippedClean: true },
    ranked: json.topMatches,
    risk: { riskLabel: "High Location Leak", riskTone: "bad", summary: "Strong match" },
    vlmClues: "**Granite cliffs** in Sierra Nevada.",
  });
  assert.equal(rendered.width, AUDIT_CARD_WIDTH);
  assert.equal(rendered.height, AUDIT_CARD_HEIGHT);
  assert.ok(ops.some((o) => Array.isArray(o) && o[0] === "drawImage"));
  assert.ok(ops.some((o) => Array.isArray(o) && o[0] === "fillText" && o[1].includes("0 EXIF")));
  assert.ok(
    !ops.some((o) => Array.isArray(o) && o[0] === "fillText" && o[1].includes("**")),
    "Audit card must strip raw Markdown asterisks",
  );
});

// ── 5. StageWorkerClient FIFO Lifecycle, Streaming Tokens & WebMCP ──────────

test("StageWorkerClient coalesces load, serializes FIFO requests, streams tokens, handles dispose, and registers WebMCP", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "TestGeo",
    workerUrl: WORKER_URLS.geoclip,
    workerFactory: () => fakeWorker,
    resultTypes: ["result", "probeResult"],
    supportsDispose: true,
  });

  const progress = [];
  const tokens = [];
  client.onToken = (t) => tokens.push(t);
  const p1 = client.load((ev) => progress.push(ev));
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent load calls must coalesce");

  fakeWorker.emit({ type: "progress", p: { progress: 42 } });
  fakeWorker.emit({ type: "token", text: "Granite" });
  assert.equal(progress.length, 1);
  assert.equal(tokens.length, 1);

  fakeWorker.emit({ type: "ready", device: "wasm" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "wasm");
  assert.equal(r2.device, "wasm");

  const req1 = client.request({ type: "geolocate" });
  const req2 = client.request({ type: "probeCoord", lat: 10, lon: 20 });
  assert.equal(fakeWorker.posted.length, 2, "second request must stay queued while first is in-flight");
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, ranked: [] });
  assert.deepEqual((await req1).ranked, []);
  assert.equal(fakeWorker.posted.length, 3, "second request dispatches after first resolves");

  const disposeP = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);

  await yieldToMain();

  // WebMCP tool registration + AbortController teardown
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
  const reg = registerGeoDetectiveWebMcpTools(
    {
      getState: () => ({
        photoName: "Yosemite Valley",
        defenseId: "stripped",
        strippedMeta: { strippedClean: true, exifTagCount: 0, gpsTagCount: 0 },
        risk: { riskLevel: "high", riskLabel: "High Location Leak" },
        ranked: [{ name: "Lake Tahoe", country: "USA", probPct: 63.4, cosine: 0.317 }],
        vlmClues: "Granite cliffs",
      }),
      applySceneOrDefense: ({ sceneId, defenseId }) => ({ ok: true, sceneId, defenseId }),
      exportReportJson: () => '{"schema":"webai.geo-detective-report.v1"}',
    },
    fakeContext,
  );
  assert.deepEqual(reg.registered, [
    "inspect_geo_privacy_audit",
    "select_scene_or_defense",
    "export_geo_audit_report",
  ]);
  const info = await tools.get("inspect_geo_privacy_audit").execute();
  assert.equal(info.exifClean, true);
  assert.equal(info.topMatch.name, "Lake Tahoe");
  assert.equal((await tools.get("select_scene_or_defense").execute({ sceneId: "kashmir" })).ok, true);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, Pin Hygiene, Show-Code, Thumbnail & Wiring Gates ─

test("showcases/geo-detective static invariants: zero .innerHTML, zero hex, zero 999px, zero dashed, exact show-code, thumb & wiring", () => {
  const html = read("showcases/geo-detective/index.html");
  const css = read("showcases/geo-detective/styles.css");
  const appJs = read("showcases/geo-detective/app.js");
  const coreJs = read("showcases/geo-detective/geo-core.mjs");
  const galJs = read("showcases/geo-detective/geo-gallery.mjs");
  const geoWorker = read("showcases/geo-detective/geoclip-worker.js");
  const qwenWorker = read("showcases/geo-detective/qwen35-worker.js");
  const manifest = read("showcases/geo-detective/manifest.webmanifest");
  const iconSvg = read("showcases/geo-detective/icon.svg");

  // App-first ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical route, standalone popover, ?standalone=1, shared loaders & dialogs
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/geo-detective\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/where\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="auditCardDialog"[^>]*closedby="any"/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Local runtime pins scoped strictly to workers
  assert.match(geoWorker, /onnxruntime-web@1\.21\.0/);
  assert.match(qwenWorker, /@huggingface\/transformers@4\.3\.2/);
  for (const [name, src] of [["app.js", appJs], ["geo-core.mjs", coreJs], ["geo-gallery.mjs", galJs]]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not carry CDN URLs`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: tokens`);
  }

  // Zero camera/mic/geolocation hardware APIs & zero external map tile URLs
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["geo-core.mjs", coreJs],
    ["geo-gallery.mjs", galJs],
  ]) {
    assert.doesNotMatch(src, /getUserMedia|MediaRecorder|AudioWorklet|navigator\.geolocation/i, `${name} must stay zero hardware permissions`);
    assert.doesNotMatch(src, /openstreetmap|tile\.|mapbox|cartocdn|googleapis\.com\/maps/i, `${name} must not request external map tiles`);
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
    ["geo-core.mjs", coreJs],
    ["geoclip-worker.js", geoWorker],
    ["qwen35-worker.js", qwenWorker],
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
    ["geo-core.mjs", coreJs],
    ["geo-gallery.mjs", galJs],
    ["geoclip-worker.js", geoWorker],
    ["qwen35-worker.js", qwenWorker],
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
    ["geo-core.mjs", coreJs],
    ["geo-gallery.mjs", galJs],
    ["geoclip-worker.js", geoWorker],
    ["qwen35-worker.js", qwenWorker],
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed borders, zero 999px pill soup, zero --ok/--err, mandatory [hidden] rule
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill soup");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest & SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Geo-Detective");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["image/jpeg"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file with valid data-lines bounds
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.equal(panels.length, 5);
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

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w27-geo-detective-wiring.json
  const thumbPath = join(ROOT, "showcases/thumbs/geo-detective.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/geo-detective.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 10_000, "geo-detective.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w27-geo-detective-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w27-geo-detective-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "licensed");
  assert.equal(
    wiring.workerSubdomainEntry.permissionsPolicy,
    "camera=(), microphone=(), geolocation=()",
  );
  assert.equal(wiring.wranglerRoute.pattern, "where.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/geo-detective\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:geo-detective");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/geo-detective/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
