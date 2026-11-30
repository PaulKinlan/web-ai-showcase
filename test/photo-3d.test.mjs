// Unit, worker-lifecycle, camera-abort, export-format and static/design-system contract tests for
// /showcases/photo-3d/ (Photo 3D Studio: Depth Anything V3 Small + Meta EdgeTAM). Browser-free, network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { deflateSync, inflateSync } from "node:zlib";

import {
  applyFocusPlaneDof,
  boxBlurRgba,
  buildCutoutRgba,
  buildPointCloud,
  captureExportSnapshot,
  cinemaWobble,
  clamp,
  clientToNormalized,
  cloudCacheKey,
  colorizeDepthView,
  computeBoundedSize,
  computeDa3Grid,
  computeFittedRect,
  computeMaskBounds,
  computePercentiles,
  crc32,
  DA3_DETAIL_RES,
  DA3_FAST_RES,
  DA3_MODEL_ID,
  DA3_SIZE_MB,
  DEFAULT_VIEW_STATE,
  depthToNearness,
  dimRgba,
  EDGETAM_MODEL_ID,
  EDGETAM_WASM_MB,
  encodePngGray,
  exportStem,
  formatBytes,
  formatHashState,
  getColormapLut,
  getPresetById,
  isSnapshotCurrent,
  normalizeField,
  parallaxShiftFromOrbit,
  parallaxWarp,
  parseHashState,
  parsePlyHeader,
  PRESETS,
  projectOrbitPoint,
  quantizeNearness,
  readIntrinsics,
  renderCutoutScene,
  renderPointCloud,
  resampleFieldBilinear,
  resampleMaskNearest,
  rgbaToRgb,
  serializePlyAscii,
  serializePlyBinary,
  validateImageDimensions,
  VIEW_MODE_IDS,
  warpSourceCoord,
} from "../showcases/photo-3d/photo-3d-core.mjs";
import {
  classifyCameraError,
  createCamGuard,
  driveLoaderElement,
  isDisposedError,
  StageWorkerClient,
  WORKER_URLS,
} from "../showcases/photo-3d/photo-3d.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/photo-3d");
const read = (p) => readFileSync(join(ROOT, p), "utf8");

// ── Fakes ─────────────────────────────────────────────────────────────────────────────────────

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

const tick = () => new Promise((r) => setImmediate(r));

function solidRgba(w, h, rgb) {
  const out = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    out[i * 4] = rgb[0];
    out[i * 4 + 1] = rgb[1];
    out[i * 4 + 2] = rgb[2];
    out[i * 4 + 3] = 255;
  }
  return out;
}

function gradientRgba(w, h) {
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      out[o] = x;
      out[o + 1] = y;
      out[o + 2] = (x + y) & 255;
      out[o + 3] = 255;
    }
  }
  return out;
}

// ── Presets & provenance ──────────────────────────────────────────────────────────────────────

test("presets reuse rights-verified media/assets/ photos tracked in the image-provenance ledger", () => {
  const ledger = JSON.parse(read("image-provenance/ledger.json"));
  const paths = new Set(ledger.entries.flatMap((e) => e.paths || []));
  assert.ok(PRESETS.length >= 6);
  const ids = new Set();
  for (const p of PRESETS) {
    assert.ok(!ids.has(p.id), `duplicate preset ${p.id}`);
    ids.add(p.id);
    for (const path of [p.path, p.thumb]) {
      assert.match(path, /^media\/assets\/[a-z0-9-]+\.(jpg|webp)$/);
      assert.ok(existsSync(join(ROOT, path)), `${path} missing on disk`);
      assert.ok(paths.has(path), `${path} not in image-provenance/ledger.json`);
    }
    assert.ok(p.alt.length > 10 && p.attribution.includes("Wikimedia Commons"));
    assert.ok(p.subject.x > 0 && p.subject.x < 1 && p.subject.y > 0 && p.subject.y < 1);
  }
  assert.equal(getPresetById("obj-cat").label, "Domestic Cat");
  assert.equal(getPresetById("nope"), null);
});

// ── Geometry helpers ──────────────────────────────────────────────────────────────────────────

test("DA3 grid is aspect-preserving 14-px multiples in [140, 518]; bounded size never upscales", () => {
  for (const [w, h] of [[1200, 1600], [1600, 893], [960, 595], [500, 500], [4000, 300]]) {
    for (const base of [DA3_FAST_RES, DA3_DETAIL_RES]) {
      const g = computeDa3Grid(w, h, base);
      assert.equal(g.width % 14, 0);
      assert.equal(g.height % 14, 0);
      assert.ok(g.width >= 140 && g.width <= 518 && g.height >= 140 && g.height <= 518);
      assert.equal(Math.max(g.width, g.height), base);
    }
  }
  const g = computeDa3Grid(1200, 1600, 280);
  assert.deepEqual(g, { width: 210, height: 280 });
  assert.deepEqual(computeBoundedSize(2048, 1024, 1024), { width: 1024, height: 512, scale: 0.5 });
  assert.equal(computeBoundedSize(300, 200, 1024).width, 300);
  assert.throws(() => validateImageDimensions(0, 10), /Invalid image dimensions/);
  assert.throws(() => computeDa3Grid(Number.NaN, 10));
  assert.equal(clamp("x", 0, 1, 0.5), 0.5);
  assert.equal(clamp(9, 0, 1), 1);
});

test("fitted-rect letterboxing maps client coordinates to normalised image coordinates", () => {
  const fit = computeFittedRect(400, 300, 800, 300);
  assert.deepEqual(fit, { x: 200, y: 0, width: 400, height: 300, scale: 1 });
  const rect = { left: 10, top: 20, width: 800, height: 300 };
  const c = clientToNormalized(10 + 200 + 100, 20 + 150, rect, 400, 300);
  assert.equal(c.x, 0.25);
  assert.equal(c.y, 0.5);
  assert.equal(c.inside, true);
  assert.equal(clientToNormalized(15, 30, rect, 400, 300).inside, false);
});

test("percentiles, bilinear resampling, mask resampling and inverse-depth nearness", () => {
  const vals = Float32Array.from({ length: 101 }, (_, i) => i);
  const [p02, p50, p98] = computePercentiles(vals);
  assert.equal(p02, 2);
  assert.equal(p50, 50);
  assert.equal(p98, 98);
  assert.deepEqual(computePercentiles([Number.NaN], [0.5]), [0]);

  const field = Float32Array.from([0, 1, 2, 3]);
  const up = resampleFieldBilinear(field, 2, 2, 4, 4);
  assert.equal(up.length, 16);
  assert.equal(up[0], 0);
  assert.equal(up[15], 3);
  assert.ok(up[5] > 0 && up[5] < 3);

  const mask = Uint8Array.from([1, 0, 0, 1]);
  assert.deepEqual([...resampleMaskNearest(mask, 2, 2, 4, 2)], [1, 1, 0, 0, 0, 0, 1, 1]);

  const depth = Float32Array.from([1, 2, 4, 8, Number.NaN, -1]);
  const near = depthToNearness(depth, { lo: 1, hi: 8 });
  assert.equal(near[0], 1);
  assert.equal(near[3], 0);
  assert.ok(near[1] > near[2]);
  assert.equal(near[4], 0);
  assert.equal(near[5], 0);
  const norm = normalizeField(Float32Array.from([0, 5, 10]), { lo: 0, hi: 10 });
  assert.deepEqual([...norm], [0, 0.5, 1]);
});

test("intrinsics read DA3 K matrix or fall back to a 60° pinhole", () => {
  const K = [200, 0, 105, 0, 210, 140, 0, 0, 1];
  const i = readIntrinsics(K, 210, 280);
  assert.equal(i.fromModel, true);
  assert.equal(i.fx, 200);
  assert.ok(Math.abs(i.hfovDeg - (2 * Math.atan(105 / 200) * 180) / Math.PI) < 1e-9);
  const f = readIntrinsics(null, 200, 100);
  assert.equal(f.fromModel, false);
  assert.ok(Math.abs(f.hfovDeg - 60) < 1e-9);
  assert.equal(f.cx, 100);
});

// ── Point cloud ───────────────────────────────────────────────────────────────────────────────

test("RGBD point cloud: identity orbit reproduces pixels; confidence/far pruning; relief; cutout pop", () => {
  const w = 20;
  const h = 10;
  const depth = new Float32Array(w * h).fill(2);
  const conf = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) conf[i] = i;
  depth[0] = 50; // far outlier
  const rgba = gradientRgba(w, h);
  const K = [15, 0, 10, 0, 15, 5, 0, 0, 1];
  const cloud = buildPointCloud({
    depth,
    confidence: conf,
    rgba,
    width: w,
    height: h,
    intrinsics: K,
    step: 1,
    confCut: 0.5,
    farClip: 0.98,
  });
  assert.equal(cloud.fromModel, true);
  assert.ok(cloud.prunedConf >= 90 && cloud.prunedConf <= 101, `prunedConf ${cloud.prunedConf}`);
  assert.equal(cloud.count + cloud.prunedConf + cloud.prunedFar, w * h);
  // Identity orbit reprojects each kept point back onto its pixel centre.
  for (let k = 0; k < cloud.count; k += 7) {
    const p = projectOrbitPoint(
      cloud.positions[k * 3],
      cloud.positions[k * 3 + 1],
      cloud.positions[k * 3 + 2],
      {
        zMed: cloud.zMed,
        yaw: 0,
        pitch: 0,
        zoom: 1,
        fx: cloud.fx,
        fy: cloud.fy,
        cx: cloud.cx,
        cy: cloud.cy,
      },
    );
    const u = p.u - 0.5;
    const v = p.v - 0.5;
    assert.ok(Math.abs(u - Math.round(u)) < 1e-4 && Math.abs(v - Math.round(v)) < 1e-4);
    const o = (Math.round(v) * w + Math.round(u)) * 4;
    assert.deepEqual([cloud.colors[k * 3], cloud.colors[k * 3 + 1]], [rgba[o], rgba[o + 1]]);
  }
  // Stride reduces density.
  const sparse = buildPointCloud({
    depth,
    rgba,
    width: w,
    height: h,
    intrinsics: K,
    step: 2,
    farClip: 1,
  });
  assert.equal(sparse.count, 50);
  // Relief scales depth around the median; mask pop pulls foreground forward and isolate dims background.
  const ramp = Float32Array.from({ length: w * h }, (_, i) => 1 + (i % w) / w);
  const flat = buildPointCloud({
    depth: ramp,
    rgba,
    width: w,
    height: h,
    step: 1,
    relief: 0,
    farClip: 1,
  });
  const zs = new Set();
  for (let k = 0; k < flat.count; k++) zs.add(flat.positions[k * 3 + 2].toFixed(5));
  assert.equal(zs.size, 1);
  const mask = new Uint8Array(w * h);
  mask[5 * w + 10] = 1;
  const popped = buildPointCloud({
    depth: new Float32Array(w * h).fill(2),
    rgba: solidRgba(w, h, [200, 100, 50]),
    width: w,
    height: h,
    step: 1,
    farClip: 1,
    mask,
    maskWidth: w,
    maskHeight: h,
    pop: 1,
    isolate: true,
  });
  assert.equal(popped.maskedCount, 1);
  let minZ = Infinity;
  let dimmed = 0;
  for (let k = 0; k < popped.count; k++) {
    minZ = Math.min(minZ, popped.positions[k * 3 + 2]);
    if (popped.colors[k * 3] < 200) dimmed++;
  }
  assert.ok(minZ < 2 - 0.5);
  assert.equal(dimmed, popped.count - 1);
  // cloudCacheKey distinguishes "cloud" (isolate: false) vs "cutout" (isolate: true) so they never alias.
  const kCloud = cloudCacheKey({
    depthVersion: 1,
    maskVersion: 2,
    density: 2,
    conf: 10,
    relief: 1,
    pop: 0.6,
    mode: "cloud",
  });
  const kCutout = cloudCacheKey({
    depthVersion: 1,
    maskVersion: 2,
    density: 2,
    conf: 10,
    relief: 1,
    pop: 0.6,
    mode: "cutout",
  });
  assert.notEqual(kCloud, kCutout);
  const nonIsolated = buildPointCloud({
    depth: new Float32Array(w * h).fill(2),
    rgba: solidRgba(w, h, [200, 100, 50]),
    width: w,
    height: h,
    step: 1,
    farClip: 1,
    mask,
    maskWidth: w,
    maskHeight: h,
    pop: 1,
    isolate: false,
  });
  assert.notDeepEqual([...nonIsolated.colors], [...popped.colors]);
  assert.throws(
    () => buildPointCloud({ depth: new Float32Array(3), rgba, width: w, height: h }),
    /Depth field/,
  );
});

test("software z-buffer splatter: background fill, nearest point wins, orbit moves projection", () => {
  const cloud = {
    positions: Float32Array.from([0, 0, 2, 0, 0, 1]),
    colors: Uint8Array.from([255, 0, 0, 0, 255, 0]),
    count: 2,
    zMed: 2,
    step: 1,
    width: 10,
    height: 10,
    fx: 10,
    fy: 10,
    cx: 5,
    cy: 5,
  };
  const out = { data: new Uint8ClampedArray(10 * 10 * 4), width: 10, height: 10 };
  const r = renderPointCloud({ cloud, out, pointSize: 1, background: [1, 2, 3] });
  assert.ok(r.drawn >= 1);
  const c = (5 * 10 + 5) * 4;
  assert.deepEqual(
    [...out.data.slice(c, c + 3)],
    [0, 255, 0],
    "nearer green point wins the z-test",
  );
  assert.deepEqual([...out.data.slice(0, 4)], [1, 2, 3, 255]);
  const out2 = { data: new Uint8ClampedArray(10 * 10 * 4), width: 10, height: 10 };
  renderPointCloud({ cloud, out: out2, yaw: 30, pointSize: 1 });
  assert.notDeepEqual([...out2.data], [...out.data]);
  const empty = renderPointCloud({
    cloud: null,
    out: { data: new Uint8ClampedArray(16), width: 2, height: 2 },
  });
  assert.equal(empty.drawn, 0);
  assert.equal(
    projectOrbitPoint(0, 0, -100, {
      zMed: 1,
      yaw: 0,
      pitch: 0,
      zoom: 1,
      fx: 1,
      fy: 1,
      cx: 0,
      cy: 0,
    }),
    null,
  );
});

// ── Parallax & cutout compositing ─────────────────────────────────────────────────────────────

test("parallax warp: identity at zero shift, near pixels displaced, picking agrees with the renderer", () => {
  const w = 32;
  const h = 16;
  const src = gradientRgba(w, h);
  const near = new Float32Array(w * h).fill(0.4);
  const same = parallaxWarp({
    src,
    nearness: near,
    width: w,
    height: h,
    shiftX: 12,
    shiftY: 0,
    focus: 0.4,
  });
  assert.deepEqual([...same], [...src], "uniform depth at the focus plane never moves");
  const id = parallaxWarp({ src, nearness: near, width: w, height: h });
  assert.deepEqual([...id], [...src]);
  near.fill(1);
  const shifted = parallaxWarp({
    src,
    nearness: near,
    width: w,
    height: h,
    shiftX: 6,
    shiftY: 0,
    focus: 0,
  });
  // q = p - 6 → output x=10 samples source x≈4.
  assert.equal(shifted[(5 * w + 10) * 4], 4);
  const q = warpSourceCoord(10, 5, {
    nearness: near,
    width: w,
    height: h,
    shiftX: 6,
    shiftY: 0,
    focus: 0,
  });
  assert.ok(Math.abs(q.x - 4.5) < 1e-9 && Math.abs(q.y - 5.5) < 1e-9);
  const tr = parallaxWarp({
    src,
    nearness: near,
    width: w,
    height: h,
    shiftX: 6,
    shiftY: 0,
    focus: 0,
    edge: "transparent",
  });
  assert.equal(tr[(5 * w + 2) * 4 + 3], 0, "out-of-frame samples are transparent in layer mode");
  const s = parallaxShiftFromOrbit(30, -20, 640, 480, 1);
  assert.ok(s.shiftX > 0 && s.shiftY < 0);
  assert.equal(parallaxShiftFromOrbit(0, 0, 640, 480).shiftX, 0);
  const w0 = cinemaWobble(0);
  assert.equal(w0.yaw, 0);
  assert.equal(w0.pitch, 0);
  assert.ok(Math.abs(cinemaWobble(1.75).yaw) > 5);
});

test("cutout pop-out composites the masked subject over a dimmed backdrop with a drop shadow", () => {
  const w = 40;
  const h = 30;
  const src = solidRgba(w, h, [250, 10, 10]);
  const backdrop = solidRgba(w, h, [20, 20, 200]);
  const near = new Float32Array(w * h).fill(0.5);
  const mask = new Uint8Array(w * h);
  for (let y = 10; y < 20; y++) for (let x = 15; x < 25; x++) mask[y * w + x] = 1;
  const { out, fgCount } = renderCutoutScene({
    src,
    backdrop,
    nearness: near,
    mask,
    width: w,
    height: h,
    pop: 0.6,
  });
  assert.ok(fgCount > 60, `fgCount ${fgCount}`);
  const centre = (15 * w + 20) * 4;
  assert.equal(out[centre], 250);
  assert.equal(out[2], 200, "corner shows the backdrop");
  let shadow = 0;
  for (let i = 0; i < w * h; i++) if (out[i * 4 + 2] === 100) shadow++;
  assert.ok(shadow > 0, "drop shadow darkens the backdrop beside the subject");
});

// ── Colour + image ops ────────────────────────────────────────────────────────────────────────

test("Turbo/Viridis LUTs, depth+confidence colourisation, blur, dim, mask bounds, cutout RGBA", () => {
  const turbo = getColormapLut("turbo");
  const viridis = getColormapLut("viridis");
  assert.equal(turbo.length, 768);
  assert.ok(turbo[0] < 80 && turbo[1] < 80 && turbo[2] < 80, "turbo starts dark");
  assert.ok(turbo[38 * 3 + 2] > turbo[38 * 3], "turbo low end is blue");
  assert.ok(turbo[765] > turbo[767], "turbo ends red-ish");
  assert.ok(viridis[255 * 3 + 1] > 200, "viridis ends yellow");
  assert.equal(getColormapLut("bogus"), turbo);
  const near = Float32Array.from([0, 1]);
  const conf = Float32Array.from([1, 0]);
  const pure = colorizeDepthView({ nearness: near, width: 2, height: 1 });
  assert.deepEqual([...pure.slice(4, 7)], [...turbo.slice(765, 768)]);
  const blended = colorizeDepthView({
    nearness: near,
    confidence: conf,
    width: 2,
    height: 1,
    overlay: 1,
  });
  assert.deepEqual([...blended.slice(4, 7)], [...viridis.slice(0, 3)]);

  const flat = solidRgba(9, 7, [90, 120, 30]);
  assert.deepEqual(
    [...boxBlurRgba(flat, 9, 7, 3)],
    [...flat],
    "box blur preserves a constant image",
  );
  const dimmed = dimRgba(solidRgba(1, 1, [100, 50, 10]), 0.5);
  assert.deepEqual([...dimmed], [50, 25, 5, 255]);

  const mask = new Uint8Array(6 * 4);
  mask[1 * 6 + 2] = 1;
  mask[2 * 6 + 3] = 1;
  const b = computeMaskBounds(mask, 6, 4);
  assert.deepEqual([b.x0, b.y0, b.x1, b.y1, b.area], [2, 1, 3, 2, 2]);
  assert.equal(computeMaskBounds(new Uint8Array(4), 2, 2).empty, true);
  const cut = buildCutoutRgba(gradientRgba(6, 4), mask, 6, 4, { pad: 0 });
  assert.equal(cut.width, 2);
  assert.equal(cut.height, 2);
  assert.deepEqual([...cut.rgba.filter((_, i) => i % 4 === 3)], [255, 0, 0, 255]);
  assert.throws(
    () => buildCutoutRgba(gradientRgba(2, 2), new Uint8Array(4), 2, 2),
    /mask is empty/,
  );
  assert.deepEqual([...rgbaToRgb(Uint8ClampedArray.from([1, 2, 3, 4, 5, 6, 7, 8]), 2, 1)], [
    1,
    2,
    3,
    5,
    6,
    7,
  ]);
});

// ── PLY ───────────────────────────────────────────────────────────────────────────────────────

test("ASCII and binary little-endian PLY are standard x y z red green blue with OpenGL axes", () => {
  const cloud = {
    positions: Float32Array.from([1, 2, 3, -0.5, 0.25, 4]),
    colors: Uint8Array.from([10, 20, 30, 200, 100, 0]),
    count: 2,
    fromModel: true,
  };
  const ascii = serializePlyAscii(cloud, { comment: "unit\ntest" });
  const ha = parsePlyHeader(ascii);
  assert.equal(ha.format, "ascii");
  assert.equal(ha.vertexCount, 2);
  assert.deepEqual(ha.properties, [
    "float x",
    "float y",
    "float z",
    "uchar red",
    "uchar green",
    "uchar blue",
  ]);
  assert.ok(ascii.includes("comment unit test"));
  const rows = ascii.slice(ascii.indexOf("end_header\n") + 11).trim().split("\n");
  assert.deepEqual(rows[0].split(" ").map(Number), [1, -2, -3, 10, 20, 30]);
  assert.deepEqual(rows[1].split(" ").map(Number), [-0.5, -0.25, -4, 200, 100, 0]);

  const bin = serializePlyBinary(cloud);
  const hb = parsePlyHeader(bin);
  assert.equal(hb.format, "binary_little_endian");
  assert.equal(bin.length, hb.headerBytes + 2 * 15);
  const dv = new DataView(bin.buffer, hb.headerBytes);
  assert.deepEqual([dv.getFloat32(0, true), dv.getFloat32(4, true), dv.getFloat32(8, true)], [
    1,
    -2,
    -3,
  ]);
  assert.deepEqual([dv.getUint8(12), dv.getUint8(13), dv.getUint8(14)], [10, 20, 30]);
  assert.equal(dv.getFloat32(15 + 8, true), -4);
  const empty = serializePlyBinary({
    positions: new Float32Array(0),
    colors: new Uint8Array(0),
    count: 0,
  });
  assert.equal(parsePlyHeader(empty).vertexCount, 0);
  assert.throws(() => parsePlyHeader("nope"), /end_header/);
});

// ── PNG ───────────────────────────────────────────────────────────────────────────────────────

function readPngChunks(png) {
  const view = new DataView(png.buffer, png.byteOffset, png.byteLength);
  const chunks = [];
  let off = 8;
  while (off < png.length) {
    const len = view.getUint32(off);
    const type = String.fromCharCode(...png.subarray(off + 4, off + 8));
    const data = png.subarray(off + 8, off + 8 + len);
    const crc = view.getUint32(off + 8 + len);
    chunks.push({ type, data, crcOk: crc === crc32(png, off + 4, off + 8 + len) });
    off += 12 + len;
  }
  return chunks;
}

test("16-bit and 8-bit grayscale PNG encoder produces valid chunks, CRCs and exact samples", async () => {
  assert.equal(crc32(new TextEncoder().encode("123456789")), 0xcbf43926);
  const near = Float32Array.from([0, 0.25, 0.5, 1, 1, 0]);
  const q16 = quantizeNearness(near, 16);
  assert.deepEqual([...q16], [0, 16384, 32768, 65535, 65535, 0]);
  const png = await encodePngGray({
    values: q16,
    width: 3,
    height: 2,
    bitDepth: 16,
    deflate: (b) => deflateSync(b),
    text: { Software: "test" },
  });
  assert.deepEqual([...png.subarray(0, 8)], [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const chunks = readPngChunks(png);
  assert.deepEqual(chunks.map((c) => c.type), ["IHDR", "tEXt", "IDAT", "IEND"]);
  assert.ok(chunks.every((c) => c.crcOk));
  const ihdr = new DataView(chunks[0].data.buffer, chunks[0].data.byteOffset, 13);
  assert.deepEqual([ihdr.getUint32(0), ihdr.getUint32(4), chunks[0].data[8], chunks[0].data[9]], [
    3,
    2,
    16,
    0,
  ]);
  const raw = inflateSync(chunks[2].data);
  assert.equal(raw.length, 2 * (1 + 3 * 2));
  assert.equal(raw[0], 0);
  assert.equal((raw[1 + 2] << 8) | raw[1 + 3], 16384);
  assert.equal((raw[8 + 1] << 8) | raw[8 + 2], 65535);
  const png8 = await encodePngGray({
    values: quantizeNearness(near, 8),
    width: 3,
    height: 2,
    bitDepth: 8,
    deflate: async (b) => deflateSync(b),
  });
  const c8 = readPngChunks(png8);
  assert.equal(c8[0].data[8], 8);
  assert.deepEqual([...inflateSync(c8[1].data)], [0, 0, 64, 128, 0, 255, 255, 0]);
  await assert.rejects(
    () => encodePngGray({ values: q16, width: 3, height: 2, bitDepth: 12, deflate: deflateSync }),
    /8 or 16/,
  );
  await assert.rejects(() => encodePngGray({ values: q16, width: 3, height: 2 }), /deflate/);
});

// ── Hash state + snapshots ────────────────────────────────────────────────────────────────────

test("bookmarkable #hash camera rig round-trips, clamps and ignores junk", () => {
  assert.deepEqual(parseHashState(""), { ...DEFAULT_VIEW_STATE });
  const s = {
    ...DEFAULT_VIEW_STATE,
    mode: "cloud",
    preset: "dog-outdoor",
    yaw: 22,
    pitch: -9,
    zoom: 1.4,
    density: 3,
    conf: 25,
    wobble: false,
    palette: "viridis",
    res: DA3_DETAIL_RES,
  };
  const hash = formatHashState(s);
  assert.match(hash, /^#mode=cloud&preset=dog-outdoor/);
  assert.deepEqual(parseHashState(hash), s);
  const junk = parseHashState(
    "#mode=evil&preset=../../etc&yaw=9999&pitch=abc&zoom=-4&palette=hot&res=123&conf=50",
  );
  assert.equal(junk.mode, DEFAULT_VIEW_STATE.mode);
  assert.equal(junk.preset, DEFAULT_VIEW_STATE.preset);
  assert.equal(junk.yaw, 75);
  assert.equal(junk.pitch, 0);
  assert.equal(junk.zoom, 0.5);
  assert.equal(junk.palette, "turbo");
  assert.equal(junk.res, DA3_FAST_RES);
  assert.equal(junk.conf, 50);
  assert.equal(formatHashState({ ...DEFAULT_VIEW_STATE, preset: null }), "#mode=parallax");
  assert.deepEqual(VIEW_MODE_IDS, ["parallax", "cloud", "depth", "cutout"]);
});

test("export snapshot stamps detect any source/depth/mask change; helpers format safely", () => {
  const st = { sourceVersion: 2, depthVersion: 3, maskVersion: 1 };
  const snap = captureExportSnapshot(st);
  assert.ok(Object.isFrozen(snap));
  assert.equal(isSnapshotCurrent(snap, st), true);
  assert.equal(isSnapshotCurrent(snap, { ...st, maskVersion: 2 }), false);
  assert.equal(isSnapshotCurrent(null, st), false);
  assert.equal(formatBytes(512), "512 B");
  assert.equal(formatBytes(2048), "2.0 KB");
  assert.equal(formatBytes(3 * 1024 * 1024), "3.00 MB");
  assert.equal(exportStem("Domestic Cat!"), "photo-3d-domestic-cat");
  assert.equal(exportStem(""), "photo-3d-photo");
});

// ── Worker client lifecycle ───────────────────────────────────────────────────────────────────

test("StageWorkerClient: coalesced load, loading-only progress, FIFO ≤1 in flight, id routing, error isolation", async () => {
  const workers = [];
  const client = new StageWorkerClient({
    label: "EdgeTAM",
    workerUrl: "x",
    resultTypes: ["result", "embedded"],
    workerFactory: () => {
      const w = createFakeWorker();
      workers.push(w);
      return w;
    },
  });
  await assert.rejects(() => client.request("segment"), (e) => isDisposedError(e));
  const progress = [];
  const l1 = client.load((p) => progress.push(p), { backend: "auto" });
  const l2 = client.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((p) => p.msg.type === "load").length, 1, "load coalesced");
  assert.equal(workers[0].posted[0].msg.backend, "auto");
  workers[0].emit({ type: "progress", p: { file: "a", progress: 50 } });
  workers[0].emit({ type: "ready", device: "webgpu", dtypeLabel: "fp16" });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.device, "webgpu");
  assert.equal(i2, i1);
  workers[0].emit({ type: "progress", p: { file: "late" } });
  assert.equal(progress.length, 1, "progress forwarded only while loading");

  const rgb = new Uint8ClampedArray(3);
  const pEmbed = client.request("embed", { imageKey: "k" }, [rgb.buffer]);
  const pSeg = client.request("segment", { points: [] });
  const pSeg2 = client.request("segment", { points: [1] });
  const posted = () => workers[0].posted.filter((p) => p.msg.type !== "load");
  assert.equal(posted().length, 1, "strict FIFO: only one request in flight");
  assert.equal(posted()[0].transfer[0], rgb.buffer);
  workers[0].emit({ type: "embedded", id: posted()[0].msg.id, imageKey: "k" });
  assert.equal((await pEmbed).imageKey, "k");
  await tick();
  assert.equal(posted().length, 2);
  workers[0].emit({ type: "error", id: posted()[1].msg.id, message: "bad prompt" });
  await assert.rejects(pSeg, /bad prompt/);
  await tick();
  assert.equal(posted().length, 3, "queue continues after an attributed error");
  workers[0].emit({ type: "result", id: 999 });
  workers[0].emit({ type: "result", id: posted()[2].msg.id, width: 4 });
  assert.equal((await pSeg2).width, 4);
  assert.equal(workers[0].terminated, false);
});

test("StageWorkerClient: unattributed load error tears down; dispose rejects as DISPOSED and ignores stale messages", async () => {
  const workers = [];
  const client = new StageWorkerClient({
    label: "DA3",
    workerUrl: "x",
    workerFactory: () => {
      const w = createFakeWorker();
      workers.push(w);
      return w;
    },
  });
  const l = client.load();
  workers[0].emit({ type: "error", id: null, message: "HTTP 404 downloading onnx/model.onnx" });
  await assert.rejects(l, /HTTP 404/);
  assert.equal(workers[0].terminated, true);
  assert.equal(client.worker, null);

  const l2 = client.load();
  assert.equal(workers.length, 2, "Retry spawns a clean worker");
  workers[1].emit({ type: "ready", device: "wasm" });
  await l2;
  const pending = client.request("infer", { views: [] });
  const queued = client.request("infer", { views: [] });
  const seq = client.disposeSeq;
  client.dispose("released by user");
  assert.equal(client.disposeSeq, seq + 1);
  await assert.rejects(pending, (e) => isDisposedError(e) && /released by user/.test(e.message));
  await assert.rejects(queued, (e) => isDisposedError(e));
  assert.equal(workers[1].terminated, true);
  assert.equal(client.ready, false);
  workers[1].emit({ type: "result", id: 1 }); // stale — must not throw
  assert.equal(isDisposedError(new Error("x")), false);

  const l3 = client.load();
  workers[2].fail("boom");
  await assert.rejects(l3, /boom/);
});

// ── Camera guard ──────────────────────────────────────────────────────────────────────────────

function fakeStream() {
  const tracks = [{
    stopped: false,
    stop() {
      this.stopped = true;
    },
  }];
  return { tracks, getTracks: () => tracks };
}

function fakeWindow() {
  const l = new Map();
  return {
    addEventListener(t, fn) {
      l.set(t, fn);
    },
    removeEventListener(t) {
      l.delete(t);
    },
    fire(t) {
      l.get(t)?.();
    },
    has: (t) => l.has(t),
  };
}

test("createCamGuard aborts late getUserMedia streams, catches play() rejection, and stops on pagehide", async () => {
  let resolveGum;
  const win = fakeWindow();
  const guard = createCamGuard({ getUserMedia: () => new Promise((r) => (resolveGum = r)), win });
  const video = { srcObject: null, play: async () => {}, pause() {} };
  const pStart = guard.start(video);
  guard.stop(); // user closed the dialog while the permission prompt was pending
  const late = fakeStream();
  resolveGum(late);
  const res = await pStart;
  assert.equal(res.aborted, true);
  assert.equal(late.tracks[0].stopped, true, "late stream tracks stopped");
  assert.equal(guard.isActive, false);

  const s2 = fakeStream();
  const guard2 = createCamGuard({ getUserMedia: async () => s2, win });
  const ok = await guard2.start(video);
  assert.equal(ok.aborted, false);
  assert.equal(video.srcObject, s2);
  assert.equal(guard2.isActive, true);
  win.fire("pagehide");
  assert.equal(s2.tracks[0].stopped, true, "pagehide stops live tracks");
  assert.equal(video.srcObject, null);

  const s3 = fakeStream();
  const guard3 = createCamGuard({ getUserMedia: async () => s3, win: fakeWindow() });
  const badVideo = {
    srcObject: null,
    play: async () => {
      throw new Error("NotAllowedError: play()");
    },
    pause() {},
  };
  await assert.rejects(() => guard3.start(badVideo), /play/);
  assert.equal(s3.tracks[0].stopped, true);
  assert.equal(badVideo.srcObject, null);
  assert.equal(guard3.isActive, false);

  const w4 = fakeWindow();
  const guard4 = createCamGuard({ getUserMedia: null, win: w4 });
  await assert.rejects(() => guard4.start(null), (e) => e.code === "UNSUPPORTED");
  guard4.destroy();
  assert.equal(w4.has("pagehide"), false);

  // Fallback getUserMedia rejecting after stop() resolves cleanly as { aborted: true, stream: null }.
  let rejectFallback;
  let calls = 0;
  const guard5 = createCamGuard({
    getUserMedia: () => {
      calls++;
      if (calls === 1) {
        return Promise.reject(
          Object.assign(new Error("overconstrained"), { name: "ConstraintNotSatisfiedError" }),
        );
      }
      return new Promise((_, rej) => (rejectFallback = rej));
    },
    win: fakeWindow(),
  });
  const pFallback = guard5.start(video);
  await tick();
  guard5.stop();
  rejectFallback(new Error("late fallback failure"));
  assert.deepEqual(await pFallback, { aborted: true, stream: null });

  assert.match(classifyCameraError({ name: "NotAllowedError" }), /denied/);
  assert.match(classifyCameraError({ code: "UNSUPPORTED" }), /HTTPS/);
});

// ── Loader driving ────────────────────────────────────────────────────────────────────────────

function fakeLoaderRoot(initialState, onClick) {
  const root = {
    dataset: { state: initialState },
    observers: [],
    clicks: 0,
    querySelector() {
      return {
        click: () => {
          root.clicks++;
          onClick?.(root);
        },
      };
    },
    setState(s) {
      root.dataset.state = s;
      for (const cb of root.observers) cb();
    },
  };
  return root;
}
class FakeObserver {
  constructor(cb) {
    this.cb = cb;
  }
  observe(root) {
    root.observers.push(this.cb);
  }
  disconnect() {}
}

test("driveLoaderElement: download → ready, error → single Retry, mid-wait Release never hangs", async () => {
  assert.equal(await driveLoaderElement(null), "missing");
  assert.equal(await driveLoaderElement(fakeLoaderRoot("ready")), "ready");

  const r1 = fakeLoaderRoot("download-required", (root) => root.setState("downloading"));
  const p1 = driveLoaderElement(r1, { ObserverImpl: FakeObserver });
  assert.equal(r1.clicks, 1);
  r1.setState("initialising");
  r1.setState("ready");
  assert.equal(await p1, "ready");

  const r2 = fakeLoaderRoot("error", (root) => root.setState("downloading"));
  const p2 = driveLoaderElement(r2, { ObserverImpl: FakeObserver });
  r2.setState("error");
  assert.equal(await p2, "error");
  assert.equal(r2.clicks, 1, "exactly one Retry click");

  const r3 = fakeLoaderRoot("checking");
  const p3 = driveLoaderElement(r3, { ObserverImpl: FakeObserver });
  r3.setState("downloading");
  r3.setState("released");
  assert.equal(await p3, "released");
  assert.equal(r3.clicks, 0);
});

// ── Static contracts ──────────────────────────────────────────────────────────────────────────

function functionRange(src, name) {
  const lines = src.split("\n");
  const start = lines.findIndex((l) =>
    new RegExp(`^export (async )?(function|class) ${name}\\b`).test(l)
  );
  assert.ok(start >= 0, `${name} not found`);
  let end = start;
  while (end < lines.length && lines[end] !== "}") end++;
  return [start + 1, end + 1];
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

test("photo-3d page: app shell, studio bar + popover, landmarks, live regions, manifest, exact show-code ranges", () => {
  const html = read("showcases/photo-3d/index.html");
  assert.match(html, /<body class="app-shell">/);
  assert.match(html, /<header class="studio-bar"/);
  assert.match(html, /<main id="main-content"/);
  assert.match(html, /<link rel="manifest" href="manifest\.webmanifest" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/photo-3d\/" \/>/,
  );
  assert.match(html, /initStudioBar/);
  assert.match(html, /data-studio-standalone-trigger/);
  assert.match(html, /data-studio-standalone-link/);
  assert.match(html, /popover="auto"/);
  assert.match(html, /commandfor="studio-app-popover"/);
  assert.match(html, /https:\/\/3d\.webai\.show/);
  assert.match(html, /id="startStudioBtn"[^>]*>Start 3D Studio \(~105 MB\)</);
  assert.match(html, /id="cutoutPackBtn"[^>]*>Add EdgeTAM Cutout Pack \(\+~31 MB\)</);
  assert.match(html, /<input type="file" id="fileInput" accept="image\/\*"/);
  assert.ok((html.match(/aria-live="polite"/g) || []).length >= 5);
  assert.match(html, /<canvas[\s\S]*?id="stageCanvas"[\s\S]*?tabindex="0"/);
  assert.match(html, /id="loader-da3"/);
  assert.match(html, /id="loader-edgetam"/);
  assert.match(html, /lib\/show-code\.js/);
  assert.match(html, /public\/image-credit\.js/);
  assert.match(html, /modern-web-guidance consulted/);

  const blocks = [
    ...html.matchAll(/<details\s+class="show-code"([\s\S]*?)>\s*<summary>([\s\S]*?)<\/summary>/g),
  ];
  assert.ok(blocks.length >= 6);
  const summaries = new Set();
  for (const [, attrs, summary] of blocks) {
    assert.match(summary, /^Show the code — /);
    assert.ok(!summaries.has(summary), "distinct summaries");
    summaries.add(summary);
    const src = /data-src="\.\/([^"]+)"/.exec(attrs)[1];
    const [a, b] = /data-lines="(\d+)-(\d+)"/.exec(attrs).slice(1).map(Number);
    const name = /— (\w+)(\(\))?"/.exec(/data-label="([^"]+)"/.exec(attrs)[0])[1];
    const file = readFileSync(join(DIR, src), "utf8");
    assert.deepEqual([a, b], functionRange(file, name), `${src} ${name} data-lines`);
  }
});

test("applyFocusPlaneDof preserves focal-plane pixels sharp and softens out-of-focus planes", () => {
  const sharp = Uint8ClampedArray.from([200, 100, 50, 255, 200, 100, 50, 255]);
  const blurred = Uint8ClampedArray.from([100, 50, 0, 255, 100, 50, 0, 255]);
  const near = Float32Array.from([0.4, 1.0]);
  const off = applyFocusPlaneDof({
    sharp,
    blurred,
    nearness: near,
    width: 2,
    height: 1,
    focus: 0.4,
    strength: 0,
  });
  assert.deepEqual([...off], [...sharp]);
  const shallow = applyFocusPlaneDof({
    sharp,
    blurred,
    nearness: near,
    width: 2,
    height: 1,
    focus: 0.4,
    strength: 1,
  });
  assert.deepEqual([...shallow.slice(0, 4)], [200, 100, 50, 255], "in-focus pixel remains sharp");
  assert.deepEqual(
    [...shallow.slice(4, 8)],
    [100, 50, 0, 255],
    "far-from-focus pixel blends fully to blurred",
  );
});

test("photo-3d sources: tokens only, zero innerHTML, literal modelIds, reused audited workers, 44px targets, currency trap", () => {
  const files = [
    "index.html",
    "photo-3d.css",
    "photo-3d.js",
    "photo-3d-core.mjs",
    "manifest.webmanifest",
  ].map((f) => [f, readFileSync(join(DIR, f), "utf8")]);
  for (const [name, src] of files) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex colours`);
    assert.doesNotMatch(
      src,
      /\.innerHTML\b|outerHTML\s*=|insertAdjacentHTML/,
      `${name} must not use innerHTML`,
    );
    assert.doesNotMatch(src, /--ok\b|--err\b/, `${name} must use --good/--bad tokens`);
    assert.doesNotMatch(src, /@huggingface\/transformers@3\.7\.5[^\s\w]/, `${name} currency trap`);
    assert.doesNotMatch(src, /onnxruntime-web@1\.21\.0[^\s\w]/, `${name} currency trap`);
  }
  const css = files.find(([n]) => n === "photo-3d.css")[1];
  assert.match(
    css,
    /\.file-btn input\[type="file"\][\s\S]*?min-inline-size: 44px;[\s\S]*?min-block-size: 44px;/,
  );
  assert.match(css, /:has\(input:focus-visible\)/);
  assert.match(css, /:focus-within/);
  assert.match(css, /@container studio/);
  assert.match(css, /prefers-reduced-motion/);
  assert.match(css, /var\(--good\)|var\(--bad\)/);
  const cssNoComments = css.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.doesNotMatch(cssNoComments, /border-radius:\s*999px/, "no 999px pill soup");
  assert.doesNotMatch(cssNoComments, /\bdashed\b/, "no dashed upload/drop outlines");

  const js = files.find(([n]) => n === "photo-3d.js")[1];
  assert.match(
    js,
    /triggerPrimaryAction\(\)/,
    "fresh-visit CTA must invoke loader.triggerPrimaryAction()",
  );
  assert.match(js, /modelId: "onnx-community\/depth-anything-v3-small"/);
  assert.match(js, /modelId: "onnx-community\/EdgeTAM-ONNX"/);
  assert.equal((js.match(/group: false/g) || []).length, 2);
  assert.match(js, /pagehide/);
  assert.match(js, /clearInterval\(frameTimer\)/);
  assert.match(js, /e\.defaultPrevented \|\| state\.busy\.depth/);
  assert.match(js, /cloudCacheKey/);
  assert.match(js, /launchQueue/);
  assert.match(js, /prefers-reduced-motion/);
  assert.match(js, /scheduler\?\.yield/);
  assert.equal(DA3_MODEL_ID, "onnx-community/depth-anything-v3-small");
  assert.equal(EDGETAM_MODEL_ID, "onnx-community/EdgeTAM-ONNX");
  assert.equal(DA3_SIZE_MB, 105.3);
  assert.equal(EDGETAM_WASM_MB, 31.08);
  assert.ok(WORKER_URLS.da3.pathname.endsWith("/models/depth-anything-v3-small/worker.js"));
  assert.ok(WORKER_URLS.edgetam.pathname.endsWith("/models/edgetam-segmentation/worker.js"));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.da3)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.edgetam)));
  // The reused workers still speak the protocol this controller depends on.
  const da3Worker = read("models/depth-anything-v3-small/worker.js");
  assert.match(da3Worker, /type === "infer"/);
  assert.match(da3Worker, /predicted_depth/);
  const etWorker = read("models/edgetam-segmentation/worker.js");
  assert.match(etWorker, /type === "embed"/);
  assert.match(etWorker, /type === "segment"/);
  assert.match(etWorker, /type: "embedded"/);
});

test("standalone PWA manifest declares image file_handlers; 3:2 1080×720 WebP thumbnail exists", () => {
  const m = JSON.parse(read("showcases/photo-3d/manifest.webmanifest"));
  assert.equal(m.display, "standalone");
  assert.equal(m.start_url, "./");
  assert.ok(m.icons.length >= 1);
  const accept = m.file_handlers[0].accept;
  for (const t of ["image/png", "image/jpeg", "image/webp"]) {
    assert.ok(Array.isArray(accept[t]) && accept[t].length);
  }
  const thumb = join(ROOT, "showcases/thumbs/photo-3d.webp");
  assert.ok(existsSync(thumb), "showcases/thumbs/photo-3d.webp missing");
  assert.deepEqual(webpSize(readFileSync(thumb)), [1080, 720]);
});
