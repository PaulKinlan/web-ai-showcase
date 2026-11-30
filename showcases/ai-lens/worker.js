// Interactive AI Vision Lens — multi-lens Web Worker.
// Runs real local ONNX vision models off the main thread via the shared loader in /lib/webai.js
// (Transformers.js 3.7.5). One worker instance is spawned per active lens so "Release from memory"
// genuinely disposes the pipeline and terminates the worker's WASM heap without disturbing other lenses.
//
// Supported lenses:
//   - "depth"   → onnx-community/depth-anything-v2-small (depth-estimation, q8 WASM, ~28 MB)
//   - "objects" → Xenova/yolos-tiny (object-detection, q8 WASM, ~30 MB)
//   - "table"   → Xenova/table-transformer-structure-recognition-v1.1-all (object-detection, q8 WASM, ~30.3 MB)

import { loadPipeline, TRANSFORMERS_URL } from "../../lib/webai.js";

const LENS_SPECS = {
  depth: {
    task: "depth-estimation",
    model: "onnx-community/depth-anything-v2-small",
    backend: "wasm",
    dtype: "q8",
  },
  objects: {
    task: "object-detection",
    model: "Xenova/yolos-tiny",
    backend: "wasm",
    dtype: "q8",
    floor: 0.05,
  },
  table: {
    task: "object-detection",
    model: "Xenova/table-transformer-structure-recognition-v1.1-all",
    backend: "wasm",
    dtype: "q8",
    floor: 0.25,
  },
};

// Perceptual colour maps for Depth X-Ray (interpolated in sRGB, far 0.0 → near 1.0).
const COLORMAPS = {
  turbo: [
    [48, 18, 59],
    [65, 69, 171],
    [57, 118, 209],
    [32, 163, 181],
    [48, 196, 120],
    [140, 208, 52],
    [216, 182, 29],
    [238, 116, 32],
    [165, 20, 24],
  ],
  viridis: [
    [68, 1, 84],
    [59, 82, 139],
    [33, 145, 140],
    [94, 201, 98],
    [253, 231, 37],
  ],
  magma: [
    [0, 0, 4],
    [81, 18, 124],
    [183, 55, 121],
    [252, 137, 97],
    [252, 253, 191],
  ],
};

export function sampleColorMap(name, t) {
  const stops = COLORMAPS[name] || COLORMAPS.turbo;
  const clamped = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const idx = Math.floor(clamped);
  const frac = clamped - idx;
  const a = stops[idx];
  const b = stops[Math.min(stops.length - 1, idx + 1)];
  return [
    (a[0] + (b[0] - a[0]) * frac) | 0,
    (a[1] + (b[1] - a[1]) * frac) | 0,
    (a[2] + (b[2] - a[2]) * frac) | 0,
  ];
}

export function colorizeDepthToBitmap(gray, width, height, mapName) {
  if (typeof globalThis.OffscreenCanvas === "undefined") return null;
  const off = new globalThis.OffscreenCanvas(width, height);
  const ctx = off.getContext("2d");
  const img = ctx.createImageData(width, height);
  const px = img.data;
  for (let i = 0; i < gray.length; i++) {
    const [r, g, b] = sampleColorMap(mapName, gray[i] / 255);
    const o = i * 4;
    px[o] = r;
    px[o + 1] = g;
    px[o + 2] = b;
    px[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return off.transferToImageBitmap();
}

const pipes = new Map();
let RawImage = null;

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

async function ensureLoaded(lens) {
  const spec = LENS_SPECS[lens];
  if (!spec) throw new Error(`Unknown lens: ${lens}`);
  if (pipes.has(lens)) return pipes.get(lens);

  const t0 = performance.now();
  if (lens === "depth" && !RawImage) {
    const mod = await import(TRANSFORMERS_URL);
    RawImage = mod.RawImage;
  }
  const loaded = await loadPipeline({
    task: spec.task,
    model: spec.model,
    backend: spec.backend,
    dtype: spec.dtype,
    onProgress: (p) => post({ type: "progress", lens, p }),
  });
  const entry = {
    pipe: loaded.pipe,
    device: loaded.device,
    dtype: spec.dtype,
    model: spec.model,
    loadMs: Math.round(performance.now() - t0),
  };
  pipes.set(lens, entry);
  post({
    type: "ready",
    lens,
    device: entry.device,
    dtype: entry.dtype,
    model: entry.model,
    loadMs: entry.loadMs,
  });
  return entry;
}

async function runDepth(id, imageURL, mapName = "turbo") {
  const entry = await ensureLoaded("depth");
  const t0 = performance.now();
  const image = await RawImage.read(imageURL);
  const out = await entry.pipe(imageURL);

  const depthImg = out.depth;
  const width = depthImg.width;
  const height = depthImg.height;
  const ch = depthImg.channels ?? ((depthImg.data.length / (width * height)) | 0);
  let gray;
  if (ch === 1) {
    gray = depthImg.data instanceof Uint8Array ? depthImg.data : Uint8Array.from(depthImg.data);
  } else {
    gray = new Uint8Array(width * height);
    for (let i = 0; i < width * height; i++) gray[i] = depthImg.data[i * ch];
  }

  let rawMin = null;
  let rawMax = null;
  let rawMean = null;
  let rawDims = null;
  const pd = out.predicted_depth;
  if (pd && pd.data) {
    rawDims = Array.from(pd.dims ?? []);
    let mn = Infinity;
    let mx = -Infinity;
    let sum = 0;
    const d = pd.data;
    for (let i = 0; i < d.length; i++) {
      const v = d[i];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      sum += v;
    }
    rawMin = mn;
    rawMax = mx;
    rawMean = sum / d.length;
  }

  const ms = Math.round(performance.now() - t0);
  const buf = gray.buffer.slice(0);
  const bitmap = colorizeDepthToBitmap(gray, width, height, mapName);
  const transfer = bitmap ? [buf, bitmap] : [buf];

  post(
    {
      type: "result",
      lens: "depth",
      id,
      width,
      height,
      origW: image.width,
      origH: image.height,
      depth: buf,
      bitmap,
      rawMin,
      rawMax,
      rawMean,
      rawDims,
      ms,
      device: entry.device,
      dtype: entry.dtype,
      model: entry.model,
    },
    transfer,
  );
}

async function runDetection(lens, id, imageURL) {
  const entry = await ensureLoaded(lens);
  const floor = LENS_SPECS[lens].floor;
  const t0 = performance.now();
  const output = await entry.pipe(imageURL, { threshold: floor, percentage: false });
  const items = output.map((d) => ({
    label: d.label,
    score: d.score,
    box: {
      xmin: d.box.xmin,
      ymin: d.box.ymin,
      xmax: d.box.xmax,
      ymax: d.box.ymax,
    },
  }));
  const ms = Math.round(performance.now() - t0);
  post({
    type: "result",
    lens,
    id,
    items,
    floor,
    ms,
    device: entry.device,
    dtype: entry.dtype,
    model: entry.model,
  });
}

async function disposeLens(lens, id) {
  const targets = lens ? [lens] : [...pipes.keys()];
  for (const key of targets) {
    const entry = pipes.get(key);
    pipes.delete(key);
    if (entry?.pipe && typeof entry.pipe.dispose === "function") {
      try {
        await entry.pipe.dispose();
      } catch {
        /* ignore runtime teardown errors */
      }
    }
  }
  post({ type: "disposed", lens: lens || "all", id });
}

self.addEventListener("message", async (e) => {
  const msg = e.data || {};
  try {
    if (msg.type === "load") {
      await ensureLoaded(msg.lens);
    } else if (msg.type === "run") {
      if (msg.lens === "depth") {
        await runDepth(msg.id, msg.image, msg.map || "turbo");
      } else if (msg.lens === "objects" || msg.lens === "table") {
        await runDetection(msg.lens, msg.id, msg.image);
      } else {
        throw new Error(`Unsupported lens: ${msg.lens}`);
      }
    } else if (msg.type === "colorize") {
      const bitmap = colorizeDepthToBitmap(
        new Uint8Array(msg.gray),
        msg.width,
        msg.height,
        msg.map || "turbo",
      );
      post({ type: "colorized", id: msg.id, bitmap }, bitmap ? [bitmap] : []);
    } else if (msg.type === "dispose") {
      await disposeLens(msg.lens, msg.id);
    }
  } catch (err) {
    post({
      type: "error",
      lens: msg.lens,
      id: msg.id,
      message: String(err?.message ?? err),
    });
  }
});
