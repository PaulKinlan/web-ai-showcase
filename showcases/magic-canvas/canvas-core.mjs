// Pure, DOM-free core engine for Magic Canvas (/showcases/magic-canvas/, erase.webai.show).
// Handles coordinate projection, mask combination, separable Euclidean mask dilation, coalesced
// brush/eraser stroke stamping, feathered high-res LaMa region compositing, undo/redo history,
// sample plate metadata, and JSON report formatting.

export const SAM2_MODEL_ID = "onnx-community/sam2.1-hiera-tiny-ONNX";
export const SAM2_UPSTREAM_ID = "facebook/sam2.1-hiera-tiny";
export const SAM2_DTYPE = "fp16";
export const SAM2_SIZE_MB = 90;

export const LAMA_MODEL_ID = "Carve/LaMa-ONNX";
export const LAMA_UPSTREAM_ID = "advimman/lama";
export const LAMA_DTYPE = "fp32";
export const LAMA_SIZE_MB = 208;

export const TOTAL_PACK_SIZE_MB = 298;
export const MAX_WORKING_SIDE = 896;
export const MAX_UPLOAD_BYTES = 32 * 1024 * 1024;
export const MAX_HISTORY_STATES = 16;

export const TOOL_MODES = Object.freeze([
  "point-keep",
  "point-exclude",
  "box",
  "brush",
  "erase",
]);

export const VIEW_MODES = Object.freeze(["edit", "wipe", "fill"]);

export const EXPORT_FORMATS = Object.freeze([
  Object.freeze({ id: "png", label: "PNG (Lossless)", mime: "image/png", lossy: false }),
  Object.freeze({ id: "webp", label: "WebP (90%)", mime: "image/webp", lossy: true, quality: 0.9 }),
]);

export const SAMPLE_PLATES = Object.freeze([
  Object.freeze({
    id: "sample-river",
    label: "Yosemite River",
    subtitle: "Boulder & log removal",
    relSrc: "../../models/sam2-segmentation/sample-river.jpg",
    alt: "Yosemite Valley river at golden hour with boulders and a fallen log",
    hintPoint: Object.freeze({ x: 0.41, y: 0.78, label: 1 }),
    attribution: "King of Hearts — Wikimedia Commons — CC BY-SA 3.0",
  }),
  Object.freeze({
    id: "sample-room",
    label: "Historic Bedroom",
    subtitle: "Tray & frame cleanup",
    relSrc: "../../models/sam2-segmentation/sample-room.jpg",
    alt: "Historic bedroom with wooden headboard, breakfast tray, and wall painting",
    hintPoint: Object.freeze({ x: 0.35, y: 0.65, label: 1 }),
    attribution: "Sgerbic — Wikimedia Commons — CC BY-SA 4.0",
  }),
  Object.freeze({
    id: "sample-cats",
    label: "Tuxedo Cat",
    subtitle: "Subject separation",
    relSrc: "../../models/sam2-segmentation/sample-cats.jpg",
    alt: "Black-and-white tuxedo cat resting on a patterned sofa",
    hintPoint: Object.freeze({ x: 0.52, y: 0.54, label: 1 }),
    attribution: "Smirkybec — Wikimedia Commons — CC BY-SA 4.0",
  }),
]);

export function getSamplePlateById(id) {
  return SAMPLE_PLATES.find((p) => p.id === id) || SAMPLE_PLATES[0];
}

export function clampNumber(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    throw new Error("Image has zero intrinsic dimensions or could not be decoded.");
  }
  return { width: Math.round(w), height: Math.round(h) };
}

export function computeWorkingDimensions(naturalWidth, naturalHeight, maxSide = MAX_WORKING_SIDE) {
  const nat = validateImageDimensions(naturalWidth, naturalHeight);
  const longest = Math.max(nat.width, nat.height);
  const scale = longest > maxSide ? maxSide / longest : 1;
  return {
    width: Math.max(1, Math.round(nat.width * scale)),
    height: Math.max(1, Math.round(nat.height * scale)),
    scale,
  };
}

export function projectClientToImage(clientX, clientY, rect, imgWidth, imgHeight) {
  const rw = rect && rect.width > 0 ? rect.width : 1;
  const rh = rect && rect.height > 0 ? rect.height : 1;
  const nx = clampNumber((clientX - (rect?.left ?? 0)) / rw, 0, 1, 0);
  const ny = clampNumber((clientY - (rect?.top ?? 0)) / rh, 0, 1, 0);
  const x = clampNumber(Math.round(nx * imgWidth), 0, Math.max(0, imgWidth - 1), 0);
  const y = clampNumber(Math.round(ny * imgHeight), 0, Math.max(0, imgHeight - 1), 0);
  return { nx, ny, x, y };
}

export function normalizeBoxCoords(x1, y1, x2, y2) {
  const ax = clampNumber(x1, 0, 1, 0);
  const ay = clampNumber(y1, 0, 1, 0);
  const bx = clampNumber(x2, 0, 1, 0);
  const by = clampNumber(y2, 0, 1, 0);
  return [Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by)];
}

/**
 * Resample a binary Uint8Array mask from (srcW, srcH) to (dstW, dstH) via nearest-neighbor.
 */
export function resampleMaskNearest(srcMask, srcW, srcH, dstW, dstH) {
  const out = new Uint8Array(dstW * dstH);
  if (!srcMask || srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0) return out;
  if (srcW === dstW && srcH === dstH) {
    out.set(srcMask);
    return out;
  }
  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(srcH - 1, Math.floor((y * srcH) / dstH));
    const dstRow = y * dstW;
    const srcRow = sy * srcW;
    for (let x = 0; x < dstW; x++) {
      const sx = Math.min(srcW - 1, Math.floor((x * srcW) / dstW));
      out[dstRow + x] = srcMask[srcRow + sx] ? 1 : 0;
    }
  }
  return out;
}

/**
 * Combine an optional SAM 2.1 mask plane with manual freehand brush/eraser overrides.
 * brushMask entries: +1 = force include, -1 = force exclude, 0 = defer to SAM mask.
 */
export function combineMasks(samMask, brushMask, width, height) {
  const total = Math.max(0, width * height);
  const out = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    const b = brushMask ? brushMask[i] : 0;
    if (b > 0) out[i] = 1;
    else if (b < 0) out[i] = 0;
    else out[i] = samMask && samMask[i] ? 1 : 0;
  }
  return out;
}

/**
 * Exact O(W*H) 2-pass Euclidean Distance Transform (squared distance to nearest foreground pixel)
 * followed by thresholding at radiusPx^2 for true circular morphological mask dilation.
 */
export function dilateMask(mask, width, height, radiusPx) {
  const total = width * height;
  const out = new Uint8Array(total);
  if (!mask || total === 0) return out;
  const r = Math.max(0, Math.round(Number(radiusPx) || 0));
  if (r === 0) {
    out.set(mask);
    return out;
  }

  const INF = width + height + 16;
  const g = new Int32Array(total);

  // Pass 1: column-wise vertical 1D distance
  for (let x = 0; x < width; x++) {
    g[x] = mask[x] ? 0 : INF;
    for (let y = 1; y < height; y++) {
      const idx = y * width + x;
      g[idx] = mask[idx] ? 0 : g[idx - width] + 1;
    }
    for (let y = height - 2; y >= 0; y--) {
      const idx = y * width + x;
      const below = g[idx + width] + 1;
      if (below < g[idx]) g[idx] = below;
    }
  }

  // Pass 2: row-wise parabolic lower envelope (Meijster / Felzenszwalb exact EDT)
  const r2 = r * r;
  const v = new Int32Array(width);
  const z = new Float64Array(width + 1);
  const f = new Float64Array(width);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    let hasFg = false;
    for (let x = 0; x < width; x++) {
      const d = g[row + x];
      f[x] = d >= INF ? 1e12 : d * d;
      if (d <= r) hasFg = true;
    }
    if (!hasFg) continue;

    let k = 0;
    v[0] = 0;
    z[0] = -1e18;
    z[1] = 1e18;
    for (let q = 1; q < width; q++) {
      let s = 0;
      while (true) {
        const p = v[k];
        s = ((f[q] + q * q) - (f[p] + p * p)) / (2 * (q - p));
        if (s > z[k]) break;
        k -= 1;
        if (k < 0) {
          k = 0;
          break;
        }
      }
      k += 1;
      v[k] = q;
      z[k] = s;
      z[k + 1] = 1e18;
    }

    let j = 0;
    for (let q = 0; q < width; q++) {
      while (z[j + 1] < q) j += 1;
      const p = v[j];
      const dx = q - p;
      const distSq = dx * dx + f[p];
      if (distSq <= r2) out[row + q] = 1;
    }
  }

  return out;
}

export function paintBrushDisc(brushMask, width, height, cx, cy, radiusPx, value) {
  if (!brushMask || width <= 0 || height <= 0) return;
  const r = Math.max(1, Number(radiusPx) || 1);
  const r2 = r * r;
  const x0 = Math.max(0, Math.floor(cx - r));
  const x1 = Math.min(width - 1, Math.ceil(cx + r));
  const y0 = Math.max(0, Math.floor(cy - r));
  const y1 = Math.min(height - 1, Math.ceil(cy + r));
  for (let y = y0; y <= y1; y++) {
    const dy = y - cy;
    const dy2 = dy * dy;
    const row = y * width;
    for (let x = x0; x <= x1; x++) {
      const dx = x - cx;
      if (dx * dx + dy2 <= r2) {
        brushMask[row + x] = value;
      }
    }
  }
}

export function paintBrushSegment(brushMask, width, height, ax, ay, bx, by, diameterPx, value) {
  const radius = Math.max(1, diameterPx / 2);
  const dist = Math.hypot(bx - ax, by - ay);
  const step = Math.max(1, radius * 0.35);
  const steps = Math.max(1, Math.ceil(dist / step));
  for (let i = 0; i <= steps; i++) {
    const t = steps === 0 ? 0 : i / steps;
    paintBrushDisc(brushMask, width, height, ax + (bx - ax) * t, ay + (by - ay) * t, radius, value);
  }
}

export function computeMaskCoverage(mask) {
  if (!mask || !mask.length) return { count: 0, total: 0, fraction: 0, pct: 0 };
  let count = 0;
  for (let i = 0; i < mask.length; i++) {
    if (mask[i]) count += 1;
  }
  const total = mask.length;
  const fraction = total > 0 ? count / total : 0;
  return {
    count,
    total,
    fraction,
    pct: Math.round(fraction * 1000) / 10,
  };
}

export function buildWhiteOnBlackMaskRgba(mask, width, height) {
  const total = width * height;
  const rgba = new Uint8ClampedArray(total * 4);
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const v = mask[i] ? 255 : 0;
    rgba[o] = v;
    rgba[o + 1] = v;
    rgba[o + 2] = v;
    rgba[o + 3] = 255;
  }
  return rgba;
}

export function buildMaskTintRgba(mask, width, height, rgb = [63, 53, 232], fillAlpha = 128) {
  const total = width * height;
  const rgba = new Uint8ClampedArray(total * 4);
  const [r, g, b] = rgb;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!mask[i]) continue;
      const boundary = x === 0 || y === 0 || x === width - 1 || y === height - 1 ||
        !mask[i - 1] || !mask[i + 1] || !mask[i - width] || !mask[i + width];
      const o = i * 4;
      rgba[o] = r;
      rgba[o + 1] = g;
      rgba[o + 2] = b;
      rgba[o + 3] = boundary ? 245 : fillAlpha;
    }
  }
  return rgba;
}

/**
 * Composite LaMa's filled pixels over `baseRgba` strictly inside `mask`, leaving all unmasked
 * background pixels 100% identical to `baseRgba` with an optional 1–2px interior edge feather.
 */
export function compositeInpaintedRegion({
  baseRgba,
  lamaRgba,
  mask,
  width,
  height,
  featherPx = 2,
}) {
  const total = width * height;
  const out = new Uint8ClampedArray(baseRgba);
  if (!lamaRgba || !mask || total === 0) return out;

  // Compute gentle interior feather weight on boundary pixels (distance to nearest 0 pixel)
  const fPx = Math.max(0, Math.round(Number(featherPx) || 0));
  const weights = new Float32Array(total);
  if (fPx <= 0) {
    for (let i = 0; i < total; i++) weights[i] = mask[i] ? 1 : 0;
  } else {
    const dist = new Int16Array(total);
    const INF = fPx + 4;
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!mask[i]) {
          dist[i] = 0;
        } else {
          const left = x > 0 ? dist[i - 1] : 0;
          const up = y > 0 ? dist[i - width] : 0;
          dist[i] = Math.min(INF, Math.min(left, up) + 1);
        }
      }
    }
    for (let y = height - 1; y >= 0; y--) {
      const row = y * width;
      for (let x = width - 1; x >= 0; x--) {
        const i = row + x;
        if (!mask[i]) continue;
        const right = x < width - 1 ? dist[i + 1] : 0;
        const down = y < height - 1 ? dist[i + width] : 0;
        dist[i] = Math.min(dist[i], Math.min(right, down) + 1);
      }
    }
    for (let i = 0; i < total; i++) {
      if (!mask[i]) continue;
      weights[i] = Math.min(1, dist[i] / (fPx + 1));
    }
  }

  for (let i = 0; i < total; i++) {
    const w = weights[i];
    if (w <= 0) continue;
    const o = i * 4;
    const inv = 1 - w;
    out[o] = Math.round(baseRgba[o] * inv + lamaRgba[o] * w);
    out[o + 1] = Math.round(baseRgba[o + 1] * inv + lamaRgba[o + 1] * w);
    out[o + 2] = Math.round(baseRgba[o + 2] * inv + lamaRgba[o + 2] * w);
    out[o + 3] = 255;
  }
  return out;
}

// ── Undo / Redo Non-Destructive History Stack ────────────────────────────────

export function createHistoryState(initialSnapshot) {
  return {
    entries: [initialSnapshot],
    index: 0,
  };
}

export function pushHistoryState(history, snapshot, maxStates = MAX_HISTORY_STATES) {
  const base = history?.entries ? history.entries.slice(0, history.index + 1) : [];
  base.push(snapshot);
  while (base.length > maxStates) {
    // Keep original index 0 anchored, drop oldest intermediate edit
    if (base.length > 2) base.splice(1, 1);
    else base.shift();
  }
  return {
    entries: base,
    index: base.length - 1,
  };
}

export function canUndo(history) {
  return Boolean(history && history.index > 0);
}

export function canRedo(history) {
  return Boolean(history && history.entries && history.index < history.entries.length - 1);
}

export function stepUndo(history) {
  if (!canUndo(history)) return history;
  return {
    entries: history.entries,
    index: history.index - 1,
  };
}

export function stepRedo(history) {
  if (!canRedo(history)) return history;
  return {
    entries: history.entries,
    index: history.index + 1,
  };
}

// ── Formatting & Metadata JSON ───────────────────────────────────────────────

export function formatByteSize(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return "–";
  if (n < 1024) return `${Math.round(n)} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatMagicCanvasJson({
  exportedAt = new Date().toISOString(),
  sourceId = "sample-river",
  sourceLabel = "Yosemite River",
  sourceAttribution = "",
  naturalWidth = 0,
  naturalHeight = 0,
  workingWidth = 0,
  workingHeight = 0,
  samMetrics = null,
  lamaMetrics = null,
  maskConfig = null,
  historySummary = null,
  exportInfo = null,
} = {}) {
  return JSON.stringify(
    {
      schema: "webai.magic-canvas.v1",
      exportedAt,
      privacy: "zero-egress (100% local in-browser WebAssembly execution)",
      source: {
        id: sourceId,
        label: sourceLabel,
        attribution: sourceAttribution,
        naturalDimensions: { width: naturalWidth, height: naturalHeight },
        workingDimensions: { width: workingWidth, height: workingHeight },
      },
      pipeline: {
        stage1: {
          name: "SAM 2.1 Hiera Tiny",
          modelId: "onnx-community/sam2.1-hiera-tiny-ONNX",
          upstreamModel: SAM2_UPSTREAM_ID,
          dtype: SAM2_DTYPE,
          sizeMB: SAM2_SIZE_MB,
          backend: samMetrics?.device || "wasm",
          encodeMs: samMetrics?.encodeMs ?? null,
          segmentMs: samMetrics?.segmentMs ?? null,
          embeddingLevels: samMetrics?.embeddingLevels ?? null,
          scores: samMetrics?.scores || [],
          chosenCandidateIndex: samMetrics?.chosenCandidate ?? null,
        },
        stage2: {
          name: "LaMa Fourier Inpainting",
          modelId: "Carve/LaMa-ONNX",
          upstreamModel: LAMA_UPSTREAM_ID,
          dtype: LAMA_DTYPE,
          sizeMB: LAMA_SIZE_MB,
          backend: lamaMetrics?.device || "wasm",
          inpaintMs: lamaMetrics?.infMs ?? null,
          totalMs: lamaMetrics?.ms ?? null,
          holeFraction: lamaMetrics?.holeFraction ?? null,
        },
      },
      mask: maskConfig ||
        { dilationPx: 4, brushSizePx: 32, areaPct: 0, pointsCount: 0, hasBox: false },
      history: historySummary || { stepIndex: 0, totalSteps: 1 },
      export: exportInfo
        ? {
          ...exportInfo,
          formattedSize: formatByteSize(exportInfo.bytes),
        }
        : null,
    },
    null,
    2,
  );
}
