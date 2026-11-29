// Sticker Forge — Pure, DOM-free core engine for Tactile Die-Cut Vinyl Sticker & Poster Composer.
//
// Grounded chained models (Tier 1 < 150 MB total, 100% CPU WASM compatible):
//   Stage 1: onnx-community/rtdetr_v2_r18vd-ONNX (upstream PekingU/rtdetr_v2_r18vd, ~21 MB q8 WASM, Apache-2.0)
//   Stage 2: Xenova/sam-vit-base (upstream facebook/sam-vit-base, 105.99 MB q8 WASM, Apache-2.0)
//
// Zero DOM / browser globals: safe to import directly in Node unit tests and Web Workers.

export const RTDETR_MODEL_ID = "onnx-community/rtdetr_v2_r18vd-ONNX";
export const RTDETR_UPSTREAM_ID = "PekingU/rtdetr_v2_r18vd";
export const RTDETR_DTYPE = "q8";
export const RTDETR_SIZE_MB = 21;

export const SAM_MODEL_ID = "Xenova/sam-vit-base";
export const SAM_UPSTREAM_ID = "facebook/sam-vit-base";
export const SAM_DTYPE = "q8";
export const SAM_SIZE_MB = 105.99;

export const TOTAL_PACK_SIZE_MB = 127;
export const MAX_WORKING_SIDE = 960;
export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
export const MIN_IMAGE_EDGE = 2;
export const MAX_IMAGE_EDGE = 8192;

export const MASK_LAYER_LABELS = Object.freeze(["Sub-part", "Part", "Whole"]);

// Curated zero-person rights-cleared presets from media/manifest.json (verbatim attributions).
export const SAMPLE_PLATES = Object.freeze([
  Object.freeze({
    id: "obj-cat",
    label: "Tuxedo Cat",
    subtitle: "Cat & Sofa · CC BY-SA 4.0",
    relSrc: "../../media/assets/obj-cat.jpg",
    repoPath: "media/assets/obj-cat.jpg",
    alt: "A black-and-white domestic cat sitting on a cushioned sofa",
    creator: "Smirkybec",
    license: "CC-BY-SA-4.0",
    licenseName: "CC BY-SA 4.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Female_cat_sitting_down_on_sofa.jpg",
    attribution:
      "Smirkybec — Female cat sitting down on sofa.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    defaultPoint: Object.freeze({ x: 0.48, y: 0.48, label: 1 }),
  }),
  Object.freeze({
    id: "food-pizza",
    label: "Plated Pizza",
    subtitle: "Pizza & Fork · CC BY-SA 4.0",
    relSrc: "../../media/assets/food-pizza.jpg",
    repoPath: "media/assets/food-pizza.jpg",
    alt: "A cooked round pizza served on a patterned plate beside a fork and knife",
    creator: "JIP",
    license: "CC-BY-SA-4.0",
    licenseName: "CC BY-SA 4.0",
    sourceUrl:
      "https://commons.wikimedia.org/wiki/File:Convenience_food_pizza_on_a_round_plate.jpg",
    attribution:
      "JIP — Convenience food pizza on a round plate.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    defaultPoint: Object.freeze({ x: 0.48, y: 0.52, label: 1 }),
  }),
  Object.freeze({
    id: "bicycle-object",
    label: "Mountain Bike",
    subtitle: "Bicycle · Public Domain",
    relSrc: "../../media/assets/bicycle-object.jpg",
    repoPath: "media/assets/bicycle-object.jpg",
    alt: "A yellow mountain bicycle leaning against a light stone wall in snow",
    creator: "Ingolfson",
    license: "Public-Domain",
    licenseName: "Public domain",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AMountain_Bike_In_The_Snow.jpg",
    attribution:
      "Ingolfson — Mountain Bike In The Snow.jpg — via Wikimedia Commons — Public domain",
    defaultPoint: Object.freeze({ x: 0.49, y: 0.56, label: 1 }),
  }),
  Object.freeze({
    id: "fruit-still-life",
    label: "Citrus Slices",
    subtitle: "Fruits · Public Domain",
    relSrc: "../../media/assets/fruit-still-life.jpg",
    repoPath: "media/assets/fruit-still-life.jpg",
    alt: "Backlit sliced oranges, lemons, limes, and grapefruits arranged flat",
    creator: "Scott Bauer, USDA",
    license: "Public-Domain",
    licenseName: "Public domain",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3ACitrus_fruits.jpg",
    attribution: "Scott Bauer, USDA — Citrus fruits.jpg — via Wikimedia Commons — Public domain",
    defaultPoint: Object.freeze({ x: 0.30, y: 0.52, label: 1 }),
  }),
]);

export const VINYL_THEMES = Object.freeze([
  Object.freeze({
    id: "warm-paper",
    label: "Warm Paper",
    rgba: Object.freeze([249, 248, 244, 255]),
    fillCss: "rgb(249 248 244)",
    strokeCss: "rgb(212 204 192)",
    textCss: "rgb(25 24 22)",
  }),
  Object.freeze({
    id: "indigo",
    label: "Indigo",
    rgba: Object.freeze([63, 53, 232, 255]),
    fillCss: "rgb(63 53 232)",
    strokeCss: "rgb(49 40 204)",
    textCss: "rgb(255 255 255)",
  }),
  Object.freeze({
    id: "sunburst",
    label: "Sunburst",
    rgba: Object.freeze([242, 196, 100, 255]),
    fillCss: "rgb(242 196 100)",
    strokeCss: "rgb(138 90 0)",
    textCss: "rgb(25 24 22)",
  }),
  Object.freeze({
    id: "obsidian",
    label: "Obsidian",
    rgba: Object.freeze([25, 24, 22, 255]),
    fillCss: "rgb(25 24 22)",
    strokeCss: "rgb(87 83 78)",
    textCss: "rgb(249 248 244)",
  }),
  Object.freeze({
    id: "transparent",
    label: "Transparent",
    rgba: Object.freeze([0, 0, 0, 0]),
    fillCss: "transparent",
    strokeCss: "rgb(133 126 116)",
    textCss: "rgb(25 24 22)",
  }),
]);

export const BOARD_THEMES = Object.freeze([
  Object.freeze({
    id: "kraft",
    label: "Warm Paper",
    bgCss: "rgb(249 248 244)",
    dotCss: "rgb(212 204 192)",
    frameCss: "rgb(226 221 211)",
    captionCss: "rgb(87 83 78)",
  }),
  Object.freeze({
    id: "dot-grid",
    label: "Studio Grid",
    bgCss: "rgb(242 239 232)",
    dotCss: "rgb(174 166 154)",
    frameCss: "rgb(133 126 116)",
    captionCss: "rgb(25 24 22)",
  }),
  Object.freeze({
    id: "indigo-poster",
    label: "Indigo Poster",
    bgCss: "rgb(28 25 84)",
    dotCss: "rgb(98 92 214)",
    frameCss: "rgb(140 180 255)",
    captionCss: "rgb(239 236 230)",
  }),
  Object.freeze({
    id: "obsidian-matte",
    label: "Obsidian Matte",
    bgCss: "rgb(21 20 18)",
    dotCss: "rgb(64 59 53)",
    frameCss: "rgb(122 115 105)",
    captionCss: "rgb(239 236 230)",
  }),
]);

export function clampNumber(value, min, max, fallback) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

export function getSamplePlateById(id) {
  return SAMPLE_PLATES.find((p) => p.id === id) || SAMPLE_PLATES[0];
}

export function getVinylThemeById(id) {
  return VINYL_THEMES.find((t) => t.id === id) || VINYL_THEMES[0];
}

export function getBoardThemeById(id) {
  return BOARD_THEMES.find((t) => t.id === id) || BOARD_THEMES[0];
}

export function validateImageDimensions(width, height) {
  const w = Math.floor(Number(width));
  const h = Math.floor(Number(height));
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < MIN_IMAGE_EDGE || h < MIN_IMAGE_EDGE) {
    throw new Error(
      `Image has zero intrinsic dimensions (${width}×${height}); provide a valid raster image.`,
    );
  }
  if (w > MAX_IMAGE_EDGE || h > MAX_IMAGE_EDGE) {
    throw new Error(`Image dimensions (${w}×${h}) exceed ${MAX_IMAGE_EDGE} px limit.`);
  }
  return { width: w, height: h };
}

export function computeWorkingDimensions(naturalWidth, naturalHeight, maxSide = MAX_WORKING_SIDE) {
  const { width: w, height: h } = validateImageDimensions(naturalWidth, naturalHeight);
  const limit = clampNumber(maxSide, 64, 2048, MAX_WORKING_SIDE);
  const longest = Math.max(w, h);
  if (longest <= limit) return { width: w, height: h, scale: 1 };
  const scale = limit / longest;
  return {
    width: Math.max(2, Math.round(w * scale)),
    height: Math.max(2, Math.round(h * scale)),
    scale,
  };
}

export function projectClientToImage(clientX, clientY, rect, imgWidth, imgHeight) {
  const rw = Math.max(1, Number(rect?.width) || 1);
  const rh = Math.max(1, Number(rect?.height) || 1);
  const nx = clampNumber((Number(clientX) - Number(rect?.left || 0)) / rw, 0, 1, 0.5);
  const ny = clampNumber((Number(clientY) - Number(rect?.top || 0)) / rh, 0, 1, 0.5);
  const w = Math.max(1, Math.floor(Number(imgWidth) || 1));
  const h = Math.max(1, Math.floor(Number(imgHeight) || 1));
  return {
    nx,
    ny,
    x: clampNumber(Math.round(nx * (w - 1)), 0, w - 1, 0),
    y: clampNumber(Math.round(ny * (h - 1)), 0, h - 1, 0),
  };
}

export function formatByteSize(bytes) {
  const b = Math.max(0, Number(bytes) || 0);
  if (b < 1024) return `${Math.round(b)} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / (1024 * 1024)).toFixed(2)} MB`;
}

// ── Stage 1 Proposal Filtering & Prompt Derivation ───────────────────────────

export function filterAndRankProposals(detections, threshold = 0.35, width = 1, height = 1) {
  const w = Math.max(1, Number(width) || 1);
  const h = Math.max(1, Number(height) || 1);
  const minScore = clampNumber(threshold, 0.05, 0.99, 0.35);
  const list = Array.isArray(detections) ? detections : [];
  return list
    .filter((d) => d && Number(d.score) >= minScore && d.box)
    .map((d, idx) => {
      const xmin = clampNumber(d.box.xmin, 0, w, 0);
      const ymin = clampNumber(d.box.ymin, 0, h, 0);
      const xmax = clampNumber(d.box.xmax, xmin, w, w);
      const ymax = clampNumber(d.box.ymax, ymin, h, h);
      const cx = clampNumber(((xmin + xmax) * 0.5) / w, 0.01, 0.99, 0.5);
      const cy = clampNumber(((ymin + ymax) * 0.5) / h, 0.01, 0.99, 0.5);
      const areaFraction = Math.max(0, ((xmax - xmin) * (ymax - ymin)) / (w * h));
      return {
        id: `prop-${idx}-${String(d.label || "object").replace(/\W+/g, "-")}`,
        index: idx,
        label: String(d.label || "object"),
        score: Number(d.score),
        box: { xmin, ymin, xmax, ymax },
        normBox: {
          xmin: xmin / w,
          ymin: ymin / h,
          xmax: xmax / w,
          ymax: ymax / h,
        },
        centerPoint: { x: cx, y: cy, label: 1 },
        areaFraction,
      };
    })
    .sort((a, b) => b.score - a.score);
}

export function hitTestProposal(proposals, nx, ny) {
  const list = Array.isArray(proposals) ? proposals : [];
  let best = null;
  let bestArea = Infinity;
  for (const p of list) {
    const b = p.normBox;
    if (!b) continue;
    if (nx >= b.xmin && nx <= b.xmax && ny >= b.ymin && ny <= b.ymax) {
      const area = (b.xmax - b.xmin) * (b.ymax - b.ymin);
      if (area < bestArea) {
        bestArea = area;
        best = p;
      }
    }
  }
  return best;
}

// ── Exact O(W×H) Euclidean Distance Transform & Mask Dilation ────────────────

const INF_DIST = 1e12;

function edt1d(f, n) {
  const d = new Float64Array(n);
  const v = new Int32Array(n);
  const z = new Float64Array(n + 1);
  let k = 0;
  v[0] = 0;
  z[0] = -INF_DIST;
  z[1] = INF_DIST;
  for (let q = 1; q < n; q++) {
    let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (k > 0 && s <= z[k]) {
      k--;
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = INF_DIST;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const dx = q - v[k];
    d[q] = dx * dx + f[v[k]];
  }
  return d;
}

/**
 * Exact two-pass O(W×H) Felzenszwalb-Huttenlocher squared Euclidean distance transform.
 * Returns a Uint8Array binary mask dilated by `radiusPx` (0..24 px).
 */
export function dilateMask(mask, width, height, radiusPx) {
  const w = Math.floor(Number(width) || 0);
  const h = Math.floor(Number(height) || 0);
  const r = clampNumber(radiusPx, 0, 48, 0);
  if (!mask || w <= 0 || h <= 0) return new Uint8Array(0);
  const total = w * h;
  if (r <= 0) {
    const copy = new Uint8Array(total);
    for (let i = 0; i < total; i++) copy[i] = mask[i] ? 1 : 0;
    return copy;
  }

  let hasAny = false;
  for (let i = 0; i < total; i++) {
    if (mask[i]) {
      hasAny = true;
      break;
    }
  }
  if (!hasAny) return new Uint8Array(total);

  const grid = new Float64Array(total);
  const colF = new Float64Array(h);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) {
      colF[y] = mask[y * w + x] ? 0 : INF_DIST;
    }
    const dCol = edt1d(colF, h);
    for (let y = 0; y < h; y++) {
      grid[y * w + x] = dCol[y];
    }
  }

  const out = new Uint8Array(total);
  const rSq = r * r + 1e-6;
  const rowF = new Float64Array(w);
  for (let y = 0; y < h; y++) {
    const off = y * w;
    for (let x = 0; x < w; x++) rowF[x] = grid[off + x];
    const dRow = edt1d(rowF, w);
    for (let x = 0; x < w; x++) {
      out[off + x] = dRow[x] <= rSq ? 1 : 0;
    }
  }
  return out;
}

export function computeMaskBounds(mask, width, height, padPx = 0) {
  const w = Math.floor(Number(width) || 0);
  const h = Math.floor(Number(height) || 0);
  if (!mask || w <= 0 || h <= 0) {
    return {
      empty: true,
      minX: 0,
      minY: 0,
      maxX: 0,
      maxY: 0,
      width: 0,
      height: 0,
      count: 0,
      pct: 0,
    };
  }
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;
  let count = 0;
  for (let y = 0; y < h; y++) {
    const off = y * w;
    for (let x = 0; x < w; x++) {
      if (!mask[off + x]) continue;
      count++;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }
  if (count === 0) {
    return {
      empty: true,
      minX: 0,
      minY: 0,
      maxX: 0,
      maxY: 0,
      width: 0,
      height: 0,
      count: 0,
      pct: 0,
    };
  }
  const pad = Math.max(0, Math.round(Number(padPx) || 0));
  const bx0 = Math.max(0, minX - pad);
  const by0 = Math.max(0, minY - pad);
  const bx1 = Math.min(w - 1, maxX + pad);
  const by1 = Math.min(h - 1, maxY + pad);
  return {
    empty: false,
    minX: bx0,
    minY: by0,
    maxX: bx1,
    maxY: by1,
    width: bx1 - bx0 + 1,
    height: by1 - by0 + 1,
    count,
    pct: Number(((count / (w * h)) * 100).toFixed(1)),
  };
}

// ── Marching Squares Vector Contour Extraction ───────────────────────────────

// Edge indices around a 2x2 cell: 0 = Top, 1 = Right, 2 = Bottom, 3 = Left.
const MS_SEGMENTS = {
  0: [],
  1: [[3, 2]],
  2: [[2, 1]],
  3: [[3, 1]],
  4: [[1, 0]],
  5: [[3, 0], [1, 2]],
  6: [[2, 0]],
  7: [[3, 0]],
  8: [[0, 3]],
  9: [[0, 2]],
  10: [[0, 1], [2, 3]],
  11: [[0, 1]],
  12: [[1, 3]],
  13: [[1, 2]],
  14: [[2, 3]],
  15: [],
};

function edgePoint(cx, cy, edge) {
  if (edge === 0) return [cx + 0.5, cy];
  if (edge === 1) return [cx + 1, cy + 0.5];
  if (edge === 2) return [cx + 0.5, cy + 1];
  return [cx, cy + 0.5];
}

function neighborStep(cx, cy, exitEdge) {
  if (exitEdge === 0) return [cx, cy - 1, 2];
  if (exitEdge === 1) return [cx + 1, cy, 3];
  if (exitEdge === 2) return [cx, cy + 1, 0];
  return [cx - 1, cy, 1];
}

export function chaikinSmoothClosed(pts, iterations = 1) {
  let curr = pts;
  const iters = Math.max(0, Math.min(4, Math.floor(Number(iterations) || 0)));
  for (let it = 0; it < iters; it++) {
    if (curr.length < 3) break;
    const next = [];
    for (let i = 0; i < curr.length; i++) {
      const a = curr[i];
      const b = curr[(i + 1) % curr.length];
      next.push([0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]]);
      next.push([0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]]);
    }
    curr = next;
  }
  return curr;
}

function pointSegmentDistSq(p, a, b) {
  const vx = b[0] - a[0];
  const vy = b[1] - a[1];
  const wx = p[0] - a[0];
  const wy = p[1] - a[1];
  const lenSq = vx * vx + vy * vy;
  if (lenSq <= 1e-12) return wx * wx + wy * wy;
  const t = Math.max(0, Math.min(1, (wx * vx + wy * vy) / lenSq));
  const px = a[0] + t * vx;
  const py = a[1] + t * vy;
  const dx = p[0] - px;
  const dy = p[1] - py;
  return dx * dx + dy * dy;
}

function rdpOpen(pts, tolSq) {
  if (pts.length <= 2) return pts;
  let maxDistSq = -1;
  let splitIdx = -1;
  const first = pts[0];
  const last = pts[pts.length - 1];
  for (let i = 1; i < pts.length - 1; i++) {
    const d = pointSegmentDistSq(pts[i], first, last);
    if (d > maxDistSq) {
      maxDistSq = d;
      splitIdx = i;
    }
  }
  if (maxDistSq > tolSq && splitIdx > 0) {
    const left = rdpOpen(pts.slice(0, splitIdx + 1), tolSq);
    const right = rdpOpen(pts.slice(splitIdx), tolSq);
    return left.slice(0, -1).concat(right);
  }
  return [first, last];
}

export function simplifyClosedPolygon(pts, tolerance = 1.2) {
  if (!Array.isArray(pts) || pts.length <= 4) return pts || [];
  const tolSq = Math.max(0, Number(tolerance) || 0) ** 2;
  if (tolSq <= 0) return pts;
  const mid = Math.floor(pts.length / 2);
  const p1 = rdpOpen(pts.slice(0, mid + 1), tolSq);
  const p2 = rdpOpen(pts.slice(mid).concat([pts[0]]), tolSq);
  const merged = p1.slice(0, -1).concat(p2.slice(0, -1));
  return merged.length >= 3 ? merged : pts.slice(0, 3);
}

/**
 * Extract closed vector contour loops from a binary mask using Marching Squares on a 1px-padded
 * grid, returning coordinates in [0..width, 0..height] space plus an SVG evenodd path string.
 */
export function extractMarchingSquaresContours(
  mask,
  width,
  height,
  { smoothIterations = 2, simplifyTolerance = 1.1, minPoints = 6, offsetX = 0, offsetY = 0 } = {},
) {
  const w = Math.floor(Number(width) || 0);
  const h = Math.floor(Number(height) || 0);
  if (!mask || w <= 0 || h <= 0) return { loops: [], pathD: "", vertexCount: 0 };

  // Padded (w+2) x (h+2) binary image so border pixels form closed contours automatically.
  const pw = w + 2;
  const ph = h + 2;
  const cellsW = pw - 1;
  const cellsH = ph - 1;

  const at = (px, py) => {
    const ix = px - 1;
    const iy = py - 1;
    if (ix < 0 || iy < 0 || ix >= w || iy >= h) return 0;
    return mask[iy * w + ix] ? 1 : 0;
  };

  const cellCode = new Uint8Array(cellsW * cellsH);
  for (let cy = 0; cy < cellsH; cy++) {
    for (let cx = 0; cx < cellsW; cx++) {
      const tl = at(cx, cy);
      const tr = at(cx + 1, cy);
      const br = at(cx + 1, cy + 1);
      const bl = at(cx, cy + 1);
      cellCode[cy * cellsW + cx] = (tl << 3) | (tr << 2) | (br << 1) | bl;
    }
  }

  const visited = new Set();
  const loops = [];

  for (let sy = 0; sy < cellsH; sy++) {
    for (let sx = 0; sx < cellsW; sx++) {
      const code0 = cellCode[sy * cellsW + sx];
      const segs0 = MS_SEGMENTS[code0];
      if (!segs0 || segs0.length === 0) continue;

      for (const [startIn, startOut] of segs0) {
        const startKey = `${sx},${sy},${startIn},${startOut}`;
        if (visited.has(startKey)) continue;

        const rawLoop = [];
        let cx = sx;
        let cy = sy;
        let inEdge = startIn;
        let outEdge = startOut;
        const maxSteps = cellsW * cellsH * 2 + 8;

        for (let step = 0; step < maxSteps; step++) {
          const segKey = `${cx},${cy},${inEdge},${outEdge}`;
          if (visited.has(segKey)) break;
          visited.add(segKey);

          const [px, py] = edgePoint(cx, cy, outEdge);
          // Shift from padded-grid coords back into [0..w, 0..h] + optional crop offset
          rawLoop.push([
            clampNumber(px - 0.5 - offsetX, 0, w, 0),
            clampNumber(py - 0.5 - offsetY, 0, h, 0),
          ]);

          const [nx, ny, nextIn] = neighborStep(cx, cy, outEdge);
          if (nx < 0 || ny < 0 || nx >= cellsW || ny >= cellsH) break;
          const nextCode = cellCode[ny * cellsW + nx];
          const nextSegs = MS_SEGMENTS[nextCode];
          if (!nextSegs || nextSegs.length === 0) break;

          const matched = nextSegs.find(([eIn]) => eIn === nextIn);
          if (!matched) break;
          cx = nx;
          cy = ny;
          inEdge = matched[0];
          outEdge = matched[1];
          if (cx === sx && cy === sy && inEdge === startIn && outEdge === startOut) {
            break;
          }
        }

        if (rawLoop.length >= minPoints) {
          const smoothed = chaikinSmoothClosed(rawLoop, smoothIterations);
          const simplified = simplifyClosedPolygon(smoothed, simplifyTolerance);
          if (simplified.length >= 3) loops.push(simplified);
        }
      }
    }
  }

  let vertexCount = 0;
  const pathParts = [];
  for (const loop of loops) {
    vertexCount += loop.length;
    const coords = loop.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`);
    pathParts.push(`M ${coords[0]} L ${coords.slice(1).join(" ")} Z`);
  }

  return {
    loops,
    pathD: pathParts.join(" "),
    vertexCount,
  };
}

// ── Die-Cut Vinyl Sticker Pixel Compositor ───────────────────────────────────

/**
 * Composite a cropped die-cut vinyl sticker RGBA buffer from the source photo, binary subject
 * mask, contour thickness (0..24 px), vinyl border theme, and optional glossy sheen.
 */
export function compositeDieCutSticker({
  sourceRgba,
  mask,
  width,
  height,
  borderPx = 10,
  themeId = "warm-paper",
  glossySheen = true,
}) {
  const w = Math.floor(Number(width) || 0);
  const h = Math.floor(Number(height) || 0);
  if (!sourceRgba || !mask || w <= 0 || h <= 0) {
    return null;
  }
  const pad = clampNumber(borderPx, 0, 24, 10);
  const theme = getVinylThemeById(themeId);
  const isTransparentBorder = theme.id === "transparent" || pad === 0;
  const dilated = isTransparentBorder ? dilateMask(mask, w, h, 0) : dilateMask(mask, w, h, pad);
  const bounds = computeMaskBounds(dilated, w, h, 2);
  if (bounds.empty) return null;

  const sw = bounds.width;
  const sh = bounds.height;
  const rgba = new Uint8ClampedArray(sw * sh * 4);
  const [br, bg, bb, ba] = theme.rgba;

  for (let ly = 0; ly < sh; ly++) {
    const sy = bounds.minY + ly;
    for (let lx = 0; lx < sw; lx++) {
      const sx = bounds.minX + lx;
      const srcIdx = sy * w + sx;
      const dstOff = (ly * sw + lx) * 4;
      const inSubject = Boolean(mask[srcIdx]);
      const inVinyl = Boolean(dilated[srcIdx]);

      if (!inVinyl) continue;

      if (inSubject) {
        const sOff = srcIdx * 4;
        let r = sourceRgba[sOff];
        let g = sourceRgba[sOff + 1];
        let b = sourceRgba[sOff + 2];
        if (glossySheen) {
          // Subtle diagonal laminated vinyl specular highlight across top-left facet
          const diag = (lx / sw) * 0.72 + (ly / sh) * 0.28;
          if (diag > 0.28 && diag < 0.44) {
            const band = 1 - Math.abs(diag - 0.36) / 0.08;
            const lift = band * 28;
            r = Math.min(255, Math.round(r + lift));
            g = Math.min(255, Math.round(g + lift));
            b = Math.min(255, Math.round(b + lift));
          }
        }
        rgba[dstOff] = r;
        rgba[dstOff + 1] = g;
        rgba[dstOff + 2] = b;
        rgba[dstOff + 3] = 255;
      } else if (!isTransparentBorder) {
        rgba[dstOff] = br;
        rgba[dstOff + 1] = bg;
        rgba[dstOff + 2] = bb;
        rgba[dstOff + 3] = ba;
      }
    }
  }

  // Extract vector contour in cropped sticker coordinates [0..sw, 0..sh]
  const croppedDilated = new Uint8Array(sw * sh);
  for (let ly = 0; ly < sh; ly++) {
    const sy = bounds.minY + ly;
    for (let lx = 0; lx < sw; lx++) {
      croppedDilated[ly * sw + lx] = dilated[sy * w + (bounds.minX + lx)] ? 1 : 0;
    }
  }
  const contour = extractMarchingSquaresContours(croppedDilated, sw, sh, {
    smoothIterations: 2,
    simplifyTolerance: 1.0,
    minPoints: 6,
  });

  return {
    width: sw,
    height: sh,
    bounds,
    rgba,
    contour,
    borderPx: pad,
    themeId: theme.id,
    glossySheen: Boolean(glossySheen),
  };
}

function escapeXmlAttr(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll('"', "&quot;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

/**
 * Build a standalone vector die-cut sticker .svg using Marching Squares contour paths,
 * <clipPath>, vinyl border stroke/fill, and embedded clipped PNG raster.
 */
export function buildStickerSvg({
  width,
  height,
  contourPathD,
  imageDataUrl = "",
  themeId = "warm-paper",
  borderPx = 10,
  glossySheen = true,
  label = "Sticker",
}) {
  const w = Math.max(1, Math.round(Number(width) || 1));
  const h = Math.max(1, Math.round(Number(height) || 1));
  const theme = getVinylThemeById(themeId);
  const pathD = String(contourPathD || `M 0 0 L ${w} 0 ${w} ${h} 0 ${h} Z`);
  const safeLabel = escapeXmlAttr(label);
  const safeHref = escapeXmlAttr(imageDataUrl);
  const fillCss = theme.id === "transparent" ? "none" : theme.fillCss;
  const strokeWidth = borderPx > 0 ? Math.max(1.5, Math.min(4, borderPx * 0.2)) : 1.5;

  const lines = [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="${safeLabel} die-cut vinyl sticker">`,
    `  <defs>`,
    `    <clipPath id="die-cut-clip">`,
    `      <path d="${escapeXmlAttr(pathD)}" clip-rule="evenodd" />`,
    `    </clipPath>`,
    `  </defs>`,
    `  <path d="${escapeXmlAttr(pathD)}" fill="${
      escapeXmlAttr(fillCss)
    }" fill-rule="evenodd" stroke="${escapeXmlAttr(theme.strokeCss)}" stroke-width="${
      strokeWidth.toFixed(1)
    }" stroke-linejoin="round" />`,
  ];
  if (safeHref) {
    lines.push(
      `  <image href="${safeHref}" width="${w}" height="${h}" clip-path="url(#die-cut-clip)" preserveAspectRatio="none" />`,
    );
  }
  if (glossySheen) {
    lines.push(
      `  <path d="M ${Math.round(w * 0.08)} 0 L ${Math.round(w * 0.44)} 0 L ${
        Math.round(w * 0.14)
      } ${h} L 0 ${h} Z" fill="rgb(255 255 255)" fill-opacity="0.14" clip-path="url(#die-cut-clip)" />`,
    );
  }
  lines.push(`</svg>`);
  return lines.join("\n");
}

// ── Tactile Collage & Postcard Board State Helpers ───────────────────────────

export function createStickerItem({
  id,
  kind = "cutout",
  label = "Sticker",
  text = "",
  width,
  height,
  x = 0.5,
  y = 0.5,
  scale = 1,
  rotationDeg = 0,
  zIndex = 1,
  borderPx = 10,
  themeId = "warm-paper",
  glossySheen = true,
  shadowElevation = true,
  contourPathD = "",
  vertexCount = 0,
}) {
  return {
    id: String(id || `stk-${Date.now()}`),
    kind,
    label: String(label || "Sticker"),
    text: String(text || ""),
    width: Math.max(8, Math.round(Number(width) || 120)),
    height: Math.max(8, Math.round(Number(height) || 120)),
    x: clampNumber(x, 0.04, 0.96, 0.5),
    y: clampNumber(y, 0.04, 0.96, 0.5),
    scale: clampNumber(scale, 0.2, 2.4, 1),
    rotationDeg: clampNumber(rotationDeg, -180, 180, 0),
    zIndex: Math.round(Number(zIndex) || 1),
    borderPx: clampNumber(borderPx, 0, 24, 10),
    themeId: getVinylThemeById(themeId).id,
    glossySheen: Boolean(glossySheen),
    shadowElevation: Boolean(shadowElevation),
    contourPathD: String(contourPathD || ""),
    vertexCount: Math.max(0, Math.round(Number(vertexCount) || 0)),
  };
}

export function normalizeStickerZOrder(items) {
  return [...(items || [])]
    .sort((a, b) => a.zIndex - b.zIndex)
    .map((item, idx) => ({ ...item, zIndex: idx + 1 }));
}

export function updateStickerTransform(items, id, patch = {}) {
  return (items || []).map((item) => {
    if (item.id !== id) return item;
    return {
      ...item,
      x: patch.x !== undefined ? clampNumber(patch.x, 0.04, 0.96, item.x) : item.x,
      y: patch.y !== undefined ? clampNumber(patch.y, 0.04, 0.96, item.y) : item.y,
      scale: patch.scale !== undefined
        ? clampNumber(patch.scale, 0.2, 2.4, item.scale)
        : item.scale,
      rotationDeg: patch.rotationDeg !== undefined
        ? clampNumber(patch.rotationDeg, -180, 180, item.rotationDeg)
        : item.rotationDeg,
    };
  });
}

export function reorderSticker(items, id, direction = "forward") {
  const sorted = normalizeStickerZOrder(items);
  const idx = sorted.findIndex((it) => it.id === id);
  if (idx < 0) return sorted;
  const copy = [...sorted];
  if (direction === "front") {
    const [picked] = copy.splice(idx, 1);
    copy.push(picked);
  } else if (direction === "back") {
    const [picked] = copy.splice(idx, 1);
    copy.unshift(picked);
  } else if (direction === "forward" && idx < copy.length - 1) {
    [copy[idx], copy[idx + 1]] = [copy[idx + 1], copy[idx]];
  } else if (direction === "backward" && idx > 0) {
    [copy[idx - 1], copy[idx]] = [copy[idx], copy[idx - 1]];
  }
  return copy.map((item, i) => ({ ...item, zIndex: i + 1 }));
}

export function hitTestSticker(items, boardX, boardY, boardWidth, boardHeight) {
  const bw = Math.max(1, Number(boardWidth) || 1);
  const bh = Math.max(1, Number(boardHeight) || 1);
  const sortedDesc = normalizeStickerZOrder(items).reverse();
  for (const item of sortedDesc) {
    const cx = item.x * bw;
    const cy = item.y * bh;
    const dx = boardX - cx;
    const dy = boardY - cy;
    const rad = (-item.rotationDeg * Math.PI) / 180;
    const cos = Math.cos(rad);
    const sin = Math.sin(rad);
    const lx = dx * cos - dy * sin;
    const ly = dx * sin + dy * cos;
    const halfW = (item.width * item.scale) * 0.5;
    const halfH = (item.height * item.scale) * 0.5;
    if (Math.abs(lx) <= halfW && Math.abs(ly) <= halfH) {
      return item;
    }
  }
  return null;
}

// ── Undo / Redo Snapshot Stack for Collage Board ─────────────────────────────

export function createBoardHistory(initialItems = []) {
  return {
    entries: [normalizeStickerZOrder(initialItems)],
    index: 0,
  };
}

export function pushBoardHistory(history, items, maxEntries = 24) {
  const head = (history?.entries || [[]]).slice(0, (history?.index ?? 0) + 1);
  head.push(normalizeStickerZOrder(items));
  while (head.length > maxEntries) head.shift();
  return {
    entries: head,
    index: head.length - 1,
  };
}

export function canUndoBoard(history) {
  return Boolean(history && history.index > 0);
}

export function canRedoBoard(history) {
  return Boolean(history && history.entries && history.index < history.entries.length - 1);
}

export function stepUndoBoard(history) {
  if (!canUndoBoard(history)) return history;
  return { ...history, index: history.index - 1 };
}

export function stepRedoBoard(history) {
  if (!canRedoBoard(history)) return history;
  return { ...history, index: history.index + 1 };
}

// ── JSON Recipe Export with Full upstreamModels Provenance ───────────────────

export function formatStickerRecipeJson({
  sourceId = "custom",
  sourceLabel = "Custom photo",
  sourceAttribution = "",
  imageWidth = 0,
  imageHeight = 0,
  boardTheme = "kraft",
  rtdetrMetrics = null,
  samMetrics = null,
  stickers = [],
} = {}) {
  return JSON.stringify(
    {
      schema: "webai.sticker-forge.v1",
      exportedAt: new Date().toISOString(),
      upstreamModels: [RTDETR_UPSTREAM_ID, SAM_UPSTREAM_ID],
      pipeline: {
        stage1: {
          role: "object-proposals",
          modelId: "onnx-community/rtdetr_v2_r18vd-ONNX",
          upstreamModel: RTDETR_UPSTREAM_ID,
          task: "object-detection",
          dtype: RTDETR_DTYPE,
          sizeMB: RTDETR_SIZE_MB,
          backend: "wasm",
          license: "Apache-2.0",
          metrics: rtdetrMetrics,
        },
        stage2: {
          role: "point-prompted-segmentation",
          modelId: "Xenova/sam-vit-base",
          upstreamModel: SAM_UPSTREAM_ID,
          task: "mask-generation",
          dtype: SAM_DTYPE,
          sizeMB: SAM_SIZE_MB,
          backend: "wasm",
          license: "Apache-2.0",
          metrics: samMetrics,
        },
      },
      source: {
        id: sourceId,
        label: sourceLabel,
        attribution: sourceAttribution,
        width: imageWidth,
        height: imageHeight,
      },
      board: {
        theme: getBoardThemeById(boardTheme).id,
        stickerCount: stickers.length,
        stickers: stickers.map((s) => ({
          id: s.id,
          kind: s.kind,
          label: s.label,
          text: s.text || undefined,
          x: Number(s.x.toFixed(4)),
          y: Number(s.y.toFixed(4)),
          scale: Number(s.scale.toFixed(3)),
          rotationDeg: Math.round(s.rotationDeg),
          zIndex: s.zIndex,
          borderPx: s.borderPx,
          themeId: s.themeId,
          glossySheen: s.glossySheen,
          shadowElevation: s.shadowElevation,
          width: s.width,
          height: s.height,
          contourVertexCount: s.vertexCount,
          contourPathD: s.contourPathD,
        })),
      },
    },
    null,
    2,
  );
}
