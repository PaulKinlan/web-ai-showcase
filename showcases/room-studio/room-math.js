// Pure, browser-free domain logic & color/compositing math for Room & Scene Material Studio.
// Zero DOM / Worker / Web API dependencies so every model constant, ADE20K surface helper,
// luminance-preserving HSL paint blend, D-FINE furniture guard mask, TinyCLIP ambience delta,
// and OWASP-safe Material Spec JSON export is unit-tested under `node --test`.

export const SEGFORMER_UPSTREAM = "nvidia/segformer-b2-finetuned-ade-512-512";
export const SEGFORMER_MODEL_ID = "Xenova/segformer-b2-finetuned-ade-512-512";
export const SEGFORMER_SIZE_MB = 28.94;
export const SEGFORMER_LICENSE = "NVIDIA Source Code License";

export const DFINE_UPSTREAM = "ustc-community/dfine-small-obj365";
export const DFINE_MODEL_ID = "onnx-community/dfine_s_obj365-ONNX";
export const DFINE_SIZE_MB = 11.33;
export const DFINE_LICENSE = "Apache-2.0";

export const TINYCLIP_UPSTREAM = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M";
export const TINYCLIP_MODEL_ID = "onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX";
export const TINYCLIP_SIZE_MB = 24.28;
export const TINYCLIP_LICENSE = "MIT";

export const TOTAL_PACK_SIZE_MB = Number(
  (SEGFORMER_SIZE_MB + DFINE_SIZE_MB + TINYCLIP_SIZE_MB).toFixed(2),
);
export const MODEL_DEVICE = "wasm";
export const MODEL_DTYPE = "q8";
export const MAX_WORKING_EDGE = 768;

/** Curated rights-cleared room/scene assets from media/manifest.json + procedural fallback. */
export const SCENE_PRESETS = Object.freeze([
  Object.freeze({
    id: "obj-room",
    label: "Bedroom Interior",
    subtitle: "Walls · parquet · curtains · decor",
    src: "../../media/assets/obj-room.webp",
    fallbackSrc: "../../media/assets/obj-room.jpg",
    kind: "photo",
    creator: "Sgerbic",
    license: "CC BY-SA 4.0",
    licenseUrl: "https://creativecommons.org/licenses/by-sa/4.0",
    sourceUrl:
      "https://commons.wikimedia.org/wiki/File:Winchester_Mystery_House_bedroom_with_massive_headboard.jpg",
    attribution: "Sgerbic — Wikimedia Commons (CC BY-SA 4.0)",
  }),
  Object.freeze({
    id: "city-street",
    label: "Historic Courtyard",
    subtitle: "Limewash walls · stone · lantern",
    src: "../../media/assets/city-street.webp",
    fallbackSrc: "../../media/assets/city-street.jpg",
    kind: "photo",
    creator: "Ken & Nyetta",
    license: "CC BY 2.0",
    licenseUrl: "https://creativecommons.org/licenses/by/2.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AEvora_Street_Scene_-_Apr_2011.jpg",
    attribution: "Ken & Nyetta — Wikimedia Commons (CC BY 2.0)",
  }),
  Object.freeze({
    id: "bicycle-object",
    label: "Stone Wall & Bike",
    subtitle: "Ashlar wall · guarded foreground",
    src: "../../media/assets/bicycle-object.webp",
    fallbackSrc: "../../media/assets/bicycle-object.jpg",
    kind: "photo",
    creator: "Ingolfson",
    license: "Public domain",
    licenseUrl: "",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AMountain_Bike_In_The_Snow.jpg",
    attribution: "Ingolfson — Wikimedia Commons (Public domain)",
  }),
  Object.freeze({
    id: "procedural-living",
    label: "Modern Living Room",
    subtitle: "Procedural sunlit studio room",
    src: "",
    fallbackSrc: "",
    kind: "procedural",
    creator: "Room Studio procedural canvas",
    license: "CC0 1.0",
    licenseUrl: "",
    sourceUrl: "",
    attribution: "Generated locally on Canvas 2D (no network asset)",
  }),
]);

/** Curated architectural paint & finish swatches (strictly RGB tuples — zero raw hex). */
export const PAINT_SWATCHES = Object.freeze([
  Object.freeze({
    id: "chalk-linen",
    name: "Chalk Linen",
    finish: "Matte",
    rgb: Object.freeze([236, 232, 222]),
    defaultOpacity: 0.72,
    lightness: 0.08,
  }),
  Object.freeze({
    id: "warm-sand",
    name: "Warm Sand",
    finish: "Limewash",
    rgb: Object.freeze([214, 194, 165]),
    defaultOpacity: 0.76,
    lightness: 0.04,
  }),
  Object.freeze({
    id: "sage-plaster",
    name: "Sage Plaster",
    finish: "Matte",
    rgb: Object.freeze([146, 166, 146]),
    defaultOpacity: 0.82,
    lightness: 0.02,
  }),
  Object.freeze({
    id: "eucalyptus",
    name: "Eucalyptus",
    finish: "Eggshell",
    rgb: Object.freeze([98, 134, 122]),
    defaultOpacity: 0.84,
    lightness: -0.04,
  }),
  Object.freeze({
    id: "nordic-slate",
    name: "Nordic Slate",
    finish: "Matte",
    rgb: Object.freeze([108, 126, 146]),
    defaultOpacity: 0.82,
    lightness: -0.03,
  }),
  Object.freeze({
    id: "deep-indigo",
    name: "Deep Indigo",
    finish: "Velvet",
    rgb: Object.freeze([66, 78, 128]),
    defaultOpacity: 0.86,
    lightness: -0.09,
  }),
  Object.freeze({
    id: "terracotta-clay",
    name: "Terracotta Clay",
    finish: "Limewash",
    rgb: Object.freeze([186, 112, 86]),
    defaultOpacity: 0.84,
    lightness: -0.02,
  }),
  Object.freeze({
    id: "ochre-plaster",
    name: "Ochre Plaster",
    finish: "Matte",
    rgb: Object.freeze([204, 166, 98]),
    defaultOpacity: 0.8,
    lightness: 0.02,
  }),
  Object.freeze({
    id: "blush-clay",
    name: "Blush Clay",
    finish: "Eggshell",
    rgb: Object.freeze([208, 166, 160]),
    defaultOpacity: 0.78,
    lightness: 0.04,
  }),
  Object.freeze({
    id: "warm-oak",
    name: "Warm Oak",
    finish: "Wood",
    rgb: Object.freeze([176, 134, 92]),
    defaultOpacity: 0.78,
    lightness: 0,
  }),
  Object.freeze({
    id: "smoked-walnut",
    name: "Smoked Walnut",
    finish: "Wood",
    rgb: Object.freeze([96, 72, 56]),
    defaultOpacity: 0.84,
    lightness: -0.1,
  }),
  Object.freeze({
    id: "charcoal-matte",
    name: "Charcoal Matte",
    finish: "Matte",
    rgb: Object.freeze([62, 65, 70]),
    defaultOpacity: 0.86,
    lightness: -0.14,
  }),
]);

/** Curated interior ambience style prompts evaluated by TinyCLIP before vs. after edit. */
export const DEFAULT_AMBIENCE_STYLES = Object.freeze([
  "Scandinavian minimalist room",
  "Warm Mediterranean interior",
  "Moody editorial room",
  "Sunlit coastal living space",
  "Vintage heritage room",
  "Modern architectural studio",
]);

/** Preferred ADE20K architectural surfaces surfaced first when picking an initial surface. */
export const ARCHITECTURAL_SURFACES = new Set([
  "wall",
  "floor",
  "ceiling",
  "curtain",
  "rug",
  "bed",
  "sofa",
  "door",
  "windowpane",
  "cabinet",
  "table",
  "chair",
  "armchair",
  "building",
  "sidewalk",
  "road",
  "earth",
  "ground",
]);

/** Objects365 labels typically protected by default when repainting surrounding walls/floors. */
export const DEFAULT_GUARD_LABELS = new Set([
  "lamp",
  "picture/frame",
  "potted plant",
  "pillow",
  "couch",
  "chair",
  "bed",
  "cup",
  "book",
  "vase",
  "mirror",
  "clock",
  "nightstand",
  "cabinet/shelf",
  "desk",
  "coffee table",
  "side table",
  "dinning table",
  "stool",
  "bench",
  "candle",
  "monitor/tv",
  "bicycle",
  "person",
  "street lights",
  "lantern",
  "flower",
  "plate",
  "bowl/basin",
]);

/** Deterministic architectural palette for ADE20K semantic mask visualization (no raw hex). */
const MASK_PALETTE = Object.freeze([
  [84, 114, 196],
  [76, 154, 118],
  [208, 134, 72],
  [164, 96, 174],
  [66, 152, 178],
  [196, 94, 98],
  [148, 162, 74],
  [112, 102, 186],
  [196, 156, 68],
  [78, 146, 146],
  [184, 108, 138],
  [104, 138, 86],
]);

export function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return n < min ? min : n > max ? max : n;
}

export function normalizeAdeLabel(raw) {
  return String(raw ?? "").trim().replace(/\s+/g, " ").toLowerCase();
}

export function formatSurfaceName(label) {
  const clean = normalizeAdeLabel(label);
  if (!clean) return "Surface";
  return clean.replace(/\b[a-z]/g, (ch) => ch.toUpperCase());
}

export function colorForSurfaceClass(classId) {
  const idx = Math.abs(Math.trunc(Number(classId) || 0)) % MASK_PALETTE.length;
  return MASK_PALETTE[idx];
}

export function rgbCss(rgb, alpha = 1) {
  const [r, g, b] = Array.isArray(rgb) ? rgb : [128, 128, 128];
  const cr = Math.round(clamp(r, 0, 255));
  const cg = Math.round(clamp(g, 0, 255));
  const cb = Math.round(clamp(b, 0, 255));
  if (alpha >= 1) return `rgb(${cr} ${cg} ${cb})`;
  const ca = Number(clamp(alpha, 0, 1).toFixed(3));
  return `rgb(${cr} ${cg} ${cb} / ${ca})`;
}

export function parseCssColorToRgb(input) {
  const s = String(input ?? "").trim();
  const hexMatch = s.match(/^#([0-9a-f]{6})$/i);
  if (hexMatch) {
    const v = parseInt(hexMatch[1], 16);
    return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
  }
  const rgbMatch = s.match(/^rgba?\(\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)/i);
  if (rgbMatch) {
    return [
      clamp(Number(rgbMatch[1]), 0, 255),
      clamp(Number(rgbMatch[2]), 0, 255),
      clamp(Number(rgbMatch[3]), 0, 255),
    ];
  }
  return null;
}

export function rgbToColorInputValue(rgb) {
  const [r, g, b] = Array.isArray(rgb) ? rgb : [146, 166, 146];
  const hex = (n) => Math.round(clamp(n, 0, 255)).toString(16).padStart(2, "0");
  return `${String.fromCharCode(35)}${hex(r)}${hex(g)}${hex(b)}`;
}

export function rgbToHsl(r, g, b) {
  const rn = clamp(r, 0, 255) / 255;
  const gn = clamp(g, 0, 255) / 255;
  const bn = clamp(b, 0, 255) / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const l = (max + min) * 0.5;
  if (max === min) return [0, 0, l];
  const d = max - min;
  const s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
  let h = 0;
  if (max === rn) h = (gn - bn) / d + (gn < bn ? 6 : 0);
  else if (max === gn) h = (bn - rn) / d + 2;
  else h = (rn - gn) / d + 4;
  return [h / 6, s, l];
}

function hue2rgb(p, q, t) {
  let u = t;
  if (u < 0) u += 1;
  if (u > 1) u -= 1;
  if (u < 1 / 6) return p + (q - p) * 6 * u;
  if (u < 1 / 2) return q;
  if (u < 2 / 3) return p + (q - p) * (2 / 3 - u) * 6;
  return p;
}

export function hslToRgb(h, s, l) {
  const hc = ((h % 1) + 1) % 1;
  const sc = clamp(s, 0, 1);
  const lc = clamp(l, 0, 1);
  if (sc === 0) {
    const v = Math.round(lc * 255);
    return [v, v, v];
  }
  const q = lc < 0.5 ? lc * (1 + sc) : lc + sc - lc * sc;
  const p = 2 * lc - q;
  return [
    Math.round(clamp(hue2rgb(p, q, hc + 1 / 3) * 255, 0, 255)),
    Math.round(clamp(hue2rgb(p, q, hc) * 255, 0, 255)),
    Math.round(clamp(hue2rgb(p, q, hc - 1 / 3) * 255, 0, 255)),
  ];
}

/** White-flattened RGB byte extraction for Transformers.js RawImage(rgb, w, h, 3). */
export function rgbaToRgb(rgba) {
  const pixels = Math.floor((rgba?.length || 0) / 4);
  const rgb = new Uint8ClampedArray(pixels * 3);
  for (let i = 0; i < pixels; i++) {
    const o4 = i * 4;
    const o3 = i * 3;
    const a = rgba[o4 + 3] / 255;
    if (a >= 0.999) {
      rgb[o3] = rgba[o4];
      rgb[o3 + 1] = rgba[o4 + 1];
      rgb[o3 + 2] = rgba[o4 + 2];
    } else {
      rgb[o3] = Math.round(rgba[o4] * a + 255 * (1 - a));
      rgb[o3 + 1] = Math.round(rgba[o4 + 1] * a + 255 * (1 - a));
      rgb[o3 + 2] = Math.round(rgba[o4 + 2] * a + 255 * (1 - a));
    }
  }
  return rgb;
}

/** Choose the best initial architectural surface (prefer wall -> floor -> curtain -> largest). */
export function chooseInitialSurface(classes) {
  if (!Array.isArray(classes) || classes.length === 0) return null;
  const wall = classes.find((c) => normalizeAdeLabel(c.label) === "wall" && c.coverage >= 0.02);
  if (wall) return wall;
  const arch = classes.find((c) => ARCHITECTURAL_SURFACES.has(normalizeAdeLabel(c.label)));
  return arch || classes[0];
}

/** Pick the ADE20K surface at pixel coordinates (x, y). */
export function pickSurfaceAtPixel(labelIds, width, height, x, y, classes = []) {
  if (!labelIds || width <= 0 || height <= 0) return null;
  const px = Math.round(clamp(x, 0, width - 1));
  const py = Math.round(clamp(y, 0, height - 1));
  const classId = labelIds[py * width + px];
  if (classId === 255 || classId === undefined) return null;
  const match = classes.find((c) => c.id === classId);
  return match || { id: classId, label: `surface-${classId}`, coverage: 0, pixels: 0 };
}

/** Whether a D-FINE Objects365 detection should default to protected guard status. */
export function isDefaultGuardedObject(label) {
  return DEFAULT_GUARD_LABELS.has(String(label ?? "").trim().toLowerCase());
}

/**
 * Build a binary furniture/decor protection mask from active D-FINE Objects365 detections.
 * Returns Uint8Array(width * height) where 1 = protected from surface paint, 0 = editable.
 */
export function buildGuardMask(
  width,
  height,
  detections = [],
  { enabledIds = null, paddingPx = 4, threshold = 0.28 } = {},
) {
  const n = Math.max(0, width * height);
  const mask = new Uint8Array(n);
  if (!n || !Array.isArray(detections) || detections.length === 0) return mask;
  const pad = Math.round(clamp(paddingPx, 0, 32));
  const minScore = clamp(threshold, 0.05, 0.95);

  for (let i = 0; i < detections.length; i++) {
    const det = detections[i];
    if (!det?.box) continue;
    if (Number(det.score) < minScore) continue;
    const detId = det.id ?? `det-${i}`;
    if (enabledIds instanceof Set && !enabledIds.has(detId)) continue;
    const x0 = Math.max(0, Math.floor(det.box.xmin) - pad);
    const y0 = Math.max(0, Math.floor(det.box.ymin) - pad);
    const x1 = Math.min(width - 1, Math.ceil(det.box.xmax) + pad);
    const y1 = Math.min(height - 1, Math.ceil(det.box.ymax) + pad);
    for (let y = y0; y <= y1; y++) {
      const row = y * width;
      for (let x = x0; x <= x1; x++) {
        mask[row + x] = 1;
      }
    }
  }
  return mask;
}

/**
 * Apply luminance-preserving HSL paint/material recoloring on SegFormer ADE20K masks,
 * honoring D-FINE furniture guard masks and global room warmth/contrast grading.
 */
export function applyRoomMaterials(
  sourceRgba,
  width,
  height,
  {
    labelIds = null,
    surfaceEdits = new Map(),
    guardMask = null,
    guardEnabled = true,
    warmth = 0,
    contrast = 0,
  } = {},
) {
  const n = width * height;
  const out = new Uint8ClampedArray(sourceRgba.length);
  const editLookup = new Array(256).fill(null);
  let hasSurfaceEdit = false;

  if (surfaceEdits instanceof Map) {
    for (const [id, spec] of surfaceEdits.entries()) {
      const idx = Number(id);
      if (idx >= 0 && idx < 256 && spec && Array.isArray(spec.rgb)) {
        const [th, ts, tl] = rgbToHsl(spec.rgb[0], spec.rgb[1], spec.rgb[2]);
        editLookup[idx] = {
          th,
          ts,
          tl,
          opacity: clamp(spec.opacity ?? 0.8, 0, 1),
          lightnessShift: clamp(spec.lightness ?? 0, -0.4, 0.4),
          satScale: clamp(spec.saturation ?? 1, 0, 2),
        };
        hasSurfaceEdit = true;
      }
    }
  }

  const warmNorm = clamp(warmth, -100, 100) / 100;
  const contrastFactor = 1 + clamp(contrast, -40, 40) / 100;
  const hasGlobal = Math.abs(warmNorm) > 0.001 || Math.abs(contrastFactor - 1) > 0.001;

  if (!hasSurfaceEdit && !hasGlobal) {
    out.set(sourceRgba);
    return { editedRgba: out, pixelsModified: 0, pixelsGuarded: 0 };
  }

  let pixelsModified = 0;
  let pixelsGuarded = 0;

  for (let i = 0; i < n; i++) {
    const o = i * 4;
    let r = sourceRgba[o];
    let g = sourceRgba[o + 1];
    let b = sourceRgba[o + 2];
    const a = sourceRgba[o + 3];

    if (hasSurfaceEdit && labelIds && i < labelIds.length) {
      const cid = labelIds[i];
      const edit = editLookup[cid];
      if (edit && edit.opacity > 0.001) {
        if (guardEnabled && guardMask && guardMask[i] === 1) {
          pixelsGuarded += 1;
        } else {
          const [, , srcL] = rgbToHsl(r, g, b);
          // Blend original shadow/texture luminance with subtle target paint reflectance + user offset
          const blendedL = clamp(
            srcL * 0.72 + edit.tl * 0.28 + edit.lightnessShift,
            0.03,
            0.97,
          );
          const blendedS = clamp(edit.ts * edit.satScale, 0, 1);
          const [pr, pg, pb] = hslToRgb(edit.th, blendedS, blendedL);
          const op = edit.opacity;
          r = r + (pr - r) * op;
          g = g + (pg - g) * op;
          b = b + (pb - b) * op;
          pixelsModified += 1;
        }
      }
    }

    if (hasGlobal) {
      if (Math.abs(warmNorm) > 0.001) {
        r += warmNorm * 18;
        g += warmNorm * 5;
        b -= warmNorm * 18;
      }
      if (Math.abs(contrastFactor - 1) > 0.001) {
        r = (r - 128) * contrastFactor + 128;
        g = (g - 128) * contrastFactor + 128;
        b = (b - 128) * contrastFactor + 128;
      }
    }

    out[o] = r < 0 ? 0 : r > 255 ? 255 : Math.round(r);
    out[o + 1] = g < 0 ? 0 : g > 255 ? 255 : Math.round(g);
    out[o + 2] = b < 0 ? 0 : b > 255 ? 255 : Math.round(b);
    out[o + 3] = a;
  }

  return { editedRgba: out, pixelsModified, pixelsGuarded };
}

/** Build RGBA semantic mask visualization overlay highlighting the active surface class. */
export function buildMaskOverlayRgba(sourceRgba, labelIds, width, height, selectedClassId = null) {
  const n = width * height;
  const out = new Uint8ClampedArray(sourceRgba.length);
  if (!labelIds || labelIds.length < n) {
    out.set(sourceRgba);
    return out;
  }
  const hasSelection = selectedClassId !== null && selectedClassId !== undefined;
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const cid = labelIds[i];
    const [cr, cg, cb] = colorForSurfaceClass(cid);
    const isSel = hasSelection && cid === selectedClassId;
    const blend = isSel ? 0.62 : hasSelection ? 0.22 : 0.42;
    out[o] = Math.round(sourceRgba[o] * (1 - blend) + cr * blend);
    out[o + 1] = Math.round(sourceRgba[o + 1] * (1 - blend) + cg * blend);
    out[o + 2] = Math.round(sourceRgba[o + 2] * (1 - blend) + cb * blend);
    out[o + 3] = 255;
  }
  return out;
}

/** Parse comma/newline-separated custom ambience style queries (deduped, capped at 10). */
export function parseAmbienceQueries(rawText, fallback = DEFAULT_AMBIENCE_STYLES) {
  const seen = new Set();
  const list = [];
  for (const part of String(rawText ?? "").split(/[\n,;]+/)) {
    const clean = part.trim().replace(/\s+/g, " ");
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    list.push(clean.slice(0, 80));
    if (list.length >= 10) break;
  }
  return list.length ? list : [...fallback];
}

/** Compute signed before-vs-after ambience shift percentages from TinyCLIP probability lists. */
export function computeAmbienceDeltas(beforeList = [], afterList = []) {
  const beforeMap = new Map();
  for (const item of Array.isArray(beforeList) ? beforeList : []) {
    if (item?.label) beforeMap.set(item.label, Number(item.score) || 0);
  }
  const afterMap = new Map();
  for (const item of Array.isArray(afterList) ? afterList : []) {
    if (item?.label) afterMap.set(item.label, Number(item.score) || 0);
  }
  const labels = [...new Set([...beforeMap.keys(), ...afterMap.keys()])];
  const rows = labels.map((label) => {
    const before = beforeMap.get(label) ?? 0;
    const after = afterMap.has(label) ? afterMap.get(label) : before;
    const delta = after - before;
    const beforePct = Number((before * 100).toFixed(1));
    const afterPct = Number((after * 100).toFixed(1));
    const deltaPct = Number((delta * 100).toFixed(1));
    const direction = Math.abs(deltaPct) < 0.2 ? "flat" : deltaPct > 0 ? "up" : "down";
    return {
      label,
      before,
      after,
      delta,
      beforePct,
      afterPct,
      deltaPct,
      direction,
    };
  });
  rows.sort((a, b) => b.after - a.after || Math.abs(b.delta) - Math.abs(a.delta));
  return rows;
}

/** Sanitize strings before embedding in Material Spec JSON exports (strips control chars & formula prefixes). */
export function sanitizeSpecText(value) {
  const cleaned = String(value ?? "")
    .replace(/[\u0000-\u001F\u007F]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (/^[=+\-@\t\r]/.test(cleaned)) {
    return `'${cleaned}`;
  }
  return cleaned;
}

/** Build an OWASP-safe, structured Material Spec JSON string for local export. */
export function buildMaterialSpecJson({
  sceneName = "Custom Room",
  width = 0,
  height = 0,
  warmth = 0,
  contrast = 0,
  guardEnabled = true,
  guardPaddingPx = 4,
  guardThreshold = 0.28,
  classes = [],
  surfaceEdits = new Map(),
  detections = [],
  enabledGuardIds = new Set(),
  ambienceDeltas = [],
  diagnostics = {},
} = {}) {
  const editedSurfaces = [];
  if (surfaceEdits instanceof Map) {
    for (const [classId, edit] of surfaceEdits.entries()) {
      const cls = classes.find((c) => c.id === classId);
      editedSurfaces.push({
        classId,
        surface: sanitizeSpecText(cls?.label || `surface-${classId}`),
        coveragePct: Number(((cls?.coverage || 0) * 100).toFixed(2)),
        swatchName: sanitizeSpecText(edit.name || "Custom Paint"),
        finish: sanitizeSpecText(edit.finish || "Custom"),
        rgb: Array.isArray(edit.rgb)
          ? edit.rgb.map((v) => Math.round(clamp(v, 0, 255)))
          : [128, 128, 128],
        opacity: Number(clamp(edit.opacity ?? 0.8, 0, 1).toFixed(2)),
        lightnessShift: Number(clamp(edit.lightness ?? 0, -0.4, 0.4).toFixed(2)),
        saturationScale: Number(clamp(edit.saturation ?? 1, 0, 2).toFixed(2)),
      });
    }
  }

  const guardedObjects = (Array.isArray(detections) ? detections : [])
    .filter((d) => Number(d.score) >= guardThreshold && enabledGuardIds.has(d.id))
    .map((d) => ({
      label: sanitizeSpecText(d.label),
      confidence: Number((Number(d.score) || 0).toFixed(3)),
      box: {
        xmin: Math.round(d.box.xmin),
        ymin: Math.round(d.box.ymin),
        xmax: Math.round(d.box.xmax),
        ymax: Math.round(d.box.ymax),
      },
    }));

  const payload = {
    schema: "webai.room-material-spec.v1",
    generatedAt: new Date().toISOString(),
    privacy: "Zero bytes uploaded — computed 100% locally in CPU WebAssembly",
    scene: {
      name: sanitizeSpecText(sceneName),
      width: Math.round(width),
      height: Math.round(height),
    },
    models: {
      segmentation: {
        id: SEGFORMER_MODEL_ID,
        upstream: SEGFORMER_UPSTREAM,
        dtype: MODEL_DTYPE,
        device: MODEL_DEVICE,
        sizeMB: SEGFORMER_SIZE_MB,
        license: SEGFORMER_LICENSE,
      },
      furnitureGuard: {
        id: DFINE_MODEL_ID,
        upstream: DFINE_UPSTREAM,
        dtype: MODEL_DTYPE,
        device: MODEL_DEVICE,
        sizeMB: DFINE_SIZE_MB,
        license: DFINE_LICENSE,
      },
      ambienceScoring: {
        id: TINYCLIP_MODEL_ID,
        upstream: TINYCLIP_UPSTREAM,
        dtype: MODEL_DTYPE,
        device: MODEL_DEVICE,
        sizeMB: TINYCLIP_SIZE_MB,
        license: TINYCLIP_LICENSE,
      },
    },
    lighting: {
      warmth: Math.round(clamp(warmth, -100, 100)),
      contrast: Math.round(clamp(contrast, -40, 40)),
    },
    furnitureGuard: {
      enabled: Boolean(guardEnabled),
      paddingPx: Math.round(clamp(guardPaddingPx, 0, 32)),
      threshold: Number(clamp(guardThreshold, 0.05, 0.95).toFixed(2)),
      protectedCount: guardedObjects.length,
      protectedObjects: guardedObjects,
    },
    surfaceBreakdown: (Array.isArray(classes) ? classes : []).slice(0, 16).map((c) => ({
      classId: c.id,
      surface: sanitizeSpecText(c.label),
      coveragePct: Number(((c.coverage || 0) * 100).toFixed(2)),
      pixels: Math.round(c.pixels || 0),
    })),
    appliedMaterials: editedSurfaces,
    ambienceShift: (Array.isArray(ambienceDeltas) ? ambienceDeltas : []).map((row) => ({
      style: sanitizeSpecText(row.label),
      beforePct: row.beforePct,
      afterPct: row.afterPct,
      deltaPct: row.deltaPct,
      direction: row.direction,
    })),
    diagnostics: {
      segformerMs: Number(diagnostics.segformerMs) || 0,
      dfineMs: Number(diagnostics.dfineMs) || 0,
      tinyclipBeforeMs: Number(diagnostics.tinyclipBeforeMs) || 0,
      tinyclipAfterMs: Number(diagnostics.tinyclipAfterMs) || 0,
      nanCount: Number(diagnostics.nanCount) || 0,
    },
  };

  return JSON.stringify(payload, null, 2);
}

/** Softmax helper used by TinyCLIP worker and unit tests. */
export function softmax(values) {
  const arr = Array.from(values || [], Number);
  if (!arr.length) return [];
  const max = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((v) => v / sum);
}
