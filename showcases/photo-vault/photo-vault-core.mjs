// Pure, DOM-free domain math, curated provenance-verified starter vault, vector search,
// 2D PCA constellation projection, Union-Find near-duplicate clustering, Obj365 tag aggregation,
// and formula-safe JSON / RFC 4180 CSV / Contact Sheet layout helpers for /showcases/photo-vault/.

export const CLIP_MODEL_ID = "Xenova/mobileclip_s0";
export const CLIP_SIZE_MB = 66;
export const CLIP_DTYPE = "fp16/q8";
export const CLIP_LOGIT_SCALE = 100;

export const DINOV3_MODEL_ID = "onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX";
export const DINOV3_WASM_MB = 21.94;
export const DINOV3_WEBGPU_MB = 14.83;
export const DINOV3_DTYPE = "q8-or-q4";

export const DFINE_MODEL_ID = "onnx-community/dfine_s_obj365-ONNX";
export const DFINE_SIZE_MB = 11.33;
export const DFINE_DTYPE = "q8";
export const DFINE_FLOOR = 0.25;

export const TOTAL_PACK_MB = 99.27;
export const WORK_MAX_EDGE = 640;
export const DEFAULT_DUP_THRESHOLD = 0.52;

export const QUERY_PRESETS = Object.freeze([
  "sleeping cats",
  "cozy living room",
  "city street",
  "portrait",
  "food",
]);

export const STARTER_PHOTOS = Object.freeze([
  Object.freeze({
    id: "obj-cat",
    title: "Cat on Sofa",
    fileName: "obj-cat.jpg",
    path: "media/assets/obj-cat.jpg",
    thumb: "media/assets/obj-cat.webp",
    width: 1200,
    height: 1600,
    alt: "A black-and-white domestic cat sitting on a sofa",
    attribution:
      "Smirkybec — Female cat sitting down on sofa.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    license: "CC-BY-SA-4.0",
    depictsPeople: false,
  }),
  Object.freeze({
    id: "dog-outdoor",
    title: "Dog on Grass",
    fileName: "dog-outdoor.jpg",
    path: "media/assets/dog-outdoor.jpg",
    thumb: "media/assets/dog-outdoor.webp",
    width: 1275,
    height: 978,
    alt: "Portrait of a dog standing on the grass with a wire fence in the background",
    attribution:
      "Collins, Tudor Washington, 1898-1970, photographer — Portrait of a dog standing on the grass (AM 76499-1).jpg — via Wikimedia Commons — CC BY 4.0",
    license: "CC-BY-4.0",
    depictsPeople: false,
  }),
  Object.freeze({
    id: "obj-room",
    title: "Cozy Bedroom Interior",
    fileName: "obj-room.jpg",
    path: "media/assets/obj-room.jpg",
    thumb: "media/assets/obj-room.webp",
    width: 1280,
    height: 854,
    alt: "A furnished bedroom interior with wooden headboard, pillows, and framed wall art",
    attribution:
      "Sgerbic — Winchester Mystery House bedroom with massive headboard.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    license: "CC-BY-SA-4.0",
    depictsPeople: false,
  }),
  Object.freeze({
    id: "city-street",
    title: "Evora Pedestrian Street",
    fileName: "city-street.jpg",
    path: "media/assets/city-street.jpg",
    thumb: "media/assets/city-street.webp",
    width: 1063,
    height: 1600,
    alt: "Evora narrow historic pedestrian street receding into architectural depth",
    attribution:
      "Ken & Nyetta — Evora Street Scene - Apr 2011.jpg — via Wikimedia Commons — CC BY 2.0",
    license: "CC-BY-2.0",
    depictsPeople: true,
  }),
  Object.freeze({
    id: "bicycle-object",
    title: "Mountain Bike",
    fileName: "bicycle-object.jpg",
    path: "media/assets/bicycle-object.jpg",
    thumb: "media/assets/bicycle-object.webp",
    width: 1600,
    height: 1200,
    alt: "A mountain bike leaning against a wall in the Port of Mainz, Germany",
    attribution:
      "Ingolfson — Mountain Bike In The Snow.jpg — via Wikimedia Commons — Public domain",
    license: "Public-Domain",
    depictsPeople: false,
  }),
  Object.freeze({
    id: "food-pizza",
    title: "Pizza on Plate",
    fileName: "food-pizza.jpg",
    path: "media/assets/food-pizza.jpg",
    thumb: "media/assets/food-pizza.webp",
    width: 1280,
    height: 960,
    alt: "A pizza on a round plate with a fork",
    attribution:
      "JIP — Convenience food pizza on a round plate.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    license: "CC-BY-SA-4.0",
    depictsPeople: false,
  }),
  Object.freeze({
    id: "food-salad",
    title: "Vegetable Salad Bowl",
    fileName: "food-salad.jpg",
    path: "media/assets/food-salad.jpg",
    thumb: "media/assets/food-salad.webp",
    width: 1280,
    height: 720,
    alt: "A bowl of mixed fresh vegetable salad",
    attribution:
      "Suyash Dwivedi — Bowl of vegetable salad 001.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    license: "CC-BY-SA-4.0",
    depictsPeople: false,
  }),
  Object.freeze({
    id: "mountain-landscape",
    title: "Pahalgam Valley",
    fileName: "mountain-landscape.jpg",
    path: "media/assets/mountain-landscape.jpg",
    thumb: "media/assets/mountain-landscape.webp",
    width: 1600,
    height: 893,
    alt: "View of the Pahalgam Valley mountain landscape",
    attribution: "KennyOMG — Pahalgam Valley.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    license: "CC-BY-SA-3.0",
    depictsPeople: false,
  }),
  Object.freeze({
    id: "face-woman-cup",
    title: "Outdoor Café Portrait I",
    fileName: "face-woman-cup.jpg",
    path: "media/assets/face-woman-cup.jpg",
    thumb: "media/assets/face-woman-cup.webp",
    width: 1280,
    height: 1280,
    alt: "Smiling woman in an orange shirt holding a glass",
    attribution:
      "Basile Morin — Smiling woman holding a cup of beer.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    license: "CC-BY-SA-4.0",
    depictsPeople: true,
  }),
  Object.freeze({
    id: "face-woman-cup2",
    title: "Outdoor Café Portrait II",
    fileName: "face-woman-cup2.jpg",
    path: "media/assets/face-woman-cup2.jpg",
    thumb: "media/assets/face-woman-cup2.webp",
    width: 1280,
    height: 1280,
    alt: "Smiling woman in an orange shirt holding a cup and bottle",
    attribution:
      "Basile Morin — Smiling woman holding a cup and a bottle of beer.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    license: "CC-BY-SA-4.0",
    depictsPeople: true,
  }),
]);

export function resolveRepoUrl(relPath, baseUrl = import.meta.url) {
  return new URL(`../../${String(relPath).replace(/^\/+/, "")}`, baseUrl).href;
}

export function clamp(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return n < min ? min : n > max ? max : n;
}

export function sanitizeFileToken(raw) {
  const clean = String(raw || "")
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return clean || "vault";
}

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 1 || h < 1) {
    throw new Error(`Invalid image dimensions (${width}×${height}); expected positive dimensions.`);
  }
  return { width: Math.round(w), height: Math.round(h) };
}

export function computeBoundedDimensions(width, height, maxEdge = WORK_MAX_EDGE) {
  const valid = validateImageDimensions(width, height);
  const cap = Math.max(1, Number(maxEdge) || WORK_MAX_EDGE);
  const longSide = Math.max(valid.width, valid.height);
  if (longSide <= cap) return { width: valid.width, height: valid.height, scale: 1 };
  const scale = cap / longSide;
  return {
    width: Math.max(1, Math.round(valid.width * scale)),
    height: Math.max(1, Math.round(valid.height * scale)),
    scale,
  };
}

export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const count = width * height;
  const rgb = new Uint8ClampedArray(count * 3);
  for (let i = 0; i < count; i++) {
    const a = rgba[i * 4 + 3] / 255;
    const inv = 1 - a;
    rgb[i * 3] = Math.round(rgba[i * 4] * a + 255 * inv);
    rgb[i * 3 + 1] = Math.round(rgba[i * 4 + 1] * a + 255 * inv);
    rgb[i * 3 + 2] = Math.round(rgba[i * 4 + 2] * a + 255 * inv);
  }
  return rgb;
}

export function l2Normalize(vec) {
  const len = vec?.length || 0;
  const out = new Float32Array(len);
  if (!len) return out;
  let sumSq = 0;
  for (let i = 0; i < len; i++) {
    const v = Number(vec[i]);
    if (Number.isFinite(v)) sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (!norm) return out;
  for (let i = 0; i < len; i++) {
    const v = Number(vec[i]);
    out[i] = Number.isFinite(v) ? v / norm : 0;
  }
  return out;
}

export function cosineSimilarity(a, b) {
  if (!a || !b || !a.length || a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const va = Number(a[i]);
    const vb = Number(b[i]);
    if (!Number.isFinite(va) || !Number.isFinite(vb)) continue;
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (!denom) return 0;
  return clamp(dot / denom, -1, 1, 0);
}

export function softmaxScores(logits) {
  if (!logits || !logits.length) return [];
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = Number(logits[i]);
    if (Number.isFinite(v) && v > maxVal) maxVal = v;
  }
  if (!Number.isFinite(maxVal)) return logits.map(() => 0);
  const exps = new Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = Number(logits[i]);
    const e = Number.isFinite(v) ? Math.exp(v - maxVal) : 0;
    exps[i] = e;
    sum += e;
  }
  if (!sum) return logits.map(() => 0);
  return exps.map((e) => e / sum);
}

export function normalizeDetections(
  rawDetections,
  imgWidth,
  imgHeight,
  { minScore = DFINE_FLOOR, maxPerImage = 24 } = {},
) {
  const w = Math.max(1, Number(imgWidth) || 1);
  const h = Math.max(1, Number(imgHeight) || 1);
  const floor = clamp(minScore, 0.05, 0.99, DFINE_FLOOR);
  const clean = [];
  for (const d of Array.isArray(rawDetections) ? rawDetections : []) {
    const score = Number(d?.score);
    const xmin = Number(d?.box?.xmin);
    const ymin = Number(d?.box?.ymin);
    const xmax = Number(d?.box?.xmax);
    const ymax = Number(d?.box?.ymax);
    const label = String(d?.label ?? "").trim();
    if (!label || label.toLowerCase() === "none") continue;
    if (![score, xmin, ymin, xmax, ymax].every(Number.isFinite)) continue;
    if (score < floor) continue;
    const nx0 = clamp(xmin / w, 0, 1, 0);
    const ny0 = clamp(ymin / h, 0, 1, 0);
    const nx1 = clamp(xmax / w, 0, 1, 0);
    const ny1 = clamp(ymax / h, 0, 1, 0);
    if (nx1 <= nx0 || ny1 <= ny0) continue;
    clean.push({
      label,
      score,
      box: { xmin: nx0, ymin: ny0, xmax: nx1, ymax: ny1 },
    });
  }
  clean.sort((a, b) => b.score - a.score);
  return clean.slice(0, maxPerImage);
}

export function aggregateVaultTags(photos) {
  const map = new Map();
  for (const photo of Array.isArray(photos) ? photos : []) {
    const seenInPhoto = new Set();
    for (const det of Array.isArray(photo?.detections) ? photo.detections : []) {
      const label = String(det?.label || "").trim();
      if (!label) continue;
      let rec = map.get(label);
      if (!rec) {
        rec = { label, photoCount: 0, totalHits: 0, topScore: 0 };
        map.set(label, rec);
      }
      rec.totalHits += 1;
      if (det.score > rec.topScore) rec.topScore = det.score;
      if (!seenInPhoto.has(label)) {
        seenInPhoto.add(label);
        rec.photoCount += 1;
      }
    }
  }
  return [...map.values()].sort(
    (a, b) =>
      b.photoCount - a.photoCount || b.topScore - a.topScore || a.label.localeCompare(b.label),
  );
}

export function filterPhotosByTag(photos, tagLabel) {
  const list = Array.isArray(photos) ? photos : [];
  const target = String(tagLabel || "").trim().toLowerCase();
  if (!target) return list;
  return list.filter((p) =>
    Array.isArray(p?.detections) &&
    p.detections.some((d) => String(d?.label || "").trim().toLowerCase() === target)
  );
}

export function rankByTextQuery(
  photos,
  queryEmbedding,
  { logitScale = CLIP_LOGIT_SCALE, tagFilter = null } = {},
) {
  const all = Array.isArray(photos) ? photos : [];
  if (!queryEmbedding || !queryEmbedding.length) {
    const filtered = filterPhotosByTag(all, tagFilter);
    return {
      ranked: filtered.map((photo, idx) => ({
        photo,
        rank: idx + 1,
        cosine: null,
        matchPct: null,
        indexed: Boolean(photo.clipEmbedding),
      })),
      indexedCount: all.filter((p) => Boolean(p.clipEmbedding)).length,
      filteredCount: filtered.length,
    };
  }

  const indexedItems = [];
  const unindexedItems = [];
  for (const photo of all) {
    if (photo.clipEmbedding && photo.clipEmbedding.length === queryEmbedding.length) {
      const cosine = cosineSimilarity(queryEmbedding, photo.clipEmbedding);
      indexedItems.push({ photo, cosine, indexed: true });
    } else {
      unindexedItems.push({ photo, cosine: null, matchPct: null, indexed: false });
    }
  }

  // Compute softmax over ALL CLIP-indexed vault photos before applying tagFilter so
  // single-tag subsets keep honest vault-wide match percentages instead of inflating to 100%.
  const probs = softmaxScores(indexedItems.map((it) => it.cosine * logitScale));
  const scored = indexedItems.map((it, i) => ({
    photo: it.photo,
    cosine: it.cosine,
    matchPct: probs[i] * 100,
    indexed: true,
  }));
  scored.sort((a, b) => b.cosine - a.cosine || a.photo.id.localeCompare(b.photo.id));

  const targetTag = String(tagFilter || "").trim().toLowerCase();
  const matchesTag = (photo) =>
    !targetTag ||
    (Array.isArray(photo?.detections) &&
      photo.detections.some((d) => String(d?.label || "").trim().toLowerCase() === targetTag));

  const combined = [...scored, ...unindexedItems]
    .filter((item) => matchesTag(item.photo))
    .map((item, idx) => ({
      ...item,
      rank: idx + 1,
    }));
  return {
    ranked: combined,
    indexedCount: indexedItems.length,
    filteredCount: combined.length,
  };
}

export function rankByVisualSimilarity(
  photos,
  anchorId,
  { tagFilter = null, embeddingField = "dinoEmbedding" } = {},
) {
  const all = Array.isArray(photos) ? photos : [];
  const anchor = all.find((p) => p.id === anchorId) || null;
  const field = anchor?.[embeddingField]
    ? embeddingField
    : (anchor?.clipEmbedding ? "clipEmbedding" : embeddingField);
  const anchorVec = anchor?.[field] || null;
  const list = filterPhotosByTag(all, tagFilter);

  if (!anchor || !anchorVec) {
    return {
      anchor,
      embeddingField: field,
      ranked: list.map((photo, idx) => ({
        photo,
        rank: idx + 1,
        similarity: null,
        isAnchor: photo.id === anchorId,
      })),
    };
  }

  const indexed = [];
  const unindexed = [];
  for (const photo of list) {
    const vec = photo?.[field];
    if (vec && vec.length === anchorVec.length) {
      const sim = photo.id === anchor.id ? 1 : cosineSimilarity(anchorVec, vec);
      indexed.push({ photo, similarity: sim, isAnchor: photo.id === anchor.id });
    } else {
      unindexed.push({ photo, similarity: null, isAnchor: photo.id === anchor.id });
    }
  }

  indexed.sort((a, b) => {
    if (a.isAnchor !== b.isAnchor) return a.isAnchor ? -1 : 1;
    return b.similarity - a.similarity || a.photo.id.localeCompare(b.photo.id);
  });

  return {
    anchor,
    embeddingField: field,
    ranked: [...indexed, ...unindexed].map((item, idx) => ({
      ...item,
      rank: idx + 1,
    })),
  };
}

export function getTopNeighbors(photos, photoId, k = 3, { embeddingField = "dinoEmbedding" } = {}) {
  const res = rankByVisualSimilarity(photos, photoId, { embeddingField });
  return res.ranked
    .filter((r) => !r.isAnchor && r.similarity != null)
    .slice(0, Math.max(0, k));
}

export function computePca2D(embeddings, { maxIter = 45 } = {}) {
  const list = Array.isArray(embeddings) ? embeddings.filter((v) => v && v.length > 0) : [];
  const n = list.length;
  if (n === 0) {
    return { coords: [], varianceExplained: [0, 0, 0] };
  }
  const d = list[0].length;
  if (n === 1) {
    return { coords: [[0, 0]], varianceExplained: [1, 0, 100] };
  }

  // Center rows: X[i] = list[i] - mean
  const mean = new Float64Array(d);
  for (let i = 0; i < n; i++) {
    const row = list[i];
    for (let j = 0; j < d; j++) mean[j] += Number(row[j]) || 0;
  }
  for (let j = 0; j < d; j++) mean[j] /= n;

  const X = new Float64Array(n * d);
  let totalEnergy = 0;
  for (let i = 0; i < n; i++) {
    const row = list[i];
    const off = i * d;
    for (let j = 0; j < d; j++) {
      const c = (Number(row[j]) || 0) - mean[j];
      X[off + j] = c;
      totalEnergy += c * c;
    }
  }

  if (totalEnergy <= 1e-12) {
    const fallbackCoords = list.map((_, i) => {
      const angle = (2 * Math.PI * i) / n;
      return [Math.cos(angle) * 0.5, Math.sin(angle) * 0.5];
    });
    return { coords: fallbackCoords, varianceExplained: [0, 0, 0] };
  }

  const powerComponent = (matrix, prevBasis) => {
    // Deterministic initialization tilted along the highest-energy row
    let bestRow = 0;
    let bestRowEnergy = -1;
    for (let i = 0; i < n; i++) {
      let e = 0;
      const off = i * d;
      for (let j = 0; j < d; j++) e += matrix[off + j] * matrix[off + j];
      if (e > bestRowEnergy) {
        bestRowEnergy = e;
        bestRow = i;
      }
    }
    const v = new Float64Array(d);
    for (let j = 0; j < d; j++) {
      v[j] = matrix[bestRow * d + j] + ((j % 7) - 3) * 1e-4;
    }
    const normalizeVec = (vec) => {
      if (prevBasis) {
        let dotPrev = 0;
        for (let j = 0; j < d; j++) dotPrev += vec[j] * prevBasis[j];
        for (let j = 0; j < d; j++) vec[j] -= dotPrev * prevBasis[j];
      }
      let norm = 0;
      for (let j = 0; j < d; j++) norm += vec[j] * vec[j];
      norm = Math.sqrt(norm);
      if (norm <= 1e-12) return false;
      for (let j = 0; j < d; j++) vec[j] /= norm;
      return true;
    };

    if (!normalizeVec(v)) return { basis: new Float64Array(d), energy: 0 };

    const scores = new Float64Array(n);
    const nextV = new Float64Array(d);
    for (let iter = 0; iter < maxIter; iter++) {
      for (let i = 0; i < n; i++) {
        let s = 0;
        const off = i * d;
        for (let j = 0; j < d; j++) s += matrix[off + j] * v[j];
        scores[i] = s;
      }
      nextV.fill(0);
      for (let i = 0; i < n; i++) {
        const s = scores[i];
        const off = i * d;
        for (let j = 0; j < d; j++) nextV[j] += matrix[off + j] * s;
      }
      if (!normalizeVec(nextV)) break;
      v.set(nextV);
    }

    let energy = 0;
    for (let i = 0; i < n; i++) {
      let s = 0;
      const off = i * d;
      for (let j = 0; j < d; j++) s += matrix[off + j] * v[j];
      energy += s * s;
    }
    return { basis: v, energy };
  };

  const c1 = powerComponent(X, null);
  // Deflate X by component 1
  const X2 = new Float64Array(X);
  for (let i = 0; i < n; i++) {
    let proj = 0;
    const off = i * d;
    for (let j = 0; j < d; j++) proj += X2[off + j] * c1.basis[j];
    for (let j = 0; j < d; j++) X2[off + j] -= proj * c1.basis[j];
  }
  const c2 = powerComponent(X2, c1.basis);

  const rawCoords = new Array(n);
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < n; i++) {
    const off = i * d;
    let px = 0;
    let py = 0;
    for (let j = 0; j < d; j++) {
      px += X[off + j] * c1.basis[j];
      py += X[off + j] * c2.basis[j];
    }
    rawCoords[i] = [px, py];
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
  }

  const spanX = maxX - minX;
  const spanY = maxY - minY;
  const coords = rawCoords.map(([px, py]) => [
    spanX < 1e-9 ? 0 : ((px - minX) / spanX) * 2 - 1,
    spanY < 1e-9 ? 0 : ((py - minY) / spanY) * 2 - 1,
  ]);
  const r1 = clamp(c1.energy / totalEnergy, 0, 1, 0);
  const r2 = clamp(c2.energy / totalEnergy, 0, 1 - r1, 0);
  return {
    coords,
    varianceExplained: [r1, r2, Math.round((r1 + r2) * 100)],
  };
}

export function layoutConstellationNodes(
  photos,
  width,
  height,
  { padding = 42, thumbSize = 46, embeddingField = "dinoEmbedding" } = {},
) {
  const list = Array.isArray(photos) ? photos : [];
  const w = Math.max(200, Number(width) || 400);
  const h = Math.max(180, Number(height) || 320);
  const pad = Math.min(padding, Math.floor(Math.min(w, h) * 0.22));
  const halfThumb = thumbSize / 2;

  const indexedPhotos = [];
  const embeddings = [];
  let activeField = embeddingField;
  for (const p of list) {
    if (p?.[activeField]) {
      indexedPhotos.push(p);
      embeddings.push(p[activeField]);
    }
  }
  if (indexedPhotos.length < 2) {
    const altField = activeField === "dinoEmbedding" ? "clipEmbedding" : "dinoEmbedding";
    const altPhotos = list.filter((p) => Boolean(p?.[altField]));
    if (altPhotos.length >= 2) {
      activeField = altField;
      indexedPhotos.length = 0;
      embeddings.length = 0;
      for (const p of altPhotos) {
        indexedPhotos.push(p);
        embeddings.push(p[altField]);
      }
    }
  }

  const usableW = Math.max(40, w - pad * 2);
  const usableH = Math.max(40, h - pad * 2);

  if (indexedPhotos.length < 2) {
    const cols = Math.max(2, Math.ceil(Math.sqrt(Math.max(1, list.length))));
    const rows = Math.max(1, Math.ceil(list.length / cols));
    const nodes = list.map((photo, idx) => {
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      const nx = cols > 1 ? col / (cols - 1) : 0.5;
      const ny = rows > 1 ? row / (rows - 1) : 0.5;
      return {
        photo,
        x: pad + nx * usableW,
        y: pad + ny * usableH,
        projected: false,
      };
    });
    return { nodes, varianceExplained: [0, 0, 0], embeddingField: null };
  }

  const pca = computePca2D(embeddings);
  const posById = new Map();
  indexedPhotos.forEach((p, i) => {
    const [cx, cy] = pca.coords[i];
    posById.set(p.id, {
      photo: p,
      x: pad + ((cx + 1) / 2) * usableW,
      y: pad + ((1 - cy) / 2) * usableH,
      projected: true,
    });
  });

  const nodes = list.map((photo, idx) => {
    const existing = posById.get(photo.id);
    if (existing) return existing;
    return {
      photo,
      x: pad + ((idx % 4) / 3) * usableW,
      y: h - pad,
      projected: false,
    };
  });

  // Gentle repulsion so thumbnail cards remain legible without collapsing PCA topology
  const minDist = Math.max(24, thumbSize * 0.78);
  const minX = pad;
  const maxX = Math.max(minX + 1, w - pad);
  const minY = pad;
  const maxY = Math.max(minY + 1, h - pad);
  for (let pass = 0; pass < 10; pass++) {
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const dx = nodes[j].x - nodes[i].x;
        const dy = nodes[j].y - nodes[i].y;
        const dist = Math.hypot(dx, dy);
        if (dist < minDist) {
          const push = (minDist - dist) * 0.35;
          const ux = dist > 1e-3 ? dx / dist : Math.cos(i + j);
          const uy = dist > 1e-3 ? dy / dist : Math.sin(i + j);
          nodes[i].x = clamp(nodes[i].x - ux * push, minX, maxX, nodes[i].x);
          nodes[i].y = clamp(nodes[i].y - uy * push, minY, maxY, nodes[i].y);
          nodes[j].x = clamp(nodes[j].x + ux * push, minX, maxX, nodes[j].x);
          nodes[j].y = clamp(nodes[j].y + uy * push, minY, maxY, nodes[j].y);
        }
      }
    }
  }

  for (const n of nodes) {
    n.x = clamp(n.x, halfThumb + 6, w - halfThumb - 6, w / 2);
    n.y = clamp(n.y, halfThumb + 6, h - halfThumb - 18, h / 2);
  }

  return {
    nodes,
    varianceExplained: pca.varianceExplained,
    embeddingField: activeField,
  };
}

export function clusterNearDuplicates(
  photos,
  threshold = DEFAULT_DUP_THRESHOLD,
  { embeddingField = "dinoEmbedding" } = {},
) {
  const list = Array.isArray(photos) ? photos : [];
  const cutoff = clamp(threshold, 0.3, 0.99, DEFAULT_DUP_THRESHOLD);
  const activeField = list.some((p) => Boolean(p?.[embeddingField]))
    ? embeddingField
    : (list.some((p) => Boolean(p?.clipEmbedding)) ? "clipEmbedding" : embeddingField);

  const indexed = list.filter((p) => Boolean(p?.[activeField]));
  const n = indexed.length;
  const parent = Array.from({ length: n }, (_, i) => i);
  const rank = new Int32Array(n);

  const find = (x) => {
    let root = x;
    while (parent[root] !== root) root = parent[root];
    let cur = x;
    while (cur !== root) {
      const next = parent[cur];
      parent[cur] = root;
      cur = next;
    }
    return root;
  };
  const union = (a, b) => {
    const ra = find(a);
    const rb = find(b);
    if (ra === rb) return;
    if (rank[ra] < rank[rb]) parent[ra] = rb;
    else if (rank[ra] > rank[rb]) parent[rb] = ra;
    else {
      parent[rb] = ra;
      rank[ra] += 1;
    }
  };

  const pairs = [];
  for (let i = 0; i < n; i++) {
    const va = indexed[i][activeField];
    for (let j = i + 1; j < n; j++) {
      const vb = indexed[j][activeField];
      if (!vb || vb.length !== va.length) continue;
      const sim = cosineSimilarity(va, vb);
      if (sim >= cutoff) {
        union(i, j);
        pairs.push({ aId: indexed[i].id, bId: indexed[j].id, similarity: sim });
      }
    }
  }
  pairs.sort((a, b) => b.similarity - a.similarity);

  const groups = new Map();
  for (let i = 0; i < n; i++) {
    const root = find(i);
    if (!groups.has(root)) groups.set(root, []);
    groups.get(root).push(indexed[i]);
  }

  const clusters = [];
  let dupSeq = 0;
  for (const members of groups.values()) {
    let maxSim = 1;
    let sumSim = 0;
    let pairCount = 0;
    if (members.length > 1) {
      maxSim = 0;
      for (let i = 0; i < members.length; i++) {
        for (let j = i + 1; j < members.length; j++) {
          const s = cosineSimilarity(members[i][activeField], members[j][activeField]);
          if (s > maxSim) maxSim = s;
          sumSim += s;
          pairCount += 1;
        }
      }
    }
    clusters.push({
      clusterId: members.length > 1 ? `cluster-${++dupSeq}` : `singleton-${members[0].id}`,
      isDuplicateGroup: members.length > 1,
      size: members.length,
      maxSimilarity: members.length > 1 ? maxSim : 1,
      meanSimilarity: pairCount > 0 ? sumSim / pairCount : 1,
      members,
    });
  }

  clusters.sort(
    (a, b) =>
      b.size - a.size || b.maxSimilarity - a.maxSimilarity ||
      a.clusterId.localeCompare(b.clusterId),
  );

  const clusterByPhotoId = new Map();
  for (const c of clusters) {
    for (const m of c.members) clusterByPhotoId.set(m.id, c.clusterId);
  }

  const duplicateGroups = clusters.filter((c) => c.isDuplicateGroup);
  return {
    threshold: cutoff,
    embeddingField: activeField,
    indexedCount: n,
    clusters,
    duplicateGroupCount: duplicateGroups.length,
    duplicatePhotoCount: duplicateGroups.reduce((acc, c) => acc + c.size, 0),
    pairs,
    clusterByPhotoId,
  };
}

export function escapeCsvCell(value) {
  const s = String(value ?? "");
  const safe = /^[\t\r\n ]*[=+\-@\t\r]/.test(s) ? `'${s}` : s;
  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function formatVaultIndexJson(photos, meta = {}) {
  const list = Array.isArray(photos) ? photos : [];
  const dup = meta.dupResult ||
    clusterNearDuplicates(list, meta.dupThreshold ?? DEFAULT_DUP_THRESHOLD);
  const tags = aggregateVaultTags(list);
  return JSON.stringify(
    {
      schema: "webai.photo-vault.index.v1",
      exportedAt: meta.exportedAt || new Date().toISOString(),
      privacy: "100% on-device · 0 bytes uploaded",
      models: {
        search: CLIP_MODEL_ID,
        similarity: DINOV3_MODEL_ID,
        autoTagger: DFINE_MODEL_ID,
      },
      activeQuery: meta.query || null,
      activeTagFilter: meta.tagFilter || null,
      activeSimilarAnchor: meta.similarAnchorId || null,
      duplicateThreshold: dup.threshold,
      duplicateGroupCount: dup.duplicateGroupCount,
      tags,
      photos: list.map((p) => ({
        id: p.id,
        title: p.title,
        sourceType: p.isCustom ? "local-user" : "curated-sample",
        width: p.width,
        height: p.height,
        clusterId: dup.clusterByPhotoId.get(p.id) || null,
        clipIndexed: Boolean(p.clipEmbedding),
        dinoIndexed: Boolean(p.dinoEmbedding),
        dfineIndexed: Boolean(p.dfineIndexed),
        detections: (p.detections || []).map((d) => ({
          label: d.label,
          score: Number(d.score.toFixed(4)),
          box: {
            xmin: Number(d.box.xmin.toFixed(4)),
            ymin: Number(d.box.ymin.toFixed(4)),
            xmax: Number(d.box.xmax.toFixed(4)),
            ymax: Number(d.box.ymax.toFixed(4)),
          },
        })),
        topNeighbors: getTopNeighbors(list, p.id, 3).map((n) => ({
          id: n.photo.id,
          title: n.photo.title,
          similarity: Number(n.similarity.toFixed(4)),
        })),
        attribution: p.attribution || "",
      })),
    },
    null,
    2,
  );
}

export function formatVaultCatalogCsv(rankedItems, meta = {}) {
  const items = Array.isArray(rankedItems) ? rankedItems : [];
  const photos = items.map((it) => it.photo || it);
  const dup = meta.dupResult ||
    clusterNearDuplicates(photos, meta.dupThreshold ?? DEFAULT_DUP_THRESHOLD);
  const header = [
    "id",
    "title",
    "source_type",
    "width",
    "height",
    "rank",
    "match_pct",
    "clip_cosine",
    "dino_similarity",
    "cluster_id",
    "top_tags",
    "detection_count",
    "attribution",
  ].join(",");

  const rows = items.map((item, idx) => {
    const p = item.photo || item;
    const rank = item.rank ?? idx + 1;
    const matchPct = item.matchPct != null ? item.matchPct.toFixed(1) : "";
    const clipCos = item.cosine != null ? item.cosine.toFixed(4) : "";
    const dinoSim = item.similarity != null ? item.similarity.toFixed(4) : "";
    const clusterId = dup.clusterByPhotoId.get(p.id) || "";
    const topTags = [...new Set((p.detections || []).map((d) => d.label))].slice(0, 5).join("; ");
    const detCount = (p.detections || []).length;
    return [
      escapeCsvCell(p.id),
      escapeCsvCell(p.title),
      escapeCsvCell(p.isCustom ? "local-user" : "curated-sample"),
      escapeCsvCell(p.width),
      escapeCsvCell(p.height),
      escapeCsvCell(rank),
      escapeCsvCell(matchPct),
      escapeCsvCell(clipCos),
      escapeCsvCell(dinoSim),
      escapeCsvCell(clusterId),
      escapeCsvCell(topTags),
      escapeCsvCell(detCount),
      escapeCsvCell(p.attribution || ""),
    ].join(",");
  });

  return [header, ...rows].join("\r\n");
}

export function computeContactSheetLayout(
  itemCount,
  { thumbW = 240, thumbH = 180, gap = 16, pad = 24, headerH = 72, captionH = 54, maxCols = 4 } = {},
) {
  const count = Math.max(0, Math.floor(Number(itemCount) || 0));
  const cols = count <= 1 ? 1 : Math.min(maxCols, Math.max(2, Math.ceil(Math.sqrt(count))));
  const rows = Math.max(1, Math.ceil(Math.max(1, count) / cols));
  const cellH = thumbH + captionH;
  const width = pad * 2 + cols * thumbW + Math.max(0, cols - 1) * gap;
  const height = headerH + pad + rows * cellH + Math.max(0, rows - 1) * gap + pad;
  const slots = [];
  for (let i = 0; i < count; i++) {
    const col = i % cols;
    const row = Math.floor(i / cols);
    slots.push({
      index: i,
      x: pad + col * (thumbW + gap),
      y: headerH + row * (cellH + gap),
      thumbW,
      thumbH,
      captionH,
    });
  }
  return { width, height, cols, rows, headerH, slots };
}
