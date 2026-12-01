// Pure browser-free geometry, RANSAC 8-DOF homography, multi-shot chaining,
// inverse-bilinear panorama warping, seam-mode compositing, and JSON export logic
// for Signature Showcase #41: Panorama & Stitch Studio (/showcases/pano-stitch/).
//
// Zero DOM dependencies so Node 22 unit tests and browser UI share the exact same
// mathematical engine without drift.

export const ALIKED_MODEL_ID = "bukuroo/ALIKED-LightGlue-ONNX";
export const ALIKED_SIZE_MB = 51;
export const ALIKED_DTYPE = "fp32";
export const ALIKED_RUNTIME = "onnxruntime-web";

export const IAT_MODEL_ID = "Pezhgorski/IAT-ONNX";
export const IAT_SIZE_MB = 0.42;
export const IAT_DTYPE = "fp32";
export const IAT_RUNTIME = "onnxruntime-web";

export const CORE_PACK_SIZE_MB = Number((ALIKED_SIZE_MB + IAT_SIZE_MB).toFixed(2));
export const MAX_SHOTS = 4;
export const MIN_SHOTS = 2;
export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
export const PREVIEW_MAX_SIDE = 1360;
export const EXPORT_MAX_SIDE = 2200;

export const DEFAULT_SETTINGS = Object.freeze({
  minConfidence: 0.35,
  ransacThreshPx: 3.0,
  featherSoftness: 0.7,
  wipeRatio: 0.5,
  seamMode: "feather",
  iatExposureMatch: false,
  gainCompensation: true,
  cropInnerRect: false,
  showAllKeypoints: false,
  showOutliers: true,
});

export const SEAM_MODES = Object.freeze([
  Object.freeze({
    id: "feather",
    label: "Feather Blend",
    short: "Smooth distance-weighted overlap blend",
  }),
  Object.freeze({
    id: "wipe",
    label: "Hard Cut Wipe",
    short: "Crisp movable seam cut across overlap",
  }),
  Object.freeze({
    id: "diff",
    label: "Difference Heatmap",
    short: "Per-pixel RGB overlap alignment error",
  }),
  Object.freeze({
    id: "mesh",
    label: "Overlay Mesh",
    short: "Projective warp grids, shot quads & anchors",
  }),
]);

// 4 curated multi-shot presets sliced live client-side in Canvas from documented
// repository assets (zero new unledgered media files committed).
export const PANO_PRESETS = Object.freeze([
  Object.freeze({
    id: "alpine-valley",
    label: "Alpine Valley",
    subtitle: "3 shots · 40% overlap",
    orientation: "horizontal",
    src: "../../media/assets/mountain-landscape.webp",
    fallbackSrc: "../../media/assets/mountain-landscape.jpg",
    assetId: "mountain-landscape",
    depictsPeople: false,
    recommendedIat: false,
    license: "CC-BY-SA-3.0",
    creator: "KennyOMG",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3APahalgam_Valley.jpg",
    attribution: "KennyOMG — Pahalgam Valley.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    shots: Object.freeze([
      Object.freeze({ label: "Shot 1 · West Ridge", cx: 0.285, cy: 0.5, w: 0.45, h: 0.67, rotDeg: -1.6, scale: 1.0, exposure: 1.0, skewX: 0 }),
      Object.freeze({ label: "Shot 2 · Valley Core", cx: 0.5, cy: 0.5, w: 0.45, h: 0.67, rotDeg: 2.1, scale: 0.98, exposure: 0.84, skewX: 0.02 }),
      Object.freeze({ label: "Shot 3 · East Slope", cx: 0.715, cy: 0.5, w: 0.45, h: 0.67, rotDeg: -2.0, scale: 1.02, exposure: 1.04, skewX: -0.015 }),
    ]),
  }),
  Object.freeze({
    id: "harbor-dusk",
    label: "Harbor Dusk",
    subtitle: "3 shots · dark center (IAT)",
    orientation: "horizontal",
    src: "../../media/assets/night-city.webp",
    fallbackSrc: "../../media/assets/night-city.jpg",
    assetId: "night-city",
    depictsPeople: false,
    recommendedIat: true,
    license: "CC-BY-SA-3.0",
    creator: "King of Hearts",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3ALong_Island_City_New_York_May_2015_panorama_3.jpg",
    attribution: "King of Hearts — Long Island City New York May 2015 panorama 3.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    shots: Object.freeze([
      Object.freeze({ label: "Shot 1 · Queensboro", cx: 0.275, cy: 0.5, w: 0.45, h: 0.7, rotDeg: -1.2, scale: 1.0, exposure: 1.0, skewX: 0 }),
      Object.freeze({ label: "Shot 2 · Pier (Dark)", cx: 0.5, cy: 0.5, w: 0.45, h: 0.7, rotDeg: 1.8, scale: 1.01, exposure: 0.34, skewX: 0.015 }),
      Object.freeze({ label: "Shot 3 · East Tower", cx: 0.725, cy: 0.5, w: 0.45, h: 0.7, rotDeg: -1.4, scale: 0.99, exposure: 0.96, skewX: -0.01 }),
    ]),
  }),
  Object.freeze({
    id: "yosemite-river",
    label: "Yosemite River",
    subtitle: "2 shots · skew + roll",
    orientation: "horizontal",
    src: "../../media/assets/obj-river.webp",
    fallbackSrc: "../../media/assets/obj-river.jpg",
    assetId: "obj-river",
    depictsPeople: false,
    recommendedIat: false,
    license: "CC-BY-SA-3.0",
    creator: "King of Hearts",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Valley_View_Yosemite_August_2013_002.jpg",
    attribution: "King of Hearts — Valley View Yosemite August 2013 002.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    shots: Object.freeze([
      Object.freeze({ label: "Shot 1 · El Capitan", cx: 0.34, cy: 0.5, w: 0.56, h: 0.73, rotDeg: -2.5, scale: 1.0, exposure: 1.0, skewX: 0 }),
      Object.freeze({ label: "Shot 2 · Cathedral", cx: 0.65, cy: 0.5, w: 0.56, h: 0.73, rotDeg: 2.8, scale: 0.97, exposure: 0.76, skewX: -0.025 }),
    ]),
  }),
  Object.freeze({
    id: "evora-arch-tilt",
    label: "Evora Arch",
    subtitle: "2 shots · vertical tilt",
    orientation: "vertical",
    src: "../../media/assets/city-street.webp",
    fallbackSrc: "../../media/assets/city-street.jpg",
    assetId: "city-street",
    depictsPeople: true,
    recommendedIat: false,
    license: "CC-BY-2.0",
    creator: "Ken & Nyetta",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AEvora_Street_Scene_-_Apr_2011.jpg",
    attribution: "Ken & Nyetta — Evora Street Scene - Apr 2011.jpg — via Wikimedia Commons — CC BY 2.0",
    shots: Object.freeze([
      Object.freeze({ label: "Shot 1 · Upper Arch", cx: 0.5, cy: 0.325, w: 0.7, h: 0.49, rotDeg: -1.6, scale: 1.0, exposure: 1.0, skewX: 0 }),
      Object.freeze({ label: "Shot 2 · Cobble Lane", cx: 0.5, cy: 0.635, w: 0.7, h: 0.49, rotDeg: 2.1, scale: 0.98, exposure: 0.82, skewX: 0.015 }),
    ]),
  }),
]);

export function getPanoPreset(id) {
  return PANO_PRESETS.find((p) => p.id === id) || PANO_PRESETS[0];
}

export function getSeamMode(id) {
  return SEAM_MODES.find((m) => m.id === id) || SEAM_MODES[0];
}

export function clamp(v, min, max) {
  return v < min ? min : v > max ? max : v;
}

// ── 3x3 Projective Matrix Operations ─────────────────────────────────────────

export function identity3x3() {
  return new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
}

export function mul3x3(A, B) {
  const C = new Float64Array(9);
  for (let r = 0; r < 3; r++) {
    const r3 = r * 3;
    for (let c = 0; c < 3; c++) {
      C[r3 + c] = A[r3] * B[c] + A[r3 + 1] * B[3 + c] + A[r3 + 2] * B[6 + c];
    }
  }
  return C;
}

export function det3x3(H) {
  return (
    H[0] * (H[4] * H[8] - H[5] * H[7]) -
    H[1] * (H[3] * H[8] - H[5] * H[6]) +
    H[2] * (H[3] * H[7] - H[4] * H[6])
  );
}

export function normalizeH(H) {
  if (!H || H.length !== 9) return null;
  const s = H[8];
  if (!Number.isFinite(s) || Math.abs(s) < 1e-10) return null;
  const out = new Float64Array(9);
  for (let i = 0; i < 9; i++) {
    const val = H[i] / s;
    if (!Number.isFinite(val)) return null;
    out[i] = val;
  }
  return out;
}

export function invert3x3(H) {
  const det = det3x3(H);
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;
  const invDet = 1 / det;
  const out = new Float64Array([
    (H[4] * H[8] - H[5] * H[7]) * invDet,
    (H[2] * H[7] - H[1] * H[8]) * invDet,
    (H[1] * H[5] - H[2] * H[4]) * invDet,
    (H[5] * H[6] - H[3] * H[8]) * invDet,
    (H[0] * H[8] - H[2] * H[6]) * invDet,
    (H[2] * H[3] - H[0] * H[5]) * invDet,
    (H[3] * H[7] - H[4] * H[6]) * invDet,
    (H[1] * H[6] - H[0] * H[7]) * invDet,
    (H[0] * H[4] - H[1] * H[3]) * invDet,
  ]);
  return normalizeH(out);
}

export function applyHomography(H, pt) {
  const x = pt[0];
  const y = pt[1];
  const w = H[6] * x + H[7] * y + H[8];
  if (!Number.isFinite(w) || Math.abs(w) < 1e-9) return [Infinity, Infinity];
  return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
}

// ── Normalized 8-DOF Direct Linear Transform (DLT) + Deterministic RANSAC ────

export function solveLinearSystem(A, b) {
  const n = b.length;
  const M = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = new Float64Array(n + 1);
    for (let j = 0; j < n; j++) row[j] = A[i][j];
    row[n] = b[i];
    M[i] = row;
  }
  for (let col = 0; col < n; col++) {
    let pivot = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivot = r;
      }
    }
    if (!Number.isFinite(maxVal) || maxVal < 1e-12) return null;
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      if (factor === 0) continue;
      for (let j = col; j <= n; j++) M[r][j] -= factor * M[col][j];
    }
  }
  const sol = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(M[i][n])) return null;
    sol[i] = M[i][n];
  }
  return sol;
}

function areFourPointsDegenerate(pts) {
  for (let i = 0; i < 4; i++) {
    for (let j = i + 1; j < 4; j++) {
      for (let k = j + 1; k < 4; k++) {
        const ax = pts[j][0] - pts[i][0];
        const ay = pts[j][1] - pts[i][1];
        const bx = pts[k][0] - pts[i][0];
        const by = pts[k][1] - pts[i][1];
        if (Math.abs(ax * by - ay * bx) < 25) return true;
      }
    }
  }
  return false;
}

/**
 * Fit an 8-DOF projective homography mapping `srcPts` -> `dstPts` using Hartley
 * isotropic point normalization + normal-equations DLT least squares.
 */
export function fitHomographyDLT(srcPts, dstPts) {
  const n = srcPts.length;
  if (n < 4 || dstPts.length !== n) return null;
  let sx = 0;
  let sy = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    sx += srcPts[i][0];
    sy += srcPts[i][1];
    dx += dstPts[i][0];
    dy += dstPts[i][1];
  }
  sx /= n;
  sy /= n;
  dx /= n;
  dy /= n;

  let sd = 0;
  let dd = 0;
  for (let i = 0; i < n; i++) {
    sd += Math.hypot(srcPts[i][0] - sx, srcPts[i][1] - sy);
    dd += Math.hypot(dstPts[i][0] - dx, dstPts[i][1] - dy);
  }
  if (sd < 1e-6 || dd < 1e-6) return null;

  const sScale = (Math.SQRT2 * n) / sd;
  const dScale = (Math.SQRT2 * n) / dd;

  const AtA = Array.from({ length: 8 }, () => new Float64Array(8));
  const Atb = new Float64Array(8);
  for (let i = 0; i < n; i++) {
    const x = (srcPts[i][0] - sx) * sScale;
    const y = (srcPts[i][1] - sy) * sScale;
    const u = (dstPts[i][0] - dx) * dScale;
    const v = (dstPts[i][1] - dy) * dScale;
    const r1 = [x, y, 1, 0, 0, 0, -u * x, -u * y];
    const r2 = [0, 0, 0, x, y, 1, -v * x, -v * y];
    for (let j = 0; j < 8; j++) {
      Atb[j] += r1[j] * u + r2[j] * v;
      for (let k = j; k < 8; k++) {
        AtA[j][k] += r1[j] * r1[k] + r2[j] * r2[k];
      }
    }
  }
  for (let j = 0; j < 8; j++) {
    for (let k = 0; k < j; k++) AtA[j][k] = AtA[k][j];
  }

  const h = solveLinearSystem(AtA, Atb);
  if (!h) return null;
  const Hn = new Float64Array([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1]);
  const Ts = new Float64Array([sScale, 0, -sScale * sx, 0, sScale, -sScale * sy, 0, 0, 1]);
  const TdInv = new Float64Array([1 / dScale, 0, dx, 0, 1 / dScale, dy, 0, 0, 1]);
  return normalizeH(mul3x3(mul3x3(TdInv, Hn), Ts));
}

export function decomposeHomography(H) {
  if (!H) return null;
  const det = H[0] * H[4] - H[1] * H[3];
  const scaleX = Math.hypot(H[0], H[3]);
  const scaleY = Math.hypot(H[1], H[4]);
  const scale = (scaleX + scaleY) * 0.5;
  const rotationDeg = (Math.atan2(H[3], H[0]) * 180) / Math.PI;
  const perspectiveMag = Math.hypot(H[6], H[7]);
  return {
    rotationDeg: Number(rotationDeg.toFixed(2)),
    scale: Number(scale.toFixed(4)),
    tx: Number(H[2].toFixed(1)),
    ty: Number(H[5].toFixed(1)),
    det2x2: Number(det.toFixed(4)),
    perspectiveMag: Number(perspectiveMag.toExponential(2)),
  };
}

/**
 * Deterministic RANSAC 8-DOF homography estimation from ALIKED+LightGlue pairs.
 * Returns { ok, H, inliers, outliers, inlierCount, outlierCount, filteredCount,
 *           rawCount, inlierRatio, rmsPx, medianScore, errorsPx, diagnostics }.
 */
export function estimateHomographyRansac(
  rawPairs,
  {
    minConfidence = DEFAULT_SETTINGS.minConfidence,
    ransacThreshPx = DEFAULT_SETTINGS.ransacThreshPx,
    maxIters = 450,
    seed = 20260720,
  } = {},
) {
  const all = Array.isArray(rawPairs) ? rawPairs : [];
  const filtered = all.filter((p) => Number.isFinite(p?.score) && p.score >= minConfidence);
  if (filtered.length < 4) {
    return {
      ok: false,
      reason: `Need at least 4 correspondences at confidence >= ${minConfidence.toFixed(2)} (found ${filtered.length}).`,
      H: null,
      filtered,
      inliers: [],
      outliers: filtered,
      inlierIndices: [],
      outlierIndices: filtered.map((_, i) => i),
      inlierCount: 0,
      outlierCount: filtered.length,
      filteredCount: filtered.length,
      rawCount: all.length,
      inlierRatio: 0,
      rmsPx: null,
      medianScore: 0,
      errorsPx: [],
      diagnostics: null,
    };
  }

  let state = seed >>> 0;
  const nextRand = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };

  let bestInlierIdx = [];
  let bestScoreSum = -1;
  const threshSq = ransacThreshPx * ransacThreshPx;
  const n = filtered.length;

  for (let it = 0; it < maxIters; it++) {
    const idx = [];
    while (idx.length < 4) {
      const k = Math.floor(nextRand() * n);
      if (!idx.includes(k)) idx.push(k);
    }
    const sampleA = [filtered[idx[0]].a, filtered[idx[1]].a, filtered[idx[2]].a, filtered[idx[3]].a];
    const sampleB = [filtered[idx[0]].b, filtered[idx[1]].b, filtered[idx[2]].b, filtered[idx[3]].b];
    if (areFourPointsDegenerate(sampleA) || areFourPointsDegenerate(sampleB)) continue;

    const H = fitHomographyDLT(sampleA, sampleB);
    if (!H) continue;
    const det = H[0] * H[4] - H[1] * H[3];
    if (!Number.isFinite(det) || det <= 0.08 || det > 12) continue;

    const inlierIdx = [];
    let scoreSum = 0;
    for (let i = 0; i < n; i++) {
      const p = filtered[i];
      const q = applyHomography(H, p.a);
      const dx = q[0] - p.b[0];
      const dy = q[1] - p.b[1];
      const d2 = dx * dx + dy * dy;
      if (d2 <= threshSq) {
        inlierIdx.push(i);
        scoreSum += p.score;
      }
    }
    if (
      inlierIdx.length > bestInlierIdx.length ||
      (inlierIdx.length === bestInlierIdx.length && scoreSum > bestScoreSum)
    ) {
      bestInlierIdx = inlierIdx;
      bestScoreSum = scoreSum;
    }
  }

  if (bestInlierIdx.length < 4) {
    return {
      ok: false,
      reason: `RANSAC found fewer than 4 geometric inliers at ${ransacThreshPx.toFixed(1)} px threshold.`,
      H: null,
      filtered,
      inliers: [],
      outliers: filtered,
      inlierIndices: [],
      outlierIndices: filtered.map((_, i) => i),
      inlierCount: 0,
      outlierCount: filtered.length,
      filteredCount: filtered.length,
      rawCount: all.length,
      inlierRatio: 0,
      rmsPx: null,
      medianScore: 0,
      errorsPx: [],
      diagnostics: null,
    };
  }

  // Refine H over all inliers, then re-classify cleanly against the refined matrix.
  const refined = fitHomographyDLT(
    bestInlierIdx.map((i) => filtered[i].a),
    bestInlierIdx.map((i) => filtered[i].b),
  );
  if (!refined) {
    return {
      ok: false,
      reason: "Homography least-squares refinement became singular.",
      H: null,
      filtered,
      inliers: [],
      outliers: filtered,
      inlierIndices: [],
      outlierIndices: filtered.map((_, i) => i),
      inlierCount: 0,
      outlierCount: filtered.length,
      filteredCount: filtered.length,
      rawCount: all.length,
      inlierRatio: 0,
      rmsPx: null,
      medianScore: 0,
      errorsPx: [],
      diagnostics: null,
    };
  }

  const inlierIndices = [];
  const outlierIndices = [];
  const errorsPx = new Float64Array(n);
  let sumSqErr = 0;
  for (let i = 0; i < n; i++) {
    const p = filtered[i];
    const q = applyHomography(refined, p.a);
    const err = Math.hypot(q[0] - p.b[0], q[1] - p.b[1]);
    errorsPx[i] = err;
    if (err <= ransacThreshPx) {
      inlierIndices.push(i);
      sumSqErr += err * err;
    } else {
      outlierIndices.push(i);
    }
  }

  if (inlierIndices.length < 4) {
    return {
      ok: false,
      reason: `Refined homography kept only ${inlierIndices.length} inliers.`,
      H: null,
      filtered,
      inliers: [],
      outliers: filtered,
      inlierIndices: [],
      outlierIndices: filtered.map((_, i) => i),
      inlierCount: 0,
      outlierCount: filtered.length,
      filteredCount: filtered.length,
      rawCount: all.length,
      inlierRatio: 0,
      rmsPx: null,
      medianScore: 0,
      errorsPx: [...errorsPx],
      diagnostics: null,
    };
  }

  // Second tightening pass over post-classification inliers.
  const finalH =
    fitHomographyDLT(
      inlierIndices.map((i) => filtered[i].a),
      inlierIndices.map((i) => filtered[i].b),
    ) || refined;

  sumSqErr = 0;
  for (const i of inlierIndices) {
    const p = filtered[i];
    const q = applyHomography(finalH, p.a);
    const err = Math.hypot(q[0] - p.b[0], q[1] - p.b[1]);
    errorsPx[i] = err;
    sumSqErr += err * err;
  }

  const scoresSorted = inlierIndices.map((i) => filtered[i].score).sort((a, b) => a - b);
  const medianScore = scoresSorted[scoresSorted.length >> 1] || 0;
  const rmsPx = Math.sqrt(sumSqErr / inlierIndices.length);

  return {
    ok: true,
    reason: null,
    H: finalH,
    filtered,
    inliers: inlierIndices.map((i) => ({ ...filtered[i], errPx: errorsPx[i], index: i })),
    outliers: outlierIndices.map((i) => ({ ...filtered[i], errPx: errorsPx[i], index: i })),
    inlierIndices,
    outlierIndices,
    inlierCount: inlierIndices.length,
    outlierCount: outlierIndices.length,
    filteredCount: n,
    rawCount: all.length,
    inlierRatio: inlierIndices.length / n,
    rmsPx: Number(rmsPx.toFixed(3)),
    medianScore: Number(medianScore.toFixed(3)),
    errorsPx: [...errorsPx],
    diagnostics: decomposeHomography(finalH),
  };
}

// ── Multi-Shot Homography Chaining & Panorama Bounding Layout ────────────────

/**
 * Chain adjacent pair homographies H_{i -> i+1} onto the middle reference shot,
 * guard against degenerate projective blow-up, and compute output canvas bounds
 * plus inverse transforms (canvas pixel -> shot pixel) for inverse bilinear warping.
 */
export function chainPanoramaHomographies(
  shotSizes,
  pairFits,
  { maxOutSide = PREVIEW_MAX_SIDE } = {},
) {
  const count = shotSizes.length;
  if (count < MIN_SHOTS || pairFits.length !== count - 1) {
    return { ok: false, reason: "Need 2–4 shots with consecutive pair homographies." };
  }
  for (let i = 0; i < pairFits.length; i++) {
    if (!pairFits[i]?.ok || !pairFits[i].H) {
      return {
        ok: false,
        reason: `Pair ${i + 1}↔${i + 2} did not converge (${pairFits[i]?.reason || "insufficient overlap"}).`,
      };
    }
  }

  const refIdx = Math.floor((count - 1) / 2);
  const toRef = new Array(count);
  toRef[refIdx] = identity3x3();

  // Left of reference: H_{i -> ref} = H_{i+1 -> ref} * H_{i -> i+1}
  for (let i = refIdx - 1; i >= 0; i--) {
    const chained = normalizeH(mul3x3(toRef[i + 1], pairFits[i].H));
    if (!chained) return { ok: false, reason: `Chaining failed left of reference at Shot ${i + 1}.` };
    toRef[i] = chained;
  }

  // Right of reference: H_{i -> ref} = H_{i-1 -> ref} * inv(H_{i-1 -> i})
  for (let i = refIdx + 1; i < count; i++) {
    const invPair = invert3x3(pairFits[i - 1].H);
    if (!invPair) return { ok: false, reason: `Singular inverse homography at Pair ${i}↔${i + 1}.` };
    const chained = normalizeH(mul3x3(toRef[i - 1], invPair));
    if (!chained) return { ok: false, reason: `Chaining failed right of reference at Shot ${i + 1}.` };
    toRef[i] = chained;
  }

  // Project all shot corners into reference frame & validate projective w > 0.15
  const refW = shotSizes[refIdx].width;
  const refH = shotSizes[refIdx].height;
  const maxAllowedSpan = Math.max(refW, refH) * (count + 2.2);

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  const shotQuadsRef = [];

  for (let i = 0; i < count; i++) {
    const { width, height } = shotSizes[i];
    const H = toRef[i];
    const corners = [
      [0, 0],
      [width, 0],
      [width, height],
      [0, height],
    ];
    const warped = [];
    for (const c of corners) {
      const w = H[6] * c[0] + H[7] * c[1] + H[8];
      if (!Number.isFinite(w) || w <= 0.15) {
        return {
          ok: false,
          reason: `Shot ${i + 1} crossed the projective horizon (extreme keystone). Try tightening RANSAC threshold.`,
        };
      }
      const p = applyHomography(H, c);
      warped.push(p);
      if (p[0] < minX) minX = p[0];
      if (p[1] < minY) minY = p[1];
      if (p[0] > maxX) maxX = p[0];
      if (p[1] > maxY) maxY = p[1];
    }
    shotQuadsRef.push(warped);
  }

  const rawWidth = maxX - minX;
  const rawHeight = maxY - minY;
  if (
    !Number.isFinite(rawWidth) ||
    !Number.isFinite(rawHeight) ||
    rawWidth < 32 ||
    rawHeight < 32 ||
    rawWidth > maxAllowedSpan ||
    rawHeight > maxAllowedSpan
  ) {
    return {
      ok: false,
      reason: `Projected canvas (${Math.round(rawWidth)}×${Math.round(rawHeight)}) exceeded safe projective bounds. Adjust confidence or RANSAC threshold.`,
    };
  }

  const scale = Math.min(1, maxOutSide / Math.max(rawWidth, rawHeight));
  const outWidth = Math.max(16, Math.round(rawWidth * scale));
  const outHeight = Math.max(16, Math.round(rawHeight * scale));

  // Transform S * T maps reference coords -> output canvas pixel coords
  const refToCanvas = new Float64Array([
    scale,
    0,
    -minX * scale,
    0,
    scale,
    -minY * scale,
    0,
    0,
    1,
  ]);

  const shotToCanvas = new Array(count);
  const canvasToShot = new Array(count);
  const shotQuadsCanvas = new Array(count);
  const shotCentersCanvas = new Array(count);

  for (let i = 0; i < count; i++) {
    const fwd = normalizeH(mul3x3(refToCanvas, toRef[i]));
    const inv = fwd ? invert3x3(fwd) : null;
    if (!fwd || !inv) return { ok: false, reason: `Canvas inverse transform failed for Shot ${i + 1}.` };
    shotToCanvas[i] = fwd;
    canvasToShot[i] = inv;
    shotQuadsCanvas[i] = shotQuadsRef[i].map((p) => [(p[0] - minX) * scale, (p[1] - minY) * scale]);
    shotCentersCanvas[i] = applyHomography(fwd, [shotSizes[i].width * 0.5, shotSizes[i].height * 0.5]);
  }

  // Determine dominant panorama axis (horizontal vs vertical)
  const firstC = shotCentersCanvas[0];
  const lastC = shotCentersCanvas[count - 1];
  const axis = Math.abs(lastC[0] - firstC[0]) >= Math.abs(lastC[1] - firstC[1]) ? "horizontal" : "vertical";

  return {
    ok: true,
    refIdx,
    count,
    axis,
    scale,
    rawWidth: Math.round(rawWidth),
    rawHeight: Math.round(rawHeight),
    outWidth,
    outHeight,
    boundsRef: { minX, minY, maxX, maxY },
    toRef,
    refToCanvas,
    shotToCanvas,
    canvasToShot,
    shotQuadsCanvas,
    shotCentersCanvas,
  };
}

/**
 * Compute an inscribed rectangular crop inside the stitched panorama's valid mask
 * so full-resolution exports can optionally drop warped black corners.
 */
export function computeInnerCropRect(alphaMask, width, height) {
  if (!alphaMask || width < 8 || height < 8) {
    return { x: 0, y: 0, width, height };
  }
  const heights = new Int32Array(width);
  let bestArea = 0;
  let best = { x: 0, y: 0, width, height };

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      heights[x] = alphaMask[rowOff + x] > 0 ? heights[x] + 1 : 0;
    }
    const stack = [];
    for (let x = 0; x <= width; x++) {
      const curH = x === width ? 0 : heights[x];
      while (stack.length > 0 && curH < heights[stack[stack.length - 1]]) {
        const h = heights[stack.pop()];
        const left = stack.length === 0 ? 0 : stack[stack.length - 1] + 1;
        const w = x - left;
        const area = w * h;
        if (area > bestArea) {
          bestArea = area;
          best = { x: left, y: y - h + 1, width: w, height: h };
        }
      }
      stack.push(x);
    }
  }
  return bestArea > 64 ? best : { x: 0, y: 0, width, height };
}

// ── Luminance Analysis, Overlap Exposure Compensation & Compositor ───────────

export function computeShotLuminance(rgba, width, height) {
  const n = width * height;
  if (!rgba || n <= 0) return { meanLuma: 0, rmsContrast: 0 };
  const step = Math.max(1, Math.floor(n / 16000));
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let i = 0; i < n; i += step) {
    const o = i * 4;
    const y = (0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2]) / 255;
    sum += y;
    sumSq += y * y;
    count++;
  }
  const mean = count ? sum / count : 0;
  const variance = count ? Math.max(0, sumSq / count - mean * mean) : 0;
  return {
    meanLuma: Number(mean.toFixed(4)),
    rmsContrast: Number(Math.sqrt(variance).toFixed(4)),
  };
}

/**
 * Determine which shots benefit from Stage 2 IAT low-light exposure leveling and
 * compute a safe blend alpha in [0.25, 1.0] so genuinely dark shots get full IAT
 * shadow recovery while mildly dim daytime shots level smoothly toward target luma.
 */
export function selectShotsForIatLeveling(lumas) {
  if (!Array.isArray(lumas) || lumas.length === 0) return { targetLuma: 0.35, indices: [] };
  const sorted = [...lumas].sort((a, b) => a - b);
  const brightRef = sorted[sorted.length - 1];
  const targetLuma = Math.max(0.28, brightRef);
  const indices = [];
  for (let i = 0; i < lumas.length; i++) {
    if (lumas[i] < targetLuma * 0.92 || lumas[i] < 0.24) {
      indices.push(i);
    }
  }
  if (indices.length === 0) {
    let darkest = 0;
    for (let i = 1; i < lumas.length; i++) {
      if (lumas[i] < lumas[darkest]) darkest = i;
    }
    indices.push(darkest);
  }
  return { targetLuma: Number(targetLuma.toFixed(4)), indices };
}

export function computeAdaptiveIatBlend(inLuma, iatOutLuma, targetLuma) {
  const lift = iatOutLuma - inLuma;
  if (!Number.isFinite(lift) || lift <= 0.01) return 1.0;
  if (inLuma < 0.22) return 1.0;
  const needed = Math.max(0, targetLuma - inLuma);
  return Number(clamp(needed / lift, 0.28, 1.0).toFixed(3));
}

function sampleBilinear(rgba, w, h, u, v, out) {
  const x0 = Math.floor(u);
  const y0 = Math.floor(v);
  const x1 = x0 + 1 < w ? x0 + 1 : x0;
  const y1 = y0 + 1 < h ? y0 + 1 : y0;
  const fx = u - x0;
  const fy = v - y0;
  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;

  const o00 = (y0 * w + x0) * 4;
  const o10 = (y0 * w + x1) * 4;
  const o01 = (y1 * w + x0) * 4;
  const o11 = (y1 * w + x1) * 4;

  out[0] = rgba[o00] * w00 + rgba[o10] * w10 + rgba[o01] * w01 + rgba[o11] * w11;
  out[1] = rgba[o00 + 1] * w00 + rgba[o10 + 1] * w10 + rgba[o01 + 1] * w01 + rgba[o11 + 1] * w11;
  out[2] = rgba[o00 + 2] * w00 + rgba[o10 + 2] * w10 + rgba[o01 + 2] * w01 + rgba[o11 + 2] * w11;
}

/**
 * Estimate per-shot linear RGB gain factors anchored on the reference shot by
 * comparing mean RGB across overlapping warped pixels.
 */
export function estimateOverlapGainFactors(shotsData, layout) {
  const n = shotsData.length;
  const gains = Array.from({ length: n }, () => [1, 1, 1]);
  if (!layout?.ok || n < 2) return gains;

  const { outWidth, outHeight, canvasToShot, refIdx } = layout;
  const step = Math.max(2, Math.floor(Math.max(outWidth, outHeight) / 140));
  const tmpA = new Float64Array(3);
  const tmpB = new Float64Array(3);

  const pairGain = (fromIdx, toIdx) => {
    const sFrom = shotsData[fromIdx];
    const sTo = shotsData[toIdx];
    const Hf = canvasToShot[fromIdx];
    const Ht = canvasToShot[toIdx];
    const sumF = [0, 0, 0];
    const sumT = [0, 0, 0];
    let count = 0;

    for (let y = 0; y < outHeight; y += step) {
      for (let x = 0; x < outWidth; x += step) {
        const wf = Hf[6] * x + Hf[7] * y + Hf[8];
        if (wf <= 1e-6) continue;
        const uf = (Hf[0] * x + Hf[1] * y + Hf[2]) / wf;
        const vf = (Hf[3] * x + Hf[4] * y + Hf[5]) / wf;
        if (uf < 2 || vf < 2 || uf >= sFrom.width - 2 || vf >= sFrom.height - 2) continue;

        const wt = Ht[6] * x + Ht[7] * y + Ht[8];
        if (wt <= 1e-6) continue;
        const ut = (Ht[0] * x + Ht[1] * y + Ht[2]) / wt;
        const vt = (Ht[3] * x + Ht[4] * y + Ht[5]) / wt;
        if (ut < 2 || vt < 2 || ut >= sTo.width - 2 || vt >= sTo.height - 2) continue;

        sampleBilinear(sFrom.rgba, sFrom.width, sFrom.height, uf, vf, tmpA);
        sampleBilinear(sTo.rgba, sTo.width, sTo.height, ut, vt, tmpB);
        sumF[0] += tmpA[0];
        sumF[1] += tmpA[1];
        sumF[2] += tmpA[2];
        sumT[0] += tmpB[0];
        sumT[1] += tmpB[1];
        sumT[2] += tmpB[2];
        count++;
      }
    }
    if (count < 24) return [1, 1, 1];
    return [0, 1, 2].map((ch) => {
      const ratio = sumF[ch] > 1e-3 ? sumT[ch] / sumF[ch] : 1;
      return clamp(ratio, 0.55, 1.85);
    });
  };

  for (let i = refIdx - 1; i >= 0; i--) {
    const rel = pairGain(i, i + 1);
    gains[i] = [
      clamp(rel[0] * gains[i + 1][0], 0.55, 1.85),
      clamp(rel[1] * gains[i + 1][1], 0.55, 1.85),
      clamp(rel[2] * gains[i + 1][2], 0.55, 1.85),
    ];
  }
  for (let i = refIdx + 1; i < n; i++) {
    const rel = pairGain(i, i - 1);
    gains[i] = [
      clamp(rel[0] * gains[i - 1][0], 0.55, 1.85),
      clamp(rel[1] * gains[i - 1][1], 0.55, 1.85),
      clamp(rel[2] * gains[i - 1][2], 0.55, 1.85),
    ];
  }
  return gains;
}

function diffHeatmapColor(normDiff, out) {
  // Perceptual indigo -> cyan -> amber -> crimson ramp (no raw hex)
  const t = clamp(normDiff, 0, 1);
  if (t < 0.33) {
    const k = t / 0.33;
    out[0] = 35 + k * 5;
    out[1] = 48 + k * 140;
    out[2] = 175 + k * 45;
  } else if (t < 0.66) {
    const k = (t - 0.33) / 0.33;
    out[0] = 40 + k * 205;
    out[1] = 188 + k * 10;
    out[2] = 220 - k * 165;
  } else {
    const k = (t - 0.66) / 0.34;
    out[0] = 245 - k * 25;
    out[1] = 198 - k * 150;
    out[2] = 55 - k * 15;
  }
}

/**
 * Composite warped shots into an output RGBA panorama buffer with optional
 * chunked yielding so the browser main thread stays responsive (INP < 50ms).
 * Supports all 4 seam modes: "feather", "wipe", "diff", "mesh".
 */
export async function compositePanoramaBuffers(
  shotsData,
  layout,
  {
    seamMode = "feather",
    featherSoftness = DEFAULT_SETTINGS.featherSoftness,
    wipeRatio = DEFAULT_SETTINGS.wipeRatio,
    gainCompensation = true,
    yieldFn = null,
    yieldEveryRows = 48,
  } = {},
) {
  const { outWidth, outHeight, canvasToShot, shotCentersCanvas, axis } = layout;
  const n = shotsData.length;
  const rgba = new Uint8ClampedArray(outWidth * outHeight * 4);
  const validMask = new Uint8Array(outWidth * outHeight);
  const gains = gainCompensation
    ? estimateOverlapGainFactors(shotsData, layout)
    : Array.from({ length: n }, () => [1, 1, 1]);

  // Feather exponent controls sharpness of distance-to-border transition
  const featherPow = 0.75 + clamp(featherSoftness, 0.1, 1.0) * 2.1;
  // Compute wipe boundaries between adjacent shot centers
  const seamLines = [];
  for (let i = 0; i < n - 1; i++) {
    const c0 = axis === "horizontal" ? shotCentersCanvas[i][0] : shotCentersCanvas[i][1];
    const c1 = axis === "horizontal" ? shotCentersCanvas[i + 1][0] : shotCentersCanvas[i + 1][1];
    const lo = Math.min(c0, c1);
    const hi = Math.max(c0, c1);
    seamLines.push(lo + (hi - lo) * clamp(wipeRatio, 0.05, 0.95));
  }

  const sample = new Float64Array(3);
  const heat = new Float64Array(3);
  const hitR = new Float64Array(n);
  const hitG = new Float64Array(n);
  const hitB = new Float64Array(n);
  const hitW = new Float64Array(n);
  const hitIdx = new Int32Array(n);

  let overlapPixels = 0;
  let totalOverlapDiff = 0;
  let validPixels = 0;

  for (let y = 0; y < outHeight; y++) {
    if (yieldFn && y > 0 && y % yieldEveryRows === 0) {
      await yieldFn();
    }
    const rowOff = y * outWidth;
    for (let x = 0; x < outWidth; x++) {
      let hitCount = 0;
      for (let i = 0; i < n; i++) {
        const H = canvasToShot[i];
        const w = H[6] * x + H[7] * y + H[8];
        if (w <= 1e-6) continue;
        const u = (H[0] * x + H[1] * y + H[2]) / w;
        const v = (H[3] * x + H[4] * y + H[5]) / w;
        const sw = shotsData[i].width;
        const sh = shotsData[i].height;
        if (u < 0 || v < 0 || u >= sw - 1 || v >= sh - 1) continue;

        sampleBilinear(shotsData[i].rgba, sw, sh, u, v, sample);
        const g = gains[i];
        hitR[hitCount] = clamp(sample[0] * g[0], 0, 255);
        hitG[hitCount] = clamp(sample[1] * g[1], 0, 255);
        hitB[hitCount] = clamp(sample[2] * g[2], 0, 255);

        const distEdge = Math.min(u + 1, sw - u, v + 1, sh - v);
        const normEdge = distEdge / (Math.min(sw, sh) * 0.5);
        hitW[hitCount] = Math.pow(Math.max(1e-4, normEdge), featherPow);
        hitIdx[hitCount] = i;
        hitCount++;
      }

      if (hitCount === 0) continue;
      validPixels++;
      validMask[rowOff + x] = 1;
      const outOff = (rowOff + x) * 4;

      if (hitCount === 1) {
        if (seamMode === "diff") {
          const lum = 0.2126 * hitR[0] + 0.7152 * hitG[0] + 0.0722 * hitB[0];
          rgba[outOff] = lum * 0.48;
          rgba[outOff + 1] = lum * 0.48;
          rgba[outOff + 2] = lum * 0.52;
          rgba[outOff + 3] = 255;
        } else {
          rgba[outOff] = hitR[0];
          rgba[outOff + 1] = hitG[0];
          rgba[outOff + 2] = hitB[0];
          rgba[outOff + 3] = 255;
        }
        continue;
      }

      // Compute overlap RGB difference metric across all modes for telemetry
      let pairDiffSum = 0;
      let pairCount = 0;
      for (let a = 0; a < hitCount; a++) {
        for (let b = a + 1; b < hitCount; b++) {
          pairDiffSum +=
            (Math.abs(hitR[a] - hitR[b]) +
              Math.abs(hitG[a] - hitG[b]) +
              Math.abs(hitB[a] - hitB[b])) /
            3;
          pairCount++;
        }
      }
      const pxDiff = pairCount ? pairDiffSum / pairCount : 0;
      overlapPixels++;
      totalOverlapDiff += pxDiff;

      if (seamMode === "diff") {
        diffHeatmapColor(pxDiff / 70, heat);
        rgba[outOff] = heat[0];
        rgba[outOff + 1] = heat[1];
        rgba[outOff + 2] = heat[2];
        rgba[outOff + 3] = 255;
      } else if (seamMode === "wipe") {
        // Pick shot according to crisp movable seam cut along panorama axis
        const coord = axis === "horizontal" ? x : y;
        let chosen = 0;
        for (let k = 0; k < hitCount; k++) {
          const idx = hitIdx[k];
          if (idx === 0) {
            chosen = k;
          } else {
            const cut = seamLines[idx - 1];
            const prevC = axis === "horizontal" ? shotCentersCanvas[idx - 1][0] : shotCentersCanvas[idx - 1][1];
            const curC = axis === "horizontal" ? shotCentersCanvas[idx][0] : shotCentersCanvas[idx][1];
            const forward = curC >= prevC;
            if ((forward && coord >= cut) || (!forward && coord <= cut)) {
              chosen = k;
            }
          }
        }
        rgba[outOff] = hitR[chosen];
        rgba[outOff + 1] = hitG[chosen];
        rgba[outOff + 2] = hitB[chosen];
        rgba[outOff + 3] = 255;
      } else {
        // "feather" and "mesh" base: smooth edge-distance weighted blend
        let wSum = 0;
        let rSum = 0;
        let gSum = 0;
        let bSum = 0;
        for (let k = 0; k < hitCount; k++) {
          const w = hitW[k];
          wSum += w;
          rSum += hitR[k] * w;
          gSum += hitG[k] * w;
          bSum += hitB[k] * w;
        }
        rgba[outOff] = rSum / wSum;
        rgba[outOff + 1] = gSum / wSum;
        rgba[outOff + 2] = bSum / wSum;
        rgba[outOff + 3] = 255;
      }
    }
  }

  const innerCrop = computeInnerCropRect(validMask, outWidth, outHeight);
  return {
    rgba,
    width: outWidth,
    height: outHeight,
    validMask,
    innerCrop,
    gains,
    seamLines,
    stats: {
      validPixels,
      overlapPixels,
      overlapRatio: validPixels > 0 ? Number((overlapPixels / validPixels).toFixed(3)) : 0,
      meanOverlapDiffRgb: overlapPixels > 0 ? Number((totalOverlapDiff / overlapPixels).toFixed(2)) : 0,
    },
  };
}

/**
 * Build projective warp mesh polylines for Overlay Mesh mode (4x4 grid per shot
 * transformed via shotToCanvas homography).
 */
export function buildWarpedMeshOverlayData(shotSizes, layout, gridDivs = 4) {
  if (!layout?.ok) return [];
  const meshes = [];
  for (let i = 0; i < shotSizes.length; i++) {
    const { width, height } = shotSizes[i];
    const H = layout.shotToCanvas[i];
    const lines = [];
    for (let g = 0; g <= gridDivs; g++) {
      const t = g / gridDivs;
      const hLine = [];
      const vLine = [];
      for (let s = 0; s <= 12; s++) {
        const u = s / 12;
        hLine.push(applyHomography(H, [u * width, t * height]));
        vLine.push(applyHomography(H, [t * width, u * height]));
      }
      lines.push(hLine, vLine);
    }
    meshes.push({
      shotIndex: i,
      isRef: i === layout.refIdx,
      quad: layout.shotQuadsCanvas[i],
      center: layout.shotCentersCanvas[i],
      lines,
    });
  }
  return meshes;
}

// ── OWASP Formula Neutralization & Homography Export JSON ────────────────────

export function sanitizeReportText(value) {
  const s = String(value ?? "");
  if (/^[=+\-@\t\r]/.test(s)) return `'${s}`;
  return s;
}

export function formatMatrix3x3Rows(H) {
  if (!H || H.length !== 9) return null;
  return [
    [Number(H[0].toFixed(6)), Number(H[1].toFixed(6)), Number(H[2].toFixed(4))],
    [Number(H[3].toFixed(6)), Number(H[4].toFixed(6)), Number(H[5].toFixed(4))],
    [Number(H[6].toFixed(8)), Number(H[7].toFixed(8)), Number(H[8].toFixed(6))],
  ];
}

export function buildHomographyExportJson({
  presetId,
  presetLabel,
  shotCount,
  shotLabels,
  shotSizes,
  settings,
  pairResults,
  layout,
  compositeStats,
  iatReport,
  timingsMs,
}) {
  const payload = {
    schema: "webai.pano-stitch-homography.v1",
    generatedAt: new Date().toISOString(),
    source: {
      presetId: sanitizeReportText(presetId || "custom-upload"),
      label: sanitizeReportText(presetLabel || "Custom Multi-Shot Panorama"),
      shotCount,
    },
    models: {
      stage1Matcher: {
        id: ALIKED_MODEL_ID,
        runtime: ALIKED_RUNTIME,
        dtype: ALIKED_DTYPE,
        sizeMB: ALIKED_SIZE_MB,
        license: "BSD-3-Clause (ALIKED) / Apache-2.0 (LightGlue)",
      },
      stage2Exposure: {
        id: IAT_MODEL_ID,
        runtime: IAT_RUNTIME,
        dtype: IAT_DTYPE,
        sizeMB: IAT_SIZE_MB,
        license: "Apache-2.0",
        enabled: Boolean(settings?.iatExposureMatch),
      },
    },
    settings: {
      minConfidence: Number(settings?.minConfidence ?? DEFAULT_SETTINGS.minConfidence),
      ransacThreshPx: Number(settings?.ransacThreshPx ?? DEFAULT_SETTINGS.ransacThreshPx),
      seamMode: sanitizeReportText(settings?.seamMode || "feather"),
      featherSoftness: Number(settings?.featherSoftness ?? DEFAULT_SETTINGS.featherSoftness),
      wipeRatio: Number(settings?.wipeRatio ?? DEFAULT_SETTINGS.wipeRatio),
      gainCompensation: Boolean(settings?.gainCompensation),
      cropInnerRect: Boolean(settings?.cropInnerRect),
    },
    panorama: layout?.ok
      ? {
          referenceShotIndex: layout.refIdx,
          axis: layout.axis,
          outputSizePx: [layout.outWidth, layout.outHeight],
          unscaledSizePx: [layout.rawWidth, layout.rawHeight],
          overlapRatio: compositeStats?.overlapRatio ?? null,
          meanOverlapDiffRgb: compositeStats?.meanOverlapDiffRgb ?? null,
          shotsToReference: layout.toRef.map((H, idx) => ({
            shotIndex: idx,
            label: sanitizeReportText(shotLabels?.[idx] || `Shot ${idx + 1}`),
            sizePx: shotSizes?.[idx] ? [shotSizes[idx].width, shotSizes[idx].height] : null,
            isReference: idx === layout.refIdx,
            matrix3x3: formatMatrix3x3Rows(H),
            decomposition: decomposeHomography(H),
          })),
        }
      : null,
    pairs: (pairResults || []).map((pr, idx) => ({
      pairIndex: idx,
      fromShot: idx,
      toShot: idx + 1,
      rawMatches: pr.rawCount ?? 0,
      filteredMatches: pr.filteredCount ?? 0,
      inliers: pr.inlierCount ?? 0,
      outliers: pr.outlierCount ?? 0,
      inlierRatio: Number((pr.inlierRatio ?? 0).toFixed(4)),
      rmsReprojErrorPx: pr.rmsPx,
      medianConfidence: pr.medianScore,
      homographyToNext: formatMatrix3x3Rows(pr.H),
    })),
    iatExposureLeveling: iatReport || { enabled: false, enhancedShots: [] },
    timingsMs: timingsMs || {},
  };
  return JSON.stringify(payload, null, 2);
}
