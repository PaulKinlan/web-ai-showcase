// PixelSprite Canvas v2 Dedicated Web Worker (ihor-umanets/pixelsprite-canvas-v2).
//
// Runs the 39.1M-parameter 12-layer autoregressive CanvasGPT2 transformer strictly off the main
// thread using onnxruntime-web 1.21.0 CPU WASM:
//   - Downloads & caches the 5 exact HF artifacts via ../../lib/model-store.mjs OPFS atomic store
//     (with Cache Storage read-through fallback in private browsing; zero double-storage).
//   - Expands external float16 weights (onnx/decoder.f16, 76.64 MB) -> float32 ("decoder.data")
//     in ~30 ms via a 65536-entry LUT before InferenceSession.create().
//   - Runs KV-cached next-pixel generation for 16x16, 24x24 (windowed in 32x32), and 32x32 sprites
//     with split shape/colour Classifier-Free Guidance (gShape, gColour) or exact-outline silhouette
//     auto-colorization, streaming live row updates to the UI and tracking NaN integrity.
//
// Weights license: CC BY-NC 4.0 (© 2026 Ihor Umanets).
// Inference algorithm adapted from umanets/pixelsprite (Apache-2.0).

import { fetchCachedModel } from "../../lib/model-store.mjs";
import {
  PIXELSPRITE_DTYPE,
  PIXELSPRITE_MODEL_ID,
  PIXELSPRITE_SIZE_MB,
  PIXELSPRITE_URLS,
} from "./sprite-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const LEGACY_CACHE = "pixelsprite-canvas-v2-onnx-cache";
const EXTERNAL_DATA_NAME = "decoder.data";

let ort = null;
let session = null;
let modelMeta = null;
let tables = null;
let paletteFlat = null;
let storageSource = "opfs";
let loadPromise = null;

let loadEpoch = 0;
let disposeEpoch = 0;
let activeCancelSeq = 0;
let opQueue = Promise.resolve();

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

function makeCancelledError(message = "Operation cancelled") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError("Operation cancelled by dispose/reload epoch");
  }
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

async function importWithRetry(url, attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i++) {
    try {
      return await import(url);
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) await new Promise((r) => setTimeout(r, 700 * (i + 1)));
    }
  }
  throw lastErr;
}

// ── Float16 -> Float32 Weight Expansion LUT ──────────────────────────────────

let HALF_LUT = null;
export function halfToFloatBytes(bytes) {
  if (!HALF_LUT) {
    HALF_LUT = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const sign = h & 0x8000 ? -1 : 1;
      const exp = (h >> 10) & 31;
      const frac = h & 1023;
      if (exp === 0) HALF_LUT[h] = sign * frac * Math.pow(2, -24);
      else if (exp === 31) HALF_LUT[h] = frac ? Number.NaN : sign * Number.POSITIVE_INFINITY;
      else HALF_LUT[h] = sign * (1 + frac / 1024) * Math.pow(2, exp - 15);
    }
  }
  const aligned = bytes.byteOffset % 2 === 0 ? bytes : bytes.slice();
  const u16 = new Uint16Array(aligned.buffer, aligned.byteOffset, aligned.byteLength >> 1);
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) out[i] = HALF_LUT[u16[i]];
  return new Uint8Array(out.buffer);
}

// ── Deterministic PRNG, Split-CFG Guidance & Silhouette Edge Flags ───────────

function makeRng(seed) {
  let a = (Number(seed) >>> 0) ^ 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function logSumExp(arr, off, len) {
  let maxVal = -Infinity;
  for (let i = 0; i < len; i++) {
    const v = arr[off + i];
    if (v > maxVal) maxVal = v;
  }
  let sum = 0;
  for (let i = 0; i < len; i++) sum += Math.exp(arr[off + i] - maxVal);
  return maxVal + Math.log(sum);
}

function emptyLogOdds(logits, off, vocabSize, emptyIdx) {
  const lp = logits[off + emptyIdx] - logSumExp(logits, off, vocabSize);
  return lp - Math.log1p(-Math.min(Math.exp(lp), 1 - 1e-6));
}

function computeGuidedPixelDist(
  logits,
  offCond,
  offUncond,
  nColors,
  gShape,
  gColour,
  temperature,
  topP,
  colBuf,
  orderBuf,
) {
  const vocabSize = nColors + 1;
  const emptyIdx = nColors;
  let shapeScore;
  if (offUncond >= 0) {
    const sc = emptyLogOdds(logits, offCond, vocabSize, emptyIdx);
    const su = emptyLogOdds(logits, offUncond, vocabSize, emptyIdx);
    shapeScore = su + gShape * (sc - su);
    const lsC = logSumExp(logits, offCond, nColors);
    const lsU = logSumExp(logits, offUncond, nColors);
    for (let j = 0; j < nColors; j++) {
      const u = logits[offUncond + j] - lsU;
      colBuf[j] = u + gColour * (logits[offCond + j] - lsC - u);
    }
  } else {
    shapeScore = emptyLogOdds(logits, offCond, vocabSize, emptyIdx);
    for (let j = 0; j < nColors; j++) colBuf[j] = logits[offCond + j];
  }

  const invTemp = 1 / Math.max(temperature, 1e-6);
  let maxVal = -Infinity;
  for (let j = 0; j < nColors; j++) {
    colBuf[j] *= invTemp;
    if (colBuf[j] > maxVal) maxVal = colBuf[j];
  }
  let sum = 0;
  for (let j = 0; j < nColors; j++) {
    colBuf[j] = Math.exp(colBuf[j] - maxVal);
    sum += colBuf[j];
  }
  for (let j = 0; j < nColors; j++) colBuf[j] /= sum;

  if (topP < 1 && orderBuf) {
    for (let j = 0; j < nColors; j++) orderBuf[j] = j;
    orderBuf.sort((a, b) => colBuf[b] - colBuf[a]);
    let cum = 0;
    let kept = 0;
    for (let r = 0; r < nColors; r++) {
      const idx = orderBuf[r];
      if (cum < topP) {
        cum += colBuf[idx];
        kept += colBuf[idx];
      } else {
        colBuf[idx] = 0;
      }
    }
    if (kept > 0) {
      for (let j = 0; j < nColors; j++) colBuf[j] /= kept;
    }
  }

  return 1 / (1 + Math.exp(-shapeScore));
}

function sampleCategorical(probs, len, u) {
  let acc = 0;
  for (let j = 0; j < len; j++) {
    acc += probs[j];
    if (u < acc) return j;
  }
  for (let j = len - 1; j >= 0; j--) {
    if (probs[j] > 0) return j;
  }
  return 0;
}

function buildEdgeFlags(mask, S) {
  const e = new Int8Array(S * S);
  if (!mask) return e.fill(3);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const p = y * S + x;
      if (!mask[p]) {
        e[p] = 2;
        continue;
      }
      const inner =
        y > 0 &&
        mask[p - S] &&
        y < S - 1 &&
        mask[p + S] &&
        x > 0 &&
        mask[p - 1] &&
        x < S - 1 &&
        mask[p + 1];
      e[p] = inner ? 0 : 1;
    }
  }
  return e;
}

// ── Embedding Table Construction ─────────────────────────────────────────────

function addTableRow(dst, offset, name, rowIndex) {
  const d = modelMeta.d_model;
  const tbl = tables[name];
  const srcOff = rowIndex * d;
  for (let j = 0; j < d; j++) dst[offset + j] += tbl[srcOff + j];
}

function buildConditionVector(textVec) {
  if (!textVec) return tables.null_cond.slice();
  const d = modelMeta.d_model;
  const W = tables["cond_proj.weight"];
  const b = tables["cond_proj.bias"];
  const textDim = modelMeta.tables["cond_proj.weight"].shape[1];
  const out = new Float32Array(d);
  for (let o = 0; o < d; o++) {
    let sum = b[o];
    const rowOff = o * textDim;
    for (let i = 0; i < textDim; i++) sum += W[rowOff + i] * textVec[i];
    out[o] = sum;
  }
  return out;
}

function writePrefixTokens(dst, offset, condVec, S, mask) {
  const d = modelMeta.d_model;
  const k = modelMeta.kinds;
  const maxSize = modelMeta.max_size;
  let o = offset;

  dst.set(condVec, o);
  addTableRow(dst, o, "kind", k.text);
  o += d;

  dst.fill(0, o, o + d);
  addTableRow(dst, o, "size_emb", modelMeta.sizes.indexOf(S));
  addTableRow(dst, o, "kind", k.size);

  const W = tables["mask_proj.weight"];
  const bias = tables["mask_proj.bias"];
  for (let r = 0; r < S; r++) {
    o += d;
    dst.set(bias, o);
    addTableRow(dst, o, "row", r);
    addTableRow(dst, o, "kind", mask ? k.row_known : k.row_unknown);
    if (mask) {
      for (let c = 0; c < S; c++) {
        if (mask[r * S + c]) {
          for (let j = 0; j < d; j++) dst[o + j] += W[j * maxSize + c];
        }
      }
    }
  }
}

function writePixelToken(dst, offset, prevToken, row, col, edgeFlag) {
  dst.fill(0, offset, offset + modelMeta.d_model);
  addTableRow(dst, offset, "tok", prevToken);
  addTableRow(dst, offset, "row", row);
  addTableRow(dst, offset, "col", col);
  addTableRow(dst, offset, "edge", edgeFlag);
  addTableRow(dst, offset, "kind", modelMeta.kinds.pixel);
}

function indicesToRgba(indices, S, offset, outSize) {
  const rgba = new Uint8ClampedArray(outSize * outSize * 4);
  for (let y = 0; y < outSize; y++) {
    for (let x = 0; x < outSize; x++) {
      const k = indices[(y + offset) * S + (x + offset)];
      if (k < 0) continue;
      const dst = (y * outSize + x) * 4;
      rgba[dst] = paletteFlat[3 * k];
      rgba[dst + 1] = paletteFlat[3 * k + 1];
      rgba[dst + 2] = paletteFlat[3 * k + 2];
      rgba[dst + 3] = 255;
    }
  }
  return rgba;
}

// ── Session Lifecycle (OPFS + Cache Storage Read-Through, Zero Double-Storage) ──

async function releaseSession() {
  const prev = session;
  session = null;
  modelMeta = null;
  tables = null;
  paletteFlat = null;
  if (prev) {
    try {
      await prev.release?.();
    } catch {
      // Ignore ORT disposal errors.
    }
  }
}

async function fetchArtifact(url, fileLabel, myLoadEpoch, myDisposeEpoch) {
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  let lastReport = 0;
  const res = await fetchCachedModel(url, {
    legacyCacheName: LEGACY_CACHE,
    fileLabel,
    onProgress: (ev) => {
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
      const now = performance.now();
      if (ev.status === "progress" && ev.progress < 100 && now - lastReport < 80) return;
      lastReport = now;
      post({
        type: "progress",
        p: {
          status: ev.status,
          name: PIXELSPRITE_MODEL_ID,
          file: fileLabel,
          loaded: ev.loaded,
          total: ev.total,
          progress: ev.progress,
        },
      });
    },
  });
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  return res;
}

async function ensureLoaded(reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (session && modelMeta && tables && paletteFlat) {
    return {
      device: "wasm",
      dtype: PIXELSPRITE_DTYPE,
      sizeMB: PIXELSPRITE_SIZE_MB,
      storageSource,
      paletteCount: modelMeta.n_colors,
    };
  }
  if (loadPromise) return loadPromise;

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const t0 = performance.now();
    if (!ort) {
      ort = await importWithRetry(ORT_URL);
      ort.env.wasm.wasmPaths = ORT_WASM;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
    }
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const embJsonRes = await fetchArtifact(
      PIXELSPRITE_URLS.embJson,
      "onnx/embeddings.json",
      myLoadEpoch,
      myDisposeEpoch,
    );
    const paletteRes = await fetchArtifact(
      PIXELSPRITE_URLS.palette,
      "palette.json",
      myLoadEpoch,
      myDisposeEpoch,
    );
    const embBinRes = await fetchArtifact(
      PIXELSPRITE_URLS.embBin,
      "onnx/embeddings.bin",
      myLoadEpoch,
      myDisposeEpoch,
    );
    const decoderRes = await fetchArtifact(
      PIXELSPRITE_URLS.decoder,
      "onnx/decoder.onnx",
      myLoadEpoch,
      myDisposeEpoch,
    );
    const weightsRes = await fetchArtifact(
      PIXELSPRITE_URLS.weights,
      "onnx/decoder.f16",
      myLoadEpoch,
      myDisposeEpoch,
    );

    const info = JSON.parse(new TextDecoder().decode(embJsonRes.bytes));
    const pal = JSON.parse(new TextDecoder().decode(paletteRes.bytes));
    const f32Weights = halfToFloatBytes(weightsRes.bytes);
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const created = await ort.InferenceSession.create(decoderRes.bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
      externalData: [{ path: EXTERNAL_DATA_NAME, data: f32Weights }],
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await created.release?.();
      } catch {
        // Ignore.
      }
      throw makeCancelledError();
    }

    const alignedBuf = embBinRes.bytes.slice().buffer;
    const builtTables = {};
    for (const [name, desc] of Object.entries(info.tables)) {
      const count = desc.shape.reduce((a, b) => a * b, 1);
      builtTables[name] = new Float32Array(alignedBuf, desc.offset, count);
    }

    session = created;
    modelMeta = info;
    tables = builtTables;
    paletteFlat = Uint8Array.from(pal.colors.flat());
    storageSource =
      weightsRes.source === "opfs" || weightsRes.source === "network-opfs" ? "OPFS" : "Cache";

    const loadMs = Math.round(performance.now() - t0);
    return {
      device: "wasm",
      dtype: PIXELSPRITE_DTYPE,
      sizeMB: PIXELSPRITE_SIZE_MB,
      storageSource,
      loadMs,
      paletteCount: info.n_colors,
    };
  })();

  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

// ── Autoregressive Pixel-by-Pixel Generation with Live Row Streaming ─────────

async function generateOneSprite(
  {
    id,
    slotIndex = 0,
    size = 16,
    seed = 7,
    textVector = null,
    mask = null,
    gShape = 1.0,
    gColour = 2.0,
    temperature = 1.0,
    topP = 1.0,
    fastSinglePass = false,
  },
  myLoadEpoch,
  myDisposeEpoch,
  myCancelSeq,
) {
  const outSize = size === 24 || size === 32 ? size : 16;
  const S = outSize === 24 ? 32 : outSize;
  const offset = (S - outSize) >> 1;
  const n = S * S;

  let fullMask = null;
  if (mask && mask.length === outSize * outSize) {
    fullMask = new Uint8Array(n);
    for (let y = 0; y < outSize; y++) {
      for (let x = 0; x < outSize; x++) {
        fullMask[(y + offset) * S + (x + offset)] = mask[y * outSize + x] ? 1 : 0;
      }
    }
  }

  const win = new Uint8Array(n);
  for (let y = offset; y < offset + outSize; y++) {
    for (let x = offset; x < offset + outSize; x++) win[y * S + x] = 1;
  }

  const textArr = textVector ? new Float32Array(textVector) : null;
  const useCfg = Boolean(textArr) && !fastSinglePass && !(gShape === 1 && gColour === 1);
  const B = useCfg ? 2 : 1;
  const condRows = useCfg
    ? [buildConditionVector(textArr), buildConditionVector(null)]
    : [buildConditionVector(textArr)];

  const d = modelMeta.d_model;
  const K = modelMeta.n_colors;
  const E = modelMeta.empty;
  const BOS = modelMeta.bos;
  const L = modelMeta.n_layers;
  const H = modelMeta.n_heads;
  const hd = d / H;

  const edge = buildEdgeFlags(fullMask, S);
  const T0 = 2 + S + 1;
  const x0 = new Float32Array(B * T0 * d);
  for (let j = 0; j < B; j++) {
    writePrefixTokens(x0, j * T0 * d, condRows[j], S, fullMask);
    writePixelToken(x0, (j * T0 + T0 - 1) * d, BOS, 0, 0, edge[0]);
  }

  const zeroBuf = new Float32Array(0);
  let cache = [];
  for (let i = 0; i < 2 * L; i++) {
    cache.push(new ort.Tensor("float32", zeroBuf, [B, H, 0, hd]));
  }

  const runStep = async (xData, T) => {
    const feeds = { x: new ort.Tensor("float32", xData, [B, T, d]) };
    for (let i = 0; i < L; i++) {
      feeds[`past_k_${i}`] = cache[2 * i];
      feeds[`past_v_${i}`] = cache[2 * i + 1];
    }
    const out = await session.run(feeds);
    const nextCache = [];
    for (let i = 0; i < L; i++) {
      nextCache.push(out[`present_k_${i}`], out[`present_v_${i}`]);
    }
    const logitsData = out.logits.data;
    return { logits: logitsData, cache: nextCache };
  };

  let nanCount = 0;
  const auditFinite = (arr) => {
    for (let i = 0; i < arr.length; i++) {
      if (!Number.isFinite(arr[i])) nanCount += 1;
    }
  };

  const t0 = performance.now();
  let stepRes = await runStep(x0, T0);
  let logits = stepRes.logits;
  cache = stepRes.cache;
  auditFinite(logits);

  const rng = makeRng(seed);
  const outIdx = new Int16Array(n).fill(-1);
  const colBuf = new Float64Array(K);
  const orderBuf = topP < 1 ? new Int32Array(K) : null;
  const x1 = new Float32Array(B * d);
  let lastRowReported = -1;

  for (let t = 0; t < n; t++) {
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    if (myCancelSeq !== activeCancelSeq) {
      throw makeCancelledError("Generation cancelled");
    }

    const forceEmpty = !win[t] || (fullMask && !fullMask[t]);
    const forceFill = fullMask && fullMask[t];
    let pEmpty = 0;
    if (forceEmpty) {
      pEmpty = 1;
    } else {
      pEmpty = computeGuidedPixelDist(
        logits,
        0,
        useCfg ? K + 1 : -1,
        K,
        gShape,
        gColour,
        temperature,
        topP,
        colBuf,
        orderBuf,
      );
      if (forceFill) pEmpty = 0;
    }

    const tok = rng() < pEmpty ? E : sampleCategorical(colBuf, K, rng());
    outIdx[t] = tok === E ? -1 : tok;

    const curRow = (t / S) | 0;
    const curCol = t % S;
    if (
      curCol === S - 1 &&
      curRow >= offset &&
      curRow < offset + outSize &&
      curRow !== lastRowReported
    ) {
      lastRowReported = curRow;
      const previewRgba = indicesToRgba(outIdx, S, offset, outSize);
      post(
        {
          type: "pixelProgress",
          id,
          slotIndex,
          row: curRow - offset + 1,
          totalRows: outSize,
          size: outSize,
          rgba: previewRgba,
        },
        [previewRgba.buffer],
      );
    }

    if (t + 1 === n) break;
    const nextRow = ((t + 1) / S) | 0;
    const nextCol = (t + 1) % S;
    for (let j = 0; j < B; j++) {
      writePixelToken(x1, j * d, tok, nextRow, nextCol, edge[t + 1]);
    }
    stepRes = await runStep(x1, 1);
    logits = stepRes.logits;
    cache = stepRes.cache;
    auditFinite(logits);
  }

  const ms = Math.round(performance.now() - t0);
  const rgba = indicesToRgba(outIdx, S, offset, outSize);
  let maskViolations = 0;
  if (fullMask) {
    for (let i = 0; i < n; i++) {
      if ((fullMask[i] ? 1 : 0) !== (outIdx[i] >= 0 ? 1 : 0)) maskViolations += 1;
    }
  }
  return {
    rgba,
    size: outSize,
    seed,
    ms,
    nanCount,
    maskViolations,
    batchRows: B,
  };
}

async function runGenerate(data, reqDisposeEpoch) {
  const { id, variants = 1, seed = 7 } = data;
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!session) await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  const myCancelSeq = activeCancelSeq;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const count = Math.max(1, Math.min(4, Math.round(Number(variants) || 1)));
  const sprites = [];
  const transfer = [];
  let totalMs = 0;
  let totalNan = 0;
  let totalMaskViolations = 0;

  for (let i = 0; i < count; i++) {
    const res = await generateOneSprite(
      {
        ...data,
        slotIndex: i,
        seed: (Number(seed) || 0) + i * 17,
      },
      myLoadEpoch,
      reqDisposeEpoch,
      myCancelSeq,
    );
    sprites.push({
      rgba: res.rgba,
      size: res.size,
      seed: res.seed,
      ms: res.ms,
      batchRows: res.batchRows,
    });
    transfer.push(res.rgba.buffer);
    totalMs += res.ms;
    totalNan += res.nanCount;
    totalMaskViolations += res.maskViolations;
  }

  post(
    {
      type: "result",
      id,
      sprites,
      ms: totalMs,
      nanCount: totalNan,
      maskViolations: totalMaskViolations,
      device: "wasm",
      dtype: PIXELSPRITE_DTYPE,
      storageSource,
    },
    transfer,
  );
}

if (typeof self !== "undefined" && typeof self.addEventListener === "function") {
  self.addEventListener("message", async (e) => {
    const data = e.data || {};
    const { type, id = null } = data;
    try {
      if (type === "cancel") {
        activeCancelSeq += 1;
        return;
      }
      if (type === "dispose") {
        disposeEpoch += 1;
        loadEpoch += 1;
        activeCancelSeq += 1;
        loadPromise = null;
        await enqueueOp(() => releaseSession());
        post({ type: "disposed", id });
        return;
      }
      if (type === "load") {
        const reqDisposeEpoch = disposeEpoch;
        const info = await enqueueOp(() => ensureLoaded(reqDisposeEpoch));
        if (reqDisposeEpoch === disposeEpoch) {
          post({ type: "ready", ...info });
        }
        return;
      }
      if (type === "generate") {
        const reqDisposeEpoch = disposeEpoch;
        await enqueueOp(() => runGenerate(data, reqDisposeEpoch));
      }
    } catch (err) {
      if (err?.cancelledByEpoch) {
        if (type === "generate") {
          post({ type: "cancelled", id });
        }
        return;
      }
      post({ type: "error", id, message: String(err?.message ?? err) });
    }
  });
}
