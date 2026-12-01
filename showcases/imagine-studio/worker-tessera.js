// Imagine Studio Stage 1A Worker — Tessera-small ONNX (16x16 Masked-Diffusion Pixel Emoji).
//
// Model:   cfahlgren1/tessera-small-onnx (rev aff5ff7803c772dda5cd9886e503f7b98442822f)
//          clip_text_w8.onnx (64.06 MB) + tessera_w8.onnx (50.83 MB) + tokenizer.json (2.22 MB)
//          + palette.json + selftest.json = 117.13 MB int8 total.
// License: Model weights © Jagrat Patel (TheJagStudio), CC BY-NC 4.0 (non-commercial with attribution);
//          CLIP ViT-B/32 text encoder MIT.
// Runtime: ONNX Runtime Web 1.21.0 — tries Apple/Desktop WebGPU first, validates accuracy against
//          official selftest.json (agreement >= 0.80, top-logit error <= 0.50, 0 NaN), and falls back
//          cleanly to CPU WASM when WebGPU is absent or fails self-test.
// Storage: Atomic OPFS streaming SHA-256 cache via ../../lib/model-store.mjs (Cache Storage fallback).

import { fetchCachedModel } from "../../lib/model-store.mjs";
import {
  clamp,
  ClipTokenizer,
  mulberry32,
  TESSERA_BASE_URL,
  TESSERA_DTYPE,
  TESSERA_FILES,
  TESSERA_GRID,
  TESSERA_MASK_TOKEN,
  TESSERA_MODEL_ID,
  TESSERA_PALETTE_SIZE,
  TESSERA_PIXELS,
  TESSERA_SIZE_MB,
  TESSERA_TEXT_DIM,
  TESSERA_TEXT_LEN,
  tesseraTokensToRgba,
} from "./imagine-core.mjs";

const ORT_WEBGPU_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.mjs";
const ORT_WASM_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM_DIR = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const LEGACY_CACHE = "tessera-small-onnx-cache";

let ort = null;
let ortKind = null;
let denSession = null;
let clipSession = null;
let tokenizer = null;
let paletteFlat = null;
let activeDevice = "wasm";
let selfTestSummary = null;
let storageSource = "OPFS";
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

async function hasWebGpuAdapter() {
  try {
    if (!globalThis.navigator?.gpu?.requestAdapter) return false;
    const adapter = await globalThis.navigator.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function loadOrtRuntime(preferWebGpu) {
  const want = preferWebGpu ? "webgpu" : "wasm";
  if (ort && ortKind === want) return ort;
  const mod = await importWithRetry(want === "webgpu" ? ORT_WEBGPU_URL : ORT_WASM_URL);
  mod.env.wasm.wasmPaths = ORT_WASM_DIR;
  mod.env.wasm.numThreads = 1;
  mod.env.wasm.proxy = false;
  mod.env.logLevel = "fatal";
  ort = mod;
  ortKind = want;
  return ort;
}

async function releaseSessions() {
  const prevDen = denSession;
  const prevClip = clipSession;
  denSession = null;
  clipSession = null;
  for (const s of [prevDen, prevClip]) {
    if (!s) continue;
    try {
      await s.release?.();
    } catch {
      // Ignore ORT cleanup errors.
    }
  }
}

async function fetchArtifact(filePath, myLoadEpoch, myDisposeEpoch) {
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  const url = `${TESSERA_BASE_URL}${filePath}`;
  let lastReport = 0;
  const res = await fetchCachedModel(url, {
    legacyCacheName: LEGACY_CACHE,
    fileLabel: filePath,
    onProgress: (ev) => {
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
      const now = performance.now();
      if (ev.status === "progress" && ev.progress < 100 && now - lastReport < 80) return;
      lastReport = now;
      post({
        type: "progress",
        p: {
          status: ev.status,
          name: TESSERA_MODEL_ID,
          file: filePath,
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

async function runSelfTest(ortMod, den, clip, ref) {
  const t0 = performance.now();
  const { Tensor } = ortMod;
  const text = await clip.run({
    input_ids: new Tensor("int64", BigInt64Array.from(ref.ids, BigInt), [1, TESSERA_TEXT_LEN]),
  });
  const out = await den.run({
    x: new Tensor("int64", new BigInt64Array(TESSERA_PIXELS).fill(BigInt(TESSERA_MASK_TOKEN)), [1, TESSERA_PIXELS]),
    text_states: text.last_hidden_state,
    text_pooled: text.pooler_output,
    mask_ratio: new Tensor("float32", new Float32Array([1]), [1]),
    sc_probs: new Tensor("float32", new Float32Array(TESSERA_PIXELS * TESSERA_PALETTE_SIZE), [
      1,
      TESSERA_PIXELS,
      TESSERA_PALETTE_SIZE,
    ]),
    drop_text: new Tensor("bool", new Uint8Array(1), [1]),
  });
  const logits = out.logits.data;
  let agree = 0;
  let topDiff = 0;
  let nanCount = 0;
  for (let i = 0; i < TESSERA_PIXELS; i++) {
    let best = 0;
    const base = i * TESSERA_PALETTE_SIZE;
    for (let j = 0; j < TESSERA_PALETTE_SIZE; j++) {
      const v = logits[base + j];
      if (!Number.isFinite(v)) {
        nanCount++;
        continue;
      }
      if (v > logits[base + best]) best = j;
    }
    if (best === ref.argmax[i]) agree++;
    topDiff += Math.abs(logits[base + best] - ref.top[i]);
  }
  const agreement = Number((agree / TESSERA_PIXELS).toFixed(4));
  const meanTopDiff = Number((topDiff / TESSERA_PIXELS).toFixed(4));
  const ms = Math.round(performance.now() - t0);
  const ok = nanCount === 0 && agreement >= 0.8 && meanTopDiff <= 0.5;
  return { ok, agreement, meanTopDiff, nanCount, ms };
}

async function ensureLoaded(reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (denSession && clipSession && tokenizer && paletteFlat) {
    return {
      device: activeDevice,
      dtype: TESSERA_DTYPE,
      sizeMB: TESSERA_SIZE_MB,
      storageSource,
      selfTest: selfTestSummary,
    };
  }
  if (loadPromise) return loadPromise;

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const t0 = performance.now();
    const canGpu = await hasWebGpuAdapter();
    const ortMod = await loadOrtRuntime(canGpu);
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const [tokRes, palRes, stRes, denRes, clipRes] = await Promise.all([
      fetchArtifact(TESSERA_FILES.tokenizer.path, myLoadEpoch, myDisposeEpoch),
      fetchArtifact(TESSERA_FILES.palette.path, myLoadEpoch, myDisposeEpoch),
      fetchArtifact(TESSERA_FILES.selftest.path, myLoadEpoch, myDisposeEpoch),
      fetchArtifact(TESSERA_FILES.denoiser.path, myLoadEpoch, myDisposeEpoch),
      fetchArtifact(TESSERA_FILES.clip.path, myLoadEpoch, myDisposeEpoch),
    ]);
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const td = new TextDecoder("utf-8");
    const tokJson = JSON.parse(td.decode(tokRes.bytes));
    const palJson = JSON.parse(td.decode(palRes.bytes));
    const stJson = JSON.parse(td.decode(stRes.bytes));

    const builtTokenizer = new ClipTokenizer(tokJson);
    const builtPalette = new Uint8ClampedArray(TESSERA_PALETTE_SIZE * 4);
    (palJson.palette_rgba || []).forEach((c, idx) => builtPalette.set(c, idx * 4));

    const createPair = async (ep, rt) => {
      const opts = {
        executionProviders: [ep],
        graphOptimizationLevel: "all",
        logSeverityLevel: 3,
        extra: { optimization: { disable_specified_optimizers: "ConstantFolding" } },
      };
      const den = await rt.InferenceSession.create(denRes.bytes, opts);
      try {
        const clip = await rt.InferenceSession.create(clipRes.bytes, opts);
        return { den, clip };
      } catch (err) {
        try {
          await den.release?.();
        } catch {
          // Ignore cleanup errors.
        }
        throw err;
      }
    };

    let chosenDevice = "wasm";
    let pair = null;
    let stResult = null;

    if (canGpu) {
      try {
        const gpuPair = await createPair("webgpu", ortMod);
        assertEpoch(myLoadEpoch, myDisposeEpoch);
        const check = await runSelfTest(ortMod, gpuPair.den, gpuPair.clip, stJson);
        if (check.ok) {
          pair = gpuPair;
          chosenDevice = "webgpu";
          stResult = check;
        } else {
          await gpuPair.den.release?.();
          await gpuPair.clip.release?.();
        }
      } catch (err) {
        if (err?.cancelledByEpoch) throw err;
        // Fall back cleanly to CPU WASM when WebGPU fails to initialize or compile.
      }
    }

    if (!pair) {
      const wasmOrt = ortKind === "wasm" ? ortMod : await loadOrtRuntime(false);
      assertEpoch(myLoadEpoch, myDisposeEpoch);
      pair = await createPair("wasm", wasmOrt);
      assertEpoch(myLoadEpoch, myDisposeEpoch);
      stResult = await runSelfTest(wasmOrt, pair.den, pair.clip, stJson);
      chosenDevice = "wasm";
    }

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await pair.den.release?.();
        await pair.clip.release?.();
      } catch {
        // Ignore.
      }
      throw makeCancelledError();
    }

    denSession = pair.den;
    clipSession = pair.clip;
    tokenizer = builtTokenizer;
    paletteFlat = builtPalette;
    activeDevice = chosenDevice;
    selfTestSummary = stResult;
    storageSource =
      denRes.source === "opfs" || denRes.source === "network-opfs" ? "OPFS" : "Cache";

    const loadMs = Math.round(performance.now() - t0);
    return {
      device: activeDevice,
      dtype: TESSERA_DTYPE,
      sizeMB: TESSERA_SIZE_MB,
      storageSource,
      loadMs,
      selfTest: selfTestSummary,
    };
  })();

  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

async function runGenerate(
  {
    id,
    prompt = "rubber duck",
    count = 4,
    seed = 7,
    steps = 16,
    guidance = 3.0,
    choiceTemperature = 2.0,
  },
  reqDisposeEpoch,
) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!denSession || !clipSession) {
    await ensureLoaded(reqDisposeEpoch);
  }
  const myLoadEpoch = loadEpoch;
  const myCancelSeq = activeCancelSeq;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const t0 = performance.now();
  const n = Math.max(1, Math.min(4, Math.round(count)));
  const totalSteps = Math.max(4, Math.min(32, Math.round(steps)));
  const cfg = clamp(guidance, 1.0, 8.0);
  const temp = clamp(choiceTemperature, 0.2, 4.0);
  const nmsThreshold = 0.9;
  const N = TESSERA_PIXELS;
  const K = TESSERA_PALETTE_SIZE;
  const B2 = n * 2;
  const { Tensor } = ort;

  const encoded = tokenizer.encode(prompt, TESSERA_TEXT_LEN);
  const clipOut = await clipSession.run({
    input_ids: new Tensor("int64", BigInt64Array.from(encoded.ids, BigInt), [1, TESSERA_TEXT_LEN]),
  });
  const states = clipOut.last_hidden_state.data;
  const pooled = clipOut.pooler_output.data;

  const ts = new Float32Array(B2 * TESSERA_TEXT_LEN * TESSERA_TEXT_DIM);
  const tp = new Float32Array(B2 * TESSERA_TEXT_DIM);
  for (let i = 0; i < B2; i++) {
    ts.set(states, i * TESSERA_TEXT_LEN * TESSERA_TEXT_DIM);
    tp.set(pooled, i * TESSERA_TEXT_DIM);
  }
  const tsT = new Tensor("float32", ts, [B2, TESSERA_TEXT_LEN, TESSERA_TEXT_DIM]);
  const tpT = new Tensor("float32", tp, [B2, TESSERA_TEXT_DIM]);
  const dropT = new Tensor(
    "bool",
    Uint8Array.from({ length: B2 }, (_, i) => (i >= n ? 1 : 0)),
    [B2],
  );

  const rand = mulberry32(seed);
  const x = new Int32Array(n * N).fill(TESSERA_MASK_TOKEN);
  const masked = new Uint8Array(n * N).fill(1);
  const sc = new Float32Array(B2 * N * K);
  const guided = new Float32Array(N * K);
  const probs = new Float32Array(N * K);
  const sampled = new Int32Array(N);
  const pSel = new Float32Array(N);
  const score = new Float32Array(N);
  let nanCount = 0;

  const decodeBatch = (maskState) => {
    const sprites = [];
    const transfers = [];
    for (let b = 0; b < n; b++) {
      const toks = x.slice(b * N, (b + 1) * N);
      if (maskState) {
        for (let i = 0; i < N; i++) {
          if (maskState[b * N + i]) toks[i] = 0;
        }
      }
      const decoded = tesseraTokensToRgba(toks, paletteFlat);
      sprites.push({
        rgba: decoded.rgba,
        width: decoded.width,
        height: decoded.height,
        filledPixels: decoded.filledPixels,
        uniqueColors: decoded.uniqueColors,
        seed: (Number(seed) >>> 0) + b,
      });
      transfers.push(decoded.rgba.buffer);
    }
    return { sprites, transfers };
  };

  for (let k = 0; k < totalSteps; k++) {
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (activeCancelSeq !== myCancelSeq) {
      post({ type: "cancelled", id });
      return;
    }

    const frac = (k + 1) / totalSteps;
    const x2 = new BigInt64Array(B2 * N);
    const ratio = new Float32Array(B2);
    for (let b = 0; b < n; b++) {
      let m = 0;
      for (let i = 0; i < N; i++) {
        const v = BigInt(x[b * N + i]);
        x2[b * N + i] = v;
        x2[(b + n) * N + i] = v;
        m += masked[b * N + i];
      }
      ratio[b] = ratio[b + n] = m / N;
    }

    const out = await denSession.run({
      x: new Tensor("int64", x2, [B2, N]),
      text_states: tsT,
      text_pooled: tpT,
      mask_ratio: new Tensor("float32", ratio, [B2]),
      sc_probs: new Tensor("float32", sc, [B2, N, K]),
      drop_text: dropT,
    });
    const logits = out.logits.data;
    for (let i = 0; i < logits.length; i++) {
      if (!Number.isFinite(logits[i])) nanCount++;
    }
    if (nanCount > 0) {
      throw new Error(`Tessera returned ${nanCount} non-finite logits on ${activeDevice}.`);
    }

    for (let b = 0; b < n; b++) {
      const cOff = b * N * K;
      const uOff = (b + n) * N * K;
      for (let i = 0; i < N; i++) {
        const row = i * K;
        let maxVal = -Infinity;
        for (let j = 0; j < K; j++) {
          const lu = logits[uOff + row + j];
          const g = lu + cfg * (logits[cOff + row + j] - lu);
          guided[row + j] = g;
          if (g > maxVal) maxVal = g;
        }
        let sum = 0;
        for (let j = 0; j < K; j++) {
          const e = Math.exp(guided[row + j] - maxVal);
          probs[row + j] = e;
          sum += e;
        }
        let u = rand() * sum;
        let pick = K - 1;
        for (let j = 0; j < K; j++) {
          u -= probs[row + j];
          if (u <= 0) {
            pick = j;
            break;
          }
        }
        for (let j = 0; j < K; j++) probs[row + j] /= sum;
        sampled[i] = pick;
        pSel[i] = probs[row + pick];
      }

      let nMasked = 0;
      for (let i = 0; i < N; i++) nMasked += masked[b * N + i];
      let remaining = Math.floor(N * Math.cos((Math.PI / 2) * frac));
      if (k === totalSteps - 1) remaining = 0;
      const nCommit = Math.min(Math.max(nMasked - remaining, 1), nMasked);

      for (let i = 0; i < N; i++) {
        const u = Math.min(Math.max(rand(), 1e-10), 1 - 1e-10);
        score[i] = Math.log(Math.max(pSel[i], 1e-12)) + temp * (1 - frac) * -Math.log(-Math.log(u));
      }

      const order = [];
      for (let i = 0; i < N; i++) {
        if (!masked[b * N + i]) continue;
        const certain = pSel[i] >= nmsThreshold;
        let elig = certain;
        if (!certain) {
          const r = (i / TESSERA_GRID) | 0;
          const c = i % TESSERA_GRID;
          let localMax = -Infinity;
          for (let dr = -1; dr <= 1; dr++) {
            for (let dc = -1; dc <= 1; dc++) {
              const rr = r + dr;
              const cc = c + dc;
              if (rr < 0 || rr >= TESSERA_GRID || cc < 0 || cc >= TESSERA_GRID) continue;
              const j = rr * TESSERA_GRID + cc;
              if (masked[b * N + j] && pSel[j] < nmsThreshold && score[j] > localMax) {
                localMax = score[j];
              }
            }
          }
          elig = score[i] >= localMax;
        }
        order.push([score[i] + (elig ? 1e4 : 0), i]);
      }
      order.sort((a, c) => c[0] - a[0]);
      for (let q = 0; q < nCommit && q < order.length; q++) {
        const idx = order[q][1];
        x[b * N + idx] = sampled[idx];
        masked[b * N + idx] = 0;
      }

      sc.set(probs, b * N * K);
      sc.set(probs, (b + n) * N * K);
    }

    if (k < totalSteps - 1 && (k % 2 === 1 || totalSteps <= 8)) {
      const partial = decodeBatch(masked);
      post(
        {
          type: "step",
          id,
          step: k + 1,
          totalSteps,
          sprites: partial.sprites,
        },
        partial.transfers,
      );
    }
  }

  const finalBatch = decodeBatch(null);
  const inferMs = Math.round(performance.now() - t0);
  post(
    {
      type: "result",
      id,
      engine: "tessera",
      sprites: finalBatch.sprites,
      prompt,
      seed: Number(seed) >>> 0,
      steps: totalSteps,
      guidance: cfg,
      choiceTemperature: temp,
      tokenCount: encoded.tokenCount,
      inferMs,
      nanCount,
      device: activeDevice,
      storageSource,
      selfTest: selfTestSummary,
    },
    finalBatch.transfers,
  );
}

self.addEventListener("message", (e) => {
  const msg = e.data || {};
  const reqId = msg.id;

  if (msg.type === "cancel") {
    activeCancelSeq += 1;
    return;
  }

  if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    activeCancelSeq += 1;
    enqueueOp(async () => {
      await releaseSessions();
      tokenizer = null;
      paletteFlat = null;
      selfTestSummary = null;
      post({ type: "disposed" });
    });
    return;
  }

  const reqDisposeEpoch = disposeEpoch;

  if (msg.type === "load") {
    enqueueOp(async () => {
      try {
        const info = await ensureLoaded(reqDisposeEpoch);
        post({ type: "ready", ...info });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: reqId, message: String(err?.message ?? err) });
      }
    });
    return;
  }

  if (msg.type === "generate") {
    enqueueOp(async () => {
      try {
        await runGenerate(msg, reqDisposeEpoch);
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: reqId, message: String(err?.message ?? err) });
      }
    });
  }
});
