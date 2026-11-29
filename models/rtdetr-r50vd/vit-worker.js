// Stage 2 Web Worker for /models/rtdetr-r50vd/multi-model/ — ImageNet-1k crop classifier.
//
// Upstream: google/vit-base-patch16-224 (Apache-2.0) — ViT-B/16, 224×224, 1,000 ImageNet classes.
// ONNX:     Xenova/vit-base-patch16-224 → onnx/model_quantized.onnx (88.26 MB, q8)
// Runtime:  shared Transformers.js 3.7.5 via ../../lib/webai.js, CPU WASM.
// Each request classifies ONE RT-DETR crop (white-flattened RGB buffer) and returns top-k labels
// with their ImageNet index so the page can check COCO ↔ ImageNet agreement.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { validateImageDimensions } from "./rtdetr-core.mjs";

let mod = null;
let pipe = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function cancelError(message) {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  return err;
}

const post = (msg) => self.postMessage(msg);

const lastProgressAt = new Map();
function postProgress(p) {
  if (!p || p.status !== "progress") {
    post({ type: "progress", p });
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - (lastProgressAt.get(key) || 0) >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function ensureLoaded() {
  if (pipe) return pipe;
  if (loadingPromise) return loadingPromise;
  const myLoad = ++loadEpoch;
  const myDispose = disposeEpoch;
  const stale = () => myLoad !== loadEpoch || myDispose !== disposeEpoch;
  const task = (async () => {
    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (stale()) throw cancelError("ViT load cancelled by dispose");
    mod.env.allowLocalModels = false;
    const loaded = await mod.pipeline("image-classification", "Xenova/vit-base-patch16-224", {
      dtype: "q8",
      device: "wasm",
      progress_callback: postProgress,
    });
    if (stale()) {
      try { await loaded?.dispose?.(); } catch { /* ignore */ }
      throw cancelError("ViT load cancelled by dispose");
    }
    pipe = loaded;
    return loaded;
  })();
  loadingPromise = task;
  try {
    return await task;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function classify({ id, rgb, width, height, topK = 5 }) {
  const myDispose = disposeEpoch;
  await ensureLoaded();
  if (myDispose !== disposeEpoch || !pipe) throw cancelError("ViT classify cancelled by dispose");
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const pixels = rgb instanceof Uint8ClampedArray ? rgb : new Uint8ClampedArray(rgb || []);
  if (pixels.length !== check.width * check.height * 3) {
    throw new Error(`Invalid crop buffer length (${pixels.length} ≠ ${check.width * check.height * 3}).`);
  }
  const image = new mod.RawImage(pixels, check.width, check.height, 3);
  const k = Math.max(1, Math.min(10, Math.round(Number(topK) || 5)));
  const t0 = performance.now();
  const out = await pipe(image, { top_k: k });
  const ms = Math.round(performance.now() - t0);
  if (myDispose !== disposeEpoch) throw cancelError("ViT classify cancelled by dispose");
  const label2id = pipe.model?.config?.label2id || {};
  const top = (Array.isArray(out) ? out : [out]).map((r) => ({
    label: String(r?.label ?? ""),
    score: Number(r?.score) || 0,
    index: Number.isFinite(Number(label2id[r?.label])) ? Number(label2id[r.label]) : null,
  }));
  post({ type: "result", id, top, ms, width: check.width, height: check.height, device: "wasm", dtype: "q8" });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  try {
    if (data.type === "load") {
      await enqueueOp(() => ensureLoaded());
      post({ type: "ready", device: "wasm", dtype: "q8", loadId: data.loadId ?? null });
    } else if (data.type === "classify") {
      await enqueueOp(() => classify(data));
    } else if (data.type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      loadingPromise = null;
      await enqueueOp(async () => {
        const old = pipe;
        pipe = null;
        try { await old?.dispose?.(); } catch { /* ignore */ }
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: data.id ?? null, loadId: data.loadId ?? null, message: String(err?.message || err) });
  }
});
