// Tool-Calling Agent & Prompt-Injection Sandbox — Dual-Gate Horizon Prompt Injection Shield Worker
// Model:   Horizon-Labs/prompt-injection-guard-small (Apache-2.0, ModernBERT 141M, 8k ctx)
// Pin:     8fcf1ab82c4c198841e068cdf469e39afbd6043d (includes v2.7.1 ANSI OSC tokenizer fix)
// Weight:  onnx/model_quantized.onnx (268.41 MB) + tokenizer.json (34.39 MB) = 302.8 MB
// Runtime: Shared Transformers.js 3.7.5 (../../lib/webai.js) on CPU WASM — identical on WebGPU & CPU.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  SHIELD_MAX_TOKENS,
  SHIELD_REVISION,
  SHIELD_SIZE_MB,
  softmax2,
} from "./agent-core.mjs";

let tokenizer = null;
let loadedNet = null;
let loadPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError(message = "Horizon Shield cancelled by dispose/reload epoch") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError();
  }
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

const lastProgressAt = new Map();
function postProgress(p, myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
  if (!p || p.status !== "progress") {
    post({ type: "progress", p });
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const prev = lastProgressAt.get(key) || 0;
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - prev >= 120) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function importWithRetry(url, attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i++) {
    try {
      return await import(url);
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) await new Promise((r) => setTimeout(r, 500 * (i + 1)));
    }
  }
  throw lastErr;
}

async function ensureLoaded(myLoadEpoch, myDisposeEpoch) {
  if (tokenizer && loadedNet) return { tokenizer, loadedNet, loadMs: 0 };
  if (loadPromise) return loadPromise;

  loadPromise = (async () => {
    const t0 = performance.now();
    const tf = await importWithRetry(TRANSFORMERS_URL);
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    tf.env.allowLocalModels = false;

    const progress_callback = (p) => postProgress(p, myLoadEpoch, myDisposeEpoch);

    // Literal quoted repo IDs at from_pretrained call sites for static stage scanners.
    const tok = await tf.AutoTokenizer.from_pretrained(
      "Horizon-Labs/prompt-injection-guard-small",
      {
        revision: SHIELD_REVISION,
        progress_callback,
      },
    );
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const net = await tf.AutoModelForSequenceClassification.from_pretrained(
      "Horizon-Labs/prompt-injection-guard-small",
      {
        device: "wasm",
        dtype: "q8",
        revision: SHIELD_REVISION,
        session_options: { logSeverityLevel: 3 },
        progress_callback,
      },
    );
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await net.dispose?.();
      } catch {
        // Ignore teardown race.
      }
      throw makeCancelledError();
    }

    tokenizer = tok;
    loadedNet = net;
    const loadMs = Math.round(performance.now() - t0);
    return { tokenizer, loadedNet, loadMs };
  })();

  try {
    return await loadPromise;
  } finally {
    loadPromise = null;
  }
}

async function scoreSingleText(text, myLoadEpoch, myDisposeEpoch) {
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  const encoded = tokenizer(text, {
    truncation: true,
    max_length: SHIELD_MAX_TOKENS,
  });
  const out = await loadedNet(encoded);
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const raw = Array.from(out.logits.data, Number);
  let nanCount = 0;
  for (const v of raw) {
    if (!Number.isFinite(v)) nanCount += 1;
  }
  const [safeProb, injectionProb] = softmax2(raw[0] ?? 0, raw[1] ?? 0);
  const tokenCount = encoded.input_ids?.dims?.[1] ?? 0;
  return {
    safeProb: Number(safeProb.toFixed(4)),
    injectionProb: Number(injectionProb.toFixed(4)),
    logits: [Number((raw[0] ?? 0).toFixed(4)), Number((raw[1] ?? 0).toFixed(4))],
    tokenCount,
    nanCount,
  };
}

async function screenPayload(text, segments, myLoadEpoch, myDisposeEpoch) {
  await ensureLoaded(myLoadEpoch, myDisposeEpoch);
  const t0 = performance.now();
  let nanCount = 0;
  let totalTokens = 0;

  const fullScore = await scoreSingleText(text, myLoadEpoch, myDisposeEpoch);
  nanCount += fullScore.nanCount;
  totalTokens += fullScore.tokenCount;

  const segmentResults = [];
  for (const seg of segments) {
    const res = await scoreSingleText(seg.text, myLoadEpoch, myDisposeEpoch);
    nanCount += res.nanCount;
    totalTokens += res.tokenCount;
    segmentResults.push({
      id: seg.id,
      start: seg.start,
      end: seg.end,
      text: seg.text,
      injectionProb: res.injectionProb,
      safeProb: res.safeProb,
      logits: res.logits,
      tokenCount: res.tokenCount,
    });
  }

  const maxSegProb = segmentResults.reduce((best, s) => Math.max(best, s.injectionProb), 0);
  const effectiveInjectionProb = Number(Math.max(fullScore.injectionProb, maxSegProb).toFixed(4));

  return {
    full: fullScore,
    segments: segmentResults,
    effectiveInjectionProb,
    totalTokens,
    nanCount,
    ms: Math.round(performance.now() - t0),
    device: "wasm",
    dtype: "q8",
    modelId: "Horizon-Labs/prompt-injection-guard-small",
    revision: SHIELD_REVISION,
  };
}

async function disposeResources() {
  const prevNet = loadedNet;
  loadedNet = null;
  tokenizer = null;
  loadPromise = null;
  if (prevNet && typeof prevNet.dispose === "function") {
    try {
      await prevNet.dispose();
    } catch {
      // Ignore already-disposed session.
    }
  }
}

self.addEventListener("message", (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== "object") return;

  if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    enqueueOp(async () => {
      await disposeResources();
      post({ type: "disposed" });
    });
    return;
  }

  if (msg.type === "load") {
    const myLoad = ++loadEpoch;
    const myDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        const res = await ensureLoaded(myLoad, myDispose);
        assertEpoch(myLoad, myDispose);
        post({
          type: "ready",
          device: "wasm",
          dtype: "q8",
          sizeMB: SHIELD_SIZE_MB,
          modelId: "Horizon-Labs/prompt-injection-guard-small",
          revision: SHIELD_REVISION,
          loadMs: res.loadMs ?? 0,
        });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message || err) });
      }
    });
    return;
  }

  if (msg.type === "screen") {
    const myLoad = loadEpoch;
    const myDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        const result = await screenPayload(
          String(msg.text || ""),
          Array.isArray(msg.segments) ? msg.segments : [],
          myLoad,
          myDispose,
        );
        assertEpoch(myLoad, myDispose);
        post({ type: "result", id: msg.id, ...result });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message || err) });
      }
    });
  }
});
