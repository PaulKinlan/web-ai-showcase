// Neural RL Policy Sandbox — Dedicated Off-Main-Thread Decision Transformer Worker.
//
// Runs onnx-community/decision-transformer-gym-hopper-expert (4.60 MB fp32, rev 338299d6)
// strictly off the main thread using shared Transformers.js 3.7.5 (../../lib/webai.js)
// on CPU WebAssembly. Computes real 3-DOF Hopper joint torques [thigh, leg, foot] in [-1, 1]
// plus per-timestep K=20 x 3 (RTG / State / Action) hidden-state activation energy from
// last_hidden_state [1, 60, 128] for the live Decision Transformer Sequence-Window Heatmap.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { ACT_DIM, CONTEXT_K, STATE_DIM } from "./hopper-physics.mjs";

let tjs = null;
let model = null;
let loadPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function assertActive(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    const err = new Error("Worker operation superseded by reload or dispose");
    err.cancelledByEpoch = true;
    throw err;
  }
}

async function importTransformersWithRetry(attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i++) {
    try {
      return await import(TRANSFORMERS_URL);
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) await new Promise((r) => setTimeout(r, 600 * (i + 1)));
    }
  }
  throw lastErr;
}

/**
 * Extract normalized K x 3 activation magnitudes from Decision Transformer last_hidden_state.
 * DecisionTransformer stacks tokens in interleaved order [R_0, s_0, a_0, R_1, s_1, a_1, ...],
 * yielding shape [1, 3 * K, hidden_size (128)].
 */
export function computeWindowHeatmap(hiddenData, seqLen, attentionMask) {
  const K = seqLen || CONTEXT_K;
  const cells = new Float32Array(K * 3);
  if (!hiddenData || hiddenData.length < K * 3) return cells;
  const hiddenDim = Math.floor(hiddenData.length / (K * 3));
  if (hiddenDim <= 0) return cells;

  let maxNorm = 1e-6;
  for (let t = 0; t < K; t++) {
    const active = attentionMask ? attentionMask[t] > 0.5 : true;
    if (!active) continue;
    for (let mod = 0; mod < 3; mod++) {
      const tokenIdx = t * 3 + mod;
      const base = tokenIdx * hiddenDim;
      let sumSq = 0;
      for (let h = 0; h < hiddenDim; h++) {
        const v = hiddenData[base + h];
        sumSq += v * v;
      }
      const norm = Math.sqrt(sumSq / hiddenDim);
      cells[t * 3 + mod] = norm;
      if (norm > maxNorm) maxNorm = norm;
    }
  }
  for (let i = 0; i < cells.length; i++) {
    cells[i] = cells[i] / maxNorm;
  }
  return cells;
}

async function ensureLoaded(myLoadEpoch, myDisposeEpoch) {
  if (model) {
    const sess = model.sessions?.model;
    return {
      device: "wasm",
      loadMs: 0,
      inputNames: sess?.inputNames || ["states", "actions", "returns_to_go", "timesteps", "attention_mask"],
      outputNames: sess?.outputNames || ["state_preds", "action_preds", "return_preds", "last_hidden_state"],
    };
  }
  if (loadPromise) return loadPromise;

  loadPromise = (async () => {
    const t0 = performance.now();
    tjs = await importTransformersWithRetry();
    tjs.env.allowLocalModels = false;
    assertActive(myLoadEpoch, myDisposeEpoch);

    // Literal quoted HF modelId required by static stage-load contract
    const loaded = await tjs.AutoModel.from_pretrained(
      "onnx-community/decision-transformer-gym-hopper-expert",
      {
        device: "wasm",
        dtype: "fp32",
        revision: "338299d6ed3f8f03ce0608696f268d607817169c",
        progress_callback: (p) => {
          if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
          post({
            type: "progress",
            status: p?.status || "progress",
            file: p?.file || "",
            progress: typeof p?.progress === "number" ? p.progress : undefined,
            loaded: typeof p?.loaded === "number" ? p.loaded : undefined,
            total: typeof p?.total === "number" ? p.total : undefined,
          });
        },
      },
    );

    assertActive(myLoadEpoch, myDisposeEpoch);
    model = loaded;
    const loadMs = Math.round(performance.now() - t0);
    const sess = model.sessions?.model;
    return {
      device: "wasm",
      loadMs,
      inputNames: sess?.inputNames || ["states", "actions", "returns_to_go", "timesteps", "attention_mask"],
      outputNames: sess?.outputNames || ["state_preds", "action_preds", "return_preds", "last_hidden_state"],
    };
  })();

  try {
    return await loadPromise;
  } catch (err) {
    loadPromise = null;
    throw err;
  }
}

async function runSinglePolicyStep(payload) {
  const { Tensor } = tjs;
  const seqLen = Number(payload.seqLen) || CONTEXT_K;
  const statesArr =
    payload.states instanceof Float32Array ? payload.states : new Float32Array(payload.states);
  const actionsArr =
    payload.actions instanceof Float32Array ? payload.actions : new Float32Array(payload.actions);
  const rtgArr =
    payload.returnsToGo instanceof Float32Array
      ? payload.returnsToGo
      : new Float32Array(payload.returnsToGo);
  const timestepsArr =
    payload.timesteps instanceof BigInt64Array
      ? payload.timesteps
      : BigInt64Array.from(payload.timesteps || [], (v) => BigInt(v));
  const maskArr =
    payload.attentionMask instanceof Float32Array
      ? payload.attentionMask
      : new Float32Array(payload.attentionMask);

  const t0 = performance.now();
  const outputs = await model({
    states: new Tensor("float32", statesArr, [1, seqLen, STATE_DIM]),
    actions: new Tensor("float32", actionsArr, [1, seqLen, ACT_DIM]),
    returns_to_go: new Tensor("float32", rtgArr, [1, seqLen, 1]),
    timesteps: new Tensor("int64", timestepsArr, [1, seqLen]),
    attention_mask: new Tensor("float32", maskArr, [1, seqLen]),
  });
  const inferMs = Number((performance.now() - t0).toFixed(2));

  const actData = outputs.action_preds.data;
  const stateData = outputs.state_preds?.data;
  const retData = outputs.return_preds?.data;
  const hiddenData = outputs.last_hidden_state?.data;

  const actOff = actData.length - ACT_DIM;
  const action = [actData[actOff], actData[actOff + 1], actData[actOff + 2]];

  let nanCount = 0;
  for (let i = 0; i < actData.length; i++) {
    if (!Number.isFinite(actData[i])) nanCount += 1;
  }
  const statePred = new Float32Array(STATE_DIM);
  if (stateData && stateData.length >= STATE_DIM) {
    const sOff = stateData.length - STATE_DIM;
    for (let i = 0; i < STATE_DIM; i++) {
      const v = stateData[sOff + i];
      if (!Number.isFinite(v)) nanCount += 1;
      statePred[i] = v;
    }
  }
  const returnPred =
    retData && retData.length > 0 ? Number(retData[retData.length - 1]) : 0;
  if (!Number.isFinite(returnPred)) nanCount += 1;

  const heatmap = computeWindowHeatmap(hiddenData, seqLen, maskArr);

  return {
    action,
    statePred,
    returnPred: Number(returnPred.toFixed(5)),
    heatmap,
    inferMs,
    nanCount,
  };
}

async function disposeModel() {
  disposeEpoch += 1;
  loadEpoch += 1;
  loadPromise = null;
  const prev = model;
  model = null;
  if (prev && typeof prev.dispose === "function") {
    try {
      await prev.dispose();
    } catch {
      // Ignore already-disposed session error
    }
  }
}

if (typeof self !== "undefined" && typeof self.addEventListener === "function") {
  self.addEventListener("message", (event) => {
    const msg = event?.data || {};
    const { type, id } = msg;

    if (type === "dispose") {
      disposeModel()
        .then(() => post({ type: "disposed", id }))
        .catch((err) => post({ type: "error", id, message: String(err?.message || err) }));
      return;
    }

    if (type === "load") {
      const myLoad = loadEpoch;
      const myDispose = disposeEpoch;
      enqueueOp(async () => {
        try {
          const info = await ensureLoaded(myLoad, myDispose);
          post({ type: "ready", id, ...info });
        } catch (err) {
          if (err?.cancelledByEpoch) return;
          post({ type: "error", id, message: String(err?.message || err) });
        }
      });
      return;
    }

    if (type === "infer") {
      const myLoad = loadEpoch;
      const myDispose = disposeEpoch;
      enqueueOp(async () => {
        try {
          await ensureLoaded(myLoad, myDispose);
          assertActive(myLoad, myDispose);
          const primary = await runSinglePolicyStep(msg.primary || msg);
          let compare = null;
          if (msg.compare) {
            assertActive(myLoad, myDispose);
            compare = await runSinglePolicyStep(msg.compare);
          }
          const transfers = [primary.statePred.buffer, primary.heatmap.buffer];
          if (compare) {
            transfers.push(compare.statePred.buffer, compare.heatmap.buffer);
          }
          post({ type: "result", id, primary, compare }, transfers);
        } catch (err) {
          if (err?.cancelledByEpoch) return;
          post({ type: "error", id, message: String(err?.message || err) });
        }
      });
    }
  });
}
