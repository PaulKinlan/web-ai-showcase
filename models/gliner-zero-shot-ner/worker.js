// Zero-shot NER worker — extracts entities of ANY types you name, entirely on-device.
//
// Model: GLiNER small v2.1 (onnx-community/gliner_small-v2.1) — a single microsoft/deberta-v3-small encoder
// that scores candidate word-spans against entity-type prompts. The weights are Apache-2.0 (base
// urchade/gliner_small-v2.1); Apache-2.0 permits redistribution, so they stay Apache-2.0 in the
// onnx-community conversion despite its blank license field. transformers.js has no GLiNER pipeline, so we
// run the ONNX graph directly via onnxruntime-web (a per-worker pin, like the other raw-ORT demos) and
// tokenize with a transformers.js AutoTokenizer.
//
// The preprocessing + span decoding below faithfully reimplement the MIT-licensed `gliner` JS library
// (github: urchade/GLiNER, npm `gliner`) — prompt is "<<ENT>> type1 <<ENT>> type2 ... <<SEP>> words",
// words_mask marks the first sub-token of each real word, span_idx enumerates all spans up to max_width,
// and logits[startWord, width, entityType] -> sigmoid -> greedy flat or nested span resolution.
// Nothing leaves the tab.

import { TRANSFORMERS_URL } from "/web-ai-showcase/lib/webai.js";
import { MAX_SPAN_WIDTH, resolveSpans, WORD_RE } from "./gliner-core.mjs";

const REPO = "onnx-community/gliner_small-v2.1";
const MODEL_URL = `https://huggingface.co/${REPO}/resolve/main/onnx/model_quantized.onnx`;
const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const CACHE_NAME = "gliner-onnx-cache";
const MAX_WIDTH = MAX_SPAN_WIDTH; // 12 from gliner_config.json

let ort = null;
let session = null;
let tokenizer = null;
let loadPromise = null;

function post(msg) {
  self.postMessage(msg);
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

// Fetch the model THROUGH Cache Storage under a key carrying the model-id path so lib/model-cache.js
// auto-inits on a returning visit (the tokenizer files are cached by transformers.js under the same repo).
async function fetchCached(url, cache, onChunk) {
  const key = `https://huggingface.co/${REPO}/resolve/main/model_quantized.onnx`;
  const hit = await cache.match(key);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const net = await fetch(url);
  if (!net.ok || !net.body) throw new Error(`fetch failed (${net.status})`);
  const total = Number(net.headers.get("content-length")) || 0;
  const reader = net.body.getReader();
  const chunks = [];
  let received = 0;
  let lastEmit = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    const now = performance.now();
    if (now - lastEmit >= 150 || (total && received >= total)) {
      lastEmit = now;
      onChunk?.(received, total);
    }
  }
  const buf = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) {
    buf.set(c, off);
    off += c.length;
  }
  await cache.put(key, new Response(buf, { headers: { "content-length": String(received) } }));
  return buf;
}

async function ensureLoaded() {
  if (session && tokenizer) return;
  if (!loadPromise) {
    loadPromise = (async () => {
      const mod = await import(TRANSFORMERS_URL);
      ort = await import(ORT_URL);
      ort.env.wasm.wasmPaths = ORT_WASM;
      ort.env.wasm.numThreads = 1;
      tokenizer = await mod.AutoTokenizer.from_pretrained(REPO, {
        progress_callback: (p) => post({ type: "progress", p }),
      });
      const cache = await caches.open(CACHE_NAME);
      const onnxFile = "onnx/model_quantized.onnx";
      post({ type: "progress", p: { status: "initiate", name: REPO, file: onnxFile } });
      const bytes = await fetchCached(MODEL_URL, cache, (r, t) => {
        if (t) {
          post({
            type: "progress",
            p: { status: "progress", name: REPO, file: onnxFile, loaded: r, total: t, progress: (r / t) * 100 },
          });
        }
      });
      post({
        type: "progress",
        p: { status: "done", name: REPO, file: onnxFile, loaded: bytes.byteLength, total: bytes.byteLength },
      });
      session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    })().catch((err) => {
      loadPromise = null;
      session = null;
      throw err;
    });
  }
  await loadPromise;
}

const bi = (a) => BigInt64Array.from(a, BigInt);

// Verified GLiNER span pipeline: text + entity types -> { spans, rawSpans, ms, wordCount, tokenCount, numSpans }.
async function extract({ id, text, entities, threshold = 0.5, flatNer = true, rawThreshold = null }) {
  await ensureLoaded();
  const t0 = performance.now();
  const source = String(text ?? "");
  const labels = Array.isArray(entities) ? entities.filter(Boolean) : [];
  // 1) whitespace tokenize with exact character offsets
  const words = [];
  const ws = [];
  const we = [];
  let m;
  WORD_RE.lastIndex = 0;
  while ((m = WORD_RE.exec(source)) !== null) {
    words.push(m[0]);
    ws.push(m.index);
    we.push(WORD_RE.lastIndex);
  }
  const textLength = words.length;
  if (!textLength || !labels.length) {
    post({
      type: "result",
      id,
      spans: [],
      rawSpans: [],
      ms: 0,
      wordCount: textLength,
      tokenCount: 0,
      numSpans: 0,
      device: "wasm",
    });
    return;
  }
  // 2) prompt: <<ENT>> type1 <<ENT>> type2 ... <<SEP>> words
  const prompt = [];
  for (const e of labels) prompt.push("<<ENT>>", e);
  prompt.push("<<SEP>>");
  const promptLength = prompt.length;
  const seq = prompt.concat(words);
  // 3) encode: CLS(1) start, sep_token_id end; words_mask marks first sub-token of each real word
  const wordsMask = [0];
  const inputIds = [1];
  const attn = [1];
  const unkId = tokenizer.unk_token_id ?? 3;
  let c = 1;
  seq.forEach((word, wordId) => {
    const encoded = tokenizer.encode(word).slice(1, -1);
    const sub = encoded.length ? encoded : [unkId];
    sub.forEach((t, ti) => {
      attn.push(1);
      if (wordId < promptLength) wordsMask.push(0);
      else if (ti === 0) wordsMask.push(c++);
      else wordsMask.push(0);
      inputIds.push(t);
    });
  });
  wordsMask.push(0);
  inputIds.push(tokenizer.sep_token_id);
  attn.push(1);
  const L = inputIds.length;
  // 4) enumerate candidate word spans up to MAX_WIDTH
  const spanIdx = [];
  const spanMask = [];
  for (let i = 0; i < textLength; i++) {
    for (let j = 0; j < MAX_WIDTH; j++) {
      const e = Math.min(i + j, textLength - 1);
      spanIdx.push(i, e);
      spanMask.push(i + j < textLength ? 1 : 0);
    }
  }
  const numSpans = textLength * MAX_WIDTH;
  const feeds = {
    input_ids: new ort.Tensor("int64", bi(inputIds), [1, L]),
    attention_mask: new ort.Tensor("int64", bi(attn), [1, L]),
    words_mask: new ort.Tensor("int64", bi(wordsMask), [1, L]),
    text_lengths: new ort.Tensor("int64", bi([textLength]), [1, 1]),
    span_idx: new ort.Tensor("int64", bi(spanIdx), [1, numSpans, 2]),
    span_mask: new ort.Tensor("bool", Uint8Array.from(spanMask), [1, numSpans]),
  };
  const out = await session.run(feeds);
  const logits = out.logits.data;
  // 5) decode: logits index = [startWord, width, entityType] -> sigmoid -> candidate spans
  const numEntities = labels.length;
  const startPad = MAX_WIDTH * numEntities;
  const entPad = numEntities;
  const minKeep = rawThreshold != null && Number.isFinite(Number(rawThreshold))
    ? Math.min(Number(threshold), Number(rawThreshold))
    : Number(threshold);
  const rawSpans = [];
  for (let idx = 0; idx < logits.length; idx++) {
    const st = Math.floor(idx / startPad) % textLength;
    const et = st + (Math.floor(idx / entPad) % MAX_WIDTH);
    const en = idx % numEntities;
    const p = sigmoid(logits[idx]);
    if (p >= minKeep && st < textLength && et < textLength) {
      rawSpans.push({
        text: source.slice(ws[st], we[et]),
        start: ws[st],
        end: we[et],
        type: labels[en],
        score: p,
      });
    }
  }
  // 6) resolve overlaps under flat or nested NER policy
  const spans = resolveSpans(rawSpans, { threshold: Number(threshold), flatNer: Boolean(flatNer) });
  post({
    type: "result",
    id,
    spans,
    rawSpans: rawThreshold != null ? rawSpans : undefined,
    ms: Math.round(performance.now() - t0),
    wordCount: textLength,
    tokenCount: L,
    numSpans,
    device: "wasm",
  });
}

// Serialize all ONNX Runtime WASM session operations (extract + dispose) strictly FIFO.
let opQueue = Promise.resolve();

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "load") {
      await ensureLoaded();
      // Always emit ready even when already loaded so coalesced or retried callers never stall.
      post({ type: "ready", device: "wasm" });
    } else if (type === "extract") {
      await enqueueOp(() =>
        extract({
          id,
          text: e.data.text,
          entities: e.data.entities,
          threshold: e.data.threshold ?? 0.5,
          flatNer: e.data.flatNer ?? true,
          rawThreshold: e.data.rawThreshold ?? null,
        }),
      );
    } else if (type === "dispose") {
      await enqueueOp(async () => {
        const old = session;
        session = null;
        tokenizer = null;
        loadPromise = null;
        await old?.release?.();
      });
    }
  } catch (err) {
    console.error("[gliner worker] error", err);
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});
