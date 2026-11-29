// Shared front-end helpers for the GLM-Edge-1.5B pages: the worker handshake, streaming plumbing,
// a real WebGPU probe (for the honest fallback), and the widget CSS. Inference lives in worker.js.
// GLM-Edge is Zhipu's bilingual (EN/ZH) GLM-4-architecture model in a browser-feasible 1.5B size.

const WORKER_URL = "/web-ai-showcase/models/glm-4/worker.js";

export class GLMEngine {
  constructor() {
    this.worker = new Worker(WORKER_URL, { type: "module" });
    this.ready = false;
    this.device = null;
    this.onProgress = null;
    this._loadWaiters = [];
    this._probeWaiters = [];
    this._active = null; // { id, onToken, onPrompt, onFirst, resolve, reject }
    this._id = 0;
    this.worker.addEventListener("message", (e) => this._onMessage(e.data));
    this.worker.addEventListener("error", (e) => {
      const err = new Error(e.message || "Worker failed to start");
      this._rejectAll(err);
    });
  }

  _rejectAll(err) {
    for (const w of this._loadWaiters) w.reject(err);
    this._loadWaiters = [];
    if (this._active) {
      this._active.reject(err);
      this._active = null;
    }
  }

  _onMessage(msg) {
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "probe-result":
        for (const w of this._probeWaiters) w.resolve(msg.gpu);
        this._probeWaiters = [];
        break;
      case "ready":
        this.ready = true;
        this.device = msg.device;
        for (const w of this._loadWaiters) w.resolve(msg.device);
        this._loadWaiters = [];
        break;
      case "prompt":
        if (this._active && this._active.id === msg.id) this._active.onPrompt?.(msg.template);
        break;
      case "first":
        if (this._active && this._active.id === msg.id) this._active.onFirst?.(msg.t);
        break;
      case "token":
        // The 3rd arg is the RUNNING GENERATED-ID count (web-ai-showcase-0ly); the token text is a
        // decoded chunk, and the two numbers differ by construction.
        if (this._active && this._active.id === msg.id) {
          this._active.onToken?.(msg.token, msg.t, msg.tokens);
        }
        break;
      case "done":
        if (this._active && this._active.id === msg.id) {
          this._active.resolve({ ms: msg.ms, tokens: msg.tokens, ttft: msg.ttft, text: msg.text });
          this._active = null;
        }
        break;
      case "topk-result":
        if (this._active && this._active.id === msg.id) {
          this._active.resolve({ prompt: msg.prompt, tokens: msg.tokens, vocab: msg.vocab });
          this._active = null;
        }
        break;
      case "error":
        if (this._active && this._active.id === msg.id) {
          this._active.reject(new Error(msg.message));
          this._active = null;
        } else {
          this._rejectAll(new Error(msg.message));
        }
        break;
    }
  }

  probeGPU() {
    return new Promise((resolve) => {
      this._probeWaiters.push({ resolve });
      this.worker.postMessage({ type: "probe" });
    });
  }

  /** Load the model. opts.device "webgpu" (default) or "wasm" (honest slow fallback). */
  load(onProgress, opts = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready) return Promise.resolve(this.device);
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      this.worker.postMessage({ type: "load", device: opts.device, dtype: opts.dtype });
    });
  }

  /** Stream a chat completion. onToken(token, tMs) per token; onPrompt(template) + onFirst(t) once. */
  chat(messages, { onToken, onPrompt, onFirst, ...opts } = {}) {
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._active = { id, onToken, onPrompt, onFirst, resolve, reject };
      this.worker.postMessage({ type: "chat", id, messages, opts });
    });
  }

  /** Real top-k next-token distribution for the current context (one forward pass). */
  topk(messages, k = 12) {
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._active = { id, resolve, reject };
      this.worker.postMessage({ type: "topk", id, messages, k });
    });
  }

  stop() {
    this.worker.postMessage({ type: "stop" });
  }
}

/** Probe WebGPU on the main thread too, for instant UI gating before we ever load. */
export async function probeWebGPUMain() {
  if (!("gpu" in navigator)) return { ok: false, reason: "no-gpu" };
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { ok: false, reason: "no-adapter" };
    return { ok: true, shaderF16: adapter.features?.has?.("shader-f16") ?? false };
  } catch (e) {
    return { ok: false, reason: "adapter-error", detail: String(e?.message ?? e) };
  }
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

/**
 * The labelled needs-WebGPU state. GLM-Edge-1.5B is heavy (~1 GB) — WebGPU is the practical path — but
 * it CAN run on WASM (much slower, ~1.3 GB q4). We surface the real reason, the enable steps, AND an
 * honest opt-in WASM button. We never fake tokens.
 */
export function webgpuFallbackHTML(probe) {
  const reasons = {
    "no-gpu": "This browser doesn't expose the WebGPU API at all.",
    "no-adapter":
      "WebGPU is present but no GPU adapter is available here (common in headless Chrome, VMs, or with the GPU blocklisted).",
    "adapter-error": "Requesting a WebGPU adapter threw an error.",
  };
  const why = reasons[probe.reason] ?? "WebGPU isn't usable here.";
  return `
    <strong>No usable WebGPU here — the fast path is unavailable.</strong>
    <p class="muted" style="margin:.4rem 0">${why}${
    probe.detail ? " (" + escapeHTML(probe.detail) + ")" : ""
  }
    GLM-Edge-1.5B runs on WebGPU with <code>q4f16</code> (~1 GB). For real acceleration:</p>
    <ul class="muted" style="margin:.2rem 0">
      <li>Open in <strong>Chrome or Edge 113+</strong> on a machine with a GPU (desktop or a recent laptop/phone).</li>
      <li>Check <code>chrome://gpu</code> — "WebGPU" should read <em>Hardware accelerated</em>.</li>
      <li>If it's blocklisted, enable <code>chrome://flags/#enable-unsafe-webgpu</code> and relaunch.</li>
    </ul>
    <p class="muted" style="margin:.4rem 0 0">This model can also run on the CPU via WebAssembly — a
    heavier ~1.3 GB <code>q4</code> download and much slower, but real. You can opt in below; nothing is
    faked either way.</p>`;
}

export const GLM_CSS = `
.chat { display:flex; flex-direction:column; gap:.6rem; }
.transcript { display:flex; flex-direction:column; gap:.6rem; max-block-size:26rem; overflow-y:auto;
  padding:.4rem; border:1px solid var(--border); border-radius:var(--radius); background:var(--bg-raised); }
.bubble { padding:.55rem .8rem; border-radius:12px; max-inline-size:85%; white-space:pre-wrap; line-height:1.6;
  overflow-wrap:anywhere; }
.bubble.user { align-self:flex-end; background:var(--accent); color:var(--accent-ink); border-bottom-right-radius:3px; }
.bubble.assistant { align-self:flex-start; background:var(--bg-secondary); border:1px solid var(--border); border-bottom-left-radius:3px; }
.bubble .role { display:block; font-family:var(--font-mono); font-size:.62rem; text-transform:uppercase;
  letter-spacing:.08em; opacity:.7; margin-block-end:.2rem; }
.bubble .caret { display:inline-block; inline-size:.5rem; block-size:1rem; background:var(--accent);
  vertical-align:text-bottom; animation:gblink 1s steps(2) infinite; }
@keyframes gblink { 50% { opacity:0; } }
@media (prefers-reduced-motion: reduce) { .bubble .caret { animation:none; } }
.composer { display:flex; gap:.5rem; align-items:flex-end; flex-wrap:wrap; }
.composer textarea { flex:1 1 12rem; resize:vertical; min-block-size:2.6rem; }
.controls { display:flex; flex-wrap:wrap; gap:1rem 1.4rem; align-items:center; margin:.4rem 0; }
.controls label { display:flex; flex-direction:column; gap:.15rem; font-size:.78rem; color:var(--muted); }
.controls label b { color:var(--color); font-family:var(--font-mono); }
.controls input[type=range] { inline-size:9rem; max-inline-size:100%; accent-color:var(--accent); }
.sysrow { display:flex; flex-direction:column; gap:.25rem; font-size:.82rem; margin-block-end:.4rem; }
.sysrow textarea { resize:vertical; min-block-size:2.4rem; }
.chips { display:flex; flex-wrap:wrap; gap:.4rem; margin:.2rem 0 .4rem; }
.chip { font:inherit; font-size:.78rem; padding:.28rem .6rem; border-radius:999px; min-block-size:2rem;
  border:1px solid var(--border); background:var(--bg-raised); color:var(--color); cursor:pointer; }
.chip:hover { border-color:var(--accent); }
.readout { display:flex; flex-wrap:wrap; gap:1rem; font-family:var(--font-mono); font-size:.78rem;
  color:var(--muted); margin-top:.6rem; }
.readout b { color:var(--color); font-weight:600; }
.fallback { border:1px solid var(--warn); border-radius:var(--radius); background:var(--bg-raised); padding:1rem; margin-block-end:.6rem; }
.fallback code { background:var(--bg-secondary); padding:.05rem .3rem; border-radius:4px; }
.tmpl { font-family:var(--font-mono); font-size:.78rem; white-space:pre-wrap; word-break:break-word; }
.topk { display:flex; flex-direction:column; gap:.3rem; margin-top:.5rem; }
.topk-row { display:grid; grid-template-columns:9rem 1fr 3.4rem; gap:.5rem; align-items:center; font-size:.8rem; }
.topk-tok { font-family:var(--font-mono); background:var(--bg-secondary); border:1px solid var(--border);
  border-radius:4px; padding:.1rem .35rem; white-space:pre; overflow:hidden; text-overflow:ellipsis; }
.topk-bar { block-size:.85rem; background:var(--accent); border-radius:3px; min-inline-size:2px; }
.topk-pct { font-family:var(--font-mono); color:var(--muted); text-align:end; }
.controls label.check-toggle, .check-toggle { display:inline-flex; flex-direction:row; align-items:center; gap:.5rem; min-block-size:44px; min-inline-size:44px; font-size:.82rem; color:var(--muted); cursor:pointer; }
.check-toggle input[type="checkbox"] { flex:none; inline-size:1.5rem; block-size:1.5rem; min-inline-size:24px; min-block-size:24px; margin:0; cursor:pointer; }
`;
