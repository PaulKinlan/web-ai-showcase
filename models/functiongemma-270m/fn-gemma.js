// Shared client, FunctionGemma tool-schema builder, strict `<start_function_call>` parser,
// and design-system-only CSS for all FunctionGemma 270M pages.
//
// Model: onnx-community/functiongemma-270m-it-ONNX (google/functiongemma-270m-it).
// Exact decimal download size (verified via HF ?blobs=true):
//   • WebGPU (shader-f16) & WASM (CPU) both use `fp16`: 590.8 MB decimal
//     (onnx/model_fp16.onnx 0.62 MB + onnx/model_fp16.onnx_data 569.86 MB + tokenizer/configs 20.35 MB).
//   Note: 4-bit exports (q4f16 446.6 MB / q4 821.9 MB) degrade tool-call syntax in headless Chrome,
//   whereas fp16 runs cleanly on both WebGPU (~350 ms) and ORT-Web 1.31 WASM (~1.3 s).

export const MODEL_ID = "onnx-community/functiongemma-270m-it-ONNX";
export const WORKER_URL = "/web-ai-showcase/models/functiongemma-270m/worker.js";
export const GUARD_WORKER_URL = "/web-ai-showcase/models/functiongemma-270m/guard-worker.js";

export const DEVELOPER_PROMPT =
  "You are a model that can do function calling with the following functions";

export const SIZE_MB_FP16 = 590.8;

/**
 * Probe the current browser to match the exact backend + dtype worker.js will select,
 * so createModelLoader displays honest download sizes and matches the cached dtype key.
 */
export async function detectExpectedModelSpec() {
  if (typeof navigator !== "undefined" && "gpu" in navigator) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter && (adapter.features?.has?.("shader-f16") ?? false)) {
        return {
          modelId: MODEL_ID,
          runtime: "transformers.js",
          dtype: "fp16",
          sizeMB: SIZE_MB_FP16,
          requiresWebGPU: false,
          backendLabel: "WebGPU (fp16)",
        };
      }
    } catch {
      // Fall through to universal WASM fp16 path.
    }
  }
  return {
    modelId: MODEL_ID,
    runtime: "transformers.js",
    dtype: "fp16",
    sizeMB: SIZE_MB_FP16,
    requiresWebGPU: false,
    backendLabel: "WebAssembly (fp16)",
  };
}

/** Build a standard OpenAI/HF-compatible tool declaration object consumed by FunctionGemma's chat template. */
export function makeTool(name, description, properties = {}, required = []) {
  return {
    type: "function",
    function: {
      name,
      description,
      parameters: {
        type: "object",
        properties,
        ...(required.length > 0 ? { required } : {}),
      },
    },
  };
}

/** Build the canonical FunctionGemma message list (developer role + user turn). */
export function buildMessages(userText, developerPrompt = DEVELOPER_PROMPT, history = []) {
  return [
    { role: "developer", content: developerPrompt || DEVELOPER_PROMPT },
    ...history,
    { role: "user", content: userText },
  ];
}

// ── Strict recursive-descent parser for FunctionGemma's `<start_function_call>` syntax ─────────
//
// Canonical model output format (from chat_template.jinja):
//   <start_function_call>call:fn_name{key1:<escape>str<escape>,key2:42,flag:true,arr:[<escape>a<escape>]}<end_function_call>
// Also gracefully handles standard JSON-quoted strings/keys if emitted.

const ESC_TOKEN = "<escape>";
const CALL_OPEN = "<start_function_call>";
const CALL_CLOSE = "<end_function_call>";

class ArgParser {
  constructor(src) {
    this.s = src;
    this.i = 0;
  }

  ws() {
    while (this.i < this.s.length && /\s/.test(this.s[this.i])) this.i++;
  }

  peek() {
    this.ws();
    return this.s[this.i];
  }

  startsWith(str) {
    this.ws();
    return this.s.startsWith(str, this.i);
  }

  parseObject() {
    this.ws();
    if (this.s[this.i] !== "{") throw new Error("Expected '{'");
    this.i++;
    const obj = {};
    this.ws();
    if (this.s[this.i] === "}") {
      this.i++;
      return obj;
    }
    while (this.i < this.s.length) {
      this.ws();
      if (this.s[this.i] === "}") {
        this.i++;
        return obj;
      }
      const key = this.parseKey();
      this.ws();
      if (this.s[this.i] !== ":") {
        throw new Error(`Expected ':' after key '${key}' at offset ${this.i}`);
      }
      this.i++;
      const val = this.parseValue();
      obj[key] = val;
      this.ws();
      if (this.s[this.i] === ",") {
        this.i++;
        continue;
      }
      if (this.s[this.i] === "}") {
        this.i++;
        return obj;
      }
      throw new Error(`Expected ',' or '}' at offset ${this.i}`);
    }
    return obj;
  }

  parseKey() {
    this.ws();
    if (this.s.startsWith(ESC_TOKEN, this.i)) return this.parseEscapeString();
    if (this.s[this.i] === '"' || this.s[this.i] === "'") return this.parseQuotedString();
    const start = this.i;
    while (this.i < this.s.length && !/[\s:,{}\[\]]/.test(this.s[this.i])) this.i++;
    if (this.i === start) throw new Error(`Expected key at offset ${this.i}`);
    return this.s.slice(start, this.i);
  }

  parseEscapeString() {
    this.ws();
    if (!this.s.startsWith(ESC_TOKEN, this.i)) throw new Error("Expected <escape>");
    this.i += ESC_TOKEN.length;
    const end = this.s.indexOf(ESC_TOKEN, this.i);
    if (end === -1) {
      const rest = this.s.slice(this.i);
      this.i = this.s.length;
      return rest;
    }
    const val = this.s.slice(this.i, end);
    this.i = end + ESC_TOKEN.length;
    return val;
  }

  parseQuotedString() {
    this.ws();
    const quote = this.s[this.i++];
    let out = "";
    while (this.i < this.s.length) {
      const ch = this.s[this.i++];
      if (ch === "\\") {
        if (this.i >= this.s.length) break;
        const next = this.s[this.i++];
        if (next === "n") out += "\n";
        else if (next === "t") out += "\t";
        else if (next === "r") out += "\r";
        else out += next;
      } else if (ch === quote) {
        return out;
      } else {
        out += ch;
      }
    }
    return out;
  }

  parseArray() {
    this.ws();
    if (this.s[this.i] !== "[") throw new Error("Expected '['");
    this.i++;
    const arr = [];
    this.ws();
    if (this.s[this.i] === "]") {
      this.i++;
      return arr;
    }
    while (this.i < this.s.length) {
      this.ws();
      if (this.s[this.i] === "]") {
        this.i++;
        return arr;
      }
      arr.push(this.parseValue());
      this.ws();
      if (this.s[this.i] === ",") {
        this.i++;
        continue;
      }
      if (this.s[this.i] === "]") {
        this.i++;
        return arr;
      }
      throw new Error(`Expected ',' or ']' at offset ${this.i}`);
    }
    return arr;
  }

  parseValue() {
    this.ws();
    if (this.i >= this.s.length) return null;
    if (this.s.startsWith(ESC_TOKEN, this.i)) return this.parseEscapeString();
    const ch = this.s[this.i];
    if (ch === '"' || ch === "'") return this.parseQuotedString();
    if (ch === "{") return this.parseObject();
    if (ch === "[") return this.parseArray();

    // Bare primitive: number, boolean, null, or unescaped identifier fallback.
    const start = this.i;
    while (this.i < this.s.length && !/[,}\]]/.test(this.s[this.i])) this.i++;
    const token = this.s.slice(start, this.i).trim();
    if (token === "true") return true;
    if (token === "false") return false;
    if (token === "null") return null;
    if (/^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(token)) {
      return Number(token);
    }
    return token;
  }
}

/**
 * Parse FunctionGemma raw output into structured tool calls + remaining plain text.
 * Supports multiple `<start_function_call>call:name{...}<end_function_call>` blocks.
 */
export function parseFunctionCalls(raw = "") {
  const source = String(raw ?? "");
  const calls = [];
  const textChunks = [];
  const parseErrors = [];

  let cursor = 0;
  while (cursor < source.length) {
    const startIdx = source.indexOf(CALL_OPEN, cursor);
    if (startIdx === -1) {
      textChunks.push(source.slice(cursor));
      break;
    }
    if (startIdx > cursor) {
      textChunks.push(source.slice(cursor, startIdx));
    }

    const bodyStart = startIdx + CALL_OPEN.length;
    const endIdx = source.indexOf(CALL_CLOSE, bodyStart);
    const bodyEnd = endIdx === -1 ? source.length : endIdx;
    const body = source.slice(bodyStart, bodyEnd).trim();
    const rawCall = source.slice(
      startIdx,
      endIdx === -1 ? source.length : endIdx + CALL_CLOSE.length,
    );

    const match = /^(?:call:)?([A-Za-z0-9_.-]+)\s*(\{[\s\S]*\})?$/.exec(body);
    if (match) {
      const name = match[1];
      const argSrc = match[2] || "{}";
      try {
        const parser = new ArgParser(argSrc);
        const args = parser.parseObject();
        calls.push({ name, arguments: args, rawCall });
      } catch (err) {
        parseErrors.push(`Could not parse arguments for ${name}: ${err.message}`);
        calls.push({ name, arguments: {}, rawCall, parseError: err.message });
      }
    } else if (body) {
      parseErrors.push(`Malformed function call block: ${body}`);
    }

    cursor = endIdx === -1 ? source.length : endIdx + CALL_CLOSE.length;
  }

  // Strip trailing control/turn tokens from the natural-language companion text.
  const text = textChunks
    .join("")
    .replace(
      /<(?:start_function_response|end_function_response|end_of_turn|eos|bos|start_of_turn)>/g,
      "",
    )
    .trim();

  return {
    calls,
    text,
    raw: source,
    parseErrors,
    hasSpecialTokens: /<(?:start_function_call|end_function_call|escape|start_function_response)>/
      .test(source),
  };
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

/** Highlight FunctionGemma special tokens cleanly using design-system classes (no raw hex). */
export function highlightSpecialTokens(raw = "") {
  const tokenRe =
    /(<start_function_call>|<end_function_call>|<start_function_declaration>|<end_function_declaration>|<start_function_response>|<end_function_response>|<escape>|<start_of_turn>|<end_of_turn>|<bos>|<eos>)/g;
  return String(raw)
    .split(tokenRe)
    .map((part) => {
      if (!part) return "";
      if (tokenRe.test(part)) {
        tokenRe.lastIndex = 0;
        const cls = part === "<escape>" ? "tok-esc" : "tok-ctrl";
        return `<span class="${cls}">${escapeHTML(part)}</span>`;
      }
      tokenRe.lastIndex = 0;
      return escapeHTML(part);
    })
    .join("");
}

/** Worker client for FunctionGemma 270M with clean dispose & re-init support. */
export class FunctionGemmaEngine {
  constructor(workerUrl = WORKER_URL) {
    this.workerUrl = workerUrl;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "fp16";
    this.onProgress = null;
    this._loadWaiters = [];
    this._active = null;
    this._id = 0;
    this._spawn();
  }

  _spawn() {
    if (this.worker) return;
    this.worker = new Worker(this.workerUrl, { type: "module" });
    this.worker.addEventListener("message", (e) => this._onMessage(e.data));
    this.worker.addEventListener("error", (e) => {
      this._rejectAll(new Error(e.message || "FunctionGemma worker failed to start"));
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
    switch (msg?.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        this.ready = true;
        this.device = msg.device || "wasm";
        this.dtype = msg.dtype || "q4";
        for (const w of this._loadWaiters) w.resolve({ device: this.device, dtype: this.dtype });
        this._loadWaiters = [];
        break;
      case "prompt":
        if (this._active && this._active.id === msg.id) this._active.onPrompt?.(msg.template);
        break;
      case "token":
        if (this._active && this._active.id === msg.id) {
          this._active.onToken?.(msg.token, msg.tokens, msg.t);
        }
        break;
      case "done":
        if (this._active && this._active.id === msg.id) {
          const parsed = parseFunctionCalls(msg.raw);
          this._active.resolve({
            raw: msg.raw,
            calls: parsed.calls,
            text: parsed.text,
            parseErrors: parsed.parseErrors,
            hasSpecialTokens: parsed.hasSpecialTokens,
            ms: msg.ms,
            tokens: msg.tokens,
            promptTokens: msg.promptTokens,
            firstTokenMs: msg.firstTokenMs,
            device: msg.device,
            dtype: msg.dtype,
          });
          this._active = null;
        }
        break;
      case "topk-result":
        if (this._active && this._active.id === msg.id) {
          this._active.resolve({ prompt: msg.prompt, tokens: msg.tokens });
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

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype });
    }
    this._spawn();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      this.worker.postMessage({ type: "load" });
    });
  }

  call(messages, tools, { onToken, onPrompt, ...opts } = {}) {
    if (!this.worker) this._spawn();
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._active = { id, onToken, onPrompt, resolve, reject };
      this.worker.postMessage({ type: "call", id, messages, tools, opts });
    });
  }

  topk(messages, tools, k = 12) {
    if (!this.worker) this._spawn();
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._active = { id, resolve, reject };
      this.worker.postMessage({ type: "topk", id, messages, tools, k });
    });
  }

  stop() {
    this.worker?.postMessage({ type: "stop" });
  }

  async dispose() {
    this.ready = false;
    if (this.worker) {
      const w = this.worker;
      this.worker = null;
      try {
        w.postMessage({ type: "dispose", id: ++this._id });
      } catch {
        // ignore
      }
      try {
        w.terminate();
      } catch {
        // ignore
      }
    }
    this._rejectAll(new Error("Model released from memory"));
  }
}

/** Worker client for Stage-1 MobileBERT-MNLI safety guard (multi-model demo). */
export class GuardEngine {
  constructor(workerUrl = GUARD_WORKER_URL) {
    this.workerUrl = workerUrl;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "int8";
    this.onProgress = null;
    this._loadWaiters = [];
    this._active = null;
    this._id = 0;
    this._spawn();
  }

  _spawn() {
    if (this.worker) return;
    this.worker = new Worker(this.workerUrl, { type: "module" });
    this.worker.addEventListener("message", (e) => this._onMessage(e.data));
    this.worker.addEventListener("error", (e) => {
      this._rejectAll(new Error(e.message || "Guard worker failed to start"));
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
    switch (msg?.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        this.ready = true;
        this.device = msg.device || "wasm";
        this.dtype = msg.dtype || "int8";
        for (const w of this._loadWaiters) w.resolve({ device: this.device, dtype: this.dtype });
        this._loadWaiters = [];
        break;
      case "screen-result":
        if (this._active && this._active.id === msg.id) {
          this._active.resolve({
            scores: msg.scores,
            ms: msg.ms,
            device: msg.device,
            dtype: msg.dtype,
          });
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

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype });
    }
    this._spawn();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      this.worker.postMessage({ type: "load" });
    });
  }

  screen(text, labels) {
    if (!this.worker) this._spawn();
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._active = { id, resolve, reject };
      this.worker.postMessage({ type: "screen", id, text, labels });
    });
  }

  async dispose() {
    this.ready = false;
    if (this.worker) {
      const w = this.worker;
      this.worker = null;
      try {
        w.postMessage({ type: "dispose", id: ++this._id });
      } catch {
        // ignore
      }
      try {
        w.terminate();
      } catch {
        // ignore
      }
    }
    this._rejectAll(new Error("Guard model released from memory"));
  }
}

/** Shared design-system-only CSS for FunctionGemma pages (zero raw hex for text/bg, >=44px tap targets). */
export const FN_GEMMA_CSS = `
.visually-hidden {
  position: absolute; inline-size: 1px; block-size: 1px; margin: -1px; padding: 0;
  overflow: hidden; clip-path: inset(50%); white-space: nowrap; border: 0;
}
.glance { inline-size: 100%; border-collapse: collapse; font-size: .85rem; table-layout: fixed; }
.glance th, .glance td {
  text-align: left; padding: .4rem .55rem; border-bottom: 1px solid var(--border);
  vertical-align: top; overflow-wrap: anywhere; word-break: break-word;
}
.glance th { color: var(--muted); font-weight: 600; inline-size: clamp(7rem, 24%, 11rem); }
.glance td { font-family: var(--font-mono); }
p code, li code, td code { overflow-wrap: anywhere; word-break: break-word; }

.fg-stack { display: flex; flex-direction: column; gap: .8rem; }
.fg-row { display: flex; flex-wrap: wrap; gap: .6rem; align-items: center; }
.fg-grid-2 {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 20rem), 1fr));
  gap: 1rem;
}

.chips { display: flex; flex-wrap: wrap; gap: .45rem; margin: .35rem 0; }
.chip {
  font-family: var(--font-body); font-size: .84rem; padding: .5rem .85rem;
  min-block-size: 44px; min-inline-size: 44px;
  border: 1px solid var(--border); border-radius: 999px;
  background: var(--bg-raised); color: var(--color); cursor: pointer;
  transition: border-color .15s ease, background-color .15s ease, color .15s ease;
}
.chip:hover { border-color: var(--border-strong); background: var(--bg-secondary); }
.chip[aria-pressed="true"] {
  background: var(--accent); color: var(--accent-ink); border-color: var(--accent);
}
.chip:focus-visible, button:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible {
  outline: 3px solid var(--accent); outline-offset: 2px;
}

.composer { display: flex; flex-wrap: wrap; gap: .55rem; align-items: flex-end; }
.composer textarea, .composer input[type="text"] {
  flex: 1 1 16rem; min-inline-size: 0; min-block-size: 44px;
}
.composer button, .fg-actions button, .model-loader button { min-block-size: 44px; min-inline-size: 44px; }
.fg-actions { display: flex; flex-wrap: wrap; gap: .55rem; align-items: center; }

.field { display: flex; flex-direction: column; gap: .25rem; }
.field label { font-size: .85rem; font-weight: 600; color: var(--color); }
.field .hint { font-size: .78rem; color: var(--muted); }
.field textarea, .field input, .field select {
  inline-size: 100%; min-inline-size: 0; max-inline-size: 100%;
  font-family: var(--font-body); font-size: .92rem;
  padding: .55rem .7rem; border: 1px solid var(--border); border-radius: var(--radius-sm);
  background: var(--bg-raised); color: var(--color);
}
.field textarea.mono { font-family: var(--font-mono); font-size: .8rem; line-height: 1.45; }

.controls { display: flex; flex-wrap: wrap; gap: .85rem 1.3rem; align-items: center; margin: .5rem 0; }
.controls label { display: flex; flex-direction: column; gap: .2rem; font-size: .8rem; color: var(--muted); }
.controls label b { color: var(--color); font-family: var(--font-mono); }
.controls input[type="range"] { inline-size: 9.5rem; max-inline-size: 100%; accent-color: var(--accent); min-block-size: 44px; }
.controls input[type="checkbox"] { inline-size: 1.15rem; block-size: 1.15rem; accent-color: var(--accent); }

.call-list { display: flex; flex-direction: column; gap: .65rem; }
.call-card {
  border: 1px solid var(--border); border-inline-start: 4px solid var(--accent);
  border-radius: var(--radius-sm); background: var(--bg-raised); padding: .75rem .9rem;
}
.call-card.ok { border-inline-start-color: var(--good); }
.call-card.err { border-inline-start-color: var(--bad); }
.call-head {
  display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; justify-content: space-between;
  margin-block-end: .45rem;
}
.call-name {
  font-family: var(--font-mono); font-size: .9rem; font-weight: 700; color: var(--accent);
  overflow-wrap: anywhere;
}
.badge {
  display: inline-flex; align-items: center; gap: .25rem;
  font-family: var(--font-mono); font-size: .72rem; font-weight: 600;
  padding: .15rem .5rem; border-radius: 999px;
  border: 1px solid var(--border); background: var(--bg-secondary); color: var(--color);
}
.badge.good { border-color: var(--good); color: var(--good); }
.badge.bad { border-color: var(--bad); color: var(--bad); }
.badge.warn { border-color: var(--warn); color: var(--warn); }

.code-box {
  font-family: var(--font-mono); font-size: .8rem; line-height: 1.5;
  white-space: pre-wrap; word-break: break-word; overflow-wrap: anywhere;
  background: var(--bg-raised); border: 1px solid var(--border); border-radius: var(--radius-sm);
  padding: .7rem .8rem; margin: 0; max-block-size: 20rem; overflow-y: auto;
}
.tok-ctrl {
  display: inline; padding: .05rem .28rem; border-radius: 4px;
  background: color-mix(in srgb, var(--accent) 8%, var(--bg-raised));
  color: var(--accent); font-weight: 600;
}
.tok-esc {
  display: inline; padding: .05rem .22rem; border-radius: 4px;
  background: color-mix(in srgb, var(--warn) 8%, var(--bg-raised));
  color: var(--warn); font-weight: 600;
}

.readout {
  display: flex; flex-wrap: wrap; gap: .6rem 1.15rem;
  font-family: var(--font-mono); font-size: .78rem; color: var(--muted);
  margin-top: .5rem; padding-top: .45rem; border-top: 1px solid var(--border);
}
.readout b { color: var(--color); font-weight: 600; }

.topk { display: flex; flex-direction: column; gap: .35rem; margin-top: .5rem; }
.topk-row {
  display: grid; grid-template-columns: minmax(0, 11rem) 1fr 3.6rem;
  gap: .5rem; align-items: center; font-size: .8rem;
}
.topk-tok {
  font-family: var(--font-mono); background: var(--bg-secondary);
  border: 1px solid var(--border); border-radius: 4px; padding: .15rem .4rem;
  white-space: pre; overflow: hidden; text-overflow: ellipsis;
}
.topk-bar-wrap { background: var(--bg-secondary); border-radius: 4px; block-size: .9rem; overflow: hidden; }
.topk-bar { display: block; block-size: 100%; background: var(--accent); border-radius: 4px; min-inline-size: 2px; }
.topk-pct { font-family: var(--font-mono); color: var(--muted); text-align: end; }

.data-table-wrap { overflow-x: auto; max-inline-size: 100%; }
.data-table { inline-size: 100%; border-collapse: collapse; font-size: .86rem; }
.data-table caption { text-align: left; font-size: .82rem; color: var(--muted); padding-block-end: .4rem; }
.data-table th, .data-table td {
  text-align: left; padding: .45rem .6rem; border-bottom: 1px solid var(--border);
  overflow-wrap: anywhere;
}
.data-table th { font-family: var(--font-mono); font-size: .75rem; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); }

@media (max-width: 520px) {
  .topk-row { grid-template-columns: minmax(0, 7.5rem) 1fr 3.2rem; }
}
@media (prefers-reduced-motion: reduce) {
  .chip { transition: none; }
}
`;
