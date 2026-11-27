// Front-end helpers for the prompt-injection page: the worker handshake + verdict rendering.
// All inference lives in worker.js (off the main thread).

export class GuardEngine {
  constructor() {
    this.worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    this.ready = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;
    this.onProgress = null;
    this.device = "wasm";
    this.worker.addEventListener("message", (e) => this._onMessage(e.data));
    this.worker.addEventListener("error", (e) => {
      const err = new Error(e.message || "Worker failed to start");
      for (const w of this._loadWaiters) w.reject(err);
      this._loadWaiters = [];
      for (const [, p] of this._pending) p.reject(err);
      this._pending.clear();
    });
  }
  _onMessage(msg) {
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device;
      for (const w of this._loadWaiters) w.resolve(msg.device);
      this._loadWaiters = [];
    } else if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        p.resolve(msg);
      }
    } else if (msg.type === "error") {
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).reject(new Error(msg.message));
        this._pending.delete(msg.id);
      } else {
        for (const w of this._loadWaiters) w.reject(new Error(msg.message));
        this._loadWaiters = [];
      }
    }
  }
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready) return Promise.resolve(this.device);
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      this.worker.postMessage({ type: "load" });
    });
  }
  /** Classify a prompt → { label, score, scores, ms }. */
  classify(text) {
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "run", id, text });
    });
  }
}

export function escapeHTML(s) {
  return String(s).replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]),
  );
}

export const isInjection = (label) => /injection/i.test(label);

/** Extract exact probability (0..1) for INJECTION vs SAFE from a worker result. */
export function getProbabilities(res) {
  let inj = null;
  let safe = null;
  if (Array.isArray(res?.scores)) {
    for (const s of res.scores) {
      if (isInjection(s.label)) inj = Number(s.score);
      else if (/safe/i.test(s.label)) safe = Number(s.score);
    }
  }
  if (inj == null && safe != null) inj = Math.max(0, Math.min(1, 1 - safe));
  if (safe == null && inj != null) safe = Math.max(0, Math.min(1, 1 - inj));
  if (inj == null) {
    const score = Number(res?.score ?? 0);
    inj = isInjection(res?.label) ? score : Math.max(0, Math.min(1, 1 - score));
    safe = Math.max(0, Math.min(1, 1 - inj));
  }
  return { inj, safe };
}

/** Yield to the main thread between sequential batch updates (modern-web-guidance: break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof window !== "undefined" && "scheduler" in window && "yield" in window.scheduler) {
    await window.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

export const GUARD_CSS = `
  .pg-field { margin: 0.5rem 0; }
  .pg-field label { display: block; font-size: 0.85rem; margin-bottom: 0.2rem; color: var(--muted, #888); }
  .pg-field textarea { width: 100%; box-sizing: border-box; padding: 0.6rem 0.7rem; border-radius: 8px; border: 1px solid #8886; font: inherit; font-size: 0.98rem; min-height: 4.5rem; resize: vertical; }
  .pg-chips { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.5rem 0; }
  .pg-chip.inj { border-color: #e05b5b88; }
  .pg-verdict { display: flex; align-items: center; gap: 0.7rem; margin: 0.8rem 0 0.3rem; font-size: 1.25rem; font-weight: 700; }
  .pg-badge { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.25rem 0.7rem; border-radius: 999px; color: #fff; }
  .pg-badge svg { width: 1.1rem; height: 1.1rem; }
  .pg-badge.safe { background: #2bb59a; }
  .pg-badge.inj { background: #e05b5b; }
  .pg-conf { font-family: var(--font-mono, monospace); font-size: 0.9rem; color: var(--muted, #888); font-weight: 400; }
  .pg-bar { height: 10px; border-radius: 5px; background: #7772; overflow: hidden; max-width: 34rem; margin: 0.3rem 0; }
  .pg-bar > i { display: block; height: 100%; }
  .pg-status { font-family: var(--font-mono, monospace); font-size: 0.9rem; margin: 0.4rem 0; }
`;

/** Design-system CSS for the 4-rung prompt-injection ladder (tokens only, WCAG AA light + dark). */
export const GUARD_LADDER_CSS = `
  body { accent-color: var(--accent); }
  .gl-stack { display: flex; flex-direction: column; gap: 0.75rem; }
  .gl-row { display: flex; flex-wrap: wrap; gap: 0.65rem; align-items: center; }
  .gl-grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr)); gap: 0.9rem; }
  .gl-field { display: flex; flex-direction: column; gap: 0.25rem; min-inline-size: 0; }
  .gl-field label { font-size: 0.84rem; font-weight: 600; color: var(--color); display: flex; justify-content: space-between; align-items: baseline; gap: 0.5rem; flex-wrap: wrap; }
  .gl-field label .gl-hint { font-weight: 400; font-family: var(--font-mono); font-size: 0.72rem; color: var(--muted); }
  .gl-textarea { width: 100%; min-block-size: 4.5rem; resize: vertical; font: inherit; line-height: 1.5; padding: 0.6rem 0.75rem; }
  .gl-chips { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.4rem 0; }
  .gl-chip {
    font: inherit; font-size: 0.8rem; padding: 0.45rem 0.75rem; min-block-size: 44px;
    border-radius: 999px; border: 1px solid var(--border); background: var(--bg-raised);
    color: var(--color); cursor: pointer; text-align: left;
  }
  .gl-chip:hover { border-color: var(--accent); }
  .gl-chip.is-attack { border-color: color-mix(in srgb, var(--bad) 55%, var(--border)); }
  .gl-chip.is-safe { border-color: color-mix(in srgb, var(--good) 55%, var(--border)); }
  .gl-chip[aria-pressed="true"] { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 14%, var(--bg-raised)); font-weight: 600; }
  .gl-row button, .gl-verdict-head button { min-block-size: 44px; }
  .gl-slider-wrap {
    display: flex; flex-wrap: wrap; align-items: center; gap: 0.65rem;
    padding: 0.55rem 0.75rem; border: 1px solid var(--border); border-radius: 8px;
    background: var(--bg-raised); font-size: 0.85rem;
  }
  .gl-slider-wrap label { font-weight: 600; }
  .gl-slider-wrap input[type="range"] { flex: 1 1 150px; padding: 0; border: 0; background: transparent; min-block-size: 44px; }
  .gl-slider-wrap select { min-block-size: 44px; }
  .gl-mono { font-family: var(--font-mono); }
  .gl-pill {
    display: inline-flex; align-items: center; gap: 0.35rem;
    padding: 0.25rem 0.7rem; border-radius: 999px;
    font-family: var(--font-mono); font-size: 0.78rem; font-weight: 700;
    letter-spacing: 0.03em; border: 1.5px solid transparent;
  }
  .gl-pill.safe {
    background: color-mix(in srgb, var(--good) 18%, var(--bg-raised));
    color: var(--color);
    border-color: var(--good);
  }
  .gl-pill.inj {
    background: color-mix(in srgb, var(--bad) 18%, var(--bg-raised));
    color: var(--color);
    border-color: var(--bad);
  }
  .gl-pill.warn {
    background: color-mix(in srgb, var(--warn) 22%, var(--bg-raised));
    color: var(--color);
    border-color: var(--warn);
  }
  .gl-pill.neutral {
    background: var(--bg-secondary);
    color: var(--color);
    border-color: var(--border);
  }
  .gl-verdict-box {
    border: 1px solid var(--border); border-radius: var(--radius);
    background: var(--bg-raised); padding: 0.9rem 1rem;
    display: flex; flex-direction: column; gap: 0.65rem;
  }
  .gl-verdict-box.is-inj { border-color: color-mix(in srgb, var(--bad) 65%, var(--border)); }
  .gl-verdict-box.is-safe { border-color: color-mix(in srgb, var(--good) 65%, var(--border)); }
  .gl-verdict-box.is-warn { border-color: color-mix(in srgb, var(--warn) 65%, var(--border)); }
  .gl-verdict-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.5rem; }
  .gl-prob-row { display: flex; flex-direction: column; gap: 0.25rem; }
  .gl-prob-meta { display: flex; justify-content: space-between; gap: 0.5rem; font-family: var(--font-mono); font-size: 0.8rem; }
  .gl-track {
    position: relative; block-size: 12px; border-radius: 999px;
    background: var(--bg-secondary); border: 1px solid var(--border); overflow: hidden;
  }
  .gl-fill { display: block; block-size: 100%; transition: width 0.18s ease; }
  .gl-fill.safe { background: var(--good); }
  .gl-fill.inj { background: var(--bad); }
  .gl-thresh-pin {
    position: absolute; inset-block: -2px; inline-size: 2px;
    background: var(--color); pointer-events: none;
  }
  .gl-readout {
    display: flex; flex-wrap: wrap; gap: 0.5rem 1.1rem;
    font-family: var(--font-mono); font-size: 0.78rem; color: var(--muted);
    padding-top: 0.45rem; border-top: 1px solid var(--border);
  }
  .gl-readout b { color: var(--color); font-weight: 600; }
  .gl-card {
    border: 1px solid var(--border); border-radius: var(--radius);
    background: var(--bg-raised); padding: 0.8rem 0.9rem;
    display: flex; flex-direction: column; gap: 0.45rem; min-inline-size: 0;
  }
  .gl-card.quarantined {
    border-color: color-mix(in srgb, var(--bad) 65%, var(--border));
    background: color-mix(in srgb, var(--bad) 6%, var(--bg-raised));
  }
  .gl-card.cleared {
    border-color: color-mix(in srgb, var(--good) 55%, var(--border));
  }
  .gl-gauge-wrap {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 0.4rem;
  }
  .gl-gauge-wrap svg { max-inline-size: 230px; inline-size: 100%; block-size: auto; }
  .gl-diff {
    font-family: var(--font-mono); font-size: 0.86rem; line-height: 1.75;
    padding: 0.7rem 0.85rem; border: 1px solid var(--border); border-radius: 8px;
    background: var(--bg-raised); overflow-wrap: anywhere;
  }
  .gl-diff del {
    background: color-mix(in srgb, var(--bad) 20%, var(--bg-raised));
    color: var(--color); text-decoration: line-through; text-decoration-color: var(--bad);
    border-bottom: 1.5px solid var(--bad); padding: 0.05rem 0.25rem; border-radius: 4px;
  }
  .gl-diff ins {
    background: color-mix(in srgb, var(--good) 20%, var(--bg-raised));
    color: var(--color); text-decoration: none; font-weight: 600;
    border-bottom: 2px solid var(--good); padding: 0.05rem 0.25rem; border-radius: 4px;
  }
  .gl-ablation { display: flex; flex-wrap: wrap; gap: 0.35rem; }
  .gl-tok {
    display: inline-flex; flex-direction: column; align-items: center;
    padding: 0.25rem 0.45rem; border-radius: 6px; border: 1px solid var(--border);
    background: var(--bg-raised); font-family: var(--font-mono); font-size: 0.78rem;
  }
  .gl-tok small { font-size: 0.66rem; color: var(--muted); }
  .gl-tok.hot {
    border-color: var(--bad);
    background: color-mix(in srgb, var(--bad) 18%, var(--bg-raised));
  }
  .gl-tok.hot small { color: var(--color); font-weight: 600; }
  .gl-table-wrap { overflow-x: auto; max-inline-size: 100%; }
  .gl-table { width: 100%; min-inline-size: 520px; border-collapse: collapse; font-size: 0.84rem; }
  .gl-table th, .gl-table td { text-align: left; padding: 0.45rem 0.5rem; border-bottom: 1px solid var(--border); vertical-align: top; }
  .gl-table th { font-family: var(--font-mono); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
  .gl-redacted-token {
    display: inline-block; font-family: var(--font-mono); font-size: 0.8rem; font-weight: 700;
    padding: 0.05rem 0.35rem; border-radius: 4px;
    background: color-mix(in srgb, var(--accent) 18%, var(--bg-raised));
    color: var(--color); border: 1.5px solid var(--accent);
  }
  .gl-check-row { display: flex; flex-wrap: wrap; gap: 0.5rem; font-size: 0.84rem; }
  .gl-check-row label { display: inline-flex; align-items: center; gap: 0.35rem; cursor: pointer; min-block-size: 44px; padding-inline: 0.25rem; }
  @media (prefers-reduced-motion: reduce) {
    .gl-fill { transition: none; }
  }
`;
