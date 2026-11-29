// Front-end helpers for the BART-large-MNLI zero-shot pages. Owns the off-main-thread Web Worker
// handshakes (isolated Stage 1 BART + Stage 2 DeBERTa workers with single-epoch dispose/cancel
// safety), DOM-only renderers (no innerHTML), and token-only CSS (no raw hex, >=44px tap targets).

const WORKER_URL = "/web-ai-showcase/models/bart-zero-shot/worker.js";

function makeDisposedError(reason = "Model released from memory") {
  const err = new Error(reason);
  err.isDisposed = true;
  err.cancelledByEpoch = true;
  return err;
}

function el(tag, className = "", text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = String(text);
  return node;
}

export class BartZeroShotEngine {
  constructor({ workerFactory = null, workerUrl = WORKER_URL } = {}) {
    this._workerFactory = workerFactory;
    this._workerUrl = workerUrl;
    this._id = 0;
    this.onProgress = null;
    this.onCmpProgress = null;
    this.ready = false;
    this.cmpReady = false;
    this.device = "wasm";
    this.cmpDevice = "wasm";

    this._bart = this._createSlot("bart");
    this._deberta = this._createSlot("deberta");
  }

  _createSlot(kind) {
    return {
      kind,
      worker: null,
      ready: false,
      loading: false,
      device: "wasm",
      loadWaiters: [],
      pending: new Map(),
    };
  }

  _syncFlags() {
    this.ready = this._bart.ready;
    this.device = this._bart.device;
    this.cmpReady = this._deberta.ready;
    this.cmpDevice = this._deberta.device;
  }

  _ensureSlotWorker(slot) {
    if (slot.worker) return slot.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this._workerUrl, slot.kind)
      : new Worker(this._workerUrl, { type: "module" });

    worker.addEventListener("message", (e) => {
      if (slot.worker !== worker) return;
      this._onSlotMessage(slot, e.data);
    });
    worker.addEventListener("error", (e) => {
      if (slot.worker !== worker) return;
      this._teardownSlot(slot, new Error(e?.message || "Worker failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      if (slot.worker !== worker) return;
      this._teardownSlot(slot, new Error("Worker message deserialisation failed"));
    });

    slot.worker = worker;
    return worker;
  }

  _teardownSlot(slot, err, { sendDispose = false } = {}) {
    slot.ready = false;
    slot.loading = false;
    const w = slot.worker;
    slot.worker = null;
    this._syncFlags();

    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose", which: slot.kind });
        } catch {
          // Worker already closing.
        }
      }
      try {
        w.terminate();
      } catch {
        // Worker already terminated.
      }
    }

    const waiters = slot.loadWaiters;
    slot.loadWaiters = [];
    for (const waiter of waiters) waiter.reject(err);

    const pending = [...slot.pending.values()];
    slot.pending.clear();
    for (const p of pending) p.reject(err);
  }

  _onSlotMessage(slot, msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      if (slot.kind === "bart") this.onProgress?.(msg.p);
      else this.onCmpProgress?.(msg.p);
    } else if (msg.type === "cmpProgress") {
      this.onCmpProgress?.(msg.p);
    } else if (msg.type === "ready" || msg.type === "cmpReady") {
      slot.ready = true;
      slot.loading = false;
      slot.device = msg.device || "wasm";
      this._syncFlags();
      const waiters = slot.loadWaiters;
      slot.loadWaiters = [];
      for (const w of waiters) w.resolve(slot.device);
    } else if (msg.type === "result" || msg.type === "cmpResult") {
      const p = slot.pending.get(msg.id);
      if (p) {
        slot.pending.delete(msg.id);
        p.resolve(msg);
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Worker error");
      if (msg.isDisposed) err.isDisposed = true;
      if (msg.cancelledByEpoch) err.cancelledByEpoch = true;

      if (msg.id != null && slot.pending.has(msg.id)) {
        const p = slot.pending.get(msg.id);
        slot.pending.delete(msg.id);
        p.reject(err);
      } else if (!slot.ready || slot.loadWaiters.length > 0) {
        this._teardownSlot(slot, err);
      } else {
        const firstKey = slot.pending.keys().next().value;
        if (firstKey != null) {
          const p = slot.pending.get(firstKey);
          slot.pending.delete(firstKey);
          p.reject(err);
        }
      }
    }
  }

  _loadSlot(slot, messageType, onProgress, callbackProp) {
    if (onProgress) this[callbackProp] = onProgress;
    if (slot.ready && slot.worker) return Promise.resolve(slot.device);
    const worker = this._ensureSlotWorker(slot);
    return new Promise((resolve, reject) => {
      slot.loadWaiters.push({ resolve, reject });
      if (slot.loadWaiters.length === 1 && !slot.loading) {
        slot.loading = true;
        worker.postMessage({ type: messageType });
      }
    });
  }

  load(onProgress) {
    return this._loadSlot(this._bart, "load", onProgress, "onProgress");
  }

  loadCompare(onProgress) {
    return this._loadSlot(this._deberta, "loadCompare", onProgress, "onCmpProgress");
  }

  dispose(reason = "BART-large-MNLI released from memory") {
    this._teardownSlot(this._bart, makeDisposedError(reason), { sendDispose: true });
  }

  disposeCompare(reason = "DeBERTa-v3-xsmall released from memory") {
    this._teardownSlot(this._deberta, makeDisposedError(reason), { sendDispose: true });
  }

  disposeAll(reason = "Page unloading") {
    this.dispose(reason);
    this.disposeCompare(reason);
  }

  /** Classify → { text, multiLabel, scored:[{label,score}], nli:[{label,logits,probs}], classNames, ms, device }. */
  classify(text, labels, multiLabel = false) {
    if (!this._bart.ready || !this._bart.worker) {
      return Promise.reject(new Error("BART-large-MNLI is not initialised yet."));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._bart.pending.set(id, { resolve, reject });
      this._bart.worker.postMessage({ type: "run", id, text, labels, multiLabel });
    });
  }

  /** Classify with one chosen backbone ("bart" | "deberta") → { which, scored, ms, device }. */
  classifyWith(which, text, labels, multiLabel = false) {
    const isDeb = which === "deberta";
    const slot = isDeb ? this._deberta : this._bart;
    if (!slot.ready || !slot.worker) {
      return Promise.reject(
        new Error(
          isDeb
            ? "DeBERTa-v3-xsmall is not initialised yet."
            : "BART-large-MNLI is not initialised yet.",
        ),
      );
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      slot.pending.set(id, { resolve, reject });
      slot.worker.postMessage({ type: "runWith", id, which, text, labels, multiLabel });
    });
  }

  /** Contrast → { text, multiLabel, bart:{scored,ms,device,params}, deberta:{scored,ms,device,params} }. */
  async compare(text, labels, multiLabel = false) {
    if (!this._bart.ready || !this._bart.worker) {
      throw new Error("BART-large-MNLI is not initialised yet.");
    }
    if (!this._deberta.ready || !this._deberta.worker) {
      throw new Error("DeBERTa-v3-xsmall is not initialised yet.");
    }
    const bartRes = await this.classifyWith("bart", text, labels, multiLabel);
    const debRes = await this.classifyWith("deberta", text, labels, multiLabel);
    return {
      type: "cmpResult",
      text,
      multiLabel: !!multiLabel,
      bart: {
        scored: bartRes.scored,
        ms: bartRes.ms,
        device: bartRes.device,
        params: "406M",
        model: "Xenova/bart-large-mnli",
      },
      deberta: {
        scored: debRes.scored,
        ms: debRes.ms,
        device: debRes.device,
        params: "22M",
        model: "Xenova/nli-deberta-v3-xsmall",
      },
    };
  }
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

/** Parse a comma- or newline-separated list of labels into a clean, de-duped list. */
export function parseLabels(text) {
  return [...new Set(text.split(/[,\n]/).map((s) => s.trim()).filter(Boolean))];
}

/** Render the ranked label scores as bars. `scored` is sorted descending by the worker/pipeline. */
export function renderScores(container, scored, multiLabel) {
  const max = Math.max(1e-6, ...scored.map((s) => s.score));
  container.replaceChildren(...scored.map((s, i) => {
    const row = el("div", "zs-row" + (i === 0 ? " top" : ""));
    const w = (multiLabel ? s.score : s.score / max) * 100;

    const head = el("div", "zs-head");
    head.append(
      el("span", "zs-label", s.label),
      el("span", "zs-score", `${(s.score * 100).toFixed(1)}%`),
    );

    const bar = el("div", "zs-bar");
    const fill = el("span", "zs-fill");
    fill.style.inlineSize = `${w.toFixed(1)}%`;
    bar.append(fill);

    row.append(head, bar);
    return row;
  }));
}

/**
 * Render the 3-way NLI breakdown per label: for each label, a stacked bar of
 * contradiction / neutral / entailment probabilities. Entailment (the class that becomes the score) is
 * highlighted, so you can see *why* a label won — it's the one the model most entails.
 */
export function renderNLI(container, nli, classNames) {
  const entIdx = classNames.findIndex((c) => /entail/i.test(c));
  const colorFor = (name) =>
    /entail/i.test(name) ? "var(--good)" : /contradict/i.test(name) ? "var(--bad)" : "var(--muted)";

  container.replaceChildren(...nli.map((n) => {
    const row = el("div", "nli-row");
    const ent = entIdx >= 0 ? n.probs[entIdx] : 0;

    const head = el("div", "nli-head");
    head.append(
      el("span", "nli-label", n.label),
      el("span", "nli-ent", `entailment ${(ent * 100).toFixed(1)}%`),
    );

    const stack = el("div", "nli-stack");
    for (let i = 0; i < n.probs.length; i++) {
      const p = n.probs[i];
      const seg = el("span", "nli-seg");
      seg.style.inlineSize = `${(p * 100).toFixed(1)}%`;
      seg.style.background = colorFor(classNames[i]);
      seg.title = `${classNames[i]}: ${(p * 100).toFixed(1)}%`;
      stack.append(seg);
    }

    const legend = el("div", "nli-legend");
    for (let i = 0; i < classNames.length; i++) {
      legend.append(el("span", "nli-k", `${classNames[i]} ${(n.probs[i] * 100).toFixed(0)}%`));
    }

    row.append(head, stack, legend);
    return row;
  }));
}

/**
 * Render the BART-vs-DeBERTa contrast: both models' ranked scores side by side, aligned by label, with
 * each model's top pick badged and any disagreement on the winner flagged.
 */
export function renderCompare(container, cmp) {
  const order = cmp.bart.scored.map((s) => s.label);
  const bMap = new Map(cmp.bart.scored.map((s) => [s.label, s.score]));
  const dMap = new Map(cmp.deberta.scored.map((s) => [s.label, s.score]));
  const bTop = cmp.bart.scored[0]?.label;
  const dTop = cmp.deberta.scored[0]?.label;
  const agree = bTop === dTop;

  const head = el("div", "cmp-head");
  const colB = el("div", "cmp-col-h");
  colB.append(
    el("span", "cmp-name", "BART-large-MNLI"),
    el("span", "cmp-meta", `406M · ${cmp.bart.ms} ms · ${cmp.bart.device.toUpperCase()}`),
  );
  const colD = el("div", "cmp-col-h");
  colD.append(
    el("span", "cmp-name", "DeBERTa-v3-xsmall"),
    el("span", "cmp-meta", `22M · ${cmp.deberta.ms} ms · ${cmp.deberta.device.toUpperCase()}`),
  );
  head.append(colB, colD);

  const bMax = Math.max(1e-6, ...bMap.values());
  const dMax = Math.max(1e-6, ...dMap.values());

  const makeCell = (label, score, win, maxVal, fillExtraClass = "") => {
    const cell = el("div", "cmp-cell" + (win ? " win" : ""));
    const cl = el("div", "cmp-cl");
    cl.append(
      el("span", "", `${label}${win ? " ★" : ""}`),
      el("b", "", `${(score * 100).toFixed(1)}%`),
    );
    const bar = el("div", "zs-bar");
    const fill = el("span", "zs-fill" + (fillExtraClass ? ` ${fillExtraClass}` : ""));
    const widthPct = (cmp.multiLabel ? score : score / maxVal) * 100;
    fill.style.inlineSize = `${widthPct.toFixed(1)}%`;
    bar.append(fill);
    cell.append(cl, bar);
    return cell;
  };

  const rows = order.map((label) => {
    const row = el("div", "cmp-row");
    row.append(
      makeCell(label, bMap.get(label) ?? 0, label === bTop, bMax),
      makeCell(label, dMap.get(label) ?? 0, label === dTop, dMax, "deb"),
    );
    return row;
  });

  const verdict = el("p", "cmp-verdict " + (agree ? "ok" : "warn"));
  verdict.textContent = agree
    ? `Both backbones agree: top label is “${bTop}”.`
    : `Disagreement — BART picks “${bTop}”, DeBERTa picks “${dTop}”. Same NLI trick, different backbone and training data.`;

  container.replaceChildren(head, ...rows, verdict);
}

export const BARTZS_CSS = `
[hidden] { display: none !important; }
button, .button, .model-loader button, .model-loader summary, input[type="text"] {
  min-block-size: 44px;
  min-inline-size: 44px;
}
.crumbs a, footer.byline a, .inside-table a, section[aria-labelledby="ref-h"] a {
  display: inline-flex;
  align-items: center;
  min-block-size: 44px;
  min-inline-size: 44px;
  padding: 0 .25rem;
}
.check-toggle {
  display: inline-flex;
  align-items: center;
  gap: .35rem;
  min-block-size: 44px;
  padding: .15rem .75rem .15rem .2rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--bg-raised);
  font-size: .84rem;
  cursor: pointer;
}
.check-toggle input[type="checkbox"],
input[type="checkbox"] {
  appearance: none;
  -webkit-appearance: none;
  inline-size: 44px;
  block-size: 44px;
  min-inline-size: 44px;
  min-block-size: 44px;
  flex: none;
  display: inline-grid;
  place-items: center;
  margin: 0;
  border: 0;
  background: transparent;
  cursor: pointer;
}
input[type="checkbox"]::before {
  content: "";
  grid-area: 1 / 1;
  inline-size: 1.25rem;
  block-size: 1.25rem;
  border-radius: 5px;
  border: 2px solid var(--border-strong);
  background: var(--bg-raised);
  transition: background-color .14s ease, border-color .14s ease;
}
input[type="checkbox"]:checked::before {
  border-color: var(--accent);
  background: var(--accent);
}
input[type="checkbox"]:checked::after {
  content: "✓";
  grid-area: 1 / 1;
  color: var(--accent-ink);
  font-size: .85rem;
  font-weight: 700;
  line-height: 1;
}
@media (forced-colors: active) {
  input[type="checkbox"]:checked::before {
    border-color: Highlight;
    background: Highlight;
  }
  input[type="checkbox"]:checked::after {
    color: HighlightText;
  }
}
.zs-list { display: flex; flex-direction: column; gap: .5rem; margin-top: .5rem; }
.zs-row { border: 1px solid var(--border); border-radius: 8px; background: var(--bg-raised); padding: .45rem .7rem; }
.zs-row.top { border-color: var(--accent); border-inline-start: 4px solid var(--accent); }
.zs-head { display: flex; justify-content: space-between; align-items: baseline; gap: .5rem; }
.zs-label { font-size: .95rem; font-weight: 600; }
.zs-score { font-family: var(--font-mono); font-size: .78rem; color: var(--muted); }
.zs-bar { block-size: .5rem; background: var(--bg-secondary); border: 1px solid var(--border);
  border-radius: 999px; overflow: hidden; margin-top: .3rem; }
.zs-fill { display: block; block-size: 100%; background: var(--accent); }
.zs-fill.deb { background: color-mix(in srgb, var(--accent) 45%, var(--good)); }
.nli-list { display: flex; flex-direction: column; gap: .6rem; margin-top: .5rem; }
.nli-row { border: 1px solid var(--border); border-radius: 8px; background: var(--bg-raised); padding: .5rem .7rem; }
.nli-head { display: flex; justify-content: space-between; align-items: baseline; gap: .5rem; }
.nli-label { font-weight: 600; font-size: .9rem; }
.nli-ent { font-family: var(--font-mono); font-size: .76rem; color: var(--good); }
.nli-stack { display: flex; block-size: .7rem; border-radius: 999px; overflow: hidden; margin-top: .35rem;
  border: 1px solid var(--border); }
.nli-seg { display: block; block-size: 100%; }
.nli-legend { display: flex; flex-wrap: wrap; gap: .8rem; font-family: var(--font-mono); font-size: .72rem;
  color: var(--muted); margin-top: .3rem; }
.readout { display: flex; flex-wrap: wrap; gap: 1rem; font-family: var(--font-mono);
  font-size: .78rem; color: var(--muted); margin-top: .6rem; }
.readout b { color: var(--color); font-weight: 600; }
.chip { font: inherit; font-size: .82rem; min-block-size: 44px; min-inline-size: 44px;
  padding: .42rem .85rem; border-radius: 999px; border: 1px solid var(--border);
  background: var(--bg-raised); color: var(--color); cursor: pointer;
  display: inline-flex; align-items: center; justify-content: center; }
.chip:hover, .chip:focus-visible { border-color: var(--accent); }
.stage-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr));
  gap: .8rem; margin: .6rem 0; }
.stage-card { border: 1px solid var(--border); border-radius: var(--radius-sm);
  background: var(--bg-raised); padding: .8rem; min-inline-size: 0;
  display: flex; flex-direction: column; gap: .5rem; }
.stage-card h3 { margin: 0; font-size: .96rem; }
.stage-card p { margin: 0; font-size: .8rem; }
.cmp-grid { margin-top: .5rem; }
.cmp-head, .cmp-row { display: grid; grid-template-columns: 1fr 1fr; gap: .8rem; }
.cmp-row { margin-top: .5rem; }
.cmp-col-h { display: flex; flex-direction: column; gap: .1rem; padding-bottom: .3rem;
  border-bottom: 1px solid var(--border); }
.cmp-name { font-weight: 600; font-size: .9rem; }
.cmp-meta { font-family: var(--font-mono); font-size: .72rem; color: var(--muted); }
.cmp-cell { border: 1px solid var(--border); border-radius: 8px; background: var(--bg-raised); padding: .4rem .6rem; }
.cmp-cell.win { border-color: var(--accent); border-inline-start: 4px solid var(--accent); }
.cmp-cl { display: flex; justify-content: space-between; align-items: baseline; gap: .5rem; font-size: .85rem; }
.cmp-cl b { font-family: var(--font-mono); font-size: .76rem; }
.cmp-verdict { margin-top: .7rem; font-size: .85rem; padding: .5rem .7rem; border-radius: 8px;
  border: 1px solid var(--border); background: var(--bg-raised); }
.cmp-verdict.ok { border-inline-start: 4px solid var(--good); }
.cmp-verdict.warn { border-inline-start: 4px solid var(--accent); }
@media (max-width: 560px) { .cmp-head, .cmp-row { grid-template-columns: 1fr; } }
`;
