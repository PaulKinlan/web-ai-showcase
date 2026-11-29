// Comprehensive browser-free unit & behavioral tests for Workflow Model Pack Bar
// (lib/model-loader.js + public/styles.css — Shard W1 workflow-pack-core).

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const LOADER_SRC = readFileSync(join(ROOT, "lib", "model-loader.js"), "utf8");
const STYLES_CSS = readFileSync(join(ROOT, "public", "styles.css"), "utf8");

// ── Minimal browser-free DOM + IDB/CacheStorage test harness ────────────────────────────────────

class FakeClassList {
  #set = new Set();
  #el;
  constructor(el) {
    this.#el = el;
  }
  syncFromString(str) {
    this.#set = new Set(String(str || "").trim().split(/\s+/).filter(Boolean));
  }
  #commit() {
    this.#el._attrs.set("class", [...this.#set].join(" "));
  }
  add(...cls) {
    for (const c of cls) if (c) this.#set.add(c);
    this.#commit();
  }
  remove(...cls) {
    for (const c of cls) this.#set.delete(c);
    this.#commit();
  }
  toggle(c, force) {
    if (force === true) this.#set.add(c);
    else if (force === false) this.#set.delete(c);
    else if (this.#set.has(c)) this.#set.delete(c);
    else this.#set.add(c);
    this.#commit();
    return this.#set.has(c);
  }
  contains(c) {
    return this.#set.has(c);
  }
}

class FakeElement {
  constructor(tagName, ownerDocument) {
    this.tagName = tagName.toUpperCase();
    this.ownerDocument = ownerDocument;
    this.parentNode = null;
    this.children = [];
    this.childNodes = [];
    this._attrs = new Map();
    this.classList = new FakeClassList(this);
    this._listeners = new Map();
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.open = false;
    this.type = "";
    this.dataset = new Proxy({}, {
      get: (_, prop) => {
        const attr = "data-" + String(prop).replace(/[A-Z]/g, (m) => "-" + m.toLowerCase());
        return this._attrs.get(attr);
      },
      set: (_, prop, val) => {
        const attr = "data-" + String(prop).replace(/[A-Z]/g, (m) => "-" + m.toLowerCase());
        this._attrs.set(attr, String(val));
        return true;
      },
    });
    if (this.tagName === "MODEL-DOWNLOAD-STATUS") {
      this.snapshot = null;
      this.reset = () => {
        this.snapshot = null;
      };
      this.update = (snap) => {
        this.snapshot = snap;
      };
    }
  }
  get id() {
    return this._attrs.get("id") || "";
  }
  set id(v) {
    this._attrs.set("id", String(v));
  }
  get className() {
    return this._attrs.get("class") || "";
  }
  set className(v) {
    this.classList.syncFromString(v);
    this._attrs.set("class", String(v));
  }
  get isConnected() {
    let cur = this;
    while (cur) {
      if (cur === this.ownerDocument?.body) return true;
      cur = cur.parentNode;
    }
    return false;
  }
  get nextSibling() {
    if (!this.parentNode) return null;
    const idx = this.parentNode.children.indexOf(this);
    return idx >= 0 ? this.parentNode.children[idx + 1] ?? null : null;
  }
  get textContent() {
    return this.childNodes.map((n) => (typeof n === "string" ? n : n.textContent)).join("");
  }
  set textContent(v) {
    for (const c of this.children) c.parentNode = null;
    this.children = [];
    this.childNodes = v === "" || v == null ? [] : [String(v)];
  }
  setAttribute(name, value) {
    const val = String(value);
    this._attrs.set(name, val);
    if (name === "class") this.classList.syncFromString(val);
    if (name === "hidden") this.hidden = true;
    if (name === "open") this.open = true;
  }
  getAttribute(name) {
    return this._attrs.has(name) ? this._attrs.get(name) : null;
  }
  hasAttribute(name) {
    return this._attrs.has(name);
  }
  removeAttribute(name) {
    this._attrs.delete(name);
    if (name === "hidden") this.hidden = false;
    if (name === "open") this.open = false;
  }
  append(...nodes) {
    for (const n of nodes) {
      if (n == null) continue;
      if (typeof n === "string") {
        this.childNodes.push(n);
      } else {
        if (n.parentNode) n.remove();
        n.parentNode = this;
        this.children.push(n);
        this.childNodes.push(n);
      }
    }
  }
  insertBefore(node, ref) {
    if (!ref) {
      this.append(node);
      return node;
    }
    if (node.parentNode) node.remove();
    node.parentNode = this;
    const idx = this.children.indexOf(ref);
    const nodeIdx = this.childNodes.indexOf(ref);
    if (idx >= 0) this.children.splice(idx, 0, node);
    else this.children.push(node);
    if (nodeIdx >= 0) this.childNodes.splice(nodeIdx, 0, node);
    else this.childNodes.push(node);
    return node;
  }
  replaceChildren(...nodes) {
    for (const c of this.children) c.parentNode = null;
    this.children = [];
    this.childNodes = [];
    this.append(...nodes);
  }
  remove() {
    if (!this.parentNode) return;
    this.parentNode.children = this.parentNode.children.filter((c) => c !== this);
    this.parentNode.childNodes = this.parentNode.childNodes.filter((c) => c !== this);
    this.parentNode = null;
  }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }
  removeEventListener(type, fn) {
    this._listeners.get(type)?.delete(fn);
  }
  dispatchEvent(event) {
    event.target = event.target ?? this;
    event.currentTarget = this;
    for (const fn of [...(this._listeners.get(event.type) || [])]) fn(event);
    return true;
  }
  click() {
    if (this.disabled) return;
    this.dispatchEvent({ type: "click", target: this });
  }
  _matchesSimple(sel) {
    let rest = sel.trim();
    const attrMatches = [...rest.matchAll(/\[([^\]=]+)(?:="([^"]*)")?\]/g)];
    for (const m of attrMatches) {
      const [, attr, val] = m;
      if (val !== undefined) {
        if (this.getAttribute(attr) !== val) return false;
      } else if (!this.hasAttribute(attr)) {
        return false;
      }
    }
    rest = rest.replace(/\[[^\]]+\]/g, "");
    const idMatch = rest.match(/#([a-z0-9_-]+)/i);
    if (idMatch && this.id !== idMatch[1]) return false;
    rest = rest.replace(/#[a-z0-9_-]+/gi, "");
    const classes = [...rest.matchAll(/\.([a-z0-9_:-]+)/gi)].map((m) => m[1]);
    for (const cls of classes) {
      if (!this.classList.contains(cls)) return false;
    }
    rest = rest.replace(/\.[a-z0-9_:-]+/gi, "");
    if (rest && this.tagName !== rest.toUpperCase()) return false;
    return true;
  }
  _matchesChain(selector) {
    const groups = selector.split(",").map((s) => s.trim()).filter(Boolean);
    return groups.some((group) => {
      const parts = group.split(/\s+/);
      if (!this._matchesSimple(parts.at(-1))) return false;
      let cur = this.parentNode;
      for (let i = parts.length - 2; i >= 0; i--) {
        while (cur && !cur._matchesSimple(parts[i])) cur = cur.parentNode;
        if (!cur) return false;
        cur = cur.parentNode;
      }
      return true;
    });
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (node) => {
      for (const child of node.children) {
        if (child._matchesChain(selector)) out.push(child);
        walk(child);
      }
    };
    walk(this);
    return out;
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}

function createFakeDocument() {
  const doc = {
    createElement(tag) {
      return new FakeElement(tag, doc);
    },
    getElementById(id) {
      return doc.body.querySelector(`#${id}`);
    },
    querySelector(sel) {
      return doc.body.querySelector(sel);
    },
    querySelectorAll(sel) {
      return doc.body.querySelectorAll(sel);
    },
  };
  doc.body = new FakeElement("body", doc);
  return doc;
}

// lib/model-download-status.mjs extends HTMLElement at module evaluation time; provide FakeElement
// before importing lib/model-loader.js in browser-free Node tests (same pattern as test/site-shell.test.mjs).
if (typeof globalThis.HTMLElement === "undefined") {
  globalThis.HTMLElement = FakeElement;
}
const {
  computePackProgress,
  createModelLoader,
  createModelPack,
  deriveModelShortLabel,
  derivePackState,
  formatPackMB,
  runWithConcurrency,
} = await import("../lib/model-loader.js");

async function waitFor(predicate, maxTicks = 60, intervalMs = 10) {
  for (let i = 0; i < maxTicks; i++) {
    if (predicate()) return true;
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  return predicate();
}

async function withEnv({ records = {}, fetchImpl = null, hasWebGPU = false } = {}, fn) {
  const prevDoc = globalThis.document;
  const prevHtmlEl = globalThis.HTMLElement;
  const prevSelf = globalThis.self;
  const prevIdb = globalThis.indexedDB;
  const prevCaches = globalThis.caches;
  const prevFetch = globalThis.fetch;
  const prevNavigator = globalThis.navigator;

  const doc = createFakeDocument();
  const storeMap = new Map(Object.entries(records));

  globalThis.document = doc;
  globalThis.HTMLElement = FakeElement;
  globalThis.self = globalThis;
  globalThis.indexedDB = {
    open: () => {
      const req = {};
      queueMicrotask(() => {
        req.result = {
          close() {},
          transaction: () => {
            const tx = {
              objectStore: () => ({
                get: (key) => {
                  const r = {};
                  queueMicrotask(() => {
                    r.result = storeMap.has(key) ? storeMap.get(key) : undefined;
                    r.onsuccess?.();
                    queueMicrotask(() => tx.oncomplete?.());
                  });
                  return r;
                },
                put: (rec) => {
                  storeMap.set(rec.key, rec);
                  queueMicrotask(() => tx.oncomplete?.());
                },
                delete: (key) => {
                  storeMap.delete(key);
                  queueMicrotask(() => tx.oncomplete?.());
                },
              }),
            };
            return tx;
          },
        };
        req.onsuccess?.();
      });
      return req;
    },
  };
  globalThis.caches = {
    keys: async () => [],
  };
  globalThis.fetch = fetchImpl || (async () => ({ ok: false, json: async () => ({}) }));
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: hasWebGPU
      ? { gpu: { requestAdapter: async () => ({ name: "MockGPU" }) } }
      : {},
  });

  try {
    return await fn(doc, storeMap);
  } finally {
    if (prevDoc === undefined) delete globalThis.document;
    else globalThis.document = prevDoc;
    if (prevHtmlEl === undefined) delete globalThis.HTMLElement;
    else globalThis.HTMLElement = prevHtmlEl;
    if (prevSelf === undefined) delete globalThis.self;
    else globalThis.self = prevSelf;
    if (prevIdb === undefined) delete globalThis.indexedDB;
    else globalThis.indexedDB = prevIdb;
    if (prevCaches === undefined) delete globalThis.caches;
    else globalThis.caches = prevCaches;
    if (prevFetch === undefined) delete globalThis.fetch;
    else globalThis.fetch = prevFetch;
    Object.defineProperty(globalThis, "navigator", {
      configurable: true,
      value: prevNavigator,
    });
  }
}

// ── 1. Static Hygiene & CSS Design System Contract ──────────────────────────────────────────────

test("lib/model-loader.js has zero .innerHTML and public/styles.css ships token-only .model-pack-bar styles", () => {
  assert.doesNotMatch(LOADER_SRC, /\.innerHTML\b/, "lib/model-loader.js must never use .innerHTML");
  assert.match(STYLES_CSS, /\.model-pack-bar\s*\{/);
  assert.match(STYLES_CSS, /\.model-pack-bar\[data-pack-state="ready"\]/);
  assert.match(STYLES_CSS, /\.model-pack-bar\[data-pack-state="partial-error"\]/);
  assert.match(STYLES_CSS, /\.model-pack-bar\s+button\s*\{[\s\S]*min-block-size:\s*2\.75rem;[\s\S]*min-inline-size:\s*2\.75rem;/);
  assert.match(STYLES_CSS, /html body \.model-loader\.model-loader-pack-tucked\[data-pack-tucked="true"\]/);
  assert.match(STYLES_CSS, /html body \[data-pack-grid-tucked="true"\]/);
  assert.match(STYLES_CSS, /font-variant-numeric:\s*tabular-nums;/);
});

// ── 2. Pure Helpers: formatPackMB, deriveModelShortLabel, runWithConcurrency ────────────────────

test("formatPackMB formats decimal MB cleanly without floating-point artifacts", () => {
  assert.equal(formatPackMB(44.3 + 7), "51.3");
  assert.equal(formatPackMB(23 + 23), "46");
  assert.equal(formatPackMB(80.3 + 24), "104");
  assert.equal(formatPackMB(0.3), "0.3");
  assert.equal(formatPackMB(0), "");
  assert.equal(formatPackMB(NaN), "");
});

test("deriveModelShortLabel extracts clean stage labels from explicit opts, wrapper titles, or modelId", async () => {
  await withEnv({}, (doc) => {
    const box1 = doc.createElement("div");
    const lbl1 = doc.createElement("p");
    lbl1.className = "mm-loader-label";
    lbl1.textContent = "Stage 1 · ORMBG (IS-Net 1024² · 44.3 MB WASM q8)";
    const m1 = doc.createElement("div");
    box1.append(lbl1, m1);

    assert.equal(
      deriveModelShortLabel({ modelId: "onnx-community/ormbg-ONNX" }, m1),
      "ORMBG",
    );
    assert.equal(
      deriveModelShortLabel({ modelId: "onnx-community/ormbg-ONNX" }, m1, "Custom Cutout"),
      "Custom Cutout",
    );

    // Rejects plural section header when mount sits directly under <section>
    const sec = doc.createElement("section");
    const h2 = doc.createElement("h2");
    h2.textContent = "1. Initialise Both Models";
    const m2 = doc.createElement("div");
    sec.append(h2, m2);
    assert.equal(
      deriveModelShortLabel({ modelId: "Xenova/all-MiniLM-L6-v2" }, m2),
      "all-MiniLM-L6-v2",
    );
  });
});

test("runWithConcurrency enforces max=2 bound across 4 tasks, preserves order, and isolates failures", async () => {
  let active = 0;
  let peak = 0;
  const started = [];

  const results = await runWithConcurrency(["a", "b", "c", "d"], 2, async (item, idx) => {
    active++;
    peak = Math.max(peak, active);
    started.push(item);
    await new Promise((r) => setTimeout(r, idx === 0 ? 30 : 12));
    active--;
    if (item === "b") throw new Error("stage-b-boom");
    return item.toUpperCase();
  });

  assert.equal(peak, 2, "must never exceed bounded concurrency limit of 2");
  assert.deepEqual(started, ["a", "b", "c", "d"]);
  assert.equal(results[0].status, "fulfilled");
  assert.equal(results[0].value, "A");
  assert.equal(results[1].status, "rejected");
  assert.match(results[1].reason.message, /stage-b-boom/);
  assert.equal(results[2].status, "fulfilled");
  assert.equal(results[2].value, "C");
  assert.equal(results[3].status, "fulfilled");
  assert.equal(results[3].value, "D");
});

// ── 3. Pure Weighted Progress & Pack State Machine Reducers ─────────────────────────────────────

function mockSnap(overrides = {}) {
  const state = overrides.state || "download-required";
  const operation = overrides.operation ?? null;
  const isBusy =
    overrides.isBusy ??
    (state === "downloading" || state === "initialising" ||
      operation === "releasing" || operation === "clearing" || operation === "updating");
  return {
    id: overrides.id || "ldr-1",
    label: overrides.label || "Model",
    model: { modelId: overrides.modelId || "org/model", sizeMB: overrides.sizeMB ?? 50 },
    state,
    operation,
    sizeMB: overrides.sizeMB ?? 50,
    canDispose: overrides.canDispose ?? true,
    hasUpdate: overrides.hasUpdate ?? false,
    isBusy,
    isChecking: state === "checking" && (!operation || operation === "checking"),
    isReady: state === "ready" && !isBusy,
    isError: state === "error" || state === "check-timeout",
    isUnsupported: state === "unsupported",
    isReleased: state === "released",
    progress: overrides.progress || { ratio: state === "ready" ? 1 : 0, loadedBytes: 0, totalBytes: null },
  };
}

test("computePackProgress weights by sizeMB, handles equal fallback, indeterminate, and metadata spike guard", () => {
  // Size-weighted: 80 MB at 50% + 20 MB ready (100%) => (40 + 20) / 100 = 60% (not 75% equal mean)
  const weighted = computePackProgress([
    mockSnap({ id: "a", state: "downloading", sizeMB: 80, progress: { ratio: 0.5, loadedBytes: 40e6, totalBytes: 80e6 } }),
    mockSnap({ id: "b", state: "ready", sizeMB: 20, progress: { ratio: 1 } }),
  ]);
  assert.equal(weighted.percent, 60);
  assert.equal(weighted.indeterminate, false);
  assert.equal(weighted.totalMB, 100);

  // Equal weight fallback when no sizeMB declared
  const equal = computePackProgress([
    mockSnap({ id: "a", state: "ready", sizeMB: null, progress: { ratio: 1 } }),
    mockSnap({ id: "b", state: "downloading", sizeMB: null, progress: { ratio: 0.2 } }),
  ]);
  assert.equal(equal.percent, 60);

  // Honest indeterminate when all active loaders have null ratio and 0 ready
  const indet = computePackProgress([
    mockSnap({ id: "a", state: "downloading", sizeMB: 25, progress: { ratio: null } }),
    mockSnap({ id: "b", state: "download-required", sizeMB: 25, progress: { ratio: 0 } }),
  ]);
  assert.equal(indet.indeterminate, true);
  assert.equal(indet.percent, null);

  // Early 1 KB config.json does not spike a 44 MB model to 99% before .onnx initiates
  const metaSpike = computePackProgress([
    mockSnap({
      id: "a",
      state: "downloading",
      sizeMB: 44.3,
      progress: {
        ratio: 0.99,
        loadedBytes: 1024,
        totalBytes: 1024,
        knownSoFar: true,
        runtimeOwned: false,
        fileNames: ["config.json"],
      },
    }),
    mockSnap({ id: "b", state: "download-required", sizeMB: 7 }),
  ]);
  assert.ok(metaSpike.percent <= 2, `metadata-only file must not inflate combined %, got ${metaSpike.percent}%`);

  // Never claims 100% while another stage is queued
  const capped = computePackProgress(
    [
      mockSnap({ id: "a", state: "ready", sizeMB: 99, progress: { ratio: 1 } }),
      mockSnap({ id: "b", state: "downloading", sizeMB: 1, progress: { ratio: 0.999 } }),
    ],
    { batchActive: "download" },
  );
  assert.equal(capped.percent, 99);
});

test("derivePackState covers checking, actionable (all/remaining/load/update), busy, ready, partial-error, unsupported", () => {
  // checking never offers a Download CTA
  const checking = derivePackState([
    mockSnap({ id: "a", state: "checking", operation: "checking" }),
    mockSnap({ id: "b", state: "download-required" }),
  ]);
  assert.equal(checking.state, "checking");
  assert.equal(checking.primaryAction, null);
  assert.match(checking.statusText, /Checking 2 workflow models in local cache/);

  // actionable: all fresh downloads
  const allDl = derivePackState([
    mockSnap({ id: "a", label: "ORMBG", state: "download-required", sizeMB: 44.3 }),
    mockSnap({ id: "b", label: "MODNet", state: "download-required", sizeMB: 7 }),
  ]);
  assert.equal(allDl.state, "actionable");
  assert.equal(allDl.primaryAction.label, "Download all (2 models · ~51.3 MB)");
  assert.equal(allDl.chips[0].badgeText, "↓ 44.3 MB");

  // actionable: 1 ready + 1 remaining counts ONLY remaining MB
  const rem = derivePackState([
    mockSnap({ id: "a", label: "ORMBG", state: "ready", sizeMB: 44.3 }),
    mockSnap({ id: "b", label: "MODNet", state: "download-required", sizeMB: 7 }),
  ]);
  assert.equal(rem.state, "actionable");
  assert.equal(rem.primaryAction.label, "Download remaining (1 of 2 · ~7 MB)");
  assert.deepEqual(rem.primaryAction.targetIndices, [1]);

  // actionable: all released -> Load all into memory (0 B)
  const released = derivePackState([
    mockSnap({ id: "a", state: "released", sizeMB: 44.3 }),
    mockSnap({ id: "b", state: "released", sizeMB: 7 }),
  ]);
  assert.equal(released.state, "actionable");
  assert.equal(released.primaryAction.label, "Load all into memory (0 B)");
  assert.equal(released.chips[0].badgeText, "✓ Cached");

  // ready without updates
  const ready = derivePackState([
    mockSnap({ id: "a", state: "ready", sizeMB: 44.3, canDispose: true }),
    mockSnap({ id: "b", state: "ready", sizeMB: 7, canDispose: true }),
  ]);
  assert.equal(ready.state, "ready");
  assert.equal(ready.statusText, "✓ All 2 workflow models ready");
  assert.equal(ready.metaText, "~51.3 MB cached");
  assert.equal(ready.primaryAction, null);

  // ready with optional update available
  const readyUpdate = derivePackState([
    mockSnap({ id: "a", state: "ready", sizeMB: 44.3, hasUpdate: true }),
    mockSnap({ id: "b", state: "ready", sizeMB: 7, hasUpdate: false }),
  ]);
  assert.equal(readyUpdate.state, "ready");
  assert.equal(readyUpdate.primaryAction.kind, "update");
  assert.equal(readyUpdate.primaryAction.label, "Update all (1)");
  assert.deepEqual(readyUpdate.primaryAction.targetIndices, [0]);

  // partial-error reveals failing index
  const partialErr = derivePackState([
    mockSnap({ id: "a", state: "ready", sizeMB: 44.3 }),
    mockSnap({ id: "b", state: "error", sizeMB: 7 }),
  ]);
  assert.equal(partialErr.state, "partial-error");
  assert.equal(partialErr.statusText, "1 of 2 ready · 1 failed");
  assert.equal(partialErr.primaryAction.label, "Retry failed (1)");
  assert.equal(partialErr.revealIndices.has(1), true);
  assert.equal(partialErr.revealIndices.has(0), false);

  // unsupported reveals unsupported index and never fakes ready
  const unsup = derivePackState([
    mockSnap({ id: "a", state: "unsupported", sizeMB: 100 }),
    mockSnap({ id: "b", state: "unsupported", sizeMB: 50 }),
  ]);
  assert.equal(unsup.state, "unsupported");
  assert.equal(unsup.primaryAction, null);
  assert.equal(unsup.revealIndices.has(0), true);
  assert.equal(unsup.revealIndices.has(1), true);
});

// ── 4. Auto-Grouping & Exclusion Rules (Single-Model, Hidden Tabs, Opt-Out, Disconnected) ───────

test("single-model page NEVER mounts .model-pack-bar and leaves .model-loader untucked", async () => {
  await withEnv({}, async (doc) => {
    const mount = doc.createElement("div");
    doc.body.append(mount);
    const ldr = createModelLoader({
      mount,
      model: { modelId: "onnx-community/ormbg-ONNX", runtime: "transformers.js", dtype: "q8", sizeMB: 44.3 },
      load: async () => ({ ok: true }),
    });
    await waitFor(() => ldr.getSnapshot().state === "download-required");
    assert.equal(doc.querySelector(".model-pack-bar"), null, "single-model page must never render .model-pack-bar");
    assert.equal(mount.querySelector(".model-loader").hasAttribute("data-pack-tucked"), false);
  });
});

test("hidden inactive tabs (ai-lens pattern) and group:false opt-out do NOT trigger auto-pack", async () => {
  await withEnv({}, async (doc) => {
    // 1 visible + 2 hidden mounts (exact ai-lens layout)
    const m1 = doc.createElement("div");
    const m2 = doc.createElement("div");
    m2.setAttribute("hidden", "");
    const hiddenWrap = doc.createElement("div");
    hiddenWrap.hidden = true;
    const m3 = doc.createElement("div");
    hiddenWrap.append(m3);
    doc.body.append(m1, m2, hiddenWrap);

    const l1 = createModelLoader({ mount: m1, model: { modelId: "org/depth", sizeMB: 28 }, load: async () => ({}) });
    const l2 = createModelLoader({ mount: m2, model: { modelId: "org/yolos", sizeMB: 30 }, load: async () => ({}) });
    const l3 = createModelLoader({ mount: m3, model: { modelId: "org/table", sizeMB: 30 }, load: async () => ({}) });

    await waitFor(() => l1.getSnapshot().state === "download-required" && l2.getSnapshot().state === "download-required" && l3.getSnapshot().state === "download-required");
    assert.equal(doc.querySelector(".model-pack-bar"), null, "hidden inactive tab loaders must not auto-pack");

    // group: false opt-out on 2nd visible loader also prevents auto-pack
    const m4 = doc.createElement("div");
    doc.body.append(m4);
    const l4 = createModelLoader({
      mount: m4,
      group: false,
      model: { modelId: "org/opted-out", sizeMB: 10 },
      load: async () => ({}),
    });
    await waitFor(() => l4.getSnapshot().state === "download-required");
    assert.equal(doc.querySelector(".model-pack-bar"), null, "group:false loader must not auto-pack");
  });
});

test("sequential disconnected mounts (validate-central-loader pattern) never trigger stale auto-pack", async () => {
  await withEnv({}, async (doc) => {
    const m1 = doc.createElement("div");
    doc.body.append(m1);
    const l1 = createModelLoader({ mount: m1, model: { modelId: "probe/1", sizeMB: 10 }, load: async () => ({}) });
    await waitFor(() => l1.getSnapshot().state === "download-required");
    m1.remove();

    const m2 = doc.createElement("div");
    doc.body.append(m2);
    const l2 = createModelLoader({ mount: m2, model: { modelId: "probe/2", sizeMB: 10 }, load: async () => ({}) });
    await waitFor(() => l2.getSnapshot().state === "download-required");
    assert.equal(doc.querySelector(".model-pack-bar"), null, "disconnected mount must be pruned from registry");
  });
});

// ── 5. Full End-to-End Multi-Model Auto-Pack Lifecycle ──────────────────────────────────────────

test("2-model grid auto-pack: checking -> Download all -> weighted progress -> 1-line ready -> Release all -> Load all (0 B) -> Clear all", async () => {
  await withEnv({}, async (doc) => {
    const panel = doc.createElement("section");
    panel.className = "panel";
    const grid = doc.createElement("div");
    grid.className = "mm-loaders";

    const box1 = doc.createElement("div");
    box1.className = "mm-loader-box";
    const lbl1 = doc.createElement("p");
    lbl1.className = "mm-loader-label";
    lbl1.textContent = "Stage 1 · ORMBG (IS-Net 1024² · 44.3 MB WASM q8)";
    const mount1 = doc.createElement("div");
    mount1.id = "loader-ormbg";
    box1.append(lbl1, mount1);

    const box2 = doc.createElement("div");
    box2.className = "mm-loader-box";
    const lbl2 = doc.createElement("p");
    lbl2.className = "mm-loader-label";
    lbl2.textContent = "Stage 2 · MODNet (~7 MB WASM q8)";
    const mount2 = doc.createElement("div");
    mount2.id = "loader-modnet";
    box2.append(lbl2, mount2);

    grid.append(box1, box2);
    panel.append(grid);
    doc.body.append(panel);

    let resolve1 = null;
    let resolve2 = null;
    let emit1 = null;
    let emit2 = null;
    let loads1 = 0;
    let loads2 = 0;
    let disposes1 = 0;
    let disposes2 = 0;

    const l1 = createModelLoader({
      mount: mount1,
      model: { modelId: "onnx-community/ormbg-ONNX", runtime: "transformers.js", dtype: "q8", sizeMB: 44.3 },
      load: async (onProgress) => {
        loads1++;
        emit1 = onProgress;
        if (loads1 === 1) {
          await new Promise((r) => { resolve1 = r; });
        }
        return { stage: 1, loads1 };
      },
      dispose: async () => { disposes1++; },
    });

    const l2 = createModelLoader({
      mount: mount2,
      model: { modelId: "Xenova/modnet", runtime: "transformers.js", dtype: "q8", sizeMB: 7 },
      load: async (onProgress) => {
        loads2++;
        emit2 = onProgress;
        if (loads2 === 1) {
          await new Promise((r) => { resolve2 = r; });
        }
        return { stage: 2, loads2 };
      },
      dispose: async () => { disposes2++; },
    });

    // Wait for auto-pack mount before .mm-loaders and settle to actionable
    await waitFor(() => doc.querySelector(".model-pack-bar")?.dataset.packState === "actionable");
    const bar = doc.querySelector(".model-pack-bar");
    assert.ok(bar, "auto-pack bar must mount for 2 visible loaders");
    assert.ok(bar.parentNode === panel, "bar must mount before .mm-loaders inside panel, not squeezed inside .mm-loader-box");
    assert.ok(bar.nextSibling === grid, "bar must sit immediately before the shared loader grid");

    // Individual <model-download-status> elements remain in DOM while boxes/grid are cleanly tucked
    assert.equal(doc.querySelectorAll("model-download-status").length, 2);
    assert.equal(grid.getAttribute("data-pack-grid-tucked"), "true");
    assert.equal(box1.getAttribute("data-pack-box-tucked"), "true");
    assert.equal(box2.getAttribute("data-pack-box-tucked"), "true");
    assert.equal(mount1.querySelector(".model-loader").getAttribute("data-pack-tucked"), "true");

    // Stage chips + 1-click primary CTA
    const chips = bar.querySelectorAll(".model-pack-chip");
    assert.equal(chips.length, 2);
    assert.match(chips[0].textContent, /1\.ORMBG.*44\.3 MB/);
    assert.match(chips[1].textContent, /2\.MODNet.*7 MB/);
    const primaryBtn = bar.querySelector(".model-pack-primary");
    assert.equal(primaryBtn.hidden, false);
    assert.equal(primaryBtn.textContent, "Download all (2 models · ~51.3 MB)");

    // Click "Download all" -> starts BOTH loaders and drives live weighted progress
    primaryBtn.click();
    await waitFor(() => Boolean(emit1 && emit2));
    assert.equal(bar.dataset.packState, "busy");
    assert.equal(bar.querySelector(".model-pack-progress-wrap").hidden, false);
    assert.equal(bar.querySelector(".model-pack-stages").hidden, true, "stage list stays tucked during busy download unless expanded");

    emit1({ status: "initiate", file: "onnx/model_quantized.onnx", total: 1000 });
    emit1({ status: "progress", file: "onnx/model_quantized.onnx", loaded: 500, total: 1000 });
    emit2({ status: "initiate", file: "onnx/model_quantized.onnx", total: 1000 });
    emit2({ status: "progress", file: "onnx/model_quantized.onnx", loaded: 1000, total: 1000 });
    emit2({ status: "done", file: "onnx/model_quantized.onnx" });

    // Weighted: (44.3 * 0.5 + 7 * 0.99) / 51.3 ≈ 57%
    const pctNum = parseInt(bar.querySelector(".model-pack-pct").textContent, 10);
    assert.ok(pctNum >= 50 && pctNum <= 62, `expected size-weighted progress ~57%, got ${pctNum}%`);
    assert.match(bar.querySelector(".model-pack-status").textContent, /Downloading workflow · 0 of 2 ready/);

    // Complete Stage 1 & Stage 2 -> auto-collapses into sleek 1-line ready bar
    resolve1();
    resolve2();
    await waitFor(() => bar.dataset.packState === "ready");
    assert.equal(bar.querySelector(".model-pack-status").textContent, "✓ All 2 workflow models ready");
    assert.equal(bar.querySelector(".model-pack-meta").textContent, "~51.3 MB cached");
    assert.equal(bar.querySelector(".model-pack-stages").hidden, true, "chips collapse in 1-line ready bar");
    assert.equal(bar.querySelector(".model-pack-release").hidden, false, "Release all visible when loaders expose dispose");
    assert.equal(bar.querySelector(".model-pack-toggle").textContent, "Models & memory ▾");
    assert.equal(grid.getAttribute("data-pack-grid-tucked"), "true");

    // Click "Release all" -> disposes both cleanly, zero .status.err, offers Load all into memory (0 B)
    bar.querySelector(".model-pack-release").click();
    await waitFor(() => bar.dataset.packState === "actionable");
    assert.equal(disposes1, 1);
    assert.equal(disposes2, 1);
    assert.equal(doc.querySelectorAll(".status.err").length, 0, "zero .status.err flash on Release all");
    assert.equal(primaryBtn.textContent, "Load all into memory (0 B)");

    // Click "Load all into memory (0 B)" -> reloads both from cache (no re-download) -> back to ready
    primaryBtn.click();
    await waitFor(() => bar.dataset.packState === "ready");
    assert.equal(loads1, 2);
    assert.equal(loads2, 2);
    assert.equal(l1.getSnapshot().isReady, true);
    assert.equal(l2.getSnapshot().isReady, true);

    // Click "Models & memory ▾" -> expands drawer + untucks individual cards + exposes memory diagnostics + Clear all
    const toggleBtn = bar.querySelector(".model-pack-toggle");
    toggleBtn.click();
    assert.equal(toggleBtn.getAttribute("aria-expanded"), "true");
    assert.equal(bar.querySelector(".model-pack-drawer").hidden, false);
    assert.ok(bar.querySelector("model-memory-diagnostics"), "drawer exposes <model-memory-diagnostics>");
    assert.equal(grid.hasAttribute("data-pack-grid-tucked"), false, "individual grid untucked when expanded");
    assert.equal(box1.hasAttribute("data-pack-box-tucked"), false);

    // Safe inline confirm for Clear all cached models (Cancel preserves ready; Confirm clears both)
    const clearBtn = bar.querySelector(".model-pack-clear");
    clearBtn.click();
    assert.equal(bar.querySelector(".model-pack-clear-confirm").hidden, false);
    bar.querySelector(".model-pack-confirm-no").click();
    assert.equal(bar.querySelector(".model-pack-clear-confirm").hidden, true);
    assert.equal(bar.dataset.packState, "ready");

    clearBtn.click();
    bar.querySelector(".model-pack-confirm-yes").click();
    await waitFor(() => bar.dataset.packState === "actionable" && l1.getSnapshot().state === "download-required" && l2.getSnapshot().state === "download-required");
    assert.equal(disposes1, 2);
    assert.equal(disposes2, 2);
    assert.equal(primaryBtn.textContent, "Download all (2 models · ~51.3 MB)");
  });
});

test("3-model workflow enforces bounded concurrency (max 2) and omits Release all when no loader exposes dispose", async () => {
  await withEnv({}, async (doc) => {
    const m1 = doc.createElement("div");
    const m2 = doc.createElement("div");
    const m3 = doc.createElement("div");
    doc.body.append(m1, m2, m3);

    let active = 0;
    let peak = 0;
    const makeLoad = (ms) => async () => {
      active++;
      peak = Math.max(peak, active);
      await new Promise((r) => setTimeout(r, ms));
      active--;
      return { ok: true };
    };

    createModelLoader({ mount: m1, model: { modelId: "org/vad", sizeMB: 2.2 }, load: makeLoad(30) });
    createModelLoader({ mount: m2, model: { modelId: "org/asr", sizeMB: 68 }, load: makeLoad(30) });
    createModelLoader({ mount: m3, model: { modelId: "org/tts", sizeMB: 92 }, load: makeLoad(20) });

    await waitFor(() => doc.querySelector(".model-pack-bar")?.dataset.packState === "actionable");
    const bar = doc.querySelector(".model-pack-bar");
    assert.equal(bar.querySelector(".model-pack-primary").textContent, "Download all (3 models · ~162 MB)");

    bar.querySelector(".model-pack-primary").click();
    await waitFor(() => bar.dataset.packState === "ready", 100);
    assert.equal(peak, 2, "3-model workflow must bound concurrent downloads/loads to max 2");
    assert.equal(bar.querySelector(".model-pack-release").hidden, true, "omit Release all when no loader exposes dispose");
    assert.equal(bar.querySelector(".model-pack-status").textContent, "✓ All 3 workflow models ready");
  });
});

test("partial error auto-reveals ONLY failing loader card and Retry failed (1) retries only the failed stage", async () => {
  await withEnv({}, async (doc) => {
    const m1 = doc.createElement("div");
    const m2 = doc.createElement("div");
    doc.body.append(m1, m2);

    let loads1 = 0;
    let loads2 = 0;
    let failSecond = true;

    createModelLoader({
      mount: m1,
      model: { modelId: "org/stage1", sizeMB: 20 },
      load: async () => {
        loads1++;
        return { ok: true };
      },
    });
    createModelLoader({
      mount: m2,
      model: { modelId: "org/stage2", sizeMB: 30 },
      load: async () => {
        loads2++;
        if (failSecond) throw new Error("Simulated CDN 503");
        return { ok: true };
      },
    });

    await waitFor(() => doc.querySelector(".model-pack-bar")?.dataset.packState === "actionable");
    const bar = doc.querySelector(".model-pack-bar");

    bar.querySelector(".model-pack-primary").click();
    await waitFor(() => bar.dataset.packState === "partial-error");

    assert.equal(bar.querySelector(".model-pack-status").textContent, "1 of 2 ready · 1 failed");
    assert.equal(bar.querySelector(".model-pack-primary").textContent, "Retry failed (1)");
    // Stage 1 remains tucked; Stage 2 is AUTOMATICALLY revealed so the exact error is visible on page
    assert.equal(m1.querySelector(".model-loader").getAttribute("data-pack-tucked"), "true");
    assert.equal(m2.querySelector(".model-loader").hasAttribute("data-pack-tucked"), false);
    assert.match(m2.querySelector(".status.err").textContent, /Simulated CDN 503/);

    // Retry failed retries ONLY stage 2
    failSecond = false;
    bar.querySelector(".model-pack-primary").click();
    await waitFor(() => bar.dataset.packState === "ready");
    assert.equal(loads1, 1, "already-ready stage 1 must not be reloaded during Retry failed");
    assert.equal(loads2, 2);
  });
});

test("unsupported WebGPU model auto-reveals its card and never fakes workflow success", async () => {
  await withEnv({ hasWebGPU: false }, async (doc) => {
    const m1 = doc.createElement("div");
    const m2 = doc.createElement("div");
    doc.body.append(m1, m2);

    createModelLoader({
      mount: m1,
      model: { modelId: "org/cpu-stage", sizeMB: 15, requiresWebGPU: false },
      load: async () => ({ ok: true }),
    });
    createModelLoader({
      mount: m2,
      model: { modelId: "org/gpu-stage", sizeMB: 200, requiresWebGPU: true },
      load: async () => ({ ok: true }),
    });

    await waitFor(() => doc.querySelector(".model-pack-bar")?.dataset.packState === "unsupported");
    const bar = doc.querySelector(".model-pack-bar");
    assert.match(bar.querySelector(".model-pack-status").textContent, /1 of 2 workflow model unsupported/);
    assert.equal(m2.querySelector(".model-loader").hasAttribute("data-pack-tucked"), false, "unsupported card must auto-reveal");
    assert.equal(m2.querySelector(".model-loader").dataset.state, "unsupported");
  });
});

test("returning user with 1 cached current + 1 absent gets Download remaining, and update available offers Update all (1)", async () => {
  const key1 = "transformers.js::org/cached-one::q8";
  const records = {
    [key1]: {
      key: key1,
      modelId: "org/cached-one",
      runtime: "transformers.js",
      dtype: "q8",
      revision: "aaaaaaa1111111",
      files: [],
      validatedAt: "2026-10-01T00:00:00.000Z",
    },
  };
  await withEnv(
    {
      records,
      fetchImpl: async () => ({
        ok: true,
        json: async () => ({ sha: "bbbbbbb2222222" }),
      }),
    },
    async (doc) => {
      const m1 = doc.createElement("div");
      const m2 = doc.createElement("div");
      doc.body.append(m1, m2);

      let loads1 = 0;
      let loads2 = 0;
      createModelLoader({
        mount: m1,
        model: { modelId: "org/cached-one", runtime: "transformers.js", dtype: "q8", sizeMB: 40 },
        load: async () => { loads1++; return { v: loads1 }; },
        dispose: async () => {},
      });
      createModelLoader({
        mount: m2,
        model: { modelId: "org/fresh-two", runtime: "transformers.js", dtype: "q8", sizeMB: 12 },
        load: async () => { loads2++; return { v: loads2 }; },
        dispose: async () => {},
      });

      // Model 1 auto-initialises -> pack settles to Download remaining (1 of 2 · ~12 MB)
      await waitFor(() => doc.querySelector(".model-pack-bar")?.dataset.packState === "actionable");
      const bar = doc.querySelector(".model-pack-bar");
      assert.equal(loads1, 1);
      assert.equal(loads2, 0);
      assert.equal(bar.querySelector(".model-pack-primary").textContent, "Download remaining (1 of 2 · ~12 MB)");

      // Download remaining -> loads ONLY model 2 -> reaches ready WITH Update all (1) for model 1
      bar.querySelector(".model-pack-primary").click();
      await waitFor(() => bar.dataset.packState === "ready" && bar.dataset.packUpdates === "true");
      assert.equal(loads1, 1);
      assert.equal(loads2, 1);
      assert.equal(bar.querySelector(".model-pack-primary").textContent, "Update all (1)");

      // Clicking Update all (1) updates ONLY model 1
      bar.querySelector(".model-pack-primary").click();
      await waitFor(() => loads1 === 2 && bar.dataset.packState === "ready" && bar.dataset.packUpdates === "false");
      assert.equal(loads2, 1, "up-to-date model 2 must not be re-downloaded during Update all (1)");
    },
  );
});

test("explicit [data-model-pack] slot and explicit createModelPack() claim loaders cleanly without duplicate auto-pack", async () => {
  await withEnv({}, async (doc) => {
    const slot = doc.createElement("div");
    slot.setAttribute("data-model-pack", "");
    const m1 = doc.createElement("div");
    const m2 = doc.createElement("div");
    doc.body.append(slot, m1, m2);

    const l1 = createModelLoader({ mount: m1, model: { modelId: "org/a", sizeMB: 10 }, load: async () => ({}) });
    const l2 = createModelLoader({ mount: m2, model: { modelId: "org/b", sizeMB: 15 }, load: async () => ({}) });

    await waitFor(() => slot.querySelector(".model-pack-bar")?.dataset.packState === "actionable");
    assert.equal(doc.querySelectorAll(".model-pack-bar").length, 1);
    assert.ok(slot.querySelector(".model-pack-bar").parentNode === slot);

    // Explicit createModelPack claims those loaders and replaces auto-pack without duplicates
    const customSlot = doc.createElement("div");
    doc.body.append(customSlot);
    const seen = [];
    const pack = createModelPack({
      mount: customSlot,
      loaders: [l1, l2],
      title: "Custom Pipeline",
      description: "Two-stage explicit pack",
    });
    const unsub = pack.subscribe((snap) => seen.push(snap.state));
    assert.equal(doc.querySelectorAll(".model-pack-bar").length, 1, "auto-pack must yield cleanly to explicit pack");
    assert.equal(customSlot.querySelector(".model-pack-title").textContent, "Custom Pipeline");
    assert.equal(customSlot.querySelector(".model-pack-desc").textContent, "Two-stage explicit pack");

    pack.setExpanded(true);
    assert.ok(seen.length >= 1);
    unsub();

    pack.destroy();
    assert.equal(doc.querySelector(".model-pack-bar"), null);
    assert.equal(m1.querySelector(".model-loader").hasAttribute("data-pack-tucked"), false);
    assert.equal(m2.querySelector(".model-loader").hasAttribute("data-pack-tucked"), false);
  });
});

test("separate-section layout tucks ONLY individual loader mounts and preserves sibling headings, warnings, and controls", async () => {
  await withEnv({}, async (doc) => {
    const sec1 = doc.createElement("section");
    sec1.className = "panel";
    const h1 = doc.createElement("h3");
    h1.textContent = "1 · Retrieve across languages";
    const m1 = doc.createElement("div");
    m1.id = "model-loader";
    const warn = doc.createElement("p");
    warn.className = "resource-warning";
    warn.textContent = "Large model advisory";
    const ta = doc.createElement("textarea");
    sec1.append(h1, m1, warn, ta);

    const sec2 = doc.createElement("section");
    sec2.className = "panel";
    const h2 = doc.createElement("h3");
    h2.textContent = "2 · Translate top hit";
    const m2 = doc.createElement("div");
    m2.id = "translate-loader";
    const btn = doc.createElement("button");
    btn.textContent = "Translate";
    sec2.append(h2, m2, btn);

    doc.body.append(sec1, sec2);

    createModelLoader({ mount: m1, model: { modelId: "Snowflake/snowflake-arctic-embed-m-v2.0", sizeMB: 310 }, load: async () => ({}) });
    createModelLoader({ mount: m2, model: { modelId: "Xenova/m2m100_418M", sizeMB: 500 }, load: async () => ({}) });

    await waitFor(() => doc.querySelector(".model-pack-bar")?.dataset.packState === "actionable");
    const bar = doc.querySelector(".model-pack-bar");
    assert.ok(bar.parentNode === sec1, "bar mounts right before first loader in section 1");
    assert.ok(bar.nextSibling === m1, "bar sits directly before #model-loader");
    assert.equal(sec1.hasAttribute("data-pack-box-tucked"), false, "section 1 must NEVER be tucked");
    assert.equal(sec2.hasAttribute("data-pack-box-tucked"), false, "section 2 must NEVER be tucked");
    assert.equal(warn.hasAttribute("data-pack-box-tucked"), false, "resource warning must NEVER be tucked");
    assert.equal(m1.getAttribute("data-pack-mount-tucked"), "true");
    assert.equal(m2.getAttribute("data-pack-mount-tucked"), "true");
  });
});

test("checking state never flashes a Download button before cache inspection settles, and check-timeout auto-reveals recovery", async () => {
  await withEnv({}, async (doc) => {
    // Hang IndexedDB open so both loaders stay in checking then time out cleanly after ~300-450ms
    const realOpen = globalThis.indexedDB.open;
    globalThis.indexedDB = { open: () => ({}) };

    const m1 = doc.createElement("div");
    const m2 = doc.createElement("div");
    doc.body.append(m1, m2);

    createModelLoader({ mount: m1, model: { modelId: "org/slow-a", sizeMB: 20 }, load: async () => ({}) });
    createModelLoader({ mount: m2, model: { modelId: "org/slow-b", sizeMB: 25 }, load: async () => ({}) });

    // Microtask mounts pack in "checking" state — primary CTA MUST be hidden!
    await Promise.resolve();
    await Promise.resolve();
    const bar = doc.querySelector(".model-pack-bar");
    assert.ok(bar, "pack bar should mount immediately on microtask");
    assert.equal(bar.dataset.packState, "checking");
    assert.equal(bar.querySelector(".model-pack-primary").hidden, true, "never flash Download button while checking");
    assert.match(bar.querySelector(".model-pack-status").textContent, /Checking 2 workflow models in local cache/);

    // Wait for local check timeout (~300-450ms) -> partial-error + auto-reveal both timed-out cards
    await waitFor(() => bar.dataset.packState === "partial-error", 80, 15);
    assert.equal(bar.querySelector(".model-pack-primary").textContent, "Retry failed (2)");
    assert.equal(m1.querySelector(".model-loader").hasAttribute("data-pack-tucked"), false);
    assert.equal(m2.querySelector(".model-loader").hasAttribute("data-pack-tucked"), false);

    // Restore IDB and click Retry failed (2) -> settles cleanly to Download all
    globalThis.indexedDB = { open: realOpen };
    bar.querySelector(".model-pack-primary").click();
    await waitFor(() => bar.dataset.packState === "actionable", 60, 15);
    assert.equal(bar.querySelector(".model-pack-primary").textContent, "Download all (2 models · ~45 MB)");
  });
});

// ── 6. Reviewer Regression Tests (Blockers 1–6 + Polish) ────────────────────────────────────────

test("blocker 1: Clear all and releaseAll refuse while an individual loader is busy and reset clearConfirmOpen", async () => {
  await withEnv({}, async (doc) => {
    const m1 = doc.createElement("div");
    const m2 = doc.createElement("div");
    doc.body.append(m1, m2);

    let resolve2 = null;
    let disposes1 = 0;

    const l1 = createModelLoader({
      mount: m1,
      model: { modelId: "org/ready-one", sizeMB: 10 },
      load: async () => ({ ok: true }),
      dispose: async () => { disposes1++; },
    });
    const l2 = createModelLoader({
      mount: m2,
      model: { modelId: "org/slow-two", sizeMB: 20 },
      load: async () => {
        await new Promise((r) => { resolve2 = r; });
        return { ok: true };
      },
      dispose: async () => {},
    });

    const pack = createModelPack({ loaders: [l1, l2] });
    await waitFor(() => l1.getSnapshot().state === "download-required" && l2.getSnapshot().state === "download-required");

    // Load only l1 to ready, open drawer + clear confirm
    await l1.triggerPrimaryAction();
    pack.setExpanded(true);
    pack.el.querySelector(".model-pack-clear").click();
    assert.equal(pack.el.querySelector(".model-pack-clear-confirm").hidden, false);

    // Start downloading l2 individually -> pack becomes busy, confirm resets, clear/release blocked
    const p2 = l2.triggerPrimaryAction();
    await waitFor(() => Boolean(resolve2) && pack.el.dataset.packState === "busy");
    assert.equal(pack.el.querySelector(".model-pack-clear-confirm").hidden, true, "clear confirmation must reset when busy");
    assert.equal(pack.el.querySelector(".model-pack-clear").disabled, true, "Clear all button must be disabled while busy");

    const relRes = await pack.releaseAll();
    const clrRes = await pack.clearAllCaches();
    assert.deepEqual(relRes, [], "releaseAll must refuse while pack is busy");
    assert.deepEqual(clrRes, [], "clearAllCaches must refuse while pack is busy");
    assert.equal(disposes1, 0, "busy guard must not dispose ready sibling while another stage loads");

    resolve2();
    await p2;
    await waitFor(() => pack.el.dataset.packState === "ready");
    pack.destroy();
  });
});

test("blocker 2: Load all (0 B) skips stage cleared while queued (never silently downloads), and blocks synchronous re-entry & post-destroy work", async () => {
  await withEnv({}, async (doc) => {
    const m1 = doc.createElement("div");
    const m2 = doc.createElement("div");
    const m3 = doc.createElement("div");
    doc.body.append(m1, m2, m3);

    let loads1 = 0, loads2 = 0, loads3 = 0;
    let resolve1Reload = null;

    const l1 = createModelLoader({
      mount: m1,
      model: { modelId: "org/s1", sizeMB: 10 },
      load: async () => {
        loads1++;
        if (loads1 === 2) await new Promise((r) => { resolve1Reload = r; });
        return { ok: true };
      },
      dispose: async () => {},
    });
    const l2 = createModelLoader({
      mount: m2,
      model: { modelId: "org/s2", sizeMB: 10 },
      load: async () => { loads2++; return { ok: true }; },
      dispose: async () => {},
    });
    const l3 = createModelLoader({
      mount: m3,
      model: { modelId: "org/s3", sizeMB: 10 },
      load: async () => { loads3++; return { ok: true }; },
      dispose: async () => {},
    });

    // Use concurrency=1 so stage 2 and stage 3 sit queued behind stage 1
    const pack = createModelPack({ loaders: [l1, l2, l3], concurrency: 1 });
    await waitFor(() => pack.el.dataset.packState === "actionable");
    await pack.triggerPrimaryAction();
    await waitFor(() => pack.el.dataset.packState === "ready");
    await pack.releaseAll();
    await waitFor(() => pack.el.querySelector(".model-pack-primary").textContent === "Load all into memory (0 B)");

    // Test synchronous re-entry from subscribe() during triggerPrimaryAction()
    let reentrantResult = null;
    const unsub = pack.subscribe((snap) => {
      if (snap.state === "busy" && reentrantResult === null) {
        reentrantResult = pack.triggerPrimaryAction();
      }
    });

    const loadBatch = pack.triggerPrimaryAction();
    await waitFor(() => Boolean(resolve1Reload));
    unsub();

    // While stage 1 is reloading, clear stage 2's cache (flips stage 2 to download-required!)
    await l2.clearCache();
    assert.equal(l2.getSnapshot().actionKind, "download");

    // Release stage 1 -> stage 2 MUST be skipped (never silently download during a 0 B Load batch!), stage 3 reloads
    resolve1Reload();
    await loadBatch;

    assert.equal(loads1, 2);
    assert.equal(loads2, 1, "cleared stage must NEVER silently download bytes inside a 0 B Load all batch");
    assert.equal(loads3, 2, "still-cached stage 3 must complete its 0 B load");
    assert.deepEqual(await reentrantResult, [], "synchronous re-entry during render() must be blocked cleanly");

    // Destroy mid-batch bails queued targets cleanly
    let resolveDestroyGate = null;
    let tailLoads = 0;
    const d1 = doc.createElement("div");
    const d2 = doc.createElement("div");
    doc.body.append(d1, d2);
    const dl1 = createModelLoader({
      mount: d1,
      group: false,
      model: { modelId: "org/d1", sizeMB: 5 },
      load: async () => { await new Promise((r) => { resolveDestroyGate = r; }); return {}; },
    });
    const dl2 = createModelLoader({
      mount: d2,
      group: false,
      model: { modelId: "org/d2", sizeMB: 5 },
      load: async () => { tailLoads++; return {}; },
    });
    const pack2 = createModelPack({ loaders: [dl1, dl2], concurrency: 1 });
    await waitFor(() => pack2.el.dataset.packState === "actionable");
    const pDestroy = pack2.triggerPrimaryAction();
    await waitFor(() => Boolean(resolveDestroyGate));
    pack2.destroy();
    resolveDestroyGate();
    await pDestroy;
    assert.equal(tailLoads, 0, "destroying a pack mid-batch must bail queued loaders");

    pack.destroy();
  });
});

test("blocker 3: inFlightOp unlocks and actions populate BEFORE synchronous terminal setState/emitChange/onReady/onError", async () => {
  await withEnv({}, async (doc) => {
    const m1 = doc.createElement("div");
    doc.body.append(m1);

    let sawReleaseBtnOnReady = false;
    let releaseTriggeredFromOnReady = false;
    let disposeCalls = 0;

    const l1 = createModelLoader({
      mount: m1,
      group: false,
      model: { modelId: "org/sync-ready", sizeMB: 12 },
      load: async () => ({ ok: true }),
      dispose: async () => { disposeCalls++; },
      onReady: () => {
        sawReleaseBtnOnReady = [...m1.querySelectorAll(".loader-actions button")].some((b) =>
          /Release from memory/.test(b.textContent)
        );
        // Synchronous release() inside onReady MUST NOT return the completed load promise as a no-op!
        releaseTriggeredFromOnReady = true;
        void l1.release();
      },
    });

    await waitFor(() => l1.getSnapshot().state === "download-required");
    await l1.triggerPrimaryAction();
    await waitFor(() => l1.getSnapshot().state === "released");

    assert.equal(sawReleaseBtnOnReady, true, "Release from memory button must exist before onReady fires");
    assert.equal(releaseTriggeredFromOnReady, true);
    assert.equal(disposeCalls, 1, "synchronous loader.release() inside onReady must execute immediately");

    // Verify error path also unlocks inFlightOp and renders Retry before onError fires
    const m2 = doc.createElement("div");
    doc.body.append(m2);
    let attempts = 0;
    let sawRetryBtnOnError = false;

    const l2 = createModelLoader({
      mount: m2,
      group: false,
      model: { modelId: "org/sync-err", sizeMB: 12 },
      load: async () => {
        attempts++;
        if (attempts === 1) throw new Error("first-fail");
        return { ok: true };
      },
      onError: () => {
        sawRetryBtnOnError = [...m2.querySelectorAll(".loader-actions button")].some((b) =>
          /Retry/.test(b.textContent)
        );
        // Synchronous retry inside onError must start attempt #2 immediately
        if (attempts === 1) void l2.triggerPrimaryAction();
      },
    });

    await waitFor(() => l2.getSnapshot().state === "download-required");
    await l2.triggerPrimaryAction();
    await waitFor(() => l2.getSnapshot().state === "ready");
    assert.equal(sawRetryBtnOnError, true, "Retry button must exist before onError fires");
    assert.equal(attempts, 2, "synchronous retry inside onError must not be swallowed by stale inFlightOp");
  });
});

test("blocker 4: start()/refresh() is guarded by inFlightOp and catches unexpected errors on retries", async () => {
  await withEnv({}, async (doc) => {
    const m = doc.createElement("div");
    doc.body.append(m);

    let openCalls = 0;
    const realOpen = globalThis.indexedDB.open;
    globalThis.indexedDB = {
      open: () => {
        openCalls++;
        return realOpen();
      },
    };

    let errorCallbackCount = 0;
    const ldr = createModelLoader({
      mount: m,
      group: false,
      model: { modelId: "org/start-guard", sizeMB: 10 },
      load: async () => ({ ok: true }),
      onError: () => { errorCallbackCount++; },
    });

    // Overlapping refresh() while initial start() is checking must coalesce to the same promise
    const pA = ldr.refresh();
    const pB = ldr.refresh();
    assert.equal(pA, pB, "overlapping start()/refresh() must share single inFlightOp");
    await pA;
    assert.equal(openCalls, 1, "coalesced refresh() must not double-run inspectModel");

    // Force an unexpected synchronous throw inside start() during retry (e.g. broken performance.now)
    const origPerfNow = performance.now;
    performance.now = () => {
      throw new Error("unexpected clock boom");
    };
    try {
      await ldr.refresh();
    } finally {
      performance.now = origPerfNow;
    }

    assert.equal(ldr.getSnapshot().state, "error");
    assert.match(m.querySelector(".status.err").textContent, /unexpected clock boom/);
    assert.ok(
      [...m.querySelectorAll(".loader-actions button")].some((b) => /Retry local check/.test(b.textContent)),
    );
    assert.equal(errorCallbackCount, 1);
  });
});

test("blocker 5: Release all / Clear all / Update all clear lastTrackerSnap and stay indeterminate (never flash 99%)", async () => {
  await withEnv({}, async (doc) => {
    const m1 = doc.createElement("div");
    const m2 = doc.createElement("div");
    doc.body.append(m1, m2);

    let resolveDispose = null;
    const l1 = createModelLoader({
      mount: m1,
      model: { modelId: "org/m1", sizeMB: 40 },
      load: async (onProgress) => {
        onProgress({ status: "initiate", file: "model.onnx", total: 1000 });
        onProgress({ status: "progress", file: "model.onnx", loaded: 1000, total: 1000 });
        onProgress({ status: "done", file: "model.onnx" });
        return { ok: true };
      },
      dispose: async () => {
        await new Promise((r) => { resolveDispose = r; });
      },
    });
    const l2 = createModelLoader({
      mount: m2,
      model: { modelId: "org/m2", sizeMB: 40 },
      load: async (onProgress) => {
        onProgress({ status: "initiate", file: "model.onnx", total: 1000 });
        onProgress({ status: "progress", file: "model.onnx", loaded: 1000, total: 1000 });
        onProgress({ status: "done", file: "model.onnx" });
        return { ok: true };
      },
      dispose: async () => {},
    });

    const pack = createModelPack({ loaders: [l1, l2] });
    await waitFor(() => pack.el.dataset.packState === "actionable");
    await pack.triggerPrimaryAction();
    await waitFor(() => pack.el.dataset.packState === "ready");

    // Capture EVERY pct readout during Release all — must NEVER see "99%" or "100%" or numeric %
    const seenReleasePcts = [];
    const unsub = pack.subscribe((snap) => {
      if (snap.state === "busy") seenReleasePcts.push(snap.progress.percent);
    });
    const relPromise = pack.releaseAll();
    await waitFor(() => Boolean(resolveDispose));
    assert.equal(pack.el.querySelector(".model-pack-pct").textContent, "…", "Release all must show indeterminate …");
    resolveDispose();
    await relPromise;
    unsub();

    assert.ok(seenReleasePcts.length >= 1);
    assert.ok(
      seenReleasePcts.every((pct) => pct === null),
      `Release all must never flash stale numeric %, saw: ${JSON.stringify(seenReleasePcts)}`,
    );

    // Pure computePackProgress check for updating/clearing maintenance ops too
    const updatingProg = computePackProgress([
      mockSnap({ id: "a", state: "checking", operation: "updating", isBusy: true, sizeMB: 40, progress: { ratio: 1 } }),
      mockSnap({ id: "b", state: "checking", operation: "updating", isBusy: true, sizeMB: 40, progress: { ratio: 1 } }),
    ]);
    assert.equal(updatingProg.indeterminate, true);
    assert.equal(updatingProg.percent, null);

    pack.destroy();
  });
});

test("blocker 6 & polish: dynamic recomputeLayoutTargets clears stale tuck attrs, detects direct-mount shared grids, partial-size MB honesty, and calm SR live region", async () => {
  await withEnv({}, async (doc) => {
    const panel = doc.createElement("section");
    const strip = doc.createElement("div");
    strip.className = "loaders-strip";
    const m1 = doc.createElement("div");
    const m2 = doc.createElement("div");
    strip.append(m1, m2);
    const extraMount = doc.createElement("div");
    panel.append(strip, extraMount);
    doc.body.append(panel);

    let emit1 = null;
    let resolve1 = null;
    const l1 = createModelLoader({
      mount: m1,
      model: { modelId: "org/known-size", sizeMB: 40 },
      load: async (onProgress) => {
        emit1 = onProgress;
        await new Promise((r) => { resolve1 = r; });
        return {};
      },
    });
    const l2 = createModelLoader({
      mount: m2,
      model: { modelId: "org/unknown-size" }, // intentionally omits sizeMB
      load: async () => ({}),
    });

    await waitFor(() => doc.querySelector(".model-pack-bar")?.dataset.packState === "actionable");
    const bar = doc.querySelector(".model-pack-bar");

    // Direct-mount shared grid (.loaders-strip) detected: bar sits before strip, strip is tucked
    assert.ok(bar.parentNode === panel, "bar mounts before direct-mount .loaders-strip");
    assert.ok(bar.nextSibling === strip);
    assert.equal(strip.getAttribute("data-pack-grid-tucked"), "true");

    // Adding a 3rd loader OUTSIDE strip changes sharedGrid -> null and MUST clear stale data-pack-grid-tucked!
    const l3 = createModelLoader({
      mount: extraMount,
      model: { modelId: "org/outside", sizeMB: 10 },
      load: async () => ({}),
    });
    await waitFor(() => l3.getSnapshot().state === "download-required");
    assert.equal(
      strip.hasAttribute("data-pack-grid-tucked"),
      false,
      "recomputeLayoutTargets must clear stale data-pack-grid-tucked from previous sharedGrid",
    );

    // Partial-size pack omits skewed MB readout during busy, AND SR live region stays calm across % ticks
    bar.querySelector(".model-pack-primary").click();
    await waitFor(() => Boolean(emit1));
    const srEl = bar.querySelector(".model-pack-sr");
    assert.equal(srEl.getAttribute("aria-live"), "polite");
    assert.equal(bar.querySelector(".model-pack-status").hasAttribute("aria-live"), false);

    emit1({ status: "initiate", file: "model.onnx", total: 1000 });
    emit1({ status: "progress", file: "model.onnx", loaded: 200, total: 1000 });
    const srBefore = srEl.textContent;
    const statusText = bar.querySelector(".model-pack-status").textContent;
    assert.doesNotMatch(statusText, /\/\s*\d+\s*MB/, "partial-size pack must not print skewed loaded/total MB");

    emit1({ status: "progress", file: "model.onnx", loaded: 500, total: 1000 });
    emit1({ status: "progress", file: "model.onnx", loaded: 800, total: 1000 });
    assert.equal(srEl.textContent, srBefore, "per-chunk % ticks must not flood aria-live announcer");

    resolve1();
    await waitFor(() => bar.dataset.packState === "ready");
    assert.match(srEl.textContent, /All 3 workflow models ready/);
  });
});
