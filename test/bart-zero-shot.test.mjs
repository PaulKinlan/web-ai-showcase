// Unit, worker-lifecycle, loader-adoption, static-invariant, and DOM-renderer tests for
// models/bart-zero-shot/. Browser-free & network-free.

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  BartZeroShotEngine,
  BARTZS_CSS,
  escapeHTML,
  parseLabels,
  renderCompare,
  renderNLI,
  renderScores,
} from "../models/bart-zero-shot/bartzs.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const MODEL_DIR = join(ROOT, "models", "bart-zero-shot");

function read(rel) {
  return readFileSync(join(MODEL_DIR, rel), "utf8");
}

class MockNode {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.className = "";
    this.children = [];
    this.style = {};
    this.title = "";
    this._text = "";
  }
  get textContent() {
    if (this.children.length === 0) return this._text;
    return this._text +
      this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join("");
  }
  set textContent(v) {
    this.children = [];
    this._text = String(v ?? "");
  }
  append(...items) {
    for (const item of items) {
      if (item == null) continue;
      if (typeof item === "string") {
        if (this.children.length === 0) this._text += item;
        else this.children.push(item);
      } else {
        this.children.push(item);
      }
    }
  }
  replaceChildren(...items) {
    this.children = [];
    this._text = "";
    this.append(...items);
  }
}

class MockWorker {
  constructor() {
    this.listeners = new Map();
    this.posted = [];
    this.terminated = false;
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type).add(fn);
  }
  postMessage(msg) {
    this.posted.push(msg);
  }
  terminate() {
    this.terminated = true;
  }
  emit(type, payload) {
    for (const fn of this.listeners.get(type) || []) {
      fn(type === "message" ? { data: payload } : payload);
    }
  }
}

test("all 5 bart-zero-shot routes adopt createModelLoader with literal modelIds, zero innerHTML, zero raw hex, and no raw % bypass", () => {
  const routes = [
    "index.html",
    "basics/index.html",
    "practical/index.html",
    "wild/index.html",
    "multi-model/index.html",
  ];
  const workerJs = read("worker.js");
  const clientJs = read("bartzs.js");

  for (const file of [...routes, "bartzs.js", "worker.js"]) {
    const src = read(file);
    assert.doesNotMatch(src, /\.innerHTML\b/, `${file} must not use .innerHTML`);
  }

  for (const file of routes) {
    const html = read(file);
    assert.match(html, /createModelLoader\(/, `${file} must call createModelLoader`);
    assert.match(
      html,
      /modelId:\s*"Xenova\/bart-large-mnli"/,
      `${file} must declare literal modelId "Xenova/bart-large-mnli"`,
    );
    assert.doesNotMatch(
      html,
      /progress\.toFixed\(/,
      `${file} must not format raw percentage bypass text`,
    );
    // Strip data:image/svg+xml favicon before raw-hex check
    const scrubbed = html.replace(/<link[^>]*rel="icon"[^>]*>/gi, "");
    assert.doesNotMatch(scrubbed, /#[0-9a-fA-F]{3,8}\b/, `${file} must not contain raw hex`);
  }

  assert.doesNotMatch(BARTZS_CSS, /#[0-9a-fA-F]{3,8}\b/, "BARTZS_CSS must use tokens only");
  assert.doesNotMatch(clientJs, /#[0-9a-fA-F]{3,8}\b/, "bartzs.js must use tokens only");

  // Overview wires Stage 2 via createModelLoader (#cmp-loader), not #cmpBtn loadCompare bypass
  const overview = read("index.html");
  assert.match(overview, /id="cmp-loader"/);
  assert.match(overview, /mount:\s*\$\("cmp-loader"\)/);
  assert.match(overview, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.doesNotMatch(
    overview,
    /async function compare\([\s\S]*loadCompare/,
    "compare() must not bypass createModelLoader by calling engine.loadCompare",
  );

  // Multi-model wires Stage 1 + Stage 2 with createModelPack + group: false
  const mm = read("multi-model/index.html");
  assert.match(mm, /data-model-pack/);
  assert.match(mm, /createModelPack\(/);
  assert.match(mm, /id="loader-stage-1"/);
  assert.match(mm, /id="loader-stage-2"/);
  assert.match(mm, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.doesNotMatch(mm, /id="cmpStatus"/, "dead #cmpStatus relic removed from multi-model");
  assert.doesNotMatch(
    mm,
    /loading DeBERTa/i,
    "multi-model run() must not silently download DeBERTa without Stage 2 loader",
  );

  // Worker uses literal model IDs and single-epoch dispose guards
  assert.match(workerJs, /model:\s*"Xenova\/bart-large-mnli"/);
  assert.match(workerJs, /model:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(workerJs, /if \(type === "dispose"\)/);
  assert.match(workerJs, /bartDisposeEpoch \+= 1/);
  assert.match(workerJs, /debertaDisposeEpoch \+= 1/);
  assert.match(workerJs, /err\.isDisposed = true/);
  assert.match(workerJs, /err\.cancelledByEpoch = true/);
  assert.match(workerJs, /\.pipe\.dispose\?\.\(\)/);
});

test("BARTZS_CSS enforces [hidden] safety and >=44px tap targets on buttons, chips, text inputs, and checkboxes", () => {
  assert.match(BARTZS_CSS, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);
  assert.match(
    BARTZS_CSS,
    /input\[type="checkbox"\][\s\S]*inline-size:\s*44px;[\s\S]*block-size:\s*44px;/,
  );
  assert.match(
    BARTZS_CSS,
    /\.chip\s*\{[\s\S]*min-block-size:\s*44px;[\s\S]*min-inline-size:\s*44px;/,
  );
  assert.match(BARTZS_CSS, /input\[type="text"\][\s\S]*min-block-size:\s*44px;/);
});

test("BartZeroShotEngine isolates BART and DeBERTa workers, coalesces loads, handles dispose(isDisposed), and recovers after load errors", async () => {
  const workers = [];
  const engine = new BartZeroShotEngine({
    workerFactory: (_url, kind) => {
      const w = new MockWorker();
      w.kind = kind;
      workers.push(w);
      return w;
    },
  });

  // Coalesced load() sends only one { type: "load" }
  const p1 = engine.load();
  const p2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].kind, "bart");
  assert.equal(workers[0].posted.length, 1);
  assert.equal(workers[0].posted[0].type, "load");

  workers[0].emit("message", { type: "ready", device: "wasm" });
  assert.deepEqual(await Promise.all([p1, p2]), ["wasm", "wasm"]);
  assert.equal(engine.ready, true);
  assert.equal(engine.cmpReady, false);

  // Load DeBERTa in isolated second worker
  const pDeb = engine.loadCompare();
  assert.equal(workers.length, 2);
  assert.equal(workers[1].kind, "deberta");
  assert.equal(workers[1].posted[0].type, "loadCompare");
  workers[1].emit("message", { type: "cmpReady", device: "wasm" });
  assert.equal(await pDeb, "wasm");
  assert.equal(engine.cmpReady, true);

  // Independent disposeCompare() terminates DeBERTa worker, marks pending err.isDisposed, keeps BART ready
  const pendingDeb = engine.classifyWith("deberta", "hello", ["a", "b"], false);
  engine.disposeCompare("Stage 2 released");
  assert.equal(workers[1].terminated, true);
  assert.equal(engine.cmpReady, false);
  assert.equal(engine.ready, true, "disposing Stage 2 must leave Stage 1 BART ready");

  await assert.rejects(
    pendingDeb,
    (err) => err?.isDisposed === true && err?.cancelledByEpoch === true,
  );

  // Calling classifyWith("deberta") while disposed rejects cleanly instead of auto-reloading
  await assert.rejects(
    engine.classifyWith("deberta", "hello", ["a", "b"], false),
    /not initialised yet/,
  );

  // Stale message on terminated worker is ignored
  workers[1].emit("message", { type: "cmpReady", device: "wasm" });
  assert.equal(engine.cmpReady, false);

  // Failed loadCompare tears down worker so retry spawns a fresh clean worker
  const failLoad = engine.loadCompare();
  assert.equal(workers.length, 3);
  workers[2].emit("message", { type: "error", message: "404 network" });
  await assert.rejects(failLoad, /404 network/);
  assert.equal(workers[2].terminated, true);

  const retryLoad = engine.loadCompare();
  assert.equal(workers.length, 4);
  workers[3].emit("message", { type: "cmpReady", device: "wasm" });
  await retryLoad;
  assert.equal(engine.cmpReady, true);

  // compare() runs on both slots cleanly
  const cmpPromise = engine.compare("text", ["a", "b"], false);
  const bartReq = workers[0].posted.find((m) => m.type === "runWith" && m.which === "bart");
  assert.ok(bartReq);
  workers[0].emit("message", {
    type: "result",
    id: bartReq.id,
    which: "bart",
    scored: [{ label: "a", score: 0.8 }, { label: "b", score: 0.2 }],
    ms: 120,
    device: "wasm",
  });
  await new Promise((r) => setTimeout(r, 0));
  const debReq = workers[3].posted.find((m) => m.type === "runWith" && m.which === "deberta");
  assert.ok(debReq);
  workers[3].emit("message", {
    type: "result",
    id: debReq.id,
    which: "deberta",
    scored: [{ label: "b", score: 0.6 }, { label: "a", score: 0.4 }],
    ms: 30,
    device: "wasm",
  });
  const cmp = await cmpPromise;
  assert.equal(cmp.bart.model, "Xenova/bart-large-mnli");
  assert.equal(cmp.deberta.model, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(cmp.bart.scored[0].label, "a");
  assert.equal(cmp.deberta.scored[0].label, "b");

  engine.disposeAll("done");
  assert.equal(workers[0].terminated, true);
  assert.equal(workers[3].terminated, true);
});

test("pure label parsing and DOM-only renderers escape untrusted text without innerHTML", () => {
  assert.deepEqual(parseLabels("alpha, beta\nalpha ,  gamma "), ["alpha", "beta", "gamma"]);
  assert.equal(escapeHTML(`<img onerror="x">`), "&lt;img onerror=&quot;x&quot;&gt;");

  const prevDoc = globalThis.document;
  globalThis.document = { createElement: (tag) => new MockNode(tag) };
  try {
    const scoresEl = new MockNode("div");
    renderScores(scoresEl, [{ label: `<script>alert(1)</script>`, score: 0.9 }, {
      label: "other",
      score: 0.1,
    }], false);
    assert.equal(scoresEl.children.length, 2);
    assert.match(scoresEl.children[0].textContent, /<script>alert\(1\)<\/script>/);

    const nliEl = new MockNode("div");
    renderNLI(
      nliEl,
      [{ label: "urgent", probs: [0.1, 0.2, 0.7] }],
      ["contradiction", "neutral", "entailment"],
    );
    assert.equal(nliEl.children.length, 1);
    assert.match(nliEl.children[0].textContent, /entailment 70\.0%/);

    const cmpEl = new MockNode("div");
    renderCompare(cmpEl, {
      multiLabel: false,
      bart: {
        scored: [{ label: "a", score: 0.8 }, { label: "b", score: 0.2 }],
        ms: 100,
        device: "wasm",
      },
      deberta: {
        scored: [{ label: "b", score: 0.7 }, { label: "a", score: 0.3 }],
        ms: 25,
        device: "wasm",
      },
    });
    assert.equal(cmpEl.children.length, 4);
    assert.match(cmpEl.children[3].textContent, /Disagreement — BART picks “a”, DeBERTa picks “b”/);
  } finally {
    if (prevDoc === undefined) delete globalThis.document;
    else globalThis.document = prevDoc;
  }
});

test("conformance.json stays immutable and matches suiteHash", () => {
  const suite = JSON.parse(read("conformance.json"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));
  const critique = JSON.parse(read("_questions.json"));
  assert.deepEqual(validateCritique(critique), []);
});
