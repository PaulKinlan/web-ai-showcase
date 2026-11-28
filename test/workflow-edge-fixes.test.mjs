// Unit and structural contract tests for Workflow One-Click UX Shard W3 (workflow-edge-fixes):
//   1. models/fashion-clip/multi-model/index.html + demo.js + fashion.js
//   2. models/multilingual-sentiment/multi-model/index.html
//   3. showcases/ai-lens/index.html + lens.js
// Browser-free & network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

function read(rel) {
  return readFileSync(join(ROOT, rel), "utf8");
}

async function importLensHelpers() {
  const prevHtmlEl = globalThis.HTMLElement;
  const prevCustomElements = globalThis.customElements;
  if (typeof globalThis.HTMLElement === "undefined") {
    globalThis.HTMLElement = class FakeHTMLElement {};
  }
  if (typeof globalThis.customElements === "undefined") {
    globalThis.customElements = {
      get: () => undefined,
      define: () => {},
    };
  }
  try {
    return await import("../showcases/ai-lens/lens.js");
  } finally {
    if (prevHtmlEl === undefined) delete globalThis.HTMLElement;
    else globalThis.HTMLElement = prevHtmlEl;
    if (prevCustomElements === undefined) delete globalThis.customElements;
    else globalThis.customElements = prevCustomElements;
  }
}

test("fashion-clip/multi-model: Stage 2 loader is visible at page load, resource warning & literal modelIds intact", () => {
  const html = read("models/fashion-clip/multi-model/index.html");
  const demoJs = read("models/fashion-clip/demo.js");
  const fashionJs = read("models/fashion-clip/fashion.js");
  const fashionCss = read("models/fashion-clip/fashion.css");

  assert.match(html, /id="model-loader"/);
  assert.match(html, /<div id="general-loader-wrap">/);
  assert.doesNotMatch(
    html,
    /<div[^>]*id="general-loader-wrap"[^>]*\bhidden\b/,
    "#general-loader-wrap must not start hidden on multi-model",
  );
  assert.match(html, /id="general-loader"/);
  assert.match(html, /class="resource-warning"/);
  assert.match(html, /722\.74 MiB/);
  assert.match(html, /1\.5 GiB/);

  // Literal modelIds preserved for check-portfolio-acceptance.mjs
  assert.match(fashionJs, /modelId:\s*"patrickjohncyh\/fashion-clip"/);
  assert.match(fashionJs, /modelId:\s*"Xenova\/clip-vit-base-patch16"/);

  // Both loaders mounted at load + race-safe readiness / dispose guards + no worker leak on failed load
  assert.match(demoJs, /kind:\s*"fashion"/);
  assert.match(demoJs, /kind:\s*"general"/);
  assert.match(demoJs, /function bothReady\(\)/);
  assert.match(demoJs, /let running = false;/);
  assert.match(demoJs, /let runSeq = 0;/);
  assert.match(demoJs, /if \(reason !== "ready"\) return;/);
  assert.match(demoJs, /statusEl\.classList\.contains\("err"\)/);
  assert.match(demoJs, /\$\("run-status"\)\.classList\.remove\("ok"\);/);
  assert.match(fashionJs, /try\s*\{\s*await engine\.load\(onProgress\);\s*return engine;\s*\}\s*catch[\s\S]*?engine\.dispose\(\);/);

  // Zero .innerHTML or raw hex introduced
  assert.doesNotMatch(demoJs, /\.innerHTML\b/);
  assert.doesNotMatch(fashionJs, /\.innerHTML\b/);
  assert.doesNotMatch(fashionCss, /#[0-9a-fA-F]{3,8}\b/);
});

test("multilingual-sentiment/multi-model: #en-loader visible at load, all 3 literal modelIds wired, safe disposeEngine, zero .innerHTML/raw hex", async () => {
  const html = read("models/multilingual-sentiment/multi-model/index.html");

  assert.match(html, /id="detect-loader"/);
  assert.match(html, /id="senti-loader"/);
  assert.match(html, /<div id="en-loader"><\/div>/);
  assert.doesNotMatch(
    html,
    /<div[^>]*id="en-loader"[^>]*\bhidden\b/,
    "#en-loader must not start hidden",
  );
  assert.doesNotMatch(html, /id="addContrast"/, "redundant two-step gate button removed");
  assert.match(html, /<main>/);

  // All 3 literal modelIds preserved
  assert.match(html, /modelId:\s*"onnx-community\/xlm-roberta-base-language-detection-ONNX"/);
  assert.match(html, /modelId:\s*"onnx-community\/twitter-xlm-roberta-base-sentiment-ONNX"/);
  assert.match(html, /modelId:\s*"Xenova\/distilbert-base-uncased-finetuned-sst-2-english"/);

  // Clean bothReady + race guards + disposeEngine settling pending promises before terminate
  assert.match(html, /function bothReady\(\)/);
  assert.match(html, /function schedulePipeline\(\)/);
  assert.match(html, /function disposeEngine\(eng\)/);
  assert.match(html, /err\.code = "DISPOSED"/);
  assert.match(html, /if \(mySeq === runSeq && err\?\.code !== "DISPOSED"\)/);
  assert.match(html, /\$\("runStatus"\)\.classList\.remove\("ok"\);/);
  assert.match(html, /finally\s*\{\s*if \(mySeq === runSeq\)/);
  assert.doesNotMatch(html, /eng\.worker\.terminate\(\);/, "all terminations must go through disposeEngine(eng)");

  // Behavioral check: execute disposeEngine extracted from the page against a mock engine with in-flight promises
  const fnMatch = html.match(/function disposeEngine\(eng\) \{[\s\S]*?\n      \}/);
  assert.ok(fnMatch, "expected disposeEngine(eng) definition");
  const disposeEngine = new Function(`${fnMatch[0]}; return disposeEngine;`)();
  const events = [];
  let loadRejected = null;
  let pendingRejected = null;
  const mockEng = {
    ready: true,
    _loadWaiters: [{ reject: (e) => { events.push("load-reject"); loadRejected = e; } }],
    _pending: new Map([[1, { reject: (e) => { events.push("pending-reject"); pendingRejected = e; } }]]),
    worker: { terminate: () => { events.push("terminate"); } },
  };
  disposeEngine(mockEng);
  assert.equal(mockEng.ready, false);
  assert.equal(mockEng._loadWaiters.length, 0);
  assert.equal(mockEng._pending.size, 0);
  assert.equal(loadRejected?.code, "DISPOSED");
  assert.equal(pendingRejected?.code, "DISPOSED");
  assert.deepEqual(events, ["load-reject", "pending-reject", "terminate"]);

  // Zero .innerHTML and zero raw hex in inline CSS
  assert.doesNotMatch(html, /\.innerHTML\b/, "multilingual-sentiment/multi-model must not use .innerHTML");
  const styleBlock = html.match(/style\.textContent\s*=\s*SENTI_CSS\s*\+\s*`([\s\S]*?)`/)?.[1] || "";
  assert.doesNotMatch(styleBlock, /#[0-9a-fA-F]{3,8}\b/, "inline styles must use design tokens only");
});

test("showcases/ai-lens: exposes quick-start UI controls, design tokens only, and mounts all 3 loaders with group:false", () => {
  const html = read("showcases/ai-lens/index.html");
  const lensJs = read("showcases/ai-lens/lens.js");

  assert.match(html, /id="downloadAllLensesBtn"/);
  assert.match(html, /id="lensPackStatus"/);
  assert.match(html, /data-lens-badge="depth"/);
  assert.match(html, /data-lens-badge="objects"/);
  assert.match(html, /data-lens-badge="table"/);

  const styleBlock = html.match(/<style>([\s\S]*?)<\/style>/)?.[1] || "";
  assert.doesNotMatch(styleBlock, /#[0-9a-fA-F]{3,8}\b/, "ai-lens CSS must use design tokens only");

  assert.match(lensJs, /group:\s*false/);
  assert.match(lensJs, /ensureLoaderMounted\("depth"\)/);
  assert.match(lensJs, /ensureLoaderMounted\("objects"\)/);
  assert.match(lensJs, /ensureLoaderMounted\("table"\)/);
  assert.match(lensJs, /export function summarizeLensPack\(/);
  assert.match(lensJs, /export function orderLensesForBatch\(/);
  assert.match(lensJs, /export async function runBoundedQueue\(/);
});

test("showcases/ai-lens: summarizeLensPack computes accurate dynamic labels, MB budgets, and states", async () => {
  const { LENSES, summarizeLensPack } = await importLensHelpers();

  // Initial checking
  const checking = summarizeLensPack({
    depth: { state: "checking" },
    objects: { state: "checking" },
    table: { state: "checking" },
  }, LENSES);
  assert.equal(checking.phase, "checking");
  assert.equal(checking.disabled, true);
  assert.equal(checking.label, "Checking 3 lenses…");

  // All 3 uncached (28 + 30 + 30.3 = 88.3 → 88 MB)
  const allUncached = summarizeLensPack({
    depth: { state: "download-required" },
    objects: { state: "download-required" },
    table: { state: "download-required" },
  }, LENSES);
  assert.equal(allUncached.phase, "actionable");
  assert.equal(allUncached.disabled, false);
  assert.equal(allUncached.downloadMB, 88);
  assert.equal(allUncached.label, "Download all 3 lenses (~88 MB)");
  assert.deepEqual(allUncached.actionableIds, ["depth", "objects", "table"]);

  // 1 ready, 2 remaining (30 + 30.3 = 60.3 → 60 MB)
  const twoLeft = summarizeLensPack({
    depth: { state: "ready" },
    objects: { state: "download-required" },
    table: { state: "download-required" },
  }, LENSES);
  assert.equal(twoLeft.phase, "actionable");
  assert.equal(twoLeft.disabled, false);
  assert.equal(twoLeft.downloadMB, 60);
  assert.equal(twoLeft.label, "Download remaining 2 lenses (~60 MB)");
  assert.deepEqual(twoLeft.actionableIds, ["objects", "table"]);

  // 2 ready, 1 remaining (30.3 → 30 MB, singular "lens")
  const oneLeft = summarizeLensPack({
    depth: { state: "ready" },
    objects: { state: "ready" },
    table: { state: "download-required" },
  }, LENSES);
  assert.equal(oneLeft.label, "Download remaining 1 lens (~30 MB)");
  assert.deepEqual(oneLeft.actionableIds, ["table"]);

  // All 3 ready
  const allReady = summarizeLensPack({
    depth: { state: "ready" },
    objects: { state: "ready" },
    table: { state: "ready" },
  }, LENSES);
  assert.equal(allReady.phase, "ready");
  assert.equal(allReady.disabled, true);
  assert.equal(allReady.label, "✓ All 3 lenses ready");
  assert.deepEqual(allReady.actionableIds, []);

  // All remaining cached/released (0 B download)
  const oneReleased = summarizeLensPack({
    depth: { state: "ready" },
    objects: { state: "ready" },
    table: { state: "released" },
  }, LENSES);
  assert.equal(oneReleased.phase, "actionable");
  assert.equal(oneReleased.downloadMB, 0);
  assert.equal(oneReleased.label, "Load remaining 1 lens into memory (0 B)");

  const allReleased = summarizeLensPack({
    depth: { state: "released" },
    objects: { state: "released" },
    table: { state: "released" },
  }, LENSES);
  assert.equal(allReleased.label, "Load all 3 lenses into memory (0 B)");

  // Mixed: 1 ready, 1 released (0 MB), 1 uncached (30.3 MB)
  const mixed = summarizeLensPack({
    depth: { state: "ready" },
    objects: { state: "released" },
    table: { state: "download-required" },
  }, LENSES);
  assert.equal(mixed.phase, "actionable");
  assert.equal(mixed.downloadMB, 30);
  assert.equal(mixed.label, "Prepare remaining 2 lenses (~30 MB)");

  // Busy downloading
  const busy = summarizeLensPack({
    depth: { state: "ready" },
    objects: { state: "downloading" },
    table: { state: "download-required" },
  }, LENSES);
  assert.equal(busy.phase, "busy");
  assert.equal(busy.disabled, true);
  assert.equal(busy.label, "Loading lenses… (1 of 3 ready)");

  // Per-lens error surfaced honestly
  const errored = summarizeLensPack({
    depth: { state: "ready" },
    objects: { state: "error", error: "Network timeout" },
    table: { state: "ready" },
  }, LENSES);
  assert.equal(errored.phase, "error");
  assert.equal(errored.disabled, false);
  assert.equal(errored.label, "Retry 1 failed lens");
  assert.deepEqual(errored.failedLenses, [
    { id: "objects", label: "Object Radar", error: "Network timeout" },
  ]);
});

test("showcases/ai-lens: orderLensesForBatch prioritizes active lens & runBoundedQueue enforces max concurrency and partial failure isolation", async () => {
  const { orderLensesForBatch, runBoundedQueue } = await importLensHelpers();

  assert.deepEqual(
    orderLensesForBatch(["depth", "objects", "table"], "objects"),
    ["objects", "depth", "table"],
  );
  assert.deepEqual(
    orderLensesForBatch(["objects", "table"], "depth"),
    ["objects", "table"],
  );

  let inFlight = 0;
  let maxInFlight = 0;
  const started = [];
  const outcomes = await runBoundedQueue(
    ["depth", "objects", "table"],
    async (id) => {
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      started.push(id);
      await new Promise((r) => setTimeout(r, 15));
      inFlight -= 1;
      if (id === "objects") throw new Error("Simulated download failure");
      return `${id}:ready`;
    },
    2,
  );

  assert.equal(maxInFlight, 2, "must cap concurrent downloads to 2");
  assert.deepEqual(started, ["depth", "objects", "table"]);
  assert.equal(outcomes[0].status, "fulfilled");
  assert.equal(outcomes[0].value, "depth:ready");
  assert.equal(outcomes[1].status, "rejected");
  assert.match(String(outcomes[1].reason?.message), /Simulated download failure/);
  assert.equal(outcomes[2].status, "fulfilled");
  assert.equal(outcomes[2].value, "table:ready");
});

test("showcases/ai-lens: createLensTransitionWaiter waits through retry transitions and never settles prematurely on stale error", async () => {
  const { createLensTransitionWaiter, isSettledAfterAction } = await importLensHelpers();

  const listeners = new Set();
  let state = "error";
  const emit = (next) => {
    state = next;
    for (const fn of [...listeners]) fn(next);
  };

  // Case 1: Retrying from "error" -> "downloading" -> "ready"
  let resolved = null;
  const w1 = createLensTransitionWaiter({
    addWaiter: (fn) => listeners.add(fn),
    removeWaiter: (fn) => listeners.delete(fn),
    readState: () => state,
    predicate: isSettledAfterAction,
    requireTransition: true,
    initialState: "error",
    timeoutMs: 2000,
    label: "Object Radar",
  });
  w1.promise.then((v) => { resolved = v; });
  await Promise.resolve();
  assert.equal(resolved, null, "must NOT resolve immediately while still in stale error state");

  emit("error"); // duplicate stale error event before retry starts
  await Promise.resolve();
  assert.equal(resolved, null, "must ignore stale error before leaving error state");

  emit("downloading");
  await Promise.resolve();
  assert.equal(resolved, null, "must stay pending while downloading");

  emit("ready");
  assert.equal(await w1.promise, "ready");
  assert.equal(listeners.size, 0, "listener cleaned up after resolution");

  // Case 2: Retrying from "error" -> "downloading" -> "error" (retry fails again)
  state = "error";
  let resolved2 = null;
  const w2 = createLensTransitionWaiter({
    addWaiter: (fn) => listeners.add(fn),
    removeWaiter: (fn) => listeners.delete(fn),
    readState: () => state,
    predicate: isSettledAfterAction,
    requireTransition: true,
    initialState: "error",
    timeoutMs: 2000,
    label: "Object Radar",
  });
  w2.promise.then((v) => { resolved2 = v; });
  emit("downloading");
  await Promise.resolve();
  assert.equal(resolved2, null);
  emit("error");
  assert.equal(await w2.promise, "error");
  assert.equal(listeners.size, 0);

  // Case 3: Retry local check ("error" -> "checking" -> "download-required") settles cleanly
  state = "error";
  const w3 = createLensTransitionWaiter({
    addWaiter: (fn) => listeners.add(fn),
    removeWaiter: (fn) => listeners.delete(fn),
    readState: () => state,
    predicate: isSettledAfterAction,
    requireTransition: true,
    initialState: "error",
    timeoutMs: 2000,
    label: "Object Radar",
  });
  emit("checking");
  emit("download-required");
  assert.equal(await w3.promise, "download-required");

  // Case 4: cancel() detaches listener immediately (e.g. when async triggerPrimaryAction rejects)
  state = "download-required";
  const w4 = createLensTransitionWaiter({
    addWaiter: (fn) => listeners.add(fn),
    removeWaiter: (fn) => listeners.delete(fn),
    readState: () => state,
    predicate: isSettledAfterAction,
    requireTransition: true,
    initialState: "download-required",
    timeoutMs: 2000,
    label: "Depth X-Ray",
  });
  assert.equal(listeners.size, 1);
  w4.cancel();
  assert.equal(listeners.size, 0);
});

test("showcases/ai-lens: formatLensPackProgressText labels untouched lenses 'queued' ONLY during active batch downloads", async () => {
  const { LENSES, formatLensPackProgressText } = await importLensHelpers();

  const singleStates = {
    depth: { state: "downloading" },
    objects: { state: "download-required" },
    table: { state: "released" },
  };
  const singleText = formatLensPackProgressText(singleStates, LENSES, { batchActive: false });
  assert.match(singleText, /Depth: downloading/);
  assert.match(singleText, /Objects: not downloaded/);
  assert.match(singleText, /Table Grid: cached/);
  assert.doesNotMatch(singleText, /queued/, "single-lens download must NOT claim untouched lenses are queued");

  const batchText = formatLensPackProgressText(singleStates, LENSES, {
    batchActive: true,
    batchTargets: ["depth", "objects", "table"],
  });
  assert.match(batchText, /Depth: downloading/);
  assert.match(batchText, /Objects: queued/);
  assert.match(batchText, /Table Grid: queued/);

  const lensJs = read("showcases/ai-lens/lens.js");
  assert.match(lensJs, /await Promise\.resolve\(\)\.then\(\(\) => loader\.triggerPrimaryAction\(\)\)/);
  assert.match(lensJs, /waiter\.cancel\(\)/);
});
