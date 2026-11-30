// Unit, multi-lens pack orchestration, table grid geometry, safe DOM, design-system,
// show-code data-lines, fresh-visit enabled CTAs, and thumbnail/shell tests for /showcases/ai-lens/.
// Browser-free & network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/ai-lens");

async function importLensModule() {
  const prevHtmlEl = globalThis.HTMLElement;
  const prevCustomElements = globalThis.customElements;
  if (typeof globalThis.HTMLElement === "undefined") {
    globalThis.HTMLElement = class {};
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

const {
  boxIntersectsLens,
  computeTableGrid,
  createLensTransitionWaiter,
  formatLensPackProgressText,
  isSettledAfterAction,
  LENSES,
  orderLensesForBatch,
  runBoundedQueue,
  summarizeLensPack,
} = await importLensModule();

function functionRange(src, name) {
  const lines = src.split("\n");
  const start = lines.findIndex((l) =>
    new RegExp(`^export (?:async )?(?:function|class) ${name}\\b`).test(l)
  );
  assert.ok(start >= 0, `${name} not found`);
  let end = start;
  while (end < lines.length && lines[end] !== "}") end++;
  return [start + 1, end + 1];
}

function webpSize(buf) {
  assert.equal(buf.subarray(0, 4).toString(), "RIFF");
  assert.equal(buf.subarray(8, 12).toString(), "WEBP");
  const kind = buf.subarray(12, 16).toString();
  if (kind === "VP8X") return [1 + buf.readUIntLE(24, 3), 1 + buf.readUIntLE(27, 3)];
  if (kind === "VP8 ") return [buf.readUInt16LE(26) & 0x3fff, buf.readUInt16LE(28) & 0x3fff];
  if (kind === "VP8L") {
    const b = buf.readUInt32LE(21);
    return [1 + (b & 0x3fff), 1 + ((b >> 14) & 0x3fff)];
  }
  throw new Error(`unknown webp chunk ${kind}`);
}

// ── 1. LENSES Registry & summarizeLensPack() ─────────────────────────────────

test("LENSES declares the three verified q8 WASM vision models and companion scenes", () => {
  assert.deepEqual(Object.keys(LENSES), ["depth", "objects", "table"]);
  assert.equal(LENSES.depth.modelId, "onnx-community/depth-anything-v2-small");
  assert.equal(LENSES.depth.sizeMB, 28);
  assert.equal(LENSES.depth.defaultScene, "cityscape");

  assert.equal(LENSES.objects.modelId, "Xenova/yolos-tiny");
  assert.equal(LENSES.objects.sizeMB, 30);
  assert.equal(LENSES.objects.defaultScene, "desk");

  assert.equal(
    LENSES.table.modelId,
    "Xenova/table-transformer-structure-recognition-v1.1-all",
  );
  assert.equal(LENSES.table.sizeMB, 30.3);
  assert.equal(LENSES.table.defaultScene, "financials");

  const totalMB = Math.round(
    Object.values(LENSES).reduce((sum, spec) => sum + spec.sizeMB, 0),
  );
  assert.equal(totalMB, 88);
});

test("summarizeLensPack computes accurate states, budgets, and enabled labels across all phases", () => {
  const checking = summarizeLensPack({
    depth: { state: "checking" },
    objects: { state: "checking" },
    table: { state: "checking" },
  });
  assert.equal(checking.phase, "checking");
  assert.equal(checking.disabled, true);

  const fresh = summarizeLensPack({
    depth: { state: "download-required" },
    objects: { state: "download-required" },
    table: { state: "download-required" },
  });
  assert.equal(fresh.phase, "actionable");
  assert.equal(fresh.disabled, false);
  assert.equal(fresh.downloadMB, 88);
  assert.equal(fresh.label, "Download all 3 lenses (~88 MB)");
  assert.deepEqual(fresh.actionableIds, ["depth", "objects", "table"]);

  const partial = summarizeLensPack({
    depth: { state: "ready" },
    objects: { state: "download-required" },
    table: { state: "download-required" },
  });
  assert.equal(partial.phase, "actionable");
  assert.equal(partial.readyCount, 1);
  assert.equal(partial.downloadMB, 60);
  assert.equal(partial.label, "Download remaining 2 lenses (~60 MB)");

  const released = summarizeLensPack({
    depth: { state: "released" },
    objects: { state: "released" },
    table: { state: "released" },
  });
  assert.equal(released.phase, "actionable");
  assert.equal(released.downloadMB, 0);
  assert.equal(released.label, "Load all 3 lenses into memory (0 B)");

  const failed = summarizeLensPack({
    depth: { state: "ready" },
    objects: { state: "error", error: "Network offline" },
    table: { state: "ready" },
  });
  assert.equal(failed.phase, "error");
  assert.equal(failed.disabled, false);
  assert.equal(failed.label, "Retry 1 failed lens");

  const busy = summarizeLensPack({
    depth: { state: "downloading" },
    objects: { state: "download-required" },
    table: { state: "ready" },
  });
  assert.equal(busy.phase, "busy");
  assert.equal(busy.disabled, true);
  assert.equal(busy.label, "Loading lenses… (1 of 3 ready)");

  const allReady = summarizeLensPack({
    depth: { state: "ready" },
    objects: { state: "ready" },
    table: { state: "ready" },
  });
  assert.equal(allReady.phase, "ready");
  assert.equal(allReady.readyCount, 3);
  assert.equal(allReady.disabled, true);
  assert.match(allReady.label, /All 3 lenses ready/);
});

// ── 2. Batch Ordering, Transition Waiter, Bounded Queue & Geometry ───────────

test("orderLensesForBatch, createLensTransitionWaiter, runBoundedQueue, and formatLensPackProgressText work", async () => {
  assert.deepEqual(
    orderLensesForBatch(["depth", "objects", "table", "objects"], "table"),
    ["table", "depth", "objects"],
  );
  assert.equal(isSettledAfterAction("ready"), true);
  assert.equal(isSettledAfterAction("downloading"), false);

  const waiters = new Set();
  let cur = "error";
  const waiter = createLensTransitionWaiter({
    addWaiter: (fn) => waiters.add(fn),
    removeWaiter: (fn) => waiters.delete(fn),
    readState: () => cur,
    predicate: isSettledAfterAction,
    requireTransition: true,
    initialState: "error",
    timeoutMs: 2000,
    label: "Object Radar",
  });
  cur = "downloading";
  for (const fn of [...waiters]) fn(cur);
  cur = "ready";
  for (const fn of [...waiters]) fn(cur);
  assert.equal(await waiter.promise, "ready");
  assert.equal(waiters.size, 0);

  let active = 0;
  let peak = 0;
  const outcomes = await runBoundedQueue(
    ["depth", "objects", "table"],
    async (id) => {
      active += 1;
      peak = Math.max(peak, active);
      await new Promise((r) => setTimeout(r, 5));
      active -= 1;
      if (id === "objects") throw new Error("boom");
      return id;
    },
    2,
  );
  assert.ok(peak <= 2);
  assert.equal(outcomes[0].status, "fulfilled");
  assert.equal(outcomes[1].status, "rejected");
  assert.equal(outcomes[2].status, "fulfilled");

  const progressText = formatLensPackProgressText(
    {
      depth: { state: "ready" },
      objects: { state: "downloading" },
      table: { state: "download-required" },
    },
    LENSES,
    {
      batchActive: true,
      batchTargets: new Set(["objects", "table"]),
    },
  );
  assert.match(progressText, /1 of 3 ready/);
  assert.match(progressText, /Depth: ready/);
  assert.match(progressText, /Objects: downloading/);
  assert.match(progressText, /Table Grid: queued/);
});

test("computeTableGrid and boxIntersectsLens compute cells and circular/rounded intersections", () => {
  const parts = [
    { label: "table row", score: 0.95, box: { xmin: 0, ymin: 0, xmax: 200, ymax: 40 } },
    { label: "table row", score: 0.92, box: { xmin: 0, ymin: 40, xmax: 200, ymax: 80 } },
    { label: "table column", score: 0.94, box: { xmin: 0, ymin: 0, xmax: 100, ymax: 80 } },
    { label: "table column", score: 0.91, box: { xmin: 100, ymin: 0, xmax: 200, ymax: 80 } },
    { label: "table column header", score: 0.9, box: { xmin: 0, ymin: 0, xmax: 200, ymax: 38 } },
    { label: "table row", score: 0.2, box: { xmin: 0, ymin: 80, xmax: 200, ymax: 120 } },
  ];
  const grid = computeTableGrid(parts, 0.5);
  assert.equal(grid.rows.length, 2);
  assert.equal(grid.cols.length, 2);
  assert.equal(grid.cells.length, 4);
  assert.equal(grid.cells[0].isHeaderRow, true);
  assert.equal(grid.cells[2].isHeaderRow, false);

  const box = { xmin: 100, ymin: 100, xmax: 160, ymax: 160 };
  assert.equal(boxIntersectsLens(box, 130, 130, 40, "circle"), true);
  assert.equal(boxIntersectsLens(box, 300, 300, 40, "circle"), false);
  assert.equal(boxIntersectsLens(box, 180, 130, 30, "rounded"), true);
});

// ── 3. Static, Safe DOM, Design-System, Fresh-Visit CTAs, Show-Code & Shell ──

test("ai-lens satisfies safe DOM, zero hex/999px, enabled fresh-visit CTAs, data-lines, app-shell, and thumbnail", () => {
  const files = ["index.html", "styles.css", "lens.js", "worker.js"].map((f) => [
    f,
    readFileSync(join(DIR, f), "utf8"),
  ]);

  for (const [name, src] of files) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex colours`);
    assert.doesNotMatch(
      src,
      /\.innerHTML\b|outerHTML\s*=|insertAdjacentHTML/,
      `${name} must not use innerHTML`,
    );
    assert.doesNotMatch(src, /\b999px\b/, `${name} must not use 999px pill radii`);
    assert.doesNotMatch(src, /--ok\b|--err\b/, `${name} must use --good/--bad tokens`);
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@/,
      `${name} must not pin transformers CDN version`,
    );
    assert.doesNotMatch(src, /onnxruntime-web@/, `${name} must not pin ORT CDN version`);
  }

  const html = files.find(([n]) => n === "index.html")[1];
  const css = files.find(([n]) => n === "styles.css")[1];
  const js = files.find(([n]) => n === "lens.js")[1];
  const worker = files.find(([n]) => n === "worker.js")[1];

  // App shell & modern-web-guidance checks
  assert.match(html, /<body class="app-shell">/);
  assert.match(html, /<header class="studio-bar" data-studio-bar>/);
  assert.match(html, /<nav class="studio-brand crumbs" aria-label="Breadcrumb">/);
  assert.match(html, /<main id="content" tabindex="-1">/);
  assert.match(html, /<link rel="stylesheet" href="styles\.css" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/ai-lens\/" \/>/,
  );
  assert.match(html, /https:\/\/lens\.webai\.show/);
  assert.match(html, /<footer class="byline">[\s\S]*<a href="\.\.\/\.\.\/">Web AI Showcase<\/a>/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.doesNotMatch(html, /type="file"[^>]*\bhidden\b/);

  // Zero dead disabled primary CTAs on fresh visit + cleanly tucked individual loaders
  const rerunTag = html.match(/<button\b[^>]*id="rerunBtn"[^>]*>/)?.[0] || "";
  assert.ok(rerunTag, "Missing #rerunBtn");
  assert.doesNotMatch(rerunTag, /\bdisabled\b/, "#rerunBtn must start enabled on fresh visit");

  const packBtnTag = html.match(/<button\b[^>]*id="downloadAllLensesBtn"[^>]*>/)?.[0] || "";
  assert.ok(packBtnTag, "Missing #downloadAllLensesBtn");
  assert.doesNotMatch(
    packBtnTag,
    /\bdisabled\b/,
    "#downloadAllLensesBtn must start enabled on fresh visit",
  );
  assert.match(html, /<details class="lens-engine-details" id="lensEngineDetails">/);

  // Trigger primary action + worker relative import
  assert.match(js, /loader\.triggerPrimaryAction\(\)/);
  assert.match(js, /createModelLoader/);
  assert.match(js, /group:\s*false/);
  assert.match(worker, /from "\.\.\/\.\.\/lib\/webai\.js"/);

  // CSS tokens, a11y hit targets, [hidden] safety, zero dashed file-btn, container query
  assert.match(css, /\[hidden\]\s*\{[^}]*display:\s*none\s*!important/s);
  assert.doesNotMatch(css, /\.file-btn\s*\{[^}]*border:\s*[^;]*dashed/s);
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /@container studio/);

  // Exact show-code data-lines boundaries
  const blocks = [
    ...html.matchAll(/<details\s+class="show-code"([\s\S]*?)>\s*<summary>([\s\S]*?)<\/summary>/g),
  ];
  assert.ok(blocks.length >= 6, `Expected >= 6 show-code blocks, got ${blocks.length}`);
  const summaries = new Set();
  for (const [, attrs, summary] of blocks) {
    assert.match(summary, /^Show the code — /);
    assert.ok(!summaries.has(summary), `Duplicate show-code summary: ${summary}`);
    summaries.add(summary);
    const src = /data-src="\.\/([^"]+)"/.exec(attrs)[1];
    const [a, b] = /data-lines="(\d+)-(\d+)"/.exec(attrs).slice(1).map(Number);
    const fnName = /— (\w+)(\(\))?"/.exec(/data-label="([^"]+)"/.exec(attrs)[0])[1];
    const file = readFileSync(join(DIR, src), "utf8");
    assert.deepEqual([a, b], functionRange(file, fnName), `${src} ${fnName} data-lines`);
  }

  // Thumbnail verification (3:2, < 150 KB)
  const thumbPath = join(ROOT, "showcases/thumbs/ai-lens.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/ai-lens.webp missing");
  const [w, h] = webpSize(readFileSync(thumbPath));
  assert.equal(Math.round((w / h) * 100), 150, `Expected 3:2 thumbnail, got ${w}x${h}`);
  assert.ok(statSync(thumbPath).size < 150 * 1024, "Thumbnail must be < 150 KB");
});
