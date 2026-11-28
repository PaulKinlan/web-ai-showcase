// Unit, lifecycle, canvas-layout, and static-contract tests for
// models/granite-embedding-small-english-r2/ (IBM Granite Embedding Small English R2 + MiniLM Stage 2).
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  clusterByCosine,
  computeNeedleMetrics,
  CORPUS_PRESETS,
  cosineMatrix,
  cosineSimilarity,
  EMBEDDING_DIM,
  escapeCsvCell,
  estimateTokens,
  fitPca2D,
  formatExportCsv,
  formatExportJson,
  l2Norm,
  l2Normalize,
  LAYER_TYPES,
  LICENSE,
  MAX_CONTEXT_TOKENS,
  MINILM_MAX_TOKENS,
  MINILM_MODEL,
  NEEDLE_PRESETS,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  parseTextItems,
  POOLING,
  projectPca2D,
  rankByQuery,
  summarizeVector,
  TASK,
  truncateToWordBudget,
  UPSTREAM_MODEL,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_ANCHORS,
  WILD_DRIFT_SCENARIOS,
} from "../models/granite-embedding-small-english-r2/granite-core.mjs";
import {
  computeLabelBoxes,
  GraniteEngine,
  MinilmStageClient,
} from "../models/granite-embedding-small-english-r2/granite.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/granite-embedding-small-english-r2");

test("l2Norm, l2Normalize, cosineSimilarity, cosineMatrix, and summarizeVector are numerically exact", () => {
  assert.ok(Math.abs(l2Norm([3, 4]) - 5) < 1e-12);
  const { vector, norm } = l2Normalize([3, 4]);
  assert.ok(Math.abs(norm - 5) < 1e-12);
  assert.ok(Math.abs(vector[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(vector[1] - 0.8) < 1e-6);
  assert.ok(Math.abs(l2Norm(vector) - 1) < 1e-6);

  // Zero vector degrades cleanly without NaN
  const zero = l2Normalize([0, 0, 0]);
  assert.equal(zero.norm, 0);
  assert.deepEqual(Array.from(zero.vector), [0, 0, 0]);

  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1]) - 0) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [-1, 0]) + 1) < 1e-12);

  const m = cosineMatrix([[1, 0], [0, 1], [1, 1]]);
  assert.equal(m.length, 3);
  assert.equal(m[0][0], 1);
  assert.equal(m[1][1], 1);
  assert.equal(m[2][2], 1);
  assert.ok(Math.abs(m[0][1]) < 1e-12);
  assert.ok(Math.abs(m[0][2] - Math.SQRT1_2) < 1e-12);
  assert.equal(m[0][2], m[2][0]);

  const stats = summarizeVector([0.6, -0.8, 0.001, 0]);
  assert.equal(stats.dim, 4);
  assert.ok(Math.abs(stats.l2 - 1.0000005) < 1e-4);
  assert.equal(stats.min, -0.8);
  assert.equal(stats.max, 0.6);
  assert.equal(stats.topDims[0].index, 1);
  assert.equal(stats.nearZeroPct, 50);
});

test("fitPca2D is deterministic, orthonormal, and coordinate-consistent with out-of-sample projectPca2D", () => {
  const vecs = [
    [1.0, 0.2, 0.0, 0.0],
    [0.9, -0.1, 0.1, 0.0],
    [-0.9, 0.3, 0.0, 0.1],
    [-1.0, -0.2, -0.1, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
  ];
  const pcaA = fitPca2D(vecs);
  const pcaB = fitPca2D(vecs);

  assert.equal(pcaA.points.length, vecs.length);
  assert.ok(pcaA.explained > 0.9, `Expected >90% variance explained, got ${pcaA.explained}`);

  // Deterministic across repeated runs
  for (let i = 0; i < vecs.length; i++) {
    assert.ok(Math.abs(pcaA.points[i].x - pcaB.points[i].x) < 1e-6);
    assert.ok(Math.abs(pcaA.points[i].y - pcaB.points[i].y) < 1e-6);
  }

  // Orthonormal pc1 and pc2
  assert.ok(Math.abs(l2Norm(pcaA.pc1) - 1) < 1e-5);
  assert.ok(Math.abs(l2Norm(pcaA.pc2) - 1) < 1e-5);
  assert.ok(Math.abs(cosineSimilarity(pcaA.pc1, pcaA.pc2)) < 1e-5);

  // Out-of-sample projection of each training point matches fitPca2D.points exactly
  for (let i = 0; i < vecs.length; i++) {
    const p = projectPca2D(vecs[i], pcaA);
    assert.ok(Math.abs(p.x - pcaA.points[i].x) < 1e-5);
    assert.ok(Math.abs(p.y - pcaA.points[i].y) < 1e-5);
  }

  // Midpoint projects to midpoint in 2D
  const mid = vecs[0].map((v, k) => (v + vecs[4][k]) / 2);
  const pMid = projectPca2D(mid, pcaA);
  assert.ok(Math.abs(pMid.x - (pcaA.points[0].x + pcaA.points[4].x) / 2) < 1e-5);
  assert.ok(Math.abs(pMid.y - (pcaA.points[0].y + pcaA.points[4].y) / 2) < 1e-5);
});

test("clusterByCosine, rankByQuery, and computeNeedleMetrics handle clustering and retrieval ranking cleanly", () => {
  const items = [{ id: "a" }, { id: "b" }, { id: "c" }, { id: "d" }];
  const embs = [
    [1, 0, 0],
    [0.98, 0.199, 0], // cos ~0.98 with a
    [0, 1, 0],
    [0, 0, 1],
  ];
  const cl = clusterByCosine(items, embs, 0.9);
  assert.equal(cl.uniqueCount, 3);
  assert.equal(cl.duplicateCount, 1);
  assert.equal(cl.duplicatePairs.length, 1);
  assert.equal(cl.clusters[0].size, 2);
  assert.deepEqual(cl.clusters[0].memberIndices, [0, 1]);

  const ranked = rankByQuery([0, 0.99, 0.14], embs, items);
  assert.equal(ranked[0].index, 2);
  assert.equal(ranked[0].rank, 1);

  const metrics = computeNeedleMetrics(ranked, 2);
  assert.equal(metrics.topHit, true);
  assert.equal(metrics.targetRank, 1);
  assert.ok(metrics.margin > 0.7);
});

test("formula-safe escapeCsvCell neutralizes spreadsheet formulas and control chars per strict regex", () => {
  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell(" =1+1"), "' =1+1");
  assert.equal(escapeCsvCell("\t+2+3"), "'\t+2+3");
  assert.equal(escapeCsvCell("-SUM(A1:A2)"), "'-SUM(A1:A2)");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\nleading"), "\"'\nleading\"");
  assert.equal(escapeCsvCell("\rleading"), "\"'\rleading\"");
  assert.equal(escapeCsvCell('plain "quoted", text'), '"plain ""quoted"", text"');
  assert.equal(escapeCsvCell("safe value"), "safe value");

  const csv = formatExportCsv([{ a: " =1+2", b: "ok, fine" }], ["a", "b"]);
  assert.match(csv, /^a,b\r\n' =1\+2,"ok, fine"\r\n$/);

  const json = JSON.parse(formatExportJson({ docs: 4 }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, LICENSE);
  assert.equal(json.pooling, "cls");
  assert.equal(json.maxContextTokens, 8192);
});

test("metadata, 12-layer ModernBERT topology, presets, and text helpers are consistent", () => {
  assert.equal(UPSTREAM_MODEL, "ibm-granite/granite-embedding-small-english-r2");
  assert.equal(ONNX_REPO, "onnx-community/granite-embedding-small-english-r2-ONNX");
  assert.equal(MINILM_MODEL, "Xenova/all-MiniLM-L6-v2");
  assert.equal(TASK, "feature-extraction");
  assert.equal(LICENSE, "apache-2.0");
  assert.equal(ARCHITECTURE, "ModernBertModel");
  assert.equal(POOLING, "cls");
  assert.equal(EMBEDDING_DIM, 384);
  assert.equal(MAX_CONTEXT_TOKENS, 8192);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_MB, 54.61);

  assert.equal(LAYER_TYPES.length, 12);
  assert.equal(LAYER_TYPES.filter((l) => l === "global_attention").length, 4);
  assert.equal(LAYER_TYPES.filter((l) => l === "local_attention").length, 8);

  assert.ok(OVERVIEW_PRESETS.length >= 3);
  assert.ok(NEEDLE_PRESETS.length >= 3);
  assert.ok(CORPUS_PRESETS.length >= 2);
  assert.equal(WILD_ANCHORS.length, 6);
  assert.ok(WILD_DRIFT_SCENARIOS.length >= 3);

  // Every Needle-in-a-Haystack preset must exceed MiniLM's 512-token hard cap!
  for (const p of NEEDLE_PRESETS) {
    assert.equal(p.documents.length, 4);
    const targetDoc = p.documents[p.targetIndex];
    assert.ok(
      estimateTokens(targetDoc.text) > MINILM_MAX_TOKENS + 150,
      `Preset "${p.id}" target doc must exceed 660 est. tokens so 512-tok encoders genuinely truncate`,
    );
  }

  assert.deepEqual(parseTextItems("a\n\nb\n\nc", { mode: "paragraphs" }), ["a", "b", "c"]);
  assert.deepEqual(parseTextItems("a\nb\nc", { mode: "lines" }), ["a", "b", "c"]);
  const tr = truncateToWordBudget("one two three four five", 3);
  assert.equal(tr.truncated, true);
  assert.equal(tr.text, "one two three");
});

test("computeLabelBoxes produces zero overlapping boxes on 360px narrow mobile canvas", () => {
  const items = [
    { px: 120, py: 120, w: 72, h: 18 },
    { px: 125, py: 122, w: 72, h: 18 },
    { px: 130, py: 124, w: 72, h: 18 },
    { px: 280, py: 40, w: 80, h: 18 },
    { px: 40, py: 240, w: 78, h: 18 },
    { px: 290, py: 245, w: 76, h: 18 },
  ];
  const boxes = computeLabelBoxes(items, 328, 260, { pad: 8 });
  assert.equal(boxes.length, items.length);
  for (let i = 0; i < boxes.length; i++) {
    const a = boxes[i];
    assert.ok(a.x >= 8 && a.x + a.w <= 320, `Box ${i} clipped horizontally`);
    assert.ok(a.y >= 8 && a.y + a.h <= 252, `Box ${i} clipped vertically`);
    for (let j = i + 1; j < boxes.length; j++) {
      const b = boxes[j];
      const overlaps = !(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y);
      assert.equal(overlaps, false, `Boxes ${i} and ${j} overlap on 360px canvas`);
    }
  }
});

// ── Fake worker helper for FIFO + lifecycle tests ────────────────────────────

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() { return terminated; },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg) {
      posted.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of listeners.get(type) || []) fn(payload);
    },
  };
}

test("GraniteEngine enforces FIFO serialization, coalesced load(), worker-identity guards, error/messageerror/load-error teardown, and immediate-reject dispose()", async () => {
  const spawned = [];
  const engine = new GraniteEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  // Concurrent load() coalesces to ONE worker { type: "load" } message
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  // Load-phase worker error (id: null) tears down worker so Retry spawns a clean worker
  spawned[0].emit("message", { data: { type: "error", id: null, message: "ONNX fetch failed" } });
  await assert.rejects(l1, /ONNX fetch failed/);
  await assert.rejects(l2, /ONNX fetch failed/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.worker, null);

  // Retry spawns worker #2 and resolves cleanly
  const retryP = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 54.61, pooling: "cls", dim: 384, maxContextTokens: 8192 },
  });
  const info = await retryP;
  assert.equal(info.pooling, "cls");
  assert.equal(info.sizeMB, 54.61);

  // Stale error from terminated worker #1 is ignored cleanly
  spawned[0].emit("error", { message: "stale worker crash" });
  assert.equal(engine.ready, true);
  assert.equal(engine.worker, spawned[1]);

  // Strict outbound FIFO: queue 2 embed calls; ONLY #1 is posted until #1 completes!
  const e1 = engine.embed(["doc one"]);
  const e2 = engine.embed(["doc two"], { maxTokens: 256 });
  const sent1 = spawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sent1.length, 1);
  assert.equal(sent1[0].texts[0], "doc one");

  spawned[1].emit("message", {
    data: { type: "result", id: sent1[0].id, texts: ["doc one"], embeddings: [[1, 0]], tokenCounts: [4], ms: 42 },
  });
  const r1 = await e1;
  assert.equal(r1.ms, 42);

  // Op #2 now auto-pumps
  const sent2 = spawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sent2.length, 2);
  assert.equal(sent2[1].maxTokens, 256);

  // Queue op #3 behind in-flight op #2, then dispose() -> BOTH reject immediately!
  const e3 = engine.embed(["doc three"]);
  engine.dispose("User released model");
  await assert.rejects(e2, /User released model/);
  await assert.rejects(e3, /User released model/);
  assert.equal(spawned[1].terminated, true);
  assert.equal(engine.worker, null);
  assert.equal(engine.ready, false);

  // Worker "messageerror" during load tears down cleanly too
  const l3 = engine.load();
  assert.equal(spawned.length, 3);
  spawned[2].emit("messageerror", {});
  await assert.rejects(l3, /unreadable message/);
  assert.equal(spawned[2].terminated, true);
});

test("MinilmStageClient enforces strict outbound FIFO serialization, coalesced load(), error teardown, and immediate-reject dispose()", async () => {
  const spawned = [];
  const client = new MinilmStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("error", { message: "MiniLM worker failed" });
  await assert.rejects(l1, /MiniLM worker failed/);
  await assert.rejects(l2, /MiniLM worker failed/);
  assert.equal(spawned[0].terminated, true);

  const retry = client.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", { data: { type: "ready", device: "wasm" } });
  const readyInfo = await retry;
  assert.equal(readyInfo.device, "wasm");

  // Strict outbound FIFO for upstream minilm-embeddings/worker.js ({ type: "run" })
  const m1 = client.embed(["alpha"]);
  const m2 = client.embed(["beta"]);
  const sent1 = spawned[1].posted.filter((m) => m.type === "run");
  assert.equal(sent1.length, 1);
  assert.equal(sent1[0].texts[0], "alpha");

  spawned[1].emit("message", {
    data: { type: "result", id: sent1[0].id, texts: ["alpha"], embeddings: [[1, 0]], norms: [1], dim: 2, ms: 18, device: "wasm" },
  });
  const res1 = await m1;
  assert.equal(res1.ms, 18);

  const sent2 = spawned[1].posted.filter((m) => m.type === "run");
  assert.equal(sent2.length, 2);
  assert.equal(sent2[1].texts[0], "beta");

  client.dispose("MiniLM released");
  await assert.rejects(m2, /MiniLM released/);
  assert.equal(spawned[1].terminated, true);
  assert.equal(client.ready, false);
});

// ── Static Contract, Pin Hygiene, Show-the-Code Bounds, and Metadata Checks ──

test("all 5 routes, worker, client, and metadata satisfy strict static contracts", () => {
  const walkFiles = (d) => {
    const out = [];
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, ent.name);
      if (ent.isDirectory()) out.push(...walkFiles(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walkFiles(MODEL_DIR);

  // Zero bundled raster images or audio files
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), [], "Zero bundled raster/audio files allowed");

  // No dangling acceptance.json
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false, "Must not create acceptance.json");

  // Zero .innerHTML and zero non-semver runtime pin markers anywhere in MODEL_DIR
  const pinRe = /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${path.relative(ROOT, f)} must not use .innerHTML`);
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Non-semver runtime pin "${m[0]}" in ${path.relative(ROOT, f)}`);
    }
  }

  // Zero raw hex colors in granite.js
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "granite.js"), "utf8");
  assert.doesNotMatch(clientSrc, /#[0-9a-fA-F]{3,8}\b/, "granite.js must contain zero raw hex colors");

  // Worker static invariants
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/, "worker.js must use shared ../../lib/webai.js");
  assert.match(
    workerSrc,
    /model:\s*"onnx-community\/granite-embedding-small-english-r2-ONNX"/,
    "worker.js must pass literal model ID to loadPipeline",
  );
  assert.match(workerSrc, /dtype:\s*"q8"/, "worker.js must load q8");
  assert.match(workerSrc, /pooling:\s*"cls"/, "worker.js MUST use pooling: 'cls'");
  assert.match(workerSrc, /normalize:\s*true/, "worker.js MUST L2-normalize CLS embeddings");
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/, "worker.js must serialize via FIFO opQueue");
  assert.match(workerSrc, /loadingPromise/, "worker.js must coalesce concurrent loads");
  assert.match(workerSrc, /let loadEpoch = 0/, "worker.js must track loadEpoch");
  assert.match(workerSrc, /let disposeEpoch = 0/, "worker.js must track disposeEpoch");
  assert.match(workerSrc, /dispose\?\.\(\)/, "worker.js must call genuine pipe.dispose?.()");
  assert.match(workerSrc, /cancelledByEpoch/, "worker.js must suppress cancelledByEpoch errors");

  // All 5 HTML routes structural checks
  const routes = [
    { rel: "models/granite-embedding-small-english-r2/index.html", canonical: "https://webai.show/models/granite-embedding-small-english-r2/" },
    { rel: "models/granite-embedding-small-english-r2/basics/index.html", canonical: "https://webai.show/models/granite-embedding-small-english-r2/basics/" },
    { rel: "models/granite-embedding-small-english-r2/practical/index.html", canonical: "https://webai.show/models/granite-embedding-small-english-r2/practical/" },
    { rel: "models/granite-embedding-small-english-r2/wild/index.html", canonical: "https://webai.show/models/granite-embedding-small-english-r2/wild/" },
    { rel: "models/granite-embedding-small-english-r2/multi-model/index.html", canonical: "https://webai.show/models/granite-embedding-small-english-r2/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} must use shared createModelLoader`);
    assert.match(
      html,
      /modelId:\s*"onnx-community\/granite-embedding-small-english-r2-ONNX"/,
      `${rel} must pass literal Granite ONNX modelId`,
    );
    assert.match(html, /public\/styles\.css/, `${rel} must link public/styles.css`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} must toggle .status.err visibly`);
    assert.match(html, /onDispose:/, `${rel} must wire onDispose`);
    assert.match(html, /pagehide/, `${rel} must clean up on pagehide`);
    assert.match(html, /min-block-size:\s*44px/, `${rel} must enforce >=44px tap targets`);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> must contain zero raw hex colors`);
    }
  }

  // Exact Show the code data-lines checks on index.html and basics/index.html
  const workerLines = workerSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "granite-core.mjs"), "utf8").split("\n");

  const checkShowCode = (htmlRel, baseDir) => {
    const html = fs.readFileSync(path.join(ROOT, htmlRel), "utf8");
    const panels = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(panels.length >= 1, `${htmlRel} must expose Show the code with data-lines`);
    for (const m of panels) {
      const targetFile = path.resolve(baseDir, m[1]);
      const lines = targetFile.endsWith("worker.js") ? workerLines : coreLines;
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?function\s+\w+\(/,
        `${htmlRel} data-lines="${start}-${end}" start must open a function`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${htmlRel} data-lines="${start}-${end}" end must close with '}'`);
    }
  };
  checkShowCode("models/granite-embedding-small-english-r2/index.html", MODEL_DIR);
  checkShowCode("models/granite-embedding-small-english-r2/basics/index.html", path.join(MODEL_DIR, "basics"));

  // Practical mid-batch release recovery, busy input guard, and accessible >=44px file upload
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?renderQueue\(\)/);
  assert.match(practicalHtml, /function addCustomItem\(\)\s*\{\s*if \(busy\) return;/);
  assert.match(practicalHtml, /\.p-upload-label:has\(input:focus-visible\)/);
  assert.doesNotMatch(practicalHtml, /id="fileUpload"[^>]*class="p-sr-only"/);

  // Multi-model dual loader, decoupled seqs, Promise.allSettled, aligned exports, and cleanup
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"Xenova\/all-MiniLM-L6-v2"/);
  assert.match(multiHtml, /graniteSeq/);
  assert.match(multiHtml, /minilmSeq/);
  assert.match(multiHtml, /graniteBusy/);
  assert.match(multiHtml, /minilmBusy/);
  assert.match(multiHtml, /Promise\.allSettled/);
  assert.match(multiHtml, /revokePendingDownloads/);
  assert.match(multiHtml, /if \(!gAligned && !mAligned\) return;/);
  assert.doesNotMatch(multiHtml, /\(margin \+\$\{gRes\.value\.metrics\.margin/);

  // Validate conformance.json and _questions.json (when present)
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
    for (const fg of q.followUpGoals || []) {
      assert.equal(typeof fg.goal, "string", "followUpGoals[].goal must be string");
      assert.ok(
        ["additive-demo", "targeted-fix"].includes(fg.kind),
        `followUpGoals[].kind must be additive-demo or targeted-fix, got "${fg.kind}"`,
      );
      assert.ok(
        ["low", "medium", "high"].includes(fg.priority),
        `followUpGoals[].priority must be low, medium, or high, got "${fg.priority}"`,
      );
    }
  }
});
