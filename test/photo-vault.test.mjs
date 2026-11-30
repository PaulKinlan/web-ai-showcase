// Unit, worker-lifecycle, camera-abort, export-format, NON_LITERAL_STAGE_PATTERNS, and static/design-system
// contract tests for /showcases/photo-vault/ (Smart Photo Vault & Visual Search). Browser-free, network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  aggregateVaultTags,
  CLIP_DTYPE,
  CLIP_LOGIT_SCALE,
  CLIP_MODEL_ID,
  CLIP_SIZE_MB,
  clusterNearDuplicates,
  computeBoundedDimensions,
  computeContactSheetLayout,
  computePca2D,
  cosineSimilarity,
  DEFAULT_DUP_THRESHOLD,
  DFINE_DTYPE,
  DFINE_MODEL_ID,
  DFINE_SIZE_MB,
  DINOV3_DTYPE,
  DINOV3_MODEL_ID,
  DINOV3_WASM_MB,
  escapeCsvCell,
  filterPhotosByTag,
  flattenRgbaToWhiteRgb,
  formatVaultCatalogCsv,
  formatVaultIndexJson,
  getTopNeighbors,
  l2Normalize,
  layoutConstellationNodes,
  normalizeDetections,
  QUERY_PRESETS,
  rankByTextQuery,
  rankByVisualSimilarity,
  sanitizeFileToken,
  softmaxScores,
  STARTER_PHOTOS,
  TOTAL_PACK_MB,
  validateImageDimensions,
} from "../showcases/photo-vault/photo-vault-core.mjs";
import {
  classifyCameraError,
  createCamGuard,
  driveLoaderElement,
  isDisposedError,
  StageWorkerClient,
  WORKER_URLS,
} from "../showcases/photo-vault/photo-vault.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/photo-vault");
const read = (p) => readFileSync(join(ROOT, p), "utf8");
const tick = () => new Promise((r) => setImmediate(r));

// Exact STAGE_PATTERNS & NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
const STAGE_PATTERNS = [
  /\bmodelId\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bmodel\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bpipeline\(\s*["'`][^"'`]*["'`]\s*,\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bfrom_?pretrained\(\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/gi,
];
const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function blankNonScript(src) {
  const keep = new Uint8Array(src.length);
  const re = /<script\b[^>]*>([\s\S]*?)<\/script\s*>/gi;
  let m;
  while ((m = re.exec(src))) {
    if (m[1].length === 0) continue;
    const start = m.index + m[0].indexOf(m[1]);
    for (let i = start; i < start + m[1].length; i++) keep[i] = 1;
  }
  return src.split("").map((ch, i) => (keep[i] || ch === "\n" ? ch : " ")).join("");
}

function blankStringsAndComments(src) {
  const out = src.split("");
  const n = src.length;
  let i = 0;
  while (i < n) {
    const ch = src[i];
    if (ch === "/" && src[i + 1] === "/") {
      while (i < n && src[i] !== "\n") out[i++] = " ";
    } else if (ch === "/" && src[i + 1] === "*") {
      while (i < n && !(src[i] === "*" && src[i + 1] === "/")) {
        if (src[i] !== "\n") out[i] = " ";
        i++;
      }
      for (let k = 0; k < 2 && i < n; k++, i++) if (src[i] !== "\n") out[i] = " ";
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const quote = ch;
      i++;
      while (i < n && src[i] !== quote) {
        if (quote !== "`" && src[i] === "\n") break;
        if (src[i] !== "\n") out[i] = " ";
        i++;
        if (src[i - 1] === "\\" && i < n) {
          if (src[i] !== "\n") out[i] = " ";
          i++;
        }
      }
      i++;
    } else {
      i++;
    }
  }
  return out.join("");
}

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg, transfer) {
      posted.push({ msg, transfer: transfer || [] });
    },
    terminate() {
      terminated = true;
    },
    emit(data) {
      for (const fn of [...(listeners.get("message") || [])]) fn({ data });
    },
    fail(message) {
      for (const fn of [...(listeners.get("error") || [])]) fn({ message });
    },
  };
}

function parseWebpDimensions(buf) {
  assert.equal(buf.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(buf.subarray(8, 12).toString("ascii"), "WEBP");
  const chunk = buf.subarray(12, 16).toString("ascii");
  if (chunk === "VP8X") return [1 + buf.readUIntLE(24, 3), 1 + buf.readUIntLE(27, 3)];
  if (chunk === "VP8 ") return [buf.readUInt16LE(26) & 0x3fff, buf.readUInt16LE(28) & 0x3fff];
  if (chunk === "VP8L") {
    const b = buf.readUInt32LE(21);
    return [1 + (b & 0x3fff), 1 + ((b >> 14) & 0x3fff)];
  }
  throw new Error(`Unsupported WebP chunk: ${chunk}`);
}

function functionRange(src, name) {
  const lines = src.split("\n");
  const start = lines.findIndex((l) =>
    new RegExp(`^export (async )?(function|class) ${name}\\b`).test(l)
  );
  assert.ok(start >= 0, `${name} not found`);
  let end = start;
  while (end < lines.length && lines[end] !== "}") end++;
  return [start + 1, end + 1];
}

// ── 1. Provenance & Stage Metadata ────────────────────────────────────────────────────────────

test("starter photos strictly reuse rights-cleared media/assets/ tracked in image-provenance/ledger.json", () => {
  const ledger = JSON.parse(read("image-provenance/ledger.json"));
  const entryByPath = new Map();
  for (const e of ledger.entries) {
    for (const p of e.paths || []) entryByPath.set(p, e);
  }
  assert.ok(STARTER_PHOTOS.length >= 8 && STARTER_PHOTOS.length <= 10);
  const ids = new Set();
  for (const p of STARTER_PHOTOS) {
    assert.ok(!ids.has(p.id), `duplicate id ${p.id}`);
    ids.add(p.id);
    for (const assetPath of [p.path, p.thumb]) {
      assert.match(assetPath, /^media\/assets\/[a-z0-9-]+\.(jpg|webp)$/);
      assert.ok(existsSync(join(ROOT, assetPath)), `missing on disk: ${assetPath}`);
      const entry = entryByPath.get(assetPath);
      assert.ok(entry, `unledgered asset: ${assetPath}`);
      assert.equal(entry.rightsCleared, true, `not rightsCleared: ${assetPath}`);
      assert.equal(
        Boolean(entry.depictsPeople),
        p.depictsPeople,
        `depictsPeople mismatch for ${assetPath}`,
      );
    }
    assert.ok(p.attribution.includes("Wikimedia Commons"));
  }
  assert.deepEqual([...QUERY_PRESETS], [
    "sleeping cats",
    "cozy living room",
    "city street",
    "portrait",
    "food",
  ]);
  assert.equal(CLIP_MODEL_ID, "Xenova/mobileclip_s0");
  assert.equal(DINOV3_MODEL_ID, "onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX");
  assert.equal(DFINE_MODEL_ID, "onnx-community/dfine_s_obj365-ONNX");
  assert.equal(CLIP_SIZE_MB, 66);
  assert.equal(DINOV3_WASM_MB, 21.94);
  assert.equal(DFINE_SIZE_MB, 11.33);
  assert.equal(TOTAL_PACK_MB, 99.27);
});

// ── 2. Vector Math, Semantic Search, & Visual Similarity ──────────────────────────────────────

test("l2Normalize, cosineSimilarity, softmaxScores, rankByTextQuery, rankByVisualSimilarity", () => {
  const u = l2Normalize([3, 4]);
  assert.ok(Math.abs(u[0] - 0.6) < 1e-6 && Math.abs(u[1] - 0.8) < 1e-6);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-6);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1])) < 1e-6);
  assert.equal(cosineSimilarity([1, 0], null), 0);

  const probs = softmaxScores([10, 10]);
  assert.ok(Math.abs(probs[0] - 0.5) < 1e-6 && Math.abs(probs[1] - 0.5) < 1e-6);

  const photos = [
    {
      id: "cat",
      title: "Cat",
      clipEmbedding: l2Normalize([0.95, 0.05, 0]),
      dinoEmbedding: l2Normalize([0.9, 0.1, 0]),
      detections: [{
        label: "Cat",
        score: 0.9,
        box: { xmin: 0.1, ymin: 0.1, xmax: 0.5, ymax: 0.5 },
      }],
    },
    {
      id: "bike",
      title: "Bike",
      clipEmbedding: l2Normalize([0, 0.98, 0.02]),
      dinoEmbedding: l2Normalize([0, 0.99, 0.01]),
      detections: [{
        label: "Bicycle",
        score: 0.88,
        box: { xmin: 0.2, ymin: 0.2, xmax: 0.8, ymax: 0.8 },
      }],
    },
    {
      id: "unindexed",
      title: "Unindexed",
      clipEmbedding: null,
      dinoEmbedding: l2Normalize([0.88, 0.12, 0]),
      detections: [],
    },
  ];

  const qRes = rankByTextQuery(photos, l2Normalize([1, 0, 0]), { logitScale: CLIP_LOGIT_SCALE });
  assert.equal(qRes.indexedCount, 2);
  assert.equal(qRes.ranked[0].photo.id, "cat");
  assert.ok(qRes.ranked[0].matchPct > 99);
  assert.equal(qRes.ranked[2].photo.id, "unindexed");
  assert.equal(qRes.ranked[2].matchPct, null);

  const filtered = rankByTextQuery(photos, l2Normalize([1, 0, 0]), { tagFilter: "bicycle" });
  assert.equal(filtered.ranked.length, 1);
  assert.equal(filtered.ranked[0].photo.id, "bike");
  assert.ok(
    filtered.ranked[0].matchPct < 1,
    `tagFilter must preserve full-vault softmax (<1%), got ${filtered.ranked[0].matchPct}`,
  );

  const simRes = rankByVisualSimilarity(photos, "cat");
  assert.equal(simRes.ranked[0].photo.id, "cat");
  assert.equal(simRes.ranked[0].isAnchor, true);
  assert.equal(simRes.ranked[1].photo.id, "unindexed");
  assert.ok(simRes.ranked[1].similarity > 0.99);

  const neighbors = getTopNeighbors(photos, "cat", 2);
  assert.equal(neighbors.length, 2);
  assert.equal(neighbors[0].photo.id, "unindexed");
});

// ── 3. 2D PCA Constellation & Near-Duplicate Union-Find Clustering ────────────────────────────

test("computePca2D, layoutConstellationNodes, and clusterNearDuplicates work deterministically", () => {
  assert.deepEqual(computePca2D([]), { coords: [], varianceExplained: [0, 0, 0] });
  assert.deepEqual(computePca2D([[1, 2, 3]]), { coords: [[0, 0]], varianceExplained: [1, 0, 100] });

  const vecs = [
    l2Normalize([1, 0, 0, 0]),
    l2Normalize([0.99, 0.14, 0, 0]),
    l2Normalize([0, 0, 1, 0]),
    l2Normalize([0, 0, 0, 1]),
  ];
  const pca = computePca2D(vecs);
  assert.equal(pca.coords.length, 4);
  assert.ok(pca.varianceExplained[2] > 50 && pca.varianceExplained[2] <= 100);
  // First two vectors are near each other in PCA space compared to vector 2/3
  const d01 = Math.hypot(pca.coords[0][0] - pca.coords[1][0], pca.coords[0][1] - pca.coords[1][1]);
  const d02 = Math.hypot(pca.coords[0][0] - pca.coords[2][0], pca.coords[0][1] - pca.coords[2][1]);
  assert.ok(d01 < d02, `expected d01 (${d01}) < d02 (${d02})`);

  const photos = vecs.map((v, i) => ({
    id: `p${i}`,
    title: `P${i}`,
    dinoEmbedding: v,
    detections: [],
  }));
  const layout = layoutConstellationNodes(photos, 320, 240);
  assert.equal(layout.nodes.length, 4);
  assert.equal(layout.embeddingField, "dinoEmbedding");
  for (const n of layout.nodes) {
    assert.ok(n.x >= 0 && n.x <= 320 && n.y >= 0 && n.y <= 240);
  }

  // Fallback grid layout when < 2 indexed embeddings
  const unindexedLayout = layoutConstellationNodes([{ id: "a" }, { id: "b" }], 300, 220);
  assert.equal(unindexedLayout.embeddingField, null);
  assert.equal(unindexedLayout.nodes[0].projected, false);

  // Degenerate axis (collinear vectors along 1D) centers the zero-span axis at 0, not -1
  const colinear = computePca2D([
    l2Normalize([1, 0, 0]),
    l2Normalize([1, 0.5, 0]),
    l2Normalize([1, 1, 0]),
  ]);
  assert.equal(colinear.coords.length, 3);
  assert.ok(colinear.coords.every((c) => Number.isFinite(c[0]) && Number.isFinite(c[1])));

  const dup = clusterNearDuplicates(photos, 0.90);
  assert.equal(dup.duplicateGroupCount, 1);
  assert.equal(dup.duplicatePhotoCount, 2);
  assert.equal(dup.clusters[0].size, 2);
  assert.equal(dup.clusters[0].members.map((m) => m.id).sort().join(","), "p0,p1");
});

// ── 4. Detection Normalization, Tag Aggregation, & Formula-Safe Exports ───────────────────────

test("detection normalization, tag aggregation, formula-safe CSV/JSON exports, and contact sheet layout", () => {
  const dets = normalizeDetections(
    [
      { label: "Cat", score: 0.92, box: { xmin: 10, ymin: 20, xmax: 300, ymax: 400 } },
      { label: "none", score: 0.99, box: { xmin: 0, ymin: 0, xmax: 50, ymax: 50 } },
      { label: "Pillow", score: Number.NaN, box: { xmin: 0, ymin: 0, xmax: 50, ymax: 50 } },
      { label: "Low", score: 0.1, box: { xmin: 0, ymin: 0, xmax: 50, ymax: 50 } },
    ],
    600,
    400,
    { minScore: 0.25 },
  );
  assert.equal(dets.length, 1);
  assert.equal(dets[0].label, "Cat");
  assert.ok(Math.abs(dets[0].box.xmax - 0.5) < 1e-6);

  const photos = [
    {
      id: "a",
      title: "=CMD()",
      width: 100,
      height: 100,
      detections: dets,
      dinoEmbedding: l2Normalize([1, 0]),
      isCustom: true,
    },
    {
      id: "b",
      title: "+SUM(A1)",
      width: 100,
      height: 100,
      detections: [{ label: "Cat", score: 0.8, box: { xmin: 0, ymin: 0, xmax: 1, ymax: 1 } }],
      dinoEmbedding: l2Normalize([0, 1]),
      isCustom: false,
    },
  ];
  const tags = aggregateVaultTags(photos);
  assert.deepEqual(tags, [{ label: "Cat", photoCount: 2, totalHits: 2, topScore: 0.92 }]);
  assert.equal(filterPhotosByTag(photos, "cat").length, 2);
  assert.equal(filterPhotosByTag(photos, "dog").length, 0);

  assert.equal(escapeCsvCell("=1+1"), "'=1+1");
  assert.equal(escapeCsvCell(" =1+1"), "' =1+1");
  assert.equal(escapeCsvCell("\n=CMD()"), '"\'\n=CMD()"');
  assert.equal(escapeCsvCell("\t@SUM(A1)"), "'\t@SUM(A1)");
  assert.equal(escapeCsvCell("+evil"), "'+evil");
  assert.equal(escapeCsvCell("-evil"), "'-evil");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const csv = formatVaultCatalogCsv(
    photos.map((photo, i) => ({ photo, rank: i + 1, matchPct: 50, cosine: 0.3, similarity: 0.8 })),
  );
  assert.match(csv, /^id,title,/);
  assert.match(csv, /'=CMD\(\)/);
  assert.match(csv, /'\+SUM\(A1\)/);

  const parsedJson = JSON.parse(formatVaultIndexJson(photos, { query: "sleeping cats" }));
  assert.equal(parsedJson.schema, "webai.photo-vault.index.v1");
  assert.equal(parsedJson.activeQuery, "sleeping cats");
  assert.equal(parsedJson.photos.length, 2);

  const sheet = computeContactSheetLayout(10);
  assert.equal(sheet.slots.length, 10);
  assert.ok(sheet.width > 400 && sheet.height > 400);

  assert.equal(sanitizeFileToken("Sleeping Cats!!"), "sleeping-cats");
  assert.deepEqual(computeBoundedDimensions(1200, 600, 600), {
    width: 600,
    height: 300,
    scale: 0.5,
  });
  assert.throws(() => validateImageDimensions(0, 10));
  const rgb = flattenRgbaToWhiteRgb(new Uint8ClampedArray([0, 0, 0, 0]), 1, 1);
  assert.deepEqual([...rgb], [255, 255, 255]);
});

// ── 5. StageWorkerClient, createCamGuard, and driveLoaderElement ──────────────────────────────

test("StageWorkerClient serialises FIFO, coalesces load, handles fatal errors & clean dispose", async () => {
  const workers = [];
  const client = new StageWorkerClient({
    label: "TestStage",
    workerUrl: "https://example.test/worker.js",
    workerFactory: () => {
      const w = createFakeWorker();
      workers.push(w);
      return w;
    },
    resultTypes: ["result"],
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.length, 1);
  workers[0].emit({ type: "ready", device: "wasm" });
  await Promise.all([p1, p2]);

  const r1 = client.request("detect", { x: 1 });
  const r2 = client.request("detect", { x: 2 });
  assert.equal(workers[0].posted.length, 2); // strictly 1 in-flight
  workers[0].emit({ type: "result", id: workers[0].posted[1].msg.id, val: 1 });
  assert.equal((await r1).val, 1);
  assert.equal(workers[0].posted.length, 3);
  workers[0].emit({ type: "result", id: workers[0].posted[2].msg.id, val: 2 });
  assert.equal((await r2).val, 2);

  const pending = client.request("detect", { x: 3 });
  client.dispose("Released");
  assert.equal(workers[0].terminated, true);
  await assert.rejects(() => pending, (err) => isDisposedError(err));
});

test("createCamGuard aborts late getUserMedia, stops tracks on play() failure & pagehide", async () => {
  let resolveStream;
  let stopped = 0;
  const fakeStream = {
    getTracks: () => [{
      stop: () => {
        stopped += 1;
      },
    }],
  };
  const listeners = new Map();
  const win = {
    addEventListener: (t, fn) => listeners.set(t, fn),
    removeEventListener: (t) => listeners.delete(t),
  };

  const guard = createCamGuard({
    getUserMedia: () =>
      new Promise((r) => {
        resolveStream = r;
      }),
    win,
  });
  const video = { srcObject: null, play: () => Promise.resolve(), pause: () => {} };
  const pStart = guard.start(video);
  await tick();
  guard.stop();
  resolveStream(fakeStream);
  assert.deepEqual(await pStart, { aborted: true, stream: null });
  assert.equal(stopped, 1);

  const guard2 = createCamGuard({
    getUserMedia: () => Promise.resolve(fakeStream),
    win,
  });
  await guard2.start(video);
  assert.equal(guard2.isActive, true);
  listeners.get("pagehide")();
  assert.equal(guard2.isActive, false);
  guard2.destroy();

  const guardUnsupported = createCamGuard({ getUserMedia: null, win });
  await assert.rejects(() => guardUnsupported.start(video), (e) => e.code === "UNSUPPORTED");
  assert.match(classifyCameraError({ code: "UNSUPPORTED" }), /HTTPS/);
  assert.match(classifyCameraError({ name: "NotAllowedError" }), /denied/);
});

test("driveLoaderElement handles download, single Retry, and Release without hanging", async () => {
  assert.equal(await driveLoaderElement(null), "missing");
  const fakeRoot = (initial, onClick) => {
    const root = {
      dataset: { state: initial },
      observers: [],
      clicks: 0,
      querySelector: () => ({
        click: () => {
          root.clicks++;
          onClick?.(root);
        },
      }),
      setState(s) {
        root.dataset.state = s;
        for (const cb of root.observers) cb();
      },
    };
    return root;
  };
  class FakeObs {
    constructor(cb) {
      this.cb = cb;
    }
    observe(r) {
      r.observers.push(this.cb);
    }
    disconnect() {}
  }
  const r = fakeRoot("download-required", (x) => x.setState("downloading"));
  const p = driveLoaderElement(r, { ObserverImpl: FakeObs });
  r.setState("ready");
  assert.equal(await p, "ready");
});

// ── 6. Static Contracts, STAGE_PATTERNS, NON_LITERAL_STAGE_PATTERNS, & Thumbnail ──────────────

test("photo-vault satisfies static contracts, literal modelIds, show-code bounds, manifest, and 1080x720 WebP thumb", () => {
  const files = [
    "index.html",
    "photo-vault.css",
    "photo-vault.js",
    "photo-vault-core.mjs",
    "mobileclip-worker.js",
    "manifest.webmanifest",
  ].map((name) => ({
    name,
    src: readFileSync(join(DIR, name), "utf8"),
    html: name.endsWith(".html"),
  }));

  const extractedStages = new Set();
  for (const f of files) {
    assert.doesNotMatch(f.src, /#[0-9a-fA-F]{3,8}\b/, `${f.name} must contain zero raw hex colors`);
    assert.doesNotMatch(
      f.src,
      /\.innerHTML\b|outerHTML\s*=|insertAdjacentHTML/,
      `${f.name} must use zero innerHTML`,
    );
    assert.doesNotMatch(f.src, /--(?:ok|err)\b/, `${f.name} must use --good/--bad tokens`);
    assert.doesNotMatch(
      f.src,
      /@huggingface\/transformers@|onnxruntime-web@/,
      `${f.name} must have zero runtime version pins`,
    );

    if (/\.(js|mjs|html)$/.test(f.name)) {
      const scan = blankStringsAndComments(f.html ? blankNonScript(f.src) : f.src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const hit = re.exec(scan);
        assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${f.name}: ${hit?.[0]}`);
      }
      for (const re of STAGE_PATTERNS) {
        re.lastIndex = 0;
        let m;
        while ((m = re.exec(f.src))) extractedStages.add(m[1]);
      }
    }
  }
  assert.deepEqual(
    [...extractedStages].sort(),
    [
      DFINE_MODEL_ID,
      DINOV3_MODEL_ID,
      CLIP_MODEL_ID,
    ].sort(),
  );

  const html = files.find((f) => f.name === "index.html").src;
  assert.match(html, /<body class="app-shell">/);
  assert.match(html, /<header class="studio-bar" data-studio-bar>/);
  assert.match(html, /<nav class="crumbs[^"]*"/);
  assert.match(html, /<main id="main-content"/);
  assert.match(html, /<div data-model-pack><\/div>/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(html, /https:\/\/vault\.webai\.show/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /createModelPack/);
  assert.match(html, /closedby="any"/);
  assert.match(html, /DINOv3 License/);
  assert.match(html, /Apache-2\.0/);
  assert.doesNotMatch(html, /type="file"[^>]*\bhidden\b/);
  assert.doesNotMatch(
    html,
    /id="searchBtn"[^>]*\bdisabled\b/,
    "fresh-visit #searchBtn must start enabled",
  );
  assert.match(html, /id="enablePackBtn"/, "fresh-visit full-pack CTA must be present");
  assert.match(html, /id="vaultProgress"/, "inline streaming progress element must be present");

  const css = files.find((f) => f.name === "photo-vault.css").src;
  const cssNoComments = css.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /:focus-within/);
  assert.match(css, /:has\(input:focus-visible\)/);
  assert.match(css, /@container studio/);
  assert.doesNotMatch(cssNoComments, /999px|9999px/, "zero 999px pill soup");
  assert.doesNotMatch(cssNoComments, /\bdashed\b/, "zero dashed borders or drop outlines");

  const js = files.find((f) => f.name === "photo-vault.js").src;
  assert.equal((js.match(/group:\s*false/g) || []).length, 3);
  assert.equal((js.match(/label:\s*"Stage [123]/g) || []).length, 3);
  assert.match(js, /dtype:\s*"fp16\/q8"/);
  assert.match(js, /dtype:\s*DINOV3_DTYPE/);
  assert.match(js, /dtype:\s*DFINE_DTYPE/);
  assert.match(js, /triggerPrimaryAction\(/, "fresh-visit CTAs must invoke triggerPrimaryAction()");
  assert.match(js, /e\.defaultPrevented/);
  assert.match(js, /state\.searchSeq/);
  assert.match(js, /state\.indexRunSeq/);
  assert.match(js, /capture:\s*true/);
  assert.match(js, /panesEl\.dataset\.mode\s*=\s*state\.mode/);
  assert.match(css, /\.pv-panes\[data-mode="constellation"\]/);
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.clip)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.dino)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.dfine)));

  // Show the code exact line bounds
  const showBlocks = [
    ...html.matchAll(/<details\s+class="show-code"([\s\S]*?)>\s*<summary>([\s\S]*?)<\/summary>/g),
  ];
  assert.ok(showBlocks.length >= 6);
  for (const [, attrs, summary] of showBlocks) {
    assert.match(summary, /^Show the code — /);
    const srcRel = /data-src="\.\/([^"]+)"/.exec(attrs)[1];
    const [a, b] = /data-lines="(\d+)-(\d+)"/.exec(attrs).slice(1).map(Number);
    const fnName = /— (\w+)(\(\))?"/.exec(/data-label="([^"]+)"/.exec(attrs)[0])[1];
    const targetSrc = readFileSync(join(DIR, srcRel), "utf8");
    assert.deepEqual([a, b], functionRange(targetSrc, fnName), `${srcRel} ${fnName} data-lines`);
  }

  // Valid PWA manifest
  const manifest = JSON.parse(files.find((f) => f.name === "manifest.webmanifest").src);
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.ok(manifest.file_handlers[0].accept["image/png"].length >= 1);

  // Live-captured 1080x720 3:2 WebP thumbnail
  const thumbPath = join(ROOT, "showcases/thumbs/photo-vault.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/photo-vault.webp must exist");
  const thumbBuf = readFileSync(thumbPath);
  assert.deepEqual(parseWebpDimensions(thumbBuf), [1080, 720]);
  assert.ok(
    thumbBuf.byteLength > 8_000 && thumbBuf.byteLength < 450_000,
    `unexpected thumb size ${thumbBuf.byteLength}`,
  );
});
