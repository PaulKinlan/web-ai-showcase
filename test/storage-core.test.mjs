import assert from "node:assert/strict";
import test from "node:test";
import {
  buildStorageInventory,
  formatBytes,
  inferHuggingFaceModelId,
  inferModelId,
  isAppOrRuntimeCache,
  isRuntimeCache,
  matchesModelId,
  planLruEviction,
  sortDownloadedModels,
} from "../storage/storage-core.mjs";

test("formats sizes without pretending unknown values are zero", () => {
  assert.equal(formatBytes(null), "Size unavailable");
  assert.equal(formatBytes(250_000_000), "250.0 MB");
  assert.equal(formatBytes(1_900_000_000), "1.90 GB");
});

test("matches plain and encoded model identifiers", () => {
  assert.equal(
    matchesModelId("https://huggingface.co/Xenova/clip/resolve/main/a.onnx", "Xenova/clip"),
    true,
  );
  assert.equal(matchesModelId("https://cache.test/Xenova%2Fclip/a.onnx", "Xenova/clip"), true);
});

test("infers Hugging Face repositories but ignores library assets", () => {
  assert.equal(
    inferHuggingFaceModelId(
      "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/config.json",
    ),
    "Xenova/clip-vit-base-patch32",
  );
  assert.equal(
    inferHuggingFaceModelId("https://cdn.jsdelivr.net/npm/onnxruntime-web/ort.wasm"),
    null,
  );
});

test("groups validated, unverified, and resumable storage without double counting", () => {
  const known = "https://huggingface.co/Xenova/clip/resolve/main/model.onnx";
  const unknown = "https://huggingface.co/acme/other/resolve/main/model.onnx";
  const inventory = buildStorageInventory({
    records: [{ key: "k", modelId: "Xenova/clip", files: [known], runtime: "transformers.js" }],
    cacheEntries: [
      { cacheName: "transformers-cache", url: known, bytes: 100 },
      { cacheName: "transformers-cache", url: unknown, bytes: 40 },
      { cacheName: "webai-shell", url: "https://site.test/styles.css", bytes: 10 },
    ],
    partials: [{
      url: "https://huggingface.co/acme/large/resolve/main/model.onnx",
      receivedBytes: 25,
    }],
    models: [{ hfId: "Xenova/clip", title: "CLIP", slug: "clip-demo", sizeMB: 88 }],
  });
  assert.equal(inventory.downloaded.length, 2);
  assert.equal(inventory.downloaded[0].title, "CLIP");
  assert.equal(inventory.downloaded[0].verified, true);
  assert.equal(inventory.downloaded[1].verified, false);
  assert.equal(inventory.partials.length, 1);
  assert.equal(inventory.totalKnownBytes, 165);
  assert.deepEqual(inventory.claimedUrls.sort(), [known, unknown].sort());
});

test("filters webai-runtime-* and webai-shell-* out of model inventory and recognizes MediaPipe + Xet CDN URLs", () => {
  const mpUrl =
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
  const xetUrl = "https://cas-bridge.xethub-eu.hf.co/xet-bridge-eu/abc123";
  const runtimeUrl =
    "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm";

  assert.equal(inferModelId(mpUrl), "mediapipe-models/face_landmarker/face_landmarker");
  assert.equal(inferModelId(xetUrl), "huggingface-xet");
  assert.equal(inferModelId(runtimeUrl), null);

  const inventory = buildStorageInventory({
    records: [],
    cacheEntries: [
      { cacheName: "webai-shell-2026-11-27-netfirst", url: "https://webai.show/index.html", bytes: 5000 },
      { cacheName: "webai-runtime-v1", url: runtimeUrl, bytes: 21_000_000 },
      { cacheName: "mediapipe-cache", url: mpUrl, bytes: 3_750_000 },
      { cacheName: "transformers-cache", url: xetUrl, bytes: 1_200_000 },
    ],
    partials: [],
    models: [{
      modelUrl: mpUrl,
      title: "MediaPipe Face Landmarker",
      slug: "face-landmarker",
      sizeMB: 4,
    }],
  });

  assert.equal(inventory.downloaded.length, 2);
  assert.equal(inventory.downloaded[0].title, "MediaPipe Face Landmarker");
  assert.equal(inventory.downloaded[0].slug, "face-landmarker");
  assert.equal(inventory.downloaded[0].knownBytes, 3_750_000);
  assert.equal(inventory.downloaded[1].modelId, "huggingface-xet");
  assert.equal(inventory.downloaded[1].knownBytes, 1_200_000);
  assert.equal(inventory.runtimeEntries.length, 1);
  assert.equal(inventory.runtimeKnownBytes, 21_000_000);
  assert.equal(inventory.totalKnownBytes, 4_950_000);
  assert.equal(inventory.claimedUrls.includes(runtimeUrl), false);
});

test("merges OPFS entries, sorts by LRU/recency/name, and plans least-recently-used budget eviction", () => {
  const u1 = "https://huggingface.co/acme/old-heavy/resolve/main/model.onnx";
  const u2 = "https://huggingface.co/acme/mid-opfs/resolve/main/model.onnx";
  const u3 = "https://huggingface.co/acme/fresh/resolve/main/model.onnx";

  const inv = buildStorageInventory({
    records: [
      { key: "k1", modelId: "acme/old-heavy", files: [u1], lastUsedAt: "2026-11-01T10:00:00Z" },
      { key: "k2", modelId: "acme/mid-opfs", files: [u2], lastUsedAt: "2026-11-15T10:00:00Z" },
      { key: "k3", modelId: "acme/fresh", files: [u3], lastUsedAt: "2026-11-26T10:00:00Z" },
    ],
    cacheEntries: [
      { cacheName: "transformers-cache", url: u1, bytes: 600_000_000 },
      { cacheName: "transformers-cache", url: u3, bytes: 300_000_000 },
    ],
    opfsEntries: [
      { cacheName: "opfs:webai-models-v1", store: "opfs", url: u2, bytes: 400_000_000, lastUsedAt: Date.parse("2026-11-15T10:00:00Z") },
    ],
    models: [
      { hfId: "acme/old-heavy", title: "Old Heavy", slug: "old-heavy" },
      { hfId: "acme/mid-opfs", title: "Mid OPFS", slug: "mid-opfs" },
      { hfId: "acme/fresh", title: "Fresh", slug: "fresh" },
    ],
  });

  assert.equal(inv.downloaded.length, 3);
  const opfsModel = inv.downloaded.find((g) => g.modelId === "acme/mid-opfs");
  assert.deepEqual(opfsModel.stores, ["opfs"]);

  const lru = sortDownloadedModels(inv.downloaded, "lru-asc");
  assert.deepEqual(lru.map((g) => g.slug), ["old-heavy", "mid-opfs", "fresh"]);

  const recent = sortDownloadedModels(inv.downloaded, "recent-desc");
  assert.deepEqual(recent.map((g) => g.slug), ["fresh", "mid-opfs", "old-heavy"]);

  // Total 1.3 GB, budget 800 MB -> evicts oldest (600 MB), leaving 700 MB <= 800 MB!
  const plan = planLruEviction(inv.downloaded, { maxBytes: 800_000_000 });
  assert.deepEqual(plan.evict.map((g) => g.slug), ["old-heavy"]);
  assert.equal(plan.reclaimBytes, 600_000_000);
  assert.equal(plan.remainingBytes, 700_000_000);
});

test("does not misclassify webai-runtime-models-v1 as a SW runtime cache", () => {
  assert.equal(isRuntimeCache("webai-runtime-v1"), true);
  assert.equal(isRuntimeCache("webai-runtime-v2"), true);
  assert.equal(isRuntimeCache("webai-runtime"), true);
  assert.equal(isRuntimeCache("webai-runtime-models-v1"), false);
  assert.equal(isAppOrRuntimeCache("webai-runtime-models-v1"), false);
  assert.equal(isAppOrRuntimeCache("webai-runtime-v1"), true);

  const magicTouchUrl =
    "https://storage.googleapis.com/mediapipe-models/interactive_segmenter/magic_touch/float32/1/magic_touch.tflite";
  const ortWasmUrl =
    "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort-wasm-simd-threaded.wasm";

  const inv = buildStorageInventory({
    records: [],
    cacheEntries: [
      { cacheName: "webai-runtime-models-v1", url: magicTouchUrl, bytes: 6_227_884 },
      { cacheName: "webai-runtime-v1", url: ortWasmUrl, bytes: 12_666_427 },
    ],
    models: [
      {
        modelUrl: magicTouchUrl,
        title: "Interactive Segmenter (MagicTouch)",
        slug: "interactive-segmenter",
        sizeMB: 6.2,
      },
    ],
  });

  assert.equal(inv.downloaded.length, 1);
  assert.equal(inv.downloaded[0].slug, "interactive-segmenter");
  assert.equal(inv.downloaded[0].knownBytes, 6_227_884);
  assert.equal(inv.runtimeEntries.length, 1);
  assert.equal(inv.runtimeEntries[0].url, ortWasmUrl);
  assert.equal(inv.runtimeKnownBytes, 12_666_427);
  assert.equal(inv.totalKnownBytes, 6_227_884);
});
