// Comprehensive browser-free unit & invariant tests for WICG Cross-Origin Storage integration.
// Covers: feature detection, spec getFileHandle() preference + requestFileHandle fallback, HF LFS
// Range probe + origin trust guard, two-origin CacheStorage bridge zero-duplication round-trip,
// model-store / model-prefetch / model-cache / MediaPipe / storage-core integration, and 100%
// fleet worker coverage (plus no COS calls in sw.js & preserved show-code data-lines ranges).

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import {
  _resetCosMemoryState,
  COS_HASH_CACHE_NAME,
  fromCosHashCacheKey,
  getCosHandle,
  getCrossOriginStorageStatus,
  installCrossOriginCacheBridge,
  isCosHashMetadataResponse,
  isCrossOriginStorageSupported,
  isRuntimeCacheName,
  isShareableModelCacheName,
  isShareableModelUrl,
  listCosHashEntries,
  normalizeSha256,
  openRawCache,
  parseGitLfsPointerSha256,
  readCosHashRecord,
  resolveMediaPipeModelAsset,
  resolveUrlSha256,
  toCosHashCacheKey,
  toHuggingFaceRawUrl,
  writeCosHashRecord,
} from "../lib/cross-origin-storage.mjs";
import { fetchCachedModel, createTransformersCustomCache, listOpfsEntries } from "../lib/model-store.mjs";
import { assetUrl, prefetchModel } from "../lib/model-prefetch.mjs";
import {
  clearModelCache,
  inspectModel,
  recordValidated,
  scanCacheInventory,
} from "../lib/model-cache.js";
import { UntrustedHFRedirectError } from "../lib/model-redirect.mjs";
import { buildStorageInventory } from "../storage/storage-core.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const sha256Hex = (buf) => createHash("sha256").update(buf).digest("hex");

function createSpecCosStore({ mode = "getFileHandle", failOnCreateError = null } = {}) {
  const blobs = new Map(); // sha256 -> { bytes: Uint8Array, origins: string | string[] }
  const calls = { getFileHandle: 0, requestFileHandle: 0, creates: [] };

  async function handleImpl(hashDesc, options) {
    if (!hashDesc || hashDesc.algorithm !== "SHA-256" || !/^[0-9a-f]{64}$/i.test(hashDesc.value)) {
      throw new TypeError("Invalid HashDescriptor");
    }
    const sha = hashDesc.value.toLowerCase();
    const create = Boolean(options?.create);
    if (create && failOnCreateError) {
      throw failOnCreateError;
    }
    if (!blobs.has(sha) && !create) {
      throw new DOMException("Not found in Cross-Origin Storage", "NotFoundError");
    }
    if (create) {
      calls.creates.push({ sha256: sha, origins: options?.origins ?? null });
    }
    return {
      async getFile() {
        const entry = blobs.get(sha);
        if (!entry) throw new DOMException("Not found", "NotFoundError");
        const bytes = entry.bytes;
        return {
          size: bytes.byteLength,
          type: "application/octet-stream",
          async arrayBuffer() {
            return bytes.slice().buffer;
          },
          stream() {
            return new ReadableStream({
              start(c) {
                c.enqueue(bytes.slice());
                c.close();
              },
            });
          },
        };
      },
      async createWritable() {
        const chunks = [];
        return {
          async write(data) {
            const u8 = data instanceof Uint8Array
              ? data
              : data instanceof ArrayBuffer
                ? new Uint8Array(data)
                : new Uint8Array(await new Response(data).arrayBuffer());
            chunks.push(u8.slice());
          },
          async close() {
            const total = chunks.reduce((s, c) => s + c.byteLength, 0);
            const merged = new Uint8Array(total);
            let off = 0;
            for (const c of chunks) {
              merged.set(c, off);
              off += c.byteLength;
            }
            const actual = sha256Hex(merged);
            if (actual !== sha) {
              throw new DOMException(
                `SHA-256 mismatch: expected ${sha}, got ${actual}`,
                "DataError",
              );
            }
            blobs.set(sha, { bytes: merged, origins: options?.origins ?? "*" });
          },
          async abort() {
            chunks.length = 0;
          },
        };
      },
    };
  }

  const cos = {};
  if (mode === "getFileHandle" || mode === "both") {
    cos.getFileHandle = async (hashDesc, options) => {
      calls.getFileHandle++;
      return handleImpl(hashDesc, options);
    };
  }
  if (mode === "requestFileHandle" || mode === "both") {
    cos.requestFileHandle = async (hashDesc, options) => {
      calls.requestFileHandle++;
      return handleImpl(hashDesc, options);
    };
  }
  return { cos, blobs, calls };
}

function createMemoryCaches() {
  const buckets = new Map();
  return {
    _buckets: buckets,
    async has(name) {
      return buckets.has(name);
    },
    async keys() {
      return [...buckets.keys()];
    },
    async delete(name) {
      return buckets.delete(name);
    },
    async open(name) {
      if (!buckets.has(name)) buckets.set(name, new Map());
      const map = buckets.get(name);
      return {
        async match(req) {
          const key = typeof req === "string" ? req : req?.url;
          const stored = map.get(key);
          return stored ? stored.clone() : undefined;
        },
        async put(req, res) {
          const key = typeof req === "string" ? req : req?.url;
          const buf = new Uint8Array(await res.arrayBuffer());
          map.set(
            key,
            new Response(buf, {
              status: res.status || 200,
              statusText: res.statusText || "",
              headers: res.headers,
            }),
          );
        },
        async delete(req) {
          const key = typeof req === "string" ? req : req?.url;
          return map.delete(key);
        },
        async keys() {
          return [...map.keys()].map((url) => ({ url }));
        },
      };
    },
    async match(req, opts) {
      const key = typeof req === "string" ? req : req?.url;
      if (opts?.cacheName) {
        const map = buckets.get(opts.cacheName);
        return map?.has(key) ? map.get(key).clone() : undefined;
      }
      for (const map of buckets.values()) {
        if (map.has(key)) return map.get(key).clone();
      }
      return undefined;
    },
  };
}

function createMockOpfsRoot() {
  const dirs = new Map();
  function makeDir(name) {
    const files = new Map();
    const dir = {
      name,
      async getDirectoryHandle(sub, { create = false } = {}) {
        if (!dirs.has(sub)) {
          if (!create) throw new DOMException("Not found", "NotFoundError");
          dirs.set(sub, makeDir(sub));
        }
        return dirs.get(sub);
      },
      async getFileHandle(fname, { create = false } = {}) {
        if (!files.has(fname)) {
          if (!create) throw new DOMException("Not found", "NotFoundError");
          files.set(fname, new Uint8Array(0));
        }
        const handle = {
          name: fname,
          async getFile() {
            const bytes = files.get(handle.name);
            return {
              size: bytes.byteLength,
              async arrayBuffer() { return bytes.slice().buffer; },
              async text() { return new TextDecoder().decode(bytes); },
              stream() {
                return new ReadableStream({
                  start(c) { c.enqueue(bytes.slice()); c.close(); },
                });
              },
            };
          },
          async createWritable() {
            const chunks = [];
            return {
              async write(data) {
                const u8 = data instanceof Uint8Array ? data : new Uint8Array(data);
                chunks.push(u8.slice());
              },
              async close() {
                const total = chunks.reduce((s, c) => s + c.byteLength, 0);
                const out = new Uint8Array(total);
                let off = 0;
                for (const c of chunks) { out.set(c, off); off += c.byteLength; }
                files.set(handle.name, out);
              },
              async abort() { chunks.length = 0; },
            };
          },
          async move(_, newName) {
            const bytes = files.get(handle.name);
            files.delete(handle.name);
            files.set(newName, bytes);
            handle.name = newName;
          },
        };
        return handle;
      },
      async removeEntry(fname) { files.delete(fname); },
      async *entries() { for (const [k, v] of files.entries()) yield [k, v]; },
    };
    return dir;
  }
  return makeDir("root");
}

test("feature detection prefers spec getFileHandle over requestFileHandle and no-ops when absent", async () => {
  assert.equal(isCrossOriginStorageSupported(undefined), false);
  assert.equal(isCrossOriginStorageSupported({}), false);
  assert.deepEqual(getCrossOriginStorageStatus({}), { supported: false, method: null });

  const both = createSpecCosStore({ mode: "both" });
  assert.equal(isCrossOriginStorageSupported({ crossOriginStorage: both.cos }), true);
  assert.deepEqual(getCrossOriginStorageStatus({ crossOriginStorage: both.cos }), {
    supported: true,
    method: "getFileHandle",
  });
  await assert.rejects(
    getCosHandle("a".repeat(64), undefined, { crossOriginStorage: both.cos }),
    /Not found/,
  );
  assert.equal(both.calls.getFileHandle, 1);
  assert.equal(both.calls.requestFileHandle, 0, "must not call deprecated requestFileHandle when getFileHandle exists");

  const legacy = createSpecCosStore({ mode: "requestFileHandle" });
  assert.deepEqual(getCrossOriginStorageStatus({ crossOriginStorage: legacy.cos }), {
    supported: true,
    method: "requestFileHandle",
  });
  await assert.rejects(
    getCosHandle("a".repeat(64), undefined, { crossOriginStorage: legacy.cos }),
    /Not found/,
  );
  assert.equal(legacy.calls.requestFileHandle, 1);

  await assert.rejects(
    getCosHandle("not-a-sha256", undefined, { crossOriginStorage: both.cos }),
    TypeError,
  );

  // Absent COS: installCrossOriginCacheBridge leaves caches untouched.
  const caches = createMemoryCaches();
  const originalOpen = caches.open;
  const installed = installCrossOriginCacheBridge({ caches, navigator: {} });
  assert.equal(installed, false);
  assert.equal(caches.open, originalOpen);
});

test("URL eligibility, LFS pointer parsing, and HF /raw/ Range trust boundary", async () => {
  _resetCosMemoryState();
  assert.equal(normalizeSha256(`"ABCDEF${"0".repeat(58)}"`), `abcdef${"0".repeat(58)}`);
  assert.equal(normalizeSha256("xyz"), null);

  assert.equal(isShareableModelCacheName("transformers-cache"), true);
  assert.equal(isShareableModelCacheName("webllm/model"), true);
  assert.equal(isShareableModelCacheName("webai-runtime-models-v1"), true);
  assert.equal(isShareableModelCacheName("webai-shell-v1"), false);
  assert.equal(isShareableModelCacheName("webai-runtime-v1"), false);
  assert.equal(isShareableModelCacheName("webai-runtime-v2"), false);
  assert.equal(isShareableModelCacheName(COS_HASH_CACHE_NAME), false);
  assert.equal(isRuntimeCacheName("webai-runtime-v1"), true);
  assert.equal(isRuntimeCacheName("webai-runtime-models-v1"), false);

  const hfResolve = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx";
  assert.equal(isShareableModelUrl(hfResolve), true);
  assert.equal(isShareableModelUrl("https://huggingface.co/api/models/Xenova/all-MiniLM-L6-v2"), false);
  assert.equal(
    isShareableModelUrl("https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"),
    true,
  );
  assert.equal(isShareableModelUrl("https://evil.example/model.onnx"), false);

  assert.equal(
    toHuggingFaceRawUrl(hfResolve),
    "https://huggingface.co/Xenova/all-MiniLM-L6-v2/raw/main/onnx/model_quantized.onnx",
  );

  const lfsHash = "b".repeat(64);
  const pointer = [
    "version https://git-lfs.github.com/spec/v1",
    `oid sha256:${lfsHash}`,
    "size 22638443",
    "",
  ].join("\n");
  assert.equal(parseGitLfsPointerSha256(pointer), lfsHash);
  assert.equal(parseGitLfsPointerSha256('{"model_type":"bert"}'), null);

  // Off-origin redirect on HF /raw/ probe must be rejected by assertTrustedHFResponse.
  await assert.rejects(
    resolveUrlSha256(hfResolve, {
      cachesImpl: createMemoryCaches(),
      fetchImpl: async () => ({
        ok: true,
        status: 206,
        url: "https://evil.example/hijacked",
        type: "cors",
        text: async () => pointer,
      }),
    }),
    UntrustedHFRedirectError,
  );

  // Deduplicates concurrent /raw/ probes for the same URL.
  _resetCosMemoryState();
  let netCalls = 0;
  const trustedFetch = async (u) => {
    netCalls++;
    return {
      ok: true,
      status: 206,
      url: u,
      type: "cors",
      text: async () => pointer,
    };
  };
  const caches = createMemoryCaches();
  const [h1, h2] = await Promise.all([
    resolveUrlSha256(hfResolve, { cachesImpl: caches, fetchImpl: trustedFetch }),
    resolveUrlSha256(hfResolve, { cachesImpl: caches, fetchImpl: trustedFetch }),
  ]);
  assert.equal(h1, lfsHash);
  assert.equal(h2, lfsHash);
  assert.equal(netCalls, 1);
});

test("two-origin CacheStorage bridge shares weights via COS with zero local duplication and safe fallback", async () => {
  _resetCosMemoryState();
  const cosStore = createSpecCosStore({ mode: "getFileHandle" });
  const modelUrl = "https://huggingface.co/onnx-community/demo/resolve/main/onnx/model_q8.onnx";
  const rawUrl = toHuggingFaceRawUrl(modelUrl);
  const payload = new Uint8Array([11, 22, 33, 44, 55, 66, 77, 88]);
  const digest = sha256Hex(payload);
  const lfsPointer = `version https://git-lfs.github.com/spec/v1\noid sha256:${digest}\nsize ${payload.byteLength}\n`;

  const fetchImpl = async (url) => {
    if (url === rawUrl) {
      return {
        ok: true,
        status: 206,
        url: rawUrl,
        type: "cors",
        text: async () => lfsPointer,
      };
    }
    throw new Error(`Unexpected full weight network fetch for ${url}`);
  };

  // Origin A downloads once and calls caches.open("transformers-cache").put(...)
  const cachesA = createMemoryCaches();
  const scopeA = {
    caches: cachesA,
    navigator: { crossOriginStorage: cosStore.cos },
    fetch: fetchImpl,
  };
  assert.equal(installCrossOriginCacheBridge(scopeA), true);

  const cacheA = await cachesA.open("transformers-cache");
  await cacheA.put(
    modelUrl,
    new Response(payload, {
      status: 200,
      headers: {
        "Content-Type": "application/octet-stream",
        "Content-Length": String(payload.byteLength),
      },
    }),
  );

  // Zero duplicate bytes in Origin A's raw transformers-cache; bytes live once in COS with origins:"*".
  assert.equal(cachesA._buckets.get("transformers-cache").size, 0, "must not duplicate weights in local transformers-cache");
  assert.equal(cosStore.blobs.size, 1);
  assert.deepEqual(cosStore.blobs.get(digest).bytes, payload);
  assert.equal(cosStore.calls.creates[0].origins, "*");
  assert.equal(cachesA._buckets.get(COS_HASH_CACHE_NAME).has(toCosHashCacheKey(modelUrl)), true);
  assert.equal(cachesA._buckets.get(COS_HASH_CACHE_NAME).has(modelUrl), false, "COS index must use isolated key so raw caches.match(modelUrl) never collides");

  // App-shell & runtime caches are NOT bridged.
  const shellCacheA = await cachesA.open("webai-shell-v1");
  await shellCacheA.put("https://webai.show/app.js", new Response("ok"));
  assert.equal(cachesA._buckets.get("webai-shell-v1").size, 1);

  // Simulate a completely separate origin (Origin B, fresh empty CacheStorage & cold memory map).
  _resetCosMemoryState();
  const cachesB = createMemoryCaches();
  const scopeB = {
    caches: cachesB,
    navigator: { crossOriginStorage: cosStore.cos },
    fetch: fetchImpl,
  };
  assert.equal(installCrossOriginCacheBridge(scopeB), true);

  const cacheB = await cachesB.open("transformers-cache");
  const hitB = await cacheB.match(modelUrl);
  assert.ok(hitB, "Origin B should hit Origin A's COS weights without re-downloading");
  assert.equal(hitB.headers.get("X-WebAI-Cache"), "cross-origin-storage");
  assert.equal(hitB.headers.get("Content-Length"), String(payload.byteLength));
  assert.deepEqual(new Uint8Array(await hitB.arrayBuffer()), payload);

  // Allow fire-and-forget writeCosHashRecord from readFromCos to settle.
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(cachesB._buckets.get(COS_HASH_CACHE_NAME).has(toCosHashCacheKey(modelUrl)), true);

  // Delete cleans local index cleanly.
  assert.equal(await cacheB.delete(modelUrl), true);
  assert.equal(cachesB._buckets.get(COS_HASH_CACHE_NAME).has(toCosHashCacheKey(modelUrl)), false);

  // Fallback on COS QuotaExceededError / NotAllowedError -> falls back cleanly to raw local cache.
  _resetCosMemoryState();
  const blockedCos = createSpecCosStore({
    mode: "getFileHandle",
    failOnCreateError: new DOMException("Quota exceeded", "QuotaExceededError"),
  });
  const cachesC = createMemoryCaches();
  const scopeC = {
    caches: cachesC,
    navigator: { crossOriginStorage: blockedCos.cos },
    fetch: fetchImpl,
  };
  installCrossOriginCacheBridge(scopeC);
  const cacheC = await cachesC.open("transformers-cache");
  await cacheC.put(
    modelUrl,
    new Response(payload, {
      status: 200,
      headers: { "Content-Length": String(payload.byteLength) },
    }),
  );
  assert.equal(cachesC._buckets.get("transformers-cache").has(modelUrl), true);
  const localHitC = await cacheC.match(modelUrl);
  assert.deepEqual(new Uint8Array(await localHitC.arrayBuffer()), payload);

  // Chunked stream without Content-Length header goes to COS cleanly when <= 64 MB, and declared
  // > 64 MB unknown-hash responses bypass COS directly into raw local cache without buffering.
  _resetCosMemoryState();
  const cosD = createSpecCosStore({ mode: "getFileHandle" });
  const cachesD = createMemoryCaches();
  installCrossOriginCacheBridge({ caches: cachesD, navigator: { crossOriginStorage: cosD.cos }, fetch: fetchImpl });
  const cacheD = await cachesD.open("transformers-cache");
  const configUrl = "https://huggingface.co/onnx-community/demo/resolve/main/config.json";
  const cfgBytes = new TextEncoder().encode('{"architectures":["BertModel"]}');
  const chunkedCfg = new ReadableStream({
    start(c) {
      c.enqueue(cfgBytes.subarray(0, 12));
      c.enqueue(cfgBytes.subarray(12));
      c.close();
    },
  });
  await cacheD.put(configUrl, new Response(chunkedCfg, { status: 200 }));
  assert.equal(cachesD._buckets.get("transformers-cache").size, 0);
  const cfgHit = await cacheD.match(configUrl);
  assert.equal(cfgHit.headers.get("X-WebAI-Cache"), "cross-origin-storage");
  assert.deepEqual(new Uint8Array(await cfgHit.arrayBuffer()), cfgBytes);

  const hugeNonHfUrl = "https://cdn.jsdelivr.net/npm/some-pkg/weights.bin";
  await cacheD.put(
    hugeNonHfUrl,
    new Response(new Uint8Array([1, 2, 3]), { status: 200, headers: { "Content-Length": String(70 * 1024 * 1024) } }),
  );
  assert.equal(cachesD._buckets.get("transformers-cache").has(hugeNonHfUrl), true);
});

test("model-store, model-prefetch, MediaPipe, model-cache, and storage-core integrate cleanly with COS", async () => {
  _resetCosMemoryState();
  const cosStore = createSpecCosStore({ mode: "getFileHandle" });
  const nav = { crossOriginStorage: cosStore.cos };
  const cachesA = createMemoryCaches();
  const cachesB = createMemoryCaches();
  const opfsRootA = createMockOpfsRoot();
  const weightBytes = new TextEncoder().encode("shared-showcase-onnx-weights-payload");
  const digest = sha256Hex(weightBytes);
  const weightUrl = "https://huggingface.co/onnx-community/showcase-model/resolve/main/onnx/model.onnx";

  installCrossOriginCacheBridge({
    caches: cachesA,
    navigator: nav,
    fetch: async () => ({ ok: false, status: 404 }),
  });

  // 1. model-store fetchCachedModel writes ONCE to COS (no OPFS .bin duplicate) & hits COS on Origin B.
  let netDownloads = 0;
  const resA = await fetchCachedModel(weightUrl, {
    expectedSha256: digest,
    cachesImpl: cachesA,
    nav,
    rootDirPromise: Promise.resolve(opfsRootA),
    fetchImpl: async () => {
      netDownloads++;
      return new Response(weightBytes, {
        status: 200,
        headers: { "Content-Length": String(weightBytes.byteLength), "Content-Type": "application/octet-stream" },
      });
    },
  });
  assert.equal(resA.source, "network-cos");
  assert.equal(resA.sha256, digest);
  assert.deepEqual(resA.bytes, weightBytes);
  assert.equal(netDownloads, 1);
  assert.equal((await listOpfsEntries({ rootDirPromise: Promise.resolve(opfsRootA) })).length, 0);

  // Origin B gets COS hit immediately with 0 network calls.
  _resetCosMemoryState();
  const resB = await fetchCachedModel(weightUrl, {
    expectedSha256: digest,
    cachesImpl: cachesB,
    nav,
    rootDirPromise: Promise.resolve(createMockOpfsRoot()),
    fetchImpl: async () => {
      throw new Error("Should not hit network when COS already stores expectedSha256");
    },
  });
  assert.equal(resB.source, "cos");
  assert.deepEqual(resB.bytes, weightBytes);

  // Custom cache adapter reads from COS cleanly too.
  const customCache = createTransformersCustomCache({ cachesImpl: cachesB, nav });
  const customHit = await customCache.match(weightUrl);
  assert.ok(customHit);
  assert.equal(customHit.headers.get("x-webai-store"), "cos");

  // 2. model-prefetch registers info.oid and hits COS without downloading.
  _resetCosMemoryState();
  const prefetchCaches = createMemoryCaches();
  const prefetchScope = { caches: prefetchCaches, navigator: nav, fetch: async () => ({ ok: false, status: 404 }) };
  installCrossOriginCacheBridge(prefetchScope);
  const preRes = await prefetchModel({
    modelId: "onnx-community/showcase-model",
    files: ["onnx/model.onnx"],
    deps: {
      resolveInfo: async () => [{
        file: "onnx/model.onnx",
        url: weightUrl,
        size: weightBytes.byteLength,
        oid: digest,
      }],
      cacheOpen: () => prefetchCaches.open("transformers-cache"),
      download: async () => {
        throw new Error("prefetch must hit COS before calling resumable download");
      },
    },
  });
  assert.deepEqual(preRes.cached, ["onnx/model.onnx"]);
  assert.deepEqual(preRes.downloaded, []);

  // 3. model-cache inventory + validation + real eviction detection + clear.
  const oldSelf = globalThis.self;
  const oldCaches = globalThis.caches;
  const oldNav = globalThis.navigator;
  const oldIndexedDB = globalThis.indexedDB;
  const idbRecords = new Map();
  globalThis.self = globalThis;
  globalThis.caches = cachesA;
  Object.defineProperty(globalThis, "navigator", { configurable: true, value: nav });
  globalThis.indexedDB = {
    open: () => {
      const req = {};
      queueMicrotask(() => {
        req.result = {
          close() {},
          transaction: () => {
            const tx = {
              objectStore: () => ({
                get: (k) => {
                  const r = {};
                  queueMicrotask(() => { r.result = idbRecords.get(k) ?? null; r.onsuccess?.(); queueMicrotask(() => tx.oncomplete?.()); });
                  return r;
                },
                put: (rec) => { idbRecords.set(rec.key, rec); queueMicrotask(() => tx.oncomplete?.()); },
                delete: (k) => { idbRecords.delete(k); queueMicrotask(() => tx.oncomplete?.()); },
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
  try {
    const cacheInv = await scanCacheInventory();
    const cosInv = cacheInv.find((e) => e.url === weightUrl);
    assert.ok(cosInv);
    assert.equal(cosInv.cacheName, COS_HASH_CACHE_NAME);
    assert.equal(cosInv.bytes, weightBytes.byteLength);
    assert.equal(cosInv.store, "cos");

    // Storage inventory tags COS accurately with zero double counting.
    const storageInv = buildStorageInventory({
      records: [{ key: "k1", modelId: "onnx-community/showcase-model", files: [weightUrl] }],
      cacheEntries: [
        cosInv,
        { cacheName: "transformers-cache", url: weightUrl, bytes: weightBytes.byteLength },
      ],
      models: [{ hfId: "onnx-community/showcase-model", title: "Showcase Model", slug: "showcase-model" }],
    });
    assert.equal(storageInv.downloaded.length, 1);
    assert.equal(storageInv.downloaded[0].knownBytes, weightBytes.byteLength);
    assert.deepEqual(storageInv.downloaded[0].stores.sort(), ["cache-storage", "cos"]);

    await recordValidated({
      key: "transformers.js::onnx-community/showcase-model::q8",
      modelId: "onnx-community/showcase-model",
      runtime: "transformers.js",
      dtype: "q8",
      revision: "rev123",
    });
    const curCheck = await inspectModel({ key: "transformers.js::onnx-community/showcase-model::q8", timeoutMs: 250 });
    assert.equal(curCheck.state, "current");
    assert.equal(curCheck.record.totalBytes, weightBytes.byteLength);

    // Evict underlying COS blob -> inspectModel MUST report "partial" (honest eviction detection).
    cosStore.blobs.delete(digest);
    const evictedCheck = await inspectModel({ key: "transformers.js::onnx-community/showcase-model::q8", timeoutMs: 250 });
    assert.equal(evictedCheck.state, "partial");
    assert.deepEqual(evictedCheck.missing, [weightUrl]);

    const cleared = await clearModelCache("onnx-community/showcase-model", "transformers.js::onnx-community/showcase-model::q8");
    assert.equal(cleared, 1);
  } finally {
    if (oldSelf === undefined) delete globalThis.self;
    else globalThis.self = oldSelf;
    if (oldCaches === undefined) delete globalThis.caches;
    else globalThis.caches = oldCaches;
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: oldNav });
    if (oldIndexedDB === undefined) delete globalThis.indexedDB;
    else globalThis.indexedDB = oldIndexedDB;
  }

  // 4. MediaPipe helper returns modelAssetPath when COS absent, and modelAssetBuffer when COS active.
  const mpUrl = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";
  assert.deepEqual(await resolveMediaPipeModelAsset(mpUrl, { nav: {} }), { modelAssetPath: mpUrl });

  const mpBytes = new Uint8Array([1, 2, 3, 4, 9, 8]);
  let mpFetches = 0;
  const mpCachesA = createMemoryCaches();
  const mpCachesB = createMemoryCaches();
  const asset1 = await resolveMediaPipeModelAsset(mpUrl, {
    nav,
    cachesImpl: mpCachesA,
    fetchImpl: async () => {
      mpFetches++;
      return new Response(mpBytes, { status: 200, headers: { "Content-Type": "application/octet-stream" } });
    },
  });
  assert.deepEqual(asset1.modelAssetBuffer, mpBytes);
  assert.equal(mpFetches, 1);

  // Repeat load hits COS directly without re-fetching.
  const asset2 = await resolveMediaPipeModelAsset(mpUrl, {
    nav,
    cachesImpl: mpCachesA,
    fetchImpl: async () => { throw new Error("Must hit COS on cached MediaPipe asset"); },
  });
  assert.deepEqual(asset2.modelAssetBuffer, mpBytes);
  // Suppress unused warning on assetUrl & mpCachesB
  assert.ok(mpCachesB);
  assert.match(assetUrl("a/b", "main", "c.onnx"), /\/resolve\/main\/c\.onnx$/);
});

test("global caches.match() resolves COS binary/JSON assets and NEVER returns webai-cos-hashes-v1 metadata", async () => {
  _resetCosMemoryState();
  const cosStore = createSpecCosStore({ mode: "getFileHandle" });
  const nav = { crossOriginStorage: cosStore.cos };
  const onnxUrl = "https://huggingface.co/minishlab/potion-base-8M/resolve/main/onnx/model.onnx";
  const vocabUrl = "https://huggingface.co/onnx-community/mms-tts-aka-ONNX/resolve/main/vocab.json";
  const onnxBytes = new Uint8Array([0x08, 0x09, 0x12, 0x07, 0x70, 0x79, 0x74, 0x6f, 0x72, 0x63, 0x68]);
  const vocabJson = JSON.stringify({ a: 1, b: 2, e: 3 });
  const vocabBytes = new TextEncoder().encode(vocabJson);
  const onnxSha = sha256Hex(onnxBytes);
  const vocabSha = sha256Hex(vocabBytes);

  const cachesImpl = createMemoryCaches();
  const scope = { caches: cachesImpl, navigator: nav, fetch: async () => ({ ok: false, status: 404 }) };
  assert.equal(installCrossOriginCacheBridge(scope), true);

  // Store via bridged caches.open() -> bytes live in COS, metadata in webai-cos-hashes-v1.
  const tjsCache = await cachesImpl.open("transformers-cache");
  await tjsCache.put(
    onnxUrl,
    new Response(onnxBytes, {
      status: 200,
      headers: {
        "Content-Type": "application/octet-stream",
        "Content-Length": String(onnxBytes.byteLength),
        "x-linked-etag": `"${onnxSha}"`,
      },
    }),
  );
  await tjsCache.put(
    vocabUrl,
    new Response(vocabBytes, {
      status: 200,
      headers: { "Content-Type": "application/json", "Content-Length": String(vocabBytes.byteLength) },
    }),
  );

  // Global caches.match(url) resolves the REAL binary ONNX & vocab JSON from COS (never JSON metadata).
  const matchedOnnx = await cachesImpl.match(onnxUrl);
  assert.ok(matchedOnnx);
  assert.equal(isCosHashMetadataResponse(matchedOnnx), false);
  assert.equal(matchedOnnx.headers.get("X-WebAI-Cache"), "cross-origin-storage");
  assert.deepEqual(new Uint8Array(await matchedOnnx.arrayBuffer()), onnxBytes);

  const matchedVocab = await cachesImpl.match(vocabUrl);
  assert.ok(matchedVocab);
  assert.equal(isCosHashMetadataResponse(matchedVocab), false);
  assert.deepEqual(await matchedVocab.json(), { a: 1, b: 2, e: 3 });

  // Scoped caches.match(url, { cacheName: "transformers-cache" }) also resolves COS cleanly.
  const scopedOnnx = await cachesImpl.match(onnxUrl, { cacheName: "transformers-cache" });
  assert.ok(scopedOnnx);
  assert.deepEqual(new Uint8Array(await scopedOnnx.arrayBuffer()), onnxBytes);

  // Evict underlying COS blobs -> global caches.match() MUST return undefined (NEVER metadata JSON!).
  cosStore.blobs.delete(onnxSha);
  cosStore.blobs.delete(vocabSha);
  assert.equal(await cachesImpl.match(onnxUrl), undefined);
  assert.equal(await cachesImpl.match(vocabUrl), undefined);

  // Even if a pre-fix legacy bare-URL metadata entry exists in webai-cos-hashes-v1 AND COS is evicted,
  // global caches.match() must skip the metadata cache and either return a real cache entry or undefined.
  const legacyUrl = "https://huggingface.co/paperweight/tinyfix/resolve/main/model.onnx";
  const legacySha = "c".repeat(64);
  const rawMetaCache = await openRawCache(COS_HASH_CACHE_NAME, cachesImpl);
  await rawMetaCache.put(
    legacyUrl,
    new Response(JSON.stringify({ url: legacyUrl, sha256: legacySha, bytes: 42, store: "cos" }), {
      status: 200,
      headers: {
        "Content-Type": "application/json",
        "X-WebAI-COS-SHA256": legacySha,
        "X-WebAI-COS-Store": "cos",
      },
    }),
  );
  // 1) No other cache holds legacyUrl -> must return undefined, NEVER the metadata JSON.
  assert.equal(await cachesImpl.match(legacyUrl), undefined);
  // 2) Legacy record is still readable by readCosHashRecord / listCosHashEntries and self-heals on write.
  const legacyRec = await readCosHashRecord(legacyUrl, cachesImpl);
  assert.equal(legacyRec?.sha256, legacySha);
  assert.ok((await listCosHashEntries(cachesImpl)).some((e) => e.url === legacyUrl));
  // 3) If another real cache holds actual binary bytes for legacyUrl, global caches.match() returns the real bytes.
  const realFallbackBytes = new Uint8Array([77, 88, 99]);
  const rawFallbackCache = await openRawCache("tinyfix-cache", cachesImpl);
  await rawFallbackCache.put(legacyUrl, new Response(realFallbackBytes, { status: 200 }));
  const fallbackHit = await cachesImpl.match(legacyUrl);
  assert.ok(fallbackHit);
  assert.equal(isCosHashMetadataResponse(fallbackHit), false);
  assert.deepEqual(new Uint8Array(await fallbackHit.arrayBuffer()), realFallbackBytes);
  // 4) Writing via writeCosHashRecord self-heals by removing the legacy bare-URL key.
  await writeCosHashRecord(legacyUrl, { sha256: legacySha, bytes: 42 }, cachesImpl);
  assert.equal(cachesImpl._buckets.get(COS_HASH_CACHE_NAME).has(legacyUrl), false);
  assert.equal(cachesImpl._buckets.get(COS_HASH_CACHE_NAME).has(toCosHashCacheKey(legacyUrl)), true);
  assert.equal(fromCosHashCacheKey(toCosHashCacheKey(legacyUrl)), legacyUrl);

  // Even when COS bridge is NOT installed (e.g., COS disabled on a later visit), isolated keys mean
  // raw caches.match(url) never collides with webai-cos-hashes-v1.
  const unbridgedCaches = createMemoryCaches();
  await writeCosHashRecord(onnxUrl, { sha256: onnxSha, bytes: onnxBytes.byteLength }, unbridgedCaches);
  assert.equal(await unbridgedCaches.match(onnxUrl), undefined);
});

test("webai-runtime-models-v1 is treated as a shareable model cache (not a SW runtime cache)", async () => {
  _resetCosMemoryState();
  const cosStore = createSpecCosStore({ mode: "getFileHandle" });
  const nav = { crossOriginStorage: cosStore.cos };
  const tfliteUrl =
    "https://storage.googleapis.com/mediapipe-models/interactive_segmenter/magic_touch/float32/1/magic_touch.tflite";
  const tfliteBytes = new Uint8Array([10, 20, 30, 40, 50, 60]);

  const cachesImpl = createMemoryCaches();
  installCrossOriginCacheBridge({ caches: cachesImpl, navigator: nav, fetch: async () => ({ ok: false, status: 404 }) });

  // Bridging webai-runtime-models-v1 shares weights via COS while webai-runtime-v1 stays unbridged.
  const segCache = await cachesImpl.open("webai-runtime-models-v1");
  await segCache.put(tfliteUrl, new Response(tfliteBytes, { status: 200 }));
  assert.equal(cachesImpl._buckets.get("webai-runtime-models-v1").size, 0, "webai-runtime-models-v1 should bridge into COS");
  const segHit = await segCache.match(tfliteUrl);
  assert.equal(segHit.headers.get("X-WebAI-Cache"), "cross-origin-storage");
  assert.deepEqual(new Uint8Array(await segHit.arrayBuffer()), tfliteBytes);

  // Without COS (origin-local CacheStorage): model-cache recordValidated / inspectModel / clearModelCache
  // must recognize webai-runtime-models-v1 and ignore webai-runtime-v1.
  const localCaches = createMemoryCaches();
  const rawSeg = await localCaches.open("webai-runtime-models-v1");
  await rawSeg.put(
    tfliteUrl,
    new Response(tfliteBytes, {
      status: 200,
      headers: { "content-length": String(tfliteBytes.byteLength) },
    }),
  );
  const rawSwRuntime = await localCaches.open("webai-runtime-v1");
  await rawSwRuntime.put(
    "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs",
    new Response("wasm", { status: 200, headers: { "content-length": "4" } }),
  );

  const oldSelf = globalThis.self;
  const oldCaches = globalThis.caches;
  const oldNav = globalThis.navigator;
  const oldIndexedDB = globalThis.indexedDB;
  const idbRecords = new Map();
  globalThis.self = globalThis;
  globalThis.caches = localCaches;
  Object.defineProperty(globalThis, "navigator", { configurable: true, value: {} });
  globalThis.indexedDB = {
    open: () => {
      const req = {};
      queueMicrotask(() => {
        req.result = {
          close() {},
          transaction: () => {
            const tx = {
              objectStore: () => ({
                get: (k) => {
                  const r = {};
                  queueMicrotask(() => { r.result = idbRecords.get(k) ?? null; r.onsuccess?.(); queueMicrotask(() => tx.oncomplete?.()); });
                  return r;
                },
                put: (rec) => { idbRecords.set(rec.key, rec); queueMicrotask(() => tx.oncomplete?.()); },
                delete: (k) => { idbRecords.delete(k); queueMicrotask(() => tx.oncomplete?.()); },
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
  try {
    await recordValidated({
      key: "mediapipe::interactive_segmenter/magic_touch::fp32",
      modelId: "interactive_segmenter/magic_touch",
      runtime: "mediapipe",
      dtype: "fp32",
      revision: "gen1",
    });
    const inspected = await inspectModel({ key: "mediapipe::interactive_segmenter/magic_touch::fp32", timeoutMs: 250 });
    assert.equal(inspected.state, "current");
    assert.deepEqual(inspected.record.files, [tfliteUrl]);
    assert.deepEqual(inspected.record.cacheNames, ["webai-runtime-models-v1"]);
    assert.equal(inspected.record.totalBytes, tfliteBytes.byteLength);

    const cleared = await clearModelCache(
      "interactive_segmenter/magic_touch",
      "mediapipe::interactive_segmenter/magic_touch::fp32",
    );
    assert.equal(cleared, 1);
    assert.equal(localCaches._buckets.get("webai-runtime-models-v1").size, 0);
    assert.equal(localCaches._buckets.get("webai-runtime-v1").size, 1, "clearModelCache must leave SW webai-runtime-v1 untouched");
  } finally {
    if (oldSelf === undefined) delete globalThis.self;
    else globalThis.self = oldSelf;
    if (oldCaches === undefined) delete globalThis.caches;
    else globalThis.caches = oldCaches;
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: oldNav });
    if (oldIndexedDB === undefined) delete globalThis.indexedDB;
    else globalThis.indexedDB = oldIndexedDB;
  }
});

test("100% of model workers are wired to Cross-Origin Storage, sw.js is excluded, and show-code slices stay intact", () => {
  const nonModelWorkers = new Set([
    "showcases/ink-color/compositor-worker.js",
    "showcases/motion-mask/compositor-worker.js",
    "showcases/portrait-studio/trimap-worker.js",
    "showcases/street-blur/redactor-worker.js",
  ]);
  const sharedPattern =
    /lib\/(?:webai\.js|webllm\.js|mediapipe\.js|worker-protocol\.js|model-store\.mjs|model-prefetch\.mjs|cos-worker-bridge\.mjs)/;

  const walk = (dir, out = []) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) walk(full, out);
      else if (entry.isFile() && /worker[^/]*\.m?js$/i.test(entry.name)) out.push(full);
    }
    return out;
  };

  const workers = [...walk(join(ROOT, "models")), ...walk(join(ROOT, "showcases"))];
  assert.ok(workers.length >= 690, `expected >= 690 workers, saw ${workers.length}`);

  const uncovered = [];
  for (const abs of workers) {
    const rel = abs.slice(ROOT.length + 1);
    if (nonModelWorkers.has(rel)) continue;
    const src = readFileSync(abs, "utf8");
    if (!sharedPattern.test(src)) uncovered.push(rel);
  }
  assert.deepEqual(uncovered, [], `workers missing Cross-Origin Storage integration: ${uncovered.join(", ")}`);

  // Service worker MUST NEVER invoke navigator.crossOriginStorage (unsupported by spec + no double storage).
  const swSrc = readFileSync(join(ROOT, "sw.js"), "utf8");
  assert.doesNotMatch(swSrc, /crossOriginStorage/, "sw.js must never call navigator.crossOriginStorage");

  // Preserve showcases/index.html exact data-lines slices on shared libs.
  assert.ok(existsSync(join(ROOT, "lib/cross-origin-storage.mjs")));
  assert.ok(existsSync(join(ROOT, "lib/cos-worker-bridge.mjs")));
  const loaderTop = readFileSync(join(ROOT, "lib/model-loader.js"), "utf8").split("\n").slice(0, 85).join("\n");
  assert.doesNotMatch(loaderTop, /cross-origin-storage/);
  const protoTop = readFileSync(join(ROOT, "lib/worker-protocol.js"), "utf8").split("\n").slice(0, 90).join("\n");
  assert.doesNotMatch(protoTop, /cross-origin-storage/);
  const storeTop = readFileSync(join(ROOT, "lib/model-store.mjs"), "utf8").split("\n").slice(0, 95).join("\n");
  assert.doesNotMatch(storeTop, /cross-origin-storage/);
});
