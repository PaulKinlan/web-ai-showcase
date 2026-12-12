// Unit tests for lib/model-store.mjs (streaming FIPS 180-4 SHA-256, atomic OPFS writes,
// read-through legacy Cache Storage migration, and Transformers.js env.customCache adapter).
// Browser-free, network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";

import {
  clearOpfsStore,
  createSha256,
  createTransformersCustomCache,
  deleteOpfsEntries,
  fetchCachedModel,
  listOpfsEntries,
  readOpfsEntry,
  sha256HexSync,
  storeKeyToStem,
  writeOpfsEntry,
} from "../lib/model-store.mjs";
import {
  clearModelCache,
  inspectModel,
  recordValidated,
  scanCachedFiles,
} from "../lib/model-cache.js";
import { COS_HASH_CACHE_NAME } from "../lib/cross-origin-storage.mjs";

const nodeSha256 = (buf) => createHash("sha256").update(buf).digest("hex");

// Minimal in-memory OPFS FileSystemDirectoryHandle mock supporting createWritable, move, getFile, entries, removeEntry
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
            if (!bytes) throw new DOMException("Not found", "NotFoundError");
            return {
              size: bytes.byteLength,
              async arrayBuffer() {
                return bytes.slice().buffer;
              },
              async text() {
                return new TextDecoder().decode(bytes);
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
                const u8 = data instanceof Uint8Array ? data : new Uint8Array(data);
                chunks.push(u8.slice());
              },
              async close() {
                const total = chunks.reduce((s, c) => s + c.byteLength, 0);
                const out = new Uint8Array(total);
                let off = 0;
                for (const c of chunks) {
                  out.set(c, off);
                  off += c.byteLength;
                }
                files.set(handle.name, out);
              },
              async abort() {
                chunks.length = 0;
              },
            };
          },
          async move(targetDir, newName) {
            const bytes = files.get(handle.name);
            files.delete(handle.name);
            files.set(newName, bytes);
            handle.name = newName;
          },
        };
        return handle;
      },
      async removeEntry(fname) {
        if (!files.has(fname)) throw new DOMException("Not found", "NotFoundError");
        files.delete(fname);
      },
      async *entries() {
        for (const [k, v] of files.entries()) yield [k, v];
      },
      _files: files,
    };
    return dir;
  }
  return makeDir("root");
}

function makeMockCaches(initial = {}) {
  const buckets = new Map();
  for (const [name, entries] of Object.entries(initial)) {
    buckets.set(name, new Map(Object.entries(entries)));
  }
  return {
    async open(name) {
      if (!buckets.has(name)) buckets.set(name, new Map());
      const map = buckets.get(name);
      return {
        async match(req) {
          const key = typeof req === "string" ? req : req.url;
          const raw = map.get(key);
          return raw ? raw.clone() : undefined;
        },
        async put(req, res) {
          const key = typeof req === "string" ? req : req.url;
          map.set(key, res.clone());
        },
      };
    },
    async match(req) {
      const key = typeof req === "string" ? req : req.url;
      for (const map of buckets.values()) {
        if (map.has(key)) return map.get(key).clone();
      }
      return undefined;
    },
  };
}

test("StreamingSha256 matches node:crypto bit-for-bit across boundary lengths and chunk splits", () => {
  const cases = [
    new Uint8Array(0),
    new TextEncoder().encode("a"),
    new TextEncoder().encode("abc"),
    new TextEncoder().encode("a".repeat(55)),
    new TextEncoder().encode("a".repeat(56)),
    new TextEncoder().encode("a".repeat(63)),
    new TextEncoder().encode("a".repeat(64)),
    new TextEncoder().encode("a".repeat(65)),
    new TextEncoder().encode("a".repeat(128)),
    new TextEncoder().encode("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
  ];
  for (const buf of cases) {
    assert.equal(sha256HexSync(buf), nodeSha256(buf), `mismatch for len=${buf.length}`);
  }

  // Multi-chunk 256 KB pseudo-random stream with irregular chunk sizes
  const big = new Uint8Array(262_144);
  for (let i = 0; i < big.length; i++) big[i] = (i * 31 + 17) & 0xff;
  const h = createSha256();
  let off = 0;
  const sizes = [1, 7, 13, 63, 64, 65, 1000, 4096, 16384];
  let si = 0;
  while (off < big.length) {
    const step = sizes[si++ % sizes.length];
    h.update(big.subarray(off, Math.min(big.length, off + step)));
    off += step;
  }
  assert.equal(h.digestHex(), nodeSha256(big));
});

test("writeOpfsEntry commits atomically, rejects SHA-256 mismatches, and cleans up .part files", async () => {
  const root = createMockOpfsRoot();
  const payload = new TextEncoder().encode("model-weights-binary-payload-12345");
  const expected = nodeSha256(payload);
  const url = "https://huggingface.co/acme/demo/resolve/main/model.onnx";

  // Mismatch must throw and leave zero committed or partial files
  await assert.rejects(
    () =>
      writeOpfsEntry(url, payload, {
        expectedSha256: "0".repeat(64),
        rootDirPromise: Promise.resolve(root),
      }),
    /SHA-256 mismatch/,
  );
  assert.equal((await listOpfsEntries({ rootDirPromise: Promise.resolve(root) })).length, 0);

  // Valid stream commits cleanly and reads back identically
  const stream = new ReadableStream({
    start(c) {
      c.enqueue(payload.subarray(0, 10));
      c.enqueue(payload.subarray(10));
      c.close();
    },
  });
  const meta = await writeOpfsEntry(url, stream, {
    expectedSha256: expected,
    totalBytes: payload.byteLength,
    rootDirPromise: Promise.resolve(root),
  });
  assert.equal(meta.sha256, expected);
  assert.equal(meta.bytes, payload.byteLength);

  const hit = await readOpfsEntry(url, { rootDirPromise: Promise.resolve(root) });
  assert.ok(hit);
  assert.deepEqual(new Uint8Array(await hit.file.arrayBuffer()), payload);

  const listed = await listOpfsEntries({ rootDirPromise: Promise.resolve(root) });
  assert.equal(listed.length, 1);
  assert.equal(listed[0].url, url);
  assert.equal(listed[0].bytes, payload.byteLength);

  assert.equal(await deleteOpfsEntries([url], { rootDirPromise: Promise.resolve(root) }), 1);
  assert.equal((await listOpfsEntries({ rootDirPromise: Promise.resolve(root) })).length, 0);
});

test("fetchCachedModel reads through legacy Cache Storage, then caches fresh fetches in OPFS", async () => {
  const root = createMockOpfsRoot();
  const legacyUrl = "https://huggingface.co/acme/legacy/resolve/main/model.onnx";
  const freshUrl = "https://huggingface.co/acme/fresh/resolve/main/model.onnx";
  const legacyBytes = new Uint8Array([1, 2, 3, 4, 5]);
  const freshBytes = new Uint8Array([9, 8, 7, 6, 5, 4]);

  const cachesImpl = makeMockCaches({
    "legacy-cache": {
      [legacyUrl]: new Response(legacyBytes, { headers: { "content-type": "application/octet-stream" } }),
    },
  });

  // 1. Legacy Cache Storage hit — zero network calls!
  let fetchCalls = 0;
  const fetchImpl = async () => {
    fetchCalls++;
    return new Response(freshBytes, {
      status: 200,
      headers: { "content-length": String(freshBytes.byteLength), "content-type": "application/octet-stream" },
    });
  };

  const r1 = await fetchCachedModel(legacyUrl, {
    legacyCacheName: "legacy-cache",
    cachesImpl,
    fetchImpl,
    rootDirPromise: Promise.resolve(root),
  });
  assert.equal(r1.source, "cache-storage");
  assert.deepEqual(r1.bytes, legacyBytes);
  assert.equal(fetchCalls, 0);

  // 2. Fresh URL fetches once and persists to OPFS
  const r2 = await fetchCachedModel(freshUrl, {
    cachesImpl,
    fetchImpl,
    rootDirPromise: Promise.resolve(root),
  });
  assert.equal(r2.source, "network-opfs");
  assert.deepEqual(r2.bytes, freshBytes);
  assert.equal(r2.sha256, nodeSha256(freshBytes));
  assert.equal(fetchCalls, 1);

  // 3. Second call serves from OPFS with zero network calls
  const r3 = await fetchCachedModel(freshUrl, {
    cachesImpl,
    fetchImpl,
    rootDirPromise: Promise.resolve(root),
  });
  assert.equal(r3.source, "opfs");
  assert.deepEqual(r3.bytes, freshBytes);
  assert.equal(fetchCalls, 1);
});

test("createTransformersCustomCache reads legacy transformers-cache and persists new puts to OPFS", async () => {
  const root = createMockOpfsRoot();
  const oldUrl = "https://huggingface.co/Xenova/old/resolve/main/tokenizer.json";
  const newUrl = "https://huggingface.co/Xenova/new/resolve/main/model.onnx";

  const cachesImpl = makeMockCaches({
    "transformers-cache": {
      [oldUrl]: new Response('{"ok":true}', { headers: { "content-type": "application/json" } }),
    },
  });

  const customCache = createTransformersCustomCache({
    cachesImpl,
    rootDirPromise: Promise.resolve(root),
  });

  // Read-through from legacy cache
  const legacyHit = await customCache.match(oldUrl);
  assert.ok(legacyHit);
  assert.equal(await legacyHit.text(), '{"ok":true}');

  // Put new artifact -> stored in OPFS -> match returns Response with x-webai-store: opfs
  await customCache.put(
    newUrl,
    new Response(new Uint8Array([42, 43, 44]), { headers: { "content-type": "application/octet-stream" } }),
  );
  const opfsHit = await customCache.match(newUrl);
  assert.ok(opfsHit);
  assert.equal(opfsHit.headers.get("x-webai-store"), "opfs");
  assert.deepEqual(new Uint8Array(await opfsHit.arrayBuffer()), new Uint8Array([42, 43, 44]));

  assert.equal(await clearOpfsStore({ rootDirPromise: Promise.resolve(root) }), 1);
});

test("fetchCachedModel never mistakes a webai-cos-hashes-v1 JSON metadata record for binary weights", async () => {
  const root = createMockOpfsRoot();
  const modelUrl = "https://huggingface.co/acme/poison-guard/resolve/main/model.onnx";
  const realBytes = new Uint8Array([0x08, 0x0a, 0x10, 0x20, 0x30]);
  const metaJson = JSON.stringify({ url: modelUrl, sha256: "a".repeat(64), bytes: 5, store: "cos" });

  // Simulate a legacy un-isolated COS metadata record sitting in webai-cos-hashes-v1 with no real cache copy.
  const buckets = new Map([
    [
      COS_HASH_CACHE_NAME,
      new Map([
        [
          modelUrl,
          new Response(metaJson, {
            status: 200,
            headers: {
              "content-type": "application/json",
              "x-webai-cos-sha256": "a".repeat(64),
              "x-webai-cos-store": "cos",
            },
          }),
        ],
      ]),
    ],
  ]);
  const cachesImpl = {
    async keys() {
      return [...buckets.keys()];
    },
    async open(name) {
      if (!buckets.has(name)) buckets.set(name, new Map());
      const map = buckets.get(name);
      return {
        async match(req) {
          const key = typeof req === "string" ? req : req.url;
          const raw = map.get(key);
          return raw ? raw.clone() : undefined;
        },
        async put(req, res) {
          const key = typeof req === "string" ? req : req.url;
          map.set(key, res.clone());
        },
      };
    },
    async match(req) {
      const key = typeof req === "string" ? req : req.url;
      for (const map of buckets.values()) {
        if (map.has(key)) return map.get(key).clone();
      }
      return undefined;
    },
  };

  let fetched = 0;
  const res = await fetchCachedModel(modelUrl, {
    useCos: false,
    cachesImpl,
    rootDirPromise: Promise.resolve(root),
    fetchImpl: async () => {
      fetched++;
      return new Response(realBytes, {
        status: 200,
        headers: { "content-length": String(realBytes.byteLength), "content-type": "application/octet-stream" },
      });
    },
  });
  assert.equal(fetched, 1, "must ignore COS metadata JSON and fetch real model weights");
  assert.equal(res.source, "network-opfs");
  assert.deepEqual(res.bytes, realBytes);
});

test("model-cache tracks OPFS-backed models across recordValidated, partial eviction detection, and clearModelCache", async () => {
  const root = createMockOpfsRoot();
  const modelId = "ihor-umanets/pixelsprite-canvas-v2";
  const key = `raw-ort::${modelId}::fp32`;
  const urlA = `https://huggingface.co/${modelId}/resolve/main/unet.onnx`;
  const urlB = `https://huggingface.co/${modelId}/resolve/main/vae.onnx`;
  const bytesA = new Uint8Array([1, 2, 3, 4, 5, 6, 7]);
  const bytesB = new Uint8Array([9, 8, 7, 6, 5]);

  await writeOpfsEntry(urlA, bytesA, { rootDirPromise: Promise.resolve(root) });
  await writeOpfsEntry(urlB, bytesB, { rootDirPromise: Promise.resolve(root) });

  const oldSelf = globalThis.self;
  const oldCaches = globalThis.caches;
  const oldNav = globalThis.navigator;
  const oldIndexedDB = globalThis.indexedDB;
  const idbRecords = new Map();
  globalThis.self = globalThis;
  globalThis.caches = {
    keys: async () => [],
    has: async () => false,
    open: async () => ({ keys: async () => [], match: async () => undefined, delete: async () => false }),
  };
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: { storage: { getDirectory: async () => root } },
  });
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
                  queueMicrotask(() => {
                    r.result = idbRecords.get(k) ?? null;
                    r.onsuccess?.();
                    queueMicrotask(() => tx.oncomplete?.());
                  });
                  return r;
                },
                put: (rec) => {
                  idbRecords.set(rec.key, rec);
                  queueMicrotask(() => tx.oncomplete?.());
                },
                delete: (k) => {
                  idbRecords.delete(k);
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

  try {
    // 1. scanCachedFiles + recordValidated discover OPFS-stored weights and sizes.
    const scanned = await scanCachedFiles(modelId);
    assert.deepEqual(scanned.sort(), [urlA, urlB].sort());

    await recordValidated({ key, modelId, runtime: "raw-ort", dtype: "fp32", revision: "rev-opfs-1" });
    const current = await inspectModel({ key, timeoutMs: 250 });
    assert.equal(current.state, "current");
    assert.equal(current.cachedFiles, 2);
    assert.deepEqual(current.record.cacheNames, ["opfs:webai-models-v1"]);
    assert.equal(current.record.totalBytes, bytesA.byteLength + bytesB.byteLength);

    // 2. Partial eviction: removing one OPFS .bin file MUST cause inspectModel to report "partial".
    const storeDir = await root.getDirectoryHandle("webai-models-v1");
    await storeDir.removeEntry(`${storeKeyToStem(urlB)}.bin`);
    const partial = await inspectModel({ key, timeoutMs: 250 });
    assert.equal(partial.state, "partial");
    assert.equal(partial.cachedFiles, 1);
    assert.deepEqual(partial.missing, [urlB]);

    // 3. Re-store urlB and verify clearModelCache deletes ALL OPFS files + validation record.
    await writeOpfsEntry(urlB, bytesB, { rootDirPromise: Promise.resolve(root) });
    assert.equal((await inspectModel({ key, timeoutMs: 250 })).state, "current");

    const removed = await clearModelCache(modelId, key);
    assert.equal(removed, 2, "clearModelCache must delete both OPFS entries");
    assert.equal((await listOpfsEntries({ rootDirPromise: Promise.resolve(root) })).length, 0);
    assert.equal(await readOpfsEntry(urlA, { rootDirPromise: Promise.resolve(root) }), null);
    assert.equal(await readOpfsEntry(urlB, { rootDirPromise: Promise.resolve(root) }), null);
    assert.equal((await inspectModel({ key, timeoutMs: 250 })).state, "absent");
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
