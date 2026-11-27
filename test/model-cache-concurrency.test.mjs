import assert from "node:assert/strict";
import test from "node:test";
import {
  getRecord,
  inspectModel,
  recordValidated,
  scanCachedFiles,
  scanCacheInventory,
} from "../lib/model-cache.js";

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Drain the microtask queue completely (microtasks always drain before the event-loop check phase
// runs a setImmediate). Used with node:test's mock timers so a deadline assertion never depends on
// real-clock scheduling: this suite also runs inside the full gate, where a 2-vCPU heavy slot can
// delay a real 15 ms `setTimeout` past any wall-clock bound the test could pick.
const flushMicrotasks = async () => {
  for (let i = 0; i < 5; i++) await new Promise((resolve) => setImmediate(resolve));
};

function mockCaches({ cacheCount = 3, entriesPerCache = 6, matchDelay = () => 2, failAt = null } = {}) {
  const names = Array.from({ length: cacheCount }, (_, i) => `cache-${i}`);
  const requests = names.map((_, i) => Array.from({ length: entriesPerCache }, (_, j) => ({
    url: `https://hf.co/owner/model/file-${i}-${j}`,
  })));
  let inFlight = 0;
  let peak = 0;
  let openInFlight = 0;
  let peakOpen = 0;
  let matchesStarted = 0;
  const cacheObjects = names.map((_, i) => ({
    keys: async () => requests[i],
    match: async (request) => {
      inFlight++;
      peak = Math.max(peak, inFlight);
      matchesStarted++;
      try {
        await delay(matchDelay(request));
        if (request.url === failAt) throw new Error("mock cache match failed");
        return { headers: { get: (key) => key === "content-length" ? String(i * 100 + requests[i].indexOf(request)) : null } };
      } finally { inFlight--; }
    },
  }));
  const caches = {
    keys: async () => names,
    open: async (name) => {
      openInFlight++;
      peakOpen = Math.max(peakOpen, openInFlight);
      try { await delay(1); return cacheObjects[names.indexOf(name)]; }
      finally { openInFlight--; }
    },
  };
  return { caches, names, requests, get peak() { return peak; }, get peakOpen() { return peakOpen; }, get matchesStarted() { return matchesStarted; } };
}

async function withCacheMock(mock, fn) {
  const oldSelf = globalThis.self;
  const oldCaches = globalThis.caches;
  globalThis.self = globalThis;
  globalThis.caches = mock.caches;
  try { return await fn(); }
  finally {
    if (oldSelf === undefined) delete globalThis.self;
    else globalThis.self = oldSelf;
    if (oldCaches === undefined) delete globalThis.caches;
    else globalThis.caches = oldCaches;
  }
}

test("inventory retains cache-major order while bounding and using independent matches", async () => {
  const mock = mockCaches({ matchDelay: (request) => request.url.endsWith("-0") ? 16 : 2 });
  const entries = await withCacheMock(mock, () => scanCacheInventory());
  assert.deepEqual(entries.map((entry) => entry.url), mock.requests.flat().map((req) => req.url));
  assert.deepEqual(entries.map((entry) => entry.cacheName), mock.names.flatMap((name) => Array(6).fill(name)));
  assert.deepEqual(entries.map((entry) => entry.bytes), mock.names.flatMap((_, i) => Array.from({ length: 6 }, (_, j) => i * 100 + j)));
  assert.ok(mock.peak > 1, "independent matches should overlap; the serial baseline is red");
  assert.ok(mock.peak <= 4, "no more than four CacheStorage matches may be in flight");
  assert.equal(mock.peakOpen, 1, "cache opens remain sequential");
});

test("inventory rejects on a failed match rather than returning a partial listing", async () => {
  const mock = mockCaches({ failAt: "https://hf.co/owner/model/file-0-0" });
  await assert.rejects(withCacheMock(mock, () => scanCacheInventory()), /mock cache match failed/);
  await delay(10); // Let already-in-flight operations settle before checking no more were scheduled.
  assert.ok(mock.matchesStarted <= 4, `failure must stop new work (started ${mock.matchesStarted})`);
});

async function withValidationRecord(record, fn) {
  const oldIndexedDB = globalThis.indexedDB;
  globalThis.indexedDB = {
    open: () => {
      const request = {};
      queueMicrotask(() => {
        request.result = {
          transaction: () => {
            const tx = {
              objectStore: () => ({
                get: () => {
                  const getRequest = {};
                  queueMicrotask(() => {
                    getRequest.result = record;
                    getRequest.onsuccess?.();
                    queueMicrotask(() => tx.oncomplete?.());
                  });
                  return getRequest;
                },
              }),
            };
            return tx;
          },
        };
        request.onsuccess?.();
      });
      return request;
    },
  };
  try { return await fn(); }
  finally {
    if (oldIndexedDB === undefined) delete globalThis.indexedDB;
    else globalThis.indexedDB = oldIndexedDB;
  }
}

test("validated model retains expected URL ordering and partial state", async () => {
  const mock = mockCaches({ cacheCount: 2, entriesPerCache: 2 });
  const missing = "https://hf.co/owner/model/evicted";
  const record = { files: [mock.requests[1][1].url, missing, mock.requests[0][0].url] };
  const result = await withCacheMock(mock, () => withValidationRecord(record, () =>
    inspectModel({ key: "cached-model", timeoutMs: 75 })
  ));
  assert.equal(result.state, "partial");
  assert.deepEqual(result.missing, [missing]);
  assert.equal(result.cachedFiles, 2);
});

test("750 ms local cache timeout contract stays optimistic without increasing fan-out", async (t) => {
  // The deadline is driven on a virtual clock. The contract under test is "the WHOLE check settles at
  // its single deadline", and that is a statement about the clock, not about how quickly this VM can
  // schedule a real timer: with real timers under full-suite CPU contention the same assertion failed
  // 5/10 runs (65 ms bound, observed 75-159 ms) even though the product behaviour was correct.
  t.mock.timers.enable({ apis: ["setTimeout"] });
  // node:test still runs t.after() when an assertion fails, so the mocks below cannot leak into the
  // following tests in this file if one of the pre-deadline assertions throws: without this, a
  // regression that fails line ~147/151 left globalThis.caches/indexedDB patched and turned one real
  // failure into cascading failures in the rest of the file (reviewer P2, web-ai-showcase-9d4d).
  const savedGlobals = {
    self: globalThis.self,
    caches: globalThis.caches,
    indexedDB: globalThis.indexedDB,
  };
  t.after(() => {
    for (const [name, value] of Object.entries(savedGlobals)) {
      if (value === undefined) delete globalThis[name];
      else globalThis[name] = value;
    }
  });
  const mock = mockCaches({ cacheCount: 3, entriesPerCache: 2 });
  // Storage slower than the deadline: if the budget were per cache, three hung opens could not settle
  // after a single 750 ms tick, so the assertion below fails instead of silently passing.
  let openCalls = 0;
  mock.caches.open = async () => { openCalls++; await delay(5000); throw new Error("late storage error"); };
  const record = { files: [mock.requests[0][0].url] };
  let result;
  let settled = false;
  const pending = withCacheMock(mock, () => withValidationRecord(record, () =>
    inspectModel({ key: "cached-model" })
  )).then((value) => { settled = true; result = value; });
  await flushMicrotasks();
  assert.equal(settled, false, "a hung cache open must not settle the check before its deadline");
  t.mock.timers.tick(750); // the documented local cache-check deadline (inspectModel default)
  await flushMicrotasks();
  assert.ok(settled, "the whole cache check must settle at its single 750 ms deadline, not once per cache");
  await pending;
  assert.equal(result.state, "current");
  assert.equal(result.cachedFiles, 0);
  assert.equal(openCalls, 1, "a hung cache open must not be retried or fanned out");
});

test("cache-file scan remains cache-major and local inspect timeout stays optimistic", async () => {
  const mock = mockCaches({ cacheCount: 3, entriesPerCache: 3 });
  const urls = await withCacheMock(mock, () => scanCachedFiles("owner/model"));
  assert.deepEqual(urls, mock.requests.flat().map((req) => req.url));
  // No IndexedDB: a missing validation record remains absent without a network or CacheStorage probe.
  const result = await withCacheMock(mock, () => inspectModel({ key: "never-seen", timeoutMs: 25 }));
  assert.deepEqual(result, { state: "absent", cachedFiles: 0 });
});

test("idb closes database handles on completion, error, and abort", async () => {
  const oldIndexedDB = globalThis.indexedDB;
  let closes = 0;
  let mode = "complete";
  globalThis.indexedDB = {
    open: () => {
      const request = {};
      queueMicrotask(() => {
        request.result = {
          close: () => { closes++; },
          transaction: () => {
            const tx = {
              objectStore: () => ({
                get: () => {
                  const getRequest = {};
                  queueMicrotask(() => {
                    if (mode === "complete") {
                      getRequest.result = { key: "k" };
                      getRequest.onsuccess?.();
                      queueMicrotask(() => tx.oncomplete?.());
                    } else if (mode === "error") {
                      tx.error = new Error("tx failed");
                      tx.onerror?.();
                    } else {
                      tx.onabort?.();
                    }
                  });
                  return getRequest;
                },
              }),
            };
            return tx;
          },
        };
        request.onsuccess?.();
      });
      return request;
    },
  };
  try {
    mode = "complete";
    assert.deepEqual(await getRecord("k"), { key: "k" });
    mode = "error";
    assert.equal(await getRecord("k"), null);
    mode = "abort";
    assert.equal(await getRecord("k"), null);
    assert.equal(closes, 3, "every IDB call must close its database handle");
  } finally {
    if (oldIndexedDB === undefined) delete globalThis.indexedDB;
    else globalThis.indexedDB = oldIndexedDB;
  }
});

test("cache-scoped inspectModel opens only recorded cacheNames without calling caches.keys()", async () => {
  const urlA = "https://huggingface.co/owner/model/resolve/main/config.json";
  const urlB = "https://huggingface.co/owner/model/resolve/main/model.onnx";
  const urlMissing = "https://huggingface.co/owner/model/resolve/main/evicted.onnx";
  const opened = [];
  let keysCalled = 0;
  const mock = {
    caches: {
      keys: async () => {
        keysCalled++;
        throw new Error("caches.keys() must not be called when cacheNames are recorded");
      },
      has: async (name) => name === "transformers-cache",
      open: async (name) => {
        opened.push(name);
        const present = new Set([urlA, urlB]);
        return {
          match: async (u) => present.has(u) ? { ok: true } : undefined,
        };
      },
    },
  };
  const record = {
    files: [urlA, urlB, urlMissing],
    cacheNames: ["transformers-cache", "deleted-cache"],
  };
  const result = await withCacheMock(mock, () =>
    withValidationRecord(record, () => inspectModel({ key: "scoped-model", timeoutMs: 100 }))
  );
  assert.equal(keysCalled, 0, "scoped check must not enumerate all origin caches");
  assert.deepEqual(opened, ["transformers-cache"], "only existing recorded caches should be opened");
  assert.equal(result.state, "partial");
  assert.equal(result.cachedFiles, 2);
  assert.deepEqual(result.missing, [urlMissing]);
});

test("recordValidated persists cacheNames, totalBytes, and lastUsedAt while skipping shell/runtime caches", async () => {
  const urlA = "https://huggingface.co/owner/demo/resolve/main/config.json";
  const urlB = "https://huggingface.co/owner/demo/resolve/main/model.onnx";
  const cacheMap = new Map([
    ["webai-shell-v1", [{ url: urlA, bytes: "999" }]],
    ["webai-runtime-v1", [{ url: urlB, bytes: "888" }]],
    ["transformers-cache", [{ url: urlA, bytes: "120" }, { url: urlB, bytes: "4000" }]],
  ]);
  const mock = {
    caches: {
      keys: async () => [...cacheMap.keys()],
      open: async (name) => ({
        keys: async () => cacheMap.get(name).map((e) => ({ url: e.url })),
        match: async (req) => {
          const hit = cacheMap.get(name).find((e) => e.url === req.url);
          return hit ? { headers: { get: (k) => k === "content-length" ? hit.bytes : null } } : undefined;
        },
      }),
    },
  };
  const saved = [];
  const oldIndexedDB = globalThis.indexedDB;
  let closed = 0;
  globalThis.indexedDB = {
    open: () => {
      const request = {};
      queueMicrotask(() => {
        request.result = {
          close: () => { closed++; },
          transaction: () => {
            const tx = {
              objectStore: () => ({
                put: (rec) => {
                  saved.push(rec);
                  queueMicrotask(() => tx.oncomplete?.());
                },
              }),
            };
            return tx;
          },
        };
        request.onsuccess?.();
      });
      return request;
    },
  };
  try {
    await withCacheMock(mock, () =>
      recordValidated({
        key: "transformers.js::owner/demo::q8",
        modelId: "owner/demo",
        runtime: "transformers.js",
        dtype: "q8",
        revision: "rev123",
      })
    );
    assert.equal(saved.length, 1);
    assert.deepEqual(saved[0].files, [urlA, urlB]);
    assert.deepEqual(saved[0].cacheNames, ["transformers-cache"]);
    assert.equal(saved[0].totalBytes, 4120);
    assert.equal(typeof saved[0].lastUsedAt, "string");
    assert.equal(saved[0].validatedAt, saved[0].lastUsedAt);
    assert.equal(closed, 1);
  } finally {
    if (oldIndexedDB === undefined) delete globalThis.indexedDB;
    else globalThis.indexedDB = oldIndexedDB;
  }
});
