// Browser-free tests for the third-party runtime integrity check in sw.js (bead web-ai-showcase-mtu).
//
// These drive the SHIPPED sw.js rather than a reimplementation: the source is read from disk and
// evaluated with a stubbed `self`, Cache Storage, `fetch` and crypto. The only transform applied is a
// DATA substitution - the generated RUNTIME_INTEGRITY block is replaced with a test manifest whose
// hashes are computed here, because the shipped hashes are of real jsDelivr bytes that a network-free
// test cannot reproduce. The generated data is separately checked for drift against
// runtime-integrity.json in the last test, so the substitution cannot hide a data problem.
//
// What is being pinned: verification happens on EVERY serve - a cache hit as well as a network
// response before storing - so an entry poisoned after it was stored is still caught. A response that
// does not match its pinned hash is never served and never stored.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const SW_SOURCE = readFileSync(new URL("../sw.js", import.meta.url), "utf8");
const MANIFEST = JSON.parse(readFileSync(new URL("../runtime-integrity.json", import.meta.url), "utf8"));

const ALLOWED = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5";
const UNKNOWN = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@9.9.9-not-in-manifest";
const MODEL = "https://huggingface.co/some/model.onnx";
const POISON = "export const pipeline = () => { throw new Error('POISONED'); };";
const CLEAN = "export const pipeline = () => 'clean';";

const encoder = new TextEncoder();
async function sha256(text) {
  const digest = await crypto.subtle.digest("SHA-256", encoder.encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function jsResponse(body, status = 200) {
  return new Response(body, { status, headers: { "content-type": "text/javascript" } });
}

// Load sw.js with a stubbed worker environment. Returns the captured fetch/activate listeners plus
// per-cache stores. `stored` seeds the runtime cache (`webai-runtime-v1`), `shellStored` seeds the
// active `webai-shell-*` cache, and `foreign` simulates a matching entry living in a cache this
// worker does NOT own.
async function loadWorker({
  stored = new Map(),
  shellStored = new Map(),
  extraCaches = {},
  foreign = new Map(),
  network = () => Promise.reject(new Error("unexpected network")),
} = {}) {
  const versionMatch = SW_SOURCE.match(/const SW_VERSION = "([^"]+)"/);
  assert.ok(versionMatch, "sw.js must define SW_VERSION");
  const shellCacheName = `webai-shell-${versionMatch[1]}`;
  const runtimeCacheName = "webai-runtime-v1";

  const stores = new Map([
    [runtimeCacheName, new Map(stored)],
    [shellCacheName, new Map(shellStored)],
    ...Object.entries(extraCaches).map(([k, v]) => [k, new Map(v)]),
  ]);
  const store = stores.get(runtimeCacheName);
  const shellStore = stores.get(shellCacheName);
  const listeners = new Map();
  const calls = {
    fetch: 0,
    deletes: [],
    deletedCaches: [],
    openedCaches: [],
    navigationPreloadEnabled: false,
    waitUntilCount: 0,
  };

  function makeCacheObj(name) {
    if (!stores.has(name)) stores.set(name, new Map());
    const map = stores.get(name);
    return {
      put: async (req, res) => {
        map.set(typeof req === "string" ? req : req.url, res.clone());
      },
      delete: async (req) => {
        const key = typeof req === "string" ? req : req.url;
        calls.deletes.push(key);
        return map.delete(key);
      },
      match: async (req) => {
        const hit = map.get(typeof req === "string" ? req : req.url);
        if (!hit) return undefined;
        return typeof hit.clone === "function" ? hit.clone() : hit;
      },
    };
  }

  const cachesStub = {
    open: async (name) => {
      calls.openedCaches.push(name);
      return makeCacheObj(name);
    },
    keys: async () => [...stores.keys()],
    delete: async (name) => {
      calls.deletedCaches.push(name);
      return stores.delete(name);
    },
    // Order matters: the foreign cache is consulted first, so a naive global caches.match in sw.js
    // would pick up the poisoned foreign copy instead of the clean runtime/shell copy.
    match: async (req) => {
      const key = typeof req === "string" ? req : req.url;
      const hit = foreign.get(key) ?? store.get(key) ?? shellStore.get(key);
      if (!hit) return undefined;
      return typeof hit.clone === "function" ? hit.clone() : hit;
    },
  };
  const selfStub = {
    addEventListener: (type, fn) => listeners.set(type, fn),
    skipWaiting: () => {},
    clients: { claim: () => Promise.resolve() },
    registration: {
      navigationPreload: {
        enable: async () => {
          calls.navigationPreloadEnabled = true;
        },
      },
    },
    location: { origin: "https://webai.show" },
  };
  const fetchStub = async (input) => {
    calls.fetch++;
    const url = typeof input === "string" ? input : input.url;
    return network(url);
  };

  // Data substitution only: swap the generated manifest for the test one, USING THE PRODUCTION ENTRY
  // SHAPE ({ sha256, bytes }). An earlier version of this file substituted plain hash STRINGS, which
  // let a string-versus-object comparison in sw.js pass every test while every pinned runtime returned
  // 502 in production. The schema test at the bottom pins the shape so this cannot regress.
  const start = SW_SOURCE.indexOf("// >>> runtime-integrity");
  const end = SW_SOURCE.indexOf("// <<< runtime-integrity");
  assert.ok(start !== -1 && end !== -1, "sw.js must keep its runtime-integrity marker block");
  const testManifest = {
    [ALLOWED]: { sha256: await sha256(CLEAN), bytes: encoder.encode(CLEAN).length },
    [MODEL]: { sha256: "unused", bytes: 1 },
  };
  const withTestManifest = SW_SOURCE.slice(0, start) +
    `const RUNTIME_INTEGRITY = ${JSON.stringify(testManifest)};` +
    SW_SOURCE.slice(end);

  globalThis.self = selfStub;
  globalThis.caches = cachesStub;
  globalThis.fetch = fetchStub;
  new Function(withTestManifest)();

  const onFetch = listeners.get("fetch");
  assert.ok(onFetch, "sw.js registered no fetch listener");
  const dispatch = async (url, { preloadResponse } = {}) => {
    let responded = false;
    let captured;
    const pending = [];
    onFetch({
      request: new Request(url),
      preloadResponse,
      respondWith: (p) => {
        responded = true;
        captured = p;
      },
      waitUntil: (p) => {
        calls.waitUntilCount++;
        pending.push(Promise.resolve(p));
      },
    });
    const response = responded ? await captured : undefined;
    await Promise.all(pending);
    return { responded, response };
  };
  const request = async (url, opts) => (await dispatch(url, opts)).response;
  const activate = async () => {
    const onActivate = listeners.get("activate");
    assert.ok(onActivate, "sw.js registered no activate listener");
    const pending = [];
    onActivate({ waitUntil: (p) => pending.push(Promise.resolve(p)) });
    await Promise.all(pending);
  };
  return { request, dispatch, activate, store, shellStore, stores, shellCacheName, runtimeCacheName, calls };
}

test("clean cached hit is served and the network is not touched", async () => {
  let networkTouched = false;
  const { request, calls } = await loadWorker({
    stored: new Map([[ALLOWED, jsResponse(CLEAN)]]),
    network: () => { networkTouched = true; return Promise.resolve(jsResponse(CLEAN)); },
  });
  const res = await request(ALLOWED);
  assert.equal(await res.text(), CLEAN);
  assert.equal(networkTouched, false, "a verified cache hit must not hit the network");
  assert.equal(calls.fetch, 0);
});

test("poisoned cached hit is rejected, evicted, and replaced with a clean copy", async () => {
  const { request, store, calls } = await loadWorker({
    stored: new Map([[ALLOWED, jsResponse(POISON)]]),
    network: () => Promise.resolve(jsResponse(CLEAN)),
  });
  const res = await request(ALLOWED);
  assert.equal(await res.text(), CLEAN, "poisoned bytes must never be served");
  assert.deepEqual(calls.deletes, [ALLOWED], "the poisoned cache entry must be evicted");
  // Invalidation: the cache now holds the verified copy, so a second request is served from it.
  const second = await request(ALLOWED);
  assert.equal(await second.text(), CLEAN);
  assert.equal(calls.fetch, 1, "the second request should be served from the refreshed cache");
  assert.equal(await store.get(ALLOWED).text(), CLEAN);
});

test("poisoned network response is refused and never stored", async () => {
  const { request, store, calls } = await loadWorker({
    stored: new Map(),
    network: () => Promise.resolve(jsResponse(POISON)),
  });
  const res = await request(ALLOWED);
  assert.equal(res.status, 502, "bytes that do not match the pin must not be served");
  assert.equal(store.has(ALLOWED), false, "unverified bytes must never be stored");
  assert.deepEqual(calls.deletes, []);
});

test("unknown/unpinned library url is fetched but never persisted or served from cache", async () => {
  // Seed the cache as if an earlier version of the worker had stored it; that copy must not be trusted.
  const { request, store, calls } = await loadWorker({
    stored: new Map([[UNKNOWN, jsResponse(POISON)]]),
    network: () => Promise.resolve(jsResponse(CLEAN)),
  });
  const res = await request(UNKNOWN);
  assert.equal(await res.text(), CLEAN, "an unlisted runtime must come from the network, not from cache");
  assert.equal(await store.get(UNKNOWN).text(), POISON, "the cache entry must not be overwritten or trusted");
  assert.equal(calls.fetch, 1);
});

test("offline with a verified cached copy still serves it", async () => {
  const { request } = await loadWorker({
    stored: new Map([[ALLOWED, jsResponse(CLEAN)]]),
    network: () => Promise.reject(new Error("offline")),
  });
  const res = await request(ALLOWED);
  assert.equal(await res.text(), CLEAN, "offline behaviour for allowed assets must be preserved");
});

test("offline with a poisoned cached copy fails closed instead of serving it", async () => {
  const { request, store } = await loadWorker({
    stored: new Map([[ALLOWED, jsResponse(POISON)]]),
    network: () => Promise.reject(new Error("offline")),
  });
  const res = await request(ALLOWED);
  assert.equal(res.status, 502);
  assert.equal(store.has(ALLOWED), false, "the poisoned entry must be evicted even when offline");
});

test("model host requests are not intercepted by the service worker and never stored", async () => {
  const { dispatch, store, shellStore, calls } = await loadWorker({
    stored: new Map(),
    shellStored: new Map(),
    network: () => Promise.resolve(new Response("network-model")),
  });
  for (const url of [
    MODEL,
    "https://cdn-lfs.huggingface.co/repos/a/b",
    "https://cas-bridge.xethub.hf.co/xet-bridge/abc",
    "https://us.aws.cdn.hf.co/xet-bridge-us/abc",
  ]) {
    const result = await dispatch(url);
    assert.equal(result.responded, false, `sw.js must not intercept model host ${url}`);
    assert.equal(result.response, undefined);
  }
  assert.equal(calls.fetch, 0, "unintercepted model hosts must bypass SW fetch()");
  assert.equal(store.size, 0, "model blobs must never be stored in RUNTIME_CACHE");
  assert.equal(shellStore.size, 0, "model blobs must never be stored in SHELL_CACHE");
});

test("activate enables navigation preload and purges only outdated shell caches", async () => {
  const { activate, stores, shellCacheName, runtimeCacheName, calls } = await loadWorker({
    stored: new Map([[ALLOWED, jsResponse(CLEAN)]]),
    shellStored: new Map([["https://webai.show/", new Response("<html>fresh</html>")]]),
    extraCaches: {
      "webai-shell-2025-01-01-old": new Map([["https://webai.show/", new Response("<html>old</html>")]]),
      "transformers-cache": new Map([[MODEL, new Response("weights")]]),
    },
  });
  await activate();
  assert.equal(calls.navigationPreloadEnabled, true, "activate must enable navigationPreload");
  assert.deepEqual(calls.deletedCaches, ["webai-shell-2025-01-01-old"]);
  assert.equal(stores.has(shellCacheName), true, "current SHELL_CACHE must survive activate");
  assert.equal(stores.has(runtimeCacheName), true, "webai-runtime-v1 must survive deploys");
  assert.equal(stores.has("transformers-cache"), true, "transformers-cache must never be deleted");
});

test("same-origin app shell is network-first online with shell-scoped offline fallback", async () => {
  const pageUrl = "https://webai.show/models/demo/";
  const { request, shellStore, calls } = await loadWorker({
    shellStored: new Map([[pageUrl, new Response("<html>stale</html>", { status: 200 })]]),
    foreign: new Map([[pageUrl, new Response("<html>foreign-poison</html>", { status: 200 })]]),
    network: () => Promise.resolve(new Response("<html>fresh</html>", { status: 200 })),
  });
  const onlineRes = await request(pageUrl);
  assert.equal(await onlineRes.text(), "<html>fresh</html>", "online shell must prefer network");
  assert.equal(calls.fetch, 1);
  assert.equal(calls.waitUntilCount, 1, "shell cache write must be guarded with e.waitUntil");
  assert.equal(await shellStore.get(pageUrl).text(), "<html>fresh</html>");

  // Navigation preload response is used when present instead of issuing a second fetch.
  const preloadedRes = await request(pageUrl, {
    preloadResponse: Promise.resolve(new Response("<html>preloaded</html>", { status: 200 })),
  });
  assert.equal(await preloadedRes.text(), "<html>preloaded</html>");
  assert.equal(calls.fetch, 1, "preloadResponse must avoid a duplicate fetch()");

  // Offline falls back to SHELL_CACHE (and never to foreign caches).
  const offline = await loadWorker({
    shellStored: new Map([[pageUrl, new Response("<html>cached-shell</html>", { status: 200 })]]),
    foreign: new Map([[pageUrl, new Response("<html>foreign</html>", { status: 200 })]]),
    network: () => Promise.reject(new Error("offline")),
  });
  const offlineRes = await offline.request(pageUrl);
  assert.equal(await offlineRes.text(), "<html>cached-shell</html>");
});

test("verifiedLibraryResponse avoids .clone() on both cache hits and network hits", async () => {
  const cleanBytes = encoder.encode(CLEAN);
  let clones = 0;
  const noCloneResponse = () => ({
    type: "cors",
    status: 200,
    statusText: "OK",
    ok: true,
    headers: new Headers({ "content-type": "text/javascript" }),
    clone() {
      clones++;
      throw new Error("verifiedLibraryResponse must not call .clone()");
    },
    async arrayBuffer() {
      return cleanBytes.buffer.slice(cleanBytes.byteOffset, cleanBytes.byteOffset + cleanBytes.byteLength);
    },
  });

  // Network hit: verify single arrayBuffer() read without .clone().
  const net = await loadWorker({
    stored: new Map(),
    network: () => Promise.resolve(noCloneResponse()),
  });
  const r1 = await net.request(ALLOWED);
  assert.equal(await r1.text(), CLEAN);
  assert.equal(clones, 0, "network path must not call .clone()");
  assert.equal(net.calls.waitUntilCount, 1, "runtime cache write must use e.waitUntil");
  assert.ok(net.calls.openedCaches.includes("webai-runtime-v1"), "must use RUNTIME_CACHE");

  // Cache hit: verify single arrayBuffer() read without .clone().
  const hit = await loadWorker({
    stored: new Map([[ALLOWED, {
      ...noCloneResponse(),
      // Only the test harness's mock cache.match calls clone() when handing out a response;
      // simulate a fresh Response returned by CacheStorage whose .clone() throws if sw.js calls it.
      clone() {
        return noCloneResponse();
      },
    }]]),
    network: () => Promise.reject(new Error("should not hit network")),
  });
  const r2 = await hit.request(ALLOWED);
  assert.equal(await r2.text(), CLEAN);
  assert.equal(clones, 0, "cache hit path must not call .clone()");
});

test("verifiedLibraryResponse strips Content-Encoding and sets decoded Content-Length on network and cache hits", async () => {
  const decodedBytes = encoder.encode(CLEAN);
  const compressedLen = String(Math.max(1, decodedBytes.byteLength - 10));
  const encodedResponse = () =>
    new Response(CLEAN, {
      status: 200,
      headers: {
        "content-type": "text/javascript",
        "content-encoding": "br",
        "content-length": compressedLen,
      },
    });

  // Network path: jsDelivr sends Content-Encoding: br + compressed Content-Length while arrayBuffer()
  // yields decoded bytes. Both the served response and stored RUNTIME_CACHE entry must strip
  // content-encoding and report the decoded byte length.
  const net = await loadWorker({
    stored: new Map(),
    network: () => Promise.resolve(encodedResponse()),
  });
  const served = await net.request(ALLOWED);
  assert.equal(await served.text(), CLEAN);
  assert.equal(served.headers.get("content-encoding"), null, "served response must omit content-encoding");
  assert.equal(served.headers.get("content-length"), String(decodedBytes.byteLength));
  assert.equal(served.headers.get("content-type"), "text/javascript");

  const cachedEntry = net.store.get(ALLOWED);
  assert.ok(cachedEntry, "verified entry must be persisted in webai-runtime-v1");
  assert.equal(cachedEntry.headers.get("content-encoding"), null, "cached entry must omit content-encoding");
  assert.equal(cachedEntry.headers.get("content-length"), String(decodedBytes.byteLength));

  // Legacy cache-hit path: even if an older cache entry still carried Content-Encoding: br,
  // serving from cache must also strip it and set decoded Content-Length.
  const legacyHit = await loadWorker({
    stored: new Map([[ALLOWED, encodedResponse()]]),
    network: () => Promise.reject(new Error("should not touch network")),
  });
  const servedCached = await legacyHit.request(ALLOWED);
  assert.equal(await servedCached.text(), CLEAN);
  assert.equal(servedCached.headers.get("content-encoding"), null, "cache hit must omit content-encoding");
  assert.equal(servedCached.headers.get("content-length"), String(decodedBytes.byteLength));
});

test("same-origin 206 Partial Content responses are returned without attempting SHELL_CACHE.put()", async () => {
  const audioUrl = "https://webai.show/models/demo/sample.wav";
  const { request, shellStore, calls } = await loadWorker({
    shellStored: new Map(),
    network: () =>
      Promise.resolve(
        new Response("RIFF", {
          status: 206,
          headers: { "content-type": "audio/wav", "content-range": "bytes 0-3/100" },
        }),
      ),
  });
  const res = await request(audioUrl);
  assert.equal(res.status, 206);
  assert.equal(await res.text(), "RIFF");
  assert.equal(shellStore.has(audioUrl), false, "206 responses must not be written to SHELL_CACHE");
  assert.equal(calls.waitUntilCount, 0);
});

// The cache-scoping fix, made discriminating: a poisoned copy in a cache this worker does not own must
// not shadow the clean copy it does own. A caches.match() lookup would read the foreign poison, fail
// verification, evict the GOOD shell entry, and - offline - return 502 even though a verified copy was
// available. Verified to fail when the lookup is reverted to caches.match().
test("a poisoned entry in a foreign cache does not shadow the clean copy in the shell cache", async () => {
  const { request, store } = await loadWorker({
    stored: new Map([[ALLOWED, jsResponse(CLEAN)]]),
    foreign: new Map([[ALLOWED, jsResponse(POISON)]]),
    network: () => Promise.reject(new Error("offline")),
  });
  const res = await request(ALLOWED);
  assert.equal(res.status, 200, "offline, a verified shell copy must still be served");
  assert.equal(await res.text(), CLEAN, "the foreign poisoned copy must not be served");
  assert.equal(await store.get(ALLOWED).text(), CLEAN, "the clean shell entry must not be evicted");
});

// The hole a reviewer found in the previous revision, pinned as a test. MediaPipe loads its runtime glue
// with importScripts(), which the Fetch spec defines as a no-cors request; the response is opaque, so it
// has status 0 and ok false. The old code tested `!res.ok` BEFORE any readability check and returned the
// response early, handing the script to the worker with no hash check at all. An opaque response must
// now fail closed, because its bytes cannot be proven.
test("an opaque response is never served for a pinned url", async () => {
  const { request, store } = await loadWorker({
    stored: new Map(),
    network: () =>
      Promise.resolve({
        type: "opaque",
        status: 0,
        ok: false,
        clone() { return this; },
        arrayBuffer() { return Promise.reject(new TypeError("The response is opaque")); },
      }),
  });
  const res = await request(ALLOWED);
  assert.equal(res.status, 502, "unverifiable bytes must not be handed to the page");
  assert.equal(store.has(ALLOWED), false, "an opaque response must never be stored");
});

// A cached opaque/corrupt entry cannot be read, so hashing it throws. That must not escape the fetch
// handler as an unhandled rejection; it is unverified and so it is evicted and the run fails closed.
test("an unreadable cached entry fails closed instead of throwing", async () => {
  const { request, store } = await loadWorker({
    stored: new Map([[ALLOWED, {
      type: "opaque",
      status: 0,
      ok: false,
      clone() { return this; },
      arrayBuffer() { return Promise.reject(new TypeError("The response is opaque")); },
    }]]),
    network: () => Promise.reject(new Error("offline")),
  });
  const res = await request(ALLOWED);
  assert.equal(res.status, 502);
  assert.equal(store.has(ALLOWED), false, "the unreadable entry must be evicted");
});

// Query-string normalisation has to apply to the CACHE KEY too, or a verified asset stored under the
// bare URL is missed by the next request that carries a query string - duplicated in cache and
// unavailable offline. This failed before the cache key was normalised.
test("a queried request reuses the verified entry stored under the bare url", async () => {
  let networkCalls = 0;
  const { request } = await loadWorker({
    stored: new Map(),
    network: () => { networkCalls++; return Promise.resolve(jsResponse(CLEAN)); },
  });
  const first = await request(ALLOWED);
  assert.equal(await first.text(), CLEAN);
  assert.equal(networkCalls, 1);

  // Same asset, query string appended, network now unavailable: the verified copy must be reused.
  const offline = await loadWorker({
    stored: new Map([[ALLOWED, jsResponse(CLEAN)]]),
    network: () => Promise.reject(new Error("offline")),
  });
  const second = await offline.request(`${ALLOWED}?ts=1`);
  assert.equal(second.status, 200, "a queried request must reuse the verified cache entry");
  assert.equal(await second.text(), CLEAN);
});

test("the manifest embedded in sw.js matches runtime-integrity.json", () => {
  const start = SW_SOURCE.indexOf("// >>> runtime-integrity");
  const end = SW_SOURCE.indexOf("// <<< runtime-integrity");
  const block = SW_SOURCE.slice(start, end);
  const json = block.slice(block.indexOf("{"), block.lastIndexOf("}") + 1);
  assert.deepEqual(JSON.parse(json), MANIFEST.urls, "regenerate with scripts/runtime-integrity.mjs");

  // A reviewer defeated an earlier revision by placing an executable line inside the generated block:
  // the range-based exemption skipped it and the JSON compare above ignored it. The block must therefore
  // contain the generated manifest and NOTHING else.
  // `block` spans the markers, so the ONLY lines that may lie outside the manifest JSON are the two
  // marker comments themselves. Anything else is executable code smuggled into the generated block.
  const trimLines = (s) => s.split("\n").map((l) => l.trim()).filter(Boolean);
  const beforeJson = trimLines(block.slice(0, block.indexOf("const RUNTIME_INTEGRITY")));
  assert.equal(beforeJson.length, 1, "only the start marker may precede the manifest inside the block");
  assert.match(beforeJson[0], /^\/\/ >>> runtime-integrity/, "the line before the manifest must be the start marker");
  const afterJson = trimLines(block.slice(block.lastIndexOf("};") + 2));
  const strayAfter = afterJson.filter((l) => !/^\/\/ <<< runtime-integrity/.test(l));
  assert.deepEqual(strayAfter, [], "only the end marker may follow the manifest inside the block");
});

// This is the test that would have caught the string-versus-object defect: sw.js reads
// `entry.sha256`, so a manifest of plain strings is not merely untidy, it makes every comparison false
// and 502s every pinned runtime. Schema, not values, is what is pinned here.
test("every manifest entry is an object with a string sha256, a byte count and an explicit policy", () => {
  const urls = Object.keys(MANIFEST.urls);
  assert.ok(urls.length > 0, "the manifest must not be empty");
  for (const url of urls) {
    const entry = MANIFEST.urls[url];
    assert.equal(typeof entry, "object", `${url} must map to an object, not a bare hash string`);
    assert.equal(typeof entry.sha256, "string", `${url}.sha256 must be a string`);
    assert.match(entry.sha256, /^[0-9a-f]{64}$/, `${url}.sha256 must be a lowercase sha256 hex digest`);
    assert.equal(typeof entry.bytes, "number", `${url}.bytes must be a number`);
    // Policy is per URL so the cache decision is reviewable per asset rather than implied by the code
    // path. Membership is the policy: anything absent is pass-through and never persisted.
    assert.equal(entry.policy, "verify-then-cache", `${url}.policy must state the caching decision`);
    // Pinned URLs must be immutable and query-free: a query string or a mutable URL means the bytes can
    // change under the hash, which would fail closed rather than protect anything.
    assert.equal(url.includes("?"), false, `${url} must not carry a query string`);
    assert.equal(url.startsWith("https://cdn.jsdelivr.net/npm/"), true, `${url} must be a pinned cdn URL`);
    assert.match(url, /@[0-9]+\.[0-9]+\.[0-9]+/, `${url} must be version-pinned`);
  }
});

// Guards the key-normalisation fix: a request carrying a query string must still be verified rather
// than falling to the unverified unpinned path, because an exact-key lookup would have missed it.
test("a library url with a query string is still verified rather than treated as unpinned", async () => {
  let networkCalls = 0;
  const { request, calls } = await loadWorker({
    stored: new Map(),
    network: () => { networkCalls++; return Promise.resolve(jsResponse(POISON)); },
  });
  const res = await request(`${ALLOWED}?cachebust=1`);
  assert.equal(res.status, 502, "a queried pinned url must not escape verification");
  assert.equal(networkCalls, 1);
  assert.equal(calls.fetch, 1);
});

// Drift guard: every allowlisted @huggingface/transformers version (shared + local overrides)
// must be hashed in runtime-integrity.json so new override versions never silently fall back
// to unverified, uncached pass-through in sw.js.
test("every allowlisted @huggingface/transformers version (shared + allowedLocalOverrides) is hashed in runtime-integrity.json", () => {
  const allowlist = JSON.parse(
    readFileSync(new URL("../scripts/runtime-pin-allowlist.json", import.meta.url), "utf8"),
  );
  const versions = [
    allowlist.transformers.shared,
    ...(allowlist.transformers.allowedLocalOverrides || []).map((entry) => entry.version),
  ];
  assert.ok(versions.length >= 2, "expected shared + override versions in runtime-pin-allowlist.json");
  for (const version of versions) {
    const url = `https://cdn.jsdelivr.net/npm/@huggingface/transformers@${version}`;
    const entry = MANIFEST.urls[url];
    assert.ok(
      entry && typeof entry.sha256 === "string" && /^[0-9a-f]{64}$/.test(entry.sha256),
      `allowlisted @huggingface/transformers@${version} is missing from runtime-integrity.json — add it to scripts/runtime-integrity.mjs and regenerate`,
    );
    assert.equal(entry.policy, "verify-then-cache");
  }
});
