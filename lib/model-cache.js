// Shared model availability / cache-integrity / version layer.
//
// The rule (Paul's architecture mandate): if a valid CURRENT version of a model is already on-device
// — either exposed by a browser-native runtime or already downloaded + validated in the local cache —
// the demo initialises it AUTOMATICALLY. We only ask the user to Download (absent) or Update (a newer
// version exists than the validated cached one). We never silently re-download a large model, and we
// distinguish current / stale / partial / evicted assets, verifying integrity before "ready".
//
// How it works: Transformers.js and WebLLM store model files in Cache Storage. We scan caches for a
// model's files, and keep a per-model VALIDATION RECORD in IndexedDB (the files that were present when
// a load last succeeded, plus the HF repo revision). On revisit we compare recorded files vs what's
// still cached (eviction => missing => partial) and the recorded revision vs the live HF revision
// (differs => update available). Cache Storage entries are atomic (the browser never stores a partial
// response), so "corrupt" reduces to "some entries evicted" = partial.

import {
  COS_HASH_CACHE_NAME,
  deleteCosHashEntries,
  fromCosHashCacheKey,
  isCrossOriginStorageSupported,
  isRuntimeCacheName,
  openRawCache,
  toCosHashCacheKey,
  verifyCosEntryPresent,
} from "./cross-origin-storage.mjs";
import {
  deleteOpfsEntries,
  isOpfsSupported,
  listOpfsEntries,
  readOpfsEntry,
} from "./model-store.mjs";

const DB_NAME = "web-ai-showcase";
const STORE = "model-validations";
const revisionCache = new Map();

export class ModelCacheTimeoutError extends Error {
  constructor(operation, timeoutMs) {
    super(`${operation} did not finish within ${timeoutMs} ms`);
    this.name = "ModelCacheTimeoutError";
    this.operation = operation;
    this.timeoutMs = timeoutMs;
  }
}

/** Bound browser storage APIs that can otherwise remain pending indefinitely. */
export function settleWithin(promise, timeoutMs, operation = "Model cache check") {
  let timer;
  return Promise.race([
    Promise.resolve(promise),
    new Promise((_, reject) => {
      timer = setTimeout(() => reject(new ModelCacheTimeoutError(operation, timeoutMs)), timeoutMs);
    }),
  ]).finally(() => clearTimeout(timer));
}

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: "key" });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function isAppOrRuntimeCache(name) {
  return name === "webai-shell" || name.startsWith("webai-shell-") ||
    isRuntimeCacheName(name);
}

function matchesModelUrl(url, modelId) {
  return url === modelId || url.includes(`/${modelId}/`) ||
    url.includes(encodeURIComponent(modelId));
}

async function idb(mode, fn) {
  let db = null;
  try {
    db = await openDB();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const store = tx.objectStore(STORE);
      const out = fn(store);
      // getRecord() returns a box {_result}; unwrap it even when the value is legitimately null
      // (a missing key). Using `?? out` here wrongly returned the truthy box for null results, which
      // made inspectModel() treat a never-seen model as "current" and auto-download on first visit.
      tx.oncomplete = () =>
        resolve(out && typeof out === "object" && "_result" in out ? out._result : out);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error || new Error("IndexedDB transaction aborted"));
    });
  } catch {
    return null; // IDB unavailable (private mode etc.) — degrade to "unverified" behaviour.
  } finally {
    try {
      db?.close?.();
    } catch { /* ignore close errors */ }
  }
}

export async function getRecord(key) {
  return idb("readonly", (s) => {
    const r = s.get(key);
    const box = {};
    r.onsuccess = () => (box._result = r.result ?? null);
    return box;
  });
}

/** Every successfully validated model variant recorded for this origin. */
export async function listValidationRecords() {
  const records = await idb("readonly", (s) => {
    const r = s.getAll();
    const box = {};
    r.onsuccess = () => (box._result = r.result ?? []);
    return box;
  });
  return Array.isArray(records) ? records : [];
}

async function putRecord(rec) {
  return idb("readwrite", (s) => s.put(rec));
}

async function extractCosMeta(response) {
  let sha256 = response?.headers?.get?.("x-webai-cos-sha256") || null;
  const rawBytes = response?.headers?.get?.("x-webai-cos-bytes");
  let bytes = /^\d+$/.test(rawBytes ?? "") ? Number(rawBytes) : null;
  let storedAt = null;
  let lastUsedAt = null;
  let url = null;
  if (typeof response?.json === "function") {
    try {
      const parsed = typeof response.clone === "function"
        ? await response.clone().json()
        : await response.json();
      if (!sha256 && parsed?.sha256) sha256 = parsed.sha256;
      if (Number.isFinite(parsed?.bytes)) bytes = parsed.bytes;
      if (parsed?.storedAt) storedAt = parsed.storedAt;
      if (parsed?.lastUsedAt) lastUsedAt = parsed.lastUsedAt;
      if (typeof parsed?.url === "string" && parsed.url) url = parsed.url;
    } catch { /* ignore non-json metadata */ }
  }
  return { url, sha256, bytes, storedAt, lastUsedAt };
}

/** URLs of a model's files currently present in Cache Storage or OPFS. Slow-path/background only. */
export async function scanCachedFiles(modelId) {
  const found = [];
  const seen = new Set();
  if ("caches" in self) {
    for (const name of await caches.keys()) {
      const cache = await openRawCache(name);
      if (!cache) continue;
      for (const req of await cache.keys()) {
        const url = name === COS_HASH_CACHE_NAME ? fromCosHashCacheKey(req.url) : req.url;
        if (matchesModelUrl(url, modelId) && !seen.has(url)) {
          seen.add(url);
          found.push(url);
        }
      }
    }
  }
  if (isOpfsSupported()) {
    const opfsEntries = await listOpfsEntries().catch(() => []);
    for (const entry of opfsEntries) {
      if (matchesModelUrl(entry.url, modelId) && !seen.has(entry.url)) {
        seen.add(entry.url);
        found.push(entry.url);
      }
    }
  }
  return found;
}

/**
 * Fast path for a validated model: probe its recorded URLs against Cache Storage, COS, and OPFS.
 *
 * When `cacheNames` are recorded on the validation entry, open ONLY those 1-2 owning caches/stores
 * and check each expected URL directly (O(model files), avoiding `caches.keys()` and full origin scans).
 * Legacy validation records without `cacheNames` fall back cleanly to a single-pass origin scan.
 */
async function checkRecordedFiles(urls, timeoutMs, cacheNames) {
  const expected = [...new Set((urls ?? []).filter(Boolean))];
  const hasCaches = "caches" in self;
  const hasOpfs = isOpfsSupported();
  if (expected.length === 0 || (!hasCaches && !hasOpfs)) return { present: [], missing: expected };
  const expectedSet = new Set(expected);
  const scopedCaches = Array.isArray(cacheNames) ? [...new Set(cacheNames.filter(Boolean))] : [];
  const { present, missing } = await settleWithin(
    (async () => {
      const presentUrls = new Set();
      if (scopedCaches.length > 0) {
        for (const name of scopedCaches) {
          if (name.startsWith("opfs:")) {
            if (!hasOpfs) continue;
            const dirName = name.slice("opfs:".length) || undefined;
            for (let i = 0; i < expected.length; i++) {
              const url = expected[i];
              if (presentUrls.has(url)) continue;
              const hit = await readOpfsEntry(url, { dirName, touch: false }).catch(() => null);
              if (hit) presentUrls.add(url);
            }
            continue;
          }
          if (!hasCaches) continue;
          if (name === COS_HASH_CACHE_NAME && !isCrossOriginStorageSupported()) continue;
          if (typeof caches.has === "function" && !(await caches.has(name))) continue;
          const cache = await openRawCache(name);
          if (!cache) continue;
          for (let i = 0; i < expected.length; i++) {
            const url = expected[i];
            if (presentUrls.has(url)) continue;
            if (name === COS_HASH_CACHE_NAME) {
              const hit = (await cache.match(toCosHashCacheKey(url))) || (await cache.match(url));
              if (!hit) continue;
              const { sha256 } = await extractCosMeta(hit);
              if (sha256 && await verifyCosEntryPresent(sha256)) presentUrls.add(url);
            } else {
              const hit = await cache.match(url);
              if (hit) presentUrls.add(url);
            }
          }
        }
      } else {
        if (hasCaches) {
          for (const name of await caches.keys()) {
            if (isAppOrRuntimeCache(name)) continue;
            if (name === COS_HASH_CACHE_NAME && !isCrossOriginStorageSupported()) continue;
            const cache = await openRawCache(name);
            if (!cache) continue;
            const keys = await cache.keys();
            for (let i = 0; i < keys.length; i++) {
              const rawReq = keys[i];
              const url = name === COS_HASH_CACHE_NAME ? fromCosHashCacheKey(rawReq.url) : rawReq.url;
              if (name === COS_HASH_CACHE_NAME) {
                if (!expectedSet.has(url) || presentUrls.has(url)) continue;
                const hit = await cache.match(rawReq);
                if (!hit) continue;
                const { sha256 } = await extractCosMeta(hit);
                if (sha256 && await verifyCosEntryPresent(sha256)) presentUrls.add(url);
              } else {
                presentUrls.add(url);
              }
            }
          }
        }
        if (hasOpfs && presentUrls.size < expected.length) {
          for (let i = 0; i < expected.length; i++) {
            const url = expected[i];
            if (presentUrls.has(url)) continue;
            const hit = await readOpfsEntry(url, { touch: false }).catch(() => null);
            if (hit) presentUrls.add(url);
          }
        }
      }
      const present = expected.filter((u) => presentUrls.has(u));
      const missing = expected.filter((u) => !presentUrls.has(u));
      return { present, missing };
    })(),
    timeoutMs,
    "Recorded model file check",
  );
  return { present, missing };
}

/** Live HF repo revision (main commit sha) — the "version" signal. Null when offline/unreachable. */
export async function remoteRevision(modelId, timeoutMs = 4000) {
  if (revisionCache.has(modelId)) return revisionCache.get(modelId);
  let sha = null;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`https://huggingface.co/api/models/${modelId}`, {
      cache: "no-store",
      signal: controller.signal,
    });
    if (res.ok) sha = (await res.json()).sha ?? null;
  } catch {
    sha = null; // offline/slow: treat cached as current so offline use keeps working.
  } finally {
    clearTimeout(timer);
  }
  revisionCache.set(modelId, sha);
  return sha;
}

/**
 * Inspect on-device availability of a model using local metadata and exact cache keys only.
 * @returns {Promise<{state:'current'|'partial'|'absent', record?:object,
 *   missing?:string[], cachedFiles:number}>}
 */
export async function inspectModel({ key, timeoutMs = 750 }) {
  // LOCAL ONLY. Remote revision discovery is intentionally a separate background operation so a slow
  // network can never hold the demo on "Checking for a local copy…".
  const record = await settleWithin(getRecord(key), timeoutMs, "Local validation record check");
  if (!record) return { state: "absent", cachedFiles: 0 };

  // Older/non-cache-backed runtimes may have a successful validation record but no Cache Storage URLs.
  // Preserve their existing auto-init behaviour; the runtime itself remains the final validation.
  const expected = record.files ?? [];
  if (expected.length === 0) return { state: "current", record, cachedFiles: 0 };

  const { present, missing } = await checkRecordedFiles(
    expected,
    timeoutMs,
    record.cacheNames,
  ).catch(() => ({
    // A slow/pathological CacheStorage probe must never hold a validated model on the
    // "Checking for a local copy…" step — the validation record IS the fast signal, and the
    // runtime (transformers.js) re-validates its own cache during load, so proceeding optimistic
    // is honest: a genuinely evicted cache just shows normal download progress.
    present: [],
    missing: [],
  }));
  if (missing.length > 0) {
    return { state: "partial", record, missing, cachedFiles: present.length };
  }
  return { state: "current", record, cachedFiles: present.length };
}

/** Check for a newer remote revision after local availability has settled; never blocks local use. */
export async function checkModelUpdate({ modelId, record, timeoutMs = 4000 }) {
  if (!record?.revision) return null;
  const remote = await remoteRevision(modelId, timeoutMs);
  if (!remote || remote === record.revision) return null;
  return {
    state: "update",
    record,
    cachedRevision: record.revision,
    remoteRevision: remote,
    cachedFiles: record.files?.length ?? 0,
  };
}

/** Background scan for validation recording: files, owning cache/OPFS stores, and total known bytes. */
async function scanModelCacheDetails(modelId) {
  const hasCaches = "caches" in self;
  const hasOpfs = isOpfsSupported();
  if (!hasCaches && !hasOpfs) return { files: [], cacheNames: [], totalBytes: null };
  const files = [];
  const countedUrls = new Set();
  const cacheNames = new Set();
  let totalBytes = 0;
  let hasAnyBytes = false;
  if (hasCaches) {
    for (const name of await caches.keys()) {
      if (isAppOrRuntimeCache(name)) continue;
      const cache = await openRawCache(name);
      if (!cache) continue;
      for (const req of await cache.keys()) {
        const url = name === COS_HASH_CACHE_NAME ? fromCosHashCacheKey(req.url) : req.url;
        if (matchesModelUrl(url, modelId)) {
          const firstSight = !countedUrls.has(url);
          if (firstSight) {
            countedUrls.add(url);
            files.push(url);
          }
          cacheNames.add(name);
          if (firstSight) {
            try {
              const response = await cache.match(req);
              if (name === COS_HASH_CACHE_NAME) {
                const meta = await extractCosMeta(response);
                if (Number.isFinite(meta.bytes)) {
                  totalBytes += meta.bytes;
                  hasAnyBytes = true;
                }
              } else {
                const length = response?.headers?.get("content-length") ??
                  response?.headers?.get("x-linked-size");
                if (/^\d+$/.test(length ?? "")) {
                  totalBytes += Number(length);
                  hasAnyBytes = true;
                }
              }
            } catch { /* optional byte size detail */ }
          }
        }
      }
    }
  }
  if (hasOpfs) {
    const opfsEntries = await listOpfsEntries().catch(() => []);
    for (const entry of opfsEntries) {
      if (!matchesModelUrl(entry.url, modelId)) continue;
      const firstSight = !countedUrls.has(entry.url);
      if (firstSight) {
        countedUrls.add(entry.url);
        files.push(entry.url);
      }
      if (entry.cacheName) cacheNames.add(entry.cacheName);
      if (firstSight && Number.isFinite(entry.bytes)) {
        totalBytes += entry.bytes;
        hasAnyBytes = true;
      }
    }
  }
  return {
    files,
    cacheNames: [...cacheNames],
    totalBytes: hasAnyBytes ? totalBytes : null,
  };
}

/** Record that a model loaded successfully — capture its cached files, caches, bytes, and revision. */
export async function recordValidated({ key, modelId, runtime, dtype, revision: pinnedRevision }) {
  const [details, revision] = await Promise.all([
    scanModelCacheDetails(modelId),
    pinnedRevision ? Promise.resolve(pinnedRevision) : remoteRevision(modelId),
  ]);
  const now = new Date().toISOString();
  await putRecord({
    key,
    modelId,
    runtime,
    dtype,
    revision,
    files: details.files,
    cacheNames: details.cacheNames,
    totalBytes: details.totalBytes,
    validatedAt: now,
    lastUsedAt: now,
    fileCount: details.files.length,
  });
}

/** Cached request metadata without reading large response bodies into memory. */
export async function scanCacheInventory() {
  if (!("caches" in self)) return [];
  const entries = [];
  // A cache can hold thousands of requests. Limit simultaneous header lookups instead of launching
  // an unbounded Promise.all; keep cache opens serial and results in CacheStorage key order.
  const MATCH_CONCURRENCY = 4;
  for (const cacheName of await caches.keys()) {
    const cache = await openRawCache(cacheName);
    const requests = await cache.keys();
    const batch = new Array(requests.length);
    let next = 0;
    let failed = false;
    const worker = async () => {
      while (!failed && next < requests.length) {
        const index = next++;
        const request = requests[index];
        try {
          const response = await cache.match(request);
          if (cacheName === COS_HASH_CACHE_NAME) {
            const meta = await extractCosMeta(response);
            batch[index] = {
              cacheName,
              url: meta.url || fromCosHashCacheKey(request.url),
              bytes: meta.bytes,
              sha256: meta.sha256,
              storedAt: meta.storedAt,
              lastUsedAt: meta.lastUsedAt,
              store: "cos",
            };
          } else {
            const length = response?.headers.get("content-length") ??
              response?.headers.get("x-linked-size");
            batch[index] = {
              cacheName,
              url: request.url,
              bytes: /^\d+$/.test(length ?? "") ? Number(length) : null,
            };
          }
        } catch (error) {
          failed = true; // Let in-flight calls settle, but schedule no further CacheStorage work.
          throw error; // As before, any failed lookup rejects the whole inventory, never partial data.
        }
      }
    };
    await Promise.all(Array.from({ length: Math.min(MATCH_CONCURRENCY, requests.length) }, worker));
    for (const entry of batch) entries.push(entry);
  }
  return entries;
}

/** Delete exact cached requests, leaving app-shell and unrelated library entries untouched. */
export async function clearCachedUrls(urls) {
  if (!("caches" in self)) return 0;
  const wanted = new Set(urls);
  let removed = 0;
  for (const cacheName of await caches.keys()) {
    const cache = await openRawCache(cacheName);
    if (!cache || typeof cache.delete !== "function") continue;
    for (const request of await cache.keys()) {
      const url = cacheName === COS_HASH_CACHE_NAME ? fromCosHashCacheKey(request.url) : request.url;
      if (wanted.has(url) && await cache.delete(request)) removed++;
    }
  }
  await deleteCosHashEntries([...wanted]);
  return removed;
}

/** Delete all validation records for one model id. */
export async function clearModelRecords(modelId) {
  const records = await listValidationRecords();
  let removed = 0;
  for (const record of records) {
    if (record.modelId === modelId) {
      await idb("readwrite", (s) => s.delete(record.key));
      removed++;
    }
  }
  return removed;
}

/** Delete a model's cached files (Cache Storage, COS index, OPFS) + its validation record. */
export async function clearModelCache(modelId, key) {
  let removed = 0;
  const deletedUrls = [];
  const existingRecord = key ? await getRecord(key) : null;
  if ("caches" in self) {
    for (const name of await caches.keys()) {
      if (isAppOrRuntimeCache(name)) continue;
      const cache = await openRawCache(name);
      if (!cache || typeof cache.delete !== "function") continue;
      for (const req of await cache.keys()) {
        const url = name === COS_HASH_CACHE_NAME ? fromCosHashCacheKey(req.url) : req.url;
        if (matchesModelUrl(url, modelId)) {
          if (await cache.delete(req)) {
            removed++;
            deletedUrls.push(url);
          }
        }
      }
    }
  }
  if (isOpfsSupported()) {
    const opfsEntries = await listOpfsEntries().catch(() => []);
    const opfsTargets = new Set(
      opfsEntries.filter((entry) => matchesModelUrl(entry.url, modelId)).map((entry) => entry.url),
    );
    for (const recordedUrl of existingRecord?.files || []) {
      if (matchesModelUrl(recordedUrl, modelId)) opfsTargets.add(recordedUrl);
    }
    if (opfsTargets.size > 0) {
      const opfsList = [...opfsTargets];
      removed += await deleteOpfsEntries(opfsList).catch(() => 0);
      deletedUrls.push(...opfsList);
    }
  }
  await deleteCosHashEntries(deletedUrls);
  if (key) await idb("readwrite", (s) => s.delete(key));
  revisionCache.delete(modelId);
  return removed;
}

/** Approximate origin storage usage/quota, for the storage/cache UI. */
export async function storageEstimate(timeoutMs = 1500) {
  try {
    if (navigator.storage?.estimate) {
      return await settleWithin(
        navigator.storage.estimate(),
        timeoutMs,
        "Storage estimate",
      );
    }
  } catch { /* unavailable or slow: storage detail is optional */ }
  return null;
}
