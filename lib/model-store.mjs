// lib/model-store.mjs — Unified OPFS Model Store + O(1)-RAM Streaming SHA-256
//
// Phase 2 of the Cache & Service Worker rearchitecture:
// - Pure FIPS 180-4 incremental streaming SHA-256 (`createSha256`) so multi-GB weights can be
//   hashed while streaming in O(1) JS heap instead of materializing a contiguous ArrayBuffer.
// - Atomic OPFS storage (`webai-models-v1/`): writes chunks to `<key>.part`, verifies optional
//   expectedSha256, commits to `<key>.bin` + `<key>.json` metadata (`url`, `bytes`, `sha256`,
//   `contentType`, `storedAt`, `lastUsedAt`), and cleans up `.part` on abort/mismatch/error.
// - Read-through migration: `fetchCachedModel()` and `createTransformersCustomCache()` check
//   OPFS first, fall back to legacy Cache Storage (`transformers-cache` / per-model caches) so
//   already-downloaded models NEVER re-download, and persist new downloads cleanly into OPFS
//   (degrading gracefully to Cache Storage when OPFS is unavailable, e.g. private browsing).
// - Inventory & eviction helpers (`listOpfsEntries`, `deleteOpfsEntries`, `clearOpfsStore`) so
//   `/storage/` inspects and manages OPFS alongside Cache Storage.

const OPFS_ROOT_DIR = "webai-models-v1";
const META_SUFFIX = ".meta.json";
const BIN_SUFFIX = ".bin";
const PART_SUFFIX = ".part";

// ── Pure Incremental Streaming SHA-256 (FIPS 180-4, O(1) RAM) ───────────────────────────────────

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

export class StreamingSha256 {
  constructor() {
    this._h = new Uint32Array([
      0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ]);
    this._buf = new Uint8Array(64);
    this._bufLen = 0;
    this._totalBytes = 0n;
    this._w = new Uint32Array(64);
    this._finalized = false;
  }

  _compress(block, offset) {
    const w = this._w;
    for (let i = 0; i < 16; i++) {
      const j = offset + i * 4;
      w[i] =
        ((block[j] << 24) | (block[j + 1] << 16) | (block[j + 2] << 8) | block[j + 3]) >>> 0;
    }
    for (let i = 16; i < 64; i++) {
      const v0 = w[i - 15];
      const s0 = ((v0 >>> 7) | (v0 << 25)) ^ ((v0 >>> 18) | (v0 << 14)) ^ (v0 >>> 3);
      const v1 = w[i - 2];
      const s1 = ((v1 >>> 17) | (v1 << 15)) ^ ((v1 >>> 19) | (v1 << 13)) ^ (v1 >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }

    const h = this._h;
    let a = h[0];
    let b = h[1];
    let c = h[2];
    let d = h[3];
    let e = h[4];
    let f = h[5];
    let g = h[6];
    let hh = h[7];

    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (hh + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      hh = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    h[0] = (h[0] + a) >>> 0;
    h[1] = (h[1] + b) >>> 0;
    h[2] = (h[2] + c) >>> 0;
    h[3] = (h[3] + d) >>> 0;
    h[4] = (h[4] + e) >>> 0;
    h[5] = (h[5] + f) >>> 0;
    h[6] = (h[6] + g) >>> 0;
    h[7] = (h[7] + hh) >>> 0;
  }

  update(input) {
    if (this._finalized) throw new Error("StreamingSha256 already finalized");
    const bytes =
      typeof input === "string"
        ? new TextEncoder().encode(input)
        : input instanceof Uint8Array
          ? input
          : new Uint8Array(input);
    const len = bytes.byteLength;
    if (len === 0) return this;

    this._totalBytes += BigInt(len);
    let pos = 0;

    if (this._bufLen > 0) {
      const take = Math.min(64 - this._bufLen, len);
      this._buf.set(bytes.subarray(0, take), this._bufLen);
      this._bufLen += take;
      pos += take;
      if (this._bufLen === 64) {
        this._compress(this._buf, 0);
        this._bufLen = 0;
      }
    }

    while (pos + 64 <= len) {
      this._compress(bytes, pos);
      pos += 64;
    }

    if (pos < len) {
      this._buf.set(bytes.subarray(pos), 0);
      this._bufLen = len - pos;
    }
    return this;
  }

  digestHex() {
    if (!this._finalized) {
      this._finalized = true;
      const bitLen = this._totalBytes * 8n;
      const pad = new Uint8Array(this._bufLen < 56 ? 64 - this._bufLen : 128 - this._bufLen);
      pad[0] = 0x80;
      const view = new DataView(pad.buffer);
      view.setUint32(pad.length - 8, Number((bitLen >> 32n) & 0xffffffffn), false);
      view.setUint32(pad.length - 4, Number(bitLen & 0xffffffffn), false);

      this._buf.set(pad.subarray(0, 64 - this._bufLen), this._bufLen);
      this._compress(this._buf, 0);
      if (pad.length > 64 - this._bufLen) {
        this._compress(pad, 64 - this._bufLen);
      }
      this._bufLen = 0;
    }

    let hex = "";
    for (let i = 0; i < 8; i++) {
      hex += this._h[i].toString(16).padStart(8, "0");
    }
    return hex;
  }
}

export function createSha256() {
  return new StreamingSha256();
}

export function sha256HexSync(input) {
  return createSha256().update(input).digestHex();
}

/** Deterministic, safe OPFS file stem for any model artifact URL/cache key. */
export function storeKeyToStem(key) {
  return `m_${sha256HexSync(String(key)).slice(0, 32)}`;
}

// ── OPFS Directory Helpers ──────────────────────────────────────────────────────────────────────

export function isOpfsSupported(nav = typeof navigator !== "undefined" ? navigator : null) {
  return Boolean(nav?.storage && typeof nav.storage.getDirectory === "function");
}

async function getStoreDir({ rootDirPromise = null, dirName = OPFS_ROOT_DIR, create = false } = {}) {
  let root;
  if (rootDirPromise) {
    root = await rootDirPromise;
  } else {
    if (!isOpfsSupported()) return null;
    root = await navigator.storage.getDirectory();
  }
  if (!root || typeof root.getDirectoryHandle !== "function") return null;
  try {
    return await root.getDirectoryHandle(dirName, { create });
  } catch {
    return null;
  }
}

async function readJsonFile(dir, name) {
  try {
    const fh = await dir.getFileHandle(name);
    const file = await fh.getFile();
    return JSON.parse(await file.text());
  } catch {
    return null;
  }
}

async function writeTextFile(dir, name, text) {
  const fh = await dir.getFileHandle(name, { create: true });
  const encoded = new TextEncoder().encode(text);
  if (typeof fh.createSyncAccessHandle === "function") {
    const sync = await fh.createSyncAccessHandle();
    try {
      sync.truncate(0);
      sync.write(encoded, { at: 0 });
      sync.flush();
    } finally {
      sync.close();
    }
    return;
  }
  const writable = await fh.createWritable();
  try {
    await writable.write(encoded);
    await writable.close();
  } catch (err) {
    try {
      await writable.abort?.();
    } catch { /* ignore */ }
    throw err;
  }
}

async function safeRemove(dir, name) {
  try {
    await dir.removeEntry(name);
  } catch { /* absent */ }
}

/**
 * Stream a ReadableStream<Uint8Array> or Uint8Array into OPFS atomically:
 *   1. Write bytes to `<stem>.part` while incrementally hashing SHA-256 in O(1) RAM.
 *   2. Verify `expectedSha256` if supplied (abort & delete `.part` on mismatch).
 *   3. Commit `.part` -> `<stem>.bin` (using fast `move()` when available, else copy) and write
 *      `<stem>.meta.json` last so incomplete entries are never considered committed.
 */
export async function writeOpfsEntry(
  cacheKey,
  streamOrBytes,
  {
    contentType = "application/octet-stream",
    expectedSha256 = null,
    totalBytes = 0,
    onProgress = null,
    fileLabel = null,
    signal = null,
    rootDirPromise = null,
    dirName = OPFS_ROOT_DIR,
  } = {},
) {
  const dir = await getStoreDir({ rootDirPromise, dirName, create: true });
  if (!dir) throw new Error("OPFS directory is unavailable in this context");

  const stem = storeKeyToStem(cacheKey);
  const partName = stem + PART_SUFFIX;
  const binName = stem + BIN_SUFFIX;
  const metaName = stem + META_SUFFIX;
  const label = fileLabel || String(cacheKey).split("/").pop() || "model";

  const hasher = createSha256();
  let received = 0;
  let lastEmit = 0;
  const partHandle = await dir.getFileHandle(partName, { create: true });

  const emit = (force = false) => {
    if (!onProgress) return;
    const now = typeof performance !== "undefined" ? performance.now() : Date.now();
    if (!force && now - lastEmit < 60) return;
    lastEmit = now;
    const denom = totalBytes || received;
    onProgress({
      status: "progress",
      file: label,
      loaded: received,
      total: denom,
      progress: denom > 0 ? Math.min(100, (received / denom) * 100) : 0,
    });
  };

  async function writeChunks(writeChunkFn) {
    if (streamOrBytes instanceof Uint8Array || streamOrBytes instanceof ArrayBuffer) {
      const bytes = streamOrBytes instanceof Uint8Array ? streamOrBytes : new Uint8Array(streamOrBytes);
      if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
      hasher.update(bytes);
      await writeChunkFn(bytes, 0);
      received = bytes.byteLength;
      emit(true);
      return;
    }

    const reader = streamOrBytes.getReader();
    try {
      for (;;) {
        if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
        const { done, value } = await reader.read();
        if (done) break;
        if (!value || value.byteLength === 0) continue;
        const chunk = value instanceof Uint8Array ? value : new Uint8Array(value);
        hasher.update(chunk);
        await writeChunkFn(chunk, received);
        received += chunk.byteLength;
        emit(false);
      }
      emit(true);
    } finally {
      try {
        reader.releaseLock();
      } catch { /* ignore */ }
    }
  }

  try {
    if (typeof partHandle.createSyncAccessHandle === "function") {
      const sync = await partHandle.createSyncAccessHandle();
      try {
        sync.truncate(0);
        await writeChunks((chunk, offset) => {
          sync.write(chunk, { at: offset });
        });
        sync.flush();
      } finally {
        sync.close();
      }
    } else if (typeof partHandle.createWritable === "function") {
      const writable = await partHandle.createWritable();
      try {
        await writeChunks((chunk) => writable.write(chunk));
        await writable.close();
      } catch (err) {
        try {
          await writable.abort?.();
        } catch { /* ignore */ }
        throw err;
      }
    } else {
      throw new Error("OPFS handle supports neither createSyncAccessHandle nor createWritable");
    }

    const digest = hasher.digestHex();
    if (expectedSha256 && digest !== String(expectedSha256).toLowerCase()) {
      throw new Error(
        `SHA-256 mismatch for ${label}: expected ${String(expectedSha256).slice(0, 12)}…, got ${digest.slice(0, 12)}…`,
      );
    }

    // Commit .part -> .bin atomically when FileSystemFileHandle.move() is available
    if (typeof partHandle.move === "function") {
      await partHandle.move(dir, binName);
    } else {
      const partFile = await partHandle.getFile();
      const binHandle = await dir.getFileHandle(binName, { create: true });
      const writable = await binHandle.createWritable();
      await partFile.stream().pipeTo(writable);
      await safeRemove(dir, partName);
    }

    const now = Date.now();
    const meta = {
      url: String(cacheKey),
      stem,
      bytes: received,
      sha256: digest,
      contentType,
      storedAt: now,
      lastUsedAt: now,
    };
    await writeTextFile(dir, metaName, JSON.stringify(meta));
    return meta;
  } catch (err) {
    await safeRemove(dir, partName);
    throw err;
  }
}

/**
 * Read a committed OPFS entry as a File + metadata, touching `lastUsedAt` asynchronously.
 */
export async function readOpfsEntry(
  cacheKey,
  { rootDirPromise = null, dirName = OPFS_ROOT_DIR, touch = true } = {},
) {
  const dir = await getStoreDir({ rootDirPromise, dirName, create: false });
  if (!dir) return null;

  const stem = storeKeyToStem(cacheKey);
  const meta = await readJsonFile(dir, stem + META_SUFFIX);
  if (!meta) return null;

  try {
    const binHandle = await dir.getFileHandle(stem + BIN_SUFFIX);
    const file = await binHandle.getFile();
    if (Number.isFinite(meta.bytes) && file.size !== meta.bytes) {
      return null; // Size mismatch — treat as incomplete/evicted
    }
    if (touch) {
      meta.lastUsedAt = Date.now();
      writeTextFile(dir, stem + META_SUFFIX, JSON.stringify(meta)).catch(() => {});
    }
    return { file, meta };
  } catch {
    return null;
  }
}

/** List every committed OPFS model entry (compatible with storage/storage-core.mjs cacheEntries). */
export async function listOpfsEntries({ rootDirPromise = null, dirName = OPFS_ROOT_DIR } = {}) {
  const dir = await getStoreDir({ rootDirPromise, dirName, create: false });
  if (!dir || typeof dir.entries !== "function") return [];
  const entries = [];
  for await (const [name] of dir.entries()) {
    if (!name.endsWith(META_SUFFIX)) continue;
    const meta = await readJsonFile(dir, name);
    if (!meta?.url) continue;
    entries.push({
      cacheName: `opfs:${dirName}`,
      store: "opfs",
      url: meta.url,
      bytes: Number.isFinite(meta.bytes) ? meta.bytes : null,
      sha256: meta.sha256 || null,
      storedAt: meta.storedAt || null,
      lastUsedAt: meta.lastUsedAt || meta.storedAt || null,
    });
  }
  return entries;
}

/** Delete specific OPFS entries by URL/cacheKey. Returns count of removed entries. */
export async function deleteOpfsEntries(
  urls,
  { rootDirPromise = null, dirName = OPFS_ROOT_DIR } = {},
) {
  const dir = await getStoreDir({ rootDirPromise, dirName, create: false });
  if (!dir) return 0;
  let removed = 0;
  for (const url of urls || []) {
    const stem = storeKeyToStem(url);
    const hadMeta = await readJsonFile(dir, stem + META_SUFFIX);
    await safeRemove(dir, stem + META_SUFFIX);
    await safeRemove(dir, stem + BIN_SUFFIX);
    await safeRemove(dir, stem + PART_SUFFIX);
    if (hadMeta) removed++;
  }
  return removed;
}

/** Delete all committed and partial files inside the OPFS model store directory. */
export async function clearOpfsStore({ rootDirPromise = null, dirName = OPFS_ROOT_DIR } = {}) {
  const dir = await getStoreDir({ rootDirPromise, dirName, create: false });
  if (!dir || typeof dir.entries !== "function") return 0;
  let removed = 0;
  const names = [];
  for await (const [name] of dir.entries()) names.push(name);
  for (const name of names) {
    await safeRemove(dir, name);
    if (name.endsWith(META_SUFFIX)) removed++;
  }
  return removed;
}

// ── Unified Model Fetcher (COS + OPFS primary + Legacy Cache Storage read-through + Fallback) ───

import {
  isCosHashMetadataResponse,
  isCrossOriginStorageSupported,
  isShareableModelUrl,
  matchNonCosMetadataCache,
  readFromCos,
  resolveUrlSha256,
  writeToCos,
} from "./cross-origin-storage.mjs";

const MAX_COS_UNKNOWN_HASH_BYTES = 64 * 1024 * 1024;
const SMALL_COS_CLONE_BYTES = 16 * 1024 * 1024;

/**
 * Fetch a model binary via Cross-Origin Storage / OPFS (with read-through migration from legacy
 * Cache Storage so existing cached models never re-download), streaming incremental SHA-256
 * verification and per-file progress compatible with <model-download-status>.
 */
export async function fetchCachedModel(
  url,
  {
    cacheKey = url,
    legacyCacheName = null,
    expectedSha256 = null,
    fileLabel = null,
    onProgress = null,
    signal = null,
    fetchImpl = typeof fetch !== "undefined" ? fetch : null,
    cachesImpl = typeof caches !== "undefined" ? caches : null,
    nav = typeof navigator !== "undefined" ? navigator : null,
    useCos = true,
    rootDirPromise = null,
    dirName = OPFS_ROOT_DIR,
  } = {},
) {
  const label = fileLabel || String(url).split("/").pop() || "model";
  const cosEnabled = useCos && isCrossOriginStorageSupported(nav) && isShareableModelUrl(url);

  // 0. Cross-Origin Storage hit (shared across origins, zero duplicate local bytes)
  if (cosEnabled) {
    const cosHit = await readFromCos(cacheKey, {
      expectedSha256,
      fetchImpl,
      cachesImpl,
      nav,
      signal,
    }).catch((err) => {
      if (err?.name === "AbortError") throw err;
      return null;
    });
    if (cosHit) {
      const bytes = new Uint8Array(await cosHit.file.arrayBuffer());
      onProgress?.({
        status: "done",
        file: label,
        loaded: bytes.byteLength,
        total: bytes.byteLength,
        progress: 100,
      });
      return {
        bytes,
        source: "cos",
        sha256: cosHit.sha256,
        contentType: cosHit.contentType,
      };
    }
  }

  // 1. Fast path: committed OPFS hit
  const opfsHit = await readOpfsEntry(cacheKey, { rootDirPromise, dirName });
  if (opfsHit) {
    const bytes = new Uint8Array(await opfsHit.file.arrayBuffer());
    onProgress?.({
      status: "done",
      file: label,
      loaded: bytes.byteLength,
      total: bytes.byteLength,
      progress: 100,
    });
    return {
      bytes,
      source: "opfs",
      sha256: opfsHit.meta.sha256,
      contentType: opfsHit.meta.contentType,
    };
  }

  // 2. Read-through migration: check legacy Cache Storage so previously cached files never re-download
  if (cachesImpl) {
    try {
      let legacy = legacyCacheName
        ? await (await cachesImpl.open(legacyCacheName)).match(cacheKey)
        : await matchNonCosMetadataCache(cacheKey, undefined, cachesImpl);
      if (legacy && isCosHashMetadataResponse(legacy)) {
        legacy = undefined;
      }
      if (legacy) {
        const bytes = new Uint8Array(await legacy.arrayBuffer());
        onProgress?.({
          status: "done",
          file: label,
          loaded: bytes.byteLength,
          total: bytes.byteLength,
          progress: 100,
        });
        return {
          bytes,
          source: "cache-storage",
          sha256: null,
          contentType: legacy.headers.get("content-type") || "application/octet-stream",
        };
      }
    } catch { /* ignore cache errors */ }
  }

  // 3. Network download: stream directly into OPFS (O(1) RAM hash + atomic commit)
  if (typeof fetchImpl !== "function") throw new Error("Fetch API is unavailable");
  onProgress?.({ status: "initiate", file: label });
  const res = await fetchImpl(url, signal ? { signal } : undefined);
  if (!res.ok) throw new Error(`Failed to fetch ${label} (HTTP ${res.status})`);
  const totalBytes = Number(res.headers.get("content-length")) || 0;
  const contentType = res.headers.get("content-type") || "application/octet-stream";

  // Prefer Cross-Origin Storage when available so downloaded weights are shared once across origins
  if (cosEnabled) {
    let resolvedSha = null;
    try {
      resolvedSha = await resolveUrlSha256(url, {
        expectedSha256,
        fetchImpl,
        cachesImpl,
        signal,
      });
    } catch (err) {
      if (err?.name === "AbortError") throw err;
      resolvedSha = null;
    }

    if (resolvedSha && res.body) {
      try {
        const saved = await writeToCos(cacheKey, res.body, {
          expectedSha256: resolvedSha,
          contentType,
          totalBytes,
          onProgress,
          fileLabel: label,
          signal,
          fetchImpl,
          cachesImpl,
          nav,
          allowNetworkHashProbe: false,
        });
        if (saved) {
          const committed = await readFromCos(cacheKey, {
            expectedSha256: saved.sha256,
            cachesImpl,
            nav,
            allowNetworkHashProbe: false,
          });
          if (committed) {
            const bytes = new Uint8Array(await committed.file.arrayBuffer());
            onProgress?.({
              status: "done",
              file: label,
              loaded: bytes.byteLength,
              total: bytes.byteLength,
              progress: 100,
            });
            return { bytes, source: "network-cos", sha256: committed.sha256, contentType };
          }
        }
      } catch (err) {
        if (err?.name === "AbortError" || /SHA-256 mismatch|DataError/.test(err?.name || err?.message || "")) {
          throw err;
        }
        if (res.bodyUsed) throw err;
      }
    } else if (!resolvedSha && totalBytes > 0 && totalBytes <= MAX_COS_UNKNOWN_HASH_BYTES && res.body) {
      const hasher = createSha256();
      const chunks = [];
      let received = 0;
      const reader = res.body.getReader();
      try {
        for (;;) {
          if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
          const { done, value } = await reader.read();
          if (done) break;
          const chunk = value instanceof Uint8Array ? value : new Uint8Array(value);
          hasher.update(chunk);
          chunks.push(chunk);
          received += chunk.byteLength;
          const denom = totalBytes || received;
          onProgress?.({
            status: "progress",
            file: label,
            loaded: received,
            total: denom,
            progress: denom > 0 ? Math.min(100, (received / denom) * 100) : 0,
          });
        }
      } finally {
        try {
          reader.releaseLock();
        } catch { /* ignore */ }
      }
      const digest = hasher.digestHex();
      const bytes = new Uint8Array(received);
      let off = 0;
      for (const c of chunks) {
        bytes.set(c, off);
        off += c.byteLength;
      }
      const saved = await writeToCos(cacheKey, bytes, {
        expectedSha256: digest,
        contentType,
        cachesImpl,
        nav,
        allowNetworkHashProbe: false,
      }).catch(() => null);
      if (saved) {
        onProgress?.({
          status: "done",
          file: label,
          loaded: received,
          total: received,
          progress: 100,
        });
        return { bytes, source: "network-cos", sha256: saved.sha256, contentType };
      }
      const canOpfsFallback = Boolean(rootDirPromise) || isOpfsSupported();
      if (canOpfsFallback) {
        try {
          await writeOpfsEntry(cacheKey, bytes, { contentType, expectedSha256: digest, totalBytes: received, fileLabel: label, signal, rootDirPromise, dirName });
          return { bytes, source: "network-opfs", sha256: digest, contentType };
        } catch { /* degrade to Cache Storage below */ }
      }
      if (cachesImpl && legacyCacheName) {
        try {
          const cache = await cachesImpl.open(legacyCacheName);
          await cache.put(cacheKey, new Response(bytes, { headers: { "content-length": String(received), "content-type": contentType } }));
        } catch { /* quota / private mode */ }
      }
      return { bytes, source: "network-fallback", sha256: digest, contentType };
    }
  }

  // Prefer OPFS atomic streaming write when available
  const canOpfs = Boolean(rootDirPromise) || isOpfsSupported();
  if (canOpfs && res.body) {
    try {
      const meta = await writeOpfsEntry(cacheKey, res.body, {
        contentType,
        expectedSha256,
        totalBytes,
        onProgress,
        fileLabel: label,
        signal,
        rootDirPromise,
        dirName,
      });
      const committed = await readOpfsEntry(cacheKey, { rootDirPromise, dirName, touch: false });
      const bytes = new Uint8Array(await committed.file.arrayBuffer());
      onProgress?.({
        status: "done",
        file: label,
        loaded: bytes.byteLength,
        total: bytes.byteLength,
        progress: 100,
      });
      return { bytes, source: "network-opfs", sha256: meta.sha256, contentType };
    } catch (err) {
      if (err?.name === "AbortError" || /SHA-256 mismatch/.test(err?.message || "")) throw err;
      // Fall through only if OPFS itself was blocked before consuming the stream; otherwise rethrow.
      if (res.bodyUsed) throw err;
    }
  }

  // Fallback path (private browsing / no OPFS): read stream with incremental SHA-256 + optional Cache Storage
  const hasher = createSha256();
  const chunks = [];
  let received = 0;
  if (res.body) {
    const reader = res.body.getReader();
    for (;;) {
      if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
      const { done, value } = await reader.read();
      if (done) break;
      const chunk = value instanceof Uint8Array ? value : new Uint8Array(value);
      hasher.update(chunk);
      chunks.push(chunk);
      received += chunk.byteLength;
      const denom = totalBytes || received;
      onProgress?.({
        status: "progress",
        file: label,
        loaded: received,
        total: denom,
        progress: denom > 0 ? Math.min(100, (received / denom) * 100) : 0,
      });
    }
  } else {
    const buf = new Uint8Array(await res.arrayBuffer());
    hasher.update(buf);
    chunks.push(buf);
    received = buf.byteLength;
  }

  const digest = hasher.digestHex();
  if (expectedSha256 && digest !== String(expectedSha256).toLowerCase()) {
    throw new Error(`SHA-256 mismatch for ${label}`);
  }
  const bytes = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) {
    bytes.set(c, off);
    off += c.byteLength;
  }
  if (cachesImpl && legacyCacheName) {
    try {
      const cache = await cachesImpl.open(legacyCacheName);
      await cache.put(
        cacheKey,
        new Response(bytes, {
          headers: { "content-length": String(received), "content-type": contentType },
        }),
      );
    } catch { /* quota / private mode */ }
  }
  onProgress?.({
    status: "done",
    file: label,
    loaded: received,
    total: received,
    progress: 100,
  });
  return { bytes, source: "network-fallback", sha256: digest, contentType };
}

/**
 * Build a Transformers.js `env.customCache` adapter backed by OPFS with automatic
 * read-through from legacy `transformers-cache` so existing users keep cached weights.
 */
export function createTransformersCustomCache({
  legacyCacheName = "transformers-cache",
  cachesImpl = typeof caches !== "undefined" ? caches : null,
  nav = typeof navigator !== "undefined" ? navigator : null,
  useCos = true,
  rootDirPromise = null,
  dirName = OPFS_ROOT_DIR,
} = {}) {
  const keyOf = (request) => (typeof request === "string" ? request : request?.url || String(request));

  return {
    async match(request) {
      const key = keyOf(request);
      if (useCos && isCrossOriginStorageSupported(nav) && isShareableModelUrl(key)) {
        const cosHit = await readFromCos(key, { cachesImpl, nav }).catch(() => null);
        if (cosHit) {
          return new Response(cosHit.file.stream(), {
            status: 200,
            headers: {
              "content-type": cosHit.contentType || "application/octet-stream",
              "content-length": String(cosHit.bytes),
              "x-webai-store": "cos",
            },
          });
        }
      }
      const opfsHit = await readOpfsEntry(key, { rootDirPromise, dirName });
      if (opfsHit) {
        return new Response(opfsHit.file.stream(), {
          status: 200,
          headers: {
            "content-type": opfsHit.meta.contentType || "application/octet-stream",
            "content-length": String(opfsHit.file.size),
            "x-webai-store": "opfs",
          },
        });
      }
      if (cachesImpl) {
        try {
          const cache = await cachesImpl.open(legacyCacheName);
          const hit = await cache.match(request);
          if (hit && !isCosHashMetadataResponse(hit)) return hit;
        } catch { /* ignore */ }
      }
      return undefined;
    },

    async put(request, response) {
      const key = keyOf(request);
      const contentType = response.headers.get("content-type") || "application/octet-stream";
      const totalBytes = Number(response.headers.get("content-length")) || 0;
      if (useCos && isCrossOriginStorageSupported(nav) && isShareableModelUrl(key) && response?.ok !== false) {
        const keepClone = totalBytes > 0 && totalBytes <= SMALL_COS_CLONE_BYTES &&
          typeof response.clone === "function";
        const fallback = keepClone ? response.clone() : null;
        try {
          const saved = await writeToCos(key, response, {
            contentType,
            totalBytes,
            cachesImpl,
            nav,
          });
          if (saved) return;
        } catch {
          if (fallback) response = fallback;
        }
        if (fallback && response !== fallback && response.bodyUsed) response = fallback;
      }
      const canOpfs = Boolean(rootDirPromise) || isOpfsSupported();
      if (canOpfs) {
        try {
          const source = response.body || new Uint8Array(await response.arrayBuffer());
          await writeOpfsEntry(key, source, {
            contentType,
            totalBytes,
            rootDirPromise,
            dirName,
          });
          return;
        } catch {
          // Degrade cleanly to legacy Cache Storage if OPFS quota/policy refuses
        }
      }
      if (cachesImpl) {
        try {
          const cache = await cachesImpl.open(legacyCacheName);
          await cache.put(request, response);
        } catch { /* ignore */ }
      }
    },
  };
}
