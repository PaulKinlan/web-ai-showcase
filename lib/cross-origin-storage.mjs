// Shared WICG Cross-Origin Storage (navigator.crossOriginStorage) helper and transparent
// CacheStorage bridge. Enables sharing verified model weights across origins (including *.webai.show
// standalone apps and any other origin using matching Hugging Face / MediaPipe / MLC assets) with
// zero duplicate local storage when active and zero behavior changes when absent.
//
// Spec reference: https://developer.chrome.com/blog/introducing-cross-origin-storage
// - Primary API: navigator.crossOriginStorage.getFileHandle({ algorithm: "SHA-256", value }, opts?)
// - Deprecated fallback: requestFileHandle(...) when getFileHandle is absent
// - Write grants: { create: true, origins: "*" } so same-site subdomains and PHL origins share entries
// - Note: Service Workers do NOT expose navigator.crossOriginStorage per spec; never call from sw.js.

import { assertTrustedHFResponse, UntrustedHFRedirectError } from "./model-redirect.mjs";

export const COS_HASH_CACHE_NAME = "webai-cos-hashes-v1";
export const COS_HASH_KEY_PREFIX = "https://webai-cos-index.invalid/v1?url=";

const RAW_CACHE_OPEN_SYM = Symbol.for("webai.cosRawCacheOpen");
const RAW_CACHE_MATCH_SYM = Symbol.for("webai.cosRawCacheMatch");
const BRIDGE_INSTALLED_SYM = Symbol.for("webai.cosCacheBridgeInstalled");

const MAX_UNKNOWN_HASH_BUFFER_BYTES = 64 * 1024 * 1024;
const SMALL_CLONE_FALLBACK_BYTES = 16 * 1024 * 1024;

const SHAREABLE_STATIC_HOSTS = new Set([
  "cdn-lfs.huggingface.co",
  "cdn-lfs-us-1.huggingface.co",
  "cdn-lfs-eu-1.huggingface.co",
]);

// Tiny HF files that live directly in Git (never Git LFS pointers), so probing /raw/ with Range on
// a cold cache miss would always miss and add unnecessary round-trips. Note: tokenizer.json is
// deliberately excluded because large LLM tokenizers (>10 MB) are commonly stored in Git LFS.
const NON_LFS_METADATA_BASENAMES = new Set([
  "config.json",
  "generation_config.json",
  "preprocessor_config.json",
  "tokenizer_config.json",
  "special_tokens_map.json",
  "added_tokens.json",
  "adapter_config.json",
  "quantize_config.json",
  "chat_template.json",
  "vocab.txt",
  "merges.txt",
]);

const knownSha256ByUrl = new Map();
const nonLfsUrls = new Set();
const inflightSha256 = new Map();

/** Test/reset hook for in-memory URL -> SHA-256 resolution caches. */
export function _resetCosMemoryState() {
  knownSha256ByUrl.clear();
  nonLfsUrls.clear();
  inflightSha256.clear();
}

/** True when navigator.crossOriginStorage exposes getFileHandle (or deprecated requestFileHandle). */
export function isCrossOriginStorageSupported(nav = globalThis.navigator) {
  const cos = nav?.crossOriginStorage;
  return Boolean(
    cos &&
      (typeof cos.getFileHandle === "function" || typeof cos.requestFileHandle === "function"),
  );
}

/** Inspect whether Cross-Origin Storage is supported and which handle method is exposed. */
export function getCrossOriginStorageStatus(nav = globalThis.navigator) {
  const cos = nav?.crossOriginStorage;
  if (!cos) return { supported: false, method: null };
  if (typeof cos.getFileHandle === "function") return { supported: true, method: "getFileHandle" };
  if (typeof cos.requestFileHandle === "function") {
    return { supported: true, method: "requestFileHandle" };
  }
  return { supported: false, method: null };
}

/** Validate and normalize a 64-character hexadecimal SHA-256 digest; returns null if invalid. */
export function normalizeSha256(hex) {
  if (typeof hex !== "string") return null;
  const trimmed = hex.trim().replace(/^"|"$/g, "");
  return /^[0-9a-f]{64}$/i.test(trimmed) ? trimmed.toLowerCase() : null;
}

/** Seed an already-known SHA-256 for an asset URL (e.g. from HF paths-info metadata). */
export function registerKnownSha256(url, sha256) {
  const normalized = normalizeSha256(sha256);
  if (url && normalized) {
    knownSha256ByUrl.set(String(url), normalized);
    nonLfsUrls.delete(String(url));
  }
  return normalized;
}

/**
 * Request a Cross-Origin Storage file handle by SHA-256 digest.
 * Prefers spec `getFileHandle()`, falling back to `requestFileHandle()` only if absent.
 */
export async function getCosHandle(sha256, options = undefined, nav = globalThis.navigator) {
  const normalized = normalizeSha256(sha256);
  if (!normalized) {
    throw new TypeError("Invalid SHA-256 hash: expected 64 hexadecimal characters");
  }
  const cos = nav?.crossOriginStorage;
  if (!cos) throw new Error("Cross-Origin Storage is not available");
  const descriptor = { algorithm: "SHA-256", value: normalized };
  if (typeof cos.getFileHandle === "function") {
    return options === undefined ? cos.getFileHandle(descriptor) : cos.getFileHandle(descriptor, options);
  }
  if (typeof cos.requestFileHandle === "function") {
    return options === undefined
      ? cos.requestFileHandle(descriptor)
      : cos.requestFileHandle(descriptor, options);
  }
  throw new Error("Cross-Origin Storage is not available");
}

/** Open raw Cache Storage bypassing the Cross-Origin Storage bridge (avoids recursion). */
export function openRawCache(
  cacheName,
  cachesImpl = typeof caches !== "undefined" ? caches : null,
) {
  if (!cachesImpl) return Promise.resolve(null);
  const rawOpen = cachesImpl[RAW_CACHE_OPEN_SYM] || cachesImpl.open;
  if (typeof rawOpen !== "function") return Promise.resolve(null);
  return rawOpen.call(cachesImpl, cacheName);
}

/** Encode an asset URL into an isolated `webai-cos-hashes-v1` key so raw `caches.match(url)` never collides. */
export function toCosHashCacheKey(url) {
  return `${COS_HASH_KEY_PREFIX}${encodeURIComponent(String(url))}`;
}

/** Decode an isolated `webai-cos-hashes-v1` key back to the asset URL (backwards-compatible with legacy raw keys). */
export function fromCosHashCacheKey(keyUrl) {
  const raw = String(keyUrl || "");
  if (!raw.startsWith(COS_HASH_KEY_PREFIX)) return raw;
  try {
    return decodeURIComponent(raw.slice(COS_HASH_KEY_PREFIX.length));
  } catch {
    return raw;
  }
}

/** True when a Response is a JSON metadata entry from `webai-cos-hashes-v1`, not a model asset. */
export function isCosHashMetadataResponse(response) {
  return Boolean(response?.headers?.get?.("x-webai-cos-store") === "cos");
}

/** True for Service Worker verified-runtime caches (`webai-runtime-v1`, etc.), excluding model caches like `webai-runtime-models-v1`. */
export function isRuntimeCacheName(cacheName) {
  const name = String(cacheName || "");
  return (
    name === "webai-runtime" ||
    (name.startsWith("webai-runtime-") &&
      name !== "webai-runtime-models" &&
      !name.startsWith("webai-runtime-models-"))
  );
}

/** Cache names excluded from COS interception (shell assets, verified runtimes, COS metadata). */
export function isShareableModelCacheName(cacheName) {
  const name = String(cacheName || "");
  if (!name) return false;
  if (
    name === "webai-shell" ||
    name.startsWith("webai-shell-") ||
    isRuntimeCacheName(name) ||
    name === COS_HASH_CACHE_NAME
  ) {
    return false;
  }
  return true;
}

/** Restrict COS interception to verified HTTPS model/weight hosts and extensions. */
export function isShareableModelUrl(url) {
  if (typeof url !== "string" || !url) return false;
  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    return false;
  }
  if (parsed.protocol !== "https:") return false;
  const host = parsed.hostname.toLowerCase();
  const path = parsed.pathname;

  if (host === "huggingface.co") {
    return !path.startsWith("/api/") && /\/resolve\//.test(path);
  }
  if (SHAREABLE_STATIC_HOSTS.has(host) || /\.hf\.co$/i.test(host)) {
    return true;
  }
  if (host === "storage.googleapis.com") {
    return path.startsWith("/mediapipe-models/");
  }
  if (host === "cdn.jsdelivr.net") {
    return /\.(onnx|bin|tflite|task|safetensors|json|txt|model|spm|tiktoken|msgpack|gz)$/i.test(
      path,
    );
  }
  if (host === "raw.githubusercontent.com") {
    return path.startsWith("/mlc-ai/");
  }
  return false;
}

/** Convert a Hugging Face `/resolve/<rev>/<path>` URL to `/raw/<rev>/<path>` for LFS pointer reads. */
export function toHuggingFaceRawUrl(url) {
  if (typeof url !== "string" || !url) return null;
  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    return null;
  }
  if (parsed.protocol !== "https:" || parsed.hostname.toLowerCase() !== "huggingface.co") {
    return null;
  }
  const match = parsed.pathname.match(/^\/(?:models\/)?([^/]+\/[^/]+)\/resolve\/([^/]+)\/(.+)$/);
  if (!match) return null;
  const [, repo, rev, filePath] = match;
  return `https://huggingface.co/${repo}/raw/${rev}/${filePath}`;
}

/** Parse a Git LFS pointer body (`oid sha256:<64-hex>`) and return normalized SHA-256 or null. */
export function parseGitLfsPointerSha256(text) {
  if (typeof text !== "string" || !text.includes("https://git-lfs.github.com/spec/v1")) {
    return null;
  }
  const match = text.match(/(?:^|\r?\n)oid\s+sha256:([0-9a-f]{64})(?:\r?\n|$)/i);
  return match ? match[1].toLowerCase() : null;
}

function shouldProbeNetworkLfsHash(url) {
  if (nonLfsUrls.has(url)) return false;
  const rawUrl = toHuggingFaceRawUrl(url);
  if (!rawUrl) return false;
  try {
    const pathname = new URL(url).pathname;
    const base = pathname.slice(pathname.lastIndexOf("/") + 1).toLowerCase();
    if (NON_LFS_METADATA_BASENAMES.has(base) || base.endsWith(".txt")) return false;
  } catch {
    return false;
  }
  return true;
}

function extractHeaderSha256(response) {
  if (!response?.headers) return null;
  return (
    normalizeSha256(response.headers.get?.("x-linked-etag")) ||
    normalizeSha256(response.headers.get?.("x-webai-cos-sha256")) ||
    null
  );
}

/** Read a single URL's COS index entry from `webai-cos-hashes-v1`. */
export async function readCosHashRecord(
  url,
  cachesImpl = typeof caches !== "undefined" ? caches : null,
) {
  if (!url || !cachesImpl) return null;
  const assetUrl = fromCosHashCacheKey(url);
  try {
    const cache = await openRawCache(COS_HASH_CACHE_NAME, cachesImpl);
    if (!cache || typeof cache.match !== "function") return null;
    const res = (await cache.match(toCosHashCacheKey(assetUrl))) || (await cache.match(assetUrl));
    if (!res) return null;
    if (typeof res.json === "function") {
      const rec = await res.json();
      if (rec && normalizeSha256(rec.sha256)) {
        knownSha256ByUrl.set(assetUrl, rec.sha256.toLowerCase());
        return { ...rec, url: rec.url || assetUrl, sha256: rec.sha256.toLowerCase(), store: "cos" };
      }
    }
    const headerSha = normalizeSha256(res.headers?.get?.("x-webai-cos-sha256"));
    if (!headerSha) return null;
    const rawBytes = res.headers?.get?.("x-webai-cos-bytes");
    knownSha256ByUrl.set(assetUrl, headerSha);
    return {
      url: assetUrl,
      sha256: headerSha,
      bytes: /^\d+$/.test(rawBytes ?? "") ? Number(rawBytes) : null,
      contentType: res.headers?.get?.("content-type") || "application/octet-stream",
      store: "cos",
    };
  } catch {
    return null;
  }
}

/** Write/update a URL's tiny COS metadata record in `webai-cos-hashes-v1` under an isolated key. */
export async function writeCosHashRecord(
  url,
  record,
  cachesImpl = typeof caches !== "undefined" ? caches : null,
) {
  const sha256 = normalizeSha256(record?.sha256);
  if (!url || !sha256 || !cachesImpl) return false;
  const urlStr = fromCosHashCacheKey(url);
  knownSha256ByUrl.set(urlStr, sha256);
  nonLfsUrls.delete(urlStr);
  try {
    const cache = await openRawCache(COS_HASH_CACHE_NAME, cachesImpl);
    if (!cache || typeof cache.put !== "function") return false;
    const nowIso = new Date().toISOString();
    const bytes = Number.isFinite(record?.bytes) ? record.bytes : null;
    const payload = {
      url: urlStr,
      sha256,
      bytes,
      contentType: record?.contentType || "application/octet-stream",
      storedAt: record?.storedAt || nowIso,
      lastUsedAt: record?.lastUsedAt || nowIso,
      store: "cos",
    };
    const headers = {
      "Content-Type": "application/json",
      "X-WebAI-COS-SHA256": sha256,
      "X-WebAI-COS-Store": "cos",
    };
    if (bytes != null) headers["X-WebAI-COS-Bytes"] = String(bytes);
    await cache.put(
      toCosHashCacheKey(urlStr),
      new Response(JSON.stringify(payload), { status: 200, headers }),
    );
    // Self-heal any legacy un-isolated key so raw caches.match(urlStr) cannot match metadata.
    if (typeof cache.delete === "function") {
      await cache.delete(urlStr).catch(() => {});
    }
    return true;
  } catch {
    return false;
  }
}

/** List every COS-backed URL recorded in `webai-cos-hashes-v1` (compatible with storage-core). */
export async function listCosHashEntries(
  cachesImpl = typeof caches !== "undefined" ? caches : null,
) {
  if (!cachesImpl) return [];
  try {
    if (typeof cachesImpl.has === "function" && !(await cachesImpl.has(COS_HASH_CACHE_NAME))) {
      return [];
    }
    const cache = await openRawCache(COS_HASH_CACHE_NAME, cachesImpl);
    if (!cache || typeof cache.keys !== "function") return [];
    const requests = await cache.keys();
    const out = [];
    const seen = new Set();
    for (const req of requests) {
      const assetUrl = fromCosHashCacheKey(req.url);
      if (seen.has(assetUrl)) continue;
      seen.add(assetUrl);
      const rec = await readCosHashRecord(assetUrl, cachesImpl);
      if (!rec) continue;
      out.push({
        cacheName: COS_HASH_CACHE_NAME,
        store: "cos",
        url: rec.url || assetUrl,
        bytes: Number.isFinite(rec.bytes) ? rec.bytes : null,
        sha256: rec.sha256 || null,
        storedAt: rec.storedAt || null,
        lastUsedAt: rec.lastUsedAt || rec.storedAt || null,
      });
    }
    return out;
  } catch {
    return [];
  }
}

/** Remove URLs from the origin-local `webai-cos-hashes-v1` index and in-memory map. */
export async function deleteCosHashEntries(
  urls,
  cachesImpl = typeof caches !== "undefined" ? caches : null,
) {
  const list = [...new Set((urls || []).filter(Boolean).map((u) => fromCosHashCacheKey(u)))];
  for (const u of list) {
    knownSha256ByUrl.delete(u);
    nonLfsUrls.delete(u);
  }
  if (!cachesImpl || list.length === 0) return 0;
  try {
    if (typeof cachesImpl.has === "function" && !(await cachesImpl.has(COS_HASH_CACHE_NAME))) {
      return 0;
    }
    const cache = await openRawCache(COS_HASH_CACHE_NAME, cachesImpl);
    if (!cache || typeof cache.delete !== "function") return 0;
    let removed = 0;
    for (const url of list) {
      const delIsolated = await cache.delete(toCosHashCacheKey(url));
      const delLegacy = await cache.delete(url);
      if (delIsolated || delLegacy) removed++;
    }
    return removed;
  } catch {
    return 0;
  }
}

/** Check whether a COS entry for a URL or SHA-256 still exists in browser COS storage. */
export async function verifyCosEntryPresent(
  urlOrSha256,
  {
    cachesImpl = typeof caches !== "undefined" ? caches : null,
    nav = globalThis.navigator,
  } = {},
) {
  if (!isCrossOriginStorageSupported(nav)) return false;
  let sha256 = normalizeSha256(urlOrSha256);
  if (!sha256) {
    const rec = await readCosHashRecord(urlOrSha256, cachesImpl);
    sha256 = rec?.sha256 || null;
  }
  if (!sha256) return false;
  try {
    const handle = await getCosHandle(sha256, undefined, nav);
    if (!handle) return false;
    if (typeof handle.getFile === "function") await handle.getFile();
    return true;
  } catch {
    return false;
  }
}

/**
 * Resolve the SHA-256 hash for an asset URL using local index first, then (optionally) a lightweight
 * 256-byte Range GET on Hugging Face `/raw/<rev>/<path>` to read the Git LFS pointer.
 */
export async function resolveUrlSha256(
  url,
  {
    expectedSha256 = null,
    fetchImpl = typeof fetch !== "undefined" ? fetch : null,
    cachesImpl = typeof caches !== "undefined" ? caches : null,
    signal = null,
    allowNetwork = true,
  } = {},
) {
  const direct = normalizeSha256(expectedSha256);
  if (direct) {
    if (url) knownSha256ByUrl.set(String(url), direct);
    return direct;
  }
  if (!url) return null;
  const urlStr = String(url);

  const memHit = knownSha256ByUrl.get(urlStr);
  if (memHit) return memHit;

  const rec = await readCosHashRecord(urlStr, cachesImpl);
  if (rec?.sha256) return rec.sha256;

  if (!allowNetwork || typeof fetchImpl !== "function" || !shouldProbeNetworkLfsHash(urlStr)) {
    return null;
  }

  const rawUrl = toHuggingFaceRawUrl(urlStr);
  if (!rawUrl) return null;

  if (inflightSha256.has(rawUrl)) {
    return inflightSha256.get(rawUrl);
  }

  const probePromise = (async () => {
    try {
      const init = {
        headers: { Range: "bytes=0-255" },
        ...(signal ? { signal } : {}),
      };
      const res = await fetchImpl(rawUrl, init);
      assertTrustedHFResponse(rawUrl, res);
      if (!res.ok && res.status !== 206) {
        await res.body?.cancel?.().catch(() => {});
        return null;
      }
      const text = (await res.text()).slice(0, 512);
      const parsedSha = parseGitLfsPointerSha256(text);
      if (parsedSha) {
        knownSha256ByUrl.set(urlStr, parsedSha);
        nonLfsUrls.delete(urlStr);
        return parsedSha;
      }
      nonLfsUrls.add(urlStr);
      return null;
    } catch (err) {
      if (err instanceof UntrustedHFRedirectError || err?.name === "AbortError") throw err;
      return null;
    } finally {
      inflightSha256.delete(rawUrl);
    }
  })();

  inflightSha256.set(rawUrl, probePromise);
  return probePromise;
}

/** Read a cached File from Cross-Origin Storage for `url` if present; returns null on miss. */
export async function readFromCos(
  url,
  {
    expectedSha256 = null,
    fetchImpl = typeof fetch !== "undefined" ? fetch : null,
    cachesImpl = typeof caches !== "undefined" ? caches : null,
    nav = globalThis.navigator,
    signal = null,
    allowNetworkHashProbe = true,
  } = {},
) {
  if (!isCrossOriginStorageSupported(nav) || !isShareableModelUrl(url)) return null;
  let sha256;
  try {
    sha256 = await resolveUrlSha256(url, {
      expectedSha256,
      fetchImpl,
      cachesImpl,
      signal,
      allowNetwork: allowNetworkHashProbe,
    });
  } catch (err) {
    if (err instanceof UntrustedHFRedirectError || err?.name === "AbortError") throw err;
    return null;
  }
  if (!sha256) return null;

  try {
    const handle = await getCosHandle(sha256, undefined, nav);
    if (!handle || typeof handle.getFile !== "function") return null;
    const file = await handle.getFile();
    if (!file) return null;

    const existing = await readCosHashRecord(url, cachesImpl);
    const contentType = existing?.contentType || file.type || "application/octet-stream";
    const nowIso = new Date().toISOString();
    // Refresh this origin's COS index entry so returning visits and /storage/ track shared hits cleanly.
    writeCosHashRecord(
      url,
      {
        sha256,
        bytes: file.size,
        contentType,
        storedAt: existing?.storedAt || nowIso,
        lastUsedAt: nowIso,
      },
      cachesImpl,
    ).catch(() => {});

    return { file, sha256, bytes: file.size, contentType };
  } catch {
    return null;
  }
}

async function toUint8Array(input) {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  if (typeof Blob !== "undefined" && input instanceof Blob) {
    return new Uint8Array(await input.arrayBuffer());
  }
  if (input && typeof input.arrayBuffer === "function") {
    return new Uint8Array(await input.arrayBuffer());
  }
  if (input instanceof ReadableStream) {
    return new Uint8Array(await new Response(input).arrayBuffer());
  }
  throw new TypeError("Unsupported input type for Cross-Origin Storage write");
}

async function computeSha256Hex(bytes) {
  if (!globalThis.crypto?.subtle?.digest) return null;
  const digestBuf = await globalThis.crypto.subtle.digest("SHA-256", bytes);
  const view = new Uint8Array(digestBuf);
  let hex = "";
  for (let i = 0; i < view.length; i++) {
    hex += view[i].toString(16).padStart(2, "0");
  }
  return hex;
}

/**
 * Store a model artifact in Cross-Origin Storage (`origins: "*"`) and index its URL in
 * `webai-cos-hashes-v1`. Streams in O(1) RAM when SHA-256 is known ahead of time.
 */
export async function writeToCos(
  url,
  input,
  {
    expectedSha256 = null,
    contentType = "application/octet-stream",
    totalBytes = 0,
    onProgress = null,
    fileLabel = null,
    signal = null,
    fetchImpl = typeof fetch !== "undefined" ? fetch : null,
    cachesImpl = typeof caches !== "undefined" ? caches : null,
    nav = globalThis.navigator,
    allowNetworkHashProbe = true,
  } = {},
) {
  if (!isCrossOriginStorageSupported(nav) || !isShareableModelUrl(url)) return null;

  const isResponse = typeof Response !== "undefined" && input instanceof Response;
  const responseHeaderSha = isResponse ? extractHeaderSha256(input) : null;
  const resolvedType = (isResponse && input.headers?.get?.("content-type")) || contentType;
  const headerLength = isResponse ? Number(input.headers?.get?.("content-length")) || 0 : 0;
  const knownTotal = totalBytes || headerLength || 0;
  const label = fileLabel || String(url).split("/").pop() || "model";

  let sha256 = await resolveUrlSha256(url, {
    expectedSha256: expectedSha256 || responseHeaderSha,
    fetchImpl,
    cachesImpl,
    signal,
    allowNetwork: allowNetworkHashProbe,
  });

  // Case A: SHA-256 is known up front — stream directly in O(1) RAM (no multi-GB arrayBuffer copy).
  if (sha256) {
    // Dedup check: if another origin already stored these exact bytes in COS, reuse without rewriting.
    try {
      const existingHandle = await getCosHandle(sha256, undefined, nav);
      const existingFile = existingHandle && (await existingHandle.getFile?.());
      if (existingFile) {
        if (isResponse && input.body && !input.bodyUsed) {
          await input.body.cancel?.().catch(() => {});
        } else if (input instanceof ReadableStream) {
          await input.cancel?.().catch(() => {});
        }
        await writeCosHashRecord(
          url,
          { sha256, bytes: existingFile.size, contentType: resolvedType },
          cachesImpl,
        );
        return { sha256, bytes: existingFile.size, contentType: resolvedType, reused: true };
      }
    } catch {
      // Cache miss — proceed to create entry.
    }

    const handle = await getCosHandle(sha256, { create: true, origins: "*" }, nav);
    const writable = await handle.createWritable();
    const stream = isResponse ? input.body : input instanceof ReadableStream ? input : null;
    let writtenBytes = 0;

    try {
      if (stream) {
        const reader = stream.getReader();
        let lastEmit = 0;
        try {
          for (;;) {
            if (signal?.aborted) {
              throw signal.reason ?? new DOMException("Aborted", "AbortError");
            }
            const { done, value } = await reader.read();
            if (done) break;
            if (!value || value.byteLength === 0) continue;
            const chunk = value instanceof Uint8Array ? value : new Uint8Array(value);
            writtenBytes += chunk.byteLength;
            await writable.write(chunk);
            if (onProgress) {
              const now = typeof performance !== "undefined" ? performance.now() : Date.now();
              if (now - lastEmit >= 60) {
                lastEmit = now;
                const denom = knownTotal || writtenBytes;
                onProgress({
                  status: "progress",
                  file: label,
                  loaded: writtenBytes,
                  total: denom,
                  progress: denom > 0 ? Math.min(100, (writtenBytes / denom) * 100) : 0,
                });
              }
            }
          }
          if (onProgress && writtenBytes > 0) {
            const denom = knownTotal || writtenBytes;
            onProgress({
              status: "progress",
              file: label,
              loaded: writtenBytes,
              total: denom,
              progress: denom > 0 ? Math.min(100, (writtenBytes / denom) * 100) : 0,
            });
          }
        } finally {
          try {
            reader.releaseLock();
          } catch { /* ignore */ }
        }
        await writable.close();
      } else {
        const bytes = await toUint8Array(input);
        writtenBytes = bytes.byteLength;
        await writable.write(bytes);
        await writable.close();
      }
    } catch (err) {
      try {
        await writable.abort?.();
      } catch { /* ignore abort failure */ }
      throw err;
    }

    const storedSize = stream ? writtenBytes : (Number.isFinite(writtenBytes) ? writtenBytes : knownTotal || null);
    await writeCosHashRecord(
      url,
      { sha256, bytes: storedSize, contentType: resolvedType },
      cachesImpl,
    );
    return { sha256, bytes: storedSize ?? 0, contentType: resolvedType, reused: false };
  }

  // Case B: SHA-256 is not yet known — only buffer bounded assets to compute digest via WebCrypto.
  if (knownTotal > MAX_UNKNOWN_HASH_BUFFER_BYTES) {
    return null;
  }
  const bytes = await toUint8Array(input);
  if (bytes.byteLength > MAX_UNKNOWN_HASH_BUFFER_BYTES) {
    return null;
  }
  sha256 = await computeSha256Hex(bytes);
  if (!sha256) return null;

  try {
    const existingHandle = await getCosHandle(sha256, undefined, nav);
    const existingFile = existingHandle && (await existingHandle.getFile?.());
    if (existingFile) {
      await writeCosHashRecord(
        url,
        { sha256, bytes: existingFile.size, contentType: resolvedType },
        cachesImpl,
      );
      return { sha256, bytes: existingFile.size, contentType: resolvedType, reused: true };
    }
  } catch {
    // Miss — write below.
  }

  const handle = await getCosHandle(sha256, { create: true, origins: "*" }, nav);
  const writable = await handle.createWritable();
  try {
    await writable.write(bytes);
    await writable.close();
  } catch (err) {
    try {
      await writable.abort?.();
    } catch { /* ignore */ }
    throw err;
  }

  await writeCosHashRecord(
    url,
    { sha256, bytes: bytes.byteLength, contentType: resolvedType },
    cachesImpl,
  );
  return { sha256, bytes: bytes.byteLength, contentType: resolvedType, reused: false };
}

/**
 * Resolve a MediaPipe `.task` or `.tflite` asset into `{ modelAssetBuffer }` via Cross-Origin
 * Storage when COS is supported, or `{ modelAssetPath }` unchanged when COS is unavailable.
 */
export async function resolveMediaPipeModelAsset(
  modelUrl,
  {
    fetchImpl = typeof fetch !== "undefined" ? fetch : null,
    cachesImpl = typeof caches !== "undefined" ? caches : null,
    nav = globalThis.navigator,
    signal = null,
  } = {},
) {
  if (!isCrossOriginStorageSupported(nav) || !isShareableModelUrl(modelUrl)) {
    return { modelAssetPath: modelUrl };
  }

  try {
    const cosHit = await readFromCos(modelUrl, {
      fetchImpl,
      cachesImpl,
      nav,
      signal,
      allowNetworkHashProbe: false,
    });
    if (cosHit) {
      return { modelAssetBuffer: new Uint8Array(await cosHit.file.arrayBuffer()) };
    }

    if (typeof fetchImpl !== "function") {
      return { modelAssetPath: modelUrl };
    }
    const res = await fetchImpl(modelUrl, signal ? { signal } : undefined);
    if (!res.ok) {
      return { modelAssetPath: modelUrl };
    }
    const bytes = new Uint8Array(await res.arrayBuffer());
    const contentType = res.headers?.get?.("content-type") || "application/octet-stream";
    await writeToCos(modelUrl, bytes, {
      contentType,
      cachesImpl,
      nav,
      allowNetworkHashProbe: false,
    }).catch(() => null);
    return { modelAssetBuffer: bytes };
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    return { modelAssetPath: modelUrl };
  }
}

function requestUrlOf(request) {
  if (typeof request === "string") return request;
  if (request && typeof request.url === "string") return request.url;
  return null;
}

async function readBoundedBytes(response, maxBytes) {
  if (!response.body) {
    const bytes = await toUint8Array(response);
    return { exceeded: bytes.byteLength > maxBytes, bytes };
  }
  const reader = response.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      const chunk = value instanceof Uint8Array ? value : new Uint8Array(value);
      chunks.push(chunk);
      total += chunk.byteLength;
      if (total > maxBytes) {
        const stream = new ReadableStream({
          start(controller) {
            for (const c of chunks) controller.enqueue(c);
            chunks.length = 0;
          },
          async pull(controller) {
            const next = await reader.read();
            if (next.done) {
              try {
                reader.releaseLock();
              } catch { /* ignore */ }
              controller.close();
            } else {
              controller.enqueue(next.value);
            }
          },
          cancel(reason) {
            return reader.cancel(reason).catch(() => {});
          },
        });
        return { exceeded: true, stream };
      }
    }
  } catch (err) {
    try {
      reader.releaseLock();
    } catch { /* ignore */ }
    throw err;
  }
  try {
    reader.releaseLock();
  } catch { /* ignore */ }
  const merged = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }
  return { exceeded: false, bytes: merged };
}

function buildCosResponse(hit) {
  return new Response(hit.file.stream(), {
    status: 200,
    headers: {
      "Content-Length": String(hit.bytes),
      "Content-Type": hit.contentType || "application/octet-stream",
      "X-WebAI-Cache": "cross-origin-storage",
    },
  });
}

/**
 * Match a request across non-metadata Cache Storage buckets, never returning a
 * `webai-cos-hashes-v1` JSON metadata record (`x-webai-cos-store: cos`).
 */
export async function matchNonCosMetadataCache(
  request,
  options = undefined,
  cachesImpl = typeof caches !== "undefined" ? caches : null,
) {
  if (!cachesImpl) return undefined;
  const rawMatch = cachesImpl[RAW_CACHE_MATCH_SYM] || cachesImpl.match;
  if (typeof rawMatch === "function") {
    const hit = await rawMatch.call(cachesImpl, request, options);
    if (!hit) return undefined;
    if (!isCosHashMetadataResponse(hit)) return hit;
  }
  if (options?.cacheName || typeof cachesImpl.keys !== "function") {
    return undefined;
  }
  for (const name of await cachesImpl.keys()) {
    if (name === COS_HASH_CACHE_NAME) continue;
    const cache = await openRawCache(name, cachesImpl);
    if (!cache || typeof cache.match !== "function") continue;
    const hit = await cache.match(request, options);
    if (hit && !isCosHashMetadataResponse(hit)) return hit;
  }
  return undefined;
}

function wrapCacheWithCos(rawCache, cacheName, scope) {
  const cachesImpl = scope.caches;
  const nav = scope.navigator;
  const fetchImpl = typeof scope.fetch === "function" ? scope.fetch.bind(scope) : undefined;

  return {
    async match(request, options) {
      const url = requestUrlOf(request);
      if (url && isShareableModelUrl(url)) {
        try {
          const hit = await readFromCos(url, {
            fetchImpl,
            cachesImpl,
            nav,
            allowNetworkHashProbe: shouldProbeNetworkLfsHash(url),
          });
          if (hit) {
            return buildCosResponse(hit);
          }
        } catch (err) {
          if (err instanceof UntrustedHFRedirectError) throw err;
        }
      }
      return rawCache.match(request, options);
    },

    async matchAll(request, options) {
      if (typeof rawCache.matchAll !== "function") return [];
      return rawCache.matchAll(request, options);
    },

    async put(request, response) {
      const url = requestUrlOf(request);
      if (!url || !isShareableModelUrl(url) || !response || response.ok === false) {
        return rawCache.put(request, response);
      }

      const contentType = response.headers?.get?.("content-type") || "application/octet-stream";
      const totalBytes = Number(response.headers?.get?.("content-length")) || 0;
      const headerSha = extractHeaderSha256(response);

      // Avoid network probes for tiny assets we can hash directly in memory on close.
      const allowNetProbe = totalBytes === 0 || totalBytes > SMALL_CLONE_FALLBACK_BYTES;
      let resolvedSha = null;
      try {
        resolvedSha = await resolveUrlSha256(url, {
          expectedSha256: headerSha,
          fetchImpl,
          cachesImpl,
          allowNetwork: allowNetProbe,
        });
      } catch (err) {
        if (err instanceof UntrustedHFRedirectError) throw err;
        resolvedSha = null;
      }

      if (resolvedSha) {
        const keepFallbackClone = totalBytes > 0 && totalBytes <= SMALL_CLONE_FALLBACK_BYTES &&
          typeof response.clone === "function";
        const fallback = keepFallbackClone ? response.clone() : null;
        try {
          const saved = await writeToCos(url, response, {
            expectedSha256: resolvedSha,
            contentType,
            totalBytes,
            fetchImpl,
            cachesImpl,
            nav,
            allowNetworkHashProbe: false,
          });
          if (saved) return; // Stored once in COS — never duplicate in local Cache Storage.
        } catch (err) {
          if (err?.name === "DataError" || err instanceof UntrustedHFRedirectError) {
            throw err;
          }
          if (fallback) return rawCache.put(request, fallback);
          if (!response.bodyUsed) return rawCache.put(request, response);
          return;
        }
        if (fallback) return rawCache.put(request, fallback);
        if (!response.bodyUsed) return rawCache.put(request, response);
        return;
      }

      // Unknown hash up front (e.g. small configs or non-HF assets <= 64 MB).
      if (totalBytes > MAX_UNKNOWN_HASH_BUFFER_BYTES) {
        return rawCache.put(request, response);
      }

      let bounded;
      try {
        bounded = await readBoundedBytes(response, MAX_UNKNOWN_HASH_BUFFER_BYTES);
      } catch {
        if (!response.bodyUsed) return rawCache.put(request, response);
        return;
      }

      if (bounded.exceeded) {
        return rawCache.put(
          request,
          new Response(bounded.stream ?? bounded.bytes, {
            status: response.status ?? 200,
            statusText: response.statusText ?? "",
            headers: response.headers,
          }),
        );
      }

      const bytes = bounded.bytes;
      try {
        const saved = await writeToCos(url, bytes, {
          contentType,
          totalBytes: bytes.byteLength,
          fetchImpl,
          cachesImpl,
          nav,
          allowNetworkHashProbe: false,
        });
        if (saved) return; // Stored once in COS — never duplicate in local Cache Storage.
      } catch {
        // Fall back to origin-local Cache Storage with the buffered bytes below.
      }

      return rawCache.put(
        request,
        new Response(bytes, {
          status: response.status ?? 200,
          statusText: response.statusText ?? "",
          headers: response.headers,
        }),
      );
    },

    async delete(request, options) {
      const url = requestUrlOf(request);
      const rawDeleted = typeof rawCache.delete === "function"
        ? await rawCache.delete(request, options)
        : false;
      const cosDeleted = url ? await deleteCosHashEntries([url], cachesImpl) : 0;
      return Boolean(rawDeleted || cosDeleted > 0);
    },

    keys(request, options) {
      return rawCache.keys(request, options);
    },

    add(request) {
      return rawCache.add(request);
    },

    addAll(requests) {
      return rawCache.addAll(requests);
    },
  };
}

/**
 * Wrap `scope.caches.open` and `scope.caches.match` for shareable model caches when Cross-Origin
 * Storage is supported. Strictly a no-op when `navigator.crossOriginStorage` or `CacheStorage` is
 * unavailable.
 */
export function installCrossOriginCacheBridge(scope = globalThis) {
  if (
    !scope ||
    !scope.caches ||
    typeof scope.caches.open !== "function" ||
    !isCrossOriginStorageSupported(scope.navigator)
  ) {
    return false;
  }
  if (scope.caches[BRIDGE_INSTALLED_SYM]) {
    return true;
  }

  const rawOpen = scope.caches.open.bind(scope.caches);
  const rawMatch = typeof scope.caches.match === "function"
    ? scope.caches.match.bind(scope.caches)
    : null;
  try {
    Object.defineProperty(scope.caches, RAW_CACHE_OPEN_SYM, {
      configurable: true,
      value: rawOpen,
    });
    if (rawMatch) {
      Object.defineProperty(scope.caches, RAW_CACHE_MATCH_SYM, {
        configurable: true,
        value: rawMatch,
      });
    }
    Object.defineProperty(scope.caches, BRIDGE_INSTALLED_SYM, {
      configurable: true,
      value: true,
    });
    scope.caches.open = async function openWithCrossOriginStorage(cacheName) {
      const rawCache = await rawOpen(cacheName);
      if (!rawCache || !isShareableModelCacheName(cacheName)) {
        return rawCache;
      }
      return wrapCacheWithCos(rawCache, cacheName, scope);
    };
    if (rawMatch) {
      scope.caches.match = async function matchWithCrossOriginStorage(request, options) {
        const targetCache = options?.cacheName;
        if (targetCache && !isShareableModelCacheName(targetCache)) {
          return rawMatch(request, options);
        }
        const url = requestUrlOf(request);
        if (url && isShareableModelUrl(url)) {
          const fetchImpl = typeof scope.fetch === "function" ? scope.fetch.bind(scope) : undefined;
          try {
            const hit = await readFromCos(url, {
              fetchImpl,
              cachesImpl: scope.caches,
              nav: scope.navigator,
              allowNetworkHashProbe: shouldProbeNetworkLfsHash(url),
            });
            if (hit) {
              return buildCosResponse(hit);
            }
          } catch (err) {
            if (err instanceof UntrustedHFRedirectError) throw err;
          }
        }
        if (targetCache) {
          const hit = await rawMatch(request, options);
          return hit && !isCosHashMetadataResponse(hit) ? hit : undefined;
        }
        return matchNonCosMetadataCache(request, options, scope.caches);
      };
    }
    return true;
  } catch {
    return false;
  }
}
