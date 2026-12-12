const MODEL_HOSTS = new Set([
  "huggingface.co",
  "cdn-lfs.huggingface.co",
  "cdn-lfs-us-1.huggingface.co",
  "cas-bridge.xethub.hf.co",
  "cas-bridge.xethub-eu.hf.co",
]);

const XET_CDN_HOST_RE =
  /^(?:cas-bridge\.xethub(?:-[a-z0-9-]+)?\.hf\.co|[a-z0-9-]+\.aws\.cdn\.hf\.co)$/i;

export function isAppShellCache(cacheName) {
  return cacheName === "webai-shell" || String(cacheName || "").startsWith("webai-shell-");
}

export function isRuntimeCache(cacheName) {
  const name = String(cacheName || "");
  return (
    name === "webai-runtime" ||
    (name.startsWith("webai-runtime-") &&
      name !== "webai-runtime-models" &&
      !name.startsWith("webai-runtime-models-"))
  );
}

export function isAppOrRuntimeCache(cacheName) {
  return isAppShellCache(cacheName) || isRuntimeCache(cacheName);
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "Size unavailable";
  if (bytes < 1000) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes;
  let unit = "B";
  for (const next of units) {
    value /= 1000;
    unit = next;
    if (value < 1000) break;
  }
  return `${value >= 10 ? value.toFixed(1) : value.toFixed(2)} ${unit}`;
}

export function matchesModelId(url, modelId) {
  return url === modelId || url.includes(`/${modelId}/`) ||
    url.includes(encodeURIComponent(modelId));
}

export function inferHuggingFaceModelId(url) {
  try {
    const parsed = new URL(url);
    if (!MODEL_HOSTS.has(parsed.hostname) && !XET_CDN_HOST_RE.test(parsed.hostname)) return null;
    if (parsed.hostname !== "huggingface.co") return null;
    const match = parsed.pathname.match(/^\/(?:models\/)?([^/]+\/[^/]+)\/(?:resolve|blob)\//);
    return match ? decodeURIComponent(match[1]) : null;
  } catch {
    return null;
  }
}

export function inferModelId(url) {
  const hf = inferHuggingFaceModelId(url);
  if (hf) return hf;
  try {
    const parsed = new URL(url);
    if (parsed.hostname === "storage.googleapis.com") {
      const mp = parsed.pathname.match(/^\/mediapipe-models\/([^/]+)\/([^/]+)\//);
      if (mp) return `mediapipe-models/${decodeURIComponent(mp[1])}/${decodeURIComponent(mp[2])}`;
    }
    if (XET_CDN_HOST_RE.test(parsed.hostname)) {
      return "huggingface-xet";
    }
    return null;
  } catch {
    return null;
  }
}

function modelMeta(models, modelId, entryUrl = null) {
  const model = models.find((item) =>
    item.hfId === modelId ||
    item.modelId === modelId ||
    item.modelUrl === modelId ||
    item.artifact?.url === modelId ||
    (entryUrl && (item.modelUrl === entryUrl || item.artifact?.url === entryUrl))
  );
  return model
    ? { title: model.title || model.name || model.slug, slug: model.slug, expectedMB: model.sizeMB }
    : { title: modelId, slug: null, expectedMB: null };
}

export function buildStorageInventory(
  { records = [], cacheEntries = [], opfsEntries = [], partials = [], models = [] },
) {
  const allEntries = [...cacheEntries, ...opfsEntries];
  const runtimeEntries = [];
  const modelCacheEntries = [];
  for (const entry of allEntries) {
    if (isRuntimeCache(entry.cacheName)) {
      runtimeEntries.push(entry);
    } else if (!isAppShellCache(entry.cacheName)) {
      modelCacheEntries.push(entry);
    }
  }
  const uniqueRuntime = [
    ...new Map(runtimeEntries.map((entry) => [entry.url, entry])).values(),
  ];
  const runtimeKnownBytes = uniqueRuntime
    .filter((entry) => Number.isFinite(entry.bytes))
    .reduce((sum, entry) => sum + entry.bytes, 0);

  const groups = new Map();
  const claimedUrls = new Set();
  for (const record of records) {
    if (!record?.modelId) continue;
    if (!groups.has(record.modelId)) {
      groups.set(record.modelId, {
        modelId: record.modelId,
        records: [],
        entries: [],
        verified: true,
        ...modelMeta(models, record.modelId),
      });
    }
    groups.get(record.modelId).records.push(record);
  }
  for (const group of groups.values()) {
    const recordUrls = new Set(group.records.flatMap((record) => record.files || []));
    group.entries = modelCacheEntries.filter((entry) =>
      recordUrls.has(entry.url) || matchesModelId(entry.url, group.modelId)
    );
    for (const entry of group.entries) claimedUrls.add(entry.url);
  }
  for (const entry of modelCacheEntries) {
    if (claimedUrls.has(entry.url)) continue;
    const modelId = inferModelId(entry.url);
    if (!modelId) continue;
    if (!groups.has(modelId)) {
      groups.set(modelId, {
        modelId,
        records: [],
        entries: [],
        verified: false,
        ...modelMeta(models, modelId, entry.url),
      });
    }
    groups.get(modelId).entries.push(entry);
    claimedUrls.add(entry.url);
  }
  const downloaded = [...groups.values()].map((group) => {
    const byUrl = new Map();
    const storeSet = new Set();
    for (const entry of group.entries) {
      const entryStore = entry.store ||
        (entry.cacheName === "webai-cos-hashes-v1" ? "cos" : "cache-storage");
      storeSet.add(entryStore);
      const prev = byUrl.get(entry.url);
      if (!prev || (!Number.isFinite(prev.bytes) && Number.isFinite(entry.bytes))) {
        byUrl.set(entry.url, { ...entry, store: entryStore });
      }
    }
    const unique = [...byUrl.values()];
    const known = unique.filter((entry) => Number.isFinite(entry.bytes));
    return {
      ...group,
      entries: unique,
      fileCount: unique.length,
      knownBytes: known.reduce((sum, entry) => sum + entry.bytes, 0),
      unknownSizeFiles: unique.length - known.length,
      variants: [
        ...new Set(
          group.records.map((record) => [record.runtime, record.dtype].filter(Boolean).join(" · "))
            .filter(Boolean),
        ),
      ],
      validatedAt: group.records.map((record) =>
        record.validatedAt
      ).filter(Boolean).sort().at(-1) || null,
      lastUsedAt: [
        ...group.records.map((record) => record.lastUsedAt || record.validatedAt),
        ...unique.map((entry) => entry.lastUsedAt || entry.storedAt),
      ].filter(Boolean).map((v) => (typeof v === "number" ? new Date(v).toISOString() : String(v)))
        .sort().at(-1) || null,
      stores: [...storeSet],
    };
  }).filter((group) => group.fileCount > 0 || group.records.length > 0)
    .sort((a, b) => b.knownBytes - a.knownBytes || a.title.localeCompare(b.title));
  return {
    downloaded,
    partials: partials.slice().sort((a, b) => (b.receivedBytes || 0) - (a.receivedBytes || 0)),
    runtimeEntries: uniqueRuntime,
    runtimeKnownBytes,
    claimedUrls: [...claimedUrls],
    totalKnownBytes: downloaded.reduce((sum, group) => sum + group.knownBytes, 0) +
      partials.reduce((sum, partial) => sum + (partial.receivedBytes || 0), 0),
  };
}

function timestampMs(value) {
  if (!value) return 0;
  if (typeof value === "number" && Number.isFinite(value)) return value;
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

/** Sort downloaded model groups by size, LRU recency, or title without mutating the input array. */
export function sortDownloadedModels(downloaded = [], sortBy = "size-desc") {
  const list = downloaded.slice();
  if (sortBy === "lru-asc") {
    return list.sort((a, b) =>
      timestampMs(a.lastUsedAt) - timestampMs(b.lastUsedAt) ||
      b.knownBytes - a.knownBytes ||
      a.title.localeCompare(b.title)
    );
  }
  if (sortBy === "recent-desc") {
    return list.sort((a, b) =>
      timestampMs(b.lastUsedAt) - timestampMs(a.lastUsedAt) ||
      b.knownBytes - a.knownBytes ||
      a.title.localeCompare(b.title)
    );
  }
  if (sortBy === "name-asc") {
    return list.sort((a, b) => a.title.localeCompare(b.title));
  }
  return list.sort((a, b) => b.knownBytes - a.knownBytes || a.title.localeCompare(b.title));
}

/**
 * Plan least-recently-used eviction to bring known model storage at or below `maxBytes`.
 * Never mutates the input; models with unknown timestamps are evicted earliest (tie-broken by size).
 */
export function planLruEviction(downloaded = [], { maxBytes = 0 } = {}) {
  const budget = Math.max(0, Number(maxBytes) || 0);
  const currentBytes = downloaded.reduce((sum, g) => sum + (Number(g.knownBytes) || 0), 0);
  if (currentBytes <= budget) {
    return { evict: [], keep: downloaded.slice(), currentBytes, reclaimBytes: 0, remainingBytes: currentBytes };
  }
  const ordered = sortDownloadedModels(downloaded, "lru-asc");
  const evict = [];
  const keep = [];
  let remaining = currentBytes;
  for (const group of ordered) {
    if (remaining > budget && (Number(group.knownBytes) || 0) > 0) {
      evict.push(group);
      remaining -= Number(group.knownBytes) || 0;
    } else {
      keep.push(group);
    }
  }
  return {
    evict,
    keep,
    currentBytes,
    reclaimBytes: currentBytes - remaining,
    remainingBytes: remaining,
  };
}
