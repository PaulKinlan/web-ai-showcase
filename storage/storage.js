import {
  clearCachedUrls,
  clearModelRecords,
  listValidationRecords,
  scanCacheInventory,
  storageEstimate,
} from "../lib/model-cache.js";
import { getCrossOriginStorageStatus } from "../lib/cross-origin-storage.mjs";
import { clearPartial, listResumeStates } from "../lib/model-download.js";
import { deleteOpfsEntries, listOpfsEntries } from "../lib/model-store.mjs";
import {
  buildStorageInventory,
  formatBytes,
  inferHuggingFaceModelId,
  isRuntimeCache,
  planLruEviction,
  sortDownloadedModels,
} from "./storage-core.mjs";

const els = {
  status: document.querySelector("#status"),
  downloaded: document.querySelector("#downloaded"),
  partialSection: document.querySelector("#partial-section"),
  partials: document.querySelector("#partials"),
  modelCount: document.querySelector("#model-count"),
  knownSize: document.querySelector("#known-size"),
  runtimeSize: document.querySelector("#runtime-size"),
  originUsage: document.querySelector("#origin-usage"),
  quotaCopy: document.querySelector("#quota-copy"),
  quotaMeter: document.querySelector("#quota-meter"),
  persistStatus: document.querySelector("#persist-status"),
  requestPersist: document.querySelector("#request-persist"),
  cosStatus: document.querySelector("#cos-status"),
  lruBudget: document.querySelector("#lru-budget"),
  trimLru: document.querySelector("#trim-lru"),
  lruHint: document.querySelector("#lru-hint"),
  runtimePanel: document.querySelector("#runtime-panel"),
  runtimeCopy: document.querySelector("#runtime-copy"),
  clearRuntimes: document.querySelector("#clear-runtimes"),
  sortSelect: document.querySelector("#sort-select"),
  refresh: document.querySelector("#refresh"),
  clearAll: document.querySelector("#clear-all"),
  dialog: document.querySelector("#confirm-dialog"),
  dialogTitle: document.querySelector("#confirm-title"),
  dialogCopy: document.querySelector("#confirm-copy"),
  cancel: document.querySelector("#cancel-delete"),
  confirm: document.querySelector("#confirm-delete"),
};

let inventory = {
  downloaded: [],
  partials: [],
  runtimeEntries: [],
  runtimeKnownBytes: 0,
  totalKnownBytes: 0,
};
let displayedDownloaded = [];
let pendingAction = null;
let returnFocus = null;

function empty(message) {
  const p = document.createElement("p");
  p.className = "empty";
  p.textContent = message;
  return p;
}

function detailLine(group) {
  const parts = [];
  if (group.knownBytes) parts.push(formatBytes(group.knownBytes));
  else if (group.expectedMB) parts.push(`Approximately ${group.expectedMB} MB when complete`);
  else parts.push("Size unavailable");
  parts.push(`${group.fileCount} cached file${group.fileCount === 1 ? "" : "s"}`);
  if (group.unknownSizeFiles) parts.push(`${group.unknownSizeFiles} without reported byte sizes`);
  return parts.join(" · ");
}

function formatStoreBadgeLabel(stores = []) {
  const hasCos = stores.includes("cos");
  const hasOpfs = stores.includes("opfs");
  const hasCache = stores.includes("cache-storage");
  if (hasCos && hasOpfs) return "COS + OPFS";
  if (hasCos && hasCache) return "COS + Cache";
  if (hasCos) return "Cross-Origin Storage";
  if (hasOpfs && hasCache) return "OPFS + Cache";
  if (hasOpfs) return "OPFS";
  return "";
}

function downloadedItem(group, index) {
  const li = document.createElement("li");
  li.className = "storage-item";
  const body = document.createElement("div");
  const title = document.createElement("h3");
  if (group.slug) {
    const link = document.createElement("a");
    link.href = `../models/${group.slug}/`;
    link.textContent = group.title;
    title.append(link);
  } else title.textContent = group.title;
  const badgeLabel = formatStoreBadgeLabel(group.stores);
  if (badgeLabel) {
    const badge = document.createElement("span");
    badge.className = "store-badge";
    badge.textContent = badgeLabel;
    title.append(badge);
  }
  const id = document.createElement("p");
  id.className = "muted";
  const code = document.createElement("code");
  code.textContent = group.modelId;
  id.append(code);
  const details = document.createElement("p");
  details.textContent = detailLine(group);
  const state = document.createElement("p");
  state.className = "muted";
  const timestamp = group.lastUsedAt || group.validatedAt;
  state.textContent = group.verified
    ? `Validated local model${group.variants.length ? ` · ${group.variants.join(" / ")}` : ""}${
      timestamp ? ` · Last used ${new Date(timestamp).toLocaleString()}` : ""
    }`
    : "Cached model files that have not completed validation.";
  body.append(title, id, details, state);
  const actions = document.createElement("div");
  actions.className = "item-actions";
  const remove = document.createElement("button");
  remove.className = "danger";
  remove.type = "button";
  remove.textContent = "Delete model";
  remove.dataset.modelIndex = String(index);
  actions.append(remove);
  li.append(body, actions);
  return li;
}

function partialItem(partial, index) {
  const li = document.createElement("li");
  li.className = "storage-item";
  const body = document.createElement("div");
  const title = document.createElement("h3");
  title.textContent = inferHuggingFaceModelId(partial.url) || "Interrupted model download";
  const path = document.createElement("p");
  path.className = "muted";
  const code = document.createElement("code");
  code.textContent = partial.url;
  path.append(code);
  const details = document.createElement("p");
  const total = partial.total ? ` of ${formatBytes(partial.total)}` : "";
  details.textContent = `${formatBytes(partial.receivedBytes || 0)} saved${total}${
    partial.updatedAt ? ` · ${new Date(partial.updatedAt).toLocaleString()}` : ""
  }`;
  body.append(title, path, details);
  const remove = document.createElement("button");
  remove.className = "danger";
  remove.type = "button";
  remove.textContent = "Delete partial download";
  remove.dataset.partialIndex = String(index);
  li.append(body, remove);
  return li;
}

function updateLruBudgetUi() {
  const budgetBytes = Number(els.lruBudget.value) || 1_000_000_000;
  const plan = planLruEviction(inventory.downloaded, { maxBytes: budgetBytes });
  if (plan.evict.length === 0) {
    els.trimLru.disabled = true;
    els.lruHint.textContent = inventory.downloaded.length
      ? `Already within the ${formatBytes(budgetBytes)} budget.`
      : "";
  } else {
    els.trimLru.disabled = false;
    els.lruHint.textContent = `Would remove ${plan.evict.length} oldest model${
      plan.evict.length === 1 ? "" : "s"
    } to free ~${formatBytes(plan.reclaimBytes)}.`;
  }
}

function renderDownloadedList() {
  displayedDownloaded = sortDownloadedModels(inventory.downloaded, els.sortSelect.value);
  els.downloaded.replaceChildren();
  if (!displayedDownloaded.length) {
    els.downloaded.append(empty("No downloaded model files were found in this browser profile."));
    return;
  }
  const list = document.createElement("ul");
  list.className = "storage-list";
  displayedDownloaded.forEach((group, index) => list.append(downloadedItem(group, index)));
  els.downloaded.append(list);
}

async function refreshPersistenceUi() {
  if (!navigator.storage || typeof navigator.storage.persisted !== "function") {
    els.persistStatus.textContent = "Persistent storage status is not exposed by this browser.";
    els.requestPersist.hidden = true;
    return;
  }
  try {
    const granted = await navigator.storage.persisted();
    if (granted) {
      els.persistStatus.textContent =
        "✓ Persistent storage granted — cached models are protected against automatic browser eviction.";
      els.requestPersist.hidden = true;
    } else {
      els.persistStatus.textContent =
        "Storage is best-effort — the browser may evict cached models when disk space runs low.";
      els.requestPersist.hidden = typeof navigator.storage.persist !== "function";
    }
  } catch {
    els.persistStatus.textContent = "Could not query persistent storage status.";
    els.requestPersist.hidden = true;
  }
}

function refreshCosUi() {
  if (!els.cosStatus) return;
  const status = getCrossOriginStorageStatus();
  els.cosStatus.textContent = status.supported
    ? `✓ Cross-Origin Storage active (${status.method}) — model weights are shared across origins (including standalone *.webai.show apps) by SHA-256 hash without duplicating bytes.`
    : "Cross-Origin Storage is not enabled in this browser — models are stored origin-locally in Cache Storage / OPFS.";
}

function render(estimate) {
  renderDownloadedList();
  els.partials.replaceChildren();
  els.partialSection.hidden = inventory.partials.length === 0;
  if (inventory.partials.length) {
    const list = document.createElement("ul");
    list.className = "storage-list";
    inventory.partials.forEach((partial, index) => list.append(partialItem(partial, index)));
    els.partials.append(list);
  }
  els.modelCount.textContent = String(inventory.downloaded.length);
  els.knownSize.textContent = inventory.totalKnownBytes
    ? `At least ${formatBytes(inventory.totalKnownBytes)}`
    : "None reported";
  els.runtimeSize.textContent = inventory.runtimeEntries.length
    ? formatBytes(inventory.runtimeKnownBytes)
    : "0 B";

  if (inventory.runtimeEntries.length > 0) {
    els.runtimePanel.hidden = false;
    els.runtimeCopy.textContent =
      `${inventory.runtimeEntries.length} SHA-256 verified runtime file${
        inventory.runtimeEntries.length === 1 ? "" : "s"
      } (${formatBytes(inventory.runtimeKnownBytes)}) cached separately from site HTML so WASM binaries survive deploys.`;
  } else {
    els.runtimePanel.hidden = true;
  }

  if (estimate && Number.isFinite(estimate.usage)) {
    els.originUsage.textContent = formatBytes(estimate.usage);
    if (Number.isFinite(estimate.quota) && estimate.quota > 0) {
      const ratio = Math.min(1, estimate.usage / estimate.quota);
      els.quotaCopy.textContent = `${formatBytes(estimate.usage)} used of ${
        formatBytes(estimate.quota)
      } available to this site. Total includes app files, verified runtimes, and browser overhead.`;
      els.quotaMeter.hidden = false;
      els.quotaMeter.value = ratio;
      els.quotaMeter.querySelector("span").textContent = `${Math.round(ratio * 100)}%`;
    }
  } else {
    els.originUsage.textContent = "Unavailable";
    els.quotaCopy.textContent = "This browser does not expose a storage estimate.";
    els.quotaMeter.hidden = true;
  }
  els.clearAll.disabled = inventory.downloaded.length === 0 && inventory.partials.length === 0;
  updateLruBudgetUi();
}

async function fetchCatalogueModels() {
  try {
    const response = await fetch("../models-built.json");
    if (response.ok) {
      const data = await response.json();
      if (Array.isArray(data?.built)) return data.built;
    }
  } catch { /* fall back to models.json on unbuilt local dev servers */ }
  try {
    const response = await fetch("../models.json");
    if (response.ok) {
      const data = await response.json();
      if (Array.isArray(data?.models)) return data.models;
    }
  } catch { /* degrade to inferred HF ids */ }
  return [];
}

async function deleteModelGroup(group) {
  const urls = group.entries.map((entry) => entry.url);
  const [cacheFiles, opfsFiles] = await Promise.all([
    clearCachedUrls(urls),
    deleteOpfsEntries(urls).catch(() => 0),
  ]);
  await clearModelRecords(group.modelId);
  return cacheFiles + opfsFiles;
}

async function refresh(message = "") {
  els.refresh.disabled = true;
  els.status.textContent = "Checking local model storage…";
  try {
    const [records, cacheEntries, opfsEntries, partials, models, estimate] = await Promise.all([
      listValidationRecords(),
      scanCacheInventory(),
      listOpfsEntries().catch(() => []),
      listResumeStates(),
      fetchCatalogueModels(),
      storageEstimate(),
    ]);
    inventory = buildStorageInventory({
      records,
      cacheEntries,
      opfsEntries,
      partials,
      models,
    });
    render(estimate);
    await refreshPersistenceUi();
    refreshCosUi();
    els.status.textContent = message ||
      `Found ${inventory.downloaded.length} downloaded model${
        inventory.downloaded.length === 1 ? "" : "s"
      }${
        inventory.partials.length
          ? ` and ${inventory.partials.length} interrupted download${
            inventory.partials.length === 1 ? "" : "s"
          }`
          : ""
      }.`;
  } catch (error) {
    console.error(error);
    els.status.textContent = "Could not inspect local model storage in this browser.";
    els.downloaded.replaceChildren(
      empty(
        "Local storage could not be read. Private browsing or browser policy may block access.",
      ),
    );
  } finally {
    els.refresh.disabled = false;
  }
}

function askDelete({ title, copy, confirmLabel, action }, invoker) {
  pendingAction = action;
  returnFocus = invoker;
  els.dialogTitle.textContent = title;
  els.dialogCopy.textContent = copy;
  els.confirm.textContent =
    confirmLabel || (title.startsWith("Delete all") ? "Delete all model data" : "Delete");
  if (typeof els.dialog.showModal === "function") els.dialog.showModal();
  else if (window.confirm(copy)) runPendingAction();
}

async function runPendingAction() {
  if (!pendingAction) return;
  const action = pendingAction;
  pendingAction = null;
  els.confirm.disabled = true;
  els.cancel.disabled = true;
  try {
    const message = await action();
    if (els.dialog.open) els.dialog.close();
    await refresh(message);
  } catch (error) {
    console.error(error);
    els.dialogCopy.textContent =
      "Deletion failed. The browser may be blocking storage access. Nothing else was removed.";
  } finally {
    els.confirm.disabled = false;
    els.cancel.disabled = false;
  }
}

els.downloaded.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-model-index]");
  if (!button) return;
  const group = displayedDownloaded[Number(button.dataset.modelIndex)];
  if (!group) return;
  const cosNote = group.stores?.includes("cos")
    ? " Shared Cross-Origin Storage files remain managed in your browser or extension settings."
    : "";
  askDelete({
    title: "Delete model?",
    copy: `Delete ${group.title} from this browser? Its demos will need to download it again.${cosNote}`,
    action: async () => {
      const files = await deleteModelGroup(group);
      return `Deleted ${group.title} (${files} cached file${files === 1 ? "" : "s"}).`;
    },
  }, button);
});

els.partials.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-partial-index]");
  if (!button) return;
  const partial = inventory.partials[Number(button.dataset.partialIndex)];
  if (!partial) return;
  askDelete({
    title: "Delete partial download?",
    copy: `Delete ${
      formatBytes(partial.receivedBytes || 0)
    } of resumable download data? A future download will restart from zero.`,
    action: async () => {
      await clearPartial(partial.url);
      return "Deleted the interrupted download.";
    },
  }, button);
});

els.clearAll.addEventListener("click", () => {
  const anyCos = inventory.downloaded.some((g) => g.stores?.includes("cos"));
  const cosNote = anyCos
    ? " Shared Cross-Origin Storage files remain managed in your browser or extension settings."
    : "";
  askDelete({
    title: "Delete all model data?",
    copy: `Delete ${inventory.downloaded.length} downloaded model${
      inventory.downloaded.length === 1 ? "" : "s"
    } and ${inventory.partials.length} interrupted download${
      inventory.partials.length === 1 ? "" : "s"
    }? App files, verified runtimes, and unrelated browser data will be kept.${cosNote}`,
    action: async () => {
      let files = 0;
      for (const group of inventory.downloaded) files += await deleteModelGroup(group);
      for (const partial of inventory.partials) await clearPartial(partial.url);
      return `Deleted all listed model data (${files} cached file${files === 1 ? "" : "s"}).`;
    },
  }, els.clearAll);
});

els.trimLru.addEventListener("click", () => {
  const budgetBytes = Number(els.lruBudget.value) || 1_000_000_000;
  const plan = planLruEviction(inventory.downloaded, { maxBytes: budgetBytes });
  if (!plan.evict.length) return;
  const names = plan.evict.slice(0, 6).map((g) => g.title).join(", ");
  const more = plan.evict.length > 6 ? `, plus ${plan.evict.length - 6} more` : "";
  const evictCos = plan.evict.some((g) => g.stores?.includes("cos"));
  const cosNote = evictCos
    ? " Shared Cross-Origin Storage files remain managed in your browser or extension settings."
    : "";
  askDelete({
    title: `Trim ${plan.evict.length} least-recently-used model${plan.evict.length === 1 ? "" : "s"}?`,
    copy: `Remove ${names}${more} to reclaim ~${formatBytes(plan.reclaimBytes)} and stay under ${formatBytes(budgetBytes)}?${cosNote}`,
    confirmLabel: "Trim oldest models",
    action: async () => {
      let files = 0;
      for (const group of plan.evict) files += await deleteModelGroup(group);
      return `Trimmed ${plan.evict.length} oldest model${
        plan.evict.length === 1 ? "" : "s"
      } (${files} cached file${files === 1 ? "" : "s"}, ~${formatBytes(plan.reclaimBytes)} freed).`;
    },
  }, els.trimLru);
});

els.clearRuntimes.addEventListener("click", () =>
  askDelete({
    title: "Clear verified WASM runtime cache?",
    copy: `Remove ${inventory.runtimeEntries.length} cached runtime files (${formatBytes(inventory.runtimeKnownBytes)})? Models remain cached, and runtimes will re-download and re-verify on next use.`,
    confirmLabel: "Clear runtimes",
    action: async () => {
      let removedCaches = 0;
      if ("caches" in self) {
        const names = await caches.keys();
        for (const name of names) {
          if (isRuntimeCache(name)) {
            await caches.delete(name);
            removedCaches++;
          }
        }
      }
      return `Cleared verified runtime cache (${removedCaches} bucket${removedCaches === 1 ? "" : "s"}).`;
    },
  }, els.clearRuntimes));

els.requestPersist.addEventListener("click", async () => {
  els.requestPersist.disabled = true;
  try {
    const granted = await navigator.storage?.persist?.();
    els.persistStatus.textContent = granted
      ? "✓ Persistent storage granted — cached models are now protected from automatic eviction."
      : "Browser kept storage in best-effort mode (some browsers require bookmarking or frequent visits before granting persistence).";
    if (granted) els.requestPersist.hidden = true;
  } finally {
    els.requestPersist.disabled = false;
  }
});

els.sortSelect.addEventListener("change", () => renderDownloadedList());
els.lruBudget.addEventListener("change", () => updateLruBudgetUi());
els.refresh.addEventListener("click", () => refresh());
els.cancel.addEventListener("click", () => els.dialog.close());
els.confirm.addEventListener("click", runPendingAction);
els.dialog.addEventListener("close", () => {
  pendingAction = null;
  returnFocus?.focus();
  returnFocus = null;
});

refresh();
