// lib/site-shell.js — Unified Global Site Shell for Web AI Showcase.
//
// modern-web-guidance consulted (npx -y modern-web-guidance@latest): html (semantic landmarks,
// native [popover] + Invoker Commands with progressive fallback, clean standalone PWA chrome).
//
// Progressively renders or enhances `.site-shell-bar` across hub pages:
//   • Crisp 5-item primary navigation (Showcases · Models · Workflows · Compare · Storage)
//   • Global ⌘K / Ctrl+K / `/` Command Palette trigger (lib/command-palette.js)
//   • Live Device & Storage quick badge using native `[popover]` + Invoker Commands
//     (`commandfor` / `command="toggle-popover"`) with feature-detected fallback
//   • Responsive mobile `[popover]` navigation drawer (>= 44px touch targets, 0 wrapping)
// Zero external dependencies, safe DOM construction only, all hrefs verified via lib/safe-url.js.

import { safeSourceHref } from "./safe-url.js";
import { listValidationRecords, settleWithin, storageEstimate } from "./model-cache.js";
import { mountCommandPalette, normalizeRootPrefix } from "./command-palette.js";
import { isCrossOriginStorageSupported } from "./cross-origin-storage.mjs";

/** Five crisp primary site destinations. */
export const PRIMARY_NAV_ITEMS = Object.freeze([
  Object.freeze({ id: "showcases", label: "Showcases", href: "showcases/", aliases: [] }),
  Object.freeze({ id: "models", label: "Models", href: "explore/", aliases: ["explore"] }),
  Object.freeze({ id: "workflows", label: "Workflows", href: "workflows/", aliases: [] }),
  Object.freeze({ id: "compare", label: "Compare", href: "compare/", aliases: ["arena"] }),
  Object.freeze({ id: "storage", label: "Storage", href: "storage/", aliases: [] }),
]);

/** Secondary engineering and hub links tucked inside the Device/Storage & Mobile popovers. */
export const SECONDARY_LINKS = Object.freeze([
  Object.freeze({ id: "newsletter", label: "Newsletter & Ideas", href: "newsletter/" }),
  Object.freeze({ id: "builtin-ai", label: "Chrome Built-in AI", href: "builtin-ai/" }),
  Object.freeze({ id: "architecture", label: "Architecture", href: "architecture/" }),
  Object.freeze({ id: "image-credits", label: "Image credits", href: "image-credits/" }),
  Object.freeze({ id: "home", label: "All models directory", href: "" }),
]);

/**
 * Resolve a site-root-relative path against `rootPrefix` and verify it through lib/safe-url.js.
 * Returns a safe relative href string (or "./" for root with empty prefix) or null if unsafe.
 */
export function resolveShellHref(relativePath, rootPrefix = "", base) {
  if (typeof relativePath !== "string") return null;
  const raw = relativePath.trim();
  if (/^[a-z][a-z\d+.-]*:/i.test(raw) || /^[\\/]{2}/.test(raw) || raw.includes("\\")) return null;
  const prefix = normalizeRootPrefix(rootPrefix);
  const cleanRel = raw.replace(/^\/+/, "");
  const joined = cleanRel ? `${prefix}${cleanRel}` : (prefix || "./");
  const resolvedBase = base ??
    (typeof document !== "undefined" && document.baseURI ? document.baseURI : "https://webai.show/");
  const verified = safeSourceHref(joined, resolvedBase);
  if (!verified) return null;
  try {
    if (new URL(verified).origin !== new URL(resolvedBase).origin) return null;
  } catch {
    return null;
  }
  return joined;
}

/** Check whether an item matches the `active` route id or one of its aliases. */
export function isNavItemActive(item, active) {
  if (!item || typeof active !== "string" || !active.trim()) return false;
  const norm = active.trim().toLowerCase();
  if (item.id === norm) return true;
  return Array.isArray(item.aliases) && item.aliases.includes(norm);
}

/** Feature-detect Invoker Commands (`commandfor` / `command`) on HTMLButtonElement.prototype. */
export function supportsInvokerCommands(proto = globalThis.HTMLButtonElement?.prototype) {
  return Boolean(proto && "commandForElement" in proto);
}

/** Feature-detect native Popover API on HTMLElement.prototype. */
export function supportsNativePopover(proto = globalThis.HTMLElement?.prototype) {
  return Boolean(proto && "popover" in proto);
}

function syncPopoverExpanded(doc, popoverId, isOpen) {
  if (!doc || !popoverId) return;
  const triggers = doc.querySelectorAll?.("[commandfor]") || [];
  for (const btn of triggers) {
    if (btn.getAttribute?.("commandfor") === popoverId) {
      btn.setAttribute("aria-expanded", isOpen ? "true" : "false");
    }
  }
}

/**
 * Progressive fallback for Invoker Commands (`commandfor` / `command`) and legacy Popovers.
 * Also attaches `toggle` listeners to synchronize `aria-expanded` on trigger buttons.
 * Returns a cleanup function.
 */
export function setupInvokerFallback(
  rootDoc = globalThis.document,
  {
    hasNativeInvokers = supportsInvokerCommands(),
    hasNativePopover = supportsNativePopover(),
  } = {},
) {
  if (!rootDoc || typeof rootDoc.addEventListener !== "function") return () => {};
  const cleanups = [];

  const setFallbackOpen = (target, open) => {
    if (open) {
      target.classList.add(":popover-open");
      target.removeAttribute("hidden");
    } else {
      target.classList.remove(":popover-open");
      target.setAttribute("hidden", "");
    }
    syncPopoverExpanded(rootDoc, target.id, open);
  };

  if (!hasNativePopover) {
    const popovers = rootDoc.querySelectorAll?.("[popover]") || [];
    for (const p of popovers) {
      if (!p.classList.contains(":popover-open")) p.setAttribute("hidden", "");
    }
  }

  if (!hasNativeInvokers) {
    const onClick = (event) => {
      const path = typeof event.composedPath === "function" ? event.composedPath() : [event.target];
      const button = path.find((el) => typeof el?.matches === "function" && el.matches("button[commandfor]"));
      if (!button) return;
      const targetId = button.getAttribute("commandfor");
      const command = button.getAttribute("command");
      const target = targetId ? rootDoc.getElementById?.(targetId) : null;
      if (!target || !command) return;

      if (command === "toggle-popover") {
        if (hasNativePopover && typeof target.togglePopover === "function") {
          target.togglePopover();
        } else {
          const isOpen = target.classList.contains(":popover-open");
          setFallbackOpen(target, !isOpen);
        }
      } else if (command === "show-popover") {
        if (hasNativePopover && typeof target.showPopover === "function") {
          target.showPopover();
        } else {
          setFallbackOpen(target, true);
        }
      } else if (command === "hide-popover") {
        if (hasNativePopover && typeof target.hidePopover === "function") {
          target.hidePopover();
        } else {
          setFallbackOpen(target, false);
        }
      } else if (command === "show-modal" && typeof target.showModal === "function") {
        target.showModal();
      } else if (command === "close" && typeof target.close === "function") {
        target.close();
      }
    };
    rootDoc.addEventListener("click", onClick);
    cleanups.push(() => rootDoc.removeEventListener?.("click", onClick));

    if (!hasNativePopover) {
      const onKeydown = (event) => {
        if (event.key !== "Escape") return;
        const openPopovers = rootDoc.querySelectorAll?.("[popover].\\:popover-open") || [];
        for (const p of openPopovers) setFallbackOpen(p, false);
      };
      rootDoc.addEventListener("keydown", onKeydown);
      cleanups.push(() => rootDoc.removeEventListener?.("keydown", onKeydown));
    }
  }

  // Keep trigger aria-expanded synchronized with native popover toggle events.
  const popovers = rootDoc.querySelectorAll?.("[popover]") || [];
  for (const pop of popovers) {
    const onToggle = (event) => {
      syncPopoverExpanded(rootDoc, pop.id, event.newState === "open");
    };
    pop.addEventListener("toggle", onToggle);
    cleanups.push(() => pop.removeEventListener?.("toggle", onToggle));
  }

  return () => {
    for (const fn of cleanups) fn();
  };
}

/**
 * Probe local browser AI capabilities and cached-model summary without stalling page load.
 * Never throws; degrades honestly when WebGPU, IndexedDB, or StorageManager is absent.
 */
export async function probeDeviceSummary({
  navigatorObj = globalThis.navigator,
  crossOriginIsolated = Boolean(globalThis.crossOriginIsolated),
  listRecords = listValidationRecords,
  estimateStorage = () => storageEstimate(600),
} = {}) {
  let webgpu = false;
  if (navigatorObj && "gpu" in navigatorObj && typeof navigatorObj.gpu?.requestAdapter === "function") {
    try {
      const adapter = await settleWithin(navigatorObj.gpu.requestAdapter(), 1200, "WebGPU probe");
      webgpu = adapter != null;
    } catch {
      webgpu = false;
    }
  }

  let cachedModels = 0;
  try {
    const records = await settleWithin(listRecords(), 600, "Cache record count");
    if (Array.isArray(records)) cachedModels = records.length;
  } catch {
    cachedModels = 0;
  }

  let storageUsageMB = null;
  let storageQuotaMB = null;
  try {
    const est = await estimateStorage();
    if (est && Number.isFinite(est.usage) && Number.isFinite(est.quota)) {
      storageUsageMB = Math.round(est.usage / 1e6);
      storageQuotaMB = Math.round(est.quota / 1e6);
    }
  } catch {
    /* optional storage metric */
  }

  return {
    backend: webgpu ? "webgpu" : "wasm",
    backendLabel: webgpu ? "WebGPU" : "WASM CPU",
    threadedWasm: Boolean(crossOriginIsolated),
    cachedModels,
    storageUsageMB,
    storageQuotaMB,
    crossOriginStorage: isCrossOriginStorageSupported(navigatorObj),
  };
}

function createSafeLink(label, relativePath, rootPrefix, baseHref, { active = false, className = "" } = {}) {
  const a = document.createElement("a");
  if (className) a.className = className;
  a.textContent = label;
  const safeHref = resolveShellHref(relativePath, rootPrefix, baseHref);
  if (safeHref) a.href = safeHref;
  if (active) a.setAttribute("aria-current", "page");
  return a;
}

function buildPopoverHeader(titleText, popoverId) {
  const head = document.createElement("div");
  head.className = "shell-popover-head";

  const title = document.createElement("p");
  title.className = "shell-popover-title";
  title.textContent = titleText;

  const close = document.createElement("button");
  close.type = "button";
  close.className = "secondary shell-popover-close";
  close.setAttribute("commandfor", popoverId);
  close.setAttribute("command", "hide-popover");
  close.setAttribute("aria-label", `Close ${titleText}`);
  close.textContent = "×";

  head.append(title, close);
  return head;
}

function buildDevicePopover(rootPrefix, baseHref) {
  const pop = document.createElement("div");
  pop.id = "webai-device-popover";
  pop.className = "shell-popover";
  pop.setAttribute("popover", "auto");
  pop.setAttribute("aria-label", "Device capabilities and local model storage");

  pop.append(buildPopoverHeader("Device & Local Cache", pop.id));

  const dl = document.createElement("dl");
  dl.className = "shell-popover-dl";

  const rows = [
    ["Acceleration", "backend", "Checking…"],
    ["WASM Threads", "threads", "Checking…"],
    ["Cached models", "cached", "0 validated"],
    ["Shared cache", "cos", "Checking…"],
    ["Origin storage", "storage", "Unavailable"],
  ];
  for (const [label, field, initial] of rows) {
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.dataset.deviceField = field;
    dd.textContent = initial;
    dl.append(dt, dd);
  }
  pop.append(dl);

  const links = document.createElement("div");
  links.className = "shell-popover-links";
  links.append(createSafeLink("Manage downloaded models →", "storage/", rootPrefix, baseHref));
  for (const item of SECONDARY_LINKS) {
    links.append(createSafeLink(item.label, item.href, rootPrefix, baseHref));
  }
  pop.append(links);
  return pop;
}

function buildMobileNavPopover(active, rootPrefix, baseHref) {
  const pop = document.createElement("nav");
  pop.id = "webai-mobile-nav-popover";
  pop.className = "shell-popover";
  pop.setAttribute("popover", "auto");
  pop.setAttribute("aria-label", "Mobile navigation");

  pop.append(buildPopoverHeader("Navigate", pop.id));

  const primary = document.createElement("div");
  primary.className = "shell-popover-links";
  for (const item of PRIMARY_NAV_ITEMS) {
    primary.append(
      createSafeLink(item.label, item.href, rootPrefix, baseHref, {
        active: isNavItemActive(item, active),
      }),
    );
  }
  pop.append(primary);

  const secondary = document.createElement("div");
  secondary.className = "shell-popover-links";
  for (const item of SECONDARY_LINKS) {
    secondary.append(
      createSafeLink(item.label, item.href, rootPrefix, baseHref, {
        active: isNavItemActive(item, active),
      }),
    );
  }
  pop.append(secondary);
  return pop;
}

function renderShellDom(bar, { active, rootPrefix, brandHref, baseHref }) {
  const inner = document.createElement("div");
  inner.className = "site-shell-inner";

  const brand = document.createElement("a");
  brand.className = "site-shell-brand";
  const resolvedBrandHref = resolveShellHref(brandHref ?? "", rootPrefix, baseHref);
  if (resolvedBrandHref) brand.href = resolvedBrandHref;
  if (active === "home") brand.setAttribute("aria-current", "page");

  const mark = document.createElement("span");
  mark.className = "site-shell-brand-mark";
  mark.setAttribute("aria-hidden", "true");
  mark.textContent = "AI";

  const brandText = document.createElement("span");
  brandText.textContent = "webai.show";
  brand.append(mark, brandText);

  const nav = document.createElement("nav");
  nav.className = "site-shell-nav";
  nav.setAttribute("aria-label", "Primary");
  for (const item of PRIMARY_NAV_ITEMS) {
    nav.append(
      createSafeLink(item.label, item.href, rootPrefix, baseHref, {
        active: isNavItemActive(item, active),
      }),
    );
  }

  const actions = document.createElement("div");
  actions.className = "site-shell-actions";

  const searchBtn = document.createElement("button");
  searchBtn.type = "button";
  searchBtn.className = "site-shell-search";
  searchBtn.dataset.cmdTrigger = "true";
  searchBtn.setAttribute("aria-label", "Search models, showcases, and workflows (⌘K)");

  const searchLabel = document.createElement("span");
  searchLabel.className = "site-shell-search-label";
  searchLabel.textContent = "Search";

  const kbd = document.createElement("kbd");
  kbd.className = "shell-kbd";
  kbd.textContent = "⌘K";
  searchBtn.append(searchLabel, kbd);

  const badgeBtn = document.createElement("button");
  badgeBtn.type = "button";
  badgeBtn.className = "site-shell-badge";
  badgeBtn.dataset.gpu = "checking";
  badgeBtn.setAttribute("commandfor", "webai-device-popover");
  badgeBtn.setAttribute("command", "toggle-popover");
  badgeBtn.setAttribute("aria-expanded", "false");
  badgeBtn.setAttribute("aria-controls", "webai-device-popover");
  badgeBtn.setAttribute("aria-label", "Device capabilities and local cache status");

  const dot = document.createElement("span");
  dot.className = "site-shell-dot";
  dot.setAttribute("aria-hidden", "true");

  const gpuText = document.createElement("span");
  gpuText.dataset.deviceBadgeBackend = "true";
  gpuText.textContent = "Local";

  const cacheText = document.createElement("span");
  cacheText.className = "site-shell-badge-cache";
  cacheText.dataset.deviceBadgeCache = "true";
  cacheText.textContent = "· 0 cached";
  badgeBtn.append(dot, gpuText, cacheText);

  const menuBtn = document.createElement("button");
  menuBtn.type = "button";
  menuBtn.className = "site-shell-menu-btn";
  menuBtn.setAttribute("commandfor", "webai-mobile-nav-popover");
  menuBtn.setAttribute("command", "toggle-popover");
  menuBtn.setAttribute("aria-expanded", "false");
  menuBtn.setAttribute("aria-controls", "webai-mobile-nav-popover");
  menuBtn.setAttribute("aria-label", "Open navigation menu");
  menuBtn.textContent = "Menu";

  actions.append(searchBtn, badgeBtn, menuBtn);
  inner.append(brand, nav, actions);
  bar.replaceChildren(inner);
}

/**
 * Progressively render or enhance the unified `.site-shell-bar` navigation bar,
 * live Device/Storage quick badge popover, mobile drawer popover, and ⌘K Command Palette.
 */
export function mountSiteShell({
  mount,
  active = "",
  rootPrefix = "",
  enablePalette = true,
  brandHref,
  baseHref,
  paletteOptions = {},
  deviceProbe = probeDeviceSummary,
} = {}) {
  if (typeof document === "undefined" || !document.body) {
    return {
      bar: null,
      palette: null,
      refreshDevice: async () => null,
      destroy: () => {},
    };
  }

  const prefix = normalizeRootPrefix(rootPrefix);
  let bar = mount ?? document.querySelector("[data-site-shell], .site-shell-bar, .site-bar");
  let createdBar = false;
  if (!bar) {
    const hasTopLevelHeader = [...(document.body.children || [])].some(
      (el) => String(el.tagName || "").toUpperCase() === "HEADER",
    );
    bar = document.createElement(hasTopLevelHeader ? "div" : "header");
    bar.className = "site-shell-bar";
    bar.dataset.siteShell = "mounted";
    const skipLink = document.body.querySelector(".skip-link");
    if (skipLink && skipLink.nextSibling) {
      document.body.insertBefore(bar, skipLink.nextSibling);
    } else if (skipLink) {
      document.body.append(bar);
    } else {
      document.body.prepend(bar);
    }
    createdBar = true;
  } else {
    bar.classList.add("site-shell-bar");
    bar.dataset.siteShell = "enhanced";
  }

  const createdPopovers = [];
  if (bar.children.length === 0) {
    renderShellDom(bar, { active, rootPrefix: prefix, brandHref, baseHref });
  } else if (active) {
    // Progressive enhancement of declarative markup: synchronize aria-current="page".
    for (const link of bar.querySelectorAll(".site-shell-nav a")) {
      const id = link.dataset.navId || link.textContent.trim().toLowerCase();
      const matched = PRIMARY_NAV_ITEMS.find((it) => it.id === id && isNavItemActive(it, active));
      if (matched) link.setAttribute("aria-current", "page");
      else if (link.getAttribute("aria-current") === "page" && id !== active) {
        link.removeAttribute("aria-current");
      }
    }
  }

  let devicePopover = document.getElementById("webai-device-popover");
  if (!devicePopover) {
    devicePopover = buildDevicePopover(prefix, baseHref);
    document.body.append(devicePopover);
    createdPopovers.push(devicePopover);
  }

  let mobilePopover = document.getElementById("webai-mobile-nav-popover");
  if (!mobilePopover) {
    mobilePopover = buildMobileNavPopover(active, prefix, baseHref);
    document.body.append(mobilePopover);
    createdPopovers.push(mobilePopover);
  }

  const cleanupInvokers = setupInvokerFallback(document);

  const triggers = [...bar.querySelectorAll("[data-cmd-trigger], .site-shell-search")];
  const palette = enablePalette
    ? mountCommandPalette({ rootPrefix: prefix, triggers, baseHref, ...paletteOptions })
    : null;

  let destroyed = false;
  async function refreshDevice() {
    let summary = null;
    try {
      summary = await deviceProbe();
    } catch {
      return null;
    }
    if (destroyed || !summary) return summary;

    const badge = bar.querySelector(".site-shell-badge");
    if (badge) {
      badge.dataset.gpu = summary.backend;
      const backendSpan = badge.querySelector("[data-device-badge-backend]");
      if (backendSpan) backendSpan.textContent = summary.backend === "webgpu" ? "GPU" : "WASM";
      const cacheSpan = badge.querySelector("[data-device-badge-cache]");
      if (cacheSpan) cacheSpan.textContent = `· ${summary.cachedModels} cached`;
    }

    const setField = (field, text) => {
      const el = devicePopover?.querySelector(`[data-device-field="${field}"]`);
      if (el) el.textContent = text;
    };
    setField("backend", summary.backendLabel);
    setField("threads", summary.threadedWasm ? "Threaded (SAB)" : "Single-thread");
    setField("cached", `${summary.cachedModels} validated`);
    setField(
      "cos",
      summary.crossOriginStorage ? "Cross-Origin Storage" : "Origin-local",
    );
    setField(
      "storage",
      summary.storageUsageMB != null && summary.storageQuotaMB != null
        ? `${summary.storageUsageMB} MB / ${summary.storageQuotaMB} MB`
        : "Unavailable",
    );
    return summary;
  }

  void refreshDevice();

  return {
    bar,
    palette,
    refreshDevice,
    destroy() {
      destroyed = true;
      cleanupInvokers();
      palette?.destroy?.();
      for (const pop of createdPopovers) pop.remove?.();
      if (createdBar) bar.remove?.();
    },
  };
}

/**
 * Progressively enhance a Signature Showcase `.studio-bar`:
 *   • Wires `setupInvokerFallback()` for declarative `commandfor` / `command="toggle-popover"`
 *     and `command="hide-popover"` controls plus `aria-expanded` synchronization.
 *   • When running on a standalone subdomain (`data-host-mode="standalone"` injected by
 *     `worker.mjs`), hides the "Standalone App ↗" popover trigger and reveals the verified
 *     "Standalone PWA · webai.show ↗" link back to the main showcase.
 */
export function initStudioBar({
  doc = globalThis.document,
  hostMode,
  invokerOptions,
} = {}) {
  if (!doc || typeof doc.querySelectorAll !== "function") {
    return { isStandalone: false, destroy: () => {} };
  }

  const resolvedHostMode = String(
    hostMode ??
      doc.documentElement?.dataset?.hostMode ??
      doc.documentElement?.getAttribute?.("data-host-mode") ??
      "",
  )
    .trim()
    .toLowerCase();
  const isStandalone = resolvedHostMode === "standalone";

  const triggers = [...(doc.querySelectorAll("[data-studio-standalone-trigger]") || [])];
  const standaloneLinks = [...(doc.querySelectorAll("[data-studio-standalone-link]") || [])];
  const studioPills = [...(doc.querySelectorAll(".studio-pills") || [])];

  for (const el of studioPills) {
    if (isStandalone) {
      el.setAttribute("hidden", "");
      el.hidden = true;
    } else {
      el.removeAttribute("hidden");
      el.hidden = false;
    }
  }

  for (const btn of triggers) {
    if (isStandalone) {
      btn.setAttribute("hidden", "");
      btn.hidden = true;
      btn.setAttribute("aria-expanded", "false");
      const targetId = btn.getAttribute("commandfor");
      const pop = targetId ? doc.getElementById?.(targetId) : null;
      if (pop) {
        if (typeof pop.hidePopover === "function") {
          try {
            pop.hidePopover();
          } catch {
            /* popover not open */
          }
        }
        pop.classList?.remove(":popover-open");
        pop.setAttribute("hidden", "");
        pop.hidden = true;
      }
    } else {
      btn.removeAttribute("hidden");
      btn.hidden = false;
    }
  }

  for (const link of standaloneLinks) {
    if (isStandalone) {
      const rawHref = link.getAttribute("href") || "";
      const verified = safeSourceHref(rawHref, "https://webai.show/");
      if (verified) {
        link.removeAttribute("hidden");
        link.hidden = false;
      } else {
        link.setAttribute("hidden", "");
        link.hidden = true;
      }
    } else {
      link.setAttribute("hidden", "");
      link.hidden = true;
    }
  }

  const cleanupInvokers = setupInvokerFallback(doc, invokerOptions);

  return {
    isStandalone,
    destroy() {
      cleanupInvokers();
    },
  };
}
