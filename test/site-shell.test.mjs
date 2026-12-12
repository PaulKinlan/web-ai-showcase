// Browser-free unit & contract tests for Wave 9 Shard 1:
//   • public/styles.css design-system upgrades (zero raw hex outside :root, sticky frosted .ladder-nav,
//     compact ready .model-loader, .site-shell-bar, dialog.cmd-palette, subgrid, scroll-driven gating,
//     body.app-shell studio layout)
//   • lib/site-shell.js (5-item nav, safe URLs, device probe, Invoker/Popover fallback, zero .innerHTML)
//   • lib/command-palette.js (curated showcases, lazy data load, ranking, shortcuts, ARIA listbox,
//     Safari/Firefox backdrop-click fallback, zero .innerHTML)
//   • lib/model-loader.js (compact ready state keeping Release from memory directly clickable, Details &
//     Memory disclosure, safe DOM with zero .innerHTML)

import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  attachDialogBackdropFallback,
  filterPaletteItems,
  HUB_DESTINATIONS,
  isEditableTarget,
  mountCommandPalette,
  normalizeModelItem,
  normalizeRootPrefix,
  normalizeWorkflowItem,
  resolvePaletteHref,
  shouldTriggerPaletteShortcut,
  SIGNATURE_SHOWCASES,
  stepActiveIndex,
  supportsClosedBy,
} from "../lib/command-palette.js";
import {
  initStudioBar,
  isNavItemActive,
  mountSiteShell,
  PRIMARY_NAV_ITEMS,
  probeDeviceSummary,
  resolveShellHref,
  SECONDARY_LINKS,
  setupInvokerFallback,
  supportsInvokerCommands,
  supportsNativePopover,
} from "../lib/site-shell.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const STYLES_CSS = readFileSync(join(ROOT, "public", "styles.css"), "utf8");
const SITE_SHELL_SRC = readFileSync(join(ROOT, "lib", "site-shell.js"), "utf8");
const PALETTE_SRC = readFileSync(join(ROOT, "lib", "command-palette.js"), "utf8");
const LOADER_SRC = readFileSync(join(ROOT, "lib", "model-loader.js"), "utf8");

function stripComments(css) {
  return css.replace(/\/\*[\s\S]*?\*\//g, "");
}

function extractBalancedBlock(text, openBraceIndex) {
  let depth = 0;
  for (let i = openBraceIndex; i < text.length; i++) {
    if (text[i] === "{") depth++;
    else if (text[i] === "}") {
      depth--;
      if (depth === 0) return { body: text.slice(openBraceIndex + 1, i), end: i + 1 };
    }
  }
  throw new Error("Unbalanced CSS braces");
}

// ── Minimal browser-free DOM mock for behavioral tests ──────────────────────────────────────────

class FakeClassList {
  #set = new Set();
  #el;
  constructor(el) {
    this.#el = el;
  }
  syncFromString(str) {
    this.#set = new Set(String(str || "").trim().split(/\s+/).filter(Boolean));
  }
  #commit() {
    this.#el._attrs.set("class", [...this.#set].join(" "));
  }
  add(...cls) {
    for (const c of cls) if (c) this.#set.add(c);
    this.#commit();
  }
  remove(...cls) {
    for (const c of cls) this.#set.delete(c);
    this.#commit();
  }
  toggle(c, force) {
    if (force === true) this.#set.add(c);
    else if (force === false) this.#set.delete(c);
    else if (this.#set.has(c)) this.#set.delete(c);
    else this.#set.add(c);
    this.#commit();
    return this.#set.has(c);
  }
  contains(c) {
    return this.#set.has(c);
  }
}

class FakeElement {
  constructor(tagName, ownerDocument) {
    this.tagName = tagName.toUpperCase();
    this.ownerDocument = ownerDocument;
    this.parentNode = null;
    this.children = [];
    this.childNodes = [];
    this._attrs = new Map();
    this.classList = new FakeClassList(this);
    this._listeners = new Map();
    this.hidden = false;
    this.value = "";
    this.open = false;
    this.type = "";
    this.tabIndex = 0;
    this.dataset = new Proxy({}, {
      get: (_, prop) => {
        const attr = "data-" + String(prop).replace(/[A-Z]/g, (m) => "-" + m.toLowerCase());
        return this._attrs.get(attr);
      },
      set: (_, prop, val) => {
        const attr = "data-" + String(prop).replace(/[A-Z]/g, (m) => "-" + m.toLowerCase());
        this._attrs.set(attr, String(val));
        return true;
      },
    });
    if (this.tagName === "MODEL-DOWNLOAD-STATUS") {
      this.snapshot = null;
      this.reset = () => {
        this.snapshot = null;
      };
      this.update = (snap) => {
        this.snapshot = snap;
      };
    }
  }
  get id() {
    return this._attrs.get("id") || "";
  }
  set id(v) {
    this._attrs.set("id", String(v));
  }
  get className() {
    return this._attrs.get("class") || "";
  }
  set className(v) {
    this.classList.syncFromString(v);
    this._attrs.set("class", String(v));
  }
  get href() {
    return this._attrs.get("href") || "";
  }
  set href(v) {
    this._attrs.set("href", String(v));
  }
  get isConnected() {
    let cur = this;
    while (cur) {
      if (cur === this.ownerDocument?.body) return true;
      cur = cur.parentNode;
    }
    return false;
  }
  get nextSibling() {
    if (!this.parentNode) return null;
    const idx = this.parentNode.children.indexOf(this);
    return idx >= 0 ? this.parentNode.children[idx + 1] ?? null : null;
  }
  get textContent() {
    return this.childNodes.map((n) => (typeof n === "string" ? n : n.textContent)).join("");
  }
  set textContent(v) {
    for (const c of this.children) c.parentNode = null;
    this.children = [];
    this.childNodes = v === "" || v == null ? [] : [String(v)];
  }
  setAttribute(name, value) {
    const val = String(value);
    this._attrs.set(name, val);
    if (name === "class") this.classList.syncFromString(val);
    if (name === "hidden") this.hidden = true;
    if (name === "open") this.open = true;
  }
  getAttribute(name) {
    return this._attrs.has(name) ? this._attrs.get(name) : null;
  }
  hasAttribute(name) {
    return this._attrs.has(name);
  }
  removeAttribute(name) {
    this._attrs.delete(name);
    if (name === "hidden") this.hidden = false;
    if (name === "open") this.open = false;
  }
  append(...nodes) {
    for (const n of nodes) {
      if (n == null) continue;
      if (n.isFragment) {
        this.append(...n.childNodes);
        continue;
      }
      if (typeof n === "string") {
        this.childNodes.push(n);
      } else {
        if (n.parentNode) n.remove();
        n.parentNode = this;
        this.children.push(n);
        this.childNodes.push(n);
      }
    }
  }
  prepend(...nodes) {
    for (let i = nodes.length - 1; i >= 0; i--) {
      const n = nodes[i];
      if (typeof n === "string") {
        this.childNodes.unshift(n);
      } else if (n) {
        if (n.parentNode) n.remove();
        n.parentNode = this;
        this.children.unshift(n);
        this.childNodes.unshift(n);
      }
    }
  }
  insertBefore(node, ref) {
    if (!ref) {
      this.append(node);
      return node;
    }
    if (node.parentNode) node.remove();
    node.parentNode = this;
    const idx = this.children.indexOf(ref);
    const nodeIdx = this.childNodes.indexOf(ref);
    if (idx >= 0) this.children.splice(idx, 0, node);
    else this.children.push(node);
    if (nodeIdx >= 0) this.childNodes.splice(nodeIdx, 0, node);
    else this.childNodes.push(node);
    return node;
  }
  replaceChildren(...nodes) {
    for (const c of this.children) c.parentNode = null;
    this.children = [];
    this.childNodes = [];
    this.append(...nodes);
  }
  remove() {
    if (!this.parentNode) return;
    this.parentNode.children = this.parentNode.children.filter((c) => c !== this);
    this.parentNode.childNodes = this.parentNode.childNodes.filter((c) => c !== this);
    this.parentNode = null;
  }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }
  removeEventListener(type, fn) {
    this._listeners.get(type)?.delete(fn);
  }
  dispatchEvent(event) {
    event.target = event.target ?? this;
    event.currentTarget = this;
    if (typeof event.preventDefault !== "function") {
      event.defaultPrevented = false;
      event.preventDefault = () => {
        event.defaultPrevented = true;
      };
    }
    for (const fn of [...(this._listeners.get(event.type) || [])]) fn(event);
    return !event.defaultPrevented;
  }
  click() {
    this.dispatchEvent({ type: "click", target: this, clientX: 0, clientY: 0 });
  }
  focus() {
    if (this.ownerDocument) this.ownerDocument.activeElement = this;
  }
  select() {}
  scrollIntoView() {}
  showModal() {
    this.open = true;
    this._attrs.set("open", "");
  }
  close() {
    if (!this.open) return;
    this.open = false;
    this._attrs.delete("open");
    this.dispatchEvent({ type: "close", target: this });
  }
  matches(selector) {
    return selector
      .split(",")
      .map((s) => s.trim())
      .some((part) => this._matchesSimple(part));
  }
  _matchesSimple(sel) {
    // Support simple tag, #id, .class, [attr], [attr="val"] combinations.
    let rest = sel.replace(/\\:/g, ":");
    const attrMatches = [...rest.matchAll(/\[([^\]=]+)(?:="([^"]*)")?\]/g)];
    for (const m of attrMatches) {
      const [, attr, val] = m;
      if (val !== undefined) {
        if (this.getAttribute(attr) !== val) return false;
      } else if (!this.hasAttribute(attr)) {
        return false;
      }
    }
    rest = rest.replace(/\[[^\]]+\]/g, "");
    const idMatch = rest.match(/#([a-z0-9_-]+)/i);
    if (idMatch && this.id !== idMatch[1]) return false;
    rest = rest.replace(/#[a-z0-9_-]+/gi, "");
    const classes = [...rest.matchAll(/\.([a-z0-9_:-]+)/gi)].map((m) => m[1]);
    for (const cls of classes) {
      if (!this.classList.contains(cls)) return false;
    }
    rest = rest.replace(/\.[a-z0-9_:-]+/gi, "");
    if (rest && this.tagName !== rest.toUpperCase()) return false;
    return true;
  }
  _matchesChain(selector) {
    const groups = selector.split(",").map((s) => s.trim()).filter(Boolean);
    return groups.some((group) => {
      const parts = group.split(/\s+/);
      if (!this._matchesSimple(parts.at(-1))) return false;
      let cur = this.parentNode;
      for (let i = parts.length - 2; i >= 0; i--) {
        while (cur && !cur._matchesSimple(parts[i])) cur = cur.parentNode;
        if (!cur) return false;
        cur = cur.parentNode;
      }
      return true;
    });
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (node) => {
      for (const child of node.children) {
        if (child._matchesChain(selector)) out.push(child);
        walk(child);
      }
    };
    walk(this);
    return out;
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }
  closest(selector) {
    let cur = this;
    while (cur) {
      if (cur._matchesChain(selector)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
}

function createFakeDocument(baseURI = "https://webai.show/") {
  const listeners = new Map();
  const doc = {
    baseURI,
    activeElement: null,
    createElement(tag) {
      return new FakeElement(tag, doc);
    },
    createDocumentFragment() {
      return {
        isFragment: true,
        childNodes: [],
        append(...nodes) {
          this.childNodes.push(...nodes);
        },
      };
    },
    getElementById(id) {
      return doc.body.querySelector(`#${id}`);
    },
    querySelector(sel) {
      return doc.body.querySelector(sel);
    },
    querySelectorAll(sel) {
      return doc.body.querySelectorAll(sel);
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      listeners.get(type)?.delete(fn);
    },
    dispatchEvent(event) {
      for (const fn of [...(listeners.get(event.type) || [])]) fn(event);
    },
  };
  doc.body = new FakeElement("body", doc);
  return doc;
}

async function withFakeDom(baseURI, fn) {
  const prevDoc = globalThis.document;
  const prevHtmlEl = globalThis.HTMLElement;
  const doc = createFakeDocument(baseURI);
  globalThis.document = doc;
  globalThis.HTMLElement = FakeElement;
  try {
    return await fn(doc);
  } finally {
    if (prevDoc === undefined) delete globalThis.document;
    else globalThis.document = prevDoc;
    if (prevHtmlEl === undefined) delete globalThis.HTMLElement;
    else globalThis.HTMLElement = prevHtmlEl;
  }
}

// ── 1. Design System & CSS Invariants ───────────────────────────────────────────────────────────

test("public/styles.css contains ZERO raw hex literals outside light and dark :root token blocks", () => {
  const css = stripComments(STYLES_CSS);
  const darkMatch = /@media\s*\(\s*prefers-color-scheme\s*:\s*dark\s*\)\s*\{/i.exec(css);
  assert.ok(darkMatch, "expected dark media block");
  const darkBlock = extractBalancedBlock(css, darkMatch.index + darkMatch[0].length - 1);
  const beforeDark = css.slice(0, darkMatch.index);
  const lightRootMatch = /:root\s*\{/.exec(beforeDark);
  assert.ok(lightRootMatch, "expected light :root block");
  const lightBlock = extractBalancedBlock(beforeDark, lightRootMatch.index + lightRootMatch[0].length - 1);

  const outsideRoot =
    beforeDark.slice(0, lightRootMatch.index) +
    beforeDark.slice(lightBlock.end) +
    css.slice(darkBlock.end);

  const hexes = outsideRoot.match(/#[0-9a-f]{3,8}\b/gi) || [];
  assert.deepEqual(hexes, [], `raw hex colors found outside :root tokens: ${hexes.join(", ")}`);
});

test("public/styles.css ships sticky frosted .ladder-nav, compact ready loader, shell, palette, subgrid, and app-shell", () => {
  const css = stripComments(STYLES_CSS);
  // Sticky frosted .ladder-nav + scroll-state progressive enhancement
  assert.match(css, /:where\(\.ladder-nav\)\s*\{[\s\S]*position:\s*sticky;[\s\S]*top:\s*0;[\s\S]*z-index:\s*30;[\s\S]*backdrop-filter:\s*blur\(10px\);/);
  assert.match(css, /@supports\s*\(container-type:\s*scroll-state\)/);

  // Compact single-row ready .model-loader + .loader-details + hidden head guard
  assert.match(css, /\.model-loader\s+\.loader-ready-head\[hidden\]\s*\{\s*display:\s*none;\s*\}/);
  assert.match(css, /\.model-loader\[data-state="ready"\]\s*\{[\s\S]*display:\s*flex;[\s\S]*flex-wrap:\s*wrap;[\s\S]*align-items:\s*center;/);
  assert.match(css, /\.model-loader\s+\.loader-details-toggle/);

  // Unified site shell + popovers + command palette top-layer transitions
  assert.match(css, /:where\(\.site-shell-bar,\s*\.site-bar\)/);
  assert.match(css, /\.shell-popover\[popover\],\s*\.studio-popover\[popover\]\s*\{[\s\S]*position:\s*fixed;/);
  assert.match(css, /dialog\.cmd-palette/);
  assert.match(css, /@starting-style/);
  assert.match(css, /transition-behavior:\s*allow-discrete;/);
  assert.match(css, /transition-property:[^;]*overlay/);
  assert.match(css, /:is\(:popover-open,\s*\.\\:popover-open\)/);

  // Subgrid with preceding explicit same-cascade fallback
  assert.match(css, /grid-template-rows:\s*auto 1fr;\s*grid-template-rows:\s*subgrid;/);

  // Scroll-driven card reveal strictly gated by BOTH reduced-motion AND @supports,
  // animating independent `translate` with `backwards` fill so :hover transform lifts stay intact.
  assert.match(
    css,
    /@media\s*\(prefers-reduced-motion:\s*no-preference\)\s*\{\s*@supports\s*\(\(animation-timeline:\s*view\(\)\)\s*and\s*\(animation-range:\s*entry\)\)/,
  );
  assert.match(css, /@keyframes\s+webai-showcase-reveal\s*\{[\s\S]*translate:\s*0 12px;[\s\S]*translate:\s*0 0;/);
  assert.match(css, /animation:\s*webai-showcase-reveal linear backwards;/);

  // Full-bleed Pinnacle App Shell (Wave 10 readiness)
  assert.match(css, /body\.app-shell\s*\{[\s\S]*1560px/);
  assert.match(css, /\.studio-bar\s*\{/);
  assert.match(css, /\.loaders-strip\s*\{/);
  assert.match(css, /\.studio-popover\[popover\]/);
  assert.match(css, /html\[data-host-mode="standalone"\]\s+\.studio-pills/);
});

// ── 2. Static Safety & Zero .innerHTML Hygiene ──────────────────────────────────────────────────

test("lib/site-shell.js, lib/command-palette.js, and lib/model-loader.js contain zero .innerHTML", () => {
  for (const [name, src] of [
    ["lib/site-shell.js", SITE_SHELL_SRC],
    ["lib/command-palette.js", PALETTE_SRC],
    ["lib/model-loader.js", LOADER_SRC],
  ]) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not assign or read .innerHTML`);
  }
  assert.match(SITE_SHELL_SRC, /from\s+["']\.\/safe-url\.js["']/);
  assert.match(PALETTE_SRC, /from\s+["']\.\/safe-url\.js["']/);
});

test("every curated showcase and hub destination in command-palette.js resolves to an existing index.html", () => {
  assert.ok(SIGNATURE_SHOWCASES.length >= 6, "expected at least 6 curated signature showcases");
  for (const item of [...SIGNATURE_SHOWCASES, ...HUB_DESTINATIONS]) {
    const target = resolve(ROOT, item.href, "index.html");
    assert.ok(existsSync(target), `missing route on disk for ${item.id}: ${item.href}`);
  }
});

test("SIGNATURE_SHOWCASES drift guard: every showcases/<slug>/index.html on disk is registered uniquely in command-palette.js", () => {
  const showcasesDir = resolve(ROOT, "showcases");
  const diskSlugs = readdirSync(showcasesDir, { withFileTypes: true })
    .filter((entry) => entry.isDirectory() && entry.name !== "thumbs" && existsSync(join(showcasesDir, entry.name, "index.html")))
    .map((entry) => entry.name)
    .sort();

  const ids = new Set();
  const registeredSlugs = new Set();
  for (const item of SIGNATURE_SHOWCASES) {
    assert.ok(!ids.has(item.id), `duplicate SIGNATURE_SHOWCASES id: ${item.id}`);
    ids.add(item.id);
    const match = item.href.match(/^showcases\/([^/]+)\/$/);
    assert.ok(match, `unexpected SIGNATURE_SHOWCASES href format: ${item.href}`);
    const slug = match[1];
    assert.ok(!registeredSlugs.has(slug), `duplicate SIGNATURE_SHOWCASES slug: ${slug}`);
    registeredSlugs.add(slug);
  }

  const missing = diskSlugs.filter((slug) => !registeredSlugs.has(slug));
  assert.deepEqual(missing, [], `Signature Showcases on disk missing from SIGNATURE_SHOWCASES: ${missing.join(", ")}`);
  assert.equal(registeredSlugs.size, diskSlugs.length, "SIGNATURE_SHOWCASES count must match disk Signature Showcases");

  // Spot-check previously omitted showcases are directly searchable in ⌘K
  for (const q of ["podcast-studio", "photo-3d", "stem-deck", "voice-copilot"]) {
    const res = filterPaletteItems(SIGNATURE_SHOWCASES, q);
    assert.ok(
      res.items.some((it) => it.href === `showcases/${q}/`),
      `expected ⌘K query '${q}' to surface showcases/${q}/`,
    );
  }
});

// ── 3. Pure Helper Unit Tests (URLs, Ranking, Shortcuts, Fallbacks) ─────────────────────────────

test("normalizeRootPrefix and safe URL resolvers handle nested prefixes and reject unsafe schemes", () => {
  assert.equal(normalizeRootPrefix(""), "");
  assert.equal(normalizeRootPrefix(".."), "../");
  assert.equal(normalizeRootPrefix("../.."), "../../");
  assert.equal(normalizeRootPrefix("javascript:alert(1)"), "");
  assert.equal(normalizeRootPrefix("//evil.com"), "");

  assert.equal(resolveShellHref("showcases/", "", "https://webai.show/"), "showcases/");
  assert.equal(resolveShellHref("showcases/", "../../", "https://webai.show/models/a/"), "../../showcases/");
  assert.equal(resolveShellHref("", "", "https://webai.show/"), "./");
  assert.equal(resolveShellHref("", "../", "https://webai.show/showcases/"), "../");
  assert.equal(resolveShellHref("javascript:alert(1)", "", "https://webai.show/"), null);
  assert.equal(resolveShellHref("data:text/html,hi", "", "https://webai.show/"), null);
  assert.equal(resolveShellHref("//evil.com/x", "", "https://webai.show/"), null);
  assert.equal(resolveShellHref("https://evil.com/x", "", "https://webai.show/"), null);

  assert.equal(resolvePaletteHref("models/ormbg-background-removal/", "../", "https://webai.show/showcases/"), "../models/ormbg-background-removal/");
  assert.equal(resolvePaletteHref("javascript:void(0)", "../", "https://webai.show/showcases/"), null);
  assert.equal(resolvePaletteHref("\\\\evil.com\\x", "", "https://webai.show/"), null);
});

test("normalizeModelItem and normalizeWorkflowItem filter and sanitize catalogue entries", () => {
  assert.equal(normalizeModelItem({ slug: "pending-x", status: "pending" }), null);
  assert.equal(normalizeModelItem({ slug: "blocked-x", status: "blocked" }), null);
  assert.equal(normalizeModelItem({ slug: "../escape", status: "built" }), null);

  const m = normalizeModelItem({
    slug: "ormbg-background-removal",
    name: "ORMBG Background Removal",
    status: "built",
    backend: "wasm",
    sizeMB: 44.3,
    task: "image-segmentation",
    modality: "vision",
    blurb: "Commercial-safe Apache-2.0 cutout matting.",
  });
  assert.equal(m.href, "models/ormbg-background-removal/");
  assert.equal(m.meta, "WASM · 44.3 MB");

  const w = normalizeWorkflowItem({
    slug: "albert-fill-mask",
    title: "ALBERT proposes, MiniLM ranks",
    href: "../models/albert-fill-mask/multi-model/",
    category: "Text & Safety",
    sizeMB: 45,
  });
  assert.equal(w.href, "models/albert-fill-mask/multi-model/");
  assert.equal(normalizeWorkflowItem({ slug: "bad", href: "javascript:alert(1)" }), null);
  assert.equal(normalizeWorkflowItem({ slug: "bad2", href: "//evil.com/a" }), null);
});

test("filterPaletteItems ranks showcases, models, hubs, and workflows accurately", () => {
  const corpus = [
    ...SIGNATURE_SHOWCASES,
    ...HUB_DESTINATIONS,
    normalizeModelItem({
      slug: "whisper-speech-to-text",
      name: "Whisper (speech-to-text)",
      status: "built",
      backend: "webgpu",
      sizeMB: 120,
      task: "automatic-speech-recognition",
      blurb: "Transcribe speech locally.",
    }),
    normalizeWorkflowItem({
      slug: "whisper-speech-to-text",
      title: "Transcribe then summarize audio",
      href: "../models/whisper-speech-to-text/multi-model/",
      category: "Voice & Audio",
      sizeMB: 180,
    }),
  ];

  const empty = filterPaletteItems(corpus, "");
  assert.ok(empty.items.some((it) => it.kind === "showcase"));
  assert.ok(empty.items.some((it) => it.kind === "hub"));

  const whisper = filterPaletteItems(corpus, "whisper");
  assert.equal(whisper.items[0].id, "model:whisper-speech-to-text");
  assert.ok(whisper.items.some((it) => it.kind === "workflow"));

  const redact = filterPaletteItems(corpus, "pii redact");
  assert.equal(redact.items[0].id, "showcase:privacy-redactor");

  const none = filterPaletteItems(corpus, "zzznonexistentmodel123");
  assert.equal(none.total, 0);
  assert.deepEqual(none.items, []);
});

test("keyboard shortcut detection handles ⌘K, Ctrl+K, and ignores bare / inside inputs", () => {
  assert.equal(shouldTriggerPaletteShortcut({ key: "k", metaKey: true, ctrlKey: false, altKey: false }), "toggle");
  assert.equal(shouldTriggerPaletteShortcut({ key: "K", metaKey: false, ctrlKey: true, altKey: false }), "toggle");
  assert.equal(shouldTriggerPaletteShortcut({ key: "k", metaKey: true, ctrlKey: false, altKey: true }), null);

  assert.equal(
    shouldTriggerPaletteShortcut({ key: "/", metaKey: false, ctrlKey: false, altKey: false, target: { tagName: "BODY" } }),
    "open",
  );
  assert.equal(
    shouldTriggerPaletteShortcut({ key: "/", metaKey: false, ctrlKey: false, altKey: false, target: { tagName: "INPUT" } }),
    null,
  );
  assert.equal(
    shouldTriggerPaletteShortcut({ key: "/", metaKey: false, ctrlKey: false, altKey: false, target: { tagName: "TEXTAREA" } }),
    null,
  );
  assert.equal(
    shouldTriggerPaletteShortcut({ key: "/", metaKey: false, ctrlKey: false, altKey: false, target: { tagName: "SELECT" } }),
    null,
  );
  assert.equal(isEditableTarget({ tagName: "DIV", isContentEditable: true }), true);
  assert.equal(isEditableTarget({ tagName: "DIV", getAttribute: () => "true" }), true);
  assert.equal(isEditableTarget({ tagName: "DIV", getAttribute: () => "" }), true);
  assert.equal(isEditableTarget({ tagName: "DIV", getAttribute: () => "plaintext-only" }), true);
  assert.equal(isEditableTarget({ tagName: "DIV", getAttribute: () => "false" }), false);
  assert.equal(isEditableTarget({ tagName: "BUTTON", getAttribute: () => null }), false);

  // Ignore IME composition and respect shadow-DOM composedPath()[0]
  assert.equal(
    shouldTriggerPaletteShortcut({ key: "k", metaKey: true, isComposing: true }),
    null,
  );
  assert.equal(
    shouldTriggerPaletteShortcut({
      key: "/",
      metaKey: false,
      ctrlKey: false,
      altKey: false,
      target: { tagName: "CUSTOM-HOST" },
      composedPath: () => [{ tagName: "INPUT" }, { tagName: "CUSTOM-HOST" }],
    }),
    null,
  );
});

test("stepActiveIndex wraps cleanly across listbox options", () => {
  assert.equal(stepActiveIndex(-1, "ArrowDown", 3), 0);
  assert.equal(stepActiveIndex(0, "ArrowDown", 3), 1);
  assert.equal(stepActiveIndex(2, "ArrowDown", 3), 0);
  assert.equal(stepActiveIndex(0, "ArrowUp", 3), 2);
  assert.equal(stepActiveIndex(1, "Home", 3), 0);
  assert.equal(stepActiveIndex(0, "End", 3), 2);
  assert.equal(stepActiveIndex(0, "ArrowDown", 0), -1);
});

test("attachDialogBackdropFallback closes only on backdrop clicks outside dialog bounds", () => {
  let closedCount = 0;
  const listeners = new Map();
  const fakeDialog = {
    getBoundingClientRect: () => ({ top: 100, left: 200, width: 500, height: 300 }),
    close: () => closedCount++,
    addEventListener: (t, fn) => listeners.set(t, fn),
    removeEventListener: (t) => listeners.delete(t),
  };

  const cleanup = attachDialogBackdropFallback(fakeDialog);
  const handler = listeners.get("click");

  // Click on a child element inside dialog -> ignore
  handler({ target: {}, clientX: 10, clientY: 10 });
  assert.equal(closedCount, 0);

  // Click inside dialog bounding rect -> ignore
  handler({ target: fakeDialog, clientX: 300, clientY: 200 });
  assert.equal(closedCount, 0);

  // Synthetic keyboard click at (0,0) -> ignore
  handler({ target: fakeDialog, clientX: 0, clientY: 0 });
  assert.equal(closedCount, 0);

  // Click outside rect on backdrop -> close!
  handler({ target: fakeDialog, clientX: 50, clientY: 50 });
  assert.equal(closedCount, 1);

  cleanup();
  assert.equal(listeners.size, 0);
  assert.equal(supportsClosedBy({}), false);
  assert.equal(supportsClosedBy({ closedBy: "any" }), true);
});

test("PRIMARY_NAV_ITEMS defines exact 5 primary items and alias matching", () => {
  assert.deepEqual(
    PRIMARY_NAV_ITEMS.map((i) => i.label),
    ["Showcases", "Models", "Workflows", "Compare", "Storage"],
  );
  assert.ok(SECONDARY_LINKS.some((i) => i.id === "builtin-ai"));
  assert.equal(isNavItemActive(PRIMARY_NAV_ITEMS[1], "explore"), true);
  assert.equal(isNavItemActive(PRIMARY_NAV_ITEMS[1], "models"), true);
  assert.equal(isNavItemActive(PRIMARY_NAV_ITEMS[3], "arena"), true);
  assert.equal(isNavItemActive(PRIMARY_NAV_ITEMS[0], "storage"), false);
});

test("probeDeviceSummary detects WebGPU/WASM and degrades gracefully when APIs fail", async () => {
  const gpuSummary = await probeDeviceSummary({
    navigatorObj: { gpu: { requestAdapter: async () => ({ name: "MockGPU" }) } },
    crossOriginIsolated: true,
    listRecords: async () => [{ key: "a" }, { key: "b" }],
    estimateStorage: async () => ({ usage: 120_000_000, quota: 2_000_000_000 }),
  });
  assert.equal(gpuSummary.backend, "webgpu");
  assert.equal(gpuSummary.backendLabel, "WebGPU");
  assert.equal(gpuSummary.threadedWasm, true);
  assert.equal(gpuSummary.cachedModels, 2);
  assert.equal(gpuSummary.storageUsageMB, 120);
  assert.equal(gpuSummary.storageQuotaMB, 2000);

  const fallbackSummary = await probeDeviceSummary({
    navigatorObj: {},
    crossOriginIsolated: false,
    listRecords: async () => {
      throw new Error("IDB blocked");
    },
    estimateStorage: async () => null,
  });
  assert.equal(fallbackSummary.backend, "wasm");
  assert.equal(fallbackSummary.cachedModels, 0);
  assert.equal(fallbackSummary.storageUsageMB, null);
});

test("setupInvokerFallback toggles popovers and syncs aria-expanded without native Invoker support", async () => {
  await withFakeDom("https://webai.show/", (doc) => {
    const btn = doc.createElement("button");
    btn.setAttribute("commandfor", "pop-1");
    btn.setAttribute("command", "toggle-popover");
    btn.setAttribute("aria-expanded", "false");
    const pop = doc.createElement("div");
    pop.id = "pop-1";
    pop.setAttribute("popover", "auto");
    doc.body.append(btn, pop);

    assert.equal(supportsInvokerCommands({}), false);
    assert.equal(supportsNativePopover({}), false);

    const cleanup = setupInvokerFallback(doc, { hasNativeInvokers: false, hasNativePopover: false });
    assert.equal(pop.hidden, true);

    doc.dispatchEvent({ type: "click", target: btn, composedPath: () => [btn, doc.body] });
    assert.equal(pop.classList.contains(":popover-open"), true);
    assert.equal(pop.hidden, false);
    assert.equal(btn.getAttribute("aria-expanded"), "true");

    // Escape closes legacy fallback popover
    doc.dispatchEvent({ type: "keydown", key: "Escape" });
    assert.equal(pop.classList.contains(":popover-open"), false);
    assert.equal(pop.hidden, true);
    assert.equal(btn.getAttribute("aria-expanded"), "false");

    cleanup();
  });
});

// ── 4. Behavioral Mount Tests (Site Shell, Command Palette, Compact Ready Loader) ───────────────

test("mountSiteShell renders 5-item nav, device badge popover, and lazy ⌘K palette", async () => {
  let fetchCalls = 0;
  await withFakeDom("https://webai.show/showcases/", async (doc) => {
    const shell = mountSiteShell({
      active: "showcases",
      rootPrefix: "../",
      deviceProbe: async () => ({
        backend: "webgpu",
        backendLabel: "WebGPU",
        threadedWasm: true,
        cachedModels: 3,
        storageUsageMB: 85,
        storageQuotaMB: 1000,
      }),
      paletteOptions: {
        baseHref: "https://webai.show/showcases/",
        fetchImpl: async (url) => {
          fetchCalls++;
          if (url.endsWith("models.json")) {
            return {
              ok: true,
              json: async () => ({
                models: [
                  { slug: "ormbg-background-removal", name: "ORMBG", status: "built", backend: "wasm", sizeMB: 44.3 },
                ],
              }),
            };
          }
          return {
            ok: true,
            json: async () => ({
              workflows: [
                { slug: "ormbg-background-removal", title: "Cutout pipeline", href: "../models/ormbg-background-removal/multi-model/", sizeMB: 70 },
              ],
            }),
          };
        },
      },
    });

    const navLinks = shell.bar.querySelectorAll(".site-shell-nav a");
    assert.equal(navLinks.length, 5);
    assert.equal(navLinks[0].getAttribute("aria-current"), "page");
    assert.equal(navLinks[0].href, "../showcases/");

    // Lazy loading guarantee: 0 network fetches before opening the palette!
    assert.equal(fetchCalls, 0);

    await shell.refreshDevice();
    assert.equal(shell.bar.querySelector(".site-shell-badge").dataset.gpu, "webgpu");
    assert.equal(doc.getElementById("webai-device-popover").querySelector('[data-device-field="cached"]').textContent, "3 validated");

    // Open palette -> triggers lazy fetch once, populates ARIA combobox/listbox
    shell.palette.open();
    await shell.palette.load();
    assert.equal(fetchCalls, 2);
    assert.equal(shell.palette.dialog.getAttribute("closedby"), "any");
    assert.equal(shell.palette.input.getAttribute("role"), "combobox");
    assert.equal(shell.palette.input.getAttribute("aria-expanded"), "true");

    // Filter for ORMBG and verify ArrowDown updates aria-activedescendant
    shell.palette.input.value = "ormbg";
    shell.palette.input.dispatchEvent({ type: "input" });
    const opts = shell.palette.dialog.querySelectorAll(".cmd-option");
    assert.ok(opts.length >= 2, `expected showcase + model matches for ormbg, got ${opts.length}`);
    assert.equal(shell.palette.input.getAttribute("aria-activedescendant"), "webai-cmd-opt-0");

    shell.palette.input.dispatchEvent({ type: "keydown", key: "ArrowDown" });
    assert.equal(shell.palette.input.getAttribute("aria-activedescendant"), "webai-cmd-opt-1");

    shell.destroy();
    assert.equal(doc.getElementById("webai-cmd-palette"), null);
  });
});

test("createModelLoader keeps Release from memory directly visible in compact ready bar and restores details on release", async () => {
  await withFakeDom("https://webai.show/models/ormbg-background-removal/", async (doc) => {
    const { createModelLoader } = await import("../lib/model-loader.js");
    const prevSelf = globalThis.self;
    const prevIdb = globalThis.indexedDB;
    const prevCaches = globalThis.caches;
    globalThis.self = globalThis;
    // Empty IDB -> absent -> download-required
    globalThis.indexedDB = {
      open: () => {
        const req = {};
        queueMicrotask(() => {
          req.result = {
            close() {},
            transaction: () => {
              const tx = {
                objectStore: () => ({
                  get: () => {
                    const r = {};
                    queueMicrotask(() => {
                      r.result = undefined;
                      r.onsuccess?.();
                      queueMicrotask(() => tx.oncomplete?.());
                    });
                    return r;
                  },
                  put: () => {
                    queueMicrotask(() => tx.oncomplete?.());
                  },
                  delete: () => {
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
    globalThis.caches = { keys: async () => [] };

    try {
      const mount = doc.createElement("div");
      doc.body.append(mount);
      let disposeCalls = 0;
      let onDisposeCalls = 0;
      let loadCalls = 0;

      createModelLoader({
        mount,
        model: {
          modelId: "onnx-community/ormbg-ONNX",
          runtime: "transformers.js",
          dtype: "q8",
          sizeMB: 44.3,
        },
        load: async () => {
          loadCalls++;
          return { ok: true, loadCalls };
        },
        onReady: () => {},
        dispose: async () => {
          disposeCalls++;
        },
        onDispose: () => {
          onDisposeCalls++;
        },
      });

      // Wait for start() -> download-required
      for (let i = 0; i < 20 && mount.querySelector(".model-loader")?.dataset.state !== "download-required"; i++) {
        await new Promise((r) => setTimeout(r, 10));
      }
      const root = mount.querySelector(".model-loader");
      assert.equal(root.dataset.state, "download-required");
      assert.equal(root.querySelector(".loader-detail").parentNode, root);

      // Click Download -> reaches compact ready state
      const dlBtn = mount.querySelector(".loader-actions button");
      assert.match(dlBtn.textContent, /Download model/);
      dlBtn.click();
      for (let i = 0; i < 20 && root.dataset.state !== "ready"; i++) {
        await new Promise((r) => setTimeout(r, 10));
      }
      assert.equal(root.dataset.state, "ready");
      assert.equal(root.querySelector("model-download-status").hidden, true, "download panel collapses once ready");
      assert.equal(root.querySelector(".status").hidden, false, "ready status pill is visible");
      assert.equal(root.querySelector(".loader-meta").hidden, false, "compact backend/size meta pill is visible");

      // Release from memory MUST be directly visible in .loader-actions (outside <details>)
      const actions = root.querySelector(".loader-actions");
      const releaseBtn = actions.children.find((el) => el.tagName === "BUTTON" && /Release from memory/.test(el.textContent));
      assert.ok(releaseBtn, "Release from memory button must be a direct child of .loader-actions");

      // Details & Memory <details> houses Clear cached model + .loader-detail + <model-memory-diagnostics>
      const details = actions.querySelector("details.loader-details");
      assert.ok(details, "Details & Memory disclosure must exist inside .loader-actions");
      assert.equal(details.open, false, "Details & Memory starts collapsed to reclaim above-the-fold height");
      assert.ok(
        actions.querySelectorAll("button").some((b) => /Clear cached model/.test(b.textContent)),
        "Clear cached model stays discoverable via .loader-actions button",
      );
      assert.ok(details.querySelector(".loader-detail"), "loader-detail tucked inside Details & Memory when ready");
      assert.ok(details.querySelector("model-memory-diagnostics"), "memory diagnostics tucked inside Details & Memory when ready");

      // Clicking Release from memory transitions cleanly to released & restores detail/memory to root
      releaseBtn.click();
      for (let i = 0; i < 20 && root.dataset.state !== "released"; i++) {
        await new Promise((r) => setTimeout(r, 10));
      }
      assert.equal(disposeCalls, 1);
      assert.equal(onDisposeCalls, 1);
      assert.equal(root.querySelector(".loader-detail").parentNode, root);
      assert.equal(root.querySelector("model-memory-diagnostics").parentNode, root);

      // released -> Load model into memory -> ready (re-enters compact ready bar)
      const reloadBtn = actions.querySelectorAll("button").find((b) => /Load model into memory/.test(b.textContent));
      assert.ok(reloadBtn, "released state must offer Load model into memory");
      reloadBtn.click();
      for (let i = 0; i < 20 && root.dataset.state !== "ready"; i++) {
        await new Promise((r) => setTimeout(r, 10));
      }
      assert.equal(root.dataset.state, "ready");
      assert.equal(loadCalls, 2);
      assert.ok(actions.querySelector("details.loader-details"), "reloaded ready state renders compact disclosure");

      // ready -> Clear cached model -> download-required (disposes, clears cache, restores detail/memory)
      const clearBtn = actions.querySelectorAll("button").find((b) => /Clear cached model/.test(b.textContent));
      assert.ok(clearBtn, "Clear cached model button must be clickable from ready state");
      clearBtn.click();
      for (let i = 0; i < 30 && root.dataset.state !== "download-required"; i++) {
        await new Promise((r) => setTimeout(r, 10));
      }
      assert.equal(root.dataset.state, "download-required");
      assert.equal(disposeCalls, 2);
      assert.equal(onDisposeCalls, 2);
      assert.equal(root.querySelector(".loader-detail").parentNode, root);
      assert.equal(root.querySelector("model-memory-diagnostics").parentNode, root);
      assert.ok(
        actions.querySelectorAll("button").some((b) => /Download model/.test(b.textContent)),
        "clearing cache returns to Download model prompt",
      );
    } finally {
      if (prevSelf === undefined) delete globalThis.self;
      else globalThis.self = prevSelf;
      if (prevIdb === undefined) delete globalThis.indexedDB;
      else globalThis.indexedDB = prevIdb;
      if (prevCaches === undefined) delete globalThis.caches;
      else globalThis.caches = prevCaches;
    }
  });
});

test("command palette handles offline partial load + retry, focus restore, Enter activation, and Home/End caret safety", async () => {
  await withFakeDom("https://webai.show/", async (doc) => {
    const opener = doc.createElement("button");
    opener.textContent = "Open";
    doc.body.append(opener);
    opener.focus();

    let failNetwork = true;
    let navigated = null;
    const palette = mountCommandPalette({
      rootPrefix: "",
      baseHref: "https://webai.show/",
      onNavigate: (href, item) => {
        navigated = { href, id: item.id };
      },
      fetchImpl: async (url) => {
        if (failNetwork) throw new Error("offline");
        if (url.endsWith("models.json")) {
          return {
            ok: true,
            json: async () => ({
              models: [{ slug: "whisper-speech-to-text", name: "Whisper", status: "built", backend: "webgpu", sizeMB: 120 }],
            }),
          };
        }
        return { ok: true, json: async () => ({ workflows: [] }) };
      },
    });

    // 1. Offline first open -> partial status notice appears for BOTH empty and non-empty queries
    palette.open();
    await palette.load();
    const statusEl = palette.dialog.querySelector(".cmd-status");
    assert.match(statusEl.textContent, /unavailable offline/i);
    palette.input.value = "ai lens";
    palette.input.dispatchEvent({ type: "input" });
    assert.match(statusEl.textContent, /unavailable offline/i);

    // 2. Home/End must NOT be hijacked while input has text (preserves caret navigation)
    let homePrevented = false;
    palette.input.dispatchEvent({
      type: "keydown",
      key: "Home",
      preventDefault: () => {
        homePrevented = true;
      },
    });
    assert.equal(homePrevented, false, "Home key should not be hijacked when input has text");

    // When input is empty, End moves selection to the last option cleanly
    palette.input.value = "";
    palette.input.dispatchEvent({ type: "input" });
    let endPrevented = false;
    palette.input.dispatchEvent({
      type: "keydown",
      key: "End",
      preventDefault: () => {
        endPrevented = true;
      },
    });
    assert.equal(endPrevented, true, "End key jumps listbox when input is empty");

    // 3. Closing restores focus to opener (including fallback when dialog.close is absent)
    const realClose = palette.dialog.close;
    palette.dialog.close = undefined;
    palette.close();
    assert.equal(palette.dialog.open, false);
    assert.equal(doc.activeElement, opener, "focus restored to opener on fallback close");
    assert.equal(palette.input.getAttribute("aria-expanded"), "false");
    palette.dialog.close = realClose;

    // 4. Reopening retries failed fetch -> loads full models.json & Enter activates active option
    failNetwork = false;
    palette.open();
    await palette.load();
    assert.doesNotMatch(statusEl.textContent, /unavailable offline/i);
    palette.input.value = "whisper";
    palette.input.dispatchEvent({ type: "input" });
    palette.input.dispatchEvent({ type: "keydown", key: "Enter" });
    assert.deepEqual(navigated, { href: "models/whisper-speech-to-text/", id: "model:whisper-speech-to-text" });
    assert.equal(palette.dialog.open, false);

    palette.destroy();
  });
});

test("mountSiteShell uses <p> popover titles, avoids duplicate <header> banners, and handles throwing deviceProbe", async () => {
  await withFakeDom("https://webai.show/", async (doc) => {
    const existingHeader = doc.createElement("header");
    doc.body.append(existingHeader);

    const shell = mountSiteShell({
      active: "showcases",
      rootPrefix: "",
      enablePalette: false,
      deviceProbe: async () => {
        throw new Error("probe failure");
      },
    });

    assert.equal(shell.bar.tagName, "DIV", "must not create a second top-level <header> banner");
    assert.equal(doc.getElementById("webai-device-popover").querySelector("h2"), null, "popover must not use <h2>");
    assert.equal(
      doc.getElementById("webai-device-popover").querySelector("p.shell-popover-title")?.textContent,
      "Device & Local Cache",
    );
    const probeResult = await shell.refreshDevice();
    assert.equal(probeResult, null, "throwing deviceProbe must settle cleanly to null");

    shell.destroy();
  });
});

test("initStudioBar wires Standalone App popover fallback and adapts for data-host-mode='standalone'", async () => {
  await withFakeDom("https://webai.show/showcases/doc-scanner/", (doc) => {
    doc.documentElement = doc.createElement("html");

    const trigger = doc.createElement("button");
    trigger.setAttribute("commandfor", "studio-app-popover");
    trigger.setAttribute("command", "toggle-popover");
    trigger.setAttribute("aria-expanded", "false");
    trigger.setAttribute("data-studio-standalone-trigger", "");

    const standaloneLink = doc.createElement("a");
    standaloneLink.href = "https://webai.show/showcases/doc-scanner/";
    standaloneLink.setAttribute("data-studio-standalone-link", "");
    standaloneLink.setAttribute("hidden", "");

    const unsafeLink = doc.createElement("a");
    unsafeLink.href = "javascript:alert(1)";
    unsafeLink.setAttribute("data-studio-standalone-link", "");
    unsafeLink.setAttribute("hidden", "");

    const pop = doc.createElement("div");
    pop.id = "studio-app-popover";
    pop.setAttribute("popover", "auto");

    const closeBtn = doc.createElement("button");
    closeBtn.setAttribute("commandfor", "studio-app-popover");
    closeBtn.setAttribute("command", "hide-popover");
    pop.append(closeBtn);

    const pills = doc.createElement("div");
    pills.className = "studio-pills";

    doc.body.append(pills, trigger, standaloneLink, unsafeLink, pop);

    // 1. Standard webai.show mode: popover toggles cleanly, studio-pills stay visible, standalone back-link stays hidden
    const normal = initStudioBar({
      doc,
      invokerOptions: { hasNativeInvokers: false, hasNativePopover: false },
    });
    assert.equal(normal.isStandalone, false);
    assert.equal(pills.hidden, false);
    assert.equal(trigger.hidden, false);
    assert.equal(standaloneLink.hidden, true);
    assert.equal(pop.hidden, true);

    doc.dispatchEvent({ type: "click", target: trigger, composedPath: () => [trigger, doc.body] });
    assert.equal(pop.classList.contains(":popover-open"), true);
    assert.equal(pop.hidden, false);
    assert.equal(trigger.getAttribute("aria-expanded"), "true");

    doc.dispatchEvent({ type: "click", target: closeBtn, composedPath: () => [closeBtn, pop, doc.body] });
    assert.equal(pop.classList.contains(":popover-open"), false);
    assert.equal(pop.hidden, true);
    assert.equal(trigger.getAttribute("aria-expanded"), "false");
    normal.destroy();

    // 2. Standalone subdomain mode (data-host-mode="standalone"): hides trigger + studio-pills, reveals ONLY safe link
    doc.documentElement.dataset.hostMode = "standalone";
    const standalone = initStudioBar({
      doc,
      invokerOptions: { hasNativeInvokers: false, hasNativePopover: false },
    });
    assert.equal(standalone.isStandalone, true);
    assert.equal(pills.hidden, true, "standalone PWA header must hide .studio-pills telemetry metadata");
    assert.equal(trigger.hidden, true);
    assert.equal(pop.hidden, true);
    assert.equal(standaloneLink.hidden, false, "safe canonical standalone back-link must be shown");
    assert.equal(unsafeLink.hidden, true, "unsafe javascript: link must remain hidden");
    standalone.destroy();
  });
});

test("explore/index.html & explore/explore.js ship responsive mobile [popover] filter drawer with Invoker fallback and token-only CSS", () => {
  const html = readFileSync(join(ROOT, "explore", "index.html"), "utf8");
  const js = readFileSync(join(ROOT, "explore", "explore.js"), "utf8");
  const style = html.match(/<style>([\s\S]*?)<\/style>/i)?.[1] || "";

  assert.doesNotMatch(style, /#[0-9a-fA-F]{3,8}\b/, "explore/index.html CSS must use design tokens only");
  assert.match(html, /id="filters-drawer"[^>]*popover="auto"/);
  assert.match(html, /id="mobile-filters-btn"[^>]*commandfor="filters-drawer"[\s\S]*?command="toggle-popover"/);
  assert.match(html, /id="active-filters"/);
  assert.match(style, /grid-template-columns:\s*260px minmax\(0,\s*1fr\)/);
  assert.match(js, /setupInvokerFallback/);
  assert.match(js, /Filters \(\$\{count\} active\)/);
});

test("architecture/index.html documents Cloudflare Workers webai.show hosting, COOP/COEP isolation, and Cross-Origin Storage", () => {
  const html = readFileSync(join(ROOT, "architecture", "index.html"), "utf8");
  const style = html.match(/<style>([\s\S]*?)<\/style>/i)?.[1] || "";

  assert.doesNotMatch(style, /#[0-9a-fA-F]{3,8}\b/, "architecture/index.html CSS must use design tokens only");
  assert.match(html, /Cloudflare Workers with Static Assets/);
  assert.match(html, /https:\/\/webai\.show/);
  assert.match(html, /Cross-Origin-Opener-Policy:\s*same-origin/);
  assert.match(html, /Cross-Origin-Embedder-Policy:\s*require-corp/);
  assert.match(html, /Cross-Origin Storage/);
  assert.match(html, /navigator\.crossOriginStorage/);
  assert.doesNotMatch(html, /<h2>Hosting: a static site on GitHub Pages<\/h2>/);
  assert.doesNotMatch(html, /<h2>Isolation-header limits on GitHub Pages<\/h2>/);
});
