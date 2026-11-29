// Browser-free unit & contract tests for lib/download-ui.mjs and .dl-panel styles in public/styles.css.

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { createDownloadUI } from "../lib/download-ui.mjs";
import { createDownloadTracker } from "../lib/download-tracker.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DOWNLOAD_UI_SRC = readFileSync(join(ROOT, "lib", "download-ui.mjs"), "utf8");
const STYLES_CSS = readFileSync(join(ROOT, "public", "styles.css"), "utf8");

class FakeElement {
  constructor(tagName, ownerDocument) {
    this.tagName = tagName.toUpperCase();
    this.ownerDocument = ownerDocument;
    this.parentNode = null;
    this.children = [];
    this.childNodes = [];
    this._attrs = new Map();
    this._listeners = new Map();
    this.hidden = false;
    this.disabled = false;
    this.value = undefined;
    this.type = "";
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
  }
  get className() {
    return this._attrs.get("class") || "";
  }
  set className(v) {
    this._attrs.set("class", String(v));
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
    this._attrs.set(name, String(value));
    if (name === "hidden") this.hidden = true;
  }
  getAttribute(name) {
    return this._attrs.has(name) ? this._attrs.get(name) : null;
  }
  removeAttribute(name) {
    this._attrs.delete(name);
    if (name === "value") this.value = undefined;
    if (name === "hidden") this.hidden = false;
  }
  append(...nodes) {
    for (const n of nodes) {
      if (n == null) continue;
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
  click() {
    if (this.disabled) return;
    for (const fn of [...(this._listeners.get("click") || [])]) fn({ type: "click", target: this });
  }
  querySelectorAll(sel) {
    const out = [];
    const wantClass = sel.startsWith(".") ? sel.slice(1) : null;
    const walk = (node) => {
      for (const c of node.children) {
        const classes = c.className.split(/\s+/).filter(Boolean);
        if ((wantClass && classes.includes(wantClass)) || (!wantClass && c.tagName === sel.toUpperCase())) {
          out.push(c);
        }
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  querySelector(sel) {
    return this.querySelectorAll(sel)[0] ?? null;
  }
}

function createFakeDoc() {
  const doc = {
    createElement(tag) {
      return new FakeElement(tag, doc);
    },
  };
  return doc;
}

test("lib/download-ui.mjs uses safe DOM primitives (zero .innerHTML) and public/styles.css defines calm .dl-* styles", () => {
  assert.doesNotMatch(DOWNLOAD_UI_SRC, /\.innerHTML\b/, "lib/download-ui.mjs must not use .innerHTML");
  assert.match(STYLES_CSS, /\.dl-panel\s*\{/);
  assert.match(STYLES_CSS, /\.model-loader\s+\.dl-panel\s*\{/);
  assert.match(STYLES_CSS, /\.dl-bar\s*\{/);
  assert.match(STYLES_CSS, /\.dl-file\s*\{/);
});

test("createDownloadUI mounts accessible .dl-panel, tucks empty details, paints file progress, and wires actions", async () => {
  const prevRaf = globalThis.requestAnimationFrame;
  const rafQueue = [];
  let rafSeq = 0;
  globalThis.requestAnimationFrame = (cb) => {
    rafQueue.push(cb);
    return ++rafSeq;
  };
  const flushRaf = () => {
    while (rafQueue.length) {
      const cb = rafQueue.shift();
      cb(0);
    }
  };
  try {
    const doc = createFakeDoc();
    const mount = doc.createElement("model-download-status");
    mount.textContent = "Fallback text";

    const ui = createDownloadUI({ mount, sizeMB: 44.3 });
    assert.equal(mount.textContent.includes("Fallback text"), false, "mount replaces declarative fallback");

    const panel = mount.querySelector(".dl-panel");
    const phase = mount.querySelector(".dl-phase");
    const bar = mount.querySelector(".dl-bar");
    const details = mount.querySelector(".dl-files");

    assert.ok(panel);
    assert.equal(phase.getAttribute("role"), "status");
    assert.equal(phase.getAttribute("aria-live"), "polite");
    assert.equal(bar.tagName, "PROGRESS");
    assert.equal(details.hidden, true, "empty file details disclosure stays hidden before files initiate");

    const tracker = createDownloadTracker();
    ui.update(tracker.ingest({ status: "initiate", file: "onnx/model.onnx", total: 1000 }));
    ui.update(tracker.ingest({ status: "progress", file: "onnx/model.onnx", loaded: 500, total: 1000 }));
    flushRaf();

    assert.equal(details.hidden, false, "file details disclosure appears once files exist");
    assert.equal(bar.value, 50);
    assert.equal(mount.querySelectorAll(".dl-file").length, 1);
    assert.match(mount.querySelector(".dl-agg").textContent, /50%/);

    let clicked = 0;
    ui.setActions([{ label: "Pause download", className: "secondary", onClick: () => clicked++ }]);
    const btn = mount.querySelector("button");
    assert.equal(btn.textContent, "Pause download");
    btn.click();
    assert.equal(clicked, 1);

    ui.update(tracker.ingest({ status: "done", file: "onnx/model.onnx" }));
    ui.update(tracker.ingest({ status: "ready" }));
    flushRaf();
    assert.equal(panel.dataset.phase, "ready");
    assert.equal(bar.value, 100);
    assert.equal(mount.querySelector(".dl-agg").textContent, "");
  } finally {
    if (prevRaf === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = prevRaf;
  }
});
