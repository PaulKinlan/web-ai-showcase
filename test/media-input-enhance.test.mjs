// Comprehensive browser-free unit test suite for lib/media-input-enhance.js.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

import {
  autoEnhanceMediaInputs,
  classifyMediaError,
  classifyMediaInput,
  createMediaSessionGuard,
  detectExistingControls,
  encodeMonoPcmWav,
  enhanceMediaInput,
  injectFileIntoInput,
  matchesAccept,
  MEDIA_INPUT_CSS,
  resolveAnchorElement,
} from "../lib/media-input-enhance.js";

const SRC_PATH = fileURLToPath(new URL("../lib/media-input-enhance.js", import.meta.url));
const SRC = readFileSync(SRC_PATH, "utf8");

function stripComments(src) {
  // Strip whole-line/trailing // comments and real block comments (never matching "image/*" or "*/*")
  return src
    .replace(/^\s*\/\/[^\n]*/gm, "")
    .replace(/([ \t]+)\/\/[^\n]*/g, "$1")
    .replace(/(^|[ \t;({])\/\*[\s\S]*?\*\//gm, (_, lead, m) => lead + String(m ?? "").replace(/[^\n]/g, " "));
}

// ── Minimal pure-JS DOM stub for browser-free testing ──────────────────────────────────────────────

class StubEvent {
  constructor(type, opts = {}) {
    this.type = type;
    this.bubbles = Boolean(opts.bubbles);
    this.defaultPrevented = false;
    this.propagationStopped = false;
    this.target = opts.target || null;
    this.dataTransfer = opts.dataTransfer || null;
    this.clipboardData = opts.clipboardData || null;
  }
  preventDefault() {
    this.defaultPrevented = true;
  }
  stopPropagation() {
    this.propagationStopped = true;
  }
}

class StubDataTransfer {
  constructor() {
    this._files = [];
    this.items = {
      add: (file) => this._files.push(file),
    };
  }
  get files() {
    return this._files;
  }
}

class StubClassList {
  constructor(el) {
    this._el = el;
    this._set = new Set();
  }
  _syncFromString(str) {
    this._set = new Set(String(str || "").split(/\s+/).filter(Boolean));
  }
  _syncToAttr() {
    this._el._attrs.set("class", [...this._set].join(" "));
  }
  add(...names) {
    for (const n of names) if (n) this._set.add(n);
    this._syncToAttr();
  }
  remove(...names) {
    for (const n of names) this._set.delete(n);
    this._syncToAttr();
  }
  toggle(name, force) {
    if (force === undefined) {
      if (this._set.has(name)) this._set.delete(name);
      else this._set.add(name);
    } else if (force) {
      this._set.add(name);
    } else {
      this._set.delete(name);
    }
    this._syncToAttr();
  }
  contains(name) {
    return this._set.has(name);
  }
}

class StubElement {
  constructor(tag, doc) {
    this.nodeType = 1;
    this.tagName = String(tag).toUpperCase();
    this.ownerDocument = doc;
    this._attrs = new Map();
    this.dataset = {};
    this.children = [];
    this.parentNode = null;
    this._listeners = new Map();
    this.style = {};
    this.hidden = false;
    this._disabled = false;
    this._textContent = "";
    this.files = [];
    this.classList = new StubClassList(this);
  }

  get parentElement() {
    return this.parentNode && this.parentNode.nodeType === 1 ? this.parentNode : null;
  }

  get isConnected() {
    let cur = this;
    while (cur) {
      if (cur === this.ownerDocument.documentElement || cur === this.ownerDocument.body || cur === this.ownerDocument.head) {
        return true;
      }
      cur = cur.parentNode;
    }
    return false;
  }

  get id() {
    return this.getAttribute("id") || "";
  }
  set id(v) {
    this.setAttribute("id", v);
  }

  get className() {
    return this.getAttribute("class") || "";
  }
  set className(v) {
    this.classList._syncFromString(v);
    this._attrs.set("class", String(v));
  }

  get type() {
    return this.getAttribute("type") || "";
  }
  set type(v) {
    this.setAttribute("type", v);
  }

  get accept() {
    return this.getAttribute("accept") || "";
  }
  set accept(v) {
    this.setAttribute("accept", v);
  }

  get disabled() {
    return this._disabled;
  }
  set disabled(v) {
    const next = Boolean(v);
    const changed = next !== this._disabled;
    this._disabled = next;
    if (next) this._attrs.set("disabled", "");
    else this._attrs.delete("disabled");
    if (changed) this.ownerDocument._notifyAttrMutation(this, "disabled");
  }

  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this.children.map((c) => (c.nodeType === 3 ? c.textContent : c.textContent)).join("");
  }
  set textContent(v) {
    this.children = [];
    this._textContent = String(v ?? "");
  }

  get nextSibling() {
    if (!this.parentNode) return null;
    const idx = this.parentNode.children.indexOf(this);
    return idx >= 0 && idx + 1 < this.parentNode.children.length ? this.parentNode.children[idx + 1] : null;
  }

  setAttribute(name, value) {
    const k = String(name);
    const v = String(value);
    this._attrs.set(k, v);
    if (k === "class") this.classList._syncFromString(v);
    if (k === "disabled") this._disabled = true;
    if (k.startsWith("data-")) {
      const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      this.dataset[camel] = v;
    }
    this.ownerDocument._notifyAttrMutation(this, k);
  }

  getAttribute(name) {
    return this._attrs.has(name) ? this._attrs.get(name) : null;
  }

  hasAttribute(name) {
    return this._attrs.has(name);
  }

  removeAttribute(name) {
    this._attrs.delete(name);
    if (name === "disabled") this._disabled = false;
    if (name.startsWith("data-")) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      delete this.dataset[camel];
    }
    this.ownerDocument._notifyAttrMutation(this, name);
  }

  appendChild(child) {
    if (child.parentNode) child.remove();
    child.parentNode = this;
    this.children.push(child);
    return child;
  }

  append(...nodes) {
    for (const n of nodes) {
      if (n == null) continue;
      if (typeof n === "string") this.appendChild({ nodeType: 3, textContent: n, parentNode: null, remove() {} });
      else this.appendChild(n);
    }
  }

  insertBefore(newNode, refNode) {
    if (newNode.parentNode) newNode.remove();
    newNode.parentNode = this;
    if (!refNode) {
      this.children.push(newNode);
    } else {
      const idx = this.children.indexOf(refNode);
      if (idx >= 0) this.children.splice(idx, 0, newNode);
      else this.children.push(newNode);
    }
    return newNode;
  }

  insertAdjacentElement(pos, node) {
    if (pos === "afterend" && this.parentNode) {
      this.parentNode.insertBefore(node, this.nextSibling);
      return node;
    }
    return null;
  }

  replaceChildren(...nodes) {
    for (const c of this.children) c.parentNode = null;
    this.children = [];
    this._textContent = "";
    this.append(...nodes);
  }

  remove() {
    if (!this.parentNode) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx >= 0) this.parentNode.children.splice(idx, 1);
    this.parentNode = null;
  }

  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }

  removeEventListener(type, fn) {
    this._listeners.get(type)?.delete(fn);
  }

  dispatchEvent(ev) {
    if (!ev.target) ev.target = this;
    let cur = this;
    while (cur) {
      const set = cur._listeners?.get(ev.type);
      if (set) {
        for (const fn of [...set]) fn.call(cur, ev);
      }
      if (!ev.bubbles || ev.propagationStopped) break;
      cur = cur.parentNode;
    }
    return !ev.defaultPrevented;
  }

  matches(selector) {
    return selector.split(",").some((part) => matchesSimple(this, part.trim()));
  }

  closest(selector) {
    let cur = this;
    while (cur && cur.nodeType === 1) {
      if (cur.matches(selector)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }

  querySelectorAll(selector) {
    const out = [];
    const walk = (node) => {
      for (const child of node.children || []) {
        if (child.nodeType !== 1) continue;
        if (child.matches(selector)) out.push(child);
        walk(child);
      }
    };
    walk(this);
    return out;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
}

function matchesSimple(el, sel) {
  if (!sel) return false;
  // Support tag, .class, [attr], [attr="val"], [attr*="val"]
  let rest = sel;
  const tagMatch = rest.match(/^[a-zA-Z][a-zA-Z0-9-]*/);
  if (tagMatch) {
    if (el.tagName.toLowerCase() !== tagMatch[0].toLowerCase()) return false;
    rest = rest.slice(tagMatch[0].length);
  }
  while (rest.length > 0) {
    if (rest.startsWith(".")) {
      const m = rest.match(/^\.([a-zA-Z0-9_-]+)/);
      if (!m) return false;
      if (!el.classList.contains(m[1])) return false;
      rest = rest.slice(m[0].length);
    } else if (rest.startsWith("[")) {
      const m = rest.match(/^\[([a-zA-Z0-9_-]+)(?:(\*?)=["']([^"']*)["'])?\]/);
      if (!m) return false;
      const [, attr, op, val] = m;
      if (op === undefined && val === undefined) {
        if (!el.hasAttribute(attr)) return false;
      } else if (op === "*") {
        const actual = el.getAttribute(attr) || "";
        if (!actual.includes(val)) return false;
      } else {
        if (el.getAttribute(attr) !== val) return false;
      }
      rest = rest.slice(m[0].length);
    } else {
      return false;
    }
  }
  return true;
}

function createStubDocument() {
  const listeners = new Map();
  const winListeners = new Map();
  const observers = new Set();

  const doc = {
    nodeType: 9,
    activeElement: null,
    _observers: observers,
    _notifyAttrMutation(target, attrName) {
      for (const obs of observers) obs._maybeFire(target, attrName);
    },
    defaultView: {
      isSecureContext: true,
      addEventListener(type, fn) {
        if (!winListeners.has(type)) winListeners.set(type, new Set());
        winListeners.get(type).add(fn);
      },
      removeEventListener(type, fn) {
        winListeners.get(type)?.delete(fn);
      },
      dispatchEvent(ev) {
        for (const fn of [...(winListeners.get(ev.type) || [])]) fn(ev);
      },
    },
    createElement(tag) {
      return new StubElement(tag, doc);
    },
    createElementNS(_ns, tag) {
      return new StubElement(tag, doc);
    },
    createTextNode(text) {
      return { nodeType: 3, textContent: String(text), parentNode: null, remove() {} };
    },
    getElementById(id) {
      return doc.documentElement.querySelector(`[id="${id}"]`);
    },
    querySelector(sel) {
      return doc.documentElement.querySelector(sel);
    },
    querySelectorAll(sel) {
      return doc.documentElement.querySelectorAll(sel);
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      listeners.get(type)?.delete(fn);
    },
    dispatchEvent(ev) {
      for (const fn of [...(listeners.get(ev.type) || [])]) fn(ev);
    },
  };

  doc.documentElement = new StubElement("html", doc);
  doc.head = new StubElement("head", doc);
  doc.body = new StubElement("body", doc);
  doc.documentElement.appendChild(doc.head);
  doc.documentElement.appendChild(doc.body);
  return doc;
}

class StubMutationObserver {
  constructor(cb) {
    this._cb = cb;
    this._target = null;
    this._filter = null;
  }
  observe(target, opts = {}) {
    this._target = target;
    this._filter = opts.attributeFilter || null;
    target.ownerDocument._observers.add(this);
  }
  disconnect() {
    if (this._target) this._target.ownerDocument._observers.delete(this);
    this._target = null;
  }
  _maybeFire(target, attrName) {
    if (target !== this._target) return;
    if (this._filter && !this._filter.includes(attrName)) return;
    this._cb([{ type: "attributes", target, attributeName: attrName }]);
  }
}

// ── 1. classifyMediaInput ──────────────────────────────────────────────────────────────────────────

test("classifyMediaInput classifies image, video, and audio inputs strictly from accept", () => {
  assert.equal(classifyMediaInput({ type: "file", accept: "image/*" }), "image");
  assert.equal(classifyMediaInput({ type: "file", accept: "image/png,image/jpeg,image/webp" }), "image");
  assert.equal(classifyMediaInput({ type: "file", accept: ".png,.jpg,.jpeg,.webp,.avif,.gif" }), "image");

  assert.equal(classifyMediaInput({ type: "file", accept: "video/*" }), "video");
  assert.equal(classifyMediaInput({ type: "file", accept: ".mp4,.webm,.mov" }), "video");
  assert.equal(classifyMediaInput({ type: "file", accept: "video/mp4, video/webm" }), "video");

  assert.equal(classifyMediaInput({ type: "file", accept: "audio/*" }), "audio");
  assert.equal(classifyMediaInput({ type: "file", accept: ".wav,.mp3,.ogg,.m4a,.flac" }), "audio");
  assert.equal(classifyMediaInput({ type: "file", accept: "audio/mpeg, audio/wav" }), "audio");

  // .webm disambiguation by explicit audio hint (single and mixed accept tie-breaker)
  assert.equal(classifyMediaInput({ type: "file", accept: ".webm", id: "audioUpload" }), "audio");
  assert.equal(classifyMediaInput({ type: "file", accept: ".webm", id: "clipUpload" }), "video");
  assert.equal(classifyMediaInput({ type: "file", accept: ".webm,.mp4", id: "audioClip" }), "audio");
  assert.equal(classifyMediaInput({ type: "file", accept: ".webm,.wav", id: "videoClip" }), "video");
});

test("classifyMediaInput rejects CSV, JSON, text, PDF, generic accept, non-file, opt-out, .cap, and enhanced inputs", () => {
  assert.equal(classifyMediaInput({ type: "file", accept: ".csv" }), null);
  assert.equal(classifyMediaInput({ type: "file", accept: ".json,application/json" }), null);
  assert.equal(classifyMediaInput({ type: "file", accept: ".txt,.md,text/plain,text/markdown" }), null);
  assert.equal(classifyMediaInput({ type: "file", accept: ".pdf,application/pdf" }), null);
  assert.equal(
    classifyMediaInput({ type: "file", accept: ".txt,.csv,.json,text/plain,text/csv,application/json" }),
    null,
  );
  assert.equal(classifyMediaInput({ type: "file", accept: "*/*" }), null);
  assert.equal(classifyMediaInput({ type: "text", accept: "image/*" }), null);
  // Missing type attribute defaults to text in HTML — must NOT classify as a file input
  assert.equal(classifyMediaInput({ accept: "image/*" }), null);
  assert.equal(classifyMediaInput({ tagName: "DIV", type: "file", accept: "image/*" }), null);
  assert.equal(classifyMediaInput(null), null);

  // Direct exclusions enforced inside classifyMediaInput itself
  const doc = createStubDocument();
  const optedOut = doc.createElement("input");
  optedOut.type = "file";
  optedOut.accept = "image/*";
  optedOut.setAttribute("data-no-media-enhance", "");
  assert.equal(classifyMediaInput(optedOut), null);

  const alreadyEnhanced = doc.createElement("input");
  alreadyEnhanced.type = "file";
  alreadyEnhanced.accept = "image/*";
  alreadyEnhanced.setAttribute("data-media-enhanced", "1");
  assert.equal(classifyMediaInput(alreadyEnhanced), null);

  const capBox = doc.createElement("div");
  capBox.className = "cap";
  const inCap = doc.createElement("input");
  inCap.type = "file";
  inCap.accept = "audio/*";
  capBox.append(inCap);
  assert.equal(classifyMediaInput(inCap), null);

  const noEnhanceWrap = doc.createElement("div");
  noEnhanceWrap.setAttribute("data-no-media-enhance", "");
  const inNoEnhance = doc.createElement("input");
  inNoEnhance.type = "file";
  inNoEnhance.accept = "video/*";
  noEnhanceWrap.append(inNoEnhance);
  assert.equal(classifyMediaInput(inNoEnhance), null);
});

test("classifyMediaInput uses empty-accept fallback ONLY on explicit media labels, never CSV/text", () => {
  assert.equal(classifyMediaInput({ type: "file", accept: "", id: "photoFile" }), "image");
  assert.equal(classifyMediaInput({ type: "file", accept: "", ariaLabel: "Choose an audio track" }), "audio");
  assert.equal(classifyMediaInput({ type: "file", accept: "", ariaLabel: "Select a video clip" }), "video");

  assert.equal(classifyMediaInput({ type: "file", accept: "", id: "file" }), null);
  assert.equal(classifyMediaInput({ type: "file", accept: "", id: "csvUpload" }), null);
  assert.equal(classifyMediaInput({ type: "file", accept: "", ariaLabel: "Upload JSON config" }), null);
  assert.equal(classifyMediaInput({ type: "file", accept: "", id: "imageJsonMetadata" }), null);
});

// ── 2. matchesAccept ───────────────────────────────────────────────────────────────────────────────

test("matchesAccept validates wildcards, extensions, MIME params, aliases, and OS empty-MIME drops", () => {
  assert.equal(matchesAccept({ name: "cat.jpg", type: "image/jpeg" }, "image/*"), true);
  assert.equal(matchesAccept({ name: "cat.png", type: "image/png" }, ".png,.jpg"), true);
  assert.equal(matchesAccept({ name: "", type: "image/png" }, ".png,.jpg"), true);
  assert.equal(matchesAccept({ name: "clip.webm", type: "audio/webm;codecs=opus" }, "audio/*"), true);
  assert.equal(matchesAccept({ name: "voice.wav", type: "audio/x-wav" }, "audio/wav"), true);
  assert.equal(matchesAccept({ name: "lossless.flac", type: "" }, "audio/*"), true);
  assert.equal(matchesAccept({ name: "movie.mov", type: "" }, "video/*"), true);
  assert.equal(matchesAccept({ name: "anything.bin", type: "application/octet-stream" }, ""), true);

  assert.equal(matchesAccept({ name: "data.csv", type: "text/csv" }, "image/*"), false);
  assert.equal(matchesAccept({ name: "notes.txt", type: "text/plain" }, "audio/*"), false);
  assert.equal(matchesAccept({ name: "photo.jpg", type: "image/jpeg" }, "video/*"), false);
  assert.equal(matchesAccept({ name: "song.mp3", type: "audio/mpeg" }, ".wav"), false);
  assert.equal(matchesAccept(null, "image/*"), false);
});

// ── 3. encodeMonoPcmWav ────────────────────────────────────────────────────────────────────────────

test("encodeMonoPcmWav writes a spec-compliant 16-bit mono RIFF/WAVE file with clamping & exact duration", () => {
  const sampleRate = 16000;
  const samples = new Float32Array([-2.0, -1.0, -0.5, 0, 0.5, 1.0, 2.5, Number.NaN, Number.POSITIVE_INFINITY]);
  const wav = encodeMonoPcmWav(samples, sampleRate);

  assert.ok(wav instanceof Uint8Array);
  assert.equal(wav.byteLength, 44 + samples.length * 2);

  const view = new DataView(wav.buffer, wav.byteOffset, wav.byteLength);
  const ascii = (start, len) => String.fromCharCode(...wav.slice(start, start + len));

  assert.equal(ascii(0, 4), "RIFF");
  assert.equal(view.getUint32(4, true), 36 + samples.length * 2);
  assert.equal(ascii(8, 4), "WAVE");
  assert.equal(ascii(12, 4), "fmt ");
  assert.equal(view.getUint32(16, true), 16); // PCM fmt chunk size
  assert.equal(view.getUint16(20, true), 1); // PCM format
  assert.equal(view.getUint16(22, true), 1); // Mono
  assert.equal(view.getUint32(24, true), sampleRate);
  assert.equal(view.getUint32(28, true), sampleRate * 2); // ByteRate
  assert.equal(view.getUint16(32, true), 2); // BlockAlign
  assert.equal(view.getUint16(34, true), 16); // BitsPerSample
  assert.equal(ascii(36, 4), "data");
  assert.equal(view.getUint32(40, true), samples.length * 2);

  // Verify clamped 16-bit PCM sample values
  assert.equal(view.getInt16(44, true), -32768); // -2.0 clamped to -1.0
  assert.equal(view.getInt16(46, true), -32768); // -1.0
  assert.equal(view.getInt16(48, true), -16384); // -0.5
  assert.equal(view.getInt16(50, true), 0); // 0
  assert.equal(view.getInt16(52, true), 16384); // +0.5
  assert.equal(view.getInt16(54, true), 32767); // +1.0
  assert.equal(view.getInt16(56, true), 32767); // +2.5 clamped to +1.0
  assert.equal(view.getInt16(58, true), 0); // NaN -> 0
  assert.equal(view.getInt16(60, true), 0); // Infinity -> 0

  // Duration math: 1.5 seconds at 48 kHz = 72000 samples = 144000 data bytes
  const sr48 = 48000;
  const tone = new Float32Array(72000);
  const wav48 = encodeMonoPcmWav(tone, sr48);
  const v48 = new DataView(wav48.buffer);
  assert.equal(v48.getUint32(40, true) / v48.getUint32(28, true), 1.5);

  // Empty samples still yield a valid 44-byte WAV header
  const emptyWav = encodeMonoPcmWav(new Float32Array(0), 16000);
  assert.equal(emptyWav.byteLength, 44);
  assert.equal(new DataView(emptyWav.buffer).getUint32(40, true), 0);
});

// ── 4. detectExistingControls ──────────────────────────────────────────────────────────────────────

test("detectExistingControls prevents duplicate camera/mic buttons without false positives", () => {
  // Whisper-style audio page with existing ● Record button
  const docWhisper = createStubDocument();
  const recBtn = docWhisper.createElement("button");
  recBtn.id = "rec";
  recBtn.textContent = "● Record";
  const uploadBtn = docWhisper.createElement("button");
  uploadBtn.id = "upload";
  uploadBtn.textContent = "Upload audio";
  docWhisper.body.append(recBtn, uploadBtn);

  const whisperDet = detectExistingControls(docWhisper, "audio");
  assert.equal(whisperDet.hasLiveCapture, true);
  assert.equal(whisperDet.hasMic, true);

  // Image page with ONLY upload + inference buttons (no camera!)
  const docOrmbg = createStubDocument();
  for (const [id, text] of [
    ["uploadBtn", "Upload local photo…"],
    ["runBtn", "Classify active photo"],
    ["speakBtn", "Speak aloud"],
    ["chipCam", "camera"], // sample tag label, not a camera control
  ]) {
    const b = docOrmbg.createElement("button");
    b.id = id;
    b.textContent = text;
    docOrmbg.body.append(b);
  }
  const ormbgDet = detectExistingControls(docOrmbg, "image");
  assert.equal(ormbgDet.hasLiveCapture, false);
  assert.equal(ormbgDet.hasCamera, false);

  // Audio TTS page with "Speak" and "Extract structured record" (NOT mic recording!)
  const docTts = createStubDocument();
  for (const [id, text] of [
    ["run", "Speak"],
    ["btn-extract", "Extract structured record"],
    ["uploadAudio", "Choose audio file"],
  ]) {
    const b = docTts.createElement("button");
    b.id = id;
    b.textContent = text;
    docTts.body.append(b);
  }
  const ttsDet = detectExistingControls(docTts, "audio");
  assert.equal(ttsDet.hasLiveCapture, false);
  assert.equal(ttsDet.hasMic, false);

  // Page with native webcam button
  const docCam = createStubDocument();
  const camBtn = docCam.createElement("button");
  camBtn.id = "camBtn";
  camBtn.textContent = "Start webcam";
  docCam.body.append(camBtn);
  assert.equal(detectExistingControls(docCam, "image").hasLiveCapture, true);
  assert.equal(detectExistingControls(docCam, "video").hasLiveCapture, true);

  // Page with lib/capture-ux.js .cap widget
  const docCap = createStubDocument();
  const capDiv = docCap.createElement("div");
  capDiv.className = "cap";
  capDiv.setAttribute("data-kind", "photo");
  docCap.body.append(capDiv);
  const capDet = detectExistingControls(docCap, "image");
  assert.equal(capDet.hasCaptureUx, true);
  assert.equal(capDet.hasLiveCapture, true);
  // A photo .cap widget must NOT suppress an unrelated audio input's Record mic button
  assert.equal(detectExistingControls(docCap, "audio").hasLiveCapture, false);

  // Our own .mie-bar controls are ignored so repeated scans remain idempotent
  const docOwn = createStubDocument();
  const bar = docOwn.createElement("div");
  bar.className = "mie-bar";
  const ownBtn = docOwn.createElement("button");
  ownBtn.textContent = "Take photo";
  bar.append(ownBtn);
  docOwn.body.append(bar);
  assert.equal(detectExistingControls(docOwn, "image").hasLiveCapture, false);
});

// ── 5. createMediaSessionGuard ─────────────────────────────────────────────────────────────────────

test("createMediaSessionGuard stops tracks immediately if aborted during pending getUserMedia", async () => {
  const revoked = [];
  const cancelledRafs = [];
  const guard = createMediaSessionGuard({
    revokeObjectURL: (u) => revoked.push(u),
    cancelAnimationFrame: (id) => cancelledRafs.push(id),
  });

  let resolveGum;
  const pendingGum = () => new Promise((res) => {
    resolveGum = res;
  });

  let stoppedTracks = 0;
  const fakeStream = {
    getTracks: () => [
      { stop: () => { stoppedTracks += 1; } },
      { stop: () => { stoppedTracks += 1; } },
    ],
  };

  const acquirePromise = guard.acquireStream(pendingGum, { video: true });
  // Simulate dialog close / Escape / pagehide while browser permission prompt is still open
  guard.abort();
  resolveGum(fakeStream);

  const outcome = await acquirePromise;
  assert.equal(outcome.aborted, true);
  assert.equal(outcome.stream, null);
  assert.equal(stoppedTracks, 2, "every track from an aborted getUserMedia must stop immediately");
  assert.equal(guard.stream, null);
});

test("createMediaSessionGuard prevents double-start leaks and cleans up audio/recorder/RAF/URLs", async () => {
  const revoked = [];
  const cancelledRafs = [];
  const guard = createMediaSessionGuard({
    revokeObjectURL: (u) => revoked.push(u),
    cancelAnimationFrame: (id) => cancelledRafs.push(id),
  });

  // Race two getUserMedia calls (e.g. Flip camera while first request is still pending)
  let res1, res2;
  let stops1 = 0;
  let stops2 = 0;
  const p1 = guard.acquireStream(() => new Promise((r) => { res1 = r; }), { video: { facingMode: "user" } });
  const p2 = guard.acquireStream(() => new Promise((r) => { res2 = r; }), { video: { facingMode: "environment" } });

  res2({ getTracks: () => [{ stop: () => { stops2 += 1; } }] });
  const out2 = await p2;
  assert.equal(out2.aborted, false);
  assert.equal(stops2, 0);

  // Late resolution of first stream must immediately stop its tracks and never overwrite active stream
  res1({ getTracks: () => [{ stop: () => { stops1 += 1; } }] });
  const out1 = await p1;
  assert.equal(out1.aborted, true);
  assert.equal(stops1, 1);
  assert.ok(guard.stream);

  // Attach recorder, AudioContext + nodes, RAF, and blob URL
  let recStopped = false;
  let ctxClosed = 0;
  let nodeDisconnects = 0;
  const fakeCtx = { state: "running", close: () => { ctxClosed += 1; return Promise.resolve(); } };
  const nodeA = { disconnect: () => { nodeDisconnects += 1; } };
  const nodeB = { disconnect: () => { nodeDisconnects += 1; } };
  guard.setRecorder({ state: "recording", stop: () => { recStopped = true; } });
  guard.setAudioGraph(fakeCtx, [nodeA]);
  // Re-attaching additional nodes to the SAME AudioContext must NOT close it prematurely
  guard.registerAudioNodes(nodeB);
  assert.equal(ctxClosed, 0);
  guard.setRaf(42);
  guard.trackUrl("blob:preview-1");

  // abort({ keepUrls: true }) releases hardware/audio/RAF but preserves review blob URL
  guard.abort({ keepUrls: true });
  assert.equal(stops2, 1);
  assert.equal(recStopped, true);
  assert.equal(nodeDisconnects, 2);
  assert.equal(ctxClosed, 1);
  assert.deepEqual(cancelledRafs, [42]);
  assert.equal(revoked.length, 0);
  assert.equal(guard.urlCount, 1);

  // Final abort() revokes tracked URLs too
  guard.abort();
  assert.deepEqual(revoked, ["blob:preview-1"]);
  assert.equal(guard.urlCount, 0);
});

test("createMediaSessionGuard acquireStreamWithFallback never fires fallback getUserMedia after abort or close", async () => {
  const guard = createMediaSessionGuard();

  // Case 1: Aborted while primary getUserMedia is pending and rejects with OverconstrainedError
  let rejectPrimary;
  let gumCalls = 0;
  const gumAborted = () => {
    gumCalls += 1;
    return new Promise((_, rej) => {
      rejectPrimary = rej;
    });
  };
  const tok1 = guard.nextGeneration();
  const pAborted = guard.acquireStreamWithFallback(
    gumAborted,
    { video: { facingMode: "environment" } },
    { video: true },
    { token: tok1, isOpen: () => true },
  );
  guard.abort();
  rejectPrimary(Object.assign(new Error("constraints"), { name: "OverconstrainedError" }));
  const resAborted = await pAborted;
  assert.equal(resAborted.aborted, true);
  assert.equal(resAborted.stream, null);
  assert.equal(gumCalls, 1, "fallback getUserMedia MUST NOT be invoked after abort");

  // Case 2: Dialog closed while primary getUserMedia rejects with NotFoundError
  let dialogOpen = true;
  let rejectClosed;
  let closedCalls = 0;
  const tok2 = guard.nextGeneration();
  const pClosed = guard.acquireStreamWithFallback(
    () => {
      closedCalls += 1;
      return new Promise((_, rej) => {
        rejectClosed = rej;
      });
    },
    { video: true, audio: true },
    { video: true, audio: false },
    {
      token: tok2,
      isOpen: () => dialogOpen,
      shouldFallback: (err) => err?.name === "NotFoundError",
    },
  );
  dialogOpen = false;
  rejectClosed(Object.assign(new Error("no mic"), { name: "NotFoundError" }));
  const resClosed = await pClosed;
  assert.equal(resClosed.aborted, true);
  assert.equal(closedCalls, 1, "fallback getUserMedia MUST NOT be invoked when dialog is closed");

  // Case 3: Active + open -> fallback succeeds cleanly on OverconstrainedError
  let okCalls = 0;
  const fakeFallbackStream = { getTracks: () => [{ stop() {} }] };
  const tok3 = guard.nextGeneration();
  const resOk = await guard.acquireStreamWithFallback(
    () => {
      okCalls += 1;
      if (okCalls === 1) {
        return Promise.reject(Object.assign(new Error("overconstrained"), { name: "OverconstrainedError" }));
      }
      return Promise.resolve(fakeFallbackStream);
    },
    { video: { width: { exact: 9999 } } },
    { video: true },
    { token: tok3, isOpen: () => true },
  );
  assert.equal(resOk.aborted, false);
  assert.equal(resOk.stream, fakeFallbackStream);
  assert.equal(okCalls, 2);

  // Case 4: Stale token passed to acquireStream never calls getUserMedia at all
  let staleCalls = 0;
  const staleRes = await guard.acquireStream(
    () => {
      staleCalls += 1;
      return Promise.resolve(fakeFallbackStream);
    },
    { video: true },
    { token: tok1 },
  );
  assert.equal(staleRes.aborted, true);
  assert.equal(staleCalls, 0);
  guard.abort();
});

// ── 6. injectFileIntoInput ─────────────────────────────────────────────────────────────────────────

test("injectFileIntoInput populates input.files via DataTransfer and fires input + change events", () => {
  const doc = createStubDocument();
  const input = doc.createElement("input");
  input.type = "file";
  input.accept = "image/*";

  const seen = [];
  input.addEventListener("input", (ev) => seen.push({ type: ev.type, bubbles: ev.bubbles, count: input.files.length }));
  input.addEventListener("change", (ev) => seen.push({ type: ev.type, bubbles: ev.bubbles, count: input.files.length }));

  const fakeFile = { name: "photo.jpg", type: "image/jpeg", size: 1234 };
  const ok = injectFileIntoInput(input, fakeFile, {
    DataTransferCtor: StubDataTransfer,
    EventCtor: StubEvent,
  });

  assert.equal(ok, true);
  assert.equal(input.files.length, 1);
  assert.equal(input.files[0], fakeFile);
  assert.deepEqual(seen, [
    { type: "input", bubbles: true, count: 1 },
    { type: "change", bubbles: true, count: 1 },
  ]);

  // Refuses injection while disabled
  input.disabled = true;
  const blocked = injectFileIntoInput(input, fakeFile, {
    DataTransferCtor: StubDataTransfer,
    EventCtor: StubEvent,
  });
  assert.equal(blocked, false);
});

// ── 7. resolveAnchorElement & enhanceMediaInput / autoEnhanceMediaInputs ───────────────────────────

test("resolveAnchorElement escapes labels, role=button dropzones, and hidden ancestors", () => {
  const doc = createStubDocument();

  // Case 1: hidden input inside <label class="dropzone">
  const label = doc.createElement("label");
  label.className = "dropzone";
  const vidInput = doc.createElement("input");
  vidInput.type = "file";
  vidInput.accept = "video/*";
  vidInput.setAttribute("hidden", "");
  label.append(vidInput);
  doc.body.append(label);
  assert.equal(resolveAnchorElement(vidInput, doc), label);

  // Case 2: hidden input inside <div role="button" class="dropzone">
  const dropDiv = doc.createElement("div");
  dropDiv.setAttribute("role", "button");
  dropDiv.className = "dropzone";
  const imgInput = doc.createElement("input");
  imgInput.type = "file";
  imgInput.accept = "image/*";
  imgInput.setAttribute("hidden", "");
  dropDiv.append(imgInput);
  doc.body.append(dropDiv);
  assert.equal(resolveAnchorElement(imgInput, doc), dropDiv);

  // Case 3: input inside hidden ancestor with external visible <label for="...">
  const hiddenWrap = doc.createElement("div");
  hiddenWrap.setAttribute("hidden", "");
  const hiddenInput = doc.createElement("input");
  hiddenInput.id = "extAudio";
  hiddenInput.type = "file";
  hiddenInput.accept = "audio/*";
  hiddenWrap.append(hiddenInput);
  const extLabel = doc.createElement("label");
  extLabel.setAttribute("for", "extAudio");
  doc.body.append(extLabel, hiddenWrap);
  assert.equal(resolveAnchorElement(hiddenInput, doc), extLabel);

  // Case 4: nested <label> inside outer .dropzone -> escapes to OUTERMOST .dropzone!
  const outerDrop = doc.createElement("div");
  outerDrop.className = "dropzone";
  const innerLabel = doc.createElement("label");
  const nestedInput = doc.createElement("input");
  nestedInput.type = "file";
  nestedInput.accept = "image/*";
  nestedInput.setAttribute("hidden", "");
  innerLabel.append(nestedInput);
  outerDrop.append(innerLabel);
  doc.body.append(outerDrop);
  assert.equal(resolveAnchorElement(nestedInput, doc), outerDrop);

  // Case 5: input inside [hidden] ancestor inside outer .dropzone (no external label) -> escapes to outer .dropzone
  const outerDrop2 = doc.createElement("div");
  outerDrop2.className = "om-dropzone";
  const innerHidden = doc.createElement("div");
  innerHidden.setAttribute("hidden", "");
  const hiddenNestedInput = doc.createElement("input");
  hiddenNestedInput.type = "file";
  hiddenNestedInput.accept = "image/*";
  innerHidden.append(hiddenNestedInput);
  outerDrop2.append(innerHidden);
  doc.body.append(outerDrop2);
  assert.equal(resolveAnchorElement(hiddenNestedInput, doc), outerDrop2);

  // Case 6: hidden external <label for="..."> is ignored; escapes outermost [hidden] ancestor instead
  const hiddenLabelWrap = doc.createElement("div");
  hiddenLabelWrap.setAttribute("hidden", "");
  const hiddenLabel = doc.createElement("label");
  hiddenLabel.setAttribute("for", "onlyHiddenLbl");
  hiddenLabelWrap.append(hiddenLabel);
  const outerHidden = doc.createElement("div");
  outerHidden.setAttribute("hidden", "");
  const deepHidden = doc.createElement("div");
  deepHidden.setAttribute("hidden", "");
  const deepInput = doc.createElement("input");
  deepInput.id = "onlyHiddenLbl";
  deepInput.type = "file";
  deepInput.accept = "audio/*";
  deepHidden.append(deepInput);
  outerHidden.append(deepHidden);
  doc.body.append(hiddenLabelWrap, outerHidden);
  assert.equal(resolveAnchorElement(deepInput, doc), outerHidden);
});

test("autoEnhanceMediaInputs enhances media inputs, skips opt-outs/non-media, syncs disabled, and tears down cleanly", () => {
  const prevMO = globalThis.MutationObserver;
  const prevDT = globalThis.DataTransfer;
  const prevEvent = globalThis.Event;
  globalThis.MutationObserver = StubMutationObserver;
  globalThis.DataTransfer = StubDataTransfer;
  globalThis.Event = StubEvent;

  try {
    const doc = createStubDocument();

    // 1. Eligible image input inside clickable dropzone
    const drop = doc.createElement("div");
    drop.className = "dropzone";
    drop.setAttribute("role", "button");
    const imgInput = doc.createElement("input");
    imgInput.type = "file";
    imgInput.accept = "image/*";
    imgInput.setAttribute("hidden", "");
    drop.append(imgInput);

    // 2. Eligible audio input (starts disabled!)
    const audInput = doc.createElement("input");
    audInput.type = "file";
    audInput.accept = "audio/*";
    audInput.disabled = true;

    // 3. Opt-out input via data-no-media-enhance
    const skipInput = doc.createElement("input");
    skipInput.type = "file";
    skipInput.accept = "image/*";
    skipInput.setAttribute("data-no-media-enhance", "");

    // 4. Input inside .cap (lib/capture-ux.js)
    const capWrap = doc.createElement("div");
    capWrap.className = "cap";
    capWrap.setAttribute("data-kind", "file");
    const capInput = doc.createElement("input");
    capInput.type = "file";
    capInput.accept = "image/*";
    capWrap.append(capInput);

    // 5. Non-media CSV input
    const csvInput = doc.createElement("input");
    csvInput.type = "file";
    csvInput.accept = ".csv,text/csv";

    doc.body.append(drop, audInput, skipInput, capWrap, csvInput);

    const enhanced = autoEnhanceMediaInputs(doc);
    assert.equal(enhanced.count, 2, "only the 2 eligible media inputs should be enhanced");
    assert.ok(doc.getElementById("media-input-enhance-css"), "token stylesheet injected once");

    // Verify image bar sits AFTER dropzone (not nested inside it)
    const [imgCtl, audCtl] = enhanced.controllers;
    assert.equal(imgCtl.bar.parentNode, doc.body);
    assert.equal(drop.nextSibling, imgCtl.bar);
    assert.equal(imgInput.getAttribute("data-media-enhanced"), "1");

    // Verify dynamic disabled sync via MutationObserver
    assert.equal(audCtl.buttons.length, 1);
    assert.equal(audCtl.buttons[0].disabled, true);
    assert.equal(audCtl.bar.dataset.disabled, "true");
    audInput.disabled = false;
    assert.equal(audCtl.buttons[0].disabled, false);
    assert.equal(audCtl.bar.dataset.disabled, "false");
    audInput.disabled = true;
    assert.equal(audCtl.buttons[0].disabled, true);

    // Re-running autoEnhanceMediaInputs is idempotent
    const secondRun = autoEnhanceMediaInputs(doc);
    assert.equal(secondRun.count, 0);

    // Skipped inputs remain untouched
    assert.equal(skipInput.getAttribute("data-media-enhanced"), null);
    assert.equal(capInput.getAttribute("data-media-enhanced"), null);
    assert.equal(csvInput.getAttribute("data-media-enhanced"), null);

    // Clean destroy removes bars and attribute markers
    enhanced.destroy();
    assert.equal(doc.querySelectorAll(".mie-bar").length, 0);
    assert.equal(imgInput.getAttribute("data-media-enhanced"), null);
  } finally {
    globalThis.MutationObserver = prevMO;
    globalThis.DataTransfer = prevDT;
    globalThis.Event = prevEvent;
  }
});

test("enhanceMediaInput omits duplicate capture button when page already has native mic/camera control", () => {
  const doc = createStubDocument();
  const existingRec = doc.createElement("button");
  existingRec.id = "rec";
  existingRec.textContent = "● Record";
  const audInput = doc.createElement("input");
  audInput.type = "file";
  audInput.accept = "audio/*";
  doc.body.append(existingRec, audInput);

  const ctl = enhanceMediaInput(audInput, { root: doc });
  assert.ok(ctl);
  assert.equal(ctl.existing.hasLiveCapture, true);
  assert.equal(ctl.buttons.length, 0, "must not duplicate the page's existing Record mic button");
  assert.ok(ctl.bar.textContent.includes("Drop audio here"), "still provides drag-and-drop affordance");
  ctl.destroy();
});

test("global paste and full-page drop respect editable focus, defaultPrevented, multi-kind routing, and wrong-type errors", () => {
  const prevMO = globalThis.MutationObserver;
  const prevDT = globalThis.DataTransfer;
  const prevEvent = globalThis.Event;
  globalThis.MutationObserver = StubMutationObserver;
  globalThis.DataTransfer = StubDataTransfer;
  globalThis.Event = StubEvent;

  try {
    const doc = createStubDocument();
    const imgInput = doc.createElement("input");
    imgInput.type = "file";
    imgInput.accept = "image/*";
    const vidInput = doc.createElement("input");
    vidInput.type = "file";
    vidInput.accept = "video/*";
    const textBox = doc.createElement("input");
    textBox.type = "text";
    doc.body.append(imgInput, vidInput, textBox);

    let imgChanges = 0;
    let vidChanges = 0;
    imgInput.addEventListener("change", () => { imgChanges += 1; });
    vidInput.addEventListener("change", () => { vidChanges += 1; });

    const enhanced = autoEnhanceMediaInputs(doc);
    assert.equal(enhanced.count, 2);

    const pngFile = { name: "clip.png", type: "image/png", size: 512 };
    const mp4File = { name: "movie.mp4", type: "video/mp4", size: 2048 };
    const csvFile = { name: "data.csv", type: "text/csv", size: 64 };

    // 1. Paste while focused inside a text input must NOT hijack paste
    doc.activeElement = textBox;
    const ignoredPaste = new StubEvent("paste", {
      target: textBox,
      clipboardData: { items: [{ kind: "file", type: "image/png", getAsFile: () => pngFile }] },
    });
    doc.dispatchEvent(ignoredPaste);
    assert.equal(imgChanges, 0);
    assert.equal(ignoredPaste.defaultPrevented, false);

    // 2. Paste when NOT focused in an editable field injects image & fires change
    doc.activeElement = doc.body;
    const validPaste = new StubEvent("paste", {
      target: doc.body,
      clipboardData: { items: [{ kind: "file", type: "image/png", getAsFile: () => pngFile }] },
    });
    doc.dispatchEvent(validPaste);
    assert.equal(imgChanges, 1);
    assert.equal(imgInput.files[0], pngFile);
    assert.equal(validPaste.defaultPrevented, true);

    // 3. Window drop respects defaultPrevented (custom page dropzone already handled it)
    const preHandledDrop = new StubEvent("drop", {
      dataTransfer: { files: [mp4File] },
    });
    preHandledDrop.preventDefault();
    doc.defaultView.dispatchEvent(preHandledDrop);
    assert.equal(vidChanges, 0);

    // 4. Unhandled window drop routes video file to the video input cleanly
    const videoDrop = new StubEvent("drop", {
      dataTransfer: { files: [mp4File] },
    });
    doc.defaultView.dispatchEvent(videoDrop);
    assert.equal(vidChanges, 1);
    assert.equal(vidInput.files[0], mp4File);
    assert.equal(videoDrop.defaultPrevented, true);

    // 5. Wrong file type drop prevents navigation and shows inline error (no crash, no change)
    const badDrop = new StubEvent("drop", {
      dataTransfer: { files: [csvFile] },
    });
    doc.defaultView.dispatchEvent(badDrop);
    assert.equal(imgChanges, 1);
    assert.equal(vidChanges, 1);
    assert.equal(badDrop.defaultPrevented, true);
    const feedback = doc.querySelector(".mie-feedback.is-error");
    assert.ok(feedback && feedback.textContent.includes("Unsupported file"));

    // 6. Matching file dropped onto window while input is disabled reports "busy", not "Unsupported file"
    imgInput.disabled = true;
    const busyDrop = new StubEvent("drop", {
      dataTransfer: { files: [pngFile] },
    });
    doc.defaultView.dispatchEvent(busyDrop);
    assert.equal(imgChanges, 1);
    assert.equal(busyDrop.defaultPrevented, true);
    const imgBarFeedback = enhanced.controllers[0].bar.querySelector(".mie-feedback.is-error");
    assert.ok(
      imgBarFeedback && imgBarFeedback.textContent.includes("Input is currently busy"),
      `expected busy message, got: ${imgBarFeedback?.textContent}`,
    );

    enhanced.destroy();
  } finally {
    globalThis.MutationObserver = prevMO;
    globalThis.DataTransfer = prevDT;
    globalThis.Event = prevEvent;
  }
});

// ── 8. classifyMediaError ──────────────────────────────────────────────────────────────────────────

test("classifyMediaError maps permission, device, busy, and unsupported errors clearly", () => {
  const denied = classifyMediaError({ name: "NotAllowedError" }, "camera");
  assert.equal(denied.code, "denied");
  assert.equal(denied.canRetry, true);

  const missing = classifyMediaError({ name: "NotFoundError" }, "microphone");
  assert.equal(missing.code, "unavailable");
  assert.equal(missing.canRetry, true);

  const busy = classifyMediaError({ name: "NotReadableError" }, "camera");
  assert.equal(busy.code, "busy");
  assert.equal(busy.canRetry, true);

  const unsup = classifyMediaError({ name: "UnsupportedError", message: "HTTPS required" }, "camera");
  assert.equal(unsup.code, "unsupported");
  assert.equal(unsup.canRetry, false);
});

// ── 9. Static Security & Design-System Invariants ──────────────────────────────────────────────────

test("lib/media-input-enhance.js contains ZERO HTML injection sinks", () => {
  const code = stripComments(SRC);
  for (const sink of [
    "innerHTML",
    "outerHTML",
    "insertAdjacentHTML",
    "document.write",
    "createContextualFragment",
    '"text/html"',
    "'text/html'",
    "srcdoc",
  ]) {
    assert.ok(!code.includes(sink), `lib/media-input-enhance.js must not contain HTML sink: ${sink}`);
  }
});

test("MEDIA_INPUT_CSS contains ZERO raw hex color literals and enforces >=44px tap targets + reduced motion", () => {
  const cssNoComments = MEDIA_INPUT_CSS.replace(/\/\*[\s\S]*?\*\//g, "");
  const hexMatches = cssNoComments.match(/#[0-9a-fA-F]{3,8}\b/g);
  assert.equal(hexMatches, null, `MEDIA_INPUT_CSS must use design-system tokens only, found: ${hexMatches}`);

  assert.match(MEDIA_INPUT_CSS, /min-block-size:\s*max\(2\.75rem,\s*44px\)/);
  assert.match(MEDIA_INPUT_CSS, /min-inline-size:\s*max\(2\.75rem,\s*44px\)/);
  assert.match(MEDIA_INPUT_CSS, /@starting-style/);
  assert.match(MEDIA_INPUT_CSS, /transition-behavior:\s*allow-discrete/);
  assert.match(MEDIA_INPUT_CSS, /@media\s*\(prefers-reduced-motion:\s*reduce\)/);
  assert.match(MEDIA_INPUT_CSS, /\.mie-dialog\s+\[hidden\]/);
  assert.match(MEDIA_INPUT_CSS, /\.mie-preview-canvas\[hidden\]/);
  assert.match(MEDIA_INPUT_CSS, /\.mie-review-video\[hidden\]/);

  // Verify native closedby="any" + Safari backdrop fallback + reduced-motion meter throttle exist in source
  const code = stripComments(SRC);
  assert.match(code, /closedby:\s*"any"/);
  assert.match(code, /"closedBy"\s+in\s+HTMLDialogElement\.prototype/);
  assert.match(code, /prefers-reduced-motion:\s*reduce/);
});
