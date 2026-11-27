// Unit and structural contract tests for /showcases/, /showcases/ai-lens/, lib/show-code.js,
// and the homepage Featured Visual Showcases strip. Browser-free & network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  extractSourceSnippet,
  resolveSourceUrl,
  SHOW_CODE_STYLES,
} from "../lib/show-code.js";
import { PUBLIC_DIRECTORIES, publicPath } from "../worker.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

test("lib/show-code.js: resolveSourceUrl allows same-origin paths and rejects unsafe/cross-origin URLs", () => {
  assert.equal(
    resolveSourceUrl("../lib/model-loader.js", "https://webai.show/showcases/"),
    "https://webai.show/lib/model-loader.js",
  );
  assert.equal(
    resolveSourceUrl("./worker.js", "https://webai.show/showcases/ai-lens/"),
    "https://webai.show/showcases/ai-lens/worker.js",
  );
  assert.equal(resolveSourceUrl("https://evil.example/a.js", "https://webai.show/showcases/"), null);
  assert.equal(resolveSourceUrl("javascript:alert(1)", "https://webai.show/showcases/"), null);
  assert.equal(resolveSourceUrl("data:text/javascript,alert(1)", "https://webai.show/showcases/"), null);
  assert.equal(resolveSourceUrl("blob:https://webai.show/123", "https://webai.show/showcases/"), null);
  assert.equal(resolveSourceUrl("", "https://webai.show/"), null);
});

test("lib/show-code.js: extractSourceSnippet slices inclusive 1-based line ranges cleanly", () => {
  const sample = "a\nb\nc\nd\ne\n";
  const all = extractSourceSnippet(sample);
  assert.equal(all.text, "a\nb\nc\nd\ne");
  assert.equal(all.totalLines, 5);
  assert.equal(all.truncated, false);

  const sliced = extractSourceSnippet(sample, { lines: "2-4" });
  assert.equal(sliced.text, "b\nc\nd");
  assert.equal(sliced.startLine, 2);
  assert.equal(sliced.endLine, 4);
  assert.equal(sliced.truncated, true);

  const clamped = extractSourceSnippet(sample, { lines: "4-99" });
  assert.equal(clamped.text, "d\ne");
  assert.equal(clamped.endLine, 5);

  const single = extractSourceSnippet(sample, { lines: "3" });
  assert.equal(single.text, "c");
});

test("lib/show-code.js styles use design tokens only (zero raw hex)", () => {
  assert.doesNotMatch(SHOW_CODE_STYLES, /#[0-9a-fA-F]{3,8}\b/);
});

test("worker.mjs exposes /showcases/ and /showcases/ai-lens/ publicly", () => {
  assert.ok(PUBLIC_DIRECTORIES.has("showcases"));
  assert.equal(publicPath("/showcases/"), true);
  assert.equal(publicPath("/showcases/ai-lens/"), true);
  assert.equal(publicPath("/showcases/thumbs/ai-lens.webp"), true);
});

test("showcases/index.html: all showcase cards, thumbnails, and show-code sources resolve on disk", () => {
  const html = readFileSync(join(ROOT, "showcases/index.html"), "utf8");
  const styleBlock = html.match(/<style>([\s\S]*?)<\/style>/)?.[1] || "";
  assert.doesNotMatch(styleBlock, /#[0-9a-fA-F]{3,8}\b/, "showcases/index.html CSS must use tokens only");

  const cardHrefs = [...html.matchAll(/<a class="idea" href="([^"]+)"/g)].map((m) => m[1]);
  assert.ok(cardHrefs.length >= 12, `expected >= 12 showcase cards, got ${cardHrefs.length}`);
  for (const href of cardHrefs) {
    const targetDir = resolve(ROOT, "showcases", href);
    assert.ok(
      existsSync(join(targetDir, "index.html")),
      `showcase card href missing index.html: ${href}`,
    );
  }

  const thumbSrcs = [...html.matchAll(/<img[^>]+src="(thumbs\/[^"]+\.webp)"/g)].map((m) => m[1]);
  assert.equal(thumbSrcs.length, cardHrefs.length, "every showcase card must have a webp thumbnail");
  for (const src of thumbSrcs) {
    assert.ok(existsSync(resolve(ROOT, "showcases", src)), `missing thumbnail: ${src}`);
  }

  const codeSrcs = [...html.matchAll(/<details\b[^>]*\bdata-src="([^"]+)"/g)].map((m) => m[1]);
  assert.ok(codeSrcs.length >= 6, "expected >= 6 /lib/ primitive show-code panels");
  for (const src of codeSrcs) {
    assert.ok(existsSync(resolve(ROOT, "showcases", src)), `missing data-src target: ${src}`);
  }
});

test("showcases/ai-lens/: uses shared model-loader, webai.js, tokens only, and canonical URL", () => {
  const html = readFileSync(join(ROOT, "showcases/ai-lens/index.html"), "utf8");
  const lensJs = readFileSync(join(ROOT, "showcases/ai-lens/lens.js"), "utf8");
  const workerJs = readFileSync(join(ROOT, "showcases/ai-lens/worker.js"), "utf8");

  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/ai-lens\/"/);
  const styleBlock = html.match(/<style>([\s\S]*?)<\/style>/)?.[1] || "";
  assert.doesNotMatch(styleBlock, /#[0-9a-fA-F]{3,8}\b/, "ai-lens CSS must use design tokens only");

  assert.match(lensJs, /createModelLoader/);
  assert.match(lensJs, /lib\/model-loader\.js/);
  assert.match(workerJs, /lib\/webai\.js/);
  assert.match(workerJs, /depth-anything-v2-small/);
  assert.match(workerJs, /yolos-tiny/);
  assert.match(workerJs, /table-transformer-structure-recognition-v1\.1-all/);
});

test("index.html: Featured Visual Showcases strip links and thumbnails all resolve cleanly", () => {
  const html = readFileSync(join(ROOT, "index.html"), "utf8");
  assert.match(html, /href="showcases\/"[^>]*>Visual Showcases</);

  const cards = [...html.matchAll(/<a class="showcase-card" href="([^"]+)"[\s\S]*?<img src="([^"]+)"/g)];
  assert.equal(cards.length, 6, "expected 6 featured showcase cards on homepage");
  for (const [, href, img] of cards) {
    assert.ok(existsSync(resolve(ROOT, href, "index.html")), `missing homepage showcase route: ${href}`);
    assert.ok(existsSync(resolve(ROOT, img)), `missing homepage showcase thumb: ${img}`);
  }
});
