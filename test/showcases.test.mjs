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
import {
  cardSearchHaystack,
  filterShowcaseCards,
  formatGalleryStatus,
  matchCachedShowcases,
  matchesShowcaseCard,
  normalizeCategory,
  normalizeTier,
  parseBackendsAttr,
  parseCardSizeMB,
  parseModelsAttr,
  readShowcaseQuery,
  SHOWCASE_CATEGORIES,
  SHOWCASE_TIERS,
  TIER1_MAX_MB,
  tierFilterLabel,
  tokenizeShowcaseQuery,
  writeShowcaseQuery,
} from "../showcases/showcases-core.mjs";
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

test("showcases/showcases-core.mjs: category/tier normalization, URL ?cat=&q=&tier= round-trip, and parsing", () => {
  assert.deepEqual(
    SHOWCASE_CATEGORIES.map((c) => c.id),
    ["all", "vision", "security", "audio", "workflows"],
  );
  assert.deepEqual(
    SHOWCASE_TIERS.map((t) => t.id),
    ["all", "tier1", "wasm", "webgpu", "cached"],
  );
  assert.equal(normalizeCategory("VISION"), "vision");
  assert.equal(normalizeCategory("bogus"), "all");
  assert.equal(normalizeTier("Tier-1"), "tier1");
  assert.equal(normalizeTier("WebGPU"), "webgpu");
  assert.equal(normalizeTier("unknown"), "all");

  assert.equal(tierFilterLabel("cached", { cachedCount: 0 }), "Cached on device");
  assert.equal(tierFilterLabel("cached", { cachedCount: 3 }), "Cached on device (3)");
  assert.equal(tierFilterLabel("tier1"), `Tier 1 (≤ ${TIER1_MAX_MB} MB)`);

  // URL state round-trip (?cat=&q=&tier=)
  assert.equal(writeShowcaseQuery({ cat: "all", q: "", tier: "all" }), "");
  assert.equal(writeShowcaseQuery({ cat: "audio", q: "beat midi", tier: "wasm" }), "?cat=audio&q=beat+midi&tier=wasm");
  assert.deepEqual(readShowcaseQuery(""), { cat: "all", q: "", tier: "all" });
  assert.deepEqual(readShowcaseQuery("?cat=vision&q=%20depth%20&tier=tier1"), {
    cat: "vision",
    q: "depth",
    tier: "tier1",
  });
  assert.deepEqual(readShowcaseQuery("?cat=invalid&tier=nope"), { cat: "all", q: "", tier: "all" });

  // Size, backend, model, and query parsing
  assert.equal(parseCardSizeMB("~26.3 MB total"), 26.3);
  assert.equal(parseCardSizeMB("~2.60 GB · WebGPU"), 2600);
  assert.equal(parseCardSizeMB("0 MB site download"), 0);
  assert.equal(parseCardSizeMB("no numeric size"), null);
  assert.deepEqual(parseBackendsAttr("wasm webgpu"), ["wasm", "webgpu"]);
  assert.deepEqual(parseBackendsAttr("webgpu"), ["webgpu"]);
  assert.deepEqual(parseBackendsAttr("", "WebGPU only"), ["webgpu"]);
  assert.deepEqual(parseBackendsAttr("", "CPU WASM + WebGPU"), ["wasm", "webgpu"]);
  assert.deepEqual(parseModelsAttr("org/a, org/b"), ["org/a", "org/b"]);
  assert.deepEqual(tokenizeShowcaseQuery("  Prompt Injection! "), ["prompt", "injection"]);
});

test("showcases/showcases-core.mjs: filters by category, search tokens, tier1/wasm/webgpu, and cached models", () => {
  const sample = [
    {
      href: "ai-lens/",
      cat: "vision",
      tier: "tier1",
      sizeMB: 90,
      backends: ["wasm"],
      models: ["onnx-community/depth-anything-v2-small", "Xenova/yolos-tiny"],
      title: "Drag an AI Vision Lens across depth, objects & tables",
      kicker: "Signature Showcase",
      desc: "Depth Anything v2 heatmaps and YOLOS-Tiny object radar.",
      tags: ["WASM · 60 fps"],
    },
    {
      href: "omni-desk/",
      cat: "workflows",
      tier: "tier2",
      sizeMB: 2600,
      backends: ["webgpu"],
      models: ["onnx-community/gemma-4-E2B-it-qat-mobile-ONNX"],
      title: "Multimodal Omni Desk",
      kicker: "Signature Showcase",
      desc: "Gemma 4 E2B unified text, vision & audio on WebGPU.",
      tags: ["~2.60 GB · WebGPU"],
    },
    {
      href: "../models/beat-this-onnx/practical/",
      cat: "audio",
      tier: "tier2",
      sizeMB: 190.9,
      backends: ["wasm"],
      models: ["musetric/beat-this-onnx"],
      title: "Batch-index DJ stems for BPM, downbeats & quantized MIDI",
      kicker: "Voice & Audio · Practical Batch Indexer",
      desc: "FIFO Web Worker queue with Pause, Resume, Cancel and OWASP CSV/JSON export.",
      tags: ["190.9 MB CPU WASM"],
    },
  ].map((c) => ({ ...c, _haystack: cardSearchHaystack(c) }));

  assert.equal(filterShowcaseCards(sample, {}).length, 3);
  assert.deepEqual(
    filterShowcaseCards(sample, { tier: "tier1" }).map((c) => c.href),
    ["ai-lens/"],
  );
  assert.deepEqual(
    filterShowcaseCards(sample, { tier: "webgpu" }).map((c) => c.href),
    ["omni-desk/"],
  );
  assert.deepEqual(
    filterShowcaseCards(sample, { tier: "wasm" }).map((c) => c.href),
    ["ai-lens/", "../models/beat-this-onnx/practical/"],
  );
  assert.deepEqual(
    filterShowcaseCards(sample, { cat: "audio", q: "beat midi" }).map((c) => c.href),
    ["../models/beat-this-onnx/practical/"],
  );
  assert.equal(matchesShowcaseCard(sample[0], { q: "gemma" }), false);

  // Explicit data-tier="tier2" must never be overridden by a small first-stage MB mention (e.g. 6.8 MB deskew + 713 MB OCR)
  const explicitTier2WithSmallFirstStage = {
    href: "global-ocr/",
    cat: "vision",
    tier: "tier2",
    sizeMB: 6.8,
    backends: ["wasm", "webgpu"],
    models: [],
    title: "Global OCR",
    desc: "6.8 MB deskew + 713 MB LightOnOCR-2-1B",
  };
  assert.equal(
    matchesShowcaseCard(explicitTier2WithSmallFirstStage, { tier: "tier1" }),
    false,
    "explicit tier='tier2' must override sizeMB <= 150 fallback",
  );
  assert.equal(
    matchesShowcaseCard({ href: "inferred/", cat: "vision", tier: null, sizeMB: 45, backends: ["wasm"] }, { tier: "tier1" }),
    true,
    "null/omitted tier should still fall back to sizeMB <= TIER1_MAX_MB",
  );

  const cachedHrefs = matchCachedShowcases(sample, {
    recordModelIds: ["Xenova/yolos-tiny"],
    cacheUrls: ["https://huggingface.co/musetric/beat-this-onnx/resolve/main/model.onnx"],
  });
  assert.deepEqual([...cachedHrefs].sort(), ["../models/beat-this-onnx/practical/", "ai-lens/"]);
  assert.deepEqual(
    filterShowcaseCards(sample, { tier: "cached" }, { cachedHrefs }).map((c) => c.href),
    ["ai-lens/", "../models/beat-this-onnx/practical/"],
  );

  assert.equal(formatGalleryStatus({ shown: 73, total: 73 }), "Showing all 73 visual showcases.");
  assert.equal(
    formatGalleryStatus({ shown: 1, total: 73, cat: "audio", q: "beat", tier: "wasm" }),
    "Showing 1 of 73 Voice & Audio showcases filtered by CPU WASM matching “beat”.",
  );
});

test("showcases/index.html & workflows/index.html: CWV image priority, content-visibility, Batch M2A promotions, and 468+ pipeline sync", () => {
  const html = readFileSync(join(ROOT, "showcases/index.html"), "utf8");
  const wfHtml = readFileSync(join(ROOT, "workflows/index.html"), "utf8");

  // Search input, runtime pills, URL state module, zero .innerHTML
  assert.match(html, /id="gallery-q"[^>]*type="search"|type="search"[^>]*id="gallery-q"/);
  assert.match(html, /data-tier="tier1"/);
  assert.match(html, /data-tier="wasm"/);
  assert.match(html, /data-tier="webgpu"/);
  assert.match(html, /data-tier="cached"/);
  assert.match(html, /from\s+["']\.\/showcases-core\.mjs["']/);
  assert.doesNotMatch(html, /\.innerHTML\b/, "showcases/index.html script must contain zero .innerHTML");

  // CWV image priority (optimize-image-priority):
  // fetchpriority="high" ONLY on 1-2 Row 1 LCP cards; never combined with loading="lazy"; cards 4+ lazy & deferred
  const cards = [...html.matchAll(/<a class="idea"([^>]*)>([\s\S]*?)<\/a>/g)];
  assert.ok(cards.length >= 73, `expected >= 73 showcase cards (70 + 3 M2A promotions), got ${cards.length}`);

  let fpHighCount = 0;
  for (let i = 0; i < cards.length; i++) {
    const attrs = cards[i][1];
    const body = cards[i][2];
    const imgTag = body.match(/<img[\s\S]*?\/>/)?.[0] || "";
    const isHigh = /fetchpriority="high"/.test(imgTag);
    const isLazy = /loading="lazy"/.test(imgTag);
    const isDeferred = /data-deferred="true"/.test(attrs);
    if (isHigh) fpHighCount++;
    assert.ok(!(isHigh && isLazy), `card #${i + 1} must not combine fetchpriority="high" with loading="lazy"`);
    assert.doesNotMatch(imgTag, /fetchpriority="low"/, `card #${i + 1} must not put fetchpriority="low" on lazy grid cards`);
    if (i < 2) {
      assert.ok(isHigh, `Row 1 LCP card #${i + 1} should have fetchpriority="high"`);
      assert.equal(isLazy, false, `Row 1 card #${i + 1} must not be lazy`);
      assert.equal(isDeferred, false, `Row 1 card #${i + 1} must not use content-visibility deferral`);
    } else if (i === 2) {
      assert.equal(isHigh, false, "only first 1-2 cards should use fetchpriority='high'");
      assert.equal(isLazy, false, "Row 1 card #3 should load eagerly");
      assert.equal(isDeferred, false, "Row 1 card #3 must not use content-visibility deferral");
    } else {
      assert.equal(isHigh, false, `below-the-fold card #${i + 1} must not have fetchpriority="high"`);
      assert.ok(isLazy, `card #${i + 1} (cards 4+) must use loading="lazy"`);
      assert.ok(isDeferred, `card #${i + 1} (cards 4+) must carry data-deferred="true"`);
    }
  }
  assert.equal(fpHighCount, 2, "exactly 2 Row-1 LCP cards should carry fetchpriority='high'");

  // Below-the-fold CSS content-visibility + contain-intrinsic-size
  assert.match(html, /\.idea\[data-deferred="true"\]\s*\{[^}]*content-visibility:\s*auto;[^}]*contain-intrinsic-size:/);

  // 3 promoted Batch M2A rungs present with valid WebP thumbs
  for (const [href, thumb] of [
    ["../models/gemma-4-e2b-it-qat-mobile-onnx/wild/", "thumbs/gemma4-stress-sweep.webp"],
    ["../models/prompt-injection-guard-small/wild/", "thumbs/prompt-injection-redteam.webp"],
    ["../models/beat-this-onnx/practical/", "thumbs/beat-this-batch-indexer.webp"],
  ]) {
    assert.ok(html.includes(`href="${href}"`), `missing promoted Batch M2A card: ${href}`);
    assert.ok(html.includes(`src="${thumb}"`), `missing promoted Batch M2A thumb: ${thumb}`);
  }

  // Updated pipeline counts (no stale 250+/258+/285+)
  assert.doesNotMatch(html, /\b25[08]\+\s*(?:multi-model\s+)?pipelines\b/i);
  assert.match(html, /468\+ multi-model pipelines/);
  assert.match(html, /468\+ pipelines/);
  assert.doesNotMatch(wfHtml, /\b285\+/);
  assert.match(wfHtml, /468\+/);

  // Explicit data-tier="tier2" cards on showcases/index.html must never leak into tier="tier1",
  // and 99.3 MB photo-vault/ must be classified as data-tier="tier1".
  assert.match(html, /href="photo-vault\/"[^>]*data-tier="tier1"/);
  for (const [, attrs, body] of cards) {
    const href = attrs.match(/href="([^"]+)"/)?.[1] || "";
    const cat = attrs.match(/data-cat="([^"]+)"/)?.[1] || "all";
    const tier = attrs.match(/data-tier="([^"]+)"/)?.[1] || null;
    const backends = parseBackendsAttr(attrs.match(/data-backend="([^"]+)"/)?.[1] || "");
    const rawText = body.replace(/<[^>]+>/g, " ");
    const cardDesc = { href, cat, tier, backends, sizeMB: parseCardSizeMB(rawText) };
    if (tier === "tier2") {
      assert.equal(
        matchesShowcaseCard(cardDesc, { tier: "tier1" }),
        false,
        `data-tier="tier2" card ${href} must not match Tier 1 filter`,
      );
    }
  }
});
