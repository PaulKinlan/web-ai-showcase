// Deterministic tests for the homepage discovery/search core (node:test, no browser).
// Run: node --test test/home-core.test.mjs
//
// Covers: stable/unique section ids, every jump link resolving to a rendered section, ?q= round-trip,
// built-only + lexical search payload, HTML escaping, curated config integrity, intent-chip validity,
// and corpus support for representative intent queries (the actual ranking is validated in-browser).

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import {
  CAPABILITY_GROUPS,
  capabilityGroupsFor,
  CURATED,
  curatedFor,
  DEFAULT_HOMEPAGE_SEARCH_K,
  densityLabel,
  esc,
  filterBuiltModels,
  homepageSearchPayload,
  INSTANT_MAX_MB,
  INTENT_CHIPS,
  matchCachedSlugs,
  MODALITY_BLURB,
  MODALITY_LABEL,
  MODALITY_ORDER,
  normalizeDensity,
  normalizeFilter,
  orderedSections,
  QUICK_FILTERS,
  quickFilterLabel,
  readQuery,
  sectionId,
  VIEW_DENSITIES,
  writeQuery,
} from "../home-core.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const models = JSON.parse(readFileSync(join(root, "models.json"), "utf8")).models;
const built = models.filter((m) => m.status === "built");

test("sectionId is deterministic, safe, and stable across calls", () => {
  assert.equal(sectionId("vision"), "cat-vision");
  assert.equal(sectionId("vision-language"), "cat-vision-language");
  assert.equal(sectionId("audio-language"), "cat-audio-language");
  assert.equal(sectionId("code"), "cat-code");
  // stable across calls
  assert.equal(sectionId("text"), sectionId("text"));
  // defensive sanitization of an odd value → still a valid, prefixed id
  assert.match(sectionId("Weird / Modality!"), /^cat-[a-z0-9-]+$/);
  assert.equal(sectionId(""), "cat-other");
});

test("orderedSections yields unique ids covering every built modality, known-first", () => {
  const secs = orderedSections(built);
  const ids = secs.map((s) => s.id);
  // unique
  assert.equal(new Set(ids).size, ids.length, "section ids must be unique");
  // every built modality is represented exactly once
  const builtModalities = new Set(built.map((m) => m.modality || "other"));
  assert.equal(secs.length, builtModalities.size);
  for (const key of builtModalities) {
    assert.ok(secs.find((s) => s.key === key), `missing section for modality ${key}`);
  }
  // ids match sectionId(key) — so jump links (#id) resolve to the rendered <h2 id>
  for (const s of secs) assert.equal(s.id, sectionId(s.key));
  // counts sum to total built (no demo dropped, no double-count)
  assert.equal(secs.reduce((n, s) => n + s.count, 0), built.length);
  // known modalities appear before unknown, in MODALITY_ORDER
  const knownIdx = secs.filter((s) => MODALITY_ORDER.includes(s.key)).map((s) =>
    MODALITY_ORDER.indexOf(s.key)
  );
  assert.deepEqual(knownIdx, [...knownIdx].sort((a, b) => a - b));
});

test("every jump link targets an existing unique section id", () => {
  const secs = orderedSections(built);
  const idSet = new Set(secs.map((s) => s.id));
  // The jump nav is generated from exactly these sections; each href="#id" must resolve.
  for (const s of secs) assert.ok(idSet.has(s.id));
  // no jump link points at a non-rendered/duplicate id
  assert.equal(idSet.size, secs.length);
});

test("query URL round-trips through ?q= (bookmark/back-forward safe)", () => {
  for (const q of ["", "whisper", "remove background", "chat  ", "  depth  "]) {
    const round = readQuery(writeQuery({ q })).q;
    assert.equal(round, q.trim());
  }
  assert.equal(writeQuery({ q: "" }), "");
  assert.equal(writeQuery({ q: "a b" }), "?q=a+b");
  assert.equal(readQuery("?q=hello+world").q, "hello world");
  // extraneous params are ignored (only q is our state)
  assert.equal(readQuery("?foo=1&q=x").q, "x");
});

test("homepage search payload is always built-only + lexical and dynamically sizes k above built count", () => {
  const p = homepageSearchPayload("  transcribe  ");
  assert.equal(p.q, "transcribe");
  assert.deepEqual(p.filters, { status: ["built"] });
  assert.equal(p.mode, "lexical");
  assert.ok(p.k >= DEFAULT_HOMEPAGE_SEARCH_K);
  assert.ok(p.k > built.length, `default k (${p.k}) must exceed built count (${built.length}) to avoid silent truncation`);
  const scaled = homepageSearchPayload("x", { builtCount: 2400 });
  assert.ok(scaled.k >= 2650, `dynamic k (${scaled.k}) should scale above builtCount + headroom`);
  const explicit = homepageSearchPayload("x", { k: 40, cursor: 60 });
  assert.equal(explicit.k, 40);
  assert.equal(explicit.cursor, 60);
});

test("esc neutralizes HTML/attribute injection", () => {
  assert.equal(
    esc(`<img src=x onerror="alert(1)">`),
    "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;",
  );
  assert.equal(esc(`a & b`), "a &amp; b");
  assert.equal(esc(`o'malley`), "o&#39;malley");
  assert.equal(esc(null), "");
  assert.equal(esc(undefined), "");
});

test("curated config resolves only to real, built demos (no drift)", () => {
  const resolved = curatedFor(built);
  assert.ok(resolved.length >= 6, "expected a healthy curated set");
  for (const c of resolved) {
    assert.equal(c.model.status, "built");
    assert.equal(c.model.slug, c.slug);
    assert.ok(c.why && c.why.length > 3);
  }
  // Every curated slug that exists must be built; warn-fail on a stale slug.
  const bySlug = new Map(models.map((m) => [m.slug, m]));
  for (const c of CURATED) {
    const m = bySlug.get(c.slug);
    assert.ok(m, `curated slug not in catalogue: ${c.slug}`);
    assert.equal(m.status, "built", `curated slug not built: ${c.slug}`);
  }
});

test("intent chips are well-formed", () => {
  assert.ok(INTENT_CHIPS.length >= 6);
  for (const chip of INTENT_CHIPS) {
    assert.ok(chip.label && chip.label.length > 2);
    assert.ok(chip.q && chip.q.trim().length > 2);
  }
});

// ── Corpus support for representative intent queries ────────────────────────────────────────────────
// The real BM25 ranking runs in search/worker.js and is validated in-browser (DevTools MCP). Here we
// assert the DATA supports each intent: at least one BUILT demo of the expected task carries the query's
// terms in its searchable text, so lexical search will surface it.
test("index corpus supports representative intent queries (built demos present + termful)", () => {
  let index;
  try {
    index = JSON.parse(readFileSync(join(root, "search/index/index.json"), "utf8"));
  } catch {
    // Index is a generated artifact; skip if absent in this checkout rather than fail spuriously.
    return;
  }
  const docs = index.docs || [];
  const builtDocs = docs.filter((d) => d.status === "built");
  assert.equal(
    builtDocs.length,
    built.length,
    `search index built count (${builtDocs.length}) must match models.json built count (${built.length})`,
  );
  const indexedSlugs = new Set(builtDocs.map((d) => d.slug));
  for (const m of built) {
    assert.ok(indexedSlugs.has(m.slug), `built model missing from search index: ${m.slug}`);
  }
  const indexedModalities = new Set(builtDocs.map((d) => d.modality));
  for (const m of built) {
    assert.ok(indexedModalities.has(m.modality), `built modality missing from search index: ${m.modality}`);
  }
  for (const slug of ["gemma-4-e2b-it-qat-mobile-onnx", "beat-this-onnx", "prompt-injection-guard-small"]) {
    assert.ok(indexedSlugs.has(slug), `Batch M2A built model missing from search index: ${slug}`);
  }

  const textOf = (d) =>
    [d.name, d.blurb, d.unlocks, d.task, d.family, d.canonicalFamily, d.modality, d.hfId]
      .filter(Boolean).join(" ").toLowerCase();

  // (query terms that must co-occur) → a task the surfaced built demo should have
  const cases = [
    {
      terms: ["transcribe", "speech"],
      anyTerm: ["transcribe", "speech", "asr", "audio"],
      task: "automatic-speech-recognition",
    },
    {
      terms: ["background"],
      anyTerm: ["background", "matting", "remove"],
      taskLike: "segmentation",
    },
    { terms: ["depth"], anyTerm: ["depth"], task: "depth-estimation" },
    { terms: ["translate"], anyTerm: ["translat"], task: "translation" },
    {
      terms: ["object", "detection"],
      anyTerm: ["detect", "object", "bounding"],
      task: "object-detection",
    },
  ];

  for (const c of cases) {
    const hit = builtDocs.find((d) => {
      const t = textOf(d);
      const termMatch = c.anyTerm.some((w) => t.includes(w));
      const taskMatch = c.task
        ? d.task === c.task
        : c.taskLike
        ? String(d.task).includes(c.taskLike)
        : true;
      return termMatch && taskMatch;
    });
    assert.ok(
      hit,
      `no built demo supports intent ${JSON.stringify(c.terms)} (task ${c.task || c.taskLike})`,
    );
  }
});

test("quick filters normalize, label, round-trip in query URLs, and filter built models accurately", () => {
  assert.deepEqual(
    QUICK_FILTERS.map((f) => f.id),
    ["all", "instant", "webgpu", "wasm", "cached"],
  );
  assert.equal(normalizeFilter("WebGPU"), "webgpu");
  assert.equal(normalizeFilter("unknown-filter"), "all");
  assert.equal(normalizeFilter(""), "all");

  assert.equal(quickFilterLabel("cached", { cachedCount: 0 }), "Cached on device");
  assert.equal(quickFilterLabel("cached", { cachedCount: 4 }), "Cached on device (4)");
  assert.equal(quickFilterLabel("instant"), "Instant (≤ 50 MB)");

  // URL round-trip for filter + q
  assert.equal(writeQuery({ q: "", filter: "all" }), "");
  assert.equal(writeQuery({ q: "", filter: "instant" }), "?filter=instant");
  assert.equal(writeQuery({ q: "speech", filter: "webgpu" }), "?q=speech&filter=webgpu");
  assert.deepEqual(readQuery("?filter=wasm"), { q: "", filter: "wasm" });
  assert.deepEqual(readQuery("?q=depth&filter=cached"), { q: "depth", filter: "cached" });
  assert.deepEqual(readQuery("?filter=bogus"), { q: "", filter: "all" });

  // Filtering real built catalogue
  const all = filterBuiltModels(built, "all");
  assert.equal(all.length, built.length);

  const instant = filterBuiltModels(built, "instant");
  assert.ok(instant.length > 0 && instant.length < built.length);
  for (const m of instant) {
    assert.ok(typeof m.sizeMB === "number" && m.sizeMB <= INSTANT_MAX_MB);
  }

  const webgpu = filterBuiltModels(built, "webgpu");
  const wasm = filterBuiltModels(built, "wasm");
  assert.ok(webgpu.length > 0 && wasm.length > 0);
  assert.equal(webgpu.length + wasm.length, built.length);
  for (const m of webgpu) assert.equal(m.backend, "webgpu");
  for (const m of wasm) assert.notEqual(m.backend, "webgpu");

  // Cached model matching (IndexedDB records + Cache Storage URLs + cachedHint)
  const sample = [
    { slug: "a", hfId: "Xenova/model-a" },
    { slug: "b", hfId: "onnx-community/model-b" },
    { slug: "c", hfId: "org/model-c", cachedHint: "org/model-c-webgpu" },
    { slug: "d", hfId: "org/model-d" },
  ];
  const cachedSlugs = matchCachedSlugs(sample, {
    recordModelIds: ["Xenova/model-a"],
    cacheUrls: [
      "https://huggingface.co/onnx-community/model-b/resolve/main/onnx/model.onnx",
      "https://huggingface.co/models/org%2Fmodel-c-webgpu/resolve/main/config.json",
    ],
  });
  assert.deepEqual([...cachedSlugs].sort(), ["a", "b", "c"]);
  assert.deepEqual(
    filterBuiltModels(sample, "cached", { cachedSlugs }).map((m) => m.slug),
    ["a", "b", "c"],
  );
});

test("modality labels and blurbs cover time-series, tabular, vision-text, protein, and every built modality cleanly", () => {
  for (const key of ["time-series", "tabular", "vision-text", "protein", "video", "multimodal"]) {
    assert.ok(MODALITY_LABEL[key], `missing MODALITY_LABEL for ${key}`);
    assert.ok(MODALITY_BLURB[key], `missing MODALITY_BLURB for ${key}`);
    assert.ok(MODALITY_ORDER.includes(key), `MODALITY_ORDER should include ${key}`);
  }
  assert.notEqual(MODALITY_LABEL["vision-text"], "Vision Text", "vision-text must have a crisp human label");

  // Every built modality in models.json must map to an explicit MODALITY_LABEL and MODALITY_BLURB.
  const secs = orderedSections(built);
  for (const s of secs) {
    assert.ok(MODALITY_LABEL[s.key], `built modality '${s.key}' missing explicit MODALITY_LABEL`);
    assert.ok(s.blurb && s.blurb.length > 5, `built modality '${s.key}' missing blurb`);
  }

  // Synthetic check for tabular (currently pending) + time-series
  const synthetic = orderedSections([
    { slug: "ts-a", modality: "time-series" },
    { slug: "tab-a", modality: "tabular" },
    { slug: "vt-a", modality: "vision-text" },
  ]);
  assert.deepEqual(
    synthetic.map((s) => ({ key: s.key, id: s.id, label: s.label })),
    [
      { key: "vision-text", id: "cat-vision-text", label: MODALITY_LABEL["vision-text"] },
      { key: "time-series", id: "cat-time-series", label: MODALITY_LABEL["time-series"] },
      { key: "tabular", id: "cat-tabular", label: MODALITY_LABEL["tabular"] },
    ],
  );
});

test("view density helpers normalize and label Cards | Compact modes safely", () => {
  assert.deepEqual([...VIEW_DENSITIES], ["cards", "compact"]);
  assert.equal(normalizeDensity("cards"), "cards");
  assert.equal(normalizeDensity("COMPACT"), "compact");
  assert.equal(normalizeDensity("  compact  "), "compact");
  assert.equal(normalizeDensity("grid"), "cards");
  assert.equal(normalizeDensity(""), "cards");
  assert.equal(normalizeDensity(null), "cards");
  assert.equal(densityLabel("cards"), "Cards");
  assert.equal(densityLabel("compact"), "Compact");
  assert.equal(densityLabel("bogus"), "Cards");
});

test("CAPABILITY_GROUPS defines 4 unified intent pillars backed by real built starter demos", () => {
  assert.equal(CAPABILITY_GROUPS.length, 4);
  const resolved = capabilityGroupsFor(built);
  assert.equal(resolved.length, 4);
  for (const group of resolved) {
    assert.ok(group.id && group.title && group.blurb);
    assert.ok(group.intents.length >= 3, `${group.id} should provide >= 3 intent actions`);
    for (const intent of group.intents) {
      assert.ok(intent.label.length > 2 && intent.q.trim().length > 2);
    }
    assert.ok(group.starter, `${group.id} starterSlug '${group.starterSlug}' must resolve to a built model`);
    assert.equal(group.starter.status, "built");
  }
});

test("homepage index.html and home.js uphold site-shell, token-only CSS, and zero-.innerHTML invariants", () => {
  const html = readFileSync(join(root, "index.html"), "utf8");
  const js = readFileSync(join(root, "home.js"), "utf8");
  const style = html.match(/<style>([\s\S]*?)<\/style>/i)?.[1] || "";

  assert.doesNotMatch(js, /\.innerHTML\b/, "home.js must contain zero .innerHTML");
  assert.match(js, /mountSiteShell\(\{\s*active:\s*"home",\s*rootPrefix:\s*""\s*\}\)/);
  assert.match(js, /from\s+["']\.\/lib\/safe-url\.js["']/);

  assert.doesNotMatch(style, /#[0-9a-fA-F]{3,8}\b/, "index.html CSS must use design tokens only");
  assert.doesNotMatch(style, /var\(--(?:ok|err)\b/, "index.html CSS must use --good/--bad, never --ok/--err");
  assert.match(html, /class="site-shell-bar"[^>]*data-site-shell/);
  assert.match(html, /<h1>Every model, running in your browser\.<\/h1>/);
  assert.match(html, /content="Search 500\+/);
  assert.match(html, /id="density-toggle"/);
  assert.match(html, /data-density="compact"/);
  assert.match(style, /\.catalogue-section\s*\{[^}]*scroll-margin-top:\s*4\.5rem;/);
  assert.match(style, /\.no-results a,\s*\.no-results button\s*\{[^}]*min-block-size:\s*2\.75rem;/);
});
