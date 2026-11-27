// Unit and contract tests for the Cloudflare Worker (worker.mjs), staging build
// (scripts/build-cloudflare.mjs), and wrangler.jsonc configuration.
// Browser-free, network-free — runs in the default Node test suite and CI.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import worker, {
  CACHE_CONTROL,
  CANONICAL_ORIGIN,
  createHandler,
  formatHeadersFile,
  htmlWithCanonical,
  ISOLATION_HEADERS,
  LEGACY_DEPLOY_HOSTS,
  PUBLIC_ROOT_FILES,
  publicPath,
  rewriteApplicationUrls,
  SITE_PREFIX,
  STATIC_ASSET_CACHE_CONTROL,
  STATIC_CACHE_PATHS,
} from "../worker.mjs";
import {
  buildCloudflareSite,
  buildModelsBuiltPayload,
  canonicalPathnameForFile,
  EXCLUDED_STAGE_DIRECTORIES,
  SLIM_BUILT_FIELDS,
} from "../scripts/build-cloudflare.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

function assertIsolated(response) {
  for (const [name, value] of Object.entries(ISOLATION_HEADERS)) {
    assert.equal(response.headers.get(name), value, name);
  }
  assert.equal(response.headers.get("cache-control"), CACHE_CONTROL);
}

function makeFixtureHandler() {
  const seen = [];
  const handle = createHandler((request) => {
    seen.push(request);
    const path = new URL(request.url).pathname;
    if (path.endsWith("media-pipeline.js")) {
      return Promise.resolve(
        new Response('import "/lib/helper.js";', {
          headers: { "content-type": "text/javascript", "set-cookie": "not-forwarded=1" },
        }),
      );
    }
    if (path.endsWith("sample.bin")) {
      return Promise.resolve(
        new Response(new Uint8Array([1, 2, 3]), {
          headers: { "content-type": "application/octet-stream" },
        }),
      );
    }
    return Promise.resolve(
      new Response(
        '<!doctype html><html><head><link rel="canonical" href="https://webai.show/" /><title>Every model</title></head><body><a href="/models/demo/">Demo</a></body></html>',
        { headers: { "content-type": "text/html", etag: '"cf-asset-etag"' } },
      ),
    );
  });
  return { handle, seen };
}

test("canonical root serves through ASSETS with isolation, canonical Link, and ETag preserved", async () => {
  const { handle, seen } = makeFixtureHandler();
  const response = await handle(new Request(`${CANONICAL_ORIGIN}/?q=audio`));
  assert.equal(response.status, 200);
  assert.equal(seen.length, 1);
  assert.equal(new URL(seen[0].url).pathname, "/");
  assert.equal(response.headers.get("link"), '<https://webai.show/>; rel="canonical"');
  assert.equal(response.headers.get("etag"), '"cf-asset-etag"');
  assertIsolated(response);
});

test("default Worker export delegates to env.ASSETS.fetch", async () => {
  let called = 0;
  const env = {
    ASSETS: {
      fetch(req) {
        called++;
        return Promise.resolve(new Response("ok", { headers: { "content-type": "text/plain" } }));
      },
    },
  };
  const response = await worker.fetch(new Request(`${CANONICAL_ORIGIN}/favicon.ico`), env);
  assert.equal(response.status, 200);
  assert.equal(called, 1);
  assert.equal(await response.text(), "ok");
  assertIsolated(response);
});

test("legacy prefixed paths redirect to the matching canonical path and query", async () => {
  const { handle } = makeFixtureHandler();
  for (
    const [from, to] of [
      [`${CANONICAL_ORIGIN}${SITE_PREFIX}`, `${CANONICAL_ORIGIN}/`],
      [`${CANONICAL_ORIGIN}${SITE_PREFIX}/`, `${CANONICAL_ORIGIN}/`],
      [
        `${CANONICAL_ORIGIN}${SITE_PREFIX}/models/demo/?mode=inside`,
        `${CANONICAL_ORIGIN}/models/demo/?mode=inside`,
      ],
    ]
  ) {
    const response = await handle(new Request(from));
    assert.equal(response.status, 308, from);
    assert.equal(response.headers.get("location"), to, from);
    assertIsolated(response);
  }
});

test("legacy prefixed redirects never leave the canonical origin", async () => {
  const { handle } = makeFixtureHandler();
  for (
    const path of [
      `${SITE_PREFIX}//evil.com`,
      `${SITE_PREFIX}//evil.com/phish?from=webai`,
      `${SITE_PREFIX}//webai.show.evil.com/`,
      `${SITE_PREFIX}/\\evil.com`,
      `${SITE_PREFIX}/\\evil.com\\phish`,
    ]
  ) {
    const response = await handle(new Request(`${CANONICAL_ORIGIN}${path}`));
    assert.equal(response.status, 404, path);
    assert.equal(response.headers.get("location"), null, path);
    assertIsolated(response);
  }
});

test("legacy prefixed encoded-slash path still redirects, staying on the canonical origin", async () => {
  const { handle } = makeFixtureHandler();
  const response = await handle(
    new Request(`${CANONICAL_ORIGIN}${SITE_PREFIX}/%2f%2fevil.com`),
  );
  assert.equal(response.status, 308);
  const location = response.headers.get("location");
  assert.equal(location && new URL(location).origin, CANONICAL_ORIGIN);
  assertIsolated(response);
});

test("legacy Deno deployment hosts redirect to webai.show and refuse off-origin paths", async () => {
  const { handle } = makeFixtureHandler();
  for (const host of LEGACY_DEPLOY_HOSTS) {
    const ok = await handle(new Request(`https://${host}/models/demo/?x=1`));
    assert.equal(ok.status, 308, host);
    assert.equal(ok.headers.get("location"), `${CANONICAL_ORIGIN}/models/demo/?x=1`);
    assertIsolated(ok);

    for (const bad of ["//evil.com", "//evil.com/phish?from=deploy", "/\\evil.com", "///evil.com"]) {
      const refused = await handle(new Request(`https://${host}${bad}`));
      assert.equal(refused.status, 404, `${host}${bad}`);
      assert.equal(refused.headers.get("location"), null, `${host}${bad}`);
      assertIsolated(refused);
    }
  }
});

test("strips set-cookie and passes binary assets untouched", async () => {
  const { handle } = makeFixtureHandler();
  const js = await handle(new Request(`${CANONICAL_ORIGIN}/lib/media-pipeline.js`));
  assert.equal(js.status, 200);
  assert.equal(js.headers.get("set-cookie"), null);
  assertIsolated(js);

  const bin = await handle(new Request(`${CANONICAL_ORIGIN}/media/sample.bin`));
  assert.deepEqual([...new Uint8Array(await bin.arrayBuffer())], [1, 2, 3]);
  assert.equal(bin.headers.get("link"), '<https://webai.show/media/sample.bin>; rel="canonical"');
  assertIsolated(bin);
});

test("HEAD responses expose canonical and isolation headers without a body", async () => {
  const { handle } = makeFixtureHandler();
  const response = await handle(
    new Request(`${CANONICAL_ORIGIN}/models/demo/`, { method: "HEAD" }),
  );
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("link"), '<https://webai.show/models/demo/>; rel="canonical"');
  assert.equal(await response.text(), "");
  assertIsolated(response);
});

test("does not expose repository internals or worker files", async () => {
  const { handle, seen } = makeFixtureHandler();
  for (
    const path of [
      "/.git/config",
      "/CLAUDE.md",
      "/scripts/inventory.mjs",
      "/worker.mjs",
      "/wrangler.jsonc",
      "/package.json",
      "/models/.DS_Store",
    ]
  ) {
    const response = await handle(new Request(`${CANONICAL_ORIGIN}${path}`));
    assert.equal(response.status, 404, path);
    assert.equal(response.headers.get("link"), null, path);
    assertIsolated(response);
  }
  assert.equal(seen.length, 0, "blocked paths must never reach ASSETS");
});

test("never emits an off-origin canonical Link for network-path-reference paths", async () => {
  const { handle } = makeFixtureHandler();
  for (const path of ["//models/demo/", "//"]) {
    const response = await handle(new Request(`${CANONICAL_ORIGIN}${path}`));
    assert.equal(response.status, 200, path);
    const link = response.headers.get("link");
    assert.equal(link, null, `must omit canonical Link for ${path}`);
    assertIsolated(response);
  }
});

test("rejects state-changing methods with isolated 405", async () => {
  const { handle, seen } = makeFixtureHandler();
  for (const method of ["POST", "PUT", "DELETE", "PATCH"]) {
    const response = await handle(new Request(`${CANONICAL_ORIGIN}/`, { method }));
    assert.equal(response.status, 405, method);
    assert.equal(response.headers.get("allow"), "GET, HEAD", method);
    assertIsolated(response);
  }
  assert.equal(seen.length, 0);
});

test("returns isolated 502 when ASSETS binding throws", async () => {
  const failing = createHandler(() => Promise.reject(new Error("binding down")));
  const response = await failing(new Request(`${CANONICAL_ORIGIN}/`));
  assert.equal(response.status, 502);
  assertIsolated(response);
});

test("allows same-origin asset redirects (trailing slash) and refuses off-origin redirects", async () => {
  const sameOrigin = createHandler(() =>
    Promise.resolve(
      new Response(null, { status: 307, headers: { location: "/models/demo/" } }),
    )
  );
  const ok = await sameOrigin(new Request(`${CANONICAL_ORIGIN}/models/demo`));
  assert.equal(ok.status, 307);
  assert.equal(ok.headers.get("location"), "/models/demo/");
  assertIsolated(ok);

  for (const evil of ["https://evil.example/steal.html", "//evil.example/steal.html"]) {
    const bad = createHandler(() =>
      Promise.resolve(new Response(null, { status: 301, headers: { location: evil } }))
    );
    const refused = await bad(new Request(`${CANONICAL_ORIGIN}/models/demo`));
    assert.equal(refused.status, 502, evil);
    assert.equal(refused.headers.get("location"), null, evil);
    assertIsolated(refused);
  }
});

test("rewriteApplicationUrls rewrites app URLs without corrupting GitHub repo URLs or DB names", () => {
  const input = [
    '<a href="/web-ai-showcase/models/demo/">Demo</a>',
    'import "/web-ai-showcase/lib/helper.js";',
    'const gh = "https://github.com/PaulKinlan/web-ai-showcase/blob/main/README.md";',
    'const pages = "https://paulkinlan.github.io/web-ai-showcase/models/demo/";',
    'const deno = "https://web-ai-showcase.paulkinlan-ea.deno.net/web-ai-showcase/explore/";',
    'const DB_NAME = "web-ai-showcase";',
    'const prefix = "/web-ai-showcase";',
  ].join("\n");
  const out = rewriteApplicationUrls(input);
  assert.match(out, /href="\/models\/demo\/"/);
  assert.match(out, /import "\/lib\/helper\.js";/);
  assert.match(out, /https:\/\/github\.com\/PaulKinlan\/web-ai-showcase\/blob\/main\/README\.md/);
  assert.match(out, /https:\/\/webai\.show\/models\/demo\//);
  assert.match(out, /https:\/\/webai\.show\/explore\//);
  assert.match(out, /const DB_NAME = "web-ai-showcase";/);
  assert.match(out, /const prefix = "\/web-ai-showcase";/);
});

test("htmlWithCanonical replaces stale canonical/og:url and injects canonical tags", () => {
  const html =
    '<!doctype html><html><head><link rel="canonical" href="https://old.example/" /><meta property="og:url" content="https://old.example/" /><title>Demo</title></head><body></body></html>';
  const out = htmlWithCanonical(html, new URL("/models/demo/", CANONICAL_ORIGIN));
  assert.match(out, /<link rel="canonical" href="https:\/\/webai\.show\/models\/demo\/" \/>/);
  assert.match(out, /<meta property="og:url" content="https:\/\/webai\.show\/models\/demo\/" \/>/);
  assert.doesNotMatch(out, /old\.example/);
});

test("canonicalPathnameForFile maps index.html and named files cleanly", () => {
  assert.equal(canonicalPathnameForFile("index.html"), "/");
  assert.equal(canonicalPathnameForFile("models/demo/index.html"), "/models/demo/");
  assert.equal(canonicalPathnameForFile("search/__poc__/bench.html"), "/search/__poc__/bench.html");
});

test("PUBLIC_ROOT_FILES and formatHeadersFile support discovery artifacts and tiered caching without weakening isolation", () => {
  for (const file of ["models-built.json", "sitemap.xml", "llms.txt"]) {
    assert.equal(PUBLIC_ROOT_FILES.has(file), true, `${file} must be in PUBLIC_ROOT_FILES`);
    assert.equal(publicPath(`/${file}`), true, `/${file} must be public`);
  }

  const headers = formatHeadersFile();
  const blocks = headers.trim().split(/\n\n+/);
  assert.equal(blocks[0].split("\n")[0], "/*");
  for (const [name, value] of Object.entries(ISOLATION_HEADERS)) {
    assert.match(blocks[0], new RegExp(`^  ${name}: ${value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}$`, "m"));
  }
  assert.match(blocks[0], new RegExp(`^  Cache-Control: ${CACHE_CONTROL}$`, "m"));

  for (const pattern of ["/media/*", "/search/index/vectors.i8.bin", "/*.png", "/*.wav"]) {
    assert.ok(STATIC_CACHE_PATHS.includes(pattern), `expected ${pattern} in STATIC_CACHE_PATHS`);
    const block = blocks.find((b) => b.startsWith(`${pattern}\n`));
    assert.ok(block, `missing _headers block for ${pattern}`);
    assert.match(block, /^  ! Cache-Control$/m);
    assert.match(block, new RegExp(`^  Cache-Control: ${STATIC_ASSET_CACHE_CONTROL}$`, "m"));
    for (const name of Object.keys(ISOLATION_HEADERS)) {
      assert.doesNotMatch(block, new RegExp(`!\\s*${name}`), `${pattern} must never detach ${name}`);
    }
  }
});

test("buildCloudflareSite stages public allowlisted files, excludes QA screenshot dirs, emits models-built.json, sitemap.xml, llms.txt, and _headers", () => {
  const fixture = mkdtempSync(join(tmpdir(), "cf-build-fixture-"));
  const outDir = join(fixture, "dist");
  try {
    // Public root files
    writeFileSync(
      join(fixture, "index.html"),
      '<!doctype html><html><head><title>Home</title></head><body><a href="/web-ai-showcase/models/demo/">Demo</a></body></html>',
    );
    writeFileSync(join(fixture, "favicon.ico"), Buffer.from([0, 1, 2, 3]));
    writeFileSync(
      join(fixture, "models.json"),
      JSON.stringify({
        models: [
          {
            slug: "demo",
            name: "Demo Model",
            task: "text-generation",
            modality: "text",
            backend: "webgpu",
            runtime: "transformers.js",
            sizeMB: 32,
            hfId: "org/demo",
            blurb: "Fast local demo.",
            unlocks: "Local chat",
            status: "built",
            cachedHint: "org/demo-hint",
            extraInternalField: "should-be-stripped",
            support: { note: "also stripped" },
          },
          {
            slug: "pending-one",
            name: "Pending Model",
            task: "translation",
            modality: "text",
            backend: "wasm",
            sizeMB: 80,
            hfId: "org/pending",
            status: "pending",
          },
          {
            slug: "blocked-one",
            name: "Blocked Model",
            task: "translation",
            modality: "text",
            backend: "wasm",
            hfId: "org/blocked",
            status: "blocked",
            blockedReason: "No ONNX",
          },
        ],
      }),
    );
    // Public directories + nested assets + dotfile
    mkdirSync(join(fixture, "models/demo"), { recursive: true });
    writeFileSync(
      join(fixture, "models/demo/index.html"),
      '<!doctype html><html><head><title>Demo</title></head><body><script type="module" src="/web-ai-showcase/lib/a.js"></script></body></html>',
    );
    writeFileSync(join(fixture, "models/.DS_Store"), "junk");
    mkdirSync(join(fixture, "lib"), { recursive: true });
    writeFileSync(join(fixture, "lib/a.js"), 'import "/web-ai-showcase/lib/b.js";\n');
    mkdirSync(join(fixture, "media"), { recursive: true });
    writeFileSync(join(fixture, "media/sample.bin"), Buffer.from([9, 8, 7, 6]));
    // Public reports vs excluded internal QA screenshot dirs
    mkdirSync(join(fixture, "reports/conformance"), { recursive: true });
    writeFileSync(join(fixture, "reports/conformance/index.html"), "<!doctype html><html><head><title>Conf</title></head><body></body></html>");
    writeFileSync(join(fixture, "reports/conformance/results.json"), '{"ok":true}');
    writeFileSync(join(fixture, "reports/summary.json"), '{"ok":true}');
    writeFileSync(join(fixture, "reports/notes.md"), "# Notes\n");
    mkdirSync(join(fixture, "reports/responsive"), { recursive: true });
    writeFileSync(join(fixture, "reports/responsive/index.html"), "<!doctype html><html><head><title>Resp</title></head><body></body></html>");
    for (const excludedDir of EXCLUDED_STAGE_DIRECTORIES) {
      mkdirSync(join(fixture, excludedDir), { recursive: true });
      writeFileSync(join(fixture, excludedDir, "qa.png"), Buffer.from([137, 80, 78, 71]));
    }
    // Private repo internals (must NEVER be staged)
    writeFileSync(join(fixture, "CLAUDE.md"), "secret instructions");
    writeFileSync(join(fixture, "worker.mjs"), "export default {};");
    writeFileSync(join(fixture, "wrangler.jsonc"), "{}");
    mkdirSync(join(fixture, "scripts"), { recursive: true });
    writeFileSync(join(fixture, "scripts/internal.mjs"), "console.log(1);");

    const stats = buildCloudflareSite({ rootDir: fixture, outDir });
    assert.equal(stats.htmlCanonicalized, 4);
    assert.equal(stats.skippedDotfiles, 1);
    assert.equal(stats.skippedExcludedDirs, EXCLUDED_STAGE_DIRECTORIES.size);
    assert.equal(stats.sitemapUrls, 3);

    // Public files staged & rewritten
    const rootHtml = readFileSync(join(outDir, "index.html"), "utf8");
    assert.match(rootHtml, /<link rel="canonical" href="https:\/\/webai\.show\/" \/>/);
    assert.match(rootHtml, /href="\/models\/demo\/"/);
    assert.doesNotMatch(rootHtml, /\/web-ai-showcase\//);

    const demoHtml = readFileSync(join(outDir, "models/demo/index.html"), "utf8");
    assert.match(demoHtml, /<link rel="canonical" href="https:\/\/webai\.show\/models\/demo\/" \/>/);
    assert.match(demoHtml, /src="\/lib\/a\.js"/);

    const libJs = readFileSync(join(outDir, "lib/a.js"), "utf8");
    assert.equal(libJs, 'import "/lib/b.js";\n');

    // Binary untouched
    assert.deepEqual(readFileSync(join(outDir, "media/sample.bin")), Buffer.from([9, 8, 7, 6]));
    assert.deepEqual(readFileSync(join(outDir, "favicon.ico")), Buffer.from([0, 1, 2, 3]));

    // Slim models-built.json generated with exact counts and slim fields only
    const builtJson = JSON.parse(readFileSync(join(outDir, "models-built.json"), "utf8"));
    assert.deepEqual(builtJson.counts, { total: 3, built: 1, pending: 1, blocked: 1 });
    assert.equal(builtJson.built.length, 1);
    assert.equal(builtJson.built[0].slug, "demo");
    assert.equal(builtJson.built[0].cachedHint, "org/demo-hint");
    for (const key of Object.keys(builtJson.built[0])) {
      assert.ok(SLIM_BUILT_FIELDS.includes(key), `unexpected non-slim field: ${key}`);
    }
    assert.equal("extraInternalField" in builtJson.built[0], false);
    assert.equal("support" in builtJson.built[0], false);
    assert.deepEqual(buildModelsBuiltPayload({ models: [] }).counts, {
      total: 0,
      built: 0,
      pending: 0,
      blocked: 0,
    });

    // sitemap.xml lists public staged HTML routes (excluding reports/responsive/ & internal selftests)
    const sitemap = readFileSync(join(outDir, "sitemap.xml"), "utf8");
    assert.match(sitemap, /<loc>https:\/\/webai\.show\/<\/loc>/);
    assert.match(sitemap, /<loc>https:\/\/webai\.show\/models\/demo\/<\/loc>/);
    assert.match(sitemap, /<loc>https:\/\/webai\.show\/reports\/conformance\/<\/loc>/);
    assert.doesNotMatch(sitemap, /<loc>https:\/\/webai\.show\/reports\/responsive\/<\/loc>/);

    // llms.txt summarizes site, endpoints, categories, and built models
    const llms = readFileSync(join(outDir, "llms.txt"), "utf8");
    assert.match(llms, /^# Web AI Showcase/m);
    assert.match(llms, /https:\/\/webai\.show\/models-built\.json/);
    assert.match(llms, /\[Demo Model\]\(https:\/\/webai\.show\/models\/demo\/\)/);

    // Public reports staged, raw QA screenshot dirs excluded
    for (
      const kept of [
        "reports/conformance/index.html",
        "reports/conformance/results.json",
        "reports/responsive/index.html",
        "reports/summary.json",
        "reports/notes.md",
      ]
    ) {
      assert.equal(existsSync(join(outDir, kept)), true, `${kept} must be staged`);
    }
    for (const excludedDir of EXCLUDED_STAGE_DIRECTORIES) {
      assert.equal(
        existsSync(join(outDir, excludedDir)),
        false,
        `${excludedDir} must be excluded from dist/`,
      );
    }

    // _headers generated from ISOLATION_HEADERS + tiered caching
    assert.equal(readFileSync(join(outDir, "_headers"), "utf8"), formatHeadersFile());

    // Private files + dotfiles excluded
    for (
      const excluded of [
        "CLAUDE.md",
        "worker.mjs",
        "wrangler.jsonc",
        "scripts/internal.mjs",
        "models/.DS_Store",
      ]
    ) {
      assert.equal(existsSync(join(outDir, excluded)), false, `${excluded} must not be staged`);
    }

    // Fail-closed on oversized assets
    assert.throws(
      () => buildCloudflareSite({ rootDir: fixture, outDir, maxAssetBytes: 2 }),
      /exceeds Cloudflare 25 MiB limit/,
    );
  } finally {
    rmSync(fixture, { recursive: true, force: true });
  }
});

test("wrangler.jsonc wires worker.mjs, ./dist assets, build command, and legacy-prefix worker routing", () => {
  const raw = readFileSync(join(ROOT, "wrangler.jsonc"), "utf8");
  // Strip single-line // comments (outside strings) to parse JSONC cleanly.
  const json = raw.replace(/^\s*\/\/.*$/gm, "");
  const cfg = JSON.parse(json);
  assert.equal(cfg.name, "web-ai-showcase");
  assert.equal(cfg.main, "worker.mjs");
  assert.equal(cfg.assets?.directory, "./dist");
  assert.equal(cfg.assets?.binding, "ASSETS");
  assert.equal(cfg.assets?.html_handling, "auto-trailing-slash");
  assert.equal(cfg.assets?.not_found_handling, "none");
  assert.deepEqual(cfg.assets?.run_worker_first, ["/web-ai-showcase", "/web-ai-showcase/*"]);
  assert.equal(cfg.build?.command, "node scripts/build-cloudflare.mjs");
});
