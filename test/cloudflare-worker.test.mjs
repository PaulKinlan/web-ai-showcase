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
  buildAppManifest,
  CACHE_CONTROL,
  CANONICAL_ORIGIN,
  createHandler,
  formatHeadersFile,
  htmlWithCanonical,
  ISOLATION_HEADERS,
  isUnknownSubdomainHost,
  LEGACY_DEPLOY_HOSTS,
  PUBLIC_ROOT_FILES,
  publicPath,
  resolveSubdomainApp,
  resolveSubdomainAssetPath,
  rewriteApplicationUrls,
  rewriteSubdomainHtml,
  rewriteSubdomainUrl,
  SITE_PREFIX,
  STATIC_ASSET_CACHE_CONTROL,
  STATIC_CACHE_PATHS,
  SUBDOMAIN_APPS,
} from "../worker.mjs";
import {
  buildCloudflareSite,
  buildModelsBuiltPayload,
  buildNewsletterFeedPayload,
  canonicalPathnameForFile,
  EXCLUDED_STAGE_DIRECTORIES,
  extractShowcasesFromHtml,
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
  for (const file of ["models-built.json", "newsletter-feed.json", "sitemap.xml", "llms.txt"]) {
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

    // llms.txt summarizes site, endpoints, standalone subdomain apps, categories, and built models
    const llms = readFileSync(join(outDir, "llms.txt"), "utf8");
    assert.match(llms, /^# Web AI Showcase/m);
    assert.match(llms, /https:\/\/webai\.show\/models-built\.json/);
    assert.match(llms, /\[Demo Model\]\(https:\/\/webai\.show\/models\/demo\/\)/);
    for (const [host, app] of Object.entries(SUBDOMAIN_APPS)) {
      assert.ok(llms.includes(`https://${host}/`), `llms.txt must list ${host}`);
      assert.ok(
        llms.includes(`${CANONICAL_ORIGIN}${app.mount}/`),
        `llms.txt must link canonical mount for ${host}`,
      );
    }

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

test("wrangler.jsonc wires worker.mjs, ./dist assets, build command, and minimal run_worker_first routing", () => {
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
  assert.deepEqual(cfg.assets?.run_worker_first, [
    "/",
    "/index.html",
    "/manifest.webmanifest",
    "/web-ai-showcase",
    "/web-ai-showcase/*",
    "/admin",
    "/admin/*",
    "/internal-admin",
    "/internal-admin/*",
    "/api/*",
    "/newsletter/confirm",
    "/newsletter/confirm/*",
    "/newsletter/unsubscribe",
    "/newsletter/unsubscribe/*",
  ]);
  assert.deepEqual(cfg.triggers?.crons, ["0 9 * * 1"]);
  assert.equal(cfg.vars?.NEWSLETTER_FROM_EMAIL, "paul@webai.show");
  assert.equal(cfg.vars?.IDEAS_EMAIL, "ideas@webai.show");
  assert.equal(cfg.build?.command, "node scripts/build-cloudflare.mjs");
  // Shared static asset directories remain off run_worker_first ($0 Worker CPU).
  for (const staticPrefix of ["/lib/*", "/public/*", "/models/*", "/media/*"]) {
    assert.equal(
      cfg.assets.run_worker_first.includes(staticPrefix),
      false,
      `${staticPrefix} must stay off run_worker_first`,
    );
  }
  // Never recommend attaching a wildcard Worker Route while static assets bypass run_worker_first.
  assert.doesNotMatch(raw, /"pattern":\s*"\*\.webai\.show\/\*"/);
  assert.match(raw, /Do NOT attach a wildcard \*\.webai\.show\/\*/);
  // Explicit Custom Domains stay in strict 1:1 lockstep with apex + SUBDOMAIN_APPS (zero wildcards).
  assert.ok(Array.isArray(cfg.routes), "wrangler.jsonc must bind explicit custom_domain routes");
  for (const route of cfg.routes) {
    assert.equal(route.custom_domain, true, `route ${route.pattern} must use custom_domain: true`);
    assert.equal(route.pattern.includes("*"), false, `route ${route.pattern} must not use wildcards`);
  }
  assert.deepEqual(
    cfg.routes.map((r) => r.pattern),
    ["webai.show", ...Object.keys(SUBDOMAIN_APPS)],
  );
});

const LOCAL_ICON_SVG_HOSTS = new Set([
  "sql.webai.show",
  "room.webai.show",
  "portrait.webai.show",
  "sprites.webai.show",
  "redpen.webai.show",
  "isolate.webai.show",
  "forms.webai.show",
  "sam3.webai.show",
  "papers.webai.show",
  "where.webai.show",
  "dub.webai.show",
  "beats.webai.show",
  "forecast.webai.show",
  "stitch.webai.show",
  "ink.webai.show",
  "outfit.webai.show",
  "tone.webai.show",
  "plates.webai.show",
  "readalong.webai.show",
  "imagine.webai.show",
  "upscale.webai.show",
  "coach.webai.show",
  "captions.webai.show",
  "arena.webai.show",
  "arcade.webai.show",
  "omni.webai.show",
  "speechllm.webai.show",
  "scripts.webai.show",
  "firewall.webai.show",
  "code.webai.show",
  "agent.webai.show",
  "charts.webai.show",
  "ink-notes.webai.show",
]);

const EXPECTED_SUBDOMAINS = Object.freeze({
  "lens.webai.show": {
    mount: "/showcases/ai-lens",
    name: "AI Vision Lens",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    expectedMimes: null,
    sampleLocalFile: "worker.js",
  },
  "redact.webai.show": {
    mount: "/showcases/privacy-redactor",
    name: "Privacy Screenshot Redactor",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/png", "image/jpeg", "image/webp"],
    sampleLocalFile: "redactor-core.mjs",
  },
  "voice.webai.show": {
    mount: "/showcases/voice-deck",
    name: "Voice Memo Cassette Deck",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["audio/wav", "audio/mpeg", "audio/ogg", "audio/webm"],
    sampleLocalFile: "deck.js",
  },
  "docs.webai.show": {
    mount: "/showcases/doc-scanner",
    name: "Document & Table Scanner",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/png", "image/jpeg", "image/webp"],
    sampleLocalFile: "scanner-core.mjs",
  },
  "rag.webai.show": {
    mount: "/showcases/rag-workbench",
    name: "Hybrid Search & Rerank Workbench",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/plain", "text/markdown", "application/json"],
    sampleLocalFile: "workbench.js",
  },
  "cutout.webai.show": {
    mount: "/showcases/cutout-studio",
    name: "3D Parallax Cutout Studio",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/png", "image/jpeg", "image/webp"],
    sampleLocalFile: "studio.js",
  },
  "studio.webai.show": {
    mount: "/showcases/podcast-studio",
    name: "Podcast & Meeting Cleaner Studio",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["audio/wav", "audio/mpeg", "audio/ogg", "audio/webm"],
    sampleLocalFile: "studio.js",
  },
  "melody.webai.show": {
    mount: "/showcases/melody-studio",
    name: "Hum-to-MIDI & Practice Loop Studio",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["audio/wav", "audio/mpeg", "audio/ogg", "audio/webm"],
    sampleLocalFile: "melody.js",
  },
  "darkroom.webai.show": {
    mount: "/showcases/photo-darkroom",
    name: "Photo Darkroom & Restoration Lab",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    expectedMimes: ["image/png", "image/jpeg", "image/webp"],
    sampleLocalFile: "darkroom.js",
  },
  "radio.webai.show": {
    mount: "/showcases/codec-radio",
    name: "Codec Radio — 1 kbps Neural Voice Postcard",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["audio/wav", "audio/mpeg", "audio/ogg", "audio/webm"],
    sampleLocalFile: "codec-radio.js",
  },
  "ml.webai.show": {
    mount: "/showcases/instant-ml",
    name: "Instant ML Studio — Browser Time-Series & Tabular AutoML",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/csv", "text/tab-separated-values", "application/json", "text/plain"],
    sampleLocalFile: "instant-ml.js",
  },
  "3d.webai.show": {
    mount: "/showcases/photo-3d",
    name: "Photo 3D Studio — Parallax, Point Cloud & Cutout Lab",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    expectedMimes: ["image/png", "image/jpeg", "image/webp"],
    sampleLocalFile: "photo-3d.js",
  },
  "scribe.webai.show": {
    mount: "/showcases/meeting-scribe",
    name: "Meeting Scribe Studio — Local ASR, Diarizer & PII Minutes",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["audio/wav", "audio/mpeg", "audio/ogg", "audio/webm"],
    sampleLocalFile: "meeting-scribe.js",
  },
  "vault.webai.show": {
    mount: "/showcases/photo-vault",
    name: "Smart Photo Vault — Local Visual Search & Duplicate Finder",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    expectedMimes: ["image/png", "image/jpeg", "image/webp"],
    sampleLocalFile: "photo-vault.js",
  },
  "translate.webai.show": {
    mount: "/showcases/polyglot-studio",
    name: "Polyglot Localization & Subtitle Studio",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["application/json", "text/csv", "text/vtt", "application/x-subrip", "text/plain"],
    sampleLocalFile: "polyglot-studio.js",
  },
  "clinic.webai.show": {
    mount: "/showcases/clinical-vault",
    name: "Clinical Vault — HIPAA Safe Harbor De-ID & Zero-PHI Chart Q&A · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/plain", "text/markdown", "application/json", "text/csv"],
    sampleLocalFile: "app.js",
  },
  "pulse.webai.show": {
    mount: "/showcases/brand-pulse",
    name: "Brand Pulse — Social vs Financial Divergence & Zero-Shot Topic Desk · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/csv", "application/json", "text/plain", "text/markdown"],
    sampleLocalFile: "app.js",
  },
  "motion.webai.show": {
    mount: "/showcases/motion-lab",
    name: "Motion Lab — Spatial Camera, Air-Pinch, Posture Coach & Blendshape Theremin · Web AI Showcase",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    expectedMimes: ["image/*", "video/*"],
    sampleLocalFile: "app.js",
  },
  "contract.webai.show": {
    mount: "/showcases/contract-desk",
    name: "Contract Desk — Clause Risk Auditor, Entity Map & Due-Diligence Workbench · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/plain", "text/markdown", "text/csv", "application/json"],
    sampleLocalFile: "app.js",
  },
  "foley.webai.show": {
    mount: "/showcases/sound-lab",
    name: "Sound Lab — Acoustic Stem Separator & CLAP Event Timeline · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["audio/*", "audio/wav", "audio/mpeg", "audio/ogg", "audio/webm", "audio/flac"],
    sampleLocalFile: "app.js",
  },
  "guard.webai.show": {
    mount: "/showcases/trust-guard",
    name: "Trust Guard — Local Security & Email Triage Firewall · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["message/rfc822", "text/plain", "text/html"],
    sampleLocalFile: "app.js",
  },
  "write.webai.show": {
    mount: "/showcases/clear-write",
    name: "Clear Write — Accessible Reading & Writing Studio · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/plain", "text/html"],
    sampleLocalFile: "app.js",
  },
  "erase.webai.show": {
    mount: "/showcases/magic-canvas",
    name: "Magic Canvas — Generative Object Removal Studio · Web AI Showcase",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "stems.webai.show": {
    mount: "/showcases/stem-deck",
    name: "Stem Deck — Stem Splitter & Karaoke Remix Deck · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["audio/*", "audio/wav", "audio/mpeg", "audio/ogg", "audio/webm", "audio/flac"],
    sampleLocalFile: "app.js",
  },
  "narrator.webai.show": {
    mount: "/showcases/video-narrator",
    name: "Video Narrator — Live Video Audio-Description & Alt-Text Studio · Web AI Showcase",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    expectedMimes: ["video/*", "video/mp4", "video/webm", "video/quicktime"],
    sampleLocalFile: "app.js",
  },
  "copilot.webai.show": {
    mount: "/showcases/voice-copilot",
    name: "Voice Copilot — Hands-Free Local Voice Agent & Tool Co-Pilot · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["audio/*", "audio/wav", "audio/mpeg", "audio/webm", "audio/ogg"],
    sampleLocalFile: "app.js",
  },
  "stickers.webai.show": {
    mount: "/showcases/sticker-forge",
    name: "Sticker Forge — Tactile Die-Cut Vinyl Sticker & Poster Studio · Web AI Showcase",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "sql.webai.show": {
    mount: "/showcases/local-sql-analyst",
    name: "Local SQL Analyst — Browser SQL & Spreadsheet Analyst · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/csv", "text/tab-separated-values", "application/json", "text/plain"],
    sampleLocalFile: "app.js",
  },
  "room.webai.show": {
    mount: "/showcases/room-studio",
    name: "Room & Scene Material Studio — Local Interior Visualizer · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "portrait.webai.show": {
    mount: "/showcases/portrait-studio",
    name: "Portrait Studio — Hair-Strand Matting & ICAO Passport / Badge Lab · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "sprites.webai.show": {
    mount: "/showcases/sprite-forge",
    name: "Sprite Forge — Pixel-Art Cartridge Studio · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "redpen.webai.show": {
    mount: "/showcases/redpen",
    name: "Redpen Desk — AI-Slop Linter & Contextual Autocorrect Copy Desk · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/plain", "text/markdown", "application/json"],
    sampleLocalFile: "app.js",
  },
  "isolate.webai.show": {
    mount: "/showcases/voice-lock",
    name: "Voice Lock Booth — Target-Speaker Isolation & Barge-In Console · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["audio/wav", "audio/mpeg", "audio/ogg", "audio/webm"],
    sampleLocalFile: "app.js",
  },
  "forms.webai.show": {
    mount: "/showcases/form-xray",
    name: "Form X-Ray — Browser Autofill Inspector & Zero-Egress PII Scrubber · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/html", "text/plain", "application/json"],
    sampleLocalFile: "app.js",
  },
  "sam3.webai.show": {
    mount: "/showcases/motion-mask",
    name: "Motion Mask — SAM 3 Video Tracker & BiRefNet Cutout Studio · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/*", "video/*"],
    sampleLocalFile: "app.js",
  },
  "papers.webai.show": {
    mount: "/showcases/paper-reader",
    name: "Pocket Paper & Math Reader — GLM-OCR + Qwen3.5 Equation Lab · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "where.webai.show": {
    mount: "/showcases/geo-detective",
    name: "Photo Geo-Detective — Visual Privacy & Geolocation Audit Studio · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "dub.webai.show": {
    mount: "/showcases/voice-director",
    name: "Voice Director — Screenplay Cue-Sheet & Zero-Shot Voice Cloning Studio · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["audio/*", "audio/wav", "audio/mpeg", "audio/webm", "audio/ogg"],
    sampleLocalFile: "app.js",
  },
  "beats.webai.show": {
    mount: "/showcases/beat-grid",
    name: "Beat Grid & Loop Slicer — Neural Beat Tracker, 4×4 MPC Slicer & Quantized MIDI · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["audio/wav", "audio/mpeg", "audio/ogg", "audio/webm"],
    sampleLocalFile: "app.js",
  },
  "forecast.webai.show": {
    mount: "/showcases/forecast-lab",
    name: "Time-Series Forecast Lab — 3-Model Neural Forecasting Workbench · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/csv", "text/tab-separated-values", "application/json", "text/plain"],
    sampleLocalFile: "app.js",
  },
  "stitch.webai.show": {
    mount: "/showcases/pano-stitch",
    name: "Panorama & Stitch Studio — Neural Feature Matching & Homography Workbench · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "ink.webai.show": {
    mount: "/showcases/ink-color",
    name: "Colorize & Manga Ink Studio · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "outfit.webai.show": {
    mount: "/showcases/wardrobe-lab",
    name: "Wardrobe & Outfit Stylist — OKLCH Garment Recoloring & FashionSigLIP Radar · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "tone.webai.show": {
    mount: "/showcases/prosody-coach",
    name: "Subtext & Prosody Coach — What You Said vs. How You Sounded · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["audio/*", "audio/wav", "audio/mpeg", "audio/webm", "audio/ogg"],
    sampleLocalFile: "app.js",
  },
  "plates.webai.show": {
    mount: "/showcases/street-blur",
    name: "Street & Dashcam Privacy Blur — RF-DETR + PP-OCRv6 + YuNet Redactor · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "readalong.webai.show": {
    mount: "/showcases/read-along",
    name: "Read-Along & Karaoke TTS Studio · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/plain", "text/markdown", "application/json"],
    sampleLocalFile: "app.js",
  },
  "imagine.webai.show": {
    mount: "/showcases/imagine-studio",
    name: "Imagine Studio — Emoji & Compact Text-to-Image Studio · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "upscale.webai.show": {
    mount: "/showcases/upscale-lab",
    name: "4× Upscale, Deblur & Rescue Darkroom · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "coach.webai.show": {
    mount: "/showcases/sports-coach",
    name: "Sports Form Coach — Multi-Athlete Pose & Optical Flow Analyzer · Web AI Showcase",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    expectedMimes: ["image/*", "video/*"],
    sampleLocalFile: "app.js",
  },
  "captions.webai.show": {
    mount: "/showcases/live-captions",
    name: "Live Diarizer & 88-Language Punctuator · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["audio/*", "audio/wav", "audio/mpeg", "audio/webm", "audio/ogg"],
    sampleLocalFile: "app.js",
  },
  "arena.webai.show": {
    mount: "/showcases/arch-arena",
    name: "Pocket Architecture Arena — Mamba-2, 1-Bit & Compact Transformers · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/plain", "text/markdown", "application/json"],
    sampleLocalFile: "app.js",
  },
  "arcade.webai.show": {
    mount: "/showcases/rl-arcade",
    name: "Neural RL Policy Sandbox — Decision Transformer Hopper · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/plain", "text/markdown", "application/json"],
    sampleLocalFile: "app.js",
  },
  "omni.webai.show": {
    mount: "/showcases/omni-desk",
    name: "Multimodal Omni Desk — Gemma 4 E2B Local Text, Vision & Audio Assistant · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["image/*", "audio/*", "text/plain", "text/markdown", "application/json"],
    sampleLocalFile: "app.js",
  },
  "speechllm.webai.show": {
    mount: "/showcases/speech-llm",
    name: "Speech-to-Text Conversational LLM — Direct Audio-to-LLM Workbench · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    expectedMimes: ["audio/wav", "audio/mpeg", "audio/ogg", "audio/webm"],
    sampleLocalFile: "app.js",
  },
  "scripts.webai.show": {
    mount: "/showcases/global-ocr",
    name: "Global Script & Multi-Orientation OCR Workbench — PP-LCNet + LightOnOCR-2-1B · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "firewall.webai.show": {
    mount: "/showcases/ai-firewall",
    name: "Local AI Safety & Privacy Firewall — Pre-Inference Security Gateway · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/plain", "text/markdown", "application/json"],
    sampleLocalFile: "app.js",
  },
  "code.webai.show": {
    mount: "/showcases/code-architect",
    name: "Local Code Architect & Secret Scanner — Semantic Search, Redaction & PR Review · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/plain", "text/markdown", "application/json"],
    sampleLocalFile: "app.js",
  },
  "agent.webai.show": {
    mount: "/showcases/browser-agent",
    name: "Tool-Calling Agent & Prompt-Injection Sandbox — Dual-Gate Local AI Agent · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["text/plain", "text/markdown", "application/json"],
    sampleLocalFile: "app.js",
  },
  "charts.webai.show": {
    mount: "/showcases/chart-digitizer",
    name: "Chart-to-CSV & Live SVG Re-Plotter — PP-OCRv5 + Qwen3.5-0.8B · Web AI Showcase",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    expectedMimes: ["image/*"],
    sampleLocalFile: "app.js",
  },
  "ink-notes.webai.show": {
    mount: "/showcases/ink-notes",
    name: "Ink Notes — Curled-Page Dewarp & Handwritten Notebook Digitizer · Web AI Showcase",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    expectedMimes: ["image/png", "image/jpeg", "image/webp"],
    sampleLocalFile: "app.js",
  },
});

function makeSubdomainFixtureHandler(options = {}) {
  const seen = [];
  const handle = createHandler((request) => {
    seen.push(request);
    const path = new URL(request.url).pathname;

    // Faithfully simulate Cloudflare Workers Static Assets `html_handling: "auto-trailing-slash"`:
    // requesting `.../index.html` returns 307 -> `<dir>/`, while `<dir>/` serves `<dir>/index.html`.
    if (path.endsWith("/index.html")) {
      const dirPath = path.slice(0, -"index.html".length) || "/";
      return Promise.resolve(
        new Response(null, { status: 307, headers: { location: dirPath } }),
      );
    }

    if (path.endsWith("/")) {
      const indexDiskPath = join(ROOT, path.replace(/^\/+/, ""), "index.html");
      if (existsSync(indexDiskPath)) {
        const html = rewriteApplicationUrls(readFileSync(indexDiskPath, "utf8"));
        if (request.headers.get("if-none-match") === '"orig-html-etag"') {
          return Promise.resolve(
            new Response(null, { status: 304, headers: { etag: '"orig-html-etag"' } }),
          );
        }
        const range = request.headers.get("range");
        if (range) {
          const partial = html.slice(0, 200);
          return Promise.resolve(
            new Response(partial, {
              status: 206,
              headers: {
                "content-type": "text/html; charset=utf-8",
                "content-range": `bytes 0-199/${Buffer.byteLength(html)}`,
                "accept-ranges": "bytes",
                etag: '"orig-html-etag"',
              },
            }),
          );
        }
        return Promise.resolve(
          new Response(html, {
            headers: {
              "content-type": "text/html; charset=utf-8",
              "content-length": String(Buffer.byteLength(html)),
              "set-cookie": "should-be-stripped=1",
              etag: '"orig-html-etag"',
              "last-modified": "Sat, 28 Nov 2026 20:00:00 GMT",
              "accept-ranges": "bytes",
            },
          }),
        );
      }
    }

    if (path.endsWith(".js") || path.endsWith(".mjs")) {
      return Promise.resolve(
        new Response(`// served ${path}\nexport default "${path}";\n`, {
          headers: {
            "content-type": "text/javascript; charset=utf-8",
            "set-cookie": "not-forwarded=1",
          },
        }),
      );
    }
    if (path.endsWith(".css")) {
      return Promise.resolve(
        new Response(":root { --bg: #f9f8f4; }", {
          headers: { "content-type": "text/css; charset=utf-8" },
        }),
      );
    }
    if (path.endsWith(".bin")) {
      return Promise.resolve(
        new Response(new Uint8Array([4, 5, 6]), {
          headers: { "content-type": "application/octet-stream" },
        }),
      );
    }
    return Promise.resolve(new Response("Not found", { status: 404 }));
  }, options);
  return { handle, seen };
}

test("SUBDOMAIN_APPS maps only the vetted Signature Showcases and enforces least-privilege permissions", () => {
  assert.deepEqual(Object.keys(SUBDOMAIN_APPS).sort(), Object.keys(EXPECTED_SUBDOMAINS).sort());

  const cameraSelfHosts = [];
  const micSelfHosts = [];
  for (const [host, expected] of Object.entries(EXPECTED_SUBDOMAINS)) {
    const app = SUBDOMAIN_APPS[host];
    assert.ok(app, `missing SUBDOMAIN_APPS entry for ${host}`);
    assert.equal(app.mount, expected.mount);
    assert.equal(app.name, expected.name);
    assert.equal(app.permissionsPolicy, expected.permissionsPolicy);
    assert.ok(
      existsSync(join(ROOT, app.mount.replace(/^\/+/, ""), "index.html")),
      `mounted showcase index.html must exist on disk for ${host}: ${app.mount}`,
    );
    if (app.permissionsPolicy.includes("camera=(self)")) cameraSelfHosts.push(host);
    if (app.permissionsPolicy.includes("microphone=(self)")) micSelfHosts.push(host);
    assert.match(app.permissionsPolicy, /\bgeolocation=\(\)/, `${host} must deny geolocation`);
  }
  assert.deepEqual(
    cameraSelfHosts.sort(),
    ["3d.webai.show", "coach.webai.show", "darkroom.webai.show", "erase.webai.show", "ink-notes.webai.show", "lens.webai.show", "motion.webai.show", "narrator.webai.show", "stickers.webai.show", "vault.webai.show"],
    "camera=(self) granted only to camera apps",
  );
  assert.deepEqual(
    micSelfHosts.sort(),
    [
      "beats.webai.show",
      "captions.webai.show",
      "copilot.webai.show",
      "dub.webai.show",
      "foley.webai.show",
      "isolate.webai.show",
      "melody.webai.show",
      "omni.webai.show",
      "radio.webai.show",
      "scribe.webai.show",
      "speechllm.webai.show",
      "stems.webai.show",
      "studio.webai.show",
      "tone.webai.show",
      "voice.webai.show",
    ],
    "microphone=(self) granted only to audio apps",
  );

  // Case/trailing-dot normalization and prototype-property safety.
  assert.equal(resolveSubdomainApp("LENS.WEBAI.SHOW"), SUBDOMAIN_APPS["lens.webai.show"]);
  assert.equal(resolveSubdomainApp("rag.webai.show."), SUBDOMAIN_APPS["rag.webai.show"]);
  assert.equal(resolveSubdomainApp("toString"), null);
  assert.equal(resolveSubdomainApp("constructor"), null);
  assert.equal(resolveSubdomainApp("__proto__"), null);
  assert.equal(resolveSubdomainApp("webai.show"), null);
  assert.equal(isUnknownSubdomainHost("webai.show"), false);
  assert.equal(isUnknownSubdomainHost("lens.webai.show"), false);
  assert.equal(isUnknownSubdomainHost("evil.webai.show"), true);
  assert.equal(isUnknownSubdomainHost("nested.lens.webai.show"), true);
  assert.equal(isUnknownSubdomainHost("preview.web-ai-showcase.workers.dev"), false);
});

test("every allowlisted subdomain serves its real showcase HTML at / and /index.html with rewritten links, manifest, canonical, COOP/COEP, and least-privilege Permissions-Policy", async () => {
  const { handle, seen } = makeSubdomainFixtureHandler();

  for (const [host, expected] of Object.entries(EXPECTED_SUBDOMAINS)) {
    for (const entryPath of ["/", "/index.html"]) {
      seen.length = 0;
      const response = await handle(new Request(`https://${host}${entryPath}`));
      assert.equal(response.status, 200, `${host}${entryPath} must return 200 (never 307)`);
      assert.equal(seen.length, 1, `${host}${entryPath} fetches exactly one asset`);
      assert.equal(
        new URL(seen[0].url).pathname,
        `${expected.mount}/`,
        `${host}${entryPath} must resolve to ${expected.mount}/ (auto-trailing-slash safe)`,
      );
      assertIsolated(response);
      assert.equal(response.headers.get("set-cookie"), null);
      assert.equal(response.headers.get("etag"), null, `${host} strips stale ETag on rewritten HTML`);
      assert.equal(
        response.headers.get("last-modified"),
        null,
        `${host} strips stale Last-Modified on rewritten HTML`,
      );
      assert.equal(
        response.headers.get("content-length"),
        null,
        `${host} strips stale Content-Length on rewritten HTML`,
      );
      assert.equal(
        response.headers.get("accept-ranges"),
        null,
        `${host} strips Accept-Ranges on rewritten HTML`,
      );
      assert.equal(
        response.headers.get("permissions-policy"),
        expected.permissionsPolicy,
        `${host} Permissions-Policy`,
      );
      assert.equal(
        response.headers.get("link"),
        `<${CANONICAL_ORIGIN}${expected.mount}/>; rel="canonical"`,
        `${host} Link canonical`,
      );

      const html = await response.text();
      assert.doesNotMatch(html, /<base\b/i, `${host} must never inject <base href>`);
      assert.match(
        html,
        /<html\b[^>]*\bdata-host-mode="standalone"/,
        `${host} marks standalone host mode`,
      );
      assert.match(
        html,
        /<link rel="manifest" href="\/manifest\.webmanifest" \/>/,
        `${host} injects manifest link`,
      );
      assert.equal(
        (html.match(/rel="manifest"/g) || []).length,
        1,
        `${host} injects exactly one manifest link`,
      );
      assert.ok(
        html.includes(`rel="canonical" href="${CANONICAL_ORIGIN}${expected.mount}/"`),
        `${host} preserves existing <link rel="canonical">`,
      );
      // Inline SVG data URI icons (with ">" inside quotes) and local icon.svg must remain intact.
      if (LOCAL_ICON_SVG_HOSTS.has(host)) {
        assert.match(
          html,
          /<link\b[^>]*rel="icon"[^>]*href="\/icon\.svg"/,
          `${host} rewrites local icon.svg cleanly`,
        );
      } else {
        assert.match(
          html,
          /<link\b[^>]*rel="icon"[^>]*href="data:image\/svg\+xml,<svg xmlns='http:\/\/www\.w3\.org\/2000\/svg'/,
          `${host} preserves data:image/svg+xml icon intact`,
        );
      }
      // Parent backlinks rewrite to https://webai.show/...
      assert.ok(
        html.includes('href="https://webai.show/"'),
        `${host} rewrites ../../ home backlink to https://webai.show/`,
      );
      assert.ok(
        html.includes('href="https://webai.show/showcases/"'),
        `${host} rewrites ../ showcases backlink to https://webai.show/showcases/`,
      );
      // Shared stylesheet stays same-origin root-relative (COEP/CORP safe).
      assert.ok(
        html.includes('href="/public/styles.css"'),
        `${host} rewrites ../../public/styles.css to same-origin /public/styles.css`,
      );
      // Zero leftover relative parent traversal in rewritten link/script/a/img tags.
      assert.doesNotMatch(
        html,
        /<(?:a|link|script|img|source)\b[^>]*?\b(?:href|src)=["']\.\.[^"']*["']/i,
        `${host} must leave no relative ../ in element href/src`,
      );
    }
  }
});

test("rewriteSubdomainHtml preserves #fragment links, rewrites bare/./ app-local assets, keeps subresources same-origin, and ignores script/style bodies", () => {
  const app = SUBDOMAIN_APPS["docs.webai.show"];
  const fixtureHtml = [
    "<!doctype html>",
    '<html lang="en">',
    "  <head>",
    '    <link rel="canonical" href="https://webai.show/showcases/doc-scanner/" />',
    '    <link rel="manifest" href="/stale.webmanifest" />',
    '    <link rel="stylesheet" href="../../public/styles.css" />',
    '    <link rel="stylesheet" href="./local.css" />',
    `    <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg'><text>⊞</text></svg>" />`,
    "  </head>",
    "  <body>",
    '    <a href="#main-content">Skip</a>',
    '    <a href="#results">Jump</a>',
    '    <a href="../../">All models</a>',
    '    <a href="../">Showcases</a>',
    '    <a href="../../models/pp-ocrv5-mobile/?mode=inside#weights">OCR</a>',
    '    <a href="/storage/">Storage</a>',
    '    <a href="../" data-src="../../lib/show-code.js">Show code link</a>',
    '    <a href="https://example.org/ext">External</a>',
    '    <img src="../thumbs/doc-scanner.webp" alt="thumb" />',
    '    <img src="../../media/sample.jpg" alt="sample" />',
    '    <img src="./overlay.png" alt="local-dot" />',
    '    <img src="badge.svg" alt="local-bare" />',
    '    <script type="module" src="../../lib/show-code.js"></script>',
    '    <script type="module" src="./scanner.js"></script>',
    '    <script type="module" src="bare-worker-helper.js"></script>',
    '    <script type="module">',
    '      const literal = \'<a href="../">do-not-rewrite-in-js</a>\';',
    "    </script>",
    "  </body>",
    "</html>",
  ].join("\n");

  const out = rewriteSubdomainHtml(fixtureHtml, app);
  assert.doesNotMatch(out, /<base\b/i);
  assert.doesNotMatch(out, /stale\.webmanifest/);
  assert.match(out, /<link rel="manifest" href="\/manifest\.webmanifest" \/>/);
  assert.equal((out.match(/rel="manifest"/g) || []).length, 1);
  assert.match(out, /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/doc-scanner\/" \/>/);
  assert.match(out, /<link rel="stylesheet" href="\/public\/styles\.css" \/>/);
  assert.match(out, /<link rel="stylesheet" href="\/local\.css" \/>/);
  assert.match(out, /<a href="#main-content">Skip<\/a>/);
  assert.match(out, /<a href="#results">Jump<\/a>/);
  assert.match(out, /<a href="https:\/\/webai\.show\/">All models<\/a>/);
  assert.match(out, /<a href="https:\/\/webai\.show\/showcases\/">Showcases<\/a>/);
  assert.match(
    out,
    /<a href="https:\/\/webai\.show\/models\/pp-ocrv5-mobile\/\?mode=inside#weights">OCR<\/a>/,
  );
  assert.match(out, /<a href="https:\/\/webai\.show\/storage\/">Storage<\/a>/);
  assert.match(
    out,
    /<a href="https:\/\/webai\.show\/showcases\/" data-src="\/lib\/show-code\.js">Show code link<\/a>/,
  );
  assert.match(out, /<a href="https:\/\/example\.org\/ext">External<\/a>/);
  assert.match(out, /<img src="\/showcases\/thumbs\/doc-scanner\.webp" alt="thumb" \/>/);
  assert.match(out, /<img src="\/media\/sample\.jpg" alt="sample" \/>/);
  assert.match(out, /<img src="\/overlay\.png" alt="local-dot" \/>/);
  assert.match(out, /<img src="\/badge\.svg" alt="local-bare" \/>/);
  assert.match(out, /<script type="module" src="\/lib\/show-code\.js"><\/script>/);
  assert.match(out, /<script type="module" src="\/scanner\.js"><\/script>/);
  assert.match(out, /<script type="module" src="\/bare-worker-helper\.js"><\/script>/);
  assert.ok(
    out.includes(`const literal = '<a href="../">do-not-rewrite-in-js</a>';`),
    "inline <script> string literals must never be rewritten",
  );
});

test("createHandler uses Cloudflare HTMLRewriter when available in runtime", async () => {
  const registeredSelectors = [];
  const appliedOps = [];

  class MockHTMLRewriter {
    constructor() {
      this.handlers = new Map();
    }
    on(selector, handler) {
      registeredSelectors.push(selector);
      this.handlers.set(selector, handler);
      return this;
    }
    transform(response) {
      // Simulate invoking each handler on representative elements.
      const runEl = (selector, tagName, attrs) => {
        const handler = this.handlers.get(selector);
        if (!handler) return;
        const el = {
          tagName,
          getAttribute: (name) => (name in attrs ? attrs[name] : null),
          setAttribute: (name, value) => appliedOps.push({ selector, op: "set", name, value }),
          append: (html) => appliedOps.push({ selector, op: "append", html }),
          remove: () => appliedOps.push({ selector, op: "remove" }),
        };
        handler.element(el);
      };
      runEl("html", "html", { lang: "en" });
      runEl("head", "head", {});
      runEl("a[href]", "a", { href: "../" });
      runEl("a[href]", "a", { href: "#main-content" });
      runEl("link", "link", { rel: "stylesheet", href: "../../public/styles.css" });
      runEl("link", "link", { rel: "manifest", href: "/old.webmanifest" });
      runEl("script[src]", "script", { src: "./workbench.js" });
      runEl("img[src]", "img", { src: "../thumbs/rag-workbench.webp" });
      runEl("[data-src]", "a", { "data-src": "../../lib/show-code.js" });
      return new Response("<!-- htmlrewriter-streamed -->", {
        status: response.status,
        headers: response.headers,
      });
    }
  }

  const { handle } = makeSubdomainFixtureHandler({ HTMLRewriter: MockHTMLRewriter });
  const response = await handle(new Request("https://rag.webai.show/"));
  assert.equal(response.status, 200);
  assert.equal(await response.text(), "<!-- htmlrewriter-streamed -->");
  assertIsolated(response);
  assert.equal(
    response.headers.get("link"),
    '<https://webai.show/showcases/rag-workbench/>; rel="canonical"',
  );
  assert.deepEqual(registeredSelectors, [
    "html",
    "head",
    "a[href]",
    "link",
    "script[src]",
    "img[src]",
    "source[src]",
    "[data-src]",
  ]);
  assert.ok(
    appliedOps.some((o) => o.selector === "html" && o.name === "data-host-mode" && o.value === "standalone"),
  );
  assert.ok(
    appliedOps.some(
      (o) => o.selector === "head" && o.op === "append" && o.html.includes('href="/manifest.webmanifest"'),
    ),
  );
  assert.ok(
    appliedOps.some(
      (o) => o.selector === "a[href]" && o.name === "href" && o.value === "https://webai.show/showcases/",
    ),
  );
  assert.equal(
    appliedOps.some((o) => o.selector === "a[href]" && o.value === "#main-content"),
    false,
    "#fragment links must not be altered",
  );
  assert.ok(
    appliedOps.some((o) => o.selector === "link" && o.op === "remove"),
    "stale manifest link removed",
  );
  assert.ok(
    appliedOps.some((o) => o.selector === "link" && o.name === "href" && o.value === "/public/styles.css"),
  );
  assert.ok(
    appliedOps.some((o) => o.selector === "script[src]" && o.name === "src" && o.value === "/workbench.js"),
  );
  assert.ok(
    appliedOps.some(
      (o) => o.selector === "img[src]" && o.name === "src" && o.value === "/showcases/thumbs/rag-workbench.webp",
    ),
  );
  assert.ok(
    appliedOps.some(
      (o) => o.selector === "[data-src]" && o.name === "data-src" && o.value === "/lib/show-code.js",
    ),
    "[data-src] on <a> must stay same-origin root-relative",
  );
});

test("rewriteSubdomainUrl only treats href attributes as navigation links", () => {
  const rag = SUBDOMAIN_APPS["rag.webai.show"];
  assert.equal(rewriteSubdomainUrl("a", "href", "../", rag), "https://webai.show/showcases/");
  assert.equal(rewriteSubdomainUrl("a", "data-src", "../../lib/show-code.js", rag), "/lib/show-code.js");
  assert.equal(
    rewriteSubdomainUrl("link", "href", "../doc-scanner/", rag, "canonical"),
    "https://webai.show/showcases/doc-scanner/",
  );
  assert.equal(
    rewriteSubdomainUrl("link", "data-src", "../../lib/show-code.js", rag, "canonical"),
    "/lib/show-code.js",
  );
});

test("subdomain entry HTML strips Range and conditional request headers so rewritten HTML is never corrupted", async () => {
  const { handle, seen } = makeSubdomainFixtureHandler();
  const response = await handle(
    new Request("https://rag.webai.show/", {
      headers: {
        range: "bytes=0-200",
        "if-range": '"orig-html-etag"',
        "if-none-match": '"orig-html-etag"',
        "if-modified-since": "Sat, 28 Nov 2026 20:00:00 GMT",
        "if-match": '"orig-html-etag"',
        "if-unmodified-since": "Sat, 28 Nov 2026 20:00:00 GMT",
      },
    }),
  );

  assert.equal(response.status, 200, "Range/conditional headers must not trigger 206 or 304 on entry HTML");
  assert.equal(seen.length, 1);
  for (
    const stripped of [
      "range",
      "if-range",
      "if-none-match",
      "if-modified-since",
      "if-match",
      "if-unmodified-since",
    ]
  ) {
    assert.equal(
      seen[0].headers.get(stripped),
      null,
      `entry HTML subrequest must strip ${stripped}`,
    );
  }
  assert.equal(response.headers.get("etag"), null);
  assert.equal(response.headers.get("last-modified"), null);
  assert.equal(response.headers.get("content-length"), null);
  assert.equal(response.headers.get("accept-ranges"), null);
  assertIsolated(response);

  const html = await response.text();
  assert.ok(html.length > 500, "full HTML document returned (not truncated to 200 bytes)");
  assert.match(html, /<link rel="manifest" href="\/manifest\.webmanifest" \/>/);
  assert.ok(html.includes('href="https://webai.show/showcases/"'));

  // Even if an upstream ASSETS stub explicitly returns 206, worker must NOT rewrite non-200 HTML.
  const partialHandle = createHandler(() =>
    Promise.resolve(
      new Response('<html><head></head><body><a href="../">part</a></body></html>', {
        status: 206,
        headers: {
          "content-type": "text/html; charset=utf-8",
          "content-range": "bytes 0-59/1000",
        },
      }),
    )
  );
  const partialRes = await partialHandle(new Request("https://rag.webai.show/"));
  assert.equal(partialRes.status, 206);
  const partialBody = await partialRes.text();
  assert.doesNotMatch(partialBody, /manifest\.webmanifest/, "non-200 response must bypass HTML rewriting");
  assertIsolated(partialRes);
});

test("every allowlisted subdomain synthesizes a valid /manifest.webmanifest with tailored file_handlers and security headers", async () => {
  const { handle, seen } = makeSubdomainFixtureHandler();

  for (const [host, expected] of Object.entries(EXPECTED_SUBDOMAINS)) {
    const response = await handle(new Request(`https://${host}/manifest.webmanifest`));
    assert.equal(response.status, 200, host);
    assert.equal(
      response.headers.get("content-type"),
      "application/manifest+json; charset=utf-8",
      host,
    );
    assert.equal(response.headers.get("permissions-policy"), expected.permissionsPolicy, host);
    assertIsolated(response);

    const manifest = await response.json();
    assert.equal(manifest.name, expected.name);
    assert.equal(typeof manifest.short_name, "string");
    assert.ok(manifest.short_name.length > 0);
    assert.equal(typeof manifest.description, "string");
    assert.ok(manifest.description.length > 10);
    assert.equal(manifest.start_url, "/");
    assert.equal(manifest.scope, "/");
    assert.equal(manifest.display, "standalone");
    assert.equal(manifest.theme_color, "#3f35e8");
    assert.equal(manifest.background_color, "#f9f8f4");
    assert.ok(Array.isArray(manifest.icons) && manifest.icons.length >= 2);
    assert.equal(manifest.icons[0].type, "image/svg+xml");
    assert.ok(manifest.icons[0].src.startsWith("data:image/svg+xml,"));
    assert.equal(manifest.icons[1].src, "/favicon.ico");

    if (expected.expectedMimes) {
      assert.ok(Array.isArray(manifest.file_handlers) && manifest.file_handlers.length === 1, host);
      assert.equal(manifest.file_handlers[0].action, "/");
      for (const mime of expected.expectedMimes) {
        assert.ok(
          Array.isArray(manifest.file_handlers[0].accept[mime]) &&
            manifest.file_handlers[0].accept[mime].length > 0,
          `${host} manifest must accept ${mime}`,
        );
      }
    } else {
      assert.equal(manifest.file_handlers, undefined, `${host} omits file_handlers`);
    }

    // HEAD /manifest.webmanifest returns headers without body.
    const head = await handle(new Request(`https://${host}/manifest.webmanifest`, { method: "HEAD" }));
    assert.equal(head.status, 200, `HEAD ${host}/manifest.webmanifest`);
    assert.equal(head.headers.get("content-type"), "application/manifest+json; charset=utf-8");
    assert.equal(await head.text(), "");
    assertIsolated(head);
  }

  assert.equal(seen.length, 0, "synthesized /manifest.webmanifest must not query ASSETS");

  // buildAppManifest returns fresh copies without leaking frozen internals.
  const m1 = buildAppManifest(SUBDOMAIN_APPS["redact.webai.show"]);
  const m2 = buildAppManifest(SUBDOMAIN_APPS["redact.webai.show"]);
  m1.file_handlers[0].accept["image/png"].push(".mutated");
  assert.deepEqual(m2.file_handlers[0].accept["image/png"], [".png"]);

  // Apex /manifest.webmanifest fails closed with isolated 404.
  const apexManifest = await handle(new Request(`${CANONICAL_ORIGIN}/manifest.webmanifest`));
  assert.equal(apexManifest.status, 404);
  assertIsolated(apexManifest);
});

test("subdomain app-local JS resolves to mount while shared root assets pass through untouched", async () => {
  const { handle, seen } = makeSubdomainFixtureHandler();

  // App-local files on rag.webai.show and lens.webai.show resolve inside ${app.mount}/...
  for (
    const [url, expectedAssetPath] of [
      ["https://rag.webai.show/workbench.js", "/showcases/rag-workbench/workbench.js"],
      ["https://rag.webai.show/workbench-core.mjs", "/showcases/rag-workbench/workbench-core.mjs"],
      ["https://lens.webai.show/worker.js", "/showcases/ai-lens/worker.js"],
      ["https://cutout.webai.show/studio.js", "/showcases/cutout-studio/studio.js"],
      ["https://voice.webai.show/deck-core.mjs", "/showcases/voice-deck/deck-core.mjs"],
    ]
  ) {
    seen.length = 0;
    const response = await handle(new Request(url));
    assert.equal(response.status, 200, url);
    assert.equal(seen.length, 1, url);
    assert.equal(new URL(seen[0].url).pathname, expectedAssetPath, url);
    assert.equal(
      response.headers.get("link"),
      `<${CANONICAL_ORIGIN}${expectedAssetPath}>; rel="canonical"`,
      url,
    );
    assert.equal(response.headers.get("set-cookie"), null, url);
    assertIsolated(response);
  }

  // Shared root assets pass straight through with exact original Request object.
  for (
    const sharedPath of [
      "/lib/model-loader.js",
      "/public/styles.css",
      "/models/minilm-embeddings/worker.js",
      "/media/sample.bin",
      "/sw.js",
      "/showcases/voice-deck/deck-core.mjs",
    ]
  ) {
    seen.length = 0;
    const req = new Request(`https://rag.webai.show${sharedPath}`);
    const response = await handle(req);
    assert.equal(response.status, 200, sharedPath);
    assert.equal(seen.length, 1, sharedPath);
    assert.equal(seen[0], req, `${sharedPath} must pass through directly without rewriting`);
    assert.equal(new URL(seen[0].url).pathname, sharedPath, sharedPath);
    assert.equal(
      response.headers.get("link"),
      `<${CANONICAL_ORIGIN}${sharedPath}>; rel="canonical"`,
      sharedPath,
    );
    assert.equal(
      response.headers.get("permissions-policy"),
      SUBDOMAIN_APPS["rag.webai.show"].permissionsPolicy,
    );
    assertIsolated(response);
  }
});

test("unknown subdomains and blocked subdomain paths fail closed with isolated 404 and zero open redirects", async () => {
  const { handle, seen } = makeSubdomainFixtureHandler();

  for (
    const url of [
      "https://evil.webai.show/",
      "https://evil.webai.show/manifest.webmanifest",
      "https://evil.webai.show/workbench.js",
      "https://evil.webai.show/web-ai-showcase/models/demo/",
      "https://evil.webai.show/web-ai-showcase//attacker.example/",
      "https://www.webai.show/",
      "https://sub.lens.webai.show/",
      "https://toString.webai.show/",
      "https://constructor.webai.show/",
    ]
  ) {
    const response = await handle(new Request(url));
    assert.equal(response.status, 404, url);
    assert.equal(response.headers.get("location"), null, url);
    assert.equal(response.headers.get("link"), null, url);
    assertIsolated(response);
  }

  // Blocked internal / traversal / dotfile probes on an allowlisted subdomain.
  for (
    const path of [
      "/.git/config",
      "/worker.mjs",
      "/wrangler.jsonc",
      "/CLAUDE.md",
      "/AGENTS.md",
      "/package.json",
      "/scripts/inventory.mjs",
      "/models/.DS_Store",
      "/%2e%2e/worker.mjs",
      "/%2eenv",
      "//evil.com/steal",
      "/\\evil.com",
    ]
  ) {
    const response = await handle(new Request(`https://rag.webai.show${path}`));
    assert.equal(response.status, 404, path);
    assert.equal(response.headers.get("location"), null, path);
    assert.equal(response.headers.get("link"), null, path);
    assertIsolated(response);
  }

  assert.equal(seen.length, 0, "unknown subdomains and blocked paths must never touch ASSETS");

  // Direct unit checks on resolveSubdomainAssetPath traversal guards.
  const rag = SUBDOMAIN_APPS["rag.webai.show"];
  assert.equal(resolveSubdomainAssetPath("//evil.com/a", rag), null);
  assert.equal(resolveSubdomainAssetPath("/%2e%2e/worker.mjs", rag), null);
  assert.equal(resolveSubdomainAssetPath("/foo/%2fbar", rag), null);
  assert.equal(resolveSubdomainAssetPath("/foo\\bar", rag), null);

  // HEAD / on allowlisted subdomain returns headers cleanly with empty body.
  const headRoot = await handle(new Request("https://voice.webai.show/", { method: "HEAD" }));
  assert.equal(headRoot.status, 200);
  assert.equal(await headRoot.text(), "");
  assert.equal(
    headRoot.headers.get("link"),
    '<https://webai.show/showcases/voice-deck/>; rel="canonical"',
  );
  assert.equal(
    headRoot.headers.get("permissions-policy"),
    "camera=(), microphone=(self), geolocation=()",
  );
  assertIsolated(headRoot);

  // POST on allowlisted subdomain returns isolated 405.
  const postRes = await handle(new Request("https://lens.webai.show/", { method: "POST" }));
  assert.equal(postRes.status, 405);
  assert.equal(postRes.headers.get("allow"), "GET, HEAD");
  assertIsolated(postRes);

  // Off-origin asset redirect on subdomain is refused with isolated 502.
  const evilRedirect = createHandler(() =>
    Promise.resolve(
      new Response(null, { status: 302, headers: { location: "https://evil.example/phish" } }),
    )
  );
  const refused = await evilRedirect(new Request("https://lens.webai.show/lens.js"));
  assert.equal(refused.status, 502);
  assert.equal(refused.headers.get("location"), null);
  assert.equal(
    refused.headers.get("permissions-policy"),
    "camera=(self), microphone=(), geolocation=()",
  );
  assertIsolated(refused);
});

test("buildCloudflareSite emits newsletter-feed.json from real showcases + models and isolates admin/ into internal-admin/", () => {
  const realShowcasesHtml = readFileSync(join(ROOT, "showcases/index.html"), "utf8");
  const realModels = JSON.parse(readFileSync(join(ROOT, "models.json"), "utf8"));
  const showcases = extractShowcasesFromHtml(realShowcasesHtml, SUBDOMAIN_APPS);
  assert.ok(showcases.length >= 36, `expected >= 36 showcases extracted, got ${showcases.length}`);
  const aiLens = showcases.find((s) => s.slug === "ai-lens");
  assert.ok(aiLens);
  assert.equal(aiLens.href, "https://webai.show/showcases/ai-lens/");
  assert.equal(aiLens.thumb, "https://webai.show/showcases/thumbs/ai-lens.webp");
  assert.equal(aiLens.subdomain, "lens.webai.show");

  // Every real showcase card must have normalized slugs/hrefs/thumbs with zero '..' segments and valid WebP on disk.
  for (const s of showcases) {
    assert.equal(s.slug.includes(".."), false, `slug must not contain ..: ${s.slug}`);
    assert.equal(s.slug.includes("/"), false, `slug must not contain /: ${s.slug}`);
    assert.equal(s.href.includes(".."), false, `href must not contain ..: ${s.href}`);
    assert.equal(s.thumb.includes(".."), false, `thumb must not contain ..: ${s.thumb}`);
    const thumbPath = new URL(s.thumb).pathname.replace(/^\/+/, "");
    assert.equal(existsSync(join(ROOT, thumbPath)), true, `missing showcase thumb on disk: ${thumbPath}`);
  }

  // Upward ../models/... card fixture normalizes cleanly
  const upward = extractShowcasesFromHtml(
    `<a class="idea" href="../models/functiongemma-270m/practical/" data-cat="workflows">
      <div class="idea-media"><img src="thumbs/functiongemma-agent.webp" alt="x" /></div>
      <div class="idea-body"><p class="idea-kicker">Kicker</p><h3>Tool Agent</h3><p class="idea-desc">Desc</p></div>
    </a>`,
    SUBDOMAIN_APPS,
  );
  assert.equal(upward.length, 1);
  assert.equal(upward[0].slug, "models--functiongemma-270m--practical");
  assert.equal(upward[0].href, "https://webai.show/models/functiongemma-270m/practical/");
  assert.equal(upward[0].thumb, "https://webai.show/showcases/thumbs/functiongemma-agent.webp");

  const feed = buildNewsletterFeedPayload({
    showcasesHtml: realShowcasesHtml,
    catalogue: realModels,
    subdomainApps: SUBDOMAIN_APPS,
    generatedAt: "2026-11-29T12:00:00.000Z",
  });
  assert.equal(feed.stats.showcaseCount, showcases.length);
  assert.ok(feed.stats.builtCount >= 400);
  assert.equal(feed.stats.subdomainCount, Object.keys(SUBDOMAIN_APPS).length);

  const fixture = mkdtempSync(join(tmpdir(), "cf-newsletter-build-"));
  const outDir = join(fixture, "dist");
  try {
    writeFileSync(join(fixture, "index.html"), "<!doctype html><html><head><title>Home</title></head><body></body></html>");
    writeFileSync(join(fixture, "models.json"), JSON.stringify({ models: realModels.models.slice(0, 5) }));
    mkdirSync(join(fixture, "showcases"), { recursive: true });
    writeFileSync(join(fixture, "showcases/index.html"), realShowcasesHtml);
    mkdirSync(join(fixture, "newsletter"), { recursive: true });
    writeFileSync(join(fixture, "newsletter/index.html"), "<!doctype html><html><head><title>Newsletter</title></head><body></body></html>");
    mkdirSync(join(fixture, "admin"), { recursive: true });
    writeFileSync(join(fixture, "admin/index.html"), "<!doctype html><html><head><title>Admin</title></head><body></body></html>");
    writeFileSync(join(fixture, "admin/admin.js"), "console.log('admin');");

    buildCloudflareSite({ rootDir: fixture, outDir });

    assert.equal(existsSync(join(outDir, "newsletter-feed.json")), true);
    assert.equal(existsSync(join(outDir, "newsletter/index.html")), true);
    assert.equal(existsSync(join(outDir, "internal-admin/index.html")), true);
    assert.equal(existsSync(join(outDir, "internal-admin/admin.js")), true);
    assert.equal(existsSync(join(outDir, "admin/index.html")), false, "admin/ must NOT be staged at public /admin/");

    const sitemap = readFileSync(join(outDir, "sitemap.xml"), "utf8");
    assert.match(sitemap, /<loc>https:\/\/webai\.show\/newsletter\/<\/loc>/);
    assert.doesNotMatch(sitemap, /admin/i);

    const llms = readFileSync(join(outDir, "llms.txt"), "utf8");
    assert.match(llms, /https:\/\/webai\.show\/newsletter\//);
    assert.doesNotMatch(llms, /\/admin\//);
    const sigShowcases = showcases.filter((s) => s.path.startsWith("/showcases/"));
    assert.match(llms, new RegExp(`^## Signature Showcases \\(${sigShowcases.length}\\)$`, "m"));
    for (const s of sigShowcases) {
      assert.ok(llms.includes(`](${s.href})`), `llms.txt must dynamically include signature showcase ${s.slug} (${s.href})`);
    }
  } finally {
    rmSync(fixture, { recursive: true, force: true });
  }
});
