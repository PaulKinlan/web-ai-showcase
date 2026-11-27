export const SITE_PREFIX = "/web-ai-showcase";
export const CANONICAL_ORIGIN = "https://webai.show";

export const PUBLIC_ROOT_FILES = new Set([
  "download-routes.json",
  "favicon.ico",
  "home-core.mjs",
  "home.js",
  "index.html",
  "llms.txt",
  "models-built.json",
  "models.json",
  "sitemap.xml",
  "sw.js",
]);

export const PUBLIC_DIRECTORIES = new Set([
  "architecture",
  "builtin-ai",
  "compare",
  "explore",
  "image-credits",
  "image-provenance",
  "lib",
  "media",
  "models",
  "public",
  "reports",
  "search",
  "showcases",
  "storage",
  "workflows",
]);

export const ISOLATION_HEADERS = Object.freeze({
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
  "Cross-Origin-Resource-Policy": "same-origin",
  "Origin-Agent-Cluster": "?1",
  "Referrer-Policy": "strict-origin-when-cross-origin",
  "X-Content-Type-Options": "nosniff",
});

export const CACHE_CONTROL = "public, max-age=0, must-revalidate";
export const STATIC_ASSET_CACHE_CONTROL =
  "public, max-age=86400, stale-while-revalidate=604800";

export const STATIC_CACHE_PATHS = Object.freeze([
  "/media/*",
  "/search/index/vectors.i8.bin",
  "/*.png",
  "/*.jpg",
  "/*.jpeg",
  "/*.webp",
  "/*.avif",
  "/*.svg",
  "/*.wav",
  "/*.mp3",
  "/*.ogg",
  "/*.flac",
  "/*.webm",
]);

export const LEGACY_DEPLOY_HOSTS = new Set([
  "web-ai-showcase.paulkinlan-ea.deno.net",
  "web-ai-showcase-isolated.paulkinlan-ea.deno.net",
]);

const ASSET_REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308]);

export function isolated(response) {
  const headers = new Headers(response.headers);
  headers.delete("set-cookie");
  for (const [name, value] of Object.entries(ISOLATION_HEADERS)) headers.set(name, value);
  headers.set("Cache-Control", CACHE_CONTROL);
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

export function formatHeadersFile() {
  const blocks = [];
  const rootLines = ["/*"];
  for (const [name, value] of Object.entries(ISOLATION_HEADERS)) {
    rootLines.push(`  ${name}: ${value}`);
  }
  rootLines.push(`  Cache-Control: ${CACHE_CONTROL}`);
  blocks.push(rootLines.join("\n"));

  // Longer edge/browser caching for media, search vector binary, and static image/audio assets.
  // Detach only Cache-Control so all 6 ISOLATION_HEADERS from /* remain intact on every response.
  for (const pattern of STATIC_CACHE_PATHS) {
    blocks.push(
      [
        pattern,
        "  ! Cache-Control",
        `  Cache-Control: ${STATIC_ASSET_CACHE_CONTROL}`,
      ].join("\n"),
    );
  }

  return `${blocks.join("\n\n")}\n`;
}

export function publicPath(pathname) {
  const relative = pathname.replace(/^\/+|\/+$/g, "");
  if (!relative) return true;
  const segments = relative.split("/");
  if (segments.some((segment) => !segment || segment.startsWith("."))) return false;
  return segments.length === 1
    ? PUBLIC_ROOT_FILES.has(segments[0]) || PUBLIC_DIRECTORIES.has(segments[0])
    : PUBLIC_DIRECTORIES.has(segments[0]);
}

export function stripLegacyPrefix(pathname) {
  if (pathname === SITE_PREFIX || pathname === `${SITE_PREFIX}/`) return "/";
  if (pathname.startsWith(`${SITE_PREFIX}/`)) return pathname.slice(SITE_PREFIX.length);
  return null;
}

// Every URL emitted by the Worker or build step — a redirect Location, a Link: rel="canonical"
// header, or an injected <link rel="canonical">/og:url — MUST resolve onto CANONICAL_ORIGIN.
// WHATWG URL resolution treats a leading "//" (or "\", a path separator for special schemes) as a
// network-path reference, so new URL("//evil.com", CANONICAL_ORIGIN) resolves to https://evil.com/,
// and new URL("//", CANONICAL_ORIGIN) has an empty host and throws. Validate the RESOLVED target's
// origin — never the raw input string — and refuse anything off-origin or unparseable.
export function canonicalTarget(pathname) {
  let target;
  try {
    target = new URL(pathname, CANONICAL_ORIGIN);
  } catch {
    return null;
  }
  return target.origin === CANONICAL_ORIGIN ? target : null;
}

export function canonicalRedirectTarget(pathname, search = "") {
  const target = canonicalTarget(pathname);
  if (!target) return null;
  target.search = search;
  return target;
}

export function isLegacyDeployHost(hostname) {
  return LEGACY_DEPLOY_HOSTS.has(hostname);
}

export function isRewritableContentType(contentType) {
  return /(?:text\/(?:html|css|javascript)|application\/(?:javascript|json|manifest\+json)|image\/svg\+xml)/i
    .test(contentType);
}

export function rewriteApplicationUrls(source) {
  let text = source;
  for (
    const base of [
      "https://paulkinlan.github.io/web-ai-showcase/",
      "https://web-ai-showcase.paulkinlan-ea.deno.net/web-ai-showcase/",
      "https://web-ai-showcase-isolated.paulkinlan-ea.deno.net/web-ai-showcase/",
    ]
  ) {
    text = text.replaceAll(base, `${CANONICAL_ORIGIN}/`);
  }
  // Rewrite quoted/root-relative application URLs without corrupting repository URLs such as
  // https://github.com/PaulKinlan/web-ai-showcase/… .
  return text.replace(/(["'`(=])\/web-ai-showcase\//g, "$1/");
}

export function htmlWithCanonical(source, canonical) {
  const href = canonical.href.replaceAll("&", "&amp;").replaceAll('"', "&quot;");
  const withoutOld = source
    .replace(/<link\s+[^>]*rel=["']canonical["'][^>]*>\s*/gi, "")
    .replace(/<meta\s+[^>]*(?:property|name)=["']og:url["'][^>]*>\s*/gi, "");
  const metadata =
    `<link rel="canonical" href="${href}" />\n    <meta property="og:url" content="${href}" />\n    `;
  return withoutOld.replace(/<head(\s[^>]*)?>/i, (head) => `${head}\n    ${metadata}`);
}

export function createHandler(fetchAsset) {
  return async (request) => {
    const url = new URL(request.url);
    if (request.method !== "GET" && request.method !== "HEAD") {
      return isolated(
        new Response("Method not allowed", { status: 405, headers: { Allow: "GET, HEAD" } }),
      );
    }

    const legacyPath = stripLegacyPrefix(url.pathname);
    if (legacyPath !== null) {
      const target = canonicalRedirectTarget(legacyPath, url.search);
      if (!target) return isolated(new Response("Not found", { status: 404 }));
      return isolated(Response.redirect(target.href, 308));
    }

    if (isLegacyDeployHost(url.hostname)) {
      const target = canonicalRedirectTarget(url.pathname, url.search);
      if (!target) return isolated(new Response("Not found", { status: 404 }));
      return isolated(Response.redirect(target.href, 308));
    }

    if (!publicPath(url.pathname) || typeof fetchAsset !== "function") {
      return isolated(new Response("Not found", { status: 404 }));
    }

    let response;
    try {
      response = await fetchAsset(request);
    } catch {
      return isolated(new Response("Asset service unavailable", { status: 502 }));
    }

    if (ASSET_REDIRECT_STATUSES.has(response.status)) {
      const location = response.headers.get("location");
      if (location) {
        let next;
        try {
          next = new URL(location, url);
        } catch {
          return isolated(new Response("Asset redirect refused", { status: 502 }));
        }
        if (next.origin !== url.origin) {
          return isolated(new Response("Asset redirect refused", { status: 502 }));
        }
      }
      return isolated(response);
    }

    const headers = new Headers(response.headers);
    headers.delete("set-cookie");
    for (const [name, value] of Object.entries(ISOLATION_HEADERS)) headers.set(name, value);
    headers.set("Cache-Control", CACHE_CONTROL);
    if (response.status >= 200 && response.status < 300) {
      const canonical = canonicalTarget(url.pathname);
      if (canonical) headers.set("Link", `<${canonical.href}>; rel="canonical"`);
    }

    if (request.method === "HEAD" || !response.body) {
      return new Response(null, {
        status: response.status,
        statusText: response.statusText,
        headers,
      });
    }
    return new Response(response.body, {
      status: response.status,
      statusText: response.statusText,
      headers,
    });
  };
}

export default {
  async fetch(request, env) {
    const fetchAsset = env?.ASSETS ? (req) => env.ASSETS.fetch(req) : null;
    return createHandler(fetchAsset)(request);
  },
};
