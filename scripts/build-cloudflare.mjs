#!/usr/bin/env node
// Stage the public web-ai-showcase site into ./dist for Cloudflare Workers Static Assets.
//
// Why a staging directory instead of pointing assets.directory at "."?
//   1. Allowlist enforcement at build time: only PUBLIC_ROOT_FILES and PUBLIC_DIRECTORIES are
//      uploaded to Cloudflare — repository internals (.git, CLAUDE.md, scripts/, test/, etc.)
//      never leave the repo.
//   2. Pre-rewritten URLs & canonical tags: HTML/CSS/JS/JSON/SVG assets have legacy
//      `/web-ai-showcase/` URLs rewritten to `/` and `<link rel="canonical">` / `og:url`
//      injected at build time, so Cloudflare serves static assets directly from its edge with
//      full ETag/304/Brotli caching and zero runtime Worker CPU overhead.
//   3. Single source of truth: allowlist, isolation headers, and URL/canonical rewrites are
//      imported directly from worker.mjs, and dist/_headers is generated from ISOLATION_HEADERS.

import { createHash } from "node:crypto";
import {
  copyFileSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { dirname, extname, join, posix, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  CANONICAL_ORIGIN,
  canonicalTarget,
  formatHeadersFile,
  htmlWithCanonical,
  PUBLIC_DIRECTORIES,
  PUBLIC_ROOT_FILES,
  rewriteApplicationUrls,
  SUBDOMAIN_APPS,
} from "../worker.mjs";
import { orderedSections } from "../home-core.mjs";

const DEFAULT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
export const MAX_ASSET_BYTES = 25 * 1024 * 1024; // Cloudflare Workers Static Assets 25 MiB limit

// Raw internal QA screenshot directories under reports/ (~60 MB of PNGs) that do not belong on
// Cloudflare's static asset edge. Public reports (*.json, *.md, reports/conformance/*,
// reports/responsive/index.html + results.json) remain staged.
export const EXCLUDED_STAGE_DIRECTORIES = new Set([
  "reports/acceptance",
  "reports/webai-g7-glm-text2-screens",
  "reports/webai-g8-gibberish-screens",
  "reports/responsive/screens",
]);

export const SLIM_BUILT_FIELDS = Object.freeze([
  "slug",
  "name",
  "task",
  "modality",
  "backend",
  "runtime",
  "sizeMB",
  "hfId",
  "blurb",
  "unlocks",
  "status",
  "cachedHint",
]);

const GENERATED_ROOT_FILES = new Set([
  "models-built.json",
  "newsletter-feed.json",
  "sitemap.xml",
  "llms.txt",
]);

const REWRITABLE_EXTENSIONS = new Set([
  ".html",
  ".htm",
  ".css",
  ".js",
  ".mjs",
  ".json",
  ".webmanifest",
  ".svg",
]);

const HTML_EXTENSIONS = new Set([".html", ".htm"]);

export function canonicalPathnameForFile(relPosixPath) {
  const normalized = relPosixPath.replace(/^\/+/, "");
  if (normalized === "index.html") return "/";
  if (normalized.endsWith("/index.html")) {
    return `/${normalized.slice(0, -"index.html".length)}`;
  }
  return `/${normalized}`;
}

function decodeHtmlEntities(value) {
  return String(value ?? "")
    .replaceAll("&amp;", "&")
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">")
    .replaceAll("&quot;", '"')
    .replaceAll("&#39;", "'")
    .replaceAll("&apos;", "'")
    .replaceAll("&nbsp;", " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function extractShowcasesFromHtml(html, subdomainApps = SUBDOMAIN_APPS) {
  if (!html || typeof html !== "string") return [];
  const showcasesBase = `${CANONICAL_ORIGIN}/showcases/`;
  const subdomainByMount = new Map(
    Object.entries(subdomainApps || {}).map(([host, app]) => [app.mount, host]),
  );
  const showcases = [];
  const cardRe = /<a\b([^>]*\bclass=["'][^"']*\bidea\b[^"']*["'][^>]*)>([\s\S]*?)<\/a>/gi;
  let match;
  while ((match = cardRe.exec(html)) !== null) {
    const attrs = match[1];
    const body = match[2];
    const hrefRaw = /\bhref=["']([^"']+)["']/i.exec(attrs)?.[1] || "";
    const catRaw = /\bdata-cat=["']([^"']+)["']/i.exec(attrs)?.[1] || "workflows";

    let resolvedHref;
    try {
      resolvedHref = new URL(hrefRaw, showcasesBase);
    } catch {
      continue;
    }
    if (resolvedHref.origin !== CANONICAL_ORIGIN) continue;

    const cleanPathname = resolvedHref.pathname.replace(/\/+$/, "") || "/";
    const slug = cleanPathname.startsWith("/showcases/")
      ? cleanPathname.slice("/showcases/".length)
      : cleanPathname.replace(/^\/+/, "").replaceAll("/", "--");
    if (!slug || slug.includes("..")) continue;

    const thumbRel = /<img\b[^>]*\bsrc=["']([^"']+)["']/i.exec(body)?.[1] || "";
    let thumb = `${CANONICAL_ORIGIN}/showcases/thumbs/${encodeURIComponent(slug)}.webp`;
    if (thumbRel) {
      try {
        const resolvedThumb = new URL(thumbRel, showcasesBase);
        if (resolvedThumb.origin === CANONICAL_ORIGIN) {
          thumb = resolvedThumb.href;
        }
      } catch {
        /* keep fallback */
      }
    }

    const kicker = decodeHtmlEntities(
      /<p\b[^>]*\bclass=["'][^"']*\bidea-kicker\b[^"']*["'][^>]*>([\s\S]*?)<\/p>/i.exec(body)?.[1] ||
        "",
    );
    const title = decodeHtmlEntities(/<h3\b[^>]*>([\s\S]*?)<\/h3>/i.exec(body)?.[1] || slug);
    const description = decodeHtmlEntities(
      /<p\b[^>]*\bclass=["'][^"']*\bidea-desc\b[^"']*["'][^>]*>([\s\S]*?)<\/p>/i.exec(body)?.[1] ||
        "",
    );
    const tags = [...body.matchAll(/<span\b[^>]*\bclass=["'][^"']*\btag\b[^"']*["'][^>]*>([\s\S]*?)<\/span>/gi)]
      .map((m) => decodeHtmlEntities(m[1]))
      .filter(Boolean);

    showcases.push({
      slug,
      href: resolvedHref.href,
      path: resolvedHref.pathname,
      title,
      kicker,
      description,
      thumb,
      category: decodeHtmlEntities(catRaw),
      subdomain: subdomainByMount.get(cleanPathname) || null,
      tags,
    });
  }
  return showcases;
}

export function buildNewsletterFeedPayload({
  showcasesHtml = "",
  catalogue = { models: [] },
  subdomainApps = SUBDOMAIN_APPS,
  generatedAt = new Date().toISOString(),
} = {}) {
  const showcases = extractShowcasesFromHtml(showcasesHtml, subdomainApps);
  const allModels = Array.isArray(catalogue?.models)
    ? catalogue.models
    : Array.isArray(catalogue)
    ? catalogue
    : [];
  const builtModels = [];
  let pendingCount = 0;
  let blockedCount = 0;

  for (const m of allModels) {
    if (m?.status === "built") {
      builtModels.push({
        slug: m.slug,
        name: m.name || m.slug,
        hfId: m.hfId || "",
        task: m.task || "",
        modality: m.modality || "other",
        backend: m.backend || "wasm",
        dtype: m.dtype || null,
        sizeMB: typeof m.sizeMB === "number" ? m.sizeMB : null,
        blurb: m.blurb || "",
        unlocks: m.unlocks || "",
        lastChecked: m.support?.lastChecked || m.lastChecked || null,
        href: `${CANONICAL_ORIGIN}/models/${encodeURIComponent(m.slug)}/`,
      });
    } else if (m?.status === "pending") {
      pendingCount++;
    } else if (m?.status === "blocked") {
      blockedCount++;
    }
  }

  return {
    version: 1,
    stats: {
      builtCount: builtModels.length,
      eligibleCount: builtModels.length + pendingCount,
      pendingCount,
      blockedCount,
      totalCatalogued: allModels.length,
      showcaseCount: showcases.length,
      subdomainCount: Object.keys(subdomainApps || {}).length,
      generatedAt,
    },
    showcases,
    models: builtModels,
  };
}

export function buildModelsBuiltPayload(catalogue) {
  const models = Array.isArray(catalogue?.models)
    ? catalogue.models
    : Array.isArray(catalogue)
    ? catalogue
    : [];
  const built = [];
  let pending = 0;
  let blocked = 0;
  const tasks = new Set();
  for (const m of models) {
    if (m?.task) tasks.add(m.task);
    if (m?.status === "built") {
      const slim = {};
      for (const field of SLIM_BUILT_FIELDS) {
        if (m[field] !== undefined) slim[field] = m[field];
      }
      built.push(slim);
    } else if (m?.status === "pending") {
      pending++;
    } else if (m?.status === "blocked") {
      blocked++;
    }
  }
  return {
    built,
    counts: {
      total: models.length,
      built: built.length,
      pending,
      blocked,
    },
    taskCount: tasks.size,
  };
}

function escapeXml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&apos;");
}

export function formatSitemapXml(urls) {
  const rootUrl = `${CANONICAL_ORIGIN}/`;
  const unique = [...new Set(urls)].sort((a, b) => {
    if (a === rootUrl) return -1;
    if (b === rootUrl) return 1;
    return a.localeCompare(b);
  });
  const lines = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
  ];
  for (const loc of unique) {
    lines.push(`  <url><loc>${escapeXml(loc)}</loc></url>`);
  }
  lines.push("</urlset>");
  return `${lines.join("\n")}\n`;
}

export function formatLlmsTxt(payload, { showcases = null, subdomainApps = SUBDOMAIN_APPS } = {}) {
  const built = payload?.built || [];
  const counts = payload?.counts || { total: built.length, built: built.length, pending: 0, blocked: 0 };
  const taskCount = payload?.taskCount ?? new Set(built.map((m) => m.task).filter(Boolean)).size;
  const sections = orderedSections(built);

  // Build Signature Showcase bullets dynamically from showcases/index.html cards (with fallback/completion
  // from SUBDOMAIN_APPS when showcasesHtml is absent in minimal fixtures), instead of a stale hardcoded subset.
  const rawShowcases = Array.isArray(showcases)
    ? showcases
    : Array.isArray(payload?.showcases)
    ? payload.showcases
    : [];
  const signatureShowcases = [];
  const seenShowcaseHrefs = new Set();
  const cleanInline = (text) =>
    String(text || "")
      .replace(/<\/?code\b[^>]*>/gi, "`")
      .replace(/<[^>]+>/g, "")
      .replace(/\s+/g, " ")
      .trim();
  for (const s of rawShowcases) {
    if (!s?.href || !String(s.path || "").startsWith("/showcases/")) continue;
    const href = String(s.href);
    if (seenShowcaseHrefs.has(href)) continue;
    seenShowcaseHrefs.add(href);
    signatureShowcases.push({
      title: cleanInline(s.title || s.slug || href),
      href,
      description: cleanInline(s.description),
      subdomain: s.subdomain || null,
    });
  }
  for (const [host, app] of Object.entries(subdomainApps || {})) {
    if (!app?.mount) continue;
    const href = `${CANONICAL_ORIGIN}${app.mount.replace(/\/+$/, "")}/`;
    if (seenShowcaseHrefs.has(href)) continue;
    seenShowcaseHrefs.add(href);
    signatureShowcases.push({
      title: cleanInline(app.name || host),
      href,
      description: cleanInline(app.description),
      subdomain: host,
    });
  }

  const lines = [
    "# Web AI Showcase",
    "",
    "> Interactive showcase of AI/ML models that run locally in a web browser via WebGPU, WebAssembly (WASM), Transformers.js, ONNX Runtime Web, WebLLM, and MediaPipe — no servers, no API keys, no uploads.",
    "",
    `- Built interactive demos: ${counts.built}`,
    `- Signature interactive showcase apps: ${signatureShowcases.length}`,
    `- Catalogued browser-runnable model families: ${counts.total} (${counts.pending} pending, ${counts.blocked} blocked) across ${taskCount} tasks`,
    `- Canonical origin: ${CANONICAL_ORIGIN}/`,
    "",
    "## Key Endpoints",
    "",
    `- [Catalogue Home](${CANONICAL_ORIGIN}/): Grouped model browser, instant lexical search, and device-aware quick filters.`,
    `- [Visual Showcases & Primitives](${CANONICAL_ORIGIN}/showcases/): Outcome-first 3:2 visual gallery of ${signatureShowcases.length} signature interactive apps plus copyable /lib/ Web AI building blocks.`,
    `- [Multi-Model Workflows Hub](${CANONICAL_ORIGIN}/workflows/): 260+ chained multi-model demos grouped by developer and business workflow.`,
    `- [Side-by-Side Model Arena](${CANONICAL_ORIGIN}/compare/): Live dual-worker in-browser model comparison on identical inputs.`,
    `- [Chrome Built-in AI (0 MB)](${CANONICAL_ORIGIN}/builtin-ai/): Browser-native Prompt, Summarizer, Translator, LanguageDetector, Writer, and Rewriter APIs with cross-browser fallbacks.`,
    `- [Explore by Intent](${CANONICAL_ORIGIN}/explore/): Semantic and lexical search across the full catalogue.`,
    `- [Weekly Newsletter & Ideas](${CANONICAL_ORIGIN}/newsletter/): Automated weekly visual digest subscription and demo idea submission.`,
    `- [Storage & Cache Manager](${CANONICAL_ORIGIN}/storage/): Inspect and manage locally cached models and browser storage quota.`,
    `- [Architecture](${CANONICAL_ORIGIN}/architecture/): How client-side inference, Web Workers, Cache Storage, and cross-origin isolation work.`,
    `- [Conformance Report](${CANONICAL_ORIGIN}/reports/conformance/): Headless-browser verification results across model demos.`,
    `- [Image Credits & Provenance](${CANONICAL_ORIGIN}/image-credits/): Source attribution and licensing for bundled media assets.`,
    `- [Built Models JSON](${CANONICAL_ORIGIN}/models-built.json): Slim JSON catalogue of all built demos and counts.`,
    `- [Full Catalogue JSON](${CANONICAL_ORIGIN}/models.json): Complete catalogued universe (built, pending, and blocked).`,
    `- [Sitemap](${CANONICAL_ORIGIN}/sitemap.xml): XML sitemap of all staged HTML routes.`,
    "",
    `## Signature Showcases (${signatureShowcases.length})`,
    "",
    ...signatureShowcases.map(
      (s) =>
        `- [${s.title}](${s.href})${s.description ? `: ${s.description}` : ""}`,
    ),
    "",
    "## Standalone Subdomain Apps",
    "",
    ...Object.entries(subdomainApps || {}).map(
      ([host, app]) =>
        `- [${app.name}](https://${host}/) (canonical: ${CANONICAL_ORIGIN}${app.mount}/): ${app.description}`,
    ),
    "",
    "## Top Categories",
    "",
  ];

  for (const s of sections) {
    lines.push(
      `- [${s.label}](${CANONICAL_ORIGIN}/#${s.id}) (${s.count} built)${s.blurb ? `: ${s.blurb}` : ""}`,
    );
  }

  if (built.length) {
    lines.push("", "## Runnable Built Models", "");
    for (const s of sections) {
      lines.push(`### ${s.label} (${s.count})`, "");
      const group = built
        .filter((m) => (m.modality || "other") === s.key)
        .sort((a, b) => String(a.name || a.slug).localeCompare(String(b.name || b.slug)));
      for (const m of group) {
        const meta = [
          m.task,
          m.backend === "webgpu" ? "WebGPU" : "WASM",
          typeof m.sizeMB === "number" ? `~${m.sizeMB} MB` : null,
        ].filter(Boolean).join(" · ");
        const blurb = m.blurb ? ` — ${String(m.blurb).replace(/\s+/g, " ").trim()}` : "";
        lines.push(
          `- [${m.name || m.slug}](${CANONICAL_ORIGIN}/models/${encodeURIComponent(m.slug)}/): ${meta}${blurb}`,
        );
      }
      lines.push("");
    }
  }

  return `${lines.join("\n").trimEnd()}\n`;
}

function writeGeneratedAsset({ destPath, relPosixPath, content, maxAssetBytes, stats }) {
  mkdirSync(dirname(destPath), { recursive: true });
  const buf = Buffer.from(content, "utf8");
  if (buf.byteLength > maxAssetBytes) {
    throw new Error(
      `Staged asset exceeds Cloudflare 25 MiB limit: ${relPosixPath} (${buf.byteLength} bytes > ${maxAssetBytes})`,
    );
  }
  writeFileSync(destPath, buf);
  stats.files++;
  stats.bytes += buf.byteLength;
  return buf.byteLength;
}

function stageFile({
  srcPath,
  destPath,
  relPosixPath,
  maxAssetBytes,
  stats,
  htmlUrls,
  canonicalizeHtml = true,
  includeInSitemap = true,
}) {
  mkdirSync(dirname(destPath), { recursive: true });
  const ext = extname(relPosixPath).toLowerCase();

  if (REWRITABLE_EXTENSIONS.has(ext)) {
    const raw = readFileSync(srcPath, "utf8");
    let content = rewriteApplicationUrls(raw);
    if (HTML_EXTENSIONS.has(ext) && canonicalizeHtml) {
      const canonical = canonicalTarget(canonicalPathnameForFile(relPosixPath));
      if (canonical) {
        content = htmlWithCanonical(content, canonical);
        stats.htmlCanonicalized++;
        // Exclude internal selftest/poc pages and raw responsive report index from public sitemap.xml
        if (
          includeInSitemap &&
          !relPosixPath.includes("/__") &&
          !relPosixPath.startsWith("reports/responsive/")
        ) {
          htmlUrls.push(canonical.href);
        }
      }
    }
    const buf = Buffer.from(content, "utf8");
    if (buf.byteLength > maxAssetBytes) {
      throw new Error(
        `Staged asset exceeds Cloudflare 25 MiB limit: ${relPosixPath} (${buf.byteLength} bytes > ${maxAssetBytes})`,
      );
    }
    writeFileSync(destPath, buf);
    stats.files++;
    stats.rewritten++;
    stats.bytes += buf.byteLength;
    return;
  }

  const size = statSync(srcPath).size;
  if (size > maxAssetBytes) {
    throw new Error(
      `Staged asset exceeds Cloudflare 25 MiB limit: ${relPosixPath} (${size} bytes > ${maxAssetBytes})`,
    );
  }
  copyFileSync(srcPath, destPath);
  stats.files++;
  stats.bytes += size;
}

function walkDirectory({
  srcDir,
  destDir,
  relPrefix,
  maxAssetBytes,
  stats,
  htmlUrls,
  canonicalizeHtml = true,
  includeInSitemap = true,
}) {
  const entries = readdirSync(srcDir, { withFileTypes: true }).sort((a, b) =>
    a.name.localeCompare(b.name)
  );
  for (const entry of entries) {
    if (entry.name.startsWith(".")) {
      stats.skippedDotfiles++;
      continue;
    }
    const srcPath = join(srcDir, entry.name);
    const destPath = join(destDir, entry.name);
    const relPosixPath = relPrefix ? posix.join(relPrefix, entry.name) : entry.name;

    const lstat = lstatSync(srcPath);
    if (lstat.isSymbolicLink()) {
      stats.skippedSymlinks++;
      continue;
    }
    if (lstat.isDirectory()) {
      if (EXCLUDED_STAGE_DIRECTORIES.has(relPosixPath)) {
        stats.skippedExcludedDirs++;
        continue;
      }
      walkDirectory({
        srcDir: srcPath,
        destDir: destPath,
        relPrefix: relPosixPath,
        maxAssetBytes,
        stats,
        htmlUrls,
        canonicalizeHtml,
        includeInSitemap,
      });
    } else if (lstat.isFile()) {
      stageFile({
        srcPath,
        destPath,
        relPosixPath,
        maxAssetBytes,
        stats,
        htmlUrls,
        canonicalizeHtml,
        includeInSitemap,
      });
    }
  }
}

export function buildCloudflareSite({
  rootDir = DEFAULT_ROOT,
  outDir = join(rootDir, "dist"),
  maxAssetBytes = MAX_ASSET_BYTES,
} = {}) {
  const resolvedRoot = resolve(rootDir);
  const resolvedOut = resolve(outDir);
  if (resolvedOut === resolvedRoot) {
    throw new Error("outDir must not equal rootDir");
  }

  const t0 = Date.now();
  rmSync(resolvedOut, { recursive: true, force: true });
  mkdirSync(resolvedOut, { recursive: true });

  const htmlUrls = [];
  const stats = {
    files: 0,
    rewritten: 0,
    htmlCanonicalized: 0,
    skippedDotfiles: 0,
    skippedSymlinks: 0,
    skippedExcludedDirs: 0,
    bytes: 0,
    modelsBuiltBytes: 0,
    sitemapUrls: 0,
    llmsBytes: 0,
    elapsedMs: 0,
  };

  for (const name of [...PUBLIC_ROOT_FILES].sort()) {
    if (GENERATED_ROOT_FILES.has(name)) continue;
    const srcPath = join(resolvedRoot, name);
    if (!existsSync(srcPath)) continue;
    const lstat = lstatSync(srcPath);
    if (!lstat.isFile()) continue;
    stageFile({
      srcPath,
      destPath: join(resolvedOut, name),
      relPosixPath: name,
      maxAssetBytes,
      stats,
      htmlUrls,
    });
  }

  for (const dir of [...PUBLIC_DIRECTORIES].sort()) {
    const srcDir = join(resolvedRoot, dir);
    if (!existsSync(srcDir)) continue;
    const lstat = lstatSync(srcDir);
    if (!lstat.isDirectory()) continue;
    walkDirectory({
      srcDir,
      destDir: join(resolvedOut, dir),
      relPrefix: dir,
      maxAssetBytes,
      stats,
      htmlUrls,
    });
  }

  // Stage private admin/ UI into dist/internal-admin/ so worker.mjs can serve it ONLY after
  // verifyAdminRequest() passes — never exposed via PUBLIC_DIRECTORIES, sitemap.xml, or llms.txt.
  const adminSrcDir = join(resolvedRoot, "admin");
  if (existsSync(adminSrcDir) && lstatSync(adminSrcDir).isDirectory()) {
    walkDirectory({
      srcDir: adminSrcDir,
      destDir: join(resolvedOut, "internal-admin"),
      relPrefix: "internal-admin",
      maxAssetBytes,
      stats,
      htmlUrls,
      canonicalizeHtml: false,
      includeInSitemap: false,
    });
  }

  // Generate slim homepage/storage payload from models.json when present.
  let builtPayload = null;
  let catalogue = { models: [] };
  const modelsJsonPath = join(resolvedRoot, "models.json");
  if (existsSync(modelsJsonPath) && lstatSync(modelsJsonPath).isFile()) {
    catalogue = JSON.parse(readFileSync(modelsJsonPath, "utf8"));
    builtPayload = buildModelsBuiltPayload(catalogue);
    const json = rewriteApplicationUrls(JSON.stringify(builtPayload));
    stats.modelsBuiltBytes = writeGeneratedAsset({
      destPath: join(resolvedOut, "models-built.json"),
      relPosixPath: "models-built.json",
      content: json,
      maxAssetBytes,
      stats,
    });
  }

  // Generate build-time newsletter feed snapshot (showcases + built models + stats).
  const showcasesIndexPath = join(resolvedRoot, "showcases", "index.html");
  const showcasesHtml = existsSync(showcasesIndexPath) && lstatSync(showcasesIndexPath).isFile()
    ? readFileSync(showcasesIndexPath, "utf8")
    : "";
  const newsletterFeed = buildNewsletterFeedPayload({
    showcasesHtml,
    catalogue,
    subdomainApps: SUBDOMAIN_APPS,
  });
  stats.newsletterFeedBytes = writeGeneratedAsset({
    destPath: join(resolvedOut, "newsletter-feed.json"),
    relPosixPath: "newsletter-feed.json",
    content: rewriteApplicationUrls(JSON.stringify(newsletterFeed)),
    maxAssetBytes,
    stats,
  });

  // Generate discovery artifacts: sitemap.xml and llms.txt.
  const sitemapXml = formatSitemapXml(htmlUrls);
  stats.sitemapUrls = new Set(htmlUrls).size;
  writeGeneratedAsset({
    destPath: join(resolvedOut, "sitemap.xml"),
    relPosixPath: "sitemap.xml",
    content: sitemapXml,
    maxAssetBytes,
    stats,
  });

  const llmsTxt = formatLlmsTxt(builtPayload, {
    showcases: newsletterFeed.showcases,
    subdomainApps: SUBDOMAIN_APPS,
  });
  stats.llmsBytes = writeGeneratedAsset({
    destPath: join(resolvedOut, "llms.txt"),
    relPosixPath: "llms.txt",
    content: llmsTxt,
    maxAssetBytes,
    stats,
  });

  // Enable the slim models-built.json fast path only in staged builds where it was emitted.
  const stagedHomePath = join(resolvedOut, "home.js");
  if (existsSync(stagedHomePath) && existsSync(join(resolvedOut, "models-built.json"))) {
    const homeRaw = readFileSync(stagedHomePath, "utf8");
    const homeStampRe = /^const HAS_MODELS_BUILT = (?:false|true); \/\/ __MODELS_BUILT_STAMP__$/m;
    if (homeStampRe.test(homeRaw)) {
      writeFileSync(
        stagedHomePath,
        homeRaw.replace(homeStampRe, "const HAS_MODELS_BUILT = true; // __MODELS_BUILT_STAMP__"),
        "utf8",
      );
    }
  }

  // Stamp dist/sw.js with a deterministic content hash of the shell assets so every deploy
  // automatically rotates webai-shell-* without touching webai-runtime-v1 or transformers-cache.
  const stagedSwPath = join(resolvedOut, "sw.js");
  if (existsSync(stagedSwPath)) {
    const swRaw = readFileSync(stagedSwPath, "utf8");
    const stampRe = /^const SW_VERSION = "[^"]*"; \/\/ __SW_BUILD_STAMP__$/m;
    if (stampRe.test(swRaw)) {
      const h = createHash("sha256");
      for (
        const rel of [
          "sw.js",
          "public/styles.css",
          "home.js",
          "home-core.mjs",
          "lib/model-loader.js",
          "lib/model-cache.js",
          "lib/cross-origin-storage.mjs",
          "lib/cos-worker-bridge.mjs",
          "lib/media-input-enhance.js",
          "lib/site-shell.js",
          "lib/command-palette.js",
        ]
      ) {
        const p = join(resolvedOut, rel);
        if (existsSync(p)) {
          h.update(rel);
          h.update("\0");
          h.update(readFileSync(p));
        }
      }
      const stamp = `cf-${h.digest("hex").slice(0, 12)}`;
      const stamped = swRaw.replace(
        stampRe,
        `const SW_VERSION = "${stamp}"; // __SW_BUILD_STAMP__`,
      );
      writeFileSync(stagedSwPath, stamped, "utf8");
      stats.swBuildStamp = stamp;
    }
  }

  const headersContent = formatHeadersFile();
  writeFileSync(join(resolvedOut, "_headers"), headersContent, "utf8");
  stats.elapsedMs = Date.now() - t0;
  return stats;
}

function parseCliArgs(argv) {
  let outDir = null;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--out" && argv[i + 1]) {
      outDir = argv[++i];
    } else if (argv[i] === "--help" || argv[i] === "-h") {
      console.log("Usage: node scripts/build-cloudflare.mjs [--out <dir>]");
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${argv[i]}`);
    }
  }
  return { outDir };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === realpathSync(process.argv[1])) {
  const { outDir } = parseCliArgs(process.argv.slice(2));
  const target = outDir ? resolve(outDir) : join(DEFAULT_ROOT, "dist");
  const stats = buildCloudflareSite({ rootDir: DEFAULT_ROOT, outDir: target });
  const mb = (stats.bytes / 1_000_000).toFixed(1);
  const slimKb = (stats.modelsBuiltBytes / 1024).toFixed(1);
  const llmsKb = (stats.llmsBytes / 1024).toFixed(1);
  console.log(
    `[build-cloudflare] staged ${stats.files} files (${mb} MB, ${stats.rewritten} rewritten, ` +
      `${stats.htmlCanonicalized} HTML canonicalized, ${stats.skippedDotfiles} dotfiles skipped, ` +
      `${stats.skippedExcludedDirs} excluded dirs skipped, models-built.json ${slimKb} KB, ` +
      `sitemap.xml ${stats.sitemapUrls} URLs, llms.txt ${llmsKb} KB) into ${target} in ${stats.elapsedMs}ms`,
  );
}
