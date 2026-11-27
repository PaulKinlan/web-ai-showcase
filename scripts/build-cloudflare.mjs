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
  canonicalTarget,
  formatHeadersFile,
  htmlWithCanonical,
  PUBLIC_DIRECTORIES,
  PUBLIC_ROOT_FILES,
  rewriteApplicationUrls,
} from "../worker.mjs";

const DEFAULT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
export const MAX_ASSET_BYTES = 25 * 1024 * 1024; // Cloudflare Workers Static Assets 25 MiB limit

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

function stageFile({ srcPath, destPath, relPosixPath, maxAssetBytes, stats }) {
  mkdirSync(dirname(destPath), { recursive: true });
  const ext = extname(relPosixPath).toLowerCase();

  if (REWRITABLE_EXTENSIONS.has(ext)) {
    const raw = readFileSync(srcPath, "utf8");
    let content = rewriteApplicationUrls(raw);
    if (HTML_EXTENSIONS.has(ext)) {
      const canonical = canonicalTarget(canonicalPathnameForFile(relPosixPath));
      if (canonical) {
        content = htmlWithCanonical(content, canonical);
        stats.htmlCanonicalized++;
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

function walkDirectory({ srcDir, destDir, relPrefix, maxAssetBytes, stats }) {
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
      walkDirectory({
        srcDir: srcPath,
        destDir: destPath,
        relPrefix: relPosixPath,
        maxAssetBytes,
        stats,
      });
    } else if (lstat.isFile()) {
      stageFile({ srcPath, destPath, relPosixPath, maxAssetBytes, stats });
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

  const stats = {
    files: 0,
    rewritten: 0,
    htmlCanonicalized: 0,
    skippedDotfiles: 0,
    skippedSymlinks: 0,
    bytes: 0,
    elapsedMs: 0,
  };

  for (const name of [...PUBLIC_ROOT_FILES].sort()) {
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
    });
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
  console.log(
    `[build-cloudflare] staged ${stats.files} files (${mb} MB, ${stats.rewritten} rewritten, ` +
      `${stats.htmlCanonicalized} HTML canonicalized, ${stats.skippedDotfiles} dotfiles skipped) ` +
      `into ${target} in ${stats.elapsedMs}ms`,
  );
}
