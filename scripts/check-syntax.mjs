#!/usr/bin/env node
// Pure Node.js syntax checker (`node --check`) for lib/*.js, lib/*.mjs, scripts/*.mjs, and
// worker.mjs (or explicit file paths passed on the CLI).
//
// Fails closed with exact stderr if any file fails syntax checking or any expected target is
// missing. Zero external dependencies, zero Deno tooling.

import { execFile } from "node:child_process";
import { existsSync, readdirSync, statSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const CONCURRENCY = 8;

function listMatching(dirRel, extensions) {
  const dirAbs = join(ROOT, dirRel);
  if (!existsSync(dirAbs) || !statSync(dirAbs).isDirectory()) {
    throw new Error(`missing expected directory: ${dirRel}`);
  }
  const entries = readdirSync(dirAbs, { withFileTypes: true });
  const matches = [];
  for (const entry of entries) {
    if (!entry.isFile()) continue;
    if (extensions.some((ext) => entry.name.endsWith(ext))) {
      matches.push(join(dirAbs, entry.name));
    }
  }
  matches.sort();
  if (matches.length === 0) {
    throw new Error(`no files matching ${extensions.join("/")} found in ${dirRel}`);
  }
  return matches;
}

function collectDefaultTargets() {
  const files = [
    ...listMatching("lib", [".js", ".mjs"]),
    ...listMatching("scripts", [".mjs"]),
  ];
  const workerPath = join(ROOT, "worker.mjs");
  if (!existsSync(workerPath) || !statSync(workerPath).isFile()) {
    throw new Error("missing expected file: worker.mjs");
  }
  files.push(workerPath);
  return files;
}

function collectTargets(argv) {
  if (argv.length === 0) return collectDefaultTargets();
  const files = [];
  for (const arg of argv) {
    const abs = resolve(process.cwd(), arg);
    if (!existsSync(abs) || !statSync(abs).isFile()) {
      throw new Error(`target file does not exist: ${arg}`);
    }
    files.push(abs);
  }
  return files;
}

function checkFile(absPath) {
  return new Promise((resolveResult) => {
    execFile(
      process.execPath,
      ["--check", absPath],
      { cwd: ROOT, encoding: "utf8", maxBuffer: 4 * 1024 * 1024 },
      (error, stdout, stderr) => {
        if (!error) {
          resolveResult({ ok: true, file: absPath, output: "" });
          return;
        }
        const detail = (stderr || stdout || error.message || "unknown syntax check failure").trimEnd();
        resolveResult({ ok: false, file: absPath, output: detail });
      },
    );
  });
}

async function main() {
  let targets;
  try {
    targets = collectTargets(process.argv.slice(2));
  } catch (error) {
    console.error(`check-syntax: FAIL — ${error.message}`);
    process.exit(1);
  }

  const results = new Array(targets.length);
  let cursor = 0;

  async function worker() {
    while (true) {
      const idx = cursor++;
      if (idx >= targets.length) return;
      results[idx] = await checkFile(targets[idx]);
    }
  }

  const workers = Array.from({ length: Math.min(CONCURRENCY, targets.length) }, () => worker());
  await Promise.all(workers);

  const failures = results.filter((r) => !r.ok);
  if (failures.length > 0) {
    for (const f of failures) {
      const rel = relative(ROOT, f.file) || f.file;
      console.error(`\n[check-syntax] FAIL ${rel}:`);
      console.error(f.output);
    }
    console.error(`\ncheck-syntax: FAIL (${failures.length}/${targets.length} files failed)`);
    process.exit(1);
  }

  console.log(`check-syntax: OK (${targets.length} files checked)`);
}

await main();
