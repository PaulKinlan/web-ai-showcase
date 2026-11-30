#!/usr/bin/env node
// Model + runtime currency audit (bead web-ai-showcase-fb9).
//
// Three questions, answered with evidence:
//   1. Runtime currency — which transformers.js build does each route load, and is a newer one
//      published?
//   2. Checkpoint liveness — for the artifacts a route REALLY pulls weights from (not just the
//      catalogue `hfId`, which is often the upstream base model while the route loads an
//      `onnx-community/*-ONNX` or MLC build), does it still exist, is it gated, and can the
//      declared quant still be satisfied?
//   3. Catalogue accuracy — does `models.json` cite the repo the code requests, and does its
//      `dtype` match the quant the worker actually loads?
//
// Usage:
//   node scripts/audit-model-currency.mjs                    # sweep → reports/model-currency.{json,md}
//   node scripts/audit-model-currency.mjs --slug <slug>      # one route (extraction debug)
//   node scripts/audit-model-currency.mjs --limit 20         # smoke run
//   node scripts/audit-model-currency.mjs --check            # diff vs inventory/model-currency.json
//
// Scope: a refining lower bound over the catalogued built routes at this scan depth — never a
// completeness claim. Network-dependent; an offline run reports `error` rather than guessing.

import { mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import { existsSync, readFileSync, realpathSync, statSync } from "node:fs";
import { execFileSync, execSync } from "node:child_process";
import { createHash } from "node:crypto";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { classifyTaskPair } from "./model-task-vocabulary.mjs";

const ROOT = new URL("..", import.meta.url).pathname;
const SNAPSHOT = ROOT + "inventory/model-currency.json";
const REPORT_JSON = ROOT + "reports/model-currency.json";
const REPORT_MD = ROOT + "reports/model-currency.md";
import { checkLiteralRuntimePins } from "./runtime-pin-literals.mjs";

export const ALLOWLIST_PATH = ROOT + "scripts/runtime-pin-allowlist.json";
// runtime-integrity.json is included so its contents are deliberately monitored: the reviewer of the
// derived-inventory exemption showed that listing a file as exempt while never scanning it makes the
// entry dead. Now an unauthorised version written into it is caught like anywhere else.
export const PIN_SCAN_TARGETS =
  "models/ lib/ public/ scripts/ search/ models.json sw.js runtime-integrity.json";
// Single-sourced pin patterns: the text scans and the fail-closed binary pass both use them, so
// detection cannot drift between the passes.
//
// VERSION_TOKEN captures the WHOLE RAW candidate after the package marker (`onnxruntime-web@` or
// `@huggingface/transformers@`), and that exact raw string is compared against the allowlist — never
// stripped, never normalised, never decoded, never passed through a context heuristic. It requires
// MAJOR.MINOR.PATCH and then takes every following version character (digits, letters, '.', '-', '+',
// '_') PLUS the unreviewed specifier suffixes '?', '#', '%', '='. Those four are captured (not treated
// as delimiters) so a query/hash/percent-encoded suffix can never be dropped down to an allowed base.
// (Examples below are written as bare version strings so this file does not itself trip the scans.)
//   `3.7.5+build1`   -> captured in full, rejected ('+build1' survives)
//   `3.7.5.evil`     -> captured in full, rejected
//   `3.7.5_evil`     -> captured in full, rejected
//   `3.7.5evil`      -> captured in full, rejected
//   `3.7.5-`         -> captured in full, rejected
//   `3.7.5.`         -> captured in full, rejected (a trailing dot is part of the candidate; a prose
//                       sentence-ending period is now a DELIBERATE false red — the prose author rewords)
//   `3.7.5?x=1`      -> captured in full, rejected (query-suffixed specifiers are UNREVIEWED)
//   `3.7.5#x`        -> captured in full, rejected (hash-suffixed specifiers are UNREVIEWED)
//   `3.7.5%2Fdist`   -> captured in full, rejected (a percent-encoded separator is part of the candidate)
//   `3.7.5^evil`     -> captured in full, rejected (likewise ~ | ! @ ; : , & \ $ ${...} suffixes)
//   `1.24.0-dev.20251116-b39e144322` -> full dev token (authorised only via measuredVersions)
// The candidate is terminated ONLY by `/` (a real URL path separator), a space or TAB byte, a quote,
// a backtick, `<`, `>`, or end of line. Every other byte — including `)`, `,`, `\`, `$`, and `${` — is
// part of the candidate, so a numeric pin carrying ANY of those suffixes is judged whole and rejected
// (closing the pre-cdt truncation seam in comments, JSON prose, regexes, and bare specifiers). The
// required X.Y.Z prefix keeps a bare prose shorthand like `1.21` (not a pin) from being reported as a
// phantom version. The string is valid both as POSIX ERE (for grep -E) and as a JavaScript RegExp —
// it deliberately uses literal SPACE and TAB bytes, not `[:space:]` (unsupported by RegExp) or `\s`
// (POSIX grep would read the two-character source as literal characters), which is how the grep scans
// and the in-process extraction share one definition.
export const VERSION_TOKEN = "[0-9]+\\.[0-9]+\\.[0-9]+[^/ \t\"'<>`]*";
// Engine-divergence guard: the ERE and RegExp paths only agree if the token carries a literal TAB byte.
// If an editor or formatter ever degrades the `\t` escape, fail closed at module load instead of
// silently opening a truncation hole in the grep path.
if (!VERSION_TOKEN.includes("\t")) {
  throw new Error("VERSION_TOKEN must contain a literal TAB byte (\\t) in its break class");
}
export const ORT_PIN_PATTERN = `onnxruntime-web@${VERSION_TOKEN}`;
export const TJS_PIN_PATTERN = `@huggingface/transformers@${VERSION_TOKEN}`;
// In-process full-version captures for the two text scans. The scans read each matching LINE (not
// `grep -o` records) and re-run these regexes over the line content, capturing the WHOLE RAW candidate
// so a version can never be truncated to its numeric prefix or have a suffix dropped. Shares
// VERSION_TOKEN with the grep patterns above.
const ORT_FULL_VERSION_RE = new RegExp(`onnxruntime-web@(${VERSION_TOKEN})`, "g");
const TJS_FULL_VERSION_RE = new RegExp(`@huggingface/transformers@(${VERSION_TOKEN})`, "g");
// Full-token captures for the two single-file shared pins checked below (web-llm, mediapipe). They
// reuse VERSION_TOKEN so a dev/bad suffix can never truncate down to the allowed shared base version.
const WEBLLM_VERSION_RE = new RegExp(`@mlc-ai/web-llm@(${VERSION_TOKEN})`);
const MEDIAPIPE_VERSION_ASSIGN_RE = new RegExp(`TASKS_VISION_VERSION\\s*=\\s*["'](${VERSION_TOKEN})["']`);
const MEDIAPIPE_CDN_RE = new RegExp(`tasks-vision@(${VERSION_TOKEN})`);
export const PIN_PATTERNS = [
  { label: "onnxruntime-web", grep: ORT_PIN_PATTERN },
  { label: "@huggingface/transformers", grep: TJS_PIN_PATTERN },
];
export const MIN_REASON_LENGTH = 10;
export const MIN_EVIDENCE_LENGTH = 5;
export const REVIEWED_ON_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;
export const SEMVER_VERSION_RE = /^[0-9]+\.[0-9]+\.[0-9]+$/;

// STRICT RAW (web-ai-showcase-mtu): the captured token is the WHOLE RAW candidate and is compared
// against the allowlist exactly as captured — never stripped, never normalised, never decoded, never
// context-heuristicked. A trailing full stop is part of the candidate and therefore FAILS; sentence
// punctuation in prose is now a DELIBERATE false red (accepted: the prose author rewords). Query (`?`)
// and hash (`#`) suffixed specifiers are UNREVIEWED and FAIL CLOSED (we never assume they select the
// same bytes as the bare version); a percent-encoded separator (`%2F`) is part of the candidate and
// FAILS. There is deliberately no punctuation exception and no comment detector here: both would
// re-open the truncation hole this gate exists to close. The derived-inventory exemption
// (isDerivedInventoryHit below) keeps using this same unmodified raw candidate.

const args = process.argv.slice(2);
const CHECK_ONLY = args.includes("--check");
const flag = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : null;
};
const SLUG = flag("--slug");
const LIMIT = flag("--limit") ? Number(flag("--limit")) : Infinity;
const REFRESH = args.includes("--refresh"); // ignore the cache entirely
const MAX_LIVE = flag("--max-live") ? Number(flag("--max-live")) : 300; // polite request budget
const CACHE_TTL_MS = (flag("--cache-hours") ? Number(flag("--cache-hours")) : 24) * 3600 * 1000;
const CONCURRENCY = 3;
const REQUEST_SPACING_MS = 120;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// --- id extraction ---------------------------------------------------------------------
// Ids come only from model-loading call sites. A generic `org/name` scan over prose and HTML
// links yielded 87 ids from 12 routes, 70 of them bogus 401s — precision or nothing.
const ID_PATTERNS = [
  /from_pretrained\(\s*["'`]([^"'`]+)["'`]/g,
  /\bmodelId\s*:\s*["'`]([^"'`]+)["'`]/g,
  /\bmodel_id\s*[:=]\s*["'`]([^"'`]+)["'`]/g,
  /\bmodel\s*:\s*["'`]([^"'`]+)["'`]/g,
  /\bCreateMLCEngine\(\s*["'`]([^"'`]+)["'`]/g,
  /\bcreateEngine\(\s*["'`]([^"'`]+)["'`]/g,
  /["'`]([A-Za-z0-9_.\-]+\/[A-Za-z0-9_.\-]+)\/resolve\/main/g,
  /\bdata-model(?:-id)?\s*=\s*["']([^"']+)["']/g,
];
const ID_SHAPE = /^[A-Za-z0-9][\w.-]{0,79}\/[A-Za-z0-9][\w.-]{0,79}$/;
const NON_HF =
  /^(w3\.org|schema\.org|github\.com|unpkg\.com|cdn\.|fonts\.|www\.|developer\.|developers\.|docs?\.)/;
// A repo consulted for architecture/tokenizer only — it serves no weights, so its ONNX layout
// says nothing about whether the route works.
// (repo -> quant) from one call site. A short lookahead keeps the pair inside the same options
// object: crossing a route's whole dtype set against every repo it loads is what produced the
// fashion-clip false positive (fp32 for fashion-clip, q8 for Xenova/clip-vit-base-patch16).
const PAIR_PATTERNS = [
  /(?:from_pretrained\(|modelId\s*:|\bmodel\s*:)\s*["'`]([A-Za-z0-9][\w.-]{0,79}\/[A-Za-z0-9][\w.-]{0,79})["'`][^)]{0,400}?\bdtype:\s*["'`]([a-zA-Z0-9_]+)["'`]/gs,
  /\bdtype:\s*["'`]([a-zA-Z0-9_]+)["'`][^}]{0,400}?\b(?:model|modelId)\s*:\s*["'`]([A-Za-z0-9][\w.-]{0,79}\/[A-Za-z0-9][\w.-]{0,79})["'`]/gs,
];
const CONFIG_ONLY =
  /\b(?:AutoConfig|AutoTokenizer|AutoProcessor)\.from_pretrained\(\s*["'`]([^"'`]+)["'`]/g;

async function signalsFor(slug) {
  const dir = ROOT + `models/${slug}/`;
  const out = {
    runtime: "unknown",
    weightIds: new Set(),
    configIds: new Set(),
    mlcIds: new Set(),
    explicitOnnxFiles: new Set(),
    workerDtypes: [],
    declaredModelFile: null,
    callSitePairs: {},
  };
  if (!existsSync(dir)) return out;
  let files = [];
  try {
    files = (await readdir(dir)).filter((f) => /\.(js|mjs|html)$/.test(f));
  } catch {
    return out;
  }

  const workerPath = dir + "worker.js";
  for (const f of files) {
    const t = await readFile(dir + f, "utf8");
    const isWorker = dir + f === workerPath;

    if (/lib\/webllm\.js|@mlc-ai\/web-llm|CreateMLCEngine|MLCEngine|prebuiltAppConfig/.test(t)) {
      out.runtime = "webllm";
    } else if (/@mediapipe\/tasks-/.test(t)) {
      if (out.runtime !== "webllm") out.runtime = "mediapipe";
    } else if (/onnxruntime-web/.test(t) && !/@huggingface\/transformers/.test(t)) {
      if (out.runtime === "unknown") out.runtime = "raw-ort";
    } else if (/@huggingface\/transformers/.test(t) && out.runtime === "unknown") {
      out.runtime = "transformers.js";
    }

    const configOnly = new Set([...t.matchAll(CONFIG_ONLY)].map((m) => m[1]));
    for (const re of ID_PATTERNS) {
      for (const m of t.matchAll(re)) {
        const id = m[1];
        if (!ID_SHAPE.test(id) || NON_HF.test(id)) continue;
        if (configOnly.has(id)) out.configIds.add(id);
        else out.weightIds.add(id);
      }
    }
    for (const m of t.matchAll(/\b([A-Za-z0-9_.\-]+-q4f16_\d-MLC)\b/g)) out.mlcIds.add(m[1]);
    for (const m of t.matchAll(/["'`]([^"'`]*\.onnx)["'`]/g)) {
      out.explicitOnnxFiles.add(m[1].split("/").pop());
    }
    if (isWorker) {
      for (const m of t.matchAll(PAIR_PATTERNS[0])) out.callSitePairs[m[1]] = m[2];
      for (const m of t.matchAll(PAIR_PATTERNS[1])) out.callSitePairs[m[2]] = m[1];
      out.workerDtypes = [
        ...new Set([...t.matchAll(/\bdtype:\s*["'`]([a-zA-Z0-9_]+)["'`]/g)].map((m) => m[1])),
      ];
      out.declaredModelFile = t.match(/model_file_name:\s*["'`]([^"'`]+)["'`]/)?.[1] ?? null;
    }
  }
  return out;
}

// The vocabulary map lives in ./model-task-vocabulary.mjs — a committed list of (transformers.js
// task, Hub pipeline_tag) pairs that mean the same thing, each with its reason. Mismatches that are in
// the map are recorded on the route as vocabularyEquivalent; anything else is still reported here.

// --- HF API ----------------------------------------------------------------------------
let nextSlot = 0; // global pacing so a sweep never trips HuggingFace rate limiting
async function throttle() {
  const now = Date.now();
  const at = Math.max(now, nextSlot);
  nextSlot = at + REQUEST_SPACING_MS;
  if (at > now) await sleep(at - now);
}

async function hfModel(id, attempt = 0) {
  try {
    await throttle();
    const res = await fetch(`https://huggingface.co/api/models/${id}`, {
      headers: { "user-agent": "web-ai-showcase/currency-audit" },
      signal: AbortSignal.timeout(20000),
    });
    if (res.status === 404) return { id, missing: true };
    if (res.status === 401) return { id, unauthorized: true };
    if (res.status === 429) {
      const retryAfter = Number(res.headers.get("retry-after")) || 0;
      const wait = Math.min(retryAfter * 1000 || 1500 * 2 ** attempt, 30000);
      if (attempt < 6) {
        await sleep(wait + Math.random() * 400);
        return hfModel(id, attempt + 1);
      }
      return { id, rateLimited: true };
    }
    if (res.status >= 500) throw new Error(`HTTP ${res.status}`);
    if (!res.ok) return { id, error: `HTTP ${res.status}` };
    const j = await res.json();
    return {
      id,
      gated: j.gated ?? false,
      disabled: j.disabled ?? false,
      private: j.private ?? false,
      task: j.pipeline_tag ?? null,
      library: j.library_name ?? null,
      lastModified: j.lastModified ?? null,
      sha: j.sha ?? null,
      downloads: j.downloads ?? null,
      likes: j.likes ?? null,
      onnxFiles: (j.siblings || []).map((s) => s.rfilename).filter((f) => f.endsWith(".onnx")),
    };
  } catch (e) {
    if (attempt < 2) {
      await sleep(600 * (attempt + 1));
      return hfModel(id, attempt + 1);
    }
    return { id, error: e.message };
  }
}

async function mapLimit(items, limit, fn) {
  const out = new Array(items.length);
  let next = 0, done = 0;
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (next < items.length) {
      const i = next++;
      out[i] = await fn(items[i], i);
      if (++done % 50 === 0) console.error(`  …${done}/${items.length}`);
    }
  }));
  return out;
}

// transformers.js quant token → the filename convention its ONNX repos use. Only meaningful for
// route+repo combinations that go through the pipeline's own file resolution.
const DTYPE_TOKENS = {
  fp32: [/^(onnx\/)?model\.onnx$/, /^onnx\/encoder_model\.onnx$/],
  float32: [/^(onnx\/)?model\.onnx$/, /^onnx\/encoder_model\.onnx$/],
  fp16: [/_fp16\.onnx$/],
  q8: [/_quantized\.onnx$/, /_int8\.onnx$/],
  int8: [/_quantized\.onnx$/, /_int8\.onnx$/],
  q4: [/_q4\.onnx$/],
  q4f16: [/_q4f16\.onnx$/],
};

// Run grep with an ARGV array (execFileSync, no shell): the pin patterns contain single quotes and
// backticks, and interpolating them into a shell string either breaks /bin/sh parsing outright or,
// worse, degrades silently. Exit status 1 means "no matches" (empty result); any other failure
// (bad pattern, unreadable file, spawn error, buffer overflow) propagates as a scan failure — the
// gate must never treat a failed scan as a clean one.
export function grepScan(args, cwd = ROOT) {
  try {
    return execFileSync("grep", args, { cwd, encoding: "utf8", maxBuffer: 16 * 1024 * 1024 });
  } catch (e) {
    if (e.status === 1 && e.signal == null) return "";
    throw e;
  }
}
const SCAN_TARGET_ARGS = PIN_SCAN_TARGETS.trim().split(/\s+/);

// --- Reviewed prose fingerprints (cdt) -------------------------------------------------
// A small reviewed set of KNOWN prose lines whose numeric pin carries trailing prose punctuation
// (`,`, `)`, `:`, or a JSON escape artifact). A fingerprinted line is suppressed ONLY when the full
// source line's SHA-256 matches exactly and the number of occurrences matches the reviewed count:
// editing the line, duplicating it, or adding a new prose line with the same shape all turn RED.
// Fingerprints never suppress the golden-ledger drift net and never apply to binary-classified files.
function loadProseFingerprints(root) {
  const path = join(root, "inventory/runtime-pin-prose-fingerprints.json");
  const data = JSON.parse(readFileSync(path, "utf8"));
  const entries = data.fingerprints || [];
  const used = new Map(); // index -> occurrence count actually suppressed
  const match = (file, lineContent, candidate) => {
    const sha = createHash("sha256").update(lineContent, "utf8").digest("hex");
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i];
      if (e.path !== file || e.lineSha256 !== sha || e.candidate !== candidate) continue;
      const n = (used.get(i) || 0) + 1;
      if (n > e.occurrences) return false; // duplicated line: extra occurrence is NOT suppressed
      used.set(i, n);
      return true;
    }
    return false;
  };
  const driftErrors = () => {
    const errs = [];
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i];
      const n = used.get(i) || 0;
      if (n !== e.occurrences) {
        errs.push(
          `prose fingerprint drift in ${e.path}: reviewed line for candidate "${e.candidate}" expected ${e.occurrences} occurrence(s), matched ${n} — re-review inventory/runtime-pin-prose-fingerprints.json`,
        );
      }
    }
    return errs;
  };
  return { match, driftErrors, count: entries.length };
}

// --- transformers.js pins ---------------------------------------------------------------
async function transformerPins() {
  const allowlist = JSON.parse(
    readFileSync(ROOT + "scripts/runtime-pin-allowlist.json", "utf8"),
  );
  const references = {};
  const raw = grepScan(["-I", "-rhoE", TJS_PIN_PATTERN, ...SCAN_TARGET_ARGS]);
  // Report only JUDGED versions (allowlisted or measured): with the widened cdt VERSION_TOKEN, prose
  // punctuation and escape artifacts ride along in the raw capture (`3.7.5,`, `3.7.5\`); those are
  // judged (or fingerprint-suppressed) by checkRuntimePins, and reporting them as versions would
  // mislabel prose as a local override in the currency report.
  const reportable = new Set([
    allowlist.transformers?.shared,
    ...(allowlist.transformers?.allowedLocalOverrides || []).map((o) => o.version),
    ...Object.values(allowlist.derivedInventory?.measuredVersions || {}).flat(),
  ]);
  for (const line of raw.split("\n")) {
    const v = line.split("@").pop();
    if (v && reportable.has(v)) references[v] = (references[v] || 0) + 1;
  }
  const localOverrides = {};
  const files = grepScan(["-I", "-rlE", TJS_PIN_PATTERN, "models/"])
    .trim().split("\n").filter(Boolean);
  for (const rel of files) {
    const text = await readFile(ROOT + rel, "utf8");
    for (const m of text.matchAll(TJS_FULL_VERSION_RE)) {
      if (!reportable.has(m[1])) continue;
      localOverrides[m[1]] ||= new Set();
      localOverrides[m[1]].add(rel.split("/")[1]);
    }
  }
  let latest = null, recentStable = [];
  try {
    const j = await (await fetch("https://registry.npmjs.org/@huggingface/transformers", {
      signal: AbortSignal.timeout(20000),
    })).json();
    latest = j["dist-tags"]?.latest ?? null;
    recentStable = Object.keys(j.versions || {}).filter((v) => !v.includes("-")).slice(-6);
  } catch { /* offline: report null, never guess */ }
  const shared =
    (await readFile(ROOT + "lib/webai.js", "utf8"))
      .match(new RegExp(`@huggingface/transformers@(${VERSION_TOKEN})`))?.[1] ?? null;
  return {
    shared,
    latest,
    recentStable,
    references,
    localOverrides: Object.fromEntries(
      Object.entries(localOverrides).map(([v, s]) => [v, [...s].sort()]),
    ),
  };
}

// Fail-closed binary pass (bead web-ai-showcase-5s4). The `grep -I` text scans below skip every
// file grep classifies as binary — one NUL byte in a .js file is enough. A stray or vendored pin
// inside such a file would load that exact runtime while the gate PASSed, because the match never
// reached the version/route logic. This pass mirrors the same patterns with `grep -a` and reports
// EVERY pin found in a binary-classified file as an error, including an otherwise allowlisted
// version: the allowlist is a review trail (reason/evidence/reviewedOn) and a raw version string
// inside opaque bytes carries no reviewable context, so the gate must not authorize it silently.
// Returns [{ file, hits: [{ label, versions }] }], sorted by file; empty on a clean tree.
export function findPinsInBinaryFiles() {
  const found = new Map();
  for (const { label, grep } of PIN_PATTERNS) {
    const filesMatching = (flag) => {
      const raw = grepScan([`-rl${flag}E`, grep, ...SCAN_TARGET_ARGS]);
      return new Set(raw.split("\n").filter(Boolean));
    };
    const textFiles = filesMatching("I"); // exactly what the text scans can attribute
    for (const file of filesMatching("")) {
      if (textFiles.has(file)) continue;
      const raw = grepScan(["-aoE", grep, "--", file]);
      const versions = new Set();
      for (const line of raw.split("\n")) {
        // Diagnostic only: every hit in a binary-classified file is unconditionally RED, so the
        // reported string never decides pass/fail. Cut at the first control byte (e.g. the NUL that
        // made grep -I skip the file): the shared VERSION_TOKEN deliberately cannot exclude NUL (an
        // argv byte cannot contain it), so it rides along in the raw capture.
        const v = line.split("@").pop()?.replace(/[\x00-\x1f\x7f-\x9f].*$/, "").trim();
        if (v) versions.add(v);
      }
      const entry = found.get(file) ?? { file, hits: [] };
      entry.hits.push({ label, versions: [...versions].sort() });
      found.set(file, entry);
    }
  }
  return [...found.values()].sort((a, b) => a.file.localeCompare(b.file));
}

// NARROW CLAIM (web-ai-showcase-mtu): this gate validates LITERAL numeric-version runtime references in
// the scanned paths (PIN_SCAN_TARGETS) only. It does NOT claim to cover dynamically built URLs,
// floating/`latest` specifiers, transitive downloads, or unscanned paths — those remain separate,
// tracked gaps (floating pins, constant-built ORT URLs), not something this gate silently absorbs.
export function checkRuntimePins() {
  if (!existsSync(ALLOWLIST_PATH)) {
    return ["missing scripts/runtime-pin-allowlist.json — runtime pin allowlist required"];
  }
  let allowlist;
  try {
    allowlist = JSON.parse(readFileSync(ALLOWLIST_PATH, "utf8"));
  } catch (e) {
    return [`failed to parse scripts/runtime-pin-allowlist.json: ${e.message}`];
  }

  // Structural validation: every entry must be self-justifying by construction
  if (
    !allowlist.transformers?.shared || !SEMVER_VERSION_RE.test(allowlist.transformers.shared) ||
    !Array.isArray(allowlist.transformers?.allowedLocalOverrides)
  ) {
    return ["scripts/runtime-pin-allowlist.json: missing or invalid transformers configuration"];
  }

  const seenOverrideVersions = new Set();
  for (const o of allowlist.transformers.allowedLocalOverrides) {
    if (!o.version || !SEMVER_VERSION_RE.test(o.version)) {
      return [`scripts/runtime-pin-allowlist.json: override version "${o.version}" must be semver`];
    }
    if (seenOverrideVersions.has(o.version)) {
      return [
        `scripts/runtime-pin-allowlist.json: duplicate override entry for version "${o.version}"`,
      ];
    }
    seenOverrideVersions.add(o.version);

    if (!Array.isArray(o.slugs) || o.slugs.length === 0) {
      return [
        `scripts/runtime-pin-allowlist.json: override for "${o.version}" needs non-empty slugs array`,
      ];
    }
    for (const slug of o.slugs) {
      const modelDir = join(ROOT, "models", slug);
      if (!existsSync(modelDir) || !statSync(modelDir).isDirectory()) {
        return [
          `scripts/runtime-pin-allowlist.json: override for "${o.version}" names nonexistent model directory "models/${slug}"`,
        ];
      }
    }
    if (!o.reason || String(o.reason).trim().length <= MIN_REASON_LENGTH) {
      return [
        `scripts/runtime-pin-allowlist.json: override for "${o.version}" needs documented reason (> ${MIN_REASON_LENGTH} chars)`,
      ];
    }
    if (!o.evidence || String(o.evidence).trim().length <= MIN_EVIDENCE_LENGTH) {
      return [
        `scripts/runtime-pin-allowlist.json: override for "${o.version}" needs documented evidence (> ${MIN_EVIDENCE_LENGTH} chars)`,
      ];
    }
    if (!o.reviewedOn || !REVIEWED_ON_DATE_RE.test(o.reviewedOn)) {
      return [
        `scripts/runtime-pin-allowlist.json: override for "${o.version}" reviewedOn must be YYYY-MM-DD date`,
      ];
    }
  }

  if (allowlist.derivedInventory) {
    const di = allowlist.derivedInventory;
    const EXEMPTABLE = ["sw.js", "runtime-integrity.json", "scripts/runtime-integrity.mjs"];
    if (!Array.isArray(di.files)) {
      return ["scripts/runtime-pin-allowlist.json: derivedInventory.files must be an array"];
    }
    // Restrict to exactly the generated inventory. Without this, adding any model worker here would
    // silently exempt it forever - a reviewer demonstrated exactly that against the previous revision.
    const badPath = di.files.find((f) => typeof f !== "string" || !EXEMPTABLE.includes(f));
    if (badPath) {
      return [
        `scripts/runtime-pin-allowlist.json: derivedInventory.files may only name the generated inventory (${EXEMPTABLE.join(", ")}), not "${badPath}"`,
      ];
    }
    // Set EQUALITY, not merely "permitted". The exempt set must be exactly this immutable list: adding a
    // route file is the bypass to close (isDerivedInventoryHit would return true for it), and narrowing it
    // silently would hide which files are exempt. Equality makes both impossible without editing this
    // validator, which is itself a reviewed file.
    const wantSet = [...EXEMPTABLE].sort().join("|");
    const gotSet = [...di.files].sort().join("|");
    if (gotSet !== wantSet) {
      return [
        `scripts/runtime-pin-allowlist.json: derivedInventory.files must be EXACTLY [${EXEMPTABLE.join(", ")}] (got [${di.files.join(", ")}])`,
      ];
    }
    if (typeof di.reason !== "string" || di.reason.length <= 10) {
      return ["scripts/runtime-pin-allowlist.json: derivedInventory.reason is required (> 10 chars)"];
    }
    if (!REVIEWED_ON_DATE_RE.test(String(di.reviewedOn))) {
      return ["scripts/runtime-pin-allowlist.json: derivedInventory.reviewedOn must be YYYY-MM-DD"];
    }
    if (!Array.isArray(di.gatedBy) || di.gatedBy.length === 0) {
      return ["scripts/runtime-pin-allowlist.json: derivedInventory.gatedBy must be a non-empty array"];
    }
    if (!di.measuredVersions || typeof di.measuredVersions !== "object" || Array.isArray(di.measuredVersions)) {
      return ["scripts/runtime-pin-allowlist.json: derivedInventory.measuredVersions must be an object"];
    }
    for (const [lib, versions] of Object.entries(di.measuredVersions)) {
      if (!Array.isArray(versions) || versions.length === 0) {
        return [`scripts/runtime-pin-allowlist.json: derivedInventory.measuredVersions["${lib}"] must be a non-empty array`];
      }
    }
  }
  if (
    !Array.isArray(allowlist.onnxruntimeWeb?.allowedVersions) ||
    allowlist.onnxruntimeWeb.allowedVersions.length === 0
  ) {
    return ["scripts/runtime-pin-allowlist.json: missing onnxruntimeWeb.allowedVersions array"];
  }

  const seenOrtVersions = new Set();
  for (const o of allowlist.onnxruntimeWeb.allowedVersions) {
    if (!o.version || !SEMVER_VERSION_RE.test(o.version)) {
      return [
        `scripts/runtime-pin-allowlist.json: onnxruntimeWeb version "${o.version}" must be semver`,
      ];
    }
    if (seenOrtVersions.has(o.version)) {
      return [
        `scripts/runtime-pin-allowlist.json: duplicate onnxruntimeWeb entry for version "${o.version}"`,
      ];
    }
    seenOrtVersions.add(o.version);

    if (!o.reason || String(o.reason).trim().length <= MIN_REASON_LENGTH) {
      return [
        `scripts/runtime-pin-allowlist.json: onnxruntimeWeb "${o.version}" needs documented reason (> ${MIN_REASON_LENGTH} chars)`,
      ];
    }
    if (!o.evidence || String(o.evidence).trim().length <= MIN_EVIDENCE_LENGTH) {
      return [
        `scripts/runtime-pin-allowlist.json: onnxruntimeWeb "${o.version}" needs documented evidence (> ${MIN_EVIDENCE_LENGTH} chars)`,
      ];
    }
    if (!o.reviewedOn || !REVIEWED_ON_DATE_RE.test(o.reviewedOn)) {
      return [
        `scripts/runtime-pin-allowlist.json: onnxruntimeWeb "${o.version}" reviewedOn must be YYYY-MM-DD date`,
      ];
    }
  }

  if (
    !allowlist.webLlm?.shared || !allowlist.webLlm?.evidence || !allowlist.webLlm?.reviewedOn ||
    String(allowlist.webLlm.evidence).trim().length <= MIN_EVIDENCE_LENGTH ||
    !REVIEWED_ON_DATE_RE.test(allowlist.webLlm.reviewedOn)
  ) {
    return [
      "scripts/runtime-pin-allowlist.json: invalid webLlm configuration (needs shared, evidence > 5 chars, reviewedOn YYYY-MM-DD)",
    ];
  }
  if (
    !allowlist.mediapipe?.shared || !allowlist.mediapipe?.evidence ||
    !allowlist.mediapipe?.reviewedOn ||
    String(allowlist.mediapipe.evidence).trim().length <= MIN_EVIDENCE_LENGTH ||
    !REVIEWED_ON_DATE_RE.test(allowlist.mediapipe.reviewedOn)
  ) {
    return [
      "scripts/runtime-pin-allowlist.json: invalid mediapipe configuration (needs shared, evidence > 5 chars, reviewedOn YYYY-MM-DD)",
    ];
  }

  const errors = [];
  // Number of pin occurrences the text scans below actually examined, per pattern. This is the
  // non-vacuity signal: a pattern that matched nothing returns 0 for its own scan and the test fails
  // loudly rather than passing on an empty (trivially clean) result. Tracking each pattern separately
  // means a broken scan for ONE runtime cannot be masked by the other runtime's healthy count
  // (web-ai-showcase-mtu: the single total previously let a fully-broken onnxruntime-web scan pass
  // because the transformers count alone already cleared the floor).
  const scannedCounts = { onnxruntimeWeb: 0, transformers: 0 };

  // The generated integrity inventory is EXEMPT from route-scoped pin checking, and the exemption is
  // recorded as data in scripts/runtime-pin-allowlist.json (derivedInventory) rather than being a
  // silent skip in this file, so a reviewer can see and challenge exactly what is exempt.
  // sw.js emits those URLs inside a delimited generated block; the rest of sw.js is still scanned, so a
  // runtime URL hardcoded elsewhere in the worker still fails. See the allowlist for what gates it instead.
  const derivedInventoryFiles = new Set(allowlist.derivedInventory?.files || []);
  const derivedMeasured = allowlist.derivedInventory?.measuredVersions || {};
  let swGeneratedRange = null;
  try {
    const swLines = readFileSync(ROOT + "sw.js", "utf8").split("\n");
    const starts = swLines.map((l, n) => (l.includes(">>> runtime-integrity (generated") ? n : -1)).filter((n) => n >= 0);
    const ends = swLines.map((l, n) => (l.includes("<<< runtime-integrity") ? n : -1)).filter((n) => n >= 0);
    // FAIL CLOSED on a missing OR DUPLICATED marker. With duplicates, findIndex would silently pick the
    // first of each and could exempt a span wider than the real manifest. Refuse the exemption and say so
    // loudly rather than guessing which marker is genuine.
    const start = starts.length === 1 ? starts[0] : -1;
    const end = ends.length === 1 ? ends[0] : -1;
    if (starts.length !== 1 || ends.length !== 1) {
      errors.push(
        `sw.js must contain exactly one '>>> runtime-integrity (generated' marker and one '<<< runtime-integrity' marker (found ${starts.length} and ${ends.length}); the derived-inventory exemption is disabled so nothing is skipped`,
      );
    }
    if (starts.length === 1 && ends.length === 1 && starts[0] >= ends[0]) {
      errors.push(
        "sw.js runtime-integrity markers must be a single ORDERED pair (opening before closing); the exemption is disabled so nothing is skipped",
      );
    }
    // [start + 2, end] is the generated block WITHOUT either marker line, so a pin written on a marker
    // line is never exempt. Note this range can never be made airtight by arithmetic alone: a line
    // inserted just above the closing marker always lands inside it. That is why the exemption is
    // version-scoped below - the range only says WHERE an exempt line may be, never WHAT may appear there.
    if (start >= 0 && end > start) swGeneratedRange = [start + 2, end];
  } catch {
    // sw.js absent: nothing to exempt, every hit is scanned normally.
  }
  // A pin is in the DERIVED region when it lives in one of the generated-inventory files, or inside the
  // sw.js generated block. (The block is the only part of sw.js that is exempt; the rest of sw.js is
  // scanned as normal prose.) This is the file/line half of the exemption — the version half is checked
  // separately in isDerivedInventoryHit. The raw candidate is passed through UNMODIFIED: no normalisation
  // is applied to any hit, derived or not.
  const isDerivedRegion = (file, lineNo) => {
    if (!file || !derivedInventoryFiles.has(file)) return false;
    if (file !== "sw.js") return true; // runtime-integrity.json / scripts/runtime-integrity.mjs are wholly derived
    if (!swGeneratedRange) return false; // markers broken → exemption disabled → nothing derived in sw.js
    const n = Number(lineNo);
    return Number.isFinite(n) && n >= swGeneratedRange[0] && n <= swGeneratedRange[1];
  };
  const isDerivedInventoryHit = (file, lineNo, lib, version) => {
    if (!isDerivedRegion(file, lineNo)) return false;
    // VERSION-SCOPED: the file alone earns nothing. The version must also be one the generated inventory
    // actually measured, so an unauthorised runtime version appearing in any of these files is STILL an
    // error - which is the whole point of the gate. A reviewer defeated an earlier file-scoped version of
    // this by adding an unauthorised pin inside the generated block and in the generator's arrays.
    const allowed = derivedMeasured[lib];
    return Array.isArray(allowed) && allowed.includes(version);
  };

  const proseFingerprints = loadProseFingerprints(ROOT);

  // 1. Check onnxruntime-web versions (using grep -I)
  const allowedOrt = new Set(
    (allowlist.onnxruntimeWeb?.allowedVersions || []).map((v) => v.version),
  );
  try {
    const raw = grepScan(["-I", "-rnE", ORT_PIN_PATTERN, ...SCAN_TARGET_ARGS]);
    const foundOrt = new Set();
    for (const line of raw.split("\n")) {
      if (!line.trim()) continue;
      const hit = line.match(/^(.*?):(\d+):(.+)$/);
      const file = hit ? hit[1] : null;
      const lineNo = hit ? hit[2] : null;
      const content = hit ? hit[3] : line;
      // Enumerate EVERY match on the line (grep emits each matching line once; matchAll re-reads the
      // content so a multi-match line cannot hide its later versions). The capture uses the WHOLE RAW
      // candidate (including any suffix) so `1.21.0+malicious` is never truncated to `1.21.0`.
      for (const m of content.matchAll(ORT_FULL_VERSION_RE)) {
        scannedCounts.onnxruntimeWeb++;
        const rawVersion = m[1];
        if (!rawVersion) continue;
        // STRICT RAW: the whole captured candidate is judged exactly as captured (no trailing-dot
        // stripping, no query/hash/percent decoding). The derived-inventory exemption also receives this
        // same unmodified raw candidate. Reviewed prose fingerprints (cdt) are matched per occurrence
        // BEFORE the version dedup below, so a duplicated fingerprinted line cannot hide a new pin.
        if (proseFingerprints.match(file, content, rawVersion)) continue;
        if (isDerivedInventoryHit(file, lineNo, "onnxruntime-web", rawVersion)) continue;
        foundOrt.add(rawVersion);
      }
    }
    for (const v of foundOrt) {
      if (!allowedOrt.has(v)) {
        errors.push(
          `unauthorized onnxruntime-web version "${v}" — not in scripts/runtime-pin-allowlist.json`,
        );
      }
    }
  } catch (e) {
    errors.push(`failed to scan onnxruntime-web versions: ${e.message}`);
  }

  // 2. Check @huggingface/transformers versions with route-scoping (using grep -I)
  const allowedTjsShared = allowlist.transformers.shared;
  const tjsOverrideMap = new Map();
  for (const o of allowlist.transformers.allowedLocalOverrides) {
    tjsOverrideMap.set(o.version, new Set(o.slugs));
  }

  try {
    // Full-line capture (no -o). grep emits each matching line once; matchAll below re-reads the
    // content and enumerates EVERY match, so a second, unapproved pin on the same line is still judged
    // independently.
    const raw = grepScan(["-I", "-rnE", TJS_PIN_PATTERN, ...SCAN_TARGET_ARGS]);
    for (const line of raw.split("\n")) {
      if (!line.trim()) continue;
      const tjsHit = line.match(/^(.*?):(\d+):(.*)$/);
      const colonIdx = line.indexOf(":");
      const file = tjsHit ? tjsHit[1] : colonIdx >= 0 ? line.slice(0, colonIdx) : line;
      const lineNo = tjsHit ? tjsHit[2] : null;
      const content = tjsHit ? tjsHit[3] : line;
      // Enumerate EVERY match on the line, not just the first, so a second unapproved pin on the same
      // line is still judged independently. The capture uses the whole raw candidate (including any
      // suffix) so `3.7.5-evil.1` is never truncated to `3.7.5`.
      const matches = [...content.matchAll(TJS_FULL_VERSION_RE)];
      if (matches.length === 0) continue;
      for (const m of matches) {
        scannedCounts.transformers++;
        const rawVersion = m[1];
        // Reviewed prose fingerprints (cdt) suppress ONLY the exact reviewed line + candidate +
        // occurrence count; anything else falls through to the strict-raw judgment below.
        if (proseFingerprints.match(file, content, rawVersion)) continue;
        if (isDerivedInventoryHit(file, lineNo, "@huggingface/transformers", rawVersion)) continue;
        // STRICT RAW: judged exactly as captured (see VERSION_TOKEN).
        const v = rawVersion;
        if (v === allowedTjsShared) continue;

        const allowedSlugs = tjsOverrideMap.get(v);
        if (!allowedSlugs) {
          errors.push(
            `unauthorized @huggingface/transformers version "${v}" in ${file} — not in scripts/runtime-pin-allowlist.json`,
          );
          continue;
        }

        // If version is an allowed override, assert that the file belongs to an authorized slug
        const slugMatch = file.match(/^models\/([^/]+)\//);
        const slug = slugMatch ? slugMatch[1] : null;
        if (!slug || !allowedSlugs.has(slug)) {
          errors.push(
            `unauthorized @huggingface/transformers override "${v}" in ${file} — route "${
              slug || file
            }" is not authorized in scripts/runtime-pin-allowlist.json`,
          );
        }
      }
    }
  } catch (e) {
    errors.push(`failed to scan @huggingface/transformers versions: ${e.message}`);
  }

  // 3. Check @mlc-ai/web-llm in lib/webllm.js
  if (existsSync(ROOT + "lib/webllm.js")) {
    const text = readFileSync(ROOT + "lib/webllm.js", "utf8");
    const m = text.match(WEBLLM_VERSION_RE);
    const v = m ? m[1] : null;
    if (v !== allowlist.webLlm?.shared) {
      errors.push(
        `lib/webllm.js pins web-llm version "${v}", expected "${allowlist.webLlm?.shared}" per scripts/runtime-pin-allowlist.json`,
      );
    }
  }

  // 4. Check @mediapipe/tasks-vision in lib/mediapipe.js
  if (existsSync(ROOT + "lib/mediapipe.js")) {
    const text = readFileSync(ROOT + "lib/mediapipe.js", "utf8");
    const m = text.match(MEDIAPIPE_VERSION_ASSIGN_RE) || text.match(MEDIAPIPE_CDN_RE);
    const v = m ? m[1] : null;
    if (v !== allowlist.mediapipe?.shared) {
      errors.push(
        `lib/mediapipe.js pins tasks-vision version "${v}", expected "${allowlist.mediapipe?.shared}" per scripts/runtime-pin-allowlist.json`,
      );
    }
  }

  // 3. Fail-closed binary pass: anything the `grep -I` scans above could not see (bead
  //    web-ai-showcase-5s4). A match in a binary-classified file is an error, never a skip.
  try {
    for (const { file, hits } of findPinsInBinaryFiles()) {
      const detail = hits.map((h) => `${h.label}: ${h.versions.join(", ")}`).join("; ");
      errors.push(
        `runtime pin in binary-classified file ${file} (${detail}) — grep -I skips these, so the version/route scans above never saw it; fail-closed per web-ai-showcase-5s4`,
      );
    }
  } catch (e) {
    errors.push(`failed to scan binary-classified files for runtime pins: ${e.message}`);
  }

  // Prose fingerprint reconciliation (cdt): every reviewed fingerprint must have matched exactly its
  // reviewed occurrence count — a missing (edited/removed) or extra (duplicated) occurrence is drift.
  errors.push(...proseFingerprints.driftErrors());

  // 4. Additive whole-raw LITERAL pass (web-ai-showcase-j9z): every executable
  //    string/template/script-src literal bearing a package marker is judged on
  //    its COMPLETE raw specifier via the AST parser entry point, and every
  //    nonnumeric marker occurrence must match the reviewed golden ledger.
  //    Fail-closed on nested templates, floating specifiers, cooked escapes,
  //    unsupported contexts and unparseable marker/sink-bearing sources.
  //    Counters are ADDITIVE (literalScannedCounts) and never mask the legacy
  //    scannedCounts floors above.
  try {
    const literal = checkLiteralRuntimePins(ROOT, PIN_SCAN_TARGETS, allowlist, isDerivedInventoryHit);
    errors.push(...literal.errors);
    errors.literalScannedCounts = literal.counters;
  } catch (e) {
    errors.push(`literal runtime-pin pass failed closed: ${e.message}`);
  }

  // Non-vacuity signal: how many pin occurrences the text scans actually examined. Attached to the
  // errors array as a named property (not an indexed element) so existing callers that read .length or
  // iterate the array keep working, while the test can assert the scan saw a healthy positive number of
  // pins instead of silently returning [] because the pattern matched nothing. `scannedCount` is the
  // total (kept for compatibility); `scannedCounts` carries the per-pattern breakdown so a broken scan
  // for ONE runtime cannot hide behind the other runtime's count.
  errors.scannedCount = scannedCounts.onnxruntimeWeb + scannedCounts.transformers;
  errors.scannedCounts = { ...scannedCounts };
  return errors;
}

// --- main ------------------------------------------------------------------------------
async function main() {
  const cat = JSON.parse(await readFile(ROOT + "models.json", "utf8"));
  const built = cat.models.filter((m) => m.status === "built");
  const selected = SLUG ? built.filter((m) => m.slug === SLUG) : built;
  if (SLUG && selected.length === 0) {
    console.error(`no built route with slug ${SLUG}`);
    process.exit(2);
  }
  const targets = selected.slice(0, LIMIT === Infinity ? undefined : LIMIT);
  const routeRecords = {};

if (CHECK_ONLY) {
  // Offline gate: no network. Asserts only what committed evidence can support —
  //   exit 1: the catalogue changed since a route was verified (needs a --refresh re-audit),
  //           or an unauthorized runtime version was found.
  //   exit 2: a built route has never been verified (coverage gap)
  //   exit 0: every built route is covered, evidence matches catalogue, and runtime pins are authorized
  if (!existsSync(SNAPSHOT)) {
    console.error(
      "currency check FAILED: inventory/model-currency.json missing — run `node scripts/audit-model-currency.mjs` to generate",
    );
    process.exit(1);
  }
  let snap;
  try {
    snap = JSON.parse(readFileSync(SNAPSHOT, "utf8"));
  } catch (e) {
    console.error(
      `currency check FAILED: inventory/model-currency.json is corrupted: ${e.message}`,
    );
    process.exit(1);
  }
  const rec = snap.routes || {};
  const drifted = [], uncovered = [];
  for (const m of built) {
    const r = rec[m.slug];
    if (!r?.checkedAt) {
      uncovered.push(m.slug);
      continue;
    }
    const changes = [];
    if (r.hfId !== m.hfId) changes.push(`cited model ${r.hfId} → ${m.hfId}`);
    if (r.loadedId && m.loadedId && r.loadedId !== m.loadedId) {
      changes.push(`loaded model ${r.loadedId} → ${m.loadedId}`);
    }
    if (r.catalogueDtype !== (m.dtype ?? null)) {
      changes.push(
        `dtype ${JSON.stringify(r.catalogueDtype)} → ${JSON.stringify(m.dtype ?? null)}`,
      );
    }
    if (changes.length) drifted.push({ slug: m.slug, hfId: m.hfId, changes });
  }

  const pinErrors = checkRuntimePins();

  const report = {
    generated: new Date().toISOString(),
    mode: "check (offline)",
    builtRoutes: built.length,
    verifiedRoutes: built.length - uncovered.length,
    drifted,
    uncovered,
    pinErrors,
  };

  if (drifted.length || uncovered.length || pinErrors.length) {
    console.error("=== CURRENCY & RUNTIME PIN GATE ===");
    if (pinErrors.length) {
      console.error(`FAIL — ${pinErrors.length} unauthorized runtime pin(s):`);
      for (const e of pinErrors) console.error(`  ✗ ${e}`);
    }
    if (drifted.length) {
      console.error(
        `FAIL — ${drifted.length} route(s) changed since verification — re-run with --refresh:`,
      );
      for (const d of drifted) console.error(`  ✗ ${d.slug}: ${d.changes.join(", ")}`);
    }
    if (uncovered.length) {
      console.error(
        `FAIL — ${uncovered.length}/${built.length} built route(s) never verified in inventory: ${
          uncovered.slice(0, 5).join(", ")
        }`,
      );
    }
    process.exit(1);
  }

  console.log("=== CURRENCY & RUNTIME PIN GATE ===");
  console.log(
    `PASS — ${built.length} built routes covered; evidence matches catalogue; runtime pins authorized.`,
  );
  process.exit(0);
}

console.error(`Scanning ${targets.length} built route(s) for runtime + requested model ids…`);
const cited = new Set(),
  weightIds = new Set(),
  configIds = new Set(),
  perRoute = [],
  mlcRoutes = [];
for (const m of targets) {
  const sig = await signalsFor(m.slug);
  for (const id of sig.weightIds) weightIds.add(id);
  for (const id of sig.configIds) configIds.add(id);
  cited.add(m.hfId);
  if (sig.mlcIds.size) mlcRoutes.push({ slug: m.slug, mlcIds: [...sig.mlcIds] });
  const loadedId = m.loadedId || (sig.weightIds.size > 0 ? [...sig.weightIds][0] : m.hfId);
  const loadedVia = m.loadedVia ||
    (sig.runtime !== "unknown" ? sig.runtime : (m.runtime || "transformers.js"));
  if (loadedId && loadedVia !== "mediapipe" && loadedVia !== "mlc-cdn" && loadedVia !== "webllm") {
    weightIds.add(loadedId);
  }
  routeRecords[m.slug] = {
    hfId: m.hfId,
    loadedId,
    loadedVia,
    catalogueDtype: m.dtype ?? null,
    checkedAt: new Date().toISOString(),
  };
  perRoute.push({
    slug: m.slug,
    hfId: m.hfId,
    loadedId,
    loadedVia,
    task: m.task,
    catalogueDtype: m.dtype ?? null,
    runtime: sig.runtime,
    weightIds: [...sig.weightIds].sort(),
    configIds: [...sig.configIds].sort(),
    explicitOnnxFiles: [...sig.explicitOnnxFiles].sort(),
    declaredModelFile: sig.declaredModelFile,
    workerDtypes: sig.workerDtypes,
    callSitePairs: sig.callSitePairs,
  });
}

const looksLikeRepo = (id) => ID_SHAPE.test(id) && !NON_HF.test(id) && !id.startsWith("mediapipe/");
const sweep = [...new Set([...cited, ...weightIds, ...configIds])].filter(looksLikeRepo).sort();
const snapshot = existsSync(SNAPSHOT)
  ? JSON.parse(await readFile(SNAPSHOT, "utf8"))
  : { models: {} };
const prev = snapshot.models || {};
// Only a successful verification satisfies the cache; failures and throttles are retried next run.
const fresh = (id) =>
  !REFRESH && prev[id]?.outcome === "verified" && prev[id]?.verifiedAt &&
  Date.now() - Date.parse(prev[id].verifiedAt) < CACHE_TTL_MS;
const cachedCount = sweep.filter(fresh).length;

// Never-checked and stalest repos go first, so a budgeted run converges over successive runs
// instead of re-checking the head of an alphabetical list and starving the tail.
const queue = [...sweep].sort((a, b) => {
  const ca = prev[a]?.checkedAt ? Date.parse(prev[a].checkedAt) : 0;
  const cb = prev[b]?.checkedAt ? Date.parse(prev[b].checkedAt) : 0;
  return ca - cb || a.localeCompare(b);
}).filter((id) => !fresh(id));

console.error(
  `Health-checking ${sweep.length} unique HF repos (${cited.size} cited · ${weightIds.size} weights · ${configIds.size} config-only)…`,
);

let liveFetches = 0;
const deferred = new Set();
const fetched = await mapLimit(queue, CONCURRENCY, async (id) => {
  if (liveFetches >= MAX_LIVE) {
    deferred.add(id);
    return { id, deferred: true };
  }
  liveFetches++;
  return hfModel(id);
});
// Cached evidence is replayed into the same flag fields a live fetch would set, so a 401 or a
// 404 established on an earlier run keeps being reported instead of quietly disappearing.
const replay = (rec) =>
  !rec ? {} : {
    ...rec,
    ...(rec.outcome === "missing" ? { missing: true } : {}),
    ...(rec.outcome === "unauthorized" ? { unauthorized: true } : {}),
    ...(rec.outcome === "rate-limited" ? { rateLimited: true } : {}),
    ...(rec.outcome === "error" ? { error: rec.errorMessage || "recorded error" } : {}),
  };
const api = new Map([
  ...sweep.map((id) => [id, replay(prev[id])]),
  ...fetched.map((r) => [r.id, r]),
]);

const findings = [], records = {};
for (const id of sweep) {
  const r = api.get(id) ?? {};
  const asWeights = perRoute.filter((rt) => {
    if (
      rt.loadedVia === "mediapipe" ||
      rt.loadedVia === "mlc-cdn" ||
      rt.loadedVia === "webllm"
    ) {
      return false;
    }
    if (rt.loadedId && rt.loadedId !== rt.hfId) {
      return rt.loadedId === id;
    }
    return rt.loadedId === id || rt.weightIds.includes(id);
  });
  const asConfig = perRoute.filter((rt) => rt.configIds.includes(id));
  const f = {
    hfId: id,
    citedBy: perRoute.filter((rt) => rt.hfId === id).map((rt) => rt.slug),
    weightsFor: asWeights.map((rt) => rt.slug),
    configOnlyFor: asConfig.map((rt) => rt.slug),
  };
  // Gating only blocks routes that fetch weights from the Hub. WebLLM routes take quantised MLC
  // builds from the MLC CDN and merely cite the upstream card.
  const hubServed = asWeights.some((rt) =>
    rt.loadedVia !== "mlc-cdn" && rt.loadedVia !== "webllm" && rt.loadedVia !== "mediapipe"
  );

  if (r.missing) f.dead = "checkpoint 404";
  if (r.unauthorized) f.unauthorized = "HTTP 401 — private or non-HF identifier";
  if (r.error) f.error = r.error;
  if (r.disabled) f.disabled = "repo disabled upstream";
  if (r.private) f.private = "repo now private";
  if (r.gated && r.gated !== false) {
    f[hubServed ? "gated" : "gatedInformational"] = hubServed
      ? `gated=${r.gated} — weights are fetched from the Hub by ${
        asWeights.map((x) => x.slug).join(", ")
      }`
      : `gated=${r.gated} — cited only; weights arrive via a CDN build`;
  }

  if (hubServed && Array.isArray(r.onnxFiles)) {
    if (r.onnxFiles.length === 0) {
      f.noOnnx = "no .onnx files in the repo";
    } else {
      for (const rt of asWeights) {
        const paired = rt.callSitePairs?.[id];
        const dtypes = paired
          ? [paired]
          : (rt.workerDtypes.length ? rt.workerDtypes : [rt.catalogueDtype]);
        for (const d of dtypes) {
          const pats = DTYPE_TOKENS[d];
          if (!pats) continue;
          // If the route names a file (model_file_name or an explicit .onnx), its own resolution
          // wins — a filename-convention mismatch is not evidence of breakage.
          const named = rt.declaredModelFile || rt.explicitOnnxFiles.length > 0;
          if (named) continue;
          if (!r.onnxFiles.some((file) => pats.some((p) => p.test(file)))) {
            f.dtypeFileAbsent = {
              slug: rt.slug,
              dtype: d,
              onnxFiles: r.onnxFiles.slice(0, 14),
            };
          }
        }
      }
    }
  }

  for (const rt of perRoute.filter((x) => x.hfId === id)) {
    if (r.task && rt.task && r.task !== rt.task) {
      // `task` records the transformers.js pipeline the demo drives; the card records the author's
      // upstream tag. A recorded equivalence is knowledge, not a finding: it is kept on the route (so
      // reports/model-currency.json still shows the two vocabularies and why they agree) and omitted
      // from the findings list, which then contains only what a human still has to look at. An
      // unrecorded mismatch is reported exactly as before — the map is a whitelist, not a blanket
      // excuse (web-ai-showcase-4hv).
      const pair = classifyTaskPair(rt.task, r.task);
      if (pair.equivalent) {
        rt.vocabularyEquivalent = {
          recorded: rt.task,
          upstream: r.task,
          rationale: pair.rationale,
        };
      } else {
        f.taskDrift = {
          recorded: rt.task,
          upstream: r.task,
          reading: "review — confirm the page's claim matches how it is used",
        };
      }
    }
  }
  const drift = prev[id]?.sha && r.sha && prev[id].sha !== r.sha
    ? {
      from: String(prev[id].sha).slice(0, 10),
      to: String(r.sha).slice(0, 10),
      fromDate: prev[id].lastModified,
      toDate: r.lastModified,
    }
    : null;
  if (drift) f.upstreamMoved = drift;

  const attempted = !r.deferred;
  const ok = attempted && !r.missing && !r.unauthorized && !r.rateLimited && !r.error;
  const verdict = ok
    ? "verified"
    : r.deferred
    ? null
    : r.missing
    ? "missing"
    : r.unauthorized
    ? "unauthorized"
    : r.rateLimited
    ? "rate-limited"
    : "error";
  // Only an attempt is evidence. A deferred repo keeps whatever was known before.
  if (verdict && (ok || !prev[id]?.verifiedAt)) {
    records[id] = {
      outcome: verdict,
      errorMessage: ok ? null : (r.error ?? null),
      sha: r.sha ?? null,
      lastModified: r.lastModified ?? null,
      task: r.task ?? null,
      library: r.library ?? null,
      gated: r.gated ?? null,
      onnxCount: Array.isArray(r.onnxFiles) ? r.onnxFiles.length : null,
      onnxFiles: Array.isArray(r.onnxFiles) ? r.onnxFiles.slice(0, 30) : null,
      checked: new Date().toISOString().slice(0, 10),
      verifiedAt: ok ? new Date().toISOString() : (prev[id]?.verifiedAt ?? null),
      checkedAt: new Date().toISOString(),
    };
  }

  if (r.rateLimited) {
    f.rateLimited = "could not verify this run — HuggingFace rate limit (HTTP 429) after retries";
  }
  if (r.deferred) {
    f.deferred = `not re-checked this run (request budget ${MAX_LIVE}) — cached evidence ${
      prev[id]?.checkedAt ?? "absent"
    }`;
  }
  const kinds = [
    "dead",
    "unauthorized",
    "error",
    "disabled",
    "private",
    "gated",
    "noOnnx",
    "dtypeFileAbsent",
    "taskDrift",
    "rateLimited",
    "deferred",
  ]
    .filter((k) => f[k] !== undefined);
  if (drift) kinds.push("upstreamMoved");
  if (kinds.length === 0 && f.gatedInformational) kinds.push("gatedInformational");
  if (kinds.length) findings.push({ ...f, kinds });
}

// catalogue accuracy — cited id vs requested weights, and declared dtype vs loaded dtype
const accuracy = [], dtypeAudit = [];
const baseName = (s) =>
  s.split("/").pop().replace(/-ONNX$/i, "").replace(/-MLC$/, "").toLowerCase();
for (const rt of perRoute) {
  const targetId = rt.loadedId || rt.hfId;
  const isMatch = rt.weightIds.length === 0 ||
    rt.weightIds.includes(targetId) ||
    (rt.loadedId && rt.weightIds.includes(rt.hfId)) ||
    rt.loadedVia === "mediapipe" ||
    rt.loadedVia === "mlc-cdn" ||
    rt.loadedVia === "webllm";
  if (!isMatch) {
    accuracy.push({
      slug: rt.slug,
      runtime: rt.runtime,
      cited: rt.hfId,
      loadedId: rt.loadedId,
      requested: rt.weightIds,
      relation: rt.weightIds.some((id) =>
          baseName(id).startsWith(baseName(rt.hfId)) || baseName(rt.hfId).startsWith(baseName(id))
        )
        ? "same model — an ONNX/MLC build of the cited checkpoint"
        : "no name relation — verify the page's provenance claim",
    });
  }
  const catTokens = String(rt.catalogueDtype ?? "").split(/[^a-zA-Z0-9_]+/).filter(Boolean);
  const code = rt.workerDtypes;
  if (code.length && catTokens.length && !code.every((c) => catTokens.includes(c))) {
    dtypeAudit.push({
      slug: rt.slug,
      catalogue: rt.catalogueDtype,
      worker: code.join("+"),
      catalogueCoversWorker: false,
      kind: catTokens.length === 1 && code.length === 1
        ? "mismatch"
        : "catalogue-names-one-of-several",
    });
  }
}

const tjs = await transformerPins();
const rateLimited = findings.filter((f) => f.kinds.includes("rateLimited")).length;
const deferredCount = findings.filter((f) => f.kinds.includes("deferred")).length;
const tally = {};
for (const f of findings) for (const k of f.kinds) tally[k] = (tally[k] || 0) + 1;

// Recorded vocabulary equivalences: knowledge that the audit would otherwise have to re-report on
// every sweep. Grouped so the report shows the pairs and the reason, not just their absence.
const equivalenceGroups = new Map();
for (const rt of perRoute) {
  const eq = rt.vocabularyEquivalent;
  if (!eq) continue;
  const key = `${eq.recorded} -> ${eq.upstream}`;
  const entry = equivalenceGroups.get(key) || { count: 0, rationale: eq.rationale };
  entry.count += 1;
  equivalenceGroups.set(key, entry);
}
const equivalences = [...equivalenceGroups.entries()].sort((a, b) =>
  b[1].count - a[1].count || a[0].localeCompare(b[0])
);
const report = {
  generated: new Date().toISOString(),
  scope: {
    cataloguedNonPending: cat.models.length -
      cat.models.filter((m) => m.status === "pending").length,
    builtRoutes: built.length,
    scannedRoutes: targets.length,
    uniqueReposSwept: sweep.length,
    citedIds: cited.size,
    weightIds: weightIds.size,
    configOnlyIds: configIds.size,
    rateLimited,
    deferred: deferredCount,
    recheckedThisRun: liveFetches,
    reusedFromCache: cachedCount,
    verified: sweep.length - rateLimited - deferredCount,
    note:
      "Refining lower bound over the currently catalogued built routes — not a completeness claim.",
  },
  transformers: tjs,
  tally,
  findings,
  dtypeAudit,
  catalogueAccuracy: accuracy,
  routes: perRoute,
  mlcRoutes,
};
await mkdir(ROOT + "reports", { recursive: true });
await writeFile(REPORT_JSON, JSON.stringify(report, null, 2) + "\n");
await writeFile(
  SNAPSHOT,
  JSON.stringify(
    {
      generated: report.generated,
      routes: { ...(snapshot.routes || {}), ...routeRecords },
      models: { ...prev, ...records },
    },
    null,
    2,
  ) + "\n",
);

const md = [
  `# Model + runtime currency audit`,
  ``,
  `Generated ${report.generated} by \`scripts/audit-model-currency.mjs\`.`,
  ``,
  `- Built routes: **${built.length}** · scanned: **${targets.length}** · unique HF repos health-checked: **${sweep.length}**`,
  `  (${cited.size} cited · ${weightIds.size} weight-serving · ${configIds.size} config/tokenizer-only)`,
  `- transformers.js shared pin: **${tjs.shared}** · latest published: **${tjs.latest}**${
    tjs.recentStable.length ? ` (recent stable: ${tjs.recentStable.join(", ")})` : ""
  }`,
  `- Local version overrides: ${
    Object.entries(tjs.localOverrides).filter(([v]) => v !== tjs.shared).map(([v, s]) =>
      `\`${v}\` on ${s.length} route(s)`
    ).join(", ") || "none"
  }`,
  `- Checkpoint/pin findings: **${findings.length}**`,
  ...(equivalences.length
    ? [
      ``,
      `### Recorded vocabulary equivalences (${
        equivalences.reduce((n, [, e]) => n + e.count, 0)
      } routes)`,
      ``,
      "The transformers.js task a demo drives and the Hub `pipeline_tag` on the card are two" +
      " vocabularies for the same work. These pairs are recorded in `scripts/model-task-vocabulary.mjs`" +
      " as equivalent, with the reason, so they are reported as neither drift nor a defect — and an" +
      " unrecorded mismatch is still reported:",
      ``,
      ...equivalences.map(([pair, e]) => `- \`${pair}\` × ${e.count} — ${e.rationale}`),
    ]
    : []),
  ``,
  `## Findings by kind`,
  ``,
  ...(Object.keys(tally).length
    ? Object.entries(tally).sort((a, b) => b[1] - a[1]).map(([k, n]) => `- ${k}: ${n}`)
    : ["- none"]),
  ``,
  `## Findings`,
  ``,
  ...(findings.length
    ? findings.map((f) =>
      `- \`${f.hfId}\` — ${JSON.stringify(Object.fromEntries(f.kinds.map((k) => [k, f[k]])))}`
    )
    : ["- none"]),
  ``,
  `## Catalogue dtype vs worker dtype (${dtypeAudit.length})`,
  ``,
  ...(dtypeAudit.length
    ? dtypeAudit.map((d) =>
      `- \`${d.slug}\`: catalogue \`${d.catalogue}\`, worker \`${d.worker}\` — ${d.kind}`
    )
    : ["- none"]),
  ``,
  `## Catalogue accuracy — cited \`hfId\` vs requested weights (${accuracy.length})`,
  ``,
  ...(accuracy.length
    ? accuracy.map((a) =>
      `- \`${a.slug}\` (${a.runtime}): cites \`${a.cited}\`, requests ${
        a.requested.map((x) => `\`${x}\``).join(", ")
      } — ${a.relation}`
    )
    : ["- every scanned route requests the repo it cites"]),
  ``,
  `## Routes (runtime · requested weights)`,
  ``,
  ...perRoute.map((rt) =>
    `- \`${rt.slug}\` (${rt.runtime}, ${rt.catalogueDtype ?? "no dtype"}): ` +
    (rt.weightIds.length
      ? rt.weightIds.map((x) => `\`${x}\``).join(", ")
      : "no explicit model id in source") +
    (rt.configIds.length ? ` · config-only: ${rt.configIds.map((x) => `\`${x}\``).join(", ")}` : "")
  ),
  ``,
].join("\n");
  await writeFile(REPORT_MD, md);
  console.error(`Wrote ${REPORT_JSON}, ${REPORT_MD}, refreshed ${SNAPSHOT}`);
  console.log(JSON.stringify(
    {
      scope: report.scope,
      tally,
      dtypeAudit: dtypeAudit.length,
      catalogueAccuracy: accuracy.length,
      transformers: {
        shared: tjs.shared,
        latest: tjs.latest,
        overrides: Object.keys(tjs.localOverrides),
      },
    },
    null,
    2,
  ));
}

const isMain = typeof process !== "undefined" && process.argv?.[1]
  ? realpathSync(resolve(process.argv[1])) === realpathSync(fileURLToPath(import.meta.url))
  : Boolean(import.meta.main);
if (isMain) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}

