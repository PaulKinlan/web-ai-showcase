#!/usr/bin/env node
// questions → goals. Collects every critique's `followUpGoals` (models/<slug>/_questions.json) into
// the repo-level goals.json backlog the routine consumes to pick the next ADDITIVE demo or targeted
// in-place fix — never to replace a stable published page.
//
// Merge-safe: existing goal `status` (open/in-progress/done) is preserved across regenerations; new
// goals are appended; a goal whose critique dropped it stays (marked so) rather than vanishing.
//
// Usage:
//   node scripts/goals.mjs            # rebuild goals.json from all critiques
//   node scripts/goals.mjs --print    # print the open backlog, don't write

import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { repoRoot } from "./conformance-lib.mjs";

const DEFAULT_NOW = "2026-07-19T00:00:00Z";
const VALID_PRIORITIES = new Set(["low", "medium", "high"]);

/** Compute a stable goal id from a demo slug and normalized goal text. */
export function goalId(demo, goal) {
  if (typeof demo !== "string" || !demo) {
    throw new TypeError("goalId requires a non-empty demo string");
  }
  if (typeof goal !== "string" || !goal) {
    throw new TypeError("goalId requires a non-empty goal string");
  }
  return demo + "-" + createHash("sha256").update(goal).digest("hex").slice(0, 8);
}

/**
 * Normalize one `followUpGoals` entry into `{ goal, kind, priority }`.
 * Returns `null` for malformed entries without a non-empty `goal` string.
 */
export function normalizeFollowUpGoal(entry) {
  if (typeof entry === "string") {
    const goal = entry.trim();
    if (!goal) return null;
    return { goal, kind: "targeted-fix", priority: "medium" };
  }
  if (!entry || typeof entry !== "object" || Array.isArray(entry)) return null;
  if (typeof entry.goal !== "string") return null;
  const goal = entry.goal.trim();
  if (!goal) return null;
  const kind = typeof entry.kind === "string" && entry.kind.trim()
    ? entry.kind.trim()
    : "targeted-fix";
  const priority = VALID_PRIORITIES.has(entry.priority) ? entry.priority : "medium";
  return { goal, kind, priority };
}

/** Collect normalized follow-up goals from `models/<slug>/_questions.json` under `root`. */
export function collectFromCritiques(root = repoRoot, { warn = console.warn } = {}) {
  const modelsDir = join(root, "models");
  if (!existsSync(modelsDir)) return [];

  const dirs = readdirSync(modelsDir, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => entry.name)
    .sort();

  const goals = [];
  for (const dir of dirs) {
    const qp = join(modelsDir, dir, "_questions.json");
    if (!existsSync(qp)) continue;
    let c;
    try {
      c = JSON.parse(readFileSync(qp, "utf8"));
    } catch (e) {
      warn?.(`[goals] skipping malformed ${dir}/_questions.json (${e.message})`);
      continue;
    }
    if (!c || typeof c !== "object" || Array.isArray(c)) continue;
    if (c.followUpGoals === undefined) continue;
    if (!Array.isArray(c.followUpGoals)) {
      warn?.(`[goals] ${dir}/_questions.json: followUpGoals is not an array; skipping`);
      continue;
    }
    const demo = typeof c.id === "string" && c.id.trim() ? c.id.trim() : dir;
    for (let i = 0; i < c.followUpGoals.length; i++) {
      const raw = c.followUpGoals[i];
      if (typeof raw === "string") {
        warn?.(
          `[goals] ${dir}/_questions.json: followUpGoals[${i}] is a plain string; ` +
            "normalizing defensively (check-conformance enforces object schema)",
        );
      }
      const norm = normalizeFollowUpGoal(raw);
      if (!norm) {
        warn?.(`[goals] ${dir}/_questions.json: skipping invalid followUpGoals[${i}]`);
        continue;
      }
      goals.push({
        id: goalId(demo, norm.goal),
        demo,
        goal: norm.goal,
        kind: norm.kind,
        priority: norm.priority,
        status: "open",
        source: `critique rev ${c.revision ?? 1}`,
      });
    }
  }
  return goals;
}

/** Build the merged, deterministically sorted `goals.json` document without writing disk. */
export function buildGoalsDoc({
  root = repoRoot,
  now = process.env.CONFORMANCE_GENERATED_AT || DEFAULT_NOW,
  warn = console.warn,
} = {}) {
  const goalsPath = join(root, "goals.json");
  let existing = [];
  if (existsSync(goalsPath)) {
    const parsed = JSON.parse(readFileSync(goalsPath, "utf8"));
    existing = Array.isArray(parsed?.goals) ? parsed.goals : [];
  }
  const prevStatus = new Map(
    existing
      .filter((g) => g && typeof g.id === "string" && typeof g.status === "string")
      .map((g) => [g.id, g.status]),
  );
  const collected = collectFromCritiques(root, { warn });
  const byId = new Map();
  // Preserve prior status on rebuild; new goals default to open.
  for (const g of collected) {
    if (prevStatus.has(g.id)) g.status = prevStatus.get(g.id);
    byId.set(g.id, g);
  }
  // Keep any prior goal whose critique no longer emits it (don't silently lose backlog items).
  for (const g of existing) {
    if (g && typeof g.id === "string" && !byId.has(g.id)) byId.set(g.id, g);
  }
  const goals = [...byId.values()].sort((a, b) =>
    a.demo < b.demo ? -1 : a.demo > b.demo ? 1 : a.id < b.id ? -1 : a.id > b.id ? 1 : 0
  );
  return {
    doc: { schemaVersion: 1, generatedAt: now, goals },
    collectedCount: collected.length,
  };
}

/** CLI entrypoint: rebuild `goals.json` or `--print` the open backlog. */
export function main(argv = process.argv.slice(2), options = {}) {
  const root = options.root || repoRoot;
  const goalsPath = join(root, "goals.json");
  const { doc, collectedCount } = buildGoalsDoc({ ...options, root });

  if (argv.includes("--print")) {
    const open = doc.goals.filter((g) => g.status === "open");
    console.log(`goals: ${doc.goals.length} total · ${open.length} open`);
    for (const g of open) console.log(`  [${g.kind}/${g.priority}] ${g.demo}: ${g.goal}`);
    return doc;
  }
  writeFileSync(goalsPath, JSON.stringify(doc, null, 2) + "\n");
  const open = doc.goals.filter((g) => g.status === "open").length;
  console.log(
    `goals.json: ${doc.goals.length} goals (${open} open) from ${collectedCount} critique follow-ups.`,
  );
  return doc;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === realpathSync(process.argv[1])) {
  main();
}
