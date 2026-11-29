// Unit + repo-invariant tests for scripts/goals.mjs and validateCritique followUpGoals enforcement.
// Run: node --test test/goals.test.mjs

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { validateCritique } from "../scripts/conformance-lib.mjs";
import {
  buildGoalsDoc,
  collectFromCritiques,
  goalId,
  main,
  normalizeFollowUpGoal,
} from "../scripts/goals.mjs";

const ROOT = fileURLToPath(new URL("../", import.meta.url));

function makeCritique(overrides = {}) {
  return {
    schemaVersion: 1,
    id: "fixture-demo",
    revision: 1,
    frontend: true,
    rubric: [
      {
        dimension: "real-inference",
        score: 5,
        severity: "info",
        evidence: "Verified real inference in headless Chrome.",
      },
    ],
    guidanceConsulted: [
      {
        id: "accessibility",
        query: "accessible live region",
        recommendation: "Use role=status aria-live=polite.",
        appliedOrException: "applied",
      },
    ],
    followUpGoals: [
      {
        goal: "Add a practical batch mode.",
        kind: "additive-demo",
        priority: "medium",
      },
    ],
    ...overrides,
  };
}

test("validateCritique accepts valid structured followUpGoals objects", () => {
  const errs = validateCritique(
    makeCritique({
      followUpGoals: [
        { goal: "Add a practical ladder page.", kind: "additive-demo", priority: "low" },
        { goal: "Raise tap targets on mobile.", kind: "targeted-fix", priority: "high" },
        { goal: "Legacy object omitting kind/priority." },
      ],
    }),
  );
  assert.deepEqual(errs, []);
});

test("validateCritique rejects plain-string and non-object followUpGoals entries", () => {
  const stringErrs = validateCritique(
    makeCritique({
      followUpGoals: ["Plain string goal should fail validation."],
    }),
  );
  assert.ok(
    stringErrs.some((e) => /followUpGoals\[0\] must be an object/.test(e)),
    stringErrs.join("; "),
  );

  const mixedErrs = validateCritique(
    makeCritique({
      followUpGoals: [
        { goal: "Valid object first.", kind: "targeted-fix", priority: "low" },
        "Plain string second.",
        null,
        42,
        ["nested"],
      ],
    }),
  );
  assert.equal(mixedErrs.length, 4, mixedErrs.join("; "));
  assert.match(mixedErrs[0], /followUpGoals\[1\]/);
  assert.match(mixedErrs[1], /followUpGoals\[2\]/);
  assert.match(mixedErrs[2], /followUpGoals\[3\]/);
  assert.match(mixedErrs[3], /followUpGoals\[4\]/);
});

test("validateCritique rejects malformed followUpGoals fields and non-object critiques", () => {
  assert.deepEqual(validateCritique(null), ["critique must be an object"]);
  assert.deepEqual(validateCritique([]), ["critique must be an object"]);

  const badFields = validateCritique(
    makeCritique({
      followUpGoals: [
        {},
        { goal: "   ", kind: "targeted-fix", priority: "low" },
        { goal: "Valid text", kind: "", priority: "urgent" },
        { goal: "Valid text", kind: 123, priority: "medium" },
      ],
    }),
  );
  assert.ok(badFields.some((e) => /followUpGoals\[0\]\.goal/.test(e)));
  assert.ok(badFields.some((e) => /followUpGoals\[1\]\.goal/.test(e)));
  assert.ok(badFields.some((e) => /followUpGoals\[2\]\.kind/.test(e)));
  assert.ok(badFields.some((e) => /followUpGoals\[2\]\.priority/.test(e)));
  assert.ok(badFields.some((e) => /followUpGoals\[3\]\.kind/.test(e)));
});

test("goalId and normalizeFollowUpGoal handle valid, legacy-string, and invalid inputs", () => {
  const id = goalId("demo-a", "Test goal");
  assert.match(id, /^demo-a-[0-9a-f]{8}$/);
  assert.equal(goalId("demo-a", "Test goal"), id);
  assert.throws(() => goalId("", "Test goal"), TypeError);
  assert.throws(() => goalId("demo-a", ""), TypeError);

  assert.deepEqual(
    normalizeFollowUpGoal({ goal: "  Ship batch mode  ", kind: "additive-demo", priority: "high" }),
    { goal: "Ship batch mode", kind: "additive-demo", priority: "high" },
  );
  assert.deepEqual(normalizeFollowUpGoal({ goal: "Minimal object" }), {
    goal: "Minimal object",
    kind: "targeted-fix",
    priority: "medium",
  });
  assert.deepEqual(normalizeFollowUpGoal("  Legacy plain-string goal  "), {
    goal: "Legacy plain-string goal",
    kind: "targeted-fix",
    priority: "medium",
  });
  for (const bad of ["", "   ", null, undefined, 42, [], {}, { goal: "  " }]) {
    assert.equal(normalizeFollowUpGoal(bad), null, `expected null for ${JSON.stringify(bad)}`);
  }
});

test("collectFromCritiques and buildGoalsDoc survive string/malformed entries and preserve statuses", () => {
  const tmp = mkdtempSync(join(tmpdir(), "webai-goals-test-"));
  try {
    mkdirSync(join(tmp, "models", "alpha"), { recursive: true });
    mkdirSync(join(tmp, "models", "beta"), { recursive: true });
    mkdirSync(join(tmp, "models", "broken-json"), { recursive: true });

    writeFileSync(
      join(tmp, "models", "alpha", "_questions.json"),
      JSON.stringify({
        schemaVersion: 1,
        id: "alpha",
        revision: 3,
        followUpGoals: [
          "Legacy plain string without crashing",
          { goal: "Add wild rung", kind: "additive-demo", priority: "low" },
          null,
          { goal: "" },
        ],
      }),
    );
    writeFileSync(
      join(tmp, "models", "beta", "_questions.json"),
      JSON.stringify({
        schemaVersion: 1,
        id: "beta",
        revision: 1,
        followUpGoals: { not: "an-array" },
      }),
    );
    writeFileSync(join(tmp, "models", "broken-json", "_questions.json"), "{not-valid-json");

    const preservedId = goalId("alpha", "Legacy plain string without crashing");
    const historicalGoal = {
      id: "alpha-00000000",
      demo: "alpha",
      goal: "Historical goal dropped from critique",
      kind: "targeted-fix",
      priority: "low",
      status: "in-progress",
      source: "critique rev 1",
    };
    writeFileSync(
      join(tmp, "goals.json"),
      JSON.stringify({
        schemaVersion: 1,
        generatedAt: "2026-07-19T00:00:00Z",
        goals: [
          {
            id: preservedId,
            demo: "alpha",
            goal: "Legacy plain string without crashing",
            kind: "targeted-fix",
            priority: "medium",
            status: "done",
            source: "critique rev 2",
          },
          historicalGoal,
        ],
      }),
    );

    const warnings = [];
    const collected = collectFromCritiques(tmp, { warn: (m) => warnings.push(m) });
    assert.equal(collected.length, 2);
    assert.ok(warnings.some((w) => /plain string/.test(w)));
    assert.ok(warnings.some((w) => /skipping invalid/.test(w)));
    assert.ok(warnings.some((w) => /not an array/.test(w)));
    assert.ok(warnings.some((w) => /skipping malformed/.test(w)));

    const { doc, collectedCount } = buildGoalsDoc({
      root: tmp,
      now: "2026-11-29T00:00:00Z",
      warn: () => {},
    });
    assert.equal(collectedCount, 2);
    assert.equal(doc.generatedAt, "2026-11-29T00:00:00Z");
    assert.equal(doc.goals.length, 3);
    assert.equal(doc.goals.find((g) => g.id === preservedId)?.status, "done");
    assert.equal(doc.goals.find((g) => g.id === historicalGoal.id)?.status, "in-progress");
    assert.equal(
      doc.goals.find((g) => g.goal === "Add wild rung")?.kind,
      "additive-demo",
    );

    // --print leaves existing goals.json untouched; default write updates it cleanly.
    const beforePrint = readFileSync(join(tmp, "goals.json"), "utf8");
    main(["--print"], { root: tmp, now: "2026-11-29T00:00:00Z", warn: () => {} });
    assert.equal(readFileSync(join(tmp, "goals.json"), "utf8"), beforePrint);

    main([], { root: tmp, now: "2026-11-29T00:00:00Z", warn: () => {} });
    const written = JSON.parse(readFileSync(join(tmp, "goals.json"), "utf8"));
    assert.deepEqual(written, doc);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("every repo _questions.json passes validateCritique with object-only followUpGoals", () => {
  const modelsDir = join(ROOT, "models");
  const critiqueSchema = JSON.parse(
    readFileSync(join(ROOT, "schemas", "critique.schema.json"), "utf8"),
  );
  const schemaKinds = new Set(critiqueSchema.properties.followUpGoals.items.properties.kind.enum);
  const schemaPriorities = new Set(
    critiqueSchema.properties.followUpGoals.items.properties.priority.enum,
  );
  assert.deepEqual([...schemaKinds].sort(), ["additive-demo", "targeted-fix"]);
  assert.deepEqual([...schemaPriorities].sort(), ["high", "low", "medium"]);

  let fileCount = 0;
  let goalCount = 0;
  for (const entry of readdirSync(modelsDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const qp = join(modelsDir, entry.name, "_questions.json");
    let raw;
    try {
      raw = readFileSync(qp, "utf8");
    } catch {
      continue;
    }
    fileCount++;
    const critique = JSON.parse(raw);
    assert.deepEqual(
      validateCritique(critique),
      [],
      `${entry.name}/_questions.json failed validateCritique`,
    );
    for (const g of critique.followUpGoals) {
      assert.equal(typeof g, "object", `${entry.name}: followUpGoals entry must be an object`);
      assert.notEqual(g, null, `${entry.name}: followUpGoals entry must not be null`);
      assert.equal(
        Array.isArray(g),
        false,
        `${entry.name}: followUpGoals entry must not be an array`,
      );
      assert.equal(typeof g.goal, "string", `${entry.name}: goal must be a string`);
      assert.ok(g.goal.trim().length > 0, `${entry.name}: goal must be non-empty`);
      goalCount++;
    }
  }
  assert.ok(fileCount >= 483, `expected >=483 _questions.json files, saw ${fileCount}`);
  assert.ok(goalCount >= 826, `expected >=826 followUpGoals, saw ${goalCount}`);
});

test("goals.json is valid against schemas/goals.schema.json and stays in sync with scripts/goals.mjs", () => {
  const schema = JSON.parse(readFileSync(join(ROOT, "schemas", "goals.schema.json"), "utf8"));
  const goalsDoc = JSON.parse(readFileSync(join(ROOT, "goals.json"), "utf8"));

  assert.equal(goalsDoc.schemaVersion, schema.properties.schemaVersion.const);
  assert.equal(typeof goalsDoc.generatedAt, "string");
  assert.ok(Array.isArray(goalsDoc.goals));

  const validPriorities = new Set(schema.properties.goals.items.properties.priority.enum);
  const validStatuses = new Set(schema.properties.goals.items.properties.status.enum);
  for (const g of goalsDoc.goals) {
    assert.equal(typeof g.id, "string");
    assert.equal(typeof g.demo, "string");
    assert.equal(typeof g.goal, "string");
    assert.equal(typeof g.kind, "string");
    assert.ok(validPriorities.has(g.priority), `bad priority on ${g.id}: ${g.priority}`);
    assert.ok(validStatuses.has(g.status), `bad status on ${g.id}: ${g.status}`);
  }

  const warnings = [];
  const { doc, collectedCount } = buildGoalsDoc({
    root: ROOT,
    now: goalsDoc.generatedAt,
    warn: (m) => warnings.push(m),
  });
  assert.deepEqual(
    warnings,
    [],
    `unexpected warnings collecting repo critiques: ${warnings.join("; ")}`,
  );
  assert.ok(collectedCount >= 826);
  assert.deepEqual(goalsDoc, doc);

  const cli = spawnSync("node", ["scripts/goals.mjs", "--print"], {
    cwd: ROOT,
    encoding: "utf8",
  });
  assert.equal(cli.status, 0, cli.stderr);
  assert.match(cli.stdout, /^goals: \d+ total · \d+ open/m);
});
