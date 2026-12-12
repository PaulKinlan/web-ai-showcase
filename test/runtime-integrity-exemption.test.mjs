// Fast unit guards for the derived-inventory exemption in the currency gate.
//
// Heavy multi-run mutation proofs (20 full repo-wide `audit-model-currency.mjs --check` subprocess
// runs over an isolated `git archive` copy) live in
// test-adversarial/runtime-integrity-exemption-adversarial.test.mjs and are executed by
// `npm run test:adversarial` and the scheduled CI job in .github/workflows/gate.yml so per-commit
// `npm test` stays fast (<60s) with zero loss of mutation coverage.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const readRepo = (rel) => readFileSync(join(ROOT, rel), "utf8");

test("derivedInventory allowlist pins the exact immutable 3-file generated set and valid metadata", () => {
  const allowlist = JSON.parse(readRepo("scripts/runtime-pin-allowlist.json"));
  const di = allowlist.derivedInventory;
  assert.ok(di && typeof di === "object", "derivedInventory block must exist");
  assert.deepEqual(
    [...di.files].sort(),
    ["runtime-integrity.json", "scripts/runtime-integrity.mjs", "sw.js"],
    "derivedInventory.files must contain EXACTLY the 3 generated-inventory files",
  );
  assert.ok(typeof di.reason === "string" && di.reason.trim().length > 10);
  assert.match(String(di.reviewedOn), /^\d{4}-\d{2}-\d{2}$/);
  assert.ok(Array.isArray(di.gatedBy) && di.gatedBy.length > 0);
  assert.ok(Array.isArray(di.measuredVersions?.["@huggingface/transformers"]));
  assert.ok(Array.isArray(di.measuredVersions?.["onnxruntime-web"]));
  for (const [lib, versions] of Object.entries(di.measuredVersions)) {
    assert.ok(versions.length > 0, `measuredVersions["${lib}"] must be non-empty`);
    for (const v of versions) {
      assert.match(v, /^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?$/, `invalid measured token ${lib}@${v}`);
      assert.equal(v.endsWith("."), false, `measured token ${lib}@${v} must never end with a trailing dot`);
    }
  }
});

test("sw.js has exactly one strictly ordered runtime-integrity marker pair and zero pins outside it", () => {
  const lines = readRepo("sw.js").split("\n");
  const starts = lines.map((l, i) => (l.includes(">>> runtime-integrity (generated") ? i : -1)).filter((i) => i >= 0);
  const ends = lines.map((l, i) => (l.includes("<<< runtime-integrity") ? i : -1)).filter((i) => i >= 0);
  assert.equal(starts.length, 1, `expected exactly 1 opening marker in sw.js, found ${starts.length}`);
  assert.equal(ends.length, 1, `expected exactly 1 closing marker in sw.js, found ${ends.length}`);
  assert.ok(starts[0] < ends[0], "opening runtime-integrity marker must precede closing marker");

  const pinRe = /(?:@huggingface\/transformers|onnxruntime-web)@[0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`]*/g;
  assert.equal(pinRe.test(lines[starts[0]]), false, "opening marker line must not carry a runtime pin");
  pinRe.lastIndex = 0;
  assert.equal(pinRe.test(lines[ends[0]]), false, "closing marker line must not carry a runtime pin");

  const outside = [...lines.slice(0, starts[0]), ...lines.slice(ends[0] + 1)].join("\n");
  pinRe.lastIndex = 0;
  assert.deepEqual(
    [...outside.matchAll(pinRe)].map((m) => m[0]),
    [],
    "sw.js must not contain runtime version pins outside its generated integrity block",
  );
});

test("every runtime pin in runtime-integrity.json and sw.js generated block is in measuredVersions with zero trailing-dot anomalies", () => {
  const allowlist = JSON.parse(readRepo("scripts/runtime-pin-allowlist.json"));
  const measuredTjs = new Set(allowlist.derivedInventory.measuredVersions["@huggingface/transformers"]);
  const measuredOrt = new Set(allowlist.derivedInventory.measuredVersions["onnxruntime-web"]);
  const manifest = JSON.parse(readRepo("runtime-integrity.json"));

  const tjsRe = /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`]*)/g;
  const ortRe = /onnxruntime-web@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`]*)/g;

  const checkText = (label, text) => {
    for (const m of text.matchAll(tjsRe)) {
      assert.ok(measuredTjs.has(m[1]), `${label} references unmeasured @huggingface/transformers@${m[1]}`);
    }
    for (const m of text.matchAll(ortRe)) {
      assert.ok(measuredOrt.has(m[1]), `${label} references unmeasured onnxruntime-web@${m[1]}`);
    }
  };

  for (const url of Object.keys(manifest.urls)) {
    checkText("runtime-integrity.json", url);
  }
  const swLines = readRepo("sw.js").split("\n");
  const start = swLines.findIndex((l) => l.includes(">>> runtime-integrity (generated"));
  const end = swLines.findIndex((l) => l.includes("<<< runtime-integrity"));
  checkText("sw.js generated block", swLines.slice(start + 1, end).join("\n"));
});

test("audit-model-currency.mjs keeps fail-closed exemption guards (exact file set, ordered markers, version-scoped)", () => {
  const src = readRepo("scripts/audit-model-currency.mjs");
  assert.match(src, /const EXEMPTABLE = \["sw\.js", "runtime-integrity\.json", "scripts\/runtime-integrity\.mjs"\];/);
  assert.match(src, /derivedInventory\.files must be EXACTLY/);
  assert.match(src, /must be a single ORDERED pair/);
  assert.match(src, /Array\.isArray\(allowed\) && allowed\.includes\(version\)/);
});

test("adversarial exemption mutation suite is preserved and wired into package.json and CI", () => {
  const advRel = "test-adversarial/runtime-integrity-exemption-adversarial.test.mjs";
  assert.equal(existsSync(join(ROOT, advRel)), true, `missing ${advRel}`);
  const advSrc = readRepo(advRel);
  const testCount = (advSrc.match(/\btest\(/g) || []).length;
  assert.ok(testCount >= 16, `expected adversarial exemption suite to keep all mutation proofs (found ${testCount} test() calls)`);
  assert.match(advSrc, /DERIVED_TRAILING_DOT_CASES/);

  const pkg = JSON.parse(readRepo("package.json"));
  assert.ok(
    String(pkg.scripts?.["test:adversarial"] || "").includes(advRel),
    "package.json test:adversarial must invoke the adversarial exemption suite",
  );
  const gateYml = readRepo(".github/workflows/gate.yml");
  assert.ok(
    gateYml.includes(advRel),
    ".github/workflows/gate.yml adversarial job must invoke the adversarial exemption suite",
  );
});
