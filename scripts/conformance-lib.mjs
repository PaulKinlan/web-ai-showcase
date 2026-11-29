#!/usr/bin/env node
// Shared library for the web-ai-showcase critique + immutable-conformance + goal lifecycle.
//
// This is a WEB-AI-domain analog of chrome-platform-showcase's conformance/critique system — NOT a
// copy of its Chrome-platform assertions. Assertions here describe what a *browser-runnable model
// demo* must hold: real local inference, expected I/O shape + semantic sanity, runtime/backend/
// model-id/quantisation honesty, auto-init-on-cached behaviour, honest download/error/offline states,
// every visible control, no fake output, accessibility, a mobile+desktop matrix, and that the
// frontend consulted modern-web-guidance.
//
// Suites are DERIVED from real models.json metadata + per-task templates (genuine, not fake), and are
// IMMUTABLE once committed: you fix the demo, never weaken the assertion. scripts/check-conformance.mjs
// recomputes each suiteHash and diffs against origin/main to detect weakening/removal without a
// migration record.

import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

export const SCHEMA_VERSION = 1;
export const CRITIQUE_SCHEMA_VERSION = 1;

const repoRoot = fileURLToPath(new URL("..", import.meta.url));

// ── Catalogue helpers ───────────────────────────────────────────────────────

export function loadCatalogue() {
  const raw = JSON.parse(readFileSync(`${repoRoot}models.json`, "utf8"));
  return Array.isArray(raw) ? raw : (raw?.models ?? []);
}

export function builtModels(catalogue = loadCatalogue()) {
  return catalogue.filter((m) => m.status === "built");
}

export function modelDir(slug) {
  return `${repoRoot}models/${slug}/`;
}

// Concatenate the model page HTML + its colocated JS (the demo's real source) for static assertions.
export function modelSource(slug) {
  const dir = modelDir(slug);
  const html = existsSync(`${dir}index.html`) ? readFileSync(`${dir}index.html`, "utf8") : "";
  let js = "";
  if (existsSync(dir)) {
    for (const f of readdirSync(dir)) {
      if (f.endsWith(".js")) js += "\n" + readFileSync(`${dir}${f}`, "utf8");
    }
  }
  return { html, js, all: html + "\n" + js };
}

const isMediaPipe = (m) => typeof m.hfId === "string" && m.hfId.startsWith("mediapipe/");

// ── Hashing / normalization (immutability) ───────────────────────────────────

// Canonical, order-independent representation of a single assertion. Only the fields that define the
// CONTRACT are hashed — a cosmetic re-order never changes the hash, but weakening `describe`/`test`/
// `kind`/`deviceClass`/`category` does.
export function normalizeAssertion(a) {
  return {
    id: a.id,
    category: a.category,
    describe: a.describe,
    kind: a.kind,
    deviceClass: a.deviceClass,
    test: a.test ?? null,
    expect: a.expect ?? null,
  };
}

export function computeSuiteHash(assertions) {
  const norm = assertions
    .map(normalizeAssertion)
    .sort((x, y) => (x.id < y.id ? -1 : x.id > y.id ? 1 : 0));
  return "sha256:" + createHash("sha256").update(JSON.stringify(norm)).digest("hex");
}

// ── Per-task I/O templates (expected output shape + semantic sanity) ─────────
// Each entry describes what a correct run of that task must produce, in reviewer-checkable terms.
// These become the `io-shape` (manual-evidenced) assertion's `describe`, so semantic sanity is judged
// against the REAL model output, never faked.
const IO_SHAPE = {
  "image-text-to-text":
    "produces coherent generated text that actually references the given image + prompt (VLM), streamed token-by-token",
  "automatic-speech-recognition": "produces a transcript string whose words match the spoken audio",
  "text-to-speech": "produces playable audio whose speech matches the input text",
  "text-to-audio": "produces playable audio that corresponds to the text/description prompt",
  "text-generation": "streams coherent continuation/answer tokens conditioned on the prompt",
  "text2text-generation": "produces a transformed text output appropriate to the instruction",
  "summarization": "produces a shorter text that faithfully summarises the input",
  "translation": "produces text in the target language that preserves the source meaning",
  "fill-mask": "produces ranked token candidates for the masked position with probabilities",
  "feature-extraction": "produces a fixed-length embedding vector (numeric array) for the input",
  "image-feature-extraction": "produces a fixed-length image embedding vector (numeric array)",
  "sentence-similarity": "produces similarity scores between the query and candidate sentences",
  "text-classification":
    "produces labelled class scores that sum sensibly and match the input tone",
  "token-classification":
    "produces per-token labels/spans (e.g. entities) aligned to the input text",
  "question-answering": "produces an answer span drawn from the supplied context",
  "zero-shot-classification": "produces scores across the supplied candidate labels",
  "zero-shot-image-classification":
    "produces scores across the supplied candidate labels for the image",
  "zero-shot-audio-classification":
    "produces scores across the supplied candidate labels for the audio",
  "zero-shot-object-detection": "produces boxes+labels+scores for the supplied candidate labels",
  "object-detection":
    "produces bounding boxes with class labels and confidence scores drawn on the image",
  "image-segmentation": "produces per-pixel masks/regions overlaid on the image",
  "mask-generation": "produces segmentation masks for the prompted point/box on the image",
  "depth-estimation": "produces a per-pixel depth map visualised over the image",
  "image-classification": "produces ranked class labels with probabilities for the image",
  "image-to-text": "produces a caption/description that matches the image content",
  "image-to-image": "produces a transformed output image (e.g. upscaled/cleaned) from the input",
  "document-question-answering": "produces an answer grounded in the document image + question",
  "audio-classification": "produces ranked audio class labels with probabilities",
  "pitch-estimation":
    "produces a per-frame fundamental-frequency (f0) curve in Hz over time with voicing confidence, tracking the pitch of the input audio (and the nearest musical note)",
  "face-landmark-detection": "produces face landmark points overlaid live on the video/image",
  "hand-landmark-detection": "produces hand landmark points overlaid live on the video/image",
  "pose-landmark-detection": "produces body pose landmark points overlaid live on the video/image",
  "keypoint-detection":
    "produces per-person body keypoints (e.g. 17 COCO joints) with confidences, drawn as a skeleton on the image",
  "gesture-recognition": "produces recognised gesture labels with scores from the live video",
  "face-detection": "produces face bounding boxes overlaid on the video/image",
  "any-to-any":
    "produces the modality-appropriate output for the selected sub-task, grounded in the input",
};

function ioShapeText(model) {
  return IO_SHAPE[model.task] ||
    `produces the expected ${model.task} output, semantically consistent with the input`;
}

// ── Assertion builders ───────────────────────────────────────────────────────
// Every assertion carries a stable id, a domain `category`, a human `describe` (the contract), a
// `kind` the runner understands, and a `deviceClass`. `test` semantics depend on kind:
//   console-clean  — page loads with no uncaught error / console.error         (auto, in-page)
//   dom            — { selector, min } querySelectorAll(selector).length >= min (auto, in-page)
//   page-text      — substring must appear in the rendered document text/HTML   (auto, in-page)
//   script         — JS expression evaluated in the page, coerced to boolean    (auto, in-page)
//   source         — { file?, pattern, mode } static check over the demo source (auto, on-disk)
//   capability     — { probe } real capability probe; genuinely-unavailable ⇒ blocked, never a pass
//   responsive     — { assert } viewport-scoped layout check (mobile/desktop)   (auto, in-page)
//   manual-evidenced — screenshot captured; an agent Reads it and records a verdict + evidence
const A = (id, category, describe, kind, deviceClass, test = null, expect = null) => ({
  id,
  category,
  describe,
  kind,
  deviceClass,
  ...(test !== null ? { test } : {}),
  ...(expect !== null ? { expect } : {}),
});

// Derive the immutable assertion array for one built model from its real metadata + task template.
export function deriveAssertions(model) {
  const mp = isMediaPipe(model);
  const out = [];

  // ── real-local-inference correctness ──
  out.push(A(
    "loads-clean",
    "real-inference",
    "The model page loads and initialises its control UI with no uncaught errors on the page or console.",
    "console-clean",
    "both",
  ));
  out.push(A(
    "calls-real-inference",
    "real-inference",
    "The demo source calls a REAL in-browser inference path (transformers.js pipeline / WebLLM engine / MediaPipe Tasks) — never a canned result.",
    "source",
    "both",
    {
      pattern:
        "pipeline\\(|createModelLoader|CreateMLCEngine|FilesetResolver|\\.generate\\(|\\.transcribe|MediaPipe|reranker|extractor|classifier",
      mode: "contains",
    },
  ));
  out.push(A(
    "io-shape-semantic",
    "io-shape",
    `Expected output shape + semantic sanity: a real run ${ioShapeText(model)}.`,
    "manual-evidenced",
    "both",
  ));

  // ── runtime / backend / model-id / quantisation honesty ──
  if (mp) {
    out.push(A(
      "declares-mediapipe-runtime",
      "runtime-config",
      "At-a-glance declares the MediaPipe Tasks runtime and the exact task the demo runs.",
      "page-text",
      "both",
      "MediaPipe",
    ));
  } else {
    out.push(A(
      "declares-model-id",
      "runtime-config",
      `At-a-glance shows the exact source model id (${model.hfId}) linked to its card — no invented model.`,
      "page-text",
      "both",
      model.hfId,
    ));
  }
  out.push(A(
    "declares-task",
    "runtime-config",
    `At-a-glance names the real pipeline task (${model.task}).`,
    "page-text",
    "both",
    model.task,
  ));
  out.push(A(
    "declares-backend",
    "runtime-config",
    `The page declares the execution backend (${
      model.backend === "webgpu" ? "WebGPU" : "WASM/WebGPU"
    }).`,
    "script",
    "both",
    "/webgpu|wasm/i.test(document.documentElement.innerText)",
  ));
  if (model.dtype) {
    // dtype can be compound (e.g. "q4f16 (WebGPU) / q8 (WASM)"); assert on the primary dtype token.
    const dtypeToken = String(model.dtype).match(/[a-z0-9]+/i)?.[0] || model.dtype;
    out.push(A(
      "declares-quantisation",
      "runtime-config",
      `At-a-glance states the quantisation/dtype (${model.dtype}) the demo actually loads.`,
      "page-text",
      "both",
      dtypeToken,
    ));
  }
  out.push(A(
    mp ? "mediapipe-gpu-delegate" : "inference-off-main-thread",
    "runtime-config",
    mp
      ? "Inference runs via the MediaPipe GPU/WASM delegate (FilesetResolver), keeping the control UI responsive."
      : "Inference runs off the main thread (a Web Worker) so the control UI stays responsive and INP stays low.",
    "source",
    "both",
    mp
      ? { pattern: "FilesetResolver|createFromOptions|delegate", mode: "contains" }
      : { pattern: "new Worker|worker\\.js", mode: "contains" },
  ));

  // ── download / cache / current-version auto-init behaviour ──
  out.push(A(
    "shared-auto-init-loader",
    "cache-init",
    "The page loads its model through the shared createModelLoader auto-init architecture — not a hand-rolled Load button.",
    "source",
    "both",
    { pattern: "createModelLoader", mode: "contains" },
  ));
  out.push(A(
    "auto-init-on-cached",
    "cache-init",
    "A valid current on-device model auto-initialises (checking → initialising → ready) with no Load click for a returning user; only Download/Re-download/Update surface otherwise.",
    "manual-evidenced",
    "both",
  ));
  out.push(A(
    "live-status-region",
    "states",
    "Loading/progress/ready/error state is announced in an accessible live region (role=status, aria-live).",
    "dom",
    "both",
    { selector: '[role="status"][aria-live], [role="status"]', min: 1 },
  ));

  // ── progress / error / retry / offline states ──
  out.push(A(
    "errors-on-the-page",
    "states",
    "Load/inference/WebGPU/memory failures surface on the page (an .err/error status the visitor can read), never only in the console.",
    "source",
    "both",
    { pattern: "err|error|Retry|retry", mode: "contains" },
  ));
  out.push(A(
    "honest-progress-retry-offline",
    "states",
    "Download progress, retry/recovery on failure, and cached offline use are handled honestly (no fake success, no silent large re-download).",
    "manual-evidenced",
    "both",
  ));

  // ── capability / device honesty ──
  if (model.backend === "webgpu") {
    out.push(A(
      "webgpu-capability-honest",
      "states",
      "This model prefers WebGPU; on a device with no GPU adapter the page shows a labelled HONEST state — either the WASM-fallback/download path or a needs-WebGPU/unsupported explanation with enable steps — never a blank panel or faked output.",
      "capability",
      "both",
      { probe: "webgpu" },
    ));
  } else {
    out.push(A(
      "runs-without-webgpu-fallback",
      "states",
      "This model runs on the WASM path (no GPU required); on a device without WebGPU it still works or degrades honestly with a labelled reason.",
      "manual-evidenced",
      "both",
    ));
  }

  // ── every visible control ──
  out.push(A(
    "controls-operable",
    "controls",
    "Every visible control (inputs, buttons, samples, parameter widgets) is real, labelled, and keyboard-operable — no dead or decorative controls.",
    "manual-evidenced",
    "both",
  ));

  // ── no fake output ──
  out.push(A(
    "no-fake-output",
    "no-fake-output",
    "No canned/hardcoded result is presented as live model output; the visible output is produced by the on-device run (or an honest unsupported state).",
    "manual-evidenced",
    "both",
  ));

  // ── accessibility ──
  out.push(A(
    "images-have-alt",
    "accessibility",
    "All content images expose alternative text (or are marked decorative).",
    "script",
    "both",
    "Array.from(document.querySelectorAll('img')).every(i=>i.hasAttribute('alt'))",
  ));
  out.push(A(
    "buttons-have-names",
    "accessibility",
    "Every button exposes an accessible name (text, aria-label, or aria-labelledby).",
    "script",
    "both",
    "Array.from(document.querySelectorAll('button')).every(b=>((b.textContent||'').trim()||b.getAttribute('aria-label')||b.getAttribute('aria-labelledby')))",
  ));

  // ── mobile + desktop matrix ──
  out.push(A(
    "responsive-desktop",
    "responsive",
    "At desktop (≈1280×800) the layout has no unintended horizontal overflow and no clipped controls/text.",
    "responsive",
    "desktop",
    { assert: "no-horizontal-overflow" },
  ));
  out.push(A(
    "responsive-mobile",
    "responsive",
    "At narrow mobile (≈360×740, DPR3, touch) the layout has no horizontal overflow, legible text, and ≈44px tap targets.",
    "responsive",
    "mobile",
    { assert: "no-horizontal-overflow" },
  ));
  out.push(A(
    "parity-both-classes",
    "responsive",
    "The demo is a usable, polished experience on BOTH mobile and desktop, or is honestly recorded unsupported on a class with evidence (never left unfinished).",
    "manual-evidenced",
    "both",
  ));

  // ── performance / INP ──
  out.push(A(
    "inp-stays-low",
    "performance",
    "Interacting with the controls keeps the main thread responsive (inference off-thread, long tasks broken up) — no INP regression from a blocking loop.",
    "manual-evidenced",
    "both",
  ));

  // ── modern-web-guidance build process ──
  out.push(A(
    "guidance-consulted",
    "build-process",
    "The frontend implementation consulted modern-web-guidance for its UI/API topics and applied or justified the recommendations (recorded in the critique's guidanceConsulted).",
    "manual-evidenced",
    "both",
  ));

  return out;
}

export function deriveSuite(model, { generatedAt, author } = {}) {
  const assertions = deriveAssertions(model);
  return {
    schemaVersion: SCHEMA_VERSION,
    id: model.slug,
    immutable: true,
    route: `models/${model.slug}/`,
    identity: {
      hfId: model.hfId ?? null,
      task: model.task ?? null,
      backend: model.backend ?? null,
    },
    generatedAt: generatedAt || "1970-01-01T00:00:00Z",
    author: author || "derive-conformance",
    suiteHash: computeSuiteHash(assertions),
    assertions,
  };
}

// ── Lightweight structural schema validation (no external deps) ──────────────
// Enough to catch malformed artifacts in the gate; the JSON Schema files under schemas/ are the
// human-facing contract.
const CATEGORIES = new Set([
  "real-inference",
  "io-shape",
  "runtime-config",
  "cache-init",
  "states",
  "controls",
  "no-fake-output",
  "accessibility",
  "responsive",
  "performance",
  "build-process",
]);
const KINDS = new Set([
  "console-clean",
  "dom",
  "page-text",
  "script",
  "source",
  "capability",
  "responsive",
  "manual-evidenced",
]);
const DEVICE_CLASSES = new Set(["both", "desktop", "mobile", "n/a"]);

export function validateSuite(suite) {
  const errs = [];
  if (suite.schemaVersion !== SCHEMA_VERSION) errs.push(`schemaVersion must be ${SCHEMA_VERSION}`);
  if (!suite.id) errs.push("missing id");
  if (suite.immutable !== true) errs.push("immutable must be true");
  if (!Array.isArray(suite.assertions) || suite.assertions.length === 0) {
    errs.push("assertions must be a non-empty array");
    return errs;
  }
  const ids = new Set();
  for (const a of suite.assertions) {
    if (!a.id) errs.push("assertion missing id");
    if (ids.has(a.id)) errs.push(`duplicate assertion id: ${a.id}`);
    ids.add(a.id);
    if (!CATEGORIES.has(a.category)) errs.push(`${a.id}: bad category ${a.category}`);
    if (!KINDS.has(a.kind)) errs.push(`${a.id}: bad kind ${a.kind}`);
    if (!DEVICE_CLASSES.has(a.deviceClass)) errs.push(`${a.id}: bad deviceClass ${a.deviceClass}`);
  }
  const wantHash = computeSuiteHash(suite.assertions);
  if (suite.suiteHash !== wantHash) {
    errs.push(`suiteHash mismatch: stored ${suite.suiteHash} != computed ${wantHash}`);
  }
  return errs;
}

const CRITIQUE_DIMENSIONS = new Set([
  "real-inference",
  "io-shape",
  "runtime-config",
  "cache-init",
  "states",
  "controls",
  "no-fake-output",
  "accessibility",
  "responsive",
  "performance",
]);

const CRITIQUE_GOAL_PRIORITIES = new Set(["low", "medium", "high"]);

function validateFollowUpGoalEntry(g, index) {
  if (!g || typeof g !== "object" || Array.isArray(g)) {
    return [`followUpGoals[${index}] must be an object with a goal string`];
  }
  const errs = [];
  if (typeof g.goal !== "string" || !g.goal.trim()) {
    errs.push(`followUpGoals[${index}].goal must be a non-empty string`);
  }
  if (g.kind !== undefined && (typeof g.kind !== "string" || !g.kind.trim())) {
    errs.push(`followUpGoals[${index}].kind must be a non-empty string`);
  }
  if (g.priority !== undefined && !CRITIQUE_GOAL_PRIORITIES.has(g.priority)) {
    errs.push(`followUpGoals[${index}].priority must be low|medium|high`);
  }
  return errs;
}

export function validateCritique(c) {
  if (!c || typeof c !== "object" || Array.isArray(c)) {
    return ["critique must be an object"];
  }
  const errs = [];
  if (c.schemaVersion !== CRITIQUE_SCHEMA_VERSION) {
    errs.push(`schemaVersion must be ${CRITIQUE_SCHEMA_VERSION}`);
  }
  if (!c.id) errs.push("missing id");
  if (typeof c.revision !== "number") errs.push("revision must be a number");
  if (!Array.isArray(c.rubric) || c.rubric.length === 0) {
    errs.push("rubric must be a non-empty array");
  } else {
    for (const r of c.rubric) {
      if (!CRITIQUE_DIMENSIONS.has(r.dimension)) errs.push(`bad rubric dimension: ${r.dimension}`);
      if (typeof r.score !== "number" || r.score < 0 || r.score > 5) {
        errs.push(`${r.dimension}: score must be 0-5`);
      }
      if (!["info", "minor", "major", "critical"].includes(r.severity)) {
        errs.push(`${r.dimension}: bad severity ${r.severity}`);
      }
      if (!r.evidence) errs.push(`${r.dimension}: evidence is required (retain REAL evidence)`);
    }
  }
  if (!Array.isArray(c.guidanceConsulted)) errs.push("guidanceConsulted must be an array");
  // A frontend critique with empty guidanceConsulted is INCOMPLETE (the mandate).
  if (
    Array.isArray(c.guidanceConsulted) && c.guidanceConsulted.length === 0 && c.frontend !== false
  ) {
    errs.push(
      "INCOMPLETE: guidanceConsulted is empty for a frontend critique (modern-web-guidance mandate)",
    );
  }
  if (!Array.isArray(c.followUpGoals)) {
    errs.push("followUpGoals must be an array");
  } else {
    c.followUpGoals.forEach((g, i) => {
      errs.push(...validateFollowUpGoalEntry(g, i));
    });
  }
  return errs;
}

// ── Recorded conformance OUTCOME (gate rules 8 + 9) ─────────────────────────
// reports/conformance/results.json is the committed evidence record written by
// scripts/conformance.mjs. The suite-INTEGRITY checks (present / schema-valid / hash-matching /
// not weakened) prove a suite EXISTS and is INTACT — they never proved the demo PASSES it. So the
// gate also reads the recorded outcome, on two independent paths, so that neither a stale summary
// nor a hand-edited tally can hide a failure from both:
//   8. any assertion recorded `state:"fail"` becomes a named, actionable gate failure.
//   9. the counters must agree with each other — each run's `fail` against its own results array,
//      and the stored `aggregate` against the sum of the runs.
//
// Partial coverage is explicitly NOT a failure: results.json is a merge-by-slug rollup, so a
// targeted `--slug` run legitimately leaves every other suite's record untouched. A suite with no
// run record is backlog. `manual` (needs an agent verdict) and `blocked` (honest device/feature
// unavailability) are not failures either.
//
// Pure by design — file IO stays in the caller so every branch is unit-testable.
// `suiteAssertionCounts` maps suite id -> current assertion count and only REPORTS staleness: an
// additive assertion legitimately makes an older run record incomplete, which is a re-run prompt.
export function evaluateRecordedOutcome(
  doc,
  { suiteAssertionCounts = new Map(), builtCount = 0 } = {},
) {
  const failures = [];
  const lines = [];

  if (!doc || typeof doc !== "object" || !Array.isArray(doc.runs)) {
    failures.push(
      "MALFORMED: reports/conformance/results.json has no `runs` array — cannot verify any " +
        "recorded outcome.",
    );
    return { failures, lines };
  }

  const TALLY = ["total", "tested", "pass", "fail", "blocked", "manual"];
  const recomputed = Object.fromEntries(TALLY.map((k) => [k, 0]));
  let stale = 0;

  for (const run of doc.runs) {
    const results = Array.isArray(run.results) ? run.results : [];

    // 8 — every recorded failure is surfaced by slug + assertion id.
    for (const r of results) {
      if (r.state !== "fail") continue;
      failures.push(
        `FAILING ASSERTION: "${run.slug}" · ${r.id} — ${r.evidence || "no evidence recorded"} ` +
          `(immutable conformance: fix the DEMO, never weaken the assertion)`,
      );
    }

    // 9a — a run's own counter must agree with its own results array.
    const observed = results.filter((r) => r.state === "fail").length;
    if (Number.isFinite(run.fail) && run.fail !== observed) {
      failures.push(
        `INCONSISTENT RECORD: "${run.slug}" reports fail=${run.fail} but its results array ` +
          `contains ${observed} failing assertion(s) — re-run \`node scripts/conformance.mjs ` +
          `--slug ${run.slug}\` rather than editing the record.`,
      );
    }

    for (const k of TALLY) if (Number.isFinite(run[k])) recomputed[k] += run[k];
    const current = suiteAssertionCounts.get(run.slug);
    if (current !== undefined && Number.isFinite(run.total) && run.total !== current) stale++;
  }

  // 9b — the stored summary must agree with the per-run records it summarises.
  const agg = doc.aggregate;
  if (!agg || typeof agg !== "object") {
    failures.push("MALFORMED: reports/conformance/results.json has no `aggregate` summary.");
  } else {
    const drift = TALLY.filter((k) => (agg[k] ?? 0) !== recomputed[k])
      .map((k) => `${k} ${agg[k] ?? 0}!=${recomputed[k]}`);
    if (drift.length) {
      failures.push(
        `INCONSISTENT RECORD: results.json aggregate disagrees with its own runs (${
          drift.join(", ")
        }) — regenerate with \`node scripts/conformance.mjs --all\`.`,
      );
    }
  }

  // ── Report (always emitted; partial coverage is the backlog, not a failure) ──
  lines.push(
    `recorded outcome: ${doc.runs.length}/${builtCount} suites have a run record — ` +
      `assertions ${recomputed.total} · tested ${recomputed.tested} · pass ${recomputed.pass} · ` +
      `fail ${recomputed.fail} · blocked ${recomputed.blocked} · ` +
      `manual-evidenced ${recomputed.manual}  [no record = backlog]`,
  );
  if (doc.generatedAt) lines.push(`  last written: ${doc.generatedAt}`);
  if (stale) {
    lines.push(
      `  stale: ${stale} run record(s) no longer match their suite's assertion count — re-run ` +
        `those slugs to refresh the evidence`,
    );
  }
  return { failures, lines };
}

export { isMediaPipe, repoRoot };

// ── Conformance-migration vocabulary (the immutable-suite escape hatch) ──────────────────────────
// An assertion that CHANGES or DISAPPEARS versus origin/main needs a record in
// conformance-migrations.json. The label IS the audit trail, so the vocabulary has to distinguish
// intent honestly:
//   remove  — the assertion no longer applies (deletion)
//   weaken  — genuine reduction in coverage
//   correct — the assertion was DERIVED FROM WRONG METADATA and the demo was always honest
//
// Before `correct` existed, check-conformance.mjs honoured only remove|weaken, so a factual
// correction had to be mislabelled "weaken" — the opposite of what happened, which pollutes the
// very trail the immutability rule exists to protect (web-ai-showcase-9tw, the mms-tts-bengali
// declares-quantisation case). This is the single source of truth for the vocabulary: the gate and
// schemas/conformance-migration.schema.json both derive from it, so they cannot drift.
export const CONFORMANCE_MIGRATION_ACTIONS = ["remove", "weaken", "correct"];

// A deviation from immutability has to be argued, not asserted: every record carries a reason, and
// the two actions that claim a change to assertion CONTENT must also cite evidence.
const MIGRATION_ACTIONS_NEEDING_EVIDENCE = new Set(["weaken", "correct"]);

/**
 * Which actions can excuse WHICH situation (web-ai-showcase-33c).
 *
 * The action has to match the facts, not just be a member of the vocabulary.
 * Before this distinction existed, `remove` was honoured for a CHANGED assertion,
 * so an author could weaken an assertion and label it a removal, with no evidence
 * — the same laundering path 9tw closed for weaken/correct, still open via remove.
 *
 *   removed — the assertion is gone from the suite. `remove` is the precise word;
 *             `weaken`/`correct` are accepted too, because deleting coverage or
 *             deleting a wrong assertion are both describable that way.
 *   changed — the assertion still exists with different text. Only the two actions
 *             that REQUIRE evidence can excuse that, so a change can never be
 *             waved through by an evidence-free `remove`.
 */
export const MIGRATION_ACTIONS_BY_KIND = {
  removed: ["remove", "weaken", "correct"],
  changed: ["weaken", "correct"],
};

/**
 * Honoured migration for this assertion, for this KIND of situation? Pure, so
 * every branch is unit-tested.
 *
 * `kind` has no default on purpose. A caller that forgets it matches nothing, so
 * the gate reports an unexcused removal/change rather than silently honouring a
 * record — the failure is loud and lands on the author, not on the audit trail.
 */
export function migratedAssertion(migrations, suiteId, assertionId, kind) {
  if (!Array.isArray(migrations)) return false;
  const allowed = MIGRATION_ACTIONS_BY_KIND[kind];
  if (!allowed) return false;
  return migrations.some((m) =>
    m && m.suiteId === suiteId && m.assertionId === assertionId && allowed.includes(m.action)
  );
}

/**
 * Structural validation for conformance-migrations.json (mirrors validateSuite / validateCritique):
 * catches a malformed or under-argued record in the gate, while the JSON Schema under schemas/ stays
 * the human-facing contract.
 */
export function validateConformanceMigrations(migrations) {
  const errs = [];
  if (!Array.isArray(migrations)) return ["conformance-migrations.json must be an array"];

  const seen = new Set();
  migrations.forEach((m, i) => {
    const at = `conformance-migrations.json[${i}]`;
    if (!m || typeof m !== "object") {
      errs.push(`${at} must be an object`);
      return;
    }
    const id = `${m.suiteId ?? "?"}/${m.assertionId ?? "?"}`;
    if (typeof m.suiteId !== "string" || !m.suiteId) errs.push(`${at} (${id}): missing suiteId`);
    if (typeof m.assertionId !== "string" || !m.assertionId) {
      errs.push(`${at} (${id}): missing assertionId`);
    }
    if (!CONFORMANCE_MIGRATION_ACTIONS.includes(m.action)) {
      errs.push(
        `${at} (${id}): action "${m.action}" is not one of ${
          CONFORMANCE_MIGRATION_ACTIONS.join("|")
        }`,
      );
    }
    // An unargued record is not a record: a bare action with no reason is exactly the audit-trail
    // hole this file exists to prevent.
    if (typeof m.reason !== "string" || m.reason.trim().length < 20) {
      errs.push(`${at} (${id}): reason must be a substantive sentence (>= 20 characters)`);
    }
    if (
      MIGRATION_ACTIONS_NEEDING_EVIDENCE.has(m.action) &&
      (typeof m.evidence !== "string" || m.evidence.trim().length < 20)
    ) {
      errs.push(
        `${at} (${id}): action "${m.action}" needs evidence (>= 20 characters) — a correction or ` +
          "a weakening has to be demonstrated, not asserted",
      );
    }
    if (!/^\d{4}-\d{2}-\d{2}$/.test(String(m.date ?? ""))) {
      errs.push(`${at} (${id}): date must be YYYY-MM-DD`);
    }
    for (const k of ["fromTest", "toTest"]) {
      if (k in m && typeof m[k] !== "string") errs.push(`${at} (${id}): ${k} must be a string`);
    }
    for (const k of ["fromSuiteHash", "toSuiteHash"]) {
      if (k in m && !/^sha256:[0-9a-f]{64}$/.test(String(m[k]))) {
        errs.push(`${at} (${id}): ${k} must be sha256:<64 hex>`);
      }
    }
    const key = `${m.suiteId}|${m.assertionId}|${m.action}`;
    if (seen.has(key)) errs.push(`${at} (${id}): duplicate ${m.action} record`);
    seen.add(key);
  });
  return errs;
}
