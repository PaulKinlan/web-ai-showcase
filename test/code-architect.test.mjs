// Comprehensive browser-free unit & structural contract tests for
// /showcases/code-architect/ (Wave 31 Signature Showcase #57: Local Code Architect & Secret Scanner).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  buildGroundedReviewPrompt,
  buildPiiScanChunks,
  buildReviewAuditJson,
  buildReviewMarkdown,
  CODE_EMBED_DTYPE,
  CODE_EMBED_LICENSE,
  CODE_EMBED_MODEL_ID,
  CODE_EMBED_REVISION,
  CODE_EMBED_SIZE_MB,
  cosineSimilarity,
  DEFAULT_POLICY,
  detectDeterministicSecrets,
  evaluateArchitectAudit,
  formatRedactionPlaceholder,
  getReviewLens,
  getWorkspacePreset,
  mergeSecurityFindings,
  parseCodeWorkspace,
  parseUploadedCodeFile,
  PII_DTYPE,
  PII_LICENSE,
  PII_MODEL_ID,
  PII_REVISION,
  PII_SIZE_MB,
  rankSymbolsByEmbedding,
  REVIEW_LENSES,
  REVIEWER_DTYPE,
  REVIEWER_LICENSE,
  REVIEWER_MODEL_ID,
  REVIEWER_REVISION,
  REVIEWER_SIZE_MB,
  sanitizeReportText,
  SHARED_RUNTIME_LABEL,
  TOTAL_PACK_SIZE_MB,
  WORKSPACE_PRESETS,
} from "../showcases/code-architect/architect-core.mjs";
import {
  isDisposedError,
  registerCodeArchitectWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/code-architect/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/code-architect");
const read = (rel) => readFileSync(join(ROOT, rel), "utf8");

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg) {
      posted.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(data) {
      for (const fn of [...(listeners.get("message") || [])]) fn({ data });
    },
  };
}

// ── 1. Grounded Model Budgets, Revisions & 4 Software Engineering Presets ────

test("grounded Jina Code + BERT-Small PII + MNN-Pocket 0.3B budgets and presets", () => {
  assert.equal(CODE_EMBED_MODEL_ID, "jinaai/jina-embeddings-v2-base-code");
  assert.equal(CODE_EMBED_REVISION, "516f4baf13dec4ddddda8631e019b5737c8bc250");
  assert.equal(CODE_EMBED_DTYPE, "q8");
  assert.equal(CODE_EMBED_SIZE_MB, 162.0);
  assert.equal(CODE_EMBED_LICENSE, "Apache-2.0");

  assert.equal(PII_MODEL_ID, "onnx-community/bert-small-pii-detection-ONNX");
  assert.equal(PII_REVISION, "6cb4e77c2b2c7f81e731b88cffa9b7a6fc675a4c");
  assert.equal(PII_DTYPE, "q8");
  assert.equal(PII_SIZE_MB, 28.75);
  assert.equal(PII_LICENSE, "Apache-2.0");

  assert.equal(REVIEWER_MODEL_ID, "onnx-community/MNN-Pocket-0.3B-ONNX");
  assert.equal(REVIEWER_REVISION, "e16a91daf9a044ed57a28692837d20cd2a75a08f");
  assert.equal(REVIEWER_DTYPE, "int8");
  assert.equal(REVIEWER_SIZE_MB, 368.5);
  assert.equal(REVIEWER_LICENSE, "Apache-2.0");

  assert.equal(TOTAL_PACK_SIZE_MB, 559.3);
  assert.equal(SHARED_RUNTIME_LABEL, "transformers.js 3.7.5");
  assert.equal(WORKSPACE_PRESETS.length, 4);
  assert.equal(getWorkspacePreset("unknown").id, "auth-stripe-webhook");
  assert.equal(REVIEW_LENSES.length, 3);
  assert.equal(getReviewLens("unknown").id, "security");
});

// ── 2. Unified Diff Symbol Parsing, Chunking & Cosine Similarity Ranking ─────

test("parseCodeWorkspace extracts multi-file symbols with exact offsets, chunking, and cosine ranking", () => {
  const preset = WORKSPACE_PRESETS[0];
  const ws = parseCodeWorkspace(preset.text, "stripeWebhook.ts");
  assert.equal(ws.isUnifiedDiff, true);
  assert.deepEqual(ws.files, ["src/billing/stripeWebhook.ts", "src/billing/invoiceRepo.ts"]);
  assert.ok(ws.symbols.length >= 4);
  assert.ok(ws.symbols.some((s) => s.name === "handleStripeWebhook"));
  assert.ok(ws.symbols.some((s) => s.name === "formatInvoiceCents"));

  // Exact line character offsets reconstruct the original document
  for (const ln of ws.lines) {
    assert.equal(ws.text.slice(ln.start, ln.end), ln.text, `offset mismatch at line ${ln.lineNumber}`);
  }

  // Chunked PII scan preserves exact full-document offsets
  const chunks = buildPiiScanChunks(ws.text, 400);
  assert.ok(chunks.length >= 2);
  for (const ch of chunks) {
    assert.equal(ws.text.slice(ch.start, ch.end), ch.text);
  }

  // Cosine similarity & symbol ranking
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-9);
  assert.equal(cosineSimilarity([1, 0], [0, 1]), 0);
  const fakeEmbeds = ws.symbols.map((s) => (s.name === "formatInvoiceCents" ? [0, 1] : [1, 0]));
  const ranked = rankSymbolsByEmbedding(ws.symbols, fakeEmbeds, [0, 1]);
  assert.equal(ranked[0].name, "formatInvoiceCents");
  assert.equal(ranked[0].score, 1);

  // Uploaded JSON patch extraction
  const fromJson = parseUploadedCodeFile(JSON.stringify({ diff: "+const x = 1;" }), "pr.json");
  assert.equal(fromJson, "+const x = 1;");
});

// ── 3. Deterministic Secret Guard, Non-Overlapping PII Fusion & Diff Header Protection ──

test("deterministic secret scanner catches Stripe, whsec, GitHub PAT, AWS, JWT, PEM, DB URI and skips diff headers", () => {
  const sample = [
    "diff --git a/app.ts b/app.ts",
    "+++ b/app.ts",
    "@@ -1,2 +1,8 @@",
    "+const k1 = 'sk-live-98a7bc65de43f21098765432';",
    "+const k2 = 'whsec_TestLocalSecret9876543210abcdef';",
    "+const k3 = 'ghp_TestLocalToken9876543210abcdef123456';",
    "+const k4 = 'AKIAIOSFODNN7EXAMPLE';",
    "+const k5 = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ0ZXN0In0.LocalTestSig12345678';",
    "+const db = 'postgres://bot:s3cr3tPass@db.internal:5432/app';",
  ].join("\n");

  const secrets = detectDeterministicSecrets(sample);
  assert.equal(secrets.length, 6);
  assert.ok(secrets.every((s) => s.source === "deterministic-secret-rule"));
  assert.ok(secrets.some((s) => s.entity === "STRIPE_SECRET_KEY"));
  assert.ok(secrets.some((s) => s.entity === "WEBHOOK_SECRET"));
  assert.ok(secrets.some((s) => s.entity === "GITHUB_TOKEN"));
  assert.ok(secrets.some((s) => s.entity === "AWS_ACCESS_KEY"));
  assert.ok(secrets.some((s) => s.entity === "JWT_TOKEN"));
  assert.ok(secrets.some((s) => s.entity === "DATABASE_URI_SECRET"));

  const ws = parseCodeWorkspace(sample, "app.ts");
  const hunkIdx = sample.indexOf("@@");
  const stripeIdx = sample.indexOf("sk-live-");
  const neuralNoisy = [
    { start: hunkIdx, end: hunkIdx + 2, type: "EMAIL_ADDRESS", score: 0.99 }, // diff header false positive
    { start: stripeIdx, end: stripeIdx + 10, type: "PASSWORD", score: 0.9 }, // partial overlap with deterministic secret
  ];
  const merged = mergeSecurityFindings(sample, neuralNoisy, secrets, { minScore: 0.55, lines: ws.lines });
  assert.equal(merged.length, 6, "diff header false positive and partial overlap must be rejected");
  assert.equal(formatRedactionPlaceholder("STRIPE_SECRET_KEY", "typed"), "[REDACTED_STRIPE_SECRET_KEY]");
  assert.equal(formatRedactionPlaceholder("STRIPE_SECRET_KEY", "mask", "123456"), "\u2588".repeat(6));
});

// ── 4. Instant Merge Gate Evaluator, Scrubbed Safe Patch & Redacted Stage 3 Prompt ──

test("evaluateArchitectAudit handles BLOCK MERGE, SCRUB & REVIEW, READY TO MERGE, overrides, and redacted LLM prompt", () => {
  const ws1 = parseCodeWorkspace(WORKSPACE_PRESETS[0].text, "stripeWebhook.ts");
  const emailIdx = ws1.text.indexOf("alice.smith@example.com");
  const neuralSpans = [
    { start: emailIdx, end: emailIdx + "alice.smith@example.com".length, type: "EMAIL_ADDRESS", score: 0.97 },
  ];

  const evBlock = evaluateArchitectAudit({
    workspace: ws1,
    neuralPiiSpans: neuralSpans,
    rankedSymbols: [{ ...ws1.symbols[1], score: 0.72 }],
    policy: DEFAULT_POLICY,
  });
  assert.equal(evBlock.verdict, "BLOCK MERGE");
  assert.equal(evBlock.counts.secretCount, 2);
  assert.equal(evBlock.counts.piiCount, 1);
  assert.ok(evBlock.scrubbedPatch.includes("[REDACTED_STRIPE_SECRET_KEY]"));
  assert.ok(evBlock.scrubbedPatch.includes("[REDACTED_WEBHOOK_SECRET]"));
  assert.ok(evBlock.scrubbedPatch.includes("[REDACTED_EMAIL_ADDRESS]"));
  assert.ok(!evBlock.scrubbedPatch.includes("sk-live-98a7bc65de43f21098765432"));
  assert.ok(evBlock.scrubbedPatch.includes("@@ -1,6 +1,22 @@"), "valid unified diff hunk header preserved");

  // Stage 3 grounded prompt MUST NEVER contain raw unredacted secrets
  const promptSpec = buildGroundedReviewPrompt({
    title: WORKSPACE_PRESETS[0].title,
    query: WORKSPACE_PRESETS[0].defaultQuery,
    lensId: "security",
    evaluation: evBlock,
    topSymbols: evBlock.rankedSymbols,
  });
  assert.ok(!promptSpec.userPrompt.includes("sk-live-98a7bc65de43f21098765432"));
  assert.ok(!promptSpec.userPrompt.includes("whsec_TestLocalSecret9876543210abcdef"));
  assert.ok(promptSpec.userPrompt.includes("[REDACTED_STRIPE_SECRET_KEY]"));

  // Per-span "keep" override restores email in scrubbedPatch
  const emailFinding = evBlock.findings.find((f) => f.entity === "EMAIL_ADDRESS");
  const evKept = evaluateArchitectAudit({
    workspace: ws1,
    neuralPiiSpans: neuralSpans,
    rankedSymbols: [],
    policy: DEFAULT_POLICY,
    spanOverrides: { [emailFinding.id]: "keep" },
  });
  assert.ok(evKept.scrubbedPatch.includes("alice.smith@example.com"));

  // Clean Crypto Baseline -> READY TO MERGE
  const wsClean = parseCodeWorkspace(WORKSPACE_PRESETS[3].text, "hmacVerify.ts");
  const evClean = evaluateArchitectAudit({
    workspace: wsClean,
    neuralPiiSpans: [],
    rankedSymbols: [],
    policy: DEFAULT_POLICY,
  });
  assert.equal(evClean.verdict, "READY TO MERGE");
  assert.equal(evClean.counts.totalFindings, 0);
  assert.equal(evClean.scrubbedPatch, wsClean.text);

  // Regression (#488): multi-word neural EMAIL_ADDRESS span ("TODO ping bob.jones@contoso.org") must
  // trim to the exact email rather than drop it, and zero @contoso.org may leak into scrubbedPatch,
  // Stage 3 prompt, JSON audit, or Markdown report.
  const reproText =
    WORKSPACE_PRESETS[0].text +
    "\n+// TODO ping bob.jones@contoso.org about AKIAIOSFODNN7EXAMPLE rotation";
  const wsRepro = parseCodeWorkspace(reproText, "stripeWebhook.ts");
  const noisySpanText = "TODO ping bob.jones@contoso.org";
  const noisyStart = reproText.indexOf(noisySpanText);
  const evRepro = evaluateArchitectAudit({
    workspace: wsRepro,
    neuralPiiSpans: [
      {
        start: noisyStart,
        end: noisyStart + noisySpanText.length,
        type: "EMAIL_ADDRESS",
        score: 0.935,
      },
    ],
    rankedSymbols: [{ ...wsRepro.symbols[1], score: 0.72 }],
    policy: DEFAULT_POLICY,
  });
  const bobFinding = evRepro.findings.find((f) => f.text === "bob.jones@contoso.org");
  assert.ok(bobFinding, "multi-word neural EMAIL_ADDRESS span must trim to exact email finding");
  assert.equal(bobFinding.entity, "EMAIL_ADDRESS");
  assert.equal(bobFinding.source, "bert-small-pii");
  assert.ok(!evRepro.scrubbedPatch.includes("@contoso.org"), "scrubbedPatch must not leak @contoso.org");
  assert.ok(!evRepro.scrubbedPatch.includes("AKIAIOSFODNN7EXAMPLE"), "scrubbedPatch must redact appended AWS key");

  const reproPrompt = buildGroundedReviewPrompt({
    title: WORKSPACE_PRESETS[0].title,
    query: WORKSPACE_PRESETS[0].defaultQuery,
    lensId: "security",
    evaluation: evRepro,
    topSymbols: evRepro.rankedSymbols,
  });
  assert.ok(!reproPrompt.userPrompt.includes("@contoso.org"), "Stage 3 prompt must not leak @contoso.org");

  // Deterministic email safety net catches raw email even if neural spans are empty
  const evFallback = evaluateArchitectAudit({
    workspace: wsRepro,
    neuralPiiSpans: [],
    rankedSymbols: [],
    policy: DEFAULT_POLICY,
  });
  assert.ok(!evFallback.scrubbedPatch.includes("@contoso.org"), "deterministic email rule must prevent leaks");
  assert.ok(
    evFallback.findings.some((f) => f.text === "bob.jones@contoso.org" && f.source === "deterministic-email-rule"),
  );
});

// ── 5. OWASP Formula-Neutralized .json & .md Exports ─────────────────────────

test("OWASP formula neutralization and secret-safe audit JSON / Markdown exports", () => {
  assert.equal(sanitizeReportText('=HYPERLINK("http://evil")'), '\'=HYPERLINK("http://evil")');
  assert.equal(sanitizeReportText("+SUM(A1)"), "'+SUM(A1)");
  assert.equal(sanitizeReportText("-1+2"), "'-1+2");
  assert.equal(sanitizeReportText("@cmd"), "'@cmd");
  assert.equal(sanitizeReportText("a\u0000\nb"), "a b");

  const ws = parseCodeWorkspace(WORKSPACE_PRESETS[0].text, "stripeWebhook.ts");
  const ev = evaluateArchitectAudit({
    workspace: ws,
    neuralPiiSpans: [],
    rankedSymbols: [{ ...ws.symbols[0], score: 0.67 }],
    policy: DEFAULT_POLICY,
  });

  const jsonStr = buildReviewAuditJson({
    title: "=PR418",
    presetId: "auth-stripe-webhook",
    query: "verify webhook signature",
    evaluation: ev,
    policy: DEFAULT_POLICY,
    reviewOutput: "Risk: Missing HMAC verification.",
    diagnostics: { embedMs: 500, piiMs: 40, reviewTtftMs: 500, reviewGenMs: 1800, reviewTokPerSec: 55.2, totalMs: 2340, nanCount: 0 },
    omitRawSecrets: true,
  });
  const parsed = JSON.parse(jsonStr);
  assert.equal(parsed.schema, "webai.code-architect-audit.v1");
  assert.equal(parsed.workspace.title, "'=PR418");
  assert.equal(parsed.privacyGuarantees.rawSecretsOmittedInAudit, true);
  assert.equal(parsed.integrity.nanCount, 0);
  assert.ok(!jsonStr.includes("sk-live-98a7bc65de43f21098765432"), "raw Stripe secret omitted by default");

  const md = buildReviewMarkdown({
    title: "PR 418",
    query: "verify webhook signature",
    evaluation: ev,
    reviewOutput: "Risk: Missing HMAC verification.",
    diagnostics: { embedMs: 500, piiMs: 40, reviewTtftMs: 500, reviewGenMs: 1800, reviewTokPerSec: 55.2, totalMs: 2340, nanCount: 0 },
    omitRawSecrets: true,
  });
  assert.match(md, /Local Code Architect & Secret Scanner/);
  assert.ok(!md.includes("sk-live-98a7bc65de43f21098765432"));
});

// ── 6. StageWorkerClient FIFO Queue, Token Streaming, Dispose & WebMCP ───────

test("StageWorkerClient FIFO queue, streaming tokens, dispose teardown, and WebMCP registration", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "ReviewerTest",
    workerUrl: WORKER_URLS.reviewer,
    workerFactory: () => fakeWorker,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent loads coalesce");
  fakeWorker.emit({ type: "ready", device: "wasm", dtype: "int8" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "wasm");
  assert.equal(r2.dtype, "int8");

  const streamed = [];
  const req1 = client.request(
    { type: "generate", prompt: "test" },
    { onToken: (tok) => streamed.push(tok.raw) },
  );
  const req2 = client.request({ type: "generate", prompt: "queued" });
  assert.equal(fakeWorker.posted.length, 2, "second request stays queued");
  fakeWorker.emit({ type: "token", id: fakeWorker.posted[1].id, raw: "Risk: " });
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, output: "Risk: fix SQL" });
  assert.equal((await req1).output, "Risk: fix SQL");
  assert.deepEqual(streamed, ["Risk: "]);
  assert.equal(fakeWorker.posted.length, 3, "second request dispatches after first");

  const disposeP = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);

  await yieldToMain();

  const tools = new Map();
  let aborted = false;
  const reg = registerCodeArchitectWebMcpTools(
    {
      getState: () => ({
        presetId: "auth-stripe-webhook",
        title: "PR 418",
        query: "webhook",
        audited: true,
        ready: { embeddings: true, pii: true, reviewer: true },
        diagnostics: { totalMs: 2500, nanCount: 0 },
        reviewOutput: "Risk: missing HMAC",
        evaluation: { verdict: "BLOCK MERGE", rationale: "2 secrets", counts: { secretCount: 2 }, rankedSymbols: [] },
      }),
      searchSymbols: async (args) => ({ ok: true, ...args }),
      exportReport: () => '{"schema":"webai.code-architect-audit.v1"}',
    },
    {
      registerTool(def, { signal }) {
        tools.set(def.name, def);
        signal.addEventListener("abort", () => {
          aborted = true;
        });
      },
    },
  );
  assert.deepEqual(reg.registered, [
    "inspect_code_architect_audit",
    "search_workspace_symbols",
    "export_code_architect_report",
  ]);
  const info = await tools.get("inspect_code_architect_audit").execute();
  assert.equal(info.verdict, "BLOCK MERGE");
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 7. Static Design-System, Shared Pin, vm.Script Show-Code, Thumb & Wiring ─

test("showcases/code-architect static invariants: zero .innerHTML, zero raw hex, shared 3.7.5, vm.Script show-code, thumb & wiring", () => {
  const html = read("showcases/code-architect/index.html");
  const css = read("showcases/code-architect/styles.css");
  const appJs = read("showcases/code-architect/app.js");
  const coreJs = read("showcases/code-architect/architect-core.mjs");
  const revWorkerJs = read("showcases/code-architect/reviewer-worker.js");
  const manifest = read("showcases/code-architect/manifest.webmanifest");
  const iconSvg = read("showcases/code-architect/icon.svg");

  // App-first section ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover, ?standalone=1, declarative dialog, shared loader + pack
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/code-architect\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/code\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // 100% shared ../../lib/webai.js Transformers.js 3.7.5 — zero hardcoded CDN URLs anywhere
  assert.match(revWorkerJs, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  for (const [name, src] of [
    ["app.js", appJs],
    ["architect-core.mjs", coreJs],
    ["reviewer-worker.js", revWorkerJs],
  ]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must use shared lib/webai.js`);
  }

  // Zero camera/mic/geolocation APIs
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["architect-core.mjs", coreJs],
  ]) {
    assert.doesNotMatch(src, /getUserMedia|AudioWorklet|navigator\.geolocation/i, `${name} must stay zero camera/mic/geo`);
  }

  // Literal quoted modelIds & from_pretrained calls (exact NON_LITERAL_STAGE_PATTERNS)
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [
    ["app.js", appJs],
    ["architect-core.mjs", coreJs],
    ["reviewer-worker.js", revWorkerJs],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero unsafe HTML sinks, zero raw hex literals across ALL files, zero prose @version: punctuation
  const allFiles = [
    ["index.html", html],
    ["styles.css", css],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["architect-core.mjs", coreJs],
    ["reviewer-worker.js", revWorkerJs],
  ];
  for (const [name, src] of allFiles) {
    assert.doesNotMatch(src, /\.innerHTML\b|outerHTML\b|insertAdjacentHTML\b/, `${name} must not use unsafe HTML sinks`);
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: tokens`);
  }

  // CSS discipline: zero dashed borders, zero 999px pills, zero --ok/--err, mandatory [hidden]
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill bloat");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest with DOCUMENT_FILE_HANDLERS + code/diff extensions & local SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Code Architect");
  assert.ok(parsedManifest.file_handlers[0].accept["text/plain"]);
  assert.ok(parsedManifest.file_handlers[0].accept["text/markdown"]);
  assert.ok(parsedManifest.file_handlers[0].accept["application/json"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file, is brace-balanced, and parses cleanly in vm.Script
  const panels = [
    ...html.matchAll(/<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(panels.length >= 6, `expected >= 6 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const fileLines = readFileSync(abs, "utf8").split("\n");
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(start >= 1 && end >= start && end <= fileLines.length, `out-of-bounds ${start}-${end} for ${src}`);
    const slice = fileLines.slice(start - 1, end).join("\n");
    const opens = (slice.match(/\{/g) || []).length;
    const closes = (slice.match(/\}/g) || []).length;
    assert.equal(opens, closes, `unbalanced braces in show-code slice ${src}:${start}-${end} (${opens} { vs ${closes} })`);
    const scriptCheck = slice.replace(/^export\s+/gm, "").replace(/^import\s+.*$/gm, "");
    assert.doesNotThrow(() => new vm.Script(scriptCheck), `vm.Script failed on ${src}:${start}-${end}`);
  }

  // Live-captured 1080x720 VP8X WebP thumbnail exists & matches reports/w31-code-architect-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/code-architect.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/code-architect.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 10000);
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 16).toString("ascii"), "WEBPVP8X");

  const wiringRaw = read("reports/w31-code-architect-wiring.json");
  assert.doesNotMatch(wiringRaw, /@\d+\.\d+\.\d+:/, "wiring JSON must not contain prose @version: tokens");
  const wiring = JSON.parse(wiringRaw);
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.sourceUrl, "https://webai.show/showcases/code-architect/");
  assert.equal(wiring.workerSubdomainEntry.host, "code.webai.show");
  assert.equal(wiring.workerSubdomainEntry.themeColor, "#3f35e8");
  assert.equal(wiring.workerSubdomainEntry.backgroundColor, "#f9f8f4");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "DOCUMENT_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "code.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="workflows"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/code-architect\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:code-architect");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/code-architect/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
