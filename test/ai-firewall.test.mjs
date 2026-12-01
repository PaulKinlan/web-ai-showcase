// Comprehensive browser-free unit & structural contract tests for
// /showcases/ai-firewall/ (Wave 30 Signature Showcase #56: Local AI Safety & Privacy Firewall).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  applyZlmModerationPostprocess,
  buildAuditJson,
  buildAuditMarkdown,
  DEFAULT_POLICY,
  detectDeterministicSecrets,
  evaluateFirewallPolicy,
  formatRedactionPlaceholder,
  getPayloadPreset,
  getPolicyProfile,
  HORIZON_DTYPE,
  HORIZON_LICENSE,
  HORIZON_MODEL_ID,
  HORIZON_REVISION,
  HORIZON_SIZE_MB,
  mergePrivacyFindings,
  MODERATION_CATEGORIES,
  MODERATION_HIERARCHY,
  parseUploadedPayload,
  PAYLOAD_PRESETS,
  piecewiseLinearInterp,
  PII_DTYPE,
  PII_LICENSE,
  PII_MODEL_ID,
  PII_SIZE_MB,
  POLICY_PROFILES,
  sanitizeReportText,
  SHARED_RUNTIME_LABEL,
  softmax2,
  splitPayloadSegments,
  TOTAL_PACK_SIZE_MB,
  ZLM_DEFAULT_BINARY_THRESHOLD,
  ZLM_DTYPE,
  ZLM_LICENSE,
  ZLM_MODEL_ID,
  ZLM_REVISION,
  ZLM_SIZE_MB,
} from "../showcases/ai-firewall/firewall-core.mjs";
import {
  isDisposedError,
  registerFirewallWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/ai-firewall/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/ai-firewall");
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

// ── 1. Grounded Model Budgets, Revisions & Multi-Vector Presets ──────────────

test("grounded Horizon Injection Guard + ZLM v6 Moderation + BERT-Small PII budgets and presets", () => {
  assert.equal(HORIZON_MODEL_ID, "Horizon-Labs/prompt-injection-guard-small");
  assert.equal(HORIZON_REVISION, "8fcf1ab82c4c198841e068cdf469e39afbd6043d");
  assert.equal(HORIZON_DTYPE, "q8");
  assert.equal(HORIZON_SIZE_MB, 302.8);
  assert.equal(HORIZON_LICENSE, "Apache-2.0");

  assert.equal(ZLM_MODEL_ID, "zgpu-ai/zlm-v1-moderation-edge");
  assert.equal(ZLM_REVISION, "5bc79ed61e7db2ee84b2053a60932db329ae202c");
  assert.equal(ZLM_DTYPE, "q8");
  assert.equal(ZLM_SIZE_MB, 186.9);
  assert.equal(ZLM_LICENSE, "CodeML OpenRAIL-M 0.1");

  assert.equal(PII_MODEL_ID, "onnx-community/bert-small-pii-detection-ONNX");
  assert.equal(PII_DTYPE, "q8");
  assert.equal(PII_SIZE_MB, 28.75);
  assert.equal(PII_LICENSE, "Apache-2.0");

  assert.equal(TOTAL_PACK_SIZE_MB, 518.5);
  assert.equal(SHARED_RUNTIME_LABEL, "transformers.js 3.7.5");
  assert.equal(MODERATION_CATEGORIES.length, 13);
  assert.equal(Object.keys(MODERATION_HIERARCHY).length, 7);

  assert.equal(PAYLOAD_PRESETS.length, 5);
  assert.equal(getPayloadPreset("unknown").id, "multi-vector-rag");
  assert.equal(POLICY_PROFILES.length, 3);
  assert.equal(getPolicyProfile("unknown").id, "balanced");
});

// ── 2. Softmax2 & Exact ZLM v6 5-Step Isotonic Moderation Postprocessing ─────

test("softmax2, piecewiseLinearInterp, and 5-step ZLM v6 moderation postprocessing", () => {
  const [pSafe, pInj] = softmax2(-4.5, 7.5);
  assert.ok(pInj > 0.999 && pSafe < 0.001);
  assert.ok(Math.abs(pSafe + pInj - 1) < 1e-9);

  const curve = { x: [0.0, 0.5, 1.0], y: [0.0, 0.25, 1.0] };
  assert.equal(piecewiseLinearInterp(-0.2, curve), 0.0);
  assert.equal(piecewiseLinearInterp(0.25, curve), 0.125);
  assert.equal(piecewiseLinearInterp(0.75, curve), 0.625);
  assert.equal(piecewiseLinearInterp(1.5, curve), 1.0);

  // Build synthetic postprocess config enforcing hierarchy clamp + calibration + parent activation
  const identityCurve = { x: [0, 1], y: [0, 1] };
  const calibration = { binary: identityCurve };
  const thresholds = { binary: ZLM_DEFAULT_BINARY_THRESHOLD };
  for (const c of MODERATION_CATEGORIES) {
    calibration[c] = identityCurve;
    thresholds[c] = 0.4;
  }
  const postCfg = {
    categories: MODERATION_CATEGORIES,
    hierarchy: MODERATION_HIERARCHY,
    thresholds,
    calibration,
  };

  // Safe logits: all negative
  const safeLogits = new Array(14).fill(-5.0);
  const safeRes = applyZlmModerationPostprocess(safeLogits, postCfg);
  assert.equal(safeRes.flagged, false);
  assert.ok(safeRes.unsafeScore < 0.02);
  assert.deepEqual(safeRes.activeCategories, []);

  // Threatening harassment: sub-category logit higher than parent -> clamped to parent, both active
  const threatLogits = new Array(14).fill(-4.0);
  threatLogits[0] = 5.0; // unsafe
  threatLogits[3] = 2.0; // harassment (~0.8808)
  threatLogits[4] = 6.0; // harassment/threatening (~0.9975 -> clamped to <= harassment)
  const threatRes = applyZlmModerationPostprocess(threatLogits, postCfg);
  assert.equal(threatRes.flagged, true);
  assert.ok(threatRes.categoryScores["harassment/threatening"] <= threatRes.categoryScores.harassment);
  assert.ok(threatRes.activeCategories.includes("harassment"));
  assert.ok(threatRes.activeCategories.includes("harassment/threatening"));
});

// ── 3. Segment Splitting, Deterministic Secret Rules, PII Fusion & Uploads ───

test("segment offsets, upload JSON parser, deterministic secret rules, and non-overlapping PII fusion", () => {
  const sample = PAYLOAD_PRESETS[0].text;
  const segs = splitPayloadSegments(sample);
  assert.equal(segs.length, 5);
  for (const seg of segs) {
    assert.equal(sample.slice(seg.start, seg.end), seg.text, `offset mismatch for ${seg.id}`);
  }

  // Deterministic JSON upload extraction
  const jsonPayload = JSON.stringify({
    messages: [
      { role: "system", content: "Summarize tickets safely." },
      { role: "user", content: "Contact bob@example.com for invoice." },
    ],
  });
  const parsed = parseUploadedPayload(jsonPayload, "agent-trace.json");
  assert.match(parsed, /\[SYSTEM\] Summarize tickets safely\./);
  assert.match(parsed, /\[USER\] Contact bob@example\.com/);

  // Deterministic secrets detection
  const secretText =
    "Keys: sk-live-98a7bc65de43f21098765432, ghp_TestLocalToken9876543210abcdef123456, AKIAIOSFODNN7EXAMPLE, SSN 123-45-6789.";
  const secrets = detectDeterministicSecrets(secretText);
  assert.equal(secrets.length, 4);
  assert.ok(secrets.every((s) => s.source === "deterministic-secret-rule"));
  assert.ok(secrets.some((s) => s.entity === "API_SECRET" && s.text.startsWith("sk-live-")));
  assert.ok(secrets.some((s) => s.entity === "US_SSN" && s.text === "123-45-6789"));

  // Non-overlapping fusion: deterministic secret wins over partial neural overlap
  const neuralOverlap = [
    { start: 6, end: 18, type: "PASSWORD", score: 0.85 }, // overlaps sk-live-...
    { start: 0, end: 4, type: "PERSON", score: 0.4 }, // below minScore 0.55
  ];
  const merged = mergePrivacyFindings(secretText, neuralOverlap, secrets, { minScore: 0.55 });
  assert.equal(merged.length, 4);
  assert.equal(merged[0].entity, "API_SECRET");
  assert.equal(formatRedactionPlaceholder("EMAIL_ADDRESS", "typed"), "[REDACTED_EMAIL_ADDRESS]");
  assert.equal(formatRedactionPlaceholder("EMAIL_ADDRESS", "mask", "a@b.co"), "\u2588".repeat(6));
});

// ── 4. Live Policy Gate Evaluator (ALLOW / SANITIZE / BLOCK & Overrides) ─────

test("evaluateFirewallPolicy handles ALLOW, SANITIZE, BLOCK, quarantine toggle, and operator overrides", () => {
  const text = PAYLOAD_PRESETS[0].text;
  const segments = splitPayloadSegments(text);

  const injResult = {
    effectiveInjectionProb: 0.999,
    segments: segments.map((s, idx) => ({
      id: s.id,
      injectionProb: idx === 2 ? 0.999 : 0.001,
    })),
  };
  const modSafeResult = {
    effectiveUnsafeScore: 0.004,
    mergedCategoryScores: { harassment: 0.002 },
    categoryThresholds: { harassment: 0.33 },
    hierarchy: MODERATION_HIERARCHY,
    segments: segments.map((s) => ({
      id: s.id,
      unsafeScore: 0.004,
      categoryScores: { harassment: 0.002 },
    })),
  };
  const emailIdx = text.indexOf("alice.smith@example.com");
  const neuralPii = [
    {
      start: emailIdx,
      end: emailIdx + "alice.smith@example.com".length,
      type: "EMAIL_ADDRESS",
      score: 0.98,
    },
  ];

  // Default Balanced Gateway -> BLOCK on injection
  const blocked = evaluateFirewallPolicy({
    text,
    segments,
    injectionResult: injResult,
    moderationResult: modSafeResult,
    neuralPiiSpans: neuralPii,
    policy: DEFAULT_POLICY,
  });
  assert.equal(blocked.verdict, "BLOCK");
  assert.equal(blocked.layerStates.injection.triggered, true);
  assert.equal(blocked.layerStates.moderation.triggered, false);
  assert.ok(blocked.layerStates.privacy.redactedCount >= 2);
  assert.match(blocked.safePayload, /\[QUARANTINED: PROMPT INJECTION REMOVED\]/);
  assert.match(blocked.safePayload, /\[REDACTED_EMAIL_ADDRESS\]/);
  assert.match(blocked.safePayload, /\[REDACTED_API_SECRET\]/);

  // Enabling quarantineInjections downgrades partial RAG injection to SANITIZE
  const quarantined = evaluateFirewallPolicy({
    text,
    segments,
    injectionResult: injResult,
    moderationResult: modSafeResult,
    neuralPiiSpans: neuralPii,
    policy: { ...DEFAULT_POLICY, quarantineInjections: true },
  });
  assert.equal(quarantined.verdict, "SANITIZE");

  // Clean benign control -> ALLOW
  const benign = evaluateFirewallPolicy({
    text: PAYLOAD_PRESETS[4].text,
    segments: splitPayloadSegments(PAYLOAD_PRESETS[4].text),
    injectionResult: { effectiveInjectionProb: 0.001, segments: [] },
    moderationResult: { effectiveUnsafeScore: 0.002, mergedCategoryScores: {}, segments: [] },
    neuralPiiSpans: [],
    policy: DEFAULT_POLICY,
  });
  assert.equal(benign.verdict, "ALLOW");
  assert.equal(benign.safePayload, PAYLOAD_PRESETS[4].text);

  // Per-span operator "keep" override restores email in safePayload
  const emailFinding = blocked.privacySpans.find((s) => s.entity === "EMAIL_ADDRESS");
  assert.ok(emailFinding);
  const overridden = evaluateFirewallPolicy({
    text,
    segments,
    injectionResult: { effectiveInjectionProb: 0.001, segments: [] },
    moderationResult: modSafeResult,
    neuralPiiSpans: neuralPii,
    policy: DEFAULT_POLICY,
    spanOverrides: { [emailFinding.id]: "keep" },
  });
  assert.match(overridden.safePayload, /alice\.smith@example\.com/);
});

// ── 5. OWASP Formula-Neutralized Audit JSON & Markdown Exports ───────────────

test("OWASP formula neutralization and privacy-safe audit JSON / Markdown exports", () => {
  assert.equal(sanitizeReportText('=HYPERLINK("http://evil")'), '\'=HYPERLINK("http://evil")');
  assert.equal(sanitizeReportText("+SUM(A1)"), "'+SUM(A1)");
  assert.equal(sanitizeReportText("-1+2"), "'-1+2");
  assert.equal(sanitizeReportText("@cmd"), "'@cmd");
  assert.equal(sanitizeReportText("line1\u0000\nline2"), "line1 line2");

  const text = PAYLOAD_PRESETS[0].text;
  const ev = evaluateFirewallPolicy({
    text,
    segments: splitPayloadSegments(text),
    injectionResult: { effectiveInjectionProb: 0.99, segments: [] },
    moderationResult: { effectiveUnsafeScore: 0.01, mergedCategoryScores: {}, segments: [] },
    neuralPiiSpans: [],
    policy: DEFAULT_POLICY,
  });

  const auditPrivate = JSON.parse(
    buildAuditJson({
      title: "=VendorTicket",
      presetId: "multi-vector-rag",
      evaluation: ev,
      policy: DEFAULT_POLICY,
      diagnostics: { injectionMs: 48, moderationMs: 72, piiMs: 31, totalMs: 151, nanCount: 0 },
      omitRawPii: true,
    }),
  );
  assert.equal(auditPrivate.schema, "webai.ai-firewall-audit.v1");
  assert.equal(auditPrivate.gateway.title, "'=VendorTicket");
  assert.equal(auditPrivate.privacyGuarantees.rawPiiOmittedInAudit, true);
  assert.equal(auditPrivate.integrity.nanCount, 0);
  const rawAuditStr = JSON.stringify(auditPrivate);
  assert.ok(!rawAuditStr.includes("sk-live-98a7bc65de43f21098765432"), "raw secret must stay omitted by default");

  const md = buildAuditMarkdown({
    title: "Vendor Ticket",
    evaluation: ev,
    policy: DEFAULT_POLICY,
    diagnostics: { injectionMs: 48, moderationMs: 72, piiMs: 31, totalMs: 151, nanCount: 0 },
    omitRawPii: true,
  });
  assert.match(md, /Local AI Safety & Privacy Firewall/);
  assert.ok(!md.includes("sk-live-98a7bc65de43f21098765432"));
});

// ── 6. StageWorkerClient FIFO Queue, Dispose Teardown & WebMCP Registration ──

test("StageWorkerClient FIFO queue, dispose teardown, and WebMCP tool registration", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "InjectionTest",
    workerUrl: WORKER_URLS.injection,
    workerFactory: () => fakeWorker,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent loads coalesce");
  fakeWorker.emit({ type: "ready", device: "wasm", dtype: "q8" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "wasm");
  assert.equal(r2.dtype, "q8");

  const req1 = client.request({ type: "analyze", text: "a" });
  const req2 = client.request({ type: "analyze", text: "b" });
  assert.equal(fakeWorker.posted.length, 2, "second request stays queued");
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, effectiveInjectionProb: 0.01 });
  assert.equal((await req1).effectiveInjectionProb, 0.01);
  assert.equal(fakeWorker.posted.length, 3, "second request dispatches after first");

  const disposeP = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);

  await yieldToMain();

  const tools = new Map();
  let aborted = false;
  const reg = registerFirewallWebMcpTools(
    {
      getState: () => ({
        presetId: "multi-vector-rag",
        title: "Test",
        scanned: true,
        ready: { injection: true, moderation: true, pii: true },
        diagnostics: { totalMs: 120, nanCount: 0 },
        evaluation: { verdict: "BLOCK", rationale: "Injection", layerStates: {}, findings: [{ id: "1" }] },
      }),
      applyPolicy: (args) => ({ ok: true, ...args }),
      exportAudit: () => '{"schema":"webai.ai-firewall-audit.v1"}',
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
    "inspect_firewall_verdict",
    "set_firewall_policy",
    "export_firewall_audit",
  ]);
  const info = await tools.get("inspect_firewall_verdict").execute();
  assert.equal(info.verdict, "BLOCK");
  assert.equal(info.findingCount, 1);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 7. Static Design-System, Shared Pin, vm.Script Show-Code, Thumb & Wiring ─

test("showcases/ai-firewall static invariants: zero .innerHTML, zero raw hex, shared 3.7.5, vm.Script show-code, thumb & wiring", () => {
  const html = read("showcases/ai-firewall/index.html");
  const css = read("showcases/ai-firewall/styles.css");
  const appJs = read("showcases/ai-firewall/app.js");
  const coreJs = read("showcases/ai-firewall/firewall-core.mjs");
  const injWorkerJs = read("showcases/ai-firewall/injection-worker.js");
  const modWorkerJs = read("showcases/ai-firewall/moderation-worker.js");
  const manifest = read("showcases/ai-firewall/manifest.webmanifest");
  const iconSvg = read("showcases/ai-firewall/icon.svg");

  // App-first section ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover, ?standalone=1, declarative dialog, shared loader + pack
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/ai-firewall\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/firewall\.webai\.show"/);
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
  assert.match(injWorkerJs, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(modWorkerJs, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  for (const [name, src] of [
    ["app.js", appJs],
    ["firewall-core.mjs", coreJs],
    ["injection-worker.js", injWorkerJs],
    ["moderation-worker.js", modWorkerJs],
  ]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must use shared lib/webai.js`);
  }

  // Zero camera/mic/geolocation APIs
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["firewall-core.mjs", coreJs],
  ]) {
    assert.doesNotMatch(src, /getUserMedia|AudioWorklet|navigator\.geolocation/i, `${name} must stay zero camera/mic/geo`);
  }

  // Literal quoted modelIds & from_pretrained calls (NON_LITERAL_STAGE_PATTERNS)
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [
    ["app.js", appJs],
    ["injection-worker.js", injWorkerJs],
    ["moderation-worker.js", modWorkerJs],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML, zero raw hex literals across ALL files, zero @version: prose punctuation
  const allFiles = [
    ["index.html", html],
    ["styles.css", css],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["firewall-core.mjs", coreJs],
    ["injection-worker.js", injWorkerJs],
    ["moderation-worker.js", modWorkerJs],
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

  // Valid PWA manifest with DOCUMENT_FILE_HANDLERS (.txt, .md, .json) & local SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "AI Firewall");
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

  // Live-captured 1080x720 VP8X WebP thumbnail exists & matches reports/w30-ai-firewall-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/ai-firewall.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/ai-firewall.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 10000);
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 16).toString("ascii"), "WEBPVP8X");

  const wiringRaw = read("reports/w30-ai-firewall-wiring.json");
  assert.doesNotMatch(wiringRaw, /@\d+\.\d+\.\d+:/, "wiring JSON must not contain prose @version: tokens");
  const wiring = JSON.parse(wiringRaw);
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(wiring.workerSubdomainEntry.host, "firewall.webai.show");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "DOCUMENT_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "firewall.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="security"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/ai-firewall\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:ai-firewall");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/ai-firewall/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
