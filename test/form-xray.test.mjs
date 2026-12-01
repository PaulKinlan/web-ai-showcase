// Comprehensive browser-free unit & structural contract tests for
// /showcases/form-xray/ (Signature Showcase #34: Form X-Ray — Browser Autofill Inspector & Zero-Egress PII Scrubber).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  areAutofillTokensCompatible,
  auditFieldPrediction,
  buildAuditReportJson,
  buildFieldTokenParts,
  buildMozillaFeatureString,
  COMBINED_PACK_SIZE_MB,
  computeFormAuditSummary,
  detectCrossStageLeaks,
  extractAutocompleteCoreToken,
  FIREFOX_AUTOFILL_LABELS,
  FORM_PRESETS,
  generateFixedFormHtml,
  getFormPreset,
  mapFirefoxLabelToWhatwg,
  parseFormHtmlSafe,
  redactPayloadWithSpans,
  sanitizeReportText,
  serializeFormPayload,
  splitCamelCase,
  STAGE1_MODEL_ID,
  STAGE1_NUM_LABELS,
  STAGE1_SIZE_MB,
  STAGE2_MODEL_ID,
  STAGE2_NUM_LABELS,
  STAGE2_SIZE_MB,
} from "../showcases/form-xray/form-xray-core.mjs";
import {
  isDisposedError,
  registerFormXrayWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/form-xray/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/form-xray");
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

// ── 1. Grounded Model Budgets, 66-Class Firefox Taxonomy & WHATWG Mapping ────

test("grounded CPU WASM budgets, exact 66-class Firefox taxonomy, and WHATWG autocomplete mappings", () => {
  assert.equal(STAGE1_MODEL_ID, "Mozilla/tinybert-address-autofill");
  assert.equal(STAGE2_MODEL_ID, "onnx-community/nym-pii-multilingual-ONNX");
  assert.equal(STAGE1_NUM_LABELS, 66);
  assert.equal(Object.keys(FIREFOX_AUTOFILL_LABELS).length, 66);
  assert.equal(STAGE2_NUM_LABELS, 81);
  assert.equal(COMBINED_PACK_SIZE_MB, Number((STAGE1_SIZE_MB + STAGE2_SIZE_MB).toFixed(2)));
  assert.equal(COMBINED_PACK_SIZE_MB, 211.51);

  const zipInfo = mapFirefoxLabelToWhatwg("postal-code");
  assert.equal(zipInfo.whatwgToken, "postal-code");
  assert.equal(zipInfo.recommendedType, "text");
  assert.equal(zipInfo.recommendedInputmode, "numeric");
  assert.equal(zipInfo.avoidNumberType, true);

  const cscInfo = mapFirefoxLabelToWhatwg("cc-csc");
  assert.equal(cscInfo.whatwgToken, "cc-csc");
  assert.equal(cscInfo.avoidPasswordType, true);
  assert.equal(cscInfo.avoidNumberType, true);

  const extStreet = mapFirefoxLabelToWhatwg("address-streetname");
  assert.equal(extStreet.whatwgToken, "address-line1");
  assert.equal(extStreet.isMozillaExtension, true);

  const otherInfo = mapFirefoxLabelToWhatwg("other");
  assert.equal(otherInfo.whatwgToken, null);
  assert.equal(otherInfo.piiSensitive, false);

  const ac = extractAutocompleteCoreToken("shipping address-line1");
  assert.equal(ac.sectionPrefix, "shipping");
  assert.equal(ac.core, "address-line1");
  assert.equal(ac.isOff, false);
  assert.equal(extractAutocompleteCoreToken("off").isOff, true);
  assert.equal(areAutofillTokensCompatible("street-address", "address-line1", "address-line1"), true);
  assert.equal(areAutofillTokensCompatible("name", "organization", "organization"), false);
});

// ── 2. Safe Inert HTML Form Parser & XSS Sanitization ────────────────────────

test("presets parse cleanly and untrusted HTML strips scripts, inline handlers, and javascript: URLs", () => {
  assert.equal(FORM_PRESETS.length, 4);
  assert.equal(getFormPreset("unknown").id, "broken-checkout");
  for (const preset of FORM_PRESETS) {
    const parsed = parseFormHtmlSafe(preset.html, preset.sampleValues);
    assert.ok(parsed.fields.length >= 6, `preset ${preset.id} should have >= 6 fields`);
    assert.equal(parsed.sanitized.scriptsStripped, 0);
  }

  const malicious = `
    <form action="javascript:alert(1)" method="GET" onsubmit="steal()">
      <script>window.pwned = true;</script>
      <iframe src="https://evil.example"></iframe>
      <label for="z" onmouseover="x()">ZIP Code</label>
      <input id="z" name="zip" type="number" onclick="evil()" value="02138">
      <button type="submit">Go</button>
    </form>
  `;
  const parsed = parseFormHtmlSafe(malicious);
  assert.equal(parsed.action, "/submit");
  assert.equal(parsed.method, "get");
  assert.equal(parsed.sanitized.scriptsStripped, 2);
  assert.equal(parsed.sanitized.handlersStripped, 3);
  assert.equal(parsed.sanitized.unsafeUrlsStripped, 1);
  assert.equal(parsed.fields.length, 1);
  assert.equal(parsed.fields[0].id, "z");
  assert.equal(parsed.fields[0].label, "ZIP Code");
  assert.equal(parsed.fields[0].value, "02138");
});

// ── 3. Mozilla TinyBERT Normalizer (a-c-* + bb/aa Context) ───────────────────

test("Mozilla TinyBERT feature normalizer splits camelCase and toggles a-c-* & bb/aa context", () => {
  assert.equal(splitCamelCase("billingPostalCode_v2"), "billing postal code v2");
  const fields = [
    { id: "fname", name: "firstName", type: "text", label: "First name", placeholder: "", autocomplete: "" },
    { id: "lname", name: "lastName", type: "text", label: "Last name", placeholder: "", autocomplete: "family-name" },
    { id: "zip", name: "postalCode", type: "number", label: "ZIP", placeholder: "02138", autocomplete: "off" },
  ];

  const withAll = buildMozillaFeatureString(fields, 1, { includeAutocomplete: true, includeContext: true });
  assert.equal(withAll.acToken, "a-c-family-name");
  assert.ok(withAll.prevTokens.some((t) => t === "bbfirst"));
  assert.ok(withAll.nextTokens.some((t) => t === "aazip"));
  assert.ok(withAll.text.includes("a-c-family-name"));

  const blind = buildMozillaFeatureString(fields, 1, { includeAutocomplete: false, includeContext: true });
  assert.equal(blind.acToken, null);
  assert.ok(!blind.text.includes("a-c-family-name"));

  const noCtx = buildMozillaFeatureString(fields, 1, { includeAutocomplete: true, includeContext: false });
  assert.deepEqual(noCtx.prevTokens, []);
  assert.deepEqual(noCtx.nextTokens, []);

  // autocomplete="off" never emits a-c-off
  const zipParts = buildFieldTokenParts(fields[2], { includeAutocomplete: true });
  assert.equal(zipParts.acToken, null);
});

// ── 4. Autofill Audit Engine & Fixed Semantic HTML Generation ────────────────

test("auditFieldPrediction detects broken autocomplete, type=number ZIP, missing label, GET PII, and generates fixed HTML", () => {
  const preset = getFormPreset("broken-checkout");
  const parsed = parseFormHtmlSafe(preset.html, preset.sampleValues);
  const fakePreds = {
    fname: { label: "given-name", score: 0.99 },
    lname: { label: "family-name", score: 0.99 },
    user_email: { label: "email", score: 0.99 },
    addr1: { label: "street-address", score: 0.98 },
    city: { label: "address-level2", score: 0.99 },
    zip: { label: "postal-code", score: 0.999 },
    cc_number: { label: "cc-number", score: 0.99 },
    cvv: { label: "cc-csc", score: 0.998 },
    promo_code: { label: "other", score: 0.999 },
  };
  const audits = {};
  parsed.fields.forEach((f, idx) => {
    audits[f.key] = auditFieldPrediction(f, fakePreds[f.key], { isLastField: idx === parsed.fields.length - 1 });
  });

  assert.equal(audits.city.status, "valid");
  assert.equal(audits.fname.status, "missing");
  assert.equal(audits.lname.status, "error");
  assert.ok(audits.lname.issues.some((i) => i.code === "autocomplete-off-sabotage"));
  assert.ok(audits.user_email.issues.some((i) => i.code === "missing-label"));
  assert.ok(audits.zip.issues.some((i) => i.code === "number-type-antipattern"));
  assert.ok(audits.cvv.issues.some((i) => i.code === "password-type-csc"));
  assert.equal(audits.promo_code.status, "other");

  const summary = computeFormAuditSummary(parsed, audits);
  assert.equal(summary.validCount, 1);
  assert.equal(summary.otherCount, 1);
  assert.ok(summary.totalIssues >= 9);

  const fixed = generateFixedFormHtml(parsed, audits);
  assert.match(fixed.html, /autocomplete="given-name"/);
  assert.match(fixed.html, /autocomplete="postal-code" inputmode="numeric"/);
  assert.match(fixed.html, /id="user_email"[^>]*type="email" autocomplete="email"/);
  assert.match(fixed.html, /<label for="user_email">Email address<\/label>/);
  assert.ok(fixed.changes.length >= 10);

  // GET form PII exposure check
  const saas = parseFormHtmlSafe(getFormPreset("saas-onboarding").html);
  const saasAudits = {
    fullName: auditFieldPrediction(saas.fields[0], { label: "name", score: 0.99 }),
  };
  const saasSummary = computeFormAuditSummary(saas, saasAudits);
  assert.ok(saasSummary.formIssues.some((i) => i.code === "get-method-pii"));
  assert.match(generateFixedFormHtml(saas, saasAudits).html, /method="post"/);
});

// ── 5. Payload Serialization, PII Redaction, Shadow Leaks & OWASP JSON ───────

test("payload serialization, PII redaction policies, shadow PII leakage detection, and OWASP-safe report", () => {
  const preset = getFormPreset("broken-checkout");
  const parsed = parseFormHtmlSafe(preset.html, preset.sampleValues);
  const jsonPayload = serializeFormPayload(parsed.fields, preset.sampleValues, "json");
  assert.ok(jsonPayload.includes("elena.morales@northwind.example"));
  assert.ok(serializeFormPayload(parsed.fields, preset.sampleValues, "urlencoded").includes("postalCode=02138"));
  assert.ok(serializeFormPayload(parsed.fields, preset.sampleValues, "telemetry").includes("First name: Elena"));

  const emailIdx = jsonPayload.indexOf("elena.morales@northwind.example");
  const phoneIdx = jsonPayload.indexOf("+1 415-555-0192");
  const spans = [
    { start: emailIdx, end: emailIdx + 31, type: "EMAIL", text: "elena.morales@northwind.example", score: 0.99 },
    { start: phoneIdx, end: phoneIdx + 15, type: "PHONE", text: "+1 415-555-0192", score: 0.97 },
  ];

  const masked = redactPayloadWithSpans(jsonPayload, spans, { policy: "mask" });
  assert.equal(masked.redactedCount, 2);
  assert.ok(masked.redactedText.includes("[EMAIL]") && !masked.redactedText.includes("elena.morales@northwind.example"));

  const pseudo = redactPayloadWithSpans(jsonPayload, spans, { policy: "pseudonym" });
  assert.ok(pseudo.redactedText.includes("alex.taylor@redacted.example"));

  const hashed = redactPayloadWithSpans(jsonPayload, spans, { policy: "hash" });
  assert.match(hashed.redactedText, /\[EMAIL#[0-9a-f]{4}\]/);

  // Cross-stage leak: promo_code is classified as `other` by Stage 1, yet contains PHONE detected by Stage 2
  const leaks = detectCrossStageLeaks(
    parsed,
    preset.sampleValues,
    { user_email: { label: "email" }, promo_code: { label: "other" } },
    spans,
  );
  assert.equal(leaks.length, 1);
  assert.equal(leaks[0].fieldKey, "promo_code");
  assert.deepEqual(leaks[0].entityTypes, ["PHONE"]);

  // OWASP formula neutralization + schema check
  assert.equal(sanitizeReportText('=CMD("calc")'), '\'=CMD("calc")');
  assert.equal(sanitizeReportText("+SUM(A1:A2)"), "'+SUM(A1:A2)");
  const report = JSON.parse(
    buildAuditReportJson({
      presetId: "=InjectedPreset",
      parsedForm: parsed,
      stage1ByKey: { zip: { label: "postal-code", score: 0.999 } },
      auditsByKey: {},
      summary: { readinessPct: 25, validCount: 1, missingCount: 3, errorCount: 4, otherCount: 1, totalIssues: 9 },
      stage2Result: { spans },
      crossStageLeaks: leaks,
      redactionPolicy: "mask",
      fixedHtml: "<form></form>",
      diagnostics: { stage1Ms: 22, stage1Nan: 0, stage2Ms: 410, stage2Nan: 0 },
    }),
  );
  assert.equal(report.schema, "webai.form-xray-report.v1");
  assert.equal(report.sourcePreset, "'=InjectedPreset");
  assert.equal(report.models.stage1AutofillXray.id, STAGE1_MODEL_ID);
  assert.equal(report.models.stage2PayloadPiiScrubber.id, STAGE2_MODEL_ID);
  assert.equal(report.summary.crossStageLeakCount, 1);
});

// ── 6. FIFO StageWorkerClient Lifecycle & WebMCP Tool Registration ───────────

test("StageWorkerClient coalesces loads, serializes FIFO ops, disposes cleanly, and WebMCP tools register", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "TestAutofill",
    workerUrl: WORKER_URLS.autofill,
    workerFactory: () => fakeWorker,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent load() calls must coalesce");
  fakeWorker.emit({ type: "ready", device: "wasm" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "wasm");
  assert.equal(r2.device, "wasm");

  const req1 = client.request({ type: "classifyBatch", items: [] });
  const req2 = client.request({ type: "classifyBatch", items: [] });
  assert.equal(fakeWorker.posted.length, 2, "second request stays queued while first runs");
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, results: [] });
  await req1;
  assert.equal(fakeWorker.posted.length, 3, "second request dispatches once first settles");

  const disposeP = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  // WebMCP imperative registration + AbortController teardown
  const tools = new Map();
  let aborted = false;
  const fakeContext = {
    registerTool(def, { signal }) {
      tools.set(def.name, def);
      signal.addEventListener("abort", () => {
        aborted = true;
      });
    },
  };
  const reg = registerFormXrayWebMcpTools(
    {
      getState: () => ({
        presetId: "broken-checkout",
        parsedForm: { method: "post", fields: [1, 2] },
        ready: { autofill: true, pii: false },
        summary: { readinessPct: 50 },
        crossStageLeaks: [],
        stage2Result: null,
      }),
      loadFormOrPreset: ({ presetId }) => ({ ok: true, presetId }),
      exportReport: () => ({ reportJson: "{}", fixedHtml: "<form></form>" }),
    },
    fakeContext,
  );
  assert.deepEqual(reg.registered, [
    "inspect_form_xray_audit",
    "load_form_preset",
    "export_form_audit_report",
  ]);
  const info = await tools.get("inspect_form_xray_audit").execute();
  assert.equal(info.presetId, "broken-checkout");
  assert.equal(info.stage1Ready, true);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 7. Static Design-System, Zero-Hex, Zero-.innerHTML, Show-Code, Thumb & Wiring ─

test("showcases/form-xray static invariants: app-first, zero .innerHTML, zero hex, zero 999px, show-code, thumb & wiring", () => {
  const html = read("showcases/form-xray/index.html");
  const css = read("showcases/form-xray/styles.css");
  const appJs = read("showcases/form-xray/app.js");
  const coreJs = read("showcases/form-xray/form-xray-core.mjs");
  const workerJs = read("showcases/form-xray/autofill-worker.js");
  const manifest = read("showcases/form-xray/manifest.webmanifest");
  const iconSvg = read("showcases/form-xray/icon.svg");

  // App-first section ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone PWA popover, ?standalone=1, shared libraries, dialog
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/form-xray\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/forms\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(html, /modern-web-guidance consulted/);

  // Zero duplicated CDN URLs inside showcase files (uses shared ../../lib/webai.js + sibling worker)
  for (const [name, src] of [["app.js", appJs], ["form-xray-core.mjs", coreJs], ["autofill-worker.js", workerJs]]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not hardcode CDN URLs`);
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
  }
  assert.doesNotMatch(html, /\.innerHTML\b/, "index.html must not use .innerHTML");
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // NON_LITERAL_STAGE_PATTERNS compliance
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [["app.js", appJs], ["form-xray-core.mjs", coreJs], ["autofill-worker.js", workerJs]]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero raw hex literals anywhere in CSS, HTML, manifest, SVG, or JS (ignore non-hex #id references via strict 3/4/6/8 boundary)
  for (const [name, src] of [["styles.css", css], ["manifest.webmanifest", manifest], ["icon.svg", iconSvg]]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }
  assert.doesNotMatch(html, /#[0-9a-fA-F]{3,8}\b/, "index.html must not contain raw hex literals");
  assert.doesNotMatch(appJs, /#[0-9a-fA-F]{3,8}\b/, "app.js must not contain raw hex literals");
  assert.doesNotMatch(workerJs, /#[0-9a-fA-F]{3,8}\b/, "autofill-worker.js must not contain raw hex literals");

  // CSS invariants: zero dashed borders, zero 999px pill soup, zero --ok/--err, mandatory [hidden] rule
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill bloat");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest & SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Form X-Ray");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["text/html"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file with valid data-lines bounds
  const panels = [
    ...html.matchAll(/<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(panels.length >= 4, `expected >= 4 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const totalLines = readFileSync(abs, "utf8").split("\n").length;
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(
      start >= 1 && end >= start && end <= totalLines,
      `invalid data-lines ${start}-${end} for ${src} (${totalLines} lines)`,
    );
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w27-form-xray-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/form-xray.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/form-xray.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000, "form-xray.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w27-form-xray-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w27-form-xray-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.usesTransformers432, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.wranglerRoute.pattern, "forms.webai.show");
  assert.equal(wiring.workerSubdomainEntry.host, "forms.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/form-xray\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:form-xray");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);
  assert.equal(wiring.openaiPrivacyFilterProbe.status, "fallback-to-nym-pii");

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/form-xray/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
