// Comprehensive unit, 66-class softmax/logit decoding, Firefox v0.2.2 attribute normalization,
// field-signal ablation deltas, inert XSS-safe HTML parsing, semantic HTML patch generation,
// hostile/multilingual evaluation, 2-stage Autofill x PII shadow-leak fusion, OWASP CSV export,
// mocked worker FIFO + Pause/Resume/Cancel/Dispose lifecycle, NON_LITERAL_STAGE_PATTERNS,
// vm.Script-balanced show-code slices, CSS/DOM hygiene, and conformance/critique schema tests
// for models/tinybert-address-autofill/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

import {
  areAutofillTokensCompatible,
  auditFieldPrediction,
  BASICS_PRESETS,
  buildFieldSignature,
  buildFormFieldFeatureString,
  CATALOGUE_SIZE_MB,
  COMBINED_SIZE_MB,
  combineAutofillAndPii,
  computeAblationDelta,
  computeFormAuditSummary,
  csvCell,
  decodeAutofillLogits,
  evaluateWildProbe,
  FIREFOX_AUTOFILL_LABELS,
  formatExportCsv,
  formatExportJson,
  generateFixedFormHtml,
  LOADED_MODEL_ID,
  mapFirefoxLabelToWhatwg,
  MODEL_LICENSE,
  MODEL_LICENSE_SPDX,
  MULTI_MODEL_PRESETS,
  NUM_LABELS,
  OVERVIEW_PRESETS,
  parseFormHtmlSafe,
  PIPELINE_TASK,
  PRACTICAL_PRESETS,
  splitCamelCase,
  STAGE2_DTYPE,
  STAGE2_LICENSE,
  STAGE2_LOADED_ID,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM_ID,
  UPSTREAM_MODEL_ID,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WASM_TOTAL_BYTES,
  WASM_WEIGHTS_BYTES,
  WILD_ROBUSTNESS_PROBES,
} from "../models/tinybert-address-autofill/autofill-core.mjs";
import {
  isDisposedError,
  SiblingBertPiiClient,
  TinyBertAutofillEngine,
  validateTextUploadFile,
} from "../models/tinybert-address-autofill/autofill-client.js";
import {
  computeSuiteHash,
  validateCritique,
  validateSuite,
} from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "tinybert-address-autofill");

const HTML_ROUTES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function stripCommentsAndStrings(src) {
  let out = "";
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    const nxt = src[i + 1];
    if (ch === "/" && nxt === "/") {
      while (i < src.length && src[i] !== "\n") {
        out += " ";
        i++;
      }
    } else if (ch === "/" && nxt === "*") {
      out += "  ";
      i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) {
        out += "  ";
        i += 2;
      }
    } else {
      out += ch;
      i++;
    }
  }
  return out;
}

// ── 1. Model Metadata & Exact 66-Class Taxonomy ──────────────────────────────

test("model metadata and 66-class Firefox taxonomy match verified HF API config.json", () => {
  assert.equal(UPSTREAM_MODEL_ID, "rolf-mozilla/tinybert-address-autofill");
  assert.equal(LOADED_MODEL_ID, "rolf-mozilla/tinybert-address-autofill");
  assert.equal(PIPELINE_TASK, "text-classification");
  assert.equal(MODEL_LICENSE, "MPL-2.0");
  assert.equal(MODEL_LICENSE_SPDX, "mpl-2.0");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_WEIGHTS_BYTES, 14_601_388);
  assert.equal(WASM_TOTAL_BYTES, 15_318_522);
  assert.equal(WASM_SIZE_MB, 15.32);
  assert.equal(CATALOGUE_SIZE_MB, 15.3);
  assert.equal(NUM_LABELS, 66);
  assert.equal(Object.keys(FIREFOX_AUTOFILL_LABELS).length, 66);
  assert.equal(FIREFOX_AUTOFILL_LABELS[1], "other");
  assert.equal(FIREFOX_AUTOFILL_LABELS[2], "given-name");
  assert.equal(FIREFOX_AUTOFILL_LABELS[25], "postal-code");
  assert.equal(FIREFOX_AUTOFILL_LABELS[45], "email");
  assert.equal(FIREFOX_AUTOFILL_LABELS[56], "cc-number");
  assert.equal(FIREFOX_AUTOFILL_LABELS[66], "loginname");

  assert.equal(STAGE2_UPSTREAM_ID, "gravitee-io/bert-small-pii-detection");
  assert.equal(STAGE2_LOADED_ID, "onnx-community/bert-small-pii-detection-ONNX");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_SIZE_MB, 28.75);
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(COMBINED_SIZE_MB, 44.07);

  assert.equal(OVERVIEW_PRESETS.length, 6);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(PRACTICAL_PRESETS.length, 3);
  assert.equal(WILD_ROBUSTNESS_PROBES.length, 10);
  assert.equal(MULTI_MODEL_PRESETS.length, 3);
});

// ── 2. Softmax / Raw Logit Decoder & Direct Index Alignment ──────────────────

test("decodeAutofillLogits computes stable softmax, maps id2label directly, and counts real NaNs", () => {
  const logits = new Float32Array(66).fill(-2.0);
  logits[0] = -1.4; // unassigned slot 0
  logits[25] = 11.2; // postal-code
  logits[18] = 5.2; // address-level2
  logits[1] = 3.1; // other

  const decoded = decodeAutofillLogits(logits, FIREFOX_AUTOFILL_LABELS, { topK: 5 });
  assert.equal(decoded.nanCount, 0);
  assert.equal(decoded.numLogits, 66);
  assert.equal(decoded.best.label, "postal-code");
  assert.equal(decoded.best.index, 25);
  assert.ok(decoded.best.score > 0.99);
  assert.equal(decoded.runnerUp.label, "address-level2");
  assert.equal(decoded.logitMargin, 6.0);
  assert.equal(decoded.allScores[0].isSlot0, true);
  assert.ok(decoded.entropyBits >= 0 && decoded.entropyBits < 0.2);

  // Confirm NaN counting is honest
  const badLogits = new Float32Array(66).fill(0);
  badLogits[45] = Number.NaN;
  badLogits[2] = 6.0;
  const nanDecoded = decodeAutofillLogits(badLogits, FIREFOX_AUTOFILL_LABELS, { topK: 3 });
  assert.equal(nanDecoded.nanCount, 1);
  assert.equal(nanDecoded.best.label, "given-name");
});

// ── 3. Firefox v0.2.2 Normalizer & Ablation Delta ────────────────────────────

test("buildFieldSignature, buildFormFieldFeatureString, and computeAblationDelta handle toggles & context", () => {
  assert.equal(splitCamelCase("shippingPostalCode_v2"), "shipping postal code v2");

  const field = {
    label: "Name on credit card",
    name: "payerFull",
    id: "cc_holder",
    placeholder: "Jane M. Doe",
    type: "text",
    autocomplete: "off",
  };

  // Generic type="text" and autocomplete="off" are omitted per Firefox v0.2.2 normalization
  const full = buildFieldSignature(field);
  assert.equal(full.text, "cc holder payer full jane m doe name on credit card");
  assert.equal(full.acToken, null);

  // Drop label + placeholder -> only id & name remain
  const noLabel = buildFieldSignature(field, { includeLabel: false, includePlaceholder: false });
  assert.equal(noLabel.text, "cc holder payer full");

  // All disabled -> clean "other" fallback
  const empty = buildFieldSignature(field, {
    includeLabel: false,
    includeName: false,
    includeId: false,
    includePlaceholder: false,
    includeType: false,
    includeAutocomplete: false,
  });
  assert.equal(empty.text, "other");
  assert.equal(empty.isEmptyFallback, true);

  // Adjacent bb / aa context tokens
  const ctx = buildFormFieldFeatureString(
    [
      { label: "First name", name: "", id: "", placeholder: "", type: "text", autocomplete: "" },
      { label: "Email", name: "userEmail", id: "", placeholder: "", type: "email", autocomplete: "email" },
      { label: "ZIP code", name: "", id: "", placeholder: "", type: "text", autocomplete: "" },
    ],
    1,
    { includeContext: true },
  );
  assert.ok(ctx.text.includes("a-c-email"));
  assert.ok(ctx.text.includes("bbfirst"));
  assert.ok(ctx.text.includes("aazip"));

  // Ablation delta detects class flip cleanly
  const l1 = new Float32Array(66).fill(-2);
  l1[52] = 10.5; // cc-name
  l1[56] = 4.0;
  const l2 = new Float32Array(66).fill(-2);
  l2[56] = 9.9; // cc-number
  l2[52] = 5.7;
  const d1 = decodeAutofillLogits(l1);
  const d2 = decodeAutofillLogits(l2);
  const delta = computeAblationDelta(d1, d2, "cc-name");
  assert.equal(delta.classFlipped, true);
  assert.equal(delta.baselineLabel, "cc-name");
  assert.equal(delta.ablatedLabel, "cc-number");
  assert.ok(delta.probDelta < -0.9);
  assert.ok(delta.logitDelta < -4.0);
});

// ── 4. Inert XSS-Safe HTML Parser, Form Auditor & Fixed HTML Generator ───────

test("parseFormHtmlSafe neutralizes XSS/handlers/javascript URLs and generates fixed semantic HTML", () => {
  const hostile = `<form action="javascript:alert(1)" method="GET" onsubmit="evil()">
    <script>window.__xss = true;</script>
    <label for="zip">Postal code</label>
    <input id="zip" name="postalCode" type="number" autocomplete="off" onfocus="steal()" placeholder="02138" required>
    <input id="mail" name="email" type="text" placeholder="Email address">
    <button type="submit">Pay</button>
  </form>`;

  const parsed = parseFormHtmlSafe(hostile);
  assert.equal(parsed.method, "get");
  assert.equal(parsed.action, "/submit");
  assert.equal(parsed.sanitized.scriptsStripped, 1);
  assert.equal(parsed.sanitized.handlersStripped, 2);
  assert.equal(parsed.sanitized.unsafeUrlsStripped, 1);
  assert.equal(parsed.fields.length, 2);

  const audits = {
    zip: auditFieldPrediction(parsed.fields[0], { label: "postal-code", score: 0.99, logit: 11.2 }),
    mail: auditFieldPrediction(parsed.fields[1], { label: "email", score: 0.98, logit: 10.4 }, { isLastField: true }),
  };
  assert.equal(audits.zip.status, "error");
  assert.ok(audits.zip.issues.some((i) => i.code === "number-type-antipattern"));
  assert.ok(audits.zip.issues.some((i) => i.code === "autocomplete-off-sabotage"));
  assert.equal(audits.mail.status, "error");
  assert.ok(audits.mail.issues.some((i) => i.code === "missing-label"));

  const summary = computeFormAuditSummary(parsed, audits);
  assert.equal(summary.errorCount, 2);
  assert.equal(summary.formIssues.length, 1);
  assert.equal(summary.formIssues[0].code, "get-method-pii");

  const fixed = generateFixedFormHtml(parsed, audits);
  assert.ok(fixed.html.includes('method="post"'));
  assert.ok(fixed.html.includes('autocomplete="postal-code"'));
  assert.ok(fixed.html.includes('inputmode="numeric"'));
  assert.ok(fixed.html.includes('type="email"'));
  assert.ok(fixed.html.includes('<label for="mail">Email address</label>'));
  assert.ok(!fixed.html.includes("javascript:"));
  assert.ok(!fixed.html.includes("onfocus"));
});

// ── 5. Wild Evaluation, 2-Stage Shadow PII Fusion & OWASP CSV ────────────────

test("evaluateWildProbe, combineAutofillAndPii, and OWASP csvCell behave accurately", () => {
  assert.equal(areAutofillTokensCompatible("street-address", "address-line1", "address-line1"), true);
  assert.equal(mapFirefoxLabelToWhatwg("vat-number").whatwgToken, null);
  assert.equal(mapFirefoxLabelToWhatwg("apartment").whatwgToken, "address-line2");

  const logits = new Float32Array(66).fill(-2);
  logits[12] = 9.5; // street-address
  logits[14] = 8.0; // address-line1
  const decoded = decodeAutofillLogits(logits);
  const ev = evaluateWildProbe(WILD_ROBUSTNESS_PROBES[3], decoded); // expected address-line1, acceptable includes street-address
  assert.equal(ev.exactMatch, false);
  assert.equal(ev.closeMatch, true);
  assert.equal(ev.outcome, "close");

  // Shadow PII leak inside non-autofill "other" field
  const shadow = combineAutofillAndPii(
    { key: "promo_code", name: "promoCode", id: "promo_code" },
    { status: "other", predictedLabel: "other", statusText: "Non-autofill (other)", issues: [] },
    { spans: [{ type: "PHONE_NUMBER", score: 0.96, start: 0, end: 12 }] },
    { formMethod: "post" },
  );
  assert.equal(shadow.isShadowPii, true);
  assert.equal(shadow.severity, "bad");
  assert.equal(shadow.verdict, "Critical: Shadow PII Leak");

  // OWASP formula neutralization
  assert.equal(csvCell('=HYPERLINK("https://evil.test","x")'), `"'=HYPERLINK(""https://evil.test"",""x"")"`);
  assert.equal(csvCell(" +SUM(A1:A2)"), "' +SUM(A1:A2)");
  assert.equal(csvCell("-2+3"), "'-2+3");
  assert.equal(csvCell("@cmd"), "'@cmd");
  const csv = formatExportCsv(["col"], [["=CMD()"]]);
  assert.ok(csv.includes("'=CMD()"));
  assert.equal(JSON.parse(formatExportJson({ ok: 1 })).ok, 1);

  // File validation rejects executables
  assert.equal(validateTextUploadFile({ name: "bad.exe", type: "application/x-msdownload", size: 128 }).ok, false);
  assert.equal(validateTextUploadFile({ name: "checkout.html", type: "text/html", size: 512 }).ok, true);
});

// ── 6. Mocked Worker FIFO, Pause/Resume/Cancel & Dispose Lifecycle ───────────

test("TinyBertAutofillEngine & SiblingBertPiiClient serialize FIFO, pause/resume/cancel, and tag dispose errors", async () => {
  class FakeWorker {
    constructor() {
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
    }
    addEventListener(type, fn) {
      const list = this.listeners.get(type) || [];
      list.push(fn);
      this.listeners.set(type, list);
    }
    emit(type, data) {
      for (const fn of this.listeners.get(type) || []) fn({ data });
    }
    postMessage(msg) {
      this.posted.push(msg);
      if (msg.type === "load") {
        queueMicrotask(() =>
          this.emit("message", { type: "ready", device: "wasm", dtype: "q8", sizeMB: 15.32, numLabels: 66 }),
        );
      }
    }
    terminate() {
      this.terminated = true;
    }
  }

  let w1 = null;
  const engine = new TinyBertAutofillEngine({
    workerFactory: () => {
      w1 = new FakeWorker();
      return w1;
    },
  });
  const info = await engine.load();
  assert.equal(info.numLabels, 66);

  const p1 = engine.classify("zip");
  const p2 = engine.classify("email");
  assert.equal(w1.posted.filter((m) => m.type === "classify").length, 1);

  const firstId = w1.posted.find((m) => m.type === "classify").id;
  w1.emit("message", { type: "result", id: firstId, ms: 2.1, decoded: { best: { label: "postal-code", score: 0.99 } } });
  const r1 = await p1;
  assert.equal(r1.decoded.best.label, "postal-code");
  assert.equal(w1.posted.filter((m) => m.type === "classify").length, 2);

  // Batch pause/resume/cancel command forwarding
  const secondId = w1.posted.filter((m) => m.type === "classify")[1].id;
  w1.emit("message", { type: "result", id: secondId, ms: 1.9, decoded: { best: { label: "email", score: 0.99 } } });
  await p2;

  const batchP = engine.classifyBatch([{ key: "a", text: "zip" }]);
  assert.equal(engine.pauseActiveBatch(), true);
  assert.equal(engine.resumeActiveBatch(), true);
  assert.equal(engine.cancelActiveBatch(), true);
  assert.ok(w1.posted.some((m) => m.type === "pauseBatch"));
  assert.ok(w1.posted.some((m) => m.type === "resumeBatch"));
  assert.ok(w1.posted.some((m) => m.type === "cancelBatch"));

  engine.dispose();
  assert.equal(w1.terminated, true);
  await assert.rejects(batchP, (err) => isDisposedError(err));

  // Stage 2 SiblingBertPiiClient independent lifecycle check
  let w2 = null;
  const pii = new SiblingBertPiiClient({
    workerFactory: () => {
      w2 = new FakeWorker();
      return w2;
    },
  });
  await pii.load();
  const ap = pii.analyze("elena@northwind.example");
  pii.dispose();
  assert.equal(w2.terminated, true);
  await assert.rejects(ap, (err) => isDisposedError(err));
});

// ── 7. Static Hygiene, Show-Code Balance, NON_LITERAL_STAGE_PATTERNS & Schemas

test("all 5 routes, worker, client, CSS, show-code slices, and schemas pass static contracts", () => {
  const jsFiles = ["worker.js", "autofill-core.mjs", "autofill-client.js"];
  for (const rel of [...HTML_ROUTES, ...jsFiles]) {
    const full = path.join(MODEL_DIR, rel);
    assert.ok(fs.existsSync(full), `Missing owned file: ${rel}`);
    const src = fs.readFileSync(full, "utf8");
    assert.equal(src.includes(".innerHTML"), false, `Forbidden .innerHTML in ${rel}`);
    assert.equal(src.includes(".outerHTML"), false, `Forbidden .outerHTML in ${rel}`);
    assert.equal(src.includes("insertAdjacentHTML"), false, `Forbidden insertAdjacentHTML in ${rel}`);
    assert.equal(/@\d+\.\d+\.\d+:/.test(src), false, `Forbidden @version: punctuation in ${rel}`);
    // Ensure zero raw hex in HTML/JS (icon.svg is excluded)
    assert.equal(/#[0-9a-f]{3,8}\b/i.test(src), false, `Raw hex literal found in ${rel}`);

    const clean = stripCommentsAndStrings(src);
    for (const pat of NON_LITERAL_STAGE_PATTERNS) {
      pat.lastIndex = 0;
      const hit = pat.exec(clean);
      assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS match (${pat}) in ${rel}: ${hit?.[0]}`);
    }
  }

  // Worker must import shared ../../lib/webai.js (Transformers.js 3.7.5) — zero local CDN pin override
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /import\s*\{\s*TRANSFORMERS_URL\s*\}\s*from\s*["']\.\.\/\.\.\/lib\/webai\.js["']/);
  assert.equal(workerSrc.includes("cdn.jsdelivr.net"), false, "worker.js must use shared lib/webai.js");

  for (const rel of HTML_ROUTES) {
    const full = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(full, "utf8");
    assert.match(html, /createModelLoader/, `${rel} must adopt createModelLoader`);
    assert.match(
      html,
      /modelId:\s*["']rolf-mozilla\/tinybert-address-autofill["']/,
      `${rel} must declare literal modelId`,
    );

    const scMatches = [
      ...html.matchAll(/<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g),
    ];
    assert.ok(scMatches.length >= 2, `${rel} must expose at least 2 show-code disclosures`);
    for (const [, srcRel, startStr, endStr] of scMatches) {
      const targetPath = path.resolve(path.dirname(full), srcRel);
      assert.ok(fs.existsSync(targetPath), `show-code target missing: ${srcRel} from ${rel}`);
      const lines = fs.readFileSync(targetPath, "utf8").split("\n");
      const start = Number(startStr);
      const end = Number(endStr);
      assert.ok(start >= 1 && end >= start && end <= lines.length, `Invalid line range ${start}-${end} in ${srcRel}`);
      const slice = lines
        .slice(start - 1, end)
        .join("\n")
        .replace(/^\s*export\s+/gm, "");
      assert.doesNotThrow(
        () => new vm.Script(`(async () => {\n${slice}\n})`),
        `Unbalanced show-code slice ${srcRel}:${start}-${end}`,
      );
    }
  }

  // Multi-model specific pack + Stage 2 literal modelId contract
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = mmHtml.indexOf("<div data-model-pack></div>");
  const cardsPos = mmHtml.indexOf('class="stage-cards"');
  assert.ok(packPos > 0 && cardsPos > packPos, "multi-model must place <div data-model-pack></div> before .stage-cards");
  assert.match(mmHtml, /tuckIndividual:\s*true/, "multi-model must pass tuckIndividual: true");
  assert.match(
    mmHtml,
    /modelId:\s*["']onnx-community\/bert-small-pii-detection-ONNX["']/,
    "multi-model Stage 2 must use literal modelId",
  );

  // CSS design-system hygiene
  const css = fs.readFileSync(path.join(MODEL_DIR, "autofill.css"), "utf8");
  assert.equal(/#[0-9a-f]{3,8}\b/i.test(css), false, "autofill.css must contain zero raw hex literals");
  assert.equal(/var\(--(?:ok|err)\b/.test(css), false, "autofill.css must never use --ok or --err");
  assert.equal(/border[^;]*dashed/i.test(css), false, "autofill.css must never use dashed borders");
  assert.equal(/999+px/i.test(css), false, "autofill.css must avoid 999px pill radii");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/, "autofill.css must enforce [hidden]");
  assert.match(css, /min-block-size:\s*44px/, "autofill.css must enforce >=44px tap targets");

  // Conformance & critique schema checks
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  assert.equal(conf.suiteHash, computeSuiteHash(conf.assertions));
  assert.equal(conf.identity.hfId, "rolf-mozilla/tinybert-address-autofill");
  assert.equal(conf.identity.task, "text-classification");
  assert.equal(conf.identity.backend, "wasm");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const critique = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(critique), []);
    assert.ok(Array.isArray(critique.guidanceConsulted) && critique.guidanceConsulted.length >= 4);
  }
});
