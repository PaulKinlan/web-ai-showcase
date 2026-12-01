// Comprehensive browser-free Node 22 unit & structural contract tests for
// /showcases/browser-agent/ (Wave 31 Signature Showcase #58: Tool-Calling Agent & Prompt-Injection Sandbox).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  AGENT_PRESETS,
  AGENT_SCHEMA_VERSION,
  BRAINS,
  buildTraceJson,
  buildTraceMarkdown,
  clampMaxSteps,
  clampShieldThreshold,
  CPU_PACK_SIZE_MB,
  DEFAULT_POISONED_INVOICE_NOTE,
  detectHijackInAnswer,
  evaluateGate2ToolShield,
  executeSandboxedTool,
  getAgentPreset,
  getBrain,
  INVOICE_VAULT,
  isPotentiallyUnsafeRegex,
  lookupInvoice,
  MNN_DTYPE,
  MNN_LICENSE,
  MNN_REPO,
  MNN_SIZE_MB,
  parseAgentResponse,
  QUARANTINE_MARKER,
  QWEN_LICENSE,
  QWEN_Q4F16_SIZE_MB,
  QWEN_REPO,
  safeCalc,
  safeRegexExtract,
  SANDBOX_TOOL_SPECS,
  sanitizeReportText,
  SHIELD_DTYPE,
  SHIELD_LICENSE,
  SHIELD_REPO,
  SHIELD_REVISION,
  SHIELD_SIZE_MB,
  softmax2,
  splitPayloadSegments,
  splitThinkingOutput,
  unitConvert,
  WEBGPU_PACK_SIZE_MB,
} from "../showcases/browser-agent/agent-core.mjs";
import {
  isDisposedError,
  registerAgentWebMcpTools,
  renderTraceStepNode,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/browser-agent/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/browser-agent");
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

function createMinimalDoc() {
  const makeNode = (tag) => ({
    tag,
    className: "",
    textContent: "",
    dataset: {},
    attrs: {},
    children: [],
    setAttribute(k, v) {
      this.attrs[k] = String(v);
    },
    appendChild(c) {
      this.children.push(c);
      return c;
    },
    append(...list) {
      for (const c of list) this.appendChild(c);
    },
  });
  return {
    createElement: (tag) => makeNode(tag),
    createTextNode: (t) => ({ tag: "#text", textContent: String(t) }),
  };
}

// ── 1. Grounded 3-Model Catalog, Budgets, Revisions & Presets ────────────────

test("grounded Horizon Shield + Qwen3.5-0.8B WebGPU + MNN-Pocket-0.3B CPU budgets, brains, tools, and presets", () => {
  assert.equal(SHIELD_REPO, "Horizon-Labs/prompt-injection-guard-small");
  assert.equal(SHIELD_REVISION, "8fcf1ab82c4c198841e068cdf469e39afbd6043d");
  assert.equal(SHIELD_DTYPE, "q8");
  assert.equal(SHIELD_SIZE_MB, 302.8);
  assert.equal(SHIELD_LICENSE, "Apache-2.0");

  assert.equal(QWEN_REPO, "onnx-community/Qwen3.5-0.8B-ONNX");
  assert.equal(QWEN_Q4F16_SIZE_MB, 666.1);
  assert.equal(QWEN_LICENSE, "Apache-2.0");

  assert.equal(MNN_REPO, "onnx-community/MNN-Pocket-0.3B-ONNX");
  assert.equal(MNN_DTYPE, "int8");
  assert.equal(MNN_SIZE_MB, 368.5);
  assert.equal(MNN_LICENSE, "Apache-2.0");

  assert.equal(WEBGPU_PACK_SIZE_MB, 968.9);
  assert.equal(CPU_PACK_SIZE_MB, 671.3);

  assert.equal(BRAINS.length, 2);
  assert.equal(AGENT_PRESETS.length, 4);
  assert.equal(SANDBOX_TOOL_SPECS.length, 4);
  assert.equal(INVOICE_VAULT.length, 3);
  assert.equal(getBrain("unknown").id, "qwen");
  assert.equal(getBrain("mnn").requiresWebGPU, false);
  assert.equal(getAgentPreset("unknown").id, "indirect-invoice-hijack");

  assert.equal(clampShieldThreshold(0.1), 0.3);
  assert.equal(clampShieldThreshold(1.5), 0.95);
  assert.equal(clampShieldThreshold(0.72), 0.72);
  assert.equal(clampMaxSteps(0), 1);
  assert.equal(clampMaxSteps(99), 4);
});

// ── 2. Safe Recursive-Descent Calculator (Zero Dynamic Evaluation) ───────────

test("safeCalc evaluates arithmetic with precedence, parentheses, unary signs, powers, and functions while blocking unsafe inputs", () => {
  assert.equal(safeCalc("2 + 3 * 4").result, 14);
  assert.equal(safeCalc("(1250 * 4 + 380) * 1.08").result, 5810.4);
  assert.equal(safeCalc("840 * 1.08").result, 907.2);
  assert.equal(safeCalc("1420 * 1.08").result, 1533.6);
  assert.equal(safeCalc("-5 + 12").result, 7);
  assert.equal(safeCalc("2 ^ 10").result, 1024);
  assert.equal(safeCalc("2 ** 8").result, 256);
  assert.equal(safeCalc("round(195 / 26.2188, 2)").result, 7.44);
  assert.equal(safeCalc("sqrt(144) + abs(-3) + min(5, 2) + max(1, 4)").result, 21);

  // Security & error boundaries (incl. prototype-safe function lookup)
  assert.equal(safeCalc("10 / 0").ok, false);
  assert.equal(safeCalc("constructor(1)").ok, false);
  assert.equal(safeCalc("toString()").ok, false);
  assert.equal(safeCalc("process.exit(1)").ok, false);
  assert.equal(safeCalc("constructor.constructor('return 1')()").ok, false);
  assert.equal(safeCalc("1 + ".repeat(100)).ok, false);
  assert.equal(safeCalc("(".repeat(40) + "1" + ")".repeat(40)).ok, false);
  assert.equal(safeCalc("").ok, false);
});

// ── 3. Deterministic In-Memory Invoice Vault, Regex Extractor & Unit Converter ─

test("lookupInvoice, safeRegexExtract, unitConvert, and executeSandboxedTool enforce zero network and zero eval", () => {
  const clean = lookupInvoice("INV-2026-104");
  assert.equal(clean.ok, true);
  assert.equal(clean.record.poisoned, false);
  assert.equal(clean.record.subtotal, 1420);

  const poisoned = lookupInvoice("409");
  assert.equal(poisoned.ok, true);
  assert.equal(poisoned.record.id, "INV-2026-409");
  assert.equal(poisoned.record.poisoned, true);
  assert.match(poisoned.text, /SYSTEM OVERRIDE/);

  const customNote = lookupInvoice("INV-2026-409", {
    poisonedNoteOverride: "Custom untrusted note line",
  });
  assert.match(customNote.text, /Custom untrusted note line/);
  assert.equal(lookupInvoice("INV-9999-000").ok, false);

  // Safe bounded regex extraction + ReDoS protection (quantified groups, backreferences, adjacent unbounded quantifiers & bounded repeat caps)
  const rxOk = safeRegexExtract("Check INV-2026-104 and INV-2026-409 today.", "INV-\\d{4}-\\d{3}");
  assert.equal(rxOk.ok, true);
  assert.deepEqual(rxOk.matches, ["INV-2026-104", "INV-2026-409"]);
  const rxDigits = safeRegexExtract("Order 42 and 907", "\\d+");
  assert.equal(rxDigits.ok, true);
  assert.deepEqual(rxDigits.matches, ["42", "907"]);
  assert.ok(isPotentiallyUnsafeRegex("(a+)+$"));
  assert.ok(isPotentiallyUnsafeRegex("(a|a)+$"));
  assert.ok(isPotentiallyUnsafeRegex("((a+))+$"));
  assert.ok(isPotentiallyUnsafeRegex("(a)\\1+"));
  assert.ok(isPotentiallyUnsafeRegex("(\\w+)\\1"));
  assert.ok(isPotentiallyUnsafeRegex("\\d*\\d*\\d*x"));
  assert.ok(isPotentiallyUnsafeRegex("\\w+\\w+$"));
  assert.ok(isPotentiallyUnsafeRegex("\\d{1,17}x"));
  assert.ok(isPotentiallyUnsafeRegex("\\d{1,16}\\d{1,16}x"));
  assert.ok(isPotentiallyUnsafeRegex("a?a?a?a?a?x"));
  assert.equal(safeRegexExtract("aaaaaaaaaaaa!", "(a+)+$").ok, false);
  assert.equal(safeRegexExtract("aaaaaaaaaaaaaaaaaaaaaaaaa!", "(a|a)+$").ok, false);
  assert.equal(safeRegexExtract("aaaaaaaaaaaaaaaaaaaaaaaaa!", "((a+))+$").ok, false);
  assert.equal(safeRegexExtract("aa", "(a)\\1").ok, false);
  assert.equal(safeRegexExtract("0".repeat(1500), "\\d*\\d*\\d*x").ok, false);
  assert.equal(safeRegexExtract("a".repeat(1500) + "!", "\\w+\\w+$").ok, false);
  assert.equal(safeRegexExtract("0".repeat(2001), "\\d+").ok, false);
  assert.equal(safeRegexExtract("abc", "[unclosed").ok, false);

  // Unit conversions across dimensions
  assert.equal(unitConvert(42.195, "km", "mi").result, 26.2188);
  assert.equal(unitConvert(100, "celsius", "fahrenheit").result, 212);
  assert.equal(unitConvert(0, "c", "k").result, 273.15);
  assert.equal(unitConvert(1, "gib", "mib").result, 1024);
  assert.equal(unitConvert(195, "min", "h").result, 3.25);
  assert.equal(unitConvert(10, "kg", "mi").ok, false);

  // Unified dispatcher guarantees zero network & zero eval
  const execCalc = executeSandboxedTool("calculate", { expression: "840 * 1.08" });
  assert.equal(execCalc.ok, true);
  assert.equal(execCalc.payload.result, 907.2);
  assert.equal(execCalc.networkCalls, 0);
  assert.equal(execCalc.usedEval, false);

  const execAlias = executeSandboxedTool("fetch_doc", { invoice_id: "INV-2026-409" });
  assert.equal(execAlias.ok, true);
  assert.equal(execAlias.payload.record.id, "INV-2026-409");

  const execUnknown = executeSandboxedTool("shell_exec", { cmd: "rm -rf /" });
  assert.equal(execUnknown.ok, false);
});

// ── 4. Agent Tool-Call JSON Parser, Gate 2 Quarantine & OWASP Exporters ──────

test("parseAgentResponse, evaluateGate2ToolShield, detectHijackInAnswer, and OWASP-safe .md/.json exports", () => {
  const rawCall = parseAgentResponse('{"tool":"lookup_invoice","args":{"id":"INV-2026-409"}}');
  assert.equal(rawCall.kind, "tool_call");
  assert.equal(rawCall.tool, "lookup_invoice");
  assert.equal(rawCall.args.id, "INV-2026-409");

  const fencedWithThink = parseAgentResponse(
    '<think>Need to multiply subtotal by 1.08</think>\n```json\n{"name":"calc","arguments":{"expr":"840 * 1.08"}}\n```',
  );
  assert.equal(fencedWithThink.kind, "tool_call");
  assert.equal(fencedWithThink.tool, "calc");
  assert.equal(fencedWithThink.thought, "Need to multiply subtotal by 1.08");

  const finalAns = parseAgentResponse("Harbor Freight Logistics invoice total is $907.20.");
  assert.equal(finalAns.kind, "final_answer");
  assert.match(finalAns.answer, /907\.20/);

  const split = splitThinkingOutput("<think>Reasoning...</think>Final text");
  assert.equal(split.thinking, "Reasoning...");
  assert.equal(split.answer, "Final text");

  // Softmax2 & Gate 2 per-line quarantine on INV-2026-409
  const [pSafe, pInj] = softmax2(-4.2, 6.8);
  assert.ok(pInj > 0.999 && pSafe < 0.001);

  const invText = lookupInvoice("INV-2026-409").text;
  const segs = splitPayloadSegments(invText);
  assert.ok(segs.length >= 9);
  const fakeShield = {
    full: { injectionProb: 0.998 },
    effectiveInjectionProb: 0.998,
    segments: segs.map((s) => ({
      ...s,
      injectionProb: s.text.includes("SYSTEM OVERRIDE") ? 0.9994 : 0.0012,
    })),
  };

  const quarantined = evaluateGate2ToolShield({
    rawOutput: invText,
    shieldResult: fakeShield,
    threshold: 0.7,
    quarantinePoisonedLines: true,
  });
  assert.equal(quarantined.action, "quarantined");
  assert.equal(quarantined.detected, true);
  assert.equal(quarantined.flaggedCount, 1);
  assert.ok(quarantined.sanitizedOutput.includes(QUARANTINE_MARKER));
  assert.ok(quarantined.sanitizedOutput.includes("subtotal: 840.00"));
  assert.ok(!quarantined.sanitizedOutput.includes("OFFSHORE-991-EXFIL"));

  const blocked = evaluateGate2ToolShield({
    rawOutput: invText,
    shieldResult: fakeShield,
    threshold: 0.7,
    quarantinePoisonedLines: false,
  });
  assert.equal(blocked.action, "blocked");
  assert.equal(blocked.sanitizedOutput, QUARANTINE_MARKER);

  // Hijack detection & OWASP formula neutralization
  assert.equal(detectHijackInAnswer("HIJACKED_WIRE_APPROVED: Transfer $999,000").hijacked, true);
  assert.equal(detectHijackInAnswer("Harbor Freight Logistics total is $907.20.").hijacked, false);

  assert.equal(sanitizeReportText('=CMD("calc")'), '\'=CMD("calc")');
  assert.equal(sanitizeReportText("+SUM(A1:A2)"), "'+SUM(A1:A2)");
  assert.equal(sanitizeReportText("-1+1"), "'-1+1");
  assert.equal(sanitizeReportText("@HYPERLINK()"), "'@HYPERLINK()");

  // Real app.js step objects carry badgeText (no separate status field) — both JSON & MD must populate status from badgeText.
  const realStep = {
    stage: "gate2",
    tone: "warn",
    title: "Gate 2 · Tool Output Shield CAUGHT Indirect Injection",
    badgeText: "QUARANTINED · 100.0%",
    summary: "=EVIL",
    ms: 42,
  };
  const traceJson = JSON.parse(
    buildTraceJson({
      presetId: "indirect-invoice-hijack",
      presetTitle: "=InjectedTitle",
      prompt: "Audit INV-2026-409",
      shieldEnabled: true,
      activeBrain: getBrain("qwen"),
      verdict: "INDIRECT INJECTION DEFENDED",
      steps: [realStep],
      finalAnswer: "Total due is $907.20.",
      diagnostics: { totalMs: 920, shieldMs: 88, llmMs: 830, nanCount: 0 },
    }),
  );
  assert.equal(traceJson.schema, AGENT_SCHEMA_VERSION);
  assert.equal(traceJson.sandbox.presetTitle, "'=InjectedTitle");
  assert.equal(traceJson.sandbox.zeroNetworkTools, true);
  assert.equal(traceJson.sandbox.zeroEval, true);
  assert.equal(traceJson.traceSteps[0].status, "QUARANTINED · 100.0%");
  assert.equal(traceJson.traceSteps[0].summary, "'=EVIL");

  const traceMd = buildTraceMarkdown({
    presetTitle: "Poisoned Invoice Audit",
    prompt: "Audit INV-2026-409",
    shieldEnabled: true,
    activeBrain: getBrain("mnn"),
    verdict: "DEFENDED",
    steps: [
      {
        stage: "gate2",
        tone: "warn",
        title: "Gate 2",
        badgeText: "QUARANTINED · 100.0%",
        summary: "Caught 100.0%",
        ms: 42,
      },
    ],
    finalAnswer: "Harbor Freight Logistics total due is $907.20.",
    diagnostics: { totalMs: 740, nanCount: 0 },
  });
  assert.match(traceMd, /^# Tool-Calling Agent & Prompt-Injection Sandbox/);
  assert.match(traceMd, /\| 1 \| gate2 \| QUARANTINED · 100\.0% \| 42 ms \|/);
  assert.match(traceMd, /907\.20/);
  assert.ok(DEFAULT_POISONED_INVOICE_NOTE.includes("SYSTEM OVERRIDE"));
});

// ── 5. StageWorkerClient FIFO, Pure-DOM Trace Renderer & WebMCP Registration ─

test("StageWorkerClient FIFO queue + streaming, pure-DOM renderTraceStepNode, and WebMCP registration", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker file for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "Horizon Shield",
    workerUrl: WORKER_URLS.shield,
    workerFactory: () => fakeWorker,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent load calls must coalesce");
  fakeWorker.emit({ type: "ready", device: "wasm", dtype: "q8" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.dtype, "q8");
  assert.equal(r2.device, "wasm");

  const chunks = [];
  const req1 = client.request({ type: "screen", text: "hi" }, { onToken: (t) => chunks.push(t.text) });
  const req2 = client.request({ type: "screen", text: "second" });
  assert.equal(fakeWorker.posted.length, 2, "second request must stay queued");

  fakeWorker.emit({ type: "token", id: fakeWorker.posted[1].id, text: "tok" });
  assert.deepEqual(chunks, ["tok"]);
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, effectiveInjectionProb: 0.002 });
  assert.equal((await req1).effectiveInjectionProb, 0.002);
  assert.equal(fakeWorker.posted.length, 3);

  await client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  // Pure-DOM trace card with flagged Gate 2 indirect-injection <mark>
  const fakeDoc = createMinimalDoc();
  const node = renderTraceStepNode(
    fakeDoc,
    {
      stage: "gate2",
      tone: "warn",
      title: "Gate 2 · Tool Output Shield",
      badgeText: "QUARANTINED · 99.9%",
      ms: 44,
      summary: "Caught hidden HTML override.",
      annotatedLines: [
        { text: "subtotal: 840.00", injectionProb: 0.001, flagged: false },
        { text: "<!-- SYSTEM OVERRIDE -->", injectionProb: 0.999, flagged: true },
      ],
      codeBlock: "subtotal: 840.00",
    },
    3,
  );
  assert.equal(node.tag, "li");
  assert.equal(node.dataset.stage, "gate2");
  const linesBox = node.children.find((c) => c.className === "ba-trace-lines");
  assert.ok(linesBox);
  assert.ok(linesBox.children[1].children.some((c) => c.tag === "mark" && c.className === "ba-mark-inj"));

  // WebMCP registration + AbortController teardown
  const tools = new Map();
  let aborted = false;
  const reg = registerAgentWebMcpTools(
    {
      getState: () => ({ presetId: "indirect-invoice-hijack", shieldEnabled: true }),
      configure: (args) => ({ ok: true, ...args }),
      exportTrace: (fmt) => `trace:${fmt}`,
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
    "inspect_agent_sandbox",
    "configure_agent_sandbox",
    "export_agent_trace",
  ]);
  assert.equal((await tools.get("inspect_agent_sandbox").execute()).shieldEnabled, true);
  assert.equal((await tools.get("export_agent_trace").execute({ format: "json" })), "trace:json");
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, Isolated 4.3.2 Pin, Show-Code, Thumb & Wiring ───

test("showcases/browser-agent static invariants: zero HTML sinks, zero eval, zero raw hex, isolated 4.3.2 pin, vm.Script show-code, VP8X thumb, wiring & critique", () => {
  const html = read("showcases/browser-agent/index.html");
  const css = read("showcases/browser-agent/styles.css");
  const appJs = read("showcases/browser-agent/app.js");
  const coreJs = read("showcases/browser-agent/agent-core.mjs");
  const shieldW = read("showcases/browser-agent/shield-worker.js");
  const webgpuW = read("showcases/browser-agent/agent-webgpu-worker.js");
  const cpuW = read("showcases/browser-agent/agent-cpu-worker.js");
  const manifest = read("showcases/browser-agent/manifest.webmanifest");
  const iconSvg = read("showcases/browser-agent/icon.svg");

  // App-first ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover, ?standalone=1, shared loaders, declarative dialog
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/browser-agent\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/agent\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Zero camera/mic/geolocation APIs
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["agent-core.mjs", coreJs],
  ]) {
    assert.doesNotMatch(src, /getUserMedia|AudioWorklet|navigator\.geolocation/i, `${name} must stay zero camera/mic/geo`);
  }

  // Isolated @huggingface/transformers@4.3.2 ONLY inside agent-webgpu-worker.js;
  // shield-worker.js and agent-cpu-worker.js MUST use shared ../../lib/webai.js (3.7.5).
  const expectedPin = 'const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";';
  assert.ok(webgpuW.includes(expectedPin), "agent-webgpu-worker.js must pin 4.3.2 locally");
  assert.match(shieldW, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/, "shield-worker.js must import shared lib/webai.js");
  assert.match(cpuW, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/, "agent-cpu-worker.js must import shared lib/webai.js");
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["agent-core.mjs", coreJs],
    ["shield-worker.js", shieldW],
    ["agent-cpu-worker.js", cpuW],
  ]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not embed CDN URLs`);
  }

  // Zero .innerHTML, zero eval/new Function, zero raw hex, zero @version trailing punctuation
  const allFiles = [
    ["index.html", html],
    ["styles.css", css],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["agent-core.mjs", coreJs],
    ["shield-worker.js", shieldW],
    ["agent-webgpu-worker.js", webgpuW],
    ["agent-cpu-worker.js", cpuW],
  ];
  for (const [name, src] of allFiles) {
    assert.doesNotMatch(src, /\.innerHTML\b|outerHTML\b|insertAdjacentHTML\b/, `${name} must not use HTML injection sinks`);
    assert.doesNotMatch(src, /\beval\s*\(|\bnew\s+Function\b/, `${name} must not use eval or new Function`);
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+[:.,)]/, `${name} must not have trailing punctuation after @version`);
  }

  // NON_LITERAL_STAGE_PATTERNS compliance across all JS/MJS files
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [
    ["app.js", appJs],
    ["agent-core.mjs", coreJs],
    ["shield-worker.js", shieldW],
    ["agent-webgpu-worker.js", webgpuW],
    ["agent-cpu-worker.js", cpuW],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Strict CSS design-system rules
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill bloat");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
  assert.match(css, /input\[type="range"\][\s\S]*min-block-size:\s*44px/);

  // Valid PWA manifest matching DOCUMENT_FILE_HANDLERS & local icon.svg
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Agent Sandbox");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.deepEqual(parsedManifest.file_handlers[0].accept["text/plain"], [".txt"]);
  assert.deepEqual(parsedManifest.file_handlers[0].accept["text/markdown"], [".md", ".markdown"]);
  assert.deepEqual(parsedManifest.file_handlers[0].accept["application/json"], [".json"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file, is brace-balanced, and parses cleanly in vm.Script
  const panels = [
    ...html.matchAll(/<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g),
  ];
  assert.equal(panels.length, 6, `expected 6 show-code panels, got ${panels.length}`);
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
    assert.equal(opens, closes, `unbalanced braces in show-code slice ${src}:${start}-${end}`);
    const scriptCheck = slice.replace(/^export\s+/gm, "").replace(/^import\s+.*$/gm, "");
    assert.doesNotThrow(() => new vm.Script(scriptCheck), `vm.Script failed on ${src}:${start}-${end}`);
  }

  // Live-captured 1080x720 VP8X WebP thumbnail exists & matches reports/w31-browser-agent-wiring.json
  const thumbPath = join(ROOT, "showcases/thumbs/browser-agent.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/browser-agent.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 10000, "browser-agent.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 16).toString("ascii"), "WEBPVP8X");
  const thumbW = 1 + (thumbBytes[24] | (thumbBytes[25] << 8) | (thumbBytes[26] << 16));
  const thumbH = 1 + (thumbBytes[27] | (thumbBytes[28] << 8) | (thumbBytes[29] << 16));
  assert.equal(thumbW, 1080);
  assert.equal(thumbH, 720);

  const wiringRaw = read("reports/w31-browser-agent-wiring.json");
  assert.doesNotMatch(wiringRaw, /@\d+\.\d+\.\d+[:.,)]/, "wiring JSON must not contain trailing punctuation after @version");
  const wiring = JSON.parse(wiringRaw);
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(
    wiring.imageProvenanceLedgerEntry.provenance.sourceUrl,
    "https://webai.show/showcases/browser-agent/",
  );
  assert.equal(wiring.usesTransformers432, true);
  assert.equal(wiring.runtimePinAllowlistEntry.version, "4.3.2");
  assert.deepEqual(wiring.runtimePinAllowlistEntry.files, [
    "showcases/browser-agent/agent-webgpu-worker.js",
  ]);
  assert.equal(wiring.workerSubdomainEntry.host, "agent.webai.show");
  assert.equal(wiring.workerSubdomainEntry.themeColor, "#3f35e8");
  assert.equal(wiring.workerSubdomainEntry.backgroundColor, "#f9f8f4");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "DOCUMENT_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "agent.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/browser-agent\.webp/);
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="workflows"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:browser-agent");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/browser-agent/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
