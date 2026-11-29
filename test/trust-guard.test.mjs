// Unit, header/URL/homoglyph forensics, CSS.highlights / <mark> fallback, redaction,
// OWASP formula-safe CSV, Markdown Incident Ticket, FIFO worker lifecycle, wirePasteText,
// WebMCP, NON_LITERAL_STAGE_PATTERNS, and static/design-system contract tests for
// /showcases/trust-guard/ (Trust Guard).

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  ALERT_POSTURE_MODES,
  analyzeMessageForensics,
  buildThreatHighlightSpans,
  computeTrustRiskSummary,
  DISCLAIMER_TEXT,
  escapeCsvCell,
  escapeMarkdownInline,
  evaluateLocaleAudit,
  EXPORT_CSV_COLUMNS,
  extractTextFromUntrustedHtml,
  extractUrlsAndDomains,
  formatIncidentJson,
  formatIncidentMarkdown,
  formatTriageCsv,
  getMessagePresetById,
  inspectConfusableString,
  mapMnliLogitsToTacticScore,
  MESSAGE_PRESETS,
  parseEmailHeadersAndBody,
  parseMessageUpload,
  redactSensitiveTokens,
  segmentMessageClauses,
  segmentTextByHighlights,
  STAGE1_REPO,
  STAGE1_SIZE_MB,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  STAGE3_REPO,
  STAGE3_SIZE_MB,
  TACTIC_SPECS,
  TOTAL_PACK_SIZE_MB,
} from "../showcases/trust-guard/trust-core.mjs";
import {
  applyThreatHighlights,
  isDisposedError,
  registerTrustGuardWebMcpTools,
  StageWorkerClient,
  supportsCustomHighlights,
  wirePasteText,
  WORKER_URLS,
} from "../showcases/trust-guard/app.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/trust-guard");
const read = (p) => readFileSync(join(ROOT, p), "utf8");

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
    fail(message) {
      for (const fn of [...(listeners.get("error") || [])]) fn({ message });
    },
  };
}

// ── 1. Presets, Untrusted HTML/EML Ingestion & Deterministic Forensics ───────

test("presets, XSS-safe upload parsing, header mismatch, IP-literal, punycode, and homoglyph forensics", () => {
  assert.equal(MESSAGE_PRESETS.length, 4);
  assert.equal(TACTIC_SPECS.length, 5);
  assert.equal(ALERT_POSTURE_MODES.length, 3);
  assert.match(DISCLAIMER_TEXT, /zero-egress/i);
  assert.equal(getMessagePresetById("bec-wire").badge, "BEC Spoof");
  assert.equal(getMessagePresetById("nonexistent"), null);

  for (const preset of MESSAGE_PRESETS) {
    const clauses = segmentMessageClauses(preset.rawText);
    assert.ok(clauses.length >= 2, `${preset.id} must yield >= 2 clauses`);
    const forensics = analyzeMessageForensics(preset.rawText);
    if (preset.id === "legit-receipt") {
      assert.equal(forensics.indicators.length, 0);
      assert.equal(forensics.deterministicScore, 0);
    } else {
      assert.ok(forensics.indicators.length >= 2, `${preset.id} must trigger indicators`);
      assert.ok(forensics.deterministicScore >= 0.45);
    }
  }

  // Untrusted HTML: scripts stripped, href URLs preserved for phishing detection
  const html =
    '<html><script>alert(1)</script><p>Urgent: <a href="http://198.51.100.7/otp">Verify OTP</a></p></html>';
  const parsedHtml = parseMessageUpload(html, "lure.html");
  assert.equal(parsedHtml.format, "html");
  assert.doesNotMatch(parsedHtml.text, /alert\(1\)|<script>/i);
  assert.match(parsedHtml.text, /http:\/\/198\.51\.100\.7\/otp/);

  const extractedOnly = extractTextFromUntrustedHtml("<img src=x onerror=alert(9)><b>Hello</b>");
  assert.equal(extractedOnly, "Hello");

  // Mixed-script homoglyph Cyrillic "а" + "р" + "ӏ" + "е"
  const conf = inspectConfusableString("\u0430\u0440\u0440\u04CF\u0435-billing.com");
  assert.equal(conf.mixedScript, true);
  assert.equal(conf.isSuspicious, true);
  assert.equal(conf.skeleton, "apple-billing.com");

  const urls = extractUrlsAndDomains(
    "Visit http://198.51.100.42/auth/login or https://xn--pple-43d.com/sso",
  );
  assert.ok(urls.some((u) => u.isIpLiteral && u.flags.includes("ip-literal")));
  assert.ok(urls.some((u) => u.hasPunycode && u.flags.includes("punycode-idn")));

  const headers = parseEmailHeadersAndBody(
    "From: CEO <ceo@corp.com>\nReply-To: pay@evil.xyz\n\nWire funds now.",
  );
  assert.equal(headers.hasHeaders, true);
  assert.match(headers.headers.replyTo, /evil\.xyz/);
  assert.equal(headers.bodyText, "Wire funds now.");

  assert.throws(() => parseMessageUpload("", "empty.eml"), /empty/i);
  assert.throws(() => parseMessageUpload("%PDF-1.7", "doc.pdf"), /Unsupported binary/i);
  assert.throws(() => parseMessageUpload("abc\u0000def", "bad.txt"), /NUL bytes/i);
});

// ── 2. Highlight Spans, CSS.highlights / <mark> Fallback & One-Click Redaction ─

test("buildThreatHighlightSpans, applyThreatHighlights (<mark> fallback), and redactSensitiveTokens work", () => {
  const sample =
    "Contact security@evil-bank.top or visit http://198.51.100.42/otp with OTP: 749201 and routing 021000021 within 15 minutes.";
  const spans = buildThreatHighlightSpans(sample);
  assert.ok(spans.some((s) => s.kind === "url-risk"));
  assert.ok(spans.some((s) => s.kind === "urgency"));
  assert.ok(spans.some((s) => s.kind === "credential"));

  const segs = segmentTextByHighlights(sample, spans);
  assert.ok(segs.some((s) => s.kind === "url-risk" && s.text.includes("198.51.100.42")));

  const fakeNodes = [];
  const fakeSurface = {
    textContent: "",
    replaceChildren(...children) {
      fakeNodes.length = 0;
      fakeNodes.push(...children);
    },
  };
  const fakeDoc = {
    createTextNode(t) {
      return { nodeType: 3, textContent: t };
    },
    createElement(tag) {
      const attrs = {};
      return {
        tagName: tag.toUpperCase(),
        className: "",
        textContent: "",
        attrs,
        setAttribute(k, v) {
          attrs[k] = v;
        },
      };
    },
  };

  assert.equal(supportsCustomHighlights(null, null), false);
  const res = applyThreatHighlights(fakeSurface, sample, spans, {
    preferCustomHighlights: false,
    cssObj: null,
    HighlightCtor: null,
    doc: fakeDoc,
  });
  assert.equal(res.mode, "mark-fallback");
  assert.ok(res.rangeCount >= 3);
  assert.ok(
    fakeNodes.some((n) => n.tagName === "MARK" && n.className.includes("tg-mark-url-risk")),
  );

  const red = redactSensitiveTokens(
    "Email bob@corp.example from 203.0.113.5 with OTP: 839201, routing 021000021, call +1-202-555-0194.",
  );
  assert.equal(red.counts.email, 1);
  assert.equal(red.counts.ip, 1);
  assert.equal(red.counts.otp, 1);
  assert.equal(red.counts.account, 1);
  assert.equal(red.counts.phone, 1);
  assert.equal(red.counts.total, 5);
  assert.match(red.redactedText, /\[REDACTED:EMAIL\]/);
  assert.match(red.redactedText, /\[REDACTED:IP\]/);
  assert.match(red.redactedText, /\[REDACTED:OTP\]/);
  assert.match(red.redactedText, /\[REDACTED:ACCT\]/);
  assert.match(red.redactedText, /\[REDACTED:PHONE\]/);
});

// ── 3. MNLI Logit Mapping, Locale Audit & Fused Risk Summary ─────────────────

test("mapMnliLogitsToTacticScore, evaluateLocaleAudit, and computeTrustRiskSummary score cleanly", () => {
  const tactic = mapMnliLogitsToTacticScore([-2.1, -0.4, 2.8], [
    "contradiction",
    "neutral",
    "entailment",
  ]);
  assert.equal(tactic.nanCount, 0);
  assert.ok(tactic.entailment > 0.9);
  assert.equal(tactic.score, tactic.entailment);

  const forensics = analyzeMessageForensics(getMessagePresetById("mixed-script-punycode").rawText);
  const langAudit = evaluateLocaleAudit(
    {
      scores: [{ label: "fra_Latn", score: 0.71 }],
      clauseLanguages: [
        { clauseNumber: "C1", label: "fra_Latn", score: 0.91 },
        { clauseNumber: "C2", label: "eng_Latn", score: 0.89 },
      ],
    },
    forensics,
    "eng_Latn",
  );
  assert.equal(langAudit.ready, true);
  assert.equal(langAudit.mixedLanguages, true);
  assert.equal(langAudit.scriptRisk, true);
  assert.ok(langAudit.riskScore >= 0.8);

  const summary = computeTrustRiskSummary({
    forensics,
    phishResult: { threat: 0.97, safe: 0.03, label: "PHISHING", nanCount: 0 },
    langAudit,
    tacticResults: [{ id: "urgency", label: "Urgency", score: 0.92, nanCount: 0 }],
    threshold: 0.5,
  });
  assert.equal(summary.modelsReadyCount, 3);
  assert.equal(summary.tier, "high");
  assert.equal(summary.verdict, "QUARANTINE · PHISHING");
  assert.ok(summary.score >= 85);
});

// ── 4. OWASP Formula-Safe CSV, Escaped Markdown Ticket & JSON Bundle ─────────

test("exports enforce OWASP CSV neutralization, Markdown escaping, and upstreamModel JSON metadata", () => {
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("  +SUM(A1)"), "'  +SUM(A1)");
  assert.equal(escapeCsvCell("\t-1"), "'\t-1");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeMarkdownInline("a|b*c#d\ne"), "a\\|b\\*c\\#d e");

  const emptyCsv = formatTriageCsv({});
  assert.equal(emptyCsv, `${EXPORT_CSV_COLUMNS.join(",")}\r\n`);

  const forensics = {
    headers: { from: "ceo@corp.com", replyTo: "pay@evil.xyz", subject: "=HYPERLINK()" },
    urlsAndDomains: [
      { kind: "url", raw: '=HYPERLINK("http://evil")', riskLevel: "high", flags: ["ip-literal"] },
    ],
    indicators: [
      { severity: "high", title: "Test | *Alert* #1", detail: "Spoofed header" },
    ],
    deterministicScore: 0.8,
  };
  const csv = formatTriageCsv({ forensics });
  assert.match(csv, /"'=HYPERLINK\(""http:\/\/evil""\)"/);

  const summary = computeTrustRiskSummary({ forensics, threshold: 0.5 });
  const md = formatIncidentMarkdown({
    title: "Ticket | *Urgent* #9",
    format: "eml",
    summary,
    forensics,
    redactedText: "Redacted [REDACTED:EMAIL]",
    timings: { stage1Ms: 12, stage2Ms: 8, stage3Ms: 19 },
  });
  assert.match(md, /Ticket \\\| \\\*Urgent\\\* \\#9/);
  assert.match(md, /\[REDACTED:EMAIL\]/);

  const json = JSON.parse(
    formatIncidentJson({
      title: "BEC",
      format: "eml",
      summary,
      forensics,
    }),
  );
  assert.equal(
    json.pipeline.stage1.upstreamModel,
    "cybersectony/phishing-email-detection-distilbert_v2.4.1",
  );
  assert.equal(json.pipeline.stage2.upstreamModel, "alexneakameni/language_detection");
  assert.equal(json.pipeline.stage3.upstreamModel, "google/mobilebert-uncased");
});

// ── 5. StageWorkerClient FIFO, wirePasteText & WebMCP ────────────────────────

test("StageWorkerClient enforces coalesced load, FIFO serialization, isDisposed, and dispose()", async () => {
  const spawned = [];
  const client = new StageWorkerClient({
    label: "Stage1",
    workerUrl: "https://example.invalid/stage1.js",
    supportsDispose: true,
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit({ type: "ready", device: "wasm" });
  await Promise.all([l1, l2]);

  const p1 = client.request("run", { text: "msg 1" });
  const p2 = client.request("run", { text: "msg 2" });
  const req1 = spawned[0].posted.find((m) => m.type === "run");
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  spawned[0].emit({ type: "result", id: req1.id, threat: 0.9 });
  await p1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 2);

  client.dispose("Released");
  await assert.rejects(p2, (err) => isDisposedError(err));
  assert.equal(spawned[0].terminated, true);
  assert.equal(spawned[0].posted.some((m) => m.type === "dispose"), true);
  assert.equal(isDisposedError({ cancelledByEpoch: true }), true);
});

test("wirePasteText respects defaultPrevented, skips editable targets, and routes text/files", () => {
  const listeners = {};
  const fakeTarget = {
    addEventListener(type, fn) {
      listeners[type] = fn;
    },
    removeEventListener(type) {
      delete listeners[type];
    },
  };
  let pastedText = null;
  let pastedFiles = null;
  const fakeDoc = { activeElement: { tagName: "BODY" } };
  const cleanup = wirePasteText({
    target: fakeTarget,
    doc: fakeDoc,
    onText: (t) => {
      pastedText = t;
    },
    onFiles: (f) => {
      pastedFiles = f;
    },
  });

  // defaultPrevented must be respected
  listeners.paste({
    defaultPrevented: true,
    clipboardData: { getData: () => "ignored" },
    preventDefault() {},
  });
  assert.equal(pastedText, null);

  // Editable target ignores plain text paste
  fakeDoc.activeElement = { tagName: "TEXTAREA" };
  listeners.paste({
    defaultPrevented: false,
    clipboardData: { getData: () => "ignored in textarea" },
    preventDefault() {},
  });
  assert.equal(pastedText, null);

  // Non-editable target routes plain text
  fakeDoc.activeElement = { tagName: "BODY" };
  let prevented = false;
  listeners.paste({
    defaultPrevented: false,
    clipboardData: { getData: () => "From: spoof@evil.xyz\n\nWire now." },
    preventDefault() {
      prevented = true;
    },
  });
  assert.equal(prevented, true);
  assert.match(pastedText, /spoof@evil\.xyz/);

  // File paste routes files
  listeners.paste({
    defaultPrevented: false,
    clipboardData: { files: [{ name: "test.eml" }] },
    preventDefault() {},
  });
  assert.equal(pastedFiles.length, 1);

  cleanup();
  assert.equal(listeners.paste, undefined);
});

test("registerTrustGuardWebMcpTools registers inspect_message_security & extract_url_forensics with { signal }", () => {
  const unregistered = [];
  const names = [];
  const fakeMc = {
    registerTool(def, opts) {
      assert.ok(opts && opts.signal, "must pass { signal } as 2nd argument");
      names.push(def.name);
    },
    unregisterTool(name) {
      unregistered.push(name);
    },
  };
  const res = registerTrustGuardWebMcpTools(
    {
      inspectMessageSecurity: async () => ({ ok: true }),
      extractUrlForensics: () => ({ ok: true }),
      selectPreset: async () => ({ ok: true }),
      getRedactedCopy: () => ({ redactedText: "" }),
      buildExport: () => ({ filename: "a.csv", content: "" }),
    },
    { doc: {}, nav: { modelContext: fakeMc } },
  );
  assert.ok(names.includes("inspect_message_security"));
  assert.ok(names.includes("extract_url_forensics"));
  assert.equal(res.registered.length, 5);
  res.cleanup();
  assert.equal(res.controller.signal.aborted, true);
  assert.equal(unregistered.length, 5);
});

// ── 6. Static, NON_LITERAL_STAGE_PATTERNS, Design System & Manifest Contracts ─

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function stripCommentsAndStringsForStageScan(src) {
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
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const q = ch;
      out += q;
      i++;
      while (i < src.length && src[i] !== q) {
        if (src[i] === "\\") {
          out += "  ";
          i += 2;
          continue;
        }
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) {
        out += q;
        i++;
      }
    } else {
      out += ch;
      i++;
    }
  }
  return out;
}

function functionRange(src, name) {
  const lines = src.split("\n");
  const start = lines.findIndex((l) =>
    new RegExp(`^export (?:async )?(?:function|class) ${name}\\b`).test(l)
  );
  assert.ok(start >= 0, `${name} not found`);
  let end = start;
  while (end < lines.length && lines[end] !== "}") end++;
  return [start + 1, end + 1];
}

function webpSize(buf) {
  assert.equal(buf.subarray(0, 4).toString(), "RIFF");
  assert.equal(buf.subarray(8, 12).toString(), "WEBP");
  const kind = buf.subarray(12, 16).toString();
  if (kind === "VP8X") return [1 + buf.readUIntLE(24, 3), 1 + buf.readUIntLE(27, 3)];
  if (kind === "VP8 ") return [buf.readUInt16LE(26) & 0x3fff, buf.readUInt16LE(28) & 0x3fff];
  if (kind === "VP8L") {
    const b = buf.readUInt32LE(21);
    return [1 + (b & 0x3fff), 1 + ((b >> 14) & 0x3fff)];
  }
  throw new Error(`unknown webp chunk ${kind}`);
}

test("trust-guard satisfies app-shell, workers, NON_LITERAL_STAGE_PATTERNS, design tokens, schemas, manifest, and thumbnail", () => {
  const files = [
    "index.html",
    "styles.css",
    "app.js",
    "trust-core.mjs",
    "stage1-phishing-worker.js",
    "stage2-lang-worker.js",
    "stage3-nli-worker.js",
    "manifest.webmanifest",
    "icon.svg",
  ].map((f) => [f, readFileSync(join(DIR, f), "utf8")]);

  for (const [name, src] of files) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex colours`);
    assert.doesNotMatch(
      src,
      /\.innerHTML\b|outerHTML\s*=|insertAdjacentHTML/,
      `${name} must not use innerHTML`,
    );
    assert.doesNotMatch(src, /--ok\b|--err\b/, `${name} must use --good/--bad tokens`);
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@/,
      `${name} must not pin transformers CDN version`,
    );
    assert.doesNotMatch(src, /onnxruntime-web@/, `${name} must not pin ORT CDN version`);

    if (name.endsWith(".js") || name.endsWith(".mjs")) {
      const scan = stripCommentsAndStringsForStageScan(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const hit = re.exec(scan);
        assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${name}: ${hit?.[0]}`);
      }
    }
  }

  for (
    const workerName of [
      "stage1-phishing-worker.js",
      "stage2-lang-worker.js",
      "stage3-nli-worker.js",
    ]
  ) {
    const wSrc = files.find(([n]) => n === workerName)[1];
    assert.equal(
      (wSrc.match(/disposeEpoch\s*\+=\s*1/g) || []).length,
      1,
      `${workerName} must bump disposeEpoch exactly once (in dispose handler only)`,
    );
    assert.equal(
      (wSrc.match(/loadEpoch\s*\+=\s*1/g) || []).length,
      1,
      `${workerName} must bump loadEpoch exactly once in dispose handler`,
    );
    assert.match(
      wSrc,
      /reqDispose !== disposeEpoch \|\| !pipe/,
      `${workerName} must re-check epoch and pipe after loadingPromise`,
    );
    assert.match(wSrc, /reqDispose/, `${workerName} missing reqDispose capture`);
    assert.match(
      wSrc,
      /err\?\.cancelledByEpoch\s*\|\|\s*err\?\.isDisposed/,
      `${workerName} missing cancel suppression`,
    );
    assert.match(wSrc, /dispose\?\.\(\)/, `${workerName} missing pipe.dispose?.()`);
  }

  const html = files.find(([n]) => n === "index.html")[1];
  for (const m of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
    const scan = stripCommentsAndStringsForStageScan(m[1]);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const hit = re.exec(scan);
      assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in inline script: ${hit?.[0]}`);
    }
  }

  assert.match(html, /<body class="app-shell">/);
  assert.match(html, /<header class="studio-bar" data-studio-bar>/);
  assert.match(html, /<nav class="studio-brand crumbs" aria-label="Breadcrumb">/);
  assert.match(html, /<main id="content" tabindex="-1">/);
  assert.match(html, /<div data-model-pack><\/div>/);
  assert.ok(
    html.indexOf('class="studio-workspace"') < html.indexOf("<div data-model-pack></div>"),
    "Main triage workspace must appear above Model Pack",
  );
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf("tg-stage-cards"),
    "Pack Bar must sit above .tg-stage-cards",
  );
  assert.doesNotMatch(html, /class="studio-pills"/, "Header must stay calm without pill cluster");
  assert.match(html, /<link rel="manifest" href="manifest\.webmanifest" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/trust-guard\/" \/>/,
  );
  assert.match(html, /https:\/\/guard\.webai\.show/);
  assert.match(html, /<footer class="byline">[\s\S]*<a href="\.\.\/\.\.\/">Web AI Showcase<\/a>/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(html, /accept="\.eml,\.txt,\.html,\.htm,\.msg"/);
  assert.match(html, /\bmultiple\b/);

  const blocks = [
    ...html.matchAll(/<details\s+class="show-code"([\s\S]*?)>\s*<summary>([\s\S]*?)<\/summary>/g),
  ];
  assert.ok(blocks.length >= 6);
  const summaries = new Set();
  for (const [, attrs, summary] of blocks) {
    assert.match(summary, /^Show the code — /);
    assert.ok(!summaries.has(summary));
    summaries.add(summary);
    const src = /data-src="\.\/([^"]+)"/.exec(attrs)[1];
    const [a, b] = /data-lines="(\d+)-(\d+)"/.exec(attrs).slice(1).map(Number);
    const fnName = /— (\w+)(\(\))?"/.exec(/data-label="([^"]+)"/.exec(attrs)[0])[1];
    const file = readFileSync(join(DIR, src), "utf8");
    assert.deepEqual([a, b], functionRange(file, fnName), `${src} ${fnName} data-lines`);
  }

  const js = files.find(([n]) => n === "app.js")[1];
  assert.match(js, /modelId: "onnx-community\/phishing-email-detection-distilbert_v2\.4\.1-ONNX"/);
  assert.match(js, /modelId: "onnx-community\/language_detection-ONNX"/);
  assert.match(js, /modelId: "Xenova\/mobilebert-uncased-mnli"/);
  assert.match(js, /tuckIndividual:\s*true/);
  assert.doesNotMatch(js, /tuckIndividual:\s*false/);
  assert.equal((js.match(/group: false/g) || []).length, 3);
  assert.match(js, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s3ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /getSnapshot\?\.\(\)/);
  assert.match(js, /function clearInputError\(\)/);
  assert.match(js, /finally\s*\{[\s\S]*state\.readingFile\s*=\s*false/);
  assert.match(js, /CSS\.highlights|supportsCustomHighlights/);

  assert.equal(STAGE1_REPO, "onnx-community/phishing-email-detection-distilbert_v2.4.1-ONNX");
  assert.equal(STAGE2_REPO, "onnx-community/language_detection-ONNX");
  assert.equal(STAGE3_REPO, "Xenova/mobilebert-uncased-mnli");
  assert.equal(STAGE1_SIZE_MB, 64);
  assert.equal(STAGE2_SIZE_MB, 28);
  assert.equal(STAGE3_SIZE_MB, 25);
  assert.equal(TOTAL_PACK_SIZE_MB, 117);
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage1)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage2)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage3)));

  const css = files.find(([n]) => n === "styles.css")[1];
  assert.match(css, /\[hidden\]\s*\{[^}]*display:\s*none\s*!important/s);
  assert.doesNotMatch(css, /\.file-btn\s*\{[^}]*border:\s*[^;]*dashed/s);
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /@container studio/);
  assert.match(css, /conic-gradient\(/);
  assert.match(css, /::highlight\(tg-url-risk\)/);
  assert.match(css, /\.tg-dial-label\s*\{[^}]*flex-wrap:\s*wrap/s);
  assert.match(css, /\.tg-meta-pill\s*\{[^}]*max-inline-size:\s*100%/s);
  assert.match(css, /\.tg-meta-pill\s*\{[^}]*text-overflow:\s*ellipsis/s);

  const manifest = JSON.parse(read("showcases/trust-guard/manifest.webmanifest"));
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.equal(manifest.icons?.[0]?.src, "icon.svg");
  assert.ok(manifest.file_handlers?.[0]?.accept?.["message/rfc822"]?.includes(".eml"));
  assert.ok(manifest.file_handlers?.[0]?.accept?.["text/plain"]?.includes(".txt"));
  assert.ok(manifest.file_handlers?.[0]?.accept?.["text/plain"]?.includes(".msg"));
  assert.ok(manifest.file_handlers?.[0]?.accept?.["text/html"]?.includes(".html"));

  // conformance.json + _questions.json valid; NO acceptance.json
  assert.equal(existsSync(join(DIR, "acceptance.json")), false, "acceptance.json must not exist");
  const suite = JSON.parse(read("showcases/trust-guard/conformance.json"));
  assert.deepEqual(validateSuite(suite), []);
  const critique = JSON.parse(read("showcases/trust-guard/_questions.json"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(critique.guidanceConsulted.length >= 3);

  const thumbPath = join(ROOT, "showcases/thumbs/trust-guard.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/trust-guard.webp missing");
  const [w, h] = webpSize(readFileSync(thumbPath));
  assert.equal(w, 1080, `Expected 1080px width, got ${w}`);
  assert.equal(h, 720, `Expected 720px height, got ${h}`);
  assert.equal(Math.round((w / h) * 100), 150, `Expected 3:2 thumbnail, got ${w}x${h}`);
  assert.ok(statSync(thumbPath).size < 150 * 1024, "Thumbnail must be < 150 KB");
});
