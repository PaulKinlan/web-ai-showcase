// Unit, parser, subtitle sanitization, formula-safe CSV, FIFO worker lifecycle, WebMCP,
// NON_LITERAL_STAGE_PATTERNS, and static/design-system contract tests for /showcases/polyglot-studio/
// (Polyglot Localization & Subtitle Studio). Browser-free & network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  ALL_TARGET_CODES,
  checkPlaceholderIntegrity,
  classifyStudioFidelity,
  computeExpansionMetrics,
  computeLocaleStats,
  computeSubtitleMetrics,
  computeWordDiff,
  cosineSimilarity,
  csvCell,
  CURATED_PRESETS,
  detectAndParseSource,
  escapeMarkdownInline,
  extractPlaceholders,
  formatI18nBundle,
  formatLocalizedSrt,
  formatLocalizedVtt,
  formatMatrixCsv,
  formatQaAuditMarkdown,
  getLanguageMeta,
  getPresetById,
  normalizeTargetCodes,
  parseSrtOrVtt,
  sanitizeSrtCueText,
  sanitizeVttCueText,
  STAGE1_MODEL_ID,
  STAGE1_SIZE_MB,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  STAGE3_MODEL_ID,
  STAGE3_SIZE_MB,
  TARGET_LANGUAGES,
  wrapSubtitleLines,
} from "../showcases/polyglot-studio/polyglot-studio-core.mjs";
import {
  isDisposedError,
  registerPolyglotWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
} from "../showcases/polyglot-studio/polyglot-studio.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/polyglot-studio");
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

// ── 1. Presets & Source Parsing ──────────────────────────────────────────────

test("curated presets cover JSON, SRT, CSV, and release notes and parse cleanly", () => {
  assert.equal(CURATED_PRESETS.length, 4);
  for (const p of CURATED_PRESETS) {
    const parsed = detectAndParseSource(p.rawText, p.fileName, p.formatHint);
    assert.equal(parsed.format, p.formatHint);
    assert.ok(parsed.items.length >= 5, `${p.id} must yield >= 5 rows`);
  }
  assert.equal(getPresetById("saas-ui").formatHint, "json");
  assert.equal(getPresetById("missing"), null);
  assert.deepEqual(ALL_TARGET_CODES, ["fr", "es", "it", "pt", "ro"]);
  assert.equal(getLanguageMeta("pt").tag, ">>pt<<");
  assert.deepEqual(normalizeTargetCodes(["es", "bogus", "es", "fr"]), ["es", "fr"]);
});

test("detectAndParseSource parses WebVTT and rejects binary, empty, and malformed inputs", () => {
  const vtt = `WEBVTT

1
00:00:01.000 --> 00:00:03.500 align:middle
Hello browser subtitle!
`;
  const parsedVtt = detectAndParseSource(vtt, "demo.vtt");
  assert.equal(parsedVtt.format, "vtt");
  assert.equal(parsedVtt.items.length, 1);
  assert.equal(parsedVtt.items[0].durationSec, 2.5);

  assert.throws(() => detectAndParseSource("", "empty.json"), /empty/i);
  assert.throws(() => detectAndParseSource("PNG\u0000binary", "photo.png"), /Unsupported binary/i);
  assert.throws(() => detectAndParseSource("abc\u0000def", "weird.txt"), /NUL bytes/i);
  assert.throws(() => detectAndParseSource("{bad json", "broken.json"), /Invalid JSON/i);
  assert.throws(() => detectAndParseSource("[]", "array.json"), /plain object/i);
  assert.throws(() => detectAndParseSource("{}", "empty.json"), /zero non-empty string/i);
  assert.throws(() => detectAndParseSource("No timestamps here", "bad.srt"), /HH:MM:SS,mmm/);
  assert.throws(() => detectAndParseSource("No timestamps here", "bad.vtt"), /HH:MM:SS\.mmm/);
  assert.equal(parseSrtOrVtt("").length, 0);

  // Nested i18n JSON sibling keys alongside `text` must recurse instead of dropping siblings
  const nestedJson = JSON.stringify({
    cta: { text: "Save", aria: "Save draft" },
    badge: { text: "Local", budget: 12, surface: "pill" },
  });
  const parsedNested = detectAndParseSource(nestedJson, "");
  assert.equal(parsedNested.format, "json");
  assert.deepEqual(
    parsedNested.items.map((x) => [x.key, x.source, x.budgetChars]),
    [
      ["cta.text", "Save", null],
      ["cta.aria", "Save draft", null],
      ["badge", "Local", 12],
    ],
  );

  // CSV auto-detect with empty fileName ("") + 0-row CSV header + ragged CSV normalization
  const rawCsv = `id,english_copy,budget\nR1,"Save changes",24\nR2,"Cancel"`;
  const parsedCsv = detectAndParseSource(rawCsv, "");
  assert.equal(parsedCsv.format, "csv");
  assert.equal(parsedCsv.items.length, 2);
  assert.equal(parsedCsv.items[1].budgetChars, null);
  assert.throws(
    () => detectAndParseSource("id,english_copy\n", "empty.csv"),
    /at least one data row/i,
  );
});

// ── 2. Placeholders, Subtitles, Fidelity & Word Diff ─────────────────────────

test("placeholder extraction and integrity detect preserved vs missing template variables", () => {
  const src = "Hi {{name}}, order {order_id} arrives in {eta_days} days (%s).";
  assert.deepEqual(extractPlaceholders(src), ["{{name}}", "{order_id}", "{eta_days}", "%s"]);

  const ok = checkPlaceholderIntegrity(
    src,
    "Bonjour {{name}}, la commande {order_id} arrive dans {eta_days} jours (%s).",
  );
  assert.equal(ok.status, "ok");
  assert.deepEqual(ok.missing, []);

  const broken = checkPlaceholderIntegrity(
    src,
    "Bonjour {name}, la commande arrive dans {eta_days} jours.",
  );
  assert.equal(broken.status, "missing");
  assert.deepEqual(broken.missing, ["{{name}}", "{order_id}", "%s"]);
});

test("subtitle CPS, 42-char wrap, expansion metrics, and fidelity thresholds behave accurately", () => {
  const subOk = computeSubtitleMetrics("Bonjour tout le monde.", 2.5);
  assert.equal(subOk.cpsOver, false);
  assert.equal(subOk.wrapOver, false);

  const subFast = computeSubtitleMetrics(
    "This subtitle line is far too long and fast to read comfortably within one second on a phone screen.",
    1.5,
  );
  assert.equal(subFast.cpsOver, true);
  assert.equal(subFast.wrapOver, true);
  assert.ok(wrapSubtitleLines("one two three four five six seven eight nine ten", 14).length >= 3);

  const exp = computeExpansionMetrics(
    "Save changes",
    "Enregistrer les modifications maintenant",
    24,
  );
  assert.equal(exp.overBudget, true);
  assert.equal(exp.risk, "overflow");

  assert.equal(classifyStudioFidelity(0.91).tier, "good");
  assert.equal(classifyStudioFidelity(0.85).tier, "good");
  assert.equal(classifyStudioFidelity(0.78).tier, "warn");
  assert.equal(classifyStudioFidelity(0.72).tier, "warn");
  assert.equal(classifyStudioFidelity(0.65).tier, "bad");
  assert.equal(classifyStudioFidelity(null).tier, "neutral");
  assert.ok(cosineSimilarity([1, 0], [1, 0]) > 0.999);

  const diff = computeWordDiff("Save changes before leaving", "Save the changes before exiting");
  assert.ok(diff.matched >= 3);
  assert.ok(diff.tokens.some((t) => t.kind === "add" && t.text === "the"));
  assert.ok(diff.tokens.some((t) => t.kind === "del" && t.text === "leaving"));
});

// ── 3. Sanitized Exports (JSON, .SRT, .VTT, Formula-Safe CSV, QA MD) ─────────

test("exports sanitize SRT/VTT cue bodies and neutralize CSV spreadsheet formulas", () => {
  assert.equal(
    sanitizeSrtCueText("Line 1\n\n00:00:05,000 --> 00:00:09,000\nLine 2"),
    "Line 1\n00:00:05,000 -> 00:00:09,000\nLine 2",
  );
  assert.equal(
    sanitizeVttCueText("5 < 10 & a --> b\n\nSecond line"),
    "5 &lt; 10 &amp; a -&gt; b\nSecond line",
  );

  const rows = [
    {
      id: "row-1",
      key: "cta.save",
      surface: "button",
      budgetChars: 20,
      cueNumber: "1",
      timecodeSrt: "00:00:01,000 --> 00:00:04,000",
      timecodeVtt: "00:00:01.000 --> 00:00:04.000",
      durationSec: 3,
      source: "Save & exit {name}",
      translations: {
        fr: { translation: '=HYPERLINK("http://evil") & a --> b\n\nNext', cosine: 0.88 },
      },
      backTranslation: { translation: "Save and exit", cosine: 0.91 },
    },
  ];

  const srt = formatLocalizedSrt(rows, "fr");
  assert.equal(
    (srt.match(/-->/g) || []).length,
    1,
    "SRT must contain only the real timestamp arrow",
  );

  const vtt = formatLocalizedVtt(rows, "fr");
  assert.ok(vtt.startsWith("WEBVTT\n\n"));
  assert.equal(
    (vtt.match(/-->/g) || []).length,
    1,
    "VTT must contain only the real timestamp arrow",
  );
  assert.match(vtt, /&amp; a -&gt; b/);

  const csv = formatMatrixCsv(rows, ["fr"]);
  assert.match(csv, /"'=HYPERLINK/);
  assert.equal(csvCell("  +SUM(A1:A2)"), "'  +SUM(A1:A2)");
  assert.equal(csvCell(" =1+1"), "' =1+1");
  assert.equal(csvCell("\n=CMD()"), `"\'\n=CMD()"`);
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(csvCell("-1+1"), "'-1+1");
  assert.equal(csvCell("\tcmd"), "'\tcmd");

  const bundle = JSON.parse(formatI18nBundle(rows, ["fr"]));
  assert.equal(bundle.en["cta.save"], "Save & exit {name}");
  assert.match(bundle.fr["cta.save"], /HYPERLINK/);

  const stats = computeLocaleStats(rows, ["fr"], "json");
  assert.equal(stats[0].meanCosine, 0.88);
  const md = formatQaAuditMarkdown({
    sourceTitle: "Test | *Title* #1",
    format: "json",
    rows: [
      {
        ...rows[0],
        key: "cta.`save`",
        source: "Save *draft* | [docs](http://x)\nLine 2",
      },
    ],
    langCodes: ["fr"],
  });
  assert.match(md, /# Polyglot Localization QA Audit — Test \\\| \\\*Title\\\* \\#1/);
  assert.match(md, /### `` cta\.`save` ``/);
  assert.match(md, /Save \\\*draft\\\* \\\| \\\[docs\\\]\\\(http:\/\/x\\\) Line 2/);
  assert.equal(escapeMarkdownInline("a|b<c>\nd"), "a\\|b\\<c\\> d");
});

// ── 4. StageWorkerClient Lifecycle & WebMCP Registration ─────────────────────

test("StageWorkerClient enforces coalesced load, FIFO serialization, disposeSeq, and clean error retry", async () => {
  const spawned = [];
  const client = new StageWorkerClient({
    label: "TestStage",
    workerUrl: "https://example.invalid/worker.js",
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
    resultTypes: ["fanoutResult"],
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit({ type: "ready", device: "wasm" });
  await Promise.all([l1, l2]);

  const p1 = client.request("translateFanout", { text: "Hello" });
  const p2 = client.request("translateFanout", { text: "World" });
  const req1 = spawned[0].posted.find((m) => m.type === "translateFanout");
  assert.equal(spawned[0].posted.filter((m) => m.type === "translateFanout").length, 1);

  spawned[0].emit({ type: "fanoutResult", id: req1.id, results: [] });
  await p1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "translateFanout").length, 2);

  const prevSeq = client.disposeSeq;
  client.dispose("Released by user");
  assert.equal(client.disposeSeq, prevSeq + 1);
  await assert.rejects(p2, (err) => isDisposedError(err));
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.type === "dispose"));

  // Late message from old worker is ignored
  spawned[0].emit({ type: "fanoutResult", id: 999, results: [] });

  // Fatal load error tears down so Retry spawns a clean worker
  const l3 = client.load();
  spawned[1].emit({ type: "error", id: null, message: "404 model missing" });
  await assert.rejects(l3, /404 model missing/);
  assert.equal(spawned[1].terminated, true);

  const l4 = client.load();
  assert.equal(spawned.length, 3);
  spawned[2].fail("worker crashed");
  await assert.rejects(l4, /worker crashed/);
});

test("registerPolyglotWebMcpTools uses 2-arg registerTool({ signal }) and cleans up on abort", async () => {
  const registered = [];
  const unregistered = [];
  const fakeMc = {
    registerTool(def, opts) {
      assert.ok(opts && opts.signal, "must pass { signal } as 2nd argument");
      registered.push({ def, signal: opts.signal });
    },
    unregisterTool(name) {
      unregistered.push(name);
    },
  };
  const res = registerPolyglotWebMcpTools(
    {
      getSnapshot: () => ({ ok: true }),
      selectPreset: async () => ({ ok: true }),
      applyRawSource: () => ({ ok: true }),
      buildExport: () => ({ filename: "a.json", content: "{}" }),
    },
    { nav: { modelContext: fakeMc } },
  );
  assert.equal(res.registered.length, 4);
  res.cleanup();
  assert.equal(res.controller.signal.aborted, true);
  assert.equal(unregistered.length, 4);
});

// ── 5. Static, NON_LITERAL_STAGE_PATTERNS, Design System & Manifest Contracts ─

const STAGE_PATTERNS = [
  /\bmodelId\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bmodel\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bpipeline\(\s*["'`][^"'`]*["'`]\s*,\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bfrom_?pretrained\(\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/gi,
];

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

test("polyglot-studio satisfies app-shell, NON_LITERAL_STAGE_PATTERNS, design tokens, show-code, manifest, and thumbnail", () => {
  const files = [
    "index.html",
    "polyglot-studio.css",
    "polyglot-studio.js",
    "polyglot-studio-core.mjs",
    "manifest.webmanifest",
  ].map(
    (f) => [f, readFileSync(join(DIR, f), "utf8")],
  );

  for (const [name, src] of files) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex colours`);
    assert.doesNotMatch(src, /999px/, `${name} must not use 999px pill radii`);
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
  assert.match(html, /<main id="main-content"/);
  assert.match(html, /<div data-model-pack><\/div>/);
  assert.ok(
    html.indexOf('class="studio-workspace"') < html.indexOf("<div data-model-pack></div>"),
    "Main translation workspace must appear above Model Pack",
  );
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf("ps-loaders-strip"),
    "Pack Bar must sit above .ps-loaders-strip",
  );
  assert.doesNotMatch(html, /class="studio-pills"/, "Header must stay calm without pill cluster");
  assert.match(html, /<link rel="manifest" href="manifest\.webmanifest" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/polyglot-studio\/" \/>/,
  );
  assert.match(html, /https:\/\/translate\.webai\.show/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(
    html,
    /accept="\.json,\.srt,\.vtt,\.csv,\.txt,\.md,text\/plain,application\/json,text\/csv"/,
  );
  assert.doesNotMatch(html, /id="runBtn"[^>]*\bdisabled\b/);
  assert.doesNotMatch(html, /id="scoreBtn"[^>]*\bdisabled\b/);
  assert.doesNotMatch(html, /id="backTransBtn"[^>]*\bdisabled\b/);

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

  const js = files.find(([n]) => n === "polyglot-studio.js")[1];
  assert.match(js, /modelId: "Xenova\/opus-mt-en-ROMANCE"/);
  assert.match(js, /modelId: "Xenova\/paraphrase-multilingual-MiniLM-L12-v2"/);
  assert.match(js, /modelId: "Xenova\/opus-mt-fr-en"/);
  assert.match(js, /tuckIndividual:\s*true/);
  assert.doesNotMatch(js, /tuckIndividual:\s*false/);
  assert.equal((js.match(/group: false/g) || []).length, 3);
  const extractedStages = new Set();
  for (const re of STAGE_PATTERNS) {
    re.lastIndex = 0;
    let m;
    while ((m = re.exec(js))) extractedStages.add(m[1]);
  }
  assert.deepEqual(
    [...extractedStages].sort(),
    [
      "Xenova/opus-mt-en-ROMANCE",
      "Xenova/opus-mt-fr-en",
      "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
    ],
  );
  assert.match(js, /\.subscribe\(/);
  assert.doesNotMatch(js, /onStateChange/);
  assert.equal(STAGE1_MODEL_ID, "Xenova/opus-mt-en-ROMANCE");
  assert.equal(STAGE2_MODEL_ID, "Xenova/paraphrase-multilingual-MiniLM-L12-v2");
  assert.equal(STAGE3_MODEL_ID, "Xenova/opus-mt-fr-en");
  assert.equal(STAGE1_SIZE_MB, 113.11);
  assert.equal(STAGE2_SIZE_MB, 118);
  assert.equal(STAGE3_SIZE_MB, 107.47);
  assert.match(js, /activePipeToken/);
  assert.match(js, /readingSource/);
  assert.match(js, /capture:\s*true/);
  assert.doesNotMatch(
    js,
    /\bstudioProgress\./,
    "polyglot-studio.js must use declared progressEl rather than bare studioProgress global",
  );
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage1)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage2)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage3)));

  const css = files.find(([n]) => n === "polyglot-studio.css")[1];
  assert.match(css, /\[hidden\]\s*\{[^}]*display:\s*none\s*!important/s);
  assert.doesNotMatch(css, /\.file-btn\s*\{[^}]*border:\s*[^;]*dashed/s);
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /@container studio/);
  assert.match(css, /@container matrix/);

  const manifest = JSON.parse(read("showcases/polyglot-studio/manifest.webmanifest"));
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.ok(manifest.file_handlers?.[0]?.accept?.["application/json"]?.includes(".json"));

  const thumbPath = join(ROOT, "showcases/thumbs/polyglot-studio.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/polyglot-studio.webp missing");
  assert.deepEqual(webpSize(readFileSync(thumbPath)), [1080, 720]);
});
