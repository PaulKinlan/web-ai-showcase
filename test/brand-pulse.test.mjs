// Unit, divergence, heatmap, RFC 4180 ragged CSV, OWASP formula-safe CSV, Markdown escaping,
// FIFO worker lifecycle, WebMCP, NON_LITERAL_STAGE_PATTERNS, and static/design-system contract tests
// for /showcases/brand-pulse/ (Brand Pulse). Browser-free & network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  BRAND_PRESETS,
  buildTopicSentimentHeatmap,
  computeSignalDivergence,
  DEFAULT_TOPICS,
  DISCLAIMER_TEXT,
  escapeCsvCell,
  escapeMarkdownInline,
  EXPORT_CSV_COLUMNS,
  filterSignalRows,
  formatPulseCsv,
  formatPulseJson,
  formatPulseMarkdown,
  getPresetById,
  mapNliClassProbabilities,
  normalizeThreeClassSentiment,
  normalizeTopics,
  parseBrandPulseInput,
  preprocessSocialText,
  STAGE1_REPO,
  STAGE1_SIZE_MB,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  STAGE3_REPO,
  STAGE3_SIZE_MB,
  summarizePulseMetrics,
  TOTAL_PACK_SIZE_MB,
} from "../showcases/brand-pulse/pulse-core.mjs";
import {
  isDisposedError,
  registerBrandPulseWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
} from "../showcases/brand-pulse/app.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/brand-pulse");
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

// ── 1. Presets, Normalization & Dynamic NLI Mapping ──────────────────────────

test("curated brand presets, CardiffNLP preprocess, and sentiment normalization work cleanly", () => {
  assert.equal(BRAND_PRESETS.length, 4);
  for (const preset of BRAND_PRESETS) {
    const parsed = parseBrandPulseInput(preset.rawText, preset.fileName);
    assert.ok(parsed.items.length >= 5, `${preset.id} must yield >= 5 items`);
  }
  assert.equal(getPresetById("earnings-analyst").formatHint, "json");
  assert.equal(getPresetById("missing"), null);
  assert.equal(DEFAULT_TOPICS.length, 5);
  assert.match(DISCLAIMER_TEXT, /not financial, trading, or investment advice/i);

  const prep = preprocessSocialText("@webai_team launched v3 at https://webai.show/launch");
  assert.equal(prep.normalizedText, "@user launched v3 at http");
  assert.equal(prep.mentionCount, 1);
  assert.equal(prep.urlCount, 1);
  assert.equal(prep.changed, true);

  const norm = normalizeThreeClassSentiment([
    { label: "LABEL_2", score: 0.85 },
    { label: "LABEL_1", score: 0.1 },
    { label: "LABEL_0", score: 0.05 },
  ]);
  assert.equal(norm.topLabel, "positive");
  assert.ok(Math.abs(norm.netPolarity - 0.8) < 1e-6);
  assert.equal(norm.nanCount, 0);

  const mapped = mapNliClassProbabilities(
    [{ label: "Earnings & Margin", probs: [0.04, 0.89, 0.07], logits: [-1.8, 2.1, -1.1] }],
    ["contradiction", "entailment", "neutral"],
  );
  assert.deepEqual(mapped.indices, { contradiction: 0, neutral: 2, entailment: 1 });
  assert.equal(mapped.rows[0].entailment, 0.89);
  assert.equal(mapped.rows[0].neutral, 0.07);
  assert.equal(mapped.rows[0].contradiction, 0.04);
});

// ── 2. Signal Divergence, Topic Heatmap & Filtering ──────────────────────────

test("computeSignalDivergence, Topic x Sentiment heatmap, and click filters behave accurately", () => {
  const socialNeg = normalizeThreeClassSentiment({
    byLabel: { negative: 0.82, neutral: 0.14, positive: 0.04 },
  });
  const finPos = normalizeThreeClassSentiment({
    byLabel: { negative: 0.03, neutral: 0.09, positive: 0.88 },
  });
  const socialPos = normalizeThreeClassSentiment({
    byLabel: { negative: 0.05, neutral: 0.15, positive: 0.8 },
  });

  const div = computeSignalDivergence(socialNeg, finPos);
  assert.equal(div.tier, "divergent");
  assert.equal(div.polarityFlip, true);
  assert.match(div.badge, /Fin Bullish/);

  const aligned = computeSignalDivergence(socialPos, finPos);
  assert.equal(aligned.tier, "aligned");

  const rows = [
    {
      id: "sig-1",
      index: 1,
      text: "Costs slashed 18%, headcount frozen",
      social: socialNeg,
      financial: finPos,
      divergence: div,
      topic: { topLabel: "Earnings & Margin", topScore: 0.91, nanCount: 0 },
    },
    {
      id: "sig-2",
      index: 2,
      text: "Offline WASM launch is blazing fast 🚀",
      social: socialPos,
      financial: finPos,
      divergence: aligned,
      topic: { topLabel: "Product & Launch", topScore: 0.95, nanCount: 0 },
    },
  ];

  const hm = buildTopicSentimentHeatmap(rows, DEFAULT_TOPICS);
  assert.equal(hm.totalScored, 2);
  assert.equal(hm.divergentTotal, 1);
  const earningsRow = hm.rows.find((r) => r.topic === "Earnings & Margin");
  assert.equal(earningsRow.negative, 1);
  assert.equal(earningsRow.divergent, 1);

  assert.equal(
    filterSignalRows(rows, { topic: "Earnings & Margin", sentiment: "divergent" }).length,
    1,
  );
  assert.equal(filterSignalRows(rows, { topic: null, sentiment: "divergent" }).length, 1);
  assert.equal(
    filterSignalRows(rows, { topic: "Product & Launch", sentiment: "positive" }).length,
    1,
  );
  assert.equal(filterSignalRows(rows, null).length, 2);

  const summary = summarizePulseMetrics(rows);
  assert.equal(summary.divergentCount, 1);
  assert.equal(summary.nanTotal, 0);

  assert.deepEqual(normalizeTopics(["  Alpha ", "alpha", "Beta", ""]), ["Alpha", "Beta"]);
});

// ── 3. RFC 4180 Ragged CSV, JSON, TXT, MD Ingestion ──────────────────────────

test("parseBrandPulseInput parses ragged CSV, smart column selection, JSON, TXT, MD and rejects invalid inputs", () => {
  const raggedCsv = [
    "id,author,headline,notes",
    '1,@desk,"Costs fell 12%, margin expanded","short"',
    '2,@ops,"HTTP 503 outage in us-east"',
  ].join("\n");
  const parsedCsv = parseBrandPulseInput(raggedCsv, "wire.csv");
  assert.equal(parsedCsv.format, "csv");
  assert.equal(parsedCsv.selectedColumn, 2);
  assert.equal(parsedCsv.items.length, 2);
  assert.equal(parsedCsv.items[0].text, "Costs fell 12%, margin expanded");
  assert.equal(parsedCsv.items[1].author, "@ops");

  const altCol = parseBrandPulseInput(raggedCsv, "wire.csv", { selectedColumn: 1 });
  assert.equal(altCol.items[0].text, "@desk");

  const md = parseBrandPulseInput("# Signals\n- Launch day rocketed\n* Bug in export", "feed.md");
  assert.equal(md.format, "md");
  assert.deepEqual(md.items.map((i) => i.text), [
    "Signals",
    "Launch day rocketed",
    "Bug in export",
  ]);

  assert.throws(() => parseBrandPulseInput("", "empty.csv"), /empty/i);
  assert.throws(() => parseBrandPulseInput("PNG", "photo.png"), /Unsupported binary/i);
  assert.throws(() => parseBrandPulseInput("abc\u0000def", "bad.txt"), /NUL bytes/i);
  assert.throws(() => parseBrandPulseInput("{bad", "bad.json"), /Invalid JSON/i);
  assert.throws(
    () => parseBrandPulseInput('id,text\n1,"unterminated', "bad.csv"),
    /Malformed CSV/i,
  );
});

// ── 4. OWASP Formula-Safe CSV, Escaped Markdown & Telemetry JSON ─────────────

test("exports neutralize CSV formulas, emit 0-row CSV headers, escape Markdown, and use upstreamModel JSON", () => {
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("  +SUM(A1)"), "'  +SUM(A1)");
  assert.equal(escapeCsvCell("\t-1"), "'\t-1");
  assert.equal(escapeCsvCell("\n@evil"), '"\'\n@evil"');
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const emptyCsv = formatPulseCsv([]);
  assert.equal(emptyCsv, `${EXPORT_CSV_COLUMNS.join(",")}\r\n`);

  const populatedCsv = formatPulseCsv([
    {
      index: 1,
      author: "SecTest",
      channel: "csv",
      text: '=HYPERLINK("http://evil")',
      social: { topLabel: "negative", netPolarity: -0.7 },
      financial: { topLabel: "positive", netPolarity: 0.8 },
      divergence: { ready: true, tier: "divergent", deltaFinMinusSocial: 1.5 },
      topic: { topLabel: "Earnings & Margin", topScore: 0.9 },
    },
  ]);
  assert.match(populatedCsv, /"'=HYPERLINK\(""http:\/\/evil""\)"/);

  assert.equal(escapeMarkdownInline("a|b*c#d\ne"), "a\\|b\\*c\\#d e");

  const md = formatPulseMarkdown({
    feedTitle: "Q3 | *Brief* #1",
    format: "csv",
    preprocess: true,
    topics: DEFAULT_TOPICS,
    rows: [
      {
        index: 1,
        author: "Desk|1",
        channel: "wire",
        text: "Costs [slashed] 18% | *margin* up",
        social: { topLabel: "negative", netPolarity: -0.6, nanCount: 0 },
        financial: { topLabel: "positive", netPolarity: 0.9, nanCount: 0 },
        divergence: { ready: true, tier: "divergent", deltaFinMinusSocial: 1.5 },
        topic: { topLabel: "Earnings & Margin", topScore: 0.92, nanCount: 0 },
      },
    ],
    timings: { stage1Ms: 55, stage2Ms: 42, stage3Ms: 110 },
  });
  assert.match(md, /Q3 \\\| \\\*Brief\\\* \\#1/);
  assert.match(md, /Costs \\\[slashed\\\] 18% \\\| \\\*margin\\\* up/);
  assert.match(md, /NOT financial, trading, or investment advice/i);

  const json = JSON.parse(
    formatPulseJson({
      feedTitle: "Earnings",
      format: "json",
      preprocess: true,
      topics: DEFAULT_TOPICS,
      rows: [],
    }),
  );
  assert.equal(
    json.pipeline.stage1.upstreamModel,
    "cardiffnlp/twitter-roberta-base-sentiment-latest",
  );
  assert.equal(
    json.pipeline.stage2.upstreamModel,
    "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis",
  );
  assert.equal("model" in json.pipeline.stage1, false);
  assert.equal("model" in json.pipeline.stage2, false);
  assert.equal("model" in json.pipeline.stage3, false);
});

// ── 5. StageWorkerClient FIFO, isDisposed & WebMCP Registration ─────────────

test("StageWorkerClient enforces coalesced load, FIFO serialization, isDisposed, and Retry teardown", async () => {
  const spawned = [];
  const client = new StageWorkerClient({
    label: "TestStage",
    workerUrl: "https://example.invalid/worker.js",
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

  const p1 = client.request("classify", { text: "Row 1" });
  const p2 = client.request("classify", { text: "Row 2" });
  const req1 = spawned[0].posted.find((m) => m.type === "classify");
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 1);

  spawned[0].emit({ type: "result", id: req1.id, topLabel: "positive" });
  await p1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 2);

  const prevSeq = client.disposeSeq;
  client.dispose("Released by user");
  assert.equal(client.disposeSeq, prevSeq + 1);
  await assert.rejects(p2, (err) => isDisposedError(err));
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.type === "dispose"));

  spawned[0].emit({ type: "result", id: 999, topLabel: "neutral" });

  const l3 = client.load();
  spawned[1].emit({ type: "error", id: null, message: "404 model weights missing" });
  await assert.rejects(l3, /404 model weights missing/);
  assert.equal(spawned[1].terminated, true);

  const l4 = client.load();
  assert.equal(spawned.length, 3);
  spawned[2].fail("worker crashed");
  await assert.rejects(l4, /worker crashed/);
});

test("registerBrandPulseWebMcpTools uses 2-arg registerTool({ signal }) and cleans up on abort", () => {
  const unregistered = [];
  const fakeMc = {
    registerTool(def, opts) {
      assert.ok(opts && opts.signal, "must pass { signal } as 2nd argument");
      assert.ok(def.name.startsWith("brand_pulse_"));
    },
    unregisterTool(name) {
      unregistered.push(name);
    },
  };
  const res = registerBrandPulseWebMcpTools(
    {
      getSnapshot: () => ({ ok: true }),
      selectPreset: async () => ({ ok: true }),
      simulateSignal: async () => ({ ok: true }),
      buildExport: () => ({ filename: "a.csv", content: "" }),
    },
    { nav: { modelContext: fakeMc } },
  );
  assert.equal(res.registered.length, 4);
  res.cleanup();
  assert.equal(res.controller.signal.aborted, true);
  assert.equal(unregistered.length, 4);
});

// ── 6. Static, NON_LITERAL_STAGE_PATTERNS, Design System & Manifest Contracts ─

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

test("brand-pulse satisfies app-shell, NON_LITERAL_STAGE_PATTERNS, design tokens, show-code, manifest, and thumbnail", () => {
  const files = [
    "index.html",
    "styles.css",
    "app.js",
    "pulse-core.mjs",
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
  assert.doesNotMatch(html, /class="studio-pills"/, "must not clutter .studio-bar with pill badges");
  assert.ok(
    html.indexOf('class="studio-workspace"') < html.indexOf("<div data-model-pack></div>"),
    "studio-workspace must sit above Engine & Local Models pack bar",
  );
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf("bp-loaders-strip"),
    "Pack Bar must sit above .bp-loaders-strip",
  );
  assert.match(html, /<link rel="manifest" href="manifest\.webmanifest" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/brand-pulse\/" \/>/,
  );
  assert.match(html, /https:\/\/pulse\.webai\.show/);
  assert.match(html, /<footer class="byline">[\s\S]*<a href="\.\.\/\.\.\/">Web AI Showcase<\/a>/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(html, /accept="\.csv,\.json,\.txt,\.md"/);
  assert.match(
    html,
    /<link\b[^>]*rel="icon"[^>]*href="data:image\/svg\+xml,<svg xmlns='http:\/\/www\.w3\.org\/2000\/svg'/,
  );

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
  assert.match(js, /modelId: "Xenova\/twitter-roberta-base-sentiment-latest"/);
  assert.match(js, /modelId: "Xenova\/distilroberta-finetuned-financial-news-sentiment-analysis"/);
  assert.match(js, /modelId: "Xenova\/nli-deberta-v3-xsmall"/);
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
      "Xenova/distilroberta-finetuned-financial-news-sentiment-analysis",
      "Xenova/nli-deberta-v3-xsmall",
      "Xenova/twitter-roberta-base-sentiment-latest",
    ],
  );
  assert.match(js, /\.subscribe\(/);
  assert.match(js, /getSnapshot\?\.\(\)/);
  assert.match(js, /operation [!=]== "releasing"/);
  assert.match(js, /packTeardownSeen/);
  assert.match(js, /resolveTokenRgb/);
  assert.match(js, /capture:\s*true/);
  assert.equal(STAGE1_REPO, "Xenova/twitter-roberta-base-sentiment-latest");
  assert.equal(STAGE2_REPO, "Xenova/distilroberta-finetuned-financial-news-sentiment-analysis");
  assert.equal(STAGE3_REPO, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE1_SIZE_MB, 125.91);
  assert.equal(STAGE2_SIZE_MB, 82.76);
  assert.equal(STAGE3_SIZE_MB, 87.25);
  assert.equal(TOTAL_PACK_SIZE_MB, 295.9);
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage1)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage2)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage3)));

  assert.match(js, /tuckIndividual:\s*true/);
  const css = files.find(([n]) => n === "styles.css")[1];
  assert.doesNotMatch(css, /\.file-btn\s*\{[^}]*dashed/s, ".file-btn must use solid border, not dashed");
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /@container studio/);

  const manifest = JSON.parse(read("showcases/brand-pulse/manifest.webmanifest"));
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.equal(manifest.icons?.[0]?.src, "icon.svg");
  assert.ok(manifest.file_handlers?.[0]?.accept?.["text/csv"]?.includes(".csv"));
  assert.ok(manifest.file_handlers?.[0]?.accept?.["application/json"]?.includes(".json"));
  assert.ok(manifest.file_handlers?.[0]?.accept?.["text/plain"]?.includes(".txt"));
  assert.ok(manifest.file_handlers?.[0]?.accept?.["text/markdown"]?.includes(".md"));

  const thumbPath = join(ROOT, "showcases/thumbs/brand-pulse.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/brand-pulse.webp missing");
  const [w, h] = webpSize(readFileSync(thumbPath));
  assert.equal(Math.round((w / h) * 100), 150, `Expected 3:2 thumbnail, got ${w}x${h}`);
  assert.ok(statSync(thumbPath).size < 150 * 1024, "Thumbnail must be < 150 KB");
});
