// Unit, clause segmentation, 7-label risk posture, entity aggregation, CSS.highlights / <mark> fallback,
// OWASP formula-safe CSV, Markdown Redline Memo, FIFO worker lifecycle, WebMCP, NON_LITERAL_STAGE_PATTERNS,
// and static/design-system contract tests for /showcases/contract-desk/ (Contract Desk).

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  aggregatePartiesAndJurisdictions,
  buildClauseHighlightSpans,
  buildClauseRiskMatrix,
  CLAUSE_RISK_LABELS,
  computeClausePosture,
  computeContractRiskScore,
  CONTRACT_PRESETS,
  DEFAULT_QA_QUESTIONS,
  DISCLAIMER_TEXT,
  escapeCsvCell,
  escapeMarkdownInline,
  EXPORT_CSV_COLUMNS,
  formatContractAuditJson,
  formatContractRiskCsv,
  formatRedlineMemoMarkdown,
  getContractPresetById,
  mapNliClassProbabilities,
  parseContractUpload,
  RISK_POSTURE_MODES,
  scoreClauseQuestionRelevance,
  segmentContractClauses,
  segmentTextByHighlights,
  STAGE1_REPO,
  STAGE1_SIZE_MB,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  STAGE3_REPO,
  STAGE3_SIZE_MB,
  TOTAL_PACK_SIZE_MB,
} from "../showcases/contract-desk/contract-core.mjs";
import {
  applyClauseHighlights,
  isDisposedError,
  registerContractDeskWebMcpTools,
  StageWorkerClient,
  supportsCustomHighlights,
  WORKER_URLS,
} from "../showcases/contract-desk/app.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/contract-desk");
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

// ── 1. Presets, Clause Segmentation & Upload Ingestion ───────────────────────

test("contract presets, deterministic clause segmentation, and multi-format uploads work cleanly", () => {
  assert.equal(CONTRACT_PRESETS.length, 4);
  for (const preset of CONTRACT_PRESETS) {
    const clauses = segmentContractClauses(preset.rawText);
    assert.ok(clauses.length >= 5, `${preset.id} must yield >= 5 clauses`);
    assert.equal(clauses[0].clauseNumber, "§1");
  }
  assert.equal(getContractPresetById("saas-msa").badge, "Multi-Trap");
  assert.equal(getContractPresetById("missing"), null);
  assert.equal(CLAUSE_RISK_LABELS.length, 7);
  assert.equal(RISK_POSTURE_MODES.length, 3);
  assert.ok(DEFAULT_QA_QUESTIONS.some((q) => q.question === "Notice period for non-renewal?"));
  assert.ok(DEFAULT_QA_QUESTIONS.some((q) => q.question === "Maximum liability cap?"));
  assert.ok(DEFAULT_QA_QUESTIONS.some((q) => q.question === "Governing law and venue?"));
  assert.match(DISCLAIMER_TEXT, /not legal advice/i);

  const md = parseContractUpload(
    "# Master Agreement\n\n1. Term. Renews annually.\n\n2. Cap. Limited to $100,000.",
    "msa.markdown",
  );
  assert.equal(md.format, "md");
  const mdClauses = segmentContractClauses(md.text);
  assert.equal(mdClauses.length, 3);

  const csv = parseContractUpload(
    'section,clause\n1.,"Customer indemnifies vendor without cap."\n2.,"Governed by Delaware law."',
    "clauses.csv",
  );
  assert.equal(csv.format, "csv");
  assert.equal(segmentContractClauses(csv.text).length, 2);

  const json = parseContractUpload(
    JSON.stringify({
      clauses: [{ section: "1.", title: "Liability", text: "Uncapped indemnity." }],
    }),
    "contract.json",
  );
  assert.equal(json.format, "json");
  assert.match(json.text, /1\. Liability\. Uncapped indemnity\./);

  assert.throws(() => parseContractUpload("", "empty.txt"), /empty/i);
  assert.throws(() => parseContractUpload("PDF", "scan.pdf"), /Unsupported binary/i);
  assert.throws(() => parseContractUpload("abc\u0000def", "bad.txt"), /NUL bytes/i);
  assert.throws(() => parseContractUpload("{bad", "bad.json"), /Invalid JSON/i);
  assert.throws(
    () => parseContractUpload('section,clause\n1,"unterminated', "bad.csv"),
    /Malformed CSV/i,
  );
});

// ── 2. Dynamic NLI Risk Posture, Matrix & Entity Aggregation ─────────────────

test("mapNliClassProbabilities, computeClausePosture, buildClauseRiskMatrix, and entity aggregation behave accurately", () => {
  const mapped = mapNliClassProbabilities(
    [{ label: "Uncapped Liability", probs: [0.05, 0.91, 0.04], logits: [-2.1, 2.5, -1.9] }],
    ["contradiction", "entailment", "neutral"],
  );
  assert.deepEqual(mapped.indices, { contradiction: 0, neutral: 2, entailment: 1 });
  assert.equal(mapped.rows[0].entailment, 0.91);
  assert.equal(mapped.nanCount, 0);

  const clauses = [
    {
      id: "clause-1",
      index: 1,
      clauseNumber: "§1",
      heading: "Liability & Indemnity",
      text: "Northstar Cloud Inc. caps liability at 1 month fees while Delaware law applies.",
      entities: {
        spans: [
          { type: "ORG", text: "Northstar Cloud Inc.", start: 0, end: 20, score: 0.96 },
          { type: "LOC", text: "Delaware", start: 62, end: 70, score: 0.93 },
        ],
        nanCount: 0,
      },
      risk: {
        scored: [
          { label: "Uncapped Liability", score: 0.89 },
          { label: "Auto-Renewal Lock-In", score: 0.12 },
          { label: "Broad IP Assignment", score: 0.08 },
          { label: "Unilateral Amendment", score: 0.64 },
          { label: "Mandatory Arbitration", score: 0.14 },
          { label: "Third-Party Data Sharing", score: 0.11 },
          { label: "Termination Asymmetry", score: 0.19 },
        ],
      },
      riskStatus: "done",
    },
    {
      id: "clause-2",
      index: 2,
      clauseNumber: "§2",
      heading: "Exclusions",
      text: "Standard confidentiality exclusions apply for public records.",
      entities: { spans: [], nanCount: 0 },
      risk: {
        scored: CLAUSE_RISK_LABELS.map((label) => ({ label, score: 0.09 })),
      },
      riskStatus: "done",
    },
  ];

  const posture1 = computeClausePosture(clauses[0].risk.scored, 0.5);
  assert.equal(posture1.tier, "high");
  assert.equal(posture1.flaggedCount, 2);
  assert.equal(posture1.peakLabel, "Uncapped Liability");
  assert.ok(posture1.clauseRiskScore >= 70);

  const matrix = buildClauseRiskMatrix(clauses, 0.5);
  assert.equal(matrix.totalClauses, 2);
  assert.equal(matrix.scoredCount, 2);
  assert.equal(matrix.columns.find((c) => c.label === "Uncapped Liability").flaggedCount, 1);

  const riskSummary = computeContractRiskScore(clauses, 0.5);
  assert.equal(riskSummary.ready, true);
  assert.ok(riskSummary.score > 45 && riskSummary.score <= 100);
  assert.equal(riskSummary.highRiskClauses, 1);
  assert.equal(riskSummary.flaggedCells, 2);
  assert.equal(riskSummary.nanTotal, 0);

  const entities = aggregatePartiesAndJurisdictions(clauses);
  assert.equal(entities.orgs.length, 1);
  assert.equal(entities.locations.length, 1);
  assert.equal(entities.orgs[0].text, "Northstar Cloud Inc.");

  assert.ok(
    scoreClauseQuestionRelevance(
      "Notice period for non-renewal?",
      "Written non-renewal notice at least 90 days prior.",
    ) >
      scoreClauseQuestionRelevance(
        "Notice period for non-renewal?",
        "Maximum aggregate liability is capped at one month.",
      ),
  );
});

// ── 3. CSS Custom Highlight & Accessible <mark> Fallback Math ────────────────

test("buildClauseHighlightSpans, segmentTextByHighlights, and applyClauseHighlights work cleanly", () => {
  const clauseText = "Northstar Cloud Inc. caps liability at 1 month fees in Delaware.";
  const spans = buildClauseHighlightSpans(
    clauseText,
    [
      { type: "ORG", start: 0, end: 20, score: 0.96 },
      { type: "LOC", start: 55, end: 63, score: 0.92 },
    ],
    { start: 39, end: 51, score: 0.88 },
  );
  assert.equal(spans.length, 3);
  const segs = segmentTextByHighlights(clauseText, spans);
  assert.equal(segs.filter((s) => s.kind === "ner-org")[0].text, "Northstar Cloud Inc.");
  assert.equal(segs.filter((s) => s.kind === "qa-answer")[0].text, "1 month fees");
  assert.equal(segs.filter((s) => s.kind === "ner-loc")[0].text, "Delaware");

  // Fake DOM for <mark> fallback mode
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
  const fallbackRes = applyClauseHighlights(fakeSurface, clauseText, spans, {
    preferCustomHighlights: false,
    cssObj: null,
    HighlightCtor: null,
    doc: fakeDoc,
  });
  assert.equal(fallbackRes.mode, "mark-fallback");
  assert.equal(fallbackRes.rangeCount, 3);
  assert.ok(
    fakeNodes.some((n) => n.tagName === "MARK" && n.className.includes("cd-mark-qa-answer")),
  );
});

// ── 4. OWASP Formula-Safe CSV, Escaped Markdown Memo & Snapshot JSON ─────────

test("exports enforce OWASP CSV neutralization, 0-row headers, escaped Redline Memo, and upstreamModel JSON", () => {
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("  +SUM(A1)"), "'  +SUM(A1)");
  assert.equal(escapeCsvCell("\t-1"), "'\t-1");
  assert.equal(escapeCsvCell("\n@evil"), '"\'\n@evil"');
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const emptyCsv = formatContractRiskCsv([]);
  assert.equal(emptyCsv, `${EXPORT_CSV_COLUMNS.join(",")}\r\n`);

  const clauses = [
    {
      index: 1,
      clauseNumber: "§1",
      heading: "Risk | *Trap* #1",
      text: '=HYPERLINK("http://evil") uncapped liability',
      entities: { spans: [{ type: "ORG", text: "Apex|Corp", score: 0.94 }] },
      risk: {
        scored: [{ label: "Uncapped Liability", score: 0.92 }],
      },
    },
  ];
  const csv = formatContractRiskCsv(clauses, 0.5);
  assert.match(csv, /"'=HYPERLINK\(""http:\/\/evil""\) uncapped liability"/);

  assert.equal(escapeMarkdownInline("a|b*c#d\ne"), "a\\|b\\*c\\#d e");

  const md = formatRedlineMemoMarkdown({
    contractTitle: "MSA | *Draft* #1",
    format: "txt",
    clauses,
    qaFindings: [
      {
        question: "Maximum liability cap?",
        clauseNumber: "§1",
        answer: "no cap",
        score: 0.87,
        logitMargin: 2.4,
      },
    ],
    threshold: 0.5,
    timings: { stage1Ms: 42, stage2Ms: 91, stage3Ms: 38 },
  });
  assert.match(md, /MSA \\\| \\\*Draft\\\* \\#1/);
  assert.match(md, /Uncapped Liability/);
  assert.match(md, /NOT legal advice/i);

  const json = JSON.parse(
    formatContractAuditJson({
      contractTitle: "MSA",
      format: "txt",
      clauses,
      qaFindings: [],
    }),
  );
  assert.equal(json.pipeline.stage1.upstreamModel, "dslim/distilbert-NER");
  assert.equal(
    json.pipeline.stage2.upstreamModel,
    "MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary",
  );
  assert.equal(
    json.pipeline.stage3.upstreamModel,
    "distilbert/distilbert-base-uncased-distilled-squad",
  );
  assert.equal("model" in json.pipeline.stage1, false);
  assert.equal("model" in json.pipeline.stage2, false);
  assert.equal("model" in json.pipeline.stage3, false);
});

// ── 5. StageWorkerClient FIFO, Terminate-Only Stage 2 & WebMCP ───────────────

test("StageWorkerClient enforces coalesced load, FIFO serialization, isDisposed, and terminate-safe Stage 2", async () => {
  const spawned = [];
  const client = new StageWorkerClient({
    label: "Stage2NLI",
    workerUrl: "https://example.invalid/worker.js",
    supportsDispose: false,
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

  const p1 = client.request("run", { text: "Clause 1", labels: CLAUSE_RISK_LABELS });
  const p2 = client.request("run", { text: "Clause 2", labels: CLAUSE_RISK_LABELS });
  const req1 = spawned[0].posted.find((m) => m.type === "run");
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  spawned[0].emit({ type: "result", id: req1.id, scored: [] });
  await p1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 2);

  client.dispose("Released by user");
  await assert.rejects(p2, (err) => isDisposedError(err));
  assert.equal(spawned[0].terminated, true);
  assert.equal(spawned[0].posted.some((m) => m.type === "dispose"), false);
});

test("registerContractDeskWebMcpTools uses 2-arg registerTool({ signal }) and cleans up on abort", () => {
  const unregistered = [];
  const fakeMc = {
    registerTool(def, opts) {
      assert.ok(opts && opts.signal, "must pass { signal } as 2nd argument");
      assert.ok(def.name.startsWith("contract_desk_"));
    },
    unregisterTool(name) {
      unregistered.push(name);
    },
  };
  const res = registerContractDeskWebMcpTools(
    {
      getSnapshot: () => ({ ok: true }),
      selectPreset: async () => ({ ok: true }),
      selectClause: async () => ({ ok: true }),
      askQuestion: async () => ({ ok: true }),
      buildExport: () => ({ filename: "a.csv", content: "" }),
    },
    { doc: { modelContext: fakeMc }, nav: {} },
  );
  assert.equal(res.registered.length, 5);
  res.cleanup();
  assert.equal(res.controller.signal.aborted, true);
  assert.equal(unregistered.length, 5);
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

test("contract-desk satisfies app-shell, NON_LITERAL_STAGE_PATTERNS, design tokens, show-code, manifest, and thumbnail", () => {
  const files = [
    "index.html",
    "styles.css",
    "app.js",
    "contract-core.mjs",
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
    html.indexOf("<div data-model-pack></div>") < html.indexOf("cd-stage-cards"),
    "Pack Bar must sit above .cd-stage-cards",
  );
  assert.match(html, /<link rel="manifest" href="manifest\.webmanifest" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/contract-desk\/" \/>/,
  );
  assert.match(html, /https:\/\/contract\.webai\.show/);
  assert.match(html, /<footer class="byline">[\s\S]*<a href="\.\.\/\.\.\/">Web AI Showcase<\/a>/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(html, /accept="\.txt,\.md,\.markdown,\.csv,\.json"/);
  assert.match(html, /\bmultiple\b/);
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
  assert.match(js, /modelId: "onnx-community\/distilbert-NER-ONNX"/);
  assert.match(js, /modelId: "Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(js, /modelId: "Xenova\/distilbert-base-uncased-distilled-squad"/);
  assert.equal((js.match(/group: false/g) || []).length, 3);
  assert.match(js, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s3ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /getSnapshot\?\.\(\)/);
  assert.match(js, /CSS\.highlights|supportsCustomHighlights/);

  const extractedStages = new Set();
  for (const re of STAGE_PATTERNS) {
    re.lastIndex = 0;
    let m;
    while ((m = re.exec(js))) extractedStages.add(m[1]);
  }
  assert.deepEqual(
    [...extractedStages].sort(),
    [
      "Xenova/distilbert-base-uncased-distilled-squad",
      "Xenova/nli-deberta-v3-xsmall",
      "onnx-community/distilbert-NER-ONNX",
    ],
  );
  assert.equal(STAGE1_REPO, "onnx-community/distilbert-NER-ONNX");
  assert.equal(STAGE2_REPO, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE3_REPO, "Xenova/distilbert-base-uncased-distilled-squad");
  assert.equal(STAGE1_SIZE_MB, 65.77);
  assert.equal(STAGE2_SIZE_MB, 87.25);
  assert.equal(STAGE3_SIZE_MB, 66.98);
  assert.equal(TOTAL_PACK_SIZE_MB, 220);
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage1)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage2)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage3)));

  assert.match(js, /tuckIndividual:\s*true/);
  const css = files.find(([n]) => n === "styles.css")[1];
  assert.doesNotMatch(css, /\.file-btn\s*\{[^}]*dashed/s, ".file-btn must use solid border, not dashed");
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /@container studio/);
  assert.match(css, /::highlight\(cd-qa-answer\)/);

  const manifest = JSON.parse(read("showcases/contract-desk/manifest.webmanifest"));
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.equal(manifest.icons?.[0]?.src, "icon.svg");
  assert.ok(manifest.file_handlers?.[0]?.accept?.["text/plain"]?.includes(".txt"));
  assert.ok(manifest.file_handlers?.[0]?.accept?.["text/markdown"]?.includes(".md"));
  assert.ok(manifest.file_handlers?.[0]?.accept?.["text/csv"]?.includes(".csv"));
  assert.ok(manifest.file_handlers?.[0]?.accept?.["application/json"]?.includes(".json"));

  const thumbPath = join(ROOT, "showcases/thumbs/contract-desk.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/contract-desk.webp missing");
  const [w, h] = webpSize(readFileSync(thumbPath));
  assert.equal(Math.round((w / h) * 100), 150, `Expected 3:2 thumbnail, got ${w}x${h}`);
  assert.ok(statSync(thumbPath).size < 150 * 1024, "Thumbnail must be < 150 KB");
});
