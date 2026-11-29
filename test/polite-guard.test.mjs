// Unit, 4-class normalization, ablation, ragged-CSV, formula-safe export, word diff,
// 2x2 Tone x Urgency matrix, dynamic res.classNames NLI mapping, worker lifecycle/FIFO,
// NON_LITERAL_STAGE_PATTERNS, exact pin hygiene, Show the code bounds, and schema tests
// for models/polite-guard/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  buildAblationCandidates,
  CALIBRATION_LADDER,
  classifyToneUrgencyMatrix,
  computeAblationImpacts,
  computeWordDiff,
  csvCell,
  findPeakUrgentCandidate,
  formatExportCsv,
  formatExportJson,
  ID2LABEL,
  isUrgentCandidateLabel,
  LABEL_ORDER,
  mapNliClassProbabilities,
  MODEL_ID,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  normalizePolitenessScores,
  OVERVIEW_PRESETS,
  parseAuditRecords,
  parseCsvRows,
  PIPELINE_TASK,
  splitSentences,
  STAGE2_MODEL_ID,
  summarizeByAuthor,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
} from "../models/polite-guard/polite-core.mjs";
import { PoliteGuardEngine, ZeroShotEscalationClient } from "../models/polite-guard/polite.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "polite-guard");

// ── 1. Model Metadata & Exact 4-Class Contract ───────────────────────────────

test("model metadata and 4-class id2label schema match live Intel/polite-guard/config.json", () => {
  assert.equal(MODEL_ID, "Intel/polite-guard");
  assert.equal(MODEL_LICENSE, "Apache-2.0");
  assert.equal(PIPELINE_TASK, "text-classification");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_BYTES, 110_300_605);
  assert.equal(WASM_SIZE_MB, 110.3);
  assert.equal(STAGE2_MODEL_ID, "Xenova/nli-deberta-v3-xsmall");

  assert.deepEqual(ID2LABEL, {
    0: "polite",
    1: "somewhat polite",
    2: "neutral",
    3: "impolite",
  });
  assert.deepEqual(LABEL_ORDER, ["polite", "somewhat polite", "neutral", "impolite"]);
  assert.equal(CALIBRATION_LADDER.length, 8);
  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(MULTI_MODEL_PRESETS.length, 4);
});

// ── 2. 4-Class Normalization, Politeness Index & Sentence Splitting ──────────

test("normalizePolitenessScores computes exact 4-class ordering, index, and NaN count", () => {
  const politeRes = normalizePolitenessScores([
    { label: "polite", score: 0.9944 },
    { label: "somewhat polite", score: 0.0041 },
    { label: "neutral", score: 0.0012 },
    { label: "impolite", score: 0.0003 },
  ]);
  assert.equal(politeRes.topLabel, "polite");
  assert.equal(politeRes.nanCount, 0);
  assert.ok(politeRes.politenessIndex > 99);
  assert.equal(politeRes.ordered.length, 4);

  const impoliteRes = normalizePolitenessScores([
    { label: "impolite", score: 0.9999 },
    { label: "neutral", score: 0.0001 },
    { label: "somewhat polite", score: 0 },
    { label: "polite", score: 0 },
  ]);
  assert.equal(impoliteRes.topLabel, "impolite");
  assert.ok(impoliteRes.politenessIndex < 1);

  const nanRes = normalizePolitenessScores([
    { label: "polite", score: Number.NaN },
    { label: "neutral", score: 0.5 },
  ]);
  assert.equal(nanRes.nanCount, 1);
  assert.equal(nanRes.byLabel.polite, 0);

  const sentences = splitSentences("Thank you! Deployment finished at 14:30 UTC. Fix this mess now.");
  assert.deepEqual(sentences, [
    "Thank you!",
    "Deployment finished at 14:30 UTC.",
    "Fix this mess now.",
  ]);
});

// ── 3. Leave-One-Phrase-Out Ablation Candidates & Impacts ────────────────────

test("buildAblationCandidates groups courtesy/hostility phrases and computeAblationImpacts ranks signed shifts", () => {
  const text = "Could you please fix this completely useless bug right now? Thank you!";
  const cands = buildAblationCandidates(text, 16);
  const phrases = cands.map((c) => c.phrase.toLowerCase());
  assert.ok(phrases.includes("could you"));
  assert.ok(phrases.includes("completely useless"));
  assert.ok(phrases.includes("right now"));
  assert.ok(phrases.includes("thank you"));
  assert.ok(phrases.includes("please"));

  const baseline = normalizePolitenessScores([
    { label: "neutral", score: 0.5 },
    { label: "impolite", score: 0.5 },
    { label: "polite", score: 0 },
    { label: "somewhat polite", score: 0 },
  ]);
  // Removing "thank you" drops politeness index (positive contribution = pushes polite)
  // Removing "completely useless" raises politeness index (negative contribution = pushes impolite)
  const fakeAblated = cands.map((c) => {
    const low = c.phrase.toLowerCase();
    if (low === "thank you") {
      return normalizePolitenessScores([{ label: "impolite", score: 1 }]);
    }
    if (low === "completely useless") {
      return normalizePolitenessScores([{ label: "polite", score: 1 }]);
    }
    return baseline;
  });

  const impacts = computeAblationImpacts(baseline, cands, fakeAblated);
  const uselessImpact = impacts.find((r) => r.phrase.toLowerCase() === "completely useless");
  const thanksImpact = impacts.find((r) => r.phrase.toLowerCase() === "thank you");
  assert.equal(uselessImpact.direction, "pushes-impolite");
  assert.ok(uselessImpact.indexContribution < -50);
  assert.equal(thanksImpact.direction, "pushes-polite");
  assert.ok(thanksImpact.indexContribution > 15);
});

// ── 4. RFC 4180 CSV, Ragged-Row Normalization, Author Summary & Formula Safety ──

test("parseCsvRows, normalizeCsvRow, parseAuditRecords, summarizeByAuthor, and formula-safe CSV export", () => {
  const raggedCsv =
    'author,channel,message\r\nMaya,billing,"Thank you, ""team""!"\r\nDerek,outage\r\nSam,help,"=HYPERLINK(""https://evil.test"")",EXTRA_COL\r\n';
  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 4);
  assert.deepEqual(normalizeCsvRow(rows[2], 3), ["Derek", "outage", ""]);
  assert.deepEqual(normalizeCsvRow(rows[3], 3), ["Sam", "help", '=HYPERLINK("https://evil.test")']);

  const records = parseAuditRecords(raggedCsv, "csv");
  // Empty message row (Derek) is skipped cleanly while Sam stays aligned with column 3
  assert.equal(records.length, 2);
  assert.equal(records[0].author, "Maya");
  assert.equal(records[0].message, 'Thank you, "team"!');
  assert.equal(records[1].author, "Sam");
  assert.equal(records[1].message, '=HYPERLINK("https://evil.test")');

  const chatRecords = parseAuditRecords("Elena: Thank you!\nMarcus: This is useless.\nPlain line");
  assert.equal(chatRecords.length, 3);
  assert.equal(chatRecords[0].author, "Elena");
  assert.equal(chatRecords[1].author, "Marcus");
  assert.equal(chatRecords[2].author, "Message 3");

  // Formula injection neutralization
  assert.equal(csvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(csvCell("+1-415-555-0192"), "'+1-415-555-0192");
  assert.equal(csvCell("-42"), "'-42");
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(csvCell("  =1+1"), "'  =1+1");
  assert.equal(csvCell('a, "b"'), '"a, ""b"""');

  const outCsv = formatExportCsv([{ a: "=1+1", b: "ok, fine" }], ["a", "b"]);
  assert.equal(outCsv, 'a,b\r\n\'=1+1,"ok, fine"\r\n');
  assert.ok(formatExportJson({ ok: true }).includes('"ok": true'));

  const authorSummary = summarizeByAuthor(
    [
      { author: "Derek", topLabel: "impolite", politenessIndex: 2.0, byLabel: { impolite: 0.98 } },
      { author: "Derek", topLabel: "impolite", politenessIndex: 5.0, byLabel: { impolite: 0.91 } },
      { author: "Maya", topLabel: "polite", politenessIndex: 99.0, byLabel: { impolite: 0.01 } },
    ],
    0.5,
  );
  assert.equal(authorSummary[0].author, "Derek");
  assert.equal(authorSummary[0].escalated, 2);
  assert.equal(authorSummary[1].author, "Maya");
  assert.equal(authorSummary[1].escalated, 0);
});

// ── 5. Word-Level Diff (Wild Route) ──────────────────────────────────────────

test("computeWordDiff highlights removed harsh words and inserted courteous phrasing", () => {
  const ops = computeWordDiff("Fix this useless code now.", "Could you please fix this code soon?");
  assert.ok(ops.some((o) => o.type === "del" && o.text.includes("useless")));
  assert.ok(ops.some((o) => o.type === "ins" && o.text.includes("please")));
  assert.ok(ops.some((o) => o.type === "equal" && o.text.includes("code")));
});

// ── 6. Dynamic res.classNames NLI Mapping & 2x2 Tone x Urgency Matrix ────────

test("mapNliClassProbabilities handles DeBERTa-v3 [contradiction, entailment, neutral] order and 2x2 matrix classifies all 4 quadrants", () => {
  const mappedDeberta = mapNliClassProbabilities(
    [{ label: "urgent production outage", probs: [0.04, 0.91, 0.05], logits: [-1.5, 2.8, -0.7] }],
    ["contradiction", "entailment", "neutral"],
  );
  assert.deepEqual(mappedDeberta.indices, { contradiction: 0, entailment: 1, neutral: 2 });
  assert.equal(mappedDeberta.rows[0].entailment, 0.91);
  assert.equal(mappedDeberta.rows[0].neutral, 0.05);
  assert.equal(mappedDeberta.rows[0].contradiction, 0.04);

  const politeStage1 = normalizePolitenessScores([{ label: "polite", score: 0.98 }, { label: "impolite", score: 0.02 }]);
  const impoliteStage1 = normalizePolitenessScores([{ label: "impolite", score: 0.99 }, { label: "polite", score: 0.01 }]);

  const urgentStage2 = [
    { label: "urgent production outage", score: 0.92 },
    { label: "minor feature request", score: 0.05 },
  ];
  const lowStage2 = [
    { label: "minor feature request", score: 0.88 },
    { label: "urgent production outage", score: 0.04 },
  ];

  assert.equal(classifyToneUrgencyMatrix(politeStage1, urgentStage2).quadrant, "polite-urgent");
  assert.equal(classifyToneUrgencyMatrix(impoliteStage1, urgentStage2).quadrant, "impolite-urgent");
  assert.equal(classifyToneUrgencyMatrix(impoliteStage1, lowStage2).quadrant, "impolite-low");
  assert.equal(classifyToneUrgencyMatrix(politeStage1, lowStage2).quadrant, "polite-low");

  assert.equal(isUrgentCandidateLabel("urgent production outage"), true);
  assert.equal(isUrgentCandidateLabel("routine support question"), false);
  const peak = findPeakUrgentCandidate([
    { label: "routine support question", score: 0.98 },
    { label: "urgent production outage", score: 0.72 },
    { label: "security or billing incident", score: 0.41 },
  ]);
  assert.deepEqual(peak, { label: "urgent production outage", score: 0.72 });
  assert.equal(findPeakUrgentCandidate([{ label: "routine support question", score: 0.9 }]), null);
});

// ── 7. Mocked Worker Clients: FIFO, Coalesced Load, Teardown & err.isDisposed ─

function createMockWorkerFactory() {
  const spawned = [];
  const factory = () => {
    const listeners = { message: [], error: [], messageerror: [] };
    const w = {
      posted: [],
      terminated: false,
      addEventListener(type, fn) {
        listeners[type]?.push(fn);
      },
      postMessage(msg) {
        this.posted.push(msg);
      },
      terminate() {
        this.terminated = true;
      },
      emit(type, payload) {
        for (const fn of listeners[type] || []) fn(payload);
      },
    };
    spawned.push(w);
    return w;
  };
  return { spawned, factory };
}

test("PoliteGuardEngine enforces coalesced load, strict FIFO serialization, fatal teardown, and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new PoliteGuardEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 110.3 } });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.device, "wasm");

  const p1 = engine.classify("Thank you!");
  const p2 = engine.classify("Fix this now.");
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 1);

  const firstId = spawned[0].posted.find((m) => m.type === "classify").id;
  spawned[0].emit("message", { data: { type: "result", id: firstId, topLabel: "polite", topScore: 0.99, ms: 84 } });
  const r1 = await p1;
  assert.equal(r1.topLabel, "polite");
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 2);

  engine.dispose("Released");
  await assert.rejects(p2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.type === "dispose"));

  // Late message from terminated worker ignored
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(engine.ready, false);

  // Fatal error tears down worker cleanly so retry spawns fresh worker
  const failLoad = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("error", { message: "WASM OOM" });
  await assert.rejects(failLoad, /WASM OOM/);
  assert.equal(spawned[1].terminated, true);

  const retryLoad = engine.load();
  assert.equal(spawned.length, 3);
  spawned[2].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  await retryLoad;
  assert.equal(engine.ready, true);
  engine.dispose();
});

test("ZeroShotEscalationClient enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new ZeroShotEscalationClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  const c1 = client.classify("Outage A", ["urgent production outage", "minor feature request"], true);
  const c2 = client.classify("Rant B", ["urgent production outage", "minor feature request"], true);
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "run").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: id1,
      scored: [{ label: "urgent production outage", score: 0.93 }],
      nli: [],
      classNames: ["contradiction", "entailment", "neutral"],
      ms: 42,
    },
  });
  const r1 = await c1;
  assert.equal(r1.scored[0].label, "urgent production outage");
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 2);

  client.dispose("Released");
  await assert.rejects(c2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.equal(client.ready, false);
});

// ── 8. Exact NON_LITERAL_STAGE_PATTERNS, Pin Regex & Static Contract Suite ───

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
        } else {
          out += src[i] === "\n" ? "\n" : " ";
          i++;
        }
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

test("all 5 routes, worker, client, CSS, and schemas satisfy strict static contracts, pin hygiene, Show the code bounds, and NON_LITERAL_STAGE_PATTERNS", () => {
  const walkFiles = (d) => {
    const out = [];
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, ent.name);
      if (ent.isDirectory()) out.push(...walkFiles(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walkFiles(MODEL_DIR);

  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), [], "Zero bundled raster/audio files allowed");
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false, "Must not create acceptance.json");

  // Exact pin regex scanning ALL files including _questions.json and conformance.json
  const pinRe = /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad, never --ok/--err`);
    if (f.endsWith(".css") || f.endsWith(".js") || f.endsWith(".mjs") || f.endsWith(".html")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} must contain zero raw hex colors`);
    }
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Non-semver runtime pin "${m[0]}" in ${rel}`);
    }

    if (f.endsWith(".js") || f.endsWith(".mjs")) {
      const scan = stripCommentsAndStringsForStageScan(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(m, null, `Non-literal stage load in ${rel}: ${m ? src.slice(m.index, m.index + 80) : ""}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStringsForStageScan(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(m, null, `Non-literal stage load in ${rel}: ${m ? sm[1].slice(m.index, m.index + 80) : ""}`);
        }
      }
    }
  }

  // Worker invariants
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/, "worker.js must use shared ../../lib/webai.js");
  assert.match(
    workerSrc,
    /pipeline\(\s*"text-classification",\s*"Intel\/polite-guard"/,
    "worker.js must pass literal model ID to pipeline()",
  );
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);
  assert.match(workerSrc, /top_k:\s*null/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;[\s\S]*?enqueueOp/);
  assert.match(workerSrc, /await ensureLoaded\([\s\S]*?const myLoadEpoch = loadEpoch;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);

  // Client invariants
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "polite.js"), "utf8");
  assert.match(clientSrc, /new URL\("\.\.\/zero-shot-text\/worker\.js",\s*import\.meta\.url\)/);
  assert.match(clientSrc, /err\.isDisposed = true/);

  // All 5 HTML routes structural checks
  const routes = [
    { rel: "models/polite-guard/index.html", canonical: "https://webai.show/models/polite-guard/" },
    { rel: "models/polite-guard/basics/index.html", canonical: "https://webai.show/models/polite-guard/basics/" },
    { rel: "models/polite-guard/practical/index.html", canonical: "https://webai.show/models/polite-guard/practical/" },
    { rel: "models/polite-guard/wild/index.html", canonical: "https://webai.show/models/polite-guard/wild/" },
    { rel: "models/polite-guard/multi-model/index.html", canonical: "https://webai.show/models/polite-guard/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing <nav class="crumbs">`);
    assert.match(html, /createModelLoader\(/, `${rel} missing createModelLoader`);
    assert.match(html, /modelId:\s*"Intel\/polite-guard"/, `${rel} missing literal Intel/polite-guard modelId`);
    assert.match(html, /Apache-2\.0/, `${rel} must disclose Apache-2.0 prominently`);
    assert.match(html, /details class="show-code"/, `${rel} missing Show the code`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
  }

  // Multi-model specific checks (snapshot alignment, staleness clearing, honest Stage 2 labeling)
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(mmHtml, /mapNliClassProbabilities\(/);
  assert.match(mmHtml, /classifyToneUrgencyMatrix\(/);
  assert.match(mmHtml, /stage2Snapshot\.labelsKey === currentLabelsKey\(\)/);
  assert.match(mmHtml, /stage2Snapshot\.multiLabel === Boolean\(mmMultiLabel\.checked\)/);
  assert.match(mmHtml, /mmMultiLabel\.addEventListener\("change"/);
  assert.match(mmHtml, /clearStage1View\(\)/);
  assert.match(mmHtml, /clearStage2View\(\)/);
  assert.match(mmHtml, /resetRoutingBanner\(\)/);
  assert.match(mmHtml, /Top NLI Hypothesis/);
  assert.match(mmHtml, /Peak Urgent Signal/);
  assert.match(mmHtml, /Urgent ≥ 50%/);
  assert.doesNotMatch(mmHtml, /Top Urgency Class/);

  // Overview clearBtn concurrency guard
  const ovHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ovHtml, /clearBtn\.addEventListener\("click",\s*\(\)\s*=>\s*\{\s*runSeq \+= 1;\s*busy = false;/);

  // Basics manual input clears preset aria-pressed
  const basicsHtml = fs.readFileSync(path.join(MODEL_DIR, "basics", "index.html"), "utf8");
  assert.match(basicsHtml, /ablateInput\.addEventListener\("input",[\s\S]*?aria-pressed", "false"/);

  // Wild debounce & empty-draft runSeq guards
  const wildHtml = fs.readFileSync(path.join(MODEL_DIR, "wild", "index.html"), "utf8");
  assert.match(wildHtml, /function selectDraft\(draft\)\s*\{\s*clearTimeout\(debounceTimer\);\s*runSeq \+= 1;/);
  assert.match(wildHtml, /if \(!liveDraft\.value\.trim\(\)\)\s*\{\s*runSeq \+= 1;/);
  assert.match(wildHtml, /resetDraftBtn\.addEventListener\("click",[\s\S]*?clearTimeout\(debounceTimer\)[\s\S]*?syncControls\(\);/);

  // Practical monotonic renderSeq guard & 60-row cap notice
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(practicalHtml, /let renderSeq = 0;/);
  assert.match(practicalHtml, /const myRender = \+\+renderSeq;/);
  assert.match(practicalHtml, /if \(myRender !== renderSeq\) return;/);
  assert.match(practicalHtml, /if \(!modelReady\) return;/);
  assert.match(practicalHtml, /capped at first \$\{MAX_AUDIT_ROWS\} of \$\{records\.length\} rows/);

  // Exact Show the code data-lines boundaries across all 5 HTML routes
  let totalShowCode = 0;
  for (const { rel } of routes) {
    const routePath = path.join(ROOT, rel);
    const html = fs.readFileSync(routePath, "utf8");
    const dir = path.dirname(routePath);
    for (const m of html.matchAll(/<details\s+class="show-code"\s+data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)) {
      totalShowCode += 1;
      const srcPath = path.resolve(dir, m[1]);
      const startLine = Number(m[2]);
      const endLine = Number(m[3]);
      assert.ok(fs.existsSync(srcPath), `${rel}: missing show-code target ${m[1]}`);
      const lines = fs.readFileSync(srcPath, "utf8").split("\n");
      assert.ok(startLine >= 1 && endLine <= lines.length && startLine < endLine, `${rel}: bad range ${startLine}-${endLine} for ${m[1]}`);
      const first = lines[startLine - 1];
      const last = lines[endLine - 1];
      assert.match(first, /^(?:export\s+)?(?:async\s+)?(?:function|class|const)\s+/, `${rel} ${m[1]}:${startLine} must start on a declaration, got: "${first}"`);
      assert.equal(last, "}", `${rel} ${m[1]}:${endLine} must end cleanly on closing "}", got: "${last}"`);
    }
  }
  assert.equal(totalShowCode, 11, "Expected 11 Show the code disclosures across all 5 routes");

  // Schema validation for conformance.json & _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must pass validateSuite()");

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique()");
  assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length > 0);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind), `Invalid followUpGoal kind: ${g.kind}`);
  }
});
