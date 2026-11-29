// Unit, worker-lifecycle, formula-safe export, static-invariant, NON_LITERAL_STAGE_PATTERNS,
// Show-the-code boundary, and conformance/critique schema tests for
// models/mdeberta-v3-base-xnli-multilingual-nli-2mil7/.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  BASE_ENCODER,
  BASICS_LOCALIZATION_SCENARIOS,
  buildHypothesis,
  calibrationConfidenceMetrics,
  COMBINED_PACK_SIZE_MB,
  computeTopicSentimentPriority,
  countNonFinite,
  DEFAULT_HYPOTHESIS_TEMPLATE,
  DEFAULT_ID2LABEL,
  detectScriptFamily,
  escapeCsvCell,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  LICENSE_SPDX,
  MAX_POSITION_EMBEDDINGS,
  MODEL_ID,
  MODEL_TASK,
  MULTIMODEL_PRESETS,
  OVERVIEW_PRESETS,
  parseCandidateLabels,
  parseRaggedCsv,
  parseUploadedDocuments,
  PRACTICAL_QUEUE,
  resolveNliClassIndices,
  scoreFromNliLogits,
  shannonEntropy,
  softmax,
  STAGE2_DTYPE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  summarizeRoutingRollup,
  summarizeTemplateLocalization,
  TRAINING_PAIRS,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_ONNX_BYTES,
  WASM_SIZE_MB,
  WASM_TOKENIZER_BYTES,
  WASM_TOTAL_BYTES,
  WILD_STRESS_PROBES,
} from "../models/mdeberta-v3-base-xnli-multilingual-nli-2mil7/mdeberta-core.mjs";
import {
  MdebertaNliEngine,
  MultilingSentimentClient,
} from "../models/mdeberta-v3-base-xnli-multilingual-nli-2mil7/mdeberta.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "mdeberta-v3-base-xnli-multilingual-nli-2mil7");

test("metadata constants are grounded in the real HF model card + ?blobs=true listing", () => {
  assert.equal(MODEL_ID, "Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7");
  assert.equal(UPSTREAM_MODEL, "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7");
  assert.equal(BASE_ENCODER, "microsoft/mdeberta-v3-base");
  assert.equal(MODEL_TASK, "zero-shot-classification");
  assert.equal(WASM_ONNX_BYTES, 338_679_132);
  assert.equal(WASM_TOKENIZER_BYTES, 16_316_151);
  assert.equal(WASM_TOTAL_BYTES, 354_996_836);
  assert.equal(WASM_SIZE_MB, 355.0);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(LICENSE_SPDX, "MIT");
  assert.equal(MAX_POSITION_EMBEDDINGS, 512);
  assert.equal(VOCAB_SIZE, 251_000);
  assert.equal(TRAINING_PAIRS, 2_730_000);
  assert.equal(STAGE2_MODEL_ID, "Xenova/distilbert-base-multilingual-cased-sentiments-student");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_SIZE_MB, 135.95);
  assert.equal(COMBINED_PACK_SIZE_MB, 491.0);
});

test("dynamic id2label resolution, NLI scoring, entropy, calibration, and script detection", () => {
  const mdebIdx = resolveNliClassIndices(DEFAULT_ID2LABEL);
  assert.equal(mdebIdx.entailmentIdx, 0);
  assert.equal(mdebIdx.neutralIdx, 1);
  assert.equal(mdebIdx.contradictionIdx, 2);

  const debertaIdx = resolveNliClassIndices({ 0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT" });
  assert.equal(debertaIdx.entailmentIdx, 2);
  assert.equal(debertaIdx.neutralIdx, 1);
  assert.equal(debertaIdx.contradictionIdx, 0);

  const rows = [
    {
      label: "privacy",
      hypothesis: "This text is about privacy.",
      logits: [2.8, 0.2, -1.9],
      tokenCount: 22,
      usedTokens: 22,
    },
    {
      label: "sports",
      hypothesis: "This text is about sports.",
      logits: [-1.4, 0.4, 1.8],
      tokenCount: 22,
      usedTokens: 22,
    },
  ];
  const single = scoreFromNliLogits(rows, DEFAULT_ID2LABEL, false);
  assert.equal(single.scored[0].label, "privacy");
  assert.ok(Math.abs(single.scored[0].score + single.scored[1].score - 1) < 1e-9);
  assert.equal(single.nanCount, 0);

  const multi = scoreFromNliLogits(rows, DEFAULT_ID2LABEL, true);
  assert.equal(multi.scored[0].label, "privacy");
  assert.ok(Math.abs(multi.scored[0].score - softmax([-1.9, 2.8])[1]) < 1e-9);
  assert.equal(countNonFinite([1, NaN, Infinity]), 2);

  const cal = calibrationConfidenceMetrics(single.scored);
  assert.equal(cal.band, "decisive");
  assert.ok(cal.margin > 0.9);

  const ent = shannonEntropy([0.5, 0.5]);
  assert.ok(Math.abs(ent.bits - 1) < 1e-9);

  assert.equal(detectScriptFamily("日本語のテスト"), "CJK");
  assert.equal(detectScriptFamily("العربية"), "Arabic");
  assert.equal(detectScriptFamily("हिन्दी"), "Devanagari");
  assert.equal(detectScriptFamily("Русский"), "Cyrillic");
  assert.equal(detectScriptFamily("한국어"), "Hangul");
  assert.equal(detectScriptFamily("El deploy de Kubernetes"), "Latin");

  assert.deepEqual(parseCandidateLabels("a, b، A、 c\nd"), ["a", "b", "c", "d"]);
  assert.equal(
    buildHypothesis(DEFAULT_HYPOTHESIS_TEMPLATE, "Datenschutz"),
    "This text is about Datenschutz.",
  );
});

test("presets, template localization, priority matrix, ragged CSV, and OWASP exports", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 10);
  assert.ok(BASICS_LOCALIZATION_SCENARIOS.length >= 10);
  assert.ok(PRACTICAL_QUEUE.length >= 10);
  assert.equal(WILD_STRESS_PROBES.length, 6);
  assert.ok(MULTIMODEL_PRESETS.length >= 6);

  const loc = summarizeTemplateLocalization([
    { kind: "english", scored: [{ label: "A", score: 0.7 }] },
    { kind: "native", scored: [{ label: "B", score: 0.85 }] },
  ]);
  assert.equal(loc.flipped, true);
  assert.equal(loc.consensusPct, 50);
  assert.ok(Math.abs(loc.enVsNativeDelta - 0.15) < 1e-9);

  const prio = computeTopicSentimentPriority(
    [{ label: "Account Security", score: 0.91 }],
    { topLabel: "negative", topScore: 0.88, netPolarity: -0.82 },
  );
  assert.equal(prio.priority, "P0 · Critical");
  assert.equal(prio.band, "bad");

  const rollup = summarizeRoutingRollup(
    [
      { result: { scored: [{ label: "A", score: 0.8 }], ms: 200, nanCount: 0 } },
      { result: { scored: [{ label: "B", score: 0.35 }], ms: 300, nanCount: 0 } },
    ],
    0.45,
  );
  assert.equal(rollup.completed, 2);
  assert.equal(rollup.needsReview, 1);
  assert.equal(rollup.meanMs, 250);

  const ragged = parseRaggedCsv('id,title,text\n"1","JA","決済, ""障害""\nline2"\n2,"Short"\n');
  assert.equal(ragged.length, 3);
  assert.equal(ragged[1][2], '決済, "障害"\nline2');

  const docsCsv = parseUploadedDocuments(
    'id,subject,body\nT1,Bug,"Error, 502"\nT2,Refund',
    "q.csv",
  );
  assert.equal(docsCsv.length, 2);
  assert.equal(docsCsv[0].text, "Error, 502");

  const docsJson = parseUploadedDocuments(
    JSON.stringify([{ id: "J1", text: "Test message" }]),
    "q.json",
  );
  assert.equal(docsJson.length, 1);

  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell("\t+cmd"), "'\t+cmd");
  assert.equal(escapeCsvCell("-1"), "'-1");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(formatExportCsv([{ a: "=1", b: 'x,"y"' }], ["a", "b"]), 'a,b\r\n\'=1,"x,""y"""\r\n');

  const json = JSON.parse(formatExportJson({ mode: "test" }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, MODEL_ID);
  assert.equal(json.model, undefined);

  const md = formatExportMarkdown("Title", ["Note"], ["col1", "col2"], [{
    col1: "a|b",
    col2: "c",
  }]);
  assert.ok(md.includes("a\\|b"));
  assert.ok(md.includes(UPSTREAM_MODEL));
});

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
    emit(type, payload) {
      for (const fn of listeners.get(type) || []) fn(payload);
    },
  };
}

test("MdebertaNliEngine & MultilingSentimentClient: coalesced load, FIFO, and err.isDisposed", async () => {
  const spawned = [];
  const engine = new MdebertaNliEngine({
    workerFactory: (url) => {
      assert.match(String(url), /mdeberta-v3-base-xnli-multilingual-nli-2mil7\/worker\.js$/);
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  spawned[0].emit("message", { data: { type: "error", id: null, message: "Offline" } });
  await assert.rejects(l1, /Offline/);
  await assert.rejects(l2, /Offline/);
  assert.equal(spawned[0].terminated, true);

  const l3 = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 355.0,
      id2label: DEFAULT_ID2LABEL,
    },
  });
  assert.equal((await l3).dtype, "q8");

  const c1 = engine.classify("one", ["a", "b"]);
  const c2 = engine.classify("two", ["c", "d"]);
  const calls = () => spawned[1].posted.filter((m) => m.type === "classify");
  assert.equal(calls().length, 1);
  spawned[1].emit("message", {
    data: {
      type: "result",
      id: calls()[0].id,
      scored: [{ label: "a", score: 0.9 }],
      nli: [],
      classNames: ["entailment", "neutral", "contradiction"],
      nanCount: 0,
      ms: 210,
    },
  });
  assert.equal((await c1).scored[0].label, "a");
  assert.equal(calls().length, 2);

  engine.dispose("Released");
  await assert.rejects(c2, (err) => err?.isDisposed === true);
  assert.equal(spawned[1].terminated, true);

  const sSpawned = [];
  const sent = new MultilingSentimentClient({
    workerFactory: (url) => {
      assert.match(
        String(url),
        /distilbert-base-multilingual-cased-sentiments-student\/worker\.js$/,
      );
      const w = createFakeWorker();
      sSpawned.push(w);
      return w;
    },
  });
  const sl = sent.load();
  sSpawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 135.95 },
  });
  await sl;
  const sc = sent.classify("Excellent service!");
  const sm = sSpawned[0].posted.find((m) => m.type === "classify");
  sSpawned[0].emit("message", {
    data: {
      type: "result",
      id: sm.id,
      topLabel: "positive",
      topScore: 0.96,
      netPolarity: 0.94,
      byLabel: [{ label: "positive", score: 0.96 }],
      ms: 42,
      nanCount: 0,
    },
  });
  assert.equal((await sc).topLabel, "positive");
  sent.dispose("Done");
  assert.equal(sSpawned[0].terminated, true);
});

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

function walkFiles(d) {
  const out = [];
  for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
    const full = path.join(d, ent.name);
    if (ent.isDirectory()) out.push(...walkFiles(full));
    else out.push(full);
  }
  return out;
}

const ROUTES = [
  {
    rel: "index.html",
    canonical: "https://webai.show/models/mdeberta-v3-base-xnli-multilingual-nli-2mil7/",
    upload: true,
  },
  {
    rel: "basics/index.html",
    canonical: "https://webai.show/models/mdeberta-v3-base-xnli-multilingual-nli-2mil7/basics/",
    upload: false,
  },
  {
    rel: "practical/index.html",
    canonical: "https://webai.show/models/mdeberta-v3-base-xnli-multilingual-nli-2mil7/practical/",
    upload: true,
  },
  {
    rel: "wild/index.html",
    canonical: "https://webai.show/models/mdeberta-v3-base-xnli-multilingual-nli-2mil7/wild/",
    upload: false,
  },
  {
    rel: "multi-model/index.html",
    canonical:
      "https://webai.show/models/mdeberta-v3-base-xnli-multilingual-nli-2mil7/multi-model/",
    upload: true,
  },
];

test("every file: zero .innerHTML, --good/--bad only, semver pins, literal stage IDs, no acceptance.json", () => {
  const allFiles = walkFiles(MODEL_DIR);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);
  for (const f of ROUTES) assert.ok(fs.existsSync(path.join(MODEL_DIR, f.rel)), `missing ${f.rel}`);

  const auditTransformersRe = /@huggingface\/transformers@([^/ \t"'<>`]+)/g;
  const auditOrtRe = /onnxruntime-web@([^/ \t"'<>`]+)/g;

  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    for (const m of src.matchAll(auditTransformersRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `non-semver pin token in ${rel}: ${m[0]}`);
    }
    for (const m of src.matchAll(auditOrtRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `non-semver ORT token in ${rel}: ${m[0]}`);
    }
    if (f.endsWith(".json")) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad`);
    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} CSS raw hex`);
    } else if (f.endsWith(".js") || f.endsWith(".mjs")) {
      assert.doesNotMatch(src, /["'`]#[0-9a-fA-F]{3,8}["'`]/, `${rel} raw hex`);
      const scan = stripCommentsAndStrings(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(m, null, `non-literal stage load in ${rel}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/gi)) {
        assert.doesNotMatch(sm[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> raw hex`);
      }
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
        const scan = stripCommentsAndStrings(sm[1]);
        assert.doesNotMatch(sm[1], /["'`]#[0-9a-fA-F]{3,8}["'`]/, `${rel} <script> raw hex`);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(m, null, `non-literal stage load in ${rel}`);
        }
      }
    }
  }
});

test("worker lifecycle invariants and shared Transformers.js pin", () => {
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/);
  assert.match(workerSrc, /task: "zero-shot-classification"/);
  assert.match(workerSrc, /model: "Xenova\/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"/);
  assert.match(workerSrc, /dtype: "q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.equal(
    [...workerSrc.matchAll(/const reqDisposeEpoch = disposeEpoch;\s*(?:await\s+)?enqueueOp\(/g)]
      .length,
    3,
  );
  assert.match(
    workerSrc,
    /await ensureLoaded\(\{ emitReady: false, reqDisposeEpoch: myDisposeEpoch \}\);\s*const myLoadEpoch = loadEpoch;/,
  );
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /disposeEpoch \+= 1;\s*loadEpoch \+= 1;/);
});

test("all 5 routes: landmarks, loaders, literal IDs, uploads, Pack Bar, and exact Show the code bounds", () => {
  const fileLines = new Map();
  const linesOf = (abs) => {
    if (!fileLines.has(abs)) fileLines.set(abs, fs.readFileSync(abs, "utf8").split("\n"));
    return fileLines.get(abs);
  };
  for (const { rel, canonical, upload } of ROUTES) {
    const abs = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(abs, "utf8");
    assert.match(
      html,
      new RegExp(`rel="canonical"\\s+href="${canonical.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"`),
      `${rel} canonical`,
    );
    assert.match(html, /<main id="content" tabindex="-1">/, `${rel} <main>`);
    assert.match(html, /<nav class="crumbs"/, `${rel} nav.crumbs`);
    assert.match(html, /<nav class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(
      html,
      /modelId: "Xenova\/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"/,
      `${rel} literal modelId`,
    );
    assert.match(html, /classList\.toggle\("err"/, `${rel} visible .status.err`);
    assert.match(html, /err\?\.isDisposed/, `${rel} isDisposed suppression`);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /role="status"/);
    assert.match(html, /function clearInputError\(\)/, `${rel} defines clearInputError()`);
    assert.match(html, /addEventListener\("input",/, `${rel} wires input error-clearing listener`);
    if (upload) {
      assert.match(html, /type="file"/, `${rel} file input`);
      assert.match(html, /wireFileAndDrop\(/, `${rel} wireFileAndDrop`);
      assert.match(html, /wireWindowPaste\(/, `${rel} wireWindowPaste`);
      assert.match(
        html,
        /finally\s*\{\s*if\s*\(myInputSeq === inputSeq\)\s*\{\s*readingFile = false;\s*syncControls\(\);/,
        `${rel} handleFiles finally resets readingFile`,
      );
    }
    const panels = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(panels.length >= 2, `${rel} has show-code panels`);
    for (const m of panels) {
      const target = path.resolve(path.dirname(abs), m[1]);
      assert.ok(fs.existsSync(target), `${rel} Show the code target ${m[1]} exists`);
      const lines = linesOf(target);
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.ok(end > start && end <= lines.length, `${rel} ${m[1]} range ${start}-${end}`);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?(?:function\s+\w+|class\s+\w+)/,
        `${rel} ${m[1]} start ${start} must be a declaration: ${lines[start - 1]}`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${m[1]} end ${end} must be closing brace`);
    }
  }

  const mm = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.ok(mm.includes("<div data-model-pack></div>"), "multi-model has [data-model-pack]");
  assert.ok(
    mm.indexOf("data-model-pack") < mm.indexOf("nli-stage-cards"),
    "Pack Bar placed ABOVE stage cards",
  );
  assert.equal([...mm.matchAll(/group: false/g)].length, 2, "both stage loaders pass group: false");
  assert.match(mm, /modelId: "Xenova\/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"/);
  assert.match(mm, /modelId: "Xenova\/distilbert-base-multilingual-cased-sentiments-student"/);
  assert.match(mm, /const hasMatrix = matrixRows\.length > 0;/);
  assert.match(mm, /exportCsvBtn\.disabled = !hasMatrix \|\| busyNow;/);
  assert.match(mm, /exportMdBtn\.disabled = !hasMatrix \|\| busyNow;/);
  const clientJs = fs.readFileSync(path.join(MODEL_DIR, "mdeberta.js"), "utf8");
  assert.match(clientJs, /11-language localization matrix/);
});

test("conformance.json and _questions.json are schema-valid", () => {
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.id, "mdeberta-v3-base-xnli-multilingual-nli-2mil7");
  assert.equal(suite.identity.hfId, "Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7");
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.equal(critique.id, "mdeberta-v3-base-xnli-multilingual-nli-2mil7");
  assert.ok(critique.guidanceConsulted.length >= 2);
});
