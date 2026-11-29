// Unit, worker-lifecycle, PCA/clustering/bitext math, formula-safe export, static-invariant,
// NON_LITERAL_STAGE_PATTERNS, Show-the-code boundary, and conformance/critique schema tests for
// models/paraphrase-multilingual-mpnet-base-v2/.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  BACKBONE_MODEL,
  BITEXT_PRESETS,
  clusterByCosine,
  COMBINED_PACK_SIZE_MB,
  computeBitextAlignment,
  computeRetrievalNliVerdict,
  CONTEXT_BUDGET_PRESETS,
  CORPUS_PRESETS,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  detectScriptFamily,
  EMBEDDING_DIM,
  escapeCsvCell,
  fitPca2D,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  l2Norm,
  l2Normalize,
  LICENSE_SPDX,
  MAX_POSITION_EMBEDDINGS,
  MODEL_ID,
  MODEL_MAX_LENGTH,
  MODEL_TASK,
  MODEL_TYPE,
  MULTIMODEL_CORPUS_PRESETS,
  OVERVIEW_PRESETS,
  parseLines,
  parseRaggedCsv,
  parseUploadedDocuments,
  PIPELINE_TASK,
  POOLING,
  projectPca2D,
  rankByQuery,
  SBERT_MAX_SEQ_LENGTH,
  STAGE2_DTYPE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  summarizeVector,
  TEACHER_MODEL,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_CONFIG_BYTES,
  WASM_DTYPE,
  WASM_ONNX_BYTES,
  WASM_SIZE_MB,
  WASM_TOKENIZER_BYTES,
  WASM_TOTAL_BYTES,
  WILD_ANCHORS,
  WILD_DRIFT_SCENARIOS,
  WILD_STRESS_PROBES,
} from "../models/paraphrase-multilingual-mpnet-base-v2/mpnet-multi-core.mjs";
import {
  computeLabelBoxes,
  MdebertaNliClient,
  ParaphraseMpnetEngine,
} from "../models/paraphrase-multilingual-mpnet-base-v2/mpnet-multi.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "paraphrase-multilingual-mpnet-base-v2");

test("metadata constants match verified HF config.json, sentence_bert_config.json, and ?blobs=true", () => {
  assert.equal(MODEL_ID, "Xenova/paraphrase-multilingual-mpnet-base-v2");
  assert.equal(UPSTREAM_MODEL, "sentence-transformers/paraphrase-multilingual-mpnet-base-v2");
  assert.equal(TEACHER_MODEL, "sentence-transformers/paraphrase-mpnet-base-v2");
  assert.equal(BACKBONE_MODEL, "xlm-roberta-base");
  assert.equal(MODEL_TASK, "sentence-similarity");
  assert.equal(PIPELINE_TASK, "feature-extraction");
  assert.equal(ARCHITECTURE, "XLMRobertaModel");
  assert.equal(MODEL_TYPE, "xlm-roberta");
  assert.equal(POOLING, "mean");
  assert.equal(EMBEDDING_DIM, 768);
  assert.equal(VOCAB_SIZE, 250_002);
  assert.equal(MAX_POSITION_EMBEDDINGS, 514);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(SBERT_MAX_SEQ_LENGTH, 128);
  assert.equal(LICENSE_SPDX, "Apache-2.0");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_ONNX_BYTES, 278_647_663);
  assert.equal(WASM_TOKENIZER_BYTES, 17_082_913);
  assert.equal(WASM_CONFIG_BYTES, 1_449);
  assert.equal(WASM_TOTAL_BYTES, 295_732_025);
  assert.equal(WASM_SIZE_MB, 295.7);
  assert.equal(STAGE2_MODEL_ID, "Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_SIZE_MB, 355.0);
  assert.equal(COMBINED_PACK_SIZE_MB, 650.7);
});

test("vector norms, cosine similarity, PCA projection, clustering, bitext alignment, and NLI verdicts", () => {
  assert.ok(Math.abs(l2Norm([3, 4]) - 5) < 1e-12);
  const { vector, norm } = l2Normalize([3, 4]);
  assert.ok(Math.abs(norm - 5) < 1e-12);
  assert.ok(Math.abs(vector[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(vector[1] - 0.8) < 1e-6);

  const zero = l2Normalize([0, 0, NaN]);
  assert.equal(zero.norm, 0);
  assert.deepEqual(Array.from(zero.vector), [0, 0, 0]);
  assert.equal(countNonFinite([1, NaN, Infinity]), 2);

  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1]) - 0) < 1e-12);
  const mat = cosineMatrix([[1, 0], [0, 1], [1, 1]]);
  assert.equal(mat[0][0], 1);
  assert.ok(Math.abs(mat[0][2] - Math.SQRT1_2) < 1e-12);

  const stats = summarizeVector([0.6, -0.8, 0.001, 0]);
  assert.equal(stats.dim, 4);
  assert.equal(stats.topDims[0].index, 1);

  const vecs = [
    [1.0, 0.2, 0.0, 0.0],
    [0.9, -0.1, 0.1, 0.0],
    [-0.9, 0.3, 0.0, 0.1],
    [-1.0, -0.2, -0.1, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
  ];
  const pca = fitPca2D(vecs);
  assert.equal(pca.points.length, vecs.length);
  assert.ok(pca.explained > 0.9);
  for (let i = 0; i < vecs.length; i++) {
    const p = projectPca2D(vecs[i], pca);
    assert.ok(Math.abs(p.x - pca.points[i].x) < 1e-5);
    assert.ok(Math.abs(p.y - pca.points[i].y) < 1e-5);
  }

  const cl = clusterByCosine(
    [{ id: "a" }, { id: "b" }, { id: "c" }],
    [[1, 0, 0], [0.99, 0.14, 0], [0, 1, 0]],
    0.9,
  );
  assert.equal(cl.uniqueCount, 2);
  assert.equal(cl.duplicateCount, 1);

  const ranked = rankByQuery([0, 1, 0], [[1, 0, 0], [0, 1, 0]], [{ id: "x" }, { id: "y" }]);
  assert.equal(ranked[0].item.id, "y");

  const align = computeBitextAlignment([
    [0.9, 0.2],
    [0.1, 0.85],
  ]);
  assert.equal(align.matchedCount, 2);
  assert.equal(align.recallAt1, 1);
  assert.ok(align.meanMargin > 0.7);

  const sup = computeRetrievalNliVerdict(0.81, {
    entailmentProb: 0.88,
    neutralProb: 0.09,
    contradictionProb: 0.03,
  });
  assert.equal(sup.band, "good");

  const con = computeRetrievalNliVerdict(0.84, {
    entailmentProb: 0.04,
    neutralProb: 0.08,
    contradictionProb: 0.88,
  });
  assert.equal(con.band, "bad");
});

test("presets, script detection, ragged CSV/JSON upload parsing, and OWASP formula-safe exports", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 4);
  assert.ok(BITEXT_PRESETS.length >= 2);
  assert.ok(CONTEXT_BUDGET_PRESETS.length >= 2);
  assert.ok(CORPUS_PRESETS.length >= 2);
  assert.equal(WILD_STRESS_PROBES.length, 6);
  assert.equal(WILD_ANCHORS.length, 6);
  assert.ok(WILD_DRIFT_SCENARIOS.length >= 2);
  assert.ok(MULTIMODEL_CORPUS_PRESETS.length >= 3);

  assert.equal(detectScriptFamily("日本語のテスト"), "CJK");
  assert.equal(detectScriptFamily("العربية"), "Arabic");
  assert.equal(detectScriptFamily("हिन्दी"), "Devanagari");
  assert.equal(detectScriptFamily("Русский"), "Cyrillic");
  assert.equal(detectScriptFamily("한국어"), "Hangul");
  assert.equal(detectScriptFamily("Password reset"), "Latin");

  assert.deepEqual(parseLines("a\n\nb\r\nc "), ["a", "b", "c"]);
  const ragged = parseRaggedCsv('id,text\n"1","Error, ""502""\nline2"\n2,Ok');
  assert.equal(ragged[1][1], 'Error, "502"\nline2');
  const csvDocs = parseUploadedDocuments('id,text\nT1,"Line, one"', "test.csv");
  assert.equal(csvDocs[0].text, "Line, one");
  const jsonDocs = parseUploadedDocuments(JSON.stringify([{ id: "J1", text: "Hola" }]), "q.json");
  assert.equal(jsonDocs[0].text, "Hola");

  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell(" =1+1"), "' =1+1");
  assert.equal(escapeCsvCell("\t+2+3"), "'\t+2+3");
  assert.equal(escapeCsvCell("-SUM(A1:A2)"), "'-SUM(A1:A2)");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(formatExportCsv([{ a: "=1", b: 'x,"y"' }], ["a", "b"]), 'a,b\r\n\'=1,"x,""y"""\r\n');

  const json = JSON.parse(formatExportJson({ mode: "test" }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, MODEL_ID);
  assert.equal(json.license, LICENSE_SPDX);
  assert.equal(json.pooling, "mean");
  assert.equal(json.maxPositionEmbeddings, 514);

  const md = formatExportMarkdown("Report", ["Note"], ["c1", "c2"], [{ c1: "a|b", c2: "c" }]);
  assert.ok(md.includes("a\\|b"));
  assert.ok(md.includes(UPSTREAM_MODEL));
});

test("computeLabelBoxes produces non-overlapping bounds at 360px mobile width", () => {
  const boxes = computeLabelBoxes(
    [
      { px: 120, py: 120, w: 60, h: 16 },
      { px: 124, py: 122, w: 60, h: 16 },
      { px: 128, py: 124, w: 60, h: 16 },
      { px: 280, py: 40, w: 64, h: 16 },
    ],
    328,
    260,
    { pad: 8 },
  );
  assert.equal(boxes.length, 4);
  for (let i = 0; i < boxes.length; i++) {
    const a = boxes[i];
    assert.ok(a.x >= 8 && a.x + a.w <= 320);
    assert.ok(a.y >= 8 && a.y + a.h <= 252);
    for (let j = i + 1; j < boxes.length; j++) {
      const b = boxes[j];
      const overlap =
        !(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y);
      assert.equal(overlap, false);
    }
  }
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

test("ParaphraseMpnetEngine & MdebertaNliClient enforce FIFO, coalesced load, teardown, and err.isDisposed", async () => {
  const spawned = [];
  const engine = new ParaphraseMpnetEngine({
    workerFactory: (url) => {
      assert.match(String(url), /paraphrase-multilingual-mpnet-base-v2\/worker\.js$/);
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
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 295.7, pooling: "mean", dim: 768 },
  });
  assert.equal((await l3).dim, 768);

  const e1 = engine.embed(["one"]);
  const e2 = engine.embed(["two"]);
  const embedCalls = () => spawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(embedCalls().length, 1);
  spawned[1].emit("message", {
    data: {
      type: "result",
      id: embedCalls()[0].id,
      flat: new Float64Array(768),
      norms: [1],
      dim: 768,
      n: 1,
      nanCount: 0,
      ms: 45,
    },
  });
  assert.equal((await e1).n, 1);
  assert.equal(embedCalls().length, 2);

  engine.dispose("Released");
  await assert.rejects(e2, (err) => err?.isDisposed === true);
  assert.equal(spawned[1].terminated, true);

  const sSpawned = [];
  const nli = new MdebertaNliClient({
    workerFactory: (url) => {
      assert.match(String(url), /mdeberta-v3-base-xnli-multilingual-nli-2mil7\/worker\.js$/);
      const w = createFakeWorker();
      sSpawned.push(w);
      return w;
    },
  });
  const nl = nli.load();
  sSpawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 355.0 },
  });
  await nl;
  const vp = nli.verifyPair("Das ist nicht erstattungsfähig.", "Refunds are permitted.");
  const req = sSpawned[0].posted.find((m) => m.type === "classify");
  assert.equal(req.hypothesisTemplate, "{}");
  sSpawned[0].emit("message", {
    data: {
      type: "result",
      id: req.id,
      nli: [{ entailmentProb: 0.03, neutralProb: 0.07, contradictionProb: 0.9 }],
      nanCount: 0,
      ms: 120,
    },
  });
  assert.equal((await vp).nli[0].contradictionProb, 0.9);
  nli.dispose("Done");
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
    canonical: "https://webai.show/models/paraphrase-multilingual-mpnet-base-v2/",
    upload: true,
  },
  {
    rel: "basics/index.html",
    canonical: "https://webai.show/models/paraphrase-multilingual-mpnet-base-v2/basics/",
    upload: false,
  },
  {
    rel: "practical/index.html",
    canonical: "https://webai.show/models/paraphrase-multilingual-mpnet-base-v2/practical/",
    upload: true,
  },
  {
    rel: "wild/index.html",
    canonical: "https://webai.show/models/paraphrase-multilingual-mpnet-base-v2/wild/",
    upload: false,
  },
  {
    rel: "multi-model/index.html",
    canonical: "https://webai.show/models/paraphrase-multilingual-mpnet-base-v2/multi-model/",
    upload: true,
  },
];

test("every file: zero .innerHTML, --good/--bad only, zero raw hex, literal stage IDs, no acceptance.json", () => {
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
  assert.match(workerSrc, /task: "feature-extraction"/);
  assert.match(workerSrc, /model: "Xenova\/paraphrase-multilingual-mpnet-base-v2"/);
  assert.match(workerSrc, /dtype: "q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.equal(
    [...workerSrc.matchAll(/const reqDisposeEpoch = disposeEpoch;\s*(?:await\s+)?enqueueOp\(/g)]
      .length,
    4,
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
      /modelId: "Xenova\/paraphrase-multilingual-mpnet-base-v2"/,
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
    mm.indexOf("data-model-pack") < mm.indexOf("mp-stage-cards"),
    "Pack Bar placed ABOVE stage cards",
  );
  assert.equal([...mm.matchAll(/group: false/g)].length, 2, "both stage loaders pass group: false");
  assert.match(mm, /modelId: "Xenova\/paraphrase-multilingual-mpnet-base-v2"/);
  assert.match(mm, /modelId: "Xenova\/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"/);
  assert.match(mm, /siblingLoader\?\.getSnapshot/);
});

test("conformance.json and _questions.json are schema-valid", () => {
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.id, "paraphrase-multilingual-mpnet-base-v2");
  assert.equal(suite.identity.hfId, "sentence-transformers/paraphrase-multilingual-mpnet-base-v2");
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.equal(critique.id, "paraphrase-multilingual-mpnet-base-v2");
  assert.ok(critique.guidanceConsulted.length >= 2);
});
