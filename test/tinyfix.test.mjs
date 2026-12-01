import test from "node:test";
import assert from "node:assert/strict";
import vm from "node:vm";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import {
  applyFixedRule,
  applyFixesToText,
  ARCHITECTURE,
  BASICS_MINIMAL_PAIRS,
  COMBINED_SIZE_MB,
  compareSentimentBeforeAfter,
  computeCandidateSoftmax,
  countWords,
  escapeCsvCell,
  evaluateStressBucket,
  filterFixesByConfidence,
  findCodeRanges,
  formatBatchCsv,
  formatBatchJson,
  formatBatchTxt,
  formatMultiModelCsv,
  formatMultiModelJson,
  formatOverviewJson,
  isBritishSpelling,
  isCheckable,
  isNewerWord,
  MULTIMODEL_PRESETS,
  OVERVIEW_PRESETS,
  padLeftIds,
  parseWordList,
  pickSpellingCandidate,
  PRACTICAL_STARTERS,
  rankWrongWordCandidates,
  STAGE2_DTYPE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  STAGE2_SLUG,
  TINYFIX_BACKEND,
  TINYFIX_DTYPE,
  TINYFIX_LICENSE,
  TINYFIX_MODEL_ID,
  TINYFIX_REVISION,
  TINYFIX_SIZE_MB,
  TINYFIX_SLUG,
  TINYFIX_TASK,
  TINYFIX_TOTAL_BYTES,
  tokenizeForTinyfix,
  typoCost,
  validateUploadFile,
  WILD_STRESS_BUCKETS,
  WordTrie,
} from "../models/tinyfix/tinyfix-core.mjs";
import { isCancelledError, Sst2StageClient, TinyFixEngine } from "../models/tinyfix/tinyfix.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const MODEL_DIR = join(process.cwd(), "models", "tinyfix");
const ROUTES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];

class MockWorker {
  constructor() {
    this.listeners = new Map();
    this.posted = [];
    this.terminated = false;
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  postMessage(msg) {
    this.posted.push(msg);
  }
  emit(type, payload) {
    for (const fn of this.listeners.get(type) || []) fn(payload);
  }
  terminate() {
    this.terminated = true;
  }
}

test("Verified model constants and preset libraries match paperweight/tinyfix HF metadata", () => {
  assert.equal(TINYFIX_SLUG, "tinyfix");
  assert.equal(TINYFIX_MODEL_ID, "paperweight/tinyfix");
  assert.equal(TINYFIX_REVISION, "5b1491e3e3a59ca75a51a952912ca1200b172d87");
  assert.equal(TINYFIX_TASK, "text2text-generation");
  assert.equal(TINYFIX_BACKEND, "wasm");
  assert.equal(TINYFIX_DTYPE, "quint8");
  assert.equal(TINYFIX_LICENSE, "MIT");
  assert.equal(TINYFIX_TOTAL_BYTES, 3_549_457);
  assert.equal(TINYFIX_SIZE_MB, 3.55);

  assert.equal(ARCHITECTURE.parameters, "1.9M");
  assert.equal(ARCHITECTURE.embeddingDim, 64);
  assert.equal(ARCHITECTURE.hiddenSize, 256);
  assert.equal(ARCHITECTURE.leftWindow, 16);
  assert.equal(ARCHITECTURE.rightWindow, 4);
  assert.equal(ARCHITECTURE.candidateSlots, 9);

  assert.equal(STAGE2_SLUG, "distilbert-base-uncased-finetuned-sst-2-english");
  assert.equal(STAGE2_MODEL_ID, "Xenova/distilbert-base-uncased-finetuned-sst-2-english");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_SIZE_MB, 68.29);
  assert.equal(COMBINED_SIZE_MB, 71.84);

  assert.equal(OVERVIEW_PRESETS.length, 4);
  assert.equal(BASICS_MINIMAL_PAIRS.length, 5);
  assert.equal(PRACTICAL_STARTERS.length, 4);
  assert.equal(WILD_STRESS_BUCKETS.length, 5);
  assert.equal(MULTIMODEL_PRESETS.length, 4);
});

test("QWERTY typoCost, WordTrie 1-2 edit search, contractions, British & code guards work cleanly", () => {
  assert.ok(typoCost("teh", "the") < typoCost("txz", "the"));
  assert.ok(typoCost("recieve", "receive") < typoCost("rxzxeve", "receive"));

  const trie = new WordTrie(["the", "their", "there", "from", "form", "receive", "separate"]);
  const hits1 = trie.search("teh", 1).map((m) => ["the", "their", "there", "from", "form", "receive", "separate"][m.index]);
  assert.ok(hits1.includes("the"));
  const hits2 = trie.search("recieve", 2).map((m) => ["the", "their", "there", "from", "form", "receive", "separate"][m.index]);
  assert.ok(hits2.includes("receive"));

  assert.equal(applyFixedRule("dont"), "don't");
  assert.equal(applyFixedRule("Dont"), "Don't");
  assert.equal(applyFixedRule("im"), "I'm");
  assert.equal(applyFixedRule("i"), "I");
  assert.equal(applyFixedRule("hello"), null);

  assert.equal(isBritishSpelling("colour", (w) => w === "color"), true);
  assert.equal(isBritishSpelling("theatre", () => false), true);
  assert.equal(isNewerWord("frontend"), true);
  assert.equal(isNewerWord("kombucha"), true);

  assert.equal(isCheckable("HTTP", "use "), false);
  assert.equal(isCheckable("camelCase", "call "), false);
  assert.equal(isCheckable("Paris", "in "), false);
  assert.equal(isCheckable("Their", "First sentence. "), true);

  const ranges = findCodeRanges("Run `const form = 1` now.\n```js\nconst their = 2;\n```");
  assert.equal(ranges.length, 2);

  const toks = tokenizeForTinyfix("Hello Alice in 2026!", true);
  assert.deepEqual(toks, ["hello", "<name>", "in", "2026", "!"]);
  assert.deepEqual(padLeftIds([3, 10], 4), [0, 0, 3, 10]);

  const parsed = parseWordList("the 1000\nfrom 500\n");
  assert.equal(parsed.length, 2);
  assert.equal(parsed[0].word, "the");
});

test("Candidate ranking, softmax, confidence filtering, and inline diff segmentation behave deterministically", () => {
  const spellingPick = pickSpellingCandidate([
    { word: "receive", cost: 1.2, logFrequency: -8.0, contextGain: 4.5 },
    { word: "relieve", cost: 2.4, logFrequency: -10.0, contextGain: -0.5 },
  ]);
  assert.equal(spellingPick.word, "receive");
  assert.ok(spellingPick.confidence > 0.9);

  const items = [
    { word: "from", margin: 6.2, cost: 1.2, isKnownMixup: true },
    { word: "firm", margin: -1.1, cost: 1.6, isKnownMixup: false },
  ];
  const eager = rankWrongWordCandidates("form", items, "eager");
  const careful = rankWrongWordCandidates("form", items, "careful");
  assert.equal(eager.accepted.word, "from");
  assert.equal(careful.accepted.word, "from");

  const marginal = [{ word: "there", margin: 4.5, cost: 1.5, isKnownMixup: true }];
  assert.equal(rankWrongWordCandidates("their", marginal, "eager").accepted.word, "there");
  assert.equal(rankWrongWordCandidates("their", marginal, "careful").accepted, null);

  const probs = computeCandidateSoftmax([
    { word: "from", logit: 6.0 },
    { word: "form", logit: 1.0 },
  ]);
  assert.ok(probs[0].prob > 0.99);
  assert.ok(Math.abs(probs[0].prob + probs[1].prob - 1) < 0.01);

  const { applied, suppressed } = filterFixesByConfidence(
    [
      { id: "f1", from: 15, to: 19, original: "form", replacement: "from", confidence: 0.98 },
      { id: "f2", from: 30, to: 35, original: "their", replacement: "there", confidence: 0.62 },
    ],
    0.75,
  );
  assert.equal(applied.length, 1);
  assert.equal(suppressed.length, 1);

  const diff = applyFixesToText("I got a letter form the harbor.", applied);
  assert.equal(diff.cleanedText, "I got a letter from the harbor.");
  assert.equal(diff.segments.length, 3);
  assert.equal(diff.segments[1].kind, "edit");
  assert.equal(diff.segments[1].original, "form");
  assert.equal(diff.segments[1].replacement, "from");
  assert.equal(countWords(diff.cleanedText), 7);
});

test("validateUploadFile enforces plain-text extensions, size cap, and binary rejection", () => {
  const ok = validateUploadFile({ name: "draft.md", size: 42, text: "Their is a note." });
  assert.equal(ok.ok, true);
  assert.equal(ok.text, "Their is a note.");

  const badExt = validateUploadFile({ name: "malware.exe", size: 120, text: "MZ..." });
  assert.equal(badExt.ok, false);
  assert.match(badExt.error, /Unsupported file/i);

  const badNull = validateUploadFile({ name: "binary.txt", size: 20, text: "abc\u0000def" });
  assert.equal(badNull.ok, false);
  assert.match(badNull.error, /binary null bytes/i);

  const badSize = validateUploadFile({ name: "huge.txt", size: 900_000, text: "hello" });
  assert.equal(badSize.ok, false);
  assert.match(badSize.error, /exceeds/i);
});

test("Wild stress grader, Multi-model Before/After comparator, and OWASP exports work cleanly", () => {
  const evPass = evaluateStressBucket(WILD_STRESS_BUCKETS[3], []);
  assert.equal(evPass.verdict, "Pass");
  assert.equal(evPass.protectedPreservedPct, 100);

  const evFp = evaluateStressBucket(WILD_STRESS_BUCKETS[3], [
    { original: "HTTP", replacement: "http" },
  ]);
  assert.equal(evFp.verdict, "False positive");
  assert.deepEqual(evFp.violatedProtected, ["HTTP"]);

  const cmp = compareSentimentBeforeAfter(
    { label: "POSITIVE", positive: 0.72, negative: 0.28, confidence: 0.72, margin: 0.94, tokenCount: 28, subwordCount: 9, nanCount: 0 },
    { label: "POSITIVE", positive: 0.99, negative: 0.01, confidence: 0.99, margin: 4.6, tokenCount: 22, subwordCount: 2, nanCount: 0 },
    { appliedCount: 4, nanCount: 0 },
  );
  assert.equal(cmp.subwordReduction, 7);
  assert.ok(cmp.deltaPositive > 0.25);
  assert.ok(cmp.deltaMargin > 3.5);
  assert.equal(cmp.nanCount, 0);

  assert.equal(escapeCsvCell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-2+3"), "'-2+3");
  assert.equal(escapeCsvCell("@SUM(A1:A2)"), "'@SUM(A1:A2)");

  const docs = [
    {
      id: "d1",
      title: "=EvilTitle",
      category: "Ops",
      state: "done",
      text: "Their is a note.",
      result: {
        wordsChecked: 4,
        ms: 12,
        nanCount: 0,
        appliedCount: 1,
        suppressedCount: 0,
        cleanedText: "There is a note.",
        applied: [
          { original: "+bad", replacement: "@fixed", kind: "context", confidence: 0.95, margin: 5.1, cost: 1.2, from: 0, to: 5 },
        ],
      },
    },
  ];
  const txt = formatBatchTxt(docs);
  assert.ok(txt.includes("There is a note."));
  const csv = formatBatchCsv(docs);
  assert.ok(csv.includes("'=EvilTitle"));
  assert.ok(csv.includes("'+bad"));
  assert.ok(csv.includes("'@fixed"));
  const batchJson = JSON.parse(formatBatchJson(docs, { mode: "eager", confidenceThreshold: 0.7 }));
  assert.equal(batchJson.hfId, TINYFIX_MODEL_ID);
  assert.equal(JSON.parse(formatOverviewJson({ ok: true })).hfId, TINYFIX_MODEL_ID);

  const mmCsv = formatMultiModelCsv({
    rawText: "=Raw",
    cleanedText: "+Clean",
    before: { label: "NEGATIVE", positive: 0.2, negative: 0.8, margin: 1.2, tokenCount: 20, subwordCount: 6 },
    after: { label: "POSITIVE", positive: 0.9, negative: 0.1, margin: 3.4, tokenCount: 16, subwordCount: 1 },
    comparison: { fixesApplied: 3 },
  });
  assert.ok(mmCsv.includes("'=Raw"));
  assert.ok(mmCsv.includes("'+Clean"));
  assert.equal(JSON.parse(formatMultiModelJson({ ok: true })).stage2HfId, STAGE2_MODEL_ID);
});

test("TinyFixEngine and Sst2StageClient enforce coalesced load, FIFO order, and clean cancelled dispose", async () => {
  const workers = [];
  const engine = new TinyFixEngine({
    workerFactory: () => {
      const w = new MockWorker();
      workers.push(w);
      return w;
    },
  });

  const pLoad1 = engine.load();
  const pLoad2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  workers[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "quint8", vocabCount: 20000, wordsCount: 80000 },
  });
  await Promise.all([pLoad1, pLoad2]);
  assert.equal(engine.ready, true);

  const pCheck = engine.check("Their is a note.", { mode: "eager" });
  const req = workers[0].posted.find((m) => m.type === "check");
  assert.ok(req?.id);

  engine.dispose("Release clicked");
  assert.equal(workers[0].terminated, true);
  assert.equal(engine.ready, false);
  await assert.rejects(pCheck, (err) => isCancelledError(err) === true);

  // Stage 2 SST-2 client lifecycle check
  const s2Workers = [];
  const sst2 = new Sst2StageClient({
    workerFactory: () => {
      const w = new MockWorker();
      s2Workers.push(w);
      return w;
    },
  });
  const s2Load = sst2.load();
  s2Workers[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  await s2Load;
  const s2Batch = sst2.classifyBatch(["raw", "clean"]);
  const s2Req = s2Workers[0].posted.find((m) => m.type === "classifyBatch");
  s2Workers[0].emit("message", {
    data: { type: "batchResult", id: s2Req.id, results: [{ label: "POSITIVE" }, { label: "POSITIVE" }], ms: 18 },
  });
  const out = await s2Batch;
  assert.equal(out.results.length, 2);
  sst2.dispose();
  assert.equal(s2Workers[0].terminated, true);
});

test("Static security, design-system, conformance, show-code & literal-stage contracts across all 5 routes", () => {
  const walk = (dir) => {
    const out = [];
    for (const ent of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, ent.name);
      if (ent.isDirectory()) out.push(...walk(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walk(MODEL_DIR);
  const mediaFiles = allFiles.filter((f) =>
    /\.(png|jpg|jpeg|webp|gif|wav|mp3|ogg|flac|webm|m4a|opus)$/i.test(f),
  );
  assert.deepEqual(mediaFiles, [], "Must NOT bundle unledgered binary image/audio files");

  const css = readFileSync(join(MODEL_DIR, "tinyfix.css"), "utf8");
  const cssNoComments = css.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.ok(!/#[0-9a-f]{3,8}\b/i.test(cssNoComments), "tinyfix.css must contain zero raw hex colors");
  assert.ok(
    cssNoComments.includes("[hidden]") && cssNoComments.includes("display: none !important"),
    "tinyfix.css must declare [hidden]{display:none !important}",
  );
  assert.ok(!/border[^:]*:[^;]*\bdashed\b/i.test(cssNoComments), "tinyfix.css must have zero dashed borders");
  assert.ok(!/border-radius:\s*999px/i.test(cssNoComments), "tinyfix.css must have zero 999px pill soup");
  assert.ok(!/--(?:ok|err)\b/.test(cssNoComments), "tinyfix.css must not use nonexistent --ok/--err tokens");

  for (const rel of ROUTES) {
    const html = readFileSync(join(MODEL_DIR, rel), "utf8");
    const htmlNoSvg = html.replace(/<link[^>]+image\/svg\+xml[^>]*>/gi, "");
    assert.ok(!html.includes(".innerHTML"), `${rel} must not use .innerHTML`);
    assert.ok(!/#[0-9a-f]{6}\b/i.test(htmlNoSvg), `${rel} must not contain raw hex colors outside SVG`);
    assert.ok(html.includes("createModelLoader"), `${rel} must adopt shared createModelLoader`);
    assert.ok(html.includes("paperweight/tinyfix"), `${rel} must cite literal paperweight/tinyfix`);
    assert.ok(
      !/@(?:huggingface\/transformers|onnxruntime-web)@[0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`]/i.test(html),
      `${rel} must have zero @version: prose punctuation hazards`,
    );
  }

  // Overview app-first hierarchy & required identity strings
  const overview = readFileSync(join(MODEL_DIR, "index.html"), "utf8");
  assert.ok(overview.indexOf("Live Contextual Proofreader") < overview.indexOf("At a glance"));
  assert.ok(overview.includes("paperweight/tinyfix"));
  assert.ok(overview.includes("text2text-generation"));
  assert.ok(overview.includes("quint8"));
  assert.ok(overview.includes("MIT"));

  // Multi-model must mount <div data-model-pack></div> before .tf-stage-cards with tuckIndividual: true
  const mm = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.ok(mm.includes("<div data-model-pack></div>"));
  assert.ok(mm.indexOf("<div data-model-pack></div>") < mm.indexOf("tf-stage-cards"));
  assert.ok(mm.includes("tuckIndividual: true"));
  assert.ok(mm.includes("Xenova/distilbert-base-uncased-finetuned-sst-2-english"));
  assert.ok(mm.includes("distilbert-base-uncased-finetuned-sst-2-english/worker.js"));

  // Worker & client checks
  const workerSrc = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
  assert.ok(workerSrc.includes("onnxruntime-web@1.21.0"));
  assert.ok(!workerSrc.includes(".innerHTML"));

  const clientSrc = readFileSync(join(MODEL_DIR, "tinyfix.js"), "utf8");
  assert.ok(!clientSrc.includes(".innerHTML"));
  assert.ok(!/#[0-9a-f]{3,8}\b/i.test(clientSrc.replace(/\/\*[\s\S]*?\*\//g, "")));

  // Conformance suite check
  const conf = JSON.parse(readFileSync(join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  assert.equal(conf.id, "tinyfix");
  assert.equal(conf.identity.hfId, "paperweight/tinyfix");
  assert.equal(conf.identity.task, "text2text-generation");
  assert.equal(conf.identity.backend, "wasm");
  assert.equal(conf.suiteHash, computeSuiteHash(conf.assertions));

  // Critique check if present
  const qPath = join(MODEL_DIR, "_questions.json");
  if (existsSync(qPath)) {
    const critique = JSON.parse(readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(critique), []);
  }
});

test("Every show-code data-lines range aligns to exact function/class boundaries and parses via vm.Script", () => {
  const showCodeRe =
    /<details\s+class="show-code"\s+data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)">/g;
  let checked = 0;
  for (const rel of ROUTES) {
    const routePath = join(MODEL_DIR, rel);
    const html = readFileSync(routePath, "utf8");
    const routeDir = join(routePath, "..");
    for (const m of html.matchAll(showCodeRe)) {
      const [, srcRel, startStr, endStr] = m;
      const start = Number(startStr);
      const end = Number(endStr);
      const srcPath = join(routeDir, srcRel);
      const lines = readFileSync(srcPath, "utf8").split("\n");
      assert.ok(start >= 1 && end <= lines.length && start < end, `${rel}: invalid range ${start}-${end}`);
      const firstLine = lines[start - 1];
      const lastLine = lines[end - 1];
      assert.match(
        firstLine,
        /^(?:export\s+)?(?:async\s+)?(?:function|class)\s+/,
        `${rel}: ${srcRel}:${start} must start on function/class declaration (got "${firstLine}")`,
      );
      assert.equal(lastLine.trim(), "}", `${rel}: ${srcRel}:${end} must end on "}" (got "${lastLine}")`);
      const snippet = lines.slice(start - 1, end).join("\n");
      const openCount = (snippet.match(/\{/g) || []).length;
      const closeCount = (snippet.match(/\}/g) || []).length;
      assert.equal(openCount, closeCount, `${rel}: ${srcRel}:${start}-${end} unbalanced braces`);
      // Verify snippet parses cleanly as standalone JS once leading `export ` is stripped
      const parseable = snippet.replace(/^export\s+/, "");
      new vm.Script(parseable);
      checked += 1;
    }
  }
  assert.equal(checked, 10, "Expected 10 show-code panels across all 5 routes");
});

test("Zero NON_LITERAL_STAGE_PATTERNS hits across all HTML/JS/MJS files in models/tinyfix/", () => {
  const blankNonScript = (html) => {
    const out = html.replace(/[^\n]/g, " ").split("");
    const re = /<script\b[^>]*>([\s\S]*?)<\/script>/gi;
    let m;
    while ((m = re.exec(html))) {
      const start = m.index + m[0].indexOf(">") + 1;
      for (let i = 0; i < m[1].length; i++) out[start + i] = m[1][i];
    }
    return out.join("");
  };
  const blankStringsAndComments = (src) => {
    const out = src.split("");
    const n = src.length;
    let i = 0;
    while (i < n) {
      const ch = src[i];
      if (ch === "/" && src[i + 1] === "/") {
        while (i < n && src[i] !== "\n") {
          out[i] = " ";
          i++;
        }
      } else if (ch === "/" && src[i + 1] === "*") {
        while (i < n && !(src[i] === "*" && src[i + 1] === "/")) {
          if (src[i] !== "\n") out[i] = " ";
          i++;
        }
        for (let k = 0; k < 2 && i < n; k++, i++) if (src[i] !== "\n") out[i] = " ";
      } else if (ch === '"' || ch === "'" || ch === "`") {
        const quote = ch;
        i++;
        while (i < n && src[i] !== quote) {
          if (quote !== "`" && src[i] === "\n") break;
          if (src[i] !== "\n") out[i] = " ";
          i++;
          if (src[i - 1] === "\\" && i < n) {
            if (src[i] !== "\n") out[i] = " ";
            i++;
          }
        }
        i++;
      } else {
        i++;
      }
    }
    return out.join("");
  };
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  const walk = (dir) => {
    const out = [];
    for (const ent of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, ent.name);
      if (ent.isDirectory()) out.push(...walk(full));
      else if (/\.(html|m?js)$/i.test(ent.name)) out.push(full);
    }
    return out;
  };
  const hits = [];
  for (const full of walk(MODEL_DIR)) {
    const src = readFileSync(full, "utf8");
    const scan = blankStringsAndComments(full.endsWith(".html") ? blankNonScript(src) : src);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      let m;
      while ((m = re.exec(scan))) {
        hits.push({ file: full, snippet: src.slice(m.index, m.index + 80).replace(/\s+/g, " ") });
        if (re.lastIndex === m.index) re.lastIndex++;
      }
    }
  }
  assert.deepEqual(hits, [], `Unexpected non-literal stage loads: ${JSON.stringify(hits)}`);
});
