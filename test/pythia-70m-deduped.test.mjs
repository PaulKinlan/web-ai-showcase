import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import {
  analyzeTokenPieces,
  ARCHITECTURE,
  auditContinuationEntities,
  BASICS_PRESETS,
  clampGenOptions,
  computeRepetitionMetrics,
  computeTopKFromLogits,
  escapeCsvCell,
  findFirstDivergenceIndex,
  formatAuditCsv,
  formatAuditJson,
  formatBatchCsv,
  formatPythiaJson,
  formatVisibleToken,
  MODEL_DTYPE,
  MODEL_EXACT_BYTES,
  MODEL_ID,
  MODEL_SIZE_MB,
  MULTIMODEL_PRESETS,
  normalizeEntityKey,
  PRACTICAL_STARTERS,
  PROMPT_STARTERS,
  STAGE2_MODEL_ID,
  UPSTREAM_ID,
  utf8ByteLength,
  WILD_EXPERIMENTS,
} from "../models/pythia-70m-deduped/pythia-core.mjs";
import { computeSuiteHash, validateCritique } from "../scripts/conformance-lib.mjs";

const MODEL_DIR = join(process.cwd(), "models", "pythia-70m-deduped");
const ROUTES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];

test("Verified model constants and preset libraries match EleutherAI/pythia-70m-deduped spec", () => {
  assert.equal(UPSTREAM_ID, "EleutherAI/pythia-70m-deduped");
  assert.equal(MODEL_ID, "Xenova/pythia-70m-deduped");
  assert.equal(STAGE2_MODEL_ID, "Xenova/bert-base-NER");
  assert.equal(MODEL_DTYPE, "q8");
  assert.equal(MODEL_SIZE_MB, 73.6);
  assert.equal(MODEL_EXACT_BYTES, 73556820);

  assert.equal(ARCHITECTURE.className, "GPTNeoXForCausalLM");
  assert.equal(ARCHITECTURE.modelType, "gpt_neox");
  assert.equal(ARCHITECTURE.layers, 6);
  assert.equal(ARCHITECTURE.heads, 8);
  assert.equal(ARCHITECTURE.hiddenSize, 512);
  assert.equal(ARCHITECTURE.rotaryPct, 0.25);
  assert.equal(ARCHITECTURE.useParallelResidual, true);
  assert.equal(ARCHITECTURE.maxPositionEmbeddings, 2048);
  assert.equal(ARCHITECTURE.vocabSize, 50304);
  assert.equal(ARCHITECTURE.eosTokenId, 0);

  assert.equal(PROMPT_STARTERS.length, 4);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(PRACTICAL_STARTERS.length, 4);
  assert.equal(WILD_EXPERIMENTS.length, 4);
  assert.equal(MULTIMODEL_PRESETS.length, 4);
});

test("clampGenOptions bounds hyperparameters safely", () => {
  const clamped = clampGenOptions({
    maxNewTokens: 999,
    doSample: true,
    temperature: 9.5,
    topK: 0,
    topP: -2,
    repetitionPenalty: 3.5,
  });
  assert.equal(clamped.maxNewTokens, 160);
  assert.equal(clamped.doSample, true);
  assert.equal(clamped.temperature, 2.0);
  assert.equal(clamped.topK, 40);
  assert.equal(clamped.topP, 0.05);
  assert.equal(clamped.repetitionPenalty, 1.6);

  const defaults = clampGenOptions({});
  assert.equal(defaults.maxNewTokens, 32);
  assert.equal(defaults.doSample, false);
  assert.equal(defaults.repetitionPenalty, 1.08);
});

test("computeTopKFromLogits computes stable softmax top-K, entropy, perplexity, and NaN count", () => {
  const logits = new Float32Array([0, 4, 2, -1, Number.NaN, 6]);
  const res = computeTopKFromLogits(logits, 3, {
    temperature: 1.0,
    decodeToken: (id) => `tok_${id}`,
  });
  assert.equal(res.totalVocab, 6);
  assert.equal(res.nanCount, 1);
  assert.equal(res.topK.length, 3);
  assert.equal(res.topK[0].id, 5);
  assert.equal(res.topK[0].text, "tok_5");
  assert.equal(res.topK[1].id, 1);
  assert.equal(res.topK[2].id, 2);
  assert.ok(res.topK[0].prob > 0.85 && res.topK[0].prob < 0.92);
  assert.ok(res.entropyBits > 0 && res.perplexity > 1);

  // Higher temperature flattens distribution and increases Shannon entropy.
  const hot = computeTopKFromLogits(logits, 3, { temperature: 2.0 });
  assert.ok(hot.entropyBits > res.entropyBits);
  assert.ok(hot.topK[0].prob < res.topK[0].prob);
});

test("formatVisibleToken, utf8ByteLength, and analyzeTokenPieces compute BPE + RoPE stats", () => {
  assert.equal(formatVisibleToken(" Paris\n\t"), "␣Paris↵⇥");
  assert.equal(formatVisibleToken(""), "∅");
  assert.equal(utf8ByteLength("café"), 5);

  const pieces = [
    { id: 510, text: "The", bytes: 3, isSpecial: false },
    { id: 5347, text: " capital", bytes: 8, isSpecial: false },
    { id: 187, text: "\n", bytes: 1, isSpecial: false },
    { id: 0, text: "<|endoftext|>", bytes: 13, isSpecial: true },
  ];
  const stats = analyzeTokenPieces(pieces);
  assert.equal(stats.tokenCount, 4);
  assert.equal(stats.leadingSpaceCount, 1);
  assert.equal(stats.newlineCount, 1);
  assert.equal(stats.specialCount, 1);
  assert.equal(stats.contextLimit, 2048);
  assert.equal(stats.rotaryDimsPerHead, 16);
  assert.equal(stats.passthroughDimsPerHead, 48);
});

test("computeRepetitionMetrics distinguishes clean continuations from greedy repetition loops", () => {
  const clean = computeRepetitionMetrics(
    "Write-ahead logging records every mutation sequentially before flushing dirty pages to storage.",
    [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
  );
  assert.equal(clean.verdict, "clean");
  assert.equal(clean.distinct2, 1);
  assert.equal(clean.maxLoopRepeats, 1);

  const looping = computeRepetitionMetrics(
    "check the sensor reading check the sensor reading check the sensor reading check the sensor reading",
    [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4],
  );
  assert.equal(looping.verdict, "looping");
  assert.equal(looping.maxLoopRepeats, 4);
  assert.equal(looping.loopPeriod, 4);
  assert.ok(looping.distinct2 < 0.45);

  assert.equal(findFirstDivergenceIndex([1, 2, 3], [1, 2, 3]), -1);
  assert.equal(findFirstDivergenceIndex([1, 2, 9], [1, 2, 4]), 2);
});

test("auditContinuationEntities separates prompt, grounded, and newly invented NER spans", () => {
  const prompt = "In Paris, European Space Agency engineers met delegates from Berlin to review";
  const generated = " proposals submitted by Paris and Geneva officials alongside Dr. Karl Weber.";
  const full = prompt + generated;

  const promptSpans = [
    { type: "LOC", text: "Paris", start: 3, end: 8, score: 0.99 },
    { type: "ORG", text: "European Space Agency", start: 10, end: 31, score: 0.97 },
    { type: "LOC", text: "Berlin", start: 61, end: 67, score: 0.99 },
  ];
  const paris2 = full.indexOf("Paris", prompt.length);
  const geneva = full.indexOf("Geneva", prompt.length);
  const weber = full.indexOf("Karl Weber", prompt.length);
  const fullSpans = [
    ...promptSpans,
    { type: "LOC", text: "Paris", start: paris2, end: paris2 + 5, score: 0.98 },
    { type: "LOC", text: "Geneva", start: geneva, end: geneva + 6, score: 0.96 },
    { type: "PER", text: "Karl Weber", start: weber, end: weber + 10, score: 0.94 },
  ];

  const audit = auditContinuationEntities(prompt, generated, promptSpans, fullSpans);
  assert.equal(normalizeEntityKey("  Paris, "), "paris");
  assert.equal(audit.stats.promptCount, 3);
  assert.equal(audit.stats.continuationCount, 3);
  assert.equal(audit.stats.groundedCount, 1);
  assert.equal(audit.stats.inventedCount, 2);
  assert.equal(audit.groundedContinuationEntities[0].text, "Paris");
  assert.deepEqual(
    audit.inventedEntities.map((e) => e.text),
    ["Geneva", "Karl Weber"],
  );
  assert.equal(audit.stats.inventedByType.LOC, 1);
  assert.equal(audit.stats.inventedByType.PER, 1);
});

test("OWASP-safe CSV and JSON formatters neutralize formula injection", () => {
  assert.equal(escapeCsvCell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-2+3"), "'-2+3");
  assert.equal(escapeCsvCell("@SUM(A1:A2)"), "'@SUM(A1:A2)");

  const batchCsv = formatBatchCsv([
    {
      id: "row-1",
      label: "=EvilLabel",
      category: "ops-log",
      state: "done",
      prefix: "Log:",
      result: {
        generated: "+Injected",
        promptTokens: 2,
        tokens: 8,
        ms: 100,
        repetition: { distinct2: 0.85 },
      },
    },
  ]);
  assert.ok(batchCsv.includes("'=EvilLabel"));
  assert.ok(batchCsv.includes("'+Injected"));

  const auditCsv = formatAuditCsv(
    {
      fullEntities: [
        {
          text: "@MaliciousOrg",
          type: "ORG",
          status: "invented",
          inContinuation: true,
          score: 0.91,
          start: 20,
          end: 33,
        },
      ],
    },
    { prompt: "-LeadingDashPrompt" },
  );
  assert.ok(auditCsv.includes("'@MaliciousOrg"));
  assert.ok(auditCsv.includes("'-LeadingDashPrompt"));

  const pythiaJson = JSON.parse(formatPythiaJson({ ok: true }));
  assert.equal(pythiaJson.model, MODEL_ID);
  assert.equal(pythiaJson.upstream, UPSTREAM_ID);

  const auditJson = JSON.parse(formatAuditJson({ ok: true }));
  assert.equal(auditJson.stage1Model, MODEL_ID);
  assert.equal(auditJson.stage2Model, STAGE2_MODEL_ID);
});

test("Static security, design-system, runtime-pin & multi-model contracts across all 5 routes", () => {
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
    /\.(png|jpg|jpeg|webp|gif|wav|mp3|ogg|flac|webm|m4a|opus)$/i.test(f)
  );
  assert.deepEqual(mediaFiles, [], "Must NOT bundle unledgered image or audio files");

  const css = readFileSync(join(MODEL_DIR, "pythia.css"), "utf8");
  const cssNoComments = css.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.ok(
    !/#[0-9a-f]{3,8}\b/i.test(cssNoComments),
    "pythia.css must contain zero raw hex colors",
  );
  assert.ok(
    cssNoComments.includes("[hidden]") && cssNoComments.includes("display: none !important"),
    "pythia.css must declare [hidden]{display:none !important}",
  );
  assert.ok(
    !/border[^:]*:[^;]*\bdashed\b/i.test(cssNoComments),
    "pythia.css must contain zero dashed action/upload borders",
  );
  assert.ok(
    !/border-radius:\s*999px/i.test(cssNoComments),
    "pythia.css must contain zero 999px pill soup",
  );

  for (const rel of ROUTES) {
    const html = readFileSync(join(MODEL_DIR, rel), "utf8");
    assert.ok(!html.includes(".innerHTML"), `${rel} must not use .innerHTML`);
    assert.ok(!/#[0-9a-f]{6}\b/i.test(html), `${rel} must not contain raw hex colors`);
    assert.ok(html.includes("createModelLoader"), `${rel} must adopt shared createModelLoader`);
    assert.ok(
      html.includes("Xenova/pythia-70m-deduped"),
      `${rel} must cite literal Xenova/pythia-70m-deduped modelId`,
    );
    assert.ok(
      !html.includes("neurobert-ner"),
      `${rel} must NOT pair with unmerged neurobert-ner`,
    );
    assert.ok(
      !/@huggingface\/transformers@[0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`]/i.test(html),
      `${rel} must have zero @version: prose punctuation hazards`,
    );
  }

  // Overview must present interactive studio BEFORE At a glance and state base non-instruct notice.
  const overview = readFileSync(join(MODEL_DIR, "index.html"), "utf8");
  assert.ok(overview.indexOf("Streaming Continuation Console") < overview.indexOf("At a glance"));
  assert.ok(overview.includes("EleutherAI/pythia-70m-deduped"));
  assert.ok(/base\s+non-instruct/i.test(overview));

  // Multi-model must pair ONLY already-built bert-ner with createModelPack({ tuckIndividual: true }).
  const mm = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.ok(mm.includes("<div data-model-pack></div>"));
  assert.ok(mm.indexOf("<div data-model-pack></div>") < mm.indexOf("py-stage-cards"));
  assert.ok(mm.includes("tuckIndividual: true"));
  assert.ok(mm.includes("Xenova/bert-base-NER"));
  assert.ok(mm.includes("bert-ner/worker.js"));

  // Worker must use shared ../../lib/webai.js (no local pin override) and literal pipeline() call.
  const workerSrc = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
  assert.ok(workerSrc.includes('from "../../lib/webai.js"'));
  assert.ok(
    workerSrc.includes('pipeline("text-generation", "Xenova/pythia-70m-deduped"'),
    "worker.js must use literal pipeline('text-generation', 'Xenova/pythia-70m-deduped', ...)",
  );
  assert.ok(workerSrc.includes("TextStreamer"));
  assert.ok(!workerSrc.includes(".innerHTML"));

  const clientSrc = readFileSync(join(MODEL_DIR, "pythia.js"), "utf8");
  assert.ok(!clientSrc.includes(".innerHTML"));
  assert.ok(!/#[0-9a-f]{3,8}\b/i.test(clientSrc.replace(/\/\*[\s\S]*?\*\//g, "")));
  assert.ok(clientSrc.includes("../bert-ner/worker.js"));

  // Conformance suite hash must match exact computeSuiteHash(assertions).
  const conf = JSON.parse(readFileSync(join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.equal(conf.id, "pythia-70m-deduped");
  assert.equal(conf.identity.hfId, "EleutherAI/pythia-70m-deduped");
  assert.equal(conf.suiteHash, computeSuiteHash(conf.assertions));

  // Critique artifact must pass validateCritique cleanly if present.
  const qPath = join(MODEL_DIR, "_questions.json");
  if (existsSync(qPath)) {
    const critique = JSON.parse(readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(critique), []);
  }
});

test("Every show-code data-lines range aligns to exact function/class boundaries with balanced braces", () => {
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
      assert.ok(
        start >= 1 && end <= lines.length && start < end,
        `${rel}: invalid range ${start}-${end} on ${srcRel}`,
      );
      const firstLine = lines[start - 1];
      const lastLine = lines[end - 1];
      assert.match(
        firstLine,
        /^(?:export\s+)?(?:async\s+)?(?:function|class)\s+/,
        `${rel}: ${srcRel}:${start} must start on a function/class declaration (got "${firstLine}")`,
      );
      assert.equal(
        lastLine.trim(),
        "}",
        `${rel}: ${srcRel}:${end} must end on an exact closing brace "}" (got "${lastLine}")`,
      );
      const snippet = lines.slice(start - 1, end).join("\n");
      const openCount = (snippet.match(/\{/g) || []).length;
      const closeCount = (snippet.match(/\}/g) || []).length;
      assert.equal(
        openCount,
        closeCount,
        `${rel}: ${srcRel}:${start}-${end} must have balanced braces`,
      );
      checked += 1;
    }
  }
  assert.equal(checked, 10, "Expected 10 show-code panels across all 5 routes");
});

test("Zero NON_LITERAL_STAGE_PATTERNS hits across all HTML/JS/MJS files in models/pythia-70m-deduped/", () => {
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
