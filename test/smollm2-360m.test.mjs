import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeContinuationQuality,
  ATTENTION_HEADS,
  BASICS_PRIMING_PRESETS,
  BASICS_SAMPLING_PRESETS,
  BOS_TOKEN_ID,
  clampMaxNewTokens,
  clampRepetitionPenalty,
  clampTemperature,
  clampTopK,
  clampTopP,
  COMBINED_MULTI_MB,
  computeNextTokenDistribution,
  computeWordDiff,
  CONFIG_BYTES,
  EOS_TOKEN_ID,
  escapeCsvCell,
  evaluateStage2Verification,
  formatBatchCsv,
  formatGenerationJson,
  formatMultiModelCsv,
  formatMultiModelJson,
  formatOverviewCsv,
  HEAD_DIM,
  HIDDEN_LAYERS,
  HIDDEN_SIZE,
  INTERMEDIATE_SIZE,
  KV_HEADS,
  LICENSE_NAME,
  MAX_POSITION_EMBEDDINGS,
  MODEL_REPO,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  MULTI_MODEL_LABELS,
  MULTI_MODEL_PRESETS,
  OVERVIEW_PRESETS,
  parseBatchInput,
  PRACTICAL_MODES,
  Q4F16_TOTAL_BYTES,
  Q4F16_WEIGHTS_BYTES,
  Q8_TOTAL_BYTES,
  Q8_WEIGHTS_BYTES,
  STAGE2_MODEL_REPO,
  STAGE2_SIZE_MB,
  summarizeBpeTokens,
  TOKENIZER_BYTES,
  UPSTREAM_REPO,
  WILD_STRESS_CASES,
} from "../models/smollm2-360m/smollm2-base-core.mjs";
import {
  DebertaZeroShotClient,
  SmolLM2BaseEngine,
} from "../models/smollm2-360m/smollm2-base-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

function stripJsLiteralsAndComments(code) {
  let out = "";
  let i = 0;
  let prevNonWs = "";
  const n = code.length;
  while (i < n) {
    const ch = code[i];
    const next = code[i + 1] ?? "";
    if (ch === "/" && next === "/") {
      i += 2;
      while (i < n && code[i] !== "\n") i++;
      continue;
    }
    if (ch === "/" && next === "*") {
      i += 2;
      while (i < n && !(code[i] === "*" && code[i + 1] === "/")) i++;
      i += 2;
      continue;
    }
    if (ch === "'" || ch === '"') {
      const quote = ch;
      i++;
      while (i < n && code[i] !== quote) {
        if (code[i] === "\\") i += 2;
        else i++;
      }
      i++;
      prevNonWs = "s";
      continue;
    }
    if (ch === "`") {
      i++;
      while (i < n && code[i] !== "`") {
        if (code[i] === "\\") {
          i += 2;
        } else if (code[i] === "$" && code[i + 1] === "{") {
          i += 2;
          const exprStart = i;
          let depth = 1;
          while (i < n && depth > 0) {
            const c = code[i];
            if (c === "'" || c === '"') {
              const q = c;
              i++;
              while (i < n && code[i] !== q) i += code[i] === "\\" ? 2 : 1;
            } else if (c === "/" && (i === exprStart || "=(:,[!&|?{};\n".includes(code[i - 1]))) {
              i++;
              let inCls = false;
              while (i < n) {
                if (code[i] === "\\") {
                  i += 2;
                  continue;
                }
                if (code[i] === "[") inCls = true;
                else if (code[i] === "]") inCls = false;
                else if (code[i] === "/" && !inCls) break;
                i++;
              }
            } else if (c === "{") {
              depth++;
            } else if (c === "}") {
              depth--;
            }
            if (depth > 0) i++;
          }
          out += "(" + stripJsLiteralsAndComments(code.slice(exprStart, i)) + ")";
          i++;
        } else {
          i++;
        }
      }
      i++;
      prevNonWs = "s";
      continue;
    }
    if (ch === "/" && (!prevNonWs || "=(:,[!&|?{};\n".includes(prevNonWs))) {
      i++;
      let inClass = false;
      while (i < n) {
        if (code[i] === "\\") {
          i += 2;
          continue;
        }
        if (code[i] === "[") inClass = true;
        else if (code[i] === "]") inClass = false;
        else if (code[i] === "/" && !inClass) {
          i++;
          while (i < n && /[a-z]/i.test(code[i])) i++;
          break;
        }
        i++;
      }
      prevNonWs = "r";
      continue;
    }
    out += ch;
    if (!/\s/.test(ch)) prevNonWs = ch;
    i++;
  }
  return out;
}

function assertBalancedDelimiters(slice, label) {
  const cleaned = stripJsLiteralsAndComments(slice);
  let braces = 0;
  let parens = 0;
  let brackets = 0;
  for (const ch of cleaned) {
    if (ch === "{") braces += 1;
    else if (ch === "}") braces -= 1;
    else if (ch === "(") parens += 1;
    else if (ch === ")") parens -= 1;
    else if (ch === "[") brackets += 1;
    else if (ch === "]") brackets -= 1;
    assert.ok(
      braces >= 0 && parens >= 0 && brackets >= 0,
      `${label}: negative delimiter balance (braces=${braces}, parens=${parens}, brackets=${brackets})`,
    );
  }
  assert.equal(braces, 0, `${label}: unbalanced braces (${braces})`);
  assert.equal(parens, 0, `${label}: unbalanced parens (${parens})`);
  assert.equal(brackets, 0, `${label}: unbalanced brackets (${brackets})`);
}

test("metadata constants, logit distribution math, repetition collapse detector, BPE summary, and batch/CSV/JSON helpers", () => {
  assert.equal(UPSTREAM_REPO, "HuggingFaceTB/SmolLM2-360M");
  assert.equal(MODEL_REPO, "onnx-community/SmolLM2-360M-ONNX");
  assert.equal(LICENSE_NAME, "apache-2.0");
  assert.equal(HIDDEN_LAYERS, 32);
  assert.equal(HIDDEN_SIZE, 960);
  assert.equal(INTERMEDIATE_SIZE, 2560);
  assert.equal(ATTENTION_HEADS, 15);
  assert.equal(KV_HEADS, 5);
  assert.equal(HEAD_DIM, 64);
  assert.equal(MODEL_VOCAB_SIZE, 49152);
  assert.equal(MAX_POSITION_EMBEDDINGS, 8192);
  assert.equal(BOS_TOKEN_ID, 0);
  assert.equal(EOS_TOKEN_ID, 0);
  assert.equal(Q8_WEIGHTS_BYTES, 363115149);
  assert.equal(Q4F16_WEIGHTS_BYTES, 272353302);
  assert.equal(TOKENIZER_BYTES, 3522656);
  assert.equal(CONFIG_BYTES, 4615);
  assert.equal(Q8_TOTAL_BYTES, 366642420);
  assert.equal(Q4F16_TOTAL_BYTES, 275880573);
  assert.ok(MODEL_SIZE_MB > 250 && MODEL_SIZE_MB < 400);
  assert.equal(STAGE2_MODEL_REPO, "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33");
  assert.equal(STAGE2_SIZE_MB, 95.9);
  assert.ok(COMBINED_MULTI_MB > MODEL_SIZE_MB);

  assert.equal(clampMaxNewTokens(2), 8);
  assert.equal(clampMaxNewTokens(999), 256);
  assert.equal(clampTemperature(0), 0.05);
  assert.equal(clampTopK(0), 1);
  assert.equal(clampTopP(2), 1);
  assert.equal(clampRepetitionPenalty(0.5), 1);

  // Softmax + entropy + perplexity + NaN accounting
  const dist = computeNextTokenDistribution(
    [5, 3, 1, Number.NaN],
    (id) => [" the", " a", " an", " bad"][id],
    4,
  );
  assert.equal(dist.vocabSize, 4);
  assert.equal(dist.nanCount, 1);
  assert.equal(dist.topTokens[0].token, " the");
  assert.ok(dist.entropyBits > 0 && dist.entropyBits < 2);
  assert.ok(dist.perplexity > 1);
  assert.equal(dist.top1Margin, 2);

  // Repetition collapse detector
  const collapsed = analyzeContinuationQuality(
    "the server status report shows that the server status report shows that the server status report shows that",
  );
  assert.equal(collapsed.collapsed, true);
  assert.equal(collapsed.verdict, "loop-collapse");
  assert.ok(collapsed.maxTrigramRepeat >= 3);

  const coherent = analyzeContinuationQuality(
    "A geostationary transfer orbit bridges a low circular parking orbit and high altitude apogee.",
  );
  assert.equal(coherent.collapsed, false);
  assert.equal(coherent.verdict, "coherent");

  // BPE summary
  const bpe = summarizeBpeTokens(
    [
      { id: 10, piece: "Gravity" },
      { id: 20, piece: "Ġis" },
      { id: 30, piece: "Ċ" },
      { id: 0, piece: "<|endoftext|>" },
    ],
    "Gravity is",
  );
  assert.equal(bpe.contentCount, 3);
  assert.equal(bpe.specialCount, 1);
  assert.equal(bpe.spaceBoundaryCount, 1);
  assert.equal(bpe.newlineCount, 1);
  assert.equal(bpe.fertility, 1.5);

  const diff = computeWordDiff("the quick fox", "the slow fox");
  assert.equal(diff.identical, false);
  assert.equal(diff.bTokens[1].kind, "changed");

  // Batch input parsers (.txt lines, CSV, JSON)
  const extItems = parseBatchInput("extraction", PRACTICAL_MODES.extraction.sample);
  assert.equal(extItems.length, 4);
  assert.match(extItems[0].fullPrompt, /Extract incident service/);

  const csvItems = parseBatchInput("triage", "id,ticket\nT-1,Reset cache failed\nT-2,VAT invoice");
  assert.equal(csvItems.length, 2);
  assert.equal(csvItems[0].label, "T-1");
  assert.equal(csvItems[0].rawInput, "Reset cache failed");

  const codeItems = parseBatchInput("code", PRACTICAL_MODES.code.sample);
  assert.equal(codeItems.length, 4);

  // Stage 2 verification evaluator
  const evalLoop = evaluateStage2Verification(
    MULTI_MODEL_PRESETS[4],
    "ok. Checking status: ok. Checking status: ok. Checking status: ok.",
    { scored: [{ label: "repetitive loop or gibberish", score: 0.91 }] },
  );
  assert.equal(evalLoop.verdict, "loop-collapse-flagged");

  const evalOk = evaluateStage2Verification(
    MULTI_MODEL_PRESETS[0],
    "each worker thread executes ONNX ops independently from the UI.",
    { scored: [{ label: "technical documentation", score: 0.87 }] },
  );
  assert.equal(evalOk.verdict, "matched-expected-class");

  // OWASP formula-injection defense + 0-row headers + upstreamModel JSON
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("+1+2"), "'+1+2");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@SUM(A1)"), "'@SUM(A1)");
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(
    formatOverviewCsv(null),
    "preset_id,prompt,continuation,in_tokens,out_tokens,latency_ms,tok_per_sec,dtype,device,nan_count\r\n",
  );
  assert.equal(
    formatBatchCsv([]),
    "index,label,input,continuation,in_tokens,out_tokens,latency_ms,quality_verdict\r\n",
  );
  assert.equal(
    formatMultiModelCsv([]),
    "preset_id,prompt,continuation,stage2_top_label,stage2_confidence_pct,verdict,stage1_ms,stage2_ms,nan_count\r\n",
  );

  const genJson = JSON.parse(formatGenerationJson({ prompt: "Gravity is" }));
  assert.equal(genJson.upstreamModel, UPSTREAM_REPO);
  assert.equal(genJson.onnxRepo, MODEL_REPO);
  assert.equal(genJson.license, LICENSE_NAME);

  const mmJson = JSON.parse(formatMultiModelJson({ ok: true }));
  assert.equal(mmJson.upstreamModel, UPSTREAM_REPO);
  assert.equal(mmJson.stage2Model, STAGE2_MODEL_REPO);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_SAMPLING_PRESETS.length, 3);
  assert.equal(BASICS_PRIMING_PRESETS.length, 3);
  assert.equal(WILD_STRESS_CASES.length, 6);
  assert.equal(MULTI_MODEL_LABELS.length, 5);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

test("SmolLM2BaseEngine & DebertaZeroShotClient enforce coalesced load(), FIFO serialization, error teardown, stop/cancelBatch, and dispose(isDisposed)", async () => {
  const workers = [];
  class FakeWorker {
    constructor(url) {
      this.url = url;
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
      workers.push(this);
    }
    addEventListener(ev, fn) {
      this.listeners.set(ev, fn);
    }
    emit(ev, payload) {
      this.listeners.get(ev)?.(payload);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated = true;
    }
  }

  const engine = new SmolLM2BaseEngine({ workerFactory: (url) => new FakeWorker(url) });
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  workers[0].emit("message", { data: { type: "error", message: "HTTP 503" } });
  await assert.rejects(l1, /HTTP 503/);
  await assert.rejects(l2, /HTTP 503/);
  assert.equal(workers[0].terminated, true);

  const l3 = engine.load();
  workers[1].emit("error", { message: "WASM OOM" });
  await assert.rejects(l3, /WASM OOM/);
  assert.equal(workers[1].terminated, true);

  const l4 = engine.load();
  workers[2].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", vocabSize: 49152 },
  });
  await l4;
  assert.equal(engine.ready, true);

  const chunks = [];
  const g1 = engine.generate({ prompt: "Gravity is" }, { onStream: (ev) => chunks.push(ev.text) });
  const g2 = engine.generate({ prompt: "def f():" });
  const gens = () => workers[2].posted.filter((m) => m.type === "generate");
  assert.equal(gens().length, 1);

  const firstId = gens()[0].id;
  workers[2].emit("message", { data: { type: "token", id: firstId, text: " a force", tokens: 2 } });
  assert.deepEqual(chunks, [" a force"]);
  engine.stop();
  assert.ok(workers[2].posted.some((m) => m.type === "stop"));

  workers[2].emit("message", { data: { type: "result", id: 99999, continuation: "stale" } });
  assert.equal(gens().length, 1);

  workers[2].emit("message", {
    data: { type: "result", id: firstId, continuation: " a force of attraction." },
  });
  assert.equal((await g1).continuation, " a force of attraction.");
  assert.equal(gens().length, 2);
  workers[2].emit("message", { data: { type: "result", id: gens()[1].id, continuation: " pass" } });
  assert.equal((await g2).continuation, " pass");

  const b1 = engine.generateBatch({ items: ["a", "b"] });
  const b2 = engine.generateBatch({ items: ["c"] });
  engine.cancelBatch(b2.jobId);
  assert.equal((await b2.promise).cancelled, true);

  engine.cancelBatch(b1.jobId);
  assert.ok(workers[2].posted.some((m) => m.type === "cancel" && m.id === b1.jobId));

  engine.dispose("Released mid-batch");
  await assert.rejects(
    b1.promise,
    (err) => err.isDisposed === true && /Released mid-batch/.test(err.message),
  );
  assert.equal(workers[2].terminated, true);
  assert.equal(engine.ready, false);

  // Stage 2 DebertaZeroShotClient reusing ../deberta-v3-xsmall-zeroshot-v1-1-all-33/worker.js
  const s2Workers = [];
  const s2Client = new DebertaZeroShotClient({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      s2Workers.push(w);
      return w;
    },
  });
  const s2l = s2Client.load();
  assert.match(
    String(s2Workers[0].url),
    /\/models\/deberta-v3-xsmall-zeroshot-v1-1-all-33\/worker\.js$/,
  );
  s2Workers[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  await s2l;
  const cls = s2Client.classify({ text: "hello", labels: ["a", "b"] });
  assert.equal(s2Workers[0].posted[1].type, "classify");
  s2Client.dispose("Stage 2 released");
  await assert.rejects(cls, (err) => err.isDisposed === true);
  assert.equal(s2Workers[0].terminated, true);
});

test("All 5 SmolLM2-360M Base routes pass pin hygiene, literal modelId, Apache-2.0, zero hex, zero innerHTML, balanced Show-the-code bounds, and valid schemas", () => {
  const dir = path.join(ROOT, "models/smollm2-360m");
  const allFiles = [];
  const walk = (d) => {
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, ent.name);
      if (ent.isDirectory()) walk(p);
      else allFiles.push(p);
    }
  };
  walk(dir);

  assert.equal(
    fs.existsSync(path.join(dir, "acceptance.json")),
    false,
    "Must not create acceptance.json",
  );

  for (const f of allFiles) {
    assert.doesNotMatch(f, /\.(wav|mp3|ogg|flac|m4a|webm|mp4|png|jpe?g|webp|gif|bmp)$/i);
    const content = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(
      content,
      /@huggingface\/transformers@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Non-semver @huggingface/transformers@ marker in ${f}`,
    );
    assert.doesNotMatch(
      content,
      /onnxruntime-web@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Non-semver onnxruntime-web@ marker in ${f}`,
    );
    if (/\.(html|js|mjs)$/.test(f)) {
      assert.doesNotMatch(content, /\.innerHTML\b/, `Disallowed .innerHTML usage in ${f}`);
      for (
        const re of [
          /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/,
          /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
          /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
          /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/i,
        ]
      ) {
        assert.doesNotMatch(content, re, `Non-literal stage pattern (${re}) in ${f}`);
      }
    }
  }

  const css = fs.readFileSync(path.join(dir, "smollm2-base.css"), "utf8");
  assert.doesNotMatch(css, /#[0-9a-fA-F]{3,8}\b/, "smollm2-base.css must have zero raw hex");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\b/, "smollm2-base.css must never use --ok/--err");
  assert.match(css, /\.smol-ctrl\[hidden\][\s\S]*?display:\s*none(?:\s*!important)?\s*;/);
  assert.match(css, /\.smol-check-label\[hidden\][\s\S]*?display:\s*none(?:\s*!important)?\s*;/);
  assert.match(
    css,
    /\.smol-check-label input\[type="checkbox"\][\s\S]*?inline-size:\s*44px;[\s\S]*?block-size:\s*44px;/,
    "Checkbox input itself must have a 44x44px hitbox",
  );

  const clientJs = fs.readFileSync(path.join(dir, "smollm2-base-client.js"), "utf8");
  assert.doesNotMatch(clientJs, /#[0-9a-fA-F]{3,8}\b/);

  const worker = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(worker, /import\s*\{\s*TRANSFORMERS_URL\s*\}\s*from\s*"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(worker, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers/);
  assert.match(worker, /pipelineFn\("text-generation",\s*"onnx-community\/SmolLM2-360M-ONNX"/);
  assert.match(worker, /post\(\{\s*type:\s*"token"/);
  assert.match(worker, /reqDisposeEpoch/);
  assert.match(worker, /cancelledByEpoch/);
  assert.match(worker, /opQueue/);
  assert.match(worker, /created\?\.model\?\.dispose\?\.\(\)|prev\.model\?\.dispose\?\.\(\)/);
  assert.equal((worker.match(/disposeEpoch\s*\+=\s*1/g) || []).length, 1);

  const routes = [
    "models/smollm2-360m/index.html",
    "models/smollm2-360m/basics/index.html",
    "models/smollm2-360m/practical/index.html",
    "models/smollm2-360m/wild/index.html",
    "models/smollm2-360m/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/models\/smollm2-360m\//);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /<main\b/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader/);
    assert.match(html, /modelId:\s*"onnx-community\/SmolLM2-360M-ONNX"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /Apache-2\.0/);
    assert.match(html, /clearInputError/);
    assert.doesNotMatch(html, /#[0-9a-fA-F]{3,8}\b/, `${rel} must contain zero raw hex`);
    assert.doesNotMatch(html, /\binst\.dispose\b/, `${rel} must call engine.dispose directly`);

    if (rel === "models/smollm2-360m/index.html") {
      assert.match(
        html,
        /\$\("outBadge"\)\.textContent\s*=\s*"Error"/,
        "index.html must reset outBadge on error",
      );
      assert.match(html, /syncControls\(\)/);
    } else if (rel === "models/smollm2-360m/basics/index.html") {
      assert.match(html, /clearInputError\(\)[\s\S]*?samplingStatus[\s\S]*?primingStatus/);
    } else if (rel === "models/smollm2-360m/wild/index.html") {
      assert.match(html, /clearInputError\(\)[\s\S]*?\$\("status"\)\.classList\.contains\("err"\)/);
    } else if (rel === "models/smollm2-360m/multi-model/index.html") {
      assert.match(html, /clearInputError\(\)[\s\S]*?\$\("status"\)\.classList\.contains\("err"\)/);
      assert.match(
        html,
        /s1Loader\s*=\s*createModelLoader[\s\S]*?onReady:[\s\S]*?setStage1Status\("",\s*false\)/,
      );
      assert.match(
        html,
        /s2Loader\s*=\s*createModelLoader[\s\S]*?onReady:[\s\S]*?setStage2Status\("",\s*false\)/,
      );
    }

    const routePath = path.join(ROOT, rel);
    const detailsBlocks = [...html.matchAll(/<details\b([^>]*class="show-code"[^>]*)>/g)];
    assert.ok(detailsBlocks.length >= 2, `${rel} must expose at least 2 show-code panels`);
    for (const m of detailsBlocks) {
      const attrs = m[1];
      const srcMatch = attrs.match(/data-src="([^"]+)"/);
      const linesMatch = attrs.match(/data-lines="(\d+)-(\d+)"/);
      assert.ok(srcMatch && linesMatch, `${rel} show-code must specify data-src and data-lines`);
      const targetFile = path.resolve(path.dirname(routePath), srcMatch[1]);
      const allLines = fs.readFileSync(targetFile, "utf8").split("\n");
      const start = Number(linesMatch[1]);
      const end = Number(linesMatch[2]);
      assert.ok(start >= 1 && end >= start && end <= allLines.length);
      const slice = allLines.slice(start - 1, end).join("\n");
      assert.equal(
        slice.trimEnd().endsWith("}"),
        true,
        `${rel} ${srcMatch[1]}:${start}-${end} must end on }`,
      );
      assertBalancedDelimiters(slice, `${rel} ${srcMatch[1]}:${start}-${end}`);
    }
  }

  for (const rel of ["index.html", "practical/index.html"]) {
    const html = fs.readFileSync(path.join(dir, rel), "utf8");
    assert.match(
      html,
      /<label class="smol-file-label">[\s\S]*?<input[\s\S]*?type="file"[\s\S]*?<\/label>/,
    );
    assert.match(html, /\{ capture: true \}/);
    assert.match(html, /if \(e\.defaultPrevented\) return;/);
    assert.match(html, /handleFiles/);
    assert.match(html, /readingSource/);
    assert.match(html, /hasInputError/);
  }
  const practicalHtml = fs.readFileSync(path.join(dir, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /function setMode\b[\s\S]*?clearInputError\(\)/);

  const multiHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /<div data-model-pack><\/div>/);
  assert.match(multiHtml, /group:\s*false/);
  assert.match(multiHtml, /label:\s*"SmolLM2-360M Base"/);
  assert.match(multiHtml, /label:\s*"DeBERTa-v3-XSmall Zero-Shot"/);
  assert.match(multiHtml, /modelId:\s*"MoritzLaurer\/deberta-v3-xsmall-zeroshot-v1\.1-all-33"/);
  assert.match(multiHtml, /s1ReleasedAt = -Infinity/);
  assert.match(multiHtml, /s2ReleasedAt = -Infinity/);
  assert.match(multiHtml, /getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /operation === "clearing"/);
  assert.match(multiHtml, /err\?\.isDisposed/);

  if (fs.existsSync(path.join(dir, "conformance.json"))) {
    const suite = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
    assert.deepEqual(validateSuite(suite), []);
  }
  if (fs.existsSync(path.join(dir, "_questions.json"))) {
    const critique = JSON.parse(fs.readFileSync(path.join(dir, "_questions.json"), "utf8"));
    assert.deepEqual(validateCritique(critique), []);
  }
});
