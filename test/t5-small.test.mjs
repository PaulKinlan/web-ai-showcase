// Unit, task-prefix builder, SentencePiece classifier, LCS word diff,
// TXT/JSON/SRT/formula-safe RFC 4180 CSV, cosine similarity, worker FIFO/lifecycle,
// NON_LITERAL_STAGE_PATTERNS, and static-contract tests for models/t5-small/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  ALL_TRANSLATION_CODES,
  BASICS_PRESETS,
  buildT5Input,
  calcTokensPerSec,
  clampMaxNewTokens,
  clampNumBeams,
  classifyFidelityScore,
  COMBINED_SIZE_MB,
  computeWordDiff,
  cosineSimilarity,
  csvCell,
  DECODER_SIZE_BYTES,
  ENCODER_SIZE_BYTES,
  formatCsvMatrix,
  formatDurationMs,
  formatExportCsv,
  formatExportJson,
  formatSrt,
  formatT5SubwordPieces,
  getTaskMeta,
  getTranslationTarget,
  HF_TASK,
  l2Normalize,
  MODEL_ID,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  normalizeTranslationCodes,
  OVERVIEW_PRESETS,
  parseCsvRows,
  parseI18nJson,
  parsePlainLines,
  parseSrt,
  PIPELINE_TASK,
  PRACTICAL_CSV_PRESET,
  PRACTICAL_JSON_PRESET,
  PRACTICAL_SRT_PRESET,
  PRACTICAL_TXT_PRESET,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_BYTES,
  STAGE2_SIZE_MB,
  T5_TASKS,
  UPSTREAM_MODEL_ID,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
  WILD_BENCHMARK_SUITE,
  WILD_TYPO_PROBES,
} from "../models/t5-small/t5-core.mjs";
import { MultilingualEmbedClient, T5SmallEngine } from "../models/t5-small/t5-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "t5-small");

// ── 1. Model Metadata, Task Prefixes & Presets ───────────────────────────────

test("model metadata and task prefixes match live google-t5/t5-small and Xenova/t5-small", () => {
  assert.equal(UPSTREAM_MODEL_ID, "google-t5/t5-small");
  assert.equal(MODEL_ID, "Xenova/t5-small");
  assert.equal(MODEL_LICENSE, "Apache-2.0");
  assert.equal(HF_TASK, "translation");
  assert.equal(PIPELINE_TASK, "text2text-generation");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(ENCODER_SIZE_BYTES, 35_640_019);
  assert.equal(DECODER_SIZE_BYTES, 42_431_407);
  assert.equal(WASM_SIZE_BYTES, 78_071_426);
  assert.equal(WASM_SIZE_MB, 78.07);
  assert.equal(VOCAB_SIZE, 32_128);
  assert.equal(STAGE2_MODEL_ID, "Xenova/paraphrase-multilingual-MiniLM-L12-v2");
  assert.equal(STAGE2_SIZE_BYTES, 118_308_126);
  assert.equal(STAGE2_SIZE_MB, 118.31);
  assert.equal(COMBINED_SIZE_MB, 196.38);

  assert.deepEqual(ALL_TRANSLATION_CODES, ["fr", "de", "ro"]);
  assert.equal(T5_TASKS.length, 6);
  assert.equal(getTaskMeta("en-fr").prefix, "translate English to French: ");
  assert.equal(getTaskMeta("en-de").prefix, "translate English to German: ");
  assert.equal(getTaskMeta("en-ro").prefix, "translate English to Romanian: ");
  assert.equal(getTaskMeta("summarize").prefix, "summarize: ");
  assert.equal(getTaskMeta("cola").prefix, "cola sentence: ");
  assert.equal(getTranslationTarget("de").prefix, "translate English to German: ");
  assert.deepEqual(normalizeTranslationCodes(["ro", "fr", "invalid", "ro"]), ["ro", "fr"]);

  const fr = buildT5Input("en-fr", "Hello browser.");
  assert.equal(fr.prompt, "translate English to French: Hello browser.");
  assert.equal(fr.prefixText, "translate English to French: ");

  const mnli = buildT5Input("mnli", "A child runs outdoors.", {
    hypothesis: "Someone is outside.",
  });
  assert.equal(mnli.prompt, "mnli hypothesis: Someone is outside. premise: A child runs outdoors.");

  const custom = buildT5Input("en-fr", "Hello", { customPrefix: "" });
  assert.equal(custom.prompt, "Hello");
  assert.equal(custom.prefixText, "");

  assert.equal(OVERVIEW_PRESETS.length, 6);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(WILD_BENCHMARK_SUITE.length, 6);
  assert.equal(WILD_TYPO_PROBES.length, 6);
  assert.equal(MULTI_MODEL_PRESETS.length, 4);

  assert.equal(clampNumBeams(0), 1);
  assert.equal(clampNumBeams(8), 4);
  assert.equal(clampMaxNewTokens(4), 16);
  assert.equal(clampMaxNewTokens(512), 256);
  assert.equal(calcTokensPerSec(25, 250), 100);
  assert.equal(formatDurationMs(177), "177 ms");
  assert.equal(formatDurationMs(1420), "1.42 s");
});

// ── 2. SentencePiece Classifier & LCS Word Diff ──────────────────────────────

test("formatT5SubwordPieces separates prefix tokens, word starts, subwords, and specials", () => {
  const tokens = ["▁translate", "▁English", "▁to", "▁French", ":", "▁Web", "As", "sembly", "</s>"];
  const ids = [13959, 1566, 12, 2379, 10, 2948, 2246, 5678, 1];
  const res = formatT5SubwordPieces(tokens, ids, 5);
  assert.equal(res.prefixPieces, 5);
  assert.equal(res.contentPieces, 3);
  assert.equal(res.wordCount, 1);
  assert.equal(res.subwordCount, 2);
  assert.equal(res.pieces[0].kind, "prefix");
  assert.equal(res.pieces[5].kind, "start");
  assert.equal(res.pieces[6].kind, "subword");
  assert.equal(res.pieces[8].kind, "special");
  assert.equal(res.fertility, 3);
});

test("computeWordDiff detects identical sequences and LCS word insertions/deletions", () => {
  const same = computeWordDiff("Bonjour le monde", "Bonjour le monde");
  assert.equal(same.identical, true);
  assert.equal(same.changedCount, 0);
  assert.equal(same.similarity, 1);

  const diff = computeWordDiff("Le chat noir dort", "Un chat blanc dort");
  assert.equal(diff.identical, false);
  assert.ok(diff.changedCount > 0);
  assert.ok(diff.tokens.some((t) => t.kind === "removed" && t.text === "Le"));
  assert.ok(diff.tokens.some((t) => t.kind === "added" && t.text === "Un"));
  assert.ok(diff.tokens.some((t) => t.kind === "same" && t.text === "chat"));
});

// ── 3. TXT/JSON/SRT Parsers, Formula-Safe CSV & Cosine Math ──────────────────

test("parsePlainLines, parseI18nJson, parseSrt, and formatSrt preserve cues and keys", () => {
  const lines = parsePlainLines(PRACTICAL_TXT_PRESET);
  assert.equal(lines.length, 4);
  assert.equal(lines[0].key, "Line 1");

  const jsonItems = parseI18nJson("\uFEFF" + PRACTICAL_JSON_PRESET);
  assert.equal(jsonItems.length, 6);
  assert.equal(jsonItems[0].key, "nav.home");

  const cues = parseSrt(PRACTICAL_SRT_PRESET);
  assert.equal(cues.length, 4);
  assert.equal(cues[0].timecode, "00:00:01,000 --> 00:00:04,200");
  const outSrt = formatSrt(cues.map((c, i) => ({ ...c, translatedText: `Traduction ${i + 1}` })));
  const reparsed = parseSrt(outSrt);
  assert.deepEqual(
    reparsed.map((c) => c.timecode),
    cues.map((c) => c.timecode),
  );

  // formatSrt sanitization: empty input, CRLF normalization, collapsed blank lines, arrow neutralization
  assert.equal(formatSrt([]), "");
  assert.equal(formatSrt(null), "");
  const dirtySrt = formatSrt([
    {
      index: "1",
      timecode: "00:00:01,000 --> 00:00:02,000",
      translatedText: "First line\r\n\r\n  Second --> third ---> fourth  \r",
    },
  ]);
  assert.equal(
    dirtySrt,
    "1\n00:00:01,000 --> 00:00:02,000\nFirst line\nSecond -> third -> fourth\n",
  );
  const reParsedDirty = parseSrt(dirtySrt);
  assert.equal(reParsedDirty.length, 1);
  assert.equal(reParsedDirty[0].text, "First line Second -> third -> fourth");
});

test("CSV parser, ragged normalizer, formula neutralization, and 0-row explicit headers", () => {
  const presetRows = parseCsvRows(PRACTICAL_CSV_PRESET);
  assert.equal(presetRows.length, 5);

  const ragged = 'id,surface,text\r\nUI-1,cta\r\nUI-2,nav,"Hello, ""World""",EXTRA\r\n';
  const parsed = parseCsvRows(ragged);
  const normalized = parsed.slice(1).map((r) => normalizeCsvRow(r, parsed[0].length));
  assert.deepEqual(normalized, [
    ["UI-1", "cta", ""],
    ["UI-2", "nav", 'Hello, "World"'],
  ]);

  assert.equal(csvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(csvCell("  =SUM(A1:A5)"), "'  =SUM(A1:A5)");
  assert.equal(csvCell("\n=CMD()"), '"\'\n=CMD()"');
  assert.equal(csvCell("\t+123"), "'\t+123");
  assert.equal(csvCell("+123"), "'+123");
  assert.equal(csvCell("-100"), "'-100");
  assert.equal(csvCell("@cmd"), "'@cmd");

  // Explicit headers on 0 data rows
  assert.equal(
    formatExportCsv([], ["key", "source", "t5_en_fr", "ms"]),
    "key,source,t5_en_fr,ms\r\n",
  );
  assert.equal(
    formatExportCsv([{ a: "=1+1", b: "ok, fine" }], ["a", "b"]),
    'a,b\r\n\'=1+1,"ok, fine"\r\n',
  );
  assert.equal(formatCsvMatrix([["h1", "h2"], ["+1", "safe"]]), "h1,h2\r\n'+1,safe\r\n");
  assert.ok(formatExportJson({ ok: true }).endsWith("\n"));

  const unit = l2Normalize([3, 4]);
  assert.ok(Math.abs(unit[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(cosineSimilarity([1, 0, 0], [1, 0, 0]) - 1) < 1e-6);
  assert.equal(classifyFidelityScore(0.85).tier, "good");
  assert.equal(classifyFidelityScore(0.7).tier, "warn");
  assert.equal(classifyFidelityScore(0.4).tier, "bad");
});

// ── 4. Mocked Worker Clients: FIFO, Coalesced Load & err.isDisposed ──────────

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

test("T5SmallEngine enforces coalesced load, FIFO serialization, teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new T5SmallEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 78.07 },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 78.07);

  const p1 = engine.runTask("translate English to French: Hello!", {
    prefixText: "translate English to French: ",
  });
  const p2 = engine.ablatePrefix("Hello!", { targetCode: "fr" });

  assert.equal(spawned[0].posted.filter((m) => m.type === "runTask").length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "ablatePrefix").length, 0);

  const firstId = spawned[0].posted.find((m) => m.type === "runTask").id;
  spawned[0].emit("message", {
    data: { type: "taskResult", id: firstId, output: "Bonjour!", ms: 177, nanCount: 0 },
  });
  const r1 = await p1;
  assert.equal(r1.output, "Bonjour!");
  assert.equal(spawned[0].posted.filter((m) => m.type === "ablatePrefix").length, 1);

  engine.dispose("Released");
  await assert.rejects(p2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.type === "dispose"));
});

test("MultilingualEmbedClient enforces FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new MultilingualEmbedClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 118.31, dim: 384 },
  });
  await loadP;

  const s1 = client.scoreFidelity("Hello", [{
    code: "fr",
    name: "French",
    translation: "Bonjour",
  }]);
  const s2 = client.scoreFidelity("Goodbye", [{
    code: "de",
    name: "German",
    translation: "Auf Wiedersehen",
  }]);
  assert.equal(spawned[0].posted.filter((m) => m.type === "scoreFidelity").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "scoreFidelity").id;
  spawned[0].emit("message", {
    data: {
      type: "fidelityResult",
      id: id1,
      scores: [{ code: "fr", cosine: 0.93 }],
      dim: 384,
      nanCount: 0,
      ms: 62,
    },
  });
  const r1 = await s1;
  assert.equal(r1.scores[0].cosine, 0.93);
  assert.equal(spawned[0].posted.filter((m) => m.type === "scoreFidelity").length, 2);

  client.dispose("Released");
  await assert.rejects(s2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
});

// ── 5. Static Contract, NON_LITERAL_STAGE_PATTERNS & Show-the-Code Boundaries ─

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

test("all 5 routes, worker, client, CSS, and schemas satisfy strict static contracts", () => {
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
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const pinRe =
    /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(
      src,
      /var\(--(?:ok|err)\b/,
      `${rel} must use --good/--bad, never --ok/--err`,
    );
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
        assert.equal(m, null, `Non-literal stage load in ${rel}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStringsForStageScan(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(m, null, `Non-literal stage load in ${rel}`);
        }
      }
    }
  }

  // Worker invariants
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(workerSrc, /pipeline\(\s*"text2text-generation",\s*"Xenova\/t5-small"/);
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);

  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "t5-client.js"), "utf8");
  assert.match(clientSrc, /\.\.\/\.\.\/models\/opus-mt-en-romance\/embed-worker\.js/);

  const routes = [
    { rel: "models/t5-small/index.html", canonical: "https://webai.show/models/t5-small/" },
    {
      rel: "models/t5-small/basics/index.html",
      canonical: "https://webai.show/models/t5-small/basics/",
    },
    {
      rel: "models/t5-small/practical/index.html",
      canonical: "https://webai.show/models/t5-small/practical/",
    },
    {
      rel: "models/t5-small/wild/index.html",
      canonical: "https://webai.show/models/t5-small/wild/",
    },
    {
      rel: "models/t5-small/multi-model/index.html",
      canonical: "https://webai.show/models/t5-small/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing <nav class="crumbs">`);
    assert.match(html, /createModelLoader\(/, `${rel} missing createModelLoader`);
    assert.match(html, /label:\s*"Google T5-Small"/, `${rel} missing explicit label`);
    assert.match(html, /modelId:\s*"Xenova\/t5-small"/, `${rel} missing literal T5-Small modelId`);
    assert.match(html, /Apache-2\.0/, `${rel} must disclose Apache-2.0`);
    assert.match(html, /details class="show-code"/, `${rel} missing Show the code`);
    assert.match(html, /<summary>Show the code — /, `${rel} must use Show the code — summary`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
  }

  // Overview must name both translation (HF task) and text2text-generation (Transformers.js pipeline)
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(overviewHtml, /google-t5\/t5-small/);
  assert.match(overviewHtml, /\btranslation\b/);
  assert.match(overviewHtml, /\btext2text-generation\b/);
  assert.doesNotMatch(overviewHtml, /stopPropagation\(/);

  // Wild: EVERY textarea must carry aria-labelledby
  const wildHtml = fs.readFileSync(path.join(MODEL_DIR, "wild", "index.html"), "utf8");
  const wildTextareas = [...wildHtml.matchAll(/<textarea\b[^>]*>/g)];
  assert.equal(wildTextareas.length, 1);
  for (const m of wildTextareas) {
    assert.match(m[0], /\baria-labelledby="[^"]+"/);
  }

  // Practical: monotonic renderSeq, ragged CSV alignment, no stopPropagation
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(practicalHtml, /let renderSeq = 0;/);
  assert.match(practicalHtml, /const myRender = \+\+renderSeq;/);
  assert.match(practicalHtml, /if \(myRender !== renderSeq\) return false;/);
  assert.match(practicalHtml, /normalizeCsvRow\(cellGrid\[r\], header\.length\)/);
  assert.match(practicalHtml, /for \(let c = 0; c < header\.length; c\+\+\)/);
  assert.doesNotMatch(practicalHtml, /stopPropagation\(/);
  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "t5.css"), "utf8");
  assert.match(cssSrc, /:focus-within/);
  assert.match(cssSrc, /:has\(input:focus-visible\)/);

  // Multi-model: Workflow Model Pack Bar above stage cards, explicit labels, group: false, literal IDs
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.ok(mmHtml.indexOf("data-model-pack") < mmHtml.indexOf('id="loader-1"'));
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /modelId:\s*"Xenova\/paraphrase-multilingual-MiniLM-L12-v2"/);
  assert.match(mmHtml, /label:\s*"Multilingual MiniLM-L12-v2"/);
  assert.match(mmHtml, /clearStage2\(/);

  // Exact Show the code data-lines boundaries across all 5 HTML routes
  let totalShowCode = 0;
  for (const { rel } of routes) {
    const routePath = path.join(ROOT, rel);
    const html = fs.readFileSync(routePath, "utf8");
    const dir = path.dirname(routePath);
    for (
      const m of html.matchAll(
        /<details\s+class="show-code"\s+data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g,
      )
    ) {
      totalShowCode += 1;
      const srcPath = path.resolve(dir, m[1]);
      const startLine = Number(m[2]);
      const endLine = Number(m[3]);
      assert.ok(fs.existsSync(srcPath), `${rel}: missing show-code target ${m[1]}`);
      const lines = fs.readFileSync(srcPath, "utf8").split("\n");
      assert.ok(
        startLine >= 1 && endLine <= lines.length && startLine < endLine,
        `${rel}: bad range ${startLine}-${endLine}`,
      );
      const first = lines[startLine - 1];
      const last = lines[endLine - 1];
      assert.match(
        first,
        /^(?:export\s+)?(?:async\s+)?(?:function|class|const)\s+/,
        `${rel} ${m[1]}:${startLine} must start on declaration, got: "${first}"`,
      );
      assert.equal(
        last,
        "}",
        `${rel} ${m[1]}:${endLine} must end cleanly on closing "}", got: "${last}"`,
      );
    }
  }
  assert.equal(totalShowCode, 10, "Expected 10 Show the code disclosures across all 5 routes");

  // Verify ID extraction patterns only extract loaded ONNX IDs (never upstreamModel)
  const idExtractPatterns = [
    /from_pretrained\(\s*["'`]([^"'`]+)["'`]/g,
    /\bmodelId\s*:\s*["'`]([^"'`]+)["'`]/g,
    /\bmodel_id\s*[:=]\s*["'`]([^"'`]+)["'`]/g,
    /\bmodel\s*:\s*["'`]([^"'`]+)["'`]/g,
    /\bpipeline\(\s*["'`][^"'`]+["'`]\s*,\s*["'`]([^"'`]+)["'`]/g,
  ];
  const extractedIds = new Set();
  for (const f of allFiles) {
    if (!/\.(html|js|mjs)$/.test(f)) continue;
    const src = fs.readFileSync(f, "utf8");
    for (const re of idExtractPatterns) {
      for (const m of src.matchAll(re)) extractedIds.add(m[1]);
    }
  }
  assert.deepEqual(
    [...extractedIds].sort(),
    ["Xenova/paraphrase-multilingual-MiniLM-L12-v2", "Xenova/t5-small"],
  );

  // Schema validation for conformance.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must pass validateSuite()");
  assert.deepEqual(suite.identity, {
    hfId: "google-t5/t5-small",
    task: "translation",
    backend: "wasm",
  });

  // Schema validation for _questions.json if present
  const critiquePath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(critiquePath)) {
    const critique = JSON.parse(fs.readFileSync(critiquePath, "utf8"));
    assert.deepEqual(
      validateCritique(critique),
      [],
      "_questions.json must pass validateCritique()",
    );
    assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length > 0);
    for (const g of critique.followUpGoals) {
      assert.ok(
        ["additive-demo", "targeted-fix"].includes(g.kind),
        `Invalid followUpGoal kind: ${g.kind}`,
      );
    }
  }
});
