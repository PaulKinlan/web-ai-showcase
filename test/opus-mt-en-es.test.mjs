import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeEnglishText,
  analyzeSpanishText,
  BASICS_BEAM_PRESETS,
  BASICS_REGISTER_PRESETS,
  clampMaxNewTokens,
  clampNumBeams,
  classifyFidelityScore,
  COMBINED_MULTI_MB,
  computeExpansionBudget,
  computeTranslationMetrics,
  computeWordDiff,
  cosineSimilarity,
  DECODER_BYTES,
  ENCODER_BYTES,
  escapeCsvCell,
  formatBatchCsv,
  formatFidelityCsv,
  formatI18nBundle,
  formatSrt,
  formatTranslationJson,
  inspectSpanishRegister,
  l2Normalize,
  LICENSE_NAME,
  MODEL_MAX_LENGTH,
  MODEL_REPO,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  MULTI_MODEL_PRESETS,
  OVERVIEW_PRESETS,
  parseCsv,
  parseSrt,
  PRACTICAL_CSV_SAMPLE,
  PRACTICAL_SRT_SAMPLE,
  PRACTICAL_TXT_SAMPLE,
  sanitizeSrtText,
  splitEnglishSentences,
  STAGE2_DIM,
  STAGE2_MODEL_REPO,
  STAGE2_SIZE_MB,
  summarizeSentencePieceTokens,
  TATOEBA_BLEU,
  TATOEBA_CHRF,
  UPSTREAM_REPO,
  WILD_STRESS_PROBES,
} from "../models/opus-mt-en-es/opus-en-es-core.mjs";
import { MultilingualEmbedClient, OpusEnEsEngine } from "../models/opus-mt-en-es/opus-en-es.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "opus-mt-en-es");

test("metadata constants, English splitter, Spanish inspection, SentencePiece summary, expansion & cosine math", () => {
  assert.equal(UPSTREAM_REPO, "Helsinki-NLP/opus-mt-en-es");
  assert.equal(MODEL_REPO, "Xenova/opus-mt-en-es");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(MODEL_TOTAL_BYTES, ENCODER_BYTES + DECODER_BYTES);
  assert.equal(MODEL_TOTAL_BYTES, 113_112_546);
  assert.equal(MODEL_SIZE_MB, 113.11);
  assert.equal(MODEL_VOCAB_SIZE, 65_001);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(TATOEBA_BLEU, 54.9);
  assert.equal(TATOEBA_CHRF, 0.721);
  assert.equal(STAGE2_MODEL_REPO, "Xenova/paraphrase-multilingual-MiniLM-L12-v2");
  assert.equal(STAGE2_SIZE_MB, 118);
  assert.equal(STAGE2_DIM, 384);
  assert.equal(COMBINED_MULTI_MB, 231.11);

  assert.equal(clampNumBeams(0), 1);
  assert.equal(clampNumBeams(9), 4);
  assert.equal(clampMaxNewTokens(4), 32);
  assert.equal(clampMaxNewTokens(999), 512);

  const enInfo = analyzeEnglishText("Release 3.7.5 stays 100% local.");
  assert.equal(enInfo.words, 5);
  assert.ok(enInfo.digits >= 5);

  const esInfo = analyzeSpanishText("¿Cuándo llegará el envío? ¡Mañana por la tarde!");
  assert.equal(esInfo.invertedPunct, 2);
  assert.ok(esInfo.diacritics >= 3);

  const segs = splitEnglishSentences(
    "Dr. Elena Vance updated v3.7.5 locally, e.g., with 8-bit weights. Size is 113.11 MB! Does it work offline?",
    { maxChars: 240 },
  );
  assert.deepEqual(segs, [
    "Dr. Elena Vance updated v3.7.5 locally, e.g., with 8-bit weights.",
    "Size is 113.11 MB!",
    "Does it work offline?",
  ]);
  assert.deepEqual(splitEnglishSentences(""), []);

  const sp = summarizeSentencePieceTokens(
    [
      { id: 100, piece: "▁Local" },
      { id: 200, piece: "▁translat" },
      { id: 201, piece: "ion" },
      { id: 0, piece: "</s>" },
    ],
    "Local translation",
  );
  assert.equal(sp.contentCount, 3);
  assert.equal(sp.specialCount, 1);
  assert.equal(sp.subwordFertility, 1.5);

  const metrics = computeTranslationMetrics({
    source: "Save changes",
    translation: "Guardar los cambios",
    inTokens: 3,
    outTokens: 4,
    ms: 100,
  });
  assert.equal(metrics.esWords, 3);
  assert.equal(metrics.tokensPerSec, 40);
  assert.ok(metrics.expansionPct > 50);

  const over = computeExpansionBudget(
    "Save changes & discard draft",
    "Guardar cambios y descartar borrador",
    28,
  );
  assert.equal(over.risk, "overflow");
  assert.ok(over.overBy > 0);

  const diff = computeWordDiff(
    "Por favor verifique su contraseña.",
    "Por favor verifica tu contraseña.",
  );
  assert.equal(diff.identical, false);
  assert.ok(diff.aTokens.some((t) => t.kind === "changed" && t.text === "verifique"));
  assert.ok(diff.bTokens.some((t) => t.kind === "changed" && t.text === "verifica"));

  assert.equal(
    inspectSpanishRegister("Por favor verifique su contraseña.").registerLabel,
    "Formal (usted)",
  );
  assert.equal(
    inspectSpanishRegister("Verifica tu contraseña cuando puedas.").registerLabel,
    "Informal (tú)",
  );

  const unit = l2Normalize([3, 4]);
  assert.ok(Math.abs(unit[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-6);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1]) - 0) < 1e-6);
  assert.equal(classifyFidelityScore(0.87).verdict, "Pass");
  assert.equal(classifyFidelityScore(0.71).verdict, "Review");
  assert.equal(classifyFidelityScore(0.49).tier, "bad");
});

test("lossless sanitized SRT, ragged-safe CSV, OWASP formula escaping, 0-row headers, and i18n/JSON exports", () => {
  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].timingLine, "00:00:01,000 --> 00:00:04,200");

  assert.equal(formatSrt([]), "");
  assert.equal(
    sanitizeSrtText("Línea 1\n\n99\n00:00:00,000 --> 00:00:01,000 ---> evil"),
    "Línea 1 99 00:00:00,000 -> 00:00:01,000 -> evil",
  );
  const srtOut = formatSrt(
    [
      {
        index: "1",
        timingLine: "00:00:01,000 --> 00:00:04,200",
        sourceText: "Hello world",
        translation: "Hola mundo\n\n00:00:02,000 --> 00:00:03,000",
      },
      {
        index: "2",
        timingLine: "00:00:05,000 --> 00:00:07,000",
        sourceText: "Thanks",
        translation: "",
      },
    ],
    { bilingual: true },
  );
  assert.doesNotMatch(srtOut.split("\n")[2], /-->/);
  assert.match(srtOut, /2\n00:00:05,000 --> 00:00:07,000\nThanks/);

  const parsedCsv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(parsedCsv.headers.length, 4);
  assert.equal(parsedCsv.rows.length, 5);
  assert.equal(parsedCsv.defaultTextCol, "english_copy");

  // Ragged CSV safety
  const ragged = parseCsv(
    'key,english_copy,notes\nui.ok,"Save"\nui.cancel,"Cancel, now",extra1,extra2\n',
  );
  assert.equal(ragged.rows.length, 2);
  assert.equal(ragged.rows[0].notes, "");
  assert.equal(ragged.rows[1].english_copy, "Cancel, now");

  // OWASP formula-injection defense
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd"), "'-cmd");
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");

  // Explicit 0-row headers
  assert.equal(
    formatBatchCsv("csv", [], ["key", "english_copy"]),
    "key,english_copy,es_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatBatchCsv("srt", []),
    "cue_index,timing,en_source,es_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatBatchCsv("txt", []),
    "sentence_index,en_source,es_translation,in_tokens,out_tokens,ms\r\n",
  );

  const fidCsv = formatFidelityCsv([
    {
      label: "=EVIL",
      cosineFidelity: "0.910000",
      verdict: "Pass",
      stage1Ms: 120,
      stage2Ms: 45,
      englishSource: "Hello",
      spanishTranslation: "+Hola",
    },
  ]);
  assert.match(fidCsv, /'=EVIL/);
  assert.match(fidCsv, /'\+Hola/);

  const i18n = JSON.parse(
    formatI18nBundle(
      "csv",
      [{ row: { key: "nav.save" }, sourceText: "Save changes", translation: "Guardar cambios" }],
      "english_copy",
    ),
  );
  assert.equal(i18n.upstreamModel, UPSTREAM_REPO);
  assert.equal(i18n.en["nav.save"], "Save changes");
  assert.equal(i18n.es["nav.save"], "Guardar cambios");

  const jsonOut = JSON.parse(
    formatTranslationJson({
      route: "models/opus-mt-en-es/practical/",
      mode: "srt",
      items: cues,
      stats: { completed: 5 },
      numBeams: 1,
      maxNewTokens: 192,
    }),
  );
  assert.equal(jsonOut.upstreamModel, UPSTREAM_REPO);
  assert.equal(jsonOut.onnxRepo, MODEL_REPO);
  assert.equal(jsonOut.license, "Apache-2.0");

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_BEAM_PRESETS.length, 4);
  assert.equal(BASICS_REGISTER_PRESETS.length, 4);
  assert.equal(WILD_STRESS_PROBES.length, 6);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
  assert.ok(splitEnglishSentences(PRACTICAL_TXT_SAMPLE).length >= 3);
});

test("OpusEnEsEngine & MultilingualEmbedClient enforce coalesced load, FIFO serialization, error teardown, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new OpusEnEsEngine({ workerFactory: (url) => new FakeWorker(url) });
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  workers[0].emit("message", { data: { type: "error", message: "HTTP 503 HF Hub" } });
  await assert.rejects(l1, /HTTP 503/);
  await assert.rejects(l2, /HTTP 503/);
  assert.equal(workers[0].terminated, true);

  const l3 = engine.load();
  workers[1].emit("error", { message: "WASM trap" });
  await assert.rejects(l3, /WASM trap/);
  assert.equal(workers[1].terminated, true);

  const l4 = engine.load();
  workers[2].emit("message", { data: { type: "ready", device: "wasm", vocabSize: 65001 } });
  await l4;
  assert.equal(engine.ready, true);

  const streamed = [];
  const t1 = engine.translate({ text: "Hello" }, { onStream: (s) => streamed.push(s) });
  const t2 = engine.translate({ text: "Goodbye" });
  const runs = () => workers[2].posted.filter((m) => m.type === "translate");
  assert.equal(runs().length, 1);

  const firstId = runs()[0].id;
  workers[2].emit("message", { data: { type: "stream", id: firstId, text: "Hola" } });
  assert.deepEqual(streamed, ["Hola"]);
  workers[2].emit("message", { data: { type: "result", id: 99999, translation: "stale" } });
  assert.equal(runs().length, 1);

  workers[2].emit("message", { data: { type: "result", id: firstId, translation: "Hola." } });
  assert.equal((await t1).translation, "Hola.");
  assert.equal(runs().length, 2);
  workers[2].emit("message", {
    data: { type: "result", id: runs()[1].id, translation: "Adiós." },
  });
  assert.equal((await t2).translation, "Adiós.");

  const b1 = engine.translateBatch({ items: ["One", "Two"] });
  const b2 = engine.translateBatch({ items: ["Three"] });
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

  const eWorkers = [];
  const embed = new MultilingualEmbedClient({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      eWorkers.push(w);
      return w;
    },
  });
  const eload = embed.load();
  assert.match(String(eWorkers[0].url), /\/models\/opus-mt-en-romance\/embed-worker\.js$/);
  eWorkers[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 118, dim: 384 },
  });
  await eload;
  const s1 = embed.scoreFidelity("Hello", [{ code: "es", name: "Spanish", translation: "Hola" }]);
  embed.dispose("Stage 2 released");
  await assert.rejects(s1, (err) => err.isDisposed === true);
  assert.equal(eWorkers[0].terminated, true);
});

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

test("All 5 Opus-MT EN→ES routes satisfy pin hygiene, literal modelIds, Apache-2.0, zero hex, zero innerHTML, Show-the-code bounds, and valid schemas", () => {
  const allFiles = [];
  const walk = (d) => {
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, ent.name);
      if (ent.isDirectory()) walk(p);
      else allFiles.push(p);
    }
  };
  walk(MODEL_DIR);

  assert.equal(
    fs.existsSync(path.join(MODEL_DIR, "acceptance.json")),
    false,
    "Must not create acceptance.json",
  );

  for (const f of allFiles) {
    assert.doesNotMatch(
      f,
      /\.(wav|mp3|ogg|flac|m4a|webm|mp4|png|jpe?g|webp|gif|bmp)$/i,
      `Unexpected bundled media file: ${f}`,
    );
    const content = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    // Zero trailing punctuation right after @huggingface/transformers@X.Y.Z or onnxruntime-web@X.Y.Z
    assert.doesNotMatch(
      content,
      /@huggingface\/transformers@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Non-semver @huggingface/transformers@ marker in ${rel}`,
    );
    assert.doesNotMatch(
      content,
      /onnxruntime-web@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Non-semver onnxruntime-web@ marker in ${rel}`,
    );

    if (/\.(html|js|mjs|css)$/.test(f)) {
      assert.doesNotMatch(content, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
      assert.doesNotMatch(
        content,
        /var\(--(?:ok|err)\b/,
        `${rel} must use --good/--bad, never --ok/--err`,
      );
      assert.doesNotMatch(
        content,
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} must contain zero raw hex colors`,
      );
    }

    if (f.endsWith(".js") || f.endsWith(".mjs")) {
      const scan = stripCommentsAndStringsForStageScan(content);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        assert.equal(re.exec(scan), null, `Non-literal stage load in ${rel}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of content.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStringsForStageScan(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          assert.equal(re.exec(scan), null, `Non-literal stage load in ${rel}`);
        }
      }
    }
  }

  const css = fs.readFileSync(path.join(MODEL_DIR, "opus-en-es.css"), "utf8");
  assert.match(css, /:focus-within/);
  assert.match(css, /:has\(input:focus-visible\)/);

  const worker = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(worker, /import\s*\{\s*TRANSFORMERS_URL\s*\}\s*from\s*"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(worker, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers/);
  assert.match(worker, /pipelineFn\("translation",\s*"Xenova\/opus-mt-en-es"/);
  assert.match(worker, /reqDispose/);
  assert.match(worker, /cancelledByEpoch/);
  assert.match(worker, /opQueue/);
  assert.equal((worker.match(/disposeEpoch\s*\+=\s*1/g) || []).length, 1);

  const routes = [
    { rel: "index.html", canonical: "https://webai.show/models/opus-mt-en-es/" },
    { rel: "basics/index.html", canonical: "https://webai.show/models/opus-mt-en-es/basics/" },
    {
      rel: "practical/index.html",
      canonical: "https://webai.show/models/opus-mt-en-es/practical/",
    },
    { rel: "wild/index.html", canonical: "https://webai.show/models/opus-mt-en-es/wild/" },
    {
      rel: "multi-model/index.html",
      canonical: "https://webai.show/models/opus-mt-en-es/multi-model/",
    },
  ];
  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /<main id="content" tabindex="-1">/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /<footer class="byline">/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"Xenova\/opus-mt-en-es"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /Apache-2\.0/);
    assert.match(html, /err\?\.isDisposed/);
    assert.match(html, /pagehide/);
  }

  for (const rel of ["index.html", "practical/index.html"]) {
    const html = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.match(
      html,
      /<label class="es-file-label">[\s\S]*?<input[\s\S]*?type="file"[\s\S]*?<\/label>/,
    );
    assert.match(html, /\{ capture: true \}/);
    assert.match(html, /if \(e\.defaultPrevented\) return;/);
    assert.match(html, /readingFile/);
    assert.match(html, /hasInputError/);
  }

  const wildHtml = fs.readFileSync(path.join(MODEL_DIR, "wild/index.html"), "utf8");
  for (const m of wildHtml.matchAll(/<textarea\b[^>]*>/g)) {
    assert.match(m[0], /\baria-labelledby="[^"]+"/);
  }

  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /<div data-model-pack><\/div>/);
  assert.ok(multiHtml.indexOf("data-model-pack") < multiHtml.indexOf('id="loader-1"'));
  assert.match(multiHtml, /group:\s*false/);
  assert.match(multiHtml, /label:\s*"Opus-MT EN→ES"/);
  assert.match(multiHtml, /label:\s*"Multilingual MiniLM-L12-v2"/);
  assert.match(multiHtml, /modelId:\s*"Xenova\/paraphrase-multilingual-MiniLM-L12-v2"/);
  assert.match(multiHtml, /stage2Loader\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /stage1Loader\.getSnapshot\?\.\(\)/);

  // Exact Show-the-code data-lines across all 5 routes
  let showCodeCount = 0;
  for (const { rel } of routes) {
    const routePath = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(routePath, "utf8");
    const dir = path.dirname(routePath);
    for (
      const m of html.matchAll(
        /<details\s+class="show-code"\s+data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g,
      )
    ) {
      showCodeCount += 1;
      const srcPath = path.resolve(dir, m[1]);
      const startLine = Number(m[2]);
      const endLine = Number(m[3]);
      assert.ok(fs.existsSync(srcPath), `${rel}: missing show-code target ${m[1]}`);
      const lines = fs.readFileSync(srcPath, "utf8").split("\n");
      assert.ok(
        startLine >= 1 && endLine <= lines.length && startLine < endLine,
        `${rel}: bad range ${startLine}-${endLine}`,
      );
      assert.match(lines[startLine - 1], /^(?:export\s+)?(?:async\s+)?(?:function|class)\s+/);
      assert.equal(lines[endLine - 1], "}");
    }
  }
  assert.equal(showCodeCount, 10);

  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length >= 1);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
    assert.ok(["low", "medium", "high"].includes(g.priority));
  }
});
