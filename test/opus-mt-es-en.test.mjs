// Unit, Spanish ¿¡/abbreviation-aware sentence splitter, SentencePiece subword + per-word fertility,
// Greedy-vs-Beam diff, false-friend judge, lossless .SRT parser, .TXT segmentation, RFC 4180
// ragged-safe formula-neutralized CSV, dynamic NLI mapping, worker FIFO/lifecycle,
// NON_LITERAL_STAGE_PATTERNS, and static-contract tests for models/opus-mt-es-en/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  assembleDocument,
  BASICS_PRESETS,
  calcTokensPerSec,
  clampMaxNewTokens,
  clampNumBeams,
  CLITIC_PROBES,
  computeWordDiff,
  csvCell,
  DECODER_SIZE_BYTES,
  DIALECT_SETS,
  ENCODER_SIZE_BYTES,
  FALSE_FRIENDS,
  formatCsvMatrix,
  formatDurationMs,
  formatExportCsv,
  formatSrt,
  formatSubwordPieces,
  groupPiecesByWord,
  judgeFalseFriend,
  mapNliClassProbabilities,
  MODEL_ID,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  OVERVIEW_PRESETS,
  parseCsvRows,
  parseSrt,
  PIPELINE_TASK,
  PRACTICAL_CSV_PRESET,
  PRACTICAL_SRT_PRESET,
  PRACTICAL_TXT_PRESET,
  REGISTER_PAIRS,
  segmentDocument,
  splitSpanishSentences,
  STAGE2_MODEL_ID,
  UPSTREAM_MODEL_ID,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
} from "../models/opus-mt-es-en/opus-es-core.mjs";
import { OpusEsEngine, ZeroShotRoutingClient } from "../models/opus-mt-es-en/opus-es.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "opus-mt-es-en");

// ── 1. Model Metadata & Presets ──────────────────────────────────────────────

test("model metadata matches live Xenova/opus-mt-es-en config.json and ONNX tree", () => {
  assert.equal(UPSTREAM_MODEL_ID, "Helsinki-NLP/opus-mt-es-en");
  assert.equal(MODEL_ID, "Xenova/opus-mt-es-en");
  assert.equal(MODEL_LICENSE, "Apache-2.0");
  assert.equal(PIPELINE_TASK, "translation");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(ENCODER_SIZE_BYTES, 52_899_742);
  assert.equal(DECODER_SIZE_BYTES, 60_212_804);
  assert.equal(WASM_SIZE_BYTES, 113_112_546);
  assert.equal(WASM_SIZE_MB, 113.11);
  assert.equal(VOCAB_SIZE, 65_001);
  assert.equal(STAGE2_MODEL_ID, "Xenova/nli-deberta-v3-xsmall");

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(CLITIC_PROBES.length, 10);
  assert.equal(FALSE_FRIENDS.length, 8);
  assert.equal(DIALECT_SETS.length, 4);
  assert.equal(REGISTER_PAIRS.length, 3);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
  for (const d of DIALECT_SETS) {
    assert.ok(d.spain && d.mexico && d.rioplatense, `dialect set ${d.id} needs all three variants`);
  }
  assert.ok(DIALECT_SETS.some((d) => /\bvos\b/i.test(d.rioplatense)), "voseo must be represented");

  assert.equal(clampNumBeams(0), 1);
  assert.equal(clampNumBeams(9), 4);
  assert.equal(clampNumBeams(3), 3);
  assert.equal(clampMaxNewTokens(10), 32);
  assert.equal(clampMaxNewTokens(999), 512);
  assert.equal(calcTokensPerSec(25, 250), 100);
  assert.equal(formatDurationMs(145), "145 ms");
  assert.equal(formatDurationMs(1420), "1.42 s");
});

// ── 2. Spanish Sentence Splitter ─────────────────────────────────────────────

test("splitSpanishSentences pairs ¿…?/¡…!, keeps Sr./Dra./p. ej./EE.UU. and splits only before capitals", () => {
  const text =
    "¡Buenos días! ¿Vienes mañana? Estimado Sr. Martínez: la Dra. Ruiz llegó a EE.UU. el lunes. Traiga documentos, p. ej. el contrato. Vale... Fin.";
  assert.deepEqual(splitSpanishSentences(text), [
    "¡Buenos días!",
    "¿Vienes mañana?",
    "Estimado Sr. Martínez: la Dra. Ruiz llegó a EE.UU. el lunes.",
    "Traiga documentos, p. ej. el contrato.",
    "Vale...",
    "Fin.",
  ]);

  // "?" inside an unclosed ¡…! pair (nested punctuation) never splits early.
  assert.deepEqual(splitSpanishSentences("¡Qué sorpresa, ¿verdad? que viniste! Gracias."), [
    "¡Qué sorpresa, ¿verdad? que viniste!",
    "Gracias.",
  ]);
  // Quoted exclamation mid-sentence followed by lowercase dialogue tag stays together.
  assert.deepEqual(splitSpanishSentences("«¡Hola!», dijo Ana. Luego se fue."), ["«¡Hola!», dijo Ana.", "Luego se fue."]);
  // Thousands separators and ordinals don't split.
  assert.deepEqual(splitSpanishSentences("Afecta a 20.000 coches desde el 1.º de marzo. Bien."), [
    "Afecta a 20.000 coches desde el 1.º de marzo.",
    "Bien.",
  ]);
  assert.deepEqual(splitSpanishSentences(""), []);
  assert.equal(splitSpanishSentences(OVERVIEW_PRESETS[1].text).length, 4);
});

// ── 3. SentencePiece Subword Classifier, Per-Word Fertility & Word Diff ──────

test("formatSubwordPieces + groupPiecesByWord classify starts/continuations and per-word fertility", () => {
  const tokens = ["▁Dí", "melo", "▁ahora", "▁envi", "ándo", "selo", "</s>"];
  const res = formatSubwordPieces(tokens, "Dímelo ahora enviándoselo");
  assert.equal(res.totalPieces, 7);
  assert.equal(res.contentPieces, 6);
  assert.equal(res.subwordCount, 3);
  assert.equal(res.wordCount, 3);
  assert.equal(res.fertility, 2);
  assert.equal(res.pieces[0].kind, "start");
  assert.equal(res.pieces[0].display, "Dí");
  assert.equal(res.pieces[1].kind, "subword");
  assert.equal(res.pieces[6].kind, "special");

  const groups = groupPiecesByWord(res);
  assert.deepEqual(groups, [
    { word: "Dímelo", pieces: ["Dí", "melo"], count: 2 },
    { word: "ahora", pieces: ["ahora"], count: 1 },
    { word: "enviándoselo", pieces: ["envi", "ándo", "selo"], count: 3 },
  ]);
  assert.deepEqual(groupPiecesByWord(null), []);
});

test("computeWordDiff detects identical translations and exact lexical/reordering changes", () => {
  const same = computeWordDiff("Tell me right now.", "Tell me right now.");
  assert.equal(same.identical, true);
  assert.equal(same.changedWords, 0);

  const diff = computeWordDiff("I took the truck to the office.", "I took the bus to the office.");
  assert.equal(diff.identical, false);
  assert.ok(diff.ops.some((o) => o.kind === "removed" && o.word === "truck"));
  assert.ok(diff.ops.some((o) => o.kind === "added" && o.word === "bus"));
});

test("judgeFalseFriend scores live output for trap vs true meaning", () => {
  const emb = FALSE_FRIENDS.find((f) => f.id === "embarazada");
  assert.equal(judgeFalseFriend("My sister is five months pregnant.", emb).verdict, "avoided");
  assert.equal(judgeFalseFriend("My sister is embarrassed for five months.", emb).verdict, "trapped");
  assert.equal(judgeFalseFriend("My sister is five months along.", emb).verdict, "unclear");
  const act = FALSE_FRIENDS.find((f) => f.id === "actualmente");
  assert.equal(judgeFalseFriend("I currently work at a software company.", act).verdict, "avoided");
  assert.equal(judgeFalseFriend("Actually, I work at a software company now.", act).verdict, "mixed");
  for (const f of FALSE_FRIENDS) {
    assert.ok(new RegExp(f.trapRe, "i").test(f.trap), `${f.id} trapRe must match its own trap word`);
    assert.ok(f.sentence.toLowerCase().includes(f.term.toLowerCase()), `${f.id} sentence must contain the term`);
  }
});

// ── 4. Lossless .SRT Parser, .TXT Segmentation ───────────────────────────────

test("parseSrt and formatSrt preserve cue indices, timestamps, and multi-line text verbatim", () => {
  const cues = parseSrt(PRACTICAL_SRT_PRESET);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].index, "1");
  assert.equal(cues[0].timecode, "00:00:01,200 --> 00:00:04,300");
  assert.ok(cues[0].text.includes("¿Dónde estabas anoche?"));

  const translated = cues.map((c, i) => ({ ...c, translatedText: `Line ${i + 1}` }));
  const out = formatSrt(translated);
  assert.ok(out.includes("1\n00:00:01,200 --> 00:00:04,300\nLine 1"));
  assert.ok(out.includes("5\n00:00:15,900 --> 00:00:19,400\nLine 5"));

  const reparsed = parseSrt(out);
  assert.equal(reparsed.length, 5);
  assert.deepEqual(
    reparsed.map((c) => c.timecode),
    cues.map((c) => c.timecode),
  );
});

test("segmentDocument + assembleDocument keep paragraph breaks around sentence units", () => {
  const units = segmentDocument(PRACTICAL_TXT_PRESET);
  assert.equal(units.length, 8);
  assert.deepEqual(
    [...new Set(units.map((u) => u.paragraph))],
    [1, 2, 3],
  );
  assert.equal(units[4].text, "La Sra. López, dueña de una librería, afirma que «la clave será el transporte público».");
  const rebuilt = assembleDocument(units.map((u) => ({ ...u, translatedText: `P${u.paragraph}S${u.sentence}` })));
  assert.equal(rebuilt, "P1S1 P1S2\n\nP2S1 P2S2 P2S3\n\nP3S1 P3S2 P3S3");
  assert.deepEqual(segmentDocument("  "), []);
});

// ── 5. RFC 4180 Ragged-Safe CSV & Formula Neutralization ─────────────────────

test("parseCsvRows, normalizeCsvRow, and csvCell handle ragged rows and formula neutralization", () => {
  const presetRows = parseCsvRows(PRACTICAL_CSV_PRESET);
  assert.equal(presetRows.length, 6);
  assert.deepEqual(presetRows[0], ["ticket_id", "category", "spanish_text", "priority"]);
  assert.ok(presetRows[2][2].includes("ñ"));

  const raggedCsv = 'id,cat,texto\r\nES-1,Fact\r\nES-2,Téc,"Hola, ""mundo""\nLínea 2",EXTRA\r\nES-3\r\n';
  const parsed = parseCsvRows(raggedCsv);
  const header = parsed[0];
  const grid = parsed.slice(1);
  assert.equal(header.length, 3);

  const normalized = grid.map((r) => normalizeCsvRow(r, header.length));
  assert.deepEqual(normalized, [
    ["ES-1", "Fact", ""],
    ["ES-2", "Téc", 'Hola, "mundo"\nLínea 2'],
    ["ES-3", "", ""],
  ]);

  assert.equal(csvCell("=SUMA(A1:A5)"), "'=SUMA(A1:A5)");
  assert.equal(csvCell("+34-91-1234567"), "'+34-91-1234567");
  assert.equal(csvCell("-100"), "'-100");
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(csvCell("  =HYPERLINK()"), "'  =HYPERLINK()");
  assert.equal(csvCell("\n=CMD()"), "\"'\n=CMD()\"");
  assert.equal(csvCell("  \t+1"), "'  \t+1");
  assert.equal(csvCell('a, "b"'), '"a, ""b"""');

  const outCsv = formatExportCsv([{ a: "=1+1", b: "vale, bien" }], ["a", "b"]);
  assert.equal(outCsv, 'a,b\r\n\'=1+1,"vale, bien"\r\n');

  const matCsv = formatCsvMatrix([["h1", "h2"], ["+34", "safe"]]);
  assert.equal(matCsv, "h1,h2\r\n'+34,safe\r\n");
});

// ── 6. Dynamic res.classNames NLI Mapping ────────────────────────────────────

test("mapNliClassProbabilities handles DeBERTa-v3 and arbitrary id2label orderings", () => {
  const mappedDeberta = mapNliClassProbabilities(
    [{ label: "billing dispute and refund", probs: [0.03, 0.91, 0.06], logits: [-1.5, 2.8, -0.7] }],
    ["contradiction", "entailment", "neutral"],
  );
  assert.deepEqual(mappedDeberta.indices, { contradiction: 0, entailment: 1, neutral: 2 });
  assert.equal(mappedDeberta.rows[0].entailment, 0.91);
  assert.equal(mappedDeberta.rows[0].neutral, 0.06);
  assert.equal(mappedDeberta.rows[0].contradiction, 0.03);

  const mappedAlt = mapNliClassProbabilities(
    [{ label: "technical bug", probs: [0.85, 0.1, 0.05], logits: [2.1, 0.1, -1.2] }],
    ["ENTAILMENT", "NEUTRAL", "CONTRADICTION"],
  );
  assert.deepEqual(mappedAlt.indices, { entailment: 0, neutral: 1, contradiction: 2 });
  assert.equal(mappedAlt.rows[0].entailment, 0.85);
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

test("OpusEsEngine enforces coalesced load, strict FIFO serialization, step progress, teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new OpusEsEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 113.11 } });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.device, "wasm");

  const steps = [];
  const p1 = engine.translate("¡Buenos días!", {
    numBeams: 1,
    onStep: (done, total) => steps.push([done, total]),
  });
  const p2 = engine.compareBeams("Dímelo ahora mismo.", { beamWidth: 4 });

  assert.equal(spawned[0].posted.filter((m) => m.type === "translate").length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "compareBeams").length, 0);

  const firstId = spawned[0].posted.find((m) => m.type === "translate").id;
  spawned[0].emit("message", { data: { type: "step", id: firstId, done: 1, total: 1 } });
  spawned[0].emit("message", {
    data: { type: "result", id: firstId, translation: "Good morning!", ms: 145, nanCount: 0 },
  });
  const r1 = await p1;
  assert.equal(r1.translation, "Good morning!");
  assert.deepEqual(steps, [[1, 1]]);

  assert.equal(spawned[0].posted.filter((m) => m.type === "compareBeams").length, 1);

  engine.dispose("Released");
  await assert.rejects(p2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.type === "dispose"));

  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(engine.ready, false);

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

test("ZeroShotRoutingClient enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new ZeroShotRoutingClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  const c1 = client.classify("Double charge on invoice", ["billing", "outage"], true);
  const c2 = client.classify("API returns 503", ["billing", "outage"], true);
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "run").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: id1,
      scored: [{ label: "billing", score: 0.94 }],
      nli: [],
      classNames: ["contradiction", "entailment", "neutral"],
      ms: 42,
    },
  });
  const r1 = await c1;
  assert.equal(r1.scored[0].label, "billing");
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 2);

  client.dispose("Released");
  await assert.rejects(c2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.equal(client.ready, false);
});

// ── 8. Exact NON_LITERAL_STAGE_PATTERNS & Static Invariant Suite ─────────────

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

test("all 5 routes, worker, client, CSS, and schemas satisfy strict static contracts and NON_LITERAL_STAGE_PATTERNS", () => {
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
    /pipeline\(\s*"translation",\s*"Xenova\/opus-mt-es-en"/,
    "worker.js must pass literal model ID to pipeline()",
  );
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;[\s\S]*?enqueueOp/);
  assert.match(workerSrc, /await ensureLoaded\([\s\S]*?const myLoadEpoch = loadEpoch;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);
  assert.match(workerSrc, /splitSpanishSentences\(src\)/);

  // Client invariants
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "opus-es.js"), "utf8");
  assert.match(clientSrc, /new URL\("\.\.\/zero-shot-text\/worker\.js",\s*import\.meta\.url\)/);
  assert.match(clientSrc, /err\.isDisposed = true/);

  // Currency trap: never punctuation glued directly after the package@version token.
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /@huggingface\/transformers@3\.7\.5[^\s]/, `${path.relative(ROOT, f)} glues punctuation onto the runtime pin`);
  }

  // All 5 HTML routes structural checks
  const routes = [
    { rel: "models/opus-mt-es-en/index.html", canonical: "https://webai.show/models/opus-mt-es-en/" },
    { rel: "models/opus-mt-es-en/basics/index.html", canonical: "https://webai.show/models/opus-mt-es-en/basics/" },
    { rel: "models/opus-mt-es-en/practical/index.html", canonical: "https://webai.show/models/opus-mt-es-en/practical/" },
    { rel: "models/opus-mt-es-en/wild/index.html", canonical: "https://webai.show/models/opus-mt-es-en/wild/" },
    { rel: "models/opus-mt-es-en/multi-model/index.html", canonical: "https://webai.show/models/opus-mt-es-en/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing <nav class="crumbs">`);
    assert.match(html, /createModelLoader\(/, `${rel} missing createModelLoader`);
    assert.match(html, /modelId:\s*"Xenova\/opus-mt-es-en"/, `${rel} missing literal OPUS-MT modelId`);
    assert.match(html, /Apache-2\.0/, `${rel} must disclose Apache-2.0`);
    assert.match(html, /details class="show-code"/, `${rel} missing Show the code`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
    assert.match(html, /function abortActiveRun\(/, `${rel} must define abortActiveRun()`);
    assert.doesNotMatch(html, /opus-mt-de-en|German/, `${rel} must not leak German reference copy`);
    for (const sm of html.matchAll(/<summary>([\s\S]*?)<\/summary>/g)) {
      if (!/sc-badge/.test(sm[1])) continue;
      assert.match(sm[1], /Show the code — /, `${rel}: show-code summary must read "Show the code — …"`);
    }
  }

  // Wild: EVERY textarea must carry aria-labelledby, and runDialects gates runRegister
  const wildHtml = fs.readFileSync(path.join(MODEL_DIR, "wild", "index.html"), "utf8");
  const wildTextareas = [...wildHtml.matchAll(/<textarea\b[^>]*>/g)];
  assert.equal(wildTextareas.length, 6, "Expected 6 textareas on wild/index.html");
  for (const m of wildTextareas) {
    assert.match(m[0], /\baria-labelledby="[^"]+"/, `Wild textarea missing aria-labelledby: ${m[0]}`);
  }
  assert.match(wildHtml, /const ok2 = ok && modelReady && !busy \? await runDialects\(\) : false;\s*if \(ok2 && modelReady && !busy\) runRegister\(\);/);

  // Overview: staleness guards on upload/params & Clear metrics reset
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(overviewHtml, /if \(mySeq !== runSeq \|\| myUpload !== uploadSeq\) return;/);
  assert.match(overviewHtml, /alignCheck\.addEventListener\("change", \(\) => abortActiveRun\(\)\);/);
  assert.match(overviewHtml, /mLatency\.textContent = "–";[\s\S]*?mNan\.className = "";/);

  // Practical: monotonic renderSeq, ragged CSV alignment, drag-and-drop, resetSelection on upload, post-render snapshot commit
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(practicalHtml, /let renderSeq = 0;/);
  assert.match(practicalHtml, /const myRender = \+\+renderSeq;/);
  assert.match(practicalHtml, /if \(myRender !== renderSeq\) return/);
  assert.match(practicalHtml, /await yieldToMain\(\);/);
  assert.match(practicalHtml, /normalizeCsvRow\(cellGrid\[r\], header\.length\)/);
  assert.match(practicalHtml, /for \(let c = 0; c < header\.length; c\+\+\)/);
  assert.match(practicalHtml, /addEventListener\("drop"/);
  assert.match(practicalHtml, /function refreshCsvColumnPicker\(\{ resetSelection = false \} = \{\}\)/);
  assert.match(practicalHtml, /batchInput\.value = text;\s*applyMode\(inferredMode, \{ loadPreset: false, resetSelection: true \}\);/);
  assert.match(practicalHtml, /const rendered = await renderCsvTable\(header, outRows, csvColIdx\);\s*if \(!rendered \|\| mySeq !== runSeq\) return;/);
  assert.match(practicalHtml, /batchBeamSelect\.addEventListener\("change", \(\) => abortActiveRun\(\)\);/);
  const css = fs.readFileSync(path.join(MODEL_DIR, "opus-es.css"), "utf8");
  assert.match(css, /\.os-upload-label:focus-within,\s*\.os-upload-label:has\(input:focus-visible\)/);
  assert.match(css, /\.os-upload-label input\[type="file"\][\s\S]*?min-block-size: 44px;[\s\S]*?min-inline-size: 44px;/);

  // Multi-model specific checks (incl. Stage 2 cancellation on Stage 1 commit & queue change)
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(mmHtml, /mapNliClassProbabilities\(/);
  assert.match(mmHtml, /<div class="os-loaders">\s*<div class="os-loader-box">/);
  assert.equal([...mmHtml.matchAll(/\blabel: "[^"]+",\n\s*model: \{/g)].length, 2, "Both stage loaders need explicit label:");
  assert.match(mmHtml, /function clearStage2View\(/);
  assert.match(mmHtml, /mmInput\.addEventListener\("input"[\s\S]*?clearStage2View\(\)/);
  assert.match(mmHtml, /const onQueuesChanged = \(\) => \{\s*stage2Seq \+= 1;\s*stage2Busy = false;/);
  assert.match(mmHtml, /presetId: activePresetId,\s*\};\s*stage2Seq \+= 1;\s*stage2Busy = false;/);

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
  assert.equal(totalShowCode, 14, "Expected 14 Show the code disclosures across all 5 routes");

  // Schema validation for conformance.json & _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must pass validateSuite()");
  assert.equal(suite.identity.hfId, "Helsinki-NLP/opus-mt-es-en");

  const critiquePath = path.join(MODEL_DIR, "_questions.json");
  assert.ok(fs.existsSync(critiquePath), "_questions.json must exist");
  const critique = JSON.parse(fs.readFileSync(critiquePath, "utf8"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique()");
  assert.ok(Array.isArray(critique.guidanceConsulted) && critique.guidanceConsulted.length >= 3);
  assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length > 0);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind), `Invalid followUpGoal kind: ${g.kind}`);
  }
});
