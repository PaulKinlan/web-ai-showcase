// Unit, French sentence splitter, SentencePiece fertility, elision/accent analysis, faux-amis grading,
// beam-ladder diff, lossless .SRT parser, RFC 4180 ragged-safe formula-neutralized CSV, dynamic NLI
// mapping, worker FIFO/lifecycle/cancel, NON_LITERAL_STAGE_PATTERNS, and static-contract tests for
// models/opus-mt-fr-en/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  analyzeFrenchText,
  BASICS_PRESETS,
  BEAM_LADDER,
  calcTokensPerSec,
  clampMaxNewTokens,
  clampNumBeams,
  collectInspectionWords,
  computeWordDiff,
  csvCell,
  DECODER_SIZE_BYTES,
  ENCODER_SIZE_BYTES,
  FAUX_AMIS,
  formatCsvMatrix,
  formatDurationMs,
  formatExportCsv,
  formatSrt,
  formatSubwordPieces,
  gradeFalseFriend,
  groupPiecesIntoWords,
  mapNliClassProbabilities,
  MODEL_ID,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeBeamLadder,
  normalizeCsvRow,
  normalizeTypographicApostrophes,
  OVERVIEW_PRESETS,
  parseCsvRows,
  parseSrt,
  PIPELINE_TASK,
  PRACTICAL_CSV_PRESET,
  PRACTICAL_SRT_PRESET,
  PRACTICAL_TXT_PRESET,
  REGISTER_PAIRS,
  splitFrenchSentences,
  splitParagraphs,
  STAGE2_MODEL_ID,
  UPSTREAM_MODEL_ID,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
} from "../models/opus-mt-fr-en/opus-fr-core.mjs";
import { OpusFrEngine, ZeroShotRoutingClient } from "../models/opus-mt-fr-en/opus-fr.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "opus-mt-fr-en");

// ── 1. Model Metadata & Presets ──────────────────────────────────────────────

test("model metadata matches the live Xenova/opus-mt-fr-en config.json and ONNX tree", () => {
  assert.equal(UPSTREAM_MODEL_ID, "Helsinki-NLP/opus-mt-fr-en");
  assert.equal(MODEL_ID, "Xenova/opus-mt-fr-en");
  assert.equal(MODEL_LICENSE, "Apache-2.0");
  assert.equal(PIPELINE_TASK, "translation");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(ENCODER_SIZE_BYTES, 50_090_398);
  assert.equal(DECODER_SIZE_BYTES, 57_381_512);
  assert.equal(WASM_SIZE_BYTES, 107_471_910);
  assert.equal(WASM_SIZE_MB, 107.47);
  assert.equal(VOCAB_SIZE, 59_514);
  assert.equal(STAGE2_MODEL_ID, "Xenova/nli-deberta-v3-xsmall");
  assert.deepEqual(BEAM_LADDER, [1, 2, 4]);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(FAUX_AMIS.length, 8);
  assert.equal(REGISTER_PAIRS.length, 5);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
  for (
    const list of [OVERVIEW_PRESETS, BASICS_PRESETS, REGISTER_PAIRS, MULTI_MODEL_PRESETS, FAUX_AMIS]
  ) {
    assert.equal(new Set(list.map((p) => p.id)).size, list.length, "preset ids must be unique");
  }

  assert.equal(clampNumBeams(0), 1);
  assert.equal(clampNumBeams(9), 4);
  assert.equal(clampNumBeams("2"), 2);
  assert.equal(clampMaxNewTokens(10), 32);
  assert.equal(clampMaxNewTokens(999), 512);
  assert.deepEqual(normalizeBeamLadder([4, 2, 2, 9]), [1, 2, 4]);
  assert.deepEqual(normalizeBeamLadder(null), [1, 2, 4]);
  assert.equal(calcTokensPerSec(25, 250), 100);
  assert.equal(formatDurationMs(148), "148 ms");
  assert.equal(formatDurationMs(1420), "1.42 s");
});

// ── 2. French Sentence Splitter & Paragraphs ─────────────────────────────────

test("splitFrenchSentences keeps M. / Mme. / Dr / etc. / p. ex. / c.-à-d. and honours « guillemets » and spaced ! ?", () => {
  assert.deepEqual(
    splitFrenchSentences(OVERVIEW_PRESETS.find((p) => p.id === "abbreviations").text),
    [
      "M. Martin arrive à 9 h.",
      "Mme. Bernard, le Dr Leroy, etc. l'attendent au 1er étage.",
      "Avez-vous reçu le colis ?",
      "Oui !",
      "« C'est parfait », a-t-elle répondu.",
    ],
  );
  assert.deepEqual(splitFrenchSentences("Il a dit : « Je pars. » Puis il est sorti."), [
    "Il a dit : « Je pars. »",
    "Puis il est sorti.",
  ]);
  assert.deepEqual(
    splitFrenchSentences("Des pommes, des poires, etc. Ensuite rien… Vraiment ?! Oui."),
    [
      "Des pommes, des poires, etc.",
      "Ensuite rien…",
      "Vraiment ?!",
      "Oui.",
    ],
  );
  assert.deepEqual(
    splitFrenchSentences("Voir p. ex. la page 3, c.-à-d. la suite. J. Dupont signe."),
    [
      "Voir p. ex. la page 3, c.-à-d. la suite.",
      "J. Dupont signe.",
    ],
  );
  assert.deepEqual(splitFrenchSentences("Bonjour !\nÇa va ?"), ["Bonjour !", "Ça va ?"]);
  assert.deepEqual(splitFrenchSentences(""), []);

  const paras = splitParagraphs(PRACTICAL_TXT_PRESET);
  assert.equal(paras.length, 6);
  assert.match(paras[5], /^Cordialement,\nMme\. Claire Rousseau/);
});

// ── 3. SentencePiece Fertility, Elisions & Typography ────────────────────────

test("formatSubwordPieces + groupPiecesIntoWords give per-word fertility and ignore French spaced punctuation", () => {
  const f = formatSubwordPieces(
    ["▁L", "'", "avocat", "▁qu", "'", "elle", "▁!", "</s>"],
    "L'avocat qu'elle !",
  );
  assert.equal(f.totalPieces, 8);
  assert.equal(f.contentPieces, 7);
  assert.equal(f.subwordCount, 4);
  assert.equal(f.wordCount, 2, "the free-standing ! is not a word");
  assert.equal(f.pieces[7].kind, "special");
  const groups = groupPiecesIntoWords(f);
  assert.deepEqual(
    groups.map((g) => [g.text, g.count]),
    [["L'avocat", 3], ["qu'elle", 3], ["!", 1]],
  );
});

test("analyzeFrenchText / collectInspectionWords find elisions, accents and hyphenated compounds", () => {
  const a = analyzeFrenchText(BASICS_PRESETS[0].text);
  assert.deepEqual(a.elisions.map((e) => e.form), [
    "L'avocat",
    "qu'elle",
    "n'a",
    "qu'il",
    "s'agissait",
    "d'une",
    "jusqu'à",
    "l'enquête",
    "l'ait",
  ]);
  assert.equal(a.elisions[6].clitic, "jusqu'");
  const c = analyzeFrenchText("Mon porte-monnaie, a-t-elle dit, est l’été.");
  assert.deepEqual(c.hyphenated, ["porte-monnaie", "a-t-elle"]);
  assert.ok(c.accented.includes("été"));
  assert.equal(c.curlyApostrophes, 1);
  assert.equal(c.elisions[0].curly, true);
  const items = collectInspectionWords(BASICS_PRESETS[2].text, 6);
  assert.deepEqual(items.map((i) => i.word), [
    "porte-monnaie",
    "sèche-cheveux",
    "resté",
    "à",
    "côté",
  ]);
  assert.deepEqual(items.slice(0, 2), [{ word: "porte-monnaie", kind: "compound" }, {
    word: "sèche-cheveux",
    kind: "compound",
  }]);
  assert.equal(normalizeTypographicApostrophes("l’avocat qu‘il"), "l'avocat qu'il");
  assert.match(
    PRACTICAL_TXT_PRESET,
    /’/,
    "TXT preset uses typographic apostrophes to exercise normalisation",
  );
});

// ── 4. Faux Amis Grading & Word Diff ─────────────────────────────────────────

test("gradeFalseFriend distinguishes avoided / trapped / mixed / unclear with whole-word matching", () => {
  const byId = Object.fromEntries(FAUX_AMIS.map((f) => [f.id, f]));
  assert.equal(
    gradeFalseFriend("Currently, I work in Lyon.", byId.actuellement).verdict,
    "avoided",
  );
  assert.equal(gradeFalseFriend("Actually, I work in Lyon.", byId.actuellement).verdict, "trapped");
  assert.equal(
    gradeFalseFriend("Actually I currently work there.", byId.actuellement).verdict,
    "mixed",
  );
  assert.equal(gradeFalseFriend("I work in Lyon.", byId.actuellement).verdict, "unclear");
  assert.equal(
    gradeFalseFriend("The rental costs a thousand euros.", byId.location).verdict,
    "avoided",
  );
  assert.equal(
    gradeFalseFriend("The location of this flat costs a lot.", byId.location).verdict,
    "trapped",
  );
  assert.equal(
    gradeFalseFriend("A bakery at the cornerstone", byId.coin).verdict,
    "unclear",
    "no partial-word hits",
  );
  for (const f of FAUX_AMIS) {
    assert.ok(f.correct.length && f.trap.length && f.sentence && f.word, `${f.id} incomplete`);
  }
});

test("computeWordDiff detects identical outputs and exact lexical/reordering changes", () => {
  const same = computeWordDiff("I gave it to him.", "I gave it to him.");
  assert.equal(same.identical, true);
  assert.equal(same.changedWords, 0);
  const d = computeWordDiff("I have not yet given it to him", "I haven't given it to him yet");
  assert.equal(d.identical, false);
  assert.ok(d.ops.some((o) => o.kind === "removed" && o.word === "have"));
  assert.ok(d.ops.some((o) => o.kind === "added" && o.word === "yet"));
});

// ── 5. Lossless .SRT & Ragged-Safe CSV ───────────────────────────────────────

test("parseSrt and formatSrt preserve cue indices, timestamps, and multi-line French text verbatim", () => {
  const cues = parseSrt(PRACTICAL_SRT_PRESET);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].index, "1");
  assert.equal(cues[0].timecode, "00:00:01,000 --> 00:00:03,800");
  assert.equal(cues[0].lines.length, 2);
  assert.match(cues[4].text, /ne sois pas en retard/);
  const out = formatSrt(cues.map((c, i) => ({ ...c, translatedText: `Line ${i + 1}` })));
  assert.match(out, /^1\n00:00:01,000 --> 00:00:03,800\nLine 1\n\n2\n/);
  assert.equal(out.endsWith("\n"), true);
  assert.deepEqual(
    parseSrt("\uFEFF1\r\n00:00:01.000 --> 00:00:02.000\r\nSalut\r\n").map((c) => c.text),
    ["Salut"],
  );
  assert.deepEqual(parseSrt("no timestamps here"), []);
});

test("parseCsvRows, normalizeCsvRow, and csvCell handle the ragged French preset and formula neutralisation", () => {
  const rows = parseCsvRows(PRACTICAL_CSV_PRESET);
  assert.equal(rows.length, 6);
  assert.deepEqual(rows[0], ["ticket_id", "category", "french_text", "priority"]);
  assert.equal(rows[1][2].includes("29,90 €"), true, "quoted comma kept inside the cell");
  assert.equal(rows[5].length, 3, "last preset row is ragged (no priority)");
  assert.deepEqual(normalizeCsvRow(rows[5], 4).slice(3), [""]);
  assert.deepEqual(normalizeCsvRow(["a", "b", "c", "d", "e"], 3), ["a", "b", "c"]);
  assert.deepEqual(parseCsvRows('a,"b ""q""\nnl",c\n'), [["a", 'b "q"\nnl', "c"]]);

  assert.equal(csvCell("=HYPERLINK(1)"), "'=HYPERLINK(1)");
  assert.equal(csvCell("  +33 1 23"), "'  +33 1 23");
  assert.equal(csvCell("-30 % de remise"), "'-30 % de remise");
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(csvCell('dit "oui", puis'), '"dit ""oui"", puis"');
  assert.equal(csvCell("Bonjour"), "Bonjour");
  assert.equal(formatExportCsv([{ a: "=1", b: "x" }], ["a", "b"]), "a,b\r\n'=1,x\r\n");
  assert.equal(formatCsvMatrix([["h"], ["l'été, chaud"]]), 'h\r\n"l\'été, chaud"\r\n');
});

// ── 6. Dynamic Stage 2 NLI Mapping ───────────────────────────────────────────

test("mapNliClassProbabilities handles DeBERTa-v3 and arbitrary id2label orderings", () => {
  const deberta = mapNliClassProbabilities(
    [{ label: "billing", probs: [0.1, 0.8, 0.1], logits: [-1, 2, -1] }],
    ["contradiction", "entailment", "neutral"],
  );
  assert.deepEqual(deberta.indices, { contradiction: 0, entailment: 1, neutral: 2 });
  assert.equal(deberta.rows[0].entailment, 0.8);
  assert.equal(deberta.rows[0].logits.entailment, 2);

  const shuffled = mapNliClassProbabilities([{ label: "x", probs: [0.7, 0.2, 0.1] }], [
    "ENTAILMENT",
    "Neutral",
    "contradiction",
  ]);
  assert.equal(shuffled.rows[0].entailment, 0.7);
  assert.equal(shuffled.rows[0].contradiction, 0.1);
  assert.equal(shuffled.rows[0].logits.neutral, 0);

  const fallback = mapNliClassProbabilities([{ label: "y", probs: [0.2, 0.3, 0.5] }], null);
  assert.equal(fallback.rows[0].entailment, 0.5);
});

// ── 7. Mocked Worker Clients: FIFO, Coalesced Load, Cancel, Teardown ─────────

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

test("OpusFrEngine enforces coalesced load, strict FIFO, step progress, cancelBatch, teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new OpusFrEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);
  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 107.47 },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 107.47);

  const steps = [];
  const p1 = engine.translate("Bonjour !", {
    numBeams: 1,
    onStep: (done, total) => steps.push([done, total]),
  });
  const p2 = engine.compareBeams("Je ne le lui ai pas donné.", { widths: [1, 2, 4] });
  const p3 = engine.translateBatch(["Salut", "Merci"]);
  const p4 = engine.tokenizeWords(["l'avocat", "l’avocat"]);
  assert.equal(typeof p3.jobId, "number");

  // Strict FIFO: only the first request is on the wire.
  assert.deepEqual(spawned[0].posted.filter((m) => m.type !== "load").map((m) => m.type), [
    "translate",
  ]);
  const firstId = spawned[0].posted.find((m) => m.type === "translate").id;
  spawned[0].emit("message", { data: { type: "step", id: firstId, done: 1, total: 1 } });
  spawned[0].emit("message", {
    data: { type: "result", id: firstId, translation: "Hello!", ms: 148, nanCount: 0 },
  });
  assert.equal((await p1).translation, "Hello!");
  assert.deepEqual(steps, [[1, 1]]);

  const cmp = spawned[0].posted.find((m) => m.type === "compareBeams");
  assert.deepEqual(cmp.widths, [1, 2, 4]);
  // Cancelling a still-queued batch drops it locally (never posted) with err.isCancelled.
  engine.cancelBatch(p3.jobId);
  await assert.rejects(p3, (err) => err?.isCancelled === true);
  spawned[0].emit("message", {
    data: { type: "compareResult", id: cmp.id, runs: [], nanCount: 0 },
  });
  await p2;
  assert.equal(spawned[0].posted.some((m) => m.type === "translateBatch"), false);
  const tok = spawned[0].posted.find((m) => m.type === "tokenizeWords");
  assert.deepEqual(tok.words, ["l'avocat", "l’avocat"]);
  spawned[0].emit("message", {
    data: { type: "tokensResult", id: tok.id, items: [], nanCount: 0 },
  });
  assert.equal((await p4).nanCount, 0);

  // Cancelling an in-flight batch posts an out-of-band cancel and resolves with the worker's partial result.
  const p5 = engine.translateBatch(["A", "B", "C"]);
  const b5 = spawned[0].posted.find((m) => m.type === "translateBatch");
  engine.cancelBatch(p5.jobId);
  assert.deepEqual(spawned[0].posted.at(-1), { type: "cancel", id: b5.id });
  spawned[0].emit("message", {
    data: {
      type: "batchResult",
      id: b5.id,
      results: [{ translation: "A" }],
      completed: 1,
      total: 3,
      cancelled: true,
    },
  });
  const r5 = await p5;
  assert.equal(r5.cancelled, true);
  assert.equal(r5.completed, 1);

  // dispose() immediately rejects in-flight work with err.isDisposed = true.
  const p6 = engine.translate("Au revoir");
  engine.dispose("Released");
  await assert.rejects(p6, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.type === "dispose"));
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(engine.ready, false, "late message from a terminated worker is ignored");

  // Load-phase fatal error tears down the worker so Retry spawns a clean one.
  const failLoad = engine.load();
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

  const c1 = client.classify("I was charged twice", ["billing", "outage"], true);
  const c2 = client.classify("The customer is angry", ["angry", "satisfied"], false);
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
  assert.equal((await c1).scored[0].label, "billing");
  const second = spawned[0].posted.filter((m) => m.type === "run")[1];
  assert.equal(second.multiLabel, false);

  client.dispose("Released");
  await assert.rejects(c2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.equal(client.ready, false);
});

// ── 8. NON_LITERAL_STAGE_PATTERNS & Static Invariant Suite ───────────────────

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

test("all 5 routes, worker, client, CSS, and artifacts satisfy strict static contracts", () => {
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
  assert.deepEqual(
    allFiles.filter((f) => mediaExt.test(f)),
    [],
    "Zero bundled raster/audio files allowed",
  );
  assert.equal(
    fs.existsSync(path.join(MODEL_DIR, "acceptance.json")),
    false,
    "Must not create acceptance.json",
  );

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
    assert.doesNotMatch(src, /\r/, `${rel} must use LF line endings`);
    if (/\.(css|js|mjs|html)$/.test(f)) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} must contain zero raw hex colors`);
    }
    // Stage 9 currency trap: never a bare runtime pin followed by punctuation (prose says "Transformers.js 3.7.5").
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@/,
      `${rel} must not embed an npm-style runtime pin`,
    );
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Non-semver runtime pin "${m[0]}" in ${rel}`);
    }

    if (f.endsWith(".js") || f.endsWith(".mjs")) {
      const scan = stripCommentsAndStringsForStageScan(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(
          m,
          null,
          `Non-literal stage load in ${rel}: ${m ? src.slice(m.index, m.index + 80) : ""}`,
        );
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStringsForStageScan(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(
            m,
            null,
            `Non-literal stage load in ${rel}: ${m ? sm[1].slice(m.index, m.index + 80) : ""}`,
          );
        }
      }
    }
  }

  // Worker invariants
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(
    workerSrc,
    /from\s+"\.\.\/\.\.\/lib\/webai\.js"/,
    "worker.js must use shared ../../lib/webai.js",
  );
  assert.match(
    workerSrc,
    /pipeline\(\s*"translation",\s*"Xenova\/opus-mt-fr-en"/,
    "literal model ID at pipeline()",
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
  assert.match(workerSrc, /type === "cancel"/);
  assert.match(workerSrc, /cancelledJobs\.has\(id\)/);

  // Client invariants
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "opus-fr.js"), "utf8");
  assert.match(clientSrc, /new URL\("\.\.\/zero-shot-text\/worker\.js",\s*import\.meta\.url\)/);
  assert.match(clientSrc, /err\.isDisposed = true/);
  assert.ok(
    fs.existsSync(path.join(ROOT, "models", "zero-shot-text", "worker.js")),
    "reused Stage 2 worker exists",
  );

  // CSS: design tokens + 44px targets incl. file input
  const css = fs.readFileSync(path.join(MODEL_DIR, "opus-fr.css"), "utf8");
  assert.match(
    css,
    /\.of-upload-label:focus-within,\s*\n\.of-upload-label:has\(input:focus-visible\)/,
  );
  assert.match(
    css,
    /\.of-upload-label input\[type="file"\] \{[^}]*min-block-size: 44px;[^}]*min-inline-size: 44px;/,
  );

  const routes = ["", "basics/", "practical/", "wild/", "multi-model/"].map((r) => ({
    rel: `models/opus-mt-fr-en/${r}index.html`,
    canonical: `https://webai.show/models/opus-mt-fr-en/${r}`,
  }));
  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /<nav class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.equal((html.match(/<a href="[^"]*"( aria-current="page")?>/g) || []).length > 5, true);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing <nav class="crumbs">`);
    assert.match(html, /createModelLoader\(/, `${rel} missing createModelLoader`);
    assert.match(
      html,
      /modelId:\s*"Xenova\/opus-mt-fr-en"/,
      `${rel} missing literal OPUS-MT modelId`,
    );
    assert.match(html, /Apache-2\.0/, `${rel} must disclose Apache-2.0`);
    assert.match(html, /107\.47 MB/, `${rel} must disclose the real download size`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
    assert.match(html, /function abortActiveRun\(/, `${rel} must define abortActiveRun()`);
    assert.match(html, /lang="fr"/, `${rel} must mark French text with lang="fr"`);
    // Every textarea is labelled
    for (const m of html.matchAll(/<textarea\b[^>]*\bid="([^"]+)"[^>]*>/g)) {
      assert.ok(
        html.includes(`for="${m[1]}"`) || /aria-labelledby=/.test(m[0]),
        `${rel}: textarea #${m[1]} unlabelled`,
      );
    }
    // Explicit descriptive Show-the-code summaries
    const details = [...html.matchAll(/<details class="show-code"[\s\S]*?<\/details>/g)].map((m) =>
      m[0]
    );
    assert.ok(details.length >= 2, `${rel} needs at least 2 Show the code panels`);
    for (const d of details) {
      assert.match(
        d,
        /<span>Show the code — <code>[^<]+<\/code> <code>[^<]+<\/code>: [^<]/,
        `${rel}: non-descriptive Show the code summary`,
      );
    }
  }

  // Wild: EVERY textarea must carry aria-labelledby
  const wildHtml = fs.readFileSync(path.join(MODEL_DIR, "wild", "index.html"), "utf8");
  const wildTextareas = [...wildHtml.matchAll(/<textarea\b[^>]*>/g)];
  assert.equal(wildTextareas.length, 3, "Expected 3 textareas on wild/index.html");
  for (const m of wildTextareas) {
    assert.match(
      m[0],
      /\baria-labelledby="[^"]+"/,
      `Wild textarea missing aria-labelledby: ${m[0]}`,
    );
  }

  // Overview: upload mySeq guard (try + catch) and clearBtn resets stale tables/pills/metrics
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(
    overviewHtml,
    /fileUpload\.addEventListener\("change",\s*async \(\) => \{[\s\S]*?abortActiveRun\(\);\s*\n\s*const mySeq = runSeq;[\s\S]*?await readTextFile\(file\);\s*\n\s*if \(mySeq !== runSeq\) return;[\s\S]*?catch \(err\) \{\s*\n\s*if \(mySeq !== runSeq\) return;/,
  );
  assert.match(
    overviewHtml,
    /clearBtn\.addEventListener\("click",\s*\(\) => \{[\s\S]*?alignTbody\.replaceChildren\([\s\S]*?wordPills\.replaceChildren\([\s\S]*?tokenPills\.replaceChildren\([\s\S]*?spSummary\.textContent =[\s\S]*?mNan\.textContent = "–";/,
  );

  // Basics: maxTokensSelect aborts active run and re-runs comparison
  const basicsHtml = fs.readFileSync(path.join(MODEL_DIR, "basics", "index.html"), "utf8");
  assert.match(
    basicsHtml,
    /maxTokensSelect\.addEventListener\("change",\s*\(\) => \{[\s\S]*?abortActiveRun\(\);\s*\n\s*runCompare\(\);/,
  );

  // Practical: renderSeq across yieldToMain, ragged CSV alignment, drop zone, cancel, normalisation,
  // upload mySeq staleness guard, CSV column picker reset on mode/upload, post-render snapshot commit
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(practicalHtml, /let renderSeq = 0;/);
  assert.match(practicalHtml, /const myRender = \+\+renderSeq;/);
  assert.match(
    practicalHtml,
    /await yieldToMain\(\);\s*\n\s*if \(myRender !== renderSeq\) return false;/,
  );
  assert.match(practicalHtml, /normalizeCsvRow\(cellGrid\[r\], header\.length\)/);
  assert.match(practicalHtml, /for \(let c = 0; c < header\.length; c\+\+\)/);
  assert.match(practicalHtml, /attachFileDrop\(dropzone,/);
  assert.match(practicalHtml, /accept="\.srt,\.csv,\.txt/);
  assert.match(practicalHtml, /engine\.cancelBatch\(activeJobId\)/);
  assert.match(practicalHtml, /normalizeTypographicApostrophes/);
  assert.match(
    practicalHtml,
    /function refreshCsvColumnPicker\(\{ reset = false \} = \{\}\)[\s\S]*?const prevVal = reset \? "" : csvColSelect\.value;/,
  );
  assert.match(
    practicalHtml,
    /async function loadFile\(file\) \{[\s\S]*?abortActiveRun\(\);\s*\n\s*const mySeq = runSeq;[\s\S]*?await readTextFile\(file\);\s*\n\s*if \(mySeq !== runSeq\) return;[\s\S]*?batchInput\.value = text;\s*\n\s*applyMode\(inferred,\s*\{ loadPreset: false, resetColumns: true \}\);[\s\S]*?catch \(err\) \{\s*\n\s*if \(mySeq !== runSeq\) return;/,
  );
  assert.doesNotMatch(
    practicalHtml,
    /lastSnapshot\s*=\s*\{[\s\S]{0,600}await renderRows\(/,
    "practical/index.html must not commit lastSnapshot before renderRows completes",
  );
  assert.equal(
    (practicalHtml.match(
      /if \(!ok \|\| mySeq !== runSeq\) return;\s*\n\s*lastSnapshot = candidateSnapshot;/g,
    ) || []).length,
    3,
    "practical/index.html must commit lastSnapshot after renderRows in all 3 modes",
  );

  // Multi-model: two loader boxes as the only children of .of-loaders, explicit labels, Stage 2 reuse
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(mmHtml, /mapNliClassProbabilities\(queueRes\.nli, queueRes\.classNames\)/);
  assert.match(mmHtml, /label: "OPUS-MT FR→EN"/);
  assert.match(mmHtml, /label: "DeBERTa-v3 Zero-Shot NLI"/);
  const loaders = mmHtml.match(/<div class="of-loaders">([\s\S]*?)\n {8}<\/div>\n/);
  assert.ok(loaders, "multi-model needs a .of-loaders grid");
  assert.equal((loaders[1].match(/<div class="of-loader-box">/g) || []).length, 2);
  assert.doesNotMatch(
    loaders[1],
    /<(?:a|button|input|textarea|select|details)\b/,
    "loader boxes stay clean for the Workflow Model Pack Bar",
  );
  assert.match(mmHtml, /function clearStage2View\(/);
  assert.match(mmHtml, /mmInput\.addEventListener\("input", \(\) => \{[\s\S]*?clearStage2View\(/);
  assert.match(
    mmHtml,
    /mmMultiLabel\.addEventListener\("change",\s*\(\) => \{[\s\S]*?stage2Seq \+= 1;\s*\n\s*stage2Busy = false;\s*\n\s*setStatus\(stage2Status,\s*""\);/,
  );
  // Stage 1 onDispose must not clear Stage 2 output.
  const s1Dispose = mmHtml.match(
    /mount: \$\("loader-opus"\)[\s\S]*?onDispose: \(\) => \{([\s\S]*?)\n {8}\},/,
  );
  assert.ok(s1Dispose);
  assert.doesNotMatch(s1Dispose[1], /clearStage2View|stage2Snapshot = null/);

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
        `${rel}: bad range ${startLine}-${endLine} for ${m[1]}`,
      );
      assert.match(
        lines[startLine - 1],
        /^(?:export\s+)?(?:async\s+)?(?:function|class|const)\s+/,
        `${rel} ${m[1]}:${startLine} must start on a declaration`,
      );
      assert.equal(
        lines[endLine - 1],
        "}",
        `${rel} ${m[1]}:${endLine} must end cleanly on closing "}"`,
      );
    }
  }
  assert.equal(totalShowCode, 14, "Expected 14 Show the code disclosures across all 5 routes");

  // Schema validation for conformance.json & _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must pass validateSuite()");
  assert.equal(suite.id, "opus-mt-fr-en");
  assert.equal(suite.identity.hfId, "Helsinki-NLP/opus-mt-fr-en");

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique()");
  assert.ok(
    critique.guidanceConsulted.length > 0,
    "frontend critique must record guidanceConsulted",
  );
  assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length > 0);
  for (const g of critique.followUpGoals) {
    assert.ok(
      ["additive-demo", "targeted-fix"].includes(g.kind),
      `Invalid followUpGoal kind: ${g.kind}`,
    );
  }
});
