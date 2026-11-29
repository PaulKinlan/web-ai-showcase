// Unit, SRT/CSV/JSON/i18n export sanitization, BLEU/chrF round-trip drift metrics, worker
// FIFO/lifecycle, drop/paste wiring, STAGE_PATTERNS / NON_LITERAL_STAGE_PATTERNS, and static-contract
// tests for models/opus-mt-en-fr/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeFrenchOrthography,
  BASICS_PRESETS,
  COMBINED_MULTI_MB,
  computeRoundTripMetrics,
  computeTranslationMetrics,
  computeWordDiff,
  DECODER_BYTES,
  DEVICE,
  DTYPE,
  ENCODER_BYTES,
  escapeCsvCell,
  formatBatchCsv,
  formatI18nJson,
  formatRoundTripCsv,
  formatRoundTripJson,
  formatSrt,
  formatTranslationJson,
  formatTranslationTxt,
  groupPiecesIntoWords,
  LICENSE_NAME,
  MODEL_MAX_LENGTH,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  MULTI_MODEL_PRESETS,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  parseCsv,
  parsePlainBatch,
  parseSrt,
  PRACTICAL_CSV_SAMPLE,
  PRACTICAL_SRT_SAMPLE,
  PRACTICAL_TXT_SAMPLE,
  REGISTER_SUBJUNCTIVE_PAIRS,
  RUNTIME,
  sanitizeSrtBody,
  SLUG,
  splitEnglishSentences,
  STAGE2_DTYPE,
  STAGE2_LICENSE,
  STAGE2_ONNX_REPO,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM_MODEL,
  TASK,
  UPSTREAM_MODEL,
  WILD_STRESS_PROBES,
} from "../models/opus-mt-en-fr/opus-en-fr-core.mjs";
import {
  BackTransFrEnClient,
  OpusEnFrEngine,
  wireDropZone,
  wirePasteTextOrFile,
} from "../models/opus-mt-en-fr/opus-en-fr.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/opus-mt-en-fr");

const STAGE_PATTERNS = [
  /\bmodelId\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bmodel\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bpipeline\(\s*["'`][^"'`]*["'`]\s*,\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bfrom_?pretrained\(\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/gi,
];

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function blankNonScript(src) {
  const keep = new Uint8Array(src.length);
  const re = /<script\b[^>]*>([\s\S]*?)<\/script\s*>/gi;
  let m;
  while ((m = re.exec(src))) {
    if (m[1].length === 0) continue;
    const start = m.index + m[0].indexOf(m[1]);
    for (let i = start; i < start + m[1].length; i++) keep[i] = 1;
  }
  return src.split("").map((ch, i) => (keep[i] || ch === "\n" ? ch : " ")).join("");
}

function blankStringsAndComments(src) {
  const out = src.split("");
  const n = src.length;
  let i = 0;
  while (i < n) {
    const ch = src[i];
    if (ch === "/" && src[i + 1] === "/") {
      while (i < n && src[i] !== "\n") out[i++] = " ";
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
}

test("model metadata constants, exact ?blobs=true byte sizes, and curated 5-route presets", () => {
  assert.equal(SLUG, "opus-mt-en-fr");
  assert.equal(UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-en-fr");
  assert.equal(ONNX_REPO, "Xenova/opus-mt-en-fr");
  assert.equal(TASK, "translation");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(RUNTIME, "transformers.js");
  assert.equal(LICENSE_NAME, "Apache-2.0");

  assert.equal(ENCODER_BYTES, 50090398);
  assert.equal(DECODER_BYTES, 57381512);
  assert.equal(MODEL_TOTAL_BYTES, 107471910);
  assert.equal(MODEL_SIZE_MB, 107.47);
  assert.equal(MODEL_VOCAB_SIZE, 59514);
  assert.equal(MODEL_MAX_LENGTH, 512);

  assert.equal(STAGE2_UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-fr-en");
  assert.equal(STAGE2_ONNX_REPO, "Xenova/opus-mt-fr-en");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_SIZE_MB, 107.5);
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(COMBINED_MULTI_MB, 214.94);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(REGISTER_SUBJUNCTIVE_PAIRS.length, 4);
  assert.equal(WILD_STRESS_PROBES.length, 6);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

test("splitEnglishSentences, analyzeFrenchOrthography, groupPiecesIntoWords, and computeTranslationMetrics", () => {
  const segs = splitEnglishSentences(
    'Dr. J. K. Smith tested v3.14 (e.g. local WASM, etc.) and asked: "Ready?" Yes! It works offline.',
    { maxChars: 260 },
  );
  assert.equal(segs.length, 3);
  assert.match(segs[0], /^Dr\. J\. K\. Smith.*"Ready\?"$/);
  assert.equal(segs[1], "Yes!");
  assert.equal(segs[2], "It works offline.");

  const ortho = analyzeFrenchOrthography(
    "L'intelligence artificielle fonctionne ! « C'est très rapide », dit-elle.",
  );
  assert.equal(ortho.elisionCount, 2);
  assert.ok(ortho.accentCount >= 1);
  assert.equal(ortho.guillemetCount, 2);
  assert.ok(ortho.spacedPunctCount >= 2);
  assert.match(ortho.typographyNote, /French spaced punctuation/);

  const groups = groupPiecesIntoWords([
    { piece: "▁L" },
    { piece: "'" },
    { piece: "intelligence" },
    { piece: "▁artificielle" },
    { piece: "</s>" },
  ]);
  assert.equal(groups.length, 2);
  assert.equal(groups[0].text, "L'intelligence");
  assert.equal(groups[0].count, 3);
  assert.equal(groups[1].text, "artificielle");
  assert.equal(groups[1].count, 1);

  const metrics = computeTranslationMetrics({
    source: "Save changes",
    translation: "Enregistrer les modifications !",
    inTokens: 3,
    outTokens: 6,
    ms: 120,
  });
  assert.equal(metrics.srcWords, 2);
  assert.ok(metrics.charExpansionPct > 100);
  assert.equal(metrics.tokensPerSec, 50);

  const diff = computeWordDiff("Enregistrer les modifications", "Sauvegarder les changements");
  assert.equal(diff.identical, false);
  assert.ok(diff.aTokens.some((t) => t.kind === "changed" && t.text === "Enregistrer"));
  assert.ok(diff.bTokens.some((t) => t.kind === "changed" && t.text === "Sauvegarder"));
});

test("lossless sanitized SRT, ragged-safe RFC 4180 CSV (English auto-col & OWASP formula defense), TXT, and i18n JSON", () => {
  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].timingLine, "00:00:01,000 --> 00:00:04,200");

  assert.equal(
    sanitizeSrtBody("Step 1 --> Step 2\n   \t  \n\nNext ---> line"),
    "Step 1 → Step 2\nNext → line",
  );
  assert.equal(formatSrt([]), "");
  assert.equal(
    formatSrt([{
      index: "1",
      timingLine: "00:00:01,000 --> 00:00:02,000",
      sourceText: "Hello",
      translation: "",
    }], { bilingual: true }),
    "1\n00:00:01,000 --> 00:00:02,000\nHello\n",
  );

  const dirtyCues = [
    {
      index: "1",
      timingLine: "00:00:01,000 --> 00:00:03,000",
      sourceText: "Hello --> world",
      translation: "Bonjour --> le monde\n\nDeuxième ligne ---> ok",
    },
  ];
  const srtOut = formatSrt(dirtyCues, { bilingual: false });
  assert.match(
    srtOut,
    /^1\n00:00:01,000 --> 00:00:03,000\nBonjour → le monde\nDeuxième ligne → ok\n$/,
  );
  const srtBi = formatSrt(dirtyCues, { bilingual: true });
  assert.match(srtBi, /Bonjour → le monde\nDeuxième ligne → ok\nHello → world/);

  assert.throws(() => parseSrt(""), /empty/i);
  assert.throws(() => parseSrt("not an srt file"), /No valid SRT cues/i);

  const plainItems = parsePlainBatch(PRACTICAL_TXT_SAMPLE);
  assert.equal(plainItems.length, 3);

  // Ragged CSV with extra trailing column + auto-selected English column
  const raggedCsv = `id,en_string,limit\n1,"Save changes",20,extra_note\n2,"Cancel"\n`;
  const parsedRagged = parseCsv(raggedCsv);
  assert.equal(parsedRagged.defaultTextCol, "en_string");
  assert.equal(parsedRagged.rows[0].col_4, "extra_note");
  assert.equal(parsedRagged.rows[1].limit, "");

  const parsedSampleCsv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(parsedSampleCsv.rows.length, 5);
  assert.equal(parsedSampleCsv.defaultTextCol, "en_string");

  // OWASP formula-injection defense: /^[ \t\r\n]*[=+\-@\t\r]/
  assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(escapeCsvCell("  +cmd"), "'  +cmd");
  assert.equal(escapeCsvCell("\n-1+1"), '"\'\n-1+1"');
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");
  assert.equal(escapeCsvCell("\r=1"), '"\'\r=1"');

  // Explicit headers on 0 rows
  assert.equal(
    formatBatchCsv("csv", [], ["key", "en_string"]),
    "key,en_string,fr_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatBatchCsv("srt", []),
    "file,cue_index,timing,en_source,fr_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatRoundTripCsv([]),
    "preset_id,en_source,fr_intermediate,en_back_translation,word_overlap_pct,bleu_pct,chrf_pct,fr_expansion_pct,stage1_ms,stage2_ms\r\n",
  );

  // JSON & i18n JSON exports use upstreamModel:, never bare model:
  const jsonStr = formatTranslationJson({
    route: "models/opus-mt-en-fr/",
    mode: "overview",
    items: [{ source: "Hello", translation: "Bonjour" }],
    stats: { ms: 100, nanCount: 0 },
    numBeams: 1,
    maxNewTokens: 256,
  });
  const parsedJson = JSON.parse(jsonStr);
  assert.equal(parsedJson.upstreamModel, UPSTREAM_MODEL);
  assert.equal("model" in parsedJson, false);

  const i18nObj = JSON.parse(
    formatI18nJson({
      route: "models/opus-mt-en-fr/practical/",
      mode: "csv",
      items: [{
        index: "1",
        row: { key: "nav.save" },
        sourceText: "Save",
        translation: "Enregistrer",
      }],
      stats: { completed: 1, total: 1 },
      numBeams: 1,
    }),
  );
  assert.equal(i18nObj.upstreamModel, UPSTREAM_MODEL);
  assert.equal(i18nObj.locales.en["nav.save"], "Save");
  assert.equal(i18nObj.locales.fr["nav.save"], "Enregistrer");

  const txtOut = formatTranslationTxt([{ source: "Hello", translation: "Bonjour" }], {
    bilingual: true,
  });
  assert.equal(txtOut, "[EN] Hello\n[FR] Bonjour\n");
});

test("computeRoundTripMetrics computes BLEU, chrF, word overlap, and drift verdict", () => {
  const exact = computeRoundTripMetrics(
    "All uploaded files stay on your device.",
    "Tous les fichiers téléchargés restent sur votre appareil.",
    "All uploaded files stay on your device.",
  );
  assert.equal(exact.wordOverlapPct, 100);
  assert.equal(exact.bleuPct, 100);
  assert.equal(exact.chrfPct, 100);
  assert.equal(exact.verdict, "faithful");

  const drifted = computeRoundTripMetrics(
    "Actually, the librarian updated the resume.",
    "En fait, le bibliothécaire a mis à jour le CV.",
    "In fact, the manager deleted the report.",
  );
  assert.ok(drifted.wordOverlapPct < 60);
  assert.ok(drifted.chrfPct < 70);
  assert.equal(drifted.identical, false);

  const rtJson = JSON.parse(
    formatRoundTripJson({
      presetId: "ux-action",
      sourceText: "Save changes",
      frenchText: "Enregistrer les modifications",
      backText: "Save changes",
      metrics: exact,
      stage1Stats: { ms: 120, nanCount: 0 },
      stage2Stats: { ms: 110, nanCount: 0 },
    }),
  );
  assert.equal(rtJson.stage1Forward.upstreamModel, UPSTREAM_MODEL);
  assert.equal(rtJson.stage2BackTranslation.upstreamModel, STAGE2_UPSTREAM_MODEL);
});

test("OpusEnFrEngine & BackTransFrEnClient enforce coalesced load, FIFO, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new OpusEnFrEngine({ workerFactory: (url) => new FakeWorker(url) });
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  workers[0].emit("message", { data: { type: "error", loadId: 999, message: "stale" } });
  assert.equal(workers[0].terminated, false);
  workers[0].emit("message", { data: { type: "error", loadId: 1, message: "HTTP 503" } });
  await assert.rejects(l1, /HTTP 503/);
  await assert.rejects(l2, /HTTP 503/);
  assert.equal(workers[0].terminated, true);

  const l3 = engine.load();
  assert.equal(workers.length, 2);
  workers[1].emit("message", { data: { type: "ready", loadId: 2, device: "wasm" } });
  await l3;
  assert.equal(engine.ready, true);

  const p1 = engine.translate({ text: "One." });
  const p2 = engine.translate({ text: "Two." });
  assert.equal(workers[1].posted.filter((m) => m.type === "translate").length, 1);
  const firstId = workers[1].posted.find((m) => m.type === "translate").id;
  workers[1].emit("message", {
    data: {
      type: "result",
      id: firstId,
      translation: "Un.",
      segments: [],
      metrics: {},
      nanCount: 0,
    },
  });
  assert.equal((await p1).translation, "Un.");

  engine.dispose("user release");
  assert.equal(workers[1].terminated, true);
  assert.ok(workers[1].posted.some((m) => m.type === "dispose"));
  await assert.rejects(p2, (err) => err?.isDisposed === true);

  // BackTransFrEnClient reuses opus-mt-fr-en/worker.js protocol
  const btWorkers = [];
  const bt = new BackTransFrEnClient({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      btWorkers.push(w);
      return w;
    },
  });
  const bl = bt.load();
  btWorkers[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 107.47 },
  });
  await bl;
  const bp1 = bt.backTranslate("Enregistrer les modifications");
  const btReq = btWorkers[0].posted.find((m) => m.type === "translate");
  assert.equal(btReq.text, "Enregistrer les modifications");
  btWorkers[0].emit("message", {
    data: {
      type: "result",
      id: btReq.id,
      translation: "Save changes",
      inTokens: 4,
      outTokens: 3,
      ms: 90,
      nanCount: 0,
    },
  });
  assert.equal((await bp1).translation, "Save changes");

  const bp2 = bt.backTranslate("Annuler");
  bt.dispose("Stage 2 released");
  assert.equal(btWorkers[0].terminated, true);
  assert.ok(btWorkers[0].posted.some((m) => m.type === "dispose"));
  await assert.rejects(bp2, (err) => err?.isDisposed === true);
});

test("wireDropZone (no stopPropagation + capture cleanup) and wirePasteTextOrFile (defaultPrevented guard)", () => {
  const makeTarget = () => {
    const map = new Map();
    return {
      disabled: false,
      value: "",
      files: [],
      classList: {
        set: new Set(),
        add(c) {
          this.set.add(c);
        },
        remove(c) {
          this.set.delete(c);
        },
        contains(c) {
          return this.set.has(c);
        },
      },
      contains() {
        return false;
      },
      addEventListener(ev, fn, cap = false) {
        map.set(`${ev}:${Boolean(cap)}`, fn);
      },
      removeEventListener(ev, fn, cap = false) {
        map.delete(`${ev}:${Boolean(cap)}`);
      },
      emit(ev, payload, cap = false) {
        map.get(`${ev}:${Boolean(cap)}`)?.(payload);
      },
    };
  };

  const zone = makeTarget();
  const input = makeTarget();
  const win = makeTarget();
  const accepted = [];
  const rejected = [];

  const unsub = wireDropZone(zone, input, (files) => accepted.push(files), {
    multiple: true,
    onReject: (m) => rejected.push(m),
    win,
  });

  let prevented = false;
  let stopped = false;
  zone.emit("dragover", {
    preventDefault() {
      prevented = true;
    },
    stopPropagation() {
      stopped = true;
    },
  });
  assert.equal(prevented, true);
  assert.equal(stopped, false);
  assert.equal(zone.classList.contains("is-dragover"), true);

  win.emit("drop", {}, true);
  assert.equal(zone.classList.contains("is-dragover"), false);

  zone.emit("drop", {
    preventDefault() {},
    stopPropagation() {
      stopped = true;
    },
    dataTransfer: {
      files: [
        { name: "a.srt", type: "text/plain" },
        { name: "b.srt", type: "text/plain" },
      ],
    },
  });
  assert.equal(stopped, false);
  assert.equal(accepted.length, 1);
  assert.equal(accepted[0].length, 2);

  zone.emit("drop", {
    preventDefault() {},
    dataTransfer: { files: [{ name: "bad.png", type: "image/png" }] },
  });
  assert.equal(rejected.length, 1);
  unsub();

  const pastedTexts = [];
  const doc = { activeElement: { tagName: "BODY" } };
  const unsubPaste = wirePasteTextOrFile({
    onText: (t) => pastedTexts.push(t),
    win,
    doc,
  });
  win.emit("paste", {
    defaultPrevented: true,
    clipboardData: { files: [], getData: () => "ignored" },
  });
  assert.equal(pastedTexts.length, 0);

  win.emit("paste", {
    defaultPrevented: false,
    preventDefault() {},
    clipboardData: { files: [], getData: () => "Hello world" },
  });
  assert.deepEqual(pastedTexts, ["Hello world"]);
  unsubPaste();
});

test("all 5 routes, worker, client, CSS, and schemas pass static contracts, STAGE_PATTERNS, and pin hygiene", () => {
  const routes = [
    "index.html",
    "basics/index.html",
    "practical/index.html",
    "wild/index.html",
    "multi-model/index.html",
  ];
  const jsFiles = ["worker.js", "opus-en-fr.js", "opus-en-fr-core.mjs"];

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const css = fs.readFileSync(path.join(MODEL_DIR, "opus-en-fr.css"), "utf8");
  assert.equal(
    /#[0-9a-fA-F]{3,8}\b/.test(css),
    false,
    "opus-en-fr.css must not contain raw hex colors",
  );
  assert.equal(
    /--(?:ok|err)\b/.test(css),
    false,
    "opus-en-fr.css must use --good/--bad, not --ok/--err",
  );

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+["']\.\.\/\.\.\/lib\/webai\.js["']/);
  assert.equal(
    /@huggingface\/transformers@/.test(workerSrc),
    false,
    "worker.js must use shared lib/webai.js pin",
  );
  assert.match(workerSrc, /const\s+reqDisposeEpoch\s*=\s*disposeEpoch\s*;/);
  assert.equal((workerSrc.match(/disposeEpoch\s*\+=\s*1/g) || []).length, 1);

  const detectedStages = new Set();

  const jsonFiles = ["_questions.json", "conformance.json"];
  const TJS_VERSION_TOKEN_RE =
    /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  const checkTjsPinHygiene = (content, rel) => {
    TJS_VERSION_TOKEN_RE.lastIndex = 0;
    let m;
    while ((m = TJS_VERSION_TOKEN_RE.exec(content))) {
      assert.equal(
        m[1],
        "3.7.5",
        `${rel} has unauthorized or punctuation-suffixed transformers version token "${m[1]}"`,
      );
    }
  };

  for (const rel of jsonFiles) {
    checkTjsPinHygiene(fs.readFileSync(path.join(MODEL_DIR, rel), "utf8"), rel);
  }

  for (const rel of routes) {
    const htmlPath = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(htmlPath, "utf8");

    assert.match(html, /<main\s+id="content"\s+tabindex="-1">/);
    assert.match(html, /<nav\s+class="crumbs"/);
    assert.match(html, /<nav\s+class="ladder-nav"/);
    assert.match(html, /role="status"/);
    assert.match(html, /createModelLoader\(/);
    assert.equal(html.includes(".innerHTML"), false, `${rel} must not use .innerHTML`);
    assert.equal(/--(?:ok|err)\b/.test(html), false, `${rel} must not use --ok/--err`);
    checkTjsPinHygiene(html, rel);

    if (rel === "basics/index.html") {
      assert.match(html, /\bbeamBusy\b/);
      assert.match(html, /\bablationBusy\b/);
    }

    if (rel === "multi-model/index.html") {
      assert.match(html, /<div\s+data-model-pack><\/div>/);
      assert.match(html, /createModelPack\(/);
      assert.equal((html.match(/group:\s*false/g) || []).length, 2);
      assert.equal((html.match(/label:\s*["']Stage /g) || []).length, 2);
      assert.match(html, /getSnapshot/);
    }

    const showCodeRe = /<details\b([^>]*\bclass="show-code"[^>]*)>([\s\S]*?)<\/details>/g;
    let m;
    while ((m = showCodeRe.exec(html))) {
      assert.match(
        m[2],
        /<summary>[\s\S]+<\/summary>/,
        `${rel} show-code missing explicit <summary>`,
      );
      const srcMatch = m[1].match(/data-src="([^"]+)"/);
      const linesMatch = m[1].match(/data-lines="(\d+)-(\d+)"/);
      assert.ok(srcMatch && linesMatch, `${rel} show-code missing data-src or data-lines`);
      const targetAbs = path.resolve(path.dirname(htmlPath), srcMatch[1]);
      assert.ok(fs.existsSync(targetAbs), `${rel} show-code target missing: ${targetAbs}`);
      const lineCount = fs.readFileSync(targetAbs, "utf8").split("\n").length;
      assert.ok(
        Number(linesMatch[1]) >= 1 && Number(linesMatch[2]) <= lineCount,
        `${rel} show-code data-lines ${linesMatch[1]}-${
          linesMatch[2]
        } out of bounds (${lineCount}) for ${srcMatch[1]}`,
      );
    }

    const scriptScan = blankStringsAndComments(blankNonScript(html));
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const hit = re.exec(scriptScan);
      assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${rel}: ${hit?.[0]}`);
    }
    for (const re of STAGE_PATTERNS) {
      re.lastIndex = 0;
      let sm;
      while ((sm = re.exec(html))) detectedStages.add(sm[1]);
    }
  }

  for (const rel of jsFiles) {
    const src = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.equal(src.includes(".innerHTML"), false, `${rel} must not use .innerHTML`);
    assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(src), false, `${rel} must not contain raw hex colors`);
    checkTjsPinHygiene(src, rel);
    const scan = blankStringsAndComments(src);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const hit = re.exec(scan);
      assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${rel}: ${hit?.[0]}`);
    }
    for (const re of STAGE_PATTERNS) {
      re.lastIndex = 0;
      let sm;
      while ((sm = re.exec(src))) detectedStages.add(sm[1]);
    }
  }

  assert.deepEqual([...detectedStages].sort(), [
    "Xenova/opus-mt-en-fr",
    "Xenova/opus-mt-fr-en",
  ]);

  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.deepEqual(suite.identity, {
    hfId: "Helsinki-NLP/opus-mt-en-fr",
    task: "translation",
    backend: "wasm",
  });

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
  }
});
