// Unit, Maithili VitsTokenizer, WSOLA time-scaling, WAV encoding/stitching, Silero VAD audit,
// RFC 4180 CSV, OWASP formula-escaping, FIFO/dispose/identity worker tests, NON_LITERAL_STAGE_PATTERNS,
// design-token, Show-the-code, and static-contract tests for models/mms-tts-maithili/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeWaveform,
  ARCHITECTURE,
  BASICS_PRESETS,
  COMBINED_PIPELINE_MB,
  computeVadAudit,
  detectMaithiliColumn,
  encodeWavBytes,
  escapeCsvCell,
  formatExportCsv,
  formatExportJson,
  LICENSE,
  MAITHILI_KEYPAD,
  MAITHILI_VOCAB,
  MULTIMODEL_PRESETS,
  ONNX_FILE,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  parseBatchInputs,
  parseRfc4180Csv,
  PRACTICAL_PRESETS,
  SAMPLE_RATE,
  SILERO_DTYPE,
  SILERO_SIZE_MB,
  SILERO_VAD_MODEL,
  stitchPcmClips,
  summarizeSpectrogram,
  TASK,
  timeScaleWsola,
  tokenizeMaithili,
  UPSTREAM_MODEL,
  VITS_EXPORT_CONFIG,
  VOCAB_SIZE,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_PROBES,
} from "../models/mms-tts-maithili/mms-mai-core.mjs";
import { MmsMaiEngine, SileroVadStageClient } from "../models/mms-tts-maithili/mms-mai.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/mms-tts-maithili");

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

test("Maithili VitsTokenizer maps 66 Devanagari symbols, interleaves blanks, and tracks OOV drops", () => {
  assert.equal(Object.keys(MAITHILI_VOCAB).length, VOCAB_SIZE);
  assert.equal(MAITHILI_VOCAB["|"], 0);
  assert.equal(MAITHILI_VOCAB["ँ"], 14);
  assert.equal(MAITHILI_VOCAB["ं"], 46);
  assert.equal(MAITHILI_VOCAB["ः"], 61);
  assert.equal(MAITHILI_VOCAB["्"], 9);
  assert.equal(MAITHILI_VOCAB["—"], 58);

  const tok = tokenizeMaithili("प्रणाम");
  assert.equal(tok.keptChars.length, 6);
  assert.equal(tok.droppedChars.length, 0);
  assert.equal(tok.inputIds.length, 13); // [0, id1, 0, id2, ..., 0]
  assert.equal(tok.inputIds[0], 0);
  assert.equal(tok.inputIds[tok.inputIds.length - 1], 0);

  const mixed = tokenizeMaithili("पटना Junction 2026 — प्रणाम।");
  assert.ok(mixed.keptChars.some((k) => k.char === "—"));
  assert.ok(mixed.droppedChars.some((d) => d.char === "।"));
  assert.ok(mixed.droppedChars.some((d) => d.char === "2"));
  assert.ok(mixed.droppedChars.some((d) => d.char === "j"));

  const allOov = tokenizeMaithili("12345_ABC_!@#।");
  assert.equal(allOov.tokensWithoutBlank.length, 0);
  assert.deepEqual(allOov.inputIds, [0]);
  assert.equal(allOov.retentionRate, 0);
});

test("analyzeWaveform, WSOLA timeScaleWsola, spectrogram summary, WAV encode/stitch, and VAD audit work cleanly", () => {
  const sr = SAMPLE_RATE;
  const len = sr * 1; // 1.0 s @ 16 kHz
  const sine = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    sine[i] = 0.4 * Math.sin((2 * Math.PI * 220 * i) / sr);
  }

  const stats = analyzeWaveform(sine, sr);
  assert.equal(stats.samples, sr);
  assert.equal(stats.nanCount, 0);
  assert.ok(Math.abs(stats.durationS - 1.0) < 1e-6);
  assert.ok(stats.peak > 0.39 && stats.peak <= 0.41);
  assert.ok(stats.rms > 0.27 && stats.rms < 0.29);

  const withNaN = analyzeWaveform([0.5, NaN, -0.5, Infinity], sr);
  assert.equal(withNaN.nanCount, 2);

  const slow = timeScaleWsola(sine, sr, 0.70);
  const fast = timeScaleWsola(sine, sr, 1.35);
  assert.ok(slow.length > sine.length * 1.25);
  assert.ok(fast.length < sine.length * 0.85);
  assert.equal(analyzeWaveform(slow, sr).nanCount, 0);
  assert.equal(analyzeWaveform(fast, sr).nanCount, 0);

  const wav = encodeWavBytes(sine.subarray(0, 100), sr);
  assert.equal(wav.length, 44 + 200);
  assert.equal(String.fromCharCode(wav[0], wav[1], wav[2], wav[3]), "RIFF");
  assert.equal(String.fromCharCode(wav[8], wav[9], wav[10], wav[11]), "WAVE");

  const stitched = stitchPcmClips([sine.subarray(0, 800), sine.subarray(0, 800)], sr, 250);
  assert.equal(stitched.length, 800 + 4000 + 800);

  const specData = new Float32Array(192 * 40).fill(1.5);
  const spec = summarizeSpectrogram(specData, [1, 192, 40], 32, 120);
  assert.equal(spec.bands, 32);
  assert.equal(spec.frames, 40);
  assert.equal(spec.data.length, 32 * 40);

  const audit = computeVadAudit(
    [0.1, 0.8, 0.9, 0.1, 0.1, 0.85],
    [{ start: 0.032, end: 0.096 }, { start: 0.16, end: 0.192 }],
    0.032,
    0.192,
    0.5,
  );
  assert.equal(audit.segmentCount, 2);
  assert.equal(audit.pauses.length, 1);
  assert.equal(audit.leadingSilenceMs, 32);
  assert.equal(audit.maxPauseGapMs, 64);
  assert.equal(audit.nanCount, 0);
});

test("RFC 4180 ragged CSV, Maithili column detection, OWASP formula-safe CSV, 0-row headers, and JSON export", () => {
  const ragged = [
    "id,category,title,maithili_line",
    'R1,Rail,"Platform, ""4""","प्रणाम—गाड़ी पाँच मिनट मे आओत"',
    "R2,Civic,Short",
    'R3,Health,Camp,"आइ पंचायत भवन मे शिविर अछि",extraCol',
  ].join("\r\n");

  const rows = parseRfc4180Csv(ragged);
  assert.equal(rows.length, 4);
  assert.equal(rows[1][2], 'Platform, "4"');
  assert.equal(detectMaithiliColumn(rows[0], rows.slice(1)), 3);

  const batch = parseBatchInputs(ragged, "announcements.csv");
  assert.equal(batch.length, 2); // R2 missing col 3 is skipped cleanly
  assert.equal(batch[0].id, "R1");
  assert.match(batch[0].text, /प्रणाम/);

  const jsonBatch = parseBatchInputs(
    JSON.stringify([{ title: "J1", text: "मैथिली भाषा" }, "हमर गाम"]),
    "lines.json",
  );
  assert.equal(jsonBatch.length, 2);
  assert.throws(() => parseBatchInputs("", "empty.txt"), /empty/i);

  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell("  =SUM(A1)"), "'  =SUM(A1)");
  assert.equal(escapeCsvCell("\t+1"), "'\t+1");
  assert.equal(escapeCsvCell(" -2"), "' -2");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("a, b"), '"a, b"');

  assert.equal(formatExportCsv([], ["id", "title", "duration_s"]), "id,title,duration_s\n");
  assert.match(
    formatExportCsv([{ id: "1", title: " =1+2" }], ["id", "title"]),
    /^id,title\n1,' =1\+2\n$/,
  );

  const exported = JSON.parse(formatExportJson({ durationS: 2.1 }));
  assert.equal(exported.upstreamModel, "facebook/mms-tts-mai");
  assert.equal(exported.onnxRepo, "naklitechie/mms-tts-mai-ONNX");
  assert.equal(exported.task, "text-to-speech");
  assert.equal(exported.license, "cc-by-nc-4.0");
  assert.equal(exported.sampleRate, 16000);
});

test("metadata constants, presets, and keypad match grounded naklitechie/mms-tts-mai-ONNX", () => {
  assert.equal(UPSTREAM_MODEL, "facebook/mms-tts-mai");
  assert.equal(ONNX_REPO, "naklitechie/mms-tts-mai-ONNX");
  assert.equal(ONNX_FILE, "model.onnx");
  assert.equal(SILERO_VAD_MODEL, "onnx-community/silero-vad");
  assert.equal(TASK, "text-to-speech");
  assert.equal(ARCHITECTURE, "VitsModel");
  assert.equal(LICENSE, "cc-by-nc-4.0");
  assert.equal(SAMPLE_RATE, 16000);
  assert.equal(WASM_DTYPE, "fp32");
  assert.equal(WASM_BYTES, 114_308_115);
  assert.equal(WASM_SIZE_MB, 114.31);
  assert.equal(SILERO_DTYPE, "fp32");
  assert.equal(SILERO_SIZE_MB, 2.2);
  assert.equal(COMBINED_PIPELINE_MB, 116.5);
  assert.deepEqual(VITS_EXPORT_CONFIG.onxInputs, ["input_ids", "attention_mask"]);
  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 3);
  assert.equal(PRACTICAL_PRESETS.length, 2);
  assert.equal(WILD_PROBES.length, 6);
  assert.equal(MULTIMODEL_PRESETS.length, 3);
  for (const ch of ["ँ", "ं", "ः", "्", "ै", "ौ"]) {
    assert.ok(MAITHILI_KEYPAD.some((k) => k.char === ch), `Keypad missing ${ch}`);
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

test("MmsMaiEngine and SileroVadStageClient enforce FIFO, coalesced load(), identity guards, error teardown, and err.isDisposed", async () => {
  const mSpawned = [];
  const engine = new MmsMaiEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      mSpawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(mSpawned.length, 1);
  assert.equal(mSpawned[0].posted.filter((m) => m.type === "load").length, 1);

  mSpawned[0].emit("message", { data: { type: "error", id: null, message: "Network 503" } });
  await assert.rejects(l1, /Network 503/);
  await assert.rejects(l2, /Network 503/);
  assert.equal(mSpawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(mSpawned.length, 2);
  mSpawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "fp32", sizeMB: 114.31, sampleRate: 16000 },
  });
  await retry;

  mSpawned[0].emit("error", { message: "stale worker error" });
  assert.equal(engine.ready, true);

  const s1 = engine.speak("प्रणाम");
  const s2 = engine.speak("मैथिली");
  const sentSpeak = mSpawned[1].posted.filter((m) => m.type === "speak");
  assert.equal(sentSpeak.length, 1);

  mSpawned[1].emit("message", {
    data: {
      type: "audio",
      id: sentSpeak[0].id,
      audio: new Float32Array([0.1, -0.1]),
      rate: 16000,
      ms: 42,
      samples: 2,
      durationS: 0.000125,
      nanCount: 0,
    },
  });
  const res1 = await s1;
  assert.equal(res1.ms, 42);

  const s3 = engine.speak("अहाँ");
  engine.dispose("Released");
  await assert.rejects(s2, (err) => err?.isDisposed === true);
  await assert.rejects(s3, (err) => err?.isDisposed === true);
  assert.equal(mSpawned[1].terminated, true);

  const vSpawned = [];
  const vad = new SileroVadStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      vSpawned.push(w);
      return w;
    },
  });
  const vl = vad.load();
  vSpawned[0].emit("message", { data: { type: "ready", device: "wasm (onnxruntime-web)" } });
  await vl;

  const v1 = vad.analyze(new Float32Array(512));
  const v2 = vad.analyze(new Float32Array(512));
  assert.equal(vSpawned[0].posted.filter((m) => m.type === "run").length, 1);
  vad.dispose("Released");
  await assert.rejects(v1, (err) => err?.isDisposed === true);
  await assert.rejects(v2, (err) => err?.isDisposed === true);
});

test("all 5 routes, worker, client, design tokens, Show-the-code, NON_LITERAL_STAGE_PATTERNS, and schemas pass static gates", () => {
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
    /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^\s"'<>`]*)/g;
  const extractedStages = new Set();

  for (const f of allFiles) {
    const rel = path.relative(ROOT, f);
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(
      src,
      /var\(--(?:ok|err)\b/,
      `${rel} must use --good/--bad, never --ok/--err`,
    );
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Invalid runtime pin "${m[0]}" in ${rel}`);
    }
    if (/\.(js|mjs|html)$/.test(f)) {
      const scan = blankStringsAndComments(f.endsWith(".html") ? blankNonScript(src) : src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const hit = re.exec(scan);
        assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${rel}`);
      }
      for (const re of STAGE_PATTERNS) {
        re.lastIndex = 0;
        let m;
        while ((m = re.exec(src))) extractedStages.add(m[1]);
      }
    }
  }

  assert.deepEqual(
    [...extractedStages].sort(),
    ["naklitechie/mms-tts-mai-ONNX", "onnx-community/silero-vad"],
  );

  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "mms-mai.css"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );
  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "mms-mai.js"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );
  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "mms-mai-core.mjs"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.ok(workerSrc.includes('"naklitechie/mms-tts-mai-ONNX"'));
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /const reqDispose = disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  const disposeBody = workerSrc.match(/async function disposeLoaded\(\)\s*\{[\s\S]*?\n\}/)?.[0] ||
    "";
  assert.doesNotMatch(disposeBody, /disposeEpoch\s*\+=/);

  const workerLines = workerSrc.split("\n");
  const sileroLines = fs
    .readFileSync(path.join(ROOT, "models/silero-vad/worker.js"), "utf8")
    .split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "mms-mai-core.mjs"), "utf8").split("\n");

  const routes = [
    {
      rel: "models/mms-tts-maithili/index.html",
      canonical: "https://webai.show/models/mms-tts-maithili/",
    },
    {
      rel: "models/mms-tts-maithili/basics/index.html",
      canonical: "https://webai.show/models/mms-tts-maithili/basics/",
    },
    {
      rel: "models/mms-tts-maithili/practical/index.html",
      canonical: "https://webai.show/models/mms-tts-maithili/practical/",
    },
    {
      rel: "models/mms-tts-maithili/wild/index.html",
      canonical: "https://webai.show/models/mms-tts-maithili/wild/",
    },
    {
      rel: "models/mms-tts-maithili/multi-model/index.html",
      canonical: "https://webai.show/models/mms-tts-maithili/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    const dir = path.dirname(path.join(ROOT, rel));
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main id="content" tabindex="-1">/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /class="crumbs"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"naklitechie\/mms-tts-mai-ONNX"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /mms-mai\.css/);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /hasInputError\s*=\s*false/);
    assert.match(html, /pagehide/);

    const panels = [
      ...html.matchAll(
        /<details[\s\S]*?class="show-code"[\s\S]*?data-src="([^"]+)"[\s\S]*?data-lines="(\d+)-(\d+)"[\s\S]*?>\s*<summary>/g,
      ),
    ];
    assert.ok(
      panels.length >= 2,
      `${rel} must expose >=2 Show-the-code panels with explicit <summary>`,
    );
    for (const m of panels) {
      const target = path.resolve(dir, m[1]);
      const lines = target.includes("silero-vad")
        ? sileroLines
        : target.endsWith("worker.js")
        ? workerLines
        : coreLines;
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?function\s+\w+\(/,
        `${rel} ${m[1]}:${start} must open a function`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${m[1]}:${end} must close with '}'`);
    }
  }

  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.doesNotMatch(overviewHtml, /id="fileInput"[^>]*class="[^"]*sr-only/);

  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /uploadSeq/);
  assert.match(practicalHtml, /readingFile/);
  assert.match(practicalHtml, /hasInputError/);
  assert.match(practicalHtml, /id="cancelBtn"/);
  assert.doesNotMatch(practicalHtml, /id="fileUpload"[^>]*class="[^"]*sr-only/);

  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = multiHtml.indexOf("<div data-model-pack></div>");
  const loadersPos = multiHtml.indexOf('class="stage-cards"');
  assert.ok(
    packPos > 0 && loadersPos > packPos,
    "<div data-model-pack></div> must mount above .stage-cards",
  );
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.equal([...multiHtml.matchAll(/group:\s*false/g)].length, 2);
  assert.match(multiHtml, /label:\s*"MMS-TTS Maithili"/);
  assert.match(multiHtml, /label:\s*"Silero VAD v5"/);
  assert.match(multiHtml, /createModelPack\(/);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/silero-vad"/);
  assert.match(multiHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /loader2\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /loader1\.getSnapshot\?\.\(\)/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  assert.equal(conf.identity.hfId, "facebook/mms-tts-mai");
  assert.equal(conf.identity.task, "text-to-speech");
  assert.equal(conf.identity.backend, "wasm");

  const q = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
  for (const fg of q.followUpGoals || []) {
    assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind));
  }
});
