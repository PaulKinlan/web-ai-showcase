// Unit, Akan 30-symbol VitsTokenizer & OOV inspection, WAV/WSOLA/VAD audit math,
// ragged-safe RFC 4180 CSV & OWASP formula-safe exports, worker FIFO/lifecycle,
// drop/paste wiring, STAGE_PATTERNS, and static-contract tests for models/mms-tts-akan/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ADD_BLANK,
  AKAN_QUICK_PILLS,
  AKAN_VOCAB,
  analyzeAkanText,
  BAKED_NOISE_SCALE,
  BAKED_NOISE_SCALE_DURATION,
  BAKED_SPEAKING_RATE,
  BASICS_PRESETS,
  COMBINED_MULTI_MB,
  computeAudioMetrics,
  CONFIG_AND_VOCAB_BYTES,
  DEVICE,
  DTYPE,
  encodeWavBytes,
  escapeCsvCell,
  formatBatchCsv,
  formatBatchJson,
  formatOverviewJson,
  formatVadAuditCsv,
  formatVadAuditJson,
  IS_UROMAN,
  LICENSE_NAME,
  MODEL_BYTES,
  MODEL_FP32_BYTES,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  MULTIMODAL_PRESETS,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  parseBatchText,
  parseCsv,
  PRACTICAL_CSV_SAMPLE,
  PRACTICAL_JSON_SAMPLE,
  PRACTICAL_TXT_SAMPLE,
  RUNTIME,
  SAMPLING_RATE,
  SLUG,
  STAGE2_BYTES,
  STAGE2_LICENSE,
  STAGE2_ONNX_REPO,
  STAGE2_SIZE_MB,
  STAGE2_TASK,
  STAGE2_UPSTREAM_MODEL,
  stitchWavClips,
  stripAkanDiacritics,
  summarizeVadAudit,
  TASK,
  timeScaleWsola,
  tokenizeAkan,
  UPSTREAM_MODEL,
  WILD_PROBES,
} from "../models/mms-tts-akan/mms-tts-akan-core.mjs";
import {
  MmsAkanEngine,
  SileroVadStageClient,
  wireDropZone,
  wirePasteTextOrFile,
} from "../models/mms-tts-akan/mms-tts-akan.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/mms-tts-akan");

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
  assert.equal(SLUG, "mms-tts-akan");
  assert.equal(UPSTREAM_MODEL, "facebook/mms-tts-aka");
  assert.equal(ONNX_REPO, "onnx-community/mms-tts-aka-ONNX");
  assert.equal(TASK, "text-to-speech");
  assert.equal(DTYPE, "q4");
  assert.equal(DEVICE, "wasm");
  assert.equal(RUNTIME, "transformers.js");
  assert.equal(LICENSE_NAME, "CC-BY-NC-4.0");

  assert.equal(MODEL_BYTES, 111298078);
  assert.equal(CONFIG_AND_VOCAB_BYTES, 2702);
  assert.equal(MODEL_TOTAL_BYTES, 111300780);
  assert.equal(MODEL_SIZE_MB, 111.3);
  assert.equal(MODEL_FP32_BYTES, 114280467);
  assert.equal(SAMPLING_RATE, 16000);
  assert.equal(MODEL_VOCAB_SIZE, 30);
  assert.equal(Object.keys(AKAN_VOCAB).length, 30);
  assert.equal(IS_UROMAN, false);
  assert.equal(ADD_BLANK, true);
  assert.equal(BAKED_SPEAKING_RATE, 1.0);
  assert.equal(BAKED_NOISE_SCALE, 0.667);
  assert.equal(BAKED_NOISE_SCALE_DURATION, 0.8);

  assert.equal(STAGE2_UPSTREAM_MODEL, "snakers4/silero-vad");
  assert.equal(STAGE2_ONNX_REPO, "onnx-community/silero-vad");
  assert.equal(STAGE2_TASK, "voice-activity-detection");
  assert.equal(STAGE2_BYTES, 2243022);
  assert.equal(STAGE2_SIZE_MB, 2.24);
  assert.equal(STAGE2_LICENSE, "MIT");
  assert.equal(COMBINED_MULTI_MB, 113.54);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(WILD_PROBES.length, 6);
  assert.equal(MULTIMODAL_PRESETS.length, 5);
  assert.equal(AKAN_QUICK_PILLS.length, 6);
});

test("Akan 30-symbol VitsTokenizer, OOV drops, diacritic strip, WAV/WSOLA DSP, and VAD audit math", () => {
  const tok = tokenizeAkan("Akwaaba! Wo ho te sɛn?");
  // '!' and '?' are dropped; 20 kept chars -> 2*20+1 = 41 input IDs
  assert.equal(tok.keptCount, 20);
  assert.equal(tok.droppedCount, 2);
  assert.equal(tok.tokenCount, 41);
  assert.equal(tok.inputIds[0], 0);
  assert.equal(tok.inputIds[tok.inputIds.length - 1], 0);
  assert.ok(tok.kept.some((k) => k.ch === "ɛ" && k.id === 14));

  // Verify uppercase Akan letters normalize properly and '2'/'3' exist while '4'/'5'/'0'/'6' drop
  const numTok = tokenizeAkan("Nnipa 450 ne 23!");
  assert.ok(numTok.kept.some((k) => k.ch === "2" && k.id === 23));
  assert.ok(numTok.kept.some((k) => k.ch === "3" && k.id === 7));
  assert.equal(numTok.dropped.filter((d) => /[450!]/.test(d.ch)).length, 4);

  assert.equal(stripAkanDiacritics("Ɛyɛ ɔdɔ ne á!"), "Eye odo ne a!");
  const info = analyzeAkanText("Ɛyɛ ɔdɔ");
  assert.equal(info.openECount, 2);
  assert.equal(info.openOCount, 2);
  assert.equal(info.wordCount, 2);
  assert.match(info.scriptHint, /Akan/);

  // Audio metrics + real NaN detection
  const tone = new Float32Array(16000);
  for (let i = 0; i < tone.length; i++) {
    tone[i] = 0.5 * Math.sin((2 * Math.PI * 220 * i) / 16000);
  }
  const m = computeAudioMetrics(tone, 16000, 500);
  assert.equal(m.durationS, 1);
  assert.equal(m.nanCount, 0);
  assert.equal(m.rtf, 0.5);
  assert.ok(m.rms > 0.34 && m.rms < 0.36);
  assert.ok(m.zcrHz > 430 && m.zcrHz < 450);

  const badPcm = new Float32Array([0.1, Number.NaN, -0.2, Number.POSITIVE_INFINITY]);
  const badMetrics = computeAudioMetrics(badPcm, 16000, 100);
  assert.equal(badMetrics.nanCount, 2);
  assert.equal(badMetrics.validSamples, 2);
  assert.equal(badMetrics.finiteSamples, 2);

  // WAV encoding & clip stitching
  const wav = encodeWavBytes(tone, 16000);
  assert.equal(wav.length, 44 + 16000 * 2);
  assert.equal(String.fromCharCode(...wav.slice(0, 4)), "RIFF");
  assert.equal(String.fromCharCode(...wav.slice(8, 12)), "WAVE");

  const stitched = stitchWavClips([new Float32Array(8000), new Float32Array(8000)], {
    pauseMs: 250,
    rate: 16000,
  });
  assert.equal(stitched.length, 8000 + 4000 + 8000);

  // WSOLA time-scaling (0.70x stretches duration, 1.35x compresses duration)
  const slow = timeScaleWsola(tone, 0.7, 16000);
  const fast = timeScaleWsola(tone, 1.35, 16000);
  assert.ok(slow.length > tone.length * 1.25);
  assert.ok(fast.length < tone.length * 0.85);

  // Silero VAD Stage 2 summary math
  const probs = new Float32Array([0.9, 0.85, 0.92, 0.1, 0.88, 0.91, 0.05, 0.86]);
  const audit = summarizeVadAudit(
    { durationS: 1.0, nanCount: 0 },
    { probs, frameSec: 0.032, durationS: 1.0, segments: [{ start: 0.0, end: 0.8 }] },
    { threshold: 0.5 },
  );
  assert.equal(audit.speechFrames, 6);
  assert.equal(audit.speechRatioPct, 75);
  assert.equal(audit.silenceRatioPct, 25);
  assert.equal(audit.segmentCount, 1);
  assert.equal(audit.verdictTier, "good");
});

test("ragged-safe RFC 4180 CSV (Akan-col auto-detect), OWASP formula defense, and upstreamModel JSON exports", () => {
  const ragged = parseCsv(
    'id,channel,akan_prompt\nIVR-1,ivr,"Akwaaba! Mia baako."\nIVR-2,health\nIVR-3,radio,"Osuo bɛtɔ nnɛ.",extra_col',
  );
  assert.equal(ragged.headers.length, 4);
  assert.equal(ragged.defaultTextCol, "akan_prompt");
  assert.equal(ragged.rows[1].akan_prompt, "");
  assert.equal(ragged.rows[2].col_4, "extra_col");

  const sampleCsv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(sampleCsv.defaultTextCol, "twi_script");
  assert.equal(sampleCsv.rows.length, 5);

  assert.equal(parseBatchText(PRACTICAL_TXT_SAMPLE).length, 5);
  assert.equal(parseBatchText(PRACTICAL_JSON_SAMPLE).length, 3);

  // OWASP formula defense
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("  +1"), "'  +1");
  assert.equal(escapeCsvCell("\n-1"), '"\'\n-1"');
  assert.equal(escapeCsvCell('@SUM("a")'), '"\'@SUM(""a"")"');
  assert.equal(escapeCsvCell("\t=x"), "'\t=x");
  assert.equal(escapeCsvCell("\r=x"), '"\'\r=x"');

  // Explicit 0-row headers
  assert.equal(
    formatBatchCsv("csv", [], ["prompt_id", "twi_script"]),
    "prompt_id,twi_script,token_count,kept_chars,dropped_oov,duration_s,rms,zcr_hz,gen_ms,nan_count\r\n",
  );
  assert.equal(
    formatBatchCsv("txt", []),
    "file_name,item_index,label,akan_text,token_count,kept_chars,dropped_oov,duration_s,rms,zcr_hz,gen_ms,nan_count\r\n",
  );
  assert.equal(
    formatVadAuditCsv([]),
    "probe_id,akan_text,duration_s,speech_ratio_pct,silence_ratio_pct,speech_segments,mean_vad_prob,peak_vad_prob,verdict,stage1_ms,stage2_ms,nan_count\r\n",
  );

  // JSON exports use upstreamModel:, never bare model:
  const ov = JSON.parse(formatOverviewJson({ text: "Akwaaba!", speakingRate: 1.0 }));
  assert.equal(ov.upstreamModel, UPSTREAM_MODEL);
  assert.equal("model" in ov, false);

  const bt = JSON.parse(formatBatchJson({ mode: "txt", items: [], stats: {} }));
  assert.equal(bt.upstreamModel, UPSTREAM_MODEL);
  assert.equal("model" in bt, false);

  const vad = JSON.parse(formatVadAuditJson({ probeId: "VAD-01", sourceText: "Akwaaba!" }));
  assert.equal(vad.stage1Synthesis.upstreamModel, UPSTREAM_MODEL);
  assert.equal(vad.stage2Vad.upstreamModel, STAGE2_UPSTREAM_MODEL);
});

test("MmsAkanEngine & SileroVadStageClient enforce coalesced load, FIFO, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new MmsAkanEngine({ workerFactory: (url) => new FakeWorker(url) });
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
  workers[1].emit("message", { data: { type: "ready", loadId: 2, device: "wasm" } });
  await l3;
  assert.equal(engine.ready, true);

  const p1 = engine.speak({ text: "Akwaaba!" });
  const p2 = engine.speak({ text: "Maakye!" });
  assert.equal(workers[1].posted.filter((m) => m.type === "speak").length, 1);
  const firstId = workers[1].posted.find((m) => m.type === "speak").id;
  workers[1].emit("message", {
    data: {
      type: "result",
      mode: "speak",
      id: firstId,
      audio: new Float32Array(1600),
      rate: 16000,
      metrics: { durationS: 0.1, nanCount: 0 },
    },
  });
  assert.equal((await p1).audio.length, 1600);

  engine.dispose("user release");
  assert.equal(workers[1].terminated, true);
  assert.ok(workers[1].posted.some((m) => m.type === "dispose"));
  await assert.rejects(p2, (err) => err?.isDisposed === true);

  // Stage 2 SileroVadStageClient points at ../silero-vad/worker.js and terminates cleanly
  const s2Workers = [];
  const s2 = new SileroVadStageClient({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      s2Workers.push(w);
      return w;
    },
  });
  const sl = s2.load();
  assert.match(String(s2Workers[0].url), /silero-vad\/worker\.js$/);
  s2Workers[0].emit("message", { data: { type: "ready", device: "wasm (onnxruntime-web)" } });
  await sl;
  const sp = s2.analyzeClip(new Float32Array(1024));
  s2.dispose("Stage 2 released");
  assert.equal(s2Workers[0].terminated, true);
  await assert.rejects(sp, (err) => err?.isDisposed === true);
});

test("wireDropZone (single/multi, no stopPropagation, capture cleanup) and wirePasteTextOrFile", () => {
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
        { name: "a.txt", type: "text/plain" },
        { name: "b.csv", type: "text/csv" },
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
    clipboardData: { files: [], getData: () => "Akwaaba Ghana!" },
  });
  assert.deepEqual(pastedTexts, ["Akwaaba Ghana!"]);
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
  const jsFiles = ["worker.js", "mms-tts-akan.js", "mms-tts-akan-core.mjs"];

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const css = fs.readFileSync(path.join(MODEL_DIR, "mms-tts-akan.css"), "utf8");
  assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(css), false, "mms-tts-akan.css must not contain raw hex");
  assert.equal(/--(?:ok|err)\b/.test(css), false, "mms-tts-akan.css must use --good/--bad");

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+["']\.\.\/\.\.\/lib\/webai\.js["']/);
  assert.equal(/@huggingface\/transformers@/.test(workerSrc), false);
  assert.match(workerSrc, /const\s+reqDisposeEpoch\s*=\s*disposeEpoch\s*;/);
  assert.equal((workerSrc.match(/disposeEpoch\s*\+=\s*1/g) || []).length, 1);

  const detectedStages = new Set();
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

  for (const rel of ["_questions.json", "conformance.json"]) {
    checkTjsPinHygiene(fs.readFileSync(path.join(MODEL_DIR, rel), "utf8"), rel);
  }

  for (const rel of routes) {
    const htmlPath = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(htmlPath, "utf8");

    assert.match(html, /<main>/);
    assert.match(html, /<nav\s+class="crumbs"/);
    assert.match(html, /<nav\s+class="ladder-nav"/);
    assert.match(html, /role="status"/);
    assert.match(html, /createModelLoader\(/);
    assert.equal(html.includes(".innerHTML"), false, `${rel} must not use .innerHTML`);
    assert.equal(/--(?:ok|err)\b/.test(html), false, `${rel} must not use --ok/--err`);
    checkTjsPinHygiene(html, rel);

    if (rel === "basics/index.html") {
      assert.match(html, /\bstochBusy\b/);
      assert.match(html, /\brateBusy\b/);
    }

    if (rel === "multi-model/index.html") {
      assert.match(html, /<div\s+data-model-pack><\/div>/);
      assert.match(html, /createModelPack\(/);
      assert.equal((html.match(/group:\s*false/g) || []).length, 2);
      assert.equal((html.match(/label:\s*["']Stage /g) || []).length, 2);
      assert.match(html, /s1ReleasedAt\s*=\s*-Infinity/);
      assert.match(html, /s2ReleasedAt\s*=\s*-Infinity/);
      assert.match(html, /getSnapshot\?\.\(\)/);
    }

    const showCodeRe = /<details\b([^>]*\bclass="show-code"[^>]*)>([\s\S]*?)<\/details>/g;
    let m;
    while ((m = showCodeRe.exec(html))) {
      assert.match(m[2], /<summary>[\s\S]+<\/summary>/, `${rel} show-code missing <summary>`);
      const srcMatch = m[1].match(/data-src="([^"]+)"/);
      const linesMatch = m[1].match(/data-lines="(\d+)-(\d+)"/);
      assert.ok(srcMatch && linesMatch, `${rel} show-code missing data-src or data-lines`);
      const targetAbs = path.resolve(path.dirname(htmlPath), srcMatch[1]);
      assert.ok(fs.existsSync(targetAbs), `${rel} show-code target missing: ${targetAbs}`);
      const lines = fs.readFileSync(targetAbs, "utf8").split("\n");
      const start = Number(linesMatch[1]);
      const end = Number(linesMatch[2]);
      assert.ok(
        start >= 1 && end <= lines.length && start < end,
        `${rel} show-code data-lines ${start}-${end} out of bounds (${lines.length})`,
      );
      assert.match(
        lines[start - 1],
        /(?:function |class )/,
        `${rel} show-code start line ${start} in ${srcMatch[1]} must start a function or class`,
      );
      assert.equal(
        lines[end - 1].trim(),
        "}",
        `${rel} show-code end line ${end} in ${srcMatch[1]} must end with '}'`,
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
    assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(src), false, `${rel} must not contain raw hex`);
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
    "onnx-community/mms-tts-aka-ONNX",
    "onnx-community/silero-vad",
  ]);

  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.deepEqual(suite.identity, {
    hfId: "facebook/mms-tts-aka",
    task: "text-to-speech",
    backend: "wasm",
  });

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
  }
});

test("worker loadVocabSafe uses CacheStorage hit, caches network fetch, and falls back to AKAN_VOCAB offline", async () => {
  const prevSelf = globalThis.self;
  const prevCaches = globalThis.caches;
  const prevFetch = globalThis.fetch;

  globalThis.self = { addEventListener() {}, postMessage() {} };
  try {
    const { loadVocabSafe } = await import("../models/mms-tts-akan/worker.js");

    // 1) CacheStorage hit avoids network fetch completely.
    let fetchCalls = 0;
    const cachedObj = { a: 0, ɛ: 14 };
    globalThis.caches = {
      async match() {
        return {
          ok: true,
          async json() {
            return cachedObj;
          },
        };
      },
      async open() {
        throw new Error("should not open cache on hit");
      },
    };
    globalThis.fetch = async () => {
      fetchCalls += 1;
      throw new Error("should not fetch on cache hit");
    };
    assert.deepEqual(await loadVocabSafe(), cachedObj);
    assert.equal(fetchCalls, 0);

    // 2) Cache miss -> network ok -> stores in transformers-cache.
    const stored = [];
    const netObj = { a: 0, ɔ: 20 };
    globalThis.caches = {
      async match() {
        return undefined;
      },
      async open(name) {
        return {
          async put(url, resp) {
            stored.push({ name, url, data: await resp.json() });
          },
        };
      },
    };
    globalThis.fetch = async () => ({
      ok: true,
      clone() {
        return {
          async json() {
            return netObj;
          },
        };
      },
      async json() {
        return netObj;
      },
    });
    assert.deepEqual(await loadVocabSafe(), netObj);
    assert.equal(stored.length, 1);
    assert.equal(stored[0].name, "transformers-cache");

    // 3) Offline / network failure -> falls back cleanly to bundled AKAN_VOCAB (30 symbols).
    globalThis.caches = {
      async match() {
        return undefined;
      },
    };
    globalThis.fetch = async () => {
      throw new TypeError("Failed to fetch (offline)");
    };
    const fallback = await loadVocabSafe();
    assert.deepEqual(fallback, AKAN_VOCAB);
    assert.equal(Object.keys(fallback).length, 30);
  } finally {
    if (prevSelf === undefined) delete globalThis.self;
    else globalThis.self = prevSelf;
    if (prevCaches === undefined) delete globalThis.caches;
    else globalThis.caches = prevCaches;
    if (prevFetch === undefined) delete globalThis.fetch;
    else globalThis.fetch = prevFetch;
  }
});
