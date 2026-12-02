// Unit, lifecycle, export-safety, zero-binary provenance, vm.Script-balanced show-code and static
// contract tests for models/gemma-4-e2b-it-qat-mobile-onnx/ (Gemma 4 E2B Instruct QAT Mobile ONNX,
// Transformers.js 4.3.2 worker-local pin, WebGPU) + the reused Silero VAD Stage 1 client.
// Browser-free, network-free, Node 22+ only.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  ABLATION_MODES,
  addNoiseAtSnr,
  AUDIO_CLIPS,
  AUDIO_TOKEN_ID,
  boundedDimensions,
  buildFieldReportPrompt,
  buildMessages,
  CATALOGUE_SIZE_MB,
  classifyUpload,
  COMBINED_PIPELINE_MB,
  computeRms,
  computeTrimSavings,
  countModalityTokens,
  countNonFinite,
  DECODER_BYTES,
  deriveSpeechWindow,
  EMBED_TOKENS_BYTES,
  encodeWavPcm16,
  escapeCsvCell,
  estimateAudioTokens,
  estimateImageSoftTokens,
  extractStructuredJson,
  FAMILY,
  formatCsv,
  formatExportJson,
  formatMarkdownReport,
  HF_REVISION,
  IMAGE_ASSETS,
  IMAGE_TOKEN_ID,
  LICENSE_SPDX,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  padWithRoomTone,
  parseGemma4Response,
  parseWavToMono16k,
  PLATES,
  PRACTICAL_QUEUE,
  REPORT_FIELDS,
  scoreFaithfulness,
  SILERO_VAD_SIZE_MB,
  SLUG,
  SUBGRAPHS,
  TASK,
  tokenBreakdown,
  TOKENIZER_AND_CONFIG_BYTES,
  TOTAL_BYTES,
  validateFieldReport,
  VISION_ENCODER_BYTES,
  AUDIO_ENCODER_BYTES,
  WILD_REGIMES,
} from "../models/gemma-4-e2b-it-qat-mobile-onnx/gemma4-core.mjs";
import { Gemma4Engine, SileroVadStageClient } from "../models/gemma-4-e2b-it-qat-mobile-onnx/gemma4.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/gemma-4-e2b-it-qat-mobile-onnx");
const REL = "models/gemma-4-e2b-it-qat-mobile-onnx";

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

function createFakeWorker() {
  const listeners = new Map();
  return {
    posted: [],
    terminated: false,
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    postMessage(msg, transfer = []) {
      this.posted.push({ msg, transfer });
    },
    terminate() {
      this.terminated = true;
    },
    emit(type, evt) {
      for (const fn of listeners.get(type) || []) fn(evt);
    },
  };
}

test("verified HF Hub identity, exact byte budget, architecture facts and zero-person ledgered media", () => {
  assert.equal(SLUG, "gemma-4-e2b-it-qat-mobile-onnx");
  assert.equal(ONNX_REPO, "onnx-community/gemma-4-E2B-it-qat-mobile-ONNX");
  assert.equal(TASK, "any-to-any");
  assert.equal(FAMILY, "gemma-e2b-it-qat-mobile");
  assert.equal(LICENSE_SPDX, "apache-2.0");
  assert.equal(HF_REVISION, "a7f19b0ab28252b77cea830f52b8290b2479c87d");
  assert.equal(EMBED_TOKENS_BYTES, 5491 + 1296564224);
  assert.equal(DECODER_BYTES, 807184 + 994621440);
  assert.equal(VISION_ENCODER_BYTES, 222019 + 187272896);
  assert.equal(AUDIO_ENCODER_BYTES, 327391 + 91930880);
  assert.equal(TOKENIZER_AND_CONFIG_BYTES, 17336 + 6673 + 209 + 511 + 1689 + 32169626 + 1877);
  assert.equal(TOTAL_BYTES, 2603949446);
  assert.equal(CATALOGUE_SIZE_MB, 2603.9);
  assert.equal(SUBGRAPHS.reduce((a, s) => a + s.bytes, 0), TOTAL_BYTES);
  assert.equal(SILERO_VAD_SIZE_MB, 2.2);
  assert.equal(COMBINED_PIPELINE_MB, 2606.1);
  assert.equal(IMAGE_TOKEN_ID, 258880);
  assert.equal(AUDIO_TOKEN_ID, 258881);

  for (const clip of AUDIO_CLIPS) {
    assert.ok(fs.existsSync(path.resolve(MODEL_DIR, clip.path)), `ledgered clip ${clip.path} exists`);
  }
  for (const a of IMAGE_ASSETS) {
    assert.ok(fs.existsSync(path.join(ROOT, "media/assets", a.file)), `asset ${a.file} exists`);
    assert.doesNotMatch(a.file, /face|crowd|people|person|silhouette|market/i, "zero-person assets only");
  }
  assert.equal(PLATES.length, 6);
  assert.ok(OVERVIEW_PRESETS.some((p) => p.modalities.length === 3), "a trimodal preset exists");
  assert.equal(ABLATION_MODES.length, 5);
  assert.equal(PRACTICAL_QUEUE.length >= 4, true);
  assert.deepEqual([...new Set(WILD_REGIMES.map((w) => w.group))].length, 4);
});

test("Gemma 4 soft-token estimators, token breakdown, message order, reasoning parser, JSON + faithfulness", () => {
  assert.equal(estimateAudioTokens(16000 * 11), 275, "JFK 11.0 s = 275 <|audio|> tokens (Stage 0 measured)");
  assert.equal(estimateAudioTokens(0), 0);
  assert.equal(estimateAudioTokens(16000 * 60), 750, "capped at 750 tokens / 30 s");
  assert.equal(estimateImageSoftTokens(840, 540), 260, "840×540 plate = 260 <|image|> (measured live)");
  assert.equal(estimateImageSoftTokens(96, 62), 260, "small inputs are upscaled to fill the budget (measured live)");
  assert.ok(estimateImageSoftTokens(840, 540, { maxSoftTokens: 70 }) <= 70, "70-token vision budget");
  assert.ok(estimateImageSoftTokens(4000, 3000) <= 280);
  assert.deepEqual(boundedDimensions(1680, 1080, 840), { width: 840, height: 540 });

  const ids = [2, 105, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, AUDIO_TOKEN_ID, 9, 106];
  assert.deepEqual(countModalityTokens(ids), { total: 7, textTokens: 4, imageTokens: 2, audioTokens: 1 });
  const b = tokenBreakdown({ textTokens: 38, imageTokens: 260, audioTokens: 275 });
  assert.equal(b.total, 573);
  assert.ok(Math.abs(b.textPct + b.imagePct + b.audioPct - 100) < 0.11);
  assert.deepEqual(tokenBreakdown({}), { total: 0, textPct: 0, imagePct: 0, audioPct: 0 });

  const omni = buildMessages({ prompt: "Read it", hasImage: true, hasAudio: true });
  assert.deepEqual(omni[0].content.map((c) => c.type), ["audio", "image", "text"], "audio → image → text order");
  assert.equal(buildMessages({ prompt: "Hi" })[0].content, "Hi");

  const streaming = parseGemma4Response("<|channel>thought\nSpeed = 90 / 1.5");
  assert.equal(streaming.thinking, true);
  assert.equal(streaming.answer, "");
  const done = parseGemma4Response("<|channel>thought\nSpeed = 90/1.5 = 60<channel|>The average speed is 60 km/h.<turn|>");
  assert.equal(done.thought, "Speed = 90/1.5 = 60");
  assert.equal(done.answer, "The average speed is 60 km/h.");
  assert.equal(parseGemma4Response("Plain answer<turn|>").answer, "Plain answer");

  const parsed = extractStructuredJson('Here:\n```json\n{"asset_id":"PUMP P-14","reading":"6.2 bar","status":"OVER LIMIT","issues":[],"memo_transcript":"x","recommended_action":"y"}\n```');
  assert.equal(parsed.ok, true);
  assert.equal(validateFieldReport(parsed.data).ok, true);
  assert.deepEqual(validateFieldReport({ asset_id: "x" }).missing.length, REPORT_FIELDS.length - 1);
  assert.equal(extractStructuredJson("no json").ok, false);
  assert.match(buildFieldReportPrompt(), /"memo_transcript"/);

  const occl = WILD_REGIMES.find((w) => w.id === "occluded-chart");
  assert.equal(scoreFaithfulness("The Q4 value is $215k.", occl).score, 0, "hallucinating the redacted value scores 0");
  assert.equal(scoreFaithfulness("The Q4 bar is covered, so it is not visible.", occl).score, 1);
  const contra = WILD_REGIMES.find((w) => w.id === "contradiction");
  const s = scoreFaithfulness("Audio: left. Sign: right. No, they do not agree.", contra);
  assert.equal(s.score, 1);
  assert.equal(s.abstained, true);
  for (const w of WILD_REGIMES) {
    const sc = scoreFaithfulness("", w);
    assert.ok(Number.isFinite(sc.score) && Number.isFinite(sc.recall), `finite score for ${w.id}`);
  }
});

test("audio DSP: WAV round-trip, room-tone padding, SNR noise, Silero window + trim savings", () => {
  const pcm = new Float32Array(16000).map((_, i) => 0.5 * Math.sin((i / 16000) * 2 * Math.PI * 220));
  const wav = encodeWavPcm16(pcm, 16000);
  const back = parseWavToMono16k(wav).pcm;
  assert.equal(back.length, 16000);
  assert.ok(Math.abs(back[400] - pcm[400]) < 1e-3);
  assert.throws(() => parseWavToMono16k(new ArrayBuffer(10)), /RIFF/);

  const padded = padWithRoomTone(pcm, 3, 3.5);
  assert.equal(padded.length, 16000 * 7.5);
  assert.ok(computeRms(padded.subarray(0, 16000 * 3)) < 0.01, "lead-in is near-silent room tone");
  const noisy = addNoiseAtSnr(pcm, 0, 7);
  assert.equal(countNonFinite(noisy), 0);
  assert.deepEqual(Array.from(addNoiseAtSnr(pcm, 0, 7).slice(0, 8)), Array.from(noisy.slice(0, 8)), "deterministic");

  const win = deriveSpeechWindow([{ start: 3.05, end: 4.1 }, { start: 4.3, end: 13.9 }], 17.5, 0.15);
  assert.deepEqual({ s: win.startSec, e: win.endSec, n: win.segmentCount }, { s: 2.9, e: 14.05, n: 2 });
  assert.equal(deriveSpeechWindow([], 5).speechFound, false);
  const sav = computeTrimSavings({ rawSamples: 16000 * 17.5, trimmedSamples: Math.round(16000 * 11.15), rawMeasuredTokens: 438, trimmedMeasuredTokens: 279, rawTtftMs: 3000, trimmedTtftMs: 2100 });
  assert.equal(sav.savedTokens, 159);
  assert.equal(sav.ttftSavedMs, 900);
  assert.ok(sav.savedPct > 30 && sav.savedPct < 40);
});

test("upload classification rejects executables; OWASP formula-safe CSV / Markdown / JSON exports", () => {
  assert.equal(classifyUpload({ name: "bad.exe", type: "application/x-msdownload", size: 10 }).ok, false);
  assert.match(classifyUpload({ name: "bad.exe" }).reason, /Unsupported file "bad\.exe"/);
  assert.equal(classifyUpload({ name: "a.png", type: "image/png", size: 10 }).kind, "image");
  assert.equal(classifyUpload({ name: "a.wav", type: "", size: 10 }).kind, "audio");
  assert.equal(classifyUpload({ name: "big.wav", size: 25 * 1024 * 1024 }).ok, false);

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell(" +SUM(A1)"), "' +SUM(A1)");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');
  assert.equal(formatCsv([{ a: "-1+1", b: "ok" }], ["a", "b"]), "a,b\r\n'-1+1,ok\r\n");
  const md = formatMarkdownReport({ title: "Q", rows: [{ a: "=x|<b>" }], columns: ["a"] });
  assert.match(md, /\| '=x\\\|&lt;b&gt; \|/);
  const json = JSON.parse(formatExportJson({ rows: [] }));
  assert.equal(json.model.onnxRepo, ONNX_REPO);
  assert.equal(json.model.sizeMB, 2603.9);
  assert.equal(json.allProcessingClientSide, true);
});

test("Gemma4Engine + SileroVadStageClient: coalesced load, FIFO, streaming callbacks, stop, transfer, err.isDisposed", async () => {
  const spawned = [];
  const engine = new Gemma4Engine({ workerFactory: () => { const w = createFakeWorker(); spawned.push(w); return w; } });
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "load").length, 1);
  spawned[0].emit("error", { message: "needs-webgpu: no adapter" });
  await assert.rejects(l1, /needs-webgpu/);
  await assert.rejects(l2, /needs-webgpu/);
  assert.equal(spawned[0].terminated, true);

  const retry = engine.load();
  const loadMsg = spawned[1].posted.find((x) => x.msg.type === "load");
  spawned[1].emit("message", { data: { type: "ready", loadId: loadMsg.msg.loadId, device: "webgpu", dtype: "q2f16 / fp16", hasShaderF16: true, adapterInfo: { vendor: "apple", architecture: "metal-3" }, sessions: ["embed_tokens", "decoder_model_merged", "vision_encoder", "audio_encoder"] } });
  const info = await retry;
  assert.equal(info.sizeMB, 2603.9);
  assert.equal(info.sessions.length, 4);
  assert.equal(engine.adapterLabel(), "apple metal-3");

  const prefill = [];
  const toks = [];
  const pcm = new Float32Array(1600);
  const g1 = engine.generate(
    { messages: buildMessages({ prompt: "x", hasImage: true, hasAudio: true }), image: { rgba: new Uint8ClampedArray(16).buffer, width: 2, height: 2 }, audioPcm: pcm },
    { onPrefill: (p) => prefill.push(p), onToken: (t) => toks.push(t) },
  );
  const g2 = engine.generate({ messages: [{ role: "user", content: "queued" }] });
  const gens = () => spawned[1].posted.filter((x) => x.msg.type === "generate");
  assert.equal(gens().length, 1, "strict FIFO: second turn waits");
  assert.equal(gens()[0].transfer.length, 2, "rgba + audio buffers transferred");
  assert.equal(pcm.length, 1600, "caller PCM is copied, not detached");
  const id1 = gens()[0].msg.id;
  spawned[1].emit("message", { data: { type: "prefill", id: id1, tokenCounts: { textTokens: 20, imageTokens: 4, audioTokens: 3, total: 27 } } });
  spawned[1].emit("message", { data: { type: "token", id: id1, chunk: "Hi" } });
  engine.stop(id1);
  assert.ok(spawned[1].posted.some((x) => x.msg.type === "stop" && x.msg.id === id1));
  spawned[1].emit("message", { data: { type: "result", id: id1, decodedRaw: "Hi there", nanCount: 0, tokenCounts: { audioTokens: 3 } } });
  assert.equal((await g1).decodedRaw, "Hi there");
  assert.equal(prefill.length, 1);
  assert.equal(toks.length, 1);
  assert.equal(gens().length, 2, "queued turn dispatched after settle");
  engine.dispose("Released cleanly");
  await assert.rejects(g2, (err) => err?.isDisposed === true);
  assert.ok(spawned[1].posted.some((x) => x.msg.type === "dispose"));
  assert.equal(spawned[1].terminated, true);

  const vw = [];
  const vad = new SileroVadStageClient({ workerFactory: () => { const w = createFakeWorker(); vw.push(w); return w; } });
  const vl = vad.load();
  vw[0].emit("message", { data: { type: "ready", device: "wasm (onnxruntime-web)" } });
  assert.equal((await vl).sizeMB, 2.2);
  const run = vad.run(new Float32Array(16000), { threshold: 0.5 });
  const job = vw[0].posted.find((x) => x.msg.type === "run");
  assert.equal(job.msg.opts.threshold, 0.5);
  vw[0].emit("message", { data: { type: "result", id: job.msg.id, probs: new Float32Array([0.1, 0.9]), segments: [{ start: 0.2, end: 0.8 }], ms: 12, speechRatio: 0.5, frameSec: 0.032 } });
  const vr = await run;
  assert.equal(vr.segments.length, 1);
  vad.dispose("done");
  assert.equal(vw[0].posted.some((x) => x.msg.type === "dispose"), false, "silero worker has no dispose handler — terminate only");
  assert.equal(vw[0].terminated, true);
});

test("all 5 routes + worker + css: zero binaries, safe DOM, 4.3.2 worker-only pin, vm.Script show-code, >=44px, schemas", () => {
  const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]));
  const files = walk(MODEL_DIR);
  assert.deepEqual(files.filter((f) => /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i.test(f)), [], "zero committed raster/audio");

  for (const f of files) {
    if (!/\.(js|mjs|html|json|css)$/.test(f)) continue;
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    assert.doesNotMatch(src, /@huggingface\/transformers@[0-9]+\.[0-9]+\.[0-9]+[.,;:!?)]/, `${rel}: no punctuation after @version`);
    const pins = [...src.matchAll(/@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g)];
    if (rel === `${REL}/worker.js`) {
      assert.equal(pins.length, 1, "worker.js has exactly one pin");
      assert.equal(pins[0][1], "4.3.2");
    } else {
      assert.equal(pins.length, 0, `${rel} must not pin transformers.js`);
    }
    assert.doesNotMatch(src, /\b999px\b|\b9999px\b/, `${rel}: no pill soup`);
    assert.doesNotMatch(src, /--(?:ok|err)\b/, `${rel}: no --ok/--err`);
    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel}: zero raw hex`);
      assert.doesNotMatch(src, /\bdashed\b/, `${rel}: zero dashed borders`);
      assert.match(src, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
      assert.match(src, /min-block-size:\s*44px/);
      assert.match(src, /min-inline-size:\s*44px/);
      continue;
    }
    if (!/\.(js|mjs|html)$/.test(f)) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel}: no .innerHTML`);
    assert.doesNotMatch(src, /(?:color|background|fillStyle|strokeStyle)\s*[:=]\s*["']#[0-9a-fA-F]{3,8}["']/, `${rel}: zero raw hex paint`);
    const scan = blankStringsAndComments(f.endsWith(".html") ? blankNonScript(src) : src);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(scan);
      assert.equal(m, null, `${rel} matched NON_LITERAL_STAGE_PATTERNS: ${m?.[0]}`);
    }
  }

  const worker = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(worker, /https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@4\.3\.2"/);
  assert.match(worker, /Gemma4Processor\.from_pretrained\("onnx-community\/gemma-4-E2B-it-qat-mobile-ONNX"/);
  assert.match(worker, /Gemma4ForConditionalGeneration\.from_pretrained\("onnx-community\/gemma-4-E2B-it-qat-mobile-ONNX"/);
  assert.equal(/AutoProcessor/.test(blankStringsAndComments(worker)), false, "AutoProcessor returns a tokenizer-less base class for this repo");
  assert.match(worker, /device: "webgpu"/);
  assert.match(worker, /progress_total/, "documents why the aggregate event is dropped");
  assert.match(worker, /FILE_EVENTS = new Set\(\["initiate", "download", "progress", "done"\]\)/);
  assert.match(worker, /enable_thinking/);
  assert.match(worker, /let opQueue = Promise\.resolve\(\)/);
  assert.match(worker, /const reqDisposeEpoch = disposeEpoch/);
  assert.equal((worker.match(/disposeEpoch \+= 1/g) || []).length, 1);

  const webai = fs.readFileSync(path.join(ROOT, "lib/webai.js"), "utf8");
  assert.match(webai, /3\.7\.5/, "shared pin untouched");

  const routes = ["", "basics/", "practical/", "wild/", "multi-model/"];
  for (const r of routes) {
    const rel = `${REL}/${r}index.html`;
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="https://webai.show/models/gemma-4-e2b-it-qat-mobile-onnx/${r}"`), `${rel} canonical`);
    assert.match(html, /<main[\s>]/);
    assert.match(html, /class="crumbs"/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /class="g4-notice"/, `${rel} WebGPU notice`);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"onnx-community\/gemma-4-E2B-it-qat-mobile-ONNX"/, `${rel} literal modelId`);
    assert.match(html, /requiresWebGPU:\s*true/);
    assert.match(html, /gemma4\.css/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /role="status"/);
    assert.match(html, /classList\.toggle\("err"/, `${rel} .status.err`);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /hydrateShowCode\(\)/);
    const panels = [...html.matchAll(/<details class="show-code"[^>]+data-src="([^"]+)"[^>]+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(panels.length >= 1, `${rel} show-code panel`);
    for (const [, src, a, b] of panels) {
      const target = path.resolve(path.dirname(path.join(ROOT, rel)), src);
      assert.ok(fs.existsSync(target), `${rel} data-src ${src}`);
      const lines = fs.readFileSync(target, "utf8").split("\n");
      const start = Number(a);
      const end = Number(b);
      assert.ok(start >= 1 && end <= lines.length && start < end, `${rel} bounds ${src}:${a}-${b}`);
      const snippet = lines.slice(start - 1, end).join("\n").replace(/^\s*export\s+/, "");
      assert.doesNotThrow(() => new vm.Script(snippet), `${rel} show-code ${src}:${a}-${b} parses`);
    }
    const scripts = [...html.matchAll(/<script type="module">([\s\S]*?)<\/script>/g)];
    assert.ok(scripts.length >= 1, `${rel} has a module script`);
  }

  const overview = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(overview, /createMicRecorder\(/);
  assert.match(overview, /renderTokenBar\(/);
  assert.match(overview, /&lt;\|channel&gt;thought/);

  const multi = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(multi, /<div data-model-pack><\/div>/);
  assert.match(multi, /<div class="stage-cards">/);
  assert.match(multi, /tuckIndividual:\s*true/);
  assert.equal((multi.match(/group:\s*false/g) || []).length, 2);
  assert.match(multi, /label:\s*"Stage 1 · Silero VAD"/);
  assert.match(multi, /label:\s*"Stage 2 · Gemma 4 E2B"/);
  assert.match(multi, /modelId:\s*"onnx-community\/silero-vad"/);
  assert.match(multi, /s1ReleasedAt = -Infinity/);
  assert.match(multi, /s2ReleasedAt = -Infinity/);
  assert.match(multi, /sibSnap\.state !== "released"/);
  assert.match(multi, /SileroVadStageClient/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  assert.deepEqual(conf.identity, { hfId: ONNX_REPO, task: "any-to-any", backend: "webgpu" });
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(critique.guidanceConsulted.length >= 4);

  const report = JSON.parse(fs.readFileSync(path.join(ROOT, "reports/m2-gemma-4-e2b-it-qat-mobile-onnx.json"), "utf8"));
  const e = report.modelsJsonEntry;
  assert.equal(e.slug, SLUG);
  assert.equal(e.hfId, ONNX_REPO);
  assert.equal(e.family, FAMILY);
  assert.equal(e.task, "any-to-any");
  assert.equal(e.license, "apache-2.0");
  assert.equal(e.sizeMB, 2603.9);
  assert.equal(e.status, "built");
  assert.ok(e.support && e.support.desktop && e.support.mobile);
});
