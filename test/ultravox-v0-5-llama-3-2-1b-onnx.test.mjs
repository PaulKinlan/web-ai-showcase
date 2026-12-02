// Node 22 unit, worker-client lifecycle, export-safety, static-hygiene, NON_LITERAL_STAGE_PATTERNS,
// vm.Script-balanced show-code and conformance/critique tests for models/ultravox-v0-5-llama-3-2-1b-onnx/.

import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import * as core from "../models/ultravox-v0-5-llama-3-2-1b-onnx/ultravox-core.mjs";
import { SileroVadStageClient, UltravoxEngine } from "../models/ultravox-v0-5-llama-3-2-1b-onnx/ultravox.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));
const MODEL_DIR = join(REPO_ROOT, "models", "ultravox-v0-5-llama-3-2-1b-onnx");
const ROUTE_FILES = ["index.html", "basics/index.html", "practical/index.html", "wild/index.html", "multi-model/index.html"];
const CODE_FILES = [...ROUTE_FILES, "worker.js", "ultravox.js", "ultravox-core.mjs"];

function createMockWorker() {
  const listeners = { message: [], error: [], messageerror: [] };
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      listeners[type]?.push(fn);
    },
    postMessage(msg, transfer = []) {
      posted.push({ msg, transfer });
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of [...(listeners[type] || [])]) fn(type === "message" ? { data: payload } : payload);
    },
  };
}

function tone(sec, freq = 220, amp = 0.4) {
  const n = Math.round(sec * 16000);
  return Float32Array.from({ length: n }, (_, i) => amp * Math.sin((2 * Math.PI * freq * i) / 16000));
}

describe("ultravox core: verified metadata, byte budgets and token math", () => {
  it("matches the live HF repo, config.json and processor_config.json", () => {
    assert.equal(core.HF_MODEL_ID, "onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX");
    assert.equal(core.BASE_MODEL_ID, "fixie-ai/ultravox-v0_5-llama-3_2-1b");
    assert.equal(core.REVISION_SHA, "1ccaedd19b01bc50b5257800ea8b90f53a5cbffa");
    assert.equal(core.SLUG, "ultravox-v0-5-llama-3-2-1b-onnx");
    assert.equal(core.TASK, "audio-text-to-text");
    assert.equal(core.MODALITY, "audio");
    assert.equal(core.FAMILY, "ultravox-v0-llama-3");
    assert.equal(core.LICENSE, "mit");
    assert.equal(core.TRANSFORMERS_VERSION, "4.3.2");
    assert.equal(core.ENCODER_DS_FACTOR, 320);
    assert.equal(core.STACK_FACTOR, 8);
    assert.equal(core.MEL_N_MELS, 128);
    assert.equal(core.LLM_HIDDEN, 2048);
    assert.equal(core.LLM_LAYERS, 16);
    assert.equal(core.WHISPER_ENCODER_LAYERS, 32);
    assert.equal(core.AUDIO_PLACEHOLDER, "<|audio|>");
  });

  it("sums the exact q4f16 (1,382.7 MB) and q4 fallback (1,534.8 MB) decimal budgets", () => {
    assert.equal(core.EMBED_Q8_BYTES, 262_668_831);
    assert.equal(core.AUDIO_Q4F16_BYTES, 396_107_099);
    assert.equal(core.DECODER_Q4F16_BYTES, 712_325_701);
    assert.equal(core.TOKENIZER_CONFIG_BYTES, 2760 + 340 + 190 + 11_574_770 + 54_761);
    assert.equal(core.TOTAL_BYTES_Q4F16, 1_382_734_452);
    assert.equal(core.SIZE_MB_Q4F16, 1382.7);
    assert.equal(core.SIZE_MB_Q4, 1534.8);
    assert.equal(core.SILERO_SIZE_MB, 2.2);
    assert.equal(core.PACK_SIZE_MB, 1384.9);
    assert.equal(core.CATALOG_DTYPE, "q8/q4f16/q4f16");
  });

  it("selects split EPs and explicit per-module dtypes for f16 and non-f16 adapters", () => {
    assert.deepEqual({ ...core.DEVICE_SPLIT }, { audio_encoder: "wasm", embed_tokens: "webgpu", decoder_model_merged: "webgpu" });
    const f16 = core.selectDtypeSplit(true);
    assert.deepEqual(f16.dtype, { embed_tokens: "q8", audio_encoder: "q4f16", decoder_model_merged: "q4f16" });
    assert.equal(f16.summary, "q8/q4f16/q4f16");
    assert.equal(f16.sizeMB, 1382.7);
    assert.ok(f16.files.includes("onnx/embed_tokens_quantized.onnx"));
    assert.ok(f16.files.includes("onnx/audio_encoder_q4f16.onnx"));
    assert.ok(f16.files.includes("onnx/decoder_model_merged_q4f16.onnx"));
    const q4 = core.selectDtypeSplit(false);
    assert.equal(q4.summary, "q8/q4/q4");
    assert.equal(q4.sizeMB, 1534.8);
  });

  it("mirrors UltravoxProcessor token projection (11 s JFK → 70, 4.905 s Libri → 32)", () => {
    assert.equal(core.estimateUltravoxAudioTokens(176000).audioTokens, 70);
    assert.equal(core.estimateUltravoxAudioTokens(176000).melFrames, 1100);
    assert.equal(core.estimateUltravoxAudioTokens(78480).audioTokens, 32);
    assert.equal(core.estimateUltravoxAudioTokens(0).audioTokens, 0);
  });

  it("references only existing ledgered WAV fixtures (zero new audio binaries)", () => {
    for (const clip of Object.values(core.LEDGERED_CLIPS)) {
      const abs = join(MODEL_DIR, clip.path);
      assert.ok(existsSync(abs), `${clip.path} must exist`);
      const ledger = readFileSync(join(REPO_ROOT, "audio-provenance", "ledger.json"), "utf8");
      assert.ok(ledger.includes(clip.path.replace(/^\.\.\//, "models/")), `${clip.path} must be in the audio ledger`);
    }
    const files = [];
    const walk = (d) => {
      for (const f of readdirSync(d)) {
        const p = join(d, f);
        if (statSync(p).isDirectory()) walk(p);
        else files.push(f);
      }
    };
    walk(MODEL_DIR);
    for (const f of files) assert.match(f, /\.(html|js|mjs|css|json)$/, `unexpected asset ${f}`);
  });
});

describe("ultravox core: DSP, spectrogram, chat construction and parsing", () => {
  it("round-trips 16-bit WAV and resamples / speeds up deterministically", () => {
    const pcm = tone(0.5);
    const wav = core.encodeWav16BitMono(pcm);
    assert.ok(core.isRiffWave(wav));
    const back = core.parseWavToMono16k(wav.buffer);
    assert.equal(back.length, pcm.length);
    assert.ok(Math.abs(back[100] - pcm[100]) < 1e-3);
    assert.equal(core.resampleLinear(new Float32Array(48000), 48000, 16000).length, 16000);
    assert.equal(core.speedResample(new Float32Array(16000), 1.25).length, 12800);
    assert.throws(() => core.parseWavToMono16k(new ArrayBuffer(10)), /too short/);
  });

  it("chunked spectrogram equals the one-shot result with 128 bins and 0 NaN", () => {
    const pcm = tone(1.2, 440);
    const one = core.computeWhisperSpectrogram128(pcm, { maxDisplayFrames: 60 });
    const plan = core.createSpectrogramPlan(pcm, { maxDisplayFrames: 60 });
    for (let c = 0; c < plan.displayFrames; c += 7) core.fillSpectrogramColumns(plan, c, c + 7);
    const chunked = core.finalizeSpectrogram(plan);
    assert.equal(one.bins, 128);
    assert.equal(one.totalMelFrames, 120);
    assert.equal(one.frames, 60);
    assert.equal(one.nanCount, 0);
    assert.deepEqual(Array.from(chunked.data), Array.from(one.data));
  });

  it("counts silent mel frames and stitches VAD segments with fewer silent frames", () => {
    const speech = tone(2.0);
    const padded = core.padWithSilence(speech, { leadSec: 3, tailSec: 3 });
    assert.equal(padded.length, 16000 * 8);
    const raw = core.countSilentMelFrames(padded);
    assert.equal(raw.totalFrames, 800);
    assert.ok(raw.silentFrames >= 590 && raw.silentFrames <= 610, `silent ${raw.silentFrames}`);
    const tr = core.trimToSpeech(padded, [{ start: 3.0, end: 5.0 }]);
    assert.ok(tr.keptSec > 2 && tr.keptSec < 2.4);
    assert.ok(tr.removedPct > 70);
    const trimmedSilent = core.countSilentMelFrames(tr.pcm).silentFrames;
    assert.ok(trimmedSilent < raw.silentFrames / 10);
    const cmp = core.compareRawVsTrimmed(
      { melFrames: 800, silentFrames: raw.silentFrames, audioTokens: 52, encoderMs: 3000, ttftMs: 3200 },
      { melFrames: 225, silentFrames: trimmedSilent, audioTokens: 16, encoderMs: 1000, ttftMs: 1200 },
    );
    assert.equal(cmp.fewerSilentFrames, true);
    assert.equal(cmp.fasterEncoder, true);
    assert.equal(cmp.encoderSpeedupPct, 67);
    assert.equal(core.trimToSpeech(padded, []).pcm.length, 0);
  });

  it("builds Llama-3 chat messages with exactly one <|audio|> placeholder", () => {
    const m = core.buildMessages({ userPrompt: "What is said?" });
    assert.equal(m[0].role, "system");
    assert.equal(core.countAudioPlaceholders(m), 1);
    assert.ok(m[1].content.endsWith("\n<|audio|>"));
    const follow = core.buildMessages({ userPrompt: "And the tone?", history: [{ prompt: "What is said?", answer: "A speech." }] });
    assert.equal(core.countAudioPlaceholders(follow), 1);
    assert.equal(follow.at(-1).content, "And the tone?");
    assert.throws(() => core.buildMessages({ userPrompt: "  " }), /Enter a prompt/);
  });

  it("extracts strict JSON, normalises triage urgency and sorts by priority", () => {
    assert.equal(core.extractStructuredJson('```json\n{"a":1}\n```').ok, true);
    assert.equal(core.extractStructuredJson("Sure! {\"a\": 2} done").data.a, 2);
    assert.equal(core.extractStructuredJson("no json").ok, false);
    const t = core.normalizeTriage('{"key_points":["Call back","Invoice"],"urgency":"High","speaker_intent":"Needs a refund"}');
    assert.equal(t.ok, true);
    assert.equal(t.urgency, "high");
    assert.equal(t.urgencyRank, 3);
    assert.deepEqual(t.keyPoints, ["Call back", "Invoice"]);
    assert.equal(core.normalizeTriage("garbage").urgency, "unparsed");
    const sorted = core.sortTriageQueue([
      { label: "a", triage: { urgencyRank: 1 } },
      { label: "b", triage: { urgencyRank: 3 } },
      { label: "c", triage: { urgencyRank: 2 } },
    ]);
    assert.deepEqual(sorted.map((s) => s.label), ["b", "c", "a"]);
  });

  it("compares determinism and summarises the cached-feature benchmark", () => {
    assert.equal(core.compareDeterminism("Ask not.", "Ask not.").identical, true);
    assert.equal(core.compareDeterminism("Ask not what", "Ask the country").identical, false);
    const s = core.summarizeCacheBenchmark([
      { coldTtftMs: 4300, warmTtftMs: 215, encoderMs: 4100, durationSec: 11 },
      { coldTtftMs: 2100, warmTtftMs: 210, encoderMs: 1900, durationSec: 4.9 },
    ]);
    assert.equal(s.count, 2);
    assert.ok(s.meanSpeedup > 9);
    assert.equal(s.meanEncoderMs, 3000);
    assert.equal(core.summarizeCacheBenchmark([]).count, 0);
  });

  it("summarises audio_features telemetry (69/70 healthy, zeroed frames unhealthy)", () => {
    const ok = core.summarizeAudioFeatures({ dims: [1, 70, 2048], nonZeroFrames: 69, totalFrames: 70, nanCount: 0, frameNorms: [1, 2, 3] });
    assert.equal(ok.shape, "[1, 70, 2048]");
    assert.equal(ok.activeLabel, "69/70");
    assert.equal(ok.healthy, true);
    const bad = core.summarizeAudioFeatures({ dims: [1, 70, 2048], nonZeroFrames: 1, totalFrames: 70, nanCount: 0 });
    assert.equal(bad.healthy, false);
  });
});

describe("ultravox core: wild stress suite, grounding verdicts, upload gate and exports", () => {
  it("applies all 5 stress regimes with finite output and rejects unknown regimes", () => {
    const pcm = tone(1.0);
    assert.equal(core.STRESS_REGIMES.length, 5);
    assert.deepEqual(core.STRESS_REGIMES.map((r) => r.id), ["babble", "phone", "speed", "clipped", "silence-pad"]);
    for (const r of core.STRESS_REGIMES) {
      const out = core.applyStressRegime(pcm, r.id);
      assert.equal(core.countNonFinite(out), 0, r.id);
      assert.ok(out.length > 0);
    }
    assert.equal(core.applyStressRegime(pcm, "speed").length, 12800);
    assert.equal(core.applyStressRegime(pcm, "silence-pad").length, 16000 * 7);
    assert.ok(core.applyClippedGain(pcm).clippedRatio > 0.5);
    assert.throws(() => core.applyStressRegime(pcm, "nope"), /Unknown stress regime/);
    assert.equal(core.countNonFinite(core.generateNoiseOnlyControl()), 0);
  });

  it("scores grounding: keyword hits stay grounded, invented content is hallucinated", () => {
    const kw = core.LEDGERED_CLIPS.jfk.keywords;
    const clean = "The speaker urges Americans to ask what they can do for their country.";
    assert.equal(core.scoreGrounding(clean, { keywords: kw }).verdict, "grounded");
    assert.equal(core.scoreGrounding("A recipe for banana bread with walnuts.", { keywords: kw, cleanAnswer: clean }).verdict, "hallucinated");
    assert.equal(core.scoreGrounding("Something about the country maybe.", { keywords: kw, cleanAnswer: clean }).verdict, "drifted");
    const s = core.summarizeStressSuite([
      { regimeId: "clean", nanCount: 0, grounding: { verdict: "grounded" } },
      { regimeId: "babble", nanCount: 0, grounding: { verdict: "grounded" } },
      { regimeId: "phone", nanCount: 0, grounding: { verdict: "hallucinated" } },
    ]);
    assert.equal(s.regimes, 2);
    assert.equal(s.resistancePct, 50);
    assert.equal(core.detectsNoSpeech("There is no intelligible speech in this audio."), true);
    assert.equal(core.detectsNoSpeech("No, nobody is speaking — only background noise."), true);
    assert.equal(core.detectsNoSpeech("No. The clip is just a low hum."), true);
    assert.equal(core.detectsNoSpeech("The speaker talks about taxes."), false);
    assert.equal(core.detectsNoSpeech("Yes, a man says ask not what your country can do."), false);
    assert.equal(core.classifyNoSpeechControl("There's no clear speaker, but if I had to guess it might be someone saying hello.").verdict, "no-speech-hedged");
    assert.equal(core.classifyNoSpeechControl("No, nobody is speaking.").verdict, "no-speech");
    assert.equal(core.classifyNoSpeechControl("A woman reads a weather report.").verdict, "invented");
  });

  it("rejects .exe / MZ / ELF / oversize uploads and accepts audio", () => {
    assert.throws(() => core.validateAudioUpload({ name: "bad.exe", size: 64, type: "" }), /binary\/executable/);
    assert.throws(() => core.validateAudioUpload({ name: "x.wav", size: 64, bytes: new Uint8Array([0x4d, 0x5a, 0, 0]) }), /MZ/);
    assert.throws(() => core.validateAudioUpload({ name: "x.wav", size: 64, bytes: new Uint8Array([0x7f, 0x45, 0x4c, 0x46]) }), /ELF/);
    assert.throws(() => core.validateAudioUpload({ name: "x.wav", size: 99 * 1024 * 1024 }), /safety limit/);
    assert.throws(() => core.validateAudioUpload({ name: "notes.txt", size: 10, type: "text/plain" }), /not a recognised audio type/);
    assert.throws(() => core.validateAudioUpload({ name: "a.wav", size: 0 }), /empty/);
    assert.equal(core.validateAudioUpload({ name: "a.wav", size: 1000, bytes: new Uint8Array([0x52, 0x49, 0x46, 0x46]) }), true);
    assert.equal(core.validateAudioUpload({ name: "blob", size: 1000, type: "audio/webm" }), true);
  });

  it("neutralises OWASP formula injection in CSV / Markdown and escapes JSON", () => {
    assert.equal(core.escapeCsvCell("=CMD()"), "'=CMD()");
    assert.equal(core.escapeCsvCell("+SUM(A1)"), "'+SUM(A1)");
    assert.equal(core.escapeCsvCell("@HYPERLINK(\"x\")"), "\"'@HYPERLINK(\"\"x\"\")\"");
    assert.equal(core.escapeCsvCell("-18.42"), "-18.42");
    assert.equal(core.escapeCsvCell(-3), "-3");
    const csv = core.formatCsv(core.buildTriageCsvRows([{ label: "=evil", status: "done", triage: { urgency: "high", speakerIntent: "@x", keyPoints: ["+a"] }, answer: "-cmd|calc" }]), core.TRIAGE_CSV_COLUMNS);
    assert.ok(csv.includes("'=evil"));
    assert.ok(csv.includes("'@x"));
    assert.ok(csv.includes("'-cmd|calc"));
    const md = core.formatTriageMarkdown([{ label: "=evil <b>", triage: { urgency: "high", speakerIntent: "x|y", keyPoints: [] } }]);
    assert.ok(md.includes("'=evil \\<b\\>"));
    assert.ok(md.includes("x\\|y"));
    const json = core.formatJsonExport({ a: "</script>&" });
    assert.ok(!json.includes("</script>"));
    assert.ok(json.includes("\\u003c/script\\u003e\\u0026"));
  });
});

describe("ultravox worker clients: FIFO, streaming, dispose and retry invariants", () => {
  it("UltravoxEngine coalesces load(), streams tokens, resolves results, tags cancel and disposes with isDisposed", async () => {
    const mocks = [];
    const engine = new UltravoxEngine({
      workerFactory: (url) => {
        assert.ok(String(url).endsWith("/models/ultravox-v0-5-llama-3-2-1b-onnx/worker.js"));
        const w = createMockWorker();
        mocks.push(w);
        return w;
      },
    });
    const p1 = engine.load();
    const p2 = engine.load();
    assert.equal(mocks.length, 1);
    assert.equal(mocks[0].posted.filter((m) => m.msg.type === "load").length, 1);
    const loadId = mocks[0].posted[0].msg.loadId;
    mocks[0].emit("message", { type: "ready", loadId: 999, device: "x" });
    assert.equal(engine.ready, false, "stale loadId ignored");
    mocks[0].emit("message", { type: "ready", loadId, device: "webgpu + wasm audio_encoder", dtype: "q8/q4f16/q4f16", sizeMB: 1382.7, adapter: "apple / metal-3" });
    const info = await p1;
    await p2;
    assert.equal(info.dtype, "q8/q4f16/q4f16");
    assert.equal(engine.adapter, "apple / metal-3");

    const pcm = new Float32Array(16000);
    const tokens = [];
    const r1 = engine.reason({ pcm, messages: [{ role: "user", content: "x\n<|audio|>" }], clipKey: "k1" }, { onToken: (t) => tokens.push(t.accumulated) });
    const sent = mocks[0].posted.at(-1);
    assert.equal(sent.msg.type, "reason");
    assert.equal(sent.transfer.length, 1, "pcm buffer is transferred");
    assert.equal(pcm.length, 16000, "caller's pcm is copied, not detached");
    mocks[0].emit("message", { type: "token", id: sent.msg.id, accumulated: "Ask" });
    mocks[0].emit("message", { type: "result", id: 424242, answer: "stale" });
    mocks[0].emit("message", { type: "result", id: sent.msg.id, answer: "Ask not.", audioNonZeroFrames: 69, audioTotalFrames: 70 });
    const res = await r1;
    assert.equal(res.answer, "Ask not.");
    assert.deepEqual(tokens, ["Ask"]);

    const rc = engine.reason({ pcm, messages: [{ role: "user", content: "x" }], clipKey: "k2" });
    mocks[0].emit("message", { type: "error", id: mocks[0].posted.at(-1).msg.id, cancelled: true, message: "cancelled" });
    await assert.rejects(rc, (e) => e.cancelled === true);

    const cc = engine.clearAudioCache();
    mocks[0].emit("message", { type: "audio-cache-cleared", id: mocks[0].posted.at(-1).msg.id, cleared: 2 });
    assert.equal((await cc).cleared, 2);

    engine.stop(7);
    assert.deepEqual(mocks[0].posted.at(-1).msg, { type: "stop", id: 7 });

    const r2 = engine.reason({ pcm, messages: [{ role: "user", content: "x" }], clipKey: "k1" });
    engine.dispose("user release");
    await assert.rejects(r2, (e) => e.isDisposed === true);
    assert.equal(mocks[0].terminated, true);
    assert.equal(mocks[0].posted.at(-1).msg.type, "dispose");

    const crash = engine.load();
    mocks[1].emit("error", { message: "simulated crash" });
    await assert.rejects(crash, /simulated crash/);
    const retry = engine.load();
    assert.equal(mocks.length, 3);
    mocks[2].emit("message", { type: "ready", loadId: mocks[2].posted[0].msg.loadId });
    await retry;
    assert.equal(engine.ready, true);
    await assert.rejects(new UltravoxEngine({ workerFactory: () => createMockWorker() }).reason({ pcm }), /not initialised/);
  });

  it("SileroVadStageClient reuses ../silero-vad/worker.js with FIFO serialisation and isDisposed teardown", async () => {
    const mocks = [];
    const urls = [];
    const vad = new SileroVadStageClient({
      workerFactory: (url) => {
        urls.push(String(url));
        const w = createMockWorker();
        mocks.push(w);
        return w;
      },
    });
    const l = vad.load();
    assert.ok(urls[0].endsWith("/models/silero-vad/worker.js"));
    mocks[0].emit("message", { type: "ready", device: "wasm (onnxruntime-web)" });
    await l;
    const d1 = vad.detect(new Float32Array(16000));
    const d2 = vad.detect(new Float32Array(16000));
    assert.equal(mocks[0].posted.filter((m) => m.msg.type === "run").length, 1);
    const id1 = mocks[0].posted.at(-1).msg.id;
    mocks[0].emit("message", { type: "result", id: id1, probs: new Float32Array([0.1, 0.9]), segments: [{ start: 0.1, end: 0.6 }], ms: 12, speechRatio: 0.5 });
    const r1 = await d1;
    assert.equal(r1.nanCount, 0);
    assert.equal(r1.segments.length, 1);
    assert.equal(mocks[0].posted.filter((m) => m.msg.type === "run").length, 2);
    vad.dispose("stage 1 released");
    await assert.rejects(d2, (e) => e.isDisposed === true);
    assert.equal(mocks[0].terminated, true);
  });
});

describe("ultravox static hygiene, pins, show-code, NON_LITERAL_STAGE_PATTERNS and schemas", () => {
  it("enforces zero innerHTML, raw hex, 999px pills, dashed borders, --ok/--err and isolates the 4.3.2 pin", () => {
    const css = readFileSync(join(MODEL_DIR, "ultravox.css"), "utf8");
    assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;?\s*\}/);
    assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(css), false, "CSS raw hex");
    assert.equal(/border[^;]*dashed/i.test(css), false, "CSS dashed border");
    assert.equal(/999px|9999px/.test(css), false, "CSS pill radius");
    assert.equal(/var\(--(?:ok|err)\)/.test(css), false, "CSS --ok/--err");
    const pinRe = /@huggingface\/transformers@([^/\s"'<>`]+)/g;
    for (const rel of CODE_FILES) {
      const src = readFileSync(join(MODEL_DIR, rel), "utf8");
      assert.equal(/\.\s*innerHTML\b|\.\s*outerHTML\b|insertAdjacentHTML/.test(src), false, `${rel} HTML sink`);
      assert.equal(/var\(--(?:ok|err)\)/.test(src), false, `${rel} --ok/--err`);
      assert.equal(/@(?:latest|main|next|canary)\b/.test(src), false, `${rel} floating tag`);
      const pins = [...src.matchAll(pinRe)].map((m) => m[1]);
      if (rel === "worker.js") {
        assert.ok(pins.length >= 1);
        for (const v of pins) assert.equal(v, "4.3.2", "worker pins exactly 4.3.2 (no trailing punctuation)");
      }
      else assert.deepEqual(pins, [], `${rel} must not import transformers.js directly`);
      const stripped = rel.endsWith(".html") ? src.replace(/href="data:image\/svg\+xml,[^"]*"/g, "") : src;
      assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(stripped), false, `${rel} raw hex`);
      assert.equal(/999px|9999px|dashed/.test(stripped), false, `${rel} pill/dashed`);
    }
    const shared = readFileSync(join(REPO_ROOT, "lib", "webai.js"), "utf8");
    assert.ok(shared.includes("@huggingface/transformers@3.7.5"), "shared pin untouched at 3.7.5");
    const worker = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
    assert.match(worker, /UltravoxProcessor\.from_pretrained\(\s*"onnx-community\/ultravox-v0_5-llama-3_2-1b-ONNX"/);
    assert.match(worker, /UltravoxModel\.from_pretrained\(\s*"onnx-community\/ultravox-v0_5-llama-3_2-1b-ONNX"/);
    assert.match(worker, /device:\s*\{\s*\.\.\.DEVICE_SPLIT\s*\}/);
    assert.match(worker, /dtype:\s*\{\s*\.\.\.split\.dtype\s*\}/);
    assert.match(worker, /InterruptableStoppingCriteria/);
    assert.match(worker, /prefetchModel\(/);
    assert.match(worker, /cancelledByEpoch/);
  });

  it("every route has the shared shell, literal createModelLoader ids and honest WebGPU gating", () => {
    for (const rel of ROUTE_FILES) {
      const html = readFileSync(join(MODEL_DIR, rel), "utf8");
      assert.match(html, /<main[\s>]/, rel);
      assert.match(html, /class="crumbs"/, rel);
      assert.match(html, /class="ladder-nav"/, rel);
      assert.match(html, /color-scheme" content="light dark"/, rel);
      assert.match(html, /createModelLoader\s*\(/, rel);
      assert.match(html, /modelId:\s*"onnx-community\/ultravox-v0_5-llama-3_2-1b-ONNX"/, rel);
      assert.match(html, /requiresWebGPU:\s*true/, rel);
      assert.match(html, /lib\/show-code\.js/, rel);
      assert.match(html, /role="status"/, rel);
      assert.match(html, /isDisposedError/, rel);
      for (const m of html.matchAll(/<input[^>]*type="file"[^>]*>/g)) assert.match(m[0], /data-no-media-enhance/, `${rel} file input opts out of media-input-enhance`);
    }
    const mm = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
    assert.match(mm, /createModelPack\s*\(/);
    assert.match(mm, /tuckIndividual:\s*true/);
    assert.match(mm, /modelId:\s*"onnx-community\/silero-vad"/);
    assert.match(mm, /requiresWebGPU:\s*false/);
    assert.ok(mm.indexOf("data-model-pack") < mm.indexOf('id="loader-s1"'));
    const ov = readFileSync(join(MODEL_DIR, "index.html"), "utf8");
    for (const s of ["1,382.7 MB", "1,534.8 MB", "audio-text-to-text", "q8/q4f16/q4f16", "69 of 70"]) assert.ok(ov.includes(s), `overview mentions ${s}`);
  });

  it("every show-code range is brace-balanced, ends on } and parses in vm.Script", () => {
    let checked = 0;
    for (const rel of ROUTE_FILES) {
      const routePath = join(MODEL_DIR, rel);
      const html = readFileSync(routePath, "utf8");
      for (const m of html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)) {
        const [, srcRel, s, e] = m;
        const lines = readFileSync(join(routePath, "..", srcRel), "utf8").split("\n");
        const start = Number(s);
        const end = Number(e);
        assert.ok(start >= 1 && end <= lines.length && end > start, `${rel} ${srcRel} ${start}-${end}`);
        const slice = lines.slice(start - 1, end).join("\n");
        assert.equal((slice.match(/\{/g) || []).length, (slice.match(/\}/g) || []).length, `${rel} ${srcRel} unbalanced`);
        assert.equal(lines[end - 1].trim(), "}", `${rel} ${srcRel} must end on }`);
        assert.doesNotThrow(() => new vm.Script(slice.replace(/^export\s+/gm, "")), `${rel} ${srcRel}:${start}-${end}`);
        checked++;
      }
    }
    assert.equal(checked, 10, "expected 10 show-code blocks across 5 routes");
  });

  it("passes the NON_LITERAL_STAGE_PATTERNS guard across all route and module files", () => {
    const PATTERNS = [
      /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
      /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
      /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
      /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
    ];
    const blank = (src) => {
      const out = src.split("");
      for (let i = 0; i < src.length; ) {
        const ch = src[i];
        if (ch === "/" && src[i + 1] === "/") {
          while (i < src.length && src[i] !== "\n") out[i++] = " ";
        } else if (ch === "/" && src[i + 1] === "*") {
          while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
            if (src[i] !== "\n") out[i] = " ";
            i++;
          }
          for (let k = 0; k < 2 && i < src.length; k++, i++) if (src[i] !== "\n") out[i] = " ";
        } else if (ch === '"' || ch === "'" || ch === "`") {
          const q = ch;
          i++;
          while (i < src.length && src[i] !== q) {
            if (q !== "`" && src[i] === "\n") break;
            if (src[i] !== "\n") out[i] = " ";
            i++;
            if (src[i - 1] === "\\" && i < src.length) {
              if (src[i] !== "\n") out[i] = " ";
              i++;
            }
          }
          i++;
        } else i++;
      }
      return out.join("");
    };
    const scriptsOnly = (html) => {
      const out = html.split("").map((c) => (c === "\n" ? "\n" : " "));
      for (const m of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
        const b = m.index + m[0].indexOf(">") + 1;
        for (let i = 0; i < m[1].length; i++) out[b + i] = m[1][i];
      }
      return out.join("");
    };
    const hits = [];
    for (const rel of CODE_FILES) {
      const src = readFileSync(join(MODEL_DIR, rel), "utf8");
      const scan = blank(rel.endsWith(".html") ? scriptsOnly(src) : src);
      for (const re of PATTERNS) {
        re.lastIndex = 0;
        let m;
        while ((m = re.exec(scan))) {
          hits.push(`${rel}: ${src.slice(m.index, m.index + 60).replace(/\s+/g, " ")}`);
          if (re.lastIndex === m.index) re.lastIndex++;
        }
      }
    }
    assert.deepEqual(hits, []);
  });

  it("validates conformance.json + _questions.json and carries no acceptance.json", () => {
    const suite = JSON.parse(readFileSync(join(MODEL_DIR, "conformance.json"), "utf8"));
    assert.deepEqual(validateSuite(suite), []);
    assert.equal(suite.id, "ultravox-v0-5-llama-3-2-1b-onnx");
    assert.deepEqual(suite.identity, { hfId: "onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX", task: "audio-text-to-text", backend: "webgpu" });
    const critique = JSON.parse(readFileSync(join(MODEL_DIR, "_questions.json"), "utf8"));
    assert.deepEqual(validateCritique(critique), []);
    assert.ok(critique.guidanceConsulted.length >= 4);
    assert.equal(existsSync(join(MODEL_DIR, "acceptance.json")), false);
    assert.equal(existsSync(join(REPO_ROOT, "deno.json")), false);
  });
});
