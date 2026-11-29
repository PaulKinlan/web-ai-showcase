// Unit, slot-parsing, workspace reducer, OWASP-CSV/Markdown/JSON export, 24 kHz WAV encoding,
// StageWorkerClient, createMicGuard, WebMCP, conformance, and static/design-system contract tests
// for /showcases/voice-copilot/ (Voice Copilot).

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  buildBuiltinAiPrompt,
  computeAcousticRingBins,
  createInitialWorkspace,
  DEBERTA_MODEL_ID,
  DEBERTA_SIZE_MB,
  encodeWav16BitMono,
  escapeCsvCell,
  executeToolCall,
  formatCurrencyAmount,
  formatSessionJson,
  formatTraceCsv,
  formatWorkspaceMarkdown,
  KITTEN_MODEL_ID,
  KITTEN_SIZE_MB,
  KITTEN_VOICES,
  mergeBuiltinAiToolCall,
  MOONSHINE_MODEL_ID,
  MOONSHINE_SIZE_MB,
  parseSpokenNumber,
  parseToolSlots,
  resampleLinear,
  SILERO_MODEL_ID,
  SILERO_SIZE_MB,
  sliceAndPadAudio,
  SMART_TURN_MODEL_ID,
  SMART_TURN_SIZE_MB,
  SPEECH_SAMPLE_RATE,
  TOOL_INTENTS,
  TOTAL_PACK_SIZE_MB,
  TRACE_CSV_COLUMNS,
  TTS_SAMPLE_RATE,
  VOICE_PRESETS,
} from "../showcases/voice-copilot/copilot-core.mjs";
import {
  clearInputError,
  createMicGuard,
  isDisposedError,
  registerVoiceCopilotWebMcpTools,
  resolveSpeakRunAction,
  StageWorkerClient,
  WORKER_URLS,
} from "../showcases/voice-copilot/app.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/voice-copilot");
const read = (p) => readFileSync(join(ROOT, p), "utf8");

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
    postMessage(msg, transfer) {
      posted.push({ msg, transfer: transfer || [] });
    },
    terminate() {
      terminated = true;
    },
    emit(data) {
      for (const fn of [...(listeners.get("message") || [])]) fn({ data });
    },
    fail(message) {
      for (const fn of [...(listeners.get("error") || [])]) fn({ message });
    },
  };
}

function webpSize(buf) {
  assert.equal(buf.subarray(0, 4).toString(), "RIFF");
  assert.equal(buf.subarray(8, 12).toString(), "WEBP");
  const kind = buf.subarray(12, 16).toString();
  if (kind === "VP8X") return [1 + buf.readUIntLE(24, 3), 1 + buf.readUIntLE(27, 3)];
  if (kind === "VP8 ") return [buf.readUInt16LE(26) & 0x3fff, buf.readUInt16LE(28) & 0x3fff];
  if (kind === "VP8L") {
    const b = buf.readUInt32LE(21);
    return [1 + (b & 0x3fff), 1 + ((b >> 14) & 0x3fff)];
  }
  throw new Error(`unknown webp chunk ${kind}`);
}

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
          continue;
        }
        out += src[i] === "\n" ? "\n" : " ";
        i++;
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

function functionRange(src, name) {
  const lines = src.split("\n");
  const start = lines.findIndex((l) =>
    new RegExp(`^export (?:async )?(?:function|class) ${name}\\b`).test(l)
  );
  assert.ok(start >= 0, `${name} not found`);
  let end = start;
  while (end < lines.length && lines[end] !== "}") end++;
  return [start + 1, end + 1];
}

// ── 1. Slot Parsing, Workspace Reducer & Built-in AI Merge ───────────────────

test("parseToolSlots, parseSpokenNumber, executeToolCall, and mergeBuiltinAiToolCall work", () => {
  assert.equal(TOOL_INTENTS.length, 6);
  assert.equal(KITTEN_VOICES.length, 8);
  assert.equal(TOTAL_PACK_SIZE_MB, 162.6);
  assert.ok(VOICE_PRESETS.some((p) => p.kind === "tts-incomplete"));

  assert.equal(parseSpokenNumber("eighteen"), 18);
  assert.equal(parseSpokenNumber("twenty five"), 25);

  const ws0 = createInitialWorkspace();
  assert.equal(ws0.tasks.length, 2);

  const addCall = parseToolSlots(
    "add_task",
    "Add a task to ship the offline cache test before Friday.",
    ws0,
  );
  assert.equal(addCall.tool, "add_task");
  assert.equal(addCall.args.due, "Friday");
  assert.match(addCall.args.title, /Ship the offline cache test/i);

  const r1 = executeToolCall(ws0, addCall, "2026-11-29T10:00:00Z");
  assert.equal(r1.nextWorkspace.tasks.length, 3);
  assert.match(r1.replyText, /Added task:/);

  const timerCall = parseToolSlots(
    "start_timer",
    "Start a five minute focus timer for code review.",
  );
  assert.equal(timerCall.args.durationSec, 300);
  assert.match(timerCall.args.label, /Code review/i);
  const r2 = executeToolCall(r1.nextWorkspace, timerCall);
  assert.equal(r2.nextWorkspace.timers.length, 2);
  assert.equal(r2.nextWorkspace.timers[0].running, true);

  const expCall = parseToolSlots(
    "add_expense",
    "Log an expense of eighteen dollars and fifty cents for team coffee.",
  );
  assert.equal(expCall.args.amount, 18.5);
  assert.equal(expCall.args.currency, "USD");
  assert.equal(expCall.args.category, "Meals & Coffee");
  assert.match(expCall.args.memo, /team coffee/i);
  const r3 = executeToolCall(r2.nextWorkspace, expCall);
  assert.equal(r3.nextWorkspace.expenses.length, 2);

  const compCall = parseToolSlots(
    "complete_task",
    "Mark the review WebGPU memory budget task as complete.",
    r3.nextWorkspace,
  );
  assert.equal(compCall.args.taskId, "task-1");
  const r4 = executeToolCall(r3.nextWorkspace, compCall);
  assert.equal(r4.nextWorkspace.tasks.find((t) => t.id === "task-1").done, true);

  const noteCall = parseToolSlots(
    "append_note",
    "Take a note saying local voice pipeline passed all checks.",
  );
  const r5 = executeToolCall(r4.nextWorkspace, noteCall);
  assert.equal(r5.nextWorkspace.notes.length, 2);

  const sumRes = executeToolCall(r5.nextWorkspace, { tool: "summarize_workspace", args: {} });
  assert.match(sumRes.replyText, /open task/);
  assert.match(sumRes.replyText, /\$42\.50/);

  const prompt = buildBuiltinAiPrompt("Log $12 for lunch", ws0);
  assert.match(prompt, /task-1/);
  const merged = mergeBuiltinAiToolCall(
    expCall,
    {
      tool: "add_expense",
      amount: 12.25,
      memo: "Team lunch",
      reply: "Logged $12.25 for Team lunch.",
    },
    ws0,
  );
  assert.equal(merged.toolCall.args.amount, 12.25);
  assert.equal(merged.customReply, "Logged $12.25 for Team lunch.");

  // Built-in AI switching tool re-parses clean args from transcript without leaking prior tool args.
  const switched = mergeBuiltinAiToolCall(
    addCall,
    { tool: "add_expense" },
    ws0,
    "Log $19.75 for office snacks",
  );
  assert.equal(switched.toolCall.tool, "add_expense");
  assert.equal(switched.toolCall.args.amount, 19.75);
  assert.equal(switched.toolCall.args.due, undefined);

  // Collision-free IDs after deleting task-1, timer-1, exp-1.
  const afterDelete = {
    ...ws0,
    tasks: ws0.tasks.filter((t) => t.id !== "task-1"),
    timers: [],
    expenses: [],
  };
  const addedAfterDel = executeToolCall(afterDelete, {
    tool: "add_task",
    args: { title: "Check collision-free IDs", due: "Today", priority: "normal" },
  });
  assert.equal(addedAfterDel.nextWorkspace.tasks.length, 2);
  const newTaskId = addedAfterDel.nextWorkspace.tasks[0].id;
  assert.equal(newTaskId, "task-3");
  const remaining = addedAfterDel.nextWorkspace.tasks.filter((t) => t.id !== newTaskId);
  assert.equal(remaining.length, 1);
  assert.equal(remaining[0].id, "task-2");

  // #speakRunBtn action routing preserves custom #utteranceInput edits and selected presets.
  assert.deepEqual(
    resolveSpeakRunAction("add-task", "Add a task to buy oat milk tomorrow"),
    { mode: "custom", presetId: null, text: "Add a task to buy oat milk tomorrow" },
  );
  assert.deepEqual(
    resolveSpeakRunAction("start-timer", VOICE_PRESETS[1].utterance),
    { mode: "preset", presetId: "start-timer", text: VOICE_PRESETS[1].utterance },
  );
});

// ── 2. DSP Resampling, Acoustic Ring, OWASP CSV, Markdown, JSON & WAV ────────

test("DSP helpers, OWASP CSV escaping, Markdown, JSON upstreamModels, and 24 kHz WAV work", () => {
  const sig24k = new Float32Array(2400).fill(0.25);
  const sig16k = resampleLinear(sig24k, TTS_SAMPLE_RATE, SPEECH_SAMPLE_RATE);
  assert.equal(sig16k.length, 1600);

  const sliced = sliceAndPadAudio(sig16k, {
    trimFrac: 0.5,
    trailingSilenceSec: 0.5,
    sampleRate: SPEECH_SAMPLE_RATE,
  });
  assert.equal(sliced.length, 800 + 8000);
  assert.equal(sliced[sliced.length - 1], 0);

  const bins = computeAcousticRingBins(sig16k, 36);
  assert.equal(bins.length, 36);
  assert.ok(bins[0] > 0.5);

  const wav = encodeWav16BitMono(sig24k, TTS_SAMPLE_RATE);
  assert.equal(String.fromCharCode(...wav.subarray(0, 4)), "RIFF");
  assert.equal(String.fromCharCode(...wav.subarray(8, 12)), "WAVE");
  assert.equal(wav.byteLength, 44 + sig24k.length * 2);

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("  +SUM(A1)"), "'  +SUM(A1)");
  assert.equal(escapeCsvCell("\t-1"), "'\t-1");
  assert.equal(escapeCsvCell("\n@evil"), '"\'\n@evil"');
  assert.equal(formatCurrencyAmount(18.5, "USD"), "$18.50");

  const ws = createInitialWorkspace();
  ws.trace.push({
    id: "turn-1",
    timestamp: "2026-11-29T10:00:00Z",
    transcript: "=EVIL() add task",
    turnProb: 0.94,
    turnComplete: true,
    tool: "add_task",
    nliScore: 0.91,
    effectSummary: "Created task-3",
    timings: { vadMs: 12, turnMs: 45, asrMs: 180, nliMs: 95, ttsMs: 110 },
  });

  const csv = formatTraceCsv(ws);
  assert.ok(csv.startsWith(`${TRACE_CSV_COLUMNS.join(",")}\r\n`));
  assert.match(csv, /'=EVIL\(\) add task/);

  const md = formatWorkspaceMarkdown(ws, { timings: ws.trace[0].timings });
  assert.match(md, /# Voice Copilot — Local Session & Workspace Log/);
  assert.match(md, /Silero VAD: 12 ms/);

  const json = JSON.parse(formatSessionJson({ workspace: ws, builtinAiStatus: "unavailable" }));
  assert.equal(json.pipeline.upstreamModels.length, 5);
  assert.equal(json.pipeline.stage1.hfId, SILERO_MODEL_ID);
  assert.equal(json.pipeline.stage2.hfId, SMART_TURN_MODEL_ID);
  assert.equal(json.pipeline.stage3.hfId, MOONSHINE_MODEL_ID);
  assert.equal(json.pipeline.stage4.hfId, DEBERTA_MODEL_ID);
  assert.equal(json.pipeline.stage5.hfId, KITTEN_MODEL_ID);
});

// ── 3. StageWorkerClient, createMicGuard, clearInputError & WebMCP ───────────

test("StageWorkerClient enforces coalesced load, FIFO queue, and dispose rejection", async () => {
  const spawned = [];
  const client = new StageWorkerClient({
    label: "Stage 1 Silero VAD",
    workerUrl: "https://example.invalid/worker.js",
    resultTypes: ["result", "stream"],
    supportsDispose: false,
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  spawned[0].emit({ type: "ready", device: "wasm" });
  await Promise.all([l1, l2]);

  const p1 = client.request("run", { pcm: new Float32Array(512) });
  const p2 = client.request("run", { pcm: new Float32Array(512) });
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "run").length, 1);

  const id1 = spawned[0].posted.find((x) => x.msg.type === "run").msg.id;
  spawned[0].emit({ type: "result", id: id1, speechRatio: 0.75, ms: 12 });
  const r1 = await p1;
  assert.equal(r1.speechRatio, 0.75);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "run").length, 2);

  client.dispose("Released");
  await assert.rejects(p2, (err) => isDisposedError(err));
  assert.equal(spawned[0].terminated, true);

  // Un-IDed worker error tears down worker and rejects loadWaiters cleanly for retry.
  const errClient = new StageWorkerClient({
    label: "Stage 1 Load Fail",
    workerUrl: "https://example.invalid/worker.js",
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });
  const failingLoad = errClient.load();
  spawned[1].emit({ type: "error", message: "WASM instantiate failed" });
  await assert.rejects(failingLoad, /WASM instantiate failed/);
  assert.equal(spawned[1].terminated, true);
});

test("createMicGuard enforces echoCancellation, startGen abort guard, and clearInputError", async () => {
  const stoppedTracks = [];
  let seenConstraints = null;
  let resolveGum;
  class FakeRecorder {
    constructor() {
      this.mimeType = "audio/webm";
      this.state = "inactive";
      this._listeners = {};
    }
    addEventListener(type, fn) {
      this._listeners[type] = fn;
    }
    start() {
      this.state = "recording";
    }
    stop() {
      this.state = "inactive";
      this._listeners.stop?.();
    }
  }

  const guard = createMicGuard({
    getUserMedia: (constraints) => {
      seenConstraints = constraints;
      return new Promise((res) => {
        resolveGum = res;
      });
    },
    MediaRecorderCtor: FakeRecorder,
  });

  const startPromise = guard.start({});
  assert.equal(guard.starting, true);
  assert.equal(seenConstraints.audio.echoCancellation, true);
  guard.abort();
  resolveGum({ getTracks: () => [{ stop: () => stoppedTracks.push("stopped") }] });
  const res = await startPromise;
  assert.equal(res.aborted, true);
  assert.equal(stoppedTracks.length, 1);

  const errState = { hasInputError: true, inputErrorMsg: "Bad audio", readingFile: true };
  clearInputError(errState);
  assert.equal(errState.hasInputError, false);
  assert.equal(errState.inputErrorMsg, null);
  assert.equal(errState.readingFile, false);
});

test("registerVoiceCopilotWebMcpTools uses 2-arg registerTool({ signal }) for exact 4 tools", () => {
  const registeredNames = [];
  const unregistered = [];
  const fakeMc = {
    registerTool(def, opts) {
      assert.ok(opts && opts.signal);
      registeredNames.push(def.name);
    },
    unregisterTool(name) {
      unregistered.push(name);
    },
  };
  const res = registerVoiceCopilotWebMcpTools(
    {
      addTask: () => ({ ok: true }),
      completeTask: () => ({ ok: true }),
      addExpense: () => ({ ok: true }),
      exportWorkspace: () => ({ content: "{}" }),
    },
    { doc: { modelContext: fakeMc }, nav: {} },
  );
  assert.deepEqual(registeredNames, [
    "add_task",
    "complete_task",
    "add_expense",
    "export_workspace",
  ]);
  res.cleanup();
  assert.equal(res.controller.signal.aborted, true);
  assert.equal(unregistered.length, 4);
});

// ── 4. Static, Design System, Conformance & 1080x720 Thumbnail Contracts ─────

test("voice-copilot satisfies app-shell, zero hex/innerHTML/pins, 5 reused workers, show-code, conformance, and thumbnail contracts", () => {
  const dirEntries = readdirSync(DIR);
  assert.ok(
    !dirEntries.includes("worker.js"),
    "must reuse existing workers (ZERO colocated worker.js)",
  );
  for (const f of dirEntries) {
    assert.doesNotMatch(
      f,
      /\.(mp4|webm|mov|m4v|png|jpe?g|webp|avif|gif|wav|mp3|ogg)$/i,
      `must NOT bundle unledgered media file inside showcases/voice-copilot/: ${f}`,
    );
  }

  const files = [
    "index.html",
    "styles.css",
    "app.js",
    "copilot-core.mjs",
    "manifest.webmanifest",
    "icon.svg",
  ].map((f) => [f, readFileSync(join(DIR, f), "utf8")]);

  for (const [name, src] of files) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex`);
    assert.doesNotMatch(
      src,
      /\.innerHTML\b|outerHTML\s*=|insertAdjacentHTML/,
      `${name} must not use innerHTML`,
    );
    assert.doesNotMatch(src, /--ok\b|--err\b/, `${name} must use --good/--bad tokens`);
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@/,
      `${name} must not pin transformers CDN`,
    );
    assert.doesNotMatch(src, /onnxruntime-web@/, `${name} must not pin ORT CDN`);

    if (name.endsWith(".js") || name.endsWith(".mjs")) {
      const scan = stripCommentsAndStringsForStageScan(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const hit = re.exec(scan);
        assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${name}: ${hit?.[0]}`);
      }
    }
  }

  const html = files.find(([n]) => n === "index.html")[1];
  for (const m of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
    const scan = stripCommentsAndStringsForStageScan(m[1]);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const hit = re.exec(scan);
      assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in inline script: ${hit?.[0]}`);
    }
  }

  assert.match(html, /<body class="app-shell">/);
  assert.match(html, /<header class="studio-bar" data-studio-bar>/);
  assert.match(html, /<main id="content" tabindex="-1">/);
  assert.match(html, /<div data-model-pack><\/div>/);
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf("vc-stage-cards"),
    "Pack Bar must sit above .vc-stage-cards",
  );
  assert.match(html, /<link rel="manifest" href="manifest\.webmanifest" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/voice-copilot\/" \/>/,
  );
  assert.match(html, /https:\/\/copilot\.webai\.show\//);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.doesNotMatch(html, /type="file"[^>]*\bhidden\b/);

  const blocks = [
    ...html.matchAll(/<details\s+class="show-code"([\s\S]*?)>\s*<summary>([\s\S]*?)<\/summary>/g),
  ];
  assert.ok(blocks.length >= 6);
  for (const [, attrs, summary] of blocks) {
    assert.match(summary, /^Show the code — /);
    const src = /data-src="\.\/([^"]+)"/.exec(attrs)[1];
    const [a, b] = /data-lines="(\d+)-(\d+)"/.exec(attrs).slice(1).map(Number);
    const fnName = /— (\w+)(\(\))?"/.exec(/data-label="([^"]+)"/.exec(attrs)[0])[1];
    const file = readFileSync(join(DIR, src), "utf8");
    assert.deepEqual([a, b], functionRange(file, fnName), `${src} ${fnName} data-lines`);
  }

  const js = files.find(([n]) => n === "app.js")[1];
  assert.match(js, /modelId:\s*"onnx-community\/silero-vad"/);
  assert.match(js, /modelId:\s*"onnx-community\/smart-turn-v3-ONNX"/);
  assert.match(js, /modelId:\s*"onnx-community\/moonshine-tiny-ONNX"/);
  assert.match(js, /modelId:\s*"MoritzLaurer\/deberta-v3-xsmall-zeroshot-v1\.1-all-33"/);
  assert.match(js, /modelId:\s*"KittenML\/kitten-tts-nano-0\.8-int8"/);
  assert.match(js, /\.\.\/\.\.\/models\/silero-vad\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/smart-turn-v3\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/moonshine-tiny\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/deberta-v3-xsmall-zeroshot-v1-1-all-33\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/kitten-tts-nano-0-8\/worker\.js/);
  assert.equal((js.match(/group: false/g) || []).length, 5);
  assert.match(js, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s3ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s4ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s5ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /getSnapshot\?\.\(\)/);
  assert.match(js, /operation !== "clearing"/);
  assert.match(js, /clearInputError/);
  assert.match(js, /createMicGuard/);
  assert.doesNotMatch(
    js,
    /stopPropagation\s*\(/,
    "drag/drop handlers must not call stopPropagation()",
  );
  for (const key of ["stage1", "stage2", "stage3", "stage4", "stage5"]) {
    assert.ok(existsSync(fileURLToPath(WORKER_URLS[key])), `Missing worker ${key}`);
  }
  assert.equal(SILERO_MODEL_ID, "onnx-community/silero-vad");
  assert.equal(SMART_TURN_MODEL_ID, "onnx-community/smart-turn-v3-ONNX");
  assert.equal(MOONSHINE_MODEL_ID, "onnx-community/moonshine-tiny-ONNX");
  assert.equal(DEBERTA_MODEL_ID, "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33");
  assert.equal(KITTEN_MODEL_ID, "KittenML/kitten-tts-nano-0.8-int8");
  assert.equal(SILERO_SIZE_MB, 2.24);
  assert.equal(SMART_TURN_SIZE_MB, 8.6);
  assert.equal(MOONSHINE_SIZE_MB, 28.2);
  assert.equal(DEBERTA_SIZE_MB, 95.9);
  assert.equal(KITTEN_SIZE_MB, 27.65);

  const css = files.find(([n]) => n === "styles.css")[1];
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /@container studio/);
  assert.match(css, /audio,\s*audio\[controls\]/);

  const manifest = JSON.parse(read("showcases/voice-copilot/manifest.webmanifest"));
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.equal(manifest.icons?.[0]?.src, "icon.svg");
  assert.ok(manifest.file_handlers?.[0]?.accept?.["audio/*"]?.includes(".wav"));

  const suite = JSON.parse(read("showcases/voice-copilot/conformance.json"));
  assert.deepEqual(validateSuite(suite), []);

  const critique = JSON.parse(read("showcases/voice-copilot/_questions.json"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(critique.guidanceConsulted.length >= 5);

  const thumbPath = join(ROOT, "showcases/thumbs/voice-copilot.webp");
  if (existsSync(thumbPath)) {
    const [w, h] = webpSize(readFileSync(thumbPath));
    assert.equal(w, 1080, `Expected 1080px width, got ${w}`);
    assert.equal(h, 720, `Expected 720px height, got ${h}`);
    assert.ok(statSync(thumbPath).size < 150 * 1024, "Thumbnail must be < 150 KB");
  }
});
