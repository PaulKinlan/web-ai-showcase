// Unit, shot-cut segmentation, WebVTT/Markdown/OWASP-CSV/JSON export, 24 kHz WAV stitching,
// audio ducking, StageWorkerClient, createCamGuard, WebMCP, conformance, and static/design-system
// contract tests for /showcases/video-narrator/ (Video Narrator).

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  CAPTION_MODEL_ID,
  CAPTION_SIZE_MB,
  CAPTION_UPSTREAM_MODEL,
  computeDuckingGain,
  computeKenBurnsFrameRect,
  computeSampleTimestamps,
  computeTimelineGeometry,
  cosineSimilarity,
  detectShotBoundaries,
  DINOV3_MODEL_ID,
  DINOV3_SIZE_MB,
  DINOV3_UPSTREAM_MODEL,
  encodeWav16BitMono,
  escapeCsvCell,
  EXPORT_CSV_COLUMNS,
  flattenRgbaToWhiteRgb,
  formatAltTextMarkdown,
  formatClockSec,
  formatSessionJson,
  formatStoryboardCsv,
  formatVttTimestamp,
  formatWebVtt,
  KITTEN_VOICES,
  SAMPLE_REELS,
  sanitizeVttCueText,
  stitchAudioDescriptionTrack,
  TOTAL_PACK_SIZE_MB,
  TTS_MODEL_ID,
  TTS_SAMPLE_RATE,
  TTS_SIZE_MB,
  TTS_UPSTREAM_MODEL,
} from "../showcases/video-narrator/narrator-core.mjs";
import {
  clearInputError,
  createCamGuard,
  isDisposedError,
  registerVideoNarratorWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
} from "../showcases/video-narrator/app.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/video-narrator");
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

// ── 1. Shot-Cut Detection, Ken-Burns Framing, White-Flattened RGB & Media Ledger ──

test("DINOv3 shot-boundary detection, Ken-Burns framing, RGB flattening, and ledgered reels work", () => {
  assert.equal(SAMPLE_REELS.length, 2);
  assert.equal(KITTEN_VOICES.length, 8);
  assert.equal(TOTAL_PACK_SIZE_MB, 299.6);

  for (const reel of SAMPLE_REELS) {
    assert.equal(reel.shots.length, 4);
    for (const shot of reel.shots) {
      const fullPath = join(DIR, shot.url);
      assert.ok(existsSync(fullPath), `Missing ledgered media plate: ${shot.url}`);
      assert.ok(shot.creator && shot.license && shot.sourceUrl);
    }
  }

  // Orthogonal scene embeddings across 3 shots (2 frames each)
  const vA1 = new Float32Array([1, 0, 0, 0.05]);
  const vA2 = new Float32Array([0.99, 0.08, 0, 0.04]);
  const vB1 = new Float32Array([0, 1, 0, 0.02]);
  const vB2 = new Float32Array([0.05, 0.99, 0.05, 0]);
  const vC1 = new Float32Array([0, 0, 1, 0]);
  const vC2 = new Float32Array([0.02, 0.03, 0.99, 0.04]);

  assert.ok(cosineSimilarity(vA1, vA2) > 0.98);
  assert.ok(cosineSimilarity(vA2, vB1) < 0.15);

  const frames = [vA1, vA2, vB1, vB2, vC1, vC2].map((embedding, i) => ({
    index: i,
    timeSec: i * 1.0,
    embedding,
    thumbDataUrl: `data:image/jpeg;base64,f${i}`,
  }));

  const det = detectShotBoundaries(frames, { threshold: 0.72, durationSec: 6.0 });
  assert.equal(det.shots.length, 3);
  assert.equal(det.stats.cutCount, 2);
  assert.deepEqual(det.shots.map((s) => s.startSec), [0, 2, 4]);
  assert.deepEqual(det.shots.map((s) => s.endSec), [2, 4, 6]);
  assert.equal(det.shots[0].cutCosine, null);
  assert.ok(det.shots[1].cutCosine < 0.2);
  assert.ok(det.shots[2].cutCosine < 0.2);

  // White-flatten RGBA -> RGB
  const rgba = new Uint8ClampedArray([0, 0, 0, 0, 100, 150, 200, 255]);
  const rgb = flattenRgbaToWhiteRgb(rgba, 2, 1);
  assert.deepEqual([...rgb], [255, 255, 255, 100, 150, 200]);

  // Ken-Burns cover crop bounds
  const r0 = computeKenBurnsFrameRect(1600, 1200, 640, 360, 0, { startScale: 1.0, endScale: 1.1 });
  const r1 = computeKenBurnsFrameRect(1600, 1200, 640, 360, 1, { startScale: 1.0, endScale: 1.1 });
  assert.ok(r1.sw < r0.sw && r1.sh < r0.sh);
  assert.ok(r0.sx >= 0 && r0.sy >= 0 && r0.sx + r0.sw <= 1600.01 && r0.sy + r0.sh <= 1200.01);

  // Sample timestamps
  const times12 = computeSampleTimestamps(12.0, 1.0, 36);
  assert.equal(times12.length, 12);
  assert.equal(times12[0], 0);
  const capped = computeSampleTimestamps(120.0, 0.5, 24);
  assert.ok(capped.length <= 24);
});

// ── 2. WebVTT, Markdown, OWASP CSV, JSON, 24 kHz WAV Stitching & Ducking ────

test("WebVTT, Markdown storyboard, OWASP CSV, JSON upstreamModel, 24 kHz WAV stitcher, and ducking work", () => {
  assert.equal(formatVttTimestamp(0), "00:00:00.000");
  assert.equal(formatVttTimestamp(65.9999), "00:01:06.000");
  assert.equal(formatClockSec(72.5), "01:12.5");
  assert.equal(sanitizeVttCueText("a --> b\n\nc"), "a — b\nc");

  const cues = [
    {
      shotIndex: 0,
      startSec: 0,
      endSec: 3,
      cutCosine: null,
      isOpening: true,
      text: "A black and white cat sitting on a couch.",
      captionTokens: 10,
      captionMs: 420,
      ttsVoice: "Bella",
      ttsDurationSec: 2.1,
      ttsRms: 0.14,
      pcm: new Float32Array(TTS_SAMPLE_RATE * 2).fill(0.25),
    },
    {
      shotIndex: 1,
      startSec: 3,
      endSec: 6,
      cutCosine: 0.24,
      isOpening: false,
      text: "=EVIL() mountain bike parked near a wall.",
      captionTokens: 9,
      captionMs: 390,
      ttsVoice: "Bella",
      ttsDurationSec: 1.9,
      ttsRms: 0.16,
      pcm: new Float32Array(TTS_SAMPLE_RATE * 2).fill(-0.2),
    },
  ];

  const vtt = formatWebVtt(cues);
  assert.match(vtt, /^WEBVTT/);
  assert.match(vtt, /00:00:00\.000 --> 00:00:03\.000/);
  assert.match(vtt, /00:00:03\.000 --> 00:00:06\.000/);
  assert.match(vtt, /black and white cat/);

  const md = formatAltTextMarkdown(cues, {
    sourceTitle: "Everyday Living & Outdoors",
    durationSec: 6,
    cutThreshold: 0.72,
    voice: "Bella",
  });
  assert.match(md, /# Audio Description & Alt-Text Storyboard/);
  assert.match(md, /DINOv3 cut cosine 0\.240/);

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("  +SUM(A1)"), "'  +SUM(A1)");
  assert.equal(escapeCsvCell("\t-1"), "'\t-1");
  assert.equal(escapeCsvCell("\n@evil"), '"\'\n@evil"');

  const emptyCsv = formatStoryboardCsv([]);
  assert.equal(emptyCsv, `${EXPORT_CSV_COLUMNS.join(",")}\r\n`);
  const csv = formatStoryboardCsv(cues);
  assert.match(csv, /'=EVIL\(\) mountain bike/);

  const json = JSON.parse(
    formatSessionJson({
      sourceTitle: "Everyday Living & Outdoors",
      durationSec: 6,
      cues,
    }),
  );
  assert.equal(json.pipeline.stage1.upstreamModel, DINOV3_UPSTREAM_MODEL);
  assert.equal(json.pipeline.stage2.upstreamModel, CAPTION_UPSTREAM_MODEL);
  assert.equal(json.pipeline.stage3.upstreamModel, TTS_UPSTREAM_MODEL);
  assert.match(json.pipeline.upstreamModel, /dinov3-vits16-pretrain-lvd1689m/);

  const stitched = stitchAudioDescriptionTrack(cues, {
    totalDurationSec: 6,
    sampleRate: TTS_SAMPLE_RATE,
  });
  assert.equal(stitched.placedCues.length, 2);
  assert.ok(stitched.rms > 0.1);
  assert.equal(stitched.finite, true);

  const wav = encodeWav16BitMono(stitched.pcm, TTS_SAMPLE_RATE);
  assert.equal(String.fromCharCode(...wav.subarray(0, 4)), "RIFF");
  assert.equal(String.fromCharCode(...wav.subarray(8, 12)), "WAVE");
  assert.equal(wav.byteLength, 44 + stitched.pcm.length * 2);

  // Ducking attack/sustain/release
  const win = [{ startSec: 2.0, endSec: 4.0 }];
  assert.equal(computeDuckingGain(1.0, win, 75), 1.0);
  assert.ok(Math.abs(computeDuckingGain(3.0, win, 75) - 0.25) < 1e-6);
  const attack = computeDuckingGain(1.94, win, 75, 0.12);
  assert.ok(attack > 0.25 && attack < 1.0);

  const geom = computeTimelineGeometry(640, 106);
  assert.ok(geom.plotW > 500 && geom.plotH > 50);
});

// ── 3. StageWorkerClient (Token Streaming + Dispose), createCamGuard & WebMCP ──

test("StageWorkerClient enforces coalesced load, token streaming, FIFO queue, and terminate-safe dispose", async () => {
  const spawned = [];
  const client = new StageWorkerClient({
    label: "Stage 2 ViT-GPT2",
    workerUrl: "https://example.invalid/worker.js",
    resultTypes: ["result"],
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

  const tokens = [];
  const p1 = client.request(
    "run",
    { image: "data:image/jpeg;base64,a", maxTokens: 20 },
    { onToken: (m) => tokens.push(m.token) },
  );
  const p2 = client.request("run", { image: "data:image/jpeg;base64,b", maxTokens: 20 });
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "run").length, 1);

  const id1 = spawned[0].posted.find((x) => x.msg.type === "run").msg.id;
  spawned[0].emit({ type: "token", id: id1, token: "a ", t: 100, i: 0 });
  spawned[0].emit({ type: "token", id: id1, token: "cat", t: 150, i: 1 });
  spawned[0].emit({ type: "result", id: id1, caption: "a cat", tokens: 2, ms: 160 });
  const r1 = await p1;
  assert.equal(r1.caption, "a cat");
  assert.deepEqual(tokens, ["a ", "cat"]);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "run").length, 2);

  client.dispose("Released");
  await assert.rejects(p2, (err) => isDisposedError(err));
  assert.equal(spawned[0].terminated, true);
  assert.equal(spawned[0].posted.some((x) => x.msg.type === "dispose"), false);
});

test("createCamGuard handles startGen race abort, track stop on pagehide, and clearInputError", async () => {
  const stoppedTracks = [];
  let resolveGum;
  class FakeRecorder {
    constructor() {
      this.mimeType = "video/webm";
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

  const guard = createCamGuard({
    getUserMedia: () =>
      new Promise((res) => {
        resolveGum = res;
      }),
    MediaRecorderCtor: FakeRecorder,
  });

  const startPromise = guard.start({});
  assert.equal(guard.starting, true);
  guard.abort();
  resolveGum({ getTracks: () => [{ stop: () => stoppedTracks.push("stopped") }] });
  const res = await startPromise;
  assert.equal(res.aborted, true);
  assert.equal(stoppedTracks.length, 1);

  const errState = { hasInputError: true, inputErrorMsg: "Bad video", readingFile: true };
  clearInputError(errState);
  assert.equal(errState.hasInputError, false);
  assert.equal(errState.inputErrorMsg, null);
  assert.equal(errState.readingFile, false);
});

test("registerVideoNarratorWebMcpTools uses 2-arg registerTool({ signal }) for required tools", () => {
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
  const res = registerVideoNarratorWebMcpTools(
    {
      listKeyframes: () => ({ keyframes: [] }),
      exportWebVtt: () => ({ filename: "a.vtt", content: "WEBVTT\n" }),
      setCutThreshold: (t) => ({ ok: true, cutThreshold: t }),
    },
    { doc: { modelContext: fakeMc }, nav: {} },
  );
  assert.deepEqual(registeredNames, ["list_keyframes", "export_webvtt", "set_cut_threshold"]);
  res.cleanup();
  assert.equal(res.controller.signal.aborted, true);
  assert.equal(unregistered.length, 3);
});

// ── 4. Static, Design System, Conformance & 1080x720 Thumbnail Contracts ─────

test("video-narrator satisfies app-shell, zero hex/innerHTML/pins, 3 reused workers, show-code, conformance, and 1080x720 thumbnail", () => {
  const dirEntries = readdirSync(DIR);
  assert.ok(!dirEntries.includes("worker.js"), "must reuse existing workers");
  for (const f of dirEntries) {
    assert.doesNotMatch(
      f,
      /\.(mp4|webm|mov|m4v|png|jpe?g|webp|avif|gif|wav|mp3|ogg)$/i,
      `must NOT bundle unledgered media file inside showcases/video-narrator/: ${f}`,
    );
  }

  const files = [
    "index.html",
    "styles.css",
    "app.js",
    "narrator-core.mjs",
    "manifest.webmanifest",
    "icon.svg",
  ].map((f) => [f, readFileSync(join(DIR, f), "utf8")]);

  for (const [name, src] of files) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex`);
    assert.doesNotMatch(src, /\b999px\b/, `${name} must not use 999px pill radii`);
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
    html.indexOf('class="studio-workspace"') < html.indexOf("<div data-model-pack></div>"),
    "Main video narration workspace must appear above Model Pack",
  );
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf("vn-stage-cards"),
    "Pack Bar must sit above .vn-stage-cards",
  );
  assert.doesNotMatch(html, /class="studio-pills"/, "Header must stay calm without pill cluster");
  assert.match(html, /<link rel="manifest" href="manifest\.webmanifest" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/video-narrator\/" \/>/,
  );
  assert.match(html, /https:\/\/narrator\.webai\.show\//);
  assert.match(html, /kind="descriptions"/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.doesNotMatch(html, /type="file"[^>]*\bhidden\b/);
  for (const id of ["runPipelineBtn", "detectShotsBtn", "captionAllBtn", "narrateAllBtn"]) {
    const tag = html.match(new RegExp(`<button\\b[^>]*id="${id}"[^>]*>`))?.[0] || "";
    assert.ok(tag, `Missing #${id}`);
    assert.doesNotMatch(tag, /\bdisabled\b/, `#${id} must start enabled on fresh visit`);
  }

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
  assert.match(js, /modelId:\s*"onnx-community\/dinov3-vits16-pretrain-lvd1689m-ONNX"/);
  assert.match(js, /modelId:\s*"Xenova\/vit-gpt2-image-captioning"/);
  assert.match(js, /modelId:\s*"KittenML\/kitten-tts-nano-0\.8-int8"/);
  assert.match(js, /tuckIndividual:\s*true/);
  assert.doesNotMatch(js, /tuckIndividual:\s*false/);
  assert.match(js, /\.\.\/\.\.\/models\/dinov3-vits16\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/vit-gpt2-captioning\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/kitten-tts-nano-0-8\/worker\.js/);
  assert.equal((js.match(/group: false/g) || []).length, 3);
  assert.match(js, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /s3ReleasedAt\s*=\s*-Infinity/);
  assert.match(js, /getSnapshot\?\.\(\)/);
  assert.match(js, /clearInputError/);
  assert.match(js, /createCamGuard/);
  assert.match(js, /triggerPrimaryAction/);
  assert.doesNotMatch(
    js,
    /stopPropagation\s*\(/,
    "drag/drop handlers must not call stopPropagation()",
  );
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage1)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage2)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.stage3)));
  assert.equal(DINOV3_MODEL_ID, "onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX");
  assert.equal(CAPTION_MODEL_ID, "Xenova/vit-gpt2-image-captioning");
  assert.equal(TTS_MODEL_ID, "KittenML/kitten-tts-nano-0.8-int8");
  assert.equal(DINOV3_SIZE_MB, 21.94);
  assert.equal(CAPTION_SIZE_MB, 250);
  assert.equal(TTS_SIZE_MB, 27.65);

  const css = files.find(([n]) => n === "styles.css")[1];
  assert.match(css, /\[hidden\]\s*\{[^}]*display:\s*none\s*!important/s);
  assert.doesNotMatch(css, /\.file-btn\s*\{[^}]*border:\s*[^;]*dashed/s);
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /@container studio/);
  assert.match(css, /scroll-snap-type:\s*x mandatory/);
  assert.match(css, /audio,\s*audio\[controls\]/);

  const manifest = JSON.parse(read("showcases/video-narrator/manifest.webmanifest"));
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.equal(manifest.icons?.[0]?.src, "icon.svg");
  assert.ok(manifest.file_handlers?.[0]?.accept?.["video/*"]?.includes(".mp4"));

  const suite = JSON.parse(read("showcases/video-narrator/conformance.json"));
  assert.deepEqual(validateSuite(suite), []);

  const critique = JSON.parse(read("showcases/video-narrator/_questions.json"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(critique.guidanceConsulted.length >= 5);

  const thumbPath = join(ROOT, "showcases/thumbs/video-narrator.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/video-narrator.webp missing");
  const [w, h] = webpSize(readFileSync(thumbPath));
  assert.equal(w, 1080, `Expected 1080px width, got ${w}`);
  assert.equal(h, 720, `Expected 720px height, got ${h}`);
  assert.ok(statSync(thumbPath).size < 150 * 1024, "Thumbnail must be < 150 KB");
});
