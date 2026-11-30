// Unit, kinematics, Air-Pinch dwell/scrub, ergonomic posture geometry, Theremin mapping,
// OWASP formula-safe CSV, MediaPipeStageClient lifecycle, createCamGuard, WebMCP,
// NON_LITERAL_STAGE_PATTERNS, and static/design-system contract tests for /showcases/motion-lab/.
// Browser-free & network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  computePinchMetrics,
  computePostureMetrics,
  computeThereminParams,
  escapeCsvCell,
  EXPORT_CSV_COLUMNS,
  extractBlendshapeScores,
  formatMotionCsv,
  formatMotionJson,
  getSamplePlateById,
  mapGestureAction,
  SAMPLE_PLATES,
  STAGE_FACE_SIZE_MB,
  STAGE_FACE_UPSTREAM,
  STAGE_GESTURE_SIZE_MB,
  STAGE_GESTURE_UPSTREAM,
  STAGE_HAND_SIZE_MB,
  STAGE_HAND_UPSTREAM,
  STAGE_POSE_SIZE_MB,
  STAGE_POSE_UPSTREAM,
  stepDwellController,
  TOTAL_PACK_SIZE_MB,
  validateMediaFile,
} from "../showcases/motion-lab/motion-core.mjs";
import {
  createCamGuard,
  isDisposedError,
  MediaPipeStageClient,
  registerMotionLabWebMcpTools,
  WORKER_URLS,
} from "../showcases/motion-lab/app.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/motion-lab");
const read = (p) => readFileSync(join(ROOT, p), "utf8");

function makeHandLandmarks({ thumbX = 0.5, thumbY = 0.5, indexX = 0.51, indexY = 0.5 } = {}) {
  const pts = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.7, z: 0 }));
  pts[0] = { x: 0.5, y: 0.85, z: 0 }; // wrist
  pts[9] = { x: 0.5, y: 0.65, z: 0 }; // middle MCP -> palmScale = 0.20
  pts[4] = { x: thumbX, y: thumbY, z: 0 };
  pts[8] = { x: indexX, y: indexY, z: 0 };
  return pts;
}

function makePoseLandmarks({
  earX = 0.5,
  earY = 0.2,
  leftShY = 0.35,
  rightShY = 0.35,
  hipsVisible = true,
} = {}) {
  const pts = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.95 }));
  pts[0] = { x: earX, y: earY, z: 0, visibility: 0.98 };
  pts[7] = { x: earX - 0.04, y: earY, z: 0, visibility: 0.95 };
  pts[8] = { x: earX + 0.04, y: earY, z: 0, visibility: 0.95 };
  pts[11] = { x: 0.42, y: leftShY, z: 0, visibility: 0.96 };
  pts[12] = { x: 0.58, y: rightShY, z: 0, visibility: 0.96 };
  pts[23] = { x: 0.44, y: 0.62, z: 0, visibility: hipsVisible ? 0.9 : 0.1 };
  pts[24] = { x: 0.56, y: 0.62, z: 0, visibility: hipsVisible ? 0.9 : 0.1 };
  return pts;
}

// ── 1. Sample Plates & Image Provenance ───────────────────────────────────────

test("SAMPLE_PLATES strictly reuse ledgered rights-cleared assets and match MediaPipe sizes", () => {
  const ledger = JSON.parse(read("image-provenance/ledger.json"));
  const byPath = new Map();
  for (const e of ledger.entries) {
    for (const p of e.paths || []) byPath.set(p, e);
  }

  assert.equal(STAGE_HAND_SIZE_MB, 8);
  assert.equal(STAGE_FACE_SIZE_MB, 4);
  assert.equal(STAGE_POSE_SIZE_MB, 10);
  assert.equal(STAGE_GESTURE_SIZE_MB, 8);
  assert.equal(TOTAL_PACK_SIZE_MB, 30);
  assert.ok(SAMPLE_PLATES.length >= 6);
  assert.equal(getSamplePlateById("hands-pinch")?.kind, "image");
  assert.equal(getSamplePlateById("calibration-rig")?.kind, "procedural");
  assert.equal(getSamplePlateById("missing"), null);

  for (const plate of SAMPLE_PLATES) {
    if (plate.kind !== "image") continue;
    assert.ok(existsSync(join(ROOT, plate.repoPath)), `missing sample asset: ${plate.repoPath}`);
    const entry = byPath.get(plate.repoPath);
    assert.ok(entry, `unledgered sample asset: ${plate.repoPath}`);
    assert.equal(entry.rightsCleared, true);
    assert.equal(Boolean(entry.depictsPeople), plate.depictsPeople);
  }
});

// ── 2. Air-Pinch Kinematics & Dwell / Scrub State Machine ─────────────────────

test("computePinchMetrics, stepDwellController, and mapGestureAction behave deterministically", () => {
  const pinched = computePinchMetrics(
    makeHandLandmarks({ thumbX: 0.5, thumbY: 0.5, indexX: 0.52, indexY: 0.5 }),
  );
  assert.equal(pinched.detected, true);
  assert.equal(pinched.isPinching, true);
  assert.ok(pinched.pinchRatio < 0.36);

  const open = computePinchMetrics(
    makeHandLandmarks({ thumbX: 0.4, thumbY: 0.5, indexX: 0.62, indexY: 0.5 }),
    { wasPinching: false },
  );
  assert.equal(open.isPinching, false);
  assert.ok(open.aperture > 0.5);

  const mirrored = computePinchMetrics(
    makeHandLandmarks({ thumbX: 0.2, thumbY: 0.4, indexX: 0.22, indexY: 0.4 }),
    { mirror: true },
  );
  assert.ok(mirrored.cursor.x > 0.75);

  const targets = [
    { id: "btnA", kind: "button", rect: { left: 0.1, top: 0.1, right: 0.4, bottom: 0.4 } },
    { id: "sliderA", kind: "slider", rect: { left: 0.1, top: 0.7, right: 0.9, bottom: 0.9 } },
  ];

  // Dwell progression & trigger
  let s = stepDwellController(null, {
    cursor: { x: 0.25, y: 0.25 },
    isPinching: false,
    targets,
    nowMs: 1000,
    dwellMs: 600,
  });
  assert.equal(s.hoveredId, "btnA");
  assert.equal(s.event, null);

  s = stepDwellController(s.state, {
    cursor: { x: 0.25, y: 0.25 },
    isPinching: false,
    targets,
    nowMs: 1300,
    dwellMs: 600,
  });
  assert.equal(s.dwellProgress, 0.5);
  assert.equal(s.event, null);

  s = stepDwellController(s.state, {
    cursor: { x: 0.25, y: 0.25 },
    isPinching: false,
    targets,
    nowMs: 1650,
    dwellMs: 600,
  });
  assert.deepEqual(s.event, { type: "dwell-click", targetId: "btnA" });

  // Pinch scrub on slider
  const scrub = stepDwellController(null, {
    cursor: { x: 0.5, y: 0.8 },
    isPinching: true,
    targets,
    nowMs: 2000,
  });
  assert.equal(scrub.event.type, "pinch-scrub");
  assert.equal(scrub.event.targetId, "sliderA");
  assert.ok(Math.abs(scrub.event.value - 0.5) < 1e-6);

  assert.equal(mapGestureAction("Thumb_Up")?.action, "log-snapshot");
  assert.equal(mapGestureAction("Open_Palm")?.action, "toggle-mute");
  assert.equal(mapGestureAction("None"), null);
});

// ── 3. Ergonomic Posture & Theremin Blendshape Mapping ────────────────────────

test("computePostureMetrics and computeThereminParams compute accurate angles and audio params", () => {
  const upright = computePostureMetrics(makePoseLandmarks({ earX: 0.5, earY: 0.18 }));
  assert.equal(upright.detected, true);
  assert.equal(upright.tier, "good");
  assert.ok(upright.score >= 95);
  assert.equal(upright.hipsVisible, true);

  const slumped = computePostureMetrics(
    makePoseLandmarks({
      earX: 0.65,
      earY: 0.25,
      leftShY: 0.32,
      rightShY: 0.39,
      hipsVisible: false,
    }),
  );
  assert.equal(slumped.detected, true);
  assert.equal(slumped.tier, "bad");
  assert.equal(slumped.hipsVisible, false);
  assert.equal(slumped.torsoLeanDeg, null);
  assert.ok(slumped.neckInclinationDeg > 28);
  assert.ok(Math.abs(slumped.shoulderTiltDeg) > 10);

  const insufficient = computePostureMetrics([]);
  assert.equal(insufficient.detected, false);
  assert.equal(insufficient.tier, "insufficient");

  const blendshapes = [
    {
      categories: [
        { categoryName: "jawOpen", score: 0.6 },
        { categoryName: "browInnerUp", score: 0.5 },
        { categoryName: "mouthSmileLeft", score: 0.8 },
        { categoryName: "mouthSmileRight", score: 0.6 },
      ],
    },
  ];
  const bs = extractBlendshapeScores(blendshapes);
  assert.equal(bs.jawOpen, 0.6);
  assert.equal(bs.mouthSmile, 0.7);

  const th = computeThereminParams({
    handLandmarks: makeHandLandmarks({ thumbX: 0.42, thumbY: 0.3, indexX: 0.58, indexY: 0.3 }),
    blendshapes,
    scaleMode: "pentatonic",
  });
  assert.equal(th.active, true);
  assert.ok(th.frequencyHz > 400);
  assert.ok(th.cutoffHz > 1500);
  assert.ok(th.vibratoDepthHz > 10);
});

// ── 4. Media File Validation & OWASP Formula-Safe Exports ─────────────────────

test("validateMediaFile, escapeCsvCell, formatMotionCsv, and formatMotionJson are safe", () => {
  assert.equal(
    validateMediaFile({ name: "clip.mp4", type: "video/mp4", size: 1024 }).kind,
    "video",
  );
  assert.equal(
    validateMediaFile({ name: "pose.webp", type: "image/webp", size: 2048 }).kind,
    "image",
  );
  assert.equal(validateMediaFile({ name: "empty.png", type: "image/png", size: 0 }).ok, false);
  assert.equal(validateMediaFile({ name: "notes.txt", type: "text/plain", size: 100 }).ok, false);

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("  +SUM(A1)"), "'  +SUM(A1)");
  assert.equal(escapeCsvCell("\t-1"), "'\t-1");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  assert.equal(formatMotionCsv([]), `${EXPORT_CSV_COLUMNS.join(",")}\r\n`);
  const csv = formatMotionCsv([
    {
      timestampIso: "2026-11-29T00:00:00Z",
      sourcePlate: '=HYPERLINK("http://evil")',
      gesture: "Thumb_Up",
      pinchRatio: 0.31,
      neckInclinationDeg: 11.2,
      shoulderTiltDeg: 1.5,
      torsoLeanDeg: 2.0,
      postureScore: 98,
      postureTier: "good",
      thereminHz: 440,
      thereminNote: "A4",
      latencyMs: 16,
    },
  ]);
  assert.match(csv, /"'=HYPERLINK\(""http:\/\/evil""\)"/);

  const json = JSON.parse(
    formatMotionJson({
      sourcePlate: "Yoga Alignment",
      sourceKind: "image",
      entries: [],
    }),
  );
  assert.equal(json.pipeline.hand.upstreamModel, STAGE_HAND_UPSTREAM);
  assert.equal(json.pipeline.face.upstreamModel, STAGE_FACE_UPSTREAM);
  assert.equal(json.pipeline.pose.upstreamModel, STAGE_POSE_UPSTREAM);
  assert.equal(json.pipeline.gesture.upstreamModel, STAGE_GESTURE_UPSTREAM);
  for (const k of ["hand", "face", "pose", "gesture"]) {
    assert.equal("model" in json.pipeline[k], false);
  }
});

// ── 5. MediaPipeStageClient, createCamGuard & WebMCP Registration ─────────────

test("MediaPipeStageClient coalesces load, transfers bitmaps, closes on error, and disposes cleanly", async () => {
  const created = [];
  const client = new MediaPipeStageClient({
    stageId: "hand",
    label: "Test Hand",
    workerUrl: WORKER_URLS.hand,
    clientFactory: () => {
      const fake = {
        ready: Promise.resolve(),
        calls: [],
        terminated: false,
        async request(method, payload, opts) {
          this.calls.push({ method, payload, opts });
          if (method === "load") return { result: { delegate: "CPU" } };
          if (method === "detect") return { result: { landmarks: [], delegate: "CPU" } };
          return { result: null };
        },
        async terminate() {
          this.terminated = true;
        },
      };
      created.push(fake);
      return fake;
    },
  });

  const [l1, l2] = [client.load(), client.load()];
  await Promise.all([l1, l2]);
  assert.equal(created.length, 1);
  assert.equal(created[0].calls.filter((c) => c.method === "load").length, 1);

  let closed = false;
  const fakeBitmap = {
    close() {
      closed = true;
    },
  };
  await client.detectBitmap(fakeBitmap, { mode: "VIDEO", tsMs: 100 });
  assert.equal(created[0].calls[1].opts.channel, "live");
  assert.deepEqual(created[0].calls[1].opts.transfer, [fakeBitmap]);

  const prevSeq = client.disposeSeq;
  await client.dispose("Released");
  assert.equal(client.disposeSeq, prevSeq + 1);
  assert.equal(created[0].terminated, true);

  let closedAfterDispose = false;
  await assert.rejects(
    client.detectBitmap({
      close() {
        closedAfterDispose = true;
      },
    }),
    (err) => isDisposedError(err),
  );
  assert.equal(closedAfterDispose, true);
  assert.equal(closed, false);
});

test("createCamGuard aborts stale getUserMedia, stops tracks on play() reject, and cleans on pagehide", async () => {
  const listeners = new Map();
  const win = {
    addEventListener(type, fn) {
      listeners.set(type, fn);
    },
    removeEventListener(type, fn) {
      if (listeners.get(type) === fn) listeners.delete(type);
    },
  };
  const makeStream = () => {
    const track = {
      stopped: false,
      stop() {
        this.stopped = true;
      },
    };
    return { track, getTracks: () => [track] };
  };

  let resolveSlow;
  const slowStream = makeStream();
  const g1 = createCamGuard({
    win,
    getUserMedia: () => new Promise((r) => (resolveSlow = r)),
  });
  const pending = g1.start({ srcObject: null, play: async () => {} });
  g1.stop();
  resolveSlow(slowStream);
  const res = await pending;
  assert.equal(res.aborted, true);
  assert.equal(slowStream.track.stopped, true);

  const failStream = makeStream();
  const g2 = createCamGuard({ win, getUserMedia: async () => failStream });
  await assert.rejects(
    g2.start({
      srcObject: null,
      play: async () => {
        throw new Error("play rejected");
      },
    }),
    /play rejected/,
  );
  assert.equal(failStream.track.stopped, true);

  const okStream = makeStream();
  const g3 = createCamGuard({ win, getUserMedia: async () => okStream });
  const r3 = await g3.start({ srcObject: null, play: async () => {} });
  assert.equal(r3.aborted, false);
  listeners.get("pagehide")?.();
  assert.equal(okStream.track.stopped, true);
});

test("registerMotionLabWebMcpTools uses 2-arg registerTool({ signal }) and cleans up on abort", () => {
  const unregistered = [];
  const fakeMc = {
    registerTool(def, opts) {
      assert.ok(opts && opts.signal, "must pass { signal } as 2nd argument");
      assert.ok(def.name.startsWith("motion_lab_"));
    },
    unregisterTool(name) {
      unregistered.push(name);
    },
  };
  const res = registerMotionLabWebMcpTools(
    {
      getSnapshot: () => ({ ok: true }),
      selectPlate: async () => ({ ok: true }),
      runActiveFrame: async () => ({ ok: true }),
      buildExport: () => ({ filename: "a.csv", content: "" }),
    },
    { nav: { modelContext: fakeMc } },
  );
  assert.equal(res.registered.length, 4);
  res.cleanup();
  assert.equal(res.controller.signal.aborted, true);
  assert.equal(unregistered.length, 4);
});

// ── 6. Static, NON_LITERAL_STAGE_PATTERNS, Design System & Manifest Contracts ─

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

test("motion-lab satisfies app-shell, NON_LITERAL_STAGE_PATTERNS, design tokens, show-code, manifest, and thumbnail", () => {
  const files = [
    "index.html",
    "styles.css",
    "app.js",
    "worker.js",
    "motion-core.mjs",
    "manifest.webmanifest",
    "icon.svg",
  ].map((f) => [f, readFileSync(join(DIR, f), "utf8")]);

  for (const [name, src] of files) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex colours`);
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
      `${name} must not pin transformers CDN version`,
    );
    assert.doesNotMatch(src, /onnxruntime-web@/, `${name} must not pin ORT CDN version`);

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
  assert.match(html, /<nav class="studio-brand crumbs" aria-label="Breadcrumb">/);
  assert.match(html, /<main id="content" tabindex="-1">/);
  assert.match(html, /<div data-model-pack><\/div>/);
  assert.match(html, /<link rel="manifest" href="manifest\.webmanifest" \/>/);
  assert.match(
    html,
    /<link rel="canonical" href="https:\/\/webai\.show\/showcases\/motion-lab\/" \/>/,
  );
  assert.match(html, /https:\/\/motion\.webai\.show/);
  assert.match(html, /<footer class="byline">[\s\S]*<a href="\.\.\/\.\.\/">Web AI Showcase<\/a>/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(html, /accept="image\/\*,\s*video\/\*"/);
  assert.doesNotMatch(html, /type="file"[^>]*\bhidden\b/);
  const runAllTag = html.match(/<button\b[^>]*id="runAllBtn"[^>]*>/)?.[0] || "";
  assert.ok(runAllTag, "Missing #runAllBtn");
  assert.doesNotMatch(runAllTag, /\bdisabled\b/, "#runAllBtn must start enabled on fresh visit");
  assert.match(
    html,
    /<link\b[^>]*rel="icon"[^>]*href="data:image\/svg\+xml,<svg xmlns='http:\/\/www\.w3\.org\/2000\/svg'/,
  );

  const blocks = [
    ...html.matchAll(/<details\s+class="show-code"([\s\S]*?)>\s*<summary>([\s\S]*?)<\/summary>/g),
  ];
  assert.ok(blocks.length >= 6);
  const summaries = new Set();
  for (const [, attrs, summary] of blocks) {
    assert.match(summary, /^Show the code — /);
    assert.ok(!summaries.has(summary));
    summaries.add(summary);
    const src = /data-src="\.\/([^"]+)"/.exec(attrs)[1];
    const [a, b] = /data-lines="(\d+)-(\d+)"/.exec(attrs).slice(1).map(Number);
    const fnName = /— (\w+)(\(\))?"/.exec(/data-label="([^"]+)"/.exec(attrs)[0])[1];
    const file = readFileSync(join(DIR, src), "utf8");
    assert.deepEqual([a, b], functionRange(file, fnName), `${src} ${fnName} data-lines`);
  }

  const js = files.find(([n]) => n === "app.js")[1];
  assert.equal((js.match(/group: false/g) || []).length, 4);
  assert.match(js, /\.subscribe\(/);
  assert.match(js, /getSnapshot\?\.\(\)/);
  assert.match(js, /operation [!=]== "releasing"/);
  assert.match(js, /packTeardownSeen/);
  assert.match(js, /triggerPrimaryAction/);
  assert.match(js, /resolveTokenRgb/);
  assert.match(js, /capture:\s*true/);
  assert.match(js, /e\.defaultPrevented/);
  assert.match(js, /documentPictureInPicture/);
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.hand)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.face)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.pose)));
  assert.ok(existsSync(fileURLToPath(WORKER_URLS.gesture)));

  const css = files.find(([n]) => n === "styles.css")[1];
  assert.match(css, /\[hidden\]\s*\{[^}]*display:\s*none\s*!important/s);
  assert.doesNotMatch(css, /\.file-btn\s*\{[^}]*border:\s*[^;]*dashed/s);
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /@container studio/);

  const manifest = JSON.parse(read("showcases/motion-lab/manifest.webmanifest"));
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.equal(manifest.icons?.[0]?.src, "icon.svg");
  assert.ok(manifest.file_handlers?.[0]?.accept?.["image/*"]?.includes(".png"));
  assert.ok(manifest.file_handlers?.[0]?.accept?.["video/*"]?.includes(".mp4"));

  const thumbPath = join(ROOT, "showcases/thumbs/motion-lab.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/motion-lab.webp missing");
  const [w, h] = webpSize(readFileSync(thumbPath));
  assert.equal(Math.round((w / h) * 100), 150, `Expected 3:2 thumbnail, got ${w}x${h}`);
  assert.ok(statSync(thumbPath).size < 150 * 1024, "Thumbnail must be < 150 KB");
});
