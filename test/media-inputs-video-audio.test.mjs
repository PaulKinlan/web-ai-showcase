import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";

const ROOT = process.cwd();

const VIDEO_ROUTES = [
  "models/smolvlm2-video/index.html",
  "models/smolvlm2-video/basics/index.html",
  "models/smolvlm2-video/practical/index.html",
  "models/smolvlm2-video/wild/index.html",
  "models/smolvlm2-video/multi-model/index.html",
];

const AUDIO_ROUTES = [
  "models/speaker-diarization/basics/index.html",
  "models/speaker-diarization/multi-model/index.html",
  "models/speaker-diarization/wild/index.html",
  "models/speech-commands/basics/index.html",
  "models/speech-commands/practical/index.html",
  "models/speech-commands/wild/index.html",
  "models/speech-commands/multi-model/index.html",
  "models/speaker-verification/basics/index.html",
  "models/speaker-verification/practical/index.html",
  "models/speaker-verification/wild/index.html",
  "models/speaker-verification/multi-model/index.html",
  "models/gtcrn-speech-enhancement/basics/index.html",
  "models/gtcrn-speech-enhancement/multi-model/index.html",
  "models/gtcrn-speech-enhancement/wild/index.html",
  "models/music-source-separation/basics/index.html",
  "models/music-source-separation/multi-model/index.html",
  "models/music-source-separation/wild/index.html",
  "models/smart-turn-v3/basics/index.html",
  "models/smart-turn-v3/wild/index.html",
  "models/mms-forced-alignment/basics/index.html",
  "models/mms-forced-alignment/wild/index.html",
  "models/moonshine-asr/wild/index.html",
  "models/wav2vec2-asr/wild/index.html",
  "models/distil-whisper-asr/wild/index.html",
  "models/ast-audio-classification/practical/index.html",
  "models/ast-audio-classification/wild/index.html",
  "models/pitch-detection/practical/index.html",
  "models/pitch-detection/wild/index.html",
  "models/silero-vad/wild/index.html",
  "models/spoken-language-id/wild/index.html",
  "models/moonshine-streaming-small/basics/index.html",
  "models/parakeet-ctc-0-6b/basics/index.html",
];

const ALL_ROUTES = [...VIDEO_ROUTES, ...AUDIO_ROUTES];

function readRoute(rel) {
  return fs.readFileSync(path.join(ROOT, rel), "utf8");
}

function getAddedDiffLines(rel) {
  let diff = "";
  try {
    diff = execFileSync("git", ["diff", "HEAD", "--", rel], {
      cwd: ROOT,
      encoding: "utf8",
    });
    if (!diff.trim()) {
      diff = execFileSync("git", ["diff", "HEAD~1", "HEAD", "--", rel], {
        cwd: ROOT,
        encoding: "utf8",
      });
    }
  } catch {
    return [];
  }
  return diff
    .split("\n")
    .filter((l) => l.startsWith("+") && !l.startsWith("+++"))
    .map((l) => l.slice(1));
}

function extractModelIds(html) {
  return [...html.matchAll(/modelId:\s*["']([^"']+)["']/g)].map((m) => m[1]);
}

function extractShowCodeRefs(html) {
  const refs = [];
  const tagRe = /<details\b[^>]*class=["'][^"']*show-code[^"']*["'][^>]*>/gi;
  for (const m of html.matchAll(tagRe)) {
    const tag = m[0];
    const src = tag.match(/data-src=["']([^"']+)["']/)?.[1] || null;
    const lines = tag.match(/data-lines=["']([^"']+)["']/)?.[1] || null;
    refs.push({ src, lines });
  }
  return refs;
}

test("video routes have real video file picker, drag-drop, webcam capture, _startGen, and pagehide cleanup", () => {
  for (const rel of VIDEO_ROUTES) {
    const html = readRoute(rel);
    assert.match(
      html,
      /<input\b[^>]*type=["']file["'][^>]*accept=["']video\/\*["']|<input\b[^>]*accept=["']video\/\*["'][^>]*type=["']file["']/,
      `${rel}: missing <input type="file" accept="video/*">`,
    );
    assert.match(html, /addEventListener\(["']drop["']/, `${rel}: missing drag-and-drop drop handler`);
    assert.match(html, /getUserMedia\s*\(/, `${rel}: missing user-initiated webcam getUserMedia`);
    assert.match(html, /_startGen/, `${rel}: missing _startGen pending-getUserMedia abort guard`);
    assert.match(html, /pagehide/, `${rel}: missing pagehide track cleanup`);
    assert.match(html, /media-rationale/, `${rel}: missing local-only privacy rationale`);
    assert.match(html, /min-block-size:\s*(?:4[4-9]|[5-9]\d)px/, `${rel}: missing >=44px tap target styling`);
    assert.doesNotMatch(html, /\.media-sr-only\{[^}]*inline-size:\s*1px/, `${rel}: must not use 1px focusable file input`);
  }
});

test("audio routes have real audio file picker, drag-drop, mic capture/listener, and pagehide cleanup", () => {
  for (const rel of AUDIO_ROUTES) {
    const html = readRoute(rel);
    assert.match(
      html,
      /<input\b[^>]*type=["']file["'][^>]*accept=["']audio\/\*["']|<input\b[^>]*accept=["']audio\/\*["'][^>]*type=["']file["']/,
      `${rel}: missing <input type="file" accept="audio/*">`,
    );
    assert.match(html, /addEventListener\(["']drop["']/, `${rel}: missing drag-and-drop drop handler`);
    assert.match(
      html,
      /getUserMedia|MicRecorder|LiveListener|LiveMic|createMicRecorder/,
      `${rel}: missing mic capture or live listener affordance`,
    );
    assert.match(html, /pagehide/, `${rel}: missing pagehide track cleanup`);
    assert.match(html, /media-rationale/, `${rel}: missing local-only privacy rationale`);
    assert.match(html, /min-block-size:\s*(?:4[4-9]|[5-9]\d)px/, `${rel}: missing >=44px tap target styling`);
    assert.doesNotMatch(html, /\.media-sr-only\{[^}]*inline-size:\s*1px/, `${rel}: must not use 1px focusable file input`);
  }
});

test("zero .innerHTML and zero raw hex introduced in added lines", () => {
  for (const rel of ALL_ROUTES) {
    const added = getAddedDiffLines(rel);
    for (const line of added) {
      assert.ok(!/\.innerHTML\s*=/.test(line), `${rel}: introduced .innerHTML in line: ${line}`);
      assert.ok(
        !/#[0-9a-fA-F]{3,8}\b/.test(line),
        `${rel}: introduced raw hex color in line: ${line}`,
      );
    }
  }
});

test("literal modelId strings remain intact and unchanged vs HEAD", () => {
  for (const rel of ALL_ROUTES) {
    const current = readRoute(rel);
    let headHtml = "";
    try {
      headHtml = execFileSync("git", ["show", `HEAD:${rel}`], {
        cwd: ROOT,
        encoding: "utf8",
      });
    } catch {
      continue;
    }
    const beforeIds = extractModelIds(headHtml);
    const afterIds = extractModelIds(current);
    assert.deepEqual(afterIds, beforeIds, `${rel}: modelId mismatch (${beforeIds} -> ${afterIds})`);
  }
});

test("Show the code data-lines boundaries remain valid and unchanged", () => {
  for (const rel of ALL_ROUTES) {
    const html = readRoute(rel);
    const refs = extractShowCodeRefs(html);
    for (const { src, lines } of refs) {
      assert.ok(src && lines, `${rel}: incomplete show-code data-src/data-lines`);
      const localRel = src.replace(/^\/web-ai-showcase\//, "");
      const targetPath = path.join(ROOT, localRel);
      assert.ok(fs.existsSync(targetPath), `${rel}: show-code target missing: ${localRel}`);
      const lineCount = fs.readFileSync(targetPath, "utf8").split("\n").length;
      const m = lines.match(/^(\d+)-(\d+)$/);
      assert.ok(m, `${rel}: malformed data-lines="${lines}"`);
      const start = Number(m[1]);
      const end = Number(m[2]);
      assert.ok(
        start >= 1 && end >= start && end <= lineCount,
        `${rel}: data-lines="${lines}" out of bounds for ${localRel} (${lineCount} lines)`,
      );
    }
  }
});

test("no inline script syntax errors across all touched routes", () => {
  for (const rel of ALL_ROUTES) {
    const html = readRoute(rel);
    const scripts = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)]
      .map((m) => m[1])
      .filter((code) => code.trim().length > 0);
    assert.ok(scripts.length >= 1, `${rel}: expected at least one inline module script`);
    for (const code of scripts) {
      // Check balanced braces/syntax via Node vm.Script? Module syntax uses import/export, so check with node --input-type=module --check
      execFileSync(process.execPath, ["--input-type=module", "--check"], {
        input: code,
        cwd: ROOT,
        encoding: "utf8",
      });
    }
  }
});
