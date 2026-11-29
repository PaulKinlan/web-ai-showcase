#!/usr/bin/env node
// Route-complete speech-separation acceptance across all 5 published routes × desktop/mobile.
// Advertised stages driven for real:
//   welcomyou/convtasnet-libri2mix-16k-onnx (all 5 routes — ConvTasNet 2-speaker separation, fp32 WASM)
//   onnx-community/moonshine-base-ONNX      (multi-model/ — Moonshine Base ASR on raw + s1 + s2, q8)
// Overview preserves the consumer-only upload contract with microphone permission denied and uses
// a temporary validator-generated two-source WAV fixture (never bundled or offered in the UI).
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  assertHeadUnchanged,
  captureHeadCommit,
  CDP,
  closePage,
  DESKTOP,
  launchChrome,
  MOBILE,
  openPage,
  printAcceptanceSummary,
  repoRoot,
  setViewport,
  startServer,
} from "./browser.mjs";

const WRITE_RUN = process.argv.includes("--write-run");
const FAMILY = "models/speech-separation";
const VALIDATOR_REL = "scripts/validate-speech-separation.mjs";
const RUN_RECORD = join(repoRoot, FAMILY, "acceptance-run.json");
const PROFILE_DIR = mkdtempSync(join(tmpdir(), "speech-separation-acceptance-profile-"));
const DOWNLOAD_DIR = join(PROFILE_DIR, "downloads");
const FIXTURE_DIR = mkdtempSync(join(tmpdir(), "speech-separation-lawful-test-audio-"));
const FIXTURE = join(FIXTURE_DIR, "validator-generated-two-source.wav");
const STAGE_CONVTASNET = "welcomyou/convtasnet-libri2mix-16k-onnx";
const STAGE_MOONSHINE = "onnx-community/moonshine-base-ONNX";
const ROUTES = {
  overview: "models/speech-separation/",
  basics: "models/speech-separation/basics/",
  practical: "models/speech-separation/practical/",
  wild: "models/speech-separation/wild/",
  "multi-model": "models/speech-separation/multi-model/",
};
const VIEWPORTS = { desktop: DESKTOP, mobile: MOBILE };
const EXPECTED_CHECKS_PER_CELL = 6;
const EXPECTED_CELLS = Object.keys(ROUTES).length * Object.keys(VIEWPORTS).length;
const EXPECTED_TOTAL_CHECKS = EXPECTED_CELLS * EXPECTED_CHECKS_PER_CELL;
const SR = 16_000;

if (WRITE_RUN) rmSync(RUN_RECORD, { force: true });
mkdirSync(DOWNLOAD_DIR, { recursive: true });

function writeSyntheticMixture(path) {
  const seconds = 2;
  const samples = SR * seconds;
  const bytes = Buffer.alloc(44 + samples * 2);
  bytes.write("RIFF", 0);
  bytes.writeUInt32LE(36 + samples * 2, 4);
  bytes.write("WAVEfmt ", 8);
  bytes.writeUInt32LE(16, 16);
  bytes.writeUInt16LE(1, 20);
  bytes.writeUInt16LE(1, 22);
  bytes.writeUInt32LE(SR, 24);
  bytes.writeUInt32LE(SR * 2, 28);
  bytes.writeUInt16LE(2, 32);
  bytes.writeUInt16LE(16, 34);
  bytes.write("data", 36);
  bytes.writeUInt32LE(samples * 2, 40);
  for (let i = 0; i < samples; i++) {
    const t = i / SR;
    const fade = Math.min(1, i / 400, (samples - i) / 400);
    const sourceA = (Math.sin(2 * Math.PI * 173 * t) + 0.35 * Math.sin(2 * Math.PI * 346 * t)) *
      (0.55 + 0.35 * Math.sin(2 * Math.PI * 2.3 * t));
    const sourceB = (Math.sin(2 * Math.PI * 281 * t) + 0.3 * Math.sin(2 * Math.PI * 843 * t)) *
      (0.55 + 0.35 * Math.sin(2 * Math.PI * 3.7 * t + 0.8));
    const value = Math.max(-1, Math.min(1, (sourceA + sourceB) * 0.28 * fade));
    bytes.writeInt16LE(Math.round(value * 32767), 44 + i * 2);
  }
  writeFileSync(path, bytes);
}
writeSyntheticMixture(FIXTURE);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const startCommit = captureHeadCommit(repoRoot);
const results = [];
let checks = 0;
let passed = 0;
let server;
let port;
let chrome;
let cdp;

function check(label, condition, detail = "") {
  checks++;
  if (condition) passed++;
  console.log(
    `${condition ? "PASS" : "FAIL"}  ${label}${detail ? ` — ${String(detail).slice(0, 280)}` : ""}`,
  );
  return condition;
}

async function evaluate(sessionId, expression, timeoutMs = 45_000) {
  const { result } = await cdp.send(
    "Runtime.evaluate",
    {
      expression:
        `(async()=>{try{return (${expression});}catch(error){return {__error:String(error?.message || error)};}})()`,
      awaitPromise: true,
      returnByValue: true,
    },
    sessionId,
    timeoutMs,
  );
  if (result?.value?.__error) throw new Error(result.value.__error);
  return result?.value;
}

async function waitFor(sessionId, expression, deadlineMs, label, intervalMs = 1_000) {
  const started = Date.now();
  let nextLog = 0;
  while (Date.now() - started < deadlineMs) {
    try {
      if (await evaluate(sessionId, expression)) return;
    } catch (error) {
      if (Date.now() >= nextLog) {
        console.log(`  [${label}] poll: ${String(error.message).slice(0, 120)}`);
      }
    }
    if (Date.now() >= nextLog) {
      console.log(`  [${label}] waiting ${Math.round((Date.now() - started) / 1000)}s`);
      nextLog = Date.now() + 10_000;
    }
    await sleep(intervalMs);
  }
  throw new Error(`hard timeout after ${deadlineMs}ms: ${label}`);
}

async function ensureReady(sessionId, label, expectedLoaders) {
  const started = Date.now();
  let nextLog = 0;
  let clickedDownload = false;
  while (Date.now() - started < 12 * 60_000) {
    try {
      const snapshot = await evaluate(
        sessionId,
        `(() => {
          const loaders = [...document.querySelectorAll('.model-loader')];
          const pack = document.querySelector('.model-pack-bar');
          const packBtn = pack?.querySelector('.model-pack-primary');
          return {
            states: loaders.map((x) => x.dataset.state || ''),
            checks: loaders.map((x) => Number(x.dataset.localCheckMs)),
            details: loaders.map((x) => x.querySelector('.loader-detail')?.textContent?.trim() || ''),
            packState: pack ? (pack.dataset.packState || '') : null,
            packBtn: packBtn && !packBtn.hidden && !packBtn.disabled ? packBtn.textContent.trim() : null,
            buttons: loaders.flatMap((x) =>
              [...x.querySelectorAll('button')]
                .filter((b) => !b.disabled)
                .map((b) => b.textContent.trim())
            ),
          };
        })()`,
      );
      if (Date.now() >= nextLog) {
        console.log(
          `  [${label}] ${Math.round((Date.now() - started) / 1000)}s ${JSON.stringify(snapshot)}`,
        );
        nextLog = Date.now() + 10_000;
      }
      const allReady = snapshot.states.length === expectedLoaders &&
        snapshot.states.every((s) => s === "ready") &&
        (snapshot.packState === null || snapshot.packState === "ready");
      if (allReady) {
        if (clickedDownload) {
          await waitFor(
            sessionId,
            `[...document.querySelectorAll('.model-loader .loader-detail')].every((d) => /cached \\d{4}-\\d{2}-\\d{2}/.test(d.textContent || ''))`,
            8_000,
            `${label} validation record`,
            300,
          ).catch(() => {});
        }
        return { ...snapshot, clickedDownload };
      }
      const clickedNow = await evaluate(
        sessionId,
        `(() => {
          const pack = document.querySelector('.model-pack-bar');
          if (pack) {
            const packBtn = pack.querySelector('.model-pack-primary');
            if (packBtn && !packBtn.hidden && !packBtn.disabled &&
                /Download|Retry|Load all/i.test(packBtn.textContent || '')) {
              setTimeout(() => packBtn.click(), 0);
              return 1;
            }
            return 0;
          }
          const btns = [...document.querySelectorAll('.model-loader button')].filter((b) =>
            /Download|Retry|Re-download|Continue/i.test(b.textContent || '') && !b.disabled
          );
          setTimeout(() => btns.forEach((b) => b.click()), 0);
          return btns.length;
        })()`,
      );
      if (clickedNow > 0) clickedDownload = true;
    } catch (error) {
      if (Date.now() >= nextLog) {
        console.log(`  [${label}] poll: ${String(error.message).slice(0, 120)}`);
        nextLog = Date.now() + 10_000;
      }
    }
    await sleep(1_500);
  }
  throw new Error(`hard timeout after 720000ms: ${label} model preparation`);
}

async function attachWavFixture(sessionId, selector) {
  const doc = await cdp.send("DOM.getDocument", {}, sessionId, 10_000);
  const node = await cdp.send(
    "DOM.querySelector",
    { nodeId: doc.root.nodeId, selector },
    sessionId,
    10_000,
  );
  if (!node.nodeId) throw new Error(`missing file input ${selector}`);
  await cdp.send(
    "DOM.setFileInputFiles",
    { files: [FIXTURE], nodeId: node.nodeId },
    sessionId,
    10_000,
  );
  await evaluate(
    sessionId,
    `(() => {
      const el = document.querySelector(${JSON.stringify(selector)});
      el.dispatchEvent(new Event('change', { bubbles: true }));
      return true;
    })()`,
  );
}

async function exerciseOverview(sid, label, mark) {
  const initial = await evaluate(
    sid,
    `(async () => {
      const tblText = document.querySelector('.inside-table')?.textContent || '';
      const cards = [...document.querySelectorAll('.model-grid a.model-card')].map((a) => ({
        href: a.getAttribute('href'),
        title: (a.querySelector('h3')?.textContent || '').trim(),
        descLen: (a.querySelector('p')?.textContent || '').trim().length,
      }));
      return {
        instructions: /does not request camera or microphone permission/i.test(document.body.innerText),
        noBundledControl: !document.querySelector('#chips,[data-bundled-audio]'),
        status: document.getElementById('status')?.textContent || '',
        runDisabled: document.getElementById('separateBtn')?.disabled === true,
        outputsHidden: document.getElementById('sepOut')?.hidden === true,
        inputName: document.querySelector('label[for="file"]')?.textContent.trim() || '',
        permission: (await navigator.permissions.query({ name: 'microphone' })).state,
        insideTable: /ConvTasNet/.test(tblText) && /audio-to-audio/.test(tblText) &&
          /onnxruntime-web/.test(tblText) && /mixture/.test(tblText) && /sources/.test(tblText) &&
          /fp32/.test(tblText),
        cards,
      };
    })()`,
  );
  mark(
    "no-permission-default-and-see-inside-table",
    initial.instructions && initial.noBundledControl &&
      /No audio selected|ready.*Choose/i.test(initial.status) && initial.runDisabled &&
      initial.outputsHidden && /overlapping voices/i.test(initial.inputName) &&
      initial.permission === "denied" && initial.insideTable,
    JSON.stringify(initial),
  );
  mark(
    "ladder-cards-discoverable",
    initial.cards.length === 4 &&
      ["./basics/", "./practical/", "./wild/", "./multi-model/"].every((href, idx) =>
        initial.cards[idx]?.href === href && initial.cards[idx]?.title.length > 3 &&
        initial.cards[idx]?.descLen > 30
      ),
    JSON.stringify(initial.cards),
  );

  await attachWavFixture(sid, "#file");
  await waitFor(
    sid,
    `document.getElementById('separateBtn')?.disabled === false`,
    30_000,
    `${label} upload decode`,
  );
  await evaluate(sid, `(() => { document.getElementById('separateBtn').click(); return true; })()`);
  await waitFor(
    sid,
    `!document.getElementById('sepOut')?.hidden`,
    180_000,
    `${label} ConvTasNet separation`,
  );

  const evidence = await evaluate(
    sid,
    `(async () => {
      const M = await import('./separation.js');
      const decode = async (id) =>
        M.decodeTo16kMono(await (await fetch(document.getElementById(id).src)).arrayBuffer());
      const [mix, a, b] = await Promise.all([
        decode('mixAudio'),
        decode('s1Audio'),
        decode('s2Audio'),
      ]);
      const rms = (x) => Math.sqrt(x.reduce((s, v) => s + v * v, 0) / x.length);
      const diff = Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0) / a.length);
      return {
        mix: mix.length,
        a: a.length,
        b: b.length,
        rmsA: rms(a),
        rmsB: rms(b),
        diff,
        status: document.getElementById('status')?.textContent || '',
        insideWaves: document.getElementById('mixWave').width > 0 &&
          document.getElementById('s1Wave').width > 0 &&
          document.getElementById('s2Wave').width > 0,
      };
    })()`,
    45_000,
  );
  mark(
    `real-${STAGE_CONVTASNET}-two-track-inference-and-waves`,
    evidence.mix === SR * 2 && evidence.a === evidence.mix && evidence.b === evidence.mix &&
      evidence.rmsA > 0.001 && evidence.rmsB > 0.001 && evidence.diff > 0.001 &&
      /Separated into 2 speaker tracks/.test(evidence.status) && evidence.insideWaves,
    JSON.stringify(evidence),
  );
}

async function exerciseBasics(sid, label, mark) {
  await waitFor(
    sid,
    `!document.getElementById('btn-separate')?.disabled && /Separated in \\d+ ms/.test(document.getElementById('run-status')?.textContent || '') && document.getElementById('audio-s1')?.src?.startsWith('blob:') && document.getElementById('audio-s2')?.src?.startsWith('blob:')`,
    180_000,
    `${label} initial speech separation`,
  );
  const first = await evaluate(
    sid,
    `({
      perm: document.getElementById('m-perm')?.textContent || '',
      a: document.getElementById('m-a')?.textContent || '',
      b: document.getElementById('m-b')?.textContent || '',
      sdri: document.getElementById('m-sdri')?.textContent || '',
      alt: document.getElementById('m-alt')?.textContent || '',
      latency: document.getElementById('m-latency')?.textContent || '',
      badge1: document.getElementById('badge-s1')?.textContent || '',
      badge2: document.getElementById('badge-s2')?.textContent || '',
      errHidden: document.getElementById('err-status')?.hidden === true,
      waves: ['wave-a', 'wave-b', 'wave-mix', 'wave-s1', 'wave-s2'].every((id) =>
        (document.getElementById(id)?.width || 0) > 0
      ),
    })`,
  );
  mark(
    "real-speech-pair-pit-metrics",
    /^(Swapped|Straight) \(s1↔[AB], s2↔[AB]\)$/.test(first.perm) &&
      /^-?\d+\.\d+ dB · \|r\|=\d\.\d{2}$/.test(first.a) &&
      /^-?\d+\.\d+ dB · \|r\|=\d\.\d{2}$/.test(first.b) &&
      /^[+-]\d+\.\d+ dB$/.test(first.sdri) &&
      /^-?\d+\.\d+ dB \(wrong order\)$/.test(first.alt) &&
      /^\d+ ms · \d+\.\d{2}× RTF$/.test(first.latency) &&
      first.badge1.startsWith("Matched → Track ") &&
      first.badge2.startsWith("Matched → Track ") &&
      first.errHidden && first.waves,
    JSON.stringify(first),
  );

  // Exercise sliders and switch to the offline dual-voice formant preset for a fresh ConvTasNet run.
  await evaluate(
    sid,
    `(() => {
      const snr = document.getElementById('snr-slider');
      snr.value = '3';
      snr.dispatchEvent(new Event('input', { bubbles: true }));
      const dur = document.getElementById('dur-slider');
      dur.value = '2.5';
      dur.dispatchEvent(new Event('input', { bubbles: true }));
      return true;
    })()`,
  );
  await waitFor(
    sid,
    `document.getElementById('snr-out')?.textContent === '+3 dB' && /^2\\.5 s · SNR \\+3/.test(document.getElementById('mix-meta')?.textContent || '')`,
    15_000,
    `${label} slider rebuild`,
    300,
  );
  await evaluate(
    sid,
    `(() => { document.getElementById('preset-synth').click(); return true; })()`,
  );
  await waitFor(
    sid,
    `document.getElementById('preset-synth')?.getAttribute('aria-pressed') === 'true' && /Voice A/.test(document.getElementById('label-a')?.textContent || '') && !document.getElementById('btn-separate')?.disabled && /Separated in \\d+ ms/.test(document.getElementById('run-status')?.textContent || '') && /Voice/.test(document.getElementById('badge-s1')?.textContent || '')`,
    180_000,
    `${label} synth preset rerun`,
  );
  const synth = await evaluate(
    sid,
    `({
      pressed: document.getElementById('preset-synth')?.getAttribute('aria-pressed'),
      labelA: document.getElementById('label-a')?.textContent,
      badge1: document.getElementById('badge-s1')?.textContent,
      badge2: document.getElementById('badge-s2')?.textContent,
      sdri: document.getElementById('m-sdri')?.textContent,
      errHidden: document.getElementById('err-status')?.hidden === true,
    })`,
  );
  mark(
    "sliders-and-synth-preset-rerun",
    synth.pressed === "true" && /Voice A/.test(synth.labelA) &&
      /Voice/.test(synth.badge1) && /Voice/.test(synth.badge2) &&
      /^[+-]\d+\.\d+ dB$/.test(synth.sdri) && synth.errHidden,
    JSON.stringify(synth),
  );

  // Exercise Show-the-code toggles.
  await evaluate(
    sid,
    `(() => {
      for (const s of document.querySelectorAll('details.show-code > summary')) s.click();
      return document.querySelectorAll('details.show-code').length;
    })()`,
  );
  await waitFor(
    sid,
    `(() => {
      const blocks = [...document.querySelectorAll('details.show-code')];
      return blocks.length === 2 && blocks.every((d) => d.open && (d.querySelector('pre code')?.textContent?.trim().length || 0) > 50);
    })()`,
    20_000,
    `${label} show-code`,
    400,
  );
  const codeBlocks = await evaluate(
    sid,
    `[...document.querySelectorAll('details.show-code pre code')].map((el) => ({
      len: el.textContent.trim().length,
      hasWorker: /ensureLoaded/.test(el.textContent),
      hasPit: /computeSiSdr/.test(el.textContent) && /matchPermutation/.test(el.textContent),
      head: el.textContent.trim().slice(0, 60),
    }))`,
  );
  mark(
    "show-code-blocks-load-cleanly",
    codeBlocks.length === 2 && codeBlocks[0].hasWorker && codeBlocks[1].hasPit,
    JSON.stringify(codeBlocks),
  );
}

async function exercisePractical(sid, label, mark) {
  await waitFor(
    sid,
    `!document.getElementById('btn-play')?.disabled && !document.getElementById('btn-separate')?.disabled && /Split into 2 isolated stems/.test(document.getElementById('run-status')?.textContent || '')`,
    180_000,
    `${label} initial separation`,
  );
  const first = await evaluate(
    sid,
    `({
      dur: document.getElementById('m-dur')?.textContent || '',
      ms: document.getElementById('m-ms')?.textContent || '',
      corr: document.getElementById('m-corr')?.textContent || '',
      rms1: document.getElementById('rms-s1')?.textContent || '',
      rms2: document.getElementById('rms-s2')?.textContent || '',
      waveW: document.getElementById('dual-wave')?.width || 0,
      waveH: document.getElementById('dual-wave')?.height || 0,
      errHidden: document.getElementById('err-status')?.hidden === true,
    })`,
  );
  mark(
    "crosstalk-separation-and-dual-timeline",
    first.dur === "4.50 s" && /^\d+ ms$/.test(first.ms) &&
      /^\|r\| = \d+\.\d{3}$/.test(first.corr) &&
      /-?\d+\.\d+ dBFS/.test(first.rms1) && /-?\d+\.\d+ dBFS/.test(first.rms2) &&
      first.waveW > 0 && first.waveH > 0 && first.errHidden,
    JSON.stringify(first),
  );

  // Drive live console controls: Solo, Mute, Gain, Compare, and Web Audio synchronized playback.
  const consoleCheck = await evaluate(
    sid,
    `(async () => {
      document.getElementById('solo-1').click();
      const s1On = document.getElementById('solo-1').getAttribute('aria-pressed') === 'true';
      document.getElementById('solo-2').click();
      const s2Swapped = document.getElementById('solo-2').getAttribute('aria-pressed') === 'true' &&
        document.getElementById('solo-1').getAttribute('aria-pressed') === 'false';
      document.getElementById('solo-2').click();
      document.getElementById('mute-1').click();
      const m1On = document.getElementById('mute-1').getAttribute('aria-pressed') === 'true';
      document.getElementById('mute-1').click();
      const g1 = document.getElementById('gain-1');
      g1.value = '1.25';
      g1.dispatchEvent(new Event('input', { bubbles: true }));
      const g1Out = document.getElementById('gain-1-out').textContent;
      document.getElementById('btn-compare').click();
      const cmpOn = document.getElementById('btn-compare').getAttribute('aria-pressed') === 'true' &&
        /Raw unseparated mix/.test(document.getElementById('btn-compare').textContent);
      document.getElementById('btn-compare').click();
      document.getElementById('btn-play').click();
      await new Promise((r) => setTimeout(r, 180));
      const playingLabel = document.getElementById('btn-play').textContent;
      document.getElementById('btn-stop').click();
      const stoppedLabel = document.getElementById('btn-play').textContent;
      return { s1On, s2Swapped, m1On, g1Out, cmpOn, playingLabel, stoppedLabel };
    })()`,
  );
  mark(
    "solo-mute-gain-compare-and-playback",
    consoleCheck.s1On && consoleCheck.s2Swapped && consoleCheck.m1On &&
      consoleCheck.g1Out === "125%" && consoleCheck.cmpOn &&
      consoleCheck.playingLabel === "Pause" && consoleCheck.stoppedLabel === "Play synchronized",
    JSON.stringify(consoleCheck),
  );

  // Switch preset and also test real file upload + WAV export clicks.
  await evaluate(
    sid,
    `(() => { document.querySelector('[data-preset-id="dual-formant-synth"]').click(); return true; })()`,
  );
  await waitFor(
    sid,
    `document.getElementById('m-dur')?.textContent === '3.00 s' && !document.getElementById('btn-play')?.disabled && /Split into 2 isolated stems/.test(document.getElementById('run-status')?.textContent || '')`,
    180_000,
    `${label} synth preset rerun`,
  );
  await attachWavFixture(sid, "#file-input");
  await waitFor(
    sid,
    `document.getElementById('m-dur')?.textContent === '2.00 s' && !document.getElementById('btn-play')?.disabled && /Split into 2 isolated stems/.test(document.getElementById('run-status')?.textContent || '')`,
    180_000,
    `${label} uploaded file separation`,
  );
  const afterUploadAndExport = await evaluate(
    sid,
    `(() => {
      document.getElementById('dl-stereo-split').click();
      document.getElementById('dl-s1').click();
      document.getElementById('dl-custom-mix').click();
      return {
        label: document.getElementById('active-source-label')?.textContent || '',
        dur: document.getElementById('m-dur')?.textContent || '',
        errHidden: document.getElementById('err-status')?.hidden === true,
      };
    })()`,
  );
  mark(
    "preset-upload-and-wav-exports",
    /validator-generated-two-source\.wav/.test(afterUploadAndExport.label) &&
      afterUploadAndExport.dur === "2.00 s" && afterUploadAndExport.errHidden,
    JSON.stringify(afterUploadAndExport),
  );
}

async function exerciseWild(sid, label, mark) {
  await waitFor(
    sid,
    `!document.getElementById('btn-play')?.disabled && !document.getElementById('btn-separate')?.disabled && /Separated in \\d+ ms/.test(document.getElementById('run-status')?.textContent || '')`,
    180_000,
    `${label} initial separation`,
  );
  const first = await evaluate(
    sid,
    `({
      w: document.getElementById('room-canvas')?.width || 0,
      h: document.getElementById('room-canvas')?.height || 0,
      t1: document.getElementById('s1-telemetry')?.textContent || '',
      t2: document.getElementById('s2-telemetry')?.textContent || '',
      errHidden: document.getElementById('err-status')?.hidden === true,
    })`,
  );
  mark(
    "3d-room-canvas-and-initial-separation",
    first.w > 0 && first.h > 0 && /Azimuth -?\d+°/.test(first.t1) &&
      /Azimuth -?\d+°/.test(first.t2) && first.errHidden,
    JSON.stringify(first),
  );

  const controls = await evaluate(
    sid,
    `(async () => {
      document.querySelector('[data-layout="shoulder"]').click();
      const s1xShoulder = document.getElementById('s1-x').value;
      const s2yShoulder = document.getElementById('s2-y').value;
      const yaw = document.getElementById('head-yaw');
      yaw.value = '90';
      yaw.dispatchEvent(new Event('input', { bubbles: true }));
      const yawOut = document.getElementById('head-yaw-out').textContent;
      const t1Yaw = document.getElementById('s1-telemetry').textContent;
      document.querySelector('[data-spot="s1"]').click();
      const spotS1 = document.querySelector('[data-spot="s1"]').getAttribute('aria-pressed') === 'true';
      const t2Dimmed = document.getElementById('s2-telemetry').textContent;
      document.querySelector('[data-spot="both"]').click();
      const room = document.getElementById('room-canvas');
      room.focus();
      room.dispatchEvent(new KeyboardEvent('keydown', { key: '2', bubbles: true }));
      room.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }));
      const s2xAfterKey = document.getElementById('s2-x').value;
      document.getElementById('btn-ab').click();
      const flatOn = document.getElementById('btn-ab').getAttribute('aria-pressed') === 'true' &&
        /Flat Mono/.test(document.getElementById('btn-ab').textContent);
      document.getElementById('btn-ab').click();
      document.getElementById('btn-play').click();
      await new Promise((r) => setTimeout(r, 180));
      const playingLabel = document.getElementById('btn-play').textContent;
      const backendNote = document.getElementById('audio-backend-note').textContent;
      document.getElementById('btn-stop').click();
      const stoppedLabel = document.getElementById('btn-play').textContent;
      return {
        s1xShoulder,
        s2yShoulder,
        yawOut,
        t1Yaw,
        spotS1,
        t2Dimmed,
        s2xAfterKey,
        flatOn,
        playingLabel,
        backendNote,
        stoppedLabel,
      };
    })()`,
  );
  mark(
    "spatial-layouts-yaw-spotlight-keyboard-and-hrtf-playback",
    controls.s1xShoulder === "-0.4" && controls.s2yShoulder === "0.65" &&
      controls.yawOut === "+90°" && controls.t1Yaw !== first.t1 &&
      controls.spotS1 && controls.s2xAfterKey === "0.6" && controls.flatOn &&
      controls.playingLabel === "Pause 3D audio" &&
      /Web Audio/.test(controls.backendNote) &&
      controls.stoppedLabel === "Play 3D spatial audio",
    JSON.stringify(controls),
  );

  await evaluate(
    sid,
    `(() => { document.querySelector('[data-preset-id="dual-formant-synth"]').click(); return true; })()`,
  );
  await waitFor(
    sid,
    `!document.getElementById('btn-play')?.disabled && /Separated in \\d+ ms/.test(document.getElementById('run-status')?.textContent || '')`,
    180_000,
    `${label} synth preset rerun`,
  );
  const exported = await evaluate(
    sid,
    `(() => {
      document.getElementById('btn-export-wav').click();
      return {
        status: document.getElementById('run-status')?.textContent || '',
        errHidden: document.getElementById('err-status')?.hidden === true,
      };
    })()`,
  );
  mark(
    "synth-preset-rerun-and-spatial-wav-export",
    /Separated in \d+ ms/.test(exported.status) && exported.errHidden,
    JSON.stringify(exported),
  );
}

async function exerciseMultiModel(sid, label, mark) {
  await waitFor(
    sid,
    `/^Done — Stage 1 ConvTasNet/.test(document.getElementById('pipeline-status')?.textContent || '') && !document.getElementById('btn-run')?.disabled && !document.getElementById('btn-dl-md')?.disabled`,
    360_000,
    `${label} ConvTasNet -> Moonshine Base ASR`,
  );
  const first = await evaluate(
    sid,
    `({
      stage1: document.getElementById('m-stage1')?.textContent || '',
      stage2: document.getElementById('m-stage2')?.textContent || '',
      backend: document.getElementById('m-backend')?.textContent || '',
      words: document.getElementById('m-words')?.textContent || '',
      metaRaw: document.getElementById('meta-raw')?.textContent || '',
      metaS1: document.getElementById('meta-s1')?.textContent || '',
      metaS2: document.getElementById('meta-s2')?.textContent || '',
      textRaw: document.getElementById('text-raw')?.textContent?.trim() || '',
      textS1: document.getElementById('text-s1')?.textContent?.trim() || '',
      textS2: document.getElementById('text-s2')?.textContent?.trim() || '',
      placeholders: ['text-raw', 'text-s1', 'text-s2'].some((id) =>
        document.getElementById(id)?.classList.contains('is-placeholder')
      ),
      audios: ['audio-raw', 'audio-s1', 'audio-s2'].every((id) =>
        document.getElementById(id)?.src?.startsWith('blob:')
      ),
      waves: ['wave-raw', 'wave-s1', 'wave-s2'].every((id) =>
        (document.getElementById(id)?.width || 0) > 0
      ),
      errHidden: document.getElementById('err-status')?.hidden === true,
    })`,
  );
  const transcriptsReal = !first.placeholders &&
    first.textRaw.length > 5 && first.textS1.length > 5 && first.textS2.length > 5 &&
    first.textS1 !== "(no speech detected)" && first.textS2 !== "(no speech detected)" &&
    /fellow|american|country|ask|wizard|curtain|complaint|left/i.test(
      `${first.textS1} ${first.textS2}`,
    );
  mark(
    `real-${STAGE_CONVTASNET}-to-${STAGE_MOONSHINE}-chained-inference`,
    /^\d+ ms$/.test(first.stage1) && /^\d+ ms total$/.test(first.stage2) &&
      /^(WASM|WEBGPU)$/.test(first.backend) && /^\d+ raw → \d+ split$/.test(first.words) &&
      /^\d+ ms · .* tok · (wasm|webgpu)$/.test(first.metaRaw) &&
      /^\d+ ms · .* tok · (wasm|webgpu)$/.test(first.metaS1) &&
      /^\d+ ms · .* tok · (wasm|webgpu)$/.test(first.metaS2) &&
      first.audios && first.waves && transcriptsReal && first.errHidden,
    JSON.stringify(first),
  );

  // Switch to the second overlapping-speech preset and re-run the full 2-stage pipeline.
  await evaluate(
    sid,
    `(() => { document.querySelector('[data-preset="jfk-libri-crosstalk"]').click(); return true; })()`,
  );
  await waitFor(
    sid,
    `document.querySelector('[data-preset="jfk-libri-crosstalk"]')?.getAttribute('aria-pressed') === 'true' && /^Done — Stage 1 ConvTasNet/.test(document.getElementById('pipeline-status')?.textContent || '') && !document.getElementById('btn-run')?.disabled && /Cross-talk interruption/.test(document.getElementById('export-preview')?.textContent || '')`,
    360_000,
    `${label} crosstalk preset 2-stage rerun`,
  );
  const second = await evaluate(
    sid,
    `({
      stage1: document.getElementById('m-stage1')?.textContent || '',
      stage2: document.getElementById('m-stage2')?.textContent || '',
      words: document.getElementById('m-words')?.textContent || '',
      textS1: document.getElementById('text-s1')?.textContent?.trim() || '',
      textS2: document.getElementById('text-s2')?.textContent?.trim() || '',
      errHidden: document.getElementById('err-status')?.hidden === true,
    })`,
  );
  mark(
    "crosstalk-preset-2stage-rerun",
    /^\d+ ms$/.test(second.stage1) && /^\d+ ms total$/.test(second.stage2) &&
      /^\d+ raw → \d+ split$/.test(second.words) &&
      second.textS1.length > 5 && second.textS2.length > 5 &&
      second.textS1 !== "(no speech detected)" && second.textS2 !== "(no speech detected)" &&
      second.errHidden,
    JSON.stringify(second),
  );

  // Open Markdown export preview and verify download controls.
  const exportCheck = await evaluate(
    sid,
    `(() => {
      const details = document.querySelector('.ss-export-details');
      details.querySelector('summary').click();
      document.getElementById('btn-dl-md').click();
      document.getElementById('btn-dl-txt').click();
      const preview = document.getElementById('export-preview')?.textContent || '';
      return {
        open: details.open,
        hasHeading: /^# Cocktail-Party Transcript/m.test(preview),
        hasSpeakers: preview.includes('## Speaker 1 (separated)') && preview.includes('## Speaker 2 (separated)'),
        hasS1: preview.includes(document.getElementById('text-s1').textContent.trim()),
        errHidden: document.getElementById('err-status')?.hidden === true,
      };
    })()`,
  );
  mark(
    "markdown-preview-and-transcript-exports",
    exportCheck.open && exportCheck.hasHeading && exportCheck.hasSpeakers &&
      exportCheck.hasS1 && exportCheck.errHidden,
    JSON.stringify(exportCheck),
  );
}

async function drive(rung, viewport, origin) {
  const route = ROUTES[rung];
  const label = `${rung}@${viewport}`;
  const cell = { route, viewport, pass: false };
  results.push(cell);
  let page;
  let cellChecks = 0;
  let cellPassed = 0;
  const mark = (name, condition, detail = "") => {
    cellChecks++;
    if (condition) cellPassed++;
    return check(`${label} ${name}`, condition, detail);
  };
  try {
    console.log(`\n=== ${label}: ${route} ===`);
    chrome = await launchChrome({
      userDataDir: PROFILE_DIR,
      resetProfile: false,
      removeProfileOnKill: false,
    });
    cdp = new CDP(chrome.ws);
    await cdp.send(
      "Browser.setPermission",
      { permission: { name: "microphone" }, setting: "denied", origin },
      undefined,
      15_000,
    );
    await cdp.send(
      "Browser.setDownloadBehavior",
      { behavior: "allow", downloadPath: DOWNLOAD_DIR },
      undefined,
      15_000,
    );
    page = await openPage(cdp, `${origin}/web-ai-showcase/${route}`);
    const sid = page.sessionId;
    await setViewport(cdp, sid, VIEWPORTS[viewport]);

    const expectedLoaders = rung === "multi-model" ? 2 : 1;
    const loader = await ensureReady(sid, label, expectedLoaders);
    const localChecksOk = loader.checks.length === expectedLoaders &&
      loader.checks.every((n) => Number.isFinite(n) && n <= 450);
    const expectDownload = label === "overview@desktop" || label === "multi-model@desktop";
    const autoInitOk = expectDownload || loader.clickedDownload === false;
    mark(
      "loader-ready-and-bounded-local-check",
      localChecksOk && autoInitOk,
      JSON.stringify({ checks: loader.checks, clickedDownload: loader.clickedDownload }),
    );

    if (rung === "overview") await exerciseOverview(sid, label, mark);
    else if (rung === "basics") await exerciseBasics(sid, label, mark);
    else if (rung === "practical") await exercisePractical(sid, label, mark);
    else if (rung === "wild") await exerciseWild(sid, label, mark);
    else if (rung === "multi-model") await exerciseMultiModel(sid, label, mark);

    const hygiene = await evaluate(
      sid,
      `(() => {
        const controls = [...document.querySelectorAll('button, input')].filter((el) =>
          !el.hidden && !el.closest('[hidden]') && el.getAttribute('aria-hidden') !== 'true'
        );
        const unnamed = controls
          .filter((el) => {
            if (el.type === 'file') {
              return !document.querySelector('label[for="' + el.id + '"]') && !el.closest('label');
            }
            if (el.type === 'range' || el.type === 'checkbox') {
              return !document.querySelector('label[for="' + el.id + '"]') && !el.closest('label') &&
                !(el.getAttribute('aria-label') || '').trim();
            }
            return !(el.textContent || el.getAttribute('aria-label') || '').trim();
          })
          .map((el) => ({ tag: el.tagName, id: el.id, cls: el.className }));
        return {
          overflowWin: document.documentElement.scrollWidth - window.innerWidth,
          overflowClient: document.documentElement.scrollWidth - document.documentElement.clientWidth,
          named: unnamed.length === 0,
          unnamed,
          visibleErr: [...document.querySelectorAll('.status.err, .sep-status.err')].some((el) =>
            !el.hidden && el.textContent.trim().length > 0
          ),
          liveRegion: !!document.querySelector('[role="status"][aria-live]'),
        };
      })()`,
    );
    mark(
      "responsive-accessible-controls-and-no-page-errors",
      hygiene.overflowWin <= 1 && hygiene.overflowClient <= 1 && hygiene.named &&
        !hygiene.visibleErr && hygiene.liveRegion,
      JSON.stringify(hygiene),
    );
    mark(
      "console-and-network-clean",
      page.errors.length === 0 && page.netFailures.length === 0,
      JSON.stringify({ errors: page.errors, network: page.netFailures }),
    );
    cell.pass = cellChecks === EXPECTED_CHECKS_PER_CELL && cellPassed === cellChecks;
  } catch (error) {
    mark("route-drive", false, String(error.stack || error).slice(0, 600));
    cell.pass = false;
  } finally {
    if (page && cdp) await closePage(cdp, page.targetId).catch(() => {});
    if (cdp) await cdp.send("Browser.close", {}, undefined, 5_000).catch(() => {});
    await sleep(400);
    if (chrome) await chrome.kill({ removeProfile: false });
    chrome = null;
    cdp = null;
  }
}

try {
  const started = await startServer();
  server = started.server;
  port = started.port;
  const origin = `http://127.0.0.1:${port}`;

  for (const rung of Object.keys(ROUTES)) {
    for (const viewport of Object.keys(VIEWPORTS)) {
      await drive(rung, viewport, origin);
    }
  }
} finally {
  console.log(`ROUTE-RESULTS-JSON: ${JSON.stringify(results)}`);
  if (chrome) await chrome.kill({ removeProfile: false });
  if (server) await new Promise((resolve) => server.close(resolve));
  rmSync(PROFILE_DIR, { recursive: true, force: true });
  rmSync(FIXTURE_DIR, { recursive: true, force: true });
}

const succeeded = printAcceptanceSummary({
  passed,
  total: checks,
  expectedChecks: EXPECTED_TOTAL_CHECKS,
  results,
  expectedCells: EXPECTED_CELLS,
});

if (WRITE_RUN && succeeded) {
  assertHeadUnchanged(startCommit, repoRoot);
  const commit = execFileSync(
    "git",
    [
      "log",
      "-n1",
      "--format=%H",
      "HEAD",
      "--",
      FAMILY,
      VALIDATOR_REL,
      `:(exclude)${FAMILY}/acceptance.json`,
      `:(exclude)${FAMILY}/acceptance-run.json`,
    ],
    { cwd: repoRoot, encoding: "utf8" },
  ).trim();
  writeFileSync(
    RUN_RECORD,
    JSON.stringify(
      {
        commit,
        ranAt: new Date().toISOString(),
        exitCode: 0,
        stages: [STAGE_CONVTASNET, STAGE_MOONSHINE],
        results,
        notes:
          "10/10 route×viewport cells (5 routes × desktop/mobile): overview upload + ConvTasNet 2-track inference + see-inside table/waves with microphone denied; basics JFK+LibriSpeech PIT metrics, sliders, synth preset rerun, and Show-the-code; practical cross-talk stems, Solo/Mute/Gain/Compare/Play/Stop, synth preset, upload, and WAV exports; wild 3D HRTF room layouts, head yaw, spotlight, keyboard move, playback, and spatial WAV export; multi-model chained ConvTasNet -> Moonshine Base ASR across balanced + cross-talk presets and Markdown/TXT transcript exports.",
      },
      null,
      2,
    ) + "\n",
  );
  console.log(`WROTE ${RUN_RECORD} for ${commit}`);
}
process.exit(succeeded ? 0 : 1);
