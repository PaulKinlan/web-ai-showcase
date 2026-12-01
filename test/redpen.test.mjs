// Comprehensive browser-free unit & structural contract tests for
// /showcases/redpen/ (Signature Showcase #32: Redpen Desk — AI-Slop Linter & Contextual Autocorrect Copy Desk).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  alignWordPieceTokens,
  applyEditorialDecisions,
  applyFixedRule,
  buildAuditReportJson,
  buildProofReportMarkdown,
  buildUnifiedDiff,
  classifySlopSeverity,
  computeEditorialMetrics,
  CORE_PACK_SIZE_MB,
  countWords,
  differsOnlyInEnding,
  extractSlopSpans,
  findCodeRanges,
  getManuscriptPreset,
  getThresholdPreset,
  isBritishSpelling,
  isCheckable,
  MANUSCRIPT_PRESETS,
  matchCase,
  parseUploadedDraft,
  parseWordList,
  pickSpellingCandidate,
  rankWrongWordCandidates,
  REDPEN_LICENSE,
  REDPEN_MODEL_ID,
  REDPEN_REVISION,
  REDPEN_SIZE_MB,
  sanitizeReportText,
  splitSentencesWithOffsets,
  THRESHOLD_PRESETS,
  TINYFIX_LICENSE,
  TINYFIX_MODEL_ID,
  TINYFIX_MODES,
  TINYFIX_ONNX_FILE,
  TINYFIX_REVISION,
  TINYFIX_SIZE_MB,
  tokenizeForTinyfix,
  typoCost,
  WordTrie,
} from "../showcases/redpen/redpen-core.mjs";
import {
  isDisposedError,
  registerRedpenWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/redpen/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/redpen");
const read = (rel) => readFileSync(join(ROOT, rel), "utf8");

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
    emit(data) {
      for (const fn of [...(listeners.get("message") || [])]) fn({ data });
    },
    fail(message) {
      for (const fn of [...(listeners.get("error") || [])]) fn({ message });
    },
  };
}

// ── 1. Grounded Tier 1 CPU WASM Budgets, Revisions, Licenses & Presets ──────

test("grounded Tier 1 CPU WASM budgets (48.07 MB total), pinned SHAs, honest licenses, and editorial presets", () => {
  assert.equal(REDPEN_MODEL_ID, "dempfi/redpen-slop-11m");
  assert.match(REDPEN_REVISION, /^[0-9a-f]{40}$/);
  assert.equal(REDPEN_SIZE_MB, 44.52);
  assert.equal(REDPEN_LICENSE, "CC-BY-NC-4.0");

  assert.equal(TINYFIX_MODEL_ID, "paperweight/tinyfix");
  assert.match(TINYFIX_REVISION, /^[0-9a-f]{40}$/);
  assert.equal(TINYFIX_ONNX_FILE, "wrong-word.onnx");
  assert.equal(TINYFIX_SIZE_MB, 3.55);
  assert.equal(TINYFIX_LICENSE, "MIT");

  assert.equal(CORE_PACK_SIZE_MB, Number((REDPEN_SIZE_MB + TINYFIX_SIZE_MB).toFixed(2)));
  assert.equal(CORE_PACK_SIZE_MB, 48.07);

  assert.equal(MANUSCRIPT_PRESETS.length, 4);
  for (const preset of MANUSCRIPT_PRESETS) {
    assert.ok(preset.title.length > 3);
    assert.ok(countWords(preset.text) >= 40, `preset ${preset.id} should contain rich prose`);
  }
  assert.equal(getManuscriptPreset("unknown").id, "noir-galley");

  assert.deepEqual(
    THRESHOLD_PRESETS.map((t) => t.value),
    [0.99, 0.95, 0.7, 0.5],
  );
  assert.equal(getThresholdPreset("strict").value, 0.99);
  assert.equal(TINYFIX_MODES.careful.threshold, 5);
  assert.equal(TINYFIX_MODES.eager.threshold, 3);
});

// ── 2. Sentence Segmentation, WordPiece Alignment & Slop Span Extraction ─────

test("sentence splitting preserves exact offsets and BERT WordPiece alignment maps subwords + contractions cleanly", () => {
  const sample =
    "Dr. Voss checked 3.14 liters before dawn. He sets the cup down, jaw tight.\n\n\"He didn't know he was holding his breath.\"";
  const sentences = splitSentencesWithOffsets(sample);
  assert.equal(sentences.length, 3);
  assert.equal(sentences[0].text, "Dr. Voss checked 3.14 liters before dawn.");
  assert.equal(sentences[0].paragraphIndex, 0);
  assert.equal(sample.slice(sentences[0].start, sentences[0].end), sentences[0].text);
  assert.equal(sentences[1].text, "He sets the cup down, jaw tight.");
  assert.equal(sentences[2].paragraphIndex, 1);

  // Align WordPiece tokens including subword continuation `##ing` and contraction `didn` `'` `t`
  const sent = "He didn't stop heaving, jaw tight.";
  const aligned = alignWordPieceTokens(
    sent,
    [
      { tok: "[CLS]", pSlop: 0 },
      { tok: "he", pSlop: 0.01 },
      { tok: "didn", pSlop: 0.02 },
      { tok: "'", pSlop: 0.02 },
      { tok: "t", pSlop: 0.02 },
      { tok: "stop", pSlop: 0.03 },
      { tok: "heav", pSlop: 0.91 },
      { tok: "##ing", pSlop: 0.98 },
      { tok: ",", pSlop: 0.6 },
      { tok: "jaw", pSlop: 0.78 },
      { tok: "tight", pSlop: 0.85 },
      { tok: ".", pSlop: 0.001 },
      { tok: "[SEP]", pSlop: 0 },
    ],
    10,
  );

  const heaving = aligned.find((t) => t.text === "heaving");
  assert.ok(heaving, "subword ##ing must merge into whole word heaving");
  assert.equal(heaving.pSlop, 0.98);
  assert.equal(heaving.start, 10 + sent.indexOf("heaving"));
  assert.equal(heaving.end, 10 + sent.indexOf("heaving") + "heaving".length);

  // Instant threshold filtering: at 0.70, bridges `,` between heaving (0.98) and jaw (0.78)
  const fakeDoc = "0123456789" + sent;
  const spans70 = extractSlopSpans(
    fakeDoc,
    [{ id: "s-0", paragraphIndex: 0, start: 10, end: 10 + sent.length, text: sent, tokens: aligned }],
    0.7,
  );
  assert.equal(spans70.length, 1);
  assert.equal(spans70[0].text, "heaving, jaw tight");
  assert.equal(spans70[0].severity, "high");

  // At strict 0.95, only `heaving` (0.98) survives
  const spans95 = extractSlopSpans(
    fakeDoc,
    [{ id: "s-0", paragraphIndex: 0, start: 10, end: 10 + sent.length, text: sent, tokens: aligned }],
    0.95,
  );
  assert.equal(spans95.length, 1);
  assert.equal(spans95[0].text, "heaving");
  assert.equal(classifySlopSeverity(0.995), "strict");
});

// ── 3. paperweight/tinyfix Pure-JS Trie, QWERTY Cost, Rules & Ranking ────────

test("TinyFix WordTrie, QWERTY typoCost, British/contraction rules, tokenization, and candidate ranking", () => {
  const trie = new WordTrie(["from", "form", "farm", "firm", "receive", "there", "their"]);
  const nearForm = trie.search("form", 1).map((m) => ["from", "form", "farm", "firm", "receive", "there", "their"][m.index]);
  assert.ok(nearForm.includes("from"), "transposition form<->from must be within 1 Damerau-Levenshtein edit");
  assert.ok(nearForm.includes("farm"));
  assert.ok(nearForm.includes("firm"));

  const nearRecieve = trie.search("recieve", 2);
  assert.ok(nearRecieve.length >= 1);

  // Adjacent key or transposition costs much less than unrelated wrong letters
  assert.ok(typoCost("form", "from") < typoCost("form", "fork") + 1);
  assert.ok(typoCost("teh", "the") < typoCost("zzz", "the"));

  // Rules
  assert.equal(applyFixedRule("dont"), "don't");
  assert.equal(applyFixedRule("Dont"), "Don't");
  assert.equal(applyFixedRule("i"), "I");
  assert.equal(matchCase("Their", "there"), "There");
  assert.equal(isBritishSpelling("colour", (w) => w === "color"), true);
  assert.equal(isBritishSpelling("theatre", () => false), true);
  assert.equal(isCheckable("London", "I went to "), false, "mid-sentence proper noun skipped");
  assert.equal(isCheckable("Their", "Hello. "), true, "sentence-start word checked");
  assert.equal(differsOnlyInEnding("examples", "example"), true);
  assert.equal(differsOnlyInEnding("form", "from"), false);

  // Mid-sentence capitalized words map to <name> while pronoun I stays lowercase i
  const toks = tokenizeForTinyfix("Alice met Bob while I walked to London.", true);
  assert.deepEqual(toks, ["alice", "met", "<name>", "while", "i", "walked", "to", "<name>", "."]);

  // Code range detection skips fenced and inline code
  const code = "Use `form` here and ```\nform\n``` there.";
  assert.equal(findCodeRanges(code).length, 2);

  // Word list parsing & spelling candidate selection
  const parsed = parseWordList("the 1000\nreceive 500\nrelieve 100\n");
  assert.equal(parsed.length, 3);
  const picked = pickSpellingCandidate([
    { word: "receive", cost: 1.2, logFrequency: -1.1, contextGain: 4.0 },
    { word: "relieve", cost: 3.4, logFrequency: -2.7, contextGain: -1.0 },
  ]);
  assert.equal(picked?.word, "receive");

  // Context swap ranking: real-world measured margin (+9.91 for form->from) passes BOTH careful & eager
  const rankPass = rankWrongWordCandidates(
    "form",
    [
      { word: "from", margin: 9.91, cost: 1.2, isKnownMixup: true },
      { word: "farm", margin: -7.7, cost: 2.0, isKnownMixup: false },
    ],
    "careful",
  );
  assert.equal(rankPass.accepted?.word, "from");

  // Clean control: negative margin (-10.47 for "fill out the form") stays untouched
  const rankKeep = rankWrongWordCandidates(
    "form",
    [{ word: "from", margin: -10.47, cost: 1.2, isKnownMixup: true }],
    "eager",
  );
  assert.equal(rankKeep.accepted, null);
});

// ── 4. Voice Meter, Non-Destructive Edits, Unified Diff & OWASP Reports ──────

test("Human-Voice density metrics, non-destructive edits, unified diff, safe upload parsing, and OWASP reports", () => {
  const doc = "I got a letter form the bank.\n\nHe sets the cup down, jaw tight.";
  const sents = [
    {
      id: "s-0",
      paragraphIndex: 0,
      start: 0,
      end: 29,
      text: "I got a letter form the bank.",
      maxSlopProb: 0.01,
      tokens: [
        { text: "I", start: 0, end: 1, pSlop: 0.001 },
        { text: "got", start: 2, end: 5, pSlop: 0.001 },
        { text: "form", start: 15, end: 19, pSlop: 0.002 },
        { text: "bank", start: 24, end: 28, pSlop: 0.01 },
      ],
    },
    {
      id: "s-1",
      paragraphIndex: 1,
      start: 31,
      end: 63,
      text: "He sets the cup down, jaw tight.",
      maxSlopProb: 0.83,
      tokens: [
        { text: "He", start: 31, end: 33, pSlop: 0.001 },
        { text: "down", start: 47, end: 51, pSlop: 0.002 },
        { text: ",", start: 51, end: 52, pSlop: 0.61 },
        { text: "jaw", start: 53, end: 56, pSlop: 0.78 },
        { text: "tight", start: 57, end: 62, pSlop: 0.83 },
      ],
    },
  ];
  const slopSpans = extractSlopSpans(doc, sents, 0.7);
  assert.equal(slopSpans.length, 1);
  assert.equal(slopSpans[0].text, "jaw tight");

  const typoFixes = [
    { id: "fix-0", from: 15, to: 19, original: "form", replacement: "from", kind: "context", margin: 9.91, confidence: 0.9999 },
  ];

  const metricsBefore = computeEditorialMetrics(doc, sents, slopSpans, typoFixes, {}, 0.7);
  assert.equal(metricsBefore.flaggedSentences, 1);
  assert.ok(metricsBefore.humanVoicePct < 100);

  const decisions = { typos: { "fix-0": "accept" }, slop: { "slop-0": "cut" } };
  const cleaned = applyEditorialDecisions(doc, slopSpans, typoFixes, decisions);
  assert.ok(cleaned.includes("letter from the bank."));
  assert.ok(!cleaned.includes("jaw tight"));

  const diff = buildUnifiedDiff(doc, cleaned);
  assert.equal(diff.length, 2);
  assert.equal(diff[0].status, "changed");
  assert.equal(diff[1].status, "changed");

  // Deterministic HTML draft parser strips scripts & tags with zero innerHTML
  const parsedHtml = parseUploadedDraft(
    "<p>Hello <b>world</b></p><script>alert(1)</script><p>Second &amp; clean.</p>",
    "draft.html",
  );
  assert.equal(parsedHtml, "Hello world\n\nSecond & clean.");

  // OWASP formula neutralization
  assert.equal(sanitizeReportText('=HYPERLINK("http://evil")'), '\'=HYPERLINK("http://evil")');
  assert.equal(sanitizeReportText("+SUM(1,2)"), "'+SUM(1,2)");

  const md = buildProofReportMarkdown({
    title: "Noir Galley",
    originalText: doc,
    cleanedText: cleaned,
    threshold: 0.7,
    tinyfixMode: "eager",
    metrics: metricsBefore,
    slopSpans,
    typoFixes,
    decisions,
    diagnostics: { redpenMs: 14, tinyfixMs: 9, nanCount: 0 },
  });
  assert.match(md, /# Redpen Desk Copy-Edit Report/);
  assert.match(md, /dempfi\/redpen-slop-11m/);
  assert.match(md, /paperweight\/tinyfix/);

  const json = JSON.parse(
    buildAuditReportJson({
      title: "=FormulaTitle",
      threshold: 0.7,
      tinyfixMode: "eager",
      metrics: metricsBefore,
      slopSpans,
      typoFixes,
      decisions,
      diagnostics: { redpenMs: 14, tinyfixMs: 9, nanCount: 0 },
    }),
  );
  assert.equal(json.schema, "webai.redpen-desk-report.v1");
  assert.equal(json.manuscript.title, "'=FormulaTitle");
  assert.equal(json.models.stage1SlopLinter.license, "CC-BY-NC-4.0");
  assert.equal(json.models.stage2ContextualAutocorrect.license, "MIT");
  assert.equal(json.integrity.nanCount, 0);
});

// ── 5. StageWorkerClient FIFO Lifecycle & WebMCP Tool Registration ──────────

test("StageWorkerClient coalesces load, serializes FIFO requests, handles dispose, and WebMCP registers cleanly", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "TestStage",
    workerUrl: WORKER_URLS.redpen,
    workerFactory: () => fakeWorker,
    resultTypes: ["result"],
  });

  const progress = [];
  const p1 = client.load((ev) => progress.push(ev));
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent load calls must coalesce");

  fakeWorker.emit({ type: "progress", p: { progress: 40 } });
  assert.equal(progress.length, 1);

  fakeWorker.emit({ type: "ready", device: "wasm" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "wasm");
  assert.equal(r2.device, "wasm");

  const req1 = client.request({ type: "analyze", text: "a" });
  const req2 = client.request({ type: "analyze", text: "b" });
  assert.equal(fakeWorker.posted.length, 2, "second request stays queued while first is in-flight");
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, sentences: [] });
  assert.deepEqual((await req1).sentences, []);
  assert.equal(fakeWorker.posted.length, 3, "second request dispatches once first resolves");

  const disposeP = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  // WebMCP tool registration + AbortController teardown
  const tools = new Map();
  let aborted = false;
  const fakeContext = {
    registerTool(def, { signal }) {
      tools.set(def.name, def);
      signal.addEventListener("abort", () => {
        aborted = true;
      });
    },
  };
  const reg = registerRedpenWebMcpTools(
    {
      getState: () => ({
        title: "Noir Galley Proof",
        threshold: 0.7,
        tinyfixMode: "eager",
        metrics: { humanVoicePct: 72.5 },
        slopSpans: [1, 2],
        typoFixes: [1],
        diagnostics: { redpenMs: 18, tinyfixMs: 11, nanCount: 0 },
      }),
      applySettings: ({ threshold, tinyfixMode }) => ({ ok: true, threshold, tinyfixMode }),
      exportReport: () => '{"schema":"webai.redpen-desk-report.v1"}',
    },
    fakeContext,
  );
  assert.deepEqual(reg.registered, [
    "inspect_redpen_manuscript",
    "set_redpen_sensitivity",
    "export_redpen_report",
  ]);
  assert.equal((await tools.get("inspect_redpen_manuscript").execute()).slopSpanCount, 2);
  assert.equal(
    (await tools.get("set_redpen_sensitivity").execute({ threshold: 0.95, tinyfixMode: "careful" })).ok,
    true,
  );
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, Pinning, Show-Code, Thumbnail & Wiring Gates ───

test("showcases/redpen static invariants: app-first, zero .innerHTML, zero hex, zero 999px, zero dashed, exact pins, show-code, thumb & wiring", () => {
  const html = read("showcases/redpen/index.html");
  const css = read("showcases/redpen/styles.css");
  const appJs = read("showcases/redpen/app.js");
  const coreJs = read("showcases/redpen/redpen-core.mjs");
  const redpenWorkerJs = read("showcases/redpen/redpen-worker.js");
  const tinyfixWorkerJs = read("showcases/redpen/tinyfix-worker.js");
  const manifest = read("showcases/redpen/manifest.webmanifest");
  const iconSvg = read("showcases/redpen/icon.svg");

  // App-first ordering: workspace precedes tucked #engine-models and #about-code
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover & ?standalone=1 host-mode adaptation
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/redpen\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/redpen\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="diffDialog"[^>]*closedby="any"/);
  assert.match(html, /modern-web-guidance consulted/);

  // Honest license attribution visible on page
  assert.match(html, /CC-BY-NC-4\.0/);
  assert.match(html, /MIT/);

  // Shared Transformers.js 3.7.5 via ../../lib/webai.js + allowlisted onnxruntime-web@1.21.0
  assert.match(redpenWorkerJs, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(redpenWorkerJs, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/);
  assert.match(tinyfixWorkerJs, /https:\/\/cdn\.jsdelivr\.net\/npm\/onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  assert.doesNotMatch(appJs, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/);
  assert.doesNotMatch(coreJs, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/);
  for (const [name, src] of [
    ["app.js", appJs],
    ["redpen-core.mjs", coreJs],
    ["redpen-worker.js", redpenWorkerJs],
    ["tinyfix-worker.js", tinyfixWorkerJs],
  ]) {
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: tokens`);
  }

  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // NON_LITERAL_STAGE_PATTERNS compliance
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [
    ["app.js", appJs],
    ["redpen-core.mjs", coreJs],
    ["redpen-worker.js", redpenWorkerJs],
    ["tinyfix-worker.js", tinyfixWorkerJs],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML anywhere
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["redpen-core.mjs", coreJs],
    ["redpen-worker.js", redpenWorkerJs],
    ["tinyfix-worker.js", tinyfixWorkerJs],
  ]) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
  }

  // Zero raw hex literals anywhere
  for (const [name, src] of [
    ["styles.css", css],
    ["index.html", html],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["redpen-core.mjs", coreJs],
    ["redpen-worker.js", redpenWorkerJs],
    ["tinyfix-worker.js", tinyfixWorkerJs],
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed borders, zero 999px pill soup, zero --ok/--err, mandatory [hidden] rule
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill soup");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest & SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Redpen Desk");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["text/markdown"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file with valid data-lines bounds
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.ok(panels.length >= 4, `expected >= 4 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const totalLines = readFileSync(abs, "utf8").split("\n").length;
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(
      start >= 1 && end >= start && end <= totalLines,
      `invalid data-lines ${start}-${end} for ${src} (${totalLines} lines)`,
    );
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w27-redpen-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/redpen.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/redpen.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000, "redpen.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w27-redpen-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w27-redpen-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.wranglerRoute.pattern, "redpen.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/redpen\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:redpen");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/redpen/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
