// Ink Notes — Stage 4 Optional TinyFix Contextual Proofreading Web Worker
// Model:   paperweight/tinyfix (wrong-word.onnx 2.09 MB QUInt8 bidirectional GRU + 80k lexicon = 3.55 MB, MIT)
// Runtime: onnxruntime-web 1.21.0 CPU WASM (allowlisted raw-ORT escape hatch)
// Storage: Atomic OPFS streaming SHA-256 cache via ../../lib/model-store.mjs
//          with automatic read-through from legacy redpen-tinyfix-onnx-cache (zero double-storage).
// Protocol: Typed WorkerClient/serveWorker protocol via ../../lib/worker-protocol.js.

import { fetchCachedModel } from "../../lib/model-store.mjs";
import { serveWorker, yieldToMain } from "../../lib/worker-protocol.js";
import {
  applyFixedRule,
  DEFAULT_TINYFIX_MODE,
  findCodeRanges,
  isBritishSpelling,
  isCheckable,
  isListedWord,
  isLowerWord,
  isNewerWord,
  isSentenceStart,
  matchCase,
  NOT_PROSE_RE,
  padLeftIds,
  parseWordList,
  pickSpellingCandidate,
  PROSE_WORD_RE,
  rankWrongWordCandidates,
  SPELLING_WITH_MODEL_WEIGHTS,
  TINYFIX_CANDIDATES,
  TINYFIX_CONFUSIONS_FILE,
  TINYFIX_LEFT_WINDOW,
  TINYFIX_MAX_NEIGHBORS,
  TINYFIX_MODEL_ID,
  TINYFIX_NAME,
  TINYFIX_NUM,
  TINYFIX_ONNX_FILE,
  TINYFIX_PAD,
  TINYFIX_REVISION,
  TINYFIX_RIGHT_WINDOW,
  TINYFIX_SPECIAL_TOKENS,
  TINYFIX_START,
  TINYFIX_UNK,
  TINYFIX_URLS,
  TINYFIX_VOCAB_FILE,
  TINYFIX_WORDS_FILE,
  tokenAround,
  tokenizeForTinyfix,
  typoCost,
  WordTrie,
} from "./ink-notes-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const LEGACY_CACHE = "redpen-tinyfix-onnx-cache";

const CONTEXT_BEFORE_CHARS = 600;
const CONTEXT_AFTER_CHARS = 200;

let ort = null;
let session = null;
let vocab = null;
let vocabIds = null;
let targetIds = null;
let vocabTrie = null;
let knownMixups = null;
let neighborCache = null;
let wordsList = null;
let wordsKnownSet = null;
let wordsTotalCount = 0;
let wordsTrie = null;
let storageSource = "opfs";
let loadPromise = null;

async function importWithRetry(url, attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i++) {
    try {
      return await import(url);
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) await new Promise((r) => setTimeout(r, 600 * (i + 1)));
    }
  }
  throw lastErr;
}

async function fetchAsset(url, fileLabel, asText, onProgress, signal) {
  const fetched = await fetchCachedModel(url, {
    cacheKey: url,
    legacyCacheName: LEGACY_CACHE,
    fileLabel,
    signal,
    onProgress: (p) => onProgress?.({ ...p, name: TINYFIX_MODEL_ID }),
  });
  return {
    data: asText ? new TextDecoder().decode(fetched.bytes) : fetched.bytes,
    source: fetched.source || "opfs",
  };
}

async function ensureLoaded(onProgress, signal) {
  if (session && vocabTrie && wordsTrie) return { device: "wasm", storageSource, loadMs: 0 };
  if (loadPromise) return loadPromise;

  loadPromise = (async () => {
    const t0 = performance.now();
    const [ortMod, onnxRes, vocabRes, confRes, wordsRes] = await Promise.all([
      importWithRetry(ORT_URL),
      fetchAsset(TINYFIX_URLS.onnx, TINYFIX_ONNX_FILE, false, onProgress, signal),
      fetchAsset(TINYFIX_URLS.vocab, TINYFIX_VOCAB_FILE, true, onProgress, signal),
      fetchAsset(TINYFIX_URLS.confusions, TINYFIX_CONFUSIONS_FILE, true, onProgress, signal),
      fetchAsset(TINYFIX_URLS.words, TINYFIX_WORDS_FILE, true, onProgress, signal),
    ]);

    if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");

    ortMod.env.wasm.wasmPaths = ORT_WASM;
    ortMod.env.wasm.numThreads = 1;
    const sess = await ortMod.InferenceSession.create(onnxRes.data, {
      executionProviders: ["wasm"],
    });

    if (signal?.aborted) {
      await sess.release?.().catch(() => {});
      throw signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    const vLines = vocabRes.data.split("\n").filter(Boolean);
    const vIds = new Map();
    const tIds = [];
    vLines.forEach((tok, idx) => {
      vIds.set(tok, idx);
      if (idx >= TINYFIX_SPECIAL_TOKENS && tok.length >= 2 && isLowerWord(tok)) {
        tIds.push(idx);
      }
    });
    const vTrie = new WordTrie(tIds.map((idx) => vLines[idx]));

    const mixups = new Map();
    for (const line of confRes.data.split("\n").filter(Boolean)) {
      const parts = line.trim().split(/\s+/);
      const typed = vIds.get(parts[0]);
      if (typed !== undefined) {
        mixups.set(
          typed,
          parts
            .slice(1)
            .map((w) => vIds.get(w))
            .filter((id) => id !== undefined),
        );
      }
    }

    const wList = parseWordList(wordsRes.data);
    const wKnown = new Set(wList.map((e) => e.word));
    const wTotal = wList.reduce((sum, e) => sum + e.count, 0);
    const wTrie = new WordTrie(wList.map((e) => e.word));

    ort = ortMod;
    session = sess;
    vocab = vLines;
    vocabIds = vIds;
    targetIds = tIds;
    vocabTrie = vTrie;
    knownMixups = mixups;
    neighborCache = new Map();
    wordsList = wList;
    wordsKnownSet = wKnown;
    wordsTotalCount = wTotal;
    wordsTrie = wTrie;
    storageSource = onnxRes.source || "opfs";

    return {
      device: "wasm",
      storageSource,
      revision: TINYFIX_REVISION,
      loadMs: Math.round(performance.now() - t0),
    };
  })();

  try {
    return await loadPromise;
  } finally {
    loadPromise = null;
  }
}

function tokenId(tok) {
  if (tok === "<name>") return TINYFIX_NAME;
  if (/^\d/.test(tok)) return TINYFIX_NUM;
  return vocabIds.get(tok) ?? TINYFIX_UNK;
}

function nearbyIds(id) {
  const cached = neighborCache.get(id);
  if (cached) return cached;
  const oneEdit = vocabTrie
    .search(vocab[id], 1)
    .map((m) => targetIds[m.index])
    .filter((other) => other !== id)
    .sort((a, b) => a - b);
  const found = [...new Set([...(knownMixups.get(id) ?? []), ...oneEdit])].slice(0, TINYFIX_MAX_NEIGHBORS);
  neighborCache.set(id, found);
  return found;
}

function isKnownDictionaryWord(word) {
  const lower = word.toLowerCase();
  const isListed = (c) => wordsKnownSet.has(c);
  return isListed(lower) || isNewerWord(lower) || isBritishSpelling(lower, isListed);
}

function hasKnownMixupsForWord(word, textBefore) {
  const id = vocabIds.get(word.toLowerCase());
  if (id === undefined || !knownMixups.has(id) || !isListedWord(word)) return false;
  if (word.length > 1 && word === word.toUpperCase()) return false;
  const isCap = word[0] !== word[0].toLowerCase();
  return !isCap || isSentenceStart(textBefore);
}

async function runGruBatch(textBefore, textAfter, rows) {
  const before = tokenizeForTinyfix(textBefore, true).map(tokenId);
  const left =
    before.length >= TINYFIX_LEFT_WINDOW
      ? before.slice(-TINYFIX_LEFT_WINDOW)
      : padLeftIds([TINYFIX_START, ...before], TINYFIX_LEFT_WINDOW);
  const right = padLeftIds(
    tokenizeForTinyfix(textAfter, false).slice(0, TINYFIX_RIGHT_WINDOW).map(tokenId).reverse(),
    TINYFIX_RIGHT_WINDOW,
  );

  const tiledLeft = rows.flatMap(() => left);
  const tiledRight = rows.flatMap(() => right);
  const candFlat = rows.flatMap((row) => [
    ...row,
    ...new Array(Math.max(0, TINYFIX_CANDIDATES - row.length)).fill(TINYFIX_PAD),
  ]);

  const out = await session.run({
    left: new ort.Tensor("int64", BigInt64Array.from(tiledLeft, BigInt), [rows.length, TINYFIX_LEFT_WINDOW]),
    right: new ort.Tensor("int64", BigInt64Array.from(tiledRight, BigInt), [rows.length, TINYFIX_RIGHT_WINDOW]),
    candidates: new ort.Tensor("int64", BigInt64Array.from(candFlat, BigInt), [rows.length, TINYFIX_CANDIDATES]),
  });

  const data = Array.from(out.scores.data);
  let nanCount = 0;
  for (let i = 0; i < data.length; i++) {
    if (!Number.isFinite(data[i])) nanCount += 1;
  }
  return { scores: data, nanCount };
}

async function checkSpelling(before, word, nanBox) {
  const fixed = applyFixedRule(word);
  if (fixed && fixed !== word) {
    return {
      original: word,
      replacement: fixed,
      kind: "spelling",
      confidence: 1,
      margin: null,
      cost: 0,
      isKnownMixup: false,
      candidates: [{ word: fixed, margin: null, cost: 0, isKnownMixup: false }],
    };
  }
  if (!isCheckable(word, before) || isKnownDictionaryWord(word)) return null;

  const lower = word.toLowerCase();
  const maxEdits = lower.length <= 4 ? 1 : 2;
  const ranked = wordsTrie
    .search(lower, maxEdits)
    .map(({ index }) => {
      const entry = wordsList[index];
      return {
        word: entry.word,
        cost: typoCost(lower, entry.word),
        logFrequency: Math.log(entry.count / wordsTotalCount),
        contextGain: 0,
      };
    })
    .sort((a, b) => b.logFrequency - b.cost - (a.logFrequency - a.cost))
    .slice(0, 12);

  if (ranked.length === 0) return null;

  const ids = [TINYFIX_UNK, ...ranked.map((c) => vocabIds.get(c.word) ?? TINYFIX_UNK)];
  const rows = [];
  for (let i = 0; i < ids.length; i += TINYFIX_MAX_NEIGHBORS) {
    rows.push([TINYFIX_PAD, ...ids.slice(i, i + TINYFIX_MAX_NEIGHBORS)]);
  }
  const { scores, nanCount } = await runGruBatch(before, "", rows);
  nanBox.count += nanCount;

  const candScores = ids.map(
    (_, idx) => scores[Math.floor(idx / TINYFIX_MAX_NEIGHBORS) * TINYFIX_CANDIDATES + (idx % TINYFIX_MAX_NEIGHBORS) + 1],
  );
  const typedScore = candScores[0];
  const rescored = ranked.map((c, i) => ({
    ...c,
    contextGain: candScores[i + 1] - typedScore,
  }));

  const pick = pickSpellingCandidate(rescored, SPELLING_WITH_MODEL_WEIGHTS);
  if (!pick) return null;

  return {
    original: word,
    replacement: matchCase(word, pick.word),
    kind: "spelling",
    confidence: Number(pick.confidence.toFixed(4)),
    margin: Number(pick.contextGain.toFixed(3)),
    cost: Number(pick.cost.toFixed(2)),
    isKnownMixup: false,
    candidates: rescored.slice(0, 4).map((c) => ({
      word: c.word,
      margin: Number(c.contextGain.toFixed(3)),
      cost: Number(c.cost.toFixed(2)),
      isKnownMixup: false,
    })),
  };
}

async function checkContextSwap(before, word, after, modeId, nanBox) {
  let judged = null;
  if (isCheckable(word, before)) judged = "nearby";
  else if (hasKnownMixupsForWord(word, before)) judged = "knownMixups";
  if (!judged) return null;

  const lower = word.toLowerCase();
  const typedId = vocabIds.get(lower);
  if (typedId === undefined || typedId < TINYFIX_SPECIAL_TOKENS) return null;

  const nearby = judged === "knownMixups" ? (knownMixups.get(typedId) ?? []) : nearbyIds(typedId);
  if (nearby.length === 0) return null;

  const { scores, nanCount } = await runGruBatch(before, after, [[typedId, ...nearby]]);
  nanBox.count += nanCount;
  const mixups = knownMixups.get(typedId) ?? [];

  const items = nearby.map((id, idx) => {
    const candidateWord = vocab[id];
    return {
      word: candidateWord,
      margin: Number((scores[idx + 1] - scores[0]).toFixed(3)),
      cost: Number(typoCost(lower, candidateWord).toFixed(2)),
      isKnownMixup: mixups.includes(id),
    };
  });

  const { ranked, accepted } = rankWrongWordCandidates(word, items, modeId);
  if (!accepted) return null;

  return {
    original: word,
    replacement: matchCase(word, accepted.word),
    kind: "context",
    confidence: accepted.confidence,
    margin: accepted.margin,
    cost: accepted.effectiveCost,
    value: accepted.value,
    isKnownMixup: accepted.isKnownMixup,
    candidates: ranked.slice(0, 4).map((c) => ({
      word: c.word,
      margin: c.margin,
      cost: c.effectiveCost,
      value: c.value,
      isKnownMixup: c.isKnownMixup,
    })),
  };
}

serveWorker({
  methods: {
    async load(_payload, { signal, onProgress }) {
      return ensureLoaded(onProgress, signal);
    },

    async check(payload, { signal, onProgress }) {
      await ensureLoaded(onProgress, signal);
      const text = String(payload?.text || "");
      const modeId = payload?.mode === "careful" ? "careful" : DEFAULT_TINYFIX_MODE;
      const t0 = performance.now();
      const codeRanges = findCodeRanges(text);
      const nanBox = { count: 0 };
      const fixes = [];
      let wordsChecked = 0;
      let fixedSoFar = "";
      let consumed = 0;

      for (const match of text.matchAll(PROSE_WORD_RE)) {
        if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");
        const original = match[0];
        const from = match.index;
        const to = from + original.length;

        if (codeRanges.some(([s, e]) => from < e && to > s)) continue;
        if (NOT_PROSE_RE.test(tokenAround(text, from, to))) continue;

        wordsChecked += 1;
        if (wordsChecked % 12 === 0) await yieldToMain();
        const before = (fixedSoFar + text.slice(consumed, from)).slice(-CONTEXT_BEFORE_CHARS);

        let correction = await checkSpelling(before, original, nanBox);
        if (!correction) {
          const lineEnd = text.indexOf("\n", to);
          const after = text.slice(
            to,
            Math.min(lineEnd === -1 ? text.length : lineEnd, to + CONTEXT_AFTER_CHARS),
          );
          correction = await checkContextSwap(before, original, after, modeId, nanBox);
        }

        if (!correction || correction.replacement === original) continue;

        const excerptStart = Math.max(0, from - 24);
        const excerptEnd = Math.min(text.length, to + 24);
        fixes.push({
          id: `fix-${fixes.length + 1}`,
          from,
          to,
          ...correction,
          contextBefore: text.slice(excerptStart, from).replace(/\s+/g, " "),
          contextAfter: text.slice(to, excerptEnd).replace(/\s+/g, " "),
        });

        fixedSoFar =
          (fixedSoFar + text.slice(consumed, from)).slice(-CONTEXT_BEFORE_CHARS) +
          correction.replacement;
        consumed = to;
      }

      return {
        fixes,
        wordsChecked,
        mode: modeId,
        nanCount: nanBox.count,
        ms: Math.round(performance.now() - t0),
        device: "wasm",
        storageSource,
        revision: TINYFIX_REVISION,
      };
    },
  },

  async onDispose() {
    const sess = session;
    session = null;
    loadPromise = null;
    if (sess && typeof sess.release === "function") {
      await sess.release().catch(() => {});
    }
  },
});
