// TinyFix Web Worker — off-main-thread contextual autocorrect & bidirectional GRU inspection
// Model:   paperweight/tinyfix (wrong-word.onnx 2.09 MB QUInt8 bidirectional GRU + 80k lexicon = 3.55 MB, MIT)
// Runtime: onnxruntime-web 1.21.0 CPU WASM
//
// Caches all 4 HF assets under exact Hugging Face resolve URLs in Cache Storage so lib/model-cache.js
// auto-initialises on repeat visits and Clear cached model removes them cleanly.

import {
  applyFixedRule,
  clamp,
  computeCandidateSoftmax,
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
  TINYFIX_NAME,
  TINYFIX_NUM,
  TINYFIX_ONNX_FILE,
  TINYFIX_PAD,
  TINYFIX_REVISION,
  TINYFIX_RIGHT_WINDOW,
  TINYFIX_SPECIAL_TOKENS,
  TINYFIX_START,
  TINYFIX_UNK,
  TINYFIX_VOCAB_FILE,
  TINYFIX_WORDS_FILE,
  tokenAround,
  tokenizeForTinyfix,
  typoCost,
  WordTrie,
} from "./tinyfix-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const HF_BASE = `https://huggingface.co/paperweight/tinyfix/resolve/${TINYFIX_REVISION}/`;
const CACHE_NAME = "tinyfix-onnx-cache";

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

let loadPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError() {
  const err = new Error("TinyFix worker operation cancelled by dispose/reload epoch");
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError();
  }
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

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

async function fetchCachedAsset(file, asText, myLoadEpoch, myDisposeEpoch) {
  const url = `${HF_BASE}${file}`;
  post({ type: "progress", p: { status: "initiate", name: "paperweight/tinyfix", file } });

  let cache = null;
  try {
    if ("caches" in self) {
      // Check across all origin caches first so an asset already cached by another route is reused.
      const hit = await caches.match(url);
      cache = await caches.open(CACHE_NAME);
      if (hit) {
        const ab = await hit.arrayBuffer();
        assertEpoch(myLoadEpoch, myDisposeEpoch);
        post({
          type: "progress",
          p: {
            status: "progress",
            name: "paperweight/tinyfix",
            file,
            loaded: ab.byteLength,
            total: ab.byteLength,
            progress: 100,
          },
        });
        post({
          type: "progress",
          p: {
            status: "done",
            name: "paperweight/tinyfix",
            file,
            loaded: ab.byteLength,
            total: ab.byteLength,
          },
        });
        return asText ? new TextDecoder().decode(ab) : new Uint8Array(ab);
      }
    }
  } catch (err) {
    if (err?.cancelledByEpoch) throw err;
    cache = null;
  }

  let lastErr = null;
  for (let attempt = 0; attempt < 3; attempt++) {
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    try {
      const resp = await fetch(url);
      if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status} downloading ${file}`);
      const total = Number(resp.headers.get("content-length")) || 0;
      const reader = resp.body.getReader();
      const chunks = [];
      let received = 0;
      let lastReport = 0;

      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
          try {
            await reader.cancel();
          } catch {
            // Ignore cancel error
          }
          throw makeCancelledError();
        }
        chunks.push(value);
        received += value.length;
        const now = performance.now();
        if (now - lastReport >= 60 || (total > 0 && received >= total)) {
          lastReport = now;
          const denom = total || received;
          post({
            type: "progress",
            p: {
              status: "progress",
              name: "paperweight/tinyfix",
              file,
              loaded: received,
              total: denom,
              progress: denom > 0 ? (received / denom) * 100 : 0,
            },
          });
        }
      }

      if (total > 0 && received < total) {
        throw new Error(`Truncated download for ${file} (${received}/${total} bytes)`);
      }

      const merged = new Uint8Array(received);
      let offset = 0;
      for (const ch of chunks) {
        merged.set(ch, offset);
        offset += ch.length;
      }

      if (cache) {
        try {
          await cache.put(
            url,
            new Response(merged, {
              headers: {
                "content-type": asText ? "text/plain; charset=utf-8" : "application/octet-stream",
                "content-length": String(merged.byteLength),
              },
            }),
          );
        } catch {
          // Quota or opaque cache error — continue with in-memory bytes
        }
      }

      post({
        type: "progress",
        p: {
          status: "done",
          name: "paperweight/tinyfix",
          file,
          loaded: merged.byteLength,
          total: merged.byteLength,
        },
      });
      return asText ? new TextDecoder().decode(merged) : merged;
    } catch (err) {
      if (err?.cancelledByEpoch) throw err;
      lastErr = err;
      if (attempt < 2) await new Promise((r) => setTimeout(r, 700 * (attempt + 1)));
    }
  }
  throw lastErr;
}

async function ensureLoaded(myLoadEpoch, myDisposeEpoch) {
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  if (session && vocabTrie && wordsTrie) {
    return {
      session,
      loadMs: 0,
      vocabCount: vocab.length,
      wordsCount: wordsList.length,
      mixupCount: knownMixups.size,
    };
  }
  if (loadPromise) {
    const res = await loadPromise;
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    return res;
  }

  const task = (async () => {
    const t0 = performance.now();
    const [ortMod, onnxBytes, vocabTxt, confTxt, wordsTxt] = await Promise.all([
      importWithRetry(ORT_URL),
      fetchCachedAsset(TINYFIX_ONNX_FILE, false, myLoadEpoch, myDisposeEpoch),
      fetchCachedAsset(TINYFIX_VOCAB_FILE, true, myLoadEpoch, myDisposeEpoch),
      fetchCachedAsset(TINYFIX_CONFUSIONS_FILE, true, myLoadEpoch, myDisposeEpoch),
      fetchCachedAsset(TINYFIX_WORDS_FILE, true, myLoadEpoch, myDisposeEpoch),
    ]);
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    ortMod.env.wasm.wasmPaths = ORT_WASM;
    ortMod.env.wasm.numThreads = 1;
    const sess = await ortMod.InferenceSession.create(onnxBytes, {
      executionProviders: ["wasm"],
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await sess.release();
      } catch {
        // Ignore teardown race
      }
      throw makeCancelledError();
    }

    const vLines = vocabTxt.split("\n").filter(Boolean);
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
    for (const line of confTxt.split("\n").filter(Boolean)) {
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

    const wList = parseWordList(wordsTxt);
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

    return {
      session,
      loadMs: Math.round(performance.now() - t0),
      vocabCount: vLines.length,
      wordsCount: wList.length,
      mixupCount: mixups.size,
    };
  })();

  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) {
      loadPromise = null;
    }
  }
}

function tokenId(tok) {
  if (tok === "<name>") return TINYFIX_NAME;
  if (/^\d/.test(tok)) return TINYFIX_NUM;
  return vocabIds.get(tok) ?? TINYFIX_UNK;
}

function labelForTokenId(id) {
  if (id === TINYFIX_PAD) return "<pad>";
  if (id === TINYFIX_UNK) return "<unk>";
  if (id === TINYFIX_NUM) return "<num>";
  if (id === TINYFIX_START) return "<start>";
  if (id === TINYFIX_NAME) return "<name>";
  return vocab?.[id] ?? `<#${id}>`;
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

function buildContextIds(textBefore, textAfter, rightWindowLimit = TINYFIX_RIGHT_WINDOW) {
  const before = tokenizeForTinyfix(textBefore, true).map(tokenId);
  const left =
    before.length >= TINYFIX_LEFT_WINDOW
      ? before.slice(-TINYFIX_LEFT_WINDOW)
      : padLeftIds([TINYFIX_START, ...before], TINYFIX_LEFT_WINDOW);
  const rightCap = clamp(Number(rightWindowLimit ?? TINYFIX_RIGHT_WINDOW), 0, TINYFIX_RIGHT_WINDOW);
  const rightForward = tokenizeForTinyfix(textAfter, false).slice(0, rightCap).map(tokenId);
  const right = padLeftIds([...rightForward].reverse(), TINYFIX_RIGHT_WINDOW);
  return { left, right, rightForward };
}

async function runGruBatch(textBefore, textAfter, rows, rightWindowLimit = TINYFIX_RIGHT_WINDOW) {
  const { left, right, rightForward } = buildContextIds(textBefore, textAfter, rightWindowLimit);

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
  return { scores: data, nanCount, left, right, rightForward };
}

async function checkSpelling(before, word, nanBox) {
  const fixed = applyFixedRule(word);
  if (fixed && fixed !== word) {
    return {
      original: word,
      replacement: fixed,
      kind: "spelling",
      confidence: 0.99,
      margin: null,
      typedLogit: null,
      winnerLogit: null,
      cost: 0,
      value: null,
      isKnownMixup: false,
      candidates: [
        {
          word: fixed,
          logit: null,
          margin: null,
          prob: 0.99,
          cost: 0,
          isKnownMixup: false,
          isTyped: false,
          winsTop1: true,
        },
      ],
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
    logit: Number(candScores[i + 1].toFixed(3)),
    contextGain: candScores[i + 1] - typedScore,
  }));

  const pick = pickSpellingCandidate(rescored, SPELLING_WITH_MODEL_WEIGHTS);
  if (!pick) return null;

  const withSoftmax = computeCandidateSoftmax(
    rescored.slice(0, 6).map((c) => ({
      word: c.word,
      logit: c.logit,
      margin: Number(c.contextGain.toFixed(3)),
      cost: Number(c.cost.toFixed(2)),
      isKnownMixup: false,
      isTyped: false,
      winsTop1: c.word === pick.word,
    })),
  );

  const winnerCand = withSoftmax.find((c) => c.word === pick.word) || withSoftmax[0];

  return {
    original: word,
    replacement: matchCase(word, pick.word),
    kind: "spelling",
    confidence: Number(pick.confidence.toFixed(4)),
    margin: Number(pick.contextGain.toFixed(3)),
    typedLogit: Number(typedScore.toFixed(3)),
    winnerLogit: winnerCand?.logit ?? null,
    cost: Number(pick.cost.toFixed(2)),
    value: Number(pick.score.toFixed(3)),
    isKnownMixup: false,
    candidates: withSoftmax,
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
  const typedLogit = scores[0];

  const items = nearby.map((id, idx) => {
    const candidateWord = vocab[id];
    const logit = scores[idx + 1];
    return {
      word: candidateWord,
      logit: Number(logit.toFixed(3)),
      margin: Number((logit - typedLogit).toFixed(3)),
      cost: Number(typoCost(lower, candidateWord).toFixed(2)),
      isKnownMixup: mixups.includes(id),
    };
  });

  const { ranked, accepted } = rankWrongWordCandidates(word, items, modeId);
  if (!accepted) return null;

  const rawList = [
    {
      word: lower,
      logit: Number(typedLogit.toFixed(3)),
      margin: 0,
      cost: 0,
      value: 0,
      isKnownMixup: false,
      isTyped: true,
      winsTop1: false,
    },
    ...ranked.slice(0, 6).map((c) => ({
      word: c.word,
      logit: c.logit,
      margin: c.margin,
      cost: c.effectiveCost,
      value: c.value,
      isKnownMixup: c.isKnownMixup,
      isTyped: false,
      winsTop1: c.word === accepted.word,
    })),
  ];
  const withSoftmax = computeCandidateSoftmax(rawList).sort((a, b) => b.logit - a.logit);

  return {
    original: word,
    replacement: matchCase(word, accepted.word),
    kind: "context",
    confidence: accepted.confidence,
    margin: accepted.margin,
    typedLogit: Number(typedLogit.toFixed(3)),
    winnerLogit: accepted.logit,
    cost: accepted.effectiveCost,
    value: accepted.value,
    isKnownMixup: accepted.isKnownMixup,
    candidates: withSoftmax,
  };
}

async function checkManuscript(text, modeId, myLoadEpoch, myDisposeEpoch) {
  await ensureLoaded(myLoadEpoch, myDisposeEpoch);
  const t0 = performance.now();
  const codeRanges = findCodeRanges(text);
  const nanBox = { count: 0 };
  const fixes = [];
  let wordsChecked = 0;
  let protectedSkipped = 0;
  let fixedSoFar = "";
  let consumed = 0;

  for (const match of text.matchAll(PROSE_WORD_RE)) {
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    const original = match[0];
    const from = match.index;
    const to = from + original.length;

    if (codeRanges.some(([s, e]) => from < e && to > s)) {
      protectedSkipped += 1;
      continue;
    }
    if (NOT_PROSE_RE.test(tokenAround(text, from, to))) {
      protectedSkipped += 1;
      continue;
    }

    wordsChecked += 1;
    const before = (fixedSoFar + text.slice(consumed, from)).slice(-CONTEXT_BEFORE_CHARS);

    let correction = await checkSpelling(before, original, nanBox);
    if (!correction) {
      const lineEnd = text.indexOf("\n", to);
      const after = text.slice(to, Math.min(lineEnd === -1 ? text.length : lineEnd, to + CONTEXT_AFTER_CHARS));
      correction = await checkContextSwap(before, original, after, modeId, nanBox);
    }

    if (!correction || correction.replacement === original) continue;

    const excerptStart = Math.max(0, from - 32);
    const excerptEnd = Math.min(text.length, to + 32);
    fixes.push({
      id: `fix-${fixes.length}`,
      from,
      to,
      ...correction,
      contextBefore: text.slice(excerptStart, from).replace(/\s+/g, " "),
      contextAfter: text.slice(to, excerptEnd).replace(/\s+/g, " "),
    });

    fixedSoFar = (fixedSoFar + text.slice(consumed, from)).slice(-CONTEXT_BEFORE_CHARS) + correction.replacement;
    consumed = to;
  }

  return {
    fixes,
    wordsChecked,
    protectedSkipped,
    mode: modeId,
    nanCount: nanBox.count,
    ms: Math.round(performance.now() - t0),
    modelId: "paperweight/tinyfix",
    revision: TINYFIX_REVISION,
  };
}

async function probeContextWindow(
  { leftText = "", targetWord = "form", rightText = "", rightWindowLimit = TINYFIX_RIGHT_WINDOW },
  myLoadEpoch,
  myDisposeEpoch,
) {
  await ensureLoaded(myLoadEpoch, myDisposeEpoch);
  const t0 = performance.now();
  const cleanTarget = String(targetWord || "form").trim().replaceAll("’", "'");
  const lower = cleanTarget.toLowerCase();
  const typedId = vocabIds.get(lower);
  const inVocab = typedId !== undefined && typedId >= TINYFIX_SPECIAL_TOKENS;

  let rowIds;
  let mixups = [];
  if (inVocab) {
    const nearby = nearbyIds(typedId);
    mixups = knownMixups.get(typedId) ?? [];
    rowIds = [typedId, ...nearby];
  } else {
    const fallbackMatches = vocabTrie
      .search(lower, lower.length <= 4 ? 1 : 2)
      .map((m) => targetIds[m.index])
      .slice(0, TINYFIX_MAX_NEIGHBORS);
    rowIds = [TINYFIX_UNK, ...fallbackMatches];
  }

  const { scores, nanCount, left, right, rightForward } = await runGruBatch(
    String(leftText || ""),
    String(rightText || ""),
    [rowIds],
    rightWindowLimit,
  );
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const typedLogit = scores[0];
  const neighborItems = rowIds.slice(1).map((id, idx) => {
    const candWord = vocab[id];
    const logit = scores[idx + 1];
    return {
      word: candWord,
      tokenId: id,
      logit: Number(logit.toFixed(3)),
      margin: Number((logit - typedLogit).toFixed(3)),
      cost: Number(typoCost(lower, candWord).toFixed(2)),
      isKnownMixup: mixups.includes(id),
    };
  });

  const eagerEval = rankWrongWordCandidates(cleanTarget, neighborItems, "eager");
  const carefulEval = rankWrongWordCandidates(cleanTarget, neighborItems, "careful");
  const eagerByWord = new Map(eagerEval.ranked.map((r) => [r.word, r]));
  const carefulByWord = new Map(carefulEval.ranked.map((r) => [r.word, r]));

  const combinedRaw = [
    {
      word: cleanTarget,
      tokenId: inVocab ? typedId : TINYFIX_UNK,
      logit: Number(typedLogit.toFixed(3)),
      margin: 0,
      cost: 0,
      effectiveCost: 0,
      valueEager: 0,
      valueCareful: 0,
      isKnownMixup: false,
      isTyped: true,
    },
    ...neighborItems.map((item) => ({
      ...item,
      effectiveCost: eagerByWord.get(item.word)?.effectiveCost ?? item.cost,
      valueEager: eagerByWord.get(item.word)?.value ?? 0,
      valueCareful: carefulByWord.get(item.word)?.value ?? 0,
      isTyped: false,
    })),
  ];

  const candidates = computeCandidateSoftmax(combinedRaw).sort((a, b) => b.logit - a.logit);
  const topCandidate = candidates[0] || null;
  for (const c of candidates) {
    c.winsTop1 = topCandidate ? c.word === topCandidate.word && c.isTyped === topCandidate.isTyped : false;
  }

  return {
    targetWord: cleanTarget,
    inVocab,
    typedId: inVocab ? typedId : TINYFIX_UNK,
    typedLogit: Number(typedLogit.toFixed(3)),
    rightWindowLimit: clamp(Number(rightWindowLimit ?? TINYFIX_RIGHT_WINDOW), 0, TINYFIX_RIGHT_WINDOW),
    leftTokens: left.map((id, idx) => ({ slot: idx, id, token: labelForTokenId(id) })),
    rightTokensForward: rightForward.map((id, idx) => ({ slot: idx, id, token: labelForTokenId(id) })),
    rightTokensFed: right.map((id, idx) => ({ slot: idx, id, token: labelForTokenId(id) })),
    candidates,
    topCandidate,
    wouldSwapEager: eagerEval.accepted ? eagerEval.accepted.word : null,
    wouldSwapCareful: carefulEval.accepted ? carefulEval.accepted.word : null,
    nanCount,
    ms: Math.round(performance.now() - t0),
    modelId: "paperweight/tinyfix",
    revision: TINYFIX_REVISION,
  };
}

async function disposeResources() {
  const sess = session;
  session = null;
  loadPromise = null;
  if (sess && typeof sess.release === "function") {
    try {
      await sess.release();
    } catch {
      // Ignore already-released session
    }
  }
}

self.addEventListener("message", (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== "object") return;

  if (msg.type === "dispose") {
    // Single synchronous epoch bump so any in-flight/queued job aborts cleanly.
    disposeEpoch += 1;
    loadEpoch += 1;
    enqueueOp(async () => {
      await disposeResources();
      post({ type: "disposed" });
    });
    return;
  }

  if (msg.type === "load") {
    const myLoad = ++loadEpoch;
    const myDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        const res = await ensureLoaded(myLoad, myDispose);
        assertEpoch(myLoad, myDispose);
        post({
          type: "ready",
          device: "wasm",
          dtype: "quint8",
          modelId: "paperweight/tinyfix",
          revision: TINYFIX_REVISION,
          loadMs: res.loadMs ?? 0,
          vocabCount: res.vocabCount ?? 20000,
          wordsCount: res.wordsCount ?? 80000,
          mixupCount: res.mixupCount ?? 160,
        });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message || err) });
      }
    });
    return;
  }

  if (msg.type === "check") {
    const myLoad = loadEpoch;
    const myDispose = disposeEpoch;
    const modeId = msg.mode === "careful" ? "careful" : DEFAULT_TINYFIX_MODE;
    enqueueOp(async () => {
      try {
        const result = await checkManuscript(String(msg.text || ""), modeId, myLoad, myDispose);
        assertEpoch(myLoad, myDispose);
        post({ type: "result", id: msg.id, ...result });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message || err) });
      }
    });
    return;
  }

  if (msg.type === "probe-context") {
    const myLoad = loadEpoch;
    const myDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        const result = await probeContextWindow(msg, myLoad, myDispose);
        assertEpoch(myLoad, myDispose);
        post({ type: "probe-result", id: msg.id, ...result });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message || err) });
      }
    });
  }
});

import "../../lib/cos-worker-bridge.mjs";
