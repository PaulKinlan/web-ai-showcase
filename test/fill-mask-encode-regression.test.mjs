// Regression tests for the latent 3-argument `tokenizer.encode(word, null, { add_special_tokens: false })`
// bug in fill-mask workers (fixed in commit ea3eb29 for bert-fill-mask, bio-clinicalbert,
// xlm-roberta-fill-mask, and modernbert-fill-mask).
//
// In @huggingface/transformers (both 3.7.5 and 4.3.0), PreTrainedTokenizer.encode(text, options)
// takes an options object as its 2nd argument — passing `null` throws
// `TypeError: Cannot read properties of null (reading 'text_pair')` whenever `scoreCandidates()`
// runs. Even if `null` did not throw, passing `{ add_special_tokens: false }` as a 3rd argument
// would drop the option and make `enc[0]` return the [CLS]/<s> token for every candidate.
//
// Run: node --test test/fill-mask-encode-regression.test.mjs

import { test } from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const MODELS_DIR = join(ROOT, "models");

function findWorkerFiles(dir, out = []) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      findWorkerFiles(full, out);
    } else if (entry.isFile() && /worker.*\.js$/i.test(entry.name)) {
      out.push(full);
    }
  }
  return out;
}

test("no worker under models/ calls .encode() with null as 2nd argument", () => {
  const workers = findWorkerFiles(MODELS_DIR);
  assert.ok(workers.length >= 200, `expected >= 200 worker files under models/, found ${workers.length}`);

  const offenders = [];
  for (const file of workers) {
    const src = readFileSync(file, "utf8");
    const m = src.match(/\.encode\s*\([^)]*,\s*null\b/s);
    if (m) {
      offenders.push(`${relative(ROOT, file)}: ${m[0].replace(/\s+/g, " ")}`);
    }
  }
  assert.deepEqual(
    offenders,
    [],
    `Found forbidden .encode(..., null, ...) calls:\n${offenders.join("\n")}`,
  );
});

const SCORE_CANDIDATE_WORKERS = [
  { slug: "bert-fill-mask", mask: "[MASK]", stripSpace: false },
  { slug: "bio-clinicalbert", mask: "[MASK]", stripSpace: false },
  { slug: "xlm-roberta-fill-mask", mask: "<mask>", stripSpace: false },
  { slug: "modernbert-fill-mask", mask: "[MASK]", stripSpace: true },
  { slug: "roberta-fill-mask", mask: "<mask>", stripSpace: true },
];

for (const { slug, mask } of SCORE_CANDIDATE_WORKERS) {
  test(`${slug}/worker.js executes scoreCandidates() with real 2-arg tokenizer.encode(word, opts)`, async () => {
    const workerPath = join(MODELS_DIR, slug, "worker.js");
    const rawSrc = readFileSync(workerPath, "utf8");

    // Static check: firstTokenId must pass { add_special_tokens: false } as argument 2.
    assert.doesNotMatch(
      rawSrc,
      /\.encode\s*\([^)]*,\s*null\b/s,
      `${slug}/worker.js must not pass null as the 2nd argument to encode()`,
    );
    assert.match(
      rawSrc,
      /tokenizer\.encode\([^,]+,\s*\{\s*add_special_tokens:\s*false\s*\}\s*\)/,
      `${slug}/worker.js must pass { add_special_tokens: false } as the 2nd argument`,
    );

    // Runtime execution of the exact worker source against a strict mock @huggingface/transformers
    // tokenizer whose encode(text, options) mirrors PreTrainedTokenizer's real TypeError on null.
    const CLS_ID = 101;
    const MASK_ID = 103;
    const SEP_ID = 102;
    const VOCAB_MAP = new Map([
      ["paris", 3000],
      ["lyon", 10241],
      ["london", 2414],
    ]);
    const VOCAB_SIZE = 12000;
    const encodeCalls = [];

    const mockKey = `__FILL_MASK_TEST_MOCK_${slug.replace(/[^a-z0-9]/gi, "_")}_${Date.now()}`;
    const mockTokenizer = Object.assign(
      async (text) => {
        const hasMask = text.includes(mask);
        const ids = hasMask ? [CLS_ID, 200, 201, MASK_ID, SEP_ID] : [CLS_ID, 200, 201, SEP_ID];
        return {
          input_ids: { data: BigInt64Array.from(ids.map(BigInt)), dims: [1, ids.length] },
        };
      },
      {
        mask_token_id: MASK_ID,
        decode(ids) {
          for (const [word, id] of VOCAB_MAP.entries()) {
            if (id === ids[0]) return word;
          }
          return `[tok_${ids[0]}]`;
        },
        encode(text, options = {}) {
          encodeCalls.push({ text, options, argCount: arguments.length });
          // Mirrors @huggingface/transformers PreTrainedTokenizer.encode(text, options):
          // reading `text_pair` from `null` throws TypeError.
          const _textPair = options.text_pair;
          void _textPair;
          const addSpecial = options.add_special_tokens ?? true;
          const key = String(text).trim().toLowerCase();
          const tid = VOCAB_MAP.get(key) ?? 999;
          return addSpecial ? [CLS_ID, tid, SEP_ID] : [tid];
        },
      },
    );

    const mockModel = async (inputs) => {
      const seq = inputs.input_ids.dims[1];
      const data = new Float32Array(seq * VOCAB_SIZE);
      data.fill(-2.0);
      // Place distinct logits at mask position 3.
      const rowOff = 3 * VOCAB_SIZE;
      data[rowOff + 3000] = 11.5; // paris
      data[rowOff + 10241] = 8.2; // lyon
      data[rowOff + 2414] = 6.1; // london
      return { logits: { dims: [1, seq, VOCAB_SIZE], data } };
    };

    globalThis[mockKey] = {
      env: { allowLocalModels: true },
      AutoTokenizer: { from_pretrained: async () => mockTokenizer },
      AutoModelForMaskedLM: { from_pretrained: async () => mockModel },
    };

    const dataModSrc = `const m = globalThis[${JSON.stringify(mockKey)}];
export const env = m.env;
export const AutoTokenizer = m.AutoTokenizer;
export const AutoModelForMaskedLM = m.AutoModelForMaskedLM;`;
    const mockTransformersUrl = `data:text/javascript;base64,${Buffer.from(dataModSrc).toString("base64")}`;

    // Strip the static ESM import of TRANSFORMERS_URL and supply our mock URL binding instead.
    const bodySrc = rawSrc.replace(
      /^\s*import\s+\{\s*TRANSFORMERS_URL\s*\}\s+from\s+["'][^"']+["'];\s*$/m,
      "",
    );
    assert.notEqual(bodySrc, rawSrc, `${slug}/worker.js should import TRANSFORMERS_URL`);

    const messages = [];
    let onMessage = null;
    const mockSelf = {
      postMessage(msg) {
        messages.push(msg);
      },
      addEventListener(type, fn) {
        if (type === "message") onMessage = fn;
      },
    };

    try {
      const initWorker = new Function("self", "TRANSFORMERS_URL", bodySrc);
      initWorker(mockSelf, mockTransformersUrl);
      assert.equal(typeof onMessage, "function", `${slug}/worker.js must register a message handler`);

      await onMessage({
        data: {
          type: "scoreCandidates",
          id: 42,
          text: `The capital of France is ${mask}.`,
          candidates: ["paris", "lyon", "london"],
        },
      });

      const errors = messages.filter((m) => m.type === "error");
      assert.deepEqual(errors, [], `${slug}/worker.js posted error(s): ${JSON.stringify(errors)}`);

      const scoreMsg = messages.find((m) => m.type === "scores" && m.id === 42);
      assert.ok(scoreMsg, `${slug}/worker.js must post a 'scores' message`);
      assert.equal(scoreMsg.scores.length, 3);

      const byWord = Object.fromEntries(scoreMsg.scores.map((s) => [s.word, s]));
      assert.equal(byWord.paris.tokenId, 3000, "must score real word token, not [CLS]");
      assert.equal(byWord.lyon.tokenId, 10241);
      assert.equal(byWord.london.tokenId, 2414);
      assert.ok(Math.abs(byWord.paris.logit - 11.5) < 1e-4);
      assert.ok(byWord.paris.prob > byWord.lyon.prob && byWord.lyon.prob > byWord.london.prob);
      assert.ok(byWord.paris.prob > 0.5 && byWord.paris.prob < 1.0);

      // Confirm every tokenizer.encode call used the 2-arg signature with add_special_tokens: false.
      assert.equal(encodeCalls.length, 3);
      for (const call of encodeCalls) {
        assert.equal(call.argCount, 2, "tokenizer.encode must receive 2 arguments (text, options)");
        assert.equal(typeof call.options, "object");
        assert.notEqual(call.options, null);
        assert.equal(call.options.add_special_tokens, false);
      }

      // Mask-less input returns an empty scores array cleanly without throwing.
      await onMessage({
        data: {
          type: "scoreCandidates",
          id: 43,
          text: "No mask token in this sentence.",
          candidates: ["paris", "lyon"],
        },
      });
      const emptyMsg = messages.find((m) => m.type === "scores" && m.id === 43);
      assert.ok(emptyMsg);
      assert.deepEqual(emptyMsg.scores, []);
    } finally {
      delete globalThis[mockKey];
    }
  });
}
