// Pure core engine for Local Code Architect & Secret Scanner (/showcases/code-architect/).
// Zero DOM dependencies — shared across Web Workers, app.js, and Node 22 unit tests.
//
// 3 Real Off-Main-Thread ONNX Models (100% shared ../../lib/webai.js Transformers.js 3.7.5 CPU WASM):
//   Stage 1: jinaai/jina-embeddings-v2-base-code           (Apache-2.0, JinaBERT 768-d, q8, 162 MB)
//   Stage 2: onnx-community/bert-small-pii-detection-ONNX  (Apache-2.0, BERT-Small 49 BIO tags, q8, 28.75 MB)
//            + explicit deterministic secret/API-key/JWT/PEM guard
//   Stage 3: onnx-community/MNN-Pocket-0.3B-ONNX           (Apache-2.0, Qwen3 0.3B edge SLM, int8, 368.5 MB)

export const CODE_EMBED_MODEL_ID = "jinaai/jina-embeddings-v2-base-code";
export const CODE_EMBED_REVISION = "516f4baf13dec4ddddda8631e019b5737c8bc250";
export const CODE_EMBED_DTYPE = "q8";
export const CODE_EMBED_SIZE_MB = 162.0;
export const CODE_EMBED_LICENSE = "Apache-2.0";

export const PII_MODEL_ID = "onnx-community/bert-small-pii-detection-ONNX";
export const PII_UPSTREAM_ID = "gravitee-io/bert-small-pii-detection";
export const PII_REVISION = "6cb4e77c2b2c7f81e731b88cffa9b7a6fc675a4c";
export const PII_DTYPE = "q8";
export const PII_SIZE_MB = 28.75;
export const PII_LICENSE = "Apache-2.0";

export const REVIEWER_MODEL_ID = "onnx-community/MNN-Pocket-0.3B-ONNX";
export const REVIEWER_REVISION = "e16a91daf9a044ed57a28692837d20cd2a75a08f";
export const REVIEWER_DTYPE = "int8";
export const REVIEWER_SIZE_MB = 368.5;
export const REVIEWER_LICENSE = "Apache-2.0";

export const TOTAL_PACK_SIZE_MB = Number(
  (CODE_EMBED_SIZE_MB + PII_SIZE_MB + REVIEWER_SIZE_MB).toFixed(1),
);
export const SHARED_RUNTIME_LABEL = "transformers.js 3.7.5";
export const MAX_UPLOAD_BYTES = 256 * 1024;
export const PII_CHUNK_CHAR_LIMIT = 980;

export const REVIEW_LENSES = Object.freeze([
  Object.freeze({
    id: "security",
    label: "Security & Secrets",
    systemPrompt:
      "You are a concise staff security code reviewer. Output exactly 3 short bullet points labeled Risk:, Bug:, and Fix:. Never repeat prompt headings.",
  }),
  Object.freeze({
    id: "bugs",
    label: "Bugs & Edge Cases",
    systemPrompt:
      "You are a concise senior systems engineer. Output exactly 3 short bullet points labeled Defect:, Impact:, and Fix:. Never repeat prompt headings.",
  }),
  Object.freeze({
    id: "refactor",
    label: "Refactor & Perf",
    systemPrompt:
      "You are a concise principal software architect. Output exactly 3 short bullet points labeled Bottleneck:, Architecture:, and Refactor:. Never repeat prompt headings.",
  }),
]);

export const DEFAULT_POLICY = Object.freeze({
  piiThreshold: 0.55,
  redactionStyle: "typed", // "typed" ([REDACTED_API_SECRET]) | "mask" (████)
  reviewLens: "security",
  maxReviewTokens: 112,
  blockOnPii: false, // Hardcoded secrets ALWAYS block merge; neural PII warns/scrubs unless blockOnPii is enabled
});

export const WORKSPACE_PRESETS = Object.freeze([
  Object.freeze({
    id: "auth-stripe-webhook",
    label: "Auth & Stripe Webhook PR",
    tag: "SECRET + SQLI",
    slugLabel: "PR DIFF · BILLING WEBHOOK & SQL REPO",
    title: "PR 418 — Stripe Invoice Webhook & SQL Lookup",
    description:
      "Multi-file TypeScript PR introducing an accidental hardcoded Stripe live key, webhook signing secret, maintainer contact PII, and raw SQL concatenation alongside clean currency utilities.",
    defaultQuery: "verify webhook signature and SQL invoice query",
    quickQueries: Object.freeze([
      "webhook signature & SQL query",
      "hardcoded Stripe API secret",
      "format currency cents",
    ]),
    text: [
      "diff --git a/src/billing/stripeWebhook.ts b/src/billing/stripeWebhook.ts",
      "--- a/src/billing/stripeWebhook.ts",
      "+++ b/src/billing/stripeWebhook.ts",
      "@@ -1,6 +1,22 @@",
      " // Maintainer: Alice Smith <alice.smith@example.com> · Escalation +1-415-555-0192",
      "+const STRIPE_API_KEY = 'sk-live-98a7bc65de43f21098765432';",
      "+const WEBHOOK_SECRET = 'whsec_TestLocalSecret9876543210abcdef';",
      "+",
      "+export async function handleStripeWebhook(req, res, db) {",
      "+  const sig = req.headers['stripe-signature'];",
      "+  if (!sig) return res.status(400).json({ error: 'missing signature' });",
      "+  // TODO: verify HMAC digest against WEBHOOK_SECRET before trusting payload",
      "+  const invoiceId = req.body.data.object.id;",
      "+  const sql = `SELECT * FROM invoices WHERE id = '${invoiceId}'`;",
      "+  const rows = await db.query(sql);",
      "+  return res.json({ ok: true, keyLoaded: Boolean(STRIPE_API_KEY), count: rows.length });",
      "+}",
      "diff --git a/src/billing/invoiceRepo.ts b/src/billing/invoiceRepo.ts",
      "--- a/src/billing/invoiceRepo.ts",
      "+++ b/src/billing/invoiceRepo.ts",
      "@@ -12,4 +12,14 @@",
      "+export function formatInvoiceCents(amountCents, currency = 'USD') {",
      "+  const dollars = (Number(amountCents || 0) / 100).toFixed(2);",
      "+  return `${currency} ${dollars}`;",
      "+}",
      "+",
      "+export function parseWebhookTimestamp(headerValue) {",
      "+  const match = String(headerValue || '').match(/t=(\\d+)/);",
      "+  return match ? Number(match[1]) * 1000 : 0;",
      "+}",
    ].join("\n"),
  }),
  Object.freeze({
    id: "async-worker-leak",
    label: "Async Worker Memory Leak",
    tag: "LEAK + PAT/JWT",
    slugLabel: "PR DIFF · WORKER POOL & TELEMETRY",
    title: "PR 509 — Chunked Worker Pool & Debug Auth Headers",
    description:
      "JavaScript worker pool diff leaking Blob ObjectURLs and unbounded listener maps, plus an accidentally committed GitHub token and Bearer JWT in staging telemetry headers.",
    defaultQuery: "worker blob URL memory leak and listener cleanup",
    quickQueries: Object.freeze([
      "worker blob URL memory leak",
      "bearer JWT & GitHub token",
      "retry backoff delay",
    ]),
    text: [
      "diff --git a/src/workers/streamPool.js b/src/workers/streamPool.js",
      "--- a/src/workers/streamPool.js",
      "+++ b/src/workers/streamPool.js",
      "@@ -14,6 +14,21 @@",
      "+const activeSnapshots = new Map();",
      "+",
      "+export function dispatchWorkerChunk(worker, bytes, onDone) {",
      "+  const blobUrl = URL.createObjectURL(new Blob([bytes]));",
      "+  activeSnapshots.set(Date.now(), { blobUrl, bytes });",
      "+  worker.addEventListener('message', (evt) => {",
      "+    // Leak: listener is never removed and blobUrl is never revoked",
      "+    if (evt.data?.url === blobUrl) onDone(evt.data);",
      "+  });",
      "+  worker.postMessage({ type: 'decode', url: blobUrl });",
      "+}",
      "diff --git a/src/metrics/telemetryClient.js b/src/metrics/telemetryClient.js",
      "--- a/src/metrics/telemetryClient.js",
      "+++ b/src/metrics/telemetryClient.js",
      "@@ -1,4 +1,19 @@",
      "+// Contact Maria Alvarez (maria.alvarez@example.com) for staging metrics quota",
      "+const DEBUG_GH_TOKEN = 'ghp_TestLocalToken9876543210abcdef123456';",
      "+const ADMIN_JWT = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ3b3JrZXItcG9vbCIsInJvbGUiOiJhZG1pbiJ9.LocalTestSigOnly9876543210';",
      "+",
      "+export async function pushMetricEvent(endpoint, payload) {",
      "+  return fetch(endpoint, {",
      "+    method: 'POST',",
      "+    headers: { Authorization: `Bearer ${ADMIN_JWT}`, 'X-GH-Ref': DEBUG_GH_TOKEN },",
      "+    body: JSON.stringify(payload),",
      "+  });",
      "+}",
      "+",
      "+export function computeBackoffMs(attempt, baseMs = 150) {",
      "+  return Math.min(8000, baseMs * Math.pow(2, Math.max(0, attempt)));",
      "+}",
    ].join("\n"),
  }),
  Object.freeze({
    id: "n-plus-one-refactor",
    label: "N+1 Query Loop Refactor",
    tag: "PERF + AWS KEY",
    slugLabel: "PR DIFF · PYTHON ORDERS LOADER & CACHE",
    title: "PR 612 — Order Export N+1 SQL Loop & S3 Credentials",
    description:
      "Cross-language Python and TypeScript PR executing an N+1 SQL query per order inside a request handler while hardcoding an AWS IAM key and Postgres URI.",
    defaultQuery: "database N+1 query loop loading line items",
    quickQueries: Object.freeze([
      "N+1 SQL loop per order",
      "AWS key & Postgres URI",
      "bounded cache eviction",
    ]),
    text: [
      "diff --git a/services/orders/report_loader.py b/services/orders/report_loader.py",
      "--- a/services/orders/report_loader.py",
      "+++ b/services/orders/report_loader.py",
      "@@ -8,5 +8,22 @@",
      "+# Staging owner: David Chen <david.chen@example.com>",
      "+AWS_ACCESS_KEY_ID = 'AKIAIOSFODNN7EXAMPLE'",
      "+DB_URL = 'postgres://report_bot:s3cr3tPass99@db.internal:5432/orders'",
      "+",
      "+def load_order_reports(db, tenant_id):",
      "+    orders = db.fetch_all('SELECT id, total_cents FROM orders WHERE tenant_id = %s', (tenant_id,))",
      "+    enriched = []",
      "+    for order in orders:",
      "+        # N+1 bottleneck: one round-trip SQL query for every order row",
      "+        items = db.fetch_all('SELECT sku, qty FROM line_items WHERE order_id = %s', (order['id'],))",
      "+        enriched.append({ 'order_id': order['id'], 'items': items })",
      "+    return enriched",
      "diff --git a/services/orders/cache.ts b/services/orders/cache.ts",
      "--- a/services/orders/cache.ts",
      "+++ b/services/orders/cache.ts",
      "@@ -1,3 +1,13 @@",
      "+export function trimBoundedCache(map, maxEntries = 200) {",
      "+  while (map.size > maxEntries) {",
      "+    const oldestKey = map.keys().next().value;",
      "+    map.delete(oldestKey);",
      "+  }",
      "+}",
    ].join("\n"),
  }),
  Object.freeze({
    id: "clean-crypto-helper",
    label: "Clean Crypto Baseline",
    tag: "PASS CONTROL",
    slugLabel: "PR DIFF · WEB CRYPTO HMAC VERIFICATION",
    title: "PR 704 — Constant-Time HMAC Verifier & SHA-256 Helper",
    description:
      "Clean TypeScript Web Crypto PR reading signing keys strictly from runtime configuration with constant-time byte comparison, zero hardcoded secrets, and zero PII.",
    defaultQuery: "constant time HMAC SHA-256 verification",
    quickQueries: Object.freeze([
      "HMAC SHA-256 verification",
      "SHA-256 hex token hash",
      "timing safe byte compare",
    ]),
    text: [
      "diff --git a/src/crypto/hmacVerify.ts b/src/crypto/hmacVerify.ts",
      "--- a/src/crypto/hmacVerify.ts",
      "+++ b/src/crypto/hmacVerify.ts",
      "@@ -1,4 +1,22 @@",
      "+export function timingSafeEqualBytes(a, b) {",
      "+  if (a.length !== b.length) return false;",
      "+  let diff = 0;",
      "+  for (let i = 0; i < a.length; i += 1) diff |= a[i] ^ b[i];",
      "+  return diff === 0;",
      "+}",
      "+",
      "+export async function verifyHmacSha256(secretBytes, payloadBytes, expectedMacBytes) {",
      "+  const key = await crypto.subtle.importKey(",
      "+    'raw', secretBytes, { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']",
      "+  );",
      "+  const computed = new Uint8Array(await crypto.subtle.sign('HMAC', key, payloadBytes));",
      "+  return timingSafeEqualBytes(computed, expectedMacBytes);",
      "+}",
      "diff --git a/src/crypto/tokenHash.ts b/src/crypto/tokenHash.ts",
      "--- a/src/crypto/tokenHash.ts",
      "+++ b/src/crypto/tokenHash.ts",
      "@@ -1,2 +1,9 @@",
      "+export async function sha256Hex(text) {",
      "+  const data = new TextEncoder().encode(String(text));",
      "+  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', data));",
      "+  return Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');",
      "+}",
    ].join("\n"),
  }),
]);

export function clamp(val, min, max) {
  const n = Number(val);
  if (!Number.isFinite(n)) return min;
  return Math.min(max, Math.max(min, n));
}

export function getWorkspacePreset(id) {
  return WORKSPACE_PRESETS.find((p) => p.id === id) || WORKSPACE_PRESETS[0];
}

export function getReviewLens(id) {
  return REVIEW_LENSES.find((l) => l.id === id) || REVIEW_LENSES[0];
}

// ── Line, Unified Diff & Multi-File Symbol Parser ────────────────────────────

const SYMBOL_DECL_PATTERNS = [
  /^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(/,
  /^\s*(?:export\s+)?class\s+([A-Za-z_$][\w$]*)\b/,
  /^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>/,
  /^\s*(?:async\s+)?def\s+([A-Za-z_][\w]*)\s*\(/,
  /^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_][\w]*)\s*\(/,
];

function detectSymbolDeclaration(codeLine) {
  for (const re of SYMBOL_DECL_PATTERNS) {
    const m = codeLine.match(re);
    if (m) return m[1];
  }
  return null;
}

/**
 * Parse a unified PR diff or plain source file into exact character-offset lines and
 * semantically indexable code symbols/hunks for Stage 1 Jina Code Embeddings.
 */
export function parseCodeWorkspace(rawText, fallbackFile = "workspace.ts") {
  const text = String(rawText ?? "").replace(/\r\n?/g, "\n");
  const rawLines = text.split("\n");
  const lines = [];
  let offset = 0;
  let currentFile = fallbackFile;
  let isUnifiedDiff = false;

  for (let i = 0; i < rawLines.length; i += 1) {
    const content = rawLines[i];
    const start = offset;
    const end = start + content.length;
    offset = end + 1; // account for "\n"

    let kind = "code";
    const diffGit = content.match(/^diff --git a\/(.+?) b\/(.+)$/);
    if (diffGit) {
      currentFile = diffGit[2].trim();
      isUnifiedDiff = true;
      kind = "file-header";
    } else if (/^\+\+\+\s+b\/(.+)$/.test(content)) {
      currentFile = content.replace(/^\+\+\+\s+b\//, "").trim();
      isUnifiedDiff = true;
      kind = "meta";
    } else if (/^---\s+/.test(content)) {
      isUnifiedDiff = true;
      kind = "meta";
    } else if (/^@@\s/.test(content)) {
      isUnifiedDiff = true;
      kind = "hunk";
    } else if (isUnifiedDiff && content.startsWith("+")) {
      kind = "add";
    } else if (isUnifiedDiff && content.startsWith("-")) {
      kind = "del";
    } else if (isUnifiedDiff) {
      kind = "context";
    }

    lines.push({
      lineNumber: i + 1,
      file: currentFile,
      kind,
      start,
      end,
      text: content,
    });
  }

  // Extract semantic symbols/modules for Stage 1 embedding indexing
  const symbols = [];
  const filesSeen = [];
  const pushFile = (f) => {
    if (f && !filesSeen.includes(f)) filesSeen.push(f);
  };

  for (let i = 0; i < lines.length; i += 1) {
    const ln = lines[i];
    if (ln.kind === "file-header" || ln.kind === "meta" || ln.kind === "hunk") {
      pushFile(ln.file);
      continue;
    }
    pushFile(ln.file);
  }

  // Group into function/class blocks per file, plus a top-of-file config/constants symbol when present
  let cursor = 0;
  while (cursor < lines.length) {
    const ln = lines[cursor];
    if (ln.kind === "file-header" || ln.kind === "meta" || ln.kind === "hunk") {
      cursor += 1;
      continue;
    }
    const file = ln.file;
    const stripped = ln.kind === "add" || ln.kind === "del" || ln.kind === "context"
      ? ln.text.slice(1)
      : ln.text;
    const symName = detectSymbolDeclaration(stripped);

    if (symName) {
      const startIdx = cursor;
      let endIdx = cursor;
      let scan = cursor + 1;
      while (scan < lines.length) {
        const nextLn = lines[scan];
        if (nextLn.file !== file || nextLn.kind === "file-header" || nextLn.kind === "meta") break;
        if (nextLn.kind === "hunk") break;
        const nextStripped = nextLn.kind === "add" || nextLn.kind === "del" || nextLn.kind === "context"
          ? nextLn.text.slice(1)
          : nextLn.text;
        if (detectSymbolDeclaration(nextStripped)) break;
        if (nextStripped.trim()) endIdx = scan;
        scan += 1;
        if (scan - startIdx >= 28) break;
      }
      const chunkLines = lines.slice(startIdx, endIdx + 1);
      const codeSnippet = chunkLines
        .map((l) => (l.kind === "add" || l.kind === "del" || l.kind === "context" ? l.text.slice(1) : l.text))
        .join("\n")
        .trim();
      symbols.push({
        id: `sym-${symbols.length + 1}`,
        name: symName,
        kind: /\bclass\s/.test(stripped) ? "class" : "function",
        file,
        startLine: chunkLines[0].lineNumber,
        endLine: chunkLines[chunkLines.length - 1].lineNumber,
        start: chunkLines[0].start,
        end: chunkLines[chunkLines.length - 1].end,
        snippet: codeSnippet,
        embedText: `File: ${file}\nSymbol: ${symName}\n${codeSnippet}`,
      });
      cursor = endIdx + 1;
      continue;
    }

    // Collect non-empty top-level config / credential / import statements as a module-header chunk
    if (stripped.trim()) {
      const startIdx = cursor;
      let endIdx = cursor;
      let scan = cursor + 1;
      while (scan < lines.length) {
        const nextLn = lines[scan];
        if (nextLn.file !== file || nextLn.kind === "file-header" || nextLn.kind === "meta" || nextLn.kind === "hunk") {
          break;
        }
        const nextStripped = nextLn.kind === "add" || nextLn.kind === "del" || nextLn.kind === "context"
          ? nextLn.text.slice(1)
          : nextLn.text;
        if (detectSymbolDeclaration(nextStripped)) break;
        if (nextStripped.trim()) endIdx = scan;
        scan += 1;
        if (scan - startIdx >= 14) break;
      }
      const chunkLines = lines.slice(startIdx, endIdx + 1);
      const codeSnippet = chunkLines
        .map((l) => (l.kind === "add" || l.kind === "del" || l.kind === "context" ? l.text.slice(1) : l.text))
        .join("\n")
        .trim();
      if (codeSnippet.length >= 16) {
        const baseName = file.split("/").pop() || file;
        symbols.push({
          id: `sym-${symbols.length + 1}`,
          name: `${baseName} (module config)`,
          kind: "module",
          file,
          startLine: chunkLines[0].lineNumber,
          endLine: chunkLines[chunkLines.length - 1].lineNumber,
          start: chunkLines[0].start,
          end: chunkLines[chunkLines.length - 1].end,
          snippet: codeSnippet,
          embedText: `File: ${file}\nModule Constants & Imports\n${codeSnippet}`,
        });
      }
      cursor = endIdx + 1;
      continue;
    }

    cursor += 1;
  }

  // Fallback: ensure at least one symbol chunk for short pasted snippets
  if (symbols.length === 0 && text.trim()) {
    symbols.push({
      id: "sym-1",
      name: `${fallbackFile} (snippet)`,
      kind: "module",
      file: fallbackFile,
      startLine: 1,
      endLine: lines.length,
      start: 0,
      end: text.length,
      snippet: text.trim().slice(0, 1200),
      embedText: `File: ${fallbackFile}\n${text.trim().slice(0, 1200)}`,
    });
  }

  return {
    text,
    isUnifiedDiff,
    files: filesSeen.length ? filesSeen : [fallbackFile],
    lines,
    symbols,
  };
}

/**
 * Split full text into line-aligned chunks within BERT-Small's 512-token window so neural PII
 * scanning never truncates multi-file PR diffs while keeping exact full-document offsets.
 */
export function buildPiiScanChunks(text, maxChars = PII_CHUNK_CHAR_LIMIT) {
  const src = String(text ?? "");
  if (!src.trim()) return [];
  const rawLines = src.split("\n");
  const chunks = [];
  let chunkStart = 0;
  let chunkBuf = [];
  let chunkLen = 0;
  let offset = 0;

  for (let i = 0; i < rawLines.length; i += 1) {
    const line = rawLines[i];
    const lineLen = line.length + (i < rawLines.length - 1 ? 1 : 0);
    if (chunkBuf.length > 0 && chunkLen + lineLen > maxChars) {
      const joined = chunkBuf.join("\n");
      chunks.push({ start: chunkStart, end: chunkStart + joined.length, text: joined });
      chunkStart = offset;
      chunkBuf = [line];
      chunkLen = lineLen;
    } else {
      if (chunkBuf.length === 0) chunkStart = offset;
      chunkBuf.push(line);
      chunkLen += lineLen;
    }
    offset += lineLen;
  }
  if (chunkBuf.length > 0) {
    const joined = chunkBuf.join("\n");
    if (joined.trim()) {
      chunks.push({ start: chunkStart, end: chunkStart + joined.length, text: joined });
    }
  }
  return chunks;
}

// ── Stage 1 Cosine Similarity Ranking ────────────────────────────────────────

export function cosineSimilarity(vecA, vecB) {
  if (!Array.isArray(vecA) || !Array.isArray(vecB) || vecA.length === 0 || vecA.length !== vecB.length) {
    return 0;
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < vecA.length; i += 1) {
    const a = Number(vecA[i]);
    const b = Number(vecB[i]);
    if (!Number.isFinite(a) || !Number.isFinite(b)) return 0;
    dot += a * b;
    normA += a * a;
    normB += b * b;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

export function rankSymbolsByEmbedding(symbols, symbolEmbeddings, queryEmbedding) {
  if (!Array.isArray(symbols) || !Array.isArray(symbolEmbeddings) || !Array.isArray(queryEmbedding)) {
    return [];
  }
  const ranked = symbols.map((sym, idx) => ({
    ...sym,
    score: Number(cosineSimilarity(symbolEmbeddings[idx], queryEmbedding).toFixed(4)),
  }));
  ranked.sort((a, b) => b.score - a.score || a.startLine - b.startLine);
  return ranked;
}

// ── Stage 2 Explicit Deterministic Secret / API-Key / JWT / PEM Guard ────────

export const SECRET_RULES = Object.freeze([
  Object.freeze({
    ruleId: "stripe-api-key",
    entity: "STRIPE_SECRET_KEY",
    severity: "critical",
    regex: /\b(?:sk|rk)[-_](?:live|test)[-_][A-Za-z0-9]{16,}\b/g,
  }),
  Object.freeze({
    ruleId: "stripe-webhook-secret",
    entity: "WEBHOOK_SECRET",
    severity: "critical",
    regex: /\bwhsec_[A-Za-z0-9]{16,}\b/g,
  }),
  Object.freeze({
    ruleId: "github-pat",
    entity: "GITHUB_TOKEN",
    severity: "critical",
    regex: /\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b/g,
  }),
  Object.freeze({
    ruleId: "aws-access-key",
    entity: "AWS_ACCESS_KEY",
    severity: "critical",
    regex: /\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/g,
  }),
  Object.freeze({
    ruleId: "jwt-bearer-token",
    entity: "JWT_TOKEN",
    severity: "critical",
    regex: /\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b/g,
  }),
  Object.freeze({
    ruleId: "pem-private-key",
    entity: "PRIVATE_KEY",
    severity: "critical",
    regex: /-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----/g,
  }),
  Object.freeze({
    ruleId: "db-connection-secret",
    entity: "DATABASE_URI_SECRET",
    severity: "critical",
    regex: /\b(?:postgres|postgresql|mysql|mongodb(?:\+srv)?|redis):\/\/[^:\s'"]+:[^@\s'"]+@[^\s'"]+/gi,
  }),
  Object.freeze({
    ruleId: "us-ssn-pattern",
    entity: "US_SSN",
    severity: "high",
    regex: /\b\d{3}-\d{2}-\d{4}\b/g,
  }),
]);

/**
 * Explicit deterministic code-secret companion scanner.
 * Every span carries source: "deterministic-secret-rule" (never conflated with neural model output).
 */
export function detectDeterministicSecrets(text) {
  const src = String(text ?? "");
  if (!src) return [];
  const hits = [];
  for (const rule of SECRET_RULES) {
    rule.regex.lastIndex = 0;
    let m;
    while ((m = rule.regex.exec(src)) !== null) {
      hits.push({
        start: m.index,
        end: m.index + m[0].length,
        text: m[0],
        entity: rule.entity,
        severity: rule.severity,
        score: 1.0,
        source: "deterministic-secret-rule",
        ruleId: rule.ruleId,
      });
    }
  }
  hits.sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));
  return hits;
}

export function formatRedactionPlaceholder(entity, redactionStyle = "typed", rawText = "") {
  if (redactionStyle === "mask") {
    const len = clamp(String(rawText || "").length, 4, 16);
    return "\u2588".repeat(len);
  }
  const clean = String(entity || "SECRET")
    .toUpperCase()
    .replace(/[^A-Z0-9_]+/g, "_");
  return `[REDACTED_${clean}]`;
}

const EMAIL_SPAN_RE = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/;
const EMAIL_GLOBAL_RE = /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g;

/**
 * Explicit deterministic email safety-net scanner (category: "pii") so malformed or
 * context-heavy comments never leak raw email addresses into scrubbed patches or Stage 3 prompts.
 */
export function detectDeterministicEmails(text, lines = []) {
  const src = String(text ?? "");
  if (!src) return [];
  const hits = [];
  EMAIL_GLOBAL_RE.lastIndex = 0;
  let m;
  while ((m = EMAIL_GLOBAL_RE.exec(src)) !== null) {
    const start = m.index;
    const end = start + m[0].length;
    if (lines.length > 0) {
      const owner = lines.find((l) => start >= l.start && start <= l.end);
      if (owner && (owner.kind === "file-header" || owner.kind === "meta" || owner.kind === "hunk")) {
        continue;
      }
    }
    hits.push({
      start,
      end,
      text: m[0],
      entity: "EMAIL_ADDRESS",
      category: "pii",
      severity: "medium",
      score: 1.0,
      source: "deterministic-email-rule",
      ruleId: "email-safety-net",
      priority: 0,
    });
  }
  return hits;
}

/**
 * Merge neural BERT-Small 49-label BIO PII spans with deterministic secret-prefix spans into
 * non-overlapping, character-accurate spans sorted by offset. Deterministic full-secret matches
 * take priority over partial subword overlaps so API keys, JWTs, and DB URIs are never half-redacted.
 * Multi-word neural EMAIL_ADDRESS spans are trimmed to the exact email substring rather than dropped.
 */
export function mergeSecurityFindings(
  text,
  neuralSpans = [],
  secretSpans = [],
  { minScore = DEFAULT_POLICY.piiThreshold, lines = [] } = {},
) {
  const src = String(text ?? "");
  const candidates = [];

  for (const s of secretSpans) {
    if (!Number.isFinite(s.start) || !Number.isFinite(s.end) || s.end <= s.start) continue;
    candidates.push({
      start: s.start,
      end: s.end,
      text: src.slice(s.start, s.end) || s.text || "",
      entity: String(s.entity || "API_SECRET").toUpperCase(),
      category: "secret",
      severity: s.severity || "critical",
      score: 1.0,
      source: "deterministic-secret-rule",
      ruleId: s.ruleId || "secret-rule",
      priority: 2,
    });
  }

  for (const n of neuralSpans) {
    const score = Number(n.score ?? 0);
    if (!Number.isFinite(score) || score < minScore) continue;
    let start = Number(n.start);
    let end = Number(n.end);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) continue;
    const slice = src.slice(start, end);
    const trimmed = slice.trim();
    if (!trimmed || trimmed.length < 2) continue;
    if (lines.length > 0) {
      const owner = lines.find((l) => start >= l.start && start <= l.end);
      if (owner && (owner.kind === "file-header" || owner.kind === "meta" || owner.kind === "hunk")) {
        continue;
      }
    }
    const entity = String(n.type || n.entity || "PII").toUpperCase();
    // Trim multi-word EMAIL_ADDRESS spans to the exact email address (never drop leading-word spans)
    if (entity === "EMAIL_ADDRESS") {
      const em = EMAIL_SPAN_RE.exec(slice);
      if (!em) continue;
      start += em.index;
      end = start + em[0].length;
    }
    if (entity === "URL" && /^(?:a|b)\//.test(trimmed)) continue;
    candidates.push({
      start,
      end,
      text: src.slice(start, end),
      entity,
      category: "pii",
      severity: "medium",
      score: Number(score.toFixed(4)),
      source: "bert-small-pii",
      ruleId: null,
      priority: 1,
    });
  }

  // Deterministic email safety net (priority 0: neural BERT-Small wins when present; catches misses)
  for (const e of detectDeterministicEmails(src, lines)) {
    candidates.push(e);
  }

  candidates.sort(
    (a, b) =>
      b.priority - a.priority ||
      b.end - b.start - (a.end - a.start) ||
      b.score - a.score ||
      a.start - b.start,
  );

  const accepted = [];
  for (const cand of candidates) {
    const overlaps = accepted.some((a) => cand.start < a.end && cand.end > a.start);
    if (!overlaps) accepted.push(cand);
  }
  accepted.sort((a, b) => a.start - b.start);

  return accepted.map((sp, idx) => ({
    id: `sec-${sp.start}-${sp.end}-${idx}`,
    start: sp.start,
    end: sp.end,
    text: sp.text,
    entity: sp.entity,
    category: sp.category,
    severity: sp.severity,
    score: sp.score,
    source: sp.source,
    ruleId: sp.ruleId,
  }));
}

/**
 * Pure, instant PR security gate evaluator over cached Stage 1 symbols, Stage 2 neural PII +
 * deterministic secrets, policy sliders, and operator Redact/Keep overrides.
 * Produces verdict (BLOCK MERGE | SCRUB & REVIEW | READY TO MERGE), per-line annotations, and
 * the scrubbed safe patch ready for Stage 3 MNN-Pocket review or teammate sharing.
 */
export function evaluateArchitectAudit({
  workspace,
  neuralPiiSpans = [],
  rankedSymbols = [],
  policy = DEFAULT_POLICY,
  spanOverrides = {},
}) {
  const src = String(workspace?.text ?? "");
  const piiCut = clamp(policy.piiThreshold ?? DEFAULT_POLICY.piiThreshold, 0.35, 0.95);
  const redactionStyle = policy.redactionStyle === "mask" ? "mask" : "typed";
  const blockOnPii = Boolean(policy.blockOnPii);

  const lines = workspace?.lines || [];
  const secretSpans = detectDeterministicSecrets(src);
  const merged = mergeSecurityFindings(src, neuralPiiSpans, secretSpans, { minScore: piiCut, lines });
  const findings = merged.map((sp) => {
    const override = spanOverrides[sp.id];
    const redacted = override === "keep" ? false : true;
    const ownerLine = lines.find((l) => sp.start >= l.start && sp.start <= l.end) || lines[0];
    return {
      ...sp,
      lineNumber: ownerLine?.lineNumber || 1,
      file: ownerLine?.file || workspace?.files?.[0] || "workspace.ts",
      redacted,
      replacement: formatRedactionPlaceholder(sp.entity, redactionStyle, sp.text),
      action: redacted
        ? `Redacted -> ${formatRedactionPlaceholder(sp.entity, redactionStyle, sp.text)}`
        : "Kept by reviewer override",
    };
  });

  const activeRedacted = findings.filter((f) => f.redacted);
  const secretFindings = findings.filter((f) => f.category === "secret");
  const piiFindings = findings.filter((f) => f.category === "pii");

  // Build scrubbed safe patch by replacing active redacted spans in order
  let scrubbedPatch = "";
  let cursor = 0;
  for (const sp of activeRedacted) {
    scrubbedPatch += src.slice(cursor, sp.start);
    scrubbedPatch += sp.replacement;
    cursor = sp.end;
  }
  scrubbedPatch += src.slice(cursor);

  // Merge gate verdict
  let verdict = "READY TO MERGE";
  let verdictKey = "pass";
  const reasons = [];
  if (secretFindings.length > 0) {
    verdict = "BLOCK MERGE";
    verdictKey = "block";
    reasons.push(
      `${secretFindings.length} hardcoded secret${secretFindings.length === 1 ? "" : "s"} detected (${[...new Set(secretFindings.map((s) => s.entity))].slice(0, 3).join(", ")})`,
    );
  }
  if (piiFindings.length > 0) {
    if (verdictKey === "pass") {
      verdict = blockOnPii ? "BLOCK MERGE" : "SCRUB & REVIEW";
      verdictKey = blockOnPii ? "block" : "warn";
    }
    reasons.push(
      `${piiFindings.length} neural PII span${piiFindings.length === 1 ? "" : "s"} in code/comments`,
    );
  }
  if (reasons.length === 0) {
    reasons.push("Zero hardcoded secrets and zero neural PII spans detected across this diff.");
  }

  return {
    verdict,
    verdictKey,
    reasons,
    rationale: reasons.join(" · "),
    counts: {
      totalFindings: findings.length,
      secretCount: secretFindings.length,
      piiCount: piiFindings.length,
      redactedCount: activeRedacted.length,
      symbolCount: workspace?.symbols?.length || 0,
      fileCount: workspace?.files?.length || 0,
    },
    findings,
    rankedSymbols,
    scrubbedPatch,
  };
}

// ── Stage 3 Grounded Prompt Builder (Never Feeds Unredacted Secrets!) ────────

export function buildGroundedReviewPrompt({
  title,
  query,
  lensId = "security",
  evaluation,
  topSymbols = [],
}) {
  const lens = getReviewLens(lensId);
  const safePatch = String(evaluation?.scrubbedPatch || "").trim();
  const safeLines = safePatch.split("\n");
  const topSym = (topSymbols || [])[0] || null;

  // Focus compact MNN-Pocket 0.3B on the top retrieved symbol + any redacted secret lines
  // (excluding git diff metadata headers so the 0.3B model stays grounded on real code).
  const focused = [];
  const seen = new Set();
  const pushLine = (idx) => {
    if (idx < 0 || idx >= safeLines.length || seen.has(idx)) return;
    const raw = safeLines[idx];
    if (/^(?:diff --git|---\s|\+\+\+\s|@@\s)/.test(raw)) return;
    if (!raw.trim() || raw.trim() === "+") return;
    seen.add(idx);
    focused.push(raw);
  };

  for (let i = 0; i < safeLines.length; i += 1) {
    if (/\[REDACTED_|████/.test(safeLines[i])) pushLine(i);
  }
  if (topSym) {
    for (let ln = topSym.startLine; ln <= topSym.endLine; ln += 1) {
      pushLine(ln - 1);
    }
  }
  if (focused.length < 4) {
    for (let i = 0; i < safeLines.length && focused.length < 14; i += 1) {
      pushLine(i);
    }
  }

  const snippet = focused.join("\n").slice(0, 620);
  const targetLabel = topSym ? `${topSym.file} (${topSym.name})` : title || "workspace diff";
  const secretCount = evaluation?.counts?.secretCount ?? 0;
  const note = secretCount > 0
    ? `${secretCount} hardcoded secret(s) already redacted.`
    : "No hardcoded secrets found.";

  const userPrompt =
    `Review this redacted code snippet from ${targetLabel} (${note} Focus: ${query || lens.label}):\n` +
    `${snippet}`;

  return {
    lens,
    systemPrompt: lens.systemPrompt,
    userPrompt,
  };
}

// ── OWASP Formula-Safe Exporters (.patch, .md, .json) ────────────────────────

export function sanitizeReportText(value) {
  const cleaned = String(value ?? "")
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (/^[=+\-@\t\r]/.test(cleaned)) {
    return `'${cleaned}`;
  }
  return cleaned;
}

export function parseUploadedCodeFile(rawText, filename = "upload.diff") {
  const src = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
  if (!src) return "";
  if (/\.json$/i.test(filename)) {
    try {
      const parsed = JSON.parse(src);
      if (typeof parsed?.patch === "string") return parsed.patch.trim();
      if (typeof parsed?.diff === "string") return parsed.diff.trim();
      if (typeof parsed?.code === "string") return parsed.code.trim();
    } catch {
      // Fall through to raw JSON text
    }
  }
  return src;
}

export function buildReviewAuditJson({
  title,
  presetId,
  query,
  evaluation,
  policy,
  reviewOutput = "",
  diagnostics,
  omitRawSecrets = true,
}) {
  const findings = (evaluation?.findings || []).map((f) => ({
    id: f.id,
    category: f.category,
    severity: f.severity,
    entity: sanitizeReportText(f.entity),
    file: sanitizeReportText(f.file),
    lineNumber: f.lineNumber,
    score: f.score,
    source: f.source,
    redacted: Boolean(f.redacted),
    excerpt: omitRawSecrets
      ? f.replacement || "[REDACTED]"
      : sanitizeReportText(String(f.text || "").slice(0, 140)),
  }));

  const rankedSymbols = (evaluation?.rankedSymbols || []).map((s) => ({
    id: s.id,
    name: sanitizeReportText(s.name),
    kind: s.kind,
    file: sanitizeReportText(s.file),
    startLine: s.startLine,
    endLine: s.endLine,
    cosineSimilarity: s.score,
  }));

  const payload = {
    schema: "webai.code-architect-audit.v1",
    generatedAt: new Date().toISOString(),
    workspace: {
      title: sanitizeReportText(title || "Local Code Workspace"),
      presetId: sanitizeReportText(presetId || "custom"),
      semanticQuery: sanitizeReportText(query || ""),
      verdict: evaluation?.verdict || "PENDING",
      rationale: sanitizeReportText(evaluation?.rationale || "Awaiting audit"),
    },
    privacyGuarantees: {
      zeroServerEgress: true,
      rawSecretsOmittedInAudit: Boolean(omitRawSecrets),
      owaspFormulaNeutralized: true,
      redactedPromptSentToLocalLlm: true,
    },
    policy: {
      piiThreshold: policy?.piiThreshold ?? DEFAULT_POLICY.piiThreshold,
      redactionStyle: policy?.redactionStyle || "typed",
      reviewLens: policy?.reviewLens || "security",
      maxReviewTokens: policy?.maxReviewTokens ?? DEFAULT_POLICY.maxReviewTokens,
      blockOnPii: Boolean(policy?.blockOnPii),
    },
    stages: [
      {
        stage: "stage1-code-embeddings",
        repoId: CODE_EMBED_MODEL_ID,
        revision: CODE_EMBED_REVISION,
        runtime: SHARED_RUNTIME_LABEL,
        device: "wasm",
        dtype: CODE_EMBED_DTYPE,
        sizeMB: CODE_EMBED_SIZE_MB,
        license: CODE_EMBED_LICENSE,
        inferMs: diagnostics?.embedMs ?? null,
      },
      {
        stage: "stage2-pii-secret-scanner",
        repoId: PII_MODEL_ID,
        upstreamRepoId: PII_UPSTREAM_ID,
        revision: PII_REVISION,
        runtime: SHARED_RUNTIME_LABEL,
        device: "wasm",
        dtype: PII_DTYPE,
        sizeMB: PII_SIZE_MB,
        license: PII_LICENSE,
        inferMs: diagnostics?.piiMs ?? null,
      },
      {
        stage: "stage3-local-pr-reviewer",
        repoId: REVIEWER_MODEL_ID,
        revision: REVIEWER_REVISION,
        runtime: SHARED_RUNTIME_LABEL,
        device: "wasm",
        dtype: REVIEWER_DTYPE,
        sizeMB: REVIEWER_SIZE_MB,
        license: REVIEWER_LICENSE,
        ttftMs: diagnostics?.reviewTtftMs ?? null,
        genMs: diagnostics?.reviewGenMs ?? null,
        decodeTokPerSec: diagnostics?.reviewTokPerSec ?? null,
      },
    ],
    counts: evaluation?.counts || null,
    integrity: {
      nanCount: diagnostics?.nanCount ?? 0,
      totalMs: diagnostics?.totalMs ?? null,
    },
    rankedSymbols,
    findings,
    localArchitectReview: sanitizeReportText(reviewOutput || ""),
  };
  return JSON.stringify(payload, null, 2);
}

export function buildReviewMarkdown({
  title,
  query,
  evaluation,
  reviewOutput = "",
  diagnostics,
  omitRawSecrets = true,
}) {
  const verdict = evaluation?.verdict || "PENDING";
  const c = evaluation?.counts;
  const lines = [
    `# Local Code Architect & Secret Scanner — PR Audit Report`,
    ``,
    `- **Workspace / PR:** ${sanitizeReportText(title || "Local Code Workspace")}`,
    `- **Merge Gate:** **${verdict}**`,
    `- **Rationale:** ${sanitizeReportText(evaluation?.rationale || "Awaiting audit")}`,
    `- **Semantic Query:** ${sanitizeReportText(query || "—")}`,
    `- **Execution:** 100% client-side CPU WASM (Transformers.js 3.7.5 · ${diagnostics?.nanCount ?? 0} NaN · zero source code uploaded)`,
    `- **Raw Secrets/PII in Report:** ${omitRawSecrets ? "Omitted (replaced with typed placeholders)" : "Included by reviewer choice"}`,
    ``,
    `## 3-Stage Local Pipeline Summary`,
    ``,
    `| Stage | Model | Output | Latency |`,
    `| --- | --- | --- | --- |`,
    `| 1. Semantic Code Index | \`${CODE_EMBED_MODEL_ID}\` (162 MB q8) | ${c ? `${c.symbolCount} symbols across ${c.fileCount} file(s)` : "—"} | ${diagnostics?.embedMs ?? "—"} ms |`,
    `| 2. Secret & PII Guard | \`${PII_MODEL_ID}\` (28.75 MB q8) + Secret Rules | ${c ? `${c.secretCount} secrets · ${c.piiCount} PII (${c.redactedCount} redacted)` : "—"} | ${diagnostics?.piiMs ?? "—"} ms |`,
    `| 3. Local PR Reviewer | \`${REVIEWER_MODEL_ID}\` (368.5 MB int8) | ${diagnostics?.reviewTokPerSec ? `${diagnostics.reviewTokPerSec} tok/s (TTFT ${diagnostics.reviewTtftMs} ms)` : "—"} | ${diagnostics?.reviewGenMs ?? "—"} ms |`,
    ``,
    `## Local Architect Review (MNN-Pocket 0.3B)`,
    ``,
    reviewOutput ? reviewOutput.trim() : "_Run a 3-stage audit to stream local PR review notes._",
    ``,
    `## Top Semantic Symbol Matches`,
    ``,
  ];

  const syms = evaluation?.rankedSymbols || [];
  if (!syms.length) {
    lines.push(`No symbols indexed yet.`);
  } else {
    for (const s of syms.slice(0, 6)) {
      lines.push(
        `- **\`${sanitizeReportText(s.name)}\`** (\`${sanitizeReportText(s.file)}:${s.startLine}-${s.endLine}\`) — cosine \`${Number(s.score ?? 0).toFixed(3)}\``,
      );
    }
  }

  lines.push(``, `## Secret & PII Findings (${evaluation?.findings?.length || 0})`, ``);
  if (!evaluation?.findings?.length) {
    lines.push(`Zero secrets or PII spans detected.`);
  } else {
    for (const f of evaluation.findings) {
      const snippet = omitRawSecrets
        ? f.replacement || "[REDACTED]"
        : sanitizeReportText(String(f.text || "").slice(0, 120));
      lines.push(
        `- **[${f.category.toUpperCase()}] ${sanitizeReportText(f.entity)}** at \`${sanitizeReportText(f.file)}:${f.lineNumber}\` (score \`${Number(f.score ?? 0).toFixed(2)}\`, source \`${f.source}\`): \`${snippet}\``,
      );
    }
  }

  lines.push(``, `## Scrubbed Safe Patch`, ``, "```diff", evaluation?.scrubbedPatch || "", "```", ``);
  return lines.join("\n");
}
