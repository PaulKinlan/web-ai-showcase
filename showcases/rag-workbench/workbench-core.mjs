// Pure, browser-free retrieval, 2D PCA projection, fusion, chunking, and export engine
// for /showcases/rag-workbench/ (Local Hybrid Search & Rerank Workbench).
//
// Zero DOM dependencies so Node unit tests verify BM25, chunking, deterministic power-iteration
// 2D PCA + out-of-sample query projection, RRF & alpha blend fusion, Kendall's tau, rank-delta
// analytics, and Markdown / formula-safe CSV / JSON exports deterministically.

export const EMBED_MODEL_ID = "Xenova/all-MiniLM-L6-v2";
export const RERANK_MODEL_ID = "Xenova/ms-marco-MiniLM-L-6-v2";

export const DEFAULT_BM25 = Object.freeze({ k1: 1.5, b: 0.75 });
export const DEFAULT_CHUNK_OPTS = Object.freeze({
  maxChars: 280,
  overlapChars: 48,
  maxChunks: 48,
});

const STOP_WORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "do", "does", "did",
  "for", "from", "had", "has", "have", "he", "her", "hers", "him", "his", "how", "i",
  "if", "in", "into", "is", "it", "its", "just", "me", "my", "of", "on", "or", "our",
  "ours", "out", "she", "so", "some", "such", "than", "that", "the", "their", "theirs",
  "them", "then", "there", "these", "they", "this", "those", "to", "too", "up", "us",
  "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
  "why", "will", "with", "would", "you", "your", "yours",
]);

// ── 4 Curated Corpora with Adversarial Queries ──────────────────────────────────────────────────

export const CORPORA = Object.freeze([
  {
    id: "policy-clauses",
    shortLabel: "Legal & Policy",
    title: "Product & Legal Policy Clauses",
    domain: "Compliance & Terms",
    description:
      "Data deletion SLAs, open-source model licensing, breach disclosure windows, and billing disputes.",
    defaultQuery: "can we keep customer telemetry after they delete their workspace?",
    queries: [
      {
        label: "Precision clause",
        query: "can we keep customer telemetry after they delete their workspace?",
        note: "Decoys repeat 'customer', 'telemetry', 'keep', and 'workspace'; the binding retention clause mandates 30-day purge.",
      },
      {
        label: "OSS licensing",
        query: "which open-source model weights allow commercial SaaS redistribution?",
        note: "Separates Apache-2.0/MIT permissive weights from CC-BY-NC non-commercial clauses.",
      },
      {
        label: "Breach SLA",
        query: "how quickly must we notify affected accounts after a confirmed secret leak?",
        note: "Pinpoints the binding 72-hour incident notification clause.",
      },
    ],
    chunks: [
      {
        id: "LP-01",
        title: "Section 4.2 — Post-Termination Data Erasure",
        section: "Data Retention",
        cluster: "Data Retention",
        text:
          "Retaining tenant telemetry after account closure is prohibited: upon workspace deletion, all operational diagnostic events, usage analytics, and user records are cryptographically purged from active stores and backups within 30 calendar days, excluding statutory tax invoices.",
      },
      {
        id: "LP-02",
        title: "Section 2.7 — Live Workspace Dashboard Widgets",
        section: "Product Features",
        cluster: "Security",
        text:
          "Active workspace admins can keep live telemetry chart widgets pinned to shared team boards during an active subscription, or click delete on individual UI panels to declutter their layout.",
      },
      {
        id: "LP-03",
        title: "Section 8.1 — Permissive Commercial Model Licenses",
        section: "Third-Party AI Weights",
        cluster: "Licensing",
        text:
          "Model checkpoints published under Apache-2.0 or MIT licenses (such as all-MiniLM-L6-v2 and ms-marco-MiniLM-L-6-v2) permit unrestricted commercial SaaS deployment, bundling, and derivative fine-tuning provided upstream copyright and NOTICE files are retained.",
      },
      {
        id: "LP-04",
        title: "Section 8.4 — Non-Commercial Research Restrictions",
        section: "Third-Party AI Weights",
        cluster: "Licensing",
        text:
          "Weights carrying CC-BY-NC-4.0 or research-only academic licenses are strictly prohibited in paid production tiers and customer-facing bundles unless a separate commercial redistribution addendum has been signed with the copyright holder.",
      },
      {
        id: "LP-05",
        title: "Section 6.3 — Security Incident & Credential Breach Notice",
        section: "Security Commitments",
        cluster: "Security",
        text:
          "Within 72 hours of confirming unauthorized disclosure of customer API tokens, signing keys, or private tenant data, Security Engineering must revoke exposed credentials and issue a written incident advisory to all impacted workspace administrators.",
      },
      {
        id: "LP-06",
        title: "Section 4.5 — Statutory Accounting Record Retention",
        section: "Data Retention",
        cluster: "Data Retention",
        text:
          "Regardless of account cancellation, signed VAT receipts, payment settlement ledgers, and credit memos must be archived in append-only cold storage for seven years to satisfy regional financial audit statutes.",
      },
      {
        id: "LP-07",
        title: "Section 5.1 — Subscription Proration & Refund Window",
        section: "Billing Terms",
        cluster: "Billing",
        text:
          "Annual enterprise plans downgraded mid-term receive prorated service credits applied to the next renewal cycle. Full refunds to the original payment method are honored only within 14 days of initial purchase or following documented SLA breaches.",
      },
      {
        id: "LP-08",
        title: "Section 5.4 — Disputed Invoice Hold Procedure",
        section: "Billing Terms",
        cluster: "Billing",
        text:
          "Customers contesting metered overage line items in good faith within 30 days of invoice issuance will not experience service suspension on the disputed portion while billing operations audits raw usage logs.",
      },
      {
        id: "LP-09",
        title: "Section 6.1 — Encryption in Transit and at Rest",
        section: "Security Commitments",
        cluster: "Security",
        text:
          "All customer payloads transmitted to cloud endpoints are protected with TLS 1.3 and persisted with AES-256-GCM using tenant-isolated KMS keys rotated every 90 days; local browser-only tools never transmit inputs off-device.",
      },
      {
        id: "LP-10",
        title: "Section 4.8 — Anonymized Aggregate Capacity Counters",
        section: "Data Retention",
        cluster: "Data Retention",
        text:
          "Irreversibly aggregated cluster-level CPU and memory counters containing zero tenant identifiers, IP addresses, or payload fragments are exempt from erasure requests and retained solely for hardware capacity forecasting.",
      },
      {
        id: "LP-11",
        title: "Section 7.2 — Subprocessor Advance Notification",
        section: "Compliance",
        cluster: "Licensing",
        text:
          "We publish a current registry of infrastructure subprocessors and provide enterprise customers at least 30 days advance notice before onboarding any new vendor that processes personal data.",
      },
      {
        id: "LP-12",
        title: "Section 5.8 — Automatic Overage Soft Caps",
        section: "Billing Terms",
        cluster: "Billing",
        text:
          "Workspaces approaching 80% and 100% of their monthly API quota receive automated alerts, and optional hard spending limits can throttle non-critical background sync jobs rather than incurring surprise overage charges.",
      },
    ],
  },
  {
    id: "web-perf",
    shortLabel: "Web Performance",
    title: "Web Performance & Browser Internals",
    domain: "Frontend Systems",
    description:
      "Rendering pipeline, critical path blocking, Core Web Vitals, and worker scheduling.",
    defaultQuery: "why does the first paint stall even after HTML arrives?",
    queries: [
      {
        label: "Synonym gap",
        query: "why does the first paint stall even after HTML arrives?",
        note: "Lexical decoys repeat 'first', 'paint', and 'HTML'; the real cause discusses CSSOM render-blocking.",
      },
      {
        label: "Main-thread INP",
        query: "how to keep typing snappy while running heavy wasm work",
        note: "Maps casual phrasing ('typing snappy') onto INP budgets and Web Worker offloading.",
      },
      {
        label: "Layout stability",
        query: "prevent scrollbar jumps when deferred offscreen sections render",
        note: "Targets content-visibility paired with contain-intrinsic-size.",
      },
    ],
    chunks: [
      {
        id: "WP-01",
        title: "Render-Blocking Stylesheets & CSSOM",
        section: "Critical Rendering Path",
        cluster: "Rendering",
        text:
          "A browser cannot draw the first visible frame until every external stylesheet finishes downloading and parsing into the CSSOM tree. Even after document markup is already fetched and parsed in memory, blocking CSS halts visual rendering to avoid flashing unstyled layouts.",
      },
      {
        id: "WP-02",
        title: "CSS Houdini Paint Worklets",
        section: "Custom Graphics API",
        cluster: "Rendering",
        text:
          "The CSS Paint API lets authors register procedural paint worklets for decorative borders and checkerboard fills. Right after the HTML document arrives, calling CSS.paintWorklet.addModule() loads the first paint script so custom gradients render on resize.",
      },
      {
        id: "WP-03",
        title: "Preload Scanner & Early Resource Discovery",
        section: "Document Parsing",
        cluster: "Networking",
        text:
          "As soon as the first HTML bytes arrive over the network, the speculative preload scanner looks ahead for stylesheets, fonts, and hero images, queuing high-priority fetches before synchronous scripts pause the parser.",
      },
      {
        id: "WP-04",
        title: "Offloading Heavy Compute to Web Workers",
        section: "Interaction to Next Paint",
        cluster: "JavaScript",
        text:
          "Executing synchronous ONNX or WebAssembly tensor passes directly on the UI thread freezes keystrokes and blows past the 200 ms Interaction to Next Paint threshold. Moving inference into a dedicated module worker keeps typing, scrolling, and focus transitions responsive.",
      },
      {
        id: "WP-05",
        title: "Deferring Offscreen Subtrees with content-visibility",
        section: "Layout & Paint Containment",
        cluster: "Rendering",
        text:
          "Applying content-visibility: auto skips layout and raster work for below-the-fold cards until they approach the viewport. Always pair it with contain-intrinsic-size: auto <height> so offscreen blocks keep a realistic placeholder height instead of collapsing to zero and jerking the scrollbar.",
      },
      {
        id: "WP-06",
        title: "Server-Sent Events over HTML Streaming",
        section: "Realtime Transport",
        cluster: "Networking",
        text:
          "After the HTML shell arrives in the browser, Server-Sent Events keep a unidirectional HTTP/2 channel open for live stock tickers and build logs. Setting Cache-Control: no-transform prevents intermediate CDN proxies from buffering newline-delimited frames.",
      },
      {
        id: "WP-07",
        title: "Font Display Swap & FOIT Avoidance",
        section: "Typography Loading",
        cluster: "Rendering",
        text:
          "Custom web fonts without font-display: swap hide text glyphs for up to three seconds while the WOFF2 binary downloads. Using fallback metrics and preloading the primary serif face prevents invisible headings on initial load.",
      },
      {
        id: "WP-08",
        title: "Fetch Priority for Hero LCP Images",
        section: "Resource Hints",
        cluster: "Networking",
        text:
          "Tagging the Largest Contentful Paint hero photograph with fetchpriority='high' elevates it ahead of below-the-fold thumbnails in Chromium's network scheduler, trimming hero paint latency by hundreds of milliseconds on congested links.",
      },
      {
        id: "WP-09",
        title: "Yielding Long Tasks with scheduler.yield",
        section: "Task Scheduling",
        cluster: "JavaScript",
        text:
          "Breaking multi-hundred-millisecond parsing loops into smaller slices with scheduler.yield() lets pending pointer clicks and input events cut to the front of the event queue instead of waiting behind non-urgent background work.",
      },
      {
        id: "WP-10",
        title: "Service Worker App-Shell Caching",
        section: "Offline Resilience",
        cluster: "Caching",
        text:
          "A network-first service worker strategy caches static HTML, stylesheets, and ES modules so repeat visits render immediately even on flaky connections, while leaving large ML weight caches exclusively to runtime-managed Cache Storage.",
      },
      {
        id: "WP-11",
        title: "HTTP/3 QUIC Connection Migration",
        section: "Transport Layer",
        cluster: "Networking",
        text:
          "QUIC eliminates head-of-line blocking across independent streams over UDP and preserves active sessions when a mobile device switches from office Wi-Fi to cellular data without repeating a full TCP+TLS handshake.",
      },
      {
        id: "WP-12",
        title: "Back/Forward Cache Eligibility",
        section: "Navigation Caching",
        cluster: "Caching",
        text:
          "Avoiding legacy unload listeners and releasing open IndexedDB transactions on pagehide keeps pages eligible for the browser back/forward cache, turning history navigations into instant memory restorations.",
      },
    ],
  },
  {
    id: "local-ai",
    shortLabel: "Local AI & Privacy",
    title: "Local AI & Browser Runtime Architecture",
    domain: "On-Device ML",
    description:
      "WASM vs WebGPU execution, INT8 quantization, shared Cache Storage, and zero-upload guarantees.",
    defaultQuery: "browser models that do NOT require WebGPU",
    queries: [
      {
        label: "Negation trap",
        query: "browser models that do NOT require WebGPU",
        note: "Tests a classic negation trap: both BM25 and compact 6-layer MiniLM models can still favor 'require WebGPU' passages, illustrating why inspecting live logits matters.",
      },
      {
        label: "Zero re-download",
        query: "why returning visitors skip re-downloading model weights",
        note: "Connects repeat visits to IndexedDB validation records and shared Cache Storage.",
      },
      {
        label: "Memory budget",
        query: "shrinking transformer weights to fit under browser tab RAM limits",
        note: "Matches 'shrinking' & 'tab RAM limits' to INT8/Q4 quantization and WASM 4 GB ceilings.",
      },
    ],
    chunks: [
      {
        id: "AI-01",
        title: "Universal CPU Execution via ONNX Runtime WASM",
        section: "Portable Runtimes",
        cluster: "Runtimes",
        text:
          "Compact INT8 encoders and rerankers such as all-MiniLM-L6-v2 and Silero VAD do not require WebGPU at all. Compiled to WebAssembly SIMD, they execute on ordinary CPU threads across laptops, phones, and headless environments with no graphics adapter.",
      },
      {
        id: "AI-02",
        title: "WebGPU Shaders for Multi-Billion Chat LLMs",
        section: "GPU Acceleration",
        cluster: "Runtimes",
        text:
          "Autoregressive 3B to 8B browser models strictly require WebGPU compute shaders and shader-f16 extensions to sustain interactive decoding. When navigator.gpu.requestAdapter() returns null, those GPU-only checkpoints refuse to run.",
      },
      {
        id: "AI-03",
        title: "WebLLM Prebuilt WebGPU Shader Bundles",
        section: "GPU Acceleration",
        cluster: "Runtimes",
        text:
          "WebLLM compiles Llama and Qwen weights into TVM WebGPU compute pipelines. Those browser models require WebGPU storage buffers exceeding 2 GB of VRAM, so software-rendered tabs and unsupported GPUs fail capability checks.",
      },
      {
        id: "AI-04",
        title: "INT8 & Q4 Weight Quantization Trade-Offs",
        section: "Model Compression",
        cluster: "Quantization",
        text:
          "Quantizing 32-bit floating-point transformer parameters down to 8-bit integers cuts download footprint by roughly 4x (for example 90 MB down to 23 MB for MiniLM-L6) while preserving ranking correlation well inside browser tab memory caps.",
      },
      {
        id: "AI-05",
        title: "Shared Cache Storage & Auto-Initialisation",
        section: "Storage Lifecycle",
        cluster: "Caching",
        text:
          "Transformers.js stores verified ONNX shards inside the browser Cache API while a lightweight IndexedDB ledger records validated model keys. On subsequent visits, pages detect the intact local files and boot automatically with zero network transfers.",
      },
      {
        id: "AI-06",
        title: "Explicit Memory Release via Worker Termination",
        section: "Memory Hygiene",
        cluster: "Caching",
        text:
          "Calling worker.terminate() drops the entire WebAssembly linear memory heap and ONNX Runtime arena back to the operating system while keeping downloaded weight files safely on disk for instant re-initialisation.",
      },
      {
        id: "AI-07",
        title: "Avoiding Double-Storage in Service Workers",
        section: "Storage Quotas",
        cluster: "Caching",
        text:
          "Never mirror multi-megabyte .onnx weights inside a custom service worker cache. Serving model fetches via caches.match() across existing caches prevents doubling quota consumption and triggering premature browser storage eviction.",
      },
      {
        id: "AI-08",
        title: "Zero-Upload Private Inference Boundary",
        section: "Privacy Architecture",
        cluster: "Privacy",
        text:
          "Once model weights reside locally, every query, pasted legal clause, or clinical note is tokenized and scored exclusively inside the browser sandbox. Inspecting the DevTools Network tab confirms zero payload bytes leave the device during search.",
      },
      {
        id: "AI-09",
        title: "Mean Pooling & L2 Normalization for Bi-Encoders",
        section: "Vector Geometry",
        cluster: "Quantization",
        text:
          "Sentence-Transformers average non-padding token vectors into a single 384-dimensional representation and normalize it to unit length. Because both query and passage are encoded independently, cosine similarity reduces to a fast dot product.",
      },
      {
        id: "AI-10",
        title: "Cross-Encoder Joint Self-Attention",
        section: "Neural Reranking",
        cluster: "Quantization",
        text:
          "Unlike bi-encoders, a cross-encoder concatenates [CLS] query [SEP] passage [SEP] so every transformer attention head compares query words directly against passage words, catching subtle negations and exact predicate matches.",
      },
      {
        id: "AI-11",
        title: "WASM32 4 GB Address Space Ceiling",
        section: "Browser Limits",
        cluster: "Runtimes",
        text:
          "Standard 32-bit WebAssembly modules cannot address more than 4 GB of linear memory—and practical browser tab caps sit closer to 1.5–2 GB—making sub-50 MB specialized pipelines dramatically more dependable than monolithic checkpoints.",
      },
      {
        id: "AI-12",
        title: "Content-Hash Asset Provenance",
        section: "Supply Chain Integrity",
        cluster: "Privacy",
        text:
          "Recording SHA-256 hashes and verified upstream model licenses ensures visitors know exactly which checkpoint and Apache-2.0 or MIT artifact is executing on their hardware.",
      },
    ],
  },
  {
    id: "sre-runbooks",
    shortLabel: "SRE Postmortems",
    title: "Incident Postmortems & SRE Runbooks",
    domain: "Production Ops",
    description:
      "TLS rotation outages, database connection exhaustion, webhook retries, and alert triage.",
    defaultQuery: "users see blank error pages right after midnight certificate rollover",
    queries: [
      {
        label: "Synonym-rich ops",
        query: "users see blank error pages right after midnight certificate rollover",
        note: "True incident uses 'TLS handshake', 'SNI leaf chains', and 'ACME rotation at 00:00 UTC'—almost zero keyword overlap.",
      },
      {
        label: "DB saturation",
        query: "checkout writes freeze because database slots are all busy",
        note: "Connects 'writes freeze / slots busy' to PgBouncer transaction pool starvation.",
      },
      {
        label: "Idempotency bug",
        query: "customers charged twice when payment webhook workers retry",
        note: "Targets missing idempotency keys under at-least-once queue delivery.",
      },
    ],
    chunks: [
      {
        id: "SR-01",
        title: "Stale SNI Leaf Chain After 00:00 UTC ACME Rotation",
        section: "Postmortem #412",
        cluster: "Edge & TLS",
        text:
          "At 00:00 UTC automated ACME TLS renewal rotated the origin leaf key, but edge Envoy proxies kept serving the expired intermediate bundle from an un-reloaded SDS cache. Clients aborted the TLS handshake before any HTTP payload rendered, showing blank error screens worldwide.",
      },
      {
        id: "SR-02",
        title: "Midnight Archival Cron & Static Error Templates",
        section: "Batch Maintenance",
        cluster: "Observability",
        text:
          "During the monthly billing rollover at midnight, an archival job snapshots static HTML 404 error page templates and tax exemption certificate PDFs into cold object storage for compliance reviewers.",
      },
      {
        id: "SR-03",
        title: "PgBouncer Pool Exhaustion from Idle Transactions",
        section: "Postmortem #389",
        cluster: "Database",
        text:
          "A slow third-party tax API call executed inside an open PostgreSQL BEGIN block held connections in idle-in-transaction state. Within ninety seconds all 200 PgBouncer transaction pool slots saturated and checkout INSERT statements timed out.",
      },
      {
        id: "SR-04",
        title: "Idempotency Keys for At-Least-Once Payment Webhooks",
        section: "Runbook: Billing Queue",
        cluster: "Queues",
        text:
          "Queue consumers guarantee at-least-once delivery, meaning transient timeouts replay the same Stripe event payload. Enforcing a unique constraint on (provider_event_id) inside the ledger write transaction prevents double-billing during worker retries.",
      },
      {
        id: "SR-05",
        title: "Read Replica Lag During Schema Backfills",
        section: "Runbook: PostgreSQL",
        cluster: "Database",
        text:
          "Unthrottled UPDATE backfills flood WAL segments faster than streaming replicas can replay them, pushing read lag past 45 seconds. Batch updates in 1,000-row chunks with 50 ms sleeps and pause whenever pg_stat_replication lag exceeds 2 seconds.",
      },
      {
        id: "SR-06",
        title: "Circuit Breakers & Jittered Exponential Backoff",
        section: "Resilience Patterns",
        cluster: "Queues",
        text:
          "Synchronized fixed-interval retries amplify a brief upstream hiccup into a thundering herd that keeps the dependency pinned at 100% CPU. Full-jitter exponential backoff paired with a half-open circuit breaker lets downstream pools recover.",
      },
      {
        id: "SR-07",
        title: "OCSP Stapling Failure on Isolated Egress Firewalls",
        section: "Runbook: Edge TLS",
        cluster: "Edge & TLS",
        text:
          "When egress security groups block outbound port 80 to the CA OCSP responder, edge listeners stop stapling fresh revocation proofs, forcing browsers to perform synchronous revocation lookups that add 400 ms to cold connections.",
      },
      {
        id: "SR-08",
        title: "Dead-Letter Queue Poison Pill Quarantine",
        section: "Runbook: Async Workers",
        cluster: "Queues",
        text:
          "Malformed JSON payloads that crash deserialization must route to a dead-letter queue after three attempts rather than requeuing indefinitely and starving healthy consumer concurrency.",
      },
      {
        id: "SR-09",
        title: "High-Cardinality Metric Labels Causing Prometheus OOM",
        section: "Postmortem #401",
        cluster: "Observability",
        text:
          "Tagging HTTP latency histograms with raw user_id and request_uuid exploded active time-series cardinality from 120k to 14M overnight, OOM-killing Prometheus scrapers and blinding on-call dashboards.",
      },
      {
        id: "SR-10",
        title: "DNS Negative Caching After Misconfigured CNAME",
        section: "Runbook: Edge Traffic",
        cluster: "Edge & TLS",
        text:
          "Deleting an active DNS record before provisioning its replacement lets recursive resolvers cache NXDOMAIN for the SOA minimum TTL (often 300–900 seconds), prolonging user-visible downtime even after the zone file is fixed.",
      },
      {
        id: "SR-11",
        title: "PostgreSQL Autovacuum Wraparound Protection",
        section: "Runbook: Storage",
        cluster: "Database",
        text:
          "Long-lived analytical queries pin transaction horizons and stop autovacuum from reclaiming dead tuples, bloating tables and risking emergency transaction-ID wraparound read-only mode.",
      },
      {
        id: "SR-12",
        title: "Synthetic Canary Probes for Regional Failover",
        section: "Runbook: Alerting",
        cluster: "Observability",
        text:
          "Multi-region synthetic probes check TLS chain expiry, DNS resolution, and end-to-end API writes every 30 seconds, paging on-call 14 days before any certificate expiration threshold.",
      },
    ],
  },
]);

export function getCorpusById(id) {
  return CORPORA.find((c) => c.id === id) || CORPORA[0];
}

export function computeCorpusSignature(id, chunks) {
  const list = Array.isArray(chunks) ? chunks : [];
  return `${id ?? ""}\0${list.length}\0${list.map((c) => `${c.id ?? ""}\0${c.title ?? ""}\0${c.text ?? ""}`).join("\x1f")}`;
}

// ── Deterministic Text Chunker & Uploaded Corpus Parser ─────────────────────────────────────────

export function estimateTokens(text) {
  const words = String(text ?? "").trim().split(/\s+/).filter(Boolean).length;
  return Math.max(0, Math.round(words * 1.33));
}

function snapOverlapStart(str, rawStart) {
  if (rawStart <= 0) return 0;
  // Advance past a partial word boundary if one occurs within 18 chars so overlaps start cleanly
  const limit = Math.min(str.length, rawStart + 18);
  for (let i = rawStart; i < limit; i++) {
    if (/\s/.test(str[i])) {
      let j = i;
      while (j < str.length && /\s/.test(str[j])) j++;
      if (j < str.length) return j;
    }
  }
  return rawStart;
}

export function chunkText(
  rawText,
  {
    maxChars = DEFAULT_CHUNK_OPTS.maxChars,
    overlapChars = DEFAULT_CHUNK_OPTS.overlapChars,
    maxChunks = DEFAULT_CHUNK_OPTS.maxChunks,
    defaultCluster = "Custom",
  } = {},
) {
  const normalized = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) return { chunks: [], truncatedCount: 0 };

  const safeMax = Math.max(80, Math.min(1200, Math.round(Number(maxChars) || DEFAULT_CHUNK_OPTS.maxChars)));
  const safeOverlap = Math.max(
    0,
    Math.min(Math.floor(safeMax * 0.45), Math.round(Number(overlapChars) || 0)),
  );
  const safeCap = Math.max(1, Math.round(Number(maxChunks) || DEFAULT_CHUNK_OPTS.maxChunks));

  // Split into sections by Markdown headings (# Heading) or blank-line paragraphs while tracking offsets.
  const blocks = [];
  const paraRe = /\n\s*\n+/g;
  let cursor = 0;
  let currentHeading = "Passage";
  let sectionIdx = 0;

  const pushParagraph = (paraText, startOffset) => {
    const trimmed = paraText.trim();
    if (!trimmed) return;
    const leadWs = paraText.indexOf(trimmed);
    const absStart = startOffset + Math.max(0, leadWs);

    // Check if the paragraph begins with a Markdown heading line
    const lines = trimmed.split("\n");
    const headingMatch = lines[0].match(/^#{1,4}\s+(.+)$/);
    if (headingMatch) {
      currentHeading = headingMatch[1].trim();
      sectionIdx++;
      const rest = lines.slice(1).join(" ").trim();
      if (!rest) return;
      const restOffset = absStart + lines[0].length + 1;
      blocks.push({
        section: currentHeading,
        cluster: `Section ${Math.max(1, Math.min(4, ((sectionIdx - 1) % 4) + 1))}`,
        text: rest.replace(/\s+/g, " "),
        charStart: restOffset,
      });
      return;
    }

    blocks.push({
      section: currentHeading,
      cluster: sectionIdx > 0
        ? `Section ${((sectionIdx - 1) % 4) + 1}`
        : defaultCluster,
      text: trimmed.replace(/\s+/g, " "),
      charStart: absStart,
    });
  };

  let m;
  while ((m = paraRe.exec(normalized)) !== null) {
    pushParagraph(normalized.slice(cursor, m.index), cursor);
    cursor = m.index + m[0].length;
  }
  pushParagraph(normalized.slice(cursor), cursor);

  // Sub-chunk any block longer than safeMax using sentence-aware boundaries + overlap.
  const allChunks = [];
  for (const blk of blocks) {
    const txt = blk.text;
    if (txt.length <= safeMax) {
      allChunks.push({
        section: blk.section,
        cluster: blk.cluster,
        text: txt,
        charStart: blk.charStart,
        charEnd: blk.charStart + txt.length,
        hasOverlap: false,
      });
      continue;
    }

    let pos = 0;
    let firstPiece = true;
    while (pos < txt.length) {
      let end = Math.min(txt.length, pos + safeMax);
      if (end < txt.length) {
        // Prefer sentence end within the second half of the window, else last whitespace
        const windowStr = txt.slice(pos, end);
        const minSplit = Math.floor(safeMax * 0.45);
        let splitAt = -1;
        for (let i = windowStr.length - 1; i >= minSplit; i--) {
          if (/[.!?]/.test(windowStr[i]) && (i + 1 === windowStr.length || /\s/.test(windowStr[i + 1]))) {
            splitAt = i + 1;
            break;
          }
        }
        if (splitAt < 0) {
          const lastSpace = windowStr.lastIndexOf(" ");
          if (lastSpace >= minSplit) splitAt = lastSpace;
        }
        if (splitAt > 0) end = pos + splitAt;
      }

      const slice = txt.slice(pos, end).trim();
      if (slice) {
        const leadingTrim = txt.slice(pos, end).indexOf(slice);
        const absStart = blk.charStart + pos + Math.max(0, leadingTrim);
        allChunks.push({
          section: blk.section,
          cluster: blk.cluster,
          text: slice,
          charStart: absStart,
          charEnd: absStart + slice.length,
          hasOverlap: !firstPiece && safeOverlap > 0,
        });
      }

      if (end >= txt.length) break;
      const nextPos = safeOverlap > 0
        ? snapOverlapStart(txt, Math.max(pos + 1, end - safeOverlap))
        : end;
      // Guarantee strict forward progress on unbroken tokens
      pos = nextPos > pos ? nextPos : end;
      while (pos < txt.length && /\s/.test(txt[pos])) pos++;
      firstPiece = false;
    }
  }

  const truncatedCount = Math.max(0, allChunks.length - safeCap);
  const kept = allChunks.slice(0, safeCap).map((c, idx) => {
    const id = `CH-${String(idx + 1).padStart(2, "0")}`;
    const previewTitle = c.text.split(/[.!?]/)[0].trim();
    const title = previewTitle.length > 48
      ? `${previewTitle.slice(0, 47).trimEnd()}…`
      : (previewTitle || `Chunk ${idx + 1}`);
    return {
      id,
      index: idx,
      title,
      section: c.section,
      cluster: c.cluster,
      text: c.text,
      charStart: c.charStart,
      charEnd: c.charEnd,
      charLength: c.text.length,
      tokenEstimate: estimateTokens(c.text),
      hasOverlap: c.hasOverlap,
    };
  });

  return { chunks: kept, truncatedCount };
}

export function parseUploadedCorpus(filename, rawText, chunkOpts = {}) {
  const name = String(filename || "custom-document.txt");
  const lower = name.toLowerCase();
  const baseTitle = name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").trim() || "Custom Corpus";

  if (lower.endsWith(".json")) {
    let parsed;
    try {
      parsed = JSON.parse(String(rawText ?? ""));
    } catch (err) {
      throw new Error(`Invalid JSON corpus file: ${err?.message || err}`);
    }

    const rawItems = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.chunks)
      ? parsed.chunks
      : Array.isArray(parsed?.documents)
      ? parsed.documents
      : Array.isArray(parsed?.passages)
      ? parsed.passages
      : null;

    if (!rawItems || rawItems.length === 0) {
      throw new Error("JSON file must be a non-empty array of strings/objects or contain a chunks[] array.");
    }

    const cap = Math.max(1, Math.round(Number(chunkOpts.maxChunks) || DEFAULT_CHUNK_OPTS.maxChunks));
    const normalized = [];
    for (let i = 0; i < rawItems.length; i++) {
      const item = rawItems[i];
      const text = typeof item === "string"
        ? item.trim()
        : String(item?.text ?? item?.content ?? item?.passage ?? "").trim();
      if (!text) continue;
      const idx = normalized.length;
      normalized.push({
        id: typeof item === "object" && item?.id ? String(item.id) : `JS-${String(idx + 1).padStart(2, "0")}`,
        index: idx,
        title: typeof item === "object" && item?.title
          ? String(item.title)
          : (text.length > 48 ? `${text.slice(0, 47).trimEnd()}…` : text),
        section: typeof item === "object" && item?.section ? String(item.section) : "JSON Import",
        cluster: typeof item === "object" && item?.cluster ? String(item.cluster) : "Imported",
        text,
        charStart: 0,
        charEnd: text.length,
        charLength: text.length,
        tokenEstimate: estimateTokens(text),
        hasOverlap: false,
      });
    }
    if (normalized.length === 0) {
      throw new Error("JSON corpus contained zero non-empty text passages.");
    }
    const truncatedCount = Math.max(0, normalized.length - cap);
    return {
      title: (!Array.isArray(parsed) && parsed?.title) ? String(parsed.title) : baseTitle,
      suggestedQuery: (!Array.isArray(parsed) && parsed?.query) ? String(parsed.query) : "",
      format: "json",
      chunks: normalized.slice(0, cap),
      truncatedCount,
    };
  }

  const { chunks, truncatedCount } = chunkText(rawText, chunkOpts);
  if (chunks.length === 0) {
    throw new Error("Uploaded text file contains no readable passages.");
  }
  return {
    title: baseTitle,
    suggestedQuery: "",
    format: lower.endsWith(".md") || lower.endsWith(".markdown") ? "markdown" : "text",
    chunks,
    truncatedCount,
  };
}

// ── BM25 Lexical Scorer (Okapi BM25, k1=1.5, b=0.75) ────────────────────────────────────────────

export function tokenize(text, { removeStopWords = true } = {}) {
  const raw = String(text ?? "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
  if (!raw) return [];
  const parts = raw.split(/\s+/);
  const out = [];
  for (const tok of parts) {
    if (tok.length < 2) continue;
    if (removeStopWords && STOP_WORDS.has(tok)) continue;
    out.push(tok);
  }
  return out;
}

export function scoreBm25(query, chunks, { k1 = DEFAULT_BM25.k1, b = DEFAULT_BM25.b } = {}) {
  const list = Array.isArray(chunks) ? chunks : [];
  const N = list.length;
  if (N === 0) {
    return {
      queryTokens: [],
      avgDocLen: 0,
      results: [],
      orderedIndices: [],
    };
  }

  let qTokens = tokenize(query, { removeStopWords: true });
  let usedStopWordFallback = false;
  if (qTokens.length === 0) {
    // Fallback to keeping stop-words if the entire query consisted of short/stop words
    qTokens = tokenize(query, { removeStopWords: false });
    usedStopWordFallback = true;
  }
  const uniqueQ = [...new Set(qTokens)];

  const docTokenLists = list.map((c) => {
    const combined = `${c.title || ""} ${c.text || ""}`;
    return tokenize(combined, { removeStopWords: !usedStopWordFallback });
  });
  const docLens = docTokenLists.map((t) => t.length);
  const avgDocLen = docLens.reduce((a, x) => a + x, 0) / N || 1;

  // Document frequency across corpus for each query term
  const dfMap = new Map();
  const docTfMaps = docTokenLists.map((toks) => {
    const tf = new Map();
    for (const t of toks) tf.set(t, (tf.get(t) || 0) + 1);
    for (const q of uniqueQ) {
      if (tf.has(q)) dfMap.set(q, (dfMap.get(q) || 0) + 1);
    }
    return tf;
  });

  const results = list.map((chunk, i) => {
    const tfMap = docTfMaps[i];
    const dl = docLens[i];
    let score = 0;
    const matchedTerms = [];
    const termWeights = {};

    for (const term of uniqueQ) {
      const tf = tfMap.get(term) || 0;
      if (tf === 0) continue;
      const df = dfMap.get(term) || 0;
      // Non-negative Lucene/BM25+ IDF variant: ln(1 + (N - df + 0.5) / (df + 0.5))
      const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
      const denom = tf + k1 * (1 - b + b * (dl / avgDocLen));
      const contrib = idf * ((tf * (k1 + 1)) / (denom || 1));
      score += contrib;
      matchedTerms.push(term);
      termWeights[term] = Number(contrib.toFixed(4));
    }

    return {
      index: i,
      id: chunk.id,
      score: Number(score.toFixed(6)),
      matchedTerms,
      termWeights,
      docLen: dl,
    };
  });

  const orderedIndices = results
    .map((r) => r.index)
    .sort((a, bIdx) => results[bIdx].score - results[a].score || a - bIdx);

  return {
    queryTokens: uniqueQ,
    avgDocLen: Number(avgDocLen.toFixed(2)),
    results,
    orderedIndices,
  };
}

// ── Cosine Similarity & Deterministic Power-Iteration 2D PCA ────────────────────────────────────

export function cosineSimilarity(a, b) {
  if (!a || !b || a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const av = a[i];
    const bv = b[i];
    dot += av * bv;
    na += av * av;
    nb += bv * bv;
  }
  const denom = Math.sqrt(na * nb);
  return denom > 1e-12 ? dot / denom : 0;
}

function l2Normalize(vec) {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) sum += vec[i] * vec[i];
  const norm = Math.sqrt(sum);
  if (norm < 1e-12) return { vec: vec.map(() => 0), norm: 0 };
  return { vec: vec.map((x) => x / norm), norm };
}

function canonicalizeSign(vec) {
  let maxIdx = 0;
  let maxAbs = -1;
  for (let i = 0; i < vec.length; i++) {
    const a = Math.abs(vec[i]);
    if (a > maxAbs + 1e-12) {
      maxAbs = a;
      maxIdx = i;
    }
  }
  if (vec[maxIdx] < 0) {
    for (let i = 0; i < vec.length; i++) vec[i] = -vec[i];
  }
  return vec;
}

function powerIterationSymmetric(M, n, orthoVec = null) {
  // Deterministic non-degenerate initial guess; fallback to standard basis if orthogonal to eigenspace
  const makeSeed = (attempt) => {
    const v = new Array(n).fill(0);
    if (attempt === 0) {
      for (let i = 0; i < n; i++) {
        v[i] = Math.cos((i + 1) * 1.6180339887) + 0.5 * Math.sin((i + 1) * 2.718281828);
      }
    } else {
      v[(attempt - 1) % n] = 1;
    }
    if (orthoVec) {
      let proj = 0;
      for (let i = 0; i < n; i++) proj += v[i] * orthoVec[i];
      for (let i = 0; i < n; i++) v[i] -= proj * orthoVec[i];
    }
    return l2Normalize(v);
  };

  let bestV = new Array(n).fill(0);
  let bestLambda = 0;

  for (let attempt = 0; attempt <= Math.min(n, 6); attempt++) {
    const init = makeSeed(attempt);
    if (init.norm < 1e-10) continue;
    let v = init.vec;
    let lambda = 0;

    for (let iter = 0; iter < 250; iter++) {
      const w = new Array(n).fill(0);
      for (let i = 0; i < n; i++) {
        let s = 0;
        const row = M[i];
        for (let j = 0; j < n; j++) s += row[j] * v[j];
        w[i] = s;
      }
      if (orthoVec) {
        let proj = 0;
        for (let i = 0; i < n; i++) proj += w[i] * orthoVec[i];
        for (let i = 0; i < n; i++) w[i] -= proj * orthoVec[i];
      }
      const { vec: wNorm, norm } = l2Normalize(w);
      if (norm < 1e-12) {
        lambda = 0;
        break;
      }
      let diff = 0;
      for (let i = 0; i < n; i++) diff += Math.abs(wNorm[i] - v[i]);
      v = wNorm;
      // Rayleigh quotient for signed/true eigenvalue
      let rq = 0;
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let j = 0; j < n; j++) s += M[i][j] * v[j];
        rq += v[i] * s;
      }
      lambda = Math.max(0, rq);
      if (diff < 1e-10) break;
    }

    if (lambda > bestLambda) {
      bestLambda = lambda;
      bestV = canonicalizeSign([...v]);
    }
    if (bestLambda > 1e-10) break;
  }

  return { eigenvector: bestV, eigenvalue: bestLambda };
}

/**
 * Deterministic 2D PCA over N×D corpus embeddings using the centered N×N Gram matrix,
 * recovering exact D-dimensional orthonormal principal axes (e1, e2) so any live query
 * vector projects cleanly into the exact same corpus coordinate system.
 */
export function fitPca2D(embeddings, queryEmbedding = null) {
  const n = Array.isArray(embeddings) ? embeddings.length : 0;
  const d = n > 0 && Array.isArray(embeddings[0]) ? embeddings[0].length : 0;

  if (n === 0 || d === 0) {
    return {
      points: [],
      queryPoint: null,
      explained: [0, 0, 0],
      mean: [],
      basis: [[], []],
      bounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
    };
  }

  // 1. Center corpus vectors around their mean μ
  const mean = new Array(d).fill(0);
  for (let i = 0; i < n; i++) {
    const v = embeddings[i];
    for (let k = 0; k < d; k++) mean[k] += v[k] / n;
  }
  const Xc = embeddings.map((v) => {
    const row = new Array(d);
    for (let k = 0; k < d; k++) row[k] = v[k] - mean[k];
    return row;
  });

  if (n === 1) {
    return {
      points: [{ x: 0, y: 0 }],
      queryPoint: queryEmbedding ? { x: 0, y: 0 } : null,
      explained: [0, 0, 0],
      mean,
      basis: [new Array(d).fill(0), new Array(d).fill(0)],
      bounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
    };
  }

  // 2. Centered N×N Gram matrix G = Xc · Xcᵀ
  const G = Array.from({ length: n }, () => new Array(n).fill(0));
  let totalVar = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let s = 0;
      const a = Xc[i];
      const b = Xc[j];
      for (let k = 0; k < d; k++) s += a[k] * b[k];
      G[i][j] = s;
      G[j][i] = s;
      if (i === j) totalVar += s;
    }
  }

  if (totalVar < 1e-12) {
    return {
      points: embeddings.map(() => ({ x: 0, y: 0 })),
      queryPoint: queryEmbedding ? { x: 0, y: 0 } : null,
      explained: [0, 0, 0],
      mean,
      basis: [new Array(d).fill(0), new Array(d).fill(0)],
      bounds: { minX: -1, maxX: 1, minY: -1, maxY: 1 },
    };
  }

  // 3. Top-2 eigenpairs of G via deterministic power iteration + deflation
  const { eigenvector: u1, eigenvalue: l1 } = powerIterationSymmetric(G, n);
  const G2 = G.map((row, i) => row.map((val, j) => val - l1 * u1[i] * u1[j]));
  const { eigenvector: u2, eigenvalue: l2 } = powerIterationSymmetric(G2, n, u1);

  // 4. Recover exact D-dimensional orthonormal principal axes e1, e2 = normalize(Xcᵀ · u_k)
  const rawE1 = new Array(d).fill(0);
  if (l1 > 1e-12) {
    for (let i = 0; i < n; i++) {
      const ui = u1[i];
      const row = Xc[i];
      for (let k = 0; k < d; k++) rawE1[k] += ui * row[k];
    }
  }
  const e1 = l2Normalize(rawE1).vec;

  const rawE2 = new Array(d).fill(0);
  if (l2 > 1e-12) {
    for (let i = 0; i < n; i++) {
      const ui = u2[i];
      const row = Xc[i];
      for (let k = 0; k < d; k++) rawE2[k] += ui * row[k];
    }
    // Enforce exact orthogonality against e1
    let dot12 = 0;
    for (let k = 0; k < d; k++) dot12 += rawE2[k] * e1[k];
    for (let k = 0; k < d; k++) rawE2[k] -= dot12 * e1[k];
  }
  const e2 = l2Normalize(rawE2).vec;

  const projectVec = (vec) => {
    let x = 0;
    let y = 0;
    for (let k = 0; k < d; k++) {
      const centered = vec[k] - mean[k];
      x += centered * e1[k];
      y += centered * e2[k];
    }
    return { x, y };
  };

  const points = embeddings.map(projectVec);
  const queryPoint =
    Array.isArray(queryEmbedding) && queryEmbedding.length === d
      ? projectVec(queryEmbedding)
      : null;

  const allPts = queryPoint ? [...points, queryPoint] : points;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of allPts) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  if (maxX - minX < 1e-6) {
    minX -= 0.5;
    maxX += 0.5;
  }
  if (maxY - minY < 1e-6) {
    minY -= 0.5;
    maxY += 0.5;
  }

  const pc1Frac = Math.min(1, Math.max(0, l1 / totalVar));
  const pc2Frac = Math.min(1 - pc1Frac, Math.max(0, l2 / totalVar));

  return {
    points,
    queryPoint,
    explained: [pc1Frac, pc2Frac, Math.min(1, pc1Frac + pc2Frac)],
    mean,
    basis: [e1, e2],
    bounds: { minX, maxX, minY, maxY },
  };
}

// ── Hybrid Fusion (RRF & Linear Alpha Blend) + Rank-Shift Analytics ─────────────────────────────

function minMaxNormalize(values) {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) return values.map(() => 0);
  const lo = Math.min(...finite);
  const hi = Math.max(...finite);
  const span = hi - lo;
  if (span < 1e-12) {
    // If all scores are identical and positive, map to 1; if all 0, map to 0
    return values.map((v) => (Number.isFinite(v) && v > 0 ? 1 : 0));
  }
  return values.map((v) => (Number.isFinite(v) ? (v - lo) / span : 0));
}

function rankArrayFromScores(scores) {
  const n = scores.length;
  const order = Array.from({ length: n }, (_, i) => i).sort(
    (a, b) => scores[b] - scores[a] || a - b,
  );
  const ranks = new Array(n);
  order.forEach((idx, pos) => {
    ranks[idx] = pos + 1;
  });
  return { order, ranks };
}

export function computeKendallTau(ranksA, ranksB) {
  if (!Array.isArray(ranksA) || !Array.isArray(ranksB) || ranksA.length !== ranksB.length) {
    return null;
  }
  const n = ranksA.length;
  if (n < 2) return null;
  let concordant = 0;
  let discordant = 0;
  let tiesA = 0;
  let tiesB = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const da = ranksA[i] - ranksA[j];
      const db = ranksB[i] - ranksB[j];
      if (da === 0 && db === 0) {
        tiesA++;
        tiesB++;
      } else if (da === 0) {
        tiesA++;
      } else if (db === 0) {
        tiesB++;
      } else if ((da > 0 && db > 0) || (da < 0 && db < 0)) {
        concordant++;
      } else {
        discordant++;
      }
    }
  }
  const totalPairs = (n * (n - 1)) / 2;
  const denom = Math.sqrt((totalPairs - tiesA) * (totalPairs - tiesB));
  if (denom < 1e-12) return 0;
  return Number(((concordant - discordant) / denom).toFixed(4));
}

export function computeTopKOverlap(orderA, orderB, k = 3) {
  if (!orderA?.length || !orderB?.length) return null;
  const kk = Math.min(k, orderA.length, orderB.length);
  const setA = new Set(orderA.slice(0, kk));
  let shared = 0;
  for (let i = 0; i < kk; i++) {
    if (setA.has(orderB[i])) shared++;
  }
  return { shared, k: kk, ratio: Number((shared / kk).toFixed(4)) };
}

/**
 * Fuse BM25 lexical scores, Dense bi-encoder cosine scores, and optional Cross-Encoder
 * reranker logits via Reciprocal Rank Fusion (RRF) or min-max Linear Alpha Blend,
 * returning per-chunk ranks, rank-shift deltas, Kendall's tau, and rescue/decoy highlights.
 */
export function fuseRankings({
  chunks,
  bm25Results,
  denseScores = null,
  rerankByIndex = null,
  mode = "rrf",
  alpha = 0.6,
  rrfK = 60,
  includeRerankInHybrid = false,
}) {
  const list = Array.isArray(chunks) ? chunks : [];
  const n = list.length;
  if (n === 0) {
    return {
      rows: [],
      orders: { bm25: [], dense: [], hybrid: [], rerank: [] },
      metrics: {
        kendallBm25Dense: null,
        kendallBm25Rerank: null,
        kendallDenseRerank: null,
        top3OverlapBm25Rerank: null,
        biggestRescue: null,
        biggestDemotion: null,
      },
      stagesAvailable: { bm25: true, dense: false, rerank: false },
    };
  }

  const safeAlpha = Math.max(0, Math.min(1, Number.isFinite(Number(alpha)) ? Number(alpha) : 0.6));
  const safeK = Math.max(1, Math.min(200, Math.round(Number(rrfK) || 60)));

  const bm25Raw = list.map((_, i) => bm25Results?.[i]?.score ?? 0);
  const hasDense = Array.isArray(denseScores) && denseScores.length === n;
  const hasRerank = Array.isArray(rerankByIndex) && rerankByIndex.length === n;

  const { order: bm25Order, ranks: bm25Ranks } = rankArrayFromScores(bm25Raw);

  let denseOrder = [];
  let denseRanks = new Array(n).fill(null);
  if (hasDense) {
    const dRes = rankArrayFromScores(denseScores);
    denseOrder = dRes.order;
    denseRanks = dRes.ranks;
  }

  let rerankOrder = [];
  let rerankRanks = new Array(n).fill(null);
  const rerankLogits = hasRerank ? rerankByIndex.map((r) => r.logit) : null;
  if (hasRerank) {
    const rRes = rankArrayFromScores(rerankLogits);
    rerankOrder = rRes.order;
    rerankRanks = rRes.ranks;
  }

  // Hybrid score combines BM25 + Dense (+ optional Cross-Encoder if toggled)
  const bm25Norm = minMaxNormalize(bm25Raw);
  const denseNorm = hasDense ? minMaxNormalize(denseScores) : new Array(n).fill(0);
  const rerankNorm = hasRerank ? minMaxNormalize(rerankLogits) : new Array(n).fill(0);

  const useRerank = Boolean(includeRerankInHybrid && hasRerank);
  const hybridScores = new Array(n).fill(0);

  for (let i = 0; i < n; i++) {
    if (!hasDense && !useRerank) {
      hybridScores[i] = mode === "rrf" ? 1 / (safeK + bm25Ranks[i]) : bm25Norm[i];
      continue;
    }

    if (mode === "alpha") {
      if (hasDense && useRerank) {
        // 50% weighted BM25/Dense blend + 50% Cross-Encoder normalized logit
        const base = (1 - safeAlpha) * bm25Norm[i] + safeAlpha * denseNorm[i];
        hybridScores[i] = 0.5 * base + 0.5 * rerankNorm[i];
      } else if (hasDense) {
        hybridScores[i] = (1 - safeAlpha) * bm25Norm[i] + safeAlpha * denseNorm[i];
      } else {
        hybridScores[i] = (1 - safeAlpha) * bm25Norm[i] + safeAlpha * rerankNorm[i];
      }
    } else {
      // Weighted Reciprocal Rank Fusion: (1-α)/(k+r_bm25) + α/(k+r_dense) [+ 0.5/(k+r_rerank)]
      if (hasDense && useRerank) {
        const wLex = (1 - safeAlpha) * 0.5;
        const wDense = safeAlpha * 0.5;
        const wRerank = 0.5;
        hybridScores[i] =
          wLex / (safeK + bm25Ranks[i]) +
          wDense / (safeK + denseRanks[i]) +
          wRerank / (safeK + rerankRanks[i]);
      } else if (hasDense) {
        hybridScores[i] =
          (1 - safeAlpha) / (safeK + bm25Ranks[i]) +
          safeAlpha / (safeK + denseRanks[i]);
      } else {
        hybridScores[i] =
          (1 - safeAlpha) / (safeK + bm25Ranks[i]) +
          safeAlpha / (safeK + rerankRanks[i]);
      }
    }
  }

  const { order: hybridOrder, ranks: hybridRanks } = rankArrayFromScores(hybridScores);

  const rows = list.map((chunk, i) => {
    const bRank = bm25Ranks[i];
    const dRank = denseRanks[i];
    const hRank = hybridRanks[i];
    const rRank = rerankRanks[i];
    return {
      index: i,
      id: chunk.id,
      title: chunk.title,
      section: chunk.section,
      cluster: chunk.cluster,
      text: chunk.text,
      charStart: chunk.charStart ?? 0,
      charEnd: chunk.charEnd ?? chunk.text.length,
      charLength: chunk.charLength ?? chunk.text.length,
      tokenEstimate: chunk.tokenEstimate ?? estimateTokens(chunk.text),
      hasOverlap: Boolean(chunk.hasOverlap),
      bm25Score: Number(bm25Raw[i].toFixed(4)),
      bm25Norm: Number(bm25Norm[i].toFixed(4)),
      bm25Rank: bRank,
      matchedTerms: bm25Results?.[i]?.matchedTerms || [],
      denseScore: hasDense ? Number(denseScores[i].toFixed(4)) : null,
      denseRank: dRank,
      hybridScore: Number(hybridScores[i].toFixed(5)),
      hybridRank: hRank,
      rerankLogit: hasRerank ? Number(rerankByIndex[i].logit.toFixed(4)) : null,
      rerankProb: hasRerank ? Number(rerankByIndex[i].prob.toFixed(4)) : null,
      rerankRank: rRank,
      deltaBm25ToDense: dRank != null ? bRank - dRank : null,
      deltaDenseToRerank: dRank != null && rRank != null ? dRank - rRank : null,
      deltaBm25ToRerank: rRank != null ? bRank - rRank : null,
      deltaBm25ToHybrid: bRank - hRank,
    };
  });

  // Identify biggest neural rescue (among top-3 final results) & biggest lexical decoy demoted (from BM25 top-3)
  let biggestRescue = null;
  let biggestDemotion = null;
  const targetRankKey = hasRerank ? "rerankRank" : (hasDense ? "denseRank" : null);
  const deltaKey = hasRerank ? "deltaBm25ToRerank" : (hasDense ? "deltaBm25ToDense" : null);

  if (targetRankKey && deltaKey) {
    for (const row of rows) {
      const delta = row[deltaKey];
      if (row[targetRankKey] <= 3 && delta > 0) {
        if (!biggestRescue || delta > biggestRescue.delta || (delta === biggestRescue.delta && row[targetRankKey] < biggestRescue.toRank)) {
          biggestRescue = {
            id: row.id,
            title: row.title,
            fromRank: row.bm25Rank,
            toRank: row[targetRankKey],
            delta,
          };
        }
      }
      if (row.bm25Rank <= 3 && delta < 0) {
        if (!biggestDemotion || delta < biggestDemotion.delta || (delta === biggestDemotion.delta && row.bm25Rank < biggestDemotion.fromRank)) {
          biggestDemotion = {
            id: row.id,
            title: row.title,
            fromRank: row.bm25Rank,
            toRank: row[targetRankKey],
            delta,
          };
        }
      }
    }
  }

  return {
    rows,
    orders: {
      bm25: bm25Order,
      dense: denseOrder,
      hybrid: hybridOrder,
      rerank: rerankOrder,
    },
    metrics: {
      kendallBm25Dense: hasDense ? computeKendallTau(bm25Ranks, denseRanks) : null,
      kendallBm25Rerank: hasRerank ? computeKendallTau(bm25Ranks, rerankRanks) : null,
      kendallDenseRerank: hasDense && hasRerank ? computeKendallTau(denseRanks, rerankRanks) : null,
      top3OverlapBm25Rerank: hasRerank ? computeTopKOverlap(bm25Order, rerankOrder, 3) : null,
      biggestRescue,
      biggestDemotion,
    },
    stagesAvailable: {
      bm25: true,
      dense: hasDense,
      rerank: hasRerank,
    },
  };
}

// ── Stamped Retrieval Benchmark Exporters (Markdown, Formula-Safe CSV, JSON) ────────────────────

function escapeMdCell(value) {
  return String(value ?? "")
    .replace(/\r?\n/g, " ")
    .replace(/\|/g, "\\|")
    .trim();
}

export function formatDeltaLabel(delta) {
  if (delta == null || !Number.isFinite(delta)) return "—";
  if (delta > 0) return `+${delta}`;
  if (delta < 0) return `${delta}`;
  return "0";
}

/**
 * RFC 4180 CSV field escaping with strict spreadsheet formula-injection neutralization
 * matching /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/ on all string fields.
 */
export function escapeCsvField(value) {
  if (typeof value === "number") {
    return Number.isFinite(value) ? String(value) : "";
  }
  let s = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

function sortedSnapshotRows(snapshot) {
  if (!snapshot?.rows?.length) return [];
  const order = snapshot.stagesAvailable?.rerank
    ? snapshot.orders.rerank
    : snapshot.stagesAvailable?.dense
    ? snapshot.orders.hybrid
    : snapshot.orders.bm25;
  return order.map((idx) => snapshot.rows[idx]);
}

export function formatBenchmarkMarkdown(snapshot) {
  if (!snapshot || !snapshot.rows?.length) return "";
  const ordered = sortedSnapshotRows(snapshot);
  const lines = [];

  lines.push(`# Local Hybrid RAG Retrieval Benchmark`);
  lines.push("");
  lines.push(`- **Evaluated Query:** ${escapeMdCell(snapshot.query)}`);
  lines.push(`- **Corpus:** ${escapeMdCell(snapshot.corpusTitle)} (${snapshot.rows.length} chunks)`);
  lines.push(
    `- **Models:** \`${EMBED_MODEL_ID}\` (Stage 1 Bi-Encoder) + \`${RERANK_MODEL_ID}\` (Stage 2 Cross-Encoder)`,
  );
  const rerankBlended = Boolean(snapshot.includeRerankInHybrid && snapshot.stagesAvailable?.rerank);
  lines.push(
    `- **Fusion Settings:** ${snapshot.fusionMode === "rrf" ? `RRF (k=${snapshot.rrfK}, α=${snapshot.alpha.toFixed(2)})` : `Linear α-Blend (α=${snapshot.alpha.toFixed(2)})`}${rerankBlended ? " + Cross-Encoder" : ""}`,
  );
  const t = snapshot.timingsMs || {};
  const timingBits = [
    t.bm25 != null ? `BM25 ${t.bm25} ms` : null,
    t.embed != null ? `Bi-Encoder ${t.embed} ms${snapshot.embedCacheHit ? " (corpus cached)" : ""}` : null,
    t.rerank != null ? `Cross-Encoder ${t.rerank} ms` : null,
  ].filter(Boolean);
  if (timingBits.length) lines.push(`- **Measured Timings:** ${timingBits.join(" · ")}`);
  if (snapshot.metrics?.kendallBm25Rerank != null) {
    lines.push(
      `- **Rank Agreement (Kendall's τ):** BM25 ↔ Cross-Encoder = ${snapshot.metrics.kendallBm25Rerank.toFixed(3)}` +
        (snapshot.metrics.kendallDenseRerank != null
          ? ` · Dense ↔ Cross-Encoder = ${snapshot.metrics.kendallDenseRerank.toFixed(3)}`
          : ""),
    );
  }
  lines.push(`- **Evaluated At:** ${snapshot.evaluatedAt || new Date().toISOString()}`);
  lines.push("");

  const headers = [
    "Chunk",
    "Title",
    "Cluster",
    "BM25",
    "Dense Cos",
    "Hybrid",
    "Rerank Logit",
    "Δ BM25→Rerank",
  ];
  const body = ordered.map((r) => [
    escapeMdCell(r.id),
    escapeMdCell(r.title),
    escapeMdCell(r.cluster),
    `#${r.bm25Rank} (${r.bm25Score.toFixed(2)})`,
    r.denseRank != null ? `#${r.denseRank} (${r.denseScore.toFixed(3)})` : "—",
    `#${r.hybridRank} (${r.hybridScore.toFixed(4)})`,
    r.rerankRank != null ? `#${r.rerankRank} (${r.rerankLogit.toFixed(2)})` : "—",
    formatDeltaLabel(r.deltaBm25ToRerank),
  ]);

  const widths = headers.map((h, c) =>
    Math.max(3, h.length, ...body.map((row) => row[c].length)),
  );
  const fmt = (row) => `| ${row.map((v, c) => v.padEnd(widths[c], " ")).join(" | ")} |`;
  const sep = `| ${widths.map((w) => "-".repeat(w)).join(" | ")} |`;

  lines.push(fmt(headers));
  lines.push(sep);
  for (const row of body) lines.push(fmt(row));

  return lines.join("\n");
}

export function formatBenchmarkCsv(snapshot) {
  if (!snapshot || !snapshot.rows?.length) return "";
  const ordered = sortedSnapshotRows(snapshot);
  const header = [
    "Evaluated_Query",
    "Corpus_Title",
    "Chunk_ID",
    "Title",
    "Cluster",
    "BM25_Rank",
    "BM25_Score",
    "Dense_Rank",
    "Dense_Cosine",
    "Hybrid_Rank",
    "Hybrid_Score",
    "Rerank_Rank",
    "Rerank_Logit",
    "Rerank_Sigmoid",
    "Delta_BM25_to_Dense",
    "Delta_BM25_to_Rerank",
    "Matched_Terms",
    "Passage_Text",
  ].join(",");

  const dataRows = ordered.map((r) =>
    [
      escapeCsvField(snapshot.query),
      escapeCsvField(snapshot.corpusTitle),
      escapeCsvField(r.id),
      escapeCsvField(r.title),
      escapeCsvField(r.cluster),
      escapeCsvField(r.bm25Rank),
      escapeCsvField(r.bm25Score),
      r.denseRank != null ? escapeCsvField(r.denseRank) : "",
      r.denseScore != null ? escapeCsvField(r.denseScore) : "",
      escapeCsvField(r.hybridRank),
      escapeCsvField(r.hybridScore),
      r.rerankRank != null ? escapeCsvField(r.rerankRank) : "",
      r.rerankLogit != null ? escapeCsvField(r.rerankLogit) : "",
      r.rerankProb != null ? escapeCsvField(r.rerankProb) : "",
      r.deltaBm25ToDense != null ? escapeCsvField(r.deltaBm25ToDense) : "",
      r.deltaBm25ToRerank != null ? escapeCsvField(r.deltaBm25ToRerank) : "",
      escapeCsvField((r.matchedTerms || []).join(" ")),
      escapeCsvField(r.text),
    ].join(","),
  );

  return [header, ...dataRows].join("\r\n");
}

export function formatBenchmarkJson(snapshot) {
  if (!snapshot) return "{}";
  const ordered = sortedSnapshotRows(snapshot);
  const payload = {
    schema: "webai.rag-workbench.v1",
    evaluatedAt: snapshot.evaluatedAt || null,
    models: {
      biEncoder: EMBED_MODEL_ID,
      crossEncoder: RERANK_MODEL_ID,
    },
    corpus: {
      id: snapshot.corpusId,
      title: snapshot.corpusTitle,
      chunkCount: snapshot.rows?.length ?? 0,
      isCustom: Boolean(snapshot.isCustom),
    },
    query: snapshot.query,
    fusion: {
      mode: snapshot.fusionMode,
      alpha: snapshot.alpha,
      rrfK: snapshot.rrfK,
      includeRerankInHybrid: Boolean(snapshot.includeRerankInHybrid && snapshot.stagesAvailable?.rerank),
    },
    stagesAvailable: snapshot.stagesAvailable,
    timingsMs: snapshot.timingsMs || {},
    embedCacheHit: Boolean(snapshot.embedCacheHit),
    pca: snapshot.pca
      ? {
          explainedVariance: snapshot.pca.explained.map((v) => Number(v.toFixed(4))),
          queryPoint: snapshot.pca.queryPoint
            ? {
                x: Number(snapshot.pca.queryPoint.x.toFixed(5)),
                y: Number(snapshot.pca.queryPoint.y.toFixed(5)),
              }
            : null,
        }
      : null,
    metrics: snapshot.metrics || {},
    rankings: ordered.map((r) => ({
      id: r.id,
      title: r.title,
      section: r.section,
      cluster: r.cluster,
      bm25: { rank: r.bm25Rank, score: r.bm25Score, matchedTerms: r.matchedTerms },
      dense: r.denseRank != null ? { rank: r.denseRank, cosine: r.denseScore } : null,
      hybrid: { rank: r.hybridRank, score: r.hybridScore },
      rerank: r.rerankRank != null
        ? { rank: r.rerankRank, logit: r.rerankLogit, prob: r.rerankProb }
        : null,
      deltas: {
        bm25ToDense: r.deltaBm25ToDense,
        denseToRerank: r.deltaDenseToRerank,
        bm25ToRerank: r.deltaBm25ToRerank,
        bm25ToHybrid: r.deltaBm25ToHybrid,
      },
      pcaPoint: snapshot.pca?.points?.[r.index]
        ? {
            x: Number(snapshot.pca.points[r.index].x.toFixed(5)),
            y: Number(snapshot.pca.points[r.index].y.toFixed(5)),
          }
        : null,
      text: r.text,
    })),
  };
  return JSON.stringify(payload, null, 2);
}

// ── Canvas 2D Constellation Layout & Hit Testing ────────────────────────────────────────────────

export function projectConstellationLayout(pca, width, height, { padX = 54, padY = 48 } = {}) {
  if (!pca || !pca.points?.length || !Number.isFinite(width) || !Number.isFinite(height)) {
    return { nodes: [], queryNode: null, plotRect: { x: padX, y: padY, w: 0, h: 0 } };
  }
  const plotW = Math.max(40, width - padX * 2);
  const plotH = Math.max(40, height - padY * 2);
  const { minX, maxX, minY, maxY } = pca.bounds;
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;

  // Add subtle 10% data padding inside the plot box so outer nodes & badges stay well inside margins
  const mapX = (x) => padX + (0.08 + 0.84 * ((x - minX) / spanX)) * plotW;
  const mapY = (y) => padY + (0.92 - 0.84 * ((y - minY) / spanY)) * plotH;

  const nodes = pca.points.map((pt, index) => ({
    index,
    cx: mapX(pt.x),
    cy: mapY(pt.y),
    rawX: pt.x,
    rawY: pt.y,
  }));

  const queryNode = pca.queryPoint
    ? {
        cx: mapX(pca.queryPoint.x),
        cy: mapY(pca.queryPoint.y),
        rawX: pca.queryPoint.x,
        rawY: pca.queryPoint.y,
      }
    : null;

  return {
    nodes,
    queryNode,
    plotRect: { x: padX, y: padY, w: plotW, h: plotH },
  };
}

export function hitTestConstellation(x, y, nodes, { maxRadius = 22 } = {}) {
  if (!Array.isArray(nodes) || !Number.isFinite(x) || !Number.isFinite(y)) return null;
  let best = null;
  let bestDistSq = maxRadius * maxRadius;
  for (const node of nodes) {
    const dx = x - node.cx;
    const dy = y - node.cy;
    const d2 = dx * dx + dy * dy;
    if (d2 <= bestDistSq) {
      bestDistSq = d2;
      best = node;
    }
  }
  return best;
}
