// Browser-free, network-free unit and integration tests for the Web AI Showcase
// Weekly Visual Mailing List, Cron Digest, Inbound Email, and Protected /admin/ Dashboard.
// Uses Node's built-in node:sqlite against the real migrations/0001_newsletter.sql schema.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";

import worker, { createHandler } from "../worker.mjs";
import { base64UrlEncode, clearJwksCache, verifyAdminRequest } from "../lib/newsletter-auth.mjs";
import { extractUrls, parseInboundEmail } from "../lib/newsletter-mime.mjs";
import {
  computeCatalogDiff,
  getIsoWeekKey,
  renderConfirmEmail,
  renderWeeklyDigestEmail,
} from "../lib/newsletter-template.mjs";
import {
  deliverIssueToSubscriberIds,
  handleInboundEmail,
  neutralizeCsvCell,
  runWeeklyDigest,
} from "../lib/newsletter-service.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const SCHEMA_SQL = readFileSync(join(ROOT, "migrations", "0001_newsletter.sql"), "utf8");

function createMockD1() {
  const db = new DatabaseSync(":memory:");
  db.exec(SCHEMA_SQL);

  function makeStmt(sql) {
    const stmt = db.prepare(sql);
    let args = [];
    return {
      bind(...params) {
        args = params;
        return this;
      },
      async first() {
        const row = stmt.get(...args);
        return row === undefined ? null : row;
      },
      async all() {
        const results = stmt.all(...args);
        return { results, success: true };
      },
      async run() {
        const info = stmt.run(...args);
        return {
          success: true,
          meta: { changes: info.changes, last_row_id: info.lastInsertRowid },
        };
      },
    };
  }

  return {
    rawDb: db,
    prepare(sql) {
      return makeStmt(sql);
    },
  };
}

function makeFeedFixture({ extraShowcase = false, extraModel = false, updatedBlurb = false } = {}) {
  const showcases = [
    {
      slug: "ai-lens",
      href: "https://webai.show/showcases/ai-lens/",
      title: "AI Vision Lens",
      kicker: "Signature Showcase · 3 Vision Models",
      description: "Scrub a tactile spotlight across depth, objects, and tables locally.",
      thumb: "https://webai.show/showcases/thumbs/ai-lens.webp",
      category: "vision",
      subdomain: "lens.webai.show",
      tags: ["3 local models", "WASM · 60 fps"],
    },
  ];
  if (extraShowcase) {
    showcases.push({
      slug: "video-narrator",
      href: "https://webai.show/showcases/video-narrator/",
      title: "Video Narrator",
      kicker: "Signature Showcase · Video + TTS",
      description: "Live video audio-description and alt-text storyboard.",
      thumb: "https://webai.show/showcases/thumbs/video-narrator.webp",
      category: "audio",
      subdomain: "narrator.webai.show",
      tags: ["3 local models", "WCAG 2.2 AA"],
    });
  }

  const models = [
    {
      slug: "all-minilm-l6-v2",
      name: "all-MiniLM-L6-v2",
      hfId: "Xenova/all-MiniLM-L6-v2",
      task: "feature-extraction",
      modality: "text",
      backend: "wasm",
      dtype: "q8",
      sizeMB: 23,
      blurb: updatedBlurb
        ? "Updated fast sentence embeddings in WASM."
        : "Fast sentence embeddings in WASM.",
      unlocks: "Semantic search and clustering.",
      href: "https://webai.show/models/all-minilm-l6-v2/",
    },
  ];
  if (extraModel) {
    models.push({
      slug: "larger-clap-music-and-speech",
      name: "CLAP Music & Speech",
      hfId: "Xenova/larger_clap_music_and_speech",
      task: "zero-shot-audio-classification",
      modality: "audio",
      backend: "wasm",
      dtype: "q8",
      sizeMB: 160,
      blurb: "Zero-shot audio tagging directly in the browser.",
      unlocks: "Acoustic event timelines with zero server uploads.",
      href: "https://webai.show/models/larger-clap-music-and-speech/",
    });
  }

  return {
    version: 1,
    stats: {
      builtCount: models.length,
      eligibleCount: models.length + 10,
      showcaseCount: showcases.length,
      subdomainCount: 25,
      generatedAt: "2026-11-29T12:00:00.000Z",
    },
    showcases,
    models,
  };
}

function makeMockAssets(feedGetter) {
  return {
    async fetch(req) {
      const path = new URL(req.url).pathname;
      if (path === "/newsletter-feed.json") {
        return new Response(JSON.stringify(feedGetter()), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (path === "/internal-admin/") {
        return new Response("<!doctype html><html><title>Admin</title><body>OK</body></html>", {
          status: 200,
          headers: { "content-type": "text/html; charset=utf-8" },
        });
      }
      if (path === "/internal-admin/admin.js") {
        return new Response("console.log('admin');", {
          status: 200,
          headers: { "content-type": "text/javascript; charset=utf-8" },
        });
      }
      return new Response("Not found", { status: 404 });
    },
  };
}

// ── 1. End-to-End Subscribe -> Confirm -> Diff -> Cron -> Rate Limit -> Retry -> Unsubscribe ────

test("end-to-end subscriber lifecycle, weekly cron diff, rate-limit skip, idempotent retry, and RFC 8058 unsubscribe", async () => {
  const DB = createMockD1();
  const sentEmails = [];
  let currentFeed = makeFeedFixture();
  const ASSETS = makeMockAssets(() => currentFeed);

  const env = {
    DB,
    ASSETS,
    NEWSLETTER_SECRET: "test-secret-key-123",
    NEWSLETTER_FROM_EMAIL: "paul@webai.show",
    NEWSLETTER_FROM_NAME: "Paul Kinlan",
    IDEAS_EMAIL: "ideas@webai.show",
    IDEAS_FORWARD_TO: "paul.kinlan@gmail.com",
    ADMIN_EMAILS: "paul.kinlan@gmail.com",
    EMAIL: {
      async send(payload) {
        sentEmails.push(payload);
        return { messageId: `msg-${sentEmails.length}` };
      },
    },
  };

  const handle = createHandler((req) => ASSETS.fetch(req), { env });

  // 1a. Invalid email rejected with 400
  const badSub = await handle(
    new Request("https://webai.show/api/newsletter/subscribe", {
      method: "POST",
      headers: { "content-type": "application/json", "cf-connecting-ip": "203.0.113.10" },
      body: JSON.stringify({ email: "not-an-email" }),
    }),
  );
  assert.equal(badSub.status, 400);

  // 1b. Honeypot filled -> silent 200, zero DB writes, zero emails
  const botSub = await handle(
    new Request("https://webai.show/api/newsletter/subscribe", {
      method: "POST",
      headers: { "content-type": "application/json", "cf-connecting-ip": "203.0.113.11" },
      body: JSON.stringify({ email: "bot@example.com", website: "https://spam.example" }),
    }),
  );
  assert.equal(botSub.status, 200);
  assert.equal(sentEmails.length, 0);

  // 1c. Real subscribe -> sends double opt-in confirmation email & stores salted ip_hash (not raw IP)
  const subRes = await handle(
    new Request("https://webai.show/api/newsletter/subscribe", {
      method: "POST",
      headers: { "content-type": "application/json", "cf-connecting-ip": "203.0.113.12" },
      body: JSON.stringify({ email: "Alice@Example.com", name: "Alice" }),
    }),
  );
  assert.equal(subRes.status, 200);
  assert.equal(sentEmails.length, 1);
  assert.equal(sentEmails[0].to, "alice@example.com");
  assert.match(sentEmails[0].html, /Confirm subscription/);

  const rowAfterSub = await DB.prepare("SELECT * FROM subscribers WHERE email = ?")
    .bind("alice@example.com")
    .first();
  assert.equal(rowAfterSub.status, "pending");
  assert.ok(rowAfterSub.ip_hash && !rowAfterSub.ip_hash.includes("203.0.113.12"));

  // Extract confirmation token from email link
  const tokenMatch = /\/newsletter\/confirm\?token=([^"&\s]+)/.exec(sentEmails[0].text);
  assert.ok(tokenMatch, "confirmation link must appear in email text");
  const confirmToken = decodeURIComponent(tokenMatch[1]);

  // 1d. Confirm subscription -> marks active
  const confirmRes = await handle(
    new Request(`https://webai.show/newsletter/confirm?token=${encodeURIComponent(confirmToken)}`),
  );
  assert.equal(confirmRes.status, 200);
  assert.equal(confirmRes.headers.get("cache-control"), "no-store");
  assert.equal(confirmRes.headers.get("x-robots-tag"), "noindex, nofollow");
  const confirmHtml = await confirmRes.text();
  assert.match(confirmHtml, /You&#39;re subscribed|You're subscribed/);

  const rowActive = await DB.prepare("SELECT * FROM subscribers WHERE email = ?")
    .bind("alice@example.com")
    .first();
  assert.equal(rowActive.status, "active");
  assert.equal(rowActive.confirm_token_hash, null);

  // Privacy: re-subscribing an already-active address returns 200 without sending duplicate mail
  const dupRes = await handle(
    new Request("https://webai.show/api/newsletter/subscribe", {
      method: "POST",
      headers: { "content-type": "application/json", "cf-connecting-ip": "203.0.113.13" },
      body: JSON.stringify({ email: "alice@example.com" }),
    }),
  );
  assert.equal(dupRes.status, 200);
  assert.equal(sentEmails.length, 1);

  // Add a second pending subscriber (must NOT receive digests)
  await handle(
    new Request("https://webai.show/api/newsletter/subscribe", {
      method: "POST",
      headers: { "content-type": "application/json", "cf-connecting-ip": "203.0.113.14" },
      body: JSON.stringify({ email: "pending@example.com" }),
    }),
  );
  assert.equal(sentEmails.length, 2);

  // 2. First cron boot seeds catalog baseline quietly (no blast!)
  const tWeek1 = new Date("2026-11-16T09:00:00Z");
  const bootRun = await runWeeklyDigest(env, { triggerSource: "cron", now: tWeek1 });
  assert.equal(bootRun.status, "skipped_no_changes");
  assert.equal(bootRun.seeded, true);
  assert.equal(sentEmails.length, 2);

  // 3. Second cron run with zero changes skips cleanly
  const noChangeRun = await runWeeklyDigest(env, {
    triggerSource: "cron",
    now: new Date("2026-11-23T09:00:00Z"),
  });
  assert.equal(noChangeRun.status, "skipped_no_changes");
  assert.equal(noChangeRun.seeded, false);
  assert.equal(sentEmails.length, 2);

  // 4. Add a new showcase + new model -> cron sends Issue #1 ONLY to active subscriber
  currentFeed = makeFeedFixture({ extraShowcase: true, extraModel: true });
  const tSend = new Date("2026-11-24T09:00:00Z");
  const issueRun = await runWeeklyDigest(env, { triggerSource: "cron", now: tSend });
  assert.equal(issueRun.ok, true);
  assert.equal(issueRun.status, "sent");
  assert.equal(issueRun.issueNumber, 1);
  assert.equal(issueRun.recipientCount, 1);
  assert.equal(issueRun.sentCount, 1);
  assert.equal(sentEmails.length, 3);

  const digestEmail = sentEmails[2];
  assert.equal(digestEmail.to, "alice@example.com");
  assert.equal(digestEmail.from.name, "Paul Kinlan");
  assert.equal(digestEmail.replyTo, "ideas@webai.show");
  assert.equal(digestEmail.headers["List-Unsubscribe-Post"], "List-Unsubscribe=One-Click");
  assert.equal(digestEmail.headers["Auto-Submitted"], "auto-generated");
  assert.match(digestEmail.html, /https:\/\/webai\.show\/showcases\/thumbs\/video-narrator\.webp/);
  assert.match(digestEmail.html, /Automated weekly digest/);
  assert.match(digestEmail.html, /ideas@webai\.show/);

  // 5. Cron run 2 days later -> skipped by 6.5-day weekly rate limit guard!
  currentFeed = makeFeedFixture({ extraShowcase: true, extraModel: true, updatedBlurb: true });
  const rateLimitedRun = await runWeeklyDigest(env, {
    triggerSource: "cron",
    now: new Date("2026-11-26T09:00:00Z"),
  });
  assert.equal(rateLimitedRun.status, "skipped_rate_limit");
  assert.equal(sentEmails.length, 3);

  // 6. Idempotent retry guard: re-running delivery on issueRun.issueId skips already-sent subscriber
  const retryRes = await deliverIssueToSubscriberIds(env, issueRun.issueId, [rowActive.id]);
  assert.equal(retryRes.sentCount, 0);
  assert.equal(retryRes.skippedCount, 1);
  assert.equal(sentEmails.length, 3);

  // 7. RFC 8058 One-Click POST unsubscribe & GET unsubscribe
  const rfcPost = await handle(
    new Request(
      `https://webai.show/api/newsletter/unsubscribe?token=${
        encodeURIComponent(rowActive.unsubscribe_token)
      }`,
      {
        method: "POST",
        headers: { "content-type": "application/x-www-form-urlencoded" },
        body: "List-Unsubscribe=One-Click",
      },
    ),
  );
  assert.equal(rfcPost.status, 200);
  const unsubRow = await DB.prepare("SELECT status, unsubscribed_at FROM subscribers WHERE id = ?")
    .bind(rowActive.id)
    .first();
  assert.equal(unsubRow.status, "unsubscribed");
  assert.ok(unsubRow.unsubscribed_at);

  // GET /newsletter/unsubscribe?token=... updates optional reason via POST
  const getUnsub = await handle(
    new Request(
      `https://webai.show/newsletter/unsubscribe?token=${
        encodeURIComponent(rowActive.unsubscribe_token)
      }`,
    ),
  );
  assert.equal(getUnsub.status, 200);
  assert.match(await getUnsub.text(), /You&#39;ve been unsubscribed|You've been unsubscribed/);
});

// ── 2. Visual HTML + Text Email Template & XSS Escaping ───────────────────────────────────────

test("renderWeeklyDigestEmail renders safe escaped HTML, absolute thumbs, automated disclosure, and unsubscribe", () => {
  const feed = makeFeedFixture({ extraShowcase: true, extraModel: true });
  feed.showcases[1].title = '<script>alert("xss")</script> & Demo';
  feed.showcases[1].href = "javascript:alert(1)";
  feed.models[1].blurb = 'Fast <b>ONNX</b> "model"';

  const diff = computeCatalogDiff(feed, new Map());
  assert.equal(diff.isInitialBaseline, true);
  assert.equal(diff.newShowcases.length, 2);
  assert.equal(diff.newModels.length, 2);

  const rendered = renderWeeklyDigestEmail({
    issueNumber: 7,
    weekKey: "2026-W48",
    diff,
    stats: feed.stats,
    fromName: "Paul Kinlan",
    ideasEmail: "ideas@webai.show",
    unsubscribeUrl: "https://webai.show/newsletter/unsubscribe?token=abc",
  });

  assert.match(rendered.subject, /Issue|Web AI Showcase #7/);
  assert.doesNotMatch(rendered.html, /<script>/i);
  assert.doesNotMatch(rendered.html, /javascript:alert/);
  assert.match(rendered.html, /&lt;script&gt;alert\(&quot;xss&quot;\)&lt;\/script&gt;/);
  assert.match(rendered.html, /https:\/\/webai\.show\/showcases\/thumbs\/video-narrator\.webp/);
  assert.match(rendered.html, /width="560" height="373"/);
  assert.match(rendered.html, /Automatically generated/);
  assert.match(rendered.html, /Paul Kinlan/);
  assert.match(rendered.html, /ideas@webai\.show/);
  assert.match(rendered.html, /Unsubscribe in one click/);
  assert.match(rendered.text, /AUTOMATED DISCLOSURE/);
  assert.match(rendered.text, /ideas@webai\.show/);
  assert.match(rendered.text, /https:\/\/webai\.show\/newsletter\/unsubscribe\?token=abc/);

  const confirm = renderConfirmEmail({
    confirmUrl: "https://webai.show/newsletter/confirm?token=xyz",
  });
  assert.match(confirm.html, /Automatically generated|automatically generated/);
  assert.match(confirm.text, /https:\/\/webai\.show\/newsletter\/confirm\?token=xyz/);
  assert.match(getIsoWeekKey(new Date("2026-11-29T12:00:00Z")), /^\d{4}-W\d{2}$/);
});

// ── 3. Pure MIME Email Parser & Inbound Email Routing ─────────────────────────────────────────

test("parseInboundEmail decodes multipart/alternative, RFC 2047 headers, quoted-printable, base64, and extracts HF/GitHub URLs", () => {
  const b64Html = Buffer.from(
    '<p>Check out <a href="https://github.com/huggingface/transformers.js">transformers.js</a>!</p>',
    "utf8",
  ).toString("base64");

  const rawMime = [
    "From: =?UTF-8?Q?Ren=C3=A9e_Dev?= <renee@example.com>",
    "To: ideas@webai.show",
    "Subject: =?UTF-8?B?TmV3IG1vZGVsIGlkZWE6IFdoaXNwZXIgdjMg8J+agA==?=",
    "Message-ID: <msg-99@example.com>",
    'Content-Type: multipart/alternative; boundary="BOUND42"',
    "",
    "--BOUND42",
    "Content-Type: text/plain; charset=utf-8",
    "Content-Transfer-Encoding: quoted-printable",
    "",
    "Hey Paul,=0ATry https://huggingface.co/onnx-community/whisper-large-v3-turbo=20in the browser!",
    "--BOUND42",
    "Content-Type: text/html; charset=utf-8",
    "Content-Transfer-Encoding: base64",
    "",
    b64Html,
    "--BOUND42--",
  ].join("\r\n");

  const buf = new TextEncoder().encode(rawMime).buffer;
  const parsed = parseInboundEmail(buf);
  assert.equal(parsed.fromEmail, "renee@example.com");
  assert.equal(parsed.fromName, "Renée Dev");
  assert.equal(parsed.toAddress, "ideas@webai.show");
  assert.equal(parsed.subject, "New model idea: Whisper v3 🚀");
  assert.equal(parsed.messageId, "<msg-99@example.com>");
  assert.match(
    parsed.textBody,
    /Try https:\/\/huggingface\.co\/onnx-community\/whisper-large-v3-turbo in the browser!/,
  );
  assert.ok(parsed.extractedUrls.some((u) => u.kind === "huggingface"));
  assert.ok(parsed.extractedUrls.some((u) => u.kind === "github"));

  const urls = extractUrls("See (https://huggingface.co/Xenova/clip-vit-base-patch32).");
  assert.equal(urls[0].url, "https://huggingface.co/Xenova/clip-vit-base-patch32");
  assert.equal(urls[0].kind, "huggingface");
});

test("handleInboundEmail captures ideas@webai.show into D1 (even if forward throws) and processes unsubscribe@webai.show", async () => {
  const DB = createMockD1();
  const env = {
    DB,
    IDEAS_FORWARD_TO: "paul.kinlan@gmail.com",
  };

  // Insert active subscriber to test email unsubscribe
  await DB.prepare(
    "INSERT INTO subscribers (id, email, status, unsubscribe_token, subscribed_at) VALUES ('s1', 'reader@example.com', 'active', 'tok1', '2026-11-01T00:00:00Z')",
  ).run();

  const ideaRaw = [
    "From: Alex <alex@example.com>",
    "To: ideas@webai.show",
    "Subject: Add MusicGen ONNX",
    "Content-Type: text/plain; charset=utf-8",
    "",
    "Please integrate https://huggingface.co/Xenova/musicgen-small",
  ].join("\r\n");

  let forwardedTo = null;
  const ideaResult = await handleInboundEmail(
    {
      from: "alex@example.com",
      to: "ideas@webai.show",
      raw: new TextEncoder().encode(ideaRaw),
      async forward(dest) {
        forwardedTo = dest;
        throw new Error("Forwarding temp failure");
      },
    },
    env,
  );
  assert.equal(ideaResult.action, "captured_idea");
  assert.equal(ideaResult.forwarded, false);
  assert.equal(forwardedTo, "paul.kinlan@gmail.com");

  const storedIdea = await DB.prepare("SELECT * FROM demo_ideas WHERE id = ?")
    .bind(ideaResult.id)
    .first();
  assert.equal(storedIdea.source, "email");
  assert.equal(storedIdea.subject, "Add MusicGen ONNX");
  assert.match(storedIdea.extracted_urls_json, /musicgen-small/);

  // Inbound unsubscribe@webai.show
  const unsubRaw = [
    "From: reader@example.com",
    "To: unsubscribe@webai.show",
    "Subject: Unsubscribe",
    "",
    "Please unsubscribe me.",
  ].join("\r\n");
  const unsubResult = await worker.email(
    {
      from: "reader@example.com",
      to: "unsubscribe@webai.show",
      raw: new TextEncoder().encode(unsubRaw),
    },
    env,
  );
  assert.equal(unsubResult.action, "unsubscribed");
  const subAfter = await DB.prepare("SELECT status FROM subscribers WHERE id = 's1'").first();
  assert.equal(subAfter.status, "unsubscribed");
});

// ── 4. Fail-Closed Admin Auth (Cloudflare Access RS256 JWT + ADMIN_API_TOKEN) & Admin APIs ────

test("verifyAdminRequest fails closed, verifies real RS256 Cloudflare Access JWTs, and rejects forged/expired/wrong-aud/wrong-email JWTs", async () => {
  clearJwksCache();
  // Unconfigured -> fail closed 401
  const unauth = await verifyAdminRequest(new Request("https://webai.show/admin/"), {});
  assert.equal(unauth.ok, false);
  assert.equal(unauth.status, 401);

  // Generate real RSA-2048 keypair via Web Crypto
  const keyPair = await crypto.subtle.generateKey(
    {
      name: "RSASSA-PKCS1-v1_5",
      modulusLength: 2048,
      publicExponent: new Uint8Array([1, 0, 1]),
      hash: "SHA-256",
    },
    true,
    ["sign", "verify"],
  );
  const pubJwk = await crypto.subtle.exportKey("jwk", keyPair.publicKey);
  pubJwk.kid = "test-key-1";
  pubJwk.alg = "RS256";
  pubJwk.use = "sig";

  async function signJwt(payload, kid = "test-key-1", signKey = keyPair.privateKey) {
    const header = base64UrlEncode(JSON.stringify({ alg: "RS256", typ: "JWT", kid }));
    const body = base64UrlEncode(JSON.stringify(payload));
    const sig = await crypto.subtle.sign(
      "RSASSA-PKCS1-v1_5",
      signKey,
      new TextEncoder().encode(`${header}.${body}`),
    );
    return `${header}.${body}.${base64UrlEncode(sig)}`;
  }

  const mockFetch = async () =>
    new Response(JSON.stringify({ keys: [pubJwk] }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });

  const env = {
    CF_ACCESS_TEAM_DOMAIN: "myteam.cloudflareaccess.com",
    CF_ACCESS_AUD: "aud-tag-123",
    ADMIN_EMAILS: "paul.kinlan@gmail.com",
  };
  const nowSec = 1_800_000_000;

  // Valid JWT -> accepted
  const goodJwt = await signJwt({
    aud: ["aud-tag-123"],
    email: "Paul.Kinlan@gmail.com",
    exp: nowSec + 3600,
    nbf: nowSec - 10,
  });
  const okRes = await verifyAdminRequest(
    new Request("https://webai.show/admin/", {
      headers: { "cf-access-jwt-assertion": goodJwt },
    }),
    env,
    { fetchFn: mockFetch, nowSec },
  );
  assert.equal(okRes.ok, true);
  assert.equal(okRes.method, "cloudflare-access");
  assert.equal(okRes.email, "paul.kinlan@gmail.com");

  // Wrong email -> 403
  const wrongEmailJwt = await signJwt({
    aud: "aud-tag-123",
    email: "intruder@example.com",
    exp: nowSec + 3600,
  });
  const badEmailRes = await verifyAdminRequest(
    new Request("https://webai.show/admin/", {
      headers: { "cf-access-jwt-assertion": wrongEmailJwt },
    }),
    env,
    { fetchFn: mockFetch, nowSec },
  );
  assert.equal(badEmailRes.ok, false);
  assert.equal(badEmailRes.status, 403);

  // Wrong audience -> 403
  const wrongAudJwt = await signJwt({
    aud: "other-aud",
    email: "paul.kinlan@gmail.com",
    exp: nowSec + 3600,
  });
  const badAudRes = await verifyAdminRequest(
    new Request("https://webai.show/admin/", {
      headers: { "cf-access-jwt-assertion": wrongAudJwt },
    }),
    env,
    { fetchFn: mockFetch, nowSec },
  );
  assert.equal(badAudRes.ok, false);
  assert.equal(badAudRes.status, 403);

  // Expired -> 403
  const expiredJwt = await signJwt({
    aud: "aud-tag-123",
    email: "paul.kinlan@gmail.com",
    exp: nowSec - 10,
  });
  const expiredRes = await verifyAdminRequest(
    new Request("https://webai.show/admin/", {
      headers: { "cf-access-jwt-assertion": expiredJwt },
    }),
    env,
    { fetchFn: mockFetch, nowSec },
  );
  assert.equal(expiredRes.ok, false);
  assert.equal(expiredRes.status, 403);

  // Forged signature -> 403
  const parts = goodJwt.split(".");
  const forged = `${parts[0]}.${parts[1]}.${base64UrlEncode("tampered-signature")}`;
  const forgedRes = await verifyAdminRequest(
    new Request("https://webai.show/admin/", {
      headers: { "cf-access-jwt-assertion": forged },
    }),
    env,
    { fetchFn: mockFetch, nowSec },
  );
  assert.equal(forgedRes.ok, false);
  assert.equal(forgedRes.status, 403);
});

test("admin routes enforce fail-closed auth, subdomain isolation, no-store/noindex headers, CSV neutralization, and idea triage", async () => {
  const DB = createMockD1();
  const feed = makeFeedFixture({ extraShowcase: true, extraModel: true });
  const ASSETS = makeMockAssets(() => feed);
  const sent = [];
  const env = {
    DB,
    ASSETS,
    ADMIN_API_TOKEN: "super-secret-admin-token",
    NEWSLETTER_SECRET: "hmac-secret-xyz",
    ADMIN_EMAILS: "paul.kinlan@gmail.com",
    EMAIL: {
      async send(payload) {
        sent.push(payload);
        return { messageId: `admin-msg-${sent.length}` };
      },
    },
  };
  const handle = createHandler((req) => ASSETS.fetch(req), { env });

  // Unauthenticated probes fail closed without touching ASSETS
  for (const path of ["/admin", "/admin/", "/admin/admin.js", "/api/admin/overview"]) {
    const res = await handle(new Request(`https://webai.show${path}`));
    assert.equal(res.status, 401, path);
    assert.equal(res.headers.get("cache-control"), "no-store");
    assert.equal(res.headers.get("x-robots-tag"), "noindex, nofollow");
  }
  const internalDirect = await handle(new Request("https://webai.show/internal-admin/"));
  assert.equal(internalDirect.status, 404);

  // Subdomain requests to /admin/ or /api/admin/ fail with 404
  const subAdmin = await handle(new Request("https://lens.webai.show/admin/"));
  assert.equal(subAdmin.status, 404);
  const subApi = await handle(new Request("https://lens.webai.show/api/admin/overview"));
  assert.equal(subApi.status, 404);

  // Login cookie exchange works & grants access to /admin/ and /admin/admin.js
  const loginRes = await handle(
    new Request("https://webai.show/api/admin/login", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ token: "super-secret-admin-token" }),
    }),
  );
  assert.equal(loginRes.status, 200);
  const setCookie = loginRes.headers.get("set-cookie");
  assert.match(setCookie, /webai_admin_session=/);
  assert.match(setCookie, /HttpOnly/);
  const cookiePair = setCookie.split(";")[0];

  const adminPage = await handle(
    new Request("https://webai.show/admin/", { headers: { cookie: cookiePair } }),
  );
  assert.equal(adminPage.status, 200);
  assert.equal(adminPage.headers.get("cache-control"), "no-store");
  assert.equal(adminPage.headers.get("x-robots-tag"), "noindex, nofollow");
  assert.equal(adminPage.headers.get("x-frame-options"), "DENY");

  // Public idea submission + formula-injection subscriber CSV check
  await DB.prepare(
    "INSERT INTO subscribers (id, email, name, status, unsubscribe_token, subscribed_at) VALUES ('sub-csv', 'evil@example.com', '=CMD|calc', 'active', 'utok', '2026-11-29T00:00:00Z')",
  ).run();
  assert.equal(neutralizeCsvCell("=CMD|calc"), "'=CMD|calc");
  assert.equal(neutralizeCsvCell("+1234"), "'+1234");

  const csvRes = await handle(
    new Request("https://webai.show/api/admin/subscribers.csv", {
      headers: { authorization: "Bearer super-secret-admin-token" },
    }),
  );
  assert.equal(csvRes.status, 200);
  const csvText = await csvRes.text();
  assert.match(csvText, /'=CMD\|calc/);

  const ideaPost = await handle(
    new Request("https://webai.show/api/ideas", {
      method: "POST",
      headers: { "content-type": "application/json", "cf-connecting-ip": "198.51.100.5" },
      body: JSON.stringify({
        subject: "WebGPU Music Beat Tracker",
        url: "https://huggingface.co/onnx-community/beat-this",
        body: "Track beats live in the browser.",
        email: "fan@example.com",
      }),
    }),
  );
  assert.equal(ideaPost.status, 201);
  const ideaCreated = await ideaPost.json();
  assert.ok(ideaCreated.extractedUrls.some((u) => u.kind === "huggingface"));

  // Admin overview, preview, test-send, seed, and idea triage
  const ovRes = await handle(
    new Request("https://webai.show/api/admin/overview", {
      headers: { authorization: "Bearer super-secret-admin-token" },
    }),
  );
  assert.equal(ovRes.status, 200);
  const ov = await ovRes.json();
  assert.equal(ov.subscribers.active, 1);
  assert.equal(ov.ideas.new, 1);

  const testSendRes = await handle(
    new Request("https://webai.show/api/admin/issues/test-send", {
      method: "POST",
      headers: { authorization: "Bearer super-secret-admin-token" },
    }),
  );
  assert.equal(testSendRes.status, 200);
  const testSendBody = await testSendRes.json();
  assert.equal(testSendBody.to, "paul.kinlan@gmail.com");

  const patchIdea = await handle(
    new Request(`https://webai.show/api/admin/ideas/${ideaCreated.id}`, {
      method: "PATCH",
      headers: {
        authorization: "Bearer super-secret-admin-token",
        "content-type": "application/json",
      },
      body: JSON.stringify({ status: "planned", adminNotes: "Next wave candidate" }),
    }),
  );
  assert.equal(patchIdea.status, 200);
  const patched = await patchIdea.json();
  assert.equal(patched.status, "planned");
  assert.equal(patched.adminNotes, "Next wave candidate");
});

// ── 5. Frontend Static Hygiene (Zero .innerHTML, Token-Only CSS, Landmarks, Noindex) ──────────

test("newsletter/ and admin/ frontend files enforce zero .innerHTML, token-only CSS, and accessibility invariants", () => {
  for (const rel of ["newsletter/newsletter.js", "admin/admin.js"]) {
    const src = readFileSync(join(ROOT, rel), "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must never use .innerHTML`);
  }
  for (const rel of ["newsletter/newsletter.css", "admin/admin.css"]) {
    const css = readFileSync(join(ROOT, rel), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
    assert.deepEqual(
      css.match(/#[0-9a-f]{3,8}\b/gi) || [],
      [],
      `${rel} must use design tokens only`,
    );
  }
  const newsletterHtml = readFileSync(join(ROOT, "newsletter/index.html"), "utf8");
  assert.match(newsletterHtml, /href="\.\.\/public\/styles\.css"/);
  assert.match(newsletterHtml, /<main id="content" tabindex="-1">/);
  assert.match(newsletterHtml, /Automatically generated/);
  assert.match(newsletterHtml, /ideas@webai\.show/);

  const adminHtml = readFileSync(join(ROOT, "admin/index.html"), "utf8");
  assert.match(adminHtml, /<meta name="robots" content="noindex, nofollow" \/>/);
  assert.match(adminHtml, /sandbox=""/);
  assert.match(adminHtml, /<main id="content" tabindex="-1">/);
});
