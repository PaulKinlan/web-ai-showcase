// lib/newsletter-service.mjs — Cloudflare Workers HTTP API, Weekly Cron Digest,
// Inbound Email handler, and D1 persistence for Web AI Showcase.
// Zero external dependencies; works in Cloudflare Workers and Node.js unit tests.

import {
  ADMIN_SESSION_COOKIE,
  createAdminSessionCookieValue,
  hashIp,
  parseCookies,
  randomToken,
  sha256Hex,
  timingSafeEqual,
  verifyAdminRequest,
} from "./newsletter-auth.mjs";
import { extractUrls, parseInboundEmail } from "./newsletter-mime.mjs";
import {
  computeCatalogDiff,
  escapeHtml,
  getIsoWeekKey,
  renderConfirmEmail,
  renderIdeaNotificationEmail,
  renderWeeklyDigestEmail,
  sanitizeHeaderText,
} from "./newsletter-template.mjs";

export const SITE_ORIGIN = "https://webai.show";
export const MIN_ISSUE_INTERVAL_MS = 156 * 60 * 60 * 1000; // 6.5 days: max 1 weekly digest
export const SUBSCRIBE_SUCCESS_MESSAGE =
  "If that address is eligible, we've sent a confirmation link to your inbox.";
const UNSUB_TOKEN_PLACEHOLDER = "__WEBAI_UNSUB_TOKEN__";
const CATALOG_UPSERT_BATCH_SIZE = 80;

const SERVICE_ISOLATION_HEADERS = Object.freeze({
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
  "Cross-Origin-Resource-Policy": "same-origin",
  "Origin-Agent-Cluster": "?1",
  "Referrer-Policy": "strict-origin-when-cross-origin",
  "X-Content-Type-Options": "nosniff",
});

const EMAIL_RE = /^[^\s@]{1,64}@[^\s@]{1,253}\.[^\s@]{2,}$/;
const VALID_IDEA_STATUSES = new Set(["new", "planned", "built", "archived"]);
const VALID_SUBSCRIBER_STATUSES = new Set(["pending", "active", "unsubscribed", "bounced"]);

function envConfig(env = {}) {
  const siteUrl = String(env.SITE_ORIGIN || SITE_ORIGIN).replace(/\/+$/, "");
  return {
    siteUrl,
    fromEmail: String(env.NEWSLETTER_FROM_EMAIL || "paul@webai.show").trim(),
    fromName: String(env.NEWSLETTER_FROM_NAME || "Paul Kinlan").trim(),
    ideasEmail: String(env.IDEAS_EMAIL || "ideas@webai.show").trim(),
    ideasForwardTo: String(env.IDEAS_FORWARD_TO || "paul.kinlan@gmail.com").trim(),
    secret: String(env.NEWSLETTER_SECRET || env.ADMIN_API_TOKEN || "").trim(),
  };
}

export function withSecurityHeaders(
  response,
  { noStore = true, noIndex = false, allowSetCookie = false } = {},
) {
  const headers = new Headers(response.headers);
  if (!allowSetCookie) headers.delete("set-cookie");
  for (const [k, v] of Object.entries(SERVICE_ISOLATION_HEADERS)) headers.set(k, v);
  if (noStore) headers.set("Cache-Control", "no-store");
  if (noIndex) {
    headers.set("X-Robots-Tag", "noindex, nofollow");
    headers.set("X-Frame-Options", "DENY");
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

function jsonResponse(data, status = 200, { noIndex = false, extraHeaders = null } = {}) {
  const headers = new Headers({
    "Content-Type": "application/json; charset=utf-8",
  });
  if (extraHeaders) {
    for (const [k, v] of Object.entries(extraHeaders)) headers.set(k, v);
  }
  return withSecurityHeaders(
    new Response(JSON.stringify(data), { status, headers }),
    { noStore: true, noIndex, allowSetCookie: Boolean(extraHeaders?.["Set-Cookie"]) },
  );
}

function htmlResponse(html, status = 200, { noIndex = true } = {}) {
  return withSecurityHeaders(
    new Response(html, {
      status,
      headers: { "Content-Type": "text/html; charset=utf-8" },
    }),
    { noStore: true, noIndex },
  );
}

function renderStatusPage(
  {
    title,
    eyebrow,
    heading,
    message,
    details = "",
    backHref = "/newsletter/",
    backLabel = "Back to Newsletter & Ideas",
    extraBodyHtml = "",
  },
) {
  return `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <meta name="robots" content="noindex, nofollow" />
    <title>${escapeHtml(title)} — Web AI Showcase</title>
    <link rel="stylesheet" href="/public/styles.css" />
    <style>
      .dispatch-card {
        max-inline-size: 40rem;
        margin: 2.5rem auto;
        padding: clamp(1.25rem, 3vw, 2rem);
        background: var(--bg-raised);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        box-shadow: var(--shadow-sm);
      }
      .dispatch-card h1 {
        margin-block-start: 0.25rem;
      }
      .dispatch-actions {
        display: flex;
        flex-wrap: wrap;
        gap: 0.65rem;
        margin-block-start: 1.25rem;
      }
      .dispatch-actions .button {
        min-block-size: 2.75rem;
        min-inline-size: 2.75rem;
      }
      .dispatch-form {
        display: grid;
        gap: 0.75rem;
        margin-block-start: 1.25rem;
        padding-block-start: 1.25rem;
        border-block-start: 1px solid var(--border);
      }
      .dispatch-form label {
        font-weight: 600;
        font-size: 0.9rem;
      }
      .dispatch-form textarea {
        inline-size: 100%;
        min-block-size: 5rem;
      }
      .dispatch-form button {
        min-block-size: 2.75rem;
        min-inline-size: 2.75rem;
      }
    </style>
  </head>
  <body>
    <main id="content" tabindex="-1">
      <article class="dispatch-card">
        <p class="eyebrow">${escapeHtml(eyebrow)}</p>
        <h1>${escapeHtml(heading)}</h1>
        <p class="lede">${escapeHtml(message)}</p>
        ${details ? `<p class="muted">${escapeHtml(details)}</p>` : ""}
        ${extraBodyHtml}
        <div class="dispatch-actions">
          <a class="button" href="${escapeHtml(backHref)}">${escapeHtml(backLabel)}</a>
          <a class="button secondary" href="/">Browse all demos</a>
        </div>
      </article>
    </main>
  </body>
</html>`;
}

async function parseRequestBody(request) {
  const ct = (request.headers.get("content-type") || "").toLowerCase();
  try {
    if (ct.includes("application/json")) {
      const parsed = await request.json();
      return parsed && typeof parsed === "object" ? parsed : {};
    }
    if (ct.includes("application/x-www-form-urlencoded")) {
      const text = await request.text();
      return Object.fromEntries(new URLSearchParams(text));
    }
    const text = await request.text();
    if (!text.trim()) return {};
    try {
      const parsed = JSON.parse(text);
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch {
      return Object.fromEntries(new URLSearchParams(text));
    }
  } catch {
    return null;
  }
}

function getClientIp(request) {
  return (
    request.headers.get("cf-connecting-ip") ||
    request.headers.get("x-forwarded-for")?.split(",")[0]?.trim() ||
    "unknown"
  );
}

export async function checkRateLimit(
  db,
  key,
  limit,
  windowSec,
  nowSec = Math.floor(Date.now() / 1000),
) {
  const row = await db
    .prepare("SELECT key, count, window_start FROM rate_limits WHERE key = ?")
    .bind(key)
    .first();

  if (!row || nowSec - Number(row.window_start) >= windowSec) {
    await db
      .prepare(
        "INSERT INTO rate_limits (key, count, window_start) VALUES (?, 1, ?) ON CONFLICT(key) DO UPDATE SET count = 1, window_start = excluded.window_start",
      )
      .bind(key, nowSec)
      .run();
    return { allowed: true, remaining: Math.max(0, limit - 1) };
  }

  const currentCount = Number(row.count || 0);
  if (currentCount >= limit) {
    return {
      allowed: false,
      retryAfterSec: Math.max(1, windowSec - (nowSec - Number(row.window_start))),
    };
  }

  await db
    .prepare("UPDATE rate_limits SET count = count + 1 WHERE key = ?")
    .bind(key)
    .run();
  return { allowed: true, remaining: Math.max(0, limit - currentCount - 1) };
}

export function normalizeEmail(raw) {
  const email = String(raw || "").trim().toLowerCase();
  if (!email || email.length > 254 || !EMAIL_RE.test(email)) return null;
  return email;
}

export function neutralizeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\n\r]/.test(str)) {
    return `"${str.replaceAll('"', '""')}"`;
  }
  return str;
}

async function fetchNewsletterFeed(env, fetchAsset, siteUrl) {
  if (typeof fetchAsset === "function") {
    const res = await fetchAsset(new Request(`${siteUrl}/newsletter-feed.json`));
    if (res && res.ok) {
      return res.json();
    }
  }
  if (env?.ASSETS && typeof env.ASSETS.fetch === "function") {
    const res = await env.ASSETS.fetch(new Request(`${siteUrl}/newsletter-feed.json`));
    if (res && res.ok) {
      return res.json();
    }
  }
  throw new Error("Unable to load newsletter-feed.json from static ASSETS");
}

async function loadKnownCatalogItems(db) {
  const res = await db
    .prepare(
      "SELECT item_key, kind, slug, title, first_seen_at, first_issue_id, content_hash, last_seen_at, metadata_json FROM newsletter_catalog_items",
    )
    .all();
  const map = new Map();
  for (const row of res?.results || []) {
    map.set(row.item_key, row);
  }
  return map;
}

async function upsertCatalogItems(
  db,
  items,
  { issueId = null, nowIso = new Date().toISOString() } = {},
) {
  if (!Array.isArray(items) || items.length === 0) return;
  const sql = `INSERT INTO newsletter_catalog_items
     (item_key, kind, slug, title, first_seen_at, first_issue_id, content_hash, last_seen_at, metadata_json)
   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
   ON CONFLICT(item_key) DO UPDATE SET
     title = excluded.title,
     content_hash = excluded.content_hash,
     last_seen_at = excluded.last_seen_at,
     metadata_json = excluded.metadata_json`;

  const stmts = items.map((item) => {
    const metadataJson = JSON.stringify({
      href: item.href,
      kicker: item.kicker,
      description: item.description,
      thumb: item.thumb,
      category: item.category,
      subdomain: item.subdomain,
      hfId: item.hfId,
      task: item.task,
      modality: item.modality,
      backend: item.backend,
      dtype: item.dtype,
      sizeMB: item.sizeMB,
      blurb: item.blurb,
      unlocks: item.unlocks,
    });
    return db
      .prepare(sql)
      .bind(
        item.itemKey,
        item.kind,
        item.slug,
        item.title,
        nowIso,
        issueId,
        item.contentHash,
        nowIso,
        metadataJson,
      );
  });

  if (typeof db.batch === "function") {
    for (let i = 0; i < stmts.length; i += CATALOG_UPSERT_BATCH_SIZE) {
      await db.batch(stmts.slice(i, i + CATALOG_UPSERT_BATCH_SIZE));
    }
    return;
  }

  for (const stmt of stmts) {
    await stmt.run();
  }
}

async function getNextIssueNumber(db) {
  const row = await db
    .prepare(
      "SELECT COALESCE(MAX(issue_number), 0) AS max_num FROM newsletter_issues WHERE trigger_source IN ('cron', 'admin_manual') AND status = 'sent'",
    )
    .first();
  return Number(row?.max_num || 0) + 1;
}

export async function runWeeklyDigest(
  env,
  {
    triggerSource = "cron",
    dryRun = false,
    force = false,
    fetchAsset = null,
    now = new Date(),
  } = {},
) {
  if (!env?.DB) {
    return { ok: false, status: "error", error: "D1 database (DB) is not bound" };
  }
  const cfg = envConfig(env);
  const nowIso = now.toISOString();
  const nowMs = now.getTime();
  const baseWeekKey = getIsoWeekKey(now);

  // 1. Enforce at-most-once-per-week rate limit unless admin explicitly sets force=true.
  const lastSent = await env.DB
    .prepare(
      "SELECT id, issue_number, week_key, sent_at FROM newsletter_issues WHERE status = 'sent' AND trigger_source IN ('cron', 'admin_manual') AND sent_at IS NOT NULL ORDER BY sent_at DESC LIMIT 1",
    )
    .first();

  if (lastSent?.sent_at && !force) {
    const lastMs = Date.parse(lastSent.sent_at);
    if (Number.isFinite(lastMs) && nowMs - lastMs < MIN_ISSUE_INTERVAL_MS) {
      const nextIssueNumber = await getNextIssueNumber(env.DB);
      if (!dryRun) {
        await env.DB
          .prepare(
            `INSERT INTO newsletter_issues
               (id, issue_number, week_key, subject, status, trigger_source, created_at, error_message)
             VALUES (?, ?, ?, ?, 'skipped_rate_limit', ?, ?, ?)`,
          )
          .bind(
            crypto.randomUUID(),
            nextIssueNumber,
            baseWeekKey,
            `Skipped (${baseWeekKey}): weekly rate limit active`,
            triggerSource,
            nowIso,
            `Last issue #${lastSent.issue_number} sent at ${lastSent.sent_at}`,
          )
          .run();
      }
      return {
        ok: true,
        status: "skipped_rate_limit",
        weekKey: baseWeekKey,
        lastSentAt: lastSent.sent_at,
        dryRun,
      };
    }
  }

  // 2. Load current feed snapshot and known catalog state.
  const feed = await fetchNewsletterFeed(env, fetchAsset, cfg.siteUrl);
  const knownItems = await loadKnownCatalogItems(env.DB);
  const diff = computeCatalogDiff(feed, knownItems, { siteUrl: cfg.siteUrl });

  // 3. On first ever run without force, seed baseline quietly so we don't blast 466 historical demos.
  if (diff.isInitialBaseline && !force) {
    if (!dryRun) {
      await upsertCatalogItems(env.DB, diff.allItems, { issueId: null, nowIso });
      const nextIssueNumber = await getNextIssueNumber(env.DB);
      await env.DB
        .prepare(
          `INSERT INTO newsletter_issues
             (id, issue_number, week_key, subject, status, new_showcases_count, new_models_count, updated_count, diff_json, trigger_source, created_at)
           VALUES (?, ?, ?, ?, 'skipped_no_changes', 0, 0, 0, ?, ?, ?)`,
        )
        .bind(
          crypto.randomUUID(),
          nextIssueNumber,
          baseWeekKey,
          `Baseline seeded (${diff.allItems.length} existing catalog items)`,
          JSON.stringify({ seeded: true, seededCount: diff.allItems.length }),
          triggerSource,
          nowIso,
        )
        .run();
    }
    return {
      ok: true,
      status: "skipped_no_changes",
      seeded: true,
      seededCount: diff.allItems.length,
      weekKey: baseWeekKey,
      dryRun,
    };
  }

  // 4. Skip cleanly when there are zero new showcases, zero new models, and zero updates.
  if (!diff.hasChanges && !force) {
    if (!dryRun) {
      const nextIssueNumber = await getNextIssueNumber(env.DB);
      await env.DB
        .prepare(
          `INSERT INTO newsletter_issues
             (id, issue_number, week_key, subject, status, trigger_source, created_at)
           VALUES (?, ?, ?, ?, 'skipped_no_changes', ?, ?)`,
        )
        .bind(
          crypto.randomUUID(),
          nextIssueNumber,
          baseWeekKey,
          `Skipped (${baseWeekKey}): no catalog changes`,
          triggerSource,
          nowIso,
        )
        .run();
    }
    return {
      ok: true,
      status: "skipped_no_changes",
      seeded: false,
      weekKey: baseWeekKey,
      dryRun,
    };
  }

  // If forced on initial baseline or zero-diff, highlight recent showcases/models cleanly.
  const effectiveDiff = diff.hasChanges ? diff : {
    ...diff,
    newShowcases: diff.allItems.filter((i) => i.kind === "showcase").slice(0, 6),
    newModels: diff.allItems.filter((i) => i.kind === "model").slice(0, 8),
    updatedItems: [],
  };

  const issueNumber = await getNextIssueNumber(env.DB);
  const weekKey = lastSent?.week_key === baseWeekKey && force
    ? `${baseWeekKey}-manual-${issueNumber}`
    : baseWeekKey;

  const placeholderUnsubUrl =
    `${cfg.siteUrl}/newsletter/unsubscribe?token=${UNSUB_TOKEN_PLACEHOLDER}`;
  const rendered = renderWeeklyDigestEmail({
    issueNumber,
    weekKey,
    diff: effectiveDiff,
    stats: feed?.stats || {},
    fromName: cfg.fromName,
    ideasEmail: cfg.ideasEmail,
    unsubscribeUrl: placeholderUnsubUrl,
    siteUrl: cfg.siteUrl,
  });

  const activeRows = await env.DB
    .prepare(
      "SELECT id, email, name, unsubscribe_token FROM subscribers WHERE status = 'active' ORDER BY subscribed_at ASC",
    )
    .all();
  const recipients = activeRows?.results || [];

  if (dryRun) {
    return {
      ok: true,
      status: "dry_run",
      dryRun: true,
      issueNumber,
      weekKey,
      subject: rendered.subject,
      recipientCount: recipients.length,
      counts: {
        newShowcases: effectiveDiff.newShowcases.length,
        newModels: effectiveDiff.newModels.length,
        updated: effectiveDiff.updatedItems.length,
      },
      html: rendered.html.replaceAll(UNSUB_TOKEN_PLACEHOLDER, "preview-token"),
      text: rendered.text.replaceAll(UNSUB_TOKEN_PLACEHOLDER, "preview-token"),
    };
  }

  if (!env.EMAIL || typeof env.EMAIL.send !== "function") {
    return {
      ok: false,
      status: "error",
      error: "Email sending binding (EMAIL) is not configured",
    };
  }

  const issueId = crypto.randomUUID();
  const storedHtml = rendered.html.replaceAll(UNSUB_TOKEN_PLACEHOLDER, "unsubscribe-token");
  const storedText = rendered.text.replaceAll(UNSUB_TOKEN_PLACEHOLDER, "unsubscribe-token");
  const diffSummary = {
    newShowcases: effectiveDiff.newShowcases.map((s) => s.slug),
    newModels: effectiveDiff.newModels.map((m) => m.slug),
    updated: effectiveDiff.updatedItems.map((u) => u.itemKey),
  };

  await env.DB
    .prepare(
      `INSERT INTO newsletter_issues
         (id, issue_number, week_key, subject, status, new_showcases_count, new_models_count, updated_count, recipient_count, sent_count, failed_count, html_body, text_body, diff_json, trigger_source, created_at)
       VALUES (?, ?, ?, ?, 'sending', ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?)`,
    )
    .bind(
      issueId,
      issueNumber,
      weekKey,
      rendered.subject,
      effectiveDiff.newShowcases.length,
      effectiveDiff.newModels.length,
      effectiveDiff.updatedItems.length,
      recipients.length,
      storedHtml,
      storedText,
      JSON.stringify(diffSummary),
      triggerSource,
      nowIso,
    )
    .run();

  let sentCount = 0;
  let failedCount = 0;
  let lastError = null;

  for (const sub of recipients) {
    const existingDelivery = await env.DB
      .prepare(
        "SELECT id, status FROM newsletter_deliveries WHERE issue_id = ? AND subscriber_id = ?",
      )
      .bind(issueId, sub.id)
      .first();
    if (existingDelivery?.status === "sent") {
      sentCount++;
      continue;
    }

    const encodedToken = encodeURIComponent(sub.unsubscribe_token);
    const personalUnsubUrl = `${cfg.siteUrl}/newsletter/unsubscribe?token=${encodedToken}`;
    const personalHtml = rendered.html.replaceAll(UNSUB_TOKEN_PLACEHOLDER, encodedToken);
    const personalText = rendered.text.replaceAll(UNSUB_TOKEN_PLACEHOLDER, encodedToken);

    try {
      const sendResult = await env.EMAIL.send({
        from: { email: cfg.fromEmail, name: cfg.fromName },
        to: sub.email,
        replyTo: cfg.ideasEmail,
        subject: sanitizeHeaderText(rendered.subject),
        html: personalHtml,
        text: personalText,
        headers: {
          "List-Unsubscribe":
            `<${personalUnsubUrl}>, <mailto:unsubscribe@webai.show?subject=unsubscribe>`,
          "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
          "Auto-Submitted": "auto-generated",
        },
      });
      const providerMsgId = sendResult?.messageId || sendResult?.id || null;
      await env.DB
        .prepare(
          `INSERT INTO newsletter_deliveries
             (id, issue_id, subscriber_id, email, status, provider_message_id, sent_at)
           VALUES (?, ?, ?, ?, 'sent', ?, ?)
           ON CONFLICT(issue_id, subscriber_id) DO UPDATE SET
             status = 'sent',
             provider_message_id = excluded.provider_message_id,
             error_message = NULL,
             sent_at = excluded.sent_at`,
        )
        .bind(
          crypto.randomUUID(),
          issueId,
          sub.id,
          sub.email,
          providerMsgId,
          new Date().toISOString(),
        )
        .run();
      sentCount++;
    } catch (err) {
      failedCount++;
      lastError = String(err?.message || err || "Send failed").slice(0, 400);
      await env.DB
        .prepare(
          `INSERT INTO newsletter_deliveries
             (id, issue_id, subscriber_id, email, status, error_message, sent_at)
           VALUES (?, ?, ?, ?, 'failed', ?, ?)
           ON CONFLICT(issue_id, subscriber_id) DO UPDATE SET
             status = 'failed',
             error_message = excluded.error_message,
             sent_at = excluded.sent_at`,
        )
        .bind(crypto.randomUUID(), issueId, sub.id, sub.email, lastError, new Date().toISOString())
        .run();
    }
  }

  const finalStatus = recipients.length > 0 && sentCount === 0 ? "failed" : "sent";
  const sentAt = finalStatus === "sent" ? new Date().toISOString() : null;

  if (finalStatus === "sent") {
    const itemsToPersist = diff.isInitialBaseline
      ? diff.allItems
      : [...effectiveDiff.newShowcases, ...effectiveDiff.newModels, ...effectiveDiff.updatedItems];
    await upsertCatalogItems(env.DB, itemsToPersist, { issueId, nowIso });
  }

  await env.DB
    .prepare(
      "UPDATE newsletter_issues SET status = ?, sent_count = ?, failed_count = ?, sent_at = ?, error_message = ? WHERE id = ?",
    )
    .bind(finalStatus, sentCount, failedCount, sentAt, lastError, issueId)
    .run();

  return {
    ok: finalStatus === "sent",
    status: finalStatus,
    issueId,
    issueNumber,
    weekKey,
    subject: rendered.subject,
    recipientCount: recipients.length,
    sentCount,
    failedCount,
    error: lastError,
    counts: {
      newShowcases: effectiveDiff.newShowcases.length,
      newModels: effectiveDiff.newModels.length,
      updated: effectiveDiff.updatedItems.length,
    },
  };
}

export async function deliverIssueToSubscriberIds(env, issueId, subscriberIds = []) {
  // Helper for idempotent retry delivery on an existing issue row.
  if (!env?.DB || !env?.EMAIL?.send) {
    throw new Error("DB and EMAIL bindings are required");
  }
  const cfg = envConfig(env);
  const issue = await env.DB
    .prepare("SELECT * FROM newsletter_issues WHERE id = ?")
    .bind(issueId)
    .first();
  if (!issue) throw new Error(`Issue not found: ${issueId}`);

  let sentCount = 0;
  let skippedCount = 0;
  let failedCount = 0;

  for (const subId of subscriberIds) {
    const existing = await env.DB
      .prepare(
        "SELECT id, status FROM newsletter_deliveries WHERE issue_id = ? AND subscriber_id = ?",
      )
      .bind(issueId, subId)
      .first();
    if (existing?.status === "sent") {
      skippedCount++;
      continue;
    }
    const sub = await env.DB
      .prepare("SELECT id, email, unsubscribe_token, status FROM subscribers WHERE id = ?")
      .bind(subId)
      .first();
    if (!sub || sub.status !== "active") {
      skippedCount++;
      continue;
    }

    const encodedToken = encodeURIComponent(sub.unsubscribe_token);
    const personalUnsubUrl = `${cfg.siteUrl}/newsletter/unsubscribe?token=${encodedToken}`;
    const html = String(issue.html_body || "").replaceAll("unsubscribe-token", encodedToken);
    const text = String(issue.text_body || "").replaceAll("unsubscribe-token", encodedToken);

    try {
      const res = await env.EMAIL.send({
        from: { email: cfg.fromEmail, name: cfg.fromName },
        to: sub.email,
        replyTo: cfg.ideasEmail,
        subject: sanitizeHeaderText(issue.subject),
        html,
        text,
        headers: {
          "List-Unsubscribe":
            `<${personalUnsubUrl}>, <mailto:unsubscribe@webai.show?subject=unsubscribe>`,
          "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
          "Auto-Submitted": "auto-generated",
        },
      });
      await env.DB
        .prepare(
          `INSERT INTO newsletter_deliveries
             (id, issue_id, subscriber_id, email, status, provider_message_id, sent_at)
           VALUES (?, ?, ?, ?, 'sent', ?, ?)
           ON CONFLICT(issue_id, subscriber_id) DO UPDATE SET
             status = 'sent',
             provider_message_id = excluded.provider_message_id,
             error_message = NULL,
             sent_at = excluded.sent_at`,
        )
        .bind(
          crypto.randomUUID(),
          issueId,
          sub.id,
          sub.email,
          res?.messageId || null,
          new Date().toISOString(),
        )
        .run();
      sentCount++;
    } catch (err) {
      failedCount++;
      await env.DB
        .prepare(
          `INSERT INTO newsletter_deliveries
             (id, issue_id, subscriber_id, email, status, error_message, sent_at)
           VALUES (?, ?, ?, ?, 'failed', ?, ?)
           ON CONFLICT(issue_id, subscriber_id) DO UPDATE SET
             status = 'failed',
             error_message = excluded.error_message,
             sent_at = excluded.sent_at`,
        )
        .bind(
          crypto.randomUUID(),
          issueId,
          sub.id,
          sub.email,
          String(err?.message || err).slice(0, 400),
          new Date().toISOString(),
        )
        .run();
    }
  }

  return { sentCount, skippedCount, failedCount };
}

export async function handleScheduledDigest(controller, env, ctx) {
  const promise = runWeeklyDigest(env, { triggerSource: "cron", dryRun: false, force: false });
  if (ctx && typeof ctx.waitUntil === "function") {
    ctx.waitUntil(promise);
  }
  return promise;
}

export async function handleInboundEmail(message, env, ctx) {
  const cfg = envConfig(env);
  const rawBuffer = await new Response(message.raw).arrayBuffer();
  const parsed = parseInboundEmail(rawBuffer);

  const fromEmail = String(message.from || parsed.fromEmail || "").trim().toLowerCase();
  const toAddress = String(message.to || parsed.toAddress || "").trim().toLowerCase();
  const subject = parsed.subject || "(no subject)";
  const nowIso = new Date().toISOString();

  if (
    toAddress.startsWith("unsubscribe@") ||
    subject.trim().toLowerCase() === "unsubscribe"
  ) {
    if (env?.DB && fromEmail) {
      await env.DB
        .prepare(
          "UPDATE subscribers SET status = 'unsubscribed', unsubscribed_at = ?, unsubscribe_reason = COALESCE(unsubscribe_reason, 'email-unsubscribe') WHERE email = ?",
        )
        .bind(nowIso, fromEmail)
        .run();
    }
    return { ok: true, action: "unsubscribed", fromEmail };
  }

  const ideaId = crypto.randomUUID();
  const extractedUrls = parsed.extractedUrls || [];

  if (env?.DB) {
    await env.DB
      .prepare(
        `INSERT INTO demo_ideas
           (id, source, from_email, from_name, to_address, subject, body_text, extracted_urls_json, message_id, status, received_at, updated_at)
         VALUES (?, 'email', ?, ?, ?, ?, ?, ?, ?, 'new', ?, ?)`,
      )
      .bind(
        ideaId,
        fromEmail || null,
        parsed.fromName || null,
        toAddress || null,
        subject.slice(0, 300),
        (parsed.textBody || "").slice(0, 20000),
        JSON.stringify(extractedUrls),
        parsed.messageId || null,
        nowIso,
        nowIso,
      )
      .run();
  }

  let forwarded = false;
  if (cfg.ideasForwardTo && typeof message.forward === "function") {
    try {
      await message.forward(cfg.ideasForwardTo);
      forwarded = true;
    } catch {
      forwarded = false;
    }
  }

  return { ok: true, action: "captured_idea", id: ideaId, forwarded, extractedUrls };
}

async function handleSubscribe(request, env) {
  if (!env?.DB) {
    return jsonResponse({ error: "Newsletter database is not configured yet." }, 503);
  }
  const body = await parseRequestBody(request);
  if (!body) {
    return jsonResponse({ error: "Invalid request payload." }, 400);
  }
  // Honeypot field: silently succeed without touching D1 or sending email.
  if (String(body.website || "").trim()) {
    return jsonResponse({
      ok: true,
      message: SUBSCRIBE_SUCCESS_MESSAGE,
    });
  }

  const email = normalizeEmail(body.email);
  if (!email) {
    return jsonResponse({ error: "Please enter a valid email address." }, 400);
  }

  const cfg = envConfig(env);
  const ipHash = await hashIp(getClientIp(request), cfg.secret);

  const ipLimit = await checkRateLimit(env.DB, `sub:ip:${ipHash}`, 8, 900);
  if (!ipLimit.allowed) {
    return jsonResponse(
      { error: "Too many subscription attempts. Please try again in a few minutes." },
      429,
      { extraHeaders: { "Retry-After": String(ipLimit.retryAfterSec) } },
    );
  }

  const emailHash = await sha256Hex(email);
  const emailLimit = await checkRateLimit(env.DB, `sub:email:${emailHash}`, 3, 900);
  if (!emailLimit.allowed) {
    return jsonResponse(
      { error: "Confirmation was recently requested for this address. Check your inbox shortly." },
      429,
      { extraHeaders: { "Retry-After": String(emailLimit.retryAfterSec) } },
    );
  }

  const name = String(body.name || "").trim().slice(0, 120) || null;
  const source = String(body.source || "newsletter-page").trim().slice(0, 64) || "newsletter-page";
  const existing = await env.DB
    .prepare("SELECT id, status, unsubscribe_token FROM subscribers WHERE email = ?")
    .bind(email)
    .first();

  // Privacy: never reveal whether an email is already actively subscribed.
  if (existing?.status === "active") {
    return jsonResponse({
      ok: true,
      message: SUBSCRIBE_SUCCESS_MESSAGE,
    });
  }

  if (!env.EMAIL || typeof env.EMAIL.send !== "function") {
    return jsonResponse({ error: "Email delivery service is not configured yet." }, 503);
  }

  const confirmToken = randomToken(24);
  const confirmTokenHash = await sha256Hex(confirmToken);
  const unsubscribeToken = existing?.unsubscribe_token || randomToken(24);
  const nowIso = new Date().toISOString();

  if (existing) {
    await env.DB
      .prepare(
        `UPDATE subscribers
         SET name = COALESCE(?, name),
             status = 'pending',
             confirm_token_hash = ?,
             unsubscribe_token = ?,
             source = ?,
             subscribed_at = ?,
             unsubscribed_at = NULL,
             unsubscribe_reason = NULL,
             ip_hash = ?
         WHERE id = ?`,
      )
      .bind(name, confirmTokenHash, unsubscribeToken, source, nowIso, ipHash, existing.id)
      .run();
  } else {
    await env.DB
      .prepare(
        `INSERT INTO subscribers
           (id, email, name, status, confirm_token_hash, unsubscribe_token, source, subscribed_at, ip_hash)
         VALUES (?, ?, ?, 'pending', ?, ?, ?, ?, ?)`,
      )
      .bind(
        crypto.randomUUID(),
        email,
        name,
        confirmTokenHash,
        unsubscribeToken,
        source,
        nowIso,
        ipHash,
      )
      .run();
  }

  const confirmUrl = `${cfg.siteUrl}/newsletter/confirm?token=${encodeURIComponent(confirmToken)}`;
  const emailContent = renderConfirmEmail({
    confirmUrl,
    fromName: cfg.fromName,
    ideasEmail: cfg.ideasEmail,
    siteUrl: cfg.siteUrl,
  });

  try {
    await env.EMAIL.send({
      from: { email: cfg.fromEmail, name: cfg.fromName },
      to: email,
      replyTo: cfg.ideasEmail,
      subject: sanitizeHeaderText(emailContent.subject),
      html: emailContent.html,
      text: emailContent.text,
    });
  } catch {
    return jsonResponse(
      { error: "Unable to send the confirmation email right now. Please try again later." },
      502,
    );
  }

  return jsonResponse({
    ok: true,
    message: SUBSCRIBE_SUCCESS_MESSAGE,
  });
}

async function handleConfirmGet(request, url, env) {
  if (!env?.DB) {
    return htmlResponse(
      renderStatusPage({
        title: "Service Unavailable",
        eyebrow: "Weekly Web AI Dispatch",
        heading: "Confirmation temporarily unavailable",
        message: "The newsletter database is not configured yet.",
      }),
      503,
    );
  }

  const token = url.searchParams.get("token") || "";
  if (!token) {
    return htmlResponse(
      renderStatusPage({
        title: "Invalid Confirmation Link",
        eyebrow: "Weekly Web AI Dispatch",
        heading: "Missing confirmation token",
        message: "This confirmation link is incomplete or expired.",
      }),
      400,
    );
  }

  const tokenHash = await sha256Hex(token);
  const sub = await env.DB
    .prepare(
      "SELECT id, email, status, unsubscribe_token FROM subscribers WHERE confirm_token_hash = ?",
    )
    .bind(tokenHash)
    .first();

  if (!sub) {
    return htmlResponse(
      renderStatusPage({
        title: "Link Invalid or Already Used",
        eyebrow: "Weekly Web AI Dispatch",
        heading: "Confirmation link invalid or already used",
        message:
          "If you already confirmed your subscription, you're all set. Otherwise, request a fresh link below.",
      }),
      400,
    );
  }

  const nowIso = new Date().toISOString();
  await env.DB
    .prepare(
      `UPDATE subscribers
       SET status = 'active',
           confirmed_at = COALESCE(confirmed_at, ?),
           confirm_token_hash = NULL,
           unsubscribed_at = NULL,
           unsubscribe_reason = NULL
       WHERE id = ?`,
    )
    .bind(nowIso, sub.id)
    .run();

  const unsubHref = `/newsletter/unsubscribe?token=${encodeURIComponent(sub.unsubscribe_token)}`;
  return htmlResponse(
    renderStatusPage({
      title: "Subscription Confirmed",
      eyebrow: "Weekly Web AI Dispatch · Confirmed",
      heading: "You're subscribed to the Weekly Web AI Dispatch",
      message:
        "You'll receive an automatically generated visual digest at most once per week, and only when new browser-runnable AI demos or showcases land on webai.show.",
      details:
        `Confirmed address: ${sub.email}. Reply to any issue or email ideas@webai.show anytime.`,
      extraBodyHtml: `<p class="muted"><a href="${
        escapeHtml(unsubHref)
      }">Unsubscribe in one click</a></p>`,
    }),
    200,
  );
}

async function handleUnsubscribeGet(url, env) {
  if (!env?.DB) {
    return htmlResponse(
      renderStatusPage({
        title: "Service Unavailable",
        eyebrow: "Weekly Web AI Dispatch",
        heading: "Unsubscribe temporarily unavailable",
        message: "The newsletter database is not configured yet.",
      }),
      503,
    );
  }

  const token = url.searchParams.get("token") || "";
  if (!token) {
    return htmlResponse(
      renderStatusPage({
        title: "Invalid Unsubscribe Link",
        eyebrow: "Weekly Web AI Dispatch",
        heading: "Missing unsubscribe token",
        message:
          "Please use the unsubscribe link at the bottom of your digest email, or reply with 'unsubscribe'.",
      }),
      400,
    );
  }

  const sub = await env.DB
    .prepare("SELECT id, email, status FROM subscribers WHERE unsubscribe_token = ?")
    .bind(token)
    .first();

  if (!sub) {
    return htmlResponse(
      renderStatusPage({
        title: "Unsubscribe Link Not Found",
        eyebrow: "Weekly Web AI Dispatch",
        heading: "We couldn't find that subscription",
        message: "This unsubscribe link is invalid or no longer active.",
      }),
      404,
    );
  }

  const nowIso = new Date().toISOString();
  await env.DB
    .prepare(
      "UPDATE subscribers SET status = 'unsubscribed', unsubscribed_at = COALESCE(unsubscribed_at, ?) WHERE id = ?",
    )
    .bind(nowIso, sub.id)
    .run();

  const reasonFormHtml = `
    <form class="dispatch-form" method="post" action="/api/newsletter/unsubscribe">
      <input type="hidden" name="token" value="${escapeHtml(token)}" />
      <label for="unsub-reason">Optional feedback (why are you unsubscribing?)</label>
      <textarea id="unsub-reason" name="reason" maxlength="500" placeholder="Too frequent, not relevant, or anything we could improve…"></textarea>
      <div><button type="submit" class="secondary">Save optional feedback</button></div>
    </form>`;

  return htmlResponse(
    renderStatusPage({
      title: "Unsubscribed",
      eyebrow: "Weekly Web AI Dispatch · Unsubscribed",
      heading: "You've been unsubscribed",
      message:
        `${sub.email} has been immediately removed from future Weekly Web AI Dispatch emails.`,
      details: "You can re-subscribe anytime from the Newsletter & Ideas page.",
      extraBodyHtml: reasonFormHtml,
    }),
    200,
  );
}

async function handleUnsubscribePost(request, url, env) {
  if (!env?.DB) {
    return jsonResponse({ error: "Newsletter database is not configured yet." }, 503);
  }
  const body = await parseRequestBody(request);
  const token = String(url.searchParams.get("token") || body?.token || "").trim();
  const reason = String(body?.reason || "").trim().slice(0, 500) || null;

  if (!token) {
    return jsonResponse({ error: "Missing unsubscribe token." }, 400);
  }

  const sub = await env.DB
    .prepare("SELECT id, email FROM subscribers WHERE unsubscribe_token = ?")
    .bind(token)
    .first();

  if (!sub) {
    return jsonResponse({ error: "Subscription not found." }, 404);
  }

  const nowIso = new Date().toISOString();
  await env.DB
    .prepare(
      `UPDATE subscribers
       SET status = 'unsubscribed',
           unsubscribed_at = COALESCE(unsubscribed_at, ?),
           unsubscribe_reason = COALESCE(?, unsubscribe_reason)
       WHERE id = ?`,
    )
    .bind(nowIso, reason, sub.id)
    .run();

  const accept = request.headers.get("accept") || "";
  if (accept.includes("text/html") && !accept.includes("application/json")) {
    return htmlResponse(
      renderStatusPage({
        title: "Unsubscribed",
        eyebrow: "Weekly Web AI Dispatch · Unsubscribed",
        heading: "You've been unsubscribed",
        message: `${sub.email} will receive no further emails.`,
        details: reason ? "Thanks for sharing your feedback." : "",
      }),
      200,
    );
  }

  return jsonResponse({ ok: true, status: "unsubscribed" });
}

async function handleIdeasPost(request, env) {
  if (!env?.DB) {
    return jsonResponse({ error: "Ideas database is not configured yet." }, 503);
  }
  const body = await parseRequestBody(request);
  if (!body) {
    return jsonResponse({ error: "Invalid request payload." }, 400);
  }
  if (String(body.website || "").trim()) {
    return jsonResponse({ ok: true, id: "accepted", extractedUrls: [] }, 201);
  }

  const cfg = envConfig(env);
  const ipHash = await hashIp(getClientIp(request), cfg.secret);
  const limit = await checkRateLimit(env.DB, `ideas:ip:${ipHash}`, 5, 900);
  if (!limit.allowed) {
    return jsonResponse(
      {
        error:
          "Too many idea submissions right now. Please wait a few minutes or email ideas@webai.show.",
      },
      429,
      { extraHeaders: { "Retry-After": String(limit.retryAfterSec) } },
    );
  }

  const rawEmail = String(body.email || "").trim();
  const fromEmail = rawEmail ? normalizeEmail(rawEmail) : null;
  if (rawEmail && !fromEmail) {
    return jsonResponse(
      { error: "Please enter a valid reply email address (or leave it blank)." },
      400,
    );
  }

  const fromName = String(body.name || "").trim().slice(0, 120) || null;
  const rawUrl = String(body.url || "").trim().slice(0, 1000);
  const rawBody = String(body.body || "").trim();
  const combinedBody = [rawUrl ? `Reference URL: ${rawUrl}` : "", rawBody].filter(Boolean).join(
    "\n\n",
  );
  if (combinedBody.length < 4 || combinedBody.length > 10000) {
    return jsonResponse(
      { error: "Please describe the model or demo idea (at least 4 characters)." },
      400,
    );
  }

  const subject = sanitizeHeaderText(
    String(body.subject || "").trim().slice(0, 200) ||
      combinedBody.split(/\r?\n/)[0].slice(0, 120) ||
      "Web AI demo suggestion",
  );

  const extractedUrls = extractUrls(`${subject}\n${combinedBody}`);
  const id = crypto.randomUUID();
  const nowIso = new Date().toISOString();

  await env.DB
    .prepare(
      `INSERT INTO demo_ideas
         (id, source, from_email, from_name, to_address, subject, body_text, extracted_urls_json, status, received_at, updated_at)
       VALUES (?, 'web_form', ?, ?, ?, ?, ?, ?, 'new', ?, ?)`,
    )
    .bind(
      id,
      fromEmail,
      fromName,
      cfg.ideasEmail,
      subject,
      combinedBody,
      JSON.stringify(extractedUrls),
      nowIso,
      nowIso,
    )
    .run();

  if (env.EMAIL && typeof env.EMAIL.send === "function" && cfg.ideasForwardTo) {
    try {
      const notif = renderIdeaNotificationEmail(
        {
          id,
          source: "web_form",
          fromEmail,
          fromName,
          subject,
          bodyText: combinedBody,
          extractedUrls,
        },
        { siteUrl: cfg.siteUrl },
      );
      await env.EMAIL.send({
        from: { email: cfg.fromEmail, name: "Web AI Showcase Ideas" },
        to: cfg.ideasForwardTo,
        replyTo: fromEmail || cfg.ideasEmail,
        subject: sanitizeHeaderText(notif.subject),
        html: notif.html,
        text: notif.text,
      });
    } catch {
      // Non-fatal: D1 capture already succeeded.
    }
  }

  return jsonResponse({ ok: true, id, extractedUrls }, 201);
}

async function handleAdminLogin(request, env) {
  const configuredToken = String(env?.ADMIN_API_TOKEN || "").trim();
  if (!configuredToken) {
    return jsonResponse(
      { error: "Token login is disabled; sign in with Cloudflare Access." },
      403,
      {
        noIndex: true,
      },
    );
  }
  if (env?.DB) {
    const cfg = envConfig(env);
    const ipHash = await hashIp(getClientIp(request), cfg.secret);
    const limit = await checkRateLimit(env.DB, `admin:login:${ipHash}`, 10, 900);
    if (!limit.allowed) {
      return jsonResponse(
        { error: "Too many login attempts. Please wait a few minutes." },
        429,
        { noIndex: true, extraHeaders: { "Retry-After": String(limit.retryAfterSec) } },
      );
    }
  }
  const body = await parseRequestBody(request);
  const supplied = String(body?.token || "").trim();
  if (!supplied || !timingSafeEqual(supplied, configuredToken)) {
    return jsonResponse({ error: "Invalid admin token." }, 401, { noIndex: true });
  }

  const cookieValue = await createAdminSessionCookieValue(env);
  const secureAttr = new URL(request.url).protocol === "https:" ? "; Secure" : "";
  return jsonResponse(
    { ok: true },
    200,
    {
      noIndex: true,
      extraHeaders: {
        "Set-Cookie": `${ADMIN_SESSION_COOKIE}=${
          encodeURIComponent(cookieValue)
        }; Path=/; HttpOnly; SameSite=Strict; Max-Age=43200${secureAttr}`,
      },
    },
  );
}

function handleAdminLogout(request) {
  const secureAttr = new URL(request.url).protocol === "https:" ? "; Secure" : "";
  return jsonResponse(
    { ok: true },
    200,
    {
      noIndex: true,
      extraHeaders: {
        "Set-Cookie":
          `${ADMIN_SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0${secureAttr}`,
      },
    },
  );
}

function renderAdminLoginPage() {
  return `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <meta name="robots" content="noindex, nofollow" />
    <title>Admin Sign In — Web AI Showcase</title>
    <link rel="stylesheet" href="/public/styles.css" />
    <style>
      .auth-card {
        max-inline-size: 28rem;
        margin: 4rem auto;
        padding: 1.5rem;
        background: var(--bg-raised);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        box-shadow: var(--shadow-sm);
      }
      .auth-form {
        display: grid;
        gap: 0.75rem;
        margin-block-start: 1rem;
      }
      .auth-form button {
        min-block-size: 2.75rem;
      }
    </style>
  </head>
  <body>
    <main id="content" tabindex="-1">
      <section class="auth-card">
        <p class="eyebrow">Protected Area</p>
        <h1>Newsletter Admin Sign In</h1>
        <p class="muted">Enter your configured <code>ADMIN_API_TOKEN</code> to continue.</p>
        <form id="login-form" class="auth-form">
          <label for="admin-token">Admin token</label>
          <input id="admin-token" name="token" type="password" autocomplete="current-password" required />
          <button type="submit">Sign in</button>
          <p id="login-status" class="status" role="status" aria-live="polite"></p>
        </form>
      </section>
    </main>
    <script type="module">
      const form = document.getElementById("login-form");
      const status = document.getElementById("login-status");
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        status.textContent = "Verifying…";
        status.className = "status";
        const token = document.getElementById("admin-token").value;
        const res = await fetch("/api/admin/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ token }),
        });
        if (res.ok) {
          location.replace("/admin/");
        } else {
          status.textContent = "Authentication failed.";
          status.className = "status err";
        }
      });
    </script>
  </body>
</html>`;
}

async function handleAdminOverview(env, fetchAsset) {
  if (!env?.DB) {
    return jsonResponse({ error: "D1 database (DB) is not bound." }, 503, { noIndex: true });
  }
  const cfg = envConfig(env);

  const countsRows = await env.DB
    .prepare("SELECT status, COUNT(*) AS cnt FROM subscribers GROUP BY status")
    .all();
  const counts = { active: 0, pending: 0, unsubscribed: 0, bounced: 0, total: 0 };
  for (const r of countsRows?.results || []) {
    const n = Number(r.cnt || 0);
    if (r.status in counts) counts[r.status] = n;
    counts.total += n;
  }

  const signupSeriesRows = await env.DB
    .prepare(
      `SELECT substr(subscribed_at, 1, 10) AS day, COUNT(*) AS cnt
       FROM subscribers
       WHERE subscribed_at >= datetime('now', '-30 days')
       GROUP BY day
       ORDER BY day ASC`,
    )
    .all();
  const unsubSeriesRows = await env.DB
    .prepare(
      `SELECT substr(unsubscribed_at, 1, 10) AS day, COUNT(*) AS cnt
       FROM subscribers
       WHERE unsubscribed_at IS NOT NULL AND unsubscribed_at >= datetime('now', '-30 days')
       GROUP BY day
       ORDER BY day ASC`,
    )
    .all();

  const seriesMap = new Map();
  for (const r of signupSeriesRows?.results || []) {
    seriesMap.set(r.day, { day: r.day, signups: Number(r.cnt || 0), unsubscribes: 0 });
  }
  for (const r of unsubSeriesRows?.results || []) {
    const entry = seriesMap.get(r.day) || { day: r.day, signups: 0, unsubscribes: 0 };
    entry.unsubscribes = Number(r.cnt || 0);
    seriesMap.set(r.day, entry);
  }
  const timeseries = [...seriesMap.values()].sort((a, b) => a.day.localeCompare(b.day));

  const sourcesRows = await env.DB
    .prepare("SELECT source, COUNT(*) AS cnt FROM subscribers GROUP BY source ORDER BY cnt DESC")
    .all();

  const recentIssuesRows = await env.DB
    .prepare(
      `SELECT id, issue_number, week_key, subject, status, new_showcases_count, new_models_count,
              updated_count, recipient_count, sent_count, failed_count, trigger_source, created_at,
              sent_at, error_message
       FROM newsletter_issues
       ORDER BY created_at DESC
       LIMIT 15`,
    )
    .all();

  const ideaCountsRows = await env.DB
    .prepare("SELECT status, COUNT(*) AS cnt FROM demo_ideas GROUP BY status")
    .all();
  const ideaCounts = { new: 0, planned: 0, built: 0, archived: 0, total: 0 };
  for (const r of ideaCountsRows?.results || []) {
    const n = Number(r.cnt || 0);
    if (r.status in ideaCounts) ideaCounts[r.status] = n;
    ideaCounts.total += n;
  }

  let pendingDiff = null;
  try {
    const feed = await fetchNewsletterFeed(env, fetchAsset, cfg.siteUrl);
    const known = await loadKnownCatalogItems(env.DB);
    const diff = computeCatalogDiff(feed, known, { siteUrl: cfg.siteUrl });
    pendingDiff = {
      isInitialBaseline: diff.isInitialBaseline,
      hasChanges: diff.hasChanges,
      counts: diff.counts,
      feedStats: feed?.stats || null,
    };
  } catch (err) {
    pendingDiff = { error: String(err?.message || err) };
  }

  return jsonResponse(
    {
      subscribers: counts,
      timeseries,
      sources: (sourcesRows?.results || []).map((r) => ({
        source: r.source,
        count: Number(r.cnt),
      })),
      recentIssues: recentIssuesRows?.results || [],
      ideas: ideaCounts,
      pendingDiff,
    },
    200,
    { noIndex: true },
  );
}

async function handleAdminSubscribers(url, env, { csv = false } = {}) {
  if (!env?.DB) {
    return jsonResponse({ error: "D1 database (DB) is not bound." }, 503, { noIndex: true });
  }
  const status = (url.searchParams.get("status") || "all").trim().toLowerCase();
  const q = (url.searchParams.get("q") || "").trim().toLowerCase().slice(0, 48);
  const limit = Math.min(
    200,
    Math.max(1, Number.parseInt(url.searchParams.get("limit") || "50", 10) || 50),
  );
  const offset = Math.max(0, Number.parseInt(url.searchParams.get("offset") || "0", 10) || 0);

  const where = [];
  const binds = [];
  if (status !== "all" && VALID_SUBSCRIBER_STATUSES.has(status)) {
    where.push("status = ?");
    binds.push(status);
  }
  if (q) {
    where.push("(lower(email) LIKE ? OR lower(COALESCE(name, '')) LIKE ?)");
    binds.push(`%${q}%`, `%${q}%`);
  }
  const whereSql = where.length > 0 ? `WHERE ${where.join(" AND ")}` : "";

  if (csv) {
    const rows = await env.DB
      .prepare(
        `SELECT email, name, status, source, subscribed_at, confirmed_at, unsubscribed_at, unsubscribe_reason
         FROM subscribers ${whereSql} ORDER BY subscribed_at DESC`,
      )
      .bind(...binds)
      .all();

    const header = [
      "email",
      "name",
      "status",
      "source",
      "subscribed_at",
      "confirmed_at",
      "unsubscribed_at",
      "unsubscribe_reason",
    ].join(",");
    const lines = [header];
    for (const r of rows?.results || []) {
      lines.push(
        [
          r.email,
          r.name || "",
          r.status,
          r.source || "",
          r.subscribed_at || "",
          r.confirmed_at || "",
          r.unsubscribed_at || "",
          r.unsubscribe_reason || "",
        ]
          .map(neutralizeCsvCell)
          .join(","),
      );
    }
    return withSecurityHeaders(
      new Response(`${lines.join("\n")}\n`, {
        status: 200,
        headers: {
          "Content-Type": "text/csv; charset=utf-8",
          "Content-Disposition": 'attachment; filename="webai-subscribers.csv"',
        },
      }),
      { noStore: true, noIndex: true },
    );
  }

  const countRow = await env.DB
    .prepare(`SELECT COUNT(*) AS cnt FROM subscribers ${whereSql}`)
    .bind(...binds)
    .first();
  const rows = await env.DB
    .prepare(
      `SELECT id, email, name, status, source, subscribed_at, confirmed_at, unsubscribed_at, unsubscribe_reason
       FROM subscribers ${whereSql} ORDER BY subscribed_at DESC LIMIT ? OFFSET ?`,
    )
    .bind(...binds, limit, offset)
    .all();

  return jsonResponse(
    {
      subscribers: rows?.results || [],
      total: Number(countRow?.cnt || 0),
      limit,
      offset,
    },
    200,
    { noIndex: true },
  );
}

async function handleAdminIssues(env) {
  if (!env?.DB) {
    return jsonResponse({ error: "D1 database (DB) is not bound." }, 503, { noIndex: true });
  }
  const rows = await env.DB
    .prepare(
      `SELECT id, issue_number, week_key, subject, status, new_showcases_count, new_models_count,
              updated_count, recipient_count, sent_count, failed_count, trigger_source, created_at,
              sent_at, error_message
       FROM newsletter_issues
       ORDER BY created_at DESC
       LIMIT 50`,
    )
    .all();
  return jsonResponse({ issues: rows?.results || [] }, 200, { noIndex: true });
}

async function handleAdminIssuesPreview(env, fetchAsset) {
  if (!env?.DB) {
    return jsonResponse({ error: "D1 database (DB) is not bound." }, 503, { noIndex: true });
  }
  const cfg = envConfig(env);
  const feed = await fetchNewsletterFeed(env, fetchAsset, cfg.siteUrl);
  const known = await loadKnownCatalogItems(env.DB);
  const diff = computeCatalogDiff(feed, known, { siteUrl: cfg.siteUrl });
  const nextIssueNumber = await getNextIssueNumber(env.DB);
  const weekKey = getIsoWeekKey();

  const previewDiff = diff.hasChanges && !diff.isInitialBaseline ? diff : {
    ...diff,
    newShowcases: diff.allItems.filter((i) => i.kind === "showcase").slice(0, 6),
    newModels: diff.allItems.filter((i) => i.kind === "model").slice(0, 8),
    updatedItems: [],
  };

  const rendered = renderWeeklyDigestEmail({
    issueNumber: nextIssueNumber,
    weekKey,
    diff: previewDiff,
    stats: feed?.stats || {},
    fromName: cfg.fromName,
    ideasEmail: cfg.ideasEmail,
    unsubscribeUrl: `${cfg.siteUrl}/newsletter/unsubscribe?token=preview-token`,
    siteUrl: cfg.siteUrl,
  });

  return jsonResponse(
    {
      weekKey,
      nextIssueNumber,
      isInitialBaseline: diff.isInitialBaseline,
      hasChanges: diff.hasChanges,
      counts: diff.counts,
      stats: feed?.stats || {},
      subject: rendered.subject,
      html: rendered.html,
      text: rendered.text,
    },
    200,
    { noIndex: true },
  );
}

async function handleAdminTestSend(env, auth, fetchAsset) {
  if (!env?.DB) {
    return jsonResponse({ error: "D1 database (DB) is not bound." }, 503, { noIndex: true });
  }
  if (!env.EMAIL || typeof env.EMAIL.send !== "function") {
    return jsonResponse({ error: "Email sending binding (EMAIL) is not configured." }, 503, {
      noIndex: true,
    });
  }
  const cfg = envConfig(env);
  const feed = await fetchNewsletterFeed(env, fetchAsset, cfg.siteUrl);
  const known = await loadKnownCatalogItems(env.DB);
  const diff = computeCatalogDiff(feed, known, { siteUrl: cfg.siteUrl });
  const nextIssueNumber = await getNextIssueNumber(env.DB);
  const weekKey = getIsoWeekKey();

  const previewDiff = diff.hasChanges && !diff.isInitialBaseline ? diff : {
    ...diff,
    newShowcases: diff.allItems.filter((i) => i.kind === "showcase").slice(0, 4),
    newModels: diff.allItems.filter((i) => i.kind === "model").slice(0, 6),
    updatedItems: [],
  };

  const rendered = renderWeeklyDigestEmail({
    issueNumber: nextIssueNumber,
    weekKey,
    diff: previewDiff,
    stats: feed?.stats || {},
    fromName: cfg.fromName,
    ideasEmail: cfg.ideasEmail,
    unsubscribeUrl: `${cfg.siteUrl}/newsletter/unsubscribe?token=preview-token`,
    siteUrl: cfg.siteUrl,
  });

  const targetEmail = auth.email;
  const testSubject = `[TEST] ${rendered.subject}`;
  const nowIso = new Date().toISOString();
  const issueId = crypto.randomUUID();

  try {
    await env.EMAIL.send({
      from: { email: cfg.fromEmail, name: cfg.fromName },
      to: targetEmail,
      replyTo: cfg.ideasEmail,
      subject: testSubject,
      html: rendered.html,
      text: rendered.text,
    });
    await env.DB
      .prepare(
        `INSERT INTO newsletter_issues
           (id, issue_number, week_key, subject, status, new_showcases_count, new_models_count, updated_count, recipient_count, sent_count, failed_count, trigger_source, created_at, sent_at)
         VALUES (?, ?, ?, ?, 'sent', ?, ?, ?, 1, 1, 0, 'admin_test', ?, ?)`,
      )
      .bind(
        issueId,
        nextIssueNumber,
        `${weekKey}-test-${Date.now()}`,
        testSubject,
        previewDiff.newShowcases.length,
        previewDiff.newModels.length,
        previewDiff.updatedItems.length,
        nowIso,
        nowIso,
      )
      .run();
    return jsonResponse({ ok: true, to: targetEmail, subject: testSubject, issueId }, 200, {
      noIndex: true,
    });
  } catch (err) {
    const msg = String(err?.message || err).slice(0, 400);
    await env.DB
      .prepare(
        `INSERT INTO newsletter_issues
           (id, issue_number, week_key, subject, status, recipient_count, sent_count, failed_count, trigger_source, created_at, error_message)
         VALUES (?, ?, ?, ?, 'failed', 1, 0, 1, 'admin_test', ?, ?)`,
      )
      .bind(issueId, nextIssueNumber, `${weekKey}-test-${Date.now()}`, testSubject, nowIso, msg)
      .run();
    return jsonResponse({ error: `Test send failed: ${msg}` }, 502, { noIndex: true });
  }
}

async function handleAdminRunIssue(request, env, fetchAsset) {
  const body = (await parseRequestBody(request)) || {};
  const dryRun = Boolean(body.dryRun);
  const force = Boolean(body.force);
  const result = await runWeeklyDigest(env, {
    triggerSource: "admin_manual",
    dryRun,
    force,
    fetchAsset,
  });
  return jsonResponse(result, result.ok ? 200 : 500, { noIndex: true });
}

async function handleAdminCatalogSeed(env, fetchAsset) {
  if (!env?.DB) {
    return jsonResponse({ error: "D1 database (DB) is not bound." }, 503, { noIndex: true });
  }
  const cfg = envConfig(env);
  const feed = await fetchNewsletterFeed(env, fetchAsset, cfg.siteUrl);
  const diff = computeCatalogDiff(feed, new Map(), { siteUrl: cfg.siteUrl });
  const nowIso = new Date().toISOString();
  await upsertCatalogItems(env.DB, diff.allItems, { issueId: null, nowIso });
  return jsonResponse(
    {
      ok: true,
      seededCount: diff.allItems.length,
      showcases: diff.counts.totalShowcases,
      models: diff.counts.totalModels,
    },
    200,
    { noIndex: true },
  );
}

async function handleAdminIdeasGet(url, env) {
  if (!env?.DB) {
    return jsonResponse({ error: "D1 database (DB) is not bound." }, 503, { noIndex: true });
  }
  const status = (url.searchParams.get("status") || "all").trim().toLowerCase();
  const limit = Math.min(
    200,
    Math.max(1, Number.parseInt(url.searchParams.get("limit") || "50", 10) || 50),
  );
  const offset = Math.max(0, Number.parseInt(url.searchParams.get("offset") || "0", 10) || 0);

  const hasFilter = status !== "all" && VALID_IDEA_STATUSES.has(status);
  const whereSql = hasFilter ? "WHERE status = ?" : "";
  const binds = hasFilter ? [status] : [];

  const countRow = await env.DB
    .prepare(`SELECT COUNT(*) AS cnt FROM demo_ideas ${whereSql}`)
    .bind(...binds)
    .first();
  const rows = await env.DB
    .prepare(
      `SELECT id, source, from_email, from_name, to_address, subject, body_text,
              extracted_urls_json, message_id, status, admin_notes, received_at, updated_at
       FROM demo_ideas ${whereSql} ORDER BY received_at DESC LIMIT ? OFFSET ?`,
    )
    .bind(...binds, limit, offset)
    .all();

  const ideas = (rows?.results || []).map((r) => {
    let extractedUrls = [];
    try {
      extractedUrls = JSON.parse(r.extracted_urls_json || "[]");
    } catch {
      extractedUrls = [];
    }
    return { ...r, extractedUrls };
  });

  return jsonResponse({ ideas, total: Number(countRow?.cnt || 0), limit, offset }, 200, {
    noIndex: true,
  });
}

async function handleAdminIdeaPatch(id, request, env) {
  if (!env?.DB) {
    return jsonResponse({ error: "D1 database (DB) is not bound." }, 503, { noIndex: true });
  }
  const body = await parseRequestBody(request);
  if (!body) {
    return jsonResponse({ error: "Invalid JSON body." }, 400, { noIndex: true });
  }

  const existing = await env.DB.prepare(
    "SELECT id, status, admin_notes FROM demo_ideas WHERE id = ?",
  )
    .bind(id)
    .first();
  if (!existing) {
    return jsonResponse({ error: "Idea not found." }, 404, { noIndex: true });
  }

  let nextStatus = existing.status;
  if (body.status !== undefined) {
    const candidate = String(body.status).trim().toLowerCase();
    if (!VALID_IDEA_STATUSES.has(candidate)) {
      return jsonResponse({ error: "Invalid status value." }, 400, { noIndex: true });
    }
    nextStatus = candidate;
  }
  const nextNotes = body.adminNotes !== undefined
    ? String(body.adminNotes).slice(0, 4000)
    : existing.admin_notes;

  const nowIso = new Date().toISOString();
  await env.DB
    .prepare("UPDATE demo_ideas SET status = ?, admin_notes = ?, updated_at = ? WHERE id = ?")
    .bind(nextStatus, nextNotes, nowIso, id)
    .run();

  return jsonResponse(
    { ok: true, id, status: nextStatus, adminNotes: nextNotes, updatedAt: nowIso },
    200,
    {
      noIndex: true,
    },
  );
}

function resolveInternalAdminPath(pathname) {
  if (pathname === "/admin/" || pathname === "/admin/index.html") {
    return "/internal-admin/";
  }
  if (!pathname.startsWith("/admin/")) return null;
  const rel = pathname.slice("/admin/".length);
  if (!rel || rel.includes("..") || rel.includes("\\") || rel.startsWith(".")) return null;
  if (rel === "admin.js" || rel === "admin.css") {
    return `/internal-admin/${rel}`;
  }
  return null;
}

export async function handleNewsletterHttpRequest(
  request,
  url,
  env = {},
  fetchAsset = null,
  { verifyAdmin = verifyAdminRequest } = {},
) {
  const path = url.pathname;
  const method = request.method.toUpperCase();

  // Public API routes
  if (path === "/api/newsletter/subscribe") {
    if (method !== "POST") {
      return withSecurityHeaders(
        new Response("Method not allowed", { status: 405, headers: { Allow: "POST" } }),
        { noStore: true },
      );
    }
    return handleSubscribe(request, env);
  }

  if (path === "/api/newsletter/unsubscribe") {
    if (method !== "POST") {
      return withSecurityHeaders(
        new Response("Method not allowed", { status: 405, headers: { Allow: "POST" } }),
        { noStore: true },
      );
    }
    return handleUnsubscribePost(request, url, env);
  }

  if (path === "/api/ideas") {
    if (method !== "POST") {
      return jsonResponse({ error: "Method not allowed" }, 405);
    }
    return handleIdeasPost(request, env);
  }

  // Public token confirmation / unsubscribe HTML pages
  if (path === "/newsletter/confirm" || path === "/newsletter/confirm/") {
    if (method !== "GET" && method !== "HEAD") {
      return withSecurityHeaders(
        new Response("Method not allowed", { status: 405, headers: { Allow: "GET, HEAD" } }),
        { noStore: true, noIndex: true },
      );
    }
    const res = await handleConfirmGet(request, url, env);
    return method === "HEAD"
      ? new Response(null, { status: res.status, headers: res.headers })
      : res;
  }

  if (path === "/newsletter/unsubscribe" || path === "/newsletter/unsubscribe/") {
    if (method === "POST") {
      return handleUnsubscribePost(request, url, env);
    }
    if (method !== "GET" && method !== "HEAD") {
      return withSecurityHeaders(
        new Response("Method not allowed", { status: 405, headers: { Allow: "GET, HEAD, POST" } }),
        { noStore: true, noIndex: true },
      );
    }
    const res = await handleUnsubscribeGet(url, env);
    return method === "HEAD"
      ? new Response(null, { status: res.status, headers: res.headers })
      : res;
  }

  // Admin auth login/logout endpoints
  if (path === "/api/admin/login") {
    if (method !== "POST") {
      return jsonResponse({ error: "Method not allowed" }, 405, { noIndex: true });
    }
    return handleAdminLogin(request, env);
  }

  if (path === "/api/admin/logout") {
    if (method !== "POST") {
      return jsonResponse({ error: "Method not allowed" }, 405, { noIndex: true });
    }
    return handleAdminLogout(request);
  }

  // Protected Admin API routes (fail-closed)
  if (path.startsWith("/api/admin/")) {
    const auth = await verifyAdmin(request, env);
    if (!auth.ok) {
      return jsonResponse({ error: auth.reason || "Unauthorized" }, auth.status || 401, {
        noIndex: true,
      });
    }
    if (path === "/api/admin/overview" && method === "GET") {
      return handleAdminOverview(env, fetchAsset);
    }
    if (path === "/api/admin/subscribers" && method === "GET") {
      return handleAdminSubscribers(url, env, { csv: false });
    }
    if (path === "/api/admin/subscribers.csv" && method === "GET") {
      return handleAdminSubscribers(url, env, { csv: true });
    }
    if (path === "/api/admin/issues" && method === "GET") {
      return handleAdminIssues(env);
    }
    if (path === "/api/admin/issues/preview" && method === "GET") {
      return handleAdminIssuesPreview(env, fetchAsset);
    }
    if (path === "/api/admin/issues/test-send" && method === "POST") {
      return handleAdminTestSend(env, auth, fetchAsset);
    }
    if (path === "/api/admin/issues/run" && method === "POST") {
      return handleAdminRunIssue(request, env, fetchAsset);
    }
    if (path === "/api/admin/catalog/seed" && method === "POST") {
      return handleAdminCatalogSeed(env, fetchAsset);
    }
    if (path === "/api/admin/ideas" && method === "GET") {
      return handleAdminIdeasGet(url, env);
    }
    if (path.startsWith("/api/admin/ideas/") && method === "PATCH") {
      const ideaId = decodeURIComponent(path.slice("/api/admin/ideas/".length));
      if (!ideaId || ideaId.includes("/")) {
        return jsonResponse({ error: "Invalid idea id" }, 400, { noIndex: true });
      }
      return handleAdminIdeaPatch(ideaId, request, env);
    }
    return jsonResponse({ error: "Not found" }, 404, { noIndex: true });
  }

  // Block direct external access to /internal-admin/* even though it is staged in dist/
  if (path === "/internal-admin" || path.startsWith("/internal-admin/")) {
    return withSecurityHeaders(new Response("Not found", { status: 404 }), {
      noStore: true,
      noIndex: true,
    });
  }

  // Protected /admin and /admin/* HTML/JS/CSS routes (fail-closed BEFORE any ASSETS fetch)
  if (path === "/admin" || path.startsWith("/admin/")) {
    if (method !== "GET" && method !== "HEAD") {
      return withSecurityHeaders(
        new Response("Method not allowed", { status: 405, headers: { Allow: "GET, HEAD" } }),
        { noStore: true, noIndex: true },
      );
    }

    const auth = await verifyAdmin(request, env);
    if (!auth.ok) {
      const wantsHtml = (path === "/admin" || path === "/admin/") &&
        (request.headers.get("accept") || "").includes("text/html") &&
        Boolean(String(env?.ADMIN_API_TOKEN || "").trim());
      if (wantsHtml) {
        return htmlResponse(renderAdminLoginPage(), 401, { noIndex: true });
      }
      return jsonResponse({ error: auth.reason || "Unauthorized" }, auth.status || 401, {
        noIndex: true,
      });
    }

    if (path === "/admin") {
      const res = withSecurityHeaders(
        Response.redirect(new URL("/admin/", url.origin).href, 308),
        { noStore: true, noIndex: true },
      );
      return res;
    }

    const internalPath = resolveInternalAdminPath(path);
    if (!internalPath || typeof fetchAsset !== "function") {
      return withSecurityHeaders(new Response("Not found", { status: 404 }), {
        noStore: true,
        noIndex: true,
      });
    }

    const assetReq = new Request(new URL(internalPath, url.origin).href, {
      method,
      headers: request.headers,
    });
    let assetRes;
    try {
      assetRes = await fetchAsset(assetReq);
    } catch {
      return withSecurityHeaders(new Response("Admin asset unavailable", { status: 502 }), {
        noStore: true,
        noIndex: true,
      });
    }
    return withSecurityHeaders(assetRes, { noStore: true, noIndex: true });
  }

  return null;
}
